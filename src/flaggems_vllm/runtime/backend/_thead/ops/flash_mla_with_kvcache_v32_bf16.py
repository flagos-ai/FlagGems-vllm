# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""BF16 sparse MLA decode with paged KV for T-Head PPU.

Aligned batches use a persistent QK/PV warp-group pipeline. Small batches and
other supported layouts use partitioned decode schedules. Both paths preserve
BF16 Q/KV/output, FP32 softmax state and accumulation, and caller-owned metadata
and output buffers. KV stores 512 latent value dimensions followed by 64 rotary
dimensions; no cache quantization or dequantization is performed.
"""
import functools
import math
import os
from typing import Optional, Tuple

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

HEADS = tl.constexpr(64)
NOPE_DIM = tl.constexpr(512)  # d_v as well: V is the NoPE block
PANEL_DIM = tl.constexpr(128)
ROPE_DIM = tl.constexpr(64)
TOKEN_ELEMENTS = tl.constexpr(576)
# Tile size for partitioned BF16 decode.
BLOCK_N = tl.constexpr(64)
LN2 = tl.constexpr(0.6931471805599453)
LOG2E = 1.4426950408889634
# Persistent partition count for the partitioned decode path.
PARTS = 20
# At least one tile is required by the whole-request/no-split proof below.
SCHEDULE_OVERHEAD = 1
# _combine: heads per program and warps; one head per program parallelizes
# best when a few long requests are spread over all partitions.
COMBINE_HEADS = 1
COMBINE_WARPS = 4


# PPU v1 [4,4] MMA independent 64x128 panel only. Register bases are
# N4,N8,M8,N64; lane bases N1,N2,M1,M2,M4. Two bit exchanges make
# four consecutive columns per lane. Never feed a joined panel here.
# Synchronous global stores plus a compiler memory clobber preserve normal
# kernel/stream ordering; the following combine needs no async-store wait.
# Early-clobber outputs prevent their registers from aliasing still-live pointers.
# Four u32 inputs at $4..$7; their original element pointers at $8..$11.
# Only $8 is used: the first element of each natural four-register group.
# Exchange lane bits 0/1 with register bits 0/1, using eight xor shuffles.
_TRANSPOSE = r"""
{
.reg .b32 lane, tmp, u0, u1, u2, u3, v0, v1, v2, v3;
.reg .pred p0, p1;
.reg .b64 delta, addr;
ppu.mov.u32 lane, %tid.x;
ppu.and.b32 lane, lane, 3;
ppu.and.b32 tmp, lane, 1;
ppu.setp.eq.u32 p0, tmp, 0;
ppu.and.b32 tmp, lane, 2;
ppu.setp.eq.u32 p1, tmp, 0;
ppu.shfl.sync.bfly.b32 u0, $4, 1, 31, 0xffffffff;
ppu.shfl.sync.bfly.b32 u1, $5, 1, 31, 0xffffffff;
ppu.shfl.sync.bfly.b32 u2, $6, 1, 31, 0xffffffff;
ppu.shfl.sync.bfly.b32 u3, $7, 1, 31, 0xffffffff;
ppu.selp.b32 v0, $4, u1, p0;
ppu.selp.b32 v1, u0, $5, p0;
ppu.selp.b32 v2, $6, u3, p0;
ppu.selp.b32 v3, u2, $7, p0;
ppu.shfl.sync.bfly.b32 u0, v0, 2, 31, 0xffffffff;
ppu.shfl.sync.bfly.b32 u1, v1, 2, 31, 0xffffffff;
ppu.shfl.sync.bfly.b32 u2, v2, 2, 31, 0xffffffff;
ppu.shfl.sync.bfly.b32 u3, v3, 2, 31, 0xffffffff;
ppu.selp.b32 $0, v0, u2, p1;
ppu.selp.b32 $1, v1, u3, p1;
ppu.selp.b32 $2, u0, v2, p1;
ppu.selp.b32 $3, u1, v3, p1;
"""
_STORE_FP32 = tl.constexpr(
    _TRANSPOSE
    + r"""
ppu.mul.wide.u32 delta, lane, 12;
ppu.add.u64 addr, $8, delta;
ppu.st.global.v4.b32 [addr], {$0, $1, $2, $3};
}
"""
)
_STORE_BF16 = tl.constexpr(
    _TRANSPOSE
    + r"""
ppu.mul.wide.u32 delta, lane, 6;
ppu.add.u64 addr, $8, delta;
ppu.shl.b32 u0, $1, 16;
ppu.or.b32 u0, u0, $0;
ppu.shl.b32 u1, $3, 16;
ppu.or.b32 u1, u1, $2;
ppu.st.global.v2.b32 [addr], {u0, u1};
}
"""
)


@triton.jit
def _store_mma_panel(ptrs, value, BF16: tl.constexpr):
    """Store one independent MMA panel without a CTA shared transpose."""
    tl.static_assert(value.shape[0] == 64 and value.shape[1] == 128)
    tl.static_assert(value.dtype == tl.float32)
    if BF16:
        # Widen every BF16 bit pattern to u32 before pack=4, so each assembly
        # input is one original accumulator element, not two packed BF16s.
        bits = value.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        tl.inline_asm_elementwise(
            asm=_STORE_BF16,
            constraints="=&r,=&r,=&r,=&r,r,r,r,r,l,l,l,l,~{memory}",
            args=[bits, ptrs],
            dtype=tl.uint32,
            is_pure=False,
            pack=4,
        )
    else:
        bits = value.to(tl.uint32, bitcast=True)
        tl.inline_asm_elementwise(
            asm=_STORE_FP32,
            constraints="=&r,=&r,=&r,=&r,r,r,r,r,l,l,l,l,~{memory}",
            args=[bits, ptrs],
            dtype=tl.uint32,
            is_pure=False,
            pack=4,
        )


def uses_static_b2_attention(batch, topk):
    """Specialize attention only; keep the original real schedule and combine."""
    return (
        batch == 2
        and topk == 2048
        and PARTS == 20
        and BLOCK_N.value == 64
        and SCHEDULE_OVERHEAD == 1
    )


def rowmax_mode_for_batch(batch, tile_n=64):
    """Keep the old narrow-tile modes outside the measured wide-tile route."""
    if tile_n == 128:
        return 2
    if batch in (8, 40):
        return 1
    if batch in (1, 4, 12, 16, 24, 32, 48, 56, 64, 72, 88, 96, 104, 112, 128):
        return 2
    return 0


def uses_cg_cache(batch):
    """Use the PR-profiled cold-cache policy on the measured small batches."""
    return batch >= 16 or batch in (1, 2, 4, 8, 12)


def uses_static_b8_schedule(batch, topk):
    """The closed form below is valid only for this exact scheduling contract."""
    return (
        batch == 8
        and topk == 2048
        and PARTS == 20
        and BLOCK_N.value == 64
        and SCHEDULE_OVERHEAD == 1
    )


def uses_whole_requests(batch):
    """Keep the measured whole-request path unchanged in this experiment."""
    return batch % PARTS == 0


def block_n_for_batch(batch, pool_tokens):
    """Wide tiles only for the measured moderate-pool whole-request route."""
    if uses_whole_requests(batch) and pool_tokens <= batch * 17408:
        return 128
    return BLOCK_N.value


def fragment_schedule_slots(batch, topk):
    """Bounded metadata-only launch capacity for measured fragment routes."""
    if batch not in (
        4,
        12,
        16,
        24,
        32,
        48,
        56,
        64,
        72,
        88,
        96,
        104,
        112,
        128,
    ) or uses_whole_requests(batch):
        return 0
    tiles = topk // BLOCK_N.value
    request_cost = tiles + SCHEDULE_OVERHEAD
    payload = (batch * request_cost + PARTS - 1) // PARTS + SCHEDULE_OVERHEAD
    fragments_per_part = (payload + request_cost - 1) // request_cost + 1
    return PARTS * fragments_per_part


@triton.jit
def _static_b8_partition(part):
    """Five used columns of the original greedy schedule for pid 0..19."""
    r = part % 7
    first = (3 * part) // 7
    lo = 14 * r - 33 * (r >= 3) - 33 * (r >= 5)
    cross = (r == 2) | (r == 4)
    last = tl.minimum(first + cross, 7)
    hi = tl.where(first + cross >= 8, 32, lo + 14 - 33 * cross)
    first_split = tl.where(r == 0, 0, 1 + (r % 2 == 0))
    # The attention kernel returns before using row19. Keep its exact original
    # metadata nevertheless, so the entire closed form is independently testable.
    inactive = part == 19
    return (
        tl.where(inactive, 8, first),
        tl.where(inactive, 0, lo),
        last,
        hi,
        tl.where(inactive, 0, first_split),
    )


@triton.jit
def _static_b8_fragment(part):
    """The original24 B8 partials in descending tile-length launch order."""
    if part < 13:
        r = part % 5
        offset = tl.where(r < 2, r, tl.where(r == 2, 4, r + 4))
        split = 9 * (part // 5) + offset
        length = 14
    elif part < 19:
        ordinal = part - 13
        split = 9 * (ordinal // 2) + 3 + 2 * (ordinal % 2)
        length = 9
    else:
        ordinal = part - 19
        split = 9 * (ordinal // 2) + tl.where(ordinal % 2 == 0, 2, 6)
        length = 4
    request = split // 3
    local_split = split % 3
    skew = tl.where(request % 3 == 1, 5, tl.where(request % 3 == 2, 10, 0))
    lo = tl.where(local_split == 0, 0, 14 * local_split - skew)
    return request, lo, lo + length, split


@triton.jit
def _schedule(
    metadata,
    split_prefix,
    batch,
    PARTS: tl.constexpr,
    TILES: tl.constexpr,
    OVERHEAD: tl.constexpr,
    FRAGMENT_SLOTS: tl.constexpr = 0,
    FRAGMENTS_PER_PART: tl.constexpr = 1,
    SORT_WIDTH: tl.constexpr = 1,
):
    """One program fills the partitions greedily: each request costs its tiles
    plus OVERHEAD, and each partition takes up to an even share of the total.
    Per partition it records the first request, its first tile, the last
    request, its end tile (exclusive), and which split of the first request
    the partition holds; split_prefix numbers every request's splits."""
    payload = (batch * (TILES + OVERHEAD) + PARTS - 1) // PARTS + OVERHEAD
    tl.store(split_prefix, 0)
    now_idx = 0
    now_block = 0
    now_split = 0
    splits = 0
    for part in range(PARTS):
        base = metadata + part * 8
        tl.store(base, now_idx)
        tl.store(base + 1, now_block)
        tl.store(base + 4, now_split)
        remain = payload
        going = now_idx < batch
        while going:
            rest = TILES - now_block
            if remain >= rest + OVERHEAD:
                splits += now_split + 1
                tl.store(split_prefix + now_idx + 1, splits)
                remain -= rest + OVERHEAD
                now_idx += 1
                now_block = 0
                now_split = 0
                going = now_idx < batch
            else:
                if remain > OVERHEAD:
                    now_block += remain - OVERHEAD
                    now_split += 1
                going = False
        if now_block > 0:
            tl.store(base + 2, now_idx)
            tl.store(base + 3, now_block)
        else:
            tl.store(base + 2, now_idx - 1)
            tl.store(base + 3, TILES)
    if FRAGMENT_SLOTS > 0:
        # The original greedy table/prefix is complete before vector loads.
        tl.debug_barrier()
        slot = tl.arange(0, SORT_WIDTH)
        part = slot // FRAGMENTS_PER_PART
        piece = slot % FRAGMENTS_PER_PART
        in_part = part < PARTS
        first = tl.load(metadata + part * 8, in_part, other=batch)
        first_tile = tl.load(metadata + part * 8 + 1, in_part, other=0)
        last = tl.load(metadata + part * 8 + 2, in_part, other=-1)
        last_tile = tl.load(metadata + part * 8 + 3, in_part, other=0)
        request = first + piece
        lo = tl.where(piece == 0, first_tile, 0)
        hi = tl.where(request == last, last_tile, TILES)
        valid = in_part & (request < batch) & (request <= last) & (hi > lo)
        # Sort only launch order; original tile boundaries and merge indices
        # remain unchanged. Unique low bits provide a deterministic tie break.
        key = tl.where(valid, (hi - lo) * SORT_WIDTH + SORT_WIDTH - 1 - slot, -1)
        key = tl.sort(key, descending=True)
        source_slot = SORT_WIDTH - 1 - (key & (SORT_WIDTH - 1))
        source_part = source_slot // FRAGMENTS_PER_PART
        source_piece = source_slot % FRAGMENTS_PER_PART
        valid = key >= 0
        first = tl.load(metadata + source_part * 8, valid, other=batch)
        first_tile = tl.load(metadata + source_part * 8 + 1, valid, other=0)
        last = tl.load(metadata + source_part * 8 + 2, valid, other=-1)
        last_tile = tl.load(metadata + source_part * 8 + 3, valid, other=0)
        first_split = tl.load(metadata + source_part * 8 + 4, valid, other=0)
        request = tl.where(valid, first + source_piece, batch)
        lo = tl.where(source_piece == 0, first_tile, 0)
        hi = tl.where(request == last, last_tile, TILES)
        split_offset = tl.where(source_piece == 0, first_split, 0)
        destination = metadata + (PARTS + slot) * 8
        active_slot = slot < FRAGMENT_SLOTS
        tl.store(destination, request, active_slot)
        tl.store(destination + 1, lo, active_slot)
        tl.store(destination + 2, hi, active_slot)
        tl.store(destination + 3, split_offset, active_slot)


@triton.jit
def _tile_tokens(t, in_range, indices, TOPK: tl.constexpr, SKV, TILE_N: tl.constexpr):
    """Token ids of tile t and which of them are valid."""
    position = t * TILE_N + tl.arange(0, TILE_N)
    token = tl.load(indices + position, (position < TOPK) & in_range, other=-1)
    # Mask both sentinels and positive out-of-pool ids before any cache load.
    return token, (position < TOPK) & (token >= 0) & (token < SKV) & in_range


@triton.jit
def _tile_bf16(
    token, valid, cache, page_stride, PAGE_SHIFT: tl.constexpr, CACHE_CG: tl.constexpr
):
    """Direct typed BF16 loads; strides and offsets are BF16 elements."""
    page = (token >> PAGE_SHIFT).to(tl.int64)
    slot = token & ((1 << PAGE_SHIFT) - 1)
    data = cache + page * page_stride + slot * TOKEN_ELEMENTS
    cols = tl.arange(0, PANEL_DIM)
    nope0 = tl.load(
        data[:, None] + cols[None, :],
        valid[:, None],
        other=0.0,
        cache_modifier=".cg" if CACHE_CG else "",
    )
    nope1 = tl.load(
        data[:, None] + PANEL_DIM + cols[None, :],
        valid[:, None],
        other=0.0,
        cache_modifier=".cg" if CACHE_CG else "",
    )
    nope2 = tl.load(
        data[:, None] + 2 * PANEL_DIM + cols[None, :],
        valid[:, None],
        other=0.0,
        cache_modifier=".cg" if CACHE_CG else "",
    )
    nope3 = tl.load(
        data[:, None] + 3 * PANEL_DIM + cols[None, :],
        valid[:, None],
        other=0.0,
        cache_modifier=".cg" if CACHE_CG else "",
    )
    rope = tl.load(
        data[:, None] + NOPE_DIM + tl.arange(0, ROPE_DIM)[None, :],
        valid[:, None],
        other=0.0,
        cache_modifier=".cg" if CACHE_CG else "",
    )
    return nope0, nope1, nope2, nope3, rope


@triton.jit
def _sink_factor(sink, h, lse):
    """exp(lse) / (exp(lse) + exp(sink)), including sink = +-inf and lse = +inf."""
    sink_value = tl.load(sink + h)
    return tl.where(
        sink_value == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink_value - lse))
    )


@triton.jit
def _store_mma_row(ptrs, value):
    """Write unique row owners directly from the pinned 64-head MMA slice."""
    tl.static_assert(value.shape[0] == 64)
    tl.static_assert(value.dtype == tl.float32)
    # MMA4x4: lane bits0/1 and warp bits0/1 carry N and duplicate row values.
    # Select N==0; remaining lane/warp/register bits cover each of64 heads once.
    tl.inline_asm_elementwise(
        """{
        .reg .u32 owner;
        .reg .pred p;
        ppu.mov.u32 owner, %tid.x;
        ppu.and.b32 owner, owner, 99;
        ppu.setp.eq.u32 p, owner, 0;
        @p ppu.st.global.b32 [$2], $1;
        ppu.mov.b32 $0, 0;
        }""",
        constraints="=r,r,l,~{memory}",
        args=[value.to(tl.uint32, bitcast=True), ptrs],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _tile_step(
    knope0,
    knope1,
    knope2,
    knope3,
    krope,
    valid,
    q0_shared,
    q1_shared,
    q2_shared,
    q3_shared,
    qr_a,
    m_i,
    l_parts,
    acc0,
    acc1,
    acc2,
    acc3,
    kv0_shared,
    kv1_shared,
    kv2_shared,
    kv3_shared,
    kr_shared,
    p_shared,
    scale_log2,
    next_token,
    next_valid,
    cache,
    page_stride,
    PAGE_SHIFT: tl.constexpr,
    WHOLE_REQUESTS: tl.constexpr,
    CACHE_CG: tl.constexpr,
):
    """Place full KV prefetch at the measured point for each existing path."""
    tl.store(kv0_shared, knope0)
    tl.store(kv1_shared, knope1)
    tl.store(kv2_shared, knope2)
    tl.store(kv3_shared, knope3)
    tl.store(kr_shared, krope)
    s = tl.dot(tl.load(q0_shared), tl.trans(tl.load(kv0_shared)))
    s = tl.dot(tl.load(q1_shared), tl.trans(tl.load(kv1_shared)), acc=s)
    s = tl.dot(tl.load(q2_shared), tl.trans(tl.load(kv2_shared)), acc=s)
    # Whole requests benefit from more overlap; split requests retain the
    # measured after-QK placement. This is compile-time path selection.
    if WHOLE_REQUESTS:
        knope0_next, knope1_next, knope2_next, knope3_next, krope_next = _tile_bf16(
            next_token, next_valid, cache, page_stride, PAGE_SHIFT, CACHE_CG
        )
    s = tl.dot(tl.load(q3_shared), tl.trans(tl.load(kv3_shared)), acc=s)
    s = tl.dot(qr_a, tl.trans(tl.load(kr_shared)), acc=s)
    if not WHOLE_REQUESTS:
        knope0_next, knope1_next, knope2_next, knope3_next, krope_next = _tile_bf16(
            next_token, next_valid, cache, page_stride, PAGE_SHIFT, CACHE_CG
        )
    # Keep raw QK for native-style fused scaling/subtraction in the exponent.
    # Maxima and rescaling retain the legacy scaled-score representation.
    s_raw = s
    s = s * scale_log2
    s = tl.where(valid[None, :], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    # Preserve stable subtraction when large offsets amplify FP32 rounding
    # beyond a 2^-10 exponent budget (below BF16's half-ULP near probability 1).
    fused_delta = tl.fma(s_raw, scale_log2, -m_safe[:, None])
    stable_delta = s - m_safe[:, None]
    delta = tl.where(
        tl.abs(fused_delta - stable_delta) <= 0.0009765625,
        fused_delta,
        stable_delta,
    )
    p = tl.exp2(
        tl.where(
            valid[None, :],
            delta,
            float("-inf"),
        )
    )
    alpha = tl.exp2(m_i - m_safe)
    # Accumulate unrounded FP32 probabilities at each key position; defer
    # the row reduction until exit. This changes only FP32 summation order.
    l_parts = l_parts * alpha[:, None] + p
    # P is staged in shared memory as the A operand of O += P V.
    tl.store(p_shared, p.to(tl.bfloat16))
    acc0 = acc0 * alpha[:, None] + tl.dot(tl.load(p_shared), tl.load(kv0_shared))
    acc1 = acc1 * alpha[:, None] + tl.dot(tl.load(p_shared), tl.load(kv1_shared))
    acc2 = acc2 * alpha[:, None] + tl.dot(tl.load(p_shared), tl.load(kv2_shared))
    acc3 = acc3 * alpha[:, None] + tl.dot(tl.load(p_shared), tl.load(kv3_shared))
    return (
        m_new,
        l_parts,
        acc0,
        acc1,
        acc2,
        acc3,
        knope0_next,
        knope1_next,
        knope2_next,
        knope3_next,
        krope_next,
    )


@triton.jit
def _store_mma_row_group4(ptrs, value):
    """Store one of four identical row-group copies with the same unique owners."""
    tl.static_assert(value.shape[0] == 64 and value.shape[1] == 4)
    tl.static_assert(value.dtype == tl.float32)
    # MMA4x4: lane bits0/1 and warp bits0/1 carry N and duplicate row values.
    # Select N==0; remaining lane/warp/register bits cover each of64 heads once.
    tl.inline_asm_elementwise(
        """{
        .reg .u32 owner;
        .reg .pred p;
        ppu.mov.u32 owner, %tid.x;
        ppu.and.b32 owner, owner, 99;
        ppu.setp.eq.u32 p, owner, 0;
        @p ppu.st.global.b32 [$2], $1;
        ppu.mov.b32 $0, 0;
        }""",
        constraints="=r,r,l,~{memory}",
        args=[value.to(tl.uint32, bitcast=True), ptrs],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _row_max_four_groups(scores, scratch_base, VECTOR_ROWMAX_LOAD: tl.constexpr):
    """Pinned MMA4x4 row reduction with one publish barrier and replicated finish."""
    if scores.shape[1] == 128:
        # Collapse N64 register planes, keeping four warp-N groups.
        partial16 = tl.max(tl.reshape(scores, (HEADS, 2, 4, 16)), 3)
        partial = tl.max(partial16, 1)
    else:
        tl.static_assert(scores.shape[1] == 64)
        partial = tl.max(tl.reshape(scores, (HEADS, 4, 16)), 2)
    h = tl.arange(0, HEADS)
    partial_ptr = scratch_base + h[:, None] * 4 + tl.arange(0, 4)[None, :]
    # The 64x4 partial layout preserves warp-N. Only the four duplicated
    # lane-N owners must be masked, not the four distinct warp-N columns.
    tl.inline_asm_elementwise(
        """{
        .reg .u32 rowmax_owner;
        .reg .pred p;
        ppu.mov.u32 rowmax_owner, %tid.x;
        ppu.and.b32 rowmax_owner, rowmax_owner, 3;
        ppu.setp.eq.u32 p, rowmax_owner, 0;
        @p ppu.st.shared.b32 [$2], $1;
        ppu.mov.b32 $0, 0;
        }""",
        constraints="=r,r,r,~{memory}",
        args=[partial.to(tl.uint32, bitcast=True), partial_ptr],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )
    tl.debug_barrier()
    # The partial64x4 result is rooted in the MMA score layout. Keep four
    # identical maximum copies per row, one in each warp-N group.
    if VECTOR_ROWMAX_LOAD:
        v0, v1, v2, v3 = tl.inline_asm_elementwise(
            """{
            .reg .u32 rowmax_anchor;
            ppu.mov.b32 rowmax_anchor, $4;
            ppu.ld.shared.v4.b32 {$0, $1, $2, $3}, [$5];
            }""",
            constraints="=&r,=&r,=&r,=&r,r,r,~{memory}",
            args=[
                partial.to(tl.uint32, bitcast=True),
                scratch_base + h[:, None] * 4 + tl.zeros((1, 4), tl.int32),
            ],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=False,
            pack=1,
        )
    else:
        v0, v1, v2, v3 = tl.inline_asm_elementwise(
            """{
            .reg .u32 rowmax_anchor;
            ppu.mov.b32 rowmax_anchor, $4;
            ppu.ld.shared.b32 $0, [$5+0];
            ppu.ld.shared.b32 $1, [$5+4];
            ppu.ld.shared.b32 $2, [$5+8];
            ppu.ld.shared.b32 $3, [$5+12];
            }""",
            constraints="=&r,=&r,=&r,=&r,r,r,~{memory}",
            args=[
                partial.to(tl.uint32, bitcast=True),
                scratch_base + h[:, None] * 4 + tl.zeros((1, 4), tl.int32),
            ],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=False,
            pack=1,
        )
    v0 = v0.to(tl.float32, bitcast=True)
    v1 = v1.to(tl.float32, bitcast=True)
    v2 = v2.to(tl.float32, bitcast=True)
    v3 = v3.to(tl.float32, bitcast=True)
    # Same xor2-then-xor1 grouping as the generic four-warp reduction; tl.max
    # and tl.maximum both use maxnum semantics (PropagateNan.NONE).
    return tl.maximum(tl.maximum(v0, v2), tl.maximum(v1, v3))


@triton.jit
def _tile_step_group4(
    knope0,
    knope1,
    knope2,
    knope3,
    krope,
    valid,
    q0_shared,
    q1_shared,
    q2_shared,
    q3_shared,
    qr_a,
    m_i,
    l_parts,
    acc0,
    acc1,
    acc2,
    acc3,
    kv0_shared,
    kv1_shared,
    kv2_shared,
    kv3_shared,
    kr_shared,
    p_shared,
    max_scratch_base,
    scale_log2,
    next_token,
    next_valid,
    cache,
    page_stride,
    PAGE_SHIFT: tl.constexpr,
    WHOLE_REQUESTS: tl.constexpr,
    CACHE_CG: tl.constexpr,
    VECTOR_ROWMAX_LOAD: tl.constexpr,
):
    """Place full KV prefetch at the measured point for each existing path."""
    tl.store(kv0_shared, knope0)
    tl.store(kv1_shared, knope1)
    tl.store(kv2_shared, knope2)
    tl.store(kv3_shared, knope3)
    tl.store(kr_shared, krope)
    s = tl.dot(tl.load(q0_shared), tl.trans(tl.load(kv0_shared)))
    s = tl.dot(tl.load(q1_shared), tl.trans(tl.load(kv1_shared)), acc=s)
    s = tl.dot(tl.load(q2_shared), tl.trans(tl.load(kv2_shared)), acc=s)
    # Whole requests benefit from more overlap; split requests retain the
    # measured after-QK placement. This is compile-time path selection.
    if WHOLE_REQUESTS:
        knope0_next, knope1_next, knope2_next, knope3_next, krope_next = _tile_bf16(
            next_token, next_valid, cache, page_stride, PAGE_SHIFT, CACHE_CG
        )
    s = tl.dot(tl.load(q3_shared), tl.trans(tl.load(kv3_shared)), acc=s)
    s = tl.dot(qr_a, tl.trans(tl.load(kr_shared)), acc=s)
    if not WHOLE_REQUESTS:
        knope0_next, knope1_next, knope2_next, knope3_next, krope_next = _tile_bf16(
            next_token, next_valid, cache, page_stride, PAGE_SHIFT, CACHE_CG
        )
    # Keep raw QK for native-style fused scaling/subtraction in the exponent.
    # Maxima and rescaling retain the legacy scaled-score representation.
    s_raw = s
    s = s * scale_log2
    s = tl.where(valid[None, :], s, float("-inf"))
    m_new = tl.maximum(
        m_i, _row_max_four_groups(s, max_scratch_base, VECTOR_ROWMAX_LOAD)
    )
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    if s.shape[1] == 128:
        fused_delta = tl.fma(
            tl.reshape(s_raw, (HEADS, 2, 4, 16)),
            scale_log2,
            -m_safe[:, None, :, None],
        )
        stable_delta = tl.reshape(s, (HEADS, 2, 4, 16)) - m_safe[:, None, :, None]
        delta = tl.where(
            tl.abs(fused_delta - stable_delta) <= 0.0009765625,
            fused_delta,
            stable_delta,
        )
        p_groups = tl.exp2(
            tl.where(
                tl.reshape(valid, (1, 2, 4, 16)),
                delta,
                float("-inf"),
            )
        )
        p = tl.reshape(p_groups, (HEADS, 128))
        alpha = tl.exp2(m_i - m_safe)
        alpha_scores = tl.reshape(
            tl.broadcast_to(alpha[:, None, :, None], (HEADS, 2, 4, 16)),
            (HEADS, 128),
        )
    else:
        tl.static_assert(s.shape[1] == 64)
        fused_delta = tl.fma(
            tl.reshape(s_raw, (HEADS, 4, 16)), scale_log2, -m_safe[:, :, None]
        )
        stable_delta = tl.reshape(s, (HEADS, 4, 16)) - m_safe[:, :, None]
        delta = tl.where(
            tl.abs(fused_delta - stable_delta) <= 0.0009765625,
            fused_delta,
            stable_delta,
        )
        p_groups = tl.exp2(
            tl.where(
                tl.reshape(valid, (1, 4, 16)),
                delta,
                float("-inf"),
            )
        )
        p = tl.reshape(p_groups, (HEADS, 64))
        alpha = tl.exp2(m_i - m_safe)
        alpha_scores = tl.reshape(
            tl.broadcast_to(alpha[:, :, None], (HEADS, 4, 16)), (HEADS, 64)
        )
    # Preserve each tile width's existing FP32 probability summation order.
    l_parts = l_parts * alpha_scores + p
    alpha_pv = tl.reshape(
        tl.broadcast_to(alpha[:, None, :, None], (HEADS, 2, 4, 16)),
        (HEADS, PANEL_DIM),
    )
    # P is staged in shared memory as the A operand of O += P V.
    tl.store(p_shared, p.to(tl.bfloat16))
    acc0 = acc0 * alpha_pv + tl.dot(tl.load(p_shared), tl.load(kv0_shared))
    acc1 = acc1 * alpha_pv + tl.dot(tl.load(p_shared), tl.load(kv1_shared))
    acc2 = acc2 * alpha_pv + tl.dot(tl.load(p_shared), tl.load(kv2_shared))
    acc3 = acc3 * alpha_pv + tl.dot(tl.load(p_shared), tl.load(kv3_shared))
    return (
        m_new,
        l_parts,
        acc0,
        acc1,
        acc2,
        acc3,
        knope0_next,
        knope1_next,
        knope2_next,
        knope3_next,
        krope_next,
    )


@triton.jit
def _attention(
    q,
    cache,
    page_stride,
    indices,
    metadata,
    split_prefix,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    batch,
    SKV,
    TOPK: tl.constexpr,
    TILES: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WHOLE_REQUESTS: tl.constexpr,
    STATIC_B8: tl.constexpr,
    ALIGNED_OUTPUT: tl.constexpr,
    CACHE_CG: tl.constexpr,
    FRAGMENT_GRID: tl.constexpr = False,
    FRAGMENT_BASE: tl.constexpr = 0,
    STATIC_B2: tl.constexpr = False,
    ROWMAX_MODE: tl.constexpr = 0,
    TILE_N: tl.constexpr = 64,
):
    """Compile-time choice; the false branch preserves the original full path."""
    tl.static_assert((ROWMAX_MODE == 0) | (ROWMAX_MODE == 1) | (ROWMAX_MODE == 2))
    if ROWMAX_MODE > 0:
        tl.static_assert(not (STATIC_B2 and FRAGMENT_GRID))
        part = tl.program_id(0)
        if STATIC_B2:
            # Exact PARTS20/TOPK2048/BLOCK64/OVERHEAD1 schedule: two requests,
            # eight consecutive four-tile splits each. Real metadata is still
            # computed by _schedule_storage and consumed by the unchanged combine.
            if part >= 16:
                return
            request = part // 8
            q += request * HEADS * (NOPE_DIM + ROPE_DIM)
            indices += request * TOPK
            out += request * HEADS * NOPE_DIM
            lse += request * HEADS
            first_tile = 4 * (part % 8)
            first, last, last_tile, first_split = 0, 0, first_tile + 4, part % 8
        elif FRAGMENT_GRID:
            descriptor = metadata + (FRAGMENT_BASE + part) * 8
            request = tl.load(descriptor)
            if request >= batch:
                return
            first_tile = tl.load(descriptor + 1)
            last_tile = tl.load(descriptor + 2)
            first_split = tl.load(descriptor + 3)
            q += request * HEADS * (NOPE_DIM + ROPE_DIM)
            indices += request * TOPK
            out += request * HEADS * NOPE_DIM
            lse += request * HEADS
            split_prefix += request
            first, last = 0, 0
        elif WHOLE_REQUESTS:
            # One CTA owns one complete request; the compiler can remove the outer
            # request loop. Non-whole batches keep the original greedy scheduler.
            q += part * HEADS * (NOPE_DIM + ROPE_DIM)
            indices += part * TOPK
            out += part * HEADS * NOPE_DIM
            lse += part * HEADS
            first, first_tile, last, last_tile, first_split = 0, 0, 0, TILES, 0
        elif STATIC_B8:
            if part >= 24:
                return
            request, first_tile, last_tile, b8_split = _static_b8_fragment(part)
            q += request * HEADS * (NOPE_DIM + ROPE_DIM)
            indices += request * TOPK
            out += request * HEADS * NOPE_DIM
            lse += request * HEADS
            first, last, first_split = 0, 0, 0
        else:
            first = tl.load(metadata + part * 8)
            if first >= batch:
                return
            first_tile = tl.load(metadata + part * 8 + 1)
            last = tl.load(metadata + part * 8 + 2)
            last_tile = tl.load(metadata + part * 8 + 3)
            first_split = tl.load(metadata + part * 8 + 4)
        h = tl.arange(0, HEADS)
        nope = tl.arange(0, PANEL_DIM)
        rope = tl.arange(0, ROPE_DIM)
        dqk = NOPE_DIM + ROPE_DIM
        # Independent panels preserve the PPU swizzle without shared subviews.
        # Their total explicit shared storage equals the original full-width tiles.
        q0_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [HEADS, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        q1_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [HEADS, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        q2_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [HEADS, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        q3_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [HEADS, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        qr_shared = tle.gpu.local_ptr(
            tle.gpu.alloc([HEADS, ROPE_DIM], dtype=tl.bfloat16, scope=tle.gpu.smem)
        )
        kv0_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        kv1_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        kv2_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        kv3_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        kr_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, ROPE_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        p_shared = tle.gpu.local_ptr(
            tle.gpu.alloc([HEADS, TILE_N], dtype=tl.bfloat16, scope=tle.gpu.smem)
        )
        max_scratch = tle.gpu.alloc(
            [HEADS, 4],
            dtype=tl.float32,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            layout=tle.gpu.swizzled_shared_layout(
                1, 1, 1, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
            ),
        )
        max_scratch_base = tle.gpu.local_ptr(max_scratch, (0, 0))
        for b in range(first, last + 1):
            lo = tl.where(b == first, first_tile, 0)
            hi = tl.where(b == last, last_tile, TILES)
            ids = indices + b * TOPK
            token, valid = _tile_tokens(lo, True, ids, TOPK, SKV, TILE_N)
            next_token, next_valid = _tile_tokens(
                lo + 1, lo + 1 < hi, ids, TOPK, SKV, TILE_N
            )
            knope0, knope1, knope2, knope3, krope = _tile_bf16(
                token, valid, cache, page_stride, PAGE_SHIFT, CACHE_CG
            )
            # Global Q rows remain 576-wide; each NoPE panel has its own shared tile.
            tl.store(
                q0_shared,
                tl.load(q + b * HEADS * dqk + h[:, None] * dqk + nope[None, :]),
            )
            tl.store(
                q1_shared,
                tl.load(
                    q + b * HEADS * dqk + h[:, None] * dqk + PANEL_DIM + nope[None, :]
                ),
            )
            tl.store(
                q2_shared,
                tl.load(
                    q
                    + b * HEADS * dqk
                    + h[:, None] * dqk
                    + 2 * PANEL_DIM
                    + nope[None, :]
                ),
            )
            tl.store(
                q3_shared,
                tl.load(
                    q
                    + b * HEADS * dqk
                    + h[:, None] * dqk
                    + 3 * PANEL_DIM
                    + nope[None, :]
                ),
            )
            tl.store(
                qr_shared,
                tl.load(
                    q + b * HEADS * dqk + h[:, None] * dqk + NOPE_DIM + rope[None, :]
                ),
            )
            m_i = tl.full((HEADS, 4), float("-inf"), tl.float32)
            l_parts = tl.zeros((HEADS, TILE_N), tl.float32)
            acc0 = tl.zeros((HEADS, PANEL_DIM), tl.float32)
            acc1 = tl.zeros((HEADS, PANEL_DIM), tl.float32)
            acc2 = tl.zeros((HEADS, PANEL_DIM), tl.float32)
            acc3 = tl.zeros((HEADS, PANEL_DIM), tl.float32)
            for t in range(lo, hi):
                # Prefetch token ids early; the tile step issues next-tile BF16
                # loads at the measured QK position for this compile-time path.
                token_after, valid_after = _tile_tokens(
                    t + 2, t + 2 < hi, ids, TOPK, SKV, TILE_N
                )
                (
                    m_i,
                    l_parts,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    knope0_next,
                    knope1_next,
                    knope2_next,
                    knope3_next,
                    krope_next,
                ) = _tile_step_group4(
                    knope0,
                    knope1,
                    knope2,
                    knope3,
                    krope,
                    valid,
                    q0_shared,
                    q1_shared,
                    q2_shared,
                    q3_shared,
                    tl.load(qr_shared),
                    m_i,
                    l_parts,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    kv0_shared,
                    kv1_shared,
                    kv2_shared,
                    kv3_shared,
                    kr_shared,
                    p_shared,
                    max_scratch_base,
                    scale_log2,
                    next_token,
                    next_valid,
                    cache,
                    page_stride,
                    PAGE_SHIFT,
                    WHOLE_REQUESTS,
                    CACHE_CG,
                    VECTOR_ROWMAX_LOAD=ROWMAX_MODE == 2,
                )
                knope0, knope1, knope2, knope3, krope, valid = (
                    knope0_next,
                    knope1_next,
                    knope2_next,
                    knope3_next,
                    krope_next,
                    next_valid,
                )
                next_token, next_valid = token_after, valid_after
            l_i = tl.sum(l_parts, 1)
            nonempty = l_i > 0
            normalizer = tl.where(nonempty, 1.0 / l_i, 0.0)[:, None]
            log2_sum = tl.where(
                nonempty[:, None], m_i + tl.log2(l_i)[:, None], float("-inf")
            )
            panel_rows = h[:, None] * NOPE_DIM + nope[None, :]
            if not (STATIC_B2 or STATIC_B8) and ((lo == 0) & (hi == TILES)):
                # Whole requests retain separate normalization and sink multiplies.
                natural = tl.where(nonempty[:, None], log2_sum * LN2, float("inf"))
                if ALIGNED_OUTPUT:
                    result0 = acc0 * normalizer
                    result1 = acc1 * normalizer
                    result2 = acc2 * normalizer
                    result3 = acc3 * normalizer
                    if HAS_SINK:
                        sink_groups = _sink_factor(
                            sink, h[:, None] + tl.zeros((1, 4), tl.int32), natural
                        )
                        sink_factor = tl.reshape(
                            tl.broadcast_to(
                                sink_groups[:, None, :, None], (HEADS, 2, 4, 16)
                            ),
                            (HEADS, PANEL_DIM),
                        )
                        result0 *= sink_factor
                        result1 *= sink_factor
                        result2 *= sink_factor
                        result3 *= sink_factor
                    output_base = out + b * HEADS * NOPE_DIM + panel_rows
                    _store_mma_panel(output_base + 0 * PANEL_DIM, result0, True)
                    _store_mma_panel(output_base + 1 * PANEL_DIM, result1, True)
                    _store_mma_panel(output_base + 2 * PANEL_DIM, result2, True)
                    _store_mma_panel(output_base + 3 * PANEL_DIM, result3, True)
                else:
                    # Public contiguous outputs may begin at any BF16 element.
                    # Keep the original ordered join/store for bases below 8B
                    # alignment, instead of narrowing the accepted view contract.
                    acc01 = tl.reshape(
                        tl.trans(tl.join(acc0, acc1), 0, 2, 1), (HEADS, 2 * PANEL_DIM)
                    )
                    acc23 = tl.reshape(
                        tl.trans(tl.join(acc2, acc3), 0, 2, 1), (HEADS, 2 * PANEL_DIM)
                    )
                    acc = tl.reshape(
                        tl.trans(tl.join(acc01, acc23), 0, 2, 1), (HEADS, NOPE_DIM)
                    )
                    result = acc * normalizer
                    if HAS_SINK:
                        sink_groups = _sink_factor(
                            sink, h[:, None] + tl.zeros((1, 4), tl.int32), natural
                        )
                        result *= tl.reshape(
                            tl.broadcast_to(
                                sink_groups[:, None, :, None], (HEADS, 8, 4, 16)
                            ),
                            (HEADS, NOPE_DIM),
                        )
                    rows = h[:, None] * NOPE_DIM + tl.arange(0, NOPE_DIM)[None, :]
                    tl.store(out + b * HEADS * NOPE_DIM + rows, result.to(tl.bfloat16))
                _store_mma_row_group4(
                    lse + b * HEADS + h[:, None] + tl.zeros((1, 4), tl.int32), natural
                )
            elif not WHOLE_REQUESTS:
                if STATIC_B2:
                    split = part
                elif STATIC_B8:
                    split = b8_split
                else:
                    prefix = tl.load(split_prefix + b)
                    split = prefix + tl.where(b == first, first_split, 0)
                # Internal FP32 allocation and panel/row offsets are 16B aligned.
                partial_base = partial + split * HEADS * NOPE_DIM + panel_rows
                _store_mma_panel(partial_base + 0 * PANEL_DIM, acc0 * normalizer, False)
                _store_mma_panel(partial_base + 1 * PANEL_DIM, acc1 * normalizer, False)
                _store_mma_panel(partial_base + 2 * PANEL_DIM, acc2 * normalizer, False)
                _store_mma_panel(partial_base + 3 * PANEL_DIM, acc3 * normalizer, False)
                _store_mma_row_group4(
                    partial_lse
                    + split * HEADS
                    + h[:, None]
                    + tl.zeros((1, 4), tl.int32),
                    log2_sum,
                )
    else:
        tl.static_assert(not (STATIC_B2 and FRAGMENT_GRID))
        part = tl.program_id(0)
        if STATIC_B2:
            # Exact PARTS20/TOPK2048/BLOCK64/OVERHEAD1 schedule: two requests,
            # eight consecutive four-tile splits each. Real metadata is still
            # computed by _schedule_storage and consumed by the unchanged combine.
            if part >= 16:
                return
            request = part // 8
            q += request * HEADS * (NOPE_DIM + ROPE_DIM)
            indices += request * TOPK
            out += request * HEADS * NOPE_DIM
            lse += request * HEADS
            first_tile = 4 * (part % 8)
            first, last, last_tile, first_split = 0, 0, first_tile + 4, part % 8
        elif FRAGMENT_GRID:
            descriptor = metadata + (FRAGMENT_BASE + part) * 8
            request = tl.load(descriptor)
            if request >= batch:
                return
            first_tile = tl.load(descriptor + 1)
            last_tile = tl.load(descriptor + 2)
            first_split = tl.load(descriptor + 3)
            q += request * HEADS * (NOPE_DIM + ROPE_DIM)
            indices += request * TOPK
            out += request * HEADS * NOPE_DIM
            lse += request * HEADS
            split_prefix += request
            first, last = 0, 0
        elif WHOLE_REQUESTS:
            # One CTA owns one complete request; the compiler can remove the outer
            # request loop. Non-whole batches keep the original greedy scheduler.
            q += part * HEADS * (NOPE_DIM + ROPE_DIM)
            indices += part * TOPK
            out += part * HEADS * NOPE_DIM
            lse += part * HEADS
            first, first_tile, last, last_tile, first_split = 0, 0, 0, TILES, 0
        elif STATIC_B8:
            if part >= 24:
                return
            request, first_tile, last_tile, b8_split = _static_b8_fragment(part)
            q += request * HEADS * (NOPE_DIM + ROPE_DIM)
            indices += request * TOPK
            out += request * HEADS * NOPE_DIM
            lse += request * HEADS
            first, last, first_split = 0, 0, 0
        else:
            first = tl.load(metadata + part * 8)
            if first >= batch:
                return
            first_tile = tl.load(metadata + part * 8 + 1)
            last = tl.load(metadata + part * 8 + 2)
            last_tile = tl.load(metadata + part * 8 + 3)
            first_split = tl.load(metadata + part * 8 + 4)
        h = tl.arange(0, HEADS)
        nope = tl.arange(0, PANEL_DIM)
        rope = tl.arange(0, ROPE_DIM)
        dqk = NOPE_DIM + ROPE_DIM
        # Independent panels preserve the PPU swizzle without shared subviews.
        # Their total explicit shared storage equals the original full-width tiles.
        q0_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [HEADS, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        q1_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [HEADS, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        q2_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [HEADS, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        q3_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [HEADS, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        qr_shared = tle.gpu.local_ptr(
            tle.gpu.alloc([HEADS, ROPE_DIM], dtype=tl.bfloat16, scope=tle.gpu.smem)
        )
        kv0_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        kv1_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        kv2_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        kv3_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, PANEL_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        kr_shared = tle.gpu.local_ptr(
            tle.gpu.alloc(
                [TILE_N, ROPE_DIM],
                dtype=tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                layout=tle.gpu.swizzled_shared_layout(
                    8, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
            )
        )
        p_shared = tle.gpu.local_ptr(
            tle.gpu.alloc([HEADS, TILE_N], dtype=tl.bfloat16, scope=tle.gpu.smem)
        )
        for b in range(first, last + 1):
            lo = tl.where(b == first, first_tile, 0)
            hi = tl.where(b == last, last_tile, TILES)
            ids = indices + b * TOPK
            token, valid = _tile_tokens(lo, True, ids, TOPK, SKV, TILE_N)
            next_token, next_valid = _tile_tokens(
                lo + 1, lo + 1 < hi, ids, TOPK, SKV, TILE_N
            )
            knope0, knope1, knope2, knope3, krope = _tile_bf16(
                token, valid, cache, page_stride, PAGE_SHIFT, CACHE_CG
            )
            # Global Q rows remain 576-wide; each NoPE panel has its own shared tile.
            tl.store(
                q0_shared,
                tl.load(q + b * HEADS * dqk + h[:, None] * dqk + nope[None, :]),
            )
            tl.store(
                q1_shared,
                tl.load(
                    q + b * HEADS * dqk + h[:, None] * dqk + PANEL_DIM + nope[None, :]
                ),
            )
            tl.store(
                q2_shared,
                tl.load(
                    q
                    + b * HEADS * dqk
                    + h[:, None] * dqk
                    + 2 * PANEL_DIM
                    + nope[None, :]
                ),
            )
            tl.store(
                q3_shared,
                tl.load(
                    q
                    + b * HEADS * dqk
                    + h[:, None] * dqk
                    + 3 * PANEL_DIM
                    + nope[None, :]
                ),
            )
            tl.store(
                qr_shared,
                tl.load(
                    q + b * HEADS * dqk + h[:, None] * dqk + NOPE_DIM + rope[None, :]
                ),
            )
            m_i = tl.full((HEADS,), float("-inf"), tl.float32)
            l_parts = tl.zeros((HEADS, TILE_N), tl.float32)
            acc0 = tl.zeros((HEADS, PANEL_DIM), tl.float32)
            acc1 = tl.zeros((HEADS, PANEL_DIM), tl.float32)
            acc2 = tl.zeros((HEADS, PANEL_DIM), tl.float32)
            acc3 = tl.zeros((HEADS, PANEL_DIM), tl.float32)
            for t in range(lo, hi):
                # Prefetch token ids early; the tile step issues next-tile BF16
                # loads at the measured QK position for this compile-time path.
                token_after, valid_after = _tile_tokens(
                    t + 2, t + 2 < hi, ids, TOPK, SKV, TILE_N
                )
                (
                    m_i,
                    l_parts,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    knope0_next,
                    knope1_next,
                    knope2_next,
                    knope3_next,
                    krope_next,
                ) = _tile_step(
                    knope0,
                    knope1,
                    knope2,
                    knope3,
                    krope,
                    valid,
                    q0_shared,
                    q1_shared,
                    q2_shared,
                    q3_shared,
                    tl.load(qr_shared),
                    m_i,
                    l_parts,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    kv0_shared,
                    kv1_shared,
                    kv2_shared,
                    kv3_shared,
                    kr_shared,
                    p_shared,
                    scale_log2,
                    next_token,
                    next_valid,
                    cache,
                    page_stride,
                    PAGE_SHIFT,
                    WHOLE_REQUESTS,
                    CACHE_CG,
                )
                knope0, knope1, knope2, knope3, krope, valid = (
                    knope0_next,
                    knope1_next,
                    knope2_next,
                    knope3_next,
                    krope_next,
                    next_valid,
                )
                next_token, next_valid = token_after, valid_after
            l_i = tl.sum(l_parts, 1)
            nonempty = l_i > 0
            normalizer = tl.where(nonempty, 1.0 / l_i, 0.0)[:, None]
            log2_sum = tl.where(nonempty, m_i + tl.log2(l_i), float("-inf"))
            panel_rows = h[:, None] * NOPE_DIM + nope[None, :]
            if not (STATIC_B2 or STATIC_B8) and ((lo == 0) & (hi == TILES)):
                # Whole requests retain separate normalization and sink multiplies.
                natural = tl.where(nonempty, log2_sum * LN2, float("inf"))
                if ALIGNED_OUTPUT:
                    result0 = acc0 * normalizer
                    result1 = acc1 * normalizer
                    result2 = acc2 * normalizer
                    result3 = acc3 * normalizer
                    if HAS_SINK:
                        sink_factor = _sink_factor(sink, h, natural)[:, None]
                        result0 *= sink_factor
                        result1 *= sink_factor
                        result2 *= sink_factor
                        result3 *= sink_factor
                    output_base = out + b * HEADS * NOPE_DIM + panel_rows
                    _store_mma_panel(output_base + 0 * PANEL_DIM, result0, True)
                    _store_mma_panel(output_base + 1 * PANEL_DIM, result1, True)
                    _store_mma_panel(output_base + 2 * PANEL_DIM, result2, True)
                    _store_mma_panel(output_base + 3 * PANEL_DIM, result3, True)
                else:
                    # Public contiguous outputs may begin at any BF16 element.
                    # Keep the original ordered join/store for bases below 8B
                    # alignment, instead of narrowing the accepted view contract.
                    acc01 = tl.reshape(
                        tl.trans(tl.join(acc0, acc1), 0, 2, 1), (HEADS, 2 * PANEL_DIM)
                    )
                    acc23 = tl.reshape(
                        tl.trans(tl.join(acc2, acc3), 0, 2, 1), (HEADS, 2 * PANEL_DIM)
                    )
                    acc = tl.reshape(
                        tl.trans(tl.join(acc01, acc23), 0, 2, 1), (HEADS, NOPE_DIM)
                    )
                    result = acc * normalizer
                    if HAS_SINK:
                        result *= _sink_factor(sink, h, natural)[:, None]
                    rows = h[:, None] * NOPE_DIM + tl.arange(0, NOPE_DIM)[None, :]
                    tl.store(out + b * HEADS * NOPE_DIM + rows, result.to(tl.bfloat16))
                _store_mma_row(lse + b * HEADS + h, natural)
            elif not WHOLE_REQUESTS:
                if STATIC_B2:
                    split = part
                elif STATIC_B8:
                    split = b8_split
                else:
                    prefix = tl.load(split_prefix + b)
                    split = prefix + tl.where(b == first, first_split, 0)
                # Internal FP32 allocation and panel/row offsets are 16B aligned.
                partial_base = partial + split * HEADS * NOPE_DIM + panel_rows
                _store_mma_panel(partial_base + 0 * PANEL_DIM, acc0 * normalizer, False)
                _store_mma_panel(partial_base + 1 * PANEL_DIM, acc1 * normalizer, False)
                _store_mma_panel(partial_base + 2 * PANEL_DIM, acc2 * normalizer, False)
                _store_mma_panel(partial_base + 3 * PANEL_DIM, acc3 * normalizer, False)
                _store_mma_row(partial_lse + split * HEADS + h, log2_sum)


@triton.jit
def _combine(
    partial,
    partial_lse,
    split_prefix,
    sink,
    out,
    lse,
    HAS_SINK: tl.constexpr,
    GROUP: tl.constexpr,
    STATIC_B8: tl.constexpr,
):
    """Merge a request's splits (GROUP heads per program), then apply the sink."""
    b = tl.program_id(0)
    if STATIC_B8:
        first = 3 * b
        end = first + 3
    else:
        first = tl.load(split_prefix + b)
        end = tl.load(split_prefix + b + 1)
    if end - first > 1:
        h = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
        rows = h[:, None] * NOPE_DIM + tl.arange(0, NOPE_DIM)[None, :]
        maximum = tl.full((GROUP,), float("-inf"), tl.float32)
        denominator = tl.zeros((GROUP,), tl.float32)
        result = tl.zeros((GROUP, NOPE_DIM), tl.float32)
        if STATIC_B8:
            # The exact static schedule always produces three splits per request.
            # Preserve their online merge order while removing runtime loop control.
            for offset in tl.static_range(3):
                split = first + offset
                value = tl.load(partial_lse + split * HEADS + h)
                new_maximum = tl.maximum(maximum, value)
                safe = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
                alpha = tl.exp2(maximum - safe)
                weight = tl.exp2(value - safe)
                result = (
                    result * alpha[:, None]
                    + tl.load(partial + split * HEADS * NOPE_DIM + rows)
                    * weight[:, None]
                )
                denominator = denominator * alpha + weight
                maximum = new_maximum
        else:
            for split in range(first, end):
                value = tl.load(partial_lse + split * HEADS + h)
                new_maximum = tl.maximum(maximum, value)
                safe = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
                alpha = tl.exp2(maximum - safe)
                weight = tl.exp2(value - safe)
                result = (
                    result * alpha[:, None]
                    + tl.load(partial + split * HEADS * NOPE_DIM + rows)
                    * weight[:, None]
                )
                denominator = denominator * alpha + weight
                maximum = new_maximum
        valid = denominator > 0
        natural = tl.where(valid, (tl.log2(denominator) + maximum) * LN2, float("inf"))
        factor = tl.where(valid, 1.0 / denominator, 0.0)
        if HAS_SINK:
            factor *= _sink_factor(sink, h, natural)
        tl.store(
            out + b * HEADS * NOPE_DIM + rows,
            (result * factor[:, None]).to(tl.bfloat16),
        )
        tl.store(lse + b * HEADS + h, natural)


def _is_thead_device():
    try:
        from flaggems_vllm import runtime

        return runtime.device.vendor_name == "thead"
    except Exception:
        return False


def can_use_v32_bf16_thead(q, kv, indices, out, lse, topk_length=None, attn_sink=None):
    """Metadata-only check for the explicitly supported GLM BF16 contract."""
    if not _is_thead_device() or topk_length is not None:
        return False
    if not all(isinstance(value, torch.Tensor) for value in (q, kv, indices)):
        return False
    if (
        q.device.type != "cuda"
        or q.dtype != torch.bfloat16
        or q.ndim != 4
        or q.shape[0] <= 0
        or tuple(q.shape[1:]) != (1, 64, 576)
        or not q.is_contiguous()
        or q.requires_grad
    ):
        return False
    if (
        kv.device != q.device
        or kv.dtype != torch.bfloat16
        or kv.ndim != 4
        or kv.shape[0] <= 0
        or tuple(kv.shape[1:]) != (64, 1, 576)
        or kv.stride(-1) != 1
        or kv.stride(1) != 576
        or kv.stride(0) < 64 * 576
        or kv.requires_grad
    ):
        return False
    if (
        indices.device != q.device
        or indices.dtype != torch.int32
        or tuple(indices.shape) != (q.shape[0], 1, 2048)
        or not indices.is_contiguous()
    ):
        return False
    for value, shape, dtype in (
        (out, (q.shape[0], 1, 64, 512), torch.bfloat16),
        (lse, (q.shape[0], 64, 1), torch.float32),
        (attn_sink, (64,), torch.float32),
    ):
        if value is not None and (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype != dtype
            or value.device != q.device
            or not value.is_contiguous()
            or value.requires_grad
        ):
            return False
    # These are storage/metadata queries, not tensor compute or device copies.
    # Conservative storage overlap rejection also excludes disjoint views of
    # one allocation, keeping output writes independent of all inputs.
    read_only = (q, kv, indices) + ((attn_sink,) if attn_sink is not None else ())
    for destination in (out, lse):
        if destination is not None and any(
            torch._C._overlaps(destination, value) for value in read_only
        ):
            return False
    if out is not None and lse is not None and torch._C._overlaps(out, lse):
        return False
    return True


def _schedule_storage(q, batch, topk, sched_meta, *, block_n=None):
    """Own schedules independently of the native extension's opaque buffers."""
    static_b8 = uses_static_b8_schedule(batch, topk)
    fragment_slots = fragment_schedule_slots(batch, topk)
    metadata_shape = (PARTS + fragment_slots, 8)
    if block_n is None:
        block_n = BLOCK_N.value
    key = (
        "thead-v32-bf16-static-b8-lpt24-v1" if static_b8 else "thead-v32-bf16-v1",
        batch,
        topk,
        PARTS,
        block_n,
        SCHEDULE_OVERHEAD,
        q.device.type,
        q.device.index,
    )
    if block_n == 128:
        key += ("whole-request-bk128-group4-v1",)
    if fragment_slots:
        key += ("fragment-lpt-v1", fragment_slots)
    if sched_meta is not None:
        if not all(
            hasattr(sched_meta, name)
            for name in ("tile_scheduler_metadata", "num_splits")
        ):
            raise ValueError("BF16 schedule metadata must expose candidate storage")
        metadata = sched_meta.tile_scheduler_metadata
        split_prefix = sched_meta.num_splits
        existing_key = getattr(sched_meta, "_thead_v32_bf16_schedule_key", None)
        if metadata is not None or split_prefix is not None or existing_key is not None:
            rebuild_owned_whole = False
            if existing_key != key:
                # Public metadata permits a new KV pool with unchanged logical
                # attention config. Only the derived whole-request tile width
                # may change here; never adopt unowned or different-shape data.
                peer_key = list(key[:8])
                peer_key[4] = 192 - block_n
                if peer_key[4] == 128:
                    peer_key.append("whole-request-bk128-group4-v1")
                rebuild_owned_whole = (
                    uses_whole_requests(batch)
                    and block_n in (64, 128)
                    and existing_key == tuple(peer_key)
                )
                if not rebuild_owned_whole:
                    raise ValueError(
                        "BF16 schedule is unowned or its shape/config/device changed"
                    )
            if static_b8:
                if metadata is not None or split_prefix is not None:
                    raise ValueError(
                        "Static BF16 schedule must not carry device buffers"
                    )
                return None, None
            for tensor, shape in (
                (metadata, metadata_shape),
                (split_prefix, (batch + 1,)),
            ):
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.dtype != torch.int32
                    or tuple(tensor.shape) != shape
                    or tensor.device != q.device
                    or not tensor.is_contiguous()
                ):
                    raise ValueError("Invalid BF16 schedule storage")
            if not rebuild_owned_whole:
                return metadata, split_prefix
            # Validate the old buffers above, then allocate and publish the new
            # schedule below. The old metadata is never used by the new tile.
    if static_b8:
        if sched_meta is not None:
            sched_meta._thead_v32_bf16_schedule_key = key
        return None, None
    metadata = torch.empty(metadata_shape, dtype=torch.int32, device=q.device)
    split_prefix = torch.empty((batch + 1,), dtype=torch.int32, device=q.device)
    _schedule[(1,)](
        metadata,
        split_prefix,
        batch,
        PARTS,
        topk // block_n,
        SCHEDULE_OVERHEAD,
        FRAGMENT_SLOTS=fragment_slots,
        FRAGMENTS_PER_PART=max(fragment_slots // PARTS, 1),
        SORT_WIDTH=triton.next_power_of_2(max(fragment_slots, 1)),
        num_warps=1,
    )
    if sched_meta is not None:
        sched_meta.tile_scheduler_metadata = metadata
        sched_meta.num_splits = split_prefix
        sched_meta._thead_v32_bf16_schedule_key = key
    return metadata, split_prefix


def _legacy_sparse_decode_v32_bf16_thead(
    q, kv, indices, *, attn_sink, out, lse, sm_scale, sched_meta=None
):
    """Write BF16 output and FP32 LSE; never convert or quantize the KV cache."""
    if (
        out is None
        or lse is None
        or not can_use_v32_bf16_thead(q, kv, indices, out, lse, attn_sink=attn_sink)
    ):
        raise NotImplementedError("Unsupported PPU V32 BF16 sparse-decode contract")
    if type(sm_scale) not in (int, float) or not math.isfinite(sm_scale):
        raise NotImplementedError("BF16 softmax scale must be a finite host number")
    batch, topk = q.shape[0], indices.shape[-1]
    block_n = block_n_for_batch(batch, kv.shape[0] * kv.shape[1])
    tiles = topk // block_n
    static_b8 = uses_static_b8_schedule(batch, topk)
    metadata, split_prefix = _schedule_storage(
        q, batch, topk, sched_meta, block_n=block_n
    )
    # With equal request tile counts and OVERHEAD>=1, a batch divisible by
    # PARTS gives whole requests to each partition; no partial merge is needed.
    whole_requests = uses_whole_requests(batch)
    fragment_slots = fragment_schedule_slots(batch, topk)
    partial = torch.empty(
        (batch + PARTS, 64, 512), dtype=torch.float32, device=q.device
    )
    partial_lse = torch.empty((batch + PARTS, 64), dtype=torch.float32, device=q.device)
    sink = attn_sink if attn_sink is not None else lse
    grid = (
        3 * batch
        if static_b8
        else (
            fragment_slots if fragment_slots else (batch if whole_requests else PARTS)
        )
    )
    _attention[(grid,)](
        q,
        kv,
        kv.stride(0),
        indices,
        metadata,
        split_prefix,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        sm_scale * LOG2E,
        batch,
        kv.shape[0] * kv.shape[1],
        topk,
        tiles,
        6,
        attn_sink is not None,
        whole_requests,
        static_b8,
        out.data_ptr() % 8 == 0,
        uses_cg_cache(batch),
        FRAGMENT_GRID=fragment_slots > 0,
        FRAGMENT_BASE=PARTS,
        STATIC_B2=uses_static_b2_attention(batch, topk),
        ROWMAX_MODE=rowmax_mode_for_batch(batch, block_n),
        TILE_N=block_n,
        num_warps=16,
    )
    if not whole_requests:
        _combine[(batch, 64 // COMBINE_HEADS)](
            partial,
            partial_lse,
            split_prefix,
            sink,
            out,
            lse,
            attn_sink is not None,
            COMBINE_HEADS,
            static_b8,
            num_warps=COMBINE_WARPS,
        )


# Warp-group pipeline for aligned decode batches.


if has_triton_tle():
    try:
        import triton.experimental.tle as _pipeline_tle_api
    except ImportError:
        _pipeline_tle_api = None
else:
    _pipeline_tle_api = None

# Safe adaptation: use the true -inf identity and explicitly handle empty blocks.
# This avoids the finite floor changing extremely negative finite logits.
M_FLOOR = float("-inf")
# Safe adaptation: update each block maximum, with no lazy rescaling.
RESCALE_THR = 0.0

# Keys per block of the warp-group pipeline.
BLOCK_K = 64
# Warps of each of the two warp groups.
GROUP_WARPS = 8
# Splits of TOPK: the combine kernel unrolls over them.
MAX_SPLIT = 16
# Heads per program of the combine kernel.
_PIPELINE_COMBINE_HEADS = 8

# SMs that run matrix-instruction kernels, by device model (others: all SMs).
MMA_SM_COUNT = {"PPU-ZW810E": 20}

# Latency model fitted on PPU-ZW810E (us), by (DQK, heads per item): cost of an item
# in a CTA's stream, of a key block, and of filling / draining a CTA's stream. The
# combine of a TOPK split costs a fixed part plus a part per partial row.
ITEM_US = {
    (512, 64): 3.1,
    (512, 32): 1.9,
    (512, 16): 1.2,
    (576, 64): 3.5,
    (576, 32): 2.4,
    (576, 16): 1.3,
}
BLOCK_US = {
    (512, 64): 2.09,
    (512, 32): 1.51,
    (512, 16): 1.33,
    (576, 64): 2.25,
    (576, 32): 1.61,
    (576, 16): 1.45,
}
FILL_US = {
    (512, 64): 4.3,
    (512, 32): 4.0,
    (512, 16): 3.9,
    (576, 64): 4.7,
    (576, 32): 4.3,
    (576, 16): 4.2,
}
COMBINE_US = 3.5
# 0.046 us per 64 partial rows.
COMBINE_ROW_US = 0.046 / 64

# What each KV ring needs of the compiler, asked before the TLE path is taken: the
# tle.pipe ring adds the pipe primitives to those of the inline-assembly ring.
_TLE_PRIMITIVES_BY_RING = {
    "asm": (
        "gpu.alloc",
        "gpu.local_ptr",
        "gpu.warp_specialize",
        "gpu.alloc_barriers",
        "gpu.barrier_wait",
        "gpu.barrier_arrive",
        "gpu.buffered_tensor.slot",
        "gpu.buffered_tensor.subslice",
    )
}
_TLE_PRIMITIVES_BY_RING["pipe"] = _TLE_PRIMITIVES_BY_RING["asm"] + (
    "pipe",
    "pipe.writer",
    "pipe.writer.acquire",
    "pipe.writer.commit",
    "pipe.reader",
    "pipe.reader.wait",
    "pipe.reader.release",
    "gpu.copy",
)


# LibEntry caches compiled kernels by argument values, not by num_warps: one per
# warp count.


@libentry()
@triton.jit
def _combine_kernel(
    o_part,
    ml_part,
    attn_sink,
    output,
    max_logits,
    lse,
    stride_om,
    stride_oh,
    stride_mm,
    stride_lm,
    HQ: tl.constexpr,
    DV: tl.constexpr,
    NSPLIT: tl.constexpr,
    HAVE_ATTN_SINK: tl.constexpr,
    BHC: tl.constexpr,
):
    """Merge the NSPLIT partials of BHC heads of one query token."""
    NHG: tl.constexpr = HQ // BHC
    LN2: tl.constexpr = 0.6931471805599453
    pid = tl.program_id(0)
    tok = (pid // NHG).to(tl.int64)
    offs_h = (pid % NHG) * BHC + tl.arange(0, BHC)
    offs_d = tl.arange(0, DV)

    m_max = tl.full([BHC], float("-inf"), dtype=tl.float32)
    for s in tl.static_range(NSPLIT):
        prow = (tok * NSPLIT + s) * HQ + offs_h
        l_s = tl.load(ml_part + prow * 2 + 1)
        m_s = tl.load(ml_part + prow * 2)
        m_max = tl.maximum(m_max, tl.where(l_s > 0, m_s, float("-inf")))
    m_ref = tl.where(m_max == float("-inf"), 0.0, m_max)

    total = tl.zeros([BHC], dtype=tl.float32)
    acc = tl.zeros([BHC, DV], dtype=tl.float32)
    for s in tl.static_range(NSPLIT):
        prow = (tok * NSPLIT + s) * HQ + offs_h
        l_s = tl.load(ml_part + prow * 2 + 1)
        m_s = tl.load(ml_part + prow * 2)
        w = tl.where(l_s > 0, l_s * tl.math.exp2(m_s - m_ref), 0.0)
        total += w
        acc += w[:, None] * tl.load(o_part + prow[:, None] * DV + offs_d[None, :])

    row_valid = total > 0
    lse_i = (m_ref + tl.math.log2(total)) * LN2
    factor = tl.where(row_valid, 1.0 / total, 0.0)
    if HAVE_ATTN_SINK:
        sink = tl.load(attn_sink + offs_h)
        factor = tl.where(row_valid, factor / (1.0 + tl.math.exp(sink - lse_i)), 0.0)
    tl.store(
        max_logits + tok * stride_mm + offs_h,
        tl.where(row_valid, m_max * LN2, float("-inf")),
    )
    tl.store(lse + tok * stride_lm + offs_h, tl.where(row_valid, lse_i, float("inf")))
    tl.store(
        output + tok * stride_om + offs_h[:, None] * stride_oh + offs_d[None, :],
        (acc * factor[:, None]).to(tl.bfloat16),
    )


if _pipeline_tle_api is not None:

    @triton.constexpr_function
    def _ring_layout(vec, max_phase):
        # rank-3 ring [slot, rows, cols], swizzled row-major slots
        return tle.gpu.swizzled_shared_layout(
            vec, 1, max_phase, [2, 1, 0], [1] * 3, [1] * 3, [1] * 3, [2, 1, 0]
        )

    @triton.constexpr_function
    def _tile_layout(vec, max_phase):
        return tle.gpu.swizzled_shared_layout(
            vec, 1, max_phase, [1, 0], [1] * 2, [1] * 2, [1] * 2, [1, 0]
        )

    # A barrier slot is a compile-time index of the alloc, so a run-time index
    # selects one of the two with a branch.
    @triton.jit
    def _wait_bar_slot(bars, i):
        if i == 0:
            tle.gpu.barrier_wait(bars[0])
        else:
            tle.gpu.barrier_wait(bars[1])

    @triton.jit
    def _arrive_bar_slot(bars, i):
        if i == 0:
            tle.gpu.barrier_arrive(bars[0])
        else:
            tle.gpu.barrier_arrive(bars[1])

    @triton.jit
    def _wait_first_bar(bar):
        tle.gpu.barrier_wait(bar[0])

    # Asynchronous copies.
    #
    # The KV ring is filled two positions ahead of its use, so the copies are
    # issued as cp.async (masked-off rows are zero-filled) and waited for by
    # commit group, a few steps after they are issued. The compiler does not see
    # these shared-memory writes: each wait is followed by a barrier of the QK
    # group, and a slot is refilled only after a barrier that follows its last
    # read.

    @triton.constexpr_function
    def _cp_async_asm(nbytes, zfill):
        """cp.async of one vector. With zfill the source size `$3` is nbytes or
        0, which zero-fills."""
        cache = "cg" if nbytes == 16 else "ca"
        size = ", $3" if zfill else ""
        return (
            f"cp.async.{cache}.shared.global [ $1 + 0 ], [ $2 + 0 ], {nbytes}{size}; "
            "mov.u32 $0, 0;"
        )

    @triton.jit
    def _cp_async(dst, src, src_bytes, NBYTES: tl.constexpr, ZFILL: tl.constexpr):
        """Copy NBYTES (4 or 16) from global `src` to shared `dst` per element; with
        ZFILL, only the first `src_bytes` (NBYTES or 0) are read, the rest is
        zero-filled. `src` stays a pointer, so the code generator can keep a
        warp-uniform row base in scalar registers."""
        # shared addresses are 32-bit
        dst_addr = dst.to(tl.int64).to(tl.int32)
        if ZFILL:
            tl.inline_asm_elementwise(
                _cp_async_asm(NBYTES, True),
                "=r,r,l,r",
                [dst_addr, src, src_bytes],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        else:
            tl.inline_asm_elementwise(
                _cp_async_asm(NBYTES, False),
                "=r,r,l",
                [dst_addr, src],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )

    @triton.jit
    def _cp_async_ctrl(asm: tl.constexpr):
        """A cp.async control instruction (commit or wait) of each thread."""
        tl.inline_asm_elementwise(
            asm + " mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )

    @triton.jit
    def _cp_commit():
        """Close the copies issued since the last commit into one group."""
        _cp_async_ctrl("cp.async.commit_group;")

    @triton.jit
    def _cp_drain():
        """Wait for all copy groups of this thread."""
        _cp_async_ctrl("cp.async.wait_group 0;")

    @triton.jit
    def _cp_wait(n, qkbar):
        """Wait for all copy groups of this thread but the newest n (0 .. 2), then
        make the copies of the whole QK group visible to it. Each _gather_* call and
        each index copy is one group."""
        if n == 2:
            _cp_async_ctrl("cp.async.wait_group 2;")
        elif n == 1:
            _cp_async_ctrl("cp.async.wait_group 1;")
        else:
            _cp_async_ctrl("cp.async.wait_group 0;")
        _wait_first_bar(qkbar)

    @triton.jit
    def _cp_async_tile(
        dst,
        src_rows,
        col0,
        valid,
        R: tl.constexpr,
        C: tl.constexpr,
        ZFILL: tl.constexpr,
    ):
        """Issue the copy of the R x C bf16 tile at columns col0 .. col0 + C of the
        rows `src_rows` (pointers) to the shared tile `dst`, in 16-byte chunks; with
        ZFILL, rows that are not `valid` are zero-filled."""
        rows = tl.broadcast_to(tl.arange(0, R)[:, None], (R, C // 8))
        cols = tl.broadcast_to((tl.arange(0, C // 8) * 8)[None, :], (R, C // 8))
        dst_ptrs = tle.gpu.local_ptr(dst, (rows, cols))
        src_ptrs = src_rows[:, None] + col0 + cols
        if ZFILL:
            src_bytes = tl.where(valid, 16, 0)[:, None]
            _cp_async(
                dst_ptrs,
                src_ptrs,
                tl.broadcast_to(src_bytes, (R, C // 8)),
                16,
                True,
            )
        else:
            _cp_async(dst_ptrs, src_ptrs, None, 16, False)

    @triton.jit
    def _cp_async_ids(dst, src, valid, BK: tl.constexpr):
        """Issue the copy of BK key indices to the shared index slot `dst` (0 where
        not `valid`) as one commit group."""
        _cp_async(
            tle.gpu.local_ptr(dst, (tl.arange(0, BK),)),
            src,
            tl.where(valid, 4, 0),
            4,
            True,
        )
        _cp_commit()

    @triton.jit
    def _first_rows(buf, BH: tl.constexpr, BK: tl.constexpr):
        """The first BH rows of a ring slot of BK rows (an item's Q rows)."""
        if BH == BK:
            return buf
        else:
            return buf.subslice(0, BH, 0)

    @triton.jit
    def _valid_ids(ids, SKV):
        return (ids >= 0) & (ids < SKV)

    @triton.jit
    def _item_of(
        k,
        pid,
        grid,
        n_my,
        topk_length,
        TOPK,
        nsplit,
        chunk,
        NHB: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        HAVE_TOPK_LENGTH: tl.constexpr,
    ):
        """(token, first head, split, first key, key count, block count >= 1) of the
        CTA's k-th work item. An item without keys still gets one (all invalid)
        block, so every item has a Q position and at least one block."""
        it = pid + tl.minimum(k, n_my - 1) * grid
        h0 = (it % NHB) * BH
        ts = it // NHB
        split = ts % nsplit
        tok = (ts // nsplit).to(tl.int64)
        lo = split * chunk * BK
        if HAVE_TOPK_LENGTH:
            tlen = tl.minimum(tl.maximum(tl.load(topk_length + tok), 0), TOPK)
        else:
            tlen = TOPK
        ln = tl.minimum(tl.maximum(tlen - lo, 0), chunk * BK)
        return tok, h0, split, lo, ln, tl.maximum(tl.cdiv(ln, BK), 1)

    @triton.jit
    def _load_ids(t_row, d, ln, BK: tl.constexpr):
        """Indices of block d of an item (-1 past its ln keys)."""
        t_offs = d * BK + tl.arange(0, BK)
        return tl.load(t_row + t_offs, mask=t_offs < ln, other=-1)

    @triton.jit
    def _load_ring_ids(sIdx, d, ln, BK: tl.constexpr, NIDX: tl.constexpr):
        """Indices of block d of the item from its index slot (-1 past its ln keys),
        read where used, in the layout of the use."""
        t_offs = d * BK + tl.arange(0, BK)
        ids = tl.load(tle.gpu.local_ptr(sIdx.slot(d % NIDX)))
        return tl.where(t_offs < ln, ids, -1)

    @triton.jit
    def _gather_q(
        q,
        tok,
        h0,
        sK0,
        sK1,
        sKT,
        p,
        stride_qm,
        stride_qh,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
        NKV: tl.constexpr,
        TD: tl.constexpr,
    ):
        """Issue (do not wait for) the copy of an item's Q rows to position p, as
        one commit group."""
        q_rows = q + tok * stride_qm + (h0 + tl.arange(0, BH)) * stride_qh
        _cp_async_tile(
            _first_rows(sK0.slot(p % NKV), BH, BK), q_rows, 0, None, BH, BD, False
        )
        _cp_async_tile(
            _first_rows(sK1.slot(p % NKV), BH, BK), q_rows, BD, None, BH, BD, False
        )
        if TD > 0:
            _cp_async_tile(
                _first_rows(sKT.slot(p % 2), BH, BK),
                q_rows,
                2 * BD,
                None,
                BH,
                TD,
                False,
            )
        _cp_commit()

    @triton.jit
    def _gather_kv(
        kv,
        ids,
        SKV,
        sK0,
        sK1,
        sKT,
        p,
        stride_kvn,
        BK: tl.constexpr,
        BD: tl.constexpr,
        NKV: tl.constexpr,
        TD: tl.constexpr,
        KV_I64: tl.constexpr,
    ):
        """Issue (do not wait for) the copy of the key block with indices `ids` to
        position p, as one commit group; invalid keys are zero-filled."""
        valid = _valid_ids(ids, SKV)
        row_ids = tl.where(valid, ids, 0)
        if KV_I64:
            rows = kv + row_ids.to(tl.int64) * stride_kvn
        else:
            rows = kv + row_ids * stride_kvn
        _cp_async_tile(sK0.slot(p % NKV), rows, 0, valid, BK, BD, True)
        _cp_async_tile(sK1.slot(p % NKV), rows, BD, valid, BK, BD, True)
        if TD > 0:
            _cp_async_tile(sKT.slot(p % 2), rows, 2 * BD, valid, BK, TD, True)
        _cp_commit()

    @triton.jit
    def _scores(q0, q1, sQT, ids, sk0, sk1, skt, sm_scale_log2, SKV, TD: tl.constexpr):
        """Keep NoPE256+256 before RoPE64, matching the78 source K-dimension order.

        Tail operands are requested after the two NoPE dots to bound their live
        range. The fixed compiler's actual instruction order is audited separately.
        """
        k0 = tl.load(tle.gpu.local_ptr(sk0))
        k1 = tl.load(tle.gpu.local_ptr(sk1))
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), s)
        if TD > 0:
            kt = tl.load(tle.gpu.local_ptr(skt))
            qt = tl.load(tle.gpu.local_ptr(sQT))
            s = tl.dot(qt, tl.trans(kt), s)
        # Positive scales keep QK raw for fused scaling/max subtraction in PV.
        # Nonpositive scales preserve the original scaled-score semantics.
        scale_pre = tl.where(sm_scale_log2 > 0.0, 1.0, sm_scale_log2)
        return tl.where(_valid_ids(ids, SKV)[None, :], s * scale_pre, float("-inf"))

    @triton.jit
    def _qk_group(
        q,
        kv,
        indices,
        topk_length,
        sK0,
        sK1,
        sKT,
        sQT,
        sS,
        sIdx,
        ready,
        free,
        qkbar,
        sfree,
        pid,
        grid,
        n_my,
        TOPK,
        nsplit,
        chunk,
        SKV,
        sm_scale_log2,
        stride_qm,
        stride_qh,
        stride_kvn,
        stride_tm,
        NHB: tl.constexpr,
        HAVE_TOPK_LENGTH: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
        NKV: tl.constexpr,
        TD: tl.constexpr,
        NIDX: tl.constexpr,
        NS: tl.constexpr,
        KV_I64: tl.constexpr,
    ):
        """Step p computes position p and then gathers position p + 2, once position
        p - 1 is consumed (its KV slot; the K-tail slot is that of position p, read by
        every QK thread by then): block g + 2 of the item; past its end the next
        item's Q (step nblk - 2) and its block 0 (step nblk - 1), its block 1 then
        follows at the next item's Q step. The indices of block d of an item live in
        index slot d % NIDX: blocks 0 .. 3 are loaded into registers while the
        previous item runs and stored at the item's Q step, block d >= 4 is copied at
        step d - 5. A step waits for every copy but those of the previous step;
        _cp_wait then synchronizes the QK group, which makes them visible to it."""
        # the indices of blocks 0 .. 3 of the current item (a*) and of the next one
        # (n_a*) are loaded into registers ahead; later blocks go through sIdx
        tok, h0, _, lo, ln, nblk = _item_of(
            0,
            pid,
            grid,
            n_my,
            topk_length,
            TOPK,
            nsplit,
            chunk,
            NHB,
            BH,
            BK,
            HAVE_TOPK_LENGTH,
        )
        t_row = indices + tok * stride_tm + lo
        a0 = _load_ids(t_row, 0, ln, BK)
        a1 = _load_ids(t_row, 1, ln, BK)
        a2 = _load_ids(t_row, 2, ln, BK)
        a3 = _load_ids(t_row, 3, ln, BK)
        # positions 0 (Q of item 0) and 1 (its block 0)
        _gather_q(
            q, tok, h0, sK0, sK1, sKT, 0, stride_qm, stride_qh, BH, BK, BD, NKV, TD
        )
        _gather_kv(kv, a0, SKV, sK0, sK1, sKT, 1, stride_kvn, BK, BD, NKV, TD, KV_I64)
        issued = 1
        # loop-carried Q registers: placeholders until the first Q position. Loaded
        # from slot 2 (not yet written, never read before its first fill) rather
        # than built from zeros, so that they carry the layout of a Q load - the dot
        # operand layout - from the start and the loop boundary converts nothing.
        q0 = tl.load(tle.gpu.local_ptr(_first_rows(sK0.slot(2), BH, BK)))
        q1 = tl.load(tle.gpu.local_ptr(_first_rows(sK1.slot(2), BH, BK)))
        p = 0
        r = 0
        prev_blk = False
        for k in range(n_my):
            # the next item: its metadata and the indices of its blocks 0 .. 3
            n_tok, n_h0, _, n_lo, n_ln, n_nblk = _item_of(
                k + 1,
                pid,
                grid,
                n_my,
                topk_length,
                TOPK,
                nsplit,
                chunk,
                NHB,
                BH,
                BK,
                HAVE_TOPK_LENGTH,
            )
            has_next = k + 1 < n_my
            n_row = indices + n_tok * stride_tm + n_lo
            n_len = tl.where(has_next, n_ln, 0)
            n_a0 = _load_ids(n_row, 0, n_len, BK)
            n_a1 = _load_ids(n_row, 1, n_len, BK)
            n_a2 = _load_ids(n_row, 2, n_len, BK)
            n_a3 = _load_ids(n_row, 3, n_len, BK)
            # the Q position
            _cp_wait(issued, qkbar)
            q0 = tl.load(tle.gpu.local_ptr(_first_rows(sK0.slot(p % NKV), BH, BK)))
            q1 = tl.load(tle.gpu.local_ptr(_first_rows(sK1.slot(p % NKV), BH, BK)))
            if TD > 0:
                # the Q tail stays in shared memory (held in registers it costs the
                # dots their loads in flight)
                tl.store(
                    tle.gpu.local_ptr(sQT),
                    tl.load(tle.gpu.local_ptr(_first_rows(sKT.slot(p % 2), BH, BK))),
                )
            tl.store(tle.gpu.local_ptr(sIdx.slot(0)), a0)
            tl.store(tle.gpu.local_ptr(sIdx.slot(1)), a1)
            tl.store(tle.gpu.local_ptr(sIdx.slot(2)), a2)
            tl.store(tle.gpu.local_ptr(sIdx.slot(3)), a3)
            if prev_blk:
                _wait_bar_slot(free, (r - 1) % 2)
            else:
                _wait_first_bar(qkbar)
            prev_blk = False
            issued = 0
            if nblk > 1:
                _gather_kv(
                    kv,
                    a1,
                    SKV,
                    sK0,
                    sK1,
                    sKT,
                    p + 2,
                    stride_kvn,
                    BK,
                    BD,
                    NKV,
                    TD,
                    KV_I64,
                )
                issued += 1
            elif has_next:
                _gather_q(
                    q,
                    n_tok,
                    n_h0,
                    sK0,
                    sK1,
                    sKT,
                    p + 2,
                    stride_qm,
                    stride_qh,
                    BH,
                    BK,
                    BD,
                    NKV,
                    TD,
                )
                issued += 1
            if 4 < nblk:
                t_offs = 4 * BK + tl.arange(0, BK)
                _cp_async_ids(sIdx.slot(4 % NIDX), t_row + t_offs, t_offs < ln, BK)
                issued += 1
            p += 1
            for g in range(nblk):
                _cp_wait(issued, qkbar)
                # the indices this step gathers, read before the dots so that the read
                # overlaps them
                ids_g = _load_ring_ids(sIdx, g + 2, ln, BK, NIDX)
                slot = p % NKV
                s = _scores(
                    q0,
                    q1,
                    sQT,
                    _load_ring_ids(sIdx, g, ln, BK, NIDX),
                    sK0.slot(slot),
                    sK1.slot(slot),
                    sKT.slot(p % 2),
                    sm_scale_log2,
                    SKV,
                    TD,
                )
                if NS == 1:
                    if r >= 1:
                        _wait_first_bar(sfree)  # the PV group read S(r - 1)
                tl.store(tle.gpu.local_ptr(sS.slot(r % NS)), s)
                _arrive_bar_slot(ready, r % 2)
                # position p - 1 consumed: a key block by the PV group (every FREE
                # arrival is waited for once, in order), the Q position by every QK
                # thread
                if prev_blk:
                    _wait_bar_slot(free, (r - 1) % 2)
                else:
                    _wait_first_bar(qkbar)
                prev_blk = True
                r += 1
                d = g + 2
                issued = 0
                if d < nblk:
                    _gather_kv(
                        kv,
                        ids_g,
                        SKV,
                        sK0,
                        sK1,
                        sKT,
                        p + 2,
                        stride_kvn,
                        BK,
                        BD,
                        NKV,
                        TD,
                        KV_I64,
                    )
                    issued += 1
                elif has_next:
                    if d == nblk:
                        _gather_q(
                            q,
                            n_tok,
                            n_h0,
                            sK0,
                            sK1,
                            sKT,
                            p + 2,
                            stride_qm,
                            stride_qh,
                            BH,
                            BK,
                            BD,
                            NKV,
                            TD,
                        )
                    else:
                        _gather_kv(
                            kv,
                            n_a0,
                            SKV,
                            sK0,
                            sK1,
                            sKT,
                            p + 2,
                            stride_kvn,
                            BK,
                            BD,
                            NKV,
                            TD,
                            KV_I64,
                        )
                    issued += 1
                if g + 5 < nblk:
                    t_offs = (g + 5) * BK + tl.arange(0, BK)
                    _cp_async_ids(
                        sIdx.slot((g + 5) % NIDX), t_row + t_offs, t_offs < ln, BK
                    )
                    issued += 1
                p += 1
            tok, h0, lo, ln, nblk = n_tok, n_h0, n_lo, n_ln, n_nblk
            t_row = n_row
            a0 = n_a0
            a1 = n_a1
            a2 = n_a2
            a3 = n_a3
        if prev_blk:
            _wait_bar_slot(free, (r - 1) % 2)
        _cp_drain()

    @triton.jit
    def _pv_dot(pb, kslot, col0: tl.constexpr, acc, BD: tl.constexpr):
        """acc + P @ V[:, col0:col0 + BD // 2] of the KV slot view `kslot`."""
        v = tl.load(tle.gpu.local_ptr(kslot.subslice(col0, BD // 2, 1)))
        return tl.dot(pb, v, acc)

    @triton.jit
    def _split_columns(x, n: tl.constexpr):
        """The two column halves (interleaved n-column chunks) of a tile: a register
        selection of the MMA layout, so each layout conversion of a half needs half
        the scratch."""
        R: tl.constexpr = x.shape[0]
        C: tl.constexpr = x.shape[1]
        return tl.split(
            tl.permute(tl.reshape(x, [R, C // (2 * n), 2, n]), [0, 1, 3, 2])
        )

    @triton.jit
    def _store_o(o_ptr, col0, acc, factor, BD: tl.constexpr, SPLIT: tl.constexpr):
        """A BH x BD/2 accumulator as bf16 output; with SPLIT in two 64-column halves
        (half the conversion scratch, for a tight shared-memory budget)."""
        o = (acc * factor[:, None]).to(tl.bfloat16)
        if SPLIT:
            lo, hi = _split_columns(o, BD // 4)
            offs = col0 + tl.arange(0, BD // 4)
            tl.store(o_ptr + offs[None, :], tl.reshape(lo, [lo.shape[0], BD // 4]))
            tl.store(
                o_ptr + BD // 4 + offs[None, :], tl.reshape(hi, [hi.shape[0], BD // 4])
            )
        else:
            offs = col0 + tl.arange(0, BD // 2)
            tl.store(o_ptr + offs[None, :], o)

    @triton.jit
    def _store_partial(op_ptr, col0, acc, inv_l, BD: tl.constexpr):
        """A BH x BD/2 accumulator as an fp32 partial, in four 32-column quarters."""
        QB: tl.constexpr = BD // 8
        a, b = _split_columns(acc * inv_l[:, None], 2 * QB)
        a = tl.reshape(a, [a.shape[0], 2 * QB])
        b = tl.reshape(b, [b.shape[0], 2 * QB])
        a0, a1 = _split_columns(a, QB)
        b0, b1 = _split_columns(b, QB)
        offs = col0 + tl.arange(0, QB)
        tl.store(op_ptr + offs[None, :], tl.reshape(a0, [a0.shape[0], QB]))
        tl.store(op_ptr + QB + offs[None, :], tl.reshape(a1, [a1.shape[0], QB]))
        tl.store(op_ptr + 2 * QB + offs[None, :], tl.reshape(b0, [b0.shape[0], QB]))
        tl.store(op_ptr + 3 * QB + offs[None, :], tl.reshape(b1, [b1.shape[0], QB]))

    @triton.jit
    def _softmax_step(
        s,
        sm_scale_log2,
        m_i,
        m_max,
        l_i,
        acc0,
        acc1,
        acc2,
        acc3,
        BH: tl.constexpr,
        BK: tl.constexpr,
        NS: tl.constexpr,
        RESCALE_THR: tl.constexpr,
    ):
        """Exact per-block reference-max update; safely handle all-masked rows.

        The warp-group/ring structure and BF16 P conversion remain in use.
        Accumulation/dot order still requires comparison with the decode oracle.
        """
        tl.static_assert(RESCALE_THR == 0.0)
        scale = tl.where(sm_scale_log2 > 0.0, sm_scale_log2, 1.0)
        m_blk = tl.max(s, axis=1)
        m_max = tl.maximum(m_max, m_blk[:, None])
        m_new = tl.maximum(m_i, m_blk)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2((m_i - m_safe) * scale)
        l_i = l_i * alpha
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc3 = acc3 * alpha[:, None]
        # Native PPU FlashMLA rounds the scaled maximum, then fuses the score
        # scaling/subtraction. Rounding the score product first can move P
        # across a BF16 midpoint and change the following PV multiplication.
        max_scaled = m_safe * scale
        # A large finite common offset can leave a huge cancellation residual.
        # exp2(+/-2^-10) still rounds to BF16 1.0 at the maximum; beyond this
        # budget, subtract raw scores first so equal maxima give exactly zero.
        residual = tl.fma(m_safe, scale, -max_scaled)
        delta = tl.where(
            tl.abs(residual[:, None]) <= 0.0009765625,
            tl.fma(s, scale, -max_scaled[:, None]),
            (s - m_safe[:, None]) * scale,
        )
        p = tl.math.exp2(delta)
        l_i = l_i + tl.sum(p, axis=1)
        return p.to(tl.bfloat16), m_new, m_max, l_i, acc0, acc1, acc2, acc3

    @triton.jit
    def _store_item(
        tok,
        h0,
        split,
        offs_h,
        m_i,
        m_max,
        l_i,
        acc0,
        acc1,
        acc2,
        acc3,
        output,
        max_logits,
        lse,
        attn_sink,
        o_part,
        ml_part,
        nsplit,
        stride_om,
        stride_oh,
        stride_mm,
        stride_lm,
        HAVE_ATTN_SINK: tl.constexpr,
        PARTIAL: tl.constexpr,
        HQ: tl.constexpr,
        BD: tl.constexpr,
        NS: tl.constexpr,
    ):
        """The item's O, max_logits and lse (a partial with PARTIAL) from its
        softmax state (see _softmax_step)."""
        LN2: tl.constexpr = 0.6931471805599453
        HB: tl.constexpr = BD // 2
        m_max = tl.max(m_max, axis=1)
        row_valid = l_i > 0
        inv_l = tl.where(row_valid, 1.0 / l_i, 0.0)
        if PARTIAL:
            # No lazy rescaling: m_i and every m_max plane receive identical
            # maximum updates. The denominator is already relative to m_max.
            # Avoid a redundant exp2(m_i - m_max): contraction with the raw-max
            # scaling can introduce a catastrophic residual for large logits.
            # _softmax_step statically enforces RESCALE_THR == 0.0.
            prow = (tok * nsplit + split) * HQ + h0 + offs_h
            tl.store(ml_part + prow * 2, m_max)
            tl.store(ml_part + prow * 2 + 1, l_i)
            op_ptr = o_part + prow[:, None] * (2 * BD)
            _store_partial(op_ptr, 0, acc0, inv_l, BD)
            _store_partial(op_ptr, HB, acc1, inv_l, BD)
            _store_partial(op_ptr, BD, acc2, inv_l, BD)
            _store_partial(op_ptr, BD + HB, acc3, inv_l, BD)
        else:
            lse_i = (m_i + tl.math.log2(l_i)) * LN2
            factor = inv_l
            if HAVE_ATTN_SINK:
                sink = tl.load(attn_sink + h0 + offs_h)
                factor = tl.where(
                    row_valid, factor / (1.0 + tl.math.exp(sink - lse_i)), 0.0
                )
            tl.store(
                max_logits + tok * stride_mm + h0 + offs_h,
                tl.where(row_valid, m_max * LN2, float("-inf")),
            )
            tl.store(
                lse + tok * stride_lm + h0 + offs_h,
                tl.where(row_valid, lse_i, float("inf")),
            )
            o_ptr = output + tok * stride_om + (h0 + offs_h)[:, None] * stride_oh
            # with the K tail (NS == 1) the shared memory budget is tight
            _store_o(o_ptr, 0, acc0, factor, BD, NS == 1)
            _store_o(o_ptr, HB, acc1, factor, BD, NS == 1)
            _store_o(o_ptr, BD, acc2, factor, BD, NS == 1)
            _store_o(o_ptr, BD + HB, acc3, factor, BD, NS == 1)

    @triton.jit
    def _pv_group(
        sK0,
        sK1,
        sS,
        ready,
        free,
        sfree,
        topk_length,
        output,
        max_logits,
        lse,
        attn_sink,
        o_part,
        ml_part,
        pid,
        grid,
        n_my,
        TOPK,
        nsplit,
        chunk,
        sm_scale_log2,
        stride_om,
        stride_oh,
        stride_mm,
        stride_lm,
        NHB: tl.constexpr,
        HAVE_TOPK_LENGTH: tl.constexpr,
        HAVE_ATTN_SINK: tl.constexpr,
        PARTIAL: tl.constexpr,
        HQ: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
        NKV: tl.constexpr,
        NS: tl.constexpr,
        M_FLOOR: tl.constexpr,
        RESCALE_THR: tl.constexpr,
    ):
        """Per key block: wait READY, read S, online softmax with lazy rescaling,
        O += P V from the block's KV slot, arrive FREE. Writes O, max_logits and lse
        (a partial with PARTIAL) per item."""
        HB: tl.constexpr = BD // 2
        offs_h = tl.arange(0, BH)
        r = 0
        pos = 0
        for k in range(n_my):
            tok, h0, split, lo, ln, nblk = _item_of(
                k,
                pid,
                grid,
                n_my,
                topk_length,
                TOPK,
                nsplit,
                chunk,
                NHB,
                BH,
                BK,
                HAVE_TOPK_LENGTH,
            )
            pos += 1  # the item's Q position
            m_i = tl.full([BH], M_FLOOR, dtype=tl.float32)  # reference max of P
            # true max (max_logits) per row and key residue mod 4, reduced per item
            m_max = tl.full([BH, 4], M_FLOOR, dtype=tl.float32)
            l_i = tl.zeros([BH], dtype=tl.float32)
            # O (BH x 512) as four BH x 128 accumulators: smaller dot tiles
            acc0 = tl.zeros([BH, HB], dtype=tl.float32)
            acc1 = tl.zeros([BH, HB], dtype=tl.float32)
            acc2 = tl.zeros([BH, HB], dtype=tl.float32)
            acc3 = tl.zeros([BH, HB], dtype=tl.float32)
            for j in range(nblk):
                rr = r + j
                slot = (pos + j) % NKV
                _wait_bar_slot(ready, rr % 2)
                s = tl.load(tle.gpu.local_ptr(sS.slot(rr % NS)))
                if NS == 1:
                    if (k + 1 < n_my) | (j + 1 < nblk):
                        tle.gpu.barrier_arrive(sfree[0])
                pb, m_i, m_max, l_i, acc0, acc1, acc2, acc3 = _softmax_step(
                    s,
                    sm_scale_log2,
                    m_i,
                    m_max,
                    l_i,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    BH,
                    BK,
                    NS,
                    RESCALE_THR,
                )
                acc0 = _pv_dot(pb, sK0.slot(slot), 0, acc0, BD)
                acc1 = _pv_dot(pb, sK0.slot(slot), HB, acc1, BD)
                acc2 = _pv_dot(pb, sK1.slot(slot), 0, acc2, BD)
                acc3 = _pv_dot(pb, sK1.slot(slot), HB, acc3, BD)
                _arrive_bar_slot(free, rr % 2)
            pos += nblk
            r += nblk
            _store_item(
                tok,
                h0,
                split,
                offs_h,
                m_i * tl.where(sm_scale_log2 > 0.0, sm_scale_log2, 1.0),
                m_max * tl.where(sm_scale_log2 > 0.0, sm_scale_log2, 1.0),
                l_i,
                acc0,
                acc1,
                acc2,
                acc3,
                output,
                max_logits,
                lse,
                attn_sink,
                o_part,
                ml_part,
                nsplit,
                stride_om,
                stride_oh,
                stride_mm,
                stride_lm,
                HAVE_ATTN_SINK,
                PARTIAL,
                HQ,
                BD,
                NS,
            )

    # tle.pipe variant. The KV ring is one pipe: the QK group writes a position
    # with tle.gpu.copy and is its own reader ("qk"), the PV group is the second
    # reader ("pv"). The index ring is replaced by register-held indices.

    @triton.jit
    def _pipe_write_q(
        writer,
        q,
        tok,
        h0,
        p,
        stride_qm,
        stride_qh,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
        TD: tl.constexpr,
    ):
        """Write an item's Q rows to position p of the KV pipe."""
        q_rows = q + tok * stride_qm + (h0 + tl.arange(0, BH)) * stride_qh
        cols = tl.arange(0, BD)[None, :]
        slot = writer.acquire(p)
        tle.gpu.copy(q_rows[:, None] + cols, _first_rows(slot.k0, BH, BK), [BH, BD])
        tle.gpu.copy(
            q_rows[:, None] + BD + cols, _first_rows(slot.k1, BH, BK), [BH, BD]
        )
        if TD > 0:
            tcols = tl.arange(0, TD)[None, :]
            tle.gpu.copy(
                q_rows[:, None] + 2 * BD + tcols, _first_rows(slot.kt, BH, BK), [BH, TD]
            )
        writer.commit(p)

    @triton.jit
    def _pipe_write_kv(
        writer,
        kv,
        ids,
        SKV,
        p,
        stride_kvn,
        BK: tl.constexpr,
        BD: tl.constexpr,
        TD: tl.constexpr,
        KV_I64: tl.constexpr,
    ):
        """Write the key block with indices `ids` to position p of the KV pipe; invalid
        keys are zero-filled."""
        valid = _valid_ids(ids, SKV)
        row_ids = tl.where(valid, ids, 0)
        if KV_I64:
            rows = kv + row_ids.to(tl.int64) * stride_kvn
        else:
            rows = kv + row_ids * stride_kvn
        cols = tl.arange(0, BD)[None, :]
        mask = tl.broadcast_to(valid[:, None], (BK, BD))
        slot = writer.acquire(p)
        tle.gpu.copy(rows[:, None] + cols, slot.k0, [BK, BD], mask=mask)
        tle.gpu.copy(rows[:, None] + BD + cols, slot.k1, [BK, BD], mask=mask)
        if TD > 0:
            tcols = tl.arange(0, TD)[None, :]
            tle.gpu.copy(
                rows[:, None] + 2 * BD + tcols,
                slot.kt,
                [BK, TD],
                mask=tl.broadcast_to(valid[:, None], (BK, TD)),
            )
        writer.commit(p)

    @triton.jit
    def _pipe_qk_group(
        q,
        kv,
        indices,
        topk_length,
        writer,
        qk_reader,
        sQT,
        sS,
        ready,
        sfree,
        pid,
        grid,
        n_my,
        TOPK,
        nsplit,
        chunk,
        SKV,
        sm_scale_log2,
        stride_qm,
        stride_qh,
        stride_kvn,
        stride_tm,
        NHB: tl.constexpr,
        HAVE_TOPK_LENGTH: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
        TD: tl.constexpr,
        NS: tl.constexpr,
        KV_I64: tl.constexpr,
    ):
        """The schedule of _qk_group with the KV ring as a pipe: position p holds the Q
        rows of an item or one of its key blocks; step p reads position p (and releases
        it: a reader in the writer's group costs nothing), computes the scores and
        writes position p + 2 (acquiring it waits until the PV group has released
        position p - 1, which bounds the lead over the PV group). The two steps before
        the final block write nothing, so with two S slots the final block waits on
        SFREE instead. The indices of the block written at a step are loaded two steps
        ahead."""
        tok, h0, _, lo, ln, nblk = _item_of(
            0,
            pid,
            grid,
            n_my,
            topk_length,
            TOPK,
            nsplit,
            chunk,
            NHB,
            BH,
            BK,
            HAVE_TOPK_LENGTH,
        )
        t_row = indices + tok * stride_tm + lo
        a0 = _load_ids(t_row, 0, ln, BK)
        _pipe_write_q(writer, q, tok, h0, 0, stride_qm, stride_qh, BH, BK, BD, TD)
        _pipe_write_kv(writer, kv, a0, SKV, 1, stride_kvn, BK, BD, TD, KV_I64)
        # loop-carried Q registers: placeholders until the first Q position
        q0 = tl.zeros([BH, BD], dtype=tl.bfloat16)
        q1 = tl.zeros([BH, BD], dtype=tl.bfloat16)
        p = 0
        r = 0
        for k in range(n_my):
            n_tok, n_h0, _, n_lo, n_ln, n_nblk = _item_of(
                k + 1,
                pid,
                grid,
                n_my,
                topk_length,
                TOPK,
                nsplit,
                chunk,
                NHB,
                BH,
                BK,
                HAVE_TOPK_LENGTH,
            )
            has_next = k + 1 < n_my
            n_row = indices + n_tok * stride_tm + n_lo
            n_a0 = _load_ids(n_row, 0, tl.where(has_next, n_ln, 0), BK)
            a1 = _load_ids(t_row, 1, ln, BK)
            # the Q position
            qs = qk_reader.wait(p).slot
            q0 = tl.load(tle.gpu.local_ptr(_first_rows(qs.k0, BH, BK)))
            q1 = tl.load(tle.gpu.local_ptr(_first_rows(qs.k1, BH, BK)))
            if TD > 0:
                # the Q tail stays in shared memory (held in registers it costs the
                # dots their loads in flight)
                tl.store(
                    tle.gpu.local_ptr(sQT),
                    tl.load(tle.gpu.local_ptr(_first_rows(qs.kt, BH, BK))),
                )
            qk_reader.release(p)
            if nblk > 1:
                _pipe_write_kv(
                    writer, kv, a1, SKV, p + 2, stride_kvn, BK, BD, TD, KV_I64
                )
            elif has_next:
                _pipe_write_q(
                    writer,
                    q,
                    n_tok,
                    n_h0,
                    p + 2,
                    stride_qm,
                    stride_qh,
                    BH,
                    BK,
                    BD,
                    TD,
                )
            p += 1
            cur = a0
            nx1 = a1
            nx2 = _load_ids(t_row, 2, ln, BK)
            for g in range(nblk):
                ks = qk_reader.wait(p).slot
                if TD > 0:
                    s = _scores(
                        q0, q1, sQT, cur, ks.k0, ks.k1, ks.kt, sm_scale_log2, SKV, TD
                    )
                else:
                    # no K tail: the tail view is a placeholder that is not read
                    s = _scores(
                        q0, q1, sQT, cur, ks.k0, ks.k1, ks.k1, sm_scale_log2, SKV, TD
                    )
                qk_reader.release(p)
                if NS == 1:
                    if r >= 1:
                        _wait_first_bar(sfree)  # the PV group read S(r - 1)
                else:
                    # the final S write of a 3+-block last item: the two steps before
                    # it write no position, so no acquire has waited for the PV group;
                    # S(r - 2) is taken back once the PV group has read it
                    if (k + 1 == n_my) & (g + 1 == nblk) & (nblk >= 3):
                        _wait_first_bar(sfree)
                tl.store(tle.gpu.local_ptr(sS.slot(r % NS)), s)
                _arrive_bar_slot(ready, r % 2)
                r += 1
                d = g + 2
                if d < nblk:
                    _pipe_write_kv(
                        writer, kv, nx2, SKV, p + 2, stride_kvn, BK, BD, TD, KV_I64
                    )
                elif has_next:
                    if d == nblk:
                        _pipe_write_q(
                            writer,
                            q,
                            n_tok,
                            n_h0,
                            p + 2,
                            stride_qm,
                            stride_qh,
                            BH,
                            BK,
                            BD,
                            TD,
                        )
                    else:
                        _pipe_write_kv(
                            writer,
                            kv,
                            n_a0,
                            SKV,
                            p + 2,
                            stride_kvn,
                            BK,
                            BD,
                            TD,
                            KV_I64,
                        )
                p += 1
                cur = nx1
                nx1 = nx2
                nx2 = _load_ids(t_row, g + 3, ln, BK)
            tok, h0, lo, ln, nblk = n_tok, n_h0, n_lo, n_ln, n_nblk
            t_row = n_row
            a0 = n_a0

    @triton.jit
    def _pipe_pv_group(
        pv_reader,
        sS,
        ready,
        sfree,
        topk_length,
        output,
        max_logits,
        lse,
        attn_sink,
        o_part,
        ml_part,
        pid,
        grid,
        n_my,
        TOPK,
        nsplit,
        chunk,
        sm_scale_log2,
        stride_om,
        stride_oh,
        stride_mm,
        stride_lm,
        NHB: tl.constexpr,
        HAVE_TOPK_LENGTH: tl.constexpr,
        HAVE_ATTN_SINK: tl.constexpr,
        PARTIAL: tl.constexpr,
        HQ: tl.constexpr,
        BH: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
        NS: tl.constexpr,
        M_FLOOR: tl.constexpr,
        RESCALE_THR: tl.constexpr,
    ):
        """_pv_group with the KV ring as a pipe: the V of position pos + j is read
        from the slot that wait(pos + j) returns and released after the last dot.
        With two S slots the QK group's final write waits on SFREE for the read of
        the block two before it (see _pipe_qk_group)."""
        HB: tl.constexpr = BD // 2
        offs_h = tl.arange(0, BH)
        r = 0
        pos = 0
        for k in range(n_my):
            tok, h0, split, lo, ln, nblk = _item_of(
                k,
                pid,
                grid,
                n_my,
                topk_length,
                TOPK,
                nsplit,
                chunk,
                NHB,
                BH,
                BK,
                HAVE_TOPK_LENGTH,
            )
            # the Q position is read by the QK group only: skip it
            pv_reader.wait(pos)
            pv_reader.release(pos)
            pos += 1
            m_i = tl.full([BH], M_FLOOR, dtype=tl.float32)  # reference max of P
            # true max (max_logits) per row and key residue mod 4, reduced per item
            m_max = tl.full([BH, 4], M_FLOOR, dtype=tl.float32)
            l_i = tl.zeros([BH], dtype=tl.float32)
            # O (BH x 512) as four BH x 128 accumulators: smaller dot tiles
            acc0 = tl.zeros([BH, HB], dtype=tl.float32)
            acc1 = tl.zeros([BH, HB], dtype=tl.float32)
            acc2 = tl.zeros([BH, HB], dtype=tl.float32)
            acc3 = tl.zeros([BH, HB], dtype=tl.float32)
            for j in range(nblk):
                rr = r + j
                _wait_bar_slot(ready, rr % 2)
                s = tl.load(tle.gpu.local_ptr(sS.slot(rr % NS)))
                if NS == 1:
                    if (k + 1 < n_my) | (j + 1 < nblk):
                        tle.gpu.barrier_arrive(sfree[0])
                else:
                    # the block two before the final one of the last item
                    if (k + 1 == n_my) & (j + 3 == nblk):
                        tle.gpu.barrier_arrive(sfree[0])
                pb, m_i, m_max, l_i, acc0, acc1, acc2, acc3 = _softmax_step(
                    s,
                    sm_scale_log2,
                    m_i,
                    m_max,
                    l_i,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    BH,
                    BK,
                    NS,
                    RESCALE_THR,
                )
                vs = pv_reader.wait(pos + j).slot
                acc0 = _pv_dot(pb, vs.k0, 0, acc0, BD)
                acc1 = _pv_dot(pb, vs.k0, HB, acc1, BD)
                acc2 = _pv_dot(pb, vs.k1, 0, acc2, BD)
                acc3 = _pv_dot(pb, vs.k1, HB, acc3, BD)
                pv_reader.release(pos + j)
            pos += nblk
            r += nblk
            _store_item(
                tok,
                h0,
                split,
                offs_h,
                m_i * tl.where(sm_scale_log2 > 0.0, sm_scale_log2, 1.0),
                m_max * tl.where(sm_scale_log2 > 0.0, sm_scale_log2, 1.0),
                l_i,
                acc0,
                acc1,
                acc2,
                acc3,
                output,
                max_logits,
                lse,
                attn_sink,
                o_part,
                ml_part,
                nsplit,
                stride_om,
                stride_oh,
                stride_mm,
                stride_lm,
                HAVE_ATTN_SINK,
                PARTIAL,
                HQ,
                BD,
                NS,
            )

    @triton.jit
    def _mla_kernel_pipe(
        q,
        kv,
        indices,
        attn_sink,
        topk_length,
        sm_scale_log2,
        output,
        max_logits,
        lse,
        o_part,
        ml_part,
        stride_qm,
        stride_qh,
        stride_kvn,
        stride_tm,
        stride_om,
        stride_oh,
        stride_mm,
        stride_lm,
        SKV,
        TOPK,
        n_items,
        nsplit,
        chunk,
        HQ: tl.constexpr,
        DQK: tl.constexpr,
        HAVE_ATTN_SINK: tl.constexpr,
        HAVE_TOPK_LENGTH: tl.constexpr,
        PARTIAL: tl.constexpr,
        BK: tl.constexpr,
        M_FLOOR: tl.constexpr,
        RESCALE_THR: tl.constexpr,
        QK_WARPS: tl.constexpr,
        PV_WARPS: tl.constexpr,
        KV_I64: tl.constexpr,
        BH: tl.constexpr,
    ):
        """_mla_kernel with the KV ring as a tle.pipe (see _pipe_qk_group)."""
        BD: tl.constexpr = 256
        NKV: tl.constexpr = 3  # KV ring
        TD: tl.constexpr = DQK - 2 * BD
        NS: tl.constexpr = 1 if TD > 0 else 2
        TDA: tl.constexpr = TD if TD > 0 else 16  # placeholders without a tail
        NHB: tl.constexpr = HQ // BH
        pid = tl.program_id(0)
        grid = tl.num_programs(0)
        n_my = tl.cdiv(n_items - pid, grid)
        sK0 = tle.gpu.alloc(
            [NKV, BK, BD],
            dtype=tl.bfloat16,
            layout=_ring_layout(8, 16),
            scope=tle.gpu.smem,
        )
        sK1 = tle.gpu.alloc(
            [NKV, BK, BD],
            dtype=tl.bfloat16,
            layout=_ring_layout(8, 16),
            scope=tle.gpu.smem,
        )
        sKT = tle.gpu.alloc(
            [NKV, BK, TDA],
            dtype=tl.bfloat16,
            layout=_ring_layout(8, 8),
            scope=tle.gpu.smem,
        )
        sS = tle.gpu.alloc(
            [NS, BH, BK],
            dtype=tl.float32,
            layout=_ring_layout(4, 8),
            scope=tle.gpu.smem,
        )
        sQT = tle.gpu.alloc(
            [BH, TDA],
            dtype=tl.bfloat16,
            layout=_tile_layout(8, 8),
            scope=tle.gpu.smem,
        )
        if TD > 0:
            kv_pipe = tle.pipe(
                capacity=NKV,
                name="kv",
                readers=("qk", "pv"),
                k0=sK0,
                k1=sK1,
                kt=sKT,
            )
        else:
            kv_pipe = tle.pipe(
                capacity=NKV, name="kv", readers=("qk", "pv"), k0=sK0, k1=sK1
            )
        NTHR: tl.constexpr = (QK_WARPS + PV_WARPS) * 32
        ready = tle.gpu.alloc_barriers(2, arrive_count=NTHR)
        sfree = tle.gpu.alloc_barriers(1, arrive_count=NTHR)
        tle.gpu.warp_specialize(
            [
                (
                    _pipe_qk_group,
                    (
                        q,
                        kv,
                        indices,
                        topk_length,
                        kv_pipe.writer(),
                        kv_pipe.reader("qk"),
                        sQT,
                        sS,
                        ready,
                        sfree,
                        pid,
                        grid,
                        n_my,
                        TOPK,
                        nsplit,
                        chunk,
                        SKV,
                        sm_scale_log2,
                        stride_qm,
                        stride_qh,
                        stride_kvn,
                        stride_tm,
                        NHB,
                        HAVE_TOPK_LENGTH,
                        BH,
                        BK,
                        BD,
                        TD,
                        NS,
                        KV_I64,
                    ),
                ),
                (
                    _pipe_pv_group,
                    (
                        kv_pipe.reader("pv"),
                        sS,
                        ready,
                        sfree,
                        topk_length,
                        output,
                        max_logits,
                        lse,
                        attn_sink,
                        o_part,
                        ml_part,
                        pid,
                        grid,
                        n_my,
                        TOPK,
                        nsplit,
                        chunk,
                        sm_scale_log2,
                        stride_om,
                        stride_oh,
                        stride_mm,
                        stride_lm,
                        NHB,
                        HAVE_TOPK_LENGTH,
                        HAVE_ATTN_SINK,
                        PARTIAL,
                        HQ,
                        BH,
                        BK,
                        BD,
                        NS,
                        M_FLOOR,
                        RESCALE_THR,
                    ),
                ),
            ],
            [PV_WARPS],
            [256],  # requested registers of the PV group; PPU ignores them
        )

    @triton.jit
    def _mla_kernel(
        q,
        kv,
        indices,
        attn_sink,
        topk_length,
        sm_scale_log2,
        output,
        max_logits,
        lse,
        o_part,
        ml_part,
        stride_qm,
        stride_qh,
        stride_kvn,
        stride_tm,
        stride_om,
        stride_oh,
        stride_mm,
        stride_lm,
        SKV,
        TOPK,
        n_items,
        nsplit,
        chunk,
        HQ: tl.constexpr,
        DQK: tl.constexpr,
        HAVE_ATTN_SINK: tl.constexpr,
        HAVE_TOPK_LENGTH: tl.constexpr,
        PARTIAL: tl.constexpr,
        BK: tl.constexpr,
        M_FLOOR: tl.constexpr,
        RESCALE_THR: tl.constexpr,
        QK_WARPS: tl.constexpr,
        PV_WARPS: tl.constexpr,
        KV_I64: tl.constexpr,
        BH: tl.constexpr,
    ):
        """Persistent CTA: work items pid, pid + grid, ... (see the module docstring).
        Shared memory: KV ring sK0 / sK1 (dims 0 .. 255 / 256 .. 511), K-tail ring
        sKT and Q tail sQT (DQK = 576), scores sS, key index ring sIdx."""
        BD: tl.constexpr = 256
        NKV: tl.constexpr = 3  # KV ring
        NIDX: tl.constexpr = 8  # index ring
        TD: tl.constexpr = DQK - 2 * BD
        # S slots: 2, or 1 with the K tail (its room holds the Q tail; the QK group
        # then waits until the PV group has read S)
        NS: tl.constexpr = 1 if TD > 0 else 2
        TDA: tl.constexpr = TD if TD > 0 else 16  # placeholders without a tail
        NHB: tl.constexpr = HQ // BH
        pid = tl.program_id(0)
        grid = tl.num_programs(0)
        n_my = tl.cdiv(n_items - pid, grid)
        sK0 = tle.gpu.alloc(
            [NKV, BK, BD],
            dtype=tl.bfloat16,
            layout=_ring_layout(8, 16),
            scope=tle.gpu.smem,
        )
        sK1 = tle.gpu.alloc(
            [NKV, BK, BD],
            dtype=tl.bfloat16,
            layout=_ring_layout(8, 16),
            scope=tle.gpu.smem,
        )
        sS = tle.gpu.alloc(
            [NS, BH, BK],
            dtype=tl.float32,
            layout=_ring_layout(4, 8),
            scope=tle.gpu.smem,
        )
        sKT = tle.gpu.alloc(
            [2, BK, TDA],
            dtype=tl.bfloat16,
            layout=_ring_layout(8, 8),
            scope=tle.gpu.smem,
        )
        sQT = tle.gpu.alloc(
            [BH, TDA],
            dtype=tl.bfloat16,
            layout=_tile_layout(8, 8),
            scope=tle.gpu.smem,
        )
        sIdx = tle.gpu.alloc(
            [NIDX, BK], dtype=tl.int32, layout=_tile_layout(1, 1), scope=tle.gpu.smem
        )
        NTHR: tl.constexpr = (QK_WARPS + PV_WARPS) * 32
        ready = tle.gpu.alloc_barriers(2, arrive_count=NTHR)
        free = tle.gpu.alloc_barriers(2, arrive_count=NTHR)
        qkbar = tle.gpu.alloc_barriers(1, arrive_count=QK_WARPS * 32)
        sfree = tle.gpu.alloc_barriers(1, arrive_count=NTHR)
        tle.gpu.warp_specialize(
            [
                (
                    _qk_group,
                    (
                        q,
                        kv,
                        indices,
                        topk_length,
                        sK0,
                        sK1,
                        sKT,
                        sQT,
                        sS,
                        sIdx,
                        ready,
                        free,
                        qkbar,
                        sfree,
                        pid,
                        grid,
                        n_my,
                        TOPK,
                        nsplit,
                        chunk,
                        SKV,
                        sm_scale_log2,
                        stride_qm,
                        stride_qh,
                        stride_kvn,
                        stride_tm,
                        NHB,
                        HAVE_TOPK_LENGTH,
                        BH,
                        BK,
                        BD,
                        NKV,
                        TD,
                        NIDX,
                        NS,
                        KV_I64,
                    ),
                ),
                (
                    _pv_group,
                    (
                        sK0,
                        sK1,
                        sS,
                        ready,
                        free,
                        sfree,
                        topk_length,
                        output,
                        max_logits,
                        lse,
                        attn_sink,
                        o_part,
                        ml_part,
                        pid,
                        grid,
                        n_my,
                        TOPK,
                        nsplit,
                        chunk,
                        sm_scale_log2,
                        stride_om,
                        stride_oh,
                        stride_mm,
                        stride_lm,
                        NHB,
                        HAVE_TOPK_LENGTH,
                        HAVE_ATTN_SINK,
                        PARTIAL,
                        HQ,
                        BH,
                        BK,
                        BD,
                        NKV,
                        NS,
                        M_FLOOR,
                        RESCALE_THR,
                    ),
                ),
            ],
            [PV_WARPS],
            [256],  # requested registers of the PV group; PPU ignores them
        )


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "off", "no"}


def _decode_pipeline_ring() -> str:
    """The KV ring of the TLE kernel, read at every call: "asm" (cp.async inline
    assembly, the faster one on the measured PPU workloads) or "pipe" (tle.pipe
    stages, FLAGGEMS_FLASHMLA_SPARSE_PIPE=1)."""
    return "pipe" if _env_flag("FLAGGEMS_FLASHMLA_SPARSE_PIPE", False) else "asm"


@functools.lru_cache(maxsize=None)
def _pipeline_ring_supported(ring: str) -> bool:
    """Whether the compiler accepts the primitives the ring needs."""
    return _pipeline_tle_api is not None and _pipeline_tle_api.is_tle_supported(
        _TLE_PRIMITIVES_BY_RING[ring]
    )


def _decode_pipeline_enabled(ring: str) -> bool:
    """The environment switch, read at every call like the generic operator's, and
    the compiler's support of the ring."""
    return _env_flag("FLAGGEMS_FLASHMLA_SPARSE_TLE", True) and _pipeline_ring_supported(
        ring
    )


@functools.lru_cache(maxsize=None)
def _pipeline_sm_count(device_index: int) -> int:
    props = torch_device_fn.get_device_properties(device_index)
    return MMA_SM_COUNT.get(props.name, props.multi_processor_count)


@functools.lru_cache(maxsize=1024)
def _plan_decode_pipeline(
    sq: int, hq: int, dqk: int, topk: int, n_sm: int
) -> Tuple[int, int, int]:
    """(nsplit, chunk, head_block): an item is `head_block` heads of one token over
    `chunk` key blocks. Persistent CTAs run the items round robin, so the cost is that
    of the busiest CTA; fewer heads per item and TOPK splits spread few tokens over the
    SMs."""
    nblk = max(1, triton.cdiv(topk, BLOCK_K))
    best = None
    for bh in (64, 32, 16):
        key = (dqk, bh)
        for nsplit in range(1, min(nblk, MAX_SPLIT) + 1):
            chunk = triton.cdiv(nblk, nsplit)
            if triton.cdiv(nblk, chunk) != nsplit:
                continue
            per_cta = triton.cdiv(sq * nsplit * (hq // bh), n_sm)
            cost = FILL_US[key] + per_cta * (ITEM_US[key] + chunk * BLOCK_US[key])
            if nsplit > 1:
                cost += COMBINE_US + COMBINE_ROW_US * sq * nsplit * hq
            if best is None or cost < best[0]:
                best = (cost, nsplit, chunk, bh)
    return best[1:]


def _check_decode_pipeline_inputs(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    d_v: int,
    attn_sink: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
) -> None:
    """Validate the contiguous views consumed by the decode pipeline."""
    assert q.is_contiguous() and kv.is_contiguous() and indices.is_contiguous()
    assert (
        q.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and indices.dtype == torch.int32
    )
    SQ, HQ, DQK = q.shape
    SKV, HKV, _ = kv.shape

    assert d_v == 512, "Unsupported d_v"
    assert kv.shape[-1] == DQK
    _, _, TOPK = indices.shape
    assert indices.shape == (SQ, HKV, TOPK)
    if attn_sink is not None:
        assert attn_sink.is_contiguous()
        assert attn_sink.dtype == torch.float32
        assert attn_sink.shape == (HQ,), "attn_sink error shape"
    if topk_length is not None:
        assert topk_length.is_contiguous()
        assert topk_length.dtype == torch.int32
        assert topk_length.shape == (SQ,), "topk_length error shape"

    # check from FlashMLA
    assert HKV == 1, "h_kv is expected to be 1"
    assert HQ == 64 or HQ == 128, "Unsupported h_q"
    assert DQK == 576 or DQK == 512, "Unsupported d_qk"


def _can_use_decode_pipeline(q: torch.Tensor, kv: torch.Tensor, ring: str) -> bool:
    """Check pipeline compiler capabilities and vector-copy alignment."""
    return (
        _decode_pipeline_enabled(ring)
        and q.data_ptr() % 16 == 0
        and kv.data_ptr() % 16 == 0
    )


def _launch_decode_pipeline(
    q,
    kv,
    indices,
    sm_scale,
    *,
    output,
    lse,
    max_logits,
    attn_sink=None,
):
    """Warp-group kernels writing caller-owned decode buffers.

    q/kv/indices are contiguous no-copy views supplied by the decode adapter.
    The host plan distributes TOPK splits across persistent CTAs.
    """
    _check_decode_pipeline_inputs(q, kv, indices, 512, attn_sink, None)
    sq, hq, dqk = q.shape
    for tensor, shape, dtype in (
        (output, (sq, hq, 512), torch.bfloat16),
        (lse, (sq, hq), torch.float32),
        (max_logits, (sq, hq), torch.float32),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != shape
            or tensor.dtype != dtype
            or tensor.device != q.device
            or not tensor.is_contiguous()
        ):
            raise ValueError("Invalid preallocated sparse-pipeline output")
    if any(t.device != q.device for t in (kv, indices)):
        raise ValueError("Sparse-pipeline inputs must share a device")
    read_only = (q, kv, indices) + ((attn_sink,) if attn_sink is not None else ())
    outputs = (output, lse, max_logits)
    for index, destination in enumerate(outputs):
        if any(torch._C._overlaps(destination, source) for source in read_only):
            raise ValueError("Sparse-pipeline output aliases an input")
        if any(torch._C._overlaps(destination, other) for other in outputs[:index]):
            raise ValueError("Sparse-pipeline outputs alias each other")
    ring = _decode_pipeline_ring()
    if not _can_use_decode_pipeline(q, kv, ring):
        raise NotImplementedError(
            "The decode pipeline requires complete PPU TLE support"
        )
    if output.data_ptr() % 16:
        raise NotImplementedError(
            "The first decode-pipeline route requires aligned output"
        )
    if sq == 0:
        return output, max_logits, lse
    device_index = q.device.index
    if device_index is None:
        device_index = torch_device_fn.current_device()
    n_sm = _pipeline_sm_count(device_index)
    topk = indices.shape[2]
    nsplit, chunk, bh = _plan_decode_pipeline(sq, hq, dqk, topk, n_sm)
    if nsplit > 1:
        o_part = torch.empty(
            (sq * nsplit * hq, 512), device=q.device, dtype=torch.float32
        )
        ml_part = torch.empty(
            (sq * nsplit * hq, 2), device=q.device, dtype=torch.float32
        )
    else:
        o_part = ml_part = max_logits
    n_items = sq * nsplit * (hq // bh)
    common = dict(
        HQ=hq,
        DQK=dqk,
        HAVE_ATTN_SINK=attn_sink is not None,
        HAVE_TOPK_LENGTH=False,
        PARTIAL=nsplit > 1,
        BH=bh,
        M_FLOOR=M_FLOOR,
    )
    args = [
        q,
        kv,
        indices,
        attn_sink if attn_sink is not None else max_logits,
        indices,
        sm_scale * LOG2E,
        output,
        max_logits,
        lse,
        o_part,
        ml_part,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        indices.stride(0),
        output.stride(0),
        output.stride(1),
        max_logits.stride(0),
        lse.stride(0),
        kv.shape[0],
        topk,
    ]
    with torch_device_fn.device(q.device):
        kernel = _mla_kernel_pipe if ring == "pipe" else _mla_kernel
        kernel[(min(n_items, n_sm),)](
            *args,
            n_items,
            nsplit,
            chunk,
            **common,
            BK=BLOCK_K,
            RESCALE_THR=RESCALE_THR,
            QK_WARPS=GROUP_WARPS,
            PV_WARPS=GROUP_WARPS,
            KV_I64=kv.numel() >= 2**31,
            num_warps=GROUP_WARPS,
            num_stages=1,
        )
        if nsplit > 1:
            _combine_kernel[(sq * hq // _PIPELINE_COMBINE_HEADS,)](
                o_part,
                ml_part,
                attn_sink,
                output,
                max_logits,
                lse,
                output.stride(0),
                output.stride(1),
                max_logits.stride(0),
                lse.stride(0),
                HQ=hq,
                DV=512,
                NSPLIT=nsplit,
                HAVE_ATTN_SINK=attn_sink is not None,
                BHC=_PIPELINE_COMBINE_HEADS,
                num_warps=4,
                num_stages=1,
            )
    return output, max_logits, lse


# Revision of the pipeline metadata ownership/plan contract.
_PIPELINE_METADATA_VERSION = 1


def uses_decode_pipeline(q, kv, out):
    """Metadata-only specialization; other inputs use the unchanged Gems code."""
    batch = q.shape[0]
    return (
        (batch == 8 or batch >= 12)
        and q.is_contiguous()
        and kv.is_contiguous()
        and q.data_ptr() % 16 == 0
        and kv.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
    )


def _pipeline_owner_key(q, batch, topk):
    return (
        "thead-v32-bf16-pipeline",
        batch,
        topk,
        64,
        576,
        512,
        q.device.type,
        q.device.index,
        _PIPELINE_METADATA_VERSION,
    )


def _validate_pipeline_metadata(q, batch, topk, sched_meta):
    """Preserve legacy ownership checks without launching an unused schedule.

    The pipeline uses a pure host plan and newly allocated partials;
    no values/outputs are cached in metadata. Legacy buffers are validated,
    retained and never read by the pipeline. A later fallback can reuse them.
    """
    owner = _pipeline_owner_key(q, batch, topk)
    if sched_meta is None:
        return owner
    if not all(
        hasattr(sched_meta, name) for name in ("tile_scheduler_metadata", "num_splits")
    ):
        raise ValueError("BF16 schedule metadata must expose candidate storage")
    existing_owner = getattr(sched_meta, "_thead_v32_bf16_pipeline_owner", None)
    if existing_owner is not None and existing_owner != owner:
        raise ValueError("BF16 pipeline metadata shape/config/device or owner changed")
    metadata = sched_meta.tile_scheduler_metadata
    split_prefix = sched_meta.num_splits
    existing_key = getattr(sched_meta, "_thead_v32_bf16_schedule_key", None)
    if metadata is None and split_prefix is None and existing_key is None:
        return owner
    fragment_slots = fragment_schedule_slots(batch, topk)
    static_b8 = uses_static_b8_schedule(batch, topk)
    key = (
        "thead-v32-bf16-static-b8-lpt24-v1" if static_b8 else "thead-v32-bf16-v1",
        batch,
        topk,
        PARTS,
        64,
        SCHEDULE_OVERHEAD,
        q.device.type,
        q.device.index,
    )
    if fragment_slots:
        key += ("fragment-lpt-v1", fragment_slots)
    allowed_keys = (key,)
    if uses_whole_requests(batch):
        wide_key = list(key[:8])
        wide_key[4] = 128
        wide_key.append("whole-request-bk128-group4-v1")
        allowed_keys += (tuple(wide_key),)
    if existing_key not in allowed_keys:
        raise ValueError("BF16 schedule is unowned or its shape/config/device changed")
    if static_b8:
        # An unaligned B8 call uses the static legacy schedule without device
        # buffers. The same metadata may return to the aligned pipeline later.
        if metadata is not None or split_prefix is not None:
            raise ValueError("Static BF16 schedule must not carry device buffers")
        return owner
    for tensor, shape in (
        (metadata, (PARTS + fragment_slots, 8)),
        (split_prefix, (batch + 1,)),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.int32
            or tuple(tensor.shape) != shape
            or tensor.device != q.device
            or not tensor.is_contiguous()
        ):
            raise ValueError("Invalid BF16 schedule storage")
    return owner


def sparse_decode_v32_bf16_thead(
    q, kv, indices, *, attn_sink, out, lse, sm_scale, sched_meta=None
):
    """BF16 warp-group pipeline writing the existing BF16/FP32 output buffers."""
    if (
        out is None
        or lse is None
        or not can_use_v32_bf16_thead(q, kv, indices, out, lse, attn_sink=attn_sink)
    ):
        raise NotImplementedError("Unsupported PPU V32 BF16 sparse-decode contract")
    if type(sm_scale) not in (int, float) or not math.isfinite(sm_scale):
        raise NotImplementedError("BF16 softmax scale must be a finite host number")
    batch, topk = q.shape[0], indices.shape[-1]
    existing_owner = getattr(sched_meta, "_thead_v32_bf16_pipeline_owner", None)
    if existing_owner is not None and existing_owner != _pipeline_owner_key(
        q, batch, topk
    ):
        raise ValueError("BF16 pipeline metadata shape/config/device or owner changed")
    if not uses_decode_pipeline(q, kv, out):
        return _legacy_sparse_decode_v32_bf16_thead(
            q,
            kv,
            indices,
            attn_sink=attn_sink,
            out=out,
            lse=lse,
            sm_scale=sm_scale,
            sched_meta=sched_meta,
        )
    owner = _validate_pipeline_metadata(q, batch, topk, sched_meta)
    ring = _decode_pipeline_ring()
    if not _can_use_decode_pipeline(q, kv, ring):
        # Fail closed for an eligible benchmark shape: plain Triton is not the
        # requested warp-group pipeline and must not be silently measured as it.
        raise NotImplementedError("Complete PPU TLE pipeline support is required")
    q3 = q.view(batch, 64, 576)
    kv3 = kv.view(-1, 1, 576)
    out3 = out.view(batch, 64, 512)
    lse2 = lse.view(batch, 64)
    max_logits = torch.empty((batch, 64), dtype=torch.float32, device=q.device)
    _launch_decode_pipeline(
        q3,
        kv3,
        indices,
        sm_scale,
        output=out3,
        lse=lse2,
        max_logits=max_logits,
        attn_sink=attn_sink,
    )
    if sched_meta is not None:
        sched_meta._thead_v32_bf16_pipeline_owner = owner
