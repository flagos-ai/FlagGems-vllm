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

"""GLM V32 sparse decode with direct BF16 KV for T-Head PPU.

Derived from FlagGems-vllm PR911, commit 2496b0cc5f43c32806dab499c7ce17c017bc3d03.
The original online softmax and merge semantics are retained. BF16-specific
changes use independent 128-column panels, deferred denominator reduction,
compact stores, path-specific KV prefetch, and one CTA per whole request.
The measured PPU specialization adds shape-selected KV cache policy, direct
MMA-row LSE stores, fixed B2 partition addressing, ordered B8 merge unrolling,
and length-sorted independent fragments for the measured PR batch matrix.
B8 uses 24 independently scheduled original partials; no split boundary or merge
order changes. PR cold-cache measurements select L2-cache loads for the tested
small batches and extend fragment scheduling and group4 row maxima.
Moderate-pool whole-request paths use 128-key tiles with N64 register-plane
row maxima; other paths retain the measured 64-key tiles and existing schedules.
KV uses 576 BF16 values per token: NoPE512 (also V), then RoPE64. No FP8 conversion,
scale loads or native/torch-compute fallback occurs on this path. The initial
fixed configuration is inherited from the FP8 implementation; it is not a
claim of optimal BF16 tuning. NVIDIA autotune is out of scope for this PPU path.
"""
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

HEADS = tl.constexpr(64)
NOPE_DIM = tl.constexpr(512)  # d_v as well: V is the NoPE block
PANEL_DIM = tl.constexpr(128)
ROPE_DIM = tl.constexpr(64)
TOKEN_ELEMENTS = tl.constexpr(576)
# Initial PR911 tile size; BF16 tuning requires separate measurements.
BLOCK_N = tl.constexpr(64)
LN2 = tl.constexpr(0.6931471805599453)
LOG2E = 1.4426950408889634
# Initial persistent partition count inherited from PR911.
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


def sparse_decode_v32_bf16_thead(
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


# The old implementation remains a genuine Gems path for ineligible layouts.
_legacy_sparse_decode_v32_bf16_thead = sparse_decode_v32_bf16_thead
_PR1049_PIPELINE_MODULE = None
_PR1049_PIPELINE_SHA256 = (
    "2b2e0c7e2763c9de434eb02300ab0d40ec3f5ab65b0ad58af7bc2245a47c19e3"
)
_PR1049_PIPELINE_FILE = "pr1049_safe_pipeline.py"


def _load_pr1049_pipeline():
    """Load only the hash-pinned sibling copied with this frozen backend."""
    global _PR1049_PIPELINE_MODULE
    if _PR1049_PIPELINE_MODULE is None:
        source = Path(__file__).resolve().with_name(_PR1049_PIPELINE_FILE)
        if not source.is_file():
            raise RuntimeError("Missing frozen PR1049 dependency: " + str(source))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != _PR1049_PIPELINE_SHA256:
            raise RuntimeError("The frozen PR1049 dependency changed")
        name = "_flaggems_safe_pr1049_" + digest[:16]
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _PR1049_PIPELINE_MODULE = module
    return _PR1049_PIPELINE_MODULE


def uses_pr1049_pipeline(q, kv, out):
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


def _pr1049_owner_key(q, batch, topk):
    return (
        "pr1049-safe-inf-no-lazy-v1",
        batch,
        topk,
        64,
        576,
        512,
        q.device.type,
        q.device.index,
        _PR1049_PIPELINE_SHA256,
    )


def _validate_pr1049_metadata(q, batch, topk, sched_meta):
    """Preserve legacy ownership checks without launching an unused schedule.

    The pipeline uses PR1049's pure host plan and newly allocated partials;
    no values/outputs are cached in metadata. Legacy buffers are validated,
    retained and never read by the pipeline. A later fallback can reuse them.
    """
    owner = _pr1049_owner_key(q, batch, topk)
    if sched_meta is None:
        return owner
    if not all(
        hasattr(sched_meta, name) for name in ("tile_scheduler_metadata", "num_splits")
    ):
        raise ValueError("BF16 schedule metadata must expose candidate storage")
    existing_owner = getattr(sched_meta, "_pr1049_bf16_decode_owner", None)
    if existing_owner is not None and existing_owner != owner:
        raise ValueError("PR1049 metadata shape/config/device or owner changed")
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
    """Guarded PR1049 pipeline writing the existing BF16/FP32 output buffers."""
    if (
        out is None
        or lse is None
        or not can_use_v32_bf16_thead(q, kv, indices, out, lse, attn_sink=attn_sink)
    ):
        raise NotImplementedError("Unsupported PPU V32 BF16 sparse-decode contract")
    if type(sm_scale) not in (int, float) or not math.isfinite(sm_scale):
        raise NotImplementedError("BF16 softmax scale must be a finite host number")
    batch, topk = q.shape[0], indices.shape[-1]
    existing_owner = getattr(sched_meta, "_pr1049_bf16_decode_owner", None)
    if existing_owner is not None and existing_owner != _pr1049_owner_key(
        q, batch, topk
    ):
        raise ValueError("PR1049 metadata shape/config/device or owner changed")
    if not uses_pr1049_pipeline(q, kv, out):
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
    owner = _validate_pr1049_metadata(q, batch, topk, sched_meta)
    pipeline = _load_pr1049_pipeline()
    ring = pipeline._flash_mla_sparse_ring()
    if not pipeline._can_use_tle_flash_mla_sparse_fwd(q, kv, ring):
        # Fail closed for an eligible benchmark shape: plain Triton is not the
        # requested warp-group pipeline and must not be silently measured as it.
        raise NotImplementedError("Complete PR1502 TLE capability is required")
    q3 = q.view(batch, 64, 576)
    kv3 = kv.view(-1, 1, 576)
    out3 = out.view(batch, 64, 512)
    lse2 = lse.view(batch, 64)
    max_logits = torch.empty((batch, 64), dtype=torch.float32, device=q.device)
    pipeline.launch_sparse_pipeline_into(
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
        sched_meta._pr1049_bf16_decode_owner = owner
