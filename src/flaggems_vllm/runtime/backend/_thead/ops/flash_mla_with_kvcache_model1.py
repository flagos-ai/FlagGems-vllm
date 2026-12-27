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

"""MODEL1 sparse decode with an FP8 KV cache for T-Head PPU (FlagTree TLE).

Two kernels, over the shared ``combine``: ``_schedule`` lays every request's
64-token tiles (main topk tiles, then extra tiles) end to end and splits them
over PARTS partitions, and ``_attention`` runs one partition per program,
keeping an online softmax over the 64 heads. The schedule is computed on the
first call with a given FlashMLASchedMeta and reused by later calls with the
same object, which holds the lengths in topk_length fixed (see the host code).

KV cache layout (MODEL1 FP8): per page, ``page_size`` tokens of 576 bytes
(448 e4m3 NoPE values, then 64 BF16 RoPE values), followed by 8 bytes per
token (7 ue8m0 scales for the seven 64-wide NoPE groups, 1 pad byte).
"""
import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_common import (
    BLOCK_N,
    COMBINE_HEADS,
    COMBINE_WARPS,
    HEAD_DIM,
    HEADS,
    LN2,
    LOG2E,
    PARTS,
    choose_tail_splits,
    combine,
    combine_bf16_flat,
    get_or_build_schedule,
    get_partial_bf16_scratch,
    get_partial_scratch,
    sink_factor,
)

NOPE_DIM = tl.constexpr(448)
TOKEN_BYTES = tl.constexpr(576)
SCALE_BYTES = tl.constexpr(8)
# Cost of starting a request, in tiles, when balancing partitions: a partition
# that also starts a request (Q load, first tile, final write) gets fewer tiles.
SCHEDULE_OVERHEAD = 5


@triton.jit
def _tile_tokens(
    t,
    in_range,
    main_tiles,
    main_indices,
    extra_indices,
    length,
    extra_length,
    TOPK: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
):
    """Token ids of tile t (main tiles first, then extra tiles) and which are valid."""
    is_main = t < main_tiles
    position = tl.where(is_main, t, t - main_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    token = tl.load(
        tl.where(is_main, main_indices, extra_indices) + position,
        (position < tl.where(is_main, TOPK, EXTRA_TOPK)) & in_range,
        other=-1,
    )
    valid = (
        (position < tl.where(is_main, length, extra_length)) & (token >= 0) & in_range
    )
    return token, valid


@triton.jit
def _tile_bytes(
    t,
    token,
    valid,
    main_tiles,
    cache,
    page_stride,
    extra_cache,
    extra_page_stride,
    PAGE_SHIFT: tl.constexpr,
    EXTRA_PAGE_SHIFT: tl.constexpr,
):
    """Load tile t's raw bytes: the first 512 bytes of each token (448 e4m3 used),
    its 64 BF16 RoPE values, and its 8 scale bytes as one int64."""
    d = tl.arange(0, HEAD_DIM)
    is_main = t < main_tiles
    # A select between constant page sizes keeps the divisibility of the
    # addresses visible to the compiler, so the loads stay vectorized.
    page_size = tl.where(is_main, 1 << PAGE_SHIFT, 1 << EXTRA_PAGE_SHIFT)
    page = (token >> tl.where(is_main, PAGE_SHIFT, EXTRA_PAGE_SHIFT)).to(tl.int64)
    slot = token & (page_size - 1)
    row = tl.where(is_main, cache, extra_cache) + page * tl.where(
        is_main, page_stride, extra_page_stride
    )
    data = row + slot * TOKEN_BYTES
    # Each valid token spans 576 bytes (448 NoPE + 128 RoPE), so reading 512
    # bytes stays in-bounds; columns [448, 512) are overwritten by RoPE below.
    raw = tl.load(data[:, None] + d[None, :], valid[:, None], other=0)
    # BF16 pointer plus element offsets (not byte offsets) so the loads vectorize.
    rope = tl.load(
        (data + NOPE_DIM).to(tl.pointer_type(tl.bfloat16))[:, None]
        + tl.arange(0, 64)[None, :],
        valid[:, None],
        other=0.0,
    )
    scales = tl.load(
        (row + TOKEN_BYTES * page_size + slot * SCALE_BYTES).to(
            tl.pointer_type(tl.int64)
        ),
        valid,
        other=0,
    )
    return raw, rope, scales


@triton.jit
def _dequant(raw, rope, scales):
    """[64, 512] BF16 tile: e4m3 NoPE values times their group's ue8m0 scale, then RoPE."""
    g = tl.arange(0, 8)
    exponent = (scales[:, None] >> (8 * g[None, :]).to(tl.int64)) & 255
    scale = (exponent.to(tl.int32) << 23).to(tl.float32, bitcast=True).to(tl.bfloat16)
    scale = tl.reshape(
        tl.broadcast_to(scale[:, :, None], (BLOCK_N, 8, 64)), (BLOCK_N, HEAD_DIM)
    )
    # e4m3 x4 -> bf16 x4 times a power-of-two scale, with integer and bf16x2
    # operations: the 3 mantissa and 4 exponent bits are placed at their BF16
    # positions with the exponent bias raised by 120 (normal values come out
    # exact), subnormals are fixed with min(2x - 2^-6, x), then the scale is
    # applied, the sign is added, and the lanes are put back in order.
    # The backend's own e4m3 conversion is a long software sequence on this
    # target (capability 8.0), and the e4m3x2 cvt instruction is rejected on ppu1.0.
    value = tl.inline_asm_elementwise(
        """{
        .reg .b32 t0, t1, x, y, s0, s1, two, eps, t;
        ppu.mov.b32 two, 0x40004000;
        ppu.mov.b32 eps, 0xBC80BC80;
        ppu.and.b32 t0, $2, 0x007F007F;
        ppu.and.b32 t1, $2, 0x7F007F00;
        ppu.shl.b32 x, t0, 4;
        ppu.shr.b32 y, t1, 4;
        ppu.add.u32 x, x, 0x3C003C00;
        ppu.add.u32 y, y, 0x3C003C00;
        ppu.fma.rn.bf16x2 t, x, two, eps;
        ppu.min.bf16x2 x, t, x;
        ppu.fma.rn.bf16x2 t, y, two, eps;
        ppu.min.bf16x2 y, t, y;
        ppu.mul.rn.bf16x2 x, x, $3;
        ppu.mul.rn.bf16x2 y, y, $3;
        ppu.and.b32 s0, $2, 0x00800080;
        ppu.and.b32 s1, $2, 0x80008000;
        ppu.shl.b32 s0, s0, 8;
        ppu.or.b32 x, x, s0;
        ppu.or.b32 y, y, s1;
        ppu.prmt.b32 $0, x, y, 0x5410;
        ppu.prmt.b32 $1, x, y, 0x7632;
        }""",
        "=r,=r,r,r,r",
        [raw, scale],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )
    rope = tl.reshape(
        tl.broadcast_to(rope[:, None, :], (BLOCK_N, 8, 64)), (BLOCK_N, HEAD_DIM)
    )
    return tl.where(tl.arange(0, HEAD_DIM)[None, :] < NOPE_DIM, value, rope)


@triton.jit
def _attention(
    q,
    cache,
    page_stride,
    indices,
    lengths,
    extra_cache,
    extra_page_stride,
    extra_indices,
    extra_lengths,
    metadata,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    batch,
    TOTAL_HEADS: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    TOPK: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    EXTRA_PAGE_SHIFT: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """One partition and 64-head group: for each request in its range, Q goes
    to shared memory; per tile the dequantized KV tile goes to shared memory
    (row-major), then S = Q K^T, online softmax, P through shared memory,
    O += P V. Tile t+1's bytes and tile t+2's token ids are loaded before tile
    t is computed, so those loads are in flight meanwhile."""
    pid = tl.program_id(0)
    part = pid // HEAD_GROUPS
    hg = pid % HEAD_GROUPS
    first = tl.load(metadata + part * 8)
    if first >= batch:
        return
    first_tile = tl.load(metadata + part * 8 + 1)
    last = tl.load(metadata + part * 8 + 2)
    last_tile = tl.load(metadata + part * 8 + 3)
    h = hg * HEADS + tl.arange(0, HEADS)
    d = tl.arange(0, HEAD_DIM)
    rows = h[:, None] * HEAD_DIM + d[None, :]
    # Row-major swizzled Q and KV tiles (16-byte vectors). The XOR period matters
    # on PPU: the NVIDIA-style 128-byte pattern (8 phases) leaves heavy bank
    # conflicts; measured best are 16 phases for Q and 64 for the KV tile.
    q_shared = tle.gpu.local_ptr(
        tle.gpu.alloc(
            [HEADS, HEAD_DIM],
            dtype=tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            layout=tle.gpu.swizzled_shared_layout(
                8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
            ),
        )
    )
    kv_shared = tle.gpu.local_ptr(
        tle.gpu.alloc(
            [BLOCK_N, HEAD_DIM],
            dtype=tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            layout=tle.gpu.swizzled_shared_layout(
                8, 1, 64, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
            ),
        )
    )
    p_shared = tle.gpu.local_ptr(
        tle.gpu.alloc([HEADS, BLOCK_N], dtype=tl.bfloat16, scope=tle.gpu.smem)
    )
    for b in range(first, last + 1):
        length = tl.minimum(tl.load(lengths + b), TOPK)
        main_tiles = (tl.maximum(length, 1) + BLOCK_N - 1) // BLOCK_N
        tiles = main_tiles
        extra_length = 0
        if HAS_EXTRA:
            extra_length = tl.minimum(tl.load(extra_lengths + b), EXTRA_TOPK)
            tiles += (tl.maximum(extra_length, 0) + BLOCK_N - 1) // BLOCK_N
        lo = tl.where(b == first, first_tile, 0)
        hi = tl.where(b == last, last_tile, tiles)
        main_ids = indices + b * TOPK
        extra_ids = extra_indices + b * EXTRA_TOPK
        token, valid = _tile_tokens(
            lo,
            True,
            main_tiles,
            main_ids,
            extra_ids,
            length,
            extra_length,
            TOPK,
            EXTRA_TOPK,
        )
        raw, rope, scales = _tile_bytes(
            lo,
            token,
            valid,
            main_tiles,
            cache,
            page_stride,
            extra_cache,
            extra_page_stride,
            PAGE_SHIFT,
            EXTRA_PAGE_SHIFT,
        )
        next_token, next_valid = _tile_tokens(
            lo + 1,
            lo + 1 < hi,
            main_tiles,
            main_ids,
            extra_ids,
            length,
            extra_length,
            TOPK,
            EXTRA_TOPK,
        )
        tl.store(q_shared, tl.load(q + b * TOTAL_HEADS * HEAD_DIM + rows))
        m_i = tl.full((HEADS,), float("-inf"), tl.float32)
        l_i = tl.zeros((HEADS,), tl.float32)
        acc = tl.zeros((HEADS, HEAD_DIM), tl.float32)
        for t in range(lo, hi):
            raw_next, rope_next, scales_next = _tile_bytes(
                t + 1,
                next_token,
                next_valid,
                main_tiles,
                cache,
                page_stride,
                extra_cache,
                extra_page_stride,
                PAGE_SHIFT,
                EXTRA_PAGE_SHIFT,
            )
            token_after, valid_after = _tile_tokens(
                t + 2,
                t + 2 < hi,
                main_tiles,
                main_ids,
                extra_ids,
                length,
                extra_length,
                TOPK,
                EXTRA_TOPK,
            )
            tl.store(kv_shared, _dequant(raw, rope, scales))
            # Read K first so the shared-memory barrier precedes the Q load.
            k = tl.load(kv_shared)
            s = tl.dot(tl.load(q_shared), tl.trans(k)) * scale_log2
            s = tl.where(valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp2(s - m_safe[:, None])
            alpha = tl.exp2(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, 1)
            # P is staged in shared memory as the A operand of O += P V.
            tl.store(p_shared, p.to(tl.bfloat16))
            acc = acc * alpha[:, None] + tl.dot(tl.load(p_shared), tl.load(kv_shared))
            m_i = m_new
            raw, rope, scales, valid = raw_next, rope_next, scales_next, next_valid
            next_token, next_valid = token_after, valid_after
        nonempty = l_i > 0
        result = acc * tl.where(nonempty, 1.0 / l_i, 0.0)[:, None]
        log2_sum = tl.where(nonempty, m_i + tl.log2(l_i), float("-inf"))
        if (lo == 0) & (hi == tiles):
            # The whole request is here: write the final output.
            natural = tl.where(nonempty, log2_sum * LN2, float("inf"))
            if HAS_SINK:
                result *= sink_factor(sink, h, natural)[:, None]
            tl.store(out + b * TOTAL_HEADS * HEAD_DIM + rows, result.to(tl.bfloat16))
            tl.store(lse + b * TOTAL_HEADS + h, natural)
        else:
            slot = tl.load(metadata + part * 8 + tl.where(b == first, 4, 5))
            tl.store(partial + slot * TOTAL_HEADS * HEAD_DIM + rows, result)
            tl.store(partial_lse + slot * TOTAL_HEADS + h, log2_sum)


@triton.jit
def _attention_bh128_flat(
    q,
    cache,
    page_stride,
    indices,
    lengths,
    extra_cache,
    extra_page_stride,
    extra_indices,
    extra_lengths,
    partial_bf16,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    TOPK: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    EXTRA_PAGE_SHIFT: tl.constexpr,
    N_FULL: tl.constexpr,
    K_TAIL: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Zero-spill BH=128 MODEL1 sparse FP8 decode: loads and dequantizes each KV
    tile once across all 128 heads with zero-scheduler inline wave-tail split."""
    cid = tl.program_id(0)
    if cid < N_FULL:
        b = cid
        sp = 0
        slot = -1
    else:
        t_idx = cid - N_FULL
        b = N_FULL + t_idx // K_TAIL
        sp = t_idx % K_TAIL
        slot = t_idx

    length = tl.minimum(tl.load(lengths + b), TOPK)
    main_tiles = (tl.maximum(length, 1) + BLOCK_N - 1) // BLOCK_N
    tiles = main_tiles
    extra_length = 0
    if HAS_EXTRA:
        extra_length = tl.minimum(tl.load(extra_lengths + b), EXTRA_TOPK)
        tiles += (tl.maximum(extra_length, 0) + BLOCK_N - 1) // BLOCK_N
    if slot < 0:
        lo = 0
        hi = tiles
    else:
        lo = (tiles * sp) // K_TAIL
        hi = (tiles * (sp + 1)) // K_TAIL

    h = tl.arange(0, 128)
    d = tl.arange(0, HEAD_DIM)
    rows = h[:, None].to(tl.int64) * HEAD_DIM + d[None, :]
    if lo >= hi:
        if slot >= 0:
            tl.store(
                partial_lse + slot.to(tl.int64) * 128 + h,
                tl.full((128,), float("-inf"), tl.float32),
            )
        return

    q_shared = tle.gpu.local_ptr(
        tle.gpu.alloc(
            [128, HEAD_DIM],
            dtype=tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            layout=tle.gpu.swizzled_shared_layout(
                8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
            ),
        )
    )
    kv_shared = tle.gpu.local_ptr(
        tle.gpu.alloc(
            [BLOCK_N, HEAD_DIM],
            dtype=tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            layout=tle.gpu.swizzled_shared_layout(
                8, 1, 32, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
            ),
        )
    )
    p_shared = tle.gpu.local_ptr(
        tle.gpu.alloc([128, BLOCK_N], dtype=tl.bfloat16, scope=tle.gpu.smem)
    )

    tl.store(q_shared, tl.load(q + b.to(tl.int64) * 128 * HEAD_DIM + rows))
    main_ids = indices + b.to(tl.int64) * TOPK
    extra_ids = extra_indices + b.to(tl.int64) * EXTRA_TOPK

    m_i = tl.full((128,), float("-inf"), tl.float32)
    l_i = tl.zeros((128,), tl.float32)
    acc = tl.zeros((128, HEAD_DIM), tl.float32)

    for t in range(lo, hi):
        if not HAS_EXTRA:
            position = t * BLOCK_N + tl.arange(0, BLOCK_N)
            token = tl.load(main_ids + position, position < TOPK, other=-1)
            valid = (position < length) & (token >= 0)
            page_size = 1 << PAGE_SHIFT
            page = (token >> PAGE_SHIFT).to(tl.int64)
            sl_off = token & (page_size - 1)
            row_p = cache + page * page_stride
        else:
            token, valid = _tile_tokens(
                t,
                True,
                main_tiles,
                main_ids,
                extra_ids,
                length,
                extra_length,
                TOPK,
                EXTRA_TOPK,
            )
            is_main = t < main_tiles
            page_size = tl.where(is_main, 1 << PAGE_SHIFT, 1 << EXTRA_PAGE_SHIFT)
            page = (token >> tl.where(is_main, PAGE_SHIFT, EXTRA_PAGE_SHIFT)).to(
                tl.int64
            )
            sl_off = token & (page_size - 1)
            row_p = tl.where(is_main, cache, extra_cache) + page * tl.where(
                is_main, page_stride, extra_page_stride
            )
        data = row_p + sl_off * TOKEN_BYTES
        raw = tl.load(data[:, None] + d[None, :], valid[:, None], other=0)
        rope = tl.load(
            (data + NOPE_DIM).to(tl.pointer_type(tl.bfloat16))[:, None]
            + tl.arange(0, 64)[None, :],
            valid[:, None],
            other=0.0,
        )
        scales = tl.load(
            (row_p + TOKEN_BYTES * page_size + sl_off * SCALE_BYTES).to(
                tl.pointer_type(tl.int64)
            ),
            valid,
            other=0,
        )
        tl.store(kv_shared, _dequant(raw, rope, scales))
        k = tl.load(kv_shared)
        s = tl.dot(tl.load(q_shared), tl.trans(k)) * scale_log2
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        tl.store(p_shared, p.to(tl.bfloat16))
        acc = acc * alpha[:, None] + tl.dot(tl.load(p_shared), tl.load(kv_shared))
        m_i = m_new

    nonempty = l_i > 0
    result = acc * tl.where(nonempty, 1.0 / l_i, 0.0)[:, None]
    log2_sum = tl.where(nonempty, m_i + tl.log2(l_i), float("-inf"))
    if slot < 0:
        natural = tl.where(nonempty, log2_sum * LN2, float("inf"))
        if HAS_SINK:
            result *= sink_factor(sink, h, natural)[:, None]
        tl.store(lse + b.to(tl.int64) * 128 + h, natural)
        out_ptrs = out + b.to(tl.int64) * 128 * HEAD_DIM + rows
    else:
        tl.store(partial_lse + slot.to(tl.int64) * 128 + h, log2_sum)
        out_ptrs = partial_bf16 + slot.to(tl.int64) * 128 * HEAD_DIM + rows
    tl.store(out_ptrs, result.to(tl.bfloat16))


def _cache_supported(cache):
    page = cache.shape[1]
    return (
        cache.ndim == 4
        and cache.shape[2] == 1
        and cache.shape[3] == 584
        and page & (page - 1) == 0
        and cache.element_size() == 1
        and cache.stride(1) == 584
    )


def can_use_model1_thead(
    q,
    kv,
    indices,
    out,
    lse,
    extra_kv=None,
    extra_indices=None,
    topk_length=None,
    extra_topk_length=None,
):
    """Whether this path can serve the call, the device aside (the dispatcher
    in flash_mla_with_kvcache.py checks that); callers fall back if not."""
    if (
        q.dtype != torch.bfloat16
        or q.ndim != 4
        or q.shape[0] <= 0
        or q.shape[1] != 1
        or q.shape[2] < HEADS.value
        or q.shape[2] % HEADS.value != 0
        or q.shape[3] != 512
        or not q.is_contiguous()
    ):
        return False
    if (
        indices is None
        or not indices.is_contiguous()
        or indices.shape[-1] % BLOCK_N.value != 0
    ):
        return False
    if topk_length is None or not _cache_supported(kv):
        return False
    # Both are written by the kernel, so neither may be missing.
    if (
        out is None
        or out.shape != q.shape
        or out.dtype != q.dtype
        or not out.is_contiguous()
    ):
        return False
    if lse is None or lse.dtype != torch.float32 or not lse.is_contiguous():
        return False
    if extra_kv is not None:
        if (
            extra_indices is None
            or not extra_indices.is_contiguous()
            or extra_topk_length is None
        ):
            return False
        if extra_indices.shape[-1] % BLOCK_N.value != 0 or not _cache_supported(
            extra_kv
        ):
            return False
    return True


def sparse_decode_model1_thead(
    q,
    kv,
    indices,
    *,
    attn_sink,
    topk_length,
    extra_kv,
    extra_indices,
    extra_topk_length,
    out,
    lse,
    sm_scale,
    sched_meta=None,
):
    """Writes out [B, 1, 64, 512] and lse [B, 64, 1]. The tile schedule is kept
    in sched_meta.tile_scheduler_metadata / num_splits and reused while set,
    which assumes the lengths in topk_length have not changed since."""
    batch = q.shape[0]
    total_heads = q.shape[2]
    has_extra = extra_kv is not None
    kv = kv.view(torch.uint8)
    extra_cache = extra_kv.view(torch.uint8) if has_extra else kv
    extra_indices = extra_indices if has_extra else indices
    extra_lengths = extra_topk_length if has_extra else topk_length
    sink = attn_sink if attn_sink is not None else lse

    if total_heads == 128:
        max_tiles = indices.shape[-1] // BLOCK_N.value + (
            extra_indices.shape[-1] // BLOCK_N.value if has_extra else 0
        )
        rem = batch % PARTS
        # Only split tail requests when there are enough tiles to amortize combine.
        if rem != 0 and (batch < PARTS or max_tiles >= 8):
            k_tail = choose_tail_splits(rem, max_tiles, PARTS)
        else:
            k_tail = 1
        n_full = batch if k_tail == 1 else (batch - rem)
        rem_use = batch - n_full
        if rem_use > 0:
            part_out, part_lse = get_partial_bf16_scratch(
                q.device, rem_use * k_tail, 128
            )
        else:
            part_out, part_lse = out, lse
        _attention_bh128_flat[(n_full + rem_use * k_tail,)](
            q,
            kv,
            kv.stride(0),
            indices,
            topk_length,
            extra_cache,
            extra_cache.stride(0),
            extra_indices,
            extra_lengths,
            part_out,
            part_lse,
            out,
            lse,
            sink,
            sm_scale * LOG2E,
            indices.shape[-1],
            kv.shape[1].bit_length() - 1,
            has_extra,
            extra_indices.shape[-1],
            extra_cache.shape[1].bit_length() - 1,
            n_full,
            k_tail,
            attn_sink is not None,
            num_warps=16,
            num_stages=1,
        )
        if rem_use > 0:
            combine_bf16_flat[(rem_use, 128 // 4)](
                part_out,
                part_lse,
                sink,
                out,
                lse,
                128 * HEAD_DIM.value,
                HEAD_DIM.value,
                128,
                1,
                n_full,
                k_tail,
                128,
                attn_sink is not None,
                4,
                num_warps=COMBINE_WARPS,
            )
        return

    head_groups = total_heads // HEADS.value
    parts = max(1, PARTS // head_groups)
    # The schedule balances tiles over partitions by the lengths in
    # topk_length, so it holds for exactly the lengths it was computed from. It
    # is computed on the first call with a given sched_meta and reused after
    # that, which is the interface's own contract: the vendor API computes this
    # metadata from cache_seqlens in get_mla_metadata, and vLLM calls that once
    # per forward step and passes the result to every layer. Reusing one
    # sched_meta across steps whose lengths changed is a caller error here as
    # it is there -- a single-program scan over the batch, it costs 6 us at
    # batch 1 and 87 us at batch 512 to redo, so it is not redone defensively.
    metadata, split_table = get_or_build_schedule(
        sched_meta,
        q.device,
        parts,
        batch,
        indices.shape[-1],
        extra_indices.shape[-1],
        topk_length,
        extra_lengths,
        mode_m1=True,
        has_extra=has_extra,
        bn=BLOCK_N.value,
        overhead=SCHEDULE_OVERHEAD,
        metadata_shape=(parts, 8),
    )
    # Each partition writes at most two split boundary requests (first/last).
    partial, partial_lse = get_partial_scratch(q.device, 2 * parts, total_heads)
    _attention[(parts * head_groups,)](
        q,
        kv,
        kv.stride(0),
        indices,
        topk_length,
        extra_cache,
        extra_cache.stride(0),
        extra_indices,
        extra_lengths,
        metadata,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        sm_scale * LOG2E,
        batch,
        total_heads,
        head_groups,
        indices.shape[-1],
        kv.shape[1].bit_length() - 1,
        has_extra,
        extra_indices.shape[-1],
        extra_cache.shape[1].bit_length() - 1,
        attn_sink is not None,
        num_warps=16,
    )
    combine[(parts, total_heads // COMBINE_HEADS)](
        partial,
        partial_lse,
        split_table,
        sink,
        out,
        lse,
        total_heads,
        attn_sink is not None,
        COMBINE_HEADS,
        num_warps=COMBINE_WARPS,
    )
