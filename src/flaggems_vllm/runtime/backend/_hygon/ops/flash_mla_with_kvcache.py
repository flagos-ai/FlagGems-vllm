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

"""MODEL1 and V32 sparse FP8 decode for Hygon HCU.

The gfx938 MODEL1 path specializes 128 main and optionally 512 extra indices.
The standard kernels keep Q, the KV tile, and the transposed [512, 64] accumulator in
registers (MFMA operates from VGPRs and LDS is 64 KB). MODEL1 uses shared
``schedule_model1`` + ``combine``; V32 has uniform ``topk`` tiles per request,
so each partition derives its exact balanced range via ``uniform_part_range``
without launching a scheduler kernel and merges split requests via
``combine_uniform``.
"""

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    HEAD_DIM,
    HEADS,
    LN2,
    LOG2E,
    combine,
    combine_uniform,
    combine_uniform_many,
    dispatch_vendor_sparse,
    model1_inputs_supported,
    optimal_uniform_parts,
    schedule_model1,
    sink_factor,
    uniform_part_range,
    v32_inputs_supported,
)
from flaggems_vllm.utils import libentry

NOPE_DIM_M1 = tl.constexpr(448)
TOKEN_BYTES_M1 = tl.constexpr(576)
SCALE_BYTES_M1 = tl.constexpr(8)

ROPE_DIM = tl.constexpr(64)
TOKEN_BYTES_V32 = tl.constexpr(656)
SCALE_OFF_V32 = tl.constexpr(512)
ROPE_OFF_V32 = tl.constexpr(528)

COMPUTE_UNITS = 80
SMALL_BATCH_PARTS = 120
LARGE_BATCH_PARTS = 104
SCHEDULE_OVERHEAD = 5
ATTENTION_WARPS = 8
ATTENTION_STAGES = 1
COMBINE_HEADS = 4
COMBINE_WARPS = 4


@triton.jit
def _tile_tokens_m1(
    t,
    main_tiles,
    main_indices,
    extra_indices,
    length,
    extra_length,
    TOPK: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    is_main = t < main_tiles
    position = tl.where(is_main, t, t - main_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    token = tl.load(
        tl.where(is_main, main_indices, extra_indices) + position,
        position < tl.where(is_main, TOPK, EXTRA_TOPK),
        other=-1,
    )
    valid = (position < tl.where(is_main, length, extra_length)) & (token >= 0)
    return token, valid


@triton.jit
def _load_m1(data, scale_ptr, valid, PACK_WIDE: tl.constexpr, BYTE_LOADS: tl.constexpr):
    """Load one MODEL1 tile using aligned vectors, ordinary loads or safe bytes."""
    d = tl.arange(0, HEAD_DIM)
    if PACK_WIDE:
        dword = tl.arange(0, 128)
        raw_packed = tl.load(
            data.to(tl.pointer_type(tl.uint32))[:, None] + dword[None, :],
            valid[:, None] & (dword[None, :] < NOPE_DIM_M1 // 4),
            other=0,
        )
        even_raw = tl.join(raw_packed.to(tl.uint8), (raw_packed >> 16).to(tl.uint8))
        odd_raw = tl.join(
            (raw_packed >> 8).to(tl.uint8), (raw_packed >> 24).to(tl.uint8)
        )
        raw = tl.reshape(tl.join(even_raw, odd_raw), (data.shape[0], HEAD_DIM)).to(
            tl.float8e4nv, bitcast=True
        )
        packed = tl.load(
            (data + NOPE_DIM_M1).to(tl.pointer_type(tl.uint64))[:, None]
            + tl.arange(0, 16)[None, :],
            valid[:, None],
            other=0,
        )
        even = tl.join(packed.to(tl.uint16), (packed >> 32).to(tl.uint16))
        odd = tl.join((packed >> 16).to(tl.uint16), (packed >> 48).to(tl.uint16))
        rope = tl.reshape(tl.join(even, odd), (data.shape[0], 64)).to(
            tl.bfloat16, bitcast=True
        )
    else:
        raw = tl.load(
            data.to(tl.pointer_type(tl.float8e4nv))[:, None] + d[None, :],
            valid[:, None] & (d[None, :] < NOPE_DIM_M1),
            other=0.0,
        )
        if BYTE_LOADS:
            # Even a BF16 load can be misaligned on an odd page or storage offset.
            ptr = (data + NOPE_DIM_M1)[:, None] + 2 * tl.arange(0, 64)[None, :]
            lo = tl.load(ptr, valid[:, None], other=0).to(tl.uint16)
            hi = tl.load(ptr + 1, valid[:, None], other=0).to(tl.uint16)
            rope = (lo | (hi << 8)).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        else:
            rope = tl.load(
                (data + NOPE_DIM_M1).to(tl.pointer_type(tl.bfloat16))[:, None]
                + tl.arange(0, 64)[None, :],
                valid[:, None],
                other=0.0,
            )
    # An invalid lane loads raw == 0, which dequantizes to 0 under any scale;
    # 0x0808... just keeps that scale a normal number.
    if BYTE_LOADS:
        byte = tl.arange(0, SCALE_BYTES_M1)
        exponent = tl.load(scale_ptr[:, None] + byte[None, :], valid[:, None], other=8)
        scales = tl.sum(exponent.to(tl.int64) << (8 * byte[None, :]).to(tl.int64), 1)
    else:
        scales = tl.load(
            scale_ptr.to(tl.pointer_type(tl.int64)), valid, other=0x0808080808080808
        )
    return raw, rope, scales


@triton.jit
def _dequant_m1(raw, rope, scales, BLOCK_N: tl.constexpr, DEQUANT_F32: tl.constexpr):
    d = tl.arange(0, HEAD_DIM)
    g = tl.arange(0, 8)
    exponent = ((scales[:, None] >> (8 * g[None, :]).to(tl.int64)) & 255).to(tl.int32)
    exponent = tl.reshape(
        tl.broadcast_to(exponent[:, :, None], (BLOCK_N, 8, 64)), (BLOCK_N, HEAD_DIM)
    )
    scale_bits = tl.where(exponent == 0, 0x00400000, exponent << 23)
    scale = scale_bits.to(tl.float32, bitcast=True)
    if DEQUANT_F32:
        value = (raw.to(tl.float32) * scale).to(tl.bfloat16)
    else:
        value = raw.to(tl.bfloat16) * scale.to(tl.bfloat16)
    rope = tl.reshape(
        tl.broadcast_to(rope[:, None, :], (BLOCK_N, 8, 64)), (BLOCK_N, HEAD_DIM)
    )
    return tl.where(d[None, :] < NOPE_DIM_M1, value, rope)


@triton.jit
def _softmax_and_pv(s, valid, kv_t, m_i, l_i, acc_t):
    s = tl.where(valid[None, :], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.exp2(s - m_safe[:, None])
    alpha = tl.exp2(m_i - m_safe)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc_t *= alpha[None, :]
    acc_t = tl.dot(kv_t, tl.trans(p).to(tl.bfloat16), acc_t)
    return m_new, l_i, acc_t


@triton.jit
def _store_request_result(
    b,
    slot,
    whole_request,
    m_i,
    l_i,
    acc_t,
    sink,
    out,
    lse,
    partial,
    partial_lse,
    HAS_SINK: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
):
    h = tl.arange(0, HEADS)
    d = tl.arange(0, HEAD_DIM)
    nonempty = l_i > 0
    factor = tl.where(nonempty, 1.0 / l_i, 0.0)
    log2_sum = tl.where(nonempty, m_i + tl.log2(l_i), float("-inf"))
    natural = tl.where(nonempty, log2_sum * LN2, float("inf"))
    if HAS_SINK:
        s_fac = sink_factor(sink, h, natural)
        factor = (
            factor * s_fac
            if WHOLE_ONLY
            else tl.where(whole_request, factor * s_fac, factor)
        )
    result_t = acc_t * factor[None, :]
    columns = h[None, :] * HEAD_DIM + d[:, None]
    if WHOLE_ONLY:
        tl.store(out + b * HEADS * HEAD_DIM + columns, result_t.to(tl.bfloat16))
        tl.store(lse + b * HEADS + h, natural)
    elif whole_request:
        tl.store(out + b * HEADS * HEAD_DIM + columns, result_t.to(tl.bfloat16))
        tl.store(lse + b * HEADS + h, natural)
    else:
        # The partial buffer selects the storage precision. Accumulation stays FP32.
        tl.store(partial + slot * HEADS * HEAD_DIM + columns, result_t)
        tl.store(partial_lse + slot * HEADS + h, log2_sum)


@libentry()
@triton.jit
def _attention_model1(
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
    split_prefix,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    batch,
    main_capacity,
    extra_capacity,
    TOPK: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    EXTRA_PAGE_SHIFT: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PACK_WIDE: tl.constexpr = False,
    BYTE_LOADS: tl.constexpr = False,
):
    part = tl.program_id(0)
    first = tl.load(metadata + part * 8)
    if first >= batch:
        return
    first_tile = tl.load(metadata + part * 8 + 1)
    last = tl.load(metadata + part * 8 + 2)
    last_tile = tl.load(metadata + part * 8 + 3)
    first_split = tl.load(metadata + part * 8 + 4)
    h = tl.arange(0, HEADS)
    d = tl.arange(0, HEAD_DIM)
    rows = h[:, None] * HEAD_DIM + d[None, :]
    for b in range(first, last + 1):
        length = tl.load(lengths + b)
        main_tiles = (tl.maximum(length, 1) + BLOCK_N - 1) // BLOCK_N
        tiles = main_tiles
        extra_length = 0
        if HAS_EXTRA:
            extra_length = tl.load(extra_lengths + b)
            tiles += (tl.maximum(extra_length, 0) + BLOCK_N - 1) // BLOCK_N
        lo = tl.where(b == first, first_tile, 0)
        hi = tl.where(b == last, last_tile, tiles)
        main_ids = indices + b * TOPK
        extra_ids = extra_indices + b * EXTRA_TOPK
        m_i = tl.full((HEADS,), float("-inf"), tl.float32)
        l_i = tl.zeros((HEADS,), tl.float32)
        acc_t = tl.zeros((HEAD_DIM, HEADS), tl.float32)
        for t in range(lo, hi):
            token, valid = _tile_tokens_m1(
                t,
                main_tiles,
                main_ids,
                extra_ids,
                length,
                extra_length,
                TOPK,
                EXTRA_TOPK,
                BLOCK_N,
            )
            is_main = t < main_tiles
            valid &= token < tl.where(is_main, main_capacity, extra_capacity)
            page_size = tl.where(is_main, 1 << PAGE_SHIFT, 1 << EXTRA_PAGE_SHIFT)
            page = (token >> tl.where(is_main, PAGE_SHIFT, EXTRA_PAGE_SHIFT)).to(
                tl.int64
            )
            slot = token & (page_size - 1)
            row = tl.where(is_main, cache, extra_cache) + page * tl.where(
                is_main, page_stride, extra_page_stride
            )
            data = row + slot * TOKEN_BYTES_M1
            scales_at = row + TOKEN_BYTES_M1 * page_size + slot * SCALE_BYTES_M1
            raw, rope, scales = _load_m1(data, scales_at, valid, PACK_WIDE, BYTE_LOADS)
            kv_t = tl.trans(
                _dequant_m1(raw, rope, scales, BLOCK_N, PACK_WIDE or BYTE_LOADS)
            )
            q_tile = tl.load(q + b * HEADS * HEAD_DIM + rows)
            s = tl.dot(q_tile, kv_t) * scale_log2
            m_i, l_i, acc_t = _softmax_and_pv(s, valid, kv_t, m_i, l_i, acc_t)
        whole_request = (lo == 0) & (hi == tiles)
        split = tl.load(split_prefix + b) + tl.where(b == first, first_split, 0)
        _store_request_result(
            b,
            split,
            whole_request,
            m_i,
            l_i,
            acc_t,
            sink,
            out,
            lse,
            partial,
            partial_lse,
            HAS_SINK,
            False,
        )


@triton.jit
def load_v32_half(token_ptrs, valid, OFFSET: tl.constexpr):
    scale_width: tl.constexpr = 128
    cols = tl.arange(0, HEAD_DIM // 2)
    raw = tl.load(
        token_ptrs.to(tl.pointer_type(tl.float8e4nv))[:, None] + OFFSET + cols[None, :],
        valid[:, None],
        other=0.0,
    )
    scale_base = (token_ptrs + SCALE_OFF_V32).to(tl.pointer_type(tl.float32))
    scale_ptr = scale_base + OFFSET // scale_width
    lower = tl.load(scale_ptr, valid, other=0.0).to(tl.bfloat16)
    upper = tl.load(scale_ptr + 1, valid, other=0.0).to(tl.bfloat16)
    scales = tl.where(cols[None, :] < scale_width, lower[:, None], upper[:, None])
    return tl.trans(raw.to(tl.bfloat16) * scales)


@libentry()
@triton.jit
def _attention_v32(
    q,
    cache,
    page_stride,
    indices,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    batch,
    parts,
    capacity,
    TOPK: tl.constexpr,
    TILES: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    part = tl.program_id(0)
    total_tiles = batch * TILES
    begin, end = uniform_part_range(part, total_tiles, parts)
    if begin >= end:
        return
    first = begin // TILES
    first_tile = begin - first * TILES
    last = (end - 1) // TILES
    last_tile = end - last * TILES
    h = tl.arange(0, HEADS)
    d = tl.arange(0, HEAD_DIM // 2)
    dr = tl.arange(0, ROPE_DIM)
    q_nope_offs = h[:, None] * 576 + d[None, :]
    q_rope_offs = h[:, None] * 576 + (HEAD_DIM + dr[None, :])
    page_mask: tl.constexpr = (1 << PAGE_SHIFT) - 1
    for b in range(first, last + 1):
        lo = tl.where(b == first, first_tile, 0)
        hi = tl.where(b == last, last_tile, TILES)
        req_ids = indices + b * TOPK
        q_base = q + b * HEADS * 576
        m_i = tl.full((HEADS,), float("-inf"), tl.float32)
        l_i = tl.zeros((HEADS,), tl.float32)
        acc_t = tl.zeros((HEAD_DIM, HEADS), tl.float32)
        for t in range(lo, hi):
            position = t * BLOCK_N + tl.arange(0, BLOCK_N)
            in_bounds = position < TOPK
            token = tl.load(req_ids + position, in_bounds, other=-1)
            valid = in_bounds & (token >= 0) & (token < capacity)
            if IS_CONTIG:
                data = cache + token.to(tl.int64) * TOKEN_BYTES_V32
            else:
                page = (token >> PAGE_SHIFT).to(tl.int64)
                slot = token & page_mask
                data = cache + page * page_stride + slot * TOKEN_BYTES_V32
            # Finish the 64-dim RoPE dot first so q_rope/rope release VGPRs
            # before the 512-dim NoPE tile is materialized (avoids >400 spills).
            rope = tl.load(
                (data + ROPE_OFF_V32).to(tl.pointer_type(tl.bfloat16))[:, None]
                + dr[None, :],
                valid[:, None],
                other=0.0,
            )
            s = tl.dot(tl.load(q_base + q_rope_offs), tl.trans(rope))
            # Consume half the NoPE channels at a time so FP8 conversion
            # temporaries do not overlap the entire 512-channel Q tile.
            kv_lo = load_v32_half(data, valid, 0)
            s = tl.dot(tl.load(q_base + q_nope_offs), kv_lo, s)
            kv_hi = load_v32_half(data, valid, HEAD_DIM // 2)
            q_hi = tl.load(q_base + q_nope_offs + HEAD_DIM // 2)
            s = tl.dot(q_hi, kv_hi, s) * scale_log2
            kv_t = tl.reshape(
                tl.trans(tl.join(kv_lo, kv_hi), 2, 0, 1), (HEAD_DIM, BLOCK_N)
            )
            m_i, l_i, acc_t = _softmax_and_pv(s, valid, kv_t, m_i, l_i, acc_t)
        whole_request = (lo == 0) & (hi == TILES)
        _store_request_result(
            b,
            b + part,
            whole_request,
            m_i,
            l_i,
            acc_t,
            sink,
            out,
            lse,
            partial,
            partial_lse,
            HAS_SINK,
            WHOLE_ONLY,
        )


def _tiles_per_request(topk, extra_topk, has_extra, block_n):
    return -(-topk // block_n) + (-(-extra_topk // block_n) if has_extra else 0)


def _tile_width_m1(topk, extra_topk, has_extra):
    return 16 if _tiles_per_request(topk, extra_topk, has_extra, 16) <= 64 else 32


def _partition_count_m1(batch, tiles, has_extra):
    if has_extra:
        return COMPUTE_UNITS
    cost = tiles + SCHEDULE_OVERHEAD
    no_split = batch * cost // tiles
    queue = COMPUTE_UNITS * cost // tiles
    if no_split < COMPUTE_UNITS:
        return SMALL_BATCH_PARTS
    if no_split <= queue:
        return LARGE_BATCH_PARTS
    return queue


def _aligned_pages(cache):
    # The packed token pitch (576), RoPE offset (448) and scale pitch (8)
    # preserve uint64 alignment within each page.
    return cache.data_ptr() % 8 == 0 and cache.stride(0) % 8 == 0


def _use_gfx938_model1(q, indices, extra_indices):
    # BW1100 and BW1101 share gfx938. Check the query device, not the
    # default device or a fixed CU count. BW1000 (gfx936) keeps its kernel.
    if (
        indices is None
        or indices.shape[-1] != 128
        or (extra_indices is not None and extra_indices.shape[-1] != 512)
    ):
        return False
    arch = getattr(torch.cuda.get_device_properties(q.device), "gcnArchName", "")
    return arch.partition(":")[0] == "gfx938"


def can_use_model1(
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
    # The last dimension is indexed directly, including in the portable
    # fallback. Padding is allowed between pages, but they must not overlap.
    if q.stride(-1) != 1:
        raise NotImplementedError("MODEL1 requires unit last stride for Q")
    for cache in (kv, extra_kv):
        if cache is not None and (
            cache.stride(-1) != 1
            or cache.shape[1] <= 0
            or (cache.shape[0] > 1 and cache.stride(0) < cache.shape[1] * 584)
        ):
            raise NotImplementedError(
                "MODEL1 requires contiguous, non-overlapping KV pages"
            )
    return model1_inputs_supported(
        q,
        kv,
        indices,
        out,
        lse,
        extra_kv,
        extra_indices,
        topk_length,
        extra_topk_length,
        # Both MODEL1 paths have byte loads for unaligned pages.
        alignment=1,
    )


def can_use_v32(q, kv, indices, out, lse, topk_length=None):
    return v32_inputs_supported(q, kv, indices, out, lse, topk_length, alignment=8)


def sparse_decode_model1(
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
    if _use_gfx938_model1(q, indices, extra_indices):
        # Keep the optional TLE dependency off the gfx936 import path.
        from .flash_mla_with_kvcache_model1 import sparse_decode_native_flow

        return sparse_decode_native_flow(
            q,
            kv,
            indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_kv=extra_kv,
            extra_indices=extra_indices,
            extra_topk_length=extra_topk_length,
            out=out,
            lse=lse,
            sm_scale=sm_scale,
            sched_meta=sched_meta,
        )

    batch = q.shape[0]
    has_extra = extra_kv is not None
    kv = kv.view(torch.uint8)
    extra_cache = extra_kv.view(torch.uint8) if has_extra else kv
    extra_indices = extra_indices if has_extra else indices
    extra_lengths = extra_topk_length if has_extra else topk_length
    topk, extra_topk = indices.shape[-1], extra_indices.shape[-1]
    block_n = _tile_width_m1(topk, extra_topk, has_extra)
    if sched_meta is not None and sched_meta.tile_scheduler_metadata is not None:
        metadata, split_prefix = (
            sched_meta.tile_scheduler_metadata,
            sched_meta.num_splits,
        )
        parts = metadata.shape[0]
    else:
        parts = _partition_count_m1(
            batch, _tiles_per_request(topk, extra_topk, has_extra, block_n), has_extra
        )
        metadata = torch.empty((parts, 8), dtype=torch.int32, device=q.device)
        split_prefix = torch.empty((batch + 1,), dtype=torch.int32, device=q.device)
        schedule_model1[(1,)](
            topk_length,
            extra_lengths,
            metadata,
            split_prefix,
            batch,
            parts,
            has_extra,
            SCHEDULE_OVERHEAD,
            block_n,
            num_warps=1,
        )
        if sched_meta is not None:
            sched_meta.tile_scheduler_metadata, sched_meta.num_splits = (
                metadata,
                split_prefix,
            )
    partial = torch.empty(
        (batch + parts, 64, 512), dtype=torch.bfloat16, device=q.device
    )
    partial_lse = torch.empty((batch + parts, 64), dtype=torch.float32, device=q.device)
    sink = attn_sink if attn_sink is not None else lse
    _attention_model1[(parts,)](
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
        split_prefix,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        sm_scale * LOG2E,
        batch,
        kv.shape[0] * kv.shape[1],
        extra_cache.shape[0] * extra_cache.shape[1],
        topk,
        kv.shape[1].bit_length() - 1,
        has_extra,
        extra_topk,
        extra_cache.shape[1].bit_length() - 1,
        attn_sink is not None,
        block_n,
        False,
        not (_aligned_pages(kv) and _aligned_pages(extra_cache)),
        num_warps=ATTENTION_WARPS,
        num_stages=ATTENTION_STAGES,
    )
    combine[(batch, 64 // COMBINE_HEADS)](
        partial,
        partial_lse,
        split_prefix,
        sink,
        out,
        lse,
        attn_sink is not None,
        COMBINE_HEADS,
        num_warps=COMBINE_WARPS,
    )


def sparse_decode_v32(
    q,
    kv,
    indices,
    *,
    attn_sink,
    out,
    lse,
    sm_scale,
    scale_fmt=None,
):
    batch = q.shape[0]
    topk = indices.shape[-1]
    if kv.dtype is not torch.uint8:
        kv = kv.view(torch.uint8)
    page_size = kv.shape[1]
    page_stride = kv.stride(0)
    is_contig = page_stride == page_size * 656
    block_n = 32 if topk >= 32 and topk % 32 == 0 else 16
    tiles = topk // block_n
    parts = optimal_uniform_parts(batch, tiles, COMPUTE_UNITS)
    whole_only = batch % parts == 0
    if whole_only:
        partial = partial_lse = lse
    else:
        partial = torch.empty(
            (batch + parts, 64, 512), dtype=torch.bfloat16, device=q.device
        )
        partial_lse = torch.empty(
            (batch + parts, 64), dtype=torch.float32, device=q.device
        )
    sink = attn_sink if attn_sink is not None else lse
    _attention_v32[(parts,)](
        q,
        kv,
        page_stride,
        indices,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        sm_scale * LOG2E,
        batch,
        parts,
        kv.shape[0] * page_size,
        topk,
        tiles,
        page_size.bit_length() - 1,
        is_contig,
        attn_sink is not None,
        whole_only,
        block_n,
        num_warps=ATTENTION_WARPS,
        num_stages=ATTENTION_STAGES,
        matrix_instr_nonkdim=16,
        # Packing two 16-wide MMAC groups requires a full 32-token PV tile.
        kpack=2 if block_n == 32 else 1,
    )
    if not whole_only:
        if batch == 1 and parts >= 16:
            combine_uniform_many[(256,)](
                partial,
                partial_lse,
                sink,
                out,
                lse,
                batch,
                parts,
                tiles,
                attn_sink is not None,
                triton.next_power_of_2(parts),
                8,
                128,
                num_warps=2,
            )
        else:
            group = 2 if batch == 2 else COMBINE_HEADS
            combine_uniform[(batch, 64 // group)](
                partial,
                partial_lse,
                sink,
                out,
                lse,
                batch,
                parts,
                tiles,
                attn_sink is not None,
                group,
                num_warps=COMBINE_WARPS,
            )


def flash_mla_with_kvcache(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits=None,
    softmax_scale=None,
    causal=False,
    is_fp8_kvcache=False,
    indices=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    topk_length=None,
    extra_topk_length=None,
    out=None,
    scale_fmt=None,
):
    """Sparse FP8 MLA decode on Hygon HCU; falls back to generic otherwise."""
    return dispatch_vendor_sparse(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        tile_scheduler_metadata,
        num_splits,
        softmax_scale,
        causal,
        is_fp8_kvcache,
        indices,
        attn_sink,
        extra_k_cache,
        extra_indices_in_kvcache,
        topk_length,
        extra_topk_length,
        out,
        scale_fmt,
        can_use_model1=can_use_model1,
        run_model1=sparse_decode_model1,
        can_use_v32=can_use_v32,
        run_v32=sparse_decode_v32,
    )
