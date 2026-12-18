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

"""Unified MODEL1 and V32 FP8 sparse MLA decode for MThreads PH1 (MTT S5000).

Provides two hardware-matched warp-specialized SQMMA pipelines across arbitrary
multiples of 64 query heads (h_q % 64 == 0):
- Native FP8 4x4w+4w SQMMA (BN=128) for wave-efficient V32 batches (>= 80% MP
  utilization, topk >= 1024), normalizing per-128-dim block scales in the 4-warp
  producer and folding invalid-token masking into the RoPE SQMMA accumulator.
- Persistent 8/8/4 BF16 SQMMA (BN=64) for all other V32 shapes and all MODEL1
  shapes, using bounded async G2S gather with hardware zero-fill, full HBM and
  compute overlap via compact raw staging, split main/extra loops, and a
  zero-schedule / zero-combine fast path for small main-only MODEL1 batches.
"""

import functools

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    HEAD_DIM,
    HEADS,
    LOG2E,
    combine,
    combine_uniform,
    combine_uniform_many,
    dispatch_vendor_sparse,
)
from flaggems_vllm.runtime.backend._mthreads.ops._flash_mla_musa_common import (
    _BF16_VEC_OPTS,
    _C2,
    _PC,
    _V32_FP8_OPTS,
    BOTH_CONSUMER_WARPS,
    CONSUMER_WARPS,
    COPY16_BYTES,
    COPY16_ELEMENTS,
    EMPTY_SCORE,
    FIRST_HALF_DATA_BYTES,
    HALF_DIM,
    KV_DATA_BYTES_M1,
    KV_SCALE_BYTES_M1,
    KV_TOKEN_BYTES_V32,
    METADATA_STRIDE,
    MTHREADS_CAPABILITY,
    NOPE_DIM_M1,
    PACKED_LANES_16,
    PIPELINE_HALVES,
    PRODUCER_WARPS,
    PV_TILE,
    ROPE_DIM,
    ROPE_LANES,
    ROPE_OFF_V32,
    SCALE_OFF_V32,
    SCHEDULE_WARPS,
    SECOND_HALF_DATA_BYTES_M1,
    TOKEN_TILE,
    TOKEN_TILE_FP8,
    _combine_hg,
    _expand_m1_raw0,
    _expand_m1_raw1,
    _expand_v32_raw,
    _extern_libs,
    _finish_and_store,
    _inline,
    _load_m1_raw0,
    _load_m1_raw1,
    _load_v32_raw,
    _make_schedule,
    _online_softmax,
    _pack_kv,
    _pv_accum,
    copy_eight,
    copy_sixteen,
    copy_wait,
    lma_wait,
    outer_loop,
)
from flaggems_vllm.runtime.backend._mthreads.ops._flash_mla_v32_fp8 import (
    _attention_v32_fp8_ws,
)
from flaggems_vllm.utils import libentry

# ============================================================================
# MODEL1 producer / consumer / attention kernel (584 B/token, pipelined V2)
# ============================================================================


@triton.jit
def _produce_m1_block(
    cache,
    ids,
    valid_length,
    bound,
    cap,
    stride,
    raw_a,
    raw_b,
    raw_rope,
    scales,
    mask_shared,
    raw_empty,
    raw_full,
    row,
    source_row,
    rr,
    cc,
    rrope,
    crope,
    block_offset,
    step,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
):
    sp = step & 1
    token = tl.load(
        ids + block_offset + source_row, mask=block_offset + source_row < TOPK, other=-1
    )
    good = (block_offset + source_row < valid_length) & (token >= 0) & (token < cap)
    token = tl.where(good, token, cap)
    page_base = cache + (token >> PAGE_LOG2).to(tl.int64) * stride
    tok_in = token & (PAGE - 1)
    base = page_base + tok_in * KV_DATA_BYTES_M1
    scale_base = page_base + PAGE * KV_DATA_BYTES_M1 + tok_in * KV_SCALE_BYTES_M1
    c_u64 = cache.to(tl.uint64)
    tle.gpu.barrier_wait(raw_empty, phaseIdx=sp)
    tl.store(tle.gpu.local_ptr(mask_shared, (row,)), good.to(tl.int32))
    copy_sixteen(
        tle.gpu.local_ptr(raw_a, (rr, cc * COPY16_ELEMENTS))
        .to(tl.uint64)
        .to(tl.uint32),
        (base[:, None] + cc * COPY16_BYTES).to(tl.uint64),
        c_u64,
        bound,
    )
    src_b = tl.where(
        cc < SECOND_HALF_DATA_BYTES_M1 // COPY16_BYTES,
        base[:, None] + FIRST_HALF_DATA_BYTES + cc * COPY16_BYTES,
        cache + bound,
    )
    copy_sixteen(
        tle.gpu.local_ptr(raw_b, (rr, cc * COPY16_ELEMENTS))
        .to(tl.uint64)
        .to(tl.uint32),
        src_b.to(tl.uint64),
        c_u64,
        bound,
    )
    copy_sixteen(
        tle.gpu.local_ptr(raw_rope, (rrope, crope * COPY16_ELEMENTS))
        .to(tl.uint64)
        .to(tl.uint32),
        (base[:, None] + NOPE_DIM_M1 + crope * COPY16_BYTES).to(tl.uint64),
        c_u64,
        bound,
    )
    copy_eight(
        tle.gpu.local_ptr(scales, (row * PIPELINE_HALVES,)).to(tl.uint64).to(tl.uint32),
        scale_base.to(tl.uint64),
        c_u64,
        bound,
    )
    copy_wait(tl.full((), 0, tl.int32))
    lma_wait(tl.full((), 0, tl.int32))
    tle.gpu.barrier_arrive(raw_full, phaseIdx=sp)


@triton.jit
def _produce_m1(
    cache,
    indices,
    lengths,
    extra_cache,
    extra_indices,
    extra_lengths,
    metadata,
    raw_a,
    raw_b,
    raw_rope,
    scales,
    mask_shared,
    raw_empty,
    raw_full,
    batch,
    stride_i64,
    pages,
    extra_stride_i64,
    extra_pages,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    EXTRA_PAGE_LOG2: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
):
    part = tl.program_id(0)
    if WHOLE_ONLY:
        first, first_block, last, last_block = part, 0, part, 0
    else:
        first = tl.load(metadata + part * METADATA_STRIDE)
        first_block = tl.load(metadata + part * METADATA_STRIDE + 1)
        last = tl.load(metadata + part * METADATA_STRIDE + 2)
        last_block = tl.load(metadata + part * METADATA_STRIDE + 3)
    row = tle.gpu.set_layout(tl.arange(0, TOKEN_TILE), tle.gpu.SlicedEncoding(1, _PC))
    source_row = row % 8 * 8 + row // 8
    rr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(64, 128) - 64)[:, None], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    cc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(256, 272) - 256)[None, :], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    rrope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(128, 192) - 128)[:, None], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    crope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(384, 392) - 384)[None, :], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    cap_main = pages * PAGE
    bound_main = tl.maximum(pages - 1, 0).to(tl.uint64) * stride_i64.to(
        tl.uint64
    ) + tl.full((), PAGE * (KV_DATA_BYTES_M1 + KV_SCALE_BYTES_M1), tl.uint64)
    cap_extra = extra_pages * EXTRA_PAGE
    bound_extra = tl.maximum(extra_pages - 1, 0).to(tl.uint64) * extra_stride_i64.to(
        tl.uint64
    ) + tl.full((), EXTRA_PAGE * (KV_DATA_BYTES_M1 + KV_SCALE_BYTES_M1), tl.uint64)
    step = 0
    for request in tl.range(first, tl.minimum(last + 1, batch), num_stages=1):
        outer_loop(tl.full((), 0, tl.int32))
        main_length = tl.minimum(tl.load(lengths + request), TOPK)
        main_blocks = (tl.maximum(main_length, 1) + TOKEN_TILE - 1) // TOKEN_TILE
        extra_length = 0
        if WHOLE_ONLY:
            begin, end = 0, main_blocks
        else:
            total_blocks = main_blocks
            if EXTRA:
                extra_length = tl.minimum(tl.load(extra_lengths + request), EXTRA_TOPK)
                total_blocks += (
                    tl.maximum(extra_length, 0) + TOKEN_TILE - 1
                ) // TOKEN_TILE
            begin = tl.where(request == first, first_block, 0)
            end = tl.where(request == last, last_block, total_blocks)
        main_end = tl.minimum(end, main_blocks)
        ids_m = indices + request * TOPK
        for block in tl.range(begin, main_end, num_stages=1):
            _inline(
                _produce_m1_block,
                (
                    cache,
                    ids_m,
                    main_length,
                    bound_main,
                    cap_main,
                    stride_i64,
                    raw_a,
                    raw_b,
                    raw_rope,
                    scales,
                    mask_shared,
                    raw_empty,
                    raw_full,
                    row,
                    source_row,
                    rr,
                    cc,
                    rrope,
                    crope,
                    block * TOKEN_TILE,
                    step,
                    TOPK,
                    PAGE,
                    PAGE_LOG2,
                ),
            )
            step += 1
        if EXTRA:
            ex_begin = tl.maximum(begin, main_blocks)
            ids_e = extra_indices + request * EXTRA_TOPK
            for block in tl.range(ex_begin, end, num_stages=1):
                _inline(
                    _produce_m1_block,
                    (
                        extra_cache,
                        ids_e,
                        extra_length,
                        bound_extra,
                        cap_extra,
                        extra_stride_i64,
                        raw_a,
                        raw_b,
                        raw_rope,
                        scales,
                        mask_shared,
                        raw_empty,
                        raw_full,
                        row,
                        source_row,
                        rr,
                        cc,
                        rrope,
                        crope,
                        (block - main_blocks) * TOKEN_TILE,
                        step,
                        EXTRA_TOPK,
                        EXTRA_PAGE,
                        EXTRA_PAGE_LOG2,
                    ),
                )
                step += 1


@triton.jit
def _consume_m1(
    q,
    lengths,
    extra_lengths,
    metadata,
    prefix,
    partial,
    partial_lse,
    qa,
    qb,
    raw_a,
    raw_b,
    raw_rope,
    k_bf16,
    scales,
    mask_shared,
    ps,
    v0,
    v1,
    v_free,
    alpha_shared,
    inverse_shared,
    qready,
    raw_empty,
    raw_full,
    ka_free,
    kb_ready,
    pfull,
    pempty,
    final,
    done,
    batch,
    slots,
    score_to_log2,
    TOPK: tl.constexpr,
    EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    HALF: tl.constexpr,
    out,
    lse,
    sink,
    HAS_SINK: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
):
    part = tl.program_id(0)
    hg = tl.program_id(1) if HEAD_GROUPS > 1 else 0
    if WHOLE_ONLY:
        first, first_block, last, last_block, first_split = part, 0, part, 0, 0
    else:
        first = tl.load(metadata + part * METADATA_STRIDE)
        first_block = tl.load(metadata + part * METADATA_STRIDE + 1)
        last = tl.load(metadata + part * METADATA_STRIDE + 2)
        last_block = tl.load(metadata + part * METADATA_STRIDE + 3)
        first_split = tl.load(metadata + part * METADATA_STRIDE + 4)
    h = tl.arange(0, HEADS)
    vcol = tl.arange(0, PV_TILE)
    sink_base = sink + hg * HEADS
    slot_base = hg * slots
    step = 0
    for request in tl.range(first, tl.minimum(last + 1, batch), num_stages=1):
        outer_loop(tl.full((), 0, tl.int32))
        main_blocks = (
            tl.maximum(tl.minimum(tl.load(lengths + request), TOPK), 1) + TOKEN_TILE - 1
        ) // TOKEN_TILE
        if WHOLE_ONLY:
            begin, end, slot, unsplit = 0, main_blocks, 0, True
        else:
            total_blocks = main_blocks
            if EXTRA:
                total_blocks += (
                    tl.maximum(
                        tl.minimum(tl.load(extra_lengths + request), EXTRA_TOPK), 0
                    )
                    + TOKEN_TILE
                    - 1
                ) // TOKEN_TILE
            begin = tl.where(request == first, first_block, 0)
            end = tl.where(request == last, last_block, total_blocks)
            slot = (
                slot_base
                + tl.load(prefix + request)
                + tl.where(request == first, first_split, 0)
            )
            unsplit = tl.load(prefix + request + 1) - tl.load(prefix + request) == 1
        req_hg = request * HEAD_GROUPS + hg
        qt = tle.load(
            q
            + req_hg * HEADS * HEAD_DIM
            + h[:, None] * HEAD_DIM
            + HALF * HALF_DIM
            + tl.arange(0, HALF_DIM)[None, :],
            is_async=True,
        )
        tl.store(tle.gpu.local_ptr(qa if HALF == 0 else qb), qt)
        lma_wait(tl.full((), 0, tl.int32))
        phase = (request - first) & 1
        tle.gpu.barrier_arrive(qready, phaseIdx=phase)
        tle.gpu.barrier_wait(qready, phaseIdx=phase)
        maximum = tl.full((HEADS,), EMPTY_SCORE, tl.float32)
        denominator = tl.zeros((HEADS,), tl.float32)
        o0 = tl.zeros((HEADS, PV_TILE), tl.float32)
        o1 = tl.zeros((HEADS, PV_TILE), tl.float32)
        for _block in tl.range(begin, end, num_stages=1):
            sp = step & 1
            tle.gpu.barrier_wait(raw_full, phaseIdx=sp)
            if HALF == 0:
                raw, sc_word = _inline(_load_m1_raw0, (raw_a, scales))
                valid = (
                    tl.load(tle.gpu.local_ptr(mask_shared, (h,)), volatile=False) != 0
                )
                lma_wait(tl.full((), 0, tl.int32))
                tle.gpu.barrier_arrive(raw_empty, phaseIdx=sp)
                kv = _inline(_expand_m1_raw0, (raw, sc_word))
                tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(k_bf16), _C2), kv)
                init_s = tl.broadcast_to(
                    tl.where(valid[None, :], 0.0, float("-inf")), (HEADS, TOKEN_TILE)
                )
                score = tle.gpu.wgmma_wait(
                    0, tle.gpu.wgmma(qa, k_bf16, init_s, trans_b=True)
                )
                tle.gpu.barrier_arrive(ka_free, phaseIdx=sp)
                tle.gpu.barrier_wait(kb_ready, phaseIdx=sp)
                score = tle.gpu.wgmma_wait(
                    0, tle.gpu.wgmma(qb, k_bf16, score, trans_b=True)
                )
                maximum, denominator, alpha = _inline(
                    _online_softmax,
                    (
                        score,
                        maximum,
                        denominator,
                        score_to_log2,
                        ps,
                        alpha_shared,
                        h,
                        pempty,
                        pfull,
                        sp,
                    ),
                )
                packed_kv = _inline(
                    _pack_kv, (_inline(_expand_m1_raw0, (raw, sc_word)),)
                )
            else:
                raw, rope, sc_word = _inline(_load_m1_raw1, (raw_b, raw_rope, scales))
                lma_wait(tl.full((), 0, tl.int32))
                tle.gpu.barrier_arrive(raw_empty, phaseIdx=sp)
                tle.gpu.barrier_wait(ka_free, phaseIdx=sp)
                kv = _inline(_expand_m1_raw1, (raw, rope, sc_word))
                tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(k_bf16), _C2), kv)
                lma_wait(tl.full((), 0, tl.int32))
                tle.gpu.barrier_arrive(kb_ready, phaseIdx=sp)
                tle.gpu.barrier_wait(pfull, phaseIdx=sp)
                alpha = tl.load(tle.gpu.local_ptr(alpha_shared, (h,)))
                tle.gpu.barrier_wait(v_free, phaseIdx=sp)
                packed_kv = _inline(
                    _pack_kv, (_inline(_expand_m1_raw1, (raw, rope, sc_word)),)
                )
            o0, o1 = _inline(
                _pv_accum,
                (packed_kv, o0, o1, alpha, ps, v0, v1, v_free, pempty, sp, HALF),
            )
            step += 1
        _inline(
            _finish_and_store,
            (
                req_hg,
                slot,
                unsplit,
                phase,
                h,
                vcol,
                maximum,
                denominator,
                o0,
                o1,
                score_to_log2,
                inverse_shared,
                final,
                done,
                out,
                lse,
                partial,
                partial_lse,
                sink_base,
                HALF,
                HAS_SINK,
                WHOLE_ONLY,
            ),
        )


@libentry()
@triton.jit
def _attention_m1_ws(
    q,
    cache,
    indices,
    lengths,
    extra_cache,
    extra_indices,
    extra_lengths,
    metadata,
    prefix,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    batch,
    slots,
    stride_i64,
    pages,
    extra_stride_i64,
    extra_pages,
    score_to_log2,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    EXTRA_PAGE_LOG2: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
):
    qa = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    qb = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    raw_a = tle.gpu.alloc(
        (TOKEN_TILE, FIRST_HALF_DATA_BYTES // 2),
        tl.bfloat16,
        nv_mma_shared_layout=False,
    )
    raw_b = tle.gpu.alloc(
        (TOKEN_TILE, FIRST_HALF_DATA_BYTES // 2),
        tl.bfloat16,
        nv_mma_shared_layout=False,
    )
    raw_rope = tle.gpu.alloc(
        (TOKEN_TILE, ROPE_DIM), tl.bfloat16, nv_mma_shared_layout=False
    )
    k_bf16 = tle.gpu.alloc((TOKEN_TILE, HALF_DIM), tl.bfloat16)
    ps = tle.gpu.alloc((HEADS, TOKEN_TILE), tl.bfloat16)
    v0 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    v1 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    v_free = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    scales = tle.gpu.alloc(
        (TOKEN_TILE * PIPELINE_HALVES,), tl.uint32, nv_mma_shared_layout=False
    )
    mask_shared = tle.gpu.alloc((TOKEN_TILE,), tl.int32, nv_mma_shared_layout=False)
    alpha = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    inverse = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    qready = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    raw_empty = tle.gpu.alloc_barrier(
        arrive_count=BOTH_CONSUMER_WARPS, init=tle.gpu.READY
    )
    raw_full = tle.gpu.alloc_barrier(arrive_count=PRODUCER_WARPS)
    ka_free = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    kb_ready = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pfull = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pempty = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    final = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    done = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    common = (
        q,
        lengths,
        extra_lengths,
        metadata,
        prefix,
        partial,
        partial_lse,
        qa,
        qb,
        raw_a,
        raw_b,
        raw_rope,
        k_bf16,
        scales,
        mask_shared,
        ps,
        v0,
        v1,
        v_free,
        alpha,
        inverse,
        qready,
        raw_empty,
        raw_full,
        ka_free,
        kb_ready,
        pfull,
        pempty,
        final,
        done,
        batch,
        slots,
        score_to_log2,
        TOPK,
        EXTRA,
        EXTRA_TOPK,
    )
    prod = (
        cache,
        indices,
        lengths,
        extra_cache,
        extra_indices,
        extra_lengths,
        metadata,
        raw_a,
        raw_b,
        raw_rope,
        scales,
        mask_shared,
        raw_empty,
        raw_full,
        batch,
        stride_i64,
        pages,
        extra_stride_i64,
        extra_pages,
        TOPK,
        PAGE,
        EXTRA,
        EXTRA_TOPK,
        EXTRA_PAGE,
        PAGE_LOG2,
        EXTRA_PAGE_LOG2,
        WHOLE_ONLY,
    )
    tle.gpu.warp_specialize(
        [
            (
                _consume_m1,
                common + (0, out, lse, sink, HAS_SINK, WHOLE_ONLY, HEAD_GROUPS),
            ),
            (
                _consume_m1,
                common + (1, out, lse, sink, HAS_SINK, WHOLE_ONLY, HEAD_GROUPS),
            ),
            (_produce_m1, prod),
        ],
        worker_num_warps=[8, 4],
        worker_num_regs=[208, 64],
    )


# ============================================================================
# V32 BF16 persistent 8/8/4 kernel (656 B/token, zero schedule)
# ============================================================================


@triton.jit
def v32_request_range(
    part, tiles_per_part, extra_parts, TILES: tl.constexpr, SPLITS: tl.constexpr
):
    """Map one nonempty partition to its first and last request and tile offsets."""
    if SPLITS:
        first = part // SPLITS
        first_block = (part % SPLITS) * (TILES // SPLITS)
        last = first
        last_block = first_block + (TILES // SPLITS)
    else:
        begin_g = part * tiles_per_part + tl.minimum(part, extra_parts)
        end_g = begin_g + tiles_per_part + (part < extra_parts).to(tl.int32)
        first = begin_g // TILES
        first_block = begin_g - first * TILES
        last = (end_g - 1) // TILES
        last_block = end_g - last * TILES
    return first, first_block, last, last_block


@triton.jit
def _produce_v32(
    cache,
    indices,
    raw_a,
    raw_b,
    krope,
    scales,
    mask_shared,
    raw_empty,
    rope_empty,
    raw_full,
    tiles_per_part,
    extra_parts,
    EVEN_SPLITS: tl.constexpr,
    stride_i64,
    pages,
    TOPK: tl.constexpr,
    TILES: tl.constexpr,
    PAGE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    part = tl.program_id(0)
    first, first_block, last, last_block = _inline(
        v32_request_range, (part, tiles_per_part, extra_parts, TILES, EVEN_SPLITS)
    )
    row = tle.gpu.set_layout(tl.arange(0, TOKEN_TILE), tle.gpu.SlicedEncoding(1, _PC))
    source_row = row % 8 * 8 + row // 8
    rr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(64, 128) - 64)[:, None], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    cc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(256, 272) - 256)[None, :], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    rrope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(128, 192) - 128)[:, None], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    crope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(384, 392) - 384)[None, :], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    cap = pages * PAGE
    bound = (
        tl.maximum(pages - 1, 0).to(tl.uint64) * stride_i64.to(tl.uint64)
        + tl.full((), 1, tl.uint64) * PAGE * KV_TOKEN_BYTES_V32
    )
    step = 0
    for request in tl.range(first, last + 1, num_stages=1):
        outer_loop(tl.full((), 0, tl.int32))
        begin = tl.where(request == first, first_block, 0)
        end = tl.where(request == last, last_block, TILES)
        ids = indices + request * TOPK
        for block in tl.range(begin, end, num_stages=1):
            sp = step & 1
            pos = block * TOKEN_TILE + source_row
            token = tl.load(ids + pos, mask=pos < TOPK, other=-1)
            good = (pos < TOPK) & (token >= 0) & (token < cap)
            token = tl.where(good, token, cap)
            if IS_CONTIG:
                base = cache + token.to(tl.int64) * KV_TOKEN_BYTES_V32
            else:
                base = (
                    cache
                    + (token >> PAGE_LOG2).to(tl.int64) * stride_i64
                    + (token & (PAGE - 1)) * KV_TOKEN_BYTES_V32
                )
            tle.gpu.barrier_wait(raw_empty, phaseIdx=sp)
            copy_sixteen(
                tle.gpu.local_ptr(scales, (row * 4,)).to(tl.uint64).to(tl.uint32),
                (base + SCALE_OFF_V32).to(tl.uint64),
                cache.to(tl.uint64),
                bound,
            )
            copy_sixteen(
                tle.gpu.local_ptr(raw_a, (rr, cc * COPY16_ELEMENTS))
                .to(tl.uint64)
                .to(tl.uint32),
                (base[:, None] + cc * COPY16_BYTES).to(tl.uint64),
                cache.to(tl.uint64),
                bound,
            )
            copy_sixteen(
                tle.gpu.local_ptr(raw_b, (rr, cc * COPY16_ELEMENTS))
                .to(tl.uint64)
                .to(tl.uint32),
                (base[:, None] + FIRST_HALF_DATA_BYTES + cc * COPY16_BYTES).to(
                    tl.uint64
                ),
                cache.to(tl.uint64),
                bound,
            )
            tle.gpu.barrier_wait(rope_empty, phaseIdx=sp)
            tl.store(tle.gpu.local_ptr(mask_shared, (row,)), good.to(tl.int32))
            copy_sixteen(
                tle.gpu.local_ptr(krope, (rrope, crope * COPY16_ELEMENTS))
                .to(tl.uint64)
                .to(tl.uint32),
                (base[:, None] + ROPE_OFF_V32 + crope * COPY16_BYTES).to(tl.uint64),
                cache.to(tl.uint64),
                bound,
            )
            copy_wait(tl.full((), 0, tl.int32))
            lma_wait(tl.full((), 0, tl.int32))
            tle.gpu.barrier_arrive(raw_full, phaseIdx=sp)
            step += 1


@triton.jit
def _consume_v32(
    q,
    partial,
    partial_lse,
    qa,
    qb,
    qrope,
    raw_a,
    raw_b,
    k_bf16,
    krope,
    scales,
    mask_shared,
    ps,
    v0,
    v1,
    v_free,
    alpha_shared,
    inverse_shared,
    qready,
    raw_empty,
    rope_empty,
    raw_full,
    ka_free,
    kb_ready,
    pfull,
    pempty,
    final,
    done,
    tiles_per_part,
    extra_parts,
    EVEN_SPLITS: tl.constexpr,
    slots,
    score_to_log2,
    TILES: tl.constexpr,
    HALF: tl.constexpr,
    out,
    lse,
    sink,
    HAS_SINK: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
):
    part = tl.program_id(0)
    hg = tl.program_id(1) if HEAD_GROUPS > 1 else 0
    first, first_block, last, last_block = _inline(
        v32_request_range, (part, tiles_per_part, extra_parts, TILES, EVEN_SPLITS)
    )
    h = tl.arange(0, HEADS)
    vcol = tl.arange(0, PV_TILE)
    sink_base = sink + hg * HEADS
    slot_base = hg * slots
    step = 0
    for request in tl.range(first, last + 1, num_stages=1):
        outer_loop(tl.full((), 0, tl.int32))
        begin = tl.where(request == first, first_block, 0)
        end = tl.where(request == last, last_block, TILES)
        slot = slot_base + request + part
        unsplit = (begin == 0) & (end == TILES)
        req_hg = request * HEAD_GROUPS + hg
        q_base = q + req_hg * HEADS * 576
        qt = tle.load(
            q_base
            + h[:, None] * 576
            + HALF * HALF_DIM
            + tl.arange(0, HALF_DIM)[None, :],
            is_async=True,
        )
        if HALF == 0:
            tl.store(tle.gpu.local_ptr(qa), qt)
        else:
            tl.store(tle.gpu.local_ptr(qb), qt)
            qr = tle.load(
                q_base + h[:, None] * 576 + 512 + tl.arange(0, ROPE_DIM)[None, :],
                is_async=True,
            )
            tl.store(tle.gpu.local_ptr(qrope), qr)
        lma_wait(tl.full((), 0, tl.int32))
        phase = (request - first) & 1
        tle.gpu.barrier_arrive(qready, phaseIdx=phase)
        tle.gpu.barrier_wait(qready, phaseIdx=phase)
        maximum = tl.full((HEADS,), EMPTY_SCORE, tl.float32)
        denominator = tl.zeros((HEADS,), tl.float32)
        o0 = tl.zeros((HEADS, PV_TILE), tl.float32)
        o1 = tl.zeros((HEADS, PV_TILE), tl.float32)
        for _block in tl.range(begin, end, num_stages=1):
            sp = step & 1
            tle.gpu.barrier_wait(raw_full, phaseIdx=sp)
            if HALF == 0:
                raw, s0, s1 = _inline(_load_v32_raw, (raw_a, scales, 0))
                valid = (
                    tl.load(tle.gpu.local_ptr(mask_shared, (h,)), volatile=False) != 0
                )
            else:
                raw, s0, s1 = _inline(_load_v32_raw, (raw_b, scales, 1))
            lma_wait(tl.full((), 0, tl.int32))
            tle.gpu.barrier_arrive(raw_empty, phaseIdx=sp)
            if HALF == 0:
                kv = _inline(_expand_v32_raw, (raw, s0, s1))
                tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(k_bf16), _C2), kv)
                init_s = tl.broadcast_to(
                    tl.where(valid[None, :], 0.0, float("-inf")), (HEADS, TOKEN_TILE)
                )
                score = tle.gpu.wgmma_wait(
                    0, tle.gpu.wgmma(qa, k_bf16, init_s, trans_b=True)
                )
                tle.gpu.barrier_arrive(ka_free, phaseIdx=sp)
                tle.gpu.barrier_wait(kb_ready, phaseIdx=sp)
                score = tle.gpu.wgmma(qb, k_bf16, score, trans_b=True)
                score = tle.gpu.wgmma(qrope, krope, score, trans_b=True)
                score = tle.gpu.wgmma_wait(0, score)
                tle.gpu.barrier_arrive(rope_empty, phaseIdx=sp)
                maximum, denominator, alpha = _inline(
                    _online_softmax,
                    (
                        score,
                        maximum,
                        denominator,
                        score_to_log2,
                        ps,
                        alpha_shared,
                        h,
                        pempty,
                        pfull,
                        sp,
                    ),
                )
            else:
                tle.gpu.barrier_wait(ka_free, phaseIdx=sp)
                kv = _inline(_expand_v32_raw, (raw, s0, s1))
                tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(k_bf16), _C2), kv)
                lma_wait(tl.full((), 0, tl.int32))
                tle.gpu.barrier_arrive(kb_ready, phaseIdx=sp)
                tle.gpu.barrier_wait(pfull, phaseIdx=sp)
                alpha = tl.load(tle.gpu.local_ptr(alpha_shared, (h,)))
                tle.gpu.barrier_wait(v_free, phaseIdx=sp)
            packed_kv = _inline(_pack_kv, (_inline(_expand_v32_raw, (raw, s0, s1)),))
            o0, o1 = _inline(
                _pv_accum,
                (packed_kv, o0, o1, alpha, ps, v0, v1, v_free, pempty, sp, HALF),
            )
            step += 1
        _inline(
            _finish_and_store,
            (
                req_hg,
                slot,
                unsplit,
                phase,
                h,
                vcol,
                maximum,
                denominator,
                o0,
                o1,
                score_to_log2,
                inverse_shared,
                final,
                done,
                out,
                lse,
                partial,
                partial_lse,
                sink_base,
                HALF,
                HAS_SINK,
                WHOLE_ONLY,
            ),
        )


@libentry()
@triton.jit
def _attention_v32_ws(
    q,
    cache,
    indices,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    tiles_per_part,
    extra_parts,
    EVEN_SPLITS: tl.constexpr,
    slots,
    stride_i64,
    pages,
    score_to_log2,
    TOPK: tl.constexpr,
    TILES: tl.constexpr,
    PAGE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
):
    qa = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    qb = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    qrope = tle.gpu.alloc((HEADS, ROPE_DIM), tl.bfloat16)
    raw_a = tle.gpu.alloc(
        (TOKEN_TILE, FIRST_HALF_DATA_BYTES // 2),
        tl.bfloat16,
        nv_mma_shared_layout=False,
    )
    raw_b = tle.gpu.alloc(
        (TOKEN_TILE, FIRST_HALF_DATA_BYTES // 2),
        tl.bfloat16,
        nv_mma_shared_layout=False,
    )
    k_bf16 = tle.gpu.alloc((TOKEN_TILE, HALF_DIM), tl.bfloat16)
    krope = tle.gpu.alloc((TOKEN_TILE, ROPE_DIM), tl.bfloat16)
    ps = tle.gpu.alloc((HEADS, TOKEN_TILE), tl.bfloat16)
    v0 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    v1 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    scales = tle.gpu.alloc((TOKEN_TILE * 4,), tl.float32, nv_mma_shared_layout=False)
    mask_shared = tle.gpu.alloc((TOKEN_TILE,), tl.int32, nv_mma_shared_layout=False)
    alpha = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    inverse = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    v_free = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    qready = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    raw_empty = tle.gpu.alloc_barrier(
        arrive_count=BOTH_CONSUMER_WARPS, init=tle.gpu.READY
    )
    rope_empty = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    raw_full = tle.gpu.alloc_barrier(arrive_count=PRODUCER_WARPS)
    ka_free = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    kb_ready = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pfull = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pempty = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    final = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    done = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    common = (
        q,
        partial,
        partial_lse,
        qa,
        qb,
        qrope,
        raw_a,
        raw_b,
        k_bf16,
        krope,
        scales,
        mask_shared,
        ps,
        v0,
        v1,
        v_free,
        alpha,
        inverse,
        qready,
        raw_empty,
        rope_empty,
        raw_full,
        ka_free,
        kb_ready,
        pfull,
        pempty,
        final,
        done,
        tiles_per_part,
        extra_parts,
        EVEN_SPLITS,
        slots,
        score_to_log2,
        TILES,
    )
    prod = (
        cache,
        indices,
        raw_a,
        raw_b,
        krope,
        scales,
        mask_shared,
        raw_empty,
        rope_empty,
        raw_full,
        tiles_per_part,
        extra_parts,
        EVEN_SPLITS,
        stride_i64,
        pages,
        TOPK,
        TILES,
        PAGE,
        PAGE_LOG2,
        IS_CONTIG,
    )
    tle.gpu.warp_specialize(
        [
            (
                _consume_v32,
                common + (0, out, lse, sink, HAS_SINK, WHOLE_ONLY, HEAD_GROUPS),
            ),
            (
                _consume_v32,
                common + (1, out, lse, sink, HAS_SINK, WHOLE_ONLY, HEAD_GROUPS),
            ),
            (_produce_v32, prod),
        ],
        worker_num_warps=[8, 4],
        worker_num_regs=[208, 64],
    )


# ============================================================================
# Host wrappers and backend entry point
# ============================================================================


@functools.cache
def _mp_count(device_index: int) -> int:
    return torch.musa.get_device_properties(device_index).multi_processor_count


@functools.cache
def _is_ph1(device_index: int) -> bool:
    try:
        return (
            tuple(torch.musa.get_device_capability(device_index)) == MTHREADS_CAPABILITY
        )
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _mthreads_cache_and_ids_supported(cache, ids, *, token_bytes: int) -> bool:
    page = cache.shape[1]
    return not (
        page <= 0
        or page & (page - 1)
        or cache.shape[2:] != (1, token_bytes)
        or cache.element_size() != 1
        or cache.stride(-1) != 1
        or cache.stride(1) != token_bytes
        or cache.stride(0) % 16
        or cache.data_ptr() % 16
        or ids is None
        or not ids.is_contiguous()
    )


def _mthreads_q_out_lse_supported(q, out, lse, *, head_dim_k: int) -> bool:
    if (
        q.shape[0] <= 0
        or q.dtype != torch.bfloat16
        or q.shape[1] != 1
        or q.shape[2] <= 0
        or q.shape[2] % 64 != 0
        or q.shape[3] != head_dim_k
        or not q.is_contiguous()
    ):
        return False
    expected_out = (q.shape[0], 1, q.shape[2], 512)
    if out is not None and (
        tuple(out.shape) != expected_out
        or out.dtype != q.dtype
        or not out.is_contiguous()
    ):
        return False
    if lse is not None and (lse.dtype != torch.float32 or not lse.is_contiguous()):
        return False
    return True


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
    if not _is_ph1(q.device.index or 0):
        return False
    if topk_length is None or (extra_kv is not None and extra_topk_length is None):
        return False
    if not _mthreads_q_out_lse_supported(q, out, lse, head_dim_k=512):
        return False
    if not _mthreads_cache_and_ids_supported(kv, indices, token_bytes=584):
        return False
    if extra_kv is not None and not _mthreads_cache_and_ids_supported(
        extra_kv, extra_indices, token_bytes=584
    ):
        return False
    return True


def can_use_v32(q, kv, indices, out, lse, topk_length=None):
    if topk_length is not None or not _is_ph1(q.device.index or 0):
        return False
    if not _mthreads_q_out_lse_supported(q, out, lse, head_dim_k=576):
        return False
    return _mthreads_cache_and_ids_supported(kv, indices, token_bytes=656)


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
    batch = q.shape[0]
    head_groups = q.shape[2] // 64
    mp_count = _mp_count(q.device.index or 0)
    kv_u8 = kv.view(torch.uint8)
    has_extra = extra_kv is not None
    extra_u8 = extra_kv.view(torch.uint8) if has_extra else kv_u8
    extra_ids = extra_indices if has_extra else indices
    extra_len = extra_topk_length if has_extra else topk_length
    topk = indices.shape[-1]
    extra_topk = extra_ids.shape[-1] if has_extra else 0
    sink = attn_sink if attn_sink is not None else lse
    whole_only = not has_extra and topk <= 128 and batch * head_groups <= 2 * mp_count
    if whole_only:
        parts = batch
        slots = 1
        metadata = prefix = topk_length
        partial = partial_lse = lse
    else:
        if sched_meta is not None and sched_meta.tile_scheduler_metadata is not None:
            metadata = sched_meta.tile_scheduler_metadata
            prefix = sched_meta.num_splits
            parts = metadata.shape[0]
        else:
            parts = mp_count
            metadata = torch.empty(
                (parts, METADATA_STRIDE.value), dtype=torch.int32, device=q.device
            )
            prefix = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
            _make_schedule[(parts,)](
                topk_length,
                extra_len,
                metadata,
                prefix,
                batch,
                parts,
                topk,
                extra_topk,
                has_extra,
                triton.next_power_of_2(batch),
                num_warps=SCHEDULE_WARPS,
            )
            if sched_meta is not None:
                sched_meta.tile_scheduler_metadata = metadata
                sched_meta.num_splits = prefix
        slots = batch + parts
        partial = torch.empty(
            (head_groups * slots, 64, 512), dtype=torch.bfloat16, device=q.device
        )
        partial_lse = torch.empty(
            (head_groups * slots, 64), dtype=torch.float32, device=q.device
        )
    grid = (parts,) if head_groups == 1 else (parts, head_groups)
    _attention_m1_ws[grid](
        q,
        kv_u8,
        indices,
        topk_length,
        extra_u8,
        extra_ids,
        extra_len,
        metadata,
        prefix,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        batch,
        slots,
        kv_u8.stride(0),
        kv_u8.shape[0],
        extra_u8.stride(0) if has_extra else 0,
        extra_u8.shape[0] if has_extra else 0,
        float(sm_scale * LOG2E),
        topk,
        kv_u8.shape[1],
        has_extra,
        extra_topk,
        extra_u8.shape[1] if has_extra else 1,
        attn_sink is not None,
        PAGE_LOG2=kv_u8.shape[1].bit_length() - 1,
        EXTRA_PAGE_LOG2=(extra_u8.shape[1].bit_length() - 1) if has_extra else 0,
        WHOLE_ONLY=whole_only,
        HEAD_GROUPS=head_groups,
        extern_libs=_extern_libs(),
        **_BF16_VEC_OPTS,
    )
    if whole_only:
        return
    group = 1 if batch <= 16 else (2 if batch <= 64 else 4)
    if head_groups == 1:
        combine[(batch, 64 // group)](
            partial,
            partial_lse,
            prefix,
            sink,
            out,
            lse,
            attn_sink is not None,
            group,
            num_warps=2 if batch <= 64 else 4,
        )
    else:
        _combine_hg[(batch * head_groups, 64 // group)](
            partial,
            partial_lse,
            prefix,
            sink,
            out,
            lse,
            batch,
            parts,
            slots,
            1,
            head_groups,
            attn_sink is not None,
            False,
            group,
            num_warps=2 if batch <= 64 else 4,
        )


def _choose_v32_parts(batch: int, tiles: int, max_parts: int) -> int:
    """Pick PH1 V32 partition count balancing occupancy against straddle/combine cost."""
    total_tiles = batch * tiles
    if total_tiles <= max_parts:
        return total_tiles
    opt_tiles = (total_tiles + max_parts - 1) // max_parts
    reqs_per_part = (batch + max_parts - 1) // max_parts
    if batch % reqs_per_part == 0:
        whole_parts = batch // reqs_per_part
        if reqs_per_part * tiles <= opt_tiles + 6:
            return whole_parts
    if batch < max_parts:
        max_splits = min(tiles, max_parts // batch)
        margin = 3 if batch <= 8 else 1
        for splits in range(max_splits, 0, -1):
            if tiles % splits == 0:
                if tiles // splits <= opt_tiles + margin:
                    return batch * splits
                break
    return max_parts


def _use_v32_fp8(batch: int, head_groups: int, topk: int, mp_count: int) -> bool:
    """Route wave-efficient long-topk V32 calls to native FP8 4x4w+4w SQMMA."""
    if topk < 1024:
        return False
    eff_ctas = batch * head_groups
    waves = (eff_ctas + mp_count - 1) // mp_count
    return eff_ctas * 5 >= waves * mp_count * 4


def sparse_decode_v32(q, kv, indices, *, attn_sink, out, lse, sm_scale, scale_fmt=None):
    batch = q.shape[0]
    head_groups = q.shape[2] // 64
    topk = indices.shape[-1]
    kv_u8 = kv.view(torch.uint8)
    page_size = kv_u8.shape[1]
    page_stride = kv_u8.stride(0)
    is_contig = page_stride == page_size * KV_TOKEN_BYTES_V32.value
    mp_count = _mp_count(q.device.index or 0)
    sink = attn_sink if attn_sink is not None else lse
    if _use_v32_fp8(batch, head_groups, topk, mp_count):
        tiles_fp8 = triton.cdiv(topk, TOKEN_TILE_FP8.value)
        grid = (batch,) if head_groups == 1 else (batch, head_groups)
        _attention_v32_fp8_ws[grid](
            q,
            kv_u8,
            indices,
            out,
            lse,
            sink,
            page_stride,
            kv_u8.shape[0],
            float(sm_scale * LOG2E),
            topk,
            tiles_fp8,
            page_size,
            page_size.bit_length() - 1,
            is_contig,
            attn_sink is not None,
            head_groups,
            extern_libs=_extern_libs(),
            **_V32_FP8_OPTS,
        )
        return
    tiles = triton.cdiv(topk, TOKEN_TILE.value)
    parts = _choose_v32_parts(batch, tiles, mp_count)
    whole_only = batch % parts == 0
    slots = 1 if whole_only else batch + parts
    if whole_only:
        partial = partial_lse = lse
    else:
        partial = torch.empty(
            (head_groups * slots, 64, 512), dtype=torch.bfloat16, device=q.device
        )
        partial_lse = torch.empty(
            (head_groups * slots, 64), dtype=torch.float32, device=q.device
        )
    grid = (parts,) if head_groups == 1 else (parts, head_groups)
    # _choose_v32_parts never returns more partitions than tiles. Specialize
    # only when each request spans the same number of whole partitions.
    tiles_per_part, extra_parts = divmod(batch * tiles, parts)
    splits = parts // batch if parts % batch == 0 and not extra_parts else 0
    # Keep the V32 gather and constant-offset optimizations local to this path.
    _attention_v32_ws[grid](
        q,
        kv_u8,
        indices,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        tiles_per_part,
        extra_parts,
        splits,
        slots,
        page_stride,
        kv_u8.shape[0],
        float(sm_scale * LOG2E),
        topk,
        tiles,
        page_size,
        page_size.bit_length() - 1,
        attn_sink is not None,
        whole_only,
        is_contig,
        head_groups,
        extern_libs=_extern_libs(),
        enable_backend_opt=False,
        enable_llc_opt=False,
        llc_options=(
            _V32_FP8_OPTS["llc_options"]
            + " -mtgpu-tiny-offset-hint=1 -mtgpu-enable-const-calc=1"
        ),
        **_BF16_VEC_OPTS,
    )
    if whole_only:
        return
    if head_groups > 1:
        group = 1 if batch <= 16 else (2 if batch <= 64 else 4)
        _combine_hg[(batch * head_groups, 64 // group)](
            partial,
            partial_lse,
            lse,
            sink,
            out,
            lse,
            batch,
            parts,
            slots,
            tiles,
            head_groups,
            attn_sink is not None,
            True,
            group,
            num_warps=2 if batch <= 64 else 4,
        )
    elif batch <= 4 and parts >= 16:
        max_splits = triton.next_power_of_2(
            min(parts, (parts + batch - 1) // batch + 1)
        )
        if batch <= 2:
            block_d, chunk, warps = 64, min(16, max_splits), 2 if batch == 1 else 1
        else:
            block_d, chunk, warps = 128, min(8, max_splits), 1
        combine_uniform_many[(batch * 64 * (512 // block_d),)](
            partial,
            partial_lse,
            sink,
            out,
            lse,
            batch,
            parts,
            tiles,
            attn_sink is not None,
            max_splits,
            chunk,
            block_d,
            num_warps=warps,
        )
    else:
        group = 1 if batch <= 16 else (2 if batch <= 64 else 4)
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
            num_warps=2 if batch <= 64 else 4,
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
    """Sparse FP8 MLA decode on MThreads PH1; falls back to generic otherwise."""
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
        usable=_is_ph1(q.device.index or 0),
        can_use_model1=can_use_model1,
        run_model1=sparse_decode_model1,
        can_use_v32=can_use_v32,
        run_v32=sparse_decode_v32,
    )
