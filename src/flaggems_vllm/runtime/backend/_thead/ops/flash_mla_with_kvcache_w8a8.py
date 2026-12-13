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

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

from flaggems_vllm.runtime.backend._thead.ops._flash_mla_w8a8_common import (
    HEAD_DIM_NOPE,
    HEAD_DIM_ROPE,
    HEAD_DIM_TOTAL,
    LN_2,
    LOG2_E,
    MIN_PROBABILITY_SCALE,
    PAGE_BLOCK_SIZE,
    PPU_W8A8_DENSE_TLE_PRIMITIVES,
    is_ppu_tle_supported,
    sum_and_max,
    swizzled_2d,
)

logger = logging.getLogger(__name__)

# Leave headroom below 127.0 so round-to-nearest cannot overflow signed int8.
P7_INV_MAX_QUANT = tl.constexpr(1.0 / 126.99)
# Per-head P7 quantization error bound threshold triggering exact 15-bit P15 repair.
# Kept strictly below the 0.15 W8A8 tolerance so low-weight tail truncation and
# high-variance scale outliers always repair cleanly to 15-bit precision.
P7_ERR_REPAIR_THRESHOLD = tl.constexpr(0.125)
P7_TRUNC_TRANSITION_MULT = tl.constexpr(2.0)
MAX_GPU_SORT_BATCH = 2048


# PPU inline assembly rounds 4 FP32 probabilities in [0, 127] to signed int8
# and packs them into one i32 via ppu.prmt.b32 without scalar extraction loops.
P7_NORMALIZED_PACKED_ASM = tl.constexpr(
    """{
.reg .s32 q<4>;
.reg .f32 r<4>;
.reg .b32 pair0, pair1;
ppu.add.rn.f32 r0, $1, 0f3F000000;
ppu.cvt.rmi.s32.f32 q0, r0;
ppu.add.rn.f32 r1, $2, 0f3F000000;
ppu.cvt.rmi.s32.f32 q1, r1;
ppu.add.rn.f32 r2, $3, 0f3F000000;
ppu.cvt.rmi.s32.f32 q2, r2;
ppu.add.rn.f32 r3, $4, 0f3F000000;
ppu.cvt.rmi.s32.f32 q3, r3;
ppu.prmt.b32 pair0, q0, q1, 0x5410;
ppu.prmt.b32 pair1, q2, q3, 0x5410;
ppu.prmt.b32 $0, pair0, pair1, 0x6420;
}"""
)


@triton.jit
def quantize_mla_probabilities_p7(normalized_probabilities):
    return tl.inline_asm_elementwise(
        P7_NORMALIZED_PACKED_ASM,
        "=r,f,f,f,f",
        [normalized_probabilities],
        dtype=tl.int8,
        is_pure=True,
        pack=4,
    )


@triton.jit
def sum_sum_max(sum_a_left, sum_b_left, max_left, sum_a_right, sum_b_right, max_right):
    return (
        sum_a_left + sum_a_right,
        sum_b_left + sum_b_right,
        tl.maximum(max_left, max_right),
    )


@triton.jit
def online_softmax_quantize(
    scores,
    ks_cur,
    maximum,
    denominator,
    err_acc,
    active_rest_quarter,
    BK: tl.constexpr,
    AXIS: tl.constexpr,
    SAFE_MAX: tl.constexpr,
    P15_REPAIR: tl.constexpr,
):
    new_maximum = tl.maximum(maximum, tl.max(scores, axis=AXIS))
    if SAFE_MAX:
        ref_maximum = tl.where(new_maximum == -float("inf"), 0.0, new_maximum)
    else:
        ref_maximum = new_maximum
    if AXIS == 0:
        probabilities = tl.exp2(scores - ref_maximum[None, :])
        scaled_probabilities = probabilities * ks_cur[:, None]
    else:
        probabilities = tl.exp2(scores - ref_maximum[:, None])
        scaled_probabilities = probabilities * ks_cur[None, :]
    rescale = tl.exp2(maximum - ref_maximum)
    if P15_REPAIR:
        probability_sum, scaled_probability_max = tl.reduce(
            (probabilities, scaled_probabilities), AXIS, sum_and_max
        )
        denominator = denominator * rescale + probability_sum
        probability_scale = tl.maximum(
            scaled_probability_max * P7_INV_MAX_QUANT, MIN_PROBABILITY_SCALE
        )
        inv_scale_256 = 256.0 / probability_scale
        if AXIS == 0:
            norm_256 = tl.trans(scaled_probabilities * inv_scale_256[None, :])
        else:
            norm_256 = scaled_probabilities * inv_scale_256[:, None]
        # Dual-limb 15-bit encoding: round(256 * norm) = 256 * p_hi + signed p_lo.
        encoded = tl.floor(norm_256 + 0.5).to(tl.int32)
        p_lo = encoded.to(tl.int8)
        p_q = ((encoded + 128) >> 8).to(tl.int8)
        out_scale = probability_scale * (1.0 / 256.0)
    else:
        probability_sum, scaled_probability_sum, scaled_probability_max = tl.reduce(
            (probabilities, scaled_probabilities, scaled_probabilities),
            AXIS,
            sum_sum_max,
        )
        denominator = denominator * rescale + probability_sum
        probability_scale = tl.maximum(
            scaled_probability_max * P7_INV_MAX_QUANT, MIN_PROBABILITY_SCALE
        )
        inv_scale = 1.0 / probability_scale
        if AXIS == 0:
            norm_p = tl.trans(scaled_probabilities * inv_scale[None, :])
        else:
            norm_p = scaled_probabilities * inv_scale[:, None]
        p_q = quantize_mla_probabilities_p7(norm_p)
        p_lo = p_q
        out_scale = probability_scale
        # Track per-head P7 error bound in one reduction barrier: exact 0.5*(N-1)
        # worst-case in the low-weight truncation regime, transitioning smoothly
        # toward 0.25*(N-1) in the dense symmetric-rounding regime.
        trans_thresh: tl.constexpr = P7_TRUNC_TRANSITION_MULT * BK
        s_rest = tl.maximum(scaled_probability_sum * inv_scale - 126.99, 0.0)
        eff_cap = active_rest_quarter * (
            1.0 + trans_thresh / tl.maximum(s_rest, trans_thresh)
        )
        tile_err = (127.0 * probability_scale) * (0.01 + tl.minimum(s_rest, eff_cap))
        err_acc = err_acc * rescale + tile_err
    return new_maximum, denominator, err_acc, rescale, out_scale, p_q, p_lo


@triton.jit
def split_page_range(
    length, split_idx, PAGES_PER_TILE: tl.constexpr, NUM_SPLITS: tl.constexpr
):
    total_pages = (length + 63) // 64
    if NUM_SPLITS > 1:
        total_tiles = (total_pages + PAGES_PER_TILE - 1) // PAGES_PER_TILE
        tiles_per_split = (total_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        start_page = split_idx * tiles_per_split * PAGES_PER_TILE
        end_page = tl.minimum(
            start_page + tiles_per_split * PAGES_PER_TILE, total_pages
        )
    else:
        start_page = 0
        end_page = total_pages
    return start_page, end_page


@triton.jit
def load_tile_pages(
    Table,
    batch,
    page_idx,
    end_page,
    TABLE_STRIDE: tl.constexpr,
    BK: tl.constexpr,
    MASKED: tl.constexpr,
):
    base = Table + batch * TABLE_STRIDE + page_idx
    if MASKED:
        p0 = tl.load(base, mask=page_idx < end_page, other=0).to(tl.int64)
        if BK == 128:
            p1 = tl.load(base + 1, mask=(page_idx + 1) < end_page, other=0).to(tl.int64)
        else:
            p1 = p0
    else:
        p0 = tl.load(base).to(tl.int64)
        if BK == 128:
            p1 = tl.load(base + 1).to(tl.int64)
        else:
            p1 = p0
    return p0, p1


@triton.jit
def tle_qk_dot(q_buf, q_pe_buf, kv_buf, kr_buf):
    content_scores = tl.dot(
        tl.load(tle.gpu.local_ptr(q_buf)),
        tl.trans(tl.load(tle.gpu.local_ptr(kv_buf))),
        out_dtype=tl.int32,
    ).to(tl.float32)
    tle.gpu.async_wait_group(0)
    return tl.dot(
        tl.load(tle.gpu.local_ptr(q_pe_buf)),
        tl.trans(tl.load(tle.gpu.local_ptr(kr_buf))),
        content_scores,
        out_dtype=tl.float32,
    )


@triton.jit
def tle_prefetch_kv(
    KV,
    kv_buf,
    p0,
    p1,
    valid_mask,
    rows,
    d512,
    is_p0_2d,
    tok64_2d,
    KV_STRIDE0: tl.constexpr,
    KV_STRIDE1: tl.constexpr,
    BK: tl.constexpr,
):
    if BK == 128:
        kv_ptrs = (
            tl.where(is_p0_2d, KV + p0 * KV_STRIDE0, KV + p1 * KV_STRIDE0)
            + tok64_2d * KV_STRIDE1
            + d512
        )
    else:
        kv_ptrs = KV + p0 * KV_STRIDE0 + rows * KV_STRIDE1 + d512
    tle.gpu.copy(kv_ptrs, kv_buf, [BK, 512], mask=valid_mask, other=0, is_async=True)
    tle.gpu.async_commit_group()


@triton.jit
def tle_load_kr_ks(
    KR,
    KS,
    kr_buf,
    p0,
    p1,
    rem_cur,
    rows,
    tokens,
    d64,
    is_p0_2d,
    tok64_2d,
    is_p0_1d,
    tok64_1d,
    KR_STRIDE0: tl.constexpr,
    KR_STRIDE1: tl.constexpr,
    KS_STRIDE0: tl.constexpr,
    KS_STRIDE1: tl.constexpr,
    BK: tl.constexpr,
    MASKED: tl.constexpr,
):
    if BK == 128:
        kr_ptrs = (
            tl.where(is_p0_2d, KR + p0 * KR_STRIDE0, KR + p1 * KR_STRIDE0)
            + tok64_2d * KR_STRIDE1
            + d64
        )
        ks_ptrs = (
            tl.where(is_p0_1d, KS + p0 * KS_STRIDE0, KS + p1 * KS_STRIDE0)
            + tok64_1d * KS_STRIDE1
        )
    else:
        kr_ptrs = KR + p0 * KR_STRIDE0 + rows * KR_STRIDE1 + d64
        ks_ptrs = KS + p0 * KS_STRIDE0 + tokens * KS_STRIDE1
    if MASKED:
        tle.gpu.copy(
            kr_ptrs, kr_buf, [BK, 64], mask=rows < rem_cur, other=0, is_async=True
        )
        tle.gpu.async_commit_group()
        return tl.load(ks_ptrs, mask=tokens < rem_cur, other=0.0)
    else:
        tle.gpu.copy(kr_ptrs, kr_buf, [BK, 64], is_async=True)
        tle.gpu.async_commit_group()
        return tl.load(ks_ptrs)


@triton.jit
def tle_softmax_pv_left(
    scores,
    ks_cur,
    maximum,
    denominator,
    err_acc,
    active_rest_quarter,
    kv_buf,
    p_buf,
    p_lo_buf,
    rescale_buf,
    cscale_buf,
    rows,
    d256_l,
    d256_r,
    acc_l,
    SOFTMAX_AXIS: tl.constexpr,
    SAFE_MAX: tl.constexpr,
    BK: tl.constexpr,
    USE_BARRIER: tl.constexpr,
    P15_REPAIR: tl.constexpr,
):
    maximum, denominator, err_acc, rescale, probability_scale, p_q, p_lo = (
        online_softmax_quantize(
            scores,
            ks_cur,
            maximum,
            denominator,
            err_acc,
            active_rest_quarter,
            BK,
            SOFTMAX_AXIS,
            SAFE_MAX,
            P15_REPAIR,
        )
    )
    tl.store(tle.gpu.local_ptr(p_buf), p_q)
    if P15_REPAIR:
        tl.store(tle.gpu.local_ptr(p_lo_buf), p_lo)
    tl.store(tle.gpu.local_ptr(rescale_buf), rescale)
    tl.store(tle.gpu.local_ptr(cscale_buf), probability_scale)
    kvl = tl.load(tle.gpu.local_ptr(kv_buf, indices=(rows, d256_l), shape=(BK, 256)))
    pq = tl.load(tle.gpu.local_ptr(p_buf))
    rs_pv = tl.load(tle.gpu.local_ptr(rescale_buf))
    cs_pv = tl.load(tle.gpu.local_ptr(cscale_buf))
    hl = tl.dot(pq, kvl, out_dtype=tl.int32)
    if P15_REPAIR:
        pq_lo = tl.load(tle.gpu.local_ptr(p_lo_buf))
        hl = tl.dot(pq_lo, kvl, hl * 256, out_dtype=tl.int32)
    else:
        pq_lo = pq
    acc_l = acc_l * rs_pv[:, None] + hl.to(tl.float32) * cs_pv[:, None]
    if USE_BARRIER:
        # Complete all kvl reads before launching the next async KV overwrite.
        tl.debug_barrier()
    kvr = tl.load(tle.gpu.local_ptr(kv_buf, indices=(rows, d256_r), shape=(BK, 256)))
    return maximum, denominator, err_acc, acc_l, pq, pq_lo, rs_pv, cs_pv, kvr


@triton.jit
def tle_pv_right(acc_r, pq, pq_lo, kvr, rs_pv, cs_pv, P15_REPAIR: tl.constexpr):
    hr = tl.dot(pq, kvr, out_dtype=tl.int32)
    if P15_REPAIR:
        hr = tl.dot(pq_lo, kvr, hr * 256, out_dtype=tl.int32)
    return acc_r * rs_pv[:, None] + hr.to(tl.float32) * cs_pv[:, None]


@triton.jit
def triton_softmax_pv_p15(
    scores,
    ks_cur,
    kv,
    maximum,
    denominator,
    acc,
    AXIS: tl.constexpr,
    SAFE_MAX: tl.constexpr,
):
    maximum, denominator, _, rescale, probability_scale, p_hi, p_lo = (
        online_softmax_quantize(
            scores, ks_cur, maximum, denominator, 0.0, 0.0, 128, AXIS, SAFE_MAX, True
        )
    )
    pv_hi = tl.dot(p_hi, kv, out_dtype=tl.int32)
    pv = tl.dot(p_lo, kv, pv_hi * 256, out_dtype=tl.int32)
    acc = acc * rescale[:, None] + pv.to(tl.float32) * probability_scale[:, None]
    return maximum, denominator, acc


@triton.jit
def store_split256_outputs(
    Out,
    Lse,
    ErrBuf,
    acc_l,
    acc_r,
    maximum,
    denominator,
    err_acc,
    batch,
    tbl_batch,
    split_idx,
    total_heads,
    heads_per_query,
    flat_h_1d,
    h_idx_1d,
    q_idx_1d,
    head_mask_1d,
    lse_stride0,
    lse_stride1,
    lse_stride2,
    NUM_SPLITS: tl.constexpr,
    SINGLE_QUERY: tl.constexpr,
    HEADS_ALIGNED: tl.constexpr,
    FLAT_Q2: tl.constexpr,
    CONTIG_Q2_H16: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    P15_REPAIR: tl.constexpr,
):
    d256_l = tl.arange(0, 256)[None, :]
    d256_r = tl.arange(256, 512)[None, :]
    # Zero-visible rows have acc == 0, so replacing denom == 0 with 1.0 yields 0.0.
    valid_row = (
        (denominator > 0.0) if HEADS_ALIGNED else ((denominator > 0.0) & head_mask_1d)
    )
    safe_d = tl.where(valid_row, denominator, 1.0)
    inv_d = 1.0 / safe_d
    if NUM_SPLITS > 1:
        # -inf marks empty splits so merge_splits_kernel skips them.
        lse = tl.where(valid_row, maximum * LN_2 + tl.log(safe_d), -float("inf"))
        if FLAT_Q2:
            split_row = (
                (tbl_batch * NUM_SPLITS + split_idx) * total_heads
                + (batch & 1) * heads_per_query
                + flat_h_1d
            )
        else:
            split_row = (batch * NUM_SPLITS + split_idx) * total_heads + flat_h_1d
        out_base = Out + split_row[:, None] * 512
        lse_ptrs = Lse + split_row
        err_ptrs = ErrBuf + split_row
        out_l = (acc_l * inv_d[:, None]).to(tl.float32)
        out_r = (acc_r * inv_d[:, None]).to(tl.float32)
    else:
        # Match FlashMLA convention: +inf LSE when a row sees no valid tokens.
        lse = tl.where(valid_row, maximum * LN_2 + tl.log(safe_d), float("inf"))
        if FLAT_Q2:
            q_idx_s = batch & 1
            out_base = Out + (batch * heads_per_query + flat_h_1d[:, None]) * 512
            lse_ptrs = (
                Lse
                + tbl_batch * lse_stride0
                + flat_h_1d * lse_stride1
                + q_idx_s * lse_stride2
            )
            err_ptrs = ErrBuf + batch * heads_per_query + flat_h_1d
        else:
            out_base = Out + (batch * total_heads + flat_h_1d[:, None]) * 512
            err_ptrs = ErrBuf + batch * total_heads + flat_h_1d
            if SINGLE_QUERY:
                lse_ptrs = Lse + batch * lse_stride0 + h_idx_1d * lse_stride1
            elif CONTIG_Q2_H16:
                q_h16 = (flat_h_1d >= 16).to(tl.int32)
                h_h16 = flat_h_1d & 15
                lse_ptrs = (
                    Lse
                    + batch * lse_stride0
                    + h_h16 * lse_stride1
                    + q_h16 * lse_stride2
                )
            else:
                lse_ptrs = (
                    Lse
                    + batch * lse_stride0
                    + h_idx_1d * lse_stride1
                    + q_idx_1d * lse_stride2
                )
        out_l = (acc_l * inv_d[:, None]).to(OUT_DTYPE)
        out_r = (acc_r * inv_d[:, None]).to(OUT_DTYPE)

    if HEADS_ALIGNED:
        tl.store(out_base + d256_l, out_l)
        tl.store(out_base + d256_r, out_r)
        tl.store(lse_ptrs, lse)
    else:
        tl.store(out_base + d256_l, out_l, mask=head_mask_1d[:, None])
        tl.store(out_base + d256_r, out_r, mask=head_mask_1d[:, None])
        tl.store(lse_ptrs, lse, mask=head_mask_1d)
    if not P15_REPAIR:
        err_val = tl.where(valid_row, err_acc * inv_d, 0.0)
        if HEADS_ALIGNED:
            tl.store(err_ptrs, err_val)
        else:
            tl.store(err_ptrs, err_val, mask=head_mask_1d)


@triton.jit
def load_kv_tile_triton(
    KV,
    KR,
    KS,
    Table,
    batch,
    page_idx,
    end_page,
    rem_cur,
    KV_STRIDE0: tl.constexpr,
    KV_STRIDE1: tl.constexpr,
    KR_STRIDE0: tl.constexpr,
    KR_STRIDE1: tl.constexpr,
    KS_STRIDE0: tl.constexpr,
    KS_STRIDE1: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    BK: tl.constexpr,
    MASKED: tl.constexpr,
):
    rows = tl.arange(0, BK)[:, None]
    tokens = tl.arange(0, BK)
    d512 = tl.arange(0, 512)[None, :]
    d64 = tl.arange(0, 64)[None, :]
    p0, p1 = load_tile_pages(Table, batch, page_idx, end_page, TABLE_STRIDE, BK, MASKED)
    if BK == 128:
        is_p0_2d = rows < 64
        tok64_2d = rows & 63
        kv_ptrs = (
            tl.where(is_p0_2d, KV + p0 * KV_STRIDE0, KV + p1 * KV_STRIDE0)
            + tok64_2d * KV_STRIDE1
            + d512
        )
        kr_ptrs = (
            tl.where(is_p0_2d, KR + p0 * KR_STRIDE0, KR + p1 * KR_STRIDE0)
            + tok64_2d * KR_STRIDE1
            + d64
        )
        ks_ptrs = (
            tl.where(tokens < 64, KS + p0 * KS_STRIDE0, KS + p1 * KS_STRIDE0)
            + (tokens & 63) * KS_STRIDE1
        )
    else:
        kv_ptrs = KV + p0 * KV_STRIDE0 + rows * KV_STRIDE1 + d512
        kr_ptrs = KR + p0 * KR_STRIDE0 + rows * KR_STRIDE1 + d64
        ks_ptrs = KS + p0 * KS_STRIDE0 + tokens * KS_STRIDE1
    if MASKED:
        row_mask = rows < rem_cur
        return (
            tl.load(kv_ptrs, mask=row_mask, other=0),
            tl.load(kr_ptrs, mask=row_mask, other=0),
            tl.load(ks_ptrs, mask=tokens < rem_cur, other=0.0),
        )
    else:
        return tl.load(kv_ptrs), tl.load(kr_ptrs), tl.load(ks_ptrs)


@triton.jit
def triton_qk_scores(q_val, qr_val, qs_log2, kv, kr, ks_cur, AXIS: tl.constexpr):
    content = tl.dot(q_val, tl.trans(kv), out_dtype=tl.int32).to(tl.float32)
    qk = tl.dot(qr_val, tl.trans(kr), content, out_dtype=tl.float32)
    if AXIS == 0:
        return tl.trans(qk) * qs_log2[None, :] * ks_cur[:, None]
    else:
        return qk * qs_log2[:, None] * ks_cur[None, :]


@triton.jit
def sort_requests_kernel(Lengths, Order, batch_size, N: tl.constexpr):
    offs = tl.arange(0, N)
    mask = offs < batch_size
    lens = tl.load(Lengths + offs, mask=mask, other=-1)
    first = tl.load(Lengths)
    # Uniform batches skip bitonic sort to avoid unnecessary register traffic.
    all_eq = tl.sum(tl.where(mask & (lens != first), 1, 0)) == 0
    if all_eq:
        tl.store(Order + offs, offs.to(tl.int32), mask=mask)
    else:
        keys = (lens.to(tl.int64) << 32) | (N - 1 - offs).to(tl.int64)
        sorted_keys = tl.sort(keys, descending=True)
        order = (N - 1 - (sorted_keys & 0xFFFFFFFF)).to(tl.int32)
        tl.store(Order + offs, order, mask=mask)


@triton.jit
def prep_flat_q2_kernel(
    Lengths,
    FlatOrder,
    EffLengths,
    batch_size,
    CAUSAL: tl.constexpr,
    SORT_REQUESTS: tl.constexpr,
    N: tl.constexpr,
):
    offs = tl.arange(0, N)
    mask = offs < batch_size
    lens = tl.load(Lengths + offs, mask=mask, other=-1)
    if SORT_REQUESTS:
        first = tl.load(Lengths)
        all_eq = tl.sum(tl.where(mask & (lens != first), 1, 0)) == 0
        if all_eq:
            order = offs.to(tl.int32)
        else:
            keys = (lens.to(tl.int64) << 32) | (N - 1 - offs).to(tl.int64)
            sorted_keys = tl.sort(keys, descending=True)
            order = (N - 1 - (sorted_keys & 0xFFFFFFFF)).to(tl.int32)
    else:
        order = offs.to(tl.int32)
    # Place q=1 and q=0 of the same request adjacently so their KV pages reuse L2.
    tl.store(FlatOrder + offs * 2, order * 2 + 1, mask=mask)
    tl.store(FlatOrder + offs * 2 + 1, order * 2, mask=mask)
    len_q0 = tl.maximum(lens - 1, 0) if CAUSAL else lens
    tl.store(EffLengths + offs * 2, len_q0, mask=mask)
    tl.store(EffLengths + offs * 2 + 1, lens, mask=mask)


@triton.jit
def dense_int8_mla_tle_kernel(
    Q,
    QR,
    KV,
    KR,
    KS,
    QS,
    Table,
    Lengths,
    BatchOrder,
    Out,
    Lse,
    ErrBuf,
    Q_STRIDE0: tl.constexpr,
    Q_STRIDE1: tl.constexpr,
    Q_STRIDE2: tl.constexpr,
    QR_STRIDE0: tl.constexpr,
    QR_STRIDE1: tl.constexpr,
    QR_STRIDE2: tl.constexpr,
    KV_STRIDE0: tl.constexpr,
    KV_STRIDE1: tl.constexpr,
    KR_STRIDE0: tl.constexpr,
    KR_STRIDE1: tl.constexpr,
    QS_STRIDE0: tl.constexpr,
    QS_STRIDE1: tl.constexpr,
    QS_STRIDE2: tl.constexpr,
    KS_STRIDE0: tl.constexpr,
    KS_STRIDE1: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    lse_stride0,
    lse_stride1,
    lse_stride2,
    total_heads,
    heads_per_query,
    softmax_scale,
    BH: tl.constexpr,
    BK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    USE_BATCH_ORDER: tl.constexpr,
    CAUSAL: tl.constexpr,
    SINGLE_QUERY: tl.constexpr,
    HEADS_ALIGNED: tl.constexpr,
    FLAT_Q2: tl.constexpr,
    CONTIG_Q2_H16: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    P15_REPAIR: tl.constexpr,
):
    """PPU TLE kernel parameterized over (BH=32, BK=128) and (BH=16, BK=64)."""
    PAGES_PER_TILE: tl.constexpr = BK // 64
    SOFTMAX_AXIS: tl.constexpr = 0 if BK == 128 else 1
    USE_BARRIER: tl.constexpr = BK == 128
    P_MAX_PHASE: tl.constexpr = 8 if BK == 128 else 4
    FULL_REST_QUARTER: tl.constexpr = 0.25 * (BK - 1)

    # Grid = (head_blocks, num_splits, batch) schedules longest requests first
    # while keeping head tiles of the same (split, batch) co-resident for L2 reuse.
    head_block = tl.program_id(0)
    split_idx = tl.program_id(1)
    raw_batch = tl.program_id(2)
    batch = (
        tl.load(BatchOrder + raw_batch).to(tl.int32) if USE_BATCH_ORDER else raw_batch
    )
    tbl_batch = (batch >> 1) if FLAT_Q2 else batch
    head_base = head_block * BH

    flat_h_1d = head_base + tl.arange(0, BH)
    head_mask_1d = flat_h_1d < total_heads
    if P15_REPAIR:
        err_check_ptrs = (
            ErrBuf + batch * heads_per_query + flat_h_1d
            if FLAT_Q2
            else ErrBuf + batch * total_heads + flat_h_1d
        )
        errs = (
            tl.load(err_check_ptrs)
            if HEADS_ALIGNED
            else tl.load(err_check_ptrs, mask=head_mask_1d, other=0.0)
        )
        # Negating <= catches NaN bounds conservatively as well as values above threshold.
        bad = (
            (~(errs <= P7_ERR_REPAIR_THRESHOLD))
            if HEADS_ALIGNED
            else (head_mask_1d & (~(errs <= P7_ERR_REPAIR_THRESHOLD)))
        )
        if tl.sum(bad.to(tl.int32), axis=0) == 0:
            return

    length = tl.load(Lengths + batch)
    start_page, end_page = split_page_range(
        length, split_idx, PAGES_PER_TILE, NUM_SPLITS
    )

    # BH=32/BK=128 uses 104 KiB SMEM (2 CTAs/SM); BH=16/BK=64 uses 51.7 KiB (4 CTAs/SM).
    q_buf = tle.gpu.alloc(
        [BH, 512], dtype=tl.int8, scope=tle.gpu.smem, layout=swizzled_2d(16, 32)
    )
    q_pe_buf = tle.gpu.alloc(
        [BH, 64], dtype=OUT_DTYPE, scope=tle.gpu.smem, layout=swizzled_2d(8, 8)
    )
    kv_buf = tle.gpu.alloc(
        [BK, 512], dtype=tl.int8, scope=tle.gpu.smem, layout=swizzled_2d(16, 32)
    )
    kr_buf = tle.gpu.alloc(
        [BK, 64], dtype=OUT_DTYPE, scope=tle.gpu.smem, layout=swizzled_2d(8, 8)
    )
    p_buf = tle.gpu.alloc(
        [BH, BK], dtype=tl.int8, scope=tle.gpu.smem, layout=swizzled_2d(16, P_MAX_PHASE)
    )
    if P15_REPAIR:
        p_lo_buf = tle.gpu.alloc(
            [BH, BK],
            dtype=tl.int8,
            scope=tle.gpu.smem,
            layout=swizzled_2d(16, P_MAX_PHASE),
        )
    else:
        p_lo_buf = p_buf
    rescale_buf = tle.gpu.alloc([BH], dtype=tl.float32, scope=tle.gpu.smem, layout=None)
    cscale_buf = tle.gpu.alloc([BH], dtype=tl.float32, scope=tle.gpu.smem, layout=None)

    safe_flat_1d = flat_h_1d if HEADS_ALIGNED else tl.where(head_mask_1d, flat_h_1d, 0)
    if SINGLE_QUERY or CONTIG_Q2_H16:
        q_idx_1d = 0
        h_idx_1d = safe_flat_1d
        qs_ptrs = QS + batch * QS_STRIDE0 + h_idx_1d * QS_STRIDE2
    else:
        q_idx_1d = safe_flat_1d // heads_per_query
        h_idx_1d = safe_flat_1d % heads_per_query
        qs_ptrs = (
            QS + batch * QS_STRIDE0 + q_idx_1d * QS_STRIDE1 + h_idx_1d * QS_STRIDE2
        )
        q_len = total_heads // heads_per_query
        query_limit = (
            (length - (q_len - 1 - q_idx_1d))
            if CAUSAL
            else tl.full([BH], 0, dtype=tl.int32) + length
        )
    qs = (
        tl.load(qs_ptrs)
        if HEADS_ALIGNED
        else tl.load(qs_ptrs, mask=head_mask_1d, other=0.0)
    )
    qs_log2 = qs * (softmax_scale * LOG2_E)

    flat_h = head_base + tl.arange(0, BH)[:, None]
    d512 = tl.arange(0, 512)[None, :]
    d256_l = tl.arange(0, 256)[None, :]
    d256_r = tl.arange(256, 512)[None, :]
    d64 = tl.arange(0, 64)[None, :]
    head_valid = flat_h < total_heads
    safe_flat = flat_h if HEADS_ALIGNED else tl.where(head_valid, flat_h, 0)
    if SINGLE_QUERY or (HEADS_ALIGNED and CONTIG_Q2_H16):
        q_row = Q + batch * Q_STRIDE0 + safe_flat * Q_STRIDE2
        qr_row = QR + batch * QR_STRIDE0 + safe_flat * QR_STRIDE2
    else:
        q_idx = safe_flat // heads_per_query
        h_idx = safe_flat % heads_per_query
        q_row = Q + batch * Q_STRIDE0 + q_idx * Q_STRIDE1 + h_idx * Q_STRIDE2
        qr_row = QR + batch * QR_STRIDE0 + q_idx * QR_STRIDE1 + h_idx * QR_STRIDE2
    if HEADS_ALIGNED:
        tle.gpu.copy(q_row + d512, q_buf, [BH, 512], is_async=True)
        tle.gpu.copy(qr_row + d64, q_pe_buf, [BH, 64], is_async=True)
    else:
        tle.gpu.copy(
            q_row + d512, q_buf, [BH, 512], mask=head_valid, other=0, is_async=True
        )
        tle.gpu.copy(
            qr_row + d64, q_pe_buf, [BH, 64], mask=head_valid, other=0, is_async=True
        )
    tle.gpu.async_commit_group()

    rows = tl.arange(0, BK)[:, None]
    tokens = tl.arange(0, BK)
    if BK == 128:
        is_p0_2d = rows < 64
        tok64_2d = rows & 63
        is_p0_1d = tokens < 64
        tok64_1d = tokens & 63
    else:
        is_p0_2d = rows
        tok64_2d = rows
        is_p0_1d = tokens
        tok64_1d = tokens

    # Clamp to 0 so empty splits and zero-length requests skip the loop safely.
    n_tiles = tl.maximum(
        (end_page - start_page + PAGES_PER_TILE - 1) // PAGES_PER_TILE, 0
    )
    end_tok = tl.minimum(length, end_page * 64)
    maximum = tl.full([BH], -float("inf"), dtype=tl.float32)
    denominator = tl.zeros([BH], dtype=tl.float32)
    err_acc = tl.zeros([BH], dtype=tl.float32)
    acc_l = tl.zeros([BH, 256], dtype=tl.float32)
    acc_r = tl.zeros([BH, 256], dtype=tl.float32)

    p0, p1 = load_tile_pages(
        Table, tbl_batch, start_page, end_page, TABLE_STRIDE, BK, True
    )
    if n_tiles > 0:
        tle_prefetch_kv(
            KV,
            kv_buf,
            p0,
            p1,
            (start_page * 64 + rows) < end_tok,
            rows,
            d512,
            is_p0_2d,
            tok64_2d,
            KV_STRIDE0,
            KV_STRIDE1,
            BK,
        )

    if SINGLE_QUERY or CONTIG_Q2_H16:
        # Peel at most one partially valid trailing tile so the hot loop runs
        # without KR/KS masks or softmax tail branches while staying NaN-safe.
        eff_end_tok = (
            end_tok
            if (SINGLE_QUERY or (not CAUSAL))
            else tl.minimum(length - 1, end_page * 64)
        )
        n_full = tl.maximum((eff_end_tok - start_page * 64) // BK, 0)

        for t in range(n_full):
            page_idx = start_page + t * PAGES_PER_TILE
            nxt_page = page_idx + PAGES_PER_TILE
            rem_nxt = end_tok - nxt_page * 64

            tle.gpu.async_wait_group(0)
            ks_cur = tle_load_kr_ks(
                KR,
                KS,
                kr_buf,
                p0,
                p1,
                BK,
                rows,
                tokens,
                d64,
                is_p0_2d,
                tok64_2d,
                is_p0_1d,
                tok64_1d,
                KR_STRIDE0,
                KR_STRIDE1,
                KS_STRIDE0,
                KS_STRIDE1,
                BK,
                False,
            )
            np0, np1 = load_tile_pages(
                Table, tbl_batch, nxt_page, end_page, TABLE_STRIDE, BK, True
            )
            qk = tle_qk_dot(q_buf, q_pe_buf, kv_buf, kr_buf)
            if SOFTMAX_AXIS == 0:
                scores = tl.trans(qk) * qs_log2[None, :] * ks_cur[:, None]
            else:
                scores = qk * qs_log2[:, None] * ks_cur[None, :]
            maximum, denominator, err_acc, acc_l, pq, pq_lo, rs_pv, cs_pv, kvr = (
                tle_softmax_pv_left(
                    scores,
                    ks_cur,
                    maximum,
                    denominator,
                    err_acc,
                    FULL_REST_QUARTER,
                    kv_buf,
                    p_buf,
                    p_lo_buf,
                    rescale_buf,
                    cscale_buf,
                    rows,
                    d256_l,
                    d256_r,
                    acc_l,
                    SOFTMAX_AXIS,
                    False,
                    BK,
                    USE_BARRIER,
                    P15_REPAIR,
                )
            )
            if nxt_page < end_page:
                tle_prefetch_kv(
                    KV,
                    kv_buf,
                    np0,
                    np1,
                    rows < rem_nxt,
                    rows,
                    d512,
                    is_p0_2d,
                    tok64_2d,
                    KV_STRIDE0,
                    KV_STRIDE1,
                    BK,
                )
            acc_r = tle_pv_right(acc_r, pq, pq_lo, kvr, rs_pv, cs_pv, P15_REPAIR)
            p0, p1 = np0, np1

        if n_full < n_tiles:
            tail_page = start_page + n_full * PAGES_PER_TILE
            rem_cur = end_tok - tail_page * 64

            tle.gpu.async_wait_group(0)
            ks_cur = tle_load_kr_ks(
                KR,
                KS,
                kr_buf,
                p0,
                p1,
                rem_cur,
                rows,
                tokens,
                d64,
                is_p0_2d,
                tok64_2d,
                is_p0_1d,
                tok64_1d,
                KR_STRIDE0,
                KR_STRIDE1,
                KS_STRIDE0,
                KS_STRIDE1,
                BK,
                True,
            )
            qk = tle_qk_dot(q_buf, q_pe_buf, kv_buf, kr_buf)
            if SOFTMAX_AXIS == 0 and (SINGLE_QUERY or (not CAUSAL)):
                scores = tl.trans(qk) * qs_log2[None, :] * ks_cur[:, None]
                visible = tokens[:, None] < rem_cur
            elif SOFTMAX_AXIS == 0:
                scores = tl.trans(qk) * qs_log2[None, :] * ks_cur[:, None]
                q_rem = (
                    tl.minimum(length - (flat_h_1d < 16).to(tl.int32), end_page * 64)
                    - tail_page * 64
                )
                visible = tokens[:, None] < q_rem[None, :]
            else:
                scores = qk * qs_log2[:, None] * ks_cur[None, :]
                visible = tokens[None, :] < rem_cur
            scores = tl.where(visible, scores, -float("inf"))
            tail_rest_quarter = 0.25 * tl.minimum(
                tl.maximum(rem_cur - 1, 0), BK - 1
            ).to(tl.float32)
            maximum, denominator, err_acc, acc_l, pq, pq_lo, rs_pv, cs_pv, kvr = (
                tle_softmax_pv_left(
                    scores,
                    ks_cur,
                    maximum,
                    denominator,
                    err_acc,
                    tail_rest_quarter,
                    kv_buf,
                    p_buf,
                    p_lo_buf,
                    rescale_buf,
                    cscale_buf,
                    rows,
                    d256_l,
                    d256_r,
                    acc_l,
                    SOFTMAX_AXIS,
                    True,
                    BK,
                    USE_BARRIER,
                    P15_REPAIR,
                )
            )
            acc_r = tle_pv_right(acc_r, pq, pq_lo, kvr, rs_pv, cs_pv, P15_REPAIR)
    else:
        for t in range(n_tiles):
            page_idx = start_page + t * PAGES_PER_TILE
            nxt_page = page_idx + PAGES_PER_TILE
            rem_cur = end_tok - page_idx * 64

            tle.gpu.async_wait_group(0)
            ks_cur = tle_load_kr_ks(
                KR,
                KS,
                kr_buf,
                p0,
                p1,
                rem_cur,
                rows,
                tokens,
                d64,
                is_p0_2d,
                tok64_2d,
                is_p0_1d,
                tok64_1d,
                KR_STRIDE0,
                KR_STRIDE1,
                KS_STRIDE0,
                KS_STRIDE1,
                BK,
                True,
            )
            np0, np1 = load_tile_pages(
                Table, tbl_batch, nxt_page, end_page, TABLE_STRIDE, BK, True
            )
            qk = tle_qk_dot(q_buf, q_pe_buf, kv_buf, kr_buf)
            if SOFTMAX_AXIS == 0:
                scores = tl.trans(qk) * qs_log2[None, :] * ks_cur[:, None]
                if nxt_page >= end_page - 1:
                    page_offsets = page_idx + tokens // 64
                    visible = (
                        page_idx * 64 + tokens[:, None] < query_limit[None, :]
                    ) & (page_offsets[:, None] < end_page)
                    scores = tl.where(visible, scores, -float("inf"))
            else:
                scores = qk * qs_log2[:, None] * ks_cur[None, :]
                if nxt_page >= end_page - 1:
                    visible = (page_idx * 64 + tokens[None, :]) < query_limit[:, None]
                    scores = tl.where(visible, scores, -float("inf"))
            tile_rest_quarter = 0.25 * tl.minimum(
                tl.maximum(rem_cur - 1, 0), BK - 1
            ).to(tl.float32)
            maximum, denominator, err_acc, acc_l, pq, pq_lo, rs_pv, cs_pv, kvr = (
                tle_softmax_pv_left(
                    scores,
                    ks_cur,
                    maximum,
                    denominator,
                    err_acc,
                    tile_rest_quarter,
                    kv_buf,
                    p_buf,
                    p_lo_buf,
                    rescale_buf,
                    cscale_buf,
                    rows,
                    d256_l,
                    d256_r,
                    acc_l,
                    SOFTMAX_AXIS,
                    True,
                    BK,
                    USE_BARRIER,
                    P15_REPAIR,
                )
            )
            if nxt_page < end_page:
                tle_prefetch_kv(
                    KV,
                    kv_buf,
                    np0,
                    np1,
                    rows < (rem_cur - BK),
                    rows,
                    d512,
                    is_p0_2d,
                    tok64_2d,
                    KV_STRIDE0,
                    KV_STRIDE1,
                    BK,
                )
            acc_r = tle_pv_right(acc_r, pq, pq_lo, kvr, rs_pv, cs_pv, P15_REPAIR)
            p0, p1 = np0, np1

    store_split256_outputs(
        Out,
        Lse,
        ErrBuf,
        acc_l,
        acc_r,
        maximum,
        denominator,
        err_acc,
        batch,
        tbl_batch,
        split_idx,
        total_heads,
        heads_per_query,
        flat_h_1d,
        h_idx_1d,
        q_idx_1d,
        head_mask_1d,
        lse_stride0,
        lse_stride1,
        lse_stride2,
        NUM_SPLITS,
        SINGLE_QUERY,
        HEADS_ALIGNED,
        FLAT_Q2,
        CONTIG_Q2_H16,
        OUT_DTYPE,
        P15_REPAIR,
    )


@triton.jit
def dense_int8_mla_triton_kernel(
    Q,
    QR,
    KV,
    KR,
    KS,
    QS,
    Table,
    Lengths,
    BatchOrder,
    Out,
    Lse,
    Q_STRIDE0: tl.constexpr,
    Q_STRIDE1: tl.constexpr,
    Q_STRIDE2: tl.constexpr,
    QR_STRIDE0: tl.constexpr,
    QR_STRIDE1: tl.constexpr,
    QR_STRIDE2: tl.constexpr,
    KV_STRIDE0: tl.constexpr,
    KV_STRIDE1: tl.constexpr,
    KR_STRIDE0: tl.constexpr,
    KR_STRIDE1: tl.constexpr,
    QS_STRIDE0: tl.constexpr,
    QS_STRIDE1: tl.constexpr,
    QS_STRIDE2: tl.constexpr,
    KS_STRIDE0: tl.constexpr,
    KS_STRIDE1: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    lse_stride0,
    lse_stride1,
    lse_stride2,
    total_heads,
    heads_per_query,
    softmax_scale,
    BH: tl.constexpr,
    BK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    USE_BATCH_ORDER: tl.constexpr,
    CAUSAL: tl.constexpr,
    SINGLE_QUERY: tl.constexpr,
    HEADS_ALIGNED: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Pure-Triton stock-FlagTree fallback kernel without TLE subslice/async copy."""
    PAGES_PER_TILE: tl.constexpr = BK // 64
    SOFTMAX_AXIS: tl.constexpr = 0 if BK == 128 else 1

    head_block = tl.program_id(0)
    split_idx = tl.program_id(1)
    raw_batch = tl.program_id(2)
    batch = (
        tl.load(BatchOrder + raw_batch).to(tl.int32) if USE_BATCH_ORDER else raw_batch
    )
    head_base = head_block * BH

    length = tl.load(Lengths + batch)
    start_page, end_page = split_page_range(
        length, split_idx, PAGES_PER_TILE, NUM_SPLITS
    )
    n_tiles = tl.maximum(
        (end_page - start_page + PAGES_PER_TILE - 1) // PAGES_PER_TILE, 0
    )
    end_tok = tl.minimum(length, end_page * 64)

    flat_h_1d = head_base + tl.arange(0, BH)
    head_mask_1d = flat_h_1d < total_heads
    safe_flat_1d = flat_h_1d if HEADS_ALIGNED else tl.where(head_mask_1d, flat_h_1d, 0)
    if SINGLE_QUERY:
        q_idx_1d = 0
        h_idx_1d = safe_flat_1d
        qs_ptrs = QS + batch * QS_STRIDE0 + h_idx_1d * QS_STRIDE2
    else:
        q_idx_1d = safe_flat_1d // heads_per_query
        h_idx_1d = safe_flat_1d % heads_per_query
        qs_ptrs = (
            QS + batch * QS_STRIDE0 + q_idx_1d * QS_STRIDE1 + h_idx_1d * QS_STRIDE2
        )
        q_len = total_heads // heads_per_query
        query_limit = (
            (length - (q_len - 1 - q_idx_1d))
            if CAUSAL
            else tl.full([BH], 0, dtype=tl.int32) + length
        )
    qs = (
        tl.load(qs_ptrs)
        if HEADS_ALIGNED
        else tl.load(qs_ptrs, mask=head_mask_1d, other=0.0)
    )
    qs_log2 = qs * (softmax_scale * LOG2_E)

    flat_h = head_base + tl.arange(0, BH)[:, None]
    d512 = tl.arange(0, 512)[None, :]
    d64 = tl.arange(0, 64)[None, :]
    head_valid = flat_h < total_heads
    safe_flat = flat_h if HEADS_ALIGNED else tl.where(head_valid, flat_h, 0)
    if SINGLE_QUERY:
        q_row = Q + batch * Q_STRIDE0 + safe_flat * Q_STRIDE2
        qr_row = QR + batch * QR_STRIDE0 + safe_flat * QR_STRIDE2
    else:
        q_idx = safe_flat // heads_per_query
        h_idx = safe_flat % heads_per_query
        q_row = Q + batch * Q_STRIDE0 + q_idx * Q_STRIDE1 + h_idx * Q_STRIDE2
        qr_row = QR + batch * QR_STRIDE0 + q_idx * QR_STRIDE1 + h_idx * QR_STRIDE2
    if HEADS_ALIGNED:
        q_val = tl.load(q_row + d512)
        qr_val = tl.load(qr_row + d64)
    else:
        q_val = tl.load(q_row + d512, mask=head_valid, other=0)
        qr_val = tl.load(qr_row + d64, mask=head_valid, other=0)

    tokens = tl.arange(0, BK)
    maximum = tl.full([BH], -float("inf"), dtype=tl.float32)
    denominator = tl.zeros([BH], dtype=tl.float32)
    acc = tl.zeros([BH, 512], dtype=tl.float32)

    if SINGLE_QUERY:
        n_full = tl.maximum((end_tok - start_page * 64) // BK, 0)
        for t in range(n_full):
            page_idx = start_page + t * PAGES_PER_TILE
            kv, kr, ks_cur = load_kv_tile_triton(
                KV,
                KR,
                KS,
                Table,
                batch,
                page_idx,
                end_page,
                BK,
                KV_STRIDE0,
                KV_STRIDE1,
                KR_STRIDE0,
                KR_STRIDE1,
                KS_STRIDE0,
                KS_STRIDE1,
                TABLE_STRIDE,
                BK,
                False,
            )
            scores = triton_qk_scores(
                q_val, qr_val, qs_log2, kv, kr, ks_cur, SOFTMAX_AXIS
            )
            maximum, denominator, acc = triton_softmax_pv_p15(
                scores, ks_cur, kv, maximum, denominator, acc, SOFTMAX_AXIS, False
            )

        if n_full < n_tiles:
            tail_page = start_page + n_full * PAGES_PER_TILE
            rem_cur = end_tok - tail_page * 64
            kv, kr, ks_cur = load_kv_tile_triton(
                KV,
                KR,
                KS,
                Table,
                batch,
                tail_page,
                end_page,
                rem_cur,
                KV_STRIDE0,
                KV_STRIDE1,
                KR_STRIDE0,
                KR_STRIDE1,
                KS_STRIDE0,
                KS_STRIDE1,
                TABLE_STRIDE,
                BK,
                True,
            )
            raw = triton_qk_scores(q_val, qr_val, qs_log2, kv, kr, ks_cur, SOFTMAX_AXIS)
            visible = (
                tokens[:, None] < rem_cur
                if SOFTMAX_AXIS == 0
                else tokens[None, :] < rem_cur
            )
            scores = tl.where(visible, raw, -float("inf"))
            maximum, denominator, acc = triton_softmax_pv_p15(
                scores, ks_cur, kv, maximum, denominator, acc, SOFTMAX_AXIS, True
            )
    else:
        for t in range(n_tiles):
            page_idx = start_page + t * PAGES_PER_TILE
            rem_cur = end_tok - page_idx * 64
            kv, kr, ks_cur = load_kv_tile_triton(
                KV,
                KR,
                KS,
                Table,
                batch,
                page_idx,
                end_page,
                rem_cur,
                KV_STRIDE0,
                KV_STRIDE1,
                KR_STRIDE0,
                KR_STRIDE1,
                KS_STRIDE0,
                KS_STRIDE1,
                TABLE_STRIDE,
                BK,
                True,
            )
            raw = triton_qk_scores(q_val, qr_val, qs_log2, kv, kr, ks_cur, SOFTMAX_AXIS)
            if SOFTMAX_AXIS == 0:
                visible = (page_idx * 64 + tokens[:, None] < query_limit[None, :]) & (
                    tokens[:, None] < rem_cur
                )
            else:
                visible = (page_idx * 64 + tokens[None, :] < query_limit[:, None]) & (
                    tokens[None, :] < rem_cur
                )
            scores = tl.where(visible, raw, -float("inf"))
            maximum, denominator, acc = triton_softmax_pv_p15(
                scores, ks_cur, kv, maximum, denominator, acc, SOFTMAX_AXIS, True
            )

    valid_row = (
        (denominator > 0.0) if HEADS_ALIGNED else ((denominator > 0.0) & head_mask_1d)
    )
    safe_d = tl.where(valid_row, denominator, 1.0)
    inv_d = 1.0 / safe_d
    if NUM_SPLITS > 1:
        lse = tl.where(valid_row, maximum * LN_2 + tl.log(safe_d), -float("inf"))
        out_base = (
            Out
            + ((batch * NUM_SPLITS + split_idx) * total_heads + flat_h_1d[:, None])
            * 512
        )
        lse_ptrs = Lse + (batch * NUM_SPLITS + split_idx) * total_heads + flat_h_1d
        out_val = (acc * inv_d[:, None]).to(tl.float32)
    else:
        lse = tl.where(valid_row, maximum * LN_2 + tl.log(safe_d), float("inf"))
        out_base = Out + (batch * total_heads + flat_h_1d[:, None]) * 512
        if SINGLE_QUERY:
            lse_ptrs = Lse + batch * lse_stride0 + h_idx_1d * lse_stride1
        else:
            lse_ptrs = (
                Lse
                + batch * lse_stride0
                + h_idx_1d * lse_stride1
                + q_idx_1d * lse_stride2
            )
        out_val = (acc * inv_d[:, None]).to(OUT_DTYPE)
    if HEADS_ALIGNED:
        tl.store(out_base + d512, out_val)
        tl.store(lse_ptrs, lse)
    else:
        tl.store(out_base + d512, out_val, mask=head_mask_1d[:, None])
        tl.store(lse_ptrs, lse, mask=head_mask_1d)


@triton.jit
def merge_splits_kernel(
    PartOut,
    PartLse,
    PartErr,
    Out,
    Lse,
    ErrBuf,
    lse_stride0,
    lse_stride1,
    lse_stride2,
    total_heads,
    heads_per_query,
    NUM_SPLITS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    TRACK_ERR: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // total_heads
    flat_h = pid % total_heads
    q_idx = flat_h // heads_per_query
    h_idx = flat_h % heads_per_query
    d = tl.arange(0, 512)
    m = -float("inf")
    for s in tl.static_range(NUM_SPLITS):
        ls = tl.load(PartLse + (batch * NUM_SPLITS + s) * total_heads + flat_h)
        m = tl.maximum(m, ls)
    safe_m = tl.where(m == -float("inf"), 0.0, m)
    acc = tl.zeros([512], dtype=tl.float32)
    denom = 0.0
    err_sum = 0.0
    for s in tl.static_range(NUM_SPLITS):
        pos = (batch * NUM_SPLITS + s) * total_heads + flat_h
        ls = tl.load(PartLse + pos)
        w = tl.where(ls == -float("inf"), 0.0, tl.exp(ls - safe_m))
        po = tl.load(PartOut + pos * 512 + d)
        acc += po * w
        denom += w
        if TRACK_ERR:
            pe = tl.load(PartErr + pos)
            err_sum += tl.where(ls == -float("inf"), 0.0, pe * w)
    inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    lse = tl.where(denom > 0.0, safe_m + tl.log(denom), float("inf"))
    tl.store(
        Out + (batch * total_heads + flat_h) * 512 + d, (acc * inv_d).to(OUT_DTYPE)
    )
    tl.store(Lse + batch * lse_stride0 + h_idx * lse_stride1 + q_idx * lse_stride2, lse)
    if TRACK_ERR:
        tl.store(ErrBuf + batch * total_heads + flat_h, err_sum * inv_d)


def select_launch_config(
    batch: int,
    total_heads: int,
    table_pages: int,
    num_splits_override: Optional[int],
    is_varlen: bool,
    mean_pages: int,
    queries: int,
    *,
    use_tle: bool = True,
) -> tuple[int, int]:
    """Select (head_tile, num_splits) for 64-SM PPU-ZW810E occupancy."""
    if not use_tle:
        if total_heads <= 16:
            bh = 16
        elif (
            total_heads >= 64
            and total_heads % 64 == 0
            and batch >= 64
            and num_splits_override in (None, 1)
        ):
            return 64, 1
        else:
            bh = 32
    else:
        bh = 16 if total_heads <= 16 else 32
    if num_splits_override is not None:
        return bh, num_splits_override

    head_blocks = triton.cdiv(total_heads, bh)
    base_ctas = head_blocks * batch

    if bh == 16:
        # 4-warp BK=64 fits 4 CTAs/SM (256 CTAs/wave), so S=4/8 fills 2-4 waves.
        pages = mean_pages if is_varlen else table_pages
        small_cta = 32 if is_varlen else 64
        if (base_ctas <= small_cta and table_pages >= 32) or (
            base_ctas <= 128 and pages >= 192
        ):
            num_splits = 8
        elif base_ctas <= 128 and pages >= 16:
            num_splits = 4
        else:
            num_splits = 1
    elif is_varlen:
        if base_ctas <= 32 and table_pages >= 32:
            num_splits = 4
        elif (base_ctas <= 64 and table_pages >= 16) or (
            base_ctas <= 128 and queries == 2 and total_heads == 32 and mean_pages >= 96
        ):
            num_splits = 2
        else:
            num_splits = 1
    else:
        if base_ctas <= 32 and table_pages >= 32:
            num_splits = 8
        elif base_ctas <= 128 and table_pages >= 96:
            num_splits = 4
        elif base_ctas <= 128 and table_pages >= 16:
            num_splits = 2
        else:
            num_splits = 1

    min_pages_per_split = 2 if bh == 16 else 4
    while num_splits > 1 and table_pages < num_splits * min_pages_per_split:
        num_splits //= 2
    return bh, num_splits


def validate_dense_outputs(
    out: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
    query: torch.Tensor,
    output_dtype: torch.dtype,
    head_dim_v: int,
) -> None:
    batch, queries, heads, _ = query.shape
    for tensor, shape, dtype, label in (
        (out, (batch, queries, heads, head_dim_v), output_dtype, "out"),
        (lse, (batch, heads, queries), torch.float32, "lse"),
    ):
        if tensor is None:
            continue
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError(f"{label} must have shape {shape} and dtype {dtype}")
        if tensor.device != query.device or not tensor.is_contiguous():
            raise ValueError(f"{label} must be contiguous on the query device")


def parse_host_lengths(
    lengths: Optional[Sequence[int]],
    label: str,
    batch: int,
    max_capacity: int,
) -> Optional[list[int]]:
    if lengths is None:
        return None
    if isinstance(lengths, (str, bytes)) or not isinstance(lengths, Sequence):
        raise TypeError(f"{label} must be a sequence of integers")
    values: list[int] = []
    for length in lengths:
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError(f"{label} entries must be integers")
        if length < 0 or length > max_capacity:
            raise ValueError(
                f"{label} entries must be in [0, {max_capacity}], got {length}"
            )
        values.append(length)
    if len(values) != batch:
        raise ValueError(f"{label} must hold one length per batch entry")
    return values


class FlashMLAInt8PreparedHandle:
    """Zero-reallocation replay handle for PPU dense INT8 MLA decode."""

    def __init__(
        self,
        tensors: tuple[torch.Tensor, ...],
        splits: int,
        bh: int,
        softmax_scale: float,
        causal: bool,
        sort_requests: bool,
        *,
        use_tle: bool = True,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ):
        q, qr, kv, kr, qs, ks, table, lengths = tensors
        self.tensors: Optional[tuple[torch.Tensor, ...]] = tensors
        self.splits = splits
        self.bh = bh
        self.softmax_scale = softmax_scale
        self.causal = causal
        self.use_tle = use_tle
        self.batch, self.queries, self.heads, _ = q.shape
        self.total_heads = self.queries * self.heads
        self.output_dtype = qr.dtype
        self.out_dtype_tl = tl.float16 if qr.dtype == torch.float16 else tl.bfloat16
        self.use_order = bool(sort_requests and 16 <= self.batch <= MAX_GPU_SORT_BATCH)

        dev = q.device
        f32 = torch.float32
        self.out = (
            torch.empty(
                (self.batch, self.queries, self.heads, HEAD_DIM_NOPE),
                dtype=qr.dtype,
                device=dev,
            )
            if out is None
            else out
        )
        self.lse = (
            torch.empty((self.batch, self.heads, self.queries), dtype=f32, device=dev)
            if lse is None
            else lse
        )
        # When Q==2 and H is a multiple of BH=32 with contiguous layout, flatten
        # (B, 2) -> 2*B slots so Q=2 uses the single-query peeled hot loop.
        self.flat_q2 = bool(
            self.use_tle
            and self.queries == 2
            and self.bh == 32
            and self.heads >= 32
            and (self.heads % 32) == 0
            and 0 < self.batch <= 1024
            and self.out.stride(2) == HEAD_DIM_NOPE
            and all(
                t.stride(0) == 2 * t.stride(1)
                and t.stride(1) == self.heads * t.stride(2)
                for t in (q, qr, qs, self.out)
            )
        )
        self.contig_q2_h16 = bool(
            self.use_tle
            and not self.flat_q2
            and self.queries == 2
            and self.heads == 16
            and self.bh == 32
            and all(t.stride(1) == 16 * t.stride(2) for t in (q, qr, qs))
        )
        has_work = self.batch > 0 and self.total_heads > 0
        self.batch_order = None
        self.flat_order = None
        self.eff_lengths = None
        if self.flat_q2:
            self.flat_order = torch.empty(
                (self.batch * 2,), dtype=torch.int32, device=dev
            )
            self.eff_lengths = torch.empty(
                (self.batch * 2,), dtype=torch.int32, device=dev
            )
        elif has_work and self.use_order:
            self.batch_order = torch.empty((self.batch,), dtype=torch.int32, device=dev)

        need_splits = has_work and self.splits > 1
        split_shape = (self.batch, self.splits, self.total_heads)
        self.part_out = (
            torch.empty((*split_shape, HEAD_DIM_NOPE), dtype=f32, device=dev)
            if need_splits
            else None
        )
        self.part_lse = (
            torch.empty(split_shape, dtype=f32, device=dev) if need_splits else None
        )
        self.err_buf = (
            torch.empty((self.batch, self.total_heads), dtype=f32, device=dev)
            if self.use_tle and has_work
            else None
        )
        self.part_err = (
            torch.empty(split_shape, dtype=f32, device=dev)
            if self.use_tle and need_splits
            else None
        )

    def unbind(self) -> None:
        """Release captured caller input references."""
        self.tensors = None

    def __call__(
        self,
        *,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.tensors is None:
            raise RuntimeError("prepared handle is unbound")
        q, qr, kv, kr, qs, ks, block_table, cache_seqlens = self.tensors
        if out is not None or lse is not None:
            validate_dense_outputs(out, lse, q, self.output_dtype, HEAD_DIM_NOPE)
        output = self.out if out is None else out
        logsumexp = self.lse if lse is None else lse
        if self.batch == 0 or self.total_heads == 0:
            return output, logsumexp
        lse_s0, lse_s1, lse_s2 = logsumexp.stride()
        with torch.cuda.device(q.device):
            if self.flat_q2:
                n_pow2 = triton.next_power_of_2(max(self.batch, 16))
                prep_flat_q2_kernel[(1,)](
                    cache_seqlens,
                    self.flat_order,
                    self.eff_lengths,
                    self.batch,
                    self.causal,
                    self.use_order,
                    n_pow2,
                    num_warps=4,
                )
                batch_order, lengths_arg = self.flat_order, self.eff_lengths
                use_batch_order, single_query, heads_aligned = True, True, True
                grid = (self.heads // self.bh, self.splits, self.batch * 2)
                q_s0, qr_s0, qs_s0 = q.stride(1), qr.stride(1), qs.stride(1)
            else:
                use_batch_order = self.use_order and self.batch_order is not None
                if use_batch_order:
                    n_pow2 = triton.next_power_of_2(self.batch)
                    sort_requests_kernel[(1,)](
                        cache_seqlens, self.batch_order, self.batch, n_pow2, num_warps=4
                    )
                    batch_order = self.batch_order
                else:
                    batch_order = cache_seqlens
                lengths_arg = cache_seqlens
                grid = (triton.cdiv(self.total_heads, self.bh), self.splits, self.batch)
                q_s0, qr_s0, qs_s0 = q.stride(0), qr.stride(0), qs.stride(0)
                single_query = self.queries == 1
                heads_aligned = (self.total_heads % self.bh) == 0

            if self.splits > 1:
                tgt_out, tgt_lse = self.part_out, self.part_lse
            else:
                tgt_out, tgt_lse = output, logsumexp
            prefix_args = (q, qr, kv, kr, ks, qs, block_table, lengths_arg, batch_order)
            meta_args = (
                q_s0,
                *q.stride()[1:3],
                qr_s0,
                *qr.stride()[1:3],
                *kv.stride()[:2],
                *kr.stride()[:2],
                qs_s0,
                *qs.stride()[1:3],
                *ks.stride()[:2],
                block_table.stride(0),
                lse_s0,
                lse_s1,
                lse_s2,
                self.total_heads,
                self.heads,
                self.softmax_scale,
            )

            if not self.use_tle:
                if self.bh == 16:
                    bk, num_warps, num_stages = 64, 4, 1
                elif self.bh == 64:
                    bk, num_warps, num_stages = 128, 16, 2
                elif self.splits > 1:
                    bk, num_warps, num_stages = 64, 8, 2
                else:
                    bk, num_warps, num_stages = 128, 8, 2
                dense_int8_mla_triton_kernel[grid](
                    *prefix_args,
                    tgt_out,
                    tgt_lse,
                    *meta_args,
                    self.bh,
                    bk,
                    self.splits,
                    use_batch_order,
                    self.causal,
                    single_query,
                    heads_aligned,
                    self.out_dtype_tl,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            else:
                bk = 64 if self.bh == 16 else 128
                num_warps = 4 if self.bh == 16 else 8
                tle_tail = (
                    use_batch_order,
                    self.causal,
                    single_query,
                    heads_aligned,
                    self.flat_q2 if self.bh == 32 else False,
                    self.contig_q2_h16 if self.bh == 32 else False,
                    self.out_dtype_tl,
                )
                tgt_err = self.part_err if self.splits > 1 else self.err_buf
                dense_int8_mla_tle_kernel[grid](
                    *prefix_args,
                    tgt_out,
                    tgt_lse,
                    tgt_err,
                    *meta_args,
                    self.bh,
                    bk,
                    self.splits,
                    *tle_tail,
                    False,
                    num_warps=num_warps,
                    num_stages=1,
                )
            if self.splits > 1:
                merge_splits_kernel[(self.batch * self.total_heads,)](
                    self.part_out,
                    self.part_lse,
                    self.part_err if self.use_tle else self.part_lse,
                    output,
                    logsumexp,
                    self.err_buf if self.use_tle else logsumexp,
                    lse_s0,
                    lse_s1,
                    lse_s2,
                    self.total_heads,
                    self.heads,
                    self.splits,
                    self.out_dtype_tl,
                    self.use_tle,
                    num_warps=4,
                )
            if self.use_tle:
                # Unified 15-bit repair pass: CTAs with all error bounds within threshold
                # exit in one L2 read; flagged CTAs recompute exact dual-limb P15 PV.
                dense_int8_mla_tle_kernel[(grid[0], 1, grid[2])](
                    *prefix_args,
                    output,
                    logsumexp,
                    self.err_buf,
                    *meta_args,
                    self.bh,
                    bk,
                    1,
                    *tle_tail,
                    True,
                    num_warps=num_warps,
                    num_stages=1,
                )
        return output, logsumexp


def prepare_flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = HEAD_DIM_NOPE,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    num_splits: Optional[int | torch.Tensor] = None,
    sort_requests: Optional[bool] = None,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    initial_cache_seqlens: Optional[Sequence[int]] = None,
    max_cache_seqlens: Optional[Sequence[int]] = None,
    run_initial: bool = True,
) -> tuple[FlashMLAInt8PreparedHandle, tuple[torch.Tensor, torch.Tensor]]:
    """Validate inputs, prepare a zero-reallocation replay handle, and execute once.

    RoPE inputs are divided by the content scale. Active page IDs and lengths
    must be valid; active scales must be finite and positive. Unused cache
    slots may contain NaNs. Queries correspond to the final one or two cache
    tokens, and causal masks preserve their order.
    """
    if k_cache_lora.ndim == 4 and k_cache_lora.shape[2] == 1:
        k_cache_lora = k_cache_lora.squeeze(2)
        k_cache_rope = k_cache_rope.squeeze(2)
        k_scale = k_scale.squeeze(2)
    if (
        q_nope.ndim != 4
        or q_nope.shape[1] not in (1, 2)
        or q_nope.shape[-1] != HEAD_DIM_NOPE
    ):
        raise NotImplementedError("requires Q [batch, 1 or 2, heads, 512]")
    batch, queries, heads, _ = q_nope.shape
    pages = k_cache_lora.shape[0]
    if (
        k_cache_lora.ndim != 3
        or k_cache_lora.shape[1:] != (PAGE_BLOCK_SIZE, HEAD_DIM_NOPE)
        or head_dim_v != HEAD_DIM_NOPE
    ):
        raise NotImplementedError("requires KV [pages, 64, 512] and head_dim_v=512")
    for tensor, shape in (
        (q_rope, (batch, queries, heads, HEAD_DIM_ROPE)),
        (k_cache_rope, (pages, PAGE_BLOCK_SIZE, HEAD_DIM_ROPE)),
        (q_scale, (batch, queries, heads, 1)),
        (k_scale, (pages, PAGE_BLOCK_SIZE, 1)),
        (cache_seqlens, (batch,)),
    ):
        if tensor.shape != shape:
            raise ValueError(f"expected shape {shape}, got {tuple(tensor.shape)}")
    if (
        block_table.ndim != 2
        or block_table.shape[0] != batch
        or block_table.shape[1] == 0
    ):
        raise ValueError("block_table must have shape [batch, positive page capacity]")
    for bad, msg in (
        (
            q_nope.dtype != torch.int8 or k_cache_lora.dtype != torch.int8,
            "Q and KV content must be INT8",
        ),
        (
            q_rope.dtype not in (torch.float16, torch.bfloat16)
            or k_cache_rope.dtype != q_rope.dtype,
            "RoPE tensors must have the same FP16 or BF16 dtype",
        ),
        (
            q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32,
            "scales must be FP32",
        ),
        (
            block_table.dtype != torch.int32 or cache_seqlens.dtype != torch.int32,
            "block_table and cache_seqlens must be INT32",
        ),
        (not isinstance(causal, bool), "causal must be a bool"),
    ):
        if bad:
            raise TypeError(msg)
    tensors = (
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
    )
    for tensor in tensors:
        if tensor.device != q_nope.device or (
            tensor.numel() != 0 and tensor.stride(-1) != 1
        ):
            raise ValueError(
                "all tensors must share a device and contiguous last dimension"
            )
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float))
    ):
        raise TypeError("softmax_scale must be a finite positive number")
    scale = HEAD_DIM_TOTAL**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    if isinstance(num_splits, torch.Tensor):
        # Avoid per-step D2H sync; derive splits from shape on PPU.
        num_splits_int: Optional[int] = None
    elif num_splits is not None:
        if isinstance(num_splits, bool) or not isinstance(num_splits, int):
            raise TypeError("PPU MLA num_splits must be an integer, Tensor, or None")
        if num_splits not in (1, 2, 4, 8, 16):
            raise ValueError("num_splits must be one of 1, 2, 4, 8, 16")
        num_splits_int = num_splits
    else:
        num_splits_int = None

    validate_dense_outputs(out, lse, q_nope, q_rope.dtype, head_dim_v)
    max_capacity = block_table.shape[1] * PAGE_BLOCK_SIZE
    host_initial = parse_host_lengths(
        initial_cache_seqlens, "initial_cache_seqlens", batch, max_capacity
    )
    parse_host_lengths(max_cache_seqlens, "max_cache_seqlens", batch, max_capacity)

    use_tle = is_ppu_tle_supported(PPU_W8A8_DENSE_TLE_PRIMITIVES)
    # Read lengths once for host-side planning outside CUDA Graph capture.
    if host_initial is not None:
        lengths = host_initial if batch > 1 else []
    elif batch > 1 and not torch.cuda.is_current_stream_capturing():
        lengths = cache_seqlens.tolist()
    else:
        lengths = []
    is_varlen = any(length != lengths[0] for length in lengths)
    mean_pages = (
        round(sum(lengths) / (batch * PAGE_BLOCK_SIZE))
        if num_splits_int is None and is_varlen
        else block_table.shape[1]
    )
    bh, splits = select_launch_config(
        batch,
        queries * heads,
        block_table.shape[1],
        num_splits_int,
        is_varlen,
        mean_pages,
        queries,
        use_tle=use_tle,
    )
    should_sort = is_varlen if sort_requests is None else bool(sort_requests)
    handle = FlashMLAInt8PreparedHandle(
        tensors,
        splits,
        bh,
        scale,
        causal,
        should_sort,
        use_tle=use_tle,
        out=out,
        lse=lse,
    )
    return (handle, (handle.out, handle.lse)) if not run_initial else (handle, handle())


def flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = HEAD_DIM_NOPE,
    tile_scheduler_metadata: Optional[object] = None,
    num_splits: Optional[int | torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tile_scheduler_metadata is not None:
        logger.debug("flash_mla INT8: ignoring external scheduler metadata on PPU")
    return prepare_flash_mla_with_kvcache_w8a8(
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
        head_dim_v,
        softmax_scale=softmax_scale,
        causal=causal,
        num_splits=num_splits,
        out=out,
        lse=lse,
    )[1]
