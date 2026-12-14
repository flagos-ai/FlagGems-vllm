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

"""Continuous-KV prefill and grouped mixed attention."""
import copy

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._metax.ops.flash_attention.common import (
    tn_compile_scenario,
)
from flaggems_vllm.utils import libentry


@triton.jit
def _select_single_prefill(
    CU,
    USED,
    DESC,
    DCU,
    DU,
    FCU,
    B: tl.constexpr,
    R: tl.constexpr,
    MIN_Q: tl.constexpr = 4108,
):
    b = tl.arange(0, R)
    start = tl.load(CU + b, b <= B, other=0)
    end = tl.load(CU + b + 1, b < B, other=0)
    q = end - start
    large = (b < B) & (q > MIN_Q)
    count = tl.sum(large.to(tl.int32), 0)
    other = tl.sum(((b < B) & (q != 1) & ~large).to(tl.int32), 0)
    valid = (count == 1) & (other == 0)
    bid = tl.max(tl.where(large, b, -1), 0)
    tl.store(DESC, tl.where(valid, bid, -1))
    used = tl.load(USED + b, b < B, other=0)
    tl.store(DU + b, tl.where((q == 1) & valid, used, 0), b < B)
    tl.store(DCU + b, b, b <= B)
    tl.store(FCU + b, tl.where(valid, 0, start), b <= B)


@triton.jit
def _single_prefill_gather(
    K,
    V,
    KC,
    VC,
    T,
    USED,
    DESC,
    KP: tl.constexpr,
    VP: tl.constexpr,
    KR: tl.constexpr,
    VR: tl.constexpr,
    TS: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE_SIZE: tl.constexpr = 32,
    K_HEAD_STRIDE: tl.constexpr = 0,
    V_HEAD_STRIDE: tl.constexpr = 0,
    BATCHED_HEADS: tl.constexpr = 0,
):
    if BATCHED_HEADS:
        bid = tl.program_id(2)
        KC += bid * BATCHED_HEADS * PAD * 256
        VC += bid * BATCHED_HEADS * PAD * 256
    else:
        bid = tl.load(DESC)
        if bid < 0:
            return
    length = tl.load(USED + bid)
    kv_head = tl.program_id(1)
    K += kv_head * K_HEAD_STRIDE
    V += kv_head * V_HEAD_STRIDE
    KC += kv_head * PAD * 256
    VC += kv_head * PAD * 256
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = x // 256
    d = x % 256
    valid = (n < length) & (n < PAD)
    if BATCHED_HEADS and PAGE_SIZE % (BLOCK // 256) == 0:
        first_row = tl.program_id(0) * (BLOCK // 256)
        p = tl.load(
            T + bid * TS + first_row // PAGE_SIZE,
            (first_row < length) & (first_row < PAD),
            other=0,
        ).to(tl.int64)
    else:
        p = tl.load(T + bid * TS + n // PAGE_SIZE, valid, other=0).to(tl.int64)
    k = tl.load(K + p * KP + n % PAGE_SIZE * KR + d, valid, other=0)
    v = tl.load(V + p * VP + n % PAGE_SIZE * VR + d, valid, other=0)
    tl.store(KC + d // 64 * PAD * 64 + n * 64 + d % 64, k, n < PAD)
    tl.store(VC + d // 128 * PAD * 128 + n * 128 + d % 128, v, n < PAD)


@triton.jit
def _single_prefill_gather_q(
    Q,
    QC,
    CU,
    DESC,
    QR: tl.constexpr,
    QH: tl.constexpr,
    PAD_Q: tl.constexpr,
    BLOCK: tl.constexpr,
    HEADS: tl.constexpr = 8,
    TOTAL_Q: tl.constexpr = 0,
):
    if TOTAL_Q:
        qbos = 0
        qlen = TOTAL_Q
    else:
        bid = tl.load(DESC)
        if bid < 0:
            return
        qbos = tl.load(CU + bid).to(tl.int64)
        qlen = tl.load(CU + bid + 1).to(tl.int64) - qbos
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    fragment = x // (PAD_Q * HEADS * 64)
    row_head = x // 64 % (PAD_Q * HEADS)
    row = row_head // HEADS
    head = row_head % HEADS
    d = fragment * 64 + x % 64
    value = tl.load(
        Q + (qbos + row) * QR + head * QH + d,
        (x < PAD_Q * HEADS * 256) & (row < qlen),
        other=0.0,
    )
    tl.store(QC + x, value, x < PAD_Q * HEADS * 256)


@triton.jit
def _copy_decode_q(
    Q,
    DQ,
    CU,
    QR: tl.constexpr,
    QH: tl.constexpr,
    BLOCK: tl.constexpr,
    HEADS: tl.constexpr = 8,
):
    b = tl.program_id(0)
    start = tl.load(CU + b)
    end = tl.load(CU + b + 1)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(
        Q + start * QR + x // 256 * QH + x % 256,
        (x < (HEADS * 256)) & (end - start == 1),
        other=0,
    )
    tl.store(DQ + b * (HEADS * 256) + x, q, x < (HEADS * 256))


@triton.jit
def _scatter_decode(
    DESC,
    O,
    L,
    DO,
    DL,
    CU,
    OR: tl.constexpr,
    OH: tl.constexpr,
    TOTAL: tl.constexpr,
    B: tl.constexpr,
    DH: tl.constexpr,
    DR: tl.constexpr,
    HEADS: tl.constexpr = 8,
):
    if tl.load(DESC) < 0:
        return
    b = tl.program_id(0)
    start = tl.load(CU + b)
    end = tl.load(CU + b + 1)
    if end - start != 1:
        return
    x = tl.arange(0, (HEADS * 256))
    values = tl.load(DO + b * (HEADS * 256) + x)
    tl.store(O + start * OR + x // 256 * OH + x % 256, values)
    h = tl.arange(0, HEADS)
    decode_lse = tl.load(DL + h * DH + b * DR)
    tl.store(L + h * TOTAL + start, decode_lse)


@triton.jit
def _scaled_online_softmax_t(
    scores_t, row_max, row_sum, scale_softmax_log2, IS_BORDER: tl.constexpr
):
    scores_t *= scale_softmax_log2
    previous_max = row_max
    row_max = tl.maximum(row_max, tl.max(scores_t, 0))
    if IS_BORDER:
        current_max = tl.where(row_max == float("-inf"), 0.0, row_max)
    else:
        current_max = row_max
    accumulator_scale = tl.math.exp2(previous_max - current_max)
    row_sum *= accumulator_scale
    max_scaled = tl.where(row_max == float("-inf"), 0.0, row_max)
    probabilities_t = tl.math.exp2(scores_t - max_scaled[None, :])
    row_sum += tl.sum(probabilities_t, 0)
    return (accumulator_scale, probabilities_t, row_max, row_sum)


@libentry()
@triton.jit(do_not_specialize=["total_q", "host_q_len", "host_k_len"])
def flash_varlen_fwd_d256_tn_single_prefill_kernel(
    DESC,
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    softmax_lse_ptr,
    q_row_stride,
    k_row_stride,
    v_row_stride,
    q_head_stride,
    k_head_stride,
    v_head_stride,
    o_row_stride,
    o_head_stride,
    scale_softmax: tl.constexpr,
    scale_softmax_log2: tl.constexpr,
    cu_seqlens_q_ptr,
    cu_seqlens_k_ptr,
    seqused_k_ptr,
    IS_CU_SEQLENS_K: tl.constexpr,
    IS_SEQUSED_K: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_RATIO: tl.constexpr,
    total_q,
    host_q_len,
    host_k_len,
    page_table_ptr,
    page_table_batch_stride: tl.constexpr,
    k_page_stride,
    v_page_stride,
    worklist_ptr,
    COMPACT_WORKLIST: tl.constexpr,
    GRID_ORDER: tl.constexpr,
    REVERSE_Q_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    QK_BLOCK_K: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr,
    PACK_GROUP: tl.constexpr,
    TN_SCENARIO: tl.constexpr,
    TP2_FIRST_TILE: tl.constexpr = False,
    PAGE_SIZE: tl.constexpr = 32,
    MASK_K_TAIL: tl.constexpr = True,
    FULL_Q: tl.constexpr = False,
    PAD_K: tl.constexpr = 0,
    PAD_Q: tl.constexpr = 0,
    RAW_Q: tl.constexpr = False,
    STAGED_SINGLE: tl.constexpr = False,
):
    tl.static_assert(
        BLOCK_K == 128 and QK_BLOCK_K == 64 and (BLOCK_N == 128),
        ("D256 TN requires QK BK64, PV D128, BN128"),
    )
    if GRID_ORDER == 1:
        head_pid = tl.program_id(0)
        task_pid = tl.program_id(2)
    else:
        task_pid = tl.program_id(0)
        head_pid = tl.program_id(2)
    if REVERSE_Q_TILES:
        if GRID_ORDER == 1:
            task_pid = tl.num_programs(2) - 1 - task_pid
        else:
            task_pid = tl.num_programs(0) - 1 - task_pid
    hid = head_pid
    if STAGED_SINGLE:
        bid = 0
        m_block = task_pid
    elif COMPACT_WORKLIST:
        descriptor_offset = task_pid * 2
        bid = tl.load(worklist_ptr + descriptor_offset).to(tl.int32)
        if bid < 0:
            return
        m_block = tl.load(worklist_ptr + descriptor_offset + 1).to(tl.int32)
    else:
        bid = tl.load(DESC)
        if bid < 0:
            return
        m_block = task_pid
    q_bos = tl.load(cu_seqlens_q_ptr + bid)
    q_len = tl.load(cu_seqlens_q_ptr + bid + 1) - q_bos
    effective_q_len = q_len * PACK_GROUP
    if m_block * BLOCK_M >= effective_q_len:
        return
    k_len = tl.load(seqused_k_ptr + bid)
    packed_row = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    packed_row = tl.max_contiguous(tl.multiple_of(packed_row, BLOCK_M), BLOCK_M)
    row_idx = packed_row // PACK_GROUP
    clamp_q: tl.constexpr = RAW_Q and PAGE_SIZE == 16
    q_row = tl.minimum(row_idx, q_len - 1) if clamp_q else row_idx
    query_head = hid * PACK_GROUP + packed_row % PACK_GROUP
    kv_head = hid // (HEAD_RATIO // PACK_GROUP)
    q_block_end = tl.cdiv((m_block + 1) * BLOCK_M, PACK_GROUP)
    n_block_min = 0
    n_block_max = min(
        tl.cdiv(k_len, BLOCK_N), tl.cdiv(q_block_end + k_len - q_len, BLOCK_N)
    )
    if COMPACT_WORKLIST and (RAW_Q or PAGE_SIZE == 32):
        first_visible = m_block * (BLOCK_M // PACK_GROUP) + k_len - q_len + 1
        n_masking_steps = n_block_max - max(first_visible // BLOCK_N, 0)
    else:
        n_masking_steps = min(n_block_max - n_block_min, 2)
    q_base = q_ptr
    if COMPACT_WORKLIST:
        q_base += q_bos * (q_row_stride if RAW_Q else NUM_HEADS * QK_BLOCK_K)
        kv_batch_offset = bid * (NUM_HEADS // HEAD_RATIO) * PAD_K * 256
        k_ptr += kv_batch_offset
        v_ptr += kv_batch_offset
    o_base = o_ptr + q_bos * o_row_stride
    k_base = k_ptr + kv_head * k_head_stride
    v_base = v_ptr + kv_head * v_head_stride
    page_table_ptr += bid * page_table_batch_stride
    d_idx = tl.arange(0, BLOCK_K)
    output_d_offset = 0
    acc0 = tl.zeros((BLOCK_K, BLOCK_M), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_K, BLOCK_M), dtype=tl.float32)
    row_max = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    row_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    qk_d_idx = tl.arange(0, QK_BLOCK_K)
    n_block = n_block_max - 1
    for mask_step in tl.static_range(0, 2):
        if mask_step < n_masking_steps:
            start_n = n_block * BLOCK_N
            col_idx = tl.max_contiguous(
                tl.multiple_of(start_n + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N
            )
            k_cache_offset = col_idx * 64
            scores_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            q_tile_ptr = (
                q_base
                + q_row[None, :] * (q_row_stride if RAW_Q else NUM_HEADS * QK_BLOCK_K)
                + query_head[None, :] * (q_head_stride if RAW_Q else QK_BLOCK_K)
                + qk_d_idx[:, None]
            )
            k_tile_ptr = k_base + qk_d_idx[None, :] + k_cache_offset[:, None]
            for _d_block in tl.range(0, 256 // QK_BLOCK_K):
                k_tile = tl.load(k_tile_ptr)
                q_tile = (
                    tl.load(q_tile_ptr, row_idx[None, :] < q_len, other=0)
                    if RAW_Q and not clamp_q
                    else tl.load(q_tile_ptr)
                )
                scores_t = tl.dot(k_tile, q_tile, scores_t)
                q_tile_ptr += QK_BLOCK_K if RAW_Q else PAD_Q * NUM_HEADS * QK_BLOCK_K
                k_tile_ptr += PAD_K * QK_BLOCK_K
            causal_end = tl.minimum(k_len - 1, row_idx + k_len - q_len)
            scores_t = tl.where(
                col_idx[:, None] > causal_end[None, :], float("-inf"), scores_t
            )
            v_cache_offset = col_idx * 128
            if not RAW_Q and (PAGE_SIZE == 16 or MASK_K_TAIL):
                v0 = tl.load(
                    v_base + v_cache_offset[:, None] + d_idx[None, :],
                    mask=col_idx[:, None] < k_len,
                    other=0.0,
                )
            else:
                v0 = tl.load(v_base + v_cache_offset[:, None] + d_idx[None, :])
            (acc_scale, probabilities, row_max, row_sum) = _scaled_online_softmax_t(
                scores_t,
                row_max,
                row_sum,
                scale_softmax_log2=scale_softmax_log2,
                IS_BORDER=True,
            )
            probabilities = probabilities.to(v_ptr.type.element_ty)
            if not mask_step == 0:
                acc0 = acc0 * acc_scale[None, :]
            if mask_step == 0:
                acc0 = tl.dot(tl.trans(v0), probabilities)
            else:
                acc0 = tl.dot(tl.trans(v0), probabilities, acc0)
            if not mask_step == 0:
                acc1 = acc1 * acc_scale[None, :]
            if not RAW_Q and (PAGE_SIZE == 16 or MASK_K_TAIL):
                v1 = tl.load(
                    v_base
                    + v_cache_offset[:, None]
                    + (PAD_K * BLOCK_K + d_idx)[None, :],
                    mask=col_idx[:, None] < k_len,
                    other=0.0,
                )
            else:
                v1 = tl.load(
                    v_base
                    + v_cache_offset[:, None]
                    + (PAD_K * BLOCK_K + d_idx)[None, :]
                )
            if mask_step == 0:
                acc1 = tl.dot(tl.trans(v1), probabilities)
            else:
                acc1 = tl.dot(tl.trans(v1), probabilities, acc1)
            pass
            n_block -= 1
    main_start = n_block_max - n_masking_steps - 1
    split_pv: tl.constexpr = HEAD_RATIO == 8 or PAGE_SIZE == 16
    for n_block in tl.range(main_start, n_block_min - 1, step=-1):
        start_n = n_block * BLOCK_N
        col_idx = tl.max_contiguous(
            tl.multiple_of(start_n + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N
        )
        k_cache_offset = col_idx * 64
        scores_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        q_tile_ptr = (
            q_base
            + q_row[None, :] * (q_row_stride if RAW_Q else NUM_HEADS * QK_BLOCK_K)
            + query_head[None, :] * (q_head_stride if RAW_Q else QK_BLOCK_K)
            + qk_d_idx[:, None]
        )
        k_tile_ptr = k_base + qk_d_idx[None, :] + k_cache_offset[:, None]
        for _d_block in tl.range(0, 256 // QK_BLOCK_K):
            k_tile = tl.load(k_tile_ptr)
            q_tile = (
                tl.load(q_tile_ptr, row_idx[None, :] < q_len, other=0)
                if RAW_Q and not clamp_q
                else tl.load(q_tile_ptr)
            )
            scores_t = tl.dot(k_tile, q_tile, scores_t)
            q_tile_ptr += QK_BLOCK_K if RAW_Q else PAD_Q * NUM_HEADS * QK_BLOCK_K
            k_tile_ptr += PAD_K * QK_BLOCK_K
        if not split_pv:
            v_cache_offset = col_idx * 128
            v0 = tl.load(v_base + v_cache_offset[:, None] + d_idx[None, :])
        (acc_scale, probabilities, row_max, row_sum) = _scaled_online_softmax_t(
            scores_t,
            row_max,
            row_sum,
            scale_softmax_log2=scale_softmax_log2,
            IS_BORDER=False,
        )
        probabilities = probabilities.to(v_ptr.type.element_ty)
        if split_pv:
            # Keep TN QK on the full tile. Consume each N64 probability tile
            # in both output halves before loading the next value panel.
            pv_probs = tl.permute(
                tl.reshape(probabilities, (2, 64, BLOCK_M)), (1, 2, 0)
            )
            p0, p1 = tl.split(pv_probs)
            v_offsets = (start_n + tl.arange(0, 64)) * 128
            kv_half_offset: tl.constexpr = 64 * BLOCK_K
            value_half_offset: tl.constexpr = PAD_K * BLOCK_K
            acc0 *= acc_scale[None, :]
            acc1 *= acc_scale[None, :]
            v_first_low = tl.load(v_base + v_offsets[:, None] + (d_idx)[None, :])
            acc0 = tl.dot(tl.trans(v_first_low), p0, acc0)
            v_first_high = tl.load(
                v_base + v_offsets[:, None] + (value_half_offset + d_idx)[None, :]
            )
            acc1 = tl.dot(tl.trans(v_first_high), p0, acc1)
            v_second_low = tl.load(
                v_base + v_offsets[:, None] + (kv_half_offset + d_idx)[None, :]
            )
            acc0 = tl.dot(tl.trans(v_second_low), p1, acc0)
            v_second_high = tl.load(
                v_base
                + v_offsets[:, None]
                + (kv_half_offset + value_half_offset + d_idx)[None, :]
            )
            acc1 = tl.dot(tl.trans(v_second_high), p1, acc1)
        else:
            acc0 = acc0 * acc_scale[None, :]
            acc0 = tl.dot(tl.trans(v0), probabilities, acc0)
            acc1 = acc1 * acc_scale[None, :]
            v1 = tl.load(
                v_base + v_cache_offset[:, None] + (PAD_K * BLOCK_K + d_idx)[None, :]
            )
            acc1 = tl.dot(tl.trans(v1), probabilities, acc1)
    o_mask = True if FULL_Q else row_idx[:, None] < q_len
    o0_ptr = (
        o_base
        + row_idx[:, None] * o_row_stride
        + query_head[:, None] * o_head_stride
        + output_d_offset
        + d_idx[None, :]
    )
    o1_ptr = (
        o_base
        + row_idx[:, None] * o_row_stride
        + query_head[:, None] * o_head_stride
        + BLOCK_K
        + d_idx[None, :]
    )
    lse = tl.where(
        (row_sum == 0) | (row_sum != row_sum),
        float(("-inf")),
        row_max * (scale_softmax / scale_softmax_log2) + tl.log(row_sum),
    )
    inv_sum = tl.where((row_sum == 0) | (row_sum != row_sum), 1.0, 1.0 / row_sum)
    acc0_f32 = tl.trans(acc0) * inv_sum[:, None]
    acc1_f32 = tl.trans(acc1) * inv_sum[:, None]
    tl.store(o0_ptr, acc0_f32.to(o_ptr.type.element_ty), mask=o_mask)
    tl.store(o1_ptr, acc1_f32.to(o_ptr.type.element_ty), mask=o_mask)
    lse_mask = True if FULL_Q else row_idx < q_len
    tl.store(
        softmax_lse_ptr + query_head * total_q + q_bos + row_idx, lse, mask=lse_mask
    )


def _single_prefill_min_query(params):
    if params.h == 16:
        return 1024
    return 4096 if params.h == 4 else 4108


def _can_group_tp14_long_mixed(params):
    return (
        params.h in (4, 16)
        and params.q_ptr.dtype == torch.bfloat16
        and 3 <= params.b <= 64
        and params.seqlen_q >= 8192
        and params.seqlen_k >= 32768
        and max(5, params.b) <= params.total_q - params.seqlen_q <= 132
    )


def can_use_tp2_single_prefill(params, num_splits):
    return (
        num_splits == 0
        and 1 <= params.b <= (128 if params.h == 16 else 64)
        and (
            (
                params.h == 16
                and 1024 < params.seqlen_q <= 16384
                and (params.b != 1 or params.seqlen_q > 2048)
                and 1024 <= params.seqlen_k <= 67584
            )
            or (
                params.h == 8
                and 4108 < params.seqlen_q <= 16384
                and 16384 <= params.seqlen_k <= 67584
            )
            or (
                params.h == 4
                and 4096 < params.seqlen_q <= 16384
                and 4096 <= params.seqlen_k <= 67584
            )
        )
        and (
            params.total_q == params.seqlen_q + params.b - 1
            or (params.b == 2 and 2 <= params.total_q - params.seqlen_q <= 16)
            or _can_group_tp14_long_mixed(params)
            or (
                params.h == 8
                and params.block_size == 32
                and 2 <= params.b <= 64
                and params.seqlen_k >= 32768
                and params.b - 1 < params.total_q - params.seqlen_q <= 4096
                and (params.b > 2 or params.total_q - params.seqlen_q > 16)
            )
        )
        and (
            (params.h == 16 and params.hk == 2)
            or (params.h in (4, 8) and params.hk == 1)
        )
        and (params.d == 256)
        and params.is_paged
        and (
            (params.h in (8, 16) and params.block_size == 32)
            or (params.h == 4 and params.block_size == 16)
        )
        and params.is_cu_seqlens_q
        and params.is_seqused_k
        and (not params.seqlenq_ngroups_swapped)
        and params.is_causal
        and (not params.is_local)
        and (not params.is_dropout)
        and (not params.is_alibi)
        and (not params.is_softcap)
        and (params.q_ptr.dtype in (torch.bfloat16, torch.float16))
        and all(
            (
                x.stride(-1) == 1
                for x in (params.q_ptr, params.k_ptr, params.v_ptr, params.o_ptr)
            )
        )
    )


def _launch_tp2_single_token_group(params, *, num_splits, fallback):
    from flaggems_vllm.ops.attention import flash_attn_varlen_func

    heads = params.h
    kv_heads = params.hk
    head_ratio = heads // kv_heads
    (q, k, v, out) = (params.q_ptr, params.k_ptr, params.v_ptr, params.o_ptr)
    (cu, used, table) = (
        params.cu_seqlens_q_ptr,
        params.seqused_k_ptr,
        params.page_table_ptr,
    )
    (b, total, max_q, max_k) = (
        params.b,
        params.total_q,
        params.seqlen_q,
        params.seqlen_k,
    )
    pad = triton.cdiv(max_k, 128) * 128
    desc = torch.empty((1,), dtype=torch.int32, device=q.device)
    dcu = torch.empty((b + 1,), dtype=torch.int32, device=q.device)
    fcu = torch.empty_like(dcu)
    du = torch.empty((b,), dtype=torch.int32, device=q.device)
    dq = torch.empty((b, heads, 256), dtype=q.dtype, device=q.device)
    do = torch.empty_like(dq)
    kc = torch.empty((kv_heads, pad, 256), dtype=k.dtype, device=k.device)
    vc = torch.empty_like(kc)
    pad_q = triton.cdiv(max_q, 128) * 128
    qc = torch.empty((4, pad_q * heads, 64), dtype=q.dtype, device=q.device)
    lse = params.softmax_lse_ptr
    _select_single_prefill[1,](
        cu,
        used,
        desc,
        dcu,
        du,
        fcu,
        b,
        triton.next_power_of_2(b + 1),
        MIN_Q=_single_prefill_min_query(params),
        num_warps=1,
    )
    _single_prefill_gather[triton.cdiv(pad * 256, 1024), kv_heads](
        k,
        v,
        kc,
        vc,
        table,
        used,
        desc,
        k.stride(0),
        v.stride(0),
        k.stride(1),
        v.stride(1),
        table.stride(0),
        pad,
        1024,
        num_warps=4,
        num_stages=1,
        PAGE_SIZE=params.block_size,
        K_HEAD_STRIDE=k.stride(2) if kv_heads > 1 else 0,
        V_HEAD_STRIDE=v.stride(2) if kv_heads > 1 else 0,
    )
    _single_prefill_gather_q[triton.cdiv(pad_q * heads * 256, 1024),](
        q,
        qc,
        cu,
        desc,
        q.stride(0),
        q.stride(1),
        pad_q,
        1024,
        num_warps=4,
        num_stages=1,
        HEADS=heads,
    )
    _copy_decode_q[b, triton.cdiv(heads * 256, 1024)](
        q, dq, cu, q.stride(0), q.stride(1), 1024, num_warps=4, HEADS=heads
    )
    (_, dl) = flash_attn_varlen_func(
        q=dq,
        k=k,
        v=v,
        cu_seqlens_q=dcu,
        seqused_k=du,
        max_seqlen_q=1,
        max_seqlen_k=max_k,
        block_table=table,
        out=do,
        return_softmax_lse=True,
        causal=True,
        num_splits=0,
        softmax_scale=params.scale_softmax,
    )
    _scatter_decode[b,](
        desc,
        out,
        lse,
        do,
        dl,
        cu,
        out.stride(0),
        out.stride(1),
        total,
        b,
        dl.stride(0),
        dl.stride(1),
        num_warps=4,
        HEADS=heads,
    )
    scenario = tn_compile_scenario(q, kc, vc, out, lse, cu, used, table, desc)
    kernel = flash_varlen_fwd_d256_tn_single_prefill_kernel
    result = kernel[triton.cdiv(max_q * head_ratio, 64), 1, kv_heads](
        desc,
        qc,
        kc,
        vc,
        out,
        lse,
        q.stride(0),
        256,
        256,
        q.stride(1),
        pad * 256 if kv_heads > 1 else 256,
        pad * 256 if kv_heads > 1 else 256,
        out.stride(0),
        out.stride(1),
        params.scale_softmax,
        params.scale_softmax_log2,
        cu,
        None,
        used,
        False,
        True,
        heads,
        head_ratio,
        total,
        max_q,
        max_k,
        table,
        table.stride(0),
        0,
        0,
        table,
        COMPACT_WORKLIST=False,
        GRID_ORDER=0,
        REVERSE_Q_TILES=True,
        BLOCK_M=64,
        BLOCK_N=128,
        BLOCK_K=128,
        QK_BLOCK_K=64,
        num_warps=4,
        num_stages=4,
        PACK_GROUP=head_ratio,
        TN_SCENARIO=scenario,
        TP2_FIRST_TILE=False,
        PAGE_SIZE=params.block_size,
        MASK_K_TAIL=False,
        FULL_Q=False,
        PAD_K=pad,
        PAD_Q=pad_q,
        pipeline=("cpasync"),
        scenario=scenario,
        inner_stages=(0, 0),
        pipeline_load_num=-1,
    )
    old = copy.copy(params)
    old.cu_seqlens_q_ptr = fcu
    fallback(old, num_splits=num_splits, _skip_single_prefill=True)
    return result


@triton.jit
def _select_short_prefill(
    CU,
    USED,
    DESC,
    DCU,
    DU,
    FCU,
    B: tl.constexpr,
    R: tl.constexpr,
    HOST_SHORT: tl.constexpr,
    HOST_Q: tl.constexpr,
    MIN_Q: tl.constexpr = 4108,
):
    b = tl.arange(0, R)
    start = tl.load(CU + b, b <= B, other=0)
    end = tl.load(CU + b + 1, b < B, other=0)
    q = end - start
    large = (b < B) & (q > MIN_Q)
    short = (b < B) & (q > 0) & (q <= HOST_SHORT)
    count = tl.sum(large.to(tl.int32), 0)
    other = tl.sum(((b < B) & (q != 0) & ~large & ~short).to(tl.int32), 0)
    short_total = tl.sum(tl.where(short, q, 0), 0)
    big_q = tl.max(tl.where(large, q, 0), 0)
    valid = (
        (count == 1) & (other == 0) & (short_total == HOST_SHORT) & (big_q == HOST_Q)
    )
    bid = tl.max(tl.where(large, b, -1), 0)
    tl.store(DESC, tl.where(valid, bid, -1))
    used = tl.load(USED + b, b < B, other=0)
    tl.store(DU + b, tl.where(short & valid, used, 0), b < B)
    length = tl.where(valid, tl.where(short, q, 0), tl.where(b == 0, HOST_SHORT, 0))
    prefix = tl.cumsum(length, 0) - length
    tl.store(DCU + b, prefix, b <= B)
    tl.store(FCU + b, tl.where(valid, 0, start), b <= B)


@triton.jit
def _copy_short_decode_q(
    Q,
    DQ,
    CU,
    DCU,
    DESC,
    QR: tl.constexpr,
    QH: tl.constexpr,
    BLOCK: tl.constexpr,
    HOST_SHORT: tl.constexpr,
    HEADS: tl.constexpr = 8,
):
    if tl.load(DESC) < 0:
        return
    b = tl.program_id(0)
    start = tl.load(CU + b).to(tl.int64)
    length = tl.load(CU + b + 1).to(tl.int64) - start
    if length <= 0 or length > HOST_SHORT:
        return
    dst = tl.load(DCU + b)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = x // (HEADS * 256)
    hd = x % (HEADS * 256)
    value = tl.load(
        Q + (start + row) * QR + hd // 256 * QH + hd % 256, row < length, other=0.0
    )
    tl.store(DQ + (dst + row) * (HEADS * 256) + hd, value, row < length)


@triton.jit
def _scatter_short_decode(
    DESC,
    O,
    L,
    DO,
    DL,
    CU,
    DCU,
    OR: tl.constexpr,
    OH: tl.constexpr,
    TOTAL: tl.constexpr,
    B: tl.constexpr,
    DH: tl.constexpr,
    DR: tl.constexpr,
    HOST_SHORT: tl.constexpr,
    HEADS: tl.constexpr = 8,
):
    if tl.load(DESC) < 0:
        return
    b = tl.program_id(0)
    row = tl.program_id(1)
    start = tl.load(CU + b).to(tl.int64)
    length = tl.load(CU + b + 1).to(tl.int64) - start
    if length <= 0 or length > HOST_SHORT or row >= length:
        return
    src = tl.load(DCU + b) + row
    x = tl.arange(0, (HEADS * 256))
    value = tl.load(DO + src * (HEADS * 256) + x)
    tl.store(O + (start + row) * OR + x // 256 * OH + x % 256, value)
    h = tl.arange(0, HEADS)
    lse = tl.load(DL + h * DH + src * DR)
    tl.store(L + h * TOTAL + start + row, lse)


def _launch_tp2_short_query_group(params, *, num_splits, fallback):
    from flaggems_vllm.ops.attention import flash_attn_varlen_func

    heads = params.h
    kv_heads = params.hk
    head_ratio = heads // kv_heads
    (q, k, v, out) = (params.q_ptr, params.k_ptr, params.v_ptr, params.o_ptr)
    (cu, used, table) = (
        params.cu_seqlens_q_ptr,
        params.seqused_k_ptr,
        params.page_table_ptr,
    )
    (b, total, max_q, max_k) = (
        params.b,
        params.total_q,
        params.seqlen_q,
        params.seqlen_k,
    )
    short_total = total - max_q
    pad = triton.cdiv(max_k, 128) * 128
    desc = torch.empty((1,), dtype=torch.int32, device=q.device)
    dcu = torch.empty((b + 1,), dtype=torch.int32, device=q.device)
    fcu = torch.empty_like(dcu)
    du = torch.empty((b,), dtype=torch.int32, device=q.device)
    dq = torch.empty((short_total, heads, 256), dtype=q.dtype, device=q.device)
    do = torch.empty_like(dq)
    kc = torch.empty((kv_heads, pad, 256), dtype=k.dtype, device=k.device)
    vc = torch.empty_like(kc)
    pad_q = triton.cdiv(max_q, 128) * 128
    qc = torch.empty((4, pad_q * heads, 64), dtype=q.dtype, device=q.device)
    lse = params.softmax_lse_ptr
    _select_short_prefill[1,](
        cu,
        used,
        desc,
        dcu,
        du,
        fcu,
        b,
        triton.next_power_of_2(b + 1),
        short_total,
        max_q,
        MIN_Q=_single_prefill_min_query(params),
        num_warps=1,
    )
    _single_prefill_gather[triton.cdiv(pad * 256, 1024), kv_heads](
        k,
        v,
        kc,
        vc,
        table,
        used,
        desc,
        k.stride(0),
        v.stride(0),
        k.stride(1),
        v.stride(1),
        table.stride(0),
        pad,
        1024,
        num_warps=4,
        num_stages=1,
        PAGE_SIZE=params.block_size,
        K_HEAD_STRIDE=k.stride(2) if kv_heads > 1 else 0,
        V_HEAD_STRIDE=v.stride(2) if kv_heads > 1 else 0,
    )
    _single_prefill_gather_q[triton.cdiv(pad_q * heads * 256, 1024),](
        q,
        qc,
        cu,
        desc,
        q.stride(0),
        q.stride(1),
        pad_q,
        1024,
        num_warps=4,
        num_stages=1,
        HEADS=heads,
    )
    _copy_short_decode_q[b, triton.cdiv(heads * 256, 1024) * short_total](
        q,
        dq,
        cu,
        dcu,
        desc,
        q.stride(0),
        q.stride(1),
        1024,
        short_total,
        num_warps=4,
        HEADS=heads,
    )
    (_, dl) = flash_attn_varlen_func(
        q=dq,
        k=k,
        v=v,
        cu_seqlens_q=dcu,
        seqused_k=du,
        max_seqlen_q=short_total,
        max_seqlen_k=max_k,
        block_table=table,
        out=do,
        return_softmax_lse=True,
        causal=True,
        num_splits=0,
        softmax_scale=params.scale_softmax,
    )
    _scatter_short_decode[b, short_total](
        desc,
        out,
        lse,
        do,
        dl,
        cu,
        dcu,
        out.stride(0),
        out.stride(1),
        total,
        b,
        dl.stride(0),
        dl.stride(1),
        short_total,
        num_warps=4,
        HEADS=heads,
    )
    scenario = tn_compile_scenario(q, kc, vc, out, lse, cu, used, table, desc)
    kernel = flash_varlen_fwd_d256_tn_single_prefill_kernel
    result = kernel[triton.cdiv(max_q * head_ratio, 64), 1, kv_heads](
        desc,
        qc,
        kc,
        vc,
        out,
        lse,
        q.stride(0),
        256,
        256,
        q.stride(1),
        pad * 256 if kv_heads > 1 else 256,
        pad * 256 if kv_heads > 1 else 256,
        out.stride(0),
        out.stride(1),
        params.scale_softmax,
        params.scale_softmax_log2,
        cu,
        None,
        used,
        False,
        True,
        heads,
        head_ratio,
        total,
        max_q,
        max_k,
        table,
        table.stride(0),
        0,
        0,
        table,
        COMPACT_WORKLIST=False,
        GRID_ORDER=0,
        REVERSE_Q_TILES=True,
        BLOCK_M=64,
        BLOCK_N=128,
        BLOCK_K=128,
        QK_BLOCK_K=64,
        num_warps=4,
        num_stages=4,
        PACK_GROUP=head_ratio,
        TN_SCENARIO=scenario,
        TP2_FIRST_TILE=False,
        PAGE_SIZE=params.block_size,
        MASK_K_TAIL=False,
        FULL_Q=False,
        PAD_K=pad,
        PAD_Q=pad_q,
        pipeline=("cpasync"),
        scenario=scenario,
        inner_stages=(0, 0),
        pipeline_load_num=-1,
    )
    old = copy.copy(params)
    old.cu_seqlens_q_ptr = fcu
    fallback(old, num_splits=num_splits, _skip_single_prefill=True)
    return result


def launch_tp2_single_prefill(params, *, num_splits, fallback):
    if _can_group_tp14_long_mixed(params):
        return _launch_tp2_mixed_query_group(
            params, num_splits=num_splits, fallback=fallback
        )
    if (
        params.h == 8
        and params.block_size == 32
        and 2 <= params.b <= 64
        and params.seqlen_k >= 32768
        and params.b - 1 < params.total_q - params.seqlen_q <= 4096
        and (params.b > 2 or params.total_q - params.seqlen_q > 16)
    ):
        return _launch_tp2_mixed_query_group(
            params, num_splits=num_splits, fallback=fallback
        )
    if params.b == 2 and 2 <= params.total_q - params.seqlen_q <= 16:
        return _launch_tp2_short_query_group(
            params, num_splits=num_splits, fallback=fallback
        )
    return _launch_tp2_single_token_group(
        params, num_splits=num_splits, fallback=fallback
    )


def _launch_tp2_mixed_query_group(params, *, num_splits, fallback):
    heads = params.h
    kv_heads = params.hk
    head_ratio = heads // kv_heads
    (q, k, v, out) = (params.q_ptr, params.k_ptr, params.v_ptr, params.o_ptr)
    (cu, used, table) = (
        params.cu_seqlens_q_ptr,
        params.seqused_k_ptr,
        params.page_table_ptr,
    )
    (b, total, max_q, max_k) = (
        params.b,
        params.total_q,
        params.seqlen_q,
        params.seqlen_k,
    )
    short_total = total - max_q
    tp14 = heads in (4, 16)
    pad = triton.cdiv(min(max_k, max_q + 2048), 128) * 128 if tp14 else 67584
    group = min(head_ratio, 4) if tp14 else head_ratio
    desc = torch.empty((1,), dtype=torch.int32, device=q.device)
    dcu = torch.empty((b + 1,), dtype=torch.int32, device=q.device)
    fcu = torch.empty_like(dcu)
    du = torch.empty((b,), dtype=torch.int32, device=q.device)
    dq = torch.empty((short_total, heads, 256), dtype=q.dtype, device=q.device)
    do = torch.empty_like(dq)
    row_map = torch.empty((short_total,), dtype=torch.int32, device=q.device)
    kc = torch.empty((kv_heads, pad, 256), dtype=k.dtype, device=k.device)
    vc = torch.empty_like(kc)
    pad_q = 16384
    qc = torch.empty((4, pad_q * heads, 64), dtype=q.dtype, device=q.device)
    lse = params.softmax_lse_ptr
    _select_mixed_prefill[1,](
        cu,
        used,
        desc,
        dcu,
        du,
        fcu,
        b,
        triton.next_power_of_2(b + 1),
        short_total,
        max_q,
        MIN_Q=_single_prefill_min_query(params),
        PREFILL_K_CAP=pad if tp14 else 0,
        num_warps=1,
    )
    _single_prefill_gather[triton.cdiv(pad * 256, 1024), kv_heads](
        k,
        v,
        kc,
        vc,
        table,
        used,
        desc,
        k.stride(0),
        v.stride(0),
        k.stride(1),
        v.stride(1),
        table.stride(0),
        pad,
        1024,
        num_warps=4,
        num_stages=1,
        PAGE_SIZE=params.block_size,
        K_HEAD_STRIDE=k.stride(2) if kv_heads > 1 else 0,
        V_HEAD_STRIDE=v.stride(2) if kv_heads > 1 else 0,
    )
    _single_prefill_gather_q[triton.cdiv(pad_q * heads * 256, 1024),](
        q,
        qc,
        cu,
        desc,
        q.stride(0),
        q.stride(1),
        pad_q,
        1024,
        num_warps=4,
        num_stages=1,
        HEADS=heads,
    )
    _build_short_row_map[b,](cu, dcu, desc, row_map, short_total, num_warps=1)
    _mapped_short_q[triton.cdiv(short_total * heads * 256, 1024),](
        q,
        dq,
        desc,
        row_map,
        q.stride(0),
        q.stride(1),
        short_total,
        heads,
        1024,
        num_warps=4,
    )
    from flaggems_vllm.runtime.backend._metax.ops.flash_attention.splitkv import (
        launch_d256_tn_compact_splitkv as launch_d256_tn_splitkv,
    )

    dl = torch.empty((heads, short_total), dtype=torch.float32, device=q.device)
    residual = copy.copy(params)
    residual.q_ptr = dq
    residual.o_ptr = do
    residual.softmax_lse_ptr = dl
    residual.cu_seqlens_q_ptr = dcu
    residual.seqused_k_ptr = du
    residual.cu_seqlens_k_ptr = None
    residual.is_cu_seqlens_k = False
    residual.total_q = short_total
    residual.seqlen_q = short_total
    residual.q_row_stride = dq.stride(0)
    residual.q_head_stride = dq.stride(1)
    residual.o_row_stride = do.stride(0)
    residual.o_head_stride = do.stride(1)
    launch_d256_tn_splitkv(
        residual,
        max_seqlen_q=short_total,
        batch_size=b,
        num_heads=heads,
        total_q=short_total,
        num_splits=8,
    )
    _mapped_short_scatter[triton.cdiv(short_total * heads * 256, 1024),](
        out,
        lse,
        do,
        dl,
        desc,
        row_map,
        out.stride(0),
        out.stride(1),
        total,
        dl.stride(0),
        dl.stride(1),
        short_total,
        heads,
        1024,
        num_warps=4,
    )
    scenario = tn_compile_scenario(q, kc, vc, out, lse, cu, used, table, desc)
    kernel = flash_varlen_fwd_d256_tn_single_prefill_kernel
    result = kernel[triton.cdiv(max_q * group, 64), 1, heads // group](
        desc,
        qc,
        kc,
        vc,
        out,
        lse,
        q.stride(0),
        256,
        256,
        q.stride(1),
        pad * 256 if kv_heads > 1 else 256,
        pad * 256 if kv_heads > 1 else 256,
        out.stride(0),
        out.stride(1),
        params.scale_softmax,
        params.scale_softmax_log2,
        cu,
        None,
        used,
        False,
        True,
        heads,
        head_ratio,
        total,
        max_q,
        max_k,
        table,
        table.stride(0),
        0,
        0,
        table,
        COMPACT_WORKLIST=False,
        GRID_ORDER=0,
        REVERSE_Q_TILES=True,
        BLOCK_M=64,
        BLOCK_N=128,
        BLOCK_K=128,
        QK_BLOCK_K=64,
        num_warps=4,
        num_stages=4,
        PACK_GROUP=group,
        TN_SCENARIO=scenario,
        TP2_FIRST_TILE=False,
        PAGE_SIZE=params.block_size,
        MASK_K_TAIL=False,
        FULL_Q=False,
        PAD_K=pad,
        PAD_Q=pad_q,
        pipeline="cpasync",
        scenario=scenario,
        inner_stages=(0, 0),
        pipeline_load_num=-1,
    )
    old = copy.copy(params)
    old.cu_seqlens_q_ptr = fcu
    fallback(old, num_splits=num_splits, _skip_single_prefill=True)
    return result


@triton.jit(do_not_specialize=["HOST_SHORT"])
def _build_short_row_map(CU, DCU, DESC, MAP, HOST_SHORT):
    if tl.load(DESC) < 0:
        return
    b = tl.program_id(0)
    start = tl.load(CU + b)
    length = tl.load(CU + b + 1) - start
    if length <= 0 or length > HOST_SHORT:
        return
    dst = tl.load(DCU + b)
    if length == 1:
        tl.store(MAP + dst, start)
    else:
        r = tl.arange(0, 128)
        for offset in tl.range(0, length, 128):
            tl.store(MAP + dst + offset + r, start + offset + r, offset + r < length)


@triton.jit(do_not_specialize=["ROWS"])
def _mapped_short_q(
    Q,
    DQ,
    DESC,
    MAP,
    QR: tl.constexpr,
    QH: tl.constexpr,
    ROWS,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.load(DESC) < 0:
        return
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = x // (HEADS * 256)
    hd = x % (HEADS * 256)
    original = tl.load(MAP + row, row < ROWS, other=0).to(tl.int64)
    value = tl.load(
        Q + original * QR + hd // 256 * QH + hd % 256, row < ROWS, other=0.0
    )
    tl.store(DQ + x, value, row < ROWS)


@triton.jit(do_not_specialize=["ROWS", "DH", "TOTAL"])
def _mapped_short_scatter(
    O,
    L,
    DO,
    DL,
    DESC,
    MAP,
    OR: tl.constexpr,
    OH: tl.constexpr,
    TOTAL,
    DH,
    DR: tl.constexpr,
    ROWS,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.load(DESC) < 0:
        return
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = x // (HEADS * 256)
    hd = x % (HEADS * 256)
    head = hd // 256
    original = tl.load(MAP + row, row < ROWS, other=0).to(tl.int64)
    value = tl.load(DO + x, row < ROWS, other=0.0)
    tl.store(O + original * OR + head * OH + hd % 256, value, row < ROWS)
    mask = (row < ROWS) & (hd % 256 == 0)
    value_l = tl.load(DL + head * DH + row * DR, mask, other=0.0)
    tl.store(L + head * TOTAL + original, value_l, mask)


@triton.jit(do_not_specialize=["B", "HOST_SHORT", "HOST_Q"])
def _select_mixed_prefill(
    CU,
    USED,
    DESC,
    DCU,
    DU,
    FCU,
    B,
    R: tl.constexpr,
    HOST_SHORT,
    HOST_Q,
    MIN_Q: tl.constexpr = 4108,
    PREFILL_K_CAP: tl.constexpr = 0,
):
    b = tl.arange(0, R)
    start = tl.load(CU + b, b <= B, other=0)
    end = tl.load(CU + b + 1, b < B, other=0)
    q = end - start
    large = (b < B) & (q > MIN_Q)
    short = (b < B) & (q > 0) & (q <= HOST_SHORT)
    count = tl.sum(large.to(tl.int32), 0)
    other = tl.sum(((b < B) & (q != 0) & ~large & ~short).to(tl.int32), 0)
    short_total = tl.sum(tl.where(short, q, 0), 0)
    big_q = tl.max(tl.where(large, q, 0), 0)
    valid = (
        (count == 1) & (other == 0) & (short_total == HOST_SHORT) & (big_q == HOST_Q)
    )
    bid = tl.max(tl.where(large, b, -1), 0)
    used = tl.load(USED + b, b < B, other=0)
    if PREFILL_K_CAP:
        big_k = tl.max(tl.where(large, used, 0), 0)
        valid = valid & (big_k <= PREFILL_K_CAP)
    tl.store(DESC, tl.where(valid, bid, -1))
    tl.store(DU + b, tl.where(short & valid, used, 0), b < B)
    length = tl.where(valid, tl.where(short, q, 0), tl.where(b == 0, HOST_SHORT, 0))
    prefix = tl.cumsum(length, 0) - length
    tl.store(DCU + b, prefix, b <= B)
    tl.store(FCU + b, tl.where(valid, 0, start), b <= B)


def launch_staged_worklist(params, *, block_m=64, pack_group=None):
    from flaggems_vllm.runtime.backend._metax.ops.flash_attention.ragged import (
        build_compact_worklist_kernel,
    )

    q, k, v, out = params.q_ptr, params.k_ptr, params.v_ptr, params.o_ptr
    cu, used, table = (
        params.cu_seqlens_q_ptr,
        params.seqused_k_ptr,
        params.page_table_ptr,
    )
    heads, kv_heads = params.h, params.hk
    group = pack_group or params.h_hk_ratio
    batch, total = params.b, params.total_q
    raw_q = batch > 1 or params.block_size == 16
    scenario = tn_compile_scenario(q, out, params.softmax_lse_ptr)
    if "noaddropt" in scenario:
        return None
    pad_k = triton.cdiv(params.seqlen_k, 128) * 128
    pad_q = triton.cdiv(total + block_m // group - 1, 128) * 128
    tile_q = block_m // group
    tiles = triton.cdiv(total, tile_q) + batch - 1
    q_elements = 0 if raw_q else heads * pad_q
    staged_elements = (2 * batch * kv_heads * pad_k + q_elements) * params.d
    medium_bf16 = q.dtype == torch.bfloat16 and 4096 <= params.seqlen_q <= 4608
    workspace_mib = 272 * kv_heads if medium_bf16 else 256
    if staged_elements * q.element_size() + tiles * 8 > workspace_mib * 1024 * 1024:
        return None
    kc = torch.empty((batch, kv_heads, pad_k, 256), dtype=k.dtype, device=q.device)
    vc = torch.empty_like(kc)
    qc = (
        q
        if raw_q
        else torch.empty((4, pad_q * heads, 64), dtype=q.dtype, device=q.device)
    )
    if batch == 1:
        worklist = table
    else:
        worklist = torch.empty((tiles, 2), dtype=torch.int32, device=q.device)
        cost_order = params.block_size == 16 and batch <= 64 and medium_bf16
        build_compact_worklist_kernel[(tiles,)](
            cu,
            worklist,
            batch,
            BLOCK_M=tile_q,
            PRIORITIZE_LEADING_DECODE=params.block_size == 16
            and batch <= 64
            and not cost_order,
            seqused_k_ptr=used if cost_order else None,
            COST_ORDER=cost_order,
            num_warps=1,
            num_stages=1,
        )
    kv_gather_tile = 1024 if batch == 1 else 4096
    if params.block_size == 16 and medium_bf16:
        kv_gather_tile = 8192
    q_gather_tile = 1024
    _single_prefill_gather[(triton.cdiv(pad_k * 256, kv_gather_tile), kv_heads, batch)](
        k,
        v,
        kc,
        vc,
        table,
        used,
        table,
        k.stride(0),
        v.stride(0),
        k.stride(1),
        v.stride(1),
        table.stride(0),
        pad_k,
        kv_gather_tile,
        num_warps=4,
        num_stages=1,
        PAGE_SIZE=params.block_size,
        K_HEAD_STRIDE=k.stride(2),
        V_HEAD_STRIDE=v.stride(2),
        BATCHED_HEADS=kv_heads,
    )
    if not raw_q:
        _single_prefill_gather_q[(triton.cdiv(pad_q * heads * 256, q_gather_tile),)](
            q,
            qc,
            cu,
            table,
            q.stride(0),
            q.stride(1),
            pad_q,
            q_gather_tile,
            num_warps=4,
            num_stages=1,
            HEADS=heads,
            TOTAL_Q=total,
        )
    lse = params.softmax_lse_ptr
    return flash_varlen_fwd_d256_tn_single_prefill_kernel[(tiles, 1, heads // group)](
        table,
        qc,
        kc,
        vc,
        out,
        lse,
        q.stride(0),
        256,
        256,
        q.stride(1),
        pad_k * 256,
        pad_k * 256,
        out.stride(0),
        out.stride(1),
        params.scale_softmax,
        params.scale_softmax_log2,
        cu,
        None,
        used,
        False,
        True,
        heads,
        params.h_hk_ratio,
        total,
        params.seqlen_q,
        params.seqlen_k,
        table,
        table.stride(0),
        0,
        0,
        worklist,
        COMPACT_WORKLIST=True,
        GRID_ORDER=0,
        REVERSE_Q_TILES=True,
        BLOCK_M=block_m,
        BLOCK_N=128,
        BLOCK_K=128,
        QK_BLOCK_K=64,
        num_warps=4,
        num_stages=4,
        PACK_GROUP=group,
        TN_SCENARIO=scenario,
        PAGE_SIZE=params.block_size,
        MASK_K_TAIL=False,
        RAW_Q=raw_q,
        STAGED_SINGLE=batch == 1,
        PAD_K=pad_k,
        PAD_Q=pad_q,
        pipeline="cpasync",
        scenario=scenario,
        inner_stages=(0, 0),
        pipeline_load_num=-1,
    )
