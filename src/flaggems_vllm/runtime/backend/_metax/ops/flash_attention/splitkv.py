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

import functools
import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_kernel import (
    apply_alibi,
    apply_dropout,
    apply_mask,
    apply_softcap,
    load_from_kvcache,
    softmax_rescale,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops.flash_attention import common
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.common import (
    LOG2E,
    SAFE_1X_PV_VSCALE_LIMIT,
    alloc_workspace_views,
    cpasync_scenario,
    fast_launch_allowed,
    get_num_sms,
    has_metax_iglp,
    make_qt_copy_layout,
    make_swizzled_shared_layout,
    make_v_lds_i8,
    tle,
    tn_compile_scenario,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.scheduling import (
    MMA_MIN_BLOCK_M,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.tn_direct import (
    flash_varlen_fwd_d256_tn_kernel,
)
from flaggems_vllm.runtime.flash_attention import dot_last_dim, split_lse_weights
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _single_token_kv_result(
    Q, K, V, TABLE, length, row_stride, page_stride, scale: tl.constexpr
):
    dims = tl.arange(0, 256)
    rows = tl.arange(0, 8)
    if length == 1:
        page = tl.load(TABLE).to(tl.int64)
        offset = page * page_stride + dims
        value = tl.load(V + offset)
        key = tl.load(K + offset).to(tl.float32)
        query = tl.load(Q + rows[:, None] * row_stride + dims[None, :]).to(tl.float32)
        lse = dot_last_dim(query, key[None, :], 1) * scale
    else:
        value = tl.full((256,), 0, V.dtype.element_ty)
        lse = tl.full((8,), float("-inf"), tl.float32)
    return value, lse


@libentry()
@triton.jit(
    do_not_specialize=[
        "q_batch_stride",
        "k_batch_stride",
        "v_batch_stride",
        "o_batch_stride",
        "b",
        "bk",
        "seqlen_q",
        "seqlen_k",
        "seqlen_q_rounded",
        "seqlen_k_rounded",
        "total_q",
    ]
)
def flash_varlen_splitkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    p_ptr,
    softmax_lse_ptr,
    q_row_stride,
    k_row_stride,
    v_row_stride,
    q_head_stride,
    k_head_stride,
    v_head_stride,
    o_row_stride,
    o_head_stride,
    q_batch_stride,
    k_batch_stride,
    v_batch_stride,
    o_batch_stride,
    is_cu_seqlens_q: tl.constexpr,
    cu_seqlens_q_ptr,
    is_cu_seqlens_k: tl.constexpr,
    cu_seqlens_k_ptr,
    is_seqused_k: tl.constexpr,
    seqused_k_ptr,
    # sizes
    b,
    bk,
    h: tl.constexpr,
    hk: tl.constexpr,
    h_hk_ratio: tl.constexpr,
    seqlen_q,
    seqlen_k,
    seqlen_q_rounded,
    seqlen_k_rounded,
    d: tl.constexpr,
    d_rounded: tl.constexpr,
    # scaling factors
    is_softcap: tl.constexpr,
    softcap: tl.constexpr,
    scale_softmax: tl.constexpr,
    scale_softmax_log2: tl.constexpr,
    # dropout
    is_dropout: tl.constexpr,
    p_dropout: tl.constexpr,
    rp_dropout: tl.constexpr,
    p_dropout_in_uint8_t: tl.constexpr,
    philox_args,
    return_softmax: tl.constexpr,
    # causal and swa
    is_causal: tl.constexpr,
    is_local: tl.constexpr,
    window_size_left: tl.constexpr,
    window_size_right: tl.constexpr,
    seqlenq_ngroups_swapped: tl.constexpr,
    is_paged: tl.constexpr,
    # alibi
    is_alibi: tl.constexpr,
    alibi_slopes_ptr,
    alibi_slopes_batch_stride: tl.constexpr,
    # block table
    total_q,
    page_table_ptr,
    page_table_batch_stride: tl.constexpr,
    block_size: tl.constexpr,
    k_page_stride,
    # kernel params
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    Q_TILES: tl.constexpr,
    PACKED_SHORT_DECODE: tl.constexpr = False,
    SKIP_SINGLE_KV: tl.constexpr = False,
):
    split_id = tl.program_id(0)
    batch_q_pid = tl.program_id(1)
    head_pid = tl.program_id(2)
    bid = batch_q_pid // Q_TILES
    m_block = batch_q_pid % Q_TILES
    o_ptr += split_id * total_q * h * d
    softmax_lse_ptr += split_id * h * total_q
    # num_m_blocks = tl.cdiv(seqlen_q, BLOCK_M)

    if is_cu_seqlens_q:
        q_eos = tl.load(cu_seqlens_q_ptr + bid + 1).to(tl.int32)
        q_bos = tl.load(cu_seqlens_q_ptr + bid).to(tl.int32)
        q_len = q_eos - q_bos
        # Current request's start offset in the batched Q
        q_offset = q_bos * q_row_stride
        o_offset = q_bos * o_row_stride
        lse_offset = q_bos * 1
    else:
        q_len = seqlen_q
        q_offset = bid * q_batch_stride
        o_offset = bid * o_batch_stride
        lse_offset = bid * seqlen_q

    if is_cu_seqlens_k:
        k_eos = tl.load(cu_seqlens_k_ptr + bid + 1).to(tl.int32)
        k_bos = tl.load(cu_seqlens_k_ptr + bid).to(tl.int32)
        k_len_cache = k_eos - k_bos
        # k_offset = k_bos * k_row_stride
    else:
        k_len_cache = seqlen_k
        # k_offset = bid * k_batch_stride

    if is_seqused_k:
        k_len = tl.load(seqused_k_ptr + bid).to(tl.int32)
    else:
        k_len = k_len_cache

    if SKIP_SINGLE_KV and k_len <= 1:
        return
    if PACKED_SHORT_DECODE:
        if k_len <= 1:
            rows = tl.arange(0, 8)
            dims = tl.arange(0, 256)
            value, lse = _single_token_kv_result(
                q_ptr + q_offset + head_pid * q_head_stride,
                k_ptr + head_pid * k_head_stride,
                v_ptr + head_pid * k_head_stride,
                page_table_ptr + bid * page_table_batch_stride,
                k_len,
                q_row_stride,
                k_page_stride,
                scale_softmax,
            )
            o_base = o_ptr + o_offset + head_pid * o_head_stride
            tl.store(
                o_base + rows[:, None] * o_row_stride + dims[None, :], value[None, :]
            )
            tl.store(softmax_lse_ptr + head_pid * total_q + lse_offset + rows, lse)
            return

    packed_row = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    row_idx = packed_row
    query_head = head_pid
    kv_head = head_pid // h_hk_ratio
    effective_q_len = q_len

    # Noop CTA
    if m_block * BLOCK_M >= effective_q_len:
        return

    # is_even_mn = (q_len % BLOCK_M == 0) and (k_len % BLOCK_N == 0)
    is_even_mn: tl.constexpr = False

    if is_local:
        n_block_min = max(
            0,
            (m_block * BLOCK_M + k_len - q_len - window_size_left) // BLOCK_N,
        )
    else:
        n_block_min = 0

    n_block_max = tl.cdiv(k_len, BLOCK_N)
    if is_causal or is_local:
        n_block_max = min(
            n_block_max,
            tl.cdiv(
                (m_block + 1) * BLOCK_M + k_len - q_len + window_size_right,
                BLOCK_N,
            ),
        )

    span_blocks = max(n_block_max - n_block_min, 0)
    blocks_per_split = tl.cdiv(span_blocks, NUM_SPLITS)
    split_block_min = min(n_block_max, n_block_min + split_id * blocks_per_split)
    split_block_max = min(n_block_max, split_block_min + blocks_per_split)
    n_block_min = split_block_min
    n_block_max = split_block_max

    if is_dropout:
        philox_seed = tl.load(philox_args).to(tl.uint64)
        philox_offset = tl.load(philox_args + 1).to(tl.uint64)

    # Locate the page table entry for the current batch element
    if is_paged:
        page_table_ptr += bid * page_table_batch_stride
    # Calculate the starting offset of q for the current head
    # Calculate the starting offset of k and v for the current head
    k_row_offset = kv_head * k_head_stride
    # Shift the k, v pointers to align with the current head
    k_ptr_base = k_ptr + k_row_offset
    v_ptr_base = v_ptr + k_row_offset

    q_row_offset = query_head * q_head_stride
    gQ = tl.make_block_ptr(
        base=q_ptr + q_offset + q_row_offset,
        shape=(q_len, d),
        strides=(q_row_stride, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    bQ = tl.load(gQ.advance([m_block * BLOCK_M, 0]), boundary_check=(0, 1))

    acc_ = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    rowmax_ = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    rowsum_ = tl.zeros([BLOCK_M], dtype=tl.float32)

    if is_alibi:
        alibi_offset = bid * alibi_slopes_batch_stride + query_head
        alibi_slope = tl.load(alibi_slopes_ptr + alibi_offset)
        alibi_slope /= scale_softmax
    else:
        alibi_slope = 0.0

    if not is_causal and not is_local:
        n_masking_steps = 1
    elif is_even_mn:
        n_masking_steps = tl.cdiv(BLOCK_M, BLOCK_N)
    else:
        n_masking_steps = tl.cdiv(BLOCK_M, BLOCK_N) + 1

    n_masking_steps = max(0, min(n_block_max - n_block_min, n_masking_steps))

    n_block = n_block_max - 1
    for step in tl.range(0, n_masking_steps):
        col_idx = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
        if is_paged:
            bK, bV = load_from_kvcache(
                col_idx,
                k_len,
                page_table_ptr,
                k_ptr_base,
                v_ptr_base,
                block_size,
                d,
                k_row_stride,
                BLOCK_K=BLOCK_K,
                k_page_stride=k_page_stride,
                boundary_check=True,
            )
        else:
            start_n = n_block * BLOCK_N
            k_ptr_seq = k_ptr_base + k_bos * k_row_stride
            v_ptr_seq = v_ptr_base + k_bos * k_row_stride
            gK = tl.make_block_ptr(
                base=k_ptr_seq,
                shape=(k_len, d),
                strides=(k_row_stride, 1),
                offsets=(start_n, 0),
                block_shape=(BLOCK_N, BLOCK_K),
                order=(0, 1),
            )
            gV = tl.make_block_ptr(
                base=v_ptr_seq,
                shape=(k_len, d),
                strides=(k_row_stride, 1),
                offsets=(start_n, 0),
                block_shape=(BLOCK_N, BLOCK_K),
                order=(0, 1),
            )
            bK = tl.load(gK, boundary_check=(0, 1))
            bK = tl.trans(bK)
            bV = tl.load(gV, boundary_check=(0, 1))
        S = tl.dot(bQ, bK, out_dtype=tl.float32)
        S = apply_softcap(S, softcap, is_softcap)
        S = apply_alibi(
            S,
            col_idx,
            row_idx,
            q_len,
            k_len,
            is_causal=is_causal,
            is_alibi=is_alibi,
            alibi_slope=alibi_slope,
        )
        S = apply_mask(
            S,
            col_idx,
            row_idx,
            q_len,
            k_len,
            window_size_left,
            window_size_right,
            is_even_mn=is_even_mn,
            is_causal=is_causal,
            is_local=is_local,
        )

        acc_, P, rowmax_, rowsum_ = softmax_rescale(
            acc_,
            S,
            rowmax_,
            rowsum_,
            softmax_scale_log2e=scale_softmax_log2,
            is_border=True,
        )
        P = P.to(v_ptr.type.element_ty)

        if is_dropout:
            P = apply_dropout(
                P,
                n_block * BLOCK_N,
                m_block * BLOCK_M,
                k_len,
                bid,
                head_pid,
                philox_seed,
                philox_offset,
                p_dropout_in_uint8_t,
                is_dropout,
                encode_dropout_in_sign_bit=False,
                NUM_HEADS=h,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )

        acc_ = tl.dot(P, bV, acc_)
        n_block -= 1

    for n_block in tl.range(
        n_block_max - n_masking_steps - 1, n_block_min - 1, step=-1
    ):
        col_idx = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
        if is_paged:
            bK, bV = load_from_kvcache(
                col_idx,
                k_len,
                page_table_ptr,
                k_ptr_base,
                v_ptr_base,
                block_size,
                d,
                k_row_stride,
                BLOCK_K=BLOCK_K,
                k_page_stride=k_page_stride,
            )
        else:
            start_n = n_block * BLOCK_N
            k_ptr_seq = k_ptr_base + k_bos * k_row_stride
            v_ptr_seq = v_ptr_base + k_bos * k_row_stride
            gK = tl.make_block_ptr(
                base=k_ptr_seq,
                shape=(k_len, d),
                strides=(k_row_stride, 1),
                offsets=(start_n, 0),
                block_shape=(BLOCK_N, BLOCK_K),
                order=(0, 1),
            )
            gV = tl.make_block_ptr(
                base=v_ptr_seq,
                shape=(k_len, d),
                strides=(k_row_stride, 1),
                offsets=(start_n, 0),
                block_shape=(BLOCK_N, BLOCK_K),
                order=(0, 1),
            )
            bK = tl.load(gK)
            bK = tl.trans(bK)
            bV = tl.load(gV)
        S = tl.dot(bQ, bK, out_dtype=tl.float32)
        S = apply_softcap(S, softcap, is_softcap)
        S = apply_alibi(
            S,
            col_idx,
            row_idx,
            q_len,
            k_len,
            is_causal=is_causal,
            is_alibi=is_alibi,
            alibi_slope=alibi_slope,
        )
        S = apply_mask(
            S,
            col_idx,
            row_idx,
            q_len,
            k_len,
            window_size_left,
            window_size_right,
            is_even_mn=True,
            is_causal=False,
            is_local=is_local,
        )

        acc_, P, rowmax_, rowsum_ = softmax_rescale(
            acc_,
            S,
            rowmax_,
            rowsum_,
            softmax_scale_log2e=scale_softmax_log2,
            is_border=is_local,
        )
        P = P.to(v_ptr.type.element_ty)

        if is_dropout:
            P = apply_dropout(
                P,
                m_block * BLOCK_M,
                n_block * BLOCK_N,
                k_len,
                bid,
                head_pid,
                philox_seed,
                philox_offset,
                p_dropout_in_uint8_t,
                is_dropout,
                encode_dropout_in_sign_bit=False,
                NUM_HEADS=h,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )
        acc_ = tl.dot(P, bV, acc_)

    # LSE
    valid_rowsum = (
        (rowsum_ > 0.0)
        & (rowsum_ < float("inf"))
        & (rowmax_ > float("-inf"))
        & (rowmax_ < float("inf"))
    )
    safe_rowsum = tl.where(valid_rowsum, rowsum_, 1.0)
    safe_rowmax = tl.where(valid_rowsum, rowmax_, 0.0)
    lse = tl.where(
        valid_rowsum,
        safe_rowmax * scale_softmax + tl.log(safe_rowsum),
        float("-inf"),
    )
    inv_sum = tl.where(valid_rowsum, 1.0 / safe_rowsum, 0.0)

    acc_ *= inv_sum[:, None]

    out = acc_.to(o_ptr.type.element_ty)  # noqa

    # Write back output
    o_row_offset = query_head * o_head_stride
    gO = tl.make_block_ptr(
        base=o_ptr + o_offset + o_row_offset,
        shape=(q_len, d),
        strides=(o_row_stride, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    tl.store(gO.advance([m_block * BLOCK_M, 0]), out, boundary_check=(0, 1))

    # Write back lse
    # lse shape: [h, total_q]
    softmax_lse_ptr += query_head * total_q
    lse_row_offset = lse_offset + packed_row
    tl.store(
        softmax_lse_ptr + lse_row_offset,
        lse,
        mask=lse_row_offset < (lse_offset + q_len),
    )


@libentry()
@triton.jit
def flash_varlen_splitkv_merge_kernel(
    out_ptr,
    lse_ptr,
    out_splits_ptr,
    lse_splits_ptr,
    o_row_stride,
    o_head_stride,
    total_q: tl.constexpr,
    h: tl.constexpr,
    d: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    MAX_N_SPLITS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SELECTION_PTR=None,
    SKIP_SELECTED: tl.constexpr = False,
    SEQUSED_K=None,
    SHORT_DECODE: tl.constexpr = False,
):
    if SKIP_SELECTED:
        if tl.load(SELECTION_PTR) >= 0:
            return
    q_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    if SHORT_DECODE:
        if tl.load(SEQUSED_K + q_idx // 8) <= 1:
            return
    split_idx = tl.arange(0, MAX_N_SPLITS)
    split_mask = split_idx < NUM_SPLITS

    lse_offsets = split_idx * h * total_q + head_idx * total_q + q_idx
    split_lse = tl.load(
        lse_splits_ptr + lse_offsets,
        mask=split_mask,
        other=float("-inf"),
    )
    split_scale, scale_sum, safe_max_lse, _ = split_lse_weights(
        split_lse, split_mask, True
    )
    has_valid_lse = scale_sum > 0
    safe_scale_sum = tl.where(has_valid_lse, scale_sum, 1.0)
    weights = split_scale / safe_scale_sum

    col = tl.arange(0, BLOCK_K)
    split_out_offsets = (
        split_idx[:, None] * total_q * h * d + (q_idx * h + head_idx) * d + col[None, :]
    )
    split_out = tl.load(
        out_splits_ptr + split_out_offsets,
        mask=split_mask[:, None] & (col[None, :] < d),
        other=0.0,
    )
    out = tl.sum(weights[:, None] * split_out, axis=0)
    out_offsets = q_idx * o_row_stride + head_idx * o_head_stride + col
    tl.store(out_ptr + out_offsets, out, mask=col < d)
    merged_lse = tl.where(
        has_valid_lse,
        tl.log(safe_scale_sum) + safe_max_lse,
        float("-inf"),
    )
    tl.store(lse_ptr + head_idx * total_q + q_idx, merged_lse)


@triton.jit
def _packed_single_kv_decode(
    Q,
    K,
    V,
    out_ptr,
    L,
    USED,
    TABLE,
    QB: tl.constexpr,
    QR: tl.constexpr,
    QH: tl.constexpr,
    OB: tl.constexpr,
    OR: tl.constexpr,
    OH: tl.constexpr,
    KP: tl.constexpr,
    KH: tl.constexpr,
    TS: tl.constexpr,
    TOTAL,
    SCALE: tl.constexpr,
    RAW_QO: tl.constexpr = False,
):
    bid = tl.program_id(0)
    head = tl.program_id(1)
    length = tl.load(USED + bid)
    if length > 1:
        return
    if RAW_QO:
        bid = bid.to(tl.int64)
        Q += bid * QB + head * 8 * QH
        out_ptr += bid * OB + head * 8 * OH
        q_head_stride = QH
        o_head_stride = OH
    else:
        Q += bid * QB + head * QH
        out_ptr += bid * OB + head * OH
        q_head_stride = QR
        o_head_stride = OR
    dim = tl.arange(0, 256)
    rows = tl.arange(0, 8)
    value, lse = _single_token_kv_result(
        Q,
        K + head * KH,
        V + head * KH,
        TABLE + bid * TS,
        length,
        q_head_stride,
        KP,
        SCALE,
    )
    tl.store(out_ptr + rows[:, None] * o_head_stride + dim[None, :], value[None, :])
    if RAW_QO:
        tl.store(L + (head * 8 + rows).to(tl.int64) * TOTAL + bid, lse)
    else:
        tl.store(L + head * TOTAL + bid * 8 + rows, lse)


def launch_splitkv(
    params,
    *,
    max_seqlen_q,
    batch_size,
    num_heads,
    total_q,
    head_size,
    num_splits,
    block_m,
    block_n,
    q_tiles,
    packed_short_decode=False,
):
    """Launch split partial attention followed by an FP32 softmax merge."""

    if not 2 <= num_splits <= 32:
        raise RuntimeError("MetaX Split-KV requires 2 to 32 splits")
    if (block_m, block_n) != (MMA_MIN_BLOCK_M, 16):
        raise RuntimeError("MetaX Split-KV received an invalid tile")
    expected_q_tiles = (max_seqlen_q + block_m - 1) // block_m
    if q_tiles != expected_q_tiles:
        raise RuntimeError("MetaX Split-KV received an invalid q_tiles value")

    original_out = params.o_ptr
    original_lse = params.softmax_lse_ptr
    out_splits = torch.empty(
        (num_splits, total_q, num_heads, head_size),
        dtype=torch.float32,
        device=original_out.device,
    )
    lse_splits = torch.empty(
        (num_splits, num_heads, total_q),
        dtype=torch.float32,
        device=original_out.device,
    )

    # Partial results use a new contiguous FP32 layout. In particular,
    # single-request GQA head/sequence swapping can leave the caller's output
    # as a strided view; its strides must not index these temporary buffers.
    # Keep the original output strides for the merge and avoid mutating params.
    partial_args = {
        "o_ptr": out_splits,
        "softmax_lse_ptr": lse_splits,
        "o_row_stride": num_heads * head_size,
        "o_head_stride": head_size,
        "o_batch_stride": max_seqlen_q * num_heads * head_size,
    }
    args = tuple(
        partial_args[key] if key in partial_args else getattr(params, key)
        for key in params.__slots__
    )

    cfg_params = {
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "BLOCK_K": triton.next_power_of_2(head_size),
        "num_warps": 1,
        "num_stages": 1,
        "NUM_SPLITS": num_splits,
        "Q_TILES": q_tiles,
    }
    if packed_short_decode:
        cfg_params["SKIP_SINGLE_KV"] = True
        _packed_single_kv_decode[(batch_size, num_heads)](
            params.q_ptr,
            params.k_ptr,
            params.v_ptr,
            original_out,
            original_lse,
            params.seqused_k_ptr,
            params.page_table_ptr,
            params.q_batch_stride,
            params.q_row_stride,
            params.q_head_stride,
            params.o_batch_stride,
            params.o_row_stride,
            params.o_head_stride,
            params.k_page_stride,
            params.k_head_stride,
            params.page_table_batch_stride,
            total_q,
            params.scale_softmax,
            num_warps=1,
        )
    logger.debug("Running split-KV partial kernel with config: %s", cfg_params)
    partial = flash_varlen_splitkv_kernel[(num_splits, batch_size * q_tiles, num_heads)]
    partial(*args, **cfg_params)

    block_k = triton.next_power_of_2(head_size)
    merge = flash_varlen_splitkv_merge_kernel[(total_q, num_heads)]
    merge(
        original_out,
        original_lse,
        out_splits,
        lse_splits,
        params.o_row_stride,
        params.o_head_stride,
        total_q,
        num_heads,
        head_size,
        num_splits,
        triton.next_power_of_2(num_splits),
        block_k,
        SEQUSED_K=params.seqused_k_ptr if packed_short_decode else None,
        SHORT_DECODE=packed_short_decode,
        num_warps=1,
        num_stages=1,
    )
    return partial


def launch_page16_decode(params, *, batch_size):
    """Run BM16/N16 MMA without partial buffers or merge."""
    args = tuple(getattr(params, key) for key in params.__slots__)
    cfg = {
        "BLOCK_M": MMA_MIN_BLOCK_M,
        "BLOCK_N": 16,
        "BLOCK_K": 256,
        "num_warps": 1,
        "num_stages": 1,
        "NUM_SPLITS": 1,
        "Q_TILES": 1,
    }
    return flash_varlen_splitkv_kernel[(1, batch_size, 1)](*args, **cfg)


def try_page32_single_kv_decode(q, k, v, out, used, table, batch, scale):
    if (
        q.shape != (batch, 16, 256)
        or k.ndim != 4
        or k.shape[1:] != (32, 2, 256)
        or k.stride() != v.stride()
        or table.ndim != 2
        or table.shape[0] != batch
        or table.shape[1] == 0
    ):
        return None
    device = q.device
    with torch_device_fn.device(device):
        if out is None:
            out = torch.empty_like(q)
        lse = torch.empty((16, batch), dtype=torch.float32, device=device)
        if batch > 0:
            _packed_single_kv_decode[(batch, 2)](
                q,
                k,
                v,
                out,
                lse,
                used,
                table,
                q.stride(0),
                0,
                q.stride(1),
                out.stride(0),
                0,
                out.stride(1),
                k.stride(0),
                k.stride(2),
                table.stride(0),
                batch,
                scale,
                RAW_QO=True,
                num_warps=1,
            )
        philox_args = torch.empty((2,), dtype=torch.int64, device=device)
        unused = torch.empty((), dtype=torch.int64, device=device)
        p = torch.empty((), device=device)
    return out, q, k, v, lse, philox_args, unused, p


def launch_page32_gqa8_decode(params):
    args = tuple(getattr(params, key) for key in params.__slots__)
    return flash_varlen_splitkv_kernel[(1, params.b, params.h)](
        *args,
        BLOCK_M=MMA_MIN_BLOCK_M,
        BLOCK_N=16,
        BLOCK_K=256,
        num_warps=1,
        num_stages=1,
        NUM_SPLITS=1,
        Q_TILES=1,
        PACKED_SHORT_DECODE=True,
    )


def launch_d256_tn_splitkv(
    params,
    *,
    max_seqlen_q,
    batch_size,
    num_heads,
    total_q,
    num_splits,
    block_m=32,
    block_n=128,
    _skip_selection_desc=None,
):
    """Run packed partials and FP32 merge with a validated private tile."""
    skip_desc = _skip_selection_desc
    packed_decode = (
        params.seqlenq_ngroups_swapped
        and max_seqlen_q in (4, 8)
        and params.h_hk_ratio == 1
        and num_heads == 1
    )
    if params.q_ptr.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Async-TN Split-KV requires BF16 or FP16 Q/K/V")
    page16_short_q = (
        params.block_size == 16
        and not packed_decode
        and num_heads == params.h == params.h_hk_ratio == 4
        and params.hk == 1
        and params.is_cu_seqlens_q
        and params.is_seqused_k
        and 4 < max_seqlen_q <= 132
        and batch_size <= 64
        and total_q <= max_seqlen_q + batch_size - 1
    )
    if (
        not params.is_paged
        or params.d != 256
        or not (
            params.block_size == 32
            or (params.block_size == 16 and packed_decode and max_seqlen_q == 4)
            or page16_short_q
        )
    ):
        raise ValueError(
            "Async-TN Split-KV requires paged D256; page16 requires packed or bounded-short GQA4"
        )
    if (not params.is_causal and not packed_decode) or params.is_local:
        raise ValueError("Async-TN Split-KV only supports causal global attention")
    if params.is_dropout or params.is_alibi or params.is_softcap:
        raise ValueError(
            "Async-TN Split-KV does not support optional attention features"
        )
    if params.cu_seqlens_q_ptr is None and not packed_decode:
        raise ValueError("Async-TN Split-KV requires varlen Q prefix sums")
    if params.cu_seqlens_k_ptr is None and params.seqused_k_ptr is None:
        raise ValueError("Async-TN Split-KV requires KV lengths")
    single_short_q = (
        page16_short_q and batch_size == 1 and total_q == max_seqlen_q <= 32
    )
    split_limit = 128 if packed_decode else 96 if single_short_q else 32
    if not 2 <= num_splits <= split_limit:
        raise ValueError(f"Async-TN Split-KV requires 2 to {split_limit} splits")
    if num_heads % params.h_hk_ratio != 0:
        raise ValueError("Async-TN Split-KV received an invalid GQA ratio")
    if (block_m, block_n) != (32, 128) and not (
        (block_m, block_n) == (16, 64)
        and packed_decode
        and max_seqlen_q == 8
        and params.block_size == 32
        and (3 <= batch_size <= 8 or 49 <= batch_size <= 64)
    ):
        raise ValueError("Unsupported packed-decode tile")
    block_k = 128
    q_tiles = triton.cdiv(max_seqlen_q * params.h_hk_ratio, block_m)
    head_programs = num_heads // params.h_hk_ratio
    original_out = params.o_ptr
    original_lse = params.softmax_lse_ptr
    out_splits = torch.empty(
        (num_splits, total_q, num_heads, 256),
        dtype=torch.float32,
        device=original_out.device,
    )
    lse_splits = torch.empty(
        (num_splits, num_heads, total_q),
        dtype=torch.float32,
        device=original_out.device,
    )
    grid = (head_programs, batch_size, num_splits * q_tiles)
    adaptive_page16 = packed_decode and max_seqlen_q == 4 and params.block_size == 16
    split_first = block_n == 64 and batch_size >= 49
    cfg = {
        "COMPACT_WORKLIST": False,
        "SKIP_SELECTED": skip_desc is not None,
        "PAGE_SIZE": params.block_size,
        "PAGE16_ADAPTIVE_DECODE": adaptive_page16,
        "PACKED_DECODE_Q": max_seqlen_q if packed_decode else 0,
        "SPLIT_KV": True,
        "NUM_SPLITS": num_splits,
        "Q_TILES": q_tiles,
        "GRID_ORDER": 0 if split_first else 1,
        "REVERSE_Q_TILES": False,
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "BLOCK_K": block_k,
        "QK_BLOCK_K": 64,
        "FAST_CAUSAL_ALIGNED": False,
        "num_warps": 4,
        "num_stages": 4,
        "pipeline": "cpasync",
        "scenario": tn_compile_scenario(
            params.q_ptr,
            params.k_ptr,
            params.v_ptr,
            out_splits,
            lse_splits,
            params.page_table_ptr,
            params.cu_seqlens_q_ptr,
            params.cu_seqlens_k_ptr,
            params.seqused_k_ptr,
        ),
        "pipeline_load_num": -1,
        "inner_stages": (0, 0),
    }
    # Specialize LibEntry on the same scenario used for compilation.
    cfg["TN_SCENARIO"] = cfg["scenario"]
    logger.debug("Running D256 async-TN Split-KV with config: %s", cfg)
    # A BM64 full split and its two complementary BM32 tiles share the same
    # KV partition. Keep noncontiguous and wide-address inputs on the old path.
    full_rows = (
        not packed_decode
        and max_seqlen_q >= 128
        and num_heads == params.h_hk_ratio == 8
        and params.q_row_stride == 2048
        and params.q_head_stride == 256
        and "noaddropt" not in cfg["scenario"]
    )
    for region in [1, 2] if full_rows else [0]:
        cfg["SPLIT_REGION"] = region
        cfg["BLOCK_M"] = 64 if region == 1 else block_m
        cfg["Q_TILES"] = triton.cdiv(max_seqlen_q * params.h_hk_ratio, cfg["BLOCK_M"])
        if split_first:
            # Adjacent CTAs process the same request's KV partitions. This
            # also avoids interleaving padded empty requests between splits.
            grid = (num_splits * cfg["Q_TILES"], batch_size, head_programs)
        else:
            grid = (head_programs, batch_size, num_splits * cfg["Q_TILES"])
        partial = flash_varlen_fwd_d256_tn_kernel[grid](
            params.q_ptr,
            params.k_ptr,
            params.v_ptr,
            out_splits,
            lse_splits,
            params.q_row_stride,
            params.k_row_stride,
            params.v_row_stride,
            params.q_head_stride,
            params.k_head_stride,
            params.v_head_stride,
            out_splits.stride(1),
            out_splits.stride(2),
            params.scale_softmax,
            params.scale_softmax_log2,
            params.cu_seqlens_q_ptr,
            params.cu_seqlens_k_ptr,
            params.seqused_k_ptr,
            params.is_cu_seqlens_k,
            params.is_seqused_k,
            num_heads,
            params.h_hk_ratio,
            total_q,
            params.page_table_ptr,
            params.page_table_batch_stride,
            params.k_page_stride,
            params.v_ptr.stride(0),
            skip_desc if skip_desc is not None else params.page_table_ptr,
            **cfg,
        )
    if adaptive_page16:
        finalize = (
            _page16_decode_batch_finalize_kernel
            if batch_size > 128
            else _page16_decode_finalize_kernel
        )
        grid = (batch_size,) if batch_size > 128 else (total_q,)
        finalize[grid](
            params.q_ptr,
            params.k_ptr,
            params.v_ptr,
            original_out,
            original_lse,
            out_splits,
            lse_splits,
            params.seqused_k_ptr,
            params.page_table_ptr,
            params.q_row_stride,
            params.q_head_stride,
            params.k_row_stride,
            params.v_row_stride,
            params.k_page_stride,
            params.v_ptr.stride(0),
            params.page_table_batch_stride,
            params.o_row_stride,
            params.o_head_stride,
            total_q,
            num_splits,
            triton.next_power_of_2(num_splits),
            params.scale_softmax,
            num_warps=4,
            num_stages=1,
        )
        return partial
    merge = flash_varlen_splitkv_merge_kernel[total_q, num_heads]
    merge(
        original_out,
        original_lse,
        out_splits,
        lse_splits,
        params.o_row_stride,
        params.o_head_stride,
        total_q,
        num_heads,
        256,
        num_splits,
        triton.next_power_of_2(num_splits),
        256,
        SELECTION_PTR=skip_desc,
        SKIP_SELECTED=skip_desc is not None,
        num_warps=4 if num_splits > 32 else 1,
        num_stages=1,
    )
    return partial


@libentry()
@triton.jit
def _page16_decode_finalize_kernel(
    Q,
    K,
    V,
    O,
    L,
    PO,
    PL,
    USED,
    T,
    QR: tl.constexpr,
    QH: tl.constexpr,
    KR: tl.constexpr,
    VR: tl.constexpr,
    KP: tl.constexpr,
    VP: tl.constexpr,
    TS: tl.constexpr,
    OR: tl.constexpr,
    OH: tl.constexpr,
    TOTAL: tl.constexpr,
    S: tl.constexpr,
    RS: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    bid = row // 4
    length = tl.load(USED + bid)
    d = tl.arange(0, 256)
    if length <= 32:
        if length == 0:
            result = tl.full((256,), 0.0, tl.float32)
            lse = float("-inf")
        elif length == 1:
            page_single = tl.load(T + bid * TS).to(tl.int64)
            q = tl.load(Q + row * QR + d).to(tl.float32)
            k = tl.load(K + page_single * KP + d).to(tl.float32)
            result = tl.load(V + page_single * VP + d).to(tl.float32)
            lse = tl.sum(q * k, 0) * SCALE
        else:
            q = tl.load(Q + row * QR + d).to(tl.float32)
            n = tl.arange(0, 32)
            page = tl.load(T + bid * TS + n // 16, n < length, other=0).to(tl.int64)
            keys = tl.load(
                K + page[:, None] * KP + n[:, None] % 16 * KR + d[None, :],
                n[:, None] < length,
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(keys * q[None, :], 1) * SCALE
            scores = tl.where(n < length, scores, float("-inf"))
            maximum = tl.max(scores, 0)
            prob = tl.exp(scores - maximum)
            den = tl.sum(prob, 0)
            values = tl.load(
                V + page[:, None] * VP + n[:, None] % 16 * VR + d[None, :],
                n[:, None] < length,
                other=0.0,
            ).to(tl.float32)
            result = tl.sum(values * prob[:, None], 0) / den
            lse = maximum + tl.log(den)
    else:
        s = tl.arange(0, RS)
        lses = tl.load(PL + s * TOTAL + row, s < S, other=float("-inf"))
        maximum = tl.max(lses, 0)
        maximum = tl.where(maximum == float("-inf"), 0.0, maximum)
        weights = tl.exp(lses - maximum)
        denominator = tl.sum(weights, 0)
        partial = tl.load(
            PO + s[:, None] * TOTAL * 256 + row * 256 + d[None, :],
            s[:, None] < S,
            other=0.0,
        )
        result = tl.sum(partial * weights[:, None], 0) / denominator
        lse = maximum + tl.log(denominator)
    tl.store(O + row * OR + d, result.to(O.dtype.element_ty))
    tl.store(L + row, lse)


@libentry()
@triton.jit
def _page16_decode_batch_finalize_kernel(
    Q,
    K,
    V,
    O,
    L,
    PO,
    PL,
    USED,
    T,
    QR: tl.constexpr,
    QH: tl.constexpr,
    KR: tl.constexpr,
    VR: tl.constexpr,
    KP: tl.constexpr,
    VP: tl.constexpr,
    TS: tl.constexpr,
    OR: tl.constexpr,
    OH: tl.constexpr,
    TOTAL: tl.constexpr,
    S: tl.constexpr,
    RS: tl.constexpr,
    SCALE: tl.constexpr,
):
    bid = tl.program_id(0)
    length = tl.load(USED + bid)
    d = tl.arange(0, 256)
    if length <= 32:
        h = tl.arange(0, 16)
        if length == 0:
            short_o = tl.full((16, 256), 0.0, tl.float32)
            short_l = tl.full((16,), float("-inf"), tl.float32)
        elif length == 1:
            page_one = tl.load(T + bid * TS).to(tl.int64)
            q_one = tl.load(
                Q + (bid * 4 + h[:, None]) * QR + d[None, :], h[:, None] < 4, other=0.0
            ).to(tl.float32)
            k_one = tl.load(K + page_one * KP + d).to(tl.float32)
            v_one = tl.load(V + page_one * VP + d).to(tl.float32)
            short_o = tl.broadcast_to(v_one[None, :], (16, 256))
            short_l = tl.sum(q_one * k_one[None, :], 1) * SCALE
        else:
            n = tl.arange(0, 32)
            page_many = tl.load(T + bid * TS + n // 16, n < length, other=0).to(
                tl.int64
            )
            q_many = tl.load(
                Q + (bid * 4 + h[:, None]) * QR + d[None, :], h[:, None] < 4, other=0.0
            )
            k_many = tl.load(
                K + page_many[None, :] * KP + n[None, :] % 16 * KR + d[:, None],
                n[None, :] < length,
                other=0.0,
            )
            score_many = tl.dot(q_many, k_many) * SCALE
            score_many = tl.where(n[None, :] < length, score_many, float("-inf"))
            maximum_many = tl.max(score_many, 1)
            prob_many = tl.exp(score_many - maximum_many[:, None])
            denominator_many = tl.sum(prob_many, 1)
            v_many = tl.load(
                V + page_many[:, None] * VP + n[:, None] % 16 * VR + d[None, :],
                n[:, None] < length,
                other=0.0,
            )
            short_o = (
                tl.dot(prob_many.to(v_many.dtype), v_many) / denominator_many[:, None]
            )
            short_l = maximum_many + tl.log(denominator_many)
        tl.store(
            O + (bid * 4 + h[:, None]) * OR + d[None, :],
            short_o.to(O.dtype.element_ty),
            h[:, None] < 4,
        )
        tl.store(L + bid * 4 + h, short_l, h < 4)
    else:
        for head in range(4):
            row = bid * 4 + head
            s = tl.arange(0, RS)
            lses = tl.load(PL + s * TOTAL + row, s < S, other=float("-inf"))
            maximum = tl.max(lses, 0)
            maximum = tl.where(maximum == float("-inf"), 0.0, maximum)
            weights = tl.exp(lses - maximum)
            denominator = tl.sum(weights, 0)
            partial = tl.load(
                PO + s[:, None] * TOTAL * 256 + row * 256 + d[None, :],
                s[:, None] < S,
                other=0.0,
            )
            result = tl.sum(partial * weights[:, None], 0) / denominator
            lse = maximum + tl.log(denominator)
            tl.store(O + row * OR + d, result.to(O.dtype.element_ty))
            tl.store(L + row, lse)


@triton.jit(do_not_specialize=["B"])
def _residual_worklist(
    CU,
    WL,
    B,
    R: tl.constexpr,
    UPPER: tl.constexpr,
    RATIO: tl.constexpr,
    BM: tl.constexpr,
    prefill_desc=None,
    MIXED_RESIDUAL: tl.constexpr = False,
):
    if MIXED_RESIDUAL and tl.load(prefill_desc) < 0:
        return
    bid = tl.program_id(0)
    b = tl.arange(0, R)
    start = tl.load(CU + b, b <= B, other=0)
    end = tl.load(CU + b + 1, b < B, other=0)
    tiles = tl.where(b < B, tl.cdiv(tl.maximum(end - start, 0) * RATIO, BM), 0)
    base = tl.sum(tl.where(b < bid, tiles, 0), 0)
    count = tl.sum(tl.where(b == bid, tiles, 0), 0)
    total = tl.sum(tiles, 0)
    row = tl.arange(0, 128)
    for offset in tl.range(0, count, 128):
        task = offset + row
        tl.store(WL + (base + task) * 2, bid, task < count)
        tl.store(WL + (base + task) * 2 + 1, task, task < count)
    if bid == 0:
        for offset in tl.range(total, UPPER, 128):
            task = offset + row
            tl.store(WL + task * 2, -1, task < UPPER)
            tl.store(WL + task * 2 + 1, 0, task < UPPER)


def launch_d256_tn_compact_splitkv(
    params,
    *,
    max_seqlen_q,
    batch_size,
    num_heads,
    total_q,
    num_splits,
    block_m=32,
    block_n=128,
    short_cu=None,
    prefill_desc=None,
):
    """Run packed partials and FP32 merge with a validated private tile."""
    assert (
        (
            (params.block_size, params.h, params.hk)
            in ((32, 8, 1), (32, 16, 2), (16, 4, 1))
        )
        and params.h == num_heads
        and not params.seqlenq_ngroups_swapped
    )
    packed_decode = (
        params.seqlenq_ngroups_swapped
        and max_seqlen_q in (4, 8)
        and (params.h_hk_ratio == 1)
        and (num_heads == 1)
    )
    if params.q_ptr.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Async-TN Split-KV requires BF16 or FP16 Q/K/V")
    page16_short_q = (
        params.block_size == 16
        and (not packed_decode)
        and (num_heads == params.h == params.h_hk_ratio == 4)
        and (params.hk == 1)
        and params.is_cu_seqlens_q
        and params.is_seqused_k
        and (4 < max_seqlen_q <= 132)
        and (batch_size <= 64)
        and (total_q <= max_seqlen_q + batch_size - 1)
    )
    if (
        not params.is_paged
        or params.d != 256
        or (
            not (
                params.block_size == 32
                or (params.block_size == 16 and packed_decode and (max_seqlen_q == 4))
                or page16_short_q
            )
        )
    ):
        raise ValueError(
            "Async-TN Split-KV requires paged D256; page16 requires packed or bounded-short GQA4"
        )
    if not params.is_causal and (not packed_decode) or params.is_local:
        raise ValueError("Async-TN Split-KV only supports causal global attention")
    if params.is_dropout or params.is_alibi or params.is_softcap:
        raise ValueError(
            "Async-TN Split-KV does not support optional attention features"
        )
    if params.cu_seqlens_q_ptr is None and (not packed_decode):
        raise ValueError("Async-TN Split-KV requires varlen Q prefix sums")
    if params.cu_seqlens_k_ptr is None and params.seqused_k_ptr is None:
        raise ValueError("Async-TN Split-KV requires KV lengths")
    split_limit = 128 if packed_decode else 32
    if not 2 <= num_splits <= split_limit:
        raise ValueError(f"Async-TN Split-KV requires 2 to {split_limit} splits")
    if num_heads % params.h_hk_ratio != 0:
        raise ValueError("Async-TN Split-KV received an invalid GQA ratio")
    if (block_m, block_n) != (32, 128) and (
        not (
            (block_m, block_n) == (16, 64)
            and packed_decode
            and (max_seqlen_q == 8)
            and (params.block_size == 32)
            and (49 <= batch_size <= 64)
        )
    ):
        raise ValueError("Unsupported packed-decode tile")
    block_k = 128
    q_tiles = triton.cdiv(max_seqlen_q * params.h_hk_ratio, block_m)
    head_programs = num_heads // params.h_hk_ratio
    original_out = params.o_ptr
    original_lse = params.softmax_lse_ptr
    mixed_residual = prefill_desc is not None
    cu_q = short_cu if mixed_residual else params.cu_seqlens_q_ptr
    out_splits = torch.empty(
        (num_splits, total_q, num_heads, 256),
        dtype=torch.float32,
        device=original_out.device,
    )
    lse_splits = torch.empty(
        (num_splits, num_heads, total_q),
        dtype=torch.float32,
        device=original_out.device,
    )
    grid = (head_programs, batch_size, num_splits * q_tiles)
    adaptive_page16 = packed_decode and max_seqlen_q == 4 and (params.block_size == 16)
    cfg = {
        "COMPACT_WORKLIST": False,
        "PAGE_SIZE": params.block_size,
        "PAGE16_ADAPTIVE_DECODE": adaptive_page16,
        "PACKED_DECODE_Q": max_seqlen_q if packed_decode else 0,
        "SPLIT_KV": True,
        "NUM_SPLITS": num_splits,
        "Q_TILES": q_tiles,
        "GRID_ORDER": 0 if block_n == 64 else 1,
        "REVERSE_Q_TILES": False,
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "BLOCK_K": block_k,
        "QK_BLOCK_K": 64,
        "FAST_CAUSAL_ALIGNED": False,
        "num_warps": 4,
        "num_stages": 4,
        "pipeline": "cpasync",
        "scenario": tn_compile_scenario(
            params.q_ptr,
            params.k_ptr,
            params.v_ptr,
            out_splits,
            lse_splits,
            params.page_table_ptr,
            params.cu_seqlens_q_ptr,
            params.cu_seqlens_k_ptr,
            params.seqused_k_ptr,
        ),
        "pipeline_load_num": -1,
        "inner_stages": (0, 0),
    }
    cfg["TN_SCENARIO"] = cfg["scenario"]
    logger.debug("Running D256 async-TN Split-KV with config: %s", cfg)
    full_rows = (
        not packed_decode
        and max_seqlen_q >= 128
        and (num_heads == params.h_hk_ratio == 8)
        and (params.q_row_stride == 2048)
        and (params.q_head_stride == 256)
        and ("noaddropt" not in cfg["scenario"])
    )
    for region in [1, 2] if full_rows else [0]:
        cfg["SPLIT_REGION"] = region
        cfg["BLOCK_M"] = 64 if region == 1 else block_m
        cfg["Q_TILES"] = triton.cdiv(max_seqlen_q * params.h_hk_ratio, cfg["BLOCK_M"])
        if block_n == 64:
            grid = (num_splits * cfg["Q_TILES"], batch_size, head_programs)
        else:
            grid = (head_programs, batch_size, num_splits * cfg["Q_TILES"])
        upper = triton.next_power_of_2(
            triton.cdiv(total_q * params.h_hk_ratio, cfg["BLOCK_M"]) + batch_size
        )
        work = torch.empty((upper, 2), dtype=torch.int32, device=params.q_ptr.device)
        _residual_worklist[batch_size,](
            cu_q,
            work,
            batch_size,
            triton.next_power_of_2(batch_size + 1),
            upper,
            params.h_hk_ratio,
            cfg["BLOCK_M"],
            prefill_desc=prefill_desc,
            MIXED_RESIDUAL=mixed_residual,
            num_warps=1,
        )
        cfg["COMPACT_WORKLIST"] = True
        cfg["Q_TILES"] = upper
        grid = (head_programs, 1, num_splits * upper)
        partial = flash_varlen_fwd_d256_tn_kernel[grid](
            params.q_ptr,
            params.k_ptr,
            params.v_ptr,
            out_splits,
            lse_splits,
            params.q_row_stride,
            params.k_row_stride,
            params.v_row_stride,
            params.q_head_stride,
            params.k_head_stride,
            params.v_head_stride,
            out_splits.stride(1),
            out_splits.stride(2),
            params.scale_softmax,
            params.scale_softmax_log2,
            cu_q,
            params.cu_seqlens_k_ptr,
            params.seqused_k_ptr,
            params.is_cu_seqlens_k,
            params.is_seqused_k,
            num_heads,
            params.h_hk_ratio,
            total_q,
            params.page_table_ptr,
            params.page_table_batch_stride,
            params.k_page_stride,
            params.v_ptr.stride(0),
            work,
            mixed_prefill_desc=prefill_desc,
            source_cu_q=params.cu_seqlens_q_ptr if mixed_residual else None,
            MIXED_RESIDUAL=mixed_residual,
            **cfg,
        )
    merge = _d256_tn_compact_splitkv_merge_kernel[total_q, num_heads]
    merge(
        original_out,
        original_lse,
        out_splits,
        lse_splits,
        params.o_row_stride,
        params.o_head_stride,
        total_q,
        num_heads,
        256,
        num_splits,
        triton.next_power_of_2(num_splits),
        256,
        prefill_desc=prefill_desc,
        prefill_q=params.seqlen_q if mixed_residual else 0,
        output_total_q=params.total_q,
        MIXED_RESIDUAL=mixed_residual,
        num_warps=4 if num_splits > 32 else 1,
        num_stages=1,
    )
    return partial


@libentry()
@triton.jit(do_not_specialize=["total_q", "prefill_q", "output_total_q"])
def _d256_tn_compact_splitkv_merge_kernel(
    out_ptr,
    lse_ptr,
    out_splits_ptr,
    lse_splits_ptr,
    o_row_stride,
    o_head_stride,
    total_q,
    h: tl.constexpr,
    d: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    MAX_N_SPLITS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    prefill_desc=None,
    prefill_q=0,
    output_total_q=0,
    MIXED_RESIDUAL: tl.constexpr = False,
):
    q_idx = tl.program_id(0)
    output_row = q_idx
    if MIXED_RESIDUAL:
        prefill_start = tl.load(prefill_desc + 1)
        if prefill_start < 0:
            return
        output_row += tl.where(q_idx >= prefill_start, prefill_q, 0)
    else:
        output_total_q = total_q
    head_idx = tl.program_id(1)
    split_idx = tl.arange(0, MAX_N_SPLITS)
    split_mask = split_idx < NUM_SPLITS
    lse_offsets = split_idx * h * total_q + head_idx * total_q + q_idx
    split_lse = tl.load(
        lse_splits_ptr + lse_offsets, mask=split_mask, other=float("-inf")
    )
    split_scale, scale_sum, safe_max_lse, _ = split_lse_weights(
        split_lse, split_mask, True
    )
    has_valid_lse = scale_sum > 0
    safe_scale_sum = tl.where(has_valid_lse, scale_sum, 1.0)
    weights = split_scale / safe_scale_sum
    col = tl.arange(0, BLOCK_K)
    split_out_offsets = (
        split_idx[:, None] * total_q * h * d + (q_idx * h + head_idx) * d + col[None, :]
    )
    split_out = tl.load(
        out_splits_ptr + split_out_offsets,
        mask=split_mask[:, None] & (col[None, :] < d),
        other=0.0,
    )
    out = tl.sum(weights[:, None] * split_out, axis=0)
    out_offsets = output_row * o_row_stride + head_idx * o_head_stride + col
    tl.store(out_ptr + out_offsets, out, mask=col < d)
    merged_lse = tl.where(
        has_valid_lse, tl.log(safe_scale_sum) + safe_max_lse, float("-inf")
    )
    tl.store(lse_ptr + head_idx * output_total_q + output_row, merged_lse)


# W8A8 INT8 decode and speculative decode, including split-KV reduction.
_LOG2E = tl.constexpr(LOG2E)
_LN2 = tl.constexpr(0.6931471805599453)
_SAFE_1X_VSCALE = tl.constexpr(SAFE_1X_PV_VSCALE_LIMIT)
_FAST_KERNEL_CACHE_MAX = 512
_FAST_KERNEL_CACHE: dict[tuple[object, ...], tuple[object, object, object]] = {}
_PAGE_LOG2_MAP = {16: 4, 32: 5, 64: 6}

try:
    _GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
except AttributeError:
    _GET_RAW_STREAM = None

_FLAG_WRITE_LSE = 1
_FLAG_WIN_L, _FLAG_WIN_R, _FLAG_CAP, _FLAG_ALIBI, _FLAG_PAGED = 8, 16, 32, 64, 128

_DEC_KW = {
    "": {"num_warps": 4, "num_stages": 1, "pipeline": "cpasync", "scenario": ""},
    "noaddropt": {
        "num_warps": 4,
        "num_stages": 1,
        "pipeline": "cpasync",
        "scenario": "noaddropt",
    },
}
_SK_KW = {"num_warps": 1, "num_stages": 1}
_MRG_KW = {1: {"num_warps": 1, "num_stages": 1}, 2: {"num_warps": 2, "num_stages": 1}}


@functools.lru_cache(maxsize=1)
def _get_decode_tle_layouts() -> tuple[tuple[object, ...], tuple[object, ...]]:
    """Lazily construct and cache MetaX CommonIR TLE layouts for BM=16 and BM=32."""
    k_sh = make_swizzled_shared_layout(16, 2, 8)
    p_sh = make_swizzled_shared_layout(16, 2, 4)
    pv_4x1 = tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, 1, 16))
    v_lds = make_v_lds_i8(128, 4, 1)
    lay16 = (
        tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, 1, 16)),
        pv_4x1,
        make_qt_copy_layout(128, 16, 4, 1),
        k_sh,
        p_sh,
        v_lds,
    )
    lay32 = (
        tle.gpu.metax.MmaEncoding((2, 0), (2, 2), (1, 1, 16)),
        pv_4x1,
        make_qt_copy_layout(128, 32, 2, 2),
        k_sh,
        p_sh,
        v_lds,
    )
    return lay16, lay32


def _fast_max_el(tensor: torch.Tensor, st: tuple[int, ...]) -> int:
    sh = tensor.shape
    if 0 in sh:
        return 0
    total = 1
    for dim_n, dim_s in zip(sh, st):
        total += (dim_n - 1) * dim_s
    return total


def _fast_launch(
    kernel: object,
    cache_key: tuple[object, ...],
    gx: int,
    gy: int,
    gz: int,
    stream: int,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    allow_fast: bool,
) -> None:
    """Invoke cached CompiledKernel.run directly; cold-compile and cache on miss."""
    if allow_fast:
        cached = _FAST_KERNEL_CACHE.get(cache_key)
        if cached is not None:
            run_fn, func, meta = cached
            run_fn(gx, gy, gz, stream, func, meta, None, None, None, *args)
            return
    grid = (gx, gy, gz) if gz > 1 else (gx, gy)
    if not allow_fast:
        kernel[grid](*args, **kwargs)
        return
    try:
        fn = kernel.fn
    except AttributeError:
        kernel[grid](*args, **kwargs)
        return
    ck = fn[grid](*args, **kwargs)
    try:
        entry = (ck.run, ck.function, ck.packed_metadata)
    except AttributeError:
        return
    if len(_FAST_KERNEL_CACHE) >= _FAST_KERNEL_CACHE_MAX:
        _FAST_KERNEL_CACHE.clear()
    _FAST_KERNEL_CACHE[cache_key] = entry


# ---------------------------------------------------------------------------
# Kernel 1: Ultra-Low-Latency Packed Single-Key Kernel (max_seqlen_k == 1)
# ---------------------------------------------------------------------------


@triton.jit
def _single_key_step(
    Q,
    K,
    V,
    OUT,
    LSE,
    TABLE,
    QS,
    KS,
    VS,
    batch,
    kv_head,
    q_start,
    k_start,
    has_k,
    TOTAL_Q,
    GROUP,
    FLAGS,
    CAP,
    SCALE,
    sq0,
    sq1,
    sk_tok,
    sk_h,
    sk_pg,
    sv_tok,
    sv_h,
    sv_pg,
    so0,
    so1,
    sqs0,
    sqs1,
    sks0,
    sks1,
    svs0,
    svs1,
    stbl,
    GROUP_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Exact single-key (or empty-KV) output copy + optional FP32 LSE."""
    dims = tl.arange(0, HEAD_DIM)
    g_idx = tl.arange(0, GROUP_POW2)
    g_mask = g_idx < GROUP
    q_heads = kv_head * GROUP + g_idx

    if (FLAGS & 128) != 0:
        page = tl.load(TABLE + batch.to(tl.int64) * stbl, has_k, 0).to(tl.int64)
        v_base = page * sv_pg
        k_base = page * sk_pg
    else:
        v_base = k_start.to(tl.int64) * sv_tok
        k_base = k_start.to(tl.int64) * sk_tok

    val = tl.load(V + v_base + kv_head.to(tl.int64) * sv_h + dims, has_k, 0)
    v_sc = tl.load(VS + batch.to(tl.int64) * svs0 + kv_head * svs1, has_k, 0.0)
    res = tl.where(has_k, val.to(tl.float32) * v_sc, 0.0)
    out_row = q_start.to(tl.int64) * so0
    tl.store(
        OUT + out_row + q_heads[:, None].to(tl.int64) * so1 + dims[None, :],
        tl.broadcast_to(res[None, :], (GROUP_POW2, HEAD_DIM)).to(OUT.dtype.element_ty),
        mask=g_mask[:, None],
    )
    if (FLAGS & 1) != 0:
        key = tl.load(K + k_base + kv_head.to(tl.int64) * sk_h + dims, has_k, 0)
        q_row = q_start.to(tl.int64) * sq0
        q_vec = tl.load(
            Q + q_row + q_heads[:, None].to(tl.int64) * sq1 + dims[None, :],
            mask=g_mask[:, None] & has_k,
            other=0,
        )
        q_sc = tl.load(
            QS + batch.to(tl.int64) * sqs0 + q_heads * sqs1,
            mask=g_mask & has_k,
            other=0.0,
        )
        k_sc = tl.load(KS + batch.to(tl.int64) * sks0 + kv_head * sks1, has_k, 0.0)
        dot_s = tl.sum(q_vec.to(tl.int32) * key[None, :].to(tl.int32), axis=1).to(
            tl.float32
        )
        score = dot_s * (q_sc * k_sc * SCALE)
        if (FLAGS & 32) != 0:
            score = CAP * (2.0 / (1.0 + tl.exp(2.0 * (-score / CAP))) - 1.0)
        lse_val = tl.where(has_k, score, float("inf"))
        tl.store(LSE + q_heads.to(tl.int64) * TOTAL_Q + q_start, lse_val, mask=g_mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "B",
        "TOTAL_Q",
        "GROUP",
        "FLAGS",
        "CAP",
        "SCALE",
        "sq0",
        "sq1",
        "sk_tok",
        "sk_h",
        "sk_pg",
        "sv_tok",
        "sv_h",
        "sv_pg",
        "so0",
        "so1",
        "sqs0",
        "sqs1",
        "sks0",
        "sks1",
        "svs0",
        "svs1",
        "stbl",
    ]
)
def int8_decode_single_key_packed_kernel(
    Q,
    K,
    V,
    OUT,
    LSE,
    CUQ,
    KMETA,
    TABLE,
    QS,
    KS,
    VS,
    B,
    TOTAL_Q,
    GROUP,
    FLAGS,
    CAP,
    SCALE,
    sq0,
    sq1,
    sk_tok,
    sk_h,
    sk_pg,
    sv_tok,
    sv_h,
    sv_pg,
    so0,
    so1,
    sqs0,
    sqs1,
    sks0,
    sks1,
    svs0,
    svs1,
    stbl,
    GROUP_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Pack 4 single-key decode requests per 1-warp CTA."""
    pack_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    is_paged = (FLAGS & 128) != 0
    for local_i in tl.static_range(4):
        batch = pack_id * 4 + local_i
        if batch < B:
            q_start = tl.load(CUQ + batch)
            q_end = tl.load(CUQ + batch + 1)
            if q_start < q_end:
                if is_paged:
                    k_start = 0
                    nk = tl.load(KMETA + batch)
                else:
                    k_start = tl.load(KMETA + batch)
                    nk = tl.load(KMETA + batch + 1) - k_start
                _single_key_step(
                    Q,
                    K,
                    V,
                    OUT,
                    LSE,
                    TABLE,
                    QS,
                    KS,
                    VS,
                    batch,
                    kv_head,
                    q_start,
                    k_start,
                    nk > 0,
                    TOTAL_Q,
                    GROUP,
                    FLAGS,
                    CAP,
                    SCALE,
                    sq0,
                    sq1,
                    sk_tok,
                    sk_h,
                    sk_pg,
                    sv_tok,
                    sv_h,
                    sv_pg,
                    so0,
                    so1,
                    sqs0,
                    sqs1,
                    sks0,
                    sks1,
                    svs0,
                    svs1,
                    stbl,
                    GROUP_POW2,
                    HEAD_DIM,
                )


# ---------------------------------------------------------------------------
# Shared Inline Score/Mask, Indexing, V-LDS & Epilogue Helpers
# ---------------------------------------------------------------------------


@triton.jit
def _apply_mods_runtime(scores, slope, m, n, valid, nk, nq, FLAGS, WIN_L, WIN_R, CAP):
    """Apply runtime softcap, ALiBi, and sliding-window masks when HAS_MODS is True."""
    if (FLAGS & 32) != 0:
        scores = CAP * (2.0 / (1.0 + tl.exp(2.0 * (-scores / CAP))) - 1.0)
    if (FLAGS & 64) != 0:
        pos = m + (nk - nq)
        scores = scores - slope[None, :] * tl.abs(pos[None, :] - n[:, None]).to(
            tl.float32
        )
    if (FLAGS & 96) != 0:
        scores = scores * _LOG2E
    scores = tl.where(valid[:, None], scores, -float("inf"))
    if (FLAGS & 24) != 0:
        pos_w = m + (nk - nq)
        w_ok = tl.broadcast_to(valid[:, None], scores.shape)
        if (FLAGS & 8) != 0:
            w_ok = w_ok & (n[:, None] >= pos_w[None, :] - WIN_L)
        if (FLAGS & 16) != 0:
            w_ok = w_ok & (n[:, None] <= pos_w[None, :] + WIN_R)
        scores = tl.where(w_ok, scores, -float("inf"))
    return scores


@triton.jit
def _apply_scores_mask(
    qk,
    qs_eff,
    ks,
    slope,
    m,
    n,
    nk,
    nq,
    page_idx,
    q_tile_start,
    FLAGS,
    WIN_L,
    WIN_R,
    CAP,
    HAS_CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
    KV_BCAST: tl.constexpr,
):
    """Apply scaling, optional softcap/alibi, and length/causal/window masks."""
    if KV_BCAST:
        scores = qk.to(tl.float32) * qs_eff[None, :]
    else:
        scores = qk.to(tl.float32) * (qs_eff * ks)[None, :]
    valid = n < nk
    if HAS_MODS:
        scores = _apply_mods_runtime(
            scores, slope, m, n, valid, nk, nq, FLAGS, WIN_L, WIN_R, CAP
        )
    else:
        scores = tl.where(valid[:, None], scores, -float("inf"))
    if HAS_CAUSAL:
        if page_idx * 64 + 64 > nk - nq + q_tile_start + 1:
            scores = tl.where(
                n[:, None] <= (m[None, :] + nk - nq), scores, -float("inf")
            )
    return scores


@triton.jit
def _narrow_range(
    seg_begin,
    seg_end,
    q_tile_start,
    nq,
    nk,
    q_per_tile,
    FLAGS,
    WIN_L,
    WIN_R,
    HAS_CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
):
    """Clamp active 64-token page range using causal and sliding-window bounds."""
    if HAS_CAUSAL:
        max_k = tl.minimum(nk, nk - nq + tl.minimum(q_tile_start + q_per_tile, nq))
        seg_end = tl.minimum(seg_end, tl.cdiv(tl.maximum(max_k, 0), 64))
    if HAS_MODS:
        if (FLAGS & 8) != 0:
            lo_k = tl.maximum(0, nk - nq + q_tile_start - WIN_L)
            seg_begin = tl.maximum(seg_begin, lo_k // 64)
        if (FLAGS & 16) != 0:
            q_hi = tl.minimum(q_tile_start + q_per_tile, nq) - 1
            hi_k = tl.minimum(nk, nk - nq + q_hi + WIN_R + 1)
            seg_end = tl.minimum(seg_end, tl.cdiv(tl.maximum(hi_k, 0), 64))
    return seg_begin, tl.maximum(seg_begin, seg_end)


@triton.jit
def _kv_row_offsets(
    tbl_base,
    k_start,
    n,
    valid,
    sk_tok,
    sk_pg,
    sv_tok,
    sv_pg,
    PAGE_RT,
    PAGE_LOG2: tl.constexpr,
    SAME_KV: tl.constexpr,
    I32_KV: tl.constexpr,
):
    """Compute per-token row offsets in K and V caches (PAGE_LOG2 == -2 -> contiguous)."""
    if PAGE_LOG2 >= -1:
        if PAGE_LOG2 >= 0:
            pg = tl.load(tbl_base + (n >> PAGE_LOG2), mask=valid, other=0)
            rem = n & ((1 << PAGE_LOG2) - 1)
        else:
            pg = tl.load(tbl_base + n // PAGE_RT, mask=valid, other=0)
            rem = n % PAGE_RT
        pg_i = pg if I32_KV else pg.to(tl.int64)
        k_row = pg_i * sk_pg + rem * sk_tok
        v_row = k_row if SAME_KV else (pg_i * sv_pg + rem * sv_tok)
    else:
        k_pos = (k_start + n) if I32_KV else (k_start + n).to(tl.int64)
        k_row = k_pos * sk_tok
        v_row = k_row if SAME_KV else (k_pos * sv_tok)
    return k_row, v_row


@triton.jit
def _load_v_lds(v_sm, V_LDS: tl.constexpr, PV_OP_A: tl.constexpr):
    """Load V tile via MetaX 128-bit V_LDS_I8 register-permute layout."""
    return tle.gpu.set_layout(
        tle.gpu.set_layout(v_sm.load(), V_LDS)
        .reshape(64, 4, 16, 2)
        .permute(3, 1, 2, 0)
        .reshape(128, 64),
        PV_OP_A,
    )


@triton.jit
def _hi_prec_pv_add(
    acc0,
    acc1,
    probs,
    inv_ps,
    q_hi,
    eff_scale,
    p_sm,
    v_sm0,
    v_sm1,
    BM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PV_MMA: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Reload V from SMEM and add residual 7-bit INT8 PV dot (14-bit accuracy)."""
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    rem_p = probs * inv_ps[None, :] - q_hi.to(tl.float32)
    q_lo = tl.minimum(tl.maximum(tl.floor(rem_p * 127.0 + 0.5), -127.0), 127.0).to(
        tl.int8
    )
    tle.gpu.metax.barrier_shared()
    p_sm.store(tl.trans(q_lo))
    tle.gpu.metax.barrier_shared()
    pt_lo = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
    lo_sc = eff_scale[None, :] * (1.0 / 127.0)
    vt0_lo = _load_v_lds(v_sm0, V_LDS, PV_OP_A)
    acc0 = (
        acc0
        + tle.gpu.set_layout(
            tl.dot(vt0_lo, pt_lo, tl.zeros((128, BM), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        ).to(tl.float32)
        * lo_sc
    )
    if HEAD_DIM == 256:
        vt1_lo = _load_v_lds(v_sm1, V_LDS, PV_OP_A)
        acc1 = (
            acc1
            + tle.gpu.set_layout(
                tl.dot(
                    vt1_lo, pt_lo, tl.zeros((128, BM), tl.int32), out_dtype=tl.int32
                ),
                PV_MMA,
            ).to(tl.float32)
            * lo_sc
        )
    return acc0, acc1


@triton.jit
def _decode_body_3cta(
    K,
    V,
    KS,
    VS,
    TABLE,
    PlanFlags,
    qt0,
    qt1,
    qs_scaled,
    slope,
    m,
    batch,
    kv_head,
    k_start,
    nq,
    nk,
    seg_begin,
    seg_end,
    q_tile_start,
    sk_tok,
    sk_h,
    sk_pg,
    sv_tok,
    sv_h,
    sv_pg,
    sks0,
    sks1,
    sks2,
    svs0,
    svs1,
    svs2,
    stbl,
    PAGE_RT,
    FLAGS,
    WIN_L,
    WIN_R,
    CAP,
    HEAD_DIM: tl.constexpr,
    BM: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    SAME_KV: tl.constexpr,
    I32_KV: tl.constexpr,
    KV_BCAST: tl.constexpr,
    USE_IGLP: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
    GUARD_MODE: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """16 KB (D=128) or 18 KB K/V-aliased (D=256) pure CommonIR TLE loop; zero spills.

    GUARD_MODE: 0 = 1x PV with PlanFlags guard, 1 = 2x PV fallback, 2 = inline 2x guard.
    """
    d128 = tl.arange(0, 128)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)

    acc0 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), PV_MMA)
    den_acc = tle.gpu.set_layout(tl.zeros((64, BM), tl.float32), QK_MMA)
    rmax = tl.full((BM,), -float("inf"), tl.float32)

    tbl_base = TABLE + batch.to(tl.int64) * stbl if PAGE_LOG2 >= -1 else TABLE
    k_head_ptr = K + kv_head.to(tl.int64) * sk_h
    v_head_ptr = V + kv_head.to(tl.int64) * sv_h
    ks_base = KS + batch.to(tl.int64) * sks0 + kv_head * sks1
    vs_base = VS + batch.to(tl.int64) * svs0 + kv_head * svs1
    has_seg = seg_begin < seg_end
    qs_eff = (
        qs_scaled * tl.load(ks_base, mask=has_seg, other=0.0) if KV_BCAST else qs_scaled
    )
    vs_const = tl.load(vs_base, mask=has_seg, other=0.0) if KV_BCAST else 0.0

    need_hi = (
        has_seg & (~(tl.abs(vs_const) <= _SAFE_1X_VSCALE))
        if (GUARD_MODE == 0 and KV_BCAST)
        else tl.full((), False, tl.int1)
    )
    eff_end = tl.where(need_hi, seg_begin, seg_end)

    for page_idx in range(seg_begin, eff_end):
        k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        if HEAD_DIM == 256:
            k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        else:
            v_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)

        n = page_idx * 64 + tokens
        valid = n < nk
        k_row, v_row = _kv_row_offsets(
            tbl_base,
            k_start,
            n,
            valid,
            sk_tok,
            sk_pg,
            sv_tok,
            sv_pg,
            PAGE_RT,
            PAGE_LOG2,
            SAME_KV,
            I32_KV,
        )

        tle.gpu.copy(
            k_head_ptr + k_row[:, None] + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        if HEAD_DIM == 256:
            tle.gpu.copy(
                k_head_ptr + k_row[:, None] + 128 + d128[None, :],
                k_sm1,
                (64, 128),
                mask=valid[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()
        else:
            tle.gpu.copy(
                v_head_ptr + v_row[:, None] + d128[None, :],
                v_sm0,
                (64, 128),
                mask=valid[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()

        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt0,
                tl.zeros((64, BM), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        if HEAD_DIM == 256:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                    qt1,
                    qk,
                    out_dtype=tl.int32,
                ),
                QK_MMA,
            )
            tle.gpu.metax.barrier_shared()
            v_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
            v_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
            tle.gpu.copy(
                v_head_ptr + v_row[:, None] + d128[None, :],
                v_sm0,
                (64, 128),
                mask=valid[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()
            tle.gpu.copy(
                v_head_ptr + v_row[:, None] + 128 + d128[None, :],
                v_sm1,
                (64, 128),
                mask=valid[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()
        else:
            v_sm1 = v_sm0

        ks = 1.0 if KV_BCAST else tl.load(ks_base + (page_idx >> 1) * sks2)
        scores = _apply_scores_mask(
            qk,
            qs_eff,
            ks,
            slope,
            m,
            n,
            nk,
            nq,
            page_idx,
            q_tile_start,
            FLAGS,
            WIN_L,
            WIN_R,
            CAP,
            HAS_CAUSAL,
            HAS_MODS,
            KV_BCAST,
        )
        pmax = tl.max(scores, axis=0)
        nmax = tl.maximum(rmax, pmax)
        safe = tl.where(nmax == -float("inf"), 0.0, nmax)
        probs = tl.exp2(scores - safe[None, :])
        alpha = tl.exp2(rmax - safe)
        den_acc = den_acc * alpha[None, :] + probs
        rmax = nmax
        pscale = tl.maximum(tl.max(probs, axis=0) * (1.0 / 127.0), 1e-30)
        inv_ps = 1.0 / pscale
        q_hi = tl.minimum(probs * inv_ps[None, :] + 0.5, 127.0).to(tl.int8)
        vs = vs_const if KV_BCAST else tl.load(vs_base + (page_idx >> 1) * svs2)
        if GUARD_MODE == 0 and (not KV_BCAST):
            need_hi = need_hi | (~(tl.abs(vs) <= _SAFE_1X_VSCALE))
        eff_scale = pscale if KV_BCAST else (pscale * vs)

        if HEAD_DIM == 128:
            tle.gpu.metax.barrier_shared()
        p_sm = tle.gpu.alloc((BM, 64), tl.int8, layout=P_SHARED)
        p_sm.store(tl.trans(q_hi))
        tle.gpu.async_wait_group(1 if HEAD_DIM == 256 else 0)
        tle.gpu.metax.barrier_shared()
        pt = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
        vt0 = _load_v_lds(v_sm0, V_LDS, PV_OP_A)
        if USE_IGLP and GUARD_MODE != 1:
            tle.gpu.metax.iglp(0)
        acc0 = (
            acc0 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt0, pt, tl.zeros((128, BM), tl.int32), out_dtype=tl.int32),
                PV_MMA,
            ).to(tl.float32)
            * eff_scale[None, :]
        )
        if HEAD_DIM == 256:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            vt1 = _load_v_lds(v_sm1, V_LDS, PV_OP_A)
            if USE_IGLP and GUARD_MODE != 1:
                tle.gpu.metax.iglp(0)
            acc1 = (
                acc1 * alpha[None, :]
                + tle.gpu.set_layout(
                    tl.dot(vt1, pt, tl.zeros((128, BM), tl.int32), out_dtype=tl.int32),
                    PV_MMA,
                ).to(tl.float32)
                * eff_scale[None, :]
            )
        if GUARD_MODE == 2:
            if ~(tl.abs(vs) <= _SAFE_1X_VSCALE):
                acc0, acc1 = _hi_prec_pv_add(
                    acc0,
                    acc1,
                    probs,
                    inv_ps,
                    q_hi,
                    eff_scale,
                    p_sm,
                    v_sm0,
                    v_sm1,
                    BM,
                    HEAD_DIM,
                    PV_MMA,
                    V_LDS,
                )
        elif GUARD_MODE == 1:
            acc0, acc1 = _hi_prec_pv_add(
                acc0,
                acc1,
                probs,
                inv_ps,
                q_hi,
                eff_scale,
                p_sm,
                v_sm0,
                v_sm1,
                BM,
                HEAD_DIM,
                PV_MMA,
                V_LDS,
            )
        tle.gpu.metax.barrier_shared()

    if GUARD_MODE == 0:
        if need_hi:
            tl.store(PlanFlags + 1, 1)
    if KV_BCAST:
        acc0 = acc0 * vs_const
        if HEAD_DIM == 256:
            acc1 = acc1 * vs_const
    return acc0, acc1, rmax, tl.sum(den_acc, axis=0)


# ---------------------------------------------------------------------------
# Kernel 2: Zero-Plan Fixed-Split Pure-TLE Decode & Spec-Decode Kernel
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(
    do_not_specialize=[
        "B",
        "TOTAL_Q",
        "S",
        "GROUP_QT",
        "FLAGS",
        "SCALE",
        "sqs0",
        "sqs1",
        "sks0",
        "sks1",
        "sks2",
        "svs0",
        "svs1",
        "svs2",
        "stbl",
        "salibi",
        "PAGE_RT",
        "WIN_L",
        "WIN_R",
        "CAP",
    ]
)
def int8_tle_decode_kernel(
    Q,
    K,
    V,
    OUT,
    LSE,
    CUQ,
    KMETA,
    TABLE,
    QS,
    KS,
    VS,
    ALIBI,
    PlanFlags,
    Partial,
    SplitStats,
    B,
    TOTAL_Q,
    S,
    GROUP_QT,
    FLAGS,
    SCALE,
    sq0,
    sq1,
    sk_tok,
    sk_h,
    sk_pg,
    sv_tok,
    sv_h,
    sv_pg,
    so0,
    so1,
    sqs0,
    sqs1,
    sks0,
    sks1,
    sks2,
    svs0,
    svs1,
    svs2,
    stbl,
    salibi,
    PAGE_RT,
    WIN_L,
    WIN_R,
    CAP,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BM: tl.constexpr,
    SINGLE_QT: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    SAME_KV: tl.constexpr,
    I32_KV: tl.constexpr,
    KV_BCAST: tl.constexpr,
    USE_IGLP: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
    HAS_SPLIT: tl.constexpr,
    GUARD_MODE: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Zero-plan fixed-split pure-TLE decode kernel with direct S==1 fast epilogue."""
    if GUARD_MODE == 1:
        if tl.load(PlanFlags + 1) == 0:
            return

    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    unit_id = tl.program_id(0)
    batch = tl.program_id(1)
    split_id = tl.program_id(2)
    if SINGLE_QT:
        kv_head = unit_id
        q_tile_start = 0
        q_per_tile = (GROUP_QT >> 8) & 255
    else:
        q_per_tile = (GROUP_QT >> 8) & 255
        q_tiles = GROUP_QT >> 16
        kv_head = unit_id // q_tiles
        q_tile_start = (unit_id % q_tiles) * q_per_tile

    q_start = tl.load(CUQ + batch)
    nq = tl.load(CUQ + batch + 1) - q_start
    if q_tile_start >= nq:
        return

    if PAGE_LOG2 >= -1:
        k_start = 0
        nk = tl.maximum(tl.load(KMETA + batch), 0)
    else:
        k_start = tl.load(KMETA + batch)
        nk = tl.maximum(tl.load(KMETA + batch + 1) - k_start, 0)

    pages = tl.cdiv(nk, 64)
    eff_s = tl.minimum(S, pages) if HAS_SPLIT else 1
    if nk == 0:
        if HAS_SPLIT and split_id > 0:
            return
    elif HAS_SPLIT and split_id >= eff_s:
        return

    d128 = tl.arange(0, 128)
    rows = tl.arange(0, BM)
    m = q_tile_start + rows // GROUP
    h = kv_head * GROUP + (rows % GROUP)
    row_valid = m < nq

    if nk == 0:
        out_col = (q_start + m).to(tl.int64) * so0 + h.to(tl.int64) * so1
        z0 = tl.zeros((128, BM), dtype=OUT.dtype.element_ty)
        tl.store(OUT + out_col[None, :] + d128[:, None], z0, mask=row_valid[None, :])
        if HEAD_DIM == 256:
            tl.store(
                OUT + out_col[None, :] + 128 + d128[:, None],
                z0,
                mask=row_valid[None, :],
            )
        if (FLAGS & 1) != 0:
            inf_v = tl.full((BM,), float("inf"), tl.float32)
            tl.store(
                LSE + h.to(tl.int64) * TOTAL_Q + (q_start + m), inf_v, mask=row_valid
            )
        return

    if HAS_SPLIT:
        seg_begin_raw = (pages * split_id) // eff_s
        seg_end_raw = (pages * (split_id + 1)) // eff_s
    else:
        seg_begin_raw = 0
        seg_end_raw = pages
    seg_begin, seg_end = _narrow_range(
        seg_begin_raw,
        seg_end_raw,
        q_tile_start,
        nq,
        nk,
        q_per_tile,
        FLAGS,
        WIN_L,
        WIN_R,
        HAS_CAUSAL,
        HAS_MODS,
    )

    sm = tl.where(row_valid, m, q_tile_start)
    sh = tl.where(row_valid, h, kv_head * GROUP)
    q_row_off = (q_start + sm).to(tl.int64) * sq0 + sh.to(tl.int64) * sq1
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(Q + q_row_off[None, :] + d128[:, None], QT_COPY)),
        QK_OP_B,
    )
    qt1 = (
        tle.gpu.set_layout(
            tl.load(
                tle.gpu.set_layout(
                    Q + q_row_off[None, :] + 128 + d128[:, None], QT_COPY
                )
            ),
            QK_OP_B,
        )
        if HEAD_DIM == 256
        else qt0
    )
    qs = tl.load(
        QS + batch.to(tl.int64) * sqs0 + sh * sqs1,
        mask=row_valid,
        other=0.0,
    )
    if HAS_MODS:
        qs_scaled = tl.where((FLAGS & 96) != 0, qs * SCALE, qs * (SCALE * _LOG2E))
        if (FLAGS & 64) != 0:
            slope = tl.load(
                ALIBI + batch.to(tl.int64) * salibi + sh,
                mask=row_valid,
                other=0.0,
            )
        else:
            slope = tl.zeros((BM,), tl.float32)
    else:
        qs_scaled = qs * (SCALE * _LOG2E)
        slope = tl.zeros((BM,), tl.float32)

    acc0, acc1, rmax, rden = _decode_body_3cta(
        K,
        V,
        KS,
        VS,
        TABLE,
        PlanFlags,
        qt0,
        qt1,
        qs_scaled,
        slope,
        m,
        batch,
        kv_head,
        k_start,
        nq,
        nk,
        seg_begin,
        seg_end,
        q_tile_start,
        sk_tok,
        sk_h,
        sk_pg,
        sv_tok,
        sv_h,
        sv_pg,
        sks0,
        sks1,
        sks2,
        svs0,
        svs1,
        svs2,
        stbl,
        PAGE_RT,
        FLAGS,
        WIN_L,
        WIN_R,
        CAP,
        HEAD_DIM,
        BM,
        PAGE_LOG2,
        SAME_KV,
        I32_KV,
        KV_BCAST,
        USE_IGLP,
        HAS_CAUSAL,
        HAS_MODS,
        GUARD_MODE,
        QK_MMA,
        PV_MMA,
        K_SHARED,
        P_SHARED,
        V_LDS,
    )

    e_rows = tl.arange(0, BM)
    e_m = q_tile_start + e_rows // GROUP
    e_valid = e_m < nq
    if (not HAS_SPLIT) or (eff_s == 1):
        e_h = kv_head * GROUP + (e_rows % GROUP)
        inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
        out_col = (q_start + e_m).to(tl.int64) * so0 + e_h.to(tl.int64) * so1
        out0 = (
            (acc0 * inv_den[None, :])
            .to(OUT.dtype.element_ty)
            .reshape(2, 4, 16, BM)
            .permute(1, 2, 0, 3)
            .reshape(128, BM)
        )
        tl.store(OUT + out_col[None, :] + d128[:, None], out0, mask=e_valid[None, :])
        if HEAD_DIM == 256:
            out1 = (
                (acc1 * inv_den[None, :])
                .to(OUT.dtype.element_ty)
                .reshape(2, 4, 16, BM)
                .permute(1, 2, 0, 3)
                .reshape(128, BM)
            )
            tl.store(
                OUT + out_col[None, :] + 128 + d128[:, None],
                out1,
                mask=e_valid[None, :],
            )
        if (FLAGS & 1) != 0:
            lse_val = tl.where(rden > 0.0, rmax * _LN2 + tl.log(rden), float("inf"))
            tl.store(
                LSE + e_h.to(tl.int64) * TOTAL_Q + (q_start + e_m),
                lse_val,
                mask=e_valid,
            )
    else:
        g_slot = (
            tl.program_id(0).to(tl.int64) * B.to(tl.int64)
            + tl.program_id(1).to(tl.int64)
        ) * S.to(tl.int64) + tl.program_id(2).to(tl.int64)
        p_base = (g_slot * BM + e_rows[None, :]) * HEAD_DIM
        p0 = acc0.reshape(2, 4, 16, BM).permute(1, 2, 0, 3).reshape(128, BM)
        tl.store(Partial + p_base + d128[:, None], p0, mask=e_valid[None, :])
        if HEAD_DIM == 256:
            p1 = acc1.reshape(2, 4, 16, BM).permute(1, 2, 0, 3).reshape(128, BM)
            tl.store(Partial + p_base + 128 + d128[:, None], p1, mask=e_valid[None, :])
        st_base = g_slot * 2 * BM + e_rows
        tl.store(SplitStats + st_base, rmax, mask=e_valid)
        tl.store(SplitStats + st_base + BM, rden, mask=e_valid)


# ---------------------------------------------------------------------------
# Kernel 3: Zero-Spill Vectorized 2D Fixed-Split Merge Kernel
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(
    do_not_specialize=[
        "B",
        "GRID_B",
        "TOTAL_Q",
        "S",
        "NUM_HEADS",
        "GROUP_QT",
        "FLAGS",
    ]
)
def merge_int8_decode_split_kernel(
    Partial,
    SplitStats,
    CUQ,
    KMETA,
    OUT,
    LSE,
    B,
    GRID_B,
    TOTAL_Q,
    S,
    NUM_HEADS,
    GROUP_QT,
    FLAGS,
    so0,
    so1,
    HEAD_DIM: tl.constexpr,
    BM: tl.constexpr,
    DTILE: tl.constexpr,
    P_BLK: tl.constexpr,
):
    """Vectorized 2D split-KV merge (skips single-split and empty rows directly)."""
    b0 = tl.program_id(0)
    task = tl.program_id(1)
    d_chunks: tl.constexpr = HEAD_DIM // DTILE
    d_idx = task % d_chunks
    row_task = task // d_chunks
    head = row_task % NUM_HEADS
    q_local = row_task // NUM_HEADS

    group = GROUP_QT & 255
    q_per_tile = (GROUP_QT >> 8) & 255
    q_tiles = GROUP_QT >> 16
    is_paged = (FLAGS & 128) != 0
    write_lse = (FLAGS & 1) != 0

    kv_head = head // group
    g_local = head % group
    q_tile = q_local // q_per_tile
    unit_id = kv_head * q_tiles + q_tile
    m_row = (q_local % q_per_tile) * group + g_local
    d_offs = d_idx * DTILE + tl.arange(0, DTILE)
    p_offs = tl.arange(0, P_BLK)

    batch = b0
    while batch < B:
        if is_paged:
            nk = tl.maximum(tl.load(KMETA + batch), 0)
        else:
            nk = tl.maximum(tl.load(KMETA + batch + 1) - tl.load(KMETA + batch), 0)
        eff_s = tl.minimum(S, tl.cdiv(nk, 64))
        if eff_s > 1:
            q_start = tl.load(CUQ + batch)
            nq = tl.load(CUQ + batch + 1) - q_start
            if q_local < nq:
                g_base = (
                    unit_id.to(tl.int64) * B.to(tl.int64) + batch.to(tl.int64)
                ) * S.to(tl.int64)
                m_acc = tl.full((), -float("inf"), tl.float32)
                d_acc = tl.zeros((), tl.float32)
                o_acc = tl.zeros((DTILE,), tl.float32)
                for s_base in range(0, eff_s, P_BLK):
                    s_idx = s_base + p_offs
                    s_mask = s_idx < eff_s
                    g_slots = g_base + s_idx.to(tl.int64)
                    st_base = g_slots * 2 * BM + m_row
                    sm = tl.load(SplitStats + st_base, mask=s_mask, other=-float("inf"))
                    sd = tl.load(SplitStats + st_base + BM, mask=s_mask, other=0.0)
                    s_act = s_mask & (sd > 0.0)
                    sm = tl.where(s_act, sm, -float("inf"))
                    cmax = tl.max(sm, axis=0)
                    nmax = tl.maximum(m_acc, cmax)
                    safe = tl.where(nmax == -float("inf"), 0.0, nmax)
                    a_old = tl.where(m_acc == -float("inf"), 0.0, tl.exp2(m_acc - safe))
                    a_vec = tl.where(s_act, tl.exp2(sm - safe), 0.0)
                    p_ptrs = (
                        Partial
                        + (g_slots[:, None] * BM + m_row) * HEAD_DIM
                        + d_offs[None, :]
                    )
                    pv = tl.load(p_ptrs, mask=s_act[:, None], other=0.0)
                    o_acc = o_acc * a_old + tl.sum(pv * a_vec[:, None], axis=0)
                    d_acc = d_acc * a_old + tl.sum(sd * a_vec, axis=0)
                    m_acc = nmax
                inv_d = 1.0 / tl.where(d_acc > 0.0, d_acc, 1.0)
                out_row = (q_start + q_local).to(tl.int64) * so0 + head.to(
                    tl.int64
                ) * so1
                tl.store(
                    OUT + out_row + d_offs, (o_acc * inv_d).to(OUT.dtype.element_ty)
                )
                if write_lse and d_idx == 0:
                    lse_v = tl.where(
                        d_acc > 0.0, m_acc * _LN2 + tl.log(d_acc), float("inf")
                    )
                    tl.store(
                        LSE + head.to(tl.int64) * TOTAL_Q + (q_start + q_local), lse_v
                    )
        batch += GRID_B


# ---------------------------------------------------------------------------
# Host Dispatch & Shape Planner (Zero Host Sync, CUDA Graph Safe)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=512)
def _build_shape_plan(
    num_sms: int,
    batch: int,
    num_heads: int,
    num_heads_k: int,
    head_dim: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_splits: int,
) -> Optional[tuple[object, ...]]:
    group = num_heads // num_heads_k
    folded = max_seqlen_q * group
    if folded <= 16:
        bm, q_per_tile, q_tiles = 16, max_seqlen_q, 1
    elif (
        head_dim == 256 and batch * num_heads_k <= 8 and group <= 16 and 16 % group == 0
    ):
        q_per_tile = 16 // group
        bm, q_tiles = 16, triton.cdiv(max_seqlen_q, q_per_tile)
    elif folded <= 32:
        bm, q_per_tile, q_tiles = 32, max_seqlen_q, 1
    elif group <= 32 and 32 % group == 0:
        q_per_tile = 32 // group
        bm, q_tiles = 32, triton.cdiv(max_seqlen_q, q_per_tile)
    elif group <= 16 and 16 % group == 0:
        q_per_tile = 16 // group
        bm, q_tiles = 16, triton.cdiv(max_seqlen_q, q_per_tile)
    else:
        return None

    num_units = num_heads_k * q_tiles
    group_qt = group | (q_per_tile << 8) | (q_tiles << 16)
    # Inline 2x PV guard eliminates the 2nd decode kernel launch on D=256 BM=16
    # (1-wave 2 CTAs/AP, zero spills) and short-KV D=128 shapes; D=128 medium/long
    # shapes and D=256 BM=32 use d1/d2 to preserve 4 CTAs/AP and zero spills.
    if head_dim == 256:
        inline_guard = bm == 16
    else:
        inline_guard = (max_seqlen_k <= 64) or (
            max_seqlen_k <= 1024
            and (
                batch * num_units <= 64
                or (max_seqlen_q >= 2 and batch * num_units <= 128)
            )
        )
    max_pages = max(1, triton.cdiv(max_seqlen_k, 64))
    if num_splits == 1 or max_pages <= 1:
        splits = 1
    elif head_dim == 256:
        if num_units * batch >= 72:
            splits = 1
        else:
            split_cap = 64 if q_tiles > 1 else 104
            splits = min(
                split_cap, max_pages, max(1, (2 * num_sms) // (num_units * batch))
            )
    elif inline_guard:
        splits = min(104, max_pages, max(1, (2 * num_sms) // (num_units * batch)))
    else:
        wave_ctas = (4 if bm == 16 else 3) * num_sms
        splits = min(156, max_pages, max(1, wave_ctas // (num_units * batch)))

    total_slots = num_units * batch * splits
    if splits > 1:
        ws_specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] = (
            ((4,), torch.int32),
            ((total_slots, bm, head_dim), torch.float32),
            ((total_slots, 2, bm), torch.float32),
        )
    elif not inline_guard:
        ws_specs = (((4,), torch.int32),)
    else:
        ws_specs = ()

    total_out_rows = batch * max_seqlen_q * num_heads
    if total_out_rows <= 64:
        dtile, p_blk, merge_warps = 32, 32, 2
    else:
        dtile, p_blk, merge_warps = head_dim, 4, 1
    tasks_per_batch = max_seqlen_q * num_heads * (head_dim // dtile)
    grid_b = min(batch, max(1, 2048 // max(1, tasks_per_batch)))
    return (
        bm,
        q_tiles == 1,
        group_qt,
        num_units,
        inline_guard,
        splits,
        ws_specs,
        dtile,
        p_blk,
        merge_warps,
        tasks_per_batch,
        grid_b,
    )


def _align_bits(tensors: tuple[torch.Tensor, ...]) -> int:
    bits = 0
    for idx, t in enumerate(tensors):
        if (t.data_ptr() & 15) == 0:
            bits |= 1 << idx
    return bits


def _i64_bits(values: tuple[int, ...]) -> int:
    bits = 0
    for idx, val in enumerate(values):
        if val > 0x7FFFFFFF or val < -0x80000000:
            bits |= 1 << idx
    return bits


def _kv_bounds_and_scenario(
    q: torch.Tensor,
    q_s: tuple[int, ...],
    k: torch.Tensor,
    k_s: tuple[int, ...],
    v: torch.Tensor,
    v_s: tuple[int, ...],
    out: torch.Tensor,
    o_s: tuple[int, ...],
    lse_real: Optional[torch.Tensor],
    tbl_real: Optional[torch.Tensor],
) -> tuple[bool, str]:
    if (
        k.is_contiguous()
        and v.is_contiguous()
        and q.is_contiguous()
        and out.is_contiguous()
        and k.numel() < 0x80000000
        and v.numel() < 0x80000000
        and q.numel() < 0x80000000
        and out.numel() < 0x40000000
        and (
            lse_real is None
            or (lse_real.is_contiguous() and lse_real.numel() < 0x40000000)
        )
        and (
            tbl_real is None
            or (tbl_real.is_contiguous() and tbl_real.numel() < 0x40000000)
        )
    ):
        return True, ""
    k_max = _fast_max_el(k, k_s)
    v_max = _fast_max_el(v, v_s)
    q_max = _fast_max_el(q, q_s)
    o_max = _fast_max_el(out, o_s)
    if k_max < 0 or v_max < 0 or q_max < 0 or o_max < 0:
        sc = cpasync_scenario(k, v, q, out, lse_real, tbl_real, base="")
        return sc == "", sc
    i32_kv = k_max < (1 << 31) and v_max < (1 << 31)
    if k_max > (1 << 32) or v_max > (1 << 32) or q_max > (1 << 32) or o_max > (1 << 31):
        return i32_kv, "noaddropt"
    if lse_real is not None and _fast_max_el(lse_real, lse_real.stride()) > (1 << 30):
        return i32_kv, "noaddropt"
    if tbl_real is not None and _fast_max_el(tbl_real, tbl_real.stride()) > (1 << 30):
        return i32_kv, "noaddropt"
    return i32_kv, ""


def launch_int8_tle_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: Optional[torch.Tensor],
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    batch: int,
    total_q: int,
    num_heads: int,
    num_heads_k: int,
    head_dim: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    window_left: int,
    window_right: int,
    softcap: float,
    return_softmax_lse: bool,
    num_splits: int,
) -> bool:
    """Launch MetaX C550 pure-TLE W8A8 INT8 decode / speculative-decode kernels."""
    if (
        head_dim not in (128, 256)
        or max_seqlen_q <= 0
        or max_seqlen_q > 16
        or batch <= 0
        or batch > 4096
        or total_q <= 0
        or not common.has_metax_commonir_tle()
    ):
        return False

    group = num_heads // num_heads_k
    dev_idx = q.get_device()
    if dev_idx < 0:
        dev_idx = torch.cuda.current_device()
    num_sms = get_num_sms(dev_idx)
    paged = block_table is not None
    kmeta = seqused_k if paged else cu_seqlens_k
    tbl_arg = block_table if paged else cu_seqlens_q
    lse_arg = lse if return_softmax_lse else q_descale
    allow_fast = fast_launch_allowed()
    stream = (
        _GET_RAW_STREAM(dev_idx)
        if _GET_RAW_STREAM is not None
        else torch.cuda.current_stream(dev_idx).cuda_stream
    )

    q_s, k_s, v_s, o_s = q.stride(), k.stride(), v.stride(), out.stride()
    sq0, sq1 = q_s[0], q_s[1]
    sk_tok, sk_h, sk_pg = k_s[-3], k_s[-2], k_s[0] if paged else 0
    sv_tok, sv_h, sv_pg = v_s[-3], v_s[-2], v_s[0] if paged else 0
    so0, so1 = o_s[0], o_s[1]

    qs_sh, qs_st = q_descale.shape, q_descale.stride()
    ks_sh, ks_st = k_descale.shape, k_descale.stride()
    vs_sh, vs_st = v_descale.shape, v_descale.stride()
    sqs0 = 0 if qs_sh[0] == 1 else qs_st[0]
    sqs1 = 0 if qs_sh[1] == 1 else qs_st[1]
    sks0 = 0 if ks_sh[0] == 1 else ks_st[0]
    sks1 = 0 if ks_sh[1] == 1 else ks_st[1]
    sks2 = 0 if ks_sh[2] == 1 else ks_st[2]
    svs0 = 0 if vs_sh[0] == 1 else vs_st[0]
    svs1 = 0 if vs_sh[1] == 1 else vs_st[1]
    svs2 = 0 if vs_sh[2] == 1 else vs_st[2]
    stbl = block_table.stride(0) if paged else 0

    has_cap = softcap > 0.0
    cap_val = float(softcap) if has_cap else 0.0
    sm_scale = float(softmax_scale)
    dtypes_key = (out.dtype, q_descale.dtype, k_descale.dtype, v_descale.dtype)

    if max_seqlen_q == 1 and max_seqlen_k == 1 and group <= 16:
        g_pow2 = triton.next_power_of_2(group)
        gx = (batch + 3) >> 2
        sk_flags_rt = (
            (_FLAG_WRITE_LSE if return_softmax_lse else 0)
            | (_FLAG_CAP if has_cap else 0)
            | (_FLAG_PAGED if paged else 0)
        )
        sk_args = (
            q,
            k,
            v,
            out,
            lse_arg,
            cu_seqlens_q,
            kmeta,
            tbl_arg,
            q_descale,
            k_descale,
            v_descale,
            batch,
            total_q,
            group,
            sk_flags_rt,
            cap_val,
            sm_scale,
            sq0,
            sq1,
            sk_tok,
            sk_h,
            sk_pg,
            sv_tok,
            sv_h,
            sv_pg,
            so0,
            so1,
            sqs0,
            sqs1,
            sks0,
            sks1,
            svs0,
            svs1,
            stbl,
            g_pow2,
            head_dim,
        )
        ptr_or = q.data_ptr() | k.data_ptr() | v.data_ptr() | out.data_ptr()
        ptr_or |= lse_arg.data_ptr() | cu_seqlens_q.data_ptr() | kmeta.data_ptr()
        ptr_or |= tbl_arg.data_ptr() | q_descale.data_ptr() | k_descale.data_ptr()
        ptr_or |= v_descale.data_ptr()
        am_sk = -1 if (ptr_or & 15) == 0 else _align_bits(sk_args[:11])
        sk_i_or = sq0 | sq1 | sk_tok | sk_h | sk_pg | sv_tok | sv_h | sv_pg | so0 | so1
        sk_i_or |= sqs0 | sqs1 | sks0 | sks1 | svs0 | svs1 | stbl | total_q
        i64_sk = (
            0
            if 0 <= sk_i_or <= 0x7FFFFFFF
            else _i64_bits((batch, total_q, *sk_args[17:34]))
        )
        sk_key = ("sk", dev_idx, g_pow2 | (head_dim << 6), dtypes_key, am_sk, i64_sk)
        _fast_launch(
            int8_decode_single_key_packed_kernel,
            sk_key,
            gx,
            num_heads_k,
            1,
            stream,
            sk_args,
            _SK_KW,
            allow_fast,
        )
        return True

    page_size = k.shape[1] if paged else 0
    if paged and page_size <= 0:
        return False
    stride_or = sq0 | sq1 | sk_tok | sk_h | sk_pg | sv_tok | sv_h | sv_pg | so0 | so1
    if (
        (q.data_ptr() & 15) != 0
        or (k.data_ptr() & 15) != 0
        or (v.data_ptr() & 15) != 0
        or (stride_or & 15) != 0
    ):
        return False

    eff_max_k = (
        min(max_seqlen_k, block_table.shape[1] * page_size) if paged else max_seqlen_k
    )
    plan = _build_shape_plan(
        num_sms,
        batch,
        num_heads,
        num_heads_k,
        head_dim,
        max_seqlen_q,
        eff_max_k,
        num_splits,
    )
    if plan is None:
        return False
    (
        bm,
        single_qt,
        group_qt,
        num_units,
        inline_guard,
        splits,
        ws_specs,
        dtile,
        p_blk,
        merge_warps,
        tasks_per_batch,
        grid_b,
    ) = plan

    i32_kv, scenario = _kv_bounds_and_scenario(
        q,
        q_s,
        k,
        k_s,
        v,
        v_s,
        out,
        o_s,
        lse if return_softmax_lse else None,
        block_table if paged else None,
    )
    page_log2 = _PAGE_LOG2_MAP.get(page_size, -1) if paged else -2
    same_kv = sk_pg == sv_pg and sk_tok == sv_tok and sk_h == sv_h
    kv_bcast = sks2 == 0 and svs2 == 0
    has_causal = bool(causal and max_seqlen_q > 1)
    has_win_l = window_left >= 0
    has_win_r = window_right >= 0
    has_alibi = alibi_slopes is not None
    has_mods = has_win_l or has_win_r or has_cap or has_alibi
    alibi_arg = alibi_slopes if has_alibi else q_descale
    salibi = alibi_slopes.stride(0) if (has_alibi and alibi_slopes.ndim == 2) else 0
    use_iglp = has_metax_iglp()

    flags_rt = (
        (_FLAG_WRITE_LSE if return_softmax_lse else 0)
        | (_FLAG_WIN_L if has_win_l else 0)
        | (_FLAG_WIN_R if has_win_r else 0)
        | (_FLAG_CAP if has_cap else 0)
        | (_FLAG_ALIBI if has_alibi else 0)
        | (_FLAG_PAGED if paged else 0)
    )

    lay16, lay32 = _get_decode_tle_layouts()
    lay0, lay1, lay2, lay3, lay4, lay5 = lay32 if bm == 32 else lay16

    if ws_specs:
        views = alloc_workspace_views(q.device, ws_specs)
        if views is None:
            return False
        plan_flags = views[0]
        if splits > 1:
            partial, split_stats = views[1], views[2]
        else:
            partial = split_stats = q_descale
        if not inline_guard:
            plan_flags.zero_()
    else:
        plan_flags = cu_seqlens_q
        partial = split_stats = q_descale

    has_split = splits > 1
    dec_args = (
        q,
        k,
        v,
        out,
        lse_arg,
        cu_seqlens_q,
        kmeta,
        tbl_arg,
        q_descale,
        k_descale,
        v_descale,
        alibi_arg,
        plan_flags,
        partial,
        split_stats,
        batch,
        total_q,
        splits,
        group_qt,
        flags_rt,
        sm_scale,
        sq0,
        sq1,
        sk_tok,
        sk_h,
        sk_pg,
        sv_tok,
        sv_h,
        sv_pg,
        so0,
        so1,
        sqs0,
        sqs1,
        sks0,
        sks1,
        sks2,
        svs0,
        svs1,
        svs2,
        stbl,
        salibi,
        page_size,
        window_left,
        window_right,
        cap_val,
        group,
        head_dim,
        bm,
        single_qt,
        page_log2,
        same_kv,
        i32_kv,
        kv_bcast,
        use_iglp,
        has_causal,
        has_mods,
        has_split,
        2 if inline_guard else 0,
        lay0,
        lay1,
        lay2,
        lay3,
        lay4,
        lay5,
    )
    out_ptr = out.data_ptr()
    cuq_ptr = cu_seqlens_q.data_ptr()
    kmeta_ptr = kmeta.data_ptr()
    qs_ptr = q_descale.data_ptr()
    lse_ptr = lse.data_ptr() if return_softmax_lse else qs_ptr
    ptr_or = out_ptr | cuq_ptr | kmeta_ptr | lse_ptr | qs_ptr
    ptr_or |= (block_table.data_ptr() if paged else 0) | k_descale.data_ptr()
    ptr_or |= v_descale.data_ptr() | (alibi_slopes.data_ptr() if has_alibi else 0)
    am_dec = -1 if (ptr_or & 15) == 0 else _align_bits(dec_args[3:15])
    dec_i_or = stride_or | sqs0 | sqs1 | sks0 | sks1 | sks2 | svs0 | svs1 | svs2
    dec_i_or |= stbl | salibi | total_q | page_size
    i64_dec = (
        0
        if (
            0 <= dec_i_or <= 0x7FFFFFFF
            and -0x80000000 <= window_left <= 0x7FFFFFFF
            and -0x80000000 <= window_right <= 0x7FFFFFFF
        )
        else _i64_bits((*dec_args[15:20], *dec_args[21:44]))
    )
    dec_flags = (
        group
        | ((head_dim >> 7) << 7)
        | ((bm >> 4) << 9)
        | (int(single_qt) << 11)
        | ((page_log2 + 2) << 12)
        | (int(same_kv) << 16)
        | (int(i32_kv) << 17)
        | (int(kv_bcast) << 18)
        | (int(use_iglp) << 19)
        | (int(has_causal) << 20)
        | (int(has_mods) << 21)
        | (int(has_split) << 22)
    )
    dec_kw = _DEC_KW["noaddropt" if scenario else ""]

    if inline_guard:
        dg_key = ("dg", dev_idx, dec_flags, dtypes_key, am_dec, i64_dec, scenario)
        cached = _FAST_KERNEL_CACHE.get(dg_key) if allow_fast else None
        if cached is not None:
            run_fn, func, meta = cached
            run_fn(
                num_units,
                batch,
                splits,
                stream,
                func,
                meta,
                None,
                None,
                None,
                *dec_args,
            )
        else:
            _fast_launch(
                int8_tle_decode_kernel,
                dg_key,
                num_units,
                batch,
                splits,
                stream,
                dec_args,
                dec_kw,
                allow_fast,
            )
    else:
        d1_key = ("d1", dev_idx, dec_flags, dtypes_key, am_dec, i64_dec, scenario)
        d2_key = ("d2", dev_idx, dec_flags, dtypes_key, am_dec, i64_dec, scenario)
        _fast_launch(
            int8_tle_decode_kernel,
            d1_key,
            num_units,
            batch,
            splits,
            stream,
            dec_args,
            dec_kw,
            allow_fast,
        )
        _fast_launch(
            int8_tle_decode_kernel,
            d2_key,
            num_units,
            batch,
            splits,
            stream,
            (*dec_args[:-7], 1, lay0, lay1, lay2, lay3, lay4, lay5),
            dec_kw,
            allow_fast,
        )

    if has_split:
        mrg_or = out_ptr | cuq_ptr | kmeta_ptr | lse_ptr
        am_mrg = (
            -1
            if (mrg_or & 15) == 0
            else _align_bits((cu_seqlens_q, kmeta, out, lse_arg))
        )
        mrg_i_or = batch | grid_b | total_q | splits | num_heads | so0 | so1
        i64_mrg = (
            0
            if 0 <= mrg_i_or <= 0x7FFFFFFF
            else _i64_bits((batch, grid_b, total_q, splits, num_heads, so0, so1))
        )
        mrg_flags = (
            (head_dim >> 7)
            | ((bm >> 4) << 2)
            | (dtile << 4)
            | (p_blk << 13)
            | (merge_warps << 19)
        )
        mrg_key = ("mg", dev_idx, mrg_flags, out.dtype, am_mrg, i64_mrg)
        mrg_args = (
            partial,
            split_stats,
            cu_seqlens_q,
            kmeta,
            out,
            lse_arg,
            batch,
            grid_b,
            total_q,
            splits,
            num_heads,
            group_qt,
            flags_rt,
            so0,
            so1,
            head_dim,
            bm,
            dtile,
            p_blk,
        )
        cached_m = _FAST_KERNEL_CACHE.get(mrg_key) if allow_fast else None
        if cached_m is not None:
            rm, fm, mm = cached_m
            rm(grid_b, tasks_per_batch, 1, stream, fm, mm, None, None, None, *mrg_args)
        else:
            _fast_launch(
                merge_int8_decode_split_kernel,
                mrg_key,
                grid_b,
                tasks_per_batch,
                1,
                stream,
                mrg_args,
                _MRG_KW[merge_warps],
                allow_fast,
            )

    return True
