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

"""Direct FA3 TLE kernels, with optional Split-KV for single-token decode."""

import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.common import (
    _apply_alibi_v3,
    _apply_mask_v3,
    _apply_softcap_v3,
    _load_paged_kv_tma_tile,
    _merge_attention_sink,
    _paged_blockwise_cache_indices,
    _ragged_persistent_tile_coords,
    _softmax_online_deferred,
    _split_n_block_range,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.config import (
    DIRECT_DECODE_POLICY_VERSION,
    _next_power_of_2,
    binary_heads_in_l2,
    block_k,
    direct_configs,
    direct_launch_plan,
    get_compact_m_upper,
    prune_direct_configs,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.decode import (
    _run_compiled_kernel,
    flash_varlen_fwd_v3_tle_decode_kernel,
)
from flaggems_vllm.utils import libentry, libtuner


def _fa3_direct_configs():
    configs = runtime.get_tuned_config("flash_attn_varlen_fa3_direct")
    return configs or direct_configs()


@libentry()
@libtuner(
    configs=_fa3_direct_configs(),
    prune_configs_by={"early_config_prune": prune_direct_configs},
    use_cuda_graph=True,
    rep=20,
    key=[
        "h",
        "hk",
        "d",
        "block_size",
        "is_paged",
        "is_causal",
        "is_local",
        "is_alibi",
        "is_s_aux",
        "seqlen_q",
        "TUNING_BATCH",
        "TUNING_K",
        "TUNING_Q",
        "DIRECT_SHAPE_BUCKET",
        "PACK_GQA",
        "BATCH_FIRST_GRID",
        "SINGLE_KV_TILE",
        "STORE_LSE",
        "RAGGED_SCHEDULER",
        "PAGED_GATHER_MODE",
        "PAGED_KV_NON_TMA",
        "MAX_SPLITS",
        "DECODE_POLICY_VERSION",
    ],
)
@triton.heuristics(
    values={
        "BLOCK_K": block_k,
    }
)
@triton.jit(
    do_not_specialize=[
        "k_batch_stride",
        "b",
        "bk",
        "seqlen_q",
        "seqlen_k",
        "total_q",
        "page_table_batch_stride",
        "TUNING_BATCH",
        "TUNING_K",
        "TUNING_Q",
    ]
)
def flash_varlen_fwd_v3_tle_direct_kernel(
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
    k_batch_stride,
    cu_seqlens_q_ptr,
    is_seqused_k: tl.constexpr,
    cu_seqlens_k_ptr,
    seqused_k_ptr,
    b,
    bk,
    h: tl.constexpr,
    hk: tl.constexpr,
    h_hk_ratio: tl.constexpr,
    seqlen_q,
    seqlen_k,
    d: tl.constexpr,
    is_softcap: tl.constexpr,
    softcap: tl.constexpr,
    scale_softmax: tl.constexpr,
    scale_softmax_log2: tl.constexpr,
    is_causal: tl.constexpr,
    is_local: tl.constexpr,
    window_size_left: tl.constexpr,
    window_size_right: tl.constexpr,
    is_paged: tl.constexpr,
    is_alibi: tl.constexpr,
    alibi_slopes_ptr,
    alibi_slopes_batch_stride: tl.constexpr,
    is_s_aux: tl.constexpr,
    s_aux_ptr,
    total_q,
    page_table_ptr,
    page_table_batch_stride,
    block_size: tl.constexpr,
    partial_out_ptr,
    partial_lse_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DIRECT_SHAPE_BUCKET: tl.constexpr,
    PACK_GQA: tl.constexpr,
    BATCH_FIRST_GRID: tl.constexpr,
    SINGLE_KV_TILE: tl.constexpr,
    STORE_LSE: tl.constexpr,
    PAGED_KV_NON_TMA: tl.constexpr,
    RAGGED_SCHEDULER: tl.constexpr,
    HEADS_IN_L2: tl.constexpr,
    PAGED_GATHER_MODE: tl.constexpr = 2,
    MAX_SPLITS: tl.constexpr = 1,
    TUNING_BATCH=0,
    TUNING_K=0,
    TUNING_Q=0,
    DECODE_SHAPE_BUCKET=(),
    DECODE_POLICY_VERSION: tl.constexpr = 0,
    INDEX_INT64: tl.constexpr = False,
):
    if MAX_SPLITS > 1:
        m_block = tl.program_id(0)
        bid = tl.program_id(1)
        head_pid = tl.program_id(2) // MAX_SPLITS
        split_id = tl.program_id(2) % MAX_SPLITS
        work_valid = True
    elif RAGGED_SCHEDULER:
        pack_factor: tl.constexpr = h_hk_ratio if PACK_GQA else 1
        effective_heads: tl.constexpr = hk if PACK_GQA else h
        m_block, bid, head_pid, work_valid = _ragged_persistent_tile_coords(
            tl.program_id(0),
            cu_seqlens_q_ptr,
            b,
            effective_heads,
            BLOCK_M,
            pack_factor,
            HEADS_IN_L2,
        )
    elif BATCH_FIRST_GRID:
        bid = tl.program_id(0)
        m_block = tl.program_id(1)
        head_pid = tl.program_id(2)
        work_valid = True
    else:
        m_block = tl.program_id(0)
        bid = tl.program_id(1)
        head_pid = tl.program_id(2)
        work_valid = True
    HEAD_DIM_PADDED: tl.constexpr = BLOCK_K
    PAGED_KV_NON_TMA_EFFECTIVE: tl.constexpr = PAGED_KV_NON_TMA or (
        block_size % BLOCK_N != 0
    )
    page_stride_rows = k_batch_stride // k_row_stride

    q_eos = tl.load(cu_seqlens_q_ptr + bid + 1).to(tl.int32)
    q_bos = tl.load(cu_seqlens_q_ptr + bid).to(tl.int32)
    q_len = q_eos - q_bos
    q_offset = q_bos * q_row_stride
    o_offset = q_bos * o_row_stride
    lse_offset = q_bos

    if is_seqused_k:
        k_len = tl.load(seqused_k_ptr + bid).to(tl.int32)
        k_bos = 0
    else:
        k_eos = tl.load(cu_seqlens_k_ptr + bid + 1).to(tl.int32)
        k_bos = tl.load(cu_seqlens_k_ptr + bid).to(tl.int32)
        k_len = k_eos - k_bos

    packed_row = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    if PACK_GQA:
        row_idx_q = packed_row // h_hk_ratio
        query_head = head_pid * h_hk_ratio + packed_row % h_hk_ratio
        kv_head = head_pid
        effective_q_len = q_len * h_hk_ratio
        q_block_start = (m_block * BLOCK_M) // h_hk_ratio
        q_block_end = tl.cdiv((m_block + 1) * BLOCK_M, h_hk_ratio)
    else:
        row_idx_q = packed_row
        query_head = head_pid
        kv_head = head_pid // h_hk_ratio
        effective_q_len = q_len
        q_block_start = m_block * BLOCK_M
        q_block_end = (m_block + 1) * BLOCK_M

    process_q = (m_block * BLOCK_M < effective_q_len) & work_valid
    if process_q:
        if SINGLE_KV_TILE:
            n_block_min = 0
        elif is_local:
            n_block_min = tl.maximum(
                0,
                (q_block_start + k_len - q_len - window_size_left) // BLOCK_N,
            )
        else:
            n_block_min = 0

        if SINGLE_KV_TILE:
            n_block_max = 1
        else:
            n_block_max = tl.cdiv(k_len, BLOCK_N)
        if (is_causal or is_local) and not SINGLE_KV_TILE:
            n_block_max = tl.minimum(
                n_block_max,
                tl.cdiv(
                    q_block_end + k_len - q_len + window_size_right,
                    BLOCK_N,
                ),
            )

        if MAX_SPLITS > 1:
            n_block_min, n_block_max = _split_n_block_range(
                n_block_min, n_block_max, split_id, MAX_SPLITS
            )

        if is_alibi:
            if PACK_GQA:
                alibi_slope = tl.load(
                    alibi_slopes_ptr + bid * alibi_slopes_batch_stride + query_head
                )[:, None]
            else:
                alibi_slope = tl.load(
                    alibi_slopes_ptr + bid * alibi_slopes_batch_stride + query_head
                )
            alibi_slope = alibi_slope / scale_softmax
        else:
            alibi_slope = 0.0

        if is_paged:
            page_table_ptr_b = page_table_ptr + bid * page_table_batch_stride
            k_base = k_ptr + kv_head * k_head_stride
            v_base = v_ptr + kv_head * v_head_stride
            if not PAGED_KV_NON_TMA_EFFECTIVE:
                paged_k_desc = tl.make_tensor_descriptor(
                    base=k_base,
                    shape=[bk, block_size, d],
                    strides=[k_batch_stride, k_row_stride, 1],
                    block_shape=[1, BLOCK_N, HEAD_DIM_PADDED],
                )
                paged_v_desc = tl.make_tensor_descriptor(
                    base=v_base,
                    shape=[bk, block_size, d],
                    strides=[k_batch_stride, v_row_stride, 1],
                    block_shape=[1, BLOCK_N, HEAD_DIM_PADDED],
                )
        else:
            # Dense K/V larger than 2**31 elements overflow int32 row offsets.
            k_row = tl.cast(k_bos, tl.int64) if INDEX_INT64 else k_bos
            k_base = k_ptr + k_row * k_row_stride + kv_head * k_head_stride
            v_base = v_ptr + k_row * v_row_stride + kv_head * v_head_stride

        d_idx = tl.arange(0, HEAD_DIM_PADDED)
        if PACK_GQA:
            q_ptrs = (
                q_ptr
                + q_offset
                + row_idx_q[:, None] * q_row_stride
                + query_head[:, None] * q_head_stride
                + d_idx[None, :]
            )
        else:
            q_base = q_ptr + q_offset + query_head * q_head_stride
            q_ptrs = q_base + row_idx_q[:, None] * q_row_stride + d_idx[None, :]
        q_tile = tl.load(
            q_ptrs,
            mask=(packed_row[:, None] < effective_q_len) & (d_idx[None, :] < d),
            other=0.0,
        )
        rowmax = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        rowsum = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM_PADDED], dtype=tl.float32)

        if SINGLE_KV_TILE:
            n_masking_steps = 1
        elif is_causal and not is_local:
            # A KV block is mask-free only when its exclusive end is no
            # greater than the earliest semantic query row's causal bound.
            # With PackGQA and an unaligned k_len-q_len offset, both trailing
            # blocks can require row-wise masking even when one packed tile
            # spans fewer than BLOCK_N semantic query rows.
            causal_col_exclusive = q_block_start + k_len - q_len + 1
            causal_full_block_max = tl.maximum(
                n_block_min, causal_col_exclusive // BLOCK_N
            )
            n_masking_steps = n_block_max - causal_full_block_max
        elif is_causal or is_local:
            n_masking_steps = tl.cdiv(
                q_block_end - q_block_start + window_size_right + 1,
                BLOCK_N,
            )
        else:
            n_masking_steps = 1
        n_masking_steps = tl.maximum(
            0, tl.minimum(n_block_max - n_block_min, n_masking_steps)
        )

        n_block_start_mask = n_block_max - 1
        for step in tl.range(0, n_masking_steps):
            n_block = n_block_start_mask - step
            col_idx = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
            kv_mask = col_idx < k_len
            if is_paged and PAGED_KV_NON_TMA_EFFECTIVE:
                cache_idx = _paged_blockwise_cache_indices(
                    n_block * BLOCK_N,
                    tl.arange(0, BLOCK_N),
                    k_len,
                    page_table_ptr_b,
                    block_size,
                    page_stride_rows,
                    BLOCK_N,
                    PAGED_GATHER_MODE,
                    BOUNDARY_CHECK=True,
                )
                bK = tl.load(
                    k_base + cache_idx[None, :] * k_row_stride + d_idx[:, None],
                    mask=(d_idx[:, None] < d) & kv_mask[None, :],
                    other=0.0,
                )
                bV = tl.load(
                    v_base + cache_idx[:, None] * v_row_stride + d_idx[None, :],
                    mask=kv_mask[:, None] & (d_idx[None, :] < d),
                    other=0.0,
                )
            elif is_paged:
                k_tile, bV = _load_paged_kv_tma_tile(
                    paged_k_desc,
                    paged_v_desc,
                    page_table_ptr_b,
                    n_block * BLOCK_N,
                    block_size,
                    BLOCK_N,
                    HEAD_DIM_PADDED,
                )
                bK = tl.trans(k_tile)
            else:
                cache_idx = col_idx.to(tl.int64) if INDEX_INT64 else col_idx
                bK = tl.load(
                    k_base + cache_idx[None, :] * k_row_stride + d_idx[:, None],
                    mask=(d_idx[:, None] < d) & kv_mask[None, :],
                    other=0.0,
                )
                bV = tl.load(
                    v_base + cache_idx[:, None] * v_row_stride + d_idx[None, :],
                    mask=kv_mask[:, None] & (d_idx[None, :] < d),
                    other=0.0,
                )

            S = tl.dot(q_tile, bK, out_dtype=tl.float32)
            S = _apply_softcap_v3(S, softcap, is_softcap)
            S = _apply_alibi_v3(
                S,
                col_idx,
                row_idx_q,
                q_len,
                k_len,
                IS_CAUSAL=is_causal,
                IS_ALIBI=is_alibi,
                alibi_slope=alibi_slope,
            )
            S = _apply_mask_v3(
                S,
                col_idx,
                row_idx_q,
                q_len,
                k_len,
                window_size_left,
                window_size_right,
                IS_EVEN_MN=False,
                IS_CAUSAL=is_causal,
                IS_LOCAL=is_local,
            )
            alpha, P, rowmax, rowsum = _softmax_online_deferred(
                S,
                rowmax,
                rowsum,
                softmax_scale_log2e=scale_softmax_log2,
                IS_BORDER=True,
            )
            acc = acc * alpha[:, None]
            acc = tl.dot(P.to(v_ptr.dtype.element_ty), bV, acc, out_dtype=tl.float32)

        n_dense_end = n_block_max - n_masking_steps
        for n_block in tl.range(
            n_dense_end - 1,
            n_block_min - 1,
            step=-1,
            num_stages=3,
        ):
            col_idx = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
            if is_paged and PAGED_KV_NON_TMA_EFFECTIVE:
                cache_idx = _paged_blockwise_cache_indices(
                    n_block * BLOCK_N,
                    tl.arange(0, BLOCK_N),
                    k_len,
                    page_table_ptr_b,
                    block_size,
                    page_stride_rows,
                    BLOCK_N,
                    PAGED_GATHER_MODE,
                    BOUNDARY_CHECK=False,
                )
                bK = tl.load(
                    k_base + cache_idx[None, :] * k_row_stride + d_idx[:, None],
                    mask=d_idx[:, None] < d,
                    other=0.0,
                )
                bV = tl.load(
                    v_base + cache_idx[:, None] * v_row_stride + d_idx[None, :],
                    mask=d_idx[None, :] < d,
                    other=0.0,
                )
            elif is_paged:
                k_tile, bV = _load_paged_kv_tma_tile(
                    paged_k_desc,
                    paged_v_desc,
                    page_table_ptr_b,
                    n_block * BLOCK_N,
                    block_size,
                    BLOCK_N,
                    HEAD_DIM_PADDED,
                )
                bK = tl.trans(k_tile)
            else:
                cache_idx = col_idx.to(tl.int64) if INDEX_INT64 else col_idx
                bK = tl.load(
                    k_base + cache_idx[None, :] * k_row_stride + d_idx[:, None],
                    mask=d_idx[:, None] < d,
                    other=0.0,
                )
                bV = tl.load(
                    v_base + cache_idx[:, None] * v_row_stride + d_idx[None, :],
                    mask=d_idx[None, :] < d,
                    other=0.0,
                )

            S = tl.dot(q_tile, bK, out_dtype=tl.float32)
            S = _apply_softcap_v3(S, softcap, is_softcap)
            S = _apply_alibi_v3(
                S,
                col_idx,
                row_idx_q,
                q_len,
                k_len,
                IS_CAUSAL=is_causal,
                IS_ALIBI=is_alibi,
                alibi_slope=alibi_slope,
            )
            S = _apply_mask_v3(
                S,
                col_idx,
                row_idx_q,
                q_len,
                k_len,
                window_size_left,
                window_size_right,
                IS_EVEN_MN=True,
                IS_CAUSAL=False,
                IS_LOCAL=is_local,
            )
            alpha, P, rowmax, rowsum = _softmax_online_deferred(
                S,
                rowmax,
                rowsum,
                softmax_scale_log2e=scale_softmax_log2,
                IS_BORDER=is_local,
            )
            acc = acc * alpha[:, None]
            acc = tl.dot(P.to(v_ptr.dtype.element_ty), bV, acc, out_dtype=tl.float32)

        if is_s_aux:
            sink = tl.load(s_aux_ptr + query_head)
            rowmax, rowsum = _merge_attention_sink(
                rowmax,
                rowsum,
                sink,
                softmax_scale_log2e=scale_softmax_log2,
            )
        invalid = (rowsum == 0) | (rowsum != rowsum)
        inv_sum = tl.where(invalid, 1.0, 1.0 / rowsum)
        acc = acc * inv_sum[:, None]
        if MAX_SPLITS > 1:
            partial_row = (split_id * h + query_head) * total_q + q_bos + row_idx_q
            o_ptrs = partial_out_ptr + partial_row[:, None] * d + d_idx[None, :]
        elif PACK_GQA:
            o_ptrs = (
                o_ptr
                + o_offset
                + row_idx_q[:, None] * o_row_stride
                + query_head[:, None] * o_head_stride
                + d_idx[None, :]
            )
        else:
            o_base = o_ptr + o_offset + query_head * o_head_stride
            o_ptrs = o_base + row_idx_q[:, None] * o_row_stride + d_idx[None, :]
        tl.store(
            o_ptrs,
            acc.to(o_ptrs.dtype.element_ty),
            mask=(packed_row[:, None] < effective_q_len) & (d_idx[None, :] < d),
        )
        if STORE_LSE or MAX_SPLITS > 1:
            lse = tl.where(
                invalid,
                float("-inf"),
                rowmax * scale_softmax + tl.log(rowsum),
            )
            if MAX_SPLITS > 1:
                lse_ptr = partial_lse_ptr + partial_row
            else:
                lse_ptr = (
                    softmax_lse_ptr + query_head * total_q + lse_offset + row_idx_q
                )
            tl.store(lse_ptr, lse, mask=packed_row < effective_q_len)


def _select_fast_direct_decode_config(
    *,
    head_dim: int,
    gqa_ratio: int,
    block_size: int,
    batch_size: int,
    num_heads_k: int,
    max_seqlen_k: int,
    max_splits: int,
    fused_split_kv: bool,
):
    if head_dim not in (128, 256):
        return None
    if fused_split_kv:
        if head_dim == 128:
            return 128, 4, 2
        if batch_size == 1 and num_heads_k == 1 and max_seqlen_k >= 16384:
            return 128, 4, 2
        if gqa_ratio <= 4:
            return (128 if block_size >= 32 else 64), 4, 1
        if gqa_ratio > 8:
            return 64, 8, 2
        return 64, 4, 2
    if max_splits == 1 and head_dim == 256 and block_size in (16, 32):
        return 64, (8 if block_size == 16 else 4), 1
    if max_splits > 1 and head_dim == 128:
        return 128, 4, 2
    if max_splits > 1 and head_dim == 256:
        return 64, (8 if gqa_ratio > 8 else 4), 2
    return None


def launch_direct(
    fwd_args,
    *,
    max_seqlen_k,
    batch_size,
    effective_max_q,
    effective_num_heads,
    num_sms,
    pack_factor,
    is_paged,
    paged_prefill,
    pack_gqa,
    paged_gather_mode,
    paged_kv_non_tma,
    store_lse,
    total_q,
    ragged_scheduler,
    heads_in_l2,
    partial_out=None,
    partial_lse=None,
    max_splits=1,
    gqa_decode=False,
    fused_split_kv=False,
    split_counter=None,
    index_int64=False,
    stream_id=None,
):
    """Launch the direct family using its private grid and shape bucket."""
    batch_first_grid, single_kv_tile, shape_bucket = direct_launch_plan(
        max_seqlen_k=max_seqlen_k,
        batch_size=batch_size,
        effective_max_q=effective_max_q,
        effective_num_heads=effective_num_heads,
        num_sms=num_sms,
        is_paged=is_paged,
        paged_prefill=paged_prefill,
        pack_gqa=pack_gqa,
    )
    resolved_heads_in_l2 = binary_heads_in_l2(heads_in_l2)
    # Four KV bins per doubling limit config drift within a decode class.
    decode_k_step = max(1, _next_power_of_2(max_seqlen_k) // 8)
    decode_shape_bucket = (
        (
            _next_power_of_2(batch_size),
            ((max_seqlen_k + decode_k_step - 1) // decode_k_step) * decode_k_step,
        )
        if gqa_decode
        else ()
    )

    is_softcap = fwd_args[26]
    is_local = fwd_args[31]
    is_alibi = fwd_args[35]
    is_s_aux = fwd_args[38]
    if (
        gqa_decode
        and is_paged
        and paged_kv_non_tma
        and not ragged_scheduler
        and not (is_softcap or is_local or is_alibi or is_s_aux)
    ):
        head_dim = fwd_args[25]
        gqa_ratio = fwd_args[22]
        block_size = fwd_args[43]
        num_heads_k = fwd_args[21]
        fast_cfg = _select_fast_direct_decode_config(
            head_dim=head_dim,
            gqa_ratio=gqa_ratio,
            block_size=block_size,
            batch_size=batch_size,
            num_heads_k=num_heads_k,
            max_seqlen_k=max_seqlen_k,
            max_splits=max_splits,
            fused_split_kv=fused_split_kv,
        )
        if fast_cfg is not None:
            block_n, num_warps, num_stages = fast_cfg
            block_m = 16
            block_k_val = _next_power_of_2(head_dim)
            if max_splits > 1:
                grid_tuple = (
                    (effective_max_q + block_m - 1) // block_m,
                    batch_size,
                    effective_num_heads * max_splits,
                )
            elif batch_first_grid:
                grid_tuple = (
                    batch_size,
                    (effective_max_q + block_m - 1) // block_m,
                    effective_num_heads,
                )
            else:
                grid_tuple = (
                    (effective_max_q + block_m - 1) // block_m,
                    batch_size,
                    effective_num_heads,
                )
            o_ptr = fwd_args[3]
            p_out = o_ptr if partial_out is None else partial_out
            p_lse = o_ptr if partial_lse is None else partial_lse
            tail_args = (
                block_m,
                block_n,
                block_k_val,
                shape_bucket,
                pack_gqa,
                batch_first_grid,
                single_kv_tile,
                store_lse,
                paged_kv_non_tma,
                ragged_scheduler,
                resolved_heads_in_l2,
                paged_gather_mode,
                max_splits,
                decode_shape_bucket[0],
                decode_shape_bucket[1],
                0,
                0,
                DIRECT_DECODE_POLICY_VERSION,
                index_int64,
            )
            if fused_split_kv:
                jit_fn = flash_varlen_fwd_v3_tle_decode_kernel.jit_function
                launch_args = (*fwd_args, p_out, p_lse, split_counter, *tail_args)
                sc_aligned = (split_counter.data_ptr() & 15) == 0
            else:
                jit_fn = flash_varlen_fwd_v3_tle_direct_kernel.jit_function
                launch_args = (*fwd_args, p_out, p_lse, *tail_args)
                sc_aligned = True
            sk_ptr = fwd_args[17]
            align_mask = (
                ((fwd_args[0].data_ptr() & 15) == 0)
                | (((fwd_args[1].data_ptr() & 15) == 0) << 1)
                | (((fwd_args[2].data_ptr() & 15) == 0) << 2)
                | (((o_ptr.data_ptr() & 15) == 0) << 3)
                | (((fwd_args[4].data_ptr() & 15) == 0) << 4)
                | (((fwd_args[14].data_ptr() & 15) == 0) << 5)
                | (((fwd_args[16].data_ptr() & 15) == 0) << 6)
                | (((0 if sk_ptr is None else (sk_ptr.data_ptr() & 15) == 0)) << 7)
                | (((fwd_args[41].data_ptr() & 15) == 0) << 8)
                | (((p_out.data_ptr() & 15) == 0) << 9)
                | (((p_lse.data_ptr() & 15) == 0) << 10)
                | (sc_aligned << 11)
            )
            stride_sig = (
                fwd_args[5] == 1,
                (fwd_args[5] & 15) == 0,
                fwd_args[6] == 1,
                (fwd_args[6] & 15) == 0,
                fwd_args[7] == 1,
                (fwd_args[7] & 15) == 0,
                fwd_args[8] == 1,
                (fwd_args[8] & 15) == 0,
                fwd_args[9] == 1,
                (fwd_args[9] & 15) == 0,
                fwd_args[10] == 1,
                (fwd_args[10] & 15) == 0,
                fwd_args[11] == 1,
                (fwd_args[11] & 15) == 0,
                fwd_args[12] == 1,
                (fwd_args[12] & 15) == 0,
            )
            cache_key = (
                "fast_decode" if fused_split_kv else "fast_direct_decode",
                o_ptr.device.index,
                o_ptr.dtype,
                fwd_args[15],
                fwd_args[20],
                fwd_args[21],
                fwd_args[22],
                fwd_args[25],
                fwd_args[28],
                fwd_args[30],
                fwd_args[32],
                fwd_args[33],
                fwd_args[34],
                fwd_args[43],
                block_n,
                shape_bucket,
                batch_first_grid,
                single_kv_tile,
                store_lse,
                resolved_heads_in_l2,
                paged_gather_mode,
                max_splits,
                index_int64,
                num_warps,
                num_stages,
                stride_sig,
                align_mask,
            )
            return _run_compiled_kernel(
                cache_key,
                jit_fn,
                grid_tuple,
                launch_args,
                num_warps=num_warps,
                num_stages=num_stages,
                device=o_ptr.device,
                stream_id=stream_id,
            )

    def grid(meta):
        if max_splits > 1:
            return (
                triton.cdiv(effective_max_q, meta["BLOCK_M"]),
                batch_size,
                effective_num_heads * max_splits,
            )
        if ragged_scheduler:
            compact_m_upper = get_compact_m_upper(
                total_q=total_q,
                pack_factor=pack_factor,
                batch_size=batch_size,
                block_m=meta["BLOCK_M"],
            )
            return (compact_m_upper * effective_num_heads,)
        m_tiles = triton.cdiv(effective_max_q, meta["BLOCK_M"])
        if batch_first_grid:
            return (batch_size, m_tiles, effective_num_heads)
        return (m_tiles, batch_size, effective_num_heads)

    kernel = flash_varlen_fwd_v3_tle_direct_kernel
    kernel_args = (*fwd_args, partial_out, partial_lse)
    if fused_split_kv:
        kernel = flash_varlen_fwd_v3_tle_decode_kernel
        kernel_args += (split_counter,)
    return kernel[grid](
        *kernel_args,
        DIRECT_SHAPE_BUCKET=shape_bucket,
        PACK_GQA=pack_gqa,
        BATCH_FIRST_GRID=batch_first_grid,
        SINGLE_KV_TILE=single_kv_tile,
        STORE_LSE=store_lse,
        PAGED_KV_NON_TMA=paged_kv_non_tma,
        RAGGED_SCHEDULER=ragged_scheduler,
        HEADS_IN_L2=resolved_heads_in_l2,
        PAGED_GATHER_MODE=paged_gather_mode,
        MAX_SPLITS=max_splits,
        # The runtime tuple partitions LibEntry without specializing the JIT
        # on bucket values. Tuning uses the same classes; exact lengths and
        # the page-table stride remain runtime arguments.
        TUNING_BATCH=decode_shape_bucket[0] if gqa_decode else batch_size,
        TUNING_K=decode_shape_bucket[1] if gqa_decode else max_seqlen_k,
        TUNING_Q=0 if gqa_decode else total_q,
        DECODE_SHAPE_BUCKET=decode_shape_bucket,
        DECODE_POLICY_VERSION=DIRECT_DECODE_POLICY_VERSION if gqa_decode else 0,
        INDEX_INT64=index_int64,
    )
