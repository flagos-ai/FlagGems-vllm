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

import flaggems_vllm
from flaggems_vllm import runtime
from flaggems_vllm.ops.flash_kernel import (
    apply_alibi,
    apply_dropout,
    apply_mask,
    apply_softcap,
    load_from_kvcache,
    softmax_rescale,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.heuristics_config_utils import (
    FP32_Q_TILE_BYTES,
    select_fp32_varlen_config,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.common import (
    LOG2E,
    MAX_WORKSPACE_BYTES,
    SAFE_1X_PV_VSCALE_LIMIT,
    alloc_workspace_views,
    compact_ragged_tile_coords,
    device_index_of,
    fast_launch_allowed,
    get_num_sms,
    has_metax_commonir_tle,
    has_metax_iglp,
    is_supported_metax_device,
    make_mma_out_lin,
    make_swizzled_shared_layout,
    online_softmax_stats,
    tle,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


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
def flash_varlen_fwd_kernel(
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
    worklist_ptr,
    # kernel params
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPACT_WORKLIST: tl.constexpr,
    GRID_ORDER: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr,
):
    if GRID_ORDER == 1:
        task_pid = tl.program_id(2)
        rectangular_bid = tl.program_id(1)
        hid = tl.program_id(0)
    else:
        task_pid = tl.program_id(0)
        rectangular_bid = tl.program_id(1)
        hid = tl.program_id(2)

    if COMPACT_WORKLIST:
        descriptor_offset = task_pid * 2
        bid = tl.load(worklist_ptr + descriptor_offset).to(tl.int32)
        if bid < 0:
            return
        m_block = tl.load(worklist_ptr + descriptor_offset + 1).to(tl.int32)
    else:
        m_block = task_pid
        bid = rectangular_bid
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

    packed_row = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    row_idx = packed_row
    query_head = hid
    kv_head = hid // h_hk_ratio
    effective_q_len = q_len
    q_block_start = m_block * BLOCK_M
    q_block_end = (m_block + 1) * BLOCK_M

    # Noop CTA
    if m_block * BLOCK_M > effective_q_len:
        return

    # is_even_mn = (q_len % BLOCK_M == 0) and (k_len % BLOCK_N == 0)
    is_even_mn: tl.constexpr = False

    if is_local:
        n_block_min = max(
            0, (q_block_start + k_len - q_len - window_size_left) // BLOCK_N
        )
    else:
        n_block_min = 0

    n_block_max = tl.cdiv(k_len, BLOCK_N)
    if is_causal or is_local:
        n_block_max = min(
            n_block_max,
            tl.cdiv(q_block_end + k_len - q_len + window_size_right, BLOCK_N),
        )

    if is_dropout:
        philox_seed = tl.load(philox_args).to(tl.uint64)
        philox_offset = tl.load(philox_args + 1).to(tl.uint64)

    # Locate the page table entry for the current batch element
    if is_paged:
        page_table_ptr += bid * page_table_batch_stride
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

    # Preserve IEEE products for FP32 encoder attention, including P @ V.
    dot_precision: tl.constexpr = (
        "ieee" if q_ptr.dtype.element_ty == tl.float32 else None
    )
    acc_ = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    rowmax_ = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    rowsum_ = tl.zeros([BLOCK_M], dtype=tl.float32)

    if is_alibi:
        alibi_offset = bid * alibi_slopes_batch_stride + hid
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

    n_masking_steps = min(n_block_max - n_block_min, n_masking_steps)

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
        S = tl.dot(bQ, bK, out_dtype=tl.float32, input_precision=dot_precision)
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
                hid,
                philox_seed,
                philox_offset,
                p_dropout_in_uint8_t,
                is_dropout,
                encode_dropout_in_sign_bit=False,
                NUM_HEADS=h,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )

        acc_ = tl.dot(P, bV, acc_, input_precision=dot_precision)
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
        S = tl.dot(bQ, bK, out_dtype=tl.float32, input_precision=dot_precision)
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
                hid,
                philox_seed,
                philox_offset,
                p_dropout_in_uint8_t,
                is_dropout,
                encode_dropout_in_sign_bit=False,
                NUM_HEADS=h,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )
        acc_ = tl.dot(P, bV, acc_, input_precision=dot_precision)

    # LSE
    lse = tl.where(
        rowsum_ == 0 | (rowsum_ != rowsum_),
        float("-inf"),
        rowmax_ * scale_softmax + tl.log(rowsum_),
    )
    inv_sum = tl.where(rowsum_ == 0 | (rowsum_ != rowsum_), 1.0, 1.0 / rowsum_)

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
    lse_row_offset = lse_offset + row_idx
    tl.store(
        softmax_lse_ptr + lse_row_offset,
        lse,
        mask=lse_row_offset < (lse_offset + q_len),
    )


def launch_direct(
    params,
    *,
    max_seqlen_q,
    batch_size,
    num_heads,
    total_q,
    head_size,
    is_paged,
    compact_worklist=None,
    worklist_block_m=0,
    grid_order="row_batch_head",
):
    """Launch Direct with rectangular or compact-worklist mapping."""

    use_compact_worklist = compact_worklist is not None
    grid_order_value = getattr(grid_order, "value", grid_order)
    grid_order_code = {
        "row_batch_head": 0,
        "head_batch_row": 1,
    }[grid_order_value]
    effective_num_heads = num_heads
    effective_max_q = max_seqlen_q

    def grid(args):
        row_tiles = (
            triton.cdiv(total_q, args["BLOCK_M"]) + batch_size - 1
            if use_compact_worklist
            else triton.cdiv(effective_max_q, args["BLOCK_M"])
        )
        if grid_order_code == 1:
            return (
                effective_num_heads,
                1 if use_compact_worklist else batch_size,
                row_tiles,
            )
        return (
            row_tiles,
            1 if use_compact_worklist else batch_size,
            effective_num_heads,
        )

    kernel = flash_varlen_fwd_kernel[grid]
    args = tuple(getattr(params, k) for k in params.__slots__)

    total_rows = total_q * num_heads
    num_sms = torch_device_fn.get_device_properties(
        flaggems_vllm.device
    ).multi_processor_count
    avg_rows_per_sm = total_rows / num_sms
    avg_rows_per_batch = total_q / batch_size
    avg_rows_per_cta = min(avg_rows_per_batch, avg_rows_per_sm)
    # Choose the Q tile from the average rows per request and processor.
    if avg_rows_per_cta > 64:
        varlen_fwd_config_str = "mha_block_128"
    elif avg_rows_per_cta > 32:
        varlen_fwd_config_str = "mha_block_64"
    elif avg_rows_per_cta > 16:
        varlen_fwd_config_str = "mha_block_32"
    else:
        varlen_fwd_config_str = "mha_block_16"
    if flaggems_vllm.vendor_name == "mthreads":
        varlen_fwd_config_str = "mha_block_32"

    if (
        params.q_ptr.dtype == torch.float32
        and not is_paged
        and not use_compact_worklist
    ):
        varlen_fwd_config_str = select_fp32_varlen_config(
            varlen_fwd_config_str,
            head_size=head_size,
            max_query_len=max_seqlen_q,
            self_attention=(
                params.is_cu_seqlens_q
                and params.is_cu_seqlens_k
                and params.cu_seqlens_q_ptr is params.cu_seqlens_k_ptr
                and params.h == params.hk
                and params.seqlen_q == params.seqlen_k
            ),
        )

    cfg = runtime.get_heuristic_config(varlen_fwd_config_str)
    use_c550_paged_d128_block128 = (
        is_paged and head_size == 128 and varlen_fwd_config_str == "mha_block_128"
    )
    # Paged D256 needs 100 KiB with the block-64/128 three-stage configs.
    # Keep the C550 launch below its 64 KiB per-CTA shared-memory limit.
    use_c550_paged_d256_block64 = (
        is_paged
        and head_size == 256
        and varlen_fwd_config_str in ("mha_block_64", "mha_block_128")
    )
    cfg_params = {
        "BLOCK_M": (
            worklist_block_m
            if use_compact_worklist
            else (64 if use_c550_paged_d256_block64 else cfg["BLOCK_M"](args))
        ),
        "BLOCK_N": (16 if use_c550_paged_d256_block64 else cfg["BLOCK_N"](args)),
        "BLOCK_K": triton.next_power_of_2(head_size),
        "COMPACT_WORKLIST": use_compact_worklist,
        "GRID_ORDER": grid_order_code,
        "num_warps": (8 if use_c550_paged_d128_block128 else cfg["num_warps"](args)),
        "num_stages": (
            1
            if not is_paged or use_c550_paged_d256_block64
            else cfg["num_stages"](args)
        ),
    }

    if varlen_fwd_config_str.startswith("mha_fp32_"):
        cfg_params["num_stages"] = cfg["num_stages"](args)

    if params.q_ptr.dtype == torch.float32 and head_size >= 128:
        # Half-precision tiles can require 80--152 KiB with FP32 D128/D256.
        # Bound the Q tile to 32 KiB and the KV tile to fit C550's 64 KiB limit.
        cfg_params["BLOCK_M"] = min(
            cfg_params["BLOCK_M"], FP32_Q_TILE_BYTES // (4 * head_size)
        )
        cfg_params["BLOCK_N"] = min(cfg_params["BLOCK_N"], 16)

    logger.debug("Running flash_varlen_fwd_kernel with config: %s", cfg_params)
    worklist_ptr = compact_worklist if use_compact_worklist else params.page_table_ptr
    return kernel(*args, worklist_ptr, **cfg_params)


@triton.jit
def flash_varlen_int8_fwd_kernel(
    Q,
    K,
    V,
    O,
    LSE,
    CUQ,
    CUK,
    USED,
    TABLE,
    QS,
    KS,
    VS,
    ALIBI,
    sq: tl.constexpr,
    hq: tl.constexpr,
    sk: tl.constexpr,
    hk: tl.constexpr,
    pk: tl.constexpr,
    sv: tl.constexpr,
    hv: tl.constexpr,
    pv: tl.constexpr,
    so: tl.constexpr,
    ho: tl.constexpr,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    qs2: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    ks2: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    vs2: tl.constexpr,
    table_stride: tl.constexpr,
    alibi_stride: tl.constexpr,
    TOTAL_Q: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    PAGED: tl.constexpr,
    CAUSAL: tl.constexpr,
    LEFT: tl.constexpr,
    RIGHT: tl.constexpr,
    CAP: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_ALIBI: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    KV_SPLITS: tl.constexpr,
    OUT_SPLIT_STRIDE: tl.constexpr,
    LSE_SPLIT_STRIDE: tl.constexpr,
    LOGICAL_KV: tl.constexpr,
    BATCH: tl.constexpr,
    COMPACT: tl.constexpr,
    FOLD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DECODE_FASTPATH: tl.constexpr = False,
):
    program_tile = tl.program_id(0)
    (tile, batch, head) = (
        program_tile // KV_SPLITS,
        tl.program_id(1),
        tl.program_id(2),
    )
    split_id = program_tile % KV_SPLITS
    kv_head = head if FOLD else head // GROUP
    query_tile: tl.constexpr = BM // GROUP if FOLD else BM
    active = tl.full((), True, tl.int1)
    if COMPACT:
        tile, batch, active = compact_ragged_tile_coords(tile, CUQ, BATCH, query_tile)
    q_start = tl.load(CUQ + batch)
    nq = tl.load(CUQ + batch + 1) - q_start
    if PAGED:
        k_start = 0
        nk = tl.load(USED + batch)
    else:
        k_start = tl.load(CUK + batch)
        nk = tl.load(CUK + batch + 1) - k_start
    rows = tile * BM + tl.arange(0, BM)
    m = rows // GROUP if FOLD else rows
    h = kv_head * GROUP + rows % GROUP if FOLD else tl.full((BM,), head, tl.int32)
    d = tl.arange(0, D)
    # One query attending to one key has unit softmax weight. Read actual
    # lengths on device: max_seqlen_k may be a padded capacity bound.
    single_key = tl.full((), False, tl.int1)
    if DECODE_FASTPATH and HEAD_DIM == 256 and FOLD:
        single_key = (nq == 1) & (nk == 1)
    empty_split = tl.full((), False, tl.int1)
    if DECODE_FASTPATH and HEAD_DIM == 256 and FOLD and KV_SPLITS > 1:
        blocks = tl.cdiv(nk, BN)
        empty_split = split_id * tl.cdiv(blocks, KV_SPLITS) >= blocks
    if empty_split:
        # Explicit split hints can greatly exceed the actual key tile count.
        # Initialize empty partials without loading Q/K/V or running dot products.
        if active & (tile * query_tile < nq):
            tl.store(
                O
                + split_id * OUT_SPLIT_STRIDE
                + (q_start + m[:, None]) * so
                + h[:, None] * ho
                + d[None, :],
                0.0,
                (m[:, None] < nq) & (d[None, :] < HEAD_DIM),
            )
            if WRITE_LSE:
                address = LSE + split_id * LSE_SPLIT_STRIDE + h * TOTAL_Q + q_start + m
                tl.store(address, float("-inf"), m < nq)
                tl.store(address + LSE_SPLIT_STRIDE // 2, 0.0, m < nq)
    elif single_key:
        if active & (tile == 0):
            if PAGED:
                page = tl.load(TABLE + batch * table_stride).to(tl.int64)
                v_row = page * pv
            else:
                v_row = k_start * sv
            value = tl.load(V + v_row + kv_head * hv + d, d < HEAD_DIM, 0)
            v_scale = tl.load(VS + batch * vs0 + kv_head * vs1)
            result = value.to(tl.float32) * v_scale
            result = tl.where(split_id == 0, result, 0.0)
            if WRITE_LSE:
                if PAGED:
                    k_row = page * pk
                else:
                    k_row = k_start * sk
                key = tl.load(K + k_row + kv_head * hk + d, d < HEAD_DIM, 0)
                query = tl.load(
                    Q + q_start * sq + h[:, None] * hq + d[None, :],
                    (rows[:, None] < GROUP) & (d[None, :] < HEAD_DIM),
                    0,
                )
                qs = tl.load(QS + batch * qs0 + h * qs1, rows < GROUP, 0)
                ks = tl.load(KS + batch * ks0 + kv_head * ks1)
                score = tl.sum(query.to(tl.int32) * key[None, :].to(tl.int32), 1).to(
                    tl.float32
                )
                score = score * (qs * ks * SCALE)
                if CAP > 0:
                    score = CAP * (2 / (1 + tl.exp(2 * (-score / CAP))) - 1)
                address = LSE + split_id * LSE_SPLIT_STRIDE + h * TOTAL_Q + q_start
                if KV_SPLITS > 1:
                    tl.store(
                        address,
                        tl.where(
                            split_id == 0, score * 1.4426950408889634, float("-inf")
                        ),
                        rows < GROUP,
                    )
                    tl.store(
                        address + LSE_SPLIT_STRIDE // 2,
                        tl.where(split_id == 0, 1.0, 0.0),
                        rows < GROUP,
                    )
                else:
                    tl.store(address, score, rows < GROUP)
            tl.store(
                O
                + split_id * OUT_SPLIT_STRIDE
                + q_start * so
                + h[:, None] * ho
                + d[None, :],
                tl.broadcast_to(result[None, :], (BM, D)),
                (rows[:, None] < GROUP) & (d[None, :] < HEAD_DIM),
            )
    else:
        if active & (tile * query_tile < nq):
            q = tl.load(
                Q + (q_start + m[:, None]) * sq + h[:, None] * hq + d[None, :],
                (m[:, None] < nq) & (d[None, :] < HEAD_DIM),
                0,
            )
            q_scale = tl.load(QS + batch * qs0 + h * qs1 + m // 128 * qs2, m < nq, 0)
            if not COMPACT and CAP <= 0 and (not HAS_ALIBI):
                q_scale = q_scale * (SCALE * 1.4426950408889634)
            maximum = tl.full((BM,), float("-inf"), tl.float32)
            denom = tl.full((BM,), 0, tl.float32)
            acc = tl.full((BM, D), 0, tl.float32)
            if HAS_ALIBI:
                slope = tl.load(ALIBI + batch * alibi_stride + h)
            first = 0
            end = nk
            if LEFT >= 0:
                first = tl.maximum(0, tile * query_tile + nk - nq - LEFT) // BN
            if CAUSAL:
                end = tl.minimum(end, (tile + 1) * query_tile + nk - nq)
            if RIGHT >= 0:
                end = tl.minimum(end, (tile + 1) * query_tile + nk - nq + RIGHT)
            use_dense: tl.constexpr = LEFT < 0 and RIGHT < 0
            end_block = tl.cdiv(tl.maximum(end, 0), BN)
            if use_dense:
                full_keys = nk
                if CAUSAL:
                    full_keys = tl.minimum(nk, tile * query_tile + nk - nq + 1)
                full_hi = tl.maximum(full_keys, 0) // BN
            for mask_phase in tl.static_range(2 if use_dense else 1):
                if use_dense:
                    begin_block = first if mask_phase == 0 else full_hi
                    stop_block = full_hi if mask_phase == 0 else end_block
                else:
                    (begin_block, stop_block) = (first, end_block)
                if KV_SPLITS > 1:
                    blocks_per_split = tl.cdiv(tl.cdiv(nk, BN), KV_SPLITS)
                    begin_block = tl.maximum(begin_block, split_id * blocks_per_split)
                    stop_block = tl.minimum(
                        stop_block, (split_id + 1) * blocks_per_split
                    )
                for start in range(begin_block, stop_block):
                    n = start * BN + tl.arange(0, BN)
                    if LOGICAL_KV:
                        k_row = batch * pk + n * sk
                        v_row = batch * pv + n * sv
                    elif PAGED:
                        if not use_dense or mask_phase == 1:
                            page = tl.load(
                                TABLE + batch * table_stride + n // PAGE, n < nk, 0
                            )
                        else:
                            page = tl.load(TABLE + batch * table_stride + n // PAGE)
                        # Physical cache pools can exceed 2**31 elements. Widen
                        # before multiplying; casting an overflowed offset is too late.
                        page = page.to(tl.int64)
                        k_row = page * pk + n % PAGE * sk
                        v_row = page * pv + n % PAGE * sv
                    else:
                        k_row = (k_start + n) * sk
                        v_row = (k_start + n) * sv
                    if not use_dense or mask_phase == 1:
                        k = tl.load(
                            K + k_row[None, :] + kv_head * hk + d[:, None],
                            (n[None, :] < nk) & (d[:, None] < HEAD_DIM),
                            0,
                        )
                    else:
                        k = tl.load(
                            K + k_row[None, :] + kv_head * hk + d[:, None],
                            d[:, None] < HEAD_DIM,
                            0,
                        )
                    descale_block = start * BN // 128
                    ks = tl.load(KS + batch * ks0 + kv_head * ks1 + descale_block * ks2)
                    vs = tl.load(VS + batch * vs0 + kv_head * vs1 + descale_block * vs2)
                    scores = tl.trans(
                        tl.dot(tl.trans(k), tl.trans(q), out_dtype=tl.int32)
                    ).to(tl.float32)
                    if not COMPACT and CAP <= 0 and (not HAS_ALIBI):
                        scores = scores * (q_scale * ks)[:, None]
                    else:
                        scores = scores * (q_scale * ks * SCALE)[:, None]
                    if CAP > 0:
                        scores = CAP * (2 / (1 + tl.exp(2 * (-scores / CAP))) - 1)
                    position = m + nk - nq
                    if HAS_ALIBI:
                        scores -= slope[:, None] * tl.abs(
                            position[:, None] - n[None, :]
                        )
                    if not use_dense or mask_phase == 1:
                        valid = n[None, :] < nk
                        if CAUSAL:
                            valid &= n[None, :] <= position[:, None]
                        if LEFT >= 0:
                            valid &= n[None, :] >= position[:, None] - LEFT
                        if RIGHT >= 0:
                            valid &= n[None, :] <= position[:, None] + RIGHT
                    if not (not COMPACT and CAP <= 0 and (not HAS_ALIBI)):
                        scores = scores * 1.4426950408889634
                    if not use_dense or mask_phase == 1:
                        scores = tl.where(valid, scores, float("-inf"))
                    alpha, probabilities, maximum, denom = online_softmax_stats(
                        scores, maximum, denom, 1.0, IS_BORDER=True
                    )
                    if not use_dense or mask_phase == 1:
                        v = tl.load(
                            V + v_row[:, None] + kv_head * hv + d[None, :],
                            (n[:, None] < nk) & (d[None, :] < HEAD_DIM),
                            0,
                        )
                    else:
                        v = tl.load(
                            V + v_row[:, None] + kv_head * hv + d[None, :],
                            d[None, :] < HEAD_DIM,
                            0,
                        )
                    p_hi = probabilities.to(tl.float16)
                    if vs2 == 0:
                        acc = tl.trans(
                            tl.dot(
                                tl.trans(v.to(tl.float16)),
                                tl.trans(p_hi),
                                tl.trans(acc * alpha[:, None]),
                            )
                        )
                    else:
                        partial = tl.trans(
                            tl.dot(
                                tl.trans(v.to(tl.float16)),
                                tl.trans(p_hi),
                                out_dtype=tl.float32,
                            )
                        )
                        acc = acc * alpha[:, None] + partial * vs
                    # Nearly equal probabilities can round to the same FP16
                    # value even when opposite V rows leave a nonzero result.
                    # Bound the normalized error by max |V| times the FP16
                    # unit roundoff plus one half-subnormal per key.
                    if 128.0 * tl.abs(vs) * (2.0**-11 + nk * 2.0**-25) > 0.01:
                        p_lo = (probabilities - p_hi.to(tl.float32)).to(tl.float16)
                        correction = tl.trans(
                            tl.dot(
                                tl.trans(v.to(tl.float16)),
                                tl.trans(p_lo),
                                out_dtype=tl.float32,
                            )
                        )
                        if vs2 == 0:
                            acc += correction
                        else:
                            acc += correction * vs
            if KV_SPLITS > 1:
                result = acc
            else:
                result = acc / tl.where(denom > 0, denom, 1)[:, None]
            if vs2 == 0:
                v_scale = tl.load(VS + batch * vs0 + kv_head * vs1, nk > 0, 0)
                result *= v_scale
            tl.store(
                O
                + split_id * OUT_SPLIT_STRIDE
                + (q_start + m[:, None]) * so
                + h[:, None] * ho
                + d[None, :],
                result,
                (m[:, None] < nq) & (d[None, :] < HEAD_DIM),
            )
            if WRITE_LSE:
                if KV_SPLITS > 1:
                    lse_address = (
                        LSE + split_id * LSE_SPLIT_STRIDE + h * TOTAL_Q + q_start + m
                    )
                    tl.store(lse_address, maximum, m < nq)
                    tl.store(lse_address + LSE_SPLIT_STRIDE // 2, denom, m < nq)
                else:
                    lse = tl.where(
                        denom > 0,
                        maximum * 0.6931471805599453 + tl.log(denom),
                        float("inf"),
                    )
                    tl.store(LSE + h * TOTAL_Q + q_start + m, lse, m < nq)


# W8A8 INT8 prefill and mixed attention with transposed or directly paged KV.
try:
    _GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
except AttributeError:
    _GET_RAW_STREAM = None

_FOUR_GIB = 1 << 32
_LOG2E = tl.constexpr(LOG2E)
_INV_127 = tl.constexpr(1.0 / 127.0)
_LOG2_127 = tl.constexpr(6.98868465423584)
_LN2 = tl.constexpr(0.6931471805599453)
_SAFE_1X_LIMIT = tl.constexpr(SAFE_1X_PV_VSCALE_LIMIT)
_PACK_MIN_Q = 256
_FAST_CACHE_MAX = 512
_PLAN_DNS = "B vt_qt dir_qt pack_min_q max_pack_blks use_vt".split()
_PK_DNS = "B b_steps pg_sz tbl_st num_blks kt kh kp vt vh vp".split()
_VT_DNS = (
    "B b_steps gqa is_paged wl wr total_q num_blks qs0 qs1 os0 os1 "
    "qd0 qd1 qd2 kd0 kd1 kd2 vd0 vd1 vd2"
).split()
_DIR_DNS = (
    "B b_steps gqa pg_sz splits write_lse has_al wl wr tbl_st total_q o_sp_st "
    "l_sp_st qs0 qs1 kt kh kp vt vh vp os0 os1 qd0 qd1 qd2 kd0 kd1 kd2 vd0 "
    "vd1 vd2 al0"
).split()
_MRG_DNS = "H B b_steps splits q_tile write_lse total_q dir_slots so ho".split()

_FAST_KERNEL_CACHE: dict[tuple[object, ...], tuple[object, object, object]] = {}
_DEV_CAPS: dict[int, tuple[bool, int, bool]] = {}
_PLAN_KW = {1: {"num_warps": 1, "num_stages": 1}, 4: {"num_warps": 4, "num_stages": 1}}
_PK_KW = {
    s: {"num_warps": 4, "num_stages": 1, "scenario": s} for s in ("", "noaddropt")
}
_CP_KW = {
    s: {"num_warps": 4, "num_stages": 1, "pipeline": "cpasync", "scenario": s}
    for s in ("", "noaddropt")
}
_MRG_KW = {"num_warps": 1, "num_stages": 1}


# Cached MetaX CommonIR TLE Layout Builders & Fast Launch Cache


@functools.lru_cache(maxsize=None)
def _make_prefill_qt_copy_layout(k_dim: int, bm: int, wn: int) -> object:
    """Coalesced 16-byte global-to-register Q^T [k_dim, bm] load for 1xWN warps."""
    regs = [[1, 0], [2, 0], [4, 0], [8, 0]]
    regs += [[64 << i, 0] for i in range((k_dim // 64).bit_length() - 1)]
    regs += [[0, (16 * wn) << i] for i in range((bm // (16 * wn)).bit_length() - 1)]
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [32, 0]]
    warps = [[0, 16 << i] for i in range(wn.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(regs, lanes, warps, [], [k_dim, bm])


@functools.lru_cache(maxsize=None)
def _make_prefill_v_lds_layout(bn: int, vdim: int, pv_wm: int, pv_wn: int) -> object:
    """Packed v4i8 LDS transpose layout for V[bn, vdim] -> V^T[vdim, bn]."""
    regs = [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0]]
    regs += [[64 << i, 0] for i in range((bn // 64).bit_length() - 1)]
    regs += [
        [0, (64 * pv_wm) << i] for i in range((vdim // (64 * pv_wm)).bit_length() - 1)
    ]
    lanes = [[0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [32, 0]]
    nw = [[0, 0] for _ in range(pv_wn.bit_length() - 1)]
    mw = [[0, 64 << i] for i in range(pv_wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(regs, lanes, nw + mw, [], [bn, vdim])


@functools.lru_cache(maxsize=None)
def _make_pv_scale_layout(bm: int, pv_wm: int, pv_wn: int) -> object:
    """Build [1, bm] linear layout matching PV_MMA dim-1 for scale broadcast."""
    regs = [
        [0, (16 * pv_wn) << i] for i in range((bm // (16 * pv_wn)).bit_length() - 1)
    ]
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 0], [0, 0]]
    nw = [[0, 16 << i] for i in range(pv_wn.bit_length() - 1)]
    mw = [[0, 0] for _ in range(pv_wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(regs, lanes, nw + mw, [], [1, bm])


@functools.lru_cache(maxsize=None)
def _get_vt_layouts(bm: int, num_warps: int) -> tuple[object, ...]:
    """Return cached (MMA, QK_LIN, QT_COPY, K_SH, VT_SH, OUT_SH) for VT-pi."""
    return (
        tle.gpu.metax.MmaEncoding((2, 0), (1, num_warps), (1, 1, 16)),
        make_mma_out_lin(64, bm, 1, num_warps),
        _make_prefill_qt_copy_layout(128, bm, num_warps),
        make_swizzled_shared_layout(16, 2, 8),
        make_swizzled_shared_layout(16, 2, 4),
        make_swizzled_shared_layout(8, 1, 8),
    )


@functools.lru_cache(maxsize=None)
def _get_direct_layouts(d_chunk: int, bm: int, pv_wm: int) -> tuple[object, ...]:
    """Return cached layouts for direct-paged 4-warp BN=64 pure-TLE kernel."""
    pv_wn = 4 // pv_wm
    return (
        tle.gpu.metax.MmaEncoding((2, 0), (1, 4), (1, 1, 16)),
        tle.gpu.metax.MmaEncoding((2, 0), (pv_wm, pv_wn), (1, 1, 16)),
        _make_prefill_qt_copy_layout(d_chunk, bm, 4),
        make_swizzled_shared_layout(16, 2, 4 if d_chunk == 64 else 8),
        _make_prefill_v_lds_layout(64, d_chunk, pv_wm, pv_wn),
        make_swizzled_shared_layout(16, 2, 4),
        make_swizzled_shared_layout(1, 1, 1),
        _make_pv_scale_layout(bm, pv_wm, pv_wn),
        make_swizzled_shared_layout(8, 1, 8),
    )


def _stream_ptr(dev_idx: int) -> int:
    if _GET_RAW_STREAM is not None:
        return int(_GET_RAW_STREAM(dev_idx))
    return int(torch.cuda.current_stream(dev_idx).cuda_stream)


def _dev_caps(dev_idx: int) -> tuple[bool, int, bool]:
    caps = _DEV_CAPS.get(dev_idx)
    if caps is None:
        ok = has_metax_commonir_tle() and is_supported_metax_device(dev_idx)
        caps = (
            ok,
            get_num_sms(dev_idx) if ok else 0,
            has_metax_iglp() if ok else False,
        )
        _DEV_CAPS[dev_idx] = caps
    return caps


def _aligned_byte_span(t: torch.Tensor, es: int) -> int:
    """Return byte span if 16B base/stride aligned, else -1."""
    if t.stride(-1) != 1 or (t.data_ptr() & 15) != 0:
        return -1
    sh, st = t.shape, t.stride()
    last = sh[-1] - 1
    for i in range(len(sh) - 1):
        sz = sh[i]
        if sz > 1:
            s = st[i]
            if ((s * es) & 15) != 0:
                return -1
            last += (sz - 1) * s
    return (last + 1) * es if t.numel() > 0 else 0


def _ds3(t: torch.Tensor) -> tuple[int, int, int]:
    sh, st = t.shape, t.stride()
    return (
        0 if sh[0] == 1 else st[0],
        0 if sh[1] == 1 else st[1],
        0 if sh[2] == 1 else st[2],
    )


def _align_bits(tensors: tuple[torch.Tensor, ...]) -> int:
    m = 0
    for i, t in enumerate(tensors):
        if (t.data_ptr() & 15) == 0:
            m |= 1 << i
    return m


def _i64_bits(vals: tuple[object, ...]) -> int:
    m = 0
    for i, a in enumerate(vals):
        if isinstance(a, int) and not isinstance(a, bool) and abs(a) >= 2147483648:
            m |= 1 << i
    return m


def _fast_launch(
    kernel: object,
    key: tuple[object, ...],
    gx: int,
    gy: int,
    gz: int,
    stream_ptr: int,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    allow_fast: bool,
) -> None:
    """Invoke a Triton kernel via cached CompiledKernel.run when hooks are idle."""
    if allow_fast:
        cached = _FAST_KERNEL_CACHE.get(key)
        if cached is not None:
            run_fn, func, meta = cached
            run_fn(gx, gy, gz, stream_ptr, func, meta, None, None, None, *args)
            return
    grid = (gx, gy, gz)
    if not allow_fast:
        kernel[grid](*args, **kwargs)
        return
    try:
        ck = kernel.fn[grid](*args, **kwargs)
        entry = (ck.run, ck.function, ck.packed_metadata)
    except AttributeError:
        kernel[grid](*args, **kwargs)
        return
    if len(_FAST_KERNEL_CACHE) >= _FAST_CACHE_MAX:
        _FAST_KERNEL_CACHE.clear()
    _FAST_KERNEL_CACHE[key] = entry


# GPU Batch Planner (Selective VT-pi + Direct Worklists, Zero Host Sync)


@libentry()
@triton.jit(do_not_specialize=_PLAN_DNS)
def build_prefill_plan_kernel(
    CUQ,
    CUK,
    USED,
    SortedBid,
    VtTileEnd,
    VtReqTiles,
    VtKvStart,
    VtKvEnd,
    DirTileEnd,
    DirReqTiles,
    B,
    vt_qt,
    dir_qt,
    pack_min_q,
    max_pack_blks,
    use_vt,
    PCFG: tl.constexpr,
):
    """Sort requests by workload and emit disjoint VT-pi and direct worklists.

    PCFG = (B_PAD, PAGED).
    """
    B_PAD: tl.constexpr = PCFG[0]
    PAGED: tl.constexpr = PCFG[1]

    b = tl.arange(0, B_PAD)
    valid = b < B
    nq = tl.where(valid, tl.load(CUQ + b + 1, valid, 0) - tl.load(CUQ + b, valid, 0), 0)
    if PAGED:
        nk = tl.load(USED + b, valid, 0)
    else:
        nk = tl.where(
            valid, tl.load(CUK + b + 1, valid, 0) - tl.load(CUK + b, valid, 0), 0
        )

    elig = valid & (nq >= pack_min_q) & (use_vt != 0)
    w_hi = tl.full((B_PAD,), 1 << 48, tl.int64) + nq.to(tl.int64) * nk.to(tl.int64)
    work = tl.where(elig, w_hi, tl.where(valid & (nq > 0), nk.to(tl.int64) + 1, 0))
    sorted_keys = tl.sort(work * B_PAD + b.to(tl.int64), descending=True)
    sb = (sorted_keys % B_PAD).to(tl.int32)
    sb_ok = (sorted_keys // B_PAD) > 0
    sb_s = tl.where(sb_ok, sb, 0)

    s_nq = tl.where(
        sb_ok, tl.load(CUQ + sb_s + 1, sb_ok, 0) - tl.load(CUQ + sb_s, sb_ok, 0), 0
    )
    if PAGED:
        s_nk = tl.load(USED + sb_s, sb_ok, 0)
    else:
        s_nk = tl.where(
            sb_ok, tl.load(CUK + sb_s + 1, sb_ok, 0) - tl.load(CUK + sb_s, sb_ok, 0), 0
        )

    s_elig = sb_ok & (s_nq >= pack_min_q) & (use_vt != 0)
    s_blks = tl.where(s_elig, tl.cdiv(s_nk, 64), 0)
    in_vt = s_elig & (tl.cumsum(s_blks, axis=0) <= max_pack_blks)

    vt_blks = tl.where(in_vt, s_blks, 0)
    vt_kv_end = tl.cumsum(vt_blks, axis=0)
    vt_rt = tl.where(in_vt, tl.cdiv(s_nq, vt_qt), 0)
    dir_rt = tl.where(sb_ok & (~in_vt), tl.cdiv(s_nq, dir_qt), 0)

    tl.store(SortedBid + b, sb, mask=valid)
    tl.store(VtTileEnd + b, tl.cumsum(vt_rt, axis=0), mask=valid)
    tl.store(VtReqTiles + b, vt_rt, mask=valid)
    tl.store(VtKvStart + b, vt_kv_end - vt_blks, mask=valid)
    tl.store(VtKvEnd + b, vt_kv_end, mask=valid)
    tl.store(DirTileEnd + b, tl.cumsum(dir_rt, axis=0), mask=valid)
    tl.store(DirReqTiles + b, dir_rt, mask=valid)


# Shared Device Helpers (Async Copy, MMA, Task/KV Indexing, Softmax, Epilogue)


@triton.jit
def _cp(src, sm, R: tl.constexpr, C: tl.constexpr):
    tle.gpu.copy(src, sm, (R, C), is_async=True)


@triton.jit
def _cp_m(src, sm, R: tl.constexpr, C: tl.constexpr, msk, DO_MASK: tl.constexpr):
    if DO_MASK:
        tle.gpu.copy(src, sm, (R, C), mask=msk, is_async=True)
    else:
        tle.gpu.copy(src, sm, (R, C), is_async=True)


@triton.jit
def _mma_i8(a, b, acc, MMA: tl.constexpr):
    return tle.gpu.set_layout(tl.dot(a, b, acc, out_dtype=tl.int32), MMA)


@triton.jit
def _mma_sm(sm, b, acc, OP_A: tl.constexpr, MMA: tl.constexpr):
    return _mma_i8(tle.gpu.set_layout(sm.load(), OP_A), b, acc, MMA)


@triton.jit
def _load_qt(Q, q_row, d_off, valid, QT_COPY: tl.constexpr, QK_OP_B: tl.constexpr):
    ptr = tle.gpu.set_layout(Q + q_row[None, :] + d_off[:, None], QT_COPY)
    return tle.gpu.set_layout(tl.load(ptr, mask=valid[None, :], other=0), QK_OP_B)


@triton.jit
def _ld_pg(tbl, idx, cond, BND: tl.constexpr):
    return tl.load(tbl + idx, mask=cond, other=0) if BND else tl.load(tbl + idx)


@triton.jit
def _bsearch_prefix(target, PrefixEnd, B, b_steps):
    lo, hi = 0, B - 1
    for _ in tl.range(0, b_steps, loop_unroll_factor=1):
        mid = (lo + hi) >> 1
        go_r = tl.load(PrefixEnd + mid) <= target
        lo = tl.where(go_r, mid + 1, lo)
        hi = tl.where(go_r, hi, mid)
    return tl.minimum(lo, B - 1)


@triton.jit
def _resolve_task(
    task_pid, ptrs, b_info, q_tile, USE_PLAN: tl.constexpr, REV: tl.constexpr
):
    """Map linear task_pid to (pos, bid, m_block, valid) without host sync."""
    SortedBid, PrefixEnd, ReqTiles, CUQ = ptrs
    B, b_steps = b_info
    if not USE_PLAN:
        rt = tl.cdiv(tl.load(CUQ + 1) - tl.load(CUQ), q_tile)
        mb = (rt - 1 - task_pid) if REV else task_pid
        return 0, 0, tl.maximum(mb, 0), task_pid < rt
    valid = task_pid < tl.load(PrefixEnd + B - 1)
    pos = _bsearch_prefix(task_pid, PrefixEnd, B, b_steps)
    bid = tl.load(SortedBid + pos)
    rt = tl.load(ReqTiles + pos)
    lt = task_pid - (tl.load(PrefixEnd + pos) - rt)
    mb = (rt - 1 - lt) if REV else lt
    return pos, bid, tl.maximum(mb, 0), valid


@triton.jit
def _load_bc_sc(ptr, stride, nk, PER_BLK: tl.constexpr):
    m = ((stride == 0) & (nk > 0)) if PER_BLK else (nk > 0)
    return tl.load(ptr, mask=m, other=1.0 if PER_BLK else 0.0)


@triton.jit
def _load_blk_sc(base_sc, ptr, blk_i, stride, PER_BLK: tl.constexpr, fallback):
    if not PER_BLK:
        return fallback
    res = fallback
    if stride != 0:
        res = base_sc * tl.load(ptr + blk_i.to(tl.int64) * stride)
    return res


@triton.jit
def _resolve_kv_rows(
    kv_in,
    KV_MODE: tl.constexpr,
    BND: tl.constexpr,
    I32_KV: tl.constexpr,
    SAME_KV: tl.constexpr,
):
    """Resolve K and V row offsets (int32 fast or int64 safe) for a 64-token tile.

    KV_MODE: -1=contiguous, 16=paged(16), 32=paged(32), 0=generic paged.
    """
    tbl, k_start, start_n, nk, tok, kv_st, pg_sz = kv_in
    pk, sk, pv, sv = kv_st
    col = start_n + tok
    if KV_MODE < 0:
        pos = tl.where(col < nk, k_start + col, 0) if BND else (k_start + col)
        pi = pos if I32_KV else pos.to(tl.int64)
        ko = tl.multiple_of(pi * sk, 16)
        return ko, (ko if SAME_KV else tl.multiple_of(pi * sv, 16))
    if KV_MODE == 32:
        vp = start_n // 32
        pg0, pg1 = _ld_pg(tbl, vp, start_n < nk, BND), _ld_pg(
            tbl, vp + 1, start_n + 32 < nk, BND
        )
        pg, off = tl.where(tok < 32, pg0, pg1), tok & 31
    elif KV_MODE == 16:
        vp = start_n // 16
        pg0 = _ld_pg(tbl, vp, start_n < nk, BND)
        pg1 = _ld_pg(tbl, vp + 1, start_n + 16 < nk, BND)
        pg2 = _ld_pg(tbl, vp + 2, start_n + 32 < nk, BND)
        pg3 = _ld_pg(tbl, vp + 3, start_n + 48 < nk, BND)
        sl = tok >> 4
        pg = tl.where(sl < 2, tl.where(sl == 0, pg0, pg1), tl.where(sl == 2, pg2, pg3))
        off = tok & 15
    else:
        pg, off = _ld_pg(tbl, col // pg_sz, col < nk, BND), col % pg_sz
    pg_i = pg if I32_KV else pg.to(tl.int64)
    off_i = off if I32_KV else off.to(tl.int64)
    ko = tl.multiple_of(pg_i * pk + off_i * sk, 16)
    return ko, (ko if SAME_KV else tl.multiple_of(pg_i * pv + off_i * sv, 16))


@triton.jit
def _need_2x_vscale(vs_ptr, PER_BLK: tl.constexpr, vs2, nk, k_lo, k_hi):
    """Return True if any active v_descale in [k_lo, k_hi) exceeds 1x safe bound."""
    if not PER_BLK:
        v = tl.load(vs_ptr, mask=nk > 0, other=0.0)
        return (tl.abs(v) > _SAFE_1X_LIMIT) | (v != v)
    if vs2 == 0:
        v = tl.load(vs_ptr, mask=nk > 0, other=0.0)
        return (tl.abs(v) > _SAFE_1X_LIMIT) | (v != v)
    big = 0
    if nk > 0 and k_hi > k_lo:
        for db in tl.range(
            k_lo // 128, tl.cdiv(tl.minimum(nk, k_hi), 128), loop_unroll_factor=1
        ):
            v = tl.load(vs_ptr + db.to(tl.int64) * vs2)
            big = tl.where((tl.abs(v) > _SAFE_1X_LIMIT) | (v != v), 1, big)
    return big != 0


@triton.jit
def _pi_pt(q_i8, QK_LIN: tl.constexpr, PV_OP_B: tl.constexpr, BM: tl.constexpr):
    """Zero-SMEM register bit-swap mapping QK_MMA (64, BM) to pi-ordered PV_OP_B."""
    t = (
        tle.gpu.set_layout(q_i8, QK_LIN)
        .reshape(4, 4, 4, BM)
        .permute(1, 0, 2, 3)
        .reshape(64, BM)
    )
    return tle.gpu.set_layout(t, PV_OP_B)


@triton.jit
def _store_epi_clean(
    acc,
    out_sc,
    O,
    o_rows,
    valid,
    d_base,
    d_off,
    BM: tl.constexpr,
    DC: tl.constexpr,
    OUT_SH: tl.constexpr,
):
    """Transpose (DC, BM) via SMEM and write coalesced 16B output rows."""
    o_sm = tle.gpu.alloc((BM, DC), O.dtype.element_ty, layout=OUT_SH)
    o_sm.store(tl.trans((acc * out_sc).to(O.dtype.element_ty)))
    tle.gpu.metax.barrier_shared()
    tl.store(
        O + o_rows[:, None] + (d_base + d_off[None, :]),
        o_sm.load(),
        mask=valid[:, None],
    )
    tle.gpu.metax.barrier_shared()


@triton.jit
def _softmax_quant_64(
    s_in,
    DO_MASK: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
    PV_MODE: tl.constexpr,
):
    """Algebraic online softmax (PV_MODE=0) or 14-bit (PV_MODE=1) for a 64-key tile."""
    qk, eff_sc, rmax, rden, col, pos, nk, slope, w_mods = s_in
    wl, wr, scap, has_al = w_mods
    if not DO_MASK and not HAS_MODS and PV_MODE == 0:
        pmax = tl.max(qk, axis=0).to(tl.float32) * eff_sc
        nmax = tl.maximum(rmax, pmax)
        alpha, tile_sc = tl.exp2(rmax - nmax), tl.exp2(pmax - nmax) * _INV_127
        qf = tl.exp2(
            tl.fma(qk.to(tl.float32), eff_sc[None, :], (_LOG2_127 - pmax)[None, :])
        )
        rden = tl.fma(rden, alpha, tl.sum(qf, axis=0) * tile_sc)
        q_hi = tl.fma(qf, 1.0, 0.499).to(tl.int32).to(tl.int8)
        return nmax, rden, alpha, tile_sc, q_hi, q_hi

    scores = qk.to(tl.float32) * eff_sc[None, :]
    if HAS_MODS:
        if scap > 0.0:
            scores = scap * (2.0 / (1.0 + tl.exp(2.0 * (-scores / scap))) - 1.0)
        if has_al != 0:
            scores = scores - slope[None, :] * tl.abs(pos[None, :] - col[:, None]).to(
                tl.float32
            )
        if (scap > 0.0) or (has_al != 0):
            scores = scores * _LOG2E
    if DO_MASK:
        valid = col[:, None] < nk
        if CAUSAL:
            valid = valid & (col[:, None] <= pos[None, :])
        if HAS_MODS:
            valid = valid & ((wl < 0) | (col[:, None] >= pos[None, :] - wl))
            valid = valid & ((wr < 0) | (col[:, None] <= pos[None, :] + wr))
        scores = tl.where(valid, scores, -float("inf"))

    pmax = tl.max(scores, axis=0)
    nmax = tl.maximum(rmax, pmax)
    safe_n = tl.where(nmax == -float("inf"), 0.0, nmax)
    safe_p = tl.where(pmax == -float("inf"), 0.0, pmax)
    alpha = tl.exp2(rmax - safe_n)
    if PV_MODE == 0:
        tile_sc = tl.exp2(pmax - safe_n) * _INV_127
        qf = tl.exp2(scores + (_LOG2_127 - safe_p)[None, :])
        rden = tl.fma(rden, alpha, tl.sum(qf, axis=0) * tile_sc)
        q_hi = tl.fma(qf, 1.0, 0.499).to(tl.int32).to(tl.int8)
        return nmax, rden, alpha, tile_sc, q_hi, q_hi

    probs = tl.exp2(scores - safe_n[None, :])
    rden = tl.fma(rden, alpha, tl.sum(probs, axis=0))
    pscale = tl.maximum(tl.exp2(pmax - safe_n) * _INV_127, 1e-30)
    sp = probs * (1.0 / pscale)[None, :]
    q_hi_i = tl.minimum(sp + 0.5, 127.0).to(tl.int32)
    rf = tl.floor((sp - q_hi_i.to(tl.float32)) * 127.0 + 0.5)
    q_lo = tl.maximum(tl.minimum(rf, 127.0), -127.0).to(tl.int32).to(tl.int8)
    return nmax, rden, alpha, pscale, q_hi_i.to(tl.int8), q_lo


@triton.jit
def _vt_softmax_pair(
    qk0,
    qk1,
    pmax0_i,
    eff_sc,
    rmax,
    rden,
    BM: tl.constexpr,
    QK_LIN: tl.constexpr,
    PV_OP_B: tl.constexpr,
):
    """Algebraic online softmax + 1x INT8 pi-P for a fused 128-token (2x64) pair."""
    pmax = tl.maximum(pmax0_i, tl.max(qk1, axis=0)).to(tl.float32) * eff_sc
    nmax = tl.maximum(rmax, pmax)
    alpha = tl.exp2(rmax - nmax)
    tile_sc = tl.exp2(pmax - nmax) * _INV_127
    q_bias = _LOG2_127 - pmax
    qf0 = tl.exp2(tl.fma(qk0.to(tl.float32), eff_sc[None, :], q_bias[None, :]))
    s0 = tl.sum(qf0, axis=0)
    pt0 = _pi_pt(tl.fma(qf0, 1.0, 0.499).to(tl.int32).to(tl.int8), QK_LIN, PV_OP_B, BM)
    qf1 = tl.exp2(tl.fma(qk1.to(tl.float32), eff_sc[None, :], q_bias[None, :]))
    rden = tl.fma(rden, alpha, (s0 + tl.sum(qf1, axis=0)) * tile_sc)
    pt1 = _pi_pt(tl.fma(qf1, 1.0, 0.499).to(tl.int32).to(tl.int8), QK_LIN, PV_OP_B, BM)
    return nmax, rden, alpha, tile_sc, pt0, pt1


@triton.jit
def _clamp_kv(lo_p, hi_p, nk, wl, wr, CAUSAL: tl.constexpr, HAS_WIN: tl.constexpr):
    hi = tl.minimum(nk, hi_p + 1) if CAUSAL else nk
    if HAS_WIN:
        hi = tl.where(wr >= 0, tl.minimum(hi, hi_p + wr + 1), hi)
    hi = tl.maximum(hi, 0)
    lo = tl.where(wl >= 0, tl.maximum(lo_p - wl, 0), 0) if HAS_WIN else 0
    return tl.minimum(lo, hi), hi


@triton.jit
def _vt_bounds(
    min_q, max_q, nk, nq, wl, wr, CAUSAL: tl.constexpr, HAS_WIN: tl.constexpr
):
    """Compute [k_lo, k_hi), [blk_s, blk_e), and unmasked BN=128 range."""
    min_p, max_p = min_q + nk - nq, max_q + nk - nq
    k_lo, k_hi = _clamp_kv(min_p, max_p, nk, wl, wr, CAUSAL, HAS_WIN)
    blk_s = k_lo // 64
    blk_e = tl.where(k_hi > k_lo, tl.cdiv(k_hi, 64), blk_s)
    f_lo, f_hi = _clamp_kv(max_p, min_p, nk, wl, wr, CAUSAL, HAS_WIN)
    fs, fe = tl.cdiv(f_lo, 128), f_hi // 128
    ok = fe > fs
    return k_lo, k_hi, blk_s, blk_e, tl.where(ok, fs, 0), tl.where(ok, fe, 0)


@triton.jit
def _vt_pv_64(
    vt_sm,
    p_arg,
    ROWS: tl.constexpr,
    BM: tl.constexpr,
    PV_MODE: tl.constexpr,
    PV_OP_A: tl.constexpr,
    MMA: tl.constexpr,
):
    """Single-chunk (ROWS, BM) INT8 PV accumulation for masked/2x-PV blocks."""
    pt_hi, pt_lo, acc, alpha, pv_sc = p_arg
    vt = tle.gpu.set_layout(vt_sm.load(), PV_OP_A)
    pv = _mma_i8(vt, pt_hi, tl.zeros((ROWS, BM), tl.int32), MMA).to(tl.float32)
    if PV_MODE == 1:
        pv_lo = _mma_i8(vt, pt_lo, tl.zeros((ROWS, BM), tl.int32), MMA).to(tl.float32)
        pv = tl.fma(pv_lo, _INV_127, pv)
    return tl.fma(pv, pv_sc[None, :], acc * alpha[None, :])


@triton.jit
def _vt_pv2(
    v0,
    v1,
    pt0,
    pt1,
    R: tl.constexpr,
    BM: tl.constexpr,
    OP_A: tl.constexpr,
    MMA: tl.constexpr,
):
    pvi = _mma_sm(v0, pt0, tl.zeros((R, BM), tl.int32), OP_A, MMA)
    return _mma_sm(v1, pt1, pvi, OP_A, MMA).to(tl.float32)


@triton.jit
def _cp_k2_128(kc_h, blk0, n64, d128, k_sm0, k_sm1):
    off = n64[:, None] * 128 + d128[None, :]
    _cp(kc_h + blk0.to(tl.int64) * 8192 + off, k_sm0, 64, 128)
    _cp(kc_h + (blk0 + 1).to(tl.int64) * 8192 + off, k_sm1, 64, 128)


@triton.jit
def _cp_k_256(kc_h, blk, n64, d128, k_sm0, k_sm1):
    kp = kc_h + blk.to(tl.int64) * 16384 + n64[:, None] * 256 + d128[None, :]
    _cp(kp, k_sm0, 64, 128)
    _cp(kp + 128, k_sm1, 64, 128)


# Fast 3D-Grid Coalesced INT8 K + pi(64)-Transposed V Packer


@libentry()
@triton.jit(do_not_specialize=_PK_DNS)
def pack_kv_t_kernel(
    K,
    V,
    KC,
    VT,
    CUK,
    USED,
    TABLE,
    SortedBid,
    VtKvStart,
    VtKvEnd,
    B,
    b_steps,
    pg_sz,
    tbl_st,
    num_blks,
    kt,
    kh,
    kp,
    vt,
    vh,
    vp,
    KCFG: tl.constexpr,
):
    """Pack paged/contiguous INT8 K -> [Hkv, N, 64, D] and V -> [Hkv, N, D, pi(64)].

    KCFG = (HEAD_DIM, KV_MODE, USE_PLAN).
    """
    HEAD_DIM: tl.constexpr = KCFG[0]
    KV_MODE: tl.constexpr = KCFG[1]
    blk, kv_head, d_blk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if KCFG[2]:
        if blk >= tl.load(VtKvEnd + B - 1):
            return
        pos = _bsearch_prefix(blk, VtKvEnd, B, b_steps)
        bid = tl.load(SortedBid + pos)
        local_blk = blk - tl.load(VtKvStart + pos)
    else:
        bid, local_blk = 0, blk

    if KV_MODE >= 0:
        k_start, nk = 0, tl.load(USED + bid)
    else:
        k_start = tl.load(CUK + bid)
        nk = tl.load(CUK + bid + 1) - k_start
    start_n = local_blk * 64
    if start_n >= nk:
        return

    n = tl.arange(0, 64)
    valid = (start_n + n) < nk
    kv_in = (
        TABLE + bid.to(tl.int64) * tbl_st,
        k_start,
        start_n,
        nk,
        n,
        (kp, kt, vp, vt),
        pg_sz,
    )
    k_row, v_row = _resolve_kv_rows(kv_in, KV_MODE, True, False, False)
    d_off = d_blk * 64 + tl.arange(0, 64)
    kh_o = tl.multiple_of(kv_head.to(tl.int64) * kh, 16)
    vh_o = tl.multiple_of(kv_head.to(tl.int64) * vh, 16)
    kt_v = tl.load(K + kh_o + k_row[:, None] + d_off[None, :], valid[:, None], 0)
    kc_base = KC + (kv_head.to(tl.int64) * num_blks + blk) * (64 * HEAD_DIM)
    tl.store(kc_base + n[:, None] * HEAD_DIM + d_off[None, :], kt_v)

    vt_v = tl.load(V + vh_o + v_row[:, None] + d_off[None, :], valid[:, None], 0)
    vt_p = vt_v.reshape(4, 4, 4, 64).permute(1, 0, 2, 3).reshape(64, 64)
    vt_base = VT + (kv_head.to(tl.int64) * num_blks + blk) * (HEAD_DIM * 64)
    tl.store(vt_base + d_off[:, None] * 64 + n[None, :], tl.trans(vt_p))


# Unified Pure-TLE VT-pi gvmcnt(0)-Optimal Kernel (D=128 2-Bar & D=256 5-Bar)


@triton.jit
def _vt_masked_loop(
    rng,
    ctx,
    k_sm0,
    k_sm1,
    vt_sm00,
    vt_sm01,
    vt_sm0,
    vt_sm1,
    state,
    CFG: tl.constexpr,
    MMA: tl.constexpr,
    QK_LIN: tl.constexpr,
    PV_MODE: tl.constexpr,
):
    """Masked or 2x-PV BN=64 loop for both D=128 and D=256 VT-pi."""
    BM: tl.constexpr = CFG[1]
    SPLIT_D64: tl.constexpr = CFG[4]
    HEAD_DIM: tl.constexpr = CFG[5]
    CAUSAL: tl.constexpr = CFG[6]
    HAS_WIN: tl.constexpr = CFG[7]
    PER_BLK_SC: tl.constexpr = CFG[8]
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, MMA)

    blk_lo, blk_hi = rng
    ctx1, ctx2, ctx3 = ctx
    kc_h, vt_h, qt0, qt1, qs_sc, eff_c = ctx1
    ks_p, vs_p, nk, pos, n64, d64, d128 = ctx2
    kd2, vd2, w_mods = ctx3
    rmax, rden, acc0, acc1 = state
    z_slope = tl.zeros((BM,), tl.float32)

    for blk in tl.range(blk_lo, blk_hi, loop_unroll_factor=1):
        kb = kc_h + blk.to(tl.int64) * (64 * HEAD_DIM)
        vb = vt_h + blk.to(tl.int64) * (HEAD_DIM * 64)
        _cp(kb + n64[:, None] * HEAD_DIM + d128[None, :], k_sm0, 64, 128)
        if HEAD_DIM == 256:
            _cp(kb + n64[:, None] * 256 + 128 + d128[None, :], k_sm1, 64, 128)
            _cp(vb + d128[:, None] * 64 + n64[None, :], vt_sm0, 128, 64)
            _cp(vb + (128 + d128[:, None]) * 64 + n64[None, :], vt_sm1, 128, 64)
        elif SPLIT_D64:
            _cp(vb + d64[:, None] * 64 + n64[None, :], vt_sm00, 64, 64)
            _cp(vb + (64 + d64[:, None]) * 64 + n64[None, :], vt_sm01, 64, 64)
        else:
            _cp(vb + d128[:, None] * 64 + n64[None, :], vt_sm0, 128, 64)
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()

        db = blk // 2
        eff_sc = _load_blk_sc(qs_sc, ks_p, db, kd2, PER_BLK_SC, eff_c)
        qk = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
        if HEAD_DIM == 256:
            qk = _mma_sm(k_sm1, qt1, qk, QK_OP_A, MMA)

        s_in = (qk, eff_sc, rmax, rden, blk * 64 + n64, pos, nk, z_slope, w_mods)
        rmax, rden, alpha, tile_sc, q_hi, q_lo = _softmax_quant_64(
            s_in, True, CAUSAL, HAS_WIN, PV_MODE
        )
        pt_hi = _pi_pt(q_hi, QK_LIN, PV_OP_B, BM)
        pt_lo = _pi_pt(q_lo, QK_LIN, PV_OP_B, BM) if PV_MODE == 1 else pt_hi
        pv_sc = _load_blk_sc(tile_sc, vs_p, db, vd2, PER_BLK_SC, tile_sc)
        p0 = (pt_hi, pt_lo, acc0, alpha, pv_sc)
        p1 = (pt_hi, pt_lo, acc1, alpha, pv_sc)
        if HEAD_DIM == 256:
            acc0 = _vt_pv_64(vt_sm0, p0, 128, BM, PV_MODE, PV_OP_A, MMA)
            acc1 = _vt_pv_64(vt_sm1, p1, 128, BM, PV_MODE, PV_OP_A, MMA)
        elif SPLIT_D64:
            acc0 = _vt_pv_64(vt_sm00, p0, 64, BM, PV_MODE, PV_OP_A, MMA)
            acc1 = _vt_pv_64(vt_sm01, p1, 64, BM, PV_MODE, PV_OP_A, MMA)
        else:
            acc0 = _vt_pv_64(vt_sm0, p0, 128, BM, PV_MODE, PV_OP_A, MMA)
        tle.gpu.metax.barrier_shared()
    return rmax, rden, acc0, acc1


@libentry()
@triton.jit(do_not_specialize=_VT_DNS)
def int8_vt_prefill_kernel(
    Q,
    KC,
    VT,
    O,
    LSE,
    CUQ,
    CUK,
    USED,
    QS,
    KS,
    VS,
    SortedBid,
    VtTileEnd,
    VtReqTiles,
    VtKvStart,
    B,
    b_steps,
    gqa,
    is_paged,
    sm_sc,
    wl,
    wr,
    total_q,
    num_blks,
    qs0,
    qs1,
    os0,
    os1,
    qd0,
    qd1,
    qd2,
    kd0,
    kd1,
    kd2,
    vd0,
    vd1,
    vd2,
    CFG: tl.constexpr,
    MMA: tl.constexpr,
    QK_LIN: tl.constexpr,
    QT_COPY: tl.constexpr,
    K_SH: tl.constexpr,
    VT_SH: tl.constexpr,
    OUT_SH: tl.constexpr,
):
    """Unified VT-pi gvmcnt(0)-optimal kernel (D=128 2-bar, D=256 5-bar).

    CFG = (PG, BM, USE_PLAN, USE_IGLP, SPLIT_D64, D, CAUSAL, WIN, PER_BLK, PV, LSE).
    """
    PG: tl.constexpr = CFG[0]
    BM: tl.constexpr = CFG[1]
    USE_PLAN: tl.constexpr = CFG[2]
    USE_IGLP: tl.constexpr = CFG[3]
    SPLIT_D64: tl.constexpr = CFG[4]
    HEAD_DIM: tl.constexpr = CFG[5]
    CAUSAL: tl.constexpr = CFG[6]
    HAS_WIN: tl.constexpr = CFG[7]
    PER_BLK_SC: tl.constexpr = CFG[8]
    PV_MODE: tl.constexpr = CFG[9]
    Q_TILE: tl.constexpr = BM // PG
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, MMA)

    head_pid, task_pid = tl.program_id(0), tl.program_id(1)
    kv_head = (head_pid * PG) // gqa
    if PV_MODE == 1 and not PER_BLK_SC:
        v0 = tl.load(VS + kv_head.to(tl.int64) * vd1, mask=vd0 == 0, other=0.0)
        if (vd0 == 0) & (tl.abs(v0) <= _SAFE_1X_LIMIT) & (v0 == v0):
            return
    if USE_PLAN and task_pid >= tl.load(VtTileEnd + B - 1):
        return
    vp_t = (SortedBid, VtTileEnd, VtReqTiles, CUQ)
    pos, bid, m_blk, ok = _resolve_task(
        task_pid, vp_t, (B, b_steps), Q_TILE, USE_PLAN, CAUSAL
    )
    if not ok:
        return

    ks_p = KS + bid.to(tl.int64) * kd0 + kv_head.to(tl.int64) * kd1
    vs_p = VS + bid.to(tl.int64) * vd0 + kv_head.to(tl.int64) * vd1
    if PV_MODE == 1 and not PER_BLK_SC and USE_PLAN:
        v0 = tl.load(vs_p)
        if (tl.abs(v0) <= _SAFE_1X_LIMIT) & (v0 == v0):
            return
    q_start = tl.load(CUQ + bid)
    nq = tl.load(CUQ + bid + 1) - q_start
    if is_paged != 0:
        nk = tl.load(USED + bid)
    else:
        nk = tl.load(CUK + bid + 1) - tl.load(CUK + bid)

    min_q = m_blk * Q_TILE
    k_lo, k_hi, blk_s, blk_e, fast_s, fast_e = _vt_bounds(
        min_q, tl.minimum(min_q + Q_TILE - 1, nq - 1), nk, nq, wl, wr, CAUSAL, HAS_WIN
    )
    need_2x = _need_2x_vscale(vs_p, PER_BLK_SC, vd2, nk, k_lo, k_hi)
    if (PV_MODE == 0 and need_2x) or (PV_MODE == 1 and not need_2x):
        return

    packed_m = m_blk * BM + tl.arange(0, BM)
    row_idx = packed_m // PG
    q_head = head_pid * PG + packed_m % PG
    row_valid = row_idx < nq
    d128, d64, n64 = tl.arange(0, 128), tl.arange(0, 64), tl.arange(0, 64)

    q_row = tl.multiple_of(
        (q_start + row_idx).to(tl.int64) * qs0 + q_head.to(tl.int64) * qs1, 16
    )
    qt0 = _load_qt(Q, q_row, d128, row_valid, QT_COPY, QK_OP_B)
    qt1 = (
        _load_qt(Q, q_row, 128 + d128, row_valid, QT_COPY, QK_OP_B)
        if HEAD_DIM == 256
        else qt0
    )
    qs_o = bid.to(tl.int64) * qd0 + q_head.to(tl.int64) * qd1
    qs_o = qs_o + (row_idx // 128).to(tl.int64) * qd2
    qs = tl.load(QS + qs_o, mask=row_valid, other=0.0)
    qs_sc = qs * (sm_sc * _LOG2E)
    ks_c = _load_bc_sc(ks_p, kd2, nk, PER_BLK_SC)
    vs_c = _load_bc_sc(vs_p, vd2, nk, PER_BLK_SC)
    eff_c = qs_sc * ks_c
    position = row_idx + nk - nq
    kvo = tl.load(VtKvStart + pos) if USE_PLAN else 0
    kv_slot = kv_head.to(tl.int64) * num_blks + kvo
    kc_h = KC + kv_slot * (64 * HEAD_DIM)
    vt_h = VT + kv_slot * (HEAD_DIM * 64)

    rmax = tl.full((BM,), -float("inf"), tl.float32)
    rden = tl.zeros((BM,), tl.float32)
    k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SH)
    k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SH)
    if HEAD_DIM == 256:
        acc0 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), MMA)
        acc1 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), MMA)
        vt_sm0 = tle.gpu.alloc((128, 64), tl.int8, layout=VT_SH)
        vt_sm1 = tle.gpu.alloc((128, 64), tl.int8, layout=VT_SH)
        vt_sm00, vt_sm01, vt_sm10, vt_sm11 = vt_sm0, vt_sm0, vt_sm0, vt_sm0
    elif SPLIT_D64:
        acc0 = tle.gpu.set_layout(tl.zeros((64, BM), tl.float32), MMA)
        acc1 = tle.gpu.set_layout(tl.zeros((64, BM), tl.float32), MMA)
        vt_sm00 = tle.gpu.alloc((64, 64), tl.int8, layout=VT_SH)
        vt_sm01 = tle.gpu.alloc((64, 64), tl.int8, layout=VT_SH)
        vt_sm10 = tle.gpu.alloc((64, 64), tl.int8, layout=VT_SH)
        vt_sm11 = tle.gpu.alloc((64, 64), tl.int8, layout=VT_SH)
        vt_sm0, vt_sm1 = vt_sm00, vt_sm10
    else:
        acc0 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), MMA)
        acc1 = acc0
        vt_sm0 = tle.gpu.alloc((128, 64), tl.int8, layout=VT_SH)
        vt_sm1 = tle.gpu.alloc((128, 64), tl.int8, layout=VT_SH)
        vt_sm00, vt_sm01, vt_sm10, vt_sm11 = vt_sm0, vt_sm0, vt_sm1, vt_sm1

    m_ctx = (
        (kc_h, vt_h, qt0, qt1, qs_sc, eff_c),
        (ks_p, vs_p, nk, position, n64, d64, d128),
        (kd2, vd2, (wl, wr, 0.0, 0)),
    )

    if PV_MODE == 0 and fast_e > fast_s:
        if HAS_WIN:
            rmax, rden, acc0, acc1 = _vt_masked_loop(
                (blk_s, fast_s * 2),
                m_ctx,
                k_sm0,
                k_sm1,
                vt_sm00,
                vt_sm01,
                vt_sm0,
                vt_sm1,
                (rmax, rden, acc0, acc1),
                CFG,
                MMA,
                QK_LIN,
                0,
            )
        b_i = fast_s * 2
        if HEAD_DIM == 128:
            _cp_k2_128(kc_h, b_i, n64, d128, k_sm0, k_sm1)
            tle.gpu.async_commit_group()
            for blk2 in tl.range(fast_s, fast_e, loop_unroll_factor=1):
                b0 = blk2 * 2
                v0_p = vt_h + b0.to(tl.int64) * 8192
                v1_p = vt_h + (b0 + 1).to(tl.int64) * 8192
                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                if SPLIT_D64:
                    _cp(v0_p + d64[:, None] * 64 + n64[None, :], vt_sm00, 64, 64)
                    _cp(v0_p + (64 + d64[:, None]) * 64 + n64[None, :], vt_sm01, 64, 64)
                    _cp(v1_p + d64[:, None] * 64 + n64[None, :], vt_sm10, 64, 64)
                    _cp(v1_p + (64 + d64[:, None]) * 64 + n64[None, :], vt_sm11, 64, 64)
                else:
                    _cp(v0_p + d128[:, None] * 64 + n64[None, :], vt_sm0, 128, 64)
                    _cp(v1_p + d128[:, None] * 64 + n64[None, :], vt_sm1, 128, 64)
                tle.gpu.async_commit_group()

                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                qk0 = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
                qk1 = _mma_sm(k_sm1, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
                eff_sc = _load_blk_sc(qs_sc, ks_p, blk2, kd2, PER_BLK_SC, eff_c)
                p0_i = tl.max(qk0, axis=0)
                rmax, rden, alpha, tile_sc, pt0, pt1 = _vt_softmax_pair(
                    qk0, qk1, p0_i, eff_sc, rmax, rden, BM, QK_LIN, PV_OP_B
                )
                pv_sc = _load_blk_sc(tile_sc, vs_p, blk2, vd2, PER_BLK_SC, tile_sc)

                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                nxt = tl.minimum((blk2 + 1) * 2, (fast_e - 1) * 2)
                _cp_k2_128(kc_h, nxt, n64, d128, k_sm0, k_sm1)
                tle.gpu.async_commit_group()

                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                if SPLIT_D64:
                    p0 = _vt_pv2(vt_sm00, vt_sm10, pt0, pt1, 64, BM, PV_OP_A, MMA)
                    acc0 = tl.fma(p0, pv_sc[None, :], acc0 * alpha[None, :])
                    p1 = _vt_pv2(vt_sm01, vt_sm11, pt0, pt1, 64, BM, PV_OP_A, MMA)
                    acc1 = tl.fma(p1, pv_sc[None, :], acc1 * alpha[None, :])
                else:
                    p0 = _vt_pv2(vt_sm0, vt_sm1, pt0, pt1, 128, BM, PV_OP_A, MMA)
                    acc0 = tl.fma(p0, pv_sc[None, :], acc0 * alpha[None, :])
        else:
            _cp_k_256(kc_h, b_i, n64, d128, k_sm0, k_sm1)
            tle.gpu.async_commit_group()
            for blk2 in tl.range(fast_s, fast_e, loop_unroll_factor=1):
                b0 = blk2 * 2
                v0_p = vt_h + b0.to(tl.int64) * 16384
                v1_p = vt_h + (b0 + 1).to(tl.int64) * 16384
                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                _cp(v0_p + d128[:, None] * 64 + n64[None, :], vt_sm0, 128, 64)
                _cp(v1_p + d128[:, None] * 64 + n64[None, :], vt_sm1, 128, 64)
                tle.gpu.async_commit_group()

                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                qk0 = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
                qk0 = _mma_sm(k_sm1, qt1, qk0, QK_OP_A, MMA)
                tle.gpu.metax.barrier_shared()
                _cp_k_256(kc_h, b0 + 1, n64, d128, k_sm0, k_sm1)
                tle.gpu.async_commit_group()
                pmax0_i = tl.max(qk0, axis=0)

                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                qk1 = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
                qk1 = _mma_sm(k_sm1, qt1, qk1, QK_OP_A, MMA)
                eff_sc = _load_blk_sc(qs_sc, ks_p, blk2, kd2, PER_BLK_SC, eff_c)
                rmax, rden, alpha, tile_sc, pt0, pt1 = _vt_softmax_pair(
                    qk0, qk1, pmax0_i, eff_sc, rmax, rden, BM, QK_LIN, PV_OP_B
                )
                pv_sc = _load_blk_sc(tile_sc, vs_p, blk2, vd2, PER_BLK_SC, tile_sc)

                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                p0 = _vt_pv2(vt_sm0, vt_sm1, pt0, pt1, 128, BM, PV_OP_A, MMA)
                tle.gpu.metax.barrier_shared()
                _cp(v0_p + (128 + d128[:, None]) * 64 + n64[None, :], vt_sm0, 128, 64)
                _cp(v1_p + (128 + d128[:, None]) * 64 + n64[None, :], vt_sm1, 128, 64)
                tle.gpu.async_commit_group()
                acc0 = tl.fma(p0, pv_sc[None, :], acc0 * alpha[None, :])

                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                nxt = tl.minimum((blk2 + 1) * 2, (fast_e - 1) * 2)
                _cp_k_256(kc_h, nxt, n64, d128, k_sm0, k_sm1)
                tle.gpu.async_commit_group()
                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                p1 = _vt_pv2(vt_sm0, vt_sm1, pt0, pt1, 128, BM, PV_OP_A, MMA)
                acc1 = tl.fma(p1, pv_sc[None, :], acc1 * alpha[None, :])

        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        rem_lo = fast_e * 2
    else:
        rem_lo = blk_s

    rmax, rden, acc0, acc1 = _vt_masked_loop(
        (rem_lo, blk_e),
        m_ctx,
        k_sm0,
        k_sm1,
        vt_sm00,
        vt_sm01,
        vt_sm0,
        vt_sm1,
        (rmax, rden, acc0, acc1),
        CFG,
        MMA,
        QK_LIN,
        PV_MODE,
    )

    inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
    out_sc = (inv_den * vs_c)[None, :]
    o_rows = tl.multiple_of(
        (q_start + row_idx).to(tl.int64) * os0 + q_head.to(tl.int64) * os1, 8
    )
    if HEAD_DIM == 256:
        _store_epi_clean(acc0, out_sc, O, o_rows, row_valid, 0, d128, BM, 128, OUT_SH)
        _store_epi_clean(acc1, out_sc, O, o_rows, row_valid, 128, d128, BM, 128, OUT_SH)
    elif SPLIT_D64:
        _store_epi_clean(acc0, out_sc, O, o_rows, row_valid, 0, d64, BM, 64, OUT_SH)
        _store_epi_clean(acc1, out_sc, O, o_rows, row_valid, 64, d64, BM, 64, OUT_SH)
    else:
        _store_epi_clean(acc0, out_sc, O, o_rows, row_valid, 0, d128, BM, 128, OUT_SH)
    if CFG[10]:
        lse = tl.where(rden > 0.0, rmax * _LN2 + tl.log(rden), float("inf"))
        tl.store(
            LSE + q_head.to(tl.int64) * total_q + q_start + row_idx, lse, mask=row_valid
        )


# Direct-Paged V_LDS Pure-TLE Kernel (D=64, Short-Q, Mixed Decode, Split-KV)


@triton.jit
def _dir_pv_dot(
    v_sm,
    pt_hi,
    q_lo,
    p_sm,
    DC: tl.constexpr,
    PV_MODE: tl.constexpr,
    DCFG: tl.constexpr,
    PV_MMA: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Load V via v4i8 LDS transpose and execute 1x or 2x INT8 PV dot."""
    BM: tl.constexpr = DCFG[2]
    PV_WM: tl.constexpr = DCFG[9]
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    vt = tle.gpu.set_layout(
        tle.gpu.set_layout(v_sm.load(), V_LDS)
        .reshape(64, PV_WM, 16, 4)
        .permute(3, 1, 2, 0)
        .reshape(DC, 64),
        PV_OP_A,
    )
    pv = _mma_i8(vt, pt_hi, tl.zeros((DC, BM), tl.int32), PV_MMA).to(tl.float32)
    if PV_MODE == 1:
        tle.gpu.metax.barrier_shared()
        p_sm.store(tl.trans(q_lo))
        tle.gpu.metax.barrier_shared()
        pt_lo = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
        pv_lo = _mma_i8(vt, pt_lo, tl.zeros((DC, BM), tl.int32), PV_MMA).to(tl.float32)
        pv = tl.fma(pv_lo, _INV_127, pv)
    return pv


@triton.jit
def _dir_store_acc(
    acc,
    s_arg,
    d_base,
    d_off,
    BM: tl.constexpr,
    DC: tl.constexpr,
    PV_WM: tl.constexpr,
    OUT_SH: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    """Unpermute v4i8 V_LDS D-order and store (DC, BM) to Output or Partial."""
    sc_2d, O, o_rows, valid = s_arg
    vals = (acc * sc_2d) if IS_SPLIT else (acc * sc_2d).to(O.dtype.element_ty)
    out_dm = vals.reshape(4, PV_WM, 16, BM).permute(1, 2, 0, 3).reshape(DC, BM)
    if IS_SPLIT:
        tl.store(
            O + o_rows[None, :] + (d_base + d_off[:, None]), out_dm, mask=valid[None, :]
        )
    else:
        o_sm = tle.gpu.alloc((BM, DC), O.dtype.element_ty, layout=OUT_SH)
        o_sm.store(tl.trans(out_dm))
        tle.gpu.metax.barrier_shared()
        tl.store(
            O + o_rows[:, None] + (d_base + d_off[None, :]),
            o_sm.load(),
            mask=valid[:, None],
        )
        tle.gpu.metax.barrier_shared()


@triton.jit
def _dir_block_loop(
    rng,
    DO_MASK: tl.constexpr,
    PV_MODE: tl.constexpr,
    ctx,
    k_sm0,
    k_sm1,
    v_sm0,
    p_sm,
    a_sm,
    s_sm,
    state,
    DCFG: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    V_LDS: tl.constexpr,
    PV_SC_LIN: tl.constexpr,
):
    """Execute a contiguous range of 64-token direct-paged blocks."""
    HEAD_DIM: tl.constexpr = DCFG[1]
    BM: tl.constexpr = DCFG[2]
    KV_MODE: tl.constexpr = DCFG[3]
    CAUSAL: tl.constexpr = DCFG[6]
    HAS_MODS: tl.constexpr = DCFG[7]
    USE_IGLP: tl.constexpr = DCFG[8]
    USE_SC_SM: tl.constexpr = DCFG[9] > 1
    I32_KV: tl.constexpr = DCFG[10]
    SAME_KV: tl.constexpr = DCFG[11]
    PER_BLK_SC: tl.constexpr = DCFG[12]
    DC: tl.constexpr = 128 if HEAD_DIM == 256 else HEAD_DIM
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)

    blk_lo, blk_hi = rng
    ctx1, ctx2, ctx3, ctx4 = ctx
    k_base, v_base = ctx1
    tbl_p, k_s, nk, tok, d_off, pg_sz = ctx2
    qt0, qt1, qs_sc, ks_p, vs_p, pos, slope = ctx3
    kv_st, kd2, vd2, w_mods = ctx4
    rmax, rden, acc0, acc1 = state

    for blk in tl.range(blk_lo, blk_hi, loop_unroll_factor=1):
        start_n = blk * 64
        col = start_n + tok
        kv_in = (tbl_p, k_s, start_n, nk, tok, kv_st, pg_sz)
        k_row, v_row = _resolve_kv_rows(kv_in, KV_MODE, DO_MASK, I32_KV, SAME_KV)
        km = (col < nk)[:, None]
        kp = k_base + k_row[:, None] + d_off[None, :]
        vp = v_base + v_row[:, None] + d_off[None, :]
        _cp_m(kp, k_sm0, 64, DC, km, DO_MASK)
        if HEAD_DIM == 256:
            _cp_m(kp + 128, k_sm1, 64, 128, km, DO_MASK)
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()

        if HEAD_DIM != 256:
            _cp_m(vp, v_sm0, 64, DC, km, DO_MASK)
            tle.gpu.async_commit_group()

        if USE_IGLP:
            tle.gpu.metax.iglp(1)
        qk = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, QK_MMA)
        if HEAD_DIM == 256:
            qk = _mma_sm(k_sm1, qt1, qk, QK_OP_A, QK_MMA)
            tle.gpu.metax.barrier_shared()
            _cp_m(vp, v_sm0, 64, 128, km, DO_MASK)
            _cp_m(vp + 128, k_sm1, 64, 128, km, DO_MASK)
            tle.gpu.async_commit_group()

        db = blk // 2
        eff_sc = _load_blk_sc(qs_sc, ks_p, db, kd2, PER_BLK_SC, qs_sc)
        s_in = (qk, eff_sc, rmax, rden, col, pos, nk, slope, w_mods)
        rmax, rden, alpha, tile_sc, q_hi, q_lo = _softmax_quant_64(
            s_in, DO_MASK, CAUSAL, HAS_MODS, PV_MODE
        )
        pv_sc = _load_blk_sc(tile_sc, vs_p, db, vd2, PER_BLK_SC, tile_sc)

        tle.gpu.metax.barrier_shared()
        p_sm.store(tl.trans(q_hi))
        if USE_SC_SM:
            a_sm.store(alpha[None, :])
            s_sm.store(pv_sc[None, :])
        tle.gpu.metax.barrier_shared()
        pt_hi = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
        a_pv = (
            tle.gpu.set_layout(a_sm.load(), PV_SC_LIN) if USE_SC_SM else alpha[None, :]
        )
        s_pv = (
            tle.gpu.set_layout(s_sm.load(), PV_SC_LIN) if USE_SC_SM else pv_sc[None, :]
        )
        acc0 = acc0 * a_pv
        if HEAD_DIM == 256:
            acc1 = acc1 * a_pv

        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        if USE_IGLP:
            tle.gpu.metax.iglp(1)
        pv0 = _dir_pv_dot(v_sm0, pt_hi, q_lo, p_sm, DC, PV_MODE, DCFG, PV_MMA, V_LDS)
        acc0 = tl.fma(pv0, s_pv, acc0)
        if HEAD_DIM == 256:
            pv1 = _dir_pv_dot(
                k_sm1, pt_hi, q_lo, p_sm, 128, PV_MODE, DCFG, PV_MMA, V_LDS
            )
            acc1 = tl.fma(pv1, s_pv, acc1)
        tle.gpu.metax.barrier_shared()
    return rmax, rden, acc0, acc1


@libentry()
@triton.jit(do_not_specialize=_DIR_DNS)
def int8_direct_prefill_kernel(
    Q,
    K,
    V,
    O,
    LSE,
    SplitDen,
    CUQ,
    CUK,
    USED,
    TABLE,
    QS,
    KS,
    VS,
    ALIBI,
    SortedBid,
    DirTileEnd,
    DirReqTiles,
    B,
    b_steps,
    gqa,
    pg_sz,
    splits,
    write_lse,
    has_al,
    sm_sc,
    wl,
    wr,
    scap,
    tbl_st,
    total_q,
    o_sp_st,
    l_sp_st,
    qs0,
    qs1,
    kt,
    kh,
    kp,
    vt,
    vh,
    vp,
    os0,
    os1,
    qd0,
    qd1,
    qd2,
    kd0,
    kd1,
    kd2,
    vd0,
    vd1,
    vd2,
    al0,
    DCFG: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    K_SH: tl.constexpr,
    V_LDS: tl.constexpr,
    P_SH: tl.constexpr,
    SC_SH: tl.constexpr,
    PV_SC_LIN: tl.constexpr,
    OUT_SH: tl.constexpr,
):
    """4-warp BN=64 direct-paged kernel (D=64/128/256, splits, mods, inline or 2-pass).

    DCFG = (PG, D, BM, KV_MODE, SPLIT, PLAN, CAUSAL, MODS, IGLP, PV_WM,
            I32_KV, SAME_KV, PER_BLK_SC, PV_MODE).
    """
    PG: tl.constexpr = DCFG[0]
    HEAD_DIM: tl.constexpr = DCFG[1]
    BM: tl.constexpr = DCFG[2]
    KV_MODE: tl.constexpr = DCFG[3]
    IS_SPLIT: tl.constexpr = DCFG[4]
    USE_PLAN: tl.constexpr = DCFG[5]
    CAUSAL: tl.constexpr = DCFG[6]
    HAS_MODS: tl.constexpr = DCFG[7]
    PV_WM: tl.constexpr = DCFG[9]
    PER_BLK_SC: tl.constexpr = DCFG[12]
    PV_MODE: tl.constexpr = DCFG[13]
    USE_SC_SM: tl.constexpr = PV_WM > 1
    DC: tl.constexpr = 128 if HEAD_DIM == 256 else HEAD_DIM
    Q_TILE: tl.constexpr = BM // PG
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)

    if IS_SPLIT:
        task_pid, split_id = tl.program_id(0), tl.program_id(1)
        head_pid = tl.program_id(2)
    else:
        head_pid, task_pid, split_id = tl.program_id(0), tl.program_id(1), 0

    kv_head = (head_pid * PG) // gqa
    if PV_MODE == 1 and not PER_BLK_SC:
        v0 = tl.load(VS + kv_head.to(tl.int64) * vd1, mask=vd0 == 0, other=0.0)
        if (vd0 == 0) & (tl.abs(v0) <= _SAFE_1X_LIMIT) & (v0 == v0):
            return
    if USE_PLAN and task_pid >= tl.load(DirTileEnd + B - 1):
        return
    dp_t = (SortedBid, DirTileEnd, DirReqTiles, CUQ)
    _, bid, m_blk, ok = _resolve_task(
        task_pid, dp_t, (B, b_steps), Q_TILE, USE_PLAN, CAUSAL
    )
    if not ok:
        return

    ks_p = KS + bid.to(tl.int64) * kd0 + kv_head.to(tl.int64) * kd1
    vs_p = VS + bid.to(tl.int64) * vd0 + kv_head.to(tl.int64) * vd1
    if PV_MODE == 1 and not PER_BLK_SC:
        v0 = tl.load(vs_p)
        if (tl.abs(v0) <= _SAFE_1X_LIMIT) & (v0 == v0):
            return
    q_start = tl.load(CUQ + bid)
    nq = tl.load(CUQ + bid + 1) - q_start
    if KV_MODE >= 0:
        k_start, nk = 0, tl.load(USED + bid)
    else:
        k_start = tl.load(CUK + bid)
        nk = tl.load(CUK + bid + 1) - k_start

    min_q = m_blk * Q_TILE
    max_q = tl.minimum(min_q + Q_TILE - 1, nq - 1)
    min_p, max_p = min_q + nk - nq, max_q + nk - nq
    k_lo, k_hi = _clamp_kv(min_p, max_p, nk, wl, wr, CAUSAL, HAS_MODS)

    tot_lo = k_lo // 64
    tot_hi = tl.where(k_hi > k_lo, tl.cdiv(k_hi, 64), tot_lo)
    if IS_SPLIT:
        per = tl.cdiv(tl.maximum(tot_hi - tot_lo, 0), splits)
        n_min = tl.minimum(tot_lo + split_id * per, tot_hi)
        n_max = tl.minimum(n_min + per, tot_hi)
    else:
        n_min, n_max = tot_lo, tot_hi

    need_2x = _need_2x_vscale(
        vs_p, PER_BLK_SC, vd2, nk, n_min * 64, tl.minimum(nk, n_max * 64)
    )
    if (PV_MODE == 0 and need_2x) or (PV_MODE == 1 and not need_2x):
        return

    packed_m = m_blk * BM + tl.arange(0, BM)
    row_idx = packed_m // PG
    q_head = head_pid * PG + packed_m % PG
    row_valid = row_idx < nq
    d_off, tok = tl.arange(0, DC), tl.arange(0, 64)

    q_row = tl.multiple_of(
        (q_start + row_idx).to(tl.int64) * qs0 + q_head.to(tl.int64) * qs1, 16
    )
    qt0 = _load_qt(Q, q_row, d_off, row_valid, QT_COPY, QK_OP_B)
    qt1 = (
        _load_qt(Q, q_row, 128 + d_off, row_valid, QT_COPY, QK_OP_B)
        if HEAD_DIM == 256
        else qt0
    )
    qs_o = bid.to(tl.int64) * qd0 + q_head.to(tl.int64) * qd1
    qs_o = qs_o + (row_idx // 128).to(tl.int64) * qd2
    qs = tl.load(QS + qs_o, mask=row_valid, other=0.0)
    ks_c = _load_bc_sc(ks_p, kd2, nk, PER_BLK_SC)
    vs_c = _load_bc_sc(vs_p, vd2, nk, PER_BLK_SC)
    if HAS_MODS:
        need_nat = (scap > 0.0) | (has_al != 0)
        qs_sc = qs * (ks_c * sm_sc * tl.where(need_nat, 1.0, _LOG2E))
        al_p = ALIBI + bid.to(tl.int64) * al0 + q_head
        slope = tl.load(al_p, mask=row_valid & (has_al != 0), other=0.0)
    else:
        qs_sc = qs * (ks_c * sm_sc * _LOG2E)
        slope = tl.zeros((BM,), tl.float32)
    pos = row_idx + nk - nq

    full_lo, full_hi = _clamp_kv(max_p, min_p, nk, wl, wr, CAUSAL, HAS_MODS)
    f_lo = tl.maximum(n_min, tl.cdiv(full_lo, 64))
    f_hi = tl.minimum(n_max, full_hi // 64)
    if f_hi < f_lo:
        f_lo, f_hi = n_min, n_min

    rmax = tl.full((BM,), -float("inf"), tl.float32)
    rden = tl.zeros((BM,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((DC, BM), tl.float32), PV_MMA)
    z128 = tl.zeros((128, BM), tl.float32)
    acc1 = tle.gpu.set_layout(z128, PV_MMA) if HEAD_DIM == 256 else acc0
    k_sm0 = tle.gpu.alloc((64, DC), tl.int8, layout=K_SH)
    k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SH) if HEAD_DIM == 256 else k_sm0
    v_sm0 = k_sm0 if HEAD_DIM == 256 else tle.gpu.alloc((64, DC), tl.int8, layout=K_SH)
    p_sm = tle.gpu.alloc((BM, 64), tl.int8, layout=P_SH)
    a_sm = tle.gpu.alloc((1, BM), tl.float32, layout=SC_SH) if USE_SC_SM else p_sm
    s_sm = tle.gpu.alloc((1, BM), tl.float32, layout=SC_SH) if USE_SC_SM else p_sm

    k_base = K + tl.multiple_of(kv_head.to(tl.int64) * kh, 16)
    v_base = V + tl.multiple_of(kv_head.to(tl.int64) * vh, 16)
    ctx = (
        (k_base, v_base),
        (TABLE + bid.to(tl.int64) * tbl_st, k_start, nk, tok, d_off, pg_sz),
        (qt0, qt1, qs_sc, ks_p, vs_p, pos, slope),
        ((kp, kt, vp, vt), kd2, vd2, (wl, wr, scap, has_al)),
    )
    if PV_MODE == 1 or (PV_MODE < 0 and need_2x):
        rmax, rden, acc0, acc1 = _dir_block_loop(
            (n_min, n_max),
            True,
            1,
            ctx,
            k_sm0,
            k_sm1,
            v_sm0,
            p_sm,
            a_sm,
            s_sm,
            (rmax, rden, acc0, acc1),
            DCFG,
            QK_MMA,
            PV_MMA,
            V_LDS,
            PV_SC_LIN,
        )
    if PV_MODE == 0 or (PV_MODE < 0 and not need_2x):
        for ph in tl.static_range(3):
            if ph != 0 or HAS_MODS:
                r0 = n_min if ph == 0 else (f_lo if ph == 1 else f_hi)
                r1 = f_lo if ph == 0 else (f_hi if ph == 1 else n_max)
                rmax, rden, acc0, acc1 = _dir_block_loop(
                    (r0, r1),
                    ph != 1,
                    0,
                    ctx,
                    k_sm0,
                    k_sm1,
                    v_sm0,
                    p_sm,
                    a_sm,
                    s_sm,
                    (rmax, rden, acc0, acc1),
                    DCFG,
                    QK_MMA,
                    PV_MMA,
                    V_LDS,
                    PV_SC_LIN,
                )

    if IS_SPLIT:
        out_sc = tl.full((BM,), vs_c, tl.float32)
        out_base = O + split_id.to(tl.int64) * o_sp_st
    else:
        inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
        out_sc = inv_den * vs_c
        out_base = O

    if USE_SC_SM:
        tle.gpu.metax.barrier_shared()
        s_sm.store(out_sc[None, :])
        tle.gpu.metax.barrier_shared()
        out_sc_pv = tle.gpu.set_layout(s_sm.load(), PV_SC_LIN)
        tle.gpu.metax.barrier_shared()
    else:
        out_sc_pv = out_sc[None, :]

    slot_idx = task_pid * Q_TILE + (tl.arange(0, BM) // PG)
    row_out = slot_idx if IS_SPLIT else (q_start + row_idx)
    o_rows = tl.multiple_of(row_out.to(tl.int64) * os0 + q_head.to(tl.int64) * os1, 8)
    s_arg = (out_sc_pv, out_base, o_rows, row_valid)
    _dir_store_acc(acc0, s_arg, 0, d_off, BM, DC, PV_WM, OUT_SH, IS_SPLIT)
    if HEAD_DIM == 256:
        _dir_store_acc(acc1, s_arg, 128, d_off, BM, 128, PV_WM, OUT_SH, IS_SPLIT)

    if IS_SPLIT:
        l_off = split_id.to(tl.int64) * l_sp_st + q_head.to(tl.int64) * total_q
        tl.store(LSE + l_off + slot_idx, rmax, mask=row_valid)
        tl.store(SplitDen + l_off + slot_idx, rden, mask=row_valid)
    elif write_lse != 0:
        lse = tl.where(rden > 0.0, rmax * _LN2 + tl.log(rden), float("inf"))
        lp = LSE + q_head.to(tl.int64) * total_q + q_start + row_idx
        tl.store(lp, lse, mask=row_valid)


# Split-KV Merge Kernel


@libentry()
@triton.jit(do_not_specialize=_MRG_DNS)
def merge_prefill_splits_kernel(
    Partial,
    SplitMax,
    SplitDen,
    Out,
    LSE,
    CUQ,
    SortedBid,
    DirTileEnd,
    DirReqTiles,
    H,
    B,
    b_steps,
    splits,
    q_tile,
    write_lse,
    total_q,
    dir_slots,
    so,
    ho,
    MCFG: tl.constexpr,
):
    """Merge split-KV partials indexed by direct slot into Out and optional LSE.

    MCFG = (D, SP_PAD, USE_PLAN, CAUSAL).
    """
    D: tl.constexpr = MCFG[0]
    slot = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    task_pid, local_q = slot // q_tile, slot % q_tile
    if MCFG[2] and task_pid >= tl.load(DirTileEnd + B - 1):
        return
    mp_t = (SortedBid, DirTileEnd, DirReqTiles, CUQ)
    _, bid, m_blk, ok = _resolve_task(
        task_pid, mp_t, (B, b_steps), q_tile, MCFG[2], MCFG[3]
    )
    if not ok:
        return
    q_start = tl.load(CUQ + bid)
    nq = tl.load(CUQ + bid + 1) - q_start
    row_idx = m_blk * q_tile + local_q
    if row_idx >= nq:
        return

    slot_i = slot.to(tl.int64)
    out_row = (q_start + row_idx).to(tl.int64)
    sp = tl.arange(0, MCFG[1])
    sp_ok = sp < splits
    stat_st = H.to(tl.int64) * dir_slots.to(tl.int64)
    stat_off = sp.to(tl.int64) * stat_st + head * dir_slots + slot_i
    mx = tl.load(SplitMax + stat_off, mask=sp_ok, other=-float("inf"))
    dn = tl.load(SplitDen + stat_off, mask=sp_ok, other=0.0)
    gmax = tl.max(mx, axis=0)
    safe = tl.where(gmax == -float("inf"), 0.0, gmax)
    gden = tl.sum(dn * tl.where(sp_ok & (dn > 0.0), tl.exp2(mx - safe), 0.0), axis=0)
    inv = 1.0 / tl.where(gden > 0.0, gden, 1.0)

    d = tl.arange(0, D)
    p_st = dir_slots.to(tl.int64) * H * D
    p_base = (slot_i * H + head) * D + d
    acc = tl.zeros((D,), tl.float32)
    for s in tl.range(0, splits, loop_unroll_factor=1):
        s_off = s.to(tl.int64) * stat_st + head * dir_slots + slot_i
        if tl.load(SplitDen + s_off) > 0.0:
            acc += tl.load(Partial + s.to(tl.int64) * p_st + p_base) * tl.exp2(
                tl.load(SplitMax + s_off) - safe
            )
    tl.store(Out + out_row * so + head * ho + d, (acc * inv).to(Out.dtype.element_ty))
    if write_lse != 0:
        tl.store(
            LSE + head * total_q + out_row,
            tl.where(gden > 0.0, gmax * _LN2 + tl.log(gden), float("inf")),
        )


# Policy Selection & Public 27-Argument Entrypoint


def _select_pack_group(gqa: int, bm: int) -> int:
    pg = 1
    while pg * 2 <= min(gqa, 8) and bm % (pg * 2) == 0 and gqa % (pg * 2) == 0:
        pg *= 2
    return pg


def _select_splits(
    ns: int, max_k: int, dslots: int, hq: int, d: int, ctas: int, sms: int, ws_lim: int
) -> int:
    if ns == 1 or dslots <= 0 or ws_lim <= 0:
        return 1
    mblks = max(1, triton.cdiv(max_k, 64))
    cap = max(1, ws_lim // max(dslots * hq * (d + 2) * 4, 1))
    if ns > 1:
        return min(ns, mblks, cap)
    if ctas >= sms or max_k < 2048 or cap < 2:
        return 1
    ma = 32 if (ctas <= 16 and max_k >= 8192) else 16
    return min(max(1, triton.cdiv(sms * 2, max(ctas, 1))), ma, mblks, cap)


def _compute_vt_blks(
    d: int,
    hkv: int,
    b: int,
    tq: int,
    mq: int,
    mk: int,
    cap: float,
    al: bool,
    ns: int,
    hq: int,
) -> tuple[int, int]:
    ok_d = d in (128, 256) and tq >= _PACK_MIN_Q and mq >= _PACK_MIN_Q
    if not ok_d or cap > 0.0 or al or ns > 1:
        return 0, 0
    if b == 1 and d == 128 and tq < 1024:
        return 0, 0
    if b > 1 and d == 256 and mq <= 1536 and mk <= 2048 and hq <= 8:
        return 0, 0
    cblks = (MAX_WORKSPACE_BYTES - 1024 * 1024) // (hkv * d * 128)
    oblks = max(1, triton.cdiv(mk, 64))
    if cblks < oblks:
        return 0, 0
    max_reqs = 1 if b == 1 else min(b, tq // _PACK_MIN_Q)
    return min(max_reqs * oblks, cblks), max_reqs


def _alloc_ws(
    dev: torch.device, cfg: tuple[bool, int, int, int, int, int, int, int]
) -> tuple[int, int, Optional[tuple[torch.Tensor, ...]]]:
    use_plan, batch, vt_blks, hkv, dim, splits, dslots, hq = cfg
    p_sp = [((batch,), torch.int32)] * 7 if use_plan else []
    v_sp = (
        [((hkv, vt_blks, 64, dim), torch.int8), ((hkv, vt_blks, dim, 64), torch.int8)]
        if vt_blks > 0
        else []
    )
    s0 = ((splits, dslots, hq, dim), torch.float32)
    s1 = ((splits, hq, dslots), torch.float32)
    s_sp = [s0, s1, s1] if splits > 1 else []
    specs = tuple(p_sp + v_sp + s_sp)
    if not specs:
        return vt_blks, splits, ()
    views = alloc_workspace_views(dev, specs)
    if views is not None:
        return vt_blks, splits, views
    if vt_blks > 0 and splits > 1:
        views = alloc_workspace_views(dev, tuple(p_sp + v_sp))
        if views is not None:
            return vt_blks, 1, views
    return (0, 1, alloc_workspace_views(dev, tuple(p_sp))) if p_sp else (0, 1, ())


def launch_int8_tle_prefill(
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
    """Launch pure FlagTree CommonIR TLE INT8 prefill/mixed attention on MetaX C550."""
    d, b, tq, hq, hkv = head_dim, batch, total_q, num_heads, num_heads_k
    mq, mk, al = max_seqlen_q, max_seqlen_k, alibi_slopes is not None
    if d not in (64, 128, 256) or b > 1024:
        return False
    dev_idx = device_index_of(q)
    ok_dev, num_sms, use_iglp = _dev_caps(dev_idx)
    if not ok_dev:
        return False
    q_sp, k_sp = _aligned_byte_span(q, 1), _aligned_byte_span(k, 1)
    v_sp, o_sp_b = _aligned_byte_span(v, 1), _aligned_byte_span(out, out.element_size())
    if (q_sp | k_sp | v_sp | o_sp_b) < 0:
        return False

    paged = block_table is not None
    page_size = k.shape[1] if paged else 0
    kv_mode = (page_size if page_size in (16, 32) else 0) if paged else -1
    gqa = hq // hkv

    est_128 = triton.cdiv(tq * gqa, 128) * (hq // gqa)
    vt_bm = 128 if (d == 128 and est_128 >= 2 * num_sms) else 64
    vt_pg = _select_pack_group(gqa, vt_bm)
    dir_bm, dir_pg = 64, _select_pack_group(gqa, 64)
    use_plan, dir_qt = b > 1, 64 // dir_pg
    vt_blks, max_vt_reqs = _compute_vt_blks(
        d, hkv, b, tq, mq, mk, softcap, al, num_splits, hq
    )
    oblks = max(1, triton.cdiv(mk, 64))
    vt_all_fit = vt_blks > 0 and vt_blks >= max_vt_reqs * oblks
    if vt_all_fit:
        k_dir = min(b, max(0, (b * mq - tq) // (mq - (_PACK_MIN_Q - 1))))
        dmq = min(tq, k_dir * (_PACK_MIN_Q - 1))
        dir_tasks = (dmq // dir_qt) + k_dir if dmq > 0 else 0
    else:
        dir_tasks = (tq // dir_qt) + b if use_plan else triton.cdiv(tq, dir_qt)

    dir_slots = dir_tasks * dir_qt
    rem_ws = MAX_WORKSPACE_BYTES - vt_blks * hkv * d * 128 - 256 * 1024
    dir_ctas = dir_tasks * (hq // dir_pg)
    splits = _select_splits(num_splits, mk, dir_slots, hq, d, dir_ctas, num_sms, rem_ws)
    vt_blks, splits, ws = _alloc_ws(
        q.device, (use_plan, b, vt_blks, hkv, d, splits, dir_slots, hq)
    )
    if ws is None:
        return False
    if vt_blks == 0 and dir_tasks == 0:
        dir_tasks = (tq // dir_qt) + b if use_plan else triton.cdiv(tq, dir_qt)
        dir_slots = dir_tasks * dir_qt

    stream = _stream_ptr(dev_idx)
    allow_fast = fast_launch_allowed()

    def _go(kern, k, gx, gy, gz, a, kw):
        _fast_launch(kern, k, gx, gy, gz, stream, a, kw, allow_fast)

    cuk = cu_seqlens_k if cu_seqlens_k is not None else cu_seqlens_q
    used = seqused_k if seqused_k is not None else cu_seqlens_q
    tbl = block_table if block_table is not None else cu_seqlens_q
    qs, ks, vs = q_descale, k_descale, v_descale
    s_t = (cu_seqlens_q, cuk, used, tbl, qs, ks, vs)
    tbl_st = tbl.stride(0) if paged else 0
    sm_sc, wl, wr = float(softmax_scale), int(window_left), int(window_right)
    scap = float(softcap)
    has_win, has_mods = (wl >= 0 or wr >= 0), (wl >= 0 or wr >= 0 or scap > 0.0 or al)
    w_lse, i_paged, i_al = int(return_softmax_lse), int(paged), int(al)
    lse_arg = lse if lse is not None else qs
    alibi_arg = alibi_slopes if alibi_slopes is not None else qs

    p_or = cu_seqlens_q.data_ptr() | cuk.data_ptr() | used.data_ptr() | tbl.data_ptr()
    p_or |= qs.data_ptr() | ks.data_ptr() | vs.data_ptr()
    p_or |= lse_arg.data_ptr() | alibi_arg.data_ptr()
    all_al16 = (p_or & 15) == 0
    dt0 = (q.dtype, k.dtype, v.dtype, out.dtype, cu_seqlens_q.dtype, cuk.dtype)
    dt_k = (*dt0, used.dtype, tbl.dtype, qs.dtype, ks.dtype, vs.dtype)
    q_s0, q_s1 = q.stride(0), q.stride(1)
    kt, kh, kp = k.stride(-3), k.stride(-2), (k.stride(0) if paged else 0)
    vt_s, vh, vp = v.stride(-3), v.stride(-2), (v.stride(0) if paged else 0)
    os0, os1 = out.stride(-3), out.stride(-2)
    qd0, qd1, qd2 = _ds3(qs)
    kd0, kd1, kd2 = _ds3(ks)
    vd0, vd1, vd2 = _ds3(vs)
    al0 = alibi_slopes.stride(0) if (al and alibi_slopes.ndim == 2) else 0
    per_blk = kd2 != 0 or vd2 != 0
    same_kv = kt == vt_s and kh == vh and (not paged or kp == vp)
    i32_kv = k_sp < 0x80000000 and v_sp < 0x80000000
    tbl_big = paged and tbl.numel() * 4 > _FOUR_GIB
    pk_sc = "noaddropt" if (k_sp > _FOUR_GIB or v_sp > _FOUR_GIB or tbl_big) else ""
    vt_sc = "noaddropt" if (q_sp > _FOUR_GIB or o_sp_b > _FOUR_GIB) else ""
    dir_sc = "noaddropt" if (pk_sc or vt_sc) else ""
    st_or = b | tq | page_size | tbl_st | vt_blks | dir_slots | q_s0 | q_s1 | os0 | os1
    st_or |= kt | kh | kp | vt_s | vh | vp | qd0 | qd1 | qd2
    st_or |= kd0 | kd1 | kd2 | vd0 | vd1 | vd2 | al0
    all_i32 = 0 <= st_or <= 0x7FFFFFFF and abs(wl) < 0x80000000 and abs(wr) < 0x80000000

    idx = 0
    if use_plan:
        plan_t, idx = ws[0:7], 7
        b_pad = 32 if b <= 32 else (128 if b <= 128 else 1024)
        pcfg = (b_pad, paged)
        p_rt = (b, vt_bm // vt_pg, dir_qt, _PACK_MIN_Q, max(vt_blks, 1))
        p_a = (*s_t[:3], *plan_t, *p_rt, int(vt_blks > 0), pcfg)
        p_am = -1 if all_al16 else _align_bits(s_t[:3])
        p_k = ("plan", dev_idx, dt_k[4:7], p_am, pcfg)
        p_kw = _PLAN_KW[4 if b_pad >= 128 else 1]
        _go(build_prefill_plan_kernel, p_k, 1, 1, 1, p_a, p_kw)
    else:
        plan_t = (cu_seqlens_q,) * 7
    s_bid, vt_te, vt_rt, vt_ks, vt_ke, dir_te, dir_rt = plan_t
    b_steps = max(1, (b - 1).bit_length())

    if vt_blks > 0:
        kc, vt, idx = ws[idx], ws[idx + 1], idx + 2
        kcfg = (d, kv_mode, use_plan)
        pk_t = (k, v, kc, vt, *s_t[1:4])
        pk_r = (s_bid, vt_ks, vt_ke, b, b_steps, page_size, tbl_st, vt_blks)
        pk_a = (*pk_t, *pk_r, kt, kh, kp, vt_s, vh, vp, kcfg)
        pk_am = -1 if all_al16 else _align_bits(pk_t)
        pk_i64 = 0 if all_i32 else _i64_bits(pk_a)
        pk_k = ("pk", dev_idx, dt_k[1:3], dt_k[5:8], pk_am, pk_i64, kcfg, pk_sc)
        _go(pack_kv_t_kernel, pk_k, vt_blks, hkv, d // 64, pk_a, _PK_KW[pk_sc])
        vt_qt = vt_bm // vt_pg
        vt_tasks = (tq // vt_qt) + max_vt_reqs if use_plan else triton.cdiv(tq, vt_qt)
        vt_lays = _get_vt_layouts(vt_bm, 4)
        vt_ten = (q, kc, vt, out, lse_arg, *s_t[:3], *s_t[4:])
        vr0 = (s_bid, vt_te, vt_rt, vt_ks, b, b_steps, gqa, i_paged, sm_sc, wl, wr)
        vr1 = (tq, vt_blks, q_s0, q_s1, os0, os1, qd0, qd1, qd2, kd0, kd1, kd2)
        vt_rt_a = (*vr0, *vr1, vd0, vd1, vd2)
        vt_am = -1 if all_al16 else _align_bits(vt_ten)
        vt_i64 = 0 if all_i32 else _i64_bits(vt_rt_a)
        v0 = (vt_pg, vt_bm, use_plan, use_iglp, vt_bm == 128)
        vc0 = (*v0, d, causal, has_win, per_blk)
        gx_v = hq // vt_pg
        for pv_m in (0, 1):
            vcfg = (*vc0, pv_m, return_softmax_lse)
            vk = ("vt", dev_idx, dt_k, lse_arg.dtype, vt_am, vt_i64, vcfg, vt_sc)
            va = (*vt_ten, *vt_rt_a, vcfg, *vt_lays)
            _go(int8_vt_prefill_kernel, vk, gx_v, vt_tasks, 1, va, _CP_KW[vt_sc])
        if dir_tasks == 0:
            return True

    if splits > 1:
        part_o, sp_max, sp_den = ws[idx], ws[idx + 1], ws[idx + 2]
        k_out, k_lse, stat_q = part_o, sp_max, dir_slots
        o_sp, l_sp = part_o.stride(0), sp_max.stride(0)
        dos0, dos1 = part_o.stride(-3), part_o.stride(-2)
    else:
        part_o, sp_max, sp_den = None, None, lse_arg
        k_out, k_lse, o_sp, l_sp, stat_q = out, lse_arg, 0, 0, tq
        dos0, dos1 = os0, os1

    d_chunk = 128 if d == 256 else d
    pv_wm = 2 if d_chunk == 128 else 1
    dlays = _get_direct_layouts(d_chunk, dir_bm, pv_wm)
    d_ten = (q, k, v, k_out, k_lse, sp_den, *s_t, alibi_arg)
    dr0 = (s_bid, dir_te, dir_rt, b, b_steps, gqa, page_size, splits, w_lse, i_al)
    dr1 = (sm_sc, wl, wr, scap, tbl_st, stat_q, o_sp, l_sp, q_s0, q_s1, kt, kh, kp)
    dr2 = (vt_s, vh, vp, dos0, dos1, qd0, qd1, qd2, kd0, kd1, kd2, vd0, vd1, vd2, al0)
    d_rt_a = (*dr0, *dr1, *dr2)
    g_dir = (
        (dir_tasks, splits, hq // dir_pg)
        if splits > 1
        else (hq // dir_pg, dir_tasks, 1)
    )
    dgx, dgy, dgz = g_dir
    d_am = -1 if all_al16 else _align_bits(d_ten)
    d_i32 = all_i32 and (0 <= (o_sp | l_sp | dos0 | dos1) <= 0x7FFFFFFF)
    d_i64 = 0 if d_i32 else _i64_bits(d_rt_a)
    d0 = (dir_pg, d, dir_bm, kv_mode, splits > 1, use_plan, causal, has_mods)
    d1 = (use_iglp, pv_wm, i32_kv, same_kv, per_blk)
    dk0 = ("dir", dev_idx, dt_k, k_lse.dtype, alibi_arg.dtype, d_am, d_i64)
    for pv_m in (0, 1) if (d == 256 and mk > 2048) else (-1,):
        dcfg = (*d0, *d1, pv_m)
        dk = (*dk0, dcfg, dir_sc)
        da = (*d_ten, *d_rt_a, dcfg, *dlays)
        _go(int8_direct_prefill_kernel, dk, dgx, dgy, dgz, da, _CP_KW[dir_sc])

    if splits > 1:
        sp_pad = triton.next_power_of_2(splits)
        mcfg = (d, sp_pad, use_plan, causal)
        m_lse = lse if lse is not None else sp_max
        m_t = (part_o, sp_max, sp_den, out, m_lse, cu_seqlens_q, s_bid, dir_te, dir_rt)
        mr = (hq, b, b_steps, splits, dir_qt, w_lse, tq, dir_slots, os0, os1)
        m_a = (*m_t, *mr, mcfg)
        m_am = -1 if all_al16 else _align_bits(m_t)
        m_i64 = 0 if all_i32 else _i64_bits(mr)
        mk_k = ("mrg", dev_idx, out.dtype, m_lse.dtype, dt_k[4], m_am, m_i64, mcfg)
        _go(merge_prefill_splits_kernel, mk_k, dir_slots, hq, 1, m_a, _MRG_KW)
    return True
