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

import logging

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
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.common import (
    compact_ragged_tile_coords,
    online_softmax_stats,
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
        acc_ = tl.dot(P, bV, acc_)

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
    LOGICAL_KV: tl.constexpr,  # 0: original KV, 1: packed, 2: packed streaming PV
    BATCH: tl.constexpr,
    COMPACT: tl.constexpr,
    FOLD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DECODE_FASTPATH: tl.constexpr = False,
    RESIDUAL_PATH: tl.constexpr = True,
    SELECT_RESIDUAL: tl.constexpr = False,
    RESIDUAL_FLAGS=None,
    SHORT_MERGE: tl.constexpr = False,
    PROGRAM_TILE=None,
    BATCH_ID=None,
    HEAD_ID=None,
    STREAM_MIXED_PV: tl.constexpr = False,
    HEAD_FIRST: tl.constexpr = 0,  # Number of heads in the flattened tile/head grid.
):
    mapped_head = tl.program_id(0) % HEAD_FIRST if HEAD_FIRST else tl.program_id(2)
    mapped_tile = tl.program_id(0) // HEAD_FIRST if HEAD_FIRST else tl.program_id(0)
    enabled = tl.full((), True, tl.int1)
    if RESIDUAL_FLAGS is not None:
        kvhead_flag = mapped_head if FOLD else mapped_head // GROUP
        enabled = tl.load(RESIDUAL_FLAGS + kvhead_flag) != 0
    if enabled:
        program_tile = mapped_tile if PROGRAM_TILE is None else PROGRAM_TILE
        tile, batch, head = (
            program_tile // KV_SPLITS,
            tl.program_id(1) if BATCH_ID is None else BATCH_ID,
            mapped_head if HEAD_ID is None else HEAD_ID,
        )
        split_id = program_tile % KV_SPLITS
        kv_head = head if FOLD else head // GROUP
        query_tile: tl.constexpr = BM // GROUP if FOLD else BM
        active = tl.full((), True, tl.int1)
        if COMPACT:
            tile, batch, active = compact_ragged_tile_coords(
                tile, CUQ, BATCH, query_tile
            )
        q_start = tl.load(CUQ + batch)
        nq = tl.load(CUQ + batch + 1) - q_start
        if PAGED:
            k_start = 0
            nk = tl.load(USED + batch)
        else:
            k_start = tl.load(CUK + batch)
            nk = tl.load(CUK + batch + 1) - k_start
        if SELECT_RESIDUAL:
            # Uniform per-head V scales allow selecting a separately compiled path.
            # This bounds the omitted P-rounding contribution, including subnormals,
            # after normalization over the actual KV length.
            v_magnitude = tl.abs(tl.load(VS + batch * vs0 + kv_head * vs1))
            rounding_bound = (
                v_magnitude * 128.0 * (0.00048828125 + nk * 0.000000029802322387695312)
            )
            active = active & ((rounding_bound > 0.01) == RESIDUAL_PATH)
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
            # Modes 2/3 use a merge that never reads inactive partials. Mode 3
            # also delegates exact single-V output to that merge when LSE is off.
            # Explicit split hints can greatly exceed the actual key tile count.
            # Initialize empty partials without loading Q/K/V or running dot products.
            if DECODE_FASTPATH < 2 and active & (tile * query_tile < nq):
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
                    address = (
                        LSE + split_id * LSE_SPLIT_STRIDE + h * TOTAL_Q + q_start + m
                    )
                    tl.store(address, float("-inf"), m < nq)
                    tl.store(address + LSE_SPLIT_STRIDE // 2, 0.0, m < nq)
        elif single_key:
            # Mode 3 leaves exact single-V output to the decoder's merge kernel.
            if DECODE_FASTPATH != 3 and active & (tile == 0):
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
                    score = tl.sum(
                        query.to(tl.int32) * key[None, :].to(tl.int32), 1
                    ).to(tl.float32)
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
                # Short decode computes QK in exact INT32 D128 fragments.
                # Keep the full-width K/Q conversion out of the live PV state.
                DECODE_CHUNK_QK: tl.constexpr = SHORT_MERGE
                if not DECODE_CHUNK_QK:
                    q = tl.load(
                        Q + (q_start + m[:, None]) * sq + h[:, None] * hq + d[None, :],
                        (m[:, None] < nq) & (d[None, :] < HEAD_DIM),
                        0,
                    )
                q_scale = tl.load(
                    QS + batch * qs0 + h * qs1 + m // 128 * qs2, m < nq, 0
                )
                if not COMPACT and CAP <= 0 and (not HAS_ALIBI):
                    q_scale = q_scale * (SCALE * 1.4426950408889634)
                maximum = tl.full((BM,), float("-inf"), tl.float32)
                denom = tl.full((BM,), 0, tl.float32)
                acc = tl.full((BM, D), 0, tl.float32)
                # Retain both FP16 probability terms and FP32 accumulators.
                # Each D128 accumulator stays in the native MMA orientation.
                DECODE_NATIVE_PV: tl.constexpr = SHORT_MERGE and vs2 == 0
                if DECODE_NATIVE_PV:
                    decode_dims = tl.arange(0, 128)
                    decode_acc0 = tl.full((128, BM), 0, tl.float32)
                    decode_acc1 = tl.full((128, BM), 0, tl.float32)
                SPLIT_PV: tl.constexpr = (
                    HEAD_DIM == 256
                    and LOGICAL_KV
                    and not RESIDUAL_PATH
                    and vs2 == 0
                    and hk // HEAD_DIM <= 8192
                )
                # Keep two FP32 D128 accumulators in MMA orientation and load
                # each V slice immediately before its dot. This reduces the live
                # V/conversion state on the native MetaX compiler. The residual
                # path retains its high-plus-low probability compensation.
                STREAM_PV: tl.constexpr = (
                    (LOGICAL_KV == 2 or STREAM_MIXED_PV)
                    and HEAD_DIM == 256
                    and LOGICAL_KV
                    and not RESIDUAL_PATH
                    and vs2 == 0
                )
                if STREAM_PV:
                    pv_dims = tl.arange(0, 128)
                    pv_acc0 = tl.full((128, BM), 0, tl.float32)
                    pv_acc1 = tl.full((128, BM), 0, tl.float32)
                if SPLIT_PV:
                    acc0 = tl.full((BM, 128), 0, tl.float32)
                    acc1 = tl.full((BM, 128), 0, tl.float32)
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
                        begin_block, stop_block = (first, end_block)
                    if KV_SPLITS > 1:
                        blocks_per_split = tl.cdiv(tl.cdiv(nk, BN), KV_SPLITS)
                        begin_block = tl.maximum(
                            begin_block, split_id * blocks_per_split
                        )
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
                        if not DECODE_CHUNK_QK:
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
                        ks = tl.load(
                            KS + batch * ks0 + kv_head * ks1 + descale_block * ks2
                        )
                        vs = tl.load(
                            VS + batch * vs0 + kv_head * vs1 + descale_block * vs2
                        )
                        if DECODE_CHUNK_QK:
                            scores = tl.trans(
                                flash_int8_qk_d128_fragments(
                                    Q,
                                    K,
                                    k_row,
                                    q_start,
                                    m,
                                    h,
                                    n,
                                    nq,
                                    nk,
                                    kv_head,
                                    sq,
                                    hq,
                                    hk,
                                    BM,
                                    BN,
                                    not use_dense or mask_phase == 1,
                                )
                            ).to(tl.float32)
                        else:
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
                        if STREAM_PV:
                            # A CTA-wide decision preserves every online-softmax
                            # rescaling. Skip only the exact identity alpha == 1.
                            # Long KV contexts lose more to the branch than they save.
                            SCALE_GUARD: tl.constexpr = (
                                not STREAM_MIXED_PV
                                and BM >= 64
                                and hk // HEAD_DIM <= 8192
                            )
                            needs_scale = tl.full((), True, tl.int1)
                            if SCALE_GUARD:
                                needs_scale = (
                                    tl.max((alpha != 1.0).to(tl.int32), 0) != 0
                                )
                            pt = tl.trans(probabilities.to(tl.float16))
                            if not use_dense or mask_phase == 1:
                                v0 = tl.load(
                                    V
                                    + v_row[:, None]
                                    + kv_head * hv
                                    + (pv_dims[None, :] + 0),
                                    (n[:, None] < nk)
                                    & (pv_dims[None, :] + 0 < HEAD_DIM),
                                    0,
                                ).to(tl.float16)
                            else:
                                v0 = tl.load(
                                    V
                                    + v_row[:, None]
                                    + kv_head * hv
                                    + (pv_dims[None, :] + 0),
                                    pv_dims[None, :] + 0 < HEAD_DIM,
                                    0,
                                ).to(tl.float16)
                            pv_acc0 = tl.dot(
                                tl.trans(v0),
                                pt,
                                flash_int8_conditional_scale(
                                    pv_acc0, alpha[None, :], needs_scale, SCALE_GUARD
                                ),
                            )
                            if not use_dense or mask_phase == 1:
                                v1 = tl.load(
                                    V
                                    + v_row[:, None]
                                    + kv_head * hv
                                    + (pv_dims[None, :] + 128),
                                    (n[:, None] < nk)
                                    & (pv_dims[None, :] + 128 < HEAD_DIM),
                                    0,
                                ).to(tl.float16)
                            else:
                                v1 = tl.load(
                                    V
                                    + v_row[:, None]
                                    + kv_head * hv
                                    + (pv_dims[None, :] + 128),
                                    pv_dims[None, :] + 128 < HEAD_DIM,
                                    0,
                                ).to(tl.float16)
                            pv_acc1 = tl.dot(
                                tl.trans(v1),
                                pt,
                                flash_int8_conditional_scale(
                                    pv_acc1, alpha[None, :], needs_scale, SCALE_GUARD
                                ),
                            )
                        elif DECODE_NATIVE_PV:
                            p_hi = probabilities.to(tl.float16)
                            p_lo = (probabilities - p_hi.to(tl.float32)).to(tl.float16)
                            pt_hi = tl.trans(p_hi)
                            pt_lo = tl.trans(p_lo)
                            v0 = tl.load(
                                V
                                + v_row[:, None]
                                + kv_head * hv
                                + decode_dims[None, :],
                                n[:, None] < nk,
                                0,
                            ).to(tl.float16)
                            decode_acc0 = tl.dot(
                                tl.trans(v0), pt_lo, decode_acc0 * alpha[None, :]
                            )
                            decode_acc0 = tl.dot(tl.trans(v0), pt_hi, decode_acc0)
                            v1 = tl.load(
                                V
                                + v_row[:, None]
                                + kv_head * hv
                                + decode_dims[None, :]
                                + 128,
                                n[:, None] < nk,
                                0,
                            ).to(tl.float16)
                            decode_acc1 = tl.dot(
                                tl.trans(v1), pt_lo, decode_acc1 * alpha[None, :]
                            )
                            decode_acc1 = tl.dot(tl.trans(v1), pt_hi, decode_acc1)
                        else:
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
                            if RESIDUAL_PATH:
                                v_t = tl.trans(v.to(tl.float16))
                                p_hi = probabilities.to(tl.float16)
                                p_lo = (probabilities - p_hi.to(tl.float32)).to(
                                    tl.float16
                                )
                                pv_lo = tl.dot(
                                    v_t, tl.trans(p_lo), out_dtype=tl.float32
                                )
                                weighted_v = tl.trans(
                                    tl.dot(v_t, tl.trans(p_hi), pv_lo)
                                )
                                if vs2 == 0:
                                    acc = acc * alpha[:, None] + weighted_v
                                else:
                                    acc = acc * alpha[:, None] + weighted_v * vs
                            elif SPLIT_PV:
                                v0, v1 = tl.split(
                                    tl.permute(
                                        tl.reshape(v.to(tl.float16), (BN, 2, 128)),
                                        (0, 2, 1),
                                    )
                                )
                                pt = tl.trans(probabilities.to(tl.float16))
                                acc0 = tl.trans(
                                    tl.dot(
                                        tl.trans(v0),
                                        pt,
                                        tl.trans(acc0 * alpha[:, None]),
                                    )
                                )
                                acc1 = tl.trans(
                                    tl.dot(
                                        tl.trans(v1),
                                        pt,
                                        tl.trans(acc1 * alpha[:, None]),
                                    )
                                )
                            elif vs2 == 0:
                                acc = tl.trans(
                                    tl.dot(
                                        tl.trans(v.to(tl.float16)),
                                        tl.trans(probabilities.to(tl.float16)),
                                        tl.trans(acc * alpha[:, None]),
                                    )
                                )
                            else:
                                partial = tl.trans(
                                    tl.dot(
                                        tl.trans(v.to(tl.float16)),
                                        tl.trans(probabilities.to(tl.float16)),
                                        out_dtype=tl.float32,
                                    )
                                )
                                acc = acc * alpha[:, None] + partial * vs
                if DECODE_NATIVE_PV:
                    acc = tl.reshape(
                        tl.permute(
                            tl.join(tl.trans(decode_acc0), tl.trans(decode_acc1)),
                            (0, 2, 1),
                        ),
                        (BM, D),
                    )
                elif STREAM_PV:
                    joined_128_0 = tl.reshape(
                        tl.permute(
                            tl.join(tl.trans(pv_acc0), tl.trans(pv_acc1)), (0, 2, 1)
                        ),
                        (BM, 256),
                    )
                    acc = joined_128_0
                elif SPLIT_PV:
                    acc = tl.reshape(
                        tl.permute(tl.join(acc0, acc1), (0, 2, 1)), (BM, D)
                    )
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
                            LSE
                            + split_id * LSE_SPLIT_STRIDE
                            + h * TOTAL_Q
                            + q_start
                            + m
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


@triton.jit
def flash_varlen_int8_decode_launch(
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
    META: tl.constexpr,
):
    # Pack compile-time arguments to reduce Python/JIT binding overhead.
    # META follows the order of the forward kernel's constexpr parameters.
    enabled = tl.full((), True, tl.int1)
    if META[43] >= 2:
        batch = tl.program_id(1)
        if META[26]:
            length = tl.load(USED + batch)
        else:
            length = tl.load(CUK + batch + 1) - tl.load(CUK + batch)
        blocks = tl.cdiv(length, META[42])
        per_split = tl.cdiv(blocks, META[34])
        enabled = (tl.program_id(0) % META[34]) * per_split < blocks
        if META[43] == 3:
            enabled = enabled & (length != 1)
        # Lengths 2..32 are completed directly in the merge entry.
        # This avoids executing the short tile on the padded split-KV grid.
        if META[46]:
            enabled = enabled & ((length > 32) | (length <= 1))
    if enabled:
        flash_varlen_int8_fwd_kernel(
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
            sq=META[0],
            hq=META[1],
            sk=META[2],
            hk=META[3],
            pk=META[4],
            sv=META[5],
            hv=META[6],
            pv=META[7],
            so=META[8],
            ho=META[9],
            qs0=META[10],
            qs1=META[11],
            qs2=META[12],
            ks0=META[13],
            ks1=META[14],
            ks2=META[15],
            vs0=META[16],
            vs1=META[17],
            vs2=META[18],
            table_stride=META[19],
            alibi_stride=META[20],
            TOTAL_Q=META[21],
            GROUP=META[22],
            HEAD_DIM=META[23],
            D=META[24],
            PAGE=META[25],
            PAGED=META[26],
            CAUSAL=META[27],
            LEFT=META[28],
            RIGHT=META[29],
            CAP=META[30],
            SCALE=META[31],
            HAS_ALIBI=META[32],
            WRITE_LSE=META[33],
            KV_SPLITS=META[34],
            OUT_SPLIT_STRIDE=META[35],
            LSE_SPLIT_STRIDE=META[36],
            LOGICAL_KV=META[37],
            BATCH=META[38],
            COMPACT=META[39],
            FOLD=META[40],
            BM=META[41],
            BN=META[42],
            DECODE_FASTPATH=META[43],
            RESIDUAL_PATH=META[44],
            SELECT_RESIDUAL=META[45],
        )


@triton.jit
def flash_varlen_int8_single_value(
    V, OUT, CUQ, CUK, USED, TABLE, VS, INFO: tl.constexpr
):
    # max Q = max K = 1, no LSE. Device lengths still handle empty requests.
    # INFO: paged, table stride, V page/token/head strides, scale batch/head
    # strides, GQA group size, and output row/head strides.
    batch, head = tl.program_id(0), tl.program_id(1)
    row = tl.load(CUQ + batch)
    end = tl.load(CUQ + batch + 1)
    if row < end:
        if INFO[0]:
            nk = tl.load(USED + batch)
            page = tl.load(TABLE + batch * INFO[1], nk > 0, 0).to(tl.int64)
            start = page * INFO[2]
        else:
            first = tl.load(CUK + batch)
            nk = tl.load(CUK + batch + 1) - first
            start = first * INFO[3]
        dims = tl.arange(0, 256)
        value = tl.load(V + start + head * INFO[4] + dims, nk > 0, 0).to(tl.float32)
        scale = tl.load(VS + batch * INFO[5] + head * INFO[6], nk > 0, 0)
        heads = head * INFO[7] + tl.arange(0, INFO[7])
        result = tl.where(nk > 0, value * scale, 0.0)
        tl.store(
            OUT + row * INFO[8] + heads[:, None] * INFO[9] + dims[None, :],
            result[None, :],
        )


@triton.jit
def flash_varlen_int8_decode_merge(
    PARTIAL,
    STATS,
    OUT,
    LSE,
    CUQ,
    CUK,
    USED,
    V,
    VS,
    TABLE,
    TOTAL: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    BN: tl.constexpr,
    PAGED: tl.constexpr,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    GROUP: tl.constexpr,
    VINFO: tl.constexpr,
    Q=None,
    K=None,
    QS=None,
    KS=None,
    ALIBI=None,
    META: tl.constexpr = None,
):
    # Keep one CTA per query head for long-KV merge parallelism.
    # VINFO: page/token/head strides, scale batch/head strides, table stride.
    batch, head = tl.program_id(0), tl.program_id(1)
    kvhead = head // GROUP
    row = tl.load(CUQ + batch)
    end = tl.load(CUQ + batch + 1)
    if row < end:
        if PAGED:
            nk = tl.load(USED + batch)
        else:
            nk = tl.load(CUK + batch + 1) - tl.load(CUK + batch)
        blocks = tl.cdiv(nk, BN)
        active = tl.cdiv(blocks, tl.maximum(tl.cdiv(blocks, SPLITS), 1))
        dims = tl.arange(0, D)
        # One CTA per KV head writes the entire GQA group on the short path.
        # Other requests retain the original split reduction below.
        short = tl.full((), False, tl.int1)
        if META is not None:
            short = (nk > 1) & (nk <= 32)
            if short:
                if head % GROUP == 0:
                    flash_varlen_int8_fwd_kernel(
                        Q,
                        K,
                        V,
                        OUT,
                        LSE,
                        CUQ,
                        CUK,
                        USED,
                        TABLE,
                        QS,
                        KS,
                        VS,
                        ALIBI,
                        sq=META[0],
                        hq=META[1],
                        sk=META[2],
                        hk=META[3],
                        pk=META[4],
                        sv=META[5],
                        hv=META[6],
                        pv=META[7],
                        so=OUT_ROW,
                        ho=OUT_HEAD,
                        qs0=META[10],
                        qs1=META[11],
                        qs2=META[12],
                        ks0=META[13],
                        ks1=META[14],
                        ks2=META[15],
                        vs0=META[16],
                        vs1=META[17],
                        vs2=META[18],
                        table_stride=META[19],
                        alibi_stride=META[20],
                        TOTAL_Q=META[21],
                        GROUP=META[22],
                        HEAD_DIM=META[23],
                        D=META[24],
                        PAGE=META[25],
                        PAGED=META[26],
                        CAUSAL=META[27],
                        LEFT=META[28],
                        RIGHT=META[29],
                        CAP=META[30],
                        SCALE=META[31],
                        HAS_ALIBI=META[32],
                        WRITE_LSE=WRITE_LSE,
                        KV_SPLITS=1,
                        OUT_SPLIT_STRIDE=0,
                        LSE_SPLIT_STRIDE=0,
                        LOGICAL_KV=META[37],
                        BATCH=META[38],
                        COMPACT=META[39],
                        FOLD=META[40],
                        BM=META[41],
                        BN=32,
                        DECODE_FASTPATH=2,
                        RESIDUAL_PATH=META[44],
                        SELECT_RESIDUAL=META[45],
                        SHORT_MERGE=True,
                        PROGRAM_TILE=0,
                        BATCH_ID=batch,
                        HEAD_ID=head // GROUP,
                    )
        if not short:
            if nk == 1 and not WRITE_LSE:
                if PAGED:
                    page = tl.load(TABLE + batch * VINFO[5]).to(tl.int64)
                    v_row = page * VINFO[0]
                else:
                    k_start = tl.load(CUK + batch)
                    v_row = k_start * VINFO[1]
                value = tl.load(V + v_row + kvhead * VINFO[2] + dims).to(tl.float32)
                scale = tl.load(VS + batch * VINFO[3] + kvhead * VINFO[4])
                tl.store(OUT + row * OUT_ROW + head * OUT_HEAD + dims, value * scale)
            elif active <= 1:
                max_one = tl.load(STATS + head * TOTAL + row, active > 0, float("-inf"))
                den_one = tl.load(STATS + (HEADS + head) * TOTAL + row, active > 0, 0.0)
                val_one = tl.load(
                    PARTIAL + (row * HEADS + head) * D + dims, active > 0, 0.0
                )
                out_one = val_one / tl.where(den_one > 0, den_one, 1.0)
                tl.store(OUT + row * OUT_ROW + head * OUT_HEAD + dims, out_one)
                if WRITE_LSE:
                    lse_one = tl.where(
                        den_one > 0,
                        max_one * 0.6931471805599453 + tl.log(den_one),
                        float("inf"),
                    )
                    tl.store(LSE + head * TOTAL + row, lse_one)
            else:
                splits = tl.arange(0, triton.next_power_of_2(SPLITS))
                maxima = tl.load(
                    STATS + (splits * 2 * HEADS + head) * TOTAL + row,
                    splits < active,
                    float("-inf"),
                )
                maximum = tl.max(maxima, 0)
                safe_max = tl.where(maximum == float("-inf"), 0.0, maximum)
                weight = tl.exp2(maxima - safe_max)
                denominators = tl.load(
                    STATS + ((splits * 2 + 1) * HEADS + head) * TOTAL + row,
                    splits < active,
                    0.0,
                )
                denom = tl.sum(weight * denominators, 0)
                values = tl.load(
                    PARTIAL
                    + ((splits[:, None] * TOTAL + row) * HEADS + head) * D
                    + dims[None, :],
                    splits[:, None] < active,
                    0.0,
                )
                result = tl.sum(values * weight[:, None], 0) / tl.where(
                    denom > 0, denom, 1.0
                )
                tl.store(OUT + row * OUT_ROW + head * OUT_HEAD + dims, result)
                if WRITE_LSE:
                    result_lse = tl.where(
                        denom > 0,
                        maximum * 0.6931471805599453 + tl.log(denom),
                        float("inf"),
                    )
                    tl.store(LSE + head * TOTAL + row, result_lse)


@triton.jit
def flash_varlen_int8_residual_flags(
    CUQ,
    CUK,
    USED,
    VS,
    FLAGS,
    BATCH: tl.constexpr,
    PAGED: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
):
    head = tl.program_id(0)
    batches = tl.arange(0, triton.next_power_of_2(BATCH))
    valid = batches < BATCH
    nq = tl.load(CUQ + batches + 1, valid, 0) - tl.load(CUQ + batches, valid, 0)
    if PAGED:
        nk = tl.load(USED + batches, valid, 0)
    else:
        nk = tl.load(CUK + batches + 1, valid, 0) - tl.load(CUK + batches, valid, 0)
    scale = tl.load(VS + batches * VS0 + head * VS1, valid & (nk > 0) & (nq > 0), 0)
    bound = tl.abs(scale) * 128.0 * (0.00048828125 + nk * 0.000000029802322387695312)
    needed = tl.max((bound > 0.01).to(tl.int32), 0)
    tl.store(FLAGS + head, needed)


@triton.jit
def flash_int8_qk_d128_fragments(
    Q,
    K,
    k_row,
    q_start,
    m,
    h,
    n,
    nq,
    nk,
    kv_head,
    SQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BORDER: tl.constexpr,
):
    dims = tl.arange(0, 128)
    q0 = tl.load(
        Q + (q_start + m[:, None]) * SQ + h[:, None] * HQ + dims[None, :],
        m[:, None] < nq,
        0,
    )
    if BORDER:
        k0 = tl.load(
            K + k_row[None, :] + kv_head * HK + dims[:, None], n[None, :] < nk, 0
        )
    else:
        k0 = tl.load(K + k_row[None, :] + kv_head * HK + dims[:, None])
    scores = tl.dot(tl.trans(k0), tl.trans(q0), out_dtype=tl.int32)
    q1 = tl.load(
        Q + (q_start + m[:, None]) * SQ + h[:, None] * HQ + dims[None, :] + 128,
        m[:, None] < nq,
        0,
    )
    if BORDER:
        k1 = tl.load(
            K + k_row[None, :] + kv_head * HK + dims[:, None] + 128, n[None, :] < nk, 0
        )
    else:
        k1 = tl.load(K + k_row[None, :] + kv_head * HK + dims[:, None] + 128)
    return tl.dot(tl.trans(k1), tl.trans(q1), scores, out_dtype=tl.int32)


@triton.jit
def flash_varlen_int8_decode_merge_legacy(
    PARTIAL,
    STATS,
    OUT,
    LSE,
    CUQ,
    CUK,
    USED,
    V,
    VS,
    TABLE,
    TOTAL: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    BN: tl.constexpr,
    PAGED: tl.constexpr,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    GROUP: tl.constexpr,
    VINFO: tl.constexpr,
):
    # Keep one CTA per query head for long-KV merge parallelism.
    # VINFO: page/token/head strides, scale batch/head strides, table stride.
    batch, head = tl.program_id(0), tl.program_id(1)
    kvhead = head // GROUP
    row = tl.load(CUQ + batch)
    end = tl.load(CUQ + batch + 1)
    if row < end:
        if PAGED:
            nk = tl.load(USED + batch)
        else:
            nk = tl.load(CUK + batch + 1) - tl.load(CUK + batch)
        blocks = tl.cdiv(nk, BN)
        active = tl.cdiv(blocks, tl.maximum(tl.cdiv(blocks, SPLITS), 1))
        dims = tl.arange(0, D)
        if nk == 1 and not WRITE_LSE:
            if PAGED:
                page = tl.load(TABLE + batch * VINFO[5]).to(tl.int64)
                v_row = page * VINFO[0]
            else:
                k_start = tl.load(CUK + batch)
                v_row = k_start * VINFO[1]
            value = tl.load(V + v_row + kvhead * VINFO[2] + dims).to(tl.float32)
            scale = tl.load(VS + batch * VINFO[3] + kvhead * VINFO[4])
            tl.store(OUT + row * OUT_ROW + head * OUT_HEAD + dims, value * scale)
        elif active <= 1:
            max_one = tl.load(STATS + head * TOTAL + row, active > 0, float("-inf"))
            den_one = tl.load(STATS + (HEADS + head) * TOTAL + row, active > 0, 0.0)
            val_one = tl.load(
                PARTIAL + (row * HEADS + head) * D + dims, active > 0, 0.0
            )
            out_one = val_one / tl.where(den_one > 0, den_one, 1.0)
            tl.store(OUT + row * OUT_ROW + head * OUT_HEAD + dims, out_one)
            if WRITE_LSE:
                lse_one = tl.where(
                    den_one > 0,
                    max_one * 0.6931471805599453 + tl.log(den_one),
                    float("inf"),
                )
                tl.store(LSE + head * TOTAL + row, lse_one)
        else:
            splits = tl.arange(0, triton.next_power_of_2(SPLITS))
            maxima = tl.load(
                STATS + (splits * 2 * HEADS + head) * TOTAL + row,
                splits < active,
                float("-inf"),
            )
            maximum = tl.max(maxima, 0)
            safe_max = tl.where(maximum == float("-inf"), 0.0, maximum)
            weight = tl.exp2(maxima - safe_max)
            denominators = tl.load(
                STATS + ((splits * 2 + 1) * HEADS + head) * TOTAL + row,
                splits < active,
                0.0,
            )
            denom = tl.sum(weight * denominators, 0)
            values = tl.load(
                PARTIAL
                + ((splits[:, None] * TOTAL + row) * HEADS + head) * D
                + dims[None, :],
                splits[:, None] < active,
                0.0,
            )
            result = tl.sum(values * weight[:, None], 0) / tl.where(
                denom > 0, denom, 1.0
            )
            tl.store(OUT + row * OUT_ROW + head * OUT_HEAD + dims, result)
            if WRITE_LSE:
                result_lse = tl.where(
                    denom > 0,
                    maximum * 0.6931471805599453 + tl.log(denom),
                    float("inf"),
                )
                tl.store(LSE + head * TOTAL + row, result_lse)


@triton.jit
def flash_varlen_int8_mixed_main(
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
    LOGICAL_KV: tl.constexpr,  # 0: original KV, 1: packed, 2: packed streaming PV
    BATCH: tl.constexpr,
    COMPACT: tl.constexpr,
    FOLD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DECODE_FASTPATH: tl.constexpr = False,
    RESIDUAL_PATH: tl.constexpr = True,
    SELECT_RESIDUAL: tl.constexpr = False,
    RESIDUAL_FLAGS=None,
    SHORT_MERGE: tl.constexpr = False,
    PROGRAM_TILE=None,
    BATCH_ID=None,
    HEAD_ID=None,
    HEAD_FIRST: tl.constexpr = 0,  # Number of heads in the flattened tile/head grid.
):
    batch = tl.program_id(1)
    q_start = tl.load(CUQ + batch)
    nq = tl.load(CUQ + batch + 1) - q_start
    nk = tl.load(USED + batch)
    if not ((nq > 0) & (nq <= 32) & (nk >= 8192)):
        flash_varlen_int8_fwd_kernel(
            Q=Q,
            K=K,
            V=V,
            O=O,
            LSE=LSE,
            CUQ=CUQ,
            CUK=CUK,
            USED=USED,
            TABLE=TABLE,
            QS=QS,
            KS=KS,
            VS=VS,
            ALIBI=ALIBI,
            sq=sq,
            hq=hq,
            sk=sk,
            hk=hk,
            pk=pk,
            sv=sv,
            hv=hv,
            pv=pv,
            so=so,
            ho=ho,
            qs0=qs0,
            qs1=qs1,
            qs2=qs2,
            ks0=ks0,
            ks1=ks1,
            ks2=ks2,
            vs0=vs0,
            vs1=vs1,
            vs2=vs2,
            table_stride=table_stride,
            alibi_stride=alibi_stride,
            TOTAL_Q=TOTAL_Q,
            GROUP=GROUP,
            HEAD_DIM=HEAD_DIM,
            D=D,
            PAGE=PAGE,
            PAGED=PAGED,
            CAUSAL=CAUSAL,
            LEFT=LEFT,
            RIGHT=RIGHT,
            CAP=CAP,
            SCALE=SCALE,
            HAS_ALIBI=HAS_ALIBI,
            WRITE_LSE=WRITE_LSE,
            KV_SPLITS=KV_SPLITS,
            OUT_SPLIT_STRIDE=OUT_SPLIT_STRIDE,
            LSE_SPLIT_STRIDE=LSE_SPLIT_STRIDE,
            LOGICAL_KV=LOGICAL_KV,
            BATCH=BATCH,
            COMPACT=COMPACT,
            FOLD=FOLD,
            BM=BM,
            BN=BN,
            DECODE_FASTPATH=DECODE_FASTPATH,
            RESIDUAL_PATH=RESIDUAL_PATH,
            SELECT_RESIDUAL=SELECT_RESIDUAL,
            RESIDUAL_FLAGS=RESIDUAL_FLAGS,
            SHORT_MERGE=SHORT_MERGE,
            PROGRAM_TILE=PROGRAM_TILE,
            BATCH_ID=BATCH_ID,
            HEAD_ID=HEAD_ID,
            # Keep two D128 accumulators in MMA order and load one V slice
            # at a time on the packed, broadcast-scale mixed main path.
            STREAM_MIXED_PV=HEAD_DIM == 256
            and LOGICAL_KV == 1
            and not RESIDUAL_PATH
            and vs2 == 0,
            HEAD_FIRST=HEAD_FIRST,
        )


@triton.jit
def flash_varlen_int8_mixed_short(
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
    LOGICAL_KV: tl.constexpr,  # 0: original KV, 1: packed, 2: packed streaming PV
    BATCH: tl.constexpr,
    COMPACT: tl.constexpr,
    FOLD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DECODE_FASTPATH: tl.constexpr = False,
    RESIDUAL_PATH: tl.constexpr = True,
    SELECT_RESIDUAL: tl.constexpr = False,
    RESIDUAL_FLAGS=None,
    SHORT_MERGE: tl.constexpr = False,
    PROGRAM_TILE=None,
    BATCH_ID=None,
    HEAD_ID=None,
):
    batch = tl.program_id(1)
    q_start = tl.load(CUQ + batch)
    nq = tl.load(CUQ + batch + 1) - q_start
    nk = tl.load(USED + batch)
    if (nq > 0) & (nq <= 32) & (nk >= 8192):
        # Input Q stays at its original ragged offset; partial output rows use
        # batch * 32. Only the resulting in-bounds partial addresses are used.
        output_shift = batch * 32 - q_start
        flash_varlen_int8_fwd_kernel(
            Q=Q,
            K=K,
            V=V,
            O=O + output_shift * so,
            LSE=LSE + output_shift,
            CUQ=CUQ,
            CUK=CUK,
            USED=USED,
            TABLE=TABLE,
            QS=QS,
            KS=KS,
            VS=VS,
            ALIBI=ALIBI,
            sq=sq,
            hq=hq,
            sk=sk,
            hk=hk,
            pk=pk,
            sv=sv,
            hv=hv,
            pv=pv,
            so=so,
            ho=ho,
            qs0=qs0,
            qs1=qs1,
            qs2=qs2,
            ks0=ks0,
            ks1=ks1,
            ks2=ks2,
            vs0=vs0,
            vs1=vs1,
            vs2=vs2,
            table_stride=table_stride,
            alibi_stride=alibi_stride,
            TOTAL_Q=BATCH * 32,
            GROUP=GROUP,
            HEAD_DIM=HEAD_DIM,
            D=D,
            PAGE=PAGE,
            PAGED=PAGED,
            CAUSAL=CAUSAL,
            LEFT=LEFT,
            RIGHT=RIGHT,
            CAP=CAP,
            SCALE=SCALE,
            HAS_ALIBI=HAS_ALIBI,
            WRITE_LSE=WRITE_LSE,
            KV_SPLITS=KV_SPLITS,
            OUT_SPLIT_STRIDE=OUT_SPLIT_STRIDE,
            LSE_SPLIT_STRIDE=LSE_SPLIT_STRIDE,
            LOGICAL_KV=LOGICAL_KV,
            BATCH=BATCH,
            COMPACT=False,
            FOLD=False,
            BM=BM,
            BN=BN,
            DECODE_FASTPATH=False,
            RESIDUAL_PATH=True,
            SELECT_RESIDUAL=False,
            RESIDUAL_FLAGS=None,
            SHORT_MERGE=SHORT_MERGE,
            PROGRAM_TILE=PROGRAM_TILE,
            BATCH_ID=BATCH_ID,
            HEAD_ID=HEAD_ID,
        )


@triton.jit
def flash_varlen_int8_mixed_merge(
    PARTIAL,
    STATS,
    OUT,
    LSE,
    CUQ,
    USED,
    TOTAL: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BATCH: tl.constexpr,
    SPLITS: tl.constexpr,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    slot, head = tl.program_id(0), tl.program_id(1)
    batch, qrow = slot // 32, slot % 32
    q_start = tl.load(CUQ + batch)
    nq = tl.load(CUQ + batch + 1) - q_start
    nk = tl.load(USED + batch)
    if (nq > 0) & (nq <= 32) & (nk >= 8192) & (qrow < nq):
        slots: tl.constexpr = BATCH * 32
        parts = tl.arange(0, triton.next_power_of_2(SPLITS))
        dims = tl.arange(0, D)
        maxima = tl.load(
            STATS + (parts * 2 * HEADS + head) * slots + slot,
            parts < SPLITS,
            float("-inf"),
        )
        maximum = tl.max(maxima, 0)
        safe_max = tl.where(maximum == float("-inf"), 0.0, maximum)
        weights = tl.exp2(maxima - safe_max)
        den = tl.load(
            STATS + ((parts * 2 + 1) * HEADS + head) * slots + slot, parts < SPLITS, 0.0
        )
        denominator = tl.sum(weights * den, 0)
        values = tl.load(
            PARTIAL
            + ((parts[:, None] * slots + slot) * HEADS + head) * D
            + dims[None, :],
            parts[:, None] < SPLITS,
            0.0,
        )
        result = tl.sum(values * weights[:, None], 0) / tl.where(
            denominator > 0, denominator, 1.0
        )
        tl.store(OUT + (q_start + qrow) * OUT_ROW + head * OUT_HEAD + dims, result)
        if WRITE_LSE:
            lse = tl.where(
                denominator > 0,
                maximum * 0.6931471805599453 + tl.log(denominator),
                float("inf"),
            )
            tl.store(LSE + head * TOTAL + q_start + qrow, lse)


@triton.jit
def flash_int8_conditional_scale(acc, alpha, needs_scale, ENABLE: tl.constexpr):
    if ENABLE:
        if needs_scale:
            acc = acc * alpha
        return acc
    else:
        return acc * alpha
