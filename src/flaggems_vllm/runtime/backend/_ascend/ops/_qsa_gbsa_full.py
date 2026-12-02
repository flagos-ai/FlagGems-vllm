# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GBSA 256-token main kernel verified on Ascend 910B in experiment 123."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_compute_single_branch(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    CONTIGUOUS_K: tl.constexpr = False,
    FOLD_SCORE_SCALE: tl.constexpr = False,
    PREFETCH_PAGE_TABLE: tl.constexpr = False,
    NO_K_MASK: tl.constexpr = False,
    NO_V_MASK: tl.constexpr = False,
    FUSE_OUTPUT_GATE: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    # Experimental full-row prefetch: valid for the guarded width-539 workload.
    page_slots_539 = tl.arange(0, 1024)
    page_values_539 = tl.load(
        block_table_ptr + safe_request * stride_table_req + page_slots_539,
        mask=(page_slots_539 < PAGE_TABLE_WIDTH)
        & (request >= 0)
        & (request < num_requests),
        other=-1,
    )
    page_values_539 = tl.where(
        (page_values_539 >= 0) & (page_values_539 < num_cache_blocks),
        page_values_539,
        -1,
    ).to(tl.float32)

    # Ascend baseline contract: all columns are token indices; -1 is invalid.
    valid_count = TOPK

    # Cache the request's short page table once per program. Other shapes
    # retain the original per-index lookup below.
    if (
        PREFETCH_PAGE_TABLE
        and PAGE_TABLE_WIDTH == 88
        and NUM_SPLITS == 1
        and BLOCK_N == 64
        and GROUP_SIZE == 6
        and HEAD_DIM == 256
    ):
        page_slots = tl.arange(0, 128)
        table_values = tl.load(
            block_table_ptr + safe_request * stride_table_req + page_slots,
            mask=(page_slots < PAGE_TABLE_WIDTH)
            & (request >= 0)
            & (request < num_requests),
            other=-1,
        )
        # gather supports float32, but not int32 in the installed FlagTree.
        # Invalid IDs become -1; valid IDs are exactly representable because
        # the host enables this path only for <= 2**24 cache blocks.
        table_values = tl.where(
            (table_values >= 0) & (table_values < num_cache_blocks), table_values, -1
        ).to(tl.float32)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    # Attempt to hoist invariant Q transpose out of the KV loop.
    query_t = tl.trans(query)
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    if IS_FP8 or not FOLD_SCORE_SCALE:
        score_scale = softmax_scale * 1.4426950408889634
    else:
        score_scale = (HEAD_DIM**-0.5) * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    # The router selects this branch only after checking all 512 groups and the request page table.
    if NO_K_MASK and NO_V_MASK:
        for tile in range(split_id, tile_end, NUM_SPLITS):
            group_slots = tl.arange(0, BLOCK_N // 4)
            group = tl.load(
                indices_ptr
                + row * stride_indices_row
                + tile * (BLOCK_N // 4)
                + group_slots
            )
            group_page = group // (PAGE_SIZE // 4)
            page_fp = tl.gather(page_values_539, group_page, axis=0)
            gpage = page_fp.to(tl.int64)
            goffset = (group % (PAGE_SIZE // 4)) * 4
            gd = tl.arange(0, 4 * HEAD_DIM)
            packed_k = tl.load(
                k_cache_ptr
                + gpage[:, None] * stride_k_block
                + goffset[:, None] * stride_k_token
                + gd[None, :]
            )
            keys = tl.reshape(packed_k, (BLOCK_N, HEAD_DIM))
            packed_v = tl.load(
                v_cache_ptr
                + gpage[:, None] * stride_v_block
                + goffset[:, None] * stride_v_token
                + gd[None, :]
            )
            values = tl.reshape(packed_v, (BLOCK_N, HEAD_DIM))
            if IS_FP8:
                keys = keys.to(query.dtype)
            scores = tl.trans(tl.dot(keys, query_t)) * score_scale
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.math.exp2(scores - next_max[:, None])
            if IS_FP8:
                values = values.to(tl.float16)
            accumulator = tl.dot(
                probabilities.to(values.dtype), values, acc=accumulator * alpha[:, None]
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max
    else:
        for tile in range(split_id, tile_end, NUM_SPLITS):
            columns = tile * BLOCK_N + column_offsets  # noqa: F841
            # EXPERIMENT: fetch one page per four-token group, use 1-D gather
            # to avoid the 2-D broadcast/reshape that overflowed UB in trial 15.
            # Host guards physical page IDs to the exact float32 integer range.
            local = tl.arange(0, BLOCK_N)
            group_cols = tile * (BLOCK_N // 4) + local
            group = tl.load(
                indices_ptr + row * stride_indices_row + group_cols,
                mask=(local < BLOCK_N // 4) & (group_cols < TOPK // 4),
                other=-1,
            )
            group_page = tl.maximum(group, 0) // (PAGE_SIZE // 4)
            group_valid = (
                (local < BLOCK_N // 4)
                & (group_cols < TOPK // 4)
                & (request >= 0)
                & (request < num_requests)
                & (group >= 0)
                & (group_page < PAGE_TABLE_WIDTH)
            )
            selected_page = tl.gather(
                page_values_539, tl.minimum(group_page, PAGE_TABLE_WIDTH - 1), axis=0
            ).to(tl.int32)
            group_valid &= (selected_page >= 0) & (selected_page < num_cache_blocks)
            encoded_page = tl.where(group_valid, selected_page, -1).to(tl.float32)
            # Offsets are 0..124 and thus always exact as float32.
            encoded_offset = ((tl.maximum(group, 0) % (PAGE_SIZE // 4)) * 4).to(
                tl.float32
            )
            physical_page = tl.gather(encoded_page, local // 4, axis=0).to(tl.int32)
            page_offset = (  # noqa: F841
                tl.gather(encoded_offset, local // 4, axis=0).to(tl.int32) + local % 4
            )
            valid = physical_page >= 0
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)  # noqa: F841
            # Pack four consecutive token rows into one 4*D contiguous load.
            gcols = tl.arange(0, BLOCK_N // 4)
            gpage = tl.gather(encoded_page, gcols, axis=0).to(tl.int32)
            goffset = tl.gather(encoded_offset, gcols, axis=0).to(tl.int32)
            gvalid = gpage >= 0
            safe_gpage = tl.maximum(gpage, 0).to(tl.int64)
            gd = tl.arange(0, 4 * HEAD_DIM)
            # Experimental group load: K is [N,D], the left operand of dot.
            if NO_K_MASK:
                packed_k = tl.load(
                    k_cache_ptr
                    + safe_gpage[:, None] * stride_k_block
                    + goffset[:, None] * stride_k_token
                    + gd[None, :]
                )
            else:
                packed_k = tl.load(
                    k_cache_ptr
                    + safe_gpage[:, None] * stride_k_block
                    + goffset[:, None] * stride_k_token
                    + gd[None, :],
                    mask=gvalid[:, None],
                    other=0.0,
                )
            keys = tl.reshape(packed_k, (BLOCK_N, HEAD_DIM))
            if NO_V_MASK:
                packed_v = tl.load(
                    v_cache_ptr
                    + safe_gpage[:, None] * stride_v_block
                    + goffset[:, None] * stride_v_token
                    + gd[None, :]
                )
            else:
                packed_v = tl.load(
                    v_cache_ptr
                    + safe_gpage[:, None] * stride_v_block
                    + goffset[:, None] * stride_v_token
                    + gd[None, :],
                    mask=gvalid[:, None],
                    other=0.0,
                )
            values = tl.reshape(packed_v, (BLOCK_N, HEAD_DIM))
            if IS_FP8:
                # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype (fp8 QK
                # measured slower here and less accurate).
                keys = keys.to(query.dtype)
            # QK^T = (K Q^T)^T; transpose only the smaller Q and score tiles.
            scores = tl.trans(tl.dot(keys, query_t))
            # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
            # caches the K dequant scale is already folded into softmax_scale on the
            # host.
            scores *= score_scale
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(
                valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
            )
            if IS_FP8:
                # Dequant V to fp16 (not bf16) for the PV dot: P <= 1 (online
                # softmax) so fp16 has the range, its wider mantissa is more
                # accurate, and the fp8->fp16 upcast with an fp16 PV dot is faster.
                values = values.to(tl.float16)
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        if FUSE_OUTPUT_GATE:
            gate_value = tl.load(
                output_gate_ptr
                + row * stride_output_gate_row
                + (first_head + head_offsets[:, None]) * stride_output_gate_head
                + dim_offsets[None, :],
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            # Reproduce the BF16 attention store before the original FP32 gate kernel.
            attention_bf16 = normalized_output.to(tl.bfloat16).to(tl.float32)
            normalized_output = attention_bf16 * tl.sigmoid(gate_value)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    row_flags_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    CONTIGUOUS_K: tl.constexpr = False,
    FOLD_SCORE_SCALE: tl.constexpr = False,
    PREFETCH_PAGE_TABLE: tl.constexpr = False,
    NO_K_MASK: tl.constexpr = False,
    NO_V_MASK: tl.constexpr = False,
    FUSE_OUTPUT_GATE: tl.constexpr = False,
    RUN_FULL: tl.constexpr = True,
) -> None:
    row = tl.program_id(0)
    if tl.load(row_flags_ptr + row) != 0:
        _qsa_compute_single_branch(
            q_ptr=q_ptr,
            k_cache_ptr=k_cache_ptr,
            v_cache_ptr=v_cache_ptr,
            indices_ptr=indices_ptr,
            block_table_ptr=block_table_ptr,
            token_to_req_ptr=token_to_req_ptr,
            partial_output_ptr=partial_output_ptr,
            partial_lse_ptr=partial_lse_ptr,
            output_ptr=output_ptr,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            output_gate_ptr=output_gate_ptr,
            stride_q_row=stride_q_row,
            stride_q_head=stride_q_head,
            stride_k_block=stride_k_block,
            stride_k_token=stride_k_token,
            stride_k_head=stride_k_head,
            stride_v_block=stride_v_block,
            stride_v_token=stride_v_token,
            stride_v_head=stride_v_head,
            stride_indices_row=stride_indices_row,
            stride_table_req=stride_table_req,
            stride_output_row=stride_output_row,
            stride_output_head=stride_output_head,
            stride_output_gate_row=stride_output_gate_row,
            stride_output_gate_head=stride_output_gate_head,
            num_rows=num_rows,
            num_cache_blocks=num_cache_blocks,
            num_requests=num_requests,
            TOPK=TOPK,
            PAGE_SIZE=PAGE_SIZE,
            PAGE_TABLE_WIDTH=PAGE_TABLE_WIDTH,
            GROUP_SIZE=GROUP_SIZE,
            HEAD_DIM=HEAD_DIM,
            NUM_QUERY_HEADS=NUM_QUERY_HEADS,
            NUM_SPLITS=NUM_SPLITS,
            NUM_TILES=(TOPK + 255) // 256,
            BLOCK_M=BLOCK_M,
            BLOCK_N=256,
            IS_FP8=IS_FP8,
            CONTIGUOUS_K=CONTIGUOUS_K,
            FOLD_SCORE_SCALE=FOLD_SCORE_SCALE,
            PREFETCH_PAGE_TABLE=PREFETCH_PAGE_TABLE,
            NO_K_MASK=True,
            NO_V_MASK=True,
            FUSE_OUTPUT_GATE=FUSE_OUTPUT_GATE,
        )
    else:
        _qsa_compute_single_branch(
            q_ptr=q_ptr,
            k_cache_ptr=k_cache_ptr,
            v_cache_ptr=v_cache_ptr,
            indices_ptr=indices_ptr,
            block_table_ptr=block_table_ptr,
            token_to_req_ptr=token_to_req_ptr,
            partial_output_ptr=partial_output_ptr,
            partial_lse_ptr=partial_lse_ptr,
            output_ptr=output_ptr,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            output_gate_ptr=output_gate_ptr,
            stride_q_row=stride_q_row,
            stride_q_head=stride_q_head,
            stride_k_block=stride_k_block,
            stride_k_token=stride_k_token,
            stride_k_head=stride_k_head,
            stride_v_block=stride_v_block,
            stride_v_token=stride_v_token,
            stride_v_head=stride_v_head,
            stride_indices_row=stride_indices_row,
            stride_table_req=stride_table_req,
            stride_output_row=stride_output_row,
            stride_output_head=stride_output_head,
            stride_output_gate_row=stride_output_gate_row,
            stride_output_gate_head=stride_output_gate_head,
            num_rows=num_rows,
            num_cache_blocks=num_cache_blocks,
            num_requests=num_requests,
            TOPK=TOPK,
            PAGE_SIZE=PAGE_SIZE,
            PAGE_TABLE_WIDTH=PAGE_TABLE_WIDTH,
            GROUP_SIZE=GROUP_SIZE,
            HEAD_DIM=HEAD_DIM,
            NUM_QUERY_HEADS=NUM_QUERY_HEADS,
            NUM_SPLITS=NUM_SPLITS,
            NUM_TILES=(TOPK + 63) // 64,
            BLOCK_M=BLOCK_M,
            BLOCK_N=64,
            IS_FP8=IS_FP8,
            CONTIGUOUS_K=CONTIGUOUS_K,
            FOLD_SCORE_SCALE=FOLD_SCORE_SCALE,
            PREFETCH_PAGE_TABLE=PREFETCH_PAGE_TABLE,
            NO_K_MASK=False,
            NO_V_MASK=False,
            FUSE_OUTPUT_GATE=FUSE_OUTPUT_GATE,
        )
