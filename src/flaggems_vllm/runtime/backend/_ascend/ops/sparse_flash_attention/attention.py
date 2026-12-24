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

"""Unified general, tiled-gather, and split/tail reduction SFA kernels."""

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend.ops.sparse_flash_attention.common import (
    TL_FINITE_MASK_MAX_BLOCK,
    TL_KV_DIM,
    TL_ROPE_DIM,
    TL_SENTINEL,
    _sfa_load_cache,
    _sfa_query_meta,
    _sfa_sparse_cache_rows,
)


@triton.jit
def _sfa_empty_row_stats(
    kv_end, NUM_SPARSE_BLOCKS: tl.constexpr, SPARSE_BLOCK_SIZE: tl.constexpr
):
    if SPARSE_BLOCK_SIZE <= TL_FINITE_MASK_MAX_BLOCK:
        return (
            tl.where(kv_end > 0, TL_SENTINEL, 0.0),
            tl.minimum(NUM_SPARSE_BLOCKS * SPARSE_BLOCK_SIZE, kv_end).to(tl.float32),
        )
    else:
        return 0.0, 0.0


@triton.jit(
    do_not_specialize=[
        "num_query_tokens",
        "query_seq_capacity",
        "kv_seq_capacity",
        "num_physical_pages",
        "num_requests",
        "pages_per_request",
        "softmax_scale",
    ]
)
def _sfa_general(
    query_ptr,
    query_rope_ptr,
    kv_ptr,
    key_rope_ptr,
    sparse_indices_ptr,
    block_table_ptr,
    query_lengths_ptr,
    kv_lengths_ptr,
    out_ptr,
    softmax_max_ptr,
    softmax_sum_ptr,
    kv_end_ptr,
    num_query_tokens,
    query_seq_capacity,
    kv_seq_capacity,
    num_physical_pages,
    num_requests,
    pages_per_request,
    softmax_scale,
    REQ_LANES: tl.constexpr,
    PT_LANES: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPARSE_BLOCKS: tl.constexpr,
    SPARSE_BLOCK_SIZE: tl.constexpr,
    SPARSE_BLOCK_LOG2: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    QUERY_IS_TND: tl.constexpr,
    KV_IS_TND: tl.constexpr,
    PAGED: tl.constexpr,
    HAS_QUERY_LENGTHS: tl.constexpr,
    HAS_KV_LENGTHS: tl.constexpr,
    CAUSAL: tl.constexpr,
    RETURN_STATS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    KV_ROWS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    KV_SPEC: tl.constexpr = None,
    ROPE_SPEC: tl.constexpr = None,
    USE_I64_CACHE: tl.constexpr = False,
):
    HEAD_GROUPS: tl.constexpr = triton.cdiv(NUM_QUERY_HEADS, HEAD_BLOCK)
    KV_BLOCKS: tl.constexpr = triton.cdiv(
        NUM_SPARSE_BLOCKS * SPARSE_BLOCK_SIZE, KV_ROWS
    )
    num_cores = tl.num_programs(0)
    kv_cols = tl.arange(0, TL_KV_DIM)
    rope_cols = tl.arange(0, TL_ROPE_DIM)
    if PT_LANES > 0:
        page_table_idx = tl.arange(0, PT_LANES)
        page_table_buf = tl.full((PT_LANES,), -1, tl.int32).to(tl.float32, bitcast=True)
        cached_request_idx = tl.full((), -1, tl.int64)
    else:
        page_table_buf = None
        cached_request_idx = tl.full((), -1, tl.int64)
    for task_idx in range(
        tl.program_id(0),
        num_query_tokens * HEAD_GROUPS * NUM_SPLITS,
        num_cores,
    ):
        split_idx = task_idx % NUM_SPLITS
        head_token_idx = task_idx // NUM_SPLITS
        token_idx = (head_token_idx // HEAD_GROUPS).to(tl.int64)
        head_group_idx = head_token_idx % HEAD_GROUPS
        head_indices = head_group_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
        request_idx, kv_end, kv_start = _sfa_query_meta(
            token_idx,
            query_lengths_ptr,
            kv_lengths_ptr,
            num_requests,
            query_seq_capacity,
            kv_seq_capacity,
            REQ_LANES,
            QUERY_IS_TND,
            KV_IS_TND,
            HAS_QUERY_LENGTHS,
            HAS_KV_LENGTHS,
            CAUSAL,
        )
        if not KV_IS_TND and not PAGED:
            kv_start = request_idx * kv_seq_capacity
        if PT_LANES > 0:
            request_idx_i64 = request_idx.to(tl.int64)
            if request_idx_i64 != cached_request_idx:
                block_table_row_ptr = (
                    block_table_ptr + request_idx_i64 * pages_per_request
                )
                page_table_buf = tl.load(
                    block_table_row_ptr + page_table_idx,
                    page_table_idx < pages_per_request,
                    other=-1,
                ).to(tl.float32, bitcast=True)
                cached_request_idx = request_idx_i64
        query_tok_ptr = query_ptr + token_idx * NUM_QUERY_HEADS * TL_KV_DIM
        query_rope_tok_ptr = query_rope_ptr + token_idx * NUM_QUERY_HEADS * TL_ROPE_DIM
        query_vals = tl.load(
            query_tok_ptr + head_indices[:, None] * TL_KV_DIM + kv_cols[None, :],
            head_indices[:, None] < NUM_QUERY_HEADS,
            other=0,
        )
        query_rope_vals = tl.load(
            query_rope_tok_ptr
            + head_indices[:, None] * TL_ROPE_DIM
            + rope_cols[None, :],
            head_indices[:, None] < NUM_QUERY_HEADS,
            other=0,
        )
        softmax_max = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
        softmax_sum = tl.zeros((HEAD_BLOCK,), tl.float32)
        acc = tl.zeros((HEAD_BLOCK, TL_KV_DIM), tl.float32)
        for blk in range(
            split_idx * KV_BLOCKS // NUM_SPLITS,
            (split_idx + 1) * KV_BLOCKS // NUM_SPLITS,
        ):
            sparse_positions = blk * KV_ROWS + tl.arange(0, KV_ROWS)
            rows, valid = _sfa_sparse_cache_rows(
                sparse_indices_ptr,
                block_table_ptr,
                token_idx,
                request_idx,
                kv_end,
                kv_start,
                sparse_positions,
                pages_per_request,
                num_physical_pages,
                NUM_SPARSE_BLOCKS,
                SPARSE_BLOCK_SIZE,
                SPARSE_BLOCK_LOG2,
                PAGED,
                PAGE_SIZE,
                PAGE_LOG2,
                page_table_buf,
            )
            num_valid = tl.sum(valid.to(tl.int32), 0)
            if num_valid > 0:
                if KV_SPEC is None and ROPE_SPEC is None:
                    if num_valid < KV_ROWS:
                        fallback_row = tl.max(tl.where(valid, rows, -1), 0)
                        rows = tl.where(valid, rows, tl.maximum(fallback_row, 0))
                    key_vals = _sfa_load_cache(
                        kv_ptr, rows, kv_cols, TL_KV_DIM, None, None, USE_I64_CACHE
                    )
                    key_rope_vals = _sfa_load_cache(
                        key_rope_ptr,
                        rows,
                        rope_cols,
                        TL_ROPE_DIM,
                        None,
                        None,
                        USE_I64_CACHE,
                    )
                else:
                    key_vals = _sfa_load_cache(
                        kv_ptr, rows, kv_cols, TL_KV_DIM, KV_SPEC, valid, USE_I64_CACHE
                    )
                    key_rope_vals = _sfa_load_cache(
                        key_rope_ptr,
                        rows,
                        rope_cols,
                        TL_ROPE_DIM,
                        ROPE_SPEC,
                        valid,
                        USE_I64_CACHE,
                    )
                scores = (
                    tl.dot(
                        query_rope_vals,
                        tl.trans(key_rope_vals),
                        tl.dot(query_vals, tl.trans(key_vals)),
                    )
                    * softmax_scale
                )
                scores = tl.where(valid[None, :], scores, float("-inf"))
                next_softmax_max = tl.maximum(softmax_max, tl.max(scores, 1))
                safe_max = tl.where(
                    next_softmax_max == float("-inf"), 0.0, next_softmax_max
                )
                alpha = tl.where(softmax_sum > 0, tl.exp(softmax_max - safe_max), 0.0)
                probs = tl.exp(scores - safe_max[:, None])
                softmax_sum = softmax_sum * alpha + tl.sum(probs, 1)
                acc = acc * alpha[:, None] + tl.dot(
                    probs.to(kv_ptr.dtype.element_ty), key_vals
                )
                softmax_max = next_softmax_max
        stat_base = (token_idx * NUM_SPLITS + split_idx) * NUM_QUERY_HEADS
        out_base = out_ptr + stat_base * TL_KV_DIM
        if NUM_SPLITS > 1:
            tl.store(
                out_base + head_indices[:, None] * TL_KV_DIM + kv_cols[None, :],
                acc,
                head_indices[:, None] < NUM_QUERY_HEADS,
            )
            tl.store(
                (softmax_max_ptr + stat_base) + head_indices,
                softmax_max,
                head_indices < NUM_QUERY_HEADS,
            )
            tl.store(
                (softmax_sum_ptr + stat_base) + head_indices,
                softmax_sum,
                head_indices < NUM_QUERY_HEADS,
            )
            if RETURN_STATS and head_group_idx == 0 and split_idx == 0:
                tl.store(kv_end_ptr + token_idx, kv_end)
        else:
            tl.store(
                out_base + head_indices[:, None] * TL_KV_DIM + kv_cols[None, :],
                acc / tl.where(softmax_sum > 0, softmax_sum, 1.0)[:, None],
                head_indices[:, None] < NUM_QUERY_HEADS,
            )
            if RETURN_STATS:
                empty_max, empty_sum = _sfa_empty_row_stats(
                    kv_end, NUM_SPARSE_BLOCKS, SPARSE_BLOCK_SIZE
                )
                tl.store(
                    (softmax_max_ptr + stat_base) + head_indices,
                    tl.where(softmax_sum > 0, softmax_max, empty_max),
                    head_indices < NUM_QUERY_HEADS,
                )
                tl.store(
                    (softmax_sum_ptr + stat_base) + head_indices,
                    tl.where(softmax_sum > 0, softmax_sum, empty_sum),
                    head_indices < NUM_QUERY_HEADS,
                )


@triton.jit(do_not_specialize=["token_offset", "num_query_tokens", "softmax_scale"])
def _sfa_tiled_attention(
    query_ptr,
    query_rope_ptr,
    gathered_kv_ptr,
    gathered_key_rope_ptr,
    mask_ptr,
    partial_out_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    kv_end_ptr,
    token_offset,
    num_query_tokens,
    softmax_scale,
    NUM_QUERY_HEADS: tl.constexpr,
    PADDED_SPARSE: tl.constexpr,
    NUM_SPARSE_BLOCKS: tl.constexpr,
    SPARSE_BLOCK_SIZE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    RETURN_STATS: tl.constexpr,
):
    HEAD_GROUPS: tl.constexpr = triton.cdiv(NUM_QUERY_HEADS, HEAD_BLOCK)
    NUM_KV_BLOCKS: tl.constexpr = PADDED_SPARSE // KV_BLOCK
    num_cores = tl.num_programs(0)
    kv_cols = tl.arange(0, TL_KV_DIM)
    rope_cols = tl.arange(0, TL_ROPE_DIM)
    for task_idx in range(
        tl.program_id(0),
        num_query_tokens * HEAD_GROUPS * NUM_SPLITS,
        num_cores,
    ):
        split_idx = task_idx % NUM_SPLITS
        head_group_idx = (task_idx // NUM_SPLITS) % HEAD_GROUPS
        local_token_idx = (task_idx // (NUM_SPLITS * HEAD_GROUPS)).to(tl.int64)
        global_token_idx = local_token_idx + token_offset.to(tl.int64)
        head_indices = head_group_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
        query_tok_ptr = query_ptr + global_token_idx * NUM_QUERY_HEADS * TL_KV_DIM
        query_rope_tok_ptr = (
            query_rope_ptr + global_token_idx * NUM_QUERY_HEADS * TL_ROPE_DIM
        )
        if NUM_QUERY_HEADS % HEAD_BLOCK == 0:
            query_vals = tl.load(
                tl.make_block_ptr(
                    query_tok_ptr,
                    (NUM_QUERY_HEADS, TL_KV_DIM),
                    (TL_KV_DIM, 1),
                    (head_group_idx * HEAD_BLOCK, 0),
                    (HEAD_BLOCK, TL_KV_DIM),
                    (1, 0),
                )
            )
            query_rope_vals = tl.load(
                tl.make_block_ptr(
                    query_rope_tok_ptr,
                    (NUM_QUERY_HEADS, TL_ROPE_DIM),
                    (TL_ROPE_DIM, 1),
                    (head_group_idx * HEAD_BLOCK, 0),
                    (HEAD_BLOCK, TL_ROPE_DIM),
                    (1, 0),
                )
            )
        else:
            query_vals = tl.load(
                query_tok_ptr + head_indices[:, None] * TL_KV_DIM + kv_cols[None, :],
                head_indices[:, None] < NUM_QUERY_HEADS,
                other=0,
            )
            query_rope_vals = tl.load(
                query_rope_tok_ptr
                + head_indices[:, None] * TL_ROPE_DIM
                + rope_cols[None, :],
                head_indices[:, None] < NUM_QUERY_HEADS,
                other=0,
            )
        gathered_kv_tok_ptr = (
            gathered_kv_ptr + local_token_idx * PADDED_SPARSE * TL_KV_DIM
        )
        gathered_rope_tok_ptr = (
            gathered_key_rope_ptr + local_token_idx * PADDED_SPARSE * TL_ROPE_DIM
        )
        mask_tok_ptr = mask_ptr + local_token_idx * PADDED_SPARSE
        softmax_max = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
        softmax_sum = tl.zeros((HEAD_BLOCK,), tl.float32)
        acc = tl.zeros((HEAD_BLOCK, TL_KV_DIM), tl.float32)
        for blk in range(split_idx, NUM_KV_BLOCKS, NUM_SPLITS):
            key_vals = tl.load(
                tl.make_block_ptr(
                    gathered_kv_tok_ptr,
                    (PADDED_SPARSE, TL_KV_DIM),
                    (TL_KV_DIM, 1),
                    (blk * KV_BLOCK, 0),
                    (KV_BLOCK, TL_KV_DIM),
                    (1, 0),
                )
            )
            key_rope_vals = tl.load(
                tl.make_block_ptr(
                    gathered_rope_tok_ptr,
                    (PADDED_SPARSE, TL_ROPE_DIM),
                    (TL_ROPE_DIM, 1),
                    (blk * KV_BLOCK, 0),
                    (KV_BLOCK, TL_ROPE_DIM),
                    (1, 0),
                )
            )
            scores = (
                tl.dot(
                    query_rope_vals,
                    tl.trans(key_rope_vals),
                    tl.dot(query_vals, tl.trans(key_vals)),
                )
                * softmax_scale
            )
            mask_vals = tl.load(mask_tok_ptr + blk * KV_BLOCK + tl.arange(0, KV_BLOCK))
            scores = tl.where(mask_vals[None, :] == 0.0, scores, float("-inf"))
            next_softmax_max = tl.maximum(softmax_max, tl.max(scores, 1))
            safe_max = tl.where(
                next_softmax_max == float("-inf"), 0.0, next_softmax_max
            )
            alpha = tl.where(softmax_sum > 0, tl.exp(softmax_max - safe_max), 0.0)
            probs = tl.exp(scores - safe_max[:, None])
            softmax_sum = softmax_sum * alpha + tl.sum(probs, 1)
            acc = acc * alpha[:, None] + tl.dot(
                probs.to(gathered_kv_ptr.dtype.element_ty), key_vals
            )
            softmax_max = next_softmax_max
        out_token_idx = global_token_idx if NUM_SPLITS == 1 else local_token_idx
        partial_stat_base = (out_token_idx * NUM_SPLITS + split_idx) * NUM_QUERY_HEADS
        partial_out_base = partial_out_ptr + partial_stat_base * TL_KV_DIM
        FULL_HEADS: tl.constexpr = (NUM_QUERY_HEADS % HEAD_BLOCK) == 0
        if NUM_SPLITS == 1:
            out_val = acc / tl.where(softmax_sum > 0, softmax_sum, 1.0)[:, None]
            if FULL_HEADS:
                tl.store(
                    partial_out_base
                    + head_indices[:, None] * TL_KV_DIM
                    + kv_cols[None, :],
                    out_val,
                )
            else:
                tl.store(
                    partial_out_base
                    + head_indices[:, None] * TL_KV_DIM
                    + kv_cols[None, :],
                    out_val,
                    head_indices[:, None] < NUM_QUERY_HEADS,
                )
            if RETURN_STATS:
                kv_end = tl.load(kv_end_ptr + local_token_idx)
                empty_max, empty_sum = _sfa_empty_row_stats(
                    kv_end, NUM_SPARSE_BLOCKS, SPARSE_BLOCK_SIZE
                )
                tl.store(
                    (partial_max_ptr + partial_stat_base) + head_indices,
                    tl.where(softmax_sum > 0, softmax_max, empty_max),
                    head_indices < NUM_QUERY_HEADS,
                )
                tl.store(
                    (partial_sum_ptr + partial_stat_base) + head_indices,
                    tl.where(softmax_sum > 0, softmax_sum, empty_sum),
                    head_indices < NUM_QUERY_HEADS,
                )
        else:
            if FULL_HEADS:
                tl.store(
                    partial_out_base
                    + head_indices[:, None] * TL_KV_DIM
                    + kv_cols[None, :],
                    acc,
                )
                tl.store(
                    (partial_max_ptr + partial_stat_base) + head_indices, softmax_max
                )
                tl.store(
                    (partial_sum_ptr + partial_stat_base) + head_indices, softmax_sum
                )
            else:
                tl.store(
                    partial_out_base
                    + head_indices[:, None] * TL_KV_DIM
                    + kv_cols[None, :],
                    acc,
                    head_indices[:, None] < NUM_QUERY_HEADS,
                )
                tl.store(
                    (partial_max_ptr + partial_stat_base) + head_indices,
                    softmax_max,
                    head_indices < NUM_QUERY_HEADS,
                )
                tl.store(
                    (partial_sum_ptr + partial_stat_base) + head_indices,
                    softmax_sum,
                    head_indices < NUM_QUERY_HEADS,
                )


@triton.jit(
    do_not_specialize=[
        "num_query_tokens",
        "query_seq_capacity",
        "kv_seq_capacity",
        "num_physical_pages",
        "num_requests",
        "pages_per_request",
        "softmax_scale",
    ]
)
def _sfa_split_combine(
    partial_out_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    out_ptr,
    max_out_ptr,
    sum_out_ptr,
    kv_end_ptr,
    query_ptr,
    query_rope_ptr,
    kv_ptr,
    key_rope_ptr,
    sparse_indices_ptr,
    block_table_ptr,
    query_lengths_ptr,
    kv_lengths_ptr,
    num_query_tokens,
    query_seq_capacity,
    kv_seq_capacity,
    num_physical_pages,
    num_requests,
    pages_per_request,
    softmax_scale,
    REQ_LANES: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    PARTIAL_HEADS: tl.constexpr,
    NUM_SPARSE_BLOCKS: tl.constexpr,
    MAIN_SPARSE_ENTRIES: tl.constexpr,
    SPARSE_BLOCK_SIZE: tl.constexpr,
    SPARSE_BLOCK_LOG2: tl.constexpr,
    TAIL_BLOCK_ROWS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    QUERY_IS_TND: tl.constexpr,
    KV_IS_TND: tl.constexpr,
    PAGED: tl.constexpr,
    HAS_QUERY_LENGTHS: tl.constexpr,
    HAS_KV_LENGTHS: tl.constexpr,
    CAUSAL: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    RETURN_STATS: tl.constexpr,
    HAS_PACKED_META: tl.constexpr = False,
    USE_I64_CACHE: tl.constexpr = False,
):
    """Merge FP32 split accumulators (and optional short sparse tail for any H/layout)."""
    num_cores = tl.num_programs(0)
    kv_cols = tl.arange(0, TL_KV_DIM)
    if TAIL_BLOCK_ROWS > 0:
        rope_cols = tl.arange(0, TL_ROPE_DIM)
        tail_offsets = tl.arange(0, TAIL_BLOCK_ROWS)
        for task_idx in range(
            tl.program_id(0), num_query_tokens * NUM_QUERY_HEADS, num_cores
        ):
            token_idx = (task_idx // NUM_QUERY_HEADS).to(tl.int64)
            head_idx = task_idx % NUM_QUERY_HEADS
            request_idx, kv_end, kv_start = _sfa_query_meta(
                token_idx,
                query_lengths_ptr,
                kv_lengths_ptr,
                num_requests,
                query_seq_capacity,
                kv_seq_capacity,
                REQ_LANES,
                QUERY_IS_TND,
                KV_IS_TND,
                HAS_QUERY_LENGTHS,
                HAS_KV_LENGTHS,
                CAUSAL,
            )
            if not PAGED and not KV_IS_TND:
                kv_start = request_idx * kv_seq_capacity
            rows, valid = _sfa_sparse_cache_rows(
                sparse_indices_ptr,
                block_table_ptr,
                token_idx,
                request_idx,
                kv_end,
                kv_start,
                MAIN_SPARSE_ENTRIES + tail_offsets,
                pages_per_request,
                num_physical_pages,
                NUM_SPARSE_BLOCKS,
                SPARSE_BLOCK_SIZE,
                SPARSE_BLOCK_LOG2,
                PAGED,
                PAGE_SIZE,
                PAGE_LOG2,
            )
            row_addr = rows.to(tl.int64) if USE_I64_CACHE else rows
            kv_vals = tl.load(
                kv_ptr + row_addr[:, None] * TL_KV_DIM + kv_cols[None, :],
                tl.broadcast_to(valid[:, None], (TAIL_BLOCK_ROWS, TL_KV_DIM)),
                other=0,
            ).to(tl.float32)
            query_vals = tl.load(
                (query_ptr + (token_idx * NUM_QUERY_HEADS + head_idx) * TL_KV_DIM)
                + kv_cols
            ).to(tl.float32)
            rope_vals = tl.load(
                key_rope_ptr + row_addr[:, None] * TL_ROPE_DIM + rope_cols[None, :],
                tl.broadcast_to(valid[:, None], (TAIL_BLOCK_ROWS, TL_ROPE_DIM)),
                other=0,
            ).to(tl.float32)
            query_rope_vals = tl.load(
                (
                    query_rope_ptr
                    + (token_idx * NUM_QUERY_HEADS + head_idx) * TL_ROPE_DIM
                )
                + rope_cols
            ).to(tl.float32)
            tail_scores = tl.where(
                valid,
                (
                    tl.sum(kv_vals * query_vals[None, :], 1)
                    + tl.sum(rope_vals * query_rope_vals[None, :], 1)
                )
                * softmax_scale,
                float("-inf"),
            )
            combined_max = tl.max(tail_scores, 0)
            for split_idx in range(NUM_SPLITS):
                split_offset = (
                    token_idx * NUM_SPLITS + split_idx
                ) * PARTIAL_HEADS + head_idx
                partial_max = tl.load(partial_max_ptr + split_offset)
                partial_sum = tl.load(partial_sum_ptr + split_offset)
                combined_max = tl.maximum(
                    combined_max,
                    tl.where(partial_sum > 0, partial_max, float("-inf")),
                )
            safe_max = tl.where(combined_max == float("-inf"), 0.0, combined_max)
            tail_weights = tl.exp(tail_scores - safe_max)
            denom = tl.sum(tail_weights, 0)
            acc = tl.sum(kv_vals * tail_weights[:, None], 0)
            for split_idx in range(NUM_SPLITS):
                split_offset = (
                    token_idx * NUM_SPLITS + split_idx
                ) * PARTIAL_HEADS + head_idx
                partial_max = tl.load(partial_max_ptr + split_offset)
                partial_sum = tl.load(partial_sum_ptr + split_offset)
                split_scale = tl.where(
                    partial_sum > 0, tl.exp(partial_max - safe_max), 0.0
                )
                denom += partial_sum * split_scale
                acc += (
                    tl.load((partial_out_ptr + split_offset * TL_KV_DIM) + kv_cols)
                    * split_scale
                )
            out_row = token_idx * NUM_QUERY_HEADS + head_idx
            tl.store(
                (out_ptr + out_row * TL_KV_DIM) + kv_cols,
                acc / tl.where(denom > 0, denom, 1.0),
            )
            if RETURN_STATS:
                empty_max, empty_sum = _sfa_empty_row_stats(
                    kv_end, NUM_SPARSE_BLOCKS, SPARSE_BLOCK_SIZE
                )
                tl.store(
                    max_out_ptr + out_row,
                    tl.where(denom > 0, combined_max, empty_max),
                )
                tl.store(
                    sum_out_ptr + out_row,
                    tl.where(denom > 0, denom, empty_sum),
                )
    else:
        HEAD_GROUPS: tl.constexpr = triton.cdiv(NUM_QUERY_HEADS, HEAD_BLOCK)
        FULL_HEADS: tl.constexpr = (NUM_QUERY_HEADS % HEAD_BLOCK) == 0
        for task_idx in range(
            tl.program_id(0), num_query_tokens * HEAD_GROUPS, num_cores
        ):
            token_idx = (task_idx // HEAD_GROUPS).to(tl.int64)
            head_group_idx = task_idx % HEAD_GROUPS
            head_indices = head_group_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
            head_valid = head_indices < NUM_QUERY_HEADS
            out_tok_ptr = out_ptr + token_idx * NUM_QUERY_HEADS * TL_KV_DIM
            if NUM_SPLITS == 2:
                split0_base = (token_idx * 2) * PARTIAL_HEADS
                split1_base = (token_idx * 2 + 1) * PARTIAL_HEADS
                max0 = (
                    tl.load((partial_max_ptr + split0_base) + head_indices)
                    if FULL_HEADS
                    else tl.load(
                        (partial_max_ptr + split0_base) + head_indices,
                        head_valid,
                        other=float("-inf"),
                    )
                )
                max1 = (
                    tl.load((partial_max_ptr + split1_base) + head_indices)
                    if FULL_HEADS
                    else tl.load(
                        (partial_max_ptr + split1_base) + head_indices,
                        head_valid,
                        other=float("-inf"),
                    )
                )
                sum0 = (
                    tl.load((partial_sum_ptr + split0_base) + head_indices)
                    if FULL_HEADS
                    else tl.load(
                        (partial_sum_ptr + split0_base) + head_indices,
                        head_valid,
                        other=0.0,
                    )
                )
                sum1 = (
                    tl.load((partial_sum_ptr + split1_base) + head_indices)
                    if FULL_HEADS
                    else tl.load(
                        (partial_sum_ptr + split1_base) + head_indices,
                        head_valid,
                        other=0.0,
                    )
                )
                softmax_max = tl.maximum(
                    tl.where(sum0 > 0, max0, float("-inf")),
                    tl.where(sum1 > 0, max1, float("-inf")),
                )
                safe_max = tl.where(softmax_max == float("-inf"), 0.0, softmax_max)
                weight0 = tl.where(sum0 > 0, tl.exp(max0 - safe_max), 0.0)
                weight1 = tl.where(sum1 > 0, tl.exp(max1 - safe_max), 0.0)
                softmax_sum = sum0 * weight0 + sum1 * weight1
                inv_softmax_sum = 1.0 / tl.where(softmax_sum > 0, softmax_sum, 1.0)
                weight0 = weight0 * inv_softmax_sum
                weight1 = weight1 * inv_softmax_sum
                partial_out_0 = partial_out_ptr + split0_base * TL_KV_DIM
                partial_out_1 = partial_out_ptr + split1_base * TL_KV_DIM
                for value_col_chunk in tl.static_range(2):
                    value_cols = value_col_chunk * 256 + tl.arange(0, 256)
                    if FULL_HEADS:
                        part0_vals = tl.load(
                            partial_out_0
                            + head_indices[:, None] * TL_KV_DIM
                            + value_cols[None, :]
                        )
                        part1_vals = tl.load(
                            partial_out_1
                            + head_indices[:, None] * TL_KV_DIM
                            + value_cols[None, :]
                        )
                        tl.store(
                            out_tok_ptr
                            + head_indices[:, None] * TL_KV_DIM
                            + value_cols[None, :],
                            part0_vals * weight0[:, None]
                            + part1_vals * weight1[:, None],
                        )
                    else:
                        part0_vals = tl.load(
                            partial_out_0
                            + head_indices[:, None] * TL_KV_DIM
                            + value_cols[None, :],
                            head_valid[:, None],
                            other=0,
                        )
                        part1_vals = tl.load(
                            partial_out_1
                            + head_indices[:, None] * TL_KV_DIM
                            + value_cols[None, :],
                            head_valid[:, None],
                            other=0,
                        )
                        tl.store(
                            out_tok_ptr
                            + head_indices[:, None] * TL_KV_DIM
                            + value_cols[None, :],
                            part0_vals * weight0[:, None]
                            + part1_vals * weight1[:, None],
                            head_valid[:, None],
                        )
            else:
                softmax_max = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
                for split_idx in range(NUM_SPLITS):
                    split_base = (token_idx * NUM_SPLITS + split_idx) * PARTIAL_HEADS
                    partial_sum = (
                        tl.load((partial_sum_ptr + split_base) + head_indices)
                        if FULL_HEADS
                        else tl.load(
                            (partial_sum_ptr + split_base) + head_indices,
                            head_valid,
                            other=0.0,
                        )
                    )
                    partial_max = (
                        tl.load((partial_max_ptr + split_base) + head_indices)
                        if FULL_HEADS
                        else tl.load(
                            (partial_max_ptr + split_base) + head_indices,
                            head_valid,
                            other=float("-inf"),
                        )
                    )
                    softmax_max = tl.maximum(
                        softmax_max,
                        tl.where(partial_sum > 0, partial_max, float("-inf")),
                    )
                safe_max = tl.where(softmax_max == float("-inf"), 0.0, softmax_max)
                acc = tl.zeros((HEAD_BLOCK, TL_KV_DIM), tl.float32)
                softmax_sum = tl.zeros((HEAD_BLOCK,), tl.float32)
                for split_idx in range(NUM_SPLITS):
                    split_base = (token_idx * NUM_SPLITS + split_idx) * PARTIAL_HEADS
                    partial_max = (
                        tl.load((partial_max_ptr + split_base) + head_indices)
                        if FULL_HEADS
                        else tl.load(
                            (partial_max_ptr + split_base) + head_indices,
                            head_valid,
                            other=float("-inf"),
                        )
                    )
                    partial_sum = (
                        tl.load((partial_sum_ptr + split_base) + head_indices)
                        if FULL_HEADS
                        else tl.load(
                            (partial_sum_ptr + split_base) + head_indices,
                            head_valid,
                            other=0.0,
                        )
                    )
                    partial_out_vals = (
                        tl.load(
                            (partial_out_ptr + split_base * TL_KV_DIM)
                            + head_indices[:, None] * TL_KV_DIM
                            + kv_cols[None, :]
                        )
                        if FULL_HEADS
                        else tl.load(
                            (partial_out_ptr + split_base * TL_KV_DIM)
                            + head_indices[:, None] * TL_KV_DIM
                            + kv_cols[None, :],
                            head_valid[:, None],
                            other=0,
                        )
                    )
                    split_scale = tl.where(
                        partial_sum > 0, tl.exp(partial_max - safe_max), 0.0
                    )
                    softmax_sum += partial_sum * split_scale
                    acc += partial_out_vals * split_scale[:, None]
                result = acc / tl.where(softmax_sum > 0, softmax_sum, 1.0)[:, None]
                if FULL_HEADS:
                    tl.store(
                        out_tok_ptr
                        + head_indices[:, None] * TL_KV_DIM
                        + kv_cols[None, :],
                        result,
                    )
                else:
                    tl.store(
                        out_tok_ptr
                        + head_indices[:, None] * TL_KV_DIM
                        + kv_cols[None, :],
                        result,
                        head_valid[:, None],
                    )
            if RETURN_STATS:
                kv_end = (
                    (tl.load(kv_end_ptr + token_idx).to(tl.uint32) >> 1).to(tl.int64)
                    if HAS_PACKED_META
                    else tl.load(kv_end_ptr + token_idx).to(tl.int64)
                )
                empty_max, empty_sum = _sfa_empty_row_stats(
                    kv_end, NUM_SPARSE_BLOCKS, SPARSE_BLOCK_SIZE
                )
                stat_token_base = token_idx * NUM_QUERY_HEADS
                tl.store(
                    (max_out_ptr + stat_token_base) + head_indices,
                    tl.where(softmax_sum > 0, softmax_max, empty_max),
                    head_valid,
                )
                tl.store(
                    (sum_out_ptr + stat_token_base) + head_indices,
                    tl.where(softmax_sum > 0, softmax_sum, empty_sum),
                    head_valid,
                )
