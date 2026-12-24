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

"""Unified Ascend TLE Cube/Vector 3-stage pipeline and physical-row preparer."""

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend.ops.sparse_flash_attention.common import (
    TL_FINITE_MASK_MAX_BLOCK,
    TL_INT32_MAX,
    TL_KV_DIM,
    TL_PIPE_SLOTS,
    TL_ROPE_DIM,
    TL_SENTINEL,
    TL_SORT_MIN_SPAN,
    _sfa_query_meta,
    _TLEUnavailable,
)

# Keep the optional-dependency boundary narrow. Errors in kernel definitions
# below must propagate even when no implementation was explicitly requested.
try:
    import triton.experimental.tle as tle
    from triton.language.extra.cann.extension import sort as ascend_sort

    ASCEND_PIPE = tle.dsa.ascend.PIPE
except (ImportError, AttributeError, OSError) as exc:
    raise _TLEUnavailable(
        "Sparse flash attention v1 requires FlagTree Ascend TLE PIPE and CANN sort"
    ) from exc

TL_NUM_SUBCORES = tl.constexpr(2)
TL_OUTPUT_LAG = tl.constexpr(2)
TL_STATE_ROWS = tl.constexpr(5)  # row 0: max, row 1: sum, rows 2..4: alpha per slot
TL_ALPHA_BASE = tl.constexpr(2)
TL_PV_EVENT_BASE = tl.constexpr(3)


@triton.jit
def _sfa_prepare_token_indices(
    token_idx_i64,
    sparse_indices_ptr,
    block_table_ptr,
    query_lengths_ptr,
    kv_lengths_ptr,
    physical_row_indices_ptr,
    valid_mask_ptr,
    packed_query_meta_ptr,
    query_seq_capacity,
    kv_seq_capacity,
    num_physical_pages_i32,
    num_requests,
    pages_per_request,
    page_table_idx,
    page_table_buf,
    cached_request_idx,
    REQ_LANES: tl.constexpr,
    PT_LANES: tl.constexpr,
    QUERY_IS_TND: tl.constexpr,
    KV_IS_TND: tl.constexpr,
    PAGED: tl.constexpr,
    HAS_QUERY_LENGTHS: tl.constexpr,
    HAS_KV_LENGTHS: tl.constexpr,
    CAUSAL: tl.constexpr,
    INPUT_SPARSE_BLOCKS: tl.constexpr,
    MAIN_SPARSE_ROWS: tl.constexpr,
    CHUNK: tl.constexpr,
    SPARSE_BLOCK_SIZE: tl.constexpr,
    SPARSE_BLOCK_LOG2: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    SHARED_KV_ROW_LAYOUT: tl.constexpr,
):
    """Expand one token's sparse entries into physical KV row IDs and validity."""
    BLOCK_ENTRIES: tl.constexpr = CHUNK // SPARSE_BLOCK_SIZE
    SINGLE_CHUNK: tl.constexpr = MAIN_SPARSE_ROWS == CHUNK
    NEED_BOUNDS: tl.constexpr = (
        MAIN_SPARSE_ROWS > INPUT_SPARSE_BLOCKS * SPARSE_BLOCK_SIZE
    )
    request_idx, kv_end, kv_start = _sfa_query_meta(
        token_idx_i64,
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
    kv_end_i32 = tl.minimum(kv_end, TL_INT32_MAX).to(tl.int32)
    kv_start_i32 = kv_start.to(tl.int32)
    sparse_indices_tok_ptr = sparse_indices_ptr + token_idx_i64 * INPUT_SPARSE_BLOCKS
    physical_row_tok_ptr = physical_row_indices_ptr + token_idx_i64 * MAIN_SPARSE_ROWS
    valid_mask_tok_ptr = valid_mask_ptr + token_idx_i64 * MAIN_SPARSE_ROWS
    block_table_row_ptr = block_table_ptr + request_idx * pages_per_request
    if PT_LANES > 0:
        request_idx_i64 = request_idx.to(tl.int64)
        if request_idx_i64 != cached_request_idx:
            page_table_buf = tl.load(
                block_table_row_ptr + page_table_idx,
                page_table_idx < pages_per_request,
                other=-1,
            ).to(tl.float32, bitcast=True)
            cached_request_idx = request_idx_i64
    all_valid = tl.full((), 1, tl.int32)
    for chunk_idx in range(MAIN_SPARSE_ROWS // CHUNK):
        sparse_positions = chunk_idx * CHUNK + tl.arange(0, CHUNK)
        if SPARSE_BLOCK_SIZE == 1:
            if NEED_BOUNDS:
                entry_in_bounds = sparse_positions < INPUT_SPARSE_BLOCKS
                block_indices = tl.load(
                    sparse_indices_tok_ptr
                    + tl.where(entry_in_bounds, sparse_positions, 0),
                    entry_in_bounds,
                    other=-1,
                )
            else:
                block_indices = tl.load(sparse_indices_tok_ptr + sparse_positions)
            logical_row = block_indices
            valid = (
                (block_indices >= 0)
                & (sparse_positions < kv_end_i32)
                & (block_indices < kv_end_i32)
            )
        else:
            if BLOCK_ENTRIES == 1:
                # Avoid single-element tl.gather on Ascend Triton when
                # CHUNK == SPARSE_BLOCK_SIZE.
                if NEED_BOUNDS:
                    entry_in_bounds = chunk_idx < INPUT_SPARSE_BLOCKS
                    scalar_block = tl.load(
                        sparse_indices_tok_ptr
                        + tl.where(entry_in_bounds, chunk_idx, 0),
                        entry_in_bounds,
                        other=-1,
                    )
                else:
                    scalar_block = tl.load(sparse_indices_tok_ptr + chunk_idx)
                block_indices = tl.full((CHUNK,), scalar_block, tl.int32)
            else:
                block_entry_idx = chunk_idx * BLOCK_ENTRIES + tl.arange(
                    0, BLOCK_ENTRIES
                )
                if NEED_BOUNDS:
                    entry_in_bounds = block_entry_idx < INPUT_SPARSE_BLOCKS
                    raw_block_indices = tl.load(
                        sparse_indices_tok_ptr
                        + tl.where(entry_in_bounds, block_entry_idx, 0),
                        entry_in_bounds,
                        other=-1,
                    ).to(tl.float32, bitcast=True)
                else:
                    raw_block_indices = tl.load(
                        sparse_indices_tok_ptr + block_entry_idx
                    ).to(tl.float32, bitcast=True)
                block_indices = tl.gather(
                    raw_block_indices, tl.arange(0, CHUNK) >> SPARSE_BLOCK_LOG2, 0
                ).to(tl.int32, bitcast=True)
            entry_pos = sparse_positions >> SPARSE_BLOCK_LOG2
            max_valid_blocks = tl.cdiv(kv_end_i32, SPARSE_BLOCK_SIZE)
            block_valid = (
                (block_indices >= 0)
                & (entry_pos < INPUT_SPARSE_BLOCKS)
                & (entry_pos < max_valid_blocks)
                & (block_indices < max_valid_blocks)
                & (block_indices <= (TL_INT32_MAX >> SPARSE_BLOCK_LOG2))
            )
            safe_block_idx = tl.where(block_valid, block_indices, 0)
            logical_row = (safe_block_idx << SPARSE_BLOCK_LOG2) | (
                sparse_positions & (SPARSE_BLOCK_SIZE - 1)
            )
            valid = block_valid & (logical_row < kv_end_i32)
        if PAGED:
            logical_page = (
                (logical_row >> PAGE_LOG2)
                if PAGE_LOG2 >= 0
                else (logical_row // PAGE_SIZE)
            )
            page_offset = (
                (logical_row & (PAGE_SIZE - 1))
                if PAGE_LOG2 >= 0
                else (logical_row % PAGE_SIZE)
            )
            valid &= logical_page < pages_per_request
            safe_logical_page = tl.where(valid, logical_page, 0)
            if PT_LANES > 0:
                physical_page = tl.gather(page_table_buf, safe_logical_page, 0).to(
                    tl.int32, bitcast=True
                )
            else:
                physical_page = tl.load(
                    block_table_row_ptr + safe_logical_page, valid, other=-1
                )
            valid &= (physical_page >= 0) & (physical_page < num_physical_pages_i32)
            safe_physical_page = tl.where(valid, physical_page, 0)
            safe_page_offset = tl.where(valid, page_offset, 0)
            if SHARED_KV_ROW_LAYOUT is not None:
                physical_row = (
                    safe_physical_page * SHARED_KV_ROW_LAYOUT[1]
                    + safe_page_offset * SHARED_KV_ROW_LAYOUT[2]
                )
            else:
                physical_row = safe_physical_page * PAGE_SIZE + safe_page_offset
        else:
            physical_row = kv_start_i32 + logical_row
        chunk_all_valid = tl.sum(valid.to(tl.int32), 0) == CHUNK
        all_valid = tl.where(chunk_all_valid, all_valid, 0)
        if chunk_all_valid:
            out_rows = physical_row
        else:
            fallback_row = tl.max(tl.where(valid, physical_row, -1), 0)
            out_rows = tl.where(valid, physical_row, tl.maximum(fallback_row, 0))
        tl.store(physical_row_tok_ptr + sparse_positions, out_rows)
        if (not SINGLE_CHUNK) or (not chunk_all_valid):
            tl.store(valid_mask_tok_ptr + sparse_positions, valid.to(tl.int8))
    kv_end_packed = tl.minimum(kv_end_i32, 0x3FFFFFFF).to(tl.uint32)
    tl.store(
        packed_query_meta_ptr + token_idx_i64,
        (kv_end_packed << 1) | all_valid.to(tl.uint32),
    )
    return page_table_buf, cached_request_idx


@triton.jit(
    do_not_specialize=[
        "num_query_tokens",
        "query_seq_capacity",
        "kv_seq_capacity",
        "num_physical_pages",
        "num_requests",
        "pages_per_request",
    ]
)
def _sfa_prepare_indices(
    sparse_indices_ptr,
    block_table_ptr,
    query_lengths_ptr,
    kv_lengths_ptr,
    physical_row_indices_ptr,
    valid_mask_ptr,
    packed_query_meta_ptr,
    num_query_tokens,
    query_seq_capacity,
    kv_seq_capacity,
    num_physical_pages,
    num_requests,
    pages_per_request,
    REQ_LANES: tl.constexpr,
    PT_LANES: tl.constexpr,
    QUERY_IS_TND: tl.constexpr,
    KV_IS_TND: tl.constexpr,
    PAGED: tl.constexpr,
    HAS_QUERY_LENGTHS: tl.constexpr,
    HAS_KV_LENGTHS: tl.constexpr,
    CAUSAL: tl.constexpr,
    INPUT_SPARSE_BLOCKS: tl.constexpr,
    MAIN_SPARSE_ROWS: tl.constexpr,
    SPARSE_BLOCK_SIZE: tl.constexpr,
    SPARSE_BLOCK_LOG2: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    ALLOW_EXACT_SORT: tl.constexpr = False,
    SHARED_KV_ROW_LAYOUT: tl.constexpr = None,
):
    """Expand sparse entries into physical KV row IDs (all layouts & block sizes)."""
    IS_POW2: tl.constexpr = (MAIN_SPARSE_ROWS & (MAIN_SPARSE_ROWS - 1)) == 0
    CHUNK: tl.constexpr = (
        2048
        if (MAIN_SPARSE_ROWS % 2048 == 0)
        else (
            MAIN_SPARSE_ROWS
            if (IS_POW2 and MAIN_SPARSE_ROWS <= 2048)
            else (
                512
                if (MAIN_SPARSE_ROWS % 512 == 0)
                else (
                    256
                    if (MAIN_SPARSE_ROWS % 256 == 0)
                    else (128 if (MAIN_SPARSE_ROWS % 128 == 0) else 64)
                )
            )
        )
    )
    tl.static_assert(MAIN_SPARSE_ROWS % CHUNK == 0)
    pid = tl.program_id(0)
    num_cores = tl.num_programs(0)
    num_physical_pages_i32 = num_physical_pages.to(tl.int32)
    tokens_per_core = tl.cdiv(num_query_tokens, num_cores)
    token_start = pid * tokens_per_core
    token_end = tl.minimum(token_start + tokens_per_core, num_query_tokens)
    if PT_LANES > 0:
        page_table_idx = tl.arange(0, PT_LANES)
        page_table_buf = tl.full((PT_LANES,), -1, tl.int32).to(tl.float32, bitcast=True)
    else:
        page_table_idx = tl.arange(0, 1)
        page_table_buf = tl.zeros((1,), tl.float32)
    cached_request_idx = tl.full((), -1, tl.int64)
    for token_idx in range(token_start, token_end):
        token_idx_i64 = token_idx.to(tl.int64)
        page_table_buf, cached_request_idx = _sfa_prepare_token_indices(
            token_idx_i64,
            sparse_indices_ptr,
            block_table_ptr,
            query_lengths_ptr,
            kv_lengths_ptr,
            physical_row_indices_ptr,
            valid_mask_ptr,
            packed_query_meta_ptr,
            query_seq_capacity,
            kv_seq_capacity,
            num_physical_pages_i32,
            num_requests,
            pages_per_request,
            page_table_idx,
            page_table_buf,
            cached_request_idx,
            REQ_LANES,
            PT_LANES,
            QUERY_IS_TND,
            KV_IS_TND,
            PAGED,
            HAS_QUERY_LENGTHS,
            HAS_KV_LENGTHS,
            CAUSAL,
            INPUT_SPARSE_BLOCKS,
            MAIN_SPARSE_ROWS,
            CHUNK,
            SPARSE_BLOCK_SIZE,
            SPARSE_BLOCK_LOG2,
            PAGE_SIZE,
            PAGE_LOG2,
            SHARED_KV_ROW_LAYOUT,
        )
        if (
            ALLOW_EXACT_SORT
            and IS_POW2
            and MAIN_SPARSE_ROWS <= 2048
            and SPARSE_BLOCK_SIZE == 1
        ):
            packed_meta = tl.load(packed_query_meta_ptr + token_idx_i64).to(tl.uint32)
            kv_end_val = (packed_meta >> 1).to(tl.int32)
            if (kv_end_val > TL_SORT_MIN_SPAN) & ((packed_meta & 1) != 0):
                sparse_positions = tl.arange(0, MAIN_SPARSE_ROWS)
                sparse_indices_tok_ptr = (
                    sparse_indices_ptr + token_idx_i64 * INPUT_SPARSE_BLOCKS
                )
                block_indices = tl.load(sparse_indices_tok_ptr + sparse_positions)
                if (
                    tl.max(block_indices, 0) - tl.min(block_indices, 0)
                    > TL_SORT_MIN_SPAN
                ):
                    prev_block_idx = tl.gather(
                        block_indices.to(tl.float32, bitcast=True),
                        tl.maximum(sparse_positions - 1, 0),
                        0,
                    ).to(tl.int32, bitcast=True)
                    is_unsorted = (
                        tl.sum(
                            (
                                (sparse_positions > 0)
                                & (block_indices < prev_block_idx)
                            ).to(tl.int32),
                            0,
                        )
                        != 0
                    )
                    if is_unsorted:
                        physical_row_tok_ptr = (
                            physical_row_indices_ptr + token_idx_i64 * MAIN_SPARSE_ROWS
                        )
                        physical_rows = tl.load(physical_row_tok_ptr + sparse_positions)
                        tl.store(
                            physical_row_tok_ptr + sparse_positions,
                            ascend_sort(
                                physical_rows.to(tl.float32), descending=False
                            ).to(tl.int32),
                        )


@triton.jit(
    do_not_specialize=[
        "num_query_tokens",
        "cache_row_span",
        "softmax_scale",
        "query_seq_capacity",
        "kv_seq_capacity",
        "num_physical_pages",
        "num_requests",
        "pages_per_request",
    ]
)
def _sfa_pipeline(
    query_ptr,
    query_rope_ptr,
    kv_ptr,
    key_rope_ptr,
    sparse_indices_ptr,
    block_table_ptr,
    query_lengths_ptr,
    kv_lengths_ptr,
    physical_row_indices_ptr,
    valid_mask_ptr,
    packed_query_meta_ptr,
    kv_ws_ptr,
    rope_ws_ptr,
    score_ws_ptr,
    weights_ws_ptr,
    pv_ws_ptr,
    state_ws_ptr,
    acc_ws_ptr,
    out_ptr,
    split_out_ptr,
    split_max_ptr,
    split_sum_ptr,
    softmax_max_ptr,
    softmax_sum_ptr,
    num_query_tokens,
    cache_row_span,
    softmax_scale,
    query_seq_capacity,
    kv_seq_capacity,
    num_physical_pages,
    num_requests,
    pages_per_request,
    ACTUAL_HEADS: tl.constexpr,
    PIPE_HEADS: tl.constexpr,
    CROSS_QUERY: tl.constexpr,
    NUM_SPARSE_ROWS: tl.constexpr,
    ORIG_SPARSE_ROWS: tl.constexpr,
    INPUT_SPARSE_BLOCKS: tl.constexpr,
    SPARSE_BLOCK_SIZE: tl.constexpr,
    SPARSE_BLOCK_LOG2: tl.constexpr,
    KV_BLOCK_ROWS: tl.constexpr,
    QK_BLOCK_COLS: tl.constexpr,
    GATHER_ROWS: tl.constexpr,
    USE_GATHER_RAW: tl.constexpr,
    SOFTMAX_HEADS: tl.constexpr,
    VALUE_COLS: tl.constexpr,
    OUT_COLS: tl.constexpr,
    OUT_HEADS: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    WS_PAD: tl.constexpr,
    RETURN_STATS: tl.constexpr,
    WRITE_PARTIALS: tl.constexpr = False,
    INLINE_PREP: tl.constexpr = False,
    REQ_LANES: tl.constexpr = 1,
    PT_LANES: tl.constexpr = 0,
    QUERY_IS_TND: tl.constexpr = False,
    KV_IS_TND: tl.constexpr = False,
    PAGED: tl.constexpr = False,
    HAS_QUERY_LENGTHS: tl.constexpr = False,
    HAS_KV_LENGTHS: tl.constexpr = False,
    CAUSAL: tl.constexpr = False,
    PAGE_SIZE: tl.constexpr = 0,
    PAGE_LOG2: tl.constexpr = -1,
    SHARED_KV_ROW_LAYOUT: tl.constexpr = None,
):
    """Three-stage Cube/Vector ring pipeline overlapping Gather/QK, Softmax/PV, and Output."""
    pid = tl.program_id(0)
    num_cores = tl.num_programs(0)
    subcore_id = tle.dsa.ascend.sub_vec_id()
    BLOCKS_PER_TASK: tl.constexpr = NUM_SPARSE_ROWS // KV_BLOCK_ROWS // NUM_KV_SPLITS
    SPLIT_ROWS: tl.constexpr = NUM_SPARSE_ROWS // NUM_KV_SPLITS
    KV_WS_STRIDE: tl.constexpr = (KV_BLOCK_ROWS + WS_PAD) * TL_KV_DIM
    ROPE_WS_STRIDE: tl.constexpr = (KV_BLOCK_ROWS + WS_PAD) * TL_ROPE_DIM
    SCORE_WS_STRIDE: tl.constexpr = PIPE_HEADS * (KV_BLOCK_ROWS + WS_PAD)
    PV_WS_STRIDE: tl.constexpr = PIPE_HEADS * (TL_KV_DIM + WS_PAD)
    STATE_WS_STRIDE: tl.constexpr = (TL_STATE_ROWS + WS_PAD) * PIPE_HEADS
    kv_cols = tl.arange(0, TL_KV_DIM)
    rope_cols = tl.arange(0, TL_ROPE_DIM)

    if CROSS_QUERY:
        tl.static_assert(NUM_KV_SPLITS == 1)
        base_queries = num_query_tokens // num_cores
        rem_queries = num_query_tokens % num_cores
        query_start = pid * base_queries + tl.minimum(pid, rem_queries)
        num_query_tasks = base_queries + (1 if pid < rem_queries else 0)
        total_blocks = num_query_tasks * BLOCKS_PER_TASK
        num_tasks = pid + 1
    else:
        query_start = pid
        num_query_tasks = 0
        total_blocks = BLOCKS_PER_TASK
        num_tasks = num_query_tokens * NUM_KV_SPLITS

    if INLINE_PREP:
        tl.static_assert(NUM_KV_SPLITS == 1)
        PROLOG_CHUNK: tl.constexpr = (
            512
            if (NUM_SPARSE_ROWS % 512 == 0)
            else (
                256
                if (NUM_SPARSE_ROWS % 256 == 0)
                else (128 if (NUM_SPARSE_ROWS % 128 == 0) else 64)
            )
        )
        num_physical_pages_i32 = num_physical_pages.to(tl.int32)
        if PT_LANES > 0:
            page_table_idx = tl.arange(0, PT_LANES)
            page_table_buf = tl.full((PT_LANES,), -1, tl.int32).to(
                tl.float32, bitcast=True
            )
        else:
            page_table_idx = tl.arange(0, 1)
            page_table_buf = tl.zeros((1,), tl.float32)
        cached_request_idx = tl.full((), -1, tl.int64)
        num_prep_tokens = (
            num_query_tasks if CROSS_QUERY else tl.cdiv(num_tasks - pid, num_cores)
        )
        for prep_idx in range(subcore_id, num_prep_tokens, TL_NUM_SUBCORES):
            prep_token_idx = (
                (query_start + prep_idx)
                if CROSS_QUERY
                else (pid + prep_idx * num_cores)
            )
            page_table_buf, cached_request_idx = _sfa_prepare_token_indices(
                prep_token_idx.to(tl.int64),
                sparse_indices_ptr,
                block_table_ptr,
                query_lengths_ptr,
                kv_lengths_ptr,
                physical_row_indices_ptr,
                valid_mask_ptr,
                packed_query_meta_ptr,
                query_seq_capacity,
                kv_seq_capacity,
                num_physical_pages_i32,
                num_requests,
                pages_per_request,
                page_table_idx,
                page_table_buf,
                cached_request_idx,
                REQ_LANES,
                PT_LANES,
                QUERY_IS_TND,
                KV_IS_TND,
                PAGED,
                HAS_QUERY_LENGTHS,
                HAS_KV_LENGTHS,
                CAUSAL,
                INPUT_SPARSE_BLOCKS,
                NUM_SPARSE_ROWS,
                PROLOG_CHUNK,
                SPARSE_BLOCK_SIZE,
                SPARSE_BLOCK_LOG2,
                PAGE_SIZE,
                PAGE_LOG2,
                SHARED_KV_ROW_LAYOUT,
            )
        tle.dsa.ascend.sync_block_set(
            "vector",
            "cube",
            7,
            ASCEND_PIPE.PIPE_MTE3,
            ASCEND_PIPE.PIPE_MTE2,
        )
        tle.dsa.ascend.sync_block_wait(
            "vector",
            "cube",
            7,
            ASCEND_PIPE.PIPE_MTE3,
            ASCEND_PIPE.PIPE_MTE2,
        )
        tle.dsa.ascend.sync_block_set(
            "cube",
            "vector",
            7,
            ASCEND_PIPE.PIPE_MTE2,
            ASCEND_PIPE.PIPE_MTE2,
        )
        tle.dsa.ascend.sync_block_wait(
            "cube",
            "vector",
            7,
            ASCEND_PIPE.PIPE_MTE2,
            ASCEND_PIPE.PIPE_MTE2,
        )

    for task_idx in range(pid, num_tasks, num_cores):
        if CROSS_QUERY:
            kv_split = 0
        else:
            token_idx_i64 = (task_idx // NUM_KV_SPLITS).to(tl.int64)
            kv_split = task_idx % NUM_KV_SPLITS
            packed_meta = tl.load(packed_query_meta_ptr + token_idx_i64).to(tl.uint32)
            kv_end = (packed_meta >> 1).to(tl.int32)
            all_valid = (packed_meta & 1) != 0

        for tick in range(total_blocks + TL_OUTPUT_LAG):
            # --- Stage 0: Vector Gather + Cube QK ---
            gather_slot = tick % TL_PIPE_SLOTS
            if tick < total_blocks:
                if CROSS_QUERY:
                    query_task_idx = tick // BLOCKS_PER_TASK
                    token_idx_i64 = (query_start + query_task_idx).to(tl.int64)
                    packed_meta = tl.load(packed_query_meta_ptr + token_idx_i64).to(
                        tl.uint32
                    )
                    kv_end = (packed_meta >> 1).to(tl.int32)
                    all_valid = (packed_meta & 1) != 0
                gather_block_idx = (tick % BLOCKS_PER_TASK) if CROSS_QUERY else tick
                slot_idx = pid * TL_PIPE_SLOTS + gather_slot
                if all_valid:
                    for gather_group_idx in range(
                        KV_BLOCK_ROWS // GATHER_ROWS // TL_NUM_SUBCORES
                    ):
                        row_offset = (
                            gather_group_idx * TL_NUM_SUBCORES + subcore_id
                        ) * GATHER_ROWS
                        sel_start = (
                            kv_split * SPLIT_ROWS
                            + gather_block_idx * KV_BLOCK_ROWS
                            + row_offset
                        )
                        if USE_GATHER_RAW:
                            idx_block_ptr = tl.make_block_ptr(
                                physical_row_indices_ptr
                                + token_idx_i64 * NUM_SPARSE_ROWS,
                                (NUM_SPARSE_ROWS, 1),
                                (1, 1),
                                (sel_start.to(tl.int32), 0),
                                (GATHER_ROWS, 1),
                                (1, 0),
                            )
                            kv_block_ptr = tl.make_block_ptr(
                                kv_ptr,
                                (cache_row_span, TL_KV_DIM),
                                (TL_KV_DIM, 1),
                                (0, 0),
                                (GATHER_ROWS, TL_KV_DIM),
                                (1, 0),
                            )
                            rope_block_ptr = tl.make_block_ptr(
                                key_rope_ptr,
                                (cache_row_span, TL_ROPE_DIM),
                                (TL_ROPE_DIM, 1),
                                (0, 0),
                                (GATHER_ROWS, TL_ROPE_DIM),
                                (1, 0),
                            )
                            gathered_kv = tle.dsa.ascend.raw(
                                "gather_gm_to_ub",
                                kv_block_ptr,
                                idx_block_ptr,
                                GATHER_ROWS,
                                TL_KV_DIM,
                                out=tl.full(
                                    (GATHER_ROWS, TL_KV_DIM),
                                    0,
                                    kv_ptr.dtype.element_ty,
                                ),
                            )
                            gathered_rope = tle.dsa.ascend.raw(
                                "gather_gm_to_ub",
                                rope_block_ptr,
                                idx_block_ptr,
                                GATHER_ROWS,
                                TL_ROPE_DIM,
                                out=tl.full(
                                    (GATHER_ROWS, TL_ROPE_DIM),
                                    0,
                                    kv_ptr.dtype.element_ty,
                                ),
                            )
                        else:
                            physical_rows = tl.load(
                                physical_row_indices_ptr
                                + token_idx_i64 * NUM_SPARSE_ROWS
                                + sel_start
                                + tl.arange(0, GATHER_ROWS)
                            ).to(tl.int64)
                            gathered_kv = tl.load(
                                kv_ptr
                                + physical_rows[:, None] * TL_KV_DIM
                                + kv_cols[None, :]
                            )
                            gathered_rope = tl.load(
                                key_rope_ptr
                                + physical_rows[:, None] * TL_ROPE_DIM
                                + rope_cols[None, :]
                            )
                        workspace_rows = (
                            slot_idx * (KV_BLOCK_ROWS + WS_PAD)
                            + row_offset
                            + tl.arange(0, GATHER_ROWS)
                        )
                        tl.store(
                            kv_ws_ptr
                            + workspace_rows[:, None] * TL_KV_DIM
                            + kv_cols[None, :],
                            gathered_kv,
                        )
                        tl.store(
                            rope_ws_ptr
                            + workspace_rows[:, None] * TL_ROPE_DIM
                            + rope_cols[None, :],
                            gathered_rope,
                        )
                else:
                    for gather_group_idx in range(
                        KV_BLOCK_ROWS // GATHER_ROWS // TL_NUM_SUBCORES
                    ):
                        row_offset = (
                            gather_group_idx * TL_NUM_SUBCORES + subcore_id
                        ) * GATHER_ROWS
                        sel_start = (
                            kv_split * SPLIT_ROWS
                            + gather_block_idx * KV_BLOCK_ROWS
                            + row_offset
                        )
                        workspace_rows = (
                            slot_idx * (KV_BLOCK_ROWS + WS_PAD)
                            + row_offset
                            + tl.arange(0, GATHER_ROWS)
                        )
                        valid_flags = (
                            tl.load(
                                valid_mask_ptr
                                + token_idx_i64 * NUM_SPARSE_ROWS
                                + sel_start
                                + tl.arange(0, GATHER_ROWS)
                            )
                            != 0
                        )
                        if tl.sum(valid_flags.to(tl.int32), 0) == 0:
                            tl.store(
                                kv_ws_ptr
                                + workspace_rows[:, None] * TL_KV_DIM
                                + kv_cols[None, :],
                                tl.zeros(
                                    (GATHER_ROWS, TL_KV_DIM),
                                    dtype=kv_ptr.dtype.element_ty,
                                ),
                            )
                            tl.store(
                                rope_ws_ptr
                                + workspace_rows[:, None] * TL_ROPE_DIM
                                + rope_cols[None, :],
                                tl.zeros(
                                    (GATHER_ROWS, TL_ROPE_DIM),
                                    dtype=kv_ptr.dtype.element_ty,
                                ),
                            )
                        else:
                            if USE_GATHER_RAW:
                                idx_block_ptr = tl.make_block_ptr(
                                    physical_row_indices_ptr
                                    + token_idx_i64 * NUM_SPARSE_ROWS,
                                    (NUM_SPARSE_ROWS, 1),
                                    (1, 1),
                                    (sel_start.to(tl.int32), 0),
                                    (GATHER_ROWS, 1),
                                    (1, 0),
                                )
                                kv_block_ptr = tl.make_block_ptr(
                                    kv_ptr,
                                    (cache_row_span, TL_KV_DIM),
                                    (TL_KV_DIM, 1),
                                    (0, 0),
                                    (GATHER_ROWS, TL_KV_DIM),
                                    (1, 0),
                                )
                                rope_block_ptr = tl.make_block_ptr(
                                    key_rope_ptr,
                                    (cache_row_span, TL_ROPE_DIM),
                                    (TL_ROPE_DIM, 1),
                                    (0, 0),
                                    (GATHER_ROWS, TL_ROPE_DIM),
                                    (1, 0),
                                )
                                gathered_kv = tle.dsa.ascend.raw(
                                    "gather_gm_to_ub",
                                    kv_block_ptr,
                                    idx_block_ptr,
                                    GATHER_ROWS,
                                    TL_KV_DIM,
                                    out=tl.full(
                                        (GATHER_ROWS, TL_KV_DIM),
                                        0,
                                        kv_ptr.dtype.element_ty,
                                    ),
                                )
                                gathered_rope = tle.dsa.ascend.raw(
                                    "gather_gm_to_ub",
                                    rope_block_ptr,
                                    idx_block_ptr,
                                    GATHER_ROWS,
                                    TL_ROPE_DIM,
                                    out=tl.full(
                                        (GATHER_ROWS, TL_ROPE_DIM),
                                        0,
                                        kv_ptr.dtype.element_ty,
                                    ),
                                )
                            else:
                                physical_rows = tl.load(
                                    physical_row_indices_ptr
                                    + token_idx_i64 * NUM_SPARSE_ROWS
                                    + sel_start
                                    + tl.arange(0, GATHER_ROWS)
                                ).to(tl.int64)
                                gathered_kv = tl.load(
                                    kv_ptr
                                    + physical_rows[:, None] * TL_KV_DIM
                                    + kv_cols[None, :]
                                )
                                gathered_rope = tl.load(
                                    key_rope_ptr
                                    + physical_rows[:, None] * TL_ROPE_DIM
                                    + rope_cols[None, :]
                                )
                            tl.store(
                                kv_ws_ptr
                                + workspace_rows[:, None] * TL_KV_DIM
                                + kv_cols[None, :],
                                gathered_kv,
                            )
                            tl.store(
                                rope_ws_ptr
                                + workspace_rows[:, None] * TL_ROPE_DIM
                                + rope_cols[None, :],
                                gathered_rope,
                            )

                query_block_ptr = tl.make_block_ptr(
                    query_ptr + token_idx_i64 * ACTUAL_HEADS * TL_KV_DIM,
                    (ACTUAL_HEADS, TL_KV_DIM),
                    (TL_KV_DIM, 1),
                    (0, 0),
                    (PIPE_HEADS, TL_KV_DIM),
                    (1, 0),
                )
                query_rope_block_ptr = tl.make_block_ptr(
                    query_rope_ptr + token_idx_i64 * ACTUAL_HEADS * TL_ROPE_DIM,
                    (ACTUAL_HEADS, TL_ROPE_DIM),
                    (TL_ROPE_DIM, 1),
                    (0, 0),
                    (PIPE_HEADS, TL_ROPE_DIM),
                    (1, 0),
                )
                if ACTUAL_HEADS == PIPE_HEADS:
                    query_tile = tl.load(query_block_ptr)
                    query_rope_tile = tl.load(query_rope_block_ptr)
                else:
                    query_tile = tl.load(
                        query_block_ptr, boundary_check=(0,), padding_option="zero"
                    )
                    query_rope_tile = tl.load(
                        query_rope_block_ptr, boundary_check=(0,), padding_option="zero"
                    )
                tle.dsa.ascend.sync_block_set(
                    "vector",
                    "cube",
                    gather_slot,
                    ASCEND_PIPE.PIPE_MTE3,
                    ASCEND_PIPE.PIPE_MTE2,
                )
                tle.dsa.ascend.sync_block_wait(
                    "vector",
                    "cube",
                    gather_slot,
                    ASCEND_PIPE.PIPE_MTE3,
                    ASCEND_PIPE.PIPE_MTE2,
                )
                for qk_chunk_idx in range(KV_BLOCK_ROWS // QK_BLOCK_COLS):
                    key_tile = tl.load(
                        tl.make_block_ptr(
                            kv_ws_ptr + slot_idx * KV_WS_STRIDE,
                            (KV_BLOCK_ROWS, TL_KV_DIM),
                            (TL_KV_DIM, 1),
                            (qk_chunk_idx * QK_BLOCK_COLS, 0),
                            (QK_BLOCK_COLS, TL_KV_DIM),
                            (1, 0),
                        )
                    )
                    key_rope_tile = tl.load(
                        tl.make_block_ptr(
                            rope_ws_ptr + slot_idx * ROPE_WS_STRIDE,
                            (KV_BLOCK_ROWS, TL_ROPE_DIM),
                            (TL_ROPE_DIM, 1),
                            (qk_chunk_idx * QK_BLOCK_COLS, 0),
                            (QK_BLOCK_COLS, TL_ROPE_DIM),
                            (1, 0),
                        )
                    )
                    scores = tl.dot(
                        query_rope_tile,
                        tl.trans(key_rope_tile),
                        tl.dot(query_tile, tl.trans(key_tile)),
                    )
                    tl.store(
                        tl.make_block_ptr(
                            score_ws_ptr + slot_idx * SCORE_WS_STRIDE,
                            (PIPE_HEADS, KV_BLOCK_ROWS),
                            (KV_BLOCK_ROWS, 1),
                            (0, qk_chunk_idx * QK_BLOCK_COLS),
                            (PIPE_HEADS, QK_BLOCK_COLS),
                            (1, 0),
                        ),
                        scores,
                    )
                tle.dsa.ascend.sync_block_set(
                    "cube",
                    "vector",
                    gather_slot,
                    ASCEND_PIPE.PIPE_FIX,
                    ASCEND_PIPE.PIPE_MTE2,
                )

            # --- Stage 1: Vector Online Softmax + Cube PV ---
            if tick >= 1 and tick < total_blocks + 1:
                if CROSS_QUERY:
                    query_task_idx = (tick - 1) // BLOCKS_PER_TASK
                    token_idx_i64 = (query_start + query_task_idx).to(tl.int64)
                    state_slot_idx = pid * 2 + query_task_idx % 2
                    packed_meta = tl.load(packed_query_meta_ptr + token_idx_i64).to(
                        tl.uint32
                    )
                    all_valid = (packed_meta & 1) != 0
                else:
                    state_slot_idx = pid
                softmax_block_idx = (
                    ((tick - 1) % BLOCKS_PER_TASK) if CROSS_QUERY else (tick - 1)
                )
                softmax_slot = (tick - 1) % TL_PIPE_SLOTS
                slot_idx = pid * TL_PIPE_SLOTS + softmax_slot
                tle.dsa.ascend.sync_block_wait(
                    "cube",
                    "vector",
                    softmax_slot,
                    ASCEND_PIPE.PIPE_FIX,
                    ASCEND_PIPE.PIPE_MTE2,
                )
                block_positions = tl.arange(0, KV_BLOCK_ROWS)
                SINGLE_BLOCK_OUT: tl.constexpr = (
                    BLOCKS_PER_TASK == 1 and NUM_KV_SPLITS == 1 and not WRITE_PARTIALS
                )
                for head_block_idx in range(
                    PIPE_HEADS // SOFTMAX_HEADS // TL_NUM_SUBCORES
                ):
                    head_indices = (
                        head_block_idx * TL_NUM_SUBCORES + subcore_id
                    ) * SOFTMAX_HEADS + tl.arange(0, SOFTMAX_HEADS)
                    scores = (
                        tl.load(
                            score_ws_ptr
                            + slot_idx * SCORE_WS_STRIDE
                            + head_indices[:, None] * KV_BLOCK_ROWS
                            + block_positions[None, :]
                        )
                        * softmax_scale
                    )
                    if not all_valid:
                        mask_positions = (
                            kv_split * SPLIT_ROWS
                            + softmax_block_idx * KV_BLOCK_ROWS
                            + block_positions
                        )
                        mask_valid = (
                            tl.load(
                                valid_mask_ptr
                                + token_idx_i64 * NUM_SPARSE_ROWS
                                + mask_positions
                            )
                            != 0
                        )
                        scores = (
                            scores + tl.where(mask_valid, 0.0, float("-inf"))[None, :]
                        )
                    if SINGLE_BLOCK_OUT:
                        next_max = tl.maximum(
                            tl.full((SOFTMAX_HEADS,), TL_SENTINEL, tl.float32),
                            tl.max(scores, 1),
                        )
                        probs = tl.exp(scores - next_max[:, None])
                        next_sum = tl.sum(probs, 1)
                        if RETURN_STATS:
                            tl.store(
                                state_ws_ptr
                                + state_slot_idx * STATE_WS_STRIDE
                                + head_indices,
                                next_max,
                            )
                        tl.store(
                            state_ws_ptr
                            + state_slot_idx * STATE_WS_STRIDE
                            + PIPE_HEADS
                            + head_indices,
                            next_sum,
                        )
                    else:
                        if softmax_block_idx > 0:
                            prev_max = tl.load(
                                state_ws_ptr
                                + state_slot_idx * STATE_WS_STRIDE
                                + head_indices
                            )
                            prev_sum = tl.load(
                                state_ws_ptr
                                + state_slot_idx * STATE_WS_STRIDE
                                + PIPE_HEADS
                                + head_indices
                            )
                        else:
                            prev_max = tl.full(
                                (SOFTMAX_HEADS,), TL_SENTINEL, tl.float32
                            )
                            prev_sum = tl.zeros((SOFTMAX_HEADS,), tl.float32)
                        next_max = tl.maximum(prev_max, tl.max(scores, 1))
                        alpha = tl.exp(prev_max - next_max)
                        probs = tl.exp(scores - next_max[:, None])
                        next_sum = prev_sum * alpha + tl.sum(probs, 1)
                        tl.store(
                            state_ws_ptr
                            + state_slot_idx * STATE_WS_STRIDE
                            + head_indices,
                            next_max,
                        )
                        tl.store(
                            state_ws_ptr
                            + state_slot_idx * STATE_WS_STRIDE
                            + PIPE_HEADS
                            + head_indices,
                            next_sum,
                        )
                        tl.store(
                            state_ws_ptr
                            + state_slot_idx * STATE_WS_STRIDE
                            + (TL_ALPHA_BASE + softmax_slot) * PIPE_HEADS
                            + head_indices,
                            alpha,
                        )
                    tl.store(
                        weights_ws_ptr
                        + slot_idx * SCORE_WS_STRIDE
                        + head_indices[:, None] * KV_BLOCK_ROWS
                        + block_positions[None, :],
                        probs.to(kv_ptr.dtype.element_ty),
                    )
                tle.dsa.ascend.sync_block_set(
                    "vector",
                    "cube",
                    softmax_slot + TL_PV_EVENT_BASE,
                    ASCEND_PIPE.PIPE_MTE3,
                    ASCEND_PIPE.PIPE_MTE2,
                )
                tle.dsa.ascend.sync_block_wait(
                    "vector",
                    "cube",
                    softmax_slot + TL_PV_EVENT_BASE,
                    ASCEND_PIPE.PIPE_MTE3,
                    ASCEND_PIPE.PIPE_MTE2,
                )
                weights_tile = tl.load(
                    tl.make_block_ptr(
                        weights_ws_ptr + slot_idx * SCORE_WS_STRIDE,
                        (PIPE_HEADS, KV_BLOCK_ROWS),
                        (KV_BLOCK_ROWS, 1),
                        (0, 0),
                        (PIPE_HEADS, KV_BLOCK_ROWS),
                        (1, 0),
                    )
                )
                for value_chunk_idx in range(TL_KV_DIM // VALUE_COLS):
                    value_tile = tl.load(
                        tl.make_block_ptr(
                            kv_ws_ptr + slot_idx * KV_WS_STRIDE,
                            (KV_BLOCK_ROWS, TL_KV_DIM),
                            (TL_KV_DIM, 1),
                            (0, value_chunk_idx * VALUE_COLS),
                            (KV_BLOCK_ROWS, VALUE_COLS),
                            (1, 0),
                        )
                    )
                    pv_tile = tl.dot(weights_tile, value_tile)
                    tl.store(
                        tl.make_block_ptr(
                            pv_ws_ptr + slot_idx * PV_WS_STRIDE,
                            (PIPE_HEADS, TL_KV_DIM),
                            (TL_KV_DIM, 1),
                            (0, value_chunk_idx * VALUE_COLS),
                            (PIPE_HEADS, VALUE_COLS),
                            (1, 0),
                        ),
                        pv_tile,
                    )
                tle.dsa.ascend.sync_block_set(
                    "cube",
                    "vector",
                    softmax_slot + TL_PV_EVENT_BASE,
                    ASCEND_PIPE.PIPE_FIX,
                    ASCEND_PIPE.PIPE_MTE2,
                )

            # --- Stage 2: Vector Rescale Accumulator + Final Writeback ---
            if tick >= TL_OUTPUT_LAG:
                if CROSS_QUERY:
                    query_task_idx = (tick - TL_OUTPUT_LAG) // BLOCKS_PER_TASK
                    token_idx_i64 = (query_start + query_task_idx).to(tl.int64)
                    state_slot_idx = pid * 2 + query_task_idx % 2
                    if RETURN_STATS:
                        packed_meta = tl.load(packed_query_meta_ptr + token_idx_i64).to(
                            tl.uint32
                        )
                        kv_end = (packed_meta >> 1).to(tl.int32)
                else:
                    state_slot_idx = pid
                output_block_idx = (
                    ((tick - TL_OUTPUT_LAG) % BLOCKS_PER_TASK)
                    if CROSS_QUERY
                    else (tick - TL_OUTPUT_LAG)
                )
                output_slot = (tick - TL_OUTPUT_LAG) % TL_PIPE_SLOTS
                slot_idx = pid * TL_PIPE_SLOTS + output_slot
                tle.dsa.ascend.sync_block_wait(
                    "cube",
                    "vector",
                    output_slot + TL_PV_EVENT_BASE,
                    ASCEND_PIPE.PIPE_FIX,
                    ASCEND_PIPE.PIPE_MTE2,
                )
                SKIP_SUBCORE1_OUT: tl.constexpr = (
                    ACTUAL_HEADS <= OUT_HEADS
                    and NUM_KV_SPLITS == 1
                    and not WRITE_PARTIALS
                )
                if (not SKIP_SUBCORE1_OUT) or (subcore_id == 0):
                    for head_block_idx in range(
                        PIPE_HEADS // OUT_HEADS // TL_NUM_SUBCORES
                    ):
                        head_indices = (
                            head_block_idx * TL_NUM_SUBCORES + subcore_id
                        ) * OUT_HEADS + tl.arange(0, OUT_HEADS)
                        softmax_sum = tl.load(
                            state_ws_ptr
                            + state_slot_idx * STATE_WS_STRIDE
                            + PIPE_HEADS
                            + head_indices
                        )
                        inv_softmax_sum = 1.0 / tl.where(
                            softmax_sum > 0, softmax_sum, 1.0
                        )
                        if BLOCKS_PER_TASK > 1:
                            alpha = tl.load(
                                state_ws_ptr
                                + state_slot_idx * STATE_WS_STRIDE
                                + (TL_ALPHA_BASE + output_slot) * PIPE_HEADS
                                + head_indices
                            )
                        for value_chunk_idx in range(TL_KV_DIM // OUT_COLS):
                            value_cols = value_chunk_idx * OUT_COLS + tl.arange(
                                0, OUT_COLS
                            )
                            pv_tile = tl.load(
                                pv_ws_ptr
                                + slot_idx * PV_WS_STRIDE
                                + head_indices[:, None] * TL_KV_DIM
                                + value_cols[None, :]
                            )
                            acc_ptr = (
                                acc_ws_ptr
                                + state_slot_idx * PV_WS_STRIDE
                                + head_indices[:, None] * TL_KV_DIM
                                + value_cols[None, :]
                            )
                            # Store the first tile directly. Yielding a zero tile
                            # from a runtime branch adds a UB copy on CANN 9.2.1.
                            if BLOCKS_PER_TASK > 1 and output_block_idx == 0:
                                tl.store(acc_ptr, pv_tile)
                            else:
                                if BLOCKS_PER_TASK > 1:
                                    acc = tl.load(acc_ptr) * alpha[:, None] + pv_tile
                                else:
                                    acc = pv_tile
                                if output_block_idx == BLOCKS_PER_TASK - 1:
                                    if NUM_KV_SPLITS == 1 and not WRITE_PARTIALS:
                                        tl.store(
                                            out_ptr
                                            + token_idx_i64 * ACTUAL_HEADS * TL_KV_DIM
                                            + head_indices[:, None] * TL_KV_DIM
                                            + value_cols[None, :],
                                            acc * inv_softmax_sum[:, None],
                                            head_indices[:, None] < ACTUAL_HEADS,
                                        )
                                        if RETURN_STATS and value_chunk_idx == 0:
                                            softmax_max = tl.load(
                                                state_ws_ptr
                                                + state_slot_idx * STATE_WS_STRIDE
                                                + head_indices
                                            )
                                            empty_max = (
                                                tl.where(kv_end > 0, TL_SENTINEL, 0.0)
                                                if SPARSE_BLOCK_SIZE
                                                <= TL_FINITE_MASK_MAX_BLOCK
                                                else 0.0
                                            )
                                            empty_sum = (
                                                tl.minimum(ORIG_SPARSE_ROWS, kv_end).to(
                                                    tl.float32
                                                )
                                                if SPARSE_BLOCK_SIZE
                                                <= TL_FINITE_MASK_MAX_BLOCK
                                                else 0.0
                                            )
                                            tl.store(
                                                softmax_max_ptr
                                                + token_idx_i64 * ACTUAL_HEADS
                                                + head_indices,
                                                tl.where(
                                                    softmax_sum > 0,
                                                    softmax_max,
                                                    empty_max,
                                                ),
                                                head_indices < ACTUAL_HEADS,
                                            )
                                            tl.store(
                                                softmax_sum_ptr
                                                + token_idx_i64 * ACTUAL_HEADS
                                                + head_indices,
                                                tl.where(
                                                    softmax_sum > 0,
                                                    softmax_sum,
                                                    empty_sum,
                                                ),
                                                head_indices < ACTUAL_HEADS,
                                            )
                                    else:
                                        tl.store(
                                            split_out_ptr
                                            + task_idx.to(tl.int64)
                                            * PIPE_HEADS
                                            * TL_KV_DIM
                                            + head_indices[:, None] * TL_KV_DIM
                                            + value_cols[None, :],
                                            acc,
                                        )
                                        if value_chunk_idx == 0:
                                            softmax_max = tl.load(
                                                state_ws_ptr
                                                + state_slot_idx * STATE_WS_STRIDE
                                                + head_indices
                                            )
                                            tl.store(
                                                split_max_ptr
                                                + task_idx.to(tl.int64) * PIPE_HEADS
                                                + head_indices,
                                                softmax_max,
                                            )
                                            tl.store(
                                                split_sum_ptr
                                                + task_idx.to(tl.int64) * PIPE_HEADS
                                                + head_indices,
                                                softmax_sum,
                                            )
                                else:
                                    tl.store(acc_ptr, acc)
