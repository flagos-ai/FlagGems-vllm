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

"""Shared SFA constants, metadata, paged addressing, copy and gather kernels."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts


class _TLEUnavailable(RuntimeError):
    """Optional Ascend pipeline dependencies are missing."""


INT32_MAX = 2**31 - 1
INT64_MAX = 2**63 - 1
KV_DIM = 512
ROPE_DIM = 64
SUPPORTED_QUERY_HEADS = (1, 2, 4, 8, 16, 32, 64, 128)
SUPPORTED_SPARSE_BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)
MAX_SUPPORTED_PAGE_SIZE = 1024
PAGE_SIZE_ALIGNMENT = 16
MLA_ABSORB_ATTENTION_MODE = 2
SPARSE_MODE_ALL = 0
SPARSE_MODE_CAUSAL = 3
VLLM_FINITE_SOFTMAX_SENTINEL = -2.0e38
VLLM_FINITE_MASK_MAX_BLOCK_SIZE = 4
FP32_EXACT_INT_LIMIT = 2**24
MAX_INT32_CACHE_ELEMENTS = 2**30  # 2 GiB in FP16/BF16 elements
VECTOR_SUBCORES_PER_CUBE = 2
PIPE_SLOTS = 3
PIPE_STATE_ROWS = 2 + PIPE_SLOTS  # max, sum, then one alpha per ring slot
PIPE_KV_ROWS = 512
TILED_KV_ROWS = 256
# Ascend 910B UB/L1 tile budgets: keep each FP32 softmax tile <= 32 KiB
# (8192 elements), each FP32 output accumulator tile <= 16 KiB (4096 elements),
# and full 512-col value tiles when the BF16/FP16 weight tile is <= 8 KiB.
SOFTMAX_UB_ELEMENTS = 8192
OUTPUT_UB_ELEMENTS = 4096
VALUE_L1_FULL_WEIGHT_ELEMENTS = 4096
MAX_INLINE_TAIL_ROWS = 4
# Keep the short-tail path for 2048 tokens at 16 padded heads (~64 MiB)
# without materializing hundreds of MiB of FP32 partials at 64/128 heads.
MAX_TAIL_PARTIAL_BYTES = 128 * 1024 * 1024
MAX_GATHER_WORKSPACE_BYTES = 64 * 1024 * 1024
STRIDED_COPY_BLOCK = 1024
SCRATCH_ALIGNMENT_BYTES = 512
SCRATCH_PERIOD_BYTES = 64 * 1024
SCRATCH_STEP_BYTES = 8 * 1024

TL_INT32_MAX = tl.constexpr(INT32_MAX)
TL_KV_DIM = tl.constexpr(KV_DIM)
TL_ROPE_DIM = tl.constexpr(ROPE_DIM)
TL_SENTINEL = tl.constexpr(VLLM_FINITE_SOFTMAX_SENTINEL)
TL_FINITE_MASK_MAX_BLOCK = tl.constexpr(VLLM_FINITE_MASK_MAX_BLOCK_SIZE)
TL_PIPE_SLOTS = tl.constexpr(PIPE_SLOTS)
TL_NUM_SUBCORES = tl.constexpr(VECTOR_SUBCORES_PER_CUBE)
TL_STATE_ROWS = tl.constexpr(PIPE_STATE_ROWS)
# QK uses events 0..2, PV uses 3..5 and the inline prologue reserves 7.
TL_PV_EVENT_BASE = tl.constexpr(PIPE_SLOTS)
TL_PREP_EVENT = tl.constexpr(7)
TL_SORT_MIN_SPAN = tl.constexpr(4096)
# Bits 0..14 hold a clipped KV end for short-window stats and sorting.
# Bit 15 proves that all visible positions are present. Bits 16..23 mark
# full tiles and 24..31 mark nonempty tiles (at most eight per launch).
TL_META_END_MASK = tl.constexpr(32767)
TL_META_PREFIX = tl.constexpr(32768)
TL_META_FULL_SHIFT = tl.constexpr(16)
TL_META_LIVE_SHIFT = tl.constexpr(24)


def _get_core_num(device):
    """Return physical (cube, vector) core counts; schedule requires 1:2 C/V."""
    num_cube, num_vec = get_device_core_counts(device)
    if num_vec != VECTOR_SUBCORES_PER_CUBE * num_cube:
        raise NotImplementedError(
            "sparse_flash_attention requires 1:2 Cube/Vector cores"
        )
    return num_cube, num_vec


def _req_lanes(num_requests: int) -> int:
    """Power-of-2 bucket for vectorized TND request lookup (0 = binary search)."""
    if num_requests <= 1:
        return 1
    if num_requests <= 128:
        return triton.next_power_of_2(num_requests)
    return 0


def _pt_lanes(paged: bool, pages_per_request: int, limit: int) -> int:
    """Power-of-2 bucket for UB-resident page-table gather (0 = direct load)."""
    if not paged or pages_per_request <= 0 or pages_per_request > limit:
        return 0
    return 2 if pages_per_request <= 2 else triton.next_power_of_2(pages_per_request)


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


@triton.jit
def _sfa_query_meta(
    query_token_idx,
    query_lengths_ptr,
    kv_lengths_ptr,
    num_requests,
    query_seq_capacity,
    kv_seq_capacity,
    REQ_LANES: tl.constexpr,
    QUERY_IS_TND: tl.constexpr,
    KV_IS_TND: tl.constexpr,
    HAS_QUERY_LENGTHS: tl.constexpr,
    HAS_KV_LENGTHS: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    if QUERY_IS_TND:
        if REQ_LANES == 1:
            request_idx = tl.full((), 0, tl.int32)
            query_length = tl.load(query_lengths_ptr)
            query_position = query_token_idx.to(tl.int64)
        elif REQ_LANES > 1:
            req_ids = tl.arange(0, REQ_LANES)
            ends = tl.load(
                query_lengths_ptr + req_ids,
                req_ids < num_requests,
                other=TL_INT32_MAX,
            )
            request_idx = tl.minimum(
                tl.sum((query_token_idx >= ends).to(tl.int32), 0),
                num_requests - 1,
            )
            query_start = tl.load(
                query_lengths_ptr + tl.maximum(request_idx - 1, 0),
                request_idx > 0,
                other=0,
            )
            query_end = tl.load(query_lengths_ptr + request_idx)
            query_length = query_end - query_start
            query_position = query_token_idx.to(tl.int64) - query_start
        else:
            left = tl.full((), 0, tl.int32)
            right = (num_requests - 1).to(tl.int32)
            while left < right:
                mid = left + (right - left) // 2
                end = tl.load(query_lengths_ptr + mid)
                left = tl.where(end <= query_token_idx, mid + 1, left)
                right = tl.where(end > query_token_idx, mid, right)
            request_idx = left
            query_start = tl.load(
                query_lengths_ptr + tl.maximum(request_idx - 1, 0),
                request_idx > 0,
                other=0,
            )
            query_end = tl.load(query_lengths_ptr + request_idx)
            query_length = query_end - query_start
            query_position = query_token_idx.to(tl.int64) - query_start
    else:
        request_idx = (query_token_idx // query_seq_capacity).to(tl.int32)
        query_position = (query_token_idx % query_seq_capacity).to(tl.int64)
        query_length = (
            tl.load(query_lengths_ptr + request_idx)
            if HAS_QUERY_LENGTHS
            else query_seq_capacity
        )

    query_valid = (query_position >= 0) & (query_position < query_length)
    kv_start = tl.full((), 0, tl.int64)
    if HAS_KV_LENGTHS:
        kv_len = tl.load(kv_lengths_ptr + request_idx).to(tl.int64)
        if KV_IS_TND:
            # Use the high-water mark of previous ends. A decreasing or
            # negative cumulative end must never expose earlier KV rows again.
            if REQ_LANES > 1:
                lanes = tl.arange(0, REQ_LANES)
                prev = tl.load(kv_lengths_ptr + lanes, lanes < request_idx, other=0)
                kv_start = tl.max(prev, 0).to(tl.int64)
            elif REQ_LANES == 0:
                for offset in range(0, request_idx, 128):
                    lanes = offset + tl.arange(0, 128)
                    prev = tl.load(kv_lengths_ptr + lanes, lanes < request_idx, other=0)
                    kv_start = tl.maximum(kv_start, tl.max(prev, 0).to(tl.int64))
            kv_start = tl.minimum(kv_start, kv_seq_capacity)
            kv_len = tl.maximum(tl.minimum(kv_len, kv_seq_capacity) - kv_start, 0)
        else:
            # Paged caches have no dense per-request capacity (zero sentinel).
            kv_len = tl.where(
                kv_seq_capacity > 0, tl.minimum(kv_len, kv_seq_capacity), kv_len
            )
    else:
        kv_len = tl.full((), 0, tl.int64) + kv_seq_capacity
    kv_end = (
        tl.minimum(kv_len, kv_len - query_length + query_position + 1)
        if CAUSAL
        else kv_len
    )
    kv_end = tl.where(query_valid, tl.maximum(kv_end, 0), 0)
    return request_idx.to(tl.int64), kv_end, kv_start


@triton.jit
def _sfa_logical_rows(
    block_indices,
    sparse_positions,
    entry_pos,
    in_bounds,
    kv_end_i32,
    SPARSE_BLOCK_SIZE: tl.constexpr,
    SPARSE_BLOCK_LOG2: tl.constexpr,
):
    """Apply the entry-prefix limit before expanding blocks and clipping rows."""
    if SPARSE_BLOCK_SIZE == 1:
        logical_row = block_indices
        valid = (
            in_bounds
            & (block_indices >= 0)
            & (sparse_positions < kv_end_i32)
            & (block_indices < kv_end_i32)
        )
    else:
        max_valid_blocks = tl.cdiv(kv_end_i32, SPARSE_BLOCK_SIZE)
        block_valid = (
            in_bounds
            & (block_indices >= 0)
            & (entry_pos < max_valid_blocks)
            & (block_indices < max_valid_blocks)
            & (block_indices <= (TL_INT32_MAX >> SPARSE_BLOCK_LOG2))
        )
        safe_block_idx = tl.where(block_valid, block_indices, 0)
        logical_row = (safe_block_idx << SPARSE_BLOCK_LOG2) | (
            sparse_positions & (SPARSE_BLOCK_SIZE - 1)
        )
        valid = block_valid & (logical_row < kv_end_i32)
    return logical_row, valid


@triton.jit
def _sfa_sparse_cache_rows(
    sparse_indices_ptr,
    block_table_ptr,
    query_token_idx,
    request_idx,
    kv_end,
    kv_start,
    sparse_positions,
    pages_per_request,
    num_physical_pages,
    NUM_SPARSE_BLOCKS: tl.constexpr,
    SPARSE_BLOCK_SIZE: tl.constexpr,
    SPARSE_BLOCK_LOG2: tl.constexpr,
    PAGED: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    page_table_buf=None,
):
    entry_pos = (
        sparse_positions
        if SPARSE_BLOCK_SIZE == 1
        else (sparse_positions >> SPARSE_BLOCK_LOG2)
    )
    in_bounds = entry_pos < NUM_SPARSE_BLOCKS
    idx_base = sparse_indices_ptr + query_token_idx * NUM_SPARSE_BLOCKS
    block_indices = tl.load(
        idx_base + tl.where(in_bounds, entry_pos, 0), in_bounds, other=-1
    )
    kv_end_i32 = tl.minimum(kv_end, TL_INT32_MAX).to(tl.int32)
    logical_row, valid = _sfa_logical_rows(
        block_indices,
        sparse_positions,
        entry_pos,
        in_bounds,
        kv_end_i32,
        SPARSE_BLOCK_SIZE,
        SPARSE_BLOCK_LOG2,
    )
    if PAGED:
        logical_page = (
            (logical_row >> PAGE_LOG2) if PAGE_LOG2 >= 0 else (logical_row // PAGE_SIZE)
        )
        page_offset = (
            (logical_row & (PAGE_SIZE - 1))
            if PAGE_LOG2 >= 0
            else (logical_row % PAGE_SIZE)
        )
        valid &= logical_page < pages_per_request
        safe_logical_page = tl.where(valid, logical_page, 0)
        if page_table_buf is not None:
            physical_page = tl.gather(page_table_buf, safe_logical_page, 0).to(
                tl.int32, bitcast=True
            )
        else:
            block_table_row_ptr = block_table_ptr + request_idx * pages_per_request
            physical_page = tl.load(
                block_table_row_ptr + safe_logical_page, valid, other=-1
            )
        valid &= (physical_page >= 0) & (
            physical_page < num_physical_pages.to(tl.int32)
        )
        rows = tl.where(valid, physical_page * PAGE_SIZE + page_offset, 0)
    else:
        rows = tl.where(valid, kv_start.to(tl.int32) + logical_row, 0)
    return rows, valid


@triton.jit
def _sfa_load_cache(
    cache_ptr,
    row_indices,
    col_indices,
    ROW_WIDTH: tl.constexpr,
    SPEC: tl.constexpr,
    mask=None,
    USE_I64_CACHE: tl.constexpr = False,
):
    if SPEC is None:
        row_addr = row_indices.to(tl.int64) if USE_I64_CACHE else row_indices
        ptrs = cache_ptr + row_addr[:, None] * ROW_WIDTH + col_indices[None, :]
        return tl.load(ptrs) if mask is None else tl.load(ptrs, mask[:, None], other=0)
    elif SPEC[1] == 0 and SPEC[2] == 0 and SPEC[3] == 0:
        value = tl.load(cache_ptr)
        values = tl.full(
            (row_indices.shape[0], col_indices.shape[0]),
            value,
            cache_ptr.dtype.element_ty,
        )
        return (
            values
            if mask is None
            else tl.where(mask[:, None], values, 0.0).to(cache_ptr.dtype.element_ty)
        )
    else:
        rows_per_group: tl.constexpr = SPEC[0]
        group_stride: tl.constexpr = SPEC[1]
        row_stride: tl.constexpr = SPEC[2]
        col_stride: tl.constexpr = SPEC[3]
        use_i64: tl.constexpr = SPEC[4]
        idx = row_indices.to(tl.int64 if use_i64 else tl.int32)
        base = (idx // rows_per_group) * group_stride + (
            idx % rows_per_group
        ) * row_stride
        offs = (
            base[:, None]
            + col_indices[None, :].to(tl.int64 if use_i64 else tl.int32) * col_stride
        )
        flat = tl.reshape(offs, (row_indices.shape[0] * col_indices.shape[0],))
        if mask is None:
            vals = tl.load(cache_ptr + flat)
        else:
            flat_mask = tl.reshape(
                tl.broadcast_to(mask[:, None], offs.shape), flat.shape
            )
            vals = tl.load(cache_ptr + flat, flat_mask, other=0)
        return tl.reshape(vals, offs.shape)


@triton.jit
def _sfa_store_strided_rows(
    cache_ptr,
    dst_tok_ptr,
    row_indices,
    dst_base,
    col_indices,
    ROW_WIDTH: tl.constexpr,
    SPEC: tl.constexpr,
    valid_mask,
    ALL_VALID: tl.constexpr,
):
    """Gather strided cache rows directly into dst_tok_ptr without an O(R^2) UB rebuild."""
    rows_per_group: tl.constexpr = SPEC[0]
    group_stride: tl.constexpr = SPEC[1]
    row_stride: tl.constexpr = SPEC[2]
    col_stride: tl.constexpr = SPEC[3]
    use_i64: tl.constexpr = SPEC[4]
    idx = row_indices.to(tl.int64 if use_i64 else tl.int32)
    bases = (idx // rows_per_group) * group_stride + (idx % rows_per_group) * row_stride
    if group_stride == 0 and row_stride == 0 and col_stride == 0:
        # A scalar broadcast (including NoPE) must stay a scalar load.
        # Ascend cannot lower a vector of identical zero-stride pointers.
        value = tl.load(cache_ptr)
        dst_rows = dst_base + tl.arange(0, row_indices.shape[0])
        values = tl.full(
            (row_indices.shape[0], ROW_WIDTH), value, cache_ptr.dtype.element_ty
        )
        tl.store(
            dst_tok_ptr + dst_rows[:, None] * ROW_WIDTH + col_indices[None, :],
            values if ALL_VALID else tl.where(valid_mask[:, None], values, 0.0),
        )
    elif col_stride == 0:
        vals = (
            tl.load(cache_ptr + bases)
            if ALL_VALID
            else tl.load(cache_ptr + bases, valid_mask, other=0)
        )
        dst_rows = dst_base + tl.arange(0, row_indices.shape[0])
        tl.store(
            dst_tok_ptr + dst_rows[:, None] * ROW_WIDTH + col_indices[None, :],
            tl.broadcast_to(vals[:, None], (row_indices.shape[0], ROW_WIDTH)),
        )
    else:
        pos = tl.arange(0, row_indices.shape[0])
        for row_idx in range(row_indices.shape[0]):
            sel = pos == row_idx
            dst_ptr = dst_tok_ptr + (dst_base + row_idx) * ROW_WIDTH + col_indices
            if ALL_VALID:
                row_off = tl.sum(tl.where(sel, bases, 0), 0)
                row_block_ptr = tl.make_block_ptr(
                    cache_ptr + row_off,
                    (ROW_WIDTH,),
                    (col_stride,),
                    (0,),
                    (ROW_WIDTH,),
                    (0,),
                )
                tl.store(dst_ptr, tl.load(row_block_ptr))
            else:
                if tl.sum((sel & valid_mask).to(tl.int32), 0) > 0:
                    row_off = tl.sum(tl.where(sel, bases, 0), 0)
                    row_block_ptr = tl.make_block_ptr(
                        cache_ptr + row_off,
                        (ROW_WIDTH,),
                        (col_stride,),
                        (0,),
                        (ROW_WIDTH,),
                        (0,),
                    )
                    tl.store(dst_ptr, tl.load(row_block_ptr))
                else:
                    tl.store(
                        dst_ptr,
                        tl.zeros((ROW_WIDTH,), cache_ptr.dtype.element_ty),
                    )


@triton.jit
def _sfa_copy_strided(
    input_ptr,
    output_ptr,
    NUM_ELEMENTS: tl.constexpr,
    INPUT_SHAPE: tl.constexpr,
    INPUT_STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for blk in range(
        tl.program_id(0), triton.cdiv(NUM_ELEMENTS, BLOCK), tl.num_programs(0)
    ):
        flat = blk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        rem = flat
        offs = tl.zeros((BLOCK,), tl.int64)
        for axis in tl.static_range(len(INPUT_SHAPE) - 1, -1, -1):
            offs += (rem % INPUT_SHAPE[axis]) * INPUT_STRIDES[axis]
            rem = rem // INPUT_SHAPE[axis]
        tl.store(
            output_ptr + flat,
            tl.load(input_ptr + offs, flat < NUM_ELEMENTS, other=0),
            flat < NUM_ELEMENTS,
        )


def _sfa_make_contiguous(tensor):
    if tensor is None or tensor.is_contiguous():
        return tensor
    out = torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device=tensor.device)
    num_programs = min(
        triton.cdiv(tensor.numel(), STRIDED_COPY_BLOCK),
        _get_core_num(tensor.device)[1],
    )
    _sfa_copy_strided[(num_programs,)](
        tensor,
        out,
        tensor.numel(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        STRIDED_COPY_BLOCK,
    )
    return out


@triton.jit(
    do_not_specialize=[
        "token_offset",
        "num_query_tokens",
        "query_seq_capacity",
        "kv_seq_capacity",
        "num_physical_pages",
        "num_requests",
        "pages_per_request",
    ]
)
def _sfa_gather_sparse_kv(
    kv_ptr,
    key_rope_ptr,
    sparse_indices_ptr,
    block_table_ptr,
    gathered_kv_ptr,
    gathered_key_rope_ptr,
    additive_mask_ptr,
    kv_end_out_ptr,
    query_lengths_ptr,
    kv_lengths_ptr,
    token_offset,
    num_query_tokens,
    query_seq_capacity,
    kv_seq_capacity,
    num_physical_pages,
    num_requests,
    pages_per_request,
    REQ_LANES: tl.constexpr,
    PT_LANES: tl.constexpr,
    NUM_SPARSE_BLOCKS: tl.constexpr,
    PADDED_SPARSE: tl.constexpr,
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
    GATHER_ROWS: tl.constexpr,
    KV_SPEC: tl.constexpr = None,
    ROPE_SPEC: tl.constexpr = None,
    USE_I64_CACHE: tl.constexpr = False,
):
    blocks_per_token: tl.constexpr = PADDED_SPARSE // GATHER_ROWS
    pid = tl.program_id(0)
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
    for token_idx in range(num_query_tokens):
        first_blk = (
            pid + num_cores - (token_idx * blocks_per_token) % num_cores
        ) % num_cores
        if (first_blk < blocks_per_token) or (pid == 0):
            local_token_idx = token_idx.to(tl.int64)
            global_token_idx = (token_offset + token_idx).to(tl.int64)
            request_idx, kv_end, kv_start = _sfa_query_meta(
                global_token_idx,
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
            if pid == 0:
                tl.store(kv_end_out_ptr + local_token_idx, kv_end)
            if first_blk < blocks_per_token:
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
                gathered_kv_tok_ptr = (
                    gathered_kv_ptr + local_token_idx * PADDED_SPARSE * TL_KV_DIM
                )
                gathered_rope_tok_ptr = (
                    gathered_key_rope_ptr
                    + local_token_idx * PADDED_SPARSE * TL_ROPE_DIM
                )
                mask_tok_ptr = additive_mask_ptr + local_token_idx * PADDED_SPARSE
                for blk in range(first_blk, blocks_per_token, num_cores):
                    blk_base = blk * GATHER_ROWS
                    sparse_positions = blk_base + tl.arange(0, GATHER_ROWS)
                    rows, valid = _sfa_sparse_cache_rows(
                        sparse_indices_ptr,
                        block_table_ptr,
                        global_token_idx,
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
                    tl.store(
                        mask_tok_ptr + sparse_positions,
                        tl.where(valid, 0.0, float("-inf")),
                    )
                    num_valid = tl.sum(valid.to(tl.int32), 0)
                    if num_valid == 0:
                        tl.store(
                            gathered_kv_tok_ptr
                            + sparse_positions[:, None] * TL_KV_DIM
                            + kv_cols[None, :],
                            0.0,
                        )
                        tl.store(
                            gathered_rope_tok_ptr
                            + sparse_positions[:, None] * TL_ROPE_DIM
                            + rope_cols[None, :],
                            0.0,
                        )
                    elif KV_SPEC is not None or ROPE_SPEC is not None:
                        if num_valid == GATHER_ROWS:
                            if KV_SPEC is None:
                                tl.store(
                                    gathered_kv_tok_ptr
                                    + sparse_positions[:, None] * TL_KV_DIM
                                    + kv_cols[None, :],
                                    _sfa_load_cache(
                                        kv_ptr,
                                        rows,
                                        kv_cols,
                                        TL_KV_DIM,
                                        None,
                                        None,
                                        USE_I64_CACHE,
                                    ),
                                )
                            else:
                                _sfa_store_strided_rows(
                                    kv_ptr,
                                    gathered_kv_tok_ptr,
                                    rows,
                                    blk_base,
                                    kv_cols,
                                    TL_KV_DIM,
                                    KV_SPEC,
                                    valid,
                                    True,
                                )
                            if ROPE_SPEC is None:
                                tl.store(
                                    gathered_rope_tok_ptr
                                    + sparse_positions[:, None] * TL_ROPE_DIM
                                    + rope_cols[None, :],
                                    _sfa_load_cache(
                                        key_rope_ptr,
                                        rows,
                                        rope_cols,
                                        TL_ROPE_DIM,
                                        None,
                                        None,
                                        USE_I64_CACHE,
                                    ),
                                )
                            else:
                                _sfa_store_strided_rows(
                                    key_rope_ptr,
                                    gathered_rope_tok_ptr,
                                    rows,
                                    blk_base,
                                    rope_cols,
                                    TL_ROPE_DIM,
                                    ROPE_SPEC,
                                    valid,
                                    True,
                                )
                        else:
                            if KV_SPEC is None:
                                tl.store(
                                    gathered_kv_tok_ptr
                                    + sparse_positions[:, None] * TL_KV_DIM
                                    + kv_cols[None, :],
                                    _sfa_load_cache(
                                        kv_ptr,
                                        rows,
                                        kv_cols,
                                        TL_KV_DIM,
                                        None,
                                        valid,
                                        USE_I64_CACHE,
                                    ),
                                )
                            else:
                                _sfa_store_strided_rows(
                                    kv_ptr,
                                    gathered_kv_tok_ptr,
                                    rows,
                                    blk_base,
                                    kv_cols,
                                    TL_KV_DIM,
                                    KV_SPEC,
                                    valid,
                                    False,
                                )
                            if ROPE_SPEC is None:
                                tl.store(
                                    gathered_rope_tok_ptr
                                    + sparse_positions[:, None] * TL_ROPE_DIM
                                    + rope_cols[None, :],
                                    _sfa_load_cache(
                                        key_rope_ptr,
                                        rows,
                                        rope_cols,
                                        TL_ROPE_DIM,
                                        None,
                                        valid,
                                        USE_I64_CACHE,
                                    ),
                                )
                            else:
                                _sfa_store_strided_rows(
                                    key_rope_ptr,
                                    gathered_rope_tok_ptr,
                                    rows,
                                    blk_base,
                                    rope_cols,
                                    TL_ROPE_DIM,
                                    ROPE_SPEC,
                                    valid,
                                    False,
                                )
                    else:
                        if num_valid < GATHER_ROWS:
                            fallback_row = tl.max(tl.where(valid, rows, -1), 0)
                            rows = tl.where(valid, rows, tl.maximum(fallback_row, 0))
                        tl.store(
                            gathered_kv_tok_ptr
                            + sparse_positions[:, None] * TL_KV_DIM
                            + kv_cols[None, :],
                            _sfa_load_cache(
                                kv_ptr,
                                rows,
                                kv_cols,
                                TL_KV_DIM,
                                None,
                                None,
                                USE_I64_CACHE,
                            ),
                        )
                        tl.store(
                            gathered_rope_tok_ptr
                            + sparse_positions[:, None] * TL_ROPE_DIM
                            + rope_cols[None, :],
                            _sfa_load_cache(
                                key_rope_ptr,
                                rows,
                                rope_cols,
                                TL_ROPE_DIM,
                                None,
                                None,
                                USE_I64_CACHE,
                            ),
                        )
