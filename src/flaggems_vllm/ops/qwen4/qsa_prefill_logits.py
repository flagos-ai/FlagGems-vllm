# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
"""Paged QSA Prefill scoring with caller-owned workspace.

The ABI follows the model's `_prefill_logits` call: scores are unscaled and
only columns below visible_blocks are defined. Request offsets may have a
nonzero base, and query_offset selects a bounded chunk without copying Q/K.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)


@triton.jit
def _qsa_prefill_logits_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    query_offset,
    page_table_width,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
    NUM_CACHE_PAGES: tl.constexpr,
) -> None:
    num_columns = page_table_width * PAGE_SIZE
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    query_base = tl.load(query_start_loc_ptr)
    query_end = query_offset + num_rows
    request_start = tl.maximum(
        tl.load(query_start_loc_ptr + request) - query_base, query_offset
    )
    request_end = tl.minimum(
        tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
    )
    absolute_row_start = request_start + tl.program_id(1) * TILE_R
    if absolute_row_start >= request_end:
        return

    lanes = tl.arange(0, TILE_R)
    absolute_rows = absolute_row_start + lanes
    rows = absolute_rows - query_offset
    valid_rows = absolute_rows < request_end
    visible = tl.load(
        visible_blocks_ptr + absolute_rows,
        mask=valid_rows,
        other=0,
    )
    tl.device_assert(
        (~valid_rows) | ((visible >= 0) & (visible <= stride_logits_row)),
        "QSA visible prefix exceeds logits workspace width",
    )
    max_visible = tl.max(visible, axis=0)
    k_tile_start = tl.program_id(2) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
    q_row_offsets = m // NUM_HEADS_PADDED
    q_rows = absolute_row_start + q_row_offsets
    heads = m % NUM_HEADS_PADDED
    query = tl.load(
        q_ptr
        + q_rows[None, :] * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None],
        mask=(heads[None, :] < NUM_HEADS)
        & (absolute_row_start + q_row_offsets[None, :] < request_end)
        & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        tl.device_assert(
            (~live) | ((physical_page >= 0) & (physical_page < NUM_CACHE_PAGES)),
            "QSA visible page mapping is invalid",
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        # With an fp8 cache, SM90 lowers this dot to reduced-precision wgmma
        # accumulation; SM100 tcgen05 accumulates in fp32. The SM90 error
        # (~1e-4 relative) is far below the e4m3 quantization noise floor.
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
        score = tl.sum(tl.maximum(scores, 0.0), axis=2)
        store_mask = (
            valid_rows[None, :]
            & (columns[:, None] < visible[None, :])
            & (columns[:, None] < num_columns)
        )
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=store_mask,
        )


def qsa_prefill_logits(
    q,
    k_cache,
    page_table,
    query_start_loc,
    visible_blocks,
    logits_workspace,
    max_query_len,
    logits_width,
    query_offset,
    num_queries,
):
    """Return a workspace view containing raw sum_h(max(q_h dot k, 0)).

    The caller owns the workspace and consumes only each row's visible prefix.
    Visible prefixes must fit logits_width and contain valid page mappings,
    as in the model caller. Padding beyond those prefixes is never read.
    No logits allocation, normalization, TopK, or host metadata synchronization
    is performed. Outputs outside the visible prefix retain their prior values.
    Triton debug assertions check the device-metadata preconditions.
    """
    logger.debug("GEMS QSA_PREFILL_LOGITS")
    tensors = (
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits_workspace,
    )
    if q.device.type in ("cpu", "meta") or any(t.device != q.device for t in tensors):
        raise ValueError("QSA Prefill tensors must share an accelerator device")
    if q.ndim != 3 or q.dtype != torch.bfloat16 or q.shape[1:] != (4, 128):
        raise ValueError("QSA Prefill requires BF16 query [rows,4,128]")
    if k_cache.ndim != 4 or k_cache.shape[2:] != (1, 128) or k_cache.dtype != q.dtype:
        raise ValueError("QSA Prefill requires BF16 cache [pages,page_size,1,128]")
    if page_table.ndim != 2 or page_table.dtype != torch.int32:
        raise ValueError("QSA Prefill page table must be rank-2 int32")
    if (
        query_start_loc.shape != (page_table.shape[0] + 1,)
        or query_start_loc.dtype != torch.int32
    ):
        raise ValueError("QSA Prefill query offsets must be int32 [requests+1]")
    if visible_blocks.shape != (q.shape[0],) or visible_blocks.dtype != torch.int32:
        raise ValueError("QSA Prefill visible lengths must be int32 [rows]")
    if not all(t.stride(-1) == 1 for t in tensors[:-1]):
        raise ValueError("QSA Prefill requires contiguous feature/metadata axes")
    if not (0 <= query_offset <= query_offset + num_queries <= q.shape[0]):
        raise ValueError("QSA Prefill query chunk is out of bounds")
    if not all(k_cache.shape[:2]) or not all(page_table.shape):
        raise ValueError("QSA Prefill cache and page table must be nonempty")
    if not 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]:
        raise ValueError("QSA Prefill logits width exceeds page-table capacity")
    if max_query_len <= 0 and num_queries:
        raise ValueError("QSA Prefill max query length must be positive")
    if (
        logits_workspace.dtype != torch.float32
        or not logits_workspace.is_contiguous()
        or logits_workspace.numel() < num_queries * logits_width
    ):
        raise ValueError("QSA Prefill requires sufficient contiguous FP32 workspace")
    if any(
        t.untyped_storage().data_ptr() == logits_workspace.untyped_storage().data_ptr()
        for t in tensors[:-1]
        if t.numel()
    ):
        raise ValueError("QSA Prefill workspace must not alias its inputs")
    logits = logits_workspace.view(-1)[: num_queries * logits_width].view(
        num_queries, logits_width
    )
    if not num_queries:
        return logits
    # A direct model-kernel port with fixed backend schedules; no NVIDIA
    # autotuning change is made by the MetaX launch specialization.
    config = runtime.get_heuristic_config("qsa_prefill_logits")
    tile_r, stages, warps = config["LAUNCH_CONFIG"]({}) if config else (64, 2, 4)
    block_n, k_tiles = 64, 16
    _qsa_prefill_logits_kernel[
        (
            page_table.shape[0],
            triton.cdiv(min(num_queries, max_query_len), tile_r),
            triton.cdiv(logits_width, block_n * k_tiles),
        )
    ](
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        page_table.stride(0),
        logits.stride(0),
        num_queries,
        query_offset,
        page_table.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        NUM_HEADS=4,
        HEAD_DIM=128,
        TILE_R=tile_r,
        BLOCK_N=block_n,
        K_TILES=k_tiles,
        STAGES=stages,
        NUM_CACHE_PAGES=k_cache.shape[0],
        num_warps=warps,
    )
    return logits
