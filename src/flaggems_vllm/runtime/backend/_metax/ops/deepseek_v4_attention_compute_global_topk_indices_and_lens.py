# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.deepseek_v4_attention_compute_global_topk_indices_and_lens import (
    compute_global_topk_indices_and_lens as _generic,
)

logger = logging.getLogger(__name__)


@triton.jit
def _pack_global_indices(
    LOCAL,
    REQUESTS,
    TABLE,
    VALID,
    OUT,
    LENGTHS,
    width,
    input_stride,
    request_stride,
    table_rows,
    table_cols,
    table_stride,
    valid_stride,
    block_size,
    HAS_VALID: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    request = tl.load(REQUESTS + row * request_stride).to(tl.int64)
    active = (request >= 0) & (request < table_rows)
    if HAS_VALID:
        active = active & (tl.load(VALID + row * valid_stride) != 0)
    req = tl.where(active, request, 0)
    lane = tl.arange(0, TILE)
    count = 0
    for start in range(0, width, TILE):
        pos = start + lane
        local = tl.load(LOCAL + row * input_stride + pos, pos < width, other=-1)
        column = local // block_size
        live = active & (local >= 0) & (column < table_cols)
        page = tl.load(
            TABLE + req * table_stride + tl.where(live, column, 0), live, other=-1
        )
        slot = page.to(tl.int64) * block_size + local % block_size
        live = live & (page >= 0) & (slot <= 2147483647)
        inc = live.to(tl.int32)
        # Exclusive ranks preserve order, including repeated indices and tile boundaries.
        rank = count + tl.cumsum(inc, axis=0) - inc
        tl.store(OUT + row * width + rank, slot, live)
        count += tl.sum(inc, axis=0)
    # The tail is disjoint from the compacted prefix, even across warps.
    for start in range(0, width, TILE):
        pos = start + lane
        tl.store(OUT + row * width + pos, -1, (pos >= count) & (pos < width))
    tl.store(LENGTHS + row, count)


def compute_global_topk_indices_and_lens(
    topk_indices,
    token_to_req_indices,
    block_table,
    block_size,
    is_valid_token=None,
    *,
    compact=False,
):
    """Map local top-k positions to global slots.

    The default keeps local column positions. With compact=True on MetaX,
    pack valid slots stably into the first length[t] columns. Drop negative
    indices, invalid requests, missing pages and slots outside the INT32
    range. Fill the remainder and invalid-token rows with -1.
    """
    logger.debug("GEMS_METAX COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS")
    if not compact:
        return _generic(
            topk_indices, token_to_req_indices, block_table, block_size, is_valid_token
        )
    if type(block_size) is not int or not 0 < block_size <= 2147483647:
        raise ValueError("expected a positive INT32 block size")
    if topk_indices.ndim != 2 or block_table.ndim != 2:
        raise ValueError("indices and block table must be matrices")
    rows, width = topk_indices.shape
    if token_to_req_indices.shape != (rows,) or (
        is_valid_token is not None and is_valid_token.shape != (rows,)
    ):
        raise ValueError("expected one request and optional validity flag per token")
    if any(
        t.dtype != torch.int32
        for t in (topk_indices, token_to_req_indices, block_table)
    ):
        raise TypeError("compact indices, requests and block table must be INT32")
    if is_valid_token is not None and is_valid_token.dtype not in (
        torch.bool,
        torch.int32,
    ):
        raise TypeError("expected BOOL or INT32 validity flags")
    tensors = (topk_indices, token_to_req_indices, block_table, is_valid_token)
    if not topk_indices.is_cuda or any(
        t is not None and t.device != topk_indices.device for t in tensors
    ):
        raise ValueError("all tensors must be on one accelerator")
    if topk_indices.stride(1) != 1 or block_table.stride(1) != 1:
        raise ValueError("indices and block table require contiguous columns")
    out = torch.empty((rows, width), device=topk_indices.device, dtype=torch.int32)
    lengths = torch.empty((rows,), device=topk_indices.device, dtype=torch.int32)
    if rows:
        with torch.cuda.device(topk_indices.device):
            _pack_global_indices[(rows,)](
                topk_indices,
                token_to_req_indices,
                block_table,
                is_valid_token,
                out,
                lengths,
                width,
                topk_indices.stride(0),
                token_to_req_indices.stride(0),
                block_table.size(0),
                block_table.size(1),
                block_table.stride(0),
                is_valid_token.stride(0) if is_valid_token is not None else 0,
                block_size,
                is_valid_token is not None,
                min(1024, triton.next_power_of_2(max(32, width))),
                num_warps=4,
            )
    return out, lengths


__all__ = ["compute_global_topk_indices_and_lens"]
