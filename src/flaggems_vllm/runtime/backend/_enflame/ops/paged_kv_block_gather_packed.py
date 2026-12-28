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

"""Gather a packed token window of BF16 keys from a paged KV cache."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_BLOCK_SIZE = 64
_HEAD_DIM = 128
_PREFIX_MAX = 2**31 - 1


@triton.jit
def _gather_packed_bf16(
    cache,
    table,
    prefix,
    output,
    num_tokens,
    output_rows,
    start,
    requests,
    table_width,
    num_pages,
    table_stride,
    cache_page_stride,
    cache_row_stride,
    SEARCH_STEPS: tl.constexpr,
    TILE: tl.constexpr,
):
    out_index = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    packed = out_index + start
    active = out_index < num_tokens
    lo = tl.full((TILE,), 0, tl.int32)
    hi = tl.full((TILE,), requests, tl.int32)
    for _ in tl.static_range(SEARCH_STEPS):
        mid = lo + (hi - lo) // 2
        addressable = active & (mid < requests)
        end = tl.load(prefix + mid.to(tl.int64) + 1, addressable, other=0)
        advance = addressable & (packed >= end)
        lo = tl.where(advance, mid + 1, lo)
        hi = tl.where(advance, hi, mid)

    request = lo.to(tl.int64)
    has_request = active & (request < requests)
    first = tl.load(prefix + request, has_request, other=0)
    pos = packed - first
    logical_block = pos // 64
    in_table = has_request & (pos >= 0) & (logical_block < table_width)
    physical = tl.load(
        table + request * table_stride + logical_block, in_table, other=-1
    ).to(tl.int64)
    valid = in_table & (physical >= 0) & (physical < num_pages)
    physical = tl.where(valid, physical, 0)
    feature = tl.arange(0, 128)
    cache_offset = physical * cache_page_stride + (pos % 64) * cache_row_stride
    keys = tl.load(
        cache + cache_offset[:, None] + feature[None, :], valid[:, None], other=0
    )
    tl.store(
        output + out_index[:, None] * 128 + feature[None, :],
        keys,
        out_index[:, None] < output_rows,
    )


def paged_kv_block_gather_packed(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    num_tokens: int,
    *,
    start: int = 0,
    pad_to_block: bool = False,
) -> torch.Tensor:
    """Gather a packed BF16 token window from a paged KV cache."""
    logger.debug("GEMS_ENFLAME PAGED_KV_BLOCK_GATHER_PACKED")
    if (
        cache.dtype != torch.bfloat16
        or cache.layout != torch.strided
        or cache.shape[1:]
        not in ((_BLOCK_SIZE, _HEAD_DIM), (_BLOCK_SIZE, 1, _HEAD_DIM))
        or cache.stride(-1) != 1
    ):
        raise ValueError("cache must be BF16[pages,64,128] or BF16[pages,64,1,128]")
    if (
        block_table.ndim != 2
        or block_table.dtype != torch.int32
        or block_table.layout != torch.strided
        or block_table.stride(1) != 1
    ):
        raise ValueError(
            "block_table must be int32[requests,blocks] with unit column stride"
        )
    requests, table_width = block_table.shape
    if (
        cu_seq_lens.shape != (requests + 1,)
        or cu_seq_lens.dtype != torch.int32
        or not cu_seq_lens.is_contiguous()
    ):
        raise ValueError("cu_seq_lens must be contiguous int32[requests+1]")
    if block_table.device != cache.device or cu_seq_lens.device != cache.device:
        raise ValueError("cache, block_table and cu_seq_lens must use the same device")
    if (
        type(start) is not int
        or type(num_tokens) is not int
        or not 0 <= start <= _PREFIX_MAX
        or not 0 <= num_tokens <= _PREFIX_MAX - start
    ):
        raise ValueError("start and num_tokens must define a nonnegative int32 range")
    if type(pad_to_block) is not bool:
        raise ValueError("pad_to_block must be a Python bool")
    if requests >= _PREFIX_MAX:
        raise ValueError("too many requests for int32 prefix metadata")

    output_rows = (
        triton.cdiv(num_tokens, _BLOCK_SIZE) * _BLOCK_SIZE
        if pad_to_block
        else num_tokens
    )
    if output_rows == 0:
        return torch.empty((0, _HEAD_DIM), dtype=torch.bfloat16, device=cache.device)
    if not requests or not table_width or not cache.shape[0]:
        return torch.zeros(
            (output_rows, _HEAD_DIM), dtype=torch.bfloat16, device=cache.device
        )

    output = torch.empty(
        (output_rows, _HEAD_DIM), dtype=torch.bfloat16, device=cache.device
    )
    tile = 8
    with torch_device_fn.device(cache.device):
        _gather_packed_bf16[(triton.cdiv(output_rows, tile),)](
            cache,
            block_table,
            cu_seq_lens,
            output,
            num_tokens,
            output_rows,
            start,
            requests,
            table_width,
            cache.shape[0],
            block_table.stride(0),
            cache.stride(0),
            cache.stride(1),
            requests.bit_length(),
            tile,
            num_warps=4,
        )
    return output


__all__ = ["paged_kv_block_gather_packed"]
