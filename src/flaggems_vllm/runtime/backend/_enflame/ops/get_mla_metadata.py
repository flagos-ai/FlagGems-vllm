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

"""FlashMLA-compatible decode tile scheduler metadata.

Computes the split-KV tile scheduler metadata used by
``flash_mla_with_kvcache`` from the per-request KV lengths.  The output
layout follows FlashMLA:

* ``tile_scheduler_metadata``: ``(num_sm_parts, 8)`` int32, each row is
  ``[begin_idx, begin_block_idx, end_idx, end_block_idx,
  begin_n_split_idx, 0, 0, 0]`` where ``begin_idx``/``end_idx`` are batch
  request indices (inclusive), ``begin_block_idx``/``end_block_idx`` are
  KV-block indices (inclusive/exclusive) and ``begin_n_split_idx`` is the
  starting split index of the first request in the partition;
* ``num_splits``: ``(batch_size + 1,)`` int32, cumulative split counts.

The scheduling algorithm mirrors ``get_mla_metadata_kernel`` in FlashMLA
(block size 64, fixed per-request overhead of 5 blocks).
"""

import logging
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_BLOCK_SIZE_M = 64
_BLOCK_SIZE_N = 64
_FIXED_OVERHEAD_NUM_BLOCKS = 5
_METADATA_COLS = 8


@triton.jit
def _get_mla_metadata_kernel(
    cache_seqlens_ptr,
    tile_scheduler_metadata_ptr,
    num_splits_ptr,
    batch_size,
    num_sm_parts,
    USE_TOPK: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FIXED_OVERHEAD: tl.constexpr,
):
    total_num_blocks = 0
    for b in range(batch_size):
        if USE_TOPK:
            cur_s_k = TOPK
        else:
            cur_s_k = tl.load(cache_seqlens_ptr + b)
        last_token_idx = tl.maximum(cur_s_k - 1, 0)
        last_block_idx = last_token_idx // BLOCK_N
        num_blocks = last_block_idx + 1
        total_num_blocks += num_blocks + FIXED_OVERHEAD

    payload = (total_num_blocks + num_sm_parts - 1) // num_sm_parts + FIXED_OVERHEAD

    now_idx = 0
    now_block = 0
    now_split = 0
    cum_num_splits = 0
    tl.store(num_splits_ptr, cum_num_splits)

    for part in range(num_sm_parts):
        begin_idx = now_idx
        begin_block = now_block
        begin_split = now_split
        remain_payload = payload
        going = now_idx < batch_size
        while going:
            if USE_TOPK:
                cur_s_k = TOPK
            else:
                cur_s_k = tl.load(cache_seqlens_ptr + now_idx)
            last_token_idx = tl.maximum(cur_s_k - 1, 0)
            last_block_idx = last_token_idx // BLOCK_N
            num_blocks = last_block_idx + 1
            now_remain_blocks = num_blocks - now_block
            if remain_payload >= now_remain_blocks + FIXED_OVERHEAD:
                cum_num_splits += now_split + 1
                tl.store(num_splits_ptr + now_idx + 1, cum_num_splits)
                remain_payload -= now_remain_blocks + FIXED_OVERHEAD
                now_idx += 1
                now_block = 0
                now_split = 0
                going = now_idx < batch_size
            else:
                if remain_payload - FIXED_OVERHEAD > 0:
                    now_block += remain_payload - FIXED_OVERHEAD
                    now_split += 1
                    remain_payload = 0
                going = False

        if now_block > 0:
            end_idx = now_idx
            end_block = now_block
        else:
            end_idx = now_idx - 1
            if now_idx >= 1:
                if USE_TOPK:
                    prev_s_k = TOPK
                else:
                    prev_s_k = tl.load(cache_seqlens_ptr + now_idx - 1)
                if prev_s_k == 0:
                    end_block = 0
                else:
                    prev_last_block = tl.maximum(prev_s_k - 1, 0) // BLOCK_N
                    end_block = prev_last_block + 1
            else:
                end_block = 0

        base = tile_scheduler_metadata_ptr + part * 8
        tl.store(base + 0, begin_idx)
        tl.store(base + 1, begin_block)
        tl.store(base + 2, end_idx)
        tl.store(base + 3, end_block)
        tl.store(base + 4, begin_split)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _get_sm_count(device: torch.device) -> int:
    try:
        props = torch_device_fn.get_device_properties(device)
        count = getattr(props, "multi_processor_count", None)
        if count is None:
            count = getattr(props, "multiProcessorCount", 1)
        return max(int(count), 1)
    except Exception:
        return 1


def _resolve_num_sm_parts(
    num_heads_per_head_k: int,
    num_heads_k: int,
    num_heads_q: Optional[int],
    is_fp8_kvcache: bool,
    topk: Optional[int],
    sm_count: int,
) -> int:
    if num_heads_per_head_k <= 0 or num_heads_k <= 0:
        raise ValueError("num_heads_per_head_k and num_heads_k must be positive")
    if topk is not None:
        if not is_fp8_kvcache:
            raise NotImplementedError("sparse BF16 MLA metadata is not supported")
        if num_heads_q is None:
            raise ValueError("num_heads_q is required when topk is provided")
        if num_heads_q % num_heads_k != 0:
            raise ValueError("num_heads_q must be divisible by num_heads_k")
        s_q = num_heads_per_head_k * num_heads_k // num_heads_q
        head_blocks = _ceil_div(num_heads_q // num_heads_k, 2 * _BLOCK_SIZE_M)
        return max((sm_count // 2) // num_heads_k // max(head_blocks * s_q, 1), 1)
    if is_fp8_kvcache:
        raise NotImplementedError("dense FP8 MLA metadata is not supported")
    return max(
        sm_count // num_heads_k // _ceil_div(num_heads_per_head_k, _BLOCK_SIZE_M),
        1,
    )


def get_mla_metadata(
    cache_seqlens: torch.Tensor,
    num_heads_per_head_k: Optional[int] = None,
    num_heads_k: int = 1,
    num_heads_q: Optional[int] = None,
    is_fp8_kvcache: bool = False,
    topk: Optional[int] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build FlashMLA tile scheduler metadata from ``cache_seqlens``.

    ``cache_seqlens`` is a 1-D contiguous int32 tensor of per-request KV
    lengths.  Returns ``(tile_scheduler_metadata, num_splits)`` int32 tensors
    on the same device, shaped ``(num_sm_parts, 8)`` and ``(batch_size + 1,)``.
    """
    logger.debug("GEMS_ENFLAME GET_MLA_METADATA")
    if num_heads_per_head_k is None and "num_q_tokens_per_head_k" in kwargs:
        num_heads_per_head_k = kwargs.pop("num_q_tokens_per_head_k")
    if kwargs:
        raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
    if num_heads_per_head_k is None:
        raise TypeError("num_heads_per_head_k is required")

    if cache_seqlens.dim() != 1:
        raise ValueError("cache_seqlens must be a 1-D tensor")
    if cache_seqlens.dtype != torch.int32:
        raise ValueError("cache_seqlens must have dtype torch.int32")
    if not cache_seqlens.is_contiguous():
        raise ValueError("cache_seqlens must be contiguous")

    device = cache_seqlens.device
    batch_size = cache_seqlens.numel()
    num_sm_parts = _resolve_num_sm_parts(
        int(num_heads_per_head_k),
        int(num_heads_k),
        num_heads_q,
        bool(is_fp8_kvcache),
        topk,
        _get_sm_count(device),
    )
    tile_scheduler_metadata = torch.zeros(
        (num_sm_parts, _METADATA_COLS), dtype=torch.int32, device=device
    )
    num_splits = torch.zeros((batch_size + 1,), dtype=torch.int32, device=device)
    if batch_size == 0:
        return tile_scheduler_metadata, num_splits

    use_topk = topk is not None
    topk_val = int(topk) if use_topk else -1
    with torch_device_fn.device(device):
        _get_mla_metadata_kernel[(1,)](
            cache_seqlens,
            tile_scheduler_metadata,
            num_splits,
            batch_size,
            num_sm_parts,
            USE_TOPK=use_topk,
            TOPK=topk_val,
            BLOCK_N=_BLOCK_SIZE_N,
            FIXED_OVERHEAD=_FIXED_OVERHEAD_NUM_BLOCKS,
            num_warps=1,
            num_stages=1,
        )
    return tile_scheduler_metadata, num_splits
