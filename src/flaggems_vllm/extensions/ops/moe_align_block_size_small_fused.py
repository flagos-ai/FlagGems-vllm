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

"""Fused single-kernel MoE alignment for very small routing tables."""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.extensions import register_extension

logger = logging.getLogger(__name__)


@triton.jit
def _moe_align_block_size_small_fused_kernel(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    numel_sorted_token_ids,
    numel_expert_ids,
    NUM_ROUTES: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_EXPERT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_PADDED: tl.constexpr,
    BLOCK_EID: tl.constexpr,
    BLOCK_BLOCKS_PER_EXPERT: tl.constexpr,
):
    """Single-CTA fusion of histogram, prefix sum and scatter for small routes."""
    r = tl.arange(0, BLOCK_ROUTES)
    route_mask = r < NUM_ROUTES
    ids = tl.load(topk_ids_ptr + r, mask=route_mask, other=-1).to(tl.int32)
    valid_route = route_mask & (ids >= 0) & (ids < NUM_EXPERTS)

    e = tl.arange(0, BLOCK_EXPERT)
    expert_mask = e < NUM_EXPERTS
    eq = (ids[None, :] == e[:, None]) & valid_route[None, :] & expert_mask[:, None]
    counts = tl.sum(eq.to(tl.int32), axis=1)
    aligned = tl.cdiv(counts, BLOCK_SIZE_M) * BLOCK_SIZE_M
    starts = tl.cumsum(aligned, axis=0) - aligned
    total = tl.sum(aligned, axis=0)
    tl.store(num_tokens_post_pad_ptr, total)

    p = tl.arange(0, BLOCK_PADDED)
    tl.store(
        sorted_token_ids_ptr + p,
        tl.full((BLOCK_PADDED,), NUM_ROUTES, dtype=tl.int32),
        mask=p < numel_sorted_token_ids,
    )
    q = tl.arange(0, BLOCK_EID)
    tl.store(
        expert_ids_ptr + q,
        tl.full((BLOCK_EID,), -1, dtype=tl.int32),
        mask=q < numel_expert_ids,
    )

    nblocks = aligned // BLOCK_SIZE_M
    block_starts = tl.cumsum(nblocks, axis=0) - nblocks
    b = tl.arange(0, BLOCK_BLOCKS_PER_EXPERT)
    block_pos = block_starts[:, None] + b[None, :]
    block_mask = b[None, :] < nblocks[:, None]
    tl.store(
        expert_ids_ptr + block_pos,
        tl.broadcast_to(e[:, None], (BLOCK_EXPERT, BLOCK_BLOCKS_PER_EXPERT)),
        mask=block_mask,
    )

    same = (
        (ids[:, None] == ids[None, :])
        & (r[None, :] < r[:, None])
        & valid_route[:, None]
        & valid_route[None, :]
    )
    rank = tl.sum(same.to(tl.int32), axis=1)
    starts_r = tl.sum(
        tl.where(
            e[None, :] == ids[:, None],
            starts[None, :],
            tl.zeros((BLOCK_ROUTES, BLOCK_EXPERT), dtype=tl.int32),
        ),
        axis=1,
    )
    pos = starts_r + rank
    tl.store(sorted_token_ids_ptr + pos, r, mask=valid_route)


@register_extension("moe_align_block_size_small_fused")
def moe_align_block_size_small_fused(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    expert_map: Optional[torch.Tensor] = None,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    """Fused single-kernel alignment for very small MoE routing tables.

    Intended for small decode batches (<=64 routes, <=64 experts, block 16).
    Invalid route ids (-1 or out of range) are skipped like the grouped helper.
    """
    logger.debug("GEMS MOE_ALIGN_BLOCK_SIZE_SMALL_FUSED")
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    num_routes = topk_ids.numel()
    max_num_tokens_padded = num_routes + num_experts * (block_size - 1)
    if num_routes < num_experts:
        max_num_tokens_padded = min(num_routes * block_size, max_num_tokens_padded)
    sorted_token_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    numel_expert_ids = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (numel_expert_ids,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    max_blocks_per_expert = triton.cdiv(num_routes, block_size)
    _moe_align_block_size_small_fused_kernel[(1,)](
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        sorted_token_ids.numel(),
        expert_ids.numel(),
        NUM_ROUTES=num_routes,
        BLOCK_ROUTES=triton.next_power_of_2(num_routes),
        NUM_EXPERTS=num_experts,
        BLOCK_EXPERT=triton.next_power_of_2(num_experts),
        BLOCK_SIZE_M=block_size,
        BLOCK_PADDED=triton.next_power_of_2(sorted_token_ids.numel()),
        BLOCK_EID=triton.next_power_of_2(expert_ids.numel()),
        BLOCK_BLOCKS_PER_EXPERT=triton.next_power_of_2(max_blocks_per_expert),
    )
    if expert_map is not None:
        expert_ids = expert_map[expert_ids]
    return sorted_token_ids, expert_ids, num_tokens_post_pad
