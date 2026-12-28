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

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.models.common.ops import moe_align_block_size_small_fused


# Modified from: https://github.com/vllm-project/vllm/blob/main/tests/kernels/moe/test_moe_align_block_size.py
def torch_moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Golden torch implementation of moe_align_block_size.

    This function aligns the token distribution across experts to be compatible
    with block size for matrix multiplication by sorting tokens by expert and
    padding to block boundaries.
    """
    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)

    # if topk_ids.numel() < num_experts:
    #     max_num_tokens_padded = topk_ids.numel() * block_size

    flattened_token_indices = torch.arange(
        topk_ids.numel(), device=topk_ids.device, dtype=torch.int32
    )
    flattened_expert_ids = topk_ids.flatten()
    sorted_expert_ids, sort_indices = torch.sort(flattened_expert_ids, stable=True)
    sorted_token_indices = flattened_token_indices[sort_indices]

    expert_token_counts = torch.zeros(
        num_experts, dtype=torch.int64, device=topk_ids.device
    )
    for expert_id in range(num_experts):
        mask = sorted_expert_ids == expert_id
        expert_token_counts[expert_id] = mask.sum()

    expert_padded_counts = torch.zeros(
        num_experts, dtype=torch.int64, device=topk_ids.device
    )
    for expert_id in range(num_experts):
        original_count = expert_token_counts[expert_id]
        if expert_map is not None and expert_map[expert_id] == -1:
            continue
        if original_count > 0:
            expert_padded_counts[expert_id] = (
                (original_count + block_size - 1) // block_size
            ) * block_size

    in_sorted_token_ids = torch.full(
        (max_num_tokens_padded,),
        topk_ids.numel(),
        dtype=torch.int32,
        device=topk_ids.device,
    )

    # max_num_blocks = (max_num_tokens_padded + block_size - 1) // block_size
    max_num_blocks = max_num_tokens_padded // block_size
    expert_ids = torch.full(
        (max_num_blocks,), -1, dtype=torch.int32, device=topk_ids.device
    )

    current_pos = 0
    current_block = 0
    for expert_id in range(num_experts):
        if expert_map is not None and expert_map[expert_id] == -1:
            continue

        expert_mask = sorted_expert_ids == expert_id
        expert_tokens = sorted_token_indices[expert_mask]
        num_expert_tokens = expert_tokens.shape[0]

        if num_expert_tokens > 0:
            in_sorted_token_ids[current_pos : current_pos + num_expert_tokens] = (
                expert_tokens
            )

            expert_blocks_needed = expert_padded_counts[expert_id] // block_size

            expert_id_new = expert_id
            if expert_map is not None:
                expert_id_new = expert_map[expert_id]
            expert_ids[current_block : current_block + expert_blocks_needed] = (
                expert_id_new
            )

            current_pos += expert_padded_counts[expert_id]
            current_block += expert_blocks_needed

    total_padded_tokens = expert_padded_counts.sum()
    in_num_tokens_post_pad = torch.tensor(
        [total_padded_tokens], dtype=torch.int32, device=topk_ids.device
    )
    sorted_token_ids.copy_(in_sorted_token_ids)
    experts_ids.copy_(expert_ids)
    num_tokens_post_pad.copy_(in_num_tokens_post_pad)

    return in_sorted_token_ids, expert_ids, num_tokens_post_pad


def _synchronize():
    if flaggems_vllm.vendor_name == "ascend":
        torch.npu.synchronize()
    elif flaggems_vllm.vendor_name == "sunrise":
        from flaggems_vllm.runtime import torch_device_fn

        torch_device_fn.synchronize()
    else:
        torch.cuda.synchronize()


@pytest.mark.moe_align_block_size_small_fused
@pytest.mark.parametrize("num_experts", [8, 10, 64])
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 16])
@pytest.mark.parametrize("dist", ["random", "same", "distinct"])
def test_accuracy_moe_align_block_size_small_fused(num_experts, num_tokens, dist):
    device = flaggems_vllm.device
    block_size = 16
    topk = 4
    routes = num_tokens * topk
    if dist == "same":
        topk_ids = torch.full(
            (num_tokens, topk), num_experts - 1, dtype=torch.int32, device=device
        )
    elif dist == "distinct":
        topk_ids = (
            torch.arange(routes, device=device, dtype=torch.int32) % num_experts
        ).view(num_tokens, topk)
    else:
        torch.manual_seed(1234 + num_tokens)
        topk_ids = torch.randint(
            0, num_experts, (num_tokens, topk), dtype=torch.int32, device=device
        )

    actual_sorted, actual_expert, actual_num = moe_align_block_size_small_fused(
        topk_ids, num_experts, block_size
    )
    # The torch reference requires the untightened buffer size.
    ref_max = routes + num_experts * (block_size - 1)
    ref_sorted = torch.empty(ref_max, dtype=torch.int32, device=device)
    ref_expert = torch.empty(ref_max // block_size, dtype=torch.int32, device=device)
    ref_num = torch.empty(1, dtype=torch.int32, device=device)
    torch_moe_align_block_size(
        topk_ids.clone(), num_experts, block_size, ref_sorted, ref_expert, ref_num
    )
    _synchronize()
    num_tokens_post_pad = actual_num.item()
    assert num_tokens_post_pad == ref_num.item()
    num_blocks = num_tokens_post_pad // block_size
    torch.testing.assert_close(
        actual_sorted[:num_tokens_post_pad], ref_sorted[:num_tokens_post_pad]
    )
    torch.testing.assert_close(actual_expert[:num_blocks], ref_expert[:num_blocks])


@pytest.mark.moe_align_block_size_small_fused
def test_moe_align_block_size_small_fused_invalid_routes():
    device = flaggems_vllm.device
    topk_ids = torch.tensor(
        [[2, -1, 0, 64], [2, 2, 3, -1]], dtype=torch.int32, device=device
    )
    sorted_ids, expert_ids, num_tokens_post_pad = moe_align_block_size_small_fused(
        topk_ids, 64, 16
    )
    _synchronize()
    num_tokens = num_tokens_post_pad.item()
    blocks = expert_ids[: num_tokens // 16].tolist()
    assert blocks == [0, 2, 3]
    valid_tokens = sorted_ids[:num_tokens]
    assert (
        (valid_tokens == topk_ids.numel())
        | ((valid_tokens >= 0) & (valid_tokens < topk_ids.numel()))
    ).all()
    assert sorted(valid_tokens[valid_tokens < topk_ids.numel()].tolist()) == [
        0,
        2,
        4,
        5,
        6,
    ]
