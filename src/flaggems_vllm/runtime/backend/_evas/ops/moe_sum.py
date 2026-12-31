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

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _moe_sum_body(
    input_ptr,
    output_ptr,
    token_idx,
    block_idx,
    topk,
    hidden_size,
    input_stride_token,
    input_stride_topk,
    input_stride_hidden,
    output_stride_token,
    output_stride_hidden,
    BLOCK_SIZE: tl.constexpr,
):
    hidden_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    hidden_mask = hidden_offsets < hidden_size

    accumulator = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    input_base = input_ptr + token_idx * input_stride_token
    for expert_idx in range(topk):
        input_ptrs = (
            input_base
            + expert_idx * input_stride_topk
            + hidden_offsets * input_stride_hidden
        )
        accumulator += tl.load(input_ptrs, mask=hidden_mask, other=0.0)

    output_ptrs = (
        output_ptr
        + token_idx * output_stride_token
        + hidden_offsets * output_stride_hidden
    )
    tl.store(output_ptrs, accumulator, mask=hidden_mask)


@libentry()
@triton.jit
def moe_sum_kernel(
    input_ptr,
    output_ptr,
    num_tokens,
    topk,
    hidden_size,
    input_stride_token,
    input_stride_topk,
    input_stride_hidden,
    output_stride_token,
    output_stride_hidden,
    BLOCK_SIZE: tl.constexpr,
):
    _moe_sum_body(
        input_ptr,
        output_ptr,
        tl.program_id(1),
        tl.program_id(0),
        topk,
        hidden_size,
        input_stride_token,
        input_stride_topk,
        input_stride_hidden,
        output_stride_token,
        output_stride_hidden,
        BLOCK_SIZE,
    )


def moe_sum(input: torch.Tensor, output: torch.Tensor, topk_ids=None, expert_map=None):
    """Reduce the routed Top-K rows into one output row per token."""
    logger.debug("GEMS_EVAS MOE_SUM")
    num_tokens, topk, hidden_size = input.shape
    if num_tokens == 0 or hidden_size == 0:
        return
    block_size = min(512, max(128, triton.next_power_of_2(hidden_size)))
    input_strides = input.stride()
    output_strides = output.stride()
    grid = (triton.cdiv(hidden_size, block_size), num_tokens)
    with torch_device_fn.device(input.device):
        moe_sum_kernel[grid](
            input,
            output,
            num_tokens,
            topk,
            hidden_size,
            input_strides[0],
            input_strides[1],
            input_strides[2],
            output_strides[0],
            output_strides[1],
            BLOCK_SIZE=block_size,
        )
