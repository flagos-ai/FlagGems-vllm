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
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

import flaggems_vllm.utils.triton_lang_extension as ext
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def compute_global_topk_indices_and_lens_kernel(
    global_indices_ptr,
    global_stride,
    lens_ptr,
    local_indices_ptr,
    local_stride,
    topk,
    token_to_req_indices_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    is_valid_token_ptr,
    BLOCK: tl.constexpr,
):
    token_idx = ext.program_id(0)
    is_valid_token = tl.load(is_valid_token_ptr + token_idx)
    req_idx = tl.load(token_to_req_indices_ptr + token_idx)
    count = tl.zeros((), dtype=tl.int32)

    for start in range(0, topk, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < topk
        local_idx = tl.load(
            local_indices_ptr + token_idx * local_stride + offs,
            mask=mask,
            other=-1,
        )
        valid = mask & (local_idx >= 0)
        block_idx = local_idx // block_size
        block_off = local_idx - block_idx * block_size
        block_no = tl.load(
            block_table_ptr + req_idx * block_table_stride + block_idx,
            mask=valid,
            other=0,
        )
        slot = block_no * block_size + block_off
        slot = tl.where(local_idx >= 0, slot, -1)
        tl.store(
            global_indices_ptr + token_idx * global_stride + offs,
            slot,
            mask=mask,
        )
        count += tl.sum((local_idx >= 0).to(tl.int32), axis=0)

    is_valid = (is_valid_token.to(tl.int32) != 0).to(tl.int32)
    tl.store(lens_ptr + token_idx, count * is_valid)


def compute_global_topk_indices_and_lens(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_EVAS COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS")
    if topk_indices.device.type != "lpu":
        raise RuntimeError("compute_global_topk_indices_and_lens requires LPU tensors")
    if topk_indices.ndim != 2:
        raise ValueError("topk_indices must have shape [num_tokens, topk]")
    if token_to_req_indices.ndim != 1:
        raise ValueError("token_to_req_indices must have shape [num_tokens]")
    if block_table.ndim != 2:
        raise ValueError("block_table must have shape [num_requests, max_blocks]")

    num_tokens, topk = topk_indices.shape
    if token_to_req_indices.shape[0] != num_tokens:
        raise ValueError("token_to_req_indices must have one entry per token")
    if is_valid_token is None:
        is_valid_token = torch.ones(
            (num_tokens,), device=topk_indices.device, dtype=torch.int32
        )
    elif is_valid_token.shape != (num_tokens,):
        raise ValueError("is_valid_token must have one entry per token")

    global_indices = torch.empty(
        topk_indices.shape,
        dtype=torch.int32,
        device=topk_indices.device,
    )
    lens = torch.empty(
        (num_tokens,),
        dtype=torch.int32,
        device=topk_indices.device,
    )
    if num_tokens == 0:
        return global_indices, lens

    topk_work = topk_indices.contiguous()
    req_work = token_to_req_indices.contiguous()
    valid_work = is_valid_token.contiguous()
    bt_work = block_table.contiguous()

    with torch_device_fn.device(topk_indices.device):
        compute_global_topk_indices_and_lens_kernel[(num_tokens,)](
            global_indices,
            global_indices.stride(0),
            lens,
            topk_work,
            topk_work.stride(0),
            topk,
            req_work,
            bt_work,
            bt_work.stride(0),
            block_size,
            valid_work,
            BLOCK=1024,
        )
    return global_indices, lens
