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

"""Triton group-list cumsum (per-rank expert token counts -> offsets)."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["num_experts", "stride_in"])
def _group_list_cumsum_kernel(
    group_list_ptr,
    out_ptr,
    num_experts,
    stride_in,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < num_experts
    counts = tl.load(group_list_ptr + offs * stride_in, mask=mask, other=0)
    tl.store(out_ptr + offs, tl.cumsum(counts, axis=0), mask=mask)


def group_list_cumsum(group_list: torch.Tensor) -> torch.Tensor:
    """Prefix-sum the expert token counts in one program."""
    logger.debug("GEMS_ENFLAME GROUP_LIST_CUMSUM")
    num_experts = group_list.numel()
    out = torch.empty(
        group_list.shape, dtype=group_list.dtype, device=group_list.device
    )
    if num_experts == 0:
        return out
    block = triton.next_power_of_2(num_experts)
    # Strided/broadcast views are read through their element stride; the
    # result is always contiguous.
    stride_in = group_list.stride(0)
    # Single warp: wide tl.cumsum with num_warps > 1 miscompiles on this backend.
    _group_list_cumsum_kernel[(1,)](
        group_list, out, num_experts, stride_in, BLOCK=block, num_warps=1
    )
    return out
