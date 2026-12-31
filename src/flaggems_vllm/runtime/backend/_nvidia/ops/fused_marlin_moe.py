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

"""NVIDIA fused Marlin MoE with optional SM90 W4A16 and FP8 kernels."""

from enum import Enum
from typing import Callable, Optional, Union

import torch

from flaggems_vllm.ops.fused_marlin_moe import (
    QUANT_TYPE_FP4_E2M1,
    QUANT_TYPE_FP8_E4M3,
    QUANT_TYPE_UINT4B8,
    _get_device_info,
    dispatch_fused_marlin_moe,
)


def select_marlin_kernel(device, quant_type_id):
    # Keep Hopper-specific imports (in particular Gluon) off other devices.
    if not _get_device_info(device).has_full_hopper_sm_count:
        return None
    if quant_type_id in (QUANT_TYPE_UINT4B8, QUANT_TYPE_FP4_E2M1):
        from flaggems_vllm.runtime.backend._nvidia.ops.marlin_moe.launcher import (
            run_w4a16_hopper,
        )

        return run_w4a16_hopper
    if quant_type_id == QUANT_TYPE_FP8_E4M3:
        from flaggems_vllm.runtime.backend._nvidia.ops.marlin_moe.fp8_launcher import (
            run_fp8_hopper,
        )

        return run_fp8_hopper
    return None


def fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: Optional[torch.Tensor],
    bias2: Optional[torch.Tensor],
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_type_id: int,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    activation: Optional[Union[str, Enum]] = None,
    activation_func: Optional[Callable] = None,
    moe_sum: Optional[Callable] = None,
    expert_map: Optional[torch.Tensor] = None,
    input_global_scale1: Optional[torch.Tensor] = None,
    input_global_scale2: Optional[torch.Tensor] = None,
    global_scale1: Optional[torch.Tensor] = None,
    global_scale2: Optional[torch.Tensor] = None,
    g_idx1: Optional[torch.Tensor] = None,
    g_idx2: Optional[torch.Tensor] = None,
    sort_indices1: Optional[torch.Tensor] = None,
    sort_indices2: Optional[torch.Tensor] = None,
    w1_zeros: Optional[torch.Tensor] = None,
    w2_zeros: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    intermediate_cache13: Optional[torch.Tensor] = None,
    intermediate_cache2: Optional[torch.Tensor] = None,
    is_k_full: bool = True,
    output: Optional[torch.Tensor] = None,
    input_dtype: Optional[torch.dtype] = None,
    inplace: bool = False,
    clamp_limit: Optional[float] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Use SM90 kernels when available and retain the generic WNA16 paths."""
    return dispatch_fused_marlin_moe(
        hidden_states,
        w1,
        w2,
        bias1,
        bias2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        quant_type_id,
        apply_router_weight_on_input,
        global_num_experts,
        activation,
        activation_func,
        moe_sum,
        expert_map,
        input_global_scale1,
        input_global_scale2,
        global_scale1,
        global_scale2,
        g_idx1,
        g_idx2,
        sort_indices1,
        sort_indices2,
        w1_zeros,
        w2_zeros,
        is_k_full,
        output,
        input_dtype,
        inplace,
        clamp_limit,
        group_size,
        fast_path=select_marlin_kernel(hidden_states.device, quant_type_id),
    )


__all__ = ["fused_marlin_moe"]
