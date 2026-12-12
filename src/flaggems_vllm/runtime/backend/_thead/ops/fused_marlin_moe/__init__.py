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

"""T-Head PPU specialization for quantized fused Marlin MoE."""

from enum import Enum
from functools import lru_cache
from typing import Callable, Optional, Tuple, Union

import torch
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

from flaggems_vllm.ops.fused_marlin_moe import (
    QUANT_TYPE_FP4_E2M1,
    QUANT_TYPE_FP8_E4M3,
    QUANT_TYPE_UINT4B8,
    QUANT_TYPE_UINT8B128,
)
from flaggems_vllm.ops.fused_marlin_moe import (
    fused_marlin_moe as generic_fused_marlin_moe,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe.dense import (
    DENSE_WORKSPACE_HEADROOM_BYTES,
    eligible_for_dense,
    run_dense_batches,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe.sparse import (
    MarlinCall,
    QuantizedStage,
    ScaleLayout,
    can_use_fp8_reg_gemv,
    can_use_mxfp4_reg_gemv,
    can_use_mxfp4_simt_bm2,
    run_direct,
    run_fp8_reg_gemv,
    run_grouped,
    run_mxfp4_reg_gemv,
    run_mxfp4_simt_bm2,
    select_sparse_plan,
)
from flaggems_vllm.utils.shape_utils import (
    MarlinMoEShape,
    plan_marlin_token_batch,
    validate_plain_marlin_moe_inputs,
    validate_plain_marlin_moe_options,
)

try:
    import triton.experimental.tle as tle_api
    from triton.experimental.tle import language as tle_async
except ImportError:
    tle_api = tle_async = None


# Host dispatch
_SCALE_CACHE = WeakTensorKeyDictionary()


def validate_inputs(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: Optional[torch.Tensor],
    inplace: bool,
    group_size: int,
    quant_type_id: int,
) -> MarlinMoEShape:
    is_fp8 = quant_type_id == QUANT_TYPE_FP8_E4M3
    is_mxfp4 = quant_type_id == QUANT_TYPE_FP4_E2M1
    is_w4 = is_mxfp4 or quant_type_id == QUANT_TYPE_UINT4B8
    allowed_groups = (-1, 32, 64, 128) if is_fp8 else ((32,) if is_mxfp4 else (128,))
    alignment = 128 if is_w4 else (32 if group_size == -1 else group_size)
    weight_dtypes = (torch.uint8, torch.float8_e4m3fn) if is_fp8 else (torch.uint8,)
    if is_fp8:
        scale_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    elif is_mxfp4:
        try:
            scale_dtypes = (torch.uint8, torch.float8_e8m0fnu)
        except AttributeError:
            scale_dtypes = (torch.uint8,)
    else:
        scale_dtypes = (hidden_states.dtype,)
    return validate_plain_marlin_moe_inputs(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        output,
        inplace=inplace,
        group_size=group_size,
        packing=2 if is_w4 else 1,
        alignment=alignment,
        weight_dtypes=weight_dtypes,
        scale_dtypes=scale_dtypes,
        backend_name="PPU",
        allowed_group_sizes=allowed_groups,
        allow_strided_scales=True,
        require_cuda_device=True,
        reject_requires_grad=True,
    )


def scale_layout(scale: torch.Tensor, is_mxfp4: bool) -> ScaleLayout:
    shape, strides = scale.shape, scale.stride()
    version = scale._version if is_mxfp4 and not scale.is_inference() else None
    if version is not None:
        cached = _SCALE_CACHE.get(scale)
        # Rebinding .data can change shape or strides without bumping the version.
        if cached is not None and cached[:3] == (version, shape, strides):
            return cached[3]

    se, sn, sg = strides
    layout = ScaleLayout(
        (se, sg, sn),
        sum((size - 1) * stride for size, stride in zip(shape, strides)),
    )
    if version is not None:
        _SCALE_CACHE[scale] = (version, shape, strides, layout)
    return layout


def prepare_quantized_weights(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    needs_expert_flags: bool,
    is_mxfp4: bool,
) -> Tuple[QuantizedStage, QuantizedStage]:
    b1 = (w1 if w1.dtype == torch.uint8 else w1.view(torch.uint8)).transpose(1, 2)
    b2 = (w2 if w2.dtype == torch.uint8 else w2.view(torch.uint8)).transpose(1, 2)
    s1 = w1_scale.view(torch.uint8) if is_mxfp4 else w1_scale
    s2 = w2_scale.view(torch.uint8) if is_mxfp4 else w2_scale
    if needs_expert_flags:
        safe1 = torch.empty((w1.size(0),), device=w1.device, dtype=torch.int32)
        safe2 = torch.empty_like(safe1)
    else:
        safe1, safe2 = None, None
    return (
        QuantizedStage(b1, s1, safe1, scale_layout(w1_scale, is_mxfp4)),
        QuantizedStage(b2, s2, safe2, scale_layout(w2_scale, is_mxfp4)),
    )


_PPU_DENSE_GATE_TILE = 256

_PPU_DENSE_DOWN_TILE = 1024

_PPU_DENSE_MAX_WORKSPACE_BYTES = 1 << 30

_PPU_QUANT_TYPES = (
    QUANT_TYPE_UINT4B8,
    QUANT_TYPE_UINT8B128,
    QUANT_TYPE_FP4_E2M1,
    QUANT_TYPE_FP8_E4M3,
)

_VLLM_QUANT_TYPE_FP8_E4M3 = 2814749767172868


@lru_cache(maxsize=16)
def supports_marlin_tle(device: torch.device) -> bool:
    if tle_api is None or tle_async is None:
        return False
    try:
        is_tle_supported = tle_api.is_tle_supported
    except AttributeError:
        return False
    with torch.cuda.device(device):
        try:
            return bool(is_tle_supported(("load", "gpu.alloc", "gpu.local_ptr")))
        except ValueError:
            # Older registries reject unknown primitive names.
            return False


def _run_sparse_call(call: MarlinCall, workspace_limit: int) -> None:
    plan = select_sparse_plan(call, workspace_limit)
    stage1, stage2 = prepare_quantized_weights(
        call.w1,
        call.w2,
        call.w1_scale,
        call.w2_scale,
        needs_expert_flags=plan.is_joint_safety,
        is_mxfp4=call.quant_type_id == QUANT_TYPE_FP4_E2M1,
    )
    if plan.direct:
        run_direct(call, plan, stage1, stage2)
    else:
        run_grouped(call, plan, stage1, stage2)


def _sparse_workspace_bytes(call: MarlinCall, batch: int) -> int:
    _, hidden, intermediate, experts, top_k = call.shape
    routes = batch * top_k
    block_m = 128 if routes >= 64 * experts else 64
    em = routes + min(routes, experts) * (block_m - 1)
    elem_bytes = call.out.element_size()
    # Peak transient memory holds c3, c1, one staged activation matrix, and routes.
    return (
        routes * (hidden + 2 * intermediate) * elem_bytes
        + em * max(hidden, intermediate) * elem_bytes
        + 4 * (em + (experts + 1) * experts + 2 * experts + 4)
    )


def _dispatch_bounded_sparse(call: MarlinCall, workspace_limit: int) -> None:
    headroom = min(2 * DENSE_WORKSPACE_HEADROOM_BYTES, workspace_limit // 4)
    budget = workspace_limit - headroom
    if _sparse_workspace_bytes(call, call.shape.tokens) <= budget:
        _run_sparse_call(call, workspace_limit)
        return
    batch_tokens = plan_marlin_token_batch(
        call.shape.tokens,
        lambda batch: _sparse_workspace_bytes(call, batch),
        budget,
        backend_name="PPU sparse",
    )
    if batch_tokens < call.shape.tokens and call.out is not call.hidden_states:
        distance = abs(call.out.data_ptr() - call.hidden_states.data_ptr())
        if 0 < distance < call.hidden_states.nbytes:
            raise ValueError(
                "output must not partially overlap hidden_states in chunked MoE"
            )
    for start in range(0, call.shape.tokens, batch_tokens):
        end = min(start + batch_tokens, call.shape.tokens)
        sub_shape = MarlinMoEShape(
            end - start,
            call.shape.hidden,
            call.shape.intermediate,
            call.shape.experts,
            call.shape.top_k,
        )
        sub_call = MarlinCall(
            sub_shape,
            call.hidden_states[start:end],
            call.w1,
            call.w2,
            call.w1_scale,
            call.w2_scale,
            call.topk_weights[start:end],
            call.topk_ids[start:end],
            call.out[start:end],
            call.group_size,
            call.quant_type_id,
            call.apply_router_weight_on_input,
            call.compute_type,
        )
        _run_sparse_call(sub_call, workspace_limit)


def dispatch_marlin_call(call: MarlinCall) -> None:
    with torch.cuda.device(call.hidden_states.device):
        if call.quant_type_id == QUANT_TYPE_FP4_E2M1:
            scale_layout(call.w1_scale, True)
            scale_layout(call.w2_scale, True)
        if eligible_for_dense(call):
            # A wider down tile avoids repeated strided reductions for short-N layers.
            if (
                call.quant_type_id == QUANT_TYPE_UINT8B128
                and call.shape.hidden == 4096
                and call.shape.intermediate == 256
            ):
                down_tile = call.shape.hidden
            elif (
                call.quant_type_id == QUANT_TYPE_FP4_E2M1
                and _PPU_DENSE_DOWN_TILE == 1024
                and call.shape.hidden >= 2048
                and call.shape.intermediate == 256
            ):
                down_tile = 2048
            else:
                down_tile = _PPU_DENSE_DOWN_TILE
            run_dense_batches(
                call,
                _PPU_DENSE_GATE_TILE,
                down_tile,
                _PPU_DENSE_MAX_WORKSPACE_BYTES,
            )
        elif can_use_fp8_reg_gemv(call):
            run_fp8_reg_gemv(call)
        elif can_use_mxfp4_reg_gemv(call):
            run_mxfp4_reg_gemv(call)
        elif can_use_mxfp4_simt_bm2(call):
            run_mxfp4_simt_bm2(call)
        else:
            _dispatch_bounded_sparse(call, _PPU_DENSE_MAX_WORKSPACE_BYTES)


def run_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    apply_router_weight_on_input: bool = False,
    inplace: bool = False,
    output: Optional[torch.Tensor] = None,
    group_size: int = 128,
    quant_type_id: int = QUANT_TYPE_UINT4B8,
) -> torch.Tensor:
    """Forward SwiGLU MoE with output-major quantized weights.

    All weights and scales are read directly on every invocation. MXFP4
    E8M0 scales are decoded on every invocation without a persistent copy.
    Expert IDs must be in [0, E); expert parallel maps are not supported.
    """
    shape = validate_inputs(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        output,
        inplace,
        group_size,
        quant_type_id,
    )
    if not supports_marlin_tle(hidden_states.device):
        raise NotImplementedError(
            "PPU fused Marlin MoE requires TLE load, gpu.alloc and gpu.local_ptr"
        )
    out = hidden_states if inplace else output
    if out is None:
        out = torch.empty_like(hidden_states)
    if shape.tokens == 0:
        return out
    compute_type = tl.float16 if hidden_states.dtype == torch.float16 else tl.bfloat16
    call = MarlinCall(
        shape,
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        out,
        group_size,
        quant_type_id,
        apply_router_weight_on_input,
        compute_type,
    )
    dispatch_marlin_call(call)
    return out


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
    """PPU override for INT4, MXFP4, INT8 and FP8 fused Marlin MoE."""
    if quant_type_id == _VLLM_QUANT_TYPE_FP8_E4M3:
        quant_type_id = QUANT_TYPE_FP8_E4M3
    if quant_type_id not in _PPU_QUANT_TYPES:
        return generic_fused_marlin_moe(**locals())
    validate_plain_marlin_moe_options(
        "PPU",
        w1,
        global_num_experts=global_num_experts,
        activation=activation,
        input_dtype=input_dtype,
        is_k_full=is_k_full,
        inplace=inplace,
        output=output,
        act_order_tensors=(g_idx1, g_idx2, sort_indices1, sort_indices2),
        unsupported_options=(
            bias1,
            bias2,
            activation_func,
            moe_sum,
            expert_map,
            input_global_scale1,
            input_global_scale2,
            global_scale1,
            global_scale2,
            w1_zeros,
            w2_zeros,
            workspace,
            intermediate_cache13,
            intermediate_cache2,
            clamp_limit,
        ),
    )
    return run_marlin_moe(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        apply_router_weight_on_input=apply_router_weight_on_input,
        inplace=inplace,
        output=output,
        group_size=group_size,
        quant_type_id=quant_type_id,
    )


__all__ = ["fused_marlin_moe"]
