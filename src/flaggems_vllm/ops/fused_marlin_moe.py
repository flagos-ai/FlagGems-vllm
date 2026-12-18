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

# SPDX-License-Identifier: Apache-2.0
"""
Fused Marlin MoE for FlagGems.

Aligns the *call signature* of vLLM v0.20.0:
    vllm/model_executor/layers/fused_moe/fused_marlin_moe.py :: fused_marlin_moe

WEIGHT LAYOUT -- NOT the vLLM Marlin layout
-------------------------------------------
This op does NOT consume Marlin-repacked weights. Do NOT pass the output of vLLM's
`gptq_marlin_repack` / `gptq_marlin_moe_repack` / `marlin_quantize` (or
`marlin_permute_scales`): the two layouts are different permutations of the same
quantized codes and are not interchangeable.

What IS expected is the plain row-major GPTQ layout, i.e. `nn.Linear.weight`
orientation `(out_features, in_features)` with the reduction dim packed:

    quant                 w1                       w2                  scale dtype
    INT4 (uint4b8)        (E, 2*I, K//2)  uint8    (E, K, I//2) uint8  == act dtype
    INT8 (uint8b128)      (E, 2*I, K)     uint8    (E, K, I)    uint8  == act dtype
    MXFP4 (fp4_e2m1)      (E, 2*I, K//2)  uint8    (E, K, I//2) uint8  float8_e8m0fnu

    w1_scale: (E, 2*I, K//group_size)      w2_scale: (E, K, I//group_size)

  - INT4 / MXFP4 pack two codes per byte along the reduction dim:
    byte[n, k//2] holds k even in the LOW nibble and k odd in the HIGH nibble
    (`packed = q[:, 1::2] * 16 + q[:, ::2]`).
  - Scales are un-permuted, one column per group along the reduction dim.
  - K = hidden_size, I = intermediate_size, E = num_experts.

For comparison, vLLM Marlin stores w1 as `(E, K//16, 2*I*16//pack)` int32 after a
16x16 tile + mma-fragment permutation, and w1_scale as `(E, K//gs, 2*I)` with a
64-column `scale_perm` shuffle. Neither is accepted here.

For vLLM integration: vLLM cannot call this op as a drop-in replacement. Its
weight-processing step (`process_weights_after_loading`) must be patched to skip
the Marlin repack and pack as the benchmark helpers do:

    benchmark/test_fused_marlin_moe_w4a16_int4.py  :: _wna16_quantize_per_expert
    benchmark/test_fused_marlin_moe_w8a16_int8.py  :: _wna16_quantize_per_expert_int8
    benchmark/test_fused_marlin_moe_w4a16_mxfp4.py :: _mxfp4_quantize_per_expert

Each file also keeps the sibling `_marlin_*` helper that builds vLLM's layout
from the same source weights, so the two conversions can be compared side by side.
-------------------------------------------

PHASE 2 (this file): bypass `fused_experts_impl`'s dequant-then-FP16-GEMM
shortcut and dispatch directly to the wna16 Triton kernel
(`fused_moe_kernel_gptq_awq`) for true fused-dequant W4A16/W8A16 GEMM.

The local helper `_fused_marlin_moe_impl` mirrors `fused_experts_impl`'s
orchestration (chunk loop, moe_align, two GEMMs, activation, reduction)
but deletes the INT4/INT8 dequant branch and forwards `block_shape` so
the wna16 path is actually taken.

MVP scope:
  - quant_type: GPTQ uint4b8 (INT4) and uint8b128 (INT8)
  - activation: SwiGLU / SiLU
  - act_order:  NOT supported (g_idx / sort_indices must be None)
  - FP8 input:  NOT supported
  - LoRA, clamp_limit, expert_map: NOT supported
"""

import functools
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any, Callable, Iterable, NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.fused_moe import (
    MoEActivation,
    _get_config_dtype_str,
    _get_config_quant_dtype,
    apply_moe_activation,
    dispatch_fused_moe_kernel,
    moe_kernel_quantize_input,
    try_get_optimal_moe_config,
)
from flaggems_vllm.ops.moe_align_block_size import (
    moe_align_block_size,
    moe_align_block_size_no_tle,
    moe_align_block_size_singleton,
    moe_align_block_size_small_grouped,
)
from flaggems_vllm.ops.moe_sum import moe_sum
from flaggems_vllm.ops.silu_and_mul import silu_and_mul_out
from flaggems_vllm.runtime.backend import BackendArchEvent
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils.triton_version_utils import pipeline_options

# ----------------------------------------------------------------------------
# Local quantization tags for native expert-major tensors, not packed Marlin IDs.
# ----------------------------------------------------------------------------
# GPTQ INT4 (weight stored as w + 8, dequant subtracts 8)
QUANT_TYPE_UINT4B8 = 0
# INT8 (weight stored as w + 128)
QUANT_TYPE_UINT8B128 = 1
QUANT_TYPE_FP8_E4M3 = 2
# MXFP4 (FP4 E2M1 weight + per-32 E8M0 scale).
QUANT_TYPE_FP4_E2M1 = 6
# MXFP4 block size (E8M0 scale shared by every 32 weights).
MXFP4_GROUP_SIZE = 32

_QUANT_TYPE_INT4 = {QUANT_TYPE_UINT4B8}
_QUANT_TYPE_INT8 = {QUANT_TYPE_UINT8B128}
_QUANT_TYPE_FP4 = {QUANT_TYPE_FP4_E2M1}
_SUPPORTED_QUANT_TYPES = (
    _QUANT_TYPE_INT4 | _QUANT_TYPE_INT8 | _QUANT_TYPE_FP4 | {QUANT_TYPE_FP8_E4M3}
)

# Grouped scales per projection. FP8 group size -1 selects channelwise scales.
MARLIN_GROUP_SIZES = {
    QUANT_TYPE_UINT4B8: (128,),
    QUANT_TYPE_UINT8B128: (128,),
    QUANT_TYPE_FP8_E4M3: (-1, 32, 64, 128),
    QUANT_TYPE_FP4_E2M1: (MXFP4_GROUP_SIZE,),
}

# Some PyTorch builds only expose the byte representation of FP8 or E8M0.
try:
    MARLIN_FP8_WEIGHT_DTYPES = (torch.uint8, torch.float8_e4m3fn)
except AttributeError:
    MARLIN_FP8_WEIGHT_DTYPES = (torch.uint8,)
try:
    MXFP4_SCALE_DTYPES = (torch.uint8, torch.float8_e8m0fnu)
except AttributeError:
    MXFP4_SCALE_DTYPES = (torch.uint8,)


# A nibble ORed into the mantissa of 2^7 (BF16) or 2^10 (FP16) gives that
# power plus the nibble exactly; subtracting 136 / 1032 removes the UINT4B8 bias.
INT4_BF16_MAGIC = tl.constexpr(0x43004300)
INT4_FP16_MAGIC = tl.constexpr(0x64006400)


@triton.jit
def zero_workspace_kernel(x_ptr, numel, BLOCK: tl.constexpr):
    """Zero a contiguous 1D workspace buffer with Triton."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offsets, 0, mask=offsets < numel)


@triton.jit
def atomic_align_kernel(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    counters_ptr,
    NUM_EXPERTS: tl.constexpr,
    NUM_ROUTES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_EXPERTS: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    ZERO_EXTRA_FLAG: tl.constexpr = False,
):
    """Single-CTA histogram and atomic scatter route aligner for MoE GEMMs."""
    route_offsets = tl.arange(0, BLOCK_ROUTES)
    valid_route = route_offsets < NUM_ROUTES
    ids = tl.load(topk_ids_ptr + route_offsets, mask=valid_route, other=0).to(tl.int32)
    counts = tl.histogram(ids, BLOCK_EXPERTS, mask=valid_route)
    padded_counts = tl.cdiv(counts, BLOCK_SIZE_M) * BLOCK_SIZE_M
    padded_starts = tl.cumsum(padded_counts, 0) - padded_counts
    tl.store(num_tokens_post_pad_ptr, tl.sum(padded_counts, 0))
    if ZERO_EXTRA_FLAG:
        # Element 1 doubles as a graph-safe auxiliary flag (e.g., FP8 NaN flag).
        tl.store(num_tokens_post_pad_ptr + 1, 0)

    expert_offsets = tl.arange(0, BLOCK_EXPERTS)
    tl.store(counters_ptr + expert_offsets, 0, mask=expert_offsets < NUM_EXPERTS)
    # Every thread must see the counter reset before assigning route ranks.
    tl.debug_barrier()
    ranks = tl.atomic_add(
        counters_ptr + ids, 1, mask=valid_route, sem="relaxed", scope="cta"
    )
    destinations = tl.gather(padded_starts, ids, axis=0) + ranks
    tl.store(sorted_token_ids_ptr + destinations, route_offsets, mask=valid_route)
    tl.store(
        expert_ids_ptr + destinations // BLOCK_SIZE_M,
        ids,
        mask=valid_route & (ranks % BLOCK_SIZE_M == 0),
    )

    # Atomic ranks occupy [0, counts); padding occupies [counts, padded_counts).
    padding_offsets = tl.arange(0, BLOCK_SIZE_M)
    padding_destinations = (
        padded_starts[:, None] + counts[:, None] + padding_offsets[None, :]
    )
    tl.store(
        sorted_token_ids_ptr + padding_destinations,
        NUM_ROUTES,
        mask=(expert_offsets[:, None] < NUM_EXPERTS)
        & (padding_offsets[None, :] < (padded_counts - counts)[:, None]),
    )


@triton.jit
def decode_uint4b8_words(
    word, ROWS: tl.constexpr, COLS: tl.constexpr, compute_type: tl.constexpr
):
    """int32 words of eight K-consecutive UINT4B8 nibbles, low nibble first, to
    [ROWS, COLS] values offset by 2^7 (BF16) or 2^10 (FP16)."""
    magic = INT4_BF16_MAGIC if compute_type == tl.bfloat16 else INT4_FP16_MAGIC
    # Pair j holds nibble j in its low half and nibble j + 4 in its high half.
    pair0 = (word & 0x000F000F) | magic
    pair1 = ((word >> 4) & 0x000F000F) | magic
    pair2 = ((word >> 8) & 0x000F000F) | magic
    pair3 = ((word >> 12) & 0x000F000F) | magic
    low0 = pair0.to(tl.int16).to(compute_type, bitcast=True)
    low1 = pair1.to(tl.int16).to(compute_type, bitcast=True)
    low2 = pair2.to(tl.int16).to(compute_type, bitcast=True)
    low3 = pair3.to(tl.int16).to(compute_type, bitcast=True)
    high0 = (pair0 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    high1 = (pair1 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    high2 = (pair2 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    high3 = (pair3 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    even = tl.join(tl.join(low0, high0), tl.join(low2, high2))
    odd = tl.join(tl.join(low1, high1), tl.join(low3, high3))
    return tl.reshape(tl.join(even, odd), (ROWS, COLS))


def align_marlin_routes_atomic(
    ids,
    block_m,
    num_experts,
    *,
    block_experts,
    block_routes,
    num_warps,
    zero_extra_flag=False,
):
    routes = ids.numel()
    capacity = min(routes * block_m, routes + num_experts * (block_m - 1))
    sorted_ids = ids.new_empty((capacity,), dtype=torch.int32)
    expert_ids = ids.new_empty((triton.cdiv(capacity, block_m),), dtype=torch.int32)
    num_tokens_post_pad = ids.new_empty(
        (2 if zero_extra_flag else 1,), dtype=torch.int32
    )
    counters = ids.new_empty((num_experts,), dtype=torch.int32)
    atomic_align_kernel[(1,)](
        ids,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        counters,
        NUM_EXPERTS=num_experts,
        NUM_ROUTES=routes,
        BLOCK_SIZE_M=block_m,
        BLOCK_EXPERTS=block_experts,
        BLOCK_ROUTES=block_routes,
        ZERO_EXTRA_FLAG=zero_extra_flag,
        num_warps=num_warps,
    )
    return sorted_ids, expert_ids, num_tokens_post_pad


class MarlinMoEShape(NamedTuple):
    tokens: int
    hidden: int
    intermediate: int
    experts: int
    top_k: int


def marlin_scale_shapes(experts, hidden, intermediate, group_size):
    """Output-major gate/up and down scale banks; -1 means one scale per channel."""
    return (
        (experts, 2 * intermediate, 1 if group_size == -1 else hidden // group_size),
        (experts, hidden, 1 if group_size == -1 else intermediate // group_size),
    )


def tensors_overlap(target: torch.Tensor, tensor: torch.Tensor) -> bool:
    """Return True if contiguous ``target`` overlaps ``tensor`` in device memory."""
    if not target.numel() or not tensor.numel():
        return False
    start = target.data_ptr()
    end = start + target.nbytes
    first = tensor.data_ptr()
    if end <= first:
        return False
    if tensor.is_contiguous():
        return start < first + tensor.nbytes
    item = tensor.element_size()
    if tensor.ndim == 3 and (tensor.shape[-1] <= 1 or tensor.stride(-1) == 1):
        # Strided 3D [experts, columns, groups] scales with contiguous group rows.
        experts, columns, groups = tensor.shape
        expert_step, column_step, _ = (stride * item for stride in tensor.stride())
        width = groups * item
        if (
            start
            >= first + (experts - 1) * expert_step + (columns - 1) * column_step + width
        ):
            return False
        for expert in range(experts):
            row = first + expert * expert_step
            column = (
                max(0, (start - row - width) // column_step + 1) if column_step else 0
            )
            row += column * column_step
            if column < columns and row < end and start < row + width:
                return True
        return False
    span = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return start < first + (span + 1) * item


def plan_marlin_token_batch(
    total_tokens: int,
    workspace_bytes_fn: Callable[[int], int],
    max_workspace_bytes: int,
    *,
    backend_name: str,
) -> int:
    """Return the largest token chunk <= total_tokens fitting within max_workspace_bytes."""
    if workspace_bytes_fn(total_tokens) <= max_workspace_bytes:
        return total_tokens
    low, high = 0, total_tokens - 1
    while low < high:
        mid = (low + high + 1) // 2
        if workspace_bytes_fn(mid) <= max_workspace_bytes:
            low = mid
        else:
            high = mid - 1
    if low < 1:
        raise NotImplementedError(
            f"{backend_name} MoE workspace exceeds its budget for a single token"
        )
    return low


def marlin_moe_output(
    hidden_states: torch.Tensor, output: Optional[torch.Tensor], inplace: bool
) -> torch.Tensor:
    if inplace:
        return hidden_states
    if output is not None:
        return output
    return torch.empty_like(hidden_states)


def marlin_token_batches(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    batch_tokens: int,
    *,
    allow_partial_overlap: bool = True,
) -> Iterable[slice]:
    """Yield token slices for validated, contiguous input and output tensors."""
    tokens = hidden_states.shape[0]
    if tokens == 0:
        return ()
    if batch_tokens >= tokens:
        return (slice(0, tokens),)
    starts = range(0, tokens, batch_tokens)
    if output is not hidden_states:
        # Both views span the same number of bytes. A positive shift would
        # overwrite the next batch before the gate projection could read it.
        shift = output.data_ptr() - hidden_states.data_ptr()
        if 0 < abs(shift) < hidden_states.nbytes:
            if not allow_partial_overlap:
                raise ValueError(
                    "output must not partially overlap hidden_states in chunked MoE"
                )
            if shift > 0:
                starts = reversed(starts)
    return (slice(start, min(start + batch_tokens, tokens)) for start in starts)


def align_marlin_routes_no_tle(
    topk_ids: torch.Tensor,
    block_m: int,
    num_experts: int,
    *,
    pad_sorted_ids: bool = False,
    zero_block: Optional[int] = None,
):
    """Allocate a zeroed int32 workspace and run moe_align_block_size_no_tle."""
    from flag_gems import zeros

    total_words = (num_experts + 1) ** 2
    if zero_block is not None:
        workspace = topk_ids.new_empty((total_words,), dtype=torch.int32)
        zero_workspace_kernel[(triton.cdiv(total_words, zero_block),)](
            workspace, total_words, BLOCK=zero_block
        )
    else:
        workspace = zeros((total_words,), dtype=torch.int32, device=topk_ids.device)
    cumsum, counts = workspace.split([num_experts + 1, num_experts * (num_experts + 1)])
    alignment = moe_align_block_size_no_tle(
        topk_ids,
        block_m,
        num_experts,
        pad_sorted_ids=pad_sorted_ids,
        workspace=(cumsum, counts),
    )
    return alignment, cumsum


def validate_plain_marlin_moe_options(
    backend_name: str,
    w1: torch.Tensor,
    *,
    global_num_experts: int,
    activation,
    input_dtype,
    is_k_full: bool,
    inplace: bool,
    output,
    act_order_tensors,
    unsupported_options,
) -> None:
    """Validate common wrapper options for plain-layout fused Marlin MoE backends."""
    if isinstance(activation, Enum):
        if (
            activation.name.lower() != "silu"
            and str(activation.value).lower() != "silu"
        ):
            raise NotImplementedError(
                f"{backend_name} fused Marlin MoE supports only SiLU"
            )
    elif activation is not None and str(activation).lower() != "silu":
        raise NotImplementedError(f"{backend_name} fused Marlin MoE supports only SiLU")
    if any(value is not None for value in act_order_tensors):
        raise NotImplementedError(
            f"{backend_name} fused Marlin MoE does not support act_order"
        )
    if input_dtype is not None:
        raise NotImplementedError(
            f"{backend_name} fused Marlin MoE does not support FP8 input"
        )
    if any(value is not None for value in unsupported_options) or not is_k_full:
        raise NotImplementedError(
            f"Unsupported {backend_name} fused Marlin MoE option "
            "(bias/map/scaling/workspace/activation)"
        )
    if global_num_experts != -1 and (w1.ndim != 3 or global_num_experts != w1.shape[0]):
        raise NotImplementedError(
            f"{backend_name} fused Marlin MoE requires local weights"
        )
    if inplace and output is not None:
        raise ValueError("Cannot pass both inplace=True and output")


def validate_plain_marlin_moe_inputs(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output,
    *,
    inplace: bool,
    group_size: int,
    quant_type_id: int,
    alignment: int,
    backend_name: str,
    fp8_weight_dtypes=MARLIN_FP8_WEIGHT_DTYPES,
    fp8_scale_dtypes=(torch.float16, torch.bfloat16, torch.float32),
    allowed_group_sizes=None,
    min_group_size=None,
    allow_strided_scales: bool = False,
    require_contiguous_weights: bool = True,
    require_unit_group_stride: bool = True,
    require_matching_scale_dtypes: bool = False,
    require_4byte_weight_align: bool = False,
    require_cuda_device: bool = False,
    reject_requires_grad: bool = False,
) -> MarlinMoEShape:
    """Validate shapes, dtypes, alignment and memory overlap for plain-layout MoE."""
    if inplace and output is not None:
        raise ValueError("Cannot pass both inplace=True and output")
    device = hidden_states.device
    live_inputs = (w1, w2, w1_scale, w2_scale, topk_weights, topk_ids)
    if (require_cuda_device and device.type != "cuda") or any(
        t.device != device for t in live_inputs
    ):
        raise ValueError(f"All tensors must reside on the same {backend_name} device")
    if hidden_states.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError(
            f"{backend_name} fused Marlin MoE requires FP16 or BF16"
        )
    if hidden_states.ndim != 2 or topk_ids.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("Expected rank-2 activations/routing and rank-3 weights")
    if reject_requires_grad and any(
        t.requires_grad for t in (hidden_states, *live_inputs)
    ):
        raise NotImplementedError(f"{backend_name} fused Marlin MoE is inference-only")
    if allowed_group_sizes is not None and group_size not in allowed_group_sizes:
        raise NotImplementedError(f"Unsupported group_size={group_size}")
    if min_group_size is not None and (
        group_size < min_group_size or group_size % min_group_size
    ):
        raise NotImplementedError(f"group_size must be a multiple of {min_group_size}")

    m, k = hidden_states.shape
    e, n2, packed_k = w1.shape
    n = n2 // 2
    if min(k, n, e) <= 0 or n2 % 2:
        raise ValueError("Positive K/N/E and paired gate/up weights required")
    if k % alignment or n % alignment:
        raise ValueError(
            f"hidden_size and intermediate_size must be multiples of {alignment}"
        )
    packing = 2 if quant_type_id in (QUANT_TYPE_UINT4B8, QUANT_TYPE_FP4_E2M1) else 1
    if packed_k != k // packing or w2.shape != (e, k, n // packing):
        raise ValueError("Quantized weight shapes do not match activations")

    rows, top_k = topk_ids.shape
    if rows != m or not 1 <= top_k <= e or topk_weights.shape != topk_ids.shape:
        raise ValueError("Routing must have shape [M, topk], 1 <= topk <= E")
    float_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if (
        topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_weights.dtype not in float_dtypes
    ):
        raise NotImplementedError("Unsupported routing dtype")
    if not all(t.is_contiguous() for t in (hidden_states, topk_weights, topk_ids)):
        raise ValueError("Activations and routing must be contiguous")
    if output is not None and (
        output.shape != hidden_states.shape
        or output.dtype != hidden_states.dtype
        or output.device != device
        or not output.is_contiguous()
        or (reject_requires_grad and output.requires_grad)
    ):
        raise ValueError(
            "output must match hidden_states shape/dtype/device and be contiguous"
        )

    if quant_type_id == QUANT_TYPE_FP8_E4M3:
        weight_dtypes = fp8_weight_dtypes
        scale_dtypes = fp8_scale_dtypes
    elif quant_type_id == QUANT_TYPE_FP4_E2M1:
        weight_dtypes = (torch.uint8,)
        scale_dtypes = MXFP4_SCALE_DTYPES
    else:
        weight_dtypes = (torch.uint8,)
        scale_dtypes = (hidden_states.dtype,)

    for weight in (w1, w2):
        if weight.dtype not in weight_dtypes:
            raise ValueError(f"weight dtype must be one of {weight_dtypes}")
        if require_contiguous_weights and not weight.is_contiguous():
            raise ValueError("Quantized weights must be contiguous")
        if require_4byte_weight_align and (
            weight.storage_offset() % 4 or weight.data_ptr() % 4
        ):
            raise ValueError("weight tensors must be 4-byte aligned")

    for scale, expected_shape in zip(
        (w1_scale, w2_scale), marlin_scale_shapes(e, k, n, group_size)
    ):
        if scale.shape != expected_shape:
            raise ValueError("Scale shape does not match the selected group size")
        if scale.dtype not in scale_dtypes:
            raise ValueError(f"scale dtype must be one of {scale_dtypes}")
        if allow_strided_scales:
            if scale.layout != torch.strided or (
                require_unit_group_stride
                and expected_shape[-1] > 1
                and scale.stride(-1) != 1
            ):
                raise NotImplementedError(
                    "Expected strided scales with unit group stride"
                )
        elif not scale.is_contiguous():
            raise ValueError("Scale tensors must be contiguous")
    if require_matching_scale_dtypes and w1_scale.dtype != w2_scale.dtype:
        raise ValueError("w1_scale and w2_scale must have the same dtype")

    target = hidden_states if inplace else output
    if target is not None and target.numel():
        if any(tensors_overlap(target, tensor) for tensor in live_inputs):
            raise ValueError(
                "Output must not alias or overlap weights, scales or routing"
            )
    return MarlinMoEShape(m, k, n, e, top_k)


_FULL_HOPPER_MIN_SM_COUNT = 100


@functools.lru_cache(maxsize=1)
def _is_hopper() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


class _W4A16Int4KernelPolicy(NamedTuple):
    block_m: int
    use_fused_gemm1_silu: bool
    move_router_weight_before_gemm2: bool


class _W4A16Mxfp4KernelPolicy(NamedTuple):
    block_m: int
    use_fused_gemm1_silu: bool
    align_mode: "_MXFP4AlignMode"


class _DeviceInfo(NamedTuple):
    is_hopper: bool
    has_full_hopper_sm_count: bool


class _RouterWeightPlacement(IntEnum):
    none = 0
    before_silu = 1
    after_silu = 2


class _MXFP4AlignMode(IntEnum):
    default = 0
    singleton = 1
    small_grouped = 2


def _router_weight_placement(
    apply_router_weight_on_input: bool,
    move_router_weight_before_gemm2: bool,
) -> _RouterWeightPlacement:
    if apply_router_weight_on_input:
        return _RouterWeightPlacement.before_silu
    if move_router_weight_before_gemm2:
        return _RouterWeightPlacement.after_silu
    return _RouterWeightPlacement.none


@functools.lru_cache(maxsize=None)
def _get_device_info(device: torch.device) -> _DeviceInfo:
    if device.type != "cuda" or not torch.cuda.is_available():
        return _DeviceInfo(
            is_hopper=False,
            has_full_hopper_sm_count=False,
        )
    device_index = torch.cuda.current_device() if device.index is None else device.index
    props = torch.cuda.get_device_properties(device_index)
    is_hopper = props.major >= 9
    return _DeviceInfo(
        is_hopper=is_hopper,
        has_full_hopper_sm_count=(
            props.major == 9
            and props.multi_processor_count >= _FULL_HOPPER_MIN_SM_COUNT
        ),
    )


def _routed_tokens_per_expert(M: int, E: int, top_k: int) -> int:
    return max(M * max(top_k, 1) // max(E, 1), 1)


def _block_m_padding_ratio(M: int, E: int, top_k: int, block_m: int) -> float:
    """Padded rows issued (E * block_m, since every expert pads on its own) over
    the rows actually routed."""
    return E * block_m / max(M * max(top_k, 1), 1)


def _halve_block_m_if_padding_dominates(
    block_m: int, M: int, E: int, top_k: int
) -> int:
    """Halve a token tile whose padding costs more than the smaller tile's lower
    per-CTA efficiency.

    Only the 16 and 32 tiers can reach the crossover ratio, and the 32 tier only
    under the cutoff `swap_ab` lowers to 8. Halving is a scheduling change, so
    outputs are bit-identical either way.
    """
    if block_m in (16, 32) and _block_m_padding_ratio(M, E, top_k, block_m) >= 2.5:
        return block_m // 2
    return block_m


def _select_block_m(
    M: int,
    E: int,
    top_k: int,
    cutoff: int,
) -> int:
    routed_tokens_per_expert = _routed_tokens_per_expert(M, E, top_k)
    if routed_tokens_per_expert <= cutoff:
        return 16
    if routed_tokens_per_expert <= 64:
        return 32
    return 64


def _select_w4a16_int4_kernel_policy(
    device: torch.device,
    M: int,
    E: int,
    top_k: int,
    swap_ab: bool,
    apply_router_weight_on_input: bool,
) -> _W4A16Int4KernelPolicy:
    device_info = _get_device_info(device)
    is_full_hopper = device_info.is_hopper and device_info.has_full_hopper_sm_count
    is_reduced_hopper = (
        device_info.is_hopper and not device_info.has_full_hopper_sm_count
    )

    # Base tiling policy. Full Hopper uses a smaller cutoff because it has
    # enough SMs to keep smaller routed-token CTAs busy; reduced Hopper uses a
    # larger cutoff to avoid excessive tiny CTAs.
    if not swap_ab:
        block_m_cutoff = 16
    elif not device_info.is_hopper or device_info.has_full_hopper_sm_count:
        block_m_cutoff = 8
    else:
        block_m_cutoff = 16

    block_m = _select_block_m(M, E, top_k, block_m_cutoff)
    if is_reduced_hopper:
        block_m = _halve_block_m_if_padding_dominates(block_m, M, E, top_k)

    # Full Hopper keeps the fused GEMM1+SiLU path on broadly. Reduced Hopper
    # uses it for tiny decode and larger-token batches, while avoiding the
    # small-mid token range that regressed in H20 sweeps.
    if is_full_hopper:
        use_fused_gemm1_silu = True
    elif is_reduced_hopper:
        use_fused_gemm1_silu = M <= 4 or M >= 64
    else:
        use_fused_gemm1_silu = False

    move_router_weight_before_gemm2 = (
        use_fused_gemm1_silu and not apply_router_weight_on_input and M >= 512
    )

    return _W4A16Int4KernelPolicy(
        block_m=block_m,
        use_fused_gemm1_silu=use_fused_gemm1_silu,
        move_router_weight_before_gemm2=move_router_weight_before_gemm2,
    )


def _select_w4a16_mxfp4_kernel_policy(
    device: torch.device,
    M: int,
    E: int,
    top_k: int,
    swap_ab: bool,
) -> _W4A16Mxfp4KernelPolicy:
    device_info = _get_device_info(device)
    is_reduced_hopper = (
        device_info.is_hopper and not device_info.has_full_hopper_sm_count
    )
    routed_tokens_per_expert = _routed_tokens_per_expert(M, E, top_k)
    block_m = _select_block_m(M, E, top_k, 8 if swap_ab else 16)
    if is_reduced_hopper and M <= 128 and routed_tokens_per_expert < 8:
        block_m = 8
    elif is_reduced_hopper:
        block_m = _halve_block_m_if_padding_dominates(block_m, M, E, top_k)

    if is_reduced_hopper and M == 1:
        align_mode = _MXFP4AlignMode.singleton
    elif is_reduced_hopper and ((M == 4 and E <= 512) or (M == 8 and E <= 8)):
        align_mode = _MXFP4AlignMode.small_grouped
    else:
        align_mode = _MXFP4AlignMode.default

    return _W4A16Mxfp4KernelPolicy(
        block_m=block_m,
        use_fused_gemm1_silu=is_reduced_hopper and M > 1,
        align_mode=align_mode,
    )


def _align_mxfp4_tokens(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_m: int,
    align_mode: _MXFP4AlignMode,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if align_mode == _MXFP4AlignMode.singleton:
        return moe_align_block_size_singleton(topk_ids, block_m)
    if align_mode == _MXFP4AlignMode.small_grouped:
        return moe_align_block_size_small_grouped(topk_ids, num_experts, block_m)
    return moe_align_block_size(
        topk_ids=topk_ids,
        block_size=block_m,
        num_experts=num_experts,
        expert_map=None,
    )


# ============================================================================
# W4A16 (GPTQ uint4b8) fast path: tile-B + nibble-interleaved weight packing
# fed to a magic-number SIMD INT4->bf16/fp16 dequant + tl.dot kernel. This is
# the Hopper-gated short path taken by fused_marlin_moe for plain GPTQ uint4b8.
# ============================================================================
def w4a16_int4_pack(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    *,
    cached: bool = True,
    pack_strategy: str = "interleave",
    block_size_k: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    if pack_strategy != "interleave":
        raise NotImplementedError(
            f"pack_strategy={pack_strategy!r} not supported (only 'interleave')"
        )
    from flaggems_vllm.runtime.backend._nvidia.ops.marlin_moe.pack import (
        get_current_stream_ptr,
        get_packed_int4,
    )

    with torch.cuda.device(w1.device):
        return get_packed_int4(
            w1,
            w2,
            w1_scale,
            w2_scale,
            get_current_stream_ptr(w1.device.index),
            not cached or torch.cuda.is_current_stream_capturing(),
            block_size_k,
        )[:4]


def w4a16_mxfp4_pack(
    w1,
    w2,
    w1_scale,
    w2_scale,
    compute_dtype,
    *,
    cached=True,
    block_size_k=128,
    fold_scale=False,
):
    from flaggems_vllm.runtime.backend._nvidia.ops.marlin_moe.pack import (
        get_current_stream_ptr,
        get_packed_mxfp4,
    )

    with torch.cuda.device(w1.device):
        packed = get_packed_mxfp4(
            w1,
            w2,
            w1_scale,
            w2_scale,
            compute_dtype,
            get_current_stream_ptr(w1.device.index),
            not cached or torch.cuda.is_current_stream_capturing(),
            block_size_k=block_size_k,
            compact=False,
            fold_scale=fold_scale,
        )
    return packed[:4]


@triton.jit
def _dequant_int4_fp16(b, scales):
    x1, x2, x3, x4, x5, x6, x7, x8 = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32  r0, r1, r2, r3, r4, r5, r6, r8, r9, r10, r11, r12;
        .reg .b16  h0, h1, h2, h3, h4, h5, h6, h7;
        .reg .b16  s;
        mov.u32 r0, $8;
        shr.u32 r1, r0, 8;
        lop3.b32 r2, r0, 983055,     1677747200,  234;   // (r0 & 0x000F000F) | 0x64006400
        lop3.b32 r3, r0, 15728880,   1677747200,  234;   // (r0 & 0x00F000F0) | 0x64006400
        lop3.b32 r4, r1, 983055,     1677747200,  234;
        lop3.b32 r5, r1, 15728880,   1677747200,  234;
        mov.u32 r6,  1678271496;                          // 0x64086408 = (1032,1032)
        mov.u32 r8,   738208768;                          // 0x2C002C00 = (1/16,1/16)
        mov.u32 r9,  -729754496;                          // 0xD480D480 = (-72,-72)
        sub.f16x2     r10, r2, r6;
        sub.f16x2     r12, r4, r6;
        fma.rn.f16x2  r11, r3, r8, r9;
        fma.rn.f16x2  r4,  r5, r8, r9;
        mov.b32 {h0, h1}, r10;
        mov.b32 {h2, h3}, r11;
        mov.b32 {h4, h5}, r12;
        mov.b32 {h6, h7}, r4;
        mov.b16 s, $9;
        mul.f16 h0, h0, s;
        mul.f16 h1, h1, s;
        mul.f16 h2, h2, s;
        mul.f16 h3, h3, s;
        mul.f16 h4, h4, s;
        mul.f16 h5, h5, s;
        mul.f16 h6, h6, s;
        mul.f16 h7, h7, s;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,h",
        args=[b, scales],
        dtype=(tl.float16,) * 8,
        is_pure=True,
        pack=1,
    )
    return x1, x2, x3, x4, x5, x6, x7, x8


@triton.jit
def _dequant_int4_bf16(b, scales):
    x1, x2, x3, x4, x5, x6, x7, x8 = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32  r0, r1, r2, r3, q0, q1, q2, q3, s0, s1, s2, s3, magic;
        .reg .b16  h0, h1, h2, h3, h4, h5, h6, h7;
        .reg .b16  s;
        mov.u32 r0, $8;
        shr.u32 r1, r0, 4;          // high nibble of bytes 0,2 -> bits 0-3
        shr.u32 r2, r0, 8;          // low  nibble of bytes 1,3 -> bits 0-3
        shr.u32 r3, r0, 12;         // high nibble of bytes 1,3 -> bits 0-3
        // (x & 0x000F000F) | 0x43004300 -> bf16x2 of (128+nibble, 128+nibble)
        lop3.b32 q0, r0, 983055, 1124090624, 234;
        lop3.b32 q1, r1, 983055, 1124090624, 234;
        lop3.b32 q2, r2, 983055, 1124090624, 234;
        lop3.b32 q3, r3, 983055, 1124090624, 234;
        mov.u32 magic, 1124614920;  // 0x43084308 = (136,136)
        sub.rn.bf16x2 s0, q0, magic;
        sub.rn.bf16x2 s1, q1, magic;
        sub.rn.bf16x2 s2, q2, magic;
        sub.rn.bf16x2 s3, q3, magic;
        mov.b32 {h0, h1}, s0;       // (n0-8, n4-8)
        mov.b32 {h2, h3}, s1;       // (n1-8, n5-8)
        mov.b32 {h4, h5}, s2;       // (n2-8, n6-8)
        mov.b32 {h6, h7}, s3;       // (n3-8, n7-8)
        mov.b16 s, $9;
        mul.rn.bf16 h0, h0, s;
        mul.rn.bf16 h1, h1, s;
        mul.rn.bf16 h2, h2, s;
        mul.rn.bf16 h3, h3, s;
        mul.rn.bf16 h4, h4, s;
        mul.rn.bf16 h5, h5, s;
        mul.rn.bf16 h6, h6, s;
        mul.rn.bf16 h7, h7, s;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,h",
        args=[b, scales],
        dtype=(tl.bfloat16,) * 8,
        is_pure=True,
        pack=1,
    )
    return x1, x2, x3, x4, x5, x6, x7, x8


# FP4 (E2M1) -> bf16/fp16 SIMD dequant. Marlin bit trick
# bare = (shifted & 0x80008000) | ((shifted & 0x70007000) >> RIGHT_SHIFT), then x bias
# (2^126 / 2^14) restores the true value (subnormal 0.5 works for free). The per-32
# E8M0 scale is folded in: a BLOCK_SIZE_K=128 tile spans 4 groups, so outputs
# h0,h1 use s0; h2,h3 use s1; h4,h5 use s2; h6,h7 use s3.
@triton.jit
def _dequant_fp4_bf16(b, s0, s1, s2, s3):
    x1, x2, x3, x4, x5, x6, x7, x8 = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32  q0, q1, q2, q3, t, bias;
        .reg .b16  h0, h1, h2, h3, h4, h5, h6, h7, s;
        shl.b32 q0, $8, 12;
        shl.b32 q1, $8, 8;
        shl.b32 q2, $8, 4;
        mov.b32 q3, $8;
        and.b32 t, q0, 2147516416;
        and.b32 q0, q0, 1879076864;
        shr.b32 q0, q0, 6;
        or.b32 q0, q0, t;
        and.b32 t, q1, 2147516416;
        and.b32 q1, q1, 1879076864;
        shr.b32 q1, q1, 6;
        or.b32 q1, q1, t;
        and.b32 t, q2, 2147516416;
        and.b32 q2, q2, 1879076864;
        shr.b32 q2, q2, 6;
        or.b32 q2, q2, t;
        and.b32 t, q3, 2147516416;
        and.b32 q3, q3, 1879076864;
        shr.b32 q3, q3, 6;
        or.b32 q3, q3, t;
        mov.u32 bias, 2122350208;        // 0x7E807E80 = bf16x2 (2^126, 2^126)
        mul.rn.bf16x2 q0, q0, bias;
        mul.rn.bf16x2 q1, q1, bias;
        mul.rn.bf16x2 q2, q2, bias;
        mul.rn.bf16x2 q3, q3, bias;
        mov.b32 {h0, h1}, q0;
        mov.b32 {h2, h3}, q1;
        mov.b32 {h4, h5}, q2;
        mov.b32 {h6, h7}, q3;
        mov.b16 s, $9;
        mul.rn.bf16 h0, h0, s;
        mul.rn.bf16 h1, h1, s;
        mov.b16 s, $10;
        mul.rn.bf16 h2, h2, s;
        mul.rn.bf16 h3, h3, s;
        mov.b16 s, $11;
        mul.rn.bf16 h4, h4, s;
        mul.rn.bf16 h5, h5, s;
        mov.b16 s, $12;
        mul.rn.bf16 h6, h6, s;
        mul.rn.bf16 h7, h7, s;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,h,h,h,h",
        args=[b, s0, s1, s2, s3],
        dtype=(tl.bfloat16,) * 8,
        is_pure=True,
        pack=1,
    )
    return x1, x2, x3, x4, x5, x6, x7, x8


@triton.jit
def _dequant_fp4_bf16_fold(b, cs0, cs1, cs2, cs3):
    # FP4 (E2M1) -> bf16 with bias folded into scale; cs0..cs3 are (cs,cs) int32.
    x1, x2, x3, x4, x5, x6, x7, x8 = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32  q0, q1, q2, q3, sg;
        .reg .b16  h0, h1, h2, h3, h4, h5, h6, h7;
        shl.b32 q0, $8, 12;
        shl.b32 q1, $8, 8;
        shl.b32 q2, $8, 4;
        mov.b32 q3, $8;
        and.b32 sg, q0, 2147516416;  // 0x80008000 sign
        and.b32 q0, q0, 1879076864;  // 0x70007000 exp+mantissa
        shr.b32 q0, q0, 6;
        or.b32  q0, q0, sg;
        and.b32 sg, q1, 2147516416;
        and.b32 q1, q1, 1879076864;
        shr.b32 q1, q1, 6;
        or.b32  q1, q1, sg;
        and.b32 sg, q2, 2147516416;
        and.b32 q2, q2, 1879076864;
        shr.b32 q2, q2, 6;
        or.b32  q2, q2, sg;
        and.b32 sg, q3, 2147516416;
        and.b32 q3, q3, 1879076864;
        shr.b32 q3, q3, 6;
        or.b32  q3, q3, sg;
        mul.rn.bf16x2 q0, q0, $9;
        mul.rn.bf16x2 q1, q1, $10;
        mul.rn.bf16x2 q2, q2, $11;
        mul.rn.bf16x2 q3, q3, $12;
        mov.b32 {h0, h1}, q0;
        mov.b32 {h2, h3}, q1;
        mov.b32 {h4, h5}, q2;
        mov.b32 {h6, h7}, q3;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,r,r,r,r",
        args=[b, cs0, cs1, cs2, cs3],
        dtype=(tl.bfloat16,) * 8,
        is_pure=True,
        pack=1,
    )
    return x1, x2, x3, x4, x5, x6, x7, x8


@triton.jit
def _concat_k(bs, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SWAP_AB: tl.constexpr):
    # Concat the 8 dequant outputs along K; permute puts the sub-tile index ahead
    # of the in-tile K coord so the reshape flattens to k = K_PACK * j + kp.
    j0 = tl.join(bs[0], bs[1])
    j1 = tl.join(bs[2], bs[3])
    j2 = tl.join(bs[4], bs[5])
    j3 = tl.join(bs[6], bs[7])
    p0 = tl.join(j0, j1)
    p1 = tl.join(j2, j3)
    q = tl.join(p0, p1)
    if SWAP_AB:
        # bs[j] is (BLOCK_N, K_PACK) -> (BLOCK_N, 2, 2, 2, K_PACK) -> (BLOCK_N, BLOCK_K)
        return tl.reshape(tl.permute(q, (0, 4, 3, 2, 1)), (BLOCK_N, BLOCK_K))
    else:
        # bs[j] is (K_PACK, BLOCK_N) -> (2, 2, 2, K_PACK, BLOCK_N) -> (BLOCK_K, BLOCK_N)
        return tl.reshape(tl.permute(q, (4, 3, 2, 0, 1)), (BLOCK_K, BLOCK_N))


@triton.jit
def _dequant_fp4_fp16(b, s0, s1, s2, s3):
    x1, x2, x3, x4, x5, x6, x7, x8 = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32  q0, q1, q2, q3, t, bias;
        .reg .b16  h0, h1, h2, h3, h4, h5, h6, h7, s;
        shl.b32 q0, $8, 12;
        shl.b32 q1, $8, 8;
        shl.b32 q2, $8, 4;
        mov.b32 q3, $8;
        and.b32 t, q0, 2147516416;
        and.b32 q0, q0, 1879076864;
        shr.b32 q0, q0, 3;
        or.b32 q0, q0, t;
        and.b32 t, q1, 2147516416;
        and.b32 q1, q1, 1879076864;
        shr.b32 q1, q1, 3;
        or.b32 q1, q1, t;
        and.b32 t, q2, 2147516416;
        and.b32 q2, q2, 1879076864;
        shr.b32 q2, q2, 3;
        or.b32 q2, q2, t;
        and.b32 t, q3, 2147516416;
        and.b32 q3, q3, 1879076864;
        shr.b32 q3, q3, 3;
        or.b32 q3, q3, t;
        mov.u32 bias, 1946186752;        // 0x74007400 = f16x2 (2^14, 2^14)
        mul.rn.f16x2 q0, q0, bias;
        mul.rn.f16x2 q1, q1, bias;
        mul.rn.f16x2 q2, q2, bias;
        mul.rn.f16x2 q3, q3, bias;
        mov.b32 {h0, h1}, q0;
        mov.b32 {h2, h3}, q1;
        mov.b32 {h4, h5}, q2;
        mov.b32 {h6, h7}, q3;
        mov.b16 s, $9;
        mul.f16 h0, h0, s;
        mul.f16 h1, h1, s;
        mov.b16 s, $10;
        mul.f16 h2, h2, s;
        mul.f16 h3, h3, s;
        mov.b16 s, $11;
        mul.f16 h4, h4, s;
        mul.f16 h5, h5, s;
        mov.b16 s, $12;
        mul.f16 h6, h6, s;
        mul.f16 h7, h7, s;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,h,h,h,h",
        args=[b, s0, s1, s2, s3],
        dtype=(tl.float16,) * 8,
        is_pure=True,
        pack=1,
    )
    return x1, x2, x3, x4, x5, x6, x7, x8


@triton.jit
def _stack_along_dim0(a, b, X: tl.constexpr, Y: tl.constexpr):
    j = tl.join(a, b)  # (X, Y, 2)
    p = tl.permute(j, (2, 0, 1))  # (2, X, Y)
    return tl.reshape(p, (2 * X, Y))  # (2X, Y) block-concat


@triton.jit
def _stack_8(bs, K_PACK: tl.constexpr, N: tl.constexpr):
    s01 = _stack_along_dim0(bs[0], bs[1], K_PACK, N)  # (2*K_PACK, N)
    s23 = _stack_along_dim0(bs[2], bs[3], K_PACK, N)
    s45 = _stack_along_dim0(bs[4], bs[5], K_PACK, N)
    s67 = _stack_along_dim0(bs[6], bs[7], K_PACK, N)
    s0123 = _stack_along_dim0(s01, s23, 2 * K_PACK, N)  # (4*K_PACK, N)
    s4567 = _stack_along_dim0(s45, s67, 2 * K_PACK, N)
    return _stack_along_dim0(s0123, s4567, 4 * K_PACK, N)  # (8*K_PACK, N)


@triton.jit
def _write_zeros_to_output(
    c_ptr,
    stride_cm,
    stride_cn,
    pid_n,
    N,
    offs_token,
    token_mask,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    compute_type: tl.constexpr,
    SWAP_AB: tl.constexpr,
):
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if SWAP_AB:
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=compute_type)
        c_ptrs = c_ptr + stride_cm * offs_token[None, :] + stride_cn * offs_cn[:, None]
        c_mask = token_mask[None, :] & (offs_cn[:, None] < N)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_marlin_moe_w4a16_int4"),
    key=["N", "K", "EM", "BLOCK_SIZE_M", "MUL_ROUTED_WEIGHT", "top_k"],
    strategy=["align32", "align32", "align32", "align32", "default", "default"],
    flagtune_op_name="fused_marlin_moe_w4a16_int4",
    flagtune_expand_op_name="fused_marlin_moe_w4a16_int4",
)
@triton.jit
def _w4a16_int4_moe_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,  # token tile (MMA M-dim, or N-dim if SWAP_AB)
    BLOCK_SIZE_N: tl.constexpr,  # weight tile (MMA N-dim, or M-dim if SWAP_AB)
    BLOCK_SIZE_K: tl.constexpr,  # logical-K tile (must match packing)
    GROUP_SIZE_M: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,  # = quant group_size (e.g. 128)
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    SWAP_AB: tl.constexpr,
):
    BLOCK_SIZE_K_PACK: tl.constexpr = BLOCK_SIZE_K // 8

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        _write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
            SWAP_AB,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_bk = tl.arange(0, BLOCK_SIZE_K_PACK)

    if SWAP_AB:
        a_base = a_ptr + (offs_token[None, :] // top_k * stride_am)
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + offs_bn[:, None] * stride_bn
            + offs_bk[None, :] * stride_bk
        )
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        a_base = a_ptr + (offs_token[:, None] // top_k * stride_am)
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + offs_bk[:, None] * stride_bk
            + offs_bn[None, :] * stride_bn
        )
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    scale_base = b_scale_ptr + off_experts * stride_bse + offs_bn * stride_bsn

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        b_packed = tl.load(b_ptrs)
        scale_idx = k * BLOCK_SIZE_K // GROUP_SIZE_K
        scale = tl.load(scale_base + scale_idx * stride_bsg)
        scale_bc = scale[:, None] if SWAP_AB else scale[None, :]

        if compute_type == tl.float16:
            bs = _dequant_int4_fp16(b_packed, scale_bc)
        else:
            bs = _dequant_int4_bf16(b_packed, scale_bc)

        k_logical_base = k * BLOCK_SIZE_K
        # One mma over the whole K tile; the activation is loaded once as a
        # full tile instead of once per sub-tile.
        bs_full = _concat_k(bs, BLOCK_SIZE_N, BLOCK_SIZE_K, SWAP_AB)
        offs_ak_full = tl.arange(0, BLOCK_SIZE_K)
        if SWAP_AB:
            a_full_ptrs = a_base + (k_logical_base + offs_ak_full[:, None]) * stride_ak
            a_full = tl.load(a_full_ptrs, mask=token_mask[None, :], other=0.0)  # (K, M)
            accumulator = tl.dot(bs_full, a_full, acc=accumulator)  # (N, M)
        else:
            a_full_ptrs = a_base + (k_logical_base + offs_ak_full[None, :]) * stride_ak
            a_full = tl.load(a_full_ptrs, mask=token_mask[:, None], other=0.0)  # (M, K)
            accumulator = tl.dot(a_full, bs_full, acc=accumulator)  # (M, N)

        b_ptrs += BLOCK_SIZE_K_PACK * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator = accumulator * (
            moe_weight[None, :] if SWAP_AB else moe_weight[:, None]
        )

    accumulator = accumulator.to(compute_type)

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if SWAP_AB:
        c_ptrs = c_ptr + stride_cm * offs_token[None, :] + stride_cn * offs_cn[:, None]
        c_mask = token_mask[None, :] & (offs_cn[:, None] < N)
    else:
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_marlin_moe_w4a16_int4_gemm_silu"),
    key=[
        "N",
        "K",
        "EM",
        "BLOCK_SIZE_M",
        "APPLY_ROUTER_WEIGHT_BEFORE_SILU",
        "APPLY_ROUTER_WEIGHT_AFTER_SILU",
        "top_k",
    ],
    strategy=[
        "align32",
        "align32",
        "align32",
        "align32",
        "default",
        "default",
        "default",
    ],
    flagtune_op_name="fused_marlin_moe_w4a16_int4_gemm_silu",
    flagtune_expand_op_name="fused_marlin_moe_w4a16_int4_gemm_silu",
)
@triton.jit
def _w4a16_int4_moe_gemm_silu_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    APPLY_ROUTER_WEIGHT_BEFORE_SILU: tl.constexpr,
    APPLY_ROUTER_WEIGHT_AFTER_SILU: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    SWAP_AB: tl.constexpr,
):
    BLOCK_SIZE_K_PACK: tl.constexpr = BLOCK_SIZE_K // 8

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        _write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
            SWAP_AB,
        )
        return

    offs_bn_gate = offs_cn % N
    offs_bn_up = offs_bn_gate + N
    offs_bk = tl.arange(0, BLOCK_SIZE_K_PACK)

    if SWAP_AB:
        a_base = a_ptr + (offs_token[None, :] // top_k * stride_am)
        b_ptrs_gate = (
            b_ptr
            + off_experts * stride_be
            + offs_bn_gate[:, None] * stride_bn
            + offs_bk[None, :] * stride_bk
        )
        b_ptrs_up = (
            b_ptr
            + off_experts * stride_be
            + offs_bn_up[:, None] * stride_bn
            + offs_bk[None, :] * stride_bk
        )
        acc_gate = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        a_base = a_ptr + (offs_token[:, None] // top_k * stride_am)
        b_ptrs_gate = (
            b_ptr
            + off_experts * stride_be
            + offs_bk[:, None] * stride_bk
            + offs_bn_gate[None, :] * stride_bn
        )
        b_ptrs_up = (
            b_ptr
            + off_experts * stride_be
            + offs_bk[:, None] * stride_bk
            + offs_bn_up[None, :] * stride_bn
        )
        acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    scale_base_gate = b_scale_ptr + off_experts * stride_bse + offs_bn_gate * stride_bsn
    scale_base_up = b_scale_ptr + off_experts * stride_bse + offs_bn_up * stride_bsn

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        scale_idx = k * BLOCK_SIZE_K // GROUP_SIZE_K
        scale_gate = tl.load(scale_base_gate + scale_idx * stride_bsg)
        scale_up = tl.load(scale_base_up + scale_idx * stride_bsg)
        scale_gate_bc = scale_gate[:, None] if SWAP_AB else scale_gate[None, :]
        scale_up_bc = scale_up[:, None] if SWAP_AB else scale_up[None, :]

        b_packed_gate = tl.load(b_ptrs_gate)
        b_packed_up = tl.load(b_ptrs_up)
        if compute_type == tl.float16:
            bs_gate = _dequant_int4_fp16(b_packed_gate, scale_gate_bc)
            bs_up = _dequant_int4_fp16(b_packed_up, scale_up_bc)
        else:
            bs_gate = _dequant_int4_bf16(b_packed_gate, scale_gate_bc)
            bs_up = _dequant_int4_bf16(b_packed_up, scale_up_bc)

        k_logical_base = k * BLOCK_SIZE_K
        # gate and up each get one mma; the activation is loaded once and
        # shared by both.
        bs_gate_full = _concat_k(bs_gate, BLOCK_SIZE_N, BLOCK_SIZE_K, SWAP_AB)
        bs_up_full = _concat_k(bs_up, BLOCK_SIZE_N, BLOCK_SIZE_K, SWAP_AB)
        offs_ak_full = tl.arange(0, BLOCK_SIZE_K)
        if SWAP_AB:
            a_full_ptrs = a_base + (k_logical_base + offs_ak_full[:, None]) * stride_ak
            a_full = tl.load(a_full_ptrs, mask=token_mask[None, :], other=0.0)
            acc_gate = tl.dot(bs_gate_full, a_full, acc=acc_gate)
            acc_up = tl.dot(bs_up_full, a_full, acc=acc_up)
        else:
            a_full_ptrs = a_base + (k_logical_base + offs_ak_full[None, :]) * stride_ak
            a_full = tl.load(a_full_ptrs, mask=token_mask[:, None], other=0.0)
            acc_gate = tl.dot(a_full, bs_gate_full, acc=acc_gate)
            acc_up = tl.dot(a_full, bs_up_full, acc=acc_up)

        b_ptrs_gate += BLOCK_SIZE_K_PACK * stride_bk
        b_ptrs_up += BLOCK_SIZE_K_PACK * stride_bk

    if APPLY_ROUTER_WEIGHT_BEFORE_SILU:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        routed_weight = moe_weight[None, :] if SWAP_AB else moe_weight[:, None]
        acc_gate = acc_gate * routed_weight
        acc_up = acc_up * routed_weight

    accumulator = (acc_gate * tl.sigmoid(acc_gate)) * acc_up
    if APPLY_ROUTER_WEIGHT_AFTER_SILU:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator = accumulator * (
            moe_weight[None, :] if SWAP_AB else moe_weight[:, None]
        )

    accumulator = accumulator.to(compute_type)
    if SWAP_AB:
        c_ptrs = c_ptr + stride_cm * offs_token[None, :] + stride_cn * offs_cn[:, None]
        c_mask = token_mask[None, :] & (offs_cn[:, None] < N)
    else:
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def _invoke_w4a16_int4_moe_gemm(
    A: torch.Tensor,  # (M, K) for GEMM1, (M*top_k, K) for GEMM2
    B: torch.Tensor,  # (E, K//8, N) int32
    C: torch.Tensor,  # (M, top_k, N) or (M*top_k, N) view
    B_scale: torch.Tensor,  # (E, K/gs, N) fp16/bf16
    topk_weights: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    mul_routed_weight: bool,
    top_k: int,
    block_m: int,
    block_size_k: int,
    group_size: int,
    compute_type,  # tl.float16 or tl.bfloat16
    swap_ab: bool,
):
    M_a = A.size(0)
    K = A.size(1)
    N = B.size(2)
    EM = sorted_token_ids.size(0)
    if M_a < block_m:
        EM = min(EM, M_a * top_k * block_m)

    if C.ndim == 3:
        stride_cm = C.stride(1)
        stride_cn = C.stride(2)
    else:
        stride_cm = C.stride(0)
        stride_cn = C.stride(1)

    grid = lambda META: (  # noqa: E731
        triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    _w4a16_int4_moe_gemm_kernel[grid](
        A,
        B,
        C,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        EM,
        A.size(0) * top_k,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        stride_cm,
        stride_cn,
        B_scale.stride(0),
        B_scale.stride(1),
        B_scale.stride(2),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_K=block_size_k,
        GROUP_SIZE_K=group_size,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        SWAP_AB=swap_ab,
    )


def _invoke_w4a16_int4_moe_gemm_silu(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    B_scale: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    router_weight: _RouterWeightPlacement,
    top_k: int,
    block_m: int,
    block_size_k: int,
    group_size: int,
    compute_type,
    swap_ab: bool,
):
    M_a = A.size(0)
    K = A.size(1)
    N = C.size(-1)
    EM = sorted_token_ids.size(0)
    if M_a < block_m:
        EM = min(EM, M_a * top_k * block_m)

    grid = lambda META: (  # noqa: E731
        triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    _w4a16_int4_moe_gemm_silu_kernel[grid](
        A,
        B,
        C,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        EM,
        A.size(0) * top_k,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        C.stride(0),
        C.stride(1),
        B_scale.stride(0),
        B_scale.stride(1),
        B_scale.stride(2),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_K=block_size_k,
        GROUP_SIZE_K=group_size,
        APPLY_ROUTER_WEIGHT_BEFORE_SILU=(
            router_weight == _RouterWeightPlacement.before_silu
        ),
        APPLY_ROUTER_WEIGHT_AFTER_SILU=(
            router_weight == _RouterWeightPlacement.after_silu
        ),
        top_k=top_k,
        compute_type=compute_type,
        SWAP_AB=swap_ab,
    )


def fused_marlin_moe_w4a16_int4(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str = "silu",
    group_size: int = 128,
    apply_router_weight_on_input: bool = False,
    inplace: bool = False,
    swap_ab: bool = True,
) -> torch.Tensor:
    assert activation == "silu"
    assert hidden_states.dtype in (torch.float16, torch.bfloat16)
    assert hidden_states.is_contiguous()
    assert w1.dtype == torch.uint8 and w2.dtype == torch.uint8
    assert w1.stride(-1) == 1 and w2.stride(-1) == 1

    M = hidden_states.size(0)
    K = hidden_states.size(1)
    E = w1.size(0)
    intermediate_size = w1.size(1) // 2
    top_k_num = topk_ids.size(1)

    assert w1.shape == (E, 2 * intermediate_size, K // 2)
    assert w2.shape == (E, K, intermediate_size // 2)
    assert K % group_size == 0
    assert intermediate_size % group_size == 0
    assert w1_scale.shape == (E, 2 * intermediate_size, K // group_size)
    assert w2_scale.shape == (E, K, intermediate_size // group_size)
    assert w1_scale.dtype == hidden_states.dtype
    assert w2_scale.dtype == hidden_states.dtype
    assert topk_weights.shape == topk_ids.shape

    block_size_k = group_size
    # Compute_type for the kernel.
    if hidden_states.dtype == torch.float16:
        compute_type = tl.float16
    else:
        compute_type = tl.bfloat16

    w1_packed, w2_packed, w1_scale_packed, w2_scale_packed = w4a16_int4_pack(
        w1,
        w2,
        w1_scale,
        w2_scale,
        block_size_k=block_size_k,
        cached=True,
    )

    policy = _select_w4a16_int4_kernel_policy(
        hidden_states.device,
        M,
        E,
        top_k_num,
        swap_ab,
        apply_router_weight_on_input,
    )
    block_m = policy.block_m
    use_fused_gemm1_silu = policy.use_fused_gemm1_silu
    router_weight_placement = _router_weight_placement(
        apply_router_weight_on_input,
        policy.move_router_weight_before_gemm2,
    )
    mul_routed_weight_in_gemm2 = router_weight_placement == _RouterWeightPlacement.none

    cache13_size = M * top_k_num * K
    if not use_fused_gemm1_silu:
        cache13_size = max(cache13_size, M * top_k_num * 2 * intermediate_size)
    cache13 = torch.empty(
        cache13_size, device=hidden_states.device, dtype=hidden_states.dtype
    )
    intermediate_cache1 = None
    if not use_fused_gemm1_silu:
        intermediate_cache1 = cache13[: M * top_k_num * 2 * intermediate_size].view(
            M * top_k_num, 2 * intermediate_size
        )
    intermediate_cache3 = cache13[: M * top_k_num * K].view(M, top_k_num, K)
    intermediate_cache2 = torch.empty(
        (M * top_k_num, intermediate_size),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids=topk_ids,
        block_size=block_m,
        num_experts=E,
        expert_map=None,
    )

    if use_fused_gemm1_silu:
        _invoke_w4a16_int4_moe_gemm_silu(
            A=hidden_states,
            B=w1_packed,
            C=intermediate_cache2,
            B_scale=w1_scale_packed,
            topk_weights=(
                topk_weights
                if router_weight_placement != _RouterWeightPlacement.none
                else None
            ),
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            router_weight=router_weight_placement,
            top_k=top_k_num,
            block_m=block_m,
            block_size_k=block_size_k,
            group_size=group_size,
            compute_type=compute_type,
            swap_ab=swap_ab,
        )
    else:
        assert intermediate_cache1 is not None
        _invoke_w4a16_int4_moe_gemm(
            A=hidden_states,
            B=w1_packed,
            C=intermediate_cache1,
            B_scale=w1_scale_packed,
            topk_weights=topk_weights if apply_router_weight_on_input else None,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            mul_routed_weight=apply_router_weight_on_input,
            top_k=top_k_num,
            block_m=block_m,
            block_size_k=block_size_k,
            group_size=group_size,
            compute_type=compute_type,
            swap_ab=swap_ab,
        )
        gate = intermediate_cache1[:, :intermediate_size]
        up = intermediate_cache1[:, intermediate_size:]
        silu_and_mul_out(gate, up, intermediate_cache2)

    if inplace:
        out_hidden_states = hidden_states
    else:
        out_hidden_states = torch.empty_like(hidden_states)

    _invoke_w4a16_int4_moe_gemm(
        A=intermediate_cache2,
        B=w2_packed,
        C=intermediate_cache3,
        B_scale=w2_scale_packed,
        topk_weights=topk_weights if mul_routed_weight_in_gemm2 else None,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=mul_routed_weight_in_gemm2,
        top_k=1,
        block_m=block_m,
        block_size_k=block_size_k,
        group_size=group_size,
        compute_type=compute_type,
        swap_ab=swap_ab,
    )

    moe_sum(intermediate_cache3, out_hidden_states)

    return out_hidden_states


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_marlin_moe_w4a16_mxfp4"),
    key=["N", "K", "EM_BUCKET", "BLOCK_SIZE_M", "SWAP_AB"],
    strategy=["align32", "align32", "align32", "align32", "default"],
    flagtune_op_name="fused_marlin_moe_w4a16_mxfp4",
    flagtune_expand_op_name="fused_marlin_moe_w4a16_mxfp4",
)
@triton.jit(do_not_specialize=["num_valid_tokens"])
def _w4a16_mxfp4_moe_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    SWAP_AB: tl.constexpr,
    # Used only as a @libtuner bucket key; keep non-constexpr so Triton reuses
    # compiled cubins across token counts while LibEntry still keys on its value.
    EM_BUCKET,
    FOLD_SCALE: tl.constexpr = False,
):
    BLOCK_SIZE_K_PACK: tl.constexpr = BLOCK_SIZE_K // 8

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        _write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
            SWAP_AB,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_bk = tl.arange(0, BLOCK_SIZE_K_PACK)

    if SWAP_AB:
        a_base = a_ptr + (offs_token[None, :] // top_k * stride_am)
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + offs_bn[:, None] * stride_bn
            + offs_bk[None, :] * stride_bk
        )
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        a_base = a_ptr + (offs_token[:, None] // top_k * stride_am)
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + offs_bk[:, None] * stride_bk
            + offs_bn[None, :] * stride_bn
        )
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    scale_base = b_scale_ptr + off_experts * stride_bse + offs_bn * stride_bsn

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        b_packed = tl.load(b_ptrs)

        # One BLOCK_SIZE_K tile spans BLOCK_SIZE_K/GROUP_SIZE_K (=4) E8M0 groups.
        g0 = k * BLOCK_SIZE_K // GROUP_SIZE_K
        sc0 = tl.load(scale_base + (g0 + 0) * stride_bsg)
        sc1 = tl.load(scale_base + (g0 + 1) * stride_bsg)
        sc2 = tl.load(scale_base + (g0 + 2) * stride_bsg)
        sc3 = tl.load(scale_base + (g0 + 3) * stride_bsg)
        if SWAP_AB:
            s0, s1, s2, s3 = sc0[:, None], sc1[:, None], sc2[:, None], sc3[:, None]
        else:
            s0, s1, s2, s3 = sc0[None, :], sc1[None, :], sc2[None, :], sc3[None, :]

        if FOLD_SCALE:
            bs = _dequant_fp4_bf16_fold(b_packed, s0, s1, s2, s3)
        elif compute_type == tl.float16:
            bs = _dequant_fp4_fp16(b_packed, s0, s1, s2, s3)
        else:
            bs = _dequant_fp4_bf16(b_packed, s0, s1, s2, s3)

        k_logical_base = k * BLOCK_SIZE_K
        # One mma over the whole K tile; the activation is loaded once as a
        # full tile instead of once per sub-tile.
        bs_full = _concat_k(bs, BLOCK_SIZE_N, BLOCK_SIZE_K, SWAP_AB)
        offs_ak_full = tl.arange(0, BLOCK_SIZE_K)
        if SWAP_AB:
            a_full_ptrs = a_base + (k_logical_base + offs_ak_full[:, None]) * stride_ak
            a_full = tl.load(a_full_ptrs, mask=token_mask[None, :], other=0.0)  # (K, M)
            accumulator = tl.dot(bs_full, a_full, acc=accumulator)  # (N, M)
        else:
            a_full_ptrs = a_base + (k_logical_base + offs_ak_full[None, :]) * stride_ak
            a_full = tl.load(a_full_ptrs, mask=token_mask[:, None], other=0.0)  # (M, K)
            accumulator = tl.dot(a_full, bs_full, acc=accumulator)  # (M, N)

        b_ptrs += BLOCK_SIZE_K_PACK * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator = accumulator * (
            moe_weight[None, :] if SWAP_AB else moe_weight[:, None]
        )

    accumulator = accumulator.to(compute_type)

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if SWAP_AB:
        c_ptrs = c_ptr + stride_cm * offs_token[None, :] + stride_cn * offs_cn[:, None]
        c_mask = token_mask[None, :] & (offs_cn[:, None] < N)
    else:
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_marlin_moe_w4a16_mxfp4_gemm_silu"),
    key=["N", "K", "BLOCK_SIZE_M", "SWAP_AB"],
    strategy=["align32", "align32", "align32", "default"],
    flagtune_op_name="fused_marlin_moe_w4a16_mxfp4_gemm_silu",
    flagtune_expand_op_name="fused_marlin_moe_w4a16_mxfp4_gemm_silu",
)
@triton.jit
def _w4a16_mxfp4_moe_gemm_silu_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    APPLY_ROUTER_WEIGHT_BEFORE_SILU: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    SWAP_AB: tl.constexpr,
    FOLD_SCALE: tl.constexpr = False,
):
    BLOCK_SIZE_K_PACK: tl.constexpr = BLOCK_SIZE_K // 8

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        _write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
            SWAP_AB,
        )
        return

    offs_bn_gate = offs_cn % N
    offs_bn_up = offs_bn_gate + N
    offs_bk = tl.arange(0, BLOCK_SIZE_K_PACK)

    if SWAP_AB:
        a_base = a_ptr + (offs_token[None, :] // top_k * stride_am)
        b_ptrs_gate = (
            b_ptr
            + off_experts * stride_be
            + offs_bn_gate[:, None] * stride_bn
            + offs_bk[None, :] * stride_bk
        )
        b_ptrs_up = (
            b_ptr
            + off_experts * stride_be
            + offs_bn_up[:, None] * stride_bn
            + offs_bk[None, :] * stride_bk
        )
        acc_gate = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        a_base = a_ptr + (offs_token[:, None] // top_k * stride_am)
        b_ptrs_gate = (
            b_ptr
            + off_experts * stride_be
            + offs_bk[:, None] * stride_bk
            + offs_bn_gate[None, :] * stride_bn
        )
        b_ptrs_up = (
            b_ptr
            + off_experts * stride_be
            + offs_bk[:, None] * stride_bk
            + offs_bn_up[None, :] * stride_bn
        )
        acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    scale_base_gate = b_scale_ptr + off_experts * stride_bse + offs_bn_gate * stride_bsn
    scale_base_up = b_scale_ptr + off_experts * stride_bse + offs_bn_up * stride_bsn

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        g0 = k * BLOCK_SIZE_K // GROUP_SIZE_K
        sc_gate0 = tl.load(scale_base_gate + (g0 + 0) * stride_bsg)
        sc_gate1 = tl.load(scale_base_gate + (g0 + 1) * stride_bsg)
        sc_gate2 = tl.load(scale_base_gate + (g0 + 2) * stride_bsg)
        sc_gate3 = tl.load(scale_base_gate + (g0 + 3) * stride_bsg)
        sc_up0 = tl.load(scale_base_up + (g0 + 0) * stride_bsg)
        sc_up1 = tl.load(scale_base_up + (g0 + 1) * stride_bsg)
        sc_up2 = tl.load(scale_base_up + (g0 + 2) * stride_bsg)
        sc_up3 = tl.load(scale_base_up + (g0 + 3) * stride_bsg)
        if SWAP_AB:
            sg0, sg1, sg2, sg3 = (
                sc_gate0[:, None],
                sc_gate1[:, None],
                sc_gate2[:, None],
                sc_gate3[:, None],
            )
            su0, su1, su2, su3 = (
                sc_up0[:, None],
                sc_up1[:, None],
                sc_up2[:, None],
                sc_up3[:, None],
            )
        else:
            sg0, sg1, sg2, sg3 = (
                sc_gate0[None, :],
                sc_gate1[None, :],
                sc_gate2[None, :],
                sc_gate3[None, :],
            )
            su0, su1, su2, su3 = (
                sc_up0[None, :],
                sc_up1[None, :],
                sc_up2[None, :],
                sc_up3[None, :],
            )

        b_packed_gate = tl.load(b_ptrs_gate)
        b_packed_up = tl.load(b_ptrs_up)
        if FOLD_SCALE:
            bs_gate = _dequant_fp4_bf16_fold(b_packed_gate, sg0, sg1, sg2, sg3)
            bs_up = _dequant_fp4_bf16_fold(b_packed_up, su0, su1, su2, su3)
        elif compute_type == tl.float16:
            bs_gate = _dequant_fp4_fp16(b_packed_gate, sg0, sg1, sg2, sg3)
            bs_up = _dequant_fp4_fp16(b_packed_up, su0, su1, su2, su3)
        else:
            bs_gate = _dequant_fp4_bf16(b_packed_gate, sg0, sg1, sg2, sg3)
            bs_up = _dequant_fp4_bf16(b_packed_up, su0, su1, su2, su3)

        k_logical_base = k * BLOCK_SIZE_K
        # gate and up each get one mma; the activation is loaded once and
        # shared by both.
        bs_gate_full = _concat_k(bs_gate, BLOCK_SIZE_N, BLOCK_SIZE_K, SWAP_AB)
        bs_up_full = _concat_k(bs_up, BLOCK_SIZE_N, BLOCK_SIZE_K, SWAP_AB)
        offs_ak_full = tl.arange(0, BLOCK_SIZE_K)
        if SWAP_AB:
            a_full_ptrs = a_base + (k_logical_base + offs_ak_full[:, None]) * stride_ak
            a_full = tl.load(a_full_ptrs, mask=token_mask[None, :], other=0.0)
            acc_gate = tl.dot(bs_gate_full, a_full, acc=acc_gate)
            acc_up = tl.dot(bs_up_full, a_full, acc=acc_up)
        else:
            a_full_ptrs = a_base + (k_logical_base + offs_ak_full[None, :]) * stride_ak
            a_full = tl.load(a_full_ptrs, mask=token_mask[:, None], other=0.0)
            acc_gate = tl.dot(a_full, bs_gate_full, acc=acc_gate)
            acc_up = tl.dot(a_full, bs_up_full, acc=acc_up)

        b_ptrs_gate += BLOCK_SIZE_K_PACK * stride_bk
        b_ptrs_up += BLOCK_SIZE_K_PACK * stride_bk

    if APPLY_ROUTER_WEIGHT_BEFORE_SILU:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        routed_weight = moe_weight[None, :] if SWAP_AB else moe_weight[:, None]
        acc_gate = acc_gate * routed_weight
        acc_up = acc_up * routed_weight

    accumulator = (acc_gate * tl.sigmoid(acc_gate)) * acc_up

    accumulator = accumulator.to(compute_type)
    if SWAP_AB:
        c_ptrs = c_ptr + stride_cm * offs_token[None, :] + stride_cn * offs_cn[:, None]
        c_mask = token_mask[None, :] & (offs_cn[:, None] < N)
    else:
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def _invoke_w4a16_mxfp4_moe_gemm(
    A,
    B,
    C,
    B_scale,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    *,
    mul_routed_weight: bool,
    top_k: int,
    block_m: int,
    block_size_k: int,
    group_size: int,
    compute_type,
    swap_ab: bool = False,
    fold_scale: bool = False,
):
    M_a = A.size(0)
    K = A.size(1)
    N = B.size(2)
    EM = sorted_token_ids.size(0)
    if M_a < block_m:
        EM = min(EM, M_a * top_k * block_m)
    em_bucket = 0 if M_a == 1 else EM

    if C.ndim == 3:
        stride_cm = C.stride(1)
        stride_cn = C.stride(2)
    else:
        stride_cm = C.stride(0)
        stride_cn = C.stride(1)

    grid = lambda META: (  # noqa: E731
        triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    _w4a16_mxfp4_moe_gemm_kernel[grid](
        A,
        B,
        C,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        EM,
        A.size(0) * top_k,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        stride_cm,
        stride_cn,
        B_scale.stride(0),
        B_scale.stride(1),
        B_scale.stride(2),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_K=block_size_k,
        GROUP_SIZE_K=group_size,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        SWAP_AB=swap_ab,
        EM_BUCKET=em_bucket,
        FOLD_SCALE=fold_scale,
    )


def _invoke_w4a16_mxfp4_moe_gemm_silu(
    A,
    B,
    C,
    B_scale,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    *,
    apply_router_weight_before_silu: bool,
    top_k: int,
    block_m: int,
    block_size_k: int,
    group_size: int,
    compute_type,
    swap_ab: bool = False,
    fold_scale: bool = False,
):
    M_a = A.size(0)
    K = A.size(1)
    N = C.size(-1)
    EM = sorted_token_ids.size(0)
    if M_a < block_m:
        EM = min(EM, M_a * top_k * block_m)

    grid = lambda META: (  # noqa: E731
        triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    _w4a16_mxfp4_moe_gemm_silu_kernel[grid](
        A,
        B,
        C,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        EM,
        A.size(0) * top_k,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        C.stride(0),
        C.stride(1),
        B_scale.stride(0),
        B_scale.stride(1),
        B_scale.stride(2),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_K=block_size_k,
        GROUP_SIZE_K=group_size,
        APPLY_ROUTER_WEIGHT_BEFORE_SILU=apply_router_weight_before_silu,
        top_k=top_k,
        compute_type=compute_type,
        SWAP_AB=swap_ab,
        FOLD_SCALE=fold_scale,
    )


def fused_marlin_moe_w4a16_mxfp4(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str = "silu",
    group_size: int = MXFP4_GROUP_SIZE,
    apply_router_weight_on_input: bool = False,
    inplace: bool = False,
    swap_ab: bool = True,
) -> torch.Tensor:
    """MXFP4 (W4A16) fused MoE. Weights: w1 (E, 2N, K//2) / w2 (E, K, N//2) uint8,
    two FP4 (E2M1) per byte; scales E8M0 (float8_e8m0fnu), per-32 group."""
    assert activation == "silu"
    assert hidden_states.dtype in (torch.float16, torch.bfloat16)
    assert hidden_states.is_contiguous()
    assert w1.dtype == torch.uint8 and w2.dtype == torch.uint8
    assert w1.stride(-1) == 1 and w2.stride(-1) == 1

    M = hidden_states.size(0)
    K = hidden_states.size(1)
    E = w1.size(0)
    intermediate_size = w1.size(1) // 2
    top_k_num = topk_ids.size(1)

    # BLOCK_SIZE_K=128 keeps tl.dot's K>=16 (K_PACK=16); a tile spans 4 E8M0 groups.
    block_size_k = 128
    assert w1.shape == (E, 2 * intermediate_size, K // 2)
    assert w2.shape == (E, K, intermediate_size // 2)
    assert K % block_size_k == 0
    assert intermediate_size % block_size_k == 0
    assert block_size_k % group_size == 0
    assert w1_scale.shape == (E, 2 * intermediate_size, K // group_size)
    assert w2_scale.shape == (E, K, intermediate_size // group_size)
    assert topk_weights.shape == topk_ids.shape

    compute_type = tl.float16 if hidden_states.dtype == torch.float16 else tl.bfloat16

    w1_packed, w2_packed, w1_scale_packed, w2_scale_packed = w4a16_mxfp4_pack(
        w1,
        w2,
        w1_scale,
        w2_scale,
        hidden_states.dtype,
        block_size_k=block_size_k,
        fold_scale=None,
    )

    # The unfolded layout stores one activation-dtype scale, the folded layout a pair.
    fold_scale = w1_scale_packed.dtype == torch.int32
    policy = _select_w4a16_mxfp4_kernel_policy(
        hidden_states.device,
        M,
        E,
        top_k_num,
        swap_ab,
    )
    block_m = policy.block_m
    use_fused_gemm1_silu = policy.use_fused_gemm1_silu

    cache13_size = M * top_k_num * K
    if not use_fused_gemm1_silu:
        cache13_size = max(cache13_size, M * top_k_num * 2 * intermediate_size)
    cache13 = torch.empty(
        cache13_size, device=hidden_states.device, dtype=hidden_states.dtype
    )
    intermediate_cache1 = None
    if not use_fused_gemm1_silu:
        intermediate_cache1 = cache13[: M * top_k_num * 2 * intermediate_size].view(
            M * top_k_num, 2 * intermediate_size
        )
    intermediate_cache3 = cache13[: M * top_k_num * K].view(M, top_k_num, K)
    intermediate_cache2 = torch.empty(
        (M * top_k_num, intermediate_size),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    sorted_token_ids, expert_ids, num_tokens_post_padded = _align_mxfp4_tokens(
        topk_ids,
        E,
        block_m,
        policy.align_mode,
    )

    if use_fused_gemm1_silu:
        _invoke_w4a16_mxfp4_moe_gemm_silu(
            A=hidden_states,
            B=w1_packed,
            C=intermediate_cache2,
            B_scale=w1_scale_packed,
            topk_weights=topk_weights if apply_router_weight_on_input else None,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            apply_router_weight_before_silu=apply_router_weight_on_input,
            top_k=top_k_num,
            block_m=block_m,
            block_size_k=block_size_k,
            group_size=group_size,
            compute_type=compute_type,
            swap_ab=swap_ab,
            fold_scale=fold_scale,
        )
    else:
        assert intermediate_cache1 is not None
        _invoke_w4a16_mxfp4_moe_gemm(
            A=hidden_states,
            B=w1_packed,
            C=intermediate_cache1,
            B_scale=w1_scale_packed,
            topk_weights=topk_weights if apply_router_weight_on_input else None,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            mul_routed_weight=apply_router_weight_on_input,
            top_k=top_k_num,
            block_m=block_m,
            block_size_k=block_size_k,
            group_size=group_size,
            compute_type=compute_type,
            swap_ab=swap_ab,
            fold_scale=fold_scale,
        )

        gate = intermediate_cache1[:, :intermediate_size]
        up = intermediate_cache1[:, intermediate_size:]
        silu_and_mul_out(gate, up, intermediate_cache2)

    _invoke_w4a16_mxfp4_moe_gemm(
        A=intermediate_cache2,
        B=w2_packed,
        C=intermediate_cache3,
        B_scale=w2_scale_packed,
        topk_weights=topk_weights if not apply_router_weight_on_input else None,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=not apply_router_weight_on_input,
        top_k=1,
        block_m=block_m,
        block_size_k=block_size_k,
        group_size=group_size,
        compute_type=compute_type,
        swap_ab=swap_ab,
        fold_scale=fold_scale,
    )

    out_hidden_states = hidden_states if inplace else torch.empty_like(hidden_states)
    moe_sum(intermediate_cache3, out_hidden_states)
    return out_hidden_states


# ----------------------------------------------------------------------------
# Phase-2 impl: copy of fused_experts_impl but with the dequant shortcut
# removed so the wna16 Triton kernel is actually invoked for W4A16/W8A16.
# ----------------------------------------------------------------------------
def _fused_marlin_moe_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool = False,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    block_shape: Optional[list[int]] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Like fused_experts_impl, but:
      - drops all paths irrelevant to W4A16/W8A16 (no fp8, int8_w8a8, mxfp).
      - REMOVES the `w = w.to(fp16) * scale.unsqueeze(-1)` dequant shortcut.
      - forwards block_shape so the wna16 kernel uses the right group_size.
    """
    assert (
        activation == "silu"
    ), f"Only 'silu' activation is supported, got {activation}"
    assert (
        use_int4_w4a16 or use_int8_w8a16
    ), "_fused_marlin_moe_impl expects a quantized path"

    activation_enum = MoEActivation.from_str(activation)

    # Packed-aware shape check.
    # W4A16 (pack_factor=2): w1.size(2) == K // 2
    # W8A16 (pack_factor=1): w1.size(2) == K
    expected_packed_k = (
        hidden_states.size(1) // 2 if use_int4_w4a16 else hidden_states.size(1)
    )
    assert w1.size(2) == expected_packed_k, (
        f"w1 packed K mismatch: hidden_size={hidden_states.size(1)}, "
        f"use_int4_w4a16={use_int4_w4a16}, expected w1.size(2)={expected_packed_k}, "
        f"got {w1.size(2)}"
    )

    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
    assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]

    num_tokens = hidden_states.size(0)
    E, N, _ = w1.size()
    K = w2.size(1)
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)

    CHUNK_SIZE: int = 16 * 1024
    M = min(num_tokens, CHUNK_SIZE)

    config_dtype = _get_config_dtype_str(
        use_fp8_w8a8=False,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=None,
        dtype=hidden_states.dtype,
    )
    quant_dtype = _get_config_quant_dtype(
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        ocp_mx_scheme=None,
    )

    get_config_func = functools.partial(
        try_get_optimal_moe_config,
        w1.size(),
        w2.size(),
        top_k_num,
        config_dtype,
        block_shape=block_shape,
        E=E,
    )
    config = get_config_func(M)
    config["SPLIT_K"] = 1

    # cache1 and cache3 share memory (non-overlapping lifetime)
    cache13 = torch.empty(
        M * top_k_num * max(N, K),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    intermediate_cache1 = cache13[: M * top_k_num * N].view(M, top_k_num, N)
    intermediate_cache3 = cache13[: M * top_k_num * K].view(M, top_k_num, K)

    activation_out_dim = MoEActivation.adjust_N_for_activation(N, activation_enum)
    intermediate_cache2 = torch.empty(
        (M * top_k_num, activation_out_dim),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )

    if hidden_states.dtype == torch.bfloat16:
        compute_type = tl.bfloat16
    elif hidden_states.dtype == torch.float16:
        compute_type = tl.float16
    elif hidden_states.dtype == torch.float32:
        compute_type = tl.float32
    else:
        raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

    out_hidden_states = hidden_states if inplace else torch.empty_like(hidden_states)

    # ★ Phase-2 KEY DIFFERENCE: the W4A16/W8A16 dequant shortcut that lived
    # here in `fused_experts_impl` is intentionally REMOVED. The wna16
    # Triton kernel will consume INT4 weights + scale directly.

    for chunk in range((num_tokens // CHUNK_SIZE) + 1):
        begin_chunk_idx, end_chunk_idx = (
            chunk * CHUNK_SIZE,
            min((chunk + 1) * CHUNK_SIZE, num_tokens),
        )
        curr_hidden_states = hidden_states[begin_chunk_idx:end_chunk_idx]
        tokens_in_chunk, _ = curr_hidden_states.size()

        if tokens_in_chunk == 0:
            break

        if tokens_in_chunk < CHUNK_SIZE and chunk > 0:
            intermediate_cache1 = intermediate_cache1[:tokens_in_chunk]
            intermediate_cache2 = intermediate_cache2[
                : tokens_in_chunk * topk_ids.size(1)
            ]
            intermediate_cache3 = intermediate_cache3[:tokens_in_chunk]
            config = get_config_func(tokens_in_chunk)
            config["SPLIT_K"] = 1

        curr_topk_ids = topk_ids[begin_chunk_idx:end_chunk_idx]
        curr_topk_weights = topk_weights[begin_chunk_idx:end_chunk_idx]

        # Activation quantization is a no-op for W4A16/W8A16 (no input quant).
        qcurr_hidden_states, a1q_scale = moe_kernel_quantize_input(
            A=curr_hidden_states,
            A_scale=None,
            quant_dtype=quant_dtype,
            per_act_token_quant=per_channel_quant,
            block_shape=block_shape,
            ocp_mx_scheme=None,
        )

        # Use the routed-path (skip the SPARSITY_FACTOR shortcut, which is
        # explicitly disabled for quantized + block_shape configs anyway).
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            curr_topk_ids,
            config["BLOCK_SIZE_M"],
            global_num_experts,
            expert_map,
        )

        # ----- GEMM 1: hidden @ w1  (fused dequant on B inside the kernel) -----
        dispatch_fused_moe_kernel(
            qcurr_hidden_states,
            w1,
            intermediate_cache1,
            a1q_scale,
            w1_scale,
            w1_zp,
            curr_topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            apply_router_weight_on_input,
            top_k_num,
            config,
            compute_type=compute_type,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            block_shape=block_shape,
            B_bias=w1_bias,
        )

        # ----- Activation: SwiGLU = silu(gate) * up -----
        apply_moe_activation(
            activation_enum, intermediate_cache2, intermediate_cache1.view(-1, N)
        )

        qintermediate_cache2, a2q_scale = moe_kernel_quantize_input(
            A=intermediate_cache2,
            A_scale=None,
            quant_dtype=quant_dtype,
            per_act_token_quant=per_channel_quant,
            block_shape=block_shape,
            ocp_mx_scheme=None,
        )

        if expert_map is not None:
            intermediate_cache3.zero_()

        # ----- GEMM 2: act @ w2  (fused dequant on B inside the kernel) -----
        dispatch_fused_moe_kernel(
            qintermediate_cache2,
            w2,
            intermediate_cache3,
            a2q_scale,
            w2_scale,
            w2_zp,
            curr_topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            not apply_router_weight_on_input,
            1,
            config,
            compute_type=compute_type,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            block_shape=block_shape,
            B_bias=w2_bias,
        )

        # ----- Reduce: sum topk-weighted expert outputs back per token -----
        moe_sum(
            intermediate_cache3.view(*intermediate_cache3.size()),
            out_hidden_states[begin_chunk_idx:end_chunk_idx],
        )

    return out_hidden_states


# Native INT8/FP8 W8A16 implementation.


@dataclass
class _W8A16Config:
    """Native W8A16 precision and groupwise quantization metadata."""

    use_fp8: bool
    group_size: int
    use_packed_int8: bool = False


@triton.jit
def _dequant_w8a16_int8_packed(q, scale, compute_type: tl.constexpr):
    """Decode four native UINT8 codes; no persistent Marlin repacking is needed."""
    scales = tl.broadcast_to(scale.to(compute_type), q.shape)
    if compute_type == tl.bfloat16:
        # Place each byte in an FP32 mantissa, subtract the bias, then pack BF16.
        return tl.inline_asm_elementwise(
            """{
            .reg .b32 f0, f1, f2, f3, p0, p1;
            prmt.b32 f0, $2, 0x4b000000, 0x7650;
            prmt.b32 f1, $2, 0x4b000000, 0x7651;
            prmt.b32 f2, $2, 0x4b000000, 0x7652;
            prmt.b32 f3, $2, 0x4b000000, 0x7653;
            sub.f32 f0, f0, 0f4b000080;
            sub.f32 f1, f1, 0f4b000080;
            sub.f32 f2, f2, 0f4b000080;
            sub.f32 f3, f3, 0f4b000080;
            prmt.b32 p0, f0, f1, 0x7632;
            prmt.b32 p1, f2, f3, 0x7632;
            mul.bf16x2 $0, p0, $3;
            mul.bf16x2 $1, p1, $4;
            }""",
            constraints="=r,=r,r,r,r",
            args=[q.to(tl.uint8), scales],
            dtype=tl.bfloat16,
            is_pure=True,
            pack=4,
        )
    else:
        return tl.inline_asm_elementwise(
            """{
            .reg .b32 p0, p1, bias;
            prmt.b32 p0, $2, 0x64646464, 0x5150;
            prmt.b32 p1, $2, 0x64646464, 0x5352;
            mov.b32 bias, 0x64806480;
            sub.f16x2 p0, p0, bias;
            sub.f16x2 p1, p1, bias;
            mul.f16x2 $0, p0, $3;
            mul.f16x2 $1, p1, $4;
            }""",
            constraints="=r,=r,r,r,r",
            args=[q.to(tl.uint8), scales],
            dtype=tl.float16,
            is_pure=True,
            pack=4,
        )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_marlin_moe_w8a16_int8_gemv"),
    key=["N", "K", "H", "TOP_K", "GATE"],
    reset_to_zero=["OUT"],
)
@triton.jit
def _w8a16_int8_route_gemv(
    A,
    W,
    S,
    IDS,
    ROUTE_WEIGHTS,
    INTER,
    OUT,
    N: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    STRIDE_WE: tl.constexpr,
    STRIDE_SE: tl.constexpr,
    STRIDE_SN: tl.constexpr,
    STRIDE_SK: tl.constexpr,
    GATE: tl.constexpr,
    ZERO_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """Decode-only route GEMV, shared by gate/SwiGLU and atomic down stages."""
    tl.static_assert(BLOCK_N <= 128 and BLOCK_K == 128)
    tl.static_assert(K % BLOCK_K == 0)
    route, tile = tl.program_id(0), tl.program_id(1)
    expert = tl.load(IDS + route).to(tl.int64)
    rows = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    if GATE:
        acc_up = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
        a_ptr = A
    else:
        a_ptr = A + route * K
    for start in tl.range(0, K, BLOCK_K, loop_unroll_factor=UNROLL):
        kk = start + ks
        a = tl.load(a_ptr + kk).to(tl.float32)
        q = tl.load(
            W + expert * STRIDE_WE + rows[:, None] * K + kk[None, :],
            rows[:, None] < N,
            other=128,
        )
        scale = tl.load(
            S + expert * STRIDE_SE + rows * STRIDE_SN + start // 128 * STRIDE_SK,
            rows < N,
            other=0,
        )
        b = _dequant_w8a16_int8_packed(q, scale[:, None], A.dtype.element_ty)
        acc = tl.fma(b.to(tl.float32), a[None, :], acc)
        if GATE:
            q_up = tl.load(
                W + expert * STRIDE_WE + (rows[:, None] + N) * K + kk[None, :],
                rows[:, None] < N,
                other=128,
            )
            scale_up = tl.load(
                S
                + expert * STRIDE_SE
                + (rows + N) * STRIDE_SN
                + start // 128 * STRIDE_SK,
                rows < N,
                other=0,
            )
            b_up = _dequant_w8a16_int8_packed(
                q_up, scale_up[:, None], A.dtype.element_ty
            )
            acc_up = tl.fma(b_up.to(tl.float32), a[None, :], acc_up)
    values = tl.sum(acc, 1)
    if GATE:
        up = tl.sum(acc_up, 1)
        weight = tl.load(ROUTE_WEIGHTS + route).to(tl.float32)
        values = values * tl.sigmoid(values) * up * weight
        tl.store(INTER + route * N + rows, values.to(INTER.dtype.element_ty), rows < N)
        if route == 0:
            zeros = tile * ZERO_BLOCK + tl.arange(0, ZERO_BLOCK)
            tl.store(OUT + zeros, 0.0, zeros < H)
    else:
        tl.atomic_add(OUT + rows, values.to(OUT.dtype.element_ty), rows < N)


def _launch_w8a16_int8_gemv(x, w1, w2, s1, s2, weights, ids, output):
    h, intermediate, top_k = x.shape[1], w2.shape[2], ids.shape[1]
    inter = torch.empty((top_k, intermediate), dtype=x.dtype, device=x.device)
    # Every configured N tile is <=128, so the first route covers all output zeros.
    zero_block = triton.next_power_of_2(triton.cdiv(h, triton.cdiv(intermediate, 128)))
    _w8a16_int8_route_gemv[
        lambda meta: (top_k, triton.cdiv(intermediate, meta["BLOCK_N"]))
    ](
        x,
        w1,
        s1,
        ids,
        weights,
        inter,
        output,
        N=intermediate,
        K=h,
        H=h,
        TOP_K=top_k,
        STRIDE_WE=w1.stride(0),
        STRIDE_SE=s1.stride(0),
        STRIDE_SN=s1.stride(1),
        STRIDE_SK=s1.stride(2),
        GATE=True,
        ZERO_BLOCK=zero_block,
    )
    _w8a16_int8_route_gemv[lambda meta: (top_k, triton.cdiv(h, meta["BLOCK_N"]))](
        inter,
        w2,
        s2,
        ids,
        weights,
        inter,
        output,
        N=h,
        K=intermediate,
        H=h,
        TOP_K=top_k,
        STRIDE_WE=w2.stride(0),
        STRIDE_SE=s2.stride(0),
        STRIDE_SN=s2.stride(1),
        STRIDE_SK=s2.stride(2),
        GATE=False,
        ZERO_BLOCK=1,
    )


def _with_hoist_off(configs):
    """Add the pipelined candidates once more with ``pipeline_hoist_copy`` off.

    Issuing the next block's prefetch before the WGMMA wait costs registers;
    on the FP8 down kernel at 3 stages that lowers the occupancy, and whether
    the hoist pays off depends on the shape (H20: faster at T >= 256, slower on
    a Mixtral-8x7B decode shape), so the tuning library decides per shape.
    Every candidate carries the key so the persisted tuning table has one
    column set.
    """
    off = pipeline_options(pipeline_hoist_copy=False)
    if not off:
        return configs

    def with_option(c, value):
        return triton.Config(
            dict(c.kwargs, pipeline_hoist_copy=value),
            num_warps=c.num_warps,
            num_stages=c.num_stages,
        )

    return [with_option(c, True) for c in configs] + [
        with_option(c, False) for c in configs if c.num_stages >= 2
    ]


_W8A16_HOPPER_SINGLE_STAGE = frozenset(
    f"fused_marlin_moe_w8a16_{name}"
    for name in (
        "int8_gateup_silu",
        "int8_unified",
        "fp8_gateup_silu",
        "fp8_down",
        "fp8_unified",
    )
)


def _w8a16_compatible_configs(configs, is_hopper, config_name):
    """Exclude unsafe Hopper pipelines without changing other kernel tables."""
    if not is_hopper or config_name not in _W8A16_HOPPER_SINGLE_STAGE:
        return configs
    compatible = [config for config in configs if config.num_stages == 1]
    if not compatible:
        raise NotImplementedError(
            "Hopper W8A16 requires single-stage tuning candidates"
        )
    return compatible


def _w8a16_tuned_kernel(kernel, config_name, key, hoist_dimension=False, **kwargs):
    """Share JIT bodies while keeping each precision's library tuning cache."""
    is_hopper = (
        runtime.device.vendor_name == "nvidia" and BackendArchEvent().arch == "hopper"
    )
    configs = _w8a16_compatible_configs(
        runtime.get_tuned_config(config_name), is_hopper, config_name
    )
    # Filter before hoist expansion and LibTuner construction: configs_hash then
    # prevents reuse of a persisted winner from the unsafe candidate set.
    if hoist_dimension:
        configs = _with_hoist_off(configs)
    return libentry()(libtuner(configs=configs, key=key, **kwargs)(kernel))


@triton.jit
def fused_moe_kernel_w8a16_gateup(
    A,
    W1_q,
    W1_scales,
    W1_zp,
    GATEUP,
    sorted_token_ids,
    expert_ids_per_block,
    M_padded,
    T,
    Nw1,
    H,
    stride_a_t,
    stride_a_k,
    stride_w1_e,
    stride_w1_n,
    stride_w1_k,
    stride_s_e,
    stride_s_n,
    stride_s_k,
    stride_zp_e,
    stride_zp_n,
    stride_zp_k,
    stride_gu_m,
    stride_gu_n,
    group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    has_zp: tl.constexpr,
    use_fp8_w8a16: tl.constexpr,
    SWAP_AB: tl.constexpr,
    compute_type: tl.constexpr,
    USE_PACKED_INT8: tl.constexpr = False,
):
    """gate_up = W1[expert] @ x, written to GATEUP[dispatch_idx, :]. Full N coverage.

    FP8 codes are exact in A16; apply the constant group scale after each dot.
    """
    tl.static_assert(128 % BLOCK_SIZE_K == 0, "W8A16 contraction tiles must divide 128")
    tl.static_assert(
        group_size % BLOCK_SIZE_K == 0, "W8A16 groups must align with contraction tiles"
    )
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    block_start = pid_m * BLOCK_SIZE_M
    if block_start >= M_padded:
        return
    offs_m = block_start + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = offs_n < Nw1
    token_ids = tl.load(sorted_token_ids + offs_m).to(tl.int64)
    token_mask = token_ids < T
    expert_id = tl.load(expert_ids_per_block + pid_m).to(tl.int64)
    if expert_id < 0:
        tl.store(
            GATEUP + offs_m[:, None] * stride_gu_m + offs_n[None, :] * stride_gu_n,
            0.0,
            mask=n_mask[None, :],
        )
        return
    if SWAP_AB:
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    for k_start in range(0, H, BLOCK_SIZE_K):
        k_indices = k_start + offs_k
        if SWAP_AB:
            a = tl.load(
                A + token_ids[None, :] * stride_a_t + k_indices[:, None] * stride_a_k,
                mask=token_mask[None, :],
                other=0.0,
            )
        else:
            a = tl.load(
                A + token_ids[:, None] * stride_a_t + k_indices[None, :] * stride_a_k,
                mask=token_mask[:, None],
                other=0.0,
            )
        b_int = tl.load(
            W1_q
            + expert_id * stride_w1_e
            + offs_n[:, None] * stride_w1_n
            + k_indices[None, :] * stride_w1_k,
            mask=n_mask[:, None],
            other=0.0 if use_fp8_w8a16 else 128,
        )
        if not USE_PACKED_INT8:
            b_int = b_int.to(tl.float32)
        group_idx = k_start // group_size
        s = tl.load(
            W1_scales
            + expert_id * stride_s_e
            + offs_n * stride_s_n
            + group_idx * stride_s_k,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)
        if use_fp8_w8a16:
            if SWAP_AB:
                accumulator += tl.dot(b_int.to(a.dtype), a) * s[:, None]
            else:
                accumulator += tl.dot(a, tl.trans(b_int.to(a.dtype))) * s[None, :]
        elif has_zp:
            zp = tl.load(
                W1_zp
                + expert_id * stride_zp_e
                + offs_n * stride_zp_n
                + group_idx * stride_zp_k,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            b_deq = (b_int - zp[:, None]) * s[:, None]
            if SWAP_AB:
                accumulator += tl.dot(b_deq.to(a.dtype), a)
            else:
                accumulator += tl.dot(a, tl.trans(b_deq.to(a.dtype)))
        else:
            if USE_PACKED_INT8:
                b_deq = _dequant_w8a16_int8_packed(b_int, s[:, None], compute_type)
            else:
                b_deq = tl.fma(b_int, s[:, None], -128.0 * s[:, None])
            if SWAP_AB:
                accumulator += tl.dot(b_deq.to(a.dtype), a)
            else:
                accumulator += tl.dot(a, tl.trans(b_deq.to(a.dtype)))
    if SWAP_AB:
        out_ptrs = (
            GATEUP + offs_m[None, :] * stride_gu_m + offs_n[:, None] * stride_gu_n
        )
        out_mask = n_mask[:, None]
    else:
        out_ptrs = (
            GATEUP + offs_m[:, None] * stride_gu_m + offs_n[None, :] * stride_gu_n
        )
        out_mask = n_mask[None, :]
    tl.store(out_ptrs, accumulator.to(compute_type), mask=out_mask)


@triton.jit
def fused_moe_kernel_w8a16_gateup_silu(
    A,
    W1_q,
    W1_scales,
    W1_zp,
    INTER,
    sorted_token_ids,
    expert_ids_per_block,
    sorted_weights,
    M_padded,
    T,
    I,
    H,
    stride_a_t,
    stride_a_k,
    stride_w1_e,
    stride_w1_n,
    stride_w1_k,
    stride_s_e,
    stride_s_n,
    stride_s_k,
    stride_zp_e,
    stride_zp_n,
    stride_zp_k,
    stride_inter_m,
    stride_inter_n,
    group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    has_zp: tl.constexpr,
    use_fp8_w8a16: tl.constexpr,
    APPLY_ROUTED_WEIGHT: tl.constexpr,
    SWAP_AB: tl.constexpr,
    STORE_PADDED: tl.constexpr,
    compute_type: tl.constexpr,
    USE_PACKED_INT8: tl.constexpr = False,
):
    """Fused gate/up and SwiGLU; write only the intermediate projection."""
    tl.static_assert(128 % BLOCK_SIZE_K == 0, "W8A16 contraction tiles must divide 128")
    tl.static_assert(
        group_size % BLOCK_SIZE_K == 0, "W8A16 groups must align with contraction tiles"
    )
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    block_start = pid_m * BLOCK_SIZE_M
    if block_start >= M_padded:
        return
    offs_m = block_start + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = offs_n < I
    up_offs_n = offs_n + I
    token_ids = tl.load(sorted_token_ids + offs_m).to(tl.int64)
    token_mask = token_ids < T
    expert_id = tl.load(expert_ids_per_block + pid_m).to(tl.int64)
    if expert_id < 0:
        return
    if SWAP_AB:
        gate_acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
        up_acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        gate_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        up_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    for k_start in range(0, H, BLOCK_SIZE_K):
        k_indices = k_start + offs_k
        if SWAP_AB:
            a = tl.load(
                A + token_ids[None, :] * stride_a_t + k_indices[:, None] * stride_a_k,
                mask=token_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
        else:
            a = tl.load(
                A + token_ids[:, None] * stride_a_t + k_indices[None, :] * stride_a_k,
                mask=token_mask[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
        b_int_gate = tl.load(
            W1_q
            + expert_id * stride_w1_e
            + offs_n[:, None] * stride_w1_n
            + k_indices[None, :] * stride_w1_k,
            mask=n_mask[:, None],
            other=0.0 if use_fp8_w8a16 else 128,
            eviction_policy="evict_first",
        )
        b_int_up = tl.load(
            W1_q
            + expert_id * stride_w1_e
            + up_offs_n[:, None] * stride_w1_n
            + k_indices[None, :] * stride_w1_k,
            mask=n_mask[:, None],
            other=0.0 if use_fp8_w8a16 else 128,
            eviction_policy="evict_first",
        )
        if not USE_PACKED_INT8:
            b_int_gate = b_int_gate.to(tl.float32)
            b_int_up = b_int_up.to(tl.float32)
        group_idx = k_start // group_size
        s_gate = tl.load(
            W1_scales
            + expert_id * stride_s_e
            + offs_n * stride_s_n
            + group_idx * stride_s_k,
            mask=n_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s_up = tl.load(
            W1_scales
            + expert_id * stride_s_e
            + up_offs_n * stride_s_n
            + group_idx * stride_s_k,
            mask=n_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if has_zp:
            zp_gate = tl.load(
                W1_zp
                + expert_id * stride_zp_e
                + offs_n * stride_zp_n
                + group_idx * stride_zp_k,
                mask=n_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            zp_up = tl.load(
                W1_zp
                + expert_id * stride_zp_e
                + up_offs_n * stride_zp_n
                + group_idx * stride_zp_k,
                mask=n_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            b_deq_gate = (b_int_gate - zp_gate[:, None]) * s_gate[:, None]
            b_deq_up = (b_int_up - zp_up[:, None]) * s_up[:, None]
        elif use_fp8_w8a16:
            b_deq_gate = b_int_gate * s_gate[:, None]
            b_deq_up = b_int_up * s_up[:, None]
        else:
            if USE_PACKED_INT8:
                b_deq_gate = _dequant_w8a16_int8_packed(
                    b_int_gate, s_gate[:, None], compute_type
                )
                b_deq_up = _dequant_w8a16_int8_packed(
                    b_int_up, s_up[:, None], compute_type
                )
            else:
                b_deq_gate = tl.fma(
                    b_int_gate, s_gate[:, None], -128.0 * s_gate[:, None]
                )
                b_deq_up = tl.fma(b_int_up, s_up[:, None], -128.0 * s_up[:, None])
        if SWAP_AB:
            gate_acc += tl.dot(b_deq_gate.to(a.dtype), a)
            up_acc += tl.dot(b_deq_up.to(a.dtype), a)
        else:
            gate_acc += tl.dot(a, tl.trans(b_deq_gate.to(a.dtype)))
            up_acc += tl.dot(a, tl.trans(b_deq_up.to(a.dtype)))
    silu_gate = gate_acc * tl.sigmoid(gate_acc)
    result = silu_gate * up_acc
    if APPLY_ROUTED_WEIGHT:
        weights = tl.load(sorted_weights + offs_m, mask=token_mask, other=0.0).to(
            tl.float32
        )
        result = result * (weights[None, :] if SWAP_AB else weights[:, None])
    if SWAP_AB:
        out_ptrs = (
            INTER + offs_m[None, :] * stride_inter_m + offs_n[:, None] * stride_inter_n
        )
        out_mask = token_mask[None, :] & n_mask[:, None]
    else:
        out_ptrs = (
            INTER + offs_m[:, None] * stride_inter_m + offs_n[None, :] * stride_inter_n
        )
        out_mask = (
            n_mask[None, :] if STORE_PADDED else token_mask[:, None] & n_mask[None, :]
        )
    tl.store(out_ptrs, result.to(compute_type), mask=out_mask)


@triton.jit
def fused_moe_kernel_w8a16_down(
    INTER,
    W2_q,
    W2_scales,
    W2_zp,
    OUT,
    sorted_token_ids,
    expert_ids_per_block,
    topk_weights,
    M_padded,
    T,
    H,
    I,
    stride_inter_m,
    stride_inter_k,
    stride_w2_e,
    stride_w2_n,
    stride_w2_k,
    stride_s_e,
    stride_s_n,
    stride_s_k,
    stride_zp_e,
    stride_zp_n,
    stride_zp_k,
    stride_out_t,
    stride_out_n,
    group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    has_zp: tl.constexpr,
    use_fp8_w8a16: tl.constexpr,
    DOWN_GRID_N_FIRST: tl.constexpr,
    INTER_PREWEIGHTED: tl.constexpr,
    SMALL_TOKEN_MXQ_PATH: tl.constexpr,
    SWAP_AB: tl.constexpr,
    compute_type: tl.constexpr,
    USE_PACKED_INT8: tl.constexpr = False,
):
    """y = W2[expert] @ intermediate, output[token] += weight * y. Full H coverage."""
    tl.static_assert(128 % BLOCK_SIZE_K == 0, "W8A16 contraction tiles must divide 128")
    tl.static_assert(
        group_size % BLOCK_SIZE_K == 0, "W8A16 groups must align with contraction tiles"
    )
    if DOWN_GRID_N_FIRST:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    block_start = pid_m * BLOCK_SIZE_M
    if block_start >= M_padded:
        return
    offs_m = block_start + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    token_ids = tl.load(sorted_token_ids + offs_m).to(tl.int64)
    token_mask = token_ids < T
    expert_id = tl.load(expert_ids_per_block + pid_m).to(tl.int64)
    if expert_id < 0:
        return
    n_mask = offs_n < H
    if SWAP_AB:
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    for k_start in range(0, I, BLOCK_SIZE_K):
        k_indices = k_start + offs_k
        if SWAP_AB:
            a_ptrs = (
                INTER
                + offs_m[None, :] * stride_inter_m
                + k_indices[:, None] * stride_inter_k
            )
            a_mask = token_mask[None, :]
        else:
            a_ptrs = (
                INTER
                + offs_m[:, None] * stride_inter_m
                + k_indices[None, :] * stride_inter_k
            )
            a_mask = token_mask[:, None]
        if SMALL_TOKEN_MXQ_PATH:
            a = tl.load(a_ptrs, mask=a_mask, other=0.0, eviction_policy="evict_last")
            b_int = tl.load(
                W2_q
                + expert_id * stride_w2_e
                + offs_n[:, None] * stride_w2_n
                + k_indices[None, :] * stride_w2_k,
                mask=n_mask[:, None],
                other=0.0 if use_fp8_w8a16 else 128,
                eviction_policy="evict_first",
            )
        else:
            a = tl.load(a_ptrs, mask=a_mask, other=0.0, eviction_policy="evict_first")
            b_int = tl.load(
                W2_q
                + expert_id * stride_w2_e
                + offs_n[:, None] * stride_w2_n
                + k_indices[None, :] * stride_w2_k,
                mask=n_mask[:, None],
                other=0.0 if use_fp8_w8a16 else 128,
                eviction_policy="evict_last",
            )
        if not USE_PACKED_INT8:
            b_int = b_int.to(tl.float32)
        group_idx = k_start // group_size
        if SMALL_TOKEN_MXQ_PATH:
            s = tl.load(
                W2_scales
                + expert_id * stride_s_e
                + offs_n * stride_s_n
                + group_idx * stride_s_k,
                mask=n_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        else:
            s = tl.load(
                W2_scales
                + expert_id * stride_s_e
                + offs_n * stride_s_n
                + group_idx * stride_s_k,
                mask=n_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
        if use_fp8_w8a16 and SMALL_TOKEN_MXQ_PATH:
            if SWAP_AB:
                accumulator += tl.dot(b_int.to(a.dtype), a) * s[:, None]
            else:
                accumulator += tl.dot(a, tl.trans(b_int.to(a.dtype))) * s[None, :]
        elif has_zp:
            if SMALL_TOKEN_MXQ_PATH:
                zp = tl.load(
                    W2_zp
                    + expert_id * stride_zp_e
                    + offs_n * stride_zp_n
                    + group_idx * stride_zp_k,
                    mask=n_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                zp = tl.load(
                    W2_zp
                    + expert_id * stride_zp_e
                    + offs_n * stride_zp_n
                    + group_idx * stride_zp_k,
                    mask=n_mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
            b_deq = (b_int - zp[:, None]) * s[:, None]
            if SWAP_AB:
                accumulator += tl.dot(b_deq.to(a.dtype), a)
            else:
                accumulator += tl.dot(a, tl.trans(b_deq.to(a.dtype)))
        elif use_fp8_w8a16:
            b_deq = b_int * s[:, None]
            if SWAP_AB:
                accumulator += tl.dot(b_deq.to(a.dtype), a)
            else:
                accumulator += tl.dot(a, tl.trans(b_deq.to(a.dtype)))
        else:
            if USE_PACKED_INT8:
                b_deq = _dequant_w8a16_int8_packed(b_int, s[:, None], compute_type)
            else:
                b_deq = tl.fma(b_int, s[:, None], -128.0 * s[:, None])
            if SWAP_AB:
                accumulator += tl.dot(b_deq.to(a.dtype), a)
            else:
                accumulator += tl.dot(a, tl.trans(b_deq.to(a.dtype)))
    if not INTER_PREWEIGHTED:
        weights = tl.load(topk_weights + offs_m, mask=token_mask, other=0.0).to(
            tl.float32
        )
        accumulator = accumulator * (weights[None, :] if SWAP_AB else weights[:, None])
    if SWAP_AB:
        out_ptrs = (
            OUT + token_ids[None, :] * stride_out_t + offs_n[:, None] * stride_out_n
        )
        out_mask = token_mask[None, :] & n_mask[:, None]
    else:
        out_ptrs = (
            OUT + token_ids[:, None] * stride_out_t + offs_n[None, :] * stride_out_n
        )
        out_mask = token_mask[:, None] & n_mask[None, :]
    tl.atomic_add(out_ptrs, accumulator.to(compute_type), mask=out_mask)


@triton.jit
def fused_moe_kernel_w8a16_unified_moe(
    A,
    W1_q,
    W1_scales,
    W1_zp,
    W2_q,
    W2_scales,
    W2_zp,
    OUT,
    sorted_token_ids,
    expert_ids_per_block,
    topk_weights,
    M_padded,
    T,
    I,
    H,
    stride_a_t,
    stride_a_k,
    stride_w1_e,
    stride_w1_n,
    stride_w1_k,
    stride_s1_e,
    stride_s1_n,
    stride_s1_k,
    stride_zp1_e,
    stride_zp1_n,
    stride_zp1_k,
    stride_w2_e,
    stride_w2_n,
    stride_w2_k,
    stride_s2_e,
    stride_s2_n,
    stride_s2_k,
    stride_zp2_e,
    stride_zp2_n,
    stride_zp2_k,
    stride_out_t,
    stride_out_n,
    group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_I_TILE: tl.constexpr,
    BLOCK_K_H: tl.constexpr,
    has_zp_w1: tl.constexpr,
    has_zp_w2: tl.constexpr,
    use_fp8_w8a16: tl.constexpr,
    compute_type: tl.constexpr,
):
    """One launch: BSM-matched SwiGLU MoE without materializing ``(M_padded, I)`` in HBM.

    Grid **(num_blocks_m, I_tiles)** — same contract as ``gateup_silu``: each CTA owns one
    ``(m_block, i_tile)``, runs **one** reduction over ``H`` for gate/up, then applies W2
    across ``H`` output tiles via ``atomic_add`` (same as split down, without intermediate
    write/read).
    """
    tl.static_assert(128 % BLOCK_K_H == 0, "W8A16 contraction tiles must divide 128")
    tl.static_assert(
        group_size % BLOCK_K_H == 0, "W8A16 groups must align with contraction tiles"
    )
    tl.static_assert(128 % BLOCK_I_TILE == 0, "W8A16 contraction tiles must divide 128")
    tl.static_assert(
        group_size % BLOCK_I_TILE == 0, "W8A16 groups must align with contraction tiles"
    )
    pid_m = tl.program_id(0)
    pid_i = tl.program_id(1)
    block_start = pid_m * BLOCK_SIZE_M
    if block_start >= M_padded:
        return
    offs_m = block_start + tl.arange(0, BLOCK_SIZE_M)
    offs_i = pid_i * BLOCK_I_TILE + tl.arange(0, BLOCK_I_TILE)
    i_mask = offs_i < I
    up_offs_i = offs_i + I
    token_ids = tl.load(sorted_token_ids + offs_m).to(tl.int64)
    token_mask = token_ids < T
    expert_id = tl.load(expert_ids_per_block + pid_m).to(tl.int64)
    if expert_id < 0:
        return
    weights_row = tl.load(topk_weights + offs_m, mask=token_mask, other=0.0).to(
        tl.float32
    )
    offs_k_h = tl.arange(0, BLOCK_K_H)
    gate_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_I_TILE), dtype=tl.float32)
    up_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_I_TILE), dtype=tl.float32)
    for k_start in range(0, H, BLOCK_K_H):
        k_indices = k_start + offs_k_h
        a = tl.load(
            A + token_ids[:, None] * stride_a_t + k_indices[None, :] * stride_a_k,
            mask=token_mask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        b_int_gate = tl.load(
            W1_q
            + expert_id * stride_w1_e
            + offs_i[:, None] * stride_w1_n
            + k_indices[None, :] * stride_w1_k,
            mask=i_mask[:, None],
            other=0.0 if use_fp8_w8a16 else 128,
            eviction_policy="evict_first",
        ).to(tl.float32)
        b_int_up = tl.load(
            W1_q
            + expert_id * stride_w1_e
            + up_offs_i[:, None] * stride_w1_n
            + k_indices[None, :] * stride_w1_k,
            mask=i_mask[:, None],
            other=0.0 if use_fp8_w8a16 else 128,
            eviction_policy="evict_first",
        ).to(tl.float32)
        group_idx = k_start // group_size
        s_gate = tl.load(
            W1_scales
            + expert_id * stride_s1_e
            + offs_i * stride_s1_n
            + group_idx * stride_s1_k,
            mask=i_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        s_up = tl.load(
            W1_scales
            + expert_id * stride_s1_e
            + up_offs_i * stride_s1_n
            + group_idx * stride_s1_k,
            mask=i_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        if use_fp8_w8a16:
            gate_acc += tl.dot(a, tl.trans(b_int_gate.to(a.dtype))) * s_gate[None, :]
            up_acc += tl.dot(a, tl.trans(b_int_up.to(a.dtype))) * s_up[None, :]
        elif has_zp_w1:
            zp_gate = tl.load(
                W1_zp
                + expert_id * stride_zp1_e
                + offs_i * stride_zp1_n
                + group_idx * stride_zp1_k,
                mask=i_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            zp_up = tl.load(
                W1_zp
                + expert_id * stride_zp1_e
                + up_offs_i * stride_zp1_n
                + group_idx * stride_zp1_k,
                mask=i_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            b_deq_gate = (b_int_gate - zp_gate[:, None]) * s_gate[:, None]
            b_deq_up = (b_int_up - zp_up[:, None]) * s_up[:, None]
            gate_acc += tl.dot(a, tl.trans(b_deq_gate.to(a.dtype)))
            up_acc += tl.dot(a, tl.trans(b_deq_up.to(a.dtype)))
        else:
            b_deq_gate = (b_int_gate - 128.0) * s_gate[:, None]
            b_deq_up = (b_int_up - 128.0) * s_up[:, None]
            gate_acc += tl.dot(a, tl.trans(b_deq_gate.to(a.dtype)))
            up_acc += tl.dot(a, tl.trans(b_deq_up.to(a.dtype)))
    silu_gate = gate_acc * tl.sigmoid(gate_acc)
    inter = silu_gate * up_acc
    inter = inter * weights_row[:, None]
    inter_typed = inter.to(compute_type)
    k_indices_i = offs_i
    group_idx_i = pid_i * BLOCK_I_TILE // group_size
    num_h_tiles = (H + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N
    for h_tile_idx in range(num_h_tiles):
        offs_n = h_tile_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        n_mask = offs_n < H
        b_int = tl.load(
            W2_q
            + expert_id * stride_w2_e
            + offs_n[:, None] * stride_w2_n
            + k_indices_i[None, :] * stride_w2_k,
            mask=n_mask[:, None],
            other=0.0 if use_fp8_w8a16 else 128,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s2 = tl.load(
            W2_scales
            + expert_id * stride_s2_e
            + offs_n * stride_s2_n
            + group_idx_i * stride_s2_k,
            mask=n_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        if use_fp8_w8a16:
            partial = (
                tl.dot(inter_typed, tl.trans(b_int.to(inter_typed.dtype))) * s2[None, :]
            )
        elif has_zp_w2:
            zp2 = tl.load(
                W2_zp
                + expert_id * stride_zp2_e
                + offs_n * stride_zp2_n
                + group_idx_i * stride_zp2_k,
                mask=n_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            b_deq = (b_int - zp2[:, None]) * s2[:, None]
            partial = tl.dot(inter_typed, tl.trans(b_deq.to(inter_typed.dtype)))
        else:
            b_deq = (b_int - 128.0) * s2[:, None]
            partial = tl.dot(inter_typed, tl.trans(b_deq.to(inter_typed.dtype)))
        out_ptrs = (
            OUT + token_ids[:, None] * stride_out_t + offs_n[None, :] * stride_out_n
        )
        out_mask = token_mask[:, None] & n_mask[None, :]
        tl.atomic_add(out_ptrs, partial.to(compute_type), mask=out_mask)


def _prune_w8a16_int8_gateup_configs(configs, named_args, **kwargs):
    if not {**named_args, **kwargs}.get("USE_PACKED_INT8", False):
        return [config for config in configs if config.kwargs["BLOCK_SIZE_K"] <= 64]
    return configs


def _prune_w8a16_fp8_down_configs(configs, named_args, **kwargs):
    """Drop the deeper pipelines of the FP8 down kernel where they cannot pay.

    With at most 16 tokens and a K loop of at most four iterations
    (DeepSeek-V4-Flash, I=256) the operator is slower with a deeper pipeline
    than with one stage, although the kernel alone times faster: 0.83x at
    T=2, 0.97x at T=4, 0.99x at T=8 and T=16 on H20. Longer loops (I >= 768)
    gain 2-8% at the same token counts and keep every candidate.
    """
    args = {**named_args, **kwargs}
    if args["T"] > 16:
        return configs
    return [
        config
        for config in configs
        if config.num_stages == 1
        or triton.cdiv(args["I"], config.kwargs["BLOCK_SIZE_K"]) > 4
    ]


# Share kernel bodies while tuning INT8 and FP8 independently. The tuning
# library picks the stage count per shape; on FP8 decode shapes the deeper
# pipelines pay off. INT8 down has no candidate above one stage: deeper stages
# measured 0.66-0.77x (T <= 64) on H20. INT8 gateup_silu keeps the three-stage
# candidates of its tuned table, which the tuner rejects per shape where they
# lose (0.94x on Mixtral-8x7B T=4).
_fused_moe_kernel_w8a16_gateup_fp8 = _w8a16_tuned_kernel(
    fused_moe_kernel_w8a16_gateup,
    "fused_marlin_moe_w8a16_fp8_gateup",
    key=["BLOCK_SIZE_M", "M_padded", "Nw1", "H", "T"],
)

_fused_moe_kernel_w8a16_gateup_silu_fp8 = _w8a16_tuned_kernel(
    fused_moe_kernel_w8a16_gateup_silu,
    "fused_marlin_moe_w8a16_fp8_gateup_silu",
    key=["BLOCK_SIZE_M", "M_padded", "I", "H", "T"],
)

_fused_moe_kernel_w8a16_down_fp8 = _w8a16_tuned_kernel(
    fused_moe_kernel_w8a16_down,
    "fused_marlin_moe_w8a16_fp8_down",
    key=["BLOCK_SIZE_M", "M_padded", "H", "I", "T", "SMALL_TOKEN_MXQ_PATH"],
    hoist_dimension=True,
    prune_configs_by={"early_config_prune": _prune_w8a16_fp8_down_configs},
    # The pruning rule is not part of the table name; without a new version,
    # shapes tuned before it keep the three-stage result it removes.
    cache_version="prune-small-t-v1",
    reset_to_zero=["OUT"],
)

_fused_moe_kernel_w8a16_unified_moe_fp8 = _w8a16_tuned_kernel(
    fused_moe_kernel_w8a16_unified_moe,
    "fused_marlin_moe_w8a16_fp8_unified",
    key=["M_padded", "H", "I", "T"],
    reset_to_zero=["OUT"],
)


_fused_moe_kernel_w8a16_gateup_int8 = _w8a16_tuned_kernel(
    fused_moe_kernel_w8a16_gateup,
    "fused_marlin_moe_w8a16_int8_gateup",
    key=["BLOCK_SIZE_M", "M_padded", "Nw1", "H", "T", "USE_PACKED_INT8"],
    prune_configs_by={"early_config_prune": _prune_w8a16_int8_gateup_configs},
)

_fused_moe_kernel_w8a16_down_int8 = _w8a16_tuned_kernel(
    fused_moe_kernel_w8a16_down,
    "fused_marlin_moe_w8a16_int8_down",
    key=[
        "BLOCK_SIZE_M",
        "M_padded",
        "H",
        "I",
        "T",
        "SMALL_TOKEN_MXQ_PATH",
        "USE_PACKED_INT8",
    ],
    reset_to_zero=["OUT"],
)

_fused_moe_kernel_w8a16_unified_moe_int8 = _w8a16_tuned_kernel(
    fused_moe_kernel_w8a16_unified_moe,
    "fused_marlin_moe_w8a16_int8_unified",
    key=["M_padded", "H", "I", "T"],
    reset_to_zero=["OUT"],
)

_fused_moe_kernel_w8a16_gateup_silu_int8 = _w8a16_tuned_kernel(
    fused_moe_kernel_w8a16_gateup_silu,
    "fused_marlin_moe_w8a16_int8_gateup_silu",
    key=["BLOCK_SIZE_M", "M_padded", "I", "H", "T", "USE_PACKED_INT8"],
)


_fused_moe_kernel_w8a16_gateup_silu_large = _w8a16_tuned_kernel(
    fused_moe_kernel_w8a16_gateup_silu,
    "fused_marlin_moe_w8a16_int8_gateup_silu_large",
    key=["BLOCK_SIZE_M", "M_padded", "I", "H", "T", "USE_PACKED_INT8"],
)


def _launch_w8a16_gateup_silu(
    x,
    W1_q,
    W1_scales,
    zp1,
    intermediate,
    sorted_token_ids,
    expert_ids_per_block,
    sorted_weights,
    *,
    num_post_padded: int,
    num_valid_tokens: int,
    I: int,
    H: int,
    BLOCK_SIZE_M: int,
    preweight_intermediate: bool,
    compute_type,
    quant_config: _W8A16Config,
    has_zp_w1: bool,
    stride_zp_e: int,
    stride_zp_n: int,
    stride_zp_k: int,
) -> None:
    """Launch the precision-specific autotuned kernel."""
    num_blocks_m = num_post_padded // BLOCK_SIZE_M

    def _grid_gateup_silu(META):
        return (num_blocks_m, triton.cdiv(I, META["BLOCK_SIZE_N"]))

    use_large_gateup_silu = (
        num_valid_tokens >= 1024
        and not quant_config.use_fp8
        and quant_config.group_size == 128
        and not has_zp_w1
    )
    if quant_config.use_fp8:
        gateup_kernel = _fused_moe_kernel_w8a16_gateup_silu_fp8
    elif use_large_gateup_silu:
        gateup_kernel = _fused_moe_kernel_w8a16_gateup_silu_large
    else:
        gateup_kernel = _fused_moe_kernel_w8a16_gateup_silu_int8
    gateup_kernel[_grid_gateup_silu](
        x,
        W1_q,
        W1_scales,
        zp1,
        intermediate,
        sorted_token_ids,
        expert_ids_per_block,
        sorted_weights,
        M_padded=num_post_padded,
        T=num_valid_tokens,
        I=I,
        H=H,
        stride_a_t=x.stride(0),
        stride_a_k=x.stride(1),
        stride_w1_e=W1_q.stride(0),
        stride_w1_n=W1_q.stride(1),
        stride_w1_k=W1_q.stride(2),
        stride_s_e=W1_scales.stride(0),
        stride_s_n=W1_scales.stride(1),
        stride_s_k=W1_scales.stride(2),
        stride_zp_e=stride_zp_e,
        stride_zp_n=stride_zp_n,
        stride_zp_k=stride_zp_k,
        stride_inter_m=intermediate.stride(0),
        stride_inter_n=intermediate.stride(1),
        group_size=quant_config.group_size,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        has_zp=has_zp_w1,
        use_fp8_w8a16=quant_config.use_fp8,
        SWAP_AB=not quant_config.use_fp8 and 1 < num_valid_tokens <= 16,
        STORE_PADDED=quant_config.use_fp8 or use_large_gateup_silu,
        APPLY_ROUTED_WEIGHT=preweight_intermediate,
        compute_type=compute_type,
        USE_PACKED_INT8=quant_config.use_packed_int8,
    )


def _launch_w8a16_down(
    intermediate,
    W2_q,
    W2_scales,
    zp2,
    output,
    sorted_token_ids,
    expert_ids_per_block,
    sorted_weights,
    *,
    num_post_padded: int,
    num_valid_tokens: int,
    H: int,
    I: int,
    BLOCK_SIZE_M: int,
    quant_config: _W8A16Config,
    has_zp_w2: bool,
    down_grid_n_first: bool,
    preweight_intermediate: bool,
    small_token_mxq_path: bool,
    compute_type,
    stride_zp_e: int,
    stride_zp_n: int,
    stride_zp_k: int,
) -> None:
    """Launch the precision-specific autotuned kernel."""
    num_blocks_m = num_post_padded // BLOCK_SIZE_M
    swap_ab = 1 < num_valid_tokens <= 1024

    def _grid_down(META):
        h_tiles = triton.cdiv(H, META["BLOCK_SIZE_N"])
        if down_grid_n_first:
            return (h_tiles, num_blocks_m)
        return (num_blocks_m, h_tiles)

    down_kernel = (
        _fused_moe_kernel_w8a16_down_fp8
        if quant_config.use_fp8
        else _fused_moe_kernel_w8a16_down_int8
    )
    down_kernel[_grid_down](
        intermediate,
        W2_q,
        W2_scales,
        zp2,
        output,
        sorted_token_ids,
        expert_ids_per_block,
        sorted_weights,
        M_padded=num_post_padded,
        T=num_valid_tokens,
        H=H,
        I=I,
        stride_inter_m=intermediate.stride(0),
        stride_inter_k=intermediate.stride(1),
        stride_w2_e=W2_q.stride(0),
        stride_w2_n=W2_q.stride(1),
        stride_w2_k=W2_q.stride(2),
        stride_s_e=W2_scales.stride(0),
        stride_s_n=W2_scales.stride(1),
        stride_s_k=W2_scales.stride(2),
        stride_zp_e=stride_zp_e,
        stride_zp_n=stride_zp_n,
        stride_zp_k=stride_zp_k,
        stride_out_t=output.stride(0),
        stride_out_n=output.stride(1),
        group_size=quant_config.group_size,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        has_zp=has_zp_w2,
        use_fp8_w8a16=quant_config.use_fp8,
        DOWN_GRID_N_FIRST=down_grid_n_first,
        INTER_PREWEIGHTED=preweight_intermediate,
        SMALL_TOKEN_MXQ_PATH=small_token_mxq_path,
        SWAP_AB=swap_ab,
        compute_type=compute_type,
        USE_PACKED_INT8=quant_config.use_packed_int8,
    )


@triton.jit
def _unpack_w8a16_routing(
    dispatch_ids,
    expert_ids,
    padded_count,
    topk_weights,
    token_ids_out,
    expert_ids_out,
    weights_out,
    output,
    output_size,
    capacity,
    num_tokens,
    top_k: tl.constexpr,
    block_size_m: tl.constexpr,
    ZERO_OUTPUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Adapt shared dispatch-id routing to the W8A16 token-id/weight layout."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(padded_count)
    num_routes = num_tokens * top_k
    dispatch = tl.load(dispatch_ids + rows, mask=rows < count, other=num_routes)
    valid = dispatch < num_routes
    weights = tl.load(topk_weights + dispatch, mask=valid, other=0.0)
    tokens = tl.where(valid, dispatch // top_k, num_tokens)
    tl.store(token_ids_out + rows, tokens, mask=rows < capacity)
    tl.store(weights_out + rows, weights, mask=rows < capacity)
    experts = tl.load(expert_ids + rows, mask=rows < count // block_size_m, other=-1)
    tl.store(expert_ids_out + rows, experts, mask=rows < capacity // block_size_m)
    if ZERO_OUTPUT:
        tl.store(output + rows, 0.0, mask=rows < output_size)


def _prepare_w8a16_routing(
    topk_ids, topk_weights, num_experts, block_size_m, output=None
):
    """Reuse shared expert grouping without host synchronization or capture branches."""
    num_tokens = topk_ids.shape[0]
    if num_tokens <= 4:
        dispatch_ids, expert_ids, padded_count = moe_align_block_size_singleton(
            topk_ids, block_size_m
        )
    elif num_tokens <= 16 and topk_ids.numel() <= 32:
        dispatch_ids, expert_ids, padded_count = moe_align_block_size_small_grouped(
            topk_ids, num_experts, block_size_m
        )
    else:
        dispatch_ids, expert_ids, padded_count = moe_align_block_size(
            topk_ids, block_size_m, num_experts, pad_sorted_ids=True
        )
    # Each route contributes at most one padded block; trim unused capacity by view.
    capacity = min(dispatch_ids.numel(), topk_ids.numel() * block_size_m)
    if capacity < dispatch_ids.numel():
        dispatch_ids = dispatch_ids[:capacity]
        expert_ids = expert_ids[: capacity // block_size_m]
    # Each adapter lane reads only its own entry before overwriting it.
    token_ids, experts = dispatch_ids, expert_ids
    weights = torch.empty((capacity,), dtype=topk_weights.dtype, device=topk_ids.device)
    output_size = output.numel() if output is not None else 0
    _unpack_w8a16_routing[(triton.cdiv(max(capacity, output_size), 256),)](
        dispatch_ids,
        expert_ids,
        padded_count,
        topk_weights,
        token_ids,
        experts,
        weights,
        output,
        output_size,
        capacity,
        topk_ids.shape[0],
        topk_ids.shape[1],
        block_size_m,
        ZERO_OUTPUT=output is not None,
        BLOCK=256,
    )
    return token_ids, experts, weights, capacity


def _bsm_block_m_for_avg_load(avg_tokens_per_expert: int, num_tokens: int) -> int:
    """Map average routed load per expert to a routing block size."""
    if num_tokens <= 4:
        return 4
    if num_tokens <= 16:
        return 4 if avg_tokens_per_expert < 1 else 8
    if avg_tokens_per_expert < 8:
        return 8
    if avg_tokens_per_expert < 16:
        return 16
    if avg_tokens_per_expert <= 32:
        return 32
    return 64


def zero(output: torch.Tensor) -> torch.Tensor:
    """Zero ``output`` in place; module-level so tests can stub it."""
    return output.zero_()


def _select_bsm_block_m(num_tokens: int, num_experts: int, top_k: int) -> int:
    experts = max(int(num_experts), 1)
    avg_tokens_per_expert = (int(num_tokens) * int(top_k)) // experts
    return _bsm_block_m_for_avg_load(avg_tokens_per_expert, int(num_tokens))


def invoke_fused_moe_full_swiglu(
    x: torch.Tensor,
    W1_q: torch.Tensor,
    W1_scales: torch.Tensor,
    W1_zeros: Optional[torch.Tensor],
    W2_q: torch.Tensor,
    W2_scales: torch.Tensor,
    W2_zeros: Optional[torch.Tensor],
    output: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids_per_block: torch.Tensor,
    sorted_weights: torch.Tensor,
    num_post_padded: int,
    num_valid_tokens: int,
    quant_config: _W8A16Config,
) -> None:
    """Launch unified, split SwiGLU, or fused gateup/SwiGLU with atomic down."""

    H = x.shape[1]
    Nw1 = W1_q.shape[1]
    intermediate_size = Nw1 // 2

    small_token_mxq_path = num_valid_tokens <= 512

    # NOTE: Tile K/N/warps/stages come from each kernel's library tuner.
    # BLOCK_SIZE_M is inferred from routing: one BSM block row count per program.
    BLOCK_SIZE_M = num_post_padded // max(int(expert_ids_per_block.numel()), 1)

    # Stage-specific tiles reduce register pressure in short-M workloads.
    three_kernel_min_tokens = 4 if quant_config.use_fp8 else 16
    use_fused_gateup_silu = not (three_kernel_min_tokens <= num_valid_tokens <= 1024)
    if (
        not quant_config.use_fp8
        and 128 <= num_valid_tokens <= 1024
        and BLOCK_SIZE_M >= 64
    ):
        use_fused_gateup_silu = True

    compute_type = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16

    has_zp_w1 = W1_zeros is not None
    has_zp_w2 = W2_zeros is not None
    # Unused pointers are eliminated by constexpr zero-point branches.
    zp1 = W1_zeros if has_zp_w1 else W1_q
    zp2 = W2_zeros if has_zp_w2 else W2_q
    s_zp1_e, s_zp1_n, s_zp1_k = zp1.stride()
    s_zp2_e, s_zp2_n, s_zp2_k = zp2.stride()

    num_blocks_m = num_post_padded // BLOCK_SIZE_M

    down_grid_n_first = num_valid_tokens >= 64
    preweight_intermediate = use_fused_gateup_silu and num_valid_tokens <= 512

    # Tiny FP8 unit-test dimensions can trigger unsupported Hopper codegen.
    unified_shape_supported = not quant_config.use_fp8 or (
        H >= 1024 and intermediate_size >= 1024
    )
    if num_valid_tokens == 1 and unified_shape_supported:

        def _grid_unified_mi(META):
            return (
                num_blocks_m,
                triton.cdiv(intermediate_size, META["BLOCK_I_TILE"]),
            )

        unified_moe_kernel = (
            _fused_moe_kernel_w8a16_unified_moe_fp8
            if quant_config.use_fp8
            else _fused_moe_kernel_w8a16_unified_moe_int8
        )
        unified_moe_kernel[_grid_unified_mi](
            x,
            W1_q,
            W1_scales,
            zp1,
            W2_q,
            W2_scales,
            zp2,
            output,
            sorted_token_ids,
            expert_ids_per_block,
            sorted_weights,
            M_padded=num_post_padded,
            T=num_valid_tokens,
            I=intermediate_size,
            H=H,
            stride_a_t=x.stride(0),
            stride_a_k=x.stride(1),
            stride_w1_e=W1_q.stride(0),
            stride_w1_n=W1_q.stride(1),
            stride_w1_k=W1_q.stride(2),
            stride_s1_e=W1_scales.stride(0),
            stride_s1_n=W1_scales.stride(1),
            stride_s1_k=W1_scales.stride(2),
            stride_zp1_e=s_zp1_e,
            stride_zp1_n=s_zp1_n,
            stride_zp1_k=s_zp1_k,
            stride_w2_e=W2_q.stride(0),
            stride_w2_n=W2_q.stride(1),
            stride_w2_k=W2_q.stride(2),
            stride_s2_e=W2_scales.stride(0),
            stride_s2_n=W2_scales.stride(1),
            stride_s2_k=W2_scales.stride(2),
            stride_zp2_e=s_zp2_e,
            stride_zp2_n=s_zp2_n,
            stride_zp2_k=s_zp2_k,
            stride_out_t=output.stride(0),
            stride_out_n=output.stride(1),
            group_size=quant_config.group_size,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            has_zp_w1=has_zp_w1,
            has_zp_w2=has_zp_w2,
            use_fp8_w8a16=quant_config.use_fp8,
            compute_type=compute_type,
        )
        return

    intermediate = torch.empty(
        (num_post_padded, intermediate_size), dtype=x.dtype, device=x.device
    )
    if use_fused_gateup_silu:
        _launch_w8a16_gateup_silu(
            x,
            W1_q,
            W1_scales,
            zp1,
            intermediate,
            sorted_token_ids,
            expert_ids_per_block,
            sorted_weights,
            num_post_padded=num_post_padded,
            num_valid_tokens=num_valid_tokens,
            I=intermediate_size,
            H=H,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            preweight_intermediate=preweight_intermediate,
            compute_type=compute_type,
            quant_config=quant_config,
            has_zp_w1=has_zp_w1,
            stride_zp_e=s_zp1_e,
            stride_zp_n=s_zp1_n,
            stride_zp_k=s_zp1_k,
        )
    else:
        # Separate projections reduce register pressure for short-M workloads.
        gate_up = torch.empty((num_post_padded, Nw1), dtype=x.dtype, device=x.device)

        def _grid_gateup(META):
            return (num_blocks_m, triton.cdiv(Nw1, META["BLOCK_SIZE_N"]))

        gateup_kernel = (
            _fused_moe_kernel_w8a16_gateup_fp8
            if quant_config.use_fp8
            else _fused_moe_kernel_w8a16_gateup_int8
        )
        gateup_kernel[_grid_gateup](
            x,
            W1_q,
            W1_scales,
            zp1,
            gate_up,
            sorted_token_ids,
            expert_ids_per_block,
            M_padded=num_post_padded,
            T=num_valid_tokens,
            Nw1=Nw1,
            H=H,
            stride_a_t=x.stride(0),
            stride_a_k=x.stride(1),
            stride_w1_e=W1_q.stride(0),
            stride_w1_n=W1_q.stride(1),
            stride_w1_k=W1_q.stride(2),
            stride_s_e=W1_scales.stride(0),
            stride_s_n=W1_scales.stride(1),
            stride_s_k=W1_scales.stride(2),
            stride_zp_e=s_zp1_e,
            stride_zp_n=s_zp1_n,
            stride_zp_k=s_zp1_k,
            stride_gu_m=gate_up.stride(0),
            stride_gu_n=gate_up.stride(1),
            group_size=quant_config.group_size,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            has_zp=has_zp_w1,
            use_fp8_w8a16=quant_config.use_fp8,
            SWAP_AB=1 < num_valid_tokens <= 1024,
            compute_type=compute_type,
            USE_PACKED_INT8=quant_config.use_packed_int8,
        )

        # The producer initializes padded rows; these slices are no-copy views.
        silu_and_mul_out(
            gate_up[:, :intermediate_size],
            gate_up[:, intermediate_size:],
            intermediate,
        )

        del gate_up

    # Accumulate each expert contribution into its token's output.
    _launch_w8a16_down(
        intermediate,
        W2_q,
        W2_scales,
        zp2,
        output,
        sorted_token_ids,
        expert_ids_per_block,
        sorted_weights,
        num_post_padded=num_post_padded,
        num_valid_tokens=num_valid_tokens,
        H=H,
        I=intermediate_size,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        quant_config=quant_config,
        has_zp_w2=has_zp_w2,
        down_grid_n_first=down_grid_n_first,
        preweight_intermediate=preweight_intermediate,
        small_token_mxq_path=small_token_mxq_path,
        compute_type=compute_type,
        stride_zp_e=s_zp2_e,
        stride_zp_n=s_zp2_n,
        stride_zp_k=s_zp2_k,
    )


def _fused_marlin_moe_w8a16(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    *,
    w1_scale,
    w2_scale,
    use_fp8: bool,
    device_info: _DeviceInfo,
    fp8_kernel=None,
    group_size=128,
    inplace=False,
    output=None,
    w1_zeros=None,
    w2_zeros=None,
):
    """Run native W8A16 after public precision/device dispatch, retaining A16."""
    if hidden_states.ndim != 2 or hidden_states.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("hidden_states must be a rank-2 FP16/BF16 tensor")
    t, h = hidden_states.shape
    if w1.shape[1] % 2:
        raise ValueError("W8A16 expects w1[E, 2I, H] and w2[E, H, I]")
    e, two_i, _ = w1.shape
    i = two_i // 2
    if e <= 0 or h <= 0 or i <= 0 or w1.shape[2] != h or w2.shape != (e, h, i):
        raise ValueError("Inconsistent expert, hidden, or intermediate dimensions")
    if h % group_size or i % group_size:
        raise ValueError(
            "Hidden and intermediate dimensions must be divisible by group_size"
        )
    if w1_scale.shape != (e, two_i, h // group_size) or w2_scale.shape != (
        e,
        h,
        i // group_size,
    ):
        raise ValueError("Scales must have shape [E, N, K / group_size]")
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != t
        or topk_weights.shape != topk_ids.shape
    ):
        raise ValueError("Routing tensors must have matching [T, TopK] shapes")
    top_k = topk_ids.shape[1]
    if not 0 < top_k <= e or topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "TopK must be in [1, E] and expert indices must be INT32/INT64"
        )
    if topk_weights.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Routing weights must be floating point")
    if (
        w1_scale.dtype not in (torch.float32, hidden_states.dtype)
        or w2_scale.dtype != w1_scale.dtype
    ):
        raise ValueError("Scales must match the activation dtype or use FP32")
    tensors = (hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights)
    if any(x.device != hidden_states.device or not x.is_contiguous() for x in tensors):
        raise ValueError("W8A16 tensors must be contiguous and on the same device")
    for zeros, scale in ((w1_zeros, w1_scale), (w2_zeros, w2_scale)):
        if zeros is not None:
            if (
                zeros.shape != scale.shape
                or zeros.dtype != torch.uint8
                or zeros.device != hidden_states.device
                or not zeros.is_contiguous()
            ):
                raise ValueError(
                    "INT8 zero points must be contiguous UINT8 tensors matching their scales"
                )
    destination = hidden_states if inplace else output
    if destination is not None and (
        destination.shape != hidden_states.shape
        or destination.dtype != hidden_states.dtype
        or destination.device != hidden_states.device
        or not destination.is_contiguous()
    ):
        raise ValueError(
            "output must match hidden_states shape, dtype, device, and contiguous layout"
        )
    if t == 0:
        return marlin_moe_output(hidden_states, output, inplace)
    if use_fp8 and fp8_kernel is not None:
        result = fp8_kernel(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            group_size=group_size,
            inplace=inplace,
            output=output,
        )
        if result is not None:
            return result
    # Accumulate separately even when output aliases the input. Clearing the input
    # before gate-up would destroy the activations needed by every expert.
    result = torch.empty_like(hidden_states)
    with runtime.torch_device_fn.device(hidden_states.device):
        packed_int8 = (
            not use_fp8
            and group_size == 128
            and w1_zeros is None
            and w2_zeros is None
            and w1_scale.dtype == hidden_states.dtype
            and device_info.is_hopper
        )
        if packed_int8 and t == 1 and h >= 1024 and i >= 1024:
            _launch_w8a16_int8_gemv(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_weights,
                topk_ids,
                result,
            )
            if destination is not None:
                destination.copy_(result)
                return destination
            return result
        block_m = _select_bsm_block_m(t, e, top_k) if t <= 1024 else 64
        if use_fp8:
            if t <= 4:
                block_m = 2 if t == 1 else 4
            elif t <= 1024:
                block_m = min(block_m, 32)
        if t > 16:
            zero(result)
        routing = _prepare_w8a16_routing(
            topk_ids, topk_weights, e, block_m, output=result if t <= 16 else None
        )
        quant_config = _W8A16Config(
            use_fp8=use_fp8,
            group_size=group_size,
            use_packed_int8=packed_int8 and 1 < t <= 1024,
        )
        invoke_fused_moe_full_swiglu(
            hidden_states,
            w1,
            w1_scale,
            w1_zeros,
            w2,
            w2_scale,
            w2_zeros,
            result,
            *routing,
            t,
            quant_config,
        )
        if destination is not None:
            destination.copy_(result)
            return destination
    return result


def fused_marlin_moe_w8a16_fp8(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    group_size: int = 128,
    inplace: bool = False,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """FP8 E4M3 [E, N, K] weights with groupwise scales and A16 activations."""
    return fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_type_id=QUANT_TYPE_FP8_E4M3,
        group_size=group_size,
        inplace=inplace,
        output=output,
    )


def fused_marlin_moe_w8a16_int8(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    group_size: int = 128,
    inplace: bool = False,
    w1_zeros: Optional[torch.Tensor] = None,
    w2_zeros: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """UINT8-offset128 [E, N, K] weights with groupwise scales and A16 activations."""
    return fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_type_id=QUANT_TYPE_UINT8B128,
        group_size=group_size,
        inplace=inplace,
        output=output,
        w1_zeros=w1_zeros,
        w2_zeros=w2_zeros,
    )


# ----------------------------------------------------------------------------
# Public entry point: vLLM-aligned wrapper.
# ----------------------------------------------------------------------------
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
    activation: Any = None,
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
    """Phase-2 entry point: dispatch to local wna16-using impl.

    NOTE: the signature mirrors vLLM's ``fused_marlin_moe``, but the weight and
    scale tensors must be in the plain row-major GPTQ layout described in the
    module docstring, NOT the Marlin-repacked layout vLLM holds after
    ``process_weights_after_loading`` (``gptq_marlin_moe_repack`` /
    ``marlin_moe_permute_scales``). The two layouts are different permutations
    of the same codes; feeding Marlin-format tensors here will fail on a shape
    assertion or, worse, silently compute garbage. See the ``_wna16_*`` /
    ``_mxfp4_*`` helpers in ``benchmark/test_fused_marlin_moe_*.py`` for how to
    produce the expected layout.
    """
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
    )


def dispatch_fused_marlin_moe(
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
    *,
    fast_path=None,
):
    """Run common validation before allowing a backend to select a faster kernel."""
    if quant_type_id not in _SUPPORTED_QUANT_TYPES:
        raise NotImplementedError(
            f"MVP supports quant_type_id in {_SUPPORTED_QUANT_TYPES}, "
            f"got {quant_type_id}"
        )
    if g_idx1 is not None or g_idx2 is not None:
        raise NotImplementedError("act_order (g_idx) not yet supported in MVP")
    if sort_indices1 is not None or sort_indices2 is not None:
        raise NotImplementedError("act_order (sort_indices) not yet supported in MVP")
    if input_dtype is not None:
        raise NotImplementedError("FP8 / INT8 input quantization not supported")
    if clamp_limit is not None:
        raise NotImplementedError("clamp_limit (GLM-4 swiglu) not supported")
    if input_global_scale1 is not None or input_global_scale2 is not None:
        raise NotImplementedError("input_global_scale not supported in MVP")
    if global_scale1 is not None or global_scale2 is not None:
        raise NotImplementedError("global_scale not supported in MVP")

    use_int4_w4a16 = quant_type_id in _QUANT_TYPE_INT4
    use_int8_w8a16 = quant_type_id in _QUANT_TYPE_INT8
    use_fp4_w4a16 = quant_type_id in _QUANT_TYPE_FP4
    use_fp8_w8a16 = quant_type_id == QUANT_TYPE_FP8_E4M3
    use_w8a16 = use_int8_w8a16 or use_fp8_w8a16

    activation_str = "silu"
    if activation is not None:
        for attr in ("value", "name"):
            v = getattr(activation, attr, None)
            if isinstance(v, str):
                activation_str = v.lower()
                break
        if isinstance(activation, str):
            activation_str = activation.lower()
    if activation_str != "silu":
        raise NotImplementedError(
            f"MVP only supports SiLU/SwiGLU activation, got {activation_str}"
        )

    if inplace and output is not None:
        raise ValueError("Cannot pass both inplace=True and output")

    if use_w8a16:
        if w1.ndim != 3 or w2.ndim != 3:
            raise ValueError("W8A16 expects rank-3 expert weights")
        if not isinstance(group_size, int) or group_size <= 0:
            raise ValueError("group_size must be a positive integer")
        expected_dtype = torch.float8_e4m3fn if use_fp8_w8a16 else torch.uint8
        if w1.dtype != expected_dtype or w2.dtype != expected_dtype:
            raise ValueError(
                "W8A16 weight dtype must match quant_type_id; packed Marlin weights are not supported"
            )
        if (
            hidden_states.device.type != "cuda"
            or runtime.device.vendor_name != "nvidia"
        ):
            raise NotImplementedError(
                "Native W8A16 MoE requires the NVIDIA CUDA backend"
            )
        device_info = _get_device_info(hidden_states.device)
        if activation_func is not None or moe_sum is not None:
            raise NotImplementedError(
                "W8A16 does not support custom activation/reduction callbacks"
            )
        if not is_k_full:
            raise NotImplementedError("W8A16 requires complete expert weights")

    if (
        use_w8a16
        and bias1 is None
        and bias2 is None
        and expert_map is None
        and global_num_experts in (-1, w1.shape[0])
        and not apply_router_weight_on_input
        and group_size >= 128
        and group_size % 128 == 0
        # INT8 retains ordinary pre-Hopper kernels; FP8 currently targets SM90+.
        and (
            use_int8_w8a16
            or (device_info.is_hopper and w1_zeros is None and w2_zeros is None)
        )
    ):
        return _fused_marlin_moe_w8a16(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            use_fp8=use_fp8_w8a16,
            device_info=device_info,
            fp8_kernel=fast_path,
            group_size=group_size,
            inplace=inplace,
            output=output,
            w1_zeros=w1_zeros,
            w2_zeros=w2_zeros,
        )

    elif use_fp8_w8a16:
        # The shared WNA16 fallback supports INT4/INT8, never FP8 weights.
        raise NotImplementedError(
            "FP8 W8A16 requires NVIDIA SM90+, group_size divisible by 128, "
            "no bias/zero points/expert map, and output-side routing weights"
        )

    # Packed BF16 dequantization uses SM90+ instructions. Only INT4 has a
    # general WNA16 fallback when the packed kernel cannot handle these inputs.
    if (
        (use_int4_w4a16 or use_fp4_w4a16)
        and _is_hopper()
        and hidden_states.dtype in (torch.float16, torch.bfloat16)
        and w1.dtype == torch.uint8
        and w2.dtype == torch.uint8
        and bias1 is None
        and bias2 is None
        and w1_zeros is None
        and w2_zeros is None
        and expert_map is None
        and (global_num_experts == -1 or global_num_experts == w1.size(0))
        and (
            use_fp4_w4a16
            or (
                group_size >= 128
                and w1_scale.dtype == hidden_states.dtype
                and w2_scale.dtype == hidden_states.dtype
            )
        )
    ):
        if fast_path is not None:
            result = fast_path(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_weights,
                topk_ids,
                is_mxfp4=use_fp4_w4a16,
                activation=activation_str,
                group_size=group_size,
                apply_router_weight_on_input=apply_router_weight_on_input,
                inplace=inplace,
                output=output,
            )
            if result is not None:
                return result
        w4_kernel = (
            fused_marlin_moe_w4a16_mxfp4
            if use_fp4_w4a16
            else fused_marlin_moe_w4a16_int4
        )
        result = w4_kernel(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation_str,
            group_size=group_size,
            apply_router_weight_on_input=apply_router_weight_on_input,
            inplace=inplace,
        )
        if output is not None:
            output.copy_(result)
            return output
        return result

    if use_fp4_w4a16:
        raise NotImplementedError(
            "MXFP4 fast path requires Hopper, bf16/fp16 activations, uint8 "
            "packed weights, no bias/zeros/expert_map."
        )

    result = _fused_marlin_moe_impl(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        inplace=inplace,
        activation=activation_str,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_int4_w4a16=use_int4_w4a16,
        use_int8_w8a16=use_int8_w8a16,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_zp=w1_zeros,
        w2_zp=w2_zeros,
        w1_bias=bias1,
        w2_bias=bias2,
        # Critical for Phase 2: block_shape=[0, group_size] makes the
        # wna16 Triton kernel use the per-group scales correctly.
        block_shape=[0, group_size],
    )

    if output is not None:
        if use_int8_w8a16:
            if (
                output.shape != result.shape
                or output.dtype != result.dtype
                or output.device != result.device
                or not output.is_contiguous()
            ):
                raise ValueError("output must match the W8A16 result and be contiguous")
            output.copy_(result)
        else:
            output.copy_(result)
        return output
    return result


__all__ = [
    "fused_marlin_moe_w8a16_int8",
    "fused_marlin_moe_w8a16_fp8",
    "fused_marlin_moe",
    "QUANT_TYPE_UINT4B8",
    "QUANT_TYPE_UINT8B128",
    "QUANT_TYPE_FP8_E4M3",
    "QUANT_TYPE_FP4_E2M1",
]
