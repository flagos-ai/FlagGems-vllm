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

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils import libentry

# Decode fixes the tile and argument types except for the weight dtype.
# At most three kernels per device, independent of shape, alignment and stream.
DECODE_KERNELS: dict[tuple[int, torch.dtype], triton.compiler.CompiledKernel] = {}


@libentry()
@triton.jit(
    do_not_specialize=["weights", "scales", "output", "total", "scale"],
    do_not_specialize_on_alignment=["weights", "scales", "output"],
)
def decode_weight_scale(weights, scales, output, scale, total, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # The last wave can load a full tile without reading outside either input.
    index = tl.minimum(offsets, total - 1)
    weight = tl.load(weights + index).to(tl.float32)
    query = tl.load(scales + index)
    tl.store(output + offsets, (weight * query) * scale, offsets < total)


@libentry()
@triton.jit(do_not_specialize=["scale"])
def indexer_weight_scale_kernel(
    weights_ptr,
    query_ptr,
    output_ptr,
    total,
    scale,
    HEADS: tl.constexpr,
    WEIGHT_STRIDE_T: tl.constexpr,
    WEIGHT_STRIDE_H: tl.constexpr,
    QUERY_STRIDE_T: tl.constexpr,
    QUERY_STRIDE_H: tl.constexpr,
    DENSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    if DENSE:
        weight_offsets = offsets
        query_offsets = offsets
    else:
        tokens = offsets // HEADS
        heads = offsets % HEADS
        weight_offsets = tokens * WEIGHT_STRIDE_T + heads * WEIGHT_STRIDE_H
        query_offsets = tokens * QUERY_STRIDE_T + heads * QUERY_STRIDE_H
    weights = tl.load(weights_ptr + weight_offsets, mask=mask, other=0).to(tl.float32)
    query = tl.load(query_ptr + query_offsets, mask=mask, other=0)
    tl.store(output_ptr + offsets, (weights * query) * scale, mask=mask)


def fused_indexer_weight_scale(
    weights: torch.Tensor, q_scale: torch.Tensor, scale: float
) -> torch.Tensor:
    """Return FP32 [T,H] weights scaled by FP32 [T,H,1] query scales.

    FP16/BF16 weights are promoted before multiplication. Ordinary strided
    inputs and empty dimensions are supported for inference forward.
    """
    if weights.ndim != 2:
        raise ValueError("weights must have shape [tokens, heads]")
    tokens, heads = weights.shape
    if q_scale.shape != (tokens, heads, 1):
        raise ValueError("q_scale must have shape [tokens, heads, 1]")
    if weights.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("weights must be FP16, BF16, or FP32")
    if q_scale.dtype != torch.float32:
        raise TypeError("q_scale must be FP32")
    if weights.device.type != "cuda":
        raise NotImplementedError("indexer weight scaling requires a Hygon GPU")
    if q_scale.device != weights.device:
        raise ValueError("weights and q_scale must be on the same device")
    output = torch.empty_like(
        weights, dtype=torch.float32, memory_format=torch.contiguous_format
    )
    total = tokens * heads
    if total == 0:
        return output
    dense = weights.is_contiguous() and q_scale.is_contiguous()
    if dense and total <= 8192:
        # One wave per tile keeps decode parallel without specializing on token count.
        block = 128
        grid = (triton.cdiv(total, block), 1, 1)
        device = weights.get_device()
        key = (device, weights.dtype)
        kernel = DECODE_KERNELS.get(key)
        scale = float(scale)
        with torch.cuda.device(device):
            if kernel is None:
                kernel, _ = decode_weight_scale[grid](
                    weights, q_scale, output, scale, total, block, num_warps=1
                )
                DECODE_KERNELS[key] = kernel
            else:
                kernel[grid](weights, q_scale, output, scale, total, block)
        return output

    block, warps = (512, 2) if dense else (256, 4)
    indexer_weight_scale_kernel[(triton.cdiv(total, block),)](
        weights,
        q_scale,
        output,
        total,
        scale,
        heads,
        weights.stride(0),
        weights.stride(1),
        q_scale.stride(0),
        q_scale.stride(1),
        dense,
        block,
        num_warps=warps,
    )
    return output
