# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX numerical modes; public validation and shared kernel bodies stay in ops."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops._memory_overlap import tensor_ranges_overlap
from flaggems_vllm.ops.moe_sum import _moe_sum_general_kernel
from flaggems_vllm.utils import libentry


@libentry()
@triton.jit
def _swigluoai_division_flat_kernel(
    X,
    Y,
    N: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    TOTAL: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // N
    col = i % N
    gate = tl.minimum(tl.load(X + row * XS + col, i < TOTAL, 0).to(tl.float32), LIMIT)
    up = tl.minimum(
        tl.maximum(
            tl.load(X + row * XS + N + col, i < TOTAL, 0).to(tl.float32), -LIMIT
        ),
        LIMIT,
    )
    value = gate / (1.0 + tl.exp(-ALPHA * gate)) * (up + BETA)
    tl.store(Y + row * YS + col, value, i < TOTAL)


def division_swiglu(input, output, alpha, beta, limit):
    """Preserve the accepted division evaluation and flat launch."""
    if input.device.type != "cuda" or input.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise NotImplementedError("Division mode requires CUDA BF16/FP16/FP32")
    if input.stride(-1) != 1 or output.stride(-1) != 1:
        raise NotImplementedError("Division mode requires unit column strides")
    if tensor_ranges_overlap(input, output):
        raise ValueError("Input and output must not alias")
    if output.numel() >= 2**31:
        raise NotImplementedError("Division mode index range exceeded")
    _swigluoai_division_flat_kernel[(triton.cdiv(output.numel(), 256),)](
        input,
        output,
        output.size(1),
        input.stride(0),
        output.stride(0),
        output.numel(),
        alpha,
        beta,
        limit,
        256,
        num_warps=4,
    )
    return output


def sequential_moe_sum(input, output):
    """Select the existing sequential kernel with the accepted launch arguments."""
    num_tokens, topk, hidden_size = input.shape
    input_stride = input.stride()
    output_stride = output.stride()
    elem_size = input.element_size()
    # Keep the accepted narrow indexing only when every logical offset fits.
    # Other callers retain the shared kernel's safe int64 default.
    max_input_offset = (
        (num_tokens - 1) * input_stride[0]
        + (topk - 1) * input_stride[1]
        + (hidden_size - 1) * input_stride[2]
    )
    max_output_offset = (num_tokens - 1) * output_stride[0] + (
        hidden_size - 1
    ) * output_stride[1]
    use_int64_index = (
        max(num_tokens - 1, max_input_offset, max_output_offset) >= 2**31
        or min(*input_stride, *output_stride) < 0
    )
    grid = lambda meta: (num_tokens, triton.cdiv(hidden_size, meta["BLOCK_SIZE"]))
    _moe_sum_general_kernel[grid](
        input,
        output,
        num_tokens,
        topk,
        hidden_size,
        input_stride[0],
        input_stride[1],
        input_stride[2],
        output_stride[0],
        output_stride[1],
        None,  # unmasked sequential reduction
        None,
        0,
        0,
        0,
        False,
        False,
        ELEM_SIZE=elem_size,
        USE_INT64_INDEX=use_int64_index,
    )
