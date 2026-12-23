# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging
from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language import core
from triton.language.extra import libdevice

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)


@core.extern
def _approximate_reciprocal(value, _semantic=None):
    # MetaX FlagTree lowers the reciprocal IR operation to this intrinsic.
    # libdevice.rcp_rn is a differently rounded operation.
    return core.extern_elementwise(
        "",
        "",
        [value],
        {(core.float32,): ("llvm.mxc.rcp.f32", core.float32)},
        is_pure=True,
        _semantic=_semantic,
    )


@triton.jit
def _dynamic_bf16_quant_kernel(
    inputs,
    codes,
    scales,
    input_row_stride,
    input_col_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    values = tl.load(
        inputs + row * input_row_stride + cols.to(tl.int64) * input_col_stride,
        mask=valid,
        other=0,
    ).to(tl.float32)
    maximum = tl.max(tl.abs(values), axis=0)

    # Normalize subnormal denominators before taking their reciprocal.
    adjust = tl.where(maximum < 1.1754943508222875e-38, 16777216.0, 1.0)
    inverse = tl.where(
        maximum > 0.0,
        _approximate_reciprocal(maximum * adjust) * (127.0 * adjust),
        0.0,
    )
    # The native converter saturates an overflowing inverse scale. Mask zero
    # lanes before clamping so they remain zero even when other lanes saturate.
    scaled = tl.where(values == 0.0, 0.0, values * inverse)
    quantized = libdevice.rint(tl.minimum(127.0, tl.maximum(-127.0, scaled)))
    scale = maximum * _approximate_reciprocal(tl.full((), 127.0, tl.float32))
    tl.store(codes + row * WIDTH + cols, quantized.to(tl.int8), mask=valid)
    tl.store(scales + row, scale)


def scaled_int8_quant_dynamic_bf16(
    input: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_METAX SCALED_INT8_QUANT_DYNAMIC_BF16")
    if input.ndim != 2 or input.layout != torch.strided:
        raise ValueError("input must be a strided BF16 matrix")
    if input.dtype != torch.bfloat16 or input.device.type != "cuda":
        raise ValueError("input must be BF16 on a MetaX device")
    rows, width = input.shape
    if not 1 <= width <= 16384:
        raise ValueError("input width must be between 1 and 16384")

    with runtime.torch_device_fn.device(input.device):
        if rows and triton.runtime.driver.active.get_current_target().backend != "maca":
            raise NotImplementedError(
                "BF16 native-style INT8 requires Triton's MACA target"
            )
        codes = torch.empty((rows, width), device=input.device, dtype=torch.int8)
        scales = torch.empty((rows, 1), device=input.device, dtype=torch.float32)
        if rows:
            _dynamic_bf16_quant_kernel[(rows,)](
                input,
                codes,
                scales,
                *input.stride(),
                width,
                triton.next_power_of_2(width),
                num_warps=4 if width <= 1024 else 8,
            )
    return codes, scales
