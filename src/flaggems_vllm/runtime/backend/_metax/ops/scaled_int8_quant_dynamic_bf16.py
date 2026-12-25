# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging
from typing import Tuple

import torch
import triton
from triton.language import core

from flaggems_vllm import runtime
from flaggems_vllm.utils.dynamic_bf16_quant import _dynamic_bf16_quant_kernel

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
def _maca_reciprocal(value):
    return _approximate_reciprocal(value)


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
                RECIPROCAL=_maca_reciprocal,
                num_warps=4 if width <= 1024 else 8,
            )
    return codes, scales
