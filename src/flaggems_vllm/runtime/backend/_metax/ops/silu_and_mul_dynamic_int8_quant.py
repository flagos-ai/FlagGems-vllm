# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language import core
from triton.language.extra import libdevice

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@core.extern
def _metax_rcp(value, _semantic=None):
    # MetaX FlagTree lowers its reciprocal IR op to this intrinsic.
    # libdevice.rcp_rn uses the separately rounded libdevice operation.
    return core.extern_elementwise(
        "",
        "",
        [value],
        {(core.float32,): ("llvm.mxc.rcp.f32", core.float32)},
        is_pure=True,
        _semantic=_semantic,
    )


@libentry()
@triton.jit
def _silu_and_mul_dynamic_int8_quant_kernel(
    gate_up_ptr,
    output_ptr,
    scale_ptr,
    WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < WIDTH
    offset = row * (2 * WIDTH) + columns
    gate = tl.load(gate_up_ptr + offset, mask=mask, other=0).to(tl.float32)
    up = tl.load(gate_up_ptr + offset + WIDTH, mask=mask, other=0).to(tl.float32)
    # Emulate the BF16 store/load boundary of the separate activation op.
    values = (tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up).to(tl.bfloat16).to(tl.float32)
    maximum = tl.max(tl.abs(values), axis=0)
    # Normalize tiny denominators before taking the approximate reciprocal.
    # If the final FP32 inverse overflows, nonzero lanes saturate by sign.
    adjust = tl.where(maximum < 1.1754943508222875e-38, 16777216.0, 1.0)
    inverse = tl.where(
        maximum > 0.0, _metax_rcp(maximum * adjust) * (127.0 * adjust), 0.0
    )
    scaled = tl.where(values == 0.0, 0.0, values * inverse)
    clamped = tl.minimum(127.0, tl.maximum(-127.0, scaled))
    quantized = libdevice.rint(clamped).to(tl.int8)
    scale = maximum * _metax_rcp(tl.full((), 127.0, tl.float32))
    tl.store(output_ptr + row * WIDTH + columns, quantized, mask=mask)
    tl.store(scale_ptr + row, scale)


def silu_and_mul_dynamic_int8_quant(
    gate_up: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_METAX SILU_AND_MUL_DYNAMIC_INT8_QUANT")
    if gate_up.ndim != 2 or gate_up.shape[1] % 2 != 0:
        raise ValueError("gate_up must have shape [tokens, 2 * width]")
    if gate_up.dtype != torch.bfloat16 or gate_up.device.type != "cuda":
        raise ValueError("gate_up must be a BF16 tensor on a MetaX device")
    if not gate_up.is_contiguous():
        raise ValueError("gate_up must be contiguous")
    rows, packed_width = gate_up.shape
    width = packed_width // 2
    if not 1 <= width <= 4096:
        raise ValueError("width must be between 1 and 4096")

    with runtime.torch_device_fn.device(gate_up.device):
        if rows and triton.runtime.driver.active.get_current_target().backend != "maca":
            raise NotImplementedError(
                "SwiGLU dynamic INT8 requires Triton's MACA target"
            )
        codes = torch.empty((rows, width), dtype=torch.int8, device=gate_up.device)
        scales = torch.empty((rows, 1), dtype=torch.float32, device=gate_up.device)
        if rows:
            # This backend uses one CTA per row with width-dependent warp count.
            _silu_and_mul_dynamic_int8_quant_kernel[(rows,)](
                gate_up,
                codes,
                scales,
                width,
                triton.next_power_of_2(width),
                num_warps=4 if width <= 1024 else 8,
                enable_fp_fusion=False,
            )
    return codes, scales
