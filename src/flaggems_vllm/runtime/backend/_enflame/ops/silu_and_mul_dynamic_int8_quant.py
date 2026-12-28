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

"""Fused BF16 SwiGLU with symmetric per-token INT8 quantization on GCU."""

import logging
from typing import Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import device as _runtime_device
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_GRID_X_MAX = 65535
_RNE_MAGIC = tl.constexpr(12582912.0)
_RNE_MAGIC_BITS = tl.constexpr(1262485504)  # 0x4B400000


@triton.jit
def _quant_i8(x):
    # Adding and removing 1.5 * 2**23 rounds ties to even, matching torch.round.
    t = tl.minimum(tl.maximum(x, -127.0), 127.0) + _RNE_MAGIC
    return (t.to(tl.int32, bitcast=True) - _RNE_MAGIC_BITS).to(tl.int8)


@libentry()
@triton.jit
def _silu_and_mul_dynamic_int8_quant_kernel(
    gate_up_ptr,
    output_ptr,
    scale_ptr,
    rows,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    columns = tl.arange(0, BLOCK)
    mask = columns < WIDTH
    for row in range(pid, rows, num_programs):
        row_offset = row.to(tl.int64)
        in_offset = row_offset * (2 * WIDTH) + columns
        gate = tl.load(gate_up_ptr + in_offset, mask=mask, other=0).to(tl.float32)
        up = tl.load(gate_up_ptr + in_offset + WIDTH, mask=mask, other=0).to(tl.float32)
        # Match the BF16 store/load boundary of the separate activation op.
        values = (
            (tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up).to(tl.bfloat16).to(tl.float32)
        )
        maximum = tl.max(tl.abs(values), axis=0)
        scale = maximum / 127.0
        inverse = tl.where(maximum == 0.0, 0.0, 127.0 / maximum)
        scaled = tl.where(values == 0.0, 0.0, values * inverse)
        quantized = _quant_i8(scaled)
        tl.store(output_ptr + row_offset * WIDTH + columns, quantized, mask=mask)
        tl.store(scale_ptr + row, scale)


def silu_and_mul_dynamic_int8_quant(
    gate_up: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_ENFLAME SILU_AND_MUL_DYNAMIC_INT8_QUANT")
    if gate_up.ndim != 2 or gate_up.shape[1] % 2 != 0:
        raise ValueError("gate_up must have shape [tokens, 2 * width]")
    if gate_up.dtype != torch.bfloat16 or gate_up.device.type != _runtime_device.name:
        raise ValueError("gate_up must be a BF16 tensor on an enflame GCU device")
    if not gate_up.is_contiguous():
        raise ValueError("gate_up must be contiguous")
    rows, packed_width = gate_up.shape
    width = packed_width // 2
    if not 1 <= width <= 4096:
        raise ValueError("width must be between 1 and 4096")

    with torch_device_fn.device(gate_up.device):
        codes = torch.empty((rows, width), dtype=torch.int8, device=gate_up.device)
        scales = torch.empty((rows, 1), dtype=torch.float32, device=gate_up.device)
        if rows:
            _silu_and_mul_dynamic_int8_quant_kernel[(min(rows, _GRID_X_MAX),)](
                gate_up,
                codes,
                scales,
                rows,
                width,
                triton.next_power_of_2(width),
                num_warps=4,
            )
    return codes, scales
