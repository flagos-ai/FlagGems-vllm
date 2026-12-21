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

import logging
from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from torch.autograd.graph import increment_version

from flaggems_vllm.ops.swiglu import swiglu as _generic_swiglu
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _swiglu_packed_kernel(
    x_ptr,
    out_ptr,
    rows,
    width: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    full_tiles: tl.constexpr,
    wide_index: tl.constexpr,
    round_and_reuse: tl.constexpr,
):
    tiles_per_row: tl.constexpr = tl.cdiv(width, block_cols)
    tile = tl.program_id(0)
    row_tile = tile // tiles_per_row
    if wide_index:
        row_tile = row_tile.to(tl.int64)
    row = row_tile * block_rows + tl.arange(0, block_rows)
    col = tile % tiles_per_row * block_cols + tl.arange(0, block_cols)
    if full_tiles:
        mask = None
        other = None
    else:
        mask = (row[:, None] < rows) & (col[None, :] < width)
        other = 0

    gate_offset = row[:, None] * (2 * width) + col[None, :]
    gate = tl.load(x_ptr + gate_offset, mask, other).to(tl.float32)
    up = tl.load(x_ptr + gate_offset + width, mask, other).to(tl.float32)

    if round_and_reuse:
        # The in-place API rounds SiLU to BF16 before multiplying by up.
        log2_e: tl.constexpr = 1.4426950408889634
        activated = gate * (1.0 / (1.0 + tl.exp2(-log2_e * gate)))
        activated = activated.to(tl.bfloat16).to(tl.float32)
        out_offset = gate_offset
    else:
        activated = gate * tl.sigmoid(gate)
        out_offset = row[:, None] * width + col[None, :]
    tl.store(out_ptr + out_offset, activated * up, mask)


def _is_packed_tensor(input_tensor):
    return (
        input_tensor.ndim > 0
        and input_tensor.is_cuda
        and input_tensor.shape[-1] % 2 == 0
    )


def _launch_swiglu(input_tensor, out, width, *, round_and_reuse=False):
    rows = input_tensor.numel() // (2 * width)
    if input_tensor.dtype == torch.float32 and rows >= 2048 and 256 <= width <= 1024:
        # More rows per tile sustain throughput for medium-width FP32 batches.
        block_rows, block_cols, num_warps = 64, 64, 4
    else:
        # Narrow column tiles keep the grid occupied when there are few rows.
        if rows < 8:
            column_limit = 64
        elif rows < 64:
            column_limit = 256
        else:
            column_limit = 1024
        block_cols = min(triton.next_power_of_2(width), column_limit)
        block_rows = min(triton.next_power_of_2(rows), 8)
        num_warps = 8 if block_rows * block_cols > 2048 else 4
    grid = (triton.cdiv(width, block_cols) * triton.cdiv(rows, block_rows),)
    device_index = input_tensor.device.index
    device_context = nullcontext()
    if (
        not torch.compiler.is_compiling()
        and device_index != torch_device_fn.current_device()
    ):
        device_context = torch_device_fn.device(device_index)
    with device_context:
        _swiglu_packed_kernel[grid](
            input_tensor,
            out,
            rows,
            width,
            block_rows,
            block_cols,
            full_tiles=rows % block_rows == 0 and width % block_cols == 0,
            wide_index=input_tensor.numel() >= (1 << 31),
            round_and_reuse=round_and_reuse,
            num_warps=num_warps,
        )


def swiglu(input_tensor, quantizer=None):
    if (
        quantizer is not None
        or not _is_packed_tensor(input_tensor)
        or input_tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _generic_swiglu(input_tensor, quantizer)

    width = input_tensor.shape[-1] // 2
    out = input_tensor.new_empty(input_tensor.shape[:-1] + (width,))
    if out.numel():
        _launch_swiglu(input_tensor.contiguous(), out, width)
    return out


def try_swiglu_with_activation_rounding_(input_tensor):
    """Return the updated gate view for packed BF16, or None outside inference."""
    if (
        not _is_packed_tensor(input_tensor)
        or input_tensor.dtype != torch.bfloat16
        or not input_tensor.is_contiguous()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return None

    logger.debug("GEMS_HYGON SWIGLU_WITH_ACTIVATION_ROUNDING_")
    width = input_tensor.shape[-1] // 2
    if input_tensor.numel():
        _launch_swiglu(input_tensor, input_tensor, width, round_and_reuse=True)
        # Record the Triton write in PyTorch's mutation tracking.
        increment_version(input_tensor)
    return input_tensor[..., :width]
