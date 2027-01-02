# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Ascend output gating for dense attention rows and row-strided gates."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.gate_sigmoid_mul import _SUPPORTED_DTYPES
from flaggems_vllm.ops.gate_sigmoid_mul import (
    gate_sigmoid_mul as _generic_gate_sigmoid_mul,
)
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts

logger = logging.getLogger(__name__)

# Budget four FP32 vectors per tile in 192 KiB of unified buffer.
_MAX_TILE = (192 * 1024) // (4 * 4)


@triton.jit
def _gate_sigmoid_mul_tiles(
    A,
    G,
    Out,
    TILES,
    G_STRIDE,
    PER_ROW: tl.constexpr,
    COLUMN_GATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Keep adjacent full tiles on the same vector core. Split projection views
    # already point at the gate slice, so only the row pitch differs.
    count = tl.cdiv(TILES, tl.num_programs(0))
    start = tl.program_id(0) * count
    lane = tl.arange(0, BLOCK)
    for tile in range(start, tl.minimum(start + count, TILES)):
        row = tile // PER_ROW
        offset = tile * BLOCK + lane
        if COLUMN_GATE:
            gate = tl.load(G + row * G_STRIDE).to(tl.float32)
        else:
            col = (tile - row * PER_ROW) * BLOCK
            gate = tl.load(G + row * G_STRIDE + col + lane).to(tl.float32)
        a = tl.load(A + offset).to(tl.float32)
        sigmoid = 1.0 / (1.0 + tl.exp(-gate))
        tl.store(Out + offset, a * sigmoid)


def gate_sigmoid_mul(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Multiply contiguous attention rows by a dense, split or broadcast gate."""
    logger.debug("GEMS_ASCEND GATE_SIGMOID_MUL")
    if not (
        isinstance(attn_out, torch.Tensor)
        and isinstance(gate, torch.Tensor)
        and attn_out.device == gate.device
        and attn_out.device.type == "npu"
        and attn_out.layout == gate.layout == torch.strided
        and attn_out.dtype == gate.dtype
        and attn_out.dtype in _SUPPORTED_DTYPES
        and attn_out.ndim == 2
        and attn_out.is_contiguous()
        and gate.ndim in (1, 2)
    ):
        return _generic_gate_sigmoid_mul(attn_out, gate)

    rows, width = attn_out.shape
    gate_rows = gate.size(0) if gate.ndim == 2 else 1
    stride = gate.stride(0) if gate_rows > 1 else 0
    per_row = triton.cdiv(width, _MAX_TILE)
    # Only tile complete vector-aligned spans with signed 32-bit offsets.
    # Leave promotion, general broadcasting and partial tiles to the shared op.
    if (
        rows <= 1
        or width == 0
        or gate_rows not in (1, rows)
        or gate.size(-1) not in (1, width)
        or gate.stride(-1) not in (0, 1)
        or width % (per_row * 128)
        or max(rows * width, (rows - 1) * stride + width) >= 2**31
    ):
        return _generic_gate_sigmoid_mul(attn_out, gate)

    column_gate = gate.size(-1) == 1 or gate.stride(-1) == 0
    tiles = rows * per_row
    with runtime.torch_device_fn.device(attn_out.device):
        _, cores = get_device_core_counts(attn_out.device)
        output = torch.empty_like(attn_out)
        _gate_sigmoid_mul_tiles[(min(tiles, cores),)](
            attn_out,
            gate,
            output,
            tiles,
            stride,
            per_row,
            column_gate,
            width // per_row,
            num_stages=1,
            **DISABLE_AUTO_BLOCKIFY,
        )
    return output
