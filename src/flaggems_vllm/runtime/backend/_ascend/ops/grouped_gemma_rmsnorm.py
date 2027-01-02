# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Bounded RMSNorm tiles with runtime metadata to limit cold specializations."""

import logging
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_BLOCK_SIZE = 4096
_ROWS_PER_TILE = 4
# Bound the FP32 live vectors in the unified buffer, including both chunks.
_MAX_TILE_ELEMENTS = 10 * 1024


@libentry()
@triton.jit(do_not_specialize=["EPS"])
def _single_group_kernel(X, W, Y, EPS, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # A single group starts at offset zero even if the row stride has padding.
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(X + cols, mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask, other=0.0).to(tl.float32)
    z = x * tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    tl.store(Y + cols, tl.fma(z, w, z), mask)


@libentry()
@triton.jit(do_not_specialize=["STRIDE_W", "EPS"])
def _row_tile_kernel(
    X,
    W,
    Y,
    STRIDE_W,
    EPS,
    GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Each program normalizes one group in several rows using the same weights.
    pid = tl.program_id(0)
    group = pid % GROUPS
    rows = (pid // GROUPS) * ROWS + tl.arange(0, ROWS)
    base = (rows * GROUPS + group) * WIDTH
    w_base = group * tl.multiple_of(STRIDE_W, 16)
    cols = tl.arange(0, HEAD)
    offsets = base[:, None] + cols[None, :]
    w = tl.load(W + w_base + cols).to(tl.float32)
    x = tl.load(X + offsets).to(tl.float32)
    total = tl.sum(x * x, axis=1)

    # Two power-of-two vectors cover the group without padding or masks.
    TAIL: tl.constexpr = WIDTH - HEAD
    if TAIL:
        tail_cols = HEAD + tl.arange(0, TAIL)
        tail_offsets = base[:, None] + tail_cols[None, :]
        tail_w = tl.load(W + w_base + tail_cols).to(tl.float32)
        tail_x = tl.load(X + tail_offsets).to(tl.float32)
        total += tl.sum(tail_x * tail_x, axis=1)

    rrms = tl.rsqrt(total / WIDTH + EPS)
    z = x * rrms[:, None]
    tl.store(Y + offsets, tl.fma(z, tl.broadcast_to(w[None, :], ROWS, HEAD), z))
    if TAIL:
        tail_z = tail_x * rrms[:, None]
        tl.store(
            Y + tail_offsets,
            tl.fma(tail_z, tl.broadcast_to(tail_w[None, :], ROWS, TAIL), tail_z),
        )


@libentry()
@triton.jit(
    do_not_specialize=[
        "GROUPS",
        "GROUP_SHIFT",
        "STRIDE_X",
        "STRIDE_W",
        "EPS",
    ]
)
def _grouped_gemma_rmsnorm_kernel(
    X,
    W,
    Y,
    GROUPS,
    GROUP_DIM: tl.constexpr,
    GROUP_SHIFT,
    STRIDE_X,
    STRIDE_W,
    EPS,
    BLOCK_SIZE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    CONTIGUOUS_ROWS: tl.constexpr,
    POWER_OF_TWO_GROUPS: tl.constexpr,
    WEIGHT_ALIGNMENT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if POWER_OF_TWO_GROUPS:
        row = pid >> GROUP_SHIFT
        group = pid & (GROUPS - 1)
    else:
        row = pid // GROUPS
        group = pid - row * GROUPS
    # Use 64-bit arithmetic for large tensor storage offsets.
    if CONTIGUOUS_ROWS:
        x_base = pid.to(tl.int64) * GROUP_DIM
    else:
        x_base = row.to(tl.int64) * STRIDE_X + group.to(tl.int64) * GROUP_DIM
    # The validated contiguous weight is either shared (stride 0) or has one
    # full group per stride. Preserve that alignment without specializing it.
    STRIDE_W = tl.multiple_of(STRIDE_W, WEIGHT_ALIGNMENT)
    w_base = group.to(tl.int64) * STRIDE_W
    y_base = pid.to(tl.int64) * GROUP_DIM
    offsets = tl.arange(0, BLOCK_SIZE)
    if SINGLE_PASS:
        mask = offsets < GROUP_DIM
        values = tl.load(X + x_base + offsets, mask, other=0.0).to(tl.float32)
        weight = tl.load(W + w_base + offsets, mask, other=0.0).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(values * values, axis=0) / GROUP_DIM + EPS)
        normalized = values * rrms
        tl.store(Y + y_base + offsets, tl.fma(normalized, weight, normalized), mask)
    else:
        sum_sq = tl.full((), 0.0, tl.float32)
        for start in range(0, GROUP_DIM, BLOCK_SIZE):
            columns = start + offsets
            values = tl.load(X + x_base + columns, columns < GROUP_DIM, other=0.0).to(
                tl.float32
            )
            sum_sq += tl.sum(values * values, axis=0)
        rrms = tl.rsqrt(sum_sq / GROUP_DIM + EPS)
        for start in range(0, GROUP_DIM, BLOCK_SIZE):
            columns = start + offsets
            mask = columns < GROUP_DIM
            values = tl.load(X + x_base + columns, mask, other=0.0).to(tl.float32)
            weight = tl.load(W + w_base + columns, mask, other=0.0).to(tl.float32)
            normalized = values * rrms
            tl.store(Y + y_base + columns, tl.fma(normalized, weight, normalized), mask)


def _launch_grouped_gemma_rmsnorm(x, weight, output, eps, groups):
    n, dim = x.shape
    group_dim = dim // groups
    stride_w = 0 if weight.numel() == group_dim else group_dim
    block = triton.next_power_of_2(group_dim)
    # A wide isolated reduction can stay in the unified buffer in one pass.
    if n * groups == 1 and _BLOCK_SIZE < group_dim <= 2 * _BLOCK_SIZE:
        _single_group_kernel[(1,)](
            x,
            weight,
            output,
            eps,
            group_dim,
            block,
            num_warps=4,
            num_stages=1,
            **DISABLE_AUTO_BLOCKIFY,
        )
        return

    # Row tiles require dense rows and signed 32-bit offsets for X, W and Y.
    # Both legal weight strides (zero or group_dim) are then 16-aligned.
    rows = _ROWS_PER_TILE
    if (
        n % rows == 0
        and x.stride(0) == dim
        and n * dim <= 2**31 - 1
        and group_dim >= 1024
        and rows * group_dim <= _MAX_TILE_ELEMENTS
        and group_dim % 16 == 0
    ):
        head = 1 << (group_dim.bit_length() - 1)
        tail = group_dim - head
        if tail & (tail - 1) == 0:
            _row_tile_kernel[(n // rows * groups,)](
                x,
                weight,
                output,
                stride_w,
                eps,
                groups,
                group_dim,
                head,
                rows,
                num_warps=4,
                num_stages=1,
                **DISABLE_AUTO_BLOCKIFY,
            )
            return

    # Preserve runtime strides and group counts on the general 64-bit path.
    power_of_two_groups = groups & (groups - 1) == 0
    block_size = min(block, _BLOCK_SIZE)
    _grouped_gemma_rmsnorm_kernel[(n * groups,)](
        x,
        weight,
        output,
        groups,
        group_dim,
        groups.bit_length() - 1 if power_of_two_groups else 0,
        x.stride(0),
        stride_w,
        eps,
        BLOCK_SIZE=block_size,
        SINGLE_PASS=group_dim <= block_size,
        CONTIGUOUS_ROWS=group_dim >= 1024 and x.stride(0) == dim,
        POWER_OF_TWO_GROUPS=power_of_two_groups,
        WEIGHT_ALIGNMENT=min(16, group_dim & -group_dim),
        num_warps=4,
        num_stages=1,
        **DISABLE_AUTO_BLOCKIFY,
    )


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    """Normalize each group in FP32 and return a fresh contiguous tensor."""
    logger.debug("GEMS_ASCEND GROUPED_GEMMA_RMSNORM")
    # Ascend registration can precede initialization of the Qwen4 package.
    from flaggems_vllm.ops.qwen4.grouped_gemma_rmsnorm import (
        _validate_grouped_gemma_rmsnorm_inputs,
    )

    eps, num_groups = _validate_grouped_gemma_rmsnorm_inputs(x, weight, eps, num_groups)
    output = x.new_empty(x.shape)
    if x.shape[0] == 0:
        return output

    device = runtime.torch_device_fn
    context = (
        nullcontext()
        if device.current_device() == x.device.index
        else device.device(x.device)
    )
    with context:
        _launch_grouped_gemma_rmsnorm(x, weight, output, eps, num_groups)
    return output
