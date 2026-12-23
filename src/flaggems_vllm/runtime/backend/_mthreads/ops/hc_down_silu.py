# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MUSA schedules for BF16 HC down projection."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.qwen4.hc_down_silu import (
    _hc_down_silu,
    _hc_down_silu_epilogue,
    _hc_down_silu_gemm,
    _hc_down_silu_gemv,
)
from flaggems_vllm.ops.qwen4.hc_down_silu import _launch as _generic_launch
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

# Reuse the generic arithmetic with fixed tiles and independent launch caches.
_gemv = libentry()(_hc_down_silu_gemv.jit_function)
_gemm = libentry()(_hc_down_silu_gemm.jit_function)


@libentry()
@triton.jit
def _split_k(
    X,
    W,
    Partial,
    SHAPE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLITS: tl.constexpr,
):
    M: tl.constexpr = SHAPE[0]
    K: tl.constexpr = SHAPE[1]
    C: tl.constexpr = SHAPE[3] + SHAPE[4]
    SX: tl.constexpr = SHAPE[5]
    SW: tl.constexpr = SHAPE[6]
    tl.static_assert(K % (SPLITS * BLOCK_K) == 0)
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 32 + tl.arange(0, 32)
    part = tl.program_id(2)
    offsets = part * (K // SPLITS) + tl.arange(0, BLOCK_K)
    acc = tl.full((32, 32), 0, tl.float32)
    for block in range(K // (SPLITS * BLOCK_K)):
        k = offsets + block * BLOCK_K
        x = tl.load(X + rows[:, None] * SX + k[None, :], rows[:, None] < M, other=0)
        w = tl.load(W + cols[:, None] * SW + k[None, :], cols[:, None] < C, other=0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        Partial + (part * M + rows[:, None]) * C + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < C),
    )


@libentry()
@triton.jit
def _reduce_silu(Partial, Out, SHAPE: tl.constexpr, SPLITS: tl.constexpr):
    M: tl.constexpr = SHAPE[0]
    N: tl.constexpr = SHAPE[2]
    RANK: tl.constexpr = SHAPE[3]
    HC: tl.constexpr = SHAPE[4]
    C: tl.constexpr = RANK + HC
    row = tl.program_id(0)
    cols = tl.program_id(1) * 128 + tl.arange(0, 128)
    parts = tl.arange(0, triton.next_power_of_2(SPLITS))
    partial = tl.load(
        Partial + (parts[:, None] * M + row) * C + cols[None, :],
        (parts[:, None] < SPLITS) & (cols[None, :] < C),
        other=0,
    )
    # All K partitions must be combined in FP32 before the BF16 boundary.
    value = _hc_down_silu_epilogue(tl.sum(partial, 0), cols, RANK, HC)
    tl.store(Out + row * N + cols, value, cols < C)


def _launch(x, weight, output, dimensions, wide):
    m, k, _, rank, hc, sx, sw = dimensions
    columns = rank + hc
    if wide:
        return _generic_launch(x, weight, output, dimensions, wide)

    # A narrow GEMM can collapse to a single block. Give each output its
    # own reduction, including when the input rows have gaps.
    if m <= 32 and 1024 <= k <= 4096 and columns <= 32:
        _gemv[(m, columns)](
            x, weight, output, (*dimensions, 1), 1, 2048, num_warps=8, num_stages=1
        )
        return

    if k == 10240 and columns == 324:
        dense = sx == sw == k and (x.data_ptr() | weight.data_ptr()) % 16 == 0
        if dense and m < 16:
            bn, bk, warps = (1, 2048, 8) if m <= 4 else (2, 1024, 4)
            _gemv[(m, triton.cdiv(columns, bn))](
                x,
                weight,
                output,
                (*dimensions, 1),
                bn,
                bk,
                num_warps=warps,
                num_stages=1,
            )
            return
        # Split K to keep the device busy while reusing weights across
        # 32 rows. Unaligned rows need a smaller tile and more row reuse.
        if 16 <= m <= 64 and (dense or m >= 32):
            bk, splits = (128, 20) if dense and m <= 32 else (64, 16)
            partial = torch.empty(
                (splits, m, columns), dtype=torch.float32, device=x.device
            )
            _split_k[(triton.cdiv(m, 32), triton.cdiv(columns, 32), splits)](
                x, weight, partial, dimensions, bk, splits, num_warps=4, num_stages=2
            )
            _reduce_silu[(m, triton.cdiv(columns, 128))](
                partial, output, dimensions, splits, num_warps=4, num_stages=1
            )
            return
        if dense and m >= 512:
            _gemm[(triton.cdiv(m, 32), triton.cdiv(columns, 32))](
                x,
                weight,
                output,
                (*dimensions, 0),
                32,
                32,
                128,
                num_warps=4,
                num_stages=3,
            )
            return

    _generic_launch(x, weight, output, dimensions, wide)


def hc_down_silu(
    x: torch.Tensor, weight: torch.Tensor, rank: int, hc: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project into packed BF16 activation and injection-logit views."""
    logger.debug("GEMS_MTHREADS HC_DOWN_SILU")
    return _hc_down_silu(x, weight, rank, hc, _launch)
