# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""C550 tiles for dense BF16 HC down projections."""

import logging

import torch
import triton

from flaggems_vllm.ops.qwen4.hc_down_silu import (
    _hc_down_silu,
    _hc_down_silu_gemm,
    _hc_down_silu_gemv,
)
from flaggems_vllm.ops.qwen4.hc_down_silu import _launch as _generic_launch
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_gemv = libentry()(_hc_down_silu_gemv.jit_function)
_gemm = libentry()(_hc_down_silu_gemm.jit_function)


def _launch(x, weight, output, dimensions, wide):
    m, k, _, rank, hc, sx, sw = dimensions
    width = rank + hc
    dense = not wide and sx == sw == k
    model = dense and k == 10240 and width == 324

    # A single GEMM output tile leaves most of the card idle on short,
    # narrow projections. GEMV parallelizes over individual rows and columns.
    narrow = dense and 4 < m <= 32 and 2048 <= k <= 4096 and width <= 32
    if (model and 4 < m <= 16) or narrow:
        bn = 1 if narrow else 4
        grid = (m, triton.cdiv(width, bn))
        _gemv[grid](
            x, weight, output, (*dimensions, 1), bn, 1024, num_warps=4, num_stages=1
        )
        return

    if model and 16 < m <= 49:
        bm, bn, bk = 16, 16, 512
    elif model and m >= 512:
        bm, bn, bk = 32, 32, 128
    else:
        return _generic_launch(x, weight, output, dimensions, wide)
    grid = (triton.cdiv(m, bm), triton.cdiv(width, bn))
    _gemm[grid](
        x, weight, output, (*dimensions, 0), bm, bn, bk, num_warps=4, num_stages=2
    )


def hc_down_silu(
    x: torch.Tensor, weight: torch.Tensor, rank: int, hc: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return activation and injection views of the packed BF16 projection."""
    logger.debug("GEMS_METAX HC_DOWN_SILU")
    return _hc_down_silu(x, weight, rank, hc, _launch)
