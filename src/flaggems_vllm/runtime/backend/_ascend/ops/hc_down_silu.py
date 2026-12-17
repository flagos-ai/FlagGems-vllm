# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Ascend kernels and launch configurations for the Qwen4 HC down projection."""

import configparser
import logging
import os
import platform
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.qwen4.hc_down_silu import (
    _hc_down_silu,
    _hc_down_silu_gemv,
    _hc_down_silu_wide_gemv,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

# Reuse the GEMV kernels with explicit tiles and no online tile search.
_gemv = libentry()(_hc_down_silu_gemv.jit_function)
_wide_gemv = libentry()(_hc_down_silu_wide_gemv.jit_function)
_launchers = {}
# FlagTree 3.5 compiled launchers take constexprs along with the tensors.
_cache_launchers = triton.__version__.startswith("3.5.")


# Conservative per-core capacities (bytes) validated for both long-K tiles.
_SHORT_TILE_CAPACITY = {
    "l1_size": 512 * 1024,
    "l0_a_size": 64 * 1024,
    "l0_b_size": 64 * 1024,
    "l0_c_size": 128 * 1024,
    "ub_size": 192 * 1024,
}


@lru_cache(maxsize=None)
def _short_gemm_cores(index):
    try:
        props = torch.npu.get_device_properties(index)
        cores = int(props.cube_core_num)
        if cores <= 0:
            return 0
        # Use the tensor's device to select its CANN resource description.
        toolkit = Path(
            os.getenv("ASCEND_HOME_PATH")
            or os.getenv("ASCEND_TOOLKIT_HOME")
            or "/usr/local/Ascend/ascend-toolkit/latest"
        )
        profile = Path("data/platform_config") / f"{props.name}.ini"
        config = configparser.ConfigParser(interpolation=None)
        for root in (toolkit / f"{platform.machine()}-linux", toolkit):
            if config.read(root / profile):
                break
        if all(
            config.getint("AICoreSpec", key) >= size
            for key, size in _SHORT_TILE_CAPACITY.items()
        ):
            return cores
    except (AttributeError, TypeError, ValueError, RuntimeError, configparser.Error):
        pass
    return 0


def _gemm_tile(m, k, width, sx, sw, index):
    if k == 10240 and width == 324 and sx == sw == k and m <= 48:
        cores = _short_gemm_cores(index)
        # Spread a single row tile over more cores if all column tiles fit in one wave.
        if m <= 16 and triton.cdiv(width, 16) <= cores:
            return 16, 16, 1024
        if cores:
            return 16, 32, 512
    # A larger output tile reuses weights across more rows at prefill sizes.
    # On 910B1 this wins for both dense and row-padded model projections.
    if m >= 512 and k == 10240 and width == 324 and sx >= k and sw >= k:
        return 64, 64, 128
    return 16, 32, 128


@libentry()
@triton.jit
def _hc_down_silu_gemm_ascend(
    X,
    W,
    O,
    SHAPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    M: tl.constexpr = SHAPE[0]
    K: tl.constexpr = SHAPE[1]
    N: tl.constexpr = SHAPE[2]
    RANK: tl.constexpr = SHAPE[3]
    HC: tl.constexpr = SHAPE[4]
    SX: tl.constexpr = SHAPE[5]
    SW: tl.constexpr = SHAPE[6]
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        k = start * BLOCK_K + offsets
        x = tl.load(
            X + rows[:, None] * SX + k[None, :],
            (rows[:, None] < M) & (k[None, :] < K),
            other=0,
        )
        weight = tl.load(
            W + columns[None, :] * SW + k[:, None],
            (columns[None, :] < RANK + HC) & (k[:, None] < K),
            other=0,
        )
        acc = tl.dot(x, weight, acc)

    # HFusion can fold the FP32 -> BF16 -> FP32 cast pair after a dot.
    # Widen the rounded BF16 bits exactly before scaling in FP32.
    bits = acc.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    rounded = (bits.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    z = rounded * (1.0 / HC)
    value = tl.where(columns[None, :] < RANK, z * tl.sigmoid(z), rounded)
    tl.store(
        O + rows[:, None] * N + columns[None, :],
        value,
        (rows[:, None] < M) & (columns[None, :] < RANK + HC),
    )


def _launch(x, weight, output, dimensions, wide):
    key = None
    index = x.device.index
    if (
        _cache_launchers
        and not wide
        and (x.data_ptr() | weight.data_ptr() | output.data_ptr()) % 16 == 0
    ):
        # BF16 and pointer alignment are fixed on this path. The compiled
        # launcher uses the current stream and receives fresh tensors each call.
        key = (index, dimensions)
        entry = _launchers.get(key)
        if entry is not None:
            runner, constants = entry
            runner(x, weight, output, *constants)
            return
    m, k, n, rank, hc, sx, sw = dimensions
    width = rank + hc
    if wide or m <= 4 or k < 2048:
        # GEMV reads the row from the grid. Keep M out of its compilation key.
        kernel = _wide_gemv if wide else _gemv
        shape = (0, k, n, rank, hc, sx, sw, 2 if wide else 1)
        grid = (m, triton.cdiv(width, 4))
        constants = (shape, 4, 1024)
        stages = 1
    else:
        bm, bn, bk = _gemm_tile(m, k, width, sx, sw, index)
        grid = (triton.cdiv(m, bm), triton.cdiv(width, bn))
        kernel = _hc_down_silu_gemm_ascend
        constants = ((*dimensions, 0), bm, bn, bk)
        stages = 2
    compiled, _ = kernel[grid](
        x, weight, output, *constants, num_warps=4, num_stages=stages
    )
    if key is not None and len(_launchers) < 256:
        _launchers[key] = compiled[(*grid, 1)], constants


def hc_down_silu(
    x: torch.Tensor, weight: torch.Tensor, rank: int, hc: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return activation and injection views of the packed BF16 projection."""
    logger.debug("GEMS_ASCEND HC_DOWN_SILU")
    return _hc_down_silu(x, weight, rank, hc, _launch)
