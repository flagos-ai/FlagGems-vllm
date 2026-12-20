# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""T-Head PPU HC collapse with token/hidden tiling."""

import logging

import triton
import triton.language as tl

from flaggems_vllm.ops.hc_collapse import validate_inputs
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _hc_collapse_thead_kernel(
    X,
    P,
    Y,
    T: tl.constexpr,
    HC: tl.constexpr,
    H: tl.constexpr,
    ST: tl.constexpr,
    SC: tl.constexpr,
    SH: tl.constexpr,
    PT: tl.constexpr,
    PC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid = (rows[:, None] < T) & (cols[None, :] < H)
    acc = tl.full((BLOCK_T, BLOCK_H), 0, tl.float32)
    for channel in tl.range(HC, loop_unroll_factor=4):
        w = tl.load(P + rows * PT + channel * PC, rows < T, other=0)
        x = tl.load(
            X + rows[:, None] * ST + channel * SC + cols[None, :] * SH,
            valid,
            other=0,
        ).to(tl.float32)
        acc += w[:, None] * x
    tl.store(Y + rows[:, None] * H + cols[None, :], acc, valid)


def _launch(x, pre_mix, out, block_t, block_h, warps):
    t, hc, h = x.shape
    _hc_collapse_thead_kernel[(triton.cdiv(t, block_t), triton.cdiv(h, block_h))](
        x,
        pre_mix,
        out,
        t,
        hc,
        h,
        *x.stride(),
        *pre_mix.stride(),
        block_t,
        block_h,
        num_warps=warps,
        enable_fp_fusion=False,
    )


def _config(t, h, contiguous):
    # Large narrow rows benefit from grouping tokens into a CTA. Strided
    # inputs favor narrower tiles to avoid excess memory transactions.
    if h <= 128:
        block_h = triton.next_power_of_2(h)
        return (4, block_h, 2) if contiguous and t >= 128 else (1, block_h, 1)
    if h <= 1024:
        return (1, 256, 2) if contiguous else (1, 512, 4)
    if t <= 8:
        return 1, 128, 1
    if contiguous:
        return 1, 512, 4
    return (1, 128, 1) if t >= 512 else (1, 256, 2)


def hc_collapse(x, pre_mix):
    logger.debug("GEMS_THEAD HC_COLLAPSE")
    validate_inputs(x, pre_mix)
    t, hc, h = x.shape
    if not t or not h:
        return x.new_empty((t, h))
    if not hc:
        return x.new_zeros((t, h))
    out = x.new_empty((t, h))
    with torch_device_fn.device(x.device):
        _launch(x, pre_mix, out, *_config(t, h, x.stride(2) == 1))
    return out
