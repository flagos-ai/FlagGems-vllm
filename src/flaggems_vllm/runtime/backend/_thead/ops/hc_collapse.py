# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""T-Head PPU HC collapse with token/hidden tiling."""

import logging

import triton

from flaggems_vllm.ops.hc_collapse import _launch_tiled, validate_inputs
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def _config(t: int, h: int, contiguous: bool) -> tuple[int, int, int]:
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
        _launch_tiled(x, pre_mix, out, *_config(t, h, x.stride(2) == 1))
    return out
