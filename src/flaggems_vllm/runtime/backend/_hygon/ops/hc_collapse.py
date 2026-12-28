# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hygon BW HC collapse with token/hidden tiling."""

import logging

import triton

from flaggems_vllm.ops.hc_collapse import _launch_tiled, validate_inputs
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def _config(t: int, h: int, contiguous: bool) -> tuple[int, int, int]:
    # BW has 80 CUs and 64 lanes per wave. Use narrow waves for decode,
    # larger contiguous tiles for prefill, and group short rows for throughput.
    if h <= 128:
        block_h = triton.next_power_of_2(h)
        if t >= 128:
            return 4, block_h, 1 if contiguous else 2
        return 1, block_h, 1
    if h <= 1024:
        if t <= 8:
            return 1, 64 if contiguous else 128, 1
        return 1, min(triton.next_power_of_2(h), 512), 2
    if t <= 2:
        return 1, 64, 1
    if t <= 8:
        return (1, 256, 2) if contiguous else (1, 512, 4)
    if t <= 64:
        return 1, 512, 4 if contiguous else 2
    if t <= 256:
        return (1, 2048, 4) if contiguous else (1, 256, 1)
    return (1, 1024, 2) if contiguous else (1, 2048, 4)


def hc_collapse(x, pre_mix):
    logger.debug("GEMS_HYGON HC_COLLAPSE")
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
