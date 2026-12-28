# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Bit-preserving head padding on Hygon."""

import logging
import math

import triton

from flaggems_vllm import runtime
from flaggems_vllm.ops.pad_indexer_heads import (
    _launch_pad_indexer_heads,
    _pad_indexer_heads_kernel,
    _prepare_pad_indexer_heads,
    _storage_view,
)

logger = logging.getLogger(__name__)

# The bounded grid uses 64-bit products. Keep even singleton dimensions as
# tensors so the shared kernel can widen them with .to(tl.int64).
_wide_kernel = triton.jit(
    _pad_indexer_heads_kernel.jit_function.fn, do_not_specialize=["T", "H", "PAD"]
)
_GRID_LIMIT = 65535


def pad_indexer_heads(x, pad):
    logger.debug("GEMS_HYGON PAD_INDEXER_HEADS")
    out, pad = _prepare_pad_indexer_heads(x, pad)
    itemsize = x.element_size()
    unit_size = min(itemsize, 8)
    units = itemsize // unit_size
    count = out.numel() * units
    tail = tuple(x.shape[2:])
    width = math.prod(tail) * units
    contiguous = x.is_contiguous()
    heads = out.shape[1]
    if count >= 2**31:
        kernel = _wide_kernel
        grid = limit = _GRID_LIMIT
        block = 256
    elif (
        contiguous
        and count >= 1024
        and width >= 4
        and width & (width - 1) == 0
        and heads & (heads - 1) == 0
    ):
        # Four adjacent units stay in one head. Power-of-two widths and
        # head counts reduce all quotient/remainder operations to shifts/masks.
        kernel = _pad_indexer_heads_kernel.jit_function
        block = 1024
        grid = triton.cdiv(count, block)
        limit = 0
    else:
        return _launch_pad_indexer_heads(x, out, pad)

    layout = (
        () if contiguous else tail,
        () if contiguous else x.stride(),
        units,
        heads,
        x.shape[1] != 0,
    )
    with runtime.torch_device_fn.device(x.device):
        kernel[(grid,)](
            _storage_view(x, unit_size),
            _storage_view(out, unit_size),
            x.shape[0],
            x.shape[1],
            pad,
            math.prod(tail),
            itemsize,
            contiguous,
            layout,
            limit,
            BLOCK=block,
            num_warps=4,
            num_stages=1,
        )
    return out
