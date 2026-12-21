# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Bounded-grid head padding for Ascend."""

import logging
import math
import operator
from contextlib import nullcontext
from functools import lru_cache

import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.pad_indexer_heads import (
    _launch_pad_indexer_heads,
    _prepare_pad_indexer_heads,
    _storage_view,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _vector_cores(device_index):
    cores = operator.index(
        triton.runtime.driver.active.utils.get_device_properties(device_index)[
            "num_vectorcore"
        ]
    )
    if cores <= 0:
        raise NotImplementedError(
            "pad_indexer_heads requires a positive vector-core count"
        )
    return cores


@triton.jit(
    do_not_specialize=[
        "T",
        "TILES",
        "IN_WIDTH",
        "OUT_WIDTH",
        "TILES_PER_ROW",
        "ROW_STRIDE",
    ]
)
def _copy_rows(
    X,
    Y,
    T,
    TILES,
    IN_WIDTH,
    OUT_WIDTH,
    TILES_PER_ROW,
    ROW_STRIDE,
    INPUT_STEP: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    row_lane = tl.arange(0, ROWS)
    # Divide scalar tile IDs, leaving the vector load/store addresses affine.
    for tile in range(
        tl.program_id(0).to(tl.int64),
        TILES.to(tl.int64),
        tl.num_programs(0).to(tl.int64),
    ):
        row = (tile // TILES_PER_ROW).to(tl.int32) * ROWS + row_lane
        start = (tile % TILES_PER_ROW).to(tl.int32) * BLOCK
        col = start + lane
        if INPUT_STEP == 2:
            # Read adjacent pairs and keep the first lane. The last gap may
            # lie outside storage for a slice starting at an odd offset.
            pair_col = 2 * start + tl.arange(0, 2 * BLOCK)
            pairs = tl.load(
                X + row[:, None] * ROW_STRIDE + pair_col[None, :],
                (row[:, None] < T) & (pair_col[None, :] < 2 * IN_WIDTH - 1),
                other=0,
            )
            value, _ = tl.split(tl.reshape(pairs, (ROWS, BLOCK, 2)))
        elif INPUT_STEP == 1:
            value = tl.load(
                X + row[:, None] * ROW_STRIDE + col[None, :],
                (row[:, None] < T) & (col[None, :] < IN_WIDTH),
                other=0,
            )
        else:
            # Do not present an empty input's null pointer to CANN.
            value = tl.full((ROWS, BLOCK), 0, tl.int32)
        tl.store(
            Y + row[:, None] * OUT_WIDTH + col[None, :],
            value,
            (row[:, None] < T) & (col[None, :] < OUT_WIDTH),
        )


_pad_ragged_rows = libentry()(_copy_rows)


@libentry()
@triton.jit(do_not_specialize=["T", "TILES"])
def _pad_regular_rows(
    X,
    Y,
    T,
    TILES,
    IN_WIDTH: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    TILES_PER_ROW: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    INPUT_STEP: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _copy_rows(
        X,
        Y,
        T,
        TILES,
        IN_WIDTH,
        OUT_WIDTH,
        TILES_PER_ROW,
        ROW_STRIDE,
        INPUT_STEP,
        ROWS,
        BLOCK,
    )


def pad_indexer_heads(x, pad):
    logger.debug("GEMS_ASCEND PAD_INDEXER_HEADS")
    out, pad = _prepare_pad_indexer_heads(x, pad)
    itemsize = x.element_size()
    unit_size = min(itemsize, 8)
    units = itemsize // unit_size
    count = out.numel() * units
    if count == 0:
        return out
    device = x.device
    guard = (
        nullcontext()
        if device.index == runtime.torch_device_fn.current_device()
        else runtime.torch_device_fn.device(device)
    )
    with guard:
        cores = _vector_cores(device.index)
        width = math.prod(x.shape[2:]) * units
        output_width = out.shape[1] * width
        input_width = x.shape[1] * width
        contiguous = x.is_contiguous()
        # Flatten the head and tail only when every inner stride is the
        # same multiple of the packed output stride. Keep wide types generic
        # for stride-two slices, including the two int64 lanes of complex128.
        step = 1
        if not contiguous:
            inner = x.stride()[1:]
            packed = out.stride()[1:]
            if inner != packed:
                if itemsize > 4 or inner != tuple(2 * s for s in packed):
                    return _launch_pad_indexer_heads(x, out, pad, grid_limit=cores)
                step = 2
        row_stride = input_width if contiguous else x.stride(0) * units
        # Full and half-full power-of-two rows have a regular copy/zero split.
        # Keep their vector addressing static. Other widths share a masked tile.
        regular = (
            contiguous
            and (output_width & (output_width - 1)) == 0
            and output_width
            in (
                input_width,
                2 * input_width,
            )
        )
        if regular:
            kernel = _pad_regular_rows
            block = min(4096, output_width)
            tile_units = min(16384, 65536 // unit_size)
            rows = min(
                128,
                tile_units // block,
                triton.next_power_of_2(triton.cdiv(x.shape[0], cores)),
            )
        else:
            kernel = _pad_ragged_rows
            block, rows = 256, 2
        # Bound masked rows and columns too, including the extra lane per pair.
        max_index = (x.shape[0] + rows - 1) * max(output_width, row_stride) + block - 1
        if max_index * step >= 2**31:
            return _launch_pad_indexer_heads(x, out, pad, grid_limit=cores)
        tiles_per_row = triton.cdiv(output_width, block)
        tiles = triton.cdiv(x.shape[0], rows) * tiles_per_row
        kernel[(min(cores, tiles),)](
            _storage_view(x, unit_size),
            _storage_view(out, unit_size),
            x.shape[0],
            tiles,
            input_width,
            output_width,
            tiles_per_row,
            row_stride,
            step if x.shape[1] else 0,
            ROWS=rows,
            BLOCK=block,
            num_warps=4,
            num_stages=1,
        )
    return out
