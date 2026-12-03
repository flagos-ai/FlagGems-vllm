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
    _STORAGE_TYPES,
    _launch_pad_indexer_heads,
    _prepare_pad_indexer_heads,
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
    HAS_INPUT: tl.constexpr,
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
        col = (tile % TILES_PER_ROW).to(tl.int32) * BLOCK + lane
        if HAS_INPUT:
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
    HAS_INPUT: tl.constexpr,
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
        HAS_INPUT,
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
        # The fresh output gives the packed strides for the shared head/tail axes.
        if not contiguous and x.stride()[1:] != out.stride()[1:]:
            return _launch_pad_indexer_heads(x, out, pad, grid_limit=cores)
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
        # Include masked rows and columns in the signed-index range proof.
        max_index = (x.shape[0] + rows - 1) * max(output_width, row_stride) + block - 1
        if max_index >= 2**31:
            return _launch_pad_indexer_heads(x, out, pad, grid_limit=cores)
        tiles_per_row = triton.cdiv(output_width, block)
        tiles = triton.cdiv(x.shape[0], rows) * tiles_per_row
        kernel[(min(cores, tiles),)](
            triton.reinterpret(x, _STORAGE_TYPES[unit_size]),
            triton.reinterpret(out, _STORAGE_TYPES[unit_size]),
            x.shape[0],
            tiles,
            input_width,
            output_width,
            tiles_per_row,
            row_stride,
            x.shape[1] != 0,
            ROWS=rows,
            BLOCK=block,
            num_warps=4,
            num_stages=1,
        )
    return out
