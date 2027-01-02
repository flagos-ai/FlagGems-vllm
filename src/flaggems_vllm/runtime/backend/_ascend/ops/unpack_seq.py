# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend unpack_seq: a generic kernel plus a TensorView fast path.

Both kernels are persistent: they launch one program per vector core and walk
the (sequence, tile) grid, carrying the sequence's start row across tiles. The
TensorView path moves whole tiles through a strided view instead of masked
element pointers, and relies on the output view's shape ending at the last row
of the sequence so that the rows of a tail tile which lie past the sequence are
dropped by the store rather than written into the next sequence.
"""

from __future__ import annotations

import logging

import torch
import torch_npu
import triton
import triton.language as tl

from flaggems_vllm.ops.data_movement import contiguous_copy
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.runtime.backend._ascend.tensorview import (
    HAS_TENSORVIEW,
    next_pow2,
    tensorview_call,
    tile_fits_ub,
    tile_rows_for_ub,
)

logger = logging.getLogger(__name__)

# A TV tile spans every feature of BLOCK_T rows, so its height is what the
# Unified Buffer budget decides; cap it so a narrow row does not ask for a tile
# taller than the grid.
_MAX_TILE_ROWS = 128
_LIVE_TILES = 1

# Above this batch size the TV kernel reads the prefix with one masked vector
# load; at or below it, a serial walk over `lengths` is faster. The serial form
# costs O(seq) scalar loads once per program and the vector form one BLOCK_B
# load plus a reduce, so the choice is a function of B alone. Measured at
# Lmax = 512, D = 128, fp16 (tv_debug/probe_prefix_threshold.py, device clock):
#
#   B        8      32      64     128     256     512
#   serial   1.33x  1.80x   1.84x  1.94x   1.13x   0.54x   (vs vectorized)
#
# 128 rather than 256 because the two measurements at 256 disagree on the sign:
# this sweep puts the serial walk 1.13x ahead at Lmax = 512, while
# tv_debug/probe_prefix_in_tv.py puts it 1.38x behind at Lmax = 1024. The
# vectorized side is the safer half of that disagreement.
_SERIAL_PREFIX_MAX_B = 128

_CORE_NUM: dict = {}


def _vector_core_num(device: torch.device) -> int:
    """Cached core count: the property read costs more than the launch it sizes."""
    key = -1 if device.index is None else device.index
    cached = _CORE_NUM.get(key)
    if cached is None:
        cached = int(torch_npu.npu.get_device_properties(device).vector_core_num)
        _CORE_NUM[key] = cached
    return cached


def _persistent_grid(num_tiles: int, cores: int) -> tuple[int, int, int]:
    """Split num_tiles over at most `cores` programs. Returns (programs, per, last)."""
    per_core = -(-num_tiles // cores)
    programs = -(-num_tiles // per_core)
    last = per_core if num_tiles % per_core == 0 else num_tiles % per_core
    return programs, per_core, last


def _select_unpack_seq_config(
    B: int,
    Lmax: int,
    D: int,
    element_size: int,
) -> tuple[int, int]:
    """Tiling for the sparse decode shapes, same trigger as the public version.

    Between the two generic tilings the larger one wins: 1.53x at B = 1024, a
    wash at B = 512 (1.02x). The public version's num_warps / num_stages are
    dropped: no kernel in this file takes them, and the gain above was measured
    without them. Numbers in tv_debug/bench_ascend_vs_generic_diff.py.

    Returning 128/256 also makes the call ineligible for TensorView, and that
    part is now a known loss. The earlier justification for it ("TensorView
    loses 0.90-0.91x at these shapes") came from the host-side clock, which has
    a ~104 us per-launch floor that hides these kernels entirely; on the device
    clock TensorView at 64/64 beats this function's 128/256 generic kernel by
    5.36x at 512x16x1024 and 6.53x at 1024x16x1024
    (tv_debug/probe_sparse_decode_route.py). Left as-is because changing the
    trigger is a routing change beyond the TensorView port, not because the
    trigger is right.
    """
    if element_size <= 4 and B >= 512 and Lmax <= 16 and D >= 512:
        return 128, 256
    return 64, 64


@triton.jit
def _unpack_seq_triton_kernel(
    packed_ptr,  # [B, Lmax, D]
    out_ptr,  # [N, D]
    lengths_ptr,  # *i32, [B]
    B: tl.constexpr,
    Lmax: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,  # timesteps per program
    BLOCK_D: tl.constexpr,  # features per program
    PER_CORE_ROWS: tl.constexpr,
    LAST_CORE_ROWS: tl.constexpr,
    GRID_T: tl.constexpr,
    GRID_D: tl.constexpr,
):
    pid = tl.program_id(0)
    first_tile = pid * PER_CORE_ROWS
    pid_d = first_tile % GRID_D  # block over feature dimension
    pid_t = (first_tile // GRID_D) % GRID_T  # block over time dimension
    pid_b = first_tile // (GRID_T * GRID_D)  # batch id
    in_start = 0
    for i in range(pid_b):
        in_start += tl.load(lengths_ptr + i)

    row_len = LAST_CORE_ROWS if pid == tl.num_programs(0) - 1 else PER_CORE_ROWS
    for row_idx in tl.range(row_len):
        off_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)  # [BLOCK_T]
        off_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)  # [BLOCK_D]

        # bounds: compute start from cumulative lengths
        seq_len = tl.load(lengths_ptr + pid_b)

        # valid time positions for this block
        valid_row = off_t < seq_len

        # compute output row indices for valid (b, t)
        out_row = in_start + off_t

        # Pointers
        # packed_ptr: row-major [B, Lmax, D]
        packed_row_ptr = (
            packed_ptr + (pid_b * Lmax + off_t)[:, None] * D + off_d[None, :]
        )

        # out_ptr: row-major [N, D]
        out_row_ptr = out_ptr + out_row[:, None] * D + off_d[None, :]

        # Load from packed tensor and store to output
        d_mask = off_d[None, :] < D
        packed_vals = tl.load(packed_row_ptr, mask=valid_row[:, None] & d_mask)
        tl.store(out_row_ptr, packed_vals, mask=valid_row[:, None] & d_mask)

        carry_d = pid_d == GRID_D - 1
        carry_dt = carry_d & (pid_t == GRID_T - 1)
        new_pid_d = tl.where(carry_d, 0, pid_d + 1)
        new_pid_t = tl.where(carry_dt, 0, tl.where(carry_d, pid_t + 1, pid_t))
        new_pid_b = tl.where(carry_dt, pid_b + 1, pid_b)
        new_in_start = tl.where(carry_dt, in_start + seq_len, in_start)
        pid_d = new_pid_d
        pid_t = new_pid_t
        pid_b = new_pid_b
        in_start = new_in_start


def _unpack_seq_generic(packed, lengths_i32, block_t, block_d, B, Lmax, D, N):
    grid_t = -(-Lmax // block_t)
    grid_d = -(-D // block_d)
    out = torch.empty((N, D), device=packed.device, dtype=packed.dtype)
    programs, per_core, last_core = _persistent_grid(
        B * grid_t * grid_d, _vector_core_num(packed.device)
    )
    _unpack_seq_triton_kernel[(programs,)](
        packed,
        out,
        lengths_i32,
        B,
        Lmax,
        D,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        PER_CORE_ROWS=per_core,
        LAST_CORE_ROWS=last_core,
        GRID_T=grid_t,
        GRID_D=grid_d,
        **DISABLE_AUTO_BLOCKIFY,
    )
    return out


def _unpack_tv_rows(D: int, element_size: int) -> int:
    return tile_rows_for_ub(next_pow2(D) * element_size, _LIVE_TILES, _MAX_TILE_ROWS)


def _unpack_tv_tile_rows(Lmax: int, D: int, element_size: int) -> int:
    return min(_unpack_tv_rows(D, element_size), next_pow2(Lmax))


def _unpack_tv_eligible(packed, block_t, block_d, B, Lmax, D, N) -> bool:
    if not HAS_TENSORVIEW:
        return False
    # block_t/block_d are the generic kernel's tiling. A TV tile always spans
    # every feature and sizes its height from the UB budget, so it cannot honor
    # them; leave an explicitly tuned call on the generic path.
    if block_t != 64 or block_d != 64:
        return False
    if B < 1 or Lmax < 1 or D < 1 or N < 1:
        return False
    if not packed.is_contiguous():
        return False
    return tile_fits_ub(next_pow2(D) * packed.element_size(), _LIVE_TILES)


if HAS_TENSORVIEW:
    import triton.experimental.tle as tle

    @triton.jit
    def _unpack_seq_tv_kernel(
        packed_ptr,  # [B, Lmax, D]
        out_ptr,  # [N, D]
        lengths_ptr,  # *i32, [B]
        packed_rows,  # B * Lmax
        max_len,  # Lmax
        D: tl.constexpr,
        BLOCK_B: tl.constexpr,  # next_power_of_2(B), vectorized prefix only
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        GRID_T: tl.constexpr,
        PER_CORE_TILES: tl.constexpr,
        LAST_CORE_TILES: tl.constexpr,
        SERIAL_PREFIX: tl.constexpr,
    ):
        pid = tl.program_id(0)
        first_tile = pid * PER_CORE_TILES
        seq = first_tile // GRID_T
        tile = first_tile % GRID_T

        # A persistent program pays this once and then carries `start` across
        # its tiles. Which form is cheaper depends on B; see
        # _SERIAL_PREFIX_MAX_B.
        if SERIAL_PREFIX:
            start = 0
            for i in range(seq):
                start += tl.load(lengths_ptr + i)
        else:
            off_b = tl.arange(0, BLOCK_B)
            start = tl.sum(
                tl.load(lengths_ptr + off_b, mask=off_b < seq, other=0), axis=0
            )

        # The padded input needs only one view: a tail tile reaching past the
        # last row of the tensor is clipped by the view's shape, and the rows it
        # picks up from the next sequence's padding are dropped by the store.
        packed_view = tle.make_strided_view(
            packed_ptr,
            shape=[packed_rows, D],
            strides=[D, 1],
            tile=[BLOCK_T, BLOCK_D],
            traversal_strides=[1, BLOCK_D],
        )

        count = LAST_CORE_TILES if pid == tl.num_programs(0) - 1 else PER_CORE_TILES
        for _ in tl.range(count):
            length = tl.load(lengths_ptr + seq)
            rows = tle.tile_load(
                packed_view,
                index=(seq * max_len + tile * BLOCK_T, 0),
                dst_space=tle.language.dsa.ascend.UB,
            )
            # Ending the output view at this sequence's last row is what keeps a
            # tail tile out of the next sequence, so the view is rebuilt per
            # sequence rather than hoisted.
            out_view = tle.make_strided_view(
                out_ptr,
                shape=[start + tl.minimum(length, max_len), D],
                strides=[D, 1],
                tile=[BLOCK_T, BLOCK_D],
                traversal_strides=[1, BLOCK_D],
            )
            tle.tile_store(
                out_view,
                value=rows,
                index=(start + tile * BLOCK_T, 0),
                src_space=tle.language.dsa.ascend.UB,
            )
            carry = tile == GRID_T - 1
            start = tl.where(carry, start + length, start)
            seq = tl.where(carry, seq + 1, seq)
            tile = tl.where(carry, 0, tile + 1)

    def _unpack_seq_tensorview(packed, lengths_i32, block_t, block_d, B, Lmax, D, N):
        tile_t = _unpack_tv_tile_rows(Lmax, D, packed.element_size())
        grid_t = -(-Lmax // tile_t)
        out = torch.empty((N, D), device=packed.device, dtype=packed.dtype)
        programs, per_core, last_core = _persistent_grid(
            B * grid_t, _vector_core_num(packed.device)
        )
        serial_prefix = B <= _SERIAL_PREFIX_MAX_B
        _unpack_seq_tv_kernel[(programs,)](
            packed,
            out,
            lengths_i32,
            B * Lmax,
            Lmax,
            D,
            # BLOCK_B is dead in the serial branch, and it is part of the
            # compile cache key either way, so pin it to 1 there: every B up to
            # _SERIAL_PREFIX_MAX_B then shares one compilation instead of one
            # per power of two.
            BLOCK_B=1 if serial_prefix else next_pow2(B),
            BLOCK_T=tile_t,
            BLOCK_D=next_pow2(D),
            GRID_T=grid_t,
            PER_CORE_TILES=per_core,
            LAST_CORE_TILES=last_core,
            SERIAL_PREFIX=serial_prefix,
            **DISABLE_AUTO_BLOCKIFY,
        )
        return out


def unpack_seq_triton(
    packed_tensor: torch.Tensor,
    lengths: torch.Tensor,
    block_t: int = 64,
    block_d: int = 64,
    *,
    total_tokens: int | None = None,
) -> torch.Tensor:
    logger.debug("GEMS UNPACK_SEQ_TRITON")
    original_shape = packed_tensor.shape
    if len(original_shape) > 3:
        B, Lmax = original_shape[:2]
        packed_reshaped = packed_tensor.reshape(B, Lmax, -1)
        D = packed_reshaped.shape[2]
    else:
        B, Lmax, D = packed_tensor.shape
        packed_reshaped = packed_tensor

    N = int(lengths.sum().item()) if total_tokens is None else total_tokens

    # Any of these leaves no tile to walk: N == 0 means the output holds
    # nothing, and B / Lmax / D == 0 makes the tile count zero, which
    # `_persistent_grid` cannot divide by.
    if N == 0 or B == 0 or Lmax == 0 or D == 0:
        out = torch.empty(
            (N, D), device=packed_tensor.device, dtype=packed_tensor.dtype
        )
    else:
        if block_t == 64 and block_d == 64:
            block_t, block_d = _select_unpack_seq_config(
                B, Lmax, D, packed_reshaped.element_size()
            )
        args = (
            packed_reshaped,
            contiguous_copy(lengths, torch.int32),
            block_t,
            block_d,
            B,
            Lmax,
            D,
            N,
        )
        if _unpack_tv_eligible(packed_reshaped, block_t, block_d, B, Lmax, D, N):
            out = tensorview_call(
                "UNPACK_SEQ", _unpack_seq_tensorview, _unpack_seq_generic, *args
            )
        else:
            out = _unpack_seq_generic(*args)

    if len(original_shape) > 3:
        out = out.reshape((N,) + original_shape[2:])

    return out
