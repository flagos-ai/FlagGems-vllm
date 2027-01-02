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

"""Ascend pack_seq: a generic kernel plus a TensorView fast path.

Both kernels are persistent: they launch one program per vector core and walk
the (sequence, tile) grid, carrying the sequence's start row across tiles. The
TensorView path moves whole tiles through a strided view. Two properties of the
views carry the bounds work that the generic kernel does with masks: the input
view's shape ends at the last input row, so a tile that reaches past it is
clipped instead of faulting, and the output view's shape ends at the last row of
the sequence, so a tail tile cannot spill into the next sequence.

uint8 takes a second TensorView path: one kernel writes the pad over the whole
output and another stores only the valid rows. That exists because a one-byte
pad tile inside the loop is miscompiled by this toolchain, not for speed, and
it is gated on output size because of the extra launch.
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
# taller than the grid. The pad tile is live alongside the loaded tile.
_MAX_TILE_ROWS = 128
_LIVE_TILES = 2

# Above this batch size the TV kernels read the prefix with one masked vector
# load; at or below it, a serial walk over `lengths` is faster. See the same
# constant in unpack_seq.py for the measurement and why the threshold is 128.
_SERIAL_PREFIX_MAX_B = 128

# uint8 goes through a fill kernel plus a store kernel rather than selecting the
# pad in-kernel (see _pack_tv_eligible). That costs one extra launch, so it only
# pays once the output is big enough to dwarf it. Measured, device clock
# (tv_debug/probe_uint8_fill_gate.py), as a ratio over the generic kernel:
#
#   out elems   4096    32768   131072   262144   524288   2097152
#   two/gen     0.545x  0.839x  0.957x   1.101x   1.113x   1.232x
_BYTE_FILL_MIN_ELEMS = 1 << 18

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


def _select_pack_seq_config(
    B: int,
    Lmax: int,
    D: int,
    element_size: int,
) -> tuple[int, int]:
    """Tiling for the sparse decode shapes, same trigger as the public version.

    Between the two generic tilings: 1.57x at B = 1024, 0.97x at B = 512. The
    public version's num_warps / num_stages are dropped: no kernel in this file
    takes them, and the gain above was measured without them. Numbers in
    tv_debug/bench_ascend_vs_generic_diff.py.

    Returning 128/256 also makes the call ineligible for TensorView, and that
    part is now a known loss. The earlier justification for it ("the call takes
    the TensorView path there, 0.90x") came from the host-side clock, which has
    a ~104 us per-launch floor that hides these kernels entirely; on the device
    clock TensorView at 64/64 beats this function's 128/256 generic kernel by
    4.96x at 512x16x1024 fp16, 5.70x at 1024x16x1024 fp16 and 1.45x at
    512x16x1024 uint8 (tv_debug/probe_sparse_decode_route.py). Left as-is
    because changing the trigger is a routing change beyond the TensorView
    port, not because the trigger is right.
    """
    if element_size <= 2 and B >= 512 and Lmax <= 16 and D >= 1024:
        return 128, 256
    return 64, 64


@triton.jit
def _pack_seq_kernel(
    x_ptr,  # [N, D]
    out_ptr,  # [B, Lmax, D]
    lengths_ptr,  # *i32, [B]
    N: tl.constexpr,
    D: tl.constexpr,
    Lmax: tl.constexpr,
    PAD_VALUE: tl.constexpr,
    PAD_IS_UINT8: tl.constexpr,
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

        # Compute start index and sequence length from cumulative lengths.
        seq_len = tl.load(lengths_ptr + pid_b)

        # valid time positions for this block
        t_mask = off_t < Lmax

        # compute input row indices for valid (b, t)
        in_row = in_start + off_t
        valid_row = off_t < seq_len

        # Pointers
        # x_ptr: row-major [N, D]
        x_row_ptr = x_ptr + in_row[:, None] * D + off_d[None, :]

        # out_ptr: row-major [B, Lmax, D]
        out_row_ptr = out_ptr + (pid_b * Lmax + off_t)[:, None] * D + off_d[None, :]

        # Initialize with PAD. PAD_IS_UINT8 selects the pad tensor's dtype so
        # integer-typed outputs (e.g. MXFP4 packed nibbles, ue8m0 scale bytes)
        # get an exact-byte pad rather than going through an fp32->uint8 cast
        # that's implementation-defined outside of value 0.
        d_mask = off_d[None, :] < D
        if PAD_IS_UINT8:
            pad_val = tl.full((), PAD_VALUE, tl.uint8)
        else:
            pad_val = tl.full((), PAD_VALUE, tl.float32)

        x_vals = tl.load(x_row_ptr, mask=valid_row[:, None] & d_mask, other=pad_val)
        tl.store(out_row_ptr, x_vals, mask=t_mask[:, None] & d_mask)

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


def _pack_seq_generic(
    x, lengths_i32, pad_constexpr, is_uint8, block_t, block_d, B, Lmax, D, N
):
    grid_t = -(-Lmax // block_t)
    grid_d = -(-D // block_d)
    out = torch.empty((B, Lmax, D), device=x.device, dtype=x.dtype)
    programs, per_core, last_core = _persistent_grid(
        B * grid_t * grid_d, _vector_core_num(x.device)
    )
    _pack_seq_kernel[(programs,)](
        x,
        out,
        lengths_i32,
        N,
        D,
        Lmax,
        PAD_VALUE=pad_constexpr,
        PAD_IS_UINT8=is_uint8,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        PER_CORE_ROWS=per_core,
        LAST_CORE_ROWS=last_core,
        GRID_T=grid_t,
        GRID_D=grid_d,
        **DISABLE_AUTO_BLOCKIFY,
    )
    return out


def _pack_tv_rows(D: int, element_size: int) -> int:
    return tile_rows_for_ub(next_pow2(D) * element_size, _LIVE_TILES, _MAX_TILE_ROWS)


def _pack_tv_tile_rows(Lmax: int, D: int, element_size: int) -> int:
    return min(_pack_tv_rows(D, element_size), next_pow2(Lmax))


def _pack_tv_eligible(x, block_t, block_d, B, Lmax, D, N) -> bool:
    if not HAS_TENSORVIEW:
        return False
    # block_t/block_d are the generic kernel's tiling. A TV tile always spans
    # every feature and sizes its height from the UB budget, so it cannot honor
    # them; leave an explicitly tuned call on the generic path.
    if block_t != 64 or block_d != 64:
        return False
    if B < 1 or Lmax < 1 or D < 1 or N < 1:
        return False
    if not x.is_contiguous():
        return False
    element_size = x.element_size()
    if not tile_fits_ub(next_pow2(D) * element_size, _LIVE_TILES):
        return False
    # One-byte element types cannot select the pad inside the loop: this
    # toolchain mishandles the pad tile for them. With one tile per program it
    # aborts bishengir-compile in PlanMemory, and with more than one it applies
    # the pad on the first tile only and stores raw input rows past the sequence
    # length on the rest -- silently wrong output. fp16 and fp32 are correct at
    # the same BLOCK_T, tiles-per-program and sequence layout, so the defect
    # tracks the element size rather than the kernel's indexing. Raised to the
    # compiler side; measurements, the abort and standalone reproducers are in
    # log/20261202_packSeq_tvUint8PadTile.log
    #
    # uint8 instead writes the pad with its own kernel first and then stores
    # only the valid rows, which needs no in-loop pad at all. That is worth an
    # extra launch only on a large enough output, and only for uint8: int8 has
    # no exact-byte pad on this path today (the generic kernel routes its pad
    # through fp32, which the tests pin as the current int8 behaviour), so
    # leave signed bytes where they are rather than change their semantics.
    if element_size == 1:
        return x.dtype == torch.uint8 and B * Lmax * D >= _BYTE_FILL_MIN_ELEMS
    return True


if HAS_TENSORVIEW:
    import triton.experimental.tle as tle

    @triton.jit
    def _pack_seq_tv_kernel(
        x_ptr,  # [N, D]
        out_ptr,  # [B, Lmax, D]
        lengths_ptr,  # *i32, [B]
        num_rows,  # N
        max_len,  # Lmax
        D: tl.constexpr,
        PAD_VALUE: tl.constexpr,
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
        rows_in_tile = tl.arange(0, BLOCK_T)

        # The ragged input needs only one view: it ends at the last input row,
        # so a tile reaching past it is clipped rather than faulting.
        x_view = tle.make_strided_view(
            x_ptr,
            shape=[num_rows, D],
            strides=[D, 1],
            tile=[BLOCK_T, BLOCK_D],
            traversal_strides=[1, BLOCK_D],
        )

        count = LAST_CORE_TILES if pid == tl.num_programs(0) - 1 else PER_CORE_TILES
        for _ in tl.range(count):
            length = tl.load(lengths_ptr + seq)
            # Keep every load on the whole-tile DMA path: a tile that starts
            # past the end of the sequence is moved back to the sequence start,
            # and the pad below overwrites all of it anyway. A tile with no
            # in-bounds row would otherwise take an element-by-element fill.
            first = tl.where(tile * BLOCK_T < length, tile * BLOCK_T, 0)
            rows = tle.tile_load(
                x_view,
                index=(start + first, 0),
                dst_space=tle.language.dsa.ascend.UB,
            )
            valid = (tile * BLOCK_T + rows_in_tile) < length
            pad = tl.full([BLOCK_T, BLOCK_D], PAD_VALUE, rows.dtype)
            rows = tl.where(valid[:, None], rows, pad)
            # Ending the output view at this sequence's last row is what keeps a
            # tail tile out of the next sequence, so the view is rebuilt per
            # sequence rather than hoisted.
            out_view = tle.make_strided_view(
                out_ptr,
                shape=[(seq + 1) * max_len, D],
                strides=[D, 1],
                tile=[BLOCK_T, BLOCK_D],
                traversal_strides=[1, BLOCK_D],
            )
            tle.tile_store(
                out_view,
                value=rows,
                index=(seq * max_len + tile * BLOCK_T, 0),
                src_space=tle.language.dsa.ascend.UB,
            )
            carry = tile == GRID_T - 1
            start = tl.where(carry, start + length, start)
            seq = tl.where(carry, seq + 1, seq)
            tile = tl.where(carry, 0, tile + 1)

    @triton.jit
    def _pack_seq_fill_kernel(
        out_ptr,  # [B, Lmax, D]
        total_rows,  # B * Lmax
        D: tl.constexpr,
        PAD_VALUE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Write PAD_VALUE over the whole output, one tile per program.

        Only used for the byte path: it needs the pad in place before the store
        kernel runs, because that kernel writes nothing outside the sequences.
        """
        pad = tl.full([BLOCK_T, BLOCK_D], PAD_VALUE, out_ptr.dtype.element_ty)
        view = tle.make_strided_view(
            out_ptr,
            shape=[total_rows, D],
            strides=[D, 1],
            tile=[BLOCK_T, BLOCK_D],
            traversal_strides=[1, BLOCK_D],
        )
        tle.tile_store(
            view,
            value=pad,
            index=(tl.program_id(0) * BLOCK_T, tl.program_id(1) * BLOCK_D),
            src_space=tle.language.dsa.ascend.UB,
        )

    @triton.jit
    def _pack_seq_tv_bytes_kernel(
        x_ptr,  # [N, D]
        out_ptr,  # [B, Lmax, D], already filled with the pad
        lengths_ptr,  # *i32, [B]
        num_rows,  # N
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
        """Same walk as _pack_seq_tv_kernel with no in-loop pad select.

        The output view ends at this sequence's last valid row instead of at the
        end of its padded slot, so the store drops the rows past the sequence
        rather than padding them -- _pack_seq_fill_kernel has already written
        the pad there. That keeps a one-byte pad tile out of the kernel, which
        is what this toolchain gets wrong (see _pack_tv_eligible).
        """
        pid = tl.program_id(0)
        first_tile = pid * PER_CORE_TILES
        seq = first_tile // GRID_T
        tile = first_tile % GRID_T

        if SERIAL_PREFIX:
            start = 0
            for i in range(seq):
                start += tl.load(lengths_ptr + i)
        else:
            off_b = tl.arange(0, BLOCK_B)
            start = tl.sum(
                tl.load(lengths_ptr + off_b, mask=off_b < seq, other=0), axis=0
            )

        x_view = tle.make_strided_view(
            x_ptr,
            shape=[num_rows, D],
            strides=[D, 1],
            tile=[BLOCK_T, BLOCK_D],
            traversal_strides=[1, BLOCK_D],
        )

        count = LAST_CORE_TILES if pid == tl.num_programs(0) - 1 else PER_CORE_TILES
        for _ in tl.range(count):
            length = tl.load(lengths_ptr + seq)
            # A tile starting past the sequence end is moved back to the
            # sequence start: it then re-stores rows this program already wrote
            # with the same values, which is idempotent, and keeps the load on
            # the whole-tile DMA path. Without that, `start + tile * BLOCK_T`
            # could run past the last input row.
            first = tl.where(tile * BLOCK_T < length, tile * BLOCK_T, 0)
            rows = tle.tile_load(
                x_view,
                index=(start + first, 0),
                dst_space=tle.language.dsa.ascend.UB,
            )
            out_view = tle.make_strided_view(
                out_ptr,
                shape=[seq * max_len + length, D],
                strides=[D, 1],
                tile=[BLOCK_T, BLOCK_D],
                traversal_strides=[1, BLOCK_D],
            )
            tle.tile_store(
                out_view,
                value=rows,
                index=(seq * max_len + first, 0),
                src_space=tle.language.dsa.ascend.UB,
            )
            carry = tile == GRID_T - 1
            start = tl.where(carry, start + length, start)
            seq = tl.where(carry, seq + 1, seq)
            tile = tl.where(carry, 0, tile + 1)

    def _pack_seq_tensorview(
        x, lengths_i32, pad_constexpr, is_uint8, block_t, block_d, B, Lmax, D, N
    ):
        tile_t = _pack_tv_tile_rows(Lmax, D, x.element_size())
        grid_t = -(-Lmax // tile_t)
        tile_d = next_pow2(D)
        out = torch.empty((B, Lmax, D), device=x.device, dtype=x.dtype)
        programs, per_core, last_core = _persistent_grid(
            B * grid_t, _vector_core_num(x.device)
        )
        serial_prefix = B <= _SERIAL_PREFIX_MAX_B
        # BLOCK_B is dead in the serial branch, and it is part of the compile
        # cache key either way, so pin it to 1 there: every B up to
        # _SERIAL_PREFIX_MAX_B then shares one compilation instead of one per
        # power of two.
        block_b = 1 if serial_prefix else next_pow2(B)
        if is_uint8:
            _pack_seq_fill_kernel[(-(-B * Lmax // tile_t), -(-D // tile_d))](
                out,
                B * Lmax,
                D,
                PAD_VALUE=pad_constexpr,
                BLOCK_T=tile_t,
                BLOCK_D=tile_d,
                **DISABLE_AUTO_BLOCKIFY,
            )
            _pack_seq_tv_bytes_kernel[(programs,)](
                x,
                out,
                lengths_i32,
                N,
                Lmax,
                D,
                BLOCK_B=block_b,
                BLOCK_T=tile_t,
                BLOCK_D=tile_d,
                GRID_T=grid_t,
                PER_CORE_TILES=per_core,
                LAST_CORE_TILES=last_core,
                SERIAL_PREFIX=serial_prefix,
                **DISABLE_AUTO_BLOCKIFY,
            )
            return out
        _pack_seq_tv_kernel[(programs,)](
            x,
            out,
            lengths_i32,
            N,
            Lmax,
            D,
            PAD_VALUE=pad_constexpr,
            BLOCK_B=block_b,
            BLOCK_T=tile_t,
            BLOCK_D=tile_d,
            GRID_T=grid_t,
            PER_CORE_TILES=per_core,
            LAST_CORE_TILES=last_core,
            SERIAL_PREFIX=serial_prefix,
            **DISABLE_AUTO_BLOCKIFY,
        )
        return out


def pack_seq_triton(
    x: torch.Tensor,
    lengths: torch.Tensor,
    pad_value: float | int = -float("inf"),
    block_t: int = 64,
    block_d: int = 64,
    *,
    max_length: int | None = None,
) -> torch.Tensor:
    logger.debug("GEMS PACK_SEQ_TRITON")
    is_uint8 = x.dtype == torch.uint8
    if is_uint8:
        assert (
            isinstance(pad_value, int) and 0 <= pad_value <= 255
        ), f"uint8 pack requires an integer pad in [0, 255], got {pad_value!r}"
        pad_constexpr: int | float = int(pad_value)
    else:
        pad_constexpr = float(pad_value)

    original_shape = x.shape
    if len(original_shape) > 2:
        N = original_shape[0]
        x_reshaped = x.reshape(N, -1)
        D = x_reshaped.shape[1]
    else:
        N, D = x.shape
        x_reshaped = x

    B = lengths.numel()
    Lmax = int(lengths.max().item()) if max_length is None else max_length

    # Only skip the launch when the output holds nothing. N == 0 with an
    # explicit max_length still has to write the pad, and the generic kernel
    # already does that: every row masks out of the load and takes pad_val.
    if B == 0 or Lmax == 0 or D == 0:
        out = torch.empty((B, Lmax, D), device=x.device, dtype=x.dtype)
    else:
        if block_t == 64 and block_d == 64:
            block_t, block_d = _select_pack_seq_config(
                B, Lmax, D, x_reshaped.element_size()
            )
        args = (
            x_reshaped,
            contiguous_copy(lengths, torch.int32),
            pad_constexpr,
            is_uint8,
            block_t,
            block_d,
            B,
            Lmax,
            D,
            N,
        )
        if _pack_tv_eligible(x_reshaped, block_t, block_d, B, Lmax, D, N):
            out = tensorview_call(
                "PACK_SEQ", _pack_seq_tensorview, _pack_seq_generic, *args
            )
        else:
            out = _pack_seq_generic(*args)

    if len(original_shape) > 2:
        out = out.reshape((B, Lmax) + original_shape[1:])

    return out
