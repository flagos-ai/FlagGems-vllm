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

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._hygon.ops.w8a8_block_int8_bmm import (
    _int8_block_bmm_kernel,
    w8a8_block_int8_bmm,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

# Nested device calls need the JIT function beneath the host launch cache.
float_scale_bmm = _int8_block_bmm_kernel.jit_function


@lru_cache(maxsize=8)
def projection_workspace(
    device: torch.device, stream: torch.cuda.Stream
) -> tuple[torch.Tensor, torch.Tensor]:
    # Each stream reuses at most 512 x 1024 partials across two K slices.
    # Tickets are reused only after the preceding kernel on this stream finishes.
    sums = torch.empty(1024 * 1024, dtype=torch.int32, device=device)
    # The largest split grid has 12 row tiles and 16 column tiles.
    tickets = torch.zeros(12 * 16, dtype=torch.int32, device=device)
    return sums, tickets


@triton.jit
def projection_scale_bounds(bits):
    power = (bits.to(tl.uint32) >> 23).to(tl.int32)
    # Pack the mantissa above the exponent so a non-power-of-two scale
    # fails the upper bound without a separate reduction.
    encoded = power | ((bits & 0x7FFFFF) << 8)
    high = tl.max(encoded, axis=1)
    low = tl.min(power, axis=1)
    valid = (low >= 63) & (high <= 159) & (high - low <= 3)
    return power, low, valid


@triton.jit
def projection_float_tile(
    X,
    Y,
    XScale,
    YScale,
    Out,
    B: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    GROUP_M: tl.constexpr = 1,
):
    float_scale_bmm(
        X,
        Y,
        XScale,
        YScale,
        Out,
        B,
        1024,
        4096,
        (0, 4096, 1),
        (0, 1, 4096),
        (0, 32, 1),
        (0, 1, 32),
        (0, 1024, 1),
        1,
        128,
        128,
        ROWS,
        COLS,
        GROUP_M,
        B % ROWS == 0,
        128,
        ACC_FP32=True,
    )


@libentry()
@triton.jit
def projection_vector(X, Y, XScale, YScale, Out, B: tl.constexpr):
    # The first grid axis matches the fallback's 16-column output tile.
    tile = tl.program_id(0)
    column_in_tile = tl.program_id(1)
    col = tile * 16 + column_in_tile
    words = tl.arange(0, 1024)
    groups = tl.arange(0, 32)
    weights = tl.load(Y.to(tl.pointer_type(tl.int32)) + col * 1024 + words)
    ys = tl.load(YScale + (tile // 8) * 32 + groups)
    rows = tl.arange(0, B)
    activations = tl.load(
        X.to(tl.pointer_type(tl.int32)) + rows[:, None] * 1024 + words[None, :]
    )
    xs = tl.load(XScale + rows[:, None] * 32 + groups[None, :])
    # Each packed dot covers four signed bytes. Finish each 128-byte
    # quantization group before applying its scale.
    partial = tl.inline_asm_elementwise(
        "v_dot4_i32_i8 $0, $1, $2, 0",
        constraints="=v,v,v",
        args=[activations, weights[None, :]],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    blocks = tl.sum(tl.reshape(partial, (B, 32, 32)), axis=2)
    bits = (xs * ys[None, :]).to(tl.int32, bitcast=True)
    power, low, valid = projection_scale_bounds(bits)
    if tl.min(valid.to(tl.int32), axis=0) == 0:
        # All 16 columns share scales, so one program can replay the tile.
        if column_in_tile == 0:
            projection_float_tile(X, Y, XScale, YScale, Out, B, 16, 16)
        return
    scale = (low << 23).to(tl.float32, bitcast=True)
    total = tl.sum(blocks << (power - low[:, None]), axis=1)
    tl.store(Out + rows * 1024 + col, total.to(tl.float32) * scale)


@triton.jit
def pack_projection_shifts(power, low, ROWS: tl.constexpr):
    # Pack two 16-group words to avoid 64-bit reductions in shared memory.
    shifts = (power - low[:, None]).to(tl.uint32)
    pairs = tl.reshape(shifts, (ROWS, 2, 16))
    lower, upper = tl.split(
        tl.sum(pairs << (tl.arange(0, 16)[None, None, :] * 2), axis=2)
    )
    return lower, upper


@triton.jit
def add_scaled_projection(acc, product, shift):
    return tl.inline_asm_elementwise(
        "v_lshl_add_u32 $0, $1, $2, $3",
        constraints="=v,v,v,v",
        args=[product, shift[:, None], acc],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@libentry()
@triton.jit
def projection_kernel(
    X,
    Y,
    XScale,
    YScale,
    Out,
    Sums,
    Tickets,
    B: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    SLICES: tl.constexpr,
):
    tile = tl.program_id(0)
    partition = tl.program_id(1) if SLICES > 1 else 0
    # Pair row tiles on large grids, including the padded tile at the end.
    GRID_M: tl.constexpr = (B + ROWS - 1) // ROWS
    GROUP_M: tl.constexpr = 2 if SLICES == 1 and B >= 4096 and GRID_M % 2 == 0 else 1
    GRID_N: tl.constexpr = 1024 // COLS
    if GROUP_M > 1:
        row_tile, col_tile = tl.swizzle2d(
            tile // GRID_N, tile % GRID_N, GRID_M, GRID_N, GROUP_M
        )
    else:
        row_tile, col_tile = tile // GRID_N, tile % GRID_N
    row = row_tile * ROWS + tl.arange(0, ROWS)
    col = col_tile * COLS + tl.arange(0, COLS)
    K_GROUPS: tl.constexpr = 32 // SLICES
    STAGGER: tl.constexpr = SLICES == 1 and (B % ROWS == 0 or B >= 2048)
    # Spread large two-slice grids over different K groups. Each slice
    # uses a full 32-bit word of 16 two-bit shifts.
    ROTATE: tl.constexpr = SLICES == 2 and B > 384
    WEIGHTS_FIRST: tl.constexpr = ROTATE and ROWS == 64
    # Nearby column tiles can start on different K groups without competing
    # for a weight block. Larger batches favor longer runs at the same offset.
    if ROTATE and B <= 448:
        phase = col_tile
    elif ROTATE:
        PHASE_TILES: tl.constexpr = 64 if COLS == 128 else 32
        phase = (tile // PHASE_TILES) % K_GROUPS
    else:
        phase = 0
    # Stagger K across row tiles that compete for the same weight blocks.
    if (SLICES == 2 and ROWS == 32 and COLS == 64) or (SLICES == 4 and COLS == 128):
        partition = partition ^ (row_tile % SLICES)
    elif SLICES == 3 and COLS == 128:
        partition = (partition + row_tile) % SLICES
    LOOP_GROUPS: tl.constexpr = 16 if STAGGER else K_GROUPS
    REMAINDER: tl.constexpr = 32 % SLICES
    if REMAINDER:
        # Give the first partitions one extra scale group to balance the K loop.
        first = partition * K_GROUPS + tl.minimum(partition, REMAINDER)
        group_count = K_GROUPS + (partition < REMAINDER).to(tl.int32)
    else:
        first = partition * K_GROUPS
        group_count = LOOP_GROUPS
    # A single small row tile has too few workgroups to hide both load latencies.
    PREFETCH: tl.constexpr = 2 if B <= 16 else 1
    if SLICES > 1:
        left_tiles = ()
        right_tiles = ()
        for lead in tl.static_range(PREFETCH):
            k0 = (first + phase + lead) * 128 + tl.arange(0, 128)
            if PREFETCH == 2:
                safe_row = tl.where(row < B, row, 0)
                left0 = tl.load(X + safe_row[:, None] * 4096 + k0[None, :])
            elif B > 64 and SLICES >= 4:
                left0 = tl.load(
                    X + tl.minimum(row, B - 1)[:, None] * 4096 + k0[None, :]
                )
            else:
                left0 = tl.load(
                    X + row[:, None] * 4096 + k0[None, :], row[:, None] < B, 0
                )
            right0 = tl.load(Y + col[None, :] * 4096 + k0[:, None])
            left_tiles += (left0,)
            right_tiles += (right0,)
    groups = tl.arange(0, 32)
    weight_group = col_tile // (128 // COLS)
    if SLICES == 1 and B % ROWS == 0:
        load_row = row
    elif (SLICES == 1 and not STAGGER) or (SLICES == 2 and ROWS == 32 and COLS == 64):
        load_row = tl.where(row < B, row, 0)
    else:
        load_row = tl.minimum(row, B - 1)
    xs = tl.load(XScale + load_row[:, None] * 32 + groups[None, :])
    ys = tl.load(YScale + weight_group * 32 + groups)
    # A shift of at most three bits bounds the INT32 sum by 2**29 for positive powers of two.
    bits = (xs * ys[None, :]).to(tl.int32, bitcast=True)
    power, low, valid = projection_scale_bounds(bits)
    # Uneven slices can cross a 16-group word boundary. For short grids,
    # align one word to the slice instead of reducing and joining two words.
    PACK_WINDOW: tl.constexpr = SLICES == 3 or (SLICES == 5 and B > 64 and B <= 96)
    if PACK_WINDOW:
        # Unsigned offsets exclude groups before this slice from the window.
        pos = (groups - first).to(tl.uint32)
        shifts = (power - low[:, None]).to(tl.uint32)
        shifted = shifts << (2 * (pos[None, :] & 15))
        word = tl.sum(tl.where(pos[None, :] < 16, shifted, 0), axis=1).to(tl.uint32)
    elif SLICES == 1:
        lower, upper = pack_projection_shifts(power, low, ROWS)
    # The FP32 path must use the same tile order when only some scales need it.
    if tl.min(valid.to(tl.int32), axis=0) == 0:
        if partition == 0:
            projection_float_tile(X, Y, XScale, YScale, Out, B, ROWS, COLS, GROUP_M)
        return
    if SLICES > 1 and not PACK_WINDOW:
        lower, upper = pack_projection_shifts(power, low, ROWS)
    if STAGGER:
        # Alternate K halves across groups of eight row tiles to spread reads.
        first = (tile // 64 % 2) * 16
    elif SLICES == 1:
        shift_bits = lower
        next_bits = upper
    elif PACK_WINDOW:
        shift_bits = word
    else:
        if REMAINDER:
            packed = (upper.to(tl.uint64) << 32) | lower.to(tl.uint64)
            shift_bits = (packed >> (first * 2)).to(tl.uint32)
        else:
            shift_bits = tl.where(first < 16, lower, upper) >> (2 * (first % 16))
        if ROTATE:
            shift_bits = tl.inline_asm_elementwise(
                "v_alignbit_b32 $0, $1, $1, $2",
                constraints="=v,v,v",
                args=[shift_bits, phase * 2],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
    # Carry one dot across iterations to overlap its shift-add with the next loads.
    # Use a shorter register lifetime for five-way splits with two scale words.
    DEFER_SHIFT: tl.constexpr = (
        STAGGER or PACK_WINDOW or SLICES == 4 or (SLICES == 2 and COLS == 64)
    )
    acc = tl.zeros((ROWS, COLS), tl.int32)
    if SLICES > 1:
        for lead in tl.static_range(PREFETCH):
            shift0 = (shift_bits & 3).to(tl.int32)
            product = tl.dot(left_tiles[lead], right_tiles[lead], out_dtype=tl.int32)
            if DEFER_SHIFT:
                pending = product
                pending_shift = shift0
            elif lead == 0:
                acc = product << shift0[:, None]
            else:
                acc = add_scaled_projection(acc, product, shift0)
            shift_bits = shift_bits if ROTATE else shift_bits >> 2
    elif DEFER_SHIFT:
        pending = acc
        pending_shift = tl.full((ROWS,), 0, tl.int32)
    # Each half uses one packed scale word. Select it outside the pipelined loop.
    for base in tl.static_range(0, K_GROUPS, LOOP_GROUPS):
        if STAGGER:
            word = tl.where((first ^ base) < 16, lower, upper)
        for step in tl.range(PREFETCH if SLICES > 1 else 0, group_count, num_stages=2):
            if DEFER_SHIFT:
                acc = add_scaled_projection(acc, pending, pending_shift)
            if STAGGER:
                group = first ^ (base + step)
            else:
                # Masking also bounds the address calculation for eight-group slices.
                offset = (
                    (step + phase) & (K_GROUPS - 1) if ROTATE or SLICES == 4 else step
                )
                group = first + offset
            k = group * 128 + tl.arange(0, 128)
            if STAGGER or WEIGHTS_FIRST:
                # Issue weight reads before the row-dependent activation loads.
                right = tl.load(Y + col[None, :] * 4096 + k[:, None])
            if STAGGER or SLICES > 1:
                # Padded rows are dropped at the output. Reuse safe scale indices.
                left = tl.load(X + load_row[:, None] * 4096 + k[None, :])
            else:
                left = tl.load(
                    X + row[:, None] * 4096 + k[None, :], row[:, None] < B, 0
                )
            if not (STAGGER or WEIGHTS_FIRST):
                right = tl.load(Y + col[None, :] * 4096 + k[:, None])
            product = tl.dot(left, right, out_dtype=tl.int32)
            if STAGGER:
                shift = ((word >> (step * 2)) & 3).to(tl.int32)
            elif ROTATE:
                # Index the rotated word directly to break the shift dependency chain.
                shift = ((shift_bits >> (step * 2)) & 3).to(tl.int32)
            else:
                shift = (shift_bits & 3).to(tl.int32)
                if SLICES == 1:
                    # Feed the upper word into the two bits vacated by each shift.
                    shift_bits = ((shift_bits >> 2) | (next_bits << 30)).to(tl.uint32)
                    next_bits = (next_bits >> 2).to(tl.uint32)
                else:
                    shift_bits = shift_bits >> 2
            if DEFER_SHIFT:
                pending = product
                pending_shift = shift
            else:
                acc = add_scaled_projection(acc, product, shift)
    if DEFER_SHIFT:
        acc = add_scaled_projection(acc, pending, pending_shift)
    if SLICES > 1:
        TILE_SIZE: tl.constexpr = ROWS * COLS
        start = Sums + tile * (TILE_SIZE * SLICES)
        if B > 64:
            # Adjacent registers of a 16x16 MMAC hold columns four apart.
            # Keep each register quartet contiguous until the final merge.
            offsets = tl.arange(0, TILE_SIZE)
            # On 64x64 tiles two waves span a row of 32 columns.
            SPAN: tl.constexpr = 32 if ROWS == 64 else COLS
            blocks = tl.reshape(acc, (ROWS // 16, 16, COLS // SPAN, SPAN // 16, 4, 4))
            partial = tl.reshape(tl.trans(blocks, 2, 0, 3, 5, 1, 4), (TILE_SIZE,))
            # The last grid slice can keep its sum in registers if all
            # peers have published theirs. Never wait for an unscheduled peer.
            if tl.program_id(1) == SLICES - 1:
                is_ready = tl.atomic_add(Tickets + tile, 0, sem="acquire") == SLICES - 1
            else:
                is_ready = False
        else:
            offsets = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
            partial = acc
            is_ready = False
        if not is_ready:
            tl.store(start + partition * TILE_SIZE + offsets, partial)
            tl.debug_barrier()
            ticket = tl.atomic_add(Tickets + tile, 1, sem="acq_rel")
            if ticket != SLICES - 1:
                return
        tl.store(Tickets + tile, 0)
        if B > 64:
            for shard in tl.static_range(1, SLICES):
                peer = (partition + shard) % SLICES
                partial += tl.load(start + peer * TILE_SIZE + offsets)
            blocks = tl.reshape(
                partial, (COLS // SPAN, ROWS // 16, SPAN // 16, 4, 16, 4)
            )
            acc = tl.reshape(tl.trans(blocks, 1, 4, 0, 2, 5, 3), (ROWS, COLS))
        else:
            acc = tl.zeros((ROWS, COLS), tl.int32)
            for shard in tl.static_range(SLICES):
                acc += tl.load(start + shard * TILE_SIZE + offsets)
    scale = (low << 23).to(tl.float32, bitcast=True)
    tl.store(
        Out + row[:, None] * 1024 + col[None, :],
        acc.to(tl.float32) * scale[:, None],
        row[:, None] < B,
    )


def single_head_projection(
    x: torch.Tensor,
    xs: torch.Tensor,
    y: torch.Tensor,
    ys: torch.Tensor,
    out: torch.Tensor,
) -> None:
    batch = x.shape[0]
    # Packed loads require four-byte alignment even for contiguous views.
    if batch in (1, 2, 4) and x.data_ptr() % 4 == 0 and y.data_ptr() % 4 == 0:
        projection_vector[(64, 16)](
            x, y, xs, ys, out, batch, num_warps=2 if batch == 4 else 1, num_stages=1
        )
        return
    # Balance active workgroups against the scratch space for split K.
    if batch <= 32:
        rows, cols, slices, warps = 16, 32, 8, 2
    elif batch <= 48:
        # Three row tiles need more K parallelism to fill the device.
        rows, cols, slices, warps = 16, 64, 8, 4
    elif batch <= 64:
        # Five K slices spread the four row tiles across 640 workgroups.
        rows, cols, slices, warps = 16, 32, 5, 2
    elif batch <= 80:
        rows, cols, slices, warps = 16, 64, 5, 2
    elif batch <= 160:
        rows, cols, slices, warps = 32, 64, 5, 4
    elif batch <= 192:
        rows, cols, slices, warps = 32, 64, 4, 2
    elif batch <= 224:
        # Eight column tiles keep four partitions within the workspace.
        rows, cols, slices, warps = 32, 128, 4, 4
    elif batch <= 256:
        rows, cols, slices, warps = 32, 64, 3, 2
    elif batch <= 320:
        # Wider tiles reuse the activation block across more output columns.
        rows, cols, slices, warps = 32, 128, 3, 4
    elif batch <= 384:
        rows, cols, slices, warps = 32, 64, 2, 2
    elif 448 < batch <= 480:
        # Keep both K partitions within three rounds of 80 workgroups.
        rows, cols, slices, warps = 32, 128, 2, 4
    elif batch <= 512:
        rows, cols, slices, warps = 64, 64, 2, 4
    else:
        rows, cols, slices, warps = 128, 128, 1, 8
    tiles = triton.cdiv(batch, rows) * (1024 // cols)
    if slices > 1:
        sums, tickets = projection_workspace(
            x.device, torch.cuda.current_stream(x.device)
        )
        assert tiles <= tickets.numel() and tiles * rows * cols * slices <= sums.numel()
        sched_latency = "none"
    else:
        sums, tickets = None, None
        # The two 16-group loops favor a longer LDS scheduling latency.
        sched_latency = (
            "mmac5-ds10" if batch % rows == 0 or batch >= 2048 else "mmac5-ds6"
        )
    projection_kernel[(tiles, slices)](
        x,
        y,
        xs,
        ys,
        out,
        sums,
        tickets,
        batch,
        rows,
        cols,
        slices,
        num_warps=warps,
        num_stages=1,
        kpack=2,
        sched_latency=sched_latency,
    )


def int8_einsum(
    equation: str,
    x: torch.Tensor,
    xs: torch.Tensor | None,
    y: torch.Tensor,
    ys: torch.Tensor | None,
    block_size=(128, 128),
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Map the upstream bhr,hdr->bhd contraction onto Hygon DCU W8A8 BMM.

    INT8 inputs use block scales; floating inputs use xs=ys=None.
    The head-to-batch permutations are views, without input copies.
    """
    logger.debug("GEMS_HYGON INT8_EINSUM")
    if equation != "bhr,hdr->bhd":
        raise ValueError("int8_einsum only supports 'bhr,hdr->bhd'")
    if x.ndim != 3 or y.ndim != 3:
        raise ValueError("int8_einsum inputs must have three dimensions")
    b, h, r = x.shape
    if y.shape[0] != h or y.shape[2] != r or x.device != y.device:
        raise ValueError("int8_einsum input shape or device mismatch")
    if xs is not None and xs.ndim != 3:
        raise ValueError("int8_einsum activation scale must have three dimensions")
    z = torch.empty((b, h, y.shape[1]), device=x.device, dtype=output_dtype)
    # A singleton head makes the dense projection contiguous without permutation.
    if (
        h == 1
        and 0 < b <= 16384
        and r == 4096
        and y.shape[1] == 1024
        and block_size == (128, 128)
        and all(type(v) is int for v in block_size)
        and x.dtype == y.dtype == torch.int8
        and output_dtype == torch.bfloat16
        and xs is not None
        and ys is not None
        and xs.shape == (b, 1, 32)
        and ys.shape == (1, 8, 32)
        and xs.dtype == ys.dtype == torch.float32
        and x.device.type == "cuda"
        and xs.device == ys.device == x.device
        and x.is_contiguous()
        and y.is_contiguous()
        and xs.is_contiguous()
        and ys.is_contiguous()
    ):
        with torch_device_fn.device(x.device):
            if not torch.cuda.is_current_stream_capturing():
                single_head_projection(x, xs, y, ys, z)
                return z
    w8a8_block_int8_bmm(
        x.permute(1, 0, 2),
        y,
        xs.permute(1, 0, 2) if xs is not None else None,
        ys,
        block_size=block_size,
        z=z.permute(1, 0, 2),
        output_dtype=output_dtype,
    )
    return z
