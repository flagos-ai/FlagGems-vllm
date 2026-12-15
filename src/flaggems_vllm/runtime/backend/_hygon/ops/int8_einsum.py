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

logger = logging.getLogger(__name__)

# Nested device calls need the JIT function beneath the host launch cache.
float_scale_bmm = _int8_block_bmm_kernel.jit_function


@lru_cache(maxsize=8)
def projection_workspace(
    device: torch.device, stream: torch.cuda.Stream
) -> tuple[torch.Tensor, torch.Tensor]:
    # Each stream reuses at most 512 x 1024 partials across two K slices.
    # The last workgroup resets the ticket before the next launch on the stream.
    sums = torch.empty(1024 * 1024, dtype=torch.int32, device=device)
    tickets = torch.zeros(128, dtype=torch.int32, device=device)
    return sums, tickets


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
    row = (tile // (1024 // COLS)) * ROWS + tl.arange(0, ROWS)
    col = (tile % (1024 // COLS)) * COLS + tl.arange(0, COLS)
    groups = tl.arange(0, 32)
    weight_group = (tile % (1024 // COLS)) // (128 // COLS)
    xs = tl.load(XScale + tl.minimum(row, B - 1)[:, None] * 32 + groups[None, :])
    ys = tl.load(YScale + weight_group * 32 + groups)
    # Bitwise equality to a positive normal power of two permits exact integer scaling.
    bits = (xs * ys[None, :]).to(tl.int32, bitcast=True)
    power = bits >> 23
    low = tl.min(power, axis=1)
    high = tl.max(power, axis=1)
    exact = tl.max(bits & 0x7FFFFF, axis=1) == 0
    # A three-bit shift bounds the absolute INT32 sum by 2**29. Restrict the
    # biased exponent so the final FP32 rescaling stays in the normal range.
    valid = exact & (low >= 63) & (high <= 159) & (high - low <= 3)
    # All partitions see identical scale rows, including the final partial tile.
    if tl.min(valid.to(tl.int32), axis=0) == 0:
        if partition == 0:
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
                1,
                B % ROWS == 0,
                128,
                ACC_FP32=True,
            )
        return
    # Pack two 16-group words to avoid 64-bit reductions in shared memory.
    shifts = (power - low[:, None]).to(tl.uint32)
    pairs = tl.reshape(shifts, (ROWS, 2, 16))
    lower, upper = tl.split(
        tl.sum(pairs << (tl.arange(0, 16)[None, None, :] * 2), axis=2)
    )
    K_GROUPS: tl.constexpr = 32 // SLICES
    first = partition * K_GROUPS
    if SLICES > 1:
        shift_bits = tl.where(first < 16, lower, upper) >> (2 * (first % 16))
    acc = tl.zeros((ROWS, COLS), tl.int32)
    for step in tl.range(K_GROUPS, num_stages=2):
        k = (first + step) * 128 + tl.arange(0, 128)
        left = tl.load(X + row[:, None] * 4096 + k[None, :], row[:, None] < B, 0)
        right = tl.load(Y + col[None, :] * 4096 + k[:, None])
        product = tl.dot(left, right, out_dtype=tl.int32)
        if SLICES == 1:
            shift = ((tl.where(step < 16, lower, upper) >> (2 * (step % 16))) & 3).to(
                tl.int32
            )
        else:
            shift = (shift_bits & 3).to(tl.int32)
            shift_bits = shift_bits >> 2
        acc = tl.inline_asm_elementwise(
            "v_lshl_add_u32 $0, $1, $2, $3",
            constraints="=v,v,v,v",
            args=[product, shift[:, None], acc],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
    if SLICES > 1:
        # Only the last workgroup reads the partials and writes this tile.
        offsets = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
        start = Sums + tile * (ROWS * COLS * SLICES)
        tl.store(start + partition * (ROWS * COLS) + offsets, acc)
        tl.debug_barrier()
        ticket = tl.atomic_add(Tickets + tile, 1, sem="acq_rel")
        if ticket != SLICES - 1:
            return
        acc = tl.zeros((ROWS, COLS), tl.int32)
        for shard in tl.static_range(SLICES):
            acc += tl.load(start + shard * (ROWS * COLS) + offsets)
        tl.atomic_xchg(Tickets + tile, 0, sem="release")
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
    # Keep small projections parallel across K and avoid partials for larger grids.
    if batch <= 64:
        rows, cols, slices, warps = 16, 32, 8 if batch <= 16 else 4, 2
    elif batch <= 96:
        rows, cols, slices, warps = 16, 64, 4, 2
    elif batch <= 192:
        rows, cols, slices, warps = 32, 64, 4, 2
    elif batch <= 512:
        rows, cols, slices, warps = 64, 64, 4 if batch <= 256 else 2, 4
    else:
        rows, cols, slices, warps = 128, 128, 1, 8
    tiles = triton.cdiv(batch, rows) * (1024 // cols)
    if slices > 1:
        sums, tickets = projection_workspace(
            x.device, torch.cuda.current_stream(x.device)
        )
        assert tiles <= tickets.numel() and tiles * rows * cols * slices <= sums.numel()
    else:
        sums, tickets = None, None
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
        kpack=2 if slices > 1 or batch % 128 == 0 else 1,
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
