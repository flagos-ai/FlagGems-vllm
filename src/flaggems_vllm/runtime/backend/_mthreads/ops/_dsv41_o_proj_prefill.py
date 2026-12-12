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

"""Block-scaled FP8 projection with a warp-specialized S5000 SQMMA pipeline."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flaggems_vllm.runtime.backend._mthreads.ops.deep_gemm_fp8_o_proj import (
    _extern_libs,
)
from flaggems_vllm.runtime.backend._mthreads.ops.w8a8_block_fp8_bmm import (
    LLC_OPTIONS,
    _num_sms,
    _row_scale_pad,
    _ws_gemm_fp8,
    sqmma_layout,
    tid_x,
)


@triton.jit
def _prefill_copy(
    x_desc,
    w_desc,
    writer,
    x_row,
    x_col,
    w_row,
    cols_left,
    K_BLOCKS: tl.constexpr,
    WIDTH: tl.constexpr,
    SLICES: tl.constexpr,
):
    # All weight slices in the CTA reuse one activation tile.
    if tid_x(tl.program_id(0)) // 32 % 4 == 0:
        for i in tl.range(0, K_BLOCKS // 2, num_stages=1):
            for s in tl.static_range(2):
                k = i * 2 + s
                slot = writer.acquire(k)
                tle.gpu.copy(x_desc, slot.x, (128, 128), (x_row, x_col + k * 128))
                for p in tl.static_range(SLICES):
                    if p == 0:
                        target = slot.w0
                    elif p == 1:
                        target = slot.w1
                    elif p == 2:
                        target = slot.w2
                    elif p == 3:
                        target = slot.w3
                    else:
                        target = slot.w4
                    offset = tl.minimum(p * WIDTH, cols_left - WIDTH)
                    tle.gpu.copy(
                        w_desc, target, (WIDTH, 128), (w_row + offset, k * 128)
                    )
                writer.commit(k)


@triton.jit
def _prefill_mma(
    xs,
    ws,
    out,
    reader,
    turn,
    group,
    m_tile,
    n_tile,
    T: tl.constexpr,
    G: tl.constexpr,
    N: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    WIDTH: tl.constexpr,
    SLICES: tl.constexpr,
    SQUADS: tl.constexpr,
):
    # The consumer squads issue SQMMA in order, then each rescales its FP32 fragment.
    squad = tid_x(tl.program_id(0)) // 128
    if squad == SQUADS - 1:
        tle.gpu.barrier_arrive(turn[0], phaseIdx=0)
    rows = m_tile * 128 + tle.gpu.set_layout(tl.arange(0, 128), ROW_LAYOUT)
    # The quantizer writes dense [group, token, K / 128] scales.
    group64 = group.to(tl.int64)
    xs += (group64 * T + tl.where(rows < T, rows, 0)) * K_BLOCKS
    start_n = n_tile * (WIDTH * SLICES)
    ws += group.to(tl.int64) * (N // 128) * K_BLOCKS
    zero = tle.gpu.set_layout(tl.zeros((128, WIDTH), tl.float32), MMA_LAYOUT)
    accs = ()
    for p in tl.static_range(SLICES):
        accs += (zero,)
    for i in tl.range(0, K_BLOCKS // 2, num_stages=1):
        for s in tl.static_range(2):
            k = i * 2 + s
            act_scale = tl.load(xs + k)
            factors = ()
            for p in tl.static_range(SLICES):
                col = start_n + p * WIDTH
                factors += (
                    act_scale
                    * tl.load(ws + col // 128 * K_BLOCKS + k, col < N, other=0.0),
                )
            slot = reader.wait(k)
            tle.gpu.barrier_wait(turn[squad], phaseIdx=s)
            pending = ()
            for p in tl.static_range(SLICES):
                if p == 0:
                    target = slot.slot.w0
                elif p == 1:
                    target = slot.slot.w1
                elif p == 2:
                    target = slot.slot.w2
                elif p == 3:
                    target = slot.slot.w3
                else:
                    target = slot.slot.w4
                pending += (tle.gpu.wgmma(slot.slot.x, target, zero, trans_b=True),)
            tle.gpu.barrier_arrive(turn[(squad + 1) % SQUADS], phaseIdx=s)
            updated = ()
            for p in tl.static_range(SLICES):
                updated += (
                    tl.fma(
                        tle.gpu.wgmma_wait(0, pending[p]), factors[p][:, None], accs[p]
                    ),
                )
            accs = updated
            reader.release(k)
    out_rows = (
        tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, 128)[:, None], (128, WIDTH)), MMA_LAYOUT
        )
        + m_tile * 128
    )
    out_cols = (
        tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, WIDTH)[None, :], (128, WIDTH)), MMA_LAYOUT
        )
        + start_n
    )
    row_offset = out_rows.to(tl.int64) if T * G * N >= 2**31 else out_rows
    base = out + (row_offset * G + group) * N + out_cols
    for p in tl.static_range(SLICES):
        tl.store(
            base + p * WIDTH,
            accs[p].to(tl.bfloat16),
            (out_rows < T) & (out_cols + p * WIDTH < N),
        )


@triton.jit
def _prefill_kernel(
    x_desc,
    w_desc,
    xs,
    ws,
    out,
    T: tl.constexpr,
    G: tl.constexpr,
    N: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    GROUP_M: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    WIDTH: tl.constexpr,
    SLICES: tl.constexpr,
    SQUADS: tl.constexpr,
    INTERLEAVED: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, 128)
    num_n: tl.constexpr = tl.cdiv(N, WIDTH * SLICES)
    # Issue the same column tile for four independent projections together on short batches.
    cohort: tl.constexpr = 4 if SLICES == 5 and G % 4 == 0 else 1
    units = num_m * num_n * cohort
    group = (pid // units) * cohort + pid % cohort
    local = (pid % units) // cohort
    m_start = (local // (GROUP_M * num_n)) * GROUP_M
    m_count = tl.minimum(GROUP_M, num_m - m_start)
    tile = local % (GROUP_M * num_n)
    m_tile = m_start + tile % m_count
    n_tile = tile // m_count
    x = tle.gpu.alloc((2, 128, 128), tl.float8e4nv)
    w0 = tle.gpu.alloc((2, WIDTH, 128), tl.float8e4nv)
    w1 = tle.gpu.alloc((2, WIDTH, 128), tl.float8e4nv)
    if SLICES == 5:
        w2 = tle.gpu.alloc((2, WIDTH, 128), tl.float8e4nv)
        w3 = tle.gpu.alloc((2, WIDTH, 128), tl.float8e4nv)
        w4 = tle.gpu.alloc((2, WIDTH, 128), tl.float8e4nv)
        operands = tle.pipe(
            capacity=2, name="operands", x=x, w0=w0, w1=w1, w2=w2, w3=w3, w4=w4
        )
    else:
        operands = tle.pipe(capacity=2, name="operands", x=x, w0=w0, w1=w1)
    turn = tle.gpu.alloc_barriers(SQUADS, arrive_count=4, init=tle.gpu.PENDING)
    tle.gpu.warp_specialize(
        [
            (
                _prefill_mma,
                (
                    xs,
                    ws,
                    out,
                    operands.reader(),
                    turn,
                    group,
                    m_tile,
                    n_tile,
                    T,
                    G,
                    N,
                    K_BLOCKS,
                    MMA_LAYOUT,
                    ROW_LAYOUT,
                    WIDTH,
                    SLICES,
                    SQUADS,
                ),
            ),
            (
                _prefill_copy,
                (
                    x_desc,
                    w_desc,
                    operands.writer(),
                    m_tile * 128 if INTERLEAVED else group * T + m_tile * 128,
                    group * K_BLOCKS * 128 if INTERLEAVED else 0,
                    group * N + n_tile * (WIDTH * SLICES),
                    N - n_tile * (WIDTH * SLICES),
                    K_BLOCKS,
                    WIDTH,
                    SLICES,
                ),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[64],
    )


def prepare_prefill_bmm(
    activation, weight, act_scale, weight_scale, output, *, interleaved=False
):
    """Build the TME descriptors and launch arguments for the grouped projection."""
    groups, tokens, k = activation.shape
    rank = weight.shape[1]
    # Short multi-group batches use narrower weight slices and two consumer squads.
    narrow = tokens <= 128 and (interleaved or groups >= 16)
    width, slices, warps = (32, 5, 8) if narrow else (128, 2, 16)
    # Both callers pass [groups, tokens, K]. Einsum stores heads side by
    # side in each token. Its producer offsets K instead of the row index.
    if interleaved:
        x_view = activation.transpose(0, 1).view(tokens, groups * k)
    else:
        x_view = activation.view(groups * tokens, k)
    x = TensorDescriptor.from_tensor(x_view, block_shape=[128, 128])
    w = TensorDescriptor.from_tensor(
        weight.view(groups * rank, k), block_shape=[width, 128]
    )
    tiles = groups * triton.cdiv(tokens, 128) * triton.cdiv(rank, width * slices)
    persistent = (
        tokens >= 512
        and groups in (8, 16)
        and rank == 1024
        and (k == 4096 or interleaved)
    )
    grid = min(tiles, _num_sms(activation.device.index)) if persistent else tiles
    common = dict(num_warps=warps, llc_options=LLC_OPTIONS, extern_libs=_extern_libs())
    layout = sqmma_layout(128, width, 128, warps)
    row_layout = tle.gpu.SlicedEncoding(1, layout)
    if persistent:
        # Einsum trades two operand stages for one TME load of all row
        # scales per tile. The 56-column scale box is zero-padded to 64 by
        # the descriptor, without changing the input stride or copying it.
        k_blocks = k // 128
        scale_pad = _row_scale_pad(k_blocks)
        scale_desc = x
        if interleaved:
            scale_desc = TensorDescriptor.from_tensor(
                act_scale.view(groups * tokens, k_blocks),
                block_shape=[128, scale_pad],
            )
        args = dict(
            BATCH=groups,
            BLOCK_M=128,
            BLOCK_N=256,
            CONSUMER_WARPS=16,
            SPLIT_K=1,
            PROMOTE=0,
            BLOCK_SCALE_FMA=True,
            NUM_N_TILES=rank // 256,
            UNIT_K_BLOCKS=k_blocks,
            GROUP_M=4,
            NUM_CTAS=grid,
            STAGES=2 if interleaved else 4,
            MMA_LAYOUT=layout,
            ROW_LAYOUT=row_layout,
            N_SLICES=2,
            STAGE_ROW_SCALES=int(interleaved),
            ROW_SCALE_PAD=scale_pad,
            Z_STRIDE_M=groups * rank,
            Z_STRIDE_B=rank,
            X_BATCH_MAJOR=int(not interleaved),
            **common,
        )
        num_m = triton.cdiv(tokens, 128)
        call_args = (
            x,
            w,
            scale_desc,
            act_scale,
            weight_scale,
            output,
            output,
            tokens,
            rank,
            k_blocks,
            act_scale.stride(1),
            act_scale.stride(0),
            act_scale.stride(2),
            *weight_scale.stride(),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            tiles,
            num_m,
            num_m * 128 * rank,
        )
        return _ws_gemm_fp8, (grid,), call_args, args
    args = dict(
        T=tokens,
        G=groups,
        N=rank,
        K_BLOCKS=k // 128,
        GROUP_M=8,
        MMA_LAYOUT=layout,
        ROW_LAYOUT=row_layout,
        WIDTH=width,
        SLICES=slices,
        SQUADS=warps // 4,
        INTERLEAVED=interleaved,
        **common,
    )
    return _prefill_kernel, (grid,), (x, w, act_scale, weight_scale, output), args
