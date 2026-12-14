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

"""MThreads S5000 block-scaled FP8 einsum (``bhr,hdr->bhd``) with FlagTree TLE."""

from functools import lru_cache
from typing import Optional, Sequence

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flaggems_vllm.runtime.backend._mthreads.ops.w8a8_block_fp8_bmm import (
    LLC_OPTIONS,
    _num_sms,
    _pipe_step,
    extern_libs_thread_index,
    sqmma_layout,
    tid_x,
)

# ============================================================================
# S5000 zero-workspace TLE fast paths for aligned FP8 einsum
# ============================================================================

_EINSUM_BLOCK_K = tl.constexpr(128)
_EINSUM_PRODUCER_WARPS = tl.constexpr(4)
_EINSUM_PREFILL_LLC_OPTIONS = (
    f"{LLC_OPTIONS} -mtgpu-use-fast-fdiv32"
    " -mtgpu-tiny-offset-hint=1 -mtgpu-enable-const-calc=1"
)


@lru_cache(maxsize=None)
def _einsum_extern_libs():
    return extern_libs_thread_index()


@lru_cache(maxsize=None)
def _device_capability(device_index):
    return torch.musa.get_device_capability(device_index)


@triton.jit
def _einsum_128_copy(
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
def _einsum_128_mma(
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
    squad = tid_x(tl.program_id(0)) // 128
    if squad == SQUADS - 1:
        tle.gpu.barrier_arrive(turn[0], phaseIdx=0)
    rows = m_tile * 128 + tle.gpu.set_layout(tl.arange(0, 128), ROW_LAYOUT)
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
    base = out + (out_rows * G + group) * N + out_cols
    for p in tl.static_range(SLICES):
        tl.store(
            base + p * WIDTH,
            accs[p].to(tl.bfloat16),
            (out_rows < T) & (out_cols + p * WIDTH < N),
        )


@triton.jit
def _ws_einsum_128(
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
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, 128)
    num_n: tl.constexpr = tl.cdiv(N, WIDTH * SLICES)
    cohort: tl.constexpr = 4 if G % 4 == 0 else 1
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
    w2 = tle.gpu.alloc((2, WIDTH, 128), tl.float8e4nv)
    w3 = tle.gpu.alloc((2, WIDTH, 128), tl.float8e4nv)
    w4 = tle.gpu.alloc((2, WIDTH, 128), tl.float8e4nv)
    operands = tle.pipe(
        capacity=2, name="operands", x=x, w0=w0, w1=w1, w2=w2, w3=w3, w4=w4
    )
    turn = tle.gpu.alloc_barriers(SQUADS, arrive_count=4, init=tle.gpu.PENDING)
    tle.gpu.warp_specialize(
        [
            (
                _einsum_128_mma,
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
                _einsum_128_copy,
                (
                    x_desc,
                    w_desc,
                    operands.writer(),
                    m_tile * 128,
                    group * K_BLOCKS * 128,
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


def _prepare_einsum_128(activation, weight, act_scale, weight_scale, output):
    groups, tokens, k = activation.shape
    rank = weight.shape[1]
    width, slices, warps = 32, 5, 8
    x_view = activation.transpose(0, 1).view(tokens, groups * k)
    x_desc = TensorDescriptor.from_tensor(x_view, block_shape=[128, 128])
    w_desc = TensorDescriptor.from_tensor(
        weight.view(groups * rank, k), block_shape=[width, 128]
    )
    tiles = groups * triton.cdiv(tokens, 128) * triton.cdiv(rank, width * slices)
    layout = sqmma_layout(128, width, 128, warps)
    row_layout = tle.gpu.SlicedEncoding(1, layout)
    options = dict(
        T=tokens,
        G=groups,
        N=rank,
        K_BLOCKS=k // 128,
        GROUP_M=4,
        MMA_LAYOUT=layout,
        ROW_LAYOUT=row_layout,
        WIDTH=width,
        SLICES=slices,
        SQUADS=warps // 4,
        num_warps=warps,
        llc_options=LLC_OPTIONS,
        extern_libs=_einsum_extern_libs(),
        enable_backend_opt=True,
        sqmma_descriptor_abi="native_mp31_sg16",
    )
    call_args = (x_desc, w_desc, act_scale, weight_scale, output)
    return _ws_einsum_128, (tiles,), call_args, options


@triton.jit
def _einsum_decode_produce(
    x_desc,
    y_desc,
    operands,
    num_m_tiles,
    num_tiles,
    BATCH: tl.constexpr,
    NUM_N_TILES: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    SINGLE_M_TILE: tl.constexpr,
):
    if tid_x(tl.program_id(0)) // 32 % 4 == 0:
        group = 0
        for tile in tl.range(tl.program_id(0), num_tiles, NUM_CTAS, num_stages=1):
            if BATCH == 1:
                batch = 0
                m_tile = tile // NUM_N_TILES
                n_tile = tile % NUM_N_TILES
            elif SINGLE_M_TILE:
                batch = tile // NUM_N_TILES
                m_tile = 0
                n_tile = tile % NUM_N_TILES
            else:
                tpb = num_m_tiles * NUM_N_TILES
                batch = tile // tpb
                rem = tile % tpb
                m_tile = rem // NUM_N_TILES
                n_tile = rem % NUM_N_TILES
            row0 = 0 if SINGLE_M_TILE else m_tile * BLOCK_M
            col0 = batch * (NUM_N_TILES * BLOCK_N) + n_tile * BLOCK_N
            x_k0 = batch * K_BLOCKS
            for it in tl.range(0, K_BLOCKS // STAGES, num_stages=1):
                for s in tl.static_range(0, STAGES):
                    kb = it * STAGES + s
                    step = _pipe_step((group + it) * STAGES + s)
                    slot = operands.acquire(step)
                    tle.gpu.copy(
                        x_desc,
                        slot.x,
                        (BLOCK_M, _EINSUM_BLOCK_K),
                        (row0, (x_k0 + kb) * _EINSUM_BLOCK_K),
                    )
                    tle.gpu.copy(
                        y_desc,
                        slot.y,
                        (BLOCK_N, _EINSUM_BLOCK_K),
                        (col0, kb * _EINSUM_BLOCK_K),
                    )
                    operands.commit(step)
            group += K_BLOCKS // STAGES


@triton.jit
def _einsum_decode_consume(
    x_scale,
    y_scale,
    z,
    operands,
    turn,
    m,
    num_m_tiles,
    num_tiles,
    BATCH: tl.constexpr,
    NUM_N_TILES: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    SQUADS: tl.constexpr,
    SINGLE_M_TILE: tl.constexpr,
    HAS_M_TAIL: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    Z_STRIDE_M: tl.constexpr,
    Z_STRIDE_B: tl.constexpr,
):
    squad = tid_x(tl.program_id(0)) // 128
    if SQUADS > 1:
        if squad == SQUADS - 1:
            tle.gpu.barrier_arrive(turn[0], phaseIdx=0)
    YS_STRIDE_B: tl.constexpr = (NUM_N_TILES * BLOCK_N // 128) * K_BLOCKS
    YS_STRIDE_N: tl.constexpr = K_BLOCKS
    local_rows = tle.gpu.set_layout(tl.arange(0, BLOCK_M), ROW_LAYOUT)
    group = 0
    for tile in tl.range(tl.program_id(0), num_tiles, NUM_CTAS, num_stages=1):
        if BATCH == 1:
            batch = 0
            m_tile = tile // NUM_N_TILES
            n_tile = tile % NUM_N_TILES
        elif SINGLE_M_TILE:
            batch = tile // NUM_N_TILES
            m_tile = 0
            n_tile = tile % NUM_N_TILES
        else:
            tpb = num_m_tiles * NUM_N_TILES
            batch = tile // tpb
            rem = tile % tpb
            m_tile = rem // NUM_N_TILES
            n_tile = rem % NUM_N_TILES
        row0 = 0 if SINGLE_M_TILE else m_tile * BLOCK_M
        rows = local_rows if SINGLE_M_TILE else row0 + local_rows
        safe_rows = tl.where(rows < m, rows, 0) if HAS_M_TAIL else rows
        xs_base = x_scale + (batch * m + safe_rows) * K_BLOCKS
        ys_base = (
            y_scale + batch * YS_STRIDE_B + (n_tile * BLOCK_N // 128) * YS_STRIDE_N
        )
        zero = tle.gpu.set_layout(
            tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32), MMA_LAYOUT
        )
        acc = zero
        for it in tl.range(0, K_BLOCKS // STAGES, num_stages=1):
            for s in tl.static_range(0, STAGES):
                kb = it * STAGES + s
                step = _pipe_step((group + it) * STAGES + s)
                factor = tl.load(xs_base + kb) * tl.load(ys_base + kb)
                stage = operands.wait(step)
                if SQUADS > 1:
                    tle.gpu.barrier_wait(turn[squad], phaseIdx=s & 1)
                p = tle.gpu.wgmma(stage.slot.x, stage.slot.y, zero, trans_b=True)
                if SQUADS > 1:
                    tle.gpu.barrier_arrive(turn[(squad + 1) % SQUADS], phaseIdx=s & 1)
                blk = tle.gpu.wgmma_wait(0, p)
                operands.release(step)
                acc = tl.fma(blk, factor[:, None], acc)
        group += K_BLOCKS // STAGES
        tile_rows = tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, BLOCK_M)[:, None], (BLOCK_M, BLOCK_N)),
            MMA_LAYOUT,
        )
        tile_cols = tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, BLOCK_N)[None, :], (BLOCK_M, BLOCK_N)),
            MMA_LAYOUT,
        )
        out_rows = tile_rows if SINGLE_M_TILE else row0 + tile_rows
        base_z = (
            z
            + (batch * Z_STRIDE_B + n_tile * BLOCK_N)
            + (out_rows * Z_STRIDE_M + tile_cols)
        )
        if HAS_M_TAIL:
            tl.store(base_z, acc.to(z.dtype.element_ty), mask=out_rows < m)
        else:
            tl.store(base_z, acc.to(z.dtype.element_ty))


@triton.jit
def _ws_einsum_decode(
    x_desc,
    y_desc,
    x_scale,
    y_scale,
    z,
    m,
    num_m_tiles,
    num_tiles,
    BATCH: tl.constexpr,
    NUM_N_TILES: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    SQUADS: tl.constexpr,
    SINGLE_M_TILE: tl.constexpr,
    HAS_M_TAIL: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    Z_STRIDE_M: tl.constexpr,
    Z_STRIDE_B: tl.constexpr,
):
    x_bufs = tle.gpu.alloc((STAGES, BLOCK_M, _EINSUM_BLOCK_K), tl.float8e4nv)
    y_bufs = tle.gpu.alloc((STAGES, BLOCK_N, _EINSUM_BLOCK_K), tl.float8e4nv)
    operands = tle.pipe(capacity=STAGES, name="operands", x=x_bufs, y=y_bufs)
    turn = tle.gpu.alloc_barriers(
        SQUADS if SQUADS > 1 else 1, arrive_count=4, init=tle.gpu.PENDING
    )
    tle.gpu.warp_specialize(
        [
            (
                _einsum_decode_consume,
                (
                    x_scale,
                    y_scale,
                    z,
                    operands.reader(),
                    turn,
                    m,
                    num_m_tiles,
                    num_tiles,
                    BATCH,
                    NUM_N_TILES,
                    K_BLOCKS,
                    BLOCK_M,
                    BLOCK_N,
                    STAGES,
                    NUM_CTAS,
                    SQUADS,
                    SINGLE_M_TILE,
                    HAS_M_TAIL,
                    MMA_LAYOUT,
                    ROW_LAYOUT,
                    Z_STRIDE_M,
                    Z_STRIDE_B,
                ),
            ),
            (
                _einsum_decode_produce,
                (
                    x_desc,
                    y_desc,
                    operands.writer(),
                    num_m_tiles,
                    num_tiles,
                    BATCH,
                    NUM_N_TILES,
                    K_BLOCKS,
                    BLOCK_M,
                    BLOCK_N,
                    STAGES,
                    NUM_CTAS,
                    SINGLE_M_TILE,
                ),
            ),
        ],
        worker_num_warps=[_EINSUM_PRODUCER_WARPS],
        worker_num_regs=[32],
    )


def _decode_tile_config(groups, tokens, k_blocks, num_sms):
    if groups == 1:
        if tokens <= 16:
            return 16, 64, 4, 4, None
        if tokens <= 64:
            return 32, 64, 4, 4, None
        if tokens <= 192:
            return 64, 64, 4, 4, None
        if tokens <= 384:
            return 128, 64, 8, 4, None
        if tokens <= 512:
            return 128, 128, 8, 4, None
        return 128, 128, 8, 4, num_sms
    if groups == 8:
        if tokens <= 16:
            return 16, 128, 8, 4, None
        if tokens <= 32:
            return 32, 128, 4, 4, None
        return 64, 64, 4, 4, None
    if tokens <= 16:
        return 16, 64, 4, 8 if k_blocks % 8 == 0 else 4, num_sms
    if tokens <= 32:
        return 32, 64, 4, 8 if k_blocks % 8 == 0 else 4, num_sms
    return 64, 64, 4, 4, None


def _prepare_einsum_decode(activation, weight, act_scale, weight_scale, output):
    groups, tokens, k = activation.shape
    rank = weight.shape[1]
    k_blocks = k // 128
    num_sms = _num_sms(activation.device.index)
    # For (1, 16, 7168, 1024), the 1-stage strided kernel avoids descriptor
    # setup and slightly edges out TME on eager latency.
    if groups == 16 and tokens == 1:
        return None
    block_m, block_n, warps, stages, persistent_grid = _decode_tile_config(
        groups, tokens, k_blocks, num_sms
    )
    if k_blocks % stages != 0 or rank % block_n != 0:
        return None
    num_m = triton.cdiv(tokens, block_m)
    num_n = rank // block_n
    num_tiles = groups * num_m * num_n
    grid_ctas = (
        min(persistent_grid, num_tiles) if persistent_grid is not None else num_tiles
    )
    # 16x128 on 8 warps splits across N (disjoint Y slices); only M-split
    # multi-squad tiles (block_m >= 128, warps >= 8) need ordered turn barriers.
    squads = warps // 4 if block_m >= 128 and warps >= 8 else 1
    x_view = activation.transpose(0, 1).view(tokens, groups * k)
    x_desc = TensorDescriptor(
        x_view, (tokens, groups * k), (groups * k, 1), [block_m, 128]
    )
    y_desc = TensorDescriptor(
        weight.view(groups * rank, k), (groups * rank, k), (k, 1), [block_n, 128]
    )
    layout = sqmma_layout(block_m, block_n, 128, warps)
    row_layout = tle.gpu.SlicedEncoding(1, layout)
    options = dict(
        BATCH=groups,
        NUM_N_TILES=num_n,
        K_BLOCKS=k_blocks,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        STAGES=stages,
        NUM_CTAS=grid_ctas,
        SQUADS=squads,
        SINGLE_M_TILE=(num_m == 1),
        HAS_M_TAIL=(tokens % block_m) != 0,
        MMA_LAYOUT=layout,
        ROW_LAYOUT=row_layout,
        Z_STRIDE_M=groups * rank,
        Z_STRIDE_B=rank,
        num_warps=warps,
        llc_options=_EINSUM_PREFILL_LLC_OPTIONS,
        extern_libs=_einsum_extern_libs(),
        enable_backend_opt=True,
        sqmma_descriptor_abi="native_mp31_sg16",
    )
    call_args = (
        x_desc,
        y_desc,
        act_scale,
        weight_scale,
        output,
        tokens,
        num_m,
        num_tiles,
    )
    return _ws_einsum_decode, (grid_ctas,), call_args, options


@triton.jit
def _produce_einsum_256(
    x_desc,
    y_desc,
    operands,
    num_m_tiles,
    num_units,
    BATCH: tl.constexpr,
    UNIT_K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    M_TILES_CONST: tl.constexpr,
):
    if tid_x(tl.program_id(0)) // 32 % 4 == 0:
        SLICE_N: tl.constexpr = BLOCK_N // 2
        pid = tl.program_id(0)
        k_idx = 0
        tpb = (M_TILES_CONST << 2) if M_TILES_CONST > 0 else (num_m_tiles << 2)
        for unit in tl.range(pid, num_units, NUM_CTAS, num_stages=1):
            if BATCH == 1:
                batch = 0
                rem = unit
            else:
                batch = unit // tpb
                rem = unit % tpb
            m_tile = rem >> 2
            n_tile = rem & 3
            col0 = (batch << 10) + (n_tile << 8)
            row0 = m_tile << 8
            x_k_block0 = batch * UNIT_K_BLOCKS
            for kb in tl.range(0, UNIT_K_BLOCKS, num_stages=1):
                step = _pipe_step(k_idx + kb)
                slot = operands.acquire(step)
                tle.gpu.copy(
                    x_desc,
                    slot.x,
                    (BLOCK_M, _EINSUM_BLOCK_K),
                    (row0, (x_k_block0 + kb) << 7),
                )
                tle.gpu.copy(
                    y_desc,
                    slot.y0,
                    (SLICE_N, _EINSUM_BLOCK_K),
                    (col0, kb << 7),
                )
                tle.gpu.copy(
                    y_desc,
                    slot.y1,
                    (SLICE_N, _EINSUM_BLOCK_K),
                    (col0 + SLICE_N, kb << 7),
                )
                operands.commit(step)
            k_idx += UNIT_K_BLOCKS


@triton.jit
def _consume_einsum_256(
    x_scale,
    y_scale,
    z,
    operands,
    issue_turn,
    m,
    num_m_tiles,
    num_units,
    BATCH: tl.constexpr,
    UNIT_K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    M_TILES_CONST: tl.constexpr,
    HAS_M_TAIL: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    Z_STRIDE_M: tl.constexpr,
    Z_STRIDE_B: tl.constexpr,
):
    pid = tl.program_id(0)
    squad = tid_x(pid) // 128
    SLICE_N: tl.constexpr = BLOCK_N // 2
    YS_STRIDE_B: tl.constexpr = 8 * UNIT_K_BLOCKS
    YS_STRIDE_N: tl.constexpr = UNIT_K_BLOCKS
    if squad == 3:
        tle.gpu.barrier_arrive(issue_turn[0], phaseIdx=0)
    k_idx = 0
    tpb = (M_TILES_CONST << 2) if M_TILES_CONST > 0 else (num_m_tiles << 2)
    local_rows = tle.gpu.set_layout(tl.arange(0, BLOCK_M), ROW_LAYOUT)

    for unit in tl.range(pid, num_units, NUM_CTAS, num_stages=1):
        if BATCH == 1:
            batch = 0
            rem = unit
        else:
            batch = unit // tpb
            rem = unit % tpb
        m_tile = rem >> 2
        n_tile = rem & 3
        row_ids = (m_tile << 8) + local_rows
        if HAS_M_TAIL:
            row_ids = tl.where(row_ids < m, row_ids, 0)
        xs_base = x_scale + (batch * m + row_ids) * UNIT_K_BLOCKS
        ys_base = y_scale + batch * YS_STRIDE_B + (n_tile << 1) * YS_STRIDE_N
        zero = tle.gpu.set_layout(
            tl.zeros((BLOCK_M, SLICE_N), dtype=tl.float32), MMA_LAYOUT
        )
        acc0 = zero
        acc1 = zero
        prev_row = tle.gpu.set_layout(
            tl.zeros((BLOCK_M,), dtype=tl.float32), ROW_LAYOUT
        )
        prev_w0 = 0.0
        prev_w1 = 0.0

        for kb in tl.range(0, UNIT_K_BLOCKS, num_stages=1):
            cur_row = tl.load(xs_base + kb)
            cur_w0 = tl.load(ys_base + kb)
            cur_w1 = tl.load(ys_base + (YS_STRIDE_N + kb))
            # Running-accumulator pre-rescale with a single row reciprocal.
            # Preserve the last nonzero scale. The device-side zero-scale
            # check handles masked blocks whose FP8 payload is nonzero.
            safe_row = tl.where(cur_row != 0.0, cur_row, prev_row)
            inv_row = tl.where(safe_row != 0.0, 1.0 / safe_row, 0.0)
            row_ratio = prev_row * inv_row
            prev_row = safe_row

            safe_w0 = tl.where(cur_w0 != 0.0, cur_w0, prev_w0)
            w0_r = tl.where(safe_w0 != 0.0, prev_w0 / safe_w0, 0.0)
            prev_w0 = safe_w0

            safe_w1 = tl.where(cur_w1 != 0.0, cur_w1, prev_w1)
            w1_r = tl.where(safe_w1 != 0.0, prev_w1 / safe_w1, 0.0)
            prev_w1 = safe_w1

            acc0 = acc0 * (row_ratio * w0_r)[:, None]
            acc1 = acc1 * (row_ratio * w1_r)[:, None]
            step = _pipe_step(k_idx + kb)
            stage = operands.wait(step)
            tle.gpu.barrier_wait(issue_turn[squad], phaseIdx=kb & 1)
            p0 = tle.gpu.wgmma(stage.slot.x, stage.slot.y0, acc0, trans_b=True)
            p1 = tle.gpu.wgmma(stage.slot.x, stage.slot.y1, acc1, trans_b=True)
            tle.gpu.barrier_arrive(issue_turn[(squad + 1) % 4], phaseIdx=kb & 1)
            acc0 = tle.gpu.wgmma_wait(0, p0)
            acc1 = tle.gpu.wgmma_wait(0, p1)
            operands.release(step)
        k_idx += UNIT_K_BLOCKS

        res0 = acc0 * (prev_row * prev_w0)[:, None]
        res1 = acc1 * (prev_row * prev_w1)[:, None]
        tile_rows = tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, BLOCK_M)[:, None], (BLOCK_M, SLICE_N)),
            MMA_LAYOUT,
        )
        tile_cols = tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, SLICE_N)[None, :], (BLOCK_M, SLICE_N)),
            MMA_LAYOUT,
        )
        # Fold (m_tile << 8) before multiplying by Z_STRIDE_M so LICM does not
        # keep 64 output pointers live across the K-loop.
        out_rows = (m_tile << 8) + tile_rows
        base_z = (
            z
            + (batch * Z_STRIDE_B + (n_tile << 8))
            + (out_rows * Z_STRIDE_M + tile_cols)
        )
        if HAS_M_TAIL:
            rmask = out_rows < m
            tl.store(base_z, res0.to(z.dtype.element_ty), mask=rmask)
            tl.store(base_z + SLICE_N, res1.to(z.dtype.element_ty), mask=rmask)
        else:
            tl.store(base_z, res0.to(z.dtype.element_ty))
            tl.store(base_z + SLICE_N, res1.to(z.dtype.element_ty))


@triton.jit
def _ws_einsum_prefill_256(
    x_desc,
    y_desc,
    x_scale,
    y_scale,
    z,
    m,
    num_m_tiles,
    num_units,
    BATCH: tl.constexpr,
    UNIT_K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    STAGES: tl.constexpr,
    M_TILES_CONST: tl.constexpr,
    HAS_M_TAIL: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    Z_STRIDE_M: tl.constexpr,
    Z_STRIDE_B: tl.constexpr,
):
    # Full 192 KiB SMEM (3 * 64 KiB) for operand staging; row scales stay in
    # L1D via K-contiguous direct loads, eliminating row-scale SMEM drains.
    x_bufs = tle.gpu.alloc((STAGES, BLOCK_M, _EINSUM_BLOCK_K), tl.float8e4nv)
    y0_bufs = tle.gpu.alloc((STAGES, BLOCK_N // 2, _EINSUM_BLOCK_K), tl.float8e4nv)
    y1_bufs = tle.gpu.alloc((STAGES, BLOCK_N // 2, _EINSUM_BLOCK_K), tl.float8e4nv)
    operands = tle.pipe(
        capacity=STAGES, name="operands", x=x_bufs, y0=y0_bufs, y1=y1_bufs
    )
    issue_turn = tle.gpu.alloc_barriers(4, arrive_count=4, init=tle.gpu.PENDING)
    tle.gpu.warp_specialize(
        [
            (
                _consume_einsum_256,
                (
                    x_scale,
                    y_scale,
                    z,
                    operands.reader(),
                    issue_turn,
                    m,
                    num_m_tiles,
                    num_units,
                    BATCH,
                    UNIT_K_BLOCKS,
                    BLOCK_M,
                    BLOCK_N,
                    NUM_CTAS,
                    M_TILES_CONST,
                    HAS_M_TAIL,
                    MMA_LAYOUT,
                    ROW_LAYOUT,
                    Z_STRIDE_M,
                    Z_STRIDE_B,
                ),
            ),
            (
                _produce_einsum_256,
                (
                    x_desc,
                    y_desc,
                    operands.writer(),
                    num_m_tiles,
                    num_units,
                    BATCH,
                    UNIT_K_BLOCKS,
                    BLOCK_M,
                    BLOCK_N,
                    NUM_CTAS,
                    M_TILES_CONST,
                ),
            ),
        ],
        worker_num_warps=[_EINSUM_PRODUCER_WARPS],
        worker_num_regs=[96],
    )


@triton.jit
def _produce_einsum_tail_64(
    x_desc,
    y_desc,
    operands,
    TAIL_BATCH: tl.constexpr,
    ROW_BASE: tl.constexpr,
    NUM_N_TILES: tl.constexpr,
    UNIT_K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    if tid_x(tl.program_id(0)) // 32 % 4 == 0:
        pid = tl.program_id(0)
        m_sub = pid // NUM_N_TILES
        n_tile = pid % NUM_N_TILES
        row0 = ROW_BASE + m_sub * BLOCK_M
        col0 = TAIL_BATCH * (NUM_N_TILES * BLOCK_N) + n_tile * BLOCK_N
        x_k_block0: tl.constexpr = TAIL_BATCH * UNIT_K_BLOCKS
        for kb in tl.range(0, UNIT_K_BLOCKS, num_stages=1):
            step = _pipe_step(kb)
            slot = operands.acquire(step)
            tle.gpu.copy(
                x_desc,
                slot.x,
                (BLOCK_M, _EINSUM_BLOCK_K),
                (row0, (x_k_block0 + kb) << 7),
            )
            tle.gpu.copy(
                y_desc,
                slot.y,
                (BLOCK_N, _EINSUM_BLOCK_K),
                (col0, kb << 7),
            )
            operands.commit(step)


@triton.jit
def _consume_einsum_tail_64(
    x_scale,
    y_scale,
    z,
    operands,
    m,
    TAIL_BATCH: tl.constexpr,
    ROW_BASE: tl.constexpr,
    NUM_N_TILES: tl.constexpr,
    UNIT_K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    Z_STRIDE_M: tl.constexpr,
    Z_STRIDE_B: tl.constexpr,
):
    pid = tl.program_id(0)
    m_sub = pid // NUM_N_TILES
    n_tile = pid % NUM_N_TILES
    row0 = ROW_BASE + m_sub * BLOCK_M
    YS_STRIDE_B: tl.constexpr = 8 * UNIT_K_BLOCKS
    ys_base = (
        y_scale + TAIL_BATCH * YS_STRIDE_B + ((n_tile * BLOCK_N) // 128) * UNIT_K_BLOCKS
    )
    rows = tle.gpu.set_layout(tl.arange(0, BLOCK_M), ROW_LAYOUT)
    xs_base = x_scale + (TAIL_BATCH * m + row0 + rows) * UNIT_K_BLOCKS
    acc = tle.gpu.set_layout(tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32), MMA_LAYOUT)
    prev_row = tle.gpu.set_layout(tl.zeros((BLOCK_M,), dtype=tl.float32), ROW_LAYOUT)
    prev_w = 0.0
    for kb in tl.range(0, UNIT_K_BLOCKS, num_stages=1):
        cur_row = tl.load(xs_base + kb)
        cur_w = tl.load(ys_base + kb)
        safe_row = tl.where(cur_row != 0.0, cur_row, prev_row)
        inv_row = tl.where(safe_row != 0.0, 1.0 / safe_row, 0.0)
        row_ratio = prev_row * inv_row
        prev_row = safe_row

        safe_w = tl.where(cur_w != 0.0, cur_w, prev_w)
        w_r = tl.where(safe_w != 0.0, prev_w / safe_w, 0.0)
        prev_w = safe_w

        acc = acc * (row_ratio * w_r)[:, None]
        step = _pipe_step(kb)
        stage = operands.wait(step)
        p = tle.gpu.wgmma(stage.slot.x, stage.slot.y, acc, trans_b=True)
        acc = tle.gpu.wgmma_wait(0, p)
        operands.release(step)
    res = acc * (prev_row * prev_w)[:, None]
    tile_rows = tle.gpu.set_layout(
        tl.broadcast_to(tl.arange(0, BLOCK_M)[:, None], (BLOCK_M, BLOCK_N)),
        MMA_LAYOUT,
    )
    tile_cols = tle.gpu.set_layout(
        tl.broadcast_to(tl.arange(0, BLOCK_N)[None, :], (BLOCK_M, BLOCK_N)),
        MMA_LAYOUT,
    )
    base_z = (
        z
        + (TAIL_BATCH * Z_STRIDE_B + n_tile * BLOCK_N)
        + ((row0 + tile_rows) * Z_STRIDE_M + tile_cols)
    )
    tl.store(base_z, res.to(z.dtype.element_ty))


@triton.jit
def _ws_einsum_tail_64(
    x_desc,
    y_desc,
    x_scale,
    y_scale,
    z,
    m,
    TAIL_BATCH: tl.constexpr,
    ROW_BASE: tl.constexpr,
    NUM_N_TILES: tl.constexpr,
    UNIT_K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    Z_STRIDE_M: tl.constexpr,
    Z_STRIDE_B: tl.constexpr,
):
    x_bufs = tle.gpu.alloc((STAGES, BLOCK_M, _EINSUM_BLOCK_K), tl.float8e4nv)
    y_bufs = tle.gpu.alloc((STAGES, BLOCK_N, _EINSUM_BLOCK_K), tl.float8e4nv)
    operands = tle.pipe(capacity=STAGES, name="operands", x=x_bufs, y=y_bufs)
    tle.gpu.warp_specialize(
        [
            (
                _consume_einsum_tail_64,
                (
                    x_scale,
                    y_scale,
                    z,
                    operands.reader(),
                    m,
                    TAIL_BATCH,
                    ROW_BASE,
                    NUM_N_TILES,
                    UNIT_K_BLOCKS,
                    BLOCK_M,
                    BLOCK_N,
                    MMA_LAYOUT,
                    ROW_LAYOUT,
                    Z_STRIDE_M,
                    Z_STRIDE_B,
                ),
            ),
            (
                _produce_einsum_tail_64,
                (
                    x_desc,
                    y_desc,
                    operands.writer(),
                    TAIL_BATCH,
                    ROW_BASE,
                    NUM_N_TILES,
                    UNIT_K_BLOCKS,
                    BLOCK_M,
                    BLOCK_N,
                ),
            ),
        ],
        worker_num_warps=[_EINSUM_PRODUCER_WARPS],
        worker_num_regs=[64],
    )


def _prepare_einsum_prefill(activation, weight, act_scale, weight_scale, output):
    groups, tokens, k = activation.shape
    rank = weight.shape[1]
    num_sms = _num_sms(activation.device.index)
    bm, bn = 256, 256
    k_blocks = k // 128
    num_m_tiles = triton.cdiv(tokens, bm)
    tiles = groups * num_m_tiles * (rank // bn)
    # For H=16, T=4096 (1024 = 17*60 + 4 tiles), offload the 4-tile Wave-17
    # tail to a zero-workspace 32-CTA 64x128 kernel reusing W[15] hot in L2.
    use_tail = groups == 16 and tokens == 4096 and tiles == 1024
    main_units = 1020 if use_tail else tiles
    grid_ctas = min(num_sms, main_units)
    m_tiles_const = (
        num_m_tiles if groups > 1 and (num_m_tiles & (num_m_tiles - 1)) == 0 else 0
    )
    x_view = activation.transpose(0, 1).view(tokens, groups * k)
    w_view = weight.view(groups * rank, k)
    x_desc = TensorDescriptor(x_view, (tokens, groups * k), (groups * k, 1), [bm, 128])
    y_desc = TensorDescriptor(w_view, (groups * rank, k), (k, 1), [bn // 2, 128])
    layout = sqmma_layout(bm, bn // 2, 128, 16)
    row_layout = tle.gpu.SlicedEncoding(1, layout)
    args = dict(
        BATCH=groups,
        UNIT_K_BLOCKS=k_blocks,
        BLOCK_M=bm,
        BLOCK_N=bn,
        NUM_CTAS=grid_ctas,
        STAGES=3,
        M_TILES_CONST=m_tiles_const,
        HAS_M_TAIL=(tokens % bm) != 0,
        MMA_LAYOUT=layout,
        ROW_LAYOUT=row_layout,
        Z_STRIDE_M=groups * rank,
        Z_STRIDE_B=rank,
        num_warps=16,
        llc_options=_EINSUM_PREFILL_LLC_OPTIONS,
        extern_libs=_einsum_extern_libs(),
        enable_backend_opt=True,
        sqmma_descriptor_abi="native_mp31_sg16",
    )
    call_args = (
        x_desc,
        y_desc,
        act_scale,
        weight_scale,
        output,
        tokens,
        num_m_tiles,
        main_units,
    )
    main_launch = (_ws_einsum_prefill_256, (grid_ctas,), call_args, args)
    if not use_tail:
        return main_launch
    tail_bm, tail_bn = 64, 128
    tail_x_desc = TensorDescriptor(
        x_view, (tokens, groups * k), (groups * k, 1), [tail_bm, 128]
    )
    tail_layout = sqmma_layout(tail_bm, tail_bn, 128, 4)
    tail_row_layout = tle.gpu.SlicedEncoding(1, tail_layout)
    tail_args = dict(
        TAIL_BATCH=15,
        ROW_BASE=3840,
        NUM_N_TILES=rank // tail_bn,
        UNIT_K_BLOCKS=k_blocks,
        BLOCK_M=tail_bm,
        BLOCK_N=tail_bn,
        STAGES=4,
        MMA_LAYOUT=tail_layout,
        ROW_LAYOUT=tail_row_layout,
        Z_STRIDE_M=groups * rank,
        Z_STRIDE_B=rank,
        num_warps=4,
        llc_options=_EINSUM_PREFILL_LLC_OPTIONS,
        extern_libs=_einsum_extern_libs(),
        enable_backend_opt=True,
        sqmma_descriptor_abi="native_mp31_sg16",
    )
    tail_call_args = (
        tail_x_desc,
        y_desc,
        act_scale,
        weight_scale,
        output,
        tokens,
    )
    tail_launch = (
        _ws_einsum_tail_64,
        ((256 // tail_bm) * (rank // tail_bn),),
        tail_call_args,
        tail_args,
    )
    return main_launch, tail_launch


def _prepare_s5000_einsum(x_bmm, y, xs_bmm, ys, out):
    batch, m = x_bmm.shape[0], x_bmm.shape[1]
    if (batch == 1 and m <= 1536) or (batch > 1 and m <= 64):
        return _prepare_einsum_decode(x_bmm, y, xs_bmm, ys, out)
    if batch > 1 and m == 128:
        return _prepare_einsum_128(x_bmm, y, xs_bmm, ys, out)
    return _prepare_einsum_prefill(x_bmm, y, xs_bmm, ys, out)


@lru_cache(maxsize=256)
def _einsum_launch(device, batch, m, k, strides):
    # Only aligned E4M3/FP32/BF16 signatures reach here. Strides (including
    # singleton dimensions) are scalar JIT arguments. Never retain tensors,
    # descriptors or stream handles in the cache.
    return {}


def _einsum_record(x_bmm, xs_bmm, y, ys, z_bmm):
    batch, m, k = x_bmm.shape
    supported_shape = (batch, k) == (1, 4096) or (
        (batch, k) in ((8, 4096), (16, 7168))
        and (1 <= m <= 64 or m == 128 or m >= 1536)
    )
    if (
        not supported_shape
        or y.shape[1] != 1024
        or z_bmm.dtype != torch.bfloat16
        or x_bmm.dtype != torch.float8_e4m3fn
        or y.dtype != torch.float8_e4m3fn
        or xs_bmm.dtype != torch.float32
        or ys.dtype != torch.float32
    ):
        return None
    device = x_bmm.device.index
    if (
        _device_capability(device) != (3, 1)
        or _num_sms(device) != 60
        or not x_bmm.transpose(0, 1).is_contiguous()
        or not z_bmm.transpose(0, 1).is_contiguous()
        or not xs_bmm.is_contiguous()
        or not y.is_contiguous()
        or not ys.is_contiguous()
    ):
        return None
    tensors = (x_bmm, xs_bmm, y, ys, z_bmm)
    if any(t.data_ptr() % 16 for t in tensors):
        return None
    return _einsum_launch(device, batch, m, k, tuple(t.stride() for t in tensors))


def _launch_einsum(record, kernel, grid, args, options):
    from .deep_gemm_fp8_o_proj import _current_stream, _dispatch, _launch_hooks_absent

    # A profiler may have attached since the signature was first compiled.
    if not _launch_hooks_absent():
        kernel[grid](*args, **options)
        return
    _dispatch(kernel, grid, args, options, record, "einsum", _current_stream())


def _launch_einsum_tail(record, kernel, grid, args, options):
    from .deep_gemm_fp8_o_proj import _current_stream, _dispatch, _launch_hooks_absent

    if not _launch_hooks_absent():
        kernel[grid](*args, **options)
        return
    _dispatch(kernel, grid, args, options, record, "einsum_tail", _current_stream())


@triton.jit
def _repair_zero_scales(
    x,
    xs,
    y,
    ys,
    z,
    m,
    H: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    PAD: tl.constexpr,
):
    # The persistent prefill pipeline accumulates in units of the last nonzero
    # scale. Recompute affected tiles if a zero scale masks nonzero FP8 data.
    # Only the aligned 1024-column path uses this packed layout. Scan on
    # device to keep graph replay independent of the original scale values.
    group = tl.program_id(1).to(tl.int64)
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    blocks: tl.constexpr = K // 128
    i = tl.arange(0, BM * PAD)
    sx = xs + group * m * blocks + tl.program_id(0) * (BM * blocks)
    remaining = (m - tl.program_id(0) * BM) * blocks
    row_scales = tl.load(sx + i, (i < BM * blocks) & (i < remaining), other=1.0)
    j = tl.arange(0, 8 * PAD)
    sy = ys + group * (8 * blocks)
    weight_scales = tl.load(sy + j, j < 8 * blocks, other=1.0)
    if (
        tl.max((row_scales == 0).to(tl.int32), 0)
        | tl.max((weight_scales == 0).to(tl.int32), 0)
    ) == 0:
        return

    x_base = x + (rows * H + group) * K
    xs_base = xs + (group * m + rows) * blocks
    for nt in tl.range(0, 8, num_stages=1):
        cols = nt * 128 + tl.arange(0, 128)
        y_base = y + (group * 1024 + cols) * K
        acc = tl.zeros((BM, 128), tl.float32)
        affected = tl.full((BM,), False, tl.int1)
        for kb in tl.range(0, blocks, num_stages=1):
            offset = kb * 128 + tl.arange(0, 128)
            a = tl.load(x_base[:, None] + offset[None, :], rows[:, None] < m, other=0.0)
            b = tl.load(y_base[:, None] + offset[None, :])
            scale = tl.load(xs_base + kb, rows < m, other=0.0) * tl.load(
                sy + nt * blocks + kb
            )
            affected = affected | (scale == 0)
            acc += tl.dot(a, tl.trans(b), out_dtype=tl.float32) * scale[:, None]
        dst = z + (rows * H + group)[:, None] * 1024 + cols[None, :]
        tl.store(dst, acc, mask=((rows < m) & affected)[:, None])


def _check_prefill_scales(record, x, xs, y, ys, out):
    from .deep_gemm_fp8_o_proj import _current_stream, _dispatch, _launch_hooks_absent

    h, m, k = x.shape
    bm = 32
    grid = (triton.cdiv(m, bm), h)
    args = (x, xs, y, ys, out, m)
    opts = dict(
        H=h, K=k, BM=bm, PAD=triton.next_power_of_2(k // 128), num_warps=4, num_stages=1
    )
    if not _launch_hooks_absent():
        _repair_zero_scales[grid](*args, **opts)
        return
    _dispatch(
        _repair_zero_scales, grid, args, opts, record, "scales", _current_stream()
    )


def _dispatch_einsum_launch(record, launch):
    if len(launch) == 2:
        main_launch, tail_launch = launch
        _launch_einsum(record, *main_launch)
        _launch_einsum_tail(record, *tail_launch)
    else:
        _launch_einsum(record, *launch)


def _validate_fp8_einsum_inputs(equation, x, xs, y, ys, block_size, output_dtype, out):
    if equation != "bhr,hdr->bhd":
        raise NotImplementedError("fp8_einsum only supports 'bhr,hdr->bhd'")
    if tuple(block_size) != (128, 128):
        raise NotImplementedError("fp8_einsum requires 128x128 scale blocks")
    if output_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise NotImplementedError("output_dtype must be bfloat16, float16 or float32")
    inputs = (x, xs, y, ys)
    if any(t.layout != torch.strided or t.ndim != 3 for t in inputs):
        raise ValueError("inputs must be strided rank-3 tensors")
    if any(t.device != x.device for t in inputs):
        raise ValueError("all inputs must be on the same device")
    if x.device.type != "musa":
        raise NotImplementedError("MThreads fp8_einsum requires a MUSA GPU")
    if x.dtype != torch.float8_e4m3fn or y.dtype != torch.float8_e4m3fn:
        raise NotImplementedError("x and y must have dtype float8_e4m3fn")
    if xs.dtype != torch.float32 or ys.dtype != torch.float32:
        raise NotImplementedError("xs and ys must have dtype float32")
    if any(t.requires_grad for t in inputs):
        raise NotImplementedError("fp8_einsum does not support autograd")

    b, h, r = x.shape
    h2, d, r2 = y.shape
    if h2 != h or r2 != r:
        raise ValueError("x and y head/reduction dimensions must match")
    if r % 128 or d % 128:
        raise NotImplementedError("r and d must be multiples of 128")
    if xs.shape != (b, h, r // 128) or ys.shape != (h, d // 128, r // 128):
        raise ValueError("scale shapes do not match the 128x128 block grid")
    if x.stride(-1) != 1 or y.stride(-1) != 1:
        raise NotImplementedError("x and y must have a contiguous last dimension")

    if out is None:
        return torch.empty((b, h, d), device=x.device, dtype=output_dtype)
    if out.shape != (b, h, d) or out.device != x.device or out.dtype != output_dtype:
        raise ValueError("out must match the output shape, device and dtype")
    if out.layout != torch.strided or out.requires_grad:
        raise ValueError("out must be a strided tensor without autograd")
    if out.stride(-1) != 1 or out.stride(1) < d or out.stride(0) < h * out.stride(1):
        raise ValueError("out must have non-overlapping rows in [b,h,d] order")
    if out.numel() and any(
        out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
        for t in inputs
    ):
        raise ValueError("out must not share storage with an input")
    return out


def _launch_strided_fallback(record, x_bmm, xs_bmm, y, ys, z_bmm):
    from .deep_gemm_fp8_o_proj import _o_proj_bmm_kernel, _tile_config

    batch, m, k = x_bmm.shape
    n = y.shape[1]
    bm, bn, group_m, warps, stages = _tile_config(m, n)
    if record is not None and m <= 16:
        stages = 1
    grid = (triton.cdiv(m, bm) * (n // bn), batch)
    args = (
        x_bmm,
        xs_bmm,
        y,
        ys,
        z_bmm,
        m,
        *x_bmm.stride(),
        *xs_bmm.stride(),
        *y.stride(),
        *ys.stride(),
        *z_bmm.stride(),
    )
    options = dict(
        N=n,
        K=k,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=128,
        GROUP_M=group_m,
        num_warps=warps,
        num_stages=stages,
    )
    if record is None:
        _o_proj_bmm_kernel[grid](*args, **options)
    else:
        _launch_einsum(record, _o_proj_bmm_kernel, grid, args, options)


def fp8_einsum(
    equation: str,
    x: torch.Tensor,
    xs: torch.Tensor,
    y: torch.Tensor,
    ys: torch.Tensor,
    block_size: Sequence[int] = (128, 128),
    output_dtype: torch.dtype = torch.bfloat16,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute block-scaled FP8 ``bhr,hdr->bhd`` on MThreads MTT S5000."""
    out = _validate_fp8_einsum_inputs(
        equation, x, xs, y, ys, block_size, output_dtype, out
    )
    if out.numel() == 0:
        return out
    b, h, r = x.shape
    if r == 0:
        return out.zero_()
    if torch.musa.current_device() != x.device.index:
        with torch.musa.device(x.device):
            return fp8_einsum(
                equation,
                x,
                xs,
                y,
                ys,
                block_size=block_size,
                output_dtype=output_dtype,
                out=out,
            )

    x_bmm = x.permute(1, 0, 2)
    xs_bmm = xs.permute(1, 0, 2)
    z_bmm = out.permute(1, 0, 2)
    record = _einsum_record(x_bmm, xs_bmm, y, ys, z_bmm)
    if record is not None:
        launch = _prepare_s5000_einsum(x_bmm, y, xs_bmm, ys, out)
        if launch is not None:
            _dispatch_einsum_launch(record, launch)
            if len(launch) == 2 or launch[0] is _ws_einsum_prefill_256:
                _check_prefill_scales(record, x_bmm, xs_bmm, y, ys, out)
            return out
        if b > 16:
            record = None

    from . import w8a8_block_fp8_bmm as bmm_mod

    k_blocks = r // 128
    d = y.shape[1]
    if record is None and b == 1 and r <= 4096:
        bmm_mod.w8a8_block_fp8_bmm(
            x_bmm,
            y,
            xs_bmm,
            ys,
            block_size=block_size,
            z=z_bmm,
            output_dtype=output_dtype,
        )
        return out
    if b <= 512 or not bmm_mod._has_tile_config(b, d, k_blocks, h):
        _launch_strided_fallback(record, x_bmm, xs_bmm, y, ys, z_bmm)
        return out
    bmm_mod.w8a8_block_fp8_bmm(
        x_bmm, y, xs_bmm, ys, block_size=block_size, z=z_bmm, output_dtype=output_dtype
    )
    return out


__all__ = ["fp8_einsum"]
