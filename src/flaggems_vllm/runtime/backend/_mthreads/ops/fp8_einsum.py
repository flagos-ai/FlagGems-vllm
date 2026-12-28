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

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flaggems_vllm.runtime.backend._mthreads.ops import w8a8_block_fp8_bmm as bmm
from flaggems_vllm.runtime.backend._mthreads.ops._dsv41_o_proj_prefill import (
    _HAS_SQMMA_ABI,
    prepare_prefill_bmm,
)
from flaggems_vllm.runtime.backend._mthreads.ops.deep_gemm_fp8_o_proj import (
    _current_stream,
    _dispatch,
    _extern_libs,
    _launch_hooks_absent,
    _o_proj_bmm_kernel,
    _tile_config,
)
from flaggems_vllm.runtime.backend._mthreads.ops.w8a8_block_fp8_bmm import (
    LLC_OPTIONS,
    _num_sms,
    _pipe_step,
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
def _device_capability(device_index):
    return torch.musa.get_device_capability(device_index)


@lru_cache(maxsize=None)
def _is_s5000(device):
    # Keep the original MP31 target. S5000 variants can expose a different
    # SM count; the persistent loops already stride by their launch grid.
    if _device_capability(device) != (3, 1):
        return False
    sms = _num_sms(device)
    if sms == 60:
        return True
    name = (
        torch.musa.get_device_name(device).upper().replace("-", " ").replace("_", " ")
    )
    return sms > 0 and "S5000" in name.split()


@triton.jit
def _tile_coords(
    tile, num_m, BATCH: tl.constexpr, NUM_N: tl.constexpr, SINGLE_M: tl.constexpr
):
    if BATCH == 1:
        return 0, tile // NUM_N, tile % NUM_N
    elif SINGLE_M:
        return tile // NUM_N, 0, tile % NUM_N
    else:
        per_head = num_m * NUM_N
        return tile // per_head, (tile % per_head) // NUM_N, tile % NUM_N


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
    FIRST_TILE: tl.constexpr,
    SINGLE_M_TILE: tl.constexpr,
):
    if tid_x(tl.program_id(0)) // 32 % 4 == 0:
        group = 0
        for tile in tl.range(
            FIRST_TILE + tl.program_id(0), num_tiles, NUM_CTAS, num_stages=1
        ):
            batch, m_tile, n_tile = _tile_coords(
                tile, num_m_tiles, BATCH, NUM_N_TILES, SINGLE_M_TILE
            )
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
    FIRST_TILE: tl.constexpr,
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
    for tile in tl.range(
        FIRST_TILE + tl.program_id(0), num_tiles, NUM_CTAS, num_stages=1
    ):
        batch, m_tile, n_tile = _tile_coords(
            tile, num_m_tiles, BATCH, NUM_N_TILES, SINGLE_M_TILE
        )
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
    FIRST_TILE: tl.constexpr,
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
                    FIRST_TILE,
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
                    FIRST_TILE,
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
        for unit in tl.range(pid, num_units, NUM_CTAS, num_stages=1):
            batch, m_tile, n_tile = _tile_coords(
                unit,
                M_TILES_CONST if M_TILES_CONST > 0 else num_m_tiles,
                BATCH,
                4,
                False,
            )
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
    local_rows = tle.gpu.set_layout(tl.arange(0, BLOCK_M), ROW_LAYOUT)

    for unit in tl.range(pid, num_units, NUM_CTAS, num_stages=1):
        batch, m_tile, n_tile = _tile_coords(
            unit, M_TILES_CONST if M_TILES_CONST > 0 else num_m_tiles, BATCH, 4, False
        )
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


def _prepare_launch(x, y, xs, ys, out, *, prefill=False, tail_rows=0):
    """Build fresh descriptors; only the compiled launch is cached."""
    heads, tokens, k = x.shape
    n = y.shape[1]
    # The persistent prefill and decode grids were tuned for up to 60 CTAs.
    # Extra CTAs can add a second wave to an otherwise balanced launch.
    sms = min(_num_sms(x.device.index), 60)
    k_blocks = k // 128
    if prefill:
        bm, bn, warps, stages, limit = 256, 256, 16, 3, sms
    elif tail_rows:
        # The final 256 rows of the last head form 32 independent 64x128 tiles.
        bm, bn, warps, stages, limit = 64, 128, 4, 4, None
    else:
        bm, bn, warps, stages, limit = _decode_tile_config(heads, tokens, k_blocks, sms)
    num_m, num_n = triton.cdiv(tokens, bm), n // bn
    tiles = heads * num_m * num_n
    if prefill:
        tiles -= (tail_rows // bm) * num_n
    grid = min(limit, tiles) if limit else tiles
    # Large tiles use two SQMMA fragments, decode and tail use one.
    width = bn // 2 if prefill else bn
    x_desc = TensorDescriptor.from_tensor(
        x.transpose(0, 1).view(tokens, heads * k), block_shape=[bm, 128]
    )
    y_desc = TensorDescriptor.from_tensor(
        y.view(heads * n, k), block_shape=[width, 128]
    )
    layout = sqmma_layout(bm, width, 128, warps)
    options = dict(
        BATCH=heads,
        BLOCK_M=bm,
        BLOCK_N=bn,
        STAGES=stages,
        HAS_M_TAIL=tokens % bm != 0,
        MMA_LAYOUT=layout,
        ROW_LAYOUT=tle.gpu.SlicedEncoding(1, layout),
        Z_STRIDE_M=heads * n,
        Z_STRIDE_B=n,
        num_warps=warps,
        llc_options=_EINSUM_PREFILL_LLC_OPTIONS,
        extern_libs=_extern_libs(),
        enable_backend_opt=True,
    )
    if _HAS_SQMMA_ABI:
        options["sqmma_descriptor_abi"] = "native_mp31_sg16"
    if prefill:
        kernel = _ws_einsum_prefill_256
        options.update(
            UNIT_K_BLOCKS=k_blocks,
            M_TILES_CONST=num_m if heads > 1 and num_m & (num_m - 1) == 0 else 0,
        )
    else:
        kernel = _ws_einsum_decode
        if tail_rows:
            grid = (tail_rows // bm) * num_n
        options.update(
            NUM_N_TILES=num_n,
            K_BLOCKS=k_blocks,
            SQUADS=warps // 4 if bm >= 128 else 1,
            FIRST_TILE=tiles - grid if tail_rows else 0,
            SINGLE_M_TILE=num_m == 1,
        )
    options["NUM_CTAS"] = grid
    args = (x_desc, y_desc, xs, ys, out, tokens, num_m, tiles)
    return kernel, (grid,), args, options


@lru_cache(maxsize=256)
def _einsum_launch(device, batch, m, k, strides):
    # Only aligned E4M3/FP32/BF16 signatures reach here. Strides (including
    # singleton dimensions) are scalar JIT arguments. Never retain tensors,
    # descriptors or stream handles in the cache.
    return {}


def _einsum_record(x_bmm, xs_bmm, y, ys, z_bmm):
    batch, m, k = x_bmm.shape
    supported_shape = (batch == 1 and k in (4096, 7168)) or (
        (batch, k) in ((8, 4096), (16, 7168))
        and (1 <= m <= 64 or m == 128 or m >= 1536)
    )
    if not supported_shape or y.shape[1] != 1024 or z_bmm.dtype != torch.bfloat16:
        return None
    device = x_bmm.device.index
    if (
        not _is_s5000(device)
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


def _launch_einsum(record, kernel, grid, args, options, slot="einsum"):
    # Hooks may have been installed since the first launch of this signature.
    if record is None or not _launch_hooks_absent():
        kernel[grid](*args, **options)
    else:
        _dispatch(kernel, grid, args, options, record, slot, _current_stream())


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
    h, m, k = x.shape
    bm = 32
    grid = (triton.cdiv(m, bm), h)
    args = (x, xs, y, ys, out, m)
    opts = dict(
        H=h, K=k, BM=bm, PAD=triton.next_power_of_2(k // 128), num_warps=4, num_stages=1
    )
    _launch_einsum(record, _repair_zero_scales, grid, args, opts, "scales")


def _launch_strided_fallback(record, x_bmm, xs_bmm, y, ys, z_bmm):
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
    _launch_einsum(record, _o_proj_bmm_kernel, grid, args, options)


def _einsum_bmm(x, xs, y, ys, out):
    """Run the validated public einsum with head-major BMM views."""
    if torch.musa.current_device() != x.device.index:
        with torch.musa.device(x.device):
            return _einsum_bmm(x, xs, y, ys, out)

    x, xs, z = (t.transpose(0, 1) for t in (x, xs, out))
    heads, tokens, k = x.shape
    record = _einsum_record(x, xs, y, ys, z)
    if record is not None:
        args = (x, y, xs, ys, out)
        if heads > 1 and tokens == 128:
            _launch_einsum(record, *prepare_prefill_bmm(*args, interleaved=True))
        elif tokens > 1536 or (tokens == 1536 and heads > 1):
            # 1024 tiles leave four CTAs in the last wave on 60 SMs. Run
            # those rows with the decode kernel instead of a separate kernel.
            tail_rows = 256 if (heads, tokens) == (16, 4096) else 0
            _launch_einsum(
                record, *_prepare_launch(*args, prefill=True, tail_rows=tail_rows)
            )
            if tail_rows:
                _launch_einsum(
                    record, *_prepare_launch(*args, tail_rows=tail_rows), slot="tail"
                )
            _check_prefill_scales(record, x, xs, y, ys, out)
        elif tokens == 1 and heads == 16:
            # One-stage dot avoids descriptor setup for single-token decode.
            _launch_strided_fallback(record, x, xs, y, ys, z)
        else:
            _launch_einsum(record, *_prepare_launch(*args))
    elif (
        k == 0
        or (tokens == 1 and k <= 4096)
        # Legacy MUSA builds without the ABI option can time out in the
        # block BMM autotuner. Use the strided kernel for large M there.
        or (
            tokens > 512
            and _HAS_SQMMA_ABI
            and bmm._has_tile_config(tokens, y.shape[1], k // 128, heads)
        )
    ):
        bmm.w8a8_block_fp8_bmm(
            x, y, xs, ys, block_size=(128, 128), z=z, output_dtype=out.dtype
        )
    else:
        # Avoid row-wise GEMV when the autotuner prunes every multi-row tile.
        _launch_strided_fallback(None, x, xs, y, ys, z)
    return out
