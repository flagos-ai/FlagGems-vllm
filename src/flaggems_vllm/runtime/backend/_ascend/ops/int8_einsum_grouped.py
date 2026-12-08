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

import torch
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.experimental.tle.language.dsa.ascend.custom_ops import (
    QUANT_MODE_NO_QUANT,
)

from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts

# CommonIR tile.Pipe IDs for the Cube and its two memory-transfer engines.
TILE_PIPE_M = tl.constexpr(0)
TILE_PIPE_MTE1 = tl.constexpr(2)
TILE_PIPE_MTE2 = tl.constexpr(3)

_K_DIM = tl.constexpr(4096)
_N_DIM = tl.constexpr(1024)
_SCALE_GROUP = tl.constexpr(128)
_K_GROUPS = tl.constexpr(32)
_L1_CHUNK_K = tl.constexpr(512)
_L1_CHUNKS = tl.constexpr(8)
_GROUPS_PER_CHUNK = tl.constexpr(4)
_FRACTAL_SIZE = tl.constexpr(16)
_FRACTAL_BYTES = tl.constexpr(512)
_L0_BANK_BYTES = tl.constexpr(32768)

_HOST_N_DIM = 1024
_HOST_K_GROUPS = 32
_HOST_GROUPS_PER_CHUNK = 4
_L0C_DB_MAX_ELEMS = 16384


@triton.jit
def _copy_chunk_to_l1(
    X,
    Y,
    a_l1,
    b_l1,
    row,
    col,
    actual_rows,
    chunk,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TRANSPOSED: tl.constexpr,
):
    xa = (X + row.to(tl.int64) * _K_DIM + chunk * _L1_CHUNK_K).to(tl.uint64)
    ya = (Y + col.to(tl.int64) * _K_DIM + chunk * _L1_CHUNK_K).to(tl.uint64)
    if TRANSPOSED:
        # Computing Y @ X^T puts the N tile on L0A and the M tile on L0B so
        # each sub-vector consumes one weight scale block along its inner axis.
        a_tensor = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            ya,
            1,
            BN,
            _L1_CHUNK_K,
            0,
            _K_DIM,
            BN,
            1,
            0,
            out=tle.dsa.to_tensor(a_l1, writable=True),
        )
        tle.dsa.to_buffer(a_tensor, bind_buffer=a_l1)
        b_tensor = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            xa,
            1,
            actual_rows.to(tl.uint16),
            _L1_CHUNK_K,
            0,
            _K_DIM,
            BM,
            1,
            0,
            out=tle.dsa.to_tensor(b_l1, writable=True),
        )
        tle.dsa.to_buffer(b_tensor, bind_buffer=b_l1)
    else:
        a_tensor = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            xa,
            1,
            actual_rows.to(tl.uint16),
            _L1_CHUNK_K,
            0,
            _K_DIM,
            BM,
            1,
            0,
            out=tle.dsa.to_tensor(a_l1, writable=True),
        )
        tle.dsa.to_buffer(a_tensor, bind_buffer=a_l1)
        b_tensor = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            ya,
            1,
            BN,
            _L1_CHUNK_K,
            0,
            _K_DIM,
            BN,
            1,
            0,
            out=tle.dsa.to_tensor(b_l1, writable=True),
        )
        tle.dsa.to_buffer(b_tensor, bind_buffer=b_l1)


@triton.jit
def _cube_mmad_chunk4(
    a_l1,
    b_l1,
    c_l0_0,
    c_l0_1,
    p_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    DB_L0C: tl.constexpr,
    is_first_chunk,
):
    m_fracts: tl.constexpr = M // _FRACTAL_SIZE
    n_fracts: tl.constexpr = N // _FRACTAL_SIZE
    tile_elems: tl.constexpr = M * N
    a_read = tle.dsa.to_tensor(a_l1, writable=False)
    b_read = tle.dsa.to_tensor(b_l1, writable=False)
    for ks in tl.static_range(0, _GROUPS_PER_CHUNK):
        l0_bank = ks & 1
        l0_off = l0_bank * _L0_BANK_BYTES
        # Wait for the prior M-pipe matmul on this L0 bank; across 512-wide L1
        # chunks we keep both banks hot instead of draining at chunk boundaries.
        if ks >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        else:
            if not is_first_chunk:
                tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        for m_blk in tl.static_range(0, m_fracts):
            tle_raw.call(
                "ascend_load_data_l12l0a",
                l0_off + m_blk * 4 * _FRACTAL_BYTES,
                a_read,
                (ks * 4) * m_fracts + m_blk,
                0,
                m_fracts,
                False,
                4,
                0,
                0,
            )
        for kb in tl.static_range(0, 4):
            tle_raw.call(
                "ascend_load_data_l12l0b",
                l0_off + kb * n_fracts * _FRACTAL_BYTES,
                b_read,
                (ks * 4 + kb) * n_fracts,
                0,
                1,
                False,
                n_fracts,
                0,
                0,
            )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        if DB_L0C:
            if l0_bank == 0:
                c_out = tle.dsa.to_tensor(c_l0_0, writable=True)
            else:
                c_out = tle.dsa.to_tensor(c_l0_1, writable=True)
            c_out = tle_raw.call(
                "ascend_mmad_s8",
                l0_off,
                l0_off,
                M,
                N,
                _SCALE_GROUP,
                False,
                0,
                False,
                False,
                False,
                0,
                False,
                False,
                True,
                out=c_out,
            )
            if l0_bank == 0:
                tle.dsa.to_buffer(c_out, bind_buffer=c_l0_0)
                c_fix = tle.dsa.to_tensor(c_l0_0, writable=False)
            else:
                tle.dsa.to_buffer(c_out, bind_buffer=c_l0_1)
                c_fix = tle.dsa.to_tensor(c_l0_1, writable=False)
        else:
            c_out = tle.dsa.to_tensor(c_l0_0, writable=True)
            c_out = tle_raw.call(
                "ascend_mmad_s8",
                l0_off,
                l0_off,
                M,
                N,
                _SCALE_GROUP,
                False,
                0,
                False,
                False,
                False,
                0,
                False,
                False,
                True,
                out=c_out,
            )
            tle.dsa.to_buffer(c_out, bind_buffer=c_l0_0)
            c_fix = tle.dsa.to_tensor(c_l0_0, writable=False)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            (p_ptr + ks * tile_elems).to(tl.uint64),
            c_fix,
            N,
            M,
            M,
            N,
            QUANT_MODE_NO_QUANT,
            0,
            1,
            0,
            0,
            False,
            0,
            False,
        )


@triton.jit
def _split_cube_kernel(
    X,
    Y,
    P_all,
    B,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    ntiles_n: tl.constexpr = _N_DIM // BN
    tiles = tl.cdiv(B, BM) * ntiles_n
    tile_elems: tl.constexpr = BN * BM
    with al.scope(core_mode="cube"):
        a_l1_0 = tle.dsa.alloc([16, BN, 32], tl.int8, tle.dsa.ascend.L1)
        a_l1_1 = tle.dsa.alloc([16, BN, 32], tl.int8, tle.dsa.ascend.L1)
        b_l1_0 = tle.dsa.alloc([16, BM, 32], tl.int8, tle.dsa.ascend.L1)
        b_l1_1 = tle.dsa.alloc([16, BM, 32], tl.int8, tle.dsa.ascend.L1)
        c_l0_0 = tle.dsa.alloc([BN, BM], tl.int32, tle.dsa.ascend.L0C)
        c_l0_1 = tle.dsa.alloc([BN, BM], tl.int32, tle.dsa.ascend.L0C)
        for tile in range(pid, tiles, CORES):
            row = (tile // ntiles_n) * BM
            col = (tile % ntiles_n) * BN
            actual_rows = tl.minimum(B - row, BM)
            p_tile = P_all + tile.to(tl.int64) * _K_GROUPS * tile_elems
            _copy_chunk_to_l1(
                X, Y, a_l1_0, b_l1_0, row, col, actual_rows, 0, BM, BN, True
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
            for pair in range(_L1_CHUNKS // 2):
                for bank in tl.static_range(2):
                    ch = pair * 2 + bank
                    next_bank = 1 - bank
                    if ch + 1 < _L1_CHUNKS:
                        if ch >= 1:
                            tle.dsa.tile_wait_flag(
                                TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1 - bank
                            )
                        if next_bank == 0:
                            _copy_chunk_to_l1(
                                X,
                                Y,
                                a_l1_0,
                                b_l1_0,
                                row,
                                col,
                                actual_rows,
                                ch + 1,
                                BM,
                                BN,
                                True,
                            )
                        else:
                            _copy_chunk_to_l1(
                                X,
                                Y,
                                a_l1_1,
                                b_l1_1,
                                row,
                                col,
                                actual_rows,
                                ch + 1,
                                BM,
                                BN,
                                True,
                            )
                        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1 - bank)
                    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank)
                    p_chunk = p_tile + ch * _GROUPS_PER_CHUNK * tile_elems
                    if bank == 0:
                        _cube_mmad_chunk4(
                            a_l1_0,
                            b_l1_0,
                            c_l0_0,
                            c_l0_1,
                            p_chunk,
                            BN,
                            BM,
                            True,
                            ch == 0,
                        )
                    else:
                        _cube_mmad_chunk4(
                            a_l1_1,
                            b_l1_1,
                            c_l0_0,
                            c_l0_1,
                            p_chunk,
                            BN,
                            BM,
                            True,
                            ch == 0,
                        )
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank)
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)


@triton.jit
def _split_vec_kernel(
    XS,
    YS,
    P_all,
    Output,
    B,
    BM: tl.constexpr,
    BN: tl.constexpr,
    AIV_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    ntiles_n: tl.constexpr = _N_DIM // BN
    ntiles = tl.cdiv(B, BM) * ntiles_n
    vn_size: tl.constexpr = BN // 2
    ntasks = ntiles * 2
    tile_elems: tl.constexpr = BN * BM
    vn = tl.arange(0, vn_size)
    vm = tl.arange(0, BM)
    vk = tl.arange(0, _K_GROUPS)
    for task in range(pid, ntasks, AIV_CORES):
        tile = task >> 1
        sub = task & 1
        row = (tile // ntiles_n) * BM
        col = (tile % ntiles_n) * BN + sub * vn_size
        m = row.to(tl.int64) + vm.to(tl.int64)
        sx = tl.load(
            XS + m[:, None] * _K_GROUPS + vk[None, :].to(tl.int64),
            m[:, None] < B,
            other=0.0,
        ).to(tl.float32)
        sy = tl.load(
            YS + (col // _SCALE_GROUP).to(tl.int64) * _K_GROUPS + vk.to(tl.int64)
        ).to(tl.float32)
        scales = (sx * sy[None, :]).T
        acc = tl.zeros((vn_size, BM), tl.float32)
        p_tile = P_all + tile.to(tl.int64) * _K_GROUPS * tile_elems + sub * vn_size * BM
        for g in range(_K_GROUPS):
            partial = tl.load(
                p_tile + g * tile_elems + vn[:, None] * BM + vm[None, :]
            ).to(tl.float32)
            scale = al.extract_slice(scales, [g, 0], [1, BM], [1, 1])
            acc = tl.fma(partial, scale, acc)
        tl.store(
            Output + m[:, None] * _N_DIM + col + vn[None, :],
            acc.T,
            m[:, None] < B,
        )


@triton.jit
def _mix_cube_stage(
    X,
    Y,
    P,
    B,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DB_L0C: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    ntiles_n: tl.constexpr = _N_DIM // BN
    tiles = tl.cdiv(B, BM) * ntiles_n
    tile_elems: tl.constexpr = BM * BN
    bank_elems: tl.constexpr = _GROUPS_PER_CHUNK * tile_elems
    a_dim: tl.constexpr = BN if TRANSPOSED else BM
    b_dim: tl.constexpr = BM if TRANSPOSED else BN
    a_l1_0 = tle.dsa.alloc([16, a_dim, 32], tl.int8, tle.dsa.ascend.L1)
    a_l1_1 = tle.dsa.alloc([16, a_dim, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1_0 = tle.dsa.alloc([16, b_dim, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1_1 = tle.dsa.alloc([16, b_dim, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0_0 = tle.dsa.alloc([a_dim, b_dim], tl.int32, tle.dsa.ascend.L0C)
    if DB_L0C:
        c_l0_1 = tle.dsa.alloc([a_dim, b_dim], tl.int32, tle.dsa.ascend.L0C)
    else:
        c_l0_1 = c_l0_0
    p_core = P + pid.to(tl.int64) * 2 * bank_elems
    for tile in range(pid, tiles, CORES):
        row = (tile // ntiles_n) * BM
        col = (tile % ntiles_n) * BN
        actual_rows = tl.minimum(B - row, BM)
        _copy_chunk_to_l1(
            X, Y, a_l1_0, b_l1_0, row, col, actual_rows, 0, BM, BN, TRANSPOSED
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        for pair in range(_L1_CHUNKS // 2):
            for bank in tl.static_range(2):
                ch = pair * 2 + bank
                next_bank = 1 - bank
                if ch + 1 < _L1_CHUNKS:
                    if ch >= 1:
                        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1 - bank)
                    if next_bank == 0:
                        _copy_chunk_to_l1(
                            X,
                            Y,
                            a_l1_0,
                            b_l1_0,
                            row,
                            col,
                            actual_rows,
                            ch + 1,
                            BM,
                            BN,
                            TRANSPOSED,
                        )
                    else:
                        _copy_chunk_to_l1(
                            X,
                            Y,
                            a_l1_1,
                            b_l1_1,
                            row,
                            col,
                            actual_rows,
                            ch + 1,
                            BM,
                            BN,
                            TRANSPOSED,
                        )
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1 - bank)
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank)
                al.sync_block_wait(
                    "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
                )
                p_bank = p_core + bank * bank_elems
                if bank == 0:
                    _cube_mmad_chunk4(
                        a_l1_0,
                        b_l1_0,
                        c_l0_0,
                        c_l0_1,
                        p_bank,
                        a_dim,
                        b_dim,
                        DB_L0C,
                        ch == 0,
                    )
                else:
                    _cube_mmad_chunk4(
                        a_l1_1,
                        b_l1_1,
                        c_l0_0,
                        c_l0_1,
                        p_bank,
                        a_dim,
                        b_dim,
                        DB_L0C,
                        ch == 0,
                    )
                tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank)
                al.sync_block_set(
                    "cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                )
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)
    for bank in tl.static_range(2):
        al.sync_block_wait(
            "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
        )


@triton.jit
def _mix_vec_transposed(
    XS,
    YS,
    P,
    Output,
    B,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TWO_ACC: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    sub = al.sub_vec_id().to(tl.int32)
    ntiles_n: tl.constexpr = _N_DIM // BN
    tiles = tl.cdiv(B, BM) * ntiles_n
    tile_elems: tl.constexpr = BN * BM
    bank_elems: tl.constexpr = _GROUPS_PER_CHUNK * tile_elems
    vn_size: tl.constexpr = BN // 2
    for bank in tl.static_range(2):
        al.sync_block_set(
            "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
        )
    vm = tl.arange(0, BM)
    vk = tl.arange(0, _K_GROUPS)
    p_core = P + pid.to(tl.int64) * 2 * bank_elems
    for tile in range(pid, tiles, CORES):
        row = (tile // ntiles_n) * BM
        col = (tile % ntiles_n) * BN + sub * vn_size
        m = row.to(tl.int64) + vm.to(tl.int64)
        sx = tl.load(
            XS + m[:, None] * _K_GROUPS + vk[None, :].to(tl.int64),
            m[:, None] < B,
            other=0.0,
        ).to(tl.float32)
        sy = tl.load(
            YS + (col // _SCALE_GROUP).to(tl.int64) * _K_GROUPS + vk.to(tl.int64)
        ).to(tl.float32)
        scales = (sx * sy[None, :]).T
        if not TWO_ACC:
            vn = tl.arange(0, vn_size)
            acc = tl.zeros((vn_size, BM), tl.float32)
            for pair in range(_L1_CHUNKS // 2):
                for bank in tl.static_range(2):
                    al.sync_block_wait(
                        "cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                    )
                    p_bank = p_core + bank * bank_elems + sub * vn_size * BM
                    g_base = (pair * 2 + bank) * _GROUPS_PER_CHUNK
                    # Manually double-buffer UB loads because multibuffer=True
                    # also duplicates Cube L1/L0 buffers in Mix-CV kernels.
                    p_cur = tl.load(p_bank + vn[:, None] * BM + vm[None, :])
                    for ks in tl.static_range(3):
                        p_nxt = tl.load(
                            p_bank
                            + (ks + 1) * tile_elems
                            + vn[:, None] * BM
                            + vm[None, :]
                        )
                        scale = al.extract_slice(
                            scales, [g_base + ks, 0], [1, BM], [1, 1]
                        )
                        acc = tl.fma(p_cur.to(tl.float32), scale, acc)
                        p_cur = p_nxt
                    scale = al.extract_slice(scales, [g_base + 3, 0], [1, BM], [1, 1])
                    acc = tl.fma(p_cur.to(tl.float32), scale, acc)
                    al.sync_block_set(
                        "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
                    )
            tl.store(
                Output + m[:, None] * _N_DIM + col + vn[None, :],
                acc.T,
                m[:, None] < B,
            )
        else:
            # Split the 128-column sub-tile into two 64-column accumulators so
            # both UB load buffers and FP32 accumulators fit inside 192 KiB UB.
            vn_half: tl.constexpr = vn_size // 2
            vn_h = tl.arange(0, vn_half)
            acc0 = tl.zeros((vn_half, BM), tl.float32)
            acc1 = tl.zeros((vn_half, BM), tl.float32)
            for pair in range(_L1_CHUNKS // 2):
                for bank in tl.static_range(2):
                    al.sync_block_wait(
                        "cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                    )
                    p_bank = p_core + bank * bank_elems + sub * vn_size * BM
                    g_base = (pair * 2 + bank) * _GROUPS_PER_CHUNK
                    p0 = tl.load(p_bank + vn_h[:, None] * BM + vm[None, :])
                    for ks in tl.static_range(_GROUPS_PER_CHUNK):
                        ptr = p_bank + ks * tile_elems
                        p1 = tl.load(ptr + (vn_half + vn_h[:, None]) * BM + vm[None, :])
                        scale = al.extract_slice(
                            scales, [g_base + ks, 0], [1, BM], [1, 1]
                        )
                        acc0 = tl.fma(p0.to(tl.float32), scale, acc0)
                        if ks + 1 < _GROUPS_PER_CHUNK:
                            p0 = tl.load(
                                ptr + tile_elems + vn_h[:, None] * BM + vm[None, :]
                            )
                        acc1 = tl.fma(p1.to(tl.float32), scale, acc1)
                    al.sync_block_set(
                        "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
                    )
            tl.store(
                Output + m[:, None] * _N_DIM + col + vn_h[None, :],
                acc0.T,
                m[:, None] < B,
            )
            tl.store(
                Output + m[:, None] * _N_DIM + col + vn_half + vn_h[None, :],
                acc1.T,
                m[:, None] < B,
            )


@triton.jit
def _mix_vec_direct(
    XS,
    YS,
    P,
    Output,
    B,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    sub = al.sub_vec_id().to(tl.int32)
    ntiles_n: tl.constexpr = _N_DIM // BN
    tiles = tl.cdiv(B, BM) * ntiles_n
    tile_elems: tl.constexpr = BM * BN
    bank_elems: tl.constexpr = _GROUPS_PER_CHUNK * tile_elems
    vr_size: tl.constexpr = BM // 2
    for bank in tl.static_range(2):
        al.sync_block_set(
            "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
        )
    vm = tl.arange(0, vr_size)
    vn = tl.arange(0, _SCALE_GROUP)
    vk = tl.arange(0, _K_GROUPS)
    p_core = P + pid.to(tl.int64) * 2 * bank_elems
    for tile in range(pid, tiles, CORES):
        row = (tile // ntiles_n) * BM + sub * vr_size
        col = (tile % ntiles_n) * BN
        m = row.to(tl.int64) + vm.to(tl.int64)
        sx = tl.load(
            XS + m[:, None] * _K_GROUPS + vk[None, :].to(tl.int64),
            m[:, None] < B,
            other=0.0,
        ).to(tl.float32)
        sy0 = tl.load(
            YS + (col // _SCALE_GROUP).to(tl.int64) * _K_GROUPS + vk.to(tl.int64)
        ).to(tl.float32)
        sy1 = tl.load(
            YS + (col // _SCALE_GROUP + 1).to(tl.int64) * _K_GROUPS + vk.to(tl.int64)
        ).to(tl.float32)
        scales0 = (sx * sy0[None, :]).T
        scales1 = (sx * sy1[None, :]).T
        acc0 = tl.zeros((vr_size, _SCALE_GROUP), tl.float32)
        acc1 = tl.zeros((vr_size, _SCALE_GROUP), tl.float32)
        for pair in range(_L1_CHUNKS // 2):
            for bank in tl.static_range(2):
                al.sync_block_wait(
                    "cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                )
                p_bank = p_core + bank * bank_elems + sub * vr_size * BN
                g_base = (pair * 2 + bank) * _GROUPS_PER_CHUNK
                for ks in tl.static_range(_GROUPS_PER_CHUNK):
                    ptr = p_bank + ks * tile_elems
                    p0 = tl.load(ptr + vm[:, None] * BN + vn[None, :]).to(tl.float32)
                    s0 = al.extract_slice(
                        scales0, [g_base + ks, 0], [1, vr_size], [1, 1]
                    ).reshape((vr_size,))
                    acc0 = tl.fma(p0, s0[:, None], acc0)
                    p1 = tl.load(
                        ptr + vm[:, None] * BN + _SCALE_GROUP + vn[None, :]
                    ).to(tl.float32)
                    s1 = al.extract_slice(
                        scales1, [g_base + ks, 0], [1, vr_size], [1, 1]
                    ).reshape((vr_size,))
                    acc1 = tl.fma(p1, s1[:, None], acc1)
                al.sync_block_set(
                    "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
                )
        tl.store(Output + m[:, None] * _N_DIM + col + vn[None, :], acc0, m[:, None] < B)
        tl.store(
            Output + m[:, None] * _N_DIM + col + _SCALE_GROUP + vn[None, :],
            acc1,
            m[:, None] < B,
        )


@triton.jit
def _mix_cv_kernel(
    X,
    XS,
    Y,
    YS,
    P,
    Output,
    B,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DB_L0C: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    TWO_ACC: tl.constexpr,
    CORES: tl.constexpr,
):
    with al.scope(core_mode="cube"):
        _mix_cube_stage(X, Y, P, B, BM, BN, DB_L0C, TRANSPOSED, CORES)
    with al.scope(core_mode="vector"):
        if TRANSPOSED:
            _mix_vec_transposed(XS, YS, P, Output, B, BM, BN, TWO_ACC, CORES)
        else:
            _mix_vec_direct(XS, YS, P, Output, B, BM, BN, CORES)


def _select_tile_schedule(batch: int) -> tuple[str, int, int, bool]:
    """Select the single-wave or steady-state native Cube-Vector schedule."""
    if batch <= 16:
        return "split", 16, 64, False
    if batch <= 32:
        return "split", 32, 64, False
    if batch <= 48:
        return "split", 48, 64, False
    if batch <= 64:
        return "split", 64, 64, False
    if batch <= 96:
        return "transposed", 48, 128, False
    if batch <= 128:
        return "transposed", 64, 128, False
    if batch <= 160:
        return "transposed", 32, 256, False
    if batch <= 240:
        return "transposed", 48, 256, False
    if batch <= 320:
        return "transposed", 64, 256, True
    if batch <= 400:
        return "direct", 80, 256, False
    if batch <= 480:
        return "direct", 96, 256, False
    return "transposed", 64, 256, True


def grouped_int8_einsum(x, xs, y, ys, output):
    """Run native Ascend Cube-Vector K128 INT8 einsum with exact FP32 scaling."""
    batch = x.shape[0]
    mode, bm, bn, two_acc = _select_tile_schedule(batch)
    num_cube_cores, num_vector_cores = get_device_core_counts(x.device)
    tiles = triton.cdiv(batch, bm) * (_HOST_N_DIM // bn)
    cube_cores = min(num_cube_cores, tiles)

    if mode == "split":
        # Small batches avoid Mix-CV cross-core sync latency by splitting into a
        # pure AIC pass followed by a multibuffered AIV FP32 reduction pass.
        partial = torch.empty(
            (tiles * _HOST_K_GROUPS * bm * bn,), dtype=torch.int32, device=x.device
        )
        vec_cores = min(num_vector_cores, tiles * 2)
        _split_cube_kernel[(cube_cores,)](
            x,
            y,
            partial,
            batch,
            BM=bm,
            BN=bn,
            CORES=cube_cores,
            enable_auto_bind_sub_block=False,
            disable_auto_inject_block_sync=True,
            multibuffer=False,
        )
        _split_vec_kernel[(vec_cores,)](
            xs,
            ys,
            partial,
            output,
            batch,
            BM=bm,
            BN=bn,
            AIV_CORES=vec_cores,
            multibuffer=True,
        )
        return

    db_l0c = bm * bn <= _L0C_DB_MAX_ELEMS
    partial = torch.empty(
        (cube_cores * 2 * _HOST_GROUPS_PER_CHUNK * bm * bn,),
        dtype=torch.int32,
        device=x.device,
    )
    _mix_cv_kernel[(cube_cores,)](
        x,
        xs,
        y,
        ys,
        partial,
        output,
        batch,
        BM=bm,
        BN=bn,
        DB_L0C=db_l0c,
        TRANSPOSED=(mode == "transposed"),
        TWO_ACC=two_acc,
        CORES=cube_cores,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
        multibuffer=False,
    )
