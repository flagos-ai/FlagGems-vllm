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

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import (
    TILE_PIPE_FIX,
    TILE_PIPE_M,
    TILE_PIPE_MTE1,
    TILE_PIPE_MTE2,
    cube_fixpipe_s32_noquant,
    cube_load_l12l0a_s8,
    cube_load_l12l0b_s8,
    cube_mmad_s8,
    cube_nd2nz_s8,
    cube_raw_ops_available,
    ensure_cube_mix_mode,
)

try:
    import triton.experimental.tle as tle
except (AttributeError, ImportError, RuntimeError):
    tle = None

try:
    import triton.language.extra.cann.extension as al
except (AttributeError, ImportError, RuntimeError):
    al = None

logger = logging.getLogger(__name__)


@triton.jit
def _ascend_float_einsum_kernel(
    X,
    Y,
    O,
    B: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    SX: tl.constexpr,
    SY: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    h = tl.program_id(1).to(tl.int64)
    pid = tl.program_id(0)
    m = (pid // tl.cdiv(D, BLOCK_N)).to(tl.int64) * BLOCK_M
    m += tl.arange(0, BLOCK_M).to(tl.int64)
    n = (pid % tl.cdiv(D, BLOCK_N)).to(tl.int64) * BLOCK_N
    n += tl.arange(0, BLOCK_N).to(tl.int64)
    k = tl.arange(0, 128).to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for kb in range(tl.cdiv(R, 128)):
        r = kb.to(tl.int64) * 128 + k
        x = tl.load(
            X + m[:, None] * SX[0] + h * SX[1] + r[None, :] * SX[2],
            (m[:, None] < B) & (r[None, :] < R),
            other=0.0,
        )
        y = tl.load(
            Y + h * SY[0] + n[None, :] * SY[1] + r[:, None] * SY[2],
            (n[None, :] < D) & (r[:, None] < R),
            other=0.0,
        )
        acc = tl.dot(x, y, acc, allow_tf32=False)
    tl.store(
        O + (m[:, None] * H + h) * D + n[None, :],
        acc,
        (m[:, None] < B) & (n[None, :] < D),
    )


@triton.jit
def _pack_int8_x_kernel(
    Source,
    Target,
    B,
    SX_B,
    SX_H,
    ST_H,
    R: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """Copy logical BHR input into HBR storage without changing its values."""
    pid = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    nr = tl.cdiv(R, BLOCK_R)
    b = (pid // nr).to(tl.int64) * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    r = (pid % nr).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    source = (
        Source + b[:, None] * SX_B.to(tl.int64) + h * SX_H.to(tl.int64) + r[None, :]
    )
    target = Target + h * ST_H.to(tl.int64) + b[:, None] * R + r[None, :]
    if ALIGNED:
        value = tl.load(source)
        tl.store(target, value)
    else:
        mask = (b[:, None] < B) & (r[None, :] < R)
        value = tl.load(source, mask, other=0)
        tl.store(target, value, mask)


def pack_int8_x(
    x: torch.Tensor,
    block_b: int | None = None,
    block_r: int | None = None,
    num_stages: int = 1,
) -> torch.Tensor:
    """Make a per-call INT8 HBR copy, returning a logical BHR metadata view."""
    b, h, r = x.shape
    if block_b is None or block_r is None:
        # Wide contiguous rows benefit from longer transfers with fewer row gaps.
        # Four rows keep the copy tile bounded even at the 8192-element cap.
        block_b, block_r = (
            (4, min(8192, triton.next_power_of_2(r))) if r >= 2048 else (64, 128)
        )
    nr = triton.cdiv(r, block_r)
    if h * nr > 32768:
        # Packing is optional; retain the direct path outside this copy grid.
        return x
    storage = torch.empty((h, b, r), dtype=x.dtype, device=x.device)
    chunk_b = (32768 // (h * nr)) * block_b
    for start in range(0, b, chunk_b):
        end = min(start + chunk_b, b)
        nb = end - start
        source = x[start:end]
        # This view preserves the full storage's head stride b*r. Its base
        # pointer already advances by start*r, including offsets above INT32.
        target = storage[:, start:end, :]
        _pack_int8_x_kernel[(triton.cdiv(nb, block_b) * nr, h)](
            source,
            target,
            nb,
            source.stride(0),
            source.stride(1),
            target.stride(0),
            r,
            block_b,
            block_r,
            nb % block_b == 0 and r % block_r == 0,
            num_warps=4,
            num_stages=num_stages,
            **DISABLE_AUTO_BLOCKIFY,
        )
    return storage.permute(1, 0, 2)


@triton.jit
def _ascend_block_int8_einsum_kernel(
    X,
    XS,
    Y,
    YS,
    O,
    B,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    SX: tl.constexpr,
    SXS: tl.constexpr,
    SY: tl.constexpr,
    SYS: tl.constexpr,
    SCALE_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    tl.static_assert(SCALE_N % BLOCK_N == 0)
    h = tl.program_id(1).to(tl.int64)
    pid = tl.program_id(0)
    nn = tl.cdiv(D, BLOCK_N)
    pm = (pid // nn).to(tl.int64)
    pn = (pid % nn).to(tl.int64)
    m = pm * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    n = pn * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    k = tl.arange(0, 128).to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for kb in range(tl.cdiv(R, 128)):
        # Arbitrary input/scale strides can exceed INT32 even on a small tile.
        kb64 = kb.to(tl.int64)
        r = kb64 * 128 + k
        xp = X + m[:, None] * SX[0] + h * SX[1] + r[None, :] * SX[2]
        yp = Y + h * SY[0] + n[None, :] * SY[1] + r[:, None] * SY[2]
        xsp = XS + m * SXS[0] + h * SXS[1] + kb64 * SXS[2]
        if ALIGNED:
            x = tl.load(xp)
            xs = tl.load(xsp).to(tl.float32)
            y = tl.load(yp)
        else:
            x = tl.load(xp, (m[:, None] < B) & (r[None, :] < R), other=0)
            xs = tl.load(xsp, m < B, other=0).to(tl.float32)
            y = tl.load(yp, (n[None, :] < D) & (r[:, None] < R), other=0)
        ysp = YS + h * SYS[0] + (pn * BLOCK_N // SCALE_N) * SYS[1] + kb64 * SYS[2]
        ys = tl.load(ysp).to(tl.float32)
        row_scale = xs * ys
        # A K128 signed INT8 partial fits exactly in INT32. Apply this block's
        # FP32 scales before accumulating the next block in FP32.
        partial = tl.dot(x, y, out_dtype=tl.int32).to(tl.float32)
        acc = tl.fma(partial, row_scale[:, None], acc)
    output = O + (m[:, None] * H + h) * D + n[None, :]
    if ALIGNED:
        tl.store(output, acc)
    else:
        tl.store(output, acc, (m[:, None] < B) & (n[None, :] < D))


_SCALE_GROUP = tl.constexpr(128)
_L1_CHUNK_K = tl.constexpr(512)
_GROUPS_PER_CHUNK = tl.constexpr(4)

_HOST_GROUPS_PER_CHUNK = 4
_L0C_DB_MAX_ELEMS = 16384
_ND2NZ_MAX_STRIDE = 65535


@triton.jit
def _copy_chunk_to_l1(
    X,
    Y,
    a_l1_off,
    b_l1_off,
    x_head_off,
    y_head_off,
    row,
    col,
    actual_rows,
    chunk,
    X_STRIDE_B: tl.constexpr,
    K_DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TRANSPOSED: tl.constexpr,
):
    xa = X + x_head_off + row.to(tl.int64) * X_STRIDE_B + chunk * _L1_CHUNK_K
    ya = Y + y_head_off + col.to(tl.int64) * K_DIM + chunk * _L1_CHUNK_K
    if TRANSPOSED:
        # Computing Y @ X^T puts the N tile on L0A and the M tile on L0B so
        # each sub-vector consumes one weight scale block along its inner axis.
        cube_nd2nz_s8(ya, a_l1_off, BN, _L1_CHUNK_K, K_DIM, BN)
        cube_nd2nz_s8(xa, b_l1_off, actual_rows, _L1_CHUNK_K, X_STRIDE_B, BM)
    else:
        cube_nd2nz_s8(xa, a_l1_off, actual_rows, _L1_CHUNK_K, X_STRIDE_B, BM)
        cube_nd2nz_s8(ya, b_l1_off, BN, _L1_CHUNK_K, K_DIM, BN)


@triton.jit
def _cube_mmad_chunk4(
    a_l1_off,
    b_l1_off,
    p_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    DB_L0C: tl.constexpr,
):
    tile_elems: tl.constexpr = M * N
    m_blocks: tl.constexpr = M // 16
    n_blocks: tl.constexpr = N // 16
    tl.static_assert(M * 128 <= 32768 and N * 128 <= 32768)
    # Two 32 KiB L0A/L0B banks overlap LoadData with MMAD; two 64 KiB L0C banks
    # overlap MMAD with Fixpipe when M * N <= 16384.
    for ks in tl.static_range(0, _GROUPS_PER_CHUNK):
        l0_off = (ks & 1) * 32768
        c_off = ((ks & 1) if DB_L0C else 0) * 65536
        if ks >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        cube_load_l12l0a_s8(
            l0_off,
            a_l1_off,
            ks * 4 * m_blocks,
            0,
            m_blocks,
            0,
            4,
            m_blocks,
        )
        cube_load_l12l0b_s8(
            l0_off,
            b_l1_off,
            ks * 4 * n_blocks,
            0,
            1,
            0,
            4 * n_blocks,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        if (DB_L0C and ks >= 2) or ((not DB_L0C) and ks >= 1):
            tle.dsa.tile_wait_flag(
                TILE_PIPE_FIX, TILE_PIPE_M, (ks & 1) if DB_L0C else 0
            )
        cube_mmad_s8(c_off, l0_off, l0_off, M, N, 128, 1)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, (ks & 1) if DB_L0C else 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, (ks & 1) if DB_L0C else 0)
        cube_fixpipe_s32_noquant(p_ptr + ks * tile_elems, c_off, N, M, M, N)
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, (ks & 1) if DB_L0C else 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    if DB_L0C:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 1)


@triton.jit
def _split_cube_kernel(
    X,
    Y,
    P_all,
    B,
    K_DIM: tl.constexpr,
    N_DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    ntiles_n: tl.constexpr = N_DIM // BN
    tiles = tl.cdiv(B, BM) * ntiles_n
    tile_elems: tl.constexpr = BN * BM
    k_groups: tl.constexpr = K_DIM // _SCALE_GROUP
    l1_chunks: tl.constexpr = K_DIM // _L1_CHUNK_K
    a_bytes: tl.constexpr = BN * _L1_CHUNK_K
    b_bytes: tl.constexpr = BM * _L1_CHUNK_K
    bank_bytes: tl.constexpr = a_bytes + b_bytes
    tl.static_assert(2 * bank_bytes <= 512 * 1024)
    a_l1_0: tl.constexpr = 0
    b_l1_0: tl.constexpr = a_bytes
    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(X, P_all)
        for tile in range(pid, tiles, CORES):
            row = (tile // ntiles_n) * BM
            col = (tile % ntiles_n) * BN
            actual_rows = tl.minimum(B - row, BM)
            p_tile = P_all + tile.to(tl.int64) * k_groups * tile_elems
            _copy_chunk_to_l1(
                X,
                Y,
                a_l1_0,
                b_l1_0,
                0,
                0,
                row,
                col,
                actual_rows,
                0,
                K_DIM,
                K_DIM,
                BM,
                BN,
                True,
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
            for pair in range(l1_chunks // 2):
                for bank in tl.static_range(2):
                    ch = pair * 2 + bank
                    if ch + 1 < l1_chunks:
                        if ch >= 1:
                            tle.dsa.tile_wait_flag(
                                TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1 - bank
                            )
                        _copy_chunk_to_l1(
                            X,
                            Y,
                            (1 - bank) * bank_bytes,
                            (1 - bank) * bank_bytes + a_bytes,
                            0,
                            0,
                            row,
                            col,
                            actual_rows,
                            ch + 1,
                            K_DIM,
                            K_DIM,
                            BM,
                            BN,
                            True,
                        )
                        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1 - bank)
                    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank)
                    p_chunk = p_tile + ch * _GROUPS_PER_CHUNK * tile_elems
                    _cube_mmad_chunk4(
                        bank * bank_bytes,
                        bank * bank_bytes + a_bytes,
                        p_chunk,
                        BN,
                        BM,
                        True,
                    )
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)


@triton.jit
def _split_vec_kernel(
    XS,
    YS,
    P_all,
    Output,
    B,
    K_DIM: tl.constexpr,
    N_DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    AIV_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    ntiles_n: tl.constexpr = N_DIM // BN
    ntiles = tl.cdiv(B, BM) * ntiles_n
    vn_size: tl.constexpr = BN // 2
    ntasks = ntiles * 2
    tile_elems: tl.constexpr = BN * BM
    k_groups: tl.constexpr = K_DIM // _SCALE_GROUP
    vn = tl.arange(0, vn_size)
    vm = tl.arange(0, BM)
    vk = tl.arange(0, k_groups)
    for task in range(pid, ntasks, AIV_CORES):
        tile = task >> 1
        sub = task & 1
        row = (tile // ntiles_n) * BM
        col = (tile % ntiles_n) * BN + sub * vn_size
        m = row.to(tl.int64) + vm.to(tl.int64)
        sx = tl.load(
            XS + m[:, None] * k_groups + vk[None, :].to(tl.int64),
            m[:, None] < B,
            other=0.0,
        ).to(tl.float32)
        sy = tl.load(
            YS + (col // _SCALE_GROUP).to(tl.int64) * k_groups + vk.to(tl.int64)
        ).to(tl.float32)
        scales = (sx * sy[None, :]).T
        acc = tl.zeros((vn_size, BM), tl.float32)
        p_tile = P_all + tile.to(tl.int64) * k_groups * tile_elems + sub * vn_size * BM
        for g in range(k_groups):
            partial = tl.load(
                p_tile + g * tile_elems + vn[:, None] * BM + vm[None, :]
            ).to(tl.float32)
            scale = al.extract_slice(scales, [g, 0], [1, BM], [1, 1])
            acc = tl.fma(partial, scale, acc)
        tl.store(
            Output + m[:, None] * N_DIM + col + vn[None, :],
            acc.T,
            m[:, None] < B,
        )


@triton.jit
def _mix_cube_stage(
    X,
    Y,
    P,
    B,
    X_STRIDE_H,
    H: tl.constexpr,
    K_DIM: tl.constexpr,
    N_DIM: tl.constexpr,
    X_STRIDE_B: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DB_L0C: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    ntiles_n: tl.constexpr = N_DIM // BN
    ntiles_m = tl.cdiv(B, BM)
    tiles_per_h = ntiles_m * ntiles_n
    tiles = H * tiles_per_h
    tile_elems: tl.constexpr = BM * BN
    bank_elems: tl.constexpr = _GROUPS_PER_CHUNK * tile_elems
    l1_chunks: tl.constexpr = K_DIM // _L1_CHUNK_K
    y_stride_h: tl.constexpr = N_DIM * K_DIM
    a_dim: tl.constexpr = BN if TRANSPOSED else BM
    b_dim: tl.constexpr = BM if TRANSPOSED else BN
    a_bytes: tl.constexpr = a_dim * _L1_CHUNK_K
    b_bytes: tl.constexpr = b_dim * _L1_CHUNK_K
    bank_bytes: tl.constexpr = a_bytes + b_bytes
    tl.static_assert(2 * bank_bytes <= 512 * 1024)
    a_l1_0: tl.constexpr = 0
    b_l1_0: tl.constexpr = a_bytes
    p_core = P + pid.to(tl.int64) * 2 * bank_elems
    for tile in range(pid, tiles, CORES):
        h = (tile // tiles_per_h).to(tl.int64)
        x_head_off = h * X_STRIDE_H.to(tl.int64)
        y_head_off = h * y_stride_h
        rem = tile % tiles_per_h
        row = (rem // ntiles_n) * BM
        col = (rem % ntiles_n) * BN
        actual_rows = tl.minimum(B - row, BM)
        _copy_chunk_to_l1(
            X,
            Y,
            a_l1_0,
            b_l1_0,
            x_head_off,
            y_head_off,
            row,
            col,
            actual_rows,
            0,
            X_STRIDE_B,
            K_DIM,
            BM,
            BN,
            TRANSPOSED,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        for pair in range(l1_chunks // 2):
            for bank in tl.static_range(2):
                ch = pair * 2 + bank
                if ch + 1 < l1_chunks:
                    if ch >= 1:
                        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1 - bank)
                    _copy_chunk_to_l1(
                        X,
                        Y,
                        (1 - bank) * bank_bytes,
                        (1 - bank) * bank_bytes + a_bytes,
                        x_head_off,
                        y_head_off,
                        row,
                        col,
                        actual_rows,
                        ch + 1,
                        X_STRIDE_B,
                        K_DIM,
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
                _cube_mmad_chunk4(
                    bank * bank_bytes,
                    bank * bank_bytes + a_bytes,
                    p_bank,
                    a_dim,
                    b_dim,
                    DB_L0C,
                )
                tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank)
                al.sync_block_set(
                    "cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                )
        if l1_chunks % 2 == 1:
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
            al.sync_block_wait("vector", "cube", 2, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
            _cube_mmad_chunk4(
                a_l1_0,
                b_l1_0,
                p_core,
                a_dim,
                b_dim,
                DB_L0C,
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
            al.sync_block_set("cube", "vector", 0, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
        if l1_chunks >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)
    for bank in tl.static_range(2):
        al.sync_block_wait(
            "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
        )


@triton.jit
def _accum_transposed_chunk_1acc(
    p_core,
    scales,
    acc,
    sub,
    bank: tl.constexpr,
    g_base,
    vn,
    vm,
    BM: tl.constexpr,
    vn_size: tl.constexpr,
    tile_elems: tl.constexpr,
    bank_elems: tl.constexpr,
):
    al.sync_block_wait("cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
    p_bank = p_core + bank * bank_elems + sub * vn_size * BM
    # Manually double-buffer UB loads because multibuffer=True also duplicates
    # Cube L1/L0 buffers in Mix-CV kernels.
    p_cur = tl.load(p_bank + vn[:, None] * BM + vm[None, :])
    for ks in tl.static_range(3):
        p_nxt = tl.load(p_bank + (ks + 1) * tile_elems + vn[:, None] * BM + vm[None, :])
        scale = al.extract_slice(scales, [g_base + ks, 0], [1, BM], [1, 1])
        acc = tl.fma(p_cur.to(tl.float32), scale, acc)
        p_cur = p_nxt
    scale = al.extract_slice(scales, [g_base + 3, 0], [1, BM], [1, 1])
    acc = tl.fma(p_cur.to(tl.float32), scale, acc)
    al.sync_block_set("vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
    return acc


@triton.jit
def _accum_transposed_chunk_2acc(
    p_core,
    scales,
    acc0,
    acc1,
    sub,
    bank: tl.constexpr,
    g_base,
    vn_h,
    vm,
    BM: tl.constexpr,
    vn_size: tl.constexpr,
    vn_half: tl.constexpr,
    tile_elems: tl.constexpr,
    bank_elems: tl.constexpr,
):
    al.sync_block_wait("cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
    p_bank = p_core + bank * bank_elems + sub * vn_size * BM
    p0 = tl.load(p_bank + vn_h[:, None] * BM + vm[None, :])
    for ks in tl.static_range(_GROUPS_PER_CHUNK):
        ptr = p_bank + ks * tile_elems
        p1 = tl.load(ptr + (vn_half + vn_h[:, None]) * BM + vm[None, :])
        scale = al.extract_slice(scales, [g_base + ks, 0], [1, BM], [1, 1])
        acc0 = tl.fma(p0.to(tl.float32), scale, acc0)
        if ks + 1 < _GROUPS_PER_CHUNK:
            p0 = tl.load(ptr + tile_elems + vn_h[:, None] * BM + vm[None, :])
        acc1 = tl.fma(p1.to(tl.float32), scale, acc1)
    al.sync_block_set("vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
    return acc0, acc1


@triton.jit
def _mix_vec_transposed(
    XS,
    YS,
    P,
    Output,
    B,
    H: tl.constexpr,
    K_DIM: tl.constexpr,
    N_DIM: tl.constexpr,
    K_GROUPS_PAD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TWO_ACC: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    sub = al.sub_vec_id().to(tl.int32)
    ntiles_n: tl.constexpr = N_DIM // BN
    ntiles_m = tl.cdiv(B, BM)
    tiles_per_h = ntiles_m * ntiles_n
    tiles = H * tiles_per_h
    tile_elems: tl.constexpr = BN * BM
    bank_elems: tl.constexpr = _GROUPS_PER_CHUNK * tile_elems
    k_groups: tl.constexpr = K_DIM // _SCALE_GROUP
    l1_chunks: tl.constexpr = K_DIM // _L1_CHUNK_K
    vn_size: tl.constexpr = BN // 2
    sxs_b: tl.constexpr = H * k_groups
    sxs_h: tl.constexpr = k_groups
    sys_h: tl.constexpr = (N_DIM // _SCALE_GROUP) * k_groups
    for bank in tl.static_range(2):
        al.sync_block_set(
            "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
        )
    vm = tl.arange(0, BM)
    vk = tl.arange(0, K_GROUPS_PAD)
    p_core = P + pid.to(tl.int64) * 2 * bank_elems
    for tile in range(pid, tiles, CORES):
        h = (tile // tiles_per_h).to(tl.int64)
        rem = tile % tiles_per_h
        row = (rem // ntiles_n) * BM
        col = (rem % ntiles_n) * BN + sub * vn_size
        m = row.to(tl.int64) + vm.to(tl.int64)
        if K_GROUPS_PAD == k_groups:
            sx = tl.load(
                XS + m[:, None] * sxs_b + h * sxs_h + vk[None, :].to(tl.int64),
                m[:, None] < B,
                other=0.0,
            ).to(tl.float32)
            sy = tl.load(
                YS
                + h * sys_h
                + (col // _SCALE_GROUP).to(tl.int64) * k_groups
                + vk.to(tl.int64)
            ).to(tl.float32)
        else:
            # Pad non-power-of-two K_GROUPS (e.g. 56 for R=7168) to a power-of-two
            # UB tile so all tile scales stay preloaded without per-chunk GM loads.
            sx = tl.load(
                XS + m[:, None] * sxs_b + h * sxs_h + vk[None, :].to(tl.int64),
                (m[:, None] < B) & (vk[None, :] < k_groups),
                other=0.0,
            ).to(tl.float32)
            sy = tl.load(
                YS
                + h * sys_h
                + (col // _SCALE_GROUP).to(tl.int64) * k_groups
                + vk.to(tl.int64),
                vk < k_groups,
                other=0.0,
            ).to(tl.float32)
        scales = (sx * sy[None, :]).T
        if not TWO_ACC:
            vn = tl.arange(0, vn_size)
            acc = tl.zeros((vn_size, BM), tl.float32)
            for pair in range(l1_chunks // 2):
                for bank in tl.static_range(2):
                    acc = _accum_transposed_chunk_1acc(
                        p_core,
                        scales,
                        acc,
                        sub,
                        bank,
                        (pair * 2 + bank) * _GROUPS_PER_CHUNK,
                        vn,
                        vm,
                        BM,
                        vn_size,
                        tile_elems,
                        bank_elems,
                    )
            if l1_chunks % 2 == 1:
                acc = _accum_transposed_chunk_1acc(
                    p_core,
                    scales,
                    acc,
                    sub,
                    0,
                    (l1_chunks - 1) * _GROUPS_PER_CHUNK,
                    vn,
                    vm,
                    BM,
                    vn_size,
                    tile_elems,
                    bank_elems,
                )
            tl.store(
                Output + (m[:, None] * H + h) * N_DIM + col + vn[None, :],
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
            for pair in range(l1_chunks // 2):
                for bank in tl.static_range(2):
                    acc0, acc1 = _accum_transposed_chunk_2acc(
                        p_core,
                        scales,
                        acc0,
                        acc1,
                        sub,
                        bank,
                        (pair * 2 + bank) * _GROUPS_PER_CHUNK,
                        vn_h,
                        vm,
                        BM,
                        vn_size,
                        vn_half,
                        tile_elems,
                        bank_elems,
                    )
            if l1_chunks % 2 == 1:
                acc0, acc1 = _accum_transposed_chunk_2acc(
                    p_core,
                    scales,
                    acc0,
                    acc1,
                    sub,
                    0,
                    (l1_chunks - 1) * _GROUPS_PER_CHUNK,
                    vn_h,
                    vm,
                    BM,
                    vn_size,
                    vn_half,
                    tile_elems,
                    bank_elems,
                )
            out_base = Output + (m[:, None] * H + h) * N_DIM + col
            tl.store(out_base + vn_h[None, :], acc0.T, m[:, None] < B)
            tl.store(out_base + vn_half + vn_h[None, :], acc1.T, m[:, None] < B)


@triton.jit
def _mix_vec_direct(
    XS,
    YS,
    P,
    Output,
    B,
    K_DIM: tl.constexpr,
    N_DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    sub = al.sub_vec_id().to(tl.int32)
    ntiles_n: tl.constexpr = N_DIM // BN
    tiles = tl.cdiv(B, BM) * ntiles_n
    tile_elems: tl.constexpr = BM * BN
    bank_elems: tl.constexpr = _GROUPS_PER_CHUNK * tile_elems
    k_groups: tl.constexpr = K_DIM // _SCALE_GROUP
    l1_chunks: tl.constexpr = K_DIM // _L1_CHUNK_K
    vr_size: tl.constexpr = BM // 2
    for bank in tl.static_range(2):
        al.sync_block_set(
            "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
        )
    vm = tl.arange(0, vr_size)
    vn = tl.arange(0, _SCALE_GROUP)
    vk = tl.arange(0, k_groups)
    p_core = P + pid.to(tl.int64) * 2 * bank_elems
    for tile in range(pid, tiles, CORES):
        row = (tile // ntiles_n) * BM + sub * vr_size
        col = (tile % ntiles_n) * BN
        m = row.to(tl.int64) + vm.to(tl.int64)
        sx = tl.load(
            XS + m[:, None] * k_groups + vk[None, :].to(tl.int64),
            m[:, None] < B,
            other=0.0,
        ).to(tl.float32)
        sy0 = tl.load(
            YS + (col // _SCALE_GROUP).to(tl.int64) * k_groups + vk.to(tl.int64)
        ).to(tl.float32)
        sy1 = tl.load(
            YS + (col // _SCALE_GROUP + 1).to(tl.int64) * k_groups + vk.to(tl.int64)
        ).to(tl.float32)
        scales0 = (sx * sy0[None, :]).T
        scales1 = (sx * sy1[None, :]).T
        acc0 = tl.zeros((vr_size, _SCALE_GROUP), tl.float32)
        acc1 = tl.zeros((vr_size, _SCALE_GROUP), tl.float32)
        for pair in range(l1_chunks // 2):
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
        tl.store(Output + m[:, None] * N_DIM + col + vn[None, :], acc0, m[:, None] < B)
        tl.store(
            Output + m[:, None] * N_DIM + col + _SCALE_GROUP + vn[None, :],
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
    X_STRIDE_H,
    H: tl.constexpr,
    K_DIM: tl.constexpr,
    N_DIM: tl.constexpr,
    X_STRIDE_B: tl.constexpr,
    K_GROUPS_PAD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DB_L0C: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    TWO_ACC: tl.constexpr,
    CORES: tl.constexpr,
):
    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(X, P)
        _mix_cube_stage(
            X,
            Y,
            P,
            B,
            X_STRIDE_H,
            H,
            K_DIM,
            N_DIM,
            X_STRIDE_B,
            BM,
            BN,
            DB_L0C,
            TRANSPOSED,
            CORES,
        )
    with al.scope(core_mode="vector"):
        if TRANSPOSED:
            _mix_vec_transposed(
                XS,
                YS,
                P,
                Output,
                B,
                H,
                K_DIM,
                N_DIM,
                K_GROUPS_PAD,
                BM,
                BN,
                TWO_ACC,
                CORES,
            )
        else:
            _mix_vec_direct(XS, YS, P, Output, B, K_DIM, N_DIM, BM, BN, CORES)


def _select_tile_schedule(
    batch: int, heads: int, k_dim: int, n_dim: int
) -> tuple[str, int, int, bool]:
    """Select the single-wave or steady-state native Cube-Vector schedule."""
    if (heads, k_dim, n_dim) == (1, 4096, 1024):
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

    bn = 256 if n_dim % 256 == 0 else 128
    if batch <= 16:
        bm = 16
    elif batch <= 32:
        bm = 32
    else:
        bm = 64
    return "transposed", bm, bn, (bn == 256 and bm >= 64)


def grouped_int8_einsum(x, xs, y, ys, output):
    """Run native Ascend Cube-Vector K128 INT8 einsum with exact FP32 scaling."""
    batch, heads, k_dim = x.shape
    n_dim = y.shape[1]
    k_groups = k_dim // 128
    k_groups_pad = triton.next_power_of_2(k_groups)
    mode, bm, bn, two_acc = _select_tile_schedule(batch, heads, k_dim, n_dim)
    num_cube_cores, num_vector_cores = get_device_core_counts(x.device)
    tiles = heads * triton.cdiv(batch, bm) * (n_dim // bn)
    cube_cores = min(num_cube_cores, tiles)

    if mode == "split":
        # Small H=1 batches avoid Mix-CV cross-core sync latency by splitting
        # into a pure AIC pass followed by a multibuffered AIV FP32 reduction.
        partial = torch.empty(
            (tiles * k_groups * bm * bn,), dtype=torch.int32, device=x.device
        )
        vec_cores = min(num_vector_cores, tiles * 2)
        _split_cube_kernel[(cube_cores,)](
            x,
            y,
            partial,
            batch,
            K_DIM=k_dim,
            N_DIM=n_dim,
            BM=bm,
            BN=bn,
            CORES=cube_cores,
            enable_auto_bind_sub_block=False,
            disable_auto_inject_block_sync=True,
            disable_auto_cv_work_space_manage=True,
            enable_legacy_insert_load_store_for_mix_cv=True,
            multibuffer=False,
            **DISABLE_AUTO_BLOCKIFY,
        )
        _split_vec_kernel[(vec_cores,)](
            xs,
            ys,
            partial,
            output,
            batch,
            K_DIM=k_dim,
            N_DIM=n_dim,
            BM=bm,
            BN=bn,
            AIV_CORES=vec_cores,
            multibuffer=True,
            **DISABLE_AUTO_BLOCKIFY,
        )
        return

    # ND2NZ takes a 16-bit source row stride; repack [B, H, R] into [H, B, R]
    # only when multiple rows per head exceed the 65535-element stride limit.
    if heads > 1 and batch > 1 and heads * k_dim > _ND2NZ_MAX_STRIDE:
        x_in = pack_int8_x(
            x,
            block_b=min(16, triton.next_power_of_2(batch)),
            block_r=1024 if k_dim % 1024 == 0 else 512,
            num_stages=2,
        )
    else:
        x_in = x
    x_stride_b = k_dim if batch == 1 else x_in.stride(0)
    x_stride_h = x_in.stride(1)

    db_l0c = bm * bn <= _L0C_DB_MAX_ELEMS
    partial = torch.empty(
        (cube_cores * 2 * _HOST_GROUPS_PER_CHUNK * bm * bn,),
        dtype=torch.int32,
        device=x.device,
    )
    _mix_cv_kernel[(cube_cores,)](
        x_in,
        xs,
        y,
        ys,
        partial,
        output,
        batch,
        x_stride_h,
        H=heads,
        K_DIM=k_dim,
        N_DIM=n_dim,
        X_STRIDE_B=x_stride_b,
        K_GROUPS_PAD=k_groups_pad,
        BM=bm,
        BN=bn,
        DB_L0C=db_l0c,
        TRANSPOSED=(mode == "transposed"),
        TWO_ACC=two_acc,
        CORES=cube_cores,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
        disable_auto_cv_work_space_manage=True,
        enable_legacy_insert_load_store_for_mix_cv=True,
        multibuffer=False,
        **DISABLE_AUTO_BLOCKIFY,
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
    """Compute block-scaled INT8 or floating einsum with FP32 accumulation.

    INT8 inputs use K128 block scales and optional per-call activation packing.
    Floating inputs use the local BF16/FP16/FP32 compatibility kernel.
    """
    logger.debug("GEMS_ASCEND INT8_EINSUM")
    if x.device.type != "npu":
        raise NotImplementedError("the Ascend int8_einsum path requires NPU inputs")
    if equation != "bhr,hdr->bhd":
        raise ValueError("int8_einsum only supports 'bhr,hdr->bhd'")
    if x.ndim != 3 or y.ndim != 3:
        raise ValueError("int8_einsum inputs must have three dimensions")
    b, h, r = x.shape
    if y.shape[0] != h or y.shape[2] != r or x.device != y.device:
        raise ValueError("int8_einsum input shape or device mismatch")
    if x.dtype != y.dtype:
        raise TypeError("int8_einsum inputs must have matching dtypes")
    if len(block_size) != 2 or any(type(v) is not int or v <= 0 for v in block_size):
        raise ValueError("block_size must contain block_n and block_k")
    floating_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if output_dtype not in floating_dtypes:
        raise TypeError("unsupported output dtype")
    if x.layout != torch.strided or y.layout != torch.strided:
        raise ValueError("int8_einsum inputs must use strided layouts")
    if x.requires_grad or y.requires_grad:
        raise NotImplementedError("int8_einsum does not support autograd")

    d = y.shape[1]
    is_int8 = x.dtype == torch.int8
    sn, sk = block_size
    if is_int8:
        if xs is None or ys is None:
            raise ValueError("INT8 int8_einsum requires both scale tensors")
        if sn < 16 or sn & (sn - 1) or sk != 128:
            raise NotImplementedError(
                "requires power-of-two block_n >= 16 and block_k=128"
            )
        if xs.shape != (b, h, triton.cdiv(r, sk)) or ys.shape != (
            h,
            triton.cdiv(d, sn),
            triton.cdiv(r, sk),
        ):
            raise ValueError("incorrect int8_einsum scale shape")
        if any(t.device != x.device or t.layout != torch.strided for t in (xs, ys)):
            raise ValueError(
                "scale tensors must have strided layouts on the input device"
            )
        if any(t.dtype not in floating_dtypes for t in (xs, ys)):
            raise TypeError("scales must be float32, bfloat16 or float16")
        if xs.requires_grad or ys.requires_grad:
            raise NotImplementedError("int8_einsum does not support autograd")
    elif x.dtype not in floating_dtypes:
        raise TypeError("unsupported int8_einsum input dtype")
    elif xs is not None or ys is not None:
        raise ValueError(
            "floating int8_einsum inputs must not have quantization scales"
        )

    out = torch.empty((b, h, d), device=x.device, dtype=output_dtype)
    if out.numel() == 0:
        return out
    with torch_device_fn.device(x.device):
        if r == 0:
            out.zero_()
            return out
        if (
            is_int8
            and output_dtype == torch.bfloat16
            and sn == 128
            and 512 <= r <= 16384
            and r % 512 == 0
            and 128 <= d <= 65535
            and d % 128 == 0
            and x.is_contiguous()
            and y.is_contiguous()
            and xs.dtype == ys.dtype == torch.float32
            and xs.is_contiguous()
            and ys.is_contiguous()
            and x.data_ptr() % 32 == y.data_ptr() % 32 == 0
            and cube_raw_ops_available()
        ):
            grouped_int8_einsum(x, xs, y, ys, out)
            return out
        bm = (
            # The generic strided path needs two FP32 tiles plus conversion
            # scratch. 128 rows can exceed the 192 KiB UB on CANN 9.2.1.
            max(16, min(64, triton.next_power_of_2(b)))
            if is_int8
            else (16 if b < 32 else 32)
        )
        bn = min(sn, 128) if is_int8 else 128
        nn = triton.cdiv(d, bn)
        if nn * h > 32768:
            raise NotImplementedError("too many head/column tiles for an Ascend launch")
        # Packing amortizes for wide row strides once at least 16 rows are used.
        if is_int8 and b >= 16 and x.stride(0) >= 65536 and x.stride(2) == 1:
            x = pack_int8_x(x)
        chunk_b = (32768 // (nn * h)) * bm
        for start in range(0, b, chunk_b):
            end = min(start + chunk_b, b)
            xc = x[start:end]
            oc = out[start:end]
            grid = (triton.cdiv(end - start, bm) * nn, h)
            if is_int8:
                xsc = xs[start:end]
                aligned = (end - start) % bm == 0 and d % bn == 0 and r % 128 == 0
                _ascend_block_int8_einsum_kernel[grid](
                    xc,
                    xsc,
                    y,
                    ys,
                    oc,
                    end - start,
                    h,
                    r,
                    d,
                    xc.stride(),
                    xsc.stride(),
                    y.stride(),
                    ys.stride(),
                    sn,
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    ALIGNED=aligned,
                    num_warps=4,
                    num_stages=2 if aligned else 1,
                    **DISABLE_AUTO_BLOCKIFY,
                )
            else:
                _ascend_float_einsum_kernel[grid](
                    xc,
                    y,
                    oc,
                    end - start,
                    h,
                    r,
                    d,
                    xc.stride(),
                    y.stride(),
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    num_stages=1,
                    **DISABLE_AUTO_BLOCKIFY,
                )
    return out
