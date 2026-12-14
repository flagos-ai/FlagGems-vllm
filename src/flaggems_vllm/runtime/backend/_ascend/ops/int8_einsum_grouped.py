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
from triton.experimental.tle.language.dsa.ascend.custom_ops import QUANT_MODE_NO_QUANT

from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts

# CommonIR tile.Pipe IDs for L1 reads and GM-to-L1 transfers.
TILE_PIPE_MTE1 = tl.constexpr(2)
TILE_PIPE_MTE2 = tl.constexpr(3)

_SCALE_GROUP = tl.constexpr(128)
_L1_CHUNK_K = tl.constexpr(512)
_GROUPS_PER_CHUNK = tl.constexpr(4)
_K_BLOCKS = tl.constexpr(16)

_HOST_GROUPS_PER_CHUNK = 4
_L0C_DB_MAX_ELEMS = 16384
_ND2NZ_MAX_STRIDE = 65535


@triton.jit
def _pack_x_grouped_kernel(
    Source,
    Target,
    NB,
    TOTAL_B,
    H: tl.constexpr,
    R: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ALIGNED_B: tl.constexpr,
):
    """Repack contiguous [B, H, R] activations into [H, B, R] for 16-bit ND2NZ strides."""
    pid = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    nr: tl.constexpr = R // BLOCK_R
    b = (pid // nr).to(tl.int64) * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    r = (pid % nr).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    src = Source + (b[:, None] * H + h) * R + r[None, :]
    dst = Target + (h * TOTAL_B.to(tl.int64) + b[:, None]) * R + r[None, :]
    if ALIGNED_B:
        tl.store(dst, tl.load(src))
    else:
        mask = b[:, None] < NB
        tl.store(dst, tl.load(src, mask, other=0), mask)


def _pack_x_for_nd2nz(x: torch.Tensor) -> torch.Tensor:
    """Pack [B, H, R] into contiguous-per-head [H, B, R] returned as a BHR view."""
    b, h, r = x.shape
    storage = torch.empty((h, b, r), dtype=x.dtype, device=x.device)
    block_r = 1024 if r % 1024 == 0 else 512
    nr = r // block_r
    block_b = min(16, triton.next_power_of_2(b))
    chunk_b = max(block_b, (32768 // (h * nr)) * block_b)
    for start in range(0, b, chunk_b):
        end = min(start + chunk_b, b)
        nb = end - start
        _pack_x_grouped_kernel[(triton.cdiv(nb, block_b) * nr, h)](
            x[start:end],
            storage[:, start:end, :],
            nb,
            b,
            h,
            r,
            block_b,
            block_r,
            nb % block_b == 0,
            num_warps=4,
            num_stages=2,
        )
    return storage.permute(1, 0, 2)


@triton.jit
def _copy_chunk_to_l1(
    X,
    Y,
    a_l1,
    b_l1,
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
        a_tensor = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            ya,
            1,
            BN,
            _L1_CHUNK_K,
            0,
            K_DIM,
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
            X_STRIDE_B,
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
            X_STRIDE_B,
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
            K_DIM,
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
):
    tile_elems: tl.constexpr = M * N
    for ks in tl.static_range(0, _GROUPS_PER_CHUNK):
        a = tle.dsa.subview(a_l1, [ks * 4, 0, 0, 0], [4, M // 16, 16, 32], [1, 1, 1, 1])
        b = tle.dsa.subview(b_l1, [ks * 4, 0, 0, 0], [4, N // 16, 16, 32], [1, 1, 1, 1])
        if DB_L0C and ks % 2:
            acc = c_l0_1
        else:
            acc = c_l0_0
        result = tle.dsa.ascend.mmad_l1(
            tle.dsa.to_tensor(a, writable=False),
            tle.dsa.to_tensor(b, writable=False),
            tle.dsa.to_tensor(acc, writable=True),
            init=True,
            transpose_b=True,
            keep_l0c=True,
        )
        tle.dsa.to_buffer(result, bind_buffer=acc)
        c_fix = tl.reshape(tle.dsa.to_tensor(acc, writable=False), (N // 16, M, 16))
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            p_ptr + ks * tile_elems,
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
    with al.scope(core_mode="cube"):
        a_l1_0 = tle.dsa.alloc(
            [_K_BLOCKS, BN // 16, 16, 32], tl.int8, tle.dsa.ascend.L1
        )
        a_l1_1 = tle.dsa.alloc(
            [_K_BLOCKS, BN // 16, 16, 32], tl.int8, tle.dsa.ascend.L1
        )
        b_l1_0 = tle.dsa.alloc(
            [_K_BLOCKS, BM // 16, 16, 32], tl.int8, tle.dsa.ascend.L1
        )
        b_l1_1 = tle.dsa.alloc(
            [_K_BLOCKS, BM // 16, 16, 32], tl.int8, tle.dsa.ascend.L1
        )
        c_l0_0 = tle.dsa.alloc(
            [BM // 16, BN // 16, 16, 16], tl.int32, tle.dsa.ascend.L0C
        )
        c_l0_1 = tle.dsa.alloc(
            [BM // 16, BN // 16, 16, 16], tl.int32, tle.dsa.ascend.L0C
        )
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
                        if 1 - bank == 0:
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
                                ch + 1,
                                K_DIM,
                                K_DIM,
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
    a_l1_0 = tle.dsa.alloc([_K_BLOCKS, a_dim // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    a_l1_1 = tle.dsa.alloc([_K_BLOCKS, a_dim // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1_0 = tle.dsa.alloc([_K_BLOCKS, b_dim // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1_1 = tle.dsa.alloc([_K_BLOCKS, b_dim // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0_0 = tle.dsa.alloc(
        [b_dim // 16, a_dim // 16, 16, 16], tl.int32, tle.dsa.ascend.L0C
    )
    if DB_L0C:
        c_l0_1 = tle.dsa.alloc(
            [b_dim // 16, a_dim // 16, 16, 16], tl.int32, tle.dsa.ascend.L0C
        )
    else:
        c_l0_1 = c_l0_0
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
                    if 1 - bank == 0:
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
                            ch + 1,
                            X_STRIDE_B,
                            K_DIM,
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
                c_l0_0,
                c_l0_1,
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
            if l1_chunks % 2 == 1:
                al.sync_block_wait(
                    "cube", "vector", 0, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                )
                p_bank = p_core + sub * vn_size * BM
                g_base = (l1_chunks - 1) * _GROUPS_PER_CHUNK
                p_cur = tl.load(p_bank + vn[:, None] * BM + vm[None, :])
                for ks in tl.static_range(3):
                    p_nxt = tl.load(
                        p_bank + (ks + 1) * tile_elems + vn[:, None] * BM + vm[None, :]
                    )
                    scale = al.extract_slice(scales, [g_base + ks, 0], [1, BM], [1, 1])
                    acc = tl.fma(p_cur.to(tl.float32), scale, acc)
                    p_cur = p_nxt
                scale = al.extract_slice(scales, [g_base + 3, 0], [1, BM], [1, 1])
                acc = tl.fma(p_cur.to(tl.float32), scale, acc)
                al.sync_block_set(
                    "vector", "cube", 2, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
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
            if l1_chunks % 2 == 1:
                al.sync_block_wait(
                    "cube", "vector", 0, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                )
                p_bank = p_core + sub * vn_size * BM
                g_base = (l1_chunks - 1) * _GROUPS_PER_CHUNK
                p0 = tl.load(p_bank + vn_h[:, None] * BM + vm[None, :])
                for ks in tl.static_range(_GROUPS_PER_CHUNK):
                    ptr = p_bank + ks * tile_elems
                    p1 = tl.load(ptr + (vn_half + vn_h[:, None]) * BM + vm[None, :])
                    scale = al.extract_slice(scales, [g_base + ks, 0], [1, BM], [1, 1])
                    acc0 = tl.fma(p0.to(tl.float32), scale, acc0)
                    if ks + 1 < _GROUPS_PER_CHUNK:
                        p0 = tl.load(
                            ptr + tile_elems + vn_h[:, None] * BM + vm[None, :]
                        )
                    acc1 = tl.fma(p1.to(tl.float32), scale, acc1)
                al.sync_block_set(
                    "vector", "cube", 2, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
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
            enable_legacy_insert_load_store_for_mix_cv=True,
            multibuffer=False,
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
        )
        return

    # ND2NZ takes a 16-bit source row stride; repack [B, H, R] into [H, B, R]
    # only when multiple rows per head exceed the 65535-element stride limit.
    if heads > 1 and batch > 1 and heads * k_dim > _ND2NZ_MAX_STRIDE:
        x_in = _pack_x_for_nd2nz(x)
        x_stride_b = k_dim
        x_stride_h = batch * k_dim
    else:
        x_in = x
        x_stride_b = k_dim if batch == 1 else heads * k_dim
        x_stride_h = k_dim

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
        enable_legacy_insert_load_store_for_mix_cv=True,
        multibuffer=False,
    )
