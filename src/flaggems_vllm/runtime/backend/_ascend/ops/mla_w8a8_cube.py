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

import triton
import triton.experimental.tle as tle
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import (
    TILE_PIPE_FIX,
    TILE_PIPE_M,
    TILE_PIPE_MTE1,
    TILE_PIPE_MTE2,
    cube_fixpipe_f32_noquant,
    cube_fixpipe_s32_deqf16,
    cube_fixpipe_s32_noquant,
    cube_mmad_l1_bf16,
    cube_mmad_l1_s8,
    cube_nd2nz_bf16,
    cube_nd2nz_s8,
)
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import (  # noqa: F401
    DEQ_BITS_FP16,
    DEQ_INV_SCALE_FP16,
    DEQ_SCALE_FP16,
)
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import (  # noqa: F401
    HAS_DENSE_MLA_OPS as HAS_PAGED_INT8_OPS,
)
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import (  # noqa: F401
    QUANT_MODE_DEQF16,
    QUANT_MODE_NO_QUANT,
    _quantize_s8_rint,
    _quantize_s8_rint_f16,
)


@triton.jit
def _cube_load_q_to_l1(
    Q,
    QR,
    q_l1_off,
    qr_l1_off,
    b,
    head,
    H: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    BAND: tl.constexpr,
):
    if S == 2 and BAND < H:
        q_row0 = b.to(tl.int64) * 2 * H + head
        q_row1 = q_row0 + H
        cube_nd2nz_s8(Q + q_row0 * 512, q_l1_off, BAND, 512, 512, M)
        cube_nd2nz_s8(Q + q_row1 * 512, q_l1_off + BAND * 32, BAND, 512, 512, M)
        cube_nd2nz_bf16(QR + q_row0 * 64, qr_l1_off, BAND, 64, 64, M)
        cube_nd2nz_bf16(QR + q_row1 * 64, qr_l1_off + BAND * 32, BAND, 64, 64, M)
    else:
        q_row = b.to(tl.int64) * S * H + head
        cube_nd2nz_s8(Q + q_row * 512, q_l1_off, M, 512, 512, M)
        cube_nd2nz_bf16(QR + q_row * 64, qr_l1_off, M, 64, 64, M)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3)


@triton.jit
def _cube_copy_k_chunk(
    K,
    Table,
    kc_l1_off,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    PAGES_PER_GRP: tl.constexpr = 6,
):
    p0 = ch * 2
    p_idx0 = tl.minimum(group * PAGES_PER_GRP + p0, pages - 1)
    p_idx1 = tl.minimum(group * PAGES_PER_GRP + p0 + 1, pages - 1)
    pg0 = tl.load(Table + tab_base + p_idx0).to(tl.int64)
    pg1 = tl.load(Table + tab_base + p_idx1).to(tl.int64)
    if pg1 == pg0 + 1:
        cube_nd2nz_s8(K + pg0 * (64 * 512), kc_l1_off, 128, 512, 512, 128)
    else:
        cube_nd2nz_s8(K + pg0 * (64 * 512), kc_l1_off, 64, 512, 512, 128)
        cube_nd2nz_s8(K + pg1 * (64 * 512), kc_l1_off + 64 * 32, 64, 512, 512, 128)


@triton.jit
def _cube_copy_kr_chunk(
    KR,
    Table,
    krc_l1_off,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    PAGES_PER_GRP: tl.constexpr = 6,
):
    p0 = ch * 2
    p_idx0 = tl.minimum(group * PAGES_PER_GRP + p0, pages - 1)
    p_idx1 = tl.minimum(group * PAGES_PER_GRP + p0 + 1, pages - 1)
    pg0 = tl.load(Table + tab_base + p_idx0).to(tl.int64)
    pg1 = tl.load(Table + tab_base + p_idx1).to(tl.int64)
    if pg1 == pg0 + 1:
        cube_nd2nz_bf16(KR + pg0 * (64 * 64), krc_l1_off, 128, 64, 64, 128)
    else:
        cube_nd2nz_bf16(KR + pg0 * (64 * 64), krc_l1_off, 64, 64, 64, 128)
        cube_nd2nz_bf16(KR + pg1 * (64 * 64), krc_l1_off + 64 * 32, 64, 64, 64, 128)


@triton.jit
def _cube_qk_s8_tile(
    q_l1_off,
    kc_l1_off,
    c_l0_off,
    C_dst,
    step_start: tl.constexpr,
    C_EV: tl.constexpr,
    WAIT_FIX: tl.constexpr,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
):
    if WAIT_FIX:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, C_EV)
    cube_mmad_l1_s8(c_l0_off, q_l1_off, kc_l1_off, M, 512, 128, 1, 1, step_start, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, C_EV)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, C_EV)
    dst_stride: tl.constexpr = 128 if PLANAR_CR else 384
    cube_fixpipe_s32_noquant(C_dst, c_l0_off, 128, M, M, dst_stride)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, C_EV)


@triton.jit
def _cube_rope_bf16_tile(
    qr_l1_off,
    krc_l1_off,
    r_l0_off,
    R_dst,
    K,
    Table,
    next_kc_l1_off,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    r_step: tl.constexpr,
    R_EV: tl.constexpr,
    WAIT_FIX: tl.constexpr,
    DRAIN_END: tl.constexpr,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
    DO_REFILL_NEXT_K: tl.constexpr,
    REFILL_NEXT_K,
):
    if DO_REFILL_NEXT_K:
        if REFILL_NEXT_K:
            _cube_copy_k_chunk(K, Table, next_kc_l1_off, tab_base, group + 1, pages, ch)
    if WAIT_FIX:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, R_EV)
    cube_mmad_l1_bf16(
        r_l0_off,
        qr_l1_off,
        krc_l1_off,
        M,
        64,
        128,
        1,
        1,
        r_step,
        1 if DRAIN_END else 0,
    )
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, R_EV)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, R_EV)
    dst_stride: tl.constexpr = 128 if PLANAR_CR else 384
    cube_fixpipe_f32_noquant(R_dst, r_l0_off, 128, M, M, dst_stride)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, R_EV)


@triton.jit
def _cube_qk_rope_window(
    q_l1_off,
    qr_l1_off,
    k_l1_base,
    next_k_l1_base,
    tmp_l1_base,
    K,
    KR,
    Table,
    C,
    R,
    tab_base,
    c_base,
    group,
    pages,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
    K_PRELOADED: tl.constexpr,
    REFILL_NEXT_K,
):
    DB_L0C: tl.constexpr = M <= 64
    TILE_L0C_BYTES: tl.constexpr = 512 * M
    tl.static_assert(tmp_l1_base + 3 * 16384 <= 512 * 1024)

    if not K_PRELOADED:
        _cube_copy_k_chunk(K, Table, k_l1_base, tab_base, group, pages, 0)
    _cube_copy_kr_chunk(KR, Table, tmp_l1_base, tab_base, group, pages, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    for ch in tl.static_range(0, 3):
        if ch == 0:
            if not K_PRELOADED:
                _cube_copy_k_chunk(
                    K, Table, k_l1_base + 65536, tab_base, group, pages, 1
                )
            _cube_copy_kr_chunk(
                KR, Table, tmp_l1_base + 16384, tab_base, group, pages, 1
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1)
        elif ch == 1:
            if not K_PRELOADED:
                _cube_copy_k_chunk(
                    K, Table, k_l1_base + 2 * 65536, tab_base, group, pages, 2
                )
            _cube_copy_kr_chunk(
                KR, Table, tmp_l1_base + 2 * 16384, tab_base, group, pages, 2
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 2)

        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, ch)
        ch_off = (ch * (M * 128)) if PLANAR_CR else (ch * 128)
        _cube_qk_s8_tile(
            q_l1_off,
            k_l1_base + ch * 65536,
            ((ch & 1) if DB_L0C else 0) * TILE_L0C_BYTES,
            C + c_base + ch_off,
            ch * 3,
            (ch & 1) if DB_L0C else 0,
            (ch >= 2) if DB_L0C else (ch >= 1),
            M,
            PLANAR_CR,
        )
        _cube_rope_bf16_tile(
            qr_l1_off,
            tmp_l1_base + ch * 16384,
            ((2 + (ch & 1)) if DB_L0C else 1) * TILE_L0C_BYTES,
            R + c_base + ch_off,
            K,
            Table,
            next_k_l1_base + ch * 65536,
            tab_base,
            group,
            pages,
            ch,
            ch * 3 + 2,
            (2 + (ch & 1)) if DB_L0C else 2,
            (ch >= 2) if DB_L0C else (ch >= 1),
            ch == 2,
            M,
            PLANAR_CR,
            not K_PRELOADED,
            REFILL_NEXT_K,
        )

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    if DB_L0C:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)


@triton.jit
def _cube_pv_single(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1_base,
    tmp_l1_base,
    K,
    Table,
    tab_base,
    refill_group,
    pages,
    DO_REFILL_K,
    M: tl.constexpr,
    PLANAR_P: tl.constexpr,
    NCHUNKS: tl.constexpr = 3,
    PAGES_PER_GRP: tl.constexpr = 6,
):
    PV_N: tl.constexpr = 256 if M <= 64 else 128
    PV_NT: tl.constexpr = 512 // PV_N
    P_CHUNK_BYTES: tl.constexpr = 128 * M
    tl.static_assert(tmp_l1_base + NCHUNKS * P_CHUNK_BYTES <= 512 * 1024)

    if PLANAR_P:
        cube_nd2nz_s8(p_gm_ptr, tmp_l1_base, M, 128, 128, M)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        cube_nd2nz_s8(p_gm_ptr + M * 128, tmp_l1_base + P_CHUNK_BYTES, M, 128, 128, M)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1)
        cube_nd2nz_s8(
            p_gm_ptr + 2 * (M * 128), tmp_l1_base + 2 * P_CHUNK_BYTES, M, 128, 128, M
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 2)
    else:
        cube_nd2nz_s8(p_gm_ptr, tmp_l1_base, M, NCHUNKS * 128, NCHUNKS * 128, M)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    for nt in tl.static_range(0, PV_NT):
        c_off = (nt & 1) * 65536
        if nt >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, nt & 1)
        for kt in tl.static_range(0, NCHUNKS):
            if PLANAR_P and nt == 0:
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, kt)
            cube_mmad_l1_s8(
                c_off,
                tmp_l1_base + kt * P_CHUNK_BYTES,
                v_l1_base + kt * 65536 + nt * (PV_N // 32) * 4096,
                M,
                128,
                PV_N,
                0,
                1 if kt == 0 else 0,
                nt * NCHUNKS + kt,
                0,
            )
            if nt == PV_NT - 1:
                if DO_REFILL_K:
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, kt)
                    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, kt)
                    _cube_copy_k_chunk(
                        K,
                        Table,
                        v_l1_base + kt * 65536,
                        tab_base,
                        refill_group,
                        pages,
                        kt,
                        PAGES_PER_GRP,
                    )

        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, nt & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, nt & 1)
        cube_fixpipe_s32_deqf16(
            pv_gm_ptr + nt * PV_N,
            c_off,
            PV_N,
            M,
            M,
            512,
            DEQ_BITS_FP16,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, nt & 1)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 1)
