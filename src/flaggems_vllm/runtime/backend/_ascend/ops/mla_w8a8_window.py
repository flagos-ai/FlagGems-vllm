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

import importlib.util
import struct

import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.runtime.backend._ascend.ops.attention import PIPE, stage_sync

# CommonIR tile.Pipe IDs for the Cube and its two memory-transfer engines.
TILE_PIPE_M = tl.constexpr(0)
TILE_PIPE_MTE1 = tl.constexpr(2)
TILE_PIPE_MTE2 = tl.constexpr(3)

REQUIRED_WINDOW_CUSTOM_OPS = (
    "data_copy_gm2l1_nd2nz",
    "load_data_l12l0a",
    "load_data_l12l0b",
    "load_data_l12l0b_transpose",
    "mmad_s8",
    "mmad_bf16",
    "fixpipe_l0c2gm",
)

CUSTOM_OPS_SPEC = importlib.util.find_spec(
    "triton.experimental.tle.language.dsa.ascend.custom_ops"
)
if (
    CUSTOM_OPS_SPEC is not None
    and hasattr(tle.dsa, "tile_set_flag")
    and hasattr(tle.dsa, "tile_wait_flag")
):
    from triton.experimental.tle.language.dsa.ascend import (
        custom_ops as ascend_custom_ops,
    )

    HAS_PAGED_INT8_OPS = "rint" in tle.dsa.ascend.__all__ and all(
        op_name in ascend_custom_ops.__all__ for op_name in REQUIRED_WINDOW_CUSTOM_OPS
    )
    if HAS_PAGED_INT8_OPS:
        from triton.experimental.tle.language.dsa.ascend.custom_ops import (
            QUANT_MODE_DEQF16,
            QUANT_MODE_NO_QUANT,
        )
else:
    HAS_PAGED_INT8_OPS = False

# Fixed FP32 dequantization scale (2^-14) for Fixpipe DEQF16 PV outputs so
# INT32 PV accumulations stay within FP16 range.
DEQ_SCALE_FP16 = 1.0 / 16384.0
DEQ_BITS_FP16 = tl.constexpr(
    struct.unpack("I", struct.pack("f", DEQ_SCALE_FP16))[0] & 0xFFFFE000
)
DEQ_INV_SCALE_FP16 = tl.constexpr(16384.0)


@triton.jit
def _cube_load_q_to_l1(
    Q,
    QR,
    q_l1,
    qr_l1,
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
        q_sub0 = tle.dsa.subview(q_l1, [0, 0, 0], [16, BAND, 32], [1, 1, 1])
        q_sub1 = tle.dsa.subview(q_l1, [0, BAND, 0], [16, BAND, 32], [1, 1, 1])
        qt0 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (Q + q_row0 * 512).to(tl.uint64),
            1,
            BAND,
            512,
            0,
            512,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(q_sub0, writable=True),
        )
        tle.dsa.to_buffer(qt0, bind_buffer=q_sub0)
        qt1 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (Q + q_row1 * 512).to(tl.uint64),
            1,
            BAND,
            512,
            0,
            512,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(q_sub1, writable=True),
        )
        tle.dsa.to_buffer(qt1, bind_buffer=q_sub1)

        qr_sub0 = tle.dsa.subview(qr_l1, [0, 0, 0], [4, BAND, 16], [1, 1, 1])
        qr_sub1 = tle.dsa.subview(qr_l1, [0, BAND, 0], [4, BAND, 16], [1, 1, 1])
        qrt0 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (QR + q_row0 * 64).to(tl.uint64),
            1,
            BAND,
            64,
            0,
            64,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(qr_sub0, writable=True),
        )
        tle.dsa.to_buffer(qrt0, bind_buffer=qr_sub0)
        qrt1 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (QR + q_row1 * 64).to(tl.uint64),
            1,
            BAND,
            64,
            0,
            64,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(qr_sub1, writable=True),
        )
        tle.dsa.to_buffer(qrt1, bind_buffer=qr_sub1)
    else:
        q_row = b.to(tl.int64) * S * H + head
        qt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (Q + q_row * 512).to(tl.uint64),
            1,
            M,
            512,
            0,
            512,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(q_l1, writable=True),
        )
        tle.dsa.to_buffer(qt, bind_buffer=q_l1)
        qrt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (QR + q_row * 64).to(tl.uint64),
            1,
            M,
            64,
            0,
            64,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(qr_l1, writable=True),
        )
        tle.dsa.to_buffer(qrt, bind_buffer=qr_l1)


@triton.jit
def _cube_copy_k_chunk(
    K,
    Table,
    k_l1,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
):
    for p_local in tl.static_range(0, 2):
        p = ch * 2 + p_local
        p_idx = tl.minimum(group * 6 + p, pages - 1)
        pg = tl.load(Table + tab_base + p_idx).to(tl.int64)
        k_sub = tle.dsa.subview(
            k_l1, [ch, 0, p_local * 64, 0], [1, 16, 64, 32], [1, 1, 1, 1]
        )
        kt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (K + pg * (64 * 512)).to(tl.uint64),
            1,
            64,
            512,
            0,
            512,
            128,
            1,
            0,
            out=tle.dsa.to_tensor(k_sub, writable=True),
        )
        tle.dsa.to_buffer(kt, bind_buffer=k_sub)


@triton.jit
def _cube_copy_kr_chunk(
    KR,
    Table,
    kr_l1,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
):
    for p_local in tl.static_range(0, 2):
        p = ch * 2 + p_local
        p_idx = tl.minimum(group * 6 + p, pages - 1)
        pg = tl.load(Table + tab_base + p_idx).to(tl.int64)
        kr_sub = tle.dsa.subview(
            kr_l1, [ch, 0, p_local * 64, 0], [1, 4, 64, 16], [1, 1, 1, 1]
        )
        krt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (KR + pg * (64 * 64)).to(tl.uint64),
            1,
            64,
            64,
            0,
            64,
            128,
            1,
            0,
            out=tle.dsa.to_tensor(kr_sub, writable=True),
        )
        tle.dsa.to_buffer(krt, bind_buffer=kr_sub)


@triton.jit
def _cube_qk_rope_window(
    q_l1,
    qr_l1,
    k_l1,
    next_k_l1,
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
    M_FRACTS: tl.constexpr = M // 16
    DB_L0C: tl.constexpr = M <= 64
    kr_l1 = tle.dsa.alloc([3, 4, 128, 16], tl.bfloat16, tle.dsa.ascend.L1)
    if DB_L0C:
        c_l0_0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
        c_l0_1 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
        r_l0_0 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)
        r_l0_1 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)
    else:
        c_l0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
        r_l0 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)

    # Launch chunk 0 DMA: K+KR on group 0, or KR-only when K was preloaded.
    if not K_PRELOADED:
        _cube_copy_k_chunk(K, Table, k_l1, tab_base, group, pages, 0)
    _cube_copy_kr_chunk(KR, Table, kr_l1, tab_base, group, pages, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    q_l1_r = tle.dsa.to_tensor(q_l1, writable=False)
    qr_l1_r = tle.dsa.to_tensor(qr_l1, writable=False)

    for ch in tl.static_range(0, 3):
        if ch + 1 < 3:
            if not K_PRELOADED:
                _cube_copy_k_chunk(K, Table, k_l1, tab_base, group, pages, ch + 1)
            _cube_copy_kr_chunk(KR, Table, kr_l1, tab_base, group, pages, ch + 1)
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, (ch + 1) & 1)

        if K_PRELOADED:
            # Wait only for preloaded K[ch] (events 3..5); KR[ch] overlaps INT8 QK.
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3 + ch)
        else:
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, ch & 1)

        k_l1_r = tle.dsa.to_tensor(k_l1, writable=False)

        # INT8 QK: [M, 512] @ [128, 512]^T -> [M, 128] int32 in 2 K=256 steps.
        for part in tl.static_range(0, 2):
            step = ch * 3 + part
            l0_bank = step & 1
            l0_off = l0_bank * 32768
            if step >= 2:
                tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (ch * 3 + part) & 1)

            for m_blk in tl.static_range(0, M_FRACTS):
                tle_raw.call(
                    "ascend_load_data_l12l0a",
                    l0_off + m_blk * 8 * 512,
                    q_l1_r,
                    (part * 8) * M_FRACTS + m_blk,
                    0,
                    M_FRACTS,
                    False,
                    8,
                    0,
                    0,
                )
            # Contiguous load_l0b: 64 fractals (8 K-blocks x 8 N-blocks).
            tle_raw.call(
                "ascend_load_data_l12l0b",
                l0_off,
                k_l1_r,
                ch * 128 + part * 64,
                0,
                1,
                False,
                64,
                0,
                0,
            )

            tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (ch * 3 + part) & 1)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (ch * 3 + part) & 1)

            if DB_L0C:
                if (ch & 1) == 0:
                    c_t = tle.dsa.to_tensor(c_l0_0, writable=True)
                else:
                    c_t = tle.dsa.to_tensor(c_l0_1, writable=True)
            else:
                c_t = tle.dsa.to_tensor(c_l0, writable=True)
            c_t = tle_raw.call(
                "ascend_mmad_s8",
                l0_off,
                l0_off,
                M,
                128,
                256,
                False,
                0,
                False,
                False,
                False,
                0,
                False,
                False,
                part == 0,
                out=c_t,
            )
            if DB_L0C:
                if (ch & 1) == 0:
                    tle.dsa.to_buffer(c_t, bind_buffer=c_l0_0)
                else:
                    tle.dsa.to_buffer(c_t, bind_buffer=c_l0_1)
            else:
                tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
            tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (ch * 3 + part) & 1)

        if DB_L0C:
            c_fix = (
                tle.dsa.to_tensor(c_l0_0, writable=False)
                if (ch & 1) == 0
                else tle.dsa.to_tensor(c_l0_1, writable=False)
            )
        else:
            c_fix = tle.dsa.to_tensor(c_l0, writable=False)

        if PLANAR_CR:
            tle_raw.call(
                "ascend_fixpipe_l0c2gm",
                (C + c_base + ch * (M * 128)).to(tl.uint64),
                c_fix,
                128,
                M,
                M,
                128,
                QUANT_MODE_NO_QUANT,
                0,
                1,
                0,
                0,
                False,
                0,
                False,
            )
        else:
            tle_raw.call(
                "ascend_fixpipe_l0c2gm",
                (C + c_base + ch * 128).to(tl.uint64),
                c_fix,
                128,
                M,
                M,
                384,
                QUANT_MODE_NO_QUANT,
                0,
                1,
                0,
                0,
                False,
                0,
                False,
            )

        # BF16 RoPE: [M, 64] @ [128, 64]^T -> [M, 128] fp32 (single K=64 step).
        if K_PRELOADED:
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, ch & 1)
        kr_l1_r = tle.dsa.to_tensor(kr_l1, writable=False)

        r_step = ch * 3 + 2
        r_bank = r_step & 1
        r_off = r_bank * 32768
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (ch * 3 + 2) & 1)

        for m_blk in tl.static_range(0, M_FRACTS):
            tle_raw.call(
                "ascend_load_data_l12l0a",
                r_off + m_blk * 4 * 512,
                qr_l1_r,
                m_blk,
                0,
                M_FRACTS,
                False,
                4,
                0,
                0,
            )
        # Contiguous load_l0b: 32 fractals (4 K-blocks x 8 N-blocks).
        tle_raw.call(
            "ascend_load_data_l12l0b",
            r_off,
            kr_l1_r,
            ch * 32,
            0,
            1,
            False,
            32,
            0,
            0,
        )
        if not K_PRELOADED:
            if REFILL_NEXT_K:
                _cube_copy_k_chunk(K, Table, next_k_l1, tab_base, group + 1, pages, ch)
                tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3 + ch)

        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (ch * 3 + 2) & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (ch * 3 + 2) & 1)

        if DB_L0C:
            if (ch & 1) == 0:
                r_t = tle.dsa.to_tensor(r_l0_0, writable=True)
            else:
                r_t = tle.dsa.to_tensor(r_l0_1, writable=True)
        else:
            r_t = tle.dsa.to_tensor(r_l0, writable=True)
        r_t = tle_raw.call(
            "ascend_mmad_bf16",
            r_off,
            r_off,
            M,
            128,
            64,
            False,
            0,
            False,
            False,
            False,
            0,
            False,
            False,
            True,
            out=r_t,
        )
        if DB_L0C:
            if (ch & 1) == 0:
                tle.dsa.to_buffer(r_t, bind_buffer=r_l0_0)
            else:
                tle.dsa.to_buffer(r_t, bind_buffer=r_l0_1)
        else:
            tle.dsa.to_buffer(r_t, bind_buffer=r_l0)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (ch * 3 + 2) & 1)

        if DB_L0C:
            r_fix = (
                tle.dsa.to_tensor(r_l0_0, writable=False)
                if (ch & 1) == 0
                else tle.dsa.to_tensor(r_l0_1, writable=False)
            )
        else:
            r_fix = tle.dsa.to_tensor(r_l0, writable=False)
        if PLANAR_CR:
            tle_raw.call(
                "ascend_fixpipe_l0c2gm",
                (R + c_base + ch * (M * 128)).to(tl.uint64),
                r_fix,
                128,
                M,
                M,
                128,
                QUANT_MODE_NO_QUANT,
                0,
                1,
                0,
                0,
                False,
                0,
                False,
            )
        else:
            tle_raw.call(
                "ascend_fixpipe_l0c2gm",
                (R + c_base + ch * 128).to(tl.uint64),
                r_fix,
                128,
                M,
                M,
                384,
                QUANT_MODE_NO_QUANT,
                0,
                1,
                0,
                0,
                False,
                0,
                False,
            )

    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)


@triton.jit
def _cube_pv_single(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1,
    K,
    Table,
    tab_base,
    refill_group,
    pages,
    DO_REFILL_K,
    M: tl.constexpr,
    PLANAR_P: tl.constexpr,
):
    M_FRACTS: tl.constexpr = M // 16
    PV_N: tl.constexpr = 256 if M <= 64 else 128
    PV_NT: tl.constexpr = 512 // PV_N
    PV_B_REP: tl.constexpr = PV_N // 32
    PV_B_FRACTS: tl.constexpr = PV_N // 16
    p_l1 = tle.dsa.alloc([12, M, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0_0 = tle.dsa.alloc([M, PV_N], tl.int32, tle.dsa.ascend.L0C)
    c_l0_1 = tle.dsa.alloc([M, PV_N], tl.int32, tle.dsa.ascend.L0C)

    if PLANAR_P:
        for ch in tl.static_range(0, 3):
            p_sub = tle.dsa.subview(p_l1, [ch * 4, 0, 0], [4, M, 32], [1, 1, 1])
            p_t = tle_raw.call(
                "ascend_data_copy_gm2l1_nd2nz",
                (p_gm_ptr + ch * (M * 128)).to(tl.uint64),
                1,
                M,
                128,
                0,
                128,
                M,
                1,
                0,
                out=tle.dsa.to_tensor(p_sub, writable=True),
            )
            tle.dsa.to_buffer(p_t, bind_buffer=p_sub)
    else:
        p_t = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            p_gm_ptr.to(tl.uint64),
            1,
            M,
            384,
            0,
            384,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(p_l1, writable=True),
        )
        tle.dsa.to_buffer(p_t, bind_buffer=p_l1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    p_l1_r = tle.dsa.to_tensor(p_l1, writable=False)
    v_l1_r = tle.dsa.to_tensor(v_l1, writable=False)

    for nt in tl.static_range(0, PV_NT):
        c_bank = nt & 1

        for kt in tl.static_range(0, 3):
            step_idx = nt * 3 + kt
            l0_bank = step_idx & 1
            l0_off = l0_bank * 32768
            if step_idx >= 2:
                tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (nt * 3 + kt) & 1)

            for m_blk in tl.static_range(0, M_FRACTS):
                tle_raw.call(
                    "ascend_load_data_l12l0a",
                    l0_off + m_blk * 4 * 512,
                    p_l1_r,
                    (kt * 4) * M_FRACTS + m_blk,
                    0,
                    M_FRACTS,
                    False,
                    4,
                    0,
                    0,
                )
            for kb in tl.static_range(0, 4):
                tle_raw.call(
                    "ascend_load_data_l12l0b_transpose",
                    l0_off + kb * PV_B_FRACTS * 512,
                    v_l1_r,
                    kt * 64 + (nt * PV_B_REP) * 4 + kb,
                    PV_B_REP,
                    4,
                    1,
                    0,
                    0,
                )

            if nt == PV_NT - 1:
                if DO_REFILL_K:
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3 + kt)
                    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3 + kt)
                    _cube_copy_k_chunk(
                        K, Table, v_l1, tab_base, refill_group, pages, kt
                    )
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3 + kt)

            tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (nt * 3 + kt) & 1)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (nt * 3 + kt) & 1)

            if c_bank == 0:
                c_t = tle.dsa.to_tensor(c_l0_0, writable=True)
            else:
                c_t = tle.dsa.to_tensor(c_l0_1, writable=True)
            c_t = tle_raw.call(
                "ascend_mmad_s8",
                l0_off,
                l0_off,
                M,
                PV_N,
                128,
                False,
                0,
                False,
                False,
                False,
                0,
                False,
                False,
                kt == 0,
                out=c_t,
            )
            if c_bank == 0:
                tle.dsa.to_buffer(c_t, bind_buffer=c_l0_0)
            else:
                tle.dsa.to_buffer(c_t, bind_buffer=c_l0_1)
            tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (nt * 3 + kt) & 1)

        if c_bank == 0:
            c_fix_t = tle.dsa.to_tensor(c_l0_0, writable=False)
        else:
            c_fix_t = tle.dsa.to_tensor(c_l0_1, writable=False)
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            (pv_gm_ptr + nt * PV_N).to(tl.uint64),
            c_fix_t,
            PV_N,
            M,
            M,
            512,
            QUANT_MODE_DEQF16,
            DEQ_BITS_FP16,
            1,
            0,
            0,
            False,
            0,
            False,
        )

    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)


@triton.jit
def _quantize_s8_rint_f16(x_f16):
    # Lowered directly to vconv_f162s8r (no cast custom op).
    return tle.dsa.ascend.rint(x_f16).to(tl.int8, overflow_mode="saturate")


@triton.jit
def _quantize_s8_rint(x_f32):
    return _quantize_s8_rint_f16(x_f32.to(tl.float16))


@triton.jit(do_not_specialize=["TASKS", "WIDTH", "BATCH"])
def window_pipeline(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Table,
    Lens,
    C,
    R,
    P,
    PV,
    PV_h,
    Out,
    Lse,
    TASKS,
    WIDTH,
    CORES: tl.constexpr,
    SCALE: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    CAUSAL: tl.constexpr,
    M: tl.constexpr,
    BATCH,
    STRIDE: tl.constexpr,
):
    G_TOKENS: tl.constexpr = 384
    PLANAR: tl.constexpr = M >= 64
    core = tl.program_id(0)

    # Per-core scratch layout after PV ping-pong buffers (4 * M * 512 int32s/core):
    # - Flags:   CORES * 32 int32s (16 int32s per (core, slot))
    # - Plan:    CORES * STRIDE int32s (LPT snake task schedule)
    # - Lse_tmp: BATCH * 2 * H fp32s (contiguous S=2 LSE buffer before transpose)
    Flags = PV + CORES * (4 * M * 512)
    Plan = Flags + CORES * 32
    Lse_tmp = (Plan + CORES * STRIDE).to(tl.pointer_type(tl.float32))

    GROUPS_PER_REQ: tl.constexpr = (H * S) // M
    SUB_M: tl.constexpr = M // 2
    band: tl.constexpr = M // S
    ROW_TILE: tl.constexpr = 16 if SUB_M >= 16 else 8
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    PV_DB4: tl.constexpr = NUM_TILES == 4
    AS_DTYPE: tl.constexpr = tl.float16 if (PV_DB4 and S == 1) else tl.float32
    USE_KSS2D: tl.constexpr = (S == 1) and (M == 64)

    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        al.sync_block_set("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

        k0_l1 = tle.dsa.alloc([3, 16, 128, 32], tl.int8, tle.dsa.ascend.L1)
        k1_l1 = tle.dsa.alloc([3, 16, 128, 32], tl.int8, tle.dsa.ascend.L1)
        q_l1 = tle.dsa.alloc([16, M, 32], tl.int8, tle.dsa.ascend.L1)
        qr_l1 = tle.dsa.alloc([4, M, 16], tl.bfloat16, tle.dsa.ascend.L1)

        for index in tl.range(core, TASKS, CORES, disable_licm=True):
            task = index
            if STRIDE:
                task = tl.load(Plan + core * STRIDE + index // CORES)
            b = task // (H // band)
            head = task % (H // band) * band
            n = tl.load(Lens + b)
            pages = tl.cdiv(n, 64)
            groups = tl.cdiv(n, G_TOKENS)
            if groups > 0:
                _cube_load_q_to_l1(Q, QR, q_l1, qr_l1, b, head, H, S, M, band)

                tab_base = b.to(tl.int64) * WIDTH
                c_base0 = (core * 2).to(tl.int64) * M * G_TOKENS
                _cube_qk_rope_window(
                    q_l1,
                    qr_l1,
                    k0_l1,
                    k1_l1,
                    K,
                    KR,
                    Table,
                    C,
                    R,
                    tab_base,
                    c_base0,
                    0,
                    pages,
                    M,
                    PLANAR,
                    False,
                    groups > 1,
                )
                stage_sync(0, 0, False)

                for group in tl.range(0, groups, disable_licm=True):
                    slot = group % 2
                    if group + 1 < groups:
                        next_slot = 1 - slot
                        c_base_n = (core * 2 + next_slot).to(tl.int64) * M * G_TOKENS
                        if slot == 0:
                            _cube_qk_rope_window(
                                q_l1,
                                qr_l1,
                                k1_l1,
                                k0_l1,
                                K,
                                KR,
                                Table,
                                C,
                                R,
                                tab_base,
                                c_base_n,
                                group + 1,
                                pages,
                                M,
                                PLANAR,
                                True,
                                False,
                            )
                        else:
                            _cube_qk_rope_window(
                                q_l1,
                                qr_l1,
                                k0_l1,
                                k1_l1,
                                K,
                                KR,
                                Table,
                                C,
                                R,
                                tab_base,
                                c_base_n,
                                group + 1,
                                pages,
                                M,
                                PLANAR,
                                True,
                                False,
                            )
                        stage_sync(next_slot, 0, False)

                    stage_sync(slot, 1, True)
                    slot_idx_c = (core * 2 + slot).to(tl.int64)
                    p_hi_base_c = slot_idx_c * (2 * M * G_TOKENS)
                    p_lo_base_c = p_hi_base_c + M * G_TOKENS
                    pv_hi_base_c = slot_idx_c * (2 * M * 512)
                    pv_lo_base_c = pv_hi_base_c + M * 512

                    need_lo = 1
                    use_fast_1d = (n > 1024) & ((n - group * G_TOKENS) > 64)
                    if use_fast_1d:
                        f0 = tl.load(Flags + slot_idx_c * 16)
                        f1 = tl.load(Flags + slot_idx_c * 16 + 8)
                        need_lo = tl.where((f0 | f1) != 0, 1, 0)

                    pv_hi_ptr = PV_h + pv_hi_base_c
                    pv_lo_ptr = PV_h + pv_lo_base_c

                    refill_k = group + 2 < groups
                    if slot == 0:
                        _cube_pv_single(
                            P + p_hi_base_c,
                            pv_hi_ptr,
                            k0_l1,
                            K,
                            Table,
                            tab_base,
                            group + 2,
                            pages,
                            refill_k & (need_lo == 0),
                            M,
                            PLANAR,
                        )
                        if need_lo != 0:
                            _cube_pv_single(
                                P + p_lo_base_c,
                                pv_lo_ptr,
                                k0_l1,
                                K,
                                Table,
                                tab_base,
                                group + 2,
                                pages,
                                refill_k,
                                M,
                                PLANAR,
                            )
                    else:
                        _cube_pv_single(
                            P + p_hi_base_c,
                            pv_hi_ptr,
                            k1_l1,
                            K,
                            Table,
                            tab_base,
                            group + 2,
                            pages,
                            refill_k & (need_lo == 0),
                            M,
                            PLANAR,
                        )
                        if need_lo != 0:
                            _cube_pv_single(
                                P + p_lo_base_c,
                                pv_lo_ptr,
                                k1_l1,
                                K,
                                Table,
                                tab_base,
                                group + 2,
                                pages,
                                refill_k,
                                M,
                                PLANAR,
                            )

                    stage_sync(slot, 2, False)
            al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

    with al.scope(core_mode="vector"):
        sub_id = al.sub_vec_id()
        if sub_id == 0:
            if STRIDE:
                requests = tl.arange(0, 128)
                lengths = tl.load(Lens + requests, mask=requests < BATCH, other=0)
                wave = tl.arange(0, STRIDE)
                start = wave * CORES
                tasks = start + core
                if tl.min(tl.where(requests < BATCH, lengths, 2147483647), 0) != tl.max(
                    lengths, 0
                ):
                    cost = lengths // G_TOKENS + (lengths % G_TOKENS != 0).to(tl.int32)
                    keys = tl.where(
                        requests < BATCH,
                        tl.minimum(cost, 131071) * 128 + 127 - requests,
                        -1,
                    )
                    ranked = 127 - (
                        al.sort(keys.to(tl.float32), descending=True).to(tl.int32) & 127
                    )
                    width = tl.minimum(CORES, TASKS - start)
                    slot_s = tl.where((wave & 1) == 0, tasks, start + width - 1 - core)
                    safe_slot = tl.minimum(tl.maximum(slot_s, 0), TASKS - 1)
                    req_rank = safe_slot // GROUPS_PER_REQ
                    b_r = tl.gather(ranked.to(tl.float32), req_rank, 0).to(tl.int32)
                    tasks = b_r * GROUPS_PER_REQ + (safe_slot % GROUPS_PER_REQ)
                tl.store(Plan + core * STRIDE + wave, tasks)
        al.sync_block_set("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        al.sync_block_wait("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

        sub = sub_id * SUB_M
        offs_8 = tl.arange(0, 8)
        offs_r = tl.arange(0, ROW_TILE)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        offs_512 = tl.arange(0, 512)
        offs_sub = tl.arange(0, SUB_M)

        ks_buf = tle.dsa.alloc([3, 128], tl.float32, tle.dsa.ascend.UB)
        if USE_KSS2D:
            ks_s2d_buf = tle.dsa.alloc(
                [3 * ROW_TILE, 128], tl.float16, tle.dsa.ascend.UB
            )
        acc_buf = tle.dsa.alloc([SUB_M, 512], tl.float16, tle.dsa.ascend.UB)
        # Keep row-stat buffers with keep_dims=True so broadcast operands stay
        # contiguous strided<[1, 1]> for vsub/vmul_2d. m_buf/l_buf are updated
        # in place per tile; alpha_buf/step_buf are ping-ponged for prior-slot PV.
        qs_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        m_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        l_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        alpha_buf = tle.dsa.alloc([2 * SUB_M, 1], AS_DTYPE, tle.dsa.ascend.UB)
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], AS_DTYPE, tle.dsa.ascend.UB)

        CR_STRIDE: tl.constexpr = 128 if PLANAR else G_TOKENS
        CH1_OFF: tl.constexpr = (M * 128) if PLANAR else 128
        CH2_OFF: tl.constexpr = (2 * M * 128) if PLANAR else 256

        for index in tl.range(core, TASKS, CORES, disable_licm=True):
            task = index
            if STRIDE:
                task = tl.load(Plan + core * STRIDE + index // CORES)
            b = task // (H // band)
            head = task % (H // band) * band
            if S == 2:
                q_sub = sub_id
                h_sub = head
                row_base = (b.to(tl.int64) * 2 + q_sub) * H + h_sub
            else:
                q_sub = 0
                h_sub = head + sub
                row_base = b.to(tl.int64) * H + h_sub

            n = tl.load(Lens + b)
            pages = tl.cdiv(n, 64)
            groups = tl.cdiv(n, G_TOKENS)
            tab_base = b.to(tl.int64) * WIDTH

            if groups == 0:
                if S == 2:
                    tl.store(
                        Lse_tmp + row_base + offs_sub,
                        tl.full((SUB_M,), float("inf"), tl.float32),
                    )
                else:
                    empty_lse_off = b.to(tl.int64) * H + h_sub + offs_sub
                    tl.store(
                        Lse + empty_lse_off,
                        tl.full((SUB_M,), float("inf"), tl.float32),
                    )
                for t in tl.static_range(NUM_TILES):
                    r_idx = row_base + t * ROW_TILE + offs_r
                    tl.store(
                        Out + r_idx[:, None] * 512 + offs_512[None, :],
                        tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16),
                    )
            else:
                causal_drop = 1 if (S == 2 and CAUSAL) else 0
                causal_sub = tl.where(sub_id == 0, causal_drop, 0)
                qs_all = tl.load(QS + row_base + offs_sub) * SCALE
                tle.dsa.to_buffer(
                    qs_all.reshape(SUB_M, 1),
                    bind_buffer=qs_buf,
                )
                tle.dsa.to_buffer(
                    tl.full((SUB_M, 1), -float("inf"), tl.float32),
                    bind_buffer=m_buf,
                )
                tle.dsa.to_buffer(
                    tl.zeros((SUB_M, 1), tl.float32),
                    bind_buffer=l_buf,
                )
                prev_lo_mask = tl.full((), 0, dtype=tl.int32)

                for group in tl.range(0, groups, disable_licm=True):
                    slot = group % 2
                    prev_slot = 1 - slot
                    slot_idx = (core * 2 + slot).to(tl.int64)
                    visible = n - group * G_TOKENS
                    valid = tl.maximum(visible - causal_sub, 0)

                    # Load 6 KS pages into [3, 128] and compute outlier/scale stats
                    # before stage_sync(slot, 0) to overlap with Cube QK+RoPE.
                    ks_max_v = tl.zeros((1, 64), dtype=tl.float32)
                    ks_sum_v = tl.zeros((1, 64), dtype=tl.float32)
                    if visible >= G_TOKENS:
                        for p in tl.static_range(6):
                            pg = tl.load(Table + tab_base + group * 6 + p).to(tl.int64)
                            ks_p = tl.load(KS + pg * 64 + offs_64)[None, :]
                            tle.dsa.to_buffer(
                                ks_p,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [p // 2, (p % 2) * 64], [1, 64], [1, 1]
                                ),
                            )
                            ks_max_v = tl.maximum(
                                ks_max_v, ks_p, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_sum_v += ks_p
                    else:
                        for p in tl.static_range(6):
                            p_idx = tl.minimum(group * 6 + p, pages - 1)
                            pg = tl.load(Table + tab_base + p_idx).to(tl.int64)
                            tok_mask = (p * 64 + offs_64) < visible
                            ks_p = tl.load(
                                KS + pg * 64 + offs_64, mask=tok_mask, other=0.0
                            )[None, :]
                            tle.dsa.to_buffer(
                                ks_p,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [p // 2, (p % 2) * 64], [1, 64], [1, 1]
                                ),
                            )
                            ks_max_v = tl.maximum(
                                ks_max_v, ks_p, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_sum_v += ks_p

                    ks0 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [0, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    ks1 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [1, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    ks2 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [2, 0], [1, 128], [1, 1]),
                        writable=False,
                    )

                    use_fast_1d = (n > 1024) & (visible > 64)
                    ks_max_s = tl.max(ks_max_v)
                    ks_sum_s = tl.sum(ks_sum_v)
                    eff_vis = tl.minimum(visible, G_TOKENS).to(tl.float32)
                    ks_outlier = (ks_max_s * eff_vis) > (4.0 * ks_sum_s)
                    use_grp_fast = use_fast_1d & (n >= 3072) & (not ks_outlier)
                    ks_inv_max = 127.0 / tl.maximum(
                        ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                    )
                    ks_s0 = (ks0 * ks_inv_max).to(tl.float16)
                    ks_s1 = (ks1 * ks_inv_max).to(tl.float16)
                    ks_s2 = (ks2 * ks_inv_max).to(tl.float16)
                    if USE_KSS2D:
                        if use_grp_fast:
                            tle.dsa.to_buffer(
                                tl.broadcast_to(ks_s0, (ROW_TILE, 128)),
                                bind_buffer=tle.dsa.subview(
                                    ks_s2d_buf, [0, 0], [ROW_TILE, 128], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                tl.broadcast_to(ks_s1, (ROW_TILE, 128)),
                                bind_buffer=tle.dsa.subview(
                                    ks_s2d_buf, [ROW_TILE, 0], [ROW_TILE, 128], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                tl.broadcast_to(ks_s2, (ROW_TILE, 128)),
                                bind_buffer=tle.dsa.subview(
                                    ks_s2d_buf,
                                    [2 * ROW_TILE, 0],
                                    [ROW_TILE, 128],
                                    [1, 1],
                                ),
                            )

                    stage_sync(slot, 0, True)

                    c_sub_base = (
                        (slot_idx * (M * G_TOKENS) + sub * 128)
                        if PLANAR
                        else ((slot_idx * M + sub) * G_TOKENS)
                    )
                    p_hi_base = (
                        (slot_idx * (2 * M * G_TOKENS) + sub * 128)
                        if PLANAR
                        else (slot_idx * (2 * M * G_TOKENS) + sub * G_TOKENS)
                    )
                    p_lo_base = p_hi_base + M * G_TOKENS
                    sub_lo_mask = tl.full((), 0, dtype=tl.int32)

                    if PV_DB4:
                        fast_full = (group > 0) & use_grp_fast & (valid >= G_TOKENS)
                        if fast_full:
                            for t in range(NUM_TILES):
                                t_off = t * ROW_TILE
                                qs_t = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                    writable=False,
                                )
                                m_prev_t = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                    writable=False,
                                )
                                l_prev_t = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                    writable=False,
                                )

                                row_c_off = (
                                    c_sub_base + (t_off + offs_r)[:, None] * CR_STRIDE
                                )
                                c0 = tl.load(C + row_c_off + offs_128[None, :])
                                r0 = tl.load(R + row_c_off + offs_128[None, :])
                                c1 = tl.load(
                                    C + row_c_off + (CH1_OFF + offs_128)[None, :]
                                )
                                r1 = tl.load(
                                    R + row_c_off + (CH1_OFF + offs_128)[None, :]
                                )
                                qk0 = qs_t * ks0
                                s0 = (c0.to(tl.float32) + r0) * qk0

                                c2 = tl.load(
                                    C + row_c_off + (CH2_OFF + offs_128)[None, :]
                                )
                                r2 = tl.load(
                                    R + row_c_off + (CH2_OFF + offs_128)[None, :]
                                )
                                qk1 = qs_t * ks1
                                s1 = (c1.to(tl.float32) + r1) * qk1

                                qk2 = qs_t * ks2
                                s2 = (c2.to(tl.float32) + r2) * qk2

                                t_max = tl.maximum(
                                    tl.maximum(
                                        s0, s1, propagate_nan=tl.PropagateNan.ALL
                                    ),
                                    s2,
                                    propagate_nan=tl.PropagateNan.ALL,
                                )
                                m_local = tl.max(t_max, axis=1, keep_dims=True)
                                safe_local = tl.maximum(
                                    m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                                )
                                m_now = tl.maximum(
                                    m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                                )
                                safe_now = tl.maximum(
                                    m_now, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                                )
                                alpha_t = tl.exp(m_prev_t - safe_now)
                                beta_t = tl.exp(m_local - safe_now)
                                l_prev_scaled = l_prev_t * alpha_t

                                row_p_off = (t_off + offs_r)[:, None] * CR_STRIDE
                                wh0 = tl.exp((s0 - safe_local).to(tl.float16))
                                t_sum_h = wh0
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint_f16(wh0 * ks_s0),
                                )
                                wh1 = tl.exp((s1 - safe_local).to(tl.float16))
                                t_sum_h = t_sum_h + wh1
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH1_OFF + offs_128)[None, :],
                                    _quantize_s8_rint_f16(wh1 * ks_s1),
                                )
                                wh2 = tl.exp((s2 - safe_local).to(tl.float16))
                                t_sum_h = t_sum_h + wh2
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH2_OFF + offs_128)[None, :],
                                    _quantize_s8_rint_f16(wh2 * ks_s2),
                                )

                                local_sum = tl.sum(
                                    t_sum_h.to(tl.float32), axis=1, keep_dims=True
                                )
                                l_now = l_prev_scaled + local_sum * beta_t
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )
                                tle.dsa.to_buffer(
                                    m_now,
                                    bind_buffer=tle.dsa.subview(
                                        m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                )
                                tle.dsa.to_buffer(
                                    l_now,
                                    bind_buffer=tle.dsa.subview(
                                        l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                )
                                tle.dsa.to_buffer(
                                    acc_scale_t.to(AS_DTYPE),
                                    bind_buffer=tle.dsa.subview(
                                        alpha_buf,
                                        [slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                )
                                tle.dsa.to_buffer(
                                    step_t.to(AS_DTYPE),
                                    bind_buffer=tle.dsa.subview(
                                        step_buf,
                                        [slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                )
                        else:
                            for t in range(NUM_TILES):
                                t_off = t * ROW_TILE
                                qs_t = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                    writable=False,
                                )
                                m_prev_t = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                    writable=False,
                                )
                                l_prev_t = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                    writable=False,
                                )

                                row_c_off = (
                                    c_sub_base + (t_off + offs_r)[:, None] * CR_STRIDE
                                )
                                c0 = tl.load(C + row_c_off + offs_128[None, :])
                                r0 = tl.load(R + row_c_off + offs_128[None, :])
                                c1 = tl.load(
                                    C + row_c_off + (CH1_OFF + offs_128)[None, :]
                                )
                                r1 = tl.load(
                                    R + row_c_off + (CH1_OFF + offs_128)[None, :]
                                )
                                qk0 = qs_t * ks0
                                s0 = (c0.to(tl.float32) + r0) * qk0
                                c2 = tl.load(
                                    C + row_c_off + (CH2_OFF + offs_128)[None, :]
                                )
                                r2 = tl.load(
                                    R + row_c_off + (CH2_OFF + offs_128)[None, :]
                                )
                                qk1 = qs_t * ks1
                                s1 = (c1.to(tl.float32) + r1) * qk1
                                qk2 = qs_t * ks2
                                s2 = (c2.to(tl.float32) + r2) * qk2
                                if valid < G_TOKENS:
                                    if valid < 128:
                                        s0 = tl.where(
                                            offs_128[None, :] < valid,
                                            s0,
                                            -float("inf"),
                                        )
                                    if valid < 256:
                                        s1 = tl.where(
                                            (128 + offs_128)[None, :] < valid,
                                            s1,
                                            -float("inf"),
                                        )
                                    s2 = tl.where(
                                        (256 + offs_128)[None, :] < valid,
                                        s2,
                                        -float("inf"),
                                    )

                                t_max = tl.maximum(
                                    tl.maximum(
                                        s0, s1, propagate_nan=tl.PropagateNan.ALL
                                    ),
                                    s2,
                                    propagate_nan=tl.PropagateNan.ALL,
                                )
                                m_local = tl.max(t_max, axis=1, keep_dims=True)
                                safe_local = tl.maximum(
                                    m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                                )
                                if group == 0:
                                    m_now = m_local
                                    alpha_t = tl.zeros((ROW_TILE, 1), dtype=tl.float32)
                                    beta_t = tl.full(
                                        (ROW_TILE, 1), 1.0, dtype=tl.float32
                                    )
                                    l_prev_scaled = tl.zeros(
                                        (ROW_TILE, 1), dtype=tl.float32
                                    )
                                    use_fast_no_lo = tl.full((), False, dtype=tl.int1)
                                else:
                                    m_now = tl.maximum(
                                        m_prev_t,
                                        m_local,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    )
                                    safe_now = tl.maximum(
                                        m_now,
                                        -1.0e30,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    )
                                    alpha_t = tl.exp(m_prev_t - safe_now)
                                    beta_t = tl.exp(m_local - safe_now)
                                    l_prev_scaled = l_prev_t * alpha_t
                                    use_fast_no_lo = use_grp_fast

                                row_p_off = (t_off + offs_r)[:, None] * CR_STRIDE
                                if use_fast_no_lo:
                                    wh0 = tl.exp((s0 - safe_local).to(tl.float16))
                                    t_sum_h = wh0
                                    tl.store(
                                        P + p_hi_base + row_p_off + offs_128[None, :],
                                        _quantize_s8_rint_f16(wh0 * ks_s0),
                                    )
                                    wh1 = tl.exp((s1 - safe_local).to(tl.float16))
                                    t_sum_h = t_sum_h + wh1
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (CH1_OFF + offs_128)[None, :],
                                        _quantize_s8_rint_f16(wh1 * ks_s1),
                                    )
                                    wh2 = tl.exp((s2 - safe_local).to(tl.float16))
                                    t_sum_h = t_sum_h + wh2
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (CH2_OFF + offs_128)[None, :],
                                        _quantize_s8_rint_f16(wh2 * ks_s2),
                                    )

                                    local_sum = tl.sum(
                                        t_sum_h.to(tl.float32), axis=1, keep_dims=True
                                    )
                                    l_now = l_prev_scaled + local_sum * beta_t
                                    inv_l_now = 1.0 / tl.maximum(
                                        l_now,
                                        1.0e-30,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    )
                                    acc_scale_t = l_prev_scaled * inv_l_now
                                    step_t = (
                                        (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0))
                                        * beta_t
                                        * inv_l_now
                                    )
                                else:
                                    w0 = tl.exp(s0 - safe_local)
                                    t_sum = w0
                                    rk0 = w0 * ks0

                                    w1 = tl.exp(s1 - safe_local)
                                    t_sum = t_sum + w1
                                    rk1 = w1 * ks1

                                    w2 = tl.exp(s2 - safe_local)
                                    t_sum = t_sum + w2
                                    rk2 = w2 * ks2

                                    local_sum = tl.sum(t_sum, axis=1, keep_dims=True)
                                    if group == 0:
                                        l_now = local_sum
                                    else:
                                        l_now = l_prev_scaled + local_sum * beta_t

                                    tile_need_lo = (
                                        (not use_fast_1d)
                                        | ks_outlier
                                        | ((valid > 4) & (tl.min(l_now) < 2.0))
                                    )
                                    tile_lo_i32 = tl.where(tile_need_lo, 1, 0).to(
                                        tl.int32
                                    )
                                    sub_lo_mask = sub_lo_mask | (tile_lo_i32 << t)

                                    high_t = tl.max(
                                        tl.maximum(
                                            tl.maximum(
                                                rk0,
                                                rk1,
                                                propagate_nan=tl.PropagateNan.ALL,
                                            ),
                                            rk2,
                                            propagate_nan=tl.PropagateNan.ALL,
                                        ),
                                        axis=1,
                                        keep_dims=True,
                                    )
                                    inv_step = 127.0 / tl.maximum(
                                        high_t,
                                        1.0e-30,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    )
                                    inv_l_now = 1.0 / tl.maximum(
                                        l_now,
                                        1.0e-30,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    )
                                    acc_scale_t = l_prev_scaled * inv_l_now
                                    step_t = (
                                        (high_t * (DEQ_INV_SCALE_FP16 / 127.0))
                                        * beta_t
                                        * inv_l_now
                                    )

                                    q_f0 = rk0 * inv_step
                                    q_hi0 = _quantize_s8_rint(q_f0)
                                    tl.store(
                                        P + p_hi_base + row_p_off + offs_128[None, :],
                                        q_hi0,
                                    )
                                    if tile_need_lo:
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + offs_128[None, :],
                                            _quantize_s8_rint(
                                                (q_f0 - q_hi0.to(tl.float32)) * 127.0
                                            ),
                                        )

                                    q_f1 = rk1 * inv_step
                                    q_hi1 = _quantize_s8_rint(q_f1)
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (CH1_OFF + offs_128)[None, :],
                                        q_hi1,
                                    )
                                    if tile_need_lo:
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (CH1_OFF + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (q_f1 - q_hi1.to(tl.float32)) * 127.0
                                            ),
                                        )

                                    q_f2 = rk2 * inv_step
                                    q_hi2 = _quantize_s8_rint(q_f2)
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (CH2_OFF + offs_128)[None, :],
                                        q_hi2,
                                    )
                                    if tile_need_lo:
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (CH2_OFF + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (q_f2 - q_hi2.to(tl.float32)) * 127.0
                                            ),
                                        )

                                tle.dsa.to_buffer(
                                    m_now,
                                    bind_buffer=tle.dsa.subview(
                                        m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                )
                                tle.dsa.to_buffer(
                                    l_now,
                                    bind_buffer=tle.dsa.subview(
                                        l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                    ),
                                )
                                tle.dsa.to_buffer(
                                    acc_scale_t.to(AS_DTYPE),
                                    bind_buffer=tle.dsa.subview(
                                        alpha_buf,
                                        [slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                )
                                tle.dsa.to_buffer(
                                    step_t.to(AS_DTYPE),
                                    bind_buffer=tle.dsa.subview(
                                        step_buf,
                                        [slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                )
                    else:
                        for t in range(NUM_TILES):
                            t_off = t * ROW_TILE
                            qs_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            m_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            l_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )

                            row_c_off = (
                                c_sub_base + (t_off + offs_r)[:, None] * CR_STRIDE
                            )
                            c0 = tl.load(C + row_c_off + offs_128[None, :])
                            r0 = tl.load(R + row_c_off + offs_128[None, :])
                            c1 = tl.load(C + row_c_off + (CH1_OFF + offs_128)[None, :])
                            r1 = tl.load(R + row_c_off + (CH1_OFF + offs_128)[None, :])
                            qk0 = qs_t * ks0
                            s0 = (c0.to(tl.float32) + r0) * qk0
                            if not PLANAR:
                                if valid < 128:
                                    s0 = tl.where(
                                        offs_128[None, :] < valid, s0, -float("inf")
                                    )
                            c2 = tl.load(C + row_c_off + (CH2_OFF + offs_128)[None, :])
                            r2 = tl.load(R + row_c_off + (CH2_OFF + offs_128)[None, :])
                            qk1 = qs_t * ks1
                            s1 = (c1.to(tl.float32) + r1) * qk1
                            if not PLANAR:
                                if valid < 256:
                                    s1 = tl.where(
                                        (128 + offs_128)[None, :] < valid,
                                        s1,
                                        -float("inf"),
                                    )
                            qk2 = qs_t * ks2
                            s2 = (c2.to(tl.float32) + r2) * qk2
                            if PLANAR:
                                if valid < G_TOKENS:
                                    if valid < 128:
                                        s0 = tl.where(
                                            offs_128[None, :] < valid, s0, -float("inf")
                                        )
                                    if valid < 256:
                                        s1 = tl.where(
                                            (128 + offs_128)[None, :] < valid,
                                            s1,
                                            -float("inf"),
                                        )
                                    s2 = tl.where(
                                        (256 + offs_128)[None, :] < valid,
                                        s2,
                                        -float("inf"),
                                    )
                            else:
                                if valid < G_TOKENS:
                                    s2 = tl.where(
                                        (256 + offs_128)[None, :] < valid,
                                        s2,
                                        -float("inf"),
                                    )

                            t_max = tl.maximum(
                                tl.maximum(s0, s1, propagate_nan=tl.PropagateNan.ALL),
                                s2,
                                propagate_nan=tl.PropagateNan.ALL,
                            )
                            m_local = tl.max(t_max, axis=1, keep_dims=True)
                            safe_local = tl.maximum(
                                m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                            )
                            if group == 0:
                                m_now = m_local
                                alpha_t = tl.zeros((ROW_TILE, 1), dtype=tl.float32)
                                beta_t = tl.full((ROW_TILE, 1), 1.0, dtype=tl.float32)
                                l_prev_scaled = tl.zeros(
                                    (ROW_TILE, 1), dtype=tl.float32
                                )
                                use_fast_no_lo = tl.full((), False, dtype=tl.int1)
                            else:
                                m_now = tl.maximum(
                                    m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                                )
                                safe_now = tl.maximum(
                                    m_now, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                                )
                                alpha_t = tl.exp(m_prev_t - safe_now)
                                beta_t = tl.exp(m_local - safe_now)
                                l_prev_scaled = l_prev_t * alpha_t
                                use_fast_no_lo = use_grp_fast

                            row_p_off = (t_off + offs_r)[:, None] * CR_STRIDE
                            if use_fast_no_lo:
                                wh0 = tl.exp((s0 - safe_local).to(tl.float16))
                                t_sum_h = wh0
                                if USE_KSS2D:
                                    ks_m0 = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            ks_s2d_buf,
                                            [0, 0],
                                            [ROW_TILE, 128],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    )
                                else:
                                    ks_m0 = ks_s0
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint_f16(wh0 * ks_m0),
                                )

                                wh1 = tl.exp((s1 - safe_local).to(tl.float16))
                                t_sum_h = t_sum_h + wh1
                                if USE_KSS2D:
                                    ks_m1 = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            ks_s2d_buf,
                                            [ROW_TILE, 0],
                                            [ROW_TILE, 128],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    )
                                else:
                                    ks_m1 = ks_s1
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH1_OFF + offs_128)[None, :],
                                    _quantize_s8_rint_f16(wh1 * ks_m1),
                                )

                                wh2 = tl.exp((s2 - safe_local).to(tl.float16))
                                t_sum_h = t_sum_h + wh2
                                if USE_KSS2D:
                                    ks_m2 = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            ks_s2d_buf,
                                            [2 * ROW_TILE, 0],
                                            [ROW_TILE, 128],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    )
                                else:
                                    ks_m2 = ks_s2
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH2_OFF + offs_128)[None, :],
                                    _quantize_s8_rint_f16(wh2 * ks_m2),
                                )

                                local_sum = tl.sum(
                                    t_sum_h.to(tl.float32), axis=1, keep_dims=True
                                )
                                l_now = l_prev_scaled + local_sum * beta_t
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )
                            else:
                                w0 = tl.exp(s0 - safe_local)
                                t_sum = w0
                                rk0 = w0 * ks0

                                w1 = tl.exp(s1 - safe_local)
                                t_sum = t_sum + w1
                                rk1 = w1 * ks1

                                w2 = tl.exp(s2 - safe_local)
                                t_sum = t_sum + w2
                                rk2 = w2 * ks2

                                local_sum = tl.sum(t_sum, axis=1, keep_dims=True)
                                if group == 0:
                                    l_now = local_sum
                                else:
                                    l_now = l_prev_scaled + local_sum * beta_t

                                tile_need_lo = (
                                    (not use_fast_1d)
                                    | ks_outlier
                                    | ((valid > 4) & (tl.min(l_now) < 2.0))
                                )
                                tile_lo_i32 = tl.where(tile_need_lo, 1, 0).to(tl.int32)
                                sub_lo_mask = sub_lo_mask | (tile_lo_i32 << t)

                                high_t = tl.max(
                                    tl.maximum(
                                        tl.maximum(
                                            rk0, rk1, propagate_nan=tl.PropagateNan.ALL
                                        ),
                                        rk2,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    ),
                                    axis=1,
                                    keep_dims=True,
                                )
                                inv_step = 127.0 / tl.maximum(
                                    high_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (high_t * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )

                                q_f0 = rk0 * inv_step
                                q_hi0 = _quantize_s8_rint(q_f0)
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :], q_hi0
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P + p_lo_base + row_p_off + offs_128[None, :],
                                        _quantize_s8_rint(
                                            (q_f0 - q_hi0.to(tl.float32)) * 127.0
                                        ),
                                    )

                                q_f1 = rk1 * inv_step
                                q_hi1 = _quantize_s8_rint(q_f1)
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH1_OFF + offs_128)[None, :],
                                    q_hi1,
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P
                                        + p_lo_base
                                        + row_p_off
                                        + (CH1_OFF + offs_128)[None, :],
                                        _quantize_s8_rint(
                                            (q_f1 - q_hi1.to(tl.float32)) * 127.0
                                        ),
                                    )

                                q_f2 = rk2 * inv_step
                                q_hi2 = _quantize_s8_rint(q_f2)
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH2_OFF + offs_128)[None, :],
                                    q_hi2,
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P
                                        + p_lo_base
                                        + row_p_off
                                        + (CH2_OFF + offs_128)[None, :],
                                        _quantize_s8_rint(
                                            (q_f2 - q_hi2.to(tl.float32)) * 127.0
                                        ),
                                    )

                            tle.dsa.to_buffer(
                                m_now,
                                bind_buffer=tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                l_now,
                                bind_buffer=tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                acc_scale_t.to(AS_DTYPE),
                                bind_buffer=tle.dsa.subview(
                                    alpha_buf,
                                    [slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t.to(AS_DTYPE),
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )

                    if use_fast_1d:
                        sub_need_lo = tl.where(sub_lo_mask != 0, 1, 0).to(tl.int32)
                        tl.store(
                            Flags + slot_idx * 16 + sub_id * 8 + offs_8,
                            tl.zeros((8,), dtype=tl.int32) + sub_need_lo,
                        )

                    stage_sync(slot, 1, False)

                    # Accumulate prior window (group - 1, on prev_slot) while Cube computes PV(group).
                    if group > 0:
                        stage_sync(prev_slot, 2, True)
                        prior_idx = (core * 2 + prev_slot).to(tl.int64)
                        pv_hi_base = prior_idx * (2 * M * 512) + sub * 512
                        pv_lo_base = pv_hi_base + M * 512
                        if PV_DB4:
                            if (group > 1) & (prev_lo_mask == 0):
                                pv0 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + offs_r[:, None] * 512
                                    + offs_512[None, :]
                                )
                                pv1 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + (ROW_TILE + offs_r)[:, None] * 512
                                    + offs_512[None, :]
                                )
                                st0 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al0 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                sv0 = tle.dsa.subview(
                                    acc_buf, [0, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv0, writable=False) * al0
                                    + pv0 * st0,
                                    bind_buffer=sv0,
                                )

                                pv2 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + (2 * ROW_TILE + offs_r)[:, None] * 512
                                    + offs_512[None, :]
                                )
                                st1 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al1 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                sv1 = tle.dsa.subview(
                                    acc_buf, [ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv1, writable=False) * al1
                                    + pv1 * st1,
                                    bind_buffer=sv1,
                                )

                                pv3 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + (3 * ROW_TILE + offs_r)[:, None] * 512
                                    + offs_512[None, :]
                                )
                                st2 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + 2 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al2 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + 2 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                sv2 = tle.dsa.subview(
                                    acc_buf, [2 * ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv2, writable=False) * al2
                                    + pv2 * st2,
                                    bind_buffer=sv2,
                                )

                                st3 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + 3 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al3 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + 3 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                sv3 = tle.dsa.subview(
                                    acc_buf, [3 * ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv3, writable=False) * al3
                                    + pv3 * st3,
                                    bind_buffer=sv3,
                                )
                            else:
                                for t in range(NUM_TILES):
                                    t_off = t * ROW_TILE
                                    prior_lo = (prev_lo_mask >> t) & 1
                                    step_h = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            step_buf,
                                            [prev_slot * SUB_M + t_off, 0],
                                            [ROW_TILE, 1],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    ).to(tl.float16)
                                    acc_scale_h = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            alpha_buf,
                                            [prev_slot * SUB_M + t_off, 0],
                                            [ROW_TILE, 1],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    ).to(tl.float16)
                                    acc_sv = tle.dsa.subview(
                                        acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                                    )
                                    pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[
                                        None, :
                                    ]
                                    if prior_lo != 0:
                                        upd_h = tl.load(
                                            PV_h + pv_hi_base + pv_off
                                        ) + tl.load(
                                            PV_h + pv_lo_base + pv_off
                                        ) * tl.full(
                                            (), 1.0 / 127.0, dtype=tl.float16
                                        )
                                    else:
                                        upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                                    if group == 1:
                                        acc_new_h = upd_h * step_h
                                    else:
                                        acc_prev_h = tle.dsa.to_tensor(
                                            acc_sv, writable=False
                                        )
                                        acc_new_h = (
                                            acc_prev_h * acc_scale_h + upd_h * step_h
                                        )
                                    tle.dsa.to_buffer(acc_new_h, bind_buffer=acc_sv)
                        else:
                            for t in range(NUM_TILES):
                                t_off = t * ROW_TILE
                                prior_lo = (prev_lo_mask >> t) & 1
                                step_h = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                acc_scale_h = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                acc_sv = tle.dsa.subview(
                                    acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                                )
                                pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[
                                    None, :
                                ]
                                if prior_lo != 0:
                                    upd_h = tl.load(
                                        PV_h + pv_hi_base + pv_off
                                    ) + tl.load(PV_h + pv_lo_base + pv_off) * tl.full(
                                        (), 1.0 / 127.0, dtype=tl.float16
                                    )
                                else:
                                    upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                                if group == 1:
                                    acc_new_h = upd_h * step_h
                                else:
                                    acc_prev_h = tle.dsa.to_tensor(
                                        acc_sv, writable=False
                                    )
                                    acc_new_h = (
                                        acc_prev_h * acc_scale_h + upd_h * step_h
                                    )
                                tle.dsa.to_buffer(acc_new_h, bind_buffer=acc_sv)

                    prev_lo_mask = sub_lo_mask

                # Final window accumulation & writeback.
                last = (groups - 1) % 2
                last_idx = (core * 2 + last).to(tl.int64)
                stage_sync(last, 2, True)
                pv_hi_base = last_idx * (2 * M * 512) + sub * 512
                pv_lo_base = pv_hi_base + M * 512
                first_empty = (n == 1) & (S == 2) & CAUSAL & (sub_id == 0)

                for t in range(NUM_TILES):
                    t_off = t * ROW_TILE
                    last_lo = (prev_lo_mask >> t) & 1
                    m_t = tle.dsa.to_tensor(
                        tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                        writable=False,
                    )
                    l_t = tle.dsa.to_tensor(
                        tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                        writable=False,
                    )
                    acc_scale_h = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            alpha_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    ).to(tl.float16)
                    step_h = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            step_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    ).to(tl.float16)
                    if first_empty:
                        lse_t = tl.full((ROW_TILE, 1), float("inf"), dtype=tl.float32)
                    else:
                        lse_t = m_t + tl.log(
                            tl.maximum(l_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
                        )
                    if S == 2:
                        tl.store(
                            Lse_tmp + row_base + t_off + offs_r,
                            lse_t.reshape(ROW_TILE),
                        )
                    else:
                        lse_off = b.to(tl.int64) * H + h_sub + t_off + offs_r
                        tl.store(Lse + lse_off, lse_t.reshape(ROW_TILE))

                    acc_sv = tle.dsa.subview(
                        acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                    )
                    pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
                    if last_lo != 0:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                            PV_h + pv_lo_base + pv_off
                        ) * tl.full((), 1.0 / 127.0, dtype=tl.float16)
                    else:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                    if groups == 1:
                        acc_fin_h = upd_h * step_h
                    else:
                        acc_prev_h = tle.dsa.to_tensor(acc_sv, writable=False)
                        acc_fin_h = acc_prev_h * acc_scale_h + upd_h * step_h
                    if first_empty:
                        out_val = tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16)
                    else:
                        out_val = acc_fin_h.to(tl.float32).to(tl.bfloat16)
                    r_idx = row_base + t_off + offs_r
                    tl.store(
                        Out + r_idx[:, None] * 512 + offs_512[None, :],
                        out_val,
                    )
            al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

        if S == 2:
            al.sync_block_all("all_vector", 0)
            vid = core * 2 + sub_id
            offs_2h = tl.arange(0, 2 * H)
            for b_e in tl.range(vid, BATCH, CORES * 2, disable_licm=True):
                blk = tl.load(Lse_tmp + b_e.to(tl.int64) * (2 * H) + offs_2h).reshape(
                    2, H
                )
                tl.store(
                    Lse + b_e.to(tl.int64) * (2 * H) + offs_2h,
                    tl.trans(blk).reshape(2 * H),
                )
