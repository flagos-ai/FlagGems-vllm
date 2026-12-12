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
if CUSTOM_OPS_SPEC is not None and {"tile_set_flag", "tile_wait_flag"}.issubset(
    vars(tle.dsa)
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
def _quantize_s8_rint_f16(x_f16):
    # Lowered directly to vconv_f162s8r (no cast custom op).
    return tle.dsa.ascend.rint(x_f16).to(tl.int8, overflow_mode="saturate")


@triton.jit
def _quantize_s8_rint(x_f32):
    return _quantize_s8_rint_f16(x_f32.to(tl.float16))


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
            Q + q_row0 * 512,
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
            Q + q_row1 * 512,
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
            QR + q_row0 * 64,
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
            QR + q_row1 * 64,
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
            Q + q_row * 512,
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
            QR + q_row * 64,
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
    kc_l1,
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
        kt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            K + pg0 * (64 * 512),
            1,
            128,
            512,
            0,
            512,
            128,
            1,
            0,
            out=tle.dsa.to_tensor(kc_l1, writable=True),
        )
        tle.dsa.to_buffer(kt, bind_buffer=kc_l1)
    else:
        k_sub0 = tle.dsa.subview(kc_l1, [0, 0, 0], [16, 64, 32], [1, 1, 1])
        kt0 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            K + pg0 * (64 * 512),
            1,
            64,
            512,
            0,
            512,
            128,
            1,
            0,
            out=tle.dsa.to_tensor(k_sub0, writable=True),
        )
        tle.dsa.to_buffer(kt0, bind_buffer=k_sub0)
        k_sub1 = tle.dsa.subview(kc_l1, [0, 64, 0], [16, 64, 32], [1, 1, 1])
        kt1 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            K + pg1 * (64 * 512),
            1,
            64,
            512,
            0,
            512,
            128,
            1,
            0,
            out=tle.dsa.to_tensor(k_sub1, writable=True),
        )
        tle.dsa.to_buffer(kt1, bind_buffer=k_sub1)


@triton.jit
def _cube_copy_kr_chunk(
    KR,
    Table,
    krc_l1,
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
        krt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            KR + pg0 * (64 * 64),
            1,
            128,
            64,
            0,
            64,
            128,
            1,
            0,
            out=tle.dsa.to_tensor(krc_l1, writable=True),
        )
        tle.dsa.to_buffer(krt, bind_buffer=krc_l1)
    else:
        kr_sub0 = tle.dsa.subview(krc_l1, [0, 0, 0], [4, 64, 16], [1, 1, 1])
        krt0 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            KR + pg0 * (64 * 64),
            1,
            64,
            64,
            0,
            64,
            128,
            1,
            0,
            out=tle.dsa.to_tensor(kr_sub0, writable=True),
        )
        tle.dsa.to_buffer(krt0, bind_buffer=kr_sub0)
        kr_sub1 = tle.dsa.subview(krc_l1, [0, 64, 0], [4, 64, 16], [1, 1, 1])
        krt1 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            KR + pg1 * (64 * 64),
            1,
            64,
            64,
            0,
            64,
            128,
            1,
            0,
            out=tle.dsa.to_tensor(kr_sub1, writable=True),
        )
        tle.dsa.to_buffer(krt1, bind_buffer=kr_sub1)


@triton.jit
def _cube_qk_s8_tile(
    q_l1_r,
    kc_l1_r,
    c_l0,
    C_dst,
    step_start: tl.constexpr,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
):
    M_FRACTS: tl.constexpr = M // 16
    for part in tl.static_range(0, 2):
        step = step_start + part
        l0_off = (step & 1) * 32768
        if step >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (step_start + part) & 1)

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
        tle_raw.call(
            "ascend_load_data_l12l0b",
            l0_off,
            kc_l1_r,
            part * 64,
            0,
            1,
            False,
            64,
            0,
            0,
        )

        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (step_start + part) & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (step_start + part) & 1)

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
        tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (step_start + part) & 1)

    c_fix = tle.dsa.to_tensor(c_l0, writable=False)
    dst_stride: tl.constexpr = 128 if PLANAR_CR else 384
    tle_raw.call(
        "ascend_fixpipe_l0c2gm",
        C_dst,
        c_fix,
        128,
        M,
        M,
        dst_stride,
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
def _cube_rope_bf16_tile(
    qr_l1_r,
    krc_l1_r,
    r_l0,
    R_dst,
    K,
    Table,
    next_kc_l1,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    r_step: tl.constexpr,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
    DO_REFILL_NEXT_K: tl.constexpr,
    REFILL_NEXT_K,
):
    M_FRACTS: tl.constexpr = M // 16
    r_off = (r_step & 1) * 32768
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, r_step & 1)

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
    tle_raw.call(
        "ascend_load_data_l12l0b",
        r_off,
        krc_l1_r,
        0,
        0,
        1,
        False,
        32,
        0,
        0,
    )
    if DO_REFILL_NEXT_K:
        if REFILL_NEXT_K:
            _cube_copy_k_chunk(K, Table, next_kc_l1, tab_base, group + 1, pages, ch)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, r_step & 1)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, r_step & 1)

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
    tle.dsa.to_buffer(r_t, bind_buffer=r_l0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, r_step & 1)

    r_fix = tle.dsa.to_tensor(r_l0, writable=False)
    dst_stride: tl.constexpr = 128 if PLANAR_CR else 384
    tle_raw.call(
        "ascend_fixpipe_l0c2gm",
        R_dst,
        r_fix,
        128,
        M,
        M,
        dst_stride,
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
def _cube_qk_rope_window(
    q_l1,
    qr_l1,
    k_l1_0,
    k_l1_1,
    k_l1_2,
    next_k_l1_0,
    next_k_l1_1,
    next_k_l1_2,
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
    kr_l1_0 = tle.dsa.alloc([4, 128, 16], tl.bfloat16, tle.dsa.ascend.L1)
    kr_l1_1 = tle.dsa.alloc([4, 128, 16], tl.bfloat16, tle.dsa.ascend.L1)
    kr_l1_2 = tle.dsa.alloc([4, 128, 16], tl.bfloat16, tle.dsa.ascend.L1)
    if DB_L0C:
        c_l0_0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
        c_l0_1 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
        r_l0_0 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)
        r_l0_1 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)
    else:
        c_l0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
        r_l0 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)

    if not K_PRELOADED:
        _cube_copy_k_chunk(K, Table, k_l1_0, tab_base, group, pages, 0)
    _cube_copy_kr_chunk(KR, Table, kr_l1_0, tab_base, group, pages, 0)

    q_l1_r = tle.dsa.to_tensor(q_l1, writable=False)
    qr_l1_r = tle.dsa.to_tensor(qr_l1, writable=False)

    for ch in tl.static_range(0, 3):
        if ch == 0:
            if not K_PRELOADED:
                _cube_copy_k_chunk(K, Table, k_l1_1, tab_base, group, pages, 1)
            _cube_copy_kr_chunk(KR, Table, kr_l1_1, tab_base, group, pages, 1)
            kc_l1 = k_l1_0
            krc_l1 = kr_l1_0
            next_kc_l1 = next_k_l1_0
        elif ch == 1:
            if not K_PRELOADED:
                _cube_copy_k_chunk(K, Table, k_l1_2, tab_base, group, pages, 2)
            _cube_copy_kr_chunk(KR, Table, kr_l1_2, tab_base, group, pages, 2)
            kc_l1 = k_l1_1
            krc_l1 = kr_l1_1
            next_kc_l1 = next_k_l1_1
        else:
            kc_l1 = k_l1_2
            krc_l1 = kr_l1_2
            next_kc_l1 = next_k_l1_2

        kc_l1_r = tle.dsa.to_tensor(kc_l1, writable=False)
        ch_off = (ch * (M * 128)) if PLANAR_CR else (ch * 128)
        if DB_L0C and (ch & 1) == 0:
            _cube_qk_s8_tile(
                q_l1_r, kc_l1_r, c_l0_0, C + c_base + ch_off, ch * 3, M, PLANAR_CR
            )
        elif DB_L0C:
            _cube_qk_s8_tile(
                q_l1_r, kc_l1_r, c_l0_1, C + c_base + ch_off, ch * 3, M, PLANAR_CR
            )
        else:
            _cube_qk_s8_tile(
                q_l1_r, kc_l1_r, c_l0, C + c_base + ch_off, ch * 3, M, PLANAR_CR
            )

        krc_l1_r = tle.dsa.to_tensor(krc_l1, writable=False)

        if DB_L0C and (ch & 1) == 0:
            _cube_rope_bf16_tile(
                qr_l1_r,
                krc_l1_r,
                r_l0_0,
                R + c_base + ch_off,
                K,
                Table,
                next_kc_l1,
                tab_base,
                group,
                pages,
                ch,
                ch * 3 + 2,
                M,
                PLANAR_CR,
                not K_PRELOADED,
                REFILL_NEXT_K,
            )
        elif DB_L0C:
            _cube_rope_bf16_tile(
                qr_l1_r,
                krc_l1_r,
                r_l0_1,
                R + c_base + ch_off,
                K,
                Table,
                next_kc_l1,
                tab_base,
                group,
                pages,
                ch,
                ch * 3 + 2,
                M,
                PLANAR_CR,
                not K_PRELOADED,
                REFILL_NEXT_K,
            )
        else:
            _cube_rope_bf16_tile(
                qr_l1_r,
                krc_l1_r,
                r_l0,
                R + c_base + ch_off,
                K,
                Table,
                next_kc_l1,
                tab_base,
                group,
                pages,
                ch,
                ch * 3 + 2,
                M,
                PLANAR_CR,
                not K_PRELOADED,
                REFILL_NEXT_K,
            )

    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)


@triton.jit
def _cube_pv_single(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1_0,
    v_l1_1,
    v_l1_2,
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
    M_FRACTS: tl.constexpr = M // 16
    PV_N: tl.constexpr = 256 if M <= 64 else 128
    PV_NT: tl.constexpr = 512 // PV_N
    PV_B_REP: tl.constexpr = PV_N // 32
    PV_B_FRACTS: tl.constexpr = PV_N // 16
    c_l0_0 = tle.dsa.alloc([M, PV_N], tl.int32, tle.dsa.ascend.L0C)
    c_l0_1 = tle.dsa.alloc([M, PV_N], tl.int32, tle.dsa.ascend.L0C)

    if PLANAR_P:
        p_l1_0 = tle.dsa.alloc([4, M, 32], tl.int8, tle.dsa.ascend.L1)
        p_l1_1 = tle.dsa.alloc([4, M, 32], tl.int8, tle.dsa.ascend.L1)
        p_l1_2 = tle.dsa.alloc([4, M, 32], tl.int8, tle.dsa.ascend.L1)
        p_t0 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            p_gm_ptr,
            1,
            M,
            128,
            0,
            128,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(p_l1_0, writable=True),
        )
        tle.dsa.to_buffer(p_t0, bind_buffer=p_l1_0)
        p_t1 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            p_gm_ptr + M * 128,
            1,
            M,
            128,
            0,
            128,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(p_l1_1, writable=True),
        )
        tle.dsa.to_buffer(p_t1, bind_buffer=p_l1_1)
        p_t2 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            p_gm_ptr + 2 * (M * 128),
            1,
            M,
            128,
            0,
            128,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(p_l1_2, writable=True),
        )
        tle.dsa.to_buffer(p_t2, bind_buffer=p_l1_2)
        p_r_0 = tle.dsa.to_tensor(p_l1_0, writable=False)
        p_r_1 = tle.dsa.to_tensor(p_l1_1, writable=False)
        p_r_2 = tle.dsa.to_tensor(p_l1_2, writable=False)
    else:
        p_l1 = tle.dsa.alloc([NCHUNKS * 4, M, 32], tl.int8, tle.dsa.ascend.L1)
        p_t = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            p_gm_ptr,
            1,
            M,
            NCHUNKS * 128,
            0,
            NCHUNKS * 128,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(p_l1, writable=True),
        )
        tle.dsa.to_buffer(p_t, bind_buffer=p_l1)
        p_l1_r = tle.dsa.to_tensor(p_l1, writable=False)

    v_r_0 = tle.dsa.to_tensor(v_l1_0, writable=False)
    v_r_1 = tle.dsa.to_tensor(v_l1_1, writable=False)
    v_r_2 = tle.dsa.to_tensor(v_l1_2, writable=False)

    for nt in tl.static_range(0, PV_NT):
        c_bank = nt & 1

        for kt in tl.static_range(0, NCHUNKS):
            step_idx = nt * NCHUNKS + kt
            l0_bank = step_idx & 1
            l0_off = l0_bank * 32768
            if step_idx >= 2:
                tle.dsa.tile_wait_flag(
                    TILE_PIPE_M, TILE_PIPE_MTE1, (nt * NCHUNKS + kt) & 1
                )

            if PLANAR_P:
                p_src_r = p_r_0 if kt == 0 else (p_r_1 if kt == 1 else p_r_2)
                p_base_f = 0
            else:
                p_src_r = p_l1_r
                p_base_f = (kt * 4) * M_FRACTS

            for m_blk in tl.static_range(0, M_FRACTS):
                tle_raw.call(
                    "ascend_load_data_l12l0a",
                    l0_off + m_blk * 4 * 512,
                    p_src_r,
                    p_base_f + m_blk,
                    0,
                    M_FRACTS,
                    False,
                    4,
                    0,
                    0,
                )
            v_src_r = v_r_0 if kt == 0 else (v_r_1 if kt == 1 else v_r_2)
            for kb in tl.static_range(0, 4):
                tle_raw.call(
                    "ascend_load_data_l12l0b_transpose",
                    l0_off + kb * PV_B_FRACTS * 512,
                    v_src_r,
                    (nt * PV_B_REP) * 4 + kb,
                    PV_B_REP,
                    4,
                    1,
                    0,
                    0,
                )

            if nt == PV_NT - 1:
                if DO_REFILL_K:
                    v_dst = v_l1_0 if kt == 0 else (v_l1_1 if kt == 1 else v_l1_2)
                    _cube_copy_k_chunk(
                        K,
                        Table,
                        v_dst,
                        tab_base,
                        refill_group,
                        pages,
                        kt,
                        PAGES_PER_GRP,
                    )

            tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (nt * NCHUNKS + kt) & 1)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (nt * NCHUNKS + kt) & 1)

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
            tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (nt * NCHUNKS + kt) & 1)

        if c_bank == 0:
            c_fix_t = tle.dsa.to_tensor(c_l0_0, writable=False)
        else:
            c_fix_t = tle.dsa.to_tensor(c_l0_1, writable=False)
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            pv_gm_ptr + nt * PV_N,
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
