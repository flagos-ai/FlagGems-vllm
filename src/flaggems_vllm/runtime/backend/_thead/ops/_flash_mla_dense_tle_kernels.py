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

"""FlagTree TLE main decode kernels and localized u8 x s8 PV helpers for PPU Dense W8A8."""

from __future__ import annotations

import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

from flaggems_vllm.runtime.backend._thead.ops._flash_mla_w8a8_common import (
    LN_2,
    sum_pair,
    swizzled_2d,
    swizzled_3d,
)

# Guard signed INT32 accumulator (max 62000 * 255 * 127 = 2.008e9 < INT32_MAX).
_DENSE_MAX_SAFE_SEQLEN = tl.constexpr(62000)


# Localized u8 x s8 PV MMA helpers (4 single-instruction PPU wrappers).
@triton.jit
def _ldmatrix_x4(addr):
    return tl.inline_asm_elementwise(
        "ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        [addr],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ldmatrix_x4_trans(addr):
    return tl.inline_asm_elementwise(
        "ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        [addr],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _prmt(a, b, sel: tl.constexpr):
    return tl.inline_asm_elementwise(
        f"ppu.prmt.b32 $0, $1, $2, {sel};",
        "=r,r,r",
        [a, b],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, c4, c5, c6, c7):
    return tl.inline_asm_elementwise(
        "ppu.mma.sync.aligned.m16n16k32.row.col.s32.u8.s8.s32 "
        "{ $0, $1, $2, $3, $4, $5, $6, $7 }, "
        "{ $8, $9, $10, $11 }, { $12, $13, $14, $15 }, "
        "{ $16, $17, $18, $19, $20, $21, $22, $23 };",
        "=r,=r,=r,=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,0,1,2,3,4,5,6,7",
        [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, c4, c5, c6, c7],
        dtype=(
            tl.int32,
            tl.int32,
            tl.int32,
            tl.int32,
            tl.int32,
            tl.int32,
            tl.int32,
            tl.int32,
        ),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _load_b_frag(v_sm, rv, col_v, NTID: tl.constexpr):
    r0, r1, r2, r3 = _ldmatrix_x4_trans(
        tle.gpu.local_ptr(v_sm, indices=(rv, col_v), shape=(NTID,))
        .to(tl.int64)
        .to(tl.int32)
    )
    return (
        _prmt(r0, r1, "0x6420"),
        _prmt(r2, r3, "0x6420"),
        _prmt(r0, r1, "0x7531"),
        _prmt(r2, r3, "0x7531"),
    )


@triton.jit
def _pv_k32_m1_n4(
    p_sm,
    v_sm,
    k_off,
    pv_h,
    pv_f,
    lane,
    r8,
    t0,
    t1,
    t2,
    t3,
    PV_FW: tl.constexpr,
    NTID: tl.constexpr,
):
    ra0 = pv_h * 16 + (lane & 7) + ((lane & 16) >> 1)
    ca = k_off + ((lane & 8) << 1)
    a0, a1, a2, a3 = _ldmatrix_x4(
        tle.gpu.local_ptr(p_sm, indices=(ra0, ca), shape=(NTID,))
        .to(tl.int64)
        .to(tl.int32)
    )
    rv = k_off + (lane & 24) + (r8 >> 1) + ((r8 & 1) << 2)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 0 * PV_FW) * 16, NTID)
    t0 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t0)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 1 * PV_FW) * 16, NTID)
    t1 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t1)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 2 * PV_FW) * 16, NTID)
    t2 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t2)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 3 * PV_FW) * 16, NTID)
    t3 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t3)
    return t0, t1, t2, t3


@triton.jit
def _pv_k64_m1_n4(
    p_sm,
    v_sm,
    pv_h,
    pv_f,
    lane,
    r8,
    t0,
    t1,
    t2,
    t3,
    PV_FW: tl.constexpr,
    NTID: tl.constexpr,
):
    t0, t1, t2, t3 = _pv_k32_m1_n4(
        p_sm, v_sm, 0, pv_h, pv_f, lane, r8, t0, t1, t2, t3, PV_FW, NTID
    )
    return _pv_k32_m1_n4(
        p_sm, v_sm, 32, pv_h, pv_f, lane, r8, t0, t1, t2, t3, PV_FW, NTID
    )


@triton.jit
def _pv_k32_m1_n8(
    p_sm,
    v_sm,
    k_off,
    pv_h,
    pv_f,
    lane,
    r8,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    PV_FW: tl.constexpr,
    NTID: tl.constexpr,
):
    ra0 = pv_h * 16 + (lane & 7) + ((lane & 16) >> 1)
    ca = k_off + ((lane & 8) << 1)
    a0, a1, a2, a3 = _ldmatrix_x4(
        tle.gpu.local_ptr(p_sm, indices=(ra0, ca), shape=(NTID,))
        .to(tl.int64)
        .to(tl.int32)
    )
    rv = k_off + (lane & 24) + (r8 >> 1) + ((r8 & 1) << 2)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 0 * PV_FW) * 16, NTID)
    t0 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t0)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 1 * PV_FW) * 16, NTID)
    t1 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t1)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 2 * PV_FW) * 16, NTID)
    t2 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t2)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 3 * PV_FW) * 16, NTID)
    t3 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t3)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 4 * PV_FW) * 16, NTID)
    t4 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t4)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 5 * PV_FW) * 16, NTID)
    t5 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t5)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 6 * PV_FW) * 16, NTID)
    t6 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t6)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 7 * PV_FW) * 16, NTID)
    t7 = _mma_u8s8(a0, a1, a2, a3, b0, b1, b2, b3, *t7)
    return t0, t1, t2, t3, t4, t5, t6, t7


@triton.jit
def _pv_k64_m1_n8(
    p_sm,
    v_sm,
    pv_h,
    pv_f,
    lane,
    r8,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    PV_FW: tl.constexpr,
    NTID: tl.constexpr,
):
    t0, t1, t2, t3, t4, t5, t6, t7 = _pv_k32_m1_n8(
        p_sm, v_sm, 0, pv_h, pv_f, lane, r8, t0, t1, t2, t3, t4, t5, t6, t7, PV_FW, NTID
    )
    return _pv_k32_m1_n8(
        p_sm,
        v_sm,
        32,
        pv_h,
        pv_f,
        lane,
        r8,
        t0,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        PV_FW,
        NTID,
    )


@triton.jit
def _pv_k32_m2_n8(
    p_sm,
    v_sm,
    k_off,
    pv_h,
    pv_f,
    lane,
    r8,
    m0n0,
    m0n1,
    m0n2,
    m0n3,
    m0n4,
    m0n5,
    m0n6,
    m0n7,
    m1n0,
    m1n1,
    m1n2,
    m1n3,
    m1n4,
    m1n5,
    m1n6,
    m1n7,
    PV_HW: tl.constexpr,
    PV_FW: tl.constexpr,
    NTID: tl.constexpr,
):
    ra0 = (pv_h + 0 * PV_HW) * 16 + (lane & 7) + ((lane & 16) >> 1)
    ra1 = (pv_h + 1 * PV_HW) * 16 + (lane & 7) + ((lane & 16) >> 1)
    ca = k_off + ((lane & 8) << 1)
    a00, a01, a02, a03 = _ldmatrix_x4(
        tle.gpu.local_ptr(p_sm, indices=(ra0, ca), shape=(NTID,))
        .to(tl.int64)
        .to(tl.int32)
    )
    a10, a11, a12, a13 = _ldmatrix_x4(
        tle.gpu.local_ptr(p_sm, indices=(ra1, ca), shape=(NTID,))
        .to(tl.int64)
        .to(tl.int32)
    )
    rv = k_off + (lane & 24) + (r8 >> 1) + ((r8 & 1) << 2)

    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 0 * PV_FW) * 16, NTID)
    m0n0 = _mma_u8s8(a00, a01, a02, a03, b0, b1, b2, b3, *m0n0)
    m1n0 = _mma_u8s8(a10, a11, a12, a13, b0, b1, b2, b3, *m1n0)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 1 * PV_FW) * 16, NTID)
    m0n1 = _mma_u8s8(a00, a01, a02, a03, b0, b1, b2, b3, *m0n1)
    m1n1 = _mma_u8s8(a10, a11, a12, a13, b0, b1, b2, b3, *m1n1)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 2 * PV_FW) * 16, NTID)
    m0n2 = _mma_u8s8(a00, a01, a02, a03, b0, b1, b2, b3, *m0n2)
    m1n2 = _mma_u8s8(a10, a11, a12, a13, b0, b1, b2, b3, *m1n2)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 3 * PV_FW) * 16, NTID)
    m0n3 = _mma_u8s8(a00, a01, a02, a03, b0, b1, b2, b3, *m0n3)
    m1n3 = _mma_u8s8(a10, a11, a12, a13, b0, b1, b2, b3, *m1n3)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 4 * PV_FW) * 16, NTID)
    m0n4 = _mma_u8s8(a00, a01, a02, a03, b0, b1, b2, b3, *m0n4)
    m1n4 = _mma_u8s8(a10, a11, a12, a13, b0, b1, b2, b3, *m1n4)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 5 * PV_FW) * 16, NTID)
    m0n5 = _mma_u8s8(a00, a01, a02, a03, b0, b1, b2, b3, *m0n5)
    m1n5 = _mma_u8s8(a10, a11, a12, a13, b0, b1, b2, b3, *m1n5)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 6 * PV_FW) * 16, NTID)
    m0n6 = _mma_u8s8(a00, a01, a02, a03, b0, b1, b2, b3, *m0n6)
    m1n6 = _mma_u8s8(a10, a11, a12, a13, b0, b1, b2, b3, *m1n6)
    b0, b1, b2, b3 = _load_b_frag(v_sm, rv, (pv_f + 7 * PV_FW) * 16, NTID)
    m0n7 = _mma_u8s8(a00, a01, a02, a03, b0, b1, b2, b3, *m0n7)
    m1n7 = _mma_u8s8(a10, a11, a12, a13, b0, b1, b2, b3, *m1n7)
    return (
        m0n0,
        m0n1,
        m0n2,
        m0n3,
        m0n4,
        m0n5,
        m0n6,
        m0n7,
        m1n0,
        m1n1,
        m1n2,
        m1n3,
        m1n4,
        m1n5,
        m1n6,
        m1n7,
    )


@triton.jit
def _pv_k64_m2_n8(
    p_sm,
    v_sm,
    pv_h,
    pv_f,
    lane,
    r8,
    accs,
    PV_HW: tl.constexpr,
    PV_FW: tl.constexpr,
    NTID: tl.constexpr,
):
    accs = _pv_k32_m2_n8(p_sm, v_sm, 0, pv_h, pv_f, lane, r8, *accs, PV_HW, PV_FW, NTID)
    return _pv_k32_m2_n8(
        p_sm, v_sm, 32, pv_h, pv_f, lane, r8, *accs, PV_HW, PV_FW, NTID
    )


@triton.jit
def _store_tile_out(
    Out,
    PartAcc,
    tile,
    row0,
    col0,
    inv0,
    inv1,
    b_off,
    h_base,
    slot,
    TH,
    BH: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    c0, c1, c2, c3, c4, c5, c6, c7 = tile
    if slot < 0:
        r0_g = b_off + h_base + row0
        r1_g = r0_g + 8
        m0 = (h_base + row0) < TH
        m1 = (h_base + row0 + 8) < TH
        tl.store(
            Out + r0_g * 512 + col0 + 0,
            (c0.to(tl.float32) * inv0).to(OUT_DTYPE),
            mask=m0,
        )
        tl.store(
            Out + r0_g * 512 + col0 + 8,
            (c1.to(tl.float32) * inv0).to(OUT_DTYPE),
            mask=m0,
        )
        tl.store(
            Out + r0_g * 512 + col0 + 1,
            (c2.to(tl.float32) * inv0).to(OUT_DTYPE),
            mask=m0,
        )
        tl.store(
            Out + r0_g * 512 + col0 + 9,
            (c3.to(tl.float32) * inv0).to(OUT_DTYPE),
            mask=m0,
        )
        tl.store(
            Out + r1_g * 512 + col0 + 0,
            (c4.to(tl.float32) * inv1).to(OUT_DTYPE),
            mask=m1,
        )
        tl.store(
            Out + r1_g * 512 + col0 + 8,
            (c5.to(tl.float32) * inv1).to(OUT_DTYPE),
            mask=m1,
        )
        tl.store(
            Out + r1_g * 512 + col0 + 1,
            (c6.to(tl.float32) * inv1).to(OUT_DTYPE),
            mask=m1,
        )
        tl.store(
            Out + r1_g * 512 + col0 + 9,
            (c7.to(tl.float32) * inv1).to(OUT_DTYPE),
            mask=m1,
        )
    else:
        p0 = slot.to(tl.int64) * BH + row0
        p1 = p0 + 8
        tl.store(PartAcc + p0 * 512 + col0 + 0, c0)
        tl.store(PartAcc + p0 * 512 + col0 + 8, c1)
        tl.store(PartAcc + p0 * 512 + col0 + 1, c2)
        tl.store(PartAcc + p0 * 512 + col0 + 9, c3)
        tl.store(PartAcc + p1 * 512 + col0 + 0, c4)
        tl.store(PartAcc + p1 * 512 + col0 + 8, c5)
        tl.store(PartAcc + p1 * 512 + col0 + 1, c6)
        tl.store(PartAcc + p1 * 512 + col0 + 9, c7)


@triton.jit
def _store_m4_tiles(
    Out,
    PartAcc,
    t0,
    t1,
    t2,
    t3,
    r0,
    pv_f,
    quad,
    inv0,
    inv1,
    b_off,
    h_base,
    slot,
    PV_FW: tl.constexpr,
    TH,
    BH: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    _store_tile_out(
        Out,
        PartAcc,
        t0,
        r0,
        (pv_f + 0 * PV_FW) * 16 + quad * 2,
        inv0,
        inv1,
        b_off,
        h_base,
        slot,
        TH,
        BH,
        OUT_DTYPE,
    )
    _store_tile_out(
        Out,
        PartAcc,
        t1,
        r0,
        (pv_f + 1 * PV_FW) * 16 + quad * 2,
        inv0,
        inv1,
        b_off,
        h_base,
        slot,
        TH,
        BH,
        OUT_DTYPE,
    )
    _store_tile_out(
        Out,
        PartAcc,
        t2,
        r0,
        (pv_f + 2 * PV_FW) * 16 + quad * 2,
        inv0,
        inv1,
        b_off,
        h_base,
        slot,
        TH,
        BH,
        OUT_DTYPE,
    )
    _store_tile_out(
        Out,
        PartAcc,
        t3,
        r0,
        (pv_f + 3 * PV_FW) * 16 + quad * 2,
        inv0,
        inv1,
        b_off,
        h_base,
        slot,
        TH,
        BH,
        OUT_DTYPE,
    )


@triton.jit
def _store_m8_tiles(
    Out,
    PartAcc,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    r0,
    pv_f,
    quad,
    inv0,
    inv1,
    b_off,
    h_base,
    slot,
    PV_FW: tl.constexpr,
    TH,
    BH: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    _store_m4_tiles(
        Out,
        PartAcc,
        t0,
        t1,
        t2,
        t3,
        r0,
        pv_f,
        quad,
        inv0,
        inv1,
        b_off,
        h_base,
        slot,
        PV_FW,
        TH,
        BH,
        OUT_DTYPE,
    )
    _store_tile_out(
        Out,
        PartAcc,
        t4,
        r0,
        (pv_f + 4 * PV_FW) * 16 + quad * 2,
        inv0,
        inv1,
        b_off,
        h_base,
        slot,
        TH,
        BH,
        OUT_DTYPE,
    )
    _store_tile_out(
        Out,
        PartAcc,
        t5,
        r0,
        (pv_f + 5 * PV_FW) * 16 + quad * 2,
        inv0,
        inv1,
        b_off,
        h_base,
        slot,
        TH,
        BH,
        OUT_DTYPE,
    )
    _store_tile_out(
        Out,
        PartAcc,
        t6,
        r0,
        (pv_f + 6 * PV_FW) * 16 + quad * 2,
        inv0,
        inv1,
        b_off,
        h_base,
        slot,
        TH,
        BH,
        OUT_DTYPE,
    )
    _store_tile_out(
        Out,
        PartAcc,
        t7,
        r0,
        (pv_f + 7 * PV_FW) * 16 + quad * 2,
        inv0,
        inv1,
        b_off,
        h_base,
        slot,
        TH,
        BH,
        OUT_DTYPE,
    )


@triton.jit
def _qk_softmax_to_p_sm(
    q_sm,
    qr_sm,
    k_slot,
    kr_slot,
    p_sm,
    qs,
    ks_c,
    m_shift,
    inv_ps,
    BH: tl.constexpr,
    BN: tl.constexpr,
):
    k = tl.load(tle.gpu.local_ptr(k_slot))
    qk = tl.dot(tl.load(tle.gpu.local_ptr(q_sm)), tl.trans(k), out_dtype=tl.int32).to(
        tl.float32
    )
    kr = tl.load(tle.gpu.local_ptr(kr_slot))
    qk = tl.dot(
        tl.load(tle.gpu.local_ptr(qr_sm)), tl.trans(kr), qk, out_dtype=tl.float32
    )
    s = qk * qs[:, None] * ks_c[None, :] - m_shift[:, None]
    p = tl.exp2(s)
    w = p * (ks_c[None, :] * inv_ps)
    wc = tl.minimum(w, 255.0)
    wc_r = wc + 12582912.0
    qf = wc_r - 12582912.0
    pq_u8 = wc_r.to(tl.int32, bitcast=True).to(tl.uint8)
    res = tl.where(p < 1e16, tl.abs(w - qf), float("inf"))
    dp, de = tl.reduce((p, res), 1, sum_pair)
    p_re = tl.reshape(
        tl.trans(tl.reshape(pq_u8, [BH, 4, 4, 4]), (0, 1, 3, 2)), [BH, BN]
    )
    tl.store(tle.gpu.local_ptr(p_sm), p_re)
    tl.debug_barrier()
    return dp, de


@triton.jit
def _qk_softmax_tail_to_p_sm(
    q_sm,
    qr_sm,
    k_slot,
    kr_slot,
    p_sm,
    qs,
    ks_t,
    m_shift,
    inv_ps,
    vm2d,
    BH: tl.constexpr,
    BN: tl.constexpr,
):
    k = tl.load(tle.gpu.local_ptr(k_slot))
    qk = tl.dot(tl.load(tle.gpu.local_ptr(q_sm)), tl.trans(k), out_dtype=tl.int32).to(
        tl.float32
    )
    kr = tl.load(tle.gpu.local_ptr(kr_slot))
    qk = tl.dot(
        tl.load(tle.gpu.local_ptr(qr_sm)), tl.trans(kr), qk, out_dtype=tl.float32
    )
    s = tl.where(
        vm2d, qk * qs[:, None] * ks_t[None, :] - m_shift[:, None], -float("inf")
    )
    p = tl.exp2(s)
    w = p * (ks_t[None, :] * inv_ps)
    wc = tl.minimum(w, 255.0)
    wc_r = wc + 12582912.0
    qf = wc_r - 12582912.0
    pq_u8 = tl.where(vm2d, wc_r.to(tl.int32, bitcast=True), 0).to(tl.uint8)
    res = tl.where(vm2d, tl.where(p < 1e16, tl.abs(w - qf), float("inf")), 0.0)
    dp, de = tl.reduce((p, res), 1, sum_pair)
    p_re = tl.reshape(
        tl.trans(tl.reshape(pq_u8, [BH, 4, 4, 4]), (0, 1, 3, 2)), [BH, BN]
    )
    tl.store(tle.gpu.local_ptr(p_sm), p_re)
    tl.debug_barrier()
    return dp, de


@triton.jit
def _epilogue_stats_and_inv(
    den,
    err,
    inv_ps,
    m_shift,
    raw_seqlen,
    seqlen,
    slot,
    b,
    h,
    h_loc,
    h_valid,
    h_safe,
    qrow,
    inv_sm,
    LSE,
    ErrBuf,
    PartDen,
    PartErr,
    TH: tl.constexpr,
    H_PER_Q: tl.constexpr,
    Q_CNT: tl.constexpr,
    BH: tl.constexpr,
    HAS_Q0_BOUNDARY: tl.constexpr,
    L1_THRESH: tl.constexpr,
):
    if slot < 0:
        inv = tl.where(den > 0.0, (1.0 / inv_ps) / den, 0.0)
        if HAS_Q0_BOUNDARY:
            row_empty = tl.where(h < H_PER_Q, raw_seqlen <= 1, raw_seqlen <= 0)
        else:
            row_empty = tl.broadcast_to(raw_seqlen <= 0, (BH,))
        ebound = tl.where(
            row_empty,
            0.0,
            tl.where(
                (den > 0.0) & (seqlen <= _DENSE_MAX_SAFE_SEQLEN),
                err * (128.0 * inv),
                float("inf"),
            ),
        )
        q_idx = h_safe // H_PER_Q
        h_idx = h_safe % H_PER_Q
        lse_ptr = LSE + b.to(tl.int64) * TH + h_idx.to(tl.int64) * Q_CNT + q_idx
        tl.store(
            lse_ptr,
            tl.where(den > 0.0, (m_shift + tl.log2(den)) * LN_2, -float("inf")),
            mask=h_valid,
        )
        tl.store(
            ErrBuf + qrow,
            tl.where(ebound <= L1_THRESH, ebound, float("inf")),
            mask=h_valid,
        )
        tl.store(tle.gpu.local_ptr(inv_sm), inv)
        tl.debug_barrier()
    else:
        tl.store(PartDen + slot * BH + h_loc, den)
        tl.store(PartErr + slot * BH + h_loc, err)


@triton.jit
def _dense_u8s8_tle_bh64_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Seqlens,
    MShift,
    InvPS,
    ChunkMeta,
    Counts,
    PartAcc,
    PartDen,
    PartErr,
    Out,
    LSE,
    ErrBuf,
    q_s0,
    q_s1,
    q_s2,
    qr_s0,
    qr_s1,
    qr_s2,
    qs_s0,
    qs_s1,
    qs_s2,
    kv_s0,
    kv_s1,
    kr_s0,
    kr_s1,
    ks_s0,
    ks_s1,
    bt_s0,
    scale_log2,
    TH: tl.constexpr,
    H_PER_Q: tl.constexpr,
    Q_CNT: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    CAUSAL: tl.constexpr,
    L1_THRESH: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    CONTIG_Q: tl.constexpr,
    KS_CONTIG: tl.constexpr,
):
    """BH=64 FlagTree TLE main decode kernel with localized u8 x s8 PV MMA."""
    cid = tl.program_id(0)
    if cid >= tl.load(Counts + 0):
        return
    meta = ChunkMeta + cid * 5
    b = tl.load(meta + 0)
    hg = tl.load(meta + 1)
    lo = tl.load(meta + 2)
    hi = tl.load(meta + 3)
    slot = tl.load(meta + 4)

    h_loc = tl.arange(0, BH)
    h_base = hg * BH
    h = h_base + h_loc
    h_valid = h < TH
    h_safe = tl.minimum(h, TH - 1)
    qrow = b.to(tl.int64) * TH + h_safe
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    cols = tl.arange(0, BN)

    if CONTIG_Q:
        q_ptrs = Q + qrow[:, None] * 512 + d512[None, :]
        qr_ptrs = QR + qrow[:, None] * 64 + d64[None, :]
        qs_ptrs = QS + qrow
    else:
        q_idx0 = h_safe // H_PER_Q
        h_idx0 = h_safe % H_PER_Q
        q_off = (
            b.to(tl.int64) * q_s0
            + q_idx0.to(tl.int64) * q_s1
            + h_idx0.to(tl.int64) * q_s2
        )
        qr_off = (
            b.to(tl.int64) * qr_s0
            + q_idx0.to(tl.int64) * qr_s1
            + h_idx0.to(tl.int64) * qr_s2
        )
        qs_off = (
            b.to(tl.int64) * qs_s0
            + q_idx0.to(tl.int64) * qs_s1
            + h_idx0.to(tl.int64) * qs_s2
        )
        q_ptrs = Q + q_off[:, None] + d512[None, :]
        qr_ptrs = QR + qr_off[:, None] + d64[None, :]
        qs_ptrs = QS + qs_off
    qs = tl.where(h_valid, tl.load(qs_ptrs) * scale_log2, 0.0)
    m_shift = tl.load(MShift + qrow)
    inv_ps = tl.load(InvPS + b)

    q_sm = tle.gpu.alloc(
        [BH, 512], dtype=tl.int8, scope=tle.gpu.smem, layout=swizzled_2d(16, 32)
    )
    qr_sm = tle.gpu.alloc(
        [BH, 64], dtype=OUT_DTYPE, scope=tle.gpu.smem, layout=swizzled_2d(8, 8)
    )
    tle.gpu.copy(q_ptrs, q_sm, [BH, 512], is_async=True)
    tle.gpu.copy(qr_ptrs, qr_sm, [BH, 64], is_async=True)
    tle.gpu.async_commit_group()

    k_buf = tle.gpu.alloc(
        [2, BN, 512], dtype=tl.int8, scope=tle.gpu.smem, layout=swizzled_3d(16, 32)
    )
    kr_buf = tle.gpu.alloc(
        [2, BN, 64], dtype=OUT_DTYPE, scope=tle.gpu.smem, layout=swizzled_3d(8, 8)
    )
    p_sm = tle.gpu.alloc(
        [BH, BN],
        dtype=tl.uint8,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
        layout=swizzled_2d(16, 4),
    )
    inv_sm = tle.gpu.alloc([BH], dtype=tl.float32, scope=tle.gpu.smem)

    raw_seqlen = tl.load(Seqlens + b)
    HAS_Q0_BOUNDARY: tl.constexpr = (Q_CNT == 2) and CAUSAL
    cta_all_q0 = (h_base + BH <= H_PER_Q) if HAS_Q0_BOUNDARY else False
    cta_mixed_q2 = (
        ((h_base < H_PER_Q) & (h_base + BH > H_PER_Q)) if HAS_Q0_BOUNDARY else False
    )
    seqlen = tl.maximum(raw_seqlen - 1, 0) if cta_all_q0 else raw_seqlen
    n_tiles_all = (seqlen + BN - 1) // BN
    n_full_all = (
        (tl.maximum(raw_seqlen - 1, 0) // BN) if cta_mixed_q2 else (seqlen // BN)
    )
    n_full_cnt = tl.maximum(tl.minimum(hi, n_full_all) - lo, 0)
    do_tail = (hi > n_full_all) & (n_full_all < n_tiles_all)

    NTID: tl.constexpr = 256
    PV_HW: tl.constexpr = 2
    PV_FW: tl.constexpr = 4
    tid = tl.arange(0, NTID)
    warp = tid >> 5
    lane = tid & 31
    lr = lane >> 2
    quad = lane & 3
    r8 = lane & 7
    pv_h = warp // PV_FW
    pv_f = warp % PV_FW

    z = tl.zeros([NTID], dtype=tl.int32)
    z8 = (z, z, z, z, z, z, z, z)
    accs = (
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
        z8,
    )

    bt_base = Table + b.to(tl.int64) * bt_s0
    den = tl.zeros([BH], dtype=tl.float32)
    err = tl.zeros([BH], dtype=tl.float32)

    if n_full_cnt > 0:
        p0 = tl.load(bt_base + lo).to(tl.int64)
        ks_c = tl.load(
            KS + p0 * ks_s0 + cols if KS_CONTIG else KS + p0 * ks_s0 + cols * ks_s1
        )
        tle.gpu.copy(
            KV + p0 * kv_s0 + cols[:, None] * kv_s1 + d512[None, :],
            k_buf.slot(0),
            [BN, 512],
            is_async=True,
        )
        tle.gpu.copy(
            KR + p0 * kr_s0 + cols[:, None] * kr_s1 + d64[None, :],
            kr_buf.slot(0),
            [BN, 64],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        for step in range(n_full_cnt):
            cur = step % 2
            nxt = (step + 1) % 2
            if step + 1 < n_full_cnt:
                pn = tl.load(bt_base + (lo + step + 1)).to(tl.int64)
                ks_n = tl.load(
                    KS + pn * ks_s0 + cols
                    if KS_CONTIG
                    else KS + pn * ks_s0 + cols * ks_s1
                )
                tle.gpu.copy(
                    KV + pn * kv_s0 + cols[:, None] * kv_s1 + d512[None, :],
                    k_buf.slot(nxt),
                    [BN, 512],
                    is_async=True,
                )
                tle.gpu.copy(
                    KR + pn * kr_s0 + cols[:, None] * kr_s1 + d64[None, :],
                    kr_buf.slot(nxt),
                    [BN, 64],
                    is_async=True,
                )
                tle.gpu.async_commit_group()
                tle.gpu.async_wait_group(1)
            else:
                ks_n = ks_c
                tle.gpu.async_wait_group(0)
            dp, de = _qk_softmax_to_p_sm(
                q_sm,
                qr_sm,
                k_buf.slot(cur),
                kr_buf.slot(cur),
                p_sm,
                qs,
                ks_c,
                m_shift,
                inv_ps,
                BH,
                BN,
            )
            den += dp
            err += de
            accs = _pv_k64_m2_n8(
                p_sm, k_buf.slot(cur), pv_h, pv_f, lane, r8, accs, PV_HW, PV_FW, NTID
            )
            ks_c = ks_n

    if do_tail:
        pt = tl.load(bt_base + n_full_all).to(tl.int64)
        vm1 = cols < (seqlen - n_full_all * BN)
        ks_t = tl.load(
            KS + pt * ks_s0 + cols if KS_CONTIG else KS + pt * ks_s0 + cols * ks_s1,
            mask=vm1,
            other=0.0,
        )
        tle.gpu.copy(
            KV + pt * kv_s0 + cols[:, None] * kv_s1 + d512[None, :],
            k_buf.slot(0),
            [BN, 512],
            mask=vm1[:, None],
            other=0,
            is_async=True,
        )
        tle.gpu.copy(
            KR + pt * kr_s0 + cols[:, None] * kr_s1 + d64[None, :],
            kr_buf.slot(0),
            [BN, 64],
            mask=vm1[:, None],
            other=0.0,
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        if HAS_Q0_BOUNDARY and cta_mixed_q2:
            rem0 = tl.maximum(raw_seqlen - 1, 0) - n_full_all * BN
            vm2d = tl.where(
                (h < H_PER_Q)[:, None], (cols < rem0)[None, :], vm1[None, :]
            )
        else:
            vm2d = tl.broadcast_to(vm1[None, :], (BH, BN))
        dp, de = _qk_softmax_tail_to_p_sm(
            q_sm,
            qr_sm,
            k_buf.slot(0),
            kr_buf.slot(0),
            p_sm,
            qs,
            ks_t,
            m_shift,
            inv_ps,
            vm2d,
            BH,
            BN,
        )
        den += dp
        err += de
        accs = _pv_k64_m2_n8(
            p_sm, k_buf.slot(0), pv_h, pv_f, lane, r8, accs, PV_HW, PV_FW, NTID
        )

    _epilogue_stats_and_inv(
        den,
        err,
        inv_ps,
        m_shift,
        raw_seqlen,
        seqlen,
        slot,
        b,
        h,
        h_loc,
        h_valid,
        h_safe,
        qrow,
        inv_sm,
        LSE,
        ErrBuf,
        PartDen,
        PartErr,
        TH,
        H_PER_Q,
        Q_CNT,
        BH,
        HAS_Q0_BOUNDARY,
        L1_THRESH,
    )
    b_off = b.to(tl.int64) * TH
    r0_m0 = (pv_h + 0 * PV_HW) * 16 + lr
    r0_m1 = (pv_h + 1 * PV_HW) * 16 + lr
    inv0_m0 = tl.load(tle.gpu.local_ptr(inv_sm, indices=(r0_m0,), shape=(NTID,)))
    inv1_m0 = tl.load(tle.gpu.local_ptr(inv_sm, indices=(r0_m0 + 8,), shape=(NTID,)))
    inv0_m1 = tl.load(tle.gpu.local_ptr(inv_sm, indices=(r0_m1,), shape=(NTID,)))
    inv1_m1 = tl.load(tle.gpu.local_ptr(inv_sm, indices=(r0_m1 + 8,), shape=(NTID,)))
    (
        m0n0,
        m0n1,
        m0n2,
        m0n3,
        m0n4,
        m0n5,
        m0n6,
        m0n7,
        m1n0,
        m1n1,
        m1n2,
        m1n3,
        m1n4,
        m1n5,
        m1n6,
        m1n7,
    ) = accs
    _store_m8_tiles(
        Out,
        PartAcc,
        m0n0,
        m0n1,
        m0n2,
        m0n3,
        m0n4,
        m0n5,
        m0n6,
        m0n7,
        r0_m0,
        pv_f,
        quad,
        inv0_m0,
        inv1_m0,
        b_off,
        h_base,
        slot,
        PV_FW,
        TH,
        BH,
        OUT_DTYPE,
    )
    _store_m8_tiles(
        Out,
        PartAcc,
        m1n0,
        m1n1,
        m1n2,
        m1n3,
        m1n4,
        m1n5,
        m1n6,
        m1n7,
        r0_m1,
        pv_f,
        quad,
        inv0_m1,
        inv1_m1,
        b_off,
        h_base,
        slot,
        PV_FW,
        TH,
        BH,
        OUT_DTYPE,
    )


@triton.jit
def _dense_u8s8_tle_bh16_32_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Seqlens,
    MShift,
    InvPS,
    ChunkMeta,
    Counts,
    PartAcc,
    PartDen,
    PartErr,
    Out,
    LSE,
    ErrBuf,
    q_s0,
    q_s1,
    q_s2,
    qr_s0,
    qr_s1,
    qr_s2,
    qs_s0,
    qs_s1,
    qs_s2,
    kv_s0,
    kv_s1,
    kr_s0,
    kr_s1,
    ks_s0,
    ks_s1,
    bt_s0,
    scale_log2,
    TH: tl.constexpr,
    H_PER_Q: tl.constexpr,
    Q_CNT: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    CAUSAL: tl.constexpr,
    L1_THRESH: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    CONTIG_Q: tl.constexpr,
    KS_CONTIG: tl.constexpr,
):
    """BH=16/32 FlagTree TLE main decode kernel with localized u8 x s8 PV MMA."""
    cid = tl.program_id(0)
    if cid >= tl.load(Counts + 0):
        return
    meta = ChunkMeta + cid * 5
    b = tl.load(meta + 0)
    hg = tl.load(meta + 1)
    lo = tl.load(meta + 2)
    hi = tl.load(meta + 3)
    slot = tl.load(meta + 4)

    h_loc = tl.arange(0, BH)
    h_base = hg * BH
    h = h_base + h_loc
    h_valid = h < TH
    h_safe = tl.minimum(h, TH - 1)
    qrow = b.to(tl.int64) * TH + h_safe
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    cols = tl.arange(0, BN)

    if CONTIG_Q:
        q_ptrs = Q + qrow[:, None] * 512 + d512[None, :]
        qr_ptrs = QR + qrow[:, None] * 64 + d64[None, :]
        qs_ptrs = QS + qrow
    else:
        q_idx0 = h_safe // H_PER_Q
        h_idx0 = h_safe % H_PER_Q
        q_off = (
            b.to(tl.int64) * q_s0
            + q_idx0.to(tl.int64) * q_s1
            + h_idx0.to(tl.int64) * q_s2
        )
        qr_off = (
            b.to(tl.int64) * qr_s0
            + q_idx0.to(tl.int64) * qr_s1
            + h_idx0.to(tl.int64) * qr_s2
        )
        qs_off = (
            b.to(tl.int64) * qs_s0
            + q_idx0.to(tl.int64) * qs_s1
            + h_idx0.to(tl.int64) * qs_s2
        )
        q_ptrs = Q + q_off[:, None] + d512[None, :]
        qr_ptrs = QR + qr_off[:, None] + d64[None, :]
        qs_ptrs = QS + qs_off
    qs = tl.where(h_valid, tl.load(qs_ptrs) * scale_log2, 0.0)
    m_shift = tl.load(MShift + qrow)
    inv_ps = tl.load(InvPS + b)

    q_sm = tle.gpu.alloc(
        [BH, 512], dtype=tl.int8, scope=tle.gpu.smem, layout=swizzled_2d(16, 32)
    )
    qr_sm = tle.gpu.alloc(
        [BH, 64], dtype=OUT_DTYPE, scope=tle.gpu.smem, layout=swizzled_2d(8, 8)
    )
    tle.gpu.copy(q_ptrs, q_sm, [BH, 512], is_async=True)
    tle.gpu.copy(qr_ptrs, qr_sm, [BH, 64], is_async=True)
    tle.gpu.async_commit_group()

    k_buf = tle.gpu.alloc(
        [2, BN, 512], dtype=tl.int8, scope=tle.gpu.smem, layout=swizzled_3d(16, 32)
    )
    kr_buf = tle.gpu.alloc(
        [2, BN, 64], dtype=OUT_DTYPE, scope=tle.gpu.smem, layout=swizzled_3d(8, 8)
    )
    p_sm = tle.gpu.alloc(
        [BH, BN],
        dtype=tl.uint8,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
        layout=swizzled_2d(16, 4),
    )
    inv_sm = tle.gpu.alloc([BH], dtype=tl.float32, scope=tle.gpu.smem)

    raw_seqlen = tl.load(Seqlens + b)
    HAS_Q0_BOUNDARY: tl.constexpr = (Q_CNT == 2) and CAUSAL
    cta_all_q0 = (h_base + BH <= H_PER_Q) if HAS_Q0_BOUNDARY else False
    cta_mixed_q2 = (
        ((h_base < H_PER_Q) & (h_base + BH > H_PER_Q)) if HAS_Q0_BOUNDARY else False
    )
    seqlen = tl.maximum(raw_seqlen - 1, 0) if cta_all_q0 else raw_seqlen
    n_tiles_all = (seqlen + BN - 1) // BN
    n_full_all = (
        (tl.maximum(raw_seqlen - 1, 0) // BN) if cta_mixed_q2 else (seqlen // BN)
    )
    n_full_cnt = tl.maximum(tl.minimum(hi, n_full_all) - lo, 0)
    do_tail = (hi > n_full_all) & (n_full_all < n_tiles_all)

    NTID: tl.constexpr = 256
    PV_FW: tl.constexpr = 8 if BH == 16 else 4
    tid = tl.arange(0, NTID)
    warp = tid >> 5
    lane = tid & 31
    lr = lane >> 2
    quad = lane & 3
    r8 = lane & 7
    pv_h = warp // PV_FW
    pv_f = warp % PV_FW

    z = tl.zeros([NTID], dtype=tl.int32)
    z8 = (z, z, z, z, z, z, z, z)
    t0, t1, t2, t3, t4, t5, t6, t7 = z8, z8, z8, z8, z8, z8, z8, z8

    bt_base = Table + b.to(tl.int64) * bt_s0
    den = tl.zeros([BH], dtype=tl.float32)
    err = tl.zeros([BH], dtype=tl.float32)

    if n_full_cnt > 0:
        p0 = tl.load(bt_base + lo).to(tl.int64)
        ks_c = tl.load(
            KS + p0 * ks_s0 + cols if KS_CONTIG else KS + p0 * ks_s0 + cols * ks_s1
        )
        tle.gpu.copy(
            KV + p0 * kv_s0 + cols[:, None] * kv_s1 + d512[None, :],
            k_buf.slot(0),
            [BN, 512],
            is_async=True,
        )
        tle.gpu.copy(
            KR + p0 * kr_s0 + cols[:, None] * kr_s1 + d64[None, :],
            kr_buf.slot(0),
            [BN, 64],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        for step in range(n_full_cnt):
            cur = step % 2
            nxt = (step + 1) % 2
            if step + 1 < n_full_cnt:
                pn = tl.load(bt_base + (lo + step + 1)).to(tl.int64)
                ks_n = tl.load(
                    KS + pn * ks_s0 + cols
                    if KS_CONTIG
                    else KS + pn * ks_s0 + cols * ks_s1
                )
                tle.gpu.copy(
                    KV + pn * kv_s0 + cols[:, None] * kv_s1 + d512[None, :],
                    k_buf.slot(nxt),
                    [BN, 512],
                    is_async=True,
                )
                tle.gpu.copy(
                    KR + pn * kr_s0 + cols[:, None] * kr_s1 + d64[None, :],
                    kr_buf.slot(nxt),
                    [BN, 64],
                    is_async=True,
                )
                tle.gpu.async_commit_group()
                tle.gpu.async_wait_group(1)
            else:
                ks_n = ks_c
                tle.gpu.async_wait_group(0)
            dp, de = _qk_softmax_to_p_sm(
                q_sm,
                qr_sm,
                k_buf.slot(cur),
                kr_buf.slot(cur),
                p_sm,
                qs,
                ks_c,
                m_shift,
                inv_ps,
                BH,
                BN,
            )
            den += dp
            err += de
            if BH == 16:
                t0, t1, t2, t3 = _pv_k64_m1_n4(
                    p_sm,
                    k_buf.slot(cur),
                    pv_h,
                    pv_f,
                    lane,
                    r8,
                    t0,
                    t1,
                    t2,
                    t3,
                    PV_FW,
                    NTID,
                )
            else:
                t0, t1, t2, t3, t4, t5, t6, t7 = _pv_k64_m1_n8(
                    p_sm,
                    k_buf.slot(cur),
                    pv_h,
                    pv_f,
                    lane,
                    r8,
                    t0,
                    t1,
                    t2,
                    t3,
                    t4,
                    t5,
                    t6,
                    t7,
                    PV_FW,
                    NTID,
                )
            ks_c = ks_n

    if do_tail:
        pt = tl.load(bt_base + n_full_all).to(tl.int64)
        vm1 = cols < (seqlen - n_full_all * BN)
        ks_t = tl.load(
            KS + pt * ks_s0 + cols if KS_CONTIG else KS + pt * ks_s0 + cols * ks_s1,
            mask=vm1,
            other=0.0,
        )
        tle.gpu.copy(
            KV + pt * kv_s0 + cols[:, None] * kv_s1 + d512[None, :],
            k_buf.slot(0),
            [BN, 512],
            mask=vm1[:, None],
            other=0,
            is_async=True,
        )
        tle.gpu.copy(
            KR + pt * kr_s0 + cols[:, None] * kr_s1 + d64[None, :],
            kr_buf.slot(0),
            [BN, 64],
            mask=vm1[:, None],
            other=0.0,
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        if HAS_Q0_BOUNDARY and cta_mixed_q2:
            rem0 = tl.maximum(raw_seqlen - 1, 0) - n_full_all * BN
            vm2d = tl.where(
                (h < H_PER_Q)[:, None], (cols < rem0)[None, :], vm1[None, :]
            )
        else:
            vm2d = tl.broadcast_to(vm1[None, :], (BH, BN))
        dp, de = _qk_softmax_tail_to_p_sm(
            q_sm,
            qr_sm,
            k_buf.slot(0),
            kr_buf.slot(0),
            p_sm,
            qs,
            ks_t,
            m_shift,
            inv_ps,
            vm2d,
            BH,
            BN,
        )
        den += dp
        err += de
        if BH == 16:
            t0, t1, t2, t3 = _pv_k64_m1_n4(
                p_sm, k_buf.slot(0), pv_h, pv_f, lane, r8, t0, t1, t2, t3, PV_FW, NTID
            )
        else:
            t0, t1, t2, t3, t4, t5, t6, t7 = _pv_k64_m1_n8(
                p_sm,
                k_buf.slot(0),
                pv_h,
                pv_f,
                lane,
                r8,
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                PV_FW,
                NTID,
            )

    _epilogue_stats_and_inv(
        den,
        err,
        inv_ps,
        m_shift,
        raw_seqlen,
        seqlen,
        slot,
        b,
        h,
        h_loc,
        h_valid,
        h_safe,
        qrow,
        inv_sm,
        LSE,
        ErrBuf,
        PartDen,
        PartErr,
        TH,
        H_PER_Q,
        Q_CNT,
        BH,
        HAS_Q0_BOUNDARY,
        L1_THRESH,
    )
    b_off = b.to(tl.int64) * TH
    r0 = pv_h * 16 + lr
    inv0 = tl.load(tle.gpu.local_ptr(inv_sm, indices=(r0,), shape=(NTID,)))
    inv1 = tl.load(tle.gpu.local_ptr(inv_sm, indices=(r0 + 8,), shape=(NTID,)))
    if BH == 16:
        _store_m4_tiles(
            Out,
            PartAcc,
            t0,
            t1,
            t2,
            t3,
            r0,
            pv_f,
            quad,
            inv0,
            inv1,
            b_off,
            h_base,
            slot,
            PV_FW,
            TH,
            BH,
            OUT_DTYPE,
        )
    else:
        _store_m8_tiles(
            Out,
            PartAcc,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            r0,
            pv_f,
            quad,
            inv0,
            inv1,
            b_off,
            h_base,
            slot,
            PV_FW,
            TH,
            BH,
            OUT_DTYPE,
        )
