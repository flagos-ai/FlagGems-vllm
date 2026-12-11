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

"""Hopper SM90 Triton kernels for fused W4A16 (INT4 & MXFP4) MoE."""

from __future__ import annotations

import triton
import triton.language as tl


# ============================================================================
# Vectorized SM90 inline PTX dequantizers (SIMD bf16x2 / f16x2 + lop3 + prmt)
# ============================================================================
@triton.jit
def _dequant_int4_bf16_simd(b, s_bf16):
    """Dequantize 8 INT4 uint4b8 nibbles into 8 bf16 values using in-reg bf16x2."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 r0, r1, r2, r3, q0, q1, q2, q3, s0, s1, s2, s3, magic, sc2;
        .reg .b16 h0, h1, h2, h3, h4, h5, h6, h7, hs;
        mov.u32 r0, $8;
        shr.u32 r1, r0, 4;
        shr.u32 r2, r0, 8;
        shr.u32 r3, r0, 12;
        lop3.b32 q0, r0, 983055, 1124090624, 234;
        lop3.b32 q1, r1, 983055, 1124090624, 234;
        lop3.b32 q2, r2, 983055, 1124090624, 234;
        lop3.b32 q3, r3, 983055, 1124090624, 234;
        mov.u32 magic, 1124614920;
        sub.rn.bf16x2 s0, q0, magic;
        sub.rn.bf16x2 s1, q1, magic;
        sub.rn.bf16x2 s2, q2, magic;
        sub.rn.bf16x2 s3, q3, magic;
        mov.b16 hs, $9;
        mov.b32 sc2, {hs, hs};
        mul.rn.bf16x2 s0, s0, sc2;
        mul.rn.bf16x2 s1, s1, sc2;
        mul.rn.bf16x2 s2, s2, sc2;
        mul.rn.bf16x2 s3, s3, sc2;
        mov.b32 {h0, h1}, s0;
        mov.b32 {h2, h3}, s1;
        mov.b32 {h4, h5}, s2;
        mov.b32 {h6, h7}, s3;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,h",
        args=[b, s_bf16],
        dtype=(tl.bfloat16,) * 8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_int4_fp16_simd(b, s_fp16):
    """Dequantize 8 INT4 uint4b8 nibbles into 8 fp16 values using in-reg f16x2."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 r0, r1, r2, r3, r4, r5, r6, r8, r9, p0, p1, p2, p3, sc2;
        .reg .b16 h0, h1, h2, h3, h4, h5, h6, h7, hs;
        mov.u32 r0, $8;
        shr.u32 r1, r0, 8;
        lop3.b32 r2, r0, 983055,   1677747200, 234;
        lop3.b32 r3, r0, 15728880, 1677747200, 234;
        lop3.b32 r4, r1, 983055,   1677747200, 234;
        lop3.b32 r5, r1, 15728880, 1677747200, 234;
        mov.u32 r6,  1678271496;
        mov.u32 r8,   738208768;
        mov.u32 r9,  -729754496;
        sub.f16x2    p0, r2, r6;
        fma.rn.f16x2 p1, r3, r8, r9;
        sub.f16x2    p2, r4, r6;
        fma.rn.f16x2 p3, r5, r8, r9;
        mov.b16 hs, $9;
        mov.b32 sc2, {hs, hs};
        mul.rn.f16x2 p0, p0, sc2;
        mul.rn.f16x2 p1, p1, sc2;
        mul.rn.f16x2 p2, p2, sc2;
        mul.rn.f16x2 p3, p3, sc2;
        mov.b32 {h0, h1}, p0;
        mov.b32 {h2, h3}, p1;
        mov.b32 {h4, h5}, p2;
        mov.b32 {h6, h7}, p3;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,h",
        args=[b, s_fp16],
        dtype=(tl.float16,) * 8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_fp4_bf16_u32scale(b, f4):
    """Dequantize 8 FP4 E2M1 nibbles with 4 folded E8M0 uint8 exponents in 1 u32."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 q0, q1, q2, q3, t0, t1, t2, t3, c0, c1, c2, c3, f;
        .reg .b16 h0, h1, h2, h3, h4, h5, h6, h7;
        mov.b32 f, $9;
        prmt.b32 c0, f, 0, 0x4040;
        prmt.b32 c1, f, 0, 0x4141;
        prmt.b32 c2, f, 0, 0x4242;
        prmt.b32 c3, f, 0, 0x4343;
        shl.b32 c0, c0, 7;
        shl.b32 c1, c1, 7;
        shl.b32 c2, c2, 7;
        shl.b32 c3, c3, 7;
        shl.b32 q0, $8, 12;
        shl.b32 q1, $8, 8;
        shl.b32 q2, $8, 4;
        mov.b32 q3, $8;
        shl.b32 t0, $8, 6;
        shl.b32 t1, $8, 2;
        shr.b32 t2, $8, 2;
        shr.b32 t3, $8, 6;
        and.b32 t0, t0, 29360576;
        and.b32 t1, t1, 29360576;
        and.b32 t2, t2, 29360576;
        and.b32 t3, t3, 29360576;
        lop3.b32 q0, q0, 2147516416, t0, 234;
        lop3.b32 q1, q1, 2147516416, t1, 234;
        lop3.b32 q2, q2, 2147516416, t2, 234;
        lop3.b32 q3, q3, 2147516416, t3, 234;
        mul.rn.bf16x2 q0, q0, c0;
        mul.rn.bf16x2 q1, q1, c1;
        mul.rn.bf16x2 q2, q2, c2;
        mul.rn.bf16x2 q3, q3, c3;
        mov.b32 {h0, h1}, q0;
        mov.b32 {h2, h3}, q1;
        mov.b32 {h4, h5}, q2;
        mov.b32 {h6, h7}, q3;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,r",
        args=[b, f4],
        dtype=(tl.bfloat16,) * 8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_fp4_bf16_unfold_4s(b, s0, s1, s2, s3):
    """Fallback FP4 BF16 dequant for extreme E8M0 bytes (>128) or graph capture."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 q0, q1, q2, q3, t0, t1, t2, t3, bias, sc;
        .reg .b16 h0, h1, h2, h3, h4, h5, h6, h7, hs;
        shl.b32 q0, $8, 12;
        shl.b32 q1, $8, 8;
        shl.b32 q2, $8, 4;
        mov.b32 q3, $8;
        shl.b32 t0, $8, 6;
        shl.b32 t1, $8, 2;
        shr.b32 t2, $8, 2;
        shr.b32 t3, $8, 6;
        and.b32 t0, t0, 29360576;
        and.b32 t1, t1, 29360576;
        and.b32 t2, t2, 29360576;
        and.b32 t3, t3, 29360576;
        lop3.b32 q0, q0, 2147516416, t0, 234;
        lop3.b32 q1, q1, 2147516416, t1, 234;
        lop3.b32 q2, q2, 2147516416, t2, 234;
        lop3.b32 q3, q3, 2147516416, t3, 234;
        mov.u32 bias, 2122350208;
        mul.rn.bf16x2 q0, q0, bias;
        mul.rn.bf16x2 q1, q1, bias;
        mul.rn.bf16x2 q2, q2, bias;
        mul.rn.bf16x2 q3, q3, bias;
        mov.b16 hs, $9;  mov.b32 sc, {hs, hs}; mul.rn.bf16x2 q0, q0, sc;
        mov.b16 hs, $10; mov.b32 sc, {hs, hs}; mul.rn.bf16x2 q1, q1, sc;
        mov.b16 hs, $11; mov.b32 sc, {hs, hs}; mul.rn.bf16x2 q2, q2, sc;
        mov.b16 hs, $12; mov.b32 sc, {hs, hs}; mul.rn.bf16x2 q3, q3, sc;
        mov.b32 {h0, h1}, q0;
        mov.b32 {h2, h3}, q1;
        mov.b32 {h4, h5}, q2;
        mov.b32 {h6, h7}, q3;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,h,h,h,h",
        args=[b, s0, s1, s2, s3],
        dtype=(tl.bfloat16,) * 8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_fp4_fp16_fold_4s(b, cs0, cs1, cs2, cs3):
    """Dequantize 8 FP4 E2M1 nibbles into fp16 across 4 groups using lop3 + f16x2."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 q0, q1, q2, q3, t0, t1, t2, t3;
        .reg .b16 h0, h1, h2, h3, h4, h5, h6, h7;
        shl.b32 q0, $8, 12;
        shl.b32 q1, $8, 8;
        shl.b32 q2, $8, 4;
        mov.b32 q3, $8;
        shl.b32 t0, $8, 9;
        shl.b32 t1, $8, 5;
        shl.b32 t2, $8, 1;
        shr.b32 t3, $8, 3;
        and.b32 t0, t0, 234884608;
        and.b32 t1, t1, 234884608;
        and.b32 t2, t2, 234884608;
        and.b32 t3, t3, 234884608;
        lop3.b32 q0, q0, 2147516416, t0, 234;
        lop3.b32 q1, q1, 2147516416, t1, 234;
        lop3.b32 q2, q2, 2147516416, t2, 234;
        lop3.b32 q3, q3, 2147516416, t3, 234;
        mul.rn.f16x2 q0, q0, $9;
        mul.rn.f16x2 q1, q1, $10;
        mul.rn.f16x2 q2, q2, $11;
        mul.rn.f16x2 q3, q3, $12;
        mov.b32 {h0, h1}, q0;
        mov.b32 {h2, h3}, q1;
        mov.b32 {h4, h5}, q2;
        mov.b32 {h6, h7}, q3;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,r,r,r,r",
        args=[b, cs0, cs1, cs2, cs3],
        dtype=(tl.float16,) * 8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_fp4_fp16_unfold_4s(b, s0, s1, s2, s3):
    """Dequantize 8 FP4 E2M1 nibbles into fp16 with separate 2^14 bias mul."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 q0, q1, q2, q3, t0, t1, t2, t3, bias, sc;
        .reg .b16 h0, h1, h2, h3, h4, h5, h6, h7, hs;
        shl.b32 q0, $8, 12;
        shl.b32 q1, $8, 8;
        shl.b32 q2, $8, 4;
        mov.b32 q3, $8;
        shl.b32 t0, $8, 9;
        shl.b32 t1, $8, 5;
        shl.b32 t2, $8, 1;
        shr.b32 t3, $8, 3;
        and.b32 t0, t0, 234884608;
        and.b32 t1, t1, 234884608;
        and.b32 t2, t2, 234884608;
        and.b32 t3, t3, 234884608;
        lop3.b32 q0, q0, 2147516416, t0, 234;
        lop3.b32 q1, q1, 2147516416, t1, 234;
        lop3.b32 q2, q2, 2147516416, t2, 234;
        lop3.b32 q3, q3, 2147516416, t3, 234;
        mov.u32 bias, 1946186752;
        mul.rn.f16x2 q0, q0, bias;
        mul.rn.f16x2 q1, q1, bias;
        mul.rn.f16x2 q2, q2, bias;
        mul.rn.f16x2 q3, q3, bias;
        mov.b16 hs, $9;  mov.b32 sc, {hs, hs}; mul.rn.f16x2 q0, q0, sc;
        mov.b16 hs, $10; mov.b32 sc, {hs, hs}; mul.rn.f16x2 q1, q1, sc;
        mov.b16 hs, $11; mov.b32 sc, {hs, hs}; mul.rn.f16x2 q2, q2, sc;
        mov.b16 hs, $12; mov.b32 sc, {hs, hs}; mul.rn.f16x2 q3, q3, sc;
        mov.b32 {h0, h1}, q0;
        mov.b32 {h2, h3}, q1;
        mov.b32 {h4, h5}, q2;
        mov.b32 {h6, h7}, q3;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        mov.b16 $4, h4;
        mov.b16 $5, h5;
        mov.b16 $6, h6;
        mov.b16 $7, h7;
        }
        """,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r,h,h,h,h",
        args=[b, s0, s1, s2, s3],
        dtype=(tl.float16,) * 8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_w4_tile(
    b_packed,
    scale_base,
    k_tile,
    stride_bsg,
    GROUP_SIZE_K: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    IS_MXFP4: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    USE_U32_SCALE: tl.constexpr,
):
    """Unified dequant helper for INT4 and MXFP4 (u32-packed, folded, or unfolded)."""
    if IS_MXFP4 and USE_U32_SCALE:
        sc = tl.load(scale_base + k_tile * stride_bsg)[:, None]
        return _dequant_fp4_bf16_u32scale(b_packed, sc)
    elif IS_MXFP4:
        g0 = (k_tile * BLOCK_SIZE_K) // GROUP_SIZE_K
        s0 = tl.load(scale_base + (g0 + 0) * stride_bsg)[:, None]
        s1 = tl.load(scale_base + (g0 + 1) * stride_bsg)[:, None]
        s2 = tl.load(scale_base + (g0 + 2) * stride_bsg)[:, None]
        s3 = tl.load(scale_base + (g0 + 3) * stride_bsg)[:, None]
        if IS_FP16 and FOLD_SCALE:
            return _dequant_fp4_fp16_fold_4s(b_packed, s0, s1, s2, s3)
        elif IS_FP16:
            return _dequant_fp4_fp16_unfold_4s(b_packed, s0, s1, s2, s3)
        else:
            return _dequant_fp4_bf16_unfold_4s(b_packed, s0, s1, s2, s3)
    else:
        g0 = (k_tile * BLOCK_SIZE_K) // GROUP_SIZE_K
        sc = tl.load(scale_base + g0 * stride_bsg)[:, None]
        if IS_FP16:
            return _dequant_int4_fp16_simd(b_packed, sc)
        else:
            return _dequant_int4_bf16_simd(b_packed, sc)


@triton.jit
def _dequant_int4_bf16_lo(b, s_bf16):
    """Dequantize lower 4 INT4 nibbles (k=0..63) of a B=16 word into 4 bf16 values."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 r0, r1, q0, q1, s0, s1, magic, sc2;
        .reg .b16 h0, h1, h2, h3, hs;
        mov.u32 r0, $4;
        shr.u32 r1, r0, 4;
        lop3.b32 q0, r0, 983055, 1124090624, 234;
        lop3.b32 q1, r1, 983055, 1124090624, 234;
        mov.u32 magic, 1124614920;
        sub.rn.bf16x2 s0, q0, magic;
        sub.rn.bf16x2 s1, q1, magic;
        mov.b16 hs, $5;
        mov.b32 sc2, {hs, hs};
        mul.rn.bf16x2 s0, s0, sc2;
        mul.rn.bf16x2 s1, s1, sc2;
        mov.b32 {h0, h1}, s0;
        mov.b32 {h2, h3}, s1;
        mov.b16 $0, h0;
        mov.b16 $1, h1;
        mov.b16 $2, h2;
        mov.b16 $3, h3;
        }
        """,
        constraints="=h,=h,=h,=h,r,h",
        args=[b, s_bf16],
        dtype=(tl.bfloat16,) * 4,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_int4_bf16_hi(b, s_bf16):
    """Dequantize upper 4 INT4 nibbles (k=64..127) of a B=16 word into 4 bf16 values."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 r0, r2, r3, q2, q3, s2, s3, magic, sc2;
        .reg .b16 h4, h5, h6, h7, hs;
        mov.u32 r0, $4;
        shr.u32 r2, r0, 8;
        shr.u32 r3, r0, 12;
        lop3.b32 q2, r2, 983055, 1124090624, 234;
        lop3.b32 q3, r3, 983055, 1124090624, 234;
        mov.u32 magic, 1124614920;
        sub.rn.bf16x2 s2, q2, magic;
        sub.rn.bf16x2 s3, q3, magic;
        mov.b16 hs, $5;
        mov.b32 sc2, {hs, hs};
        mul.rn.bf16x2 s2, s2, sc2;
        mul.rn.bf16x2 s3, s3, sc2;
        mov.b32 {h4, h5}, s2;
        mov.b32 {h6, h7}, s3;
        mov.b16 $0, h4;
        mov.b16 $1, h5;
        mov.b16 $2, h6;
        mov.b16 $3, h7;
        }
        """,
        constraints="=h,=h,=h,=h,r,h",
        args=[b, s_bf16],
        dtype=(tl.bfloat16,) * 4,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _concat_k64(bs4, BLOCK_N: tl.constexpr):
    """Map 4 half-K B=16 dequant outputs directly to WGMMA operand A registers."""
    j0 = tl.join(bs4[0], bs4[1])
    j1 = tl.join(bs4[2], bs4[3])
    p = tl.join(j0, j1)
    return tl.reshape(tl.permute(p, (0, 3, 2, 1)), (BLOCK_N, 64))


@triton.jit
def _concat_k_wgmma(bs, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Map 8 B=16 dequant outputs directly to WGMMA/MMA operand A registers."""
    j0 = tl.join(bs[0], bs[1])
    j1 = tl.join(bs[2], bs[3])
    j2 = tl.join(bs[4], bs[5])
    j3 = tl.join(bs[6], bs[7])
    p0 = tl.join(j0, j1)
    p1 = tl.join(j2, j3)
    q = tl.join(p0, p1)
    return tl.reshape(tl.permute(q, (0, 4, 3, 2, 1)), (BLOCK_N, BLOCK_K))


# ============================================================================
# 2-Kernel Tiny-Decode Direct-Route Path (M == 1, or small M with E >= 64)
# Zero alignment, zero separate out.zero_(), zero moe_sum!
# ============================================================================
@triton.jit
def _direct_gateup_silu_zero_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    out_zero_ptr,
    s_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    I: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    TOP_K: tl.constexpr,
    ZERO_OUT_ELEMS: tl.constexpr,
    APPLY_WEIGHT_BEFORE_SILU: tl.constexpr,
    IS_MXFP4: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    USE_U32_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """2-kernel tiny-M GEMM1: static loop, fused SiLU, fused out.zero_(), zero align."""
    BK_PACK: tl.constexpr = BK // 8
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    pid_r = tl.program_id(0)
    pid_n = tl.program_id(1)

    if ZERO_OUT_ELEMS > 0:
        if (pid_r == 0) & (pid_n == 0):
            offs_z = tl.arange(0, 1024)
            zval = tl.zeros((1024,), dtype=compute_type)
            for zb in range(0, ZERO_OUT_ELEMS, 1024):
                zi = zb + offs_z
                tl.store(out_zero_ptr + zi, zval, mask=zi < ZERO_OUT_ELEMS)

    off_e = tl.load(topk_ids_ptr + pid_r).to(tl.int64)
    tok_id = pid_r // TOP_K
    offs_m = tl.arange(0, BM)
    tmask = offs_m == 0

    offs_cn = pid_n * BN + tl.arange(0, BN)
    offs_g = offs_cn % I
    offs_u = offs_g + I
    offs_bk = tl.arange(0, BK_PACK)
    offs_ak = tl.arange(0, BK)

    a_base = a_ptr + tok_id.to(tl.int64) * stride_am + tl.zeros((1, BM), dtype=tl.int64)
    bg_ptrs = (
        b_ptr
        + off_e * stride_be
        + offs_g[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    bu_ptrs = (
        b_ptr
        + off_e * stride_be
        + offs_u[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    sg_base = s_ptr + off_e * stride_bse + offs_g * stride_bsn
    su_base = s_ptr + off_e * stride_bse + offs_u * stride_bsn

    acc_g = tl.zeros((BN, BM), dtype=tl.float32)
    acc_u = tl.zeros((BN, BM), dtype=tl.float32)

    for k in range(0, K // BK):
        klb = k * BK
        bg = tl.load(bg_ptrs)
        bu = tl.load(bu_ptrs)
        bsg = _dequant_w4_tile(
            bg, sg_base, k, stride_bsg, GROUP_SIZE_K, BK, IS_MXFP4, IS_FP16, FOLD_SCALE, USE_U32_SCALE
        )
        bsu = _dequant_w4_tile(
            bu, su_base, k, stride_bsg, GROUP_SIZE_K, BK, IS_MXFP4, IS_FP16, FOLD_SCALE, USE_U32_SCALE
        )
        af = tl.load(
            a_base + (klb + offs_ak[:, None]) * stride_ak,
            mask=tmask[None, :],
            other=0.0,
        )
        acc_g = tl.dot(_concat_k_wgmma(bsg, BN, BK), af, acc=acc_g)
        acc_u = tl.dot(_concat_k_wgmma(bsu, BN, BK), af, acc=acc_u)
        bg_ptrs += BK_PACK * stride_bk
        bu_ptrs += BK_PACK * stride_bk

    if APPLY_WEIGHT_BEFORE_SILU:
        rw = tl.load(topk_weights_ptr + pid_r).to(tl.float32)
        acc_g = acc_g * rw
        acc_u = acc_u * rw

    acc = (acc_g * tl.sigmoid(acc_g)) * acc_u
    c_ptrs = (
        c_ptr
        + pid_r.to(tl.int64) * I
        + offs_cn[:, None]
        + tl.zeros((1, BM), dtype=tl.int64)
    )
    tl.store(c_ptrs, acc.to(compute_type), mask=tmask[None, :] & (offs_cn[:, None] < I))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _direct_gateup_silu_splitk_kernel(
    a_ptr,
    b_ptr,
    part_ptr,
    bar_ptr,
    c_ptr,
    out_zero_ptr,
    s_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    I: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    TOP_K: tl.constexpr,
    ZERO_OUT_ELEMS: tl.constexpr,
    APPLY_WEIGHT_BEFORE_SILU: tl.constexpr,
    IS_MXFP4: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    USE_U32_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Split-K1 GEMM1 with last-CTA atomic barrier reduce+SiLU and self-resetting counter.

    Eliminates tail-wave quantization on tiny decode without adding a 3rd kernel launch.
    """
    BK_PACK: tl.constexpr = BK // 8
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    pid_r = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    num_n: tl.constexpr = I // BN

    if ZERO_OUT_ELEMS > 0:
        if (pid_r == 0) & (pid_n == 0) & (pid_s == 0):
            offs_z = tl.arange(0, 1024)
            zval = tl.zeros((1024,), dtype=compute_type)
            for zb in range(0, ZERO_OUT_ELEMS, 1024):
                zi = zb + offs_z
                tl.store(out_zero_ptr + zi, zval, mask=zi < ZERO_OUT_ELEMS)

    off_e = tl.load(topk_ids_ptr + pid_r).to(tl.int64)
    tok_id = pid_r // TOP_K
    offs_m = tl.arange(0, BM)
    tmask = offs_m == 0

    offs_cn = pid_n * BN + tl.arange(0, BN)
    offs_g = offs_cn % I
    offs_u = offs_g + I
    offs_bk = tl.arange(0, BK_PACK)
    offs_ak = tl.arange(0, BK)

    num_k_tiles: tl.constexpr = K // BK
    EVEN_SPLIT: tl.constexpr = (num_k_tiles % SPLIT_K) == 0
    tps: tl.constexpr = (num_k_tiles + SPLIT_K - 1) // SPLIT_K
    k_start = pid_s * tps

    a_base = a_ptr + tok_id.to(tl.int64) * stride_am + tl.zeros((1, BM), dtype=tl.int64)
    bg_ptrs = (
        b_ptr
        + off_e * stride_be
        + offs_g[:, None] * stride_bn
        + (k_start * BK_PACK + offs_bk[None, :]) * stride_bk
    )
    bu_ptrs = (
        b_ptr
        + off_e * stride_be
        + offs_u[:, None] * stride_bn
        + (k_start * BK_PACK + offs_bk[None, :]) * stride_bk
    )
    sg_base = s_ptr + off_e * stride_bse + offs_g * stride_bsn
    su_base = s_ptr + off_e * stride_bse + offs_u * stride_bsn

    acc_g = tl.zeros((BN, BM), dtype=tl.float32)
    acc_u = tl.zeros((BN, BM), dtype=tl.float32)

    if EVEN_SPLIT:
        for ks in range(0, tps):
            k = k_start + ks
            klb = k * BK
            bg = tl.load(bg_ptrs)
            bu = tl.load(bu_ptrs)
            bsg = _dequant_w4_tile(
                bg, sg_base, k, stride_bsg, GROUP_SIZE_K, BK, IS_MXFP4, IS_FP16, FOLD_SCALE, USE_U32_SCALE
            )
            bsu = _dequant_w4_tile(
                bu, su_base, k, stride_bsg, GROUP_SIZE_K, BK, IS_MXFP4, IS_FP16, FOLD_SCALE, USE_U32_SCALE
            )
            af = tl.load(
                a_base + (klb + offs_ak[:, None]) * stride_ak,
                mask=tmask[None, :],
                other=0.0,
            )
            acc_g = tl.dot(_concat_k_wgmma(bsg, BN, BK), af, acc=acc_g)
            acc_u = tl.dot(_concat_k_wgmma(bsu, BN, BK), af, acc=acc_u)
            bg_ptrs += BK_PACK * stride_bk
            bu_ptrs += BK_PACK * stride_bk
    else:
        k_end = tl.minimum(k_start + tps, num_k_tiles)
        for k in range(k_start, k_end):
            klb = k * BK
            bg = tl.load(bg_ptrs)
            bu = tl.load(bu_ptrs)
            bsg = _dequant_w4_tile(
                bg, sg_base, k, stride_bsg, GROUP_SIZE_K, BK, IS_MXFP4, IS_FP16, FOLD_SCALE, USE_U32_SCALE
            )
            bsu = _dequant_w4_tile(
                bu, su_base, k, stride_bsg, GROUP_SIZE_K, BK, IS_MXFP4, IS_FP16, FOLD_SCALE, USE_U32_SCALE
            )
            af = tl.load(
                a_base + (klb + offs_ak[:, None]) * stride_ak,
                mask=tmask[None, :],
                other=0.0,
            )
            acc_g = tl.dot(_concat_k_wgmma(bsg, BN, BK), af, acc=acc_g)
            acc_u = tl.dot(_concat_k_wgmma(bsu, BN, BK), af, acc=acc_u)
            bg_ptrs += BK_PACK * stride_bk
            bu_ptrs += BK_PACK * stride_bk

    g_vec = tl.sum(tl.where(tmask[None, :], acc_g, 0.0), axis=1)
    u_vec = tl.sum(tl.where(tmask[None, :], acc_u, 0.0), axis=1)

    tile_id = pid_r * num_n + pid_n
    p_base = part_ptr + tile_id.to(tl.int64) * (SPLIT_K * 2 * BN)
    o_bn = tl.arange(0, BN)
    tl.store(p_base + pid_s * (2 * BN) + o_bn, g_vec)
    tl.store(p_base + pid_s * (2 * BN) + BN + o_bn, u_vec)
    # Ensure every warp in this CTA completes its partial stores before thread 0
    # releases the GPU-scope barrier.
    tl.debug_barrier()
    prev = tl.atomic_add(bar_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
    if prev == SPLIT_K - 1:
        tl.store(bar_ptr + tile_id, 0)
        tot_g = tl.zeros((BN,), dtype=tl.float32)
        tot_u = tl.zeros((BN,), dtype=tl.float32)
        for s in range(0, SPLIT_K):
            tot_g += tl.load(p_base + s * (2 * BN) + o_bn, volatile=True)
            tot_u += tl.load(p_base + s * (2 * BN) + BN + o_bn, volatile=True)
        if APPLY_WEIGHT_BEFORE_SILU:
            rw = tl.load(topk_weights_ptr + pid_r).to(tl.float32)
            tot_g = tot_g * rw
            tot_u = tot_u * rw
        out_v = (tot_g * tl.sigmoid(tot_g)) * tot_u
        tl.store(c_ptr + pid_r.to(tl.int64) * I + offs_cn, out_v.to(compute_type), mask=offs_cn < I)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _direct_down_atomic_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    s_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_be,
    stride_bk,
    stride_bn,
    stride_om,
    stride_on,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    TOP_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    IS_MXFP4: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    USE_U32_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """2-kernel tiny-M GEMM2: static loop when SPLIT_K==1, direct atomic_add to out."""
    BK_PACK: tl.constexpr = BK // 8
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    pid_r = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)

    off_e = tl.load(topk_ids_ptr + pid_r).to(tl.int64)
    tok_id = pid_r // TOP_K
    offs_m = tl.arange(0, BM)
    tmask = offs_m == 0

    num_k_tiles: tl.constexpr = K // BK
    offs_cn = pid_n * BN + tl.arange(0, BN)
    offs_bn = offs_cn % N
    offs_bk = tl.arange(0, BK_PACK)
    offs_ak = tl.arange(0, BK)

    a_base = a_ptr + pid_r.to(tl.int64) * K + tl.zeros((1, BM), dtype=tl.int64)
    s_base = s_ptr + off_e * stride_bse + offs_bn * stride_bsn
    acc = tl.zeros((BN, BM), dtype=tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if SPLIT_K == 1:
        b_ptrs = (
            b_ptr
            + off_e * stride_be
            + offs_bn[:, None] * stride_bn
            + offs_bk[None, :] * stride_bk
        )
        for k in range(0, num_k_tiles):
            klb = k * BK
            bp = tl.load(b_ptrs)
            bs = _dequant_w4_tile(
                bp, s_base, k, stride_bsg, GROUP_SIZE_K, BK, IS_MXFP4, IS_FP16, FOLD_SCALE, USE_U32_SCALE
            )
            af = tl.load(a_base + (klb + offs_ak[:, None]), mask=tmask[None, :], other=0.0)
            acc = tl.dot(_concat_k_wgmma(bs, BN, BK), af, acc=acc)
            b_ptrs += BK_PACK * stride_bk
    else:
        tps: tl.constexpr = (num_k_tiles + SPLIT_K - 1) // SPLIT_K
        k_start = pid_s * tps
        k_end = tl.minimum(k_start + tps, num_k_tiles)
        b_ptrs = (
            b_ptr
            + off_e * stride_be
            + offs_bn[:, None] * stride_bn
            + (k_start * BK_PACK + offs_bk[None, :]) * stride_bk
        )
        for k in range(k_start, k_end):
            klb = k * BK
            bp = tl.load(b_ptrs)
            bs = _dequant_w4_tile(
                bp, s_base, k, stride_bsg, GROUP_SIZE_K, BK, IS_MXFP4, IS_FP16, FOLD_SCALE, USE_U32_SCALE
            )
            af = tl.load(a_base + (klb + offs_ak[:, None]), mask=tmask[None, :], other=0.0)
            acc = tl.dot(_concat_k_wgmma(bs, BN, BK), af, acc=acc)
            b_ptrs += BK_PACK * stride_bk

    if MUL_ROUTED_WEIGHT:
        rw = tl.load(topk_weights_ptr + pid_r).to(tl.float32)
        acc = acc * rw

    out_ptrs = (
        out_ptr
        + tok_id.to(tl.int64) * stride_om
        + offs_cn[:, None] * stride_on
        + tl.zeros((1, BM), dtype=tl.int64)
    )
    if SPLIT_K == 1:
        tl.atomic_add(out_ptrs, acc.to(compute_type), mask=tmask[None, :] & (offs_cn[:, None] < N))
    else:
        tps_check: tl.constexpr = (num_k_tiles + SPLIT_K - 1) // SPLIT_K
        if pid_s * tps_check < num_k_tiles:
            tl.atomic_add(
                out_ptrs, acc.to(compute_type), mask=tmask[None, :] & (offs_cn[:, None] < N)
            )


# ============================================================================
# Ultra-fast direct-launched token alignment & MoE reduction kernels
# ============================================================================
@triton.jit(do_not_specialize=["numel"])
def _align_1cta_vectorized_kernel(
    topk_ids_ptr,
    counts_ptr,
    starts_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    numel,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_EXPERT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_INIT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Vectorized 1-CTA aligner for numel <= 4096 (~3-8 us even on E=256/512)."""
    offs_e = tl.arange(0, BLOCK_EXPERT)
    mask_e = offs_e < NUM_EXPERTS
    tl.store(counts_ptr + offs_e, 0, mask=mask_e)
    tl.debug_barrier()

    offs_r = tl.arange(0, BLOCK_INIT)
    for base_c in range(0, numel, BLOCK_INIT):
        r = base_c + offs_r
        m = r < numel
        e_cnt = tl.load(topk_ids_ptr + r, mask=m, other=0).to(tl.int32)
        tl.atomic_add(counts_ptr + e_cnt, 1, mask=m, sem="acq_rel", scope="cta")
    tl.debug_barrier()

    counts = tl.load(counts_ptr + offs_e, mask=mask_e, other=0)
    n_blks = tl.cdiv(counts, BLOCK_SIZE_M)
    aligned = n_blks * BLOCK_SIZE_M
    starts = tl.cumsum(aligned, axis=0) - aligned
    blk_starts = tl.cumsum(n_blks, axis=0) - n_blks
    total = tl.sum(aligned, axis=0)
    max_b = tl.max(n_blks, axis=0)
    tl.store(starts_ptr + offs_e, starts, mask=mask_e)
    tl.store(counts_ptr + offs_e, 0, mask=mask_e)
    tl.store(num_tokens_post_pad_ptr, total)
    tl.debug_barrier()

    for base_i in range(0, total, BLOCK_INIT):
        p = base_i + offs_r
        tl.store(sorted_token_ids_ptr + p, numel, mask=p < total)

    for b_idx in range(0, max_b):
        tl.store(expert_ids_ptr + blk_starts + b_idx, offs_e, mask=mask_e & (b_idx < n_blks))
    tl.debug_barrier()

    for base_s in range(0, numel, BLOCK_INIT):
        r = base_s + offs_r
        m = r < numel
        e_sct = tl.load(topk_ids_ptr + r, mask=m, other=0).to(tl.int32)
        rank = tl.atomic_add(counts_ptr + e_sct, 1, mask=m, sem="acq_rel", scope="cta")
        st = tl.load(starts_ptr + e_sct, mask=m, other=0)
        tl.store(sorted_token_ids_ptr + st + rank, r, mask=m)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["numel"])
def _align_stage1_count_kernel(
    topk_ids_ptr,
    counts_ptr,
    numel,
    BLOCK_ROUTES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_ROUTES + tl.arange(0, BLOCK_ROUTES)
    mask = offs < numel
    e_id = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    tl.atomic_add(counts_ptr + e_id, 1, mask=mask, sem="relaxed", scope="gpu")


@triton.jit
def _align_stage2_prefix_kernel(
    counts_ptr,
    starts_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_EXPERT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    offs_e = tl.arange(0, BLOCK_EXPERT)
    mask_e = offs_e < NUM_EXPERTS
    counts = tl.load(counts_ptr + offs_e, mask=mask_e, other=0)
    n_blks = tl.cdiv(counts, BLOCK_SIZE_M)
    aligned = n_blks * BLOCK_SIZE_M
    starts = tl.cumsum(aligned, axis=0) - aligned
    blk_starts = tl.cumsum(n_blks, axis=0) - n_blks
    total = tl.sum(aligned, axis=0)
    max_b = tl.max(n_blks, axis=0)
    tl.store(starts_ptr + offs_e, starts, mask=mask_e)
    tl.store(counts_ptr + offs_e, 0, mask=mask_e)
    tl.store(num_tokens_post_pad_ptr, total)
    for b_idx in range(0, max_b):
        tl.store(expert_ids_ptr + blk_starts + b_idx, offs_e, mask=mask_e & (b_idx < n_blks))


@triton.jit(do_not_specialize=["numel"])
def _align_stage3_scatter_kernel(
    topk_ids_ptr,
    counts_ptr,
    starts_ptr,
    sorted_token_ids_ptr,
    numel,
    BLOCK_ROUTES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_ROUTES + tl.arange(0, BLOCK_ROUTES)
    mask = offs < numel
    e_id = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    rank = tl.atomic_add(counts_ptr + e_id, 1, mask=mask, sem="relaxed", scope="gpu")
    st = tl.load(starts_ptr + e_id, mask=mask, other=0)
    tl.store(sorted_token_ids_ptr + st + rank, offs, mask=mask)


@triton.jit(do_not_specialize=["M", "stride_om"])
def _fast_moe_sum_kernel(
    in_ptr,
    out_ptr,
    M,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    stride_om,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Direct-launched MoE top-k reduction (~1.5-2.5 us, zero @triton.autotune)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs_k < K
    base = in_ptr + pid_m * (TOP_K * K) + offs_k
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for tk in tl.static_range(0, TOP_K):
        acc += tl.load(base + tk * K, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid_m * stride_om + offs_k, acc, mask=mask)


# ============================================================================
# Static-Loop Hopper SM90 Zero-SMEM WGMMA / BM=8 MMA Kernels (M >= 4)
# ============================================================================
@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_w4a16_gateup_silu_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    APPLY_WEIGHT_BEFORE_SILU: tl.constexpr,
    APPLY_WEIGHT_AFTER_SILU: tl.constexpr,
    top_k: tl.constexpr,
    IS_MXFP4: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    USE_U32_SCALE: tl.constexpr,
    USE_HALFK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fused W4A16 Gate/Up + SwiGLU with compile-time static K loop bounds."""
    BLOCK_SIZE_K_PACK: tl.constexpr = BLOCK_SIZE_K // 8
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn_gate = offs_cn % N
    offs_bn_up = offs_bn_gate + N
    offs_bk = tl.arange(0, BLOCK_SIZE_K_PACK)
    offs_ak = tl.arange(0, BLOCK_SIZE_K)
    offs_ak_half = tl.arange(0, 64)

    a_base = a_ptr + (offs_token[None, :] // top_k) * stride_am
    b_ptrs_gate = (
        b_ptr
        + off_experts * stride_be
        + offs_bn_gate[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    b_ptrs_up = (
        b_ptr
        + off_experts * stride_be
        + offs_bn_up[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    scale_base_gate = b_scale_ptr + off_experts * stride_bse + offs_bn_gate * stride_bsn
    scale_base_up = b_scale_ptr + off_experts * stride_bse + offs_bn_up * stride_bsn

    acc_gate = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)

    for k in range(0, K // BLOCK_SIZE_K):
        k_logical_base = k * BLOCK_SIZE_K
        b_packed_gate = tl.load(b_ptrs_gate)
        b_packed_up = tl.load(b_ptrs_up)

        if USE_HALFK:
            # Interleave 64-element K halves to cut live dequant registers on BM=64.
            sg = tl.load(scale_base_gate + k * stride_bsg)[:, None]
            su = tl.load(scale_base_up + k * stride_bsg)[:, None]
            a_lo = tl.load(
                a_base + (k_logical_base + offs_ak_half[:, None]) * stride_ak,
                mask=token_mask[None, :],
                other=0.0,
            )
            a_hi = tl.load(
                a_base + (k_logical_base + 64 + offs_ak_half[:, None]) * stride_ak,
                mask=token_mask[None, :],
                other=0.0,
            )
            acc_gate = tl.dot(
                _concat_k64(_dequant_int4_bf16_lo(b_packed_gate, sg), BLOCK_SIZE_N),
                a_lo,
                acc=acc_gate,
            )
            acc_up = tl.dot(
                _concat_k64(_dequant_int4_bf16_lo(b_packed_up, su), BLOCK_SIZE_N),
                a_lo,
                acc=acc_up,
            )
            acc_gate = tl.dot(
                _concat_k64(_dequant_int4_bf16_hi(b_packed_gate, sg), BLOCK_SIZE_N),
                a_hi,
                acc=acc_gate,
            )
            acc_up = tl.dot(
                _concat_k64(_dequant_int4_bf16_hi(b_packed_up, su), BLOCK_SIZE_N),
                a_hi,
                acc=acc_up,
            )
        else:
            bs_gate = _dequant_w4_tile(
                b_packed_gate,
                scale_base_gate,
                k,
                stride_bsg,
                GROUP_SIZE_K,
                BLOCK_SIZE_K,
                IS_MXFP4,
                IS_FP16,
                FOLD_SCALE,
                USE_U32_SCALE,
            )
            bs_up = _dequant_w4_tile(
                b_packed_up,
                scale_base_up,
                k,
                stride_bsg,
                GROUP_SIZE_K,
                BLOCK_SIZE_K,
                IS_MXFP4,
                IS_FP16,
                FOLD_SCALE,
                USE_U32_SCALE,
            )
            a_full = tl.load(
                a_base + (k_logical_base + offs_ak[:, None]) * stride_ak,
                mask=token_mask[None, :],
                other=0.0,
            )
            acc_gate = tl.dot(
                _concat_k_wgmma(bs_gate, BLOCK_SIZE_N, BLOCK_SIZE_K), a_full, acc=acc_gate
            )
            acc_up = tl.dot(
                _concat_k_wgmma(bs_up, BLOCK_SIZE_N, BLOCK_SIZE_K), a_full, acc=acc_up
            )

        b_ptrs_gate += BLOCK_SIZE_K_PACK * stride_bk
        b_ptrs_up += BLOCK_SIZE_K_PACK * stride_bk

    if APPLY_WEIGHT_BEFORE_SILU:
        mw = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0).to(
            tl.float32
        )
        acc_gate = acc_gate * mw[None, :]
        acc_up = acc_up * mw[None, :]

    accumulator = (acc_gate * tl.sigmoid(acc_gate)) * acc_up
    if APPLY_WEIGHT_AFTER_SILU:
        mw = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0).to(
            tl.float32
        )
        accumulator = accumulator * mw[None, :]

    c_ptrs = c_ptr + stride_cm * offs_token[None, :] + stride_cn * offs_cn[:, None]
    c_mask = token_mask[None, :] & (offs_cn[:, None] < N)
    tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_w4a16_down_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    IS_MXFP4: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    USE_U32_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """W4A16 Down GEMM with compile-time static K loop bounds."""
    BLOCK_SIZE_K_PACK: tl.constexpr = BLOCK_SIZE_K // 8
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn = offs_cn % N
    offs_bk = tl.arange(0, BLOCK_SIZE_K_PACK)
    offs_ak = tl.arange(0, BLOCK_SIZE_K)

    a_base = a_ptr + offs_token[None, :] * stride_am
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    scale_base = b_scale_ptr + off_experts * stride_bse + offs_bn * stride_bsn

    accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    for k in range(0, K // BLOCK_SIZE_K):
        k_logical_base = k * BLOCK_SIZE_K
        b_packed = tl.load(b_ptrs)
        bs = _dequant_w4_tile(
            b_packed,
            scale_base,
            k,
            stride_bsg,
            GROUP_SIZE_K,
            BLOCK_SIZE_K,
            IS_MXFP4,
            IS_FP16,
            FOLD_SCALE,
            USE_U32_SCALE,
        )
        a_full = tl.load(
            a_base + (k_logical_base + offs_ak[:, None]) * stride_ak,
            mask=token_mask[None, :],
            other=0.0,
        )
        accumulator = tl.dot(
            _concat_k_wgmma(bs, BLOCK_SIZE_N, BLOCK_SIZE_K), a_full, acc=accumulator
        )
        b_ptrs += BLOCK_SIZE_K_PACK * stride_bk

    if MUL_ROUTED_WEIGHT:
        mw = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0).to(
            tl.float32
        )
        accumulator = accumulator * mw[None, :]

    c_ptrs = c_ptr + stride_cm * offs_token[None, :] + stride_cn * offs_cn[:, None]
    c_mask = token_mask[None, :] & (offs_cn[:, None] < N)
    tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
