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

"""PPU TLE/AIU/MMA primitives and packed register decoders for Marlin MoE."""

import triton
import triton.language as tl
from triton.language import core as tl_core

from flaggems_vllm.ops.fused_marlin_moe import (
    QUANT_TYPE_FP4_E2M1,
    QUANT_TYPE_FP8_E4M3,
    QUANT_TYPE_UINT4B8,
    QUANT_TYPE_UINT8B128,
)

try:
    from triton.experimental.tle import language as tle_async
except ImportError:
    tle_async = None


@triton.jit
def copy_tile_async(
    dst, src, num_rows: tl.constexpr, KS, KT: tl.constexpr, start, copy_token
):
    # AIU copies are collective within the first warp.
    return tl.inline_asm_elementwise(
        (
            "{ .reg .u32 tid;\n"
            ".reg .pred p;\n"
            "ppu.mov.u32 tid,%tid.x;\n"
            "ppu.setp.lt.u32 p,tid,32;\n"
            "@p ppu.cp.async.aiu.bulk.tensor.shared.global.padz.swzl.zfill.2d.b8 "
            "[$1],[$2],{1,$3,$4,0,0,$5},{1,$3,$6,1};\n"
            "ppu.mov.b32 $0,$7;\n"
            "}"
        ),
        "=r,r,l,r,r,r,r,r,~{memory}",
        [dst, src, num_rows, KS, start, KT, copy_token],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def issue_copy_group(copy_token, instruction: tl.constexpr):
    return tl.inline_asm_elementwise(
        instruction + " ppu.mov.b32 $0,$1;",
        "=r,r,~{memory}",
        [copy_token],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def commit_copy_group(copy_token):
    return issue_copy_group(copy_token, "ppu.cp.async.commit_group;")


@triton.jit
def wait_w8_tile(copy_token, KEEP: tl.constexpr):
    instruction: tl.constexpr = (
        "ppu.cp.async.wait_group 1;" if KEEP else "ppu.cp.async.wait_group 0;"
    )
    token = issue_copy_group(copy_token, instruction)
    tl.debug_barrier()
    return token


@triton.jit
def load_matrix_x4(shared, row, CW: tl.constexpr, channel, copy_token):
    # PPU x4 has row0-low, row0-high, row8-low, row8-high register order.
    return tl.inline_asm_elementwise(
        (
            "ppu.ldmatrix.sync.aligned.m8n8.x4.swzl.shared.b16 "
            "{$0,$1,$2,$3},[$4],{$5,$6,$7,$8,$9,$10};"
        ),
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,~{memory}",
        [shared, 0, row, 1, CW, 1, channel, copy_token],
        dtype=(tl.uint32,) * 4,
        is_pure=False,
        pack=1,
    )


@triton.jit
def mma_bf16_m16n8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    return tl.inline_asm_elementwise(
        (
            "ppu.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
        ),
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        [a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
        dtype=(tl.float32,) * 4,
        is_pure=False,
        pack=1,
    )


@triton.jit
def mma_bf16_square(a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, c4, c5, c6, c7):
    return tl.inline_asm_elementwise(
        (
            "ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
            "{$0,$1,$2,$3,$4,$5,$6,$7},{$8,$9,$10,$11},"
            "{$12,$13,$14,$15},{$16,$17,$18,$19,$20,$21,$22,$23};"
        ),
        "=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,r,r,r,r,f,f,f,f,f,f,f,f",
        [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, c4, c5, c6, c7],
        dtype=(tl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@triton.jit
def decode_int8_scaled_bf16(q, scale):
    value = tl.inline_asm_elementwise(
        (
            "{ .reg .b32 q, l<3>, h<3>, v<2>;\n"
            "ppu.xor.b32 q,$2,0x80808080;\n"
            "ppu.prmt.b32 l0,q,0x43,0x4140;\n"
            "ppu.prmt.b32 h0,q,0x43,0x4342;\n"
            "ppu.and.b32 l1,l0,0xff7fff7f;\n"
            "ppu.and.b32 h1,h0,0xff7fff7f;\n"
            "ppu.and.b32 l2,l0,0xff80ff80;\n"
            "ppu.and.b32 h2,h0,0xff80ff80;\n"
            "ppu.sub.bf16x2 v0,l1,l2;\n"
            "ppu.sub.bf16x2 v1,h1,h2;\n"
            "ppu.mov.b32 $0,v0;\n"
            "ppu.mov.b32 $1,v1;\n"
            "}\n"
        ),
        "=r,=r,r",
        [q],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )
    return (value * scale).to(tl.bfloat16)


@triton.jit
def decode_fp8_scaled_bf16_normalized(q, scale):
    # Normalize the exact BF16 representation before applying the original scale.
    return tl.inline_asm_elementwise(
        (
            "{ .reg .b32 mag,inc,mask,hi,lo,tmp,v0,v1,bias;\n"
            "ppu.and.b32 mag,$2,0x7f7f7f7f;\n"
            "ppu.add.u32 inc,mag,0x01010101;\n"
            "ppu.prmt.b32 mask,inc,0,0xba98;\n"
            "ppu.lop3.b32 hi,$2,mask,0x80808080,0xe4;\n"
            "ppu.shr.b32 tmp,$2,4;\n"
            "ppu.lop3.b32 hi,hi,tmp,0x07070707,0xf8;\n"
            "ppu.shl.b32 lo,$2,4;\n"
            "ppu.and.b32 lo,lo,0xf0f0f0f0;\n"
            "ppu.prmt.b32 v0,lo,hi,0x5140;\n"
            "ppu.prmt.b32 v1,lo,hi,0x7362;\n"
            "ppu.mov.b32 bias,0x7b807b80;\n"
            "ppu.mul.rn.bf16x2 v0,v0,bias;\n"
            "ppu.mul.rn.bf16x2 v1,v1,bias;\n"
            "ppu.mul.rn.bf16x2 v0,v0,$3;\n"
            "ppu.mul.rn.bf16x2 v1,v1,$4;\n"
            "ppu.mov.b32 $0,v0;\n"
            "ppu.mov.b32 $1,v1;\n"
            "}"
        ),
        "=r,=r,r,r,r",
        [q, scale],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )


@triton.jit
def decode_raw_w4_bf16(b, scale, MX: tl.constexpr):
    # Both formats expand the low and high nibbles into BF16 pairs.
    fill: tl.constexpr = "0" if MX else "0x43"
    bias: tl.constexpr = "0x7e807e80" if MX else "0x43084308"
    unpack: tl.constexpr = (
        "{ .reg .b32 lo,hi,l<2>,h<2>,bias;"
        "ppu.mov.b32 bias," + bias + ";"
        "ppu.and.b32 lo,$4,0x0f0f0f0f; ppu.shr.b32 hi,$4,4; ppu.and.b32 hi,hi,0x0f0f0f0f;"
        "ppu.prmt.b32 l0,lo,"
        + fill
        + ",0x4140; ppu.prmt.b32 l1,lo,"
        + fill
        + ",0x4342;"
        "ppu.prmt.b32 h0,hi,"
        + fill
        + ",0x4140; ppu.prmt.b32 h1,hi,"
        + fill
        + ",0x4342;"
    )
    if MX:
        # E2M1 needs exponent correction before multiplication by the input scales.
        convert: tl.constexpr = (
            "ppu.mul.lo.u32 l0,l0,0x1040; ppu.and.b32 l0,l0,0x81c081c0; ppu.mul.rn.bf16x2 l0,l0,bias;"
            "ppu.mul.lo.u32 l1,l1,0x1040; ppu.and.b32 l1,l1,0x81c081c0; ppu.mul.rn.bf16x2 l1,l1,bias;"
            "ppu.mul.lo.u32 h0,h0,0x1040; ppu.and.b32 h0,h0,0x81c081c0; ppu.mul.rn.bf16x2 h0,h0,bias;"
            "ppu.mul.lo.u32 h1,h1,0x1040; ppu.and.b32 h1,h1,0x81c081c0; ppu.mul.rn.bf16x2 h1,h1,bias;"
        )
        constraints: tl.constexpr = "=r,=r,=r,=r,r"
        operands = (b,)
    else:
        convert: tl.constexpr = (
            "ppu.sub.bf16x2 l0,l0,bias; ppu.sub.bf16x2 l1,l1,bias;"
            "ppu.sub.bf16x2 h0,h0,bias; ppu.sub.bf16x2 h1,h1,bias;"
            "ppu.mul.rn.bf16x2 l0,l0,$5; ppu.mul.rn.bf16x2 l1,l1,$6;"
            "ppu.mul.rn.bf16x2 h0,h0,$5; ppu.mul.rn.bf16x2 h1,h1,$6;"
        )
        constraints: tl.constexpr = "=r,=r,=r,=r,r,r,r"
        operands = (b, scale)
    lo, hi = tl.inline_asm_elementwise(
        unpack
        + convert
        + "ppu.mov.b32 $0,l0; ppu.mov.b32 $1,l1; ppu.mov.b32 $2,h0; ppu.mov.b32 $3,h1; }",
        constraints,
        operands,
        dtype=(tl.bfloat16, tl.bfloat16),
        is_pure=True,
        pack=4,
    )
    if MX:
        lo, hi = (lo * scale).to(tl.bfloat16), (hi * scale).to(tl.bfloat16)
    return lo, hi


# Packed BF16 arithmetic
_TL_QUANT_TYPE_UINT4B8 = tl.constexpr(QUANT_TYPE_UINT4B8)

_TL_QUANT_TYPE_UINT8B128 = tl.constexpr(QUANT_TYPE_UINT8B128)

_TL_QUANT_TYPE_FP4_E2M1 = tl.constexpr(QUANT_TYPE_FP4_E2M1)

_TL_QUANT_TYPE_FP8_E4M3 = tl.constexpr(QUANT_TYPE_FP8_E4M3)


@tl_core.extern
def packed_u32(symbol, operands, _semantic=None):
    # These scalar SDK functions lower through FlagTree to packed PPU operations.
    symbol = tl_core._unwrap_if_constexpr(symbol)
    words = [
        _semantic.cast(_semantic.to_tensor(operand), tl_core.uint32)
        for operand in operands
    ]
    signature = (tl_core.uint32,) * len(words)
    return tl_core.extern_elementwise(
        "",
        "",
        words,
        {signature: (symbol, tl_core.uint32)},
        is_pure=True,
        _semantic=_semantic,
    )


@triton.jit
def byte_permute(a, b, control):
    return packed_u32("__ppukernel_prmt_u32", (a, b, control))


@triton.jit
def multiply_bf16_pairs(a, b):
    return packed_u32("__ppumath_hmul2_2bf16", (a, b))


@triton.jit
def subtract_bf16_pairs(a, b):
    return packed_u32("__ppumath_hsub2_2bf16", (a, b))


@triton.jit
def logic3(a, b, c, truth: tl.constexpr):
    return packed_u32("llvm.ppu.lop3", (a, b, c, truth))


@triton.jit
def shfl_xor_u32(value, lane_mask: tl.constexpr):
    return tl.inline_asm_elementwise(
        "ppu.shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=r,r,r",
        [value, lane_mask],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def decode_fp8_7op_qnan(q, scale, nan_acc, FAST: tl.constexpr):
    # Unpack four E4M3FN bytes into (b0, b2) and (b1, b3) BF16 pairs without prmt,
    # while accumulating SWAR 0x7F/0xFF NaN carry bits into nan_acc.
    regs: tl.constexpr = (
        "s8, t0, t1, a0, a1, m" if FAST else "s8, t0, t1, a0, a1, m, bias"
    )
    rebias: tl.constexpr = (
        ""
        if FAST
        else (
            "ppu.mov.b32 bias, 0x7b807b80;\n"
            "ppu.mul.rn.bf16x2 a0, a0, bias;\n"
            "ppu.mul.rn.bf16x2 a1, a1, bias;\n"
        )
    )
    return tl.inline_asm_elementwise(
        "{ .reg .u32 " + regs + ";\n"
        "ppu.and.b32 m, $3, 0x7f7f7f7f;\n"
        "ppu.add.u32 m, m, 0x01010101;\n"
        "ppu.or.b32 $2, $5, m;\n"
        "ppu.shl.b32 s8, $3, 8;\n"
        "ppu.shl.b32 t0, $3, 4;\n"
        "ppu.and.b32 t0, t0, 0x07f007f0;\n"
        "ppu.lop3.b32 a0, s8, t0, 0x80008000, 0xe4;\n"
        "ppu.shr.b32 t1, $3, 4;\n"
        "ppu.and.b32 t1, t1, 0x07f007f0;\n"
        "ppu.lop3.b32 a1, $3, t1, 0x80008000, 0xe4;\n"
        + rebias
        + "ppu.mul.rn.bf16x2 $0, a0, $4;\n"
        "ppu.mul.rn.bf16x2 $1, a1, $4;\n"
        "}",
        "=r,=r,=r,r,r,r",
        [q, scale, nan_acc],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def reduce_fp8_quad_nan(nan_acc):
    # Four lanes in each MMA group cover disjoint K slices of the same output column.
    nan_acc |= shfl_xor_u32(nan_acc, 1)
    nan_acc |= shfl_xor_u32(nan_acc, 2)
    return (nan_acc & 0x80808080) != 0


@triton.jit
def scale_int8_pair(encoded, scale):
    bias = logic3(encoded, 0xFF80FF80, 0x00800080, 0x6A)
    return multiply_bf16_pairs(subtract_bf16_pairs(encoded & 0xFF7FFF7F, bias), scale)


@triton.jit
def decode_int8_fragments(q0, q8, s0, s8):
    low0 = byte_permute(q0, 0x43, 0x4140)
    low8 = byte_permute(q8, 0x43, 0x4140)
    high0 = byte_permute(q0, 0x43, 0x4342)
    high8 = byte_permute(q8, 0x43, 0x4342)
    a0 = scale_int8_pair(low0, s0)
    a2 = scale_int8_pair(low8, s8)
    a1 = scale_int8_pair(high0, s0)
    a3 = scale_int8_pair(high8, s8)
    return a0, a1, a2, a3


@triton.jit
def fp8_fragment_bits(q):
    magnitude = q & 0x7F7F7F7F
    nan_mask = byte_permute(magnitude + 0x01010101, 0, 0xBA98)
    high = logic3(q, nan_mask, 0x80808080, 0xE4)
    high = logic3(high, q >> 4, 0x07070707, 0xF8)
    low = (q << 4) & 0xF0F0F0F0
    return byte_permute(low, high, 0x5140), byte_permute(low, high, 0x7362)


@triton.jit
def decode_fp8_word(q, scale):
    low, high = fp8_fragment_bits(q)
    low = multiply_bf16_pairs(low, 0x7B807B80)
    high = multiply_bf16_pairs(high, 0x7B807B80)
    return multiply_bf16_pairs(low, scale), multiply_bf16_pairs(high, scale)


@triton.jit
def fold_fp8_scale_fragment(s):
    return multiply_bf16_pairs(s, 0x7B807B80)


@triton.jit
def decode_i4_register(q, s0, s1):
    codes = byte_permute(q, q >> 4, 0x5140) & 0x0F0F0F0F
    low = subtract_bf16_pairs(byte_permute(codes, 0x43, 0x4140), 0x43084308)
    high = subtract_bf16_pairs(byte_permute(codes, 0x43, 0x4342), 0x43084308)
    return multiply_bf16_pairs(low, s0), multiply_bf16_pairs(high, s1)


@triton.jit
def decode_mx_register(q, s0, s1, WIDE: tl.constexpr = False):
    codes = q & 0x7777
    low_bytes = byte_permute(0xC0800000, 0xC0804000, codes)
    high_bytes = byte_permute(0x3F3F3F00, 0x40404040, codes)
    signs = byte_permute(0x80808080, 0x80808080, q)
    # Wide tiles reuse each decoded word across several MMA operations.
    if WIDE:
        high_bytes = logic3(high_bytes, signs << 1, 0x80808080, 0xF8)
    else:
        high_bytes |= (signs << 1) & 0x80808080
    return (
        multiply_bf16_pairs(byte_permute(low_bytes, high_bytes, 0x5140), s0),
        multiply_bf16_pairs(byte_permute(low_bytes, high_bytes, 0x7362), s1),
    )


@triton.jit
def decode_mx_mul_4(q, s_fold):
    # Unpack 8 E2M1 nibbles into 4 BF16x2 pairs ordered (k0,k4), (k1,k5), (k2,k6), (k3,k7).
    return tl.inline_asm_elementwise(
        "{ .reg .u32 qh, t0, t1, t2, t3;\n"
        "ppu.and.b32 t0, $4, 0x000f000f;\n"
        "ppu.mul.lo.u32 t0, t0, 0x1040;\n"
        "ppu.and.b32 t0, t0, 0x81c081c0;\n"
        "ppu.mul.rn.bf16x2 $0, t0, $5;\n"
        "ppu.and.b32 t1, $4, 0x00f000f0;\n"
        "ppu.mul.lo.u32 t1, t1, 0x0104;\n"
        "ppu.and.b32 t1, t1, 0x81c081c0;\n"
        "ppu.mul.rn.bf16x2 $1, t1, $5;\n"
        "ppu.shr.b32 qh, $4, 8;\n"
        "ppu.and.b32 t2, qh, 0x000f000f;\n"
        "ppu.mul.lo.u32 t2, t2, 0x1040;\n"
        "ppu.and.b32 t2, t2, 0x81c081c0;\n"
        "ppu.mul.rn.bf16x2 $2, t2, $5;\n"
        "ppu.and.b32 t3, qh, 0x00f000f0;\n"
        "ppu.mul.lo.u32 t3, t3, 0x0104;\n"
        "ppu.and.b32 t3, t3, 0x81c081c0;\n"
        "ppu.mul.rn.bf16x2 $3, t3, $5;\n"
        "}",
        "=r,=r,=r,=r,r,r",
        [q, s_fold],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def decode_mx_mul_pair(q, scale, HI: tl.constexpr, FAST: tl.constexpr):
    # FAST folds 2^126 into the E8M0 scale (exact for e <= 128); the general
    # branch rebiases by 2^126 first so e in [129, 255] never overflows.
    rebias: tl.constexpr = (
        ""
        if FAST
        else (
            "ppu.mov.b32 bias, 0x7e807e80;\n"
            "ppu.mul.rn.bf16x2 t0, t0, bias;\n"
            "ppu.mul.rn.bf16x2 t1, t1, bias;\n"
        )
    )
    if HI == 0:
        regs: tl.constexpr = "t0, t1" if FAST else "t0, t1, bias"
        return tl.inline_asm_elementwise(
            "{ .reg .u32 " + regs + ";\n"
            "ppu.and.b32 t0, $2, 0x000f000f;\n"
            "ppu.mul.lo.u32 t0, t0, 0x1040;\n"
            "ppu.and.b32 t0, t0, 0x81c081c0;\n"
            "ppu.and.b32 t1, $2, 0x00f000f0;\n"
            "ppu.mul.lo.u32 t1, t1, 0x0104;\n"
            "ppu.and.b32 t1, t1, 0x81c081c0;\n"
            + rebias
            + "ppu.mul.rn.bf16x2 $0, t0, $3;\n"
            "ppu.mul.rn.bf16x2 $1, t1, $3;\n"
            "}",
            "=r,=r,r,r",
            [q, scale],
            dtype=(tl.uint32, tl.uint32),
            is_pure=True,
            pack=1,
        )
    else:
        regs: tl.constexpr = "qh, t0, t1" if FAST else "qh, t0, t1, bias"
        return tl.inline_asm_elementwise(
            "{ .reg .u32 " + regs + ";\n"
            "ppu.shr.b32 qh, $2, 8;\n"
            "ppu.and.b32 t0, qh, 0x000f000f;\n"
            "ppu.mul.lo.u32 t0, t0, 0x1040;\n"
            "ppu.and.b32 t0, t0, 0x81c081c0;\n"
            "ppu.and.b32 t1, qh, 0x00f000f0;\n"
            "ppu.mul.lo.u32 t1, t1, 0x0104;\n"
            "ppu.and.b32 t1, t1, 0x81c081c0;\n"
            + rebias
            + "ppu.mul.rn.bf16x2 $0, t0, $3;\n"
            "ppu.mul.rn.bf16x2 $1, t1, $3;\n"
            "}",
            "=r,=r,r,r",
            [q, scale],
            dtype=(tl.uint32, tl.uint32),
            is_pure=True,
            pack=1,
        )


@triton.jit
def dot4_bf16x2_to_f32(w0, w1, w2, w3, b0, b1, b2, b3):
    # Packed BF16x2 FMA chain runs at full non-MMA VALU rate on PPU.
    pair_sum = tl.inline_asm_elementwise(
        "{ .reg .u32 p;\n"
        "ppu.mul.rn.bf16x2 p, $1, $5;\n"
        "ppu.fma.rn.bf16x2 p, $2, $6, p;\n"
        "ppu.fma.rn.bf16x2 p, $3, $7, p;\n"
        "ppu.fma.rn.bf16x2 $0, $4, $8, p;\n"
        "}",
        "=r,r,r,r,r,r,r,r,r",
        [w0, w1, w2, w3, b0, b1, b2, b3],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return (pair_sum << 16).to(tl.float32, bitcast=True) + (pair_sum & 0xFFFF0000).to(
        tl.float32, bitcast=True
    )


@triton.jit
def e8m0_to_bf16_bits(byte):
    bits = tl.where(byte == 0, 0x0040, byte << 7)
    return tl.where(byte == 255, 0x7FC0, bits)


@triton.jit
def e8m0_to_f32(byte):
    bits = tl.where(byte == 0, 0x00400000, byte << 23)
    bits = tl.where(byte == 255, 0x7FC00000, bits)
    return bits.to(tl.float32, bitcast=True)


# Packed expert tiles
W8_TILE_BYTES = tl.constexpr(128 * 128)

W8_HALF_TILE_BYTES = tl.constexpr(64 * 128)

EXPERT_ID_MASK = tl.constexpr(0x3FFFFFFF)

SHORT_TILE_FLAG = tl.constexpr(0x40000000)


@triton.jit
def load_w8_packed_scales(ptr, stride_n, FOLD: tl.constexpr):
    words = ptr.to(tl.pointer_type(tl.uint32))
    first = tl.load(words)
    second = tl.load(words + 4 * stride_n)
    if FOLD:
        first = fold_fp8_scale_fragment(first)
        second = fold_fp8_scale_fragment(second)
    return first, second


@triton.jit
def w8_scale_fragment(scale, k_tile, PACKED: tl.constexpr, FOLD: tl.constexpr):
    if PACKED:
        bits = (scale >> (16 * k_tile)) & 0xFFFF
    else:
        bits = scale.to(tl.uint16, bitcast=True).to(tl.uint32)
    fragment = bits | (bits << 16)
    if FOLD and not PACKED:
        fragment = fold_fp8_scale_fragment(fragment)
    return fragment


@triton.jit
def prefetch_activations(
    activation_smem,
    activations,
    reduction_size: tl.constexpr,
    row_tile,
    k_tile,
    copy_token,
    ROWS: tl.constexpr,
    PAIRED_ROWS: tl.constexpr = False,
):
    activation_base = (
        activations.to(tl.pointer_type(tl.uint8))
        + row_tile.to(tl.int64) * ROWS * reduction_size * 2
    )
    if PAIRED_ROWS:
        # Two consecutive K16 fragments of eight routes form one 16-row AIU tile.
        tl.static_assert(ROWS == 8)
        copy_token = copy_tile_async(
            activation_smem,
            activation_base,
            16,
            reduction_size,
            128,
            k_tile * 128,
            copy_token,
        )
    else:
        for half in tl.static_range(2):
            copy_token = copy_tile_async(
                activation_smem + half * ROWS * 128,
                activation_base,
                ROWS,
                reduction_size * 2,
                128,
                k_tile * 256 + half * 128,
                copy_token,
            )
    return copy_token


@triton.jit
def prefetch_quantized_tile(
    weight_smem,
    activation_smem,
    weight_bytes,
    activations,
    QN,
    reduction_size: tl.constexpr,
    row_tile,
    k_tile,
    copy_token,
    ROWS: tl.constexpr,
    IS_SPLIT_Q: tl.constexpr = False,
    PAIRED_ROWS: tl.constexpr = False,
    WEIGHT_K_BYTES: tl.constexpr = 128,
):
    copy_token = prefetch_activations(
        activation_smem,
        activations,
        reduction_size,
        row_tile,
        k_tile,
        copy_token,
        ROWS,
        PAIRED_ROWS,
    )
    if IS_SPLIT_Q:
        # Split the two warp groups into independent 8 KiB swizzled blocks.
        copy_token = copy_tile_async(
            weight_smem, weight_bytes, 64, QN, 128, k_tile * 128, copy_token
        )
        copy_token = copy_tile_async(
            weight_smem + W8_HALF_TILE_BYTES,
            weight_bytes + 64 * QN,
            64,
            QN,
            128,
            k_tile * 128,
            copy_token,
        )
    else:
        copy_token = copy_tile_async(
            weight_smem,
            weight_bytes,
            128,
            QN,
            WEIGHT_K_BYTES,
            k_tile * WEIGHT_K_BYTES,
            copy_token,
        )
    return commit_copy_group(copy_token)


@triton.jit
def store_k32(k):
    # FP4 has eight K values per loaded word; its permutation is self-inverse.
    return (k & ~31) | (k & 1) | ((k & 6) << 2) | ((k & 24) >> 2)


@triton.jit
def store_k32_mul(k):
    # Match (k0,k4),(k1,k5) / (k2,k6),(k3,k7) emitted by decode_mx_mul_pair.
    return (k & ~31) | ((k & 3) << 3) | ((k & 28) >> 2)


@triton.jit
def mx_packed_scale_pair(word, idx: tl.constexpr, FAST: tl.constexpr):
    if FAST:
        # Caller pre-added 0x7E7E7E7E to word so byte idx holds e + 126.
        return byte_permute(word, 0, 0x4040 + idx * 0x0101) << 7
    else:
        byte = (word >> (idx * 8)) & 255
        bits = e8m0_to_bf16_bits(byte)
        return bits | (bits << 16)


@triton.jit
def mx_scale_source(ptr, PACKED_SCALE: tl.constexpr):
    if PACKED_SCALE:
        return tl.load(ptr.to(tl.pointer_type(tl.uint32)))
    else:
        return ptr


@triton.jit
def mx_scale_fragment(
    source, stride_group, group: tl.constexpr, PACKED_SCALE: tl.constexpr
):
    if PACKED_SCALE:
        byte = (source >> (group * 8)) & 255
    else:
        byte = tl.load(source + group * stride_group).to(tl.uint32)
    bits = e8m0_to_bf16_bits(byte)
    return bits | (bits << 16)


@triton.jit
def decode_w4_fragment_pair(q0, q8, s0, s1, half: tl.constexpr, MX: tl.constexpr):
    lo, hi = q0 >> (half * 16), q8 >> (half * 16)
    if MX:
        a0, a1 = decode_mx_register(lo, s0, s0)
        a2, a3 = decode_mx_register(hi, s1, s1)
    else:
        codes = tl.join(lo, hi)
        scales = tl.join(s0, s1)
        low, high = decode_i4_register(codes, scales, scales)
        a0, a2 = tl.split(low)
        a1, a3 = tl.split(high)
    return a0, a1, a2, a3


@triton.jit
def prefetch_w4_square(
    weight_smem,
    activation_smem,
    weight_bytes,
    activations,
    QN,
    reduction_size: tl.constexpr,
    row_tile,
    k_tile,
    copy_token,
    ROWS: tl.constexpr,
):
    copy_token = copy_tile_async(
        weight_smem, weight_bytes, 64, QN, 64, k_tile * 64, copy_token
    )
    copy_token = prefetch_activations(
        activation_smem,
        activations,
        reduction_size,
        row_tile,
        k_tile,
        copy_token,
        ROWS,
    )
    return commit_copy_group(copy_token)


@triton.jit
def store_k16(k):
    # The permutation stays inside a scale group and avoids weight repacking.
    return (k & ~15) | (k & 1) | ((k & 2) << 2) | ((k & 12) >> 1)


@triton.jit
def store_k16_7op(k):
    # Match the (b0, b2) / (b1, b3) order emitted by decode_fp8_7op_qnan.
    return (k & ~15) | ((k & 1) << 3) | ((k & 14) >> 1)


@triton.jit
def load_activation_fragment_x2(shared, channel: tl.constexpr, lane):
    # The AIU swizzle rotates four-row groups and swaps the two 16-byte halves.
    sector = channel // 32
    skew = ((sector & 1) << 1) | (sector >> 1)
    row = lane // 4
    rotated_row = (row & ~3) | ((row + skew) & 3)
    word = (lane % 4) ^ ((row // 4) * 4)
    offset = sector * 64 + rotated_row * 8 + word
    ptr = shared.to(tl.uint64).to(tl.pointer_type(tl.uint32, 3))
    return tl.load(ptr + offset), tl.load(ptr + (offset ^ 4))


@triton.jit
def apply_fp8_nan_mask(acc, na0, na1, LIVE: tl.constexpr):
    m0 = reduce_fp8_quad_nan(na0)
    m1 = reduce_fp8_quad_nan(na1)
    masked_acc = ()
    for chunk_m in tl.static_range(LIVE // 16):
        for j in tl.static_range(4):
            masked_acc += (tl.where(m0, float("nan"), acc[chunk_m * 8 + j]),)
        for j in tl.static_range(4):
            masked_acc += (tl.where(m1, float("nan"), acc[chunk_m * 8 + j + 4]),)
    return masked_acc


@triton.jit
def store_narrow8_tile(
    c0,
    c1,
    c2,
    c3,
    output_tile,
    router_weights,
    token0,
    token1,
    VALID,
    n0,
    CM,
    CN,
    MUL: tl.constexpr,
    w0=None,
    w1=None,
):
    if MUL:
        if w0 is None:
            w0 = tl.load(router_weights + token0, token0 < VALID, other=0).to(
                tl.float32
            )
            w1 = tl.load(router_weights + token1, token1 < VALID, other=0).to(
                tl.float32
            )
        c0 *= w0
        c2 *= w0
        c1 *= w1
        c3 *= w1
    out_dtype: tl.constexpr = output_tile.dtype.element_ty
    tl.store(output_tile + token0 * CM + n0 * CN, c0.to(out_dtype), token0 < VALID)
    tl.store(output_tile + token1 * CM + n0 * CN, c1.to(out_dtype), token1 < VALID)
    tl.store(
        output_tile + token0 * CM + (n0 + 8) * CN, c2.to(out_dtype), token0 < VALID
    )
    tl.store(
        output_tile + token1 * CM + (n0 + 8) * CN, c3.to(out_dtype), token1 < VALID
    )


@triton.jit
def store_wide_tile_direct(
    acc,
    output_tile,
    router_weights,
    route_ids,
    base_row,
    VALID,
    n0,
    lane_in_group,
    CM,
    CN,
    LIVE: tl.constexpr,
    MUL: tl.constexpr,
    offset_type: tl.constexpr,
):
    out_dtype: tl.constexpr = output_tile.dtype.element_ty
    for chunk in tl.static_range(LIVE // 16):
        for j in tl.static_range(4):
            token = tl.load(
                route_ids + base_row + chunk * 16 + lane_in_group + 4 * j
            ).to(offset_type)
            v0 = acc[chunk * 8 + j]
            v1 = acc[chunk * 8 + j + 4]
            if MUL:
                w = tl.load(router_weights + token, token < VALID, other=0).to(
                    tl.float32
                )
                v0 *= w
                v1 *= w
            tl.store(
                output_tile + token * CM + n0 * CN, v0.to(out_dtype), token < VALID
            )
            tl.store(
                output_tile + token * CM + (n0 + 8) * CN,
                v1.to(out_dtype),
                token < VALID,
            )


@triton.jit
def mma_wide_subtile(
    acc,
    a0,
    a1,
    a2,
    a3,
    activation_smem,
    sub: tl.constexpr,
    half_bytes: tl.constexpr,
    act_rows: tl.constexpr,
    LIVE: tl.constexpr,
    copy_token,
):
    next_acc = ()
    for chunk_m in tl.static_range(LIVE // 16):
        b0, b1, b2, b3 = load_matrix_x4(
            activation_smem + (sub // 4) * half_bytes,
            chunk_m * 16,
            act_rows,
            (sub % 4) * 32,
            copy_token,
        )
        next_acc += mma_bf16_square(
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            acc[chunk_m * 8],
            acc[chunk_m * 8 + 1],
            acc[chunk_m * 8 + 2],
            acc[chunk_m * 8 + 3],
            acc[chunk_m * 8 + 4],
            acc[chunk_m * 8 + 5],
            acc[chunk_m * 8 + 6],
            acc[chunk_m * 8 + 7],
        )
    return next_acc


@triton.jit
def w8_slot_address(buffer, stage):
    return tle_async.gpu.local_ptr(buffer, (stage, 0)).to(tl.int64).to(tl.int32)
