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

"""Hopper (SM90) W8A16 FP8 (E4M3FN) Triton kernels with bit-exact ALU/CVT PTX."""

from __future__ import annotations

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.kernels import (
    _concat_k64,
)


# ============================================================================
# Hopper SM90 FP8 E4M3FN -> BF16 / FP16 bit-exact PTX dequantization
# ============================================================================
@triton.jit
def _dequant_fp8_bf16_folded(b_u32, s_bf16):
    """Bit-exact 4x E4M3FN -> 4x BF16 via pure-ALU bit-shift and scale*2^120."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 r0, r1, t01, t23, b01, b23, sc2;
        .reg .b16 o0, o1, o2, o3, hs;
        mov.b32 r0, $4;
        shl.b32 r1, r0, 8;
        shr.u32 t01, r0, 4;
        shr.u32 t23, r1, 4;
        and.b32 t01, t01, 133171184;
        and.b32 t23, t23, 133171184;
        lop3.b32 b01, r0, -2147450880, t01, 234;
        lop3.b32 b23, r1, -2147450880, t23, 234;
        mov.b16 hs, $5;
        mov.b32 sc2, {hs, hs};
        mul.rn.bf16x2 b01, b01, sc2;
        mul.rn.bf16x2 b23, b23, sc2;
        mov.b32 {o0, o1}, b01;
        mov.b32 {o2, o3}, b23;
        mov.b16 $0, o0;
        mov.b16 $1, o1;
        mov.b16 $2, o2;
        mov.b16 $3, o3;
        }
        """,
        constraints="=h,=h,=h,=h,r,h",
        args=[b_u32, s_bf16],
        dtype=(tl.bfloat16,) * 4,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_fp8_bf16_unfolded(b_u32, s_bf16):
    """Bit-exact 4x E4M3FN -> 4x BF16 multiplying by 2^120 in-kernel (extreme scales & capture)."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 r0, r1, t01, t23, b01, b23, sc2, bias2;
        .reg .b16 o0, o1, o2, o3, hs;
        mov.b32 r0, $4;
        shl.b32 r1, r0, 8;
        shr.u32 t01, r0, 4;
        shr.u32 t23, r1, 4;
        and.b32 t01, t01, 133171184;
        and.b32 t23, t23, 133171184;
        lop3.b32 b01, r0, -2147450880, t01, 234;
        lop3.b32 b23, r1, -2147450880, t23, 234;
        mov.u32 bias2, 2072017792;
        mul.rn.bf16x2 b01, b01, bias2;
        mul.rn.bf16x2 b23, b23, bias2;
        mov.b16 hs, $5;
        mov.b32 sc2, {hs, hs};
        mul.rn.bf16x2 b01, b01, sc2;
        mul.rn.bf16x2 b23, b23, sc2;
        mov.b32 {o0, o1}, b01;
        mov.b32 {o2, o3}, b23;
        mov.b16 $0, o0;
        mov.b16 $1, o1;
        mov.b16 $2, o2;
        mov.b16 $3, o3;
        }
        """,
        constraints="=h,=h,=h,=h,r,h",
        args=[b_u32, s_bf16],
        dtype=(tl.bfloat16,) * 4,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_fp8_fp16(b_u32, s_fp16):
    """Bit-exact 4x E4M3FN -> 4x FP16 using SM90 cvt.rn.f16x2.e4m3x2."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 r0, f01, f23, sc2;
        .reg .b16 h01, h23, o0, o1, o2, o3, hs;
        mov.b32 r0, $4;
        mov.b32 {h01, h23}, r0;
        cvt.rn.f16x2.e4m3x2 f01, h01;
        cvt.rn.f16x2.e4m3x2 f23, h23;
        mov.b16 hs, $5;
        mov.b32 sc2, {hs, hs};
        mul.rn.f16x2 f01, f01, sc2;
        mul.rn.f16x2 f23, f23, sc2;
        mov.b32 {o0, o1}, f01;
        mov.b32 {o2, o3}, f23;
        mov.b16 $0, o0;
        mov.b16 $1, o1;
        mov.b16 $2, o2;
        mov.b16 $3, o3;
        }
        """,
        constraints="=h,=h,=h,=h,r,h",
        args=[b_u32, s_fp16],
        dtype=(tl.float16,) * 4,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_fp8_vals(
    b_u32,
    sc,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
):
    """Dequantize packed FP8 words using an already-loaded scale vector."""
    if IS_FP16:
        return _dequant_fp8_fp16(b_u32, sc)
    else:
        if FOLD_SCALE:
            return _dequant_fp8_bf16_folded(b_u32, sc)
        else:
            return _dequant_fp8_bf16_unfolded(b_u32, sc)


@triton.jit
def _dequant_fp8_tile(
    b_u32,
    scale_base,
    k,
    stride_bsg,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
):
    """Load per-128 scale for BK=64 tile index k and dequantize 4x FP8."""
    sc = tl.load(scale_base + (k >> 1) * stride_bsg)[:, None]
    return _dequant_fp8_vals(b_u32, sc, IS_FP16, FOLD_SCALE)


# ============================================================================
# Contiguous sorted-order pre-gather and vectorized SwiGLU helpers
# ============================================================================
@triton.jit(do_not_specialize=["num_valid_tokens", "stride_xm"])
def _gather_a_sorted_kernel(
    x_ptr,
    sorted_token_ids_ptr,
    num_tokens_post_padded_ptr,
    out_ptr,
    num_valid_tokens,
    stride_xm,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    """Gather hidden_states into contiguous sorted-token order, zeroing padded rows."""
    pid_m = tl.program_id(0).to(tl.int64)
    if pid_m >= tl.load(num_tokens_post_padded_ptr):
        return
    pid_k = tl.program_id(1)
    tok = tl.load(sorted_token_ids_ptr + pid_m).to(tl.int64)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs_k < K
    out_dtype: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    if tok < num_valid_tokens:
        val = tl.load(x_ptr + (tok // TOP_K) * stride_xm + offs_k, mask=mask, other=0.0)
    else:
        val = tl.zeros((BLOCK_K,), dtype=out_dtype)
    tl.store(out_ptr + pid_m * K + offs_k, val, mask=mask)


@triton.jit(do_not_specialize=["num_valid_tokens"])
def _silu_mul_sorted_kernel(
    gu_ptr,
    out_ptr,
    sorted_token_ids_ptr,
    num_tokens_post_padded_ptr,
    num_valid_tokens,
    I: tl.constexpr,
    BLOCK_I: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    """Fused SwiGLU over sorted-order [EM, 2*I] -> [EM, I], zeroing padded rows."""
    pid_m = tl.program_id(0).to(tl.int64)
    if pid_m >= tl.load(num_tokens_post_padded_ptr):
        return
    pid_i = tl.program_id(1)
    tok = tl.load(sorted_token_ids_ptr + pid_m).to(tl.int64)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = offs_i < I
    out_dtype: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    if tok < num_valid_tokens:
        base = gu_ptr + pid_m * (2 * I) + offs_i
        g = tl.load(base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + I, mask=mask, other=0.0).to(tl.float32)
        val = ((g * tl.sigmoid(g)) * u).to(out_dtype)
    else:
        val = tl.zeros((BLOCK_I,), dtype=out_dtype)
    tl.store(out_ptr + pid_m * I + offs_i, val, mask=mask)


# ============================================================================
# 2-Kernel Tiny-Decode Direct-Route Path (BK=64, Split-K1 Barrier, Hopper PDL)
# ============================================================================
@triton.jit
def _direct_fp8_gateup_silu_zero_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    out_zero_ptr,
    s_ptr,
    topk_ids_ptr,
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
    TOP_K: tl.constexpr,
    ZERO_OUT_ELEMS: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """2-kernel tiny-M FP8 GEMM1: static BK=64 loop, fused SiLU & out.zero_()."""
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
    offs_bk = tl.arange(0, 16)
    offs_ak = tl.arange(0, 64)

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

    for k in range(0, K // 64):
        bg = tl.load(bg_ptrs)
        bu = tl.load(bu_ptrs)
        bsg = _dequant_fp8_tile(bg, sg_base, k, stride_bsg, IS_FP16, FOLD_SCALE)
        bsu = _dequant_fp8_tile(bu, su_base, k, stride_bsg, IS_FP16, FOLD_SCALE)
        af = tl.load(
            a_base + (k * 64 + offs_ak[:, None]) * stride_ak,
            mask=tmask[None, :],
            other=0.0,
        )
        acc_g = tl.dot(_concat_k64(bsg, BN), af, acc=acc_g)
        acc_u = tl.dot(_concat_k64(bsu, BN), af, acc=acc_u)
        bg_ptrs += 16 * stride_bk
        bu_ptrs += 16 * stride_bk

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
def _direct_fp8_gateup_silu_splitk_kernel(
    a_ptr,
    b_ptr,
    part_ptr,
    bar_ptr,
    c_ptr,
    out_zero_ptr,
    s_ptr,
    topk_ids_ptr,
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
    SPLIT_K: tl.constexpr,
    TOP_K: tl.constexpr,
    ZERO_OUT_ELEMS: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Split-K1 FP8 GEMM1 with self-resetting last-CTA atomic barrier and fused SiLU."""
    K_ITERS: tl.constexpr = K // 64
    ITERS_PER_SK: tl.constexpr = K_ITERS // SPLIT_K
    NUM_N: tl.constexpr = (I + BN - 1) // BN
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16

    pid_r = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    if ZERO_OUT_ELEMS > 0:
        if (pid_r == 0) & (pid_n == 0) & (pid_k == 0):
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
    offs_bk = tl.arange(0, 16)
    offs_ak = tl.arange(0, 64)

    k_start = pid_k * ITERS_PER_SK
    a_base = a_ptr + tok_id.to(tl.int64) * stride_am + tl.zeros((1, BM), dtype=tl.int64)
    bg_ptrs = (
        b_ptr
        + off_e * stride_be
        + offs_g[:, None] * stride_bn
        + (k_start * 16 + offs_bk[None, :]) * stride_bk
    )
    bu_ptrs = (
        b_ptr
        + off_e * stride_be
        + offs_u[:, None] * stride_bn
        + (k_start * 16 + offs_bk[None, :]) * stride_bk
    )
    sg_base = s_ptr + off_e * stride_bse + offs_g * stride_bsn
    su_base = s_ptr + off_e * stride_bse + offs_u * stride_bsn

    acc_g = tl.zeros((BN, BM), dtype=tl.float32)
    acc_u = tl.zeros((BN, BM), dtype=tl.float32)

    for ki in range(0, ITERS_PER_SK):
        k = k_start + ki
        bg = tl.load(bg_ptrs)
        bu = tl.load(bu_ptrs)
        bsg = _dequant_fp8_tile(bg, sg_base, k, stride_bsg, IS_FP16, FOLD_SCALE)
        bsu = _dequant_fp8_tile(bu, su_base, k, stride_bsg, IS_FP16, FOLD_SCALE)
        af = tl.load(
            a_base + (k * 64 + offs_ak[:, None]) * stride_ak,
            mask=tmask[None, :],
            other=0.0,
        )
        acc_g = tl.dot(_concat_k64(bsg, BN), af, acc=acc_g)
        acc_u = tl.dot(_concat_k64(bsu, BN), af, acc=acc_u)
        bg_ptrs += 16 * stride_bk
        bu_ptrs += 16 * stride_bk

    g_vec = tl.sum(tl.where(tmask[None, :], acc_g, 0.0), axis=1)
    u_vec = tl.sum(tl.where(tmask[None, :], acc_u, 0.0), axis=1)

    tile_id = pid_r * NUM_N + pid_n
    offs_n = tl.arange(0, BN)
    pbase = part_ptr + (tile_id.to(tl.int64) * SPLIT_K + pid_k) * (2 * BN)
    tl.store(pbase + offs_n, g_vec)
    tl.store(pbase + BN + offs_n, u_vec)
    tl.debug_barrier()

    arrived = tl.atomic_add(bar_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
    if arrived == SPLIT_K - 1:
        tl.store(bar_ptr + tile_id, 0)
        sg = tl.zeros((BN,), dtype=tl.float32)
        su = tl.zeros((BN,), dtype=tl.float32)
        tbase = part_ptr + tile_id.to(tl.int64) * (SPLIT_K * 2 * BN)
        for sk in tl.static_range(0, SPLIT_K):
            sb = tbase + sk * (2 * BN)
            sg += tl.load(sb + offs_n)
            su += tl.load(sb + BN + offs_n)
        out_v = (sg * tl.sigmoid(sg)) * su
        tl.store(
            c_ptr + pid_r.to(tl.int64) * I + offs_cn,
            out_v.to(compute_type),
            mask=offs_cn < I,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _direct_fp8_down_atomic_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    s_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT_K: tl.constexpr,
    TOP_K: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """2-kernel tiny-M FP8 GEMM2: static BK=64 loop + direct atomic_add to output."""
    K_ITERS: tl.constexpr = K // 64
    ITERS_PER_SK: tl.constexpr = K_ITERS // SPLIT_K
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    pid_r = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    off_e = tl.load(topk_ids_ptr + pid_r).to(tl.int64)
    tok_id = pid_r // TOP_K
    offs_m = tl.arange(0, BM)
    tmask = offs_m == 0

    offs_cn = pid_n * BN + tl.arange(0, BN)
    offs_bn = offs_cn % N
    offs_bk = tl.arange(0, 16)
    offs_ak = tl.arange(0, 64)

    k_start = pid_k * ITERS_PER_SK
    a_base = a_ptr + pid_r.to(tl.int64) * K + tl.zeros((1, BM), dtype=tl.int64)
    b_ptrs = (
        b_ptr
        + off_e * stride_be
        + offs_bn[:, None] * stride_bn
        + (k_start * 16 + offs_bk[None, :]) * stride_bk
    )
    s_base = s_ptr + off_e * stride_bse + offs_bn * stride_bsn
    acc = tl.zeros((BN, BM), dtype=tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    for ki in range(0, ITERS_PER_SK):
        k = k_start + ki
        bp = tl.load(b_ptrs)
        bs = _dequant_fp8_tile(bp, s_base, k, stride_bsg, IS_FP16, FOLD_SCALE)
        af = tl.load(
            a_base + (k * 64 + offs_ak[:, None]),
            mask=tmask[None, :],
            other=0.0,
        )
        acc = tl.dot(_concat_k64(bs, BN), af, acc=acc)
        b_ptrs += 16 * stride_bk

    rw = tl.load(topk_weights_ptr + pid_r).to(tl.float32)
    acc = acc * rw
    c_ptrs = (
        c_ptr
        + tok_id.to(tl.int64) * stride_cm
        + offs_cn[:, None] * stride_cn
        + tl.zeros((1, BM), dtype=tl.int64)
    )
    tl.atomic_add(
        c_ptrs,
        acc.to(compute_type),
        mask=tmask[None, :] & (offs_cn[:, None] < N),
        sem="relaxed",
    )


# ============================================================================
# Grouped-Expert Static-Loop Hopper WGMMA / MMA Kernels (Sorted-Order Inter)
# ============================================================================
@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_fp8_gateup_silu_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    s_ptr,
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
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    DOUBLE_PUMP: tl.constexpr,
    EVICT_W: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fused W8A16 FP8 Gate/Up + SwiGLU writing sorted-order inter (0 on padded rows)."""
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    ev: tl.constexpr = "evict_first" if EVICT_W else ""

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
    offs_bk = tl.arange(0, 16)
    offs_ak = tl.arange(0, 64)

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
    scale_base_gate = s_ptr + off_experts * stride_bse + offs_bn_gate * stride_bsn
    scale_base_up = s_ptr + off_experts * stride_bse + offs_bn_up * stride_bsn

    acc_gate = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)

    if DOUBLE_PUMP:
        for g in range(0, K // 128):
            sg = tl.load(scale_base_gate + g * stride_bsg)[:, None]
            su = tl.load(scale_base_up + g * stride_bsg)[:, None]
            bg0 = tl.load(b_ptrs_gate, eviction_policy=ev)
            bu0 = tl.load(b_ptrs_up, eviction_policy=ev)
            a0 = tl.load(
                a_base + (g * 128 + offs_ak[:, None]) * stride_ak,
                mask=token_mask[None, :],
                other=0.0,
            )
            acc_gate = tl.dot(
                _concat_k64(_dequant_fp8_vals(bg0, sg, IS_FP16, FOLD_SCALE), BLOCK_SIZE_N),
                a0,
                acc=acc_gate,
            )
            acc_up = tl.dot(
                _concat_k64(_dequant_fp8_vals(bu0, su, IS_FP16, FOLD_SCALE), BLOCK_SIZE_N),
                a0,
                acc=acc_up,
            )
            bg1 = tl.load(b_ptrs_gate + 16 * stride_bk, eviction_policy=ev)
            bu1 = tl.load(b_ptrs_up + 16 * stride_bk, eviction_policy=ev)
            a1 = tl.load(
                a_base + (g * 128 + 64 + offs_ak[:, None]) * stride_ak,
                mask=token_mask[None, :],
                other=0.0,
            )
            acc_gate = tl.dot(
                _concat_k64(_dequant_fp8_vals(bg1, sg, IS_FP16, FOLD_SCALE), BLOCK_SIZE_N),
                a1,
                acc=acc_gate,
            )
            acc_up = tl.dot(
                _concat_k64(_dequant_fp8_vals(bu1, su, IS_FP16, FOLD_SCALE), BLOCK_SIZE_N),
                a1,
                acc=acc_up,
            )
            b_ptrs_gate += 32 * stride_bk
            b_ptrs_up += 32 * stride_bk
    else:
        for k in range(0, K // 64):
            b_gate = tl.load(b_ptrs_gate, eviction_policy=ev)
            b_up = tl.load(b_ptrs_up, eviction_policy=ev)
            bs_gate = _dequant_fp8_tile(
                b_gate, scale_base_gate, k, stride_bsg, IS_FP16, FOLD_SCALE
            )
            bs_up = _dequant_fp8_tile(
                b_up, scale_base_up, k, stride_bsg, IS_FP16, FOLD_SCALE
            )
            a_tile = tl.load(
                a_base + (k * 64 + offs_ak[:, None]) * stride_ak,
                mask=token_mask[None, :],
                other=0.0,
            )
            acc_gate = tl.dot(_concat_k64(bs_gate, BLOCK_SIZE_N), a_tile, acc=acc_gate)
            acc_up = tl.dot(_concat_k64(bs_up, BLOCK_SIZE_N), a_tile, acc=acc_up)
            b_ptrs_gate += 16 * stride_bk
            b_ptrs_up += 16 * stride_bk

    accumulator = (acc_gate * tl.sigmoid(acc_gate)) * acc_up
    # Store in contiguous sorted-token order with 0 on padded rows so G2 loads without gather.
    out = tl.where(token_mask[None, :], accumulator, 0.0).to(compute_type)
    c_ptrs = c_ptr + stride_cm * offs_token_id[None, :] + stride_cn * offs_cn[:, None]
    tl.store(c_ptrs, out, mask=offs_cn[:, None] < N)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_fp8_gateup_unfused_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    s_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N2: tl.constexpr,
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
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
):
    """Unfused high-occupancy FP8 Gate/Up GEMM for large-M compute-bound batches."""
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N2, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    if pid_m * BLOCK_SIZE_M >= tl.load(num_tokens_post_padded_ptr):
        return

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn = offs_cn % N2
    offs_bk = tl.arange(0, 16)
    offs_ak = tl.arange(0, 64)

    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    a_base = a_ptr + (offs_token[None, :] // top_k) * stride_am

    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    scale_base = s_ptr + off_experts * stride_bse + offs_bn * stride_bsn
    acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)

    for k in range(0, K // 64):
        b_packed = tl.load(b_ptrs)
        bs = _dequant_fp8_tile(b_packed, scale_base, k, stride_bsg, IS_FP16, FOLD_SCALE)
        a_tile = tl.load(
            a_base + (k * 64 + offs_ak[:, None]) * stride_ak,
            mask=token_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(_concat_k64(bs, BLOCK_SIZE_N), a_tile, acc=acc)
        b_ptrs += 16 * stride_bk

    c_ptrs = c_ptr + stride_cm * offs_token_id[None, :] + stride_cn * offs_cn[:, None]
    tl.store(c_ptrs, acc.to(compute_type), mask=offs_cn[:, None] < N2)


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_fp8_down_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    s_ptr,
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
    GROUP_SIZE_M: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    DOUBLE_PUMP: tl.constexpr,
    EVICT_W: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """W8A16 FP8 Down GEMM reading contiguous sorted-order inter (zero gather)."""
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    ev: tl.constexpr = "evict_first" if EVICT_W else ""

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

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn = offs_cn % N
    offs_bk = tl.arange(0, 16)
    offs_ak = tl.arange(0, 64)

    a_base = a_ptr + offs_token_id[None, :] * stride_am
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    scale_base = s_ptr + off_experts * stride_bse + offs_bn * stride_bsn
    accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if DOUBLE_PUMP:
        for g in range(0, K // 128):
            sc = tl.load(scale_base + g * stride_bsg)[:, None]
            b0 = tl.load(b_ptrs, eviction_policy=ev)
            a0 = tl.load(a_base + (g * 128 + offs_ak[:, None]) * stride_ak)
            accumulator = tl.dot(
                _concat_k64(_dequant_fp8_vals(b0, sc, IS_FP16, FOLD_SCALE), BLOCK_SIZE_N),
                a0,
                acc=accumulator,
            )
            b1 = tl.load(b_ptrs + 16 * stride_bk, eviction_policy=ev)
            a1 = tl.load(a_base + (g * 128 + 64 + offs_ak[:, None]) * stride_ak)
            accumulator = tl.dot(
                _concat_k64(_dequant_fp8_vals(b1, sc, IS_FP16, FOLD_SCALE), BLOCK_SIZE_N),
                a1,
                acc=accumulator,
            )
            b_ptrs += 32 * stride_bk
    else:
        for k in range(0, K // 64):
            b_packed = tl.load(b_ptrs, eviction_policy=ev)
            bs = _dequant_fp8_tile(
                b_packed, scale_base, k, stride_bsg, IS_FP16, FOLD_SCALE
            )
            a_tile = tl.load(a_base + (k * 64 + offs_ak[:, None]) * stride_ak)
            accumulator = tl.dot(_concat_k64(bs, BLOCK_SIZE_N), a_tile, acc=accumulator)
            b_ptrs += 16 * stride_bk

    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0).to(
        tl.float32
    )
    accumulator = accumulator * moe_weight[None, :]

    c_ptrs = c_ptr + stride_cm * offs_token[None, :] + stride_cn * offs_cn[:, None]
    c_mask = token_mask[None, :] & (offs_cn[:, None] < N)
    tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
