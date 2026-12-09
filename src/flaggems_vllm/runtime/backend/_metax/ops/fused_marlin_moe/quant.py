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

"""Register-level decoding of E4M3 and uint4b8 weight tiles on MetaX."""

import torch
import triton
import triton.language as tl

FP8_DECODE_SCALE = tl.constexpr(256.0)
FP8_BF16_REBIAS = tl.constexpr(2.0**120)
# A nibble ORed into the mantissa of 2^7 (BF16) or 2^10 (FP16) gives that
# power plus the nibble exactly; the bias also removes the UINT4B8 zero point.
INT4_BF16_MAGIC = tl.constexpr(0x43004300)
INT4_FP16_MAGIC = tl.constexpr(0x64006400)


@triton.jit
def decode_fp8_e4m3(weight):
    """E4M3FN bytes to exact FP16 values divided by FP8_DECODE_SCALE."""
    bits = weight.to(tl.int8, bitcast=True).to(tl.int16)
    raw = (bits << 7) & -0x4001
    # 0x7f / 0xff map to +/-0x3f80; adding 0x0080 carries into bit 14 to form FP16 NaN.
    return (raw | ((raw + 0x0080) & 0x4000)).to(tl.float16, bitcast=True)


@triton.jit
def fp32_bits_to_bf16(bits):
    # Exact for finite E4M3 values (low 16 FP32 bits are zero); 0x7f / 0xff are
    # handled via SWAR NaN accumulation in the caller.
    value = bits.to(tl.float32, bitcast=True) * FP8_BF16_REBIAS
    value = (value.to(tl.int32, bitcast=True) >> 16).to(tl.int16)
    return value.to(tl.bfloat16, bitcast=True)


@triton.jit
def fold_fp8_nan_flags(flags, ROWS: tl.constexpr, WORDS_K: tl.constexpr):
    """Fold SWAR E4M3FN NaN flags 4x along WORDS_K with zero-cost register splits."""
    if WORDS_K >= 4:
        lo, hi = tl.split(tl.reshape(flags, (ROWS, WORDS_K // 2, 2)))
        flags = lo | hi
        lo, hi = tl.split(tl.reshape(flags, (ROWS, WORDS_K // 4, 2)))
        flags = lo | hi
    return flags


@triton.jit
def fold_fp8_nan_words(word, ROWS: tl.constexpr, WORDS_K: tl.constexpr):
    """SWAR E4M3FN NaN detector: bit 7 of each byte becomes 1 iff 0x7f or 0xff."""
    return fold_fp8_nan_flags((word & 0x7F7F7F7F) + 0x01010101, ROWS, WORDS_K)


@triton.jit
def decode_fp8_e4m3_words(
    word,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    compute_type: tl.constexpr,
):
    """int32 words of four K-consecutive E4M3FN bytes to [ROWS, COLS] values.

    Finite codes are exact; 0x7f / 0xff map to +/-480 (BF16) or +/-1.875 (FP16)
    and are propagated as NaN by callers via fold_fp8_nan_words.
    """
    if compute_type == tl.bfloat16:
        # Arithmetic shifts; 0x87F00000 keeps sign and magnitude without rebias.
        byte0 = fp32_bits_to_bf16(((word << 24) >> 4) & -0x78100000)
        byte1 = fp32_bits_to_bf16(((word << 16) >> 4) & -0x78100000)
        byte2 = fp32_bits_to_bf16(((word << 8) >> 4) & -0x78100000)
        byte3 = fp32_bits_to_bf16((word >> 4) & -0x78100000)
    else:
        sign_odd = word & -0x7FFF8000
        sign_even = (word & 0x00800080) << 8
        even = ((word & 0x007F007F) << 7) | sign_even
        odd = ((word >> 1) & 0x3F803F80) | sign_odd
        byte0 = even.to(tl.int16).to(compute_type, bitcast=True)
        byte2 = (even >> 16).to(tl.int16).to(compute_type, bitcast=True)
        byte1 = odd.to(tl.int16).to(compute_type, bitcast=True)
        byte3 = (odd >> 16).to(tl.int16).to(compute_type, bitcast=True)
    return tl.reshape(
        tl.join(tl.join(byte0, byte2), tl.join(byte1, byte3)), (ROWS, COLS)
    )


@triton.jit
def decode_uint4b8_words(
    word, ROWS: tl.constexpr, COLS: tl.constexpr, compute_type: tl.constexpr
):
    """int32 words of eight K-consecutive UINT4B8 nibbles, low nibble first, to
    [ROWS, COLS] values offset by 2^7 (BF16) or 2^10 (FP16)."""
    magic = INT4_BF16_MAGIC if compute_type == tl.bfloat16 else INT4_FP16_MAGIC
    # Pair j holds nibble j in its low half and nibble j + 4 in its high half.
    pair0 = (word & 0x000F000F) | magic
    pair1 = ((word >> 4) & 0x000F000F) | magic
    pair2 = ((word >> 8) & 0x000F000F) | magic
    pair3 = ((word >> 12) & 0x000F000F) | magic
    low0 = pair0.to(tl.int16).to(compute_type, bitcast=True)
    low1 = pair1.to(tl.int16).to(compute_type, bitcast=True)
    low2 = pair2.to(tl.int16).to(compute_type, bitcast=True)
    low3 = pair3.to(tl.int16).to(compute_type, bitcast=True)
    high0 = (pair0 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    high1 = (pair1 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    high2 = (pair2 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    high3 = (pair3 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    even = tl.join(tl.join(low0, high0), tl.join(low2, high2))
    odd = tl.join(tl.join(low1, high1), tl.join(low3, high3))
    return tl.reshape(tl.join(even, odd), (ROWS, COLS))


@triton.jit
def sum_routes_p2_kernel(
    in_ptr,
    out_ptr,
    H: tl.constexpr,
    out_stride_m,
    ROWS: tl.constexpr,
    ROWS_P2: tl.constexpr,
    BN: tl.constexpr,
):
    """Reduce [M, ROWS, H] split/top-k route partials into [M, H]."""
    tok = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    col_mask = col < H
    r = tl.arange(0, ROWS_P2)
    mask = (r[:, None] < ROWS) & col_mask[None, :]
    vals = tl.load(
        in_ptr + (tok * ROWS + r[:, None]) * H + col[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        out_ptr + tok * out_stride_m + col,
        tl.sum(vals, axis=0).to(out_ptr.dtype.element_ty),
        mask=col_mask,
    )


@triton.jit
def fp8_gemv_down_par_kernel(
    a_ptr,
    w_ptr,
    scale_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Parallel-route (and optional split-K) FP8 down-projection GEMV."""
    route = tl.program_id(0).to(tl.int64)
    offs_n = tl.program_id(1) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    split = tl.program_id(2)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    w_step: tl.constexpr = BLOCK_SIZE_K // 4
    nan_cols: tl.constexpr = w_step // 4
    expert = tl.load(topk_ids_ptr + route).to(tl.int64)
    first_k = split * (K // SPLIT_K)
    w_ptrs = (
        w_ptr
        + expert * stride_we
        + offs_n[:, None] * stride_wn
        + first_k // 4
        + tl.arange(0, w_step)[None, :]
    )
    scale_ptrs = (
        scale_ptr + expert * stride_se + offs_n * stride_sn + first_k // GROUP_SIZE
    )
    a_ptrs = a_ptr + route * K + first_k + offs_k
    acc = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    nan_acc = tl.zeros((BLOCK_SIZE_N, nan_cols), dtype=tl.int32)
    for tile in tl.range(K // (SPLIT_K * BLOCK_SIZE_K)):
        group = tile * BLOCK_SIZE_K // GROUP_SIZE
        a = tl.load(a_ptrs).to(tl.float32)[None, :]
        sc = tl.load(scale_ptrs + group).to(tl.float32)
        word = tl.load(w_ptrs)
        nan_acc |= fold_fp8_nan_words(word, BLOCK_SIZE_N, w_step)
        code = decode_fp8_e4m3_words(word, BLOCK_SIZE_N, BLOCK_SIZE_K, tl.float16).to(
            tl.float32
        )
        acc += tl.sum(code * a, axis=1) * sc
        a_ptrs += BLOCK_SIZE_K
        w_ptrs += w_step
    acc *= FP8_DECODE_SCALE
    if MUL_ROUTED_WEIGHT:
        acc *= tl.load(topk_weights_ptr + route).to(tl.float32)
    has_nan = tl.sum(((nan_acc & -0x7F7F7F80) != 0).to(tl.int32), axis=1) != 0
    acc = tl.where(has_nan, float("nan"), acc)
    out_val = acc if SPLIT_K > 1 else acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + (route * SPLIT_K + split) * N + offs_n, out_val)


@triton.jit
def _store_mreuse_subtile(
    c_ptr,
    topk_weights_ptr,
    t_ids,
    mask,
    offs_n,
    acc,
    has_nan,
    stride_cm,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    if MUL_ROUTED_WEIGHT:
        w = tl.load(topk_weights_ptr + t_ids, mask=mask, other=0.0).to(tl.float32)
        acc *= w[:, None]
    acc = tl.where(has_nan[None, :], float("nan"), acc)
    tl.store(
        c_ptr + t_ids[:, None] * stride_cm + offs_n[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=mask[:, None],
    )


@triton.jit
def fp8_moe_mreuse_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    s_ptr,
    topk_weights_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_pad_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid,
    stride_am,
    stride_be,
    stride_bn,
    stride_cm,
    stride_bse,
    stride_bsn,
    M_REPS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    top_k: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    """Weight-reusing 16xM_REPS FP8 GEMM that skips empty padded 16-row subtiles."""
    BM_SUB: tl.constexpr = 16
    BM: tl.constexpr = BM_SUB * M_REPS
    pid = tl.program_id(0)
    num_n: tl.constexpr = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n
    if pid_m * BM >= tl.load(num_pad_ptr):
        return
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    wk: tl.constexpr = BK // 4
    b_ptrs = (
        b_ptr
        + expert * stride_be
        + offs_n[:, None] * stride_bn
        + tl.arange(0, wk)[None, :]
    )
    scale_ptrs = s_ptr + expert * stride_bse + offs_n * stride_bsn
    base_r = pid_m * BM
    sub = tl.arange(0, BM_SUB).to(tl.int64)
    dtype: tl.constexpr = a_ptr.dtype.element_ty
    scale_mul: tl.constexpr = 1.0 if dtype == tl.bfloat16 else FP8_DECODE_SCALE

    t0 = tl.load(sorted_ids_ptr + base_r + sub).to(tl.int64)
    m0 = t0 < num_valid
    a0 = a_ptr + (t0[:, None] // top_k) * stride_am + offs_k[None, :]
    acc0 = tl.zeros((BM_SUB, BN), dtype=tl.float32)

    if M_REPS >= 2:
        l1 = tl.load(sorted_ids_ptr + base_r + 16) < num_valid
        t1 = tl.load(sorted_ids_ptr + base_r + 16 + sub).to(tl.int64)
        m1 = t1 < num_valid
        a1 = a_ptr + (t1[:, None] // top_k) * stride_am + offs_k[None, :]
        acc1 = tl.zeros((BM_SUB, BN), dtype=tl.float32)
    if M_REPS >= 4:
        l2 = tl.load(sorted_ids_ptr + base_r + 32) < num_valid
        l3 = tl.load(sorted_ids_ptr + base_r + 48) < num_valid
        t2 = tl.load(sorted_ids_ptr + base_r + 32 + sub).to(tl.int64)
        t3 = tl.load(sorted_ids_ptr + base_r + 48 + sub).to(tl.int64)
        m2 = t2 < num_valid
        m3 = t3 < num_valid
        a2 = a_ptr + (t2[:, None] // top_k) * stride_am + offs_k[None, :]
        a3 = a_ptr + (t3[:, None] // top_k) * stride_am + offs_k[None, :]
        acc2 = tl.zeros((BM_SUB, BN), dtype=tl.float32)
        acc3 = tl.zeros((BM_SUB, BN), dtype=tl.float32)

    nan_acc = tl.zeros((BN, wk // 4), dtype=tl.int32)
    for tile in tl.range(K // BK):
        word = tl.load(b_ptrs)
        nan_acc |= fold_fp8_nan_words(word, BN, wk)
        sc = (tl.load(scale_ptrs + tile).to(tl.float32) * scale_mul)[None, :]
        wt = tl.trans(decode_fp8_e4m3_words(word, BN, BK, dtype))
        acc0 += (
            tl.dot(tl.load(a0, mask=m0[:, None], other=0.0), wt, allow_tf32=False) * sc
        )
        a0 += BK
        if M_REPS >= 2:
            if l1:
                acc1 += (
                    tl.dot(
                        tl.load(a1, mask=m1[:, None], other=0.0), wt, allow_tf32=False
                    )
                    * sc
                )
            a1 += BK
        if M_REPS >= 4:
            if l2:
                acc2 += (
                    tl.dot(
                        tl.load(a2, mask=m2[:, None], other=0.0), wt, allow_tf32=False
                    )
                    * sc
                )
            a2 += BK
            if l3:
                acc3 += (
                    tl.dot(
                        tl.load(a3, mask=m3[:, None], other=0.0), wt, allow_tf32=False
                    )
                    * sc
                )
            a3 += BK
        b_ptrs += wk

    has_nan = (tl.reduce_or(nan_acc, axis=1) & -0x7F7F7F80) != 0
    _store_mreuse_subtile(
        c_ptr,
        topk_weights_ptr,
        t0,
        m0,
        offs_n,
        acc0,
        has_nan,
        stride_cm,
        MUL_ROUTED_WEIGHT,
    )
    if M_REPS >= 2:
        if l1:
            _store_mreuse_subtile(
                c_ptr,
                topk_weights_ptr,
                t1,
                m1,
                offs_n,
                acc1,
                has_nan,
                stride_cm,
                MUL_ROUTED_WEIGHT,
            )
    if M_REPS >= 4:
        if l2:
            _store_mreuse_subtile(
                c_ptr,
                topk_weights_ptr,
                t2,
                m2,
                offs_n,
                acc2,
                has_nan,
                stride_cm,
                MUL_ROUTED_WEIGHT,
            )
        if l3:
            _store_mreuse_subtile(
                c_ptr,
                topk_weights_ptr,
                t3,
                m3,
                offs_n,
                acc3,
                has_nan,
                stride_cm,
                MUL_ROUTED_WEIGHT,
            )


def launch_fp8_gemv_down_par(
    activated,
    w2,
    s2,
    topk_ids,
    topk_weights,
    output,
    *,
    num_tokens,
    hidden_size,
    intermediate_size,
    top_k,
    group_size,
    mul_routed_weight,
    block_k,
):
    num_routes = num_tokens * top_k
    bn2 = (
        64 if hidden_size % 64 == 0 and num_routes * (hidden_size // 64) >= 256 else 32
    )
    sk2 = (
        2
        if num_routes * (hidden_size // bn2) <= 256
        and intermediate_size >= 4096
        and (intermediate_size // 128) % 2 == 0
        else 1
    )
    r2 = output.new_empty(
        (num_routes * sk2, hidden_size),
        dtype=torch.float32 if sk2 > 1 else output.dtype,
    )
    w2_i32 = w2.view(torch.int32)
    fp8_gemv_down_par_kernel[(num_routes, hidden_size // bn2, sk2)](
        activated,
        w2_i32,
        s2,
        topk_ids,
        topk_weights,
        r2,
        hidden_size,
        intermediate_size,
        w2_i32.stride(0),
        w2_i32.stride(1),
        s2.stride(0),
        s2.stride(1),
        bn2,
        block_k,
        group_size,
        mul_routed_weight,
        sk2,
        num_warps=4,
        num_stages=2,
        pipeline="basic",
    )
    rows_sum = top_k * sk2
    sum_routes_p2_kernel[(num_tokens, triton.cdiv(hidden_size, 256))](
        r2,
        output,
        hidden_size,
        output.stride(0),
        rows_sum,
        triton.next_power_of_2(rows_sum),
        256,
        num_warps=4,
    )


def launch_fp8_mreuse(
    activation,
    weight,
    scale,
    output,
    topk_weights,
    alignment,
    *,
    width,
    reduction,
    num_routes,
    top_k,
    mul_routed_weight,
    mreuse_cfg,
):
    m_reps, mr_stages, mr_scen = mreuse_cfg
    fp8_moe_mreuse_kernel[(alignment[1].numel() * (width // 64),)](
        activation,
        weight.view(torch.int32),
        output,
        scale,
        topk_weights,
        *alignment,
        width,
        reduction,
        num_routes,
        activation.stride(0),
        weight.stride(0) // 4,
        weight.stride(1) // 4,
        output.stride(-2),
        scale.stride(0),
        scale.stride(1),
        m_reps,
        64,
        128,
        top_k,
        mul_routed_weight,
        num_warps=4,
        num_stages=mr_stages,
        pipeline="cpasync",
        scenario=mr_scen,
    )


@triton.jit
def dequantize_fp8_kernel(
    weight_ptr,
    scale_ptr,
    out_ptr,
    N_TILE: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Dequantize a contiguous [E_chunk, N_TILE, K] E4M3FN slice to FP16/BF16."""
    expert = tl.program_id(axis=0).to(tl.int64)
    n_idx = tl.program_id(axis=1)
    k_idx = tl.program_id(axis=2)
    offs_n = n_idx * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    offs_k = k_idx * BLOCK_K + tl.arange(0, BLOCK_K)
    rows = expert * N_TILE + offs_n
    code = decode_fp8_e4m3(tl.load(weight_ptr + rows[:, None] * K + offs_k[None, :]))
    group = k_idx * BLOCK_K // GROUP_SIZE
    scale = (
        tl.load(scale_ptr + rows * (K // GROUP_SIZE) + group).to(tl.float32)
        * FP8_DECODE_SCALE
    )
    value = code.to(tl.float32) * scale[:, None]
    tl.store(
        out_ptr + rows[:, None] * K + offs_k[None, :],
        value.to(out_ptr.dtype.element_ty),
    )


def dequantize_fp8(weight_slice, scale_slice, group_size, output, block_rows=16):
    num_experts, tile_rows, reduction = weight_slice.shape
    block_k = 128
    grid = (num_experts, tile_rows // block_rows, reduction // block_k)
    dequantize_fp8_kernel[grid](
        weight_slice.view(torch.uint8),
        scale_slice,
        output,
        N_TILE=tile_rows,
        K=reduction,
        GROUP_SIZE=group_size,
        BLOCK_ROWS=block_rows,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return output
