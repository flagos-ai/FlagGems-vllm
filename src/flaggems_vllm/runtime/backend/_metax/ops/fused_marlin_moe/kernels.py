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

"""MetaX C550 Triton kernels for fused Marlin MoE."""

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._metax.ops.fused_marlin_moe.quant import (
    FP8_DECODE_SCALE,
    INT4_BF16_BIAS,
    INT4_FP16_BIAS,
    decode_fp8_e4m3,
    decode_fp8_e4m3_words,
    fold_fp8_nan_flags,
    fold_fp8_nan_words,
)
from flaggems_vllm.utils.marlin_moe_kernels import decode_uint4b8_words


@triton.jit
def chunk_sum_kernel(
    x_ptr,
    out_ptr,
    rows,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr = 16,
):
    """out[row, c] = sum of x[row, c * CHUNK : (c + 1) * CHUNK] in FP32."""
    row = tl.program_id(axis=0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(
        tl.int64
    )
    row_mask = row < rows
    chunk_idx = tl.program_id(axis=1)
    offs = chunk_idx * CHUNK + tl.arange(0, CHUNK)
    values = tl.load(
        x_ptr + row[:, None] * K + offs[None, :], mask=row_mask[:, None], other=0.0
    ).to(tl.float32)
    tl.store(
        out_ptr + row * (K // CHUNK) + chunk_idx,
        tl.sum(values, axis=1),
        mask=row_mask,
    )


@triton.jit
def tile_row_sum(activation, sum_ptrs, mask, PRESUM: tl.constexpr):
    """FP32 activation sums of one INT4 K tile."""
    if PRESUM:
        row_sum = tl.load(sum_ptrs, mask=mask, other=0.0)
    else:
        row_sum = tl.sum(activation.to(tl.float32), axis=1)
    return row_sum


@triton.jit
def scaled_partial(
    activation,
    row_sum,
    word,
    scale,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    compute_type: tl.constexpr,
    WEIGHT_BITS: tl.constexpr,
):
    """Scaled FP32 activation @ weight.T of one K tile; scale is FP32 [ROWS],
    row_sum the FP32 activation sums of the tile (INT4 only)."""
    if WEIGHT_BITS == 4:
        code = decode_uint4b8_words(word, ROWS, COLS, compute_type)
        partial = tl.dot(activation, tl.trans(code), allow_tf32=False)
        bias = INT4_BF16_BIAS if compute_type == tl.bfloat16 else INT4_FP16_BIAS
        partial = (partial - bias * row_sum[:, None]) * scale[None, :]
    else:
        code = decode_fp8_e4m3_words(word, ROWS, COLS, compute_type)
        partial = tl.dot(activation, tl.trans(code), allow_tf32=False)
        decode_scale = 1.0 if compute_type == tl.bfloat16 else FP8_DECODE_SCALE
        partial = partial * (scale * decode_scale)[None, :]
    return partial


@triton.jit
def gemv_partial(
    word,
    activation,
    act_bias,
    scale,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    compute_type: tl.constexpr,
    WEIGHT_BITS: tl.constexpr,
):
    """FP32 [ROWS] products of one K tile with FP32 activation [1, COLS]."""
    if WEIGHT_BITS == 4:
        code = decode_uint4b8_words(word, ROWS, COLS, compute_type)
        product = tl.sum(code.to(tl.float32) * activation, axis=1) - act_bias
    else:
        code = decode_fp8_e4m3_words(word, ROWS, COLS, tl.float16).to(tl.float32)
        product = tl.sum(code * activation, axis=1)
    return product * scale


@triton.jit
def moe_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    a_sum_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    nan_flag_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid_tokens,
    stride_am,
    stride_be,
    stride_bn,
    stride_cm,
    stride_bse,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    N_TILES: tl.constexpr,
    ALIGN_BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    WEIGHT_BITS: tl.constexpr,
    PRESUM: tl.constexpr,
    SORTED_ROW_GROUP: tl.constexpr = 0,
    GROUP_M: tl.constexpr = 1,
):
    """B is UINT4B8 or E4M3FN viewed as int32 words. Routes are padded per
    expert to ALIGN_BLOCK_M, a multiple of BLOCK_SIZE_M."""
    compute_type = a_ptr.dtype.element_ty
    pid = tl.program_id(axis=0)
    num_post_padded = tl.load(num_tokens_post_padded_ptr)
    if SORTED_ROW_GROUP:
        # Adjacent row blocks reuse the same expert's W2 columns.
        column_tiles: tl.constexpr = N // BLOCK_SIZE_N
        group = pid // (SORTED_ROW_GROUP * column_tiles)
        pid_m = group * SORTED_ROW_GROUP + pid % SORTED_ROW_GROUP
        pid_n = (pid // SORTED_ROW_GROUP) % column_tiles
    elif GROUP_M > 1:
        column_tiles: tl.constexpr = N // (BLOCK_SIZE_N * N_TILES)
        num_m = tl.cdiv(num_post_padded, BLOCK_SIZE_M)
        group = pid // (GROUP_M * column_tiles)
        first_m = group * GROUP_M
        if first_m >= num_m:
            return
        group_size_m = tl.minimum(num_m - first_m, GROUP_M)
        pid_in_group = pid % (GROUP_M * column_tiles)
        pid_n = pid_in_group // group_size_m
        if pid_n >= column_tiles:
            return
        pid_m = first_m + (pid_in_group % group_size_m)
    else:
        pid_m = pid // (N // (BLOCK_SIZE_N * N_TILES))
        pid_n = pid % (N // (BLOCK_SIZE_N * N_TILES))
    if pid_m * BLOCK_SIZE_M >= num_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    expert = tl.load(expert_ids_ptr + pid_m // (ALIGN_BLOCK_M // BLOCK_SIZE_M))
    expert = expert.to(tl.int64)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k) * stride_am + offs_k[None, :]
    if SORTED_ROW_GROUP:
        a_ptrs = (
            a_ptr
            + (offs_token_id // 64)[:, None] * (64 * K)
            + (offs_token_id % 64)[:, None] * BLOCK_SIZE_K
            + offs_k[None, :]
        )
        c_ptrs = c_ptr + offs_token_id[:, None] * stride_cm + tl.arange(0, BLOCK_SIZE_N)
    # PRESUM: a_sum_ptr holds [rows, K // BLOCK_SIZE_K] activation sums.
    a_sum_ptrs = a_sum_ptr + (offs_token // top_k) * (K // BLOCK_SIZE_K)
    words_k: tl.constexpr = BLOCK_SIZE_K * WEIGHT_BITS // 32
    nan_cols: tl.constexpr = words_k // 4 if words_k >= 4 else words_k
    # K-contiguous words load faster than a K-major tile.
    b_ptrs = b_ptr + expert * stride_be + tl.arange(0, words_k)[None, :]
    scale_ptrs = b_scale_ptr + expert * stride_bse
    if MUL_ROUTED_WEIGHT:
        if SORTED_ROW_GROUP:
            route = tl.load(topk_weights_ptr + offs_token_id)
        else:
            route = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
    num_k_tiles: tl.constexpr = K // BLOCK_SIZE_K
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    if N_TILES == 1:
        # Pointer-increment loop; measurably faster than the flat loop below.
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        b_ptrs += offs_n[:, None] * stride_bn
        if WEIGHT_BITS == 4 and BLOCK_SIZE_K == 256 and GROUP_SIZE == 128:
            # 32 int32 words (128B/row) achieve full HBM coalescing on C550,
            # then split in registers across two 128-element scale groups.
            scale_pair_ptrs = (
                scale_ptrs + offs_n[:, None] * stride_bsn + tl.arange(0, 2)[None, :]
            )
            sum_pair_ptrs = (
                a_sum_ptr
                + (offs_token[:, None] // top_k) * (K // 128)
                + tl.arange(0, 2)[None, :]
            )
            for tile in tl.range(num_k_tiles):
                act_all = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                word_all = tl.load(b_ptrs)
                scale0, scale1 = tl.split(
                    tl.load(scale_pair_ptrs + tile * 2).to(tl.float32)
                )
                act0, act1 = tl.split(
                    tl.permute(tl.reshape(act_all, (BLOCK_SIZE_M, 2, 128)), (0, 2, 1))
                )
                word0, word1 = tl.split(
                    tl.permute(tl.reshape(word_all, (BLOCK_SIZE_N, 2, 16)), (0, 2, 1))
                )
                if PRESUM:
                    row_sum0, row_sum1 = tl.split(
                        tl.load(
                            sum_pair_ptrs + tile * 2,
                            mask=token_mask[:, None],
                            other=0.0,
                        )
                    )
                else:
                    row_sum0 = tl.sum(act0.to(tl.float32), axis=1)
                    row_sum1 = tl.sum(act1.to(tl.float32), axis=1)
                accumulator += scaled_partial(
                    act0, row_sum0, word0, scale0, BLOCK_SIZE_N, 128, compute_type, 4
                )
                accumulator += scaled_partial(
                    act1, row_sum1, word1, scale1, BLOCK_SIZE_N, 128, compute_type, 4
                )
                a_ptrs += 256
                b_ptrs += 32
        else:
            scale_ptrs += offs_n * stride_bsn
            if WEIGHT_BITS == 8:
                nan_acc = tl.zeros((BLOCK_SIZE_N, nan_cols), dtype=tl.int32)
            for tile in tl.range(num_k_tiles):
                if SORTED_ROW_GROUP:
                    activation = tl.load(a_ptrs)
                else:
                    activation = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                scale = tl.load(scale_ptrs + tile * BLOCK_SIZE_K // GROUP_SIZE)
                word = tl.load(b_ptrs)
                if WEIGHT_BITS == 8:
                    nan_acc |= fold_fp8_nan_words(word, BLOCK_SIZE_N, words_k)
                row_sum = 0.0
                if WEIGHT_BITS == 4:
                    row_sum = tile_row_sum(
                        activation, a_sum_ptrs + tile, token_mask, PRESUM
                    )
                accumulator += scaled_partial(
                    activation,
                    row_sum,
                    word,
                    scale.to(tl.float32),
                    BLOCK_SIZE_N,
                    BLOCK_SIZE_K,
                    compute_type,
                    WEIGHT_BITS,
                )
                a_ptrs += BLOCK_SIZE_K * (64 if SORTED_ROW_GROUP else 1)
                b_ptrs += words_k
        if WEIGHT_BITS == 8:
            col_has_nan = (
                tl.sum(((nan_acc & -0x7F7F7F80) != 0).to(tl.int32), axis=1) != 0
            )
            accumulator = tl.where(col_has_nan[None, :], float("nan"), accumulator)
        if MUL_ROUTED_WEIGHT:
            accumulator = accumulator * route[:, None]
        if SORTED_ROW_GROUP:
            tl.store(c_ptrs + pid_n * BLOCK_SIZE_N, accumulator.to(compute_type))
            return
        tl.store(
            c_ptrs + pid_n * BLOCK_SIZE_N,
            accumulator.to(compute_type),
            mask=token_mask[:, None],
        )
        return
    if num_k_tiles == 2:
        # Short-K (e.g. K=256, BK=128): hoist both activation tiles out of
        # the N_TILES loop; FP8 records a single NaN flag for the cold fixup pass.
        act0 = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        act1 = tl.load(a_ptrs + BLOCK_SIZE_K, mask=token_mask[:, None], other=0.0)
        rs0 = 0.0
        rs1 = 0.0
        if WEIGHT_BITS == 4:
            rs0 = tile_row_sum(act0, a_sum_ptrs, token_mask, PRESUM)
            rs1 = tile_row_sum(act1, a_sum_ptrs + 1, token_mask, PRESUM)
        else:
            nan_any = tl.zeros((BLOCK_SIZE_N, nan_cols), dtype=tl.int32)
        group1: tl.constexpr = BLOCK_SIZE_K // GROUP_SIZE
        b_pair_base = b_ptr + expert * stride_be + tl.arange(0, 2 * words_k)[None, :]
        for n_tile in tl.range(N_TILES):
            offs_n = (pid_n * N_TILES + n_tile) * BLOCK_SIZE_N + tl.arange(
                0, BLOCK_SIZE_N
            )
            if WEIGHT_BITS == 4 and BLOCK_SIZE_K == 128 and GROUP_SIZE == 128:
                word_all = tl.load(b_pair_base + offs_n[:, None] * stride_bn)
                w0, w1 = tl.split(
                    tl.permute(
                        tl.reshape(word_all, (BLOCK_SIZE_N, 2, words_k)), (0, 2, 1)
                    )
                )
                sc0, sc1 = tl.split(
                    tl.load(
                        scale_ptrs
                        + offs_n[:, None] * stride_bsn
                        + tl.arange(0, 2)[None, :]
                    ).to(tl.float32)
                )
            else:
                w0 = tl.load(b_ptrs + offs_n[:, None] * stride_bn)
                sc0 = tl.load(scale_ptrs + offs_n * stride_bsn).to(tl.float32)
                w1 = tl.load(b_ptrs + offs_n[:, None] * stride_bn + words_k)
                sc1 = tl.load(scale_ptrs + offs_n * stride_bsn + group1).to(tl.float32)
            acc = scaled_partial(
                act0,
                rs0,
                w0,
                sc0,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                compute_type,
                WEIGHT_BITS,
            )
            acc += scaled_partial(
                act1,
                rs1,
                w1,
                sc1,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                compute_type,
                WEIGHT_BITS,
            )
            if WEIGHT_BITS == 8:
                raw_nan = ((w0 & 0x7F7F7F7F) + 0x01010101) | (
                    (w1 & 0x7F7F7F7F) + 0x01010101
                )
                nan_any |= fold_fp8_nan_flags(raw_nan, BLOCK_SIZE_N, words_k)
            result = acc * route[:, None] if MUL_ROUTED_WEIGHT else acc
            n_start = (pid_n * N_TILES + n_tile) * BLOCK_SIZE_N
            tl.store(
                c_ptrs + n_start, result.to(compute_type), mask=token_mask[:, None]
            )
        if WEIGHT_BITS == 8:
            if tl.sum(((nan_any & -0x7F7F7F80) != 0).to(tl.int32)) != 0:
                tl.atomic_or(nan_flag_ptr, 1, sem="relaxed", scope="gpu")
        return
    if WEIGHT_BITS == 8:
        nan_any = tl.zeros((BLOCK_SIZE_N, nan_cols), dtype=tl.int32)
    for step in tl.range(N_TILES * num_k_tiles):
        n_tile = step // num_k_tiles
        tile = step % num_k_tiles
        offs_n = (pid_n * N_TILES + n_tile) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        activation = tl.load(
            a_ptrs + tile * BLOCK_SIZE_K, mask=token_mask[:, None], other=0.0
        )
        word = tl.load(b_ptrs + offs_n[:, None] * stride_bn + tile * words_k)
        if WEIGHT_BITS == 8:
            nan_any |= fold_fp8_nan_words(word, BLOCK_SIZE_N, words_k)
        group = tile * BLOCK_SIZE_K // GROUP_SIZE
        scale = tl.load(scale_ptrs + offs_n * stride_bsn + group).to(tl.float32)
        row_sum = 0.0
        if WEIGHT_BITS == 4:
            row_sum = tile_row_sum(activation, a_sum_ptrs + tile, token_mask, PRESUM)
        partial = scaled_partial(
            activation,
            row_sum,
            word,
            scale,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            compute_type,
            WEIGHT_BITS,
        )
        accumulator = tl.where(tile == 0, partial, accumulator + partial)
        if tile == num_k_tiles - 1:
            result = accumulator
            if MUL_ROUTED_WEIGHT:
                result = result * route[:, None]
            n_start = (pid_n * N_TILES + n_tile) * BLOCK_SIZE_N
            tl.store(
                c_ptrs + n_start, result.to(compute_type), mask=token_mask[:, None]
            )
    if WEIGHT_BITS == 8:
        if tl.sum(((nan_any & -0x7F7F7F80) != 0).to(tl.int32)) != 0:
            tl.atomic_or(nan_flag_ptr, 1, sem="relaxed", scope="gpu")


@triton.jit
def fp8_nan_fixup_kernel(
    b_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    nan_flag_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid_tokens,
    num_programs,
    stride_be,
    stride_bn,
    stride_cm,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    N_TILES: tl.constexpr,
    ALIGN_BLOCK_M: tl.constexpr,
):
    """Cold single-CTA pass for N_TILES > 1 FP8: returns immediately unless any
    weight byte was 0x7f or 0xff, then propagates NaN to affected output columns."""
    if tl.load(nan_flag_ptr) == 0:
        return
    words_k: tl.constexpr = BLOCK_SIZE_K // 4
    num_k_tiles: tl.constexpr = K // BLOCK_SIZE_K
    num_pid_n: tl.constexpr = N // (BLOCK_SIZE_N * N_TILES)
    num_post_padded = tl.load(num_tokens_post_padded_ptr)
    nan_val = tl.full(
        (BLOCK_SIZE_M, BLOCK_SIZE_N), float("nan"), dtype=c_ptr.dtype.element_ty
    )
    for pid in tl.range(num_programs):
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
        if pid_m * BLOCK_SIZE_M < num_post_padded:
            offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(
                tl.int64
            )
            offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
            token_mask = offs_token < num_valid_tokens
            expert = tl.load(
                expert_ids_ptr + pid_m // (ALIGN_BLOCK_M // BLOCK_SIZE_M)
            ).to(tl.int64)
            b_base = b_ptr + expert * stride_be + tl.arange(0, words_k)[None, :]
            c_base = (
                c_ptr + stride_cm * offs_token[:, None] + tl.arange(0, BLOCK_SIZE_N)
            )
            for n_tile in tl.range(N_TILES):
                offs_n = (pid_n * N_TILES + n_tile) * BLOCK_SIZE_N + tl.arange(
                    0, BLOCK_SIZE_N
                )
                tile_nan = tl.zeros((BLOCK_SIZE_N, words_k), dtype=tl.int32)
                for tile in tl.range(num_k_tiles):
                    word = tl.load(
                        b_base + offs_n[:, None] * stride_bn + tile * words_k
                    )
                    tile_nan |= (word & 0x7F7F7F7F) + 0x01010101
                col_nan = (
                    tl.sum(((tile_nan & -0x7F7F7F80) != 0).to(tl.int32), axis=1) != 0
                )
                tl.store(
                    c_base + (pid_n * N_TILES + n_tile) * BLOCK_SIZE_N,
                    nan_val,
                    mask=token_mask[:, None] & col_nan[None, :],
                )
    tl.store(nan_flag_ptr, 0)


@triton.jit
def moe_gemv_kernel(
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
    top_k: tl.constexpr,
    FIRST: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    WEIGHT_BITS: tl.constexpr,
    SPLIT_K: tl.constexpr = 1,
):
    """FIRST: SiLU(gate) * up of one route. Otherwise the sum of one token's
    top-k down projections, which replaces moe_sum. Both INT4 and FP8 weights
    are loaded as int32 words."""
    compute_type = a_ptr.dtype.element_ty
    row = tl.program_id(axis=0).to(tl.int64)
    offs_n = tl.program_id(axis=1) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    w_step: tl.constexpr = BLOCK_SIZE_K * WEIGHT_BITS // 32
    nan_cols: tl.constexpr = w_step // 4 if w_step >= 4 else w_step
    total = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    if WEIGHT_BITS == 8:
        nan_acc = tl.zeros((BLOCK_SIZE_N, nan_cols), dtype=tl.int32)
    for slot in tl.static_range(1 if FIRST else top_k):
        route = row if FIRST else row * top_k + slot
        expert = tl.load(topk_ids_ptr + route).to(tl.int64)
        w_ptrs = w_ptr + expert * stride_we + offs_n[:, None] * stride_wn
        w_ptrs += tl.arange(0, w_step)[None, :]
        scale_ptrs = scale_ptr + expert * stride_se + offs_n * stride_sn
        a_ptrs = a_ptr + (row // top_k if FIRST else route) * K + offs_k
        acc = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
        up = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
        if SPLIT_K > 1:
            split = tl.program_id(2)
            first_k = split * (K // SPLIT_K)
            a_ptrs += first_k
            w_ptrs += first_k * WEIGHT_BITS // 32
            scale_ptrs += first_k // GROUP_SIZE
        int4_bias = INT4_BF16_BIAS if compute_type == tl.bfloat16 else INT4_FP16_BIAS
        for tile in tl.range(K // (SPLIT_K * BLOCK_SIZE_K)):
            group = tile * BLOCK_SIZE_K // GROUP_SIZE
            a = tl.load(a_ptrs).to(tl.float32)[None, :]
            act_bias = int4_bias * tl.sum(a, axis=1) if WEIGHT_BITS == 4 else 0.0
            scale = tl.load(scale_ptrs + group).to(tl.float32)
            word = tl.load(w_ptrs)
            if WEIGHT_BITS == 8:
                nan_acc |= fold_fp8_nan_words(word, BLOCK_SIZE_N, w_step)
            acc += gemv_partial(
                word,
                a,
                act_bias,
                scale,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                compute_type,
                WEIGHT_BITS,
            )
            if FIRST:
                scale_up = tl.load(scale_ptrs + N * stride_sn + group).to(tl.float32)
                word_up = tl.load(w_ptrs + N * stride_wn)
                if WEIGHT_BITS == 8:
                    nan_acc |= fold_fp8_nan_words(word_up, BLOCK_SIZE_N, w_step)
                up += gemv_partial(
                    word_up,
                    a,
                    act_bias,
                    scale_up,
                    BLOCK_SIZE_N,
                    BLOCK_SIZE_K,
                    compute_type,
                    WEIGHT_BITS,
                )
            a_ptrs += BLOCK_SIZE_K
            w_ptrs += w_step
        if WEIGHT_BITS == 8:
            acc *= FP8_DECODE_SCALE
            up *= FP8_DECODE_SCALE
        if SPLIT_K > 1:
            base = out_ptr + (row * SPLIT_K + split) * (2 * N) + offs_n
            if WEIGHT_BITS == 8:
                has_nan = (
                    tl.sum(((nan_acc & -0x7F7F7F80) != 0).to(tl.int32), axis=1) != 0
                )
                tl.store(base, tl.where(has_nan, float("nan"), acc))
            else:
                tl.store(base, acc)
            tl.store(base + N, up)
            return
        if MUL_ROUTED_WEIGHT:
            route_weight = tl.load(topk_weights_ptr + route).to(tl.float32)
            acc *= route_weight
            up *= route_weight
        # Round like the routed buffers of the GEMM path.
        if FIRST:
            gate = acc.to(compute_type).to(tl.float32)
            up = up.to(compute_type).to(tl.float32)
            total = gate / (1.0 + tl.exp(-gate)) * up
        else:
            total += acc.to(compute_type).to(tl.float32)
    if WEIGHT_BITS == 8:
        has_nan = tl.sum(((nan_acc & -0x7F7F7F80) != 0).to(tl.int32), axis=1) != 0
        total = tl.where(has_nan, float("nan"), total)
    tl.store(out_ptr + row * N + offs_n, total.to(compute_type))


@triton.jit
def combine_fp8_gemv_gate_up(
    partial_ptr,
    weights_ptr,
    out_ptr,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.arange(0, SPLIT_K)
    base = partial_ptr + (row * SPLIT_K + split[:, None]) * (2 * N) + col[None, :]
    gate = tl.sum(tl.load(base), axis=0)
    up = tl.sum(tl.load(base + N), axis=0)
    if MUL_ROUTED_WEIGHT:
        route = tl.load(weights_ptr + row)
        gate *= route
        up *= route
    dtype: tl.constexpr = out_ptr.dtype.element_ty
    gate = gate.to(dtype).to(tl.float32)
    up = up.to(dtype).to(tl.float32)
    tl.store(out_ptr + row * N + col, gate / (1.0 + tl.exp(-gate)) * up)


@triton.jit
def pack_fp8_gate_up_kernel(
    weight_ptr,
    scale_ptr,
    out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    FUSE_SORTED: tl.constexpr = False,
    PACK_WORDS: tl.constexpr = False,
    SRC_N: tl.constexpr = 0,
):
    """Decode a live expert slice into contiguous GEMM tiles."""
    pid = tl.program_id(0)
    expert = tl.program_id(1).to(tl.int64)
    n = (pid // (K // COLS)) * ROWS + tl.arange(0, ROWS)
    k_start = (pid % (K // COLS)) * COLS
    k = k_start + tl.arange(0, COLS)
    source_n = n
    if PACK_WORDS and FUSE_SORTED:
        # Traverse the packed destination in order and read its gate/up partner.
        half: tl.constexpr = TILE_N // 2
        source_n = n // TILE_N * half + n % half + (n % TILE_N // half) * (N // 2)
    src_stride_n: tl.constexpr = SRC_N if SRC_N > 0 else N
    row = expert * src_stride_n + source_n
    scale = tl.load(scale_ptr + row * (K // GROUP_SIZE) + k_start // GROUP_SIZE)
    raw = tl.load(weight_ptr + row[:, None] * K + k[None, :])
    if PACK_WORDS:
        # E4M3FN has 128 magnitude codes. Decode this constant vector once
        # per program, then use its entries for every row of the weight tile.
        index = tl.arange(0, 128)
        normal = ((index << 20) + 0x3C000000).to(tl.float32, bitcast=True)
        table = tl.where(index < 8, index.to(tl.float32) * (2.0**-9), normal)
        table = tl.where(index == 127, float("nan"), table)
        magnitude = tl.reshape((raw & 127).to(tl.int32), (ROWS * COLS,))
        decoded = tl.reshape(tl.gather(table, magnitude, axis=0), (ROWS, COLS))

        scale32 = scale.to(tl.float32)
        scale_hi = (scale32.to(tl.uint32, bitcast=True) >> 16).to(tl.uint16)
        sign = ((raw.to(tl.uint16) << 8) ^ scale_hi[:, None]) & 0x8000
        scale_mag = tl.where(scale32 != scale32, float("nan"), tl.abs(scale32))
        bits = (decoded * scale_mag[:, None]).to(tl.uint32, bitcast=True)
        rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).to(tl.uint16)
        values = (rounded | sign).to(tl.bfloat16, bitcast=True)
    else:
        code = decode_fp8_e4m3(raw)
        values = (
            code.to(tl.float32) * (scale.to(tl.float32) * FP8_DECODE_SCALE)[:, None]
        )
    tile = (n // TILE_N)[:, None] * (K // TILE_K) + (k // TILE_K)[None, :]
    within = (n % TILE_N)[:, None] * TILE_K + (k % TILE_K)[None, :]
    tl.store(out_ptr + expert * N * K + tile * TILE_N * TILE_K + within, values)


@triton.jit
def dense_fp8_gate_up_tile(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    pid_m,
    pid_n,
    K: tl.constexpr,
    num_valid_tokens,
    stride_am,
    stride_be,
    stride_cm,
    e_start,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    top_k: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    FUSE_SORTED: tl.constexpr = False,
):
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    local_e = expert - e_start
    offs_token = tl.load(
        sorted_token_ids_ptr
        + pid_m * BLOCK_SIZE_M
        + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    ).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k) * stride_am + offs_k[None, :]
    b_ptrs = (
        b_ptr
        + local_e * stride_be
        + pid_n * BLOCK_SIZE_N * K
        + tl.arange(0, BLOCK_SIZE_N)[:, None] * BLOCK_SIZE_K
        + offs_k[None, :]
    )
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in tl.range(K // BLOCK_SIZE_K):
        act = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        weight = tl.load(b_ptrs)
        acc = tl.dot(act, tl.trans(weight), acc, allow_tf32=False)
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_N * BLOCK_SIZE_K
    if MUL_ROUTED_WEIGHT:
        route = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        acc *= route[:, None]
    if FUSE_SORTED:
        half: tl.constexpr = BLOCK_SIZE_N // 2
        pair = tl.permute(tl.reshape(acc, (BLOCK_SIZE_M, 2, half)), (0, 2, 1))
        gate, up = tl.split(pair)
        gate = gate.to(a_ptr.dtype.element_ty).to(tl.float32)
        up = up.to(a_ptr.dtype.element_ty).to(tl.float32)
        activated = tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up
        row = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        # W2 consumes contiguous tiles of 64 routes by 64 input channels.
        offset = (
            (row // 64)[:, None] * (64 * stride_cm)
            + pid_n * (64 * half)
            + (row % 64)[:, None] * half
            + tl.arange(0, half)[None, :]
        )
        tl.store(c_ptr + offset, activated)
        return
    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, acc.to(a_ptr.dtype.element_ty), mask=token_mask[:, None])


@triton.jit
def dense_fp8_gate_up_chunk_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    expert_offsets_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid_tokens,
    stride_am,
    stride_be,
    stride_cm,
    e_start,
    e_end,
    START_TILE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    top_k: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    FUSE_SORTED: tl.constexpr = False,
    ROW_GROUP: tl.constexpr = 1,
):
    """Dense BF16/FP16 gate/up GEMM for an expert slice [e_start, e_end)."""
    first = tl.load(expert_offsets_ptr + e_start) // BLOCK_SIZE_M
    end = tl.load(expert_offsets_ptr + e_end) // BLOCK_SIZE_M
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    tile = START_TILE + tl.program_id(0)
    if ROW_GROUP > 1:
        group_start = tile // (ROW_GROUP * num_pid_n) * ROW_GROUP
        row_tile = group_start + tile % ROW_GROUP
        col_tile = tile // ROW_GROUP % num_pid_n
        tile = row_tile * num_pid_n + col_tile
    limit = (end - first) * num_pid_n
    if tile >= limit:
        return
    if START_TILE == 0:
        dense_fp8_gate_up_tile(
            a_ptr,
            b_ptr,
            c_ptr,
            topk_weights_ptr,
            sorted_token_ids_ptr,
            expert_ids_ptr,
            first + tile // num_pid_n,
            tile % num_pid_n,
            K,
            num_valid_tokens,
            stride_am,
            stride_be,
            stride_cm,
            e_start,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            top_k,
            MUL_ROUTED_WEIGHT,
            FUSE_SORTED,
        )
    else:
        while tile < limit:
            dense_fp8_gate_up_tile(
                a_ptr,
                b_ptr,
                c_ptr,
                topk_weights_ptr,
                sorted_token_ids_ptr,
                expert_ids_ptr,
                first + tile // num_pid_n,
                tile % num_pid_n,
                K,
                num_valid_tokens,
                stride_am,
                stride_be,
                stride_cm,
                e_start,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                top_k,
                MUL_ROUTED_WEIGHT,
                FUSE_SORTED,
            )
            tile += tl.num_programs(0)


@triton.jit
def packed_sorted_down_tile(
    activated,
    weight,
    routed,
    sorted_weights,
    experts,
    pid_m,
    pid_n,
    e_start,
    WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    expert = tl.load(experts + pid_m).to(tl.int64) - e_start
    row = pid_m * BM + tl.arange(0, BM)
    col = pid_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = (
        activated
        + (row // 64)[:, None] * (64 * K)
        + (row % 64)[:, None] * BK
        + k[None, :]
    )
    b = (
        weight
        + expert * (HIDDEN * K)
        + pid_n * (BN * K)
        + tl.arange(0, BN)[:, None] * BK
        + k[None, :]
    )
    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in tl.range(K // BK):
        acc = tl.dot(tl.load(a), tl.trans(tl.load(b)), acc)
        a += 64 * BK
        b += BN * BK
    if MUL_ROUTED_WEIGHT:
        acc *= tl.load(sorted_weights + row)[:, None]
    tl.store(routed + row[:, None] * WIDTH + col[None, :], acc)


@triton.jit
def packed_sorted_down_kernel(
    activated,
    weight,
    routed,
    sorted_weights,
    experts,
    total,
    WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    CHUNKED: tl.constexpr = False,
    e_start=0,
    e_end=0,
):
    """Multiply sorted 64x64 activation panels by packed BF16 expert weights."""
    num_pid_n: tl.constexpr = WIDTH // BN
    tile = tl.program_id(0)
    if not CHUNKED:
        pid_m = tile // num_pid_n
        if pid_m * BM >= tl.load(total):
            return
        packed_sorted_down_tile(
            activated,
            weight,
            routed,
            sorted_weights,
            experts,
            pid_m,
            tile % num_pid_n,
            0,
            WIDTH,
            HIDDEN,
            K,
            BM,
            BN,
            BK,
            MUL_ROUTED_WEIGHT,
        )
        return
    first = tl.load(total + e_start) // BM
    end = tl.load(total + e_end) // BM
    limit = (end - first) * num_pid_n
    while tile < limit:
        packed_sorted_down_tile(
            activated,
            weight,
            routed,
            sorted_weights,
            experts,
            first + tile // num_pid_n,
            tile % num_pid_n,
            e_start,
            WIDTH,
            HIDDEN,
            K,
            BM,
            BN,
            BK,
            MUL_ROUTED_WEIGHT,
        )
        tile += tl.num_programs(0)


@triton.jit
def index_sorted_routes_kernel(
    ids,
    total,
    inverse,
    weights,
    sorted_weights,
    num_routes,
    BLOCK_SIZE: tl.constexpr,
):
    pos = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = pos < tl.load(total)
    route = tl.load(ids + pos, mask=valid, other=num_routes)
    tl.store(inverse + route, pos, mask=route < num_routes)
    weight = tl.load(weights + route, mask=route < num_routes, other=0.0)
    tl.store(sorted_weights + pos, weight, mask=valid)


@triton.jit
def strided_sum_routes_kernel(
    routed_ptr,
    output_ptr,
    width: tl.constexpr,
    output_stride_m,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    inverse=None,
):
    token_idx = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < width
    base = routed_ptr + token_idx * TOPK * width + offs
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for slot in tl.static_range(0, TOPK):
        if inverse is None:
            src = base + slot * width
        else:
            row = tl.load(inverse + token_idx * TOPK + slot)
            src = routed_ptr + row * width + offs
        acc += tl.load(src, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        output_ptr + token_idx * output_stride_m + offs,
        acc.to(output_ptr.dtype.element_ty),
        mask=mask,
    )
