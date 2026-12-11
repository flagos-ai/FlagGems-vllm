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

"""Asymmetric weight-stationary multi-M Hopper W4A16 MoE kernels.

Each CTA owns a non-power-of-2 super-block BM_MAIN + BM_TAIL (e.g. 32+16=48 or
64+16=80) belonging to one expert, loading and dequantizing every weight tile
once and skipping the tail sub-tile dynamically when count <= BM_MAIN.
"""

from __future__ import annotations

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.kernels import (
    _concat_k_wgmma,
    _dequant_w4_tile,
)


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_w4a16_gateup_silu_asym_kernel(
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
    BM_MAIN: tl.constexpr,
    BM_TAIL: tl.constexpr,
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
    USE_PDL: tl.constexpr,
):
    """Weight-stationary fused Gate/Up + SwiGLU for BM_MAIN + BM_TAIL super-blocks."""
    BM_SUP: tl.constexpr = BM_MAIN + BM_TAIL
    BLOCK_SIZE_K_PACK: tl.constexpr = BLOCK_SIZE_K // 8
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BM_SUP)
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
    if pid_m * BM_SUP >= num_tokens_post_padded:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    base_tid = pid_m * BM_SUP
    offs_tok0 = tl.load(
        sorted_token_ids_ptr + base_tid + tl.arange(0, BM_MAIN).to(tl.int64)
    ).to(tl.int64)
    mask0 = offs_tok0 < num_valid_tokens
    # Tokens inside each super-block are packed from offset 0, so checking slot
    # BM_MAIN alone determines whether the tail sub-tile has any valid routes.
    has_tail = (
        tl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(tl.int64)
        < num_valid_tokens
    )

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn_gate = offs_cn % N
    offs_bn_up = offs_bn_gate + N
    offs_bk = tl.arange(0, BLOCK_SIZE_K_PACK)
    offs_ak = tl.arange(0, BLOCK_SIZE_K)

    a_base0 = a_ptr + (offs_tok0[None, :] // top_k) * stride_am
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

    if not has_tail:
        acc_g0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
        acc_u0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
        for k in range(0, K // BLOCK_SIZE_K):
            klb = k * BLOCK_SIZE_K
            bg = tl.load(b_ptrs_gate)
            bu = tl.load(b_ptrs_up)
            a0 = tl.load(
                a_base0 + (klb + offs_ak[:, None]) * stride_ak,
                mask=mask0[None, :],
                other=0.0,
            )
            wg = _concat_k_wgmma(
                _dequant_w4_tile(
                    bg,
                    scale_base_gate,
                    k,
                    stride_bsg,
                    GROUP_SIZE_K,
                    BLOCK_SIZE_K,
                    IS_MXFP4,
                    IS_FP16,
                    FOLD_SCALE,
                    USE_U32_SCALE,
                ),
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
            )
            acc_g0 = tl.dot(wg, a0, acc=acc_g0)
            wu = _concat_k_wgmma(
                _dequant_w4_tile(
                    bu,
                    scale_base_up,
                    k,
                    stride_bsg,
                    GROUP_SIZE_K,
                    BLOCK_SIZE_K,
                    IS_MXFP4,
                    IS_FP16,
                    FOLD_SCALE,
                    USE_U32_SCALE,
                ),
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
            )
            acc_u0 = tl.dot(wu, a0, acc=acc_u0)
            b_ptrs_gate += BLOCK_SIZE_K_PACK * stride_bk
            b_ptrs_up += BLOCK_SIZE_K_PACK * stride_bk

        if APPLY_WEIGHT_BEFORE_SILU:
            mw0 = tl.load(topk_weights_ptr + offs_tok0, mask=mask0, other=0.0).to(
                tl.float32
            )
            acc_g0 = acc_g0 * mw0[None, :]
            acc_u0 = acc_u0 * mw0[None, :]
        acc0 = (acc_g0 * tl.sigmoid(acc_g0)) * acc_u0
        if APPLY_WEIGHT_AFTER_SILU:
            mw0 = tl.load(topk_weights_ptr + offs_tok0, mask=mask0, other=0.0).to(
                tl.float32
            )
            acc0 = acc0 * mw0[None, :]
        tl.store(
            c_ptr + stride_cm * offs_tok0[None, :] + stride_cn * offs_cn[:, None],
            acc0.to(compute_type),
            mask=mask0[None, :] & (offs_cn[:, None] < N),
        )
    else:
        offs_tok1 = tl.load(
            sorted_token_ids_ptr
            + base_tid
            + BM_MAIN
            + tl.arange(0, BM_TAIL).to(tl.int64)
        ).to(tl.int64)
        mask1 = offs_tok1 < num_valid_tokens
        a_base1 = a_ptr + (offs_tok1[None, :] // top_k) * stride_am

        acc_g0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
        acc_u0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
        acc_g1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)
        acc_u1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)
        for k in range(0, K // BLOCK_SIZE_K):
            klb = k * BLOCK_SIZE_K
            bg = tl.load(b_ptrs_gate)
            bu = tl.load(b_ptrs_up)
            a0 = tl.load(
                a_base0 + (klb + offs_ak[:, None]) * stride_ak,
                mask=mask0[None, :],
                other=0.0,
            )
            a1 = tl.load(
                a_base1 + (klb + offs_ak[:, None]) * stride_ak,
                mask=mask1[None, :],
                other=0.0,
            )
            wg = _concat_k_wgmma(
                _dequant_w4_tile(
                    bg,
                    scale_base_gate,
                    k,
                    stride_bsg,
                    GROUP_SIZE_K,
                    BLOCK_SIZE_K,
                    IS_MXFP4,
                    IS_FP16,
                    FOLD_SCALE,
                    USE_U32_SCALE,
                ),
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
            )
            acc_g0 = tl.dot(wg, a0, acc=acc_g0)
            acc_g1 = tl.dot(wg, a1, acc=acc_g1)
            wu = _concat_k_wgmma(
                _dequant_w4_tile(
                    bu,
                    scale_base_up,
                    k,
                    stride_bsg,
                    GROUP_SIZE_K,
                    BLOCK_SIZE_K,
                    IS_MXFP4,
                    IS_FP16,
                    FOLD_SCALE,
                    USE_U32_SCALE,
                ),
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
            )
            acc_u0 = tl.dot(wu, a0, acc=acc_u0)
            acc_u1 = tl.dot(wu, a1, acc=acc_u1)
            b_ptrs_gate += BLOCK_SIZE_K_PACK * stride_bk
            b_ptrs_up += BLOCK_SIZE_K_PACK * stride_bk

        if APPLY_WEIGHT_BEFORE_SILU:
            mw0 = tl.load(topk_weights_ptr + offs_tok0, mask=mask0, other=0.0).to(
                tl.float32
            )
            mw1 = tl.load(topk_weights_ptr + offs_tok1, mask=mask1, other=0.0).to(
                tl.float32
            )
            acc_g0 = acc_g0 * mw0[None, :]
            acc_u0 = acc_u0 * mw0[None, :]
            acc_g1 = acc_g1 * mw1[None, :]
            acc_u1 = acc_u1 * mw1[None, :]
        acc0 = (acc_g0 * tl.sigmoid(acc_g0)) * acc_u0
        acc1 = (acc_g1 * tl.sigmoid(acc_g1)) * acc_u1
        if APPLY_WEIGHT_AFTER_SILU:
            mw0 = tl.load(topk_weights_ptr + offs_tok0, mask=mask0, other=0.0).to(
                tl.float32
            )
            mw1 = tl.load(topk_weights_ptr + offs_tok1, mask=mask1, other=0.0).to(
                tl.float32
            )
            acc0 = acc0 * mw0[None, :]
            acc1 = acc1 * mw1[None, :]
        tl.store(
            c_ptr + stride_cm * offs_tok0[None, :] + stride_cn * offs_cn[:, None],
            acc0.to(compute_type),
            mask=mask0[None, :] & (offs_cn[:, None] < N),
        )
        tl.store(
            c_ptr + stride_cm * offs_tok1[None, :] + stride_cn * offs_cn[:, None],
            acc1.to(compute_type),
            mask=mask1[None, :] & (offs_cn[:, None] < N),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_w4a16_down_asym_kernel(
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
    BM_MAIN: tl.constexpr,
    BM_TAIL: tl.constexpr,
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
    """Weight-stationary Down GEMM for BM_MAIN + BM_TAIL super-blocks."""
    BM_SUP: tl.constexpr = BM_MAIN + BM_TAIL
    BLOCK_SIZE_K_PACK: tl.constexpr = BLOCK_SIZE_K // 8
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BM_SUP)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BM_SUP >= num_tokens_post_padded:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    base_tid = pid_m * BM_SUP
    offs_tok0 = tl.load(
        sorted_token_ids_ptr + base_tid + tl.arange(0, BM_MAIN).to(tl.int64)
    ).to(tl.int64)
    mask0 = offs_tok0 < num_valid_tokens
    has_tail = (
        tl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(tl.int64)
        < num_valid_tokens
    )

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn = offs_cn % N
    offs_bk = tl.arange(0, BLOCK_SIZE_K_PACK)
    offs_ak = tl.arange(0, BLOCK_SIZE_K)

    a_base0 = a_ptr + offs_tok0[None, :] * stride_am
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    scale_base = b_scale_ptr + off_experts * stride_bse + offs_bn * stride_bsn

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if not has_tail:
        acc0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
        for k in range(0, K // BLOCK_SIZE_K):
            klb = k * BLOCK_SIZE_K
            bp = tl.load(b_ptrs)
            a0 = tl.load(
                a_base0 + (klb + offs_ak[:, None]) * stride_ak,
                mask=mask0[None, :],
                other=0.0,
            )
            w = _concat_k_wgmma(
                _dequant_w4_tile(
                    bp,
                    scale_base,
                    k,
                    stride_bsg,
                    GROUP_SIZE_K,
                    BLOCK_SIZE_K,
                    IS_MXFP4,
                    IS_FP16,
                    FOLD_SCALE,
                    USE_U32_SCALE,
                ),
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
            )
            acc0 = tl.dot(w, a0, acc=acc0)
            b_ptrs += BLOCK_SIZE_K_PACK * stride_bk
        if MUL_ROUTED_WEIGHT:
            mw0 = tl.load(topk_weights_ptr + offs_tok0, mask=mask0, other=0.0).to(
                tl.float32
            )
            acc0 = acc0 * mw0[None, :]
        tl.store(
            c_ptr + stride_cm * offs_tok0[None, :] + stride_cn * offs_cn[:, None],
            acc0.to(compute_type),
            mask=mask0[None, :] & (offs_cn[:, None] < N),
        )
    else:
        offs_tok1 = tl.load(
            sorted_token_ids_ptr
            + base_tid
            + BM_MAIN
            + tl.arange(0, BM_TAIL).to(tl.int64)
        ).to(tl.int64)
        mask1 = offs_tok1 < num_valid_tokens
        a_base1 = a_ptr + offs_tok1[None, :] * stride_am

        acc0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)
        for k in range(0, K // BLOCK_SIZE_K):
            klb = k * BLOCK_SIZE_K
            bp = tl.load(b_ptrs)
            a0 = tl.load(
                a_base0 + (klb + offs_ak[:, None]) * stride_ak,
                mask=mask0[None, :],
                other=0.0,
            )
            a1 = tl.load(
                a_base1 + (klb + offs_ak[:, None]) * stride_ak,
                mask=mask1[None, :],
                other=0.0,
            )
            w = _concat_k_wgmma(
                _dequant_w4_tile(
                    bp,
                    scale_base,
                    k,
                    stride_bsg,
                    GROUP_SIZE_K,
                    BLOCK_SIZE_K,
                    IS_MXFP4,
                    IS_FP16,
                    FOLD_SCALE,
                    USE_U32_SCALE,
                ),
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
            )
            acc0 = tl.dot(w, a0, acc=acc0)
            acc1 = tl.dot(w, a1, acc=acc1)
            b_ptrs += BLOCK_SIZE_K_PACK * stride_bk
        if MUL_ROUTED_WEIGHT:
            mw0 = tl.load(topk_weights_ptr + offs_tok0, mask=mask0, other=0.0).to(
                tl.float32
            )
            mw1 = tl.load(topk_weights_ptr + offs_tok1, mask=mask1, other=0.0).to(
                tl.float32
            )
            acc0 = acc0 * mw0[None, :]
            acc1 = acc1 * mw1[None, :]
        tl.store(
            c_ptr + stride_cm * offs_tok0[None, :] + stride_cn * offs_cn[:, None],
            acc0.to(compute_type),
            mask=mask0[None, :] & (offs_cn[:, None] < N),
        )
        tl.store(
            c_ptr + stride_cm * offs_tok1[None, :] + stride_cn * offs_cn[:, None],
            acc1.to(compute_type),
            mask=mask1[None, :] & (offs_cn[:, None] < N),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
