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

"""Asymmetric weight-stationary multi-M super-block kernels for Hopper W8A16 FP8 MoE."""

from __future__ import annotations

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.fp8_kernels import (
    _dequant_fp8_tile,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.kernels import (
    _concat_k64,
)


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_fp8_gateup_silu_asym_kernel(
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
    BM_MAIN: tl.constexpr,
    BM_TAIL: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    EVICT_W: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Weight-stationary fused FP8 Gate/Up + SwiGLU writing sorted-order inter.

    Hoists `has_tail` outside the K-loop so Triton software-pipelines both branches.
    """
    BM_SUP: tl.constexpr = BM_MAIN + BM_TAIL
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    ev: tl.constexpr = "evict_first" if EVICT_W else ""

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
    tids_0 = base_tid + tl.arange(0, BM_MAIN).to(tl.int64)
    offs_tok_0 = tl.load(sorted_token_ids_ptr + tids_0).to(tl.int64)
    mask_0 = offs_tok_0 < num_valid_tokens
    has_tail = (
        tl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(tl.int64)
        < num_valid_tokens
    )

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn_gate = offs_cn % N
    offs_bn_up = offs_bn_gate + N
    offs_bk = tl.arange(0, 16)
    offs_ak = tl.arange(0, 64)

    a_base_0 = a_ptr + (offs_tok_0[None, :] // top_k) * stride_am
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

    acc_g0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
    acc_u0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
    n_mask = offs_cn[:, None] < N

    if has_tail:
        tids_1 = base_tid + BM_MAIN + tl.arange(0, BM_TAIL).to(tl.int64)
        offs_tok_1 = tl.load(sorted_token_ids_ptr + tids_1).to(tl.int64)
        mask_1 = offs_tok_1 < num_valid_tokens
        a_base_1 = a_ptr + (offs_tok_1[None, :] // top_k) * stride_am
        acc_g1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)
        acc_u1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)

        for k in range(0, K // 64):
            wg = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs_gate, eviction_policy=ev),
                    scale_base_gate,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            wu = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs_up, eviction_policy=ev),
                    scale_base_up,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.load(
                a_base_0 + (k * 64 + offs_ak[:, None]) * stride_ak,
                mask=mask_0[None, :],
                other=0.0,
            )
            a1 = tl.load(
                a_base_1 + (k * 64 + offs_ak[:, None]) * stride_ak,
                mask=mask_1[None, :],
                other=0.0,
            )
            acc_g0 = tl.dot(wg, a0, acc=acc_g0)
            acc_u0 = tl.dot(wu, a0, acc=acc_u0)
            acc_g1 = tl.dot(wg, a1, acc=acc_g1)
            acc_u1 = tl.dot(wu, a1, acc=acc_u1)
            b_ptrs_gate += 16 * stride_bk
            b_ptrs_up += 16 * stride_bk

        out1 = tl.where(
            mask_1[None, :], (acc_g1 * tl.sigmoid(acc_g1)) * acc_u1, 0.0
        ).to(compute_type)
        tl.store(
            c_ptr + stride_cm * tids_1[None, :] + stride_cn * offs_cn[:, None],
            out1,
            mask=n_mask,
        )
    else:
        for k in range(0, K // 64):
            wg = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs_gate, eviction_policy=ev),
                    scale_base_gate,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            wu = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs_up, eviction_policy=ev),
                    scale_base_up,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.load(
                a_base_0 + (k * 64 + offs_ak[:, None]) * stride_ak,
                mask=mask_0[None, :],
                other=0.0,
            )
            acc_g0 = tl.dot(wg, a0, acc=acc_g0)
            acc_u0 = tl.dot(wu, a0, acc=acc_u0)
            b_ptrs_gate += 16 * stride_bk
            b_ptrs_up += 16 * stride_bk

    out0 = tl.where(mask_0[None, :], (acc_g0 * tl.sigmoid(acc_g0)) * acc_u0, 0.0).to(
        compute_type
    )
    tl.store(
        c_ptr + stride_cm * tids_0[None, :] + stride_cn * offs_cn[:, None],
        out0,
        mask=n_mask,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_fp8_gateup_silu_tma_asym_kernel(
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
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BM_MAIN: tl.constexpr,
    BM_TAIL: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
):
    """TMA 2D weight-stationary fused FP8 Gate/Up + SwiGLU over pre-gathered A."""
    BM_SUP: tl.constexpr = BM_MAIN + BM_TAIL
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

    if pid_m * BM_SUP >= tl.load(num_tokens_post_padded_ptr):
        return
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0:
        return

    base_tid = pid_m * BM_SUP
    tids_0 = base_tid + tl.arange(0, BM_MAIN).to(tl.int64)
    offs_tok_0 = tl.load(sorted_token_ids_ptr + tids_0).to(tl.int64)
    mask_0 = offs_tok_0 < num_valid_tokens
    has_tail = (
        tl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(tl.int64)
        < num_valid_tokens
    )

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn_gate = offs_cn % N
    offs_bn_up = offs_bn_gate + N
    offs_bk = tl.arange(0, 16)

    a_desc = tl.make_tensor_descriptor(
        a_ptr, shape=[EM, K], strides=[K, 1], block_shape=[BM_MAIN, 64]
    )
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

    acc_g0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
    acc_u0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
    n_mask = offs_cn[:, None] < N

    if has_tail:
        a1_desc = tl.make_tensor_descriptor(
            a_ptr, shape=[EM, K], strides=[K, 1], block_shape=[BM_TAIL, 64]
        )
        tids_1 = base_tid + BM_MAIN + tl.arange(0, BM_TAIL).to(tl.int64)
        offs_tok_1 = tl.load(sorted_token_ids_ptr + tids_1).to(tl.int64)
        mask_1 = offs_tok_1 < num_valid_tokens
        acc_g1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)
        acc_u1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)

        for k in range(0, K // 64):
            wg = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs_gate),
                    scale_base_gate,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            wu = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs_up),
                    scale_base_up,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.trans(a_desc.load([base_tid, k * 64]))
            a1 = tl.trans(a1_desc.load([base_tid + BM_MAIN, k * 64]))
            acc_g0 = tl.dot(wg, a0, acc=acc_g0)
            acc_u0 = tl.dot(wu, a0, acc=acc_u0)
            acc_g1 = tl.dot(wg, a1, acc=acc_g1)
            acc_u1 = tl.dot(wu, a1, acc=acc_u1)
            b_ptrs_gate += 16 * stride_bk
            b_ptrs_up += 16 * stride_bk

        out1 = tl.where(
            mask_1[None, :], (acc_g1 * tl.sigmoid(acc_g1)) * acc_u1, 0.0
        ).to(compute_type)
        tl.store(
            c_ptr + stride_cm * tids_1[None, :] + offs_cn[:, None],
            out1,
            mask=n_mask,
        )
    else:
        for k in range(0, K // 64):
            wg = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs_gate),
                    scale_base_gate,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            wu = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs_up),
                    scale_base_up,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.trans(a_desc.load([base_tid, k * 64]))
            acc_g0 = tl.dot(wg, a0, acc=acc_g0)
            acc_u0 = tl.dot(wu, a0, acc=acc_u0)
            b_ptrs_gate += 16 * stride_bk
            b_ptrs_up += 16 * stride_bk

    out0 = tl.where(mask_0[None, :], (acc_g0 * tl.sigmoid(acc_g0)) * acc_u0, 0.0).to(
        compute_type
    )
    tl.store(
        c_ptr + stride_cm * tids_0[None, :] + offs_cn[:, None],
        out0,
        mask=n_mask,
    )


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_fp8_gateup_unfused_tma_asym_kernel(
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
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BM_MAIN: tl.constexpr,
    BM_TAIL: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
):
    """TMA 2D weight-stationary unfused FP8 Gate/Up GEMM (e.g. 256+64 m64n256k16)."""
    BM_SUP: tl.constexpr = BM_MAIN + BM_TAIL
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BM_SUP)
    num_pid_n = tl.cdiv(N2, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    if pid_m * BM_SUP >= tl.load(num_tokens_post_padded_ptr):
        return
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0:
        return

    base_tid = pid_m * BM_SUP
    tids_0 = base_tid + tl.arange(0, BM_MAIN).to(tl.int64)
    has_tail = (
        tl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(tl.int64)
        < num_valid_tokens
    )

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn = offs_cn % N2
    offs_bk = tl.arange(0, 16)

    a_desc = tl.make_tensor_descriptor(
        a_ptr, shape=[EM, K], strides=[K, 1], block_shape=[BM_MAIN, 64]
    )
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    scale_base = s_ptr + off_experts * stride_bse + offs_bn * stride_bsn

    acc0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
    n_mask = offs_cn[:, None] < N2

    if has_tail:
        a1_desc = tl.make_tensor_descriptor(
            a_ptr, shape=[EM, K], strides=[K, 1], block_shape=[BM_TAIL, 64]
        )
        tids_1 = base_tid + BM_MAIN + tl.arange(0, BM_TAIL).to(tl.int64)
        acc1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)

        for k in range(0, K // 64):
            w = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs), scale_base, k, stride_bsg, IS_FP16, FOLD_SCALE
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.trans(a_desc.load([base_tid, k * 64]))
            a1 = tl.trans(a1_desc.load([base_tid + BM_MAIN, k * 64]))
            acc0 = tl.dot(w, a0, acc=acc0)
            acc1 = tl.dot(w, a1, acc=acc1)
            b_ptrs += 16 * stride_bk

        tl.store(
            c_ptr + stride_cm * tids_1[None, :] + offs_cn[:, None],
            acc1.to(compute_type),
            mask=n_mask,
        )
    else:
        for k in range(0, K // 64):
            w = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs), scale_base, k, stride_bsg, IS_FP16, FOLD_SCALE
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.trans(a_desc.load([base_tid, k * 64]))
            acc0 = tl.dot(w, a0, acc=acc0)
            b_ptrs += 16 * stride_bk

    tl.store(
        c_ptr + stride_cm * tids_0[None, :] + offs_cn[:, None],
        acc0.to(compute_type),
        mask=n_mask,
    )


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_fp8_down_asym_kernel(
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
    BM_MAIN: tl.constexpr,
    BM_TAIL: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    EVICT_W: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Weight-stationary FP8 Down GEMM reading contiguous sorted-order inter."""
    BM_SUP: tl.constexpr = BM_MAIN + BM_TAIL
    compute_type: tl.constexpr = tl.float16 if IS_FP16 else tl.bfloat16
    ev: tl.constexpr = "evict_first" if EVICT_W else ""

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
    tids_0 = base_tid + tl.arange(0, BM_MAIN).to(tl.int64)
    has_tail = (
        tl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(tl.int64)
        < num_valid_tokens
    )

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn = offs_cn % N
    offs_bk = tl.arange(0, 16)
    offs_ak = tl.arange(0, 64)

    a_base_0 = a_ptr + tids_0[None, :] * stride_am
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    scale_base = s_ptr + off_experts * stride_bse + offs_bn * stride_bsn

    acc0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
    n_mask = offs_cn[:, None] < N

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if has_tail:
        tids_1 = base_tid + BM_MAIN + tl.arange(0, BM_TAIL).to(tl.int64)
        a_base_1 = a_ptr + tids_1[None, :] * stride_am
        acc1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)

        for k in range(0, K // 64):
            w = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs, eviction_policy=ev),
                    scale_base,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.load(a_base_0 + (k * 64 + offs_ak[:, None]) * stride_ak)
            a1 = tl.load(a_base_1 + (k * 64 + offs_ak[:, None]) * stride_ak)
            acc0 = tl.dot(w, a0, acc=acc0)
            acc1 = tl.dot(w, a1, acc=acc1)
            b_ptrs += 16 * stride_bk

        offs_tok_1 = tl.load(sorted_token_ids_ptr + tids_1).to(tl.int64)
        mask_1 = offs_tok_1 < num_valid_tokens
        mw1 = tl.load(topk_weights_ptr + offs_tok_1, mask=mask_1, other=0.0).to(
            tl.float32
        )
        tl.store(
            c_ptr + stride_cm * offs_tok_1[None, :] + stride_cn * offs_cn[:, None],
            (acc1 * mw1[None, :]).to(compute_type),
            mask=mask_1[None, :] & n_mask,
        )
    else:
        for k in range(0, K // 64):
            w = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs, eviction_policy=ev),
                    scale_base,
                    k,
                    stride_bsg,
                    IS_FP16,
                    FOLD_SCALE,
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.load(a_base_0 + (k * 64 + offs_ak[:, None]) * stride_ak)
            acc0 = tl.dot(w, a0, acc=acc0)
            b_ptrs += 16 * stride_bk

    offs_tok_0 = tl.load(sorted_token_ids_ptr + tids_0).to(tl.int64)
    mask_0 = offs_tok_0 < num_valid_tokens
    mw0 = tl.load(topk_weights_ptr + offs_tok_0, mask=mask_0, other=0.0).to(tl.float32)
    tl.store(
        c_ptr + stride_cm * offs_tok_0[None, :] + stride_cn * offs_cn[:, None],
        (acc0 * mw0[None, :]).to(compute_type),
        mask=mask_0[None, :] & n_mask,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _hopper_fp8_down_tma_asym_kernel(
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
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_bse,
    stride_bsg,
    stride_bsn,
    BM_MAIN: tl.constexpr,
    BM_TAIL: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    IS_FP16: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
):
    """TMA 2D weight-stationary FP8 Down GEMM reading contiguous sorted-order inter."""
    BM_SUP: tl.constexpr = BM_MAIN + BM_TAIL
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

    if pid_m * BM_SUP >= tl.load(num_tokens_post_padded_ptr):
        return
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0:
        return

    base_tid = pid_m * BM_SUP
    tids_0 = base_tid + tl.arange(0, BM_MAIN).to(tl.int64)
    has_tail = (
        tl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(tl.int64)
        < num_valid_tokens
    )

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn = offs_cn % N
    offs_bk = tl.arange(0, 16)

    a_desc = tl.make_tensor_descriptor(
        a_ptr, shape=[EM, K], strides=[K, 1], block_shape=[BM_MAIN, 64]
    )
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_bk[None, :] * stride_bk
    )
    scale_base = s_ptr + off_experts * stride_bse + offs_bn * stride_bsn

    acc0 = tl.zeros((BLOCK_SIZE_N, BM_MAIN), dtype=tl.float32)
    n_mask = offs_cn[:, None] < N

    if has_tail:
        a1_desc = tl.make_tensor_descriptor(
            a_ptr, shape=[EM, K], strides=[K, 1], block_shape=[BM_TAIL, 64]
        )
        tids_1 = base_tid + BM_MAIN + tl.arange(0, BM_TAIL).to(tl.int64)
        acc1 = tl.zeros((BLOCK_SIZE_N, BM_TAIL), dtype=tl.float32)

        for k in range(0, K // 64):
            w = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs), scale_base, k, stride_bsg, IS_FP16, FOLD_SCALE
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.trans(a_desc.load([base_tid, k * 64]))
            a1 = tl.trans(a1_desc.load([base_tid + BM_MAIN, k * 64]))
            acc0 = tl.dot(w, a0, acc=acc0)
            acc1 = tl.dot(w, a1, acc=acc1)
            b_ptrs += 16 * stride_bk

        offs_tok_1 = tl.load(sorted_token_ids_ptr + tids_1).to(tl.int64)
        mask_1 = offs_tok_1 < num_valid_tokens
        mw1 = tl.load(topk_weights_ptr + offs_tok_1, mask=mask_1, other=0.0).to(
            tl.float32
        )
        tl.store(
            c_ptr + stride_cm * offs_tok_1[None, :] + offs_cn[:, None],
            (acc1 * mw1[None, :]).to(compute_type),
            mask=mask_1[None, :] & n_mask,
        )
    else:
        for k in range(0, K // 64):
            w = _concat_k64(
                _dequant_fp8_tile(
                    tl.load(b_ptrs), scale_base, k, stride_bsg, IS_FP16, FOLD_SCALE
                ),
                BLOCK_SIZE_N,
            )
            a0 = tl.trans(a_desc.load([base_tid, k * 64]))
            acc0 = tl.dot(w, a0, acc=acc0)
            b_ptrs += 16 * stride_bk

    offs_tok_0 = tl.load(sorted_token_ids_ptr + tids_0).to(tl.int64)
    mask_0 = offs_tok_0 < num_valid_tokens
    mw0 = tl.load(topk_weights_ptr + offs_tok_0, mask=mask_0, other=0.0).to(tl.float32)
    tl.store(
        c_ptr + stride_cm * offs_tok_0[None, :] + offs_cn[:, None],
        (acc0 * mw0[None, :]).to(compute_type),
        mask=mask_0[None, :] & n_mask,
    )
