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

"""EVAS fused-MoE implementation.

Integer W8A8 uses per-token activation scales, per-channel weight scales,
and int32 dot accumulation. Weight-only W8A16 and W4A16 use FP32 dot
products with per-channel scales. W4A16 accepts unpacked signed int8
containers with values in [-8, 7], as used by the existing operator tests.

Gate/Up and Down are separate kernels because they have different matrix
shapes and output semantics. Both kernels retain the generic
``fused_moe_kernel`` parameter list, while the host entry points retain the
generic FlagGems ABI.

FP8 weights and dynamically quantized activations use
``torch.float8_e4m3fn`` tensors end to end, so Triton receives typed FP8
pointers directly and executes the dot on hardware.

DoubleDieMode uses column-parallel projections, native torch_lpu all-gather
between them, and a hidden-feature-sharded output (split_dim=1).
"""

import logging
from enum import Enum
from typing import Any, Optional

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import (
    copy_to_die,
    is_double_die_enabled,
    is_stream_capturing,
    replicate_to_dies,
)
from flag_gems.runtime.backend._evas.utils.fp8 import float32_to_fp8e4m3_rne
from flag_gems.runtime.backend._evas.utils.readonly_data import (
    prepared_die0,
    prepared_dual_replicas,
)
from triton.backends.evas.launcher import die_affinity, dual_die_parallel

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, tl_extra_shim

from .._cast import cast_tensor
from .moe_align_block_size import (
    launch_moe_align_range,
    moe_align_block_size,
    moe_align_needs_scratch,
)
from .moe_int8_quant import quantize_int8
from .moe_sum import moe_sum

gelu_none = tl_extra_shim.gelu_none
logger = logging.getLogger(__name__)

_DEEPSEEK_V4_SWIGLU_LIMIT = 10.0


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def _moe_gather_sorted_all_kernel(
    a_ptr,
    out_ptr,
    a_scale_ptr,
    out_scale_ptr,
    topk_weights_ptr,
    out_weights_ptr,
    sorted_token_ids_ptr,
    num_tokens_post_padded_ptr,
    EM,
    num_valid_tokens,
    K: tl.constexpr,
    top_k: tl.constexpr,
    stride_am: tl.constexpr,
    stride_om: tl.constexpr,
    stride_asm: tl.constexpr,
    NUM_SCALES: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
):
    """Fused presorted row + column-major scale + topk_weights gather via 1D DMA."""
    pid_k = tl.program_id(0)
    m_base = tl.program_id(1) * ROWS_PER_PROG
    num_padded = tl.load(num_tokens_post_padded_ptr)
    if m_base < num_padded:
        cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        col_mask = cols < K
        if HAS_SCALE:
            s_offs = tl.arange(0, BLOCK_S)
            s_mask = s_offs < NUM_SCALES
        for r in range(0, ROWS_PER_PROG):
            m = m_base + r
            if m < num_padded:
                tok_id = tl.load(sorted_token_ids_ptr + m)
                clamped_tok = tl.where(tok_id >= 0, tok_id, num_valid_tokens)
                if clamped_tok < num_valid_tokens:
                    src_row = clamped_tok // top_k
                    vals = tl.load(
                        a_ptr + src_row * stride_am + cols,
                        mask=col_mask,
                        other=0,
                    )
                    tl.store(out_ptr + m * stride_om + cols, vals, mask=col_mask)
                    if pid_k == 0:
                        if HAS_SCALE:
                            s_vals = tl.load(
                                a_scale_ptr + src_row * stride_asm + s_offs,
                                mask=s_mask,
                                other=0.0,
                            )
                            # Write column-major [NUM_SCALES, EM] so GEMM1 loads a_scale unit-stride.
                            tl.store(
                                out_scale_ptr + s_offs * EM + m,
                                s_vals,
                                mask=s_mask,
                            )
                        if HAS_WEIGHTS:
                            w = tl.load(topk_weights_ptr + clamped_tok)
                            tl.store(out_weights_ptr + m, w)
                else:
                    zeros = tl.zeros((BLOCK_K,), out_ptr.dtype.element_ty)
                    tl.store(out_ptr + m * stride_om + cols, zeros, mask=col_mask)
                    if pid_k == 0:
                        if HAS_SCALE:
                            tl.store(
                                out_scale_ptr + s_offs * EM + m,
                                tl.zeros((BLOCK_S,), tl.float32),
                                mask=s_mask,
                            )
                        if HAS_WEIGHTS:
                            tl.store(out_weights_ptr + m, 0.0)


@triton.jit(do_not_specialize=["num_tokens"])
def _moe_gather_sum_kernel(
    down_sorted_ptr,
    out_ptr,
    inv_sorted_pos_ptr,
    num_tokens,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    stride_dm: tl.constexpr,
    stride_om: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused unpermute + top-K reduction directly from sorted GEMM2 output via 1D DMA."""
    pid_h = tl.program_id(0)
    tok = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    inv_base = inv_sorted_pos_ptr + tok * TOP_K
    for k in range(0, TOP_K):
        m = tl.load(inv_base + k)
        if m >= 0:
            vals = tl.load(
                down_sorted_ptr + m * stride_dm + h_offs,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            acc += vals
    tl.store(
        out_ptr + tok * stride_om + h_offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _moe_gather_sum_dual_kernel(
    down0_ptr,
    inv0_ptr,
    down1_ptr,
    inv1_ptr,
    out_ptr,
    num_tokens,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    stride_d0: tl.constexpr,
    stride_d1: tl.constexpr,
    stride_om: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused dual-die unpermute + FP32 top-K reduction directly into output."""
    pid_h = tl.program_id(0)
    tok = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    inv0_base = inv0_ptr + tok * TOP_K
    inv1_base = inv1_ptr + tok * TOP_K
    for k in range(0, TOP_K):
        m0 = tl.load(inv0_base + k)
        if m0 >= 0:
            vals = tl.load(
                down0_ptr + m0 * stride_d0 + h_offs,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            acc += vals
        else:
            m1 = tl.load(inv1_base + k)
            if m1 >= 0:
                vals = tl.load(
                    down1_ptr + m1 * stride_d1 + h_offs,
                    mask=h_mask,
                    other=0.0,
                ).to(tl.float32)
                acc += vals
    tl.store(
        out_ptr + tok * stride_om + h_offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


@triton.jit(do_not_specialize=["num_tokens", "e0", "e_total"])
def _moe_sum_dual_naive_kernel(
    down0_ptr,
    down1_ptr,
    expert_ids_ptr,
    out_ptr,
    num_tokens,
    e0,
    e_total,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    stride_d0_m: tl.constexpr,
    stride_d0_k: tl.constexpr,
    stride_d1_m: tl.constexpr,
    stride_d1_k: tl.constexpr,
    stride_om: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused dual-die top-K reduction selecting each route from its owning die."""
    pid_h = tl.program_id(0)
    tok = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    eid_base = expert_ids_ptr + tok * TOP_K
    for k in range(0, TOP_K):
        eid = tl.load(eid_base + k)
        if eid >= 0:
            if eid < e0:
                vals = tl.load(
                    down0_ptr + tok * stride_d0_m + k * stride_d0_k + h_offs,
                    mask=h_mask,
                    other=0.0,
                ).to(tl.float32)
                acc += vals
            else:
                if eid < e_total:
                    vals = tl.load(
                        down1_ptr + tok * stride_d1_m + k * stride_d1_k + h_offs,
                        mask=h_mask,
                        other=0.0,
                    ).to(tl.float32)
                    acc += vals
    tl.store(
        out_ptr + tok * stride_om + h_offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


@triton.jit
def _moe_unpermute_rows_kernel(
    src_ptr,
    dst_ptr,
    sorted_token_ids_ptr,
    num_tokens_post_padded_ptr,
    WIDTH: tl.constexpr,
    num_valid_tokens,
    stride_sm: tl.constexpr,
    stride_dm: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_w = tl.program_id(0)
    m = tl.program_id(1)
    num_padded = tl.load(num_tokens_post_padded_ptr)
    if m < num_padded:
        tok_id = tl.load(sorted_token_ids_ptr + m)
        clamped_tok = tl.where(tok_id >= 0, tok_id, num_valid_tokens)
        if clamped_tok < num_valid_tokens:
            cols = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
            col_mask = cols < WIDTH
            vals = tl.load(
                src_ptr + m * stride_sm + cols,
                mask=col_mask,
                other=0,
            )
            tl.store(dst_ptr + clamped_tok * stride_dm + cols, vals, mask=col_mask)


@triton.jit
def _fused_moe_projection_body(
    a_ptr,
    b_ptr,
    c_ptr,
    b_bias_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM: tl.constexpr,
    num_valid_tokens: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_asm: tl.constexpr,
    stride_ask: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_bbe: tl.constexpr,
    stride_bbn: tl.constexpr,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    naive_block_assignment: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SWAP_AB: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    PAIR_GATE_UP_DOT: tl.constexpr,
    DIRECT_SUM: tl.constexpr,
    OUT_TOP_K: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    PRESORTED_A: tl.constexpr,
    PRESORTED_C: tl.constexpr,
    FILTER_EXPERT_RANGE: tl.constexpr,
    expert_offset,
    local_num_experts,
    pid,
    c_scale_ptr,
    stride_csm: tl.constexpr,
    stride_csn: tl.constexpr,
    FUSE_FP8_OUT: tl.constexpr,
):
    """Routed projection with structured 2D DMA for B, and optional presorted A/C.

    Shape and stride metadata are compile-time values so EVAS can prove the
    range of gathered scale indices. Expert pointer bases remain 64-bit.
    """
    tl.static_assert(not DIRECT_SUM, "Projection does not support DIRECT_SUM")
    tl.static_assert(
        N_DIVISIBLE_BY_BLOCK_N,
        "Projection output width must be divisible by BLOCK_SIZE_N",
    )
    if use_fp8_w8a8:
        tl.static_assert(group_n > 0, "FP8 weight group_n must be positive")
        tl.static_assert(group_k > 0, "FP8 weight group_k must be positive")
        tl.static_assert(
            K_DIVISIBLE_BY_BLOCK_K,
            "FP8 K must be divisible by BLOCK_SIZE_K",
        )
    else:
        tl.static_assert(group_n == 0, "block quantization requires FP8 W8A8")
        tl.static_assert(group_k == 0, "block quantization requires FP8 W8A8")
    tl.static_assert(SPLIT_K == 1, "split-K reduction is not supported")

    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    output_n = N // 2 if FUSE_SILU else N
    num_pid_n = tl.cdiv(output_n, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    in_bounds = pid_m * BLOCK_SIZE_M < num_tokens_post_padded
    if FILTER_EXPERT_RANGE:
        safe_pid_m = tl.where(in_bounds, pid_m, 0)
        expert_id = tl.load(expert_ids_ptr + safe_pid_m).to(tl.int64) - expert_offset
        run_block = (
            in_bounds.to(tl.int32)
            + (expert_id >= 0).to(tl.int32)
            + (expert_id < local_num_experts).to(tl.int32)
            == 3
        )
    else:
        run_block = in_bounds
    if run_block:
        NAIVE_SINGLE_ROW: tl.constexpr = naive_block_assignment and BLOCK_SIZE_M == 1
        offs_m_i32 = tl.arange(0, BLOCK_SIZE_M)
        row_start = pid_m * BLOCK_SIZE_M
        offs_token_id = row_start + offs_m_i32

        if not PRESORTED_A or not PRESORTED_C:
            if NAIVE_SINGLE_ROW:
                offs_token = tl.full((1,), pid_m, tl.int64)
                token_mask = tl.full((1,), pid_m < num_valid_tokens, tl.int1)
            elif naive_block_assignment:
                offs_token = tl.where(offs_m_i32 == 0, pid_m, num_valid_tokens).to(
                    tl.int64
                )
                token_mask = (offs_token >= 0) & (offs_token < num_valid_tokens)
            else:
                offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
                token_mask = (offs_token >= 0) & (offs_token < num_valid_tokens)

        if not FILTER_EXPERT_RANGE:
            expert_id = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
        safe_expert_id = tl.where(expert_id >= 0, expert_id, 0)
        offs_out_n_i32 = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)

        # Keep the large expert address in the scalar pointer base so B tile
        # loads lower to structured 2D DMA (visa.line_copy) for all dtypes.
        expert_b_ptr = b_ptr + safe_expert_id * stride_be
        b_offsets = offs_k[:, None] * stride_bk + offs_out_n_i32[None, :] * stride_bn
        if FUSE_SILU:
            expert_up_ptr = expert_b_ptr + (N // 2) * stride_bn

        if NAIVE_SINGLE_ROW:
            naive_a_row = tl.where(pid_m < num_valid_tokens, pid_m // top_k, 0)
            naive_a_base = a_ptr + naive_a_row * stride_am
        elif not PRESORTED_A:
            safe_token = tl.where(token_mask, offs_token, 0)
            a_offsets = (
                safe_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
            )

        SCALAR_B_SCALE: tl.constexpr = (
            use_fp8_w8a8
            and BLOCK_SIZE_N <= group_n
            and (not FUSE_SILU or (N // 2) % group_n == 0)
        )
        if use_fp8_w8a8:
            if not PRESORTED_A and not NAIVE_SINGLE_ROW:
                a_scale_ptrs = a_scale_ptr + (safe_token // top_k) * stride_asm
            if SCALAR_B_SCALE:
                b_scale_gate_ptr = (
                    b_scale_ptr
                    + safe_expert_id * stride_bse
                    + (pid_n * BLOCK_SIZE_N // group_n) * stride_bsn
                )
                if FUSE_SILU:
                    b_scale_up_ptr = (
                        b_scale_ptr
                        + safe_expert_id * stride_bse
                        + ((pid_n * BLOCK_SIZE_N + N // 2) // group_n) * stride_bsn
                    )
            else:
                b_scale_gate_ptr = (
                    b_scale_ptr
                    + safe_expert_id * stride_bse
                    + (offs_out_n_i32 // group_n) * stride_bsn
                )
                if FUSE_SILU:
                    b_scale_up_ptr = (
                        b_scale_ptr
                        + safe_expert_id * stride_bse
                        + ((offs_out_n_i32 + N // 2) // group_n) * stride_bsn
                    )

        if use_int8_w8a8 or use_int8_w8a16:
            channel_scale_gate = tl.load(
                b_scale_ptr + safe_expert_id * stride_bse + offs_out_n_i32 * stride_bsn
            )
            if FUSE_SILU:
                channel_scale_up = tl.load(
                    b_scale_ptr
                    + safe_expert_id * stride_bse
                    + (offs_out_n_i32 + N // 2) * stride_bsn
                )
            if use_int8_w8a8:
                if PRESORTED_A:
                    token_scale = tl.load(a_scale_ptr + offs_token_id * stride_asm)
                elif NAIVE_SINGLE_ROW:
                    token_scale = tl.load(a_scale_ptr + naive_a_row * stride_asm)
                else:
                    token_scale = tl.load(
                        a_scale_ptr + (safe_token // top_k) * stride_asm,
                        mask=token_mask,
                        other=0.0,
                    )

        acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if FUSE_SILU:
            acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if use_int8_w8a8:
            int_acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
            if FUSE_SILU:
                int_acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
        if SWAP_AB:
            accumulator_nm = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)

        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            k_base = k * BLOCK_SIZE_K
            k_offs = k_base + offs_k
            if PRESORTED_A:
                a_ptrs = (
                    a_ptr
                    + offs_token_id[:, None] * stride_am
                    + k_offs[None, :] * stride_ak
                )
            elif NAIVE_SINGLE_ROW:
                a_ptrs = (
                    naive_a_base
                    + offs_m_i32[:, None] * stride_am
                    + k_offs[None, :] * stride_ak
                )
            else:
                a_ptrs = a_ptr + a_offsets + k_base * stride_ak

            b_gate_ptrs = expert_b_ptr + b_offsets + k_base * stride_bk
            if FUSE_SILU:
                b_up_ptrs = expert_up_ptr + b_offsets + k_base * stride_bk

            if use_fp8_w8a8:
                a = tl.load(a_ptrs)
                b_gate = tl.load(b_gate_ptrs)
                if FUSE_SILU:
                    b_up = tl.load(b_up_ptrs)
            elif K_DIVISIBLE_BY_BLOCK_K:
                if PRESORTED_A or NAIVE_SINGLE_ROW:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=token_mask[:, None], other=0)
                b_gate = tl.load(b_gate_ptrs)
                if FUSE_SILU:
                    b_up = tl.load(b_up_ptrs)
            else:
                k_remaining = K - k_base
                k_mask = offs_k < k_remaining
                if PRESORTED_A or NAIVE_SINGLE_ROW:
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                else:
                    a = tl.load(
                        a_ptrs,
                        mask=token_mask[:, None] & k_mask[None, :],
                        other=0,
                    )
                b_gate = tl.load(b_gate_ptrs, mask=k_mask[:, None], other=0)
                if FUSE_SILU:
                    b_up = tl.load(b_up_ptrs, mask=k_mask[:, None], other=0)

            if use_fp8_w8a8:
                k_group = k_base // group_k
                if stride_asm == 0:
                    a_scale = tl.load(a_scale_ptr + k_group * stride_ask)
                elif PRESORTED_A:
                    a_scale = tl.load(
                        a_scale_ptr + offs_token_id * stride_asm + k_group * stride_ask
                    )
                elif NAIVE_SINGLE_ROW:
                    a_scale = tl.load(
                        a_scale_ptr + naive_a_row * stride_asm + k_group * stride_ask
                    )
                else:
                    a_scale = tl.load(
                        a_scale_ptrs + k_group * stride_ask,
                        mask=token_mask,
                        other=0.0,
                    )
                b_scale_gate = tl.load(b_scale_gate_ptr + k_group * stride_bsk)
                if FUSE_SILU:
                    b_scale_up = tl.load(b_scale_up_ptr + k_group * stride_bsk)

                if stride_asm == 0 or NAIVE_SINGLE_ROW:
                    if SCALAR_B_SCALE:
                        scale_gate = a_scale * b_scale_gate
                        if FUSE_SILU:
                            scale_up = a_scale * b_scale_up
                    else:
                        scale_gate = a_scale * b_scale_gate[None, :]
                        if FUSE_SILU:
                            scale_up = a_scale * b_scale_up[None, :]
                else:
                    if SCALAR_B_SCALE:
                        scale_gate = a_scale[:, None] * b_scale_gate
                        if FUSE_SILU:
                            scale_up = a_scale[:, None] * b_scale_up
                    else:
                        scale_gate = a_scale[:, None] * b_scale_gate[None, :]
                        if FUSE_SILU:
                            scale_up = a_scale[:, None] * b_scale_up[None, :]

            if use_int8_w8a8:
                int_acc_gate += tl.dot(a, b_gate)
                if FUSE_SILU:
                    int_acc_up += tl.dot(a, b_up)
            elif use_int8_w8a16:
                a_f32 = a.to(tl.float32)
                acc_gate += tl.dot(a_f32, b_gate.to(tl.float32))
                if FUSE_SILU:
                    acc_up += tl.dot(a_f32, b_up.to(tl.float32))
            elif SWAP_AB:
                dot_gate = tl.dot(tl.trans(b_gate), tl.trans(a))
                if use_fp8_w8a8:
                    accumulator_nm += dot_gate * tl.trans(scale_gate)
                else:
                    accumulator_nm += dot_gate
            else:
                dot_gate = tl.dot(a, b_gate)
                if use_fp8_w8a8:
                    acc_gate += dot_gate * scale_gate
                else:
                    acc_gate += dot_gate
                if FUSE_SILU:
                    dot_up = tl.dot(a, b_up)
                    if use_fp8_w8a8:
                        acc_up += dot_up * scale_up
                    else:
                        acc_up += dot_up

        if use_int8_w8a8:
            if NAIVE_SINGLE_ROW:
                acc_gate = (
                    int_acc_gate.to(tl.float32)
                    * token_scale
                    * channel_scale_gate[None, :]
                )
                if FUSE_SILU:
                    acc_up = (
                        int_acc_up.to(tl.float32)
                        * token_scale
                        * channel_scale_up[None, :]
                    )
            else:
                acc_gate = (
                    int_acc_gate.to(tl.float32)
                    * token_scale[:, None]
                    * channel_scale_gate[None, :]
                )
                if FUSE_SILU:
                    acc_up = (
                        int_acc_up.to(tl.float32)
                        * token_scale[:, None]
                        * channel_scale_up[None, :]
                    )
        elif use_int8_w8a16:
            acc_gate *= channel_scale_gate[None, :]
            if FUSE_SILU:
                acc_up *= channel_scale_up[None, :]
        elif SWAP_AB:
            acc_gate = tl.trans(accumulator_nm)

        if HAS_BIAS:
            bias_gate = tl.load(
                b_bias_ptr + safe_expert_id * stride_bbe + offs_out_n_i32 * stride_bbn
            )
            acc_gate += bias_gate[None, :]
            if FUSE_SILU:
                bias_up = tl.load(
                    b_bias_ptr
                    + safe_expert_id * stride_bbe
                    + (offs_out_n_i32 + N // 2) * stride_bbn
                )
                acc_up += bias_up[None, :]

        if MUL_ROUTED_WEIGHT:
            if NAIVE_SINGLE_ROW or (PRESORTED_C and BLOCK_SIZE_M == 1):
                rw_bcast = tl.load(topk_weights_ptr + pid_m)
            elif PRESORTED_C:
                route_weight = tl.load(topk_weights_ptr + offs_token_id)
                rw_bcast = route_weight[:, None]
            else:
                route_weight = tl.load(
                    topk_weights_ptr + offs_token,
                    mask=token_mask,
                    other=0.0,
                )
                rw_bcast = route_weight[:, None]
            if not FUSE_SILU or SWIGLU_LIMIT == 0:
                acc_gate *= rw_bcast
                if FUSE_SILU:
                    acc_up *= rw_bcast

        if FUSE_SILU:
            if SWIGLU_LIMIT == 0 and not FUSE_FP8_OUT:
                # Match the unfused path's GEMM output and SiLU output rounding.
                acc_gate = acc_gate.to(compute_type).to(tl.float32)
                acc_up = acc_up.to(compute_type).to(tl.float32)
            if SWIGLU_LIMIT > 0:
                # Preserve the existing single-die BF16 clamped SwiGLU path.
                acc_gate = tl.minimum(acc_gate, SWIGLU_LIMIT)
                acc_up = tl.maximum(tl.minimum(acc_up, SWIGLU_LIMIT), -SWIGLU_LIMIT)
            silu = acc_gate / (1.0 + tl.exp(-acc_gate))
            if SWIGLU_LIMIT == 0 and not FUSE_FP8_OUT:
                silu = silu.to(compute_type).to(tl.float32)
            accumulator = silu * acc_up
            if MUL_ROUTED_WEIGHT and SWIGLU_LIMIT > 0:
                accumulator *= rw_bcast
        else:
            accumulator = acc_gate

        if FUSE_FP8_OUT:
            accumulator = tl.where(expert_id >= 0, accumulator, 0.0)
            row_amax = tl.max(tl.abs(accumulator), axis=1)
            row_scale = tl.maximum(row_amax, 1.0e-10) * (1.0 / 448.0)
            inv_scale = tl.div_rn(tl.full((BLOCK_SIZE_M,), 1.0, tl.float32), row_scale)
            norm_val = tl.minimum(
                tl.maximum(accumulator * inv_scale[:, None], -448.0), 448.0
            )
            q_out = float32_to_fp8e4m3_rne(norm_val)
            if PRESORTED_C:
                c_ptrs = (
                    c_ptr
                    + offs_token_id[:, None] * stride_cm
                    + offs_out_n_i32[None, :] * stride_cn
                )
                tl.store(c_ptrs, q_out)
                tl.store(
                    c_scale_ptr + offs_token_id * stride_csm + pid_n * stride_csn,
                    row_scale,
                )
            elif NAIVE_SINGLE_ROW:
                if pid_m < num_valid_tokens:
                    c_ptrs = (
                        c_ptr
                        + (pid_m + offs_m_i32)[:, None] * stride_cm
                        + offs_out_n_i32[None, :] * stride_cn
                    )
                    tl.store(c_ptrs, q_out)
                    tl.store(
                        c_scale_ptr
                        + (pid_m + offs_m_i32) * stride_csm
                        + pid_n * stride_csn,
                        row_scale,
                    )
        else:
            accumulator = tl.where(expert_id >= 0, accumulator, 0.0).to(compute_type)
            if PRESORTED_C:
                c_ptrs = (
                    c_ptr
                    + offs_token_id[:, None] * stride_cm
                    + offs_out_n_i32[None, :] * stride_cn
                )
                tl.store(c_ptrs, accumulator)
            elif NAIVE_SINGLE_ROW:
                if pid_m < num_valid_tokens:
                    c_ptrs = (
                        c_ptr
                        + (pid_m + offs_m_i32)[:, None] * stride_cm
                        + offs_out_n_i32[None, :] * stride_cn
                    )
                    tl.store(c_ptrs, accumulator)
            else:
                c_ptrs = (
                    c_ptr
                    + offs_token[:, None] * stride_cm
                    + offs_out_n_i32[None, :] * stride_cn
                )
                tl.store(c_ptrs, accumulator, mask=token_mask[:, None])


@libentry()
@triton.jit
def fused_moe_gate_up_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_bias_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM: tl.constexpr,
    num_valid_tokens: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_asm: tl.constexpr,
    stride_ask: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_bbe: tl.constexpr,
    stride_bbn: tl.constexpr,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    naive_block_assignment: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SWAP_AB: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    PAIR_GATE_UP_DOT: tl.constexpr,
    DIRECT_SUM: tl.constexpr,
    OUT_TOP_K: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
    PRESORTED_A: tl.constexpr = False,
    PRESORTED_C: tl.constexpr = False,
    FILTER_EXPERT_RANGE: tl.constexpr = False,
    expert_offset=0,
    local_num_experts=0,
    c_scale_ptr=None,
    stride_csm: tl.constexpr = 0,
    stride_csn: tl.constexpr = 0,
    FUSE_FP8_OUT: tl.constexpr = False,
):
    """Run Gate/Up projection, with optional fused SiLU and inline FP8 quant."""
    _fused_moe_projection_body(
        a_ptr,
        b_ptr,
        c_ptr,
        b_bias_ptr,
        a_scale_ptr,
        b_scale_ptr,
        topk_weights_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        N,
        K,
        EM,
        num_valid_tokens,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        stride_asm,
        stride_ask,
        stride_bse,
        stride_bsk,
        stride_bsn,
        stride_bbe,
        stride_bbn,
        group_n,
        group_k,
        naive_block_assignment,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        GROUP_SIZE_M,
        SPLIT_K,
        MUL_ROUTED_WEIGHT,
        top_k,
        compute_type,
        use_fp8_w8a8,
        use_int8_w8a8,
        use_int8_w8a16,
        per_channel_quant,
        HAS_BIAS,
        SWAP_AB,
        K_DIVISIBLE_BY_BLOCK_K,
        N_DIVISIBLE_BY_BLOCK_N,
        PAIR_GATE_UP_DOT,
        DIRECT_SUM,
        OUT_TOP_K,
        FUSE_SILU,
        SWIGLU_LIMIT,
        PRESORTED_A,
        PRESORTED_C,
        FILTER_EXPERT_RANGE,
        expert_offset,
        local_num_experts,
        tl.program_id(0),
        c_scale_ptr,
        stride_csm,
        stride_csn,
        FUSE_FP8_OUT,
    )


@libentry()
@triton.jit
def fused_moe_down_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_bias_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM: tl.constexpr,
    num_valid_tokens: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_asm: tl.constexpr,
    stride_ask: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_bbe: tl.constexpr,
    stride_bbn: tl.constexpr,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    naive_block_assignment: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SWAP_AB: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    PAIR_GATE_UP_DOT: tl.constexpr,
    DIRECT_SUM: tl.constexpr,
    OUT_TOP_K: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
    PRESORTED_A: tl.constexpr = False,
    PRESORTED_C: tl.constexpr = False,
    FILTER_EXPERT_RANGE: tl.constexpr = False,
    expert_offset=0,
    local_num_experts=0,
    c_scale_ptr=None,
    stride_csm: tl.constexpr = 0,
    stride_csn: tl.constexpr = 0,
    FUSE_FP8_OUT: tl.constexpr = False,
):
    """Run the Down projection."""
    tl.static_assert(not FUSE_SILU, "Down projection cannot fuse SiLU")
    tl.static_assert(not FUSE_FP8_OUT, "Down projection cannot fuse FP8 output")
    _fused_moe_projection_body(
        a_ptr,
        b_ptr,
        c_ptr,
        b_bias_ptr,
        a_scale_ptr,
        b_scale_ptr,
        topk_weights_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        N,
        K,
        EM,
        num_valid_tokens,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        stride_asm,
        stride_ask,
        stride_bse,
        stride_bsk,
        stride_bsn,
        stride_bbe,
        stride_bbn,
        group_n,
        group_k,
        naive_block_assignment,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        GROUP_SIZE_M,
        SPLIT_K,
        MUL_ROUTED_WEIGHT,
        top_k,
        compute_type,
        use_fp8_w8a8,
        use_int8_w8a8,
        use_int8_w8a16,
        per_channel_quant,
        HAS_BIAS,
        SWAP_AB,
        K_DIVISIBLE_BY_BLOCK_K,
        N_DIVISIBLE_BY_BLOCK_N,
        PAIR_GATE_UP_DOT,
        DIRECT_SUM,
        OUT_TOP_K,
        FUSE_SILU,
        SWIGLU_LIMIT,
        PRESORTED_A,
        PRESORTED_C,
        FILTER_EXPERT_RANGE,
        expert_offset,
        local_num_experts,
        tl.program_id(0),
        c_scale_ptr,
        stride_csm,
        stride_csn,
        FUSE_FP8_OUT,
    )


_EVAS_BLOCK_SIZE_M = 16
_EVAS_MAX_BLOCK_SIZE_N = 128
_EVAS_MAX_BLOCK_SIZE_K = 64


def _largest_power_of_two_divisor(value: int, limit: int) -> int:
    block_size = 1
    while block_size * 2 <= limit and value % (block_size * 2) == 0:
        block_size *= 2
    return block_size


def get_default_config(
    M: int,
    E: int,
    N: int,
    K: int,
    topk: int,
    dtype: str | None,
    block_shape: list[int] | None = None,
    gemm_stage: str = "gemm1",
    enable_gemm_fast_path: bool = False,
) -> dict[str, Any]:
    """Return a conservative config accepted by the EVAS MoE kernels."""
    del enable_gemm_fast_path
    if gemm_stage not in ("gemm1", "gemm2"):
        raise ValueError(f"Unsupported MoE GEMM stage: {gemm_stage}")
    is_fp8_w8a8 = dtype == "fp8_w8a8"
    is_half = dtype in ("bf16", "fp16")
    if block_shape is not None and (not is_fp8_w8a8 or list(block_shape) != [128, 128]):
        raise NotImplementedError(
            "EVAS MoE supports only FP8 W8A8 with block_shape=[128, 128]"
        )

    block_n = _largest_power_of_two_divisor(N, _EVAS_MAX_BLOCK_SIZE_N)
    if block_n < 16:
        raise ValueError(
            f"EVAS simplified MoE requires {gemm_stage} N to have a "
            f"power-of-two divisor of at least 16, got N={N}"
        )
    max_block_k = (
        128 if is_fp8_w8a8 or (is_half and K % 128 == 0) else _EVAS_MAX_BLOCK_SIZE_K
    )
    block_k = min(max_block_k, max(16, triton.next_power_of_2(K)))
    block_m = 32 if is_fp8_w8a8 else _EVAS_BLOCK_SIZE_M
    # Sparse routing otherwise pads each active expert to 16/32 rows and
    # disables NAIVE_SINGLE_ROW (falling back to gather/scatter). Keep small
    # decode batches free of excessive padding work, and use BM=64 for large
    # prefill batches (avg >24 routes/expert) to avoid reading expert weights
    # twice when an expert spills past a single M tile.
    if is_fp8_w8a8:
        if 0 < M * topk <= E:
            block_m = 1
        elif 0 < M * topk <= E * 16:
            block_m = 16
        elif M * topk > E * 24:
            block_m = 64
    elif is_half:
        if 0 < M * topk * 2 < E:
            block_m = 1
        elif M * topk > E * 24:
            block_m = 64
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 3 if is_fp8_w8a8 else 2,
        "SWAP_AB": False,
        "PAIR_GATE_UP_DOT": gemm_stage == "gemm1" and not is_fp8_w8a8,
    }


def try_get_optimal_moe_config(
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: str | None,
    M: int,
    E: int,
    block_shape: list[int] | None = None,
    gemm_stage: str = "gemm1",
    enable_gemm_fast_path: bool = False,
    return_is_embedded: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], bool]:
    """Select an EVAS config while preserving the generic helper ABI."""
    if gemm_stage == "gemm1":
        _, fused_n, K = w1_shape
        if fused_n % 2 != 0:
            raise ValueError(f"Gate/Up width must be even, got {fused_n}")
        N = fused_n // 2
    elif gemm_stage == "gemm2":
        _, N, K = w2_shape
    else:
        raise ValueError(f"Unsupported MoE GEMM stage: {gemm_stage}")

    config = get_default_config(
        M,
        E,
        N,
        K,
        top_k,
        dtype,
        block_shape,
        gemm_stage,
        enable_gemm_fast_path,
    )
    if return_is_embedded:
        return config, False
    return config


def _get_config_quant_dtype(
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    ocp_mx_scheme: str | None,
) -> None | torch.dtype | str:
    if use_fp8_w8a8:
        return torch.float8_e4m3fn
    if use_int8_w8a8:
        return torch.int8
    if ocp_mx_scheme is not None:
        return ocp_mx_scheme
    return None


def _get_config_dtype_str(
    dtype: Optional[torch.dtype] = None,
    use_fp8_w8a8: bool = False,
    use_fp8_w8a16: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
) -> str | None:
    if use_fp8_w8a8:
        return "fp8_w8a8"
    if use_fp8_w8a16:
        return "fp8_w8a16"
    if use_int8_w8a16:
        return "int8_w8a16"
    if use_int4_w4a16:
        return "int4_w4a16"
    if ocp_mx_scheme is not None:
        return None
    if dtype == torch.float16:
        return "fp16"
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float32:
        return "float32"
    return None


class MoEActivation(Enum):
    SILU = "silu"
    GELU = "gelu"
    RELU2 = "relu2"
    SWIGLUOAI = "swigluoai"
    SWIGLUSTEP = "swiglustep"
    SILU_NO_MUL = "silu_no_mul"
    GELU_NO_MUL = "gelu_no_mul"
    RELU2_NO_MUL = "relu2_no_mul"

    @property
    def is_gated(self) -> bool:
        return not self.value.endswith("_no_mul")

    def without_mul(self) -> "MoEActivation":
        without_mul = {
            MoEActivation.SILU: MoEActivation.SILU_NO_MUL,
            MoEActivation.GELU: MoEActivation.GELU_NO_MUL,
            MoEActivation.RELU2: MoEActivation.RELU2_NO_MUL,
        }
        return without_mul.get(self, self)

    @classmethod
    def from_str(cls, s: str) -> "MoEActivation":
        for member in cls:
            if member.value == s:
                return member
        valid = [member.value for member in cls]
        raise ValueError(f"Unknown MoE activation: {s!r}. Valid activations: {valid}")

    @staticmethod
    def adjust_N_for_activation(N: int, activation: "MoEActivation") -> int:
        return N if not activation.is_gated else N // 2


@libentry()
@triton.jit
def _moe_activation_kernel(
    inp,
    output,
    width,
    inp_stride_row,
    inp_stride_col,
    out_stride_row,
    out_stride_col,
    ACTIVATION: tl.constexpr,
    GATED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    base = row * inp_stride_row
    x = tl.load(inp + base + col * inp_stride_col, mask, 0)
    value = x.to(tl.float32)
    if ACTIVATION == "silu":
        value = value / (1.0 + tl.exp(-value))
    elif ACTIVATION == "gelu":
        value = gelu_none(value)
    elif ACTIVATION == "sigmoid":
        value = 1.0 / (1.0 + tl.exp(-value))
    else:
        value = tl.maximum(value, 0.0, propagate_nan=tl.PropagateNan.ALL)
        value *= value
    if GATED:
        y = tl.load(inp + base + (col + width) * inp_stride_col, mask, 0)
        # Match the separate activation and multiply's intermediate rounding.
        value = value.to(x.dtype).to(tl.float32) * y.to(tl.float32)
    tl.store(output + row * out_stride_row + col * out_stride_col, value, mask)


def _launch_moe_activation(inp, output, activation, *, gated):
    rows, width = output.shape
    if rows == 0 or width == 0:
        return
    src = inp.contiguous()
    if src.storage_offset() != 0:
        src = src.clone()
    out_buf = (
        output
        if output.is_contiguous() and output.storage_offset() == 0
        else torch.empty_like(output)
    )
    block = min(512, triton.next_power_of_2(width))
    with torch_device_fn.device(output.device):
        _moe_activation_kernel[(rows, triton.cdiv(width, block))](
            src,
            out_buf,
            width,
            *src.stride(),
            *out_buf.stride(),
            ACTIVATION=activation,
            GATED=gated,
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
    if out_buf is not output:
        output.copy_(out_buf)


def apply_moe_activation(
    activation: MoEActivation,
    output: torch.Tensor,
    input: torch.Tensor,
) -> torch.Tensor:
    """Apply the configured activation with the generic helper's ABI."""
    logger.debug("GEMS_EVAS APPLY_MOE_ACTIVATION")
    if input.dim() != 2 or output.dim() != 2:
        raise ValueError("MoE activation input and output must both be 2D")
    width = output.size(-1)
    if output.size(0) != input.size(0):
        raise ValueError("MoE activation input and output must have equal row counts")
    if activation.is_gated:
        if width * 2 != input.size(-1):
            raise ValueError(
                "Gated MoE activation requires input width == 2 * output width"
            )
    else:
        if width != input.size(-1):
            raise ValueError(
                "Non-gated MoE activation requires equal input/output widths"
            )

    kind = {
        MoEActivation.SILU: "silu",
        MoEActivation.SWIGLUOAI: "silu",
        MoEActivation.GELU: "gelu",
        MoEActivation.SWIGLUSTEP: "sigmoid",
        MoEActivation.RELU2: "relu2",
        MoEActivation.SILU_NO_MUL: "silu",
        MoEActivation.GELU_NO_MUL: "gelu",
        MoEActivation.RELU2_NO_MUL: "relu2",
    }.get(activation)
    if kind is None:
        raise ValueError(f"Unsupported FusedMoe activation: {activation}")
    _launch_moe_activation(input, output, kind, gated=activation.is_gated)
    return output


@triton.jit
def _moe_fp8_encode(
    A,
    Q,
    maxima,
    scale,
    numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Two independent maxima keep precise division on the vector unit.
    # Divide before the final max; FP32 division is monotone for these
    # nonnegative values, so this is the single global per-tensor scale.
    amax = tl.load(maxima + tl.arange(0, 2)).to(tl.float32)
    amax = tl.maximum(amax, 1.0e-10)
    scales = tl.div_rn(amax, 448.0)
    inverses = tl.div_rn(tl.full((2,), 1.0, tl.float32), scales)
    s = tl.max(scales, axis=0)
    inverse = tl.min(inverses, axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(A + offsets, mask=offsets < numel, other=0).to(tl.float32)
    value = tl.minimum(tl.maximum(value * inverse, -448.0), 448.0)
    tl.store(Q + offsets, float32_to_fp8e4m3_rne(value), mask=offsets < numel)
    if pid == 0:
        tl.store(scale, s)


def _fp8_quantize_per_tensor(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One global FP32 scale and real E4M3FN activation bytes, entirely on GPU."""
    import flag_gems

    if A.dim() != 2 or not A.is_contiguous() or A.size(1) == 0:
        raise ValueError(
            "EVAS per-tensor FP8 requires a contiguous [rows,K] input with K > 0"
        )
    dual = is_double_die_enabled() and A.split_dim() >= 0
    if dual:
        if A.size(0) < 2:
            raise ValueError(
                "dual-die per-tensor FP8 requires at least two packed rows"
            )
        if A.split_dim() != 0:
            A = torch.ops.lpu.clone_with_split_dim(A, split_dim=0)
        q = torch.ops.lpu.empty_with_format(
            list(A.shape), dtype=torch.float8_e4m3fn, device=A.device, split_dim=0
        )
        maxima = torch.ops.lpu.empty_with_format(
            [2, 1], dtype=torch.float32, device=A.device, split_dim=0
        )
        scale = torch.ops.lpu.empty_with_format(
            [2, 1], dtype=torch.float32, device=A.device, split_dim=0
        )
        unzip = torch.ops.lpu.unzip_double_die_tensor
        inputs, outputs, local_maxima, scales = map(unzip, (A, q, maxima, scale))
        for die in (0, 1):
            with torch.lpu.SingleDieMode(die_affinity=die):  # allow-torch-compute
                local_maxima[die].copy_(
                    cast_tensor(
                        flag_gems.amax(flag_gems.abs(inputs[die])), torch.float32
                    )
                )
        # Exchange just the two local maxima, including unmirrored inputs.
        maxima = _moe_replicate(maxima)
        max_shards = unzip(maxima)
        for die in (0, 1):
            numel = inputs[die].numel()
            if numel:
                _moe_fp8_encode[(triton.cdiv(numel, 256),)](
                    inputs[die],
                    outputs[die],
                    max_shards[die],
                    scales[die],
                    numel,
                    BLOCK=256,
                    num_warps=1,
                )
        return q, scale
    q = torch.empty_like(A, dtype=torch.float8_e4m3fn)
    scale = torch.empty((1,), dtype=torch.float32, device=A.device)
    if A.numel():
        amax = cast_tensor(flag_gems.amax(flag_gems.abs(A)), torch.float32)
        maxima = torch.cat(  # allow-torch-compute
            (amax.reshape(1), torch.zeros((1,), dtype=torch.float32, device=A.device))
        )
        _moe_fp8_encode[(triton.cdiv(A.numel(), 256),)](
            A,
            q,
            maxima,
            scale,
            A.numel(),
            BLOCK=256,
            num_warps=1,
        )
    return q, scale


def _fp8_quantize_blockwise(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each token's 128-channel blocks on LPU."""
    if A.dim() != 2 or not A.is_contiguous():
        raise ValueError(
            "EVAS FP8 activation quantization requires contiguous 2D input"
        )
    if A.size(1) == 0:
        raise ValueError("EVAS FP8 activation quantization requires K > 0")
    if A.size(1) % 128 != 0:
        raise ValueError("EVAS FP8 activation quantization requires K divisible by 128")
    if A.size(0) == 0:
        return (
            torch.empty_like(A, dtype=torch.float8_e4m3fn),
            torch.empty(
                (0, A.size(1) // 128),
                dtype=torch.float32,
                device=A.device,
            ),
        )

    rows = A.size(0)
    quant_input = A
    if A.split_dim() < 0:
        # lpu_block_quant partitions M across both die workers. With a
        # single-die tensor only its first half is processed, so place all
        # real rows in that half. Double-die inputs need no padding.
        quant_input = torch.empty((rows * 2, A.size(1)), dtype=A.dtype, device=A.device)
        quant_input[:rows].copy_(A)

    quantized, scale = torch.ops.lpu.lpu_block_quant(
        quant_input,
        n_bits=8,
        block_size=[1, 128],
        out_dtype=torch.float8_e4m3fn,
    )
    return quantized[:rows], scale[:rows]


def moe_kernel_quantize_input(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    quant_dtype: None | torch.dtype | str,
    per_act_token_quant: bool,
    block_shape: Optional[list[int]] = None,
    ocp_mx_scheme: str | None = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Quantize activations using the real DeepSeek-V4 per-token FP8 layout."""
    logger.debug("GEMS_EVAS MOE_KERNEL_QUANTIZE_INPUT")
    if ocp_mx_scheme is not None:
        raise NotImplementedError("EVAS MoE does not support OCP-MX")
    if quant_dtype is None:
        if block_shape is not None:
            raise ValueError("quantization options require a quantized dtype")
        return A, A_scale
    if quant_dtype == torch.int8:
        if A_scale is not None or block_shape is not None:
            raise NotImplementedError(
                "EVAS INT8 MoE supports dynamic per-token activation scales"
            )
        return quantize_int8(A)
    if quant_dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            f"EVAS MoE does not support {quant_dtype} activations"
        )
    if block_shape is not None and list(block_shape) != [128, 128]:
        raise NotImplementedError(
            "EVAS MoE supports only FP8 weights with block_shape=[128, 128]"
        )
    if A.dtype == torch.float8_e4m3fn:
        if A_scale is None:
            raise ValueError("pre-quantized FP8 activations require A_scale")
        return A, A_scale
    if A_scale is not None:
        raise NotImplementedError("fixed FP8 activation scales are not supported")
    if block_shape is None:
        if per_act_token_quant:
            raise NotImplementedError(
                "EVAS per-token FP8 without blocks is not supported"
            )
        return _fp8_quantize_per_tensor(A)
    return _fp8_quantize_blockwise(A)


def _check_supported_mode(
    *,
    use_fp8_w8a8,
    use_int8_w8a8,
    use_int8_w8a16,
    use_int4_w4a16,
    ocp_mx_scheme,
    per_channel_quant,
    block_shape,
):
    if ocp_mx_scheme is not None:
        raise NotImplementedError("EVAS MoE does not support OCP-MX")
    modes = (use_fp8_w8a8, use_int8_w8a8, use_int8_w8a16, use_int4_w4a16)
    if sum(bool(value) for value in modes) > 1:
        raise ValueError("MoE quantization modes are mutually exclusive")
    if use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16:
        if not per_channel_quant or block_shape is not None:
            raise NotImplementedError(
                "EVAS integer MoE requires per-channel scales without block quantization"
            )
    elif use_fp8_w8a8:
        if per_channel_quant or (
            block_shape is not None and list(block_shape) != [128, 128]
        ):
            raise NotImplementedError(
                "EVAS FP8 MoE supports per-tensor or block_shape=[128, 128] scales"
            )
    elif per_channel_quant or block_shape is not None:
        raise ValueError("quantization options require quantized weights")


def _validate_fp8_scale(
    scale: Optional[torch.Tensor],
    expected_shape: tuple[int, ...],
    tensor_name: str,
    device: torch.device,
) -> torch.Tensor:
    if scale is None:
        raise ValueError(f"{tensor_name} is required for FP8 W8A8")
    if tuple(scale.shape) != expected_shape:
        raise ValueError(
            f"{tensor_name} must have shape {expected_shape}, got {tuple(scale.shape)}"
        )
    if scale.dtype != torch.float32 or scale.device != device:
        raise ValueError(f"{tensor_name} must be FP32 on {device}")
    return scale


def _empty_on_die(device, shape, dtype, die: int) -> torch.Tensor:
    return torch.ops.lpu.empty_with_format(
        list(shape),
        dtype=dtype,
        device=device,
        split_dim=None,
        die_affinity=die,
    )


def _empty_like_placement(ref: torch.Tensor, shape, dtype):
    if is_double_die_enabled() and ref.split_dim() == -1:
        return _empty_on_die(ref.device, shape, dtype, ref.die_affinity())
    return torch.empty(shape, dtype=dtype, device=ref.device)


@libentry()
@triton.jit(do_not_specialize=["val"])
def _fill_i32_scalar_kernel(out_ptr, val):
    tl.store(out_ptr, val.to(tl.int32))


_NAIVE_PADDED_CACHE: dict[tuple[str, Optional[int], int], torch.Tensor] = {}


def _naive_padded_tensor(
    value: int,
    device: torch.device,
    die: Optional[int] = None,
) -> torch.Tensor:
    """Return a capture-safe 1-element int32 tensor holding ``value``.

    ``torch_lpu`` backs scalar ``torch.full`` / ``fill_`` with a shared staging
    slot that later eager ``torch.zeros`` / ``fill_`` calls overwrite, causing
    captured ``LPUGraph`` replays to read ``0`` instead of ``value``. Caching an
    immutable tensor populated outside capture eliminates both the staging bug
    and per-layer allocations; any capture-time miss uses an immediate Triton
    scalar store instead of host-staged ``fill_``.
    """
    val = int(value)
    use_die = die if (die is not None and is_double_die_enabled()) else None
    key = (str(device), use_die, val)
    cached = _NAIVE_PADDED_CACHE.get(key)
    if cached is not None:
        return cached

    capturing = is_stream_capturing(device)
    if use_die is not None:
        buf = _empty_on_die(device, (1,), torch.int32, use_die)
    else:
        buf = torch.empty((1,), dtype=torch.int32, device=device)

    if capturing:
        if use_die is not None:
            with die_affinity(use_die):
                _fill_i32_scalar_kernel[(1,)](buf, val, num_warps=1)
        else:
            _fill_i32_scalar_kernel[(1,)](buf, val, num_warps=1)
        return buf

    buf.fill_(val)
    if len(_NAIVE_PADDED_CACHE) < 256:
        _NAIVE_PADDED_CACHE[key] = buf
    return buf


def _moe_gather_sorted_inputs(
    a_t: torch.Tensor,
    a_scale_t: Optional[torch.Tensor],
    topk_weights_t: Optional[torch.Tensor],
    sorted_ids_t: torch.Tensor,
    padded_t: torch.Tensor,
    num_valid_tokens: int,
    top_k: int,
    per_tensor_fp8: bool = False,
    *,
    a_sorted_out: Optional[torch.Tensor] = None,
    a_scale_backing_out: Optional[torch.Tensor] = None,
    tw_sorted_out: Optional[torch.Tensor] = None,
):
    """Gather activations, column-major scales, and weights into sorted order in 1 launch."""
    EM = sorted_ids_t.size(0)
    K = a_t.size(1)
    a_sorted = (
        a_sorted_out
        if a_sorted_out is not None
        else _empty_like_placement(a_t, (EM, K), a_t.dtype)
    )
    if a_t.dtype == torch.float8_e4m3fn:
        a_view = a_t.view(torch.uint8)
        out_view = a_sorted.view(torch.uint8)
        max_block_k = 2048
    else:
        a_view = a_t
        out_view = a_sorted
        max_block_k = 1024
    block_k = min(max_block_k, max(16, triton.next_power_of_2(K)))
    rows_per_prog = 8 if EM >= 64 else 1

    has_scale = a_scale_t is not None and not per_tensor_fp8
    has_weights = topk_weights_t is not None
    a_scale_sorted = a_scale_t
    a_scale_backing = sorted_ids_t
    tw_sorted = topk_weights_t
    if has_scale:
        num_scales = a_scale_t.size(1)
        # Allocate column-major [NUM_SCALES, EM] so GEMM1 loads a_scale unit-stride.
        a_scale_backing = (
            a_scale_backing_out
            if a_scale_backing_out is not None
            else _empty_like_placement(a_scale_t, (num_scales, EM), a_scale_t.dtype)
        )
        a_scale_sorted = a_scale_backing.t()
        block_s = max(16, triton.next_power_of_2(num_scales))
        stride_asm = a_scale_t.stride(0)
    else:
        num_scales = 1
        block_s = 16
        stride_asm = 0
    if has_weights:
        tw_sorted = (
            tw_sorted_out
            if tw_sorted_out is not None
            else _empty_like_placement(topk_weights_t, (EM,), topk_weights_t.dtype)
        )

    _moe_gather_sorted_all_kernel[
        (triton.cdiv(K, block_k), triton.cdiv(EM, rows_per_prog))
    ](
        a_view,
        out_view,
        a_scale_t if has_scale else sorted_ids_t,
        a_scale_backing,
        topk_weights_t if has_weights else sorted_ids_t,
        tw_sorted if has_weights else sorted_ids_t,
        sorted_ids_t,
        padded_t,
        EM,
        num_valid_tokens,
        K=K,
        top_k=top_k,
        stride_am=a_view.stride(0),
        stride_om=out_view.stride(0),
        stride_asm=stride_asm,
        NUM_SCALES=num_scales,
        BLOCK_K=block_k,
        BLOCK_S=block_s,
        ROWS_PER_PROG=rows_per_prog,
        HAS_SCALE=has_scale,
        HAS_WEIGHTS=has_weights,
        num_warps=1,
        num_stages=1,
    )
    return a_sorted, a_scale_sorted, tw_sorted


def _moe_gather_sum_dual(
    down0: torch.Tensor,
    inv0: torch.Tensor,
    down1: torch.Tensor,
    inv1: torch.Tensor,
    output: torch.Tensor,
    top_k: int,
) -> None:
    """Fused dual-die unpermute + FP32 top-K sum from sorted per-die GEMM2 outputs."""
    num_tokens, hidden_size = output.shape
    if num_tokens == 0 or hidden_size == 0:
        return
    block_h = min(1024, max(128, triton.next_power_of_2(hidden_size)))
    _moe_gather_sum_dual_kernel[(triton.cdiv(hidden_size, block_h), num_tokens)](
        down0,
        inv0,
        down1,
        inv1,
        output,
        num_tokens,
        H=hidden_size,
        TOP_K=top_k,
        stride_d0=down0.stride(0),
        stride_d1=down1.stride(0),
        stride_om=output.stride(0),
        BLOCK_H=block_h,
        num_warps=1,
        num_stages=1,
    )


def _moe_sum_dual_naive(
    down0: torch.Tensor,
    down1: torch.Tensor,
    expert_ids: torch.Tensor,
    output: torch.Tensor,
    e0: int,
    e_total: int,
    top_k: int,
) -> None:
    """Fused dual-die top-K reduction for unaligned/naive [tokens, top_k, H] outputs."""
    num_tokens, hidden_size = output.shape
    if num_tokens == 0 or hidden_size == 0:
        return
    block_h = min(1024, max(128, triton.next_power_of_2(hidden_size)))
    _moe_sum_dual_naive_kernel[(triton.cdiv(hidden_size, block_h), num_tokens)](
        down0,
        down1,
        expert_ids,
        output,
        num_tokens,
        e0,
        e_total,
        H=hidden_size,
        TOP_K=top_k,
        stride_d0_m=down0.stride(0),
        stride_d0_k=down0.stride(1),
        stride_d1_m=down1.stride(0),
        stride_d1_k=down1.stride(1),
        stride_om=output.stride(0),
        BLOCK_H=block_h,
        num_warps=1,
        num_stages=1,
    )


def _moe_gather_sum(
    down_sorted: torch.Tensor,
    output: torch.Tensor,
    inv_sorted_pos: torch.Tensor,
    top_k: int,
) -> None:
    """Fused unpermute + top-K sum from sorted GEMM2 output directly into output."""
    num_tokens, hidden_size = output.shape
    if num_tokens == 0 or hidden_size == 0:
        return
    block_h = min(1024, max(128, triton.next_power_of_2(hidden_size)))
    _moe_gather_sum_kernel[(triton.cdiv(hidden_size, block_h), num_tokens)](
        down_sorted,
        output,
        inv_sorted_pos,
        num_tokens,
        H=hidden_size,
        TOP_K=top_k,
        stride_dm=down_sorted.stride(0),
        stride_om=output.stride(0),
        BLOCK_H=block_h,
        num_warps=1,
        num_stages=1,
    )


def _moe_unpermute_rows(
    src_t: torch.Tensor,
    dst_t: torch.Tensor,
    sorted_ids_t: torch.Tensor,
    padded_t: torch.Tensor,
    num_valid_tokens: int,
) -> None:
    """Scatter sorted GEMM2 output rows back into [tokens * topk, width] via row DMA."""
    EM = sorted_ids_t.size(0)
    src_2d = src_t.reshape(EM, -1)
    dst_2d = dst_t.reshape(num_valid_tokens, -1)
    width = src_2d.size(1)
    block_w = min(512, max(16, triton.next_power_of_2(width)))
    _moe_unpermute_rows_kernel[(triton.cdiv(width, block_w), EM)](
        src_2d,
        dst_2d,
        sorted_ids_t,
        padded_t,
        width,
        num_valid_tokens,
        src_2d.stride(0),
        dst_2d.stride(0),
        BLOCK_W=block_w,
        num_warps=1,
        num_stages=1,
    )


def invoke_fused_moe_triton_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    B_scale: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    block_shape: Optional[list[int]] = None,
    B_bias: torch.Tensor | None = None,
    FUSE_SILU: bool = False,
    direct_sum: bool = False,
    out_top_k: int = 1,
    die1_tensors: Optional[tuple] = None,
    gemm_stage: str | None = None,
    presorted_a: bool = False,
    presorted_c: bool = False,
    num_valid_tokens_override: Optional[int] = None,
    filter_expert_range: bool = False,
    expert_offset: int = 0,
    local_num_experts: int = 0,
    swiglu_limit_override: Optional[float] = None,
    c_scale: Optional[torch.Tensor] = None,
    fuse_fp8_out: bool = False,
    single_die_dispatch: bool = False,
) -> None:
    """Launch an EVAS MoE projection kernel.

    FP8 inputs use ``torch.float8_e4m3fn``. ``A_scale`` is
    per-token-per-128-channel ``[M, ceil(K / 128)]`` and ``B_scale`` is
    ``[E, ceil(N / 128), ceil(K / 128)]``.

    Standalone double-die calls require explicit gemm_stage and ordinary logical
    inputs (not packed mirrors). C must already have the output-feature layout:
    gemm1 fused: [M * top_k, I], split_dim=1;
    gemm1 unfused: [M * top_k, 2, I], split_dim=2;
    gemm2: [M, routes_per_token, H], split_dim=2, with top_k=1.
    Config tile sizes apply to each local shard. No output copy/re-layout is done.
    die1_tensors bypasses preparation for callers supplying local operands.
    """
    logger.debug("GEMS_EVAS INVOKE_FUSED_MOE_TRITON_KERNEL")
    _check_supported_mode(
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=None,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
    )
    if sorted_token_ids is not None and sorted_token_ids.dtype != torch.int32:
        sorted_token_ids = cast_tensor(sorted_token_ids, torch.int32)
    if expert_ids is not None and expert_ids.dtype != torch.int32:
        expert_ids = cast_tensor(expert_ids, torch.int32)
    if (
        num_tokens_post_padded is not None
        and num_tokens_post_padded.dtype != torch.int32
    ):
        num_tokens_post_padded = cast_tensor(num_tokens_post_padded, torch.int32)

    prepare_dual = (
        is_double_die_enabled()
        and die1_tensors is None
        and not filter_expert_range
        and not single_die_dispatch
    )
    gemm_stage_explicit = gemm_stage is not None
    standalone_logical_dual = False
    if gemm_stage is None:
        if prepare_dual:
            if (
                not FUSE_SILU
                and A.dim() == 2
                and B.dim() == 3
                and A.size(1) == B.size(2)
                and C.dim() == 3
                and C.size(2) == B.size(1)
                and C.size(0) * C.size(1) == A.size(0) * top_k
            ):
                standalone_logical_dual = True
                gemm_stage = "gemm2"
            else:
                raise ValueError(
                    "standalone double-die MoE requires explicit gemm_stage"
                )
        else:
            gemm_stage = "gemm2"
    if gemm_stage not in ("gemm1", "gemm2"):
        raise ValueError(f"Unsupported MoE GEMM stage: {gemm_stage}")
    if FUSE_SILU and gemm_stage != "gemm1":
        raise ValueError("FUSE_SILU is only valid for the Gate/Up projection")
    if use_fp8_w8a8:
        if A.dtype != torch.float8_e4m3fn or B.dtype != torch.float8_e4m3fn:
            raise ValueError("FP8 inputs must use torch.float8_e4m3fn")
        if block_shape is None:
            group_n = group_k = 128
            if A_scale is None or A_scale.numel() != 1:
                raise ValueError("per-tensor FP8 A_scale must contain one value")
            A_scale = _validate_fp8_scale(
                A_scale.reshape(1, 1), (1, 1), "A_scale", A.device
            )
            B_scale = _validate_fp8_scale(
                B_scale, (B.size(0), 1, 1), "B_scale", B.device
            )
        else:
            group_n, group_k = block_shape
            A_scale = _validate_fp8_scale(
                A_scale,
                (A.size(0), triton.cdiv(A.size(1), group_k)),
                "A_scale",
                A.device,
            )
            B_scale = _validate_fp8_scale(
                B_scale,
                (
                    B.size(0),
                    triton.cdiv(B.size(1), group_n),
                    triton.cdiv(B.size(2), group_k),
                ),
                "B_scale",
                B.device,
            )
    elif use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16:
        group_n = group_k = 0
        if B.dtype != torch.int8:
            raise ValueError("integer MoE weights must use int8 containers")
        B_scale = _validate_fp8_scale(B_scale, tuple(B.shape[:2]), "B_scale", A.device)
        if use_int8_w8a8:
            if A.dtype != torch.int8:
                raise ValueError("INT8 W8A8 activations must use int8")
            A_scale = _validate_fp8_scale(A_scale, (A.size(0), 1), "A_scale", A.device)
        elif A_scale is not None:
            raise ValueError("weight-only MoE does not use activation scales")
    else:
        group_n = group_k = 0
        if A_scale is not None or B_scale is not None:
            raise ValueError("quantization scales require use_fp8_w8a8=True")
    if topk_weights is None and mul_routed_weight:
        raise ValueError("topk_weights is required when mul_routed_weight=True")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if topk_weights is not None and topk_weights.stride(-1) != 1:
        raise ValueError("topk_weights must be contiguous in its last dimension")
    if sorted_token_ids is not None and sorted_token_ids.stride(0) != 1:
        raise ValueError("sorted_token_ids must be contiguous")
    if direct_sum:
        raise NotImplementedError("EVAS simplified MoE does not support direct_sum")

    launch_config = config.copy()
    launch_config.pop("INT32_DOWN", None)
    launch_config["SPLIT_K"] = 1
    block_size_k = launch_config.pop("BLOCK_SIZE_K")
    swap_ab = launch_config.pop("SWAP_AB", False)
    if use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16:
        swap_ab = False
    pair_gate_up_dot = launch_config.pop("PAIR_GATE_UP_DOT", FUSE_SILU)
    block_size_n = launch_config["BLOCK_SIZE_N"]
    if not gemm_stage_explicit and use_fp8_w8a8:
        if block_size_k > group_k or group_k % block_size_k != 0:
            block_size_k = _largest_power_of_two_divisor(
                group_k, min(block_size_k, group_k)
            )
        if block_size_n > group_n or group_n % block_size_n != 0:
            cand_n = _largest_power_of_two_divisor(group_n, min(block_size_n, group_n))
            if cand_n >= 16:
                block_size_n = cand_n
                launch_config["BLOCK_SIZE_N"] = block_size_n
    if use_fp8_w8a8:
        if block_size_k > group_k or group_k % block_size_k != 0:
            raise ValueError("FP8 BLOCK_SIZE_K must divide the 128-element scale block")
        if block_size_n > group_n or group_n % block_size_n != 0:
            raise ValueError("FP8 BLOCK_SIZE_N must divide the 128-element scale block")

    copy_back_dest: Optional[torch.Tensor] = None
    copy_back_src: Optional[torch.Tensor] = None
    if prepare_dual:
        if A.dim() != 2 or B.dim() != 3 or A.size(1) != B.size(2):
            raise ValueError("MoE requires A=[rows,K] and B=[experts,N,K]")
        gated = gemm_stage == "gemm1"
        routes = A.size(0) * top_k
        width = B.size(1)
        # Equal local extents and group-aligned paired scales are required by
        # the shared-stride dual-die launcher.
        grouped_n = (
            use_fp8_w8a8 and block_shape is not None and (gated or width > group_n)
        )
        alignment = (4 if gated else 2) * (group_n if grouped_n else 1)
        if standalone_logical_dual:
            if routes == 0:
                return
            dual_local_n = width // 2
            dual_bn = block_size_n
            if width > 0 and width % alignment == 0:
                if dual_local_n % dual_bn != 0 or dual_bn > _EVAS_MAX_BLOCK_SIZE_N:
                    max_bn = min(
                        dual_bn, group_n if use_fp8_w8a8 else _EVAS_MAX_BLOCK_SIZE_N
                    )
                    dual_bn = _largest_power_of_two_divisor(dual_local_n, max_bn)
            can_dual_col = (
                width > 0
                and width % alignment == 0
                and dual_bn >= 16
                and dual_local_n % dual_bn == 0
                and (
                    not use_fp8_w8a8 or (dual_bn <= group_n and group_n % dual_bn == 0)
                )
            )
            if not can_dual_col:
                import torch_lpu

                sd_config = config.copy()
                sd_config.pop("INT32_DOWN", None)
                sd_bn = sd_config["BLOCK_SIZE_N"]
                max_sd_bn = min(
                    sd_bn, group_n if use_fp8_w8a8 else _EVAS_MAX_BLOCK_SIZE_N
                )
                if width % sd_bn != 0 or sd_bn > max_sd_bn:
                    cand_sd = _largest_power_of_two_divisor(width, max_sd_bn)
                    if cand_sd >= 16:
                        sd_config["BLOCK_SIZE_N"] = cand_sd
                sd_config["BLOCK_SIZE_K"] = block_size_k
                with torch_lpu.lpu.SingleDieMode(die_affinity=0):
                    a_d0 = copy_to_die(A, 0)
                    b_d0 = copy_to_die(B, 0)
                    c_d0 = _empty_on_die(C.device, tuple(C.shape), C.dtype, 0)
                    a_scale_d0 = None if A_scale is None else copy_to_die(A_scale, 0)
                    b_scale_d0 = None if B_scale is None else copy_to_die(B_scale, 0)
                    b_bias_d0 = None if B_bias is None else copy_to_die(B_bias, 0)
                    tw_d0 = (
                        None if topk_weights is None else copy_to_die(topk_weights, 0)
                    )
                    sids_d0 = (
                        None
                        if sorted_token_ids is None
                        else copy_to_die(sorted_token_ids, 0)
                    )
                    eids_d0 = None if expert_ids is None else copy_to_die(expert_ids, 0)
                    padded_d0 = (
                        None
                        if num_tokens_post_padded is None
                        else copy_to_die(num_tokens_post_padded, 0)
                    )
                    invoke_fused_moe_triton_kernel(
                        a_d0,
                        b_d0,
                        c_d0,
                        a_scale_d0,
                        b_scale_d0,
                        tw_d0,
                        sids_d0,
                        eids_d0,
                        padded_d0,
                        mul_routed_weight,
                        top_k,
                        sd_config,
                        compute_type,
                        use_fp8_w8a8=use_fp8_w8a8,
                        use_int8_w8a8=use_int8_w8a8,
                        use_int8_w8a16=use_int8_w8a16,
                        use_int4_w4a16=use_int4_w4a16,
                        per_channel_quant=per_channel_quant,
                        block_shape=block_shape,
                        B_bias=b_bias_d0,
                        FUSE_SILU=False,
                        direct_sum=direct_sum,
                        out_top_k=out_top_k,
                        gemm_stage="gemm2",
                        single_die_dispatch=True,
                    )
                # Restore the original placement before copying to a split C.
                if not is_stream_capturing(C.device):
                    torch.lpu.synchronize()  # allow-torch-compute
                C.copy_(c_d0)
                return
            block_size_n = dual_bn
            launch_config["BLOCK_SIZE_N"] = block_size_n
            copy_back_dest = C
            copy_back_src = torch.ops.lpu.empty_with_format(
                [C.size(0), C.size(1), width],
                dtype=C.dtype,
                device=C.device,
                split_dim=2,
            )
            C = copy_back_src
        if width <= 0 or width % alignment:
            raise ValueError(
                f"dual-die {gemm_stage} N must be divisible by {alignment}"
            )
        local_n = width // (4 if FUSE_SILU else 2)
        if local_n % block_size_n:
            raise ValueError("local output width must be divisible by BLOCK_SIZE_N")
        if gated:
            expected = (routes, width // 2) if FUSE_SILU else (routes, 2, width // 2)
            if tuple(C.shape) != expected:
                raise ValueError(f"{gemm_stage} C must have shape {expected}")
        elif (
            (not standalone_logical_dual and top_k != 1)
            or C.dim() != 3
            or C.size(2) != width
            or C.size(0) * C.size(1) != routes
        ):
            raise ValueError("gemm2 requires top_k=1 and C=[tokens,routes_per_token,N]")
        if C.split_dim() != C.dim() - 1:
            raise ValueError("C must be sharded along its last (output-feature) axis")
        tensors = (
            B,
            C,
            A_scale,
            B_scale,
            B_bias,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
        )
        if any(x is not None and x.device != A.device for x in tensors):
            raise ValueError("all MoE operands must be on the same device")
        if B_bias is not None and tuple(B_bias.shape) != tuple(B.shape[:2]):
            raise ValueError("B_bias must have shape [experts,N]")
        if routes == 0:
            return
        unzip = torch.ops.lpu.unzip_double_die_tensor
        outputs = unzip(C)
        if any(not x.is_contiguous() for x in outputs):
            raise ValueError("C shards must be contiguous")
        outputs = tuple(x.view(routes, 1, local_n) for x in outputs)
        operands = [
            replicate_to_dies(A),
            _moe_weight_shards(B, gated=gated),
            outputs,
            _moe_weight_shards(B_bias, gated=gated),
            (None, None) if A_scale is None else replicate_to_dies(A_scale),
            _moe_weight_shards(
                B_scale, gated=gated, broadcast_single_group=use_fp8_w8a8
            ),
        ]
        operands.extend(
            (None, None) if x is None else replicate_to_dies(x)
            for x in (
                topk_weights,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
            )
        )
        for left, right in operands:
            if left is not None and (
                left.shape != right.shape or left.stride() != right.stride()
            ):
                raise ValueError(
                    "dual-die operands must have equal local shapes and strides"
                )
        die0, die1_tensors = [tuple(pair[d] for pair in operands) for d in (0, 1)]
        (
            A,
            B,
            C,
            B_bias,
            A_scale,
            B_scale,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
        ) = die0

    num_tokens = (
        num_valid_tokens_override
        if num_valid_tokens_override is not None
        else A.size(0) * top_k
    )
    if sorted_token_ids is None:
        EM = num_tokens * config["BLOCK_SIZE_M"]
    else:
        EM = sorted_token_ids.size(0)
        if not presorted_a and not presorted_c and A.size(0) < config["BLOCK_SIZE_M"]:
            EM = min(EM, num_tokens * config["BLOCK_SIZE_M"])

    if FUSE_SILU and B.size(1) % 2 != 0:
        raise ValueError(f"Gate/Up width must be even, got {B.size(1)}")
    actual_N = B.size(1) // 2 if FUSE_SILU else B.size(1)
    if not gemm_stage_explicit and not prepare_dual:
        max_bn = min(block_size_n, group_n if use_fp8_w8a8 else _EVAS_MAX_BLOCK_SIZE_N)
        if actual_N % block_size_n != 0 or block_size_n > max_bn:
            cand_n = _largest_power_of_two_divisor(actual_N, max_bn)
            if cand_n >= 16:
                block_size_n = cand_n
                launch_config["BLOCK_SIZE_N"] = block_size_n
    if actual_N % block_size_n != 0:
        raise ValueError(
            f"EVAS simplified MoE requires N={actual_N} divisible by "
            f"BLOCK_SIZE_N={block_size_n}"
        )

    if FUSE_SILU:
        swap_ab = False
        if swiglu_limit_override is not None:
            launch_config["SWIGLU_LIMIT"] = swiglu_limit_override
        else:
            launch_config["SWIGLU_LIMIT"] = (
                _DEEPSEEK_V4_SWIGLU_LIMIT
                if die1_tensors is None
                and not filter_expert_range
                and not single_die_dispatch
                and not use_fp8_w8a8
                else 0.0
            )
    else:
        pair_gate_up_dot = False

    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(actual_N, META["BLOCK_SIZE_N"]),
    )
    kernel = (
        fused_moe_gate_up_kernel if gemm_stage == "gemm1" else fused_moe_down_kernel
    )

    def _launch_shard(shard_tensors):
        (
            a_t,
            b_t,
            c_t,
            b_bias_t,
            a_scale_t,
            b_scale_t,
            topk_weights_t,
            sorted_token_ids_t,
            expert_ids_t,
            num_tokens_post_padded_t,
        ) = shard_tensors
        kernel[grid](
            a_t,
            b_t,
            c_t,
            b_bias_t,
            a_scale_t,
            b_scale_t,
            topk_weights_t,
            sorted_token_ids_t,
            expert_ids_t,
            num_tokens_post_padded_t,
            b_t.size(1),
            b_t.size(2),
            EM,
            num_tokens,
            a_t.stride(0),
            a_t.stride(1),
            b_t.stride(0),
            b_t.stride(2),
            b_t.stride(1),
            c_t.stride(1),
            c_t.stride(2),
            (
                a_scale_t.stride(0)
                if a_scale_t is not None and not (use_fp8_w8a8 and block_shape is None)
                else 0
            ),
            (
                a_scale_t.stride(1)
                if a_scale_t is not None and not (use_fp8_w8a8 and block_shape is None)
                else 0
            ),
            b_scale_t.stride(0) if b_scale_t is not None else 0,
            (
                b_scale_t.stride(2)
                if b_scale_t is not None
                and b_scale_t.ndim == 3
                and not (use_fp8_w8a8 and block_shape is None)
                else 0
            ),
            (
                b_scale_t.stride(1)
                if b_scale_t is not None and not (use_fp8_w8a8 and block_shape is None)
                else 0
            ),
            b_bias_t.stride(0) if b_bias_t is not None else 0,
            b_bias_t.stride(1) if b_bias_t is not None else 0,
            group_n,
            group_k,
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            top_k=top_k,
            compute_type=compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16 or use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            naive_block_assignment=sorted_token_ids_t is None,
            HAS_BIAS=b_bias_t is not None,
            BLOCK_SIZE_K=block_size_k,
            SWAP_AB=swap_ab,
            K_DIVISIBLE_BY_BLOCK_K=b_t.size(2) % block_size_k == 0,
            N_DIVISIBLE_BY_BLOCK_N=True,
            PAIR_GATE_UP_DOT=pair_gate_up_dot,
            DIRECT_SUM=direct_sum,
            OUT_TOP_K=out_top_k,
            FUSE_SILU=FUSE_SILU,
            PRESORTED_A=presorted_a,
            PRESORTED_C=presorted_c,
            FILTER_EXPERT_RANGE=filter_expert_range,
            expert_offset=expert_offset,
            local_num_experts=local_num_experts,
            c_scale_ptr=c_scale,
            stride_csm=c_scale.stride(0) if c_scale is not None else 0,
            stride_csn=c_scale.stride(1) if c_scale is not None else 0,
            FUSE_FP8_OUT=fuse_fp8_out,
            **launch_config,
        )

    die0_tensors = (
        A,
        B,
        C,
        B_bias,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
    )
    if die1_tensors is not None:
        can_parallel = (
            is_double_die_enabled()
            and c_scale is None
            and all(
                t is None or (t.device.type == "lpu" and t.split_dim() == -1)
                for group in (die0_tensors, die1_tensors)
                for t in group
            )
        )
        if can_parallel:
            device_idx = 0 if A.device.index is None else int(A.device.index)
            with dual_die_parallel(device_idx):
                with die_affinity(0):
                    _launch_shard(die0_tensors)
                with die_affinity(1):
                    _launch_shard(die1_tensors)
        else:
            _launch_shard(die0_tensors)
            _launch_shard(die1_tensors)
    else:
        _launch_shard(die0_tensors)

    if copy_back_dest is not None and copy_back_src is not None:
        # Complete both shards before Torch reads the temporary allocation.
        if not is_stream_capturing(copy_back_dest.device):
            torch.lpu.synchronize()  # allow-torch-compute
        copy_back_dest.copy_(copy_back_src)


def dispatch_fused_moe_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    B_scale: Optional[torch.Tensor],
    B_zp: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    per_channel_quant: bool,
    block_shape: Optional[list[int]] = None,
    B_bias: Optional[torch.Tensor] = None,
    FUSE_SILU: bool = False,
    direct_sum: bool = False,
    out_top_k: int = 1,
    gemm_stage: str | None = None,
    presorted_a: bool = False,
    presorted_c: bool = False,
    num_valid_tokens_override: Optional[int] = None,
    filter_expert_range: bool = False,
    expert_offset: int = 0,
    local_num_experts: int = 0,
    swiglu_limit_override: Optional[float] = None,
    c_scale: Optional[torch.Tensor] = None,
    fuse_fp8_out: bool = False,
    single_die_dispatch: bool = False,
) -> None:
    """Dispatch through the EVAS projection-kernel pair."""
    logger.debug("GEMS_EVAS DISPATCH_FUSED_MOE_KERNEL")
    if B_zp is not None:
        raise NotImplementedError("EVAS simplified MoE does not support zero points")
    invoke_fused_moe_triton_kernel(
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        top_k,
        config,
        compute_type,
        use_fp8_w8a8,
        use_int8_w8a8,
        use_int8_w8a16,
        use_int4_w4a16,
        per_channel_quant,
        block_shape,
        B_bias,
        FUSE_SILU=FUSE_SILU,
        direct_sum=direct_sum,
        out_top_k=out_top_k,
        gemm_stage=gemm_stage,
        presorted_a=presorted_a,
        presorted_c=presorted_c,
        num_valid_tokens_override=num_valid_tokens_override,
        filter_expert_range=filter_expert_range,
        expert_offset=expert_offset,
        local_num_experts=local_num_experts,
        swiglu_limit_override=swiglu_limit_override,
        c_scale=c_scale,
        fuse_fp8_out=fuse_fp8_out,
        single_die_dispatch=single_die_dispatch,
    )


def _compute_type(dtype: torch.dtype) -> tl.dtype:
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float16:
        return tl.float16
    if dtype == torch.float32:
        return tl.float32
    raise ValueError(f"Unsupported compute_type: {dtype}")


def _validate_fused_experts_inputs(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    w1_bias: Optional[torch.Tensor],
    w2_bias: Optional[torch.Tensor],
    use_fp8_w8a8: bool,
    integer_weights: bool = False,
) -> None:
    if hidden_states.dim() != 2 or w1.dim() != 3 or w2.dim() != 3:
        raise ValueError("hidden_states must be 2D and MoE weights must be 3D")
    if topk_weights.size() != topk_ids.size() or topk_ids.dim() != 2:
        raise ValueError("topk_weights and topk_ids must have the same 2D shape")
    if topk_ids.size(0) != hidden_states.size(0) or topk_ids.size(1) == 0:
        raise ValueError("topk routing shape does not match hidden_states")
    if topk_weights.stride(-1) != 1:
        raise ValueError("topk_weights must be contiguous in its last dimension")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_ids must use an integer dtype")
    if not hidden_states.is_contiguous():
        raise ValueError("hidden_states must be contiguous")
    if w1.stride(-1) != 1 or w2.stride(-1) != 1:
        raise ValueError("the last weight dimension must be contiguous")
    if hidden_states.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported hidden_states dtype: {hidden_states.dtype}")
    if use_fp8_w8a8:
        if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
            raise ValueError("FP8 weights must use torch.float8_e4m3fn")
    elif integer_weights:
        if w1.dtype != torch.int8 or w2.dtype != torch.int8:
            raise ValueError("integer MoE weights must use int8 containers")
    elif w1.dtype != hidden_states.dtype or w2.dtype != hidden_states.dtype:
        raise ValueError("non-quantized MoE weights must match hidden_states dtype")
    tensors = (w1, w2, topk_weights, topk_ids)
    if any(tensor.device != hidden_states.device for tensor in tensors):
        raise ValueError("all MoE tensors must be on the same device")
    if hidden_states.size(1) != w1.size(2):
        raise ValueError("hidden size does not match the Gate/Up input dimension")
    if w1.size(1) % 2 != 0:
        raise ValueError("Gate/Up output dimension must be even")
    if w1.size(0) != w2.size(0):
        raise ValueError("Gate/Up and Down must have the same local expert count")
    if w2.size(2) != w1.size(1) // 2 or w2.size(1) != hidden_states.size(1):
        raise ValueError("Down weight shape is incompatible with Gate/Up")
    if expert_map is None and global_num_experts not in (-1, w1.size(0)):
        raise ValueError(
            "global_num_experts requires expert_map for expert parallelism"
        )
    if expert_map is not None:
        if expert_map.dim() != 1 or expert_map.device != hidden_states.device:
            raise ValueError("expert_map must be a 1D tensor on the input device")
        if global_num_experts not in (-1, expert_map.numel()):
            raise ValueError("global_num_experts must match expert_map length")
    if w1_bias is not None:
        if w1_bias.shape != w1.shape[:2] or w1_bias.device != hidden_states.device:
            raise ValueError("w1_bias must have shape [num_experts, gate_up_width]")
    if w2_bias is not None:
        if w2_bias.shape != w2.shape[:2] or w2_bias.device != hidden_states.device:
            raise ValueError("w2_bias must have shape [num_experts, hidden_size]")


def _moe_replicate(tensor: torch.Tensor) -> torch.Tensor:
    """LPU all-gather: each die owns one complete copy, packed along dim 0."""
    if tensor.split_dim() < 0:
        # LPU cat in double-die mode requires double-die inputs. Passing
        # single-die routing metadata directly copies only its first half.
        tensor = torch.ops.lpu.clone_with_split_dim(tensor, split_dim=0)
    shape = list(tensor.shape)
    shape[0] *= 2
    replicated = torch.ops.lpu.empty_with_format(
        shape, dtype=tensor.dtype, device=tensor.device, split_dim=0
    )
    # Native LPU cat copies both feature shards into each die's row half.
    torch.cat((tensor, tensor), dim=0, out=replicated)  # allow-torch-compute
    return replicated


@triton.jit(do_not_specialize=["numel"])
def _moe_copy_routing_ids_kernel(
    source, destination, numel, WORD_STRIDE: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(source + offsets * WORD_STRIDE, mask=offsets < numel, other=0)
    tl.store(destination + offsets, values, mask=offsets < numel)


def _moe_copy_routing_ids(tensor):
    """Preserve routing values using a local i32 word copy, including i64 inputs."""
    result = torch.empty(tensor.shape, dtype=torch.int32, device=tensor.device)
    if tensor.numel():
        assert tensor.is_contiguous()
        # Native vector i64 loads advance by i32 words. A zero-copy dtype
        # view gives the kernel the low word of every real i64 element.
        words = tensor.view(torch.int32) if tensor.dtype == torch.int64 else tensor
        word_stride = 2 if tensor.dtype == torch.int64 else 1
        _moe_copy_routing_ids_kernel[(triton.cdiv(tensor.numel(), 256),)](
            words,
            result,
            tensor.numel(),
            WORD_STRIDE=word_stride,
            BLOCK=256,
            num_warps=1,
        )
    return result


def _moe_chunked_weight_reshard(tensor, split_dim, chunk_bytes=64 * 1024 * 1024):
    """Preserve expert order and destination ownership with bounded clone inputs."""
    assert tensor.split_dim() == 0 and split_dim in (1, 2)
    destination = torch.ops.lpu.empty_with_format(
        list(tensor.shape),
        dtype=tensor.dtype,
        device=tensor.device,
        split_dim=split_dim,
    )
    destination_shards = torch.ops.lpu.unzip_double_die_tensor(destination)
    source_shards = torch.ops.lpu.unzip_double_die_tensor(tensor)
    expert_bytes = tensor.numel() // tensor.shape[0] * tensor.element_size()
    experts_per_chunk = max(1, chunk_bytes // expert_bytes)
    global_start = 0
    for source in source_shards:
        source = source.view(source.shape[0], *tensor.shape[1:])
        for local_start in range(0, source.shape[0], experts_per_chunk):
            count = min(experts_per_chunk, source.shape[0] - local_start)
            source_chunk = source.narrow(0, local_start, count)
            temporary = torch.ops.lpu.clone_with_split_dim(
                source_chunk, split_dim=split_dim
            )
            temporary_shards = torch.ops.lpu.unzip_double_die_tensor(temporary)
            for target, piece in zip(destination_shards, temporary_shards):
                target.narrow(0, global_start + local_start, count).copy_(piece)
            del temporary_shards, temporary
        global_start += source.shape[0]
    assert global_start == tensor.shape[0]
    return destination


def _moe_weight_shards(
    tensor: Optional[torch.Tensor],
    gated: bool = False,
    broadcast_single_group: bool = False,
):
    """Shard weights and their scales/biases along output features."""
    if tensor is None:
        return (None, None)
    if broadcast_single_group and tensor.size(1) == 1:
        ready = prepared_dual_replicas(tensor)
        if ready is not None:
            return ready
        return torch.ops.lpu.unzip_double_die_tensor(_moe_replicate(tensor))
    shape = tensor.shape
    if gated:
        # [gate, up] -> [gate0, up0] on die0, [gate1, up1] on die1.
        tensor = tensor.reshape(shape[0], 2, shape[1] // 2, *shape[2:])
    split_dim = 2 if gated else 1
    if tensor.split_dim() != split_dim:
        if (
            tensor.split_dim() == 0
            and tensor.numel() * tensor.element_size() > 64 * 1024 * 1024
        ):
            tensor = _moe_chunked_weight_reshard(tensor, split_dim)
        else:
            tensor = torch.ops.lpu.clone_with_split_dim(tensor, split_dim=split_dim)
    shards = torch.ops.lpu.unzip_double_die_tensor(tensor)
    if gated:
        shards = tuple(x.view(shape[0], shape[1] // 2, *shape[2:]) for x in shards)
    return shards


def _activate_dual_die_gate_up(gate_up):
    rows, _, width = gate_up.shape
    activated = torch.ops.lpu.empty_with_format(
        [rows, width], dtype=gate_up.dtype, device=gate_up.device, split_dim=1
    )
    unzip = torch.ops.lpu.unzip_double_die_tensor
    input_shards = unzip(gate_up)
    output_shards = unzip(activated)
    for die, (source, target) in enumerate(zip(input_shards, output_shards)):
        local = source.view(rows, 2 * target.shape[1])
        with die_affinity(die):
            _launch_moe_activation(local, target, "silu", gated=True)
    return activated


def _reduce_dual_die_down(down, output_shards, begin, end):
    down_shards = torch.ops.lpu.unzip_double_die_tensor(down)
    for die, (source, target) in enumerate(zip(down_shards, output_shards)):
        with die_affinity(die):
            moe_sum(source, target[begin:end])


def _fused_experts_dual_die(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    apply_router_weight_on_input,
    use_fp8_w8a8,
    global_num_experts,
    expert_map,
    w1_scale,
    w2_scale,
    block_shape,
    w1_bias,
    w2_bias,
    fuse_silu,
    use_int8_w8a8=False,
    use_int8_w8a16=False,
    use_int4_w4a16=False,
):
    """Mirror inputs [2*M, ...] -> column-parallel GEMMs -> output [M, H]."""
    import torch_lpu

    # Internal contract: fused_experts_impl has already packed mirror inputs.
    if any(x.split_dim() != 0 for x in (hidden_states, topk_weights, topk_ids)):
        raise ValueError("dual-die MoE requires dim-0-packed mirror hidden and routing")
    if hidden_states.size(0) % 2:
        raise ValueError("dual-die mirror input must have an even packed row count")
    M, H = hidden_states.size(0) // 2, hidden_states.size(1)
    E, fused_n, _ = w1.shape
    intermediate_size = fused_n // 2
    topk = topk_ids.size(1)
    alignment = 128 if use_fp8_w8a8 else 32
    if H % alignment or intermediate_size % alignment:
        raise ValueError(
            f"dual-die MoE requires hidden/intermediate divisible by {alignment}"
        )
    if (
        use_fp8_w8a8
        and block_shape is not None
        and (intermediate_size % 256 or (H > 128 and H % 256))
    ):
        raise ValueError(
            "dual-die block FP8 requires group-aligned Gate/Up and Down shards"
        )
    output = torch.ops.lpu.empty_with_format(
        [M, H], dtype=hidden_states.dtype, device=hidden_states.device, split_dim=1
    )
    if M == 0:
        return output
    s1s = _moe_weight_shards(w1_scale, gated=True, broadcast_single_group=use_fp8_w8a8)
    s2s = _moe_weight_shards(w2_scale, broadcast_single_group=use_fp8_w8a8)
    b1s = _moe_weight_shards(w1_bias, gated=True)
    b2s = _moe_weight_shards(w2_bias)
    quant_dtype = (
        torch.float8_e4m3fn if use_fp8_w8a8 else torch.int8 if use_int8_w8a8 else None
    )
    dtype_str = _get_config_dtype_str(hidden_states.dtype, use_fp8_w8a8)
    compute_type = _compute_type(hidden_states.dtype)
    num_experts = E if global_num_experts == -1 else global_num_experts
    unzip = torch.ops.lpu.unzip_double_die_tensor
    output_shards = unzip(output)
    # Quantize the existing mirror directly; never gather hidden a second time.
    qhidden, a1s = moe_kernel_quantize_input(
        hidden_states, None, quant_dtype, False, block_shape
    )
    hidden_shards = unzip(qhidden)
    hidden_scales = (None, None) if a1s is None else unzip(a1s)
    ids_die0 = unzip(topk_ids)[0]
    routing_weights = unzip(topk_weights)
    prepared_expert_map = prepared_die0(expert_map) if expert_map is not None else None

    for begin in range(0, M, 32768):
        end = min(begin + 32768, M)
        tokens = end - begin
        routes = tokens * topk
        configs = [
            get_default_config(
                tokens, E, width, k, topk, dtype_str, block_shape, gemm_stage="gemm2"
            )
            for width, k in (
                (intermediate_size // 2 if fuse_silu else intermediate_size, H),
                (H // 2, intermediate_size),
            )
        ]
        # Build the routing table once on die0, then replicate for both GEMMs.
        with torch_lpu.lpu.SingleDieMode(die_affinity=0):
            ids = _moe_copy_routing_ids(ids_die0[begin:end])
            if expert_map is None and routes * 4 <= num_experts:
                sorted_ids = None
                experts = ids.reshape(-1)
                padded = _naive_padded_tensor(
                    routes * configs[0]["BLOCK_SIZE_M"],
                    ids.device,
                    die=0,
                )
            else:
                local_map = prepared_expert_map
                if expert_map is not None and local_map is None:
                    local_map = torch.empty(
                        expert_map.shape,
                        dtype=expert_map.dtype,
                        device=expert_map.device,
                    ).copy_(expert_map)
                sorted_ids, experts, padded = moe_align_block_size(
                    ids, configs[0]["BLOCK_SIZE_M"], num_experts, local_map
                )
        routing = [tuple(x[begin:end] for x in routing_weights)] + [
            (None, None) if x is None else unzip(_moe_replicate(x))
            for x in (sorted_ids, experts, padded)
        ]

        def project(
            a_shards,
            weights,
            dest,
            a_scales,
            scales,
            biases,
            stage,
            routing_override=None,
            presorted_a=False,
            presorted_c=False,
        ):
            # Keep only this projection's resharded weight owner alive. Holding
            # both full resharded sets can exhaust memory for large MoE models.
            weights = _moe_weight_shards(weights, gated=stage == 0)
            active_routing = routing if routing_override is None else routing_override
            operands = [
                a_shards,
                weights,
                dest,
                biases,
                a_scales,
                scales,
                *active_routing,
            ]
            die0, die1 = [tuple(pair[d] for pair in operands) for d in (0, 1)]
            # invoke takes bias after block_shape, whereas the kernel ABI
            # places it immediately after C.
            invoke_fused_moe_triton_kernel(
                *die0[:3],
                *die0[4:],
                (
                    apply_router_weight_on_input
                    if stage == 0
                    else not apply_router_weight_on_input
                ),
                topk if stage == 0 else 1,
                configs[stage],
                compute_type,
                use_fp8_w8a8=use_fp8_w8a8,
                use_int8_w8a8=use_int8_w8a8,
                use_int8_w8a16=use_int8_w8a16,
                use_int4_w4a16=use_int4_w4a16,
                per_channel_quant=use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16,
                block_shape=block_shape,
                B_bias=die0[3],
                die1_tensors=die1,
                gemm_stage="gemm1" if stage == 0 else "gemm2",
                FUSE_SILU=fuse_silu and stage == 0,
                presorted_a=presorted_a,
                presorted_c=presorted_c,
                num_valid_tokens_override=(
                    routes if (presorted_a or presorted_c) else None
                ),
            )

        chunk_hidden = tuple(x[begin:end] for x in hidden_shards)
        chunk_scales = tuple(
            (
                None
                if x is None
                else x if use_fp8_w8a8 and block_shape is None else x[begin:end]
            )
            for x in hidden_scales
        )
        use_presorted = sorted_ids is not None and not (
            use_fp8_w8a8 and block_shape is None
        )
        if use_presorted:
            EM = sorted_ids.size(0)
            device_idx = (
                0
                if hidden_states.device.index is None
                else int(hidden_states.device.index)
            )
            a_sorted_outs = [
                _empty_on_die(hidden_states.device, (EM, H), chunk_hidden[d].dtype, d)
                for d in (0, 1)
            ]
            s_backing_outs = [
                (
                    _empty_on_die(
                        hidden_states.device,
                        (chunk_scales[d].size(1), EM),
                        chunk_scales[d].dtype,
                        d,
                    )
                    if chunk_scales[d] is not None
                    else None
                )
                for d in (0, 1)
            ]
            tw_sorted_outs = [
                _empty_on_die(hidden_states.device, (EM,), routing[0][d].dtype, d)
                for d in (0, 1)
            ]
            gathered_pair = [None, None]
            with dual_die_parallel(device_idx):
                for d in (0, 1):
                    with die_affinity(d):
                        gathered_pair[d] = _moe_gather_sorted_inputs(
                            chunk_hidden[d],
                            chunk_scales[d],
                            routing[0][d],
                            routing[1][d],
                            routing[3][d],
                            routes,
                            topk,
                            per_tensor_fp8=False,
                            a_sorted_out=a_sorted_outs[d],
                            a_scale_backing_out=s_backing_outs[d],
                            tw_sorted_out=tw_sorted_outs[d],
                        )
            sorted_a1_shards = (gathered_pair[0][0], gathered_pair[1][0])
            sorted_s1_shards = (gathered_pair[0][1], gathered_pair[1][1])
            sorted_tw_shards = (gathered_pair[0][2], gathered_pair[1][2])
            routing_presorted = [sorted_tw_shards, routing[1], routing[2], routing[3]]
            if fuse_silu:
                activated = torch.ops.lpu.empty_with_format(
                    [EM, intermediate_size],
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                    split_dim=1,
                )
                gate_up_shards = tuple(
                    x.view(EM, 1, intermediate_size // 2) for x in unzip(activated)
                )
                project(
                    sorted_a1_shards,
                    w1,
                    gate_up_shards,
                    sorted_s1_shards,
                    s1s,
                    b1s,
                    0,
                    routing_override=routing_presorted,
                    presorted_a=True,
                    presorted_c=True,
                )
            else:
                gate_up = torch.ops.lpu.empty_with_format(
                    [EM, 2, intermediate_size],
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                    split_dim=2,
                )
                gate_up_shards = tuple(
                    x.view(EM, 1, intermediate_size) for x in unzip(gate_up)
                )
                project(
                    sorted_a1_shards,
                    w1,
                    gate_up_shards,
                    sorted_s1_shards,
                    s1s,
                    b1s,
                    0,
                    routing_override=routing_presorted,
                    presorted_a=True,
                    presorted_c=True,
                )
                activated = _activate_dual_die_gate_up(gate_up)
            replicated_intermediate = _moe_replicate(activated)
            qactivated, a2s = moe_kernel_quantize_input(
                replicated_intermediate, None, quant_dtype, False, block_shape
            )
            down_sorted = torch.ops.lpu.empty_with_format(
                [EM, H],
                dtype=hidden_states.dtype,
                device=hidden_states.device,
                split_dim=1,
            )
            down_sorted_shards = tuple(
                x.view(EM, 1, H // 2) for x in unzip(down_sorted)
            )
            project(
                unzip(qactivated),
                w2,
                down_sorted_shards,
                (None, None) if a2s is None else unzip(a2s),
                s2s,
                b2s,
                1,
                routing_override=routing_presorted,
                presorted_a=True,
                presorted_c=True,
            )
            down = torch.ops.lpu.empty_with_format(
                [tokens, topk, H],
                dtype=hidden_states.dtype,
                device=hidden_states.device,
                split_dim=2,
            )
            down_shards = unzip(down)
            with dual_die_parallel(device_idx):
                for d in (0, 1):
                    with die_affinity(d):
                        _moe_unpermute_rows(
                            down_sorted_shards[d],
                            down_shards[d],
                            routing[1][d],
                            routing[3][d],
                            routes,
                        )
        else:
            if fuse_silu:
                activated = torch.ops.lpu.empty_with_format(
                    [routes, intermediate_size],
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                    split_dim=1,
                )
                gate_up_shards = tuple(
                    x.view(tokens, topk, intermediate_size // 2)
                    for x in unzip(activated)
                )
                project(chunk_hidden, w1, gate_up_shards, chunk_scales, s1s, b1s, 0)
            else:
                gate_up = torch.ops.lpu.empty_with_format(
                    [routes, 2, intermediate_size],
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                    split_dim=2,
                )
                gate_up_shards = tuple(
                    x.view(tokens, topk, intermediate_size) for x in unzip(gate_up)
                )
                project(chunk_hidden, w1, gate_up_shards, chunk_scales, s1s, b1s, 0)
                activated = _activate_dual_die_gate_up(gate_up)
            replicated_intermediate = _moe_replicate(activated)
            qactivated, a2s = moe_kernel_quantize_input(
                replicated_intermediate, None, quant_dtype, False, block_shape
            )
            down = torch.ops.lpu.empty_with_format(
                [tokens, topk, H],
                dtype=hidden_states.dtype,
                device=hidden_states.device,
                split_dim=2,
            )
            project(
                unzip(qactivated),
                w2,
                unzip(down),
                (None, None) if a2s is None else unzip(a2s),
                s2s,
                b2s,
                1,
            )
        _reduce_dual_die_down(down, output_shards, begin, end)
    return output


def prepare_moe_weights_dual_die(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
):
    """Pre-shard MoE weights once at load time for column-parallel dual-die.

    Reshards ``w1`` (and optional ``w1_scale``/``w1_bias``) to ``split_dim=2``
    via ``[E, 2, I, ...]`` view and ``w2`` (and optional ``w2_scale``/``w2_bias``)
    to ``split_dim=1``. When ``is_double_die_enabled()`` is False, returns the
    inputs unchanged.
    """
    logger.debug("GEMS_EVAS PREPARE_MOE_WEIGHTS_DUAL_DIE")
    if not is_double_die_enabled():
        return w1, w2, w1_scale, w2_scale, w1_bias, w2_bias

    def _reshard(t: Optional[torch.Tensor], gated: bool) -> Optional[torch.Tensor]:
        if t is None:
            return None
        if gated:
            shape = t.shape
            viewed = t.reshape(shape[0], 2, shape[1] // 2, *shape[2:])
            split_dim = 2
            if viewed.split_dim() != split_dim:
                if (
                    viewed.split_dim() == 0
                    and viewed.numel() * viewed.element_size() > 64 * 1024 * 1024
                ):
                    viewed = _moe_chunked_weight_reshard(viewed, split_dim)
                else:
                    viewed = torch.ops.lpu.clone_with_split_dim(
                        viewed, split_dim=split_dim
                    )
            return viewed
        split_dim = 1
        if t.split_dim() != split_dim:
            if t.split_dim() == 0 and t.numel() * t.element_size() > 64 * 1024 * 1024:
                t = _moe_chunked_weight_reshard(t, split_dim)
            else:
                t = torch.ops.lpu.clone_with_split_dim(t, split_dim=split_dim)
        return t

    w1_out = _reshard(w1, gated=True).reshape(w1.shape)
    w2_out = _reshard(w2, gated=False)
    s1_out = (
        None
        if w1_scale is None
        else (
            w1_scale
            if w1_scale.size(1) == 1
            else _reshard(w1_scale, gated=True).reshape(w1_scale.shape)
        )
    )
    s2_out = (
        None
        if w2_scale is None
        else w2_scale if w2_scale.size(1) == 1 else _reshard(w2_scale, gated=False)
    )
    b1_out = (
        None
        if w1_bias is None
        else _reshard(w1_bias, gated=True).reshape(w1_bias.shape)
    )
    b2_out = None if w2_bias is None else _reshard(w2_bias, gated=False)
    return w1_out, w2_out, s1_out, s2_out, b1_out, b2_out


def _fused_experts_dual_die_ep2(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    global_num_experts: int,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    block_shape: Optional[list[int]],
    w1_bias: Optional[torch.Tensor],
    w2_bias: Optional[torch.Tensor],
    fuse_silu: bool,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    ocp_mx_scheme: str | None = None,
    expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-reshard concurrent EP=2 dual-die path for native ``split_dim=0`` MoE weights.

    Unzips ``w1`` and ``w2`` directly along the expert axis (0 bytes resharded
    or copied: experts ``[0, e0)`` stay on Die 0 HBM and ``[e0, e0 + e1)`` stay
    on Die 1 HBM), runs per-die routing alignment, presorted gather, GEMM1
    (with fused SiLU + inline FP8 quant), and GEMM2 concurrently across Die 0
    (clusters 0-3) and Die 1 (clusters 4-7) inside a barrier-closed
    ``dual_die_parallel`` scope, and finishes with one fused 32-core FP32
    unpermute + top-K reduction directly into the output.
    """
    import flag_gems
    import torch_lpu

    num_tokens = hidden_states.size(0)
    E, fused_n, _ = w1.size()
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)
    activation_out_dim = fused_n // 2
    hidden_size = w2.size(1)
    device = hidden_states.device
    device_idx = 0 if device.index is None else int(device.index)

    unzip = torch.ops.lpu.unzip_double_die_tensor
    w1_shards = unzip(w1)
    w2_shards = unzip(w2)
    e0 = w1_shards[0].size(0)
    e1 = w1_shards[1].size(0)
    if w2_shards[0].size(0) != e0 or w2_shards[1].size(0) != e1:
        raise ValueError("EP=2 requires matching expert shard splits for w1 and w2")
    expert_ranges = ((0, e0), (e0, e1))
    max_local_e = max(e0, e1)

    def _aux_shards(t: Optional[torch.Tensor]):
        if t is None:
            return (None, None)
        if t.split_dim() == 0 and t.size(0) == E:
            s0, s1 = unzip(t)
            return (
                s0.reshape(e0, *t.shape[1:]),
                s1.reshape(e1, *t.shape[1:]),
            )
        ready = prepared_dual_replicas(t)
        if ready is not None:
            return (
                ready[0][:e0].contiguous(),
                ready[1][e0:].contiguous(),
            )
        return (
            copy_to_die(t[:e0].contiguous(), 0),
            copy_to_die(t[e0:].contiguous(), 1),
        )

    out_hidden_states = _empty_on_die(
        device, (num_tokens, hidden_size), hidden_states.dtype, 0
    )
    if num_tokens == 0:
        return out_hidden_states

    s1_shards = _aux_shards(w1_scale)
    s2_shards = _aux_shards(w2_scale)
    b1_shards = _aux_shards(w1_bias)
    b2_shards = _aux_shards(w2_bias)

    def _as_die0_i32(tensor: torch.Tensor) -> torch.Tensor:
        t0 = copy_to_die(tensor, 0)
        if t0.dtype == torch.int32 and t0.is_contiguous():
            return t0
        return _moe_copy_routing_ids(t0.contiguous())

    with torch_lpu.lpu.SingleDieMode(die_affinity=0):
        hs0 = copy_to_die(hidden_states, 0)
        tw0 = copy_to_die(topk_weights, 0)
        tids0 = _as_die0_i32(topk_ids)
        emap0 = None
        if expert_map is not None:
            p_em = prepared_die0(expert_map)
            emap0 = _as_die0_i32(p_em if p_em is not None else expert_map)

    chunk_size = 32 * 1024
    config_dtype = _get_config_dtype_str(dtype=hs0.dtype, use_fp8_w8a8=use_fp8_w8a8)
    quant_dtype = _get_config_quant_dtype(use_fp8_w8a8, use_int8_w8a8, ocp_mx_scheme)
    compute_type = _compute_type(hs0.dtype)
    use_fuse_silu_ep2 = fuse_silu and (
        (not use_fp8_w8a8)
        or (block_shape is not None and activation_out_dim % block_shape[0] == 0)
    )
    common_quant_kw = dict(
        compute_type=compute_type,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
        single_die_dispatch=True,
    )

    def _run_parallel_stages(stages):
        with dual_die_parallel(device_idx):
            for fn in stages:
                for d in (0, 1):
                    with die_affinity(d):
                        fn(d)

    for begin_chunk_idx in range(0, num_tokens, chunk_size):
        end_chunk_idx = min(begin_chunk_idx + chunk_size, num_tokens)
        with torch_lpu.lpu.SingleDieMode(die_affinity=0):
            curr_hidden_states = hs0[begin_chunk_idx:end_chunk_idx]
            curr_topk_ids = tids0[begin_chunk_idx:end_chunk_idx]
            curr_topk_weights = tw0[begin_chunk_idx:end_chunk_idx]
            if emap0 is not None:
                curr_topk_ids = flag_gems.index_select(
                    emap0, 0, curr_topk_ids.reshape(-1)
                ).view_as(curr_topk_ids)
            tokens_in_chunk = curr_hidden_states.size(0)
            num_routed_tokens = tokens_in_chunk * top_k_num

            gemm1_config, gemm2_config = (
                try_get_optimal_moe_config(
                    w1.size(),
                    w2.size(),
                    top_k_num,
                    config_dtype,
                    tokens_in_chunk,
                    E,
                    block_shape=block_shape,
                    gemm_stage=stage,
                )
                for stage in ("gemm1", "gemm2")
            )
            qcurr_hidden_states, a1q_scale = moe_kernel_quantize_input(
                A=curr_hidden_states,
                A_scale=None,
                quant_dtype=quant_dtype,
                per_act_token_quant=per_channel_quant,
                block_shape=block_shape,
            )

        block_m = gemm1_config["BLOCK_SIZE_M"]
        naive_block_assignment = (
            expert_map is None and num_routed_tokens * 4 <= global_num_experts
        )
        use_presorted = (not naive_block_assignment) and not (
            use_fp8_w8a8 and block_shape is None
        )
        use_fuse_fp8_out = (
            use_fp8_w8a8
            and block_shape is not None
            and list(block_shape) == [128, 128]
            and use_fuse_silu_ep2
            and gemm1_config["BLOCK_SIZE_N"] == 128
            and (use_presorted or (naive_block_assignment and block_m == 1))
        )
        can_chain_single_barrier = use_fuse_silu_ep2 and (
            use_fuse_fp8_out or quant_dtype is None
        )

        # 1. Pre-allocate routing & align scratch per die before entering dual_die_parallel.
        if naive_block_assignment:
            with torch_lpu.lpu.SingleDieMode(die_affinity=0):
                naive_expert_ids = curr_topk_ids.reshape(-1)
                naive_padded = _naive_padded_tensor(
                    num_routed_tokens * block_m,
                    device,
                    die=0,
                )
            sorted_ids_d = [None, None]
            expert_ids_d = [naive_expert_ids, naive_expert_ids]
            padded_d = [naive_padded, naive_padded]
            inv_pos_d = [None, None]
            align_counts_d = [None, None]
            align_offsets_d = [None, None]
            EM_d = num_routed_tokens
            use_filter = True
        else:
            EM_d = num_routed_tokens + max_local_e * (block_m - 1)
            max_m_blocks_d = triton.cdiv(EM_d, block_m)
            needs_scratch = moe_align_needs_scratch(
                max_local_e, num_routed_tokens, max_m_blocks_d
            )
            sorted_ids_d = [
                _empty_on_die(device, (EM_d,), torch.int32, d) for d in (0, 1)
            ]
            expert_ids_d = [
                _empty_on_die(device, (max_m_blocks_d,), torch.int32, d) for d in (0, 1)
            ]
            padded_d = [_empty_on_die(device, (1,), torch.int32, d) for d in (0, 1)]
            inv_pos_d = (
                [
                    _empty_on_die(device, (num_routed_tokens,), torch.int32, d)
                    for d in (0, 1)
                ]
                if use_presorted
                else [None, None]
            )
            align_counts_d = (
                [
                    _empty_on_die(device, (expert_ranges[d][1],), torch.int32, d)
                    for d in (0, 1)
                ]
                if needs_scratch
                else [None, None]
            )
            align_offsets_d = (
                [
                    _empty_on_die(device, (expert_ranges[d][1] + 1,), torch.int32, d)
                    for d in (0, 1)
                ]
                if needs_scratch
                else [None, None]
            )
            use_filter = False

        # 2. Pre-allocate gather inputs, stage-1 intermediate outputs, and GEMM2 outputs per die.
        if use_presorted:
            a1_in_d = [
                _empty_on_die(device, (EM_d, hidden_size), qcurr_hidden_states.dtype, d)
                for d in (0, 1)
            ]
            a1s_backing_d = (
                [
                    _empty_on_die(device, (a1q_scale.size(1), EM_d), a1q_scale.dtype, d)
                    for d in (0, 1)
                ]
                if a1q_scale is not None
                else [None, None]
            )
            a1s_in_d = [None if b is None else b.t() for b in a1s_backing_d]
            tw_in_d = [
                _empty_on_die(device, (EM_d,), curr_topk_weights.dtype, d)
                for d in (0, 1)
            ]
            stage1_rows = EM_d
            out_prefix = (EM_d, 1)
            down_d = [
                _empty_on_die(device, (EM_d, hidden_size), hs0.dtype, d) for d in (0, 1)
            ]
            down_gemm2_d = [down_d[d].view(EM_d, 1, hidden_size) for d in (0, 1)]
        else:
            a1_in_d = [qcurr_hidden_states, qcurr_hidden_states]
            a1s_backing_d = [None, None]
            a1s_in_d = [a1q_scale, a1q_scale]
            tw_in_d = [curr_topk_weights, curr_topk_weights]
            stage1_rows = num_routed_tokens
            out_prefix = (tokens_in_chunk, top_k_num)
            down_d = [
                _empty_on_die(
                    device, (tokens_in_chunk, top_k_num, hidden_size), hs0.dtype, d
                )
                for d in (0, 1)
            ]
            down_gemm2_d = down_d

        act_d = [None, None]
        gate_up_raw_d = [None, None]
        if use_fuse_fp8_out:
            qact_d = [
                _empty_on_die(
                    device, (stage1_rows, activation_out_dim), torch.float8_e4m3fn, d
                )
                for d in (0, 1)
            ]
            if use_presorted:
                a2s_backing_d = [
                    _empty_on_die(
                        device, (activation_out_dim // 128, EM_d), torch.float32, d
                    )
                    for d in (0, 1)
                ]
                a2s_d = [b.t() for b in a2s_backing_d]
            else:
                a2s_d = [
                    _empty_on_die(
                        device,
                        (stage1_rows, activation_out_dim // 128),
                        torch.float32,
                        d,
                    )
                    for d in (0, 1)
                ]
            gate_up_out_d = [
                qact_d[d].view(*out_prefix, activation_out_dim) for d in (0, 1)
            ]
        elif use_fuse_silu_ep2:
            act_d = [
                _empty_on_die(device, (stage1_rows, activation_out_dim), hs0.dtype, d)
                for d in (0, 1)
            ]
            if not can_chain_single_barrier:
                for t in act_d:
                    t.zero_()
            gate_up_out_d = [
                act_d[d].view(*out_prefix, activation_out_dim) for d in (0, 1)
            ]
            qact_d, a2s_d = act_d, [None, None]
        else:
            gate_up_raw_d = [
                _empty_on_die(device, (stage1_rows, fused_n), hs0.dtype, d)
                for d in (0, 1)
            ]
            for t in gate_up_raw_d:
                t.zero_()
            gate_up_out_d = [
                gate_up_raw_d[d].view(*out_prefix, fused_n) for d in (0, 1)
            ]
            qact_d, a2s_d = [None, None], [None, None]

        # 3. Stage launch closures for concurrent per-die streams.
        def _launch_align(d: int):
            e_off, e_cnt = expert_ranges[d]
            launch_moe_align_range(
                curr_topk_ids,
                e_cnt,
                block_m,
                sorted_ids_d[d],
                expert_ids_d[d],
                padded_d[d],
                inv_sorted_pos=inv_pos_d[d],
                expert_offset=e_off,
                max_local_experts=max_local_e,
                expert_counts=align_counts_d[d],
                expert_offsets=align_offsets_d[d],
            )

        def _launch_gather(d: int):
            _moe_gather_sorted_inputs(
                qcurr_hidden_states,
                a1q_scale,
                curr_topk_weights,
                sorted_ids_d[d],
                padded_d[d],
                num_routed_tokens,
                top_k_num,
                per_tensor_fp8=False,
                a_sorted_out=a1_in_d[d],
                a_scale_backing_out=a1s_backing_d[d],
                tw_sorted_out=tw_in_d[d],
            )

        def _launch_gemm(stage: int, d: int):
            e_off, e_cnt = expert_ranges[d]
            is_g1 = stage == 0
            dispatch_fused_moe_kernel(
                a1_in_d[d] if is_g1 else qact_d[d],
                w1_shards[d] if is_g1 else w2_shards[d],
                gate_up_out_d[d] if is_g1 else down_gemm2_d[d],
                a1s_in_d[d] if is_g1 else a2s_d[d],
                s1_shards[d] if is_g1 else s2_shards[d],
                None,
                (
                    (tw_in_d[d] if apply_router_weight_on_input else None)
                    if is_g1
                    else tw_in_d[d]
                ),
                sorted_ids_d[d],
                expert_ids_d[d],
                padded_d[d],
                (
                    apply_router_weight_on_input
                    if is_g1
                    else (not apply_router_weight_on_input)
                ),
                top_k_num if is_g1 else 1,
                gemm1_config if is_g1 else gemm2_config,
                B_bias=b1_shards[d] if is_g1 else b2_shards[d],
                FUSE_SILU=use_fuse_silu_ep2 if is_g1 else False,
                gemm_stage="gemm1" if is_g1 else "gemm2",
                presorted_a=use_presorted,
                presorted_c=use_presorted,
                num_valid_tokens_override=num_routed_tokens if use_presorted else None,
                filter_expert_range=use_filter,
                expert_offset=e_off if use_filter else 0,
                local_num_experts=e_cnt if use_filter else 0,
                swiglu_limit_override=0.0 if is_g1 else None,
                c_scale=(a2s_d[d] if use_fuse_fp8_out else None) if is_g1 else None,
                fuse_fp8_out=use_fuse_fp8_out if is_g1 else False,
                **common_quant_kw,
            )

        pre_stages = []
        if not naive_block_assignment:
            pre_stages.append(_launch_align)
        if use_presorted:
            pre_stages.append(_launch_gather)
        pre_stages.append(lambda d: _launch_gemm(0, d))
        gemm2_stage = lambda d: _launch_gemm(1, d)

        if can_chain_single_barrier:
            _run_parallel_stages([*pre_stages, gemm2_stage])
        else:
            _run_parallel_stages(pre_stages)
            qact_d, a2s_d = [None, None], [None, None]
            for d in (0, 1):
                with torch_lpu.lpu.SingleDieMode(die_affinity=d):
                    if not use_fuse_silu_ep2:
                        cur_act = _empty_on_die(
                            device, (stage1_rows, activation_out_dim), hs0.dtype, d
                        )
                        apply_moe_activation(
                            MoEActivation.SILU, cur_act, gate_up_raw_d[d]
                        )
                    else:
                        cur_act = act_d[d]
                    qa_d, qs_d = moe_kernel_quantize_input(
                        A=cur_act,
                        A_scale=None,
                        quant_dtype=quant_dtype,
                        per_act_token_quant=per_channel_quant,
                        block_shape=block_shape,
                    )
                    qact_d[d] = copy_to_die(qa_d, d)
                    a2s_d[d] = None if qs_d is None else copy_to_die(qs_d, d)
            _run_parallel_stages([gemm2_stage])

        out_slice = out_hidden_states[begin_chunk_idx:end_chunk_idx]
        if use_presorted:
            _moe_gather_sum_dual(
                down_d[0], inv_pos_d[0], down_d[1], inv_pos_d[1], out_slice, top_k_num
            )
        else:
            _moe_sum_dual_naive(
                down_d[0], down_d[1], curr_topk_ids, out_slice, e0, E, top_k_num
            )

    return out_hidden_states


def _fused_experts_single_die_body(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    ocp_mx_scheme: str | None,
    per_channel_quant: bool,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    a1_scale: Optional[torch.Tensor],
    a2_scale: Optional[torch.Tensor],
    block_shape: Optional[list[int]],
    w1_bias: Optional[torch.Tensor],
    w2_bias: Optional[torch.Tensor],
    fuse_silu: bool = True,
    swiglu_limit_override: Optional[float] = None,
) -> torch.Tensor:
    num_tokens = hidden_states.size(0)
    out_hidden_states = hidden_states if inplace else torch.empty_like(hidden_states)
    if num_tokens == 0:
        return out_hidden_states

    E, fused_n, _ = w1.size()
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)
    activation_out_dim = fused_n // 2
    hidden_size = w2.size(1)
    chunk_size = 32 * 1024
    max_chunk_tokens = min(num_tokens, chunk_size)
    config_dtype = _get_config_dtype_str(
        dtype=hidden_states.dtype, use_fp8_w8a8=use_fp8_w8a8
    )
    quant_dtype = _get_config_quant_dtype(use_fp8_w8a8, use_int8_w8a8, ocp_mx_scheme)
    compute_type = _compute_type(hidden_states.dtype)

    use_fuse_silu_sd = fuse_silu and (
        (not use_fp8_w8a8)
        or (block_shape is not None and activation_out_dim % block_shape[0] == 0)
    )
    intermediate_cache1 = None
    if not use_fuse_silu_sd:
        intermediate_cache1 = torch.empty(
            (max_chunk_tokens, top_k_num, fused_n),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
    intermediate_cache2 = None
    intermediate_cache3 = None

    for begin_chunk_idx in range(0, num_tokens, chunk_size):
        end_chunk_idx = min(begin_chunk_idx + chunk_size, num_tokens)
        curr_hidden_states = hidden_states[begin_chunk_idx:end_chunk_idx]
        curr_topk_ids = topk_ids[begin_chunk_idx:end_chunk_idx]
        curr_topk_weights = topk_weights[begin_chunk_idx:end_chunk_idx]
        tokens_in_chunk = curr_hidden_states.size(0)
        num_routed_tokens = tokens_in_chunk * top_k_num

        gemm1_config = try_get_optimal_moe_config(
            w1.size(),
            w2.size(),
            top_k_num,
            config_dtype,
            tokens_in_chunk,
            E,
            block_shape=block_shape,
            gemm_stage="gemm1",
        )
        gemm2_config = try_get_optimal_moe_config(
            w1.size(),
            w2.size(),
            top_k_num,
            config_dtype,
            tokens_in_chunk,
            E,
            block_shape=block_shape,
            gemm_stage="gemm2",
        )

        sparsity_factor = 4
        naive_block_assignment = (
            expert_map is None
            and num_routed_tokens * sparsity_factor <= global_num_experts
        )
        inv_sorted_pos = None
        if naive_block_assignment:
            sorted_token_ids = None
            expert_ids = cast_tensor(curr_topk_ids.reshape(-1), torch.int32)
            gemm1_tokens_post_padded = _naive_padded_tensor(
                num_routed_tokens * gemm1_config["BLOCK_SIZE_M"],
                topk_ids.device,
                die=None,
            )
        else:
            (
                sorted_token_ids,
                expert_ids,
                gemm1_tokens_post_padded,
                inv_sorted_pos,
            ) = moe_align_block_size(
                curr_topk_ids,
                gemm1_config["BLOCK_SIZE_M"],
                global_num_experts,
                expert_map,
                return_inv_sorted_pos=True,
            )
        gemm2_tokens_post_padded = gemm1_tokens_post_padded

        qcurr_hidden_states, a1q_scale = moe_kernel_quantize_input(
            A=curr_hidden_states,
            A_scale=a1_scale,
            quant_dtype=quant_dtype,
            per_act_token_quant=per_channel_quant,
            block_shape=block_shape,
        )
        use_presorted_sd = sorted_token_ids is not None and not (
            use_fp8_w8a8 and block_shape is None
        )
        use_fuse_fp8_out = (
            use_fp8_w8a8
            and block_shape is not None
            and list(block_shape) == [128, 128]
            and use_fuse_silu_sd
            and a2_scale is None
            and gemm1_config["BLOCK_SIZE_N"] == 128
            and (
                use_presorted_sd
                or (naive_block_assignment and gemm1_config["BLOCK_SIZE_M"] == 1)
            )
        )
        if use_presorted_sd:
            EM = sorted_token_ids.size(0)
            a1_sorted, a1s_sorted, tw_sorted = _moe_gather_sorted_inputs(
                qcurr_hidden_states,
                a1q_scale,
                curr_topk_weights,
                sorted_token_ids,
                gemm1_tokens_post_padded,
                num_routed_tokens,
                top_k_num,
                per_tensor_fp8=False,
            )
            if use_fuse_fp8_out:
                qactivated_sorted = torch.empty(
                    (EM, activation_out_dim),
                    device=hidden_states.device,
                    dtype=torch.float8_e4m3fn,
                )
                a2q_scale_backing = torch.empty(
                    (activation_out_dim // 128, EM),
                    device=hidden_states.device,
                    dtype=torch.float32,
                )
                a2q_scale_sorted = a2q_scale_backing.t()
                gate_up_output = qactivated_sorted.view(EM, 1, activation_out_dim)
            elif use_fuse_silu_sd:
                activated_sorted = torch.empty(
                    (EM, activation_out_dim),
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
                gate_up_output = activated_sorted.view(EM, 1, activation_out_dim)
            else:
                gate_up_sorted = torch.empty(
                    (EM, fused_n),
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
                gate_up_output = gate_up_sorted.view(EM, 1, fused_n)
            dispatch_fused_moe_kernel(
                a1_sorted,
                w1,
                gate_up_output,
                a1s_sorted,
                w1_scale,
                None,
                tw_sorted if apply_router_weight_on_input else None,
                sorted_token_ids,
                expert_ids,
                gemm1_tokens_post_padded,
                apply_router_weight_on_input,
                top_k_num,
                gemm1_config,
                compute_type,
                use_fp8_w8a8,
                use_int8_w8a8,
                use_int8_w8a16,
                use_int4_w4a16,
                per_channel_quant,
                block_shape=block_shape,
                B_bias=w1_bias,
                FUSE_SILU=use_fuse_silu_sd,
                gemm_stage="gemm1",
                presorted_a=True,
                presorted_c=True,
                num_valid_tokens_override=num_routed_tokens,
                swiglu_limit_override=swiglu_limit_override,
                c_scale=a2q_scale_sorted if use_fuse_fp8_out else None,
                fuse_fp8_out=use_fuse_fp8_out,
            )
            if not use_fuse_fp8_out:
                if not use_fuse_silu_sd:
                    activated_sorted = torch.empty(
                        (EM, activation_out_dim),
                        device=hidden_states.device,
                        dtype=hidden_states.dtype,
                    )
                    apply_moe_activation(
                        MoEActivation.SILU,
                        activated_sorted,
                        gate_up_sorted,
                    )
                qactivated_sorted, a2q_scale_sorted = moe_kernel_quantize_input(
                    A=activated_sorted,
                    A_scale=a2_scale,
                    quant_dtype=quant_dtype,
                    per_act_token_quant=per_channel_quant,
                    block_shape=block_shape,
                )
            down_sorted = torch.empty(
                (EM, hidden_size),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            dispatch_fused_moe_kernel(
                qactivated_sorted,
                w2,
                down_sorted.view(EM, 1, hidden_size),
                a2q_scale_sorted,
                w2_scale,
                None,
                tw_sorted,
                sorted_token_ids,
                expert_ids,
                gemm2_tokens_post_padded,
                not apply_router_weight_on_input,
                1,
                gemm2_config,
                compute_type,
                use_fp8_w8a8,
                use_int8_w8a8,
                use_int8_w8a16,
                use_int4_w4a16,
                per_channel_quant,
                block_shape=block_shape,
                B_bias=w2_bias,
                FUSE_SILU=False,
                gemm_stage="gemm2",
                presorted_a=True,
                presorted_c=True,
                num_valid_tokens_override=num_routed_tokens,
            )
            _moe_gather_sum(
                down_sorted,
                out_hidden_states[begin_chunk_idx:end_chunk_idx],
                inv_sorted_pos,
                top_k_num,
            )
        else:
            if use_fuse_fp8_out:
                qactivated = torch.empty(
                    (num_routed_tokens, activation_out_dim),
                    device=hidden_states.device,
                    dtype=torch.float8_e4m3fn,
                )
                a2q_scale = torch.empty(
                    (num_routed_tokens, activation_out_dim // 128),
                    device=hidden_states.device,
                    dtype=torch.float32,
                )
                gate_up_output = qactivated.view(
                    tokens_in_chunk, top_k_num, activation_out_dim
                )
            else:
                if intermediate_cache2 is None:
                    intermediate_cache2 = torch.empty(
                        (max_chunk_tokens * top_k_num, activation_out_dim),
                        device=hidden_states.device,
                        dtype=hidden_states.dtype,
                    )
                if not use_fuse_silu_sd:
                    gate_up_output = intermediate_cache1[:tokens_in_chunk]
                else:
                    gate_up_output = intermediate_cache2[:num_routed_tokens].view(
                        tokens_in_chunk, top_k_num, activation_out_dim
                    )
            dispatch_fused_moe_kernel(
                qcurr_hidden_states,
                w1,
                gate_up_output,
                a1q_scale,
                w1_scale,
                None,
                curr_topk_weights if apply_router_weight_on_input else None,
                sorted_token_ids,
                expert_ids,
                gemm1_tokens_post_padded,
                apply_router_weight_on_input,
                top_k_num,
                gemm1_config,
                compute_type,
                use_fp8_w8a8,
                use_int8_w8a8,
                use_int8_w8a16,
                use_int4_w4a16,
                per_channel_quant,
                block_shape=block_shape,
                B_bias=w1_bias,
                FUSE_SILU=use_fuse_silu_sd,
                gemm_stage="gemm1",
                swiglu_limit_override=swiglu_limit_override,
                c_scale=a2q_scale if use_fuse_fp8_out else None,
                fuse_fp8_out=use_fuse_fp8_out,
            )

            if not use_fuse_fp8_out:
                if not use_fuse_silu_sd:
                    apply_moe_activation(
                        MoEActivation.SILU,
                        intermediate_cache2[:num_routed_tokens],
                        gate_up_output.view(num_routed_tokens, fused_n),
                    )
                activated = intermediate_cache2[:num_routed_tokens]
                qactivated, a2q_scale = moe_kernel_quantize_input(
                    A=activated,
                    A_scale=a2_scale,
                    quant_dtype=quant_dtype,
                    per_act_token_quant=per_channel_quant,
                    block_shape=block_shape,
                )
            if intermediate_cache3 is None:
                intermediate_cache3 = torch.empty(
                    (max_chunk_tokens, top_k_num, hidden_size),
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
            down_output = intermediate_cache3[:tokens_in_chunk]
            dispatch_fused_moe_kernel(
                qactivated,
                w2,
                down_output,
                a2q_scale,
                w2_scale,
                None,
                curr_topk_weights,
                sorted_token_ids,
                expert_ids,
                gemm2_tokens_post_padded,
                not apply_router_weight_on_input,
                1,
                gemm2_config,
                compute_type,
                use_fp8_w8a8,
                use_int8_w8a8,
                use_int8_w8a16,
                use_int4_w4a16,
                per_channel_quant,
                block_shape=block_shape,
                B_bias=w2_bias,
                FUSE_SILU=False,
                gemm_stage="gemm2",
            )
            moe_sum(down_output, out_hidden_states[begin_chunk_idx:end_chunk_idx])

    return out_hidden_states


def fused_experts_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool = False,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    fuse_silu: bool = True,
    *,
    gemm1_alpha: Optional[float] = None,
    gemm1_beta: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
) -> torch.Tensor:
    """Run MoE; fuse_silu controls the dual-die Gate/Up epilogue.

    In double-die mode, inputs use their normal logical shapes [M, ...].
    Uses ReadonlyDataCache die-0 replicas when registered, zero-reshard EP=2
    for native split_dim=0 expert weights, or column-parallel dual-die for
    pre-sharded weights / expert_map.
    """
    logger.debug("GEMS_EVAS FUSED_EXPERTS_IMPL")
    if activation != "silu":
        raise NotImplementedError(
            f"EVAS simplified MoE supports only activation='silu', got {activation!r}"
        )
    _check_supported_mode(
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
    )
    if w1_zp is not None or w2_zp is not None:
        raise NotImplementedError("EVAS MoE does not support quantization zero points")
    if a1_scale is not None or a2_scale is not None:
        raise NotImplementedError(
            "EVAS FP8 MoE currently supports dynamic activation scales only"
        )
    _validate_fused_experts_inputs(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        global_num_experts,
        expert_map,
        w1_bias,
        w2_bias,
        use_fp8_w8a8,
        integer_weights=use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16,
    )

    if use_fp8_w8a8:
        if block_shape is None:
            w1_scale = _validate_fp8_scale(
                w1_scale, (w1.size(0),), "w1_scale", hidden_states.device
            ).reshape(w1.size(0), 1, 1)
            w2_scale = _validate_fp8_scale(
                w2_scale, (w2.size(0),), "w2_scale", hidden_states.device
            ).reshape(w2.size(0), 1, 1)
        else:
            group_n, group_k = block_shape
            w1_scale = _validate_fp8_scale(
                w1_scale,
                (
                    w1.size(0),
                    triton.cdiv(w1.size(1), group_n),
                    triton.cdiv(w1.size(2), group_k),
                ),
                "w1_scale",
                hidden_states.device,
            )
            w2_scale = _validate_fp8_scale(
                w2_scale,
                (
                    w2.size(0),
                    triton.cdiv(w2.size(1), group_n),
                    triton.cdiv(w2.size(2), group_k),
                ),
                "w2_scale",
                hidden_states.device,
            )
    elif use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16:
        w1_scale = _validate_fp8_scale(
            w1_scale, tuple(w1.shape[:2]), "w1_scale", hidden_states.device
        )
        w2_scale = _validate_fp8_scale(
            w2_scale, tuple(w2.shape[:2]), "w2_scale", hidden_states.device
        )
    elif w1_scale is not None or w2_scale is not None:
        raise ValueError("weight scales require use_fp8_w8a8=True")

    if is_double_die_enabled():
        # Tier-2 Fast Path (Primary): Zero-reshard concurrent EP=2 dual-die.
        # For native split_dim=0 expert weights (E >= 2), experts [0, E0) already
        # live on Die 0 HBM and [E0, E) on Die 1 HBM. Running both dies in
        # parallel via dual_die_parallel unlocks 2x aggregate HBM bandwidth with
        # zero weight copies and zero ReadonlyDataCache memory overhead.
        if (
            w1.split_dim() == 0
            and w2.split_dim() == 0
            and w1.size(0) >= 2
            and (w1_scale is None or w1_scale.split_dim() in (-1, 0))
            and (w2_scale is None or w2_scale.split_dim() in (-1, 0))
            and (w1_bias is None or w1_bias.split_dim() in (-1, 0))
            and (w2_bias is None or w2_bias.split_dim() in (-1, 0))
        ):
            output = _fused_experts_dual_die_ep2(
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                apply_router_weight_on_input,
                use_fp8_w8a8,
                global_num_experts,
                w1_scale,
                w2_scale,
                block_shape,
                w1_bias,
                w2_bias,
                fuse_silu,
                use_int8_w8a8=use_int8_w8a8,
                use_int8_w8a16=use_int8_w8a16,
                use_int4_w4a16=use_int4_w4a16,
                per_channel_quant=per_channel_quant,
                ocp_mx_scheme=ocp_mx_scheme,
                expert_map=expert_map,
            )
            if inplace:
                hidden_states.copy_(output)
                return hidden_states
            return output

        # Fast Path 1: Unified 32-core single-launch path for single-die
        # resident weights (split_dim == -1) or E == 1 / prepared die-0 caches.
        p_w1 = prepared_die0(w1)
        p_w2 = prepared_die0(w2)
        both_prepared = p_w1 is not None and p_w2 is not None
        max_weight_bytes = max(
            w1.numel() * w1.element_size(), w2.numel() * w2.element_size()
        )
        if both_prepared or (
            w1.split_dim() in (-1, 0)
            and w2.split_dim() in (-1, 0)
            and max_weight_bytes <= 8 * 1024**3
        ):
            import torch_lpu

            with torch_lpu.lpu.SingleDieMode(die_affinity=0):
                p_s1 = prepared_die0(w1_scale) if w1_scale is not None else None
                p_s2 = prepared_die0(w2_scale) if w2_scale is not None else None
                p_b1 = prepared_die0(w1_bias) if w1_bias is not None else None
                p_b2 = prepared_die0(w2_bias) if w2_bias is not None else None
                p_em = prepared_die0(expert_map) if expert_map is not None else None
                output = _fused_experts_single_die_body(
                    copy_to_die(hidden_states, 0),
                    p_w1 if p_w1 is not None else w1,
                    p_w2 if p_w2 is not None else w2,
                    copy_to_die(topk_weights, 0),
                    copy_to_die(topk_ids, 0),
                    inplace=False,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    use_fp8_w8a8=use_fp8_w8a8,
                    use_int8_w8a8=use_int8_w8a8,
                    use_int8_w8a16=use_int8_w8a16,
                    use_int4_w4a16=use_int4_w4a16,
                    ocp_mx_scheme=ocp_mx_scheme,
                    per_channel_quant=per_channel_quant,
                    global_num_experts=global_num_experts,
                    expert_map=copy_to_die(expert_map, 0) if p_em is None else p_em,
                    w1_scale=copy_to_die(w1_scale, 0) if p_s1 is None else p_s1,
                    w2_scale=copy_to_die(w2_scale, 0) if p_s2 is None else p_s2,
                    a1_scale=a1_scale,
                    a2_scale=a2_scale,
                    block_shape=block_shape,
                    w1_bias=copy_to_die(w1_bias, 0) if p_b1 is None else p_b1,
                    w2_bias=copy_to_die(w2_bias, 0) if p_b2 is None else p_b2,
                    fuse_silu=fuse_silu,
                    swiglu_limit_override=0.0,
                )
            if inplace:
                hidden_states.copy_(output)
                return hidden_states
            return output

        # Path 3: Pre-sharded column-parallel weights (now concurrent via dual_die_parallel).
        mirror_hidden_states = _moe_replicate(hidden_states)
        mirror_topk_weights = _moe_replicate(topk_weights)
        mirror_topk_ids = _moe_replicate(topk_ids)

        output = _fused_experts_dual_die(
            mirror_hidden_states,
            w1,
            w2,
            mirror_topk_weights,
            mirror_topk_ids,
            apply_router_weight_on_input,
            use_fp8_w8a8,
            global_num_experts,
            expert_map,
            w1_scale,
            w2_scale,
            block_shape,
            w1_bias,
            w2_bias,
            fuse_silu,
            use_int8_w8a8,
            use_int8_w8a16,
            use_int4_w4a16,
        )
        if inplace:
            hidden_states.copy_(output)
            return hidden_states
        return output

    return _fused_experts_single_die_body(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        inplace,
        apply_router_weight_on_input,
        use_fp8_w8a8,
        use_int8_w8a8,
        use_int8_w8a16,
        use_int4_w4a16,
        ocp_mx_scheme,
        per_channel_quant,
        global_num_experts,
        expert_map,
        w1_scale,
        w2_scale,
        a1_scale,
        a2_scale,
        block_shape,
        w1_bias,
        w2_bias,
        fuse_silu=fuse_silu,
    )


def inplace_fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    fuse_silu: bool = True,
    *,
    gemm1_alpha: Optional[float] = None,
    gemm1_beta: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
) -> None:
    logger.debug("GEMS_EVAS INPLACE_FUSED_EXPERTS")
    fused_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        inplace=True,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        per_channel_quant=per_channel_quant,
        global_num_experts=global_num_experts,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        fuse_silu=fuse_silu,
    )


def outplace_fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    fuse_silu: bool = True,
    *,
    gemm1_alpha: Optional[float] = None,
    gemm1_beta: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
) -> torch.Tensor:
    logger.debug("GEMS_EVAS OUTPLACE_FUSED_EXPERTS")
    return fused_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        inplace=False,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        per_channel_quant=per_channel_quant,
        global_num_experts=global_num_experts,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        fuse_silu=fuse_silu,
    )


__all__ = [
    "dispatch_fused_moe_kernel",
    "fused_experts_impl",
    "fused_moe_down_kernel",
    "fused_moe_gate_up_kernel",
    "inplace_fused_experts",
    "invoke_fused_moe_triton_kernel",
    "outplace_fused_experts",
    "prepare_moe_weights_dual_die",
]
