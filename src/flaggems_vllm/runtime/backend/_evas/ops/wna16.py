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

"""EVAS WNA16 with pure-affine 2D DMA weight/scale loads and bounded routing.

Pointer products retain INT64 expert/token bases while removing `% N` wrap
modulo and turning aligned scale/zero-point loads into 1D vector DMA.
"""
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_moe import write_zeros_to_output
from flaggems_vllm.utils import libentry


@libentry()
@triton.jit
def fused_moe_kernel_gptq_awq(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    b_zp_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N: tl.constexpr,
    K: tl.constexpr,
    EM: tl.constexpr,
    num_valid_tokens: tl.constexpr,
    # Strides
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_bze: tl.constexpr,
    stride_bzk: tl.constexpr,
    stride_bzn: tl.constexpr,
    block_k_diviable: tl.constexpr,
    group_size: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    has_zp: tl.constexpr,
    use_int4_w4a16: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
):
    """Fused MoE kernel for GPTQ/AWQ (WNA16) quantized weights."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    if GROUP_SIZE_M == 1:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = (offs_token >= 0) & (offs_token < num_valid_tokens)
    safe_token = tl.where(token_mask, offs_token, 0)

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = offs_bn < N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    HALF_BLOCK_K: tl.constexpr = BLOCK_SIZE_K // 2
    offs_k_packed = tl.arange(0, HALF_BLOCK_K)
    if use_int4_w4a16:
        a_even_offsets = (
            safe_token[:, None] // top_k * stride_am
            + (2 * offs_k_packed[None, :]) * stride_ak
        )
        a_odd_offsets = (
            safe_token[:, None] // top_k * stride_am
            + (2 * offs_k_packed[None, :] + 1) * stride_ak
        )
    else:
        a_offsets = (
            safe_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
        )
    expert_b_ptr = b_ptr + off_experts * stride_be
    expert_bs_ptr = b_scale_ptr + off_experts * stride_bse
    if has_zp:
        expert_bz_ptr = b_zp_ptr + off_experts * stride_bze

    SCALAR_K_GROUP: tl.constexpr = (
        group_size >= BLOCK_SIZE_K and group_size % BLOCK_SIZE_K == 0
    )

    if not has_zp and use_int4_w4a16:
        b_zp_num = 8
    if not has_zp and use_int8_w8a16:
        b_zp_num = 128
    elif has_zp and use_int4_w4a16:
        HALF_BLOCK_N: tl.constexpr = BLOCK_SIZE_N // 2
        offs_bn_half = pid_n * HALF_BLOCK_N + tl.arange(0, HALF_BLOCK_N)
        n_half_mask = offs_bn_half < (N + 1) // 2

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_start = k * BLOCK_SIZE_K
        if use_int4_w4a16:
            # Load packed K//2 rows cleanly via affine 2D DMA and split A into
            # even/odd columns so low/high nibbles contract without // 2 gather.
            a_even = tl.load(
                a_ptr + a_even_offsets + k_start * stride_ak,
                mask=token_mask[:, None] & ((2 * offs_k_packed[None, :]) < K - k_start),
                other=0.0,
            )
            a_odd = tl.load(
                a_ptr + a_odd_offsets + k_start * stride_ak,
                mask=token_mask[:, None]
                & ((2 * offs_k_packed[None, :] + 1) < K - k_start),
                other=0.0,
            )
            if block_k_diviable:
                b_packed_mask = n_mask[None, :]
            else:
                b_packed_mask = (
                    offs_k_packed[:, None] < (K - k_start + 1) // 2
                ) & n_mask[None, :]
            b_ptrs = (
                expert_b_ptr
                + (offs_k_packed[:, None] + k * HALF_BLOCK_K) * stride_bk
                + offs_bn[None, :] * stride_bn
            )
            b_packed = tl.load(b_ptrs, mask=b_packed_mask, other=0)
            b_lo = (b_packed & 0xF).to(tl.float32)
            b_hi = ((b_packed >> 4) & 0xF).to(tl.float32)
        else:
            a_ptrs = a_ptr + a_offsets + k_start * stride_ak
            if block_k_diviable:
                b_mask = n_mask[None, :]
            else:
                k_valid = offs_k < K - k_start
                b_mask = k_valid[:, None] & n_mask[None, :]

            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k_start),
                other=0.0,
            )
            b_ptrs = (
                expert_b_ptr
                + (offs_k[:, None] + k_start) * stride_bk
                + offs_bn[None, :] * stride_bn
            )
            b = tl.load(b_ptrs, mask=b_mask, other=0)

        if SCALAR_K_GROUP:
            k_group = k_start // group_size
            b_scale = tl.load(
                expert_bs_ptr + k_group * stride_bsk + offs_bn * stride_bsn,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)[None, :]
            if has_zp and use_int4_w4a16:
                b_zp_packed = tl.load(
                    expert_bz_ptr + k_group * stride_bzk + offs_bn_half * stride_bzn,
                    mask=n_half_mask,
                    other=0,
                )
                zp_lo = (b_zp_packed & 0xF).to(tl.float32)
                zp_hi = ((b_zp_packed >> 4) & 0xF).to(tl.float32)
                b_zp = tl.join(zp_lo, zp_hi).reshape(BLOCK_SIZE_N)[None, :]
            elif has_zp and use_int8_w8a16:
                b_zp = tl.load(
                    expert_bz_ptr + k_group * stride_bzk + offs_bn * stride_bzn,
                    mask=n_mask,
                    other=0,
                ).to(tl.float32)[None, :]
        else:
            if use_int4_w4a16:
                offs_k_true = (2 * offs_k_packed[:, None] + k_start) // group_size
                s_mask = b_packed_mask
            else:
                offs_k_true = (offs_k[:, None] + k_start) // group_size
                s_mask = b_mask
            b_scale = tl.load(
                expert_bs_ptr
                + offs_k_true * stride_bsk
                + offs_bn[None, :] * stride_bsn,
                mask=s_mask,
                other=0.0,
            ).to(tl.float32)
            if has_zp and use_int4_w4a16:
                b_zp_packed = tl.load(
                    expert_bz_ptr
                    + offs_k_true * stride_bzk
                    + offs_bn_half[None, :] * stride_bzn,
                    mask=n_half_mask[None, :],
                    other=0,
                )
                zp_lo = (b_zp_packed & 0xF).to(tl.float32)
                zp_hi = ((b_zp_packed >> 4) & 0xF).to(tl.float32)
                b_zp = tl.join(zp_lo, zp_hi).reshape(HALF_BLOCK_K, BLOCK_SIZE_N)
            elif has_zp and use_int8_w8a16:
                b_zp = tl.load(
                    expert_bz_ptr
                    + offs_k_true * stride_bzk
                    + offs_bn[None, :] * stride_bzn,
                    mask=s_mask,
                    other=0,
                ).to(tl.float32)

        if use_int4_w4a16:
            if has_zp:
                b_lo = ((b_lo - b_zp) * b_scale).to(compute_type)
                b_hi = ((b_hi - b_zp) * b_scale).to(compute_type)
            else:
                b_lo = ((b_lo - b_zp_num) * b_scale).to(compute_type)
                b_hi = ((b_hi - b_zp_num) * b_scale).to(compute_type)
            accumulator = tl.dot(a_even, b_lo, acc=accumulator)
            accumulator = tl.dot(a_odd, b_hi, acc=accumulator)
        else:
            if has_zp:
                b = ((b.to(tl.float32) - b_zp) * b_scale).to(compute_type)
            else:
                b = ((b.to(tl.float32) - b_zp_num) * b_scale).to(compute_type)
            accumulator = tl.dot(a, b, acc=accumulator)

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)
