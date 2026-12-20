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

import functools
import logging
from enum import Enum
from typing import Any, Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size_no_tle
from flaggems_vllm.ops.moe_sum import moe_sum
from flaggems_vllm.runtime import device, torch_device_fn
from flaggems_vllm.utils import pointwise_dynamic

logger = logging.getLogger(__name__)

# OCP MX quantization helpers (requires amd-quark)

OCP_MX_BLOCK_SIZE = 32
# H100/Qwen-style MoE tuning thresholds. GEMM tile changes become reliably
# positive from 4096 tokens; direct_sum is kept separate because it is a
# reduction-layout decision even though it currently shares the same cutoff.
MOE_GEMM_TUNING_MIN_TOKENS = 4096
MOE_DIRECT_SUM_MIN_TOKENS = 1 << 60  # PPU: atomic_add ~9x slower than store + moe_sum
_HALF_GEMM_TILE_M = 128
_HALF_GEMM_TILE_K = 64
_HALF_GEMM2_TILE_N = 256
_PLAIN_HALF_CONFIG_DTYPES = ("fp16", "bf16")


@functools.lru_cache(maxsize=1)
def _get_device_name() -> str:
    """Return the normalised device name (spaces replaced by underscores)."""
    try:
        return torch_device_fn.get_device_name().replace(" ", "_")
    except AttributeError:
        return device.name


def get_moe_configs(
    E: int,
    N: int,
    dtype: str | None,
    block_n: int | None = None,
    block_k: int | None = None,
) -> dict[int, Any] | None:
    """PPU: no embedded (NVIDIA-tuned) config table; always use the
    PPU per-M config via get_default_config (try_get_optimal_moe_config)."""
    return None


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
    use_int8_w8a8: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], bool]:
    if gemm_stage not in ("gemm1", "gemm2"):
        raise ValueError(f"Unsupported MoE GEMM stage: {gemm_stage}")
    _, _, config_n = w2_shape
    if dtype == "int4_w4a16":
        config_n = config_n * 2
    block_n = block_shape[0] if block_shape else 0
    block_k = block_shape[1] if block_shape else 0
    configs = get_moe_configs(E, config_n, dtype, block_n, block_k)
    if configs:
        config = configs[min(configs.keys(), key=lambda x: abs(x - M))].copy()
        is_embedded = True
    else:
        if gemm_stage == "gemm1":
            _, N, K = w1_shape
        else:
            _, N, K = w2_shape
        config = get_default_config(
            M,
            E,
            N,
            K,
            top_k,
            dtype,
            block_shape,
            gemm_stage=gemm_stage,
            enable_gemm_fast_path=enable_gemm_fast_path,
            use_int8_w8a8=use_int8_w8a8,
        )
        is_embedded = False
    if return_is_embedded:
        return config, is_embedded
    return config


def _get_config_quant_dtype(
    use_int8_w8a8: bool,
) -> None | torch.dtype:
    """Map quantization flags to the corresponding dtype."""
    if use_int8_w8a8:
        return torch.int8

    return None


def get_moe_wna16_block_config(
    config: dict[str, int],
    use_moe_wna16_cuda: bool,
    num_valid_tokens: int,
    size_k: int,
    size_n: int,
    num_experts: int,
    group_size: int,
    real_top_k: int,
    block_size_m: int,
):
    if "BLOCK_SIZE_N" in config and "BLOCK_SIZE_K" in config:
        return {}
    if not use_moe_wna16_cuda:
        if num_valid_tokens // real_top_k == 1:
            return {"BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64}
        else:
            return {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}
    else:
        block_size_n = 128
        block_size_k = 128
        if block_size_k <= group_size:
            block_size_k = group_size

        num_n_blocks = size_k // block_size_k
        num_k_blocks = size_n // block_size_k
        num_m_blocks = (
            num_valid_tokens + block_size_m - 1
        ) / block_size_m + num_experts
        if num_valid_tokens // real_top_k <= block_size_m:
            num_m_blocks = min(num_m_blocks, num_valid_tokens)
        num_blocks = num_m_blocks * num_n_blocks * num_k_blocks

        if size_k % 256 == 0 and num_blocks >= 256 and block_size_k < 256:
            block_size_k = 256
            num_blocks = num_blocks // (256 // block_size_k)

        if (
            num_m_blocks <= 16
            and size_k % (block_size_k * 2) == 0
            and size_k % (block_size_k * 2) == 0
            and block_size_k <= 512
            and num_blocks >= 512
        ):
            block_size_k = block_size_k * 2
            num_blocks = num_blocks // 2

        if num_blocks > 1024:
            block_size_n = 256
            num_n_blocks = num_n_blocks // 2
            num_blocks = num_blocks // 2

        if size_n <= 1024 and num_blocks >= 1024:
            block_size_n = 1024

        block_size_k = _ensure_block_size_k_divisible(size_k, block_size_k, group_size)

        return {"BLOCK_SIZE_N": block_size_n, "BLOCK_SIZE_K": block_size_k}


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
    use_int8_w8a8: bool = False,
) -> dict[str, Any]:
    """PPU MoE GEMM tile selection (BM/BN/BK; w4/s4/GM8 fixed)."""
    tokens_per_expert = M * topk / max(E, 1)
    if use_int8_w8a8 and (M > 1024 or tokens_per_expert >= 48):
        # INT8 large-M: 128x128x128 with 8 warps (2.9x over the half-precision
        # tiles on Qwen I=512 M=16384).
        return {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "num_warps": 8,
            "num_stages": 4,
            "USE_INT32_OFFSETS": False,
        }
    if M > 1024 or tokens_per_expert >= 48:
        bm, bn, bk = 64, 256, 32
    elif tokens_per_expert >= 4:
        bm, bn, bk = 32, 128, 64
    elif gemm_stage == "gemm2":
        bm, bn, bk = 16, 128, 32
    else:
        bm, bn, bk = 16, 256, 64
    use_int32 = dtype in ("bf16", "fp16") and max(M * K, M * topk * N, E * N * K) < (
        1 << 31
    )
    return {
        "BLOCK_SIZE_M": bm,
        "BLOCK_SIZE_N": bn,
        "BLOCK_SIZE_K": bk,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 4,
        # PPU: int32 addressing ~2-3% faster than int64 (V6 exp); gated to
        # plain-half dtypes and overflow-safe shapes.
        "USE_INT32_OFFSETS": use_int32,
    }


def _get_config_dtype_str(
    dtype: Optional[torch.dtype] = None,
    use_fp8_w8a8: bool = False,
    use_fp8_w8a16: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    use_int8_w8a8: bool = False,
    ocp_mx_scheme: str | None = None,
) -> str | None:
    """Return dtype string for kernel config lookup."""
    if use_int8_w8a8:
        return "int8_w8a8"
    if use_int8_w8a16:
        return "int8_w8a16"
    elif use_int4_w4a16:
        return "int4_w4a16"
    elif dtype == torch.float16:
        return "fp16"
    elif dtype == torch.bfloat16:
        return "bf16"
    elif dtype == torch.float:
        return "float32"
    return None


# MoE activation enum


class MoEActivation(Enum):
    """Activation functions for MoE layers."""

    # Gated: gate * activation(up), input [..., 2*d] -> output [..., d]
    SILU = "silu"
    GELU = "gelu"
    RELU2 = "relu2"
    SWIGLUOAI = "swigluoai"
    SWIGLUSTEP = "swiglustep"

    # Non-gated: input [..., d] -> output [..., d]
    SILU_NO_MUL = "silu_no_mul"
    GELU_NO_MUL = "gelu_no_mul"
    RELU2_NO_MUL = "relu2_no_mul"

    @property
    def is_gated(self) -> bool:
        return not self.value.endswith("_no_mul")

    def without_mul(self) -> "MoEActivation":
        """Return the non-gated variant."""
        _without_mul: dict[MoEActivation, MoEActivation] = {
            MoEActivation.SILU: MoEActivation.SILU_NO_MUL,
            MoEActivation.GELU: MoEActivation.GELU_NO_MUL,
            MoEActivation.RELU2: MoEActivation.RELU2_NO_MUL,
        }
        return _without_mul.get(self, self)

    @classmethod
    def from_str(cls, s: str) -> "MoEActivation":
        for member in cls:
            if member.value == s:
                return member
        valid = [m.value for m in cls]
        raise ValueError(f"Unknown MoE activation: {s!r}. Valid activations: {valid}")

    @staticmethod
    def adjust_N_for_activation(N: int, activation: "MoEActivation") -> int:
        """Return N for non-gated, N // 2 for gated activations."""
        return N if not activation.is_gated else N // 2


def apply_moe_activation(
    activation: MoEActivation,
    output: torch.Tensor,
    input: torch.Tensor,
) -> torch.Tensor:
    """Apply MoE activation (pure PyTorch / FlagGems Triton)."""
    assert input.dim() == 2, "Input must be 2D"
    assert output.dim() == 2, "Output must be 2D"
    if activation.is_gated:
        assert output.size(-1) * 2 == input.size(-1), (
            f"{activation.value} expects 2x ratio: "
            f"{output.size(-1) * 2} vs {input.size(-1)}"
        )
    else:
        assert output.size(-1) == input.size(-1), (
            f"{activation.value} expects equal sizes: "
            f"{output.size(-1)} vs {input.size(-1)}"
        )

    if activation in (MoEActivation.SILU, MoEActivation.SWIGLUOAI):
        N = output.size(-1)
        x, y = input[:, :N], input[:, N:]
        _silu_and_mul_kernel(x, y, out0=output)
    else:
        raise ValueError(f"Unsupported FusedMoe activation: {activation}")

    return output


def _int8_quantize(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    per_act_token: bool,
    block_shape: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """INT8 quantization: PPU-local Triton kernels (no torch elementwise ops)."""
    if block_shape is not None:
        assert not per_act_token
        assert len(block_shape) == 2
        return int8_quantize_blockwise(A, block_shape[1])

    if per_act_token:
        A_q, scale = int8_quantize_per_token(A.reshape(-1, A.size(-1)))
        return A_q.reshape(A.shape), scale.reshape(A.shape[:-1] + (1,))

    assert A_scale is not None, "int8 per-tensor requires A_scale"
    return int8_quantize_per_tensor(A, A_scale)


def moe_kernel_quantize_input(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    quant_dtype: None | torch.dtype | str,
    per_act_token_quant: bool,
    block_shape: Optional[list[int]] = None,
    ocp_mx_scheme: str | None = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Quantize MoE input activations before GEMM."""
    if quant_dtype is None:
        return A, A_scale
    elif quant_dtype == torch.int8:
        return _int8_quantize(A, A_scale, per_act_token_quant, block_shape)
    else:
        return A, A_scale


def _ensure_block_size_k_divisible(
    size_k: int, block_size_k: int, group_size: int
) -> int:
    """Find largest block_size_k that divides size_k and is divisible by group_size."""
    if size_k % block_size_k == 0 and block_size_k % group_size == 0:
        return block_size_k

    max_search = min(block_size_k, size_k)
    start = (max_search // group_size) * group_size
    for candidate in range(start, group_size - 1, -group_size):
        if size_k % candidate == 0:
            return candidate

    if size_k % group_size == 0:
        return group_size

    return size_k


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _silu_and_mul_kernel(x, y):
    x_fp32 = x.to(tl.float32)
    x_silu = tl.fdiv(x_fp32, (1.0 + tl.exp(-x_fp32)))
    return x_silu * y


@triton.jit
def write_zeros_to_output(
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
):
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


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
    EM,
    num_valid_tokens,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bze,
    stride_bzk,
    stride_bzn,
    block_k_diviable: tl.constexpr,
    group_size: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    USE_INT32_OFFSETS: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    has_zp: tl.constexpr,
    use_int4_w4a16: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
):
    """Fused MoE kernel for GPTQ/AWQ (WNA16) quantized weights."""
    # Map pid to C block (grouped ordering for L2 reuse)
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Create pointers for first blocks of A and B
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    # Cast to int64 to prevent overflow in stride*offset products
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m)
    if not USE_INT32_OFFSETS:
        off_experts = off_experts.to(tl.int64)
    if off_experts == -1:
        # -----------------------------------------------------------
        # Write back zeros to the output when the expert is not
        # in the current expert parallel rank.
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

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )

    if use_int4_w4a16:
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] // 2) * stride_bk
            + offs_bn[None, :] * stride_bn
        )
        b_shifter = (offs_k[:, None] % 2) * 4
    elif use_int8_w8a16:
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + offs_k[:, None] * stride_bk
            + offs_bn[None, :] * stride_bn
        )

    if not has_zp and use_int4_w4a16:
        b_zp_num = 8
    if not has_zp and use_int8_w8a16:
        b_zp_num = 128
    elif has_zp and use_int4_w4a16:
        b_zp_shifter = (offs_bn[None, :] % 2) * 4

    # Accumulate C block in fp32
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if not block_k_diviable:
            k_mask = offs_k[:, None] < K - k * BLOCK_SIZE_K
            k_other = 0.0
        else:
            k_mask = None
            k_other = None

        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        b = tl.load(b_ptrs)
        if use_int4_w4a16:
            b = (b >> b_shifter) & 0xF

        b_scale_ptrs = (
            b_scale_ptr
            + off_experts * stride_bse
            + offs_bn[None, :] * stride_bsn
            + ((offs_k[:, None] + BLOCK_SIZE_K * k) // group_size) * stride_bsk
        )
        b_scale = tl.load(b_scale_ptrs, mask=k_mask, other=k_other)
        b_scale = b_scale.to(tl.float32)

        if has_zp and use_int4_w4a16:
            offs_k_true = (offs_k[:, None] + BLOCK_SIZE_K * k) // group_size
            b_zp_ptrs = (
                b_zp_ptr
                + off_experts * stride_bze
                + (offs_bn[None, :] // 2) * stride_bzn
                + offs_k_true * stride_bzk
            )
            b_zp = tl.load(b_zp_ptrs, mask=k_mask, other=k_other)
            b_zp = (b_zp >> b_zp_shifter) & 0xF
            b_zp = b_zp.to(tl.float32)
        elif has_zp and use_int8_w8a16:
            offs_k_true = (offs_k[:, None] + BLOCK_SIZE_K * k) // group_size
            b_zp_ptrs = (
                b_zp_ptr
                + off_experts * stride_bze
                + offs_bn[None, :] * stride_bzn
                + offs_k_true * stride_bzk
            )
            b_zp = tl.load(b_zp_ptrs, mask=k_mask, other=k_other)
            b_zp = b_zp.to(tl.float32)

        if has_zp:
            b = ((b.to(tl.float32) - b_zp) * b_scale).to(compute_type)
        else:
            b = ((b.to(tl.float32) - b_zp_num) * b_scale).to(compute_type)
        accumulator = tl.dot(a, b, acc=accumulator)

        a_ptrs += BLOCK_SIZE_K * stride_ak
        if use_int4_w4a16:
            b_ptrs += (BLOCK_SIZE_K // 2) * stride_bk
        else:
            b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    # Write back output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def fused_moe_gemv_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    expert_ids_ptr,
    num_valid_tokens,
    N,
    K,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
):
    """Per-row (token, expert) GEMV kernel, mirroring DeepGemm's Gemvt.

    One block computes one routed row (a single token-expert pair): the A row
    is the token's hidden state, B is the expert's weight slice. No BLOCK_M
    tiling, so there is no 1/16 MMA-row waste on the naive small-M path.
    Output layout matches fused_moe_kernel (row = routed index), so moe_sum
    and the surrounding data flow are unchanged.
    """
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m >= num_valid_tokens:
        return
    off_expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_expert < 0:
        return
    token = pid_m // top_k

    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_bn_m = offs_bn < N
    if not N_DIVISIBLE_BY_BLOCK_N:
        offs_bn = offs_bn % N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a = tl.load(
            a_ptr + token * stride_am + offs_k * stride_ak,
            mask=offs_k < K,
            other=0.0,
        )
        b = tl.load(
            b_ptr
            + off_expert * stride_be
            + offs_k[:, None] * stride_bk
            + offs_bn[None, :] * stride_bn,
            mask=(offs_k[:, None] < K) & offs_bn_m[None, :],
            other=0.0,
        )
        # bf16 x bf16 would truncate the product to bf16 (8-bit mantissa),
        # inflating rounding error vs the DeepGemm reference (which multiplies
        # in fp32). Promote both operands before the product.
        acc += tl.sum(a.to(tl.float32)[:, None] * b.to(tl.float32), axis=0)

    if MUL_ROUTED_WEIGHT:
        w = tl.load(topk_weights_ptr + pid_m)
        acc *= w

    acc = acc.to(compute_type)
    tl.store(
        c_ptr + pid_m * stride_cm + offs_bn * stride_cn,
        acc,
        mask=offs_bn_m,
    )


@triton.jit
def fused_moe_kernel(
    # Pointers to matrices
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
    # Matrix dimensions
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
    stride_bbe,  # bias expert stride
    stride_bbn,  # bias N stride
    # Block size for block-wise quantization
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    naive_block_assignment: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    USE_INT32_OFFSETS: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    PAIR_GATE_UP_DOT: tl.constexpr,
    DIRECT_SUM: tl.constexpr,
    OUT_TOP_K: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    INT8_ACCUMULATOR: tl.constexpr = False,
):
    """Fused MoE kernel: token × expert GEMM with quantization support and optional SiLU fusion."""
    if INT8_ACCUMULATOR:
        tl.static_assert(use_int8_w8a8 and per_channel_quant)
        tl.static_assert(not use_fp8_w8a8 and not use_int8_w8a16)
        tl.static_assert(group_k == 0 and group_n == 0)
        tl.static_assert(not FUSE_SILU)

    # Map pid to C block (grouped ordering for L2 reuse)
    pid = tl.program_id(axis=0)
    # Adjust N for FUSE_SILU. If fused, the actual output dimension is N // 2
    N_out = N // 2 if FUSE_SILU else N
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N_out, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Create pointers for first blocks of A and B
    if USE_INT32_OFFSETS:
        offs = tl.arange(0, BLOCK_SIZE_M)
    else:
        offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    if not naive_block_assignment:
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    else:
        offs_token = tl.where(
            offs == 0,
            pid_m,  # first element = pid_m
            num_valid_tokens,  # remaining elements = constant
        )
    if not USE_INT32_OFFSETS:
        offs_token = offs_token.to(tl.int64)

    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m)
    if not USE_INT32_OFFSETS:
        off_experts = off_experts.to(tl.int64)

    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if not USE_INT32_OFFSETS:
        offs_bn = offs_bn.to(tl.int64)
    if not N_DIVISIBLE_BY_BLOCK_N:
        offs_bn = offs_bn % N_out
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_base = a_ptr + (offs_token[:, None] // top_k * stride_am)

    if FUSE_SILU and PAIR_GATE_UP_DOT:
        if off_experts == -1:
            write_zeros_to_output(
                c_ptr,
                stride_cm,
                stride_cn,
                pid_n,
                N_out,
                offs_token,
                token_mask,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                compute_type,
            )
            return

        offs_pair = tl.arange(0, BLOCK_SIZE_N * 2)
        if not USE_INT32_OFFSETS:
            offs_pair = offs_pair.to(tl.int64)
        offs_pair_bn = tl.where(
            offs_pair < BLOCK_SIZE_N,
            pid_n * BLOCK_SIZE_N + offs_pair,
            N_out + pid_n * BLOCK_SIZE_N + offs_pair - BLOCK_SIZE_N,
        )
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        b_pair_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] * stride_bk + offs_pair_bn[None, :] * stride_bn)
        )
        pair_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N * 2), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                if N_DIVISIBLE_BY_BLOCK_N:
                    b_pair = tl.load(b_pair_ptrs)
                else:
                    b_pair = tl.load(
                        b_pair_ptrs, mask=offs_pair_bn[None, :] < N, other=0.0
                    )
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b_pair = tl.load(
                    b_pair_ptrs,
                    mask=(offs_k[:, None] < k_remaining) & (offs_pair_bn[None, :] < N),
                    other=0.0,
                )
            pair_acc += tl.dot(a, b_pair)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_pair_ptrs += BLOCK_SIZE_K * stride_bk

        if HAS_BIAS:
            pair_bias_ptrs = (
                b_bias_ptr + off_experts * stride_bbe + (offs_pair_bn * stride_bbn)
            )
            pair_bias = tl.load(pair_bias_ptrs, mask=offs_pair_bn < N, other=0.0)
            pair_acc += pair_bias[None, :]

        gate_up = tl.trans(
            tl.reshape(pair_acc, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N)),
            (0, 2, 1),
        )
        gate_acc, up_acc = tl.split(gate_up)
        gate_sig = tl.sigmoid(gate_acc)
        accumulator = (
            gate_acc.to(compute_type)
            * gate_sig.to(compute_type)
            * up_acc.to(compute_type)
        )

    elif FUSE_SILU:
        offs_bn_gate = offs_bn
        offs_bn_up = offs_bn + N_out

        b_expert_base = b_ptr + off_experts * stride_be
        b_ptrs_gate = b_expert_base + (
            offs_k[:, None] * stride_bk + offs_bn_gate[None, :] * stride_bn
        )
        b_ptrs_up = b_expert_base + (
            offs_k[:, None] * stride_bk + offs_bn_up[None, :] * stride_bn
        )

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:  # block-wise
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                # Use scalar scale load for hardware broadcast when block size fits within quantization group.
                if BLOCK_SIZE_N <= group_n:
                    offs_bsn_gate_idx = (pid_n * BLOCK_SIZE_N) % N_out // group_n
                    offs_bsn_up_idx = (
                        (pid_n * BLOCK_SIZE_N) % N_out + N_out
                    ) // group_n
                else:
                    offs_bsn_gate_idx = offs_bn_gate // group_n
                    offs_bsn_up_idx = offs_bn_up // group_n
                b_scale_gate_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bsn_gate_idx * stride_bsn
                )
                b_scale_up_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bsn_up_idx * stride_bsn
                )
            elif per_channel_quant:  # channel-wise
                b_scale_gate_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bn_gate[None, :] * stride_bsn
                )
                b_scale_gate = tl.load(b_scale_gate_ptrs)
                b_scale_up_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bn_up[None, :] * stride_bsn
                )
                b_scale_up = tl.load(b_scale_up_ptrs)
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
            else:  # tensor-wise
                a_scale = tl.load(a_scale_ptr)
                b_scale_gate = tl.load(b_scale_ptr + off_experts)
                b_scale_up = b_scale_gate

        # Pass 1: Sequential execution of gate projection to minimize peak register pressure.
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Eliminate masking overhead when K is perfectly aligned with BLOCK_SIZE_K.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b_gate = tl.load(b_ptrs_gate)
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b_gate = tl.load(
                    b_ptrs_gate, mask=offs_k[:, None] < k_remaining, other=0.0
                )

            if use_fp8_w8a8 or use_int8_w8a8:
                if group_k > 0 and group_n > 0:
                    k_start = k * BLOCK_SIZE_K
                    offs_ks = k_start // group_k
                    a_scale = tl.load(
                        a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                    )
                    b_scale_val = tl.load(b_scale_gate_ptrs + offs_ks * stride_bsk)

                    # Pre-compute combined scale to reduce arithmetic overhead via the associative property.
                    if BLOCK_SIZE_N <= group_n:
                        combined_scale = a_scale[:, None] * b_scale_val
                    else:
                        combined_scale = a_scale[:, None] * b_scale_val[None, :]
                    acc_gate += tl.dot(a, b_gate) * combined_scale
                else:
                    if use_fp8_w8a8:
                        acc_gate = tl.dot(a, b_gate, acc=acc_gate)
                    else:
                        acc_gate += tl.dot(a, b_gate)
            else:
                acc_gate += tl.dot(a, b_gate)

            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs_gate += BLOCK_SIZE_K * stride_bk

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:
                pass
            elif per_channel_quant:
                acc_gate = acc_gate * a_scale * b_scale_gate
            else:
                acc_gate = acc_gate * a_scale * b_scale_gate

        # Pass 2: Sequential up projection; operand A is reloaded with high L1 hit rate.
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Apply mask elimination during the up projection stage.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b_up = tl.load(b_ptrs_up)
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b_up = tl.load(b_ptrs_up, mask=offs_k[:, None] < k_remaining, other=0.0)

            if use_fp8_w8a8 or use_int8_w8a8:
                if group_k > 0 and group_n > 0:
                    k_start = k * BLOCK_SIZE_K
                    offs_ks = k_start // group_k
                    a_scale = tl.load(
                        a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                    )
                    b_scale_val = tl.load(b_scale_up_ptrs + offs_ks * stride_bsk)

                    # Apply pre-computed scale merging to reduce multiplication overhead.
                    if BLOCK_SIZE_N <= group_n:
                        combined_scale = a_scale[:, None] * b_scale_val
                    else:
                        combined_scale = a_scale[:, None] * b_scale_val[None, :]
                    acc_up += tl.dot(a, b_up) * combined_scale
                else:
                    if use_fp8_w8a8:
                        acc_up = tl.dot(a, b_up, acc=acc_up)
                    else:
                        acc_up += tl.dot(a, b_up)
            else:
                acc_up += tl.dot(a, b_up)

            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs_up += BLOCK_SIZE_K * stride_bk

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:
                pass
            elif per_channel_quant:
                acc_up = acc_up * a_scale * b_scale_up
            else:
                acc_up = acc_up * a_scale * b_scale_up

        # SiLU activation fusion
        accumulator = tl.fdiv(acc_gate, (1.0 + tl.exp(-acc_gate))) * acc_up

    else:
        if off_experts == -1:
            # Expert not in current EP rank, write zeros
            write_zeros_to_output(
                c_ptr,
                stride_cm,
                stride_cn,
                pid_n,
                N_out,
                offs_token,
                token_mask,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                compute_type,
            )
            return
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_bn[:, None] * stride_bn + offs_k[None, :] * stride_bk)
        )

        if use_int8_w8a16:
            b_scale_ptrs = (
                b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
            )
            b_scale = tl.load(b_scale_ptrs)

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:  # block-wise
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                # Use scalar scale load for hardware broadcast when block size fits within quantization group.
                if BLOCK_SIZE_N <= group_n:
                    offs_bsn = (pid_n * BLOCK_SIZE_N) % N_out // group_n
                else:
                    offs_bsn = offs_bn // group_n
                b_scale_ptrs = (
                    b_scale_ptr + off_experts * stride_bse + offs_bsn * stride_bsn
                )
            elif per_channel_quant:  # channel-wise
                b_scale_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bn[None, :] * stride_bsn
                )
                b_scale = tl.load(b_scale_ptrs)
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
            else:  # tensor-wise
                a_scale = tl.load(a_scale_ptr)
                b_scale = tl.load(b_scale_ptr + off_experts)

        if HAS_BIAS:
            bias_ptrs = b_bias_ptr + off_experts * stride_bbe + offs_bn * stride_bbn
            bias = tl.load(bias_ptrs, mask=(offs_bn < N_out), other=0.0)

        # Accumulate C block in fp32
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if INT8_ACCUMULATOR:
            accumulator_i32 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)

        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Eliminate masking overhead when K is perfectly aligned with BLOCK_SIZE_K.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b = tl.trans(tl.load(b_ptrs))
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b = tl.trans(
                    tl.load(b_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
                )

            if use_int8_w8a16:
                accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)
            elif use_fp8_w8a8 or use_int8_w8a8:
                if group_k > 0 and group_n > 0:
                    k_start = k * BLOCK_SIZE_K
                    offs_ks = k_start // group_k
                    a_scale = tl.load(
                        a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                    )
                    b_scale_val = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
                    # Pre-compute combined scale to reduce arithmetic overhead via the associative property.
                    if BLOCK_SIZE_N <= group_n:
                        combined_scale = a_scale[:, None] * b_scale_val
                    else:
                        combined_scale = a_scale[:, None] * b_scale_val[None, :]
                    accumulator += tl.dot(a, b) * combined_scale
                else:
                    if use_fp8_w8a8:
                        accumulator = tl.dot(a, b, acc=accumulator)
                    elif INT8_ACCUMULATOR:
                        accumulator_i32 = tl.dot(
                            a, b, acc=accumulator_i32, out_dtype=tl.int32
                        )
                    else:
                        accumulator += tl.dot(a, b)
            else:
                accumulator += tl.dot(a, b)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        # Convert once after the exact integer sum, before the existing epilogue.
        if INT8_ACCUMULATOR:
            accumulator = accumulator_i32.to(tl.float32)

        # Dequantization
        if use_int8_w8a16:
            accumulator = accumulator * b_scale
        elif (use_fp8_w8a8 or use_int8_w8a8) and not (group_k > 0 and group_n > 0):
            accumulator = accumulator * a_scale * b_scale

        if HAS_BIAS:
            accumulator += bias[None, :]

    # Router weight multiplication (must be in fp32)
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(
            topk_weights_ptr + offs_token,
            mask=token_mask,
            other=0,
        )
        accumulator *= moe_weight[:, None]

    accumulator = accumulator.to(compute_type)

    # Write back output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if DIRECT_SUM:
        offs_c = offs_token // OUT_TOP_K
    else:
        offs_c = offs_token
    c_ptrs = c_ptr + stride_cm * offs_c[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None]
    if not N_DIVISIBLE_BY_BLOCK_N:
        c_mask = c_mask & (offs_cn[None, :] < N_out)
    if DIRECT_SUM:
        # Kernel completion provides the only ordering needed here.
        tl.atomic_add(c_ptrs, accumulator, sem="relaxed", mask=c_mask)
    else:
        tl.store(c_ptrs, accumulator, mask=c_mask)


def invoke_fused_moe_wna16_triton_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    B_scale: torch.Tensor | None,
    B_zp: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    block_shape: list[int] | None,
):
    assert B_scale is not None and B_scale.ndim == 3
    assert B_zp is None or B_zp.ndim == 3
    assert block_shape is not None and block_shape[0] == 0

    M = A.size(0)
    num_tokens = M * top_k

    EM = sorted_token_ids.size(0)
    if A.size(0) < config["BLOCK_SIZE_M"]:
        # optimize for small batch_size.
        # We assume that top_ids of each token is unique,
        # so num_valid_experts <= batch_size <= BLOCK_SIZE_M,
        # and we can skip some invalid blocks.
        EM = min(sorted_token_ids.size(0), A.size(0) * top_k * config["BLOCK_SIZE_M"])
    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(B.size(1), META["BLOCK_SIZE_N"]),
    )
    config = config.copy()
    config.update(
        get_moe_wna16_block_config(
            config=config,
            use_moe_wna16_cuda=False,
            num_valid_tokens=num_tokens,
            size_k=A.size(1),
            size_n=B.size(1),
            num_experts=B.size(1),
            group_size=block_shape[1],
            real_top_k=top_k,
            block_size_m=config["BLOCK_SIZE_M"],
        )
    )

    fused_moe_kernel_gptq_awq[grid](
        A,
        B,
        C,
        B_scale,
        B_zp,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.size(1),
        A.size(1),
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        B_zp.stride(0) if B_zp is not None else 0,
        B_zp.stride(2) if B_zp is not None else 0,
        B_zp.stride(1) if B_zp is not None else 0,
        block_k_diviable=A.size(1) % config["BLOCK_SIZE_K"] == 0,
        group_size=block_shape[1],
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        has_zp=B_zp is not None,
        use_int4_w4a16=use_int4_w4a16,
        use_int8_w8a16=use_int8_w8a16,
        **config,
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
) -> None:
    """Select bounded W8A8 GEMM1/GEMM2, otherwise keep the vendor schedule."""
    if _use_gemm2_int32(
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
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
        FUSE_SILU,
        direct_sum,
        mul_routed_weight,
    ):
        from flaggems_vllm.ops.fused_moe import (
            invoke_fused_moe_triton_kernel as _generic_invoke,
        )

        generic_config = dict(config)
        # This is an addressing implementation choice of the vendor kernel,
        # not a generic kernel argument. All actual GEMM tile values stay intact.
        generic_config.pop("USE_INT32_OFFSETS", None)
        return _generic_invoke(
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
            generic_config,
            compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            block_shape=block_shape,
            B_bias=B_bias,
            FUSE_SILU=FUSE_SILU,
            direct_sum=direct_sum,
            out_top_k=out_top_k,
        )
    config = _gemm1_config(
        A,
        B,
        C,
        A_scale,
        B_scale,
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
        FUSE_SILU,
        direct_sum,
        mul_routed_weight,
    )
    if config.get("INT8_ACCUMULATOR", False):
        if B.size(2) * 128 * 128 > 2147483647:
            raise ValueError("INT8_ACCUMULATOR requires K * 128 * 128 <= INT32_MAX")
        if not (
            use_int8_w8a8
            and per_channel_quant
            and A.dtype == B.dtype == torch.int8
            and not (use_fp8_w8a8 or use_int8_w8a16 or use_int4_w4a16 or FUSE_SILU)
            and block_shape is None
            and not config.get("SWAP_AB", False)
        ):
            raise ValueError(
                "INT8_ACCUMULATOR requires non-blockwise per-channel W8A8 without fused SiLU or SWAP_AB"
            )
        if A.device.type != "cuda" or not _supports_int8_moe(A.device.index):
            raise NotImplementedError("INT8_ACCUMULATOR requires T-Head 810E")
    assert topk_weights is not None or not mul_routed_weight
    assert topk_weights is None or topk_weights.stride(1) == 1
    assert sorted_token_ids is None or sorted_token_ids.stride(0) == 1

    if use_fp8_w8a8 or use_int8_w8a8:
        assert B_scale is not None
        assert block_shape is None or triton.cdiv(
            B.size(-2), block_shape[0]
        ) == B_scale.size(-2)
        assert block_shape is None or triton.cdiv(
            B.size(-1), block_shape[1]
        ) == B_scale.size(-1)
    elif use_int8_w8a16 or use_int4_w4a16:
        assert B_scale is not None
        assert block_shape is None or block_shape[0] == 0
    else:
        assert A_scale is None
        assert B_scale is None

    M = A.size(0)
    num_tokens = M * top_k
    if sorted_token_ids is not None:
        EM = sorted_token_ids.size(0)
        if A.size(0) < config["BLOCK_SIZE_M"]:
            EM = min(
                sorted_token_ids.size(0), A.size(0) * top_k * config["BLOCK_SIZE_M"]
            )
    else:
        EM = num_tokens * config["BLOCK_SIZE_M"]

    #  FUSE_SILU means B.size(1) contains both Gate and Up. N is halved.
    actual_N = B.size(1) // 2 if FUSE_SILU else B.size(1)
    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(actual_N, META["BLOCK_SIZE_N"]),
    )
    HAS_BIAS = B_bias is not None

    config = config.copy()
    if config.get("INT8_ACCUMULATOR", False):
        # A false generic layout flag is not a vendor kernel parameter.
        config.pop("SWAP_AB", None)
    config["SPLIT_K"] = 1
    BLOCK_SIZE_K = config.pop("BLOCK_SIZE_K")
    if block_shape is not None:
        BLOCK_SIZE_K = min(BLOCK_SIZE_K, min(block_shape[0], block_shape[1]))

    use_int32_offsets = config.pop("USE_INT32_OFFSETS", False)
    pair_gate_up_dot = config.pop("PAIR_GATE_UP_DOT", False)

    # PPU small-M naive path: per-row GEMV kernel (mirrors DeepGemm Gemvt).
    # No BLOCK_M tiling -> no 1/16 MMA-row waste for one-token-per-expert
    # routing. Only for plain-half, non-fused, non-direct-sum calls, and only
    # where per-row work is large enough to amortise the block: >=32 routed
    # rows and N >= 1024 (measured: wins on M=8/2I=2048, regresses on M=1
    # and small-N shapes, which keep the tiled kernel).
    if (
        sorted_token_ids is None
        and not FUSE_SILU
        and not direct_sum
        and not (use_int8_w8a16 or use_int4_w4a16)
        and A_scale is None
        and B_scale is None
        and num_tokens >= 32
        and actual_N >= 1024
    ):
        _g = _GEMV_CFG
        if _g is not None:
            gemv_block_n = _g["BLOCK_N"]
            gemv_block_k = _g["BLOCK_K"]
            gemv_warps = _g.get("num_warps", 1)
            gemv_stages = _g.get("num_stages", 3)
        else:
            gemv_block_n = 128
            gemv_block_k = 32
            gemv_warps = 1
            gemv_stages = 2
        grid_gemv = (num_tokens * triton.cdiv(actual_N, gemv_block_n),)
        fused_moe_gemv_kernel[grid_gemv](
            A,
            B,
            C,
            topk_weights,
            expert_ids,
            num_tokens,
            B.size(1),  # N
            B.size(2),  # K
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            C.stride(1),
            C.stride(2),
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            top_k=top_k,
            compute_type=compute_type,
            BLOCK_N=gemv_block_n,
            BLOCK_K=gemv_block_k,
            N_DIVISIBLE_BY_BLOCK_N=(actual_N % gemv_block_n == 0),
            num_warps=gemv_warps,
            num_stages=gemv_stages,
        )
        return

    fused_moe_kernel[grid](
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
        B.size(1),  # N
        B.size(2),  # K
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        A_scale.stride(0) if A_scale is not None and A_scale.ndim == 2 else 0,
        A_scale.stride(1) if A_scale is not None and A_scale.ndim == 2 else 0,
        B_scale.stride(0) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_scale.stride(2) if B_scale is not None and B_scale.ndim == 3 else 0,
        B_scale.stride(1) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_bias.stride(0) if B_bias is not None else 0,
        B_bias.stride(1) if B_bias is not None else 0,
        0 if block_shape is None else block_shape[0],
        0 if block_shape is None else block_shape[1],
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        per_channel_quant=per_channel_quant,
        naive_block_assignment=(sorted_token_ids is None),
        HAS_BIAS=HAS_BIAS,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        K_DIVISIBLE_BY_BLOCK_K=(B.size(2) % BLOCK_SIZE_K == 0),
        N_DIVISIBLE_BY_BLOCK_N=(actual_N % config["BLOCK_SIZE_N"] == 0),
        PAIR_GATE_UP_DOT=pair_gate_up_dot,
        DIRECT_SUM=direct_sum,
        OUT_TOP_K=out_top_k,
        USE_INT32_OFFSETS=use_int32_offsets,
        FUSE_SILU=FUSE_SILU,
        **config,
    )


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
) -> None:
    """Dispatch to the appropriate fused MoE kernel based on quantization flags."""
    assert topk_weights is not None or not mul_routed_weight
    assert topk_weights is None or topk_weights.stride(1) == 1
    assert sorted_token_ids is None or sorted_token_ids.stride(0) == 1

    # M = A.size(0)
    # num_tokens = M * top_k

    if False:
        # TODO: Other precision-specific implementations
        # use_fp8_w8a8,
        # use_int8_w8a8,
        # use_int8_w8a16,
        # use_int4_w4a16,
        pass
    if (use_int8_w8a16 or use_int4_w4a16) and (
        block_shape is not None and block_shape[1] > 0
    ):
        assert B_bias is None
        invoke_fused_moe_wna16_triton_kernel(
            A,
            B,
            C,
            B_scale,
            B_zp,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            top_k,
            config,
            compute_type,
            use_int8_w8a16,
            use_int4_w4a16,
            block_shape,
        )
    else:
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
        )


_GEMV_CFG = None  # optional gemv tuning override: {"BLOCK_N":..,"BLOCK_K":..}


_GROUPED_INT8_CFG = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_K_GATHER": 512,
    "BLOCK_SIZE_N1": 256,
    "BLOCK_SIZE_K1": 64,
    "WARPS1": 8,
    "STAGES1": 3,
    "BLOCK_SIZE_N2": 256,
    "BLOCK_SIZE_K2": 64,
    "WARPS2": 8,
    "STAGES2": 3,
}


def _grouped_int8_precheck(
    use_int8_w8a8,
    per_channel_quant,
    use_fp8_w8a8,
    use_int8_w8a16,
    use_int4_w4a16,
    block_shape,
    expert_map,
    w1_bias,
    w2_bias,
    activation_enum,
    apply_router_weight_on_input,
    tokens,
    top_k,
    K,
    N,
):
    """Shape/dtype checks for the grouped INT8 path that skip routed ids."""
    if not use_int8_w8a8 or not per_channel_quant:
        return False
    if use_fp8_w8a8 or use_int8_w8a16 or use_int4_w4a16:
        return False
    if block_shape is not None or expert_map is not None:
        return False
    if w1_bias is not None or w2_bias is not None:
        return False
    if activation_enum is not MoEActivation.SILU or apply_router_weight_on_input:
        return False
    if tokens * top_k < 4096:
        return False
    intermediate_size = N // 2
    if (
        intermediate_size <= 0 or (intermediate_size & (intermediate_size - 1)) != 0
    ):  # fused silu kernel needs a power-of-two row
        return False
    if N % _GROUPED_INT8_CFG["BLOCK_SIZE_N1"]:
        return False
    if (
        intermediate_size % _GROUPED_INT8_CFG["BLOCK_SIZE_K2"]
        or K % _GROUPED_INT8_CFG["BLOCK_SIZE_N2"]
    ):
        return False
    if K % _GROUPED_INT8_CFG["BLOCK_SIZE_K1"]:
        return False
    return True


def _grouped_tile_bm(tokens, top_k, intermediate_size):
    """Half-height tiles for narrow experts and tiny batches (measured on Qwen)."""
    if intermediate_size <= 128 or (
        tokens * top_k <= 16384 and intermediate_size <= 512
    ):
        return 64
    return 128


def _grouped_int8_layout_ok(x, w1, w2, w1_scale, w2_scale, weights, ids):
    """Grouped kernels use dense rows and store the gate and output as BF16."""
    return (
        x.dtype == torch.bfloat16
        and w1.dtype == w2.dtype == torch.int8
        and w1_scale is not None
        and w2_scale is not None
        and w1_scale.dtype == w2_scale.dtype == torch.float32
        and w1_scale.shape in (w1.shape[:2], (*w1.shape[:2], 1))
        and w2_scale.shape in (w2.shape[:2], (*w2.shape[:2], 1))
        and weights.dtype in (torch.float32, torch.bfloat16)
        and ids.dtype in (torch.int32, torch.int64)
        and all(
            t.device == x.device and t.is_contiguous()
            for t in (x, w1, w2, w1_scale, w2_scale, weights, ids)
        )
    )


def _can_read_padded_rows():
    # When capture status is unknown prefer the device-counted fallback.
    try:
        return not torch_device_fn.is_current_stream_capturing()
    except (AttributeError, RuntimeError, NotImplementedError):
        return False


def _run_grouped_int8(
    a_q,
    a_scale,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    tokens,
    top_k,
    out,
    align_bm=128,
):
    cfg = dict(_GROUPED_INT8_CFG)
    intermediate_size = w1.size(1) // 2
    bm = _grouped_tile_bm(tokens, top_k, intermediate_size)
    cfg["BLOCK_SIZE_M"] = bm
    if bm == 64:
        cfg.update(WARPS1=4, STAGES1=4)
    if intermediate_size <= 128:
        # Narrow experts: reading A through the routed ids beats materializing
        # the gathered copy (measured 2.19 ms vs 2.44 ms on Qwen I=128).
        cfg["DIRECT_A"] = True
    return run_int8_grouped(
        a_q,
        a_scale.view(-1),
        w1,
        w1_scale,
        w2,
        w2_scale,
        topk_weights.reshape(-1),
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        tokens,
        top_k,
        out,
        cfg,
        _HAS_TLE,
        align_bm=align_bm,
    )


def _fused_experts_impl(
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
) -> torch.Tensor:
    logger.debug("GEMS FUSED MOE")
    assert (
        activation == "silu"
    ), f"Only 'silu' activation is supported, got {activation}"

    # PPU: fp8 (e4m3fn) and MXFP (ocp_mx_scheme) are not supported by the
    # architecture (fp8e4nv unsupported; MXFP relies on the same MMA path).
    if use_fp8_w8a8 or ocp_mx_scheme is not None:
        raise NotImplementedError(
            "PPU: fp8_w8a8 / ocp_mx_scheme not supported (thead fused_moe)"
        )

    activation_enum = MoEActivation.from_str(activation)

    # Check constraints
    if use_int4_w4a16:
        # INT4 stored unpacked in INT8 containers (full K dim)
        assert hidden_states.size(1) == w1.size(
            2
        ), f"Hidden size mismatch {hidden_states.size(1)} != {w1.size(2)}"
    else:
        assert hidden_states.size(1) == w1.size(
            2
        ), f"Hidden size mismatch {hidden_states.size(1)} != {w1.size(2)}"

    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"
    if use_int8_w8a8:
        if (
            topk_ids.ndim != 2
            or topk_ids.size(0) != hidden_states.size(0)
            or topk_ids.size(1) == 0
            or not topk_ids.is_contiguous()
            or not topk_weights.is_contiguous()
            or not hidden_states.is_contiguous()
            or w1.size(1) % 2
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or topk_weights.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or w1.dtype != torch.int8
            or w2.dtype != torch.int8
            or w1_scale is None
            or w2_scale is None
            or any(
                t.device != hidden_states.device
                for t in (w1, w2, w1_scale, w2_scale, topk_weights, topk_ids)
            )
            or (
                per_channel_quant
                and (
                    w1_scale.shape not in (w1.shape[:2], (*w1.shape[:2], 1))
                    or w2_scale.shape not in (w2.shape[:2], (*w2.shape[:2], 1))
                )
            )
            or w2.shape != (w1.size(0), hidden_states.size(1), w1.size(1) // 2)
        ):
            raise NotImplementedError(
                "PPU W8A8 requires dense inputs and routing with compatible projections"
            )
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.stride(-1) == 1, "w1 layout"
    assert w2.stride(-1) == 1, "w2 layout"

    # GEMM and GEMV consume the caller's weight strides directly. An implicit
    # transpose backed by a bounded cache thrashes across MoE layers and can
    # record full-weight copies into every graph replay. Keep the original
    # weights instead, without persistent copies or memory-pressure queries.
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]

    num_tokens = hidden_states.size(0)
    E, N, _ = w1.size()
    K = w2.size(1)
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)

    CHUNK_SIZE: int = 32 * 1024
    M = min(num_tokens, CHUNK_SIZE)

    config_dtype = _get_config_dtype_str(
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        dtype=hidden_states.dtype,
    )
    is_plain_half_config = config_dtype in _PLAIN_HALF_CONFIG_DTYPES
    is_fp8_blockwise = config_dtype == "fp8_w8a8" and block_shape is not None

    quant_dtype = _get_config_quant_dtype(
        use_int8_w8a8=use_int8_w8a8,
    )

    get_moe_config = functools.partial(
        try_get_optimal_moe_config,
        w1.size(),
        w2.size(),
        top_k_num,
        config_dtype,
        block_shape=block_shape,
        E=E,
        return_is_embedded=True,
        use_int8_w8a8=use_int8_w8a8,
    )

    base_config, is_embedded_config = get_moe_config(M)

    # cache1 and cache3 share memory (non-overlapping lifetime)
    cache13 = torch.empty(
        M * top_k_num * max(N, K),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    intermediate_cache1 = cache13[: M * top_k_num * N].view(M, top_k_num, N)
    intermediate_cache3 = cache13[: M * top_k_num * K].view(M, top_k_num, K)

    # cache2 needs separate memory (concurrent with cache1)
    activation_out_dim = MoEActivation.adjust_N_for_activation(N, activation_enum)
    intermediate_cache2 = torch.empty(
        (M * top_k_num, activation_out_dim),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )

    if hidden_states.dtype == torch.bfloat16:
        compute_type = tl.bfloat16
    elif hidden_states.dtype == torch.float16:
        compute_type = tl.float16
    elif hidden_states.dtype == torch.float32:
        compute_type = tl.float32
    else:
        raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

    out_hidden_states = torch.empty_like(hidden_states)

    # Dequant INT8/INT4 weights (Triton can't do mixed-dtype dot)
    if use_int8_w8a16 or use_int4_w4a16:
        w1 = w1.to(hidden_states.dtype) * w1_scale.unsqueeze(-1).to(hidden_states.dtype)
        w1_scale = None
        w2 = w2.to(hidden_states.dtype) * w2_scale.unsqueeze(-1).to(hidden_states.dtype)
        w2_scale = None
        use_int8_w8a16 = False
        use_int4_w4a16 = False

    direct_sum_supported = is_plain_half_config or is_fp8_blockwise

    _FUSE_SILU_SMALL_M_TOKENS = 256

    # PPU: for large M, fused GEMM1 (dual accumulator) measures 11-20%
    # slower than the non-fused path (FUSE_SILU experiments, 2026-08-13),
    # so large M keeps non-fused. Small M prefers fusion (per-launch fixed
    # cost dominates; V4 measured the padded fused kernel ~3x faster on
    # M<=128, 2026-08-14).
    can_use_fused_silu = (
        num_tokens < _FUSE_SILU_SMALL_M_TOKENS
        and activation_enum in (MoEActivation.SILU, MoEActivation.SWIGLUOAI)
        and w1_bias is None
        and expert_map is None  # Fused kernel doesn't handle EP -1 experts
    )

    for chunk in range((num_tokens // CHUNK_SIZE) + 1):
        begin_chunk_idx, end_chunk_idx = (
            chunk * CHUNK_SIZE,
            min((chunk + 1) * CHUNK_SIZE, num_tokens),
        )
        curr_hidden_states = hidden_states[begin_chunk_idx:end_chunk_idx]
        tokens_in_chunk, _ = curr_hidden_states.size()

        if tokens_in_chunk == 0:
            break

        if tokens_in_chunk < CHUNK_SIZE and chunk > 0:
            # Adjust cache size for last chunk
            intermediate_cache1 = intermediate_cache1[:tokens_in_chunk]
            intermediate_cache2 = intermediate_cache2[
                : tokens_in_chunk * topk_ids.size(1)
            ]
            intermediate_cache3 = intermediate_cache3[:tokens_in_chunk]
            base_config, is_embedded_config = get_moe_config(tokens_in_chunk)

        curr_topk_ids = topk_ids[begin_chunk_idx:end_chunk_idx]
        curr_topk_weights = topk_weights[begin_chunk_idx:end_chunk_idx]
        qcurr_hidden_states, a1q_scale = moe_kernel_quantize_input(
            A=curr_hidden_states,
            A_scale=a1_scale,
            quant_dtype=quant_dtype,
            per_act_token_quant=per_channel_quant,
            block_shape=block_shape,
            ocp_mx_scheme=ocp_mx_scheme,
        )

        SPARSITY_FACTOR = 4
        naive_block_assignment = (
            expert_map is None
            and tokens_in_chunk * top_k_num * SPARSITY_FACTOR <= global_num_experts
            and not (
                (use_int8_w8a16 or use_int4_w4a16)
                and block_shape is not None
                and block_shape[1] > 0
            )
        )

        # Decide once: both alignment and GEMM must use the same BLOCK_SIZE_M.
        grouped = (
            not naive_block_assignment
            and _grouped_int8_precheck(
                use_int8_w8a8,
                per_channel_quant,
                use_fp8_w8a8,
                use_int8_w8a16,
                use_int4_w4a16,
                block_shape,
                expert_map,
                w1_bias,
                w2_bias,
                activation_enum,
                apply_router_weight_on_input,
                tokens_in_chunk,
                top_k_num,
                K,
                N,
            )
            and _grouped_int8_layout_ok(
                curr_hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                curr_topk_weights,
                curr_topk_ids,
            )
            and _can_read_padded_rows()
        )
        _align_bm = base_config["BLOCK_SIZE_M"]
        if not naive_block_assignment:
            if grouped:
                _align_bm = _grouped_tile_bm(tokens_in_chunk, top_k_num, N // 2)
            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                moe_align_block_size_no_tle(
                    curr_topk_ids,
                    _align_bm,
                    global_num_experts,
                    expert_map,
                    # ignore_invalid_experts=True,
                )
            )
        else:
            max_num_tokens_padded = topk_ids.numel() * base_config["BLOCK_SIZE_M"]
            expert_ids = curr_topk_ids.view(-1)
            num_tokens_post_padded = torch.empty(
                (1), dtype=torch.int32, device=topk_ids.device
            )
            num_tokens_post_padded.fill_(max_num_tokens_padded)
            sorted_token_ids = None

        if grouped:
            _run_grouped_int8(
                qcurr_hidden_states,
                a1q_scale,
                w1,
                w1_scale,
                w2,
                w2_scale,
                curr_topk_weights,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                tokens_in_chunk,
                top_k_num,
                intermediate_cache3.view(-1, K),
                align_bm=_align_bm,
            )
            moe_sum(
                intermediate_cache3,
                out_hidden_states[begin_chunk_idx:end_chunk_idx],
            )
            continue

        # 1. Extract a unified boolean flag for GEMM1 fusion and select config
        do_fuse_silu = can_use_fused_silu and not naive_block_assignment
        use_half_gemm_fast_paths = not is_embedded_config and is_plain_half_config

        gemm1_config = base_config
        if do_fuse_silu and use_int8_w8a8:
            gemm1_config = _gemm1_config(
                qcurr_hidden_states,
                w1,
                intermediate_cache1,
                a1q_scale,
                w1_scale,
                top_k_num,
                base_config,
                compute_type,
                use_fp8_w8a8,
                use_int8_w8a8,
                use_int8_w8a16,
                use_int4_w4a16,
                per_channel_quant,
                block_shape,
                w1_bias,
                False,
                False,
                apply_router_weight_on_input,
            )
            # The bounded INT32 path must finish GEMM1 before SiLU activation.
            do_fuse_silu = not gemm1_config.get("INT8_ACCUMULATOR", False)
        if do_fuse_silu and use_half_gemm_fast_paths:
            gemm1_config, _ = get_moe_config(
                tokens_in_chunk,
                gemm_stage="gemm1",
                enable_gemm_fast_path=True,
            )

        # 2. Dynamically determine the differing parameters based on the fusion flag
        if do_fuse_silu:
            # Output goes directly to cache 2 with adjusted dimensions
            out_cache = intermediate_cache2.view(
                tokens_in_chunk, top_k_num, activation_out_dim
            )
            # Fused kernel weight handling depends on apply_router_weight_on_input
            if apply_router_weight_on_input:
                weights_arg = curr_topk_weights
            else:
                weights_arg = None
        else:
            # Standard path outputs to cache 1
            out_cache = intermediate_cache1
            # Standard path always passes the weights
            weights_arg = curr_topk_weights

        # 3. Unified GEMM1 dispatch call to eliminate redundant code blocks
        dispatch_fused_moe_kernel(
            qcurr_hidden_states,
            w1,
            out_cache,  # Dynamically assigned output buffer
            a1q_scale,
            w1_scale,
            w1_zp,
            weights_arg,  # Dynamically assigned weights argument
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            apply_router_weight_on_input,
            top_k_num,
            gemm1_config,
            compute_type=compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            block_shape=block_shape,
            B_bias=w1_bias,
            FUSE_SILU=do_fuse_silu,  # Master switch for the kernel
        )

        # 4. Apply activation separately if the fused path was not taken
        if not do_fuse_silu:
            apply_moe_activation(
                activation_enum, intermediate_cache2, intermediate_cache1.view(-1, N)
            )

        # 5. Quantize activated intermediate for GEMM2
        qintermediate_cache2, a2q_scale = moe_kernel_quantize_input(
            A=intermediate_cache2,
            A_scale=a2_scale,
            quant_dtype=quant_dtype,
            per_act_token_quant=per_channel_quant,
            block_shape=block_shape,
            ocp_mx_scheme=ocp_mx_scheme,
        )

        if expert_map is not None:
            intermediate_cache3.zero_()

        # 6. Select GEMM2 config and output buffer/reduction path
        gemm2_config = base_config
        if use_half_gemm_fast_paths:
            gemm2_config, _ = get_moe_config(
                tokens_in_chunk,
                gemm_stage="gemm2",
                enable_gemm_fast_path=True,
            )
        use_direct_sum = (
            not is_embedded_config
            and direct_sum_supported
            and tokens_in_chunk >= MOE_DIRECT_SUM_MIN_TOKENS
            and expert_map is None
            and not apply_router_weight_on_input
        )
        if use_direct_sum:
            gemm2_output = out_hidden_states[begin_chunk_idx:end_chunk_idx].view(
                tokens_in_chunk, 1, K
            )
            gemm2_output.zero_()
        else:
            gemm2_output = intermediate_cache3

        # 7. Dispatch GEMM2
        dispatch_fused_moe_kernel(
            qintermediate_cache2,
            w2,
            gemm2_output,
            a2q_scale,
            w2_scale,
            w2_zp,
            curr_topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            not apply_router_weight_on_input,
            1,
            gemm2_config,
            compute_type=compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            block_shape=block_shape,
            B_bias=w2_bias,
            FUSE_SILU=False,
            direct_sum=use_direct_sum,
            out_top_k=top_k_num,
        )

        # 8. Reduce GEMM2 top-k outputs unless direct_sum wrote final output directly
        if not use_direct_sum:
            moe_sum(
                intermediate_cache3.view(*intermediate_cache3.size()),
                out_hidden_states[begin_chunk_idx:end_chunk_idx],
            )

    return out_hidden_states


def fused_experts_impl(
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
    ocp_mx_scheme: str | None = None,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused MoE forward with the vLLM fused_experts_impl signature.

    Always allocates and returns a new output tensor.
    """
    return _fused_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        per_channel_quant=per_channel_quant,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_zp=w1_zp,
        w2_zp=w2_zp,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
    )


def _supports_int8_moe(device_index: int) -> bool:
    props = torch.cuda.get_device_properties(device_index)
    supported = (
        props.name == "PPU-ZW810E"
        and props.major == 8
        and props.minor == 0
        and props.warp_size == 32
    )
    return supported


def _gemm1_config(
    A,
    B,
    C,
    A_scale,
    B_scale,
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
    FUSE_SILU,
    direct_sum,
    mul_routed_weight,
):
    m = A.size(0)
    if not (
        0 < m <= 8192
        and "INT8_ACCUMULATOR" not in config
        and not config.get("SWAP_AB", False)
        and A.device.type == "cuda"
        and A.dtype == torch.int8
        and B.dtype == torch.int8
        and C.dtype == torch.bfloat16
        and compute_type == tl.bfloat16
        and tuple(A.shape) == (m, 6144)
        and tuple(B.shape) == (128, 768, 6144)
        and tuple(C.shape) == (m, 4, 768)
        and top_k == 4
        and use_int8_w8a8
        and per_channel_quant
        and not any(
            (
                use_fp8_w8a8,
                use_int8_w8a16,
                use_int4_w4a16,
                FUSE_SILU,
                direct_sum,
                mul_routed_weight,
            )
        )
        and block_shape is None
        and B_bias is None
        and A_scale is not None
        and B_scale is not None
        and A_scale.dtype == B_scale.dtype == torch.float32
        and tuple(A_scale.shape) == (m, 1)
        and tuple(B_scale.shape) in ((128, 768), (128, 768, 1))
        and all(
            t.device == A.device and t.is_contiguous()
            for t in (A, B, C, A_scale, B_scale)
        )
    ):
        return config
    if not _supports_int8_moe(A.device.index):
        return config
    tuned = dict(config)
    tuned["INT8_ACCUMULATOR"] = True
    return tuned


def _use_gemm2_int32(
    A,
    B,
    C,
    A_scale,
    B_scale,
    topk_weights,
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
    FUSE_SILU,
    direct_sum,
    mul_routed_weight,
):
    """Reuse upstream INT32_DOWN only for the retained 810E GEMM2 shapes."""
    if not (
        top_k == 1
        and C.ndim == 3
        and C.size(0) in (1024, 8192)
        and "INT8_ACCUMULATOR" not in config
        and not config.get("SWAP_AB", False)
        and set(config).issubset(
            {
                "BLOCK_SIZE_M",
                "BLOCK_SIZE_N",
                "BLOCK_SIZE_K",
                "GROUP_SIZE_M",
                "SPLIT_K",
                "num_warps",
                "num_stages",
                "USE_INT32_OFFSETS",
                "PAIR_GATE_UP_DOT",
                "SWAP_AB",
            }
        )
        and A.device.type == "cuda"
        and A.dtype == B.dtype == torch.int8
        and C.dtype == torch.bfloat16
        and compute_type == tl.bfloat16
        and tuple(A.shape) == (C.size(0) * 4, 384)
        and tuple(B.shape) == (128, 6144, 384)
        and tuple(C.shape) == (C.size(0), 4, 6144)
        and use_int8_w8a8
        and per_channel_quant
        and mul_routed_weight
        and not any(
            (use_fp8_w8a8, use_int8_w8a16, use_int4_w4a16, FUSE_SILU, direct_sum)
        )
        and block_shape is None
        and B_bias is None
        and A_scale is not None
        and B_scale is not None
        and A_scale.dtype == B_scale.dtype == torch.float32
        and tuple(A_scale.shape) == (C.size(0) * 4, 1)
        and tuple(B_scale.shape) in ((128, 6144), (128, 6144, 1))
        and topk_weights is not None
        and topk_weights.dtype in (torch.float32, torch.bfloat16)
        and tuple(topk_weights.shape) == (C.size(0), 4)
        and all(
            t.device == A.device and t.is_contiguous()
            for t in (A, B, C, A_scale, B_scale, topk_weights)
        )
    ):
        return False
    return _supports_int8_moe(A.device.index)


# ---------------------------------------------------------------------------
# INT8 grouped MoE pipeline (inlined; previously fused_moe_int8_grouped.py)


# TLE primitive actually used by the THead INT8 grouped GEMMs.
_THEAD_TLE_FEATURES = ("load",)


def _supports_grouped_tle(tle_api):
    try:
        return bool(tle_api.is_tle_supported(_THEAD_TLE_FEATURES))
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False


try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as _tle
except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
    _tle = None
    _HAS_TLE = False
else:
    _HAS_TLE = _supports_grouped_tle(tle_api)


@triton.jit
def gather_i8_kernel(
    src,
    dst,
    src_scale,
    dst_scale,
    sorted_ids,
    num_valid,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TOPK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tid = tl.load(sorted_ids + row)
    valid = tid < num_valid
    tidx = tl.where(valid, tid // TOPK, 0).to(tl.int64)
    src_base = src + tidx * K
    dst_base = dst + row * K
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = (offs < K) & valid
        v = tl.load(src_base + offs, mask=mask, other=0)
        tl.store(dst_base + offs, v, mask=offs < K)
    s = tl.load(src_scale + tidx, mask=valid, other=0.0)
    tl.store(dst_scale + row, s)


@triton.jit
def group_gemm_i8_kernel(
    a_q,
    w,
    w_scale,
    a_scale,
    out,
    expert_ids,
    num_padded,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_TLE: tl.constexpr,
    EXPERT_RATIO: tl.constexpr,
    SWIZZLE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m, pid_n = _swizzle_block_idx(pid, tl.cdiv(num_padded, BM), N // BN, SWIZZLE_M)
    if pid_m * BM >= num_padded:
        return
    e = tl.load(expert_ids + pid_m // EXPERT_RATIO).to(tl.int64)
    a_bp = tl.make_block_ptr(
        a_q + pid_m.to(tl.int64) * BM * K, (BM, K), (K, 1), (0, 0), (BM, BK), (1, 0)
    )
    b_bp = tl.make_block_ptr(
        w + e * N * K, (K, N), (1, K), (0, pid_n * BN), (BK, BN), (0, 1)
    )
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in range(0, K, BK):
        if USE_TLE:
            a = _tle.load(a_bp, is_async=True)
            b = _tle.load(b_bp, is_async=True)
        else:
            a = tl.load(a_bp)
            b = tl.load(b_bp)
        acc += tl.dot(a, b)
        a_bp = tl.advance(a_bp, (0, BK))
        b_bp = tl.advance(b_bp, (BK, 0))
    rows = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    as_row = tl.load(a_scale + rows)
    sc = tl.load(w_scale + e * N + cols)
    y = acc.to(tl.float32) * as_row[:, None] * sc[None, :]
    tl.store(out + rows[:, None] * N + cols[None, :], y.to(tl.bfloat16))


@triton.jit
def silu_mul_quant_i8_kernel(x, out, scale, INTERMEDIATE_SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, INTERMEDIATE_SIZE)
    g = tl.load(x + row * 2 * INTERMEDIATE_SIZE + offs).to(tl.float32)
    u = tl.load(x + row * 2 * INTERMEDIATE_SIZE + INTERMEDIATE_SIZE + offs).to(
        tl.float32
    )
    act = (g / (1.0 + tl.exp(-g))) * u
    s = tl.maximum(tl.max(tl.abs(act)) / 127.0, 1e-8)
    q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(act / s), -127.0), 127.0)
    tl.store(out + row * INTERMEDIATE_SIZE + offs, q.to(tl.int8))
    tl.store(scale + row, s)


@triton.jit
def quant_per_token_i8_kernel(x, out, scale, N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    v = tl.load(x + row * N + offs).to(tl.float32)
    amax = tl.max(tl.abs(v))
    s = tl.maximum(amax / 127.0, 1e-8)
    q = tl.extra.cuda.libdevice.rint(v / s)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    tl.store(out + row * N + offs, q.to(tl.int8))
    tl.store(scale + row, s)


@triton.jit
def group_gemm2_i8_kernel(
    a_q,
    w2,
    w2_scale,
    a_scale,
    topk_weights,
    sorted_ids,
    out,
    expert_ids,
    num_padded,
    num_valid,
    K: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TOPK: tl.constexpr,
    USE_TLE: tl.constexpr,
    EXPERT_RATIO: tl.constexpr,
    SWIZZLE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m, pid_n = _swizzle_block_idx(pid, tl.cdiv(num_padded, BM), H // BN, SWIZZLE_M)
    if pid_m * BM >= num_padded:
        return
    e = tl.load(expert_ids + pid_m // EXPERT_RATIO).to(tl.int64)
    a_bp = tl.make_block_ptr(
        a_q + pid_m.to(tl.int64) * BM * K, (BM, K), (K, 1), (0, 0), (BM, BK), (1, 0)
    )
    b_bp = tl.make_block_ptr(
        w2 + e * H * K, (K, H), (1, K), (0, pid_n * BN), (BK, BN), (0, 1)
    )
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in range(0, K, BK):
        if USE_TLE:
            a = _tle.load(a_bp, is_async=True)
            b = _tle.load(b_bp, is_async=True)
        else:
            a = tl.load(a_bp)
            b = tl.load(b_bp)
        acc += tl.dot(a, b)
        a_bp = tl.advance(a_bp, (0, BK))
        b_bp = tl.advance(b_bp, (BK, 0))
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    tid = tl.load(sorted_ids + rows)
    valid = tid < num_valid
    tok = tl.where(valid, tid // TOPK, 0).to(tl.int64)
    slot = tl.where(valid, tid % TOPK, 0)
    as_row = tl.load(a_scale + rows)
    sc = tl.load(w2_scale + e * H + cols)
    w = tl.load(topk_weights + tok * TOPK + slot, mask=valid, other=0.0)
    y = acc.to(tl.float32) * as_row[:, None] * sc[None, :] * w[:, None]
    base = (tok * TOPK + slot)[:, None] * H
    tl.store(out + base + cols[None, :], y.to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def group_gemm_i8_direct_kernel(
    a_q,
    w,
    w_scale,
    a_scale,
    sorted_ids,
    out,
    expert_ids,
    num_padded,
    num_valid,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TOPK: tl.constexpr,
    USE_TLE: tl.constexpr,
    EXPERT_RATIO: tl.constexpr,
    SWIZZLE_M: tl.constexpr,
):
    """First MoE GEMM reading A rows through the routed ids (no gather buffer)."""
    pid = tl.program_id(0)
    pid_m, pid_n = _swizzle_block_idx(pid, tl.cdiv(num_padded, BM), N // BN, SWIZZLE_M)
    if pid_m * BM >= num_padded:
        return
    e = tl.load(expert_ids + pid_m // EXPERT_RATIO).to(tl.int64)
    rows = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    tid = tl.load(sorted_ids + rows)
    valid = tid < num_valid
    tok = tl.where(valid, tid // TOPK, 0).to(tl.int64)
    b_bp = tl.make_block_ptr(
        w + e * N * K, (K, N), (1, K), (0, pid_n * BN), (BK, BN), (0, 1)
    )
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        a = tl.load(
            a_q + tok[:, None] * K + (k + tl.arange(0, BK))[None, :],
            mask=valid[:, None],
            other=0,
        )
        if USE_TLE:
            b = _tle.load(b_bp, is_async=True)
        else:
            b = tl.load(b_bp)
        acc += tl.dot(a, b)
        b_bp = tl.advance(b_bp, (BK, 0))
    cols = pid_n * BN + tl.arange(0, BN)
    as_row = tl.load(a_scale + tok, mask=valid, other=0.0)
    sc = tl.load(w_scale + e * N + cols)
    y = acc.to(tl.float32) * as_row[:, None] * sc[None, :]
    tl.store(out + rows[:, None] * N + cols[None, :], y.to(tl.bfloat16))


@triton.jit
def _swizzle_block_idx(pid, num_m_blocks, num_n_blocks, GROUP_M: tl.constexpr):
    """Map a linear CTA id to (m, n) with GROUP_M m-blocks per n group (L2 reuse)."""
    blocks_per_group = num_n_blocks * GROUP_M
    group = pid // blocks_per_group
    first_m = group * GROUP_M
    in_group = pid % blocks_per_group
    m_in_group = tl.minimum(num_m_blocks - first_m, GROUP_M)
    m_block = first_m + (in_group % m_in_group)
    n_block = in_group // m_in_group
    return m_block, n_block


def run_int8_grouped(
    a_q,
    a_scale,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    num_valid_tokens,
    top_k,
    out,
    cfg,
    use_tle,
    align_bm=128,
):
    num_tokens, K = a_q.shape
    E, N1, _ = w1.shape
    H = w2.shape[1]
    intermediate_size = N1 // 2
    BM = cfg["BLOCK_SIZE_M"]
    padded = int(num_tokens_post_padded.item())
    padded = ((padded + BM - 1) // BM) * BM
    expert_ratio = align_bm // BM if align_bm >= BM else 1
    num_valid = num_tokens * top_k
    dev = a_q.device
    bn1 = cfg["BLOCK_SIZE_N1"]
    bk1 = cfg["BLOCK_SIZE_K1"]
    bn2 = cfg["BLOCK_SIZE_N2"]
    bk2 = cfg["BLOCK_SIZE_K2"]
    swizzle = cfg.get("SWIZZLE_M", 2)

    gate_up = torch.empty((padded, N1), dtype=torch.bfloat16, device=dev)
    if cfg.get("DIRECT_A", False):
        # Narrow experts: read A through the routed ids instead of materializing
        # the gathered copy (saves a padded x K round trip).
        group_gemm_i8_direct_kernel[((padded // BM) * (N1 // bn1),)](
            a_q,
            w1,
            w1_scale,
            a_scale,
            sorted_token_ids,
            gate_up,
            expert_ids,
            padded,
            num_valid,
            K,
            N1,
            BM,
            bn1,
            bk1,
            top_k,
            use_tle,
            expert_ratio,
            swizzle,
            num_warps=cfg["WARPS1"],
            num_stages=cfg.get("STAGES1", 4),
        )
    else:
        a_g = torch.empty((padded, K), dtype=torch.int8, device=dev)
        as_g = torch.empty((padded,), dtype=torch.float32, device=dev)
        gather_i8_kernel[(padded,)](
            a_q,
            a_g,
            a_scale,
            as_g,
            sorted_token_ids,
            num_valid,
            K,
            cfg["BLOCK_K_GATHER"],
            top_k,
            num_warps=4,
            num_stages=2,
        )
        group_gemm_i8_kernel[((padded // BM) * (N1 // bn1),)](
            a_g,
            w1,
            w1_scale,
            as_g,
            gate_up,
            expert_ids,
            padded,
            K,
            N1,
            BM,
            bn1,
            bk1,
            use_tle,
            expert_ratio,
            swizzle,
            num_warps=cfg["WARPS1"],
            num_stages=cfg.get("STAGES1", 4),
        )

    act_q = torch.empty((padded, intermediate_size), dtype=torch.int8, device=dev)
    act_s = torch.empty((padded,), dtype=torch.float32, device=dev)
    silu_mul_quant_i8_kernel[(padded,)](
        gate_up, act_q, act_s, intermediate_size, num_warps=4, num_stages=2
    )
    group_gemm2_i8_kernel[((padded // BM) * (H // bn2),)](
        act_q,
        w2,
        w2_scale,
        act_s,
        topk_weights,
        sorted_token_ids,
        out,
        expert_ids,
        padded,
        num_valid,
        intermediate_size,
        H,
        BM,
        bn2,
        bk2,
        top_k,
        use_tle,
        expert_ratio,
        swizzle,
        num_warps=cfg["WARPS2"],
        num_stages=cfg.get("STAGES2", 4),
    )
    return out


# ---------------------------------------------------------------------------
# INT8 activation quantization (inlined; previously int8_quant.py)


_MAX_SINGLE_PASS_K = 8192


@triton.jit
def _round_int8_rne(x):
    x = tl.where(x == x, x, 0.0)
    x = tl.minimum(tl.maximum(x, -128.0), 127.0)
    return tl.extra.cuda.libdevice.rint(x).to(tl.int8)


@triton.jit
def _row_scale(x, valid, storage_dtype: tl.constexpr):
    amax = tl.max(tl.where(valid, tl.abs(x), 0.0), axis=0)
    # tl.max ignores NaN; recover propagation explicitly (NaN row -> NaN scale).
    nan_term = tl.sum(tl.where(valid & (x != x), x, 0.0), axis=0)
    eps = tl.full((), 1e-10, tl.float32).to(storage_dtype).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    return amax * tl.full((), 1.0 / 127.0, tl.float32)


@triton.jit
def _per_token_quant_i8_kernel(
    input_ptr,
    output_ptr,
    scale_ptr,
    K: tl.constexpr,
    stride_im: tl.constexpr,
    stride_ik: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_K).to(tl.int64)
    valid = cols < K
    x = tl.load(input_ptr + row * stride_im + cols * stride_ik, valid, other=0)
    xf = x.to(tl.float32)
    scale = _row_scale(xf, valid, input_ptr.dtype.element_ty)
    q = _round_int8_rne(tl.div_rn(xf, scale))
    tl.store(output_ptr + row * K + cols, q, valid)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _per_token_quant_i8_wide_kernel(
    input_ptr, output_ptr, scale_ptr, K, stride_im, stride_ik, BLOCK_K: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = input_ptr + row * stride_im
    storage_dtype: tl.constexpr = input_ptr.dtype.element_ty

    amax = tl.zeros((), tl.float32)
    nan_term = tl.zeros((), tl.float32)
    for start in tl.range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K).to(tl.int64)
        valid = cols < K
        x = tl.load(base + cols * stride_ik, valid, other=0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.where(valid, tl.abs(x), 0.0), axis=0))
        nan_term += tl.sum(tl.where(valid & (x != x), x, 0.0), axis=0)

    eps = tl.full((), 1e-10, tl.float32).to(storage_dtype).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    tl.store(scale_ptr + row, scale)

    for start in tl.range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K).to(tl.int64)
        valid = cols < K
        x = tl.load(base + cols * stride_ik, valid, other=0).to(tl.float32)
        tl.store(
            output_ptr + row * K + cols, _round_int8_rne(tl.div_rn(x, scale)), valid
        )


@triton.jit
def _per_tensor_quant_i8_kernel(
    input_ptr, output_ptr, scale_ptr, numel, BLOCK: tl.constexpr
):
    scale = tl.load(scale_ptr).to(tl.float32)
    for off in range(0, numel, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(input_ptr + offs, mask, other=0).to(tl.float32)
        tl.store(output_ptr + offs, _round_int8_rne(tl.div_rn(x, scale)), mask)


@triton.jit
def _blockwise_quant_i8_kernel(
    input_ptr, output_ptr, scale_ptr, K: tl.constexpr, BK: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    ngroups = K // BK
    row = pid // ngroups
    blk = pid % ngroups
    cols = blk * BK + tl.arange(0, BK).to(tl.int64)
    x = tl.load(input_ptr + row * K + cols).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-10)
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    tl.store(output_ptr + row * K + cols, _round_int8_rne(tl.div_rn(x, scale)))
    tl.store(scale_ptr + pid, scale)


def int8_quantize_per_token(A: torch.Tensor):
    """Dynamic per-token INT8 quantization; returns (int8 values, [M, 1] scale)."""
    assert A.ndim == 2, "per-token INT8 quant expects a 2D input"
    assert A.dtype in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ), "unsupported dtype"
    M, K = A.shape
    assert K > 0, "per-token INT8 quant needs a non-empty row"
    A_q = torch.empty((M, K), device=A.device, dtype=torch.int8)
    scale = torch.empty((M, 1), device=A.device, dtype=torch.float32)
    if M:
        if K <= _MAX_SINGLE_PASS_K:
            _per_token_quant_i8_kernel[(M,)](
                A,
                A_q,
                scale,
                K,
                A.stride(0),
                A.stride(1),
                BLOCK_K=triton.next_power_of_2(K),
                num_warps=4,
            )
        else:
            _per_token_quant_i8_wide_kernel[(M,)](
                A,
                A_q,
                scale,
                K,
                A.stride(0),
                A.stride(1),
                BLOCK_K=_MAX_SINGLE_PASS_K,
                num_warps=8,
            )
    return A_q, scale


def int8_quantize_per_tensor(A: torch.Tensor, A_scale: torch.Tensor):
    """Static per-tensor INT8 quantization (scale supplied by the caller)."""
    A_q = torch.empty(A.shape, device=A.device, dtype=torch.int8)
    s = A_scale if A_scale.numel() == 1 else A_scale.reshape(1)
    if A.numel():
        _per_tensor_quant_i8_kernel[(1,)](
            A.reshape(-1),
            A_q.reshape(-1),
            s,
            A.numel(),
            BLOCK=1024,
            num_warps=4,
        )
    return A_q, A_scale


def int8_quantize_blockwise(A: torch.Tensor, block_k: int):
    """Block-wise INT8 quantization; scale shape follows the input rank."""
    assert A.size(-1) % block_k == 0, "last dim must be divisible by block_k"
    orig_shape = A.shape
    A_flat = A.reshape(-1, A.size(-1))
    M, K = A_flat.shape
    A_q = torch.empty(A_flat.shape, device=A.device, dtype=torch.int8)
    scale = torch.empty((M * (K // block_k),), device=A.device, dtype=torch.float32)
    _blockwise_quant_i8_kernel[(M * (K // block_k),)](
        A_flat, A_q, scale, K, block_k, num_warps=4
    )
    return A_q.reshape(orig_shape), scale.reshape(M, K // block_k)
