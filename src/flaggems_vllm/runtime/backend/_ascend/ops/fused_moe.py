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

"""Fused MoE kernel for Ascend"""

import functools
import logging
import os
from contextlib import contextmanager
from threading import RLock
from typing import Any, Optional

import torch
import torch_npu
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import yaml

# Using relative imports will cause the module to be not found.
from flaggems_vllm.ops.fused_moe import (
    MoEActivation,
    _per_token_int8_values,
    _round_to_int8_even,
    apply_moe_activation,
)
from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size
from flaggems_vllm.ops.mul import mul_
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.runtime.backend._ascend.ops.grouped_matmul import (
    _block_indexer,
    _get_aic_core_num,
    grouped_matmul,
)
from flaggems_vllm.runtime.backend._ascend.ops.moe_sum import moe_sum
from flaggems_vllm.utils import pointwise_dynamic

logger = logging.getLogger(__name__)

# OCP MX quantization helpers (requires amd-quark)

OCP_MX_BLOCK_SIZE = 32


@functools.lru_cache(maxsize=1)
def get_embedded_moe_configs():
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "utils", "configs", "fused_moe_config.yaml"
    )
    if not os.path.exists(config_path):
        return {}, {}
    with open(config_path, "r") as f:
        # JSON keys are strings, values are dicts where keys are M and values are configs
        data = yaml.safe_load(f)

        fallback = data.get("_FALLBACK", {})

        # We need to convert the innermost keys (which are stringified integers for M) back to integers.
        # Ensure we map the lists back to config dicts.
        keys_order = [
            "BLOCK_SIZE_M",
            "BLOCK_SIZE_N",
            "BLOCK_SIZE_K",
            "GROUP_SIZE_M",
            "num_warps",
            "num_stages",
        ]
        parsed_data = {}
        for dev, configs in data.items():
            if dev == "_FALLBACK":
                continue
            parsed_data[dev] = {}
            for k, m_dict in configs.items():
                parsed_dict = {}
                for m, v in m_dict.items():
                    if isinstance(v, list):
                        parsed_dict[int(m)] = dict(zip(keys_order, v))
                    else:
                        parsed_dict[int(m)] = v
                parsed_data[dev][k] = parsed_dict

        return parsed_data, fallback


def dequant_mxfp4(
    x: torch.Tensor,
    scale: torch.Tensor,
    float_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize MXFP4 tensor via quark.torch.kernel.mx.dq_mxfp4."""
    try:
        from quark.torch.kernel import mx
    except ImportError as err:
        raise ImportError("amd-quark is required for MX-FP4") from err

    return mx.dq_mxfp4(x, scale, float_dtype)


def dequant_mxfp6(
    x: torch.Tensor,
    scale: torch.Tensor,
    float_dtype: torch.dtype,
    quant_dtype: str,
) -> torch.Tensor:
    """Dequantize MXFP6 tensor via quark hw_emulation."""
    try:
        from quark.torch.kernel.hw_emulation.hw_emulation_interface import (
            dequantize_fp4_fp6_per_group,
        )
        from quark.torch.utils.pack import create_pack_method
    except ImportError as err:
        raise ImportError("amd-quark is required for MX-FP6") from err

    pack_method = create_pack_method(None, dtype=quant_dtype)
    unpacked_x = pack_method.unpack(x, reorder=False)

    scale = 2 ** (scale.view(torch.uint8).to(torch.int16) - 127).to(float_dtype)

    return dequantize_fp4_fp6_per_group(
        unpacked_x,
        scale,
        axis=-1,
        group_size=OCP_MX_BLOCK_SIZE,
        quant_dtype=quant_dtype,
    ).to(float_dtype)


# Activation quantization helpers


@functools.lru_cache(maxsize=1)
def _get_device_name() -> str:
    """Return the normalised CUDA device name (spaces replaced by underscores).

    Matches the naming convention used by vLLM for its per-device config files.
    H800 falls back to H100_80GB_HBM3 (same SM 9.0 architecture).
    """
    name = torch.npu.get_device_name().replace(" ", "_")
    # Normalise the H200 product family to a single key, following vLLM.
    if "H200" in name.split("_"):
        name = "NVIDIA_H200"
    # H800 has the same SM 9.0 as H100; use H100 configs as fallback.
    embedded_configs, fallback_mapping = get_embedded_moe_configs()
    if name in embedded_configs:
        return name
    # Fallback mapping for devices whose tuning profiles are equivalent.
    fallback = fallback_mapping.get(name)
    if fallback and fallback in embedded_configs:
        logger.info(
            "GEMS_ASCEND Device %s not in config table, falling back to %s",
            name,
            fallback,
        )
        return fallback
    return name


def get_moe_configs(
    E: int,
    N: int,
    dtype: str | None,
    block_n: int | None = None,
    block_k: int | None = None,
) -> dict[int, Any] | None:
    """
    Return optimized configurations for the fused MoE kernel.

    Looks up pre-tuned configs from the embedded table (ported from vLLM)
    for the current GPU device. Returns None if no matching config is found.
    """
    device_name = _get_device_name()
    embedded_configs, _ = get_embedded_moe_configs()
    device_table = embedded_configs.get(device_name)
    if device_table is None:
        logger.warning(
            "GEMS_ASCEND No embedded MoE configs for device %s. Will use default config.",
            device_name,
        )
        return None

    _block_n = block_n if block_n else 0
    _block_k = block_k if block_k else 0
    key = f"{E},{N},{dtype},{_block_n},{_block_k}"
    configs = device_table.get(key)
    if configs is not None:
        logger.info(
            "GEMS_ASCEND Using embedded MoE config for device=%s, key=%s",
            device_name,
            key,
        )
        return configs
    logger.warning(
        "GEMS_ASCEND No embedded MoE config for device=%s, key=%s. Will use default config.",
        device_name,
        key,
    )
    return None


def try_get_optimal_moe_config(
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: str | None,
    M: int,
    block_shape: list[int] | None = None,
) -> dict[str, int]:
    override_config: Optional[dict[str, Any]] = None
    if override_config:
        config = override_config
    else:
        # First try to load optimal config from the file
        E, _, N = w2_shape
        if dtype == "int4_w4a16":
            N = N * 2
        block_n = block_shape[0] if block_shape else 0
        block_k = block_shape[1] if block_shape else 0
        configs = get_moe_configs(E, N, dtype, block_n, block_k)

        if configs:
            config = configs[min(configs.keys(), key=lambda x: abs(x - M))]
        else:
            config = get_default_config(M, E, N, w1_shape[2], top_k, dtype, block_shape)
    return config


def _get_config_quant_dtype(
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    ocp_mx_scheme: str | None,
) -> None | torch.dtype | str:
    """Map quantization flags to the corresponding dtype."""
    if use_fp8_w8a8:
        return torch.float8_e4m3fn
    elif use_int8_w8a8:
        return torch.int8
    elif ocp_mx_scheme == "w_mxfp4_a_mxfp4":
        return "mxfp4"
    elif ocp_mx_scheme in {"w_mxfp4_a_mxfp6_e3m2", "w_mxfp6_e3m2_a_mxfp6_e3m2"}:
        return "mxfp6_e3m2"
    elif ocp_mx_scheme in {"w_mxfp4_a_mxfp6_e2m3", "w_mxfp6_e2m3_a_mxfp6_e2m3"}:
        return "mxfp6_e2m3"
    elif ocp_mx_scheme in {"w_mxfp4", "w_mxfp6_e3m2", "w_mxfp6_e2m3"}:
        return torch.bfloat16
    elif ocp_mx_scheme in {"w_mxfp4_a_fp8", "w_mxfp6_e3m2_a_fp8", "w_mxfp6_e2m3_a_fp8"}:
        return torch.float8_e4m3fn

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
) -> dict[str, int]:
    """Default Triton config for fused MoE kernel.

    Heuristic selection aligned with vLLM v0.17.0 defaults, tuned on H20/H100.
    Key insight: for high-expert-count MoE (e.g. DeepSeek-V3 E=256), each
    expert sees very few tokens, so small BLOCK_SIZE_M (16) is critical.
    """
    if dtype == "fp8_w8a8" and block_shape is not None:
        config = {
            "BLOCK_SIZE_M": 16 if M <= 64 else 64,
            "BLOCK_SIZE_N": block_shape[0],
            "BLOCK_SIZE_K": block_shape[1],
            "GROUP_SIZE_M": 1 if M <= 16 else 32,
            "num_warps": 4,
            "num_stages": 3,
        }
    else:
        # tokens_per_expert drives block_m: use M//E (not M*topk//E) to
        # estimate the actual per-expert token count after routing.
        tokens_per_expert = M // max(E, 1)

        if tokens_per_expert <= 2:
            block_m = 16
        elif tokens_per_expert <= 4:
            block_m = 32
        elif tokens_per_expert <= 16:
            block_m = 64
        else:
            block_m = 128

        # Tile sizing
        if N >= 4096:
            block_n = 128 if M <= 128 else 256
        elif N >= 1024:
            block_n = 64 if M <= 64 else 128
        else:
            block_n = 64 if M <= 64 else 128

        if dtype == "fp8_w8a8":
            block_k = 128
        else:
            # Cap BLOCK_SIZE_K at 32: BK=64 with BM≥64 triggers
            # triton-ascend compiler errors ('vsel' unsupported) on
            # large shapes (e.g. Mixtral N=28672).
            block_k = 32

        if tokens_per_expert > 128:
            group_m = 16
        elif tokens_per_expert > 32:
            group_m = 8
        else:
            group_m = 1

        # Adaptive stages: optimize for different M sizes
        # Small M: use more stages for better data reuse
        # Large M: use fewer stages to reduce memory overhead
        if M <= 64:
            num_stages = 2
            num_warps = 2
        elif M <= 256:
            num_stages = 2
            num_warps = 4
        else:
            num_stages = 2
            num_warps = 4

        # UB budget check for Ascend NPU (192KB = 196608 bytes)
        # Account for: A tile (BM*BK*2) + B tile (BK*BN*2) + Accumulator (BM*BN*4)
        # Use tighter safety factor for small M
        UB_LIMIT = 196608
        SAFETY_FACTOR = 0.65 if M <= 64 else 0.70

        ub_per_stage = (
            block_m * block_k * 2  # A tile (bf16)
            + block_k * block_n * 2  # B tile (bf16)
            + block_m * block_n * 4  # Accumulator (fp32)
        )

        # Reduce stages if needed
        while num_stages > 1 and ub_per_stage * num_stages > UB_LIMIT * SAFETY_FACTOR:
            num_stages -= 1

        # Reduce block sizes if still over budget
        while num_stages >= 1 and ub_per_stage * num_stages > UB_LIMIT * SAFETY_FACTOR:
            # Reduce in order: BN (biggest impact), BM, BK
            if block_n > 64:
                block_n = max(64, block_n // 2)
            elif block_m > 16:
                block_m = max(16, block_m // 2)
            elif block_k > 16:
                block_k = max(16, block_k // 2)
            else:
                break
            ub_per_stage = (
                block_m * block_k * 2 + block_k * block_n * 2 + block_m * block_n * 4
            )

        config = {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": group_m,
            "num_warps": num_warps,
            "num_stages": num_stages,
        }
    return config


def _get_config_dtype_str(
    dtype: Optional[torch.dtype] = None,
    use_fp8_w8a8: bool = False,
    use_fp8_w8a16: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
) -> str | None:
    """Return dtype string for kernel config lookup."""
    if use_fp8_w8a8:
        return "fp8_w8a8"
    elif use_fp8_w8a16:
        return "fp8_w8a16"
    elif use_int8_w8a16:
        return "int8_w8a16"
    elif use_int4_w4a16:
        return "int4_w4a16"
    elif ocp_mx_scheme is not None:
        return None
    elif dtype == torch.float:
        return "float32"
    return None


def _fp8_quantize(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    per_act_token: bool,
    block_shape: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 E4M3 quantization: per-tensor, per-token, or block-wise."""
    fp8_dtype = torch.float8_e4m3fn
    finfo = torch.finfo(fp8_dtype)
    fp8_max = finfo.max
    fp8_min = finfo.min
    eps = 1e-10

    if block_shape is not None:
        assert not per_act_token
        assert len(block_shape) == 2
        block_k = block_shape[1]
        assert A.size(-1) % block_k == 0
        orig_shape = A.shape
        A_flat = A.reshape(-1, A.size(-1))
        M, K = A_flat.shape
        A_groups = A_flat.reshape(M * (K // block_k), block_k)
        amax = (
            A_groups.abs().amax(dim=-1, keepdim=True).clamp(min=eps).to(torch.float32)
        )
        scale = amax / fp8_max
        A_q = (A_groups.float() / scale).clamp(fp8_min, fp8_max).to(fp8_dtype)
        A_q = A_q.reshape(orig_shape)
        scale = scale.reshape(M, K // block_k)
        return A_q, scale

    elif per_act_token:
        A_flat = A.reshape(-1, A.size(-1))
        amax = A_flat.abs().amax(dim=-1, keepdim=True).clamp(min=eps).to(torch.float32)
        scale = amax / fp8_max
        min_scale = torch.tensor(
            1.0 / (fp8_max * 512.0), dtype=torch.float32, device=A.device
        )
        scale = scale.clamp(min=min_scale)
        A_q = (A_flat.float() / scale).clamp(fp8_min, fp8_max).to(fp8_dtype)
        A_q = A_q.reshape(A.shape)
        scale = scale.reshape(A.shape[:-1] + (1,))
        return A_q, scale

    else:
        if A_scale is not None:
            scale = (
                A_scale.float().view(1, 1) if A_scale.numel() == 1 else A_scale.float()
            )
            A_q = (A.float() / scale).clamp(fp8_min, fp8_max).to(fp8_dtype)
            return A_q, A_scale
        else:
            amax = A.abs().amax().clamp(min=eps).to(torch.float32)
            scale = amax / fp8_max
            iscale = 1.0 / scale
            A_q = (A.float() * iscale).clamp(fp8_min, fp8_max).to(fp8_dtype)
            return A_q, scale.view(1)


def _int8_quantize(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    per_act_token: bool,
    block_shape: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """INT8 quantization: per-tensor, per-token, or block-wise."""
    iinfo = torch.iinfo(torch.int8)
    int8_max = iinfo.max
    int8_min = iinfo.min
    eps = 1e-10

    if block_shape is not None:
        assert not per_act_token
        assert len(block_shape) == 2
        block_k = block_shape[1]
        assert A.size(-1) % block_k == 0
        orig_shape = A.shape
        A_flat = A.reshape(-1, A.size(-1))
        M, K = A_flat.shape
        A_groups = A_flat.reshape(M * (K // block_k), block_k)
        amax = (
            A_groups.abs().amax(dim=-1, keepdim=True).clamp(min=eps).to(torch.float32)
        )
        scale = amax / int8_max
        A_q = (
            (A_groups.float() / scale).round().clamp(int8_min, int8_max).to(torch.int8)
        )
        A_q = A_q.reshape(orig_shape)
        scale = scale.reshape(M, K // block_k)
        return A_q, scale

    elif per_act_token:
        A_flat = A.reshape(-1, A.size(-1))
        amax = A_flat.abs().amax(dim=-1, keepdim=True).clamp(min=eps).to(torch.float32)
        scale = amax / int8_max
        A_q = (A_flat.float() / scale).round().clamp(int8_min, int8_max).to(torch.int8)
        A_q = A_q.reshape(A.shape)
        scale = scale.reshape(A.shape[:-1] + (1,))
        return A_q, scale

    else:
        assert A_scale is not None, "int8 per-tensor requires A_scale"
        scale = A_scale.float().view(1, 1) if A_scale.numel() == 1 else A_scale.float()
        A_q = (A.float() / scale).round().clamp(int8_min, int8_max).to(torch.int8)
        return A_q, A_scale


def moe_kernel_quantize_input(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    quant_dtype: None | torch.dtype | str,
    per_act_token_quant: bool,
    block_shape: Optional[list[int]] = None,
    ocp_mx_scheme: str | None = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Quantize MoE input activations before GEMM."""
    if ocp_mx_scheme is not None:
        if ocp_mx_scheme in {"w_mxfp4", "w_mxfp4_a_mxfp4"}:
            pass
        elif ocp_mx_scheme.endswith("a_fp8"):
            qA, qA_scale = _fp8_quantize(A, A_scale, per_act_token=False)
            A = (qA.float() * qA_scale.float()).to(A.dtype)
            return A, None

    if quant_dtype is None:
        return A, A_scale
    elif quant_dtype == torch.float8_e4m3fn:
        return _fp8_quantize(A, A_scale, per_act_token_quant, block_shape)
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

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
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
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Fused MoE kernel: token × expert GEMM with quantization support."""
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
    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    if not naive_block_assignment:
        offs_token_id = pid_m * BLOCK_SIZE_M + offs
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    else:
        offs_token = tl.where(
            offs == 0,
            pid_m,  # first element = pid_m
            num_valid_tokens,  # remaining elements = constant
        )
    offs_token = offs_token.to(tl.int64)  # prevent int32 overflow

    token_mask = offs_token < num_valid_tokens

    offs_token = tl.where(token_mask, offs_token, 0)

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        # Expert not in current EP rank, write zeros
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

    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    )
    if use_int8_w8a16:
        b_scale_ptrs = (
            b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
        )
        b_scale = tl.load(b_scale_ptrs)

    if use_fp8_w8a8 or use_int8_w8a8:
        if group_k > 0 and group_n > 0:  # block-wise
            a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
            offs_bsn = offs_bn // group_n
            b_scale_ptrs = (
                b_scale_ptr + off_experts * stride_bse + offs_bsn * stride_bsn
            )
        elif per_channel_quant:  # channel-wise
            b_scale_ptrs = (
                b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
            )
            b_scale = tl.load(b_scale_ptrs)
            a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
            a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
        else:  # tensor-wise
            a_scale = tl.load(a_scale_ptr)
            b_scale = tl.load(b_scale_ptr + off_experts)
    if HAS_BIAS:
        bias_ptrs = b_bias_ptr + off_experts * stride_bbe + offs_bn * stride_bbn
        bias = tl.load(bias_ptrs, mask=(offs_bn < N), other=0.0)
    # Accumulate C block in fp32
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    k_total = K
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Pre-compute remaining K for this iteration
        k_offset = k * BLOCK_SIZE_K
        k_remaining = k_total - k_offset
        # Use other=0.0 for proper tail block handling - compatible with all batch sizes
        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
            other=0.0,
        )
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)
        if use_int8_w8a16:
            accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)
        elif use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:
                k_start = k * BLOCK_SIZE_K
                offs_ks = k_start // group_k
                a_scale = tl.load(
                    a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                )
                b_scale = tl.load(b_scale_ptrs + offs_ks * stride_bsk)

                accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]
            else:
                if use_fp8_w8a8:
                    accumulator = tl.dot(a, b, acc=accumulator)
                else:
                    accumulator += tl.dot(a, b)
        else:
            accumulator += tl.dot(a, b)
        # Update pointers for next iteration
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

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
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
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
) -> None:
    """Launch the fused_moe_kernel Triton kernel."""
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
    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(B.size(1), META["BLOCK_SIZE_N"]),
    )
    HAS_BIAS = B_bias is not None

    config = config.copy()
    config["SPLIT_K"] = 1
    BLOCK_SIZE_K = config.pop("BLOCK_SIZE_K")
    if block_shape is not None:
        BLOCK_SIZE_K = min(BLOCK_SIZE_K, min(block_shape[0], block_shape[1]))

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
        )


@triton.jit
def _moe_align_chunkcount_kernel(
    topk_ids_ptr,
    chunk_counts_ptr,
    numel,
    num_experts,
    NUM_EXPERTS_PAD: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Pass 1 of the chunked counting sort: one program per id-chunk,
    chunk_counts[c][e] = pairs of chunk c targeting expert e."""
    c = tl.program_id(0)
    offs = c * BLOCK_C + tl.arange(0, BLOCK_C)
    e_offs = tl.arange(0, NUM_EXPERTS_PAD)
    ids = tl.load(topk_ids_ptr + offs, mask=offs < numel, other=0).to(tl.int32)
    # histogram with `mask=offs < numel` is not supported yet on ascend
    hist = tl.histogram(ids, NUM_EXPERTS_PAD)
    hist = tl.where(
        e_offs == 0, hist - BLOCK_C + tl.sum((offs < numel).to(tl.int32)), hist
    )
    tl.store(
        chunk_counts_ptr + c * num_experts + e_offs, hist, mask=e_offs < num_experts
    )


@triton.jit
def _moe_align_chunkmeta_kernel(
    chunk_counts_ptr,
    counts_ptr,
    row_start_ptr,
    chunk_offs_ptr,
    num_experts,
    num_chunks,
    BLOCK_E: tl.constexpr,
):
    """Pass 2 (single program): marker pre-fill, totals + padded row starts,
    block table, and chunk_offs[c][e] = padded region start of e plus the
    exclusive cumsum of counts over previous chunks."""
    offs_e = tl.arange(0, BLOCK_E)
    emask = offs_e < num_experts
    counts = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for c in range(0, num_chunks):
        counts += tl.load(
            chunk_counts_ptr + c * num_experts + offs_e, mask=emask, other=0
        )
    tl.store(counts_ptr + offs_e, counts, mask=emask)

    row_start = tl.cumsum(counts, axis=0) - counts
    tl.store(row_start_ptr + offs_e, row_start, mask=emask)

    running = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for c in range(0, num_chunks):
        tl.store(
            chunk_offs_ptr + c * num_experts + offs_e, row_start + running, mask=emask
        )
        running += tl.load(
            chunk_counts_ptr + c * num_experts + offs_e, mask=emask, other=0
        )


@triton.jit
def _moe_keyed_add(x, y):
    # associative_scan combine for packed (key << 12 | count): sums counts
    # while keys match, resets on a key change (flagtree routing pattern).
    # 0x7FFFF000 keeps bits 12-30 (our keys stay < 2^28); 0xFFFFF000 would
    # overflow int32.
    key_mask: tl.constexpr = 0x7FFFF000
    kx = x & key_mask
    ky = y & key_mask
    z = tl.where(kx == ky, x + y - kx, y)
    return z


@triton.jit
def _moe_align_chunkscatter_kernel(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    chunk_offs_ptr,
    numel,
    num_experts,
    BLOCK_C: tl.constexpr,
):
    """Pass 3: one program per id-chunk. Sort the chunk's fp32 keys
    (expert * 4096 + local_index), derive local ranks via a keyed run-length
    scan, then store at chunk_offs[c][e] + rank. All 1D ops; the sort is
    small (BLOCK_C elements), unlike the reverted single-program full sort."""
    c = tl.program_id(0)
    offs = c * BLOCK_C + tl.arange(0, BLOCK_C)
    valid = offs < numel
    ids = tl.load(topk_ids_ptr + offs, mask=valid, other=0).to(tl.int32)
    kv = ids.to(tl.float32) * 4096.0 + tl.arange(0, BLOCK_C).to(tl.float32)
    kv = tl.where(valid, kv, 1e30)
    kv = al.sort(kv, dim=0)
    kv_i = tl.where(valid, kv, 0.0).to(tl.int32)
    s_e = kv_i >> 12
    s_local = kv_i & 4095
    # local rank of this pair inside its expert group within the chunk
    x = (kv_i & 0x7FFFF000) | 1
    run = tl.associative_scan(x, 0, _moe_keyed_add)
    local_rank = (run - 1) & 4095
    base = tl.load(chunk_offs_ptr + c * num_experts + s_e, mask=valid, other=0)
    tl.store(
        sorted_token_ids_ptr + base + local_rank,
        (c * BLOCK_C + s_local).to(tl.int32),
        mask=valid,
    )


def _moe_align_parallel(
    topk_ids: torch.Tensor,
    num_experts: int,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    numel = topk_ids.numel()
    device = topk_ids.device
    sorted_token_ids = torch.empty((numel,), dtype=torch.int32, device=device)
    counts = torch.empty((num_experts,), dtype=torch.int32, device=device)
    row_start = torch.empty((num_experts,), dtype=torch.int32, device=device)

    BLOCK_C = 256
    num_chunks = triton.cdiv(numel, BLOCK_C)
    chunk_counts = torch.empty(
        (num_chunks * num_experts,), dtype=torch.int32, device=device
    )
    chunk_offs = torch.empty(
        (num_chunks * num_experts,), dtype=torch.int32, device=device
    )

    num_experts_pad = triton.next_power_of_2(num_experts)
    _moe_align_chunkcount_kernel[(num_chunks,)](
        topk_ids,
        chunk_counts,
        numel,
        num_experts,
        NUM_EXPERTS_PAD=num_experts_pad,
        BLOCK_C=BLOCK_C,
    )
    _moe_align_chunkmeta_kernel[(1,)](
        chunk_counts,
        counts,
        row_start,
        chunk_offs,
        num_experts,
        num_chunks,
        BLOCK_E=triton.next_power_of_2(num_experts),
    )
    _moe_align_chunkscatter_kernel[(num_chunks,)](
        topk_ids,
        sorted_token_ids,
        chunk_offs,
        numel,
        num_experts,
        BLOCK_C=BLOCK_C,
    )
    return sorted_token_ids, counts


@triton.jit
def _moe_side_tables_kernel(
    sorted_token_ids_ptr,
    w_ptr,
    w_sorted_ptr,
    inv_perm_ptr,
    EM,
    num_valid,
    PER_CORE_ROWS: tl.constexpr,
    LAST_CORE_ROWS: tl.constexpr,
):
    """Build w_sorted and inv_perm with vector masked stores only.

    w_sorted[pos] = topk_weights_flat[sorted_token_ids[pos]]   (valid rows)
    inv_perm[sorted_token_ids[pos]] = pos                      (valid rows)
    """
    pid = tl.program_id(0)
    BLOCK: tl.constexpr = 32
    row_len = LAST_CORE_ROWS if pid == tl.num_programs(0) - 1 else PER_CORE_ROWS
    for i in tl.range(tl.cdiv(row_len, BLOCK)):
        row_start = pid * PER_CORE_ROWS + i * BLOCK
        offs = row_start + tl.arange(0, BLOCK)
        in_range = offs < EM
        flat = tl.load(sorted_token_ids_ptr + offs, mask=in_range, other=-1)
        valid = in_range & (flat >= 0) & (flat < num_valid)
        flat_safe = tl.where(valid, flat, 0)
        w = tl.load(w_ptr + flat_safe, mask=valid, other=0.0)
        tl.store(w_sorted_ptr + offs, w, mask=valid)
        tl.store(inv_perm_ptr + flat_safe, offs.to(tl.int32), mask=valid)


@triton.jit
def _moe_gather_a_kernel(
    a_ptr,
    w_ptr,
    a_sorted_ptr,
    sorted_token_ids_ptr,
    stride_am,
    stride_ak,
    K,
    top_k: tl.constexpr,
    APPLY_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PER_CORE_ROWS: tl.constexpr,
    LAST_CORE_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    row_len = LAST_CORE_ROWS if pid == tl.num_programs(0) - 1 else PER_CORE_ROWS
    for i in tl.range(row_len):
        row = pid * PER_CORE_ROWS + i
        flat_id = tl.load(sorted_token_ids_ptr + row)
        src_row = (flat_id // top_k).to(tl.int64)
        val = tl.load(
            a_ptr + src_row * stride_am + offs * stride_ak, mask=offs < K, other=0.0
        )
        if APPLY_WEIGHT:
            w = tl.load(w_ptr + flat_id)
            val = (val.to(tl.float32) * w.to(tl.float32)).to(val.dtype)
        tl.store(a_sorted_ptr + row.to(tl.int64) * K + offs, val, mask=offs < K)


@triton.jit
def _moe_silu_mul_kernel(
    x_ptr,
    topk_scales_ptr,
    out_ptr,
    D,
    D_PAD: tl.constexpr,
    PER_CORE_ROWS: tl.constexpr,
    LAST_CORE_ROWS: tl.constexpr,
    APPLY_WEIGHT: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, D_PAD)
    mask = offs < D
    row_len = LAST_CORE_ROWS if pid == tl.num_programs(0) - 1 else PER_CORE_ROWS
    for i in tl.range(row_len):
        row = pid * PER_CORE_ROWS + i
        base = x_ptr + row.to(tl.int64) * (2 * D)
        gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(base + D + offs, mask=mask, other=0.0).to(tl.float32)
        res = gate * tl.sigmoid(gate) * up
        if APPLY_WEIGHT:
            scale = tl.load(topk_scales_ptr + row)
            res *= scale
        tl.store(
            out_ptr + row.to(tl.int64) * D + offs,
            res.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def _moe_unsort_sum_kernel(
    c_ptr,
    inv_perm_ptr,
    out_ptr,
    K,
    top_k: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """out[m] = sum_j w[pos_j] * c_sorted[pos_j], pos_j = inv_perm[m*top_k+j]"""
    pid = tl.program_id(0)
    num_blocks_n = tl.cdiv(K, BLOCK_N)
    token = pid // num_blocks_n
    nb = pid % num_blocks_n
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < K
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for j in tl.static_range(top_k):
        pos = tl.load(inv_perm_ptr + token * top_k + j).to(tl.int64)
        v = tl.load(c_ptr + pos * K + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc += v
    tl.store(
        out_ptr + token.to(tl.int64) * K + offs_n,
        acc.to(out_ptr.dtype.element_ty),
        mask=n_mask,
    )


@triton.jit
def _moe_scatter_routes_kernel(
    hidden,
    weights,
    inverse,
    sorted_hidden,
    sorted_weights,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
):
    # Each route owns a unique destination; read the input token only once.
    token = tl.program_id(0)
    cols = tl.arange(0, K)
    x = tl.load(hidden + token * K + cols)
    for j in tl.static_range(TOP_K):
        route = token * TOP_K + j
        dst = tl.load(inverse + route)
        tl.store(sorted_hidden + dst * K + cols, x)
        tl.store(sorted_weights + dst, tl.load(weights + route))


def _persistent_route_block(tokens, experts, top_k, width, vector_cores):
    """Return a BF16 route tile width, or zero for the ordinary route path."""
    # The generic sort key is expert * 4096 + lane (lane < 256). Keep
    # histograms within 512 bins and keys exact in FP32. Packed E=256
    # routes use at most 11 lane bits, 8 expert bits and 11 rank bits.
    if not (1 <= top_k <= min(8, experts) and experts <= 512 and width > 0):
        return 0
    # Keep FP32 inverse indices and signed int32 row offsets (including
    # masked tail lanes) representable.
    routes = tokens * top_k
    block = min(2048, triton.next_power_of_2(width))
    tiles = triton.cdiv(width, block)
    if routes >= (1 << 24) or (routes - 1) * width + tiles * block > (1 << 31):
        return 0
    # Avoid persistent scheduling when there are fewer than four tiles
    # per vector core. Wide rows contribute multiple independent tiles.
    if vector_cores <= 0 or tokens * tiles < 4 * vector_cores:
        return 0
    return block


@triton.jit
def _moe_scatter_persistent_kernel(
    hidden,
    weights,
    inverse,
    sorted_hidden,
    sorted_weights,
    tokens,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    APPLY_WEIGHT: tl.constexpr,
):
    tiles: tl.constexpr = tl.cdiv(K, BLOCK)
    for task in range(tl.program_id(0), tokens * tiles, tl.num_programs(0)):
        token = task // tiles
        tile = task % tiles
        cols = tile * BLOCK + tl.arange(0, BLOCK)
        if K % BLOCK:
            x = tl.load(hidden + token * K + cols, mask=cols < K, other=0.0)
        else:
            x = tl.load(hidden + token * K + cols)
        for j in tl.static_range(TOP_K):
            route = token * TOP_K + j
            dst = tl.load(inverse + route)
            if APPLY_WEIGHT:
                w = tl.load(weights + route).to(tl.float32)
                value = (x.to(tl.float32) * w).to(x.dtype)
            else:
                # Only the first tile owns the scalar weight for this route.
                if tile == 0:
                    tl.store(sorted_weights + dst, tl.load(weights + route))
                value = x
            if K % BLOCK:
                tl.store(sorted_hidden + dst * K + cols, value, mask=cols < K)
            else:
                tl.store(sorted_hidden + dst * K + cols, value)


@triton.jit
def _moe_restore_persistent_kernel(
    cache,
    inverse,
    out,
    tokens,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tiles: tl.constexpr = tl.cdiv(K, BLOCK)
    for task in range(tl.program_id(0), tokens * tiles, tl.num_programs(0)):
        token = task // tiles
        cols = (task % tiles) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), tl.float32)
        for j in tl.static_range(TOP_K):
            pos = tl.load(inverse + token * TOP_K + j)
            if K % BLOCK:
                v = tl.load(cache + pos * K + cols, mask=cols < K, other=0.0)
            else:
                v = tl.load(cache + pos * K + cols)
            acc += v.to(tl.float32)
        if K % BLOCK:
            tl.store(
                out + token * K + cols, acc.to(out.dtype.element_ty), mask=cols < K
            )
        else:
            tl.store(out + token * K + cols, acc.to(out.dtype.element_ty))


def _fused_experts_fast(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool,
    activation_enum: "MoEActivation",
    apply_router_weight_on_input: bool,
    compute_type,
) -> torch.Tensor:
    """Unquantized fast path: gather-sort -> GEMM1 -> act -> GEMM2 -> unsort+sum."""
    vector_core_num = torch_npu.npu.get_device_properties(
        hidden_states.device.index
    ).vector_core_num
    num_tokens = hidden_states.size(0)
    E, N, K1 = w1.size()
    K2 = w2.size(1)
    top_k_num = topk_ids.size(1)
    device = hidden_states.device
    dtype = hidden_states.dtype

    out_hidden_states = hidden_states if inplace else torch.empty_like(hidden_states)

    CHUNK_SIZE: int = 16 * 1024
    for chunk in range((num_tokens // CHUNK_SIZE) + 1):
        begin_chunk_idx, end_chunk_idx = (
            chunk * CHUNK_SIZE,
            min((chunk + 1) * CHUNK_SIZE, num_tokens),
        )
        tokens_in_chunk = end_chunk_idx - begin_chunk_idx
        if tokens_in_chunk == 0:
            break

        curr_hidden_states = hidden_states[begin_chunk_idx:end_chunk_idx]
        curr_topk_ids = topk_ids[begin_chunk_idx:end_chunk_idx]
        curr_topk_weights = topk_weights[begin_chunk_idx:end_chunk_idx]
        num_valid = tokens_in_chunk * top_k_num

        EM = num_valid
        w_sorted = torch.empty(EM, device=device, dtype=topk_weights.dtype)
        inv_perm = torch.empty(num_valid, device=device, dtype=torch.int32)
        a1_sorted = torch.empty(EM, K1, device=device, dtype=dtype)
        per_core_rows = (EM + vector_core_num - 1) // vector_core_num
        need_core_num = (EM + per_core_rows - 1) // per_core_rows
        last_core_rows = (
            per_core_rows if EM % per_core_rows == 0 else EM % per_core_rows
        )
        contiguous = (
            curr_hidden_states.is_contiguous()
            and curr_topk_ids.is_contiguous()
            and curr_topk_weights.is_contiguous()
        )
        route_block = 0
        if dtype == torch.bfloat16 and contiguous and K1 == K2:
            route_block = _persistent_route_block(
                tokens_in_chunk, E, top_k_num, K1, vector_core_num
            )
        # Preserve the previous single-row dispatch outside the BF16 path.
        scatter = (
            dtype != torch.bfloat16
            and E == 256
            and top_k_num == 8
            and K1 == 2048
            and num_valid >= 2048
            and not apply_router_weight_on_input
            and contiguous
        )
        if route_block or scatter:
            expert_ids = _align_experts_inverse(curr_topk_ids, E, inv_perm)
        if route_block:
            _moe_scatter_persistent_kernel[(vector_core_num,)](
                curr_hidden_states,
                curr_topk_weights,
                inv_perm,
                a1_sorted,
                w_sorted,
                tokens_in_chunk,
                K=K1,
                TOP_K=top_k_num,
                BLOCK=route_block,
                APPLY_WEIGHT=apply_router_weight_on_input,
            )
        elif scatter:
            _moe_scatter_routes_kernel[(tokens_in_chunk,)](
                curr_hidden_states,
                curr_topk_weights,
                inv_perm,
                a1_sorted,
                w_sorted,
                K=K1,
                TOP_K=top_k_num,
            )
        else:
            sorted_token_ids, expert_ids = _moe_align_parallel(curr_topk_ids, E)
            _moe_side_tables_kernel[(need_core_num,)](
                sorted_token_ids,
                curr_topk_weights,
                w_sorted,
                inv_perm,
                EM,
                num_valid,
                PER_CORE_ROWS=per_core_rows,
                LAST_CORE_ROWS=last_core_rows,
            )
            _moe_gather_a_kernel[(need_core_num,)](
                curr_hidden_states,
                curr_topk_weights,
                a1_sorted,
                sorted_token_ids,
                curr_hidden_states.stride(0),
                curr_hidden_states.stride(1),
                K1,
                top_k=top_k_num,
                APPLY_WEIGHT=apply_router_weight_on_input,
                BLOCK_N=triton.next_power_of_2(K1),
                PER_CORE_ROWS=per_core_rows,
                LAST_CORE_ROWS=last_core_rows,
            )
        act_dim = MoEActivation.adjust_N_for_activation(N, activation_enum)
        # GEMM1: (EM, K1) x w1 -> (EM, act_dim)
        cache1 = grouped_matmul(
            a1_sorted, w1, group_list=expert_ids, group_list_type=1, trans_weight=True
        )
        # apply activation and topk_scales
        cache2 = torch.empty(EM, act_dim, device=device, dtype=dtype)
        if activation_enum == MoEActivation.SILU:
            _moe_silu_mul_kernel[(need_core_num,)](
                cache1,
                w_sorted,
                cache2,
                act_dim,
                D_PAD=triton.next_power_of_2(act_dim),
                PER_CORE_ROWS=per_core_rows,
                LAST_CORE_ROWS=last_core_rows,
                APPLY_WEIGHT=not apply_router_weight_on_input,
            )
        else:
            apply_moe_activation(activation_enum, cache2, cache1)
            if not apply_router_weight_on_input:
                mul_(cache2, w_sorted.unsqueeze(-1).to(dtype))
        # GEMM2: (EM, act_dim) x w2 -> (EM, K2)
        cache3 = grouped_matmul(
            cache2, w2, group_list=expert_ids, group_list_type=1, trans_weight=True
        )
        # unsort + sum over topk
        out_chunk = out_hidden_states[begin_chunk_idx:end_chunk_idx]
        if route_block:
            _moe_restore_persistent_kernel[(vector_core_num,)](
                cache3,
                inv_perm,
                out_chunk,
                tokens_in_chunk,
                K=K2,
                TOP_K=top_k_num,
                BLOCK=route_block,
            )
            continue
        BLOCK_OUT = 2048 if scatter and K2 == 2048 else 1024
        blocks_per_token = triton.cdiv(K2, BLOCK_OUT)
        # Legacy wide-row fallback can exceed the CANN grid limit. Split
        # only the output rows: inverse entries still index the full cache.
        rows_per_launch = tokens_in_chunk
        if dtype == torch.bfloat16 and tokens_in_chunk * blocks_per_token > 65535:
            if blocks_per_token > 65535:
                raise NotImplementedError("MoE output row exceeds the NPU grid limit")
            rows_per_launch = 65535 // blocks_per_token
        for start in range(0, tokens_in_chunk, rows_per_launch):
            rows = min(rows_per_launch, tokens_in_chunk - start)
            _moe_unsort_sum_kernel[(rows * blocks_per_token,)](
                cache3,
                inv_perm[start * top_k_num :] if start else inv_perm,
                out_chunk[start:] if start else out_chunk,
                K2,
                top_k=top_k_num,
                BLOCK_N=BLOCK_OUT,
            )
    return out_hidden_states


# Ascend W8A8 with per-channel weights and dynamic per-token activations.
_TINY_LAUNCHERS = {}


@triton.jit
def _round_to_int8_even_magic(x):
    x = tl.where(x == x, x, 0.0)
    x = tl.minimum(tl.maximum(x, -128.0), 127.0)
    return ((x + 12582912.0) - 12582912.0).to(tl.int8)


@tl.core.builtin
def _cast_integral_half_to_int8(value, _semantic=None):
    dtype = value.type.with_element_ty(tl.int8)
    handle = _semantic.builder.create_fp_to_si(
        value.handle, dtype.to_ir(_semantic.builder)
    )
    return tl.tensor(handle, dtype)


@triton.jit
def _round_to_int8_even_magic_direct(x):
    # Only for dynamic quantization with a scale from the same rounded row.
    # |x| <= 127 up to FP32 roundoff, well below the 127.5 RNE boundary.
    # Zero scales, Inf/Inf and NaN rows can still produce NaN quotients.
    x = tl.where(x == x, x, 0.0)
    rounded = (x + 12582912.0) - 12582912.0
    return _cast_integral_half_to_int8(rounded.to(tl.float16))


_PERSISTENT_LAUNCH_LOCK = RLock()


@contextmanager
def _manual_persistent_schedule():
    with _PERSISTENT_LAUNCH_LOCK:
        previous = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "0"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
            else:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous


@functools.lru_cache(maxsize=None)
def _vector_core_count(device_index):
    return get_device_core_counts(device_index)[1]


def _launch_tiny(args, key):
    runner = _TINY_LAUNCHERS.get(key)
    if runner is not None:
        try:
            runner(*args)
            return
        except Exception:
            _TINY_LAUNCHERS.pop(key, None)
    compiled = _tiny_decode_moe_int8_kernel[(1,)](*args, num_warps=4)
    if compiled is not None:
        if len(_TINY_LAUNCHERS) >= 64:
            _TINY_LAUNCHERS.clear()
        _TINY_LAUNCHERS[key] = compiled[(1, 1, 1)]


@triton.jit
def _moe_align_single_kernel(
    topk_ids,
    sorted_token_ids,
    counts,
    numel,
    num_experts,
    NUM_EXPERTS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < numel
    ids = tl.load(topk_ids + offsets, mask=valid, other=0).to(tl.int32)
    expert_offsets = tl.arange(0, NUM_EXPERTS_PAD)
    histogram = tl.histogram(ids, NUM_EXPERTS_PAD)
    histogram = tl.where(
        expert_offsets == 0,
        histogram - BLOCK + numel,
        histogram,
    )
    tl.store(counts + expert_offsets, histogram, mask=expert_offsets < num_experts)
    keys = ids.to(tl.float32) * 4096.0 + offsets.to(tl.float32)
    keys = tl.where(valid, keys, 1e30)
    sorted_keys = al.sort(keys, dim=0)
    sorted_ids = tl.where(valid, sorted_keys, 0.0).to(tl.int32) & 4095
    tl.store(sorted_token_ids + offsets, sorted_ids, mask=valid)


@triton.jit
def _decode_align_gather_quant_kernel(
    X,
    topk_ids,
    sorted_token_ids,
    counts,
    Q,
    scales,
    inverse_permutation,
    numel,
    num_experts,
    K: tl.constexpr,
    top_k: tl.constexpr,
    NUM_EXPERTS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < numel
    ids = tl.load(topk_ids + offsets, mask=valid, other=0).to(tl.int32)
    expert_offsets = tl.arange(0, NUM_EXPERTS_PAD)
    histogram = tl.histogram(ids, NUM_EXPERTS_PAD)
    histogram = tl.where(
        expert_offsets == 0,
        histogram - BLOCK + numel,
        histogram,
    )
    tl.store(counts + expert_offsets, histogram, mask=expert_offsets < num_experts)
    keys = ids.to(tl.float32) * 4096.0 + offsets.to(tl.float32)
    keys = tl.where(valid, keys, 1e30)
    sorted_keys = al.sort(keys, dim=0)
    sorted_ids = tl.where(valid, sorted_keys, 0.0).to(tl.int32) & 4095
    tl.store(sorted_token_ids + offsets, sorted_ids, mask=valid)

    columns = tl.arange(0, BLOCK_K).to(tl.int64)
    column_mask = columns < K
    for row in range(0, numel):
        flat_id = tl.sum(tl.where(offsets == row, sorted_ids, 0), axis=0)
        source_row = (flat_id // top_k).to(tl.int64)
        x = tl.load(X + source_row * K + columns, mask=column_mask, other=0.0)
        q, scale = _per_token_int8_values(x, column_mask, X.dtype.element_ty)
        tl.store(Q + row * K + columns, q, mask=column_mask)
        tl.store(scales + row, scale)
        tl.store(inverse_permutation + flat_id, row)


@triton.jit
def _build_down_tiles_kernel(counts_ptr, table, BM: tl.constexpr):
    # Each expert contributes ceil(rows / BM) tasks. Find their owners
    # without host synchronization, including when some experts are empty.
    expert = tl.arange(0, 256)
    counts = tl.load(counts_ptr + expert)
    rows = tl.cumsum(counts, 0)
    ends = tl.cumsum(tl.cdiv(counts, BM), 0)
    idx = tl.program_id(0) * 256 + expert
    group = tl.zeros((256,), tl.int32)
    for s in tl.static_range(7, -1, -1):
        mid = group + (1 << s)
        end = tl.gather(ends.to(tl.float32), mid - 1, axis=0)
        group = tl.where(end <= idx, mid, group)
    group_end = tl.gather(rows.to(tl.float32), group, axis=0).to(tl.int32)
    tiles_end = tl.gather(ends.to(tl.float32), group, axis=0).to(tl.int32)
    count = tl.gather(counts.to(tl.float32), group, axis=0).to(tl.int32)
    start = group_end - count + (idx - tiles_end + tl.cdiv(count, BM)) * BM
    # Pack expert (8 bits), row offset (17 bits) and valid rows minus one
    # (7 bits). Entries past the total task count are never consumed.
    length = tl.minimum(group_end - start, BM)
    info = group | (start << 8) | ((length - 1) << 25)
    tl.store(table + 1 + idx, info)
    if tl.program_id(0) == 0:
        tl.store(table, tl.max(ends, axis=0))


@triton.jit
def _down_tile(
    A,
    B,
    C,
    A_scale,
    B_scale,
    group_idx,
    group_start,
    group_end,
    tile_m,
    tile_n,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    num_k_tiles: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    offsets_m = group_start + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)
    offsets_m = offsets_m.to(tl.int64)
    offsets_k = offsets_k.to(tl.int64)
    group_base = group_idx.to(tl.int64) * K * N
    a_base = A + offsets_m[:, None] * K + offsets_k[None, :]
    b_base = B + group_base + offsets_n[:, None] * K + offsets_k[None, :]
    mask_m = offsets_m < group_end
    mask_n = offsets_n < N
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    for k_idx in tl.range(num_k_tiles):
        rotated_k = ((k_idx + tile_m) % num_k_tiles).to(tl.int64)
        mask_k = offsets_k < K - rotated_k * BLOCK_K
        a = tl.load(
            a_base + rotated_k * BLOCK_K,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0,
        )
        b = tl.load(
            b_base + rotated_k * BLOCK_K,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0,
        )
        accumulator += tl.dot(a, tl.trans(b), out_dtype=tl.int32)

    a_scale = tl.load(A_scale + offsets_m, mask=mask_m, other=0.0).to(tl.float32)
    b_scale = tl.load(
        B_scale + group_idx.to(tl.int64) * N + offsets_n,
        mask=mask_n,
        other=0.0,
    ).to(tl.float32)
    output = accumulator.to(tl.float32) * a_scale[:, None] * b_scale[None, :]
    tl.store(
        C + offsets_m[:, None] * N + offsets_n[None, :],
        output.to(C.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _scheduled_down_kernel(
    A,
    B,
    C,
    A_scale,
    B_scale,
    table,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    total_tiles = tl.load(table)
    num_n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    for block in range(tl.program_id(0), total_tiles * num_n_tiles, tl.num_programs(0)):
        info = tl.load(table + 1 + block // num_n_tiles)
        group_idx = info & 255
        start = (info >> 8) & 131071
        end = start + ((info >> 25) & 127) + 1
        _down_tile(
            A,
            B,
            C,
            A_scale,
            B_scale,
            group_idx,
            start,
            end,
            0,
            block % num_n_tiles,
            N,
            K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
        )


@triton.jit
def _int8_block_indexer(tile_idx, num_m_tiles, num_n_tiles: tl.constexpr):
    # A single row tile only needs the column index within this expert.
    if num_m_tiles == 1:
        tile_m = 0
        tile_n = tile_idx
    else:
        tile_m, tile_n = _block_indexer(tile_idx, num_m_tiles, num_n_tiles, 8)
    return tile_m, tile_n


@triton.jit
def _grouped_matmul_int8_kernel(
    A,
    B,
    C,
    A_scale,
    B_scale,
    group_list,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DIRECT_ROUTES: tl.constexpr = False,
):
    total_cores = tl.num_programs(0)
    core_idx = tl.program_id(0)
    num_n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    last_count = 0
    group_start = 0
    group_end = 0

    for slot in range(GROUPS):
        if DIRECT_ROUTES:
            group_idx = tl.load(group_list + slot).to(tl.int32)
            group_m = 1
        else:
            group_idx = slot
            group_m = tl.load(group_list + slot).to(tl.int32)
        group_end = group_start + group_m
        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        current_count = last_count + num_m_tiles * num_n_tiles
        current_block = core_idx if core_idx >= last_count else core_idx + total_cores

        for block_idx in range(current_block, current_count, total_cores):
            tile_m, tile_n = _int8_block_indexer(
                block_idx - last_count, num_m_tiles, num_n_tiles
            )
            _down_tile(
                A,
                B,
                C,
                A_scale,
                B_scale,
                group_idx,
                group_start,
                group_end,
                tile_m,
                tile_n,
                N,
                K,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
            )

        last_count = current_count % total_cores
        group_start = group_end


@triton.jit
def _grouped_matmul_silu_int8_kernel(
    A,
    B,
    C,
    C_scale,
    A_scale,
    B_scale,
    group_list,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FUSE_QUANT: tl.constexpr,
    storage_dtype: tl.constexpr,
    DIRECT_QUANT: tl.constexpr = False,
    DIRECT_ROUTES: tl.constexpr = False,
):
    total_cores = tl.num_programs(0)
    core_idx = tl.program_id(0)
    num_n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_k_tiles: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    last_count = 0
    group_start = 0
    group_end = 0

    for slot in range(GROUPS):
        if DIRECT_ROUTES:
            group_idx = tl.load(group_list + slot).to(tl.int32)
            group_m = 1
        else:
            group_idx = slot
            group_m = tl.load(group_list + slot).to(tl.int32)
        group_end = group_start + group_m
        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        current_count = last_count + num_m_tiles * num_n_tiles
        current_block = core_idx if core_idx >= last_count else core_idx + total_cores

        for block_idx in range(current_block, current_count, total_cores):
            tile_m, tile_n = _int8_block_indexer(
                block_idx - last_count, num_m_tiles, num_n_tiles
            )
            offsets_m = group_start + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offsets_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offsets_k = tl.arange(0, BLOCK_K)
            offsets_m = offsets_m.to(tl.int64)
            offsets_k = offsets_k.to(tl.int64)
            group_base = group_idx.to(tl.int64) * (2 * N) * K
            a_base = A + offsets_m[:, None] * K + offsets_k[None, :]
            gate_base = B + group_base + offsets_n[:, None] * K + offsets_k[None, :]
            up_base = gate_base + N * K
            mask_m = offsets_m < group_end
            mask_n = offsets_n < N
            gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
            up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

            for k_idx in tl.range(num_k_tiles):
                rotated_k = ((k_idx + tile_m) % num_k_tiles).to(tl.int64)
                mask_k = offsets_k < K - rotated_k * BLOCK_K
                a = tl.load(
                    a_base + rotated_k * BLOCK_K,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0,
                )
                gate = tl.load(
                    gate_base + rotated_k * BLOCK_K,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                )
                up = tl.load(
                    up_base + rotated_k * BLOCK_K,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                )
                gate_acc += tl.dot(a, tl.trans(gate), out_dtype=tl.int32)
                up_acc += tl.dot(a, tl.trans(up), out_dtype=tl.int32)

            a_scale = tl.load(A_scale + offsets_m, mask=mask_m, other=0.0).to(
                tl.float32
            )
            scale_base = B_scale + group_idx.to(tl.int64) * (2 * N) + offsets_n
            gate_scale = tl.load(scale_base, mask=mask_n, other=0.0).to(tl.float32)
            up_scale = tl.load(scale_base + N, mask=mask_n, other=0.0).to(tl.float32)
            gate = gate_acc.to(tl.float32) * a_scale[:, None] * gate_scale[None, :]
            up = up_acc.to(tl.float32) * a_scale[:, None] * up_scale[None, :]
            output = gate * tl.sigmoid(gate) * up
            output_mask = mask_m[:, None] & mask_n[None, :]
            if FUSE_QUANT:
                value = output.to(storage_dtype).to(tl.float32)
                amax = tl.max(tl.where(output_mask, tl.abs(value), 0.0), axis=1)
                nan_term = tl.sum(
                    tl.where(output_mask & (value != value), value, 0.0),
                    axis=1,
                )
                eps = tl.full((), 1e-10, tl.float32).to(storage_dtype).to(tl.float32)
                amax = tl.maximum(amax, eps) + nan_term
                scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
                quotient = tl.div_rn(value, scale[:, None])
                if DIRECT_QUANT:
                    q = _round_to_int8_even_magic_direct(quotient)
                else:
                    q = _round_to_int8_even(quotient)
                tl.store(
                    C + offsets_m[:, None] * N + offsets_n[None, :],
                    q,
                    mask=output_mask,
                )
                tl.store(C_scale + offsets_m, scale, mask=mask_m)
            else:
                tl.store(
                    C + offsets_m[:, None] * N + offsets_n[None, :],
                    output.to(C.dtype.element_ty),
                    mask=output_mask,
                )

        last_count = current_count % total_cores
        group_start = group_end


@triton.jit
def _grouped_matmul_silu_stats_int8_kernel(
    A,
    B,
    C,
    Tile_amax,
    Tile_nan,
    A_scale,
    B_scale,
    group_list,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    storage_dtype: tl.constexpr,
):
    total_cores = tl.num_programs(0)
    core_idx = tl.program_id(0)
    num_n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_k_tiles: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    last_count = 0
    group_start = 0
    group_end = 0

    for group_idx in range(GROUPS):
        group_m = tl.load(group_list + group_idx).to(tl.int32)
        group_end = group_start + group_m
        num_m_tiles = tl.cdiv(group_m, BLOCK_M)
        current_count = last_count + num_m_tiles * num_n_tiles
        current_block = core_idx if core_idx >= last_count else core_idx + total_cores

        for block_idx in range(current_block, current_count, total_cores):
            tile_m, tile_n = _int8_block_indexer(
                block_idx - last_count, num_m_tiles, num_n_tiles
            )
            offsets_m = group_start + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offsets_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offsets_k = tl.arange(0, BLOCK_K)
            offsets_m = offsets_m.to(tl.int64)
            offsets_k = offsets_k.to(tl.int64)
            group_base = group_idx.to(tl.int64) * (2 * N) * K
            a_base = A + offsets_m[:, None] * K + offsets_k[None, :]
            gate_base = B + group_base + offsets_n[:, None] * K + offsets_k[None, :]
            up_base = gate_base + N * K
            mask_m = offsets_m < group_end
            mask_n = offsets_n < N
            gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
            up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

            for k_idx in tl.range(num_k_tiles):
                rotated_k = ((k_idx + tile_m) % num_k_tiles).to(tl.int64)
                mask_k = offsets_k < K - rotated_k * BLOCK_K
                a = tl.load(
                    a_base + rotated_k * BLOCK_K,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0,
                )
                gate = tl.load(
                    gate_base + rotated_k * BLOCK_K,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                )
                up = tl.load(
                    up_base + rotated_k * BLOCK_K,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                )
                gate_acc += tl.dot(a, tl.trans(gate), out_dtype=tl.int32)
                up_acc += tl.dot(a, tl.trans(up), out_dtype=tl.int32)

            a_scale = tl.load(A_scale + offsets_m, mask=mask_m, other=0.0).to(
                tl.float32
            )
            scale_base = B_scale + group_idx.to(tl.int64) * (2 * N) + offsets_n
            gate_scale = tl.load(scale_base, mask=mask_n, other=0.0).to(tl.float32)
            up_scale = tl.load(scale_base + N, mask=mask_n, other=0.0).to(tl.float32)
            gate = gate_acc.to(tl.float32) * a_scale[:, None] * gate_scale[None, :]
            up = up_acc.to(tl.float32) * a_scale[:, None] * up_scale[None, :]
            output = gate * tl.sigmoid(gate) * up
            output_mask = mask_m[:, None] & mask_n[None, :]
            value = output.to(storage_dtype).to(tl.float32)
            amax = tl.max(tl.where(output_mask, tl.abs(value), 0.0), axis=1)
            nan_term = tl.sum(
                tl.where(output_mask & (value != value), value, 0.0),
                axis=1,
            )
            stat_offsets = offsets_m * num_n_tiles + tile_n
            tl.store(Tile_amax + stat_offsets, amax, mask=mask_m)
            tl.store(Tile_nan + stat_offsets, nan_term, mask=mask_m)
            tl.store(
                C + offsets_m[:, None] * N + offsets_n[None, :],
                output.to(C.dtype.element_ty),
                mask=output_mask,
            )

        last_count = current_count % total_cores
        group_start = group_end


@triton.jit
def _int8_quantize_rows_kernel(
    X,
    Q,
    scales,
    M,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    MASK_K: tl.constexpr,
    OVERLAP: tl.constexpr,
    MASK_M: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    row_offsets = rows.to(tl.int64) * K
    columns = tl.arange(0, BLOCK_K)
    amax = tl.zeros((ROWS,), tl.float32)
    nan_term = tl.zeros((ROWS,), tl.float32)
    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=row_mask[:, None] & mask_k[None, :],
                    other=0.0,
                )
            else:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
        elif MASK_M:
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        x = x.to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
        nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=1)

    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    if MASK_M:
        tl.store(scales + rows, scale, mask=row_mask)
    else:
        tl.store(scales + rows, scale)

    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                mask = row_mask[:, None] & mask_k[None, :]
            else:
                mask = mask_k[None, :]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        elif MASK_M:
            mask = row_mask[:, None]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        q = _round_to_int8_even(tl.div_rn(x.to(tl.float32), scale[:, None]))
        if MASK_K or MASK_M:
            tl.store(Q + row_offsets[:, None] + offsets[None, :], q, mask=mask)
        else:
            tl.store(Q + row_offsets[:, None] + offsets[None, :], q)


@triton.jit
def _int8_quantize_rows_resident_magic_kernel(
    X,
    Q,
    scales,
    M,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    row_offsets = rows.to(tl.int64) * K
    offsets = tl.arange(0, BLOCK_K)
    x = tl.load(
        X + row_offsets[:, None] + offsets[None, :],
        mask=row_mask[:, None],
        other=0.0,
    )
    xf = x.to(tl.float32)
    amax = tl.max(tl.abs(xf), axis=1)
    nan_term = tl.sum(tl.where(xf != xf, xf, 0.0), axis=1)
    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    tl.store(scales + rows, scale, mask=row_mask)
    q = _round_to_int8_even_magic_direct(tl.div_rn(xf, scale[:, None]))
    tl.store(Q + row_offsets[:, None] + offsets[None, :], q, mask=row_mask[:, None])


@triton.jit
def _int8_quantize_row_flat_magic_kernel(
    X,
    Q,
    scales,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    OVERLAP: tl.constexpr,
    RESIDENT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK_K)
    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    if RESIDENT:
        x = tl.load(X + row * K + columns).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        nan_term = tl.sum(tl.where(x != x, x, 0.0), axis=0)
        amax = tl.maximum(amax, eps) + nan_term
        scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
        tl.store(scales + row, scale)
        q = _round_to_int8_even_magic(tl.div_rn(x, scale))
        tl.store(Q + row * K + columns, q)
    else:
        amax = tl.zeros((), tl.float32)
        nan_term = tl.zeros((), tl.float32)
        for step in tl.range(0, STEPS):
            start = step * BLOCK_K
            if OVERLAP and step == STEPS - 1:
                start = K - BLOCK_K
            offsets = columns + start
            x = tl.load(X + row * K + offsets).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
            nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=0)

        amax = tl.maximum(amax, eps) + nan_term
        scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
        tl.store(scales + row, scale)
        for step in tl.range(0, STEPS):
            start = step * BLOCK_K
            if OVERLAP and step == STEPS - 1:
                start = K - BLOCK_K
            offsets = columns + start
            x = tl.load(X + row * K + offsets)
            q = _round_to_int8_even_magic_direct(tl.div_rn(x.to(tl.float32), scale))
            tl.store(Q + row * K + offsets, q)


@triton.jit
def _int8_quantize_rows_stats_kernel(
    X,
    Q,
    scales,
    Tile_amax,
    Tile_nan,
    M,
    K: tl.constexpr,
    NUM_STAT_TILES: tl.constexpr,
    BLOCK_STATS: tl.constexpr,
    USE_STATS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    MASK_K: tl.constexpr,
    OVERLAP: tl.constexpr,
    MASK_M: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    row_offsets = rows.to(tl.int64) * K
    columns = tl.arange(0, BLOCK_K)
    amax = tl.zeros((ROWS,), tl.float32)
    nan_term = tl.zeros((ROWS,), tl.float32)
    if USE_STATS:
        stat_columns = tl.arange(0, BLOCK_STATS)
        stat_mask = stat_columns < NUM_STAT_TILES
        stat_offsets = rows[:, None] * NUM_STAT_TILES + stat_columns[None, :]
        if MASK_M:
            stat_mask = row_mask[:, None] & stat_mask[None, :]
        else:
            stat_mask = tl.broadcast_to(stat_mask[None, :], (ROWS, BLOCK_STATS))
        tile_amax = tl.load(Tile_amax + stat_offsets, mask=stat_mask, other=0.0)
        tile_nan = tl.load(Tile_nan + stat_offsets, mask=stat_mask, other=0.0)
        amax = tl.max(tile_amax, axis=1)
        nan_term = tl.sum(tile_nan, axis=1)
    else:
        for step in tl.range(0, STEPS):
            start = step * BLOCK_K
            if OVERLAP and step == STEPS - 1:
                start = K - BLOCK_K
            offsets = columns + start
            if MASK_K:
                mask_k = offsets < K
                if MASK_M:
                    x = tl.load(
                        X + row_offsets[:, None] + offsets[None, :],
                        mask=row_mask[:, None] & mask_k[None, :],
                        other=0.0,
                    )
                else:
                    x = tl.load(
                        X + row_offsets[:, None] + offsets[None, :],
                        mask=mask_k[None, :],
                        other=0.0,
                    )
            elif MASK_M:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                )
            else:
                x = tl.load(X + row_offsets[:, None] + offsets[None, :])
            x = x.to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
            nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=1)

    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    if MASK_M:
        tl.store(scales + rows, scale, mask=row_mask)
    else:
        tl.store(scales + rows, scale)

    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                mask = row_mask[:, None] & mask_k[None, :]
            else:
                mask = mask_k[None, :]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        elif MASK_M:
            mask = row_mask[:, None]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        quotient = tl.div_rn(x.to(tl.float32), scale[:, None])
        if K >= 4096:
            q = _round_to_int8_even_magic_direct(quotient)
        else:
            q = _round_to_int8_even(quotient)
        if MASK_K or MASK_M:
            tl.store(Q + row_offsets[:, None] + offsets[None, :], q, mask=mask)
        else:
            tl.store(Q + row_offsets[:, None] + offsets[None, :], q)


@triton.jit
def _routing_inverse_kernel(
    sorted_token_ids,
    inverse_permutation,
    M,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < M
    flat_ids = tl.load(sorted_token_ids + rows, mask=mask, other=0)
    tl.store(inverse_permutation + flat_ids, rows.to(tl.int32), mask=mask)


@triton.jit
def _moe_align_inverse_chunkscatter_kernel(
    topk_ids,
    inverse_permutation,
    chunk_offs,
    numel,
    num_experts,
    BLOCK_C: tl.constexpr,
):
    c = tl.program_id(0)
    offsets = c * BLOCK_C + tl.arange(0, BLOCK_C)
    valid = offsets < numel
    ids = tl.load(topk_ids + offsets, mask=valid, other=0).to(tl.int32)
    keys = ids.to(tl.float32) * 4096.0 + tl.arange(0, BLOCK_C).to(tl.float32)
    keys = tl.where(valid, keys, 1e30)
    sorted_keys = al.sort(keys, dim=0)
    sorted_ids = tl.where(valid, sorted_keys, 0.0).to(tl.int32)
    experts = sorted_ids >> 12
    local_ids = sorted_ids & 4095
    run = tl.associative_scan((sorted_ids & 0x7FFFF000) | 1, 0, _moe_keyed_add)
    local_rank = (run - 1) & 4095
    base = tl.load(chunk_offs + c * num_experts + experts, mask=valid, other=0)
    tl.store(
        inverse_permutation + c * BLOCK_C + local_ids,
        base + local_rank,
        mask=valid,
    )


@triton.jit
def _moe_sort_routes_kernel(
    topk_ids,
    counts,
    routes,
    numel,
    EXPERTS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    LOG_C: tl.constexpr,
    SINGLE: tl.constexpr,
):
    c = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_C)
    offsets = c * BLOCK_C + lanes
    ids = tl.load(topk_ids + offsets, mask=offsets < numel, other=EXPERTS)
    # Sort once for both the histogram and the stable local ranks.
    keys = al.sort((ids.to(tl.int32) * BLOCK_C + lanes).to(tl.float32), dim=0)
    e = tl.arange(0, EXPERTS)
    ends = tl.zeros((EXPERTS,), tl.int32)
    for i in tl.static_range(LOG_C, -1, -1):
        idx = ends + (1 << i)
        mid = tl.minimum(idx, BLOCK_C) - 1
        val = tl.gather(keys, mid, axis=0)
        ends = tl.where((idx <= BLOCK_C) & (val < (e + 1) * BLOCK_C), idx, ends)
    starts = tl.gather(
        ends.to(tl.float32), (e + EXPERTS - 1) & (EXPERTS - 1), axis=0
    ).to(tl.int32)
    starts = tl.where(e == 0, 0, starts)
    tl.store(counts + c * EXPERTS + e, ends - starts)

    ordered = keys.to(tl.int32)
    if SINGLE:
        original = ordered & (BLOCK_C - 1)
        perm = al.sort((original * BLOCK_C + lanes).to(tl.float32), dim=0)
        tl.store(routes + lanes, perm.to(tl.int32) & (BLOCK_C - 1), mask=lanes < numel)
    else:
        # At most 11 bits for the lane, 8 for the expert, 11 for rank.
        # The sentinel expert maps to zero for the gather and is never emitted.
        experts = (ordered >> LOG_C) & 255
        rank = lanes - tl.gather(starts.to(tl.float32), experts, axis=0).to(tl.int32)
        tl.store(
            routes + offsets, (ordered & (256 * BLOCK_C - 1)) | (rank << (LOG_C + 8))
        )


@triton.jit
def _moe_align_inverse_contiguous_kernel(
    topk_ids,
    inverse_permutation,
    chunk_offs,
    numel,
    num_experts,
    BLOCK_C: tl.constexpr,
    PACKED: tl.constexpr,
    LOG_C: tl.constexpr,
):
    c = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_C)
    offsets = c * BLOCK_C + lanes
    valid = offsets < numel
    if PACKED:
        data = tl.load(topk_ids + offsets)
        local_ids = data & (BLOCK_C - 1)
        experts = (data >> LOG_C) & 255
        local_rank = data >> (LOG_C + 8)
        bases = tl.load(chunk_offs + c * 256 + tl.arange(0, 256))
        base = tl.gather(bases.to(tl.float32), experts, axis=0).to(tl.int32)
    else:
        ids = tl.load(topk_ids + offsets, mask=valid, other=0).to(tl.int32)
        keys = ids.to(tl.float32) * 4096.0 + lanes.to(tl.float32)
        keys = tl.where(valid, keys, 1e30)
        sorted_keys = al.sort(keys, dim=0)
        sorted_ids = tl.where(valid, sorted_keys, 0.0).to(tl.int32)
        experts = sorted_ids >> 12
        local_ids = sorted_ids & 4095
        run = tl.associative_scan((sorted_ids & 0x7FFFF000) | 1, 0, _moe_keyed_add)
        local_rank = (run - 1) & 4095
        base = tl.load(chunk_offs + c * num_experts + experts, mask=valid, other=0)
    destinations = base + local_rank
    # Padding follows all valid keys after the first sort. Give each
    # padded lane its own suffix index so the second sort is a permutation.
    local_ids = tl.where(valid, local_ids, lanes)
    restore_keys = (local_ids * BLOCK_C + lanes).to(tl.float32)
    restore_keys = al.sort(restore_keys, dim=0)
    restore_lanes = restore_keys.to(tl.int32) & (BLOCK_C - 1)
    ordered_destinations = tl.gather(
        destinations.to(tl.float32), restore_lanes, axis=0
    ).to(tl.int32)
    tl.store(inverse_permutation + offsets, ordered_destinations, mask=valid)


@triton.jit
def _quantize_scatter_int8_kernel(
    X,
    inverse_permutation,
    Q,
    scales,
    M,
    K: tl.constexpr,
    top_k: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    MASK_K: tl.constexpr,
    OVERLAP: tl.constexpr,
    MASK_M: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    row_offsets = rows.to(tl.int64) * K
    columns = tl.arange(0, BLOCK_K)
    amax = tl.zeros((ROWS,), tl.float32)
    nan_term = tl.zeros((ROWS,), tl.float32)
    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=row_mask[:, None] & mask_k[None, :],
                    other=0.0,
                )
            else:
                x = tl.load(
                    X + row_offsets[:, None] + offsets[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
        elif MASK_M:
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        x = x.to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
        nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=1)

    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    flat_ids = rows * top_k
    for index in tl.static_range(top_k):
        if MASK_M:
            destinations = tl.load(
                inverse_permutation + flat_ids + index, mask=row_mask, other=0
            )
            tl.store(scales + destinations, scale, mask=row_mask)
        else:
            destinations = tl.load(inverse_permutation + flat_ids + index)
            tl.store(scales + destinations, scale)

    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask_k = offsets < K
            if MASK_M:
                mask = row_mask[:, None] & mask_k[None, :]
            else:
                mask = mask_k[None, :]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        elif MASK_M:
            mask = row_mask[:, None]
            x = tl.load(
                X + row_offsets[:, None] + offsets[None, :], mask=mask, other=0.0
            )
        else:
            x = tl.load(X + row_offsets[:, None] + offsets[None, :])
        q = _round_to_int8_even(tl.div_rn(x.to(tl.float32), scale[:, None]))
        for index in tl.static_range(top_k):
            if MASK_M:
                destinations = tl.load(
                    inverse_permutation + flat_ids + index, mask=row_mask, other=0
                )
                destination_offsets = destinations.to(tl.int64) * K
                tl.store(
                    Q + destination_offsets[:, None] + offsets[None, :],
                    q,
                    mask=mask,
                )
            else:
                destinations = tl.load(inverse_permutation + flat_ids + index)
                destination_offsets = destinations.to(tl.int64) * K
                if MASK_K:
                    tl.store(
                        Q + destination_offsets[:, None] + offsets[None, :],
                        q,
                        mask=mask,
                    )
                else:
                    tl.store(
                        Q + destination_offsets[:, None] + offsets[None, :],
                        q,
                        mask=row_mask[:, None],
                    )


@triton.jit
def _quantize_scatter_int8_single_kernel(
    X,
    inverse_permutation,
    Q,
    scales,
    K: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STEPS: tl.constexpr,
    MASK_K: tl.constexpr,
    OVERLAP: tl.constexpr,
    USE_MAGIC: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = X + row * K
    columns = tl.arange(0, BLOCK_K)
    amax = tl.zeros((), tl.float32)
    nan_term = tl.zeros((), tl.float32)
    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            x = tl.load(base + offsets, mask=offsets < K, other=0.0)
        else:
            x = tl.load(base + offsets)
        x = x.to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
        nan_term += tl.sum(tl.where(x != x, x, 0.0), axis=0)

    eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    flat_id = tl.program_id(0) * top_k
    for index in tl.static_range(top_k):
        if inverse_permutation is None:
            destination = flat_id + index
        else:
            destination = tl.load(inverse_permutation + flat_id + index)
        tl.store(scales + destination, scale)

    for step in tl.range(0, STEPS):
        start = step * BLOCK_K
        if OVERLAP and step == STEPS - 1:
            start = K - BLOCK_K
        offsets = columns + start
        if MASK_K:
            mask = offsets < K
            x = tl.load(base + offsets, mask=mask, other=0.0)
        else:
            x = tl.load(base + offsets)
        quotient = tl.div_rn(x.to(tl.float32), scale)
        if USE_MAGIC:
            q = _round_to_int8_even_magic_direct(quotient)
        else:
            q = _round_to_int8_even(quotient)
        for index in tl.static_range(top_k):
            if inverse_permutation is None:
                destination64 = (flat_id + index).to(tl.int64)
            else:
                destination64 = tl.load(inverse_permutation + flat_id + index).to(
                    tl.int64
                )
            if MASK_K:
                tl.store(Q + destination64 * K + offsets, q, mask=mask)
            else:
                tl.store(Q + destination64 * K + offsets, q)


@triton.jit
def _quantize_scatter_int8_persistent_kernel(
    X,
    inverse_permutation,
    Q,
    scales,
    M,
    K: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MASK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    workers = tl.num_programs(0)
    offsets = tl.arange(0, BLOCK_K)
    valid = offsets < K
    for row in range(pid, M, workers):
        row64 = row.to(tl.int64)
        if MASK_K:
            x = tl.load(X + row64 * K + offsets, mask=valid, other=0.0)
        else:
            x = tl.load(X + row64 * K + offsets)
        xf = x.to(tl.float32)
        amax = tl.max(tl.where(valid, tl.abs(xf), 0.0), axis=0)
        nan_term = tl.sum(tl.where(valid & (xf != xf), xf, 0.0), axis=0)
        eps = tl.full((), 1e-10, tl.float32).to(X.dtype.element_ty).to(tl.float32)
        amax = tl.maximum(amax, eps) + nan_term
        scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
        q = _round_to_int8_even_magic_direct(tl.div_rn(xf, scale))
        flat_id = row * top_k
        for index in tl.static_range(top_k):
            destination = tl.load(inverse_permutation + flat_id + index)
            tl.store(scales + destination, scale)
            destination64 = destination.to(tl.int64)
            if MASK_K:
                tl.store(Q + destination64 * K + offsets, q, mask=valid)
            else:
                tl.store(Q + destination64 * K + offsets, q)


@triton.jit
def _tiny_decode_moe_int8_kernel(
    X,
    W1,
    W2,
    W1_scale,
    W2_scale,
    topk_weights,
    topk_ids,
    Q1,
    A1_scale,
    Q2,
    A2_scale,
    output,
    numel,
    num_tokens,
    H: tl.constexpr,
    I: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offsets_h = tl.arange(0, BLOCK_H)
    offsets_i = tl.arange(0, BLOCK_I)
    mask_h = offsets_h < H
    mask_i = offsets_i < I
    for flat_id in range(0, numel):
        source_row = flat_id // top_k
        expert = tl.load(topk_ids + flat_id).to(tl.int64)
        x = tl.load(X + source_row * H + offsets_h, mask=mask_h, other=0.0)
        q1, a1_scale = _per_token_int8_values(x, mask_h, X.dtype.element_ty)
        tl.store(Q1 + flat_id * H + offsets_h, q1, mask=mask_h)
        tl.store(A1_scale + flat_id, a1_scale)
        tl.debug_barrier()
        gate_acc = tl.zeros((BLOCK_I,), dtype=tl.int32)
        up_acc = tl.zeros((BLOCK_I,), dtype=tl.int32)
        for start in range(0, H, BLOCK_K):
            offsets_k = start + tl.arange(0, BLOCK_K)
            mask_k = offsets_k < H
            q = tl.load(Q1 + flat_id * H + offsets_k, mask=mask_k, other=0)
            gate = tl.load(
                W1 + expert * (2 * I) * H + offsets_i[:, None] * H + offsets_k[None, :],
                mask=mask_i[:, None] & mask_k[None, :],
                other=0,
            )
            up = tl.load(
                W1
                + expert * (2 * I) * H
                + (I + offsets_i[:, None]) * H
                + offsets_k[None, :],
                mask=mask_i[:, None] & mask_k[None, :],
                other=0,
            )
            gate_acc += tl.sum(q[None, :].to(tl.int32) * gate.to(tl.int32), axis=1)
            up_acc += tl.sum(q[None, :].to(tl.int32) * up.to(tl.int32), axis=1)
        gate_scale = tl.load(W1_scale + expert * (2 * I) + offsets_i, mask=mask_i)
        up_scale = tl.load(
            W1_scale + expert * (2 * I) + I + offsets_i,
            mask=mask_i,
        )
        gate = gate_acc.to(tl.float32) * a1_scale * gate_scale
        up = up_acc.to(tl.float32) * a1_scale * up_scale
        value = (gate * tl.sigmoid(gate) * up).to(X.dtype.element_ty).to(tl.float32)
        q2, a2_scale = _per_token_int8_values(value, mask_i, X.dtype.element_ty)
        tl.store(Q2 + flat_id * I + offsets_i, q2, mask=mask_i)
        tl.store(A2_scale + flat_id, a2_scale)
    tl.debug_barrier()

    for token in range(0, num_tokens):
        result = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for index in tl.static_range(top_k):
            flat_id = token * top_k + index
            expert = tl.load(topk_ids + flat_id).to(tl.int64)
            accumulator = tl.zeros((BLOCK_H,), dtype=tl.int32)
            for start in range(0, I, BLOCK_K):
                offsets_k = start + tl.arange(0, BLOCK_K)
                mask_k = offsets_k < I
                q = tl.load(Q2 + flat_id * I + offsets_k, mask=mask_k, other=0)
                weight = tl.load(
                    W2 + expert * H * I + offsets_h[:, None] * I + offsets_k[None, :],
                    mask=mask_h[:, None] & mask_k[None, :],
                    other=0,
                )
                accumulator += tl.sum(
                    q[None, :].to(tl.int32) * weight.to(tl.int32),
                    axis=1,
                )
            a2_scale = tl.load(A2_scale + flat_id)
            weight_scale = tl.load(W2_scale + expert * H + offsets_h, mask=mask_h)
            router_weight = tl.load(topk_weights + flat_id).to(tl.float32)
            result += (
                accumulator.to(tl.float32) * a2_scale * weight_scale * router_weight
            )
        tl.store(
            output + token * H + offsets_h,
            result.to(output.dtype.element_ty),
            mask=mask_h,
        )


@triton.jit
def _decode_down_int8_kernel(
    Q,
    W,
    Q_scale,
    W_scale,
    topk_weights,
    topk_ids,
    inverse_permutation,
    output,
    H: tl.constexpr,
    I: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    block_n = tl.program_id(1)
    offsets_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offsets_n < H
    result = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for index in tl.static_range(top_k):
        flat_id = token * top_k + index
        expert = tl.load(topk_ids + flat_id).to(tl.int64)
        row = tl.load(inverse_permutation + flat_id).to(tl.int64)
        accumulator = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for start in range(0, I, BLOCK_K):
            offsets_k = start + tl.arange(0, BLOCK_K)
            mask_k = offsets_k < I
            q = tl.load(Q + row * I + offsets_k, mask=mask_k, other=0)
            weight = tl.load(
                W + expert * H * I + offsets_n[:, None] * I + offsets_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            )
            accumulator += tl.sum(
                q[None, :].to(tl.int32) * weight.to(tl.int32),
                axis=1,
            )
        activation_scale = tl.load(Q_scale + row)
        weight_scale = tl.load(W_scale + expert * H + offsets_n, mask=mask_n)
        router_weight = tl.load(topk_weights + flat_id).to(tl.float32)
        result += (
            accumulator.to(tl.float32) * activation_scale * weight_scale * router_weight
        )
    tl.store(
        output + token * H + offsets_n,
        result.to(output.dtype.element_ty),
        mask=mask_n,
    )


@triton.jit
def _convert_router_weights_fp32_kernel(W, output, total, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    weights = tl.load(W + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(output + offsets, weights, mask=mask)


@triton.jit
def _moe_unsort_weighted_sum_kernel(
    C,
    inv_perm,
    topk_weights,
    output,
    K: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASK_N: tl.constexpr = True,
):
    pid = tl.program_id(0)
    num_blocks_n: tl.constexpr = tl.cdiv(K, BLOCK_N)
    token = pid // num_blocks_n
    block_n = pid % num_blocks_n
    offsets_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_n = tl.max_contiguous(tl.multiple_of(offsets_n, BLOCK_N), BLOCK_N)
    mask_n = offsets_n < K
    accumulator = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for index in tl.static_range(top_k):
        if inv_perm is None:
            position = (token * top_k + index).to(tl.int64)
        else:
            position = tl.load(inv_perm + token * top_k + index).to(tl.int64)
        if MASK_N:
            value = tl.load(
                C + position * K + offsets_n,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)
        else:
            value = tl.load(C + position * K + offsets_n).to(tl.float32)
        if topk_weights is not None:
            value *= tl.load(topk_weights + token * top_k + index).to(tl.float32)
        accumulator += value
    if MASK_N:
        tl.store(
            output + token.to(tl.int64) * K + offsets_n,
            accumulator.to(output.dtype.element_ty),
            mask=mask_n,
        )
    else:
        tl.store(
            output + token.to(tl.int64) * K + offsets_n,
            accumulator.to(output.dtype.element_ty),
        )


def _unsort_weighted_sum(cache, inverse, topk_weights, output, top_k):
    tokens, hidden_size = output.shape
    if (
        topk_weights is not None
        and top_k == 8
        and tokens >= 16
        and hidden_size >= 2048
        and topk_weights.dtype == torch.bfloat16
    ):
        total = topk_weights.numel()
        converted_weights = torch.empty(
            total, dtype=torch.float32, device=topk_weights.device
        )
        block = 1024
        _convert_router_weights_fp32_kernel[(triton.cdiv(total, block),)](
            topk_weights,
            converted_weights,
            total,
            BLOCK=block,
        )
        topk_weights = converted_weights
    block_n = min(4096, triton.next_power_of_2(hidden_size))
    grid = (tokens * triton.cdiv(hidden_size, block_n),)
    _moe_unsort_weighted_sum_kernel[grid](
        cache,
        inverse,
        topk_weights,
        output,
        hidden_size,
        top_k=top_k,
        BLOCK_N=block_n,
        MASK_N=hidden_size % block_n != 0,
    )


def _decode_align_gather_quant(hidden, topk_ids, num_experts):
    numel = topk_ids.numel()
    hidden_size = hidden.shape[1]
    top_k = topk_ids.shape[1]
    sorted_token_ids = torch.empty(numel, dtype=torch.int32, device=hidden.device)
    counts = torch.empty(num_experts, dtype=torch.int32, device=hidden.device)
    quantized = torch.empty(numel, hidden_size, dtype=torch.int8, device=hidden.device)
    scales = torch.empty(numel, 1, dtype=torch.float32, device=hidden.device)
    inverse_permutation = torch.empty(numel, dtype=torch.int32, device=hidden.device)
    _decode_align_gather_quant_kernel[(1,)](
        hidden,
        topk_ids,
        sorted_token_ids,
        counts,
        quantized,
        scales,
        inverse_permutation,
        numel,
        num_experts,
        hidden_size,
        top_k=top_k,
        NUM_EXPERTS_PAD=triton.next_power_of_2(num_experts),
        BLOCK=max(16, triton.next_power_of_2(numel)),
        BLOCK_K=triton.next_power_of_2(hidden_size),
        num_warps=4,
    )
    return (
        sorted_token_ids,
        counts,
        quantized,
        scales,
        inverse_permutation,
    )


def _align_experts(topk_ids, num_experts):
    numel = topk_ids.numel()
    if numel > 256:
        return _moe_align_parallel(topk_ids, num_experts)
    sorted_token_ids = torch.empty(numel, dtype=torch.int32, device=topk_ids.device)
    counts = torch.empty(num_experts, dtype=torch.int32, device=topk_ids.device)
    block = max(16, triton.next_power_of_2(numel))
    _moe_align_single_kernel[(1,)](
        topk_ids,
        sorted_token_ids,
        counts,
        numel,
        num_experts,
        NUM_EXPERTS_PAD=triton.next_power_of_2(num_experts),
        BLOCK=block,
    )
    return sorted_token_ids, counts


def _align_experts_inverse(topk_ids, num_experts, inverse_permutation):
    numel = topk_ids.numel()
    device = topk_ids.device
    counts = torch.empty(num_experts, dtype=torch.int32, device=device)
    if num_experts in (8, 256) and numel <= 2048:
        block_c = max(16, triton.next_power_of_2(numel))
        _moe_sort_routes_kernel[(1,)](
            topk_ids,
            counts,
            inverse_permutation,
            numel,
            EXPERTS=num_experts,
            BLOCK_C=block_c,
            LOG_C=block_c.bit_length() - 1,
            SINGLE=True,
        )
        return counts

    row_start = torch.empty_like(counts)
    # FP32 gather represents every destination exactly below 2**24.
    packed = num_experts == 256 and numel < (1 << 24)
    block_c = 256
    if packed:
        block_c = 2048 if numel >= 16384 else 1024
    num_chunks = triton.cdiv(numel, block_c)
    chunk_counts = torch.empty(
        num_chunks * num_experts, dtype=torch.int32, device=device
    )
    chunk_offs = torch.empty_like(chunk_counts)
    if packed:
        routes = torch.empty(num_chunks * block_c, dtype=torch.int32, device=device)
        _moe_sort_routes_kernel[(num_chunks,)](
            topk_ids,
            chunk_counts,
            routes,
            numel,
            EXPERTS=num_experts,
            BLOCK_C=block_c,
            LOG_C=block_c.bit_length() - 1,
            SINGLE=False,
        )
    else:
        routes = topk_ids
        _moe_align_chunkcount_kernel[(num_chunks,)](
            topk_ids,
            chunk_counts,
            numel,
            num_experts,
            NUM_EXPERTS_PAD=triton.next_power_of_2(num_experts),
            BLOCK_C=block_c,
        )
    _moe_align_chunkmeta_kernel[(1,)](
        chunk_counts,
        counts,
        row_start,
        chunk_offs,
        num_experts,
        num_chunks,
        BLOCK_E=triton.next_power_of_2(num_experts),
    )
    if packed or 32768 <= numel < (1 << 24):
        _moe_align_inverse_contiguous_kernel[(num_chunks,)](
            routes,
            inverse_permutation,
            chunk_offs,
            numel,
            num_experts,
            BLOCK_C=block_c,
            PACKED=packed,
            LOG_C=block_c.bit_length() - 1,
        )
    else:
        _moe_align_inverse_chunkscatter_kernel[(num_chunks,)](
            topk_ids,
            inverse_permutation,
            chunk_offs,
            numel,
            num_experts,
            BLOCK_C=block_c,
        )
    return counts


def _gather_quantize_int8(hidden, topk_ids, sorted_token_ids, inverse_permutation=None):
    sorted_size = topk_ids.numel()
    num_tokens, hidden_size = hidden.shape
    top_k = topk_ids.shape[1]
    quantized = torch.empty(
        sorted_size, hidden_size, dtype=torch.int8, device=hidden.device
    )
    scales = torch.empty(sorted_size, 1, dtype=torch.float32, device=hidden.device)
    # With neither permutation, single-token decode keeps the router order.
    if inverse_permutation is None and sorted_token_ids is not None:
        inverse_permutation = torch.empty(
            sorted_size, dtype=torch.int32, device=hidden.device
        )
        _routing_inverse_kernel[(triton.cdiv(sorted_size, 256),)](
            sorted_token_ids,
            inverse_permutation,
            sorted_size,
            BLOCK=256,
        )
    block_k, steps, mask_k, overlap, row_tile, mask_m = _quant_tile_config(
        num_tokens, hidden_size
    )
    if hidden_size == 4096:
        block_k = 4096
        steps = 1
        overlap = False
    elif hidden_size == 7168 and top_k == 8:
        # One masked vector saves six extra passes over the routing indices.
        block_k, steps, mask_k = 8192, 1, True
    if hidden_size <= 2048 and row_tile == 1:
        vector_cores = _vector_core_count(hidden.device.index)
        workers = (
            vector_cores if num_tokens >= 4096 else min(4 * vector_cores, num_tokens)
        )
        with _manual_persistent_schedule():
            _quantize_scatter_int8_persistent_kernel[(workers,)](
                hidden,
                inverse_permutation,
                quantized,
                scales,
                num_tokens,
                K=hidden_size,
                top_k=top_k,
                BLOCK_K=block_k,
                MASK_K=mask_k,
                num_warps=4 if num_tokens >= 4096 else 2,
            )
    elif row_tile == 1:
        _quantize_scatter_int8_single_kernel[(num_tokens,)](
            hidden,
            inverse_permutation,
            quantized,
            scales,
            K=hidden_size,
            top_k=top_k,
            BLOCK_K=block_k,
            STEPS=steps,
            MASK_K=mask_k,
            OVERLAP=overlap,
            USE_MAGIC=hidden_size == 4096 or (hidden_size == 7168 and top_k == 8),
            num_warps=2 if hidden_size == 4096 else 4,
        )
    else:
        _quantize_scatter_int8_kernel[(triton.cdiv(num_tokens, row_tile),)](
            hidden,
            inverse_permutation,
            quantized,
            scales,
            num_tokens,
            K=hidden_size,
            top_k=top_k,
            ROWS=row_tile,
            BLOCK_K=block_k,
            STEPS=steps,
            MASK_K=mask_k,
            OVERLAP=overlap,
            MASK_M=mask_m,
            num_warps=4,
        )
    return quantized, scales, inverse_permutation


def _gemm_config(m, n, k, groups):
    average_group_m = (m + groups - 1) // groups
    # Allow for uneven routing near a tile boundary. An extra M tile
    # reloads both large expert panels even for a single overflow row.
    large_experts = groups == 8 and min(n, k) >= 4096 and max(n, k) >= 8192
    if large_experts and 8 < average_group_m <= 32:
        average_group_m += (average_group_m + 7) // 8
    if average_group_m <= 16:
        block_m = 16
    elif average_group_m <= 32:
        block_m = 32
    elif large_experts and 60 <= average_group_m <= 80:
        # Leave headroom for imbalanced routing without padding to 128 rows.
        block_m = 96
    elif average_group_m <= 64:
        block_m = 64
    else:
        block_m = 128
    block_n = max(16, min(128, triton.next_power_of_2(n)))
    if groups == 256 and n == 2048 and k == 7168 and 32 <= m <= 16 * groups:
        # A larger gate/up panel saves A reloads while M fits a 16-row tile.
        block_n = 192
    block_k = 512 if k >= 1024 else max(32, min(128, triton.next_power_of_2(k)))
    return block_m, block_n, block_k


def _grouped_matmul_int8(
    x, weight, x_scale, weight_scale, group_list, out_dtype, direct=False
):
    groups, n, k = weight.shape
    output = torch.empty((x.shape[0], n), dtype=out_dtype, device=x.device)
    block_m, block_n, block_k = _gemm_config(x.shape[0], n, k, groups)
    if k >= 512:
        block_k = 512
    if k == 128 and n % 512 == 0 and 64 * groups < x.shape[0] <= 192 * groups:
        block_m, block_n = 64, 512
    elif (k == 512 or k >= 1024 or k <= 256) and n >= 256:
        block_n = 256
    if direct and max(n, k) >= 7168 and k % 1024 == 0:
        block_n, block_k = 64, 1024
    with torch_device_fn.device(x.device):
        num_cores = _get_aic_core_num(x.device.index)
        pipeline = (
            dict(multibuffer=True, unit_flag=True, sync_solver=False)
            if k >= 512
            else {}
        )
        rows = x.shape[0]
        if (
            groups == 256
            and n == 2048
            and rows <= (1 << 17)
            and (
                (k == 128 and rows > 32 * groups)
                or (k == 512 and 64 * groups < rows <= 192 * groups)
            )
        ):
            if k == 128:
                # Allow for modest imbalance without padding 33-36 rows to 64.
                block_m = 48 if rows <= 36 * groups else 64
                block_n = 512
            # Rounding up per expert adds at most one extra tile per group.
            chunks = 1 + triton.cdiv(rows, groups * block_m)
            table = torch.empty(1 + groups * chunks, dtype=torch.int32, device=x.device)
            _build_down_tiles_kernel[(chunks,)](group_list, table, block_m)
            _scheduled_down_kernel[(num_cores,)](
                x,
                weight,
                output,
                x_scale,
                weight_scale,
                table,
                N=n,
                K=k,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                **pipeline,
            )
            return output
        _grouped_matmul_int8_kernel[(num_cores,)](
            x,
            weight,
            output,
            x_scale,
            weight_scale,
            group_list,
            GROUPS=x.shape[0] if direct else groups,
            DIRECT_ROUTES=direct,
            N=n,
            K=k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            **pipeline,
        )
    return output


def _grouped_matmul_silu_int8(
    x, weight, x_scale, weight_scale, group_list, out_dtype, direct=False
):
    groups, _, k = weight.shape
    n = weight.shape[1] // 2
    output = torch.empty((x.shape[0], n), dtype=out_dtype, device=x.device)
    block_m, block_n, block_k = _gemm_config(x.shape[0], n, k, groups)
    if direct and max(n, k) >= 7168 and k % 1024 == 0:
        # Narrower panels expose more parallel work for one routed row.
        block_n, block_k = 64, 1024
    num_n_tiles = triton.cdiv(n, block_n)
    emit_stats = n >= 4096 and x.shape[0] >= 128
    if emit_stats:
        tile_amax = torch.empty(
            (x.shape[0], num_n_tiles), dtype=torch.float32, device=x.device
        )
        tile_nan = torch.empty_like(tile_amax)
    else:
        tile_amax = None
        tile_nan = None
    with torch_device_fn.device(x.device):
        num_cores = _get_aic_core_num(x.device.index)
        storage = tl.bfloat16 if out_dtype == torch.bfloat16 else tl.float16
        pipeline = (
            dict(multibuffer=True, unit_flag=True, sync_solver=False)
            if k >= 1024
            else {}
        )
        if emit_stats:
            _grouped_matmul_silu_stats_int8_kernel[(num_cores,)](
                x,
                weight,
                output,
                tile_amax,
                tile_nan,
                x_scale,
                weight_scale,
                group_list,
                GROUPS=groups,
                N=n,
                K=k,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                storage_dtype=storage,
                **pipeline,
            )
        else:
            _grouped_matmul_silu_int8_kernel[(num_cores,)](
                x,
                weight,
                output,
                x_scale,
                x_scale,
                weight_scale,
                group_list,
                GROUPS=x.shape[0] if direct else groups,
                DIRECT_ROUTES=direct,
                N=n,
                K=k,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                FUSE_QUANT=False,
                storage_dtype=storage,
                **pipeline,
            )
    return output, tile_amax, tile_nan


def _grouped_matmul_silu_quant_int8(
    x, weight, x_scale, weight_scale, group_list, storage_dtype
):
    groups, _, k = weight.shape
    n = weight.shape[1] // 2
    output = torch.empty((x.shape[0], n), dtype=torch.int8, device=x.device)
    output_scale = torch.empty(x.shape[0], 1, dtype=torch.float32, device=x.device)
    block_m, _, block_k = _gemm_config(x.shape[0], n, k, groups)
    if k >= 1024:
        block_k = 256
    block_n = triton.next_power_of_2(n)
    # The direct INT8 conversion reduces UB pressure enough for a full
    # 128-column expert tile. Reuse both weight panels across more rows.
    wide_m = n == 128 and k >= 1024 and k % 512 == 0 and x.shape[0] > 32 * groups
    if wide_m:
        block_m, block_k = 128, 512
        pipeline = dict(multibuffer=True, unit_flag=True, sync_solver=False)
    else:
        block_m = min(block_m, max(16, 4096 // block_n))
        pipeline = {}
    with torch_device_fn.device(x.device):
        num_cores = _get_aic_core_num(x.device.index)
        _grouped_matmul_silu_int8_kernel[(num_cores,)](
            x,
            weight,
            output,
            output_scale,
            x_scale,
            weight_scale,
            group_list,
            GROUPS=groups,
            N=n,
            K=k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            FUSE_QUANT=True,
            DIRECT_QUANT=wide_m,
            storage_dtype=(
                tl.bfloat16 if storage_dtype == torch.bfloat16 else tl.float16
            ),
            **pipeline,
        )
    return output, output_scale


def _quant_tile_config(rows, columns, narrow_stats=False):
    if narrow_stats:
        # Limit the live tile to 16K elements. Smaller batches need
        # enough programs to keep the vector cores busy.
        if columns in (4096, 14336) and rows >= 128:
            block_k = 1024 if rows >= 512 else 2048
            row_tile = 16 if rows >= 512 else (8 if rows >= 256 else 4)
            steps = columns // block_k
            return block_k, steps, False, False, row_tile, rows % row_tile != 0
        block_k = 512
        steps = triton.cdiv(columns, block_k)
        mask_k = False
        overlap = columns % block_k != 0
    elif columns <= 2048:
        block_k = triton.next_power_of_2(columns)
        steps = 1
        mask_k = block_k != columns
        overlap = False
    else:
        block_k = 1024
        steps = triton.cdiv(columns, block_k)
        mask_k = False
        overlap = columns % block_k != 0
    tile_budget = 2048 if narrow_stats or columns <= 1024 else block_k
    row_tile = max(1, min(32, tile_budget // block_k, triton.next_power_of_2(rows)))
    return block_k, steps, mask_k, overlap, row_tile, rows % row_tile != 0


def _quantize_int8(x, tile_amax=None, tile_nan=None):
    rows, columns = x.shape
    use_stats = tile_amax is not None
    quantized = torch.empty((rows, columns), dtype=torch.int8, device=x.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows == 0:
        return quantized, scale
    if not use_stats and (columns == 512 or (columns == 2048 and rows >= 128)):
        # Keep up to 16K values resident, with one scale per row.
        row_tile = 16384 // columns
        _int8_quantize_rows_resident_magic_kernel[(triton.cdiv(rows, row_tile),)](
            x,
            quantized,
            scale,
            rows,
            K=columns,
            ROWS=row_tile,
            BLOCK_K=columns,
            num_warps=4,
        )
        return quantized, scale
    if columns >= 2048 and (not use_stats or columns == 2048):
        resident = columns == 2048
        block_k = 2048
        _int8_quantize_row_flat_magic_kernel[(rows,)](
            x,
            quantized,
            scale,
            K=columns,
            BLOCK_K=block_k,
            STEPS=triton.cdiv(columns, block_k),
            OVERLAP=columns % block_k != 0,
            RESIDENT=resident,
            num_warps=4,
            num_stages=1 if resident else 2,
        )
        return quantized, scale
    narrow_stats = use_stats and columns >= 4096
    block_k, steps, mask_k, overlap, row_tile, mask_m = _quant_tile_config(
        rows, columns, narrow_stats
    )
    num_stat_tiles = tile_amax.shape[1] if use_stats else 1
    grid = (triton.cdiv(rows, row_tile),)
    if use_stats:
        _int8_quantize_rows_stats_kernel[grid](
            x,
            quantized,
            scale,
            tile_amax,
            tile_nan,
            rows,
            K=columns,
            NUM_STAT_TILES=num_stat_tiles,
            BLOCK_STATS=triton.next_power_of_2(num_stat_tiles),
            USE_STATS=True,
            ROWS=row_tile,
            BLOCK_K=block_k,
            STEPS=steps,
            MASK_K=mask_k,
            OVERLAP=overlap,
            MASK_M=mask_m,
            num_warps=4,
            num_stages=2 if narrow_stats else 1,
        )
    else:
        _int8_quantize_rows_kernel[grid](
            x,
            quantized,
            scale,
            rows,
            K=columns,
            ROWS=row_tile,
            BLOCK_K=block_k,
            STEPS=steps,
            MASK_K=mask_k,
            OVERLAP=overlap,
            MASK_M=mask_m,
            num_warps=4,
        )
    return quantized, scale


def _tiny_decode_moe_int8(
    hidden,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    output,
):
    num_tokens, hidden_size = hidden.shape
    numel = topk_ids.numel()
    intermediate_size = w2.shape[2]
    top_k = topk_ids.shape[1]
    q1 = torch.empty(numel, hidden_size, dtype=torch.int8, device=hidden.device)
    a1_scale = torch.empty(numel, 1, dtype=torch.float32, device=hidden.device)
    q2 = torch.empty(numel, intermediate_size, dtype=torch.int8, device=hidden.device)
    a2_scale = torch.empty(numel, 1, dtype=torch.float32, device=hidden.device)
    args = (
        hidden,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        q1,
        a1_scale,
        q2,
        a2_scale,
        output,
        numel,
        num_tokens,
        hidden_size,
        intermediate_size,
        top_k,
        triton.next_power_of_2(hidden_size),
        triton.next_power_of_2(intermediate_size),
        32,
    )
    key = (
        hidden.device.index,
        tuple(
            (
                (arg.dtype, arg.data_ptr() % 16 == 0)
                if isinstance(arg, torch.Tensor)
                else arg
            )
            for arg in args
        ),
    )
    _launch_tiny(args, key)


def _decode_down_int8(
    quantized,
    weight,
    activation_scale,
    weight_scale,
    topk_weights,
    topk_ids,
    inverse_permutation,
    output,
):
    tokens, hidden_size = output.shape
    intermediate_size = quantized.shape[1]
    top_k = topk_ids.shape[1]
    block_n = min(128, triton.next_power_of_2(hidden_size))
    block_k = min(128, max(32, triton.next_power_of_2(intermediate_size)))
    _decode_down_int8_kernel[(tokens, triton.cdiv(hidden_size, block_n))](
        quantized,
        weight,
        activation_scale,
        weight_scale,
        topk_weights,
        topk_ids,
        inverse_permutation,
        output,
        H=hidden_size,
        I=intermediate_size,
        top_k=top_k,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )


@triton.jit
def _route_input_scales_kernel(
    scales, inverse, weights, out, routes, BLOCK: tl.constexpr
):
    # Scatter per-route weights into the same expert order as GEMM1.
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = route < routes
    if inverse is None:
        row = route
    else:
        row = tl.load(inverse + route, mask=valid, other=0)
    scale = tl.load(scales + row, mask=valid, other=0.0)
    weight = tl.load(weights + route, mask=valid, other=0.0).to(tl.float32)
    tl.store(out + row, scale * weight, mask=valid)


def fused_experts_int8(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    inplace,
    w1_scale,
    w2_scale,
    apply_router_weight_on_input=False,
):
    num_tokens = hidden_states.shape[0]
    num_experts, n, hidden_size = w1.shape
    top_k = topk_ids.shape[1]
    dtype = hidden_states.dtype
    output = hidden_states if inplace else torch.empty_like(hidden_states)
    w1_scale = w1_scale.view(num_experts, n)
    w2_scale = w2_scale.view(num_experts, hidden_size)

    chunk_size = 16 * 1024
    for begin in range(0, num_tokens, chunk_size):
        end = min(begin + chunk_size, num_tokens)
        current_hidden = hidden_states[begin:end]
        current_topk_ids = topk_ids[begin:end]
        current_topk_weights = topk_weights[begin:end]
        if (
            not apply_router_weight_on_input
            and current_topk_ids.numel() <= 2
            and hidden_size <= 512
            and n <= 1024
        ):
            _tiny_decode_moe_int8(
                current_hidden,
                w1,
                w2,
                current_topk_weights,
                current_topk_ids,
                w1_scale,
                w2_scale,
                output[begin:end],
            )
            continue
        # A single token already provides one row per selected expert.
        # Both GEMMs can index the weights by top-k ID without sorting.
        direct = (
            end - begin == 1
            and n >= 4096
            and (
                (hidden_size == 4096 and top_k in (2, 8))
                or (hidden_size == 7168 and top_k == 8)
            )
        )
        if direct:
            group_list = current_topk_ids
            quantized_hidden, hidden_scale, inverse_permutation = _gather_quantize_int8(
                current_hidden, current_topk_ids, None
            )
        elif current_topk_ids.numel() <= 32 and hidden_size <= 2048:
            (
                sorted_token_ids,
                group_list,
                quantized_hidden,
                hidden_scale,
                inverse_permutation,
            ) = _decode_align_gather_quant(
                current_hidden,
                current_topk_ids,
                num_experts,
            )
        else:
            if current_topk_ids.numel() > 256 or (
                num_experts in (8, 256) and current_topk_ids.numel() >= 64
            ):
                inverse_permutation = torch.empty(
                    current_topk_ids.numel(),
                    dtype=torch.int32,
                    device=current_hidden.device,
                )
                group_list = _align_experts_inverse(
                    current_topk_ids,
                    num_experts,
                    inverse_permutation,
                )
                sorted_token_ids = None
            else:
                sorted_token_ids, group_list = _align_experts(
                    current_topk_ids,
                    num_experts,
                )
                inverse_permutation = None
            (
                quantized_hidden,
                hidden_scale,
                inverse_permutation,
            ) = _gather_quantize_int8(
                current_hidden,
                current_topk_ids,
                sorted_token_ids,
                inverse_permutation,
            )
        if apply_router_weight_on_input:
            # Multiplying the activation scale weights both gate and up in
            # FP32, without another rounding of the quantized activation.
            routed_scale = torch.empty_like(hidden_scale)
            routes = current_topk_ids.numel()
            _route_input_scales_kernel[(triton.cdiv(routes, 256),)](
                hidden_scale,
                inverse_permutation,
                current_topk_weights,
                routed_scale,
                routes,
                BLOCK=256,
            )
            hidden_scale = routed_scale
            current_topk_weights = None
        if n <= 512:
            quantized_cache2, cache2_scale = _grouped_matmul_silu_quant_int8(
                quantized_hidden,
                w1,
                hidden_scale,
                w1_scale,
                group_list,
                dtype,
            )
        else:
            cache2, tile_amax, tile_nan = _grouped_matmul_silu_int8(
                quantized_hidden,
                w1,
                hidden_scale,
                w1_scale,
                group_list,
                dtype,
                direct=direct,
            )
            quantized_cache2, cache2_scale = _quantize_int8(cache2, tile_amax, tile_nan)
        output_chunk = output[begin:end]
        if (
            not apply_router_weight_on_input
            and current_topk_ids.numel() <= 128
            and hidden_size <= 512
            and n <= 1024
        ):
            _decode_down_int8(
                quantized_cache2,
                w2,
                cache2_scale,
                w2_scale,
                current_topk_weights,
                current_topk_ids,
                inverse_permutation,
                output_chunk,
            )
        else:
            cache3 = _grouped_matmul_int8(
                quantized_cache2,
                w2,
                cache2_scale,
                w2_scale,
                group_list,
                dtype,
                direct=direct,
            )
            _unsort_weighted_sum(
                cache3,
                inverse_permutation,
                current_topk_weights,
                output_chunk,
                top_k,
            )

    return output


def _fused_experts_impl(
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
) -> torch.Tensor:
    logger.debug("GEMS_ASCEND FUSED_MOE")
    if hasattr(activation, "value"):
        activation = activation.value
    assert (
        activation == "silu"
    ), f"Only 'silu' activation is supported, got {activation}"

    activation_enum = MoEActivation.from_str(activation)

    # Check constraints
    if use_int4_w4a16:
        # INT4 stored unpacked in INT8 containers (full K dim)
        assert hidden_states.size(1) == w1.size(
            2
        ), f"Hidden size mismatch {hidden_states.size(1)} != {w1.size(2)}"
    elif ocp_mx_scheme is not None:
        if ocp_mx_scheme.startswith("w_mxfp4"):
            assert hidden_states.size(1) == w1.size(2) * 2, "hidden size mismatch"
        elif ocp_mx_scheme.startswith("w_mxfp6"):
            assert (
                hidden_states.size(1) == (w1.size(2) * 4) // 3
            ), "hidden size mismatch"
        else:
            raise NotImplementedError(f"Unsupported ocp_mx_scheme={ocp_mx_scheme}")
    else:
        assert hidden_states.size(1) == w1.size(
            2
        ), f"Hidden size mismatch {hidden_states.size(1)} != {w1.size(2)}"

    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
    assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]

    if hidden_states.dtype == torch.bfloat16:
        compute_type = tl.bfloat16
    elif hidden_states.dtype == torch.float16:
        compute_type = tl.float16
    elif hidden_states.dtype == torch.float32:
        compute_type = tl.float32
    else:
        raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

    # Fast path: unquantized, no EP map -> gather-sort + all-affine GEMMs.
    # (gathering A rows through sorted_token_ids inside the GEMM kernel
    # prevents triton-ascend from lowering tl.dot to the cube unit, so the
    # legacy kernel path below is only kept for quantized/EP cases.)
    no_quant = not (
        use_fp8_w8a8
        or use_int8_w8a8
        or use_int8_w8a16
        or use_int4_w4a16
        or ocp_mx_scheme is not None
        or block_shape is not None
    )
    if (
        no_quant
        and expert_map is None
        and w1_bias is None
        and w2_bias is None
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and w1.is_contiguous()
    ):
        return _fused_experts_fast(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            inplace,
            activation_enum,
            apply_router_weight_on_input,
            compute_type,
        )

    if (
        use_int8_w8a8
        and not use_fp8_w8a8
        and not use_int8_w8a16
        and not use_int4_w4a16
        and ocp_mx_scheme is None
        and per_channel_quant
        and block_shape is None
        and expert_map is None
        and global_num_experts in (-1, w1.shape[0])
        and w1_bias is None
        and w2_bias is None
        and w1_zp is None
        and w2_zp is None
        and a1_scale is None
        and a2_scale is None
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and w1.dtype == torch.int8
        and w2.dtype == torch.int8
        and w1_scale is not None
        and w2_scale is not None
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1_scale.is_contiguous()
        and w2_scale.is_contiguous()
        and topk_weights.is_contiguous()
        and topk_ids.is_contiguous()
        and topk_ids.shape[1] > 0
    ):
        return fused_experts_int8(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            inplace,
            w1_scale,
            w2_scale,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

    num_tokens = hidden_states.size(0)
    E, N, _ = w1.size()
    K = w2.size(1)
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)

    CHUNK_SIZE: int = 16 * 1024
    M = min(num_tokens, CHUNK_SIZE)

    config_dtype = _get_config_dtype_str(
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        dtype=hidden_states.dtype,
    )

    quant_dtype = _get_config_quant_dtype(
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        ocp_mx_scheme=ocp_mx_scheme,
    )

    get_config_func = functools.partial(
        try_get_optimal_moe_config,
        w1.size(),
        w2.size(),
        top_k_num,
        config_dtype,
        block_shape=block_shape,
    )

    config = get_config_func(M)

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

    out_hidden_states = hidden_states if inplace else torch.empty_like(hidden_states)

    if ocp_mx_scheme is not None:
        # Dequantize OCP MX weights (TODO: skip on platforms with native MX)
        if ocp_mx_scheme.startswith("w_mxfp4"):
            w1 = dequant_mxfp4(w1, w1_scale, hidden_states.dtype)
            w1_scale = None
            w2 = dequant_mxfp4(w2, w2_scale, hidden_states.dtype)
            w2_scale = None
        elif ocp_mx_scheme.startswith("w_mxfp6_e3m2"):
            w1 = dequant_mxfp6(
                w1, w1_scale, quant_dtype="fp6_e3m2", float_dtype=hidden_states.dtype
            )
            w1_scale = None
            w2 = dequant_mxfp6(
                w2, w2_scale, quant_dtype="fp6_e3m2", float_dtype=hidden_states.dtype
            )
            w2_scale = None
        elif ocp_mx_scheme.startswith("w_mxfp6_e2m3"):
            w1 = dequant_mxfp6(
                w1, w1_scale, quant_dtype="fp6_e2m3", float_dtype=hidden_states.dtype
            )
            w1_scale = None
            w2 = dequant_mxfp6(
                w2, w2_scale, quant_dtype="fp6_e2m3", float_dtype=hidden_states.dtype
            )
            w2_scale = None
        else:
            raise NotImplementedError(f"Unsupported ocp_mx_scheme={ocp_mx_scheme}")

    # Dequant INT8/INT4 weights (Triton can't do mixed-dtype dot)
    if use_int8_w8a16 or use_int4_w4a16:
        w1 = w1.to(hidden_states.dtype) * w1_scale.unsqueeze(-1).to(hidden_states.dtype)
        w1_scale = None
        w2 = w2.to(hidden_states.dtype) * w2_scale.unsqueeze(-1).to(hidden_states.dtype)
        w2_scale = None
        use_int8_w8a16 = False
        use_int4_w4a16 = False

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
            config = get_config_func(tokens_in_chunk)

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
        # For small tokens (< 32), always use naive assignment to skip alignment overhead
        use_naive_small = tokens_in_chunk < 32
        naive_block_assignment = use_naive_small or (
            expert_map is None
            and tokens_in_chunk * top_k_num * SPARSITY_FACTOR <= global_num_experts
            and not (
                (use_int8_w8a16 or use_int4_w4a16)
                and block_shape is not None
                and block_shape[1] > 0
            )
        )

        # FIXME(ascend): the naive path makes fused_moe_kernel emit select-based
        # offs_token/masks that crash triton-ascend's DiscreteMaskAccessConversion
        # pass (MLIRCompilationError: PassManager::run failed). Force the
        # moe_align_block_size path until the compiler issue is resolved.
        naive_block_assignment = False

        if not naive_block_assignment:
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                curr_topk_ids,
                config["BLOCK_SIZE_M"],
                global_num_experts,
                expert_map,
                SUPPORT_ATOMIC_MASK=False,
            )
        else:
            max_num_tokens_padded = topk_ids.numel() * config["BLOCK_SIZE_M"]
            expert_ids = curr_topk_ids.view(-1)
            num_tokens_post_padded = torch.empty(
                (1), dtype=torch.int32, device=topk_ids.device
            )
            num_tokens_post_padded.fill_(max_num_tokens_padded)
            sorted_token_ids = None

        dispatch_fused_moe_kernel(
            qcurr_hidden_states,
            w1,
            intermediate_cache1,
            a1q_scale,
            w1_scale,
            w1_zp,
            curr_topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            apply_router_weight_on_input,
            top_k_num,
            config,
            compute_type=compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            block_shape=block_shape,
            B_bias=w1_bias,
        )

        apply_moe_activation(
            activation_enum, intermediate_cache2, intermediate_cache1.view(-1, N)
        )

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

        dispatch_fused_moe_kernel(
            qintermediate_cache2,
            w2,
            intermediate_cache3,
            a2q_scale,
            w2_scale,
            w2_zp,
            curr_topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            not apply_router_weight_on_input,
            1,
            config,
            compute_type=compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            block_shape=block_shape,
            B_bias=w2_bias,
        )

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
