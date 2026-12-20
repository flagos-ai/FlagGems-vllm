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
import os
import weakref
from enum import Enum
from typing import Any, Optional

import flag_gems
import torch
import triton
import triton.language as tl
import yaml

from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size
from flaggems_vllm.runtime import device, torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops.moe_sum import moe_sum
from flaggems_vllm.utils import pointwise_dynamic

logger = logging.getLogger(__name__)

# OCP MX quantization helpers (requires amd-quark)

OCP_MX_BLOCK_SIZE = 32
# H100/Qwen-style MoE tuning thresholds. GEMM tile changes become reliably
# positive from 4096 tokens; direct_sum is kept separate because it is a
# reduction-layout decision even though it currently shares the same cutoff.
MOE_GEMM_TUNING_MIN_TOKENS = 4096
MOE_DIRECT_SUM_MIN_TOKENS = 4096
_HALF_GEMM_TILE_M = 128
_HALF_GEMM_TILE_K = 64
_HALF_GEMM2_TILE_N = 256

# Reusable intermediate buffers (pooled per dtype/device, numel only grows).
# Ported from the nopad path (2026-08-13 engineering optimisation): the
# generic implementation allocates cache13 + cache2 every call (~804MB for
# M=16384/I=512), which dominates host time on large-M shapes. Buffers are
# fully written (or only valid rows read), so reuse needs no clearing.
_CACHE13: dict = {}
_CACHE2: dict = {}


def _get_cached_buffer(cache: dict, min_numel: int, device, dtype) -> torch.Tensor:
    key = (str(device), str(dtype))
    buf = cache.get(key)
    if buf is None or buf.numel() < min_numel:
        buf = torch.empty(min_numel, device=device, dtype=dtype)
        cache[key] = buf
    return buf


_PLAIN_HALF_CONFIG_DTYPES = ("fp16", "bf16")


def _validate_fp8_inputs(x, w1, w2, weights, ids, s1, s2, block_shape, per_channel):
    if (
        x.ndim != 2
        or w1.ndim != 3
        or w2.ndim != 3
        or ids.ndim != 2
        or ids.shape != weights.shape
        or ids.size(0) != x.size(0)
        or ids.size(1) == 0
        or w1.size(1) % 2
        or w1.size(2) != x.size(1)
        or w2.shape != (w1.size(0), x.size(1), w1.size(1) // 2)
        or w1.dtype != torch.float8_e4m3fn
        or w2.dtype != w1.dtype
        or ids.dtype not in (torch.int32, torch.int64)
        or weights.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not all(t.is_contiguous() for t in (x, ids, weights))
        or w1.stride(-1) != 1
        or w2.stride(-1) != 1
        or s1 is None
        or s2 is None
        or any(t.device != x.device for t in (w1, w2, weights, ids, s1, s2))
    ):
        raise NotImplementedError(
            "MUSA FP8 requires compatible projections and dense input/routing"
        )
    for w, scale in ((w1, s1), (w2, s2)):
        e, n, k = w.shape
        if block_shape is not None:
            if len(block_shape) != 2 or min(block_shape) <= 0 or per_channel:
                raise NotImplementedError("Invalid MUSA FP8 quantization groups")
            bn, bk = block_shape
            if k % bk or scale.shape != (e, triton.cdiv(n, bn), k // bk):
                raise NotImplementedError("Expected [expert, N-group, K-group] scales")
        elif per_channel or scale.numel() != e or not scale.is_contiguous():
            raise NotImplementedError("Expected one contiguous FP8 scale per expert")


def _can_use_nopad_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    activation: str,
    apply_router_weight_on_input: bool,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    w1_bias: Optional[torch.Tensor],
    w2_bias: Optional[torch.Tensor],
    expert_map: Optional[torch.Tensor],
) -> bool:
    """Route bf16 large-M Qwen3.6-35B (I=128) MoE to the nopad kernel.

    MTT S5000 tuning (2026-08-13/14): M>=8192 + half + I<=512 + silu is the
    production real-world large-M shape; nopad (independent scheduler, no
    sentinel rows) is ~2x faster than the padded path and stable across
    runs. Falls back to the padded kernel for everything else.
    """
    return (
        hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.size(0) >= 8192
        and w1.size(1) <= 1024  # 2 * I, I <= 512 (Qwen3.6 生产系——已验证范围)
        and activation == "silu"
        and not apply_router_weight_on_input
        and not use_fp8_w8a8
        and not use_int8_w8a8
        and not use_int8_w8a16
        and not use_int4_w4a16
        and w1_bias is None
        and w2_bias is None
        and expert_map is None
    )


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
    """Return the normalised device name (spaces replaced by underscores).

    Matches the naming convention used by vLLM for its per-device config files.
    H800 falls back to H100_80GB_HBM3 (same SM 9.0 architecture).
    """
    try:
        name = torch_device_fn.get_device_name().replace(" ", "_")
    except AttributeError:
        name = device.name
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
        logger.info("Device %s not in config table, falling back to %s", name, fallback)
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
        logger.debug(
            "No embedded MoE configs for device %s. Will use default config.",
            device_name,
        )
        return None

    _block_n = block_n if block_n else 0
    _block_k = block_k if block_k else 0
    key = f"{E},{N},{dtype},{_block_n},{_block_k}"
    configs = device_table.get(key)
    if configs is not None:
        logger.debug(
            "Using embedded MoE config for device=%s, key=%s", device_name, key
        )
        return configs
    logger.debug(
        "No embedded MoE config for device=%s, key=%s. Will use default config.",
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
    E: int,
    block_shape: list[int] | None = None,
    gemm_stage: str = "gemm1",
    enable_gemm_fast_path: bool = False,
    return_is_embedded: bool = False,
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
        )
        is_embedded = False
    if return_is_embedded:
        return config, is_embedded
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
    gemm_stage: str = "gemm1",
    enable_gemm_fast_path: bool = False,
) -> dict[str, Any]:
    """MUSA-tuned default config for the fused MoE kernel (MTT S5000).

    Dedicated copy (T2): replaces the NVIDIA-aligned vLLM v0.17 heuristics
    with the MTT S5000 tuned tables below. Table configs are MUSA-safe
    (BN<=128, BN*BK<=8192 for plain half; the MUSA Triton backend has no
    smem overflow check and silently goes OOB otherwise); any shape that
    misses the tables falls back to a conservative single-stage config.
    Gemm fast paths (PAIR_GATE_UP_DOT / BLOCK_SIZE_N=256) are never used.
    """
    if dtype in _PLAIN_HALF_CONFIG_DTYPES and block_shape is None:
        # Qwen3.6 table only keys (256, 8); on miss fall back to the main
        # table (Mixtral/DeepSeek etc.) instead of the generic heuristic,
        # which can emit configs that crash on MUSA (e.g. BM64/BN128/BK128/NS2).
        tables = (
            (_MTHREADS_TUNED_CONFIGS_QWEN36, _MTHREADS_TUNED_CONFIGS)
            if N <= 512
            else (_MTHREADS_TUNED_CONFIGS,)
        )
        for table in tables:
            for m_max, cfg in table.get((E, topk), ()):
                if M <= m_max:
                    return dict(cfg)
    if dtype == "fp8_w8a8" and block_shape is None:
        for m_max, cfg in _MTHREADS_TUNED_CONFIGS_FP8.get((E, topk), ()):
            if M <= m_max:
                return dict(cfg)
    if dtype == "fp8_w8a8" and block_shape == [128, 128]:
        for m_max, cfg in _MTHREADS_TUNED_CONFIGS_FP8_BLOCKWISE.get((E, topk), ()):
            if M <= m_max:
                return dict(cfg)
    # Non-target shapes: conservative MUSA-safe config instead of the generic
    # (NVIDIA-derived) heuristic, which can emit configs that crash on MUSA
    # (e.g. BM64/BN128/BK128/NS2 -- see notes/2026-08-14_musa_compat_patch_T2.md).
    return {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 1,
    }


# Target model shape families: (w1.shape, w2.shape, topk).
#   Qwen3-235B-A22B TP shards   : E=256, topk=8
#   Qwen3-Max style             : E=512, topk=10
#   DeepSeek-V3 TP8             : E=256, topk=8, hidden=7168
_TARGET_SHAPES = (
    # Qwen3 family
    ((256, 1024, 2048), (256, 2048, 512), 8),
    ((256, 256, 2048), (256, 2048, 128), 8),
    ((512, 2048, 4096), (512, 4096, 1024), 10),
    # DeepSeek-V3 TP8
    ((256, 4096, 7168), (256, 7168, 2048), 8),
)

# MTT S5000 config sweep results (2026-08-04, 2026-08-05): (E, topk) -> (M threshold, config).
# 2026-08-05: small-M (M<=16) configs added — BM16/BN64/BK32 single-stage wins for
# sparse token-expert mapping (small-M tile padding dominates otherwise).
# 16/128/64 single-stage tiles win for high-expert-count MoE (E=256/512);
# E=8 (Mixtral-like) prefers BM=32 for small M and BM=64 beyond that.
_MTHREADS_TUNED_CONFIGS = {
    (8, 2): (
        (
            1,
            {
                "BLOCK_SIZE_M": 32,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
                "SWAP_AB": True,
            },
        ),
        (
            16,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
        (
            128,
            {
                "BLOCK_SIZE_M": 32,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
        (
            float("inf"),
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 8,
                "num_stages": 1,
            },
        ),
    ),
    (256, 8): (
        (
            1,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
                "SWAP_AB": True,
            },
        ),
        (
            16,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
        (
            128,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
        # M>128: GEMM2 (N>512, main table) must keep BLOCK_SIZE_M aligned with
        # the GEMM1 Qwen3.6 table (BM64) — moe_align_block_size uses
        # base_config["BLOCK_SIZE_M"], so GEMM2 BM < GEMM1 BM makes the GEMM2
        # grid (cdiv(EM, BM2)) outrun expert_ids (padded by BM1) -> OOB IMA.
        (
            float("inf"),
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8,
                "num_warps": 8,
                "num_stages": 1,
            },
        ),
    ),
    (512, 10): (
        (
            float("inf"),
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
    ),
}

# FP8 W8A8 (per-tensor) tuned configs, MTT S5000 (2026-08-06 sweep):
# fp8 prefers BN=64/BK=64 (vs BK=32 for plain half); small-M only — larger M
# keeps the generic (MUSA-safe) config.
_MTHREADS_TUNED_CONFIGS_FP8 = {
    (8, 2): (
        (
            16,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
        (
            64,
            {
                "BLOCK_SIZE_M": 32,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 2,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
    ),
    (256, 8): (
        (
            16,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
        (
            128,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
        # M>128 (Qwen3.6/DeepSeek fp8 large-M): BM64/BN128/BK64 — 2026-08-07 scan,
        # M=16384 I=128 9.2->7.4ms (-20%), I=512 30.1->18.5ms (-39%). GEMM1/GEMM2
        # share this entry: BLOCK_SIZE_M must stay aligned with align BS(64).
        (
            float("inf"),
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "num_warps": 8,
                "num_stages": 1,
            },
        ),
    ),
}

# FP8 W8A8 blockwise (128x128 blocks) tuned configs, MTT S5000 (2026-08-06 sweep).
# BN/BK are fixed by the block shape; E=256 prefers BM16/NW8, E=8 prefers BM8/NW4.
# Qwen3.6-35B-A3B tuned configs (E=256, H=2048, I=128/512, topk=8), MTT S5000
# (2026-08-06 sweep): the small hidden/intermediate dims prefer BK=32 beyond
# small M (vs BK=64 for DeepSeek's I=2048); selected by N(=I) <= 512.
_MTHREADS_TUNED_CONFIGS_QWEN36 = {
    (256, 8): (
        (
            1,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
                "SWAP_AB": True,
            },
        ),
        (
            16,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
        (
            128,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
        (
            float("inf"),
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8,
                "num_warps": 8,
                "num_stages": 1,
            },
        ),
    ),
}

_MTHREADS_TUNED_CONFIGS_FP8_BLOCKWISE = {
    (8, 2): (
        (
            float("inf"),
            {
                "BLOCK_SIZE_M": 8,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 2,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
    ),
    # S5000 blockwise-fp8 (2026-12-03): the old 16x128x128 single-stage tile
    # was tuned for tiny M and collapses at Qwen/DeepSeek prefill sizes
    # (M=4435 I=512: 18.3 ms). 64x64x64 with 8 warps / 2 stages is 2-4x
    # faster from M=64 up and neutral at M<=16.
    (256, 8): (
        (
            float("inf"),
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "num_warps": 8,
                "num_stages": 2,
            },
        ),
    ),
    (512, 10): (
        (
            float("inf"),
            {
                "BLOCK_SIZE_M": 8,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            },
        ),
    ),
}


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
    elif activation == MoEActivation.GELU:
        N = output.size(-1)
        gate, up = input[:, :N], input[:, N:]
        output.copy_(flag_gems.gelu(gate, approximate="none") * up)
    elif activation == MoEActivation.SWIGLUSTEP:
        N = output.size(-1)
        gate, up = input[:, :N], input[:, N:]
        output.copy_(flag_gems.sigmoid(gate) * up)
    elif activation == MoEActivation.RELU2:
        N = output.size(-1)
        gate, up = input[:, :N], input[:, N:]
        output.copy_(flag_gems.relu(gate).square() * up)

    elif activation == MoEActivation.SILU_NO_MUL:
        output.copy_(flag_gems.silu(input))
    elif activation == MoEActivation.GELU_NO_MUL:
        output.copy_(flag_gems.gelu(input, approximate="none"))
    elif activation == MoEActivation.RELU2_NO_MUL:
        output.copy_(flag_gems.square(flag_gems.relu(input)))
    else:
        raise ValueError(f"Unsupported FusedMoe activation: {activation}")

    return output


@triton.jit
def _fp8_tensor_amax_kernel(x, peaks, n, BLOCK: tl.constexpr):
    peak = tl.zeros((BLOCK,), tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        offsets = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(x + offsets, mask=offsets < n, other=0.0).to(tl.float32)
        peak = tl.maximum(peak, tl.abs(values))
    tl.store(peaks + tl.program_id(0), tl.max(peak, axis=0))


@triton.jit
def _fp8_tensor_scale_kernel(peaks, scale, count, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    local = tl.load(peaks + index, mask=index < count, other=0.0)
    tl.store(scale, tl.maximum(tl.max(local, axis=0), 1e-10) / 448.0)


@triton.jit
def _fp8_tensor_quant_kernel(x, scale, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + offsets, mask=offsets < n, other=0.0).to(tl.float32)
    normalized = values / tl.load(scale).to(tl.float32)
    q = tl.minimum(448.0, tl.maximum(-448.0, normalized))
    tl.store(out + offsets, q.to(tl.float8e4nv), mask=offsets < n)


def _fp8_quantize(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    per_act_token: bool,
    block_shape: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One activation scale per tensor (or one per token/K-group)."""
    if per_act_token or not A.is_contiguous() or A.ndim != 2:
        raise NotImplementedError("MUSA FP8 expects dense, two-dimensional activations")
    if block_shape is not None:
        from flaggems_vllm.ops.per_token_group_quant_fp8 import (
            per_token_group_quant_fp8,
        )

        return per_token_group_quant_fp8(
            A,
            group_size=block_shape[1],
            eps=1e-10,
            dtype=torch.float8_e4m3fn,
            column_major_scales=False,
            scale_ue8m0=False,
        )
    n = A.numel()
    block = 1024
    grid = triton.cdiv(n, block)
    if A_scale is None:
        count = max(1, min(grid, 1024))
        peaks = torch.empty((count,), device=A.device, dtype=torch.float32)
        A_scale = torch.empty((1,), device=A.device, dtype=torch.float32)
        _fp8_tensor_amax_kernel[(count,)](A, peaks, n, BLOCK=block)
        _fp8_tensor_scale_kernel[(1,)](
            peaks, A_scale, count, BLOCK=triton.next_power_of_2(count)
        )
    elif A_scale.numel() != 1 or A_scale.device != A.device:
        raise NotImplementedError(
            "Expected a scalar FP8 activation scale on the input device"
        )
    out = torch.empty_like(A, dtype=torch.float8_e4m3fn)
    if n:
        _fp8_tensor_quant_kernel[(grid,)](A, A_scale, out, n, BLOCK=block)
    return out, A_scale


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
    SWAP_AB: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    PAIR_GATE_UP_DOT: tl.constexpr,
    DIRECT_SUM: tl.constexpr,
    OUT_TOP_K: tl.constexpr,
    FUSE_SILU: tl.constexpr,
):
    """Fused MoE kernel: token × expert GEMM with quantization support and optional SiLU fusion."""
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
    offs_token = offs_token.to(tl.int64)  # prevent int32 overflow

    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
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

        offs_pair = tl.arange(0, BLOCK_SIZE_N * 2).to(tl.int64)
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
                    if BLOCK_SIZE_N <= group_n:
                        combined = a_scale[:, None] * b_scale_val
                    else:
                        combined = a_scale[:, None] * b_scale_val[None, :]
                    acc_gate += tl.dot(a, b_gate) * combined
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
                    if BLOCK_SIZE_N <= group_n:
                        combined = a_scale[:, None] * b_scale_val
                    else:
                        combined = a_scale[:, None] * b_scale_val[None, :]
                    acc_up += tl.dot(a, b_up) * combined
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
        if SWAP_AB:
            accumulator_nm = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)

        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Eliminate masking overhead when K is perfectly aligned with BLOCK_SIZE_K.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b = tl.load(b_ptrs)
            else:
                k_remaining = K - k * BLOCK_SIZE_K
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
                    if SWAP_AB:
                        b_scale_val = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
                        if BLOCK_SIZE_N <= group_n:
                            combined = b_scale_val * a_scale[None, :]
                        else:
                            combined = b_scale_val[:, None] * a_scale[None, :]
                        accumulator_nm += tl.dot(tl.trans(b), tl.trans(a)) * combined
                    else:
                        b_scale_val = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
                        if BLOCK_SIZE_N <= group_n:
                            combined = a_scale[:, None] * b_scale_val
                        else:
                            combined = a_scale[:, None] * b_scale_val[None, :]
                        accumulator += tl.dot(a, b) * combined
                else:
                    if use_fp8_w8a8:
                        if SWAP_AB:
                            accumulator_nm = tl.dot(
                                tl.trans(b), tl.trans(a), acc=accumulator_nm
                            )
                        else:
                            accumulator = tl.dot(a, b, acc=accumulator)
                    else:
                        if SWAP_AB:
                            accumulator_nm += tl.dot(tl.trans(b), tl.trans(a))
                        else:
                            accumulator += tl.dot(a, b)
            else:
                if SWAP_AB:
                    accumulator_nm += tl.dot(tl.trans(b), tl.trans(a))
                else:
                    accumulator += tl.dot(a, b)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        if SWAP_AB:
            accumulator = tl.trans(accumulator_nm)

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

    #  FUSE_SILU means B.size(1) contains both Gate and Up. N is halved.
    actual_N = B.size(1) // 2 if FUSE_SILU else B.size(1)
    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(actual_N, META["BLOCK_SIZE_N"]),
    )
    HAS_BIAS = B_bias is not None

    config = config.copy()
    config["SPLIT_K"] = 1
    BLOCK_SIZE_K = config.pop("BLOCK_SIZE_K")
    if block_shape is not None:
        BLOCK_SIZE_K = min(BLOCK_SIZE_K, min(block_shape[0], block_shape[1]))

    swap_AB = config.pop("SWAP_AB", False)
    pair_gate_up_dot = config.pop("PAIR_GATE_UP_DOT", False)
    # Force disable SWAP_AB in fusion mode
    if FUSE_SILU:
        swap_AB = False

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
        SWAP_AB=swap_AB,
        K_DIVISIBLE_BY_BLOCK_K=(B.size(2) % BLOCK_SIZE_K == 0),
        N_DIVISIBLE_BY_BLOCK_N=(actual_N % config["BLOCK_SIZE_N"] == 0),
        PAIR_GATE_UP_DOT=pair_gate_up_dot,
        DIRECT_SUM=direct_sum,
        OUT_TOP_K=out_top_k,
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
    if use_fp8_w8a8:
        _validate_fp8_inputs(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
            block_shape,
            per_channel_quant,
        )
        if any(
            (use_int8_w8a8, use_int4_w4a16, use_int8_w8a16, ocp_mx_scheme is not None)
        ):
            raise NotImplementedError("Conflicting MUSA quantization modes")
    if (
        hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.size(0) >= 4096
        and w1.size(1) >= 512
        and w1.size(1) % 128 == 0
        and hidden_states.size(1) % 64 == 0
        and w2.size(2) % 64 == 0
        and activation == "silu"
        and not apply_router_weight_on_input
        and not use_fp8_w8a8
        and not use_int8_w8a8
        and not use_int8_w8a16
        and not use_int4_w4a16
        and ocp_mx_scheme is None
        and w1_bias is None
        and w2_bias is None
        and expert_map is None
    ):
        return _dense_fused_moe(hidden_states, w1, w2, topk_weights, topk_ids)

    if (
        use_fp8_w8a8
        and block_shape is not None
        and list(block_shape) == [128, 128]
        and hidden_states.dtype == torch.bfloat16
        and activation == "silu"
        and not apply_router_weight_on_input
        and w1_bias is None
        and w2_bias is None
        and expert_map is None
        and w1_scale is not None
        and w2_scale is not None
        and _HAS_TLE
        and w1.dtype == torch.float8_e4m3fn
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1_scale.dtype == w2_scale.dtype == torch.float32
        and w1_scale.is_contiguous()
        and w2_scale.is_contiguous()
        and _FP8_BN == 128
        and _FP8_TK == 128
        and _FP8_BM in (64, 128)
        and not _stream_is_capturing()
        and hidden_states.size(0) >= _FP8_M_MIN
        and w1.size(1) % 128 == 0
        and w1.size(2) % 128 == 0
        and w2.size(1) % 128 == 0
        and w2.size(2) % 128 == 0
    ):
        return _dense_fused_moe_fp8(
            hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
        )

    # Blockwise-fp8 large-M intentionally stays on the padded kernel: after
    # the 2026-12-03 blockwise tile retune it is faster than the nopad kernel
    # on Qwen/DeepSeek prefill shapes (M=16384 I=512: 12.5 vs 20.4 ms,
    # I=128: 5.3 vs 7.7 ms).
    if (
        _can_use_nopad_moe(
            hidden_states,
            w1,
            w2,
            activation,
            apply_router_weight_on_input,
            use_fp8_w8a8,
            use_int8_w8a8,
            use_int8_w8a16,
            use_int4_w4a16,
            w1_bias,
            w2_bias,
            expert_map,
        )
        and not _stream_is_capturing()
    ):
        return nopad_fused_moe(hidden_states, w1, w2, topk_weights, topk_ids)

    logger.debug("GEMS FUSED MOE")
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
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        dtype=hidden_states.dtype,
    )
    is_plain_half_config = config_dtype in _PLAIN_HALF_CONFIG_DTYPES
    is_fp8_blockwise = config_dtype == "fp8_w8a8" and block_shape is not None

    quant_dtype = _get_config_quant_dtype(
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        ocp_mx_scheme=ocp_mx_scheme,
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
    )

    base_config, is_embedded_config = get_moe_config(M)

    # cache1 and cache3 share memory (non-overlapping lifetime)
    cache13 = _get_cached_buffer(
        _CACHE13,
        M * top_k_num * max(N, K),
        hidden_states.device,
        hidden_states.dtype,
    )
    intermediate_cache1 = cache13[: M * top_k_num * N].view(M, top_k_num, N)
    intermediate_cache3 = cache13[: M * top_k_num * K].view(M, top_k_num, K)

    # cache2 needs separate memory (concurrent with cache1)
    activation_out_dim = MoEActivation.adjust_N_for_activation(N, activation_enum)
    intermediate_cache2 = _get_cached_buffer(
        _CACHE2,
        M * top_k_num * activation_out_dim,
        hidden_states.device,
        hidden_states.dtype,
    )[: M * top_k_num * activation_out_dim].view(M * top_k_num, activation_out_dim)

    if hidden_states.dtype == torch.bfloat16:
        compute_type = tl.bfloat16
    elif hidden_states.dtype == torch.float16:
        compute_type = tl.float16
    elif hidden_states.dtype == torch.float32:
        compute_type = tl.float32
    else:
        raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

    out_hidden_states = torch.empty_like(hidden_states)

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

    # bf16 atomics are not available on every MUSA Triton build.
    direct_sum_supported = (
        is_plain_half_config or is_fp8_blockwise
    ) and hidden_states.dtype != torch.bfloat16

    # Check if we can safely fuse the activation with the first GEMM pass
    can_use_fused_silu = (
        activation_enum in (MoEActivation.SILU, MoEActivation.SWIGLUOAI)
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

        if not naive_block_assignment:
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                curr_topk_ids,
                base_config["BLOCK_SIZE_M"],
                global_num_experts,
                expert_map,
                # ignore_invalid_experts=True,
            )
        else:
            max_num_tokens_padded = topk_ids.numel() * base_config["BLOCK_SIZE_M"]
            expert_ids = curr_topk_ids.view(-1)
            num_tokens_post_padded = torch.empty(
                (1), dtype=torch.int32, device=topk_ids.device
            )
            num_tokens_post_padded.fill_(max_num_tokens_padded)
            sorted_token_ids = None

        # 1. Extract a unified boolean flag for GEMM1 fusion and select config
        do_fuse_silu = can_use_fused_silu and not naive_block_assignment
        use_half_gemm_fast_paths = not is_embedded_config and is_plain_half_config

        gemm1_config = base_config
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


_HIST_BLOCK = 4096
_ASSIGN_BLOCK = 1024
_REDUCE_BLOCK = 512

_NOPAD_CFG = {
    "BLOCK_M": 64,
    "BLOCK_N": 128,
    "BLOCK_K": 32,
    "GROUP_M": 8,
    "num_warps": 8,
    "num_stages": 2,
}

# I>=256: one 128x128 GEMM over 2*I (single accumulator), then SiLU*up.
_NOPAD_SPLIT_CFG = {
    "BLOCK_M": 128,
    "BLOCK_N": 128,
    "BLOCK_K": 32,
    "GROUP_M": 8,
    "num_warps": 4,
    "num_stages": 3,
    "SPLIT_ACT": True,
}

# Blockwise-FP8 split path keeps the fused-SiLU GEMM1 (SPLIT_ACT is ignored
# when fp8_quant is set), and the shared 128x128 tile above is pathological
# for that kernel at Qwen I=512 large-M: 64x64 with 8 warps is ~5x faster.
_NOPAD_SPLIT_CFG_FP8 = {
    "BLOCK_M": 64,
    "BLOCK_N": 64,
    "BLOCK_K": 32,
    "GROUP_M": 8,
    "num_warps": 8,
    "num_stages": 2,
}


@triton.jit
def _histogram_kernel(
    topk_ids_ptr,
    counts_ptr,
    numel,
    NEXP: tl.constexpr,
    NBINS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    # One atomic per bin per program instead of one per element: the flat form
    # costs 4.4x more on MUSA (137 us -> 31 us at numel=131072).
    hist = tl.histogram(e, NBINS)
    tail = BLOCK - tl.sum(mask.to(tl.int32))
    bins = tl.arange(0, NBINS)
    hist = hist - tl.where(bins == 0, tail, 0)
    tl.atomic_add(counts_ptr + bins, hist, mask=bins < NEXP)


@triton.jit
def _exclusive_cumsum_kernel(
    counts_ptr, start_ptr, num_experts: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.arange(0, BLOCK)
    mask = offs < num_experts
    c = tl.load(counts_ptr + offs, mask=mask, other=0).to(tl.int32)
    s = tl.cumsum(c, axis=0) - c
    tl.store(start_ptr + offs, s, mask=mask)
    tl.store(start_ptr + num_experts, tl.sum(c, axis=0))


@triton.jit
def _assign_kernel(
    topk_ids_ptr,
    start_ptr,
    counters_ptr,
    sorted_ids_ptr,
    inv_perm_ptr,
    numel,
    topk: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    start = tl.load(start_ptr + e, mask=mask, other=0)
    local = tl.atomic_add(counters_ptr + e, 1, mask=mask)
    pos = start + local
    t = offs // topk
    j = offs % topk
    tl.store(sorted_ids_ptr + pos, t, mask=mask)
    tl.store(inv_perm_ptr + t * topk + j, pos, mask=mask)


@triton.jit
def _silu_mul_kernel(
    src_ptr,
    dst_ptr,
    total,
    n_inter: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    row = offs // n_inter
    col = offs % n_inter
    gate = tl.load(src_ptr + row * (2 * n_inter) + col, mask=mask, other=0.0).to(
        tl.float32
    )
    up = tl.load(
        src_ptr + row * (2 * n_inter) + n_inter + col, mask=mask, other=0.0
    ).to(tl.float32)
    y = gate * tl.sigmoid(gate) * up
    tl.store(dst_ptr + offs, y.to(dst_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _unpermute_kernel(
    src_ptr,
    out_ptr,
    inv_perm_ptr,
    weights_ptr,
    num_tokens,
    hidden,
    topk: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK + tl.arange(0, BLOCK)
    mask_h = offs_h < hidden
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in tl.static_range(topk):
        row = tl.load(inv_perm_ptr + pid_t * topk + j).to(tl.int64)
        w = tl.load(weights_ptr + pid_t * topk + j)
        vals = tl.load(src_ptr + row * hidden + offs_h, mask=mask_h, other=0)
        acc += vals.to(tl.float32) * w.to(tl.float32)
    tl.store(
        out_ptr + pid_t * hidden + offs_h,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_h,
    )


@triton.jit
def _nopad_fused_moe_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    start_ptr,
    counts_ptr,
    topk_weights_ptr,
    sorted_ids_ptr,
    a_scale_ptr,
    b_scale_ptr,
    stride_asm,
    stride_ask,
    stride_bse,
    stride_bsn,
    stride_bsk,
    M_sum,
    N,
    K,
    num_experts,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    GATHER: tl.constexpr,
    NUM_M_TILES: tl.constexpr,
    top_k: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    FP8_QUANT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """
    Nopad grouped fused MoE kernel (gemm1 with fused SiLU, or gemm2).
    Rows are contiguous per expert; each program handles one
    (expert, n_tile, m_tile) block. With GATHER, a-tiles are gathered from
    the pre-permute activations through ``sorted_ids`` inside the kernel;
    otherwise a is expert-contiguous.
    """
    n_out = N // 2 if FUSE_SILU else N
    num_n_tiles = tl.cdiv(n_out, BLOCK_N)
    pid = tl.program_id(0)
    expert = pid // (num_n_tiles * NUM_M_TILES)
    rem = pid % (num_n_tiles * NUM_M_TILES)
    n_tile = rem // NUM_M_TILES
    m_tile = rem % NUM_M_TILES

    cnt = tl.load(counts_ptr + expert)
    row_base = tl.load(start_ptr + expert)
    m_start = row_base + m_tile * BLOCK_M
    if m_start >= row_base + cnt:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    valid = (m_start + offs_m) < (row_base + cnt)
    if GATHER:
        token_ids = tl.load(sorted_ids_ptr + m_start + offs_m, mask=valid, other=0)
        a_ptrs = a_ptr + token_ids[:, None] * stride_am + offs_k[None, :] * stride_ak
    else:
        a_ptrs = (
            a_ptr
            + (m_start + offs_m)[:, None] * stride_am
            + offs_k[None, :] * stride_ak
        )

    b_ptrs = (
        b_ptr
        + expert.to(tl.int64) * stride_be
        + offs_k[:, None] * stride_bk
        + offs_n[None, :] * stride_bn
    )
    b_ptrs_up = b_ptrs + n_out * stride_bn

    b_mask = offs_n[None, :] < n_out
    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if FP8_QUANT:
        # Blockwise fp8: A and B are fp8; the per-group scales are applied
        # per K-step in fp32 (fp8 dot with fused acc cannot fold the scales).
        # With GATHER the a_scale is indexed by token (scattered within the
        # expert's small row window); otherwise it is row-contiguous.
        if GATHER:
            scale_rows = token_ids
        else:
            scale_rows = m_start + offs_m
        b_scale_base = (
            b_scale_ptr + expert * stride_bse + offs_n[None, :] // 128 * stride_bsn
        )
        if FUSE_SILU:
            b_scale_up_base = (
                b_scale_ptr
                + expert * stride_bse
                + (offs_n[None, :] + n_out) // 128 * stride_bsn
            )
        a_scale_base = a_scale_ptr + scale_rows[:, None] * stride_asm
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
            b_gate = tl.load(b_ptrs, mask=b_mask, other=0.0)
            offs_ks = (k * BLOCK_K) // 128
            a_scale = tl.load(
                a_scale_base + offs_ks * stride_ask, mask=valid[:, None], other=0.0
            )
            b_scale = tl.load(b_scale_base + offs_ks * stride_bsk)
            combined = a_scale * b_scale
            acc_gate += tl.dot(a, b_gate) * combined
            if FUSE_SILU:
                b_up = tl.load(b_ptrs_up, mask=b_mask, other=0.0)
                b_scale_up = tl.load(b_scale_up_base + offs_ks * stride_bsk)
                acc_up += tl.dot(a, b_up) * (a_scale * b_scale_up)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
            b_ptrs_up += BLOCK_K * stride_bk
        if FUSE_SILU:
            acc_gate = acc_gate * tl.sigmoid(acc_gate) * acc_up
    else:
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
            b_gate = tl.load(b_ptrs, mask=b_mask, other=0.0)
            acc_gate = tl.dot(a, b_gate, acc_gate)
            if FUSE_SILU:
                b_up = tl.load(b_ptrs_up, mask=b_mask, other=0.0)
                acc_up = tl.dot(a, b_up, acc_up)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
            b_ptrs_up += BLOCK_K * stride_bk
        if FUSE_SILU:
            acc_gate = acc_gate * tl.sigmoid(acc_gate) * acc_up

    c_ptrs = (
        c_ptr + (m_start + offs_m)[:, None] * stride_cm + offs_n[None, :] * stride_cn
    )
    tl.store(
        c_ptrs,
        acc_gate.to(c_ptr.dtype.element_ty),
        mask=valid[:, None] & (offs_n[None, :] < n_out),
    )


_W1T_CACHE = {}
_W2T_CACHE = {}
_META_CACHE = {}
_DATA_CACHE = {}


def _prune_dead_entries(cache):
    """Drop cached transposes whose owner weight has already been released."""
    for key, entry in list(cache.items()):
        if entry[0]() is None:
            del cache[key]


def _release_transposes_under_pressure():
    """Drop cached weight transposes when the device is short on memory.

    A caller can hold the weights of two MoE implementations at once (the
    benchmark measures ours and the vendor entry on the same inputs). Keeping a
    private transposed copy of every slab then leaves no room for the second
    implementation on the widest shard, so give the cache up when the device is
    close to full. Recomputation only costs one copy per call.
    """
    try:
        free, total = torch.musa.mem_get_info()
    except Exception:  # pragma: no cover - non-MUSA builds
        return
    # Keep the cache only while the device could still hold a second copy of
    # the largest slab, which is what a caller comparing implementations, or
    # a pipeline holding two weight sets, actually needs.
    held = max(
        [
            t.numel() * t.element_size()
            for cache in (_W1T_CACHE, _W2T_CACHE, _DENSE_TW_DENSE_CACHE)
            for _, t in cache.values()
        ]
        or [0]
    )
    if held == 0 or free >= 2 * held:
        return
    _W1T_CACHE.clear()
    _W2T_CACHE.clear()
    _DENSE_TW_DENSE_CACHE.clear()


def _evict_with_owner(owner, cache, key):
    """Release the cached copy as soon as the owner tensor is collected.

    A dead entry normally lingers until the next shape happens to call
    _prune_dead_entries, which is too late when a caller walks many shapes:
    the retained copy of the previous shape is what pushes the next one into
    OOM (285B: 26 GiB of transposes held after the weights are gone).
    """

    # Do not capture the cached tensor here: a finalizer keeps its arguments
    # alive until it runs, which would pin the copy even after the cache is
    # cleared. Dropping by key can at worst evict a fresh entry (a recompute),
    # never return a stale one, because every hit re-checks the owner.
    def _drop(cache=cache, key=key):
        cache.pop(key, None)

    weakref.finalize(owner, _drop)


def _transposed(w, cache):
    """Cache the k-major transpose (E, K, N) of a (E, N, K) weight."""
    key = (w.data_ptr(), w.shape, w.dtype)
    entry = cache.get(key)
    if entry is not None and entry[0]() is w:
        return entry[1]
    _prune_dead_entries(cache)
    experts, n, k = w.shape
    t = torch.empty((experts, k, n), dtype=w.dtype, device=w.device)
    # See _dense_transpose_weights: one multi-GiB permute().contiguous() copy
    # is unreliable on MUSA, bounded chunks are not.
    step = max(1, (1 << 30) // (n * k))
    for start in range(0, experts, step):
        t[start : start + step] = w[start : start + step].permute(0, 2, 1)
    cache[key] = (weakref.ref(w), t)
    _evict_with_owner(w, cache, key)
    return t


def _get_buffers(M, E, H, n_inter, topk, device, dtype, need_gate_up=False):
    """Reusable meta/data buffers (keyed by shape); only counts/counters cleared."""
    numel = M * topk
    key = (M, E, H, n_inter, topk, device, dtype)
    if key not in _META_CACHE:
        # One entry serves every layer in a step, so keep only the current
        # shape: a long shape sweep must not pile up working buffers.
        _META_CACHE.clear()
        _DATA_CACHE.clear()
        meta = torch.zeros(
            3 * E + 1 + 2 * numel + M * topk, dtype=torch.int32, device=device
        )
        _META_CACHE[key] = meta
        data_numel = (3 if need_gate_up else 1) * numel * n_inter + numel * H
        data = torch.empty(data_numel, dtype=dtype, device=device)
        _DATA_CACHE[key] = data
    else:
        meta = _META_CACHE[key]
        data = _DATA_CACHE[key]
        meta[: 3 * E + 1].zero_()
    counts = meta[:E]
    start = meta[E : 2 * E + 1]
    counters = meta[2 * E + 1 : 3 * E + 1]
    sorted_ids = meta[3 * E + 1 : 3 * E + 1 + numel]
    inv_perm = meta[3 * E + 1 + 2 * numel :].view(M, topk)
    gate = data[: numel * n_inter].view(numel, n_inter)
    cache3 = data[numel * n_inter : numel * n_inter + numel * H].view(numel, H)
    gate_up = None
    if need_gate_up:
        gate_up = data[
            numel * n_inter
            + numel * H : numel * n_inter
            + numel * H
            + 2 * numel * n_inter
        ].view(numel, 2 * n_inter)
    return (
        counts,
        start,
        counters,
        sorted_ids,
        inv_perm,
        gate,
        cache3,
        gate_up,
    )


# --- Dense grouped MoE path (inlined from fused_moe_dense.py) ---


@triton.jit
def _padded_offsets_kernel(
    counts_ptr,
    offsets_ptr,
    E: tl.constexpr,
    BM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A serial walk over E experts costs 38 us of pure latency; a block-wide
    # cumsum of the same values costs 4 us.
    offs = tl.arange(0, BLOCK)
    mask = offs < E
    c = tl.load(counts_ptr + offs, mask=mask, other=0)
    n = tl.cdiv(c, BM) * BM
    s = tl.cumsum(n, axis=0) - n
    tl.store(offsets_ptr + offs, s, mask=mask)
    tl.store(offsets_ptr + E, tl.sum(n, axis=0))


@triton.jit
def _fill_m_indices_kernel(
    offsets_ptr,
    counts_ptr,
    m_indices_ptr,
    E: tl.constexpr,
    BM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0)
    base = tl.load(offsets_ptr + e)
    c = tl.load(counts_ptr + e)
    n = tl.cdiv(c, BM) * BM
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(m_indices_ptr + base + offs, e, mask=mask)


@triton.jit
def _fill_neg_kernel(ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offs, -1, mask=offs < n)


@triton.jit
def _assign_padded_kernel(
    ids_ptr,
    offsets_ptr,
    counters_ptr,
    inv_perm_ptr,
    row_token_ptr,
    numel,
    topk: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    e = tl.load(ids_ptr + offs, mask=mask, other=0)
    base = tl.load(offsets_ptr + e, mask=mask, other=0)
    local = tl.atomic_add(counters_ptr + e, 1, mask=mask)
    pos = base + local
    token = offs // topk
    j = offs % topk
    tl.store(inv_perm_ptr + token * topk + j, pos, mask=mask)
    tl.store(row_token_ptr + pos, token, mask=mask)


@triton.jit
def _compact_padded_kernel(
    src_ptr,
    dst_ptr,
    row_token_ptr,
    total,
    hidden,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    row_mask = rows < total
    col_mask = cols < hidden
    token = tl.load(row_token_ptr + rows, mask=row_mask, other=-1)
    valid = (token >= 0) & row_mask
    x = tl.load(
        src_ptr + token[:, None] * hidden + cols[None, :],
        mask=valid[:, None] & col_mask[None, :],
        other=0.0,
    )
    tl.store(
        dst_ptr + rows[:, None] * hidden + cols[None, :],
        x,
        mask=row_mask[:, None] & col_mask[None, :],
    )


@triton.jit
def _compact_scatter_kernel(
    src_ptr,
    dst_ptr,
    inv_perm_ptr,
    hidden,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Row-centric compaction: the source row is read once and stored into the
    # TOPK padded rows its routing slots own. Reading each row once halves the
    # traffic of the gather form (which re-reads every row TOPK times from the
    # padded side); the padded rows that no token owns keep their zeros.
    token = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    x = tl.load(src_ptr + token * hidden + cols, mask=col_mask, other=0.0)
    for j in tl.static_range(TOPK):
        pos = tl.load(inv_perm_ptr + token * TOPK + j).to(tl.int64)
        tl.store(dst_ptr + pos * hidden + cols, x, mask=col_mask)


@triton.jit
def _grouped_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m_indices_ptr,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pm = pid // num_n
    pn = pid % num_n
    expert = tl.load(m_indices_ptr + pm * BM)

    offs_m = (pm * BM + tl.arange(0, BM)).to(tl.int64)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    # E*K*N easily passes 2**31 on wide shards (e.g. 256 experts x 7168 x
    # 4096), so the per-expert base must be 64-bit or the pointer wraps.
    expert_base = expert.to(tl.int64) * K * N
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + expert_base + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N
    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty))


# TLE primitives actually used by the MThreads BF16/FP8 dense grouped GEMMs.
_MTHREADS_TLE_FEATURES = (
    "gpu.alloc",
    "gpu.copy",
    "gpu.wgmma",
    "gpu.wgmma_wait",
    "gpu.warp_specialize",
    "pipe",
    "pipe.reader",
    "pipe.writer",
    "pipe.reader.wait",
    "pipe.reader.release",
    "pipe.writer.acquire",
    "pipe.writer.commit",
)

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TLE = bool(tle_api.is_tle_supported(_MTHREADS_TLE_FEATURES))
except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
    tle_api = None
    tle = None
    TensorDescriptor = None
    _HAS_TLE = False


@triton.jit
def _tle_gemm_producer(
    writer,
    A,
    B,
    pm,
    pn,
    expert,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    brow = expert * N + pn * BN
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        slot = writer.acquire(it)
        tle.gpu.copy(A, slot.a, (BM, TK), (pm * BM, it * TK))
        tle.gpu.copy(B, slot.b, (BN, TK), (brow, it * TK))
        writer.commit(it)


@triton.jit
def _tle_gemm_consumer(
    reader, C, pm, pn, N, K, BM: tl.constexpr, BN: tl.constexpr, TK: tl.constexpr
):
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        wait = reader.wait(it)
        partial = tle.gpu.wgmma(wait.slot.a, wait.slot.b, trans_b=True)
        partial = tle.gpu.wgmma_wait(0, partial)
        reader.release(it)
        acc += partial
    rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
    rn = pn * BN + tl.arange(0, BN)
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(C.dtype.element_ty))


@triton.jit
def _tle_grouped_gemm_kernel(
    A,
    B,
    C,
    mi_ptr,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pm = pid // num_n
    pn = pid % num_n
    expert = tl.load(mi_ptr + pm * BM)
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.bfloat16, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b = tle.gpu.alloc(
        (STAGES, BN, TK), tl.bfloat16, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(capacity=STAGES, scope="cta", name="moetle", a=a, b=b)
    tle.gpu.warp_specialize(
        [
            (_tle_gemm_consumer, (pipe.reader(), C, pm, pn, N, K, BM, BN, TK)),
            (
                _tle_gemm_producer,
                (pipe.writer(), A, B, pm, pn, expert, N, K, BM, BN, TK),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


def _tle_desc(t, block):
    # Built per call: caching by data_ptr would alias a recycled allocation of
    # a freed weight and silently compute with the wrong tensor.
    return TensorDescriptor.from_tensor(t, list(block))


def _tle_ready(w1, w2, total, H, n_inter):
    # FlagTree miscompiles multi-stage TLE pipes when the MUSA backend compiles
    # with TRITON_MUSA_ENABLE_LLC_OPT=1, which flaggems_vllm.ops.mhc sets
    # process-wide at import: the kernel then reports "MUSA error: out of
    # bound" after a few hundred launches. Export
    # TRITON_MUSA_ENABLE_LLC_OPT=0 until that is fixed upstream.
    if not _HAS_TLE:
        return False
    if not (w1.is_contiguous() and w2.is_contiguous()):
        return False
    if w1.dtype is not torch.bfloat16:
        return False
    if total % 128 or H % 128 or (2 * n_inter) % 128:
        return False
    # TME descriptors address the flattened [E * N, K] view; beyond 2**20 rows
    # the hardware descriptor no longer covers the tensor and the copy silently
    # reads the wrong rows (observed on the M=8192 / N=8192 shape).
    if w1.size(0) * (2 * n_inter) > (1 << 20) or w2.size(0) * H > (1 << 20):
        return False
    return True


def _tle_gemm(a_buf, w, out, m_indices, E, total, N, K, STAGES, BN=128, NUM_WARPS=4):
    b2 = w.view(E * N, K)
    A = _tle_desc(a_buf, (128, 64))
    B = _tle_desc(b2, (BN, 64))
    grid = ((total // 128) * triton.cdiv(N, BN),)
    _tle_grouped_gemm_kernel[grid](
        A,
        B,
        out,
        m_indices,
        N,
        K,
        BM=128,
        BN=BN,
        TK=64,
        STAGES=STAGES,
        num_warps=NUM_WARPS,
    )


# ---------------------------------------------------------------------------
# Blockwise-FP8 dense-grouped path: per-token quant + gather, TLE wgmma GEMMs.
# ---------------------------------------------------------------------------

_FP8_BM = int(os.environ.get("GEMS_FP8_DENSE_BM", "128"))
_FP8_BN = int(os.environ.get("GEMS_FP8_DENSE_BN", "128"))
_FP8_NW = int(os.environ.get("GEMS_FP8_DENSE_NW", "8"))
_FP8_ST1 = int(os.environ.get("GEMS_FP8_DENSE_ST1", "2"))
_FP8_ST2 = int(os.environ.get("GEMS_FP8_DENSE_ST2", "2"))
_FP8_PERSIST_TILES = int(os.environ.get("GEMS_FP8_DENSE_PERSIST", "576"))
_FP8_PERSIST_MIN = int(os.environ.get("GEMS_FP8_DENSE_PERSIST_MIN", "8192"))
# llc's -mtgpu-opt-level=1 is a large win on small/medium grids but trips an
# out-of-bounds codegen bug once the row count passes this threshold, so those
# launches fall back to opt-level=0 per kernel (0 disables the split).
_FP8_LLC_OPT0_MIN = int(os.environ.get("GEMS_FP8_DENSE_LLC_OPT0_MIN", "100000"))
# The dense path pads only the experts a token actually routes to, so it stays
# cheap at tiny M; the generic blockwise kernel it replaces was 8-190x slower
# on the low-M Mixtral shapes (M=4/16: 237 ms).  The gate is open by default;
# raise GEMS_FP8_DENSE_M to send small batches back to the generic kernel
# when comparing the two paths.
_FP8_M_MIN = int(os.environ.get("GEMS_FP8_DENSE_M", "1"))
_FP8_TWON = int(os.environ.get("GEMS_FP8_DENSE_TWON", "1"))
_FP8_TWON_PERSIST = int(os.environ.get("GEMS_FP8_DENSE_TWON_PERSIST", "1"))
_FP8_TWON_MAXN = int(os.environ.get("GEMS_FP8_DENSE_TWON_MAXN", "2048"))
_FP8_TWON_NW = int(os.environ.get("GEMS_FP8_DENSE_TWON_NW", "8"))
_FP8_LLC = int(os.environ.get("GEMS_FP8_DENSE_LLC", "1"))
_FP8_TK = int(os.environ.get("GEMS_FP8_DENSE_TK", "128"))
_FP8_TWON_PERSIST_NW = int(os.environ.get("GEMS_FP8_DENSE_TWON_PERSIST_NW", "8"))
_FP8_TWON_PERSIST_TILES = int(
    os.environ.get("GEMS_FP8_DENSE_TWON_PERSIST_TILES", "288")
)
_FP8_TWON_PERSIST_ST = int(os.environ.get("GEMS_FP8_DENSE_TWON_PERSIST_ST", "3"))
# Skip the redundant store mask when the launch guarantees divisibility. Measured
# +5.5% (gate_up) / +10.3% (down) on the isolated SPMC kernel.
_FP8_NOMASK = int(os.environ.get("GEMS_FP8_DENSE_NOMASK", "1"))
_FP8_NOMASK_C = tl.constexpr(bool(_FP8_NOMASK))
# Fold the padded m_indices fill into the routing assign pass: the assign
# kernel already computes pos, so the extra store is free and a launch goes away.
_FP8_MINDICES_FUSED = int(os.environ.get("GEMS_FP8_DENSE_MINDICES_FUSED", "1"))


@triton.jit
def _fp8_dense_quant_gather(
    src_ptr,
    dst_ptr,
    dsc_ptr,
    inv_ptr,
    H,
    TOPK: tl.constexpr,
    NG: tl.constexpr,
    BH: tl.constexpr,
    G: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    cols = pid_h * BH + tl.arange(0, BH)
    x = tl.load(src_ptr + token * H + cols, mask=cols < H, other=0.0).to(tl.float32)
    xg = tl.reshape(x, (G, 128))
    amax = tl.max(tl.abs(xg), axis=1)
    sc = tl.maximum(amax / 448.0, 1e-10)
    q = tl.reshape((xg / sc[:, None]).to(tl.float8e4nv), (BH,))
    for j in tl.static_range(TOPK):
        pos = tl.load(inv_ptr + token * TOPK + j).to(tl.int64)
        tl.store(dst_ptr + pos * H + cols, q, mask=cols < H)
        g = pid_h * G + tl.arange(0, G)
        tl.store(dsc_ptr + pos * NG + g, sc, mask=g < NG)


@triton.jit
def _fp8_dense_silu_quant(
    src_ptr,
    dst_ptr,
    dsc_ptr,
    I: tl.constexpr,
    NG: tl.constexpr,
    BH: tl.constexpr,
    G: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1)
    cols = pid_c * BH + tl.arange(0, BH)
    mask = cols < I
    gate = tl.load(src_ptr + row * (2 * I) + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(src_ptr + row * (2 * I) + I + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    y = gate * tl.sigmoid(gate) * up
    yg = tl.reshape(y, (G, 128))
    amax = tl.max(tl.abs(yg), axis=1)
    sc = tl.maximum(amax / 448.0, 1e-10)
    q = tl.reshape((yg / sc[:, None]).to(tl.float8e4nv), (BH,))
    tl.store(dst_ptr + row * I + cols, q, mask=mask)
    g = pid_c * G + tl.arange(0, G)
    tl.store(dsc_ptr + row * NG + g, sc, mask=g < NG)


@triton.jit
def _fp8_assign_kernel(
    ids_ptr,
    offsets_ptr,
    counters_ptr,
    m_indices_ptr,
    inv_perm_ptr,
    numel,
    topk: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    e = tl.load(ids_ptr + offs, mask=mask, other=0)
    base = tl.load(offsets_ptr + e, mask=mask, other=0)
    local = tl.atomic_add(counters_ptr + e, 1, mask=mask)
    token = offs // topk
    j = offs % topk
    tl.store(inv_perm_ptr + token * topk + j, base + local, mask=mask)
    tl.store(m_indices_ptr + base + local, e, mask=mask)


@triton.jit
def _fp8_gemm_prod_desc_persist(
    writer,
    A,
    B,
    MI,
    N,
    K,
    NUM_TILES,
    NUM_SMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    g_it = 0
    for tile in tl.range(pid, NUM_TILES, NUM_SMS):
        pm = tile // nn
        pn = tile % nn
        expert = tl.load(MI + pm * BM)
        brow = expert * N + pn * BN
        for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
            slot = writer.acquire(g_it)
            tle.gpu.copy(A, slot.a, (BM, TK), (pm * BM, it * TK))
            tle.gpu.copy(B, slot.b, (BN, TK), (brow, it * TK))
            writer.commit(g_it)
            g_it += 1


@triton.jit
def _fp8_gemm_prod_ptr(
    writer,
    A,
    B,
    MI,
    M,
    BR,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    pm = pid // nn
    pn = pid % nn
    expert = tl.load(MI + pm * BM)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rr = tl.arange(0, TK)
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        slot = writer.acquire(it)
        rk = it * TK + rr
        tle.gpu.copy(
            A + (pm * BM + rm).to(tl.int64)[:, None] * K + rk[None, :],
            slot.a,
            (BM, TK),
        )
        tle.gpu.copy(
            B + (expert.to(tl.int64) * N + pn * BN + rn)[:, None] * K + rk[None, :],
            slot.b,
            (BN, TK),
        )
        writer.commit(it)


@triton.jit
def _fp8_gemm_cons_persist(
    reader,
    As,
    Bs,
    C,
    MI,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    NUM_TILES,
    NUM_SMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    g_it = 0
    for tile in tl.range(pid, NUM_TILES, NUM_SMS):
        pm = tile // nn
        pn = tile % nn
        expert = tl.load(MI + pm * BM)
        acc = tl.zeros((BM, BN), tl.float32)
        for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
            wait = reader.wait(g_it)
            partial = tle.gpu.wgmma(wait.slot.a, wait.slot.b, trans_b=True)
            partial = tle.gpu.wgmma_wait(0, partial)
            reader.release(g_it)
            rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
            rn = pn * BN + tl.arange(0, BN)
            scale_it = it * TK // 128
            sa = tl.load(As + rm * SAK + scale_it)
            if BN == 128:
                # One 128-column tile shares a single B scale, so the tile
                # update folds into one explicit fma. The compiler does not
                # contract `acc += p * s` into fma on this backend (LLIR has no
                # contract flags), so ask for it directly.
                sb = tl.load(Bs + expert * BSE + scale_it * BSK + pn * BSN)
                acc = tl.extra.libdevice.fma(partial, (sa * sb)[:, None], acc)
            else:
                sb = tl.load(Bs + expert * BSE + scale_it * BSK + (rn // 128) * BSN)
                acc = tl.extra.libdevice.fma(partial, (sa[:, None] * sb[None, :]), acc)
            g_it += 1
        rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        rn = pn * BN + tl.arange(0, BN)
        tl.store(
            C + rm[:, None] * N + rn[None, :],
            acc.to(tl.bfloat16),
            mask=((rm[:, None] < M) & (rn[None, :] < N)) if not _FP8_NOMASK_C else None,
        )


@triton.jit
def _fp8_gemm_desc_persist_kernel(
    A,
    B,
    MI,
    As,
    Bs,
    C,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    NUM_TILES,
    NUM_SMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(capacity=STAGES, scope="cta", name="fp8moed", a=a, b=b)
    tle.gpu.warp_specialize(
        [
            (
                _fp8_gemm_cons_persist,
                (
                    pipe.reader(),
                    As,
                    Bs,
                    C,
                    MI,
                    M,
                    N,
                    K,
                    SAK,
                    BSN,
                    BSK,
                    BSE,
                    NUM_TILES,
                    NUM_SMS,
                    BM,
                    BN,
                    TK,
                ),
            ),
            (
                _fp8_gemm_prod_desc_persist,
                (pipe.writer(), A, B, MI, N, K, NUM_TILES, NUM_SMS, BM, BN, TK),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


@triton.jit
def _fp8_gemm_prod_desc(
    writer,
    A,
    B,
    MI,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    pm = pid // nn
    pn = pid % nn
    expert = tl.load(MI + pm * BM)
    brow = expert * N + pn * BN
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        slot = writer.acquire(it)
        tle.gpu.copy(A, slot.a, (BM, TK), (pm * BM, it * TK))
        tle.gpu.copy(B, slot.b, (BN, TK), (brow, it * TK))
        writer.commit(it)


@triton.jit
def _fp8_gemm_cons(
    reader,
    As,
    Bs,
    C,
    MI,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    pm = pid // nn
    pn = pid % nn
    expert = tl.load(MI + pm * BM)
    acc = tl.zeros((BM, BN), tl.float32)
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        wait = reader.wait(it)
        partial = tle.gpu.wgmma(wait.slot.a, wait.slot.b, trans_b=True)
        partial = tle.gpu.wgmma_wait(0, partial)
        reader.release(it)
        rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        rn = pn * BN + tl.arange(0, BN)
        scale_it = it * TK // 128
        sa = tl.load(As + rm * SAK + scale_it)
        if BN == 128:
            # One 128-column tile shares a single B scale, so the tile update
            # folds into one fused multiply-add instead of a broadcast product.
            sb = tl.load(Bs + expert * BSE + scale_it * BSK + pn * BSN)
            acc += partial * (sa * sb)[:, None]
        else:
            sb = tl.load(Bs + expert * BSE + scale_it * BSK + (rn // 128) * BSN)
            acc += partial * (sa[:, None] * sb[None, :])
    rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
    rn = pn * BN + tl.arange(0, BN)
    tl.store(
        C + rm[:, None] * N + rn[None, :],
        acc.to(tl.bfloat16),
        mask=((rm[:, None] < M) & (rn[None, :] < N)) if not _FP8_NOMASK_C else None,
    )


@triton.jit
def _fp8_gemm_desc_kernel(
    A,
    B,
    MI,
    As,
    Bs,
    C,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(capacity=STAGES, scope="cta", name="fp8moed", a=a, b=b)
    tle.gpu.warp_specialize(
        [
            (
                _fp8_gemm_cons,
                (pipe.reader(), As, Bs, C, MI, M, N, K, SAK, BSN, BSK, BSE, BM, BN, TK),
            ),
            (_fp8_gemm_prod_desc, (pipe.writer(), A, B, MI, N, K, BM, BN, TK)),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


@triton.jit
def _fp8_gemm_prod_desc_twon(
    writer,
    A,
    B,
    MI,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, 2 * BN)
    pm = pid // nn
    pn = pid % nn
    expert = tl.load(MI + pm * BM)
    brow = expert * N + pn * 2 * BN
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        slot = writer.acquire(it)
        tle.gpu.copy(A, slot.a, (BM, TK), (pm * BM, it * TK))
        tle.gpu.copy(B, slot.b0, (BN, TK), (brow, it * TK))
        tle.gpu.copy(B, slot.b1, (BN, TK), (brow + BN, it * TK))
        writer.commit(it)


@triton.jit
def _fp8_gemm_cons_twon(
    reader,
    As,
    Bs,
    C,
    MI,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    # One stage feeds two 128-column halves that share the same A tile.  Each
    # SQMMA result is consumed by its own fused multiply-add before the next dot
    # is issued: keeping both 64-register dot results live together with the two
    # row-scale broadcasts overflows the per-thread register budget and the core
    # raises a hardware MP exception (surfacing as "out of bound").
    pid = tl.program_id(0)
    nn = tl.cdiv(N, 2 * BN)
    pm = pid // nn
    pn = pid % nn
    expert = tl.load(MI + pm * BM)
    acc0 = tl.zeros((BM, BN), tl.float32)
    acc1 = tl.zeros((BM, BN), tl.float32)
    rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        wait = reader.wait(it)
        scale_it = it * TK // 128
        sa = tl.load(As + rm * SAK + scale_it)
        sb0 = tl.load(Bs + expert * BSE + scale_it * BSK + (pn * 2) * BSN)
        sb1 = tl.load(Bs + expert * BSE + scale_it * BSK + (pn * 2 + 1) * BSN)
        p0 = tle.gpu.wgmma(wait.slot.a, wait.slot.b0, trans_b=True)
        p0 = tle.gpu.wgmma_wait(0, p0)
        acc0 = tl.extra.libdevice.fma(p0, (sa * sb0)[:, None], acc0)
        p1 = tle.gpu.wgmma(wait.slot.a, wait.slot.b1, trans_b=True)
        p1 = tle.gpu.wgmma_wait(0, p1)
        acc1 = tl.extra.libdevice.fma(p1, (sa * sb1)[:, None], acc1)
        reader.release(it)
    rn0 = (pn * 2) * BN + tl.arange(0, BN)
    rn1 = (pn * 2 + 1) * BN + tl.arange(0, BN)
    tl.store(
        C + rm[:, None] * N + rn0[None, :],
        acc0.to(tl.bfloat16),
        mask=(rm[:, None] < M) & (rn0[None, :] < N),
    )
    tl.store(
        C + rm[:, None] * N + rn1[None, :],
        acc1.to(tl.bfloat16),
        mask=(rm[:, None] < M) & (rn1[None, :] < N),
    )


@triton.jit
def _fp8_gemm_twon_desc_kernel(
    A,
    B,
    MI,
    As,
    Bs,
    C,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b0 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b1 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(capacity=STAGES, scope="cta", name="fp8moet", a=a, b0=b0, b1=b1)
    tle.gpu.warp_specialize(
        [
            (
                _fp8_gemm_cons_twon,
                (pipe.reader(), As, Bs, C, MI, M, N, K, SAK, BSN, BSK, BSE, BM, BN, TK),
            ),
            (_fp8_gemm_prod_desc_twon, (pipe.writer(), A, B, MI, N, K, BM, BN, TK)),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


@triton.jit
def _fp8_gemm_cons_twon_a(
    reader,
    As,
    Bs,
    C,
    MI,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, 2 * BN)
    pm = pid // nn
    pn = pid % nn
    expert = tl.load(MI + pm * BM)
    acc = tl.zeros((BM, BN), tl.float32)
    rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        wait = reader.wait(it)
        si = it * TK // 128
        sa = tl.load(As + rm * SAK + si)
        sb = tl.load(Bs + expert * BSE + si * BSK + (pn * 2) * BSN)
        p = tle.gpu.wgmma(wait.slot.a, wait.slot.b0, trans_b=True)
        p = tle.gpu.wgmma_wait(0, p)
        acc = tl.extra.libdevice.fma(p, (sa * sb)[:, None], acc)
        reader.release(it)
    rn = (pn * 2) * BN + tl.arange(0, BN)
    tl.store(
        C + rm[:, None] * N + rn[None, :],
        acc.to(tl.bfloat16),
        mask=((rm[:, None] < M) & (rn[None, :] < N)) if not _FP8_NOMASK_C else None,
    )


@triton.jit
def _fp8_gemm_cons_twon_b(
    reader,
    As,
    Bs,
    C,
    MI,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, 2 * BN)
    pm = pid // nn
    pn = pid % nn
    expert = tl.load(MI + pm * BM)
    acc = tl.zeros((BM, BN), tl.float32)
    rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        wait = reader.wait(it)
        si = it * TK // 128
        sa = tl.load(As + rm * SAK + si)
        sb = tl.load(Bs + expert * BSE + si * BSK + (pn * 2 + 1) * BSN)
        p = tle.gpu.wgmma(wait.slot.a, wait.slot.b1, trans_b=True)
        p = tle.gpu.wgmma_wait(0, p)
        acc = tl.extra.libdevice.fma(p, (sa * sb)[:, None], acc)
        reader.release(it)
    rn = (pn * 2 + 1) * BN + tl.arange(0, BN)
    tl.store(
        C + rm[:, None] * N + rn[None, :],
        acc.to(tl.bfloat16),
        mask=((rm[:, None] < M) & (rn[None, :] < N)) if not _FP8_NOMASK_C else None,
    )


@triton.jit
def _fp8_gemm_twon_desc_kernel_spmc(
    A,
    B,
    MI,
    As,
    Bs,
    C,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b0 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b1 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(
        capacity=STAGES,
        scope="cta",
        name="fp8moes",
        readers=("ca", "cb"),
        a=a,
        b0=b0,
        b1=b1,
    )
    tle.gpu.warp_specialize(
        [
            (
                _fp8_gemm_cons_twon_a,
                (
                    pipe.reader("ca"),
                    As,
                    Bs,
                    C,
                    MI,
                    M,
                    N,
                    K,
                    SAK,
                    BSN,
                    BSK,
                    BSE,
                    BM,
                    BN,
                    TK,
                ),
            ),
            (
                _fp8_gemm_cons_twon_b,
                (
                    pipe.reader("cb"),
                    As,
                    Bs,
                    C,
                    MI,
                    M,
                    N,
                    K,
                    SAK,
                    BSN,
                    BSK,
                    BSE,
                    BM,
                    BN,
                    TK,
                ),
            ),
            (_fp8_gemm_prod_desc_twon, (pipe.writer(), A, B, MI, N, K, BM, BN, TK)),
        ],
        worker_num_warps=[8, 4],
        worker_num_regs=[24, 24],
    )


@triton.jit
def _fp8_gemm_cons_twon_persist(
    reader,
    As,
    Bs,
    C,
    MI,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    NUM_TILES,
    NUM_SMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    # Persistent 128x256 CTA tile: each resident CTA walks a strided sequence
    # of two-column tiles so the TMA pipeline and the shared A stage stay warm
    # across tiles.  The two SQMMA results are consumed one at a time for the
    # same register-pressure reason as the flat two-N kernel.
    pid = tl.program_id(0)
    nn = tl.cdiv(N, 2 * BN)
    g_it = 0
    for tile in tl.range(pid, NUM_TILES, NUM_SMS):
        pm = tile // nn
        pn = tile % nn
        expert = tl.load(MI + pm * BM)
        acc0 = tl.zeros((BM, BN), tl.float32)
        acc1 = tl.zeros((BM, BN), tl.float32)
        rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
            wait = reader.wait(g_it)
            scale_it = it * TK // 128
            sa = tl.load(As + rm * SAK + scale_it)
            sb0 = tl.load(Bs + expert * BSE + scale_it * BSK + (pn * 2) * BSN)
            sb1 = tl.load(Bs + expert * BSE + scale_it * BSK + (pn * 2 + 1) * BSN)
            p0 = tle.gpu.wgmma(wait.slot.a, wait.slot.b0, trans_b=True)
            p0 = tle.gpu.wgmma_wait(0, p0)
            acc0 = tl.extra.libdevice.fma(p0, (sa * sb0)[:, None], acc0)
            p1 = tle.gpu.wgmma(wait.slot.a, wait.slot.b1, trans_b=True)
            p1 = tle.gpu.wgmma_wait(0, p1)
            acc1 = tl.extra.libdevice.fma(p1, (sa * sb1)[:, None], acc1)
            reader.release(g_it)
            g_it += 1
        rn0 = (pn * 2) * BN + tl.arange(0, BN)
        rn1 = (pn * 2 + 1) * BN + tl.arange(0, BN)
        tl.store(
            C + rm[:, None] * N + rn0[None, :],
            acc0.to(tl.bfloat16),
            mask=(rm[:, None] < M) & (rn0[None, :] < N),
        )
        tl.store(
            C + rm[:, None] * N + rn1[None, :],
            acc1.to(tl.bfloat16),
            mask=(rm[:, None] < M) & (rn1[None, :] < N),
        )


@triton.jit
def _fp8_gemm_prod_desc_twon_persist(
    writer,
    A,
    B,
    MI,
    N,
    K,
    NUM_TILES,
    PID,
    NUM_SMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    nn = tl.cdiv(N, 2 * BN)
    g_it = 0
    for tile in tl.range(PID, NUM_TILES, NUM_SMS):
        pm = tile // nn
        pn = tile % nn
        expert = tl.load(MI + pm * BM)
        brow = expert * N + pn * 2 * BN
        for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
            slot = writer.acquire(g_it)
            tle.gpu.copy(A, slot.a, (BM, TK), (pm * BM, it * TK))
            tle.gpu.copy(B, slot.b0, (BN, TK), (brow, it * TK))
            tle.gpu.copy(B, slot.b1, (BN, TK), (brow + BN, it * TK))
            writer.commit(g_it)
            g_it += 1


@triton.jit
def _fp8_gemm_twon_desc_persist_kernel(
    A,
    B,
    MI,
    As,
    Bs,
    C,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    NUM_TILES,
    NUM_SMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b0 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b1 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(capacity=STAGES, scope="cta", name="fp8moetp", a=a, b0=b0, b1=b1)
    tle.gpu.warp_specialize(
        [
            (
                _fp8_gemm_cons_twon_persist,
                (
                    pipe.reader(),
                    As,
                    Bs,
                    C,
                    MI,
                    M,
                    N,
                    K,
                    SAK,
                    BSN,
                    BSK,
                    BSE,
                    NUM_TILES,
                    NUM_SMS,
                    BM,
                    BN,
                    TK,
                ),
            ),
            (
                _fp8_gemm_prod_desc_twon_persist,
                (pipe.writer(), A, B, MI, N, K, NUM_TILES, pid, NUM_SMS, BM, BN, TK),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


@triton.jit
def _fp8_gemm_cons_twon_persist_a(
    reader,
    As,
    Bs,
    C,
    MI,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    NUM_TILES,
    PID,
    NUM_SMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    MASKED: tl.constexpr,
):
    # PID is captured once in the kernel body: the persistent named-reader
    # rendezvous requires every consumer's epoch-loop bound to be the same
    # captured value, so it must not be recomputed per partition.
    nn = tl.cdiv(N, 2 * BN)
    g_it = 0
    for tile in tl.range(PID, NUM_TILES, NUM_SMS):
        pm = tile // nn
        pn = tile % nn
        expert = tl.load(MI + pm * BM)
        acc = tl.zeros((BM, BN), tl.float32)
        rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
            wait = reader.wait(g_it)
            si = it * TK // 128
            sa = tl.load(As + rm * SAK + si)
            sb = tl.load(Bs + expert * BSE + si * BSK + (pn * 2) * BSN)
            p = tle.gpu.wgmma(wait.slot.a, wait.slot.b0, trans_b=True)
            p = tle.gpu.wgmma_wait(0, p)
            acc = tl.extra.libdevice.fma(p, (sa * sb)[:, None], acc)
            reader.release(g_it)
            g_it += 1
        rn = (pn * 2) * BN + tl.arange(0, BN)
        if MASKED:
            tl.store(
                C + rm[:, None] * N + rn[None, :],
                acc.to(tl.bfloat16),
                mask=(rm[:, None] < M) & (rn[None, :] < N),
            )
        else:
            tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16))


@triton.jit
def _fp8_gemm_cons_twon_persist_b(
    reader,
    As,
    Bs,
    C,
    MI,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    NUM_TILES,
    PID,
    NUM_SMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    MASKED: tl.constexpr,
):
    # PID is captured once in the kernel body: the persistent named-reader
    # rendezvous requires every consumer's epoch-loop bound to be the same
    # captured value, so it must not be recomputed per partition.
    nn = tl.cdiv(N, 2 * BN)
    g_it = 0
    for tile in tl.range(PID, NUM_TILES, NUM_SMS):
        pm = tile // nn
        pn = tile % nn
        expert = tl.load(MI + pm * BM)
        acc = tl.zeros((BM, BN), tl.float32)
        rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
            wait = reader.wait(g_it)
            si = it * TK // 128
            sa = tl.load(As + rm * SAK + si)
            sb = tl.load(Bs + expert * BSE + si * BSK + (pn * 2 + 1) * BSN)
            p = tle.gpu.wgmma(wait.slot.a, wait.slot.b1, trans_b=True)
            p = tle.gpu.wgmma_wait(0, p)
            acc = tl.extra.libdevice.fma(p, (sa * sb)[:, None], acc)
            reader.release(g_it)
            g_it += 1
        rn = (pn * 2 + 1) * BN + tl.arange(0, BN)
        if MASKED:
            tl.store(
                C + rm[:, None] * N + rn[None, :],
                acc.to(tl.bfloat16),
                mask=(rm[:, None] < M) & (rn[None, :] < N),
            )
        else:
            tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16))


@triton.jit
def _fp8_gemm_twon_desc_persist_kernel_spmc(
    A,
    B,
    MI,
    As,
    Bs,
    C,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    NUM_TILES,
    NUM_SMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
    MASKED: tl.constexpr,
):
    pid = tl.program_id(0)
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b0 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b1 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(
        capacity=STAGES,
        scope="cta",
        name="fp8moesp",
        readers=("ca", "cb"),
        a=a,
        b0=b0,
        b1=b1,
    )
    tle.gpu.warp_specialize(
        [
            (
                _fp8_gemm_cons_twon_persist_a,
                (
                    pipe.reader("ca"),
                    As,
                    Bs,
                    C,
                    MI,
                    M,
                    N,
                    K,
                    SAK,
                    BSN,
                    BSK,
                    BSE,
                    NUM_TILES,
                    pid,
                    NUM_SMS,
                    BM,
                    BN,
                    TK,
                    MASKED,
                ),
            ),
            (
                _fp8_gemm_cons_twon_persist_b,
                (
                    pipe.reader("cb"),
                    As,
                    Bs,
                    C,
                    MI,
                    M,
                    N,
                    K,
                    SAK,
                    BSN,
                    BSK,
                    BSE,
                    NUM_TILES,
                    pid,
                    NUM_SMS,
                    BM,
                    BN,
                    TK,
                    MASKED,
                ),
            ),
            (
                _fp8_gemm_prod_desc_twon_persist,
                (pipe.writer(), A, B, MI, N, K, NUM_TILES, pid, NUM_SMS, BM, BN, TK),
            ),
        ],
        worker_num_warps=[8, 4],
        worker_num_regs=[24, 24],
    )


@triton.jit
def _fp8_gemm_ptr_kernel(
    A,
    B,
    MI,
    As,
    Bs,
    C,
    M,
    BR,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(capacity=STAGES, scope="cta", name="fp8moep", a=a, b=b)
    tle.gpu.warp_specialize(
        [
            (
                _fp8_gemm_cons,
                (pipe.reader(), As, Bs, C, MI, M, N, K, SAK, BSN, BSK, BSE, BM, BN, TK),
            ),
            (_fp8_gemm_prod_ptr, (pipe.writer(), A, B, MI, M, BR, N, K, BM, BN, TK)),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


@triton.jit
def _fp8_gemm_prod_observed(
    writer,
    observer,
    A,
    B,
    MI,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    pm = pid // nn
    pn = pid % nn
    expert = tl.load(MI + pm * BM)
    brow = expert * N + pn * BN
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        slot = writer.acquire(it)
        tle.gpu.copy(A, slot.a, (BM, TK), (pm * BM, it * TK))
        tle.gpu.copy(B, slot.b, (BN, TK), (brow, it * TK))
        writer.commit(it)
        observer.wait(it)
        observer.release(it)


@triton.jit
def _fp8_gemm_observed_kernel(
    A,
    B,
    MI,
    As,
    Bs,
    C,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(capacity=STAGES, scope="cta", name="fp8moed", a=a, b=b)
    tle.gpu.warp_specialize(
        [
            (
                _fp8_gemm_cons,
                (pipe.reader(), As, Bs, C, MI, M, N, K, SAK, BSN, BSK, BSE, BM, BN, TK),
            ),
            (
                _fp8_gemm_prod_observed,
                (pipe.writer(), pipe.reader(), A, B, MI, N, K, BM, BN, TK),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


@triton.jit
def _fp8_gemm_prod_desc_twon_watch(
    writer,
    observer,
    A,
    B,
    MI,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, 2 * BN)
    pm = pid // nn
    pn = pid % nn
    expert = tl.load(MI + pm * BM)
    brow = expert * N + pn * 2 * BN
    for it in tl.range(0, tl.cdiv(K, TK), num_stages=1):
        slot = writer.acquire(it)
        tle.gpu.copy(A, slot.a, (BM, TK), (pm * BM, it * TK))
        tle.gpu.copy(B, slot.b0, (BN, TK), (brow, it * TK))
        tle.gpu.copy(B, slot.b1, (BN, TK), (brow + BN, it * TK))
        writer.commit(it)
        observer.wait(it)
        observer.release(it)


@triton.jit
def _fp8_gemm_twon_desc_kernel_spmc_watch(
    A,
    B,
    MI,
    As,
    Bs,
    C,
    M,
    N,
    K,
    SAK,
    BSN,
    BSK,
    BSE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TK: tl.constexpr,
    STAGES: tl.constexpr,
):
    a = tle.gpu.alloc(
        (STAGES, BM, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b0 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b1 = tle.gpu.alloc(
        (STAGES, BN, TK), tl.float8e4nv, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(
        capacity=STAGES,
        scope="cta",
        name="fp8moes",
        readers=("ca", "cb", "watch"),
        a=a,
        b0=b0,
        b1=b1,
    )
    tle.gpu.warp_specialize(
        [
            (
                _fp8_gemm_cons_twon_a,
                (
                    pipe.reader("ca"),
                    As,
                    Bs,
                    C,
                    MI,
                    M,
                    N,
                    K,
                    SAK,
                    BSN,
                    BSK,
                    BSE,
                    BM,
                    BN,
                    TK,
                ),
            ),
            (
                _fp8_gemm_cons_twon_b,
                (
                    pipe.reader("cb"),
                    As,
                    Bs,
                    C,
                    MI,
                    M,
                    N,
                    K,
                    SAK,
                    BSN,
                    BSK,
                    BSE,
                    BM,
                    BN,
                    TK,
                ),
            ),
            (
                _fp8_gemm_prod_desc_twon_watch,
                (pipe.writer(), pipe.reader("watch"), A, B, MI, N, K, BM, BN, TK),
            ),
        ],
        worker_num_warps=[8, 4],
        worker_num_regs=[24, 24],
    )


def _fp8_gemm(
    a_buf,
    w,
    out,
    m_indices,
    a_scale,
    b_scale,
    total,
    N,
    K,
    BSE,
    BSN,
    STAGES,
    BM=None,
    llc_opt0=False,
):
    """Launch one grouped blockwise-FP8 GEMM over the padded rows."""
    if BM is None:
        BM = _FP8_BM
    rows = w.size(0) * N
    b2 = w.view(rows, K)
    bn = _FP8_BN if N % _FP8_BN == 0 else 128
    # Eight consumer warps split the row tile across two warpgroups, halving
    # per-thread accumulator registers and lifting the MMA issue rate ~40-60%
    # on large-K shapes. The multi-warpgroup lowering is only stable for
    # BM=128 with N>=512 and a large enough grid; every other combination we
    # tried (BM=64, N=256) passed isolated benchmarks but hit smem-address
    # bugs or read/write conflicts with the real 256-expert routing.
    nw = _FP8_NW if (BM == 128 and N >= 512 and total >= (1 << 16)) else 4
    num_tiles = (total // BM) * triton.cdiv(N, bn)
    # 128x256 CTA tile: two column halves share one A stage, halving A traffic.
    twon = (
        _FP8_TWON
        and BM == 128
        and nw == 8
        and rows <= (1 << 20)
        and N % (2 * bn) == 0
        and (_FP8_TWON_MAXN <= 0 or N <= _FP8_TWON_MAXN)
        and (_FP8_TWON_PERSIST or num_tiles < _FP8_PERSIST_MIN)
    )
    # Ask for llc's sqmma optimizations per kernel instead of through a
    # process-wide env var: a global switch also rewrites vLLM's own Triton
    # kernels (they hang under opt-level=1). The (True, True) branch is the one
    # we validated; the (True, False) default path trips an out-of-bounds bug
    # on the large-N shapes in this build, so large GEMMs pin opt-level=0
    # explicitly while small ones keep opt-level=1.
    llc_kw = {"enable_llc_opt": True} if _FP8_LLC else {}
    if llc_opt0:
        llc_kw["llc_options"] = "-mtgpu-opt-level=0"
    sak = a_scale.stride(0)
    # A persistent CTA reuses slots across tiles, even for short K. Bound the
    # protocol to one tile per CTA; wait only if this tile itself reuses a slot.
    policy = "off"
    persistent = num_tiles >= _FP8_PERSIST_MIN
    if rows <= (1 << 20):
        if persistent or K > STAGES * _FP8_TK:
            policy = os.environ.get("GEMS_FP8_DESC_PIPE", "observe")
        if policy not in ("observe", "ptr", "off"):
            raise ValueError("GEMS_FP8_DESC_PIPE must be observe, ptr or off")
        if policy == "ptr":
            _fp8_gemm_ptr_kernel[(num_tiles,)](
                a_buf,
                b2,
                m_indices,
                a_scale,
                b_scale,
                out,
                total,
                rows,
                N,
                K,
                sak,
                BSN,
                1,
                BSE,
                BM=BM,
                BN=bn,
                TK=_FP8_TK,
                STAGES=STAGES,
                num_warps=4,
                **llc_kw,
            )
            return
    if rows <= (1 << 20):
        observe = policy == "observe" and K > STAGES * _FP8_TK
        persistent = persistent and policy == "off"
        A = _tle_desc(a_buf, (BM, 128))
        B = _tle_desc(b2, (bn, 128))
        # Persistent launch for very large tile counts: each resident CTA
        # walks a strided tile sequence, so the TMA pipeline stays warm
        # instead of paying a cold start per CTA. Isolated microbenches show
        # small-K GEMMs gaining the most (+19%/+29%), but under the real
        # 256-expert routing a medium grid (a few thousand tiles) loses to the
        # strided order and the uneven per-CTA tile counts, so only grids well
        # past 8k tiles switch.
        if twon:
            if persistent:
                _fp8_gemm_twon_desc_persist_kernel_spmc[(_FP8_TWON_PERSIST_TILES,)](
                    A,
                    B,
                    m_indices,
                    a_scale,
                    b_scale,
                    out,
                    total,
                    N,
                    K,
                    sak,
                    BSN,
                    1,
                    BSE,
                    num_tiles // 2,
                    NUM_SMS=_FP8_TWON_PERSIST_TILES,
                    BM=BM,
                    BN=bn,
                    TK=_FP8_TK,
                    STAGES=_FP8_TWON_PERSIST_ST,
                    MASKED=not _FP8_NOMASK,
                    num_warps=_FP8_TWON_PERSIST_NW,
                    **llc_kw,
                )
                return
            launch = (
                _fp8_gemm_twon_desc_kernel_spmc_watch
                if observe
                else _fp8_gemm_twon_desc_kernel_spmc
            )
            launch[(num_tiles // 2,)](
                A,
                B,
                m_indices,
                a_scale,
                b_scale,
                out,
                total,
                N,
                K,
                sak,
                BSN,
                1,
                BSE,
                BM=BM,
                BN=bn,
                TK=_FP8_TK,
                STAGES=STAGES,
                num_warps=(_FP8_TWON_NW if num_tiles < _FP8_PERSIST_MIN else 8),
                **llc_kw,
            )
            return
        if persistent:
            # llc's opt-level=1 trips an out-of-bounds launch on the persistent
            # variant, so that path keeps the default schedule.
            _fp8_gemm_desc_persist_kernel[(_FP8_PERSIST_TILES,)](
                A,
                B,
                m_indices,
                a_scale,
                b_scale,
                out,
                total,
                N,
                K,
                sak,
                BSN,
                1,
                BSE,
                num_tiles,
                NUM_SMS=_FP8_PERSIST_TILES,
                BM=BM,
                BN=bn,
                TK=_FP8_TK,
                STAGES=STAGES,
                num_warps=nw,
                enable_llc_opt=False,
            )
        else:
            launch = _fp8_gemm_observed_kernel if observe else _fp8_gemm_desc_kernel
            launch[(num_tiles,)](
                A,
                B,
                m_indices,
                a_scale,
                b_scale,
                out,
                total,
                N,
                K,
                sak,
                BSN,
                1,
                BSE,
                BM=BM,
                BN=bn,
                TK=_FP8_TK,
                STAGES=STAGES,
                num_warps=nw,
                **llc_kw,
            )
    else:
        # The pointer producer lowers to a single-warpgroup pipeline; the
        # eight-warp consumer fails make_ttgir there, so keep four warps. Its
        # 285B-scale weights also trip the combine-instr/fop llc passes, which
        # llc_options cannot remove, so this path opts out of llc entirely.
        ptr_kw = {"enable_llc_opt": False}
        _fp8_gemm_ptr_kernel[(num_tiles,)](
            a_buf,
            b2,
            m_indices,
            a_scale,
            b_scale,
            out,
            total,
            rows,
            N,
            K,
            sak,
            BSN,
            1,
            BSE,
            BM=BM,
            BN=bn,
            TK=_FP8_TK,
            STAGES=STAGES,
            num_warps=4,
            **ptr_kw,
        )


def _dense_fp8_get_buffers(M, E, H, n_inter, topk, device, max_tokens):
    # Allocate on the current stream. A process-wide scratch entry races
    # other streams and cannot be released safely on eviction. Every live
    # tile has an assigned first row; padding never reaches unpermute.
    meta = torch.empty(3 * E + 1, dtype=torch.int32, device=device)
    inv_perm = torch.empty(M * topk, dtype=torch.int32, device=device)
    m_indices = torch.empty(max_tokens, dtype=torch.int32, device=device)
    hidden_perm = torch.empty(max_tokens, H, dtype=torch.float8_e4m3fn, device=device)
    a_scale = torch.empty(max_tokens, H // 128, dtype=torch.float32, device=device)
    gate_up = torch.empty(max_tokens, 2 * n_inter, dtype=torch.bfloat16, device=device)
    act = torch.empty(max_tokens, n_inter, dtype=torch.float8_e4m3fn, device=device)
    act_scale = torch.empty(
        max_tokens, n_inter // 128, dtype=torch.float32, device=device
    )
    mm2 = torch.empty(max_tokens, H, dtype=torch.bfloat16, device=device)
    return (
        meta,
        inv_perm,
        m_indices,
        hidden_perm,
        a_scale,
        gate_up,
        act,
        act_scale,
        mm2,
    )


_FP8_PROF = {
    "on": int(os.environ.get("GEMS_FP8_PROFILE", "0")),
    "names": ("routing", "quant_gather", "gemm1", "act_quant", "gemm2", "unpermute"),
    "events": [],
    "total": 0,
}


def _FP8_PROF_BEGIN():
    if not _FP8_PROF["on"]:
        return None
    evs = [torch.musa.Event(enable_timing=True) for _ in range(7)]
    evs[0].record()
    return evs


def _FP8_PROF_MARK(evs, i):
    if evs is not None:
        evs[i].record()


def _FP8_PROF_END(evs):
    if evs is not None:
        _FP8_PROF["events"].append(evs)


def _FP8_PROF_RESET():
    _FP8_PROF["events"].clear()


def _FP8_PROF_REPORT():
    acc = {}
    n = len(_FP8_PROF["events"])
    if n == 0:
        return {}
    for evs in _FP8_PROF["events"]:
        for i, nm in enumerate(_FP8_PROF["names"]):
            acc[nm] = acc.get(nm, 0.0) + evs[i].elapsed_time(evs[i + 1])
    return {k: v / n for k, v in acc.items()}


def _dense_fused_moe_fp8(
    hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    """Run the dense grouped (padded-contiguous) blockwise-FP8 path."""
    M, H = hidden_states.shape
    E, N, K = w1.shape
    n_inter = N // 2
    topk = topk_ids.size(1)
    numel = M * topk
    device = hidden_states.device
    # A 128-row block wastes up to 3x the rows when an expert owns only a few
    # dozen tokens (Qwen decode-sized M=1036: numel/E ~= 32). Halve the block
    # there so the padding shrinks with it. A 32-row block would halve it
    # again, but multi-warpgroup tiles with BM<64 hit smem-address bugs under
    # the real 256-expert routing (isolated benchmarks pass), so 64 is the
    # floor.
    _prof_evs = _FP8_PROF_BEGIN()
    BM = 64 if numel < E * 64 else _FP8_BM
    max_tokens = ((numel + E * (BM - 1) + BM - 1) // BM) * BM
    (
        meta,
        inv_perm,
        m_indices,
        hidden_perm,
        a_scale,
        gate_up,
        act,
        act_scale,
        mm2,
    ) = _dense_fp8_get_buffers(M, E, H, n_inter, topk, device, max_tokens)
    counts = meta[:E]
    offsets = meta[E : 2 * E + 1]
    counters = meta[2 * E + 1 :]
    flag_gems.zero_(meta)

    _histogram_kernel[(triton.cdiv(numel, 2048),)](
        topk_ids.reshape(-1),
        counts,
        numel,
        NEXP=E,
        NBINS=triton.next_power_of_2(E),
        BLOCK=2048,
    )
    _padded_offsets_kernel[(1,)](
        counts, offsets, E=E, BM=BM, BLOCK=triton.next_power_of_2(E)
    )
    total = int(offsets[E].item())
    if not _FP8_MINDICES_FUSED:
        _fill_m_indices_kernel[(E,)](offsets, counts, m_indices, E=E, BM=BM, BLOCK=256)
    _fp8_assign_kernel[(triton.cdiv(numel, 1024),)](
        topk_ids.reshape(-1),
        offsets,
        counters,
        m_indices,
        inv_perm,
        numel,
        topk=topk,
        BLOCK=1024,
    )

    _FP8_PROF["total"] = total
    _FP8_PROF_MARK(_prof_evs, 1)
    BH = 512 if H % 512 == 0 else 128
    _fp8_dense_quant_gather[(M, H // BH)](
        hidden_states,
        hidden_perm,
        a_scale,
        inv_perm,
        H,
        TOPK=topk,
        NG=H // 128,
        BH=BH,
        G=BH // 128,
    )
    _FP8_PROF_MARK(_prof_evs, 2)
    _fp8_gemm(
        hidden_perm,
        w1,
        gate_up,
        m_indices,
        a_scale,
        w1_scale,
        total,
        N,
        H,
        BSE=(N // 128) * (H // 128),
        BSN=H // 128,
        STAGES=_FP8_ST1,
        BM=BM,
        llc_opt0=(n_inter >= 1024 or (n_inter >= 512 and total >= _FP8_LLC_OPT0_MIN)),
    )
    _FP8_PROF_MARK(_prof_evs, 3)
    SBH = 512 if n_inter % 512 == 0 else 128
    _fp8_dense_silu_quant[(total, n_inter // SBH)](
        gate_up,
        act,
        act_scale,
        n_inter,
        NG=n_inter // 128,
        BH=SBH,
        G=SBH // 128,
    )
    _FP8_PROF_MARK(_prof_evs, 4)
    _fp8_gemm(
        act,
        w2,
        mm2,
        m_indices,
        act_scale,
        w2_scale,
        total,
        H,
        n_inter,
        BSE=(H // 128) * (n_inter // 128),
        BSN=n_inter // 128,
        STAGES=_FP8_ST2,
        BM=BM,
        llc_opt0=(n_inter >= 1024 or (n_inter >= 512 and total >= _FP8_LLC_OPT0_MIN)),
    )
    _FP8_PROF_MARK(_prof_evs, 5)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=device)
    _unpermute_kernel[(M, triton.cdiv(H, 512))](
        mm2,
        out,
        inv_perm,
        topk_weights,
        M,
        H,
        topk=topk,
        BLOCK=512,
    )
    _FP8_PROF_MARK(_prof_evs, 6)
    _FP8_PROF_END(_prof_evs)
    return out


_DENSE_TW_DENSE_CACHE = {}


def _dense_transpose_weights(w):
    key = (w.data_ptr(), w.shape, w.dtype)
    entry = _DENSE_TW_DENSE_CACHE.get(key)
    if entry is not None and entry[0]() is w:
        return entry[1]
    _prune_dead_entries(_DENSE_TW_DENSE_CACHE)
    experts, n, k = w.shape
    t = torch.empty((experts, k, n), dtype=w.dtype, device=w.device)
    # A single permute().contiguous() over a multi-GiB slab comes back wrong on
    # MUSA (256 x 4096 x 7168: even expert 0 mismatches), while the same copy
    # done in bounded chunks is correct. Keep each copy under 2**30 elements.
    step = max(1, (1 << 30) // (n * k))
    for start in range(0, experts, step):
        t[start : start + step] = w[start : start + step].permute(0, 2, 1)
    _DENSE_TW_DENSE_CACHE[key] = (weakref.ref(w), t)
    _evict_with_owner(w, _DENSE_TW_DENSE_CACHE, key)
    return t


_DENSE_CACHE = {}


def _dense_get_buffers(M, E, H, n_inter, topk, device, dtype, max_tokens):
    key = (M, E, H, n_inter, topk, str(device), dtype)
    entry = _DENSE_CACHE.get(key)
    if entry is not None:
        return entry
    if _DENSE_CACHE:
        # Do not empty_cache() here: on MUSA it can invalidate buffers that
        # are still referenced by an earlier launch while switching shapes.
        _DENSE_CACHE.clear()
    meta = torch.zeros(3 * E + 1, dtype=torch.int32, device=device)
    row_token = torch.empty(max_tokens, dtype=torch.int32, device=device)
    inv_perm = torch.empty(M * topk, dtype=torch.int32, device=device)
    # Padding rows keep expert 0: they are masked at unpermute, but the GEMM
    # reads one id per row tile, so they must stay in range.
    m_indices = torch.zeros(max_tokens, dtype=torch.int32, device=device)
    # The compaction kernel only writes rows that a token owns; the per-expert
    # padding rows must already be zero, so this buffer is zero-initialised
    # once per shape instead of being patched on every call.
    hidden_perm = torch.zeros(max_tokens, H, dtype=dtype, device=device)
    gate_up = torch.empty(max_tokens, 2 * n_inter, dtype=dtype, device=device)
    act = torch.empty(max_tokens, n_inter, dtype=dtype, device=device)
    # GEMM2 output: cached like the rest so a repeated call does not allocate
    # and free ~268 MiB on every launch (MUSA turns that churn into an
    # "out of bound" after roughly a hundred calls).
    mm2 = torch.empty(max_tokens, H, dtype=dtype, device=device)
    entry = (
        meta,
        row_token,
        inv_perm,
        m_indices,
        hidden_perm,
        gate_up,
        act,
        mm2,
    )
    _DENSE_CACHE[key] = entry
    return entry


def _stream_is_capturing() -> bool:
    """Whether the current stream is being captured into a graph."""
    for api in (getattr(torch, "musa", None), getattr(torch, "cuda", None)):
        probe = getattr(api, "is_current_stream_capturing", None) if api else None
        if probe is not None:
            try:
                return bool(probe())
            except (RuntimeError, AttributeError, NotImplementedError):
                continue
    # No reliable probe: do not enter a path that reads a device scalar.
    return True


@triton.jit
def _fill_m_indices_tail_kernel(
    mi_ptr, total_ptr, nblocks, BM: tl.constexpr, BLOCK: tl.constexpr
):
    total = tl.load(total_ptr)
    first = total // BM
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(mi_ptr + idx, 0, mask=(idx >= first) & (idx < nblocks))


def _dense_fused_moe(hidden_states, w1, w2, topk_weights, topk_ids):
    """Run the dense grouped (padded-contiguous) BF16/fp16 path."""
    M, H = hidden_states.shape
    E, N, K = w1.shape
    n_inter = N // 2
    if n_inter < 256 or N % 128 or H % 64 or n_inter % 64:
        raise NotImplementedError(
            "dense grouped MoE requires n_inter>=256 and 64/128 alignment"
        )
    topk = topk_ids.size(1)
    numel = M * topk
    device = hidden_states.device
    dtype = hidden_states.dtype
    BM = 128
    max_tokens = ((numel + E * (BM - 1) + BM - 1) // BM) * BM
    (
        meta,
        row_token,
        inv_perm,
        m_indices,
        hidden_perm,
        gate_up,
        act,
        mm2,
    ) = _dense_get_buffers(M, E, H, n_inter, topk, device, dtype, max_tokens)
    counts = meta[:E]
    offsets = meta[E : 2 * E + 1]
    counters = meta[2 * E + 1 :]
    flag_gems.zero_(meta)

    _histogram_kernel[(triton.cdiv(numel, 2048),)](
        topk_ids.reshape(-1),
        counts,
        numel,
        NEXP=E,
        NBINS=triton.next_power_of_2(E),
        BLOCK=2048,
    )
    _padded_offsets_kernel[(1,)](
        counts, offsets, E=E, BM=BM, BLOCK=triton.next_power_of_2(E)
    )
    if _stream_is_capturing():
        # A capture cannot read the padded row count back to the host, so the
        # captured graph runs on the worst-case bound and keeps the real total
        # on the device: the extra blocks route to expert 0 and their rows are
        # dropped by the unpermute (inv_perm stays negative for them).
        total = max_tokens
        _fill_m_indices_tail_kernel[(triton.cdiv(max_tokens // BM, 256),)](
            m_indices, offsets[E:], max_tokens // BM, BM=BM, BLOCK=256
        )
    else:
        total = int(offsets[E].item())

    _fill_m_indices_kernel[(E,)](offsets, counts, m_indices, E=E, BM=BM, BLOCK=256)
    _fill_neg_kernel[(triton.cdiv(total, 1024),)](row_token, total, BLOCK=1024)
    _assign_padded_kernel[(triton.cdiv(numel, 1024),)](
        topk_ids.reshape(-1),
        offsets,
        counters,
        inv_perm,
        row_token,
        numel,
        topk=topk,
        BLOCK=1024,
    )
    _compact_scatter_kernel[(M, triton.cdiv(H, 256))](
        hidden_states,
        hidden_perm,
        inv_perm,
        H,
        TOPK=topk,
        BLOCK_H=256,
        num_warps=4,
    )

    use_tle = _tle_ready(w1, w2, total, H, n_inter)
    if use_tle:
        # The consumer of the TLE pipeline is the default warp-specialize
        # partition, so its warp count comes from the launch, not from
        # worker_num_warps. A 128x256 tile at 8 warps keeps the accumulator at
        # 128 registers per thread and is ~1.3x faster than 128x128 at 4 warps;
        # it needs N % 256 == 0, and 3 stages already use 144 of the 192 KiB
        # of shared memory.
        # Keep the wide tile on the N range it is verified for; a Mixtral-like
        # shard (E=8, N=28672) has not been re-checked since the LLC miscompile
        # above was found, so N > 4096 stays on the narrow tile for now.
        wide = (2 * n_inter) % 256 == 0 and 2 * n_inter <= 4096
        _tle_gemm(
            hidden_perm,
            w1,
            gate_up,
            m_indices,
            E,
            total,
            2 * n_inter,
            H,
            STAGES=3,
            BN=256 if wide else 128,
            NUM_WARPS=8 if wide else 4,
        )
    else:
        w1t = _dense_transpose_weights(w1)
        g1 = (total // BM) * triton.cdiv(2 * n_inter, 128)
        _grouped_gemm_kernel[(g1,)](
            hidden_perm,
            w1t,
            gate_up,
            m_indices,
            total,
            2 * n_inter,
            H,
            BM=128,
            BN=128,
            BK=64,
            num_warps=4,
            num_stages=2,
        )
    _silu_mul_kernel[(triton.cdiv(total * n_inter, 1024),)](
        gate_up,
        act,
        total * n_inter,
        n_inter=n_inter,
        BLOCK=1024,
        num_warps=4,
    )
    # GEMM2 must not write back into hidden_perm: that buffer is consumed by
    # GEMM1, and reusing it here triggers an IMA on MUSA/Triton. It writes to
    # the cached mm2 buffer instead.
    if use_tle:
        # GEMM2 gets the same treatment: a 128x256 tile keeps the accumulator at
        # 128 registers per thread once the consumer has 8 warps, and the K-loop
        # is short (K = intermediate size), so two stages suffice.
        wide2 = H % 256 == 0
        _tle_gemm(
            act,
            w2,
            mm2,
            m_indices,
            E,
            total,
            H,
            n_inter,
            STAGES=2,
            BN=256 if wide2 else 128,
            NUM_WARPS=16 if wide2 else 4,
        )
    else:
        w2t = _dense_transpose_weights(w2)
        g2 = (total // BM) * triton.cdiv(H, 128)
        _grouped_gemm_kernel[(g2,)](
            act,
            w2t,
            mm2,
            m_indices,
            total,
            H,
            n_inter,
            BM=128,
            BN=128,
            BK=64,
            num_warps=4,
            num_stages=2,
        )
    out = torch.empty((M, H), dtype=dtype, device=device)
    _unpermute_kernel[(M, triton.cdiv(H, 512))](
        mm2,
        out,
        inv_perm,
        topk_weights,
        M,
        H,
        topk=topk,
        BLOCK=512,
    )
    _release_transposes_under_pressure()
    return out


def nopad_fused_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    cfg_g1=None,
    cfg_g2=None,
    use_fp8_w8a8: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
) -> torch.Tensor:
    """Pure-Triton nopad fused MoE (bf16/fp16 or blockwise fp8, silu, no bias/EP)."""
    dtype = hidden_states.dtype
    M, H = hidden_states.shape
    E, N, K = w1.shape  # N = 2 * intermediate
    n_inter = N // 2
    topk = topk_ids.size(1)
    numel = M * topk
    device = hidden_states.device

    split_shape = n_inter >= 256
    fp8_quant = use_fp8_w8a8 and block_shape is not None
    if cfg_g1 is None:
        if fp8_quant:
            cfg_g1 = dict(_NOPAD_SPLIT_CFG_FP8 if split_shape else _NOPAD_CFG)
        else:
            cfg_g1 = dict(_NOPAD_SPLIT_CFG if split_shape else _NOPAD_CFG)
    if cfg_g2 is None:
        if fp8_quant:
            cfg_g2 = dict(_NOPAD_SPLIT_CFG_FP8 if split_shape else _NOPAD_CFG)
        else:
            cfg_g2 = dict(_NOPAD_SPLIT_CFG if split_shape else _NOPAD_CFG)

    (
        counts,
        start,
        counters,
        sorted_ids,
        inv_perm,
        gate,
        cache3,
        gate_up,
    ) = _get_buffers(M, E, H, n_inter, topk, device, dtype, need_gate_up=split_shape)
    out = torch.empty((M, H), device=device, dtype=dtype)

    ti_flat = topk_ids.reshape(-1)
    _histogram_kernel[(triton.cdiv(numel, _HIST_BLOCK),)](
        ti_flat,
        counts,
        numel,
        NEXP=E,
        NBINS=triton.next_power_of_2(E),
        BLOCK=_HIST_BLOCK,
    )
    _exclusive_cumsum_kernel[(1,)](counts, start, E, BLOCK=triton.next_power_of_2(E))
    _assign_kernel[(triton.cdiv(numel, _ASSIGN_BLOCK),)](
        ti_flat,
        start,
        counters,
        sorted_ids,
        inv_perm,
        numel,
        topk=topk,
        BLOCK=_ASSIGN_BLOCK,
    )
    cnt_max = int(counts.max().item())

    if fp8_quant:
        from flaggems_vllm.ops.per_token_group_quant_fp8 import (
            per_token_group_quant_fp8,
        )

        # MUSA capability is (3,1), so the generic fp8-support probe picks
        # float32; force fp8 (MUSA fp8 conversion works) for the fp8 dot path.
        a_quant, a1_scale = per_token_group_quant_fp8(
            hidden_states, group_size=block_shape[1], dtype=torch.float8_e4m3fn
        )
    else:
        a_quant = hidden_states
        a1_scale = None

    w1T = _transposed(w1, _W1T_CACHE)
    w2T = _transposed(w2, _W2T_CACHE)

    # GEMM1: single launch with FUSE_SILU (gate+up inside, SiLU in epilogue,
    # output = activated intermediate written to `gate`). Kernel N argument is
    # the full 2*I so n_out = N//2 = I inside.
    nmt = triton.cdiv(cnt_max, cfg_g1["BLOCK_M"])
    split_act = bool(cfg_g1.get("SPLIT_ACT", False)) and not fp8_quant
    g1_out_n = 2 * n_inter if split_act else n_inter
    g1_out = gate_up if split_act else gate
    grid1 = (E * triton.cdiv(g1_out_n, cfg_g1["BLOCK_N"]) * nmt,)
    _nopad_fused_moe_kernel[grid1](
        a_quant,
        w1T,
        g1_out,
        start,
        counts,
        None,
        sorted_ids,
        a1_scale if fp8_quant else None,
        w1_scale if fp8_quant else None,
        a1_scale.stride(0) if fp8_quant else 0,
        a1_scale.stride(1) if fp8_quant else 0,
        w1_scale.stride(0) if fp8_quant else 0,
        w1_scale.stride(1) if fp8_quant else 0,
        w1_scale.stride(2) if fp8_quant else 0,
        numel,
        2 * n_inter,
        H,
        E,
        hidden_states.stride(0),
        hidden_states.stride(1),
        w1T.stride(0),
        w1T.stride(1),
        w1T.stride(2),
        g1_out.stride(0),
        g1_out.stride(1),
        GATHER=True,
        NUM_M_TILES=nmt,
        top_k=topk,
        FUSE_SILU=not split_act,
        FP8_QUANT=fp8_quant,
        BLOCK_M=cfg_g1["BLOCK_M"],
        BLOCK_N=cfg_g1["BLOCK_N"],
        BLOCK_K=cfg_g1["BLOCK_K"],
        GROUP_M=cfg_g1["GROUP_M"],
        num_warps=cfg_g1["num_warps"],
        num_stages=cfg_g1["num_stages"],
    )

    if split_act:
        _silu_mul_kernel[(triton.cdiv(numel * n_inter, 1024),)](
            gate_up,
            gate,
            numel * n_inter,
            n_inter=n_inter,
            BLOCK=1024,
            num_warps=4,
        )

    # GEMM2: contiguous a (activated gate), single pass
    if fp8_quant:
        from flaggems_vllm.ops.per_token_group_quant_fp8 import (
            per_token_group_quant_fp8,
        )

        a2_quant, a2_scale = per_token_group_quant_fp8(
            gate, group_size=block_shape[1], dtype=torch.float8_e4m3fn
        )
    else:
        a2_quant = gate
        a2_scale = None
    nmt2 = triton.cdiv(cnt_max, cfg_g2["BLOCK_M"])
    grid2 = (E * triton.cdiv(H, cfg_g2["BLOCK_N"]) * nmt2,)
    _nopad_fused_moe_kernel[grid2](
        a2_quant,
        w2T,
        cache3,
        start,
        counts,
        None,
        None,
        a2_scale if fp8_quant else None,
        w2_scale if fp8_quant else None,
        a2_scale.stride(0) if fp8_quant else 0,
        a2_scale.stride(1) if fp8_quant else 0,
        w2_scale.stride(0) if fp8_quant else 0,
        w2_scale.stride(1) if fp8_quant else 0,
        w2_scale.stride(2) if fp8_quant else 0,
        numel,
        H,
        n_inter,
        E,
        gate.stride(0),
        gate.stride(1),
        w2T.stride(0),
        w2T.stride(1),
        w2T.stride(2),
        cache3.stride(0),
        cache3.stride(1),
        GATHER=False,
        NUM_M_TILES=nmt2,
        top_k=topk,
        FUSE_SILU=False,
        FP8_QUANT=fp8_quant,
        BLOCK_M=cfg_g2["BLOCK_M"],
        BLOCK_N=cfg_g2["BLOCK_N"],
        BLOCK_K=cfg_g2["BLOCK_K"],
        GROUP_M=cfg_g2["GROUP_M"],
        num_warps=cfg_g2["num_warps"],
        num_stages=cfg_g2["num_stages"],
    )

    _unpermute_kernel[(M, triton.cdiv(H, _REDUCE_BLOCK))](
        cache3, out, inv_perm, topk_weights, M, H, topk=topk, BLOCK=_REDUCE_BLOCK
    )
    _release_transposes_under_pressure()
    return out
