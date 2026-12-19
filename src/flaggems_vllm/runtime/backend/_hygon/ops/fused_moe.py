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

import flag_gems
import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size_no_tle
from flaggems_vllm.utils import has_triton_tle, pointwise_dynamic

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle as tle_api
        import triton.experimental.tle.language as tle

        _HAS_TLE = True
    except ImportError:
        tle_api = None
        tle = None
        _HAS_TLE = False
else:
    tle_api = None
    tle = None
    _HAS_TLE = False


_HYGON_TLE_SMALL_ALIGN_FEATURES = ("cumsum",)
_HYGON_TLE_SMALL_ALIGN_MAX_ROUTES = 128
_HYGON_TLE_SMALL_ALIGN_MAX_EXPERTS = 64


@triton.jit
def _hygon_moe_align_block_size_tle_small_grouped_kernel(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    NUM_ROUTES: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_EXPERT: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    NUM_SORTED: tl.constexpr,
    NUM_EXPERT_IDS: tl.constexpr,
):
    expert_offsets = tl.arange(0, BLOCK_EXPERT)
    expert_mask = expert_offsets < NUM_EXPERTS
    counts = tl.zeros((BLOCK_EXPERT,), dtype=tl.int32)
    for route_idx in tl.static_range(0, BLOCK_ROUTES):
        if route_idx < NUM_ROUTES:
            expert_id = tl.load(topk_ids_ptr + route_idx).to(tl.int32)
            counts += tl.where(expert_offsets == expert_id, 1, 0)

    aligned_counts = tl.cdiv(counts, BLOCK_SIZE_M) * BLOCK_SIZE_M
    starts, total_tokens = tle.cumsum(aligned_counts, 0)
    tl.store(num_tokens_post_pad_ptr, total_tokens)

    for off in tl.static_range(0, NUM_SORTED, 128):
        idx = off + tl.arange(0, 128)
        tl.store(sorted_token_ids_ptr + idx, NUM_ROUTES, mask=idx < NUM_SORTED)
    for off in tl.static_range(0, NUM_EXPERT_IDS, 128):
        idx = off + tl.arange(0, 128)
        tl.store(expert_ids_ptr + idx, 0, mask=idx < NUM_EXPERT_IDS)

    for block_idx in tl.static_range(0, MAX_BLOCKS):
        block_offset = block_idx * BLOCK_SIZE_M
        valid_block = expert_mask & (block_offset < aligned_counts)
        out_idx = starts // BLOCK_SIZE_M + block_idx
        tl.store(
            expert_ids_ptr + out_idx,
            expert_offsets,
            mask=valid_block & (out_idx < NUM_EXPERT_IDS),
        )

    ranks = tl.zeros((BLOCK_EXPERT,), dtype=tl.int32)
    for route_idx in tl.static_range(0, BLOCK_ROUTES):
        if route_idx < NUM_ROUTES:
            expert_id = tl.load(topk_ids_ptr + route_idx).to(tl.int32)
            is_expert = expert_offsets == expert_id
            rank = tl.sum(tl.where(is_expert, ranks, 0), 0)
            start = tl.sum(tl.where(is_expert, starts, 0), 0)
            tl.store(sorted_token_ids_ptr + start + rank, route_idx)
            ranks += tl.where(is_expert, 1, 0)


def _hygon_moe_align_block_size_tle_small_grouped(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None":
    """Small-route TLE align path using the TLE exclusive cumsum primitive."""
    if not _HAS_TLE or not hasattr(tle_api, "is_tle_supported"):
        return None
    if not tle_api.is_tle_supported(_HYGON_TLE_SMALL_ALIGN_FEATURES):
        return None
    # The TLE exclusive-cumsum path only maps the first 64 expert lanes
    # correctly; larger expert counts leave expert_ids unset for later
    # experts and must use the no-TLE align path.
    if num_experts > _HYGON_TLE_SMALL_ALIGN_MAX_EXPERTS:
        return None
    num_routes = topk_ids.numel()
    if num_routes > _HYGON_TLE_SMALL_ALIGN_MAX_ROUTES:
        return None
    max_num_tokens_padded = num_routes + num_experts * (block_size - 1)
    if num_routes < num_experts:
        max_num_tokens_padded = min(num_routes * block_size, max_num_tokens_padded)
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    numel_expert_ids = (max_num_tokens_padded + block_size - 1) // block_size
    expert_ids = torch.empty(
        (numel_expert_ids,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    _hygon_moe_align_block_size_tle_small_grouped_kernel[(1,)](
        topk_ids,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        NUM_ROUTES=num_routes,
        NUM_EXPERTS=num_experts,
        BLOCK_SIZE_M=block_size,
        BLOCK_EXPERT=triton.next_power_of_2(num_experts),
        BLOCK_ROUTES=triton.next_power_of_2(num_routes),
        MAX_BLOCKS=(num_routes + block_size - 1) // block_size,
        NUM_SORTED=max_num_tokens_padded,
        NUM_EXPERT_IDS=numel_expert_ids,
    )
    return sorted_ids, expert_ids, num_tokens_post_pad


@triton.jit
def _hygon_moe_sum_kernel(
    input_ptr,
    output_ptr,
    num_tokens,
    topk,
    hidden_size,
    input_stride_token,
    input_stride_topk,
    input_stride_hidden,
    output_stride_token,
    output_stride_hidden,
    BLOCK_SIZE: tl.constexpr,
):
    """moe_sum with a fixed config (no triton.autotune).

    The upstream kernel uses ``triton.autotune`` keyed on
    (hidden_size, topk); autotune re-runs at every process start and its
    probe results vary on Hygon DCU, causing small-batch latency to swing
    between runs. BLOCK_SIZE=1024/num_warps=8 was measured best for both
    decode (M<=16) and prefill (M=16384) on gfx936.
    """
    token_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    hidden_start = block_idx * BLOCK_SIZE
    hidden_offsets = hidden_start + tl.arange(0, BLOCK_SIZE)
    hidden_mask = hidden_offsets < hidden_size
    if token_idx >= num_tokens:
        return
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    input_base = input_ptr + token_idx * input_stride_token
    for expert_idx in range(topk):
        expert_ptr = input_base + expert_idx * input_stride_topk
        expert_data = tl.load(expert_ptr + hidden_offsets, mask=hidden_mask, other=0.0)
        acc += expert_data
    output_ptr_pos = output_ptr + token_idx * output_stride_token + hidden_offsets
    tl.store(
        output_ptr_pos,
        acc.to(tl.float16) if input_ptr.dtype.element_ty == tl.float16 else acc,
        mask=hidden_mask,
    )


def _hygon_moe_sum(input: torch.Tensor, output: torch.Tensor) -> None:
    num_tokens, topk, hidden_size = input.shape
    input_strides = input.stride()
    output_strides = output.stride()
    grid = (num_tokens, triton.cdiv(hidden_size, 1024))
    _hygon_moe_sum_kernel[grid](
        input,
        output,
        num_tokens,
        topk,
        hidden_size,
        input_strides[0],
        input_strides[1],
        input_strides[2],
        output_strides[0],
        output_strides[1],
        BLOCK_SIZE=1024,
        num_warps=8,
    )


logger = logging.getLogger(__name__)

# OCP MX quantization helpers (requires amd-quark)

OCP_MX_BLOCK_SIZE = 32
# H100/Qwen-style MoE tuning thresholds. GEMM tile changes become reliably
# positive from 4096 tokens; direct_sum is kept separate because it is a
# reduction-layout decision even though it currently shares the same cutoff.
MOE_GEMM_TUNING_MIN_TOKENS = 4096
# The generic GEMM2 "direct sum" path uses `tl.atomic_add` on bf16/fp16
# accumulators, which the Hygon DCU backend cannot select
# (AtomicLoadFAdd on v2bf16). Disable it and rely on moe_sum instead.
MOE_DIRECT_SUM_MIN_TOKENS = 1 << 60
_HALF_GEMM_TILE_M = 128
_HALF_GEMM_TILE_K = 64
_HALF_GEMM2_TILE_N = 256
_PLAIN_HALF_CONFIG_DTYPES = ("fp16", "bf16")
# INT8 W8A8 keeps the fused-SiLU GEMM1 below this token count: the extra
# silu launch dominates at decode sizes (measured Mixtral M=1: 0.56 ms fused
# vs 0.76 ms unfused), while prefill prefers the unfused 2N GEMM1 (measured
# Qwen 16384 tokens: 5.89 vs 6.03 ms). Mid-M wide GEMM1 (Mixtral 16..512
# tokens, N=28672) also loses ~15-20% with the fused GEMM1, so INT8 only
# fuses decode-sized chunks or narrow outputs.
_INT8_FUSED_SILU_MAX_TOKENS = 4096
_INT8_FUSED_SILU_DECODE_TOKENS = 4
_INT8_FUSED_SILU_MAX_N = 1024


@functools.lru_cache(maxsize=1)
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


@functools.lru_cache(maxsize=2)
def _qwen_w16a16_tuned_config(small_m: bool) -> dict[str, Any]:
    """Load the measured Qwen W16A16 tiling from the Hygon tune config."""
    from flaggems_vllm import runtime

    name = "hygon_fused_moe_qwen_small" if small_m else "hygon_fused_moe_qwen_large"
    configs = runtime.get_tuned_config(name)
    if not configs:
        raise RuntimeError(f"missing tuned config: {name}")
    triton_config = configs[0]
    tuned = dict(triton_config.kwargs)
    tuned["num_warps"] = triton_config.num_warps
    tuned["num_stages"] = triton_config.num_stages
    return tuned


def _apply_qwen_w16a16_tuning(
    config: dict[str, Any],
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: str | None,
    M: int,
    gemm_stage: str,
) -> dict[str, Any]:
    """Use the measured Qwen3.6-35B-A3B W16A16 tiling heuristic.

    These are prefill chunks (M >= 1024) with E=256, H=2048 and
    moe_intermediate_size 128 or 512. gemm1 and gemm2 share the same block M
    because moe_align_block_size builds one sorted layout for both stages.
    """
    if dtype not in ("bf16", "fp16") or M < 1024:
        return config
    if len(w1_shape) != 3 or len(w2_shape) != 3:
        return config
    E1, N1, K1 = w1_shape
    E2, H, intermediate = w2_shape
    if (
        E1 != 256
        or E2 != 256
        or H != 2048
        or K1 != 2048
        or top_k != 8
        or intermediate not in (128, 512)
        or N1 != 2 * intermediate
    ):
        return config

    tuned = dict(config)
    tuned.update(_qwen_w16a16_tuned_config(M < 4096))
    tuned.pop("PAIR_GATE_UP_DOT", None)
    return tuned


@functools.lru_cache(maxsize=2)
def _qwen_int8_tuned_config(intermediate: int) -> dict[str, Any]:
    """Load the measured Qwen INT8 W8A8 prefill tiling from the tune config."""
    from flaggems_vllm import runtime

    name = f"hygon_fused_moe_qwen_int8_large_i{intermediate}"
    configs = runtime.get_tuned_config(name)
    if not configs:
        raise RuntimeError(f"missing tuned config: {name}")
    triton_config = configs[0]
    tuned = dict(triton_config.kwargs)
    tuned["num_warps"] = triton_config.num_warps
    tuned["num_stages"] = triton_config.num_stages
    return tuned


def _apply_qwen_int8_tuning(
    config: dict[str, Any],
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: str | None,
    M: int,
) -> dict[str, Any]:
    """Use the measured Qwen3.6-35B-A3B INT8 W8A8 prefill tiling.

    Covers the M >= 4096 prefill chunks (E=256, H=2048, intermediate 128/512).
    The tiling was measured with the fused-SiLU GEMM1 off, matching
    ``_INT8_FUSED_SILU_MAX_TOKENS``.
    """
    if dtype != "int8_w8a8" or M < MOE_GEMM_TUNING_MIN_TOKENS:
        return config
    if len(w1_shape) != 3 or len(w2_shape) != 3:
        return config
    E1, N1, K1 = w1_shape
    E2, H, intermediate = w2_shape
    if (
        E1 != 256
        or E2 != 256
        or H != 2048
        or K1 != 2048
        or top_k != 8
        or intermediate not in (128, 512)
        or N1 != 2 * intermediate
    ):
        return config

    tuned = dict(config)
    tuned.update(_qwen_int8_tuned_config(intermediate))
    tuned.pop("PAIR_GATE_UP_DOT", None)
    return tuned


def _apply_small_m_tuning(
    config: dict[str, Any],
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: str | None,
    M: int,
    gemm_stage: str,
) -> dict[str, Any]:
    """Use the measured Mixtral/DeepSeek small-M tiling heuristic."""
    if dtype not in ("bf16", "fp16") or M > 64:
        return config
    if len(w1_shape) != 3 or len(w2_shape) != 3:
        return config
    E1, N1, K1 = w1_shape
    E2, H, intermediate = w2_shape
    is_mixtral = (
        E1 == 8
        and E2 == 8
        and H == 4096
        and K1 == 4096
        and intermediate == 14336
        and top_k == 2
        and N1 == 2 * intermediate
    )
    is_deepseek = (
        E1 == 256
        and E2 == 256
        and H == 7168
        and K1 == 7168
        and intermediate == 2048
        and top_k == 8
        and N1 == 2 * intermediate
    )
    if not (is_mixtral or is_deepseek):
        return config

    tuned = dict(config)
    if gemm_stage == "gemm1":
        tuned.update(BLOCK_SIZE_N=64, BLOCK_SIZE_K=128)
    else:
        tuned.update(BLOCK_SIZE_N=64, BLOCK_SIZE_K=64)
    tuned.pop("PAIR_GATE_UP_DOT", None)
    return tuned


@functools.lru_cache(maxsize=1)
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
    config = _apply_qwen_w16a16_tuning(
        config,
        w1_shape,
        w2_shape,
        top_k,
        dtype,
        M,
        gemm_stage,
    )
    config = _apply_qwen_int8_tuning(
        config,
        w1_shape,
        w2_shape,
        top_k,
        dtype,
        M,
    )
    config = _apply_small_m_tuning(
        config,
        w1_shape,
        w2_shape,
        top_k,
        dtype,
        M,
        gemm_stage,
    )
    if return_is_embedded:
        return config, False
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
    """Default Triton config for fused MoE kernel.

    Heuristic selection aligned with vLLM v0.17.0 defaults, tuned on H20/H100.
    Key insight: for high-expert-count MoE (e.g. DeepSeek-V3 E=256), each
    expert sees very few tokens, so small BLOCK_SIZE_M (16) is critical.
    """
    is_fp8_blockwise = dtype == "fp8_w8a8" and block_shape is not None
    if gemm_stage not in ("gemm1", "gemm2"):
        raise ValueError(f"Unsupported MoE GEMM stage: {gemm_stage}")

    if is_fp8_blockwise:
        avg_tokens_per_expert = M * max(topk, 1) // max(E, 1)
        is_large_m = M >= 16384
        if avg_tokens_per_expert <= 16:
            block_m = 16
        elif avg_tokens_per_expert <= 32:
            block_m = 32
        elif avg_tokens_per_expert <= 64 or not is_large_m:
            block_m = 64
        else:
            block_m = 128

        config = {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_shape[0],
            "BLOCK_SIZE_K": block_shape[1],
            "GROUP_SIZE_M": 8 if (is_large_m and avg_tokens_per_expert > 16) else 1,
            "num_warps": 8 if (is_large_m and block_m > 32) else 4,
            "num_stages": 4 if M >= 1024 else 3,
            # H20: swap_ab puts the larger N dim on the wgmma M-axis, a measured
            # win on H20 for small token tiles (block_m<=32) but a regression for
            # large tiles (e.g. 16k/32k-token prefill), so gate on both.
        }
    elif dtype in _PLAIN_HALF_CONFIG_DTYPES:
        # Routed rows per expert drives block_m.  Each token contributes topk
        # rows to the expert-sorted GEMM input, so M * topk / E is the relevant
        # density for high-expert-count MoE routing.
        routed_tokens_per_expert = M * max(topk, 1) // max(E, 1)
        tokens_per_expert = M // max(E, 1)

        if routed_tokens_per_expert <= 16:
            block_m = 16
        elif routed_tokens_per_expert <= 64:
            block_m = 64
        else:
            block_m = 128

        if tokens_per_expert > 128:
            group_m = 16
        elif tokens_per_expert > 32:
            group_m = 8
        else:
            group_m = 1

        block_k = 128 if M <= 64 else 64

        if N >= 4096:
            block_n = 128 if M <= 128 else 256
        else:
            block_n = 64 if M <= 64 else 128

        can_use_gemm_fast_path = (
            enable_gemm_fast_path
            and M >= MOE_GEMM_TUNING_MIN_TOKENS
            and block_m == _HALF_GEMM_TILE_M
            and block_k == _HALF_GEMM_TILE_K
        )

        use_gemm2_fast_path = (
            gemm_stage == "gemm2"
            and can_use_gemm_fast_path
            and N % _HALF_GEMM2_TILE_N == 0
        )
        use_gemm1_fast_path = (
            gemm_stage == "gemm1" and can_use_gemm_fast_path and N % block_n == 0
        )

        if gemm_stage == "gemm2" and enable_gemm_fast_path:
            block_n = (
                _HALF_GEMM2_TILE_N if use_gemm2_fast_path else (64 if M <= 64 else 128)
            )

        # Prefer 4 warps for small tiles; only use 8 for large M
        num_warps = 4 if M <= 128 else 8
        num_stages = 3

        if use_gemm1_fast_path:
            group_m = 1
            num_stages = 4
        elif use_gemm2_fast_path:
            group_m = 2
            num_stages = 4

        smem_per_stage = (block_m * block_k + block_k * block_n) * 2
        while num_stages > 2 and smem_per_stage * num_stages > 200_000:
            num_stages -= 1

        config = {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": group_m,
            "num_warps": num_warps,
            "num_stages": num_stages,
        }
        if use_gemm1_fast_path:
            config["PAIR_GATE_UP_DOT"] = True
    else:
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
        elif M <= 64:
            block_k = 128
        else:
            block_k = 64

        if tokens_per_expert > 128:
            group_m = 16
        elif tokens_per_expert > 32:
            group_m = 8
        else:
            group_m = 1

        # Prefer 4 warps for small tiles; only use 8 for large M
        num_warps = 4 if M <= 128 else 8
        num_stages = 3

        smem_per_stage = (block_m * block_k + block_k * block_n) * 2
        while num_stages > 2 and smem_per_stage * num_stages > 200_000:
            num_stages -= 1

        config = {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": group_m,
            "num_warps": num_warps,
            "num_stages": num_stages,
        }

    # ------------------------------------------------------------------
    # Hygon DCU adjustments (gfx936):
    #   1. The hardware shared-memory limit is 64KB; generic H20/H100-tuned
    #      configs (e.g. BLOCK_SIZE_M=128 with 3 stages requiring ~147KB)
    #      must be shrunk. Reduce num_stages -> BLOCK_SIZE_K -> BLOCK_SIZE_N
    #      -> BLOCK_SIZE_M in that order.
    #   2. Qwen3.6-35B-A3B real-workload tuning (E=256, top_k=8):
    #      hidden=2048, intermediate=1024 (TP=1) / 256 (TP=4).
    #      get_default_config(M, E, N, K, ...) is called with the GEMM's B
    #      matrix dims: GEMM1 has B=(E, 2*intermediate, hidden), GEMM2 has
    #      B=(E, hidden, intermediate). So GEMM1: N=2*intermediate
    #      (2048 or 512), K=hidden=2048; GEMM2: N=hidden=2048,
    #      K=intermediate (1024 or 256).
    # ------------------------------------------------------------------
    block_m = config.get("BLOCK_SIZE_M", 128)
    block_n = config.get("BLOCK_SIZE_N", 128)
    block_k = config.get("BLOCK_SIZE_K", 64)
    num_stages = config.get("num_stages", 3)

    # V2: large-M TP1 GEMM2 (K=1024) keeps BLOCK_SIZE_K=64 even though the
    # resulting smem (98304B) exceeds the nominal 64KB limit: measured 7%
    # faster than the BK=32 fallback on gfx936, and 98304B smem kernels
    # compile and run fine (same as mid-M GEMM1 BN=256).
    keep_bk64 = gemm_stage == "gemm2" and M > 4096 and K == 1024

    def _calc_smem():
        return (block_m * block_k + block_k * block_n) * 2 * num_stages

    if _calc_smem() > 65536 and num_stages > 2:
        num_stages = 2
    if _calc_smem() > 65536 and block_k > 32 and not keep_bk64:
        block_k = 32
    if _calc_smem() > 65536 and block_n > 128:
        block_n = 128
    if _calc_smem() > 65536 and block_m > 64:
        block_m = 64
    if _calc_smem() > 65536 and block_n > 64:
        block_n = 64
    if _calc_smem() > 65536 and block_m > 32:
        block_m = 32
    config["BLOCK_SIZE_M"] = block_m
    config["BLOCK_SIZE_N"] = block_n
    config["BLOCK_SIZE_K"] = block_k
    config["num_stages"] = num_stages

    is_qwen3_6 = (
        dtype in _PLAIN_HALF_CONFIG_DTYPES
        and E == 256
        and topk == 8
        and (
            (gemm_stage == "gemm1" and K == 2048 and N in (2048, 512))
            or (gemm_stage == "gemm2" and N == 2048 and K in (1024, 256))
        )
    )
    if is_qwen3_6:
        # Decode (M small) is latency/bandwidth-bound, prefill (M large) is
        # compute-bound. num_stages=2 matches vLLM's small-batch choice.
        #
        # V2 tuning (measured on gfx936, vs vLLM Triton fused_moe):
        #  - GEMM1 PAIR_GATE_UP_DOT: single-pass gate+up dot wins for small
        #    batches (fewer K-loop passes / A re-reads), but the wider 2N dot
        #    loses register pressure battles at mid M (224-464). M>=4096
        #    (prefill) keeps PAIR.
        #  - GEMM2 BLOCK_SIZE_K=128 (K=1024, mid M): halves the K-loop and
        #    A re-reads, +3~4% at M=224/352/464/1036. Hurts N=256 (TP=4)
        #    GEMM2 (K=256) and exceeds 64KB smem at large M.
        if gemm_stage == "gemm1":
            # PAIR (single-pass gate+up dot) measured wins on gfx936 only
            # for: decode M<=2 TP=4 (N=512, narrow dot), and prefill
            # M>=4096. Mid-M TP=1 (64<M<4096, N=2*intermediate=2048) loses
            # registers with the 2N-wide dot; TP=4 mid-M keeps pair.
            if N == 512 and M <= 2:
                config["PAIR_GATE_UP_DOT"] = True
            elif N == 512 and M == 8:
                config["BLOCK_SIZE_N"] = 128
            elif N == 512 and M == 16:
                config["num_warps"] = 2
            elif not (M <= 64 or (M < 4096 and N == 2048)):
                config["PAIR_GATE_UP_DOT"] = True
        if gemm_stage == "gemm2" and K == 256:
            # TP4 GEMM2 (K=256) tuning (cudagraph-measured):
            # M=8 -> BN=128; M=16 -> W4/BK=128 (vLLM single-pass config,
            # part of the M=16 unfused setup: 0.928 -> 0.977); BK=64 for
            # every other M (+1% at M=4108, +3.7% at 13422, +4.6% at
            # 16384 vs BK=32).
            if M == 8:
                config["BLOCK_SIZE_N"] = 128
            elif M == 16:
                config["num_warps"] = 4
                config["BLOCK_SIZE_K"] = 128
            if M != 16:
                config["BLOCK_SIZE_K"] = 64
        # V2: wider GEMM1 N-tile wins on gfx936 for mid-M TP=1 (measured
        # +2~3% at M=464/1036/2048; smem 81920 compiles and runs fine).
        if gemm_stage == "gemm1" and N == 2048 and 224 <= M <= 2048:
            config["BLOCK_SIZE_N"] = 256
        # V2: mid-M TP=1 GEMM1 BK=128 (with BN=128) halves the two-pass
        # K-loop iterations (2048/128=16 vs 32 per pass): +18~19% at
        # M=224/352/464 (1.04-1.06 -> 1.23-1.25).
        if gemm_stage == "gemm1" and N == 2048 and 64 < M < 4096:
            config["BLOCK_SIZE_K"] = 128
            config["BLOCK_SIZE_N"] = 128
        # V2: mid-M TP=4 GEMM1 (N=512) BK=128 with BN=64: +6~8% at
        # M=224/352/464 (smem 65536 exactly fits).
        if gemm_stage == "gemm1" and N == 512 and 64 < M < 4096:
            config["BLOCK_SIZE_K"] = 128
            config["BLOCK_SIZE_N"] = 64
        if M < 16:
            config["BLOCK_SIZE_M"] = min(config["BLOCK_SIZE_M"], 32)
            config["num_warps"] = 4
        # TP4 large M: 16 warps for the BM128 tile measured +12-13% on
        # gfx936 (M=4108: 1.02->1.15, 13422: 1.07->1.21, 16384: 1.10->1.24).
        if (N == 512 or K == 256) and M > 4096:
            config["num_warps"] = 16
        elif M == 16:
            # TP4 unfused single-pass setup (see fusion note): BM=16/W4
            # matches vLLM's M=16 config (0.928 -> 0.977 cudagraph).
            config["BLOCK_SIZE_M"] = 16
            config["num_warps"] = 4
        elif M <= 128:
            config["BLOCK_SIZE_M"] = 32
            config["num_warps"] = 4
        elif M <= 1024:
            config["BLOCK_SIZE_M"] = 64
            config["num_warps"] = 8
        elif M <= 4096:
            config["BLOCK_SIZE_M"] = max(config["BLOCK_SIZE_M"], 64)
            config["num_warps"] = 8
        else:
            config["BLOCK_SIZE_M"] = max(config["BLOCK_SIZE_M"], 64)
            config["num_warps"] = 8
        if M <= 4096:
            config["num_stages"] = 2

    return config


def _get_config_dtype_str(
    dtype: Optional[torch.dtype] = None,
    use_fp8_w8a8: bool = False,
    use_fp8_w8a16: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
) -> str | None:
    """Return dtype string for kernel config lookup."""
    if use_fp8_w8a8:
        return "fp8_w8a8"
    elif use_fp8_w8a16:
        return "fp8_w8a16"
    elif use_int8_w8a8:
        # Floating input activations are quantized inside fused_experts_impl.
        # Do not select plain-half GEMM paths, which do not apply INT8 scales.
        return "int8_w8a8"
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
        if A.ndim == 2 and A.stride(-1) == 1:
            from flaggems_vllm.ops.per_token_group_quant_fp8 import (
                per_token_group_quant_fp8,
            )

            return per_token_group_quant_fp8(
                A,
                group_size=block_k,
                eps=eps,
                dtype=fp8_dtype,
                column_major_scales=False,
                scale_ue8m0=False,
            )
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
        A_q, scale = _int8_quantize_per_token_triton(A.reshape(-1, A.size(-1)))
        return A_q.reshape(A.shape), scale.reshape(A.shape[:-1] + (1,))

    else:
        assert A_scale is not None, "int8 per-tensor requires A_scale"
        scale = A_scale.float().view(1, 1) if A_scale.numel() == 1 else A_scale.float()
        A_q = (A.float() / scale).round().clamp(int8_min, int8_max).to(torch.int8)
        return A_q, A_scale


# Widest row the single-pass quantizer keeps resident in registers; wider
# rows take the two-pass kernel instead.
_INT8_QUANT_MAX_SINGLE_PASS_K = 8192


@triton.jit
def _round_to_int8_even(x):
    """Portable round-to-nearest-even for the bounded INT8 quotient."""
    # Clamp before rounding so the endpoints and Inf are handled explicitly;
    # for finite inputs this agrees with rounding first, half-way cases
    # included.  A NaN quotient only arises from a NaN input row, where the
    # scale is NaN too, so the quantized value is reported as zero.
    x = tl.where(x == x, x, 0.0)
    x = tl.minimum(tl.maximum(x, -128.0), 127.0)
    floor_x = tl.floor(x)
    fraction = x - floor_x
    odd = (floor_x.to(tl.int32) & 1) != 0
    rounded = floor_x + ((fraction > 0.5) | ((fraction == 0.5) & odd)).to(tl.float32)
    return rounded.to(tl.int8)


@triton.jit
def _per_token_int8_values(x, valid, storage_dtype: tl.constexpr):
    """Per-row dynamic INT8 scale and quantized values, computed in FP32."""
    x = x.to(tl.float32)
    amax = tl.max(tl.where(valid, tl.abs(x), 0.0), axis=0)
    # tl.max ignores NaN, so recover propagation explicitly: this term is zero
    # for finite rows and NaN when any valid lane holds NaN.
    nan_term = tl.sum(tl.where(valid & (x != x), x, 0.0), axis=0)
    # Form the literal in FP32 first. Triton's low-precision tl.full can
    # underflow this BF16 clamp constant on the target compiler.
    eps = tl.full((), 1e-10, tl.float32).to(storage_dtype).to(tl.float32)
    amax = tl.maximum(amax, eps)
    amax += nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    # Round-to-nearest division rather than Triton's default approximate
    # reciprocal, which can land on the wrong side of an INT8 half-way point.
    return _round_to_int8_even(tl.div_rn(x, scale)), scale


@triton.jit
def _int8_quantize_per_token_kernel(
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
    q, scale = _per_token_int8_values(x, valid, input_ptr.dtype.element_ty)
    tl.store(output_ptr + row * K + cols, q, valid)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _int8_quantize_per_token_wide_kernel(
    input_ptr,
    output_ptr,
    scale_ptr,
    K,
    stride_im,
    stride_ik,
    BLOCK_K: tl.constexpr,
):
    """Two-pass variant for rows too wide to hold in one block.

    Reduces over K, then re-reads the row to divide.  Same arithmetic as the
    single-pass kernel; it just cannot keep the row resident between passes.
    """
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
        q = _round_to_int8_even(tl.div_rn(x, scale))
        tl.store(output_ptr + row * K + cols, q, valid)


def _int8_quantize_per_token_triton(
    A: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stride-aware 2D dynamic INT8 quantizer; one program per input row."""
    assert A.ndim == 2, f"per-token INT8 quant expects a 2D input, got {A.ndim}D"
    assert A.dtype in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ), f"unsupported per-token INT8 quant input dtype {A.dtype}"
    M, K = A.shape
    assert K > 0, f"per-token INT8 quant needs a non-empty row, got K={K}"
    A_q = torch.empty((M, K), device=A.device, dtype=torch.int8)
    scale = torch.empty((M, 1), device=A.device, dtype=torch.float32)
    if M:
        if K <= _INT8_QUANT_MAX_SINGLE_PASS_K:
            _int8_quantize_per_token_kernel[(M,)](
                A,
                A_q,
                scale,
                K,
                A.stride(0),
                A.stride(1),
                BLOCK_K=triton.next_power_of_2(K),
                num_warps=4 if K <= 2048 else 8,
            )
        else:
            # Wider than one block: reduce and divide in two passes.
            _int8_quantize_per_token_wide_kernel[(M,)](
                A,
                A_q,
                scale,
                K,
                A.stride(0),
                A.stride(1),
                BLOCK_K=_INT8_QUANT_MAX_SINGLE_PASS_K,
                num_warps=8,
            )
    return A_q, scale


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
                    else:
                        accumulator += tl.dot(a, b)
            else:
                accumulator += tl.dot(a, b)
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

    pair_gate_up_dot = config.pop("PAIR_GATE_UP_DOT", False)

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
        use_int8_w8a8=use_int8_w8a8,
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
        # try_get_optimal_moe_config is lru_cached: block_shape must be
        # hashable (list would raise TypeError: unhashable type).
        block_shape=tuple(block_shape) if block_shape is not None else None,
        E=E,
        return_is_embedded=True,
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

    direct_sum_supported = is_plain_half_config or is_fp8_blockwise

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
            tle_small = None
            if expert_map is None:
                tle_small = _hygon_moe_align_block_size_tle_small_grouped(
                    curr_topk_ids,
                    base_config["BLOCK_SIZE_M"],
                    global_num_experts,
                )
            if tle_small is not None:
                sorted_token_ids, expert_ids, num_tokens_post_padded = tle_small
            else:
                sorted_token_ids, expert_ids, num_tokens_post_padded = (
                    moe_align_block_size_no_tle(
                        curr_topk_ids,
                        base_config["BLOCK_SIZE_M"],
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

        # 1. Extract a unified boolean flag for GEMM1 fusion and select config.
        # (naive path also fuses: saves a silu_and_mul launch, measured win
        # on Hygon DCU in launch mode). Cudagraph-measured exceptions (vLLM
        # structure wins): TP=4 M<=2 (N=256), M=2, and M=16 TP4 (unfused
        # single-pass 2N GEMM1 + separate silu + BM16/W4 + gemm2 BK128:
        # 0.928 -> 0.977).
        # Fused SiLU for plain half configs, and for INT8 W8A8 below
        # _INT8_FUSED_SILU_MAX_TOKENS when the chunk is decode-sized or the
        # GEMM1 output is narrow. Measured on benchmark/test_fused_moe_int8.py:
        # fused wins at M<=4 and for Qwen N=256/1024; it loses for wide
        # GEMM1 at mid M (Mixtral 16..512 tokens). FP8 stays unfused: fused
        # GEMM1 halves N_out (single-pass 2N), which halves the grid and
        # starves the GPU at small M.
        int8_small_m_fused_silu = (
            config_dtype == "int8_w8a8"
            and tokens_in_chunk < _INT8_FUSED_SILU_MAX_TOKENS
            and (
                tokens_in_chunk <= _INT8_FUSED_SILU_DECODE_TOKENS
                or N <= _INT8_FUSED_SILU_MAX_N
            )
        )
        fuse_silu_eligible = is_plain_half_config or int8_small_m_fused_silu
        do_fuse_silu = can_use_fused_silu and fuse_silu_eligible
        if fuse_silu_eligible and (
            (tokens_in_chunk <= 2 and (N <= 512 or tokens_in_chunk == 2))
            or (tokens_in_chunk == 16 and N <= 512)
            or (tokens_in_chunk >= 8192 and N == 2048)
        ):
            # TP1 huge M (>=8192): unfused single-pass 2N GEMM1 + separate
            # silu measured +1.4~1.6% (3-round stable) vs fused PAIR;
            # vLLM's narrower dot partitioning wins at this scale.
            do_fuse_silu = False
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
            _hygon_moe_sum(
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
