# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused vLLM SiLU/multiply and per-token group-128 FP8 quantization."""

import math
import os
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from packaging.version import Version

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils.device_info import kernel_supports_fp8_e4m3


@lru_cache(maxsize=1)
def _legacy_silu():
    # Before 0.24 the up input was multiplied directly, preserving negative
    # zero. Standalone installs use the configurable activation semantics.
    try:
        return Version(distribution("vllm").version).release[:2] < (0, 24)
    except PackageNotFoundError:
        return False


@lru_cache(maxsize=None)
def _default_ue8m0(device):
    if runtime.device.vendor_name != "nvidia":
        return False
    capability = torch_device_fn.get_device_capability(device)
    if capability != (9, 0) and capability[0] != 10:
        return False
    if not all(
        int(os.getenv(key, "1"))
        for key in ("VLLM_USE_DEEP_GEMM", "VLLM_USE_DEEP_GEMM_E8M0")
    ):
        return False
    if find_spec("deep_gemm") is not None:
        return True
    # Some wheels bundle DeepGEMM instead of installing it separately.
    try:
        files = distribution("vllm").files or ()
    except PackageNotFoundError:
        return False
    return any(path.parts[-2:] == ("deep_gemm", "__init__.py") for path in files)


def _input_beta(beta):
    # The legacy SiLU kernel does not add +0 to the up input. Adding -0
    # also leaves the zero sign unchanged.
    if beta == 0.0 and (math.copysign(1.0, beta) < 0 or _legacy_silu()):
        return None
    return beta


def _launch_platform_fp8(
    input, output, scales, ue, eps, clamp_limit, group_size, alpha, beta
):
    m, n = input.shape
    _silu_mul_quant_kernel[lambda meta: (m // meta["BLOCK_M"], n // (2 * group_size))](
        input,
        output,
        scales,
        m,
        n // 2,
        eps,
        clamp_limit if clamp_limit is not None else 0.0,
        str(input.dtype),
        ue,
        clamp_limit is not None,
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        GROUP_SIZE=group_size,
        ALPHA=alpha,
        BETA=beta,
    )


def _validate_and_allocate(input, output, use_ue8m0, group_size):
    """Validate metadata only; this helper never computes or copies tensor data."""
    # Keep vLLM's rank/divisibility assertions and their exception types.
    assert input.ndim == 2
    if output is not None:
        assert output.ndim == 2
    m, n = input.shape
    assert group_size > 0 and group_size & (group_size - 1) == 0
    assert m % group_size == 0 and m % 8 == 0
    assert n % (2 * group_size) == 0
    if not input.is_contiguous():
        raise NotImplementedError("input must be contiguous")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError("input must have float16, bfloat16, or float32 dtype")
    if input.device.type == "cpu":
        raise NotImplementedError("FP8 quantization requires a supported accelerator")
    if use_ue8m0 is None:
        use_ue8m0 = _default_ue8m0(input.device)
    if output is None:
        output = torch.empty(
            (m, n // 2), dtype=torch.float8_e4m3fn, device=input.device
        )
    else:
        if output.shape != (m, n // 2):
            raise ValueError("output shape must be [M, N // 2]")
        if output.device != input.device:
            raise ValueError("output must be on the input device")
        if not output.is_contiguous():
            raise NotImplementedError("output must be contiguous")
        if input.numel():
            input_start = input.data_ptr()
            output_start = output.data_ptr()
            input_end = input_start + input.numel() * input.element_size()
            output_end = output_start + output.numel() * output.element_size()
            if input_start < output_end and output_start < input_end:
                raise ValueError("input and output must not overlap")
    scales = torch.empty(
        (n // (2 * group_size), m), dtype=torch.float32, device=input.device
    ).transpose(0, 1)
    return output, scales, use_ue8m0


def _needs_general_quantization(output, use_ue8m0, eps, clamp_limit):
    """Select native output conversion; vendor FP8 paths keep software encoding."""
    if output.dtype != torch.float8_e4m3fn:
        return True
    return runtime.device.vendor_name == "nvidia" and (
        not isinstance(use_ue8m0, bool)
        or not math.isfinite(eps)
        or eps <= 0
        or (
            clamp_limit is not None
            and (not math.isfinite(clamp_limit) or clamp_limit < 0)
        )
    )


@triton.jit
def _gated_product(
    gate, up, clamp, HAS_CLAMP: tl.constexpr, ALPHA: tl.constexpr, BETA: tl.constexpr
):
    dtype: tl.constexpr = gate.dtype
    if HAS_CLAMP:
        gate = tl.minimum(gate.to(tl.float32), clamp).to(dtype)
        up = tl.clamp(up.to(tl.float32), -clamp, clamp).to(dtype)
    if BETA is not None:
        if BETA == 0.0:
            up = tl.where(up == 0.0, 0.0, up).to(dtype)
        else:
            up = (up.to(tl.float32) + BETA).to(dtype)
    gate = gate.to(tl.float32)
    silu = (gate / (1.0 + tl.exp(-gate * ALPHA))).to(dtype)
    return (silu * up).to(tl.float32)


def _prune_silu_rows(configs, named_args, **kwargs):
    return [
        config for config in configs if named_args["M"] % config.kwargs["BLOCK_M"] == 0
    ]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("silu_mul_per_token_group_quant_fp8_colmajor"),
    key=[
        "M",
        "K",
        "DTYPE",
        "USE_UE8M0",
        "HAS_CLAMP",
        "FP8_MAX",
        "GROUP_SIZE",
    ],
    prune_configs_by={"early_config_prune": _prune_silu_rows},
    use_cuda_graph=True,
)
@triton.jit(do_not_specialize=["eps", "clamp_limit"])
def _silu_mul_quant_kernel(
    X,
    Q,
    S,
    M: tl.constexpr,
    K: tl.constexpr,
    eps,
    clamp_limit,
    DTYPE: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FP8_MAX: tl.constexpr = 448.0,
    GROUP_SIZE: tl.constexpr = 128,
    ALPHA: tl.constexpr = 1.0,
    BETA: tl.constexpr = None,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    cols = group * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    offsets = rows[:, None] * (2 * K) + cols[None, :]
    gate = tl.load(X + offsets)
    up = tl.load(X + offsets + K)
    values = _gated_product(gate, up, clamp_limit, HAS_CLAMP, ALPHA, BETA)
    absmax = tl.maximum(tl.max(tl.abs(values), axis=1), eps)
    scales = absmax * (1.0 / FP8_MAX)
    if USE_UE8M0:
        scales = tl.exp2(tl.ceil(tl.log2(scales)))
    quantized = tl.clamp(values / scales[:, None], -FP8_MAX, FP8_MAX)
    tl.store(Q + rows[:, None] * K + cols[None, :], quantized.to(Q.dtype.element_ty))
    tl.store(S + group * M + rows, scales)


@triton.jit(do_not_specialize=["CLAMP"])
def _silu_mul_quant_tile(
    X,
    Q,
    S,
    M: tl.constexpr,
    N: tl.constexpr,
    EPS: tl.constexpr,
    CLAMP,
    HAS_CLAMP: tl.constexpr,
    UE: tl.constexpr,
    BR: tl.constexpr,
    BG: tl.constexpr,
    VENDOR: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    INDEX64: tl.constexpr = False,
):
    # The host proves full tiles and selects the required offset width.
    # Axes are independent rows, adjacent groups, and each 128-value reduction.
    row_pid = tl.program_id(0)
    group_pid = tl.program_id(1)
    if INDEX64:
        row_pid = row_pid.to(tl.int64)
        group_pid = group_pid.to(tl.int64)
    rows = row_pid * BR + tl.arange(0, BR)
    groups = group_pid * BG + tl.arange(0, BG)
    cols = groups[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    offsets = rows[:, None, None] * N + cols[None, :, :]
    gate = tl.load(X + offsets)
    up = tl.load(X + offsets + N // 2)
    y = _gated_product(gate, up, CLAMP, HAS_CLAMP, ALPHA, BETA)
    amax = tl.maximum(tl.max(tl.abs(y), axis=2), EPS)
    scale = amax * (1.0 / 448.0)
    if UE:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    # On the small NVIDIA tile path, a normal power-of-two scale has an exact
    # FP32 reciprocal; this avoids per-value division without changing rounding.
    if (
        (
            VENDOR == "metax"
            or VENDOR == "thead"
            or VENDOR == "mthreads"
            or (VENDOR == "nvidia" and M <= 2048 and N >= 2048)
        )
        and UE
        and (VENDOR == "thead" or BR * BG > 1)
        and EPS >= 7.888609052210118e-31
        and EPS <= 3.4028234663852886e38
    ):
        normalized = y * (1.0 / scale)[:, :, None]
    else:
        normalized = y / scale[:, :, None]
    quant = tl.clamp(normalized, -448.0, 448.0)
    if VENDOR == "nvidia" or VENDOR == "mthreads":
        q = quant.to(Q.dtype.element_ty)
    else:
        # Native E4M3FN conversion is unavailable on these vendor backends.
        # Encode finite clamped values, then restore the NaN mask and zero sign.
        isnan = quant != quant
        safe = tl.where(isnan, 0.0, quant)
        b = safe.to(tl.uint32, bitcast=True)
        a = b & 0x7FFFFFFF
        t = a - 0x3C000000
        t += 0x0007FFFF + ((t >> 20) & 1)
        normal = t >> 20
        sub = (a.to(tl.float32, bitcast=True) * 512.0 + 8388608.0).to(
            tl.uint32, bitcast=True
        ) - 0x4B000000
        encoded = (tl.where(a >= 0x3C800000, normal, sub) | ((b >> 24) & 0x80)).to(
            tl.uint8
        )
        if (
            VENDOR == "metax"
            and UE
            and BR * BG > 1
            and EPS >= 7.888609052210118e-31
            and EPS <= 3.4028234663852886e38
        ):
            sign = ((y.to(tl.uint32, bitcast=True) >> 24) & 0x80).to(tl.uint8)
            encoded = tl.where(quant == 0.0, encoded | sign, encoded)
        sign = ((quant.to(tl.uint32, bitcast=True) >> 24) & 0x80).to(tl.uint8)
        encoded = tl.where(isnan, sign | 0x7F, encoded).to(tl.uint8)
        q = encoded.to(Q.dtype.element_ty, bitcast=True)
    tl.store(Q + rows[:, None, None] * (N // 2) + cols[None, :, :], q)
    tl.store(S + groups[None, :] * M + rows[:, None], scale)


def _prune_silu_tiles(configs, named_args, **kwargs):
    """Only launch full tiles; do not encode benchmark shapes in dispatch."""
    m, n = named_args["M"], named_args["N"]
    groups = n // (2 * named_args["GROUP_SIZE"])
    return [
        config
        for config in configs
        if m % config.kwargs["BR"] == 0
        and groups % config.kwargs["BG"] == 0
        and config.kwargs["BR"] * config.kwargs["BG"] <= 64
    ]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("silu_mul_per_token_group_quant_fp8_tile_default"),
    flagtune_op_name="silu_mul_per_token_group_quant_fp8_colmajor",
    flagtune_expand_op_name="silu_mul_per_token_group_quant_fp8_tile",
    key=[
        "M",
        "N",
        "DTYPE",
        "UE",
        "HAS_CLAMP",
        "DEVICE_NAME",
        "GROUP_SIZE",
    ],
    prune_configs_by={"early_config_prune": _prune_silu_tiles},
    use_cuda_graph=True,
    rep=30,
)
@triton.jit(do_not_specialize=["CLAMP"])
def _silu_mul_quant_tile_nvidia(
    X,
    Q,
    S,
    M: tl.constexpr,
    N: tl.constexpr,
    EPS: tl.constexpr,
    CLAMP,
    HAS_CLAMP: tl.constexpr,
    UE: tl.constexpr,
    DTYPE: tl.constexpr,
    DEVICE_NAME: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BR: tl.constexpr,
    BG: tl.constexpr,
):
    _silu_mul_quant_tile(
        X,
        Q,
        S,
        M,
        N,
        EPS,
        CLAMP,
        HAS_CLAMP,
        UE,
        BR,
        BG,
        "nvidia",
        GROUP_SIZE,
        ALPHA,
        BETA,
    )


def silu_mul_per_token_group_quant_fp8_colmajor(
    input: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    use_ue8m0: Optional[bool] = None,
    eps: float = 1e-10,
    clamp_limit: Optional[float] = None,
    group_size: int = 128,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize the gated product with per-token groups of ``group_size``.

    ``alpha`` scales the sigmoid argument and ``beta`` shifts the up input. Output
    defaults to E4M3FN. A supplied output keeps its dtype. Scales are FP32
    with column-major layout. UE8M0 rounds them up to powers of two.
    With ``use_ue8m0=None``, infer the default from the device, DeepGEMM
    installation and environment flags.
    Forward inference only; noncontiguous input/output is unsupported. This
    generic launch supports NVIDIA SM90+; other vendors need their override.
    """
    if runtime.device.vendor_name != "nvidia" or not kernel_supports_fp8_e4m3():
        raise NotImplementedError(
            "this kernel requires NVIDIA SM90+ or a vendor override"
        )
    output, scales, use_ue8m0 = _validate_and_allocate(
        input, output, use_ue8m0, group_size
    )
    m, n = input.shape
    if not input.numel():
        return output, scales
    beta = _input_beta(beta)
    with torch_device_fn.device(input.device):
        if (
            input.dtype == torch.float32
            or input.numel() >= 2**31
            or _needs_general_quantization(output, use_ue8m0, eps, clamp_limit)
        ):
            _launch_platform_fp8(
                input,
                output,
                scales,
                use_ue8m0,
                eps,
                clamp_limit,
                group_size,
                alpha,
                beta,
            )
            return output, scales
        _silu_mul_quant_tile_nvidia[
            lambda meta: (m // meta["BR"], n // (2 * group_size * meta["BG"]))
        ](
            input,
            output,
            scales,
            m,
            n,
            eps,
            clamp_limit if clamp_limit is not None else 0.0,
            clamp_limit is not None,
            use_ue8m0,
            str(input.dtype),
            torch.cuda.get_device_name(input.device),
            group_size,
            alpha,
            beta,
        )
    return output, scales
