# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Accuracy tests for ``flaggems_vllm.try_low_latency_gemm``.

The interface, the served ``(N, K)``/token-count table and the ``None`` fallback
follow vLLM 0.32's Kimi-K3 NVIDIA implementation
(``vllm.models.kimi_k3.nvidia.low_latency_gemm.try_low_latency_gemm``); the
same shapes and token counts are reused here. Outputs are checked against an
FP32 reference, and against the vLLM 0.32 operator itself when it is importable.

Vendor specializations (Hopper, Hygon BW1000) are resolved through
``flaggems_vllm.try_low_latency_gemm``; the Hygon suite additionally sweeps
every served token count because its streaming kernels dispatch by ``M``.
"""

import importlib

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.try_low_latency_gemm import PROJECTIONS, RESIDUAL_PROJECTIONS
from flaggems_vllm.ops.try_low_latency_gemm import (
    try_low_latency_gemm as generic_try_low_latency_gemm,
)

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

DEVICE = flaggems_vllm.device
OP = flaggems_vllm.try_low_latency_gemm

# Full (N, K) table with the smallest and largest served token count; quick mode
# keeps one token count per projection.
SHAPES = sorted(PROJECTIONS)
TOKEN_CASES = [
    (num_tokens, n, k)
    for (n, k) in SHAPES
    for num_tokens in ((1,) if QUICK_MODE else (1, max(PROJECTIONS[(n, k)])))
]


def _device_available():
    if DEVICE == "musa":
        return hasattr(torch, "musa") and torch.musa.is_available()
    if DEVICE == "npu":
        return hasattr(torch, "torch_npu") and torch.npu.is_available()
    return torch.cuda.is_available()


pytestmark = [
    pytest.mark.try_low_latency_gemm,
    pytest.mark.skipif(not _device_available(), reason="device required"),
]


def _load_vllm_reference():
    """Import vLLM 0.32's operator, or return None when it is unavailable."""
    try:
        module = importlib.import_module("vllm.models.kimi_k3.nvidia.low_latency_gemm")
    except Exception:  # pragma: no cover - vLLM without the Kimi-K3 kernels
        return None
    return getattr(module, "try_low_latency_gemm", None)


VLLM_OP = _load_vllm_reference()


def _is_sm90():
    return (
        flaggems_vllm.vendor_name == "nvidia"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
    )


def _is_hygon():
    return flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()


def _make_inputs(num_tokens, n, k):
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(n, k, dtype=torch.bfloat16, device=DEVICE)
    return x, weight


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("num_tokens, N, K", TOKEN_CASES)
def test_accuracy_against_fp32(num_tokens, N, K):
    x, weight = _make_inputs(num_tokens, N, K)

    out = OP(x, weight)

    assert out is not None, f"{N}x{K} at {num_tokens} tokens must be served"
    assert out.shape == (num_tokens, N)
    assert out.dtype == torch.bfloat16

    ref = (
        utils.to_reference(x, upcast=True) @ utils.to_reference(weight, upcast=True).t()
    )
    utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)


@pytest.mark.parametrize("num_tokens, N, K", TOKEN_CASES[:4])
def test_accuracy_generic_implementation(num_tokens, N, K):
    """The portable implementation must match the same FP32 reference."""
    x, weight = _make_inputs(num_tokens, N, K)

    out = generic_try_low_latency_gemm(x, weight)

    assert out is not None
    ref = (
        utils.to_reference(x, upcast=True) @ utils.to_reference(weight, upcast=True).t()
    )
    utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)


@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4])
def test_residual(num_tokens):
    N, K = 7168, 3584
    assert num_tokens in RESIDUAL_PROJECTIONS[(N, K)]
    x, weight = _make_inputs(num_tokens, N, K)
    residual = torch.randn(num_tokens, N, dtype=torch.bfloat16, device=DEVICE)

    out = OP(x, weight, residual)

    assert out is not None
    ref = utils.to_reference(x, upcast=True) @ utils.to_reference(
        weight, upcast=True
    ).t() + utils.to_reference(residual, upcast=True)
    utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)


@pytest.mark.parametrize(
    "num_tokens, N, K",
    [
        (1, 1024, 4096),  # not a Kimi-K3 projection
        (1, 768, 7168),  # served on SM100/SM103, not on the SM90 table
        (17, 7168, 1536),  # one token past the table
        (0, 7168, 1536),  # empty batch
    ],
)
def test_unsupported_shapes_return_none(num_tokens, N, K):
    x, weight = _make_inputs(max(num_tokens, 0), N, K)
    if num_tokens == 0:
        x = torch.empty(0, K, dtype=torch.bfloat16, device=DEVICE)
    assert OP(x, weight) is None


def test_operand_guards_return_none():
    x, weight = _make_inputs(1, 7168, 1536)

    assert OP(x.half(), weight.half()) is None
    assert OP(x, weight.t()) is None  # K-major weight is not packed row-major
    assert OP(x, weight, torch.zeros(1, 7168, device=DEVICE)) is None  # fp32 residual
    # Residual is only served for the projections in RESIDUAL_PROJECTIONS.
    assert (
        OP(x, weight, torch.zeros(1, 7168, dtype=torch.bfloat16, device=DEVICE)) is None
    )


def test_padded_activation_rows_are_served():
    """Rows with a stride > K are allowed as long as they stay 8-aligned."""
    N, K = 7168, 1536
    padded = torch.randn(2, 2 * K, dtype=torch.bfloat16, device=DEVICE)
    x = padded[:, :K]
    assert x.stride(0) % 8 == 0
    weight = torch.randn(N, K, dtype=torch.bfloat16, device=DEVICE)

    out = OP(x, weight)

    assert out is not None
    ref = x.float() @ weight.float().t()
    utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)


@pytest.mark.skipif(
    not (
        flaggems_vllm.vendor_name == "nvidia"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
    ),
    reason="the Hopper specialization only loads on SM90",
)
def test_hopper_specialization_is_resolved():
    assert OP.__module__ == (
        "flaggems_vllm.runtime.backend._nvidia.hopper.ops.try_low_latency_gemm"
    )


@pytest.mark.skipif(
    VLLM_OP is None or flaggems_vllm.vendor_name != "nvidia",
    reason="vLLM 0.32 serves these shapes on NVIDIA only",
)
@pytest.mark.parametrize("num_tokens, N, K", TOKEN_CASES)
def test_accuracy_against_vllm(num_tokens, N, K):
    x, weight = _make_inputs(num_tokens, N, K)

    expected = VLLM_OP(x, weight)
    out = OP(x, weight)

    assert (expected is None) == (out is None)
    if expected is None:
        return
    # Both kernels accumulate BF16 products in FP32; only the reduction order
    # differs, which costs at most a couple of BF16 ulps on these magnitudes.
    torch.testing.assert_close(out, expected, atol=2.0, rtol=2e-2)


@pytest.mark.skipif(
    VLLM_OP is None or flaggems_vllm.vendor_name != "nvidia",
    reason="vLLM 0.32 serves these shapes on NVIDIA only",
)
def test_vllm_fallback_parity():
    if not _is_sm90():
        pytest.skip("the vLLM table is per device capability; compare on SM90")
    for num_tokens, N, K in [(1, 768, 7168), (17, 7168, 1536), (1, 1024, 4096)]:
        x, weight = _make_inputs(num_tokens, N, K)
        assert VLLM_OP(x, weight) is None
        assert OP(x, weight) is None


@pytest.mark.skipif(
    not _is_hygon(), reason="the Hygon specialization only loads on BW1000"
)
def test_hygon_specialization_is_resolved():
    assert OP.__module__ == (
        "flaggems_vllm.runtime.backend._hygon.ops.try_low_latency_gemm"
    )


# Hygon dispatches by token count (M == 1 streaming, 2..8 multi-row streaming,
# >8 dot kernel), so every served count is exercised, including the padded
# 3/5/6/7 rows that are not powers of two.
HYGON_TOKEN_CASES = [
    (num_tokens, n, k)
    for (n, k) in SHAPES
    for num_tokens in sorted(PROJECTIONS[(n, k)])
]


@pytest.mark.skipif(not _is_hygon(), reason="BW1000 full served-token sweep")
@pytest.mark.parametrize("num_tokens, N, K", HYGON_TOKEN_CASES)
def test_accuracy_hygon_all_served_token_counts(num_tokens, N, K):
    x, weight = _make_inputs(num_tokens, N, K)

    out = OP(x, weight)

    assert out is not None
    ref = (
        utils.to_reference(x, upcast=True) @ utils.to_reference(weight, upcast=True).t()
    )
    utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)
