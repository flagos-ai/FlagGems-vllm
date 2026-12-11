# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Accuracy tests for the T-Head PPU ``flaggems_vllm.try_low_latency_gemm``.

The interface, the served ``(N, K)``/token-count table and the ``None`` fallback
are the same as ``flaggems_vllm.ops.try_low_latency_gemm`` (vLLM 0.32's Kimi-K3
SM90 projection table). This file exercises the PPU specialization registered in
``flaggems_vllm.runtime.backend._thead.ops``.

vLLM's own CUDA operator cannot run on the PPU, so the checks are:

* the PPU kernel against an FP32 reference,
* the PPU kernel against the portable FlagGems implementation (same table and
  guards, so the two must agree on which calls are served and on the values),
* the ``None`` contract for shapes, token counts and operands outside the table.
"""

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

pytestmark = [
    pytest.mark.try_low_latency_gemm,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "thead" or not torch.cuda.is_available(),
        reason="try_low_latency_gemm PPU path requires an available T-Head PPU",
    ),
]

# Every served (N, K) projection with the smallest and largest served token
# count; quick mode keeps one token count per projection.
SHAPES = sorted(PROJECTIONS)
TOKEN_CASES = [
    (num_tokens, n, k)
    for (n, k) in SHAPES
    for num_tokens in ((1,) if QUICK_MODE else (1, max(PROJECTIONS[(n, k)])))
]


def _make_inputs(num_tokens, n, k):
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(n, k, dtype=torch.bfloat16, device=DEVICE)
    return x, weight


def _fp32_reference(x, weight):
    return (
        utils.to_reference(x, upcast=True) @ utils.to_reference(weight, upcast=True).t()
    )


@pytest.mark.parametrize("num_tokens, N, K", TOKEN_CASES)
def test_accuracy_against_fp32(num_tokens, N, K):
    x, weight = _make_inputs(num_tokens, N, K)

    out = OP(x, weight)

    assert out is not None, f"{N}x{K} at {num_tokens} tokens must be served"
    assert out.shape == (num_tokens, N)
    assert out.dtype == torch.bfloat16
    utils.gems_assert_close(
        out, _fp32_reference(x, weight), torch.bfloat16, reduce_dim=K
    )


@pytest.mark.parametrize("num_tokens, N, K", TOKEN_CASES)
def test_accuracy_against_generic(num_tokens, N, K):
    """The PPU kernel and the portable kernel must serve the same values."""
    x, weight = _make_inputs(num_tokens, N, K)

    expected = generic_try_low_latency_gemm(x, weight)
    out = OP(x, weight)

    assert (expected is None) == (out is None)
    assert out is not None
    # Both accumulate BF16 products in FP32; only the reduction order differs.
    torch.testing.assert_close(out, expected, atol=2.0, rtol=2e-2)


@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4])
def test_residual(num_tokens):
    N, K = 7168, 3584
    assert num_tokens in RESIDUAL_PROJECTIONS[(N, K)]
    x, weight = _make_inputs(num_tokens, N, K)
    residual = torch.randn(num_tokens, N, dtype=torch.bfloat16, device=DEVICE)

    out = OP(x, weight, residual)

    assert out is not None
    ref = _fp32_reference(x, weight) + utils.to_reference(residual, upcast=True)
    utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)


@pytest.mark.parametrize("num_tokens", [1, 3])
def test_residual_matches_generic(num_tokens):
    N, K = 7168, 3584
    x, weight = _make_inputs(num_tokens, N, K)
    residual = torch.randn(num_tokens, N, dtype=torch.bfloat16, device=DEVICE)

    expected = generic_try_low_latency_gemm(x, weight, residual)
    out = OP(x, weight, residual)

    assert out is not None
    torch.testing.assert_close(out, expected, atol=2.0, rtol=2e-2)


@pytest.mark.parametrize(
    "num_tokens, N, K",
    [
        (1, 1024, 4096),  # not a Kimi-K3 projection
        (1, 768, 7168),  # served on SM100/SM103, not on the SM90 table
        (17, 7168, 1536),  # one token past the table
        (0, 7168, 1536),  # empty batch
        (1, 7168, 4096),  # K inside the range but not in the table
    ],
)
def test_unsupported_shapes_return_none(num_tokens, N, K):
    x, weight = _make_inputs(num_tokens, N, K)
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
    utils.gems_assert_close(
        out, _fp32_reference(x, weight), torch.bfloat16, reduce_dim=K
    )


def test_thead_specialization_is_resolved():
    assert OP.__module__ == (
        "flaggems_vllm.runtime.backend._thead.ops.try_low_latency_gemm"
    )
