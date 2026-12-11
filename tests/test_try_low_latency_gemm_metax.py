# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Precision tests for the MetaX C550 ``try_low_latency_gemm``.

The reference is the FP32 matmul of the same operands, i.e. the operator
contract, so these cases check the C550 kernels (streaming dot-product for
``M == 1``, ``tl.dot`` above it, split-K reduce and the BF16 residual add)
rather than another vendor kernel.

The module is gated on the MetaX vendor.  The portable suite in
``tests/test_try_low_latency_gemm.py`` still checks the shared interface,
projection table and ``None`` fallback on every backend.
"""

import flaggems_vllm
import pytest
import torch
from flaggems_vllm.ops.try_low_latency_gemm import PROJECTIONS, RESIDUAL_PROJECTIONS
from flaggems_vllm.ops.try_low_latency_gemm import (
    try_low_latency_gemm as generic_try_low_latency_gemm,
)

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

pytestmark = [
    pytest.mark.try_low_latency_gemm,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
        reason="try_low_latency_gemm MetaX tests require a MetaX device",
    ),
]

DEVICE = flaggems_vllm.device
OP = flaggems_vllm.try_low_latency_gemm
SHAPES = sorted(PROJECTIONS)

# Every projection with the smallest served token count, plus the largest for
# the shapes that route to the tl.dot kernel.  Quick mode keeps token 1 for all
# projections and a representative M>1 subset.
TOKEN_CASES = [(1, n, k) for (n, k) in SHAPES]
MULTI_TOKEN_CASES = [
    (max(PROJECTIONS[(n, k)]), n, k)
    for (n, k) in SHAPES
    if max(PROJECTIONS[(n, k)]) > 1
]
if QUICK_MODE:
    MULTI_TOKEN_CASES = MULTI_TOKEN_CASES[:4]


def _make_inputs(num_tokens, n, k, seed=17):
    torch.manual_seed(seed)
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(n, k, dtype=torch.bfloat16, device=DEVICE)
    return x, weight


def _reference(x, weight, residual=None):
    ref = x.float() @ weight.float().t()
    if residual is not None:
        ref = ref + residual.float()
    return ref


def test_metax_implementation_selected():
    """The vendor override must shadow the portable kernel on this backend."""
    assert "._metax." in OP.__module__, (
        "flaggems_vllm.try_low_latency_gemm is not the MetaX implementation: "
        f"{OP.__module__}"
    )


@pytest.mark.parametrize("num_tokens, N, K", TOKEN_CASES + MULTI_TOKEN_CASES)
def test_accuracy_against_fp32(num_tokens, N, K):
    x, weight = _make_inputs(num_tokens, N, K)

    out = OP(x, weight)

    assert out is not None, f"{N}x{K} at {num_tokens} tokens must be served"
    assert out.shape == (num_tokens, N)
    assert out.dtype == torch.bfloat16
    utils.gems_assert_close(out, _reference(x, weight), torch.bfloat16, reduce_dim=K)


@pytest.mark.parametrize("num_tokens, N, K", MULTI_TOKEN_CASES[:4])
def test_accuracy_matches_generic_implementation(num_tokens, N, K):
    """The C550 kernels must agree with the portable implementation."""
    x, weight = _make_inputs(num_tokens, N, K, seed=23)

    out = OP(x, weight)
    expected = generic_try_low_latency_gemm(x, weight)

    assert out is not None and expected is not None
    torch.testing.assert_close(out, expected, atol=2.0, rtol=2e-2)


@pytest.mark.parametrize(
    "num_tokens",
    [1, 4] if QUICK_MODE else sorted(RESIDUAL_PROJECTIONS[(7168, 3584)]),
)
def test_residual_accuracy(num_tokens):
    N, K = 7168, 3584
    assert num_tokens in RESIDUAL_PROJECTIONS[(N, K)]
    x, weight = _make_inputs(num_tokens, N, K, seed=31)
    residual = torch.randn(num_tokens, N, dtype=torch.bfloat16, device=DEVICE)

    out = OP(x, weight, residual)

    assert out is not None
    utils.gems_assert_close(
        out,
        _reference(x, weight, residual),
        torch.bfloat16,
        reduce_dim=K,
    )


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
    x, weight = _make_inputs(num_tokens, N, K)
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


@pytest.mark.parametrize("num_tokens", [1, 2])
def test_padded_activation_rows_are_served(num_tokens):
    """Rows with a stride > K are allowed as long as they stay 8-aligned."""
    N, K = 7168, 1536
    padded = torch.randn(num_tokens, 2 * K, dtype=torch.bfloat16, device=DEVICE)
    x = padded[:, :K]
    assert x.stride(0) % 8 == 0
    weight = torch.randn(N, K, dtype=torch.bfloat16, device=DEVICE)

    out = OP(x, weight)

    assert out is not None
    utils.gems_assert_close(out, _reference(x, weight), torch.bfloat16, reduce_dim=K)


def test_split_k_configs_are_exercised():
    """The measured C550 table must cover both direct and split-K paths."""
    import importlib

    impl = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.ops.try_low_latency_gemm"
    )

    split_configs = [
        cfg
        for cfg in (list(impl._DP1_CONFIGS.values()) + list(impl._DOT_CONFIGS.values()))
        if cfg[4] > 1
    ]
    assert split_configs, "expected at least one split-K config"
    assert any(cfg[4] == 1 for cfg in impl._DOT_CONFIGS.values())

