# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Accuracy tests for ``flaggems_vllm.try_low_latency_gemm``.

The interface, the served ``(N, K)``/token-count table and the ``None`` fallback
follow vLLM 0.32's Kimi-K3 NVIDIA implementation
(``vllm.models.kimi_k3.nvidia.low_latency_gemm.try_low_latency_gemm``); the
same shapes and token counts are reused here. Outputs are checked against an
FP32 reference, and against the vLLM 0.32 operator itself when it is importable.

The same cases also exercise the vendor specializations, which keep the same
table and guards: the Hygon BW1000
(``runtime/backend/_hygon/ops/try_low_latency_gemm.py``), the MetaX C550
(``runtime/backend/_metax/ops/try_low_latency_gemm.py``), the MThreads S5000
(``runtime/backend/_mthreads/ops/try_low_latency_gemm.py``) and the T-Head PPU
(``runtime/backend/_thead/ops/try_low_latency_gemm.py``). The module-level tests
below additionally assert that dispatch resolved to the vendor kernel, that the
measured MetaX config table covers every specialized path there, that the PPU
kernels agree with the portable implementation, and that the Hygon suite serves
every token count (its streaming kernels dispatch by ``M``).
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
        try:
            import torch_npu  # noqa: F401

            return torch.npu.is_available()
        except ImportError:
            return False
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


def _is_mthreads():
    return flaggems_vllm.vendor_name == "mthreads"


def _is_metax():
    return flaggems_vllm.vendor_name == "metax" and torch.cuda.is_available()


def _is_thead():
    """T-Head PPU: its own streaming/dot kernels, same table and guards."""
    return flaggems_vllm.vendor_name == "thead" and torch.cuda.is_available()


def _is_ascend():
    """Ascend 910B: one measured tl.dot tile per projection, same table."""
    return flaggems_vllm.vendor_name == "ascend"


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
    ref = (
        utils.to_reference(x, upcast=True) @ utils.to_reference(weight, upcast=True).t()
    )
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


@pytest.mark.skipif(not _is_mthreads(), reason="MThreads specialization is MUSA-only")
def test_mthreads_specialization_is_resolved():
    assert OP.__module__ == (
        "flaggems_vllm.runtime.backend._mthreads.ops.try_low_latency_gemm"
    )


@pytest.mark.skipif(
    not _is_metax(), reason="the MetaX specialization only loads on metax"
)
def test_metax_specialization_is_resolved():
    assert OP.__module__ == (
        "flaggems_vllm.runtime.backend._metax.ops.try_low_latency_gemm"
    )


@pytest.mark.skipif(not _is_metax(), reason="C550 config coverage")
def test_metax_split_k_configs_are_exercised():
    """The C550 table must cover both direct and split-K paths."""
    impl = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.ops.try_low_latency_gemm"
    )
    split_configs = [
        cfg
        for cfg in list(impl._DP1_CONFIGS.values()) + list(impl._DOT_CONFIGS.values())
        if cfg[4] > 1
    ]
    assert split_configs, "expected at least one split-K config"
    assert any(cfg[4] == 1 for cfg in impl._DOT_CONFIGS.values())


@pytest.mark.skipif(not _is_metax(), reason="C550 config coverage")
def test_metax_short_k_configs_are_exercised():
    """Every K=128 projection must route to the short-K kernel."""
    impl = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.ops.try_low_latency_gemm"
    )
    short_k = {shape for shape in PROJECTIONS if shape[1] == 128}
    assert short_k
    assert short_k <= set(impl._TINY_CONFIGS)


@pytest.mark.skipif(not _is_metax(), reason="MetaX path coverage")
@pytest.mark.parametrize(
    "num_tokens, N, K",
    [
        (8, 1536, 128),  # short-K multi-row dot-product
        (9, 3072, 128),  # short-K projection, largest served token count
        (16, 1536, 7168),  # split-K tl.dot
        (3, 12448, 7168),  # large-N split-K tl.dot
    ],
)
def test_metax_specialized_paths_accuracy(num_tokens, N, K):
    """Cover the short-K and split-K C550 paths in quick mode too."""
    x, weight = _make_inputs(num_tokens, N, K)

    out = OP(x, weight)

    assert out is not None
    ref = (
        utils.to_reference(x, upcast=True) @ utils.to_reference(weight, upcast=True).t()
    )
    utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)


@pytest.mark.skipif(
    not _is_thead(), reason="the PPU specialization only loads on the T-Head PPU"
)
def test_thead_specialization_is_resolved():
    assert OP.__module__ == (
        "flaggems_vllm.runtime.backend._thead.ops.try_low_latency_gemm"
    )


@pytest.mark.skipif(
    not _is_thead(), reason="the PPU specialization only loads on the T-Head PPU"
)
@pytest.mark.parametrize("num_tokens, N, K", TOKEN_CASES)
def test_thead_matches_portable_implementation(num_tokens, N, K):
    """The PPU kernels must serve the same values as the portable ones.

    The two implementations only differ in tiling and accumulation order, so the
    table lookups, the residual contract and the ``None`` fallback must agree
    case by case.
    """
    x, weight = _make_inputs(num_tokens, N, K)

    expected = generic_try_low_latency_gemm(x, weight)
    out = OP(x, weight)

    assert (expected is None) == (out is None)
    assert out is not None
    torch.testing.assert_close(out, expected, atol=2.0, rtol=2e-2)


@pytest.mark.skipif(not _is_mthreads(), reason="MThreads-only token counts")
@pytest.mark.parametrize(
    "num_tokens, N, K",
    [
        (2, 1536, 7168),  # MMA kernel below its BLOCK_M
        (5, 2112, 7168),  # between the two token counts the benchmark times
        (2, 6288, 7168),  # row-loop kernel on the unaligned projection
        (2, 12448, 7168),  # row-loop kernel on the wider unaligned projection
        (4, 1536, 128),  # short reduction
    ],
)
def test_mthreads_intermediate_token_counts(num_tokens, N, K):
    """Every served token count must be correct, not only the measured ones."""
    x, weight = _make_inputs(num_tokens, N, K)

    out = OP(x, weight)

    assert out is not None
    ref = (
        utils.to_reference(x, upcast=True) @ utils.to_reference(weight, upcast=True).t()
    )
    utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)


@pytest.mark.skipif(not _is_mthreads(), reason="MThreads-only launcher cache")
def test_mthreads_repeated_calls_reuse_the_launcher():
    """The cached runner must serve a new activation tensor of the same shape."""
    N, K = 7168, 1536
    weight = torch.randn(N, K, dtype=torch.bfloat16, device=DEVICE)
    for num_tokens in (1, 2, 1, 2):
        x = torch.randn(num_tokens, K, dtype=torch.bfloat16, device=DEVICE)
        out = OP(x, weight)
        assert out is not None
        ref = (
            utils.to_reference(x, upcast=True)
            @ utils.to_reference(weight, upcast=True).t()
        )
        utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)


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


@pytest.mark.skipif(
    not _is_ascend(), reason="the Ascend specialization only loads on 910B"
)
def test_ascend_specialization_is_resolved():
    assert OP.__module__ == (
        "flaggems_vllm.runtime.backend._ascend.ops.try_low_latency_gemm"
    )


@pytest.mark.skipif(not _is_ascend(), reason="Ascend-only: measured tile table")
def test_ascend_measured_table_covers_all_projections():
    """Every served projection must have a measured Ascend config."""
    impl = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.try_low_latency_gemm"
    )
    missing = [shape for shape in SHAPES if shape not in impl._CONFIGS]
    assert not missing, f"projections without a measured config: {missing}"
    # The kernel takes no K tail, so every BLOCK_K must divide its projection's K.
    bad = [shape for shape in SHAPES if shape[1] % impl._CONFIGS[shape][1] != 0]
    assert not bad, f"configs whose BLOCK_K does not divide K: {bad}"
    assert all(len(cfg) == 4 for cfg in impl._CONFIGS.values())


@pytest.mark.skipif(not _is_ascend(), reason="Ascend-only token counts")
@pytest.mark.parametrize(
    "num_tokens, N, K",
    [
        (5, 2112, 7168),  # padded M inside the 16-row tile
        (2, 6288, 7168),  # 128-wide tile on a large projection
        (3, 7168, 3584),  # largest served count of the residual projection
        (2, 7168, 4224),  # K not divisible by 256 -> the 128-wide K tile
    ],
)
def test_ascend_intermediate_token_counts(num_tokens, N, K):
    """Every served token count must be correct, not only the measured ones."""
    x, weight = _make_inputs(num_tokens, N, K)

    out = OP(x, weight)

    assert out is not None
    ref = (
        utils.to_reference(x, upcast=True) @ utils.to_reference(weight, upcast=True).t()
    )
    utils.gems_assert_close(out, ref, torch.bfloat16, reduce_dim=K)
