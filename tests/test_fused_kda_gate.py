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
"""Numerical and shape-boundary tests shared by all accelerator backends."""

import pytest
import torch
import torch.nn.functional as F

import flaggems_vllm
from flaggems_vllm import fused_kda_gate

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

DTYPES = [torch.float16, torch.float32]
if flaggems_vllm.runtime.device.support_bf16:
    DTYPES.append(torch.bfloat16)
if flaggems_vllm.runtime.device.support_fp64:
    DTYPES.append(torch.float64)
MODEL_DTYPE = torch.bfloat16 if torch.bfloat16 in DTYPES else torch.float16
GATE_OPTIONS = [(False, False), (False, True), (True, False), (True, True)]
# Check every supported dtype and gate/bias combination on small and
# non-power-of-two head dimensions. Sweep the model token lengths in BF16
# to avoid repeatedly tuning the same workload for unrelated dtypes.
GATE_CASES = [
    (shape, dtype, safe_gate, has_bias)
    for shape in [(1, 8, 64), (37, 3, 80)]
    for dtype in DTYPES
    for safe_gate, has_bias in GATE_OPTIONS
]
GATE_CASES += [
    ((129, 16, 128), MODEL_DTYPE, safe_gate, has_bias)
    for safe_gate, has_bias in GATE_OPTIONS
]
if not QUICK_MODE:
    GATE_CASES += [
        ((tokens, 16, 128), MODEL_DTYPE, True, True)
        for tokens in (1, 2, 128, 257, 1024, 1025, 2048)
    ]
    # Cross the tiled-kernel threshold in every dtype, with all gate and
    # bias combinations covered by the model dtype.
    GATE_CASES += [((2049, 16, 128), dtype, True, True) for dtype in DTYPES]
    GATE_CASES += [
        ((2049, 16, 128), MODEL_DTYPE, safe_gate, has_bias)
        for safe_gate, has_bias in GATE_OPTIONS
        if (safe_gate, has_bias) != (True, True)
    ]


def reference(
    g, A, D, bias=None, beta=1.0, threshold=20.0, safe_gate=False, lower_bound=-5.0
):
    x = utils.to_reference(g).float().reshape(-1, A.numel(), D)
    if bias is not None:
        x = x + utils.to_reference(bias).float().reshape(A.numel(), D)
    scale = utils.to_reference(A).float().reshape(-1, 1).exp()
    if safe_gate:
        lower = -5.0 if lower_bound is None else lower_bound
        y = lower * torch.sigmoid(scale * x)
    else:
        y = -scale * F.softplus(x, beta=beta, threshold=threshold)
    return y.reshape(*g.shape[:-1], A.numel(), D)


def check(g, A, D, bias=None, **kwargs):
    expected = reference(g, A, D, bias, **kwargs)
    actual = fused_kda_gate(g, A, D, bias, **kwargs)
    assert actual.shape == expected.shape
    assert actual.dtype == torch.float32 and actual.device == g.device
    utils.gems_assert_close(
        actual, expected, torch.float32, rtol=1e-4, atol=1e-5, equal_nan=True
    )


@pytest.mark.fused_kda_gate
@pytest.mark.parametrize("shape,dtype,safe_gate,has_bias", GATE_CASES)
def test_fused_kda_gate(shape, dtype, safe_gate, has_bias):
    T, H, D = shape
    torch.manual_seed(42)
    g = torch.randn(T, H * D).to(device=flaggems_vllm.device, dtype=dtype)
    A = torch.randn(H).to(flaggems_vllm.device) * 0.5
    bias = torch.randn(H * D).to(flaggems_vllm.device) * 0.1 if has_bias else None
    check(g, A, D, bias, safe_gate=safe_gate)


@pytest.mark.fused_kda_gate
@pytest.mark.parametrize("shape", [(16,), (1, 16), (2, 3, 16), (1, 2, 3, 16)])
@pytest.mark.parametrize("safe_gate", [False, True])
def test_leading_dimensions(shape, safe_gate):
    torch.manual_seed(7)
    g = torch.randn(shape, device=flaggems_vllm.device)
    A = torch.randn(1, 1, 2, 1, device=g.device)
    bias = torch.randn(16, device=g.device)
    check(g, A, 8, bias, safe_gate=safe_gate)


@pytest.mark.fused_kda_gate
@pytest.mark.parametrize(
    "safe_gate,beta,threshold,lower_bound",
    [
        (False, 0.5, 5.0, -5.0),
        (False, 2.0, 10.0, -5.0),
        (True, 1.0, 20.0, None),
        (True, 1.0, 20.0, -2.0),
        (True, 1.0, 20.0, 0.0),
    ],
)
def test_scalar_parameters(beta, threshold, safe_gate, lower_bound):
    g = torch.linspace(-20, 20, 64, device=flaggems_vllm.device).view(4, 16)
    A = torch.tensor([-1.0, 0.5], device=g.device)
    check(
        g,
        A,
        8,
        beta=beta,
        threshold=threshold,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
    )
    expected = reference(
        g,
        A,
        8,
        beta=beta,
        threshold=threshold,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
    )
    actual = fused_kda_gate(g, A, 8, None, beta, threshold, safe_gate, lower_bound)
    utils.gems_assert_close(actual, expected, torch.float32, rtol=1e-4, atol=1e-5)


@pytest.mark.fused_kda_gate
@pytest.mark.parametrize("safe_gate", [False, True])
@pytest.mark.parametrize("parameter", ["g", "A", "bias"])
def test_nonfinite_and_softplus_threshold(safe_gate, parameter):
    values = [
        -float("inf"),
        -1000,
        -0.0,
        0.0,
        19.999,
        20.0,
        20.001,
        1000,
        float("inf"),
        float("nan"),
    ]
    values = torch.tensor(values, device=flaggems_vllm.device)
    g = torch.zeros(1, values.numel(), device=values.device)
    A = torch.tensor([0.0], device=g.device)
    bias = None
    D = values.numel()
    if parameter == "g":
        g.copy_(values.view(1, -1))
    elif parameter == "A":
        A = values
        D = 1
        g.fill_(1.0)
    else:
        bias = values
    check(g, A, D, bias, safe_gate=safe_gate)


@pytest.mark.fused_kda_gate
@pytest.mark.parametrize("shape", [(0, 16), (2, 0, 16)])
def test_empty(shape):
    g = torch.empty(shape, device=flaggems_vllm.device)
    A = torch.zeros(2, device=g.device)
    check(g, A, 8)


@pytest.mark.fused_kda_gate
@pytest.mark.parametrize("safe_gate", [False, True])
def test_dynamic_token_boundaries(safe_gate):
    # Adjacent lengths share a tuning bucket but must retain their own masks.
    for tokens in (129, 130, 191, 255, 256):
        g = torch.randn(tokens, 16 * 128, device=flaggems_vllm.device)
        A = torch.randn(16, device=g.device) * 0.1
        check(g, A, 128, safe_gate=safe_gate)


@pytest.mark.fused_kda_gate
@pytest.mark.parametrize("lower_bound", [None, -3.0, 0.0])
@pytest.mark.parametrize("split_channels", [False, True])
@pytest.mark.parametrize("heads", [1, 4])
def test_fla_gate_semantics(lower_bound, split_channels, heads):
    D = 8
    # Include non-contiguous FLA inputs and the single-head layout.
    g = torch.randn(2, 3, heads * D * 2, device=flaggems_vllm.device)[..., ::2]
    A = torch.randn(heads, device=g.device) * 0.1
    bias = torch.randn(heads * D, device=g.device)
    beta, threshold = 0.5, 3.0
    expected = reference(
        g,
        A,
        D,
        bias,
        beta,
        threshold,
        safe_gate=lower_bound is not None,
        lower_bound=lower_bound,
    )
    value = g.view(2, 3, heads, D) if split_channels else g
    for result in (
        fused_kda_gate(value, A, D, bias, beta, threshold, lower_bound),
        fused_kda_gate(value, A, D, bias, beta, threshold, lower_bound=lower_bound),
    ):
        assert result.shape == (2, 3, heads, D)
        assert result.dtype == torch.float32 and result.device == g.device
        utils.gems_assert_close(result, expected, torch.float32, rtol=1e-4, atol=1e-5)
    if lower_bound is None:
        result = fused_kda_gate(value, A, D, bias, beta, threshold)
        utils.gems_assert_close(result, expected, torch.float32, rtol=1e-4, atol=1e-5)
