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

"""Frozen coverage of try_low_latency_gemm, independent of installed vLLM.

One test compares against vLLM's native try_low_latency_gemm and skips when the
installed vLLM does not provide the module.
"""

import importlib

import pytest
import torch

import flaggems_vllm
from flaggems_vllm import runtime

from .conftest import QUICK_MODE

OP = flaggems_vllm.try_low_latency_gemm
OP_MODULE = importlib.import_module("flaggems_vllm.ops.try_low_latency_gemm")
VLLM_MODULE = "vllm.models.kimi_k3.nvidia.low_latency_gemm"

# The output is BF16 rounded from an FP32 accumulation whose order differs from
# the reference, so it may differ by one BF16 unit in the last place. That unit
# is between 2**-8 and 2**-7 of the value, which rtol = 2**-7 admits.
TOLERANCE = dict(rtol=2**-7, atol=0.05)
# vLLM's SM90 projections; H100 and H800 take this table.
SM90_PROJECTIONS = (
    (1536, 128),
    (3072, 128),
    (1536, 7168),
    (3072, 7168),
    (2112, 7168),
    (2304, 1536),
    (4608, 1536),
    (3584, 7168),
    (6288, 7168),
    (12448, 7168),
    (7168, 768),
    (7168, 1536),
    (7168, 3072),
    (7168, 3584),
    (7168, 4224),
    (7168, 8448),
    (7168, 14336),
    (20480, 7168),
)
OTHER_PROJECTIONS = (
    (8448, 7168),
    (16896, 7168),
    (40960, 7168),
    (3216, 7168),
    (768, 7168),
    (1152, 1536),
    (768, 128),
    (7168, 384),
    (4224, 7168),
    (10240, 7168),
)
ALL_PROJECTIONS = SM90_PROJECTIONS + OTHER_PROJECTIONS
QUICK_PROJECTIONS = ((3072, 128), (2304, 1536), (7168, 768), (1536, 7168), (768, 7168))
TOKEN_COUNTS = (1, 3, 16)


def _projections():
    return QUICK_PROJECTIONS if QUICK_MODE else ALL_PROJECTIONS


def _token_counts():
    return (1, 16) if QUICK_MODE else TOKEN_COUNTS


def _reference(x, weight):
    """FP32 product of the BF16 inputs on the device, with TF32 off."""
    matmul = runtime.torch_backend_device.matmul
    saved = matmul.allow_tf32
    matmul.allow_tf32 = False
    try:
        return x.float() @ weight.float().t()
    finally:
        matmul.allow_tf32 = saved


def _bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()


def _check(x, weight, residual=None):
    """Run the operator and check the result against the FP32 reference."""
    inputs = [x, weight] if residual is None else [x, weight, residual]
    snapshots = [_bytes(value) for value in inputs]
    result = OP(x, weight, residual)
    assert isinstance(
        result, torch.Tensor
    ), "vLLM applies here, so the result is a tensor"
    assert result.shape == (x.shape[0], weight.shape[0])
    assert result.dtype == torch.bfloat16
    assert result.device == x.device
    assert result.is_contiguous()
    for value in inputs:
        assert result.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
    expected = _reference(x, weight)
    if residual is not None:
        expected += residual.float()
    torch.testing.assert_close(result.float(), expected, **TOLERANCE)
    for value, before in zip(inputs, snapshots):
        assert torch.equal(_bytes(value), before), "an input was modified"
    return result


@pytest.fixture
def device():
    if flaggems_vllm.device in ("cpu", "meta"):
        pytest.skip("try_low_latency_gemm needs an accelerator device")
    return torch.device(flaggems_vllm.device)


@pytest.fixture(params=["slim", "tiled"])
def single_config(request):
    """Leave the kernel one config of the requested path, so that the tests do
    not pay for autotuning and each path is checked on its own.

    The autotuner only runs when it has more than one candidate. BLOCK_K = 128
    divides the K of every projection, and so do BLOCK_N = 4 and 16 the N.
    """
    slim = request.param == "slim"
    block_n = 4 if slim else 16
    tuner = OP_MODULE.try_low_latency_gemm_kernel.fn
    saved = tuner.configs
    single = [
        config
        for config in saved
        if config.kwargs["SLIM"] == int(slim)
        and (config.kwargs["BLOCK_N"], config.kwargs["BLOCK_K"]) == (block_n, 128)
    ]
    tuner.configs = (single or saved)[:1]
    yield
    tuner.configs = saved


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("m", _token_counts())
@pytest.mark.parametrize("n,k", _projections())
def test_try_low_latency_gemm_shapes(n, k, m, device, single_config):
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    _check(x, weight)


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("n,k", [(2304, 1536), (3072, 128)])
@pytest.mark.parametrize("m", range(1, 17))
def test_try_low_latency_gemm_token_counts(n, k, m, device, single_config):
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    _check(x, weight)


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize(
    "n,k,m",
    [
        (2304, 1536, 1),
        (1536, 7168, 2),
        (2304, 1536, 3),
        (7168, 1536, 5),
        (3072, 7168, 16),
    ],
)
def test_try_low_latency_gemm_residual(n, k, m, device, single_config):
    if QUICK_MODE and m > 3:
        pytest.skip("quick mode keeps the small residual cases")
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    residual = torch.randn((m, n), dtype=torch.bfloat16, device=device)
    _check(x, weight, residual)


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_exact_integers(device, single_config):
    # Small integers are exact in BF16, their products and sums are exact in
    # FP32, and so is the rounded result: any indexing slip shows up.
    n, k, m = 3072, 128, 3
    x = torch.randint(-4, 5, (m, k), device=device).to(torch.bfloat16)
    weight = torch.randint(-4, 5, (n, k), device=device).to(torch.bfloat16)
    result = OP(x, weight)
    expected = (x.float() @ weight.float().t()).to(torch.bfloat16)
    assert torch.equal(result, expected)


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_single_token_row_stride(device, single_config):
    # With one token the row stride of x takes no part in addressing, so x may
    # be a column slice of a wider buffer. vLLM accepts this as well.
    n, k = 7168, 1536
    parent = torch.randn((1, 2 * k), dtype=torch.bfloat16, device=device)
    x = parent[:, k:]
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    assert x.stride(0) == 2 * k
    _check(x, weight)


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize(
    "case",
    [
        "x_fp16",
        "weight_fp16",
        "x_fp32",
        "no_tokens",
        "too_many_tokens",
        "shape_n_not_measured",
        "shape_k_not_measured",
        "x_rank_3",
        "weight_rank_3",
        "weight_rank_1",
        "k_mismatch",
        "weight_transposed",
        "x_transposed",
        "x_row_stride_not_multiple_of_8",
        "x_row_padded",
        "x_on_cpu",
        "weight_on_cpu",
        "meta_device",
    ],
)
def test_try_low_latency_gemm_not_applicable(case, device):
    def bf16(*shape, device=device):
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    x = bf16(4, 7168)
    weight = bf16(1536, 7168)
    if case == "x_fp16":
        x = x.to(torch.float16)
    elif case == "weight_fp16":
        weight = weight.to(torch.float16)
    elif case == "x_fp32":
        x = x.to(torch.float32)
    elif case == "no_tokens":
        x = x[:0]
    elif case == "too_many_tokens":
        x = bf16(17, 7168)
    elif case == "shape_n_not_measured":
        weight = bf16(1000, 7168)
    elif case == "shape_k_not_measured":
        x, weight = bf16(4, 7176), bf16(1536, 7176)
    elif case == "x_rank_3":
        x = x.unsqueeze(0)
    elif case == "weight_rank_3":
        weight = weight.unsqueeze(0)
    elif case == "weight_rank_1":
        weight = weight[0]
    elif case == "k_mismatch":
        weight = bf16(1536, 1536)
    elif case == "weight_transposed":
        weight = bf16(7168, 1536).t()
    elif case == "x_transposed":
        x = bf16(7168, 4).t()
    elif case == "x_row_stride_not_multiple_of_8":
        x = bf16(4, 7168 + 4)[:, :7168]
    elif case == "x_row_padded":
        x = bf16(4, 7168 + 8)[:, :7168]
    elif case == "x_on_cpu":
        x, weight = x.cpu(), weight.cpu()
    elif case == "weight_on_cpu":
        weight = weight.cpu()
    elif case == "meta_device":
        x = torch.empty((4, 7168), dtype=torch.bfloat16, device="meta")
        weight = torch.empty((1536, 7168), dtype=torch.bfloat16, device="meta")
    assert OP(x, weight) is None, case


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize(
    "case",
    [
        "shape_m",
        "shape_n",
        "rank_3",
        "fp16",
        "not_contiguous",
        "on_cpu",
        "x_row_padded",
    ],
)
def test_try_low_latency_gemm_residual_not_applicable(case, device):
    def bf16(*shape, device=device):
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    n, k, m = 1536, 7168, 4
    x = bf16(m, k)
    weight = bf16(n, k)
    residual = bf16(m, n)
    if case == "shape_m":
        residual = bf16(m + 1, n)
    elif case == "shape_n":
        residual = bf16(m, n + 8)
    elif case == "rank_3":
        residual = residual.unsqueeze(0)
    elif case == "fp16":
        residual = residual.to(torch.float16)
    elif case == "not_contiguous":
        residual = bf16(n, m).t()
    elif case == "on_cpu":
        residual = residual.cpu()
    elif case == "x_row_padded":
        x = bf16(m, k + 8)[:, :k]
    assert OP(x, weight, residual) is None, case


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_batch_invariant(device, monkeypatch):
    x = torch.randn((4, 7168), dtype=torch.bfloat16, device=device)
    weight = torch.randn((1536, 7168), dtype=torch.bfloat16, device=device)
    assert OP(x, weight) is not None
    monkeypatch.setattr(OP_MODULE, "_BATCH_INVARIANT", True)
    assert OP(x, weight) is None


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("bad_argument", [0, 1, 2])
def test_try_low_latency_gemm_non_tensor(bad_argument, device):
    inputs = [
        torch.empty((4, 7168), dtype=torch.bfloat16, device=device),
        torch.empty((1536, 7168), dtype=torch.bfloat16, device=device),
        None,
    ]
    inputs[bad_argument] = 1.0
    with pytest.raises(TypeError):
        OP(*inputs)


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("m", [1, 5, 16])
def test_try_low_latency_gemm_autotunes(m, device):
    # The full candidate list goes through the autotuner, for both paths.
    # 7168 = 1024 * 7 and 3216 = 16 * 201, so the pruning leaves several
    # configs of each path.
    tuner = OP_MODULE.try_low_latency_gemm_kernel.fn
    assert len(tuner.configs) > 1
    n, k = 3216, 7168
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    _check(x, weight)
    assert tuner.best_config in tuner.configs
    assert n % tuner.best_config.kwargs["BLOCK_N"] == 0
    assert k % tuner.best_config.kwargs["BLOCK_K"] == 0


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_agrees_with_vllm_native(device, single_config):
    try:
        vllm_module = importlib.import_module(VLLM_MODULE)
    except Exception as exc:
        pytest.skip(f"installed vLLM does not provide {VLLM_MODULE}: {exc}")
    tables = (
        vllm_module.KIMI_K3_PROJECTIONS,
        vllm_module.KIMI_K3_PROJECTIONS_SM100,
        vllm_module.KIMI_K3_PROJECTIONS_SM90,
    )
    shapes = sorted(set().union(*tables))
    assert set(shapes) == set(OP_MODULE._PROJECTION_SHAPES)
    native = vllm_module.try_low_latency_gemm
    served = 0
    for n, k in QUICK_PROJECTIONS if QUICK_MODE else shapes:
        for m in TOKEN_COUNTS if QUICK_MODE else range(1, 17):
            x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
            expected = native(x, weight)
            if expected is None:
                # vLLM has no winner for this (N, K, M) on this GPU and falls
                # back to its regular linear layer.
                continue
            served += 1
            assert expected.shape == (m, n) and expected.dtype == torch.bfloat16
            actual = _check(x, weight)
            torch.testing.assert_close(actual.float(), expected.float(), **TOLERANCE)
    assert served > 0, "none of vLLM's tables covers this GPU"
