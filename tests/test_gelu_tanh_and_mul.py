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

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils

try:
    import vllm._custom_ops  # noqa: F401

    _HAS_NATIVE_GELU_TANH_AND_MUL = hasattr(torch.ops._C, "gelu_tanh_and_mul")
except (ImportError, RuntimeError):
    _HAS_NATIVE_GELU_TANH_AND_MUL = False


def _reference(input):
    d = input.shape[-1] // 2
    gate = input[..., :d].float()
    up = input[..., d:].float()
    return (torch.nn.functional.gelu(gate, approximate="tanh") * up).to(input.dtype)


def _tol(dtype):
    return (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)


_SHAPES = (
    [(2,), (1, 512), (16, 1024), (2, 3, 100)]
    if utils.QUICK_MODE
    else [
        (2,),
        (1, 512),
        (1, 1024),
        (16, 512),
        (16, 1024),
        (16, 11008),
        (496, 512),
        (512, 1024),
        (16384, 1024),
        (4096, 4096),
        (2, 3, 100),
        (2, 3, 4, 128),
    ]
)


@pytest.mark.gelu_tanh_and_mul
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gelu_tanh_and_mul(shape, dtype):
    device = flaggems_vllm.device
    inp = torch.randn(shape, dtype=dtype, device=device)
    d = shape[-1] // 2
    out = torch.empty(shape[:-1] + (d,), dtype=dtype, device=device)
    ret = flaggems_vllm.gelu_tanh_and_mul(out, inp)
    assert ret is None
    atol, rtol = _tol(dtype)
    utils.gems_assert_close(
        out.float(), _reference(inp).float(), torch.float32, atol=atol, rtol=rtol
    )


@pytest.mark.gelu_tanh_and_mul
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gelu_tanh_and_mul_noncontiguous(dtype):
    device = flaggems_vllm.device
    # Non-contiguous input (transposed view) and non-contiguous out.
    shape = (16, 1024)
    base = torch.randn((shape[1], shape[0]), dtype=dtype, device=device)
    inp = base.t()
    assert not inp.is_contiguous()
    d = shape[-1] // 2
    out = torch.empty((d, shape[0]), dtype=dtype, device=device).t()
    assert not out.is_contiguous()
    flaggems_vllm.gelu_tanh_and_mul(out, inp)
    atol, rtol = _tol(dtype)
    utils.gems_assert_close(
        out.float(), _reference(inp).float(), torch.float32, atol=atol, rtol=rtol
    )


@pytest.mark.gelu_tanh_and_mul
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gelu_tanh_and_mul_empty(dtype):
    device = flaggems_vllm.device
    inp = torch.empty((0, 128), dtype=dtype, device=device)
    out = torch.empty((0, 64), dtype=dtype, device=device)
    flaggems_vllm.gelu_tanh_and_mul(out, inp)


@pytest.mark.gelu_tanh_and_mul
def test_gelu_tanh_and_mul_invalid_inputs():
    device = flaggems_vllm.device
    inp = torch.randn((4, 33), dtype=torch.float16, device=device)
    out = torch.empty((4, 16), dtype=torch.float16, device=device)
    with pytest.raises(ValueError):
        flaggems_vllm.gelu_tanh_and_mul(out, inp)
    inp = torch.randn((4, 32), dtype=torch.float16, device=device)
    wrong = torch.empty((4, 15), dtype=torch.float16, device=device)
    with pytest.raises(ValueError):
        flaggems_vllm.gelu_tanh_and_mul(wrong, inp)
    wrong_dtype = torch.empty((4, 16), dtype=torch.float32, device=device)
    with pytest.raises(TypeError):
        flaggems_vllm.gelu_tanh_and_mul(wrong_dtype, inp)


@pytest.mark.gelu_tanh_and_mul
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(
    not _HAS_NATIVE_GELU_TANH_AND_MUL,
    reason="torch.ops._C.gelu_tanh_and_mul is not available",
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape", [(1, 512), (16, 1024), (496, 512), (16384, 1024), (4096, 4096)]
)
def test_gelu_tanh_and_mul_native(shape, dtype):
    """Compare against torch.ops._C.gelu_tanh_and_mul."""
    device = torch.device("cuda:0")
    inp = torch.randn(shape, dtype=dtype, device=device)
    d = shape[-1] // 2
    out = torch.empty(shape[:-1] + (d,), dtype=dtype, device=device)
    native_out = torch.empty_like(out)
    flaggems_vllm.gelu_tanh_and_mul(out, inp)
    torch.ops._C.gelu_tanh_and_mul(native_out, inp)
    atol, rtol = _tol(dtype)
    utils.gems_assert_close(
        out.float(), native_out.float(), torch.float32, atol=atol, rtol=rtol
    )
