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


def generate_input(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    return torch.randn(shape, dtype=dtype, device=device).contiguous()


def filter_valid_shapes(shapes: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    valid_shapes = []
    for shape in shapes:
        if not shape:
            continue
        if shape[-1] % 2 == 0:
            valid_shapes.append(shape)
    return valid_shapes


VALID_POINTWISE_SHAPES = filter_valid_shapes(utils.SWIGLU_SPECIAL_SHAPES)


@pytest.mark.swiglu
@pytest.mark.skipif(
    flaggems_vllm.vendor_name == "mthreads",
    reason="Issue #636: swiglu rejects MUSA tensors on mthreads",
)
@pytest.mark.parametrize("shape", VALID_POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_swiglu(shape: tuple[int, ...], dtype: torch.dtype):
    torch.manual_seed(42)
    device = flaggems_vllm.device

    input_tensor = generate_input(shape, dtype, device)

    x1, x2 = input_tensor.float().chunk(2, dim=-1)
    te_forward = utils.to_reference(torch.nn.functional.silu(x1) * x2)

    fg_forward = flaggems_vllm.swiglu(input_tensor, quantizer=None)

    utils.gems_assert_close(fg_forward, te_forward, dtype)


@pytest.mark.swiglu
@pytest.mark.skipif(flaggems_vllm.vendor_name != "hygon", reason="Hygon SwiGLU")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hygon_swiglu_strided(dtype):
    x = torch.randn((3, 258, 9), dtype=dtype, device=flaggems_vllm.device)
    x = x.transpose(-2, -1)
    gate, up = x.float().chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up

    assert "._hygon." in flaggems_vllm.swiglu.__module__
    output = flaggems_vllm.swiglu(x)
    assert output.dtype == x.dtype
    assert output.is_contiguous()
    utils.gems_assert_close(output, expected, dtype)


@pytest.mark.swiglu
@pytest.mark.skipif(flaggems_vllm.vendor_name != "hygon", reason="Hygon SwiGLU")
def test_hygon_swiglu_empty():
    x = torch.empty((3, 0), dtype=torch.bfloat16, device=flaggems_vllm.device)
    output = flaggems_vllm.swiglu(x)
    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert output.device == x.device


@pytest.mark.swiglu
@pytest.mark.skipif(flaggems_vllm.vendor_name != "hygon", reason="Hygon SwiGLU")
@pytest.mark.parametrize("shape", ((258,), (2, 7, 1026)))
@torch.no_grad()
def test_hygon_swiglu_activation_rounding_inplace(shape):
    torch.manual_seed(42)
    x = torch.randn(shape, dtype=torch.bfloat16, device=flaggems_vllm.device)
    gate, up = x.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up
    original_up = up.clone()
    version = x._version

    output = flaggems_vllm.try_swiglu_with_activation_rounding_(x)

    assert output.data_ptr() == gate.data_ptr()
    assert output.stride() == gate.stride()
    assert x._version == version + 1
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(up, original_up, rtol=0, atol=0)
