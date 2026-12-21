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

SILU_AND_MUL_WITH_CLAMP_LIMITS = [3.0, 7.0]
# Valid packed inputs: cover tiny/linear, decode/prefill, irregular and ND cases.
SILU_AND_MUL_WITH_CLAMP_SHAPES = (
    [(2,), (16, 1024), (2, 3, 100)]
    if utils.QUICK_MODE
    else [
        (2,),
        (1024,),
        (1, 1024),
        (16, 1024),
        (496, 1024),
        (513, 514),
        (4096, 2048),
        (2, 3, 100),
        (2, 16, 1024),
        (2, 3, 4, 128),
        (2, 3, 4, 5, 64),
    ]
)


def _torch_reference(x, y, limit):
    gate = torch.clamp(x, max=limit)
    up = torch.clamp(y, min=-limit, max=limit)
    return torch.nn.functional.silu(gate) * up


@pytest.mark.silu_and_mul_with_clamp
@pytest.mark.parametrize("shape", SILU_AND_MUL_WITH_CLAMP_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("limit", SILU_AND_MUL_WITH_CLAMP_LIMITS)
def test_silu_and_mul_with_clamp(shape, dtype, limit):
    packed = torch.randn(
        shape, dtype=dtype, device=flaggems_vllm.device, requires_grad=True
    )
    d = packed.shape[-1] // 2
    inp1 = packed[..., :d]
    inp2 = packed[..., d:]
    ref_inp1 = utils.to_reference(inp1).float()
    ref_inp2 = utils.to_reference(inp2).float()
    ref_out = _torch_reference(ref_inp1, ref_inp2, limit)
    res_out = flaggems_vllm.silu_and_mul_with_clamp(inp1, inp2, limit)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad).float()

    ref_inp1_grad, ref_inp2_grad = torch.autograd.grad(
        ref_out, (ref_inp1, ref_inp2), ref_grad
    )

    res_inp1_grad, res_inp2_grad = torch.autograd.grad(res_out, (inp1, inp2), out_grad)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_inp1_grad, ref_inp1_grad, dtype)
    utils.gems_assert_close(res_inp2_grad, ref_inp2_grad, dtype)


@pytest.mark.silu_and_mul_with_clamp_out
@pytest.mark.parametrize("shape", SILU_AND_MUL_WITH_CLAMP_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("limit", SILU_AND_MUL_WITH_CLAMP_LIMITS)
def test_silu_and_mul_with_clamp_out(shape, dtype, limit):
    packed = torch.randn(shape, dtype=dtype, device=flaggems_vllm.device)
    d = packed.shape[-1] // 2
    inp1 = packed[..., :d]
    inp2 = packed[..., d:]

    ref_out = _torch_reference(
        utils.to_reference(inp1).float(), utils.to_reference(inp2).float(), limit
    )

    out = torch.empty_like(inp1)
    ret = flaggems_vllm.silu_and_mul_with_clamp_out(inp1, inp2, out, limit)

    assert ret is out
    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.silu_and_mul_with_clamp
def test_silu_and_mul_with_clamp_boundary_gradients():
    device = flaggems_vllm.device
    x = torch.tensor([3.0, 1.0, 1.0], device=device, requires_grad=True)
    y = torch.tensor([1.0, -3.0, 3.0], device=device, requires_grad=True)
    ref = _torch_reference(x, y, 3.0)
    result = flaggems_vllm.silu_and_mul_with_clamp(x, y, 3.0)
    expected = torch.autograd.grad(ref.sum(), (x, y))
    actual = torch.autograd.grad(result.sum(), (x, y))
    for grad, ref_grad in zip(actual, expected):
        utils.gems_assert_close(grad, ref_grad, x.dtype)
