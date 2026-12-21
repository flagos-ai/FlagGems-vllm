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

import itertools

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils

M_VALUES = [1, 33, 64, 222]
TOP_KS = [2, 6]
K_VALUES = [128, 511, 1024]
MOE_SHAPES = list(itertools.product(M_VALUES, TOP_KS, K_VALUES))


@pytest.mark.moe_sum
@pytest.mark.parametrize("shape", MOE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_moe_sum(shape, dtype):
    m, topk, k = shape
    inp1 = torch.randn((m, topk, k), dtype=dtype, device=flaggems_vllm.device)
    res_out = torch.empty((m, k), dtype=dtype, device=flaggems_vllm.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_out = torch.sum(ref_inp1, dim=1)

    flaggems_vllm.moe_sum(inp1, res_out)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.moe_sum
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_moe_sum_excludes_invalid_routes(mapped, index_dtype):
    if flaggems_vllm.vendor_name != "nvidia":
        pytest.skip("CUDA routed reduction test")
    device = flaggems_vllm.device
    values = torch.ones((2, 4, 13), dtype=torch.bfloat16, device=device)
    output = torch.empty((2, 13), dtype=values.dtype, device=device)
    ids = torch.empty((2, 8), dtype=index_dtype, device=device)[:, ::2]
    expert_map = torch.tensor([-1, 1, 0], dtype=torch.int32, device=device)
    active_map = expert_map if mapped else None

    def prepare(state):
        rows = ((-1, 0, 1, 2), (-1, -1, -1, -1))
        if state:
            rows = ((-1, -1, -1, -1), (2, 1, -1, 0))
        ids.copy_(torch.tensor(rows, dtype=index_dtype, device=device))
        valid = ids >= 0
        if mapped:
            valid &= ids != 0
        values.copy_(torch.where(valid[..., None], 2.0, float("nan")))
        output.fill_(float("nan"))
        return (2 * valid.sum(-1, keepdim=True)).expand_as(output).to(output.dtype)

    expected = prepare(False)
    flaggems_vllm.moe_sum(values, output, ids, active_map)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    if (
        hasattr(torch.ops._moe_C, "moe_sum")
        and len(torch.ops._moe_C.moe_sum.default._schema.arguments) == 4
    ):
        native = torch.empty_like(output)
        torch.ops._moe_C.moe_sum(values, native, ids, active_map)
        torch.testing.assert_close(native, expected, atol=0, rtol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flaggems_vllm.moe_sum(values, output, ids, active_map)
    for state in (False, True, False):
        expected = prepare(state)
        graph.replay()
        torch.testing.assert_close(output, expected, atol=0, rtol=0)


@pytest.mark.moe_sum
@pytest.mark.parametrize("use_weights", [False, True])
def test_metax_moe_sum_masks_invalid_routes(use_weights):
    if flaggems_vllm.vendor_name != "metax":
        pytest.skip("MetaX routed reduction test")
    from flaggems_vllm.runtime.backend._metax.fused.moe_sum import (
        moe_sum as metax_moe_sum,
    )

    device = flaggems_vllm.device
    m, topk, hidden = 4, 8, 2048
    values = torch.full(
        (m, topk, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    # Use a non-contiguous view to exercise stride handling.
    ids_backing = torch.empty((m, topk * 2), dtype=torch.int32, device=device)
    ids = ids_backing[:, ::2]
    rows = (
        (0, 1, 2, 3, 4, 5, 6, 7),
        (-1, -1, -1, -1, -1, -1, -1, -1),
        (0, 256, -5, 1, 2, 3, -1, 7),
        (255, 254, 253, 252, 251, 250, 249, 248),
    )
    ids.copy_(torch.tensor(rows, dtype=torch.int32, device=device))
    valid = (ids >= 0) & (ids < 256)
    fill = (
        torch.arange(1, topk + 1, device=device, dtype=torch.bfloat16)
        .view(1, topk, 1)
        .expand(m, topk, hidden)
    )
    values.copy_(
        torch.where(valid[..., None], fill, torch.full_like(values, float("nan")))
    )
    weights = None
    if use_weights:
        weights = torch.where(
            valid,
            torch.full_like(valid, 0.5, dtype=torch.float32),
            torch.full_like(valid, float("nan"), dtype=torch.float32),
        )
    out = torch.full((m, hidden), float("nan"), dtype=values.dtype, device=device)
    metax_moe_sum(values, out, weights, ids, 256)
    base = fill.float()
    if weights is not None:
        base = base * weights[..., None]
    expected = (
        torch.where(valid[..., None], base, torch.zeros_like(base))
        .sum(dim=1)
        .to(out.dtype)
    )
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert torch.isfinite(out).all()


@pytest.mark.moe_sum
def test_metax_moe_sum_masks_invalid_routes_generic_shape():
    if flaggems_vllm.vendor_name != "metax":
        pytest.skip("MetaX routed reduction test")
    from flaggems_vllm.runtime.backend._metax.fused.moe_sum import (
        moe_sum as metax_moe_sum,
    )

    device = flaggems_vllm.device
    m, topk, hidden = 2, 4, 64
    values = torch.full(
        (m, topk, hidden), float("nan"), dtype=torch.float32, device=device
    )
    ids = torch.tensor(
        ((0, 1, -1, 10), (-1, -1, -1, -1)), dtype=torch.int32, device=device
    )
    valid = (ids >= 0) & (ids < 8)
    values.copy_(torch.where(valid[..., None], torch.full_like(values, 2.0), values))
    out = torch.full((m, hidden), float("nan"), dtype=values.dtype, device=device)
    metax_moe_sum(values, out, None, ids, 8)
    expected = (valid.sum(dim=1, keepdim=True) * 2.0).expand(m, hidden).to(out.dtype)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert torch.isfinite(out).all()
