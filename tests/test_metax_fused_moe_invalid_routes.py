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

import flaggems_vllm as gems
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops.fused_moe import _fused_experts_impl
from flaggems_vllm.runtime.backend._metax.ops.moe_sum import (
    moe_sum as metax_moe_sum,
)

pytestmark = [
    pytest.mark.fused_experts_impl,
    pytest.mark.skipif(gems.vendor_name != "metax", reason="requires MetaX GPU"),
]

QWEN_E, QWEN_H, QWEN_I, QWEN_TOPK = 256, 2048, 128, 8


@pytest.fixture(scope="module")
def qwen_weights():
    device = gems.device
    torch.manual_seed(1234)
    w1 = torch.randn(
        QWEN_E,
        2 * QWEN_I,
        QWEN_H,
        device=device,
        dtype=torch.bfloat16,
    ) * (QWEN_H**-0.5)
    w2 = torch.randn(
        QWEN_E, QWEN_H, QWEN_I, device=device, dtype=torch.bfloat16
    ) * (QWEN_I**-0.5)
    return w1, w2


@pytest.mark.moe_sum
@pytest.mark.parametrize("use_weights", [False, True])
def test_metax_moe_sum_masks_invalid_routes(use_weights):
    device = gems.device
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
    device = gems.device
    m, topk, hidden = 2, 4, 64
    values = torch.full(
        (m, topk, hidden), float("nan"), dtype=torch.float32, device=device
    )
    ids = torch.tensor(
        ((0, 1, -1, 10), (-1, -1, -1, -1)), dtype=torch.int32, device=device
    )
    valid = (ids >= 0) & (ids < 8)
    values.copy_(
        torch.where(valid[..., None], torch.full_like(values, 2.0), values)
    )
    out = torch.full((m, hidden), float("nan"), dtype=values.dtype, device=device)
    metax_moe_sum(values, out, None, ids, 8)
    expected = (valid.sum(dim=1, keepdim=True) * 2.0).expand(m, hidden).to(out.dtype)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert torch.isfinite(out).all()


def _valid_route_reference(hidden, w1, w2, topk_weights, topk_ids):
    num_experts, _, hidden_size = w1.shape
    intermediate = w2.shape[-1]
    out = torch.zeros(
        hidden.shape[0], hidden_size, device=hidden.device, dtype=torch.float32
    )
    for token in range(hidden.shape[0]):
        x = hidden[token].float()
        for slot in range(topk_ids.shape[1]):
            expert = int(topk_ids[token, slot].item())
            if expert < 0 or expert >= num_experts:
                continue
            z = x @ w1[expert].float().T
            gate, up = z[:intermediate], z[intermediate:]
            act = torch.nn.functional.silu(gate) * up
            r = act @ w2[expert].float().T
            out[token] += topk_weights[token, slot].float() * r
    return out.to(hidden.dtype)


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("num_tokens", [1, 8, 9, 19])
def test_metax_fused_experts_invalid_routes(num_tokens, qwen_weights):
    device = gems.device
    w1, w2 = qwen_weights
    torch.manual_seed(100 + num_tokens)
    hidden = (
        torch.randn(num_tokens, QWEN_H, device=device, dtype=torch.bfloat16) * 0.5
    )
    logits = torch.randn(
        num_tokens, QWEN_E, device=device, dtype=torch.bfloat16
    )
    probs = torch.softmax(logits.float(), dim=-1)
    topk_weights, topk_ids = torch.topk(probs, QWEN_TOPK, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(
        torch.float32
    )
    topk_ids = topk_ids.to(torch.int32)

    # Row 0: padding (-1) plus an out-of-range positive expert id.
    topk_ids[0, -2:] = -1
    topk_weights[0, -2:] = 0.0
    topk_ids[0, 0] = QWEN_E + 3
    topk_weights[0, 0] = 0.0
    # Repeated request shapes: M=8 is naive + deferred router weight.
    if num_tokens >= 8:
        topk_ids[-1, 0] = QWEN_E + 3
        topk_weights[-1, 0] = 0.0
    if num_tokens >= 9:
        topk_ids[-1, :] = -1
        topk_weights[-1, :] = 0.0

    # Poison caller-supplied workspaces with NaN: aligned routes skip invalid
    # ids during scatter, leaving those GEMM2 cache slots uninitialized.
    workspace2 = torch.full(
        (num_tokens * QWEN_TOPK * max(2 * QWEN_I, QWEN_H),),
        float("nan"),
        device=device,
        dtype=hidden.dtype,
    )
    workspace13 = torch.full(
        (num_tokens * QWEN_TOPK * QWEN_I,),
        float("nan"),
        device=device,
        dtype=hidden.dtype,
    )
    out = torch.full_like(hidden, float("nan"))
    result = _fused_experts_impl(
        hidden,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation="silu",
        global_num_experts=QWEN_E,
        out=out,
        workspace13=workspace13,
        workspace2=workspace2,
    )
    torch_device_fn.synchronize()
    assert torch.isfinite(result).all()

    ref = _valid_route_reference(hidden, w1, w2, topk_weights, topk_ids)
    all_invalid = ~(topk_ids >= 0).any(dim=1)
    if all_invalid.any():
        assert torch.equal(
            result[all_invalid], torch.zeros_like(result[all_invalid])
        )
    valid_rows = ~all_invalid
    atol = max(1e-2, ref[valid_rows].abs().max().item() * 1e-5)
    torch.testing.assert_close(
        result[valid_rows], ref[valid_rows], rtol=1e-1, atol=atol
    )
