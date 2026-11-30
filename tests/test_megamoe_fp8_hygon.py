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

"""Check input preparation for Hygon FP8 MegaMoE on one gfx938 device."""

import pytest
import torch

from flaggems_vllm.runtime.backend._hygon.mega.megamoe_fp8.preprocess import (
    prepare_hidden,
)


def _is_gfx938():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"


pytestmark = pytest.mark.skipif(not _is_gfx938(), reason="requires one gfx938 device")


def _inputs(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn(
        (rows, 5120), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    ids = torch.rand((rows, 384), device="cuda", generator=generator).topk(6).indices
    weights = torch.randn((rows, 6), device="cuda", generator=generator).softmax(dim=1)
    hidden[0].zero_()
    ids[:, 0] = -1
    weights[:, 0] = 0
    weights[:, 1] = 0
    return hidden, ids, weights


def _outputs(hidden, ids, weights):
    return (
        torch.empty_like(hidden, dtype=torch.float8_e4m3fn),
        torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device),
        torch.empty_like(ids),
        torch.empty_like(ids, dtype=torch.int32),
        torch.empty_like(weights),
    )


def _check(inputs, outputs, placement):
    hidden, ids, weights = inputs
    quantized, scales, remapped_ids, active_ids, route_weights = outputs
    x = hidden.float()
    expected_scales = x.abs().amax(dim=1).clamp_min(1.0e-4) / 448.0
    torch.testing.assert_close(scales, expected_scales, rtol=2e-7, atol=0)
    normalized = (x / expected_scales[:, None]).clamp(-448.0, 448.0)

    # The hardware reciprocal can select either FP8 neighbor at a midpoint.
    # Check distance to the independently rounded value in FP8 ULPs.
    reference = normalized.to(torch.float8_e4m3fn).float()
    actual = quantized.float()
    _, exponent = torch.frexp(reference.abs())
    ulp = torch.exp2((exponent - 4).float()).clamp_min(2.0**-9)
    assert torch.isfinite(actual).all()
    assert ((actual - reference).abs() <= ulp).all()
    # Away from a midpoint the selected FP8 value must agree.
    distance = (normalized - reference).abs()
    stable = distance < 0.20 * ulp
    assert torch.equal(actual[stable], reference[stable])
    assert torch.count_nonzero(actual[0]) == 0

    expected_ids = ids
    if placement is not None:
        expected_ids = torch.where(ids >= 0, placement[ids.clamp_min(0)], ids)
    torch.testing.assert_close(remapped_ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(
        active_ids, torch.where(weights != 0, expected_ids, -1).int(), rtol=0, atol=0
    )
    torch.testing.assert_close(route_weights, weights, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("rows", "remap"),
    [(1, False), (17, True), (1024, True)],
    ids=["zero", "tail", "long"],
)
def test_megamoe_fp8_hygon_prepare_hidden(rows, remap):
    inputs = _inputs(rows, seed=21)
    outputs = _outputs(*inputs)
    placement = torch.arange(383, -1, -1, device="cuda") if remap else None
    prepare_hidden(*inputs, *outputs, placement=placement)
    _check(inputs, outputs, placement)


def test_megamoe_fp8_hygon_prepare_hidden_graph():
    inputs = _inputs(17, seed=21)
    changed = _inputs(17, seed=42)
    outputs = _outputs(*inputs)
    placement = torch.arange(383, -1, -1, device="cuda")
    epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
    status = torch.zeros_like(epoch)

    def prepare():
        prepare_hidden(
            *inputs,
            *outputs,
            placement=placement,
            device_epoch=epoch,
            sync_status=status,
        )

    prepare()
    epoch.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prepare()

    graph.replay()
    _check(inputs, outputs, placement)
    assert epoch.item() == 1
    for destination, source in zip(inputs, changed):
        destination.copy_(source)
    graph.replay()
    _check(inputs, outputs, placement)
    assert epoch.item() == 2
    assert status.item() == 0

    epoch.fill_(0x3FFFFFFE)
    graph.replay()
    assert epoch.item() == 0x3FFFFFFE
    assert status.item() == 1
