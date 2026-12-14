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


from functools import lru_cache

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops.megagate import (
    PROFILES,
    UnpreparedShapeError,
)

pytestmark = [
    pytest.mark.megagate,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "mthreads"
        or not torch_device_fn.is_available()
        or torch_device_fn.get_device_capability() != (3, 1),
        reason="requires MUSA MP31",
    ),
]


def _inputs(tokens, seed=None):
    generator = torch.Generator(device="musa").manual_seed(
        tokens if seed is None else seed
    )
    x = torch.randn(
        (tokens, 7168), device="musa", dtype=torch.bfloat16, generator=generator
    )
    weight = (
        torch.randn(
            (256, 7168), device="musa", dtype=torch.bfloat16, generator=generator
        )
        / 7168**0.5
    )
    bias = torch.randn((256,), device="musa", generator=generator) * 0.1
    return x, weight, bias


def _reference(x, weight, bias):
    scores = (x @ weight.T).float().sigmoid()
    ranking = scores + bias
    group_scores = ranking.reshape(-1, 8, 32).topk(2, dim=2).values.sum(dim=2)
    groups = group_scores.argsort(dim=1, descending=True, stable=True)[:, :4]
    mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, groups, True)
    ranking = ranking.masked_fill(~mask.repeat_interleave(32, dim=1), -torch.inf)
    ids = ranking.argsort(dim=1, descending=True, stable=True)[:, :8]
    top_scores = scores.gather(1, ids)
    return 2.5 * top_scores / top_scores.sum(dim=1, keepdim=True), ids.int()


@pytest.mark.parametrize(("tokens", "seed"), ((1028, 13), (3076, 26), (3805, 29)))
def test_megagate_mthreads_sigmoid_rounding(tokens, seed):
    inputs = _inputs(tokens, seed)
    context = flaggems_vllm.create_megagate_context()
    context.prepare(*inputs)
    weights, ids = flaggems_vllm.megagate(*inputs, context=context)
    expected_weights, expected_ids = _reference(*inputs)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(weights, expected_weights, atol=5e-5, rtol=5e-4)


def test_megagate_mthreads_ties_and_rebind():
    inputs = _inputs(1028)
    context = flaggems_vllm.create_megagate_context()
    context.prepare(*inputs)
    first_weights, first_ids = flaggems_vllm.megagate(*inputs, context=context)
    weights, ids = flaggems_vllm.megagate(
        *(torch.zeros_like(tensor) for tensor in inputs), context=context
    )
    assert weights.data_ptr() != first_weights.data_ptr()
    assert ids.data_ptr() != first_ids.data_ptr()
    expected_ids = torch.arange(8, device="musa", dtype=torch.int32).expand_as(ids)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(weights, torch.full_like(weights, 2.5 / 8))


@pytest.mark.parametrize("tokens", (1028, 8276))
def test_megagate_mthreads_prepared_runner_uses_current_stream(tokens):
    inputs = _inputs(tokens)
    context = flaggems_vllm.create_megagate_context()
    context.prepare(*inputs)
    x, weight, bias = inputs
    storage = torch.empty(x.numel() + 8, dtype=x.dtype, device=x.device)
    offset_x = storage[8:].view_as(x)
    offset_x.copy_(-x)
    assert offset_x.data_ptr() % 256 == 16
    rebound = (offset_x, weight, bias)
    current = torch_device_fn.current_stream()
    other = torch_device_fn.Stream()
    other.wait_stream(current)
    with torch_device_fn.stream(other):
        other_weights, other_ids = flaggems_vllm.megagate(*rebound, context=context)
    weights, ids = flaggems_vllm.megagate(*inputs, context=context)
    current.wait_stream(other)
    for actual, args in (
        ((weights, ids), inputs),
        ((other_weights, other_ids), rebound),
    ):
        expected_weights, expected_ids = _reference(*args)
        torch.testing.assert_close(actual[1], expected_ids)
        torch.testing.assert_close(actual[0], expected_weights, atol=5e-5, rtol=5e-4)


def test_megagate_mthreads_breaks_group_ties_by_index():
    x, weight, bias = (torch.zeros_like(tensor) for tensor in _inputs(1028))
    # All group scores tie, but each chosen group contributes one top expert.
    bias[::32] = 1.0
    context = flaggems_vllm.create_megagate_context()
    context.prepare(x, weight, bias)
    _, ids = flaggems_vllm.megagate(x, weight, bias, context=context)
    expected = torch.tensor(
        [0, 32, 64, 96, 1, 2, 3, 4], device="musa", dtype=torch.int32
    ).expand_as(ids)
    torch.testing.assert_close(ids, expected)


def test_megagate_mthreads_rejects_unsupported_and_unprepared():
    inputs = _inputs(1028)
    x, weight, bias = inputs
    context = flaggems_vllm.create_megagate_context()
    with pytest.raises(NotImplementedError, match="dsv32"):
        flaggems_vllm.create_megagate_context(profile="unsupported")
    with pytest.raises(UnpreparedShapeError):
        flaggems_vllm.megagate(*inputs, context=context)
    with pytest.raises(ValueError, match="rejects T"):
        context.prepare(x[:1], weight, bias)
    with pytest.raises(TypeError, match="BF16"):
        context.prepare(x.float(), weight, bias)
    with pytest.raises(ValueError, match="contiguous"):
        context.prepare(x, weight, bias.repeat_interleave(2)[::2])
    with pytest.raises(ValueError, match="routed_scaling_factor"):
        context.prepare(*inputs, routed_scaling_factor=1.0)
    context.prepare(*inputs)
    context.close()
    with pytest.raises(UnpreparedShapeError):
        flaggems_vllm.megagate(*inputs, context=context)


_REFERENCE_CASES = [
    (name, tokens)
    for name, profile in PROFILES.items()
    for tokens in profile.supported_tokens
]


def _random_inputs(profile, tokens):
    generator = torch.Generator(device="musa").manual_seed(tokens)
    x = torch.randn(
        (tokens, profile.hidden),
        device="musa",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = (
        torch.randn(
            (profile.experts, profile.hidden),
            device="musa",
            dtype=torch.bfloat16,
            generator=generator,
        )
        / profile.hidden**0.5
    )
    bias = (
        torch.randn((profile.experts,), device="musa", generator=generator) * 0.1
        if profile.uses_correction_bias
        else None
    )
    return x, weight, bias


@lru_cache(maxsize=None)
def _supports_bf16_mm_fp32_output(device):
    # Older Torch-MUSA accepts out_dtype without using an FP32 output kernel.
    x = torch.ones((16, 4096), device=device, dtype=torch.bfloat16)
    weight = torch.ones((256, 4096), device=device, dtype=torch.bfloat16)
    try:
        result = torch.mm(x, weight.T, out_dtype=torch.float32)
    except TypeError:
        return False
    return result.dtype == torch.float32 and bool((result == 4096).all())


def _profile_reference(profile, x, weight, bias):
    if profile.routing == "grouped_sigmoid_bias":
        return _reference(x, weight, bias)
    if profile.routing == "sqrt_softplus_bias":
        if _supports_bf16_mm_fp32_output(x.device):
            logits = torch.mm(x, weight.T, out_dtype=torch.float32)
        else:
            logits = x.float() @ weight.T.float()
        scores = torch.nn.functional.softplus(logits).sqrt()
        ids = (scores + bias).argsort(dim=1, descending=True, stable=True)[
            :, : profile.topk
        ]
        picked = scores.gather(1, ids)
        return (
            picked / picked.sum(dim=1, keepdim=True) * profile.routed_scaling_factor,
            ids,
        )
    logits = (x @ weight.T).float()
    ids = logits.argsort(dim=1, descending=True, stable=True)[:, : profile.topk]
    return logits.gather(1, ids).softmax(dim=1), ids.int()


def _assert_dsv4_fp32_reference(inputs, weights, ids):
    x, weight, bias = inputs
    scores = torch.nn.functional.softplus(x.float() @ weight.T.float()).sqrt()
    ranking = scores + bias
    assert ids.dtype == torch.int64
    assert ids.shape == (x.shape[0], 6)
    sorted_ids = ids.sort(dim=1).values
    assert bool((sorted_ids[:, 1:] != sorted_ids[:, :-1]).all())
    # The independent FP32 GEMM may accumulate in a different order.
    # Check the ranking at each slot, including the top-k cutoff.
    torch.testing.assert_close(
        ranking.gather(1, ids),
        ranking.topk(6, dim=1).values,
        atol=2e-5,
        rtol=0,
    )
    selected = scores.gather(1, ids)
    expected_weights = 1.5 * selected / selected.sum(dim=1, keepdim=True)
    torch.testing.assert_close(weights, expected_weights, atol=5e-5, rtol=5e-4)


@pytest.mark.megagate
@pytest.mark.parametrize(("name", "tokens"), _REFERENCE_CASES)
def test_megagate_mthreads_reference_matrix(name, tokens):
    profile = PROFILES[name]
    inputs = _random_inputs(profile, tokens)
    context = flaggems_vllm.create_megagate_context(profile=name)
    context.prepare(*inputs)
    assert context.prepared_tokens == (tokens,)
    assert context.kernel_count_per_call == 1
    actual_weights, actual_ids = flaggems_vllm.megagate(*inputs, context=context)
    if profile.routing == "sqrt_softplus_bias" and not _supports_bf16_mm_fp32_output(
        inputs[0].device
    ):
        _assert_dsv4_fp32_reference(inputs, actual_weights, actual_ids)
        return
    expected_weights, expected_ids = _profile_reference(profile, *inputs)
    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(actual_weights, expected_weights, atol=5e-5, rtol=5e-4)


@pytest.mark.parametrize(("name", "tokens"), _REFERENCE_CASES)
def test_megagate_mthreads_graph_replay(name, tokens):
    profile = PROFILES[name]
    x, weight, bias = _random_inputs(profile, tokens)
    context = flaggems_vllm.create_megagate_context(profile=name)
    context.prepare(x, weight, bias)
    stream = torch_device_fn.Stream()
    stream.wait_stream(torch_device_fn.current_stream())
    with torch_device_fn.stream(stream):
        expected = flaggems_vllm.megagate(x, weight, bias, context=context)
        stream.synchronize()
        graph = torch_device_fn.MUSAGraph()
        with torch_device_fn.graph(graph, stream=stream):
            weights, ids = flaggems_vllm.megagate(x, weight, bias, context=context)
        graph.replay()
        torch.testing.assert_close((weights, ids), expected, rtol=0, atol=0)

        # Replay the same descriptors with all experts tied, including the
        # last partial token tile. Stable routing must prefer smaller IDs.
        x.zero_()
        if bias is not None:
            bias.zero_()
        graph.replay()
        tied_ids = torch.arange(profile.topk, device=x.device, dtype=ids.dtype)
        torch.testing.assert_close(ids, tied_ids.expand_as(ids))
        tied_weight = profile.routed_scaling_factor / profile.topk
        torch.testing.assert_close(weights, torch.full_like(weights, tied_weight))
    context.close()


@pytest.mark.parametrize(
    "name", ("dsv4_flash", "qwen_h2048_e256_k8", "qwen_h4096_e512_k10")
)
def test_megagate_mthreads_native_rebind_and_ties(name):
    profile = PROFILES[name]
    x, weight, bias = _random_inputs(profile, profile.supported_tokens[0])
    context = flaggems_vllm.create_megagate_context(profile=name)
    context.prepare(x, weight, bias)
    for activation, gate, correction in (
        (-x, weight.clone(), bias),
        (x.clone(), -weight, bias),
        (torch.zeros_like(x), weight, None if bias is None else torch.zeros_like(bias)),
    ):
        weights, indices = flaggems_vllm.megagate(
            activation, gate, correction, context=context
        )
        expected_weights, expected_ids = _profile_reference(
            profile, activation, gate, correction
        )
        torch.testing.assert_close(indices, expected_ids)
        torch.testing.assert_close(weights, expected_weights, atol=5e-5, rtol=5e-4)
    context.close()


def test_megagate_mthreads_qwen_prepared_runner_uses_current_stream():
    profile = PROFILES["qwen_h4096_e512_k10"]
    x, weight, _ = _random_inputs(profile, profile.supported_tokens[0])
    context = flaggems_vllm.create_megagate_context(profile=profile.name)
    context.prepare(x, weight)
    current = torch_device_fn.current_stream()
    other = torch_device_fn.Stream()
    other.wait_stream(current)
    with torch_device_fn.stream(other):
        weights2, ids2 = flaggems_vllm.megagate(x, weight, context=context)
    weights1, ids1 = flaggems_vllm.megagate(x, weight, context=context)
    current.wait_stream(other)
    expected_weights, expected_ids = _profile_reference(profile, x, weight, None)
    for weights, ids in ((weights1, ids1), (weights2, ids2)):
        torch.testing.assert_close(ids, expected_ids)
        torch.testing.assert_close(weights, expected_weights, atol=5e-5, rtol=5e-4)
