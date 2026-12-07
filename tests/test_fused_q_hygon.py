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

import importlib

import pytest
import torch

import flaggems_vllm as gems
from baseline import fused_q as workload
from tests.test_fused_q import assert_benchmark_case, rope

pytestmark = [
    pytest.mark.fused_q,
    pytest.mark.skipif(gems.vendor_name != "hygon", reason="requires Hygon GPU"),
]
HYGON_OUT_BINDINGS = [
    binding
    for binding in workload.grid()
    if binding["num_tokens"] in (1, 6, 24)
    or (binding["num_tokens"] == 96 and binding["num_heads"] in (32, 64))
]
HYGON_OUT_SHAPES = frozenset(tuple(workload.key_shape(b)) for b in HYGON_OUT_BINDINGS)


def require_hygon_operator():
    if not torch.cuda.is_available():
        pytest.fail("Hygon backend selected, but no GPU is available")
    module = importlib.import_module("flaggems_vllm.runtime.backend._hygon.ops.fused_q")
    assert gems.fused_q is module.fused_q, "Public fused_q must use the Hygon backend"
    return gems.fused_q


def build_hygon_inputs(binding, dtype):
    _, reference = workload.build_inputs(binding, dtype, "cpu")
    values = {
        name: value.to(gems.device) if isinstance(value, torch.Tensor) else value
        for name, value in reference.items()
    }
    return reference, values


def allocate_hygon_slot(values):
    q_pe = values["q_pe"]
    n, h = q_pe.shape[:2]
    module = importlib.import_module("flaggems_vllm.runtime.backend._hygon.ops.fused_q")
    slot = module.allocate_fused_q_slot(n, h, device=q_pe.device)
    assert slot is not None
    return slot


def prepare_hygon_slot(slot, values):
    module = importlib.import_module("flaggems_vllm.runtime.backend._hygon.ops.fused_q")
    return module.prepare_fused_q_out(slot, values)


def assert_hygon_outputs(reference, values, outputs):
    fp8 = torch.float8_e4m3fn
    assert isinstance(outputs, tuple) and len(outputs) == 3
    assert tuple(out.dtype for out in outputs) == (fp8, torch.float32, fp8)
    device = values["q_pe"].device
    assert all(out.device == device and out.is_contiguous() for out in outputs)
    cpu_outputs = (
        outputs[0].view(torch.uint8).cpu().view(fp8),
        outputs[1].cpu(),
        outputs[2].view(torch.uint8).cpu().view(fp8),
    )
    assert all(torch.isfinite(out.float()).all() for out in cpu_outputs)
    assert_benchmark_case(reference, cpu_outputs)
    for name, value in reference.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(values[name].cpu(), value), f"Input {name} was modified"


@pytest.fixture(scope="module")
def hygon_operator():
    return require_hygon_operator()


@pytest.mark.parametrize(
    "binding", workload.grid(), ids=lambda b: f"n{b['num_tokens']}_h{b['num_heads']}"
)
def test_fused_q_hygon(binding, hygon_operator, request):
    if request.config.getoption("quick", default=False) and binding["num_tokens"] > 96:
        pytest.skip("--quick excludes large workloads")
    reference, values = build_hygon_inputs(binding, torch.bfloat16)
    assert_hygon_outputs(reference, values, hygon_operator(**values))


@pytest.mark.parametrize(
    "binding",
    HYGON_OUT_BINDINGS,
    ids=lambda b: f"n{b['num_tokens']}_h{b['num_heads']}",
)
def test_fused_q_hygon_out(binding, hygon_operator):
    reference, values = build_hygon_inputs(binding, torch.bfloat16)
    q_pe = values["q_pe"]
    padded = q_pe.new_empty((*q_pe.shape[:-1], 192))
    padded_pe = padded[..., 128:]
    padded_pe.copy_(q_pe)
    values["q_pe"] = padded_pe
    values["ql_nope"] = values["ql_nope"].transpose(0, 1).contiguous().transpose(0, 1)
    slot = allocate_hygon_slot(values)
    allocated = hygon_operator(**values)
    outputs = hygon_operator(**values, out=slot)
    assert all(actual is buffer for actual, buffer in zip(outputs, slot))
    assert_hygon_outputs(reference, values, outputs)
    for out, expected in zip(outputs, allocated):
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        out.view(torch.uint8).fill_(0xA5)

    prepared = prepare_hygon_slot(slot, values)
    outputs = hygon_operator(**values, out=prepared)
    assert all(actual is buffer for actual, buffer in zip(outputs, slot))
    assert_hygon_outputs(reference, values, outputs)
    for out, expected in zip(outputs, allocated):
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


def test_fused_q_hygon_out_slot_lifetime(hygon_operator):
    binding = workload.binding_from_shape((24, 64, 512, 64, 32, 128))
    reference, values = build_hygon_inputs(binding, torch.bfloat16)
    first = allocate_hygon_slot(values)
    second = allocate_hygon_slot(values)
    hygon_operator(**values, out=first)

    changed = dict(
        reference,
        q_scale=torch.tensor([0.75], dtype=torch.float32),
        index_weights_head_scale=0.25,
    )
    rebound = dict(
        values,
        q_scale=changed["q_scale"].to(values["q_pe"].device),
        index_weights_head_scale=changed["index_weights_head_scale"],
    )
    hygon_operator(**rebound, out=second)
    assert_hygon_outputs(reference, values, first)
    assert_hygon_outputs(changed, rebound, second)

    hygon_operator(**rebound, out=first)
    assert_hygon_outputs(changed, rebound, first)


@pytest.mark.parametrize("n,h", [(6, 32), (96, 32), (96, 64)])
def test_fused_q_hygon_prepared_out_rebinds_inputs(n, h, hygon_operator):
    binding = workload.binding_from_shape((n, h, 512, 64, 32, 128))
    reference, values = build_hygon_inputs(binding, torch.bfloat16)
    slot = allocate_hygon_slot(values)
    prepared = prepare_hygon_slot(slot, values)
    changed = dict(
        reference,
        q_scale=torch.tensor([0.75], dtype=torch.float32),
        index_weights_head_scale=0.25,
    )
    values["q_scale"].copy_(changed["q_scale"])
    values["index_weights_head_scale"] = changed["index_weights_head_scale"]
    assert_hygon_outputs(changed, values, hygon_operator(**values, out=prepared))

    # Switching to a new tensor requires alias validation for the new binding.
    rebound = dict(values, q_scale=values["q_scale"].clone())
    with pytest.raises(ValueError, match="different fused_q input binding"):
        hygon_operator(**rebound, out=prepared)
    rebound_out = prepare_hygon_slot(slot, rebound)
    assert_hygon_outputs(changed, rebound, hygon_operator(**rebound, out=rebound_out))


def test_fused_q_hygon_prepared_out_validates_setup_and_flags(hygon_operator):
    binding = workload.binding_from_shape((6, 16, 512, 64, 32, 128))
    _, values = build_hygon_inputs(binding, torch.bfloat16)
    slot = allocate_hygon_slot(values)
    prepared = prepare_hygon_slot(slot, values)
    for invalid in (
        dict(values, positions=values["positions"][:1]),
        dict(values, q_scale=values["q_scale"].to(torch.bfloat16)),
        dict(values, ql_nope=values["ql_nope"][..., ::2]),
    ):
        with pytest.raises(ValueError, match="supported BF16"):
            prepare_hygon_slot(slot, invalid)

    for flags in (
        {"has_indexer": False},
        {"index_rope_interleave": True},
        {"quantize_mqa": False},
    ):
        invalid = dict(values, **flags)
        with pytest.raises(ValueError, match="supported BF16"):
            prepare_hygon_slot(slot, invalid)
        with pytest.raises(ValueError, match="supported BF16"):
            hygon_operator(**invalid, out=prepared)


def test_fused_q_hygon_out_rejects_invalid_buffers(hygon_operator):
    binding = workload.binding_from_shape((6, 16, 512, 64, 32, 128))
    _, values = build_hygon_inputs(binding, torch.bfloat16)
    index_q, weights, mqa_q = allocate_hygon_slot(values)
    module = importlib.import_module("flaggems_vllm.runtime.backend._hygon.ops.fused_q")
    assert module.allocate_fused_q_slot(96, 16) is None
    invalid = (
        (index_q, weights),
        (index_q[:1], weights, mqa_q),
        (index_q, values["index_weights"], mqa_q),
        (index_q, weights, mqa_q.view(torch.uint8)),
    )
    for slot in invalid:
        with pytest.raises(ValueError, match="out"):
            hygon_operator(**values, out=slot)
        with pytest.raises(ValueError, match="out"):
            prepare_hygon_slot(slot, values)

    bf16_values = dict(values, quantize_mqa=False)
    with pytest.raises(ValueError, match="supported BF16"):
        hygon_operator(**bf16_values, out=(index_q, weights, mqa_q))


def test_fused_q_hygon_rebinds_scale(hygon_operator, request):
    if request.config.getoption("quick", default=False):
        pytest.skip("--quick excludes large workloads")
    binding = workload.binding_from_shape((1536, 64, 512, 64, 32, 128))
    reference, values = build_hygon_inputs(binding, torch.bfloat16)
    first = hygon_operator(**values)

    # Rebind the scale pointer and scalar while the first outputs stay live.
    changed = dict(
        reference,
        q_scale=torch.tensor([0.75], dtype=torch.float32),
        index_weights_softmax_scale=0.0625,
    )
    rebound = dict(
        values,
        q_scale=changed["q_scale"].to(values["q_pe"].device),
        index_weights_softmax_scale=changed["index_weights_softmax_scale"],
    )
    second = hygon_operator(**rebound)
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(first, second))
    assert_hygon_outputs(changed, rebound, second)
    assert_hygon_outputs(reference, values, first)


def test_fused_q_hygon_bf16_query_without_indexer(hygon_operator):
    reference, values = build_hygon_inputs(
        workload.binding_from_shape((6, 16, 512, 64, 32, 128)), torch.bfloat16
    )
    _, _, actual = hygon_operator(**dict(values, has_indexer=False, quantize_mqa=False))
    expected = rope(
        reference["q_pe"],
        reference["positions"][:, None].expand(6, 16),
        reference["q_pe_cos_sin_cache"],
        True,
    ).to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16 and actual.device == values["q_pe"].device
    torch.testing.assert_close(actual.cpu(), expected)


def test_fused_q_hygon_empty_tokens(hygon_operator):
    _, values = build_hygon_inputs(workload.grid()[0], torch.bfloat16)
    for name in ("positions", "q_pe", "index_q", "ql_nope", "index_weights"):
        values[name] = values[name][:0]
    outputs = hygon_operator(**values)
    assert tuple(out.shape for out in outputs) == ((0, 32, 128), (0, 32), (0, 16, 576))
    assert tuple(out.dtype for out in outputs) == (
        torch.float8_e4m3fn,
        torch.float32,
        torch.float8_e4m3fn,
    )
    assert all(out.device == values["q_pe"].device for out in outputs)
