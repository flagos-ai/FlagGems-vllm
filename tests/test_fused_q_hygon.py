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


@pytest.mark.parametrize("n,h", [(1, 16), (24, 64), (96, 32)])
def test_fused_q_hygon_strided_inputs(n, h, hygon_operator):
    binding = workload.binding_from_shape((n, h, 512, 64, 32, 128))
    reference, values = build_hygon_inputs(binding, torch.bfloat16)
    contiguous_outputs = hygon_operator(**values)

    q_pe = values["q_pe"]
    padded = q_pe.new_empty((*q_pe.shape[:-1], 192))
    padded_pe = padded[..., 128:]
    padded_pe.copy_(q_pe)
    strided_values = dict(
        values,
        q_pe=padded_pe,
        ql_nope=values["ql_nope"].transpose(0, 1).contiguous().transpose(0, 1),
    )
    strided_outputs = hygon_operator(**strided_values)
    assert_hygon_outputs(reference, strided_values, strided_outputs)
    for actual, expected in zip(strided_outputs, contiguous_outputs):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize(
    "n,h,scale",
    [(24, 64, 0.75), (24, 64, 0.37), (1536, 64, 0.75)],
)
def test_fused_q_hygon_rebinds_scale(n, h, scale, hygon_operator, request):
    if request.config.getoption("quick", default=False) and n > 96:
        pytest.skip("--quick excludes large workloads")
    binding = workload.binding_from_shape((n, h, 512, 64, 32, 128))
    reference, values = build_hygon_inputs(binding, torch.bfloat16)
    first = hygon_operator(**values)
    first_snapshot = tuple(t.view(torch.uint8).clone() for t in first)

    # Rebind the scale pointer and scalar while the first outputs stay live.
    changed = dict(
        reference,
        q_scale=torch.tensor([scale], dtype=torch.float32),
        index_weights_softmax_scale=0.0625,
    )
    rebound = dict(
        values,
        q_scale=changed["q_scale"].to(values["q_pe"].device),
        index_weights_softmax_scale=changed["index_weights_softmax_scale"],
    )
    second = hygon_operator(**rebound)
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(first, second))
    assert all(
        a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
        for a, b in zip(first, second)
    )
    assert all(
        torch.equal(t.view(torch.uint8), snap) for t, snap in zip(first, first_snapshot)
    )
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
