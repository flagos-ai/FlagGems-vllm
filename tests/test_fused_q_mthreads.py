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
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.device_info import get_device_capability
from tests.test_fused_q import assert_benchmark_case, rope

pytestmark = [
    pytest.mark.fused_q,
    pytest.mark.skipif(
        gems.vendor_name != "mthreads", reason="requires Moore Threads MUSA"
    ),
]


def require_mthreads_operator():
    if not torch_device_fn.is_available():
        pytest.fail("MUSA backend selected, but no MUSA device is available")
    if get_device_capability() < (3, 1):
        pytest.skip("requires native float8_e4m3fn support on MUSA")
    module = importlib.import_module(
        "flaggems_vllm.runtime.backend._mthreads.ops.fused_q"
    )
    assert gems.fused_q is module.fused_q, "Public fused_q must use the MUSA backend"
    return gems.fused_q


def build_mthreads_inputs(binding, dtype):
    _, reference = workload.build_inputs(binding, dtype, "cpu")
    values = {
        name: value.to(gems.device) if isinstance(value, torch.Tensor) else value
        for name, value in reference.items()
    }
    return reference, values


def assert_mthreads_outputs(reference, values, outputs):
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
def mthreads_operator():
    return require_mthreads_operator()


def test_musa_public_dispatch(mthreads_operator):
    from flaggems_vllm.runtime.backend._mthreads.ops.fused_q import fused_q

    assert mthreads_operator is fused_q


@pytest.mark.parametrize(
    "binding", workload.grid(), ids=lambda b: f"n{b['num_tokens']}_h{b['num_heads']}"
)
def test_fused_q_mthreads(binding, mthreads_operator, request):
    if request.config.getoption("quick", default=False) and binding["num_tokens"] > 96:
        pytest.skip("--quick excludes large workloads")
    reference, values = build_mthreads_inputs(binding, torch.bfloat16)
    assert_mthreads_outputs(reference, values, mthreads_operator(**values))


@pytest.mark.parametrize("q_scale", [0.5, 0.37, 2.0])
def test_fused_q_mthreads_n1_h16_paired_flat(q_scale, mthreads_operator, monkeypatch):
    module = importlib.import_module(
        "flaggems_vllm.runtime.backend._mthreads.ops.fused_q"
    )
    kernel = module._n1_h16_kernel
    grids = []

    class RecordingKernel:
        def __getitem__(self, grid):
            grids.append(grid)
            return kernel[grid]

    monkeypatch.setattr(module, "_n1_h16_kernel", RecordingKernel())
    reference, values = build_mthreads_inputs(
        workload.binding_from_shape((1, 16, 512, 64, 32, 128)), torch.bfloat16
    )
    reference["q_scale"] = torch.tensor([q_scale], dtype=torch.float32)
    values["q_scale"] = reference["q_scale"].to(values["q_pe"].device)
    outputs = mthreads_operator(**values)
    assert grids == [(1, 48)]
    assert_mthreads_outputs(reference, values, outputs)


@pytest.mark.parametrize(("n", "h"), [(1, 16), (384, 64), (1536, 64)])
def test_fused_q_mthreads_rebinds_scale(n, h, mthreads_operator, request):
    if request.config.getoption("quick", default=False) and n > 96:
        pytest.skip("--quick excludes large workloads")
    binding = workload.binding_from_shape((n, h, 512, 64, 32, 128))
    reference, values = build_mthreads_inputs(binding, torch.bfloat16)
    first = mthreads_operator(**values)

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
    second = mthreads_operator(**rebound)
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(first, second))
    assert_mthreads_outputs(changed, rebound, second)
    assert_mthreads_outputs(reference, values, first)


def test_fused_q_mthreads_bf16_query_without_indexer(mthreads_operator):
    reference, values = build_mthreads_inputs(
        workload.binding_from_shape((6, 16, 512, 64, 32, 128)), torch.bfloat16
    )
    _, _, actual = mthreads_operator(
        **dict(
            values,
            index_q=None,
            index_q_cos_sin_cache=None,
            index_weights=None,
            has_indexer=False,
            quantize_mqa=False,
        )
    )
    expected = rope(
        reference["q_pe"],
        reference["positions"][:, None].expand(6, 16),
        reference["q_pe_cos_sin_cache"],
        True,
    ).to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16 and actual.device == values["q_pe"].device
    torch.testing.assert_close(actual.cpu(), expected)


def test_fused_q_mthreads_empty_tokens(mthreads_operator):
    _, values = build_mthreads_inputs(workload.grid()[0], torch.bfloat16)
    for name in ("positions", "q_pe", "index_q", "ql_nope", "index_weights"):
        values[name] = values[name][:0]
    outputs = mthreads_operator(**values)
    assert tuple(out.shape for out in outputs) == ((0, 32, 128), (0, 32), (0, 16, 576))
    assert tuple(out.dtype for out in outputs) == (
        torch.float8_e4m3fn,
        torch.float32,
        torch.float8_e4m3fn,
    )
    assert all(out.device == values["q_pe"].device for out in outputs)
