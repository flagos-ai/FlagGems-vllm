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
import warnings
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from baseline import fused_q as workload
from tests.test_fused_q import assert_benchmark_case
from tests.test_fused_q_ascend import assert_ascend_outputs, build_ascend_inputs
from tests.test_fused_q_hygon import (
    assert_hygon_outputs,
    build_hygon_inputs,
    require_hygon_operator,
)
from tests.test_fused_q_metax import (
    assert_metax_outputs,
    build_metax_inputs,
    require_metax_operator,
)
from tests.test_fused_q_mthreads import (
    assert_mthreads_outputs,
    build_mthreads_inputs,
    require_mthreads_operator,
)
from tests.test_fused_q_ppu import (
    assert_ppu_outputs,
    build_ppu_inputs,
    require_ppu_operator,
)

from . import base, consts

_VENDOR_BENCHMARKS = {
    "metax": (build_metax_inputs, assert_metax_outputs, require_metax_operator),
    "hygon": (build_hygon_inputs, assert_hygon_outputs, require_hygon_operator),
    "thead": (build_ppu_inputs, assert_ppu_outputs, require_ppu_operator),
    "mthreads": (
        build_mthreads_inputs,
        assert_mthreads_outputs,
        require_mthreads_operator,
    ),
}


def _require_enflame_operator():
    module = importlib.import_module(
        "flaggems_vllm.runtime.backend._enflame.ops.fused_q"
    )
    assert gems.fused_q is module.fused_q, "Public fused_q must use the enflame backend"
    return gems.fused_q


def _build_enflame_inputs(binding, dtype):
    _, reference = workload.build_inputs(binding, dtype, "cpu")
    values = {
        name: value.to(gems.device) if isinstance(value, torch.Tensor) else value
        for name, value in reference.items()
    }
    return reference, values


def _assert_enflame_outputs(reference, values, outputs):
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


def _native_reference():
    """vLLM's own fused_q, NVIDIA only; None elsewhere and on any failure."""
    if gems.vendor_name != "nvidia":
        return None
    try:
        from vllm.models.deepseek_v32.common.kernels import fused_q as native
    except Exception as exc:
        warnings.warn(
            f"vLLM fused_q unavailable: {type(exc).__name__}: {exc}; "
            "the FlagGems latency is reported and --base-data provides the speedup."
        )
        return None
    if not callable(native) or native is gems.fused_q:
        warnings.warn(
            "An independent vLLM native reference is unavailable; "
            "the FlagGems latency is reported and --base-data provides the speedup."
        )
        return None
    return native


class FusedQBenchmark(base.Benchmark):
    BASELINE_METRICS = ("latency_base", "speedup")
    DEFAULT_SHAPE_DESC = "N, H, NoPE, RoPE, index_heads, index_head_dim"

    def __init__(self, torch_op, gems_op):
        super().__init__(
            "fused_q",
            torch_op,
            gems_op=gems_op,
            dtypes=workload.DTYPES,
            is_inplace=workload.IS_INPLACE,
        )
        if self.torch_op is None:
            # No usable native baseline: report the FlagGems latency only;
            # --base-data still adds the normalized vs-base speedup.
            self.metrics = [
                metric for metric in self.metrics if metric not in self.BASELINE_METRICS
            ]
            self.to_bench_metrics = self.metrics
        if base.Config.mode not in (consts.BenchMode.KERNEL, consts.BenchMode.OPERATOR):
            raise ValueError(
                "fused_q performance requires non-Graph kernel/operator mode"
            )

    def set_shapes(self, shape_file_path=None):
        if shape_file_path and Path(shape_file_path).resolve() not in (
            Path(self.DEFAULT_SHAPE_FILES).resolve(),
            Path(__file__).with_name("core_shapes.yaml").resolve(),
        ):
            super().set_shapes(shape_file_path)
        else:
            # Collector and benchmark share this sole default workload matrix.
            self.shapes = [tuple(workload.key_shape(b)) for b in workload.grid()]
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.binding = workload.binding_from_shape(shape)
            args, kwargs = workload.build_inputs(self.binding, dtype, gems.device)
            # One light correctness check per shape, outside the timed region;
            # exhaustive accuracy coverage lives in tests/test_fused_q*.py.
            assert_benchmark_case(kwargs, self.gems_op(*args, **kwargs))
            yield (*args, kwargs)

    def record_shapes(self, *args, **kwargs):
        # ``baseline_key`` matches the collector's semantic key_shape so the
        # --base-data lookup is unambiguous (shape dims alone collide here).
        return dict(
            baseline_key=list(workload.key_shape(self.binding)),
            inputs=super().record_shapes(*args, **kwargs),
        )


class VendorFusedQBenchmark(FusedQBenchmark):
    """Non-NVIDIA backend: CPU golden validates each shape before timing.

    The platform has no native fused_q, so ``torch_op`` stays ``None`` and the
    framework scores the FlagGems latency against the H800 records.
    """

    def __init__(self, torch_op, gems_op, build_device_inputs, assert_device_outputs):
        super().__init__(torch_op=torch_op, gems_op=gems_op)
        self.build_device_inputs = staticmethod(build_device_inputs)
        self.assert_device_outputs = staticmethod(assert_device_outputs)

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.binding = workload.binding_from_shape(shape)
            cpu_reference, values = self.build_device_inputs(self.binding, dtype)
            self.assert_device_outputs(cpu_reference, values, self.gems_op(**values))
            yield (values,)


@pytest.mark.fused_q
def test_fused_q_benchmark():
    if gems.vendor_name == "ascend":
        if not torch.npu.is_available():
            pytest.fail("Ascend backend selected, but no NPU is available")
        bench = VendorFusedQBenchmark(
            torch_op=None,
            gems_op=gems.fused_q,
            build_device_inputs=build_ascend_inputs,
            assert_device_outputs=assert_ascend_outputs,
        )
    elif gems.vendor_name in _VENDOR_BENCHMARKS:
        build_inputs, assert_outputs, require_operator = _VENDOR_BENCHMARKS[
            gems.vendor_name
        ]
        bench = VendorFusedQBenchmark(
            torch_op=None,
            gems_op=require_operator(),
            build_device_inputs=build_inputs,
            assert_device_outputs=assert_outputs,
        )
    elif gems.vendor_name == "enflame":
        bench = VendorFusedQBenchmark(
            torch_op=None,
            gems_op=_require_enflame_operator(),
            build_device_inputs=_build_enflame_inputs,
            assert_device_outputs=_assert_enflame_outputs,
        )
    elif gems.vendor_name == "nvidia":
        assert torch.cuda.is_available(), "NVIDIA CUDA is unavailable"
        bench = FusedQBenchmark(
            torch_op=_native_reference(),
            gems_op=gems.fused_q,
        )
    else:
        pytest.skip(
            "requires NVIDIA, Ascend, T-Head PPU, Moore Threads MUSA, Hygon or MetaX"
        )
    bench.run()
