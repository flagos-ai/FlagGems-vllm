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

"""Benchmark the shared fused_q workload on NVIDIA, Ascend, T-Head PPU, MUSA and Hygon."""

import inspect
import math
import warnings
from functools import partial
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from baseline import fused_q as workload
from tests.test_fused_q import assert_benchmark_case
from tests.test_fused_q_ascend import assert_ascend_outputs, build_ascend_inputs
from tests.test_fused_q_hygon import (
    HYGON_OUT_SHAPES,
    allocate_hygon_slot,
    assert_hygon_outputs,
    build_hygon_inputs,
    prepare_hygon_slot,
    require_hygon_operator,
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
from .conftest import Config
from .consts import lookup_base_record_ex


def _native_reference():
    try:
        from vllm.models.deepseek_v32.common.kernels import fused_q as native
    except Exception as exc:
        warnings.warn(
            f"vLLM fused_q unavailable: {type(exc).__name__}: {exc}; "
            "using a matching --base-data record or the Python baseline."
        )
        return None
    if not callable(native) or native is gems.fused_q:
        warnings.warn(
            "An independent vLLM native reference is unavailable; "
            "using a matching --base-data record or the Python baseline."
        )
        return None
    return native


class FusedQBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_SHAPE_DESC = "N, H, NoPE, RoPE, index_heads, index_head_dim"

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

    def init_user_config(self):
        super().init_user_config()
        self._native_op = self.torch_op
        if self.mode not in (consts.BenchMode.KERNEL, consts.BenchMode.OPERATOR):
            raise ValueError(
                "fused_q performance requires non-Graph kernel/operator mode"
            )

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.binding = workload.binding_from_shape(shape)
            args, kwargs = workload.build_inputs(self.binding, dtype, gems.device)
            yield (*args, kwargs)

    def _python_baseline(self):
        if not hasattr(self, "_baseline_op"):
            try:
                reference = workload.native()
                if not callable(reference) or reference is self.gems_op:
                    raise RuntimeError("No independent Python baseline callable")
            except Exception as exc:
                warnings.warn(
                    f"Python baseline unavailable: {type(exc).__name__}: {exc}"
                )
                reference = None
            self._baseline_op = reference
        return self._baseline_op

    def _use_reference(self, kind, reference):
        self.torch_op = reference
        self._shape_detail["comparison_source"] = kind
        self._shape_detail["native_kind"] = (
            kind if reference is not None else "unavailable"
        )
        self._shape_detail["native_source_sha256"] = (
            workload.NATIVE_SOURCE_SHA256
            if reference is not None and kind == workload.NATIVE_KIND
            else None
        )

    def record_shapes(self, *args, **kwargs):
        dtype = kwargs["q_pe"].dtype
        # Keep the semantic collector key first for the shared JSON matcher.
        detail = dict(
            key_shape=torch.Size(workload.key_shape(self.binding)),
            inputs=super().record_shapes(*args, **kwargs),
            config=workload.config(self.binding, dtype),
            candidate_file=inspect.getfile(gems.fused_q),
            graph=False,
        )
        self._shape_detail = detail
        self._has_json_reference = False
        if Config.base_data is not None:
            record, reason = lookup_base_record_ex(
                Config.base_data, self.op_name, dtype, detail, self.base_variant
            )
            if record is not None and record.get("latency_ms") is not None:
                actual = record.get("config", {})
                if any(
                    actual.get(k) != detail["config"][k] for k in ("inputs", "outputs")
                ):
                    raise ValueError("--base-data input/output contract differs")
                latency = record["latency_ms"]
                if (
                    isinstance(latency, bool)
                    or not isinstance(latency, (int, float))
                    or not math.isfinite(latency)
                    or latency <= 0
                ):
                    raise ValueError(
                        "--base-data latency_ms must be finite and positive"
                    )
                self._has_json_reference = True
            else:
                detail["json_baseline_miss_reason"] = reason or "latency_ms missing"
        # Reconsider the native reference for every shape and dtype.
        if self._native_op is not None:
            self._use_reference("installed_vllm", self._native_op)
        elif self._has_json_reference:
            self._use_reference("json_baseline", None)
        else:
            reference = self._python_baseline()
            self._use_reference(
                workload.NATIVE_KIND if reference is not None else "unavailable",
                reference,
            )
        return detail

    def get_latency(self, op, *args, **kwargs):
        is_reference = op is self.torch_op
        before = [
            (value, value.clone())
            for value in (*args, *kwargs.values())
            if isinstance(value, torch.Tensor)
        ]
        try:
            # Correctness checks and input snapshots stay outside timing.
            assert_benchmark_case(kwargs, op(*args, **kwargs))
            assert all(
                torch.equal(value, saved) for value, saved in before
            ), "Callable modified inputs"
            latency = super().get_latency(op, *args, **kwargs)
            assert all(
                torch.equal(value, saved) for value, saved in before
            ), "Timed callable modified inputs"
            if not math.isfinite(latency) or latency <= 0:
                raise ValueError(f"Invalid latency: {latency!r}")
            return latency
        except Exception as exc:
            if not is_reference:
                raise
            for value, saved in before:
                value.copy_(saved)
            kind = self._shape_detail["native_kind"]
            reason = f"{type(exc).__name__}: {exc}"
            self._shape_detail.setdefault("reference_failures", {})[kind] = reason
            warnings.warn(f"{kind} reference failed: {reason}")
            # A matching JSON record takes priority over timing the Python port.
            if not self._has_json_reference and op is self._native_op:
                reference = self._python_baseline()
                if reference is not None and reference is not op:
                    self._use_reference(workload.NATIVE_KIND, reference)
                    return self.get_latency(reference, *args, **kwargs)
            self._use_reference(
                "json_baseline" if self._has_json_reference else "unavailable", None
            )
            return None


class CPUReferenceFusedQBenchmark(FusedQBenchmark):
    """Benchmark a backend using the shared CPU golden before timing."""

    DEFAULT_METRICS = ["latency"]

    def _python_baseline(self):
        # The ported vLLM Triton reference is NVIDIA-specific.
        return None

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.binding = workload.binding_from_shape(shape)
            self._cpu_inputs, values = self.build_device_inputs(self.binding, dtype)
            yield (values,)

    def record_shapes(self, *args, **kwargs):
        detail = super().record_shapes(*args, **kwargs)
        if Config.base_data is not None and not self._has_json_reference:
            reason = detail.get("json_baseline_miss_reason", "unknown")
            raise ValueError(f"No matching fused_q --base-data record: {reason}")
        return detail

    def get_latency(self, op, *args, **kwargs):
        self.assert_device_outputs(self._cpu_inputs, kwargs, op(*args, **kwargs))
        latency = base.Benchmark.get_latency(self, op, *args, **kwargs)
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"Invalid {gems.vendor_name} latency: {latency!r}")
        return latency


class AscendFusedQBenchmark(CPUReferenceFusedQBenchmark):
    build_device_inputs = staticmethod(build_ascend_inputs)
    assert_device_outputs = staticmethod(assert_ascend_outputs)


class PPUFusedQBenchmark(CPUReferenceFusedQBenchmark):
    build_device_inputs = staticmethod(build_ppu_inputs)
    assert_device_outputs = staticmethod(assert_ppu_outputs)


class MusaFusedQBenchmark(CPUReferenceFusedQBenchmark):
    build_device_inputs = staticmethod(build_mthreads_inputs)
    assert_device_outputs = staticmethod(assert_mthreads_outputs)


class HygonFusedQBenchmark(CPUReferenceFusedQBenchmark):
    build_device_inputs = staticmethod(build_hygon_inputs)
    assert_device_outputs = staticmethod(assert_hygon_outputs)

    def record_shapes(self, *args, **kwargs):
        detail = super().record_shapes(*args, **kwargs)
        detail["output_allocation"] = "per_call"
        return detail


class HygonOutFusedQBenchmark(HygonFusedQBenchmark):
    """Time the public Hygon entry with one caller-owned slot per shape."""

    output_allocation = "caller_preallocated"

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        self.shapes = [
            shape for shape in self.shapes if tuple(shape) in HYGON_OUT_SHAPES
        ]

    def record_shapes(self, *args, **kwargs):
        detail = super().record_shapes(*args, **kwargs)
        detail["output_allocation"] = self.output_allocation
        return detail

    def prepare_output(self, values):
        return allocate_hygon_slot(values)

    def get_latency(self, op, *args, **kwargs):
        slot = self.prepare_output(kwargs)
        return super().get_latency(partial(op, out=slot), *args, **kwargs)


class HygonPreparedOutFusedQBenchmark(HygonOutFusedQBenchmark):
    output_allocation = "caller_prevalidated"

    def prepare_output(self, values):
        return prepare_hygon_slot(allocate_hygon_slot(values), values)


@pytest.mark.fused_q
def test_fused_q_hygon_prepared_out_benchmark():
    if gems.vendor_name != "hygon":
        pytest.skip("requires Hygon GPU")
    HygonPreparedOutFusedQBenchmark(
        op_name="fused_q_hygon_prepared_out",
        torch_op=None,
        gems_op=require_hygon_operator(),
        dtypes=workload.DTYPES,
        is_inplace=workload.IS_INPLACE,
    ).run()


@pytest.mark.fused_q
def test_fused_q_hygon_out_benchmark():
    if gems.vendor_name != "hygon":
        pytest.skip("requires Hygon GPU")
    HygonOutFusedQBenchmark(
        op_name="fused_q_hygon_out",
        torch_op=None,
        gems_op=require_hygon_operator(),
        dtypes=workload.DTYPES,
        is_inplace=workload.IS_INPLACE,
    ).run()


@pytest.mark.fused_q
def test_fused_q_benchmark():
    if gems.vendor_name == "hygon":
        HygonFusedQBenchmark(
            op_name="fused_q",
            torch_op=None,
            gems_op=require_hygon_operator(),
            dtypes=workload.DTYPES,
            is_inplace=workload.IS_INPLACE,
        ).run()
        return
    if gems.vendor_name == "thead":
        PPUFusedQBenchmark(
            op_name="fused_q",
            torch_op=None,
            gems_op=require_ppu_operator(),
            dtypes=workload.DTYPES,
            is_inplace=workload.IS_INPLACE,
        ).run()
        return
    if gems.vendor_name == "ascend":
        if not torch.npu.is_available():
            pytest.fail("Ascend backend selected, but no NPU is available")
        AscendFusedQBenchmark(
            op_name="fused_q",
            torch_op=None,
            gems_op=gems.fused_q,
            dtypes=workload.DTYPES,
            is_inplace=workload.IS_INPLACE,
        ).run()
        return
    if gems.vendor_name == "mthreads":
        MusaFusedQBenchmark(
            op_name="fused_q",
            torch_op=None,
            gems_op=require_mthreads_operator(),
            dtypes=workload.DTYPES,
            is_inplace=workload.IS_INPLACE,
        ).run()
        return
    if gems.vendor_name != "nvidia":
        pytest.skip("requires NVIDIA, Ascend, T-Head PPU, Moore Threads MUSA or Hygon")
    assert torch.cuda.is_available(), "NVIDIA CUDA is unavailable"
    bench = FusedQBenchmark(
        op_name="fused_q",
        torch_op=_native_reference(),
        gems_op=gems.fused_q,
        dtypes=workload.DTYPES,
        is_inplace=workload.IS_INPLACE,
    )
    bench.run()
