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
from baseline import build_flashinfer_mixed_sparse_indices as baseline
from flaggems_vllm.runtime import torch_device_fn
from tests.test_build_flashinfer_mixed_sparse_indices import (
    assert_inputs_unchanged,
    assert_outputs,
    cpu_reference,
    snapshot_inputs,
)

from . import base, consts
from .conftest import Config

device = flaggems_vllm.device
gems_op = flaggems_vllm.build_flashinfer_mixed_sparse_indices


class MixedSparseIndicesBenchmark(base.Benchmark):
    BASELINE_METRICS = ("latency_base", "speedup")
    DEFAULT_DTYPES = [torch.int32]
    DEFAULT_SHAPES = [(name,) for name in tuple(baseline.PERF_CASES)[:12]]
    DEFAULT_SHAPE_DESC = "case"

    def __init__(self):
        self._case_name = None
        self.native_op = None
        super().__init__(
            op_name=baseline.OP_NAME,
            torch_op=None,
            dtypes=self.DEFAULT_DTYPES,
            gems_op=gems_op,
        )

    def init_user_config(self):
        if Config.mode == consts.BenchMode.CUDAGRAPH:
            raise ValueError("Mixed sparse acceptance benchmarks do not use CUDA Graph")
        super().init_user_config()
        self.native_op = None
        if "latency_base" not in self.to_bench_metrics:
            self.torch_op = None
            return
        self.native_op = baseline.native()
        if self.native_op is gems_op:
            raise RuntimeError("native must not alias the candidate")
        if self.native_op is None:
            self.torch_op = None
            self.to_bench_metrics = [
                m for m in self.to_bench_metrics if m not in self.BASELINE_METRICS
            ]
        else:
            self.torch_op = self.native_op

    def run(self):
        with pytest.MonkeyPatch.context() as patch:
            if Config.user_desired_metrics == ["latency"]:
                patch.setattr(Config, "base_data", None)
            super().run()

    def set_more_shapes(self):
        core = {s[0] for s in self.shapes}
        return [(name,) for name in baseline.PERF_CASES if name not in core]

    def record_shapes(self, *args, **kwargs):
        return {
            "case": self._case_name,
            "inputs": super().record_shapes(*args, **kwargs),
        }

    def get_input_iter(self, dtype):
        for (name,) in self.shapes:
            self._case_name = name
            args, kwargs = baseline.build_inputs({"case": name}, dtype, device)
            active_rows = args[0].shape[0] + args[3].shape[0]
            saved = snapshot_inputs(args, kwargs)
            self.torch_op = self.native_op
            with torch_device_fn.device(args[0].device):
                expected = None
                if self.torch_op is not None:
                    try:
                        expected = self.torch_op(*args, **kwargs)
                        torch_device_fn.synchronize()
                    except Exception:
                        self.torch_op = None
                if expected is None:
                    expected = cpu_reference(*args, **kwargs)
                actual = gems_op(*args, **kwargs)
            assert_outputs(actual, expected, args[0].device, active_rows=active_rows)
            assert_inputs_unchanged(saved)
            yield (*args, kwargs)


@pytest.mark.build_flashinfer_mixed_sparse_indices
def test_build_flashinfer_mixed_sparse_indices_benchmark():
    MixedSparseIndicesBenchmark().run()
