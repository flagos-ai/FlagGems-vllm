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
"""Benchmark suite for ``flaggems_vllm.recompute_w_u_fwd``."""

import pytest

import flaggems_vllm as gems
from baseline import recompute_w_u_fwd as workload
from benchmark.base import Benchmark


class RecomputeWUFwdBenchmark(Benchmark):
    DEFAULT_DTYPES = workload.DTYPES
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    BASELINE_METRICS = ("latency_base", "speedup")
    DEFAULT_SHAPES = [workload.key_shape(binding) for binding in workload.grid()]
    DEFAULT_SHAPE_DESC = (
        "B, T, H, K, V, BT, seq_lens... (seq_lens omitted for single sequence)"
    )

    def __init__(self, op_name, torch_op):
        super().__init__(op_name=op_name, torch_op=torch_op)
        self._current_shape = None
        if self.torch_op is None:
            self.metrics = [
                metric for metric in self.metrics if metric not in self.BASELINE_METRICS
            ]
            self.to_bench_metrics = self.metrics

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        if any(len(shape) < 6 for shape in self.shapes):
            self.shapes = self.DEFAULT_SHAPES
            self.shape_desc = self.DEFAULT_SHAPE_DESC

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            _b, t, h, k, v, bt, *lengths = shape
            self._current_shape = tuple(shape)
            binding = {
                "lengths": list(lengths) if lengths else [t],
                "H": h,
                "K": k,
                "V": v,
                "BT": bt,
            }
            args, kwargs = workload.build_inputs(binding, cur_dtype, gems.device)
            yield (*args, kwargs)

    def record_shapes(self, *args, **kwargs):
        if self._current_shape is not None:
            return {"baseline_key": str(self._current_shape)}
        return super().record_shapes(*args, **kwargs)


@pytest.mark.recompute_w_u_fwd
def test_recompute_w_u_fwd_perf():
    torch_op = None if gems.vendor_name == "ascend" else workload.native()
    bench = RecomputeWUFwdBenchmark(
        op_name=workload.OP_NAME,
        torch_op=torch_op,
    )
    bench.set_gems(gems.recompute_w_u_fwd)
    bench.run()
