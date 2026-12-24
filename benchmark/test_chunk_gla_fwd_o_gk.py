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
"""Benchmark suite for ``flaggems_vllm.chunk_gla_fwd_o_gk``."""

import importlib
import inspect

import pytest

import flaggems_vllm as gems
from baseline import chunk_gla_fwd_o_gk as workload
from benchmark.base import Benchmark


def _resolve_native_op():
    """Resolve the vendor-native baseline callable, or return None if absent."""
    if gems.vendor_name == "ascend":
        # Never fall through to CUDA vllm.* Triton kernels on Ascend.
        try:
            mod = importlib.import_module("vllm_ascend.ops.triton.kda.kda")
            op = getattr(mod, workload.OP_NAME, None)
            if callable(op):
                source = getattr(inspect.unwrap(op), "__module__", "")
                if not source.startswith("flaggems_vllm."):
                    return op
        except Exception:
            return None
        return None
    return workload.native()


class ChunkGLAFwdOGKBenchmark(Benchmark):
    DEFAULT_DTYPES = workload.DTYPES
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    BASELINE_METRICS = ("latency_base", "speedup")
    DEFAULT_SHAPES = [workload.key_shape(binding) for binding in workload.grid()]
    DEFAULT_SHAPE_DESC = (
        "B, T, H, K, V, BT, seq_lens... (seq_lens omitted for single sequence)"
    )

    def __init__(self, op_name, torch_op):
        super().__init__(op_name=op_name, torch_op=torch_op, is_inplace=True)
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


@pytest.mark.chunk_gla_fwd_o_gk
def test_chunk_gla_fwd_o_gk_perf():
    bench = ChunkGLAFwdOGKBenchmark(
        op_name=workload.OP_NAME,
        torch_op=_resolve_native_op(),
    )
    bench.set_gems(gems.chunk_gla_fwd_o_gk)
    bench.run()
