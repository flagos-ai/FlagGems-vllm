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
"""Benchmark for the in-place GPTQ packed-weight shuffle.

Workloads, input construction, and the vLLM native baseline come from
``baseline.gptq_shuffle``. The baseline invokes vLLM's compiled
``torch.ops._C.gptq_shuffle`` kernel directly.
"""

from pathlib import Path

import pytest
import yaml

import flaggems_vllm
from baseline import gptq_shuffle as baseline

from . import base
from .conftest import Config


class GptqShuffleBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "q_weight, bit"
    DEFAULT_SHAPES = [workload.name for workload in baseline.WORKLOADS]
    PARAM_NAMES = ("q_weight", "bit")

    def __init__(self, torch_op):
        super().__init__(
            baseline.OP_NAME,
            torch_op,
            baseline.DTYPES,
            is_inplace=baseline.IS_INPLACE,
            gems_op=flaggems_vllm.gptq_shuffle,
        )
        if self.torch_op is None:
            self.metrics = [
                metric
                for metric in self.metrics
                if metric not in ("latency_base", "speedup")
            ]
            self.to_bench_metrics = self.metrics

    def init_user_config(self):
        super().init_user_config()
        if not self.shapes:
            pytest.skip("gptq_shuffle is not present in the configured shape file")

    def set_shapes(self, shape_file_path=None):
        shapes = list(self.DEFAULT_SHAPES)
        shape_desc = self.DEFAULT_SHAPE_DESC
        if shape_file_path is not None:
            candidate = Path(shape_file_path)
            if not candidate.is_file():
                candidate = Path(__file__).with_name(candidate.name)
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Shape file '{shape_file_path}' does not exist."
                )
            with candidate.open(encoding="utf-8") as stream:
                config = yaml.safe_load(stream) or {}
            entry = config.get(self.op_name)
            if entry is None:
                for cls in type(self).__mro__:
                    if cls is base.Benchmark:
                        break
                    if cls.__name__ in config:
                        entry = config[cls.__name__]
                        break
            if isinstance(entry, dict):
                raw_shapes = entry.get("shapes")
                if raw_shapes is not None:
                    shapes = [
                        (
                            shape[0]
                            if isinstance(shape, (list, tuple)) and len(shape) == 1
                            else shape
                        )
                        for shape in raw_shapes
                    ]
                shape_desc = entry.get("shape_desc", shape_desc)
            elif Config.model_profile is not None:
                shapes = []
        unknown = [name for name in shapes if name not in baseline.PERF_CASES]
        if unknown:
            raise ValueError(f"Unknown gptq_shuffle benchmark shape(s): {unknown}")
        self.shapes = shapes
        self.shape_desc = shape_desc

    def get_input_iter(self, dtype):
        for workload_name in self.shapes:
            self._workload_name = workload_name
            args, kwargs = baseline.build_inputs(
                {"case": workload_name}, dtype, flaggems_vllm.device
            )
            yield (*args, kwargs)

    def get_latency(self, op, q_weight, bit, *args, **kwargs):
        # Each timed sample uses its own fresh weight tensor so repeated
        # in-place shuffles do not depend on a previous point's mutations.
        return super().get_latency(op, q_weight.clone(), bit, *args, **kwargs)

    def record_shapes(self, *args, **kwargs):
        detail = dict(zip(self.PARAM_NAMES, super().record_shapes(*args, **kwargs)))
        if Config.base_data is not None:
            detail["baseline_key"] = baseline.key_shape({"case": self._workload_name})
        return detail


@pytest.mark.gptq_shuffle
def test_gptq_shuffle_benchmark():
    GptqShuffleBenchmark(baseline.usable_native(flaggems_vllm.device)).run()
