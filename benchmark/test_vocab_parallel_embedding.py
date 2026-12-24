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
"""Benchmark for the fused vocab-parallel embedding lookup.

Workloads, input construction, and the vLLM native baseline come from
``baseline.vocab_parallel_embedding``. The baseline invokes vLLM's public
``vllm._custom_ops.vocab_parallel_embedding`` wrapper, which allocates the
output and calls the compiled ``torch.ops._C.vocab_parallel_embedding`` kernel.
"""

from pathlib import Path

import pytest
import yaml

import flaggems_vllm
from baseline import vocab_parallel_embedding as baseline

from . import base
from .conftest import Config


class VocabParallelEmbeddingBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = (
        "input_ids, weight, org_vocab_start_index, org_vocab_end_index, "
        "num_org_vocab_padding, added_vocab_start_index, added_vocab_end_index"
    )
    DEFAULT_SHAPES = [workload.name for workload in baseline.WORKLOADS]
    PARAM_NAMES = (
        "input_ids",
        "weight",
        "org_vocab_start_index",
        "org_vocab_end_index",
        "num_org_vocab_padding",
        "added_vocab_start_index",
        "added_vocab_end_index",
    )

    def __init__(self, torch_op):
        super().__init__(
            baseline.OP_NAME,
            torch_op,
            baseline.DTYPES,
            is_inplace=False,
            gems_op=flaggems_vllm.vocab_parallel_embedding,
        )
        if self.torch_op is None:
            # No usable in-process vLLM baseline: report FlagGems latency only;
            # --base-data can still provide the normalized vs-base speedup.
            self.metrics = [
                metric
                for metric in self.metrics
                if metric not in ("latency_base", "speedup")
            ]
            self.to_bench_metrics = self.metrics

    def init_user_config(self):
        super().init_user_config()
        if not self.shapes:
            pytest.skip(
                "vocab_parallel_embedding is not present in the configured shape file"
            )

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
                # --model-profile YAML has no entry for this op: skip it.
                shapes = []
        unknown = [name for name in shapes if name not in baseline.PERF_CASES]
        if unknown:
            raise ValueError(
                f"Unknown vocab_parallel_embedding benchmark shape(s): {unknown}"
            )
        self.shapes = shapes
        self.shape_desc = shape_desc

    def get_input_iter(self, dtype):
        for workload_name in self.shapes:
            self._workload_name = workload_name
            args, kwargs = baseline.build_inputs(
                {"case": workload_name}, dtype, flaggems_vllm.device
            )
            yield (*args, kwargs)

    def record_shapes(self, *args, **kwargs):
        detail = dict(zip(self.PARAM_NAMES, super().record_shapes(*args, **kwargs)))
        if Config.base_data is not None:
            detail["baseline_key"] = baseline.key_shape({"case": self._workload_name})
        return detail


@pytest.mark.vocab_parallel_embedding
def test_vocab_parallel_embedding_benchmark():
    VocabParallelEmbeddingBenchmark(baseline.usable_native(flaggems_vllm.device)).run()
