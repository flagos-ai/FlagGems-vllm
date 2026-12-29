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
"""Benchmark for batched n-gram embedding id generation.

Workloads, input construction, and the vLLM native baseline come from
``baseline.ngram_compute_n_gram_ids``. The baseline invokes vLLM's compiled
``torch.ops._C.ngram_compute_n_gram_ids`` directly.
"""

from pathlib import Path

import pytest
import yaml

import flaggems_vllm
from baseline import ngram_compute_n_gram_ids as baseline

from . import base
from .conftest import Config


class NgramComputeNGramIdsBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = (
        "ne_n, ne_k, ne_weights, ne_mods, exclusive_ne_embedder_size_sums, "
        "exclusive_req_len_sums, ne_token_table, row_indices, column_starts, "
        "n_gram_ids"
    )
    DEFAULT_SHAPES = [workload.name for workload in baseline.WORKLOADS]
    PARAM_NAMES = (
        "ne_n",
        "ne_k",
        "ne_weights",
        "ne_mods",
        "exclusive_ne_embedder_size_sums",
        "exclusive_req_len_sums",
        "ne_token_table",
        "row_indices",
        "column_starts",
        "n_gram_ids",
    )

    def __init__(self, torch_op):
        super().__init__(
            baseline.OP_NAME,
            torch_op,
            baseline.DTYPES,
            is_inplace=True,
            gems_op=flaggems_vllm.ngram_compute_n_gram_ids,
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
                "ngram_compute_n_gram_ids is not present in the configured shape file"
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
                f"Unknown ngram_compute_n_gram_ids benchmark shape(s): {unknown}"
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


@pytest.mark.ngram_compute_n_gram_ids
def test_ngram_compute_n_gram_ids_benchmark():
    NgramComputeNGramIdsBenchmark(baseline.usable_native(flaggems_vllm.device)).run()
