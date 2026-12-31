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

from pathlib import Path

import pytest
import yaml

import flaggems_vllm
from baseline import from_logits as baseline

from . import base
from .conftest import Config


def _flaggems_from_logits(logits, cu_num_logits, num_sampled, max_num_kept, rows):
    vocab_size = logits.shape[1]
    token_ids, packed_mask, counts, clamped = baseline.allocate_outputs(
        logits, num_sampled, max_num_kept, rows
    )
    flaggems_vllm.from_logits(
        token_ids,
        packed_mask,
        counts,
        logits,
        cu_num_logits,
        num_sampled,
        vocab_size,
        clamped,
        rows,
    )
    return token_ids, packed_mask, counts


class FromLogitsBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = (
        "logits, cu_num_logits, num_sampled_tokens, max_num_kept, rows_per_request"
    )
    DEFAULT_SHAPES = [workload.name for workload in baseline.WORKLOADS]
    PARAM_NAMES = (
        "logits",
        "cu_num_logits",
        "num_sampled_tokens",
        "max_num_kept",
        "rows_per_request",
    )

    def __init__(self, torch_op):
        super().__init__(
            baseline.OP_NAME,
            torch_op,
            baseline.DTYPES,
            gems_op=_flaggems_from_logits,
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

    def set_shapes(self, shape_file_path=None):
        shapes = list(self.DEFAULT_SHAPES)
        shape_desc = self.DEFAULT_SHAPE_DESC
        path = None
        if shape_file_path is not None:
            candidate = Path(shape_file_path)
            if not candidate.is_file():
                candidate = Path(__file__).with_name(candidate.name)
            if candidate.is_file():
                path = candidate
        if path is not None:
            with path.open(encoding="utf-8") as stream:
                config = yaml.safe_load(stream) or {}
            entry = config.get(self.op_name)
            if entry is None:
                for cls in type(self).__mro__:
                    if cls.__name__ in config:
                        entry = config[cls.__name__]
                        break
            if isinstance(entry, dict):
                raw_shapes = entry.get("shapes")
                if raw_shapes:
                    shapes = [
                        (
                            shape[0]
                            if isinstance(shape, (list, tuple)) and len(shape) == 1
                            else shape
                        )
                        for shape in raw_shapes
                    ]
                shape_desc = entry.get("shape_desc", shape_desc)
        unknown = [name for name in shapes if name not in baseline.PERF_CASES]
        if unknown:
            raise ValueError(f"Unknown from_logits benchmark shape(s): {unknown}")
        self.shapes = shapes
        self.shape_desc = shape_desc

    def set_more_shapes(self):
        selected = set(self.shapes)
        return [name for name in self.DEFAULT_SHAPES if name not in selected]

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


@pytest.mark.from_logits
def test_from_logits_benchmark():
    FromLogitsBenchmark(baseline.usable_native(flaggems_vllm.device)).run()
