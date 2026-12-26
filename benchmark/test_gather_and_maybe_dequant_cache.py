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
"""Benchmark for gather_and_maybe_dequant_cache.

Workloads, input construction, and the vLLM native baseline come from
``baseline.gather_and_maybe_dequant_cache``. When the installed vLLM has no
usable native callable, ``torch_op`` is ``None`` and the benchmark reports
FlagGems latency only; a torch composition is never timed as the baseline.
"""

from pathlib import Path

import pytest
import yaml

import flaggems_vllm
from baseline import gather_and_maybe_dequant_cache as baseline

from . import base, consts
from .conftest import Config

DEFAULT_SHAPE_DESC = (
    "batch_size, seq_len, block_size, entry_size, kv_cache_dtype[, seq_starts]"
)


class GatherAndMaybeDequantCacheBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = DEFAULT_SHAPE_DESC
    DEFAULT_SHAPES = [workload.name for workload in baseline.CORE_WORKLOADS]

    def __init__(self, torch_op):
        super().__init__(
            baseline.OP_NAME,
            torch_op,
            dtypes=baseline.DTYPES,
            is_inplace=baseline.IS_INPLACE,
            gems_op=flaggems_vllm.gather_and_maybe_dequant_cache,
        )
        self._workload_name = None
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
                "gather_and_maybe_dequant_cache is not present in the "
                "configured shape file"
            )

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
                "Unknown gather_and_maybe_dequant_cache benchmark "
                f"shape(s): {unknown}"
            )
        self.shapes = shapes
        self.shape_desc = shape_desc
        if (
            self.shapes
            and Config.bench_level == consts.BenchLevel.COMPREHENSIVE
            and not Config.query
        ):
            self.shapes = list(dict.fromkeys(self.shapes + self.set_more_shapes()))

    def set_more_shapes(self):
        selected = set(self.shapes)
        return [
            workload.name
            for workload in baseline.EXTENDED_WORKLOADS
            if workload.name not in selected
        ]

    def set_more_metrics(self):
        return ["gbps"]

    def get_input_iter(self, dtype):
        for workload_name in self.shapes:
            self._workload_name = workload_name
            args, kwargs = baseline.build_inputs(
                {"case": workload_name}, dtype, flaggems_vllm.device
            )
            yield (*args, kwargs)

    def record_shapes(self, *args, **kwargs):
        return baseline.shape_detail({"case": self._workload_name})

    def get_gbps(self, args, latency=None):
        if latency is None:
            return None
        src_cache, dst, block_table, cu_seq_lens, token_to_seq = args[:5]
        workload = baseline.PERF_CASES[self._workload_name]
        if workload.kv_cache_dtype in baseline.AUTO_KV_CACHE_DTYPES:
            src_bytes = (
                workload.num_tokens * workload.entry_size * src_cache.element_size()
            )
        else:
            src_bytes = workload.num_tokens * workload.entry_size
        dst_bytes = workload.num_tokens * workload.entry_size * dst.element_size()
        metadata = (
            block_table.numel() + cu_seq_lens.numel() + token_to_seq.numel()
        ) * block_table.element_size()
        if workload.seq_starts is not None:
            metadata += block_table.size(0) * block_table.element_size()
        return (src_bytes + dst_bytes + metadata) * 1e-9 / (latency * 1e-3)


@pytest.mark.gather_and_maybe_dequant_cache
def test_gather_and_maybe_dequant_cache_benchmark():
    GatherAndMaybeDequantCacheBenchmark(
        baseline.usable_native(flaggems_vllm.device)
    ).run()
