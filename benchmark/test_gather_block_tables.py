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
"""Benchmark for gathering paged-attention block-table rows.

Workloads, input construction, and the vLLM native baseline come from
``baseline.gather_block_tables``. ``baseline/gather_block_tables.py`` is the
collector-facing pinned workload module.
"""

import statistics
import time
from pathlib import Path

import pytest
import yaml

import flaggems_vllm
from baseline import gather_block_tables as baseline
from flaggems_vllm.runtime import torch_device_fn

from . import base
from .conftest import Config
from .consts import BenchMode

DTYPE = baseline.DTYPES[0]


def _flaggems_gather_block_tables(
    idx_mapping,
    src_block_table_ptrs,
    dst_block_table_ptrs,
    block_table_strides,
    num_blocks,
    num_reqs_padded,
    sliding_window_reach,
    block_sizes,
    num_computed_tokens,
    max_num_blocks_hint,
    keepalive,
):
    _ = keepalive
    flaggems_vllm.gather_block_tables(
        idx_mapping,
        src_block_table_ptrs,
        dst_block_table_ptrs,
        block_table_strides,
        num_blocks,
        num_reqs_padded,
        sliding_window_reach,
        block_sizes,
        num_computed_tokens,
        max_num_blocks_hint,
    )


class GatherBlockTablesBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = (
        "idx_mapping, src_block_table_ptrs, dst_block_table_ptrs, "
        "block_table_strides, num_blocks, num_reqs_padded, "
        "sliding_window_reach, block_sizes, num_computed_tokens, "
        "max_num_blocks_hint, keepalive"
    )
    DEFAULT_SHAPES = [workload.name for workload in baseline.WORKLOADS]
    PARAM_NAMES = (
        "idx_mapping",
        "src_block_table_ptrs",
        "dst_block_table_ptrs",
        "block_table_strides",
        "num_blocks",
        "num_reqs_padded",
        "sliding_window_reach",
        "block_sizes",
        "num_computed_tokens",
        "max_num_blocks_hint",
        "keepalive",
    )

    def __init__(self, torch_op):
        super().__init__(
            baseline.OP_NAME,
            torch_op,
            baseline.DTYPES,
            is_inplace=True,
            gems_op=_flaggems_gather_block_tables,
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
                "gather_block_tables is not present in the configured shape file"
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
                f"Unknown gather_block_tables benchmark shape(s): {unknown}"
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

    def get_latency(self, op, *args, **kwargs):
        """Match the baseline's in-place timing protocol.

        The collected baseline has IS_INPLACE=True and records the median of
        synchronize + device-event samples (including host dispatch). KERNEL
        mode mirrors that window; OPERATOR/WRAPPER modes are host-inclusive
        wall-clock timings and are not directly comparable to that JSON.
        """
        if Config.mode == BenchMode.CUDAGRAPH:
            return super().get_latency(op, *args, **kwargs)
        event_cls = getattr(torch_device_fn, "Event", None)
        if Config.mode == BenchMode.KERNEL and event_cls is None:
            raise NotImplementedError("kernel timing requires backend device events")

        def sample():
            torch_device_fn.synchronize()
            if Config.mode == BenchMode.KERNEL:
                start = event_cls(enable_timing=True)
                end = event_cls(enable_timing=True)
                start.record()
                op(*args, **kwargs)
                end.record()
                end.synchronize()
                return start.elapsed_time(end)
            start = time.perf_counter()
            op(*args, **kwargs)
            torch_device_fn.synchronize()
            return (time.perf_counter() - start) * 1000.0

        sample()  # Compile before estimating duration-based iteration counts.
        estimate = max(sample(), 1e-6)
        for _ in range(max(0, int(Config.warm_up / estimate))):
            sample()
        return statistics.median(
            sample() for _ in range(max(1, int(Config.repetition / estimate)))
        )


@pytest.mark.gather_block_tables
def test_gather_block_tables_benchmark():
    GatherBlockTablesBenchmark(baseline.usable_native(flaggems_vllm.device)).run()
