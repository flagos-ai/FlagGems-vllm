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

"""25-case dual-platform performance benchmark for indexer_gemm_score."""

from __future__ import annotations

from typing import Generator

import pytest
import torch

import flaggems_vllm
from tests.test_indexer_gemm_score import (
    PERFORMANCE_CASES,
    build_case_inputs,
    flagos_baseline,
)

from . import base, consts
from .conftest import Config

if flaggems_vllm.vendor_name != "ascend" and flaggems_vllm.vendor_name != "enflame":
    pytest.skip("indexer_gemm_score requires Ascend", allow_module_level=True)

try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except (ImportError, AttributeError):
    _NPU_AVAILABLE = False

if not _NPU_AVAILABLE and flaggems_vllm.vendor_name != "enflame":
    pytest.skip("indexer_gemm_score requires an Ascend NPU", allow_module_level=True)

_IS_DUAL_VENDOR = (
    (flaggems_vllm.vendor_name == "ascend" and _NPU_AVAILABLE)
    or (flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available())
    or flaggems_vllm.vendor_name == "enflame"
)

pytestmark = pytest.mark.skipif(
    not _IS_DUAL_VENDOR,
    reason="indexer_gemm_score benchmark requires Ascend or Hygon",
)

_CASE_MAP = {case["name"]: case for case in PERFORMANCE_CASES}
_ALL_CASE_NAMES = [case["name"] for case in PERFORMANCE_CASES]
_CORE_CASE_NAMES = [
    "prefill_4x2048_p6220",
    "prefill_1x2048_p6220",
    "tail_4x2048_p2049",
    "ragged_3x300_p777",
    "causal_4x64_p1024",
    "decode_4x4_p6220",
    "decode_mixed_lengths",
    "mixed_small_prefill",
]


def _baseline_call(index, *args):
    del index
    if flaggems_vllm.vendor_name == "enflame":
        args = args[:-1]
        qbar, cache, cum_q, seq_lens, bt, positions, token_start = args
        # The frozen baseline kernel issues scalar int64 loads, which are
        # unreliable on GCU; narrow its metadata to int32 like the enflame
        # reference harness does.
        return flagos_baseline(
            qbar,
            cache,
            cum_q.to(torch.int32),
            seq_lens.to(torch.int32),
            bt,
            positions.to(torch.int32),
            token_start,
        )
    return flagos_baseline(*args)


def _candidate_call(index, *args):
    del index
    if flaggems_vllm.vendor_name == "enflame":
        args = args[:-1]
    return flaggems_vllm.indexer_gemm_score(*args)


class IndexerGemmScoreBenchmark(base.Benchmark):
    def __init__(self, *args, **kwargs):
        super().__init__(
            op_name="indexer_gemm_score",
            torch_op=_baseline_call,
            gems_op=_candidate_call,
            dtypes=[torch.float32],
            *args,
            **kwargs,
        )
        self.shape_desc = "case, queries, pool, pos, qbar"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        if Config is not None and Config.bench_level == consts.BenchLevel.CORE:
            self.shapes = list(_CORE_CASE_NAMES)
        else:
            self.shapes = list(_ALL_CASE_NAMES)

    def get_input_iter(self, dtype) -> Generator:
        del dtype
        for index, name in enumerate(self.shapes):
            case = _CASE_MAP[name]
            dev_inputs, cpu_inputs = build_case_inputs(case, self.device)
            max_pool_len = (
                int(cpu_inputs[3].max().item()) if cpu_inputs[3].numel() else 0
            )
            yield (index, *dev_inputs, max_pool_len)

    def record_shapes(self, index, *args):
        name = self.shapes[index]
        case = _CASE_MAP[name]
        qbar = args[0]
        return dict(
            case=name,
            queries=case["queries"],
            pool=case["pool"],
            pos=case.get("pos", 0),
            qbar=list(qbar.shape),
        )


@pytest.mark.indexer_gemm_score
def test_indexer_gemm_score_perf():
    IndexerGemmScoreBenchmark().run()
