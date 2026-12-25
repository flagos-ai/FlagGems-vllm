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

"""Dual-platform performance benchmark for kpool_state_compress."""

from __future__ import annotations

import os
from typing import Generator

import pytest
import torch

import flaggems_vllm
from tests.test_kpool_state_compress import (
    ALL_CASES,
    clone_args,
    flagos_baseline,
    make_case,
    performance_cases_for_vendor,
)

from . import base

try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except (ImportError, AttributeError):
    _NPU_AVAILABLE = False

_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"
_IS_DUAL_VENDOR = (flaggems_vllm.vendor_name == "ascend" and _NPU_AVAILABLE) or (
    flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()
)

pytestmark = pytest.mark.skipif(
    not (_IS_DUAL_VENDOR or _IS_ENFLAME),
    reason="kpool_state_compress benchmark requires Ascend, Hygon, or Enflame",
)

_PERF_CASES = performance_cases_for_vendor(flaggems_vllm.vendor_name)
_PERF_CASE_NAMES = [case["name"] for case in _PERF_CASES]


def _baseline_call(index, *args):
    del index
    return flagos_baseline(*args)


def _candidate_call(index, *args):
    del index
    return flaggems_vllm.kpool_state_compress(*args)


class KpoolStateCompressBenchmark(base.Benchmark):
    def __init__(self, *args, **kwargs):
        super().__init__(
            op_name="kpool_state_compress",
            torch_op=_baseline_call,
            gems_op=_candidate_call,
            dtypes=[torch.float32],
            *args,
            **kwargs,
        )
        self.shape_desc = "case, lens, pool, dim"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = list(_PERF_CASE_NAMES)

    def get_input_iter(self, dtype) -> Generator:
        del dtype
        os.environ["GET_FLAGGEMS_VERSION"] = "v1"
        for index, name in enumerate(self.shapes):
            case = ALL_CASES[name]
            dev_args = clone_args(make_case(case), self.device)
            yield (index, *dev_args)

    def record_shapes(self, index, *args):
        del args
        name = self.shapes[index]
        case = ALL_CASES[name]
        return dict(
            case=name,
            lens=case["lens"],
            pool=case.get("pool", 4),
            dim=case.get("dim", 128),
        )


@pytest.mark.kpool_state_compress
def test_kpool_state_compress_perf():
    if _IS_ENFLAME:
        pytest.skip(
            "enflame: torch reference baseline aborts in topsaten aten::index "
            "on its 2D advanced indexing; benchmark cannot be timed"
        )
    KpoolStateCompressBenchmark().run()
