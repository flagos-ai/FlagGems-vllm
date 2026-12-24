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

"""Performance benchmark for Ascend and Hygon grouped_matmul.

The cases and the input builder come from tests/test_grouped_matmul.py.
- On Ascend, the baseline is ``torch_npu.npu_grouped_matmul``; the core level
  runs the 30 historical Ascend shapes (16 random + 14 fixed), and the
  comprehensive level runs all 33 core+official shapes.
- On Hygon, the baseline is ``torch.nn.functional.grouped_mm``; the core level
  runs the 30 historical cases and the 3 official-benchmark shapes (33 cases),
  and the comprehensive level runs all 143 cases.

The benchmark measures the version selected by ``GET_FLAGGEMS_VERSION`` (``v1``
by default on Ascend, ``v0`` by default on Hygon).
"""

import os

import pytest
import torch

import flaggems_vllm
from tests.test_grouped_matmul import CASES, make_group_list, make_inputs

from . import base, consts

# The DTK baseline logs one line per call unless the C++ log level is raised.
os.environ.setdefault("GLOG_minloglevel", "2")

HISTORICAL_CASES = tuple(
    case
    for case in CASES
    if not case["name"].startswith(("tune_", "hold_", "gen_", "official_"))
)
CORE_CASES = tuple(
    case for case in CASES if not case["name"].startswith(("tune_", "hold_", "gen_"))
)
COMPREHENSIVE_CASES = tuple(CASES)

pytestmark = [
    pytest.mark.grouped_matmul,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name not in {"ascend", "hygon"}
        and flaggems_vllm.vendor_name != "enflame",
        reason="grouped_matmul benchmark requires Ascend or Hygon",
    ),
]


def _official(index, x, weight, group_list, group_list_type, baseline_groups):
    """Vendor baseline: Ascend npu_grouped_matmul or Hygon grouped_mm."""
    del index
    if flaggems_vllm.vendor_name == "ascend":
        import torch_npu

        del baseline_groups
        return torch_npu.npu_grouped_matmul(
            [x],
            [weight],
            bias=None,
            group_list=group_list,
            split_item=2,
            group_type=0,
            group_list_type=group_list_type,
        )[0]
    del group_list, group_list_type
    return torch.nn.functional.grouped_mm(x, weight, offs=baseline_groups)


def _gems(index, x, weight, group_list, group_list_type, baseline_groups):
    del index, baseline_groups
    return flaggems_vllm.grouped_matmul(x, weight, group_list, group_list_type)


class GroupedMatmulBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def __init__(self):
        super().__init__(
            op_name="grouped_matmul",
            torch_op=_official,
            dtypes=[torch.float16, torch.bfloat16],
        )
        self.set_gems(_gems)
        self.shape_desc = "case, X[M, K], Weight[G, K, N], group_list_type"

    def set_dtypes(self, user_desired_dtypes):
        super().set_dtypes(user_desired_dtypes)
        if flaggems_vllm.vendor_name == "enflame":
            self.to_bench_dtypes = [
                dtype for dtype in self.to_bench_dtypes if dtype != torch.float16
            ]
            if not self.to_bench_dtypes:
                pytest.skip("enflame grouped_mm baseline supports only bfloat16")

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        comprehensive = base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE
        if flaggems_vllm.vendor_name == "ascend":
            self.shapes = list(CORE_CASES if comprehensive else HISTORICAL_CASES)
        else:
            self.shapes = list(COMPREHENSIVE_CASES if comprehensive else CORE_CASES)

    def get_input_iter(self, dtype):
        # The framework hands tensors, numbers and dicts to the operator and drops
        # other types, so a case travels as its index in self.shapes.
        for index, case in enumerate(self.shapes):
            x, weight = make_inputs(case, dtype, self.device)
            yield index, dict(
                x=x,
                weight=weight,
                group_list=make_group_list(case, device=self.device),
                group_list_type=case["group_list_type"],
                baseline_groups=make_group_list(
                    case, group_list_type=0, dtype=torch.int32, device=self.device
                ),
            )

    def record_shapes(self, index, x, weight, group_list_type, **_):
        return {
            "case": self.shapes[index]["name"],
            "x": x.shape,
            "weight": weight.shape,
            "group_list_type": group_list_type,
        }

    def get_tflops(self, op, index, x, weight, **kwargs):
        del op, index, kwargs
        return 2 * x.shape[0] * x.shape[1] * weight.shape[2]


def test_grouped_matmul_perf():
    GroupedMatmulBenchmark().run()
