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

import pytest

import flaggems_vllm
from baseline import hc_collapse as workload
from benchmark.hc_collapse_reference import source_reference, vendor_native

from . import base
from .conftest import Config
from .consts import BenchMode


class HCCollapseBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (*binding["shape"], int(binding["strided"]))
            for binding in workload.all_cases()
            if binding["shape"][0]
        ]
        self.shape_desc = "T, HC, H, stride2 (0/1)"

    def get_input_iter(self, dtype):
        for *shape, strided in self.shapes:
            self.base_variant = "stride2" if strided else "contiguous"
            args, _ = workload.build_inputs(
                {"shape": shape, "strided": bool(strided)}, dtype, self.device
            )
            yield args


@pytest.mark.hc_collapse
@pytest.mark.skipif(
    (
        flaggems_vllm.device not in ("cuda", "npu", "musa")
        or flaggems_vllm.vendor_name
        not in ("nvidia", "ascend", "metax", "thead", "hygon", "mthreads")
    )
    and flaggems_vllm.vendor_name != "enflame",
    reason="Requires NVIDIA, Ascend, MetaX, T-Head, Hygon, Moore Threads or Enflame",
)
def test_hc_collapse():
    if not Config.query and Config.mode == BenchMode.CUDAGRAPH:
        pytest.skip("hc_collapse benchmark uses non-graph timing")
    native = None
    if not Config.query:
        native = vendor_native(flaggems_vllm.vendor_name)
        if native is None:
            if flaggems_vllm.vendor_name == "nvidia":
                pytest.skip(
                    f"NVIDIA vLLM baseline: {workload.NATIVE_UNAVAILABLE_REASON}"
                )
            print(
                "Installed native HC API unavailable; timing the model source reference."
            )
            native = source_reference
    HCCollapseBenchmark(
        op_name="hc_collapse",
        torch_op=native,
        gems_op=flaggems_vllm.hc_collapse,
        dtypes=workload.DTYPES,
        is_inplace=workload.IS_INPLACE,
    ).run()
