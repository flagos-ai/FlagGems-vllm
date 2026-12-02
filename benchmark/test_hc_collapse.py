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

from . import base
from .conftest import Config
from .consts import BenchMode


class HCCollapseBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [tuple(binding["shape"]) for binding in workload.grid()]
        self.shape_desc = "T, HC, H"

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            args, _ = workload.build_inputs({"shape": shape}, dtype, self.device)
            yield args


@pytest.mark.hc_collapse
@pytest.mark.skipif(
    flaggems_vllm.device not in ("cuda", "npu")
    or flaggems_vllm.vendor_name not in ("nvidia", "ascend"),
    reason="Requires NVIDIA CUDA or Ascend NPU",
)
def test_hc_collapse():
    if not Config.query and Config.mode == BenchMode.CUDAGRAPH:
        pytest.skip("hc_collapse benchmark uses non-graph timing")
    native = None
    if flaggems_vllm.vendor_name == "nvidia" and not Config.query:
        native = workload.native()
        if native is None:
            pytest.skip(f"NVIDIA vLLM baseline: {workload.NATIVE_UNAVAILABLE_REASON}")
    HCCollapseBenchmark(
        op_name="hc_collapse",
        torch_op=native,
        gems_op=flaggems_vllm.hc_collapse,
        dtypes=workload.DTYPES,
        is_inplace=workload.IS_INPLACE,
    ).run()
