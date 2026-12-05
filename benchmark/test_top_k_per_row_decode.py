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

"""Benchmark the decode top-K operator on the native baseline workloads."""

import pytest

import flaggems_vllm
from baseline import top_k_per_row_decode

from . import base

pytestmark = pytest.mark.skipif(
    not flaggems_vllm.runtime.torch_device_fn.is_available(),
    reason="accelerator device required",
)


class TopKPerRowDecodeBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = ", ".join(top_k_per_row_decode.SHAPE_FIELDS)

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            tuple(binding[field] for field in top_k_per_row_decode.SHAPE_FIELDS)
            for binding in top_k_per_row_decode.grid()
        ]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            binding = dict(zip(top_k_per_row_decode.SHAPE_FIELDS, shape))
            args, _ = top_k_per_row_decode.build_inputs(binding, dtype, self.device)
            yield args


@pytest.mark.top_k_per_row_decode
def test_top_k_per_row_decode():
    bench = TopKPerRowDecodeBenchmark(
        op_name=top_k_per_row_decode.OP_NAME,
        torch_op=top_k_per_row_decode.native(),
        gems_op=flaggems_vllm.top_k_per_row_decode,
        dtypes=top_k_per_row_decode.DTYPES,
        is_inplace=top_k_per_row_decode.IS_INPLACE,
    )
    bench.run()
