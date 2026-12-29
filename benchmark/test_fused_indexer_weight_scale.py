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

import warnings

import pytest
import torch

import flaggems_vllm
from tests import test_fused_indexer_weight_scale as indexer_tests

from . import base
from .test_blas_perf_parallel import ParallelBenchmarkMixin

native_weight_scale = indexer_tests.native_weight_scale


def input_fn(shape, dtype, device):
    torch.manual_seed(0)
    tokens, heads = shape
    weights, q_scale = indexer_tests.make_inputs(tokens, heads, device, dtype=dtype)
    yield weights, q_scale, 128**-0.5 * heads**-0.5


class IndexerWeightScaleBenchmark(ParallelBenchmarkMixin, base.GenericBenchmark):
    RECORD_PARALLEL_RESULTS = True
    DEFAULT_SHAPES = [(1, 32), (35, 32), (16384, 32)]
    DEFAULT_SHAPE_DESC = "tokens, heads"

    def set_more_shapes(self):
        return []

    def get_input_iter(self, dtype):
        for index, inputs in enumerate(super().get_input_iter(dtype)):
            if index == 0 and flaggems_vllm.vendor_name == "mthreads":
                # Prime first-use setup equally for the compiled MThreads baseline.
                self.get_latency(self.torch_op, *inputs)
                self.get_latency(self.gems_op, *inputs)
            yield inputs


@pytest.mark.fused_indexer_weight_scale
@pytest.mark.skipif(
    indexer_tests.API_NAME not in vars(flaggems_vllm),
    reason="backend has no indexer weight scaling",
)
def test_fused_indexer_weight_scale(native_weight_scale):
    if (
        flaggems_vllm.vendor_name == "metax"
        and native_weight_scale is indexer_tests._reference_weight_scale
    ):
        warnings.warn(
            "MetaX vLLM has no glm5next indexer. Using the torch.compile "
            "reference expression as the benchmark baseline.",
            stacklevel=2,
        )
        native_weight_scale = torch.compile(
            native_weight_scale, dynamic=True, fullgraph=True
        )
    bench = IndexerWeightScaleBenchmark(
        op_name="fused_indexer_weight_scale",
        torch_op=native_weight_scale,
        input_fn=input_fn,
        dtypes=[torch.float32],
    )
    bench.set_gems(flaggems_vllm.fused_indexer_weight_scale)
    bench.run()
