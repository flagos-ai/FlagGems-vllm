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

"""Benchmark using the pinned native-vLLM baseline workload definition."""

import pytest

import flaggems_vllm
from baseline import concat_and_cache_mla_rope_fused as baseline

from . import base


class ConcatAndCacheMLARopeFusedBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return None


@pytest.mark.concat_and_cache_mla_rope_fused
def test_concat_and_cache_mla_rope_fused():
    def input_kwargs(shape, dtype, device):
        binding = baseline.binding_for_shape(shape)
        args, kwargs = baseline.build_inputs(binding, dtype, device)
        yield (*args, kwargs)

    bench = ConcatAndCacheMLARopeFusedBenchmark(
        op_name=baseline.OP_NAME,
        input_fn=input_kwargs,
        # Resolve the native vLLM wrapper; never substitute an eager fallback.
        torch_op=baseline.native(),
        gems_op=flaggems_vllm.concat_and_cache_mla_rope_fused,
        dtypes=baseline.DTYPES,
    )
    bench.run()
