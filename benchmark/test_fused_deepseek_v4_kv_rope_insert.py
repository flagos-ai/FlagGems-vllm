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
import torch

import flaggems_vllm
from baseline.fused_deepseek_v4_kv_rope_insert import (
    CACHE_FORMATS,
    OP_NAME,
    build_inputs,
    mthreads_native,
    native,
)

from . import base

VLLM_REF = native(flaggems_vllm.device)

pytestmark = pytest.mark.fused_deepseek_v4_kv_rope_insert


class FusedDeepseekV4KVRopeInsertBenchmark(base.Benchmark):
    def __init__(self, cache_format, torch_op):
        super().__init__(OP_NAME, torch_op, [torch.bfloat16], is_inplace=True)
        self.cache_format = cache_format
        self.set_gems(flaggems_vllm.fused_deepseek_v4_kv_rope_insert)

    def get_input_iter(self, dtype):
        for num_tokens, num_tokens_insert, cache_block_size in self.shapes:
            binding = {
                "num_tokens": num_tokens,
                "num_tokens_insert": num_tokens_insert,
                "cache_block_size": cache_block_size,
                "cache_format": self.cache_format,
            }
            args, _ = build_inputs(binding, dtype, self.device)
            yield args


@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
def test_fused_deepseek_v4_kv_rope_insert(cache_format):
    torch_op = VLLM_REF
    if flaggems_vllm.vendor_name == "mthreads":
        # Enable the torch.cuda aliases used by the common timing harness.
        import torchada  # noqa: F401

        if cache_format == "packed_v4" and torch_op is None:
            torch_op = mthreads_native()

    torch.manual_seed(0)
    bench = FusedDeepseekV4KVRopeInsertBenchmark(cache_format, torch_op)
    bench.run()
