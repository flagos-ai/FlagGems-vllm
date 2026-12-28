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

"""KDA plain forward entry (``chunk_kda_fwd``) against vLLM, in milliseconds."""

import pytest
import torch

import flaggems_vllm as gems

from . import base
from .kda_bench_kit import ForwardBenchmark, _reference, _vllm_kda


@pytest.mark.chunk_kda_fwd
def test_chunk_kda_fwd():
    kda = _vllm_kda()

    def _official(q, k, v, g, beta, scale, h0):
        return kda.chunk_kda_fwd(q, k, v, g, beta, scale, h0, False)

    def _gems(q, k, v, g, beta, scale, h0):
        return gems.chunk_kda_fwd(q, k, v, g, beta, scale, h0, False)

    # vLLM's Triton KDA baseline never finishes cold-compiling on GCU.
    torch_op = (
        None if base.vendor_name == "enflame" or kda is None else _reference(_official)
    )
    bench = ForwardBenchmark(
        op_name="chunk_kda_fwd",
        torch_op=torch_op,
        gems_op=_gems,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
