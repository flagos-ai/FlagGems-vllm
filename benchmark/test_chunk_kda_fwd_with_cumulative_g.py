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

"""KDA cumulative-gated forward entry against vLLM, in milliseconds."""

import pytest
import torch

import flaggems_vllm as gems

from .kda_bench_kit import (
    OFFICIAL_CHUNK,
    CumulativeBenchmark,
    _fg_chunk,
    _kda_entry,
    _reference,
    _vllm_kda,
)


@pytest.mark.chunk_kda_fwd_with_cumulative_g
def test_chunk_kda_fwd_with_cumulative_g():
    kda = _vllm_kda()
    cum = _kda_entry(
        kda, "_chunk_kda_fwd_with_cumulative_g", "chunk_kda_fwd_with_cumulative_g"
    )

    def _official(q, k, v, g64, g16, beta, scale, h0):
        # The private entry wants the cumulative gate head-major, ``[B, T, H,
        # K]``.  Feeding it the flattened ``[B, T, H*K]`` view that vLLM's own
        # ``chunk_local_cumsum`` produces walks its 64-token kernel past the
        # buffer and faults with an illegal address.
        g64 = g64.reshape(q.shape[0], q.shape[1], q.shape[2], q.shape[3])
        return cum(q, k, v, g64, beta, scale, h0, False, chunk_size=OFFICIAL_CHUNK)

    def _gems(q, k, v, g64, g16, beta, scale, h0):
        # ``_chunk_inputs`` keeps the gate flattened as [B, T, H*K] (vLLM's
        # layout), while the FlagGems entry point takes the head axis back out.
        # The kernel chunk must match the chunk-local cumsum width.
        g16 = g16.reshape(q.shape[0], q.shape[1], q.shape[2], q.shape[3])
        return gems.chunk_kda_fwd_with_cumulative_g(
            q, k, v, g16, beta, scale, h0, False, chunk_size=_fg_chunk(q.shape[1])
        )

    bench = CumulativeBenchmark(
        op_name="chunk_kda_fwd_with_cumulative_g",
        torch_op=_reference(_official) if cum is not None else None,
        gems_op=_gems,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
