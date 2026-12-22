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

"""KDA fused gate+beta forward entry against vLLM, in milliseconds."""

import inspect

import pytest
import torch

import flaggems_vllm as gems

from . import base
from .kda_bench_kit import FusedGateBenchmark, _reference, _vllm_kda


@pytest.mark.chunk_kda_with_fused_gate_fwd
def test_chunk_kda_with_fused_gate_fwd():
    kda = _vllm_kda()

    # The MetaX C550 entry is special-cased: its bounded-gate variant trips
    # ``maca.shfl.sync`` inside the vendor's own intra kernel, so the keyword is
    # never forwarded there.  Hygon and Ascend do not expose the keyword at all,
    # which the signature check below covers.  The remaining vendors (thead,
    # mthreads, ...) accept it and are measured with the same bounded semantics
    # as our ``_gems`` call, so no environment switch is needed in CI.
    _fused_kwargs: dict[str, object] = {}
    if kda is not None and base.vendor_name != "metax":
        try:
            _params = inspect.signature(kda.chunk_kda_with_fused_gate_fwd).parameters
        except (TypeError, ValueError):
            _params = {}
        if "lower_bound" in _params:
            _fused_kwargs["lower_bound"] = -5.0

    def _official(q, k, v, raw_g, raw_beta, a_log, g_bias, scale, h0):
        return kda.chunk_kda_with_fused_gate_fwd(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            a_log,
            g_bias,
            scale,
            h0,
            False,
            **_fused_kwargs,
        )

    def _gems(q, k, v, raw_g, raw_beta, a_log, g_bias, scale, h0):
        return gems.chunk_kda_with_fused_gate_fwd(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            a_log,
            g_bias,
            scale,
            h0,
            False,
            -5.0,
        )

    # vLLM's Triton KDA baseline never finishes cold-compiling on GCU.
    torch_op = (
        None if base.vendor_name == "enflame" or kda is None else _reference(_official)
    )
    bench = FusedGateBenchmark(
        op_name="chunk_kda_with_fused_gate_fwd",
        torch_op=torch_op,
        gems_op=_gems,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
