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
import os

import pytest
import torch

import flaggems_vllm as gems

from . import base
from .kda_bench_kit import FusedGateBenchmark, _reference, _vllm_kda


@pytest.mark.chunk_kda_with_fused_gate_fwd
def test_chunk_kda_with_fused_gate_fwd():
    if (
        base.vendor_name == "ascend"
        and os.environ.get("FG_KDA_ASCEND_DEVICE_BOUND") != "1"
    ):
        # Each iteration is one monolithic Ascend launch (~2.3 s at 8192
        # tokens) and on a shared NPU the warmup/measure loops overrun the
        # AICore watchdog (507014).  With an exclusive card -- which
        # benchmark/conftest.py arranges for plain ``pytest`` -- the row is
        # measured normally.
        pytest.skip(
            "910B: no exclusive NPU bound; the fused-gate forward benchmark"
            " trips the AICore watchdog (507014) on a shared card"
        )
    kda = _vllm_kda()

    # Vendor baselines are measured with the vendor entry's own defaults: the
    # MetaX C550 vLLM rejects ``lower_bound`` (the bounded-gate variant trips
    # ``maca.shfl.sync`` in its own intra kernel), and Hygon's KDA does not even
    # expose the keyword.  Passing it unconditionally used to turn those rows
    # into a signature mismatch / dead kernel and drop every fused baseline back
    # to the H100 ruler.  ``FG_KDA_VENDOR_LOWER_BOUND=1`` restores the kwarg for
    # a one-off semantic A/B.
    _fused_kwargs = {}
    if os.environ.get("FG_KDA_VENDOR_LOWER_BOUND", "") == "1" and kda is not None:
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

    bench = FusedGateBenchmark(
        op_name="chunk_kda_with_fused_gate_fwd",
        torch_op=_reference(_official) if kda is not None else None,
        gems_op=_gems,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
