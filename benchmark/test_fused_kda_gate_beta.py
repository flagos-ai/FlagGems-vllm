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

"""KDA standalone fused gate+beta kernel against vLLM, in milliseconds."""

import pytest
import torch

import flaggems_vllm as gems

from . import base
from .kda_bench_kit import GateBenchmark, _reference, _vllm_kda


@pytest.mark.fused_kda_gate_beta
def test_fused_kda_gate_beta():
    if gems.vendor_name == "enflame" and getattr(
        base.Config, "enflame_fused_kda_gate_route", False
    ):
        bench = GateBenchmark(
            op_name="fused_kda_gate",
            torch_op=None,
            gems_op=lambda g4, raw_beta, a_log: gems.fused_kda_gate(
                g4, a_log, g4.shape[-1], lower_bound=-5.0
            ),
            dtypes=[torch.float16, torch.bfloat16],
        )
        bench.run()
        return
    kda = _vllm_kda()
    # ``getattr`` would trigger the namespace skip hook, which is exactly the
    # "no data" behaviour this case is meant to avoid; ask the namespace for
    # a plain lookup instead.
    beta_fn = kda.get("_fused_kda_gate_beta") if kda is not None else None
    torch_op = (
        (lambda g4, raw_beta, a_log: beta_fn(g4, raw_beta, a_log, None, -5.0))
        if beta_fn is not None
        else None
    )
    if torch_op is None:
        # The CI image ships vLLM 0.32, which has the fused gate+beta kernel;
        # older images (0.24) do not.  Time and record the FlagGems row there
        # anyway (no skip): without a vendor baseline the table reports the
        # latency only, so drop the inherited base file for this benchmark.
        print(
            "chunk_kda benchmark: installed vLLM has no fused gate+beta"
            " kernel; recording the FlagGems latency against the H100 ruler"
        )

    bench = GateBenchmark(
        op_name="fused_kda_gate_beta",
        # ``FG_KDA_GEMS_ONLY`` has to drop this reference too; otherwise the
        # vendor's gate kernel still runs on a device whose vLLM cannot launch
        # it (the C550 round got an AttributeError from the missing namespace).
        torch_op=_reference(torch_op) if torch_op is not None else None,
        gems_op=lambda g4, raw_beta, a_log: gems.fused_kda_gate_beta(
            g4, raw_beta, a_log, None, -5.0
        ),
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
