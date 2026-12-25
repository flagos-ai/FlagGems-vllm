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

from typing import Generator

import pytest
import torch

import flaggems_vllm
from tests.test_gather_kda_state import (
    load_vllm_ascend_gather_initial_states,
    pytorch_gather_initial_states,
)

from . import base

# Production & stress shapes:
# - Rows 1-4: GLM-5.3-Flash TP16 serving profile (S=8256, H=4, V=K=128, N in {4,8,12,16})
# - Rows 5-10: stress batch / pool / head / small-row variants
# - Rows 11-12: GLM-5.3-Flash TP1 cache geometry (S=376, H=64, V=K=128, N in {1, 8})
SHAPES = (
    # S slots, N seqs, H heads, V, K
    (8256, 4, 4, 128, 128),
    (8256, 8, 4, 128, 128),
    (8256, 12, 4, 128, 128),
    (8256, 16, 4, 128, 128),
    (8256, 32, 4, 128, 128),
    (8256, 64, 4, 128, 128),
    (16384, 16, 4, 128, 128),
    (8256, 16, 8, 128, 128),
    (8256, 16, 4, 64, 32),
    (8256, 1, 4, 128, 128),
    (376, 1, 64, 128, 128),
    (376, 8, 64, 128, 128),
)


class KdaStateGatherBenchmark(base.Benchmark):
    DEFAULT_DTYPES = [torch.bfloat16, torch.float32]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.shape_desc = "S,N,H,V,K"

    def set_shapes(self, shape_file_path=None):
        self.shapes = SHAPES

    def get_input_iter(self, dtype) -> Generator:
        for i, (S, N, H, V, K) in enumerate(self.shapes):
            torch.manual_seed(1000 + i)
            state = torch.randn(S, H, V, K, dtype=dtype, device=self.device)
            indices = (
                torch.randperm(S, device="cpu")[:N].to(torch.int32).to(self.device)
            )
            has = (torch.rand(N) > 0.3).to(torch.bool).to(self.device)
            yield state, indices, has


@pytest.mark.gather_kda_state
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("ascend", "hygon"),
    reason="targets Ascend and Hygon",
)
def test_gather_kda_state_perf():
    if flaggems_vllm.vendor_name == "ascend":
        baseline_op = load_vllm_ascend_gather_initial_states()
    else:
        baseline_op = pytorch_gather_initial_states

    KdaStateGatherBenchmark(
        op_name="gather_kda_state",
        torch_op=baseline_op,
        gems_op=flaggems_vllm.gather_kda_state,
        dtypes=[torch.bfloat16, torch.float32],
    ).run()
