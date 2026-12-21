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

from . import base, consts, utils

vendor_name = flaggems_vllm.vendor_name


class RepetitionPenaltyBenchmark(base.Benchmark):
    def __init__(self, op_name, torch_op, dtypes):
        super().__init__(op_name, torch_op, dtypes)
        self.gems_op = None

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (1, 1024),
            (1, 4096),
            (1, 8192),
            (8, 4096),
            (16, 4096),
            (32, 1024),
            (8, 8192),
            (64, 32000),
        ]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            num_seqs, _ = shape
            yield (
                torch.randn(shape, dtype=dtype, device=self.device),
                torch.randint(0, 2, shape, dtype=torch.bool, device=self.device),
                torch.randint(0, 2, shape, dtype=torch.bool, device=self.device),
                torch.empty(num_seqs, dtype=dtype, device=self.device).uniform_(
                    1.0, 2.0
                ),
            )

    def set_gems(self, gems_op):
        self.gems_op = gems_op


UNSUPPORTED_VENDORS = {
    "metax",
    "kunlunxin",
    "iluvatar",
    "mthreads",
    "hygon",
    "cambricon",
}


@pytest.mark.skipif(utils.SkipVersion("vllm", "<0.4"), reason="vLLM <0.4 not supported")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(vendor_name in UNSUPPORTED_VENDORS, reason="Vendor not supported")
@pytest.mark.apply_repetition_penalties
def test_apply_repetition_penalties():
    if vendor_name == "enflame":
        # GCU images lack zmq, so vllm._custom_ops cannot be imported here.
        def torch_op(logits, prompt_mask, output_mask, repetition_penalties):
            penalties = repetition_penalties.unsqueeze(dim=1).repeat(1, logits.size(1))
            penalties = torch.where(prompt_mask | output_mask, penalties, 1.0)
            scaling = torch.where(logits > 0, 1.0 / penalties, penalties)
            logits *= scaling

        bench = RepetitionPenaltyBenchmark(
            op_name="apply_repetition_penalties",
            torch_op=torch_op,
            dtypes=consts.FLOAT_DTYPES,
        )
        bench.set_gems(flaggems_vllm.apply_repetition_penalties)
        bench.run()
        return

    vllm_ops = pytest.importorskip("vllm._custom_ops")

    bench = RepetitionPenaltyBenchmark(
        op_name="apply_repetition_penalties",
        torch_op=vllm_ops.apply_repetition_penalties,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flaggems_vllm.apply_repetition_penalties)
    bench.run()
