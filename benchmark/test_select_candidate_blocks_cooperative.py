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

"""Measure candidate selection latency against the official optest baseline."""

import pytest
import torch

import flaggems_vllm
from baseline import select_candidate_blocks_cooperative as baseline

from . import base, consts
from .conftest import Config

RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024
_GEMS_WS = {}


def _input_fn(shape, dtype, device):
    rows, seq_len, width, block_size, k = shape
    logits = torch.randn(rows, width, dtype=dtype, device=device)
    row_ends = torch.full((rows,), seq_len, dtype=torch.int32, device=device)
    out = torch.empty((rows, k), dtype=torch.int32, device=device)
    yield logits, row_ends, block_size, out, seq_len


def _gems_op(logits, row_ends, block_size, out, seq_len):
    ws = _GEMS_WS.get(logits.device)
    if ws is None:
        ws = torch.empty(
            RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device=logits.device
        )
        _GEMS_WS[logits.device] = ws
    flaggems_vllm.select_candidate_blocks_cooperative(
        logits, row_ends, block_size, out, workspace=ws
    )
    return out


class SelectCandidateBlocksBenchmark(base.GenericBenchmark):
    DEFAULT_SHAPE_DESC = "rows, seq_len, width, block_size, k"
    DEFAULT_METRICS = ["latency"]

    def set_shapes(self, shape_file_path=None):
        self.shapes = [tuple(baseline.key_shape(case)) for case in baseline.grid()]
        # Single-row 128K has no optest record. Keep it for local latency runs.
        if (
            Config.base_data is None
            and Config.bench_level == consts.BenchLevel.COMPREHENSIVE
            and not Config.query
        ):
            self.shapes.append((1, 131072, 1048576, 8, 2048))

    def record_shapes(self, logits, row_ends, block_size, out, seq_len):
        # Equal padded tensor shapes may have very different live lengths.
        rows, width = logits.shape
        return {"baseline_key": [rows, seq_len, width, block_size, out.shape[1]]}


@pytest.mark.select_candidate_blocks_cooperative
def test_select_candidate_blocks_cooperative():
    bench = SelectCandidateBlocksBenchmark(
        input_fn=_input_fn,
        op_name=baseline.OP_NAME,
        torch_op=None,
        gems_op=_gems_op,
        dtypes=baseline.DTYPES,
    )
    bench.run()
