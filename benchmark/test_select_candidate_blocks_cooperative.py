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

"""Prefer the installed vLLM implementation, falling back to optest data."""

import pytest
import torch

import flaggems_vllm
from baseline import select_candidate_blocks_cooperative as baseline

from . import base

RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024
_GEMS_WS = {}


def _vendor_native():
    try:
        from vllm.models.deepseek_v41.nvidia.specialized_decode.attention import (
            candidate_topk,
        )

        op = getattr(candidate_topk, baseline.OP_NAME, None)
    except (ImportError, OSError, RuntimeError, AttributeError):
        op = None

    if flaggems_vllm.vendor_name == "nvidia":
        # A standalone benchmark may not have a vLLM worker workspace.
        # The collector can run the same CUDA op with its own workspace.
        try:
            from vllm.v1.worker.workspace import current_workspace_manager

            current_workspace_manager()
        except (ImportError, AssertionError, RuntimeError):
            op = None
        if not callable(op):
            op = baseline.native()

    if not callable(op) or op is flaggems_vllm.select_candidate_blocks_cooperative:
        return None

    def native(logits, row_ends, block_size, out, seq_len):
        op(logits, row_ends, block_size, out)
        return out

    return native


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

    def set_shapes(self, shape_file_path=None):
        self.shapes = [tuple(baseline.key_shape(case)) for case in baseline.grid()]

    def record_shapes(self, logits, row_ends, block_size, out, seq_len):
        # Equal padded tensor shapes may have very different live lengths.
        rows, width = logits.shape
        return {"baseline_key": [rows, seq_len, width, block_size, out.shape[1]]}


@pytest.mark.select_candidate_blocks_cooperative
def test_select_candidate_blocks_cooperative():
    bench = SelectCandidateBlocksBenchmark(
        input_fn=_input_fn,
        op_name=baseline.OP_NAME,
        torch_op=_vendor_native(),
        gems_op=_gems_op,
        dtypes=baseline.DTYPES,
    )
    bench.run()
