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

"""Use the native CUDA baseline on NVIDIA and optest data elsewhere."""

import pytest
import torch

import flaggems_vllm as gems
from baseline import select_candidate_blocks_cooperative as workload
from flaggems_vllm.ops.select_candidate_blocks_cooperative import (
    RADIX_TOPK_WORKSPACE_SIZE,
)

from . import base


def _native_reference():
    # The collector wraps NVIDIA's cooperative_topk with its own workspace.
    if gems.vendor_name != "nvidia":
        return None
    native = workload.native()
    if not callable(native) or native is gems.select_candidate_blocks_cooperative:
        return None
    return native


class SelectCandidateBlocksBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "rows, seq_len, width, block_size, k"

    def __init__(self):
        super().__init__(
            workload.OP_NAME,
            torch_op=_native_reference(),
            gems_op=self._gems_op,
            dtypes=workload.DTYPES,
        )
        if self.torch_op is None:
            self.metrics = self.to_bench_metrics = ["latency"]

    def set_shapes(self, shape_file_path=None):
        self.bindings = {tuple(workload.key_shape(b)): b for b in workload.grid()}
        self.shapes = list(self.bindings)

    def get_input_iter(self, dtype):
        self.workspace = torch.empty(
            RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device=gems.device
        )
        for shape in self.shapes:
            self.binding = self.bindings[shape]
            args, kwargs = workload.build_inputs(self.binding, dtype, gems.device)
            yield (*args, kwargs)

    def _gems_op(self, logits, row_ends, block_size, out):
        gems.select_candidate_blocks_cooperative(
            logits, row_ends, block_size, out, workspace=self.workspace
        )
        return out

    def record_shapes(self, *args, **kwargs):
        # Equal padded tensor shapes can have different live sequence lengths.
        return {
            "baseline_key": workload.key_shape(self.binding),
            "inputs": super().record_shapes(*args, **kwargs),
        }


@pytest.mark.select_candidate_blocks_cooperative
def test_select_candidate_blocks_cooperative():
    SelectCandidateBlocksBenchmark().run()
