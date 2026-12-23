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
from flaggems_vllm.ops.moe_align_block_size import (
    moe_align_block_size,
    moe_align_block_size_no_tle,
)

from . import base

try:
    import os

    os.environ["VLLM_CONFIGURE_LOGGING"] = "0"
    import vllm._custom_ops as vllm_ops

    HAS_VLLM = True
    WARP_SIZE = 32
except ImportError:
    HAS_VLLM = False
    WARP_SIZE = 0


def _input_fn(shape, dtype, device):
    num_experts = shape[0]
    block_size = shape[1]
    dtype = torch.int32
    topk_ids = torch.randint(
        0, num_experts, (shape[2], shape[3]), dtype=dtype, device=device
    )
    padded_num_experts = ((num_experts + WARP_SIZE - 1) // WARP_SIZE) * WARP_SIZE

    # padded_num_experts in vllm._custom_ops.moe_align_block_size
    # must be less than 1024
    if padded_num_experts >= 1024:
        return

    # Buffer sizing must match vllm moe_align_block_size's wrapper: the op
    # writes up to numel + E * (block_size - 1) sorted entries and
    # cdiv(...) expert-block entries. Under-sizing them corrupts device
    # memory (GCU: device abort inside do_bench synchronize).
    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
    if topk_ids.numel() < num_experts:
        max_num_tokens_padded = min(
            topk_ids.numel() * block_size, max_num_tokens_padded
        )
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=dtype, device=device)
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size
    expert_ids = torch.empty((max_num_m_blocks,), dtype=dtype, device=device)
    num_tokens_post_pad = torch.empty(1, dtype=dtype, device=device)

    yield (
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
    )


class MoeAlignBlockSizeBenchmark(base.GenericBenchmark4DOnly):
    def set_shapes(self, shape_file_path: None):
        moe_align_block_size_shape = [
            (512, 64, 16384, 10),
            (512, 64, 6152, 10),
            (512, 64, 4727, 10),
            (512, 64, 1905, 10),
            (512, 64, 11575, 10),
            (512, 64, 1032, 10),
            (512, 64, 4201, 10),
            (512, 64, 2056, 10),
            (512, 64, 7561, 10),
            (512, 64, 4104, 10),
            (512, 64, 14281, 10),
        ]
        self.shapes = moe_align_block_size_shape

    def set_more_shapes(self):
        return []


@pytest.mark.moe_align_block_size_triton
@pytest.mark.skipif(not HAS_VLLM, reason="vllm not installed")
@pytest.mark.skipif(
    flaggems_vllm.vendor_name == "enflame",
    reason="vLLM native ref is unsupported on enflame",
)
def test_moe_align_block_size_triton():
    gems_op = flaggems_vllm.moe_align_block_size_triton
    bench = MoeAlignBlockSizeBenchmark(
        op_name="moe_align_block_size_triton",
        input_fn=_input_fn,
        torch_op=vllm_ops.moe_align_block_size,
        dtypes=[
            torch.int32,
        ],
    )

    bench.set_gems(gems_op)
    bench.run()


class MetaXLocalAlignmentBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1, 16), (19, 16), (64, 32), (128, 32), (2048, 64), (4096, 64)]
        self.shape_desc = "tokens, block size"

    def set_more_shapes(self):
        return []


@pytest.mark.moe_align_block_size_triton
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="requires MetaX")
def test_moe_align_local_experts_perf():
    def inputs(shape, dtype, device):
        rows, block_size = shape
        ids = torch.randint(0, 256, (rows, 8), dtype=dtype, device=device)
        expert_map = torch.full((256,), -1, dtype=torch.int32, device=device)
        expert_map[::8] = torch.arange(32, dtype=torch.int32, device=device)
        yield ids, block_size, 256, expert_map

    def local_align(*args):
        return moe_align_block_size(*args, ignore_invalid_experts=True)

    bench = MetaXLocalAlignmentBenchmark(
        op_name="moe_align_block_size_local_experts",
        input_fn=inputs,
        torch_op=moe_align_block_size_no_tle,
        gems_op=local_align,
        dtypes=[torch.int32],
    )
    bench.run()
