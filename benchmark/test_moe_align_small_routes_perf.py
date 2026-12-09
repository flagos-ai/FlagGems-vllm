# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Full allocating four-stage reference, allocating fast path and compact API."""
import pytest
import torch
import triton

from flaggems_vllm import moe_align_block_size_compact, runtime
from flaggems_vllm.ops.moe_align_block_size import (
    _moe_align_block_size_triton_4stage,
    moe_align_block_size_no_tle,
)

from . import base, consts


def native_four_stage(ids, experts):
    routes = ids.numel()
    capacity = routes + experts * 15
    if routes < experts:
        capacity = min(routes * 16, capacity)
    sorted_ids = torch.empty(capacity, dtype=torch.int32, device=ids.device)
    block_experts = torch.empty(
        triton.cdiv(capacity, 16), dtype=torch.int32, device=ids.device
    )
    total = torch.empty(1, dtype=torch.int32, device=ids.device)
    _moe_align_block_size_triton_4stage(
        ids, experts, 16, sorted_ids, block_experts, total
    )
    return sorted_ids, block_experts, total


def allocating(ids, experts):
    return moe_align_block_size_no_tle(ids, 16, experts)


def compact(ids, experts):
    return moe_align_block_size_compact(ids, 16, experts)


class AlignmentBenchmark(base.Benchmark):
    def __init__(self, *, compact_mode, **kwargs):
        self.compact_mode = compact_mode
        super().__init__(**kwargs)

    def set_shapes(self, shape_file_path=None):
        rows = (2, 8, 16, 64) if self.compact_mode else (2, 8, 16, 64, 128, 4096)
        if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
            rows = (2, 4, 8, 12, 16, 24, 32, 64)
            if not self.compact_mode:
                rows += (128, 4096)
        experts = (896, 1024) if self.compact_mode else (1024,)
        self.shapes = [(m, e) for m in rows for e in experts]

    def get_input_iter(self, dtype):
        for m, e in self.shapes:
            yield torch.randint(e, (m, 16), device=self.device, dtype=dtype), e


@pytest.mark.moe_align_block_size
@pytest.mark.skipif(runtime.device.vendor_name != "metax", reason="MetaX alignment")
def test_allocating_alignment():
    AlignmentBenchmark(
        compact_mode=False,
        op_name="moe_align_block_size",
        torch_op=native_four_stage,
        gems_op=allocating,
        dtypes=[torch.int32],
    ).run()
