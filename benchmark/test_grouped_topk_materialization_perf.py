# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Full materialization and native routing versus fused MetaX selection."""

import pytest
import torch

from flaggems_vllm import runtime
from tests.grouped_topk_materialization_utils import candidate, reference

from . import base, consts


class MaterializedTopKBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        rows = (1, 16, 64, 512, 4096)
        if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
            rows = (1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 512, 1024, 2048, 4096)
        self.shapes = [(m, 896) for m in rows]

    def get_input_iter(self, dtype):
        for rows, experts in self.shapes:
            scores = torch.randn(rows, experts, dtype=dtype, device=self.device)
            bias = torch.randn(experts, dtype=dtype, device=self.device) * 0.1
            yield scores, bias
            if rows == 64:
                mask = torch.arange(rows, device=self.device) % 4 == 0
                yield scores, bias, mask


@pytest.mark.grouped_topk
@pytest.mark.skipif(runtime.device.vendor_name != "metax", reason="MetaX-only mode")
def test_materialized_grouped_topk():
    MaterializedTopKBenchmark(
        op_name="grouped_topk",
        torch_op=reference,
        gems_op=candidate,
        dtypes=[torch.float32, torch.bfloat16],
    ).run()
