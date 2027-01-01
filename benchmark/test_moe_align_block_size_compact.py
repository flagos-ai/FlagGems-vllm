# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact alignment benchmark with the same complete four-stage reference."""
import pytest
import torch

from flaggems_vllm import runtime

from .test_moe_align_small_routes_perf import (
    AlignmentBenchmark,
    compact,
    native_four_stage,
)


@pytest.mark.moe_align_block_size_compact
@pytest.mark.skipif(
    runtime.device.vendor_name != "metax", reason="MetaX compact alignment"
)
def test_compact_alignment():
    AlignmentBenchmark(
        compact_mode=True,
        op_name="moe_align_block_size_compact",
        torch_op=native_four_stage,
        gems_op=compact,
        dtypes=[torch.int32],
    ).run()
