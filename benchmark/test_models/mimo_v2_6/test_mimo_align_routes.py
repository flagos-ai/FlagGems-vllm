# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from benchmark import base
from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="C550 only. Use a fresh private TRITON_CACHE_DIR and TRITON_DISABLE_SWIZZLE=1.",
)


def _generate(shape, dtype, device):
    n = shape[0]
    yield torch.arange(n * 8, device=device, dtype=dtype).view(n, 8) % 256, 16, 256


def _reference(ids, block, experts):
    from flaggems_vllm import moe_align_block_size_no_tle

    return moe_align_block_size_no_tle(ids, block, experts)


class MiMoBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1,), (32,), (64,)]


@pytest.mark.mimo_align_routes
def test_mimo_align_routes():
    MiMoBenchmark(
        op_name="mimo_align_routes",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=lambda *a: fgv.mimo_align_routes(*a, ignore_invalid_experts=True),
        dtypes=[torch.int32],
    ).run()
