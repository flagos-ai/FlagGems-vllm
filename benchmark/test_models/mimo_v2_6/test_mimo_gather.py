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
    yield torch.zeros(n, 1040, device=device, dtype=dtype), torch.arange(
        n, device=device, dtype=dtype
    ).flip(0), torch.empty(n, 1040, device=device, dtype=dtype)


def _reference(storage, slots, out):
    torch.index_select(storage, 0, slots, out=out)


class MiMoBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1,), (32,), (64,)]


@pytest.mark.mimo_gather
def test_mimo_gather():
    MiMoBenchmark(
        op_name="mimo_gather",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=fgv.mimo_gather,
        dtypes=[torch.int32],
    ).run()
