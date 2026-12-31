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
    idx = torch.arange(n + 1, device=device, dtype=dtype)
    yield torch.zeros(n, 32, device=device, dtype=dtype), idx[:-1].flip(
        0
    ), idx * 32, idx[:-1] * 0, torch.empty(n * 32, device=device, dtype=dtype)


def _reference(storage, slots, starts, offsets, out):
    # Fixed 32-token rows and zero offsets in this benchmark.
    torch.index_select(storage, 0, slots, out=out.view_as(storage))


class MiMoBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1,), (32,), (64,)]


@pytest.mark.mimo_read_tokens
def test_mimo_read_tokens():
    MiMoBenchmark(
        op_name="mimo_read_tokens",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=fgv.mimo_read_tokens,
        dtypes=[torch.int32],
    ).run()
