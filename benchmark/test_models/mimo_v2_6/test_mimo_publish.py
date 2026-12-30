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
    idx = torch.arange(n, device=device, dtype=dtype)
    edits = torch.stack((idx, idx * 0, idx * 32, idx * 0 + 32), 1)
    yield torch.zeros(n, 32, device=device, dtype=dtype), edits, torch.arange(
        n * 32, device=device, dtype=dtype
    )


def _reference(out, edits, data):
    out.index_copy_(0, edits[:, 0].long(), data.view_as(out))


class MiMoBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1,), (32,), (64,)]


@pytest.mark.mimo_publish
def test_mimo_publish():
    MiMoBenchmark(
        op_name="mimo_publish",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=fgv.mimo_publish,
        dtypes=[torch.int32],
    ).run()
