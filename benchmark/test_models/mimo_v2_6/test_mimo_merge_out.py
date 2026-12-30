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

    def alloc(*shape, dtype=torch.bfloat16):
        return torch.zeros(shape, device=device, dtype=dtype)

    args = (alloc(8 * n, 4096), alloc(n, 8, dtype=torch.float32), alloc(n, 4096))

    yield args


def _reference(down, weights, out):
    acc = torch.zeros_like(out, dtype=torch.float32)
    for i in range(8):
        acc.add_((down[i::8].float() * weights[:, i : i + 1]).bfloat16().float())
    out.copy_(acc)


class MiMoBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(8192,), (16384,)]


@pytest.mark.mimo_merge_out
def test_mimo_merge_out():
    MiMoBenchmark(
        op_name="mimo_merge_out",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=fgv.mimo_merge_out,
        dtypes=[torch.bfloat16],
    ).run()
