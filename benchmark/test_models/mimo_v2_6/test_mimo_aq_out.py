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

    args = (
        alloc(8 * n, 512),
        alloc(8 * n, 256, dtype=torch.int8),
        alloc(8 * n, 1, dtype=torch.float32),
    )

    yield args


def _reference(x, quant, scale):
    a, b = x.float().chunk(2, dim=-1)
    z = (a / (1.0 + torch.exp(-a)) * b).bfloat16().float()
    peak = z.abs().amax(dim=-1, keepdim=True)
    scale.copy_(torch.where(peak > 0, peak / 127, 1.0))
    quant.copy_((z / scale).round().clamp(-127, 127))


class MiMoBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(8192,), (16384,)]


@pytest.mark.mimo_aq_out
def test_mimo_aq_out():
    MiMoBenchmark(
        op_name="mimo_aq_out",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=fgv.mimo_aq_out,
        dtypes=[torch.bfloat16],
    ).run()
