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

    def alloc(*shape, dtype=torch.bfloat16):
        return torch.zeros(shape, device=device, dtype=dtype)

    args = (
        alloc(1040, 64, 1, 320)[..., 192:],
        torch.tensor([65536], dtype=torch.int32, device=device),
        torch.arange(1040, dtype=torch.int32, device=device)[None, :],
        alloc(1, 2080, 128, 32),
    )

    yield args


def _reference(value, ends, table, out):
    # Single contiguous full-page request used by this benchmark.
    out[0, :2048].copy_(value[:1024].reshape(2048, 32, 128).transpose(1, 2))


class MiMoBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(65536,)]


@pytest.mark.mimo_pack_v_out
def test_mimo_pack_v_out():
    MiMoBenchmark(
        op_name="mimo_pack_v_out",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=fgv.mimo_pack_v_out,
        dtypes=[torch.bfloat16],
    ).run()
