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
    yield (torch.device("cuda", torch.cuda.current_device()),)


def _reference(device):
    from mctlassEx.FusedMoeGEMM import FusedMoeGEMM

    with torch.cuda.device(device):
        return (
            (FusedMoeGEMM(), FusedMoeGEMM()),
            torch.arange(512, device=device, dtype=torch.int32),
        ), (FusedMoeGEMM(), FusedMoeGEMM())


class MiMoBenchmark(base.GenericBenchmark):
    def unpack_to_args_kwargs(self, input_tuple):
        # Keep opaque positional arguments that the generic tensor filter drops.
        return list(input_tuple), {}

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1,)]


@pytest.mark.mimo_prepare_w8a8
def test_mimo_prepare_w8a8():
    MiMoBenchmark(
        op_name="mimo_prepare_w8a8",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=fgv.mimo_prepare_w8a8,
        dtypes=[torch.int32],
    ).run()
