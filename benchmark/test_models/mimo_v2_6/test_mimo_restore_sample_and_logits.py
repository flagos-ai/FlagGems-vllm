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
    yield idx[:-1].clone(), idx[:-1].flip(0).long(), idx[:-1, None].clone(), idx, idx[
        :-1
    ].clone()


def _reference(ids, mapping, previous, bounds, indices):
    ids.index_copy_(0, indices.long(), previous[:, 0].index_select(0, mapping))


class MiMoBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1,), (32,), (64,)]


@pytest.mark.mimo_restore_sample_and_logits
def test_mimo_restore_sample_and_logits():
    MiMoBenchmark(
        op_name="mimo_restore_sample_and_logits",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=fgv.mimo_restore_sample_and_logits,
        dtypes=[torch.int32],
    ).run()
