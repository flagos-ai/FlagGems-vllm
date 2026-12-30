# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_restore_sample_and_logits
def test_mimo_restore_sample_and_logits():
    ids = torch.arange(5, device="cuda", dtype=torch.int32)
    offsets = ids.new_tensor([1, 4])
    previous = ids.new_tensor([[101], [102]])
    bounds = ids.new_tensor([0, 2, 5])
    rows = ids.new_tensor([1, 0], dtype=torch.int64)
    fgv.mimo_restore_sample_and_logits(ids, None, None, bounds, offsets)
    fgv.mimo_restore_sample_and_logits(
        ids,
        rows,
        previous,
        bounds,
        offsets,
        ids.new_tensor([1, 0]),
        ids.new_tensor([0, 1]),
    )
    assert ids.tolist() == [0, 1, 2, 3, 101]
    fgv.mimo_restore_sample_and_logits(ids, rows, previous, bounds, offsets)
    assert ids.tolist() == [0, 102, 2, 3, 101]
