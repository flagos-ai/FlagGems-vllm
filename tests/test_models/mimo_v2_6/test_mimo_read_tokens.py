# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_read_tokens
def test_mimo_read_tokens():
    storage = torch.arange(12, device="cuda", dtype=torch.int32).view(3, 4)
    slots = storage.new_tensor([2, 0])
    out = storage.new_full((4,), -1)
    fgv.mimo_read_tokens(
        storage, slots, storage.new_tensor([0, 2, 3]), storage.new_tensor([1, 2]), out
    )
    assert out.tolist() == [9, 10, 2, -1]
