# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_gather
def test_mimo_gather():
    storage = torch.arange(12, device="cuda", dtype=torch.int32).view(3, 4)
    slots = storage.new_tensor([2, 0])
    out = torch.full_like(storage, -1)
    fgv.mimo_gather(storage, slots, out)
    assert torch.equal(out[:2], storage[[2, 0]])
    assert out[2].tolist() == [-1] * 4
    with pytest.raises(ValueError):
        fgv.mimo_gather(storage, slots, out.T)
