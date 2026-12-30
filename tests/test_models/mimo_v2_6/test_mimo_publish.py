# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_publish
def test_mimo_publish():
    data = torch.tensor([4, 5], dtype=torch.int32, device="cuda")
    storage = data.new_zeros(2, 4)
    edits = data.new_tensor([[1, 1, 0, 2]])
    fgv.mimo_publish(storage, edits, data)
    assert storage.tolist() == [[0] * 4, [0, 4, 5, 0]]
    with pytest.raises(ValueError):
        fgv.mimo_publish(storage, edits.long(), data)
