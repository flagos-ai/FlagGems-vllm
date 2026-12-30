# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_align_routes
def test_mimo_align_routes():
    ids = torch.arange(8, device="cuda", dtype=torch.int32)[None, :]
    order, experts, length = fgv.mimo_align_routes(
        ids, 16, 256, ignore_invalid_experts=True
    )
    assert length.item() == 128
    for i in range(8):
        row = order[i * 16 : (i + 1) * 16]
        assert row[row < 8].tolist() == [experts[i].item()]
    with pytest.raises(ValueError):
        fgv.mimo_align_routes(ids, 0, 256, ignore_invalid_experts=True)
