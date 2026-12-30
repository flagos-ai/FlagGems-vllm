# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_prepare_w8a8
def test_mimo_prepare_w8a8():
    dev = torch.device("cuda", torch.cuda.current_device())
    (decode, routes), prefill = fgv.mimo_prepare_w8a8(dev)
    assert len({id(h) for h in (*decode, *prefill)}) == 4
    assert routes.device == dev and routes.dtype == torch.int32
    assert torch.equal(routes, torch.arange(512, device=dev, dtype=torch.int32))
