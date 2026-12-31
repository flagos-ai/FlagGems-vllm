# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_w8a8_forward
def test_mimo_w8a8_forward():
    from types import SimpleNamespace

    dev = torch.device("cuda", torch.cuda.current_device())
    handles = fgv.mimo_prepare_w8a8(dev)
    hooks = SimpleNamespace(
        sequence=torch.arange,
        align=fgv.mimo_align_routes,
        aq=fgv.mimo_aq_out,
        merge=fgv.mimo_merge_out,
    )
    a = torch.zeros((256, 512, 4096), device=dev, dtype=torch.int8)
    b = torch.zeros((256, 4096, 256), device=dev, dtype=torch.int8)
    sa = torch.ones((256, 512, 1), device=dev)
    sb = torch.ones((256, 4096, 1), device=dev)
    # With x=1 and exactly one unit input per channel, the two projections
    # select 1 and BF16(silu(1)) respectively. Eight equal routes sum exactly.
    a[:, :, 0] = 1
    b[:, :, 0] = 1
    expected = torch.nn.functional.silu(torch.ones(1, device=dev)).bfloat16()
    for n in (1, 65, 512):
        x = torch.ones((n, 4096), device=dev, dtype=torch.bfloat16)
        ids = torch.arange(8, dtype=torch.int32, device=dev).repeat(n, 1)
        weights = torch.full((n, 8), 0.125, device=dev)
        y = fgv.mimo_w8a8_forward(x, a, b, sa, sb, weights, ids, handles, prefill=hooks)
        assert y.dtype == x.dtype and torch.equal(y, expected.expand_as(x))
        with pytest.raises(ValueError):
            fgv.mimo_w8a8_forward(
                x, a, b, sa, sb[:, :512], weights, ids, handles, prefill=hooks
            )
