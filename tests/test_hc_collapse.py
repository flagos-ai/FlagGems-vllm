# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flaggems_vllm as gems

SHAPES = [
    (0, 4, 5120),
    (1, 4, 5120),
    (2, 1, 513),
    (7, 8, 5137),
    (33, 4, 5137),
    (128, 4, 5120),
    (1024, 4, 5120),
    (65537, 4, 65),
]

pytestmark = pytest.mark.skipif(
    gems.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="MetaX CUDA device required",
)


def build_inputs(shape, strided, device):
    t, hc, h = shape
    step = 2 if strided else 1
    x = torch.randn(t, hc, h * step, dtype=torch.bfloat16, device=device)[..., ::step]
    p = torch.rand(t, hc, dtype=torch.float32, device=device)
    if strided:
        p = p.t().contiguous().t()
    if t and hc:
        p[0].zero_()
        p[0, -1] = 1
    if t > 1 and hc == 4:
        p[1].fill_(1)
        x[1, 1] = -x[1, 0]
        x[1, 3] = -x[1, 2]
    return x, p


def reference(x, p):
    return (x.cpu().float() * p.cpu().unsqueeze(-1)).sum(dim=1).bfloat16()


@pytest.mark.hc_collapse
@pytest.mark.parametrize("shape", SHAPES + [(3, 0, 17), (2, 4, 0), (4096, 4, 127)])
@pytest.mark.parametrize("strided", [False, True])
def test_hc_collapse(shape, strided):
    from flaggems_vllm.runtime.backend._metax.ops.hc_collapse import hc_collapse

    assert gems.hc_collapse is hc_collapse
    torch.manual_seed(0)
    x, p = build_inputs(shape, strided, gems.device)
    old_x, old_p = x.clone(), p.clone()
    out = gems.hc_collapse(x, p)
    assert out.shape == (shape[0], shape[2])
    assert out.is_contiguous() and out.dtype == x.dtype and out.device == x.device
    torch.testing.assert_close(out.cpu(), reference(x, p), atol=0.016, rtol=0.01)
    assert torch.equal(x, old_x) and torch.equal(p, old_p)


@pytest.mark.hc_collapse
def test_hc_collapse_unsupported():
    x = torch.zeros((1, 4, 17), dtype=torch.bfloat16, device=gems.device)
    p = torch.ones((1, 4), dtype=torch.float32, device=gems.device)
    with pytest.raises(ValueError):
        gems.hc_collapse(x, p[:, :3])
    with pytest.raises(NotImplementedError):
        gems.hc_collapse(x.float(), p)
    with pytest.raises(NotImplementedError):
        gems.hc_collapse(x, p.bfloat16())
    with pytest.raises(NotImplementedError):
        gems.hc_collapse(x.requires_grad_(), p)
