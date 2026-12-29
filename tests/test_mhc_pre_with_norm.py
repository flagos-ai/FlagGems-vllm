# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flaggems_vllm as gems


@pytest.mark.mhc_pre_with_norm
@pytest.mark.skipif(
    gems.vendor_name not in ("mthreads", "enflame"), reason="MThreads only"
)
@pytest.mark.parametrize("tokens", [1, 7, 8, 16, 32, 63, 64, 65])
@pytest.mark.parametrize("variant", ["weighted", "no_norm", "strided"])
def test_mhc_pre_with_norm(tokens, variant):
    torch.manual_seed(247)
    device = gems.device
    x = torch.randn((tokens, 4, 3584), device=device, dtype=torch.bfloat16)
    fn = torch.randn((24, 14336), device=device, dtype=torch.float32) * 0.003
    scale = torch.randn(3, device=device) * 0.1
    bias = torch.randn(24, device=device) * 0.1
    gamma = torch.randn(7168, device=device, dtype=torch.bfloat16)[::2]
    if variant == "weighted":
        gamma = gamma.contiguous()
    elif variant == "no_norm":
        gamma = None
    args = (x, fn, scale, bias, 1e-6, 1e-6, 1e-6, 2.0, 20)
    before = x.clone()
    post, comb, y = gems.mhc_pre(*args)
    expected = y
    if gamma is not None:
        z = y.float()
        expected = (
            z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6) * gamma.float()
        ).to(y.dtype)
    a, b, out = gems.mhc_pre_with_norm(*args, norm_weight=gamma, norm_eps=1e-6)
    assert torch.equal(x, before)
    torch.testing.assert_close(a, post, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(b, comb, atol=1e-6, rtol=1e-5)
    assert out.shape == expected.shape and out.dtype == expected.dtype
    torch.testing.assert_close(out, expected, atol=0.002, rtol=0.016)
