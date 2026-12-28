# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flaggems_vllm as gems


@pytest.mark.dsv4_topk
@pytest.mark.parametrize("rows", [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 65536])
@pytest.mark.parametrize("experts", [256, 384])
def test_dsv4_topk(rows, experts):
    generator = torch.Generator().manual_seed(17)
    logits = torch.randn(rows, experts, generator=generator)
    bias = torch.randn(experts, generator=generator) * 0.01
    scale = 1.5 if experts == 256 else 2.5
    raw = torch.nn.functional.softplus(logits).sqrt()
    scores = raw + bias
    weights, ids = gems.dsv4_topk(logits.to(gems.device), bias.to(gems.device), scale)
    ids = ids.cpu().long()
    assert weights.dtype == torch.float32
    assert ids.shape == (rows, 6)
    assert ((ids >= 0) & (ids < experts)).all()
    idx = ids.sort(dim=-1).values
    assert (idx[:, 1:] != idx[:, :-1]).all()
    # Permit an alternative expert only within FP32 rounding of the cutoff.
    cutoff = scores.topk(6, dim=-1).values[:, -1:]
    assert (scores.gather(1, ids) >= cutoff - 5e-7).all()
    expected = raw.gather(1, ids)
    expected *= scale / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(weights.cpu(), expected, atol=2e-5, rtol=1e-4)


@pytest.mark.dsv4_topk
@pytest.mark.parametrize("experts", [256, 384])
def test_dsv4_topk_all_tie(experts):
    logits = torch.zeros((32, experts), device=gems.device)
    bias = torch.zeros(experts, device=gems.device)
    weights, ids = gems.dsv4_topk(logits, bias, 1.5)
    torch.testing.assert_close(
        ids.cpu(), torch.arange(6, dtype=torch.int32).expand(32, 6)
    )
    torch.testing.assert_close(weights.cpu(), torch.full((32, 6), 0.25))
