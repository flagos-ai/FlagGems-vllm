# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flaggems_vllm as gems


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(gems.vendor_name != "mthreads", reason="MThreads only")
def test_bf16_single_token_experts():
    device = gems.device
    torch.manual_seed(352)
    kw = dict(device=device, dtype=torch.bfloat16)
    w1 = torch.randn(64, 1024, 3584, **kw).mul_(0.015625)
    w2 = torch.randn(64, 3584, 512, **kw).mul_(0.03125)
    # Reuse the buffers with a new route order, including the last expert.
    ids = torch.tensor([[0, 24, 7, 63]], device=device, dtype=torch.int32)
    scores = torch.tensor([[0.4, 0.1, 0.2, 0.3]], device=device, dtype=torch.float32)
    for routes in ([0, 24, 7, 63], [63, 7, 3, 0]):
        ids.copy_(torch.tensor([routes], device=device, dtype=torch.int32))
        x = torch.randn(1, 3584, **kw)
        before = x.clone()
        y = gems.fused_experts_impl(x, w1, w2, scores, ids)
        ref = torch.zeros_like(x, dtype=torch.float32)
        for j, expert in enumerate(routes):
            gate, up = (x.float() @ w1[expert].float().T).chunk(2, dim=-1)
            act = torch.nn.functional.silu(gate) * up
            ref += scores[0, j] * (act @ w2[expert].float().T)
        assert y.shape == x.shape and y.dtype == x.dtype
        assert torch.equal(x, before)
        torch.testing.assert_close(y.float(), ref, atol=0.01, rtol=0.02)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(gems.vendor_name != "mthreads", reason="MThreads only")
def test_single_token_dispatch(monkeypatch):
    from importlib import import_module

    from flaggems_vllm.runtime import torch_device_fn

    backend = import_module("flaggems_vllm.runtime.backend._mthreads.ops.fused_moe")
    monkeypatch.setattr(torch_device_fn, "get_device_name", lambda index: "MTT S5000")
    monkeypatch.setattr(backend, "single_token_experts", lambda *args: "fast")
    monkeypatch.setattr(
        backend, "_fused_experts_impl", lambda *args, **kwargs: "default"
    )
    kw = dict(device=gems.device, dtype=torch.bfloat16)
    x = torch.empty(1, 3584, **kw)
    w1 = torch.zeros(1, **kw).expand(64, 1024, 3584)
    w2 = torch.zeros(1, **kw).expand(64, 3584, 512)
    scores = torch.empty(1, 4, device=gems.device, dtype=torch.float32)
    ids = torch.empty(1, 4, device=gems.device, dtype=torch.int32)
    op = gems.fused_experts_impl
    assert op(x, w1, w2, scores, ids) == "default"
    args = (x, w1.contiguous(), w2.contiguous(), scores, ids)
    assert op(*args) == "fast"
    assert op(*args, apply_router_weight_on_input=True) == "default"
    assert op(*args, use_int8_w8a16=True) == "default"
    assert op(*args, expert_map=ids) == "default"
    assert op(*args, activation="gelu") == "default"
    assert (
        op(x.expand(2, -1), *args[1:3], scores.expand(2, -1), ids.expand(2, -1))
        == "default"
    )
    monkeypatch.setattr(torch_device_fn, "get_device_name", lambda index: "MTT S5000X")
    assert op(*args) == "default"
