# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Actual C550 H8/D256/1056 layout, packed counts and BF16 gate boundary."""

import pytest
import torch

import flaggems_vllm as fgv

pytestmark = [
    pytest.mark.qsa_sparse_paged_attention,
    pytest.mark.skipif(
        fgv.vendor_name != "metax" or "C550" not in torch.cuda.get_device_name(),
        reason="MetaX C550 QSA path",
    ),
]


def make_case(rows, fp32_gate=False):
    torch.manual_seed(64)
    raw = torch.empty_strided(
        (4, 1056, 2, 1, 256),
        (5744640, 512, 256, 256, 1),
        device=fgv.device,
        dtype=torch.bfloat16,
    )
    raw.normal_(std=0.1)
    k, v = raw[:, :, 0], raw[:, :, 1]
    q = torch.randn(rows, 8, 256, device=fgv.device, dtype=torch.bfloat16) * 0.1
    gate = torch.randn(
        rows,
        8 * 256,
        device=fgv.device,
        dtype=torch.float32 if fp32_gate else torch.bfloat16,
    )
    table = torch.full((2, 996), -1, device=fgv.device, dtype=torch.int32)
    table[:, :2] = torch.tensor([[0, 1], [2, 3]], device=fgv.device, dtype=torch.int32)
    request = torch.arange(rows, device=fgv.device, dtype=torch.int32) % 2
    idx = torch.full((rows, 2052), -1, device=fgv.device, dtype=torch.int32)
    counts = [0, 1, 15, 16, 17, 128, 511, 512, 513, 2048, 2051]
    for r in range(rows):
        n = counts[r % len(counts)]
        idx[r, :n] = torch.arange(n, device=fgv.device)
        idx[r, -1] = n
    return q, k, v, idx, table, request, gate


def reference(inputs):
    q, k, v, idx, table, request, gate = [x.cpu() for x in inputs]
    out = torch.empty_like(q)
    for r in range(len(q)):
        n = max(0, min(2051, int(idx[r, -1])))
        tok = idx[r, :n].long()
        valid = (tok >= 0) & (tok < 996 * 1056)
        tok = tok[valid]
        pages = table[int(request[r]), tok // 1056].long()
        valid = (pages >= 0) & (pages < len(k))
        tok = tok[valid]
        pages = pages[valid]
        if len(tok):
            score = q[r].double() @ k[pages, tok % 1056, 0].double().T / 16
            att = (
                (torch.softmax(score, dim=-1) @ v[pages, tok % 1056, 0].double())
                .bfloat16()
                .float()
            )
        else:
            att = torch.zeros_like(q[r]).float()
        out[r] = (att * torch.sigmoid(gate[r].view(8, 256).float())).bfloat16()
    return out.to(fgv.device)


def invoke(inp, prefill, out):
    assert (
        "._metax.ops.qsa_sparse_paged_attention"
        in fgv.qsa_sparse_paged_attention.__module__
    )
    return fgv.qsa_sparse_paged_attention(
        *inp[:6], prefill, out=out, output_gate=inp[6]
    )


@pytest.mark.parametrize(
    "rows,prefill",
    [(0, True), (1, False), (8, False), (20, False), (64, False), (257, True)],
)
@pytest.mark.parametrize("fp32_gate", [False, True])
def test_metax_attention(rows, prefill, fp32_gate):
    inp = make_case(rows, fp32_gate)
    out = torch.empty_like(inp[0])
    actual = invoke(inp, prefill, out)
    expected = reference(inp)
    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.025)
    if not rows:
        return
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        invoke(inp, prefill, out)
    for phase in range(2):
        inp[0].mul_(0.99)
        inp[6].add_(0.02)
        inp[3][:, -1].sub_(1).clamp_(min=0)
        inp[3][:, :2051].masked_fill_(
            torch.arange(2051, device=fgv.device)[None, :] >= inp[3][:, -1, None], -1
        )
        out.fill_(1234)
        expected = reference(inp)
        g.replay()
        torch.cuda.synchronize()
        snapshot = out.clone()
        torch.testing.assert_close(snapshot, expected, atol=0.001, rtol=0.025)
        out.fill_(1234)
        invoke(inp, prefill, out)
        torch.testing.assert_close(snapshot, out, atol=0, rtol=0)
