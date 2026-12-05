# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import pytest
import torch

import flaggems_vllm as ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires Hopper",
)


@pytest.mark.parametrize(
    "rows,heads,kv_heads,width", [(3, 8, 1, 193), (64, 16, 2, 131), (513, 12, 1, 129)]
)
def test_hopper_paged_attention_graph(rows, heads, kv_heads, width):
    gen = torch.Generator().manual_seed(875)

    def bf(*shape):
        return torch.randn(shape, generator=gen).bfloat16().cuda()

    page = 16
    n_pages = (width + page - 1) // page
    q = bf(rows, heads, 256)
    k = bf(2 * n_pages, page, kv_heads, 256)
    v = bf(*k.shape)
    gate = bf(rows, heads, 256)
    table = (
        torch.randperm(2 * n_pages, generator=gen, dtype=torch.int32).view(2, -1).cuda()
    )
    requests = torch.arange(rows, device="cuda", dtype=torch.int32) % 2
    indices = torch.arange(width, device="cuda", dtype=torch.int32).repeat(rows, 1)
    indices[:, 1] = -1
    count = torch.full((rows, 1), width, device="cuda", dtype=torch.int32)
    packed = torch.cat([indices, count], dim=1)
    out = torch.empty_like(q)

    def call():
        return ops.qsa_sparse_paged_attention(
            q, k, v, packed, table, requests, rows > 64, out, output_gate=gate
        )

    assert call() is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for frame in range(2):
        # Empty row, invalid request, repeated selected tokens and an odd tail.
        packed[0, :width].fill_(-1)
        packed[0, -1] = 0
        packed[1, 2] = frame + 3
        requests[-1] = -1 if frame else 1
        q.mul_(0.875)
        out.fill_(float("nan"))
        graph.replay()
        for row in {0, 1, rows - 1}:
            req = int(requests[row])
            tokens = packed[row, :width]
            ids = tokens[(tokens >= 0) & (tokens < width)]
            if req < 0 or not len(ids):
                assert torch.count_nonzero(out[row]) == 0
                continue
            phys = table[req, ids.long() // page].long()
            ki = (
                k[phys, ids.long() % page]
                .repeat_interleave(heads // kv_heads, dim=1)
                .float()
            )
            va = (
                v[phys, ids.long() % page]
                .repeat_interleave(heads // kv_heads, dim=1)
                .float()
            )
            logits = torch.einsum("hd,thd->ht", q[row].float(), ki) / 16
            expected = (
                torch.einsum("ht,thd->hd", logits.softmax(-1), va).bfloat16().float()
                * gate[row].float().sigmoid()
            )
            torch.testing.assert_close(
                out[row].float(), expected, rtol=0.025, atol=0.006
            )
