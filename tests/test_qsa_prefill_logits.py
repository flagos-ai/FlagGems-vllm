# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-compatible unscaled QSA Prefill ABI and caller-owned workspace."""

import math

import pytest
import torch

import flaggems_vllm as fgv

pytestmark = [
    pytest.mark.qsa_prefill_logits,
    pytest.mark.skipif(
        fgv.vendor_name != "metax" or "C550" not in torch.cuda.get_device_name(),
        reason="C550 transfer validation",
    ),
]


def make_case(parts=(31, 19, 7), width=768, table_width=996, base=17):
    g = torch.Generator().manual_seed(404)
    rows = sum(parts)
    page = 264
    active = math.ceil(width / page)
    pages = active * len(parts)
    q = torch.randn(rows, 4, 128, generator=g, dtype=torch.bfloat16) * 0.1
    cache = torch.randn(pages, page, 1, 128, generator=g, dtype=torch.bfloat16) * 0.1
    table = torch.full((len(parts), table_width), -1, dtype=torch.int32)
    table[:, :active] = torch.arange(pages, dtype=torch.int32).view(len(parts), active)
    start = torch.tensor(
        [base] + [base + sum(parts[: i + 1]) for i in range(len(parts))],
        dtype=torch.int32,
    )
    vis = (torch.arange(rows, dtype=torch.int32) * 29) % (width + 1)
    tensors = [x.to(fgv.device).contiguous() for x in (q, cache, table, start, vis)]
    return tensors


def reference(inp, width, offset, count):
    q, k, pt, start, visible = [t.cpu() for t in inp]
    result = torch.full((count, width), 2345.0, dtype=torch.float32)
    base = int(start[0])
    for j in range(count):
        r = offset + j
        request = next(
            i
            for i in range(len(pt))
            if int(start[i]) - base <= r < int(start[i + 1]) - base
        )
        n = min(width, max(0, int(visible[r])))
        c = torch.arange(n)
        p = pt[request, c // k.shape[1]].long()
        valid = (p >= 0) & (p < len(k))
        score = torch.full((n,), -torch.inf, dtype=torch.float64)
        dots = q[r].double() @ k[p[valid], c[valid] % k.shape[1], 0].double().T
        score[valid] = torch.fmax(dots, torch.zeros_like(dots)).sum(0)
        result[j, :n] = score.float()
    return result.to(fgv.device)


def invoke(inp, workspace, width, offset, count):
    return fgv.qsa_prefill_logits(*inp, workspace, len(inp[0]), width, offset, count)


@pytest.mark.parametrize(
    "parts,offset,count,width",
    [
        ((31, 19, 7), 0, 57, 768),
        ((31, 19, 7), 7, 43, 768),
        ((0, 17, 0, 5), 3, 19, 273),
        ((17,), 0, 17, 31),
        ((31, 19, 7), 57, 0, 768),
    ],
)
@pytest.mark.qsa_prefill_logits
def test_workspace_chunks(parts, offset, count, width):
    inp = make_case(parts, width)
    workspace = torch.full((count * width + 64,), 2345.0, device=fgv.device)
    output = invoke(inp, workspace, width, offset, count)
    assert (
        output.shape == (count, width)
        and output.untyped_storage().data_ptr()
        == workspace.untyped_storage().data_ptr()
    )
    expected = reference(inp, width, offset, count)
    torch.testing.assert_close(output, expected, atol=5e-5, rtol=1e-4)
    assert bool((workspace[count * width :] == 2345).all())


def test_graph_changes_request_boundaries():
    inp = make_case()
    width = 768
    rows = len(inp[0])
    workspace = torch.full((rows * width + 64,), 2345.0, device=fgv.device)
    invoke(inp, workspace, width, 0, rows)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = invoke(inp, workspace, width, 0, rows)
    for bounds in ([100, 105, 152, 157], [23, 42, 48, 80]):
        inp[0].neg_()
        inp[1].mul_(0.5)
        inp[3].copy_(torch.tensor(bounds, device=fgv.device, dtype=torch.int32))
        inp[4].add_(1).clamp_(max=width)
        expected = reference(inp, width, 0, rows)
        workspace.fill_(2345)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected, atol=5e-5, rtol=1e-4)
        snapshot = out.clone()
        workspace.fill_(2345)
        eager = invoke(inp, workspace, width, 0, rows)
        torch.testing.assert_close(snapshot, eager, atol=0, rtol=0)
        assert bool((workspace[rows * width :] == 2345).all())


def test_hidden_padding_and_invalid_workspace():
    inp = make_case()
    inp[2][:, 3:] = 123456
    ws = torch.full((57 * 768,), 2345.0, device=fgv.device)
    out = invoke(inp, ws, 768, 0, 57)
    ref = reference(inp, 768, 0, 57)
    torch.testing.assert_close(out, ref, atol=5e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="workspace"):
        invoke(inp, ws[:3], 768, 0, 57)
    with pytest.raises(ValueError, match="bounds"):
        invoke(inp, ws, 768, 20, 57)


@pytest.mark.qsa_prefill_logits
def test_workspace_alias_rejected_before_writes():
    inp = make_case()
    workspace = inp[0].view(torch.float32).view(-1)
    before = inp[0].clone()
    with pytest.raises(ValueError, match="alias"):
        invoke(inp, workspace, 31, 0, 57)
    torch.testing.assert_close(inp[0], before, atol=0, rtol=0)
