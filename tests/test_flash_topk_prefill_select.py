# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

from importlib import import_module

import pytest
import torch

import flaggems_vllm as gems

TOP_K = 2048
pytestmark = [
    pytest.mark.flash_topk_prefill_select,
    pytest.mark.skipif(
        gems.vendor_name != "nvidia"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0),
        reason="requires NVIDIA SM90",
    ),
]


def _reference(scores, lengths, top_k=TOP_K):
    keys = scores.double()
    keys = torch.where(keys == torch.inf, torch.finfo(keys.dtype).max, keys)
    keys = torch.where(torch.isnan(keys), torch.inf, keys)
    cols = torch.arange(keys.shape[1], device=keys.device)
    lengths = lengths.clamp(0, keys.shape[1])
    keys = keys.masked_fill(cols >= lengths[:, None], -torch.inf)
    ranked = keys.argsort(dim=-1, descending=True, stable=True)
    k = min(scores.shape[1], top_k)
    indices = ranked[:, :k].sort(dim=-1).values.to(torch.int32)
    out = torch.full(
        (scores.shape[0], top_k), -1, device=scores.device, dtype=torch.int32
    )
    out[:, :k] = torch.where(cols[:k] < lengths[:, None], indices, -1)
    return out


def _make_case(rows, width):
    generator = torch.Generator(device="cuda").manual_seed(rows + width)
    backing = torch.randn((rows, width + 6), device="cuda", generator=generator)
    scores = backing[:, 1 : width + 1]
    lengths = torch.tensor(
        [width, width - 7, 2051, 2048, 9, 0, -1, width + 4],
        dtype=torch.int32,
        device=scores.device,
    ).repeat((rows + 7) // 8)[:rows]
    storage = torch.full((rows + 2, TOP_K + 6), -721, dtype=torch.int32, device="cuda")
    out = storage[1:-1, 1 : TOP_K + 1]
    scratch = tuple(
        torch.empty(shape, dtype=dtype, device=scores.device)
        for shape, dtype in gems.flash_topk_prefill_selector_workspace_specs(
            rows, width
        )
    )
    return scores, lengths, out, storage, scratch


@pytest.mark.parametrize(
    "rows,width",
    [
        (0, 4096),
        (3, 0),
        (8, 2047),
        (8, 2051),
        (8, 4096),
        (13, 4097),
        (8, 8192),
        (32, 16384),
        (17, 16385),
        (17, 32769),
        (9, 65536),
    ],
)
def test_flash_topk_prefill_select(rows, width):
    scores, lengths, out, storage, scratch = _make_case(rows, width)
    assert (
        gems.flash_topk_prefill_select(scores, lengths, out, workspace=scratch) is out
    )
    assert torch.equal(out, _reference(scores, lengths))
    assert bool((storage[[0, -1]] == -721).all())
    assert bool((storage[1:-1, 0] == -721).all())
    assert bool((storage[1:-1, TOP_K + 1 :] == -721).all())


@pytest.mark.parametrize("width", [4096, 16384, 65536])
def test_flash_topk_prefill_select_graph(width):
    scores, lengths, out, _, scratch = _make_case(8, width)
    scores[0, : TOP_K + 3] = torch.inf
    scores[0, TOP_K : TOP_K + 3] = torch.nan
    scores[1].fill_(-torch.inf)
    scores[2].fill_(0.0)
    scores[2, ::2] = -0.0

    def select():
        return gems.flash_topk_prefill_select(scores, lengths, out, workspace=scratch)

    select()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select()
    for shift in (0, 131, 17):
        scores.copy_(scores.roll(shift, dims=-1))
        lengths.copy_(lengths.roll(1, dims=0))
        gold = _reference(scores, lengths)
        for _ in range(3):
            out.fill_(-917)
            graph.replay()
            assert torch.equal(out, gold)


def test_flash_topk_prefill_select_without_cuda_compiler(monkeypatch):
    backend = import_module(
        "flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_topk_prefill_select"
    )
    monkeypatch.setattr(backend, "load_compact_selector", lambda: None)
    scores, lengths, out, _, scratch = _make_case(8, 4097)
    gems.flash_topk_prefill_select(scores, lengths, out, workspace=scratch)
    assert torch.equal(out, _reference(scores, lengths))


def test_flash_topk_prefill_select_rejects_invalid_output():
    scores, lengths, out, _, scratch = _make_case(8, 4096)
    with pytest.raises(ValueError, match="out must be INT32"):
        gems.flash_topk_prefill_select(scores, lengths, out[:, : TOP_K - 1])
    shared = torch.empty((8, TOP_K), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="cannot alias"):
        gems.flash_topk_prefill_select(scores, shared.view(-1)[:8], shared)
    with pytest.raises(ValueError, match="invalid .* workspace"):
        gems.flash_topk_prefill_select(scores, lengths, out, workspace=(scratch,))
