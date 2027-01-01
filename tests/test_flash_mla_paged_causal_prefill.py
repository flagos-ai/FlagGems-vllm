# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import math
from inspect import getmodule

import pytest
import torch

import flaggems_vllm

pytestmark = pytest.mark.skipif(
    (
        flaggems_vllm.vendor_name not in ("metax", "nvidia")
        and flaggems_vllm.vendor_name != "enflame"
    )
    or not torch.cuda.is_available(),
    reason="requires MetaX or NVIDIA CUDA",
)


@pytest.fixture
def prefill():
    op = flaggems_vllm.flash_mla_paged_causal_prefill
    if flaggems_vllm.vendor_name == "metax":
        return op
    if flaggems_vllm.vendor_name == "enflame":
        return op
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 dot requires SM80 or newer")
    # NVIDIA exercises the same validation, launch and kernel as MetaX.
    # Keep the vendor restriction on the public entry point independently tested.
    return getmodule(op)._paged_causal_prefill


@pytest.mark.flash_mla_paged_causal_prefill
@pytest.mark.skipif(flaggems_vllm.vendor_name != "nvidia", reason="NVIDIA API guard")
def test_flash_mla_paged_causal_prefill_public_guard():
    args = tuple(_copy_to_device(t) for t in _fixture(False))
    with pytest.raises(NotImplementedError, match="MetaX"):
        flaggems_vllm.flash_mla_paged_causal_prefill(
            *args, 1 / math.sqrt(576), max_context_len=193
        )


def _reference(q, kv, table, query_requests, ends, scale, sink):
    """Compute per-query attention independently in FP64 on CPU."""
    keys = kv.reshape(-1, 64, 576).double()
    output = torch.zeros((q.shape[0], 8, 512), dtype=torch.float64)
    logits_max = torch.full(q.shape[:2], float("-inf"), dtype=torch.float64)
    logits_lse = torch.full_like(logits_max, float("inf"))
    for query, request in enumerate(query_requests):
        positions = torch.arange(int(ends[query]), dtype=torch.long)
        physical = table[request, positions // 64].long()
        valid = (physical >= 0) & (physical < keys.shape[0])
        if not valid.any():
            continue
        selected = keys[physical[valid], positions[valid] % 64]
        logits = (q[query].double() @ selected.T) * scale
        logits_max[query] = logits.amax(dim=-1)
        logits_lse[query] = logits.logsumexp(dim=-1)
        if sink is not None:
            logits = torch.cat((logits, sink.double()[:, None]), dim=-1)
        weights = torch.softmax(logits, dim=-1)[:, : selected.shape[0]]
        if sink is not None:
            weights[sink == float("inf")] = 0
        output[query] = weights @ selected[:, :512]
    return output, logits_max, logits_lse


def _copy_to_device(tensor):
    # A fresh destination ensures the required strides for rank-4 KV tensors.
    return torch.empty(
        tensor.shape, dtype=tensor.dtype, device=flaggems_vllm.device
    ).copy_(tensor)


def _check(actual, expected):
    for result, reference, atol in zip(actual, expected, (0.003, 0.0003, 0.0003)):
        torch.testing.assert_close(
            result.cpu().double(), reference, atol=atol, rtol=0.006
        )


def _fixture(flat_cache):
    generator = torch.Generator().manual_seed(123)
    q = (torch.randn((8, 8, 576), generator=generator) * 0.5).bfloat16()
    kv = (torch.randn((5, 64, 1, 576), generator=generator) * 0.5).bfloat16()
    if flat_cache:
        kv = kv.view(-1, 1, 576)
    index = torch.int32
    # Includes a repeated physical block, an out-of-range block, and holes
    # before subsequent valid entries. Packs are deliberately reordered.
    table = torch.tensor([[4, -1, 1, 0], [3, 3, 0, 5], [-1, 0, 1, 2]], dtype=index)
    requests = torch.tensor([1, 0, 2, 0], dtype=index)
    queries = torch.tensor(
        [[5, 6, -1, -1], [4, -1, -1, -1], [7, -1, -1, -1], [0, 1, 2, 3]],
        dtype=index,
    )
    end = torch.tensor([0, 1, 63, 65, 129, 41, 193, 33], dtype=index)
    return q, kv, table, requests, queries, end


@pytest.mark.flash_mla_paged_causal_prefill
@pytest.mark.parametrize("flat_cache", (False, True))
@pytest.mark.parametrize("with_sink", (False, True))
def test_flash_mla_paged_causal_prefill(prefill, flat_cache, with_sink):
    inputs = _fixture(flat_cache)
    q, kv, table, _, _, end = inputs
    sink = None
    if with_sink:
        sink = torch.tensor([float("-inf"), -2, -1, 0, 1, 3, 100, float("inf")])
    device_sink = _copy_to_device(sink) if sink is not None else None
    device_inputs = tuple(_copy_to_device(tensor) for tensor in inputs)

    actual = prefill(
        *device_inputs, 1 / math.sqrt(576), max_context_len=193, attn_sink=device_sink
    )
    expected = _reference(
        q, kv, table, [0, 0, 0, 0, 0, 1, 1, 2], end, 1 / math.sqrt(576), sink
    )
    _check(actual, expected)


@pytest.mark.flash_mla_paged_causal_prefill
def test_flash_mla_paged_causal_prefill_context_limit(prefill):
    generator = torch.Generator().manual_seed(10)
    q = (torch.randn((2, 8, 576), generator=generator) * 0.5).bfloat16()
    kv = (torch.randn((32, 64, 1, 576), generator=generator) * 0.5).bfloat16()
    table = torch.arange(31, -1, -1, dtype=torch.int32).unsqueeze(0)
    requests = torch.tensor([0], dtype=torch.int32)
    queries = torch.tensor([[0, 1, -1, -1]], dtype=torch.int32)
    end = torch.tensor([2047, 2048], dtype=torch.int32)
    scale = 1 / math.sqrt(576)
    args = tuple(_copy_to_device(t) for t in (q, kv, table, requests, queries, end))
    actual = prefill(*args, scale, max_context_len=2048)
    _check(actual, _reference(q, kv, table, [0, 0], end, scale, None))


@pytest.mark.flash_mla_paged_causal_prefill
def test_flash_mla_paged_causal_prefill_empty_and_invalid_metadata(prefill):
    args = tuple(_copy_to_device(t) for t in _fixture(False))
    q, kv, table, requests, queries, end = args
    scale = 1 / math.sqrt(576)
    with pytest.raises(ValueError, match="max_context_len"):
        prefill(*args, scale, max_context_len=2049)
    for invalid_scale in (
        torch.tensor(scale, device=q.device),
        float("nan"),
        float("inf"),
        10**400,
        1e-100,
        0,
    ):
        with pytest.raises(ValueError, match="sm_scale"):
            prefill(*args, invalid_scale, max_context_len=193)
    with pytest.raises(ValueError, match="pack_requests"):
        prefill(
            q,
            kv,
            table,
            requests.to(torch.int64),
            queries,
            end,
            scale,
            max_context_len=193,
        )
    with pytest.raises(ValueError, match="cover"):
        prefill(
            q, kv, table, requests[:1], queries[:1], end, scale, max_context_len=193
        )

    out = prefill(
        q[:0],
        kv,
        table[:0],
        requests[:0],
        queries[:0],
        end[:0],
        scale,
        max_context_len=0,
    )
    assert tuple(t.shape for t in out) == ((0, 8, 512), (0, 8), (0, 8))

    aliased_stat = torch.empty((q.shape[0], 8), dtype=torch.float32, device=q.device)
    out = (
        torch.empty((q.shape[0], 8, 512), dtype=torch.bfloat16, device=q.device),
        aliased_stat,
        aliased_stat,
    )
    with pytest.raises(ValueError, match="overlap"):
        prefill(*args, scale, max_context_len=193, out=out)


@pytest.mark.flash_mla_paged_causal_prefill
def test_flash_mla_paged_causal_prefill_graph_replay(prefill):
    inputs = _fixture(False)
    q, kv, table, _, _, end = inputs
    args = tuple(_copy_to_device(t) for t in inputs)
    scale = 1 / math.sqrt(576)
    out = prefill(*args, scale, max_context_len=193)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        returned = prefill(*args, scale, max_context_len=193, out=out)
    assert returned is out
    end[1] = 17
    args[-1].copy_(end)
    graph.replay()
    _check(out, _reference(q, kv, table, [0, 0, 0, 0, 0, 1, 1, 2], end, scale, None))
