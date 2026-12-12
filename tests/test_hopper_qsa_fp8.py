# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import flaggems_vllm.ops as generic
import pytest
import torch
from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.qsa_sparse_paged_attention import (
    qsa_sparse_paged_attention,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires Hopper",
)


def _reference(q, k, v, packed, table, requests, gate, row, k_scale, v_scale):
    req = int(requests[row])
    if not 0 <= req < table.shape[0]:
        return torch.zeros_like(q[row], dtype=torch.float32)
    page_size = k.shape[1]
    count = max(0, min(int(packed[row, -1]), packed.shape[1] - 1))
    columns = packed[row, :count].long()
    columns = columns[(0 <= columns) & (columns < table.shape[1] * page_size)]
    pages = table[req, columns // page_size].long()
    live = (0 <= pages) & (pages < k.shape[0])
    if not live.any():
        return torch.zeros_like(q[row], dtype=torch.float32)
    pages, tokens = pages[live], columns[live] % page_size
    keys = k.float()[pages, tokens].repeat_interleave(8, dim=1)
    values = v.float()[pages, tokens].repeat_interleave(8, dim=1)
    scores = torch.einsum("hd,thd->ht", q[row].float(), keys) * (k_scale / 16)
    result = torch.einsum("ht,thd->hd", scores.softmax(-1), values) * v_scale
    return result.bfloat16().float() * gate[row].float().sigmoid()


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.parametrize(
    "prefill,rows,kv_heads", [(True, 17, 1), (False, 40, 1), (False, 64, 2)]
)
def test_hopper_fp8_paged_attention_graph(monkeypatch, prefill, rows, kv_heads):
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops import _qsa_fp8_prefix

    def fallback(*args, **kwargs):
        pytest.fail("eligible FP8 inputs must use the Hopper implementation")

    monkeypatch.setattr(generic, "qsa_sparse_paged_attention", fallback)

    # Exercise the dense and split-K kernels regardless of backend tuning.
    def split_policy(config):
        return 1 if config["use_prefill_config"] else 4

    monkeypatch.setattr(
        runtime, "get_heuristic_config", lambda op: {"NUM_SPLITS": split_policy}
    )
    flags = []
    qualify = _qsa_fp8_prefix.qualify

    def record_flags(*args):
        result = qualify(*args)
        flags.append(result)
        return result

    monkeypatch.setattr(_qsa_fp8_prefix, "qualify", record_flags)
    gen = torch.Generator(device="cuda").manual_seed(671)
    width, page_size = 139, 32
    pages_per_request = 5
    heads = kv_heads * 8

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda")

    q = rand(rows, heads, 256).bfloat16()
    k = rand(2 * pages_per_request, page_size, kv_heads, 256).to(torch.float8_e4m3fn)
    v = rand(*k.shape).to(torch.float8_e4m3fn)
    gate = rand(*q.shape)
    table = torch.randperm(
        2 * pages_per_request, generator=gen, device="cuda", dtype=torch.int32
    ).view(2, pages_per_request)
    requests = torch.arange(rows, device="cuda", dtype=torch.int32)
    if prefill:
        requests.div_(8, rounding_mode="floor").remainder_(2)
    else:
        requests.remainder_(2)
    packed = torch.empty((rows, width + 1), device="cuda", dtype=torch.int32)
    packed[:, :width] = torch.arange(width, device="cuda", dtype=torch.int32)
    if prefill:
        packed[:, -1] = 96 + torch.arange(rows, device="cuda", dtype=torch.int32) % 8
    else:
        packed[:, -1] = width
    out = torch.empty((rows, heads, 272), device="cuda", dtype=torch.bfloat16)[
        ..., :256
    ]
    k_scale, v_scale = 0.75, 1.25

    def call():
        return qsa_sparse_paged_attention(
            q,
            k,
            v,
            packed,
            table,
            requests,
            prefill,
            out,
            k_scale,
            v_scale,
            output_gate=gate,
        )

    assert call() is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()

    for frame in range(3):
        if frame == 1:
            # Break canonical prefix order, with a repeated token and a masked
            # tile followed by valid tokens later in the same row.
            packed[0, :32] = -1
            packed[1, 2] = 1
            packed[-1, -1] = 0
        if frame == 2:
            # Both logical-page lookup and the translated physical page are
            # checked before their addresses can contribute a cache read.
            packed[0, 33] = 2**31 - 1
            table[0, 2] = k.shape[0]
            requests[-1] = -1
        q.mul_(0.875)
        v.copy_(rand(*k.shape).to(v.dtype))
        gate.mul_(0.875)
        out.fill_(float("nan"))
        graph.replay()
        if prefill:
            # The same captured flags are written again as the selected set changes.
            expected_flags = [1, 1, 0] if frame == 0 else [0, 1, 0]
            assert flags[-1].tolist() == expected_flags
        for row in {0, 1, rows // 2, rows - 1}:
            expected = _reference(
                q, k, v, packed, table, requests, gate, row, k_scale, v_scale
            )
            torch.testing.assert_close(
                out[row].float(), expected, rtol=0.025, atol=0.003
            )
