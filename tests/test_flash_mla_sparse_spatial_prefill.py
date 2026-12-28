# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_vllm

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="MetaX C550 required",
)


def _device():
    device = flaggems_vllm.device
    if "c550" not in torch.cuda.get_device_name(device).lower():
        pytest.skip("MetaX C550 required")
    return device


def _inputs(width):
    device = _device()
    rng = torch.Generator(device).manual_seed(933)
    q = torch.randn((7, 8, 576), device=device, dtype=torch.bfloat16, generator=rng)
    cache = torch.randn((20, 64, 1, 576), device=device, dtype=q.dtype, generator=rng)
    table = torch.randint(
        0, 20, (2, width // 64 + 1), device=device, dtype=torch.int32, generator=rng
    )
    table[0, 1] = -1
    table[1, 4] = 20
    requests = torch.tensor([1, 0, -1], device=device, dtype=torch.int32)
    queries = torch.tensor(
        [[5, 3, -1, 1], [2, 0, 4, -1], [6, -1, -1, -1]],
        device=device,
        dtype=torch.int32,
    )
    indices = torch.randint(
        0, width, (7, 2048), device=device, dtype=torch.int32, generator=rng
    )
    indices[0].fill_(-1)
    indices[0, :10] = torch.tensor(
        [7, 7, -1, 66, 102, width, width + 64, 9, 10, 11],
        device=device,
    )
    q[1].zero_()
    indices[1].fill_(-1)
    indices[1, :127] = 32
    indices[1, 127] = 128
    indices[1, 128] = 255
    indices[2].fill_(-1)
    indices[3, 64:96] = -1
    # The compact QK path also skips sorting when all 128 positions are selected.
    indices[4].fill_(-1)
    indices[4, :128] = torch.arange(128, 256, device=device, dtype=torch.int32)
    indices[5, :12] = 256
    return q, cache, table, requests, queries, indices


def _reference(q, kv, table, requests, queries, indices, width, sink):
    q, kv = q.cpu().float(), kv.cpu().view(-1, 576).float()
    table, requests = table.cpu(), requests.cpu()
    queries, indices = queries.cpu(), indices.cpu()
    sink = None if sink is None else sink.cpu()
    output = torch.zeros(q.shape[0], 8, 512)
    maximum = torch.full(q.shape[:2], -torch.inf)
    lse = torch.full(q.shape[:2], torch.inf)
    for request, group in zip(requests.tolist(), queries.tolist()):
        if not 0 <= request < len(table):
            continue
        for row in group:
            if row < 0:
                continue
            tokens = indices[row].long()
            within_table = (tokens >= 0) & (tokens < 64 * table.shape[1])
            ordinal = torch.arange(tokens.numel())
            tokens = tokens[
                within_table & (ordinal < within_table.sum()) & (tokens < width)
            ]
            page = table[request, tokens // 64].long()
            physical = page * 64 + tokens % 64
            valid = (physical >= 0) & (physical < len(kv))
            keys = kv[physical[valid]]
            if not keys.numel():
                continue
            logits = q[row] @ keys.T / 16.0
            maximum[row] = logits.amax(dim=1)
            lse[row] = logits.logsumexp(dim=1)
            divisor = lse[row] if sink is None else torch.logaddexp(lse[row], sink)
            output[row] = (logits - divisor[:, None]).exp() @ keys[:, :512]
    return output.to(torch.bfloat16), maximum, lse


def _check(actual, expected):
    output, maximum, lse = (t.cpu() for t in actual)
    torch.testing.assert_close(output, expected[0], atol=0.015, rtol=0.01)
    torch.testing.assert_close(maximum, expected[1], atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(lse, expected[2], atol=1e-4, rtol=1e-5)


@pytest.mark.flash_mla_sparse_spatial_prefill
@pytest.mark.parametrize(
    "width,sink_on", [(2560, False), (3072, True), (3584, False), (4096, True)]
)
def test_flash_mla_sparse_spatial_prefill(width, sink_on):
    args = _inputs(width)
    q, kv, table, requests, queries, indices = args
    sink = None
    if sink_on:
        sink = torch.tensor(
            [-torch.inf, 0.0, 2.0, torch.inf, 100.0, -100.0, 3.0, -3.0],
            dtype=torch.float32,
            device=q.device,
        )
    else:
        args = (q, kv.squeeze(2), table, requests, queries, indices)
    op = flaggems_vllm.flash_mla_sparse_spatial_prefill
    expected = _reference(*args, width, sink)
    _check(op(*args, 0.0625, sink, context_bound=width), expected)

    # An output view lets the caller leave its preceding decode rows untouched.
    output = torch.full((9, 8, 512), 4, dtype=q.dtype, device=q.device)
    maximum = torch.full((9, 8), 4, dtype=torch.float32, device=q.device)
    lse = torch.full_like(maximum, 4)
    out = (output[2:], maximum[2:], lse[2:])
    workspace = (
        torch.empty((width // 32,), dtype=torch.int32, device=q.device),
        torch.empty((4 * width,), dtype=torch.int32, device=q.device),
        torch.empty((32 * width,), dtype=torch.float32, device=q.device),
    )

    def run():
        return op(
            *args, 0.0625, sink, context_bound=width, out=out, workspace=workspace
        )

    actual = run()
    _check(actual, expected)
    assert all(a is b for a, b in zip(actual, out))
    if width == 4096:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run()
        q.neg_()
        table.copy_(table.roll(1, dims=1))
        requests[2] = 0
        queries[0, 1] = 4
        queries[1, 2] = 3
        indices[2, :171] = 131
        indices[1, :129] = -1
        sink[0] = 4
        graph.replay()
        _check(actual, _reference(*args, width, sink))
    for tensor in (output, maximum, lse):
        torch.testing.assert_close(tensor[:2], torch.full_like(tensor[:2], 4))


@pytest.mark.flash_mla_sparse_spatial_prefill
@pytest.mark.parametrize("hits", [127, 1023])
def test_flash_mla_sparse_spatial_prefill_multiplicity(hits):
    device = _device()
    width = 2560
    q = torch.zeros((1, 8, 576), dtype=torch.bfloat16, device=device)
    kv = torch.zeros((2, 64, 576), dtype=q.dtype, device=device)
    # Token 0 anchors the softmax at zero. The two repeated tokens have
    # equal logits but opposite values, so BF16 weight rounding is visible.
    q[:, :, 512] = 1
    kv[0, 1, 512] = -9.25
    kv[1, 0, 512] = -9.25
    kv[0, 1, :512] = 4
    kv[1, 0, :512] = -4
    table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    requests = torch.tensor([0], dtype=torch.int32, device=device)
    queries = torch.tensor([[0, -1, -1, -1]], dtype=torch.int32, device=device)
    indices = torch.full((1, 2048), -1, dtype=torch.int32, device=device)
    indices[0, 0] = 0
    indices[0, 1 : hits + 1] = 1
    indices[0, hits + 1 : 2 * hits + 2] = 64

    args = q, kv, table, requests, queries, indices
    actual = flaggems_vllm.flash_mla_sparse_spatial_prefill(
        *args, 0.0625, context_bound=width
    )
    _check(actual, _reference(*args, width, None))


@pytest.mark.flash_mla_sparse_spatial_prefill
def test_flash_mla_sparse_spatial_prefill_empty_and_invalid():
    q, cache, table, requests, queries, indices = _inputs(4096)
    args = q, cache, table, requests, queries, indices
    op = flaggems_vllm.flash_mla_sparse_spatial_prefill
    empty = op(
        q[:0],
        cache,
        table,
        requests[:0],
        queries[:0],
        indices[:0],
        0.0625,
        context_bound=4096,
    )
    assert tuple(t.shape for t in empty) == ((0, 8, 512), (0, 8), (0, 8))
    with pytest.raises(ValueError, match="context"):
        op(*args, 0.0625, context_bound=4608)
    with pytest.raises(ValueError, match="scale"):
        op(*args, torch.tensor(0.0625, device=q.device), context_bound=4096)
    with pytest.raises(ValueError, match="dtypes"):
        op(
            q,
            cache,
            table,
            requests.long(),
            queries,
            indices,
            0.0625,
            context_bound=4096,
        )
    with pytest.raises(ValueError, match="workspace"):
        scratch = (indices[0], requests, torch.empty(2, device=q.device))
        op(*args, 0.0625, context_bound=4096, workspace=scratch)

    with pytest.raises(ValueError, match="overlap"):
        output = torch.empty((7, 8, 512), dtype=q.dtype, device=q.device)
        stats = torch.empty((7, 8), dtype=torch.float32, device=q.device)
        op(*args, 0.0625, context_bound=4096, out=(output, stats, stats))
