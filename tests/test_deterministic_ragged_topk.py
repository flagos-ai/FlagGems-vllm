# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The actual QSA selector contract, including natural-order short rows."""

import math

import pytest
import torch

import flaggems_vllm as fgv

pytestmark = [
    pytest.mark.deterministic_ragged_topk,
    pytest.mark.skipif(
        fgv.vendor_name != "metax" or "C550" not in torch.cuda.get_device_name(),
        reason="MetaX QSA TLE transfer",
    ),
]


def reference(x, lengths, k):
    x = x.cpu()
    lengths = lengths.cpu()
    out = torch.full((len(x), k), -1, dtype=torch.int32)
    for r in range(len(x)):
        n = max(0, min(len(x[r]), int(lengths[r])))
        if n <= k:
            out[r, :n] = torch.arange(n, dtype=torch.int32)
            continue
        values = x[r, :n].tolist()
        order = sorted(
            range(n),
            key=lambda j: (
                not math.isnan(values[j]),
                -values[j] if not math.isnan(values[j]) else 0,
                j,
            ),
        )
        out[r] = torch.tensor(order[:k], dtype=torch.int32)
    return out.to(fgv.device)


@pytest.mark.parametrize(
    "rows,columns,k",
    [(8, 31, 4), (20, 7680, 512), (257, 7680, 512), (8, 65536, 512), (20, 262944, 512)],
)
@pytest.mark.deterministic_ragged_topk
def test_deterministic_selector(rows, columns, k):
    torch.manual_seed(187)
    x = torch.randn(rows, columns, device=fgv.device)
    x[:, 3:8] = 0.0
    x[:, 7] = -0.0
    x[:, 9] = torch.inf
    x[:, 10] = -torch.inf
    x[:, 11] = torch.nan
    lengths = torch.tensor(
        ([0, 1, k - 1, k, k + 1, columns, columns + 1, -1] * math.ceil(rows / 8))[
            :rows
        ],
        device=fgv.device,
        dtype=torch.int32,
    )
    out = torch.full((rows, k), -1234, device=fgv.device, dtype=torch.int32)
    assert fgv.supports_deterministic_ragged_topk(x, lengths, out, k)
    fgv.deterministic_ragged_topk(x, lengths, out, k)
    torch.testing.assert_close(out, reference(x, lengths, k), atol=0, rtol=0)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fgv.deterministic_ragged_topk(x, lengths, out, k)
    for phase in range(2):
        x.neg_()
        lengths.add_(7).clamp_(max=columns)
        out.fill_(-1234)
        expected = reference(x, lengths, k)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.supports_deterministic_ragged_topk
def test_selector_rejects_before_writes():
    x = torch.zeros(1, 8, device=fgv.device)
    length = torch.tensor([8], device=fgv.device, dtype=torch.int32)
    out = torch.full((1, 4), -44, dtype=torch.int32, device=fgv.device)
    with pytest.raises(ValueError):
        fgv.deterministic_ragged_topk(x, length, out, 0)
    assert bool((out == -44).all())


@pytest.mark.deterministic_ragged_topk
def test_no_tle_uses_portable_path(monkeypatch):
    import importlib

    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.ops.deterministic_ragged_topk"
    )
    monkeypatch.setattr(backend, "has_triton_tle_attrs", lambda *_: False)
    x = torch.randn(2, 31, device=fgv.device)
    length = torch.tensor([31, 3], device=fgv.device, dtype=torch.int32)
    out = torch.empty(2, 4, device=fgv.device, dtype=torch.int32)
    fgv.deterministic_ragged_topk(x, length, out, 4)
    torch.testing.assert_close(out, reference(x, length, 4), atol=0, rtol=0)


@pytest.mark.deterministic_ragged_topk
def test_execution_error_propagates_without_retry(monkeypatch):
    import importlib

    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.ops.deterministic_ragged_topk"
    )
    if not backend.has_triton_tle_attrs(("gpu.alloc", "gpu.copy", "gpu.local_ptr")):
        pytest.skip("requires TLE execution path")
    tle = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.ops._deterministic_ragged_topk_tle"
    )

    def fail(*args):
        args[2].fill_(99)
        raise RuntimeError("kernel execution failed")

    monkeypatch.setattr(tle, "radix_ragged_topk", fail)
    x = torch.zeros(1, 31, device=fgv.device)
    length = torch.tensor([31], device=fgv.device, dtype=torch.int32)
    out = torch.empty(1, 4, device=fgv.device, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="execution failed"):
        fgv.deterministic_ragged_topk(x, length, out, 4)
    assert bool((out == 99).all())


@pytest.mark.deterministic_ragged_topk
@pytest.mark.parametrize("rows,columns", [(2, 8192), (20, 262944)])
@pytest.mark.parametrize("value", [0.0, float("nan")])
def test_all_ties_keep_ascending_ids(rows, columns, value):
    x = torch.full((rows, columns), value, device=fgv.device, dtype=torch.float32)
    length = torch.full((rows,), columns, device=fgv.device, dtype=torch.int32)
    out = torch.full((rows, 512), -1234, device=fgv.device, dtype=torch.int32)
    fgv.deterministic_ragged_topk(x, length, out, 512)
    expected = torch.arange(512, device=fgv.device, dtype=torch.int32).expand(rows, -1)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
