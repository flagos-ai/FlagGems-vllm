# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BAAI. All rights reserved.
# Adapted from vllm-plugin-FL quant_lightning_indexer.py.
"""Independent FP64 oracle for the paged Ascend C4 indexer."""

import pytest
import torch

import flaggems_vllm

pytestmark = [
    pytest.mark.quant_lightning_indexer,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name not in ("ascend", "enflame"),
        reason="Requires Ascend",
    ),
]

_DEVICE = "npu"
_SYNC_MOD = getattr(torch, "npu", None)
_GRAPH_CLS = getattr(_SYNC_MOD, "NPUGraph", None)
if flaggems_vllm.vendor_name == "enflame":
    _DEVICE = "gcu"
    _SYNC_MOD = torch.gcu
    _GRAPH_CLS = torch.gcu.GCUGraph


def implementation():
    import importlib

    if flaggems_vllm.vendor_name == "enflame":
        return importlib.import_module(
            "flaggems_vllm.runtime.backend._enflame.ops.quant_lightning_indexer"
        )
    return importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.quant_lightning_indexer"
    )


def oracle(args):
    q, key, w, bt, req, pos, lengths, topk, qs, ks = args
    q, w, bt, req, pos, lengths = [x.cpu() for x in (q, w, bt, req, pos, lengths)]
    qs = qs.cpu().reshape(q.shape[0], q.shape[1]) if qs is not None else None
    t, h, d = q.shape
    cap = bt.shape[1] * key.shape[1]
    result = torch.full((t, cap), -torch.inf, dtype=torch.float64)
    key_pages, scale_pages = {}, {}
    for row in range(t):
        r = int(req[row])
        if not 0 <= r < min(bt.shape[0], lengths.numel()) or pos[row] < 0:
            continue
        limit = min((int(pos[row]) + 1) // 4, int(lengths[r]), cap)
        qq = q[row].double()
        if qs is not None:
            qq = qq * qs[row].reshape(h, 1).double()
        for j in range(max(limit, 0)):
            page = int(bt[r, j // key.shape[1]])
            if not 0 <= page < key.shape[0] or (ks is not None and page >= ks.shape[0]):
                continue
            if page not in key_pages:
                key_pages[page] = key[page].cpu().double()
                if ks is not None:
                    scale_pages[page] = ks[page].cpu().double()
            kk = key_pages[page][j % key.shape[1]]
            if ks is not None:
                kk = kk * scale_pages[page][j % key.shape[1]]
            result[row, j] = (((qq * kk).sum(-1)).relu() * w[row].double()).sum()
    return result


def invoke(mod, args):
    q, k, w, bt, r, p, le, top, qs, ks = args
    return mod.quant_lightning_indexer(
        q, k, w, bt, r, p, le, top, query_scale=qs, key_scale_cache=ks
    )


def check(args, *, exact_ids=False, mod=None, output=None):
    mod = mod if mod is not None else flaggems_vllm
    expected = oracle(args)
    q, k, w, bt, r, p, le, top, qs, ks = args
    score = (
        implementation()._indexer_scores(q, k, w, bt, r, p, le, qs, ks).cpu().double()
    )
    assert torch.equal(torch.isfinite(score), torch.isfinite(expected))
    finite = torch.isfinite(expected)
    torch.testing.assert_close(score[finite], expected[finite], atol=2e-3, rtol=4e-6)
    max_abs = (
        float((score[finite] - expected[finite]).abs().max()) if finite.any() else 0
    )
    out = (invoke(mod, args) if output is None else output).cpu()
    assert out.dtype == torch.int32 and out.shape == (q.shape[0], top)
    for row in range(q.shape[0]):
        ids = out[row][out[row] >= 0].long()
        count = min(top, int(finite[row].sum()))
        assert ids.numel() == count
        assert ids.unique().numel() == count
        if count:
            assert bool((ids < expected.shape[1]).all())
            assert bool(finite[row, ids].all())
            wanted = expected[row].masked_fill(~finite[row], -torch.inf).topk(count)
            actual = expected[row, ids]
            # Allow near-tie reordering within the measured score error.
            torch.testing.assert_close(
                actual,
                wanted.values,
                atol=2 * max_abs + 1e-8,
                rtol=0,
            )
            if exact_ids:
                assert torch.equal(ids, wanted.indices)
        assert bool((out[row, count:] == -1).all())
    max_abs = (
        float((score[finite] - expected[finite]).abs().max()) if finite.any() else 0
    )
    print(f"case shape={tuple(q.shape)} topk={top} max_abs={max_abs}", flush=True)
    return out


def data(t=4, h=3, d=33, pages=6, block=8, cols=3, top=7, floating=False):
    gen = torch.Generator().manual_seed(345)
    dtype = torch.float32 if floating else torch.int8
    q = torch.randint(-7, 8, (t, h, d), generator=gen).to(dtype).to(_DEVICE)
    k = torch.randint(-7, 8, (pages, block, d), generator=gen).to(dtype).to(_DEVICE)
    if floating:
        q = torch.randn((t, h, d), generator=gen).to(_DEVICE)
        k = torch.randn((pages, block, d), generator=gen).to(_DEVICE)
    w = torch.rand((t, h), generator=gen).to(_DEVICE)
    bt = (
        torch.tensor([[0, 2, 4], [5, 3, 1]], dtype=torch.int64)[:, :cols]
        .contiguous()
        .to(_DEVICE)
    )
    r = torch.tensor([1, 0, 1, 0], dtype=torch.int64)[:t].to(_DEVICE)
    p = torch.tensor([95, 63, 3, -1], dtype=torch.int64)[:t].to(_DEVICE)
    le = torch.tensor([24, 17], dtype=torch.int64).to(_DEVICE)
    qs = None if floating else torch.rand(t, h, 1, generator=gen).to(_DEVICE)
    ks = None if floating else torch.rand(pages, block, 1, generator=gen).to(_DEVICE)
    return [q, k, w, bt, r, p, le, top, qs, ks]


@pytest.mark.quant_lightning_indexer
def test_quantized_general_and_scale_invariant():
    a = data()
    initial = check(a)
    a[8].mul_(2)
    a[9].mul_(0.5)
    assert torch.equal(check(a), initial)


def test_float_and_mixed():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        a = data(floating=True)
        a[0] = a[0].to(dtype)
        a[1] = a[1].to(dtype)
        check(a)
    a = data()
    a[0] = a[0].float()
    check(a)
    a = data()
    a[1] = a[1].float()
    check(a)


def test_invalid_and_padding():
    a = data(top=39)
    a[3].copy_(torch.tensor([[0, -1, 2**40], [5, 2**40, -1]], device=_DEVICE))
    a[4].copy_(torch.tensor([0, 1, -1, 2**40], device=_DEVICE))
    a[5].copy_(torch.tensor([2**63 - 1, 95, 100, 100], device=_DEVICE))
    check(a)
    a[4].fill_(-1)
    check(a)
    a = data()
    a[5].copy_(torch.tensor([0, 2, 3, 4], device=_DEVICE))
    check(a)


def test_unique_scores_and_ties():
    a = data(t=1, h=1, d=1, pages=6, block=8, top=9)
    a[0].fill_(1)
    a[1].copy_(torch.arange(48, dtype=torch.int8).to(_DEVICE).reshape(6, 8, 1))
    a[2].fill_(1)
    a[4].zero_()
    a[5].fill_(95)
    a[6].fill_(24)
    a[8].fill_(1)
    a[9].fill_(1)
    check(a, exact_ids=True)
    a[1].zero_()
    tied = check(a)
    assert torch.equal(tied[0], torch.arange(9, dtype=torch.int32))


def test_empty_and_missing_scales():
    a = data()
    mod = implementation()
    for idx in (8, 9):
        b = list(a)
        b[idx] = None
        with pytest.raises(ValueError, match="scales"):
            invoke(mod, b)
    for idx in (0, 2, 4, 5, 8):
        a[idx] = a[idx][:0]
    assert invoke(mod, a).shape == (0, 7)
    a = data()
    a[3] = a[3][:, :0]
    check(a)


def test_model_shape_and_graph_replay():
    a = data(t=4, h=64, d=128, pages=40, block=32, top=512)
    a[3] = (torch.arange(64, device=_DEVICE).reshape(2, 32) % 40).long()
    a[5].fill_(4095)
    a[6].fill_(1024)
    check(a)
    mod = flaggems_vllm
    # Warm all kernels and allocations before capture.
    invoke(mod, a)
    _SYNC_MOD.synchronize()
    graph = _GRAPH_CLS()
    with _SYNC_MOD.graph(graph):
        out = invoke(mod, a)
    old = out.cpu()
    a[3].copy_((torch.arange(64).reshape(2, 32).flip(1) % 40).long().to(_DEVICE))
    a[4].copy_(torch.tensor([0, 1, 0, 1], device=_DEVICE))
    a[5].copy_(torch.tensor([319, 255, 127, 383], device=_DEVICE))
    a[6].copy_(torch.tensor([72, 88], device=_DEVICE))
    a[0].neg_()
    a[1].neg_()
    a[8].mul_(0.75)
    a[9].mul_(0.5)
    out.fill_(-777)
    graph.replay()
    _SYNC_MOD.synchronize()
    expected = check(a)
    assert torch.equal(out.cpu(), expected)
    assert not torch.equal(old, expected)
    for idx in (0, 1):
        previous = out.cpu()
        a[idx].neg_()
        out.fill_(-777)
        graph.replay()
        _SYNC_MOD.synchronize()
        expected = check(a)
        assert torch.equal(out.cpu(), expected)
        assert not torch.equal(previous, expected)


def test_wide_high_pages():
    a = data(t=1, h=64, d=128, block=32, top=512)
    # A bounded 4.5GB parent reproduces both key and scale offsets >2**31.
    pages = 3000
    required = max(
        1409024 + (pages - 1) * 1496384 + 4096, 2 * (747520 + (pages - 1) * 748192 + 32)
    )
    if _SYNC_MOD.mem_get_info()[0] < required + 1024**3:
        pytest.skip("Wide-address gate requires 4.5GB plus 1GB free NPU memory")
    key_storage = torch.empty(required, dtype=torch.int8, device=_DEVICE)
    scale = key_storage.view(torch.float16)
    a[1] = key_storage.as_strided((pages, 32, 128), (1496384, 128, 1), 1409024)
    a[9] = scale.as_strided((pages, 32, 1), (748192, 1, 1), 747520)
    # Initialize just selected page views; never copy the large backing store.
    for i, page in enumerate([2997, 2998, 2999]):
        a[1][page].copy_(
            (torch.arange(4096, device=_DEVICE).reshape(32, 128) % 17 - 8 + i).to(
                torch.int8
            )
        )
        a[9][page].fill_(0.1 + i * 0.01)
    a[3] = torch.tensor([[2999, 2997, 2998]], device=_DEVICE)
    a[4].zero_()
    a[5].fill_(383)
    a[6] = torch.tensor([96], device=_DEVICE)
    assert (2999 * a[1].stride(0)) > 2**31 and (2999 * a[9].stride(0)) > 2**31
    check(a)


def test_topk_transport_exact_bits():
    mod = implementation()
    import triton

    # Every logical ID must survive subnormal FP32 bit transport, including
    # IDs beyond 256. Negative scores and ties exercise both comparisons.
    for cap, top in [(512, 512), (1301, 512)]:
        cpu = (
            torch.randperm(cap, generator=torch.Generator().manual_seed(91)).float()
            - cap / 2
        )
        cpu[::37] = 0
        score = cpu[None].to(_DEVICE)
        p = triton.next_power_of_2(top)
        ns = triton.cdiv(cap, p)
        v = torch.empty((1, ns, p), device=_DEVICE)
        i = torch.empty((1, ns, p), dtype=torch.int32, device=_DEVICE)
        mod._sort_segments[(ns,)](score, v, i, cap, p, ns, 0)
        while ns > 1:
            os = triton.cdiv(ns, 2)
            nv = torch.empty((1, os, p), device=_DEVICE)
            ni = torch.empty((1, os, p), dtype=torch.int32, device=_DEVICE)
            mod._merge[(os,)](v, i, nv, ni, p, ns, os, 0)
            v, i, ns = nv, ni, os
        ids = i.cpu().long()[0, 0, :top]
        expected = torch.argsort(cpu, descending=True, stable=True)[:top]
        assert torch.equal(ids, expected)


def test_strided_metadata_and_scales():
    a = data()
    for idx in (3, 4, 5, 6, 8):
        x = a[idx]
        expanded = torch.empty((*x.shape, 2), dtype=x.dtype, device=x.device)
        expanded[..., 0].copy_(x)
        a[idx] = expanded[..., 0]
    check(a)
    b = list(a)
    b[3] = b[3].float()
    with pytest.raises(ValueError, match="metadata"):
        invoke(implementation(), b)


def test_negative_weights_and_scales():
    a = data()
    a[2].sub_(0.5)
    a[8][::2].neg_()
    a[9][::2].neg_()
    check(a)


@pytest.mark.parametrize("dim", [33, 128])
def test_page_tile_fast_metadata_masks(dim):
    a = data(t=4, h=64, d=dim, pages=6, block=32, top=128)
    a[3].copy_(torch.tensor([[0, -1, 2**40], [5, 2**40, -1]], device=_DEVICE))
    a[4].copy_(torch.tensor([0, 1, -1, 2**40], device=_DEVICE))
    a[5].copy_(torch.tensor([2**63 - 1, 383, 383, 383], device=_DEVICE))
    a[6].fill_(96)
    out = check(a)
    assert bool((out[0, :32] >= 0).all())  # Physical page zero is valid.
    assert bool((out[0, :32] < 32).all())
    a[4].zero_()
    a[5].fill_(2)
    check(a)  # No causal candidates: the whole fast tile is skipped.
    for limit in (31, 33, 63):
        a[3].copy_(torch.tensor([[0, 2, 4], [5, 3, 1]], device=_DEVICE))
        a[5].fill_(limit * 4 - 1)
        check(a)  # A valid first row must retain the partial tile vector mask.
    a[5].fill_(383)
    a[3].fill_(-1)
    check(a)  # Every physical page is invalid.


@pytest.mark.parametrize("p", [32, 64, 512])
def test_sorted_merge_tuple_order(p):
    mod = implementation()
    for ns in (1, 3, 5):
        generator = torch.Generator().manual_seed(781 + p + ns)
        values = torch.randint(-17, 18, (2, ns, p), generator=generator).float() / 4
        flat = torch.arange(2 * ns * p).reshape(2, ns, p)
        # These IDs include subnormal and NaN FP32 bit patterns as well as
        # integers that cannot be represented numerically by FP32.
        ids = torch.where(
            flat % 3 == 0,
            2**24 + 2 * flat + 1,
            torch.where(flat % 3 == 1, 2**31 - 2 - 2 * flat, flat),
        ).to(torch.int32)
        lists = []
        for row in range(2):
            row_lists = []
            for seg in range(ns):
                pairs = sorted(
                    zip(values[row, seg].tolist(), ids[row, seg].tolist()),
                    key=lambda pair: (-pair[0], pair[1]),
                )
                row_lists.append(pairs)
                values[row, seg] = torch.tensor([pair[0] for pair in pairs])
                ids[row, seg] = torch.tensor([pair[1] for pair in pairs])
            lists.append(row_lists)
        os = (ns + 1) // 2
        expected = [
            [
                sorted(
                    sum(row[2 * seg : 2 * seg + 2], []),
                    key=lambda pair: (-pair[0], pair[1]),
                )[:p]
                for seg in range(os)
            ]
            for row in lists
        ]
        want_values = torch.tensor(
            [[[pair[0] for pair in seg] for seg in row] for row in expected]
        )
        want_ids = torch.tensor(
            [[[pair[1] for pair in seg] for seg in row] for row in expected],
            dtype=torch.int32,
        )
        out_values = torch.empty((2, os, p), device=_DEVICE)
        out_ids = torch.empty((2, os, p), dtype=torch.int32, device=_DEVICE)
        mod._launch_chunks(
            mod._merge,
            2 * os,
            values.to(_DEVICE),
            ids.to(_DEVICE),
            out_values,
            out_ids,
            p,
            ns,
            os,
        )
        assert torch.equal(out_values.cpu(), want_values)
        assert torch.equal(out_ids.cpu(), want_ids)


@pytest.mark.parametrize("shape", ["flat", "matrix", "trailing"])
def test_query_scale_layouts(shape):
    a = data()
    sizes = {"flat": (-1,), "matrix": a[0].shape[:2], "trailing": (*a[0].shape[:2], 1)}
    a[8] = a[8].reshape(sizes[shape])
    check(a)


@pytest.mark.parametrize("strided", [(), (0,), (1,), (2,), (9,), (0, 1, 2, 9)])
def test_int32_metadata_and_strided_numeric_inputs(strided):
    a = data()
    for idx in (3, 4, 5, 6):
        a[idx] = a[idx].to(torch.int32)
    for idx in strided:
        x = a[idx]
        storage = torch.full((*x.shape, 2), 101, dtype=x.dtype, device=x.device)
        storage[..., 0].copy_(x)
        a[idx] = storage[..., 0]
    check(a)


@pytest.mark.parametrize(
    "mutation, message",
    [
        ("ratio", "C4"),
        ("topk", "positive"),
        ("query", "queries"),
        ("keys", "paged keys"),
        ("table", "matrix"),
        ("request", "vectors"),
        ("lengths", "lengths"),
        ("query_scale", "query scales"),
        ("key_scale", "key scales"),
        ("dtype", "INT8 or floating"),
        ("device", "query device"),
    ],
)
def test_invalid_contract(mutation, message):
    a = data()
    if mutation == "ratio":
        with pytest.raises(ValueError, match=message):
            flaggems_vllm.quant_lightning_indexer(*a[:7], a[7], compress_ratio=128)
        return
    if mutation == "topk":
        a[7] = 0
    elif mutation == "query":
        a[0] = a[0][:, 0]
    elif mutation == "keys":
        a[1] = a[1][..., :1]
    elif mutation == "table":
        a[3] = a[3].flatten()
    elif mutation == "request":
        a[4] = a[4][:1]
    elif mutation == "lengths":
        a[6] = a[6][None]
    elif mutation == "query_scale":
        a[8] = a[8][:1]
    elif mutation == "key_scale":
        a[9] = a[9][..., 0]
    elif mutation == "dtype":
        a[0] = a[0].to(torch.int32)
    elif mutation == "device":
        a[6] = a[6].cpu()
    with pytest.raises(ValueError, match=message):
        invoke(flaggems_vllm, a)


def test_short_key_scale_cache_masks_missing_pages():
    a = data()
    a[9] = a[9][:3]
    check(a)


def test_nonfinite_scores_excluded_across_segments():
    a = data(t=1, h=1, d=1, pages=3, block=32, cols=3, top=5, floating=True)
    a[0].fill_(1)
    a[1].fill_(1)
    a[2].fill_(1)
    a[3].copy_(torch.tensor([[0, 1, 2]], device=_DEVICE).expand_as(a[3]))
    a[4].zero_()
    a[5].fill_(383)
    a[6].fill_(96)
    a[8] = None
    a[9] = torch.full((3, 32, 1), torch.inf, device=_DEVICE)
    a[9][0, 1] = torch.nan
    a[9][0, 2] = 3
    a[9][1, 0] = 8
    a[9][2, 0] = 2
    actual = check(a)
    assert actual.tolist() == [[32, 2, 64, -1, -1]]


def test_topk_limit_and_padding():
    a = data(top=513)
    assert check(a).shape == (4, 513)
    a[3] = a[3][:, :1].expand(2, 65)
    with pytest.raises(ValueError, match="at most 512"):
        invoke(flaggems_vllm, a)


def test_candidate_id_overflow_rejected_before_launch():
    a = data()
    # A broadcast view exposes huge logical capacity without allocating it.
    a[3] = a[3][:, :1].expand(2, 2**28)
    with pytest.raises(ValueError, match="INT32"):
        invoke(flaggems_vllm, a)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("field", ["heads", "dim", "block", "weights", "qs", "ks"])
def test_unsafe_structures_rejected_even_when_empty(empty, field):
    a = data(t=1)
    if empty:
        for idx in (0, 2, 4, 5, 8):
            a[idx] = a[idx][:0]
    if field == "heads":
        a[0] = a[0][:, :0]
        a[2] = a[2][:, :0]
        a[8] = a[8][:, :0]
    elif field == "dim":
        a[0] = a[0][..., :0]
        a[1] = a[1][..., :0]
    elif field == "block":
        a[1] = a[1][:, :0]
        a[9] = a[9][:, :0]
    else:
        idx = {"weights": 2, "qs": 8, "ks": 9}[field]
        a[idx] = a[idx].to(torch.int32)
    with pytest.raises(ValueError, match="positive|weights|scales"):
        invoke(flaggems_vllm, a)


@pytest.mark.parametrize("empty", [False, True])
def test_cpu_device_rejected_even_when_empty(empty):
    a = data(t=1)
    if empty:
        for idx in (0, 2, 4, 5, 8):
            a[idx] = a[idx][:0]
    a = [x.cpu() if isinstance(x, torch.Tensor) else x for x in a]
    with pytest.raises(ValueError, match="Ascend NPU"):
        invoke(flaggems_vllm, a)


def test_strided_quantized_query_graph_reloads_input_and_metadata():
    args = data()
    for idx in (3, 4, 5, 6):
        args[idx] = args[idx].to(torch.int32)
    original = args[0].clone()
    backing = torch.full(
        (*original.shape, 2), 101, dtype=original.dtype, device=original.device
    )
    args[0] = backing[..., 0]
    args[0].copy_(original)
    invoke(flaggems_vllm, args)
    _SYNC_MOD.synchronize()
    graph = _GRAPH_CLS()
    with _SYNC_MOD.graph(graph):
        output = invoke(flaggems_vllm, args)
    for version in (1, -1):
        args[0].copy_(original * version)
        if version == -1:
            args[5][0] = 3
            args[4][1] = 1
        output.fill_(-2)
        graph.replay()
        _SYNC_MOD.synchronize()
        check(args, output=output)


def require_vllm_ascend_indexer():
    utils = pytest.importorskip("vllm_ascend.utils")
    if not utils.enable_custom_op():
        pytest.skip("vLLM-Ascend custom operators are unavailable")
    native = getattr(torch.ops._C_ascend, "npu_vllm_quant_lightning_indexer", None)
    metadata_op = getattr(
        torch.ops._C_ascend, "npu_vllm_quant_lightning_indexer_metadata", None
    )
    if native is None or metadata_op is None:
        pytest.skip("vLLM-Ascend quantized indexer operators are unavailable")

    return native, metadata_op


def make_vllm_ascend_case(tokens, metadata_op):
    heads, dim, topk = 64, 128, 32
    # Binary weights give each logical key a distinct score.
    bits = torch.arange(7)
    keys = torch.zeros((128, dim), dtype=torch.int8)
    keys[:, :7] = ((torch.arange(128)[:, None] >> bits) & 1).to(torch.int8)
    q = torch.zeros((tokens, heads, dim), dtype=torch.int8)
    q[:, bits, bits] = 1
    weights = torch.zeros((tokens, heads), dtype=torch.float16)
    weights[:, :7] = 2**bits
    q, keys, weights = (
        q.to(_DEVICE),
        keys.reshape(4, 32, dim).to(_DEVICE),
        weights.to(_DEVICE),
    )
    query_scale = torch.ones_like(weights)
    key_scale = torch.ones((4, 32, 1), dtype=torch.float16, device=q.device)
    table = torch.arange(4, dtype=torch.int32, device=q.device).reshape(1, 4)
    query_ends = torch.tensor([tokens], dtype=torch.int32, device=q.device)
    original_lengths = torch.tensor([512], dtype=torch.int32, device=q.device)
    kwargs = dict(
        actual_seq_lengths_query=query_ends,
        actual_seq_lengths_key=original_lengths,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=topk,
        sparse_mode=3,
        cmp_ratio=4,
    )
    metadata = metadata_op(
        heads,
        1,
        dim,
        0,
        0,
        batch_size=1,
        max_seqlen_q=tokens,
        max_seqlen_k=512,
        **kwargs,
    )
    args = [
        q,
        keys,
        weights,
        table,
        torch.zeros(tokens, dtype=torch.int32, device=q.device),
        torch.arange(512 - tokens, 512, dtype=torch.int32, device=q.device),
        torch.tensor([128], dtype=torch.int32, device=q.device),
        topk,
        query_scale,
        key_scale,
    ]
    return args, dict(
        block_table=table, metadata=metadata, return_value=False, **kwargs
    )


def call_vllm_ascend_indexer(native, args, kwargs):
    q, keys, weights, _, _, _, _, topk, query_scale, key_scale = args
    output, _ = native(q, keys.unsqueeze(2), weights, query_scale, key_scale, **kwargs)
    return output.reshape(q.shape[0], topk)


def test_quant_lightning_indexer_matches_vllm_ascend():
    native, metadata_op = require_vllm_ascend_indexer()
    args, kwargs = make_vllm_ascend_case(16, metadata_op)
    expected = call_vllm_ascend_indexer(native, args, kwargs)
    actual = check(args, exact_ids=True)
    torch.testing.assert_close(actual, expected.cpu(), rtol=0, atol=0)
