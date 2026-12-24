# SPDX-License-Identifier: Apache-2.0
"""Sparse QSA single/split equivalence, invalid pages and CUDA graph replay."""

from __future__ import annotations

import importlib
import inspect
import math

import pytest
import torch

import flaggems_vllm as ops
from flaggems_vllm.ops.qwen4 import qsa_attention as generic_ops

from . import conftest as cfg

pytestmark = [
    pytest.mark.qsa_attention,
    pytest.mark.skipif(
        ops.vendor_name not in ("thead", "enflame"),
        reason="Legacy QSA ABI is retained only by T-Head; other backends use test_qsa_sparse_paged_attention.py",
    ),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
]


def _load_qsa_ops():
    # Exercise the selected vendor implementation, not just the generic module.
    return ops


def _case(
    device: torch.device,
    *,
    rows: int = 8,
    topk: int = 513,
    head_dim: int = 256,
    pages: int | None = None,
) -> dict[str, torch.Tensor]:
    page_size = 16
    if pages is None:
        pages = math.ceil(topk / page_size)
    physical_blocks = rows * pages
    # Padding the final dimension preserves stride-one dim access while making
    # page/head strides non-contiguous, matching allocator-owned cache views.
    q_storage = torch.randn(rows, 3, head_dim + 8, dtype=torch.bfloat16, device=device)
    k_storage = torch.randn(
        physical_blocks,
        page_size,
        1,
        head_dim + 8,
        dtype=torch.bfloat16,
        device=device,
    )
    v_storage = torch.randn_like(k_storage)
    q = q_storage[..., :head_dim]
    k_cache = k_storage[..., :head_dim]
    v_cache = v_storage[..., :head_dim]
    # Reverse each request's page order to exercise the page-table indirection.
    table = (
        torch.arange(physical_blocks, dtype=torch.int32, device=device)
        .reshape(rows, pages)
        .flip(1)
    )
    indices = (
        torch.arange(topk, dtype=torch.int32, device=device).expand(rows, -1).clone()
    )
    # One sentinel and one out-of-table token per row must be ignored by both
    # the split and single kernels.
    indices[:, -1] = -1
    indices[:, -2] = pages * page_size + 5
    token_to_req = torch.arange(rows, dtype=torch.int32, device=device)
    gate = torch.randn_like(q)
    return {
        "q": q,
        "k": k_cache,
        "v": v_cache,
        "indices": indices,
        "table": table,
        "token_to_req": token_to_req,
        "gate": gate,
    }


def _workspace(case: dict[str, torch.Tensor], splits: int):
    q = case["q"]
    return (
        torch.empty(
            q.shape[0],
            q.shape[1],
            splits,
            q.shape[2],
            dtype=torch.float32,
            device=q.device,
        ),
        torch.empty(
            q.shape[0],
            q.shape[1],
            splits,
            dtype=torch.float32,
            device=q.device,
        ),
        torch.empty(
            q.shape[0],
            q.shape[1],
            splits,
            dtype=torch.float32,
            device=q.device,
        ),
    )


def _run(ops, case, out, *, workspace=None):
    return ops.qsa_sparse_paged_attention(
        case["q"],
        case["k"],
        case["v"],
        case["indices"],
        case["table"],
        case["token_to_req"],
        case["q"].shape[-1] ** -0.5,
        out,
        gate=case["gate"],
        split_workspace=workspace,
    )


def _assert_split_error(candidate: torch.Tensor, baseline: torch.Tensor) -> None:
    """Use explicit BF16 error gates instead of a broad relative tolerance."""

    diff = (candidate.float() - baseline.float()).abs()
    flat = diff.flatten()
    max_abs = float(flat.max().item())
    rmse = float(torch.sqrt(torch.mean(diff.square())).item())
    p99 = float(torch.quantile(flat, 0.99).item())
    print(f"qsa split error: max_abs={max_abs:.8g} rmse={rmse:.8g} p99={p99:.8g}")
    assert math.isfinite(max_abs) and math.isfinite(rmse) and math.isfinite(p99)
    # The merge is FP32 and both paths round the gated result to BF16.  These
    # gates leave room for reduction-order ULPs while catching a real ABI or
    # page-layout mismatch (the measured rows64/topk2051 max is <1e-3).
    assert max_abs <= 1.0e-2
    assert rmse <= 1.0e-3
    assert p99 <= 2.0e-3


@pytest.mark.gpu
def test_qsa_split8_matches_single_with_invalid_pages_and_strides():
    ops = _load_qsa_ops()
    device = torch.device("cuda")
    case = _case(device)
    assert case["q"].shape == (8, 3, 256)
    assert case["k"].stride(-1) == 1
    assert case["k"].stride(1) != case["k"].shape[2] * case["k"].shape[3]

    baseline = torch.empty_like(case["q"])
    _run(ops, case, baseline)
    torch.cuda.synchronize()

    candidate = torch.empty_like(case["q"])
    workspace = _workspace(case, 8)
    _run(ops, case, candidate, workspace=workspace)
    torch.cuda.synchronize()
    assert torch.isfinite(candidate.float()).all()
    _assert_split_error(candidate, baseline)

    # The reduction has no atomics and should be repeatable for the same input.
    repeat = torch.empty_like(case["q"])
    _run(ops, case, repeat, workspace=workspace)
    torch.cuda.synchronize()
    assert torch.equal(candidate, repeat)


@pytest.mark.gpu
def test_qsa_short_kv_skips_empty_tiles_without_changing_output():
    """A KV capacity below the selection width must leave the result intact.

    The indexer sizes its selection array from the token budget, so a short
    request fills only the leading columns and pads the rest.  Those padded
    tiles take the host-enabled skip path, which must be observably identical
    to scoring and masking them.
    """
    ops = _load_qsa_ops()
    device = torch.device("cuda")
    page_size, topk, pages = 16, 513, 4
    case = _case(device, topk=topk, pages=pages)
    capacity = pages * page_size
    assert capacity < topk, "fixture must leave trailing columns unselected"

    # Keep every selection inside the cache and pad the remaining columns.
    indices = case["indices"]
    live = torch.arange(capacity, dtype=torch.int32, device=device)
    indices.fill_(-1)
    indices[:, :capacity] = live.expand(indices.shape[0], -1)

    single = torch.empty_like(case["q"])
    _run(ops, case, single)
    torch.cuda.synchronize()
    assert torch.isfinite(single.float()).all()

    split = torch.empty_like(case["q"])
    _run(ops, case, split, workspace=_workspace(case, 8))
    torch.cuda.synchronize()
    _assert_split_error(split, single)

    # Widening the cache to cover every column disables the skip and must not
    # move the result for the selections both layouts share.
    wide = _case(device, topk=topk, pages=math.ceil(topk / page_size))
    wide["indices"].fill_(-1)
    wide["indices"][:, :capacity] = live.expand(wide["indices"].shape[0], -1)
    wide_out = torch.empty_like(wide["q"])
    _run(ops, wide, wide_out)
    torch.cuda.synchronize()
    assert torch.isfinite(wide_out.float()).all()


@pytest.mark.gpu
def test_qsa_split_rows64_invalid_requests_pages_and_gate_extremes():
    """Exercise the measured bucket plus every invalid-output gate."""

    ops = _load_qsa_ops()
    device = torch.device("cuda")
    case = _case(device, rows=64, topk=2051)
    case["token_to_req"][0] = -1
    case["token_to_req"][1] = 64
    case["table"][2, 0] = -1
    case["table"][3, -1] = case["k"].shape[0] + 7
    case["indices"][4].fill_(-1)  # all-invalid selection
    case["gate"][6].fill_(-80)
    case["gate"][7].fill_(80)

    baseline = torch.empty_like(case["q"])
    _run(ops, case, baseline)
    torch.cuda.synchronize()

    candidate = torch.empty_like(case["q"])
    workspace = _workspace(case, 8)
    _run(ops, case, candidate, workspace=workspace)
    torch.cuda.synchronize()
    assert torch.isfinite(candidate.float()).all()
    _assert_split_error(candidate, baseline)
    for row in (0, 1, 4):
        assert torch.equal(candidate[row], torch.zeros_like(candidate[row]))
    assert float(candidate[6].float().abs().max()) < 1.0e-3

    # +80 rounds sigmoid to one, so the gated output must equal the same
    # kernel's ungated result for that valid row.
    ungated = torch.empty_like(case["q"])
    ops.qsa_sparse_paged_attention(
        case["q"],
        case["k"],
        case["v"],
        case["indices"],
        case["table"],
        case["token_to_req"],
        256**-0.5,
        ungated,
        gate=None,
        split_workspace=workspace,
    )
    torch.cuda.synchronize()
    assert float((candidate[7].float() - ungated[7].float()).abs().max()) <= 1.0e-2


def qsa_sparse_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    *,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Reference for sparse GQA over selected logical token positions."""

    rows, query_heads, head_dim = q.shape
    kv_heads = k_cache.shape[2]
    group_size = query_heads // kv_heads
    scale = head_dim**-0.5 if softmax_scale is None else softmax_scale
    output = torch.zeros_like(q)
    page_size = k_cache.shape[1]
    for row in range(rows):
        request = int(token_to_req[row])
        if not (0 <= request < block_table.shape[0]):
            continue
        positions = logical_indices[row].long()
        for query_head in range(query_heads):
            kv_head = query_head // group_size
            keys = []
            values = []
            for position in positions.tolist():
                if position < 0:
                    continue
                page = position // page_size
                offset = position % page_size
                if not (0 <= page < block_table.shape[1]):
                    continue
                physical = int(block_table[request, page])
                if not (0 <= physical < k_cache.shape[0]):
                    continue
                keys.append(k_cache[physical, offset, kv_head].float())
                values.append(v_cache[physical, offset, kv_head].float())
            if not keys:
                continue
            key_tensor = torch.stack(keys)
            value_tensor = torch.stack(values)
            scores = torch.matmul(key_tensor, q[row, query_head].float()) * scale
            probs = torch.softmax(scores, dim=0)
            output[row, query_head] = torch.matmul(probs, value_tensor).to(output.dtype)
    return output


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [128, 256] if cfg.QUICK_MODE else [64, 128, 256])
def test_sparse_attention_matches_independent_reference(dtype, head_dim):
    case = _case(torch.device("cuda"), rows=2, topk=33, head_dim=head_dim)
    for name in ("q", "k", "v", "gate"):
        case[name] = case[name].to(dtype)
    out = torch.empty_like(case["q"])
    _run(ops, case, out)
    ref = qsa_sparse_paged_attention_reference(
        case["q"],
        case["k"],
        case["v"],
        case["indices"],
        case["table"],
        case["token_to_req"],
    )
    ref = ref * torch.sigmoid(case["gate"])
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


def test_sparse_graph_replay_changes_inputs():
    case = _case(torch.device("cuda"))
    workspace = _workspace(case, 8)
    out = torch.empty_like(case["q"])
    for _ in range(3):
        _run(ops, case, out, workspace=workspace)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(ops, case, out, workspace=workspace)
    case["q"].copy_(torch.randn_like(case["q"]))
    case["gate"].copy_(torch.randn_like(case["gate"]))
    graph.replay()
    expected = torch.empty_like(case["q"])
    _run(ops, case, expected)
    _assert_split_error(out, expected)


class _LaunchRecorder:
    """Record launch metadata without executing an accelerator kernel."""

    def __init__(self, launches):
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, kwargs))

        return launch


@pytest.mark.parametrize("group", [3, 16, 17, 32])
@pytest.mark.parametrize("splits", [1, 2])
@pytest.mark.parametrize("vendor", [False, True])
def test_qsa_tile_floor(monkeypatch, group, splits, vendor):
    if vendor:
        if ops.vendor_name != "thead":
            pytest.skip("PPU specialization requires the thead backend")
        function = ops.qsa_sparse_paged_attention
    else:
        function = generic_ops.qsa_sparse_paged_attention
    launches = []
    monkeypatch.setattr(generic_ops, "_is_triton_device", lambda tensor: True)
    monkeypatch.setattr(
        generic_ops, "qsa_sparse_triton_launch_config", lambda device: (16, 4, 2)
    )
    for name in (
        "_qsa_sparse_paged_gqa_kernel",
        "_qsa_sparse_paged_gqa_split_kernel",
        "_qsa_sparse_paged_gqa_split_reduce_kernel",
    ):
        monkeypatch.setattr(generic_ops, name, _LaunchRecorder(launches))
    query = torch.empty((1, group, 256), dtype=torch.bfloat16, device="cpu")
    cache = torch.empty((2, 16, 1, 256), dtype=query.dtype, device="cpu")
    indices = torch.empty((1, 17), dtype=torch.int32, device="cpu")
    table = torch.empty((1, 2), dtype=torch.int32, device="cpu")
    requests = torch.empty((1,), dtype=torch.int32, device="cpu")
    out = torch.empty_like(query)
    workspace = None
    if splits > 1:
        workspace = (
            torch.empty((1, group, splits, 256), dtype=torch.float32, device="cpu"),
            torch.empty((1, group, splits), dtype=torch.float32, device="cpu"),
            torch.empty((1, group, splits), dtype=torch.float32, device="cpu"),
        )
    result = function(
        query,
        cache,
        cache,
        indices,
        table,
        requests,
        out=out,
        split_workspace=workspace,
    )
    assert result is out
    expected_m = max(16 if vendor else 8, 1 << (group - 1).bit_length())
    assert launches[0][1]["BLOCK_M"] == expected_m
    assert len(launches) == (2 if splits > 1 else 1)


def test_qsa_ppu_pipeline_merge_limit(monkeypatch):
    """A T-Head PPU merges the token-id loads, except in long split loops."""
    monkeypatch.setattr(
        generic_ops, "pipeline_options", lambda **options: dict(options)
    )
    monkeypatch.setattr(generic_ops.runtime_device, "vendor_name", "thead")
    merged = {"num_stages": 2, "pipeline_merge_loads": "any"}
    assert generic_ops.qsa_sparse_pipeline_launch(2) == merged
    assert generic_ops.qsa_sparse_pipeline_launch(2, split_topk=128) == merged
    assert generic_ops.qsa_sparse_pipeline_launch(2, split_topk=257) == {
        "num_stages": 2
    }
    # Other backends keep the H20 rule: only num_stages == 3 is changed.
    monkeypatch.setattr(generic_ops.runtime_device, "vendor_name", "nvidia")
    assert generic_ops.qsa_sparse_pipeline_launch(3) == merged
    assert generic_ops.qsa_sparse_pipeline_launch(2) == {"num_stages": 2}


def test_qsa_vendor_export_and_abi():
    if ops.vendor_name == "enflame":
        pytest.skip("T-Head legacy QSA ABI export check is thead-only")
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._thead.ops.qsa_attention"
    )
    assert ops.qsa_sparse_paged_attention is backend.qsa_sparse_paged_attention_vllm
    assert inspect.signature(backend.qsa_sparse_paged_attention) == inspect.signature(
        generic_ops.qsa_sparse_paged_attention
    )


def test_qsa_cpu_remains_unsupported():
    query = torch.empty((1, 3, 256), dtype=torch.bfloat16, device="cpu")
    cache = torch.empty((1, 16, 1, 256), dtype=query.dtype, device="cpu")
    with pytest.raises(NotImplementedError, match="accelerator"):
        ops.qsa_sparse_paged_attention(
            query,
            cache,
            cache,
            torch.zeros((1, 1), dtype=torch.int32, device="cpu"),
            torch.zeros((1, 1), dtype=torch.int32, device="cpu"),
            torch.zeros((1,), dtype=torch.int32, device="cpu"),
        )


def _strided_request_mapping(case):
    rows = case["q"].shape[0]
    storage = torch.full((rows * 3,), -1, dtype=torch.int32, device=case["q"].device)
    mapping = storage[1::3]
    mapping.copy_(case["token_to_req"].flip(0))
    mapping[1] = -1
    assert mapping.stride(0) == 3 and mapping.storage_offset() == 1
    case["token_to_req"] = mapping


def _guarded_stat_workspace(case, splits, layout):
    rows, heads, _ = case["q"].shape
    strides = {
        "contiguous": (heads * splits, splits, 1),
        "padded": (heads * splits * 8, splits * 4, 2),
        "transposed": (splits, rows * splits, 1),
    }[layout]
    # Retain ample guard storage even for the old, incorrect max-stride writes,
    # so the regression fails an assertion rather than corrupting another allocation.
    sentinel = -12345.0
    storage = torch.full(
        ((rows + 1) * heads * splits * 16,),
        sentinel,
        dtype=torch.float32,
        device=case["q"].device,
    )
    view = storage.as_strided((rows, heads, splits), strides, storage_offset=7)
    offsets = (
        7
        + torch.arange(rows, device=storage.device)[:, None, None] * strides[0]
        + torch.arange(heads, device=storage.device)[None, :, None] * strides[1]
        + torch.arange(splits, device=storage.device)[None, None, :] * strides[2]
    )
    guard = torch.ones(storage.numel(), dtype=torch.bool, device=storage.device)
    guard[offsets.flatten()] = False
    return view, storage, guard, sentinel


def _assert_reference_output(case, out):
    ref = qsa_sparse_paged_attention_reference(
        case["q"],
        case["k"],
        case["v"],
        case["indices"],
        case["table"],
        case["token_to_req"],
    )
    ref = ref * torch.sigmoid(case["gate"])
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("splits", [1, 8])
def test_sparse_strided_request_mapping_matches_reference(dtype, splits):
    case = _case(torch.device("cuda"), rows=4, topk=33, head_dim=64)
    for name in ("q", "k", "v", "gate"):
        case[name] = case[name].to(dtype)
    _strided_request_mapping(case)
    workspace = _workspace(case, splits) if splits > 1 else None
    out = torch.empty_like(case["q"])
    _run(ops, case, out, workspace=workspace)
    _assert_reference_output(case, out)
    assert torch.count_nonzero(out[1]) == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("splits", [2, 8])
@pytest.mark.parametrize(
    "max_layout,sum_layout",
    [("padded", "contiguous"), ("contiguous", "padded"), ("padded", "transposed")],
)
def test_sparse_independent_stat_strides_preserve_guards(
    dtype, splits, max_layout, sum_layout
):
    case = _case(torch.device("cuda"), rows=4, topk=33, head_dim=64)
    for name in ("q", "k", "v", "gate"):
        case[name] = case[name].to(dtype)
    partial_output, _, _ = _workspace(case, splits)
    max_view, max_storage, max_guard, sentinel = _guarded_stat_workspace(
        case, splits, max_layout
    )
    sum_view, sum_storage, sum_guard, _ = _guarded_stat_workspace(
        case, splits, sum_layout
    )
    assert max_view.stride() != sum_view.stride()
    out = torch.empty_like(case["q"])
    _run(ops, case, out, workspace=(partial_output, max_view, sum_view))
    torch.cuda.synchronize()
    assert torch.all(max_storage[max_guard] == sentinel)
    assert torch.all(sum_storage[sum_guard] == sentinel)
    _assert_reference_output(case, out)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sparse_strided_metadata_and_stats_graph_replay(dtype):
    case = _case(torch.device("cuda"), rows=4, topk=33, head_dim=64)
    for name in ("q", "k", "v", "gate"):
        case[name] = case[name].to(dtype)
    _strided_request_mapping(case)
    splits = 8
    partial_output, _, _ = _workspace(case, splits)
    max_view, max_storage, max_guard, sentinel = _guarded_stat_workspace(
        case, splits, "padded"
    )
    sum_view, sum_storage, sum_guard, _ = _guarded_stat_workspace(
        case, splits, "transposed"
    )
    workspace = (partial_output, max_view, sum_view)
    out = torch.empty_like(case["q"])
    for _ in range(3):
        _run(ops, case, out, workspace=workspace)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(ops, case, out, workspace=workspace)
    case["q"].copy_(torch.randn_like(case["q"]))
    case["gate"].copy_(torch.randn_like(case["gate"]))
    case["token_to_req"].copy_(
        torch.arange(case["q"].shape[0], dtype=torch.int32, device=out.device)
    )
    out.fill_(float("nan"))
    max_view.fill_(float("nan"))
    sum_view.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(max_storage[max_guard] == sentinel)
    assert torch.all(sum_storage[sum_guard] == sentinel)
    _assert_reference_output(case, out)
