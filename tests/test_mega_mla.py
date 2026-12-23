# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest
import torch

import flaggems_vllm

from .conftest import QUICK_MODE

HEAD_DIM = 512
HIDDEN_DIM = 5120
Q_LORA_RANK = 1280
PAGE_SIZE = 128
WINDOW_COLS = 128

SHAPES = [
    (16, 16, 640),
    (64, 16, 640),
    (64, 64, 2176),
    (1, 8, 640),
    (2, 16, 640),
    (100, 16, 640),
    (7, 64, 640),
    (16, 8, 640),
]
TOPK_LENGTHS = ["batch", "token", "mixed"]
PAGED_CASES = [
    (16, 16, 2, False),
    (16, 16, 4, True),
    (64, 16, 2, True),
    (8, 8, 1, "token"),
    (64, 8, 8, False),
    (16, 16, 2, "window"),
    (16, 16, 2, "compressed"),
]
PACKED_HEADS = [8, 16, 64]
SEQUSED_LENGTHS = [
    (16, [8, 0]),
    (16, [1, 2, 2, 3]),
    (16, [0, 0, 0, 0]),
    (16, [5, 0, 6]),
    (16, [3, 0, 2, 5, 0, 4]),
    (4, [1, 0, 1, 1, 0]),
]
CACHE_LENGTHS = ["window", "compressed", True]
PAGE_CASES = [(16, 64), (64, 192)]
PER_REQUEST = (
    "block_table",
    "extra_block_table",
    "cache_seqlens",
    "extra_cache_seqlens",
)

ATOL, RTOL = 2e-3, 0.01

RECORD_MAX_DIFFERING = 1e-3
RECORD_MAX_SHARE = 1 / 32


def _load_mega_mla():
    try:
        from flaggems_vllm.runtime.backend._ascend.ops.mega_mla import mega_mla
    except (ImportError, AttributeError) as error:
        pytest.skip(f"mega_mla needs a FlagTree build: {error}")
    return mega_mla


def _make_inputs(
    tokens,
    heads,
    kv_cols,
    window_pages=None,
    compressed_pages=None,
    page=PAGE_SIZE,
    window_cols=WINDOW_COLS,
):
    generator = torch.Generator().manual_seed(31)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    def rand(*shape):
        return torch.rand(*shape, generator=generator)

    def randint(low, high, shape):
        return torch.randint(low, high, shape, dtype=torch.int32, generator=generator)

    weight_shapes = (
        (Q_LORA_RANK, HIDDEN_DIM),
        (HEAD_DIM, HIDDEN_DIM),
        (heads * HEAD_DIM, Q_LORA_RANK),
    )
    weights = [(randn(n, k) * 0.05).to(torch.float8_e4m3fn) for n, k in weight_shapes]

    scales = [
        randint(121, 128, (n, k // 64, 2)).to(torch.uint8).view(torch.float8_e8m0fnu)
        for n, k in weight_shapes
    ]
    compressed_cols = kv_cols - window_cols
    compressed_pages = compressed_pages or max(5, -(-compressed_cols // page) + 1)
    window_pages = window_pages or max(2, -(-(page + tokens) // page))
    window_indices = randint(page, 2 * page, (tokens, window_cols))
    window_indices[:, ::7] = -1
    compressed_indices = randint(
        page, compressed_pages * page, (tokens, compressed_cols)
    )
    compressed_indices[:, ::11] = -1
    theta = randn(tokens, 32)

    def cache(pages):
        return (randn(pages, page, 1, HEAD_DIM) * 0.1).to(torch.bfloat16)

    return dict(
        hidden_states=(randn(tokens, HIDDEN_DIM) * 0.1).to(torch.bfloat16),
        query_norm_weight=rand(1, Q_LORA_RANK) + 0.5,
        kv_norm_weight=rand(1, HEAD_DIM) + 0.5,
        query_down_proj_weight=weights[0],
        kv_proj_weight=weights[1],
        query_up_proj_weight=weights[2],
        query_down_proj_scale=scales[0],
        kv_proj_scale=scales[1],
        query_up_proj_scale=scales[2],
        k_cache=cache(window_pages),
        extra_k_cache=cache(compressed_pages),
        indices_in_kvcache=window_indices,
        extra_indices_in_kvcache=compressed_indices,
        attn_sink=randn(1, heads),
        rope_cos=theta.cos(),
        rope_sin=theta.sin(),
        window_cache_slots=torch.arange(page, page + tokens, dtype=torch.int32),
    )


def _logical_indices(shape, rows, generator):
    """Row indices of a paged request: every page boundary and the values the
    operator has to drop, then random ones."""
    indices = torch.randint(0, rows, shape, dtype=torch.int32, generator=generator)
    indices[:, ::7] = -1
    indices[:, :8] = torch.tensor([-1, -7, 0, 127, 128, rows - 1, 128, 0])
    return indices


def _topk_options(inputs, kind):
    tokens = inputs["hidden_states"].shape[0]
    compressed_cols = inputs["extra_indices_in_kvcache"].shape[1]

    def i32(values):
        return torch.tensor(values, dtype=torch.int32)

    per_batch = dict(topk_length=i32([0, 64]), extra_topk_length=i32([0, 257]))
    per_token = dict(
        topk_length=i32([0, 1, 63, WINDOW_COLS]).repeat(-(-tokens // 4))[:tokens],
        extra_topk_length=i32([0, 1, 257, compressed_cols]).repeat(-(-tokens // 4))[
            :tokens
        ],
    )
    options = {
        "batch": per_batch,
        "token": per_token,
        "mixed": dict(
            topk_length=per_batch["topk_length"],
            extra_topk_length=per_token["extra_topk_length"],
        ),
    }
    return dict(options[kind])


def _paged_options(inputs, batches, lengths, generator):
    """Block tables of ``batches`` requests over the caches of ``inputs`` (page 0
    belongs to no table, the tables are not the identity) with the logical
    indices they route, the cache slot of every token and optional lengths."""
    tokens = inputs["hidden_states"].shape[0]
    window_pages = inputs["k_cache"].shape[0]
    compressed_pages = inputs["extra_k_cache"].shape[0]
    window_columns, compressed_columns = (
        (window_pages - 1) // batches,
        (compressed_pages - 1) // batches,
    )
    block_table, extra_block_table = (
        (torch.randperm(pages - 1, generator=generator)[: batches * columns] + 1)
        .reshape(batches, columns)
        .to(torch.int32)
        for pages, columns in (
            (window_pages, window_columns),
            (compressed_pages, compressed_columns),
        )
    )
    inputs["indices_in_kvcache"] = _logical_indices(
        inputs["indices_in_kvcache"].shape, window_columns * PAGE_SIZE, generator
    )
    inputs["extra_indices_in_kvcache"] = _logical_indices(
        inputs["extra_indices_in_kvcache"].shape,
        compressed_columns * PAGE_SIZE,
        generator,
    )
    request = torch.arange(tokens) // (tokens // batches)
    inputs["window_cache_slots"] = (
        block_table[request, 0] * PAGE_SIZE + torch.arange(tokens) % (tokens // batches)
    ).to(torch.int32)
    options = dict(block_table=block_table, extra_block_table=extra_block_table)
    if lengths == "token":
        options["topk_length"] = torch.tensor(
            [0, 1, 63, WINDOW_COLS], dtype=torch.int32
        ).repeat(-(-tokens // 4))[:tokens]
        options["extra_topk_length"] = torch.tensor(
            [0, 1, 257, inputs["extra_indices_in_kvcache"].shape[1]],
            dtype=torch.int32,
        ).repeat(-(-tokens // 4))[:tokens]
    else:
        options.update(
            _cache_length_options(
                inputs,
                lengths,
                batches,
                generator,
                (window_columns * PAGE_SIZE, compressed_columns * PAGE_SIZE),
            )
        )
    return options


def _cache_length_options(inputs, lengths, batches, generator, high=None, low=0):
    """The cache lengths selected by ``lengths`` ("window", "compressed" or True
    for both) of ``batches`` requests: random in [low, high] per cache (paged:
    up to the rows one request's block table routes; flat: from PAGE_SIZE, where
    the indices start, up to the cache size)."""
    caches = (inputs["k_cache"], inputs["extra_k_cache"])
    options = {}
    for i, (kind, name) in enumerate(
        (("window", "cache_seqlens"), ("compressed", "extra_cache_seqlens"))
    ):
        if lengths is True or lengths == kind:
            limit = (high or [cache.shape[0] * PAGE_SIZE for cache in caches])[i]
            options[name] = torch.randint(
                low, limit + 1, (batches,), dtype=torch.int32, generator=generator
            )
    return options


def _packed_options(inputs, generator):
    """Four packed requests with unequal and empty token spans, inactive query
    rows, page IDs outside the cache and TopK lengths per request and per token."""
    tokens = inputs["hidden_states"].shape[0]
    window_pages = inputs["k_cache"].shape[0]
    compressed_pages = inputs["extra_k_cache"].shape[0]
    compressed_cols = inputs["extra_indices_in_kvcache"].shape[1]
    block_table = (
        torch.randperm(window_pages - 1, generator=generator)[:8] + 1
    ).reshape(4, 2)
    extra_block_table = (
        torch.randperm(compressed_pages - 1, generator=generator)[:16] + 1
    ).reshape(4, 4)
    block_table[2, 1] = -1
    extra_block_table[2, 2:] = torch.tensor([compressed_pages, -1])
    for name, rows in (
        ("indices_in_kvcache", 2 * PAGE_SIZE),
        ("extra_indices_in_kvcache", 4 * PAGE_SIZE),
    ):
        indices = torch.randint(
            0, rows, inputs[name].shape, dtype=torch.int32, generator=generator
        )
        indices[:, :8] = torch.tensor([0, 127, 128, 255, 256, -1, -7, 2**30])
        inputs[name] = indices
    request = torch.tensor([0, 0, 2, 2, 2] + [3] * (tokens - 5))
    inputs["window_cache_slots"] = (
        block_table[request, 0] * PAGE_SIZE + torch.arange(tokens)
    ).to(torch.int32)
    return dict(
        cu_seqlens_qo=torch.tensor([0, 2, 2, 5, tokens], dtype=torch.int32),
        seqused_q=torch.tensor([1, 0, 2, tokens - 6], dtype=torch.int32),
        cache_seqlens=torch.tensor([129, 0, 256, 1], dtype=torch.int32),
        extra_cache_seqlens=torch.tensor([257, 0, 512, 127], dtype=torch.int32),
        block_table=block_table.to(torch.int32),
        extra_block_table=extra_block_table.to(torch.int32),
        topk_length=torch.tensor([64, 0, 128, 3], dtype=torch.int32),
        extra_topk_length=(torch.arange(tokens, dtype=torch.int32) * 73).remainder(
            compressed_cols + 1
        ),
    )


def _dequantize(weight, scale):
    exponents = scale.view(torch.uint8).reshape(weight.shape[0], -1).float()
    return weight.float() * torch.exp2(exponents - 127.0).repeat_interleave(32, 1)


def _rms_norm(x, gamma):
    x = x.to(torch.bfloat16).float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-20) * gamma


def _rope(x, cos, sin):
    y = x.float().clone()
    even, odd = y[..., -64::2].clone(), y[..., -63::2].clone()
    y[..., -64::2] = even * cos - odd * sin
    y[..., -63::2] = even * sin + odd * cos
    return y.to(torch.bfloat16)


def _attention(query, keys, invalid, sink):
    scores = (query.float() @ keys.transpose(1, 2)).masked_fill(
        invalid[:, None, :], -torch.inf
    )
    top = torch.maximum(scores.amax(-1, keepdim=True), sink[:, :, None])
    exp = torch.exp(scores - top)
    prob = exp / (exp.sum(-1, keepdim=True) + torch.exp(sink[:, :, None] - top))
    return (prob.to(torch.bfloat16).float() @ keys).to(torch.bfloat16)


def _flat_batches(tokens, options):
    """Requests of a flat layout: the rows of every per-request tensor (the TopK
    lengths count when they are not per token), which must all agree."""
    rows = [
        int(options[name].shape[0])
        for name in PER_REQUEST
        if options.get(name) is not None
    ]
    rows += [
        int(options[name].shape[0])
        for name in ("topk_length", "extra_topk_length")
        if options.get(name) is not None and options[name].shape[0] != tokens
    ]
    assert len(set(rows)) <= 1, rows
    return rows[0] if rows else 1


def _query_batches(tokens, options):
    """(batch, start, span, used, active) of every token: the request it belongs
    to, that request's token range and how many of them are live queries."""
    cu, used = options.get("cu_seqlens_qo"), options.get("seqused_q")
    rows = torch.arange(tokens)
    if cu is None and used is None:
        span = tokens // _flat_batches(tokens, options)
        batch = rows // span
        size = torch.full((tokens,), span)
        return batch, batch * span, size, size, torch.ones(tokens, dtype=torch.bool)
    if cu is None:
        cu = torch.arange(used.numel() + 1) * tokens // used.numel()
    batch = (rows[:, None] >= cu[1:][None, :]).sum(1).clamp(max=cu.numel() - 2)
    start = cu[batch].clamp(0, tokens)
    end = cu[batch + 1].clamp(max=tokens)
    span = torch.maximum(end - start, torch.zeros_like(start))
    used = span if used is None else torch.minimum(used[batch].clamp_min(0), span)
    return batch, start, span, used, (rows >= start) & (rows < start + used)


def _route(indices, batch, table, cache_len, topk, page, pages):
    """Physical cache rows the operator gathers for ``indices``: -1 where it
    drops one (negative, beyond the TopK or cache length, or in a page outside
    the cache)."""
    valid = indices >= 0
    if topk is not None:
        limit = topk if topk.numel() == indices.shape[0] else topk[batch]
        valid = valid & (torch.arange(indices.shape[1]) < limit[:, None])
    if cache_len is not None:
        valid = valid & (indices < cache_len[batch].clamp_min(0)[:, None])
    if table is None:
        return torch.where(valid & (indices < pages * page), indices, -1)
    valid = valid & (indices < table.shape[1] * page)
    logical = torch.where(valid, indices, 0)
    physical = table[batch[:, None], logical // page]
    found = valid & (physical >= 0) & (physical < pages)
    return torch.where(found, physical * page + logical % page, -1)


def _reference(inputs, options=None):
    options = options or {}
    tokens = inputs["hidden_states"].shape[0]
    heads = inputs["attn_sink"].shape[1]
    cos, sin = inputs["rope_cos"], inputs["rope_sin"]
    batch, _, _, _, active = _query_batches(tokens, options)
    window, compressed = inputs["k_cache"], inputs["extra_k_cache"]

    def route(indices, cache, table, cache_len, topk):
        routed = _route(
            indices,
            batch,
            options.get(table),
            options.get(cache_len),
            options.get(topk),
            cache.shape[1],
            cache.shape[0],
        )
        return torch.where(active[:, None], routed, -1)

    window_index = route(
        inputs["indices_in_kvcache"],
        window,
        "block_table",
        "cache_seqlens",
        "topk_length",
    )
    compressed_index = route(
        inputs["extra_indices_in_kvcache"],
        compressed,
        "extra_block_table",
        "extra_cache_seqlens",
        "extra_topk_length",
    )

    hidden = inputs["hidden_states"].float()
    down = _dequantize(
        inputs["query_down_proj_weight"], inputs["query_down_proj_scale"]
    )
    up = _dequantize(inputs["query_up_proj_weight"], inputs["query_up_proj_scale"])
    kv_proj = _dequantize(inputs["kv_proj_weight"], inputs["kv_proj_scale"])
    q_down = hidden @ down.t()
    kv = hidden @ kv_proj.t()
    query = _rms_norm(q_down, inputs["query_norm_weight"])
    query = (query @ up.t()).to(torch.bfloat16).view(tokens, heads, HEAD_DIM)
    kv_normed = _rms_norm(kv, inputs["kv_norm_weight"]).to(torch.bfloat16)
    record = _rope(kv_normed, cos, sin)

    expected_window = window.clone()
    rows = window.shape[0] * window.shape[1]
    slots = inputs["window_cache_slots"][:tokens]
    written = (slots >= window.shape[1]) & (slots < rows) & active
    expected_window.reshape(-1, HEAD_DIM)[slots[written].long()] = record[written]
    written_rows = torch.zeros(rows, dtype=torch.bool)
    written_rows[slots[written].long()] = True

    def gather(cache, indices):
        rows = cache.reshape(-1, HEAD_DIM).float()[indices.clamp_min(0).long()]
        return rows.masked_fill((indices < 0)[..., None], 0.0)

    keys = torch.cat(
        (
            gather(expected_window, window_index),
            gather(compressed, compressed_index),
        ),
        dim=1,
    )
    invalid = torch.cat((window_index < 0, compressed_index < 0), dim=1)
    query = (_rope(query, cos[:, None], sin[:, None]).float() * HEAD_DIM**-0.5).to(
        torch.bfloat16
    )
    output = _attention(query, keys, invalid, inputs["attn_sink"])
    return output, expected_window, written_rows, active


def _query_info(options, tokens):
    """The sequence metadata the operator exports: (batch, start, span, used,
    offset, active, 0, 0) per token."""
    batch, start, span, used, active = _query_batches(tokens, options)
    info = torch.zeros(tokens, 8, dtype=torch.int32)
    info[:, :4] = torch.stack((batch, start, span, used), 1)
    info[:, 4] = torch.arange(tokens) - start
    info[:, 5] = active
    return info


def _assert_window_cache(actual, expected, written):
    actual_rows = actual.reshape(-1, HEAD_DIM)
    expected_rows = expected.reshape(-1, HEAD_DIM)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.bfloat16
    same = actual_rows.view(torch.int16) == expected_rows.view(torch.int16)
    stray = int((~same.all(dim=1) & ~written).sum())
    assert stray == 0, f"{stray} window-cache rows nobody wrote have changed"

    differing = ~same[written]
    share = differing.sum().item() / max(differing.numel(), 1)
    assert (
        share <= RECORD_MAX_DIFFERING
    ), f"{share:.4%} of the record elements differ (allowed {RECORD_MAX_DIFFERING:.2%})"
    if differing.any():
        delta = (actual_rows[written].float() - expected_rows[written].float()).abs()
        largest = expected_rows[written].float().abs().amax(dim=1)
        worst = (delta.amax(dim=1) / largest.clamp_min(1e-30)).max().item()
        assert worst <= RECORD_MAX_SHARE, (
            f"a record element is off by {worst:.4f} of its record's maximum "
            f"(allowed {RECORD_MAX_SHARE:.4f})"
        )


def _assert_close(out, expected, active=None):
    """Every output element of the live query rows within RTOL of the largest
    magnitude of its row plus ATOL: the rounding error of a softmax-weighted BF16
    sum scales with the row.  Padded query rows (``active`` false) have no
    specified output."""
    assert out.shape == (*expected.shape[:2], HEAD_DIM)
    assert out.dtype == torch.bfloat16
    reference = expected.float()
    share = (out.float().cpu() - reference).abs() / (
        ATOL + RTOL * reference.abs().amax(dim=2, keepdim=True)
    )
    if active is not None:
        share = share[active]
    if share.numel():
        worst = share.max().item()
        reason = f"an output element is off by {worst:.2f} of what its row allows"
        assert worst <= 1, reason


def _assert_split_matters(inputs, options):
    """A multi-request case must really depend on the split: some live token sits
    outside request 0, and the reference differs from the one with every token
    in request 0 (what an operator ignoring the request count would compute)."""
    tokens = inputs["hidden_states"].shape[0]
    batch, _, _, _, active = _query_batches(tokens, options)
    assert bool((active & (batch > 0)).any())
    one = dict(options, cu_seqlens_qo=torch.tensor([0, tokens], dtype=torch.int32))
    assert not torch.equal(_reference(inputs, one)[0], _reference(inputs, options)[0])


def _run(mega_mla, inputs, options):
    """The operator on device against the CPU reference: output and records.  The
    inputs and options stay on the CPU; what the operator saw is moved."""
    expected, expected_window, written, active = _reference(inputs, options)
    seen = dict(
        inputs={name: value.to(flaggems_vllm.device) for name, value in inputs.items()},
        options={
            name: value.to(flaggems_vllm.device) for name, value in options.items()
        },
    )
    out = mega_mla(**seen["inputs"], **seen["options"])
    torch.npu.synchronize()
    _assert_close(out, expected, active)
    _assert_window_cache(seen["inputs"]["k_cache"].cpu(), expected_window, written)
    return seen["inputs"], seen["options"], out, active


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
@pytest.mark.parametrize("tokens,heads,kv_cols", SHAPES[:1] if QUICK_MODE else SHAPES)
def test_mega_mla(tokens, heads, kv_cols):
    mega_mla = _load_mega_mla()
    assert flaggems_vllm.mega_mla is mega_mla
    inputs, _, out, _ = _run(mega_mla, _make_inputs(tokens, heads, kv_cols), {})

    again = torch.empty_like(out)
    assert mega_mla(**inputs, out=again) is again
    torch.npu.synchronize()
    assert torch.equal(again, out)


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
@pytest.mark.parametrize(
    "heads,window_cols", PAGE_CASES[:1] if QUICK_MODE else PAGE_CASES
)
def test_mega_mla_small_pages(heads, window_cols):
    """Page size 64 with a window width that is not a multiple of the KV block: the window and the
    compressed records then share a block, and the workspace has to hold that extra block.
    """
    mega_mla = _load_mega_mla()
    inputs = _make_inputs(
        64, heads, window_cols + 576, page=64, window_cols=window_cols
    )
    _run(mega_mla, inputs, {})


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
@pytest.mark.parametrize("kind", TOPK_LENGTHS[:1] if QUICK_MODE else TOPK_LENGTHS)
def test_mega_mla_topk_lengths(kind):
    mega_mla = _load_mega_mla()
    inputs = _make_inputs(16, 16, 640)
    _run(mega_mla, inputs, _topk_options(inputs, kind))


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
@pytest.mark.parametrize(
    "heads,tokens,batches,lengths", PAGED_CASES[:1] if QUICK_MODE else PAGED_CASES
)
def test_mega_mla_paged(heads, tokens, batches, lengths):
    mega_mla = _load_mega_mla()
    inputs = _make_inputs(tokens, heads, 640, 1 + 2 * batches, 1 + 4 * batches)
    options = _paged_options(inputs, batches, lengths, torch.Generator().manual_seed(5))
    _run(mega_mla, inputs, options)
    if batches > 1:
        _assert_split_matters(inputs, options)


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
@pytest.mark.parametrize("heads", PACKED_HEADS[:1] if QUICK_MODE else PACKED_HEADS)
def test_mega_mla_packed(heads):
    mega_mla = _load_mega_mla()
    tokens = 16
    inputs = _make_inputs(tokens, heads, 640, 9, 17)
    options = _packed_options(inputs, torch.Generator().manual_seed(5))
    seen, seen_options, out, active = _run(mega_mla, inputs, options)
    assert not bool(active.all())

    exported, metadata = mega_mla(**seen, **seen_options, return_sequence_metadata=True)
    torch.npu.synchronize()
    assert torch.equal(exported, out)
    assert torch.equal(metadata.query_info.cpu(), _query_info(options, tokens))
    spans = {
        name: value
        for name, value in seen_options.items()
        if name not in ("cu_seqlens_qo", "seqused_q")
    }
    reused = mega_mla(**seen, **spans, sequence_metadata=metadata)
    torch.npu.synchronize()
    _assert_close(reused, _reference(inputs, options)[0], active)
    again, metadata = mega_mla(
        **seen, **spans, sequence_metadata=metadata, return_sequence_metadata=True
    )
    torch.npu.synchronize()
    assert torch.equal(again, out)
    assert torch.equal(metadata.query_info.cpu(), _query_info(options, tokens))

    before = seen["k_cache"].clone()
    seen_options["seqused_q"].zero_()
    mega_mla(**seen, **seen_options)
    torch.npu.synchronize()
    unchanged = torch.equal(seen["k_cache"], before)
    assert unchanged, "records of padded query rows were written"
    seen_options["seqused_q"].copy_(options["seqused_q"].to(out.device))
    restored = mega_mla(**seen, **seen_options)
    torch.npu.synchronize()
    assert torch.equal(restored, out)


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
@pytest.mark.parametrize(
    "tokens,lengths", SEQUSED_LENGTHS[:1] if QUICK_MODE else SEQUSED_LENGTHS
)
def test_mega_mla_seqused(tokens, lengths):
    mega_mla = _load_mega_mla()
    inputs = _make_inputs(tokens, 16, 640)
    options = dict(seqused_q=torch.tensor(lengths, dtype=torch.int32))
    _run(mega_mla, inputs, options)


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
def test_mega_mla_cu_seqlens():
    """cu_seqlens_qo alone: every token of each request (an empty one included)
    is a live query."""
    mega_mla = _load_mega_mla()
    inputs = _make_inputs(16, 16, 640)
    options = dict(cu_seqlens_qo=torch.tensor([0, 2, 2, 7, 16], dtype=torch.int32))
    *_, active = _run(mega_mla, inputs, options)
    assert bool(active.all())


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
@pytest.mark.parametrize("lengths", CACHE_LENGTHS[:1] if QUICK_MODE else CACHE_LENGTHS)
def test_mega_mla_cache_lengths(lengths):
    mega_mla = _load_mega_mla()
    inputs = _make_inputs(16, 16, 640)
    options = _cache_length_options(
        inputs, lengths, 2, torch.Generator().manual_seed(5), low=PAGE_SIZE
    )
    _run(mega_mla, inputs, options)
    _assert_split_matters(inputs, options)


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
def test_mega_mla_rejects_mismatched_requests():
    """A block table without its pair, per-request tensors of different request
    counts, a flat token count the request count does not divide and
    per-request tensors shorter than the requests of cu_seqlens_qo or of
    reused metadata are refused."""
    mega_mla = _load_mega_mla()
    from flaggems_vllm.runtime.backend._ascend.ops.mega_mla import QueryMetadata

    inputs = {
        name: value.to(flaggems_vllm.device)
        for name, value in _make_inputs(16, 16, 640).items()
    }

    def i32(shape):
        return torch.zeros(shape, dtype=torch.int32, device=flaggems_vllm.device)

    tables = dict(block_table=i32((2, 4)), extra_block_table=i32((2, 4)))
    for options in (
        dict(block_table=i32((2, 4))),
        dict(extra_block_table=i32((2, 4))),
        dict(**tables, cache_seqlens=i32((3,))),
        dict(block_table=i32((3, 4)), extra_block_table=i32((3, 4))),
        dict(**tables, cu_seqlens_qo=i32((4,))),
    ):
        with pytest.raises(ValueError):
            mega_mla(**inputs, **options)
    metadata = QueryMetadata(i32((16, 8)), 16, 2)
    with pytest.raises(ValueError):
        mega_mla(
            **inputs,
            sequence_metadata=metadata,
            block_table=i32((1, 4)),
            extra_block_table=i32((1, 4)),
        )


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
def test_mega_mla_shares_scratch():
    """Token counts up to the next power of two share the scratch tensors and stay
    correct one after the other; the next bucket gets scratch of its own."""
    mega_mla = _load_mega_mla()
    from flaggems_vllm.runtime.backend._ascend.ops.mega_mla import MegaMlaWorkspace

    dev = flaggems_vllm.device
    names = (
        "query_down_proj_weight",
        "kv_proj_weight",
        "query_up_proj_weight",
        "query_down_proj_scale",
        "kv_proj_scale",
        "query_up_proj_scale",
    )
    first = _make_inputs(72, 16, 640)
    workspace = MegaMlaWorkspace(*(first[name].to(dev) for name in names), heads=16)
    outputs = {}
    for tokens in (72, 128, 129, 72):
        inputs = _make_inputs(tokens, 16, 640)
        inputs.update({name: first[name] for name in names})
        expected, _, _, active = _reference(inputs, {})
        out = mega_mla(
            **{name: value.to(dev) for name, value in inputs.items()},
            workspace=workspace,
        )
        torch.npu.synchronize()
        _assert_close(out, expected, active)
        if tokens in outputs:
            assert torch.equal(out, outputs[tokens]), "changed after another plan ran"
        outputs[tokens] = out
    plans = list(workspace._plans.values())
    assert [plan.key.tokens for plan in plans] == [72, 128, 129]
    cores = workspace.cube_cores
    assert [plan.kv.shape[1] for plan in plans] == [-(-128 // cores)] * 2 + [
        -(-256 // cores)
    ]
    assert plans[0].kv.data_ptr() == plans[1].kv.data_ptr() != plans[2].kv.data_ptr()
