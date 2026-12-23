# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)

_PAGE = 64
_QUERY_HEADS = 8
_QUERIES_PER_PACK = 4
_PACK_HEADS = _QUERIES_PER_PACK * _QUERY_HEADS
_QK = 576
_VALUE = 512
_TOPK = 2048
_CONTEXTS = (2560, 3072, 3584, 4096)
_MAX_SCORE_ELEMENTS = 8 * 1024**2


@triton.jit
def _clear_union(words, counts, nwords, ncounts, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(words + i, 0, i < nwords)
    tl.store(counts + i, 0, i < ncounts)


@triton.jit
def _mark_selected_slots(
    indices,
    table,
    requests,
    query_rows,
    words,
    counts,
    first_pack,
    rows,
    num_requests,
    table_width,
    num_pages,
    CONTEXT: tl.constexpr,
    TOPK: tl.constexpr,
):
    local_pack = tl.program_id(0)
    slot = tl.program_id(1)
    pack = first_pack + local_pack.to(tl.int64)
    query = tl.load(query_rows + pack * 4 + slot)
    request = tl.load(requests + pack)
    if (query >= 0) & (query < rows) & (request >= 0) & (request < num_requests):
        order = tl.arange(0, TOPK)
        token = tl.load(indices + query.to(tl.int64) * TOPK + order)
        logical_page = tl.maximum(token, 0) // 64
        addressable = (token >= 0) & (logical_page < table_width)
        # Count addressable entries and consume that many original slots.
        prefix = tl.sum(addressable.to(tl.int32), 0)
        keep = addressable & (order < prefix) & (token < CONTEXT)
        block = tl.load(
            table + request.to(tl.int64) * table_width + logical_page, keep, other=-1
        )
        keep &= (block >= 0) & (block < num_pages)
        position = tl.where(keep, token, 0)
        tl.atomic_or(
            words + local_pack * (CONTEXT // 32) + position // 32,
            1 << (position % 32),
            keep,
            sem="relaxed",
        )
        tl.atomic_add(
            counts + (local_pack * 4 + slot) * CONTEXT + position,
            1,
            keep,
            sem="relaxed",
        )


@triton.jit
def _compact_page_qk(
    q,
    kv,
    table,
    requests,
    query_rows,
    words,
    scores,
    first_pack,
    rows,
    table_width,
    CONTEXT: tl.constexpr,
):
    page = tl.program_id(0)
    local_pack = tl.program_id(1)
    pack = first_pack + local_pack.to(tl.int64)
    positions = tl.arange(0, 128)
    bits = tl.load(words + local_pack * (CONTEXT // 32) + page * 4 + positions // 32)
    selected = ((bits.to(tl.uint32) >> (positions % 32)) & 1) != 0
    nselected = tl.sum(selected.to(tl.int32), 0)
    if nselected > 0:
        if nselected == 128:
            compact = positions
        else:
            compact = tl.sort(tl.where(selected, positions, 128), descending=False)

        h = tl.arange(0, 32)
        lane = tl.arange(0, 16)
        feat = tl.arange(0, 256)
        rope = tl.arange(0, 64)
        request = tl.load(requests + pack)
        query = tl.load(query_rows + pack * 4 + h // 8)
        real = (query >= 0) & (query < rows)
        query_ptr = q + (tl.maximum(query, 0).to(tl.int64) * 8 + h % 8)[:, None] * 576
        q0 = tl.load(query_ptr + feat[None, :], real[:, None], other=0)
        q1 = tl.load(query_ptr + 256 + feat[None, :], real[:, None], other=0)
        qr = tl.load(query_ptr + 512 + rope[None, :], real[:, None], other=0)

        for tile in range(tl.cdiv(nselected, 16)):
            order = tile * 16 + lane
            valid = order < nselected
            token = page * 128 + tl.gather(compact, order, 0)
            block = tl.load(
                table + request.to(tl.int64) * table_width + token // 64, valid, other=0
            )
            addr = block.to(tl.int64) * 64 + token % 64
            key = kv + addr[None, :] * 576
            k0 = tl.load(key + feat[:, None], valid[None, :], other=0)
            score = tl.dot(q0, k0, out_dtype=tl.float32)
            k1 = tl.load(key + 256 + feat[:, None], valid[None, :], other=0)
            score = tl.dot(q1, k1, score, out_dtype=tl.float32)
            kr = tl.load(key + 512 + rope[:, None], valid[None, :], other=0)
            score = tl.dot(qr, kr, score, out_dtype=tl.float32)
            dst = (local_pack * 32 + h[:, None]) * CONTEXT + token[None, :]
            tl.store(scores + dst, score, real[:, None] & valid[None, :])


@triton.jit
def _counted_spatial_pv(
    kv,
    table,
    requests,
    query_rows,
    words,
    counts,
    scores,
    sink,
    output,
    maxima,
    lses,
    first_pack,
    rows,
    table_width,
    CONTEXT: tl.constexpr,
    SCALE: tl.constexpr,
    HAVE_SINK: tl.constexpr,
):
    local_pack = tl.program_id(0)
    feature = tl.program_id(1)
    pack = first_pack + local_pack.to(tl.int64)
    h = tl.arange(0, 32)
    lane = tl.arange(0, 64)
    d = feature * 128 + tl.arange(0, 128)
    request = tl.load(requests + pack)
    query = tl.load(query_rows + pack * 4 + h // 8)
    real = (query >= 0) & (query < rows)
    head = h % 8
    acc = tl.zeros((32, 128), tl.float32)
    maximum = tl.full((32,), -float("inf"), tl.float32)
    denominator = tl.zeros((32,), tl.float32)

    for page in range(CONTEXT // 64):
        token = page * 64 + lane
        hits = tl.load(
            counts + ((local_pack * 4 + h // 8) * CONTEXT)[:, None] + token[None, :]
        )
        if tl.sum(tl.sum(hits, 1), 0) != 0:
            # A nonempty count establishes a valid request and block-table entry.
            block = tl.load(table + request.to(tl.int64) * table_width + page)
            active = (hits > 0) & real[:, None]
            score = tl.load(
                scores + ((local_pack * 32 + h) * CONTEXT)[:, None] + token[None, :],
                active,
                other=0,
            )
            score = tl.where(active, score * SCALE, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(score, 1))
            anchor = tl.where(next_max == -float("inf"), 0.0, next_max)
            weight = tl.exp(score - anchor[:, None]) * hits.to(tl.float32)
            correction = tl.exp(maximum - anchor)
            denominator = denominator * correction + tl.sum(weight, 1)
            addr = block.to(tl.int64) * 64 + lane
            # The pack bitmap already records which value slots are needed.
            bits = tl.load(words + local_pack * (CONTEXT // 32) + token // 32)
            need = ((bits.to(tl.uint32) >> (token % 32)) & 1) != 0
            v = tl.load(kv + addr[:, None] * 576 + d[None, :], need[:, None], other=0)
            acc = tl.dot(
                weight.to(tl.bfloat16),
                v,
                acc * correction[:, None],
                out_dtype=tl.float32,
            )
            maximum = next_max

    active = maximum != -float("inf")
    lse = maximum + tl.log(denominator)
    index = query.to(tl.int64) * 8 + head
    if feature == 0:
        tl.store(maxima + index, maximum, real)
        tl.store(lses + index, tl.where(active, lse, float("inf")), real)
    if HAVE_SINK:
        s = tl.load(sink + head)
        safe_max = tl.where(active, maximum, 0.0)
        safe_sink = tl.where(s == float("inf"), 0.0, s)
        anchor = tl.maximum(safe_sink, safe_max)
        kv_weight = tl.exp(safe_max - anchor)
        factor = kv_weight / (denominator * kv_weight + tl.exp(safe_sink - anchor))
        factor = tl.where(s == float("inf"), 0.0, factor)
    else:
        factor = 1.0 / denominator
    result = tl.where(active[:, None], acc * factor[:, None], 0.0)
    tl.store(output + index[:, None] * 512 + d[None, :], result, real[:, None])


@lru_cache(maxsize=None)
def _is_c550(device):
    return "c550" in torch.cuda.get_device_name(device).lower()


def flash_mla_sparse_spatial_prefill(
    q,
    kv_cache,
    block_table,
    pack_request_ids,
    pack_query_rows,
    topk_indices,
    sm_scale,
    attn_sink=None,
    *,
    context_bound,
    out=None,
    workspace=None,
):
    """Compute C550 BF16 sparse MLA prefill by sharing selected pages within packs.

    Inputs are contiguous and on the same device. BF16 Q[rows, 8, 576]
    and KV[pages, 64, 576] (or [pages, 64, 1, 576]) contain finite
    activations. The int32 block table maps each request's logical pages
    to physical pages. Int32 pack_request_ids[packs] names one request
    per pack and int32 pack_query_rows[packs, 4] lists its query rows.
    The caller must ensure that removing -1 padding leaves a permutation
    of range(rows) across all packs. This is unchecked to avoid a device
    sync. Violations have undefined behavior. Duplicate rows can race,
    and missing rows leave their output and statistics uninitialized or stale.

    Int32 topk_indices[rows, 2048] contains ordered causal logical slots.
    Each row consumes its original prefix of length equal to the count of
    nonnegative indices addressable by the block table. Holes, out-of-context
    tokens and invalid physical pages are masked inside the prefix.
    Repeated slots contribute according to their per-query multiplicity.
    Context bounds are 2560, 3072, 3584 and 4096 and sm_scale is 1/16.

    Returns BF16 output[rows, 8, 512] and natural-scale FP32 maximum and
    LSE[rows, 8]. Invalid requests and empty attention rows yield zero,
    -inf maximum and +inf LSE. The optional FP32 sink[8] changes output only.

    The denominator uses FP32 weights. The value product rounds each
    exp(score - anchor) * multiplicity to BF16. For normal weights rounded
    to nearest, this cast alone contributes at most 2**-8 times the
    attention-weighted mean absolute value per output component.
    Cancellation can make the relative output error larger.

    out may supply three output buffers. Optional workspace is a tuple of
    flat int32 words and counts and FP32 scores, sized for at least one
    pack with context_bound // 32, 4 * context_bound and 32 * context_bound
    elements respectively. Buffers must not overlap each other or the inputs.
    The caller may reuse them on the same stream.
    """
    logger.debug("GEMS FLASH_MLA_SPARSE_SPATIAL_PREFILL")
    if runtime.device.vendor_name != "metax" or not q.is_cuda or not _is_c550(q.device):
        raise NotImplementedError("MetaX C550 is required")

    rows = q.shape[0] if q.ndim else 0
    packs = pack_request_ids.numel()
    if not (
        q.shape == (rows, _QUERY_HEADS, _QK)
        and kv_cache.ndim in (3, 4)
        and kv_cache.shape[1:] in ((_PAGE, _QK), (_PAGE, 1, _QK))
        and 0 < kv_cache.shape[0] < (2**31 // _PAGE)
        and block_table.ndim == 2
        and min(block_table.shape) > 0
        and pack_request_ids.ndim == 1
        and packs >= triton.cdiv(rows, _QUERIES_PER_PACK)
        and pack_query_rows.shape == (packs, _QUERIES_PER_PACK)
        and topk_indices.shape == (rows, _TOPK)
        and isinstance(context_bound, int)
        and context_bound in _CONTEXTS
        and isinstance(sm_scale, float)
        and sm_scale == 0.0625
        and (attn_sink is None or attn_sink.shape == (_QUERY_HEADS,))
    ):
        raise ValueError(
            "Unsupported spatial sparse MLA prefill shapes, context or scale"
        )

    def matches(tensor, dtype):
        return (
            tensor.dtype == dtype
            and tensor.is_contiguous()
            and tensor.device == q.device
        )

    ints = (block_table, pack_request_ids, pack_query_rows, topk_indices)
    if not (
        all(matches(t, torch.bfloat16) for t in (q, kv_cache))
        and all(matches(t, torch.int32) for t in ints)
        and (attn_sink is None or matches(attn_sink, torch.float32))
    ):
        raise ValueError(
            "Expected contiguous prefill inputs with matching devices and dtypes"
        )

    output_shape = (rows, _QUERY_HEADS, _VALUE)
    stats_shape = (rows, _QUERY_HEADS)
    if out is None:
        output = torch.empty(output_shape, dtype=q.dtype, device=q.device)
        maxima = torch.empty(stats_shape, dtype=torch.float32, device=q.device)
        lses = torch.empty_like(maxima)
    else:
        output, maxima, lses = out
        if not (
            output.shape == output_shape
            and matches(output, q.dtype)
            and all(
                t.shape == stats_shape and matches(t, torch.float32)
                for t in (maxima, lses)
            )
        ):
            raise ValueError("Invalid spatial sparse MLA prefill outputs")

    if rows == 0:
        return output, maxima, lses

    width = context_bound
    words_per_pack = width // 32
    counts_per_pack = _QUERIES_PER_PACK * width
    scores_per_pack = _PACK_HEADS * width
    max_wave = min(packs, _MAX_SCORE_ELEMENTS // scores_per_pack)
    if workspace is None:
        wave = max_wave
        words = torch.empty(
            (wave * words_per_pack,), dtype=torch.int32, device=q.device
        )
        counts = torch.empty(
            (wave * counts_per_pack,), dtype=torch.int32, device=q.device
        )
        scores = torch.empty(
            (wave * scores_per_pack,), dtype=torch.float32, device=q.device
        )
    else:
        words, counts, scores = workspace
        if not (
            all(t.ndim == 1 and matches(t, torch.int32) for t in (words, counts))
            and scores.ndim == 1
            and matches(scores, torch.float32)
        ):
            raise ValueError("Invalid spatial sparse MLA prefill workspace layout")
        wave = min(
            max_wave,
            words.numel() // words_per_pack,
            counts.numel() // counts_per_pack,
            scores.numel() // scores_per_pack,
        )
        if wave == 0:
            raise ValueError("Spatial sparse MLA prefill workspace must cover one pack")

    if out is not None or workspace is not None:
        inputs = (q, kv_cache, *ints)
        if attn_sink is not None:
            inputs = (*inputs, attn_sink)
        occupied = [
            (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in inputs
        ]
        for t in (output, maxima, lses, words, counts, scores):
            start = t.data_ptr()
            end = start + t.numel() * t.element_size()
            if any(start < hi and lo < end for lo, hi in occupied):
                raise ValueError("Spatial sparse MLA prefill buffers must not overlap")
            occupied.append((start, end))

    nrequests, table_width = block_table.shape
    num_pages = kv_cache.shape[0]
    with torch.cuda.device(q.device):
        for first in range(0, packs, wave):
            active = min(wave, packs - first)
            ncounts = active * counts_per_pack
            _clear_union[(triton.cdiv(ncounts, 512),)](
                words, counts, active * words_per_pack, ncounts, 512, num_warps=4
            )
            _mark_selected_slots[(active, _QUERIES_PER_PACK)](
                topk_indices,
                block_table,
                pack_request_ids,
                pack_query_rows,
                words,
                counts,
                first,
                rows,
                nrequests,
                table_width,
                num_pages,
                width,
                _TOPK,
                num_warps=4,
                num_stages=1,
            )
            _compact_page_qk[(width // 128, active)](
                q,
                kv_cache,
                block_table,
                pack_request_ids,
                pack_query_rows,
                words,
                scores,
                first,
                rows,
                table_width,
                width,
                num_warps=2,
                num_stages=1,
            )
            _counted_spatial_pv[(active, _VALUE // 128)](
                kv_cache,
                block_table,
                pack_request_ids,
                pack_query_rows,
                words,
                counts,
                scores,
                attn_sink,
                output,
                maxima,
                lses,
                first,
                rows,
                table_width,
                width,
                sm_scale,
                attn_sink is not None,
                num_warps=4,
                num_stages=1,
            )
    return output, maxima, lses
