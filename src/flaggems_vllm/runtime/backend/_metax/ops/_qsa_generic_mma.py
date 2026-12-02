# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
#
# Reverse MMA and paired online-softmax adapted from MetaX-MACA/vLLM-metax v0.29.0:
# https://github.com/MetaX-MACA/vLLM-metax/blob/v0.29.0/vllm_metax/models/qwen4_exp/metax/ops/qsa.py

import torch
import triton
import triton.language as tl

from . import _qsa_vendor_triton
from ._qsa_subpages import _check_inputs, apply_output_gate

# These floors are benchmark options. The normal launch uses the vendor split policy.
_LONG_SPLIT_FLOOR = 1


@triton.jit
def _score_tile(
    k,
    indices,
    table,
    q,
    row,
    request,
    count,
    tile,
    active,
    kv_head,
    k_page,
    k_token,
    k_head,
    v_page,
    v_token,
    index_row,
    table_row,
    nrequests,
    npages,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    TAIL: tl.constexpr,
    SHARED_STRIDES: tl.constexpr,
):
    columns = tile * 16 + tl.arange(0, 16)
    valid = active
    if TAIL:
        valid = valid & (columns < count)
    logical = tl.load(indices + row * index_row + columns, valid, other=-1)
    logical_page = tl.maximum(logical, 0) // PAGE
    pos = tl.maximum(logical, 0) % PAGE
    req_valid = (request >= 0) & (request < nrequests)
    valid = valid & req_valid & (logical >= 0) & (logical_page < TABLE_WIDTH)
    physical_page = tl.load(table + request * table_row + logical_page, valid, other=-1)
    valid = valid & (physical_page >= 0) & (physical_page < npages)
    physical_page = tl.maximum(physical_page, 0).to(tl.int64)
    k_offset = physical_page * k_page + pos * k_token
    if SHARED_STRIDES:
        v_offset = k_offset
    else:
        v_offset = physical_page * v_page + pos * v_token
    d = tl.arange(0, DIM)
    keys = tl.load(
        k + k_offset[:, None] + kv_head * k_head + d[None, :],
        valid[:, None],
        other=0.0,
    )
    scale: tl.constexpr = DIM**-0.5 * 1.4426950408889634
    scores = tl.trans(tl.dot(keys, tl.trans(q))) * scale
    return tl.where(valid[None, :], scores, -1.0e20), valid, v_offset


@triton.jit
def _pv(
    v, offsets, kv_head, v_head, valid, scores, maximum, accumulator, DIM: tl.constexpr
):
    d = tl.arange(0, DIM)
    weights = tl.where(valid[None, :], tl.exp2(scores - maximum[:, None]), 0.0)
    values = tl.load(
        v + offsets[:, None] + kv_head * v_head + d[None, :],
        valid[:, None],
        other=0.0,
    )
    result = tl.dot(
        tl.trans(values),
        tl.trans(weights.to(values.dtype)),
        acc=tl.trans(accumulator),
    )
    return tl.trans(result), tl.sum(weights, 1)


@triton.jit
def _update(
    q,
    k,
    v,
    indices,
    table,
    row,
    request,
    count,
    first,
    second,
    second_active,
    kv_head,
    k_page,
    k_token,
    k_head,
    v_page,
    v_token,
    v_head,
    index_row,
    table_row,
    nrequests,
    npages,
    maximum,
    denom,
    accum,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    TAIL: tl.constexpr,
    SHARED_STRIDES: tl.constexpr,
    PAIRED: tl.constexpr,
):
    score0, valid0, v0 = _score_tile(
        k,
        indices,
        table,
        q,
        row,
        request,
        count,
        first,
        True,
        kv_head,
        k_page,
        k_token,
        k_head,
        v_page,
        v_token,
        index_row,
        table_row,
        nrequests,
        npages,
        PAGE,
        TABLE_WIDTH,
        DIM,
        TAIL,
        SHARED_STRIDES,
    )
    new_max = tl.maximum(maximum, tl.max(score0, 1))
    if PAIRED:
        score1, valid1, v1 = _score_tile(
            k,
            indices,
            table,
            q,
            row,
            request,
            count,
            second,
            second_active,
            kv_head,
            k_page,
            k_token,
            k_head,
            v_page,
            v_token,
            index_row,
            table_row,
            nrequests,
            npages,
            PAGE,
            TABLE_WIDTH,
            DIM,
            False,
            SHARED_STRIDES,
        )
        new_max = tl.maximum(new_max, tl.max(score1, 1))
    alpha = tl.exp2(maximum - new_max)
    accum, mass0 = _pv(
        v, v0, kv_head, v_head, valid0, score0, new_max, accum * alpha[:, None], DIM
    )
    denom = denom * alpha + mass0
    if PAIRED:
        accum, mass1 = _pv(v, v1, kv_head, v_head, valid1, score1, new_max, accum, DIM)
        denom = denom + mass1
    return new_max, denom, accum


@triton.jit(do_not_specialize=["rows", "nrequests"])
def _generic_mma(
    q,
    k,
    v,
    indices,
    table,
    requests,
    out,
    gate,
    partial,
    lse,
    rows,
    q_row,
    q_head,
    k_page,
    k_token,
    k_head,
    v_page,
    v_token,
    v_head,
    out_row,
    out_head,
    index_row,
    table_row,
    nrequests,
    npages,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    HEADS: tl.constexpr,
    HEADS_PER_KV: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    SHARED_STRIDES: tl.constexpr,
    SPLITS: tl.constexpr,
    PAIRED: tl.constexpr,
    GATED: tl.constexpr,
):
    row = tl.program_id(0)
    stream = tl.program_id(1)
    split = tl.program_id(2)
    kv_head = stream // HEAD_GROUPS
    relative_head = (stream % HEAD_GROUPS) * 16 + tl.arange(0, 16)
    head = kv_head * HEADS_PER_KV + relative_head
    active_head = relative_head < HEADS_PER_KV
    d = tl.arange(0, DIM)
    request = tl.load(requests + row)
    count = tl.load(indices + row * index_row + WIDTH)
    count = tl.minimum(tl.maximum(count, 0), WIDTH)
    query = tl.load(
        q + row * q_row + head[:, None] * q_head + d[None, :],
        active_head[:, None],
        other=0.0,
    )
    maximum = tl.full((16,), -1.0e20, tl.float32)
    denom = tl.zeros((16,), tl.float32)
    accum = tl.zeros((16, DIM), tl.float32)

    full = count // 16
    if (split == 0) & (count % 16 != 0):
        maximum, denom, accum = _update(
            query,
            k,
            v,
            indices,
            table,
            row,
            request,
            count,
            full,
            0,
            False,
            kv_head,
            k_page,
            k_token,
            k_head,
            v_page,
            v_token,
            v_head,
            index_row,
            table_row,
            nrequests,
            npages,
            maximum,
            denom,
            accum,
            PAGE,
            TABLE_WIDTH,
            DIM,
            True,
            SHARED_STRIDES,
            False,
        )
    step: tl.constexpr = (2 if PAIRED else 1) * SPLITS
    for rank in range(split, full, step):
        tile = full - 1 - rank
        maximum, denom, accum = _update(
            query,
            k,
            v,
            indices,
            table,
            row,
            request,
            count,
            tile,
            tile - SPLITS,
            rank + SPLITS < full,
            kv_head,
            k_page,
            k_token,
            k_head,
            v_page,
            v_token,
            v_head,
            index_row,
            table_row,
            nrequests,
            npages,
            maximum,
            denom,
            accum,
            PAGE,
            TABLE_WIDTH,
            DIM,
            False,
            SHARED_STRIDES,
            PAIRED,
        )
    result = accum / tl.where(denom > 0, denom, 1.0)[:, None]
    if SPLITS == 1:
        dst = out + row * out_row + head[:, None] * out_head + d[None, :]
        if GATED:
            logits = tl.load(
                gate + (row * HEADS + head[:, None]) * DIM + d[None, :],
                active_head[:, None],
                other=0.0,
            ).to(tl.float32)
            result = result.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(logits)
        tl.store(dst, result, active_head[:, None])
    else:
        flat_head = (split.to(tl.int64) * rows + row) * HEADS + head
        tl.store(
            partial + flat_head[:, None] * DIM + d[None, :],
            result,
            active_head[:, None],
        )
        norm = tl.where(denom > 0, maximum + tl.log2(denom), -float("inf"))
        tl.store(lse + flat_head, norm, active_head)


@triton.jit(do_not_specialize=["rows"])
def _merge_mma(
    partial,
    lse,
    out,
    gate,
    rows,
    out_row,
    out_head,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    S: tl.constexpr,
    GATED: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    splits = tl.arange(0, S)
    dims = tl.arange(0, DIM)
    flat_head = (splits.to(tl.int64) * rows + row) * HEADS + head
    norms = tl.load(lse + flat_head, splits < SPLITS, other=-float("inf"))
    maximum = tl.max(norms, 0)
    weights = tl.exp2(norms - tl.where(maximum > -float("inf"), maximum, 0.0))
    values = tl.load(
        partial + flat_head[:, None] * DIM + dims[None, :],
        splits[:, None] < SPLITS,
        other=0.0,
    )
    denom = tl.sum(weights, 0)
    result = tl.sum(values * weights[:, None], 0) / tl.where(denom > 0, denom, 1.0)
    if GATED:
        logits = tl.load(gate + (row * HEADS + head) * DIM + dims).to(tl.float32)
        result = result.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(logits)
    tl.store(out + row * out_row + head * out_head + dims, result)


def _run_attention(
    q,
    k_cache,
    v_cache,
    logical_indices,
    block_table,
    token_to_req,
    use_prefill_config,
    out=None,
    compress_ratio=None,
    selection_count_hint=None,
    *,
    output_gate=None,
):
    _check_inputs(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)
    rows, heads, dim = q.shape
    kv_heads = k_cache.shape[2]
    heads_per_kv = heads // kv_heads
    # Keep the measured 194 path when its grouped layout and scheduling hint
    # are explicit. Without a hint, the generic MMA path uses the device count.
    known_grouped = (
        compress_ratio == 4
        and output_gate is None
        and selection_count_hint is not None
        and k_cache.shape[1] % 4 == 0
    )
    if known_grouped or dim != 256 or heads_per_kv < 2:
        result = _qsa_vendor_triton.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            out,
            compress_ratio,
            selection_count_hint,
        )
        return (
            apply_output_gate(result, output_gate)
            if output_gate is not None
            else result
        )

    if out is None:
        out = torch.empty_like(q)
    if not rows:
        return out

    width = logical_indices.shape[1] - 1
    head_groups = triton.cdiv(heads_per_kv, 16)
    streams = kv_heads * head_groups
    _, _, tiles, splits = _qsa_vendor_triton._select_config(
        rows,
        streams,
        use_prefill_config,
        width,
        backend="mma",
        selection_count_hint=selection_count_hint,
    )
    if rows >= 4096:
        splits = min(tiles, max(splits, _LONG_SPLIT_FLOOR))
    partial = lse = out
    if splits > 1:
        partial = torch.empty(
            (splits, rows, heads, dim), device=q.device, dtype=torch.float32
        )
        lse = torch.empty((splits, rows, heads), device=q.device, dtype=torch.float32)

    gate = out if output_gate is None else output_gate
    width_for_policy = (
        width if selection_count_hint is None else min(width, selection_count_hint)
    )
    _generic_mma[(rows, streams, splits)](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out,
        gate,
        partial,
        lse,
        rows,
        *q.stride()[:2],
        *k_cache.stride()[:3],
        *v_cache.stride()[:3],
        *out.stride()[:2],
        logical_indices.stride(0),
        block_table.stride(0),
        block_table.shape[0],
        k_cache.shape[0],
        WIDTH=width,
        PAGE=k_cache.shape[1],
        TABLE_WIDTH=block_table.shape[1],
        DIM=dim,
        HEADS=heads,
        HEADS_PER_KV=heads_per_kv,
        HEAD_GROUPS=head_groups,
        SHARED_STRIDES=k_cache.stride()[:2] == v_cache.stride()[:2],
        SPLITS=splits,
        PAIRED=width_for_policy >= 1024 or rows * width_for_policy >= 400_000,
        GATED=output_gate is not None,
        num_warps=2,
        num_stages=1,
    )
    if splits > 1:
        _merge_mma[(rows, heads)](
            partial,
            lse,
            out,
            gate,
            rows,
            *out.stride()[:2],
            HEADS=heads,
            DIM=dim,
            SPLITS=splits,
            S=triton.next_power_of_2(splits),
            GATED=output_gate is not None,
            num_warps=_qsa_vendor_triton._merge_warps(splits),
            num_stages=1,
        )
    return out


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    compress_ratio: int | None = None,
    selection_count_hint: int | None = None,
) -> torch.Tensor:
    """MetaX BF16 small operator with vendor-compatible signature."""
    return _run_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        compress_ratio,
        selection_count_hint,
    )
