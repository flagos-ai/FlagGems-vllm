# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
#
# FMA, reverse MMA, split-K/merge and scheduling ported from:
# https://github.com/MetaX-MACA/vLLM-metax/blob/v0.29.0/vllm_metax/models/qwen4_exp/metax/ops/qsa.py
"""BF16 MetaX QSA via Triton FMA or MMA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._qsa_subpages import _check_inputs


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_fma_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    table_ptr,
    req_ptr,
    partial_ptr,
    lse_ptr,
    out_ptr,
    sqr,
    sqh,
    skb,
    skt,
    skh,
    svb,
    svt,
    svh,
    sir,
    str_,
    sor,
    soh,
    num_rows,
    cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    TILES: tl.constexpr,
    BN: tl.constexpr,
    GROUPS: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    GQA_GROUP_SIZE: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    HEADS_PER_STREAM: tl.constexpr,
    SHARED_KV_PAGE_STRIDE: tl.constexpr,
    GROUPED_TOKENS: tl.constexpr,
):
    """FMA backend serving query heads in groups of three.

    QSA expansion makes each group four adjacent logical tokens.  Their
    page-table entry is identical, so lookup happens once per group while K/V
    values remain token granular and the final causal group remains masked.
    A masked tail lets the same kernel cover every GQA group size.
    """
    row = tl.program_id(0)
    head_stream = tl.program_id(1)
    split = tl.program_id(2)
    kv_head = head_stream // HEAD_GROUPS
    head_group = head_stream % HEAD_GROUPS
    head0 = kv_head * GQA_GROUP_SIZE + head_group * HEADS_PER_STREAM
    req = tl.load(req_ptr + row)
    safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)
    count = tl.minimum(TOPK, tl.maximum(0, tl.load(indices_ptr + row * sir + TOPK)))
    dim = tl.arange(0, DIM)
    group_offset = tl.arange(0, GROUPS)
    within_group = tl.arange(0, 4)
    query0 = tl.load(q_ptr + row * sqr + head0 * sqh + dim).to(tl.float32)
    maximum0 = tl.full((), -1.0e20, tl.float32)
    maximum1 = tl.full((), -1.0e20, tl.float32)
    maximum2 = tl.full((), -1.0e20, tl.float32)
    denom0 = tl.full((), 0.0, tl.float32)
    denom1 = tl.full((), 0.0, tl.float32)
    denom2 = tl.full((), 0.0, tl.float32)
    acc0 = tl.zeros((DIM,), tl.float32)
    acc1 = tl.zeros((DIM,), tl.float32)
    acc2 = tl.zeros((DIM,), tl.float32)
    if HEADS_PER_STREAM > 1:
        query1 = tl.load(q_ptr + row * sqr + (head0 + 1) * sqh + dim).to(tl.float32)
    if HEADS_PER_STREAM > 2:
        query2 = tl.load(q_ptr + row * sqr + (head0 + 2) * sqh + dim).to(tl.float32)
    scale: tl.constexpr = (DIM**-0.5) * 1.4426950408889634
    tile_end = tl.minimum(TILES, tl.cdiv(count, BN))
    # Seed the first tile. Each iteration prepares the next tile's short
    # selection/page-table dependency chain before consuming current K/V.
    # This spends a few registers to overlap metadata latency without keeping
    # a second payload tile live.
    group_columns = split * BN + group_offset * 4
    columns = group_columns[:, None] + within_group[None, :]
    if GROUPED_TOKENS:
        token_base = tl.load(
            indices_ptr + row * sir + group_columns,
            mask=group_columns < count,
            other=-1,
        )
        safe_base = tl.maximum(token_base, 0)
        page = safe_base // PAGE
        base_offset = safe_base % PAGE
        group_valid = (
            (group_columns < count)
            & (token_base >= 0)
            & (req >= 0)
            & (req < num_requests)
            & (page < TABLE_WIDTH)
        )
        physical = tl.load(
            table_ptr + safe_req * str_ + tl.minimum(page, TABLE_WIDTH - 1),
            mask=group_valid,
            other=-1,
        )
        group_valid &= (physical >= 0) & (physical < cache_blocks)
        valid = group_valid[:, None] & (columns < count)
        # Preserve the one-dimensional page/offset layout for grouped tokens.
        # Expanding these before address generation makes the C500 backend
        # rebuild the gather indices in a slower two-dimensional layout.
        safe_physical = tl.maximum(physical, 0).to(tl.int64)
        token_offset = base_offset
    else:
        token = tl.load(
            indices_ptr + row * sir + columns,
            mask=columns < count,
            other=-1,
        )
        safe_token = tl.maximum(token, 0)
        page = safe_token // PAGE
        token_offset = safe_token % PAGE
        valid = (
            (columns < count)
            & (token >= 0)
            & (req >= 0)
            & (req < num_requests)
            & (page < TABLE_WIDTH)
        )
        physical = tl.load(
            table_ptr + safe_req * str_ + tl.minimum(page, TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical >= 0) & (physical < cache_blocks)
        safe_physical = tl.maximum(physical, 0).to(tl.int64)
    # The physical page must be widened before multiplying the block stride;
    # a fully int32 paged address can overflow for large caches.
    key_page_offset = safe_physical * skb
    if SHARED_KV_PAGE_STRIDE:
        value_page_offset = key_page_offset
    else:
        value_page_offset = safe_physical * svb
    for tile in tl.range(split, tile_end, SPLITS):
        next_group_columns = (tile + SPLITS) * BN + group_offset * 4
        next_columns = next_group_columns[:, None] + within_group[None, :]
        if GROUPED_TOKENS:
            next_token_base = tl.load(
                indices_ptr + row * sir + next_group_columns,
                mask=next_group_columns < count,
                other=-1,
            )
            next_safe_base = tl.maximum(next_token_base, 0)
            next_page = next_safe_base // PAGE
            next_base_offset = next_safe_base % PAGE
            next_group_valid = (
                (next_group_columns < count)
                & (next_token_base >= 0)
                & (req >= 0)
                & (req < num_requests)
                & (next_page < TABLE_WIDTH)
            )
            next_physical = tl.load(
                table_ptr + safe_req * str_ + tl.minimum(next_page, TABLE_WIDTH - 1),
                mask=next_group_valid,
                other=-1,
            )
            next_group_valid &= (next_physical >= 0) & (next_physical < cache_blocks)
            next_valid = next_group_valid[:, None] & (next_columns < count)
            next_safe_physical = tl.maximum(next_physical, 0).to(tl.int64)
            next_token_offset = next_base_offset
        else:
            next_token = tl.load(
                indices_ptr + row * sir + next_columns,
                mask=next_columns < count,
                other=-1,
            )
            next_safe_token = tl.maximum(next_token, 0)
            next_page = next_safe_token // PAGE
            next_token_offset = next_safe_token % PAGE
            next_valid = (
                (next_columns < count)
                & (next_token >= 0)
                & (req >= 0)
                & (req < num_requests)
                & (next_page < TABLE_WIDTH)
            )
            next_physical = tl.load(
                table_ptr + safe_req * str_ + tl.minimum(next_page, TABLE_WIDTH - 1),
                mask=next_valid,
                other=-1,
            )
            next_valid &= (next_physical >= 0) & (next_physical < cache_blocks)
            next_safe_physical = tl.maximum(next_physical, 0).to(tl.int64)
        next_key_page_offset = next_safe_physical * skb
        if SHARED_KV_PAGE_STRIDE:
            next_value_page_offset = next_key_page_offset
        else:
            next_value_page_offset = next_safe_physical * svb
        if GROUPED_TOKENS:
            keys = tl.load(
                k_ptr
                + key_page_offset[:, None, None]
                + (token_offset[:, None, None] + within_group[None, :, None]) * skt
                + kv_head * skh
                + dim[None, None, :],
                mask=valid[:, :, None],
                other=0,
            ).to(tl.float32)
        else:
            keys = tl.load(
                k_ptr
                + key_page_offset[:, :, None]
                + token_offset[:, :, None] * skt
                + kv_head * skh
                + dim[None, None, :],
                mask=valid[:, :, None],
                other=0,
            ).to(tl.float32)
        # Keep metadata, masks and payload in the same [group, token, dim]
        # layout. Flattening before the reductions makes the C500 backend
        # rebuild the index and page-table path in a second linear layout.
        scores0 = tl.where(
            valid,
            tl.sum(keys * query0[None, None, :], axis=2) * scale,
            -1.0e20,
        )
        if HEADS_PER_STREAM > 1:
            scores1 = tl.where(
                valid,
                tl.sum(keys * query1[None, None, :], axis=2) * scale,
                -1.0e20,
            )
        if HEADS_PER_STREAM > 2:
            scores2 = tl.where(
                valid,
                tl.sum(keys * query2[None, None, :], axis=2) * scale,
                -1.0e20,
            )
        if GROUPED_TOKENS:
            values = tl.load(
                v_ptr
                + value_page_offset[:, None, None]
                + (token_offset[:, None, None] + within_group[None, :, None]) * svt
                + kv_head * svh
                + dim[None, None, :],
                mask=valid[:, :, None],
                other=0,
            ).to(tl.float32)
        else:
            values = tl.load(
                v_ptr
                + value_page_offset[:, :, None]
                + token_offset[:, :, None] * svt
                + kv_head * svh
                + dim[None, None, :],
                mask=valid[:, :, None],
                other=0,
            ).to(tl.float32)
        # Update each head before creating the next probability vector. This
        # shortens temporary live ranges on C500 while keeping K/V shared.
        next_max0 = tl.maximum(maximum0, tl.max(tl.max(scores0, axis=1), axis=0))
        probs0 = tl.where(valid, tl.math.exp2(scores0 - next_max0), 0)
        weighted0 = tl.sum(probs0[:, :, None] * values, axis=1)
        acc0 = acc0 * tl.math.exp2(maximum0 - next_max0) + tl.sum(weighted0, axis=0)
        denom0 = denom0 * tl.math.exp2(maximum0 - next_max0) + tl.sum(
            tl.sum(probs0, axis=1), axis=0
        )
        if HEADS_PER_STREAM > 1:
            next_max1 = tl.maximum(maximum1, tl.max(tl.max(scores1, axis=1), axis=0))
            probs1 = tl.where(valid, tl.math.exp2(scores1 - next_max1), 0)
            weighted1 = tl.sum(probs1[:, :, None] * values, axis=1)
            acc1 = acc1 * tl.math.exp2(maximum1 - next_max1) + tl.sum(weighted1, axis=0)
            denom1 = denom1 * tl.math.exp2(maximum1 - next_max1) + tl.sum(
                tl.sum(probs1, axis=1), axis=0
            )
        if HEADS_PER_STREAM > 2:
            next_max2 = tl.maximum(maximum2, tl.max(tl.max(scores2, axis=1), axis=0))
            probs2 = tl.where(valid, tl.math.exp2(scores2 - next_max2), 0)
            weighted2 = tl.sum(probs2[:, :, None] * values, axis=1)
            acc2 = acc2 * tl.math.exp2(maximum2 - next_max2) + tl.sum(weighted2, axis=0)
            denom2 = denom2 * tl.math.exp2(maximum2 - next_max2) + tl.sum(
                tl.sum(probs2, axis=1), axis=0
            )
        maximum0 = next_max0
        if HEADS_PER_STREAM > 1:
            maximum1 = next_max1
        if HEADS_PER_STREAM > 2:
            maximum2 = next_max2
        token_offset = next_token_offset
        valid = next_valid
        key_page_offset = next_key_page_offset
        value_page_offset = next_value_page_offset
    partial_row = (split * num_rows + row).to(tl.int64)
    for head in range(0, HEADS_PER_STREAM):
        if head == 0:
            maximum, denom, acc = maximum0, denom0, acc0
        elif head == 1:
            maximum, denom, acc = maximum1, denom1, acc1
        else:
            maximum, denom, acc = maximum2, denom2, acc2
        has_values = denom > 0
        result = tl.where(has_values, acc / tl.maximum(denom, 1.0e-20), 0)
        output_head = head0 + head
        if SPLITS == 1:
            tl.store(
                out_ptr + row * sor + output_head * soh + dim,
                result,
            )
        else:
            tl.store(
                partial_ptr + (partial_row * NUM_QUERY_HEADS + output_head) * DIM + dim,
                result,
            )
            lse = tl.where(
                has_values,
                maximum + tl.math.log2(tl.maximum(denom, 1.0e-20)),
                -float("inf"),
            )
            tl.store(
                lse_ptr + partial_row * NUM_QUERY_HEADS + output_head,
                lse,
            )


@triton.jit
def _qsa_sparse_paged_mma_reverse_tile(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    table_ptr,
    query,
    accumulator,
    denom,
    maximum,
    row,
    kv_head,
    req,
    safe_req,
    count,
    tile,
    skb,
    skt,
    skh,
    svb,
    svt,
    svh,
    sir,
    str_,
    cache_blocks,
    num_requests,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    MASK_COUNT: tl.constexpr,
    TRANSPOSE_QK: tl.constexpr,
):
    group = tl.arange(0, 4)
    within_group = tl.arange(0, 4)
    dim = tl.arange(0, DIM)
    group_columns = tile * 16 + group * 4
    if MASK_COUNT:
        token_base = tl.load(
            indices_ptr + row * sir + group_columns,
            mask=group_columns < count,
            other=-1,
        )
    else:
        token_base = tl.load(indices_ptr + row * sir + group_columns)
    safe_base = tl.maximum(token_base, 0)
    logical_page = safe_base // PAGE
    page_offset = safe_base % PAGE
    group_valid = (
        (token_base >= 0)
        & (req >= 0)
        & (req < num_requests)
        & (logical_page < TABLE_WIDTH)
    )
    if MASK_COUNT:
        group_valid &= group_columns < count
    physical = tl.load(
        table_ptr + safe_req * str_ + tl.minimum(logical_page, TABLE_WIDTH - 1),
        mask=group_valid,
        other=-1,
    )
    group_valid &= (physical >= 0) & (physical < cache_blocks)
    if MASK_COUNT:
        valid_2d = group_valid[:, None] & (
            group_columns[:, None] + within_group[None, :] < count
        )
    else:
        valid_2d = group_valid[:, None] & (within_group[None, :] < 4)
    valid = tl.reshape(valid_2d, (16,))
    safe_physical = tl.maximum(physical, 0).to(tl.int64)
    key_page_base = safe_physical * skb
    value_page_base = safe_physical * svb
    keys = tl.load(
        k_ptr
        + key_page_base[:, None, None]
        + (page_offset[:, None, None] + within_group[None, :, None]) * skt
        + kv_head * skh
        + dim[None, None, :],
        mask=valid_2d[:, :, None],
        other=0.0,
    )
    keys = tl.reshape(keys, (16, DIM))
    scale: tl.constexpr = (DIM**-0.5) * 1.4426950408889634
    if TRANSPOSE_QK:
        scores = tl.trans(tl.dot(keys, tl.trans(query))) * scale
    else:
        scores = tl.dot(query, tl.trans(keys)) * scale
    values = tl.load(
        v_ptr
        + value_page_base[:, None, None]
        + (page_offset[:, None, None] + within_group[None, :, None]) * svt
        + kv_head * svh
        + dim[None, None, :],
        mask=valid_2d[:, :, None],
        other=0.0,
    )
    values = tl.reshape(values, (16, DIM))
    scores = tl.where(valid[None, :], scores, -1.0e20)
    next_max = tl.maximum(maximum, tl.max(scores, axis=1))
    alpha = tl.math.exp2(maximum - next_max)
    probabilities = tl.where(
        valid[None, :],
        tl.math.exp2(scores - next_max[:, None]),
        0.0,
    )
    accumulator = tl.trans(
        tl.dot(
            tl.trans(values),
            tl.trans(probabilities.to(values.dtype)),
            acc=tl.trans(accumulator * alpha[:, None]),
        )
    )
    denom = denom * alpha + tl.sum(probabilities, axis=1)
    return accumulator, denom, next_max


@triton.jit
def _qsa_sparse_paged_mma_reverse_two_tiles(
    k_ptr,
    v_ptr,
    indices_ptr,
    table_ptr,
    query,
    accumulator,
    denom,
    maximum,
    row,
    kv_head,
    req,
    safe_req,
    tile0,
    tile1,
    tile1_active,
    skb,
    skt,
    skh,
    svb,
    svt,
    svh,
    sir,
    str_,
    cache_blocks,
    num_requests,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    DIM: tl.constexpr,
):
    """Consume two complete tiles with one online-softmax state update."""
    group = tl.arange(0, 4)
    within_group = tl.arange(0, 4)
    dim = tl.arange(0, DIM)
    columns0 = tile0 * 16 + group * 4
    columns1 = tile1 * 16 + group * 4
    token0 = tl.load(indices_ptr + row * sir + columns0)
    token1 = tl.load(
        indices_ptr + row * sir + columns1,
        mask=tile1_active,
        other=-1,
    )
    safe0 = tl.maximum(token0, 0)
    safe1 = tl.maximum(token1, 0)
    page0 = safe0 // PAGE
    page1 = safe1 // PAGE
    offset0 = safe0 % PAGE
    offset1 = safe1 % PAGE
    request_valid = (req >= 0) & (req < num_requests)
    valid_group0 = request_valid & (token0 >= 0) & (page0 < TABLE_WIDTH)
    valid_group1 = tile1_active & request_valid & (token1 >= 0) & (page1 < TABLE_WIDTH)
    physical0 = tl.load(
        table_ptr + safe_req * str_ + tl.minimum(page0, TABLE_WIDTH - 1),
        mask=valid_group0,
        other=-1,
    )
    physical1 = tl.load(
        table_ptr + safe_req * str_ + tl.minimum(page1, TABLE_WIDTH - 1),
        mask=valid_group1,
        other=-1,
    )
    valid_group0 &= (physical0 >= 0) & (physical0 < cache_blocks)
    valid_group1 &= (physical1 >= 0) & (physical1 < cache_blocks)
    valid0_2d = valid_group0[:, None] & (within_group[None, :] < 4)
    valid1_2d = valid_group1[:, None] & (within_group[None, :] < 4)
    valid0 = tl.reshape(valid0_2d, (16,))
    valid1 = tl.reshape(valid1_2d, (16,))
    base0 = tl.maximum(physical0, 0).to(tl.int64)
    base1 = tl.maximum(physical1, 0).to(tl.int64)
    scale: tl.constexpr = (DIM**-0.5) * 1.4426950408889634

    keys0 = tl.load(
        k_ptr
        + (base0 * skb)[:, None, None]
        + (offset0[:, None, None] + within_group[None, :, None]) * skt
        + kv_head * skh
        + dim[None, None, :],
        mask=valid0_2d[:, :, None],
        other=0.0,
    )
    scores0 = tl.trans(tl.dot(tl.reshape(keys0, (16, DIM)), tl.trans(query))) * scale
    scores0 = tl.where(valid0[None, :], scores0, -1.0e20)
    keys1 = tl.load(
        k_ptr
        + (base1 * skb)[:, None, None]
        + (offset1[:, None, None] + within_group[None, :, None]) * skt
        + kv_head * skh
        + dim[None, None, :],
        mask=valid1_2d[:, :, None],
        other=0.0,
    )
    scores1 = tl.trans(tl.dot(tl.reshape(keys1, (16, DIM)), tl.trans(query))) * scale
    scores1 = tl.where(valid1[None, :], scores1, -1.0e20)
    next_max = tl.maximum(
        maximum,
        tl.maximum(tl.max(scores0, axis=1), tl.max(scores1, axis=1)),
    )
    alpha = tl.math.exp2(maximum - next_max)
    probabilities0 = tl.where(
        valid0[None, :],
        tl.math.exp2(scores0 - next_max[:, None]),
        0.0,
    )
    probabilities1 = tl.where(
        valid1[None, :],
        tl.math.exp2(scores1 - next_max[:, None]),
        0.0,
    )

    values0 = tl.load(
        v_ptr
        + (base0 * svb)[:, None, None]
        + (offset0[:, None, None] + within_group[None, :, None]) * svt
        + kv_head * svh
        + dim[None, None, :],
        mask=valid0_2d[:, :, None],
        other=0.0,
    )
    values0 = tl.reshape(values0, (16, DIM))
    accumulator = tl.trans(
        tl.dot(
            tl.trans(values0),
            tl.trans(probabilities0.to(values0.dtype)),
            acc=tl.trans(accumulator * alpha[:, None]),
        )
    )
    values1 = tl.load(
        v_ptr
        + (base1 * svb)[:, None, None]
        + (offset1[:, None, None] + within_group[None, :, None]) * svt
        + kv_head * svh
        + dim[None, None, :],
        mask=valid1_2d[:, :, None],
        other=0.0,
    )
    values1 = tl.reshape(values1, (16, DIM))
    accumulator = tl.trans(
        tl.dot(
            tl.trans(values1),
            tl.trans(probabilities1.to(values1.dtype)),
            acc=tl.trans(accumulator),
        )
    )
    denom = (
        denom * alpha + tl.sum(probabilities0, axis=1) + tl.sum(probabilities1, axis=1)
    )
    return accumulator, denom, next_max


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_mma_reverse_prefill_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    table_ptr,
    req_ptr,
    partial_ptr,
    lse_ptr,
    out_ptr,
    sqr,
    sqh,
    skb,
    skt,
    skh,
    svb,
    svt,
    svh,
    sir,
    str_,
    sor,
    soh,
    num_rows,
    cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    TILES: tl.constexpr,
    SPLITS: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    GQA_GROUP_SIZE: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    PAIR_TILES: tl.constexpr,
):
    row = tl.program_id(0)
    head_stream = tl.program_id(1)
    split = tl.program_id(2)
    kv_head = head_stream // HEAD_GROUPS
    head_group = head_stream % HEAD_GROUPS
    head0 = kv_head * GQA_GROUP_SIZE + head_group * 16
    req = tl.load(req_ptr + row)
    safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)
    count = tl.minimum(TOPK, tl.maximum(0, tl.load(indices_ptr + row * sir + TOPK)))
    dim = tl.arange(0, DIM)
    heads = tl.arange(0, 16)
    query = tl.load(
        q_ptr + row * sqr + (head0 + heads[:, None]) * sqh + dim[None, :],
        mask=(head_group * 16 + heads[:, None]) < GQA_GROUP_SIZE,
        other=0.0,
    )
    maximum = tl.full((16,), -1.0e20, tl.float32)
    denom = tl.zeros((16,), tl.float32)
    accumulator = tl.zeros((16, DIM), tl.float32)

    tile_end = tl.minimum(TILES, tl.cdiv(count, 16))
    full_tiles = tl.minimum(TILES, count // 16)
    # Split 0 owns the only possibly partial tile. The remaining tiles are
    # complete and traverse from high to low index in round-robin split order.
    if (split == 0) & (tile_end > full_tiles):
        accumulator, denom, maximum = _qsa_sparse_paged_mma_reverse_tile(
            q_ptr,
            k_ptr,
            v_ptr,
            indices_ptr,
            table_ptr,
            query,
            accumulator,
            denom,
            maximum,
            row,
            kv_head,
            req,
            safe_req,
            count,
            full_tiles,
            skb,
            skt,
            skh,
            svb,
            svt,
            svh,
            sir,
            str_,
            cache_blocks,
            num_requests,
            PAGE=PAGE,
            TABLE_WIDTH=TABLE_WIDTH,
            DIM=DIM,
            MASK_COUNT=True,
            TRANSPOSE_QK=True,
        )
    if PAIR_TILES:
        for reverse_rank in range(split, full_tiles, 2 * SPLITS):
            tile0 = full_tiles - 1 - reverse_rank
            tile1 = tile0 - SPLITS
            accumulator, denom, maximum = _qsa_sparse_paged_mma_reverse_two_tiles(
                k_ptr,
                v_ptr,
                indices_ptr,
                table_ptr,
                query,
                accumulator,
                denom,
                maximum,
                row,
                kv_head,
                req,
                safe_req,
                tile0,
                tile1,
                reverse_rank + SPLITS < full_tiles,
                skb,
                skt,
                skh,
                svb,
                svt,
                svh,
                sir,
                str_,
                cache_blocks,
                num_requests,
                PAGE=PAGE,
                TABLE_WIDTH=TABLE_WIDTH,
                DIM=DIM,
            )
    else:
        for reverse_rank in range(split, full_tiles, SPLITS):
            tile = full_tiles - 1 - reverse_rank
            accumulator, denom, maximum = _qsa_sparse_paged_mma_reverse_tile(
                q_ptr,
                k_ptr,
                v_ptr,
                indices_ptr,
                table_ptr,
                query,
                accumulator,
                denom,
                maximum,
                row,
                kv_head,
                req,
                safe_req,
                count,
                tile,
                skb,
                skt,
                skh,
                svb,
                svt,
                svh,
                sir,
                str_,
                cache_blocks,
                num_requests,
                PAGE=PAGE,
                TABLE_WIDTH=TABLE_WIDTH,
                DIM=DIM,
                MASK_COUNT=False,
                TRANSPOSE_QK=True,
            )

    has_values = denom > 0
    result = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(denom[:, None], 1.0e-20),
        0.0,
    )
    active_heads = head_group * 16 + heads < GQA_GROUP_SIZE
    if SPLITS == 1:
        tl.store(
            out_ptr + row * sor + (head0 + heads[:, None]) * soh + dim[None, :],
            result,
            mask=active_heads[:, None],
        )
    else:
        partial_row = (split * num_rows + row).to(tl.int64)
        tl.store(
            partial_ptr
            + (partial_row * NUM_QUERY_HEADS + head0 + heads[:, None]) * DIM
            + dim[None, :],
            result,
            mask=active_heads[:, None],
        )
        lse = tl.where(
            has_values,
            maximum + tl.math.log2(tl.maximum(denom, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            lse_ptr + partial_row * NUM_QUERY_HEADS + head0 + heads,
            lse,
            mask=active_heads,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


def _select_attention_backend(
    num_rows: int,
    num_kv_heads: int,
    group_size: int,
    selection_count_hint: int | None,
) -> str:
    """Choose FMA/MMA from host workload metadata, independent of phase.

    C500 sweeps compare the complete backend calls, including split/merge.
    Small head groups need longer selections to amortize the padded MMA tile;
    larger groups benefit earlier from sharing K/V across query heads. An
    unknown length keeps the universal FMA path; capacity is not a live count.
    """
    if group_size <= 1 or selection_count_hint is None:
        return "fma"
    count = max(selection_count_hint, 0)
    streams = num_rows * num_kv_heads * triton.cdiv(group_size, 16)
    if group_size <= 3:
        # Group2 needs row/stream parallelism even for 1024-token selections.
        # Group3 shares its FMA payload across three heads and retains the
        # established long-selection crossover against that fused baseline.
        min_streams = 256 if group_size == 2 else 1
        use_mma = (
            count >= 1024 and streams >= min_streams
        ) or streams * count >= 400_000
    elif group_size == 4:
        use_mma = (streams >= 32 and count >= 1024) or (streams >= 256 and count >= 256)
    else:
        use_mma = (
            count >= 2048
            or (streams >= 32 and count >= 256)
            or (streams >= 96 and count >= 64)
        )
    return "mma" if use_mma else "fma"


def _select_config(
    num_rows: int,
    num_kv_heads: int,
    use_prefill_config: bool,
    num_columns: int,
    *,
    backend: str = "fma",
    selection_count_hint: int | None = None,
) -> tuple[int, int, int, int]:
    """Choose the C500 split-K shape without changing reduction coverage.

    ``use_prefill_config`` separates long-query batches from decode/verify
    when their measured dependency-chain tradeoff differs.  A hint only caps
    split launches; the device-side packed count still bounds every load and
    ``num_tiles`` stays capacity-based, so a low hint cannot truncate
    attention.
    """
    if backend not in ("fma", "mma"):
        raise ValueError(f"unknown QSA backend: {backend}")
    programs = num_rows * num_kv_heads
    small_per_head = backend == "fma" and programs <= 4
    block_n, warps = (64, 4) if small_per_head else (16, 1)
    target_splits = (
        16
        if programs <= 128
        else (
            8
            if programs <= 512
            else 4 if programs <= 1024 else 2 if programs <= 2048 else 1
        )
    )
    num_tiles = triton.cdiv(num_columns, block_n)
    if selection_count_hint is not None:
        useful = min(max(selection_count_hint, 0), num_columns)
        # Workload-based C500 scheduling shared by every FMA group size. No
        # selection entries are dropped: this only changes the round-robin
        # split count, while NUM_TILES remains based on the packed capacity.
        if (
            backend == "fma"
            and use_prefill_config
            and 1024 < programs <= 4096
            and useful >= 1536
        ):
            # Long prefill has ample row parallelism, but one online-softmax
            # chain per row still leaves instruction-level parallelism on the
            # table.  Four KV partitions shorten that chain enough to cover
            # the partial/LSE write and merge cost on C500.  Above this band
            # the extra workspace and merge traffic dominate the small gain.
            target_splits = 4
        elif backend == "fma" and 80 <= programs <= 104 and useful <= 512:
            target_splits = 8
        elif backend == "fma" and 108 <= programs <= 116 and useful >= 1536:
            target_splits = 14
        elif backend == "fma" and 116 < programs <= 120 and useful >= 1536:
            target_splits = 24
        target_splits = min(target_splits, max(1, triton.cdiv(useful, block_n)))
    return block_n, warps, num_tiles, min(target_splits, num_tiles)


def _merge_warps(num_splits: int) -> int:
    """Keep small reductions within one C500 wavefront."""
    return 1 if num_splits <= 8 else 2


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
    """Match the vendor signature for its ungated BF16 small operator."""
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


def _run_attention(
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
    *,
    prefer_fma=False,
) -> torch.Tensor:
    """Run the vendor BF16 Triton dispatch with the original launch policies."""
    _check_inputs(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)
    if out is None:
        out = torch.empty_like(q)
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    selection_width = logical_indices.shape[1] - 1  # trailing column is the count
    useful_selection_count = (
        None
        if selection_count_hint is None
        else min(max(selection_count_hint, 0), selection_width)
    )
    # Production has two backends. FMA is the universal vector path; MMA
    # pads grouped query heads to a native sixteen-row tile when the supported
    # grouped-token layout has enough work to amortize it.
    optimized_layout = (
        compress_ratio == 4 and q.shape[2] == 256 and k_cache.shape[1] % 4 == 0
    )
    enough_work_for_mma = useful_selection_count is not None and (
        useful_selection_count >= 1024 or q.shape[0] * useful_selection_count >= 400_000
    )
    use_mma = (
        not prefer_fma
        and optimized_layout
        and (
            _select_attention_backend(
                q.shape[0], k_cache.shape[2], group_size, useful_selection_count
            )
            == "mma"
        )
    )
    backend = "mma" if use_mma else "fma"
    heads_per_stream = 16 if use_mma else 3 if group_size == 3 else 1
    if not use_mma and prefer_fma and group_size % 3 == 0:
        heads_per_stream = 3
    head_groups = triton.cdiv(group_size, heads_per_stream)
    kernel_streams = k_cache.shape[2] * head_groups
    block_n, partial_warps, num_tiles, num_splits = _select_config(
        q.shape[0],
        kernel_streams,
        use_prefill_config,
        selection_width,
        backend=backend,
        selection_count_hint=selection_count_hint,
    )
    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    common_args = (
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
    )
    if use_mma:
        grid = (q.shape[0], kernel_streams, num_splits)
        meta = dict(
            TOPK=selection_width,
            PAGE=k_cache.shape[1],
            TABLE_WIDTH=block_table.shape[1],
            DIM=q.shape[2],
            TILES=num_tiles,
            SPLITS=num_splits,
            NUM_QUERY_HEADS=q.shape[1],
            GQA_GROUP_SIZE=group_size,
            HEAD_GROUPS=head_groups,
            PAIR_TILES=enough_work_for_mma,
            num_warps=2,
            num_stages=1,
        )
        _qsa_sparse_paged_mma_reverse_prefill_kernel[grid](*common_args, **meta)
    else:
        shared_kv_page_stride = k_cache.stride(0) == v_cache.stride(0)
        _qsa_sparse_paged_fma_kernel[(q.shape[0], kernel_streams, num_splits)](
            *common_args,
            TOPK=selection_width,
            PAGE=k_cache.shape[1],
            TABLE_WIDTH=block_table.shape[1],
            DIM=q.shape[2],
            SPLITS=num_splits,
            TILES=num_tiles,
            BN=block_n,
            GROUPS=block_n // 4,
            NUM_QUERY_HEADS=q.shape[1],
            GQA_GROUP_SIZE=group_size,
            HEAD_GROUPS=head_groups,
            HEADS_PER_STREAM=heads_per_stream,
            SHARED_KV_PAGE_STRIDE=shared_kv_page_stride,
            GROUPED_TOKENS=optimized_layout,
            num_warps=partial_warps,
            num_stages=1,
        )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        out.stride(0),
        out.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=_merge_warps(num_splits),
        num_stages=1,
    )
    return out
