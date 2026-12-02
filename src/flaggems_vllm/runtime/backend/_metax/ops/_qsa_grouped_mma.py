# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
#
# Grouped MMA and paired online softmax from MetaX-MACA/vLLM-metax v0.29.0:
# https://github.com/MetaX-MACA/vLLM-metax/blob/v0.29.0/vllm_metax/models/qwen4_exp/metax/ops/qsa.py

import triton
import triton.language as tl


@triton.jit
def _qk_k64(k_base, valid, q_base, head_valid, DIM: tl.constexpr):
    dot = tl.zeros((16, 16), tl.float32)
    for k_tile in tl.static_range(DIM // 64):
        dims = k_tile * 64 + tl.arange(0, 64)
        keys = tl.load(
            k_base[:, :, None] + dims[None, None, :], valid[:, :, None], other=0.0
        )
        query = tl.load(q_base[:, None] + dims[None, :], head_valid[:, None], other=0.0)
        dot = tl.dot(tl.reshape(keys, (16, 64)), tl.trans(query), dot)
    return tl.trans(dot)


@triton.jit
def _grouped_tile(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    table_ptr,
    query,
    q_base,
    head_valid,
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
    K64: tl.constexpr,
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
    scale: tl.constexpr = (DIM**-0.5) * 1.4426950408889634
    if K64:
        base = (
            k_ptr
            + key_page_base[:, None]
            + (page_offset[:, None] + within_group[None, :]) * skt
            + kv_head * skh
        )
        scores = _qk_k64(base, valid_2d, q_base, head_valid, DIM) * scale
    else:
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
def _grouped_pair(
    k_ptr,
    v_ptr,
    indices_ptr,
    table_ptr,
    query,
    q_base,
    head_valid,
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
    K64: tl.constexpr,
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

    if K64:
        kb = (
            k_ptr
            + (base0 * skb)[:, None]
            + (offset0[:, None] + within_group[None, :]) * skt
            + kv_head * skh
        )
        scores0 = _qk_k64(kb, valid0_2d, q_base, head_valid, DIM) * scale
    else:
        keys0 = tl.load(
            k_ptr
            + (base0 * skb)[:, None, None]
            + (offset0[:, None, None] + within_group[None, :, None]) * skt
            + kv_head * skh
            + dim[None, None, :],
            mask=valid0_2d[:, :, None],
            other=0.0,
        )
        scores0 = (
            tl.trans(tl.dot(tl.reshape(keys0, (16, DIM)), tl.trans(query))) * scale
        )
    scores0 = tl.where(valid0[None, :], scores0, -1.0e20)
    if K64:
        kb = (
            k_ptr
            + (base1 * skb)[:, None]
            + (offset1[:, None] + within_group[None, :]) * skt
            + kv_head * skh
        )
        scores1 = _qk_k64(kb, valid1_2d, q_base, head_valid, DIM) * scale
    else:
        keys1 = tl.load(
            k_ptr
            + (base1 * skb)[:, None, None]
            + (offset1[:, None, None] + within_group[None, :, None]) * skt
            + kv_head * skh
            + dim[None, None, :],
            mask=valid1_2d[:, :, None],
            other=0.0,
        )
        scores1 = (
            tl.trans(tl.dot(tl.reshape(keys1, (16, DIM)), tl.trans(query))) * scale
        )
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
def _grouped_mma(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    table_ptr,
    req_ptr,
    partial_ptr,
    lse_ptr,
    out_ptr,
    gate_ptr,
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
    GATED: tl.constexpr,
    K64: tl.constexpr,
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
    q_base = q_ptr + row * sqr + (head0 + heads) * sqh
    head_valid = (head_group * 16 + heads) < GQA_GROUP_SIZE
    if K64:
        query = tl.full((16, DIM), 0, tl.bfloat16)
    else:
        query = tl.load(q_base[:, None] + dim[None, :], head_valid[:, None], other=0.0)
    maximum = tl.full((16,), -1.0e20, tl.float32)
    denom = tl.zeros((16,), tl.float32)
    accumulator = tl.zeros((16, DIM), tl.float32)

    tile_end = tl.minimum(TILES, tl.cdiv(count, 16))
    full_tiles = tl.minimum(TILES, count // 16)
    # Split 0 owns the only possibly partial tile. The remaining tiles are
    # complete and traverse from high to low index in round-robin split order.
    if (split == 0) & (tile_end > full_tiles):
        accumulator, denom, maximum = _grouped_tile(
            q_ptr,
            k_ptr,
            v_ptr,
            indices_ptr,
            table_ptr,
            query,
            q_base,
            head_valid,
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
            K64=K64,
            MASK_COUNT=True,
            TRANSPOSE_QK=True,
        )
    if PAIR_TILES:
        for reverse_rank in range(split, full_tiles, 2 * SPLITS):
            tile0 = full_tiles - 1 - reverse_rank
            tile1 = tile0 - SPLITS
            accumulator, denom, maximum = _grouped_pair(
                k_ptr,
                v_ptr,
                indices_ptr,
                table_ptr,
                query,
                q_base,
                head_valid,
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
                K64=K64,
            )
    else:
        for reverse_rank in range(split, full_tiles, SPLITS):
            tile = full_tiles - 1 - reverse_rank
            accumulator, denom, maximum = _grouped_tile(
                q_ptr,
                k_ptr,
                v_ptr,
                indices_ptr,
                table_ptr,
                query,
                q_base,
                head_valid,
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
                K64=K64,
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
        if GATED:
            logits = tl.load(
                gate_ptr
                + (row * NUM_QUERY_HEADS + (head0 + heads[:, None])) * DIM
                + dim[None, :],
                active_heads[:, None],
                other=0.0,
            ).to(tl.float32)
            result = result.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(logits)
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
