# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""MetaX sparse paged QSA with BF16 and FP8 KV."""

import os

import torch
import triton
import triton.language as tl

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors


@triton.jit
def _gate_inplace(
    output,
    gate,
    row_stride,
    head_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    dim = tl.arange(0, D)
    ptr = output + row * row_stride + head * head_stride + dim
    attention = tl.load(ptr).to(tl.float32)
    logits = tl.load(gate + (row * HEADS + head) * DIM + dim).to(tl.float32)
    tl.store(ptr, attention * tl.sigmoid(logits))


def _check_inputs(q, k, v, indices, table, requests, out):
    if q.ndim != 3 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("Invalid QSA Q/K/V shapes")
    rows, heads, dim = q.shape
    pages, page_size, kv_heads, kv_dim = k.shape
    if (
        not heads
        or min(pages, page_size, kv_heads) == 0
        or heads % kv_heads
        or dim != kv_dim
    ):
        raise ValueError("Invalid grouped-query cache")
    if dim < 16 or dim & (dim - 1):
        raise ValueError("QSA head dimension must be a power of two >= 16")
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        raise ValueError("The MetaX 0.29 QSA interface expects BF16 Q/K/V")
    if indices.ndim != 2 or indices.shape[0] != rows or indices.shape[1] < 2:
        raise ValueError("QSA indices must include one packed count per query")
    if table.ndim != 2 or not all(table.shape) or requests.shape != (rows,):
        raise ValueError("Invalid QSA block table or request mapping")
    if not (indices.dtype == table.dtype == requests.dtype == torch.int32):
        raise ValueError("QSA indices, block table and requests must be int32")
    if not (
        q.device
        == k.device
        == v.device
        == indices.device
        == table.device
        == requests.device
    ):
        raise ValueError("QSA inputs must be on the same device")
    if not (
        q.stride(2)
        == k.stride(3)
        == v.stride(3)
        == indices.stride(1)
        == table.stride(1)
        == requests.stride(0)
        == 1
    ):
        raise ValueError("QSA expects contiguous last dimensions")
    if out is not None:
        if (
            out.shape != q.shape
            or out.dtype != q.dtype
            or out.device != q.device
            or out.stride(2) != 1
        ):
            raise ValueError("Invalid QSA output")
        if rows and any(
            t.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
            for t in (q, k, v, indices, table, requests)
        ):
            raise ValueError("QSA output shares storage with an input")
    if pages * page_size > 2**31:
        raise ValueError("QSA physical token offsets exceed int32")


def apply_output_gate(out, output_gate):
    rows, heads, dim = out.shape
    if rows:
        _gate_inplace[(rows, heads)](
            out, output_gate, *out.stride()[:2], heads, dim, dim, num_warps=2
        )
    return out


# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
#
# FMA, reverse MMA, split-K/merge and scheduling ported from:
# https://github.com/MetaX-MACA/vLLM-metax/blob/v0.29.0/vllm_metax/models/qwen4_exp/metax/ops/qsa.py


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
    TOPK: "tl.constexpr",
    PAGE: "tl.constexpr",
    TABLE_WIDTH: "tl.constexpr",
    DIM: "tl.constexpr",
    SPLITS: "tl.constexpr",
    TILES: "tl.constexpr",
    BN: "tl.constexpr",
    GROUPS: "tl.constexpr",
    NUM_QUERY_HEADS: "tl.constexpr",
    GQA_GROUP_SIZE: "tl.constexpr",
    HEAD_GROUPS: "tl.constexpr",
    HEADS_PER_STREAM: "tl.constexpr",
    SHARED_KV_PAGE_STRIDE: "tl.constexpr",
    GROUPED_TOKENS: "tl.constexpr",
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
    PAGE: "tl.constexpr",
    TABLE_WIDTH: "tl.constexpr",
    DIM: "tl.constexpr",
    MASK_COUNT: "tl.constexpr",
    TRANSPOSE_QK: "tl.constexpr",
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
    PAGE: "tl.constexpr",
    TABLE_WIDTH: "tl.constexpr",
    DIM: "tl.constexpr",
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
    TOPK: "tl.constexpr",
    PAGE: "tl.constexpr",
    TABLE_WIDTH: "tl.constexpr",
    DIM: "tl.constexpr",
    TILES: "tl.constexpr",
    SPLITS: "tl.constexpr",
    NUM_QUERY_HEADS: "tl.constexpr",
    GQA_GROUP_SIZE: "tl.constexpr",
    HEAD_GROUPS: "tl.constexpr",
    PAIR_TILES: "tl.constexpr",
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
    HEAD_DIM: "tl.constexpr",
    NUM_QUERY_HEADS: "tl.constexpr",
    NUM_SPLITS: "tl.constexpr",
    BLOCK_SPLITS: "tl.constexpr",
) -> "None":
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
    num_rows: "int",
    num_kv_heads: "int",
    group_size: "int",
    selection_count_hint: "int | None",
) -> "str":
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
    num_rows: "int",
    num_kv_heads: "int",
    use_prefill_config: "bool",
    num_columns: "int",
    *,
    backend: "str" = "fma",
    selection_count_hint: "int | None" = None,
) -> "tuple[int, int, int, int]":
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


def _merge_warps(num_splits: "int") -> "int":
    """Keep small reductions within one C500 wavefront."""
    return 1 if num_splits <= 8 else 2


def _vendor_bf16_attention(
    q: "torch.Tensor",
    k_cache: "torch.Tensor",
    v_cache: "torch.Tensor",
    logical_indices: "torch.Tensor",
    block_table: "torch.Tensor",
    token_to_req: "torch.Tensor",
    use_prefill_config: "bool",
    out: "torch.Tensor | None" = None,
    compress_ratio: "int | None" = None,
    selection_count_hint: "int | None" = None,
) -> "torch.Tensor":
    """Match the vendor signature for its ungated BF16 small operator."""
    return _run_vendor_attention(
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


def _run_vendor_attention(
    q: "torch.Tensor",
    k_cache: "torch.Tensor",
    v_cache: "torch.Tensor",
    logical_indices: "torch.Tensor",
    block_table: "torch.Tensor",
    token_to_req: "torch.Tensor",
    use_prefill_config: "bool",
    out: "torch.Tensor | None" = None,
    compress_ratio: "int | None" = None,
    selection_count_hint: "int | None" = None,
    *,
    prefer_fma=False,
) -> "torch.Tensor":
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


# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Source contract: MetaX-MACA/vLLM-metax, commit
# 5e1a0bd66493e3845f3c3fe354f87667b3fbfb8d:
# https://github.com/MetaX-MACA/vLLM-metax/blob/5e1a0bd/vllm_metax/models/qwen4_exp/metax/ops/qsa.py
# Changes: independent three-pass QK/softmax/PV rewrite, K64 dot chunks,
# optional split-PV and fused output gate. Preserved from measured experiment 164.


RESOURCE_SINK = None


@triton.jit
def _resolve(
    indices,
    table,
    mapping,
    row,
    columns,
    stride_indices,
    stride_table,
    num_requests,
    num_blocks,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
):
    count = tl.load(indices + row * stride_indices + TOPK)
    active = (columns < TOPK) & (columns < tl.maximum(count, 0))
    logical = tl.load(indices + row * stride_indices + columns, mask=active, other=-1)
    request = tl.load(mapping + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    token = tl.maximum(logical, 0)
    logical_page = token // PAGE
    page_offset = token % PAGE
    valid = active & (logical >= 0) & (logical_page < TABLE_WIDTH)
    valid &= (request >= 0) & (request < num_requests)
    physical = tl.load(
        table + safe_request * stride_table + tl.minimum(logical_page, TABLE_WIDTH - 1),
        mask=valid,
        other=-1,
    )
    valid &= (physical >= 0) & (physical < num_blocks)
    return tl.maximum(physical, 0).to(tl.int64), page_offset, valid


@triton.jit
def _qk(
    q,
    k,
    indices,
    table,
    mapping,
    scores,
    q_row,
    q_head,
    k_block,
    k_token,
    index_row,
    table_row,
    num_requests,
    num_blocks,
    score_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    K_DN: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * N + tl.arange(0, N)
    physical, offset, valid = _resolve(
        indices,
        table,
        mapping,
        row,
        columns,
        index_row,
        table_row,
        num_requests,
        num_blocks,
        TOPK,
        PAGE,
        TABLE_WIDTH,
    )
    heads = tl.arange(0, 16)
    dims = tl.arange(0, DIM)
    query = tl.load(
        q + row * q_row + heads[:, None] * q_head + dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )
    if K_DN:
        keys = tl.load(
            k + physical[None, :] * k_block + offset[None, :] * k_token + dims[:, None],
            mask=valid[None, :],
            other=0.0,
        ).to(query.dtype)
    else:
        keys_nd = tl.load(
            k + physical[:, None] * k_block + offset[:, None] * k_token + dims[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(query.dtype)
        keys = tl.permute(keys_nd, (1, 0))
    logits = tl.dot(query, keys) * score_scale
    logits = tl.where(valid[None, :], logits, -float("inf"))
    address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[None, :]
    tl.store(
        scores + address,
        logits,
        mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
    )


@triton.jit
def _qk_reduce(
    q,
    k,
    indices,
    table,
    mapping,
    scores,
    q_row,
    q_head,
    k_block,
    k_token,
    index_row,
    table_row,
    num_requests,
    num_blocks,
    score_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * N + tl.arange(0, N)
    physical, offset, valid = _resolve(
        indices,
        table,
        mapping,
        row,
        columns,
        index_row,
        table_row,
        num_requests,
        num_blocks,
        TOPK,
        PAGE,
        TABLE_WIDTH,
    )
    dims = tl.arange(0, DIM)
    # Contiguous channel loads; one key tile feeds all six real query heads.
    keys = tl.load(
        k + physical[:, None] * k_block + offset[:, None] * k_token + dims[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    for head in tl.static_range(HEADS):
        query = tl.load(q + row * q_row + head * q_head + dims).to(tl.float32)
        logits = tl.sum(keys * query[None, :], 1) * score_scale
        logits = tl.where(valid, logits, -float("inf"))
        address = (row.to(tl.int64) * HEADS + head) * TOPK + columns
        tl.store(scores + address, logits, mask=columns < TOPK)


@triton.jit
def _qk_chunked(
    q,
    k,
    indices,
    table,
    mapping,
    scores,
    q_row,
    q_head,
    k_block,
    k_token,
    index_row,
    table_row,
    num_requests,
    num_blocks,
    score_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    K_CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * N + tl.arange(0, N)
    physical, offset, valid = _resolve(
        indices,
        table,
        mapping,
        row,
        columns,
        index_row,
        table_row,
        num_requests,
        num_blocks,
        TOPK,
        PAGE,
        TABLE_WIDTH,
    )
    heads = tl.arange(0, 16)
    dims = tl.arange(0, K_CHUNK)
    accumulator = tl.zeros((16, N), tl.float32)
    # A smaller reduction tile reduces operand/shared-memory pressure, allowing
    # wider selection tiles without loading a full 256-channel operand at once.
    for part in range(DIM // K_CHUNK):
        channels = part * K_CHUNK + dims
        query = tl.load(
            q + row * q_row + heads[:, None] * q_head + channels[None, :],
            mask=heads[:, None] < HEADS,
            other=0.0,
        )
        keys_nd = tl.load(
            k
            + physical[:, None] * k_block
            + offset[:, None] * k_token
            + channels[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(query.dtype)
        accumulator = tl.dot(query, tl.permute(keys_nd, (1, 0)), acc=accumulator)
    logits = tl.where(valid[None, :], accumulator * score_scale, -float("inf"))
    address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[None, :]
    tl.store(
        scores + address,
        logits,
        mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
    )


@triton.jit
def _softmax(scores, probabilities, TOPK: tl.constexpr, WIDTH: tl.constexpr):
    item = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, WIDTH)
    logits = tl.load(
        scores + item * TOPK + columns, mask=columns < TOPK, other=-float("inf")
    )
    maximum = tl.max(logits, 0)
    # An all-invalid selection must yield exact zeros rather than NaNs.
    safe_maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp2(logits - safe_maximum)
    total = tl.sum(weights, 0)
    weights /= tl.maximum(total, 1.0e-20)
    tl.store(probabilities + item * TOPK + columns, weights, mask=columns < TOPK)


@triton.jit
def _pv(
    v,
    indices,
    table,
    mapping,
    probabilities,
    out,
    gate,
    v_block,
    v_token,
    index_row,
    table_row,
    out_row,
    out_head,
    num_requests,
    num_blocks,
    value_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    OUT_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    row = tl.program_id(0)
    dims = tl.program_id(1) * OUT_DIM + tl.arange(0, OUT_DIM)
    heads = tl.arange(0, 16)
    column_offsets = tl.arange(0, N)
    count = tl.load(indices + row * index_row + TOPK)
    tile_end = tl.cdiv(tl.minimum(tl.maximum(count, 0), TOPK), N)
    accumulator = tl.zeros((16, OUT_DIM), tl.float32)
    for tile in range(tile_end):
        columns = tile * N + column_offsets
        physical, offset, valid = _resolve(
            indices,
            table,
            mapping,
            row,
            columns,
            index_row,
            table_row,
            num_requests,
            num_blocks,
            TOPK,
            PAGE,
            TABLE_WIDTH,
        )
        p_address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[
            None, :
        ]
        weights = tl.load(
            probabilities + p_address,
            mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
            other=0.0,
        )
        values = tl.load(
            v + physical[:, None] * v_block + offset[:, None] * v_token + dims[None, :],
            mask=valid[:, None] & (dims[None, :] < DIM),
            other=0.0,
        )
        if IS_FP8:
            values = values.to(tl.float16)
        # The FP8 route keeps both weights and values in FP16, as the prior
        # best does. BF16 caches keep BF16 PV operands.
        accumulator = tl.dot(weights.to(values.dtype), values, acc=accumulator)
    attention = (accumulator * value_scale).to(out.dtype.element_ty)
    mask = (heads[:, None] < HEADS) & (dims[None, :] < DIM)
    gates = tl.load(
        gate + (row * HEADS + heads[:, None]) * DIM + dims[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    result = attention.to(tl.float32) * tl.sigmoid(gates)
    tl.store(
        out + row * out_row + heads[:, None] * out_head + dims[None, :],
        result,
        mask=mask,
    )


@triton.jit
def _pv_split(
    v,
    indices,
    table,
    mapping,
    probabilities,
    partial,
    v_block,
    v_token,
    index_row,
    table_row,
    num_rows,
    num_requests,
    num_blocks,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    OUT_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    dims = tl.program_id(1) * OUT_DIM + tl.arange(0, OUT_DIM)
    split = tl.program_id(2)
    heads = tl.arange(0, 16)
    column_offsets = tl.arange(0, N)
    count = tl.load(indices + row * index_row + TOPK)
    count_tiles = tl.cdiv(tl.minimum(tl.maximum(count, 0), TOPK), N)
    tiles_per_split: tl.constexpr = tl.cdiv(tl.cdiv(TOPK, N), SPLITS)
    first = split * tiles_per_split
    end = tl.minimum(count_tiles, first + tiles_per_split)
    accumulator = tl.zeros((16, OUT_DIM), tl.float32)
    for tile in range(first, end):
        columns = tile * N + column_offsets
        physical, offset, valid = _resolve(
            indices,
            table,
            mapping,
            row,
            columns,
            index_row,
            table_row,
            num_requests,
            num_blocks,
            TOPK,
            PAGE,
            TABLE_WIDTH,
        )
        p_address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[
            None, :
        ]
        weights = tl.load(
            probabilities + p_address,
            mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
            other=0.0,
        )
        values = tl.load(
            v + physical[:, None] * v_block + offset[:, None] * v_token + dims[None, :],
            mask=valid[:, None] & (dims[None, :] < DIM),
            other=0.0,
        )
        if IS_FP8:
            values = values.to(tl.float16)
        accumulator = tl.dot(weights.to(values.dtype), values, acc=accumulator)
    address = (
        (split.to(tl.int64) * num_rows + row) * HEADS + heads[:, None]
    ) * DIM + dims[None, :]
    tl.store(
        partial + address,
        accumulator,
        mask=(heads[:, None] < HEADS) & (dims[None, :] < DIM),
    )


@triton.jit
def _pv_merge(
    partial,
    out,
    gate,
    num_rows,
    out_row,
    out_head,
    value_scale,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    splits = tl.arange(0, SPLITS)
    dims = tl.arange(0, DIM)
    address = (
        (splits[:, None].to(tl.int64) * num_rows + row) * HEADS + head
    ) * DIM + dims[None, :]
    partials = tl.load(partial + address)
    attention = (tl.sum(partials, 0) * value_scale).to(out.dtype.element_ty)
    gates = tl.load(gate + (row * HEADS + head) * DIM + dims).to(tl.float32)
    result = attention.to(tl.float32) * tl.sigmoid(gates)
    tl.store(out + row * out_row + head * out_head + dims, result)


@triton.jit
def _prepare_offsets(
    indices,
    table,
    mapping,
    precomputed,
    index_row,
    table_row,
    k_block,
    k_token,
    num_requests,
    num_blocks,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    PRE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * PRE_BLOCK + tl.arange(0, PRE_BLOCK)
    physical, offset, valid = _resolve(
        indices,
        table,
        mapping,
        row,
        columns,
        index_row,
        table_row,
        num_requests,
        num_blocks,
        TOPK,
        PAGE,
        TABLE_WIDTH,
    )
    address = tl.where(
        valid, physical.to(tl.int32) * k_block + offset.to(tl.int32) * k_token, -1
    ).to(tl.int32)
    tl.store(
        precomputed + row.to(tl.int64) * TOPK + columns, address, mask=columns < TOPK
    )


@triton.jit
def _qk_offsets(
    q,
    k,
    indices,
    table,
    mapping,
    precomputed,
    scores,
    q_row,
    q_head,
    k_block,
    k_token,
    index_row,
    table_row,
    num_requests,
    num_blocks,
    score_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    K_CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * N + tl.arange(0, N)
    physical = tl.load(
        precomputed + row.to(tl.int64) * TOPK + columns, mask=columns < TOPK, other=-1
    ).to(tl.int32)
    valid = physical >= 0
    physical = tl.maximum(physical, 0)
    heads = tl.arange(0, 16)
    dims = tl.arange(0, K_CHUNK)
    accumulator = tl.zeros((16, N), tl.float32)
    # A smaller reduction tile reduces operand/shared-memory pressure, allowing
    # wider selection tiles without loading a full 256-channel operand at once.
    for part in range(DIM // K_CHUNK):
        channels = part * K_CHUNK + dims
        query = tl.load(
            q + row * q_row + heads[:, None] * q_head + channels[None, :],
            mask=heads[:, None] < HEADS,
            other=0.0,
        )
        keys_nd = tl.load(
            k + physical[:, None] + channels[None, :], mask=valid[:, None], other=0.0
        ).to(query.dtype)
        accumulator = tl.dot(query, tl.permute(keys_nd, (1, 0)), acc=accumulator)
    logits = tl.where(valid[None, :], accumulator * score_scale, -float("inf"))
    address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[None, :]
    tl.store(
        scores + address,
        logits,
        mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
    )


@triton.jit
def _pv_offsets(
    v,
    indices,
    table,
    mapping,
    precomputed,
    probabilities,
    out,
    gate,
    v_block,
    v_token,
    index_row,
    table_row,
    out_row,
    out_head,
    num_requests,
    num_blocks,
    value_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    OUT_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    row = tl.program_id(0)
    dims = tl.program_id(1) * OUT_DIM + tl.arange(0, OUT_DIM)
    heads = tl.arange(0, 16)
    column_offsets = tl.arange(0, N)
    count = tl.load(indices + row * index_row + TOPK)
    tile_end = tl.cdiv(tl.minimum(tl.maximum(count, 0), TOPK), N)
    accumulator = tl.zeros((16, OUT_DIM), tl.float32)
    for tile in range(tile_end):
        columns = tile * N + column_offsets
        physical = tl.load(
            precomputed + row.to(tl.int64) * TOPK + columns,
            mask=columns < TOPK,
            other=-1,
        ).to(tl.int32)
        valid = physical >= 0
        physical = tl.maximum(physical, 0)
        p_address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[
            None, :
        ]
        weights = tl.load(
            probabilities + p_address,
            mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
            other=0.0,
        )
        values = tl.load(
            v + physical[:, None] + dims[None, :],
            mask=valid[:, None] & (dims[None, :] < DIM),
            other=0.0,
        )
        if IS_FP8:
            values = values.to(tl.float16)
        # The FP8 route keeps both weights and values in FP16, as the prior
        # best does. BF16 caches keep BF16 PV operands.
        accumulator = tl.dot(weights.to(values.dtype), values, acc=accumulator)
    attention = (accumulator * value_scale).to(out.dtype.element_ty)
    mask = (heads[:, None] < HEADS) & (dims[None, :] < DIM)
    gates = tl.load(
        gate + (row * HEADS + heads[:, None]) * DIM + dims[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    result = attention.to(tl.float32) * tl.sigmoid(gates)
    tl.store(
        out + row * out_row + heads[:, None] * out_head + dims[None, :],
        result,
        mask=mask,
    )


@triton.jit
def _pv_split_offsets(
    v,
    indices,
    table,
    mapping,
    precomputed,
    probabilities,
    partial,
    v_block,
    v_token,
    index_row,
    table_row,
    num_rows,
    num_requests,
    num_blocks,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    OUT_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    dims = tl.program_id(1) * OUT_DIM + tl.arange(0, OUT_DIM)
    split = tl.program_id(2)
    heads = tl.arange(0, 16)
    column_offsets = tl.arange(0, N)
    count = tl.load(indices + row * index_row + TOPK)
    count_tiles = tl.cdiv(tl.minimum(tl.maximum(count, 0), TOPK), N)
    tiles_per_split: tl.constexpr = tl.cdiv(tl.cdiv(TOPK, N), SPLITS)
    first = split * tiles_per_split
    end = tl.minimum(count_tiles, first + tiles_per_split)
    accumulator = tl.zeros((16, OUT_DIM), tl.float32)
    for tile in range(first, end):
        columns = tile * N + column_offsets
        physical = tl.load(
            precomputed + row.to(tl.int64) * TOPK + columns,
            mask=columns < TOPK,
            other=-1,
        ).to(tl.int32)
        valid = physical >= 0
        physical = tl.maximum(physical, 0)
        p_address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[
            None, :
        ]
        weights = tl.load(
            probabilities + p_address,
            mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
            other=0.0,
        )
        values = tl.load(
            v + physical[:, None] + dims[None, :],
            mask=valid[:, None] & (dims[None, :] < DIM),
            other=0.0,
        )
        if IS_FP8:
            values = values.to(tl.float16)
        accumulator = tl.dot(weights.to(values.dtype), values, acc=accumulator)
    address = (
        (split.to(tl.int64) * num_rows + row) * HEADS + heads[:, None]
    ) * DIM + dims[None, :]
    tl.store(
        partial + address,
        accumulator,
        mask=(heads[:, None] < HEADS) & (dims[None, :] < DIM),
    )


def _resource(name, compiled, grid, kwargs):
    if RESOURCE_SINK is None:
        return
    metadata = getattr(compiled, "metadata", None)
    RESOURCE_SINK.append(
        {
            "kernel": name,
            "grid": list(grid),
            "launch": kwargs,
            "shared_bytes": getattr(metadata, "shared", None),
            "n_regs_reported": getattr(compiled, "n_regs", None),
            "n_spills_reported": getattr(compiled, "n_spills", None),
            "compiled_hash": str(getattr(compiled, "hash", "")),
        }
    )


_FP8_WORKSPACE_BYTES = 128 * 1024**2


def _fp8_attention(
    q,
    k_cache,
    v_cache,
    logical_indices,
    block_table,
    token_to_req,
    use_prefill_config,
    out=None,
    k_scale=None,
    v_scale=None,
    *,
    output_gate,
    qk_n=64,
    pv_n=64,
    qk_warps=4,
    pv_warps=4,
    out_dim=128,
    k_dn=True,
    qk_mode="dot",
    qk_chunk=64,
    pv_splits=1,
    use_offsets=False,
    pre_block=256,
    offset_mode="both",
):
    """Trial contract; all scratch, launches, scaling and gate are timed."""
    if q.ndim != 3 or q.shape[1:] != (6, 256) or q.dtype != torch.bfloat16:
        raise ValueError("Trial requires BF16 Q[T,6,256]")
    if (
        k_cache.ndim != 4
        or k_cache.shape[2:] != (1, 256)
        or v_cache.shape != k_cache.shape
    ):
        raise ValueError("Trial requires K/V[B,page,1,256]")
    if k_cache.dtype != v_cache.dtype or k_cache.dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
    ):
        raise ValueError("Trial requires BF16 or FP8 e4m3fn KV")
    if (
        qk_n not in (16, 32, 64, 128, 256, 512)
        or pv_n not in (32, 64, 128)
        or out_dim not in (64, 128, 256)
    ):
        raise ValueError("Unexpected experimental tile sizes")
    if qk_mode not in ("dot", "reduce", "chunked") or qk_chunk not in (32, 64, 128):
        raise ValueError("Unexpected QK algorithm")
    if pv_splits not in (1, 2, 4, 8):
        raise ValueError("Unexpected PV split count")
    if use_offsets and (
        qk_mode != "chunked"
        or k_cache.stride(0) != v_cache.stride(0)
        or k_cache.stride(1) != v_cache.stride(1)
    ):
        raise ValueError(
            "Offsets trial requires chunked QK and equal K/V block/token strides"
        )
    if pre_block not in (256, 1024):
        raise ValueError("Unexpected offset preprocessing block")
    if offset_mode not in ("both", "qk", "pv"):
        raise ValueError("Unexpected offset mode")
    rows, heads, dim = q.shape
    if (
        logical_indices.ndim != 2
        or logical_indices.shape[0] != rows
        or logical_indices.shape[1] < 2
    ):
        raise ValueError("Invalid packed selections")
    if (
        block_table.ndim != 2
        or not all(block_table.shape)
        or not all(k_cache.shape[:2])
    ):
        raise ValueError("Nonempty cache and table required")
    if token_to_req.shape != (rows,):
        raise ValueError("Invalid token mapping")
    if any(
        x.dtype != torch.int32 for x in (logical_indices, block_table, token_to_req)
    ):
        raise ValueError("Metadata must be int32")
    if any(
        x.device != q.device
        for x in (
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            output_gate,
        )
    ):
        raise ValueError("All tensors must share a device")
    if any(
        x.stride(-1) != 1
        for x in (q, k_cache, v_cache, logical_indices, block_table, token_to_req)
    ):
        raise ValueError("Unsupported inner stride")
    if (
        output_gate.dtype not in (torch.bfloat16, torch.float32)
        or output_gate.numel() != q.numel()
        or not output_gate.is_contiguous()
    ):
        raise ValueError("Invalid gate")
    fp8 = k_cache.dtype == torch.float8_e4m3fn
    if fp8 and (k_scale is None or v_scale is None):
        raise ValueError("FP8 requires K and V scales")
    score_scale = (dim**-0.5) * (float(k_scale) if fp8 else 1.0) * 1.4426950408889634
    value_scale = float(v_scale) if fp8 else 1.0
    if out is None:
        out = torch.empty_like(q)
    elif (
        out.shape != q.shape
        or out.dtype != q.dtype
        or out.device != q.device
        or out.stride(-1) != 1
    ):
        raise ValueError("Invalid output")
    else:
        for tensor in (
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            output_gate,
        ):
            if tensor.untyped_storage().data_ptr() == out.untyped_storage().data_ptr():
                raise ValueError("Output may not share storage with inputs")
        # Trial accepts strided rows/heads when their address ranges do not overlap.
        if out.stride(1) < dim or out.stride(0) < (heads - 1) * out.stride(1) + dim:
            raise ValueError("Output rows/heads overlap")
    if rows == 0:
        return out
    topk = logical_indices.shape[1] - 1
    if use_offsets:
        block_stride, token_stride = k_cache.stride(0), k_cache.stride(1)
        max_offset = (
            (k_cache.shape[0] - 1) * block_stride
            + (k_cache.shape[1] - 1) * token_stride
            + dim
            - 1
        )
        if (
            min(block_stride, token_stride) < 0
            or max(block_stride, token_stride, max_offset) > 2147483647
        ):
            raise ValueError("K/V element offsets do not fit in signed int32")
    # Reuse one workspace across query chunks on the same stream, including
    # during graph replay. Each query still sees its entire sparse selection.
    bytes_per_row = heads * topk * (4 + 2)  # FP32 scores, FP16/BF16 probabilities
    if use_offsets:
        bytes_per_row += topk * 4  # int32 cache offsets
    if pv_splits > 1:
        bytes_per_row += pv_splits * heads * dim * 4  # FP32 PV partials
    chunk_rows = min(rows, max(1, _FP8_WORKSPACE_BYTES // bytes_per_row))
    scores = torch.empty(
        (chunk_rows, heads, topk), dtype=torch.float32, device=q.device
    )
    probabilities = torch.empty(
        (chunk_rows, heads, topk),
        dtype=torch.float16 if fp8 else torch.bfloat16,
        device=q.device,
    )
    precomputed = (
        torch.empty((chunk_rows, topk), dtype=torch.int32, device=q.device)
        if use_offsets
        else None
    )
    partial = (
        torch.empty(
            (pv_splits, chunk_rows, heads, dim), dtype=torch.float32, device=q.device
        )
        if pv_splits > 1
        else None
    )
    meta = dict(
        TOPK=topk,
        PAGE=k_cache.shape[1],
        TABLE_WIDTH=block_table.shape[1],
        HEADS=heads,
        DIM=dim,
    )
    total_rows = rows
    full_q, full_indices, full_mapping, result = q, logical_indices, token_to_req, out
    full_gate = (
        output_gate.view(total_rows, heads, dim)
        if chunk_rows != total_rows
        else output_gate
    )
    for start in range(0, total_rows, chunk_rows):
        if chunk_rows != total_rows:
            stop = min(start + chunk_rows, total_rows)
            rows = stop - start
            q = full_q[start:stop]
            logical_indices = full_indices[start:stop]
            token_to_req = full_mapping[start:stop]
            out = result[start:stop]
            output_gate = full_gate[start:stop]
        if use_offsets:
            grid = (rows, triton.cdiv(topk, pre_block))
            launch = dict(
                TOPK=topk,
                PAGE=k_cache.shape[1],
                TABLE_WIDTH=block_table.shape[1],
                PRE_BLOCK=pre_block,
                num_warps=4,
                num_stages=1,
            )
            compiled = _prepare_offsets[grid](
                logical_indices,
                block_table,
                token_to_req,
                precomputed,
                logical_indices.stride(0),
                block_table.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                block_table.shape[0],
                k_cache.shape[0],
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("prepare_offsets", compiled, grid, launch)
        grid = (rows, triton.cdiv(topk, qk_n))
        if qk_mode == "dot":
            qk_kernel = _qk
            launch = dict(N=qk_n, K_DN=k_dn, num_warps=qk_warps, num_stages=1)
        elif qk_mode == "reduce":
            qk_kernel = _qk_reduce
            launch = dict(N=qk_n, num_warps=qk_warps, num_stages=1)
        else:
            qk_kernel = _qk_chunked
            launch = dict(N=qk_n, K_CHUNK=qk_chunk, num_warps=qk_warps, num_stages=1)
        if use_offsets and offset_mode != "pv":
            qk_kernel = _qk_offsets
        qk_args = (q, k_cache, logical_indices, block_table, token_to_req)
        if use_offsets and offset_mode != "pv":
            qk_args += (precomputed,)
        compiled = qk_kernel[grid](
            *qk_args,
            scores,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            logical_indices.stride(0),
            block_table.stride(0),
            block_table.shape[0],
            k_cache.shape[0],
            score_scale,
            **meta,
            **launch,
        )
        if RESOURCE_SINK is not None:
            _resource("qk_" + qk_mode, compiled, grid, launch)
        grid = (rows * heads,)
        launch = dict(WIDTH=triton.next_power_of_2(topk), num_warps=4, num_stages=1)
        compiled = _softmax[grid](scores, probabilities, TOPK=topk, **launch)
        if RESOURCE_SINK is not None:
            _resource("softmax", compiled, grid, launch)
        if use_offsets and offset_mode != "qk" and pv_splits == 1:
            grid = (rows, triton.cdiv(dim, out_dim))
            launch = dict(
                N=pv_n, OUT_DIM=out_dim, IS_FP8=fp8, num_warps=pv_warps, num_stages=1
            )
            compiled = _pv_offsets[grid](
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                precomputed,
                probabilities,
                out,
                output_gate,
                v_cache.stride(0),
                v_cache.stride(1),
                logical_indices.stride(0),
                block_table.stride(0),
                out.stride(0),
                out.stride(1),
                block_table.shape[0],
                k_cache.shape[0],
                value_scale,
                **meta,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_offsets", compiled, grid, launch)
        elif use_offsets and offset_mode != "qk":
            grid = (rows, triton.cdiv(dim, out_dim), pv_splits)
            launch = dict(
                N=pv_n,
                OUT_DIM=out_dim,
                IS_FP8=fp8,
                SPLITS=pv_splits,
                num_warps=pv_warps,
                num_stages=1,
            )
            compiled = _pv_split_offsets[grid](
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                precomputed,
                probabilities,
                partial,
                v_cache.stride(0),
                v_cache.stride(1),
                logical_indices.stride(0),
                block_table.stride(0),
                rows,
                block_table.shape[0],
                k_cache.shape[0],
                **meta,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_split_offsets", compiled, grid, launch)
            grid = (rows, heads)
            launch = dict(
                HEADS=heads, DIM=dim, SPLITS=pv_splits, num_warps=4, num_stages=1
            )
            compiled = _pv_merge[grid](
                partial,
                out,
                output_gate,
                rows,
                out.stride(0),
                out.stride(1),
                value_scale,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_merge", compiled, grid, launch)
        elif pv_splits == 1:
            grid = (rows, triton.cdiv(dim, out_dim))
            launch = dict(
                N=pv_n, OUT_DIM=out_dim, IS_FP8=fp8, num_warps=pv_warps, num_stages=1
            )
            compiled = _pv[grid](
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                probabilities,
                out,
                output_gate,
                v_cache.stride(0),
                v_cache.stride(1),
                logical_indices.stride(0),
                block_table.stride(0),
                out.stride(0),
                out.stride(1),
                block_table.shape[0],
                k_cache.shape[0],
                value_scale,
                **meta,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv", compiled, grid, launch)
        else:
            grid = (rows, triton.cdiv(dim, out_dim), pv_splits)
            launch = dict(
                N=pv_n,
                OUT_DIM=out_dim,
                IS_FP8=fp8,
                SPLITS=pv_splits,
                num_warps=pv_warps,
                num_stages=1,
            )
            compiled = _pv_split[grid](
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                probabilities,
                partial,
                v_cache.stride(0),
                v_cache.stride(1),
                logical_indices.stride(0),
                block_table.stride(0),
                rows,
                block_table.shape[0],
                k_cache.shape[0],
                **meta,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_split", compiled, grid, launch)
            grid = (rows, heads)
            launch = dict(
                HEADS=heads, DIM=dim, SPLITS=pv_splits, num_warps=4, num_stages=1
            )
            compiled = _pv_merge[grid](
                partial,
                out,
                output_gate,
                rows,
                out.stride(0),
                out.stride(1),
                value_scale,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_merge", compiled, grid, launch)
    return result


# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
#
# Reverse MMA and paired online-softmax adapted from MetaX-MACA/vLLM-metax v0.29.0:
# https://github.com/MetaX-MACA/vLLM-metax/blob/v0.29.0/vllm_metax/models/qwen4_exp/metax/ops/qsa.py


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
def _mma_pv(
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
    accum, mass0 = _mma_pv(
        v, v0, kv_head, v_head, valid0, score0, new_max, accum * alpha[:, None], DIM
    )
    denom = denom * alpha + mass0
    if PAIRED:
        accum, mass1 = _mma_pv(
            v, v1, kv_head, v_head, valid1, score1, new_max, accum, DIM
        )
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


def _run_generic_mma(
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
        result = _vendor_bf16_attention(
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
    _, _, tiles, splits = _select_config(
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
            num_warps=_merge_warps(splits),
            num_stages=1,
        )
    return out


# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
#
# Grouped MMA and paired online softmax from MetaX-MACA/vLLM-metax v0.29.0:
# https://github.com/MetaX-MACA/vLLM-metax/blob/v0.29.0/vllm_metax/models/qwen4_exp/metax/ops/qsa.py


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


# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
#
# Paired MMA adapted from MetaX-MACA/vLLM-metax v0.29.0:
# https://github.com/MetaX-MACA/vLLM-metax/blob/v0.29.0/vllm_metax/models/qwen4_exp/metax/ops/qsa.py


@triton.jit
def _subpage_offsets(
    subpages,
    row,
    tile,
    group,
    active,
    skt,
    svt,
    SUBPAGES: tl.constexpr,
    OFFSET_I32: tl.constexpr,
    PACK_K: tl.constexpr,
):
    slot = tl.load(subpages + row * SUBPAGES + tile * 4 + group, active, other=-1)
    valid = slot >= 0
    safe_slot = tl.maximum(slot, 0)
    if not OFFSET_I32:
        safe_slot = safe_slot.to(tl.int64)
    key_offset = safe_slot if PACK_K else safe_slot * (4 * skt)
    return key_offset, safe_slot * (4 * svt), valid


@triton.jit
def _load_mapped_payload(
    ptr,
    base,
    group_valid,
    kv_head,
    token_stride,
    head_stride,
    DIM: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    EVICTION: tl.constexpr,
    FLAT_KV: tl.constexpr,
):
    dim = tl.arange(0, DIM)
    if FLAT_KV:
        token = tl.arange(0, 16)
        offset = tl.gather(base, token // 4, axis=0) + token % 4 * token_stride
        valid = tl.gather(group_valid.to(tl.int32), token // 4, axis=0) != 0
        return tl.load(
            ptr + offset[:, None] + kv_head * head_stride + dim[None, :],
            mask=valid[:, None],
            other=0.0,
            cache_modifier=CACHE_MODIFIER,
            eviction_policy=EVICTION,
        )
    lane = tl.arange(0, 4)
    valid = group_valid[:, None] & (lane[None, :] < 4)
    payload = tl.load(
        ptr
        + base[:, None, None]
        + lane[None, :, None] * token_stride
        + kv_head * head_stride
        + dim[None, None, :],
        mask=valid[:, :, None],
        other=0.0,
        cache_modifier=CACHE_MODIFIER,
        eviction_policy=EVICTION,
    )
    return tl.reshape(payload, (16, DIM))


@triton.jit
def _load_packed_key(packed, subpage, valid_group, DIM: tl.constexpr):
    channel = tl.arange(0, DIM)
    lane = tl.arange(0, 4)
    offset = (
        subpage[:, None, None] * (4 * DIM)
        + channel[None, :, None] * 4
        + lane[None, None, :]
    )
    key = tl.load(packed + offset, valid_group[:, None, None], other=0)
    return tl.reshape(tl.permute(key, (0, 2, 1)), (16, DIM))


@triton.jit
def _mapped_tile(
    k_ptr,
    v_ptr,
    subpages,
    packed_k,
    query,
    accumulator,
    denom,
    maximum,
    row,
    kv_head,
    tile,
    skt,
    skh,
    svt,
    svh,
    DIM: tl.constexpr,
    SUBPAGES: tl.constexpr,
    OFFSET_I32: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    EVICTION: tl.constexpr,
    FLAT_KV: tl.constexpr,
    NATIVE_ACC: tl.constexpr,
    PACK_K: tl.constexpr,
):
    group = tl.arange(0, 4)
    within_group = tl.arange(0, 4)
    key_base, value_base, group_valid = _subpage_offsets(
        subpages, row, tile, group, True, skt, svt, SUBPAGES, OFFSET_I32, PACK_K
    )
    valid_2d = group_valid[:, None] & (within_group[None, :] < 4)
    valid = tl.reshape(valid_2d, (16,))
    scale: tl.constexpr = (DIM**-0.5) * 1.4426950408889634
    if PACK_K:
        keys = _load_packed_key(packed_k, key_base, group_valid, DIM)
    else:
        keys = _load_mapped_payload(
            k_ptr,
            key_base,
            group_valid,
            kv_head,
            skt,
            skh,
            DIM,
            CACHE_MODIFIER,
            EVICTION,
            FLAT_KV,
        )
    scores = tl.trans(tl.dot(keys, tl.trans(query))) * scale
    values = _load_mapped_payload(
        v_ptr,
        value_base,
        group_valid,
        kv_head,
        svt,
        svh,
        DIM,
        CACHE_MODIFIER,
        EVICTION,
        FLAT_KV,
    )
    scores = tl.where(valid[None, :], scores, -1.0e20)
    next_max = tl.maximum(maximum, tl.max(scores, axis=1))
    alpha = tl.math.exp2(maximum - next_max)
    probabilities = tl.where(
        valid[None, :],
        tl.math.exp2(scores - next_max[:, None]),
        0.0,
    )
    if NATIVE_ACC:
        accumulator = tl.dot(
            tl.trans(values),
            tl.trans(probabilities.to(values.dtype)),
            acc=accumulator * alpha[None, :],
        )
    else:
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
def _mapped_pair(
    k_ptr,
    v_ptr,
    subpages,
    packed_k,
    query,
    accumulator,
    denom,
    maximum,
    row,
    kv_head,
    tile0,
    tile1,
    tile1_active,
    skt,
    skh,
    svt,
    svh,
    DIM: tl.constexpr,
    SUBPAGES: tl.constexpr,
    OFFSET_I32: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    EVICTION: tl.constexpr,
    FLAT_KV: tl.constexpr,
    NATIVE_ACC: tl.constexpr,
    PACK_K: tl.constexpr,
):
    """Consume two complete tiles with one online-softmax state update."""
    group = tl.arange(0, 4)
    within_group = tl.arange(0, 4)
    key0, value0, valid_group0 = _subpage_offsets(
        subpages, row, tile0, group, True, skt, svt, SUBPAGES, OFFSET_I32, PACK_K
    )
    key1, value1, valid_group1 = _subpage_offsets(
        subpages,
        row,
        tile1,
        group,
        tile1_active,
        skt,
        svt,
        SUBPAGES,
        OFFSET_I32,
        PACK_K,
    )
    valid0_2d = valid_group0[:, None] & (within_group[None, :] < 4)
    valid1_2d = valid_group1[:, None] & (within_group[None, :] < 4)
    valid0 = tl.reshape(valid0_2d, (16,))
    valid1 = tl.reshape(valid1_2d, (16,))
    scale: tl.constexpr = (DIM**-0.5) * 1.4426950408889634

    if PACK_K:
        keys0 = _load_packed_key(packed_k, key0, valid_group0, DIM)
    else:
        keys0 = _load_mapped_payload(
            k_ptr,
            key0,
            valid_group0,
            kv_head,
            skt,
            skh,
            DIM,
            CACHE_MODIFIER,
            EVICTION,
            FLAT_KV,
        )
    scores0 = tl.trans(tl.dot(keys0, tl.trans(query))) * scale
    scores0 = tl.where(valid0[None, :], scores0, -1.0e20)
    if PACK_K:
        keys1 = _load_packed_key(packed_k, key1, valid_group1, DIM)
    else:
        keys1 = _load_mapped_payload(
            k_ptr,
            key1,
            valid_group1,
            kv_head,
            skt,
            skh,
            DIM,
            CACHE_MODIFIER,
            EVICTION,
            FLAT_KV,
        )
    scores1 = tl.trans(tl.dot(keys1, tl.trans(query))) * scale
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

    values0 = _load_mapped_payload(
        v_ptr,
        value0,
        valid_group0,
        kv_head,
        svt,
        svh,
        DIM,
        CACHE_MODIFIER,
        EVICTION,
        FLAT_KV,
    )
    if NATIVE_ACC:
        accumulator = tl.dot(
            tl.trans(values0),
            tl.trans(probabilities0.to(values0.dtype)),
            acc=accumulator * alpha[None, :],
        )
    else:
        accumulator = tl.trans(
            tl.dot(
                tl.trans(values0),
                tl.trans(probabilities0.to(values0.dtype)),
                acc=tl.trans(accumulator * alpha[:, None]),
            )
        )
    values1 = _load_mapped_payload(
        v_ptr,
        value1,
        valid_group1,
        kv_head,
        svt,
        svh,
        DIM,
        CACHE_MODIFIER,
        EVICTION,
        FLAT_KV,
    )
    if NATIVE_ACC:
        accumulator = tl.dot(
            tl.trans(values1),
            tl.trans(probabilities1.to(values1.dtype)),
            acc=accumulator,
        )
    else:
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


@triton.jit
def _mapped_four(
    k_ptr,
    v_ptr,
    subpages,
    query,
    accumulator,
    denom,
    maximum,
    row,
    kv_head,
    tile_base,
    skt,
    skh,
    svt,
    svh,
    DIM: tl.constexpr,
    SUBPAGES: tl.constexpr,
    OFFSET_I32: tl.constexpr,
):
    # Four complete, sorted tiles share one softmax maximum. Keep scores and
    # address metadata live across the two loops, and consume each V tile once.
    group = tl.arange(0, 4)
    lane = tl.arange(0, 4)
    scale: tl.constexpr = (DIM**-0.5) * 1.4426950408889634
    info = ()
    next_max = maximum
    for i in tl.static_range(4):
        key_base, value_base, group_valid = _subpage_offsets(
            subpages,
            row,
            tile_base + i,
            group,
            True,
            skt,
            svt,
            SUBPAGES,
            OFFSET_I32,
            False,
        )
        valid = tl.reshape(group_valid[:, None] & (lane[None, :] < 4), (16,))
        keys = _load_mapped_payload(
            k_ptr, key_base, group_valid, kv_head, skt, skh, DIM, "", "", False
        )
        scores = tl.trans(tl.dot(keys, tl.trans(query))) * scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(next_max, tl.max(scores, axis=1))
        info += ((scores, valid, value_base, group_valid),)

    alpha = tl.math.exp2(maximum - next_max)
    native = tl.trans(accumulator * alpha[:, None])
    denom *= alpha
    for i in tl.static_range(4):
        scores, valid, value_base, group_valid = info[i]
        probability = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        values = _load_mapped_payload(
            v_ptr, value_base, group_valid, kv_head, svt, svh, DIM, "", "", False
        )
        native = tl.dot(
            tl.trans(values), tl.trans(probability.to(values.dtype)), acc=native
        )
        denom += tl.sum(probability, axis=1)
    return tl.trans(native), denom, next_max


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _mapped_mma(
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
    subpages,
    packed_k,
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
    SUBPAGES: tl.constexpr,
    OFFSET_I32: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    EVICTION: tl.constexpr,
    FLAT_KV: tl.constexpr,
    NATIVE_ACC: tl.constexpr,
    PACK_K: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    FORWARD: tl.constexpr,
    FIX_FULL_PAIRS: tl.constexpr,
    PAIR_UNROLL: tl.constexpr,
    FOUR_TILES: tl.constexpr,
    CONTIGUOUS_SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    head_stream = tl.program_id(1)
    split = tl.program_id(2)
    kv_head = head_stream // HEAD_GROUPS
    head_group = head_stream % HEAD_GROUPS
    head0 = kv_head * GQA_GROUP_SIZE + head_group * HEAD_TILE
    req = tl.load(req_ptr + row)
    safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)
    count = tl.minimum(TOPK, tl.maximum(0, tl.load(indices_ptr + row * sir + TOPK)))
    dim = tl.arange(0, DIM)
    heads = tl.arange(0, HEAD_TILE)
    q_base = q_ptr + row * sqr + (head0 + heads) * sqh
    head_valid = (head_group * HEAD_TILE + heads) < GQA_GROUP_SIZE
    query = tl.load(q_base[:, None] + dim[None, :], head_valid[:, None], other=0.0)
    maximum = tl.full((HEAD_TILE,), -1.0e20, tl.float32)
    denom = tl.zeros((HEAD_TILE,), tl.float32)
    if NATIVE_ACC:
        accumulator = tl.zeros((DIM, HEAD_TILE), tl.float32)
    else:
        accumulator = tl.zeros((HEAD_TILE, DIM), tl.float32)

    tile_end = tl.minimum(TILES, tl.cdiv(count, 16))
    full_tiles = tl.minimum(TILES, count // 16)
    # Split 0 owns the only possibly partial tile. The remaining tiles are
    # complete and traverse from high to low index in round-robin split order.
    if (split == 0) & (tile_end > full_tiles):
        tail_acc = tl.trans(accumulator) if NATIVE_ACC else accumulator
        tail_acc, denom, maximum = _grouped_tile(
            q_ptr,
            k_ptr,
            v_ptr,
            indices_ptr,
            table_ptr,
            query,
            q_base,
            head_valid,
            tail_acc,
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
            K64=False,
            MASK_COUNT=True,
            TRANSPOSE_QK=True,
        )
        accumulator = tl.trans(tail_acc) if NATIVE_ACC else tail_acc
    STRIDE: tl.constexpr = 1 if CONTIGUOUS_SPLITS else SPLITS
    if CONTIGUOUS_SPLITS:
        tiles_per_split = tl.cdiv(full_tiles, SPLITS)
        rank_begin = split * tiles_per_split
        rank_end = tl.minimum(rank_begin + tiles_per_split, full_tiles)
    else:
        rank_begin = split
        rank_end = full_tiles
    if PAIR_TILES:
        FIXED_SPLIT_TILES: tl.constexpr = 128 // SPLITS
        full_pair_path = False
        if FIX_FULL_PAIRS & (SPLITS <= 8) & (TOPK >= 2048):
            if (SPLITS == 1) | (CONTIGUOUS_SPLITS & (128 % (2 * SPLITS) == 0)):
                full_pair_path = count == 2048
        if full_pair_path:
            if FOUR_TILES and SPLITS == 1:
                for rank in tl.range(0, 128, 4, loop_unroll_factor=PAIR_UNROLL):
                    accumulator, denom, maximum = _mapped_four(
                        k_ptr,
                        v_ptr,
                        subpages,
                        query,
                        accumulator,
                        denom,
                        maximum,
                        row,
                        kv_head,
                        rank,
                        skt,
                        skh,
                        svt,
                        svh,
                        DIM,
                        SUBPAGES,
                        OFFSET_I32,
                    )
            else:
                for local_rank in tl.range(
                    0, FIXED_SPLIT_TILES, 2, loop_unroll_factor=PAIR_UNROLL
                ):
                    rank = split * FIXED_SPLIT_TILES + local_rank
                    tile0 = rank if FORWARD else 127 - rank
                    tile1 = tile0 + 1 if FORWARD else tile0 - 1
                    accumulator, denom, maximum = _mapped_pair(
                        k_ptr,
                        v_ptr,
                        subpages,
                        packed_k,
                        query,
                        accumulator,
                        denom,
                        maximum,
                        row,
                        kv_head,
                        tile0,
                        tile1,
                        True,
                        skt,
                        skh,
                        svt,
                        svh,
                        DIM=DIM,
                        SUBPAGES=SUBPAGES,
                        OFFSET_I32=OFFSET_I32,
                        CACHE_MODIFIER=CACHE_MODIFIER,
                        EVICTION=EVICTION,
                        FLAT_KV=FLAT_KV,
                        NATIVE_ACC=NATIVE_ACC,
                        PACK_K=PACK_K,
                    )
        else:
            for rank in tl.range(
                rank_begin, rank_end, 2 * STRIDE, loop_unroll_factor=PAIR_UNROLL
            ):
                tile0 = rank if FORWARD else full_tiles - 1 - rank
                tile1 = tile0 + STRIDE if FORWARD else tile0 - STRIDE
                tile1_live = rank + STRIDE < rank_end
                accumulator, denom, maximum = _mapped_pair(
                    k_ptr,
                    v_ptr,
                    subpages,
                    packed_k,
                    query,
                    accumulator,
                    denom,
                    maximum,
                    row,
                    kv_head,
                    tile0,
                    tile1,
                    tile1_live,
                    skt,
                    skh,
                    svt,
                    svh,
                    DIM=DIM,
                    SUBPAGES=SUBPAGES,
                    OFFSET_I32=OFFSET_I32,
                    CACHE_MODIFIER=CACHE_MODIFIER,
                    EVICTION=EVICTION,
                    FLAT_KV=FLAT_KV,
                    NATIVE_ACC=NATIVE_ACC,
                    PACK_K=PACK_K,
                )
    else:
        for reverse_rank in range(rank_begin, rank_end, STRIDE):
            tile = reverse_rank if FORWARD else full_tiles - 1 - reverse_rank
            accumulator, denom, maximum = _mapped_tile(
                k_ptr,
                v_ptr,
                subpages,
                packed_k,
                query,
                accumulator,
                denom,
                maximum,
                row,
                kv_head,
                tile,
                skt,
                skh,
                svt,
                svh,
                DIM=DIM,
                SUBPAGES=SUBPAGES,
                OFFSET_I32=OFFSET_I32,
                CACHE_MODIFIER=CACHE_MODIFIER,
                EVICTION=EVICTION,
                FLAT_KV=FLAT_KV,
                NATIVE_ACC=NATIVE_ACC,
                PACK_K=PACK_K,
            )

    if NATIVE_ACC:
        accumulator = tl.trans(accumulator)
    has_values = denom > 0
    result = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(denom[:, None], 1.0e-20),
        0.0,
    )
    active_heads = head_group * HEAD_TILE + heads < GQA_GROUP_SIZE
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


# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors


@triton.jit
def _read_groups(
    indices,
    row,
    stride,
    WIDTH: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    TRUST_GROUPS: tl.constexpr,
):
    count = tl.load(indices + row * stride + WIDTH)
    count = tl.minimum(tl.maximum(count, 0), WIDTH)
    first_col = tl.arange(0, GROUP_TILE) * 4
    first = tl.load(indices + row * stride + first_col, first_col < count, other=-1)
    if TRUST_GROUPS:
        grouped = True
    else:
        lane = tl.arange(0, 4)
        columns = first_col[:, None] + lane[None, :]
        tokens = tl.load(indices + row * stride + columns, columns < count, other=-1)
        consecutive = ((first >= 0) & (first % 4 == 0))[:, None] & (
            tokens == first[:, None] + lane[None, :]
        )
        invalid_group = (first[:, None] < 0) & (tokens < 0)
        mismatch = (columns < count) & ~(consecutive | invalid_group)
        grouped = tl.sum(tl.sum(mismatch.to(tl.int32), 1), 0) == 0
    return count, first, grouped


@triton.jit
def _row_is_grouped(
    indices, row, stride, WIDTH: tl.constexpr, GROUP_TILE: tl.constexpr
):
    _, _, grouped = _read_groups(indices, row, stride, WIDTH, GROUP_TILE, False)
    return grouped


@triton.jit
def _prepare_subpages(
    indices,
    table,
    requests,
    flags,
    subpages,
    index_stride,
    table_stride,
    num_requests,
    num_pages,
    WIDTH: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    FULL_GROUP_TILE: tl.constexpr,
    SUBPAGES: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    TRUST_GROUPS: tl.constexpr,
    SORT_SUBPAGES: tl.constexpr,
):
    row = tl.program_id(0)
    if TRUST_GROUPS:
        count, first, grouped = _read_groups(
            indices, row, index_stride, WIDTH, FULL_GROUP_TILE, True
        )
    else:
        count, first, grouped = _read_groups(
            indices, row, index_stride, WIDTH, GROUP_TILE, False
        )
    if not TRUST_GROUPS:
        tl.store(flags + row, grouped.to(tl.int8))
    if grouped:
        group = tl.arange(0, FULL_GROUP_TILE)
        if not TRUST_GROUPS and FULL_GROUP_TILE != GROUP_TILE:
            first_col = group * 4
            mapping_tokens = tl.load(
                indices + row * index_stride + first_col,
                first_col < count,
                other=-1,
            )
        else:
            mapping_tokens = first
        request = tl.load(requests + row)
        # Only full 16-token tiles use this table. The masked tail retains its
        # original token order and is processed by the existing tail kernel.
        full_groups = count // 16 * 4
        token = tl.maximum(mapping_tokens, 0)
        logical_page = token // PAGE
        valid = (
            (group < full_groups)
            & (mapping_tokens >= 0)
            & (logical_page < TABLE_WIDTH)
            & (request >= 0)
            & (request < num_requests)
        )
        phys_page = tl.load(
            table + request * table_stride + logical_page, valid, other=-1
        )
        valid = valid & (phys_page >= 0) & (phys_page < num_pages)
        physical_subpage = phys_page * (PAGE // 4) + (token % PAGE) // 4
        if SORT_SUBPAGES:
            sentinel: tl.constexpr = 2147483647
            # Push padding to the end and retain duplicate selections.
            slot = tl.sort(
                tl.where(valid, physical_subpage, sentinel), descending=False
            )
            slot = tl.where(slot != sentinel, slot, -1)
        else:
            slot = tl.where(valid, physical_subpage, -1)
        tl.store(subpages + row * SUBPAGES + group, slot, group < SUBPAGES)


@triton.jit
def _classify_rows(
    indices, flags, stride, WIDTH: tl.constexpr, GROUP_TILE: tl.constexpr
):
    row = tl.program_id(0)
    grouped = _row_is_grouped(indices, row, stride, WIDTH, GROUP_TILE)
    tl.store(flags + row, grouped.to(tl.int8))


@triton.jit(do_not_specialize=["rows", "nrequests"])
def _dispatch_mma(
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
    flags,
    subpages,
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
    SUBPAGES: tl.constexpr,
    PREMAP: tl.constexpr,
    FLASH_SCHEDULE: tl.constexpr,
    OFFSET_I32: tl.constexpr,
    TRUST_GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    if TRUST_GROUPS:
        grouped = True
    else:
        grouped = tl.load(flags + row) != 0

    if grouped:
        if PREMAP:
            _mapped_mma(
                q,
                k,
                v,
                indices,
                table,
                requests,
                partial,
                lse,
                out,
                gate,
                subpages,
                k,
                q_row,
                q_head,
                k_page,
                k_token,
                k_head,
                v_page,
                v_token,
                v_head,
                index_row,
                table_row,
                out_row,
                out_head,
                rows,
                npages,
                nrequests,
                TOPK=WIDTH,
                PAGE=PAGE,
                TABLE_WIDTH=TABLE_WIDTH,
                DIM=DIM,
                TILES=tl.cdiv(WIDTH, 16),
                SPLITS=SPLITS,
                NUM_QUERY_HEADS=HEADS,
                GQA_GROUP_SIZE=HEADS_PER_KV,
                HEAD_GROUPS=HEAD_GROUPS,
                PAIR_TILES=PAIRED,
                GATED=GATED,
                SUBPAGES=SUBPAGES,
                OFFSET_I32=OFFSET_I32,
                CACHE_MODIFIER="",
                FLAT_KV=False,
                HEAD_TILE=16,
                NATIVE_ACC=False,
                PACK_K=False,
                FORWARD=FLASH_SCHEDULE,
                FIX_FULL_PAIRS=FLASH_SCHEDULE,
                PAIR_UNROLL=(8 if FLASH_SCHEDULE else None),
                FOUR_TILES=False,
                EVICTION="",
                CONTIGUOUS_SPLITS=False,
            )
        else:
            _grouped_mma(
                q,
                k,
                v,
                indices,
                table,
                requests,
                partial,
                lse,
                out,
                gate,
                q_row,
                q_head,
                k_page,
                k_token,
                k_head,
                v_page,
                v_token,
                v_head,
                index_row,
                table_row,
                out_row,
                out_head,
                rows,
                npages,
                nrequests,
                TOPK=WIDTH,
                PAGE=PAGE,
                TABLE_WIDTH=TABLE_WIDTH,
                DIM=DIM,
                TILES=tl.cdiv(WIDTH, 16),
                SPLITS=SPLITS,
                NUM_QUERY_HEADS=HEADS,
                GQA_GROUP_SIZE=HEADS_PER_KV,
                HEAD_GROUPS=HEAD_GROUPS,
                PAIR_TILES=PAIRED,
                GATED=GATED,
                K64=False,
            )
    if not TRUST_GROUPS and not grouped:
        _generic_mma(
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
            WIDTH=WIDTH,
            PAGE=PAGE,
            TABLE_WIDTH=TABLE_WIDTH,
            DIM=DIM,
            HEADS=HEADS,
            HEADS_PER_KV=HEADS_PER_KV,
            HEAD_GROUPS=HEAD_GROUPS,
            SHARED_STRIDES=SHARED_STRIDES,
            SPLITS=SPLITS,
            PAIRED=PAIRED,
            GATED=GATED,
        )


def _run_layout_mma(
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
    flash_schedule=False,
):
    _check_inputs(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)
    rows, heads, dim = q.shape
    kv_heads = k_cache.shape[2]
    heads_per_kv = heads // kv_heads
    width = logical_indices.shape[1] - 1
    page_size = k_cache.shape[1]
    if dim != 256 or heads_per_kv < 2 or page_size % 4 or width > 8192:
        return _run_generic_mma(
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
            output_gate=output_gate,
        )
    if out is None:
        out = torch.empty_like(q)
    if not rows:
        return out

    head_groups = triton.cdiv(heads_per_kv, 16)
    streams = kv_heads * head_groups
    _, _, _, splits = _select_config(
        rows,
        streams,
        use_prefill_config,
        width,
        backend="mma",
        selection_count_hint=selection_count_hint,
    )
    partial = lse = out
    if splits > 1:
        partial = torch.empty(
            (splits, rows, heads, dim), device=q.device, dtype=torch.float32
        )
        lse = torch.empty((splits, rows, heads), device=q.device, dtype=torch.float32)

    gate = out if output_gate is None else output_gate
    group_tile = triton.next_power_of_2(triton.cdiv(width, 4))
    premap = all(
        cache.stride(0) == page_size * cache.stride(1) for cache in (k_cache, v_cache)
    )
    sort_subpages = rows >= 4096 and block_table.shape[0] <= 64
    subpages_per_row = triton.cdiv(width, 4)
    subpages = out
    trusted = compress_ratio == 4
    flags = out
    if not trusted:
        flags = torch.empty((rows,), dtype=torch.int8, device=q.device)
        if not premap:
            _classify_rows[(rows,)](
                logical_indices,
                flags,
                logical_indices.stride(0),
                width,
                group_tile,
                num_warps=4,
                num_stages=1,
            )

    if premap:
        full_group_tile = (
            triton.next_power_of_2(max(1, (width // 16) * 4))
            if flash_schedule
            else group_tile
        )
        subpages = torch.empty(
            (rows, subpages_per_row), dtype=torch.int32, device=q.device
        )
        _prepare_subpages[(rows,)](
            logical_indices,
            block_table,
            token_to_req,
            flags,
            subpages,
            logical_indices.stride(0),
            block_table.stride(0),
            block_table.shape[0],
            k_cache.shape[0],
            width,
            group_tile,
            full_group_tile,
            subpages_per_row,
            page_size,
            block_table.shape[1],
            trusted,
            sort_subpages,
            num_warps=4,
            num_stages=1,
        )
    # Bound all element displacements relative to the cache view's data pointer.
    offset_i32 = premap and all(
        sum((size - 1) * stride for size, stride in zip(cache.shape, cache.stride()))
        < 2**31
        for cache in (k_cache, v_cache)
    )

    width_for_policy = (
        width if selection_count_hint is None else min(width, selection_count_hint)
    )
    _dispatch_mma[(rows, streams, splits)](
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
        flags,
        subpages,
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
        PAGE=page_size,
        TABLE_WIDTH=block_table.shape[1],
        DIM=dim,
        HEADS=heads,
        HEADS_PER_KV=heads_per_kv,
        HEAD_GROUPS=head_groups,
        SHARED_STRIDES=k_cache.stride()[:2] == v_cache.stride()[:2],
        SPLITS=splits,
        PAIRED=width_for_policy >= 1024 or rows * width_for_policy >= 400_000,
        GATED=output_gate is not None,
        SUBPAGES=subpages_per_row,
        PREMAP=premap,
        FLASH_SCHEDULE=flash_schedule,
        OFFSET_I32=offset_i32,
        TRUST_GROUPS=trusted,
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
            num_warps=_merge_warps(splits),
            num_stages=1,
        )
    return out


def qsa_sparse_paged_attention_mma(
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
    """Vendor-compatible BF16 small operator."""
    return _run_layout_mma(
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


# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors


def _select_fp8_launch_config(rows):
    # Frozen experiment 164 policy.
    cfg = dict(
        qk_n=128,
        pv_n=64,
        qk_warps=4,
        pv_warps=4,
        out_dim=128,
        k_dn=True,
        qk_mode="chunked",
        qk_chunk=64,
        pv_splits=1,
    )
    if rows <= 8:
        cfg.update(pv_splits=8)
    elif rows <= 256:
        cfg.update(pv_splits=4)
        if rows == 32:
            cfg.update(qk_n=64, pv_n=128)
    elif rows > 512:
        cfg.update(qk_n=256)
    return cfg


def qsa_sparse_paged_attention_vllm(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
    compress_ratio: int | None = None,
    selection_count_hint: int | None = None,
) -> torch.Tensor:
    """Run packed QSA with optional MetaX BF16 dispatch metadata and a gate."""
    if k_cache.dtype == torch.float8_e4m3fn:
        return qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            out=out,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
        )

    if (
        output_gate.numel() != q.numel()
        or output_gate.dtype not in (torch.bfloat16, torch.float32)
        or output_gate.device != q.device
        or not output_gate.is_contiguous()
    ):
        raise ValueError("Invalid QSA output gate")
    if (
        out is not None
        and out.numel()
        and out.untyped_storage().data_ptr() == output_gate.untyped_storage().data_ptr()
    ):
        raise ValueError("QSA output shares storage with the gate")
    if compress_ratio is not None or selection_count_hint is not None:
        attention = qsa_sparse_paged_attention(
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
        return apply_output_gate(attention, output_gate)
    return _run_layout_mma(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        output_gate=output_gate,
        flash_schedule=True,
    )


def qsa_sparse_paged_attention_flash(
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
    """Pure Triton with the grouped layout used by the vendor Flash path."""
    return _run_layout_mma(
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
        flash_schedule=True,
    )


def qsa_sparse_paged_attention_fma(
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
    """Run the vector kernel, sharing each K/V load across three query heads."""
    return _run_vendor_attention(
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
        prefer_fma=True,
    )


def _select_bf16_path(
    q, k_cache, v_cache, logical_indices, compress_ratio, selection_count_hint
):
    # Match the MetaX v0.29/v0.30 host routing. The kernels retain their own
    # launch policies once a path is selected.
    page_size = k_cache.shape[1]
    grouped = compress_ratio == 4 and page_size % 4 == 0
    flash_enabled = os.environ.get("VLLM_METAX_QSA_FLASH_SUBPAGES", "1").lower()
    if (
        grouped
        and flash_enabled not in ("0", "false")
        and k_cache.stride() == v_cache.stride()
        and k_cache.stride(0) == page_size * k_cache.stride(1)
    ):
        return "flash"

    fusion_enabled = os.environ.get("VLLM_METAX_QSA_FUSED_GQA", "1").lower()
    if grouped and q.shape[2] == 256 and fusion_enabled not in ("0", "false"):
        count = selection_count_hint
        if count is not None:
            count = min(max(count, 0), logical_indices.shape[1] - 1)
        kv_heads = k_cache.shape[2]
        return _select_attention_backend(
            q.shape[0], kv_heads, q.shape[1] // kv_heads, count
        )
    return "fma"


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
    *,
    k_scale: float | None = None,
    v_scale: float | None = None,
    output_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run vendor-aligned BF16 attention or FP8 KV with scales and fused gate."""
    if k_cache.dtype == torch.float8_e4m3fn:
        if output_gate is None:
            raise ValueError("MetaX FP8 QSA requires an output gate")
        return _fp8_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            out=out,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
            **_select_fp8_launch_config(q.shape[0]),
        )
    if k_scale is not None or v_scale is not None or output_gate is not None:
        raise ValueError("MetaX BF16 vendor attention takes no KV scales or gate")

    path = _select_bf16_path(
        q, k_cache, v_cache, logical_indices, compress_ratio, selection_count_hint
    )
    operator = {
        "flash": qsa_sparse_paged_attention_flash,
        "fma": qsa_sparse_paged_attention_fma,
        "mma": qsa_sparse_paged_attention_mma,
    }[path]
    return operator(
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
