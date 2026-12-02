# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
#
# Paired MMA adapted from MetaX-MACA/vLLM-metax v0.29.0:
# https://github.com/MetaX-MACA/vLLM-metax/blob/v0.29.0/vllm_metax/models/qwen4_exp/metax/ops/qsa.py

import triton
import triton.language as tl

from ._qsa_grouped_mma import _grouped_tile as _tail_tile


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
        tail_acc, denom, maximum = _tail_tile(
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
