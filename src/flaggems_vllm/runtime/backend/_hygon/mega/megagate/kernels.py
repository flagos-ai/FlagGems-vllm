# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.standard import bitonic_merge


@triton.jit
def _project_tile(
    X,
    W,
    rows,
    experts,
    T,
    split,
    H: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    UNROLL: tl.constexpr = None,
    ACTIVATION_ORDER: tl.constexpr = None,
):
    tl.static_assert(H % (SPLITS * BK) == 0)
    k = split * (H // SPLITS) + tl.arange(0, BK)
    input_rows = tl.minimum(rows, T - 1)
    if ACTIVATION_ORDER is not None:
        x_ptr = X + k[:, None] + input_rows[None, :] * H
    else:
        x_ptr = X + input_rows[:, None] * H + k[None, :]
    w_ptr = W + experts[:, None] * H + k[None, :]
    if TRANSPOSE:
        acc = tl.full((BN, BM), 0, tl.float32)
    else:
        acc = tl.full((BM, BN), 0, tl.float32)
    for _ in tl.range(H // (SPLITS * BK), loop_unroll_factor=UNROLL):
        if ACTIVATION_ORDER == "weight_first":
            b = tl.load(w_ptr)
            a = tl.load(x_ptr)
        else:
            a = tl.load(x_ptr)
            b = tl.load(w_ptr)
        if TRANSPOSE:
            if ACTIVATION_ORDER is None:
                a = tl.trans(a)
            acc = tl.dot(b, a, acc)
        else:
            acc = tl.dot(a, tl.trans(b), acc)
        x_ptr += BK
        w_ptr += BK
    if TRANSPOSE:
        acc = tl.trans(acc)
    return acc


@triton.jit
def _rank_key(score, expert):
    bits = score.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)
    return (ordered.to(tl.uint64) << 32) | (65535 - expert).to(tl.uint64)


@triton.jit
def _softmax_keys(logits, experts):
    # Order BF16 values as unsigned integers and break ties by expert ID.
    bits = logits.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    ordered = tl.where((bits >> 15) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    return (ordered << 16) | (65535 - experts[None, :]).to(tl.uint32)


@triton.jit
def _softmax_logits(keys):
    ordered = keys >> 16
    bits = tl.where((ordered & 0x8000) != 0, ordered ^ 0x8000, ordered ^ 0xFFFF)
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


@triton.jit
def _store_routes(
    weights,
    keys,
    Weights,
    Indices,
    t,
    T,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    SOFTMAX: tl.constexpr,
):
    pad: tl.constexpr = triton.next_power_of_2(TOPK)
    slot = tl.arange(0, pad)
    valid_slot = slot[None, :] < TOPK
    if SOFTMAX:
        maximum = tl.max(tl.where(valid_slot, weights, -float("inf")), 1)
        weights = tl.exp(weights - maximum[:, None])
    denominator = tl.sum(tl.where(valid_slot, weights, 0.0), 1)
    out_offset = t[:, None] * TOPK + slot[None, :]
    out_mask = (t[:, None] < T) & valid_slot
    selected = 65535 - (keys & 65535).to(tl.int32)
    tl.store(Weights + out_offset, (weights / denominator[:, None]) * SCALE, out_mask)
    tl.store(Indices + out_offset, selected, out_mask)


@triton.jit
def _sqrt_softplus(logits):
    softplus = tl.maximum(logits, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(logits)))
    return tl.sqrt(tl.where(logits < -15.0, tl.exp(logits), softplus))


@triton.jit
def _route_epilogue(
    logits,
    Bias,
    Weights,
    Indices,
    t,
    T,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    KIND: tl.constexpr,
    ROWS: tl.constexpr,
):
    e = tl.arange(0, E)
    if KIND == 0:
        scores = _sqrt_softplus(logits)
        ranking = scores + tl.load(Bias + e)[None, :]
    else:
        logits = logits.to(tl.bfloat16).to(tl.float32)
        if KIND == 1:
            scores = tl.sigmoid(logits)
            ranking = scores + tl.load(Bias + e)[None, :]
            grouped = tl.reshape(ranking, (ROWS, 8, 32))
            group_ranking = tl.sum(tl.topk(grouped, 2), 2)
            group = tl.arange(0, 8)
            group_keys = tl.topk(_rank_key(group_ranking, group[None, :]), 4)
            group_ids = 65535 - (group_keys & 65535).to(tl.int32)
            group_bits = tl.sum(1 << group_ids, 1)
            keep = ((group_bits[:, None] >> (e[None, :] // 32)) & 1) != 0
            ranking = tl.where(keep, ranking, -float("inf"))
        else:
            ranking = logits

    pad: tl.constexpr = triton.next_power_of_2(TOPK)
    if KIND == 2:
        keys = tl.topk(_softmax_keys(ranking, e), pad)
        weights = _softmax_logits(keys)
    else:
        keys = tl.topk(_rank_key(ranking, e[None, :]), pad)
        weights = tl.gather(scores, 65535 - (keys & 65535).to(tl.int32), axis=1)
    _store_routes(weights, keys, Weights, Indices, t, T, TOPK, SCALE, KIND == 2)


@triton.jit
def _direct_megagate(
    X,
    W,
    Bias,
    Weights,
    Indices,
    T,
    H: tl.constexpr,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    KIND: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    experts = tl.arange(0, E)
    logits = _project_tile(X, W, rows, experts, T, 0, H, 1, BM, E, 64, False)
    _route_epilogue(logits, Bias, Weights, Indices, rows, T, E, TOPK, SCALE, KIND, BM)


@triton.jit
def _publish_partial(counter, WORKGROUPS: tl.constexpr, WARPS: tl.constexpr):
    # Hygon uses 64-lane waves. Publish once per wave so every wave releases
    # its own global stores before the last workgroup consumes the partials.
    lanes = tl.arange(0, WARPS * 64)
    leaders = lanes % 64 == 0
    tickets = tl.atomic_add(
        counter + tl.full((WARPS * 64,), 0, tl.int32),
        1,
        leaders,
        sem="acq_rel",
        scope="gpu",
    )
    last_ticket = tl.max(tl.where(leaders, tickets, -1), axis=0)
    return last_ticket == WORKGROUPS * WARPS - 1


@triton.jit
def _tile_coords(T, BM: tl.constexpr, BLOCKS: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    if GROUP_M:
        first = pid // (GROUP_M * BLOCKS) * GROUP_M
        span = tl.minimum(tl.cdiv(T, BM) - first, GROUP_M)
        inner = pid % (GROUP_M * BLOCKS)
        return first + inner % span, inner // span
    return pid // BLOCKS, pid % BLOCKS


@triton.jit
def _finish_tile(counter):
    tl.debug_barrier()
    tl.atomic_xchg(counter, 0, sem="release", scope="gpu")


@triton.jit
def _tiled_megagate(
    X,
    W,
    Bias,
    Partial,
    Arrivals,
    Weights,
    Indices,
    T,
    H: tl.constexpr,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    KIND: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLITS: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    ROWS: tl.constexpr,
    REDUCE_SPLITS: tl.constexpr,
    ACTIVE_ROWS: tl.constexpr,
    BK: tl.constexpr,
    SHORT_PROJECTION: tl.constexpr,
    WARPS: tl.constexpr,
):
    n_blocks: tl.constexpr = E // BN
    tile, expert_tile = _tile_coords(T, ACTIVE_ROWS, n_blocks, 0)
    split = tl.program_id(1)
    local_rows = tl.arange(0, BM)
    rows = tile * ACTIVE_ROWS + tl.minimum(local_rows, ACTIVE_ROWS - 1)
    experts = expert_tile * BN + tl.arange(0, BN)
    if SHORT_PROJECTION:
        accum = _project_grouped(
            X, W, rows, experts, T, split, H, BM, BN, BK, SPLITS, False
        )
    else:
        accum = _project_tile(
            X, W, rows, experts, T, split, H, SPLITS, BM, BN, BK, TRANSPOSE
        )
    if REDUCE_SPLITS:
        offsets = (rows[:, None] * SPLITS + split) * E + experts[None, :]
    else:
        offsets = (split * T + rows[:, None]) * E + experts[None, :]
    mask = (rows[:, None] < T) & (local_rows[:, None] < ACTIVE_ROWS)
    tl.store(Partial + offsets, accum, mask)

    if _publish_partial(Arrivals + tile, n_blocks * SPLITS, WARPS):
        e = tl.arange(0, E)
        valid_rows = tl.minimum(T - tile * ACTIVE_ROWS, ACTIVE_ROWS)
        for start in range(tl.cdiv(valid_rows, ROWS)):
            t = tile * ACTIVE_ROWS + start * ROWS + tl.arange(0, ROWS)
            if REDUCE_SPLITS:
                # Keep one row's split fragments together and reduce them in parallel.
                kparts = tl.arange(0, SPLITS)
                offset = (t[:, None, None] * SPLITS + kparts[None, :, None]) * E
                partials = tl.load(
                    Partial + offset + e[None, None, :], t[:, None, None] < T, other=0
                )
                logits = tl.sum(partials, axis=1)
            else:
                offset = t[:, None] * E + e[None, :]
                logits = tl.load(Partial + offset, t[:, None] < T, other=0).to(
                    tl.float32
                )
                for kpart in tl.static_range(1, SPLITS):
                    logits += tl.load(
                        Partial + kpart * T * E + offset, t[:, None] < T, other=0
                    )
            _route_epilogue(
                logits, Bias, Weights, Indices, t, T, E, TOPK, SCALE, KIND, ROWS
            )
        _finish_tile(Arrivals + tile)


@triton.jit
def _project_grouped(
    X,
    W,
    rows,
    experts,
    T,
    split,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
    ALIGNED: tl.constexpr,
    CLAMP_TAIL_ROWS: tl.constexpr = False,
):
    # Grouped GEMM addressing follows FlagGems' Hygon mm projection.
    if ALIGNED:
        aligned_rows = tl.max_contiguous(tl.multiple_of(rows, BM), BM)
        aligned_experts = tl.max_contiguous(tl.multiple_of(experts, BN), BN)
    else:
        aligned_rows = rows
        aligned_experts = experts
    if CLAMP_TAIL_ROWS:
        # The output stores still mask the tail. Clamp the input rows once
        # to keep the GEMM loop's loads unmasked.
        aligned_rows = tl.minimum(rows, T - 1)
    k = split * (H // SPLITS) + tl.arange(0, BK)
    x_ptr = X + aligned_rows[:, None] * H + k[None, :]
    w_ptr = W + k[:, None] + aligned_experts[None, :] * H
    acc = tl.full((BM, BN), 0, tl.float32)
    for step in tl.range(H // (SPLITS * BK), loop_unroll_factor=1):
        if CLAMP_TAIL_ROWS:
            x = tl.load(x_ptr + step * BK)
        else:
            x = tl.load(x_ptr + step * BK, rows[:, None] < T, other=0.0)
        w = tl.load(w_ptr + step * BK)
        acc = tl.dot(x, w, acc, allow_tf32=False)
    return acc


@triton.jit
def _project_experts(
    X,
    W,
    rows,
    experts,
    T,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    GROUP_M: tl.constexpr,
    UNROLL: tl.constexpr = None,
    ACTIVATION_ORDER: tl.constexpr = None,
):
    if GROUP_M:
        # The Qwen 64x64 tile uses unmasked loads even for the last rows.
        clamp: tl.constexpr = BM == 64 and BN == 64 and GROUP_M == 2
        return _project_grouped(
            X, W, rows, experts, T, 0, H, BM, BN, BK, 1, True, clamp
        )
    return _project_tile(
        X, W, rows, experts, T, 0, H, 1, BM, BN, BK, TRANSPOSE, UNROLL, ACTIVATION_ORDER
    )


@triton.jit
def _store_qwen_local_topk(
    Partial,
    accum,
    experts,
    base,
    T,
    expert_tile,
    PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = base + tl.arange(0, ROWS)
    keys = tl.topk(_softmax_keys(accum, experts), PAD)
    offsets = rows[:, None] * WIDTH + expert_tile * PAD + tl.arange(0, PAD)[None, :]
    tl.store(Partial + offsets, keys.to(tl.int32, bitcast=True), rows[:, None] < T)


@triton.jit
def _split_qwen_rows(accum, M: tl.constexpr, N: tl.constexpr):
    return tl.split(tl.permute(tl.reshape(accum, (2, M // 2, N)), (1, 2, 0)))


@triton.jit
def _row_quarters(accum, M: tl.constexpr, N: tl.constexpr):
    first, second = _split_qwen_rows(accum, M, N)
    a, b = _split_qwen_rows(first, M // 2, N)
    c, d = _split_qwen_rows(second, M // 2, N)
    return a, b, c, d


@triton.jit
def _store_qwen_topk_quarters(
    Partial,
    accum,
    experts,
    base,
    T,
    expert_tile,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PAD: tl.constexpr,
    WIDTH: tl.constexpr,
):
    parts = _row_quarters(accum, BM, BN)
    chunk: tl.constexpr = BM // 4
    for i in tl.static_range(4):
        _store_qwen_local_topk(
            Partial,
            parts[i],
            experts,
            base + i * chunk,
            T,
            expert_tile,
            PAD,
            WIDTH,
            chunk,
        )


@triton.jit
def _merge_qwen_sorted(first, second):
    return bitonic_merge(tl.maximum(first, tl.flip(second, -1)), descending=True)


@triton.jit
def _merge_qwen_topk_pairs(
    staged, ROWS: tl.constexpr, PAIRS: tl.constexpr, PAD: tl.constexpr
):
    # Each local list is already descending. Reversing the second list
    # pairs each low-ranked key with a high-ranked key from the other tile.
    lists = tl.reshape(staged, (ROWS, PAIRS, 2, PAD))
    first, second = tl.split(tl.permute(lists, (0, 1, 3, 2)))
    return _merge_qwen_sorted(first, second)


@triton.jit
def _project_qwen_expert_pair(
    X,
    W,
    rows,
    experts,
    extra,
    T,
    has_extra,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EXTRA_N: tl.constexpr,
    BK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    k = tl.arange(0, BK)
    input_rows = tl.minimum(rows, T - 1)
    if EXTRA_N == BN:
        # Lay out the activation loads in the right-hand dot operand's order.
        x_ptr = X + k[:, None] + input_rows[None, :] * H
    else:
        x_ptr = X + input_rows[:, None] * H + k[None, :]
    w_ptr = W + experts[:, None] * H + k[None, :]
    extra_ptr = W + extra[:, None] * H + k[None, :]
    left = tl.full((BN, BM), 0, tl.float32)
    right = tl.full((EXTRA_N, BM), 0, tl.float32)
    for _ in tl.range(H // BK, loop_unroll_factor=UNROLL):
        if EXTRA_N < BN:
            c = tl.load(extra_ptr, has_extra, 0)
            a = tl.trans(tl.load(x_ptr))
            b = tl.load(w_ptr)
            right = tl.dot(c, a, right)
            left = tl.dot(b, a, left)
        else:
            a = tl.load(x_ptr)
            b = tl.load(w_ptr)
            left = tl.dot(b, a, left)
            c = tl.load(extra_ptr)
            right = tl.dot(c, a, right)
        x_ptr += BK
        w_ptr += BK
        extra_ptr += BK
    return tl.trans(left), tl.trans(right)


@triton.jit
def _store_qwen_expert_pair(
    Partial,
    left,
    right,
    experts,
    extra,
    base,
    T,
    expert_tile,
    has_extra,
    GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    PAD: tl.constexpr,
    ROWS: tl.constexpr,
):
    if GROUPS == 2:
        _store_qwen_local_topk(
            Partial, left, experts, base, T, 2 * expert_tile, PAD, WIDTH, ROWS
        )
        _store_qwen_local_topk(
            Partial, right, extra, base, T, 2 * expert_tile + 1, PAD, WIDTH, ROWS
        )
    else:
        first = tl.topk(_softmax_keys(left, experts), PAD)
        second = tl.topk(_softmax_keys(right, extra), PAD)
        keys = _merge_qwen_sorted(first, tl.where(has_extra, second, 0))
        rows = base + tl.arange(0, ROWS)
        offset = rows[:, None] * WIDTH + expert_tile * PAD + tl.arange(0, PAD)[None, :]
        tl.store(Partial + offset, keys.to(tl.int32, bitcast=True), rows[:, None] < T)


@triton.jit
def _qwen_pruned_megagate(
    X,
    W,
    Partial,
    Arrivals,
    Weights,
    Indices,
    T,
    H: tl.constexpr,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    ROWS: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    WARPS: tl.constexpr,
    SPLIT_PRUNE_ROWS: tl.constexpr,
    MERGE_SORTED: tl.constexpr,
    UNROLL: tl.constexpr,
    EXPERT_GROUPS: tl.constexpr,
    ACTIVATION_ORDER: tl.constexpr,
):
    n_blocks: tl.constexpr = E // BN
    pad: tl.constexpr = triton.next_power_of_2(TOPK)
    width: tl.constexpr = n_blocks * pad
    workgroups: tl.constexpr = EXPERT_GROUPS or n_blocks
    tile, expert_tile = _tile_coords(T, BM, workgroups, GROUP_M)
    rows = tile * BM + tl.arange(0, BM)
    if EXPERT_GROUPS:
        # Two workgroups each cover 256 experts. Three cover 192, 192, and 128.
        extra_n: tl.constexpr = BN if EXPERT_GROUPS == 2 else BN // 2
        expert_base = expert_tile * (BN + extra_n)
        experts = expert_base + tl.arange(0, BN)
        has_extra = expert_tile < 2
        extra = tl.where(has_extra, expert_base + BN, 0) + tl.arange(0, extra_n)
        left, right = _project_qwen_expert_pair(
            X, W, rows, experts, extra, T, has_extra, H, BM, BN, extra_n, BK, UNROLL
        )
        left_parts = _row_quarters(left, BM, BN)
        right_parts = _row_quarters(right, BM, extra_n)
        chunk: tl.constexpr = BM // 4
        for i in tl.static_range(4):
            _store_qwen_expert_pair(
                Partial,
                left_parts[i],
                right_parts[i],
                experts,
                extra,
                tile * BM + i * chunk,
                T,
                expert_tile,
                has_extra,
                EXPERT_GROUPS,
                width,
                pad,
                chunk,
            )
    else:
        experts = expert_tile * BN + tl.arange(0, BN)
        accum = _project_experts(
            X,
            W,
            rows,
            experts,
            T,
            H,
            BM,
            BN,
            BK,
            TRANSPOSE,
            GROUP_M,
            UNROLL,
            ACTIVATION_ORDER,
        )
        # An expert below its tile's top-k cannot enter the global top-k.
        if SPLIT_PRUNE_ROWS:
            if BM == 256:
                halves = _split_qwen_rows(accum, BM, BN)
                for i in tl.static_range(2):
                    _store_qwen_topk_quarters(
                        Partial,
                        halves[i],
                        experts,
                        tile * BM + i * (BM // 2),
                        T,
                        expert_tile,
                        BM // 2,
                        BN,
                        pad,
                        width,
                    )
            else:
                _store_qwen_topk_quarters(
                    Partial,
                    accum,
                    experts,
                    tile * BM,
                    T,
                    expert_tile,
                    BM,
                    BN,
                    pad,
                    width,
                )
        else:
            _store_qwen_local_topk(
                Partial, accum, experts, tile * BM, T, expert_tile, pad, width, BM
            )
    if _publish_partial(Arrivals + tile, workgroups, WARPS):
        valid_rows = tl.minimum(T - tile * BM, BM)
        for start in range(tl.cdiv(valid_rows, ROWS)):
            t = tile * BM + start * ROWS + tl.arange(0, ROWS)
            if EXPERT_GROUPS == 3:
                offsets = t[:, None] * width + tl.arange(0, pad)[None, :]
                valid = t[:, None] < T
                first = tl.load(Partial + offsets, valid, 0).to(tl.uint32, bitcast=True)
                second = tl.load(Partial + offsets + pad, valid, 0).to(
                    tl.uint32, bitcast=True
                )
                third = tl.load(Partial + offsets + 2 * pad, valid, 0).to(
                    tl.uint32, bitcast=True
                )
                keys = _merge_qwen_sorted(_merge_qwen_sorted(first, second), third)
            else:
                load_offset = t[:, None] * width + tl.arange(0, width)[None, :]
                staged = tl.load(Partial + load_offset, t[:, None] < T, other=0)
                ranked = staged.to(tl.uint32, bitcast=True)
                if n_blocks == 4 and (
                    SPLIT_PRUNE_ROWS or MERGE_SORTED or EXPERT_GROUPS
                ):
                    pairs = _merge_qwen_topk_pairs(ranked, ROWS, 2, pad)
                    keys = tl.reshape(
                        _merge_qwen_topk_pairs(pairs, ROWS, 1, pad), (ROWS, pad)
                    )
                else:
                    keys = tl.topk(ranked, pad)
            _store_routes(
                _softmax_logits(keys), keys, Weights, Indices, t, T, TOPK, SCALE, True
            )
        _finish_tile(Arrivals + tile)


@triton.jit
def _biased_pruned_megagate(
    X,
    W,
    Bias,
    Keys,
    Scores,
    GroupScores,
    Arrivals,
    Weights,
    Indices,
    T,
    H: tl.constexpr,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    ROWS: tl.constexpr,
    GROUPED: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    WARPS: tl.constexpr,
):
    n_blocks: tl.constexpr = E // BN
    pad: tl.constexpr = triton.next_power_of_2(TOPK)
    group_width: tl.constexpr = 32 if GROUPED else BN
    groups_per_tile: tl.constexpr = BN // group_width
    width: tl.constexpr = (E // group_width) * pad
    tl.static_assert(pad <= 16)
    tile, expert_tile = _tile_coords(T, BM, n_blocks, GROUP_M)
    rows = tile * BM + tl.arange(0, BM)
    experts = expert_tile * BN + tl.arange(0, BN)
    logits = _project_experts(X, W, rows, experts, T, H, BM, BN, BK, TRANSPOSE, GROUP_M)
    bias = tl.load(Bias + experts)[None, :]
    if GROUPED:
        tl.static_assert(E == 256)
        bf16 = logits.to(tl.bfloat16)
        ranking = tl.sigmoid(bf16.to(tl.float32)) + bias
        # Keep the full FP32 rank, the expert tie break, and the BF16 logit
        # in one key. The logit reconstructs the unbiased sigmoid score.
        ordered = _rank_key(ranking, experts[None, :]) & 0xFFFFFFFF00000000
        encoded_experts = (255 - experts[None, :]).to(tl.uint64) << 16
        encoded_logits = bf16.to(tl.uint16, bitcast=True).to(tl.uint64)
        packed = ordered | encoded_experts | encoded_logits
        local_keys = tl.topk(
            tl.reshape(packed, (BM, groups_per_tile, group_width)), pad
        )
        top_ranks = (local_keys >> 32).to(tl.uint32)
        bits = tl.where(
            (top_ranks & 0x80000000) != 0, top_ranks ^ 0x80000000, ~top_ranks
        )
        top_ranks_f32 = bits.to(tl.float32, bitcast=True)
        first_two = tl.arange(0, pad)[None, None, :] < 2
        group_scores = tl.sum(tl.where(first_two, top_ranks_f32, 0.0), 2)
        groups = expert_tile * groups_per_tile + tl.arange(0, groups_per_tile)
        tl.store(
            GroupScores + rows[:, None] * 8 + groups[None, :],
            group_scores,
            rows[:, None] < T,
        )
    else:
        scores = _sqrt_softplus(logits)
        ranking = scores + bias
        rank_keys = tl.reshape(
            _rank_key(ranking, experts[None, :]), (BM, groups_per_tile, group_width)
        )
        local_keys = tl.topk(rank_keys, pad)
        local_ids = 65535 - (local_keys & 65535).to(tl.int32)
        score_groups = tl.reshape(scores, (BM, groups_per_tile, group_width))
        local_scores = tl.gather(score_groups, local_ids % group_width, axis=2)

        # Four bits record the slot of the original unbiased FP32 score.
        slots = tl.arange(0, pad)[None, None, :].to(tl.uint64)
        local_keys = (
            (local_keys & 0xFFFFFFFF00000000) | ((local_keys & 65535) << 4) | slots
        )
    tile_width: tl.constexpr = groups_per_tile * pad
    offset = (
        rows[:, None] * width
        + expert_tile * tile_width
        + tl.arange(0, tile_width)[None, :]
    )
    tl.store(
        Keys + offset,
        tl.reshape(local_keys, (BM, tile_width)).to(tl.int64, bitcast=True),
        rows[:, None] < T,
    )
    if not GROUPED:
        tl.store(
            Scores + offset,
            tl.reshape(local_scores, (BM, tile_width)),
            rows[:, None] < T,
        )

    if _publish_partial(Arrivals + tile, n_blocks, WARPS):
        valid_rows = tl.minimum(T - tile * BM, BM)
        for start in range(tl.cdiv(valid_rows, ROWS)):
            t = tile * BM + start * ROWS + tl.arange(0, ROWS)
            staged_row = t[:, None] * width
            mask = t[:, None] < T
            slots_in_row = tl.arange(0, width)
            staged = tl.load(Keys + staged_row + slots_in_row[None, :], mask, other=0)
            staged_keys = staged.to(tl.uint64, bitcast=True)
            if GROUPED:
                group_ids = tl.arange(0, 8)
                staged_groups = tl.load(
                    GroupScores + t[:, None] * 8 + group_ids[None, :], mask, other=0
                )
                group_keys = tl.topk(_rank_key(staged_groups, group_ids[None, :]), 4)
                chosen = 65535 - (group_keys & 65535).to(tl.int32)
                group_bits = tl.sum(1 << chosen, 1)
                keep = (
                    (group_bits[:, None] >> (slots_in_row[None, :] // pad)) & 1
                ) != 0
                staged_keys = tl.where(keep, staged_keys, 0)
            selected = tl.topk(staged_keys, pad)
            if GROUPED:
                bf16_payload = (
                    (selected & 65535).to(tl.uint16).to(tl.bfloat16, bitcast=True)
                )
                weights = tl.sigmoid(bf16_payload.to(tl.float32))
                expert_keys = 65280 + ((selected >> 16) & 255)
            else:
                expert_keys = (selected >> 4) & 65535
                expert_ids = 65535 - expert_keys.to(tl.int32)
                column = expert_ids // group_width * pad + (selected & 15).to(tl.int32)
                weights = tl.load(Scores + staged_row + column, mask, other=0)
            _store_routes(
                weights, expert_keys, Weights, Indices, t, T, TOPK, SCALE, False
            )
        _finish_tile(Arrivals + tile)
