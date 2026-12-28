# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MLU routing with stable expert selection."""
import triton
import triton.language as tl

from flaggems_vllm.ops.grouped_topk import _legacy_sigmoid


@triton.jit
def _score(value, SIGMOID: tl.constexpr, FAST: tl.constexpr):
    if SIGMOID:
        if FAST:
            return tl.sigmoid(value.to(tl.float32))
        else:
            return _legacy_sigmoid(value, value.dtype).to(tl.float32)
    else:
        return value.to(tl.float32)


@triton.jit
def _route(
    scores,
    bias,
    weights,
    ids,
    scale,
    m,
    pitch,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS: tl.constexpr,
    KEEP: tl.constexpr,
    TOPK: tl.constexpr,
    RENORM: tl.constexpr,
    SIGMOID: tl.constexpr,
    FAST: tl.constexpr,
):
    # Stable rank and lowest-index tie break without packed INT64 topk.
    row = tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)
    if row >= m:
        return
    j = tl.arange(0, BLOCK)
    valid = j < EXPERTS
    raw = tl.load(scores + row * pitch + j, valid, 0.0)
    x = _score(raw, SIGMOID, FAST)
    b = tl.load(bias + j, valid, 0.0)
    if FAST:
        rank = x + b.to(tl.float32)
    else:
        # Match the generic API's input-precision sigmoid, bias and group sum.
        rank = (x + b.to(raw.dtype).to(tl.float32)).to(raw.dtype).to(tl.float32)
    live = valid
    if GROUPS > 1:
        width: tl.constexpr = EXPERTS // GROUPS
        padded: tl.constexpr = BLOCK // width
        tiled = tl.reshape(tl.where(valid, rank, -float("inf")), (padded, width))
        col = tl.arange(0, width)[None, :]
        best = tl.max(tiled, 1)
        i = tl.min(tl.where(tiled == best[:, None], col, width), 1)
        second = tl.max(tl.where(col != i[:, None], tiled, -float("inf")), 1)
        priority = best + second
        if not FAST:
            priority = priority.to(raw.dtype).to(tl.float32)
        group = tl.arange(0, padded)
        available = group < GROUPS
        live = j < 0
        for _ in tl.static_range(KEEP):
            value = tl.max(tl.where(available, priority, -float("inf")), 0)
            winner = tl.min(tl.where(available & (priority == value), group, GROUPS), 0)
            live = live | (valid & ((j // width) == winner))
            available = available & (group != winner)
    total = 0.0
    for step in tl.static_range(TOPK):
        value = tl.max(tl.where(live, rank, -float("inf")), 0)
        winner = tl.min(tl.where(live & (rank == value), j, EXPERTS), 0)
        # Nonfinite scores are outside the numerical contract. Keep IDs bounded.
        fallback = tl.min(tl.where(live, j, EXPERTS), 0)
        winner = tl.where(winner == EXPERTS, tl.minimum(fallback, EXPERTS - 1), winner)
        v = _score(tl.load(scores + row * pitch + winner), SIGMOID, FAST)
        tl.store(ids + row * TOPK + step, winner)
        tl.store(weights + row * TOPK + step, v)
        total += v
        live = live & (j != winner)
    factor = scale
    if RENORM:
        factor = scale / (total + 1.0e-20)
    for step in tl.static_range(TOPK):
        dst = weights + row * TOPK + step
        tl.store(dst, tl.load(dst) * factor)
