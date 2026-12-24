# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Ascend Tiled-48 routing using FlagTree packed hardware sort."""


import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.experimental.tle.language.dsa.ascend.custom_ops import registry

# Only use packaged sort ops. Older FlagTree builds can lack either half.
if not (
    hasattr(registry, "sort_1d_pack")
    and hasattr(registry, "unpack_sort")
    and callable(
        getattr(getattr(getattr(tle, "dsa", None), "ascend", None), "raw", None)
    )
):
    raise ImportError("FlagTree packed sort is unavailable")


@triton.jit
def _scores(logits, bias):
    raw = tl.sqrt(
        tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(tl.minimum(logits, 20.0))))
    )
    score = raw + bias
    return raw, tl.where(score == score, score, -1.0e30)


@triton.jit
def _topk_sort(
    x, bias, w, idx, scale, row_count, E: tl.constexpr, B: tl.constexpr, M: tl.constexpr
):
    start = tl.program_id(0) * M
    experts = tl.arange(0, B)
    valid = experts < E
    correction = tl.load(bias + experts, valid, 0.0)
    slots = tl.arange(0, 8)
    scratch = tl.full((5 * B,), 0.0, tl.float32)
    proposal_buffer = tl.full((16,), 0.0, tl.float32)
    value_buffer = tl.full((8,), 0.0, tl.float32)
    id_buffer = tl.full((8,), 0, tl.int32)
    k = tl.full((), 6, tl.int64)
    zero = tl.full((), 0, tl.int64)

    for offset in range(M):
        row = start + offset
        if row < row_count:
            logits = tl.load(x + row * E + experts, valid, 0.0)
            raw, score = _scores(logits, correction)
            score = tl.where(valid, score, -float("inf"))
            proposals = tle.dsa.ascend.raw(
                "sort_1d_pack",
                score,
                scratch,
                True,
                k,
                zero,
                zero,
                out=proposal_buffer,
            )
            _, expert_ids = tle.dsa.ascend.raw(
                "unpack_sort",
                proposals,
                k,
                out=[value_buffer, id_buffer],
            )
            safe_ids = tl.where(slots < 6, expert_ids, 0)
            weights = tl.where(slots < 6, tl.gather(raw, safe_ids, 0), 0.0)
            total = tl.sum(weights, 0)
            weights = weights * (scale / tl.where(total > 0, total, 1.0))
            tl.store(w + row * 6 + slots, weights, slots < 6)
            tl.store(idx + row * 6 + slots, expert_ids, slots < 6)


def launch_dsv4_topk(x, bias, weights, ids, scale):
    tokens, experts = x.shape
    if not tokens:
        return
    blocks = min(tokens, 48)
    return _topk_sort[(blocks,)](
        x,
        bias,
        weights,
        ids,
        scale,
        tokens,
        experts,
        triton.next_power_of_2(experts),
        triton.cdiv(tokens, blocks),
        num_warps=1,
        num_stages=1,
    )
