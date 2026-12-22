# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
import triton
import triton.language as tl


@triton.jit
def _pick(score_a, id_a, raw_a, score_b, id_b, raw_b):
    take_a = (score_a > score_b) | ((score_a == score_b) & (id_a < id_b))
    return (
        tl.where(take_a, score_a, score_b),
        tl.where(take_a, id_a, id_b),
        tl.where(take_a, raw_a, raw_b),
    )


@triton.jit
def _topk(
    logits,
    bias,
    weights,
    ids,
    scale,
    experts: tl.constexpr,
    row_stride: tl.constexpr,
    expert_stride: tl.constexpr,
    bias_stride: tl.constexpr,
    block: tl.constexpr,
    separate_reductions: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    valid = col < experts
    x = tl.load(logits + row * row_stride + col * expert_stride, valid, 0).to(
        tl.float32
    )
    correction = tl.load(bias + col * bias_stride, valid, 0).to(tl.float32)
    exp_x = tl.exp(tl.minimum(x, 20.0))
    # Preserve small positive values when 1 + exp(x) rounds to 1.
    softplus = tl.where(exp_x < 1e-4, exp_x * (1.0 - 0.5 * exp_x), tl.log(1.0 + exp_x))
    raw = tl.sqrt(tl.where((x > 20.0) | (x != x), x, softplus))
    score = raw + correction
    score = tl.where(score != score, float("inf"), score)
    score = tl.where(valid, score, -float("inf"))
    expert = tl.where(valid, col, 2147483647)

    total = 0.0
    selected = ()
    for slot in tl.static_range(6):
        if separate_reductions:
            best = tl.max(score, axis=0)
            winner = tl.min(tl.where(score == best, expert, 2147483647), axis=0)
            weight = tl.sum(tl.where(col == winner, raw, 0.0), axis=0)
        else:
            _, winner, weight = tl.reduce((score, expert, raw), 0, _pick)
        tl.store(ids + row * 6 + slot, winner)
        selected += (weight,)
        total += weight
        score = tl.where(col == winner, -float("inf"), score)
        expert = tl.where(col == winner, 2147483647, expert)

    factor = scale / tl.where(total > 0, total, 1.0)
    for slot in tl.static_range(6):
        tl.store(weights + row * 6 + slot, selected[slot] * factor)


def launch_generic(logits, bias, weights, ids, scale):
    rows, experts = logits.shape
    _topk[(rows,)](
        logits,
        bias,
        weights,
        ids,
        scale,
        experts,
        logits.stride(0),
        logits.stride(1),
        bias.stride(0),
        triton.next_power_of_2(experts),
        logits.device.type == "npu",
    )
