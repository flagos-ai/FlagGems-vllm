# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
import triton
import triton.language as tl


@triton.jit
def _pick(a, ai, aw, b, bi, bw):
    take = (a > b) | ((a == b) & (ai < bi))
    return tl.where(take, a, b), tl.where(take, ai, bi), tl.where(take, aw, bw)


@triton.jit
def _carry(
    x, bias, weights, ids, E: tl.constexpr, B: tl.constexpr, SCALE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    val = tl.load(x + row * E + col, col < E, 0).to(tl.float32)
    raw = tl.sqrt(
        tl.where(val > 20.0, val, tl.log(1.0 + tl.exp(tl.minimum(val, 20.0))))
    )
    raw = tl.where(raw == raw, raw, 0.0)
    score = tl.where(col < E, raw + tl.load(bias + col, col < E, 0), -float("inf"))
    idx = tl.where(col < E, col, 2147483647)
    total = 0.0
    selected = ()
    for k in tl.static_range(6):
        _, pick, weight = tl.reduce((score, idx, raw), 0, _pick)
        total += weight
        selected += (weight,)
        tl.store(ids + row * 6 + k, pick)
        score = tl.where(col == pick, -float("inf"), score)
        idx = tl.where(col == pick, 2147483647, idx)
    for k in tl.static_range(6):
        weight = selected[k]
        tl.store(
            weights + row * 6 + k, weight * SCALE / tl.where(total > 0, total, 1.0)
        )


def launch_dsv4_topk(x, bias, weights, ids, scale):
    rows, experts = x.shape
    _carry[(rows,)](
        x,
        bias,
        weights,
        ids,
        experts,
        triton.next_power_of_2(experts),
        scale,
        num_warps=1,
    )
