# SPDX-License-Identifier: Apache-2.0
"""S5000: one row per warp, with one or four warps per block."""
from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def pick(a, i, w, b, j, v):
    take = (a > b) | ((a == b) & (i < j))
    return tl.where(take, a, b), tl.where(take, i, j), tl.where(take, w, v)


@triton.jit
def tile(
    x,
    b,
    w,
    ids,
    T: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    B: tl.constexpr,
    PARTS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, B)
    # Merge equal offsets locally before each warp-wide selection.
    scores = ()
    raws = ()
    for j in tl.static_range(PARTS):
        c = col + j * B
        value = tl.load(
            x + row[:, None] * E + c[None, :],
            (row[:, None] < T) & (c[None, :] < E),
            0.0,
        )
        y = tl.exp(value)
        # Avoid rounding away y in 1 + y for strongly negative logits.
        small = y * (1.0 + y * (-0.5 + y * (1.0 / 3.0)))
        softplus = tl.where(y < 0.01, small, tl.log2(1.0 + y) * 0.6931471805599453)
        raw = tl.sqrt(tl.where(value > 20.0, value, softplus))
        bias = tl.load(b + c, c < E, 0.0)
        scores += (tl.where(c[None, :] < E, raw + bias[None, :], -float("inf")),)
        raws += (raw,)
    selected = ()
    total = tl.full((ROWS,), 0.0, tl.float32)
    for k in tl.static_range(6):
        score = scores[0]
        index = tl.broadcast_to(col[None, :], ROWS, B)
        value = raws[0]
        for j in tl.static_range(1, PARTS):
            other = tl.broadcast_to((col + j * B)[None, :], ROWS, B)
            score, index, value = pick(score, index, value, scores[j], other, raws[j])
        _, winner, weight = tl.reduce((score, index, value), 1, pick)
        total += weight
        selected += (weight,)
        tl.store(ids + row * 6 + k, winner, row < T)
        updated = ()
        for j in tl.static_range(PARTS):
            updated += (
                tl.where(
                    (col + j * B)[None, :] == winner[:, None], -float("inf"), scores[j]
                ),
            )
        scores = updated
    factor = SCALE / tl.where(total > 0, total, 1.0)
    for k in tl.static_range(6):
        tl.store(w + row * 6 + k, selected[k] * factor, row < T)


@lru_cache(maxsize=128)
def _prepare(device, rows, experts, scale):
    warps = 1 if rows <= 512 else 4
    grid = (triton.cdiv(rows, warps), 1, 1)
    with torch.musa.device(device):
        compiled = tile.warmup(
            torch.float32,
            torch.float32,
            torch.float32,
            torch.int32,
            rows,
            experts,
            scale,
            warps,
            128,
            experts // 128,
            grid=grid,
            num_warps=warps,
        )
        return compiled[grid], warps


def launch_dsv4_topk(x, bias, weights, ids, scale):
    rows, experts = x.shape
    with torch.musa.device(x.device):
        launch, warps = _prepare(x.device.index, rows, experts, scale)
        launch(x, bias, weights, ids, rows, experts, scale, warps, 128, experts // 128)
