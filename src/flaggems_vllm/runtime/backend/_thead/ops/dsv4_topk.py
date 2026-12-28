# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
from functools import lru_cache

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout
from triton.experimental.gluon.language.extra import libdevice


@gluon.jit
def pick(a, ai, b, bi):
    take = (a > b) | ((a == b) & (ai < bi))
    return gl.where(take, a, b), gl.where(take, ai, bi)


@gluon.jit
def pick_local(a, ai, aw, b, bi, bw):
    take = (a > b) | ((a == b) & (ai < bi))
    return gl.where(take, a, b), gl.where(take, ai, bi), gl.where(take, aw, bw)


@gluon.jit
def hardware_score(x, bias, row, col, E: gl.constexpr):
    v = gl.load(x + row * E + col)
    raw = gl.sqrt(
        gl.where(
            v > 20.0,
            v,
            libdevice.fast_log2f(1.0 + gl.exp(gl.minimum(v, 20.0)))
            * 0.6931471805599453,
        )
    )
    raw = gl.where(raw == raw, raw, 0.0)
    return raw, raw + gl.load(bias + col)


@gluon.jit
def fastlog_topk(x, bias, weights, ids, E: gl.constexpr, SCALE: gl.constexpr):
    layout: gl.constexpr = BlockedLayout([4, 1], [1, 32], [1, 1], [0, 1])
    row = gl.program_id(0)
    lane = gl.arange(0, 32, layout=SliceLayout(0, layout))
    slot = gl.arange(0, 8 if E == 256 else 4, layout=SliceLayout(1, layout))
    col = (slot[:, None] // 4) * 128 + slot[:, None] % 4 + lane[None, :] * 4
    a, s = hardware_score(x, bias, row, col, E)
    if E == 384:
        b, u = hardware_score(x, bias, row, col + 128, E)
        c, v = hardware_score(x, bias, row, col + 256, E)
    accum = 0.0
    raw_weights = ()
    for k in gl.static_range(6):
        if E == 384:
            ss, si, sw = pick_local(s, col, a, u, col + 128, b)
            ss, si, sw = pick_local(ss, si, sw, v, col + 256, c)
        else:
            ss, si, sw = s, col, a
        local_score, local_id, local_raw = gl.reduce((ss, si, sw), 0, pick_local)
        _, winner = gl.reduce((local_score, local_id), 0, pick)
        src_lane = (
            gl.full((32,), 0, gl.int32, SliceLayout(0, layout)) + winner // 4 % 32
        )
        raw = gl.gather(local_raw, src_lane, axis=0)
        accum += raw
        raw_weights += (raw,)
        gl.store(ids + row * 6 + k, winner)
        s = gl.where(col == winner, -float("inf"), s)
        if E == 384:
            u = gl.where(col + 128 == winner, -float("inf"), u)
            v = gl.where(col + 256 == winner, -float("inf"), v)
    for k in gl.static_range(6):
        value = raw_weights[k] * SCALE / gl.where(accum > 0, accum, 1.0)
        gl.store(
            weights + row * 6 + k + gl.full((32,), 0, gl.int32, SliceLayout(0, layout)),
            value,
            lane == 0,
        )


@lru_cache(maxsize=128)
def _prepare(device, rows, experts, scale):
    grid = (rows, 1, 1)
    with torch.cuda.device(device):
        obj = fastlog_topk.warmup(
            torch.float32,
            torch.float32,
            torch.float32,
            torch.int32,
            experts,
            scale,
            grid=grid,
            num_warps=1,
        )
        return obj[grid]


def launch_dsv4_topk(x, bias, weights, ids, scale):
    rows, experts = x.shape
    launch = _prepare(x.device.index, rows, experts, scale)
    with torch.cuda.device(x.device):
        launch(x, bias, weights, ids, experts, scale)
