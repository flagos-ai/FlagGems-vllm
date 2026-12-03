# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused BF16 router projection and expert selection on MetaX."""

import ctypes
import fcntl
import hashlib
import importlib.util
import math
import os
import subprocess
import sysconfig
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class GateSpec:
    top_k: int
    scoring: str = "softmax"
    logit_dtype: torch.dtype = torch.bfloat16
    groups: int = 1
    top_groups: int = 1
    renormalize: bool = True
    scale: float = 1.0
    index_dtype: torch.dtype = torch.int32

    def validate(self, experts):
        if self.scoring not in ("softmax", "sigmoid", "sqrtsoftplus"):
            raise ValueError("Unsupported MegaGate scoring function")
        if self.logit_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("MegaGate logits must be FP32 or BF16")
        if self.index_dtype not in (torch.int32, torch.int64):
            raise ValueError("MegaGate indices must be INT32 or INT64")
        if not (
            1 <= self.top_groups <= self.groups <= min(experts, 64) and experts <= 4096
        ):
            raise ValueError("Invalid MegaGate groups or expert count")
        if experts % self.groups or not 1 <= self.top_k <= self.top_groups * (
            experts // self.groups
        ):
            raise ValueError("Invalid top_k or unequal expert group size")
        if not math.isfinite(self.scale):
            raise ValueError("MegaGate scale must be finite")


@triton.jit
def _rank_key(score, ids, COMPACT: tl.constexpr):
    # Sort by descending score, then ascending ID.
    score = tl.where(score == 0.0, 0.0, score)
    bits = score.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    if COMPACT:
        return ((ordered >> 16) << 16) | (65535 - ids.to(tl.uint32))
    else:
        return (ordered.to(tl.uint64) << 16) | (65535 - ids.to(tl.uint64))


@triton.jit
def _scores(logits, SCORING: tl.constexpr):
    if SCORING == "sigmoid":
        return tl.sigmoid(logits)
    if SCORING == "sqrtsoftplus":
        tail = tl.exp(-tl.abs(logits))
        # Preserve small scores even when 1 + tail would round to 1.
        near_zero = tail * (1.0 - tail * (0.5 - tail / 3.0))
        log_tail = tl.log2(1.0 + tail) * 0.6931471805599453
        log1p = tl.where(tail < 0.005, near_zero, log_tail)
        return tl.sqrt(tl.maximum(logits, 0.0) + log1p)
    return logits


@triton.jit
def _fp32_from_key(keys):
    ordered = (keys >> 16).to(tl.uint32)
    return tl.where((ordered & 0x80000000) != 0, ordered ^ 0x80000000, ~ordered).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _grouped_topk(
    L,
    B,
    rows,
    T,
    E: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    WIDTH: tl.constexpr,
    SCORING: tl.constexpr,
    BIAS: tl.constexpr,
    GROUPS: tl.constexpr,
    TOP_GROUPS: tl.constexpr,
    MAXIMUM,
    DENOMINATOR,
):
    GROUP_WIDTH: tl.constexpr = E // GROUPS
    GP: tl.constexpr = triton.next_power_of_2(GROUPS)
    GE: tl.constexpr = triton.next_power_of_2(GROUP_WIDTH)
    GN: tl.constexpr = triton.next_power_of_2(TOP_GROUPS)
    LOCAL_K: tl.constexpr = min(GE, max(2, triton.next_power_of_2(K)))
    groups = tl.arange(0, GP)
    slots = tl.arange(0, GE)
    expert = groups[:, None] * GROUP_WIDTH + slots[None, :]
    valid = (groups[:, None] < GROUPS) & (slots[None, :] < GROUP_WIDTH)
    logits = tl.load(
        L + rows[:, None, None] * WIDTH + expert[None, :, :],
        (rows[:, None, None] < T) & valid[None, :, :],
        0.0,
    ).to(tl.float32)
    if SCORING == "softmax":
        ranks = tl.exp(logits - MAXIMUM[:, None, None]) / DENOMINATOR[:, None, None]
    else:
        ranks = _scores(logits, SCORING)
    if BIAS:
        ranks += tl.load(B + expert, valid, 0.0)[None, :, :]
    packed = tl.where(valid[None, :, :], _rank_key(ranks, expert[None, :, :], False), 0)
    packed = tl.reshape(packed, (BR * GP, GE))
    local = tl.reshape(tl.topk(packed, LOCAL_K), (BR, GP, LOCAL_K))
    lanes = tl.arange(0, LOCAL_K)
    score = _fp32_from_key(local)
    count: tl.constexpr = 2 if BIAS and GROUP_WIDTH > 1 else 1
    group_score = tl.sum(tl.where(lanes[None, None, :] < count, score, 0.0), 2)
    group_keys = tl.where(
        groups[None, :] < GROUPS, _rank_key(group_score, groups[None, :], False), 0
    )
    chosen = tl.topk(group_keys, GN)
    # Compare each group's key against the last selected key. UINT64
    # min is avoided by using max on the inverted representation.
    unwanted = tl.arange(0, GN)[None, :] >= TOP_GROUPS
    cutoff = ~tl.max(tl.where(unwanted, 0, ~chosen), 1)
    local = tl.where(group_keys[:, :, None] >= cutoff[:, None, None], local, 0)
    return tl.topk(tl.reshape(local, (BR, GP * LOCAL_K)), triton.next_power_of_2(K))


@triton.jit
def _sort8(v0, v1, v2, v3, v4, v5, v6, v7):
    v0, v1 = tl.maximum(v0, v1), tl.minimum(v0, v1)
    v2, v3 = tl.minimum(v2, v3), tl.maximum(v2, v3)
    v4, v5 = tl.maximum(v4, v5), tl.minimum(v4, v5)
    v6, v7 = tl.minimum(v6, v7), tl.maximum(v6, v7)
    v0, v2 = tl.maximum(v0, v2), tl.minimum(v0, v2)
    v1, v3 = tl.maximum(v1, v3), tl.minimum(v1, v3)
    v4, v6 = tl.minimum(v4, v6), tl.maximum(v4, v6)
    v5, v7 = tl.minimum(v5, v7), tl.maximum(v5, v7)
    v0, v1 = tl.maximum(v0, v1), tl.minimum(v0, v1)
    v2, v3 = tl.maximum(v2, v3), tl.minimum(v2, v3)
    v4, v5 = tl.minimum(v4, v5), tl.maximum(v4, v5)
    v6, v7 = tl.minimum(v6, v7), tl.maximum(v6, v7)
    v0, v4 = tl.maximum(v0, v4), tl.minimum(v0, v4)
    v1, v5 = tl.maximum(v1, v5), tl.minimum(v1, v5)
    v2, v6 = tl.maximum(v2, v6), tl.minimum(v2, v6)
    v3, v7 = tl.maximum(v3, v7), tl.minimum(v3, v7)
    v0, v2 = tl.maximum(v0, v2), tl.minimum(v0, v2)
    v1, v3 = tl.maximum(v1, v3), tl.minimum(v1, v3)
    v4, v6 = tl.maximum(v4, v6), tl.minimum(v4, v6)
    v5, v7 = tl.maximum(v5, v7), tl.minimum(v5, v7)
    v0, v1 = tl.maximum(v0, v1), tl.minimum(v0, v1)
    v2, v3 = tl.maximum(v2, v3), tl.minimum(v2, v3)
    v4, v5 = tl.maximum(v4, v5), tl.minimum(v4, v5)
    v6, v7 = tl.maximum(v6, v7), tl.minimum(v6, v7)
    return v0, v1, v2, v3, v4, v5, v6, v7


@triton.jit
def _merge8(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7):
    v0 = tl.maximum(a0, b7)
    v1 = tl.maximum(a1, b6)
    v2 = tl.maximum(a2, b5)
    v3 = tl.maximum(a3, b4)
    v4 = tl.maximum(a4, b3)
    v5 = tl.maximum(a5, b2)
    v6 = tl.maximum(a6, b1)
    v7 = tl.maximum(a7, b0)
    v0, v4 = tl.maximum(v0, v4), tl.minimum(v0, v4)
    v1, v5 = tl.maximum(v1, v5), tl.minimum(v1, v5)
    v2, v6 = tl.maximum(v2, v6), tl.minimum(v2, v6)
    v3, v7 = tl.maximum(v3, v7), tl.minimum(v3, v7)
    v0, v2 = tl.maximum(v0, v2), tl.minimum(v0, v2)
    v1, v3 = tl.maximum(v1, v3), tl.minimum(v1, v3)
    v4, v6 = tl.maximum(v4, v6), tl.minimum(v4, v6)
    v5, v7 = tl.maximum(v5, v7), tl.minimum(v5, v7)
    v0, v1 = tl.maximum(v0, v1), tl.minimum(v0, v1)
    v2, v3 = tl.maximum(v2, v3), tl.minimum(v2, v3)
    v4, v5 = tl.maximum(v4, v5), tl.minimum(v4, v5)
    v6, v7 = tl.maximum(v6, v7), tl.minimum(v6, v7)
    return v0, v1, v2, v3, v4, v5, v6, v7


@triton.jit
def _top8(keys, ROWS: tl.constexpr, E: tl.constexpr):
    # Sort groups of eight then merge their ordered leaders.
    tl.static_assert(E % 8 == 0 and E >= 8)
    even, odd = tl.split(tl.reshape(keys, (ROWS, E // 2, 2)))
    q0, q2 = tl.split(tl.reshape(even, (ROWS, E // 4, 2)))
    q1, q3 = tl.split(tl.reshape(odd, (ROWS, E // 4, 2)))
    v0, v4 = tl.split(tl.reshape(q0, (ROWS, E // 8, 2)))
    v1, v5 = tl.split(tl.reshape(q1, (ROWS, E // 8, 2)))
    v2, v6 = tl.split(tl.reshape(q2, (ROWS, E // 8, 2)))
    v3, v7 = tl.split(tl.reshape(q3, (ROWS, E // 8, 2)))
    v0, v1, v2, v3, v4, v5, v6, v7 = _sort8(v0, v1, v2, v3, v4, v5, v6, v7)
    v0, v1, v2, v3, v4, v5, v6, v7 = tl.reduce(
        (v0, v1, v2, v3, v4, v5, v6, v7), 1, _merge8
    )
    slots = tl.arange(0, 8)
    result = tl.full((ROWS, 8), 0, tl.uint32)
    result = tl.where(slots[None, :] == 0, v0[:, None], result)
    result = tl.where(slots[None, :] == 1, v1[:, None], result)
    result = tl.where(slots[None, :] == 2, v2[:, None], result)
    result = tl.where(slots[None, :] == 3, v3[:, None], result)
    result = tl.where(slots[None, :] == 4, v4[:, None], result)
    result = tl.where(slots[None, :] == 5, v5[:, None], result)
    result = tl.where(slots[None, :] == 6, v6[:, None], result)
    result = tl.where(slots[None, :] == 7, v7[:, None], result)
    return result


@triton.jit
def _compact_topk(keys, K: tl.constexpr, BR: tl.constexpr, NE: tl.constexpr):
    top = _top8(keys, BR, NE)
    if K > 8:
        slots = tl.arange(0, 16)
        cutoff = tl.min(top, 1)
        second = tl.full((BR, 8), 0, tl.uint32)
        top = tl.reshape(tl.trans(tl.join(top, second), 0, 2, 1), (BR, 16))
        rest = tl.where(keys < cutoff[:, None], keys, 0)
        for i in tl.static_range(8, K):
            chosen = tl.max(rest, 1)
            top = tl.where(slots[None, :] == i, chosen[:, None], top)
            rest = tl.where(rest == chosen[:, None], 0, rest)
    return top


@triton.jit
def _small_topk(keys, K: tl.constexpr, BR: tl.constexpr):
    """Select a small number of leaders without sorting a full expert row."""
    NK: tl.constexpr = triton.next_power_of_2(K)
    slots = tl.arange(0, NK)
    out = tl.full((BR, NK), 0, keys.dtype)
    for i in tl.static_range(K):
        best = tl.max(keys, 1)
        out = tl.where(slots[None, :] == i, best[:, None], out)
        keys = tl.where(keys == best[:, None], 0, keys)
    return out


@triton.jit
def _route(
    L,
    B,
    Y,
    I,
    rows,
    T,
    E: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    SCORING: tl.constexpr,
    BIAS: tl.constexpr,
    GROUPS: tl.constexpr,
    TOP_GROUPS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    NE: tl.constexpr = triton.next_power_of_2(E)
    NK: tl.constexpr = triton.next_power_of_2(K)
    ex = tl.arange(0, NE)
    SELECTED_SOFTMAX: tl.constexpr = (
        SCORING == "softmax" and NORMALIZE and not BIAS and TOP_GROUPS == GROUPS
    )
    COMPACT: tl.constexpr = SELECTED_SOFTMAX and L.dtype.element_ty == tl.bfloat16
    maximum = tl.zeros((BR,), tl.float32)
    denominator = tl.full((BR,), 1.0, tl.float32)
    if SCORING == "softmax" and not SELECTED_SOFTMAX:
        logits = tl.load(
            L + rows[:, None] * WIDTH + ex[None, :],
            (rows[:, None] < T) & (ex[None, :] < E),
            -float("inf"),
        ).to(tl.float32)
        maximum = tl.max(logits, 1)
        denominator = tl.sum(tl.exp(logits - maximum[:, None]), 1)
    if TOP_GROUPS < GROUPS:
        selected = _grouped_topk(
            L,
            B,
            rows,
            T,
            E,
            K,
            BR,
            WIDTH,
            SCORING,
            BIAS,
            GROUPS,
            TOP_GROUPS,
            maximum,
            denominator,
        )
    else:
        logits = tl.load(
            L + rows[:, None] * WIDTH + ex[None, :],
            (rows[:, None] < T) & (ex[None, :] < E),
            0.0,
        ).to(tl.float32)
        ranking = _scores(logits, SCORING)
        if SCORING == "softmax" and not SELECTED_SOFTMAX:
            ranking = tl.exp(logits - maximum[:, None]) / denominator[:, None]
        if BIAS:
            ranking += tl.load(B + ex, ex < E, 0.0)[None, :]
        keys = tl.where(ex[None, :] < E, _rank_key(ranking, ex[None, :], COMPACT), 0)
        if COMPACT and K >= 5 and K <= 12 and NE >= 64:
            selected = _compact_topk(keys, K, BR, NE)
        elif SCORING == "sqrtsoftplus" and K <= 8 and NE <= 512:
            selected = _small_topk(keys, K, BR)
        elif NE > 64 and NK <= 16 and not COMPACT:
            local = tl.topk(tl.reshape(keys, (BR * (NE // 64), 64)), NK)
            selected = tl.topk(tl.reshape(local, (BR, (NE // 64) * NK)), NK)
        else:
            selected = tl.topk(keys, NK)
    ids = tl.minimum((65535 - (selected & 65535)).to(tl.int32), E - 1)
    col = tl.arange(0, NK)
    if COMPACT:
        ordinal = selected >> 16
        bits = tl.where((ordinal & 32768) != 0, ordinal ^ 32768, (~ordinal) & 65535)
        values = (bits << 16).to(tl.float32, bitcast=True)
    else:
        selected_logits = tl.load(
            L + rows[:, None] * WIDTH + ids,
            (rows[:, None] < T) & (col[None, :] < K),
            0.0,
        ).to(tl.float32)
        values = _scores(selected_logits, SCORING)
        if SCORING == "softmax" and not SELECTED_SOFTMAX:
            values = tl.exp(selected_logits - maximum[:, None]) / denominator[:, None]
    if SELECTED_SOFTMAX:
        values = tl.exp(
            values
            - tl.max(tl.where(col[None, :] < K, values, -float("inf")), 1)[:, None]
        )
    if NORMALIZE:
        denom = tl.sum(tl.where(col[None, :] < K, values, 0.0), 1)
        values = values / tl.where(denom[:, None] > 0, denom[:, None], 1.0)
    off = rows[:, None] * K + col[None, :]
    mask = (rows[:, None] < T) & (col[None, :] < K)
    tl.store(Y + off, values * SCALE, mask)
    tl.store(I + off, ids, mask)


@triton.jit
def _project_fragment(
    X,
    W,
    L,
    P,
    owned,
    panel,
    split,
    tile,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    BM: tl.constexpr,
    TAIL: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
    X_FIRST: tl.constexpr,
    STAGES: tl.constexpr = 2,
    ROW_MAJOR_STORE: tl.constexpr = False,
):
    WIDTH: tl.constexpr = triton.cdiv(E, BN) * BN
    M: tl.constexpr = BM + TAIL
    # Move the last tile inside the activation range and mask only its stores.
    # This keeps token bounds out of the matrix-load loop for full-sized tiles.
    first = tl.minimum(owned, max(0, T - M))
    rows = first + tl.arange(0, BM)
    ex = panel * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    BLOCKS: tl.constexpr = triton.cdiv(triton.cdiv(H, BK), SPLITS)
    accum = tl.zeros((BM, BN) if X_FIRST else (BN, BM), tl.float32)
    if TAIL:
        rows_tail = first + BM + tl.arange(0, TAIL)
        accum_tail = tl.zeros((TAIL, BN) if X_FIRST else (BN, TAIL), tl.float32)
    for k in tl.range(BLOCKS, num_stages=STAGES):
        step = split * BLOCKS + k
        if H % (8 * BK) == 0:
            if X_FIRST and SPLITS > 1:
                step ^= (tile // 8) % 8
            elif SPLITS == 1 and (X_FIRST or E <= 256):
                step ^= tile % 8
        h = step * BK + rk
        if X_FIRST:
            x = tl.load(
                X + rows[:, None] * SX0 + h[None, :] * SX1,
                ((rows[:, None] < T) if T < M else True)
                & ((h[None, :] < H) if H % (BK * SPLITS) else True),
                0.0,
            )
            w = tl.load(
                W + ex[None, :] * SW0 + h[:, None] * SW1,
                ((ex[None, :] < E) if E % BN else True)
                & ((h[:, None] < H) if H % (BK * SPLITS) else True),
                0.0,
            )
            accum = tl.dot(x, w, accum)
            if TAIL:
                x_tail = tl.load(
                    X + rows_tail[:, None] * SX0 + h[None, :] * SX1,
                    ((rows_tail[:, None] < T) if T < M else True)
                    & ((h[None, :] < H) if H % (BK * SPLITS) else True),
                    0.0,
                )
                accum_tail = tl.dot(x_tail, w, accum_tail)
        else:
            x = tl.load(
                X + rows[None, :] * SX0 + h[:, None] * SX1,
                ((rows[None, :] < T) if T < M else True)
                & ((h[:, None] < H) if H % (BK * SPLITS) else True),
                0.0,
            )
            w = tl.load(
                W + ex[:, None] * SW0 + h[None, :] * SW1,
                ((ex[:, None] < E) if E % BN else True)
                & ((h[None, :] < H) if H % (BK * SPLITS) else True),
                0.0,
            )
            accum = tl.dot(w, x, accum)
            if TAIL:
                x_tail = tl.load(
                    X + rows_tail[None, :] * SX0 + h[:, None] * SX1,
                    ((rows_tail[None, :] < T) if T < M else True)
                    & ((h[:, None] < H) if H % (BK * SPLITS) else True),
                    0.0,
                )
                accum_tail = tl.dot(w, x_tail, accum_tail)
    if SPLITS > 1:
        target = P + split * T * WIDTH
    else:
        target = L
    if ROW_MAJOR_STORE:
        tl.static_assert(X_FIRST)
        tl.store(
            target + rows[:, None] * WIDTH + ex[None, :],
            accum,
            (rows[:, None] >= owned) & (rows[:, None] < T) & (ex[None, :] < E),
        )
    else:
        tl.store(
            target + rows[None, :] * WIDTH + ex[:, None],
            tl.trans(accum) if X_FIRST else accum,
            (rows[None, :] >= owned)
            & (rows[None, :] < T)
            & ((ex[:, None] < E) if E % BN else True),
        )
    if TAIL:
        tl.store(
            target + rows_tail[None, :] * WIDTH + ex[:, None],
            tl.trans(accum_tail) if X_FIRST else accum_tail,
            (rows_tail[None, :] >= owned)
            & (rows_tail[None, :] < T)
            & ((ex[:, None] < E) if E % BN else True),
        )


@triton.jit(noinline=True)
def _finish_rows(
    L,
    P,
    B,
    Y,
    I,
    start,
    stop,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    SCORING: tl.constexpr,
    BIAS: tl.constexpr,
    GROUPS: tl.constexpr,
    TOP_GROUPS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
):
    rows = tl.where(start + tl.arange(0, BR) < stop, start + tl.arange(0, BR), T)
    if SPLITS > 1:
        ex = tl.arange(0, triton.next_power_of_2(E))
        off = rows[:, None] * WIDTH + ex[None, :]
        mask = (rows[:, None] < T) & (ex[None, :] < E)
        accum = tl.load(P + off, mask, 0.0)
        for part in tl.static_range(1, SPLITS):
            accum += tl.load(P + part * T * WIDTH + off, mask, 0.0)
        tl.store(L + off, accum, mask)
        tl.debug_barrier()
    _route(
        L,
        B,
        Y,
        I,
        rows,
        T,
        E,
        K,
        BR,
        SCORING,
        BIAS,
        GROUPS,
        TOP_GROUPS,
        NORMALIZE,
        SCALE,
        WIDTH,
    )


@triton.jit(noinline=True)
def _publish_ranks(
    L,
    P,
    B,
    Keys,
    Arrivals,
    Y,
    I,
    owned,
    tile,
    panel,
    split,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BR: tl.constexpr,
    TILES: tl.constexpr,
    PANELS: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
    SCORING: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    NK: tl.constexpr = triton.next_power_of_2(K)
    WIDTH: tl.constexpr = PANELS * BN
    CHUNKS: tl.constexpr = triton.cdiv(BM, BR)
    COMPACT: tl.constexpr = SCORING == "softmax" and L.dtype.element_ty == tl.bfloat16
    ex = panel * BN + tl.arange(0, BN)
    slots = tl.arange(0, NK)
    for step in tl.range(CHUNKS, loop_unroll_factor=1):
        # Competing producers lead with different row chunks so the merge
        # work is spread across the expert panels and the split-K producers.
        chunk = (step + split + panel * (CHUNKS // 2)) % CHUNKS
        lane = chunk * BR + tl.arange(0, BR)
        rows = owned + lane
        valid = (rows < T) & (lane < BM)
        off = rows[:, None] * WIDTH + ex[None, :]
        mask = valid[:, None] & (ex[None, :] < E)
        if SPLITS > 1:
            split_flag = Arrivals + (tile * PANELS + panel) * CHUNKS + chunk
            if SPLITS == 3:
                # Two producers contribute one ticket and the third
                # contributes two. Four tickets complete every invocation.
                inc = 1 + (split == 2).to(tl.int32)
                old = tl.atomic_add(split_flag, inc, sem="acq_rel", scope="gpu")
                available = (old & 3) + inc == 4
            else:
                old = tl.atomic_add(split_flag, 1, sem="acq_rel", scope="gpu")
                available = (old & (SPLITS - 1)) == SPLITS - 1
        else:
            available = True
        if available:
            if SPLITS > 1:
                accum = tl.load(P + off, mask, 0.0)
                for part in tl.static_range(1, SPLITS):
                    accum += tl.load(P + part * T * WIDTH + off, mask, 0.0)
                rounded = accum.to(L.dtype.element_ty)
                tl.store(L + off, rounded, mask)
            else:
                rounded = tl.load(L + off, mask, 0.0)
            rank = _scores(rounded.to(tl.float32), SCORING)
            if HAS_BIAS:
                rank += tl.load(B + ex, ex < E, 0.0)[None, :]
            keys = tl.where(ex[None, :] < E, _rank_key(rank, ex[None, :], COMPACT), 0)
            if COMPACT and K == 10 and BN == 128 and PANELS == 4:
                # E512/K10 has four 128-expert panels.  Reuse the fixed
                # top-ten network already used by the pair route instead of
                # compiling a generic top-k for each panel and for the final
                # four-way merge.  Convert the compact score/ID ordering key
                # to the pair route's nine-bit ID layout for the network.
                pair_keys = ((keys >> 16) << 9) | (keys & 511)
                pair_top = _pair_select_ten_wide(pair_keys, BR, BN)
                local = ((pair_top >> 9) << 16) | (65024 + (pair_top & 511))
            elif COMPACT and K >= 5 and K <= 12 and BN >= 64:
                local = _compact_topk(keys, K, BR, BN)
            elif not COMPACT and K <= 8:
                local = _small_topk(keys, K, BR)
            else:
                local = tl.topk(keys, NK)
            lists = Keys + rows[:, None] * (PANELS * NK)
            tl.store(lists + panel * NK + slots[None, :], local, valid[:, None])
            tl.debug_barrier()
            flag = Arrivals + (TILES * PANELS + tile) * CHUNKS + chunk
            ticket = tl.atomic_add(flag, 1, sem="acq_rel", scope="gpu")
            if PANELS & (PANELS - 1) == 0:
                last = (ticket & (PANELS - 1)) == PANELS - 1
            else:
                last = ticket == PANELS - 1
            if last:
                out_mask = valid[:, None] & (slots[None, :] < K)
                if PANELS == 2:
                    left = tl.load(lists + slots[None, :], out_mask, 0)
                    right = tl.load(lists + NK + K - 1 - slots[None, :], out_mask, 0)
                    selected = tl.sort(tl.maximum(left, right), descending=True)
                else:
                    choice = tl.arange(0, triton.next_power_of_2(PANELS * NK))
                    published = tl.load(
                        lists + choice[None, :],
                        valid[:, None] & (choice[None, :] < PANELS * NK),
                        0,
                    )
                    if COMPACT and K == 10 and BN == 128 and PANELS == 4:
                        merge_keys = ((published >> 16) << 9) | (published & 511)
                        merge_top = _pair_select_ten(merge_keys, BR, PANELS * NK)
                        selected = ((merge_top >> 9) << 16) | (
                            65024 + (merge_top & 511)
                        )
                    else:
                        selected = tl.topk(published, NK)
                ids = (65535 - (selected & 65535)).to(tl.int32)
                if COMPACT:
                    ordinal = selected >> 16
                    bits = tl.where(
                        (ordinal & 32768) != 0, ordinal ^ 32768, (~ordinal) & 65535
                    )
                    logits = (bits << 16).to(tl.float32, bitcast=True)
                    logits = tl.where(slots[None, :] < K, logits, -float("inf"))
                    weights = tl.exp(logits - tl.max(logits, 1)[:, None])
                else:
                    logits = tl.load(L + rows[:, None] * WIDTH + ids, out_mask, 0.0).to(
                        tl.float32
                    )
                    weights = _scores(logits, SCORING)
                if NORMALIZE:
                    total = tl.sum(tl.where(slots[None, :] < K, weights, 0.0), 1)
                    weights = weights / tl.where(
                        total[:, None] > 0.0, total[:, None], 1.0
                    )
                out = rows[:, None] * K + slots[None, :]
                tl.store(Y + out, weights * SCALE, out_mask)
                tl.store(I + out, ids, out_mask)
                if PANELS & (PANELS - 1) != 0:
                    tl.atomic_xchg(flag, 0, sem="relaxed", scope="gpu")


@triton.jit
def _sqrt_routes(
    L,
    P,
    B,
    Y,
    I,
    rows,
    active,
    T: tl.constexpr,
    E: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
):
    # Route directly from the projection shards without a logits round trip.
    ex = tl.arange(0, triton.next_power_of_2(E))
    offsets = rows[:, None] * WIDTH + ex[None, :]
    mask = active[:, None] & (ex[None, :] < E)
    if SPLITS == 1:
        logits = tl.load(L + offsets, mask, 0.0)
    else:
        logits = tl.load(P + offsets, mask, 0.0)
        for split in tl.static_range(1, SPLITS):
            logits += tl.load(P + split * T * WIDTH + offsets, mask, 0.0)
    score = _scores(logits, "sqrtsoftplus")
    if HAS_BIAS:
        rank = score + tl.load(B + ex, ex < E, 0.0)[None, :]
    else:
        rank = score
    rank = tl.where(ex[None, :] < E, rank, -float("inf"))
    nk: tl.constexpr = triton.next_power_of_2(K)
    slots = tl.arange(0, nk)
    if (E == 64 or E >= 256) and E <= 512 and E & (E - 1) == 0 and 5 <= K and K <= 8:
        # Subtract a per-row origin from the monotonic FP32 bit pattern.
        # Reserve the exact expert-ID width and use the remaining bits for
        # the score window. A selected clipped key requires an exact retry.
        ID_BITS: tl.constexpr = 6 + (E >= 128) + (E >= 256) + (E >= 512)
        WINDOW: tl.constexpr = (1 << (32 - ID_BITS)) - 1
        bits = tl.where(rank == 0.0, 0.0, rank).to(tl.uint32, bitcast=True)
        order = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        order = tl.where(rank == rank, order, 0xFFFFFFFF)
        maximum = tl.max(order, 1)
        origin = maximum - tl.minimum(maximum, WINDOW)
        shifted = tl.maximum(order, origin[:, None]) - origin[:, None]
        packed = (shifted << ID_BITS) | (E - 1 - ex[None, :]).to(tl.uint32)
        winners = _top8(packed, BR, E)
        chosen = (E - 1 - (winners & (E - 1))).to(tl.int32)
        clipped = ((winners >> ID_BITS) == 0) & (slots[None, :] < K)
        retry = (tl.max(clipped.to(tl.int32), 1) != 0) | (maximum == 0xFFFFFFFF)
        need_exact = tl.max((retry & active).to(tl.int32), 0) != 0
    else:
        chosen = tl.full((BR, nk), 0, tl.int32)
        need_exact = True
    if need_exact:
        for step in tl.static_range(K):
            _, eid = tl.max(
                rank, 1, return_indices=True, return_indices_tie_break_left=True
            )
            chosen = tl.where(slots[None, :] == step, eid[:, None], chosen)
            rank = tl.where(ex[None, :] == eid[:, None], -float("inf"), rank)
    selected = rows[:, None] * WIDTH + chosen
    valid = active[:, None] & (slots[None, :] < K)
    if SPLITS == 1:
        u = tl.load(L + selected, valid, 0.0)
    else:
        u = tl.load(P + selected, valid, 0.0)
        for split in tl.static_range(1, SPLITS):
            u += tl.load(P + split * T * WIDTH + selected, valid, 0.0)
    weights = _scores(u, "sqrtsoftplus")
    if NORMALIZE:
        norm = tl.sum(tl.where(valid, weights, 0.0), 1)
        weights = weights / tl.where(norm[:, None] > 0.0, norm[:, None], 1.0)
    output = rows[:, None] * K + slots[None, :]
    tl.store(Y + output, weights * SCALE, valid)
    tl.store(I + output, chosen, valid)


@triton.jit
def _sqrt_dual_projection(
    X,
    W,
    B,
    L,
    Y,
    I,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    TAIL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
):
    # One CTA owns the complete expert dimension for its rows. Its two dots
    # reuse the activation block and its routing needs only a local barrier.
    block_rows: tl.constexpr = BM + TAIL
    pid = tl.program_id(0)
    owned = pid * block_rows
    first = tl.minimum(owned, T - block_rows)
    rows = first + tl.arange(0, BM)
    experts = tl.arange(0, E // 2)
    k_lane = tl.arange(0, 32)
    left = tl.zeros((E // 2, BM), tl.float32)
    right = tl.zeros((E // 2, BM), tl.float32)
    if TAIL:
        tail_rows = first + BM + tl.arange(0, TAIL)
        left_tail = tl.zeros((E // 2, TAIL), tl.float32)
        right_tail = tl.zeros((E // 2, TAIL), tl.float32)
    for step in tl.range(H // 32, num_stages=2):
        h = (step ^ (pid % 8)) * 32 + k_lane
        x = tl.load(X + rows[None, :] * H + h[:, None])
        left_weight = tl.load(W + experts[:, None] * H + h[None, :])
        if TAIL:
            x_tail = tl.load(X + tail_rows[None, :] * H + h[:, None])
        left = tl.dot(left_weight, x, left)
        if TAIL:
            left_tail = tl.dot(left_weight, x_tail, left_tail)
        right_weight = tl.load(W + (experts[:, None] + E // 2) * H + h[None, :])
        right = tl.dot(right_weight, x, right)
        if TAIL:
            right_tail = tl.dot(right_weight, x_tail, right_tail)
    dest = L + rows[None, :] * E + experts[:, None]
    tl.store(dest, left, rows[None, :] >= owned)
    tl.store(dest + E // 2, right, rows[None, :] >= owned)
    if TAIL:
        tail_dest = L + tail_rows[None, :] * E + experts[:, None]
        tl.store(tail_dest, left_tail, tail_rows[None, :] >= owned)
        tl.store(tail_dest + E // 2, right_tail, tail_rows[None, :] >= owned)
    tl.debug_barrier()
    for chunk in tl.range(
        triton.cdiv(block_rows, 32), num_stages=1, loop_unroll_factor=1
    ):
        route_rows = owned + chunk * 32 + tl.arange(0, 32)
        _sqrt_routes(
            L,
            L,
            B,
            Y,
            I,
            route_rows,
            (route_rows < T) & (route_rows < owned + block_rows),
            T,
            E,
            E,
            K,
            32,
            1,
            HAS_BIAS,
            NORMALIZE,
            SCALE,
        )


@triton.jit(noinline=True)
def _sqrt_project_stripe(
    X,
    W,
    L,
    P,
    Ready,
    Claims,
    owner,
    T: tl.constexpr,
    H: tl.constexpr,
    SPLITS: tl.constexpr,
    CTA_COUNT: tl.constexpr,
):
    ticket = tl.atomic_cas(Claims + owner, 0, 1, sem="relaxed", scope="gpu")
    if ticket == 0:
        parts: tl.constexpr = 2 * SPLITS
        tiles: tl.constexpr = triton.cdiv(T, 64)
        for task in tl.range(owner, tiles * parts, CTA_COUNT, loop_unroll_factor=1):
            tile = task // parts
            panel = task // SPLITS % 2
            split = task % SPLITS
            rows = tile * 64 + tl.arange(0, 64)
            experts = panel * 128 + tl.arange(0, 128)
            rk = tl.arange(0, 64)
            steps: tl.constexpr = triton.cdiv(H // 64, SPLITS)
            acc = tl.zeros((64, 128), tl.float32)
            for k in tl.range(steps, num_stages=2):
                logical = split * steps + k
                h = (logical ^ (tile % 8)) * 64 + rk
                valid = logical < H // 64
                x = tl.load(
                    X + rows[:, None] * H + h[None, :], (rows[:, None] < T) & valid, 0.0
                )
                w = tl.load(W + experts[None, :] * H + h[:, None], valid, 0.0)
                acc = tl.dot(x, w, acc)
            target = P + split * T * 256 if SPLITS > 1 else L
            tl.store(
                target + rows[:, None] * 256 + experts[None, :], acc, rows[:, None] < T
            )
            tl.debug_barrier()
            tl.atomic_add(Ready + tile, 1, sem="acq_rel", scope="gpu")


@triton.jit
def _sqrt_persistent(
    X,
    W,
    B,
    L,
    P,
    Flags,
    Y,
    I,
    T: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BR: tl.constexpr,
    CTA_COUNT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(T, 64)
    parts: tl.constexpr = 2 * SPLITS
    chunks: tl.constexpr = 64 // BR
    claims = Flags + tiles
    finished = claims + CTA_COUNT
    pid = tl.program_id(0)
    _sqrt_project_stripe(X, W, L, P, Flags, claims, pid, T, H, SPLITS, CTA_COUNT)
    for route in tl.range(pid, tiles * chunks, CTA_COUNT, loop_unroll_factor=1):
        tile = route // chunks
        ready = tl.atomic_add(Flags + tile, 0, sem="acquire", scope="gpu")
        if ready < parts:
            # A claimant runs its full projection stripe before routing again.
            # An owner that has yet to start can always be claimed by a waiter.
            for part in tl.range(parts, loop_unroll_factor=1, num_stages=1):
                owner = (tile * parts + part) % CTA_COUNT
                _sqrt_project_stripe(
                    X, W, L, P, Flags, claims, owner, T, H, SPLITS, CTA_COUNT
                )
            while tl.atomic_add(Flags + tile, 0, sem="acquire", scope="gpu") < parts:
                pass
        rows = route * BR + tl.arange(0, BR)
        _sqrt_routes(
            L,
            P,
            B,
            Y,
            I,
            rows,
            rows < T,
            T,
            256,
            256,
            K,
            BR,
            SPLITS,
            HAS_BIAS,
            NORMALIZE,
            SCALE,
        )
    tl.debug_barrier()
    last = tl.atomic_add(finished, 1, sem="acq_rel", scope="gpu")
    if last == CTA_COUNT - 1:
        length: tl.constexpr = tiles + CTA_COUNT + 1
        ix = tl.arange(0, triton.next_power_of_2(length))
        tl.store(Flags + ix, 0, ix < length)


@triton.jit
def _project_and_route(
    X,
    W,
    B,
    L,
    P,
    Arrivals,
    Y,
    I,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    BM: tl.constexpr,
    TAIL: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
    SPLITS: tl.constexpr,
    SCORING: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GROUPS: tl.constexpr,
    TOP_GROUPS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
    X_FIRST: tl.constexpr,
    TILE_MAJOR: tl.constexpr,
    STAGES: tl.constexpr,
    ROW_MAJOR_STORE: tl.constexpr,
    POLL_WITH_LOAD: tl.constexpr,
):
    PANELS: tl.constexpr = triton.cdiv(E, BN)
    WIDTH: tl.constexpr = PANELS * BN
    M: tl.constexpr = BM + TAIL
    TILES: tl.constexpr = triton.cdiv(T, M)
    CHUNKS: tl.constexpr = triton.cdiv(M, BR)
    PRODUCERS: tl.constexpr = PANELS * SPLITS
    # Claim projection work dynamically. Routing only starts once each
    # outstanding projection has been claimed by an active CTA.
    next_projection = Arrivals + TILES
    finished = next_projection + 1
    task = tl.atomic_add(next_projection, 1, sem="relaxed", scope="gpu")
    while task < TILES * PRODUCERS:
        if TILE_MAJOR:
            tile = task // PRODUCERS
            sub = task % PRODUCERS
        else:
            tile = task % TILES
            sub = task // TILES
        _project_fragment(
            X,
            W,
            L,
            P,
            tile * M,
            sub // SPLITS,
            sub % SPLITS,
            tile,
            T,
            H,
            E,
            SX0,
            SX1,
            SW0,
            SW1,
            BM,
            TAIL,
            BN,
            BK,
            SPLITS,
            X_FIRST,
            STAGES,
            ROW_MAJOR_STORE,
        )
        tl.debug_barrier()
        tl.atomic_add(Arrivals + tile, 1, sem="acq_rel", scope="gpu")
        task = tl.atomic_add(next_projection, 1, sem="relaxed", scope="gpu")
    for route in tl.range(
        tl.program_id(0), TILES * CHUNKS, tl.num_programs(0), loop_unroll_factor=1
    ):
        tile = route // CHUNKS
        flag = Arrivals + tile
        if POLL_WITH_LOAD:
            ready = tl.atomic_add(flag, 0, sem="acquire", scope="gpu")
            tick = 0
            while ready != PRODUCERS:
                hint = tl.load(flag, volatile=True)
                tick += 1
                # The load avoids writing to the polling location. Confirm
                # publication with an acquire, even if the hint stays stale.
                if hint == PRODUCERS or tick % 16 == 0:
                    ready = tl.atomic_add(flag, 0, sem="acquire", scope="gpu")
        else:
            while tl.atomic_add(flag, 0, sem="acquire", scope="gpu") != PRODUCERS:
                pass
        origin = tile * M
        start = origin + (route % CHUNKS) * BR
        if SCORING == "sqrtsoftplus" and GROUPS == TOP_GROUPS and K <= 8:
            rows = start + tl.arange(0, BR)
            _sqrt_routes(
                L,
                P,
                B,
                Y,
                I,
                rows,
                (rows < T) & (rows < origin + M),
                T,
                E,
                WIDTH,
                K,
                BR,
                SPLITS,
                HAS_BIAS,
                NORMALIZE,
                SCALE,
            )
        else:
            _finish_rows(
                L,
                P,
                B,
                Y,
                I,
                start,
                origin + M,
                T,
                E,
                K,
                BR,
                SCORING,
                HAS_BIAS,
                GROUPS,
                TOP_GROUPS,
                NORMALIZE,
                SCALE,
                WIDTH,
                SPLITS,
            )
    tl.debug_barrier()
    previous = tl.atomic_add(finished, 1, sem="acq_rel", scope="gpu")
    if previous == tl.num_programs(0) - 1:
        indices = tl.arange(0, triton.next_power_of_2(TILES + 2))
        tl.store(Arrivals + indices, 0, indices < TILES + 2)


@triton.jit
def _softmax_dense(
    X,
    W,
    L,
    Y,
    I,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    SCALE: tl.constexpr,
):
    # Give every CTA the complete expert dimension. The uneven row fragments
    # share the weight loads but allow the grid to cover a single full wave.
    M: tl.constexpr = M0 + M1 + M2
    row = tl.program_id(0) * M
    r0 = row + tl.arange(0, M0)
    expert = tl.arange(0, E)
    rk = tl.arange(0, 32)
    acc0 = tl.zeros((E, M0), tl.float32)
    if M1:
        r1 = row + M0 + tl.arange(0, M1)
        acc1 = tl.zeros((E, M1), tl.float32)
    if M2:
        r2 = row + M0 + M1 + tl.arange(0, M2)
        acc2 = tl.zeros((E, M2), tl.float32)
    for block in tl.range(H // 32, num_stages=2):
        h = block * 32 + rk
        w = tl.load(W + expert[:, None] * H + h[None, :])
        x0 = tl.load(X + r0[None, :] * H + h[:, None], r0[None, :] < T, 0.0)
        acc0 = tl.dot(w, x0, acc0)
        if M1:
            x1 = tl.load(X + r1[None, :] * H + h[:, None], r1[None, :] < T, 0.0)
            acc1 = tl.dot(w, x1, acc1)
        if M2:
            x2 = tl.load(X + r2[None, :] * H + h[:, None], r2[None, :] < T, 0.0)
            acc2 = tl.dot(w, x2, acc2)
    tl.store(L + r0[None, :] * E + expert[:, None], acc0, r0[None, :] < T)
    if M1:
        tl.store(L + r1[None, :] * E + expert[:, None], acc1, r1[None, :] < T)
    if M2:
        tl.store(L + r2[None, :] * E + expert[:, None], acc2, r2[None, :] < T)
    tl.debug_barrier()
    for block in tl.range(M // 32, loop_unroll_factor=1):
        _softmax_dense_routes(
            L, Y, I, row + block * 32 + tl.arange(0, 32), T, E, K, 32, SCALE
        )
    if M % 32:
        _softmax_dense_routes(
            L, Y, I, row + M - 16 + tl.arange(0, 16), T, E, K, 16, SCALE
        )


@triton.jit
def _softmax_dense_routes(
    L,
    Y,
    I,
    rows,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    SCALE: tl.constexpr,
):
    ex = tl.arange(0, E)
    logits = tl.load(L + rows[:, None] * E + ex[None, :], rows[:, None] < T, 0.0)
    bits = (
        tl.where(logits == 0.0, 0.0, logits).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    )
    sign = tl.full((), 32768, tl.uint16)
    ordered = tl.where((bits & sign) != 0, ~bits, bits ^ sign).to(tl.uint32)
    mask: tl.constexpr = E - 1
    shift: tl.constexpr = 8 if E == 256 else 7
    keys = (ordered << shift) | (mask - ex[None, :]).to(tl.uint32)
    nk: tl.constexpr = triton.next_power_of_2(K)
    if K > 4:
        halves = _top8(tl.reshape(keys, (BR * 2, E // 2)), BR * 2, E // 2)
        a, b = tl.split(tl.permute(tl.reshape(halves, (BR, 2, 8)), (0, 2, 1)))
        selected = tl.sort(tl.maximum(a, tl.flip(b, 1)), descending=True)
    else:
        selected = tl.topk(keys, nk)
    slots = tl.arange(0, nk)
    ids = (mask - (selected & mask)).to(tl.int32)
    code = (selected >> shift).to(tl.uint16)
    raw = tl.where((code & sign) != 0, code ^ sign, ~code)
    values = tl.where(
        slots[None, :] < K,
        raw.to(tl.bfloat16, bitcast=True).to(tl.float32),
        -float("inf"),
    )
    exp = tl.exp(values - tl.max(values, 1)[:, None])
    wt = exp * (SCALE / tl.sum(exp, 1)[:, None])
    out = rows[:, None] * K + slots[None, :]
    valid = (rows[:, None] < T) & (slots[None, :] < K)
    tl.store(Y + out, wt, valid)
    tl.store(I + out, ids, valid)


@triton.jit
def _pair_merge_ten(
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9
):
    v0 = a0
    v1 = a1
    v2 = a2
    v3 = a3
    v4 = a4
    v5 = a5
    v6 = tl.maximum(a6, b9)
    v7 = tl.maximum(a7, b8)
    v8 = tl.maximum(a8, b7)
    v9 = tl.maximum(a9, b6)
    v10 = b5
    v11 = b4
    v12 = b3
    v13 = b2
    v14 = b1
    v15 = b0
    v0, v8 = (tl.maximum(v0, v8), tl.minimum(v0, v8))
    v1, v9 = (tl.maximum(v1, v9), tl.minimum(v1, v9))
    v2, v10 = (tl.maximum(v2, v10), tl.minimum(v2, v10))
    v3, v11 = (tl.maximum(v3, v11), tl.minimum(v3, v11))
    v4, v12 = (tl.maximum(v4, v12), tl.minimum(v4, v12))
    v5, v13 = (tl.maximum(v5, v13), tl.minimum(v5, v13))
    v6, v14 = (tl.maximum(v6, v14), tl.minimum(v6, v14))
    v7, v15 = (tl.maximum(v7, v15), tl.minimum(v7, v15))
    v0, v4 = (tl.maximum(v0, v4), tl.minimum(v0, v4))
    v1, v5 = (tl.maximum(v1, v5), tl.minimum(v1, v5))
    v2, v6 = (tl.maximum(v2, v6), tl.minimum(v2, v6))
    v3, v7 = (tl.maximum(v3, v7), tl.minimum(v3, v7))
    v8, v12 = (tl.maximum(v8, v12), tl.minimum(v8, v12))
    v9, v13 = (tl.maximum(v9, v13), tl.minimum(v9, v13))
    v10, v14 = (tl.maximum(v10, v14), tl.minimum(v10, v14))
    v11, v15 = (tl.maximum(v11, v15), tl.minimum(v11, v15))
    v0, v2 = (tl.maximum(v0, v2), tl.minimum(v0, v2))
    v1, v3 = (tl.maximum(v1, v3), tl.minimum(v1, v3))
    v4, v6 = (tl.maximum(v4, v6), tl.minimum(v4, v6))
    v5, v7 = (tl.maximum(v5, v7), tl.minimum(v5, v7))
    v8, v10 = (tl.maximum(v8, v10), tl.minimum(v8, v10))
    v9, v11 = (tl.maximum(v9, v11), tl.minimum(v9, v11))
    v12, v14 = (tl.maximum(v12, v14), tl.minimum(v12, v14))
    v13, v15 = (tl.maximum(v13, v15), tl.minimum(v13, v15))
    v0, v1 = (tl.maximum(v0, v1), tl.minimum(v0, v1))
    v2, v3 = (tl.maximum(v2, v3), tl.minimum(v2, v3))
    v4, v5 = (tl.maximum(v4, v5), tl.minimum(v4, v5))
    v6, v7 = (tl.maximum(v6, v7), tl.minimum(v6, v7))
    v8, v9 = (tl.maximum(v8, v9), tl.minimum(v8, v9))
    v10, v11 = (tl.maximum(v10, v11), tl.minimum(v10, v11))
    v12, v13 = (tl.maximum(v12, v13), tl.minimum(v12, v13))
    v14, v15 = (tl.maximum(v14, v15), tl.minimum(v14, v15))
    return (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)


@triton.jit
def _pair_select_ten(keys, ROWS: tl.constexpr, E: tl.constexpr):
    tl.static_assert(E % 8 == 0 and E >= 8)
    even, odd = tl.split(tl.reshape(keys, (ROWS, E // 2, 2)))
    q0, q2 = tl.split(tl.reshape(even, (ROWS, E // 4, 2)))
    q1, q3 = tl.split(tl.reshape(odd, (ROWS, E // 4, 2)))
    v0, v4 = tl.split(tl.reshape(q0, (ROWS, E // 8, 2)))
    v1, v5 = tl.split(tl.reshape(q1, (ROWS, E // 8, 2)))
    v2, v6 = tl.split(tl.reshape(q2, (ROWS, E // 8, 2)))
    v3, v7 = tl.split(tl.reshape(q3, (ROWS, E // 8, 2)))
    v0, v1, v2, v3, v4, v5, v6, v7 = _sort8(v0, v1, v2, v3, v4, v5, v6, v7)
    v0, v1, v2, v3, v4, v5, v6, v7 = tl.reduce(
        (v0, v1, v2, v3, v4, v5, v6, v7), 1, _merge8
    )
    slots = tl.arange(0, 16)
    result = tl.full((ROWS, 16), 0, tl.uint32)
    result = tl.where(slots[None, :] == 0, v0[:, None], result)
    result = tl.where(slots[None, :] == 1, v1[:, None], result)
    result = tl.where(slots[None, :] == 2, v2[:, None], result)
    result = tl.where(slots[None, :] == 3, v3[:, None], result)
    result = tl.where(slots[None, :] == 4, v4[:, None], result)
    result = tl.where(slots[None, :] == 5, v5[:, None], result)
    result = tl.where(slots[None, :] == 6, v6[:, None], result)
    result = tl.where(slots[None, :] == 7, v7[:, None], result)
    rest = tl.where(keys >= v7[:, None], 0, keys)
    v8 = tl.max(rest, 1)
    rest = tl.where(rest == v8[:, None], 0, rest)
    v9 = tl.max(rest, 1)
    result = tl.where(slots[None, :] == 8, v8[:, None], result)
    result = tl.where(slots[None, :] == 9, v9[:, None], result)
    # The first eight values are ordered by the merge, and the next two
    # reductions remove each winner before selecting the next value.
    return result


@triton.jit
def _pair_rank_keys(logits, experts):
    bits = logits.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    # Compare both zero encodings as equal before applying the expert tie-break.
    bits = tl.where(bits == 0x8000, 0, bits)
    ordered = tl.where(bits & 0x8000 != 0, ~bits & 0xFFFF, bits ^ 0x8000)
    return (ordered << 9) | (511 - experts)[None, :].to(tl.uint32)


@triton.jit
def _pair_publish_shard(
    z,
    KEYS,
    T: tl.constexpr,
    E: tl.constexpr,
    RP: tl.constexpr,
    BN: tl.constexpr,
    small,
    eb,
    WIDE: tl.constexpr = False,
):
    ex = eb * BN + tl.arange(0, BN)
    keys = _pair_rank_keys(z, ex)
    if WIDE:
        top = _pair_select_ten_wide(keys, RP, BN)
    else:
        top = _pair_select_ten(keys, RP, BN)
    rows = small * RP + tl.arange(0, RP)
    tl.store(
        KEYS + rows[:, None] * (E // BN * 16) + eb * 16 + tl.arange(0, 16)[None, :],
        top,
        rows[:, None] < T,
    )


@triton.jit
def _pair_merge_shards(
    KEYS,
    Y,
    IDS,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    RP: tl.constexpr,
    BN: tl.constexpr,
    small,
    SCALE: tl.constexpr = 1.0,
):
    rows = small * RP + tl.arange(0, RP)
    C: tl.constexpr = E // BN * 16
    keys = tl.load(
        KEYS + rows[:, None] * C + tl.arange(0, C)[None, :], rows[:, None] < T, 0
    )
    top = _pair_select_ten(keys, RP, C)
    ord = top >> 9
    bits = tl.where(ord & 32768 != 0, ord ^ 32768, ~ord & 65535)
    logits = (bits << 16).to(tl.float32, bitcast=True)
    slots = tl.arange(0, 16)
    logits = tl.where(slots[None, :] < K, logits, -float("inf"))
    weight = tl.exp(logits - tl.max(logits, 1)[:, None])
    weight /= tl.sum(weight, 1)[:, None]
    if SCALE != 1.0:
        weight *= SCALE
    ids = 511 - (top & 511).to(tl.int32)
    tl.store(
        Y + rows[:, None] * K + slots[None, :],
        weight,
        (rows[:, None] < T) & (slots[None, :] < K),
    )
    tl.store(
        IDS + rows[:, None] * K + slots[None, :],
        ids,
        (rows[:, None] < T) & (slots[None, :] < K),
    )


@triton.jit
def _pair_sort_sixteen(
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15
):
    v0, v1 = (tl.maximum(v0, v1), tl.minimum(v0, v1))
    v2, v3 = (tl.minimum(v2, v3), tl.maximum(v2, v3))
    v4, v5 = (tl.maximum(v4, v5), tl.minimum(v4, v5))
    v6, v7 = (tl.minimum(v6, v7), tl.maximum(v6, v7))
    v8, v9 = (tl.maximum(v8, v9), tl.minimum(v8, v9))
    v10, v11 = (tl.minimum(v10, v11), tl.maximum(v10, v11))
    v12, v13 = (tl.maximum(v12, v13), tl.minimum(v12, v13))
    v14, v15 = (tl.minimum(v14, v15), tl.maximum(v14, v15))
    v0, v2 = (tl.maximum(v0, v2), tl.minimum(v0, v2))
    v1, v3 = (tl.maximum(v1, v3), tl.minimum(v1, v3))
    v4, v6 = (tl.minimum(v4, v6), tl.maximum(v4, v6))
    v5, v7 = (tl.minimum(v5, v7), tl.maximum(v5, v7))
    v8, v10 = (tl.maximum(v8, v10), tl.minimum(v8, v10))
    v9, v11 = (tl.maximum(v9, v11), tl.minimum(v9, v11))
    v12, v14 = (tl.minimum(v12, v14), tl.maximum(v12, v14))
    v13, v15 = (tl.minimum(v13, v15), tl.maximum(v13, v15))
    v0, v1 = (tl.maximum(v0, v1), tl.minimum(v0, v1))
    v2, v3 = (tl.maximum(v2, v3), tl.minimum(v2, v3))
    v4, v5 = (tl.minimum(v4, v5), tl.maximum(v4, v5))
    v6, v7 = (tl.minimum(v6, v7), tl.maximum(v6, v7))
    v8, v9 = (tl.maximum(v8, v9), tl.minimum(v8, v9))
    v10, v11 = (tl.maximum(v10, v11), tl.minimum(v10, v11))
    v12, v13 = (tl.minimum(v12, v13), tl.maximum(v12, v13))
    v14, v15 = (tl.minimum(v14, v15), tl.maximum(v14, v15))
    v0, v4 = (tl.maximum(v0, v4), tl.minimum(v0, v4))
    v1, v5 = (tl.maximum(v1, v5), tl.minimum(v1, v5))
    v2, v6 = (tl.maximum(v2, v6), tl.minimum(v2, v6))
    v3, v7 = (tl.maximum(v3, v7), tl.minimum(v3, v7))
    v8, v12 = (tl.minimum(v8, v12), tl.maximum(v8, v12))
    v9, v13 = (tl.minimum(v9, v13), tl.maximum(v9, v13))
    v10, v14 = (tl.minimum(v10, v14), tl.maximum(v10, v14))
    v11, v15 = (tl.minimum(v11, v15), tl.maximum(v11, v15))
    v0, v2 = (tl.maximum(v0, v2), tl.minimum(v0, v2))
    v1, v3 = (tl.maximum(v1, v3), tl.minimum(v1, v3))
    v4, v6 = (tl.maximum(v4, v6), tl.minimum(v4, v6))
    v5, v7 = (tl.maximum(v5, v7), tl.minimum(v5, v7))
    v8, v10 = (tl.minimum(v8, v10), tl.maximum(v8, v10))
    v9, v11 = (tl.minimum(v9, v11), tl.maximum(v9, v11))
    v12, v14 = (tl.minimum(v12, v14), tl.maximum(v12, v14))
    v13, v15 = (tl.minimum(v13, v15), tl.maximum(v13, v15))
    v0, v1 = (tl.maximum(v0, v1), tl.minimum(v0, v1))
    v2, v3 = (tl.maximum(v2, v3), tl.minimum(v2, v3))
    v4, v5 = (tl.maximum(v4, v5), tl.minimum(v4, v5))
    v6, v7 = (tl.maximum(v6, v7), tl.minimum(v6, v7))
    v8, v9 = (tl.minimum(v8, v9), tl.maximum(v8, v9))
    v10, v11 = (tl.minimum(v10, v11), tl.maximum(v10, v11))
    v12, v13 = (tl.minimum(v12, v13), tl.maximum(v12, v13))
    v14, v15 = (tl.minimum(v14, v15), tl.maximum(v14, v15))
    v0, v8 = (tl.maximum(v0, v8), tl.minimum(v0, v8))
    v1, v9 = (tl.maximum(v1, v9), tl.minimum(v1, v9))
    v2, v10 = (tl.maximum(v2, v10), tl.minimum(v2, v10))
    v3, v11 = (tl.maximum(v3, v11), tl.minimum(v3, v11))
    v4, v12 = (tl.maximum(v4, v12), tl.minimum(v4, v12))
    v5, v13 = (tl.maximum(v5, v13), tl.minimum(v5, v13))
    v6, v14 = (tl.maximum(v6, v14), tl.minimum(v6, v14))
    v7, v15 = (tl.maximum(v7, v15), tl.minimum(v7, v15))
    v0, v4 = (tl.maximum(v0, v4), tl.minimum(v0, v4))
    v1, v5 = (tl.maximum(v1, v5), tl.minimum(v1, v5))
    v2, v6 = (tl.maximum(v2, v6), tl.minimum(v2, v6))
    v3, v7 = (tl.maximum(v3, v7), tl.minimum(v3, v7))
    v8, v12 = (tl.maximum(v8, v12), tl.minimum(v8, v12))
    v9, v13 = (tl.maximum(v9, v13), tl.minimum(v9, v13))
    v10, v14 = (tl.maximum(v10, v14), tl.minimum(v10, v14))
    v11, v15 = (tl.maximum(v11, v15), tl.minimum(v11, v15))
    v0, v2 = (tl.maximum(v0, v2), tl.minimum(v0, v2))
    v1, v3 = (tl.maximum(v1, v3), tl.minimum(v1, v3))
    v4, v6 = (tl.maximum(v4, v6), tl.minimum(v4, v6))
    v5, v7 = (tl.maximum(v5, v7), tl.minimum(v5, v7))
    v8, v10 = (tl.maximum(v8, v10), tl.minimum(v8, v10))
    v9, v11 = (tl.maximum(v9, v11), tl.minimum(v9, v11))
    v12, v14 = (tl.maximum(v12, v14), tl.minimum(v12, v14))
    v13, v15 = (tl.maximum(v13, v15), tl.minimum(v13, v15))
    v0, v1 = (tl.maximum(v0, v1), tl.minimum(v0, v1))
    v2, v3 = (tl.maximum(v2, v3), tl.minimum(v2, v3))
    v4, v5 = (tl.maximum(v4, v5), tl.minimum(v4, v5))
    v6, v7 = (tl.maximum(v6, v7), tl.minimum(v6, v7))
    v8, v9 = (tl.maximum(v8, v9), tl.minimum(v8, v9))
    v10, v11 = (tl.maximum(v10, v11), tl.minimum(v10, v11))
    v12, v13 = (tl.maximum(v12, v13), tl.minimum(v12, v13))
    v14, v15 = (tl.maximum(v14, v15), tl.minimum(v14, v15))
    return (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)


@triton.jit
def _pair_select_ten_wide(keys, ROWS: tl.constexpr, E: tl.constexpr):
    tl.static_assert(E % 16 == 0)
    q0_0, q0_1 = tl.split(tl.reshape(keys, (ROWS, E // 2, 2)))
    q1_0, q1_2 = tl.split(tl.reshape(q0_0, (ROWS, E // 4, 2)))
    q1_1, q1_3 = tl.split(tl.reshape(q0_1, (ROWS, E // 4, 2)))
    q2_0, q2_4 = tl.split(tl.reshape(q1_0, (ROWS, E // 8, 2)))
    q2_2, q2_6 = tl.split(tl.reshape(q1_2, (ROWS, E // 8, 2)))
    q2_1, q2_5 = tl.split(tl.reshape(q1_1, (ROWS, E // 8, 2)))
    q2_3, q2_7 = tl.split(tl.reshape(q1_3, (ROWS, E // 8, 2)))
    q3_0, q3_8 = tl.split(tl.reshape(q2_0, (ROWS, E // 16, 2)))
    q3_4, q3_12 = tl.split(tl.reshape(q2_4, (ROWS, E // 16, 2)))
    q3_2, q3_10 = tl.split(tl.reshape(q2_2, (ROWS, E // 16, 2)))
    q3_6, q3_14 = tl.split(tl.reshape(q2_6, (ROWS, E // 16, 2)))
    q3_1, q3_9 = tl.split(tl.reshape(q2_1, (ROWS, E // 16, 2)))
    q3_5, q3_13 = tl.split(tl.reshape(q2_5, (ROWS, E // 16, 2)))
    q3_3, q3_11 = tl.split(tl.reshape(q2_3, (ROWS, E // 16, 2)))
    q3_7, q3_15 = tl.split(tl.reshape(q2_7, (ROWS, E // 16, 2)))
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15 = (
        _pair_sort_sixteen(
            q3_0,
            q3_1,
            q3_2,
            q3_3,
            q3_4,
            q3_5,
            q3_6,
            q3_7,
            q3_8,
            q3_9,
            q3_10,
            q3_11,
            q3_12,
            q3_13,
            q3_14,
            q3_15,
        )
    )
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9 = tl.reduce(
        (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9), 1, _pair_merge_ten
    )
    slots = tl.arange(0, 16)
    result = tl.zeros((ROWS, 16), tl.uint32)
    result = tl.where(slots[None, :] == 0, v0[:, None], result)
    result = tl.where(slots[None, :] == 1, v1[:, None], result)
    result = tl.where(slots[None, :] == 2, v2[:, None], result)
    result = tl.where(slots[None, :] == 3, v3[:, None], result)
    result = tl.where(slots[None, :] == 4, v4[:, None], result)
    result = tl.where(slots[None, :] == 5, v5[:, None], result)
    result = tl.where(slots[None, :] == 6, v6[:, None], result)
    result = tl.where(slots[None, :] == 7, v7[:, None], result)
    result = tl.where(slots[None, :] == 8, v8[:, None], result)
    result = tl.where(slots[None, :] == 9, v9[:, None], result)
    return result


@triton.jit
def _pair_route_rows(
    S,
    RF,
    KEYS,
    Y,
    IDS,
    experts,
    eb,
    start,
    flag,
    T: tl.constexpr,
    RP: tl.constexpr,
    WIDE: tl.constexpr = True,
    SORTED: tl.constexpr = True,
    K: tl.constexpr = 10,
    SCALE: tl.constexpr = 1.0,
):
    rows = start + tl.arange(0, RP)
    rounded = tl.load(
        S + rows[:, None] * 512 + experts[None, :], rows[:, None] < T, 0.0
    )
    _pair_route_rounded(
        rounded,
        RF,
        KEYS,
        Y,
        IDS,
        experts,
        eb,
        start,
        flag,
        T,
        RP,
        WIDE,
        SORTED,
        K=K,
        SCALE=SCALE,
    )


@triton.jit
def _pair_project_blocks(
    X,
    W,
    S,
    owned,
    experts,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    ROTATION: tl.constexpr,
):
    # Compile-time fragments share W loads. Preserve each caller's K order
    # and overlap ownership, including the final block shifted back from T.
    start = tl.minimum(owned, T - M0 - M1 - M2)
    r0 = start + tl.arange(0, M0)
    k = tl.arange(0, 32)
    a0 = tl.zeros((256, M0), tl.float32)
    if M1:
        r1 = start + M0 + tl.arange(0, M1)
        a1 = tl.zeros((256, M1), tl.float32)
    if M2:
        r2 = start + M0 + M1 + tl.arange(0, M2)
        a2 = tl.zeros((256, M2), tl.float32)
    if ROTATION == "owned":
        twist = owned // 64 % 8
    elif ROTATION == "program":
        twist = tl.program_id(0) % 8
    else:
        twist = 0
    for step in tl.range(H // 32, num_stages=2):
        h = (step ^ twist) * 32 + k
        w = tl.load(W + experts[:, None] * H + h[None, :])
        x0 = tl.load(X + r0[None, :] * H + h[:, None])
        if M1:
            x1 = tl.load(X + r1[None, :] * H + h[:, None])
        if M2:
            x2 = tl.load(X + r2[None, :] * H + h[:, None])
        a0 = tl.dot(w, x0, a0)
        if M1:
            a1 = tl.dot(w, x1, a1)
        if M2:
            a2 = tl.dot(w, x2, a2)
    tl.store(
        S + r0[None, :] * E + experts[:, None], a0.to(tl.bfloat16), r0[None, :] >= owned
    )
    if M1:
        tl.store(
            S + r1[None, :] * E + experts[:, None],
            a1.to(tl.bfloat16),
            r1[None, :] >= owned,
        )
    if M2:
        tl.store(
            S + r2[None, :] * E + experts[:, None],
            a2.to(tl.bfloat16),
            r2[None, :] >= owned,
        )


@triton.jit
def _pair_project_variable(
    X, W, S, T: tl.constexpr, H: tl.constexpr, E: tl.constexpr, TILE_COUNT: tl.constexpr
):
    # Keep the 16-row extension when every large block has 272 rows.
    base: tl.constexpr = min(256, T // (TILE_COUNT * 16) * 16)
    long_tiles: tl.constexpr = triton.cdiv(T - TILE_COUNT * base, 16)
    tl.static_assert(base == 80 or base == 96 or base == 256)
    pid = tl.program_id(0)
    tile = pid % TILE_COUNT
    ex = pid // TILE_COUNT * 256 + tl.arange(0, 256)
    owned = tile * base + tl.minimum(tile, long_tiles) * 16
    if base == 256:
        _pair_project_blocks(X, W, S, owned, ex, T, H, E, 128, 64, 0, "program")
        tl.debug_barrier()
        if tile < long_tiles:
            _pair_project_blocks(
                X, W, S, owned + 192, ex, T, H, E, 64, 16, 0, "program"
            )
        else:
            _pair_project_blocks(X, W, S, owned + 192, ex, T, H, E, 64, 0, 0, "program")
    elif tile < long_tiles:
        _pair_project_blocks(
            X, W, S, owned, ex, T, H, E, 64, 32, 16 if base == 96 else 0, "owned"
        )
    else:
        _pair_project_blocks(
            X, W, S, owned, ex, T, H, E, 64, 16 if base == 80 else 32, 0, "owned"
        )


@triton.jit
def _merge_sorted_step(values, ROWS: tl.constexpr, SPAN: tl.constexpr):
    pairs = tl.reshape(values, (ROWS, 16 // (2 * SPAN), 2, SPAN))
    left, right = tl.split(tl.permute(pairs, (0, 1, 3, 2)))
    high = tl.maximum(left, right)
    low = tl.minimum(left, right)
    return tl.reshape(tl.permute(tl.join(high, low), (0, 1, 3, 2)), (ROWS, 16))


@triton.jit
def _merge_sorted_pair(left, right, ROWS: tl.constexpr):
    # Each input already contains ten descending keys followed by zeros.
    # Compare mirrored entries to keep the larger half of all 32 keys.
    values = tl.maximum(left, tl.flip(right, 1))
    values = _merge_sorted_step(values, ROWS, 8)
    values = _merge_sorted_step(values, ROWS, 4)
    values = _merge_sorted_step(values, ROWS, 2)
    return _merge_sorted_step(values, ROWS, 1)


@triton.jit
def _pair_route_rounded(
    rounded,
    RF,
    KEYS,
    Y,
    IDS,
    experts,
    eb,
    start,
    flag,
    T: tl.constexpr,
    RP: tl.constexpr,
    WIDE: tl.constexpr = True,
    SORTED: tl.constexpr = True,
    K: tl.constexpr = 10,
    SCALE: tl.constexpr = 1.0,
):
    rows = start + tl.arange(0, RP)
    slots = tl.arange(0, 16)
    valid = rows[:, None] < T
    keys = _pair_rank_keys(rounded, experts)
    if WIDE:
        winners = _pair_select_ten_wide(keys, RP, 256)
    else:
        winners = _pair_select_ten(keys, RP, 256)
    lists = KEYS + rows[:, None] * 32
    tl.store(lists + eb * 16 + slots[None, :], winners, valid)
    tl.debug_barrier()
    ticket = tl.atomic_add(RF + flag, 1, sem="acq_rel", scope="gpu")
    if ticket & 1:
        mask = valid & (slots[None, :] < K)
        if SORTED:
            left = tl.load(lists + slots[None, :], valid, 0)
            right = tl.load(lists + 16 + slots[None, :], valid, 0)
            winner = _merge_sorted_pair(left, right, RP)
        else:
            pair = tl.load(lists + tl.arange(0, 32)[None, :], valid, 0)
            winner = _pair_select_ten(pair, RP, 32)
        code = winner >> 9
        raw = tl.where(code & 32768 != 0, code ^ 32768, ~code & 65535)
        logits = (raw << 16).to(tl.float32, bitcast=True)
        logits = tl.where(slots[None, :] < K, logits, -float("inf"))
        exp = tl.exp(logits - tl.max(logits, 1)[:, None])
        probs = exp / tl.sum(exp, 1)[:, None]
        if SCALE != 1.0:
            probs *= SCALE
        offsets = rows[:, None] * K + slots[None, :]
        tl.store(Y + offsets, probs, mask)
        tl.store(IDS + offsets, 511 - (winner & 511).to(tl.int32), mask)


@triton.jit
def _pair_publish_registers(
    block,
    S,
    RF,
    KEYS,
    Y,
    IDS,
    start,
    experts,
    eb,
    flag,
    T: tl.constexpr,
    E: tl.constexpr,
    ROWS: tl.constexpr,
    K: tl.constexpr = 10,
    SCALE: tl.constexpr = 1.0,
):
    rows = start + tl.arange(0, ROWS)
    rounded = block.to(tl.bfloat16)
    tl.store(S + rows[:, None] * E + experts[None, :], rounded, rows[:, None] < T)
    _pair_route_rounded(
        rounded, RF, KEYS, Y, IDS, experts, eb, start, flag, T, ROWS, K=K, SCALE=SCALE
    )


@triton.jit
def _pair_project_wide(
    X,
    W,
    S,
    RF,
    KEYS,
    Y,
    IDS,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr = 10,
    SCALE: tl.constexpr = 1.0,
):
    tiles: tl.constexpr = triton.cdiv(T, 160)
    pid = tl.program_id(0)
    tile, eb = pid % tiles, pid // tiles
    start = tile * 160
    experts = eb * 256 + tl.arange(0, 256)
    r0 = start + tl.arange(0, 128)
    r1 = start + 128 + tl.arange(0, 32)
    k = tl.arange(0, 32)
    a0 = tl.zeros((256, 128), tl.float32)
    a1 = tl.zeros((256, 32), tl.float32)
    for step in tl.range(H // 32, num_stages=2):
        h = (step ^ (tile % 8)) * 32 + k
        w = tl.load(W + experts[:, None] * H + h[None, :])
        x0 = tl.load(X + r0[None, :] * H + h[:, None], r0[None, :] < T, 0.0)
        x1 = tl.load(X + r1[None, :] * H + h[:, None], r1[None, :] < T, 0.0)
        a0 = tl.dot(w, x0, a0)
        a1 = tl.dot(w, x1, a1)
    low, high = tl.split(tl.permute(tl.reshape(a0, (256, 2, 64)), (2, 0, 1)))
    first = tl.where(eb == 0, low, high)
    second = tl.where(eb == 0, high, low)
    # The halves publish in opposite order so either CTA can finish routing.
    flag = tile * 3
    _pair_publish_registers(
        first,
        S,
        RF,
        KEYS,
        Y,
        IDS,
        start + eb * 64,
        experts,
        eb,
        flag + eb,
        T,
        E,
        64,
        K=K,
        SCALE=SCALE,
    )
    _pair_publish_registers(
        second,
        S,
        RF,
        KEYS,
        Y,
        IDS,
        start + (1 - eb) * 64,
        experts,
        eb,
        flag + 1 - eb,
        T,
        E,
        64,
        K=K,
        SCALE=SCALE,
    )
    _pair_publish_registers(
        tl.trans(a1),
        S,
        RF,
        KEYS,
        Y,
        IDS,
        start + 128,
        experts,
        eb,
        flag + 2,
        T,
        E,
        32,
        K=K,
        SCALE=SCALE,
    )


@triton.jit
def _pair_project_large(X, W, S, T: tl.constexpr, H: tl.constexpr, E: tl.constexpr):
    nt: tl.constexpr = triton.cdiv(T, 320)
    pid = tl.program_id(0)
    start = pid % nt * 320
    experts = pid // nt * 256 + tl.arange(0, 256)
    _pair_project_blocks(X, W, S, start, experts, T, H, E, 128, 64, 0, "program")
    tl.debug_barrier()
    if start + 192 < T:
        _pair_project_blocks(
            X, W, S, start + 192, experts, T, H, E, 128, 0, 0, "program"
        )


@triton.jit
def _softmax_pair(
    X,
    W,
    S,
    P,
    F,
    RF,
    KEYS,
    Y,
    IDS,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SH: tl.constexpr,
    RP: tl.constexpr,
    TILE_COUNT: tl.constexpr,
    SCALE: tl.constexpr = 1.0,
):
    if BN == 128:
        pid = tl.program_id(0)
        if BM == 128:
            task_count: tl.constexpr = TILE_COUNT * (E // BN)
            task, sh = pid % task_count, pid // task_count
        else:
            sh = pid % SH
            task = pid // SH
        EB: tl.constexpr = E // BN
        NP: tl.constexpr = BM // RP
        tl.static_assert((SH == 2 or SH == 3) and EB == 4)
        tile = task // EB
        eb = task % EB
        rows = tile * BM + tl.arange(0, BM)
        ex = eb * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), tl.float32)
        LO: tl.constexpr = triton.cdiv(H // BK, SH)
        for j in tl.range(LO, num_stages=2):
            ix = sh * LO + j ^ tile // 8 % 8
            h = ix * BK + kk
            x = tl.load(
                X + rows[:, None] * H + h[None, :],
                (rows[:, None] < T) & (h[None, :] < H),
                0.0,
            )
            w = tl.load(
                W + ex[:, None] * H + h[None, :],
                h[None, :] < H,
                0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc)
        tl.store(
            P + sh * T * E + rows[:, None] * E + ex[None, :], acc, rows[:, None] < T
        )
        tl.debug_barrier()
        for sub in tl.range(NP, loop_unroll_factor=1, num_stages=1):
            panel = (sub + sh) % NP
            small = tile * NP + panel
            cycle: tl.constexpr = triton.next_power_of_2(SH)
            increment = 1 + (sh == SH - 1).to(tl.int32) * (cycle - SH)
            previous = tl.atomic_add(
                F + task * NP + panel, increment, sem="acq_rel", scope="gpu"
            )
            if (previous & (cycle - 1)) + increment == cycle:
                rr = small * RP + tl.arange(0, RP)
                ee = eb * BN + tl.arange(0, BN)
                ix = rr[:, None] * E + ee[None, :]
                zz = tl.load(P + ix, rr[:, None] < T, 0.0)
                for s in tl.static_range(1, SH):
                    zz += tl.load(P + s * T * E + ix, rr[:, None] < T, 0.0)
                z = zz.to(tl.bfloat16)
                tl.store(S + ix, z, rr[:, None] < T)
                _pair_publish_shard(z, KEYS, T, E, RP, BN, small, eb)
                tl.debug_barrier()
                ticket = tl.atomic_add(RF + small, 1, sem="acq_rel", scope="gpu")
                if ticket & EB - 1 == EB - 1:
                    _pair_merge_shards(
                        KEYS, Y, IDS, T, E, K, RP, BN, small, SCALE=SCALE
                    )
    elif BM == 80:
        tl.static_assert(
            BM == 80 and BN == 256 and (BK == 32) and (SH == 1) and (RP == 64)
        )
        NT: tl.constexpr = triton.cdiv(T, BM)
        pid = tl.program_id(0)
        tile, eb = (pid % NT, pid // NT)
        start = tile * BM
        expert = eb * BN + tl.arange(0, BN)
        _pair_project_blocks(X, W, S, start, expert, T, H, E, 64, 16, 0, "owned")
        tl.debug_barrier()
        for step in tl.range(2, num_stages=1, loop_unroll_factor=1):
            if step + eb & 1 == 0:
                _pair_route_rows(
                    S,
                    RF,
                    KEYS,
                    Y,
                    IDS,
                    expert,
                    eb,
                    start,
                    tile * 2,
                    T,
                    64,
                    True,
                    False,
                    K=K,
                    SCALE=SCALE,
                )
            else:
                _pair_route_rows(
                    S,
                    RF,
                    KEYS,
                    Y,
                    IDS,
                    expert,
                    eb,
                    start + 64,
                    tile * 2 + 1,
                    T,
                    16,
                    False,
                    False,
                    K=K,
                    SCALE=SCALE,
                )
    elif BM == 96:
        base: tl.constexpr = T // (TILE_COUNT * 16) * 16
        long_count: tl.constexpr = triton.cdiv(T - TILE_COUNT * base, 16)
        tl.static_assert(base == 80 or base == 96)
        _pair_project_variable(X, W, S, T, H, E, TILE_COUNT)
        tl.debug_barrier()
        pid = tl.program_id(0)
        tile, eb = (pid % TILE_COUNT, pid // TILE_COUNT)
        start = tile * base + tl.minimum(tile, long_count) * 16
        experts = eb * 256 + tl.arange(0, 256)
        flag = 3 * tile
        for step in tl.range(2, num_stages=1, loop_unroll_factor=1):
            if step + eb & 1 == 0:
                _pair_route_rows(
                    S,
                    RF,
                    KEYS,
                    Y,
                    IDS,
                    experts,
                    eb,
                    start,
                    flag,
                    T,
                    64,
                    False,
                    K=K,
                    SCALE=SCALE,
                )
            elif base == 80:
                if tile < long_count:
                    _pair_route_rows(
                        S,
                        RF,
                        KEYS,
                        Y,
                        IDS,
                        experts,
                        eb,
                        start + 64,
                        flag + 1,
                        T,
                        32,
                        False,
                        K=K,
                        SCALE=SCALE,
                    )
                else:
                    _pair_route_rows(
                        S,
                        RF,
                        KEYS,
                        Y,
                        IDS,
                        experts,
                        eb,
                        start + 64,
                        flag + 1,
                        T,
                        16,
                        False,
                        K=K,
                        SCALE=SCALE,
                    )
            else:
                _pair_route_rows(
                    S,
                    RF,
                    KEYS,
                    Y,
                    IDS,
                    experts,
                    eb,
                    start + 64,
                    flag + 1,
                    T,
                    32,
                    False,
                    K=K,
                    SCALE=SCALE,
                )
        if base == 96:
            if tile < long_count:
                _pair_route_rows(
                    S,
                    RF,
                    KEYS,
                    Y,
                    IDS,
                    experts,
                    eb,
                    start + 96,
                    flag + 2,
                    T,
                    16,
                    False,
                    K=K,
                    SCALE=SCALE,
                )
    elif BM == 128:
        nlong: tl.constexpr = triton.cdiv(T - TILE_COUNT * 64, 64)
        pid = tl.program_id(0)
        tile, eb = (pid % TILE_COUNT, pid // TILE_COUNT)
        nshort: tl.constexpr = TILE_COUNT - nlong
        long_tile = tl.where(eb == 0, tile < nlong, tile >= nshort)
        first_panel = tile + tl.where(
            eb == 0, tl.minimum(tile, nlong), tl.maximum(tile - nshort, 0)
        )
        start = first_panel * 64
        ex = eb * 256 + tl.arange(0, 256)
        if long_tile:
            _pair_project_blocks(X, W, S, start, ex, T, H, E, 128, 0, 0, "none")
        else:
            _pair_project_blocks(X, W, S, start, ex, T, H, E, 64, 0, 0, "none")
        tl.debug_barrier()
        for step in tl.range(2, num_stages=1, loop_unroll_factor=1):
            panel = step + eb & 1
            if panel == 0 or long_tile:
                _pair_route_rows(
                    S,
                    RF,
                    KEYS,
                    Y,
                    IDS,
                    ex,
                    eb,
                    start + 64 * panel,
                    first_panel + panel,
                    T,
                    64,
                    K=K,
                    SCALE=SCALE,
                )
    elif BM == 160:
        tl.static_assert(
            BN == 256 and BK == 32 and E == 512 and K >= 9 and K <= 10 and SH == 1
        )
        _pair_project_wide(X, W, S, RF, KEYS, Y, IDS, T, H, E, K=K, SCALE=SCALE)
    elif BM == 272:
        _pair_project_variable(X, W, S, T, H, E, TILE_COUNT)
        tl.debug_barrier()
        large_count: tl.constexpr = triton.cdiv(T - TILE_COUNT * 256, 16)
        pid = tl.program_id(0)
        tile, eb = (pid % TILE_COUNT, pid // TILE_COUNT)
        start = tile * 256 + tl.minimum(tile, large_count) * 16
        expert = eb * 256 + tl.arange(0, 256)
        for step in tl.range(4, num_stages=1, loop_unroll_factor=1):
            panel = step + 2 * eb & 3
            _pair_route_rows(
                S,
                RF,
                KEYS,
                Y,
                IDS,
                expert,
                eb,
                start + 64 * panel,
                tile * 5 + panel,
                T,
                64,
                True,
                False,
                K=K,
                SCALE=SCALE,
            )
        if tile < large_count:
            _pair_route_rows(
                S,
                RF,
                KEYS,
                Y,
                IDS,
                expert,
                eb,
                start + 256,
                tile * 5 + 4,
                T,
                16,
                True,
                False,
                K=K,
                SCALE=SCALE,
            )
    elif BM == 320:
        tl.static_assert(
            BM == 320 and BN == 256 and (BK == 32) and (SH == 1) and (RP == 64)
        )
        _pair_project_large(X, W, S, T, H, E)
        NT: tl.constexpr = triton.cdiv(T, BM)
        pid = tl.program_id(0)
        tile, eb = (pid % NT, pid // NT)
        experts = eb * BN + tl.arange(0, BN)
        tl.debug_barrier()
        for step in tl.range(5, loop_unroll_factor=1, num_stages=1):
            panel = tile * 5 + (step + 2 * eb) % 5
            rows = panel * RP + tl.arange(0, RP)
            scores = tl.load(
                S + rows[:, None] * E + experts[None, :], rows[:, None] < T, 0.0
            )
            _pair_publish_shard(scores, KEYS, T, E, RP, BN, panel, eb, True)
            tl.debug_barrier()
            ticket = tl.atomic_add(RF + panel, 1, sem="acq_rel", scope="gpu")
            if ticket & 1 == 1:
                _pair_merge_shards(KEYS, Y, IDS, T, E, K, RP, BN, panel, SCALE=SCALE)
    else:
        tl.static_assert(False, "Unsupported projection geometry")


@triton.jit
def _publish_eight(
    z,
    Keys,
    rows,
    panel,
    T: tl.constexpr,
    BN: tl.constexpr,
    RP: tl.constexpr,
    USE_BITONIC: tl.constexpr,
    E: tl.constexpr = 256,
):
    ID_BITS: tl.constexpr = 7 + (E == 256)
    expert = panel * BN + tl.arange(0, BN)
    bits = z.to(tl.bfloat16).to(tl.float32)
    bits = tl.where(bits == 0.0, 0.0, bits).to(tl.uint32, bitcast=True) >> 16
    ordered = tl.where((bits & 32768) != 0, (~bits) & 65535, bits ^ 32768)
    keys = (ordered << ID_BITS) | (E - 1 - expert)[None, :].to(tl.uint32)
    if USE_BITONIC:
        winners = tl.topk(keys, 8)
    else:
        winners = _top8(keys, RP, BN)
    tl.store(
        Keys + rows[:, None] * (E // BN * 8) + panel * 8 + tl.arange(0, 8)[None, :],
        winners,
        rows[:, None] < T,
    )


@triton.jit
def _merge_eight_rows(
    Keys,
    Y,
    I,
    origin,
    T: tl.constexpr,
    BN: tl.constexpr,
    RP: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    E: tl.constexpr = 256,
):
    ID_BITS: tl.constexpr = 7 + (E == 256)
    width: tl.constexpr = E // BN * 8
    for piece in tl.static_range(RP // 16):
        rows = origin + piece * 16 + tl.arange(0, 16)
        keys = tl.load(
            Keys + rows[:, None] * width + tl.arange(0, width)[None, :],
            rows[:, None] < T,
            0,
        )
        half = tl.reshape(keys, (32, width // 2))
        if width > 16:
            half = tl.topk(half, 8)
        a, b = tl.split(tl.permute(tl.reshape(half, (16, 2, 8)), (0, 2, 1)))
        chosen = tl.sort(tl.maximum(a, tl.flip(b, 1)), descending=True)
        order = chosen >> ID_BITS
        bits = tl.where((order & 32768) != 0, order ^ 32768, (~order) & 65535)
        logits = (bits << 16).to(tl.float32, bitcast=True)
        if K < 8:
            logits = tl.where(tl.arange(0, 8)[None, :] < K, logits, -float("inf"))
        exp = tl.exp(logits - tl.max(logits, 1)[:, None])
        weight = exp / tl.sum(exp, 1)[:, None]
        if SCALE != 1.0:
            weight *= SCALE
        out = rows[:, None] * K + tl.arange(0, 8)[None, :]
        valid = rows[:, None] < T
        if K < 8:
            valid &= tl.arange(0, 8)[None, :] < K
        tl.store(Y + out, weight, valid)
        tl.store(I + out, (E - 1 - (chosen & (E - 1))).to(tl.int32), valid)


@triton.jit
def _softmax_sharded(
    X,
    W,
    L,
    P,
    Flags,
    Keys,
    Y,
    I,
    T: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLITS: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    E: tl.constexpr = 256,
):
    participants: tl.constexpr = E // BN
    subrows: tl.constexpr = BM // 32
    pid = tl.program_id(0)
    split = pid % SPLITS
    task = pid // SPLITS
    tile = task // participants
    panel = task % participants
    rows = tile * BM + tl.arange(0, BM)
    experts = panel * BN + tl.arange(0, BN)
    rk = tl.arange(0, 64)
    steps: tl.constexpr = triton.cdiv(H // 64, SPLITS)
    acc = tl.zeros((BM, BN), tl.float32)
    for j in tl.range(steps, num_stages=2):
        h = (split * steps + j) * 64 + rk
        x = tl.load(
            X + rows[:, None] * H + h[None, :],
            (rows[:, None] < T) & (h[None, :] < H),
            0.0,
        )
        w = tl.load(W + experts[:, None] * H + h[None, :], h[None, :] < H, 0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        P + split * T * E + rows[:, None] * E + experts[None, :],
        acc,
        rows[:, None] < T,
    )
    tl.debug_barrier()
    for step in tl.range(subrows, loop_unroll_factor=1, num_stages=1):
        chunk = (step + split) % subrows
        stripe = tile * subrows + chunk
        flag = Flags + task * subrows + chunk
        if SPLITS == 3:
            count = 1 + (split == 2).to(tl.int32)
            before = tl.atomic_add(flag, count, sem="acq_rel", scope="gpu")
            ready = ((before & 3) + count) == 4
        else:
            before = tl.atomic_add(flag, 1, sem="acq_rel", scope="gpu")
            ready = (before & 1) != 0
        if ready:
            rr = stripe * 32 + tl.arange(0, 32)
            off = rr[:, None] * E + experts[None, :]
            z = tl.load(P + off, rr[:, None] < T, 0.0)
            for k_part in tl.static_range(1, SPLITS):
                z += tl.load(P + k_part * T * E + off, rr[:, None] < T, 0.0)
            rounded = z.to(tl.bfloat16)
            tl.store(L + off, rounded, rr[:, None] < T)
            _publish_eight(rounded, Keys, rr, panel, T, BN, 32, SPLITS == 3, E=E)
            tl.debug_barrier()
            ticket = tl.atomic_add(Flags + T + stripe, 1, sem="acq_rel", scope="gpu")
            if (ticket & (participants - 1)) == participants - 1:
                _merge_eight_rows(Keys, Y, I, stripe * 32, T, BN, 32, K, SCALE, E=E)


@triton.jit
def _softmax_spatial_panel(
    X,
    W,
    L,
    Flags,
    Keys,
    Y,
    I,
    start,
    tile,
    panel,
    T: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    E: tl.constexpr = 256,
):
    BN: tl.constexpr = E // 2
    rows = start + tl.arange(0, BM)
    ex = panel * BN + tl.arange(0, BN)
    rk = tl.arange(0, 64)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in tl.range(H // 64, num_stages=2):
        h = (k ^ (tile % 8)) * 64 + rk
        x = tl.load(X + rows[:, None] * H + h[None, :], rows[:, None] < T, 0.0)
        w = tl.load(W + ex[None, :] * H + h[:, None])
        acc = tl.dot(x, w, acc)
    tl.store(
        L + rows[:, None] * E + ex[None, :], acc.to(tl.bfloat16), rows[:, None] < T
    )
    tl.debug_barrier()
    for step in tl.range(BM // 32, loop_unroll_factor=1, num_stages=1):
        sub = (step + panel) % (BM // 32)
        stripe = start // 32 + sub
        rr = stripe * 32 + tl.arange(0, 32)
        z = tl.load(L + rr[:, None] * E + ex[None, :], rr[:, None] < T, 0.0)
        _publish_eight(z, Keys, rr, panel, T, BN, 32, False, E=E)
        tl.debug_barrier()
        ticket = tl.atomic_add(Flags + T + stripe, 1, sem="acq_rel", scope="gpu")
        if ticket & 1:
            _merge_eight_rows(Keys, Y, I, stripe * 32, T, BN, 32, K, SCALE, E=E)


@triton.jit
def _softmax_spatial(
    X,
    W,
    L,
    Flags,
    Keys,
    Y,
    I,
    T: tl.constexpr,
    H: tl.constexpr,
    GRID: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    E: tl.constexpr = 256,
):
    row_tiles: tl.constexpr = triton.cdiv(T, 64)
    whole: tl.constexpr = 4 * row_tiles - GRID
    pid = tl.program_id(0)
    if pid < whole:
        task = pid
        base = (task // 16) * 8
        group = tl.minimum(8, row_tiles - base)
        tile = base + (task % 16) % group
        panel = (task % 16) // group
        _softmax_spatial_panel(
            X, W, L, Flags, Keys, Y, I, tile * 64, tile, panel, T, H, 64, K, SCALE, E=E
        )
    else:
        task = whole + (pid - whole) // 2
        base = (task // 16) * 8
        group = tl.minimum(8, row_tiles - base)
        tile = base + (task % 16) % group
        panel = (task % 16) // group
        start = tile * 64 + ((pid - whole) % 2) * 32
        _softmax_spatial_panel(
            X, W, L, Flags, Keys, Y, I, start, tile, panel, T, H, 32, K, SCALE, E=E
        )


@triton.jit
def _megagate(
    X,
    W,
    B,
    L,
    P,
    Arrivals,
    Keys,
    Y,
    I,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    BM: tl.constexpr,
    TAIL: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
    SPLITS: tl.constexpr,
    SCORING: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GROUPS: tl.constexpr,
    TOP_GROUPS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
    COOPERATIVE: tl.constexpr,
    COMPACT: tl.constexpr,
    PERSISTENT: tl.constexpr,
    X_FIRST: tl.constexpr,
    REPEAT: tl.constexpr,
    BALANCED_TILES: tl.constexpr,
    DENSE_TAIL: tl.constexpr,
    SQRT_DUAL: tl.constexpr,
    SQRT_GRID: tl.constexpr,
    TILE_MAJOR: tl.constexpr,
    PROJECTION_STAGES: tl.constexpr,
    ROW_MAJOR_STORE: tl.constexpr,
    POLL_WITH_LOAD: tl.constexpr,
    PAIR_ROWS: tl.constexpr,
    PAIR_TILES: tl.constexpr,
    EIGHT_GRID: tl.constexpr,
):
    if SQRT_DUAL:
        _sqrt_dual_projection(
            X, W, B, L, Y, I, T, H, E, K, BM, TAIL, HAS_BIAS, NORMALIZE, SCALE
        )
        return
    if EIGHT_GRID:
        if SPLITS == 1:
            _softmax_spatial(
                X, W, L, Arrivals, Keys, Y, I, T, H, EIGHT_GRID, K, SCALE, E=E
            )
        else:
            _softmax_sharded(
                X, W, L, P, Arrivals, Keys, Y, I, T, H, BM, BN, SPLITS, K, SCALE, E=E
            )
        return
    if PAIR_ROWS:
        _softmax_pair(
            X,
            W,
            L,
            P,
            Arrivals,
            Arrivals + T,
            Keys,
            Y,
            I,
            T,
            H,
            E,
            K,
            PAIR_ROWS,
            BN,
            BK,
            SPLITS,
            32 if BN == 128 else 64,
            PAIR_TILES,
            SCALE=SCALE,
        )
        return
    if DENSE_TAIL >= 0:
        _softmax_dense(X, W, L, Y, I, T, H, E, K, BM, TAIL, DENSE_TAIL, SCALE)
        return
    if BALANCED_TILES:
        ROWS: tl.constexpr = 32
        CHUNKS: tl.constexpr = triton.cdiv(T, ROWS)
        BALANCED_PANELS: tl.constexpr = triton.cdiv(E, BN)
        LONG_TILES: tl.constexpr = CHUNKS - BALANCED_TILES
        pid = tl.program_id(0)
        tile = pid % BALANCED_TILES
        panel = pid // BALANCED_TILES
        chunk = tile + tl.minimum(tile, LONG_TILES)
        start = chunk * ROWS
        if tile < LONG_TILES:
            _project_fragment(
                X,
                W,
                L,
                P,
                start,
                panel,
                0,
                tile,
                T,
                H,
                E,
                SX0,
                SX1,
                SW0,
                SW1,
                64,
                0,
                BN,
                BK,
                1,
                X_FIRST,
            )
        else:
            _project_fragment(
                X,
                W,
                L,
                P,
                start,
                panel,
                0,
                tile,
                T,
                H,
                E,
                SX0,
                SX1,
                SW0,
                SW1,
                32,
                0,
                BN,
                BK,
                1,
                X_FIRST,
            )
        tl.debug_barrier()
        _publish_ranks(
            L,
            P,
            B,
            Keys,
            Arrivals,
            Y,
            I,
            start,
            chunk,
            panel,
            0,
            T,
            E,
            K,
            32,
            BN,
            BR,
            CHUNKS,
            BALANCED_PANELS,
            1,
            SCALE,
            SCORING,
            HAS_BIAS,
            NORMALIZE,
        )
        if tile < LONG_TILES:
            _publish_ranks(
                L,
                P,
                B,
                Keys,
                Arrivals,
                Y,
                I,
                start + ROWS,
                chunk + 1,
                panel,
                0,
                T,
                E,
                K,
                32,
                BN,
                BR,
                CHUNKS,
                BALANCED_PANELS,
                1,
                SCALE,
                SCORING,
                HAS_BIAS,
                NORMALIZE,
            )
        return
    if SQRT_GRID:
        _sqrt_persistent(
            X,
            W,
            B,
            L,
            P,
            Arrivals,
            Y,
            I,
            T,
            H,
            K,
            SPLITS,
            BR,
            SQRT_GRID,
            HAS_BIAS,
            NORMALIZE,
            SCALE,
        )
        return
    if PERSISTENT:
        _project_and_route(
            X,
            W,
            B,
            L,
            P,
            Arrivals,
            Y,
            I,
            T,
            H,
            E,
            K,
            SX0,
            SX1,
            SW0,
            SW1,
            BM,
            TAIL,
            BN,
            BK,
            BR,
            SPLITS,
            SCORING,
            HAS_BIAS,
            GROUPS,
            TOP_GROUPS,
            NORMALIZE,
            SCALE,
            X_FIRST,
            TILE_MAJOR,
            PROJECTION_STAGES,
            ROW_MAJOR_STORE,
            POLL_WITH_LOAD,
        )
        return
    PANELS: tl.constexpr = triton.cdiv(E, BN)
    WIDTH: tl.constexpr = PANELS * BN
    M: tl.constexpr = BM + TAIL
    TILES: tl.constexpr = triton.cdiv(T, M * REPEAT)
    FRAGMENTS: tl.constexpr = TILES * REPEAT
    task = tl.program_id(0)
    tile = task % TILES
    if COMPACT and REPEAT == 2:
        # Finish both matrix fragments before publishing candidates. This
        # keeps the matrix pipeline independent of the routing epilogue.
        FULL: tl.constexpr = 2 * BM + TAIL
        tile = task % triton.cdiv(T, FULL)
        panel = task // triton.cdiv(T, FULL)
        start = tile * FULL
        _project_fragment(
            X,
            W,
            L,
            P,
            start,
            panel,
            0,
            tile,
            T,
            H,
            E,
            SX0,
            SX1,
            SW0,
            SW1,
            BM,
            TAIL,
            BN,
            BK,
            1,
            X_FIRST,
        )
        if start + M < T:
            _project_fragment(
                X,
                W,
                L,
                P,
                start + M,
                panel,
                0,
                tile,
                T,
                H,
                E,
                SX0,
                SX1,
                SW0,
                SW1,
                BM,
                0,
                BN,
                BK,
                1,
                X_FIRST,
            )
        tl.debug_barrier()
        _publish_ranks(
            L,
            P,
            B,
            Keys,
            Arrivals,
            Y,
            I,
            start,
            tile,
            panel,
            0,
            T,
            E,
            K,
            FULL,
            BN,
            BR,
            triton.cdiv(T, FULL),
            PANELS,
            1,
            SCALE,
            SCORING,
            HAS_BIAS,
            NORMALIZE,
        )
        return
    if COOPERATIVE and COMPACT and SPLITS > 1:
        tile = task // (PANELS * SPLITS)
        expert_panel = (task // SPLITS) % PANELS
        k_shard = task % SPLITS
    else:
        expert_panel = task // (TILES * SPLITS)
        k_shard = (task // TILES) % SPLITS
    for turn in tl.static_range(REPEAT):
        fragment = tile * REPEAT + turn
        owned = fragment * M
        if turn == 0 or owned < T:
            if COOPERATIVE:
                split = k_shard
                panel = expert_panel
                _project_fragment(
                    X,
                    W,
                    L,
                    P,
                    owned,
                    panel,
                    split,
                    fragment,
                    T,
                    H,
                    E,
                    SX0,
                    SX1,
                    SW0,
                    SW1,
                    BM,
                    TAIL,
                    BN,
                    BK,
                    SPLITS,
                    X_FIRST,
                )
                tl.debug_barrier()
                if COMPACT:
                    _publish_ranks(
                        L,
                        P,
                        B,
                        Keys,
                        Arrivals,
                        Y,
                        I,
                        owned,
                        fragment,
                        panel,
                        split,
                        T,
                        E,
                        K,
                        M,
                        BN,
                        BR,
                        FRAGMENTS,
                        PANELS,
                        SPLITS,
                        SCALE,
                        SCORING,
                        HAS_BIAS,
                        NORMALIZE,
                    )
                    last = False
                elif PANELS * SPLITS > 1:
                    ticket = tl.atomic_add(
                        Arrivals + fragment, 1, sem="acq_rel", scope="gpu"
                    )
                    last = ticket == PANELS * SPLITS - 1
                else:
                    last = True
            else:
                for panel in tl.range(PANELS, loop_unroll_factor=1):
                    _project_fragment(
                        X,
                        W,
                        L,
                        P,
                        owned,
                        panel,
                        0,
                        fragment,
                        T,
                        H,
                        E,
                        SX0,
                        SX1,
                        SW0,
                        SW1,
                        BM,
                        TAIL,
                        BN,
                        BK,
                        1,
                        X_FIRST,
                    )
                tl.debug_barrier()
                last = True
            if not COMPACT and last:
                for offset in tl.range(triton.cdiv(M, BR), loop_unroll_factor=1):
                    _finish_rows(
                        L,
                        P,
                        B,
                        Y,
                        I,
                        owned + offset * BR,
                        owned + M,
                        T,
                        E,
                        K,
                        BR,
                        SCORING,
                        HAS_BIAS,
                        GROUPS,
                        TOP_GROUPS,
                        NORMALIZE,
                        SCALE,
                        WIDTH,
                        SPLITS,
                    )
                if COOPERATIVE and PANELS * SPLITS > 1:
                    tl.atomic_xchg(Arrivals + fragment, 0, sem="relaxed", scope="gpu")


def _balanced_tiles(tokens, experts, processors, spec):
    """Assign 32- and 64-row blocks to fill a two-block-per-SM wave."""
    panels = triton.cdiv(experts, 128)
    tiles = 2 * processors // panels
    chunks = triton.cdiv(tokens, 32)
    if (
        spec.scoring == "softmax"
        and spec.logit_dtype == torch.bfloat16
        and spec.renormalize
        and spec.top_groups == spec.groups
        and 128 < experts <= 256
        and spec.top_k <= 16
        and tiles < chunks <= 2 * tiles
    ):
        return tiles
    return 0


def _dense_tile(tokens, hidden, experts, processors, spec):
    if (
        spec.scoring == "softmax"
        and spec.logit_dtype == torch.bfloat16
        and spec.renormalize
        and spec.top_groups == spec.groups
        and spec.top_k <= 8
        and experts in (128, 256)
        and hidden % 32 == 0
        and tokens > 64 * processors
    ):
        needed = triton.cdiv(tokens, processors)
        choices = ((64, 32, 0), (64, 32, 16), (128, 16, 0), (128, 64, 0))
        return next((parts for parts in choices if sum(parts) >= needed), choices[-1])
    return None


def _eight_way_tile(tokens, hidden, experts, processors, spec):
    if not (
        spec.scoring == "softmax"
        and spec.logit_dtype == torch.bfloat16
        and spec.renormalize
        and spec.top_groups == spec.groups
        and 5 <= spec.top_k <= 8
        and experts in (128, 256)
        and hidden % 512 == 0
        and tokens >= 64
    ):
        return None
    row64 = triton.cdiv(tokens, 64)
    spatial = row64 * 2
    if (
        experts == 256
        and hidden <= 2048
        and tokens >= 32 * processors
        and row64 <= processors
    ):
        return None
    if processors < spatial <= 3 * processors // 2:
        return 64, experts // 2, 1, 2 * processors
    panels = experts // 64
    if row64 * panels * 3 <= 2 * processors:
        return 64, 64, 3, row64 * panels * 3
    if row64 * panels * 2 <= 2 * processors:
        # Reuse the smaller tile when two split-K waves fill the device.
        return 64, 64, 2, row64 * panels * 2
    macro = triton.cdiv(tokens, 128) * 2
    for splits in (3, 2):
        if macro * splits <= processors and spatial <= processors:
            if experts == 128 and splits == 2:
                # Keep two 64-row CTAs per SM instead of one larger block.
                return 64, 64, splits, spatial * splits
            return 128, experts // 2, splits, macro * splits
    return None


def _expert_pair_tile(tokens, hidden, experts, processors, spec):
    if not (
        spec.scoring == "softmax"
        and spec.logit_dtype == torch.bfloat16
        and spec.renormalize
        and spec.top_groups == spec.groups
        and 9 <= spec.top_k <= 10
        and experts == 512
        and hidden % 512 == 0
        and tokens >= 320
        and processors >= 2
    ):
        return None
    if hidden == 4096 and tokens <= 2048:
        # The compact generic M128 projection wins the short E512 regime.
        return None
    # Dense layouts use two CTAs per row block, one for each expert half.
    # Balance short and long row blocks to stay near one device wave.
    short_tiles = triton.cdiv(tokens, 32)
    if short_tiles * 4 * 2 <= 3 * processors:
        return 32, 128, 2, 4, 64, short_tiles
    slots = processors // 2
    average = triton.cdiv(tokens, slots)
    if average <= 64:
        cols, splits, warps, bk = 128, 3, 4, 64
        row_tiles = triton.cdiv(tokens, 64)
        rows = 128 if row_tiles * 4 * splits > 2 * processors else 64
        tiles = triton.cdiv(tokens, rows)
    else:
        cols, splits, warps, bk = 256, 1, 8, 32
        if average <= 80:
            rows, tiles = 80, triton.cdiv(tokens, 80)
        elif average <= 96:
            rows, tiles = 96, slots
        elif average <= 112:
            rows, tiles = 128, slots
        elif average <= 160:
            rows, tiles = 160, triton.cdiv(tokens, 160)
        elif 256 < average <= 272:
            rows, tiles = 272, triton.cdiv(tokens, 272)
        else:
            rows, tiles = 320, triton.cdiv(tokens, 320)
    return rows, cols, splits, warps, bk, tiles


def _tile(tokens, hidden, experts, processors, spec):
    """Select a projection geometry from coverage, alignment and scoring cost."""
    bn = max(32, min(256, triton.next_power_of_2(experts)))
    repeat, bk, br = 1, 32, 8
    x_first = False
    grouped = spec.top_groups < spec.groups
    if (
        spec.scoring == "softmax"
        and spec.logit_dtype == torch.bfloat16
        and spec.renormalize
        and spec.top_groups == spec.groups
        and spec.top_k == 10
        and experts == 512
        and hidden == 4096
        and tokens <= 2048
    ):
        # Keep one launch while using the lower-register M128 projection for
        # the short E512 shapes where the pair route is under-filled.
        splits = 2 if tokens < 1500 else 1
        return 128, 0, 128, splits, 8, 1, 64, 32, True
    if grouped and experts <= 256:
        if tokens < processors * 24:
            bm, tail, bn, target = 64, 32, min(bn, 128), 2 * processors
        elif tokens < processors * 64:
            bm, tail, target = 128, 0, processors
        else:
            panels = triton.cdiv(experts, bn)
            useful = triton.cdiv(tokens * panels, processors)
            bm, tail = min(
                ((64, 32), (128, 0), (128, 32), (128, 64)),
                key=lambda pair: (sum(pair) < useful, abs(sum(pair) - useful)),
            )
            target = processors
        blocks = triton.cdiv(max(1, tokens), bm + tail) * triton.cdiv(experts, bn)
        splits = min(4, max(1, round(target / blocks)), triton.cdiv(hidden, 512))
        warps = 8 if bn * (bm + tail) >= 16384 else 4
        return bm, tail, bn, splits, warps, 1, 32, 8, False
    if (
        spec.scoring == "softmax"
        and spec.logit_dtype == torch.bfloat16
        and spec.renormalize
        and spec.top_groups == spec.groups
        and 5 <= spec.top_k <= 8
        and experts == 256
        and hidden % 512 == 0
        and hidden <= 2048
        and tokens >= 32 * processors
        and triton.cdiv(tokens, 64) <= processors
    ):
        # This tile fills the medium-token range without a second expert path.
        return 128, 0, 128, 1, 8, 1, 64, 32, True
    if _balanced_tiles(tokens, experts, processors, spec):
        return 64, 0, 128, 1, 4, 1, 64, 32, True
    if spec.scoring == "sqrtsoftplus" and experts <= 256:
        bm, tail, bn, bk, warps = 64, 0, min(128, bn), 64, 8
        panels = triton.cdiv(experts, bn)
        proj = triton.cdiv(max(1, tokens), bm) * panels
        splits = (
            3 if 3 * proj <= 2 * processors else 2 if proj <= 5 * processors // 2 else 1
        )
        br = 8 if splits == 3 else 16
        x_first = True
    elif tokens < processors * 32:
        bm, tail, bn, bk, warps = 64, 0, min(64 if experts <= 256 else 128, bn), 64, 4
        panels = triton.cdiv(experts, bn)
        splits = min(
            3,
            max(
                1, triton.cdiv(processors * 2, triton.cdiv(max(1, tokens), bm) * panels)
            ),
        )
        x_first = True
        if spec.scoring == "softmax":
            br = 32 if experts > 256 else 16
    else:
        panels = triton.cdiv(experts, bn)
        ideal = triton.cdiv(tokens * panels, processors)
        if grouped and ideal < 128:
            bm, tail = 128, 0
            splits = min(
                3, max(1, round(processors / (triton.cdiv(tokens, bm) * panels)))
            )
        else:
            if ideal > 224 and panels > 1:
                repeat = 2
                ideal = triton.cdiv(ideal, repeat)
            choices = ((64, 16), (64, 32), (64, 64), (128, 16), (128, 32), (128, 64))
            bm, tail = min(
                choices, key=lambda pair: (sum(pair) < ideal, abs(sum(pair) - ideal))
            )
            if repeat == 2:
                bm, tail = 128, min(
                    64,
                    triton.next_power_of_2(
                        max(16, tokens * panels // processors - 256)
                    ),
                )
            splits = 1 if panels > 1 or ideal >= 96 else 2
        warps = 8 if (bm + tail) * bn >= 16384 else 4
        if spec.scoring == "softmax":
            br = 64 if panels > 1 and repeat == 2 else 16 if panels == 1 else 32
    splits = min(splits, triton.cdiv(hidden, 512))
    return bm, tail, bn, splits, warps, repeat, bk, br, x_first


def _validate_x(x):
    if x.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16 or x.shape[1] == 0:
        raise ValueError(
            "Expected a rank-2 BF16 GPU activation with positive hidden size"
        )


@lru_cache(maxsize=1)
def _maca_module_launch():
    sdk = os.getenv("MACA_PATH")
    library = str(Path(sdk) / "lib" / "libmcruntime.so") if sdk else "libmcruntime.so"
    try:
        # Keep the GIL while submitting a previously prepared parameter array.
        launch = ctypes.PyDLL(library).mcModuleLaunchKernel
        launch.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        launch.restype = ctypes.c_int
        return launch
    except (OSError, AttributeError):
        return None


def _maca_launcher_abi(compiled):
    meta = compiled.metadata
    signature = getattr(compiled.src, "signature", {})
    types = [kind for kind in signature.values() if kind != "constexpr"]
    return (
        getattr(meta.target, "backend", None) == "maca"
        and meta.num_ctas == 1
        and meta.warp_size == 64
        and not meta.global_scratch_size
        and not meta.profile_scratch_size
        and not getattr(meta, "instrumentation_mode", "")
        and not getattr(meta, "debug_launch_hidden_arg", False)
        and not getattr(meta, "launch_cooperative_grid", False)
        and len(types) == 9
        and all(kind.startswith("*") for kind in types)
    )


@lru_cache(maxsize=1)
def _native_launcher():
    sdk = Path(os.environ.get("MACA_PATH", "/opt/maca"))
    source = Path(__file__).with_name("launcher.cpp")
    if not source.is_file() or not (sdk / "lib" / "libmcruntime.so").is_file():
        return None
    from torch.utils.cpp_extension import include_paths, library_paths

    name = "flaggems_megagate_launcher"
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    compiler = os.environ.get("CXX", "c++")
    identity = (str(sdk), torch.__version__, abi, suffix, compiler)
    key = hashlib.sha256(source.read_bytes() + repr(identity).encode()).hexdigest()
    cache = Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache"))
    folder = cache / ("megagate-launcher-" + key)
    target = folder / (name + suffix)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file():
                includes = (
                    sysconfig.get_path("include"),
                    *include_paths(),
                    sdk / "include",
                    sdk / "tools/cu-bridge/include",
                )
                libraries = (*library_paths(), sdk / "lib")
                with tempfile.TemporaryDirectory(dir=folder) as work:
                    output = Path(work) / target.name
                    subprocess.run(
                        [
                            compiler,
                            "-std=c++20",
                            "-shared",
                            "-fPIC",
                            "-O2",
                            "-DUSE_MACA",
                            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                            *(f"-I{directory}" for directory in includes),
                            str(source),
                            "-o",
                            str(output),
                            *(f"-L{directory}" for directory in libraries),
                            *(f"-Wl,-rpath,{directory}" for directory in libraries),
                            "-ltorch_python",
                            "-ltorch_cpu",
                            "-ltorch_cuda",
                            "-lc10",
                            "-lc10_cuda",
                            "-lmcruntime",
                        ],
                        check=True,
                        capture_output=True,
                    )
                    os.replace(output, target)
        module_spec = importlib.util.spec_from_file_location(name, target)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module
    except (OSError, subprocess.CalledProcessError, ImportError):
        return None


def _has_launch_hooks():
    runtime = triton.knobs.runtime
    enter = runtime.launch_enter_hook
    leave = runtime.launch_exit_hook
    # On MACA an empty HookChain is truthy. Its callbacks still need to run
    # through Triton's generated launcher whenever the chain has entries.
    return bool(getattr(enter, "calls", enter) or getattr(leave, "calls", leave))


def _prepared_launcher(compiled, grid):
    fallback = compiled[grid]
    meta = compiled.metadata
    launch = _maca_module_launch() if _maca_launcher_abi(compiled) else None
    if launch is None:
        return fallback

    # Match the MACA Triton launcher ABI, including its two null scratch
    # arguments. The generated Triton launcher remains available to profilers.
    word = ctypes.sizeof(ctypes.c_void_p)
    slots = (ctypes.c_void_p * 11)()
    params = (ctypes.c_void_p * 11)(
        *(ctypes.addressof(slots) + i * word for i in range(11))
    )
    handle = compiled.function
    threads = meta.num_warps * meta.warp_size
    shared = meta.shared
    parameter_lock = Lock()
    raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)

    def run(*args):
        if _has_launch_hooks():
            return fallback(*args)
        device = args[0].device
        stream = (
            raw_stream(device.index)
            if raw_stream is not None
            else torch.cuda.current_stream(device).cuda_stream
        )
        with parameter_lock:
            for index in range(9):
                slots[index] = args[index].data_ptr()
            status = launch(
                handle,
                grid[0],
                grid[1],
                grid[2],
                threads,
                1,
                1,
                shared,
                stream,
                params,
                None,
            )
        if status:
            raise RuntimeError(f"MetaX MegaGate launch failed with status {status}")

    return run


class MegaGateContext:
    """Scratch for one shape and one ordered stream.

    Prepare once before Eager inference, then reuse the context serially on
    the same ordered stream. Each call returns fresh output tensors.
    """

    def __init__(self, spec: GateSpec):
        self.spec = spec
        self._workspace = None
        self._compiled = {}
        self._native = {}

    def prepare(self, x: torch.Tensor, experts: int) -> None:
        _validate_x(x)
        self.spec.validate(experts)
        if self._workspace is not None:
            raise RuntimeError("A MegaGate context can be prepared only once")
        t, h = x.shape
        processors = torch.cuda.get_device_properties(x.device).multi_processor_count
        self._pair = _expert_pair_tile(t, h, experts, processors, self.spec)
        self._eight = _eight_way_tile(t, h, experts, processors, self.spec)
        self._dense = _dense_tile(t, h, experts, processors, self.spec)
        tile = _tile(t, h, experts, processors, self.spec)
        if self._pair and self._pair[:3] == (128, 128, 3):
            # Use compact routing with shorter row blocks when projection
            # fits within the selected number of device waves.
            pair_panels = experts // 128
            if (triton.cdiv(t, 80) + 1) * pair_panels * 2 <= 2 * processors:
                tile = (64, 16, 128, 2, 4, 1, 32, 16, True)
                self._pair = None
            elif triton.cdiv(t, 96) * pair_panels <= processors:
                tile = (64, 32, 128, 1, 8, 1, 64, 16, True)
                self._pair = None
        if self._dense:
            bm, tail, _ = self._dense
            tile = (bm, tail, experts, 1, 8, 1, 32, 32, False)
        _, _, bn, splits, _, repeat, _, br, _ = tile
        panels = triton.cdiv(experts, bn)
        width = panels * bn
        special = self._pair or self._eight
        capacity = max(splits, special[2]) if special else splits
        if max(t * width * capacity, t * self.spec.top_k, x.numel()) >= 2**31:
            raise ValueError("MegaGate workspace exceeds the 32-bit index range")
        logits = torch.empty((t, width), device=x.device, dtype=self.spec.logit_dtype)
        self._sqrt_persistent = (
            self.spec.scoring == "sqrtsoftplus"
            and self.spec.logit_dtype == torch.float32
            and self.spec.top_groups == self.spec.groups
            and experts == 256
            and h % 512 == 0
            and self.spec.top_k <= 8
            and triton.cdiv(t, 64) * 2 * splits <= processors
        )
        partial = torch.empty(
            (capacity, t, width) if capacity > 1 else (0,),
            device=x.device,
            dtype=torch.float32,
        )
        bm, tail = tile[:2]
        tiles = triton.cdiv(t, (bm + tail) * repeat) * repeat
        compact = (
            self.spec.top_groups == self.spec.groups
            and self.spec.scoring != "sqrtsoftplus"
            and panels > 1
            and triton.next_power_of_2(self.spec.top_k) <= min(bn, 16)
            and (
                self.spec.scoring != "softmax"
                or (self.spec.logit_dtype == torch.bfloat16 and self.spec.renormalize)
            )
        )
        persistent = (
            not compact and repeat == 1 and self.spec.scoring != "softmax" and t > 0
        )
        if compact:
            nk = triton.next_power_of_2(self.spec.top_k)
            dtype = torch.uint32 if self.spec.scoring == "softmax" else torch.uint64
            keys = torch.empty((t, panels, nk), device=x.device, dtype=dtype)
            if repeat == 2:
                total_rows = 2 * bm + tail
                size = (
                    triton.cdiv(t, total_rows)
                    * (panels + 1)
                    * triton.cdiv(total_rows, br)
                )
            else:
                size = (panels + 1) * max(
                    tiles * triton.cdiv(bm + tail, br), triton.cdiv(t, 32)
                )
        else:
            keys = logits
            size = tiles + 2 * processors + 1 if self._sqrt_persistent else tiles + 2
        arrivals = torch.zeros(size, device=x.device, dtype=torch.int32)
        if special:
            self._pair_arrivals = torch.zeros(2 * t, device=x.device, dtype=torch.int32)
            self._pair_keys = torch.empty(
                (t, 4 * 16), device=x.device, dtype=torch.uint32
            )
        self._workspace = (tile, logits, partial, arrivals, keys, compact, persistent)
        self._shape = (x.device, t, h, experts)
        self._processors = processors
        self._balanced = (
            _balanced_tiles(t, experts, processors, self.spec)
            if tile[:2] == (64, 0) and tile[2] == 128 and tile[3] == 1
            else 0
        )


def _empty_for_kernel(shape, *, device, dtype):
    if (
        torch.are_deterministic_algorithms_enabled()  # allow-torch-compute: reads global mode
        and torch.utils.deterministic.fill_uninitialized_memory
    ):
        # MegaGate initializes its outputs and writes scratch before reading it.
        # Allocate the storage directly to avoid a separate PyTorch fill kernel.
        storage = torch.UntypedStorage(math.prod(shape) * dtype.itemsize, device=device)
        return torch.empty(0, device=device, dtype=dtype).set_(storage, 0, shape)
    return torch.empty(shape, device=device, dtype=dtype)


def megagate(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor | None = None,
    *,
    spec: GateSpec,
    context: MegaGateContext | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project BF16 activations [tokens, hidden] against [experts, hidden].

    Return FP32 routing weights and expert IDs. FP32 correction bias is used
    for selection. Prepared runs reuse projection and split-K storage.
    """
    if (
        context is not None
        and context._native
        and (context.spec is spec or context.spec == spec)
    ):
        native = context._native.get(correction_bias is not None)
        if native is not None and not _has_launch_hooks():
            launch, plan = native
            result = launch(plan, x, gate_weight, correction_bias)
            if result is not None:
                return result
    _validate_x(x)
    if (
        gate_weight.ndim != 2
        or gate_weight.shape[1] != x.shape[1]
        or gate_weight.dtype != x.dtype
        or gate_weight.device != x.device
    ):
        raise ValueError(
            "Expected BF16 gate weights [experts, hidden] on the activation device"
        )
    t, h = x.shape
    e = gate_weight.shape[0]
    if context is None:
        spec.validate(e)
    elif (
        context.spec != spec
        or context._workspace is None
        or context._shape != (x.device, t, h, e)
    ):
        raise ValueError("MegaGate context must match the input shape, device and spec")
    if correction_bias is not None and (
        correction_bias.shape != (e,)
        or correction_bias.dtype != torch.float32
        or correction_bias.device != x.device
        or not correction_bias.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous FP32 correction bias [experts] on the activation device"
        )
    bias = correction_bias if correction_bias is not None else x
    key = (
        (x.stride(), gate_weight.stride(), correction_bias is not None)
        if context is not None and t
        else None
    )
    if key is not None:
        record = context._compiled.get(key)
        if (
            record is not None
            and (x.data_ptr() | gate_weight.data_ptr() | bias.data_ptr()) % 16 == 0
        ):
            launch, scratch, constants = record
            weights = _empty_for_kernel(
                (t, spec.top_k), device=x.device, dtype=torch.float32
            )
            ids = _empty_for_kernel(
                (t, spec.top_k), device=x.device, dtype=spec.index_dtype
            )
            if (weights.data_ptr() | ids.data_ptr()) % 16 == 0:
                launch(x, gate_weight, bias, *scratch, weights, ids, *constants)
                return weights, ids
    for tensor in (x, gate_weight):
        extent = (
            tensor.numel()
            if tensor.is_contiguous()
            else sum((s - 1) * d for s, d in zip(tensor.shape, tensor.stride()))
        )
        if extent >= 2**31:
            raise ValueError("MegaGate tensor offsets exceed the 32-bit index range")
    if context is None:
        processors = torch.cuda.get_device_properties(x.device).multi_processor_count
        _, _, bn, _, warps, _, _, _, _ = _tile(t, h, e, processors, spec)
        repeat, bk, br, x_first = 1, 32, 8, False
        bm, tail, splits = 32, 0, 1
        width = triton.cdiv(e, bn) * bn
        if t * width >= 2**31:
            raise ValueError("MegaGate workspace exceeds the 32-bit index range")
        logits = _empty_for_kernel((t, width), device=x.device, dtype=spec.logit_dtype)
        partial = logits
        arrivals = logits
        keys, compact, persistent = logits, False, False
    else:
        (
            (bm, tail, bn, splits, warps, repeat, bk, br, x_first),
            logits,
            partial,
            arrivals,
            keys,
            compact,
            persistent,
        ) = context._workspace
    weights = _empty_for_kernel((t, spec.top_k), device=x.device, dtype=torch.float32)
    ids = _empty_for_kernel((t, spec.top_k), device=x.device, dtype=spec.index_dtype)
    if t:
        grid = triton.cdiv(t, (bm + tail) * repeat)
        use_compact = compact and (correction_bias is None or spec.scoring != "softmax")
        balanced = context._balanced if use_compact and context is not None else 0
        dense_tail = -1
        if (
            context is not None
            and context._dense
            and correction_bias is None
            and x.is_contiguous()
            and gate_weight.is_contiguous()
        ):
            dense_tail = context._dense[-1]
            grid = triton.cdiv(t, bm + tail + dense_tail)
        if context is not None:
            if use_compact and repeat == 2:
                grid = triton.cdiv(t, 2 * bm + tail)
            if balanced:
                grid = balanced
            grid *= triton.cdiv(e, bn) * splits
        if persistent:
            processors = context._processors
            if spec.scoring == "sqrtsoftplus":
                # Claiming projection work before routing lets extra CTAs
                # take routing work as soon as an earlier CTA retires.
                waves = (
                    3
                    if e == 256
                    and t >= 32 * processors
                    and spec.logit_dtype == torch.float32
                    and spec.top_groups == spec.groups
                    and h % 512 == 0
                    and x.is_contiguous()
                    and gate_weight.is_contiguous()
                    else 2
                )
            else:
                waves = 2 if spec.top_groups < spec.groups or warps <= 4 else 1
            grid = waves * processors
        pair_rows = pair_tiles = 0
        if (
            context is not None
            and context._pair
            and correction_bias is None
            and x.is_contiguous()
            and gate_weight.is_contiguous()
            and x.data_ptr() % 16 == 0
            and gate_weight.data_ptr() % 16 == 0
        ):
            pair_rows, bn, splits, warps, bk, pair_tiles = context._pair
            grid = pair_tiles * (e // bn) * splits
            arrivals = context._pair_arrivals
            keys = context._pair_keys
        eight_grid = 0
        if (
            context is not None
            and context._eight
            and correction_bias is None
            and x.is_contiguous()
            and gate_weight.is_contiguous()
            and x.data_ptr() % 16 == 0
            and gate_weight.data_ptr() % 16 == 0
        ):
            bm, bn, splits, eight_grid = context._eight
            grid, warps = eight_grid, 4
            arrivals, keys = context._pair_arrivals, context._pair_keys
        sqrt_grid = 0
        if (
            context is not None
            and context._sqrt_persistent
            and x.is_contiguous()
            and gate_weight.is_contiguous()
        ):
            grid = sqrt_grid = min(
                2 * context._processors, triton.cdiv(t, bm) * 64 // br
            )
        sqrt_dual = False
        if (
            context is not None
            and persistent
            and spec.scoring == "sqrtsoftplus"
            and spec.logit_dtype == torch.float32
            and spec.top_groups == spec.groups
            and e == 256
            and spec.top_k <= 8
            and t >= 160
            and h % 512 == 0
            and x.is_contiguous()
            and gate_weight.is_contiguous()
        ):
            rows_per_sm = triton.cdiv(t, context._processors)
            if 112 < rows_per_sm <= 160:
                sqrt_dual = True
                bm, tail, warps = 128, 32 if rows_per_sm > 128 else 0, 8
                x_first = False
                grid = triton.cdiv(t, bm + tail)
        projection_stages = (
            4
            if persistent
            and not sqrt_grid
            and spec.scoring == "sqrtsoftplus"
            and e == 256
            and bm == 64
            and bn == 128
            and splits == 1
            and x_first
            and not tail
            and h % 512 == 0
            and x.is_contiguous()
            and gate_weight.is_contiguous()
            else 2
        )
        # Claim both expert panels of a row tile close together so the
        # full projection can reuse its activation loads from cache.
        tile_major = (
            persistent
            and spec.scoring == "sqrtsoftplus"
            and (projection_stages == 4 or triton.cdiv(t, bm + tail) <= grid // 2)
        )
        row_major_store = (
            projection_stages == 4 and triton.cdiv(t, bm) * 2 <= 4 * context._processors
        )
        poll_with_load = projection_stages == 4 and not row_major_store
        args = (
            x,
            gate_weight,
            bias,
            logits,
            partial,
            arrivals,
            keys,
            weights,
            ids,
            t,
            h,
            e,
            spec.top_k,
            *x.stride(),
            *gate_weight.stride(),
            bm,
            tail,
            bn,
            bk,
            br,
            splits,
            spec.scoring,
            correction_bias is not None,
            spec.groups,
            spec.top_groups,
            spec.renormalize,
            spec.scale,
            context is not None,
            use_compact,
            persistent,
            x_first,
            repeat,
            balanced,
            dense_tail,
            sqrt_dual,
            sqrt_grid,
            tile_major,
            projection_stages,
            row_major_store,
            poll_with_load,
            pair_rows,
            pair_tiles,
            eight_grid,
        )
        launch_grid = (grid, 1, 1)
        # The compiled launcher can be reused across equally aligned tensor
        # bindings without repeating Triton's constexpr binding on each call.
        aligned = context is not None and all(
            tensor.data_ptr() % 16 == 0
            for tensor in (x, gate_weight, args[2], weights, ids)
        )
        compiled = _megagate[launch_grid](
            *args,
            num_warps=warps,
            num_stages=projection_stages,
            pipeline=(
                "cpasync"
                if (eight_grid and splits > 1)
                or (pair_rows and bn == 128 and splits == 3)
                else "basic"
            ),
            pipeline_load_num=(1 if spec.scoring == "sqrtsoftplus" and x_first else -1),
        )
        if aligned:
            context._compiled[key] = (
                _prepared_launcher(compiled, launch_grid),
                args[3:7],
                args[9:],
            )
            if (
                x.is_contiguous()
                and gate_weight.is_contiguous()
                and _maca_launcher_abi(compiled)
            ):
                native = _native_launcher()
                if native is not None:
                    metadata = compiled.metadata
                    plan = native.prepare(
                        compiled.function,
                        grid,
                        metadata.num_warps * metadata.warp_size,
                        metadata.shared,
                        tuple(tensor.data_ptr() for tensor in args[3:7]),
                        t,
                        h,
                        e,
                        spec.top_k,
                        x.device.index,
                        correction_bias is not None,
                        spec.index_dtype == torch.int64,
                    )
                    context._native[correction_bias is not None] = (native.launch, plan)
    return weights, ids
