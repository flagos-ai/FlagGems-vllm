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
from collections import OrderedDict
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
def _ordered_bits(score):
    # Canonicalize signed zero before comparing monotonic FP32 keys.
    bits = tl.where(score == 0.0, 0.0, score).to(tl.uint32, bitcast=True)
    return tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)


@triton.jit
def _rank_key(score, ids, COMPACT: tl.constexpr, ID_BITS: tl.constexpr = 16):
    # Sort by descending score, then ascending ID.
    ordered = _ordered_bits(score)
    if COMPACT:
        return ((ordered >> 16) << ID_BITS) | ((1 << ID_BITS) - 1 - ids.to(tl.uint32))
    else:
        return (ordered.to(tl.uint64) << 16) | (65535 - ids.to(tl.uint64))


@triton.jit
def _bf16_from_key(keys, ID_BITS: tl.constexpr):
    code = keys >> ID_BITS
    bits = tl.where((code & 32768) != 0, code ^ 32768, (~code) & 65535)
    return (bits << 16).to(tl.float32, bitcast=True)


@triton.jit
def _store_softmax(
    selected,
    rows,
    Y,
    Ids,
    T: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    ID_BITS: tl.constexpr,
):
    slots = tl.arange(0, selected.shape[1])
    logits = _bf16_from_key(selected, ID_BITS)
    if K < selected.shape[1]:
        logits = tl.where(slots[None, :] < K, logits, -float("inf"))
    exp = tl.exp(logits - tl.max(logits, 1)[:, None])
    weights = exp / tl.sum(exp, 1)[:, None]
    valid = (rows[:, None] < T) & (slots[None, :] < K)
    _store_routes(
        Y, Ids, rows, _expert_ids(selected, ID_BITS), weights, valid, K, False, SCALE
    )


@triton.jit
def _expert_ids(keys, ID_BITS: tl.constexpr = 16):
    mask: tl.constexpr = (1 << ID_BITS) - 1
    return (mask - (keys & mask)).to(tl.int32)


@triton.jit
def _scores(logits, SCORING: tl.constexpr, maximum=None, denominator=None):
    if SCORING == "softmax" and maximum is not None:
        return tl.exp(logits - maximum[:, None]) / denominator[:, None]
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
    WIDTH: tl.constexpr,
    ROUTING: tl.constexpr,
    MAXIMUM,
    DENOMINATOR,
):
    SCORING, BIAS, GROUPS, TOP_GROUPS, _, _, _ = ROUTING
    BR: tl.constexpr = rows.shape[0]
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
def _bitonic(values, LOG_WIDTH: tl.constexpr, SORT: tl.constexpr = False):
    # A full sort builds alternating runs of length 2, 4, ... . Merging
    # two ordered runs only needs the last pass of the same network.
    # The bit at level chooses the direction of each run.
    for level in tl.static_range(1 if SORT else LOG_WIDTH, LOG_WIDTH + 1):
        for bit in tl.static_range(level - 1, -1, -1):
            merged = ()
            for lane in tl.static_range(1 << LOG_WIDTH):
                left = values[lane & ~(1 << bit)]
                right = values[lane | (1 << bit)]
                if ((lane >> bit) ^ (lane >> level)) & 1:
                    merged += (tl.minimum(left, right),)
                else:
                    merged += (tl.maximum(left, right),)
            values = merged
    return values


@triton.jit
def _merge_leaders(a, b, LOG_WIDTH: tl.constexpr):
    # Keep the two outer runs and the larger key of each mirrored overlap.
    prefix: tl.constexpr = (1 << LOG_WIDTH) - len(a)
    run = ()
    for i in tl.static_range(1 << LOG_WIDTH):
        if i < prefix:
            run += (a[i],)
        elif i < len(a):
            run += (tl.maximum(a[i], b[(1 << LOG_WIDTH) - 1 - i]),)
        else:
            run += (b[(1 << LOG_WIDTH) - 1 - i],)
    ordered = _bitonic(run, LOG_WIDTH)
    result = ()
    for i in tl.static_range(10 if LOG_WIDTH == 4 else 8):
        result += (ordered[i],)
    return result


@triton.jit
def _merge8(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7):
    return _merge_leaders(
        (a0, a1, a2, a3, a4, a5, a6, a7), (b0, b1, b2, b3, b4, b5, b6, b7), 3
    )


@triton.jit
def _merge10(
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9
):
    return _merge_leaders(
        (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9),
        (b0, b1, b2, b3, b4, b5, b6, b7, b8, b9),
        4,
    )


@triton.jit
def _leaders(keys, WIDE: tl.constexpr = False):
    # Split out low expert bits in increasing order, keeping the same
    # interleaving for both the eight- and ten-candidate reductions.
    parts = (keys,)
    for depth in tl.static_range(4 if WIDE else 3):
        low = ()
        high = ()
        for lane in tl.static_range(1 << depth):
            a, b = tl.split(
                tl.reshape(
                    parts[lane], (keys.shape[0], keys.shape[1] >> (depth + 1), 2)
                )
            )
            low += (a,)
            high += (b,)
        parts = low + high
    if WIDE:
        local = _merge_leaders(_bitonic(low, 3, True), _bitonic(high, 3, True), 4)
        return tl.reduce(local, 1, _merge10)
    else:
        return tl.reduce(_bitonic(parts, 3, True), 1, _merge8)


@triton.jit
def _top8(keys):
    return _pack_winners(_leaders(keys), keys.shape[0], 8, 8)


@triton.jit
def _pack_winners(values, ROWS: tl.constexpr, COUNT: tl.constexpr, WIDTH: tl.constexpr):
    slots = tl.arange(0, WIDTH)
    result = tl.zeros((ROWS, WIDTH), tl.uint32)
    for i in tl.static_range(COUNT):
        result = tl.where(slots[None, :] == i, values[i][:, None], result)
    return result


@triton.jit
def _small_topk(keys, K: tl.constexpr, BR: tl.constexpr, leaders=None):
    # Extend an ordered prefix, or select all K by repeated maxima.
    NK: tl.constexpr = triton.next_power_of_2(K)
    slots = tl.arange(0, NK)
    if leaders is None:
        out = tl.full((BR, NK), 0, keys.dtype)
    else:
        out = _pack_winners(leaders, BR, 8, NK)
        keys = tl.where(keys >= leaders[7][:, None], 0, keys)
    for i in tl.static_range(0 if leaders is None else 8, K):
        best = tl.max(keys, 1)
        out = tl.where(slots[None, :] == i, best[:, None], out)
        keys = tl.where(keys == best[:, None], 0, keys)
    return out


@triton.jit
def _compact_topk(keys, K: tl.constexpr):
    if K <= 8:
        return _top8(keys)
    else:
        return _small_topk(keys, K, keys.shape[0], _leaders(keys))


@triton.jit
def _select_keys(
    keys, K: tl.constexpr, BR: tl.constexpr, NE: tl.constexpr, COMPACT: tl.constexpr
):
    if COMPACT and 5 <= K and K <= 12 and NE >= 64:
        return _compact_topk(keys, K)
    elif not COMPACT and K <= 8:
        return _small_topk(keys, K, BR)
    else:
        return tl.topk(keys, triton.next_power_of_2(K))


@triton.jit
def _store_routes(
    Y,
    Ids,
    rows,
    ids,
    weights,
    valid,
    K: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
):
    slots = tl.arange(0, ids.shape[1])
    if NORMALIZE:
        total = tl.sum(tl.where(valid, weights, 0.0), 1)
        weights = weights / tl.where(total[:, None] > 0.0, total[:, None], 1.0)
    out = rows[:, None] * K + slots[None, :]
    tl.store(Y + out, weights * SCALE, valid)
    tl.store(Ids + out, ids, valid)


@triton.jit
def _load_projection(L, P, off, mask, STRIDE: tl.constexpr, SPLITS: tl.constexpr):
    if SPLITS == 1:
        return tl.load(L + off, mask, 0.0)
    else:
        acc = tl.load(P + off, mask, 0.0)
        for part in tl.static_range(1, SPLITS):
            acc += tl.load(P + part * STRIDE + off, mask, 0.0)
        return acc


@triton.jit
def _publish_keys(lists, flag, panel, winners, valid, PANELS: tl.constexpr):
    # Publish each CTA's candidates before electing the last panel. Only
    # non-power-of-two counts need an explicit reset by the consumer.
    width: tl.constexpr = winners.shape[1]
    slots = tl.arange(0, width)
    tl.store(lists + panel * width + slots[None, :], winners, valid[:, None])
    tl.debug_barrier()
    return _last_arrival(flag, PANELS)


@triton.jit
def _last_arrival(flag, COUNT: tl.constexpr, split=None):
    # Three K splits take four tickets. Other non-power-of-two groups
    # require an explicit reset by the consumer after reading all panels.
    if COUNT == 3 and split is not None:
        delta = 1 + (split == 2).to(tl.int32)
        before = tl.atomic_add(flag, delta, sem="acq_rel", scope="gpu")
        return (before & 3) + delta == 4
    else:
        before = tl.atomic_add(flag, 1, sem="acq_rel", scope="gpu")
        if COUNT & (COUNT - 1) == 0:
            return (before & (COUNT - 1)) == COUNT - 1
        else:
            return before == COUNT - 1


@triton.jit
def _load_operand(
    ptr,
    idx,
    h,
    S0: tl.constexpr,
    S1: tl.constexpr,
    LIMIT: tl.constexpr,
    END: tl.constexpr,
    TRANSPOSE: tl.constexpr,
):
    outer = idx[None, :] if TRANSPOSE else idx[:, None]
    inner = h[:, None] if TRANSPOSE else h[None, :]
    mask = ((outer < LIMIT) if LIMIT else True) & ((inner < END) if END else True)
    return tl.load(ptr + outer * S0 + inner * S1, mask, 0.0)


@triton.jit
def _project(
    projection,
    owned,
    panel,
    split,
    tile,
    LAYOUT: tl.constexpr,
    BM: tl.constexpr,
    TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
    STAGES: tl.constexpr = 2,
    ROW_MAJOR: tl.constexpr = False,
    OWN_ROWS: tl.constexpr = False,
    STRIPE: tl.constexpr = False,
    EXTRA: tl.constexpr = 0,
    DIRECT: tl.constexpr = False,
    DUAL: tl.constexpr = False,
    twist=None,
):
    # The K loop shares one weight tile across all row fragments. The dual
    # layout also reuses those activations for a second expert panel.
    X, W, L, P = projection
    T, H, E, SX0, SX1, SW0, SW1 = LAYOUT
    BN, BK, SPLITS, X_FIRST = BLOCK
    FRAGMENTS: tl.constexpr = (BM, TAIL, EXTRA)
    TRANSPOSE_W: tl.constexpr = OWN_ROWS and SPLITS > 1 and not STRIPE
    PREFETCH_X: tl.constexpr = twist is None or (DUAL and TAIL > 0)
    # Contiguous fragmented tiles supply their own K permutation.
    if twist is None:
        twist = 0
        if H % (8 * BK) == 0:
            if STRIPE or (SPLITS == 1 and (X_FIRST or E <= 256)):
                twist = tile % 8
            elif X_FIRST and SPLITS > 1 and (not OWN_ROWS or E == 512):
                twist = (tile // 8) % 8
    ex = panel * BN + tl.arange(0, BN)
    WIDTH: tl.constexpr = triton.cdiv(E, BN) * BN
    M: tl.constexpr = BM + TAIL + EXTRA
    # Shift the last full tile into range and mask its overlapping stores.
    first = owned if OWN_ROWS or DIRECT else tl.minimum(owned, max(0, T - M))
    ROW_LIMIT: tl.constexpr = T if T < M or OWN_ROWS or DIRECT else 0
    COL_LIMIT: tl.constexpr = E if E % BN else 0
    END: tl.constexpr = H if TRANSPOSE_W or H % (BK * SPLITS) else 0
    BLOCKS: tl.constexpr = triton.cdiv(triton.cdiv(H, BK), SPLITS)
    rows = (first + tl.arange(0, BM),)
    if TAIL:
        rows += (first + BM + tl.arange(0, TAIL),)
    if EXTRA:
        rows += (first + BM + TAIL + tl.arange(0, EXTRA),)
    acc = ()
    for i in tl.static_range(len(rows) * (2 if DUAL else 1)):
        acc += (
            tl.zeros(
                (
                    (FRAGMENTS[i % len(rows)], BN)
                    if X_FIRST
                    else (BN, FRAGMENTS[i % len(rows)])
                ),
                tl.float32,
            ),
        )
    rk = tl.arange(0, BK)
    for k in tl.range(BLOCKS, num_stages=STAGES):
        h = ((split * BLOCKS + k) ^ twist) * BK + rk
        if PREFETCH_X:
            x0 = _load_operand(X, rows[0], h, SX0, SX1, ROW_LIMIT, END, not X_FIRST)
        # Contiguous K loads before transpose avoid extra panel scratch.
        w = _load_operand(
            W, ex, h, SW0, SW1, COL_LIMIT, END, X_FIRST and not TRANSPOSE_W
        )
        if TRANSPOSE_W:
            w = tl.trans(w)
        if not PREFETCH_X:
            x0 = _load_operand(X, rows[0], h, SX0, SX1, ROW_LIMIT, END, not X_FIRST)
        xs = (x0,)
        for i in tl.static_range(1, len(rows)):
            xs += (_load_operand(X, rows[i], h, SX0, SX1, ROW_LIMIT, END, not X_FIRST),)
        updated = ()
        for half in tl.static_range(2 if DUAL else 1):
            if half:
                w = _load_operand(W, ex + BN, h, SW0, SW1, 0, 0, False)
            for i in tl.static_range(len(rows)):
                prev = acc[half * len(rows) + i]
                lhs, rhs = (xs[i], w) if X_FIRST else (w, xs[i])
                if BLOCKS * BK > 4096:
                    # Long MMA chains can cross a BF16 rounding midpoint on C550.
                    # Keep the FP32 sum outside the dot. A plain add can be
                    # folded back into the MMA accumulator by the compiler.
                    value = tl.fma(tl.dot(lhs, rhs), 1.0, prev)
                else:
                    value = tl.dot(lhs, rhs, prev)
                updated += (value,)
        acc = updated
    if DIRECT:
        return acc[0], acc[1]
    else:
        target = P + split * T * WIDTH if SPLITS > 1 else L
        for i in tl.static_range(len(acc)):
            r = rows[i % len(rows)]
            if OWN_ROWS or ROW_MAJOR:
                tl.static_assert(X_FIRST)
                mask = r[:, None] < T
                if not OWN_ROWS:
                    mask = mask & (r[:, None] >= owned) & (ex[None, :] < E)
                tl.store(target + r[:, None] * WIDTH + ex[None, :], acc[i], mask)
            else:
                dest = target + r[None, :] * WIDTH + ex[:, None] + (i // len(rows)) * BN
                valid = (r[None, :] >= owned) & (r[None, :] < T)
                if E % BN:
                    valid = valid & (ex[:, None] < E)
                tl.store(dest, tl.trans(acc[i]) if X_FIRST else acc[i], valid)


@triton.jit(noinline=True)
def _finish_rows(
    L,
    P,
    B,
    Y,
    Ids,
    start,
    stop,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    ROUTING: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
):
    SCORING, BIAS, GROUPS, TOP_GROUPS, NORMALIZE, SCALE, _ = ROUTING
    NE: tl.constexpr = triton.next_power_of_2(E)
    NK: tl.constexpr = triton.next_power_of_2(K)
    rows = start + tl.arange(0, BR)
    rows = tl.where(rows < stop, rows, T)
    ex = tl.arange(0, NE)
    off = rows[:, None] * WIDTH + ex[None, :]
    mask = (rows[:, None] < T) & (ex[None, :] < E)
    if SPLITS > 1:
        _panel_logits(L, P, off, mask, T * WIDTH, SPLITS)
        tl.debug_barrier()
    SELECTED_SOFTMAX: tl.constexpr = (
        SCORING == "softmax" and NORMALIZE and not BIAS and TOP_GROUPS == GROUPS
    )
    COMPACT: tl.constexpr = SELECTED_SOFTMAX and L.dtype.element_ty == tl.bfloat16
    if SCORING == "softmax" and not SELECTED_SOFTMAX:
        logits = tl.load(L + off, mask, -float("inf")).to(tl.float32)
        maximum = tl.max(logits, 1)
        denominator = tl.sum(tl.exp(logits - maximum[:, None]), 1)
    else:
        maximum, denominator = None, None
    if TOP_GROUPS < GROUPS:
        selected = _grouped_topk(
            L, B, rows, T, E, K, WIDTH, ROUTING, maximum, denominator
        )
    else:
        if SCORING != "softmax" or SELECTED_SOFTMAX:
            logits = tl.load(L + off, mask, 0.0).to(tl.float32)
        keys = _ranking(logits, B, ex, E, SCORING, BIAS, COMPACT, maximum, denominator)
        if COMPACT or (SCORING == "sqrtsoftplus" and K <= 8 and NE <= 512):
            selected = _select_keys(keys, K, BR, NE, COMPACT)
        elif NE > 64 and NK <= 16:
            local = tl.topk(tl.reshape(keys, (BR * (NE // 64), 64)), NK)
            selected = tl.topk(tl.reshape(local, (BR, (NE // 64) * NK)), NK)
        else:
            selected = tl.topk(keys, NK)
    dims: tl.constexpr = (E, WIDTH, K)
    outputs = (L, Y, Ids)
    _selected_routes(
        outputs, rows, rows < T, selected, dims, ROUTING, maximum, denominator
    )


@triton.jit
def _ranking(
    logits,
    B,
    ex,
    E: tl.constexpr,
    SCORING: tl.constexpr,
    BIAS: tl.constexpr,
    COMPACT: tl.constexpr,
    maximum=None,
    denominator=None,
):
    rank = _scores(logits.to(tl.float32), SCORING, maximum, denominator)
    if BIAS:
        rank += tl.load(B + ex, ex < E, 0.0)[None, :]
    return tl.where(ex[None, :] < E, _rank_key(rank, ex[None, :], COMPACT), 0)


@triton.jit
def _selected_routes(
    outputs,
    rows,
    valid,
    selected,
    DIMS: tl.constexpr,
    ROUTING: tl.constexpr,
    maximum=None,
    denominator=None,
):
    L, Y, Ids = outputs
    E, WIDTH, K = DIMS
    SCORING, _, _, _, NORMALIZE, SCALE, _ = ROUTING
    SELECTED_SOFTMAX: tl.constexpr = SCORING == "softmax" and maximum is None
    COMPACT: tl.constexpr = SELECTED_SOFTMAX and L.dtype.element_ty == tl.bfloat16
    slots = tl.arange(0, selected.shape[1])
    mask = valid[:, None] & (slots[None, :] < K)
    ids = tl.minimum(_expert_ids(selected), E - 1)
    if COMPACT:
        values = _bf16_from_key(selected, 16)
    else:
        logits = tl.load(L + rows[:, None] * WIDTH + ids, mask, 0.0).to(tl.float32)
        values = _scores(logits, SCORING, maximum, denominator)
    if SELECTED_SOFTMAX:
        values = tl.where(slots[None, :] < K, values, -float("inf"))
        values = tl.exp(values - tl.max(values, 1)[:, None])
    _store_routes(Y, Ids, rows, ids, values, mask, K, NORMALIZE, SCALE)


@triton.jit
def _panel_logits(L, P, off, mask, STRIDE: tl.constexpr, SPLITS: tl.constexpr):
    # Round once, after summing the complete K dimension in split order.
    logits = _load_projection(L, P, off, mask, STRIDE, SPLITS).to(L.dtype.element_ty)
    if SPLITS > 1:
        tl.store(L + off, logits, mask)
    return logits


@triton.jit(noinline=True)
def _publish_ranks(
    L,
    P,
    B,
    Keys,
    Arrivals,
    Y,
    Ids,
    owned,
    tile,
    panel,
    split,
    SHAPE: tl.constexpr,
    ROUTING: tl.constexpr,
):
    # Keep the generic consumer out of line to bound projection register usage.
    buffers = (L, P, B, Keys, Arrivals, Y, Ids)
    _route_panels(buffers, owned, tile, panel, split, SHAPE, ROUTING, False)


@triton.jit
def _route_panels(
    buffers,
    owned,
    tile,
    panel,
    split,
    SHAPE: tl.constexpr,
    ROUTING: tl.constexpr,
    CONTIGUOUS: tl.constexpr,
):
    L, P, B, Keys, Arrivals, Y, Ids = buffers
    results = (Keys, Y, Ids)
    T, E, K, BM, BN, BR, SPLITS = SHAPE
    SCORING, HAS_BIAS, _, _, _, SCALE, _ = ROUTING
    PANELS: tl.constexpr = triton.cdiv(E, BN)
    TILES: tl.constexpr = triton.cdiv(T, BM)
    NK: tl.constexpr = triton.next_power_of_2(K)
    WIDTH: tl.constexpr = PANELS * BN
    CHUNKS: tl.constexpr = triton.cdiv(BM, BR)
    COMPACT: tl.constexpr = SCORING == "softmax" and L.dtype.element_ty == tl.bfloat16
    ex = panel * BN + tl.arange(0, BN)
    # Offset the starting chunk so competing producers share the merge work.
    if CONTIGUOUS:
        lead = split if SPLITS > 1 else panel
    else:
        lead = split + panel * (CHUNKS // 2)
    for step in tl.range(
        CHUNKS, loop_unroll_factor=1, num_stages=1 if CONTIGUOUS else None
    ):
        chunk = (step + lead) % CHUNKS
        if SPLITS > 1:
            split_flag = Arrivals + (tile * PANELS + panel) * CHUNKS + chunk
            available = _last_arrival(split_flag, SPLITS, split)
        else:
            available = True
        if available:
            if CONTIGUOUS:
                stripe = owned // BR + chunk
                rows = stripe * BR + tl.arange(0, BR)
                valid = rows < T
                mask = valid[:, None]
                flag = Arrivals + T + stripe
            else:
                lane = chunk * BR + tl.arange(0, BR)
                rows = owned + lane
                valid = (rows < T) & (lane < BM)
                mask = valid[:, None] & (ex[None, :] < E)
                flag = Arrivals + (TILES * PANELS + tile) * CHUNKS + chunk
            off = rows[:, None] * WIDTH + ex[None, :]
            rounded = _panel_logits(L, P, off, mask, T * WIDTH, SPLITS)
            if CONTIGUOUS:
                spec: tl.constexpr = (T, E, K, SCALE, 0)
                _publish_softmax(
                    rounded, flag, results, stripe * BR, panel, spec, SPLITS == 3
                )
            else:
                keys = _ranking(rounded, B, ex, E, SCORING, HAS_BIAS, COMPACT)
                local = _select_keys(keys, K, BR, BN, COMPACT)
                lists = Keys + rows[:, None] * (PANELS * NK)
                if _publish_keys(lists, flag, panel, local, valid, PANELS):
                    if PANELS == 2:
                        slots = tl.arange(0, NK)
                        out_mask = valid[:, None] & (slots[None, :] < K)
                        left = tl.load(lists + slots[None, :], out_mask, 0)
                        right = tl.load(
                            lists + NK + K - 1 - slots[None, :], out_mask, 0
                        )
                        selected = tl.sort(tl.maximum(left, right), descending=True)
                    else:
                        choice = tl.arange(0, triton.next_power_of_2(PANELS * NK))
                        published = tl.load(
                            lists + choice[None, :],
                            valid[:, None] & (choice[None, :] < PANELS * NK),
                            0,
                        )
                        selected = tl.topk(published, NK)
                    dims: tl.constexpr = (E, WIDTH, K)
                    _selected_routes((L, Y, Ids), rows, valid, selected, dims, ROUTING)
                    if PANELS & (PANELS - 1) != 0:
                        tl.atomic_xchg(flag, 0, sem="relaxed", scope="gpu")


@triton.jit
def _sqrt_routes(
    L,
    P,
    B,
    Y,
    Ids,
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
    ROUND_BF16: tl.constexpr,
):
    # Route directly from the projection shards without a logits round trip.
    ex = tl.arange(0, triton.next_power_of_2(E))
    offsets = rows[:, None] * WIDTH + ex[None, :]
    mask = active[:, None] & (ex[None, :] < E)
    logits = _load_projection(L, P, offsets, mask, T * WIDTH, SPLITS)
    if ROUND_BF16:
        logits = logits.to(tl.bfloat16).to(tl.float32)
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
        order = tl.where(rank == rank, _ordered_bits(rank), 0xFFFFFFFF)
        maximum = tl.max(order, 1)
        origin = maximum - tl.minimum(maximum, WINDOW)
        shifted = tl.maximum(order, origin[:, None]) - origin[:, None]
        packed = (shifted << ID_BITS) | (E - 1 - ex[None, :]).to(tl.uint32)
        winners = _top8(packed)
        chosen = _expert_ids(winners, ID_BITS)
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
    u = _load_projection(L, P, selected, valid, T * WIDTH, SPLITS)
    if ROUND_BF16:
        u = u.to(tl.bfloat16).to(tl.float32)
    weights = _scores(u, "sqrtsoftplus")
    _store_routes(Y, Ids, rows, chosen, weights, valid, K, NORMALIZE, SCALE)


@triton.jit
def _full_rows(
    X,
    W,
    output,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    TAIL: tl.constexpr,
    EXTRA: tl.constexpr,
    DUAL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    L, _, _, Y, Ids = output
    M: tl.constexpr = BM + TAIL + EXTRA
    pid = tl.program_id(0)
    start = pid * M
    dims: tl.constexpr = (T, H, E)
    _project_blocks(
        X, W, L, start, 0, dims, BM, TAIL, EXTRA, pid % 8 if DUAL else 0, DUAL=DUAL
    )
    tl.debug_barrier()
    # Dual projections always have full 32-row chunks. Dense projections
    # can append a final 16-row fragment to cover a single device wave.
    for chunk in tl.range(
        M // 32, num_stages=1 if DUAL else None, loop_unroll_factor=1
    ):
        rows = start + chunk * 32 + tl.arange(0, 32)
        if DUAL:
            valid = (rows < T) & (rows < start + M)
            options: tl.constexpr = (
                T,
                E,
                E,
                K,
                32,
                1,
                HAS_BIAS,
                NORMALIZE,
                SCALE,
                ROUND_BF16,
            )
            _sqrt_routes(*output, rows, valid, *options.value)
        else:
            _softmax_dense_routes(L, Y, Ids, rows, T, E, K, 32, SCALE)
    if M % 32:
        _softmax_dense_routes(
            L, Y, Ids, start + M - 16 + tl.arange(0, 16), T, E, K, 16, SCALE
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
            dims: tl.constexpr = (T, H, 256, 128, SPLITS)
            _project_panel((X, W, L, P), tile * 64, tile, panel, split, dims, 64, True)
            tl.atomic_add(Ready + tile, 1, sem="acq_rel", scope="gpu")


@triton.jit
def _project_and_route(
    projection,
    output,
    Arrivals,
    LAYOUT: tl.constexpr,
    TILES_CFG: tl.constexpr,
    ROUTING: tl.constexpr,
    POLICY: tl.constexpr,
):
    T, H, E, _, _, _, _ = LAYOUT
    K, BM, TAIL, BN, BK, BR, SPLITS = TILES_CFG
    SCORING, HAS_BIAS, GROUPS, TOP_GROUPS, NORMALIZE, SCALE, ROUND_BF16 = ROUTING
    X_FIRST, TILE_MAJOR, STAGES, ROW_MAJOR_STORE, POLL_WITH_LOAD, STRIPES = POLICY
    PANELS: tl.constexpr = triton.cdiv(E, BN)
    WIDTH: tl.constexpr = PANELS * BN
    M: tl.constexpr = BM + TAIL
    TILES: tl.constexpr = triton.cdiv(T, M)
    CHUNKS: tl.constexpr = triton.cdiv(M, BR)
    PRODUCERS: tl.constexpr = PANELS * SPLITS
    pid = tl.program_id(0)
    block: tl.constexpr = (BN, BK, SPLITS, X_FIRST)
    if STRIPES:
        claims = Arrivals + TILES
        finished = claims + STRIPES
        stripe = projection + (Arrivals, claims)
        _sqrt_project_stripe(*stripe, pid, T, H, SPLITS, STRIPES)
    else:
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
            _project(
                projection,
                tile * M,
                sub // SPLITS,
                sub % SPLITS,
                tile,
                LAYOUT,
                BM,
                TAIL,
                block,
                STAGES,
                ROW_MAJOR_STORE,
            )
            tl.debug_barrier()
            tl.atomic_add(Arrivals + tile, 1, sem="acq_rel", scope="gpu")
            task = tl.atomic_add(next_projection, 1, sem="relaxed", scope="gpu")
    for route in tl.range(
        pid,
        TILES * CHUNKS,
        STRIPES if STRIPES else tl.num_programs(0),
        loop_unroll_factor=1,
    ):
        tile = route // CHUNKS
        flag = Arrivals + tile
        if STRIPES:
            # Waiters can claim any producer that has not started yet.
            ready = tl.atomic_add(flag, 0, sem="acquire", scope="gpu")
            if ready < PRODUCERS:
                for part in tl.range(PRODUCERS, loop_unroll_factor=1, num_stages=1):
                    owner = (tile * PRODUCERS + part) % STRIPES
                    _sqrt_project_stripe(*stripe, owner, T, H, SPLITS, STRIPES)
                while tl.atomic_add(flag, 0, sem="acquire", scope="gpu") < PRODUCERS:
                    pass
        elif POLL_WITH_LOAD:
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
            rows = (route * BR if STRIPES else start) + tl.arange(0, BR)
            active = rows < T if STRIPES else (rows < T) & (rows < origin + M)
            dims: tl.constexpr = (T, E, WIDTH, K, BR, SPLITS)
            _sqrt_routes(
                *output,
                rows,
                active,
                *dims.value,
                HAS_BIAS,
                NORMALIZE,
                SCALE,
                ROUND_BF16,
            )
        else:
            _finish_rows(
                *output, start, origin + M, T, E, K, BR, ROUTING, WIDTH, SPLITS
            )
    tl.debug_barrier()
    count = STRIPES if STRIPES else tl.num_programs(0)
    last = tl.atomic_add(finished, 1, sem="acq_rel", scope="gpu")
    if last == count - 1:
        length: tl.constexpr = TILES + (STRIPES + 1 if STRIPES else 2)
        indices = tl.arange(0, triton.next_power_of_2(length))
        tl.store(Arrivals + indices, 0, indices < length)


@triton.jit
def _softmax_dense_routes(
    L,
    Y,
    Ids,
    rows,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    SCALE: tl.constexpr,
):
    ex = tl.arange(0, E)
    logits = tl.load(L + rows[:, None] * E + ex[None, :], rows[:, None] < T, 0.0)
    shift: tl.constexpr = 8 if E == 256 else 7
    keys = _rank_key(logits.to(tl.float32), ex[None, :], True, shift)
    nk: tl.constexpr = triton.next_power_of_2(K)
    if K > 4:
        halves = _top8(tl.reshape(keys, (BR * 2, E // 2)))
        selected = _merge_halves(halves, BR)
    else:
        selected = tl.topk(keys, nk)
    _store_softmax(selected, rows, Y, Ids, T, K, SCALE, shift)


@triton.jit
def _project_blocks(
    X,
    W,
    S,
    owned,
    panel,
    DIMS: tl.constexpr,
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    twist,
    DIRECT: tl.constexpr = False,
    DUAL: tl.constexpr = False,
):
    T, H, E = DIMS
    layout: tl.constexpr = (T, H, E, H, 1, H, 1)
    block: tl.constexpr = (min(256, E // 2 if DUAL else E), 32, 1, False)
    return _project(
        (X, W, S, S),
        owned,
        panel,
        0,
        0,
        layout,
        M0,
        M1,
        block,
        EXTRA=M2,
        DIRECT=DIRECT,
        DUAL=DUAL,
        twist=twist,
    )


@triton.jit
def _pair_project_variable(
    matrices,
    owned,
    panel,
    is_long,
    DIMS: tl.constexpr,
    base: tl.constexpr,
):
    T: tl.constexpr = DIMS[0]
    if base >= 256:
        twist = tl.program_id(0) % 8
        _project_blocks(*matrices, owned, panel, DIMS, 128, 64, 0, twist)
        tl.debug_barrier()
        tail = owned + 192
        if base == 320:
            if tail < T:
                _project_blocks(*matrices, tail, panel, DIMS, 128, 0, 0, twist)
        elif is_long:
            _project_blocks(*matrices, tail, panel, DIMS, 64, 16, 0, twist)
        else:
            _project_blocks(*matrices, tail, panel, DIMS, 64, 0, 0, twist)
    else:
        twist = owned // 64 % 8
        if is_long:
            extra: tl.constexpr = 16 if base == 96 else 0
            _project_blocks(*matrices, owned, panel, DIMS, 64, 32, extra, twist)
        else:
            _project_blocks(*matrices, owned, panel, DIMS, 64, base - 64, 0, twist)


@triton.jit
def _merge_sorted_pair(left, right, ROWS: tl.constexpr):
    # Each input contains ten descending keys followed by zeros.
    values = tl.maximum(left, tl.flip(right, 1))
    for depth in tl.static_range(4):
        pairs = tl.reshape(values, (ROWS, 1 << depth, 2, 8 >> depth))
        a, b = tl.split(tl.permute(pairs, (0, 1, 3, 2)))
        merged = tl.join(tl.maximum(a, b), tl.minimum(a, b))
        values = tl.reshape(tl.permute(merged, (0, 1, 3, 2)), (ROWS, 16))
    return values


@triton.jit
def _pair_route_rows(
    buffers,
    eb,
    start,
    flag,
    SPEC: tl.constexpr,
    RP: tl.constexpr,
    block=None,
):
    T: tl.constexpr = SPEC[0]
    S, RF, KEYS, Y, IDS = buffers
    rows = start + tl.arange(0, RP)
    experts = eb * 256 + tl.arange(0, 256)
    offsets = rows[:, None] * 512 + experts[None, :]
    if block is None:
        rounded = tl.load(S + offsets, rows[:, None] < T, 0.0)
    else:
        rounded = block.to(tl.bfloat16)
        tl.store(S + offsets, rounded, rows[:, None] < T)
    results = (KEYS, Y, IDS)
    _publish_softmax(rounded, RF + flag, results, start, eb, SPEC)


@triton.jit
def _softmax_pair(
    X,
    W,
    buffers,
    SPEC: tl.constexpr,
    H: tl.constexpr,
    TILE_COUNT: tl.constexpr,
):
    T, E, _, _, BM = SPEC
    pid = tl.program_id(0)
    tile, eb = pid % TILE_COUNT, pid // TILE_COUNT
    matrices = (X, W, buffers[0])
    dims: tl.constexpr = (T, H, E)
    start = tile * BM
    if BM == 160:
        a0, a1 = _project_blocks(
            *matrices, start, eb, dims, 128, 32, 0, tile % 8, DIRECT=True
        )
        low, high = tl.split(tl.permute(tl.reshape(a0, (256, 2, 64)), (2, 0, 1)))
        # Publish opposite halves first so either CTA can finish routing.
        flag = tile * 3
        first = tl.where(eb == 0, low, high)
        second = tl.where(eb == 0, high, low)
        _pair_route_rows(buffers, eb, start + eb * 64, flag + eb, SPEC, 64, block=first)
        _pair_route_rows(
            buffers, eb, start + (1 - eb) * 64, flag + 1 - eb, SPEC, 64, block=second
        )
        _pair_route_rows(
            buffers, eb, start + 128, flag + 2, SPEC, 32, block=tl.trans(a1)
        )
    else:
        # Variable tiles distribute the remaining rows in units of 16.
        if BM == 96 or BM == 272:
            base: tl.constexpr = min(
                96 if BM == 96 else 256, T // (TILE_COUNT * 16) * 16
            )
            long_tiles: tl.constexpr = triton.cdiv(T - TILE_COUNT * base, 16)
            start = tile * base + tl.minimum(tile, long_tiles) * 16
            is_long = tile < long_tiles
        else:
            base: tl.constexpr = BM
            is_long = False
        _pair_project_variable(matrices, start, eb, is_long, dims, base)
        tl.debug_barrier()
        flag = tile * (3 if BM <= 96 else 5)
        count: tl.constexpr = 2 if BM <= 96 else BM // 64
        for step in tl.range(count, num_stages=1, loop_unroll_factor=1):
            if BM <= 96:
                if ((step + eb) & 1) == 0:
                    _pair_route_rows(buffers, eb, start, flag, SPEC, 64)
                elif base == 96 or is_long:
                    _pair_route_rows(buffers, eb, start + 64, flag + 1, SPEC, 32)
                else:
                    _pair_route_rows(buffers, eb, start + 64, flag + 1, SPEC, 16)
            else:
                panel = (step + 2 * eb) % count
                _pair_route_rows(
                    buffers, eb, start + 64 * panel, flag + panel, SPEC, 64
                )
        if base == 96 or BM == 272:
            if is_long:
                _pair_route_rows(
                    buffers,
                    eb,
                    start + base,
                    flag + count,
                    SPEC,
                    16,
                )


@triton.jit
def _merge_halves(halves, BR: tl.constexpr):
    a, b = tl.split(tl.permute(tl.reshape(halves, (BR, 2, 8)), (0, 2, 1)))
    return tl.sort(tl.maximum(a, tl.flip(b, 1)), descending=True)


@triton.jit
def _project_panel(
    projection,
    start,
    tile,
    panel,
    split,
    DIMS: tl.constexpr,
    BM: tl.constexpr,
    STRIPE: tl.constexpr = False,
):
    T, H, E, BN, SPLITS = DIMS
    # Contiguous panels own their rows outright, including a masked last tile.
    layout: tl.constexpr = (T, H, E, H, 1, H, 1)
    block: tl.constexpr = (BN, 64, SPLITS, True)
    _project(
        projection,
        start,
        panel,
        split,
        tile,
        layout,
        BM,
        0,
        block,
        OWN_ROWS=True,
        STRIPE=STRIPE,
    )
    tl.debug_barrier()


@triton.jit
def _softmax_panel(
    projection,
    scratch,
    start,
    tile,
    panel,
    split,
    DIMS: tl.constexpr,
    BM: tl.constexpr,
    K: tl.constexpr,
    ROUTING: tl.constexpr,
):
    T, H, E, BN, SPLITS = DIMS
    _project_panel(projection, start, tile, panel, split, DIMS, BM)
    shape: tl.constexpr = (T, E, K, BM, BN, 32, SPLITS)
    _route_panels(scratch, start, tile, panel, split, shape, ROUTING, True)


@triton.jit
def _publish_softmax(
    z,
    flag,
    results,
    start,
    panel,
    SPEC: tl.constexpr,
    USE_BITONIC: tl.constexpr = False,
):
    Keys, Y, Ids = results
    T, E, K, SCALE, PAIR_ROWS = SPEC
    BN: tl.constexpr = z.shape[1]
    panels: tl.constexpr = E // BN
    width: tl.constexpr = 16 if E == 512 else 8
    id_bits: tl.constexpr = 9 if E == 512 else 8 if E == 256 else 7
    RP: tl.constexpr = z.shape[0]
    rows = start + tl.arange(0, RP)
    experts = panel * BN + tl.arange(0, BN)
    keys = _rank_key(z.to(tl.float32), experts[None, :], True, id_bits)
    # Small tails can extend eight leaders without a full 16-lane reduction.
    if PAIR_ROWS > 0 and (RP >= 32 or PAIR_ROWS > 160):
        winners = _pack_winners(_leaders(keys, True), RP, 10, 16)
    elif USE_BITONIC and E != 512:
        winners = tl.topk(keys, width)
    else:
        winners = _compact_topk(keys, 10 if E == 512 else 8)
    lists = Keys + rows[:, None] * (panels * width)
    if _publish_keys(lists, flag, panel, winners, rows < T, panels):
        if E == 512:
            # Keep the reduction layout fixed for each publication schedule.
            if PAIR_ROWS == 96 or PAIR_ROWS == 160:
                slots = tl.arange(0, width)
                left = tl.load(lists + slots[None, :], rows[:, None] < T, 0)
                right = tl.load(lists + width + slots[None, :], rows[:, None] < T, 0)
                selected = _merge_sorted_pair(left, right, RP)
            else:
                published = tl.load(
                    lists + tl.arange(0, panels * width)[None, :], rows[:, None] < T, 0
                )
                selected = _compact_topk(published, 10)
            _store_softmax(selected, rows, Y, Ids, T, K, SCALE, id_bits)
        else:
            for piece in tl.static_range(RP // 16):
                rr = start + piece * 16 + tl.arange(0, 16)
                published = tl.load(
                    Keys
                    + rr[:, None] * (panels * width)
                    + tl.arange(0, panels * width)[None, :],
                    rr[:, None] < T,
                    0,
                )
                half = tl.reshape(published, (32, panels * 4))
                if panels > 2:
                    half = tl.topk(half, 8)
                _store_softmax(
                    _merge_halves(half, 16), rr, Y, Ids, T, K, SCALE, id_bits
                )


@triton.jit
def _softmax_panels(
    projection,
    scratch,
    DIMS: tl.constexpr,
    BM: tl.constexpr,
    K: tl.constexpr,
    ROUTING: tl.constexpr,
    GRID: tl.constexpr,
):
    T, H, E, BN, SPLITS = DIMS
    pid = tl.program_id(0)
    if SPLITS > 1:
        panels: tl.constexpr = E // BN
        if E == 512 and BM == 128:
            tasks: tl.constexpr = triton.cdiv(T, BM) * panels
            task, split = pid % tasks, pid // tasks
        else:
            split, task = pid % SPLITS, pid // SPLITS
        tile = task // panels
        panel = task % panels
        _softmax_panel(
            projection, scratch, tile * BM, tile, panel, split, DIMS, BM, K, ROUTING
        )
    else:
        # Divide the last wave into half-height panels to fill the grid.
        row_tiles: tl.constexpr = triton.cdiv(T, 64)
        whole: tl.constexpr = 4 * row_tiles - GRID
        task = tl.where(pid < whole, pid, whole + (pid - whole) // 2)
        base = (task // 16) * 8
        group = tl.minimum(8, row_tiles - base)
        tile = base + (task % 16) % group
        panel = (task % 16) // group
        if pid < whole:
            _softmax_panel(
                projection, scratch, tile * 64, tile, panel, 0, DIMS, 64, K, ROUTING
            )
        else:
            start = tile * 64 + ((pid - whole) % 2) * 32
            _softmax_panel(
                projection, scratch, start, tile, panel, 0, DIMS, 32, K, ROUTING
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
    Ids,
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
    ROUND_BF16: tl.constexpr,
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
    SOFTMAX_GRID: tl.constexpr,
):
    projection = (X, W, L, P)
    output = (L, P, B, Y, Ids)
    scratch = (L, P, B, Keys, Arrivals, Y, Ids)
    LAYOUT: tl.constexpr = (T, H, E, SX0, SX1, SW0, SW1)
    ROUTING: tl.constexpr = (
        SCORING,
        HAS_BIAS,
        GROUPS,
        TOP_GROUPS,
        NORMALIZE,
        SCALE,
        ROUND_BF16,
    )
    if SQRT_DUAL or DENSE_TAIL >= 0:
        dims: tl.constexpr = (T, H, E, K, BM, TAIL, max(DENSE_TAIL, 0))
        _full_rows(
            X, W, output, *dims.value, SQRT_DUAL, HAS_BIAS, NORMALIZE, SCALE, ROUND_BF16
        )
    elif SOFTMAX_GRID:
        if E == 512 and SPLITS == 1:
            buffers = (L, Arrivals + T, Keys, Y, Ids)
            spec: tl.constexpr = (T, E, K, SCALE, BM)
            _softmax_pair(X, W, buffers, spec, H, SOFTMAX_GRID // 2)
        else:
            panels: tl.constexpr = (T, H, E, BN, SPLITS)
            _softmax_panels(projection, scratch, panels, BM, K, ROUTING, SOFTMAX_GRID)
    elif PERSISTENT:
        tiles: tl.constexpr = (K, BM, TAIL, BN, BK, BR, SPLITS)
        policy: tl.constexpr = (
            X_FIRST,
            TILE_MAJOR,
            PROJECTION_STAGES,
            ROW_MAJOR_STORE,
            POLL_WITH_LOAD,
            SQRT_GRID,
        )
        _project_and_route(projection, output, Arrivals, LAYOUT, tiles, ROUTING, policy)
    else:
        PANELS: tl.constexpr = triton.cdiv(E, BN)
        M: tl.constexpr = BM + TAIL
        task = tl.program_id(0)
        block: tl.constexpr = (BN, BK, SPLITS, X_FIRST)
        if COMPACT:
            # A publish unit covers one 32-row chunk of a balanced tile or all
            # fragments of a regular tile. Only projection geometry varies.
            ROWS: tl.constexpr = 32 if BALANCED_TILES else BM * REPEAT + TAIL
            UNITS: tl.constexpr = triton.cdiv(T, ROWS)
            publish: tl.constexpr = (T, E, K, ROWS, BN, BR, SPLITS)
            if BALANCED_TILES:
                tile = task % BALANCED_TILES
                panel = task // BALANCED_TILES
                split = 0
                is_long = tile < UNITS - BALANCED_TILES
                unit = tile + tl.minimum(tile, UNITS - BALANCED_TILES)
                start = unit * ROWS
                if is_long:
                    _project(projection, start, panel, 0, tile, LAYOUT, 64, 0, block)
                else:
                    _project(projection, start, panel, 0, tile, LAYOUT, 32, 0, block)
            else:
                if SPLITS > 1:
                    tile = task // (PANELS * SPLITS)
                    panel = (task // SPLITS) % PANELS
                    split = task % SPLITS
                else:
                    tile = task % UNITS
                    panel = task // UNITS
                    split = 0
                unit = tile
                start = tile * ROWS
                _project(projection, start, panel, split, tile, LAYOUT, BM, TAIL, block)
                if REPEAT == 2:
                    if start + M < T:
                        _project(
                            projection, start + M, panel, 0, tile, LAYOUT, BM, 0, block
                        )
            tl.debug_barrier()
            _publish_ranks(*scratch, start, unit, panel, split, publish, ROUTING)
            if BALANCED_TILES:
                if is_long:
                    _publish_ranks(
                        *scratch, start + ROWS, unit + 1, panel, 0, publish, ROUTING
                    )
            return

        TILES: tl.constexpr = triton.cdiv(T, M * REPEAT)
        for turn in tl.static_range(REPEAT):
            fragment = (task % TILES) * REPEAT + turn
            owned = fragment * M
            if turn == 0 or owned < T:
                if COOPERATIVE:
                    panel = task // (TILES * SPLITS)
                    split = (task // TILES) % SPLITS
                    _project(
                        projection,
                        owned,
                        panel,
                        split,
                        fragment,
                        LAYOUT,
                        BM,
                        TAIL,
                        block,
                    )
                else:
                    for panel in tl.range(PANELS, loop_unroll_factor=1):
                        _project(
                            projection,
                            owned,
                            panel,
                            0,
                            fragment,
                            LAYOUT,
                            BM,
                            TAIL,
                            block,
                        )
                tl.debug_barrier()
                if COOPERATIVE and PANELS * SPLITS > 1:
                    last = _last_arrival(Arrivals + fragment, PANELS * SPLITS)
                else:
                    last = True
                if last:
                    for offset in tl.range(triton.cdiv(M, BR), loop_unroll_factor=1):
                        _finish_rows(
                            *output,
                            owned + offset * BR,
                            owned + M,
                            T,
                            E,
                            K,
                            BR,
                            ROUTING,
                            PANELS * BN,
                            SPLITS,
                        )
                    if COOPERATIVE and PANELS * SPLITS > 1:
                        tl.atomic_xchg(
                            Arrivals + fragment, 0, sem="relaxed", scope="gpu"
                        )


def _compact_softmax(spec):
    return (
        spec.scoring == "softmax"
        and spec.logit_dtype == torch.bfloat16
        and spec.renormalize
        and spec.top_groups == spec.groups
    )


def _balanced_tiles(tokens, experts, processors, spec):
    """Assign 32- and 64-row blocks to fill a two-block-per-SM wave."""
    panels = triton.cdiv(experts, 128)
    tiles = 2 * processors // panels
    chunks = triton.cdiv(tokens, 32)
    if (
        _compact_softmax(spec)
        and 128 < experts <= 256
        and spec.top_k <= 16
        and tiles < chunks <= 2 * tiles
    ):
        return tiles
    return 0


@dataclass(frozen=True)
class _PanelPlan:
    rows: int
    cols: int
    splits: int
    grid: int


def _softmax_tiles(t, h, e, processors, spec, tile):
    """Return the strided layout, optional contiguous panel grid and dense tail."""
    default = tile, None, -1
    if not _compact_softmax(spec):
        return default
    if e in (128, 256) and spec.top_k <= 8 and h % 32 == 0 and t > 64 * processors:
        needed = triton.cdiv(t, processors)
        choices = ((64, 32, 0), (64, 32, 16), (128, 16, 0), (128, 64, 0))
        bm, tail, extra = next((p for p in choices if sum(p) >= needed), choices[-1])
        return (bm, tail, e, 1, 8, 1, 32, 32, False), None, extra
    if h % 512 or t < 64:
        return default

    def panels(rows, cols, splits, grid=None):
        grid = grid or triton.cdiv(t, rows) * (e // cols) * splits
        return tile, _PanelPlan(rows, cols, splits, grid), -1

    if e in (128, 256) and 5 <= spec.top_k <= 8:
        if e == 256 and h <= 2048:
            return default
        spatial = triton.cdiv(t, 64) * 2
        if processors < spatial <= 3 * processors // 2:
            return panels(64, e // 2, 1, 2 * processors)
        for splits in (3, 2):
            if triton.cdiv(t, 64) * (e // 64) * splits <= 2 * processors:
                return panels(64, 64, splits)
        for splits in (3, 2):
            if spatial <= processors and triton.cdiv(t, 128) * 2 * splits <= processors:
                return panels(64 if e == 128 and splits == 2 else 128, e // 2, splits)
        return default
    if (
        e != 512
        or not 9 <= spec.top_k <= 10
        or processors < 2
        or t < 320
        or (h == 4096 and t <= 2048)
    ):
        return default
    if triton.cdiv(t, 32) * 8 <= 3 * processors:
        return panels(32, 128, 2)
    slots = processors // 2
    average = triton.cdiv(t, slots)
    if average <= 64:
        if triton.cdiv(t, 64) * 12 <= 2 * processors:
            return panels(64, 128, 3)
        if (triton.cdiv(t, 80) + 1) * 4 <= processors:
            return (64, 16, 128, 2, 4, 1, 32, 16, True), None, -1
        if triton.cdiv(t, 96) * 4 <= processors:
            return (64, 32, 128, 1, 8, 1, 64, 16, True), None, -1
        return panels(128, 128, 3)
    if average <= 80:
        return panels(80, 256, 1)
    if average <= 112:
        return panels(96, 256, 1, 2 * slots)
    if average <= 160:
        return panels(160, 256, 1)
    return panels(272 if 256 < average <= 272 else 320, 256, 1)


def _tile(tokens, hidden, experts, processors, spec):
    """Select a projection geometry from coverage, alignment and scoring cost."""
    bn = max(32, min(256, triton.next_power_of_2(experts)))
    repeat, bk, br = 1, 32, 8
    x_first = False
    grouped = spec.top_groups < spec.groups
    if (
        _compact_softmax(spec)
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
        _compact_softmax(spec)
        and 5 <= spec.top_k <= 8
        and experts == 256
        and hidden % 512 == 0
        and hidden <= 2048
        and 64 <= tokens <= 64 * processors
    ):
        # Two 128-expert panels per block of rows. Fill one wave with
        # split-K work before increasing the height of the projection.
        blocks = 2 * triton.cdiv(tokens, 64)
        if blocks <= processors:
            splits = min(3, processors // blocks)
            return 64, 0, 128, splits, 4, 1, 64, 16 if splits > 1 else 32, True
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


def _current_stream(device):
    raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if raw_stream is not None:
        return raw_stream(device.index)
    return torch.cuda.current_stream(device).cuda_stream


def _prepared_launcher(compiled, grid, stream):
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

    def run(*args):
        if _has_launch_hooks():
            return fallback(*args)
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
    """Inference scratch for a fixed device, hidden size, experts and spec.

    Prepare once before sharing. The initial (stream, token count) stays warm.
    Up to three other pairs are cached for alternating decode/prefill batches
    and worker streams. Warm each active pair before measuring latency. Inputs
    must be ready on the calling stream. Outputs are fresh on every call.
    Prepare and warm each active stream and token count before graph capture.
    Captured calls use Triton launchers with graph-owned allocations.
    """

    def __init__(self, spec: GateSpec):
        self.spec = spec
        self._workspace = None
        self._compiled = {}
        self._native = {}
        self._variants = OrderedDict()
        self._lock = Lock()

    def _for_input(self, x):
        key = (_current_stream(x.device), x.shape[0])
        if key == self._key:
            return self
        # Allocate and submit on the same stream. A caller holds a strong
        # reference through submission, so eviction needs no device barrier.
        with self._lock:
            state = self._variants.get(key)
            if state is None:
                state = MegaGateContext(self.spec)
                state.prepare(x, self._shape[2])
                self._variants[key] = state
                if len(self._variants) > 3:
                    self._variants.popitem(last=False)
            else:
                self._variants.move_to_end(key)
            return state

    def prepare(self, x: torch.Tensor, experts: int) -> None:
        _validate_x(x)
        self.spec.validate(experts)
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prepare MegaGate outside graph capture")
        if self._workspace is not None:
            raise RuntimeError("A MegaGate context can be prepared only once")
        self._allocate_workspace(x, experts)

    def _allocate_workspace(self, x: torch.Tensor, experts: int) -> None:
        t, h = x.shape
        processors = torch.cuda.get_device_properties(x.device).multi_processor_count
        tile = _tile(t, h, experts, processors, self.spec)
        tile, self._panels, self._dense_tail = _softmax_tiles(
            t, h, experts, processors, self.spec, tile
        )
        _, _, bn, splits, _, repeat, _, br, _ = tile
        panels = triton.cdiv(experts, bn)
        width = panels * bn
        plan = self._panels
        capacity = max(splits, plan.splits) if plan else splits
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
        # Sigmoid routing with a single producer can finish in the same CTA.
        persistent = (
            not compact
            and repeat == 1
            and t > 0
            and (
                self.spec.scoring == "sqrtsoftplus"
                or (self.spec.scoring == "sigmoid" and panels * splits > 1)
            )
        )
        if compact:
            nk = triton.next_power_of_2(self.spec.top_k)
            dtype = torch.uint32 if self.spec.scoring == "softmax" else torch.uint64
            key_width = panels * nk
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
            key_width = 0
            dtype = torch.uint32
            size = tiles + 2 * processors + 1 if self._sqrt_persistent else tiles + 2
        # Each route overwrites its keys before use. Counters persist across
        # launches and require disjoint ranges for incompatible ticket cycles.
        if plan:
            key_width = max(
                key_width, (experts // plan.cols) * (16 if experts == 512 else 8)
            )
        keys = (
            torch.empty((t, key_width), device=x.device, dtype=dtype)
            if key_width
            else logits
        )
        size = triton.cdiv(size, 4) * 4
        biased = (
            triton.cdiv(tiles, 4) * 4
            if compact and self.spec.scoring == "softmax"
            else 0
        )
        flags = torch.zeros(
            size + biased + (2 * t if plan else 0), device=x.device, dtype=torch.int32
        )
        arrivals = flags[:size]
        self._bias_arrivals = flags[size : size + biased] if biased else arrivals
        self._panel_arrivals = flags[size + biased :]
        self._workspace = (tile, logits, partial, arrivals, keys, compact, persistent)
        self._key = (_current_stream(x.device), t)
        self._shape = (x.device, h, experts)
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
    _validate_x(x)
    if torch.cuda.current_device() != x.device.index:
        with torch.cuda.device(x.device):
            return megagate(x, gate_weight, correction_bias, spec=spec, context=context)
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
    capturing = context is not None and torch.cuda.is_current_stream_capturing()
    if context is None:
        spec.validate(e)
    elif (
        context.spec != spec
        or context._workspace is None
        or context._shape != (x.device, h, e)
    ):
        raise ValueError(
            "MegaGate context must match device, hidden size, experts and spec"
        )
    elif capturing:
        # Replay may outlive the eager LRU or run on another stream. Allocate
        # scratch and initialize counters in the graph's private pool.
        context = MegaGateContext(spec)
        context._allocate_workspace(x, e)
    else:
        context = context._for_input(x)
        native = context._native.get(correction_bias is not None)
        if native is not None and not _has_launch_hooks():
            launch, plan = native
            result = launch(plan, x, gate_weight, correction_bias)
            if result is not None:
                return result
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
        if context is not None and t and not capturing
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
        panel_grid = 0
        contiguous = x.is_contiguous() and gate_weight.is_contiguous()
        if context is not None:
            if correction_bias is not None:
                arrivals = context._bias_arrivals
            if use_compact and repeat == 2:
                grid = triton.cdiv(t, 2 * bm + tail)
            grid = (balanced or grid) * triton.cdiv(e, bn) * splits
            if contiguous and correction_bias is None:
                plan = context._panels
                dense_tail = context._dense_tail
                if dense_tail >= 0:
                    grid = triton.cdiv(t, bm + tail + dense_tail)
                elif plan and (x.data_ptr() | gate_weight.data_ptr()) % 16 == 0:
                    arrivals = context._panel_arrivals
                    bm, bn, splits = plan.rows, plan.cols, plan.splits
                    grid = panel_grid = plan.grid
                    warps = 8 if bn == 256 else 4
        sqrt = persistent and spec.scoring == "sqrtsoftplus"
        sqrt256 = sqrt and e == 256 and h % 512 == 0 and contiguous
        full_precision = (
            sqrt256
            and spec.logit_dtype == torch.float32
            and spec.top_groups == spec.groups
        )
        sqrt_grid, sqrt_dual = 0, False
        if persistent:
            processors = context._processors
            if sqrt:
                waves = 3 if full_precision and t >= 32 * processors else 2
            else:
                waves = 2 if spec.top_groups < spec.groups or warps <= 4 else 1
            grid = waves * processors
            if context._sqrt_persistent and contiguous:
                grid = sqrt_grid = min(2 * processors, triton.cdiv(t, bm) * 64 // br)
            if full_precision and spec.top_k <= 8 and t >= 160:
                rows_per_sm = triton.cdiv(t, processors)
                if 112 < rows_per_sm <= 160:
                    sqrt_dual = True
                    bm, tail, warps = 128, 32 if rows_per_sm > 128 else 0, 8
                    x_first = False
                    grid = triton.cdiv(t, bm + tail)
        projection_stages = (
            4
            if sqrt256
            and not sqrt_grid
            and (bm, tail, bn, splits, x_first) == (64, 0, 128, 1, True)
            else 2
        )
        # Claim both expert panels of a row tile close together so the
        # full projection can reuse its activation loads from cache.
        tile_major = sqrt and (
            projection_stages == 4 or triton.cdiv(t, bm + tail) <= grid // 2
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
            spec.logit_dtype == torch.bfloat16,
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
            panel_grid,
        )
        launch_grid = (grid, 1, 1)
        # The compiled launcher can be reused across equally aligned tensor
        # bindings without repeating Triton's constexpr binding on each call.
        aligned = key is not None and all(
            tensor.data_ptr() % 16 == 0
            for tensor in (x, gate_weight, args[2], weights, ids)
        )
        compiled = _megagate[launch_grid](
            *args,
            num_warps=warps,
            num_stages=projection_stages,
            pipeline=(
                "cpasync"
                if panel_grid and (splits == 3 or (e != 512 and splits > 1))
                else "basic"
            ),
            pipeline_load_num=(1 if spec.scoring == "sqrtsoftplus" and x_first else -1),
        )
        if aligned:
            context._compiled[key] = (
                _prepared_launcher(compiled, launch_grid, context._key[0]),
                args[3:7],
                args[9:],
            )
            if contiguous and _maca_launcher_abi(compiled):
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
