# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.lightning_attention import (
    _HISTORY_BLOCK,
    _final_snapshot,
    _prepare_prefix,
    _validate_prefix,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _load_tokens(
    source,
    batch,
    head,
    token,
    feature,
    tokens,
    width: tl.constexpr,
    strides_B: tl.constexpr,
    strides_H: tl.constexpr,
    strides_T: tl.constexpr,
    strides_D: tl.constexpr,
):
    return tl.load(
        source
        + batch * strides_B
        + head * strides_H
        + token[:, None] * strides_T
        + feature[None, :] * strides_D,
        (token[:, None] < tokens) & (feature[None, :] < width),
        0.0,
    ).to(tl.float32)


@triton.jit
def _load_initial(
    initial,
    batch,
    head,
    d,
    e,
    E: tl.constexpr,
    SD: tl.constexpr,
    SE: tl.constexpr,
    STRIDES_B: tl.constexpr,
    STRIDES_H: tl.constexpr,
    STRIDES_T: tl.constexpr,
    STRIDES_D: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
):
    if HAS_INITIAL:
        return tl.load(
            initial
            + batch * STRIDES_B
            + head * STRIDES_H
            + d[:, None] * STRIDES_T
            + e[None, :] * STRIDES_D,
            e[None, :] < E,
            0.0,
        ).to(tl.float32)
    return tl.zeros((SD, SE), dtype=tl.float32)


@triton.jit
def _segment_summary(
    K,
    V,
    S,
    Segments,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SK_B: tl.constexpr,
    SK_H: tl.constexpr,
    SK_T: tl.constexpr,
    SK_D: tl.constexpr,
    SV_B: tl.constexpr,
    SV_H: tl.constexpr,
    SV_T: tl.constexpr,
    SV_D: tl.constexpr,
    SS: tl.constexpr,
    NS: tl.constexpr,
    C: tl.constexpr,
    BD: tl.constexpr,
    BE: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    value_tiles: tl.constexpr = (E + BE - 1) // BE
    feature_tiles: tl.constexpr = (D + BD - 1) // BD
    segment = pid // (feature_tiles * value_tiles)
    tile_d = pid // value_tiles % feature_tiles
    d = tile_d * BD + tl.arange(0, BD)
    e = (pid % value_tiles) * BE + tl.arange(0, BE)
    BC: tl.constexpr = min(C, 32)
    lane = tl.arange(0, BC)
    slope = tl.load(S + head * SS).to(tl.float32)
    count = tl.minimum(C, T - segment * C)
    summary = tl.zeros((BD, BE), tl.float32)
    for base_row in range(tl.cdiv(count, BC)):
        row = base_row * BC + lane
        token = segment * C + row
        k = _load_tokens(K, batch, head, token, d, T, D, SK_B, SK_H, SK_T, SK_D)
        v = _load_tokens(V, batch, head, token, e, T, E, SV_B, SV_H, SV_T, SV_D)
        weights = tl.exp(-slope * tl.maximum(count - 1 - row, 0))
        summary = tl.dot(
            tl.trans(k * weights[:, None]), v, summary, input_precision="tf32"
        )
    base = ((batch * H + head) * NS + segment) * D * E
    tl.store(
        Segments + base + d[:, None] * E + e[None, :],
        summary,
        e[None, :] < E,
    )


@triton.jit
def _prefix_scan(
    Segments,
    S,
    Initial,
    History,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SI_B: tl.constexpr,
    SI_H: tl.constexpr,
    SI_T: tl.constexpr,
    SI_D: tl.constexpr,
    SS: tl.constexpr,
    NS: tl.constexpr,
    NH: tl.constexpr,
    C: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < D * E
    if HAS_INITIAL:
        initial = tl.load(
            Initial
            + batch * SI_B
            + head * SI_H
            + offset // E * SI_T
            + offset % E * SI_D,
            mask,
            0.0,
        ).to(tl.float32)
    else:
        initial = tl.zeros((BLOCK,), dtype=tl.float32)
    bh = batch * H + head
    hist = History + bh * NH * D * E + offset
    ptr = Segments + bh * NS * D * E + offset
    slope = tl.load(S + head * SS).to(tl.float32)
    per_block: tl.constexpr = 256 // C
    segment_decay = tl.exp(-slope * C)
    last_count = T - (NS - 1) * C
    last_decay = tl.exp(-slope * last_count)
    state = initial
    for segment in range(NS):
        if segment % per_block == 0:
            tl.store(hist + (segment // per_block).to(tl.int64) * D * E, state, mask)
        addr = ptr + segment.to(tl.int64) * D * E
        update = tl.load(addr, mask, 0.0)
        tl.store(addr, state, mask)
        decay = tl.where(segment == NS - 1, last_decay, segment_decay)
        state = decay * state + update

    tl.store(
        hist + (NH - 1) * D * E, _final_snapshot(state, Initial, HAS_INITIAL), mask
    )


@triton.jit
def _segment_output(
    Q,
    K,
    V,
    S,
    Initial,
    Segments,
    O,
    History,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SQ_B: tl.constexpr,
    SQ_H: tl.constexpr,
    SQ_T: tl.constexpr,
    SQ_D: tl.constexpr,
    SK_B: tl.constexpr,
    SK_H: tl.constexpr,
    SK_T: tl.constexpr,
    SK_D: tl.constexpr,
    SV_B: tl.constexpr,
    SV_H: tl.constexpr,
    SV_T: tl.constexpr,
    SV_D: tl.constexpr,
    SI_B: tl.constexpr,
    SI_H: tl.constexpr,
    SI_T: tl.constexpr,
    SI_D: tl.constexpr,
    SS: tl.constexpr,
    NS: tl.constexpr,
    C: tl.constexpr,
    BQ: tl.constexpr,
    BV: tl.constexpr,
    SINGLE: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    value_tiles: tl.constexpr = (E + BV - 1) // BV
    q_tiles: tl.constexpr = C // BQ
    segment = pid // (value_tiles * q_tiles)
    query_tile = pid // value_tiles % q_tiles
    row = query_tile * BQ + tl.arange(0, BQ)
    BC: tl.constexpr = min(C, 32)
    lane = tl.arange(0, BC)
    q_token = segment * C + row
    d = tl.arange(0, D)
    e = pid % value_tiles * BV + tl.arange(0, BV)
    q = _load_tokens(Q, batch, head, q_token, d, T, D, SQ_B, SQ_H, SQ_T, SQ_D)
    slope = tl.load(S + head * SS).to(tl.float32)
    elem = d[:, None] * E + e[None, :]
    bh = batch * H + head
    if SINGLE:
        state = _load_initial(
            Initial, batch, head, d, e, E, D, BV, SI_B, SI_H, SI_T, SI_D, HAS_INITIAL
        )
        if query_tile == 0:
            hist = History + bh * 2 * D * E + elem
            tl.store(hist, state, e[None, :] < E)
            finish = tl.zeros((D, BV), dtype=tl.float32)
            for block in range(tl.cdiv(T, BC)):
                column = block * BC + lane
                k = _load_tokens(
                    K, batch, head, column, d, T, D, SK_B, SK_H, SK_T, SK_D
                )
                v = _load_tokens(
                    V, batch, head, column, e, T, E, SV_B, SV_H, SV_T, SV_D
                )
                weight = tl.exp(-slope * tl.maximum(T - 1 - column, 0))
                finish = tl.dot(
                    tl.trans(k), v * weight[:, None], finish, input_precision="tf32"
                )
            finish += tl.exp(-slope * T) * state
            tl.store(
                hist + D * E,
                _final_snapshot(finish, Initial, HAS_INITIAL),
                e[None, :] < E,
            )
    else:
        state = tl.load(
            Segments + (bh * NS + segment) * D * E + elem, e[None, :] < E, 0.0
        )
    if (not SINGLE) | HAS_INITIAL:
        y = (
            tl.dot(q, state, input_precision="tf32")
            * tl.exp(-slope * (row + 1))[:, None]
        )
    else:
        y = tl.zeros((BQ, BV), tl.float32)
    for key_block in range(tl.cdiv((query_tile + 1) * BQ, BC)):
        column = key_block * BC + lane
        kv_token = segment * C + column
        k = _load_tokens(K, batch, head, kv_token, d, T, D, SK_B, SK_H, SK_T, SK_D)
        v = _load_tokens(V, batch, head, kv_token, e, T, E, SV_B, SV_H, SV_T, SV_D)
        age = row[:, None] - column[None, :]
        products = tl.dot(q, tl.trans(k), input_precision="tf32")
        weights = tl.exp(tl.where(age >= 0, -slope * age, -float("inf")))
        y = tl.dot(products * weights, v, y, input_precision="tf32")
    tl.store(
        O + (bh * T + q_token[:, None]) * E + e[None, :],
        y,
        (q_token[:, None] < T) & (e[None, :] < E),
    )


def lightning_attention(q, k, v, ed, block_size=256, kv_history=None):
    """Return MiniMax prefill output and FP32 state at every 256-token boundary.

    The interval is fixed to 256 tokens by the vLLM interface. The initial
    state is read-only, and the final snapshot rounds to its dtype if given.
    """
    logger.debug("GEMS_MTHREADS LIGHTNING_ATTENTION")
    _validate_prefix(q, k, v, ed, kv_history, "musa")
    b, h, t, d = q.shape
    e = v.shape[-1]
    has_initial = kv_history is not None
    with torch_device_fn.device(q.device):
        slope = ed.reshape(h)
        output, history, initial_stride, slope_stride = _prepare_prefix(
            q, k, v, slope, kv_history
        )
        if not b or not h or t <= 1:
            return output, history

        snapshots = history.shape[2]
        initial = kv_history if has_initial else history
        single = t <= _HISTORY_BLOCK
        chunk = max(16, triton.next_power_of_2(t)) if single else 64
        ns = triton.cdiv(t, chunk)
        wide = (
            not single
            and d == e == 128
            and q.is_contiguous()
            and k.is_contiguous()
            and v.is_contiguous()
        )
        qtile = min(chunk, 32)
        vtile = 128 if wide else 32
        if single:
            segments = history
        else:
            segments = torch.empty(
                (b, h, ns, d, e), dtype=torch.float32, device=q.device
            )
            _segment_summary[(ns * triton.cdiv(d, 32) * triton.cdiv(e, 64), h, b)](
                k,
                v,
                slope,
                segments,
                t,
                h,
                d,
                e,
                *k.stride(),
                *v.stride(),
                slope_stride,
                ns,
                chunk,
                32,
                64,
                num_warps=4,
                num_stages=1,
                enable_backend_opt=wide,
            )
            _prefix_scan[(triton.cdiv(d * e, 128), h, b)](
                segments,
                slope,
                initial,
                history,
                t,
                h,
                d,
                e,
                *initial_stride,
                slope_stride,
                ns,
                snapshots,
                chunk,
                has_initial,
                128,
                num_warps=4,
                num_stages=1,
            )
        _segment_output[(ns * (chunk // qtile) * triton.cdiv(e, vtile), h, b)](
            q,
            k,
            v,
            slope,
            initial,
            segments,
            output,
            history,
            t,
            h,
            d,
            e,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *initial_stride,
            slope_stride,
            ns,
            chunk,
            qtile,
            vtile,
            single,
            has_initial,
            num_warps=4,
            num_stages=1,
            enable_backend_opt=wide,
        )
    return output, history
