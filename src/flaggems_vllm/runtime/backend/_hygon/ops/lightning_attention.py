# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.lightning_attention import (
    _final_snapshot,
    _prepare_prefix,
    _validate_prefix,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _block_state(
    K,
    V,
    S,
    INITIAL,
    UPDATES,
    HISTORY,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    NB: tl.constexpr,
    CHUNK: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BE: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
):
    bh = tl.program_id(2).to(tl.int64)
    block = tl.program_id(1)
    tile = tl.program_id(0)
    dk = tile // tl.cdiv(E, BE) * BD + tl.arange(0, BD)
    dv = tile % tl.cdiv(E, BE) * BE + tl.arange(0, BE)
    slope = tl.load(S + bh % H).to(tl.float32)
    count = tl.minimum(T - block * CHUNK, CHUNK)
    state = tl.full((BD, BE), 0, tl.float32)
    for step in range(tl.cdiv(count, BT)):
        pos = step * BT + tl.arange(0, BT)
        row = bh * T + block * CHUNK + pos
        key = tl.load(K + row[None, :] * D + dk[:, None], pos[None, :] < count, 0)
        value = tl.load(
            V + row[:, None] * E + dv[None, :],
            (pos[:, None] < count) & (dv[None, :] < E),
            0,
        )
        weight = tl.exp(-slope * tl.maximum(count - 1 - pos, 0))
        state += tl.dot(key.to(tl.float32) * weight[None, :], value.to(tl.float32))
    offset = dk[:, None].to(tl.int64) * E + dv[None, :]
    if NB == 1:
        if HAS_INITIAL:
            prev = tl.load(INITIAL + bh * D * E + offset, dv[None, :] < E, 0).to(
                tl.float32
            )
        else:
            prev = tl.full((BD, BE), 0, tl.float32)
        out = HISTORY + bh * 2 * D * E + offset
        tl.store(out, prev, dv[None, :] < E)
        state += tl.exp(-slope * count) * prev
        tl.store(
            out + D * E, _final_snapshot(state, INITIAL, HAS_INITIAL), dv[None, :] < E
        )
    else:
        tl.store(
            UPDATES + (bh * tl.cdiv(T, CHUNK) + block) * D * E + offset,
            state,
            dv[None, :] < E,
        )


@triton.jit
def _prefix_state(
    UPDATES,
    INITIAL,
    HISTORY,
    S,
    T,
    H: tl.constexpr,
    DE: tl.constexpr,
    NB: tl.constexpr,
    CHUNK: tl.constexpr,
    B: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
):
    bh = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    if HAS_INITIAL:
        state = tl.load(INITIAL + bh * DE + col, col < DE, 0).to(tl.float32)
    else:
        state = tl.full((B,), 0, tl.float32)
    slope = tl.load(S + bh % H).to(tl.float32)
    updates = UPDATES + bh * tl.cdiv(T, CHUNK) * DE + col
    out = HISTORY + bh * (NB + 1) * DE + col
    for block in range(NB):
        # Promote before multiplying: a snapshot buffer can exceed 2**31 elements.
        block_offset = block.to(tl.int64) * DE
        tl.store(out + block_offset, state, col < DE)
        add = tl.load(updates + block_offset * (256 // CHUNK), col < DE, 0)
        for j in tl.static_range(1, 256 // CHUNK):
            left = T - block * 256 - j * CHUNK
            term = tl.load(
                updates + block_offset * (256 // CHUNK) + j * DE,
                (col < DE) & (left > 0),
                0,
            )
            add = tl.exp(-slope * tl.maximum(0, tl.minimum(left, CHUNK))) * add + term
        state = tl.exp(-slope * tl.minimum(256, T - block * 256)) * state + add
    tl.store(out + NB * DE, _final_snapshot(state, INITIAL, HAS_INITIAL), col < DE)


@triton.jit
def _prefill_output(
    Q,
    K,
    V,
    S,
    HISTORY,
    UPDATES,
    OUT,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    NB: tl.constexpr,
    CHUNK: tl.constexpr,
    BT: tl.constexpr,
    BE: tl.constexpr,
):
    bh = tl.program_id(2).to(tl.int64)
    tile = tl.program_id(0)
    block = tile // (256 // BT)
    segment = tile % (256 // BT) // (CHUNK // BT)
    sub = tile % (CHUNK // BT)
    pos = sub * BT + tl.arange(0, BT)
    dk = tl.arange(0, D)
    dv = tl.program_id(1) * BE + tl.arange(0, BE)
    row = bh * T + block * 256 + segment * CHUNK
    q = tl.load(
        Q + (row + pos[:, None]) * D + dk[None, :],
        block * 256 + segment * CHUNK + pos[:, None] < T,
        0,
    ).to(tl.float32)
    kv_offset = dk[:, None].to(tl.int64) * E + dv[None, :]
    prev = tl.load(
        HISTORY + (bh * (NB + 1) + block) * D * E + kv_offset,
        dv[None, :] < E,
        0,
    )
    slope = tl.load(S + bh % H).to(tl.float32)
    # Reconstruct the state immediately before this segment. Its first
    # query decays all previous contributions once (vLLM #61735).
    if CHUNK != 256:
        prev *= tl.exp(-slope * (segment * CHUNK))
        for j in range(segment):
            base = (bh * tl.cdiv(T, CHUNK) + block * (256 // CHUNK) + j) * D * E
            add = tl.load(UPDATES + base + kv_offset, dv[None, :] < E, 0)
            prev += tl.exp(-slope * ((segment - 1 - j) * CHUNK)) * add
    total = tl.dot(q, prev) * tl.exp(-slope * (pos + 1))[:, None]
    for j in range(sub + 1):
        other = j * BT + tl.arange(0, BT)
        k = tl.load(
            K + (row + other[None, :]) * D + dk[:, None],
            block * 256 + segment * CHUNK + other[None, :] < T,
            0,
        ).to(tl.float32)
        v = tl.load(
            V + (row + other[:, None]) * E + dv[None, :],
            (block * 256 + segment * CHUNK + other[:, None] < T) & (dv[None, :] < E),
            0,
        ).to(tl.float32)
        delta = pos[:, None] - other[None, :]
        weight = tl.exp(tl.where(delta >= 0, -slope * delta, -float("inf")))
        total += tl.dot(tl.dot(q, k) * weight, v)
    tl.store(
        OUT + (row + pos[:, None]) * E + dv[None, :],
        total,
        (block * 256 + segment * CHUNK + pos[:, None] < T) & (dv[None, :] < E),
    )


def lightning_attention(q, k, v, ed, block_size=256, kv_history=None):
    """vLLM MiniMax prefill with a history snapshot per 256 tokens.

    Like vLLM v0.24.0, the block_size argument does not change this interval.
    """
    logger.debug("GEMS_HYGON LIGHTNING_ATTENTION")
    _validate_prefix(q, k, v, ed, kv_history, "cuda")
    b, h, t, d = q.shape
    e = v.shape[-1]
    ed = ed.contiguous()
    with torch_device_fn.device(q.device):
        output, history, _, _ = _prepare_prefix(q, k, v, ed, kv_history)
        if not b or not h or t <= 1:
            return output, history
        nb = history.shape[2] - 1
        q, k, v = (x.contiguous() for x in (q, k, v))
        initial = kv_history.contiguous() if kv_history is not None else history
        # Separate the long-sequence KV updates into half blocks so each query
        # attends directly to at most 128 tokens, in full FP32 precision.
        chunk, state_tile, output_tile = (128, 64, 128) if t >= 2048 else (256, 32, 64)
        segments = triton.cdiv(t, chunk)
        updates = (
            torch.empty((b, h, segments, d, e), dtype=torch.float32, device=q.device)
            if nb > 1
            else history
        )
        _block_state[
            (triton.cdiv(d, state_tile) * triton.cdiv(e, state_tile), segments, b * h)
        ](
            k,
            v,
            ed,
            initial,
            updates,
            history,
            t,
            h,
            d,
            e,
            nb,
            chunk,
            32,
            state_tile,
            state_tile,
            kv_history is not None,
        )
        if nb > 1:
            _prefix_state[(triton.cdiv(d * e, 256), b * h)](
                updates,
                initial,
                history,
                ed,
                t,
                h,
                d * e,
                nb,
                chunk,
                256,
                kv_history is not None,
            )
        _prefill_output[(triton.cdiv(t, 32), triton.cdiv(e, output_tile), b * h)](
            q,
            k,
            v,
            ed,
            history,
            updates,
            output,
            t,
            h,
            d,
            e,
            nb,
            chunk,
            32,
            output_tile,
        )
    return output, history
