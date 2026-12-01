# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn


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
    STATE_TYPE: tl.constexpr,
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
    offset = dk[:, None] * E + dv[None, :]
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
        tl.store(out + D * E, state.to(STATE_TYPE).to(tl.float32), dv[None, :] < E)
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
    STATE_TYPE: tl.constexpr,
):
    bh = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0) * B + tl.arange(0, B)
    if HAS_INITIAL:
        state = tl.load(INITIAL + bh * DE + col, col < DE, 0).to(tl.float32)
    else:
        state = tl.full((B,), 0, tl.float32)
    slope = tl.load(S + bh % H).to(tl.float32)
    updates = UPDATES + bh * tl.cdiv(T, CHUNK) * DE + col
    out = HISTORY + bh * (NB + 1) * DE + col
    for block in range(NB):
        tl.store(out + block * DE, state, col < DE)
        add = tl.load(updates + block * (256 // CHUNK) * DE, col < DE, 0)
        for j in tl.static_range(1, 256 // CHUNK):
            left = T - block * 256 - j * CHUNK
            term = tl.load(
                updates + (block * (256 // CHUNK) + j) * DE, (col < DE) & (left > 0), 0
            )
            add = tl.exp(-slope * tl.maximum(0, tl.minimum(left, CHUNK))) * add + term
        state = tl.exp(-slope * tl.minimum(256, T - block * 256)) * state + add
    tl.store(out + NB * DE, state.to(STATE_TYPE).to(tl.float32), col < DE)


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
    prev = tl.load(
        HISTORY + (bh * (NB + 1) + block) * D * E + dk[:, None] * E + dv[None, :],
        dv[None, :] < E,
        0,
    )
    slope = tl.load(S + bh % H).to(tl.float32)
    # At an internal segment boundary, the last KV update is one token old.
    # The snapshot at the public 256-token boundary starts at age zero.
    if CHUNK != 256:
        prev *= tl.exp(-slope * (segment * CHUNK))
        for j in range(segment):
            base = (bh * tl.cdiv(T, CHUNK) + block * (256 // CHUNK) + j) * D * E
            add = tl.load(
                UPDATES + base + dk[:, None] * E + dv[None, :], dv[None, :] < E, 0
            )
            prev += tl.exp(-slope * ((segment - 1 - j) * CHUNK + 1)) * add
    total = tl.dot(q, prev) * tl.exp(-slope * pos)[:, None]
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
    if q.ndim != 4 or q.shape != k.shape or v.ndim != 4 or q.shape[:3] != v.shape[:3]:
        raise ValueError("expected q, k, v in [batch, heads, tokens, features] layout")
    b, h, t, d = q.shape
    e = v.shape[-1]
    if d not in (64, 128) or e < 1:
        raise ValueError(
            "Hygon prefill requires query width 64 or 128 and positive value width"
        )
    types = (torch.float32, torch.float16, torch.bfloat16)
    if q.dtype not in types or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q, k, v must have matching FP16, BF16 or FP32 dtype")
    if ed.numel() != h or ed.dtype not in types:
        raise ValueError("expected one floating-point decay rate per head")
    if kv_history is not None and (
        kv_history.shape != (b, h, d, e) or kv_history.dtype not in types
    ):
        raise ValueError(
            "expected a floating-point history with shape [batch, heads, d, e]"
        )
    tensors = (k, v, ed) if kv_history is None else (k, v, ed, kv_history)
    if q.device.type != "cuda" or any(x.device != q.device for x in tensors):
        raise ValueError("all inputs must be on the same Hygon device")
    nb = triton.cdiv(t, 256)
    output = torch.empty((b, h, t, e), dtype=q.dtype, device=q.device)
    if not t and kv_history is None:
        history = torch.zeros((b, h, 1, d, e), dtype=torch.float32, device=q.device)
        return output, history
    history = torch.empty((b, h, nb + 1, d, e), dtype=torch.float32, device=q.device)
    if not b or not h:
        return output, history
    if not t:
        history[:, :, 0].copy_(kv_history)
        return output, history
    q, k, v, ed = (x.contiguous() for x in (q, k, v, ed))
    initial = kv_history.contiguous() if kv_history is not None else history
    state_type = {
        torch.float32: tl.float32,
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
    }[initial.dtype]
    # Separate the long-sequence KV updates into half blocks so each query
    # attends directly to at most 128 tokens, in full FP32 precision.
    chunk = 128 if t >= 2048 else 256
    segments = triton.cdiv(t, chunk)
    state_tile = 64 if t >= 2048 else 32
    output_tile = 128 if t >= 2048 else 64
    updates = (
        torch.empty((b, h, segments, d, e), dtype=torch.float32, device=q.device)
        if nb > 1
        else history
    )
    with torch_device_fn.device(q.device):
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
            state_type,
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
                state_type,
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
