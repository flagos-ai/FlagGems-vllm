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

"""THead Lightning Attention with FP32 recurrent state and strided inputs."""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl

_HISTORY_BLOCK = 256
_INPUT_DTYPES = (torch.float32, torch.bfloat16)
_STATE_DTYPES = (torch.float32, torch.bfloat16)


@triton.jit
def _initial_state(
    Initial, b, h, d, v, D, E, SI: tl.constexpr, HAS_INITIAL: tl.constexpr
):
    if HAS_INITIAL:
        return tl.load(
            Initial + b * SI[0] + h * SI[1] + d[:, None] * SI[2] + v[None, :] * SI[3],
            (d[:, None] < D) & (v[None, :] < E),
            other=0,
        ).to(tl.float32)
    return tl.full((d.shape[0], v.shape[0]), 0, tl.float32)


@triton.jit
def _single_token(
    Q,
    K,
    V,
    Slope,
    Initial,
    Y,
    History,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SI: tl.constexpr,
    SS: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BV: tl.constexpr,
):
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    h, b = tl.program_id(1), tl.program_id(2).to(tl.int64)
    d = tl.arange(0, D)
    history = History + ((b * H + h) * (T + 1) * D + d[:, None]) * E + v[None, :]
    state = _initial_state(Initial, b, h, d, v, D, E, SI, HAS_INITIAL)
    tl.store(history, state, v[None, :] < E)
    if T:
        q = tl.load(Q + b * SQ[0] + h * SQ[1] + d * SQ[3]).to(tl.float32)
        k = tl.load(K + b * SK[0] + h * SK[1] + d * SK[3]).to(tl.float32)
        value = tl.load(V + b * SV[0] + h * SV[1] + v * SV[3], v < E, other=0).to(
            tl.float32
        )
        slope = tl.load(Slope + h * SS)
        state = tl.exp(-slope) * state + k[:, None] * value[None, :]
        tl.store(Y + (b * H + h) * E + v, tl.sum(q[:, None] * state, 0), v < E)
        if HAS_INITIAL:
            state = state.to(Initial.dtype.element_ty).to(tl.float32)
        tl.store(history + D * E, state, v[None, :] < E)


@triton.jit
def _chunk_summary(
    K,
    V,
    Slope,
    Initial,
    Prefix,
    History,
    T,
    NUM_CHUNKS,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SI: tl.constexpr,
    SS: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    SINGLE: tl.constexpr,
    C: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    PRECISION: tl.constexpr,
):
    chunk = tl.program_id(0)
    tile = tl.program_id(1)
    bh = tl.program_id(2).to(tl.int64)
    b, h = bh // H, bh % H
    d = tile // tl.cdiv(E, BV) * BD + tl.arange(0, BD)
    v = tile % tl.cdiv(E, BV) * BV + tl.arange(0, BV)
    r = tl.arange(0, C)
    pos = chunk * C + r
    length = tl.minimum(T - chunk * C, C)
    k = tl.load(
        K + b * SK[0] + h * SK[1] + pos[None, :] * SK[2] + d[:, None] * SK[3],
        (r[None, :] < length) & (d[:, None] < D),
        other=0,
    ).to(tl.float32)
    value = tl.load(
        V + b * SV[0] + h * SV[1] + pos[:, None] * SV[2] + v[None, :] * SV[3],
        (r[:, None] < length) & (v[None, :] < E),
        other=0,
    ).to(tl.float32)
    slope = tl.load(Slope + h * SS)
    decay = tl.exp(-slope * tl.maximum(length - 1 - r, 0))
    summary = tl.dot(k, value * decay[:, None], input_precision=PRECISION)
    offset = d[:, None] * E + v[None, :]
    mask = (d[:, None] < D) & (v[None, :] < E)
    if SINGLE:
        history = History + bh * 2 * D * E + offset
        state = _initial_state(Initial, b, h, d, v, D, E, SI, HAS_INITIAL)
        tl.store(history, state, mask)
        state = tl.exp(-slope * length) * state + summary
        if HAS_INITIAL:
            state = state.to(Initial.dtype.element_ty).to(tl.float32)
        tl.store(history + D * E, state, mask)
    else:
        tl.store(Prefix + (bh * NUM_CHUNKS + chunk) * D * E + offset, summary, mask)


@triton.jit
def _scan_chunks(
    Slope,
    Initial,
    Prefix,
    History,
    T,
    NUM_CHUNKS,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SI: tl.constexpr,
    SS: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    C: tl.constexpr,
    INTERVAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1).to(tl.int64)
    h, b = bh % H, bh // H
    mask = idx < D * E
    if HAS_INITIAL:
        state = tl.load(
            Initial + b * SI[0] + h * SI[1] + idx // E * SI[2] + idx % E * SI[3],
            mask,
            other=0,
        ).to(tl.float32)
    else:
        state = tl.full((BLOCK,), 0, tl.float32)
    slope = tl.load(Slope + h * SS)
    prefix = Prefix + bh * NUM_CHUNKS * D * E + idx
    history = History + bh * (tl.cdiv(T, INTERVAL) + 1) * D * E + idx
    chunk_decay = tl.exp(-slope * C)
    last = NUM_CHUNKS - 1
    last_decay = tl.exp(-slope * (T - last * C))
    for n in range(NUM_CHUNKS):
        ptr = prefix + n * D * E
        summary = tl.load(ptr, mask, other=0)
        # Replace each summary with the state entering its chunk.
        tl.store(ptr, state, mask)
        if n % (INTERVAL // C) == 0:
            tl.store(history + n // (INTERVAL // C) * D * E, state, mask)
        decay = tl.where(n == last, last_decay, chunk_decay)
        state = decay * state + summary
    if HAS_INITIAL:
        state = state.to(Initial.dtype.element_ty).to(tl.float32)
    tl.store(history + tl.cdiv(T, INTERVAL) * D * E, state, mask)


@triton.jit
def _chunk_output(
    Q,
    K,
    V,
    Slope,
    Initial,
    Prefix,
    Y,
    T,
    NUM_CHUNKS,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SI: tl.constexpr,
    SS: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    SINGLE: tl.constexpr,
    C: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
    PRECISION: tl.constexpr,
):
    m = tl.program_id(0)
    chunk = m // (C // BR)
    bh = tl.program_id(2).to(tl.int64)
    h, b = bh % H, bh // H
    r = m % (C // BR) * BR + tl.arange(0, BR)
    c = tl.arange(0, C)
    d = tl.arange(0, D)
    v = tl.program_id(1) * BV + tl.arange(0, BV)
    row = chunk * C + r
    col = chunk * C + c
    q = tl.load(
        Q + b * SQ[0] + h * SQ[1] + row[:, None] * SQ[2] + d[None, :] * SQ[3],
        row[:, None] < T,
        other=0,
    ).to(tl.float32)
    k = tl.load(
        K + b * SK[0] + h * SK[1] + col[None, :] * SK[2] + d[:, None] * SK[3],
        col[None, :] < T,
        other=0,
    ).to(tl.float32)
    value = tl.load(
        V + b * SV[0] + h * SV[1] + col[:, None] * SV[2] + v[None, :] * SV[3],
        (col[:, None] < T) & (v[None, :] < E),
        other=0,
    ).to(tl.float32)
    slope = tl.load(Slope + h * SS)
    age = r[:, None] - c[None, :]
    qk = tl.dot(q, k, input_precision=PRECISION)
    weights = tl.where(age >= 0, qk * tl.exp(-slope * tl.maximum(age, 0)), 0)
    out = tl.dot(weights, value, input_precision=PRECISION)
    if HAS_INITIAL or not SINGLE:
        if SINGLE:
            state = _initial_state(Initial, b, h, d, v, D, E, SI, True)
        else:
            state = tl.load(
                Prefix + ((bh * NUM_CHUNKS + chunk) * D + d[:, None]) * E + v[None, :],
                v[None, :] < E,
                other=0,
            )
        # The incoming state precedes this chunk, including its first token.
        out += (
            tl.dot(q, state, input_precision=PRECISION)
            * tl.exp(-slope * (r + 1))[:, None]
        )
    tl.store(
        Y + (bh * T + row[:, None]) * E + v[None, :],
        out,
        (row[:, None] < T) & (v[None, :] < E),
    )


@triton.jit
def _decode(
    Q,
    K,
    V,
    Cache,
    Slope,
    Slots,
    Y,
    CACHE_ROWS,
    H: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SC: tl.constexpr,
    SS: tl.constexpr,
    SL: tl.constexpr,
    BV: tl.constexpr,
):
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    h, b = tl.program_id(1), tl.program_id(2).to(tl.int64)
    slot = tl.load(Slots + b * SL).to(tl.int64)
    output = Y + (b * H + h) * D + v
    if (slot >= 0) & (slot < CACHE_ROWS):
        d = tl.arange(0, D)
        q = tl.load(Q + b * SQ[0] + h * SQ[1] + d * SQ[3]).to(tl.float32)
        k = tl.load(K + b * SK[0] + h * SK[1] + d * SK[3])
        value = tl.load(V + b * SV[0] + h * SV[1] + v * SV[3], v < D, other=0)
        slope = tl.load(Slope + h * SS)
        cache = (
            Cache + slot * SC[0] + h * SC[1] + d[:, None] * SC[2] + v[None, :] * SC[3]
        )
        state = tl.load(cache, v[None, :] < D, other=0).to(tl.float32)
        # vLLM forms the outer product before promoting it to the state dtype.
        state = tl.exp(-slope) * state + k[:, None] * value[None, :]
        tl.store(output, tl.sum(q[:, None] * state, 0), v < D)
        tl.store(cache, state, v[None, :] < D)
    else:
        tl.store(output, 0, v < D)


def _check_qkv(q, k, v, slope):
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError("expected Q/K [B,H,T,D] and V [B,H,T,E]")
    if q.device.type != "cuda" or any(x.device != q.device for x in (k, v, slope)):
        raise ValueError("Q, K, V and slope must be on the same PPU")
    _, h, _, d = q.shape
    if d not in (64, 128) or not v.shape[-1]:
        raise NotImplementedError(
            "THead Lightning Attention supports D=64 or 128 and E>0"
        )
    if q.dtype not in _INPUT_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        raise NotImplementedError("Q, K and V must have the same FP32 or BF16 dtype")
    if not h or slope.dtype != torch.float32:
        raise ValueError("expected one FP32 slope per head")
    if slope.shape in ((h,), (h, 1, 1)):
        return slope.stride(0)
    if slope.shape == (1, h, 1, 1):
        return slope.stride(1)
    raise ValueError("expected slope shape [H], [H,1,1] or [1,H,1,1]")


def _device_guard(device):
    if torch.cuda.current_device() == device.index:
        return nullcontext()
    return torch.cuda.device(device)


def lightning_attention(q, k, v, ed, block_size=256, kv_history=None):
    """Compute causal prefill output and FP32 state snapshots every 256 tokens.

    Incoming history is read-only. The final snapshot is rounded to the
    incoming state dtype before conversion to FP32, as in vLLM.
    """
    ss = _check_qkv(q, k, v, ed)
    b, h, t, d = q.shape
    e = v.shape[-1]
    if block_size != _HISTORY_BLOCK:
        raise NotImplementedError("THead Lightning Attention requires block_size=256")
    if kv_history is not None and (
        kv_history.shape != (b, h, d, e)
        or kv_history.device != q.device
        or kv_history.dtype not in _STATE_DTYPES
    ):
        raise ValueError("expected FP32 or BF16 history [B,H,D,E] on the same PPU")

    history = torch.empty(
        (b, h, triton.cdiv(t, _HISTORY_BLOCK) + 1, d, e),
        dtype=torch.float32,
        device=q.device,
    )
    out = torch.empty((b, h, t, e), dtype=q.dtype, device=q.device)
    if not b:
        return out, history

    has_initial = kv_history is not None
    si = kv_history.stride() if has_initial else (0, 0, 0, 0)
    sq, sk, sv = q.stride(), k.stride(), v.stride()
    with _device_guard(q.device):
        if t <= 1:
            _single_token[(triton.cdiv(e, 16), h, b)](
                q,
                k,
                v,
                ed,
                kv_history,
                out,
                history,
                t,
                h,
                d,
                e,
                sq,
                sk,
                sv,
                si,
                ss,
                has_initial,
                16,
                num_warps=4,
            )
            return out, history

        # Internal tiling is independent of the public 256-token history interval.
        chunk = min(64, max(16, triton.next_power_of_2(t)))
        single = t <= chunk
        chunks = triton.cdiv(t, chunk)
        prefix = (
            None
            if single
            else torch.empty(
                (b, h, chunks, d, e),
                dtype=torch.float32,
                device=q.device,
            )
        )
        precision = "bf16x3"
        _chunk_summary[(chunks, triton.cdiv(d, 32) * triton.cdiv(e, 32), b * h)](
            k,
            v,
            ed,
            kv_history,
            prefix,
            history,
            t,
            chunks,
            h,
            d,
            e,
            sk,
            sv,
            si,
            ss,
            has_initial,
            single,
            chunk,
            32,
            32,
            precision,
            num_warps=4,
        )
        if not single:
            _scan_chunks[(triton.cdiv(d * e, 256), b * h)](
                ed,
                kv_history,
                prefix,
                history,
                t,
                chunks,
                h,
                d,
                e,
                si,
                ss,
                has_initial,
                chunk,
                _HISTORY_BLOCK,
                256,
                num_warps=4,
            )
        # A shorter Q tile keeps the 64-token dot products in registers while
        # a wider V tile reuses QK for more output columns.
        rows = 16 if chunk == 64 else chunk
        value_tile = min(64 if chunk == 64 else 32, max(16, triton.next_power_of_2(e)))
        _chunk_output[(triton.cdiv(t, rows), triton.cdiv(e, value_tile), b * h)](
            q,
            k,
            v,
            ed,
            kv_history,
            prefix,
            out,
            t,
            chunks,
            h,
            d,
            e,
            sq,
            sk,
            sv,
            si,
            ss,
            has_initial,
            single,
            chunk,
            rows,
            value_tile,
            precision,
            num_warps=4,
        )
    return out, history


def lightning_attention_decode(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update one distinct cache slot per live row and return [B,H*D] output.

    Slots outside the cache range produce zero output and skip the update.
    The caller must supply a writable cache with non-overlapping elements.
    """
    ss = _check_qkv(q, k, v, slope_rate)
    b, h, t, d = q.shape
    if t != 1 or v.shape != q.shape:
        raise ValueError("expected Q, K and V [B,H,1,D] for decode")
    if (
        kv_caches.ndim != 4
        or kv_caches.shape[1:] != (h, d, d)
        or kv_caches.device != q.device
        or kv_caches.dtype not in _STATE_DTYPES
    ):
        raise ValueError("expected FP32 or BF16 cache [slots,H,D,D] on the same PPU")
    if any(
        size > 1 and stride == 0
        for size, stride in zip(kv_caches.shape, kv_caches.stride())
    ):
        raise ValueError("cache must not be broadcast")
    if (
        slot_idx.shape != (b,)
        or slot_idx.device != q.device
        or slot_idx.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected one integer slot per batch row on the same PPU")
    if BLOCK_SIZE <= 0 or BLOCK_SIZE > d or BLOCK_SIZE & (BLOCK_SIZE - 1):
        raise ValueError("BLOCK_SIZE must be a power of two within the head dimension")

    out = torch.empty((b, h * d), device=q.device, dtype=q.dtype)
    if b:
        width = min(BLOCK_SIZE, 16 if b * h < 64 else 32)
        with _device_guard(q.device):
            _decode[(triton.cdiv(d, width), h, b)](
                q,
                k,
                v,
                kv_caches,
                slope_rate,
                slot_idx,
                out,
                kv_caches.shape[0],
                h,
                d,
                q.stride(),
                k.stride(),
                v.stride(),
                kv_caches.stride(),
                ss,
                slot_idx.stride(0),
                width,
                num_warps=4,
            )
    return out
