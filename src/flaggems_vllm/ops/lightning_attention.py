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

"""Shared MiniMax Lightning Attention state transitions for prefill and decode."""

import torch
import triton
import triton.language as tl

# vLLM Lightning Attention contract: emit one FP32 state snapshot before each
# 256-token block plus the final tail state, regardless of block_size.
_HISTORY_BLOCK = 256


@triton.jit
def _final_snapshot(state, Initial, HAS_INITIAL: tl.constexpr):
    # vLLM writes the tail to a clone of the input history, then concatenates
    # it with the FP32 block snapshots. Never round the recurrent carry.
    if HAS_INITIAL:
        state = state.to(Initial.dtype.element_ty).to(tl.float32)
    return state


@triton.jit
def _chunk_summary(
    K,
    V,
    Slope,
    Partial,
    H: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SS: tl.constexpr,
    C: tl.constexpr,
    BV: tl.constexpr,
    MATMUL: tl.constexpr = None,
):
    part = tl.program_id(0)
    head, batch = tl.program_id(1), tl.program_id(2).to(tl.int64)
    num_v_tiles: tl.constexpr = (E + BV - 1) // BV
    chunk, tile = part // num_v_tiles, part % num_v_tiles
    row = tl.arange(0, C)
    t = chunk * C + row
    d = tl.arange(0, D)
    e = tile * BV + tl.arange(0, BV)
    t_mask = t[:, None] < T
    e_mask = e[None, :] < E

    key = tl.load(
        K + batch * SK[0] + head * SK[1] + t[:, None] * SK[2] + d[None, :] * SK[3],
        mask=t_mask,
        other=0.0,
    ).to(tl.float32)
    val = tl.load(
        V + batch * SV[0] + head * SV[1] + t[:, None] * SV[2] + e[None, :] * SV[3],
        mask=t_mask & e_mask,
        other=0.0,
    ).to(tl.float32)
    slope = tl.load(Slope + head * SS).to(tl.float32)
    length = tl.minimum(C, T - chunk * C)
    # Clamp exponent on padded tail rows so 0 * exp(+large) never produces NaN.
    weight = tl.exp(-slope * tl.maximum(length - 1 - row, 0))
    weighted = val * weight[:, None]
    if MATMUL is None:
        summary = tl.dot(tl.trans(key), weighted)
    else:
        summary = MATMUL(tl.trans(key), weighted)
    num_chunks: tl.constexpr = (T + C - 1) // C
    off = ((batch * H + head) * num_chunks + chunk) * D * E
    tl.store(Partial + off + d[:, None] * E + e[None, :], summary, mask=e_mask)


@triton.jit
def _scan_chunks(
    Partial,
    Initial,
    Slope,
    History,
    H: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SI: tl.constexpr,
    SS: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    C: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
):
    tile = tl.program_id(0)
    head, batch = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    num_v_tiles: tl.constexpr = (E + BV - 1) // BV
    d = (tile // num_v_tiles) * BD + tl.arange(0, BD)
    e = (tile % num_v_tiles) * BV + tl.arange(0, BV)
    mask = e[None, :] < E
    elem = d[:, None] * E + e[None, :]
    bh = batch * H + head
    chunks: tl.constexpr = (T + C - 1) // C
    snapshots: tl.constexpr = (T + 255) // 256 + 1
    chunks_per_block: tl.constexpr = 256 // C
    prefix = Partial + bh * chunks * D * E + elem
    hist = History + bh * snapshots * D * E + elem

    if HAS_INITIAL:
        state = tl.load(
            Initial
            + batch * SI[0]
            + head * SI[1]
            + d[:, None] * SI[2]
            + e[None, :] * SI[3],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    else:
        state = tl.zeros((BD, BV), dtype=tl.float32)

    slope = tl.load(Slope + head * SS).to(tl.float32)
    for i in range(chunks):
        summary = tl.load(prefix + i * D * E, mask=mask, other=0.0)
        if i % chunks_per_block == 0:
            tl.store(hist + (i // chunks_per_block) * D * E, state, mask=mask)
        # Every chunk reads its incoming state with the same row + 1 decay.
        tl.store(prefix + i * D * E, state, mask=mask)
        state = state * tl.exp(-slope * tl.minimum(C, T - i * C)) + summary
    state = _final_snapshot(state, Initial, HAS_INITIAL)
    tl.store(hist + (snapshots - 1) * D * E, state, mask=mask)


@triton.jit
def _prefix_tiny_kernel(
    Q,
    K,
    V,
    Slope,
    Initial,
    Output,
    History,
    H: tl.constexpr,
    T: tl.constexpr,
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
    tile = tl.program_id(0)
    head, batch = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    d = tl.arange(0, D)
    e = tile * BV + tl.arange(0, BV)
    e_mask = e < E
    bh = batch * H + head
    elem = d[:, None] * E + e[None, :]

    if HAS_INITIAL:
        state = tl.load(
            Initial
            + batch * SI[0]
            + head * SI[1]
            + d[:, None] * SI[2]
            + e[None, :] * SI[3],
            mask=e_mask[None, :],
            other=0.0,
        ).to(tl.float32)
    else:
        state = tl.zeros((D, BV), dtype=tl.float32)

    if T == 0:
        tl.store(History + bh * D * E + elem, state, mask=e_mask[None, :])
        return

    hist_ptr = History + bh * 2 * D * E + elem
    tl.store(hist_ptr, state, mask=e_mask[None, :])
    q = tl.load(Q + batch * SQ[0] + head * SQ[1] + d * SQ[3]).to(tl.float32)
    k = tl.load(K + batch * SK[0] + head * SK[1] + d * SK[3]).to(tl.float32)
    v = tl.load(
        V + batch * SV[0] + head * SV[1] + e * SV[3], mask=e_mask, other=0.0
    ).to(tl.float32)
    decay = tl.exp(-tl.load(Slope + head * SS).to(tl.float32))
    state = decay * state + k[:, None] * v[None, :]
    tl.store(Output + bh * E + e, tl.sum(q[:, None] * state, axis=0), mask=e_mask)
    final = _final_snapshot(state, Initial, HAS_INITIAL)
    tl.store(hist_ptr + D * E, final, mask=e_mask[None, :])


@triton.jit
def _decode_kernel(
    Q,
    K,
    V,
    Slope,
    Slots,
    Cache,
    Output,
    H: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SC: tl.constexpr,
    SS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    BV: tl.constexpr,
    LAYOUT: tl.constexpr = None,
    SET_LAYOUT: tl.constexpr = None,
):
    tile = tl.program_id(0)
    head, batch = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    e = tile * BV + tl.arange(0, BV)
    e_mask = e < D
    out_ptr = Output + (batch * H + head) * D + e
    # Load the independent vectors while the slot lookup is in flight.
    slot = tl.load(Slots + batch * SLOT_STRIDE).to(tl.int64)
    d = tl.arange(0, D)
    q = tl.load(Q + batch * SQ[0] + head * SQ[1] + d * SQ[3]).to(tl.float32)
    k = tl.load(K + batch * SK[0] + head * SK[1] + d * SK[3]).to(tl.float32)
    v = tl.load(
        V + batch * SV[0] + head * SV[1] + e * SV[3], mask=e_mask, other=0.0
    ).to(tl.float32)
    decay = tl.exp(-tl.load(Slope + head * SS).to(tl.float32))

    if (slot < 0) | (slot >= CACHE_ROWS):
        tl.store(out_ptr, 0.0, mask=e_mask)
        return

    offsets = d[:, None] * SC[2] + e[None, :] * SC[3]
    if LAYOUT is not None:
        offsets = SET_LAYOUT(offsets, LAYOUT)
    cache_ptr = Cache + slot * SC[0] + head * SC[1] + offsets

    state = tl.load(cache_ptr, mask=e_mask[None, :], other=0.0).to(tl.float32)
    state = decay * state + k[:, None] * v[None, :]
    tl.store(cache_ptr, state, mask=e_mask[None, :])
    tl.store(out_ptr, tl.sum(q[:, None] * state, axis=0), mask=e_mask)


def _validate_prefix(q, k, v, ed, kv_history, device_type):
    if q.ndim != 4 or q.shape != k.shape or v.ndim != 4 or q.shape[:3] != v.shape[:3]:
        raise ValueError("expected q, k, v in [batch, heads, tokens, features] layout")
    b, h, t, d = q.shape
    e = v.shape[-1]
    if d not in (64, 128):
        raise NotImplementedError(
            "Lightning Attention prefill requires query width 64 or 128"
        )
    if e < 1:
        raise ValueError("Lightning Attention prefill requires positive value width")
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
    if q.device.type != device_type or any(x.device != q.device for x in tensors):
        raise ValueError(f"all inputs must be on the same {device_type} device")


def _validate_decode(q, k, v, kv_caches, slope_rate, slot_idx, block_size, device_type):
    if q.ndim != 4 or q.shape[2] != 1 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("decode expects matching [batch, heads, 1, dim] q, k and v")
    batch, heads, _, dim = q.shape
    if kv_caches.ndim != 4 or kv_caches.shape[1:] != (heads, dim, dim):
        raise ValueError("cache must have shape [slots, heads, dim, dim]")
    if slot_idx.ndim != 1 or slot_idx.numel() != batch or slope_rate.numel() != heads:
        raise ValueError("decode requires one slot per sequence and one slope per head")
    if any(x.device != q.device for x in (k, v, kv_caches, slope_rate, slot_idx)):
        raise ValueError("decode tensors must share a device")
    if q.device.type != device_type:
        raise NotImplementedError(f"Lightning Attention decode requires {device_type}")
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if any(x.dtype not in supported for x in (q, k, v, kv_caches, slope_rate)):
        raise NotImplementedError("decode supports float16, bfloat16 and float32")
    if slot_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError("slot indices must be int32 or int64")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if dim > 512:
        raise NotImplementedError(
            "Lightning Attention decode supports head dimensions up to 512"
        )


def _allocate_prefix(q, v):
    """Allocate output and the shared FP32 snapshot layout for all backends."""
    b, h, t, d = q.shape
    e = v.shape[-1]
    y = torch.empty((b, h, t, e), dtype=q.dtype, device=q.device)
    hist = torch.empty(
        (b, h, triton.cdiv(t, _HISTORY_BLOCK) + 1, d, e),
        dtype=torch.float32,
        device=q.device,
    )
    return y, hist


def _prepare_prefix(q, k, v, ed, kv_history):
    """Allocate the output and history, completing empty and one-token prefixes."""
    b, h, t, d = q.shape
    e = v.shape[-1]
    if d not in (64, 128):
        raise NotImplementedError(
            f"Lightning Attention supports head dim 64 or 128, got {d}"
        )

    has_initial = kv_history is not None
    y, hist = _allocate_prefix(q, v)
    si = kv_history.stride() if has_initial else (0, 0, 0, 0)
    ss = ed.view(-1).stride(0)

    if t <= 1 and b and h:
        tiny_bv = 16
        _prefix_tiny_kernel[(triton.cdiv(e, tiny_bv), h, b)](
            q,
            k,
            v,
            ed,
            kv_history,
            y,
            hist,
            h,
            t,
            d,
            e,
            q.stride(),
            k.stride(),
            v.stride(),
            si,
            ss,
            has_initial,
            tiny_bv,
            num_warps=4,
        )
    return y, hist, si, ss


def _launch_decode(
    q,
    k,
    v,
    kv_caches,
    slope_rate,
    slot_idx,
    tile,
    num_warps,
    layout=None,
    set_layout=None,
):
    """Launch the strided decode kernel inside the backend's device guard."""
    b, h, _, d = q.shape
    out = torch.empty((b, h * d), dtype=q.dtype, device=q.device)
    if b and h:
        _decode_kernel[(triton.cdiv(d, tile), h, b)](
            q,
            k,
            v,
            slope_rate,
            slot_idx,
            kv_caches,
            out,
            h,
            d,
            q.stride(),
            k.stride(),
            v.stride(),
            kv_caches.stride(),
            slope_rate.view(-1).stride(0),
            slot_idx.stride(0),
            kv_caches.shape[0],
            tile,
            layout,
            set_layout,
            num_warps=num_warps,
        )
    return out
