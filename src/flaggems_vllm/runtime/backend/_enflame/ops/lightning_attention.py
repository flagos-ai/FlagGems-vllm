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

"""MiniMax Lightning Attention for Enflame GCU."""

import logging
import os

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.lightning_attention import (
    _final_snapshot,
    _prepare_prefix,
    _validate_decode,
    _validate_prefix,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_CHUNK = 64
_VALUE_TILE = 32
_STATE_TILE = 64


@triton.jit
def _chunk_summary(
    K,
    V,
    Slope,
    Partial,
    T,
    H,
    E,
    SK0,
    SK1,
    SK2,
    SK3,
    SV0,
    SV1,
    SV2,
    SV3,
    SS,
    D: tl.constexpr,
    C: tl.constexpr,
    BV: tl.constexpr,
):
    part = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    num_v_tiles = (E + BV - 1) // BV
    chunk = part // num_v_tiles
    tile = part % num_v_tiles
    row = tl.arange(0, C)
    t = chunk * C + row
    d = tl.arange(0, D)
    e = tile * BV + tl.arange(0, BV)
    t_mask = t[:, None] < T
    e_mask = e[None, :] < E

    key = tl.load(
        K + batch * SK0 + head * SK1 + t[:, None] * SK2 + d[None, :] * SK3,
        mask=t_mask,
        other=0.0,
    ).to(tl.float32)
    val = tl.load(
        V + batch * SV0 + head * SV1 + t[:, None] * SV2 + e[None, :] * SV3,
        mask=t_mask & e_mask,
        other=0.0,
    ).to(tl.float32)
    slope = tl.load(Slope + head * SS).to(tl.float32)
    length = tl.minimum(C, T - chunk * C)
    weight = tl.exp(-slope * tl.maximum(length - 1 - row, 0))
    weighted = val * weight[:, None]
    summary = tl.dot(tl.trans(key), weighted)
    num_chunks = (T + C - 1) // C
    off = ((batch * H + head) * num_chunks + chunk) * D * E
    tl.store(
        Partial + off + d[:, None] * E + e[None, :],
        summary,
        mask=e_mask,
    )


@triton.jit
def _scan_chunks(
    Partial,
    Initial,
    Slope,
    History,
    T,
    H,
    E,
    SI0,
    SI1,
    SI2,
    SI3,
    SS,
    HAS_INITIAL: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    num_v_tiles = (E + BV - 1) // BV
    d = (tile // num_v_tiles) * BD + tl.arange(0, BD)
    e = (tile % num_v_tiles) * BV + tl.arange(0, BV)
    mask = e[None, :] < E
    elem = d[:, None] * E + e[None, :]
    bh = batch * H + head
    num_chunks = (T + C - 1) // C
    chunks_per_block = 256 // C
    snapshots = (T + 255) // 256 + 1
    prefix = Partial + bh * num_chunks * D * E + elem
    hist = History + bh * snapshots * D * E + elem

    if HAS_INITIAL:
        state = tl.load(
            Initial + batch * SI0 + head * SI1 + d[:, None] * SI2 + e[None, :] * SI3,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    else:
        state = tl.zeros((BD, BV), dtype=tl.float32)

    slope = tl.load(Slope + head * SS).to(tl.float32)
    for i in range(num_chunks):
        summary = tl.load(prefix + i * D * E, mask=mask, other=0.0)
        if i % chunks_per_block == 0:
            tl.store(hist + (i // chunks_per_block) * D * E, state, mask=mask)
        tl.store(prefix + i * D * E, state, mask=mask)
        clen = tl.minimum(C, tl.maximum(T - i * C, 0))
        state = state * tl.exp(-slope * clen) + summary
    final = _final_snapshot(state, Initial, HAS_INITIAL)
    tl.store(hist + (snapshots - 1) * D * E, final, mask=mask)


@triton.jit
def _chunk_output(
    Q,
    K,
    V,
    Slope,
    Prefix,
    Output,
    History,
    T,
    H,
    E,
    SQ0,
    SQ1,
    SQ2,
    SQ3,
    SK0,
    SK1,
    SK2,
    SK3,
    SV0,
    SV1,
    SV2,
    SV3,
    SI0,
    SI1,
    SI2,
    SI3,
    SS,
    SINGLE: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
):
    part = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    num_v_tiles = (E + BV - 1) // BV
    chunk = part // num_v_tiles
    tile = part % num_v_tiles
    row = tl.arange(0, C)
    t = chunk * C + row
    e = tile * BV + tl.arange(0, BV)
    e_mask = e[None, :] < E
    bh = batch * H + head
    v = tl.load(
        V + batch * SV0 + head * SV1 + t[:, None] * SV2 + e[None, :] * SV3,
        mask=(t[:, None] < T) & e_mask,
        other=0.0,
    ).to(tl.float32)
    slope = tl.load(Slope + head * SS).to(tl.float32)
    scores = tl.zeros((C, C), dtype=tl.float32)
    cross = tl.zeros((C, BV), dtype=tl.float32)
    num_chunks = (T + C - 1) // C

    for j in tl.static_range(D // BD):
        d = j * BD + tl.arange(0, BD)
        q = tl.load(
            Q + batch * SQ0 + head * SQ1 + t[:, None] * SQ2 + d[None, :] * SQ3,
            mask=t[:, None] < T,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            K + batch * SK0 + head * SK1 + t[:, None] * SK2 + d[None, :] * SK3,
            mask=t[:, None] < T,
            other=0.0,
        ).to(tl.float32)
        scores = tl.dot(q, tl.trans(k), scores)
        elem = d[:, None] * E + e[None, :]
        if SINGLE:
            if HAS_INITIAL:
                state = tl.load(
                    Prefix
                    + batch * SI0
                    + head * SI1
                    + d[:, None] * SI2
                    + e[None, :] * SI3,
                    mask=e_mask,
                    other=0.0,
                ).to(tl.float32)
            else:
                state = tl.zeros((BD, BV), dtype=tl.float32)
            hist = History + bh * 2 * D * E + elem
            tl.store(hist, state, mask=e_mask)
            tail = tl.exp(-slope * tl.maximum(T - 1 - row, 0))
            final = tl.dot(tl.trans(k), v * tail[:, None]) + tl.exp(-slope * T) * state
            final = _final_snapshot(final, Prefix, HAS_INITIAL)
            tl.store(hist + D * E, final, mask=e_mask)
        else:
            state = tl.load(
                Prefix + (bh * num_chunks + chunk) * D * E + elem,
                mask=e_mask,
                other=0.0,
            )
        if not SINGLE or HAS_INITIAL:
            cross = tl.dot(q, state, cross)

    age = row[:, None] - row[None, :]
    causal = tl.where(age >= 0, tl.exp(-slope * tl.maximum(age, 0)) * scores, 0.0)
    y = tl.dot(causal, v) + tl.exp(-slope * (row + 1))[:, None] * cross
    tl.store(
        Output + (bh * T + t[:, None]) * E + e[None, :],
        y.to(Output.dtype.element_ty),
        mask=(t[:, None] < T) & e_mask,
    )


@triton.jit
def _decode_kernel(
    Q,
    K,
    V,
    Slope,
    Slots,
    Cache,
    Output,
    H,
    D: tl.constexpr,
    SQ0,
    SQ1,
    SQ2,
    SQ3,
    SK0,
    SK1,
    SK2,
    SK3,
    SV0,
    SV1,
    SV2,
    SV3,
    SC0,
    SC1,
    SC2,
    SC3,
    SS,
    CACHE_ROWS,
    WORD_STRIDE,
    BV: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    e = tile * BV + tl.arange(0, BV)
    e_mask = e < D
    out_ptr = Output + (batch * H + head) * D + e
    slot = tl.load(Slots + batch * WORD_STRIDE)
    d = tl.arange(0, D)
    q = tl.load(Q + batch * SQ0 + head * SQ1 + d * SQ3).to(tl.float32)
    k = tl.load(K + batch * SK0 + head * SK1 + d * SK3).to(tl.float32)
    v = tl.load(V + batch * SV0 + head * SV1 + e * SV3, mask=e_mask, other=0.0).to(
        tl.float32
    )
    decay = tl.exp(-tl.load(Slope + head * SS).to(tl.float32))

    if (slot < 0) | (slot >= CACHE_ROWS):
        tl.store(out_ptr, 0.0, mask=e_mask)
        return

    offsets = d[:, None] * SC2 + e[None, :] * SC3
    base = slot.to(tl.int64) * SC0 + head.to(tl.int64) * SC1
    cache_ptr = Cache + base + offsets
    state = tl.load(cache_ptr, mask=e_mask[None, :], other=0.0).to(tl.float32)
    state = decay * state + k[:, None] * v[None, :]
    tl.store(cache_ptr, state, mask=e_mask[None, :])
    tl.store(out_ptr, tl.sum(q[:, None] * state, axis=0), mask=e_mask)


def _slot_words(slot_idx):
    words = slot_idx.contiguous()
    if words.dtype == torch.int32:
        return words, 1
    # GCU int64 loads at the 8-byte dtype stride read neighbor-joined garbage;
    # read the low int32 word of each slot instead.
    stride = 2 if os.environ.get("TORCH_GCU_ENABLE_INT64_AND_UINT64") == "1" else 1
    return words.view(torch.int32), stride


def lightning_attention(q, k, v, ed, block_size=256, kv_history=None):
    """Return [B, H, T, E] output and the vLLM 256-token FP32 history."""
    logger.debug("GEMS_ENFLAME LIGHTNING_ATTENTION")
    _validate_prefix(q, k, v, ed, kv_history, "gcu")
    b, h, t, d = q.shape
    e = v.shape[-1]
    ed = ed.contiguous()

    with torch_device_fn.device(q.device):
        out, history, si, ss = _prepare_prefix(q, k, v, ed, kv_history)
        if not b or not h or t <= 1:
            return out, history

        num_chunks = triton.cdiv(t, _CHUNK)
        single = num_chunks == 1
        num_v_tiles = triton.cdiv(e, _VALUE_TILE)
        has_initial = kv_history is not None
        if not single:
            prefix = torch.empty(
                (b, h, num_chunks, d, e), dtype=torch.float32, device=q.device
            )
            _chunk_summary[(num_chunks * num_v_tiles, h, b)](
                k,
                v,
                ed,
                prefix,
                t,
                h,
                e,
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                ss,
                d,
                _CHUNK,
                _VALUE_TILE,
                num_warps=4,
                num_stages=1,
            )
            _scan_chunks[
                (
                    triton.cdiv(d, _STATE_TILE) * triton.cdiv(e, _STATE_TILE),
                    h,
                    b,
                )
            ](
                prefix,
                kv_history,
                ed,
                history,
                t,
                h,
                e,
                si[0],
                si[1],
                si[2],
                si[3],
                ss,
                has_initial,
                d,
                _CHUNK,
                _STATE_TILE,
                _STATE_TILE,
                num_warps=2,
                num_stages=1,
            )
            state_src = prefix
        else:
            state_src = kv_history

        _chunk_output[(num_chunks * num_v_tiles, h, b)](
            q,
            k,
            v,
            ed,
            state_src,
            out,
            history,
            t,
            h,
            e,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            si[0],
            si[1],
            si[2],
            si[3],
            ss,
            single,
            has_initial,
            d,
            _CHUNK,
            _STATE_TILE,
            _VALUE_TILE,
            num_warps=4,
            num_stages=1,
        )
    return out, history


def lightning_attention_decode(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update active slots in place and return contiguous [B, H * D] output."""
    logger.debug("GEMS_ENFLAME LIGHTNING_ATTENTION_DECODE")
    _validate_decode(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE, "gcu")
    b, h, _, d = q.shape
    if d not in (64, 128):
        raise NotImplementedError(
            f"Lightning Attention decode requires 64 or 128 head dim, got {d}"
        )
    out = torch.empty((b, h * d), dtype=q.dtype, device=q.device)
    if not b or not h:
        return out

    slope = slope_rate.contiguous()
    slots, word_stride = _slot_words(slot_idx)
    ss = slope.view(-1).stride(0)
    tile = 16 if BLOCK_SIZE <= 16 else 32
    num_warps = 1 if tile <= 16 else 2
    with torch_device_fn.device(q.device):
        _decode_kernel[(triton.cdiv(d, tile), h, b)](
            q,
            k,
            v,
            slope,
            slots,
            kv_caches,
            out,
            h,
            d,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            kv_caches.stride(0),
            kv_caches.stride(1),
            kv_caches.stride(2),
            kv_caches.stride(3),
            ss,
            kv_caches.shape[0],
            word_stride,
            tile,
            num_warps=num_warps,
        )
    return out


def _install():
    import inspect
    import sys

    pkg = sys.modules.get("flaggems_vllm.ops")
    if pkg is None:
        return
    for name, fn in (
        ("lightning_attention", lightning_attention),
        ("lightning_attention_decode", lightning_attention_decode),
    ):
        cur = getattr(pkg, name, None)
        if cur is None or inspect.ismodule(cur):
            setattr(pkg, name, fn)
    names = getattr(pkg, "__all__", None)
    if isinstance(names, list):
        for name in ("lightning_attention", "lightning_attention_decode"):
            if name not in names:
                names.append(name)


try:
    _install()
except Exception:
    pass

__all__ = ["lightning_attention", "lightning_attention_decode"]
