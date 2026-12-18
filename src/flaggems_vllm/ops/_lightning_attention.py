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
    part, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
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
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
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
    boundary_state = state
    decay = tl.exp(-slope)
    for i in range(chunks):
        summary = tl.load(prefix + i * D * E, mask=mask, other=0.0)
        pos = (i % chunks_per_block) * C
        if pos == 0:
            boundary_state = state
            carry = state
            tl.store(hist + (i // chunks_per_block) * D * E, state, mask=mask)
        else:
            # vLLM's 256-token block contract applies exp(-slope * r) (r=0 at block
            # start) to the previous block's state, while intra-block prior chunks
            # carry an extra decay step exp(-slope). Fold both into one carry matrix.
            carry = (
                decay * state + ((1.0 - decay) * tl.exp(-slope * pos)) * boundary_state
            )
        tl.store(prefix + i * D * E, carry, mask=mask)
        state = state * tl.exp(-slope * tl.minimum(C, T - i * C)) + summary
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
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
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
    kv = k[:, None] * v[None, :]
    # At block start (r = 0), vLLM's prefix read uses exp(-slope * 0) = 1 on state.
    tl.store(
        Output + bh * E + e, tl.sum(q[:, None] * (state + kv), axis=0), mask=e_mask
    )
    decay = tl.exp(-tl.load(Slope + head * SS).to(tl.float32))
    tl.store(hist_ptr + D * E, decay * state + kv, mask=e_mask[None, :])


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
    BV: tl.constexpr,
    LAYOUT: tl.constexpr = None,
    SET_LAYOUT: tl.constexpr = None,
):
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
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

    if slot < 0:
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


def _prepare_prefix(q, k, v, ed, kv_history):
    """Allocate the output and history, completing empty and one-token prefixes."""
    b, h, t, d = q.shape
    e = v.shape[-1]
    if d not in (64, 128):
        raise NotImplementedError(
            f"Lightning Attention supports head dim 64 or 128, got {d}"
        )

    has_initial = kv_history is not None
    y = torch.empty((b, h, t, e), dtype=q.dtype, device=q.device)
    hist = torch.empty(
        (b, h, triton.cdiv(t, _HISTORY_BLOCK) + 1, d, e),
        dtype=torch.float32,
        device=q.device,
    )
    si = kv_history.stride() if has_initial else (0, 0, 0, 0)
    ss = ed.view(-1).stride(0)

    if t <= 1:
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
