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

"""Shared validation, recurrent cache update and launch for single-token decode."""

import torch
import triton
import triton.language as tl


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
