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

"""Single-token Lightning Attention on Hygon."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn


@triton.jit
def _decode(
    Q,
    K,
    V,
    Cache,
    Slope,
    Slots,
    Out,
    D: tl.constexpr,
    H: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    CS: tl.constexpr,
    SS: tl.constexpr,
    IS: tl.constexpr,
):
    # A program owns complete reduction rows for a disjoint set of output columns.
    tile = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    slot = tl.load(Slots + batch * IS).to(tl.int64)
    if slot < 0:
        return

    # Keep the lane order contiguous across each cache row, then reduce rows.
    linear = tl.arange(0, ROWS * COLS)
    row = linear // COLS
    col = tile * COLS + linear % COLS
    if D * QS[3] >= 2**31 or D * KS[3] >= 2**31 or D * CS[2] >= 2**31:
        row = row.to(tl.int64)
    if D * VS[3] >= 2**31 or D * CS[3] >= 2**31:
        col = col.to(tl.int64)
    q = tl.load(Q + batch * QS[0] + head * QS[1] + row * QS[3], row < D, 0)
    k = tl.load(K + batch * KS[0] + head * KS[1] + row * KS[3], row < D, 0)
    v = tl.load(V + batch * VS[0] + head * VS[1] + col * VS[3], col < D, 0)
    ratio = tl.exp(-tl.load(Slope + head * SS).to(tl.float32))

    cache = Cache + slot * CS[0] + head * CS[1]
    ptr = cache + row * CS[2] + col * CS[3]
    mask = (row < D) & (col < D)
    state = k * v + ratio * tl.load(ptr, mask, 0)
    tl.store(ptr, state, mask)
    out = tl.sum(tl.reshape(q.to(tl.float32) * state, (ROWS, COLS)), 0)
    cols = tile * COLS + tl.arange(0, COLS)
    tl.store(Out + (batch * H + head) * D + cols, out, cols < D)


def linear_decode_forward_triton(
    q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32
):
    """Update selected cache slots in-place and return [batch, heads * dim]."""
    batch, heads, tokens, dim = q.shape
    if tokens != 1 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("decode expects matching [batch, heads, 1, dim] q, k and v")
    if kv_caches.ndim != 4 or kv_caches.shape[1:] != (heads, dim, dim):
        raise ValueError("cache must have shape [slots, heads, dim, dim]")
    if slot_idx.ndim != 1 or slot_idx.numel() != batch or slope_rate.numel() != heads:
        raise ValueError("decode requires one slot per sequence and one slope per head")
    if any(x.device != q.device for x in (k, v, kv_caches, slope_rate, slot_idx)):
        raise ValueError("decode tensors must share a device")
    if q.device.type != "cuda":
        raise NotImplementedError("Hygon decode requires an accelerator")
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if any(x.dtype not in supported for x in (q, k, v, kv_caches, slope_rate)):
        raise NotImplementedError("decode supports float16, bfloat16 and float32")
    if slot_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError("slot indices must be int32 or int64")
    if BLOCK_SIZE <= 0:
        raise ValueError("BLOCK_SIZE must be positive")
    if dim > 512:
        raise NotImplementedError("Hygon decode supports head dimensions up to 512")
    output = torch.empty((batch, heads * dim), device=q.device, dtype=q.dtype)
    if batch == 0 or heads == 0 or dim == 0:
        return output
    # Singleton dimensions in vLLM's slope tensor do not affect addressing.
    slope = slope_rate.view(-1)
    # Narrow column tiles expose more concurrent work for small decode batches.
    # Larger tiles improve cache-line utilization once enough heads are active.
    if batch * heads <= 8:
        cols, warps = 8, 4
    elif batch * heads <= 16:
        cols, warps = 16, 1
    elif batch * heads <= 40:
        cols, warps = 32, 1
    elif batch * heads <= 80:
        cols, warps = 32, 2
    elif batch * heads <= 512:
        cols, warps = 64, 4
    else:
        cols, warps = 128, 4
    with torch_device_fn.device(q.device):
        _decode[(triton.cdiv(dim, cols), heads, batch)](
            q,
            k,
            v,
            kv_caches,
            slope,
            slot_idx,
            output,
            dim,
            heads,
            triton.next_power_of_2(dim),
            cols,
            q.stride(),
            k.stride(),
            v.stride(),
            kv_caches.stride(),
            slope.stride(0),
            slot_idx.stride(0),
            num_warps=warps,
        )
    return output
