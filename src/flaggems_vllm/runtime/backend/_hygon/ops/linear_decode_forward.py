# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.linear_decode_forward import _validate_decode
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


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
    CACHE_ROWS: tl.constexpr,
):
    # A program owns complete reduction rows for a disjoint set of output columns.
    tile = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    cols = tile * COLS + tl.arange(0, COLS)
    output = Out + (batch * H + head) * D + cols
    slot = tl.load(Slots + batch * IS).to(tl.int64)
    if (slot < 0) | (slot >= CACHE_ROWS):
        tl.store(output, 0, cols < D)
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
    state = k.to(tl.float32) * v.to(tl.float32) + ratio * tl.load(ptr, mask, 0)
    tl.store(ptr, state, mask)
    out = tl.sum(tl.reshape(q.to(tl.float32) * state, (ROWS, COLS)), 0)
    tl.store(output, out, cols < D)


def linear_decode_forward(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update distinct live cache slots in-place and return [batch, heads * dim].

    Slots outside the cache range return zeros without updating the cache.
    BLOCK_SIZE is accepted for vLLM compatibility.
    """
    logger.debug("GEMS_HYGON LINEAR_DECODE_FORWARD")
    _validate_decode(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE, "cuda")
    batch, heads, _, dim = q.shape
    output = torch.empty((batch, heads * dim), device=q.device, dtype=q.dtype)
    if batch == 0 or heads == 0 or dim == 0:
        return output
    # Singleton dimensions in vLLM's slope tensor do not affect addressing.
    slope = slope_rate.reshape(-1)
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
            kv_caches.size(0),
            num_warps=warps,
        )
    return output
