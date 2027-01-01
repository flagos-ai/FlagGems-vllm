# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-token Lightning Attention decode on Ascend."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend.ops.lightning_attention import (
    _STATE_DTYPES,
    _check_qkv,
    _device_guard,
)

logger = logging.getLogger(__name__)


@triton.jit
def _decode_state_heads(
    Q,
    K,
    V,
    Cache,
    Slope,
    Slots,
    Out,
    CACHE_ROWS,
    H: tl.constexpr,
    D: tl.constexpr,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr,
    C_STRIDES: tl.constexpr,
    S_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
):
    # One program owns a head. Stream the state in two half-height tiles
    # so each transfer spans full rows without exceeding the Ascend UB.
    HALF: tl.constexpr = D // 2
    pid = tl.program_id(0)
    batch = pid // H
    head = pid % H
    col = tl.arange(0, D)
    slot = tl.load(Slots + batch * SLOT_STRIDE).to(tl.int64)
    v = tl.load(V + batch * V_STRIDES[0] + head * V_STRIDES[1] + col * V_STRIDES[3])
    decay = tl.exp(-tl.load(Slope + head * S_STRIDE))
    out = Out + pid * D + col
    if (slot >= 0) & (slot < CACHE_ROWS):
        state = Cache + slot * C_STRIDES[0] + head * C_STRIDES[1]
        acc = tl.full((HALF, D), 0.0, tl.float32)
        for start in tl.static_range(0, D, HALF):
            row = start + tl.arange(0, HALF)
            q = tl.load(
                Q + batch * Q_STRIDES[0] + head * Q_STRIDES[1] + row * Q_STRIDES[3]
            )
            k = tl.load(
                K + batch * K_STRIDES[0] + head * K_STRIDES[1] + row * K_STRIDES[3]
            )
            ptr = state + row[:, None] * C_STRIDES[2] + col[None, :] * C_STRIDES[3]
            old = tl.load(ptr).to(tl.float32)
            updated = decay * old + k[:, None] * v[None, :]
            # Fold the two halves in FP32 before rounding the persistent state.
            acc += q[:, None] * updated
            tl.store(ptr, updated)
        tl.store(out, tl.sum(acc, axis=0))
    else:
        tl.store(out, 0)


def linear_decode_forward(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update distinct active cache slots in place and return [B,H*D].

    Negative slots write zero output without touching the cache. As in vLLM,
    callers must give each live batch row a distinct slot.
    """
    logger.debug("GEMS_ASCEND LINEAR_DECODE_FORWARD")
    _check_qkv(q, k, v, slope_rate)
    b, h, t, d = q.shape
    if t != 1 or kv_caches.ndim != 4 or kv_caches.shape[1:] != (h, d, d):
        raise ValueError("expected one token and [slots,H,D,D] cache")
    if (
        kv_caches.device != q.device
        or slot_idx.device != q.device
        or kv_caches.dtype not in _STATE_DTYPES
        or slot_idx.shape != (b,)
        or slot_idx.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "expected BF16/FP32 cache and one integer slot per row on the same NPU"
        )
    if BLOCK_SIZE != 32:
        raise NotImplementedError("Ascend Lightning Decode requires BLOCK_SIZE=32")
    out = torch.empty((b, h * d), dtype=q.dtype, device=q.device)
    if b:
        # All supported slope layouts have a single head axis. Pass its stride
        # directly to avoid a Torch view operation on the Decode hot path.
        if slope_rate.shape in ((h,), (h, 1, 1)):
            slope_stride = slope_rate.stride(0)
        elif slope_rate.shape == (1, h, 1, 1):
            slope_stride = slope_rate.stride(1)
        else:
            raise ValueError("expected slope shape [H], [H,1,1], or [1,H,1,1]")
        with _device_guard(q.device):
            _decode_state_heads[(b * h,)](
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
                slope_stride,
                slot_idx.stride(0),
            )
    return out
