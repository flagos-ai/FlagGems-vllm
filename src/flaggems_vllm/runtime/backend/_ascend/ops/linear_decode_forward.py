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
def _decode_state_columns(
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
    TILES: tl.constexpr,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr,
    C_STRIDES: tl.constexpr,
    S_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // (H * TILES)
    head = (pid // TILES) % H
    col = (pid % TILES) * BV + tl.arange(0, BV)
    row = tl.arange(0, BD)
    slot = tl.load(Slots + batch * SLOT_STRIDE).to(tl.int64)
    out = Out + (batch * H + head) * D + col
    if (slot >= 0) & (slot < CACHE_ROWS):
        q = tl.load(
            Q + batch * Q_STRIDES[0] + head * Q_STRIDES[1] + row * Q_STRIDES[3],
            row < D,
            0,
        ).to(tl.float32)
        k = tl.load(
            K + batch * K_STRIDES[0] + head * K_STRIDES[1] + row * K_STRIDES[3],
            row < D,
            0,
        ).to(tl.float32)
        v = tl.load(
            V + batch * V_STRIDES[0] + head * V_STRIDES[1] + col * V_STRIDES[3],
            col < D,
            0,
        ).to(tl.float32)
        decay = tl.exp(-tl.load(Slope + head * S_STRIDE).to(tl.float32))
        ptr = (
            Cache
            + slot * C_STRIDES[0]
            + head * C_STRIDES[1]
            + row[:, None] * C_STRIDES[2]
            + col[None, :] * C_STRIDES[3]
        )
        mask = (row[:, None] < D) & (col[None, :] < D)
        old = tl.load(ptr, mask, 0).to(tl.float32)
        updated = decay * old + k[:, None] * v[None, :]
        output = tl.sum(q[:, None] * updated, axis=0)
        tl.store(ptr, updated, mask)
        tl.store(out, output, col < D)
    else:
        tl.store(out, 0, col < D)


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
        # This is a schedule choice; BLOCK_SIZE is the vLLM API argument.
        width = 32 if b * h <= 256 else 64
        tiles = triton.cdiv(d, width)
        # All supported slope layouts have a single head axis. Pass its stride
        # directly to avoid a Torch view operation on the Decode hot path.
        if slope_rate.shape in ((h,), (h, 1, 1)):
            slope_stride = slope_rate.stride(0)
        elif slope_rate.shape == (1, h, 1, 1):
            slope_stride = slope_rate.stride(1)
        else:
            raise ValueError("expected slope shape [H], [H,1,1], or [1,H,1,1]")
        with _device_guard(q.device):
            _decode_state_columns[(b * h * tiles,)](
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
                tiles,
                q.stride(),
                k.stride(),
                v.stride(),
                kv_caches.stride(),
                slope_stride,
                slot_idx.stride(0),
                d,
                width,
            )
    return out
