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

"""Single-token Lightning Attention decode on THead."""

import logging

import torch

from flaggems_vllm.ops.linear_decode_forward import _launch_decode
from flaggems_vllm.runtime.backend._thead.ops.lightning_attention import (
    _STATE_DTYPES,
    _check_qkv,
    _device_guard,
)

logger = logging.getLogger(__name__)


def linear_decode_forward(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update one distinct cache slot per live row and return [B,H*D] output.

    Slots outside the cache range produce zero output and skip the update.
    The caller must supply a writable cache with non-overlapping elements.
    """
    logger.debug("GEMS_THEAD LINEAR_DECODE_FORWARD")
    _check_qkv(q, k, v, slope_rate)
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

    width = min(BLOCK_SIZE, 16 if b * h < 64 else 32)
    with _device_guard(q.device):
        return _launch_decode(q, k, v, kv_caches, slope_rate, slot_idx, width, 4)
