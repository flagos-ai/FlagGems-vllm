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

"""Hopper TLE single-token decode.

Decode updates active [slots, H, D, D] cache rows in-place using TLE
BlockEncoding layouts matched to cache strides and SM wave occupancy.

Autotune exemption: repeated trials would mutate the persistent KV cache.
The launch plan uses the hardware properties and cache strides.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.experimental.tle.language as tle

from flaggems_vllm.ops.linear_decode_forward import _launch_decode, _validate_decode
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.lightning_attention import (
    _device_arch,
)

logger = logging.getLogger(__name__)

# TLE register/thread layouts for [D, BV] state tiles:
# - _SMALL_LAYOUT:      1 warp,  [4, 8] threads x [1, 2] elems -> [4, 16] per step
# - _NARROW_LAYOUT:     2 warps, [4, 8] threads x [1, 2] elems -> [8, 16] per step
# - _WIDE_LAYOUT:       4 warps, [4, 8] threads x [1, 4] elems -> [16, 32] per step
# - _TRANSPOSED_LAYOUT: 1 warp, [16, 2] threads x [2, 1] elems -> [32, 2] (D-contiguous)
_SMALL_LAYOUT = tle.gpu.BlockEncoding([1, 2], [4, 8], [1, 1], [1, 0])
_NARROW_LAYOUT = tle.gpu.BlockEncoding([1, 2], [4, 8], [2, 1], [1, 0])
_WIDE_LAYOUT = tle.gpu.BlockEncoding([1, 4], [4, 8], [4, 1], [1, 0])
_TRANSPOSED_LAYOUT = tle.gpu.BlockEncoding([2, 1], [16, 2], [1, 1], [0, 1])


def _select_decode_plan(
    b: int,
    h: int,
    d: int,
    kv_caches: torch.Tensor,
    block_size: int,
    device: torch.device,
) -> tuple[int, int, tle.gpu.BlockEncoding]:
    num_sms, _ = _device_arch(device)
    bh = b * h

    # Align thread layout with the contiguous axis of the [slots, H, D, D] cache.
    if kv_caches.stride(2) == 1:
        return min(block_size, 8 if d == 64 else 4), 1, _TRANSPOSED_LAYOUT
    if kv_caches.stride(3) != 1:
        return min(block_size, 16), 2, _NARROW_LAYOUT
    if d == 64:
        return min(block_size, 32), 1, _SMALL_LAYOUT

    # D == 128 contiguous row-major state:
    # _WIDE_LAYOUT spans 8 threads x 4 contiguous cols = 32 cols per warp row (64B
    # BF16 / 128B FP32 coalesced sectors). When wide tiles launch < 0.5 SM wave (or
    # caller requests block_size < 32), split to 16-col 2-warp CTAs to fill SMs.
    wide_tile = min(block_size, 64)
    if wide_tile < 32 or 2 * bh * triton.cdiv(d, wide_tile) < num_sms:
        return min(block_size, 16), 2, _NARROW_LAYOUT
    return wide_tile, 4, _WIDE_LAYOUT


def linear_decode_forward(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update active [slots, H, D, D] cache slots in-place and return [B, H * D]."""
    logger.debug("GEMS_NVIDIA_HOPPER LINEAR_DECODE_FORWARD")
    _validate_decode(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE, "cuda")
    b, h, _, d = q.shape
    if BLOCK_SIZE & (BLOCK_SIZE - 1):
        raise ValueError("BLOCK_SIZE must be a power of two")
    if d not in (64, 128):
        raise NotImplementedError(
            f"Hopper Lightning Attention supports head dim 64 or 128, got {d}"
        )

    tile, num_warps, layout = _select_decode_plan(
        b, h, d, kv_caches, BLOCK_SIZE, q.device
    )
    with torch.cuda.device(q.device):
        return _launch_decode(
            q,
            k,
            v,
            kv_caches,
            slope_rate,
            slot_idx,
            tile,
            num_warps,
            layout,
            tle.gpu.set_layout,
        )
