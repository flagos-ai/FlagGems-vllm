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

"""MiniMax linear decode for Enflame GCU."""

import logging
import os

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.linear_decode_forward import _validate_decode
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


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


def linear_decode_forward(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update active slots in place and return contiguous [B, H * D] output."""
    logger.debug("GEMS_ENFLAME LINEAR_DECODE_FORWARD")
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


__all__ = ["linear_decode_forward"]
