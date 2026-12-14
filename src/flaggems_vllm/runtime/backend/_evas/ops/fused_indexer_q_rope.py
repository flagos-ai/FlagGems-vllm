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

# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EVAS indexer Q RoPE without quantization.

``rotate_pairs(x, rope, interleaved=True)``
    x : [BLOCK_TOKENS, H, ROPE_DIM]   (M, bsz, N)
    rope : [BLOCK_TOKENS, ROPE_DIM]    gathered from cos_sin_cache

Rotates the last ``rope_dim`` dims of each head in place (bf16). NoPE stays.
Weight fold:
    w_out = weights * softmax_scale * head_scale
"""

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.runtime.backend._evas.utils.readonly_data import prepared_die0
from flag_gems.runtime.backend._evas.utils.rope import rotate_pairs

from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor

logger = logging.getLogger(__name__)

__all__ = ["fused_indexer_q_rope"]


@libentry()
@triton.jit
def _fused_indexer_q_rope_heads_kernel(
    q_ptr,
    pos_ptr,
    cache_ptr,
    weights_ptr,
    weights_out_ptr,
    cache_stride,
    softmax_scale,
    head_scale,
    H,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    NOPE_DIM: tl.constexpr = HEAD_DIM - ROPE_DIM
    tl.static_assert(NOPE_DIM >= 0)

    pid = tl.program_id(0)
    heads = pid * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    head_mask = heads < H
    rope_col = tl.arange(0, ROPE_DIM)
    q_rope_off = heads[None, :, None] * HEAD_DIM + NOPE_DIM + rope_col[None, None, :]

    position = tl.load(pos_ptr + tl.arange(0, 1))
    rope = tl.load(cache_ptr + position[:, None] * cache_stride + rope_col[None, :])
    x = tl.load(q_ptr + q_rope_off, mask=head_mask[None, :, None], other=0.0)
    y = rotate_pairs(x, rope, interleaved=True)
    tl.store(q_ptr + q_rope_off, y, mask=head_mask[None, :, None])

    weights = tl.load(weights_ptr + heads, mask=head_mask, other=0.0)
    weights_out = weights.to(tl.float32) * softmax_scale * head_scale
    tl.store(weights_out_ptr + heads, weights_out, mask=head_mask)


@libentry()
@triton.jit
def _fused_indexer_q_rope_tokens_kernel(
    q_ptr,
    pos_ptr,
    cache_ptr,
    w_ptr,
    w_out_ptr,
    cache_stride,
    w_stride,
    w_out_stride,
    T,
    softmax_scale,
    head_scale,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    NOPE_DIM: tl.constexpr = HEAD_DIM - ROPE_DIM
    tl.static_assert(NOPE_DIM >= 0)

    pid = tl.program_id(0)
    tokens = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    token_mask = tokens < T
    rope_col = tl.arange(0, ROPE_DIM)
    heads = tl.arange(0, H)

    q_rope_off = (
        tokens[:, None, None] * H * HEAD_DIM
        + heads[None, :, None] * HEAD_DIM
        + NOPE_DIM
        + rope_col[None, None, :]
    )
    w_off = tokens[:, None] * w_stride + heads[None, :]
    w_out_off = tokens[:, None] * w_out_stride + heads[None, :]

    positions = tl.load(pos_ptr + tokens, mask=token_mask, other=0)
    rope_offsets = positions[:, None] * cache_stride + rope_col[None, :]
    rope = tl.load(cache_ptr + rope_offsets, mask=token_mask[:, None], other=0.0)
    x = tl.load(q_ptr + q_rope_off, mask=token_mask[:, None, None], other=0.0)
    weights = tl.load(w_ptr + w_off, mask=token_mask[:, None], other=0.0)

    y = rotate_pairs(x, rope, interleaved=True)
    tl.store(q_ptr + q_rope_off, y, mask=token_mask[:, None, None])

    w_out = weights.to(tl.float32) * softmax_scale * head_scale
    tl.store(w_out_ptr + w_out_off, w_out, mask=token_mask[:, None])


def fused_indexer_q_rope(
    positions: torch.Tensor,
    index_q: torch.Tensor,
    index_q_cos_sin_cache: torch.Tensor,
    index_weights: torch.Tensor,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE for the sparse indexer (bf16, no quant)."""
    logger.debug("GEMS_EVAS FUSED_INDEXER_Q_ROPE")
    assert positions.ndim == 1
    assert index_q.ndim == 3
    assert index_q_cos_sin_cache.ndim == 2

    rope_dim = index_q_cos_sin_cache.shape[-1]
    if index_q.shape[2] < rope_dim:
        raise ValueError(
            f"head_dim ({index_q.shape[2]}) must be >= rope_dim ({rope_dim})"
        )

    pos = cast_tensor(
        positions.detach().to(device=index_q.device), torch.int32
    ).contiguous()
    q = index_q if index_q.is_contiguous() else index_q.contiguous()
    ready_cache = prepared_die0(index_q_cos_sin_cache)
    cache = (
        ready_cache if ready_cache is not None else index_q_cos_sin_cache.contiguous()
    )
    weights = index_weights.contiguous()
    weights_out = torch.empty_like(weights, dtype=torch.float32)

    t, h, d = q.shape
    if t == 0 or h == 0:
        return index_q, weights_out

    with torch_device_fn.device(q.device):
        if t == 1:
            block_heads = max(1, min(triton.next_power_of_2(h), 4))
            grid = (triton.cdiv(h, block_heads),)
            _fused_indexer_q_rope_heads_kernel[grid](
                q,
                pos,
                cache,
                weights,
                weights_out,
                cache.stride(0),
                index_weights_softmax_scale,
                index_weights_head_scale,
                h,
                HEAD_DIM=d,
                ROPE_DIM=rope_dim,
                BLOCK_HEADS=block_heads,
                num_warps=1,
                num_stages=1,
            )
        else:
            block_tokens = 1
            grid = (triton.cdiv(t, block_tokens),)
            _fused_indexer_q_rope_tokens_kernel[grid](
                q,
                pos,
                cache,
                weights,
                weights_out,
                cache.stride(0),
                weights.stride(0),
                weights_out.stride(0),
                t,
                index_weights_softmax_scale,
                index_weights_head_scale,
                H=h,
                HEAD_DIM=d,
                ROPE_DIM=rope_dim,
                BLOCK_TOKENS=block_tokens,
                num_warps=1,
                num_stages=1,
            )

    if q is not index_q:
        index_q.copy_(q)
    return index_q, weights_out
