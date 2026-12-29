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

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.rotary_embedding import _rope_multiply_add
from flaggems_vllm.ops.rotary_embedding import apply_rotary_pos_emb as _generic_rope
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend.rope_half_heads import try_paired_rope
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@triton.jit
def _musa_rotate_pairs(x, cos, sin, HEADS: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (HEADS, 32, 2)))
    a = _rope_multiply_add(even, cos, -odd, sin)
    b = _rope_multiply_add(odd, cos, even, sin)
    return tl.reshape(tl.join(a, b), (HEADS, 64))


@libentry()
@triton.jit
def _musa_interleaved_kernel(
    Q, K, C, S, P, OQ, OK, qs, qh, ks, cs, ss, ps, limit, SPLIT_HEADS: tl.constexpr
):
    if SPLIT_HEADS:
        row = ext.program_id(1)
    else:
        row = ext.program_id(0)
    pos = tl.load(P + row * ps)
    tl.device_assert((pos >= 0) & (pos < limit), "position id out of bound")
    idx = tl.arange(0, 32)[None, :]
    cos = tl.load(C + pos * cs + idx).to(tl.float32)
    sin = tl.load(S + pos * ss + idx).to(tl.float32)
    cols = tl.arange(0, 64)[None, :]

    if SPLIT_HEADS:
        # Four Q tiles and a dedicated K tile keep short sequences parallel.
        tile = ext.program_id(0)
        if tile == 4:
            k = tl.load(K + row * ks + cols)
            tl.store(OK + row * 64 + cols, _musa_rotate_pairs(k, cos, sin, 1))
            return
        heads = tile * 4 + tl.arange(0, 4)[:, None]
    else:
        # At larger token counts reuse the coefficients across all 17 heads.
        heads = tl.arange(0, 16)[:, None]

    q = tl.load(Q + row * qs + heads * qh + cols)
    if not SPLIT_HEADS:
        k = tl.load(K + row * ks + cols)
    oq = _musa_rotate_pairs(q, cos, sin, 4 if SPLIT_HEADS else 16)
    tl.store(OQ + (row * 16 + heads) * 64 + cols, oq)
    if not SPLIT_HEADS:
        tl.store(OK + row * 64 + cols, _musa_rotate_pairs(k, cos, sin, 1))


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    logger.debug("GEMS_MTHREADS APPLY_ROTARY_POS_EMB")
    if not inplace and not rotary_interleaved:
        result = try_paired_rope(q, k, cos, sin, position_ids, max_fp32_tokens=8192)
        if result is not None:
            return result

    if (
        not inplace
        and rotary_interleaved
        and position_ids is not None
        and position_ids.numel() > 0
        and q.shape[:-2] == k.shape[:-2] == position_ids.shape
        and q.shape[-2:] == (16, 64)
        and k.shape[-2:] == (1, 64)
        and cos.ndim == 2
        and cos.shape == sin.shape
        and cos.shape[1] == 32
        and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and position_ids.dtype in (torch.int32, torch.int64)
        and (position_ids.ndim == 1 or position_ids.is_contiguous())
        and q.stride(-1) == k.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
    ):
        n_tokens = position_ids.numel()
        position_ids = position_ids.view(-1)
        q_flat = q.view(n_tokens, 16, 64)
        k_flat = k.view(n_tokens, 1, 64)
        q_embed = torch.empty_like(q_flat)
        k_embed = torch.empty_like(k_flat)
        if q_embed.is_contiguous() and k_embed.is_contiguous():
            # On S5000, the single-program layout pulls ahead by 512 tokens.
            split_heads = n_tokens <= 384
            grid = (5, n_tokens) if split_heads else (n_tokens,)
            with torch_device_fn.device(q.device):
                _musa_interleaved_kernel[grid](
                    q_flat,
                    k_flat,
                    cos,
                    sin,
                    position_ids,
                    q_embed,
                    k_embed,
                    q_flat.stride(0),
                    q_flat.stride(1),
                    k_flat.stride(0),
                    cos.stride(0),
                    sin.stride(0),
                    position_ids.stride(0),
                    cos.shape[0],
                    SPLIT_HEADS=split_heads,
                    num_warps=2,
                    num_stages=1,
                )
            return q_embed.view(q.shape), k_embed.view(k.shape)

    return _generic_rope(q, k, cos, sin, position_ids, rotary_interleaved, inplace)
