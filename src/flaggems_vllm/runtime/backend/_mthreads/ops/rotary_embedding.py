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
def _musa_rotate_pairs(src, dst, offsets, out_offsets, cos, sin, HEADS: tl.constexpr):
    x = tl.load(src + offsets)
    even, odd = tl.split(tl.reshape(x, (HEADS, 32, 2)))
    a = _rope_multiply_add(even, cos, -odd, sin)
    b = _rope_multiply_add(odd, cos, even, sin)
    tl.store(dst + out_offsets, tl.reshape(tl.join(a, b), (HEADS, 64)))


@libentry()
@triton.jit
def _musa_interleaved_kernel(
    Q, K, C, S, P, OQ, OK, qs, qh, ks, cs, ss, limit, HEADS: tl.constexpr
):
    # Split the 16 query heads across programs. Only tile zero owns K.
    tile = ext.program_id(0)
    row = ext.program_id(1)
    pos = tl.load(P + row)
    tl.device_assert(pos < limit, "position id out of bound")
    idx = tl.arange(0, 32)[None, :]
    cos = tl.load(C + pos * cs + idx).to(tl.float32)
    sin = tl.load(S + pos * ss + idx).to(tl.float32)
    heads = tile * HEADS + tl.arange(0, HEADS)[:, None]
    cols = tl.arange(0, 64)[None, :]
    _musa_rotate_pairs(
        Q,
        OQ,
        row * qs + heads * qh + cols,
        (row * 16 + heads) * 64 + cols,
        cos,
        sin,
        HEADS,
    )
    if tile == 0:
        _musa_rotate_pairs(K, OK, row * ks + cols, row * 64 + cols, cos, sin, 1)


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

    # Long sequences already have enough parallelism in the generic head loop.
    if (
        not inplace
        and rotary_interleaved
        and position_ids is not None
        and 0 < position_ids.numel() <= 256
        and q.shape[:-2] == k.shape[:-2] == position_ids.shape
        and q.shape[-2:] == (16, 64)
        and k.shape[-2:] == (1, 64)
        and cos.ndim == 2
        and cos.shape == sin.shape
        and cos.shape[1] == 32
        and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and position_ids.dtype in (torch.int32, torch.int64)
        and position_ids.is_contiguous()
        and q.stride(-1) == k.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
    ):
        n_tokens = position_ids.numel()
        q_flat = q.view(n_tokens, 16, 64)
        k_flat = k.view(n_tokens, 1, 64)
        q_embed = torch.empty_like(q_flat)
        k_embed = torch.empty_like(k_flat)
        if q_embed.is_contiguous() and k_embed.is_contiguous():
            with torch_device_fn.device(q.device):
                _musa_interleaved_kernel[(4, n_tokens)](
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
                    cos.shape[0],
                    HEADS=4,
                    num_warps=4,
                    num_stages=1,
                )
            return q_embed.view(q.shape), k_embed.view(k.shape)

    return _generic_rope(q, k, cos, sin, position_ids, rotary_interleaved, inplace)
