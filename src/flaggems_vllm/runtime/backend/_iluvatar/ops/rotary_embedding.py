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

from flaggems_vllm.ops.rotary_embedding import apply_rotary_pos_emb as _generic_rope
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend.rope_half_heads import (
    _rotate_interleaved,
    try_interleaved_rope,
    try_paired_rope,
)
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _stream_rope_kernel(
    Q,
    K,
    C,
    S,
    P,
    OQ,
    OK,
    qs: tl.constexpr,
    qh: tl.constexpr,
    ks: tl.constexpr,
    cs,
    ss,
    ps,
    seq_len,
    limit,
):
    row = ext.program_id(0)
    if P is None:
        pos = row % seq_len
    else:
        pos = tl.load(P + row * ps)
    tl.device_assert((pos >= 0) & (pos < limit), "position id out of bound")
    pair = tl.arange(0, 32)[None, :]
    cos = tl.load(C + pos * cs + pair).to(tl.float32)
    sin = tl.load(S + pos * ss + pair).to(tl.float32)

    # Stream the single-use Q/K inputs on BI-V150. Keep ordinary cached
    # loads for the coefficient tables shared across tokens and batches.
    if P is not None:
        heads = tl.arange(0, 16)[:, None]
        cols = tl.arange(0, 64)[None, :]
        q = tl.load(Q + row * qs + heads * qh + cols, cache_modifier=".cv")
        k = tl.load(K + row * ks + cols, cache_modifier=".cv")
        tl.store(
            OQ + (row * 16 + heads) * 64 + cols, _rotate_interleaved(q, cos, sin, 16)
        )
        tl.store(OK + row * 64 + cols, _rotate_interleaved(k, cos, sin, 1))
    else:
        q_off = (row * 8 + tl.arange(0, 8)[:, None]) * 64 + pair
        k_off = row * 64 + pair
        x = tl.load(Q + q_off, cache_modifier=".cv")
        y = tl.load(Q + q_off + 32, cache_modifier=".cv")
        u = tl.load(K + k_off, cache_modifier=".cv")
        v = tl.load(K + k_off + 32, cache_modifier=".cv")
        tl.store(OQ + q_off, x * cos - y * sin)
        tl.store(OQ + q_off + 32, y * cos + x * sin)
        tl.store(OK + k_off, u * cos - v * sin)
        tl.store(OK + k_off + 32, v * cos + u * sin)


def _try_stream_rope(q, k, cos, sin, position_ids, interleaved):
    if not (
        q.ndim in (3, 4)
        and k.shape == (*q.shape[:-2], 1, 64)
        and q.dtype == k.dtype
        and cos.ndim == 2
        and cos.shape == sin.shape
        and cos.size(1) == 32
        and q.stride(-1) == k.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
    ):
        return None
    if interleaved:
        if not (
            q.ndim == 3
            and q.shape[1:] == (16, 64)
            and q.size(0) >= 512
            and position_ids is not None
            and position_ids.shape == (q.size(0),)
            and position_ids.dtype in (torch.int32, torch.int64)
            and q.dtype == cos.dtype == sin.dtype == torch.bfloat16
        ):
            return None
        tokens = q.size(0)
    else:
        if not (
            q.ndim == 4
            and q.shape[-2:] == (8, 64)
            and position_ids is None
            and q.size(1) <= cos.size(0)
            and q.dtype in (torch.float16, torch.float32, torch.bfloat16)
            and q.is_contiguous()
            and k.is_contiguous()
        ):
            return None
        tokens = q.size(0) * q.size(1)
        if not 1024 <= tokens <= 16384:
            return None
    oq = torch.empty_like(q, memory_format=torch.contiguous_format)
    ok = torch.empty_like(k, memory_format=torch.contiguous_format)
    with torch_device_fn.device(q.device):
        _stream_rope_kernel[(tokens,)](
            q,
            k,
            cos,
            sin,
            position_ids,
            oq,
            ok,
            q.stride(-3),
            q.stride(-2),
            k.stride(-3),
            cos.stride(0),
            sin.stride(0),
            position_ids.stride(0) if interleaved else 0,
            q.size(-3),
            cos.size(0),
            num_warps=2 if interleaved else 1,
            num_stages=1,
        )
    return oq, ok


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    logger.debug("GEMS_ILUVATAR APPLY_ROTARY_POS_EMB")
    if not inplace:
        result = _try_stream_rope(q, k, cos, sin, position_ids, rotary_interleaved)
        if result is not None:
            return result
        if rotary_interleaved:
            # On BI-V150, short sequences benefit from more warps per token.
            warps = 8 if q.ndim == 3 and q.size(0) <= 128 else 4
            result = try_interleaved_rope(q, k, cos, sin, position_ids, num_warps=warps)
        else:
            result = try_paired_rope(
                q, k, cos, sin, position_ids, max_fp32_tokens=16384, num_warps=2
            )
        if result is not None:
            return result
    return _generic_rope(q, k, cos, sin, position_ids, rotary_interleaved, inplace)
