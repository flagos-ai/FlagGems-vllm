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
from flaggems_vllm.runtime.backend.rope_half_heads import try_paired_rope
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@triton.jit
def _rotate_interleaved(x, cos, sin, HEADS: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (HEADS, 32, 2)))
    real = even * cos - odd * sin
    imag = odd * cos + even * sin
    return tl.reshape(tl.join(real, imag), (HEADS, 64))


@libentry()
@triton.jit
def _interleaved_bf16_kernel(Q, K, C, S, P, OQ, OK, qs, qh, ks, cs, ss, ps, limit):
    # One program owns a token. Load all 16 Q heads and K once, sharing
    # the same 32 coefficient pairs without a serial loop over heads.
    row = ext.program_id(0)
    pos = tl.load(P + row * ps)
    tl.device_assert((pos >= 0) & (pos < limit), "position id out of bound")
    pair = tl.arange(0, 32)[None, :]
    cos = tl.load(C + pos * cs + pair).to(tl.float32)
    sin = tl.load(S + pos * ss + pair).to(tl.float32)

    heads = tl.arange(0, 16)[:, None]
    cols = tl.arange(0, 64)[None, :]
    q = tl.load(Q + row * qs + heads * qh + cols)
    k = tl.load(K + row * ks + cols)
    oq = _rotate_interleaved(q, cos, sin, 16)
    ok = _rotate_interleaved(k, cos, sin, 1)
    tl.store(OQ + (row * 16 + heads) * 64 + cols, oq)
    tl.store(OK + row * 64 + cols, ok)


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    logger.debug("GEMS_THEAD APPLY_ROTARY_POS_EMB")
    if (
        rotary_interleaved
        and not inplace
        and q.ndim == 3
        and q.size(0) > 0
        and q.shape[1:] == (16, 64)
        and k.shape == (q.size(0), 1, 64)
        and position_ids is not None
        and position_ids.shape == (q.size(0),)
        and position_ids.dtype in (torch.int32, torch.int64)
        and cos.ndim == 2
        and cos.shape == sin.shape
        and cos.size(1) == 32
        and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and q.stride(-1) == k.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
    ):
        oq = torch.empty_like(q, memory_format=torch.contiguous_format)
        ok = torch.empty_like(k, memory_format=torch.contiguous_format)
        with torch_device_fn.device(q.device):
            _interleaved_bf16_kernel[(q.size(0),)](
                q,
                k,
                cos,
                sin,
                position_ids,
                oq,
                ok,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                cos.stride(0),
                sin.stride(0),
                position_ids.stride(0),
                cos.size(0),
                num_warps=4,
                num_stages=1,
            )
        return oq, ok

    if not inplace and not rotary_interleaved:
        result = try_paired_rope(q, k, cos, sin, position_ids, max_fp32_tokens=1536)
        if result is not None:
            return result
    return _generic_rope(q, k, cos, sin, position_ids, rotary_interleaved, inplace)
