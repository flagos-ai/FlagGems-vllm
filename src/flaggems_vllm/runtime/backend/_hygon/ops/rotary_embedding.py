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
    _rope_half_heads,
    try_interleaved_rope,
    try_paired_rope,
)
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _short_rope_kernel(Q, K, C, S, OQ, OK, seq_len):
    # The grid supplies the position directly, avoiding a per-token remainder.
    pos = ext.program_id(0)
    row = ext.program_id(1) * seq_len + pos
    pair = pos * 32 + tl.arange(0, 32)[None, :]
    cos = tl.load(C + pair).to(tl.float32)
    sin = tl.load(S + pair).to(tl.float32)
    _rope_half_heads(Q + row * 512, OQ + row * 512, 64, 64, cos, sin, 8)
    _rope_half_heads(K + row * 64, OK + row * 64, 64, 64, cos, sin, 1)


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    logger.debug("GEMS_HYGON APPLY_ROTARY_POS_EMB")
    if not inplace:
        if rotary_interleaved:
            # BW1000 benefits from fewer waves per token on long sequences.
            warps = 2 if q.ndim == 3 and q.size(0) >= 2048 else 4
            result = try_interleaved_rope(q, k, cos, sin, position_ids, num_warps=warps)
        else:
            if (
                position_ids is None
                and q.ndim == 4
                and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.float16
                and q.shape[2:] == (8, 64)
                and k.shape == (*q.shape[:2], 1, 64)
                and 0 < q.size(0) * q.size(1) <= 512
                and cos.ndim == 2
                and cos.shape == sin.shape
                and cos.size(1) == 32
                and cos.size(0) >= q.size(1)
                and all(x.is_contiguous() for x in (q, k, cos, sin))
            ):
                oq, ok = torch.empty_like(q), torch.empty_like(k)
                with torch_device_fn.device(q.device):
                    _short_rope_kernel[(q.size(1), q.size(0))](
                        q, k, cos, sin, oq, ok, q.size(1), num_warps=2
                    )
                return oq, ok
            result = try_paired_rope(
                q, k, cos, sin, position_ids, max_fp32_tokens=16384
            )
        if result is not None:
            return result
    return _generic_rope(q, k, cos, sin, position_ids, rotary_interleaved, inplace)
