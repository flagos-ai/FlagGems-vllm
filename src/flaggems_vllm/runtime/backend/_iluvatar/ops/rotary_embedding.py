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

from flaggems_vllm.ops.rotary_embedding import apply_rotary_pos_emb as _generic_rope
from flaggems_vllm.runtime.backend.rope_half_heads import (
    try_interleaved_rope,
    try_paired_rope,
)

logger = logging.getLogger(__name__)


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
