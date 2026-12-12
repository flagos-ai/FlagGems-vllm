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

"""MLA — Triton Ascend fused attention kernel (worst3 iter_3 final).

公有 schema 函数与 tasks/level4/mla/proto.yaml 逐字一致:
    mla(Tensor q_nope, Tensor q_rope, Tensor k_nope, Tensor k_rope, Tensor v,
        int numKVHeads=1, float scaleValue=-1.0, str inputLayout="BSND",
        bool is_causal=False) -> Tensor y

数值计算全部在私有 @triton.jit kernel(见 mla_impl)内完成,
wrapper 只做输出分配与 launch;tile 配置可由 MLA_* 环境变量覆盖。
"""

import torch

from .mla_impl import ModelNew

_CACHE = {}


def mla(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    v: torch.Tensor,
    numKVHeads: int = 1,
    scaleValue: float = -1.0,
    inputLayout: str = "BSND",
    is_causal: bool = False,
) -> torch.Tensor:
    key = (numKVHeads, scaleValue, inputLayout, is_causal)
    model = _CACHE.get(key)
    if model is None:
        model = ModelNew(
            numKVHeads=numKVHeads,
            scaleValue=scaleValue,
            inputLayout=inputLayout,
            is_causal=is_causal,
        )
        _CACHE[key] = model
    return model(q_nope, q_rope, k_nope, k_rope, v)
