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

"""Shared PyTorch reference for apply_rotary_pos_emb tests and benchmarks."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _vllm_forward_static():
    # Avoid loading vLLM and its platform plugins during unrelated test collection.
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    return ApplyRotaryEmb.forward_static


def vllm_apply_rotary_pos_emb(
    q, k, cos, sin, position_ids=None, rotary_interleaved=False
):
    """Adapt the position table and Q/K interface to vLLM's PyTorch implementation."""
    forward_static = _vllm_forward_static()
    if position_ids is None:
        seq_len = q.size(-3)
        cos, sin = cos[:seq_len], sin[:seq_len]
    else:
        cos, sin = cos[position_ids], sin[position_ids]

    def rotate(x):
        return forward_static(
            x,
            cos,
            sin,
            is_neox_style=not rotary_interleaved,
            enable_fp32_compute=True,
        )

    return rotate(q), rotate(k)
