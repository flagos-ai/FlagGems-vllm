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

from flaggems_vllm.runtime.backend._thead.fused.attention import (
    flash_attn_varlen_func_w8a8_int8,
)
from flaggems_vllm.runtime.backend._thead.fused.flashmla_sparse import (
    flash_mla_sparse_fwd,
)
from flaggems_vllm.runtime.backend._thead.fused.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert,
)
from flaggems_vllm.runtime.backend._thead.fused.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert,
)
from flaggems_vllm.runtime.backend._thead.fused.fused_inv_rope_fp8_quant import (
    fused_inv_rope_fp8_quant,
)
from flaggems_vllm.runtime.backend._thead.fused.fused_marlin_moe import fused_marlin_moe
from flaggems_vllm.runtime.backend._thead.fused.moe_sum import moe_sum
from flaggems_vllm.runtime.backend._thead.fused.qsa_attention import (
    qsa_sparse_paged_attention,
)

__all__ = [
    "flash_attn_varlen_func_w8a8_int8",
    "flash_mla_sparse_fwd",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "fused_inv_rope_fp8_quant",
    "fused_marlin_moe",
    "moe_sum",
    "qsa_sparse_paged_attention",
]
