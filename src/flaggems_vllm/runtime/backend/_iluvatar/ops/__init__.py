# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from flaggems_vllm.runtime.backend._iluvatar.ops.compress_norm_mrope import (
    qwen4_compress_norm_mrope_store_groups,
)
from flaggems_vllm.runtime.backend._iluvatar.ops.cooperative_topk import (
    cooperative_topk,
)
from flaggems_vllm.runtime.backend._iluvatar.ops.deepseek_v4_attention_fused_q_kv_rmsnorm import (
    fused_q_kv_rmsnorm,
)
from flaggems_vllm.runtime.backend._iluvatar.ops.flash_mla import flash_mla
from flaggems_vllm.runtime.backend._iluvatar.ops.fused_add_rms_norm import (
    fused_add_rms_norm,
)
from flaggems_vllm.runtime.backend._iluvatar.ops.gemma_rms_norm import gemma_rms_norm
from flaggems_vllm.runtime.backend._iluvatar.ops.hyperconnection import (
    qwen4_hc_inject_combine,
)
from flaggems_vllm.runtime.backend._iluvatar.ops.ple_state import ple_state_scatter_
from flaggems_vllm.runtime.backend._iluvatar.ops.qsa import qwen4_store_qsa_kv_rows
from flaggems_vllm.runtime.backend._iluvatar.ops.qsa_mqa import qwen4_qsa_mqa_paged_dot
from flaggems_vllm.runtime.backend._iluvatar.ops.rotary_embedding import (
    apply_rotary_pos_emb,
)
from flaggems_vllm.runtime.backend._iluvatar.ops.scaled_int8_quant import (
    scaled_int8_quant,
)
from flaggems_vllm.runtime.backend._iluvatar.ops.topk_softplus_sqrt import (
    topk_softplus_sqrt,
)

__all__ = [
    "apply_rotary_pos_emb",
    "cooperative_topk",
    "flash_mla",
    "fused_add_rms_norm",
    "fused_q_kv_rmsnorm",
    "gemma_rms_norm",
    "ple_state_scatter_",
    "qwen4_compress_norm_mrope_store_groups",
    "qwen4_hc_inject_combine",
    "qwen4_qsa_mqa_paged_dot",
    "qwen4_store_qsa_kv_rows",
    "scaled_int8_quant",
    "topk_softplus_sqrt",
]

# Former `fused` package exports, now living directly under the vendor package.
from flaggems_vllm.runtime.backend._iluvatar.ops.moe_sum import moe_sum  # noqa: E402

__all__ += ["moe_sum"]
