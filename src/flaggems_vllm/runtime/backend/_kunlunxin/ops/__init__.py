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


from flaggems_vllm.ops.concat_and_cache_mla import concat_and_cache_mla
from flaggems_vllm.runtime.backend._kunlunxin.ops.bf16_paged_mqa_logits import (
    bf16_paged_mqa_logits,
)
from flaggems_vllm.runtime.backend._kunlunxin.ops.cp_gather_indexer_k_quant_cache import (  # noqa: E501
    cp_gather_indexer_k_quant_cache,
)
from flaggems_vllm.runtime.backend._kunlunxin.ops.dequantize_and_gather_k_cache import (
    dequantize_and_gather_k_cache,
)
from flaggems_vllm.runtime.backend._kunlunxin.ops.flashmla_sparse import (
    flash_mla_sparse_fwd,
)
from flaggems_vllm.runtime.backend._kunlunxin.ops.get_mla_metadata import (
    get_mla_metadata,
)
from flaggems_vllm.runtime.backend._kunlunxin.ops.mhc_pre import mhc_pre
from flaggems_vllm.runtime.backend._kunlunxin.ops.mla_prefill import mla_prefill
from flaggems_vllm.runtime.backend._kunlunxin.ops.scaled_int8_quant import (
    scaled_int8_quant,
)
from flaggems_vllm.runtime.backend._kunlunxin.ops.v2_apply_grammar_bitmask import (
    v2_apply_grammar_bitmask,
)
from flaggems_vllm.runtime.backend._kunlunxin.ops.v2_sampling_penalties import (
    v2_apply_penalties,
    v2_penalty_bincount,
)

__all__ = [
    "bf16_paged_mqa_logits",
    "concat_and_cache_mla",
    "cp_gather_indexer_k_quant_cache",
    "dequantize_and_gather_k_cache",
    "flash_mla_sparse_fwd",
    "get_mla_metadata",
    "mhc_pre",
    "mla_prefill",
    "scaled_int8_quant",
    "v2_apply_grammar_bitmask",
    "v2_apply_penalties",
    "v2_penalty_bincount",
]
