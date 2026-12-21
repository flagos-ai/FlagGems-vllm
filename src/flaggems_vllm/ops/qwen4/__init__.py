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

from flaggems_vllm import runtime as _runtime
from flaggems_vllm.ops.qwen4.hc_combine import hc_combine
from flaggems_vllm.ops.qwen4.hc_down_silu import hc_down_silu
from flaggems_vllm.ops.qwen4.hyperconnection import (
    can_use_hc_combine_norm_triton,
    can_use_hc_inject_triton,
    can_use_hc_triton,
    qwen4_grouped_gemma_rmsnorm,
    qwen4_hc_combine_norm,
    qwen4_hc_gate_reduce,
    qwen4_hc_inject_combine,
)
from flaggems_vllm.ops.qwen4.ple_conv import NULL_BLOCK_ID, ple_conv, ple_short_conv_
from flaggems_vllm.ops.qwen4.ple_fusion import (
    can_use_ple_gate_norm_triton,
    can_use_ple_prefill_conv_triton,
    ple_gate_norm,
    ple_gate_norm_,
    ple_prefill_short_conv_,
)
from flaggems_vllm.ops.qwen4.ple_state import ple_state_gather, ple_state_scatter_
from flaggems_vllm.ops.qwen4.qsa import (
    qsa_compress_norm_mrope_store_groups,
    qsa_mqa_paged,
    qsa_store_cache_rows,
    qsa_store_kv_cache_rows,
    qwen4_compress_norm_mrope_store_groups,
    qwen4_qsa_mqa_paged_dot,
    qwen4_store_qsa_kv_rows,
    qwen4_vendor_compress_qsa_groups,
    qwen4_vendor_qsa_mqa_paged,
    qwen4_vendor_store_qsa_rows,
)
from flaggems_vllm.ops.qwen4.qsa_compress_groups_with_ratio import (
    qsa_compress_groups_with_ratio,
)
from flaggems_vllm.ops.qwen4.qsa_prepare import qsa_prepare
from flaggems_vllm.ops.qwen4.qsa_select_paged_decode import qsa_select_paged_decode
from flaggems_vllm.ops.qwen4.qsa_select_paged_prefill import qsa_select_paged_prefill
from flaggems_vllm.ops.qwen4.qsa_sparse_paged_attention import (
    qsa_sparse_paged_attention,
)

if _runtime.device.vendor_name in ("ascend", "mthreads"):
    # Load the validation module before binding the public name. A later
    # first import of the same-named submodule would replace the function.
    from flaggems_vllm.ops.qwen4.grouped_gemma_rmsnorm import (  # noqa: F401
        _validate_grouped_gemma_rmsnorm_inputs,
    )

if _runtime.device.vendor_name == "ascend":
    from flaggems_vllm.runtime.backend._ascend.ops.grouped_gemma_rmsnorm import (
        grouped_gemma_rmsnorm,
    )
elif _runtime.device.vendor_name == "mthreads":
    from flaggems_vllm.runtime.backend._mthreads.ops.grouped_gemma_rmsnorm import (
        grouped_gemma_rmsnorm,
    )
elif _runtime.device.vendor_name == "thead":
    from flaggems_vllm.runtime.backend._thead.ops import grouped_gemma_rmsnorm
else:
    from flaggems_vllm.ops.qwen4.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm

__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_down_silu",
    "NULL_BLOCK_ID",
    "ple_conv",
    "ple_short_conv_",
    "qwen4_hc_combine_norm",
    "ple_gate_norm_",
    "ple_gate_norm",
    "ple_prefill_short_conv_",
    "qsa_mqa_paged",
    "qsa_store_cache_rows",
    "qsa_store_kv_cache_rows",
    "qsa_compress_groups_with_ratio",
    "qsa_compress_norm_mrope_store_groups",
    "qsa_sparse_paged_attention",
    "can_use_hc_combine_norm_triton",
    "can_use_ple_gate_norm_triton",
    "can_use_ple_prefill_conv_triton",
    "can_use_hc_inject_triton",
    "can_use_hc_triton",
    "ple_state_gather",
    "ple_state_scatter_",
    "qwen4_compress_norm_mrope_store_groups",
    "qwen4_grouped_gemma_rmsnorm",
    "qwen4_hc_gate_reduce",
    "qwen4_hc_inject_combine",
    "qwen4_qsa_mqa_paged_dot",
    "qwen4_store_qsa_kv_rows",
    "qwen4_vendor_compress_qsa_groups",
    "qwen4_vendor_qsa_mqa_paged",
    "qwen4_vendor_store_qsa_rows",
    "qsa_prepare",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
]
