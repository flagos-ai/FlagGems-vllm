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


import flag_gems

from flaggems_vllm.runtime.backend._thead.FLA.fused_recurrent_kda_fwd import (
    fused_recurrent_kda_fwd,
)
from flaggems_vllm.runtime.backend._thead.FLA.fused_recurrent_kda_packed_decode import (
    fused_recurrent_kda_packed_decode,
)
from flaggems_vllm.runtime.backend._thead.FLA.fused_sigmoid_gating_delta_rule_update import (
    fused_sigmoid_gating_delta_rule_update,
)
from flaggems_vllm.runtime.backend._thead.ops.build_flashinfer_mixed_sparse_indices import (
    build_flashinfer_mixed_sparse_indices,
)
from flaggems_vllm.runtime.backend._thead.ops.chunk_gla_fwd_o_gk import (
    chunk_gla_fwd_o_gk,
)
from flaggems_vllm.runtime.backend._thead.ops.cooperative_topk import cooperative_topk
from flaggems_vllm.runtime.backend._thead.ops.deep_gemm_fp8_o_proj import (
    deep_gemm_fp8_o_proj,
)
from flaggems_vllm.runtime.backend._thead.ops.deepseek_v4_attention_fused_q_kv_rmsnorm import (
    fused_q_kv_rmsnorm,
)
from flaggems_vllm.runtime.backend._thead.ops.dsv41_o_proj import dsv41_o_proj
from flaggems_vllm.runtime.backend._thead.ops.FLA.chunk_kda_fwd_intra import (
    chunk_kda_fwd_intra,
)
from flaggems_vllm.runtime.backend._thead.ops.flash_mla import flash_mla
from flaggems_vllm.runtime.backend._thead.ops.flash_mla_sparse_fwd_w8a8 import (
    flash_mla_sparse_fwd_w8a8,
)
from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache import (
    flash_mla_with_kvcache,
)
from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_w8a8 import (
    flash_mla_with_kvcache_w8a8,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_deepseek_v4_kv_rope_insert import (
    fused_deepseek_v4_kv_rope_insert,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_indexer_weight_scale import (
    fused_indexer_weight_scale,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_kda_gate import fused_kda_gate
from flaggems_vllm.runtime.backend._thead.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    fused_kimi_k3_mla_decode_q_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    fused_kimi_k3_mla_key_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_mla_kv_concat import (
    fused_mla_kv_concat,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_moe import fused_experts_impl
from flaggems_vllm.runtime.backend._thead.ops.fused_norm_rope import fused_norm_rope
from flaggems_vllm.runtime.backend._thead.ops.fused_q import fused_q
from flaggems_vllm.runtime.backend._thead.ops.fused_q_cutedsl import fused_q_cutedsl
from flaggems_vllm.runtime.backend._thead.ops.fused_qk_norm_rope import (
    fused_qk_norm_rope,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_qk_rmsnorm_rope_gate import (
    fused_qk_rmsnorm_rope_gate,
)
from flaggems_vllm.runtime.backend._thead.ops.gdn_w8a16_int8 import (
    chunk_gated_delta_rule_w8a16_int8,
    gdn_w8a16_int8,
    quantize_gdn_state_int8,
)
from flaggems_vllm.runtime.backend._thead.ops.gemma_rms_norm import gemma_rms_norm
from flaggems_vllm.runtime.backend._thead.ops.grouped_gemma_rmsnorm import (
    grouped_gemma_rmsnorm,
)
from flaggems_vllm.runtime.backend._thead.ops.indexer_k_quant_and_cache import (
    indexer_k_quant_and_cache,
)
from flaggems_vllm.runtime.backend._thead.ops.input_batch import (
    get_num_sampled_and_rejected,
)
from flaggems_vllm.runtime.backend._thead.ops.insert_context_kv import insert_context_kv
from flaggems_vllm.runtime.backend._thead.ops.int8_einsum import int8_einsum
from flaggems_vllm.runtime.backend._thead.ops.lightning_attention import (
    lightning_attention,
)
from flaggems_vllm.runtime.backend._thead.ops.linear_decode_forward import (
    linear_decode_forward,
)
from flaggems_vllm.runtime.backend._thead.ops.mamba_mixer import mamba_mixer
from flaggems_vllm.runtime.backend._thead.ops.mamba_mixer2 import (
    mamba_mixer2,
    mamba_mixer2_forward,
)
from flaggems_vllm.runtime.backend._thead.ops.marlin_gemm import marlin_gemm
from flaggems_vllm.runtime.backend._thead.ops.matmul_persistent import matmul_persistent
from flaggems_vllm.runtime.backend._thead.ops.megagate import megagate
from flaggems_vllm.runtime.backend._thead.ops.megamhc import (
    mega_mhc,
    pack_mega_mhc_weights,
)
from flaggems_vllm.runtime.backend._thead.ops.megapreattention import megapreattention
from flaggems_vllm.runtime.backend._thead.ops.mhc_pre_broadcast import mhc_pre_broadcast
from flaggems_vllm.runtime.backend._thead.ops.mhc_shifted_post_pre import (
    mhc_shifted_post_pre,
)
from flaggems_vllm.runtime.backend._thead.ops.moe_permute import moe_permute
from flaggems_vllm.runtime.backend._thead.ops.moe_unpermute import moe_unpermute
from flaggems_vllm.runtime.backend._thead.ops.per_token_group_quant_fp8 import (
    SUPPORTED_FP8_DTYPE,
    per_token_group_quant_fp8,
)
from flaggems_vllm.runtime.backend._thead.ops.persistent_topk import persistent_topk
from flaggems_vllm.runtime.backend._thead.ops.ple_conv import ple_conv
from flaggems_vllm.runtime.backend._thead.ops.qsa_prepare import qsa_prepare
from flaggems_vllm.runtime.backend._thead.ops.quantize_and_insert_k_cache import (
    quantize_and_insert_k_cache,
)
from flaggems_vllm.runtime.backend._thead.ops.run_kda_projection_overlap import (
    run_kda_projection_overlap,
)
from flaggems_vllm.runtime.backend._thead.ops.select_candidate_blocks_cooperative import (
    select_candidate_blocks_cooperative,
)
from flaggems_vllm.runtime.backend._thead.ops.silu_mul_per_token_group_quant_fp8_colmajor import (
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from flaggems_vllm.runtime.backend._thead.ops.split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    split_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._thead.ops.topk_softplus_sqrt import (
    topk_softplus_sqrt,
)
from flaggems_vllm.runtime.backend._thead.ops.try_low_latency_gemm import (
    try_low_latency_gemm,
)
from flaggems_vllm.runtime.backend._thead.ops.w8a8_block_int8_bmm import (
    w8a8_block_int8_bmm,
)
from flaggems_vllm.runtime.backend._thead.ops.w8a8_block_matmul import w8a8_block_matmul

__all__ = [
    "build_flashinfer_mixed_sparse_indices",
    "chunk_gated_delta_rule_w8a16_int8",
    "chunk_gla_fwd_o_gk",
    "chunk_kda_fwd_intra",
    "cooperative_topk",
    "deep_gemm_fp8_o_proj",
    "dsv41_o_proj",
    "flash_mla",
    "flash_mla_sparse_fwd_w8a8",
    "flash_mla_with_kvcache",
    "flash_mla_with_kvcache_w8a8",
    "fused_deepseek_v4_kv_rope_insert",
    "fused_experts_impl",
    "fused_indexer_weight_scale",
    "fused_kda_gate",
    "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert",
    "fused_kimi_k3_mla_key_concat_ds_mla_insert",
    "fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "fused_mla_kv_concat",
    "fused_norm_rope",
    "fused_q",
    "fused_q_cutedsl",
    "fused_q_kv_rmsnorm",
    "fused_qk_norm_rope",
    "fused_qk_rmsnorm_rope_gate",
    "fused_recurrent_kda_fwd",
    "fused_recurrent_kda_packed_decode",
    "fused_sigmoid_gating_delta_rule_update",
    "gdn_w8a16_int8",
    "gemma_rms_norm",
    "get_num_sampled_and_rejected",
    "grouped_gemma_rmsnorm",
    "hc_collapse",
    "hc_combine",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "indexer_k_quant_and_cache",
    "insert_context_kv",
    "int8_einsum",
    "lightning_attention",
    "linear_decode_forward",
    "mamba_mixer",
    "mamba_mixer2",
    "mamba_mixer2_forward",
    "marlin_gemm",
    "matmul_persistent",
    "mega_mhc",
    "megagate",
    "megapreattention",
    "mhc_pre_broadcast",
    "mhc_shifted_post_pre",
    "moe_permute",
    "moe_unpermute",
    "pack_mega_mhc_weights",
    "per_token_group_quant_fp8",
    "persistent_topk",
    "ple_conv",
    "qsa_prepare",
    "quantize_and_insert_k_cache",
    "quantize_gdn_state_int8",
    "qwen4_hc_inject_combine",
    "run_kda_projection_overlap",
    "select_candidate_blocks_cooperative",
    "silu_and_mul_quant",
    "silu_and_mul_quant_out",
    "silu_mul_per_token_group_quant_fp8_colmajor",
    "split_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "SUPPORTED_FP8_DTYPE",
    "topk_softplus_sqrt",
    "try_low_latency_gemm",
    "w8a8_block_int8_bmm",
    "w8a8_block_matmul",
]

# Other backends import the attention helpers here, but only THead provides
# the AIU kernel used by BMM. Older FlagGems pins may lack INT8 MM entirely.
if "mm_w8a8_int8" in vars(flag_gems) and flag_gems.vendor_name == "thead":
    from flaggems_vllm.runtime.backend._thead.ops.bmm_w8a8_int8 import bmm_w8a8_int8

    __all__ += ["bmm_w8a8_int8"]

# Former `fused` package exports, now living directly under the vendor package.
from flaggems_vllm.runtime.backend._thead.ops.attention import (  # noqa: E402
    flash_attn_varlen_func_w8a8_int8,
)
from flaggems_vllm.runtime.backend._thead.ops.flashmla_sparse import (  # noqa: E402
    flash_mla_sparse_fwd,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_inv_rope_fp8_quant import (  # noqa: E402
    fused_inv_rope_fp8_quant,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe import (  # noqa: E402
    fused_marlin_moe,
)
from flaggems_vllm.runtime.backend._thead.ops.hc_collapse import hc_collapse
from flaggems_vllm.runtime.backend._thead.ops.hc_combine import hc_combine
from flaggems_vllm.runtime.backend._thead.ops.hc_combine_norm import hc_combine_norm
from flaggems_vllm.runtime.backend._thead.ops.hc_gate_mix import hc_gate_mix
from flaggems_vllm.runtime.backend._thead.ops.hc_silu import hc_silu
from flaggems_vllm.runtime.backend._thead.ops.hyperconnection import (
    qwen4_hc_inject_combine,
)
from flaggems_vllm.runtime.backend._thead.ops.moe_sum import moe_sum  # noqa: E402
from flaggems_vllm.runtime.backend._thead.ops.qsa_attention import (  # noqa: E402
    qsa_sparse_paged_attention_vllm as qsa_sparse_paged_attention,
)
from flaggems_vllm.runtime.backend._thead.ops.silu_and_mul_quant import (  # noqa: E402
    silu_and_mul_quant,
    silu_and_mul_quant_out,
)

__all__ += [
    "flash_attn_varlen_func_w8a8_int8",
    "flash_mla_sparse_fwd",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "fused_inv_rope_fp8_quant",
    "fused_marlin_moe",
    "moe_sum",
    "qsa_sparse_paged_attention",
]
