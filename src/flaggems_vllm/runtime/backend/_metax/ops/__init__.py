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

from flaggems_vllm.runtime.backend._metax.ops.bf16_paged_mqa_logits import (
    bf16_paged_mqa_logits,
)
from flaggems_vllm.runtime.backend._metax.ops.build_flashinfer_mixed_sparse_indices import (
    build_flashinfer_mixed_sparse_indices,
)
from flaggems_vllm.runtime.backend._metax.ops.chunk_gla_fwd_o_gk import (
    chunk_gla_fwd_o_gk,
)
from flaggems_vllm.runtime.backend._metax.ops.compress_norm_mrope import (
    qwen4_compress_norm_mrope_store_groups,
)
from flaggems_vllm.runtime.backend._metax.ops.cooperative_topk import cooperative_topk
from flaggems_vllm.runtime.backend._metax.ops.cp_gather_indexer_k_quant_cache import (
    cp_gather_indexer_k_quant_cache,
)
from flaggems_vllm.runtime.backend._metax.ops.deep_gemm_fp8_o_proj import (
    deep_gemm_fp8_o_proj,
)
from flaggems_vllm.runtime.backend._metax.ops.deepseek_v4_attention_compute_global_topk_indices_and_lens import (
    compute_global_topk_indices_and_lens,
)
from flaggems_vllm.runtime.backend._metax.ops.dsv41_o_proj import dsv41_o_proj
from flaggems_vllm.runtime.backend._metax.ops.FLA.chunk_kda_fwd_intra import (
    chunk_kda_fwd_intra,
)
from flaggems_vllm.runtime.backend._metax.ops.FLA.fused_recurrent_gated_delta_rule import (
    fused_recurrent_gated_delta_rule_fwd,
)
from flaggems_vllm.runtime.backend._metax.ops.FLA.fused_recurrent_kda_fwd import (
    fused_recurrent_kda_fwd,
)
from flaggems_vllm.runtime.backend._metax.ops.FLA.fused_recurrent_kda_packed_decode import (
    fused_recurrent_kda_packed_decode,
)
from flaggems_vllm.runtime.backend._metax.ops.FLA.fused_sigmoid_gating_delta_rule_update import (
    fused_sigmoid_gating_delta_rule_update,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_mla_sparse_fwd import (
    flash_mla_sparse_fwd,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_mla_sparse_fwd_w8a8 import (
    flash_mla_sparse_fwd_w8a8,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_mla_with_kvcache import (
    flash_mla_with_kvcache,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_mla_with_kvcache_w8a8 import (
    flash_mla_with_kvcache_fwd_w8a8_int8,
    flash_mla_with_kvcache_w8a8,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_deepseek_v4_kv_rope_insert import (
    fused_deepseek_v4_kv_rope_insert,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_indexer_weight_scale import (
    fused_indexer_weight_scale,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_kda_gate import fused_kda_gate
from flaggems_vllm.runtime.backend._metax.ops.fused_kda_gate_chunk_cumsum import (
    fused_kda_gate_chunk_cumsum,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
    fused_kimi_k3_mla_decode_q_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    fused_kimi_k3_mla_decode_q_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    fused_kimi_k3_mla_key_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    fused_kimi_k3_mla_key_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_marlin_moe import fused_marlin_moe
from flaggems_vllm.runtime.backend._metax.ops.fused_mla_kv_concat import (
    fused_mla_kv_concat,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_moe import fused_experts_impl
from flaggems_vllm.runtime.backend._metax.ops.fused_norm_rope import fused_norm_rope
from flaggems_vllm.runtime.backend._metax.ops.fused_q import fused_q
from flaggems_vllm.runtime.backend._metax.ops.fused_q_cutedsl import fused_q_cutedsl
from flaggems_vllm.runtime.backend._metax.ops.fused_qk_norm_rope import (
    fused_qk_norm_rope,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_qk_rmsnorm_rope_gate import (
    fused_qk_rmsnorm_rope_gate,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from flaggems_vllm.runtime.backend._metax.ops.gdn_w8a16 import gdn_w8a16
from flaggems_vllm.runtime.backend._metax.ops.gemma4_fused_routing_kernel_triton import (
    gemma4_fused_routing_kernel_triton,
)
from flaggems_vllm.runtime.backend._metax.ops.hc_collapse import hc_collapse
from flaggems_vllm.runtime.backend._metax.ops.hc_combine import hc_combine
from flaggems_vllm.runtime.backend._metax.ops.hc_combine_norm import hc_combine_norm
from flaggems_vllm.runtime.backend._metax.ops.hc_down_silu import hc_down_silu
from flaggems_vllm.runtime.backend._metax.ops.hc_gate_mix import hc_gate_mix
from flaggems_vllm.runtime.backend._metax.ops.hc_silu import hc_silu
from flaggems_vllm.runtime.backend._metax.ops.hc_split_sinkhorn import hc_split_sinkhorn
from flaggems_vllm.runtime.backend._metax.ops.hyperconnection import (
    qwen4_hc_inject_combine,
)
from flaggems_vllm.runtime.backend._metax.ops.insert_context_kv import insert_context_kv
from flaggems_vllm.runtime.backend._metax.ops.int8_einsum import int8_einsum
from flaggems_vllm.runtime.backend._metax.ops.lightning_attention import (
    lightning_attention,
)
from flaggems_vllm.runtime.backend._metax.ops.linear_decode_forward import (
    linear_decode_forward,
)
from flaggems_vllm.runtime.backend._metax.ops.logprob import compute_topk_scores
from flaggems_vllm.runtime.backend._metax.ops.mamba_mixer import mamba_mixer
from flaggems_vllm.runtime.backend._metax.ops.marlin_gemm import marlin_gemm
from flaggems_vllm.runtime.backend._metax.ops.matmul_persistent import matmul_persistent
from flaggems_vllm.runtime.backend._metax.ops.megagate import megagate
from flaggems_vllm.runtime.backend._metax.ops.megamhc import mega_mhc, mega_mhc_prepare
from flaggems_vllm.runtime.backend._metax.ops.megapreattention import megapreattention
from flaggems_vllm.runtime.backend._metax.ops.mhc_pre_broadcast import mhc_pre_broadcast
from flaggems_vllm.runtime.backend._metax.ops.mhc_shifted_post_pre import (
    mhc_shifted_post_pre,
)
from flaggems_vllm.runtime.backend._metax.ops.moe_permute import moe_permute
from flaggems_vllm.runtime.backend._metax.ops.moe_unpermute import moe_unpermute
from flaggems_vllm.runtime.backend._metax.ops.per_token_group_quant_fp8 import (
    SUPPORTED_FP8_DTYPE,
    per_token_group_quant_fp8,
)
from flaggems_vllm.runtime.backend._metax.ops.per_token_quant_int8 import (
    per_token_quant_int8,
)
from flaggems_vllm.runtime.backend._metax.ops.ple_conv import ple_conv
from flaggems_vllm.runtime.backend._metax.ops.ple_state import ple_state_scatter_
from flaggems_vllm.runtime.backend._metax.ops.qsa import qwen4_store_qsa_kv_rows
from flaggems_vllm.runtime.backend._metax.ops.qsa_mqa import qwen4_qsa_mqa_paged_dot
from flaggems_vllm.runtime.backend._metax.ops.qsa_prepare import qsa_prepare
from flaggems_vllm.runtime.backend._metax.ops.qsa_sparse_paged_attention import (
    qsa_sparse_paged_attention_vllm as qsa_sparse_paged_attention,
)
from flaggems_vllm.runtime.backend._metax.ops.run_kda_projection_overlap import (
    run_kda_projection_overlap,
)
from flaggems_vllm.runtime.backend._metax.ops.scaled_int8_quant import scaled_int8_quant
from flaggems_vllm.runtime.backend._metax.ops.select_candidate_blocks_cooperative import (
    select_candidate_blocks_cooperative,
)
from flaggems_vllm.runtime.backend._metax.ops.silu_and_mul_quant import (
    silu_and_mul_quant,
    silu_and_mul_quant_out,
)
from flaggems_vllm.runtime.backend._metax.ops.silu_mul_per_token_group_quant_fp8_colmajor import (
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from flaggems_vllm.runtime.backend._metax.ops.split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    split_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._metax.ops.top_k_top_p import top_k_top_p
from flaggems_vllm.runtime.backend._metax.ops.try_low_latency_gemm import (
    try_low_latency_gemm,
)
from flaggems_vllm.runtime.backend._metax.ops.vocab_parallel_embedding import (
    vocab_parallel_embedding,
)
from flaggems_vllm.runtime.backend._metax.ops.w8a8_block_int8_bmm import (
    w8a8_block_int8_bmm,
)
from flaggems_vllm.runtime.backend._metax.ops.w8a8_block_matmul import w8a8_block_matmul

__all__ = [
    "bf16_paged_mqa_logits",
    "build_flashinfer_mixed_sparse_indices",
    "chunk_gla_fwd_o_gk",
    "chunk_kda_fwd_intra",
    "compute_global_topk_indices_and_lens",
    "compute_topk_scores",
    "cooperative_topk",
    "cp_gather_indexer_k_quant_cache",
    "deep_gemm_fp8_o_proj",
    "dsv41_o_proj",
    "flash_mla_sparse_fwd",
    "flash_mla_sparse_fwd_w8a8",
    "flash_mla_with_kvcache",
    "flash_mla_with_kvcache_fwd_w8a8_int8",
    "flash_mla_with_kvcache_w8a8",
    "fused_deepseek_v4_kv_rope_insert",
    "fused_experts_impl",
    "fused_indexer_weight_scale",
    "fused_kda_gate",
    "fused_kda_gate_chunk_cumsum",
    "fused_kimi_k3_mla_decode_q_concat_ds_mla_insert",
    "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert",
    "fused_kimi_k3_mla_key_concat_ds_mla_insert",
    "fused_kimi_k3_mla_key_concat_kv_cache_insert",
    "fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "fused_marlin_moe",
    "fused_mla_kv_concat",
    "fused_norm_rope",
    "fused_q",
    "fused_q_cutedsl",
    "fused_qk_norm_rope",
    "fused_qk_rmsnorm_rope_gate",
    "fused_recurrent_gated_delta_rule_fwd",
    "fused_recurrent_gated_delta_rule_packed_decode",
    "fused_recurrent_kda_fwd",
    "fused_recurrent_kda_packed_decode",
    "fused_sigmoid_gating_delta_rule_update",
    "gdn_w8a16",
    "gemma4_fused_routing_kernel_triton",
    "hc_collapse",
    "hc_combine",
    "hc_combine_norm",
    "hc_down_silu",
    "hc_gate_mix",
    "hc_silu",
    "hc_split_sinkhorn",
    "insert_context_kv",
    "int8_einsum",
    "lightning_attention",
    "linear_decode_forward",
    "mamba_mixer",
    "marlin_gemm",
    "matmul_persistent",
    "mega_mhc",
    "mega_mhc_prepare",
    "megagate",
    "megapreattention",
    "mhc_pre_broadcast",
    "mhc_shifted_post_pre",
    "moe_permute",
    "moe_unpermute",
    "per_token_group_quant_fp8",
    "per_token_quant_int8",
    "ple_conv",
    "ple_state_scatter_",
    "qsa_prepare",
    "qsa_sparse_paged_attention",
    "qwen4_compress_norm_mrope_store_groups",
    "qwen4_hc_inject_combine",
    "qwen4_qsa_mqa_paged_dot",
    "qwen4_store_qsa_kv_rows",
    "run_kda_projection_overlap",
    "scaled_int8_quant",
    "select_candidate_blocks_cooperative",
    "silu_and_mul_quant",
    "silu_and_mul_quant_out",
    "silu_mul_per_token_group_quant_fp8_colmajor",
    "split_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "SUPPORTED_FP8_DTYPE",
    "top_k_top_p",
    "try_low_latency_gemm",
    "vocab_parallel_embedding",
    "w8a8_block_int8_bmm",
    "w8a8_block_matmul",
]

# Former `fused` package exports, now living directly under the vendor package.
from flaggems_vllm.runtime.backend._metax.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (  # noqa: E402
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_inv_rope_fp8_quant import (  # noqa: E402
    fused_inv_rope_fp8_quant,
)
from flaggems_vllm.runtime.backend._metax.ops.gdn_chunk import (  # noqa: E402
    chunk_gated_delta_rule_fwd,
)
from flaggems_vllm.runtime.backend._metax.ops.top_k_per_row_decode import (  # noqa: E402
    top_k_per_row_decode,
)
from flaggems_vllm.runtime.backend._metax.ops.top_k_per_row_prefill import (  # noqa: E402
    top_k_per_row_prefill,
)

__all__ += [
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2",
    "fused_inv_rope_fp8_quant",
    "chunk_gated_delta_rule_fwd",
    "top_k_per_row_decode",
    "top_k_per_row_prefill",
]
