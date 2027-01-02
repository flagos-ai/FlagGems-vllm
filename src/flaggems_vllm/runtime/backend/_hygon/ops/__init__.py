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

from flaggems_vllm.runtime.backend._hygon.FLA.chunk_kda_intra_token_parallel import (
    chunk_kda_fwd_intra_token_parallel,
)
from flaggems_vllm.runtime.backend._hygon.FLA.fused_recurrent_kda_fwd import (
    fused_recurrent_kda_fwd,
)
from flaggems_vllm.runtime.backend._hygon.FLA.fused_recurrent_kda_packed_decode import (
    fused_recurrent_kda_packed_decode,
)
from flaggems_vllm.runtime.backend._hygon.FLA.fused_sigmoid_gating_delta_rule_update import (
    fused_sigmoid_gating_delta_rule_update,
)
from flaggems_vllm.runtime.backend._hygon.mega.megamhc_shifted import (
    mega_mhc_shifted,
    mega_mhc_shifted_norm,
    mega_mhc_shifted_partials,
)
from flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8 import megamoe_fp8
from flaggems_vllm.runtime.backend._hygon.ops.build_flashinfer_mixed_sparse_indices import (
    build_flashinfer_mixed_sparse_indices,
)
from flaggems_vllm.runtime.backend._hygon.ops.causal_conv1d_fn import (  # noqa: F401
    causal_conv1d_fn,
)
from flaggems_vllm.runtime.backend._hygon.ops.causal_conv1d_update import (  # noqa: F401
    causal_conv1d_update,
)
from flaggems_vllm.runtime.backend._hygon.ops.chunk_gated_delta_rule_fwd import (
    chunk_gated_delta_rule_fwd,
)
from flaggems_vllm.runtime.backend._hygon.ops.chunk_gla_fwd_o_gk import (
    chunk_gla_fwd_o_gk,
)
from flaggems_vllm.runtime.backend._hygon.ops.compress_norm_mrope import (  # noqa: F401
    qwen4_compress_norm_mrope_store_groups,
)
from flaggems_vllm.runtime.backend._hygon.ops.compressor import (
    compress_norm_rope_store_bf16,
    compress_norm_rope_store_triton,
    compress_norm_rope_store_two_stage_triton,
    deepseek_v4_compressor,
    hcu_linear_bf16_fp32,
    save_partial_states,
)
from flaggems_vllm.runtime.backend._hygon.ops.compute_slot_mappings import (
    compute_slot_mappings,
)
from flaggems_vllm.runtime.backend._hygon.ops.cooperative_topk import cooperative_topk
from flaggems_vllm.runtime.backend._hygon.ops.deep_gemm_fp8_o_proj import (
    deep_gemm_fp8_o_proj,
)
from flaggems_vllm.runtime.backend._hygon.ops.deepseek_v4_attention_fused_q_kv_rmsnorm import (
    fused_q_kv_rmsnorm,
)
from flaggems_vllm.runtime.backend._hygon.ops.dsv41_o_proj import dsv41_o_proj
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla import flash_mla
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_sparse_fwd_w8a8_int8 import (
    flash_mla_sparse_fwd_w8a8_int8,
)
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_sparse_fwd_w8a8_int8 import (
    flash_mla_sparse_fwd_w8a8_int8 as flash_mla_sparse_fwd_w8a8,
)
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache import (
    flash_mla_with_kvcache,
)
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_w8a8 import (
    flash_mla_with_kvcache_w8a8,
)
from flaggems_vllm.runtime.backend._hygon.ops.flashmla_sparse import (
    flash_mla_sparse_fwd,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_add_rms_norm import (
    fused_add_rms_norm,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_deepseek_v4_kv_rope_insert import (
    fused_deepseek_v4_kv_rope_insert,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_indexer_weight_scale import (
    fused_indexer_weight_scale,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_kda_gate import fused_kda_gate
from flaggems_vllm.runtime.backend._hygon.ops.fused_kda_gate_chunk_cumsum import (
    fused_kda_gate_chunk_cumsum,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
    fused_kimi_k3_mla_decode_q_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    fused_kimi_k3_mla_decode_q_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    fused_kimi_k3_mla_key_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    fused_kimi_k3_mla_key_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_mla_kv_concat import (
    fused_mla_kv_concat,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_moe import (  # noqa: F401
    fused_experts_impl,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_norm_rope import (  # noqa: F401
    fused_norm_rope,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_q import fused_q
from flaggems_vllm.runtime.backend._hygon.ops.fused_q_cutedsl import fused_q_cutedsl
from flaggems_vllm.runtime.backend._hygon.ops.fused_qk_norm_rope import (
    fused_qk_norm_rope,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_qk_rmsnorm_rope_gate import (
    fused_qk_rmsnorm_rope_gate,
)
from flaggems_vllm.runtime.backend._hygon.ops.gate_sigmoid_mul import gate_sigmoid_mul
from flaggems_vllm.runtime.backend._hygon.ops.gather_conv_state import gather_conv_state
from flaggems_vllm.runtime.backend._hygon.ops.gather_kda_state import gather_kda_state
from flaggems_vllm.runtime.backend._hygon.ops.gdn_w8a16 import (
    chunk_gated_delta_rule_w8a16,
)
from flaggems_vllm.runtime.backend._hygon.ops.gdn_w8a16 import (
    chunk_gated_delta_rule_w8a16 as chunk_gated_delta_rule_w8a16_int8,
)
from flaggems_vllm.runtime.backend._hygon.ops.gdn_w8a16 import gdn_w8a16
from flaggems_vllm.runtime.backend._hygon.ops.gdn_w8a16 import (
    gdn_w8a16 as gdn_w8a16_int8,
)
from flaggems_vllm.runtime.backend._hygon.ops.gdn_w8a16 import quantize_gdn_state_int8
from flaggems_vllm.runtime.backend._hygon.ops.gemma_rms_norm import (  # noqa: F401
    gemma_rms_norm,
)
from flaggems_vllm.runtime.backend._hygon.ops.group_list_cumsum import group_list_cumsum
from flaggems_vllm.runtime.backend._hygon.ops.grouped_matmul import grouped_matmul
from flaggems_vllm.runtime.backend._hygon.ops.hc_collapse import hc_collapse
from flaggems_vllm.runtime.backend._hygon.ops.hc_combine_norm import hc_combine_norm
from flaggems_vllm.runtime.backend._hygon.ops.hc_gate_mix import hc_gate_mix
from flaggems_vllm.runtime.backend._hygon.ops.hc_silu import hc_silu
from flaggems_vllm.runtime.backend._hygon.ops.hyperconnection import (
    qwen4_hc_inject_combine,
)
from flaggems_vllm.runtime.backend._hygon.ops.ihc_pre import ihc_pre, triton_ihc_pre
from flaggems_vllm.runtime.backend._hygon.ops.indexer_epilogue import indexer_epilogue
from flaggems_vllm.runtime.backend._hygon.ops.indexer_gemm_score import (
    indexer_gemm_score,
)
from flaggems_vllm.runtime.backend._hygon.ops.insert_context_kv import insert_context_kv
from flaggems_vllm.runtime.backend._hygon.ops.int8_einsum import int8_einsum
from flaggems_vllm.runtime.backend._hygon.ops.kda_gate_cumsum_triton import (
    kda_gate_cumsum_triton,
)
from flaggems_vllm.runtime.backend._hygon.ops.kpool_state_compress import (
    kpool_state_compress,
)
from flaggems_vllm.runtime.backend._hygon.ops.lightning_attention import (
    lightning_attention,
)
from flaggems_vllm.runtime.backend._hygon.ops.lightning_indexer import lightning_indexer
from flaggems_vllm.runtime.backend._hygon.ops.linear_decode_forward import (
    linear_decode_forward,
)
from flaggems_vllm.runtime.backend._hygon.ops.logprob import compute_topk_scores
from flaggems_vllm.runtime.backend._hygon.ops.mamba_mixer import mamba_mixer
from flaggems_vllm.runtime.backend._hygon.ops.marlin_gemm import marlin_gemm
from flaggems_vllm.runtime.backend._hygon.ops.matmul_persistent import matmul_persistent
from flaggems_vllm.runtime.backend._hygon.ops.megagate import (
    create_megagate_context,
    megagate,
)
from flaggems_vllm.runtime.backend._hygon.ops.megamhc import (
    create_mega_mhc_workspace,
    mega_mhc,
    mega_mhc_prepare,
)
from flaggems_vllm.runtime.backend._hygon.ops.megamoe import (
    megamoe_int8,
    prepare_megamoe_int8,
)
from flaggems_vllm.runtime.backend._hygon.ops.megapreattention import megapreattention
from flaggems_vllm.runtime.backend._hygon.ops.mhc_pre_broadcast import mhc_pre_broadcast
from flaggems_vllm.runtime.backend._hygon.ops.mhc_shifted_post_pre import (
    mhc_shifted_post_pre,
)
from flaggems_vllm.runtime.backend._hygon.ops.moe_permute import moe_permute
from flaggems_vllm.runtime.backend._hygon.ops.moe_unpermute import moe_unpermute
from flaggems_vllm.runtime.backend._hygon.ops.pad_indexer_heads import pad_indexer_heads
from flaggems_vllm.runtime.backend._hygon.ops.paged_scatter import paged_scatter_triton
from flaggems_vllm.runtime.backend._hygon.ops.per_token_group_quant_fp8 import (
    SUPPORTED_FP8_DTYPE,
    per_token_group_quant_fp8,
)
from flaggems_vllm.runtime.backend._hygon.ops.persistent_topk import (  # noqa: F401
    persistent_topk,
)
from flaggems_vllm.runtime.backend._hygon.ops.ple_conv import ple_conv
from flaggems_vllm.runtime.backend._hygon.ops.ple_state import ple_state_scatter_
from flaggems_vllm.runtime.backend._hygon.ops.qsa import qwen4_store_qsa_kv_rows
from flaggems_vllm.runtime.backend._hygon.ops.qsa_mqa import qwen4_qsa_mqa_paged_dot
from flaggems_vllm.runtime.backend._hygon.ops.qsa_prepare import qsa_prepare
from flaggems_vllm.runtime.backend._hygon.ops.qsa_sparse_paged_attention import (
    qsa_sparse_paged_attention_vllm as qsa_sparse_paged_attention,
)
from flaggems_vllm.runtime.backend._hygon.ops.quant_lightning_indexer import (
    quant_lightning_indexer,
)
from flaggems_vllm.runtime.backend._hygon.ops.quantize_and_insert_k_cache import (
    quantize_and_insert_k_cache,
)
from flaggems_vllm.runtime.backend._hygon.ops.run_kda_projection_overlap import (
    run_kda_projection_overlap,
)
from flaggems_vllm.runtime.backend._hygon.ops.scaled_int8_quant import scaled_int8_quant
from flaggems_vllm.runtime.backend._hygon.ops.scatter_conv_state import (
    scatter_conv_state,
)
from flaggems_vllm.runtime.backend._hygon.ops.scatter_kda_state import scatter_kda_state
from flaggems_vllm.runtime.backend._hygon.ops.select_candidate_blocks_cooperative import (
    select_candidate_blocks_cooperative,
)
from flaggems_vllm.runtime.backend._hygon.ops.silu_and_mul_quant import (
    silu_and_mul_quant,
    silu_and_mul_quant_out,
)
from flaggems_vllm.runtime.backend._hygon.ops.silu_mul_per_token_group_quant_fp8_colmajor import (
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from flaggems_vllm.runtime.backend._hygon.ops.sparse_attn_sharedkv import (
    bf16_sparse_attn_decode,
    compute_global_topk_ragged_indices_and_indptr,
    deepseek_v4_sparse_attn_prefill,
    gather_bf16_k_cache,
    rocm_sparse_attn_decode,
    rocm_sparse_attn_prefill,
)
from flaggems_vllm.runtime.backend._hygon.ops.split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    split_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._hygon.ops.swiglu import (
    swiglu,
    try_swiglu_with_activation_rounding_,
)
from flaggems_vllm.runtime.backend._hygon.ops.thinking_budget import (
    apply_thinking_budget,
)
from flaggems_vllm.runtime.backend._hygon.ops.top_k_top_p import top_k_top_p
from flaggems_vllm.runtime.backend._hygon.ops.topk_softplus_sqrt import (
    topk_softplus_sqrt,
)
from flaggems_vllm.runtime.backend._hygon.ops.triton_scaled_mm import triton_scaled_mm
from flaggems_vllm.runtime.backend._hygon.ops.try_low_latency_gemm import (
    try_low_latency_gemm,
)
from flaggems_vllm.runtime.backend._hygon.ops.w8a8_block_int8_bmm import (
    w8a8_block_int8_bmm,
)
from flaggems_vllm.runtime.backend._hygon.ops.w8a8_block_matmul import w8a8_block_matmul

# Also expose the operator registry ID alongside the original public spelling.
megamhc_shifted = mega_mhc_shifted
megamoe_fp8_hygon = megamoe_fp8

__all__ = [
    "apply_thinking_budget",
    "bf16_sparse_attn_decode",
    "build_flashinfer_mixed_sparse_indices",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule_fwd",
    "chunk_gated_delta_rule_w8a16",
    "chunk_gated_delta_rule_w8a16_int8",
    "chunk_gla_fwd_o_gk",
    "chunk_kda_fwd_intra_token_parallel",
    "compress_norm_rope_store_bf16",
    "compress_norm_rope_store_triton",
    "compress_norm_rope_store_two_stage_triton",
    "compute_global_topk_ragged_indices_and_indptr",
    "compute_slot_mappings",
    "compute_topk_scores",
    "cooperative_topk",
    "create_mega_mhc_workspace",
    "create_megagate_context",
    "deep_gemm_fp8_o_proj",
    "deepseek_v4_compressor",
    "deepseek_v4_sparse_attn_prefill",
    "dsv41_o_proj",
    "flash_mla",
    "flash_mla_sparse_fwd",
    "flash_mla_sparse_fwd_w8a8",
    "flash_mla_sparse_fwd_w8a8_int8",
    "flash_mla_with_kvcache",
    "flash_mla_with_kvcache_w8a8",
    "fused_add_rms_norm",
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
    "gate_sigmoid_mul",
    "gather_bf16_k_cache",
    "gather_conv_state",
    "gather_kda_state",
    "gdn_w8a16",
    "gdn_w8a16_int8",
    "gemma_rms_norm",
    "group_list_cumsum",
    "grouped_matmul",
    "hc_collapse",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "hcu_linear_bf16_fp32",
    "ihc_pre",
    "indexer_epilogue",
    "indexer_gemm_score",
    "insert_context_kv",
    "int8_einsum",
    "kda_gate_cumsum_triton",
    "kpool_state_compress",
    "lightning_attention",
    "lightning_indexer",
    "linear_decode_forward",
    "mamba_mixer",
    "marlin_gemm",
    "matmul_persistent",
    "mega_mhc",
    "mega_mhc_prepare",
    "mega_mhc_shifted",
    "mega_mhc_shifted_norm",
    "mega_mhc_shifted_partials",
    "megagate",
    "megamhc_shifted",
    "megamoe_fp8",
    "megamoe_fp8_hygon",
    "megamoe_int8",
    "megapreattention",
    "mhc_pre_broadcast",
    "mhc_shifted_post_pre",
    "moe_permute",
    "moe_unpermute",
    "pad_indexer_heads",
    "paged_scatter_triton",
    "per_token_group_quant_fp8",
    "persistent_topk",
    "ple_conv",
    "ple_state_scatter_",
    "prepare_megamoe_int8",
    "qsa_prepare",
    "qsa_sparse_paged_attention",
    "quant_lightning_indexer",
    "quantize_and_insert_k_cache",
    "quantize_gdn_state_int8",
    "qwen4_compress_norm_mrope_store_groups",
    "qwen4_hc_inject_combine",
    "qwen4_qsa_mqa_paged_dot",
    "qwen4_store_qsa_kv_rows",
    "rocm_sparse_attn_decode",
    "rocm_sparse_attn_prefill",
    "run_kda_projection_overlap",
    "save_partial_states",
    "scaled_int8_quant",
    "scatter_conv_state",
    "scatter_kda_state",
    "select_candidate_blocks_cooperative",
    "silu_and_mul_quant",
    "silu_and_mul_quant_out",
    "silu_mul_per_token_group_quant_fp8_colmajor",
    "split_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "SUPPORTED_FP8_DTYPE",
    "swiglu",
    "top_k_top_p",
    "topk_softplus_sqrt",
    "triton_ihc_pre",
    "triton_scaled_mm",
    "try_low_latency_gemm",
    "try_swiglu_with_activation_rounding_",
    "w8a8_block_int8_bmm",
    "w8a8_block_matmul",
]

# Former `fused` package exports, now living directly under the vendor package.
from flaggems_vllm.runtime.backend._hygon.ops.attention import (  # noqa: E402
    flash_attn_varlen_func_w8a8_int8,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (  # noqa: E402
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_inv_rope_fp8_quant import (  # noqa: E402
    fused_inv_rope_fp8_quant,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_marlin_moe import (  # noqa: E402
    fused_marlin_moe,
)
from flaggems_vllm.runtime.backend._hygon.ops.moe_sum import moe_sum  # noqa: E402
from flaggems_vllm.runtime.backend._hygon.ops.top_k_per_row_decode import (  # noqa: E402
    top_k_per_row_decode,
)
from flaggems_vllm.runtime.backend._hygon.ops.top_k_per_row_prefill import (  # noqa: E402
    top_k_per_row_prefill,
)

__all__ += [
    "flash_attn_varlen_func_w8a8_int8",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2",
    "fused_inv_rope_fp8_quant",
    "fused_marlin_moe",
    "moe_sum",
    "top_k_per_row_decode",
    "top_k_per_row_prefill",
]
