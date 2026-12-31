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


from flaggems_vllm.runtime.backend._ascend.ops.add_rms_norm import add_rms_norm
from flaggems_vllm.runtime.backend._ascend.ops.apply_grammar_bitmask import (
    apply_grammar_bitmask,
)
from flaggems_vllm.runtime.backend._ascend.ops.bad_words import apply_bad_words
from flaggems_vllm.runtime.backend._ascend.ops.batch_shard import gather_sampler_output
from flaggems_vllm.runtime.backend._ascend.ops.build_flashinfer_mixed_sparse_indices import (
    build_flashinfer_mixed_sparse_indices,
)
from flaggems_vllm.runtime.backend._ascend.ops.causal_conv1d_fn import causal_conv1d_fn
from flaggems_vllm.runtime.backend._ascend.ops.causal_conv1d_update import (
    causal_conv1d_update,
)
from flaggems_vllm.runtime.backend._ascend.ops.chunk_gated_delta_rule_fwd import (
    chunk_gated_delta_rule_fwd,
)
from flaggems_vllm.runtime.backend._ascend.ops.chunk_gla_fwd_o_gk import (
    chunk_gla_fwd_o_gk,
)
from flaggems_vllm.runtime.backend._ascend.ops.chunk_kda_fwd_intra import (
    chunk_kda_fwd_intra,
)
from flaggems_vllm.runtime.backend._ascend.ops.compress_norm_mrope import (
    qwen4_compress_norm_mrope_store_groups,
)
from flaggems_vllm.runtime.backend._ascend.ops.compressor import (
    build_compressor_metadata,
    compressor,
    compressor_prepared,
    prepare_compressor_workspace,
)
from flaggems_vllm.runtime.backend._ascend.ops.concat_and_cache_mla import (
    concat_and_cache_mla,
)
from flaggems_vllm.runtime.backend._ascend.ops.convert_fp8 import convert_fp8
from flaggems_vllm.runtime.backend._ascend.ops.cooperative_topk import cooperative_topk
from flaggems_vllm.runtime.backend._ascend.ops.cp_gather_indexer_k_quant_cache import (
    cp_gather_indexer_k_quant_cache,
)
from flaggems_vllm.runtime.backend._ascend.ops.deep_gemm_fp8_o_proj import (
    deep_gemm_fp8_o_proj,
)
from flaggems_vllm.runtime.backend._ascend.ops.deepseek_v4_attention_combine_topk_swa_indices import (
    combine_topk_swa_indices,
)
from flaggems_vllm.runtime.backend._ascend.ops.deepseek_v4_attention_compute_global_topk_indices_and_lens import (
    compute_global_topk_indices_and_lens,
)
from flaggems_vllm.runtime.backend._ascend.ops.deepseek_v4_attention_fused_q_kv_rmsnorm import (
    fused_q_kv_rmsnorm,
)
from flaggems_vllm.runtime.backend._ascend.ops.dequantize_and_gather_k_cache import (
    dequantize_and_gather_k_cache,
)
from flaggems_vllm.runtime.backend._ascend.ops.dsv41_o_proj import dsv41_o_proj
from flaggems_vllm.runtime.backend._ascend.ops.flash_mla import flash_mla
from flaggems_vllm.runtime.backend._ascend.ops.flash_mla_sparse_fwd_w8a8 import (
    flash_mla_sparse_fwd_w8a8,
)
from flaggems_vllm.runtime.backend._ascend.ops.flash_mla_with_kvcache import (
    flash_mla_with_kvcache,
)
from flaggems_vllm.runtime.backend._ascend.ops.flash_mla_with_kvcache_w8a8 import (
    flash_mla_with_kvcache_w8a8,
)
from flaggems_vllm.runtime.backend._ascend.ops.from_logits import from_logits
from flaggems_vllm.runtime.backend._ascend.ops.fused_add_rms_norm import (
    fused_add_rms_norm,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_kv_rope_insert import (
    fused_deepseek_v4_kv_rope_insert,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_indexer_weight_scale import (
    fused_indexer_weight_scale,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_inv_rope_int8_quant import (
    fused_inv_rope_int8_quant,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_kda_gate import fused_kda_gate
from flaggems_vllm.runtime.backend._ascend.ops.fused_kda_gate_chunk_cumsum import (
    fused_kda_gate_chunk_cumsum,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
    fused_kimi_k3_mla_decode_q_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    fused_kimi_k3_mla_decode_q_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    fused_kimi_k3_mla_key_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    fused_kimi_k3_mla_key_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe import fused_marlin_moe
from flaggems_vllm.runtime.backend._ascend.ops.fused_mla_kv_concat import (
    fused_mla_kv_concat,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import (
    dispatch_fused_moe_kernel,
    fused_experts_impl,
    invoke_fused_moe_triton_kernel,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_norm_rope import fused_norm_rope
from flaggems_vllm.runtime.backend._ascend.ops.fused_q import fused_q
from flaggems_vllm.runtime.backend._ascend.ops.fused_q_cutedsl import fused_q_cutedsl
from flaggems_vllm.runtime.backend._ascend.ops.fused_qk_norm_rope import (
    fused_qk_norm_rope,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_qk_rmsnorm_rope_gate import (
    fused_qk_rmsnorm_rope_gate,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_save_compress_norm import (
    fused_save_compress_norm,
)
from flaggems_vllm.runtime.backend._ascend.ops.gate_sigmoid_mul import gate_sigmoid_mul
from flaggems_vllm.runtime.backend._ascend.ops.gather_block_tables import (
    gather_block_tables,
)
from flaggems_vllm.runtime.backend._ascend.ops.gather_conv_state import (
    gather_conv_state,
)
from flaggems_vllm.runtime.backend._ascend.ops.gather_kda_state import gather_kda_state
from flaggems_vllm.runtime.backend._ascend.ops.gdn_w8a16_int8 import (
    chunk_gated_delta_rule_w8a16_int8,
    gdn_w8a16_int8,
    quantize_gdn_state_int8,
)
from flaggems_vllm.runtime.backend._ascend.ops.gemma4_fused_routing_kernel_triton import (
    gemma4_fused_routing_kernel_triton,
)
from flaggems_vllm.runtime.backend._ascend.ops.gemma_rms_norm import gemma_rms_norm
from flaggems_vllm.runtime.backend._ascend.ops.gptq_shuffle import gptq_shuffle
from flaggems_vllm.runtime.backend._ascend.ops.group_list_cumsum import (
    group_list_cumsum,
)
from flaggems_vllm.runtime.backend._ascend.ops.grouped_gemma_rmsnorm import (
    grouped_gemma_rmsnorm,
)
from flaggems_vllm.runtime.backend._ascend.ops.grouped_matmul import grouped_matmul
from flaggems_vllm.runtime.backend._ascend.ops.grouped_topk import grouped_topk
from flaggems_vllm.runtime.backend._ascend.ops.hc_collapse import hc_collapse
from flaggems_vllm.runtime.backend._ascend.ops.hc_combine import hc_combine
from flaggems_vllm.runtime.backend._ascend.ops.hc_combine_norm import hc_combine_norm
from flaggems_vllm.runtime.backend._ascend.ops.hc_down_silu import hc_down_silu
from flaggems_vllm.runtime.backend._ascend.ops.hc_expand import hc_expand
from flaggems_vllm.runtime.backend._ascend.ops.hc_gate_mix import hc_gate_mix
from flaggems_vllm.runtime.backend._ascend.ops.hc_silu import hc_silu
from flaggems_vllm.runtime.backend._ascend.ops.hc_split_sinkhorn import (
    hc_split_sinkhorn,
)
from flaggems_vllm.runtime.backend._ascend.ops.hyperconnection import (
    qwen4_hc_inject_combine,
)
from flaggems_vllm.runtime.backend._ascend.ops.ihc_pre import ihc_pre, triton_ihc_pre
from flaggems_vllm.runtime.backend._ascend.ops.indexer_epilogue import indexer_epilogue
from flaggems_vllm.runtime.backend._ascend.ops.indexer_gemm_score import (
    indexer_gemm_score,
)
from flaggems_vllm.runtime.backend._ascend.ops.indexer_k_quant_and_cache import (
    indexer_k_quant_and_cache,
)
from flaggems_vllm.runtime.backend._ascend.ops.insert_context_kv import (
    insert_context_kv,
)
from flaggems_vllm.runtime.backend._ascend.ops.int8_einsum import int8_einsum
from flaggems_vllm.runtime.backend._ascend.ops.kda_gate_cumsum import (
    kda_gate_cumsum_triton,
)
from flaggems_vllm.runtime.backend._ascend.ops.kda_recoverssm_verify import (
    kda_recoverssm_verify,
)
from flaggems_vllm.runtime.backend._ascend.ops.kpool_state_compress import (
    glm5_next_kpool_state_compress_and_write_cache_triton as kpool_state_compress,
)
from flaggems_vllm.runtime.backend._ascend.ops.kv_rmsnorm_rope_cache import (
    kv_rmsnorm_rope_cache,
)
from flaggems_vllm.runtime.backend._ascend.ops.lightning_attention import (
    lightning_attention,
)
from flaggems_vllm.runtime.backend._ascend.ops.lightning_indexer import (
    lightning_indexer,
)
from flaggems_vllm.runtime.backend._ascend.ops.linear_decode_forward import (
    linear_decode_forward,
)
from flaggems_vllm.runtime.backend._ascend.ops.logprob import compute_topk_scores
from flaggems_vllm.runtime.backend._ascend.ops.mamba_mixer import mamba_mixer
from flaggems_vllm.runtime.backend._ascend.ops.marlin_gemm import marlin_gemm
from flaggems_vllm.runtime.backend._ascend.ops.matmul_persistent import (
    matmul_persistent,
)
from flaggems_vllm.runtime.backend._ascend.ops.megagate import megagate
from flaggems_vllm.runtime.backend._ascend.ops.megamhc import (
    create_mega_mhc_context,
    mega_mhc,
)
from flaggems_vllm.runtime.backend._ascend.ops.megamoe import megamoe, prepare_megamoe
from flaggems_vllm.runtime.backend._ascend.ops.mhc_post import mhc_post
from flaggems_vllm.runtime.backend._ascend.ops.mhc_pre import npu_mhc_pre_clamp_sinkhorn
from flaggems_vllm.runtime.backend._ascend.ops.mhc_pre_broadcast import (
    mhc_pre_broadcast,
)
from flaggems_vllm.runtime.backend._ascend.ops.mhc_shifted_post_pre import (
    mhc_shifted_post_pre,
)
from flaggems_vllm.runtime.backend._ascend.ops.minimax_qknorm_rope_cache import (
    minimax_qknorm_rope_cache,
)
from flaggems_vllm.runtime.backend._ascend.ops.muse_spark_mul_tanh_soft_cap import (
    muse_spark_mul_tanh_soft_cap,
)
from flaggems_vllm.runtime.backend._ascend.ops.ngram_compute_n_gram_ids import (
    ngram_compute_n_gram_ids,
)
from flaggems_vllm.runtime.backend._ascend.ops.pack_seq import pack_seq_triton
from flaggems_vllm.runtime.backend._ascend.ops.pad_indexer_heads import (
    pad_indexer_heads,
)
from flaggems_vllm.runtime.backend._ascend.ops.paged_kv_block_gather import (
    paged_kv_block_gather,
)
from flaggems_vllm.runtime.backend._ascend.ops.paged_scatter import paged_scatter_triton
from flaggems_vllm.runtime.backend._ascend.ops.per_token_group_quant_fp8 import (
    SUPPORTED_FP8_DTYPE,
    per_token_group_quant_fp8,
)
from flaggems_vllm.runtime.backend._ascend.ops.per_token_quant_int8 import (
    per_token_quant_int8,
)
from flaggems_vllm.runtime.backend._ascend.ops.persistent_topk import persistent_topk
from flaggems_vllm.runtime.backend._ascend.ops.ple_conv import ple_conv
from flaggems_vllm.runtime.backend._ascend.ops.ple_state import ple_state_scatter_
from flaggems_vllm.runtime.backend._ascend.ops.qsa import qwen4_store_qsa_kv_rows
from flaggems_vllm.runtime.backend._ascend.ops.qsa_compress_groups_with_ratio import (
    qsa_compress_groups_with_ratio,
)
from flaggems_vllm.runtime.backend._ascend.ops.qsa_mqa import qwen4_qsa_mqa_paged_dot
from flaggems_vllm.runtime.backend._ascend.ops.qsa_prepare import qsa_prepare
from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode import (
    qsa_select_paged_decode,
)
from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill import (
    qsa_select_paged_prefill,
)
from flaggems_vllm.runtime.backend._ascend.ops.qsa_sparse_paged_attention import (
    qsa_sparse_paged_attention_vllm as qsa_sparse_paged_attention,
)
from flaggems_vllm.runtime.backend._ascend.ops.quant_lightning_indexer import (
    quant_lightning_indexer,
)
from flaggems_vllm.runtime.backend._ascend.ops.quantize_and_insert_k_cache import (
    quantize_and_insert_k_cache,
)
from flaggems_vllm.runtime.backend._ascend.ops.rejection_sampler import rejection_sample
from flaggems_vllm.runtime.backend._ascend.ops.reshape_and_cache_flash import (
    reshape_and_cache_flash,
)
from flaggems_vllm.runtime.backend._ascend.ops.rms_norm_dynamic_per_token_quant import (
    rms_norm_dynamic_per_token_quant,
)
from flaggems_vllm.runtime.backend._ascend.ops.rotary_embedding import (
    apply_rotary_pos_emb,
)

try:
    from flaggems_vllm.runtime.backend._ascend.ops.run_kda_projection_overlap import (
        run_kda_projection_overlap,
    )
except ImportError:  # pragma: no cover - the fused kernels are absent upstream

    def run_kda_projection_overlap(*args, **kwargs):
        raise RuntimeError("run_kda_projection_overlap requires the fused kernels")


from flaggems_vllm.runtime.backend._ascend.ops.scaled_int8_quant import (
    scaled_int8_quant,
)
from flaggems_vllm.runtime.backend._ascend.ops.scatter_conv_state import (
    scatter_conv_state,
)
from flaggems_vllm.runtime.backend._ascend.ops.scatter_kda_state import (
    scatter_kda_state,
)
from flaggems_vllm.runtime.backend._ascend.ops.select_candidate_blocks_cooperative import (
    select_candidate_blocks_cooperative,
)
from flaggems_vllm.runtime.backend._ascend.ops.silu_and_mul_quant import (
    silu_and_mul_quant,
    silu_and_mul_quant_out,
)
from flaggems_vllm.runtime.backend._ascend.ops.silu_and_mul_with_clamp import (
    silu_and_mul_with_clamp,
    silu_and_mul_with_clamp_out,
)
from flaggems_vllm.runtime.backend._ascend.ops.silu_mul_per_token_group_quant_fp8_colmajor import (
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from flaggems_vllm.runtime.backend._ascend.ops.skip_layernorm import skip_layer_norm
from flaggems_vllm.runtime.backend._ascend.ops.slot_mappings import (
    compute_slot_mappings,
)
from flaggems_vllm.runtime.backend._ascend.ops.sparse_attn_sharedkv import (
    sparse_attn_sharedkv,
)
from flaggems_vllm.runtime.backend._ascend.ops.sparse_flash_attention import (
    sparse_flash_attention,
)
from flaggems_vllm.runtime.backend._ascend.ops.split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    split_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._ascend.ops.swiglu import swiglu
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_decode import (
    top_k_per_row_decode,
)
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (
    top_k_per_row_prefill,
)
from flaggems_vllm.runtime.backend._ascend.ops.top_k_top_p import top_k_top_p
from flaggems_vllm.runtime.backend._ascend.ops.topk_softplus_sqrt import (
    topk_softplus_sqrt,
)
from flaggems_vllm.runtime.backend._ascend.ops.trace_replay import apply_trace_tokens
from flaggems_vllm.runtime.backend._ascend.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
)
from flaggems_vllm.runtime.backend._ascend.ops.try_low_latency_gemm import (
    try_low_latency_gemm,
)
from flaggems_vllm.runtime.backend._ascend.ops.unpack_seq import unpack_seq_triton
from flaggems_vllm.runtime.backend._ascend.ops.v2_apply_penalties import (
    v2_apply_penalties,
)
from flaggems_vllm.runtime.backend._ascend.ops.v2_apply_temperature import (
    v2_apply_temperature,
)
from flaggems_vllm.runtime.backend._ascend.ops.vocab_parallel_embedding import (
    vocab_parallel_embedding,
)
from flaggems_vllm.runtime.backend._ascend.ops.w8a8_block_int8_matmul import (
    w8a8_block_int8_matmul,
)
from flaggems_vllm.runtime.backend._ascend.ops.watermark import draft_watermarking_mask
from flaggems_vllm.runtime.backend._ascend.ops.zero_block_ids import zero_block_ids
from flaggems_vllm.utils import triton_version_utils

w8a8_block_matmul = w8a8_block_int8_matmul

__all__ = [
    "add_rms_norm",
    "apply_bad_words",
    "apply_grammar_bitmask",
    "apply_rotary_pos_emb",
    "apply_trace_tokens",
    "build_compressor_metadata",
    "build_flashinfer_mixed_sparse_indices",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule_fwd",
    "chunk_gated_delta_rule_w8a16_int8",
    "chunk_gla_fwd_o_gk",
    "chunk_kda_fwd_intra",
    "combine_topk_swa_indices",
    "compressor",
    "compressor_prepared",
    "compute_global_topk_indices_and_lens",
    "compute_slot_mappings",
    "compute_topk_scores",
    "concat_and_cache_mla",
    "convert_fp8",
    "cooperative_topk",
    "cp_gather_indexer_k_quant_cache",
    "create_mega_mhc_context",
    "deep_gemm_fp8_o_proj",
    "dequantize_and_gather_k_cache",
    "dispatch_fused_moe_kernel",
    "draft_watermarking_mask",
    "dsv41_o_proj",
    "flash_mla",
    "flash_mla_sparse_fwd_w8a8",
    "flash_mla_with_kvcache",
    "flash_mla_with_kvcache_w8a8",
    "from_logits",
    "fused_add_rms_norm",
    "fused_deepseek_v4_kv_rope_insert",
    "fused_experts_impl",
    "fused_indexer_weight_scale",
    "fused_inv_rope_int8_quant",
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
    "fused_q_kv_rmsnorm",
    "fused_qk_norm_rope",
    "fused_qk_rmsnorm_rope_gate",
    "fused_save_compress_norm",
    "gate_sigmoid_mul",
    "gather_block_tables",
    "gather_conv_state",
    "gather_kda_state",
    "gather_sampler_output",
    "gdn_w8a16_int8",
    "gemma4_fused_routing_kernel_triton",
    "gemma_rms_norm",
    "gptq_shuffle",
    "group_list_cumsum",
    "grouped_gemma_rmsnorm",
    "grouped_matmul",
    "grouped_topk",
    "hc_collapse",
    "hc_combine",
    "hc_combine_norm",
    "hc_down_silu",
    "hc_expand",
    "hc_gate_mix",
    "hc_silu",
    "hc_split_sinkhorn",
    "ihc_pre",
    "indexer_epilogue",
    "indexer_gemm_score",
    "indexer_k_quant_and_cache",
    "insert_context_kv",
    "int8_einsum",
    "invoke_fused_moe_triton_kernel",
    "kda_gate_cumsum_triton",
    "kda_recoverssm_verify",
    "kpool_state_compress",
    "kv_rmsnorm_rope_cache",
    "lightning_attention",
    "lightning_indexer",
    "linear_decode_forward",
    "mamba_mixer",
    "marlin_gemm",
    "matmul_persistent",
    "mega_mhc",
    "megagate",
    "megamoe",
    "mhc_post",
    "mhc_pre_broadcast",
    "mhc_shifted_post_pre",
    "minimax_qknorm_rope_cache",
    "muse_spark_mul_tanh_soft_cap",
    "ngram_compute_n_gram_ids",
    "npu_mhc_pre_clamp_sinkhorn",
    "pack_seq_triton",
    "pad_indexer_heads",
    "paged_kv_block_gather",
    "paged_scatter_triton",
    "per_token_group_quant_fp8",
    "per_token_quant_int8",
    "persistent_topk",
    "ple_conv",
    "ple_state_scatter_",
    "prepare_compressor_workspace",
    "prepare_megamoe",
    "qsa_compress_groups_with_ratio",
    "qsa_prepare",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
    "qsa_sparse_paged_attention",
    "quant_lightning_indexer",
    "quantize_and_insert_k_cache",
    "quantize_gdn_state_int8",
    "qwen4_compress_norm_mrope_store_groups",
    "qwen4_hc_inject_combine",
    "qwen4_qsa_mqa_paged_dot",
    "qwen4_store_qsa_kv_rows",
    "rejection_sample",
    "reshape_and_cache_flash",
    "rms_norm_dynamic_per_token_quant",
    "run_kda_projection_overlap",
    "scaled_int8_quant",
    "scatter_conv_state",
    "scatter_kda_state",
    "select_candidate_blocks_cooperative",
    "silu_and_mul_quant",
    "silu_and_mul_quant_out",
    "silu_and_mul_with_clamp",
    "silu_and_mul_with_clamp_out",
    "silu_mul_per_token_group_quant_fp8_colmajor",
    "skip_layer_norm",
    "sparse_attn_sharedkv",
    "sparse_flash_attention",
    "split_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "SUPPORTED_FP8_DTYPE",
    "swiglu",
    "top_k_per_row_decode",
    "top_k_per_row_prefill",
    "top_k_top_p",
    "topk_softplus_sqrt",
    "triton_ihc_pre",
    "triton_reshape_and_cache_flash",
    "try_low_latency_gemm",
    "unpack_seq_triton",
    "v2_apply_penalties",
    "v2_apply_temperature",
    "vocab_parallel_embedding",
    "w8a8_block_int8_matmul",
    "w8a8_block_matmul",
    "zero_block_ids",
]

# Former `fused` package exports, now living directly under the vendor package.
from flaggems_vllm.runtime.backend._ascend.ops.attention import (  # noqa: E402
    flash_attn_varlen_func,
    flash_attn_varlen_func_w8a8,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (  # noqa: E402
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2,
)
from flaggems_vllm.runtime.backend._ascend.ops.moe_sum import moe_sum  # noqa: E402

__all__ += [
    "flash_attn_varlen_func",
    "flash_attn_varlen_func_w8a8",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2",
    "moe_sum",
]

# BSND FlashAttention binds the Ascend PIPE enum at import time.
if triton_version_utils.has_triton_tle_attrs(("dsa.ascend.PIPE",)):
    from flaggems_vllm.runtime.backend._ascend.ops.flash_attention_bsnd import (
        flash_attention_bsnd,
        flash_attention_forward,
    )

    __all__ += [
        "flash_attention_bsnd",
        "flash_attention_forward",
    ]
