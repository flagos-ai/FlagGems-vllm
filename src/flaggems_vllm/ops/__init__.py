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

# isort: off
from flaggems_vllm.ops.paged_causal_attention import (
    is_paged_causal_attention_available,
    paged_causal_attention,
)
from flaggems_vllm.ops.paged_prefix_window_attention import (
    is_paged_prefix_window_attention_available,
    paged_prefix_window_attention,
)
from flaggems_vllm.ops.moe_unpermute import moe_unpermute
from flaggems_vllm.ops.mamba_mixer2 import mamba_mixer2, mamba_mixer2_forward
from flaggems_vllm.ops.moe_permute import (
    MoEPermuteScratch,
    get_moe_permute_scratch,
    moe_permute,
)
from flaggems_vllm.ops.run_kda_projection_overlap import run_kda_projection_overlap
from flaggems_vllm.ops.quantize_and_insert_k_cache import quantize_and_insert_k_cache
from flaggems_vllm.ops.batch_shard import gather_sampler_output
from flaggems_vllm.ops.speculator import pad_trailing_draft_slots
from flaggems_vllm.ops.act_quant import act_quant_triton
from flaggems_vllm.ops.add_rms_norm import add_rms_norm
from flaggems_vllm.ops.logit_bias import apply_logit_bias
from flaggems_vllm.ops.apply_repetition_penalties import apply_repetition_penalties
from flaggems_vllm.ops.matmul_persistent import matmul_persistent
from flaggems_vllm.ops.top_k_top_p import top_k_top_p
from flaggems_vllm.ops.trace_replay import apply_trace_tokens
from flaggems_vllm.ops.attn_res import attn_res
from flaggems_vllm.ops.bad_words import apply_bad_words
from flaggems_vllm.ops.apply_grammar_bitmask import apply_grammar_bitmask
from flaggems_vllm.ops.beam_search_score import beam_search_score, beam_search_score_
from flaggems_vllm.ops.bf16_paged_mqa_logits import (
    bf16_paged_mqa_logits,
    bf16_paged_mqa_prefill_logits,
)
from flaggems_vllm.ops.bincount import bincount
from flaggems_vllm.ops.build_flashinfer_mixed_sparse_indices import (
    build_flashinfer_mixed_sparse_indices,
)
from flaggems_vllm.ops.cast_sigmoid import cast_sigmoid
from flaggems_vllm.ops.chunk_gated_delta_rule import chunk_gated_delta_rule
from flaggems_vllm.ops.chunk_kda_fwd_h import chunk_kda_fwd_h
from flaggems_vllm.ops.concat_and_cache_mla import concat_and_cache_mla
from flaggems_vllm.ops.concat_mla_q import concat_mla_q
from flaggems_vllm.ops.convert_fp8 import convert_fp8
from flaggems_vllm.ops.fused_kda_gate import fused_kda_gate
from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
    fused_kimi_k3_mla_decode_q_concat_ds_mla_insert,
)
from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    fused_kimi_k3_mla_decode_q_concat_kv_cache_insert,
)
from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    fused_kimi_k3_mla_key_concat_ds_mla_insert,
)
from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    fused_kimi_k3_mla_key_concat_kv_cache_insert,
)
from flaggems_vllm.ops.fused_kimi_k3_mla_kv_concat import fused_kimi_k3_mla_kv_concat
from flaggems_vllm.ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.ops.cooperative_topk import cooperative_topk
from flaggems_vllm.ops.cp_gather_indexer_k_quant_cache import (
    cp_gather_indexer_k_quant_cache,
)
from flaggems_vllm.ops.cross_entropy_loss import cross_entropy_loss
from flaggems_vllm.ops.cutlass_scaled_mm import cutlass_scaled_mm
from flaggems_vllm.ops.deep_gemm_fp8_o_proj import deep_gemm_fp8_o_proj
from flaggems_vllm.ops.deepseek_v4_attention_combine_topk_swa_indices import (
    combine_topk_swa_indices,
)
from flaggems_vllm.ops.deepseek_v4_attention_compute_global_topk_indices_and_lens import (
    compute_global_topk_indices_and_lens,
)
from flaggems_vllm.ops.deepseek_v4_attention_dequantize_and_gather_k_cache import (
    dequantize_and_gather_k_cache,
)
from flaggems_vllm.ops.deepseek_v4_attention_fused_q_kv_rmsnorm import (
    fused_q_kv_rmsnorm,
)
from flaggems_vllm.ops.watermark import draft_watermarking_mask
from flaggems_vllm.ops.DSA.bin_topk import bucket_sort_topk
from flaggems_vllm.ops.FLA import (
    chunk_gated_delta_rule_fwd,
    chunk_gla_fwd_o_gk,
    chunk_kda,
    chunk_kda_fwd,
    chunk_kda_fwd_with_cumulative_g,
    chunk_kda_scaled_dot_kkt_fwd,
    chunk_kda_fwd_intra,
    chunk_kda_fwd_intra_token_parallel,
    chunk_kda_with_fused_gate,
    chunk_kda_with_fused_gate_fwd,
    fused_kda_gate_beta,
    fused_recurrent_gated_delta_rule_fwd,
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_recurrent_kda_fwd,
    fused_recurrent_kda_packed_decode,
    fused_sigmoid_gating_delta_rule_update,
    recompute_w_u_fwd,
)
from flaggems_vllm.ops.dsv41_o_proj import dsv41_o_proj
from flaggems_vllm.ops.gate_sigmoid_mul import gate_sigmoid_mul
from flaggems_vllm.ops.gdn_w8a16 import gdn_w8a16
from flaggems_vllm.ops.gptq_shuffle import gptq_shuffle
from flaggems_vllm.ops.gumbel_sample import gumbel_sample
from flaggems_vllm.ops.attention import (
    flash_attention_forward,
    flash_attn_varlen_func,
    flash_attn_varlen_opt_func,
)
from flaggems_vllm.ops.flash_attn_varlen_func_w8a8_fp8 import (
    flash_attn_varlen_func_w8a8_fp8,
)
from flaggems_vllm.ops.flash_mla import flash_mla
from flaggems_vllm.ops.flash_mla_paged_causal_prefill import (
    flash_mla_paged_causal_prefill,
)
from flaggems_vllm.ops.flash_mla_sparse_fwd_w8a8 import (
    flash_mla_sparse_fwd_w8a8,
)
from flaggems_vllm.ops.flash_mla_sparse_spatial_prefill import (
    flash_mla_sparse_spatial_prefill,
)
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
    flash_mla_with_kvcache_w8a8,
)
from flaggems_vllm.ops.flash_mla_with_kvcache import flash_mla_with_kvcache
from flaggems_vllm.ops.flashmla_sparse import flash_mla_sparse_fwd
from flaggems_vllm.ops.expand_pools_and_append_tail import expand_pools_and_append_tail
from flaggems_vllm.ops.fp8_einsum import fp8_einsum

from flaggems_vllm.ops.fp8_fp4_mqa_logits import fp8_fp4_mqa_logits
from flaggems_vllm.ops.fp8_fp4_paged_mqa_logits import fp8_fp4_paged_mqa_logits
from flaggems_vllm.ops.fp8_fp4_paged_mqa_logits_graph import (
    fp8_fp4_paged_mqa_logits_graph,
)
from flaggems_vllm.ops.from_logits import from_logits
from flaggems_vllm.ops.ngram_compute_n_gram_ids import ngram_compute_n_gram_ids
from flaggems_vllm.ops.gather_block_tables import gather_block_tables
from flaggems_vllm.ops.fused_add_rms_norm import fused_add_rms_norm
from flaggems_vllm.ops.fused_q import fused_q
from flaggems_vllm.ops.fused_allreduce_rms_norm import (
    fused_allreduce_rms_norm,
)
from flaggems_vllm.ops.fused_matmul_reduce_scatter import (
    GemmReduceScatterConfig,
    clear_fused_matmul_reduce_scatter_cache,
    configure_fused_matmul_reduce_scatter,
    fused_matmul_reduce_scatter,
)
from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import (
    fused_deepseek_v4_kv_rope_insert,
)
from flaggems_vllm.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert,
)
from flaggems_vllm.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert,
)
from flaggems_vllm.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2,
)
from flaggems_vllm.ops.fused_save_compress_norm import fused_save_compress_norm
from flaggems_vllm.ops.fused_inv_rope_fp8_quant import fused_inv_rope_fp8_quant
from flaggems_vllm.ops.fused_kda_gate_chunk_cumsum import fused_kda_gate_chunk_cumsum
from flaggems_vllm.ops.fused_indexer_k_norm import fused_indexer_k_norm
from flaggems_vllm.ops.fused_indexer_q_rope_quant import fused_indexer_q_rope_quant
from flaggems_vllm.ops.fused_indexer_weight_scale import (
    fused_indexer_weight_scale,
)
from flaggems_vllm.ops.fused_marlin_moe import fused_marlin_moe
from flaggems_vllm.ops.fused_moe import (
    dispatch_fused_moe_kernel,
    fused_experts_impl,
    invoke_fused_moe_triton_kernel,
)
from flaggems_vllm.ops.fused_moe_lora import fused_moe_lora
from flaggems_vllm.ops.geglu import dgeglu, geglu
from flaggems_vllm.ops.gelu_and_mul import gelu_and_mul
from flaggems_vllm.ops.gemma4_fused_routing_kernel_triton import (
    gemma4_fused_routing_kernel_triton,
)
from flaggems_vllm.ops.gemma_rms_norm import gemma_rms_norm
from flaggems_vllm.ops.get_mla_metadata import get_mla_metadata
from flaggems_vllm.ops.input_batch import get_num_sampled_and_rejected
from flaggems_vllm.ops.grouped_topk import grouped_topk
from flaggems_vllm.ops.hc_expand import hc_expand
from flaggems_vllm.ops.indexer_k_quant_and_cache import indexer_k_quant_and_cache
from flaggems_vllm.ops.insert_context_kv import insert_context_kv
from flaggems_vllm.ops.instance_norm import instance_norm
from flaggems_vllm.ops.lightning_indexer import lightning_indexer
from flaggems_vllm.ops.logprob import compute_topk_scores
from flaggems_vllm.ops.lora_expand import lora_expand
from flaggems_vllm.ops.ihc import (
    ihc_post,
    triton_ihc_post,
    ihc_pre,
    triton_ihc_pre,
)
from flaggems_vllm.ops.mhc import (
    MixLayout,
    hc_head_fused_kernel,
    hc_split_sinkhorn,
    mhc_post,
    mhc_pre,
    mhc_pre_broadcast,
    mhc_shifted_post_pre,
)
from flaggems_vllm.ops.min_p import apply_min_p
from flaggems_vllm.ops.ple_gate import ple_gate
from flaggems_vllm.ops.dsv4_topk import dsv4_topk
from flaggems_vllm.ops.qwen4 import (
    NULL_BLOCK_ID,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_down_silu,
    ple_conv,
    ple_short_conv_,
    ple_gate_norm,
    ple_gate_norm_,
    ple_prefill_short_conv_,
    qsa_compress_groups_with_ratio,
    qsa_compress_norm_mrope_store_groups,
    qsa_mqa_paged,
    qsa_sparse_paged_attention,
    qsa_store_cache_rows,
    qsa_store_kv_cache_rows,
    qwen4_hc_combine_norm,
    ple_state_gather,
    ple_state_scatter_,
    qwen4_compress_norm_mrope_store_groups,
    qwen4_grouped_gemma_rmsnorm,
    qwen4_hc_gate_reduce,
    qwen4_hc_inject_combine,
    qwen4_qsa_mqa_paged_dot,
    qwen4_store_qsa_kv_rows,
    qwen4_vendor_compress_qsa_groups,
    qwen4_vendor_qsa_mqa_paged,
    qwen4_vendor_store_qsa_rows,
    qsa_prepare,
    qsa_select_paged_decode,
    qsa_select_paged_prefill,
)
from flaggems_vllm.ops.lora_shrink import lora_shrink
from flaggems_vllm.ops.minimax_m3_sparse_attn import (
    minimax_m3_sparse_attn,
    minimax_m3_sparse_attn_decode,
)
from flaggems_vllm.ops.minimax_qknorm_rope_cache import minimax_qknorm_rope_cache
from flaggems_vllm.ops.moe_align_block_size import (
    moe_align_block_size,
    moe_align_block_size_no_tle,
    moe_align_block_size_triton,
)
from flaggems_vllm.ops.moe_sum import moe_sum
from flaggems_vllm.ops.marlin_gemm import marlin_gemm
from flaggems_vllm.ops.mrope import mrope
from flaggems_vllm.ops.mul import mul, mul_
from flaggems_vllm.ops.muse_spark_mul_tanh_soft_cap import (
    muse_spark_mul_tanh_soft_cap,
)
from flaggems_vllm.ops.mv import mv
from flaggems_vllm.ops.outer import outer
from flaggems_vllm.ops.pack_seq import pack_seq_triton
from flaggems_vllm.ops.paged_kv_block_gather import paged_kv_block_gather
from flaggems_vllm.ops.paged_kv_block_gather_packed import paged_kv_block_gather_packed
from flaggems_vllm.ops.FLA import (
    parallel_nsa,
    parallel_nsa_compression,
)
from flaggems_vllm.ops.per_token_group_quant_fp8 import (
    SUPPORTED_FP8_DTYPE,
    per_token_group_quant_fp8,
)
from flaggems_vllm.ops.per_token_quant_int8 import per_token_quant_int8
from flaggems_vllm.ops.permute_copy import permute_copy
from flaggems_vllm.ops.persistent_topk import persistent_topk
from flaggems_vllm.ops.reglu import dreglu, reglu
from flaggems_vllm.ops.rejection_sampler import gather_draft_sampled, rejection_sample
from flaggems_vllm.ops.reshape_and_cache import reshape_and_cache
from flaggems_vllm.ops.reshape_and_cache_flash import reshape_and_cache_flash
from flaggems_vllm.ops.reshape_and_cache_flash_strided import (
    reshape_and_cache_flash_strided,
)
from flaggems_vllm.ops.rms_norm_dynamic_per_token_quant import (
    rms_norm_dynamic_per_token_quant,
)
from flaggems_vllm.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
)
from flaggems_vllm.ops.triton_reshape_and_cache_flash_per_token_head_quant import (
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from flaggems_vllm.ops.rotary_embedding import apply_rotary_pos_emb
from flaggems_vllm.ops.router_gemm import router_gemm
from flaggems_vllm.ops.rwkv_ka_fusion import rwkv_ka_fusion
from flaggems_vllm.ops.rwkv_mm_sparsity import rwkv_mm_sparsity
from flaggems_vllm.ops.scaled_int8_quant import scaled_int8_quant
from flaggems_vllm.ops.scaled_int8_quant_dynamic_bf16 import (
    scaled_int8_quant_dynamic_bf16,
)
from flaggems_vllm.ops.select_candidate_blocks_cooperative import (
    select_candidate_blocks_cooperative,
)
from flaggems_vllm.ops.silu_and_mul import silu_and_mul, silu_and_mul_out
from flaggems_vllm.ops.silu_and_mul_dynamic_int8_quant import (
    silu_and_mul_dynamic_int8_quant,
)
from flaggems_vllm.ops.silu_and_mul_with_clamp import (
    silu_and_mul_with_clamp,
    silu_and_mul_with_clamp_out,
)
from flaggems_vllm.ops.silu_and_mul_quant import (
    silu_and_mul_quant,
    silu_and_mul_quant_out,
)
from flaggems_vllm.ops.silu_mul_per_token_group_quant_fp8_colmajor import (
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from flaggems_vllm.ops.skip_layernorm import skip_layer_norm
from flaggems_vllm.ops.sparse_attention import sparse_attn_triton
from flaggems_vllm.ops.split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    split_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.ops.stage_deepseek_v4_mega_moe_inputs import (
    stage_deepseek_v4_mega_moe_inputs,
)
from flaggems_vllm.ops.swiglu import dswiglu, swiglu
from flaggems_vllm.ops.thinking_budget import apply_thinking_budget
from flaggems_vllm.ops.top_k_per_row_decode import top_k_per_row_decode
from flaggems_vllm.ops.top_k_per_row_prefill import top_k_per_row_prefill
from flaggems_vllm.ops.topk_softmax import topk_softmax
from flaggems_vllm.ops.topk_softplus_sqrt import topk_softplus_sqrt
from flaggems_vllm.ops.triton_scaled_mm import triton_scaled_mm
from flaggems_vllm.ops.triton_unified_attention import triton_unified_attention
from flaggems_vllm.ops.try_low_latency_gemm import try_low_latency_gemm
from flaggems_vllm.ops.unpack_seq import unpack_seq_triton
from flaggems_vllm.ops import v2_gumbel_rng
from flaggems_vllm.ops.v2_apply_grammar_bitmask import v2_apply_grammar_bitmask
from flaggems_vllm.ops.v2_apply_penalties import v2_apply_penalties
from flaggems_vllm.ops.v2_apply_temperature import v2_apply_temperature
from flaggems_vllm.ops.v2_penalty_bincount import v2_penalty_bincount
from flaggems_vllm.ops.vocab_parallel_embedding import vocab_parallel_embedding
from flaggems_vllm.ops.weightnorm import (
    weight_norm_interface,
    weight_norm_interface_backward,
)
from flaggems_vllm.ops.weight_norm import weight_norm

# isort: on

from flaggems_vllm.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from flaggems_vllm.ops.data_movement import (
    concat_query,
    contiguous_copy,
    copy_to,
    gather_rows,
    gather_state_rows,
    pad_attention_heads,
    scatter_decode_tokens,
    scatter_state_rows,
    zero_state_rows,
)
from flaggems_vllm.ops.fp32_router_gemm import fp32_router_gemm
from flaggems_vllm.ops.fused_minimax_m3_qknorm_rope_kv_insert import (
    fused_minimax_m3_qknorm_rope_kv_insert,
)
from flaggems_vllm.ops.fused_mla_kv_concat import fused_mla_kv_concat
from flaggems_vllm.ops.fused_norm_rope import fused_norm_rope
from flaggems_vllm.ops.fused_q_cutedsl import (
    fused_q_cutedsl,
    is_fused_q_cutedsl_supported,
)
from flaggems_vllm.ops.fused_qk_norm_rope import fused_qk_norm_rope
from flaggems_vllm.ops.fused_qk_rmsnorm_rope_gate import fused_qk_rmsnorm_rope_gate
from flaggems_vllm.ops.gather_and_maybe_dequant_cache import (
    gather_and_maybe_dequant_cache,
)
from flaggems_vllm.ops.hc_collapse import hc_collapse
from flaggems_vllm.ops.hc_combine_norm import hc_combine_norm
from flaggems_vllm.ops.hc_gate_mix import hc_gate_mix
from flaggems_vllm.ops.hc_silu import hc_silu
from flaggems_vllm.ops.kda_bounded import (
    chunk_kda_with_safe_gate,
    fused_recurrent_kda,
    recurrent_kda,
    safe_kda_gate,
    safe_kda_gate_chunk_cumsum,
)
from flaggems_vllm.ops.kda_recoverssm_verify import kda_recoverssm_verify
from flaggems_vllm.ops.kpool import (
    fwht128_quant_fp8,
    hadamard128,
    kpool_compress_and_write_cache,
    kpool_decode_update_and_maybe_write_cache_batched,
    kpool_seed_tail_cache,
)
from flaggems_vllm.ops.mamba_mixer import mamba_mixer
from flaggems_vllm.ops.mhc_pre_norm_small import mhc_pre_norm_small
from flaggems_vllm.ops.mhc_with_norm import (
    mhc_fused_post_pre_with_norm,
    mhc_pre_with_norm,
    mhc_rms_norm,
)
from flaggems_vllm.ops.mla_prefill import mla_prefill
from flaggems_vllm.ops.pad_indexer_heads import pad_indexer_heads
from flaggems_vllm.ops.paged_mqa import paged_mqa_logits
from flaggems_vllm.ops.topk_sigmoid import topk_sigmoid
from flaggems_vllm.ops.vit_attention import (
    vision_flash_attn_varlen,
    vit_flash_attn_wrapper,
)
from flaggems_vllm.ops.zero_block_ids import zero_block_ids

__all__ = [
    "act_quant_triton",
    "add_rms_norm",
    "apply_bad_words",
    "apply_grammar_bitmask",
    "apply_logit_bias",
    "apply_min_p",
    "apply_repetition_penalties",
    "apply_rotary_pos_emb",
    "apply_thinking_budget",
    "apply_trace_tokens",
    "attn_res",
    "beam_search_score",
    "beam_search_score_",
    "bf16_paged_mqa_logits",
    "bf16_paged_mqa_prefill_logits",
    "bincount",
    "bucket_sort_topk",
    "build_flashinfer_mixed_sparse_indices",
    "cast_sigmoid",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_fwd",
    "chunk_gla_fwd_o_gk",
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_h",
    "chunk_kda_fwd_intra",
    "chunk_kda_fwd_intra_token_parallel",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_scaled_dot_kkt_fwd",
    "chunk_kda_with_fused_gate",
    "chunk_kda_with_fused_gate_fwd",
    "chunk_kda_with_safe_gate",
    "clear_fused_matmul_reduce_scatter_cache",
    "combine_topk_swa_indices",
    "compute_global_topk_indices_and_lens",
    "compute_topk_scores",
    "concat_and_cache_mla",
    "concat_mla_q",
    "concat_query",
    "configure_fused_matmul_reduce_scatter",
    "contiguous_copy",
    "convert_fp8",
    "cooperative_topk",
    "copy_to",
    "cp_gather_indexer_k_quant_cache",
    "cross_entropy_loss",
    "cutlass_scaled_mm",
    "deep_gemm_fp8_o_proj",
    "dequantize_and_gather_k_cache",
    "dgeglu",
    "dispatch_fused_moe_kernel",
    "draft_watermarking_mask",
    "dreglu",
    "dsv41_o_proj",
    "dsv4_topk",
    "dswiglu",
    "expand_pools_and_append_tail",
    "flash_attention_forward",
    "flash_attn_varlen_func",
    "flash_attn_varlen_func_w8a8_fp8",
    "flash_attn_varlen_opt_func",
    "flash_mla",
    "flash_mla_paged_causal_prefill",
    "flash_mla_sparse_fwd",
    "flash_mla_sparse_fwd_w8a8",
    "flash_mla_sparse_spatial_prefill",
    "flash_mla_with_kvcache",
    "flash_mla_with_kvcache_w8a8",
    "fp32_router_gemm",
    "fp8_einsum",
    "fp8_fp4_mqa_logits",
    "fp8_fp4_paged_mqa_logits",
    "fp8_fp4_paged_mqa_logits_graph",
    "from_logits",
    "fused_add_rms_norm",
    "fused_allreduce_rms_norm",
    "fused_deepseek_v4_kv_rope_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2",
    "fused_experts_impl",
    "fused_indexer_k_norm",
    "fused_indexer_q_rope_quant",
    "fused_indexer_weight_scale",
    "fused_inv_rope_fp8_quant",
    "fused_kda_gate",
    "fused_kda_gate_beta",
    "fused_kda_gate_chunk_cumsum",
    "fused_kimi_k3_mla_decode_q_concat_ds_mla_insert",
    "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert",
    "fused_kimi_k3_mla_key_concat_ds_mla_insert",
    "fused_kimi_k3_mla_key_concat_kv_cache_insert",
    "fused_kimi_k3_mla_kv_concat",
    "fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "fused_marlin_moe",
    "fused_matmul_reduce_scatter",
    "fused_minimax_m3_qknorm_rope_kv_insert",
    "fused_mla_kv_concat",
    "fused_moe_lora",
    "fused_norm_rope",
    "fused_q",
    "fused_q_cutedsl",
    "fused_q_kv_rmsnorm",
    "fused_qk_norm_rope",
    "fused_qk_rmsnorm_rope_gate",
    "fused_recurrent_gated_delta_rule_fwd",
    "fused_recurrent_gated_delta_rule_packed_decode",
    "fused_recurrent_kda",
    "fused_recurrent_kda_fwd",
    "fused_recurrent_kda_packed_decode",
    "fused_save_compress_norm",
    "fused_sigmoid_gating_delta_rule_update",
    "fwht128_quant_fp8",
    "gate_sigmoid_mul",
    "gather_and_maybe_dequant_cache",
    "gather_block_tables",
    "gather_draft_sampled",
    "gather_rows",
    "gather_sampler_output",
    "gather_state_rows",
    "gdn_w8a16",
    "geglu",
    "gelu_and_mul",
    "gemma4_fused_routing_kernel_triton",
    "gemma_rms_norm",
    "GemmReduceScatterConfig",
    "get_mla_metadata",
    "get_moe_permute_scratch",
    "get_num_sampled_and_rejected",
    "gptq_shuffle",
    "grouped_gemma_rmsnorm",
    "grouped_topk",
    "gumbel_sample",
    "hadamard128",
    "hc_collapse",
    "hc_combine",
    "hc_combine_norm",
    "hc_down_silu",
    "hc_expand",
    "hc_gate_mix",
    "hc_head_fused_kernel",
    "hc_silu",
    "hc_split_sinkhorn",
    "ihc_post",
    "ihc_pre",
    "indexer_k_quant_and_cache",
    "insert_context_kv",
    "instance_norm",
    "invoke_fused_moe_triton_kernel",
    "is_fused_q_cutedsl_supported",
    "is_paged_causal_attention_available",
    "is_paged_prefix_window_attention_available",
    "kda_recoverssm_verify",
    "kpool_compress_and_write_cache",
    "kpool_decode_update_and_maybe_write_cache_batched",
    "kpool_seed_tail_cache",
    "lightning_indexer",
    "lora_expand",
    "lora_shrink",
    "mamba_mixer",
    "mamba_mixer2",
    "mamba_mixer2_forward",
    "marlin_gemm",
    "matmul_persistent",
    "mhc_fused_post_pre_with_norm",
    "mhc_post",
    "mhc_pre",
    "mhc_pre_broadcast",
    "mhc_pre_norm_small",
    "mhc_pre_with_norm",
    "mhc_rms_norm",
    "mhc_shifted_post_pre",
    "minimax_m3_sparse_attn",
    "minimax_m3_sparse_attn_decode",
    "minimax_qknorm_rope_cache",
    "MixLayout",
    "mla_prefill",
    "moe_align_block_size",
    "moe_align_block_size_no_tle",
    "moe_align_block_size_triton",
    "moe_permute",
    "moe_sum",
    "moe_unpermute",
    "MoEPermuteScratch",
    "mrope",
    "mul",
    "mul_",
    "muse_spark_mul_tanh_soft_cap",
    "mv",
    "ngram_compute_n_gram_ids",
    "NULL_BLOCK_ID",
    "outer",
    "pack_seq_triton",
    "pad_attention_heads",
    "pad_indexer_heads",
    "pad_trailing_draft_slots",
    "paged_causal_attention",
    "paged_kv_block_gather",
    "paged_kv_block_gather_packed",
    "paged_mqa_logits",
    "paged_prefix_window_attention",
    "parallel_nsa",
    "parallel_nsa_compression",
    "per_token_group_quant_fp8",
    "per_token_quant_int8",
    "permute_copy",
    "persistent_topk",
    "ple_conv",
    "ple_gate",
    "ple_gate_norm",
    "ple_gate_norm_",
    "ple_prefill_short_conv_",
    "ple_short_conv_",
    "ple_state_gather",
    "ple_state_scatter_",
    "qsa_compress_groups_with_ratio",
    "qsa_compress_norm_mrope_store_groups",
    "qsa_mqa_paged",
    "qsa_prepare",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
    "qsa_store_kv_cache_rows",
    "quantize_and_insert_k_cache",
    "qwen4_compress_norm_mrope_store_groups",
    "qwen4_grouped_gemma_rmsnorm",
    "qwen4_hc_combine_norm",
    "qwen4_hc_gate_reduce",
    "qwen4_hc_inject_combine",
    "qwen4_qsa_mqa_paged_dot",
    "qwen4_store_qsa_kv_rows",
    "qwen4_vendor_compress_qsa_groups",
    "qwen4_vendor_qsa_mqa_paged",
    "qwen4_vendor_store_qsa_rows",
    "recompute_w_u_fwd",
    "recurrent_kda",
    "reglu",
    "rejection_sample",
    "reshape_and_cache",
    "reshape_and_cache_flash",
    "reshape_and_cache_flash_strided",
    "rms_norm_dynamic_per_token_quant",
    "router_gemm",
    "run_kda_projection_overlap",
    "rwkv_ka_fusion",
    "rwkv_mm_sparsity",
    "safe_kda_gate",
    "safe_kda_gate_chunk_cumsum",
    "scaled_int8_quant",
    "scaled_int8_quant_dynamic_bf16",
    "scatter_decode_tokens",
    "scatter_state_rows",
    "select_candidate_blocks_cooperative",
    "silu_and_mul",
    "silu_and_mul_dynamic_int8_quant",
    "silu_and_mul_out",
    "silu_and_mul_quant",
    "silu_and_mul_quant_out",
    "silu_and_mul_with_clamp",
    "silu_and_mul_with_clamp_out",
    "silu_mul_per_token_group_quant_fp8_colmajor",
    "skip_layer_norm",
    "sparse_attn_triton",
    "split_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "stage_deepseek_v4_mega_moe_inputs",
    "SUPPORTED_FP8_DTYPE",
    "swiglu",
    "top_k_per_row_decode",
    "top_k_per_row_prefill",
    "top_k_top_p",
    "topk_sigmoid",
    "topk_softmax",
    "topk_softplus_sqrt",
    "triton_ihc_post",
    "triton_ihc_pre",
    "triton_reshape_and_cache_flash",
    "triton_reshape_and_cache_flash_per_token_head_quant",
    "triton_scaled_mm",
    "triton_unified_attention",
    "try_low_latency_gemm",
    "unpack_seq_triton",
    "v2_apply_grammar_bitmask",
    "v2_apply_penalties",
    "v2_apply_temperature",
    "v2_gumbel_rng",
    "v2_penalty_bincount",
    "vision_flash_attn_varlen",
    "vit_flash_attn_wrapper",
    "vocab_parallel_embedding",
    "weight_norm",
    "weight_norm_interface",
    "weight_norm_interface_backward",
    "zero_block_ids",
    "zero_state_rows",
]

# Backend-only APIs have no implementation on other vendors.
from flaggems_vllm import runtime as _runtime

if _runtime.device.vendor_name == "hygon":
    from flaggems_vllm.runtime.backend._hygon.ops import attention as hygon_attention
    from flaggems_vllm.runtime.backend._hygon.ops import (
        int8_einsum,
        megapreattention,
        w8a8_block_int8_bmm,
    )

    flash_attn_varlen_func_w8a8_int8 = hygon_attention.flash_attn_varlen_func_w8a8_int8
    __all__ += [
        "flash_attn_varlen_func_w8a8_int8",
        "int8_einsum",
        "megapreattention",
        "w8a8_block_int8_bmm",
    ]

elif _runtime.device.vendor_name == "thead":
    from flaggems_vllm.runtime.backend._thead.ops import attention as thead_attention
    from flaggems_vllm.runtime.backend._thead.ops import (  # noqa: F811
        fused_kimi_k3_mla_decode_q_concat_kv_cache_insert,
        int8_einsum,
        mega_mhc,
        megagate,
        megapreattention,
        pack_mega_mhc_weights,
        w8a8_block_int8_bmm,
    )

    flash_attn_varlen_func_w8a8_int8 = thead_attention.flash_attn_varlen_func_w8a8_int8
    __all__ += [
        "flash_attn_varlen_func_w8a8_int8",
        "int8_einsum",
        "mega_mhc",
        "megagate",
        "megapreattention",
        "pack_mega_mhc_weights",
        "w8a8_block_int8_bmm",
    ]

elif _runtime.device.vendor_name == "mthreads":
    from flaggems_vllm.runtime.backend._mthreads.ops import megapreattention

    __all__.append("megapreattention")

if _runtime.device.vendor_name == "metax":

    def flash_attn_varlen_func_w8a8_int8(*args, **kwargs):  # noqa: F811
        from flaggems_vllm.runtime.backend._metax.ops.flash_attention import (
            flash_attn_varlen_func_w8a8_int8 as _impl,
        )

        return _impl(*args, **kwargs)

    # Preserve the public API metadata checked by the existing tests.
    flash_attn_varlen_func_w8a8_int8.__wrapped__ = flash_attn_varlen_func
    flash_attn_varlen_func_w8a8_int8.__module__ = (
        "flaggems_vllm.runtime.backend._metax.ops.flash_attention"
    )

    __all__.append("flash_attn_varlen_func_w8a8_int8")

if _runtime.device.vendor_name == "nvidia":
    from flaggems_vllm.runtime.backend._nvidia import ops as nvidia_ops

    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl = (  # noqa: F811
        nvidia_ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl
    )
elif _runtime.device.vendor_name == "ascend":
    from flaggems_vllm.runtime.backend._ascend import ops as ascend_ops
    from flaggems_vllm.runtime.backend._ascend.ops import attention as ascend_attention

    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl = (  # noqa: F811
        ascend_ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl
    )
    flash_attn_varlen_func = ascend_attention.flash_attn_varlen_func  # noqa: F811
    flash_attn_varlen_func_w8a8 = ascend_attention.flash_attn_varlen_func_w8a8
    int8_einsum = ascend_ops.int8_einsum  # noqa: F811
    __all__ += ["flash_attn_varlen_func_w8a8", "int8_einsum"]

    from flaggems_vllm.runtime.backend._ascend.ops.mega_mla import (  # noqa: F401
        mega_mla,
    )

    __all__.append("mega_mla")

# Lightning Attention has vendor implementations only. Hopper exports the
# pair only when its compiler provides the required TLE operations.
_lightning_ops = None
if _runtime.device.vendor_name == "ascend":
    _lightning_ops = ascend_ops
elif _runtime.device.vendor_name == "hygon":
    from flaggems_vllm.runtime.backend._hygon import ops as _lightning_ops
elif _runtime.device.vendor_name == "metax":
    from flaggems_vllm.runtime.backend._metax import ops as _lightning_ops
elif _runtime.device.vendor_name == "mthreads":
    from flaggems_vllm.runtime.backend._mthreads import ops as _lightning_ops
elif _runtime.device.vendor_name == "thead":
    from flaggems_vllm.runtime.backend._thead import ops as _lightning_ops
elif (
    _runtime.device.vendor_name == "nvidia"
    and _runtime.backend.BackendArchEvent().arch == "hopper"
):
    from flaggems_vllm.runtime.backend._nvidia.hopper import ops as _lightning_ops

if hasattr(_lightning_ops, "lightning_attention"):
    lightning_attention = _lightning_ops.lightning_attention
    __all__.append("lightning_attention")

if hasattr(_lightning_ops, "linear_decode_forward"):
    linear_decode_forward = _lightning_ops.linear_decode_forward
    __all__.append("linear_decode_forward")
