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

"""Enflame (GCU) specialized operators.

Seeded as verbatim copies of the device-agnostic implementations in
``flaggems_vllm.ops`` so the backend owns an explicit, adaptable copy of
the full operator surface. ``scaled_int8_quant`` keeps its GCU-specific
implementation. Copied operators keep the exact generic behavior until
they are individually adapted for GCU.

Intra-op cross imports inside the copied modules still resolve to the
generic ``flaggems_vllm.ops`` package; rewire them when adapting an
operator locally.
"""

import sys

import torch

from flaggems_vllm.runtime import device as _runtime_device


# GCU Triton externs live in triton.language.extra.gcu.libdevice; CUDA
# libdevice symbols used by vLLM Triton references must resolve to them.
def _patch_triton_cuda_libdevice():
    try:
        from triton.language.extra import cuda as _cuda_extra
        from triton.language.extra.gcu import libdevice as _gcu_libdevice
    except Exception:
        return
    _cuda_libdevice = getattr(_cuda_extra, "libdevice", None)
    if _cuda_libdevice is None:
        return
    for _name in ("round",):
        _fn = getattr(_gcu_libdevice, _name, None)
        if _fn is not None and hasattr(_cuda_libdevice, _name):
            setattr(_cuda_libdevice, _name, _fn)


_patch_triton_cuda_libdevice()

# isort: off
from flaggems_vllm.runtime.backend._enflame.ops.act_quant import (  # noqa: E402
    act_quant_triton,
)
from flaggems_vllm.runtime.backend._enflame.ops.add_rms_norm import (  # noqa: E402
    add_rms_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.apply_grammar_bitmask import (  # noqa: E402
    apply_grammar_bitmask,
)
from flaggems_vllm.runtime.backend._enflame.ops.logit_bias import (  # noqa: E402
    apply_logit_bias,
)
from flaggems_vllm.runtime.backend._enflame.ops.apply_repetition_penalties import (  # noqa: E402
    apply_repetition_penalties,
)
from flaggems_vllm.runtime.backend._enflame.ops.attn_res import attn_res  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.bad_words import (  # noqa: E402
    apply_bad_words,
)
from flaggems_vllm.runtime.backend._enflame.ops.beam_search_score import (  # noqa: E402
    beam_search_score,
    beam_search_score_,
)
from flaggems_vllm.runtime.backend._enflame.ops.bf16_paged_mqa_logits import (  # noqa: E402
    bf16_paged_mqa_logits,
    bf16_paged_mqa_prefill_logits,
)
from flaggems_vllm.runtime.backend._enflame.ops.batch_shard import (  # noqa: E402
    gather_sampler_output,
)
from flaggems_vllm.runtime.backend._enflame.ops.bincount import bincount  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.bmm_w8a8_int8 import (  # noqa: E402
    bmm_w8a8_int8,
)
from flaggems_vllm.runtime.backend._enflame.ops.build_flashinfer_mixed_sparse_indices import (  # noqa: E402
    build_flashinfer_mixed_sparse_indices,
)
from flaggems_vllm.runtime.backend._enflame.ops.cast_sigmoid import (  # noqa: E402
    cast_sigmoid,
)
from flaggems_vllm.runtime.backend._enflame.ops.chunk_gated_delta_rule import (  # noqa: E402
    chunk_gated_delta_rule,
)
from flaggems_vllm.runtime.backend._enflame.ops.concat_and_cache_mla import (  # noqa: E402
    concat_and_cache_mla,
)
from flaggems_vllm.runtime.backend._enflame.ops.concat_mla_q import (  # noqa: E402
    concat_mla_q,
)
from flaggems_vllm.runtime.backend._enflame.ops.convert_fp8 import (  # noqa: E402
    convert_fp8,
)
from flaggems_vllm.runtime.backend._enflame.ops.compressor import (  # noqa: E402
    build_compressor_metadata,
    compressor,
    compressor_prepared,
    prepare_compressor_workspace,
)
from flaggems_vllm.runtime.backend._enflame.ops.cooperative_topk import (  # noqa: E402
    cooperative_topk,
)
from flaggems_vllm.runtime.backend._enflame.ops.cp_gather_indexer_k_quant_cache import (  # noqa: E402
    cp_gather_indexer_k_quant_cache,
)
from flaggems_vllm.runtime.backend._enflame.ops.cross_entropy_loss import (  # noqa: E402
    cross_entropy_loss,
)
from flaggems_vllm.runtime.backend._enflame.ops.cutlass_scaled_mm import (  # noqa: E402
    cutlass_scaled_mm,
)
from flaggems_vllm.runtime.backend._enflame.ops.deep_gemm_fp8_o_proj import (  # noqa: E402
    deep_gemm_fp8_o_proj,
)
from flaggems_vllm.runtime.backend._enflame.ops.deepseek_v4_attention_combine_topk_swa_indices import (  # noqa: E402
    combine_topk_swa_indices,
)
from .deepseek_v4_attention_compute_global_topk_indices_and_lens import (  # noqa: E402
    compute_global_topk_indices_and_lens,
)
from .deepseek_v4_attention_dequantize_and_gather_k_cache import (  # noqa: E402
    dequantize_and_gather_k_cache,
)
from flaggems_vllm.runtime.backend._enflame.ops.deepseek_v4_attention_fused_q_kv_rmsnorm import (  # noqa: E402
    fused_q_kv_rmsnorm,
)
from flaggems_vllm.runtime.backend._enflame.ops.DSA.bin_topk import (  # noqa: E402
    bucket_sort_topk,
)
from flaggems_vllm.runtime.backend._enflame.ops.DSA.indexer_k_tiled import (  # noqa: E402
    triton_lighting_indexer_k_tiled_interface,
)
from flaggems_vllm.runtime.backend._enflame.ops.DSA.sparse_mla import (  # noqa: E402
    triton_sparse_mla_fwd_interface,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA import (  # noqa: E402
    chunk_kda_scaled_dot_kkt_fwd,
    chunk_gated_delta_rule_fwd,
    chunk_gla,
    chunk_kda,
    chunk_kda_fwd,
    chunk_kda_fwd_intra,
    chunk_kda_fwd_intra_token_parallel,
    chunk_kda_fwd_with_cumulative_g,
    chunk_kda_with_fused_gate,
    chunk_kda_with_fused_gate_fwd,
    fused_kda_gate,
    fused_kda_gate_beta,
    fused_recurrent_gated_delta_rule_fwd,
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_recurrent_kda,
    fused_sigmoid_gating_delta_rule_update,
)
from flaggems_vllm.runtime.backend._enflame.ops.chunk_kda_fwd_h import (  # noqa: E402
    chunk_kda_fwd_h,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_kda_gate_chunk_cumsum import (  # noqa: E402
    fused_kda_gate_chunk_cumsum,
)
from flaggems_vllm.runtime.backend._enflame.ops.dsv41_o_proj import (  # noqa: E402
    dsv41_o_proj,
)
from flaggems_vllm.runtime.backend._enflame.ops.dsv4_topk import (  # noqa: E402
    dsv4_topk,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_recurrent_kda_fwd import (  # noqa: E402
    fused_recurrent_kda_fwd,
)
from flaggems_vllm.runtime.backend._enflame.ops.gdn_w8a16 import gdn_w8a16  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.hc_down_silu import (  # noqa: E402
    hc_down_silu,
)
from flaggems_vllm.runtime.backend._enflame.ops.attention import (  # noqa: E402
    flash_attention_forward,
    flash_attn_varlen_func,
    flash_attn_varlen_opt_func,
)
from flaggems_vllm.runtime.backend._enflame.ops.flash_attn_varlen_func_w8a8_fp8 import (  # noqa: E402
    flash_attn_varlen_func_w8a8_fp8,
)
from flaggems_vllm.runtime.backend._enflame.ops.flash_mla import flash_mla  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.flash_mla_with_kvcache_w8a8 import (  # noqa: E402
    flash_mla_with_kvcache_w8a8,
)
from flaggems_vllm.runtime.backend._enflame.ops.flash_mla_with_kvcache import (  # noqa: E402
    flash_mla_with_kvcache,
)
from flaggems_vllm.runtime.backend._enflame.ops.flash_mla_sparse_fwd_w8a8 import (  # noqa: E402
    flash_mla_sparse_fwd_w8a8,
)
from flaggems_vllm.runtime.backend._enflame.ops.flashmla_sparse import (  # noqa: E402
    flash_mla_sparse_fwd,
)
from flaggems_vllm.runtime.backend._enflame.ops.expand_pools_and_append_tail import (  # noqa: E402
    expand_pools_and_append_tail,
)
from flaggems_vllm.runtime.backend._enflame.ops.fp8_einsum import (  # noqa: E402
    fp8_einsum,
)

from flaggems_vllm.runtime.backend._enflame.ops.fp8_fp4_mqa_logits import (  # noqa: E402
    fp8_fp4_mqa_logits,
)
from flaggems_vllm.runtime.backend._enflame.ops.fp8_fp4_paged_mqa_logits import (  # noqa: E402
    fp8_fp4_paged_mqa_logits,
)
from flaggems_vllm.runtime.backend._enflame.ops.fp8_fp4_paged_mqa_logits_graph import (  # noqa: E402
    fp8_fp4_paged_mqa_logits_graph,
)
from flaggems_vllm.runtime.backend._enflame.ops.from_logits import (  # noqa: E402
    from_logits,
)

# Backend-local E4M3FN codecs; importing the module installs the GCU
# implementation into the generic fp8_storage entrypoints (no public host op).
from flaggems_vllm.runtime.backend._enflame.ops import fp8_storage  # noqa: F401, E402
from flaggems_vllm.runtime.backend._enflame.ops.fused_add_rms_norm import (  # noqa: E402
    fused_add_rms_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_allreduce_rms_norm import (  # noqa: E402
    fused_allreduce_rms_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_deepseek_v4_kv_rope_insert import (  # noqa: E402
    fused_deepseek_v4_kv_rope_insert,
)
from .fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (  # noqa: E402
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert,
)
from .fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert import (  # noqa: E402
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (  # noqa: E402
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_inv_rope_fp8_quant import (  # noqa: E402
    fused_inv_rope_fp8_quant,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_norm_rope import (  # noqa: E402
    fused_norm_rope,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (  # noqa: E402
    fused_kimi_k3_mla_decode_q_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (  # noqa: E402
    fused_kimi_k3_mla_decode_q_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (  # noqa: E402
    fused_kimi_k3_mla_key_concat_kv_cache_insert,
)

from flaggems_vllm.runtime.backend._enflame.ops.fused_indexer_k_norm import (  # noqa: E402
    fused_indexer_k_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_indexer_q_rope_quant import (  # noqa: E402
    fused_indexer_q_rope_quant,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_indexer_weight_scale import (  # noqa: E402
    fused_indexer_weight_scale,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (  # noqa: E402
    fused_kimi_k3_mla_key_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_kimi_k3_mla_kv_concat import (  # noqa: E402
    fused_kimi_k3_mla_kv_concat,
)
from .fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (  # noqa: E402
    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_mla_kv_concat import (  # noqa: E402
    fused_mla_kv_concat,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_marlin_moe import (  # noqa: E402
    fused_marlin_moe,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_moe_lora import (  # noqa: E402
    fused_moe_lora,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_save_compress_norm import (  # noqa: E402
    fused_save_compress_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_moe import (  # noqa: E402
    dispatch_fused_moe_kernel,
    fused_experts_impl,
    inplace_fused_experts,
    invoke_fused_moe_triton_kernel,
    outplace_fused_experts,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_q import fused_q  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.geglu import dgeglu, geglu  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.gelu_and_mul import (  # noqa: E402
    gelu_and_mul,
)
from flaggems_vllm.runtime.backend._enflame.ops.gather_block_tables import (  # noqa: E402
    gather_block_tables,
)
from flaggems_vllm.runtime.backend._enflame.ops.gather_conv_state import (  # noqa: E402
    gather_conv_state,
)
from flaggems_vllm.runtime.backend._enflame.ops.gate_sigmoid_mul import (  # noqa: E402
    gate_sigmoid_mul,
)
from flaggems_vllm.runtime.backend._enflame.ops.gemma4_fused_routing_kernel_triton import (  # noqa: E402
    gemma4_fused_routing_kernel_triton,
)
from flaggems_vllm.runtime.backend._enflame.ops.gemma_rms_norm import (  # noqa: E402
    gemma_rms_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.group_list_cumsum import (  # noqa: E402
    group_list_cumsum,
)
from flaggems_vllm.runtime.backend._enflame.ops.grouped_gemma_rmsnorm import (  # noqa: E402
    grouped_gemma_rmsnorm,
)
from flaggems_vllm.runtime.backend._enflame.ops.grouped_matmul import (  # noqa: E402
    grouped_matmul,
)
from flaggems_vllm.runtime.backend._enflame.ops.grouped_topk import (  # noqa: E402
    grouped_topk,
)
from flaggems_vllm.runtime.backend._enflame.ops.gumbel_sample import (  # noqa: E402
    gumbel_sample,
)
from flaggems_vllm.runtime.backend._enflame.ops.hc_collapse import (  # noqa: E402
    hc_collapse,
)
from flaggems_vllm.runtime.backend._enflame.ops.hc_combine_norm import (  # noqa: E402
    hc_combine_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.hc_expand import hc_expand  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.hc_gate_mix import (  # noqa: E402
    hc_gate_mix,
)
from flaggems_vllm.runtime.backend._enflame.ops.indexer_epilogue import (  # noqa: E402
    indexer_epilogue,
)
from flaggems_vllm.runtime.backend._enflame.ops.indexer_gemm_score import (  # noqa: E402
    indexer_gemm_score,
)
from flaggems_vllm.runtime.backend._enflame.ops.indexer_k_quant_and_cache import (  # noqa: E402
    indexer_k_quant_and_cache,
)
from flaggems_vllm.runtime.backend._enflame.ops.hc_silu import hc_silu  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.instance_norm import (  # noqa: E402
    instance_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.ihc import (  # noqa: E402
    ihc_post,
    ihc_pre,
    triton_ihc_post,
    triton_ihc_pre,
)
from flaggems_vllm.runtime.backend._enflame.ops.matmul_persistent import (  # noqa: E402
    matmul_persistent,
)
from flaggems_vllm.runtime.backend._enflame.ops.mamba_mixer2 import (  # noqa: E402
    mamba_mixer2,
    mamba_mixer2_forward,
)
from flaggems_vllm.runtime.backend._enflame.ops.mhc import (  # noqa: E402
    MixLayout,
    hc_head_fused_kernel,
    mhc_bwd,
    mhc_post,
    mhc_pre,
    mhc_shifted_post_pre,
)
from flaggems_vllm.runtime.backend._enflame.ops.qwen4 import (  # noqa: E402
    ple_conv,
    ple_short_conv_,
    ple_gate_norm,
    ple_gate_norm_,
    ple_prefill_short_conv_,
    qsa_compress_groups_with_ratio,
    qsa_compress_norm_mrope_store_groups,
    qsa_mqa_paged,
    qsa_sparse_paged_attention,
    qsa_sparse_split_count,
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
from flaggems_vllm.runtime.backend._enflame.ops.minimax_m3_sparse_attn import (  # noqa: E402
    minimax_m3_sparse_attn,
    minimax_m3_sparse_attn_decode,
)
from flaggems_vllm.runtime.backend._enflame.ops.minimax_qknorm_rope_cache import (  # noqa: E402
    minimax_qknorm_rope_cache,
)
from flaggems_vllm.runtime.backend._enflame.ops.mla_prefill import (  # noqa: E402
    mla_prefill,
)
from flaggems_vllm.runtime.backend._enflame.ops.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
    moe_align_block_size_no_tle,
    moe_align_block_size_triton,
)
from flaggems_vllm.runtime.backend._enflame.ops.moe_permute import (  # noqa: E402
    MoEPermuteScratch,
    get_moe_permute_scratch,
    moe_permute,
)
from flaggems_vllm.runtime.backend._enflame.ops.moe_sum import moe_sum  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.moe_unpermute import (  # noqa: E402
    moe_unpermute,
)
from flaggems_vllm.runtime.backend._enflame.ops.mrope import mrope  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.mul import mul, mul_  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.mv import mv  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.outer import outer  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.pack_seq import (  # noqa: E402
    pack_seq_triton,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA import (  # noqa: E402
    parallel_nsa,
    parallel_nsa_compression,
)
from flaggems_vllm.runtime.backend._enflame.ops.per_token_group_quant_fp8 import (  # noqa: E402
    SUPPORTED_FP8_DTYPE,
    per_token_group_quant_fp8,
)
from flaggems_vllm.runtime.backend._enflame.ops.per_token_quant_int8 import (  # noqa: E402
    per_token_quant_int8,
)
from flaggems_vllm.runtime.backend._enflame.ops.permute_copy import (  # noqa: E402
    permute_copy,
)
from flaggems_vllm.runtime.backend._enflame.ops.persistent_topk import (  # noqa: E402
    persistent_topk,
)
from flaggems_vllm.runtime.backend._enflame.ops.quantize_and_insert_k_cache import (  # noqa: E402
    quantize_and_insert_k_cache,
)
from flaggems_vllm.runtime.backend._enflame.ops.reglu import dreglu, reglu  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.reshape_and_cache import (  # noqa: E402
    reshape_and_cache,
)
from flaggems_vllm.runtime.backend._enflame.ops.reshape_and_cache_flash import (  # noqa: E402
    reshape_and_cache_flash,
)
from flaggems_vllm.runtime.backend._enflame.ops.rotary_embedding import (  # noqa: E402
    apply_rotary_pos_emb,
)
from flaggems_vllm.runtime.backend._enflame.ops.router_gemm import (  # noqa: E402
    router_gemm,
)
from flaggems_vllm.runtime.backend._enflame.ops.run_kda_projection_overlap import (  # noqa: E402
    run_kda_projection_overlap,
)
from flaggems_vllm.runtime.backend._enflame.ops.rwkv_ka_fusion import (  # noqa: E402
    rwkv_ka_fusion,
)
from flaggems_vllm.runtime.backend._enflame.ops.rwkv_mm_sparsity import (  # noqa: E402
    rwkv_mm_sparsity,
)
from flaggems_vllm.runtime.backend._enflame.ops.scaled_int8_quant import (  # noqa: E402
    scaled_int8_quant,
)
from flaggems_vllm.runtime.backend._enflame.ops.scatter_kda_state import (  # noqa: E402
    scatter_kda_state,
)
from flaggems_vllm.runtime.backend._enflame.ops.silu_and_mul import (  # noqa: E402
    silu_and_mul,
    silu_and_mul_out,
)
from flaggems_vllm.runtime.backend._enflame.ops.silu_and_mul_dynamic_int8_quant import (  # noqa: E402
    silu_and_mul_dynamic_int8_quant,
)
from flaggems_vllm.runtime.backend._enflame.ops.silu_and_mul_quant import (  # noqa: E402
    silu_and_mul_quant,
    silu_and_mul_quant_out,
)
from flaggems_vllm.runtime.backend._enflame.ops.silu_mul_per_token_group_quant_fp8_colmajor import (  # noqa: E402
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from flaggems_vllm.runtime.backend._enflame.ops.silu_and_mul_with_clamp import (  # noqa: E402
    silu_and_mul_with_clamp,
    silu_and_mul_with_clamp_out,
)
from flaggems_vllm.runtime.backend._enflame.ops.skip_layernorm import (  # noqa: E402
    skip_layer_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.slot_mappings import (  # noqa: E402
    compute_slot_mappings,
)
from flaggems_vllm.runtime.backend._enflame.ops.sparse_attention import (  # noqa: E402
    sparse_attn_triton,
)
from flaggems_vllm.runtime.backend._enflame.ops.sparse_attn_sharedkv import (  # noqa: E402
    sparse_attn_sharedkv,
)
from .split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (  # noqa: E402
    split_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._enflame.ops.stage_deepseek_v4_mega_moe_inputs import (  # noqa: E402
    stage_deepseek_v4_mega_moe_inputs,
)
from flaggems_vllm.runtime.backend._enflame.ops.swiglu import (  # noqa: E402
    dswiglu,
    swiglu,
)
from flaggems_vllm.runtime.backend._enflame.ops.thinking_budget import (  # noqa: E402
    apply_thinking_budget,
)
from flaggems_vllm.runtime.backend._enflame.ops.top_k_per_row_decode import (  # noqa: E402
    top_k_per_row_decode,
)
from flaggems_vllm.runtime.backend._enflame.ops.top_k_per_row_prefill import (  # noqa: E402
    top_k_per_row_prefill,
)
from flaggems_vllm.runtime.backend._enflame.ops.top_k_top_p import (  # noqa: E402
    top_k_top_p,
)
from flaggems_vllm.runtime.backend._enflame.ops.topk_softmax import (  # noqa: E402
    topk_softmax,
)
from flaggems_vllm.runtime.backend._enflame.ops.topk_softplus_sqrt import (  # noqa: E402
    topk_softplus_sqrt,
)
from flaggems_vllm.runtime.backend._enflame.ops.trace_replay import (  # noqa: E402
    apply_trace_tokens,
)
from flaggems_vllm.runtime.backend._enflame.ops.triton_reshape_and_cache_flash import (  # noqa: E402
    triton_reshape_and_cache_flash,
)
from .triton_reshape_and_cache_flash_per_token_head_quant import (  # noqa: E402
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from flaggems_vllm.runtime.backend._enflame.ops.triton_scaled_mm import (  # noqa: E402
    triton_scaled_mm,
)
from flaggems_vllm.runtime.backend._enflame.ops.triton_unified_attention import (  # noqa: E402
    triton_unified_attention,
)
from flaggems_vllm.runtime.backend._enflame.ops.try_low_latency_gemm import (  # noqa: E402
    try_low_latency_gemm,
)
from flaggems_vllm.runtime.backend._enflame.ops.unpack_seq import (  # noqa: E402
    unpack_seq_triton,
)
from flaggems_vllm.runtime.backend._enflame.ops.v2_apply_grammar_bitmask import (  # noqa: E402
    v2_apply_grammar_bitmask,
)
from flaggems_vllm.runtime.backend._enflame.ops.v2_apply_penalties import (  # noqa: E402
    v2_apply_penalties,
)
from flaggems_vllm.runtime.backend._enflame.ops.v2_apply_temperature import (  # noqa: E402
    v2_apply_temperature,
)
from flaggems_vllm.runtime.backend._enflame.ops.v2_penalty_bincount import (  # noqa: E402
    v2_penalty_bincount,
)
from flaggems_vllm.runtime.backend._enflame.ops.weightnorm import (  # noqa: E402
    weight_norm_interface,
    weight_norm_interface_backward,
)
from flaggems_vllm.runtime.backend._enflame.ops.weight_norm import (  # noqa: E402
    weight_norm,
)

# isort: on

from flaggems_vllm.runtime.backend._enflame.ops.causal_conv1d import (  # noqa: E402
    causal_conv1d_fn,
    causal_conv1d_update,
)
from flaggems_vllm.runtime.backend._enflame.ops.data_movement import (  # noqa: E402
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
from flaggems_vllm.runtime.backend._enflame.ops.fp32_router_gemm import (  # noqa: E402
    fp32_router_gemm,
)
from flaggems_vllm.runtime.backend._enflame.ops.fused_minimax_m3_qknorm_rope_kv_insert import (  # noqa: E402
    fused_minimax_m3_qknorm_rope_kv_insert,
)
from flaggems_vllm.runtime.backend._enflame.ops.gather_kda_state import (  # noqa: E402
    gather_kda_state,
)
from flaggems_vllm.runtime.backend._enflame.ops.kda_bounded import (  # noqa: E402
    chunk_kda_with_safe_gate,
    recurrent_kda,
    safe_kda_gate,
    safe_kda_gate_chunk_cumsum,
)
from flaggems_vllm.runtime.backend._enflame.ops.kda_gate_cumsum import (  # noqa: E402
    kda_gate_cumsum_triton,
)
from flaggems_vllm.runtime.backend._enflame.ops.kda_recoverssm_verify import (  # noqa: E402
    kda_recoverssm_verify,
)
from flaggems_vllm.runtime.backend._enflame.ops.kpool import (  # noqa: E402
    fwht128_quant_fp8,
    hadamard128,
    kpool_compress_and_write_cache,
    kpool_decode_update_and_maybe_write_cache_batched,
    kpool_seed_tail_cache,
)
from flaggems_vllm.runtime.backend._enflame.ops.kpool_state_compress import (  # noqa: E402
    kpool_state_compress,
)
from flaggems_vllm.runtime.backend._enflame.ops.kv_rmsnorm_rope_cache import (  # noqa: E402
    kv_rmsnorm_rope_cache,
)
from flaggems_vllm.runtime.backend._enflame.ops.lightning_attention import (  # noqa: E402
    lightning_attention,
)
from flaggems_vllm.runtime.backend._enflame.ops.lightning_indexer import (  # noqa: E402
    lightning_indexer,
)
from flaggems_vllm.runtime.backend._enflame.ops.linear_decode_forward import (  # noqa: E402
    linear_decode_forward,
)
from flaggems_vllm.runtime.backend._enflame.ops.logprob import (  # noqa: E402
    compute_topk_scores,
)
from flaggems_vllm.runtime.backend._enflame.ops.lora_shrink import (  # noqa: E402
    lora_shrink,
)
from flaggems_vllm.runtime.backend._enflame.ops.marlin_gemm import (  # noqa: E402
    marlin_gemm,
)
from flaggems_vllm.runtime.backend._enflame.ops.megagate import (  # noqa: E402
    create_megagate_context,
    megagate,
)
from flaggems_vllm.runtime.backend._enflame.ops.megamhc import (  # noqa: E402
    create_mega_mhc_context,
    mega_mhc,
)
from flaggems_vllm.runtime.backend._enflame.ops.mhc_pre_norm_small import (  # noqa: E402
    mhc_pre_norm_small,
)
from flaggems_vllm.runtime.backend._enflame.ops.mhc_with_norm import (  # noqa: E402
    mhc_fused_post_pre_with_norm,
    mhc_pre_with_norm,
    mhc_rms_norm,
)
from flaggems_vllm.runtime.backend._enflame.ops.paged_kv_block_gather import (  # noqa: E402
    paged_kv_block_gather,
)
from flaggems_vllm.runtime.backend._enflame.ops.paged_kv_block_gather_packed import (  # noqa: E402
    paged_kv_block_gather_packed,
)
from flaggems_vllm.runtime.backend._enflame.ops.paged_mqa import (  # noqa: E402
    paged_mqa_logits,
)
from flaggems_vllm.runtime.backend._enflame.ops.paged_scatter import (  # noqa: E402
    paged_scatter_triton,
)
from flaggems_vllm.runtime.backend._enflame.ops.ple_gate import ple_gate  # noqa: E402
from flaggems_vllm.runtime.backend._enflame.ops.quant_lightning_indexer import (  # noqa: E402
    quant_lightning_indexer,
)
from flaggems_vllm.runtime.backend._enflame.ops.scatter_conv_state import (  # noqa: E402
    scatter_conv_state,
)
from flaggems_vllm.runtime.backend._enflame.ops.speculator import (  # noqa: E402
    pad_trailing_draft_slots,
)
from flaggems_vllm.runtime.backend._enflame.ops.topk_sigmoid import (  # noqa: E402
    topk_sigmoid,
)
from flaggems_vllm.runtime.backend._enflame.ops.vit_attention import (  # noqa: E402
    vision_flash_attn_varlen,
    vit_flash_attn_wrapper,
)
from flaggems_vllm.runtime.backend._enflame.ops.vocab_parallel_embedding import (  # noqa: E402
    vocab_parallel_embedding,
)
from flaggems_vllm.runtime.backend._enflame.ops.w8a8_block_fp8_matmul import (  # noqa: E402
    w8a8_block_fp8_matmul,
)
from flaggems_vllm.runtime.backend._enflame.ops.w8a8_block_matmul import (  # noqa: E402
    w8a8_block_matmul,
)
from flaggems_vllm.runtime.backend._enflame.ops.watermark import (  # noqa: E402
    draft_watermarking_mask,
)


# Register both entries after the backend has loaded the two operator modules.
def _install_lightning_attention():
    import inspect

    pkg = sys.modules.get("flaggems_vllm.ops")
    if pkg is None:
        return
    for name, fn in (
        ("lightning_attention", lightning_attention),
        ("linear_decode_forward", linear_decode_forward),
    ):
        cur = getattr(pkg, name, None)
        if cur is None or inspect.ismodule(cur):
            setattr(pkg, name, fn)
    names = getattr(pkg, "__all__", None)
    if isinstance(names, list):
        for name in ("lightning_attention", "linear_decode_forward"):
            if name not in names:
                names.append(name)


try:
    _install_lightning_attention()
except Exception:
    pass
# The runtime registers every function left in this namespace as an operator.
del _install_lightning_attention

# GCU Triton casts and stores float8_e4m3fn bit-exactly (verified on L600;
# see compiler_issues/triton_i64_narrow_load.md), but the generic
# kernel_supports_fp8_e4m3() vendor whitelist predates that verification and
# does not know enflame.  runtime.replace_customized_ops() only replaces
# functions, so the package-level SUPPORTED_FP8_DTYPE gate that
# tests/benchmarks read resolves to float32 on GCU unless this backend
# corrects it at import time.  fp8-quant ops in this package normalize int64
# index tensors to int32 on the host (triton_i64_narrow_load), so declaring
# fp8 support here is safe for every op consuming the gate.
if (
    _runtime_device.vendor_name == "enflame"
    and getattr(torch, "float8_e4m3fn", None) is not None
):
    _flaggems_pkg = sys.modules.get("flaggems_vllm")
    if (
        _flaggems_pkg is not None
        and getattr(_flaggems_pkg, "SUPPORTED_FP8_DTYPE", None) is torch.float32
    ):
        _flaggems_pkg.SUPPORTED_FP8_DTYPE = torch.float8_e4m3fn

# replace_customized_ops() swaps functions only; publish the backend scratch
# class so package-level callers resolve the GCU-aware definition.
if _runtime_device.vendor_name == "enflame":
    _flaggems_pkg = sys.modules.get("flaggems_vllm")
    if _flaggems_pkg is not None:
        _flaggems_pkg.MoEPermuteScratch = MoEPermuteScratch

__all__ = [
    "act_quant_triton",
    "add_rms_norm",
    "apply_bad_words",
    "apply_grammar_bitmask",
    "apply_logit_bias",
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
    "bmm_w8a8_int8",
    "bucket_sort_topk",
    "build_compressor_metadata",
    "build_flashinfer_mixed_sparse_indices",
    "cast_sigmoid",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_fwd",
    "chunk_gla",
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
    "combine_topk_swa_indices",
    "compressor",
    "compressor_prepared",
    "compute_global_topk_indices_and_lens",
    "compute_slot_mappings",
    "compute_topk_scores",
    "concat_and_cache_mla",
    "concat_mla_q",
    "concat_query",
    "contiguous_copy",
    "convert_fp8",
    "cooperative_topk",
    "copy_to",
    "cp_gather_indexer_k_quant_cache",
    "create_mega_mhc_context",
    "create_megagate_context",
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
    "flash_mla_sparse_fwd",
    "flash_mla_sparse_fwd_w8a8",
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
    "fused_minimax_m3_qknorm_rope_kv_insert",
    "fused_mla_kv_concat",
    "fused_moe_lora",
    "fused_norm_rope",
    "fused_q",
    "fused_q_kv_rmsnorm",
    "fused_recurrent_gated_delta_rule_fwd",
    "fused_recurrent_gated_delta_rule_packed_decode",
    "fused_recurrent_kda",
    "fused_recurrent_kda_fwd",
    "fused_save_compress_norm",
    "fused_sigmoid_gating_delta_rule_update",
    "fwht128_quant_fp8",
    "gate_sigmoid_mul",
    "gather_block_tables",
    "gather_conv_state",
    "gather_kda_state",
    "gather_rows",
    "gather_sampler_output",
    "gather_state_rows",
    "gdn_w8a16",
    "geglu",
    "gelu_and_mul",
    "gemma4_fused_routing_kernel_triton",
    "gemma_rms_norm",
    "get_moe_permute_scratch",
    "group_list_cumsum",
    "grouped_gemma_rmsnorm",
    "grouped_matmul",
    "grouped_topk",
    "gumbel_sample",
    "hadamard128",
    "hc_collapse",
    "hc_combine_norm",
    "hc_down_silu",
    "hc_expand",
    "hc_gate_mix",
    "hc_head_fused_kernel",
    "hc_silu",
    "ihc_post",
    "ihc_pre",
    "indexer_epilogue",
    "indexer_gemm_score",
    "indexer_k_quant_and_cache",
    "inplace_fused_experts",
    "instance_norm",
    "invoke_fused_moe_triton_kernel",
    "kda_gate_cumsum_triton",
    "kda_recoverssm_verify",
    "kpool_compress_and_write_cache",
    "kpool_decode_update_and_maybe_write_cache_batched",
    "kpool_seed_tail_cache",
    "kpool_state_compress",
    "kv_rmsnorm_rope_cache",
    "lightning_attention",
    "lightning_indexer",
    "linear_decode_forward",
    "lora_shrink",
    "mamba_mixer2",
    "mamba_mixer2_forward",
    "marlin_gemm",
    "matmul_persistent",
    "mega_mhc",
    "megagate",
    "mhc_bwd",
    "mhc_fused_post_pre_with_norm",
    "mhc_post",
    "mhc_pre",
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
    "mrope",
    "mul",
    "mul_",
    "mv",
    "outer",
    "outplace_fused_experts",
    "pack_seq_triton",
    "pad_attention_heads",
    "pad_trailing_draft_slots",
    "paged_kv_block_gather",
    "paged_kv_block_gather_packed",
    "paged_mqa_logits",
    "paged_scatter_triton",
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
    "prepare_compressor_workspace",
    "qsa_compress_groups_with_ratio",
    "qsa_compress_norm_mrope_store_groups",
    "qsa_mqa_paged",
    "qsa_prepare",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
    "qsa_sparse_paged_attention",
    "qsa_sparse_split_count",
    "qsa_store_cache_rows",
    "qsa_store_kv_cache_rows",
    "quant_lightning_indexer",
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
    "recurrent_kda",
    "reglu",
    "reshape_and_cache",
    "reshape_and_cache_flash",
    "router_gemm",
    "run_kda_projection_overlap",
    "rwkv_ka_fusion",
    "rwkv_mm_sparsity",
    "safe_kda_gate",
    "safe_kda_gate_chunk_cumsum",
    "scaled_int8_quant",
    "scatter_conv_state",
    "scatter_decode_tokens",
    "scatter_kda_state",
    "scatter_state_rows",
    "silu_and_mul",
    "silu_and_mul_dynamic_int8_quant",
    "silu_and_mul_out",
    "silu_and_mul_quant",
    "silu_and_mul_quant_out",
    "silu_and_mul_with_clamp",
    "silu_and_mul_with_clamp_out",
    "silu_mul_per_token_group_quant_fp8_colmajor",
    "skip_layer_norm",
    "sparse_attn_sharedkv",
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
    "triton_lighting_indexer_k_tiled_interface",
    "triton_reshape_and_cache_flash",
    "triton_reshape_and_cache_flash_per_token_head_quant",
    "triton_scaled_mm",
    "triton_sparse_mla_fwd_interface",
    "triton_unified_attention",
    "try_low_latency_gemm",
    "unpack_seq_triton",
    "v2_apply_grammar_bitmask",
    "v2_apply_penalties",
    "v2_apply_temperature",
    "v2_penalty_bincount",
    "vision_flash_attn_varlen",
    "vit_flash_attn_wrapper",
    "vocab_parallel_embedding",
    "w8a8_block_fp8_matmul",
    "w8a8_block_matmul",
    "weight_norm",
    "weight_norm_interface",
    "weight_norm_interface_backward",
    "zero_state_rows",
]
