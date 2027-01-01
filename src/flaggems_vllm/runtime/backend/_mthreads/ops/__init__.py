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

from flaggems_vllm.runtime.backend._mthreads.FLA.chunk_kda_intra_token_parallel import (
    chunk_kda_fwd_intra_token_parallel,
)
from flaggems_vllm.runtime.backend._mthreads.ops.build_flashinfer_mixed_sparse_indices import (
    build_flashinfer_mixed_sparse_indices,
)
from flaggems_vllm.runtime.backend._mthreads.ops.chunk_gla_fwd_o_gk import (
    chunk_gla_fwd_o_gk,
)
from flaggems_vllm.runtime.backend._mthreads.ops.compress_norm_mrope import (
    qwen4_compress_norm_mrope_store_groups,
)
from flaggems_vllm.runtime.backend._mthreads.ops.cooperative_topk import (
    cooperative_topk,
)
from flaggems_vllm.runtime.backend._mthreads.ops.deep_gemm_fp8_o_proj import (
    deep_gemm_fp8_o_proj,
)
from flaggems_vllm.runtime.backend._mthreads.ops.deepseek_v4_attention_fused_q_kv_rmsnorm import (
    fused_q_kv_rmsnorm,
)
from flaggems_vllm.runtime.backend._mthreads.ops.dequantize_and_gather_k_cache import (
    dequantize_and_gather_k_cache,
)
from flaggems_vllm.runtime.backend._mthreads.ops.dsv41_o_proj import dsv41_o_proj
from flaggems_vllm.runtime.backend._mthreads.ops.FLA.chunk_kda_fwd_intra import (
    chunk_kda_fwd_intra,
)
from flaggems_vllm.runtime.backend._mthreads.ops.flash_attn_varlen_func_w8a8_fp8 import (
    flash_attn_varlen_func_w8a8_fp8,
)
from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla import flash_mla
from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_sparse_fwd_w8a8 import (
    flash_mla_sparse_fwd_w8a8,
)
from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_with_kvcache_w8a8 import (
    flash_mla_with_kvcache_w8a8,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_deepseek_v4_kv_rope_insert import (
    fused_deepseek_v4_kv_rope_insert,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_indexer_weight_scale import (
    fused_indexer_weight_scale,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_inv_rope_fp8_quant import (
    fused_inv_rope_fp8_quant,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_kda_gate import fused_kda_gate
from flaggems_vllm.runtime.backend._mthreads.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
    fused_kimi_k3_mla_decode_q_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    fused_kimi_k3_mla_decode_q_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    fused_kimi_k3_mla_key_concat_ds_mla_insert,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    fused_kimi_k3_mla_key_concat_kv_cache_insert,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_mla_kv_concat import (
    fused_mla_kv_concat,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_moe import fused_experts_impl
from flaggems_vllm.runtime.backend._mthreads.ops.fused_norm_rope import fused_norm_rope
from flaggems_vllm.runtime.backend._mthreads.ops.fused_q import fused_q
from flaggems_vllm.runtime.backend._mthreads.ops.fused_q_cutedsl import fused_q_cutedsl
from flaggems_vllm.runtime.backend._mthreads.ops.fused_qk_norm_rope import (
    fused_qk_norm_rope,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_qk_rmsnorm_rope_gate import (
    fused_qk_rmsnorm_rope_gate,
)
from flaggems_vllm.runtime.backend._mthreads.ops.gdn_w8a16 import (
    chunk_gated_delta_rule_w8a16_fp8,
    gated_delta_rule_decode_w8a16_fp8,
    gdn_w8a16,
)
from flaggems_vllm.runtime.backend._mthreads.ops.gemma_rms_norm import gemma_rms_norm
from flaggems_vllm.runtime.backend._mthreads.ops.grouped_gemma_rmsnorm import (
    grouped_gemma_rmsnorm,
)
from flaggems_vllm.runtime.backend._mthreads.ops.grouped_topk import grouped_topk
from flaggems_vllm.runtime.backend._mthreads.ops.hc_collapse import hc_collapse
from flaggems_vllm.runtime.backend._mthreads.ops.hc_combine import hc_combine
from flaggems_vllm.runtime.backend._mthreads.ops.hc_combine_norm import hc_combine_norm
from flaggems_vllm.runtime.backend._mthreads.ops.hc_down_silu import hc_down_silu
from flaggems_vllm.runtime.backend._mthreads.ops.hc_gate_mix import hc_gate_mix
from flaggems_vllm.runtime.backend._mthreads.ops.hc_silu import hc_silu
from flaggems_vllm.runtime.backend._mthreads.ops.hyperconnection import (
    qwen4_hc_inject_combine,
)
from flaggems_vllm.runtime.backend._mthreads.ops.ihc_pre import ihc_pre, triton_ihc_pre
from flaggems_vllm.runtime.backend._mthreads.ops.insert_context_kv import (
    insert_context_kv,
)
from flaggems_vllm.runtime.backend._mthreads.ops.lightning_attention import (
    lightning_attention,
)
from flaggems_vllm.runtime.backend._mthreads.ops.linear_decode_forward import (
    linear_decode_forward,
)
from flaggems_vllm.runtime.backend._mthreads.ops.logprob import compute_topk_scores
from flaggems_vllm.runtime.backend._mthreads.ops.mamba_mixer import mamba_mixer
from flaggems_vllm.runtime.backend._mthreads.ops.marlin_gemm import marlin_gemm
from flaggems_vllm.runtime.backend._mthreads.ops.matmul_persistent import (
    matmul_persistent,
)
from flaggems_vllm.runtime.backend._mthreads.ops.megagate import (
    create_megagate_context,
    megagate,
)
from flaggems_vllm.runtime.backend._mthreads.ops.megapreattention import (
    megapreattention,
)
from flaggems_vllm.runtime.backend._mthreads.ops.mhc_pre_broadcast import (
    mhc_pre_broadcast,
)
from flaggems_vllm.runtime.backend._mthreads.ops.mhc_shifted_post_pre import (
    mhc_shifted_post_pre,
)
from flaggems_vllm.runtime.backend._mthreads.ops.mhc_with_norm import mhc_pre_with_norm
from flaggems_vllm.runtime.backend._mthreads.ops.moe_permute import moe_permute
from flaggems_vllm.runtime.backend._mthreads.ops.moe_unpermute import moe_unpermute
from flaggems_vllm.runtime.backend._mthreads.ops.per_token_group_quant_fp8 import (
    SUPPORTED_FP8_DTYPE,
    per_token_group_quant_fp8,
)
from flaggems_vllm.runtime.backend._mthreads.ops.persistent_topk import persistent_topk
from flaggems_vllm.runtime.backend._mthreads.ops.ple_conv import ple_conv
from flaggems_vllm.runtime.backend._mthreads.ops.ple_state import ple_state_scatter_
from flaggems_vllm.runtime.backend._mthreads.ops.qsa import qwen4_store_qsa_kv_rows
from flaggems_vllm.runtime.backend._mthreads.ops.qsa_mqa import qwen4_qsa_mqa_paged_dot
from flaggems_vllm.runtime.backend._mthreads.ops.qsa_prepare import qsa_prepare
from flaggems_vllm.runtime.backend._mthreads.ops.qsa_sparse_paged_attention import (
    qsa_sparse_paged_attention_vllm as qsa_sparse_paged_attention,
)
from flaggems_vllm.runtime.backend._mthreads.ops.quantize_and_insert_k_cache import (
    quantize_and_insert_k_cache,
)
from flaggems_vllm.runtime.backend._mthreads.ops.rotary_embedding import (
    apply_rotary_pos_emb,
)
from flaggems_vllm.runtime.backend._mthreads.ops.run_kda_projection_overlap import (
    run_kda_projection_overlap,
)
from flaggems_vllm.runtime.backend._mthreads.ops.scaled_int8_quant import (
    scaled_int8_quant,
)
from flaggems_vllm.runtime.backend._mthreads.ops.select_candidate_blocks_cooperative import (
    select_candidate_blocks_cooperative,
)
from flaggems_vllm.runtime.backend._mthreads.ops.silu_mul_per_token_group_quant_fp8_colmajor import (
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from flaggems_vllm.runtime.backend._mthreads.ops.split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    split_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
)
from flaggems_vllm.runtime.backend._mthreads.ops.topk_softplus_sqrt import (
    topk_softplus_sqrt,
)
from flaggems_vllm.runtime.backend._mthreads.ops.try_low_latency_gemm import (
    try_low_latency_gemm,
)
from flaggems_vllm.runtime.backend._mthreads.ops.w8a8_block_matmul import (
    w8a8_block_matmul,
)
from flaggems_vllm.runtime.backend._mthreads.ops.watermark import (
    draft_watermarking_mask,
)

from .megamhc import create_mega_mhc_context, mega_mhc

try:
    import triton.experimental.tle as tle_api
    from triton.experimental.tle.language.gpu import (
        BlockEncoding as _tle_block_encoding,
    )
    from triton.experimental.tle.language.gpu import (
        SlicedEncoding as _tle_sliced_encoding,
    )

    _ = (_tle_block_encoding, _tle_sliced_encoding)
    _HAS_MTHREADS_MLA_TLE = tle_api.is_tle_supported(
        (
            "extract_tile",
            "load",
            "gpu.alloc",
            "gpu.alloc_barrier",
            "gpu.alloc_barriers",
            "gpu.barrier_arrive",
            "gpu.barrier_wait",
            "gpu.local_ptr",
            "gpu.set_layout",
            "gpu.warp_specialize",
            "gpu.wgmma",
            "gpu.wgmma_wait",
        )
    )
except (ImportError, AttributeError, OSError, RuntimeError, TypeError):
    _HAS_MTHREADS_MLA_TLE = False

if _HAS_MTHREADS_MLA_TLE:
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_with_kvcache import (
        flash_mla_with_kvcache,
    )
else:
    from flaggems_vllm.ops.flash_mla_with_kvcache import flash_mla_with_kvcache

__all__ = [
    "apply_rotary_pos_emb",
    "build_flashinfer_mixed_sparse_indices",
    "chunk_gated_delta_rule_w8a16_fp8",
    "chunk_gla_fwd_o_gk",
    "chunk_kda_fwd_intra",
    "chunk_kda_fwd_intra_token_parallel",
    "compute_topk_scores",
    "cooperative_topk",
    "create_mega_mhc_context",
    "create_megagate_context",
    "deep_gemm_fp8_o_proj",
    "dequantize_and_gather_k_cache",
    "draft_watermarking_mask",
    "dsv41_o_proj",
    "flash_attn_varlen_func_w8a8_fp8",
    "flash_mla",
    "flash_mla_sparse_fwd_w8a8",
    "flash_mla_with_kvcache",
    "flash_mla_with_kvcache_w8a8",
    "fused_deepseek_v4_kv_rope_insert",
    "fused_experts_impl",
    "fused_indexer_weight_scale",
    "fused_inv_rope_fp8_quant",
    "fused_kda_gate",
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
    "gated_delta_rule_decode_w8a16_fp8",
    "gdn_w8a16",
    "gemma_rms_norm",
    "grouped_gemma_rmsnorm",
    "grouped_topk",
    "hc_collapse",
    "hc_combine",
    "hc_combine_norm",
    "hc_down_silu",
    "hc_gate_mix",
    "hc_silu",
    "ihc_pre",
    "insert_context_kv",
    "lightning_attention",
    "linear_decode_forward",
    "mamba_mixer",
    "marlin_gemm",
    "matmul_persistent",
    "mega_mhc",
    "megagate",
    "megapreattention",
    "mhc_pre_broadcast",
    "mhc_pre_with_norm",
    "mhc_shifted_post_pre",
    "moe_permute",
    "moe_unpermute",
    "per_token_group_quant_fp8",
    "persistent_topk",
    "ple_conv",
    "ple_state_scatter_",
    "qsa_prepare",
    "qsa_sparse_paged_attention",
    "quantize_and_insert_k_cache",
    "qwen4_compress_norm_mrope_store_groups",
    "qwen4_hc_inject_combine",
    "qwen4_qsa_mqa_paged_dot",
    "qwen4_store_qsa_kv_rows",
    "run_kda_projection_overlap",
    "scaled_int8_quant",
    "select_candidate_blocks_cooperative",
    "silu_mul_per_token_group_quant_fp8_colmajor",
    "split_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "SUPPORTED_FP8_DTYPE",
    "topk_softplus_sqrt",
    "triton_ihc_pre",
    "try_low_latency_gemm",
    "w8a8_block_matmul",
]

# Former `fused` package exports, now living directly under the vendor package.
from flaggems_vllm.runtime.backend._mthreads.ops.fused_add_rms_norm import (  # noqa: E402
    fused_add_rms_norm,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (  # noqa: E402,E501
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_marlin_moe import (  # noqa: E402
    fused_marlin_moe,
    fused_marlin_moe_w4a16_int4,
    fused_marlin_moe_w8a16_fp8,
)
from flaggems_vllm.runtime.backend._mthreads.ops.moe_sum import moe_sum  # noqa: E402
from flaggems_vllm.runtime.backend._mthreads.ops.top_k_per_row_prefill import (  # noqa: E402
    top_k_per_row_prefill,
)

__all__ += [
    "fused_marlin_moe",
    "fused_marlin_moe_w4a16_int4",
    "fused_marlin_moe_w8a16_fp8",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2",
    "moe_sum",
    "top_k_per_row_prefill",
    "fused_add_rms_norm",
]
