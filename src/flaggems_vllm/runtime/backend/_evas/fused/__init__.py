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

from .act_quant import act_quant_triton
from .add_rms_norm import add_rms_norm
from .chunk_gated_delta_public import chunk_gated_delta_rule
from .chunk_gated_delta_rule import chunk_gated_delta_rule_fwd
from .concat_and_cache_mla import concat_and_cache_mla
from .cp_gather_indexer_k_quant_cache import cp_gather_indexer_k_quant_cache
from .cross_entropy_loss import cross_entropy_loss
from .deepseek_v4_attention_combine_topk_swa_indices import combine_topk_swa_indices
from .deepseek_v4_attention_compute_global_topk_indices_and_lens import (
    compute_global_topk_indices_and_lens,
)
from .deepseek_v4_attention_dequantize_and_gather_k_cache import (
    dequantize_and_gather_k_cache,
)
from .deepseek_v4_attention_fused_q_kv_rmsnorm import fused_q_kv_rmsnorm
from .dsa_sparse_mla import triton_sparse_mla_fwd_interface
from .FLA.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
from .flash_mla_with_kvcache import flash_mla_with_kvcache
from .flashmla_sparse import flash_mla_sparse_fwd
from .fp8_fp4_mqa_logits import fp8_fp4_mqa_logits
from .fused_add_rms_norm import fused_add_rms_norm
from .fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
)
from .fused_indexer_q_rope import fused_indexer_q_rope
from .fused_indexer_q_rope_quant import fused_indexer_q_rope_quant
from .fused_inv_rope_fp8_quant import fused_inv_rope_fp8_quant
from .fused_moe import (
    dispatch_fused_moe_kernel,
    fused_experts_impl,
    inplace_fused_experts,
    invoke_fused_moe_triton_kernel,
    outplace_fused_experts,
)
from .geglu import dgeglu, geglu
from .gelu_and_mul import gelu_and_mul
from .grouped_topk import grouped_topk
from .hc_head_fused_kernel import hc_head_fused_kernel
from .hc_split_sinkhorn import hc_split_sinkhorn
from .indexer_k_quant_and_cache import indexer_k_quant_and_cache
from .marlin_moe_host import fused_marlin_moe, fused_marlin_moe_impl
from .mhc_post import mhc_post
from .mhc_pre import mhc_pre
from .moe_align_block_size import moe_align_block_size, moe_align_block_size_triton
from .moe_sum import moe_sum
from .mrope_metadata import mrope
from .pack_seq import pack_seq_triton
from .post_conv_prep import fused_post_conv_prep_triton
from .reglu import dreglu, reglu
from .reshape_and_cache import reshape_and_cache
from .reshape_and_cache_flash import reshape_and_cache_flash
from .rotary_embedding import apply_rotary_pos_emb
from .rwkv_mm_sparsity import rwkv_mm_sparsity
from .sigmoid_gating import fused_sigmoid_gating_delta_rule_update
from .silu_and_mul import silu_and_mul, silu_and_mul_out
from .silu_and_mul_with_clamp import (
    silu_and_mul_with_clamp,
    silu_and_mul_with_clamp_out,
)
from .skip_layernorm import skip_layer_norm
from .swiglu import dswiglu, swiglu
from .top_k_per_row import top_k_per_row_decode, top_k_per_row_prefill
from .topk_softmax import topk_softmax
from .topk_softplus_sqrt import topk_softplus_sqrt
from .unpack_seq import unpack_seq_triton

__all__ = [
    "act_quant_triton",
    "add_rms_norm",
    "apply_rotary_pos_emb",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_fwd",
    "combine_topk_swa_indices",
    "compute_global_topk_indices_and_lens",
    "concat_and_cache_mla",
    "cp_gather_indexer_k_quant_cache",
    "cross_entropy_loss",
    "dequantize_and_gather_k_cache",
    "dgeglu",
    "dispatch_fused_moe_kernel",
    "dreglu",
    "dswiglu",
    "flash_mla_sparse_fwd",
    "flash_mla_with_kvcache",
    "fp8_fp4_mqa_logits",
    "fused_add_rms_norm",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
    "fused_experts_impl",
    "fused_indexer_q_rope",
    "fused_indexer_q_rope_quant",
    "fused_inv_rope_fp8_quant",
    "fused_marlin_moe",
    "fused_marlin_moe_impl",
    "fused_post_conv_prep_triton",
    "fused_q_kv_rmsnorm",
    "fused_recurrent_gated_delta_rule_fwd",
    "fused_sigmoid_gating_delta_rule_update",
    "geglu",
    "gelu_and_mul",
    "grouped_topk",
    "hc_head_fused_kernel",
    "hc_split_sinkhorn",
    "indexer_k_quant_and_cache",
    "inplace_fused_experts",
    "invoke_fused_moe_triton_kernel",
    "mhc_post",
    "mhc_pre",
    "moe_align_block_size",
    "moe_align_block_size_triton",
    "moe_sum",
    "mrope",
    "outplace_fused_experts",
    "pack_seq_triton",
    "reglu",
    "reshape_and_cache",
    "reshape_and_cache_flash",
    "rwkv_mm_sparsity",
    "silu_and_mul",
    "silu_and_mul_out",
    "silu_and_mul_with_clamp",
    "silu_and_mul_with_clamp_out",
    "skip_layer_norm",
    "swiglu",
    "top_k_per_row_decode",
    "top_k_per_row_prefill",
    "topk_softmax",
    "topk_softplus_sqrt",
    "triton_sparse_mla_fwd_interface",
    "unpack_seq_triton",
]

from .. import _install_ops_overrides  # noqa: E402

_install_ops_overrides({name: globals()[name] for name in __all__})
del _install_ops_overrides
