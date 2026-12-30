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

import sys

import torch

from flaggems_vllm.runtime import device as _runtime_device

from .. import _install_evas_pointwise_compat

_install_evas_pointwise_compat()
del _install_evas_pointwise_compat

from ..FLA.fused_recurrent import fused_recurrent_gated_delta_rule_fwd  # noqa: E402
from ..FLA.fused_recurrent_packed_decode import (  # noqa: E402
    fused_recurrent_gated_delta_rule_packed_decode,
)
from .act_quant import act_quant_triton  # noqa: E402
from .add_rms_norm import add_rms_norm  # noqa: E402
from .apply_repetition_penalties import apply_repetition_penalties  # noqa: E402
from .attention import (  # noqa: E402
    flash_attention_forward,
    flash_attn_varlen_func,
    flash_attn_varlen_opt_func,
)
from .bincount import bincount  # noqa: E402
from .causal_conv1d import causal_conv1d_fn, causal_conv1d_update  # noqa: E402
from .chunk_gated_delta_public import chunk_gated_delta_rule  # noqa: E402
from .chunk_gated_delta_rule import chunk_gated_delta_rule_fwd  # noqa: E402
from .concat_and_cache_mla import concat_and_cache_mla  # noqa: E402
from .cp_gather_indexer_k_quant_cache import (  # noqa: E402
    cp_gather_indexer_k_quant_cache,
)
from .cross_entropy_loss import cross_entropy_loss  # noqa: E402
from .deepseek_v4_attention_combine_topk_swa_indices import (  # noqa: E402
    combine_topk_swa_indices,
)
from .deepseek_v4_attention_compute_global_topk_indices_and_lens import (  # noqa: E402
    compute_global_topk_indices_and_lens,
)
from .deepseek_v4_attention_compute_prefill_metadata import (  # noqa: E402
    compute_prefill_metadata,
)
from .deepseek_v4_attention_dequantize_and_gather_k_cache import (  # noqa: E402
    dequantize_and_gather_k_cache,
)
from .deepseek_v4_attention_fused_q_kv_rmsnorm import fused_q_kv_rmsnorm  # noqa: E402
from .dsa_sparse_mla import triton_sparse_mla_fwd_interface  # noqa: E402
from .flash_mla_with_kvcache import flash_mla_with_kvcache  # noqa: E402
from .flashmla_sparse import flash_mla_sparse_fwd  # noqa: E402
from .fp8_einsum import fp8_einsum  # noqa: E402
from .fp8_fp4_mqa_logits import fp8_fp4_mqa_logits  # noqa: E402
from .fp8_fp4_paged_mqa_logits import fp8_fp4_paged_mqa_logits  # noqa: E402
from .fused_add_rms_norm import fused_add_rms_norm  # noqa: E402
from .fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (  # noqa: E402
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
)
from .fused_indexer_q_rope import fused_indexer_q_rope  # noqa: E402
from .fused_indexer_q_rope_quant import fused_indexer_q_rope_quant  # noqa: E402
from .fused_inv_rope_fp8_quant import fused_inv_rope_fp8_quant  # noqa: E402
from .fused_moe import (  # noqa: E402
    dispatch_fused_moe_kernel,
    fused_experts_impl,
    inplace_fused_experts,
    invoke_fused_moe_triton_kernel,
    outplace_fused_experts,
)
from .geglu import dgeglu, geglu  # noqa: E402
from .gelu_and_mul import gelu_and_mul  # noqa: E402
from .gemma_rms_norm import gemma_rms_norm  # noqa: E402
from .grouped_topk import grouped_topk  # noqa: E402
from .hc_head_fused_kernel import hc_head_fused_kernel  # noqa: E402
from .hc_split_sinkhorn import hc_split_sinkhorn  # noqa: E402
from .indexer_k_quant_and_cache import indexer_k_quant_and_cache  # noqa: E402
from .marlin_moe_host import fused_marlin_moe, fused_marlin_moe_impl  # noqa: E402
from .mhc_post import mhc_post  # noqa: E402
from .mhc_pre import mhc_pre  # noqa: E402
from .moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
    moe_align_block_size_triton,
)
from .moe_sum import moe_sum  # noqa: E402
from .mrope_metadata import mrope  # noqa: E402
from .pack_seq import pack_seq_triton  # noqa: E402
from .per_token_group_quant_fp8 import (  # noqa: E402
    SUPPORTED_FP8_DTYPE as _EVAS_SUPPORTED_FP8_DTYPE,
)
from .per_token_group_quant_fp8 import per_token_group_quant_fp8  # noqa: E402
from .post_conv_prep import fused_post_conv_prep_triton  # noqa: E402
from .reglu import dreglu, reglu  # noqa: E402
from .reshape_and_cache import reshape_and_cache  # noqa: E402
from .reshape_and_cache_flash import (  # noqa: E402
    reshape_and_cache_flash,
    reshape_and_cache_flash_strided,
)
from .rotary_embedding import apply_rotary_pos_emb  # noqa: E402
from .router_gemm import router_gemm  # noqa: E402
from .rwkv_mm_sparsity import rwkv_mm_sparsity  # noqa: E402
from .sigmoid_gating import fused_sigmoid_gating_delta_rule_update  # noqa: E402
from .silu_and_mul import silu_and_mul, silu_and_mul_out  # noqa: E402
from .silu_and_mul_with_clamp import (  # noqa: E402
    silu_and_mul_with_clamp,
    silu_and_mul_with_clamp_out,
)
from .skip_layernorm import skip_layer_norm  # noqa: E402
from .swiglu import dswiglu, swiglu  # noqa: E402
from .top_k_per_row import top_k_per_row_decode, top_k_per_row_prefill  # noqa: E402
from .topk_softmax import topk_softmax  # noqa: E402
from .topk_softplus_sqrt import topk_softplus_sqrt  # noqa: E402
from .unpack_seq import unpack_seq_triton  # noqa: E402
from .vit_attention import (  # noqa: E402
    vision_flash_attn_varlen,
    vit_flash_attn_wrapper,
)
from .w8a8_block_fp8_bmm import w8a8_block_fp8_bmm  # noqa: E402

# Align package-level SUPPORTED_FP8_DTYPE with EVAS's native float8_e4m3fn
# support (kernel_supports_fp8_e4m3() only whitelists nvidia/metax).
if _runtime_device.vendor_name == "evas" and _EVAS_SUPPORTED_FP8_DTYPE == getattr(
    torch, "float8_e4m3fn", None
):
    for _pkg_name in ("flaggems_vllm", "flaggems_vllm.ops"):
        _pkg = sys.modules.get(_pkg_name)
        if (
            _pkg is not None
            and getattr(_pkg, "SUPPORTED_FP8_DTYPE", None) is torch.float32
        ):
            _pkg.SUPPORTED_FP8_DTYPE = _EVAS_SUPPORTED_FP8_DTYPE
    del _pkg_name, _pkg

__all__ = [
    "act_quant_triton",
    "add_rms_norm",
    "apply_repetition_penalties",
    "apply_rotary_pos_emb",
    "bincount",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_fwd",
    "combine_topk_swa_indices",
    "compute_global_topk_indices_and_lens",
    "compute_prefill_metadata",
    "concat_and_cache_mla",
    "cp_gather_indexer_k_quant_cache",
    "cross_entropy_loss",
    "dequantize_and_gather_k_cache",
    "dgeglu",
    "dispatch_fused_moe_kernel",
    "dreglu",
    "dswiglu",
    "flash_attention_forward",
    "flash_attn_varlen_func",
    "flash_attn_varlen_opt_func",
    "flash_mla_sparse_fwd",
    "flash_mla_with_kvcache",
    "fp8_einsum",
    "fp8_fp4_mqa_logits",
    "fp8_fp4_paged_mqa_logits",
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
    "fused_recurrent_gated_delta_rule_packed_decode",
    "fused_sigmoid_gating_delta_rule_update",
    "geglu",
    "gelu_and_mul",
    "gemma_rms_norm",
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
    "per_token_group_quant_fp8",
    "reglu",
    "reshape_and_cache",
    "reshape_and_cache_flash",
    "reshape_and_cache_flash_strided",
    "router_gemm",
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
    "vision_flash_attn_varlen",
    "vit_flash_attn_wrapper",
    "w8a8_block_fp8_bmm",
]

from .. import _install_ops_overrides  # noqa: E402

_install_ops_overrides({name: globals()[name] for name in __all__})
del _install_ops_overrides, _EVAS_SUPPORTED_FP8_DTYPE, _runtime_device
