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

"""
flaggems_vllm - DNN operations implemented with Triton
"""

import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _metadata_version

from flaggems_vllm import testing  # noqa: F401
from flaggems_vllm import runtime
from flaggems_vllm.deprecated import *  # noqa: F401,F403
from flaggems_vllm.ops import *  # noqa: F401,F403
from flaggems_vllm.runtime import flagtune  # noqa: F401
from flaggems_vllm.runtime.symm_mem import (
    disable_symm_mem,
    enable_symm_mem,
    use_symm_mem,
)

device = runtime.device.name
vendor_name = runtime.device.vendor_name
if vendor_name == "ascend":
    from flaggems_vllm.runtime.backend._ascend import ENABLE_AUTO_BLOCKIFY_BY_DEFAULT

    if ENABLE_AUTO_BLOCKIFY_BY_DEFAULT:
        os.environ.setdefault("TRITON_ALL_BLOCKS_PARALLEL", "1")
runtime.replace_customized_ops(globals())

from flaggems_vllm import ops as _ops  # noqa: E402

# Bind after backend replacement. As in vLLM, quant_type_id selects the
# weight format for both Marlin families.
fused_marlin_moe_w4a16 = _ops.fused_marlin_moe_w4a16 = fused_marlin_moe
fused_marlin_moe_w8a16 = _ops.fused_marlin_moe_w8a16 = fused_marlin_moe
for _name in ("fused_marlin_moe_w4a16", "fused_marlin_moe_w8a16"):
    if _name not in _ops.__all__:
        _ops.__all__.append(_name)

# Enflame registers its combined implementation under the original decode name.
if (
    vendor_name == "enflame"
    and "lightning_attention_decode" in globals()
    and "linear_decode_forward" not in globals()
):
    linear_decode_forward = lightning_attention_decode
    _ops.linear_decode_forward = linear_decode_forward
    if "linear_decode_forward" not in _ops.__all__:
        _ops.__all__.append("linear_decode_forward")

try:
    __version__ = _metadata_version("flaggems_vllm")
except PackageNotFoundError:
    __version__ = "0.0.0"

_COMPAT_OP_ALIASES = {
    "ops_add_rms_norm": "fused_add_rms_norm",
    "ops_deepseek_v4_qnorm_rope_kv_rope_quant_insert": "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
    "ops_experts_impl": "fused_experts_impl",
    "ops_inv_rope_fp8_quant": "fused_inv_rope_fp8_quant",
    "ops_recurrent_gated_delta_rule_fwd": "fused_recurrent_gated_delta_rule_fwd",
}
for _alias, _target in _COMPAT_OP_ALIASES.items():
    if _target in globals():
        globals()[_alias] = globals()[_target]

__all__ = [
    "bf16_paged_mqa_prefill_logits",
    "chunk_kda_fwd_intra",
    "disable_symm_mem",
    "dsv4_topk",
    "enable_symm_mem",
    "flash_mla_paged_causal_prefill",
    "flash_mla_sparse_spatial_prefill",
    "fused_deepseek_v4_kv_rope_insert",
    "fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "fused_marlin_moe_w4a16",
    "fused_marlin_moe_w8a16",
    "fused_minimax_m3_qknorm_rope_kv_insert",
    "get_moe_permute_scratch",
    "gumbel_sample",
    "hc_collapse",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "insert_context_kv",
    *(("lightning_attention",) if "lightning_attention" in globals() else ()),
    *(
        ("lightning_attention_decode",)
        if "lightning_attention_decode" in globals()
        else ()
    ),
    *(("linear_decode_forward",) if "linear_decode_forward" in globals() else ()),
    "lora_expand",
    "mamba_mixer2",
    "mamba_mixer2_forward",
    "minimax_qknorm_rope_cache",
    "moe_permute",
    "moe_unpermute",
    "MoEPermuteScratch",
    "paged_kv_block_gather_packed",
    "ple_gate",
    "quantize_and_insert_k_cache",
    "run_kda_projection_overlap",
    "scaled_int8_quant_dynamic_bf16",
    "silu_and_mul_dynamic_int8_quant",
    "SUPPORTED_FP8_DTYPE",
    "triton_reshape_and_cache_flash_per_token_head_quant",
    "use_symm_mem",
    "vocab_parallel_embedding",
]

if "bmm_w8a8_int8" in globals():
    bmm_w8a8 = _ops.bmm_w8a8 = bmm_w8a8_int8
    if "bmm_w8a8" not in _ops.__all__:
        _ops.__all__.append("bmm_w8a8")
    __all__.append("bmm_w8a8")

# Bind the registered ID to the implementation selected by backend dispatch.
# Keep backend ops.megamhc modules available under their original names.
if "mega_mhc" in globals():
    megamhc = mega_mhc
    __all__.append("megamhc")
    _ops.megamhc = megamhc
    if "megamhc" not in _ops.__all__:
        _ops.__all__.append("megamhc")
