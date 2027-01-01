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

import triton

from flaggems_vllm.utils import triton_version_utils as _triton_version_utils

from .gemma4_fused_routing_kernel_triton import gemma4_fused_routing_kernel_triton

if triton.__version__ >= "3.4":
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.deep_gemm_fp8_o_proj import (  # noqa: F401
        deep_gemm_fp8_o_proj,
    )
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_norm_rope import (  # noqa: F401
        fused_norm_rope,
    )
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.try_low_latency_gemm import (  # noqa: E501
        try_low_latency_gemm,
    )
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.w8a8_block_matmul import (  # noqa: F401
        w8a8_block_matmul,
    )

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.hc_combine_norm import (
    hc_combine_norm,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.hc_gate_mix import hc_gate_mix
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.hc_silu import hc_silu

__all__ = [
    "deep_gemm_fp8_o_proj",
    "fused_norm_rope",
    "gemma4_fused_routing_kernel_triton",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "try_low_latency_gemm",
    "w8a8_block_matmul",
]

# The compiled launcher uses the Triton 3.6 calling convention.
if triton.__version__.startswith("3.6."):
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (  # noqa: E501
        fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert,
    )

    __all__.append(fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert.__name__)

if _triton_version_utils.has_triton_tle(3, 6, 0):
    from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate import (
        capabilities as _megagate_capabilities,
    )
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attn_varlen_func_w8a8_fp8 import (  # noqa: F401
        flash_attn_varlen_func_w8a8_fp8,
    )
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.megamhc import (  # noqa: F401
        create_mega_mhc_context,
        mega_mhc,
    )
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.megamoe import (  # noqa: F401
        megamoe_fp8,
    )

    __all__ += [
        "create_mega_mhc_context",
        "flash_attn_varlen_func_w8a8_fp8",
        "mega_mhc",
        "megamoe_fp8",
    ]

    if _megagate_capabilities.is_megagate_available():
        from flaggems_vllm.runtime.backend._nvidia.hopper.ops.megagate import (  # noqa: F401
            create_megagate_context,
            megagate,
        )

        __all__.extend(["create_megagate_context", "megagate"])

    if _triton_version_utils.supports_tle_primitives(
        ("gpu.alloc", "gpu.wgmma", "gpu.wgmma_wait", "gpu.set_layout"),
        ("gpu.BlockEncoding", "gpu.smem"),
    ):
        from flaggems_vllm.runtime.backend._nvidia.hopper.ops.lightning_attention import (
            lightning_attention,
        )
        from flaggems_vllm.runtime.backend._nvidia.hopper.ops.linear_decode_forward import (
            linear_decode_forward,
        )

        __all__ += ["lightning_attention", "linear_decode_forward"]
