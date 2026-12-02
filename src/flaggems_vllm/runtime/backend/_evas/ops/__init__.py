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

from .. import _install_evas_pointwise_compat

_install_evas_pointwise_compat()
del _install_evas_pointwise_compat

from .attention import (  # noqa: E402
    flash_attention_forward,
    flash_attn_varlen_func,
    flash_attn_varlen_opt_func,
)
from .bincount import bincount  # noqa: E402
from .causal_conv1d import causal_conv1d_fn, causal_conv1d_update  # noqa: E402
from .fp8_einsum import fp8_einsum  # noqa: E402
from .fp8_fp4_paged_mqa_logits import fp8_fp4_paged_mqa_logits  # noqa: E402
from .per_token_group_quant_fp8 import per_token_group_quant_fp8  # noqa: E402
from .router_gemm import router_gemm  # noqa: E402
from .w8a8_block_fp8_bmm import w8a8_block_fp8_bmm  # noqa: E402

__all__ = [
    "bincount",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "flash_attention_forward",
    "flash_attn_varlen_func",
    "flash_attn_varlen_opt_func",
    "fp8_einsum",
    "fp8_fp4_paged_mqa_logits",
    "per_token_group_quant_fp8",
    "router_gemm",
    "w8a8_block_fp8_bmm",
]

from .. import _install_ops_overrides  # noqa: E402

_install_ops_overrides({name: globals()[name] for name in __all__})
del _install_ops_overrides
