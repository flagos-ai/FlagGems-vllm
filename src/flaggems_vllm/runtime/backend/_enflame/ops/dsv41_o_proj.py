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

"""DeepSeek-V4.1 attention output projection on Enflame GCU.

Inverse RoPE + per-128 FP8 activation quant runs through the backend-local
``fused_inv_rope_fp8_quant``; each group is then projected by the backend-local
block-scaled FP8 GEMM. A BF16 wo_a uses the generic BF16 inverse RoPE and
grouped BF16 GEMM with a GCU-safe warp count.
"""

import logging
from typing import Callable, Optional

import torch

from flaggems_vllm.ops.dsv41_o_proj import (
    _QUANT_BLOCK,
    _bf16_o_proj,
    _prepare_o_proj_inputs,
)
from flaggems_vllm.runtime import device as runtime_device
from flaggems_vllm.runtime.backend._enflame.ops.fused_inv_rope_fp8_quant import (
    fused_inv_rope_fp8_quant,
)
from flaggems_vllm.runtime.backend._enflame.ops.w8a8_block_fp8_matmul import (
    w8a8_block_fp8_matmul,
)

logger = logging.getLogger(__name__)


def _bf16_gemm_config(T, G):
    """(BM, BN, BK, num_warps, num_stages) with GCU-safe warp count."""
    if T <= 16:
        return 16, 64, 128, 4, 4
    if T <= 32 or (G == 1 and T <= 128):
        return 32, 64, 128, 4, 4
    if G == 1:
        return 64, 128, 64, 4, 3
    if 128 < T <= 512:
        return 64, 64, 64, 4, 4
    return 64, 64, 64, 4, 3


def _fp8_o_proj(
    o,
    positions,
    cos_sin_cache,
    w3,
    ws3,
    out,
    n_groups,
    heads_per_group,
    nope_dim,
    rope_dim,
):
    if not (w3.is_contiguous() and ws3.is_contiguous()):
        raise ValueError(
            "dsv41_o_proj: wo_a weight and weight_scale must be contiguous"
        )
    x_fp8, x_scale = fused_inv_rope_fp8_quant(
        o,
        positions,
        cos_sin_cache,
        n_groups=n_groups,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        quant_group_size=_QUANT_BLOCK,
        tma_aligned_scales=False,
    )
    tokens = o.shape[0]
    rank = out.shape[-1] // n_groups
    z = out.view(tokens, n_groups, rank)
    for group in range(n_groups):
        z[:, group, :].copy_(
            w8a8_block_fp8_matmul(
                x_fp8[:, group, :],
                w3[group],
                x_scale[:, group, :],
                ws3[group],
                block_size=[_QUANT_BLOCK, _QUANT_BLOCK],
                output_dtype=torch.bfloat16,
            )
        )


def dsv41_o_proj(
    attn_out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a_weight: torch.Tensor,
    wo_a_weight_scale: Optional[torch.Tensor],
    *,
    n_groups: int,
    heads_per_group: int,
    o_lora_rank: int,
    nope_dim: int = 448,
    rope_dim: int = 64,
    out: Optional[torch.Tensor] = None,
    wo_b_proj: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """Inverse RoPE + FP8 quant + grouped wo_a + optional wo_b for DeepSeek-V4.1."""
    logger.debug("GEMS_ENFLAME DSV41 O PROJ")

    if attn_out.ndim != 3:
        raise ValueError("attn_out must be [num_tokens, num_heads, head_dim]")
    if attn_out.dtype != torch.bfloat16:
        raise NotImplementedError("dsv41_o_proj: attn_out must be bfloat16")
    if attn_out.device.type != runtime_device.name:
        raise NotImplementedError("dsv41_o_proj runs on enflame GCU devices")

    o, w3, ws3, out = _prepare_o_proj_inputs(
        attn_out,
        positions,
        cos_sin_cache,
        wo_a_weight,
        wo_a_weight_scale,
        n_groups,
        heads_per_group,
        o_lora_rank,
        nope_dim,
        rope_dim,
        out,
        wo_b_proj,
    )
    num_tokens = attn_out.shape[0]
    if num_tokens == 0:
        return out if wo_b_proj is None else wo_b_proj(out)

    if wo_a_weight.dtype == torch.bfloat16:
        if not w3.is_contiguous():
            raise ValueError("dsv41_o_proj: a BF16 wo_a must be contiguous")
        _bf16_o_proj(
            o,
            positions,
            cos_sin_cache,
            w3,
            out.view(num_tokens, n_groups, o_lora_rank).permute(1, 0, 2),
            nope_dim,
            rope_dim,
            gemm_config=_bf16_gemm_config(num_tokens, n_groups),
        )
        return out if wo_b_proj is None else wo_b_proj(out)

    _fp8_o_proj(
        o,
        positions,
        cos_sin_cache,
        w3,
        ws3,
        out,
        n_groups,
        heads_per_group,
        nope_dim,
        rope_dim,
    )
    return out if wo_b_proj is None else wo_b_proj(out)
