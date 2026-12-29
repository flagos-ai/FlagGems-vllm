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

"""Noncausal ViT attention adapters for EVAS LPU.

Supports arbitrary 8-aligned head dimensions up to 256 (including Qwen3.6 ViT's
head_dim=72 as well as 64, 80, 128, 256), strided Q/K/V views, packed varlen
cu_seqlens, and zero host synchronization on graph replay.
"""

import logging
import math

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor
from .attention import flash_attn_varlen_func

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _pack_kernel(
    X,
    Y,
    N,
    S,
    H,
    D,
    SB,
    ST,
    SH,
    SD,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = i // (H * D)
    offset = token // S * SB + token % S * ST + (i // D % H) * SH + i % D * SD
    if MODE == 0:
        value = tl.full((BLOCK,), 0.0, tl.float32)
    else:
        value = tl.load(X + offset, mask=i < N, other=0)
        if MODE == -1:
            value = -value
    tl.store(Y + i, value, mask=i < N)


def _pack(x: torch.Tensor, mode: int = 1) -> torch.Tensor:
    tokens = math.prod(x.shape[:-2])
    output_shape = (tokens, x.shape[-2], x.shape[-1])
    if x.is_contiguous() and mode == 1 and x.storage_offset() == 0:
        return x.view(output_shape)
    if (
        mode != 0
        and x.device.type == "lpu"
        and x.split_dim() != -1
        and (not x.is_contiguous() or x.storage_offset() != 0)
    ):
        x = x.contiguous()
        if mode == 1:
            return x.view(output_shape)
    y = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    if tokens and x.numel():
        if x.ndim == 3:
            sequence, sb, st, sh, sd = x.shape[0], 0, *x.stride()
        else:
            sequence = x.shape[1]
            sb, st, sh, sd = x.stride()
        with torch_device_fn.device(x.device):
            _pack_kernel[(triton.cdiv(y.numel(), 1024),)](
                x,
                y,
                y.numel(),
                sequence,
                x.shape[-2],
                x.shape[-1],
                sb,
                st,
                sh,
                sd,
                mode,
                BLOCK=1024,
                num_warps=1,
                num_stages=1,
            )
    return y


@libentry()
@triton.jit
def _uniform_cu(Q, K, B, SQ, SK, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Q + i, i * SQ, mask=i <= B)
    tl.store(K + i, i * SK, mask=i <= B)


def supports_vit_attention(head_size: int, dtype: torch.dtype) -> bool:
    """Metadata gate for EVAS ViT attention (8-aligned head_size <= 256, fp16/bf16)."""
    return (
        isinstance(head_size, int)
        and 8 <= head_size <= 256
        and head_size % 8 == 0
        and dtype in (torch.float16, torch.bfloat16)
    )


def _check_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dimensions: int):
    if q.device.type != "lpu":
        raise NotImplementedError("EVAS ViT attention requires an LPU device")
    if q.ndim != dimensions or k.ndim != dimensions or v.ndim != dimensions:
        raise ValueError(f"Q/K/V must all have {dimensions} dimensions")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("ViT FlagGems attention requires FP16 or BF16 Q/K/V")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q/K/V dtypes must match")
    if q.device != k.device or q.device != v.device:
        raise ValueError("Q/K/V devices must match")
    if k.shape != v.shape or q.shape[-1] != k.shape[-1]:
        raise ValueError("K/V shapes and Q/K head dimensions must match")
    if not supports_vit_attention(q.shape[-1], q.dtype):
        raise ValueError(
            f"EVAS ViT adapter supports 8-aligned head_size <= 256, got {q.shape[-1]}"
        )
    if k.shape[-2] <= 0 or q.shape[-2] % k.shape[-2]:
        raise ValueError("KV heads must divide Q heads")


def _check_cu(cu_q: torch.Tensor, cu_k: torch.Tensor, device: torch.device):
    if cu_q.ndim != 1 or cu_k.ndim != 1 or cu_q.shape != cu_k.shape:
        raise ValueError("Q/K cumulative lengths must be equal-sized vectors")
    if cu_q.numel() < 2:
        raise ValueError("Cumulative lengths must include a start and end")
    if cu_q.dtype not in (torch.int32, torch.int64) or cu_k.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Cumulative lengths must be int32 or int64")
    if cu_q.device != device or cu_k.device != device:
        raise ValueError("Cumulative lengths must be on the Q/K/V device")
    if not cu_q.is_contiguous() or not cu_k.is_contiguous():
        raise ValueError("Cumulative lengths must be contiguous")


def _as_i32_cu(cu: torch.Tensor) -> torch.Tensor:
    if cu.dtype == torch.int32:
        return cu
    return cast_tensor(cu, torch.int32)


def _varlen_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    scale: float | None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
) -> torch.Tensor:
    _check_qkv(q, k, v, 3)
    _check_cu(cu_q, cu_k, q.device)
    if scale is not None and not math.isfinite(scale):
        raise ValueError("Attention scale must be finite")
    if q.shape[0] == 0:
        return torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if k.shape[0] == 0:
        return _pack(q, mode=0)

    k, v = _pack(k), _pack(v)
    if scale == 0.0:
        q = _pack(q, mode=0)
        scale = 1.0
    elif scale is not None and scale < 0.0:
        q = _pack(q, mode=-1)
        scale = -scale
    else:
        q = _pack(q)

    cu_q_i32 = _as_i32_cu(cu_q)
    cu_k_i32 = cu_q_i32 if cu_k is cu_q else _as_i32_cu(cu_k)
    eff_max_q = q.shape[0] if max_seqlen_q is None else min(max_seqlen_q, q.shape[0])
    eff_max_k = k.shape[0] if max_seqlen_k is None else min(max_seqlen_k, k.shape[0])
    return flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q_i32,
        cu_seqlens_k=cu_k_i32,
        max_seqlen_q=eff_max_q,
        max_seqlen_k=eff_max_k,
        dropout_p=0.0,
        softmax_scale=scale,
        causal=False,
        fa_version=2,
    )


def vision_flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, scale=None):
    """Packed [tokens, heads, dim] noncausal ViT attention on EVAS LPU."""
    logger.debug("GEMS_EVAS VISION_FLASH_ATTN_VARLEN")
    return _varlen_impl(q, k, v, cu_seqlens_q, cu_seqlens_k, scale)


def vit_flash_attn_wrapper(
    q,
    k,
    v,
    batch_size,
    is_rocm_aiter=False,
    fa_version=None,
    scale=None,
    cu_seqlens=None,
    max_seqlen=None,
):
    """vLLM-compatible [batch, tokens, heads, dim] ViT attention on EVAS LPU."""
    logger.debug("GEMS_EVAS VIT_FLASH_ATTN_WRAPPER")
    del is_rocm_aiter, fa_version
    _check_qkv(q, k, v, 4)
    if q.shape[0] != batch_size or k.shape[0] != batch_size:
        raise ValueError("Q/K batch dimensions must equal batch_size")
    if max_seqlen is not None and isinstance(max_seqlen, torch.Tensor):
        if max_seqlen.numel() != 1:
            raise ValueError("max_seqlen must be a scalar tensor")

    total_q = q.shape[0] * q.shape[1]
    total_k = k.shape[0] * k.shape[1]
    if total_q == 0:
        return torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if cu_seqlens is None:
        cu_q = torch.empty((batch_size + 1,), device=q.device, dtype=torch.int32)
        cu_k = torch.empty_like(cu_q)
        with torch_device_fn.device(q.device):
            _uniform_cu[(triton.cdiv(batch_size + 1, 256),)](
                cu_q,
                cu_k,
                batch_size,
                q.shape[1],
                k.shape[1],
                BLOCK=256,
                num_warps=1,
                num_stages=1,
            )
        max_q, max_k = q.shape[1], k.shape[1]
    else:
        if total_q != total_k:
            raise ValueError(
                "Shared cu_seqlens requires equal total Q/K tokens; use "
                "vision_flash_attn_varlen for packed cross attention"
            )
        cu_q = cu_k = cu_seqlens
        if (
            isinstance(max_seqlen, int)
            and not isinstance(max_seqlen, bool)
            and max_seqlen > 0
        ):
            max_q = max_k = max_seqlen
        else:
            max_q = max_k = None

    q_flat, k_flat, v_flat = _pack(q), _pack(k), _pack(v)
    output = _varlen_impl(
        q_flat,
        k_flat,
        v_flat,
        cu_q,
        cu_k,
        scale,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
    )
    return output.view(q.shape)
