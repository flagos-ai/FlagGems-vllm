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


from __future__ import annotations

import functools
import math
from typing import Optional, Tuple

import torch

from flaggems_vllm.ops.flash_mla_sparse_fwd_w8a8_model1 import model1_attention
from flaggems_vllm.ops.flash_mla_sparse_fwd_w8a8_v32 import v32_sparse_attention
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import HAS_TLE

__all__ = ["flash_mla_sparse_fwd_w8a8"]


@functools.lru_cache(maxsize=None)
def is_hopper_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] == 9


def flash_mla_sparse_fwd_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: Optional[torch.Tensor],
    q_scale: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    indices: torch.Tensor,
    softmax_scale: Optional[float] = None,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    *,
    cache_tokens: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sparse MLA decode using the separate per-token cache format of dense MLA.

    q_nope [B, 1, H, 512] and k_cache_lora [P, 64, 512] are FP8 e4m3fn;
    q_rope [B, 1, H, R] and k_cache_rope [P, 64, R] are BF16.
    R is 0 for inputs without RoPE, or 64 for the RoPE component.
    Both NoPE and RoPE store values divided by the corresponding FP32 scale:
    q_scale [B, 1, H, 1] and k_scale [P, 64, 1]. This directly accepts
    quantize_q_ckv_per_token / quantize_k_ckv_per_token outputs from dense MLA.
    V is the dequantized 512-dimensional NoPE cache. H must be 64 or 128.

    indices [B, 1, topk] contains int32 physical token IDs (page * 64 + slot).
    Negative and out-of-range IDs are ignored. topk_length [B] optionally
    limits the number of entries read per request. attn_sink [H] affects
    output only. Inputs must be finite, with positive finite scales.

    Native V4 takes 448 contiguous FP8 query channels, seven FP32 scales and
    64 unscaled BF16 RoPE channels. Pass the uint8 [P,64,1,584] page view
    as k_cache_lora with k_cache_rope and k_scale set to None. cache_tokens
    optionally excludes padding in the last page.

    Returns BF16 output [B, 1, H, 512] and natural-log FP32 LSE [B, H, 1].
    Empty attention produces zero output and +inf LSE. Forward only.
    Sensitive rows use FP32 recomputation inline, during merge, or in the
    existing separate repair kernel, depending on the selected path.
    Requires FlagTree cross-dtype WGMMA support (PR #1001).
    """
    if not HAS_TLE or v32_sparse_attention is None or model1_attention is None:
        raise NotImplementedError(
            "FP8 sparse MLA requires Hopper and FlagTree GPU extensions"
        )
    device = q_nope.device
    device_index = torch.cuda.current_device() if device.index is None else device.index
    if device.type != "cuda" or not is_hopper_device(device_index):
        raise NotImplementedError("FP8 sparse MLA requires NVIDIA Hopper CUDA")
    if k_cache_lora.dtype == torch.uint8:
        if k_cache_rope is not None or k_scale is not None:
            raise ValueError("Native V4 cache pages already contain RoPE and scales")
        if attn_sink is not None or topk_length is not None:
            raise NotImplementedError("Native V4 uses the full supplied index row")
        if (
            q_nope.ndim != 4
            or q_nope.shape[1] != 1
            or q_rope.ndim != 4
            or q_scale.ndim != 4
        ):
            raise ValueError("Expected query components with singleton query length")
        if q_rope.shape[1] != 1 or q_scale.shape[1] != 1:
            raise ValueError("Expected singleton RoPE and scale query length")
        return model1_attention(
            q_nope,
            q_rope,
            q_scale,
            k_cache_lora,
            indices,
            tokens=(
                k_cache_lora.shape[0] * 64 if cache_tokens is None else cache_tokens
            ),
            scale=512**-0.5 if softmax_scale is None else float(softmax_scale),
        )
    return v32_sparse_attention(
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        indices,
        softmax_scale,
        attn_sink,
        topk_length,
        cache_tokens=cache_tokens,
    )


def validate_sparse_int8_inputs(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: Optional[torch.Tensor],
    q_scale: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    indices: torch.Tensor,
    *,
    softmax_scale: Optional[float],
    attn_sink: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    out: Optional[torch.Tensor] = None,
    cache_tokens: Optional[int] = None,
    device_label: str = "CUDA",
    allow_4d_kv: bool = False,
    max_queries: Optional[int] = None,
    max_topk: Optional[int] = None,
    allow_zero_heads: bool = False,
    allow_wide_heads: bool = False,
    topk_length_2d: bool = False,
    require_aligned16: bool = False,
) -> tuple[int, int, int, int, int, int, float, int, Optional[torch.Tensor]]:
    """Shared contract validation for Hygon and MetaX INT8 sparse FlashMLA."""
    if k_cache_rope is None or k_scale is None:
        raise ValueError(
            "INT8 sparse FlashMLA requires explicit k_cache_rope and k_scale"
        )
    if q_nope.ndim != 4 or q_nope.shape[-1] != 512:
        raise NotImplementedError("requires Q [batch, queries, heads, 512]")
    batch, sq, heads, _ = q_nope.shape
    if max_queries is not None:
        if sq < 1 or sq > max_queries:
            raise NotImplementedError(
                f"requires Q [batch, 1..{max_queries}, heads, 512]"
            )
    elif sq == 0:
        raise ValueError("Requires positive SQ")
    valid_heads = (
        (allow_zero_heads and heads == 0)
        or heads in (16, 32, 64, 128)
        or (allow_wide_heads and heads >= 64 and heads % 64 == 0)
    )
    if not valid_heads:
        raise NotImplementedError("requires supported INT8 sparse query head count")
    if allow_4d_kv:
        if (
            k_cache_lora.ndim not in (3, 4)
            or k_cache_lora.shape[1] != 64
            or k_cache_lora.shape[-1] != 512
            or (k_cache_lora.ndim == 4 and k_cache_lora.shape[2] != 1)
        ):
            raise NotImplementedError(
                "requires KV [pages, 64, 512] or [pages, 64, 1, 512]"
            )
    else:
        if (
            k_cache_lora.ndim != 3
            or k_cache_lora.shape[1] != 64
            or k_cache_lora.shape[-1] != 512
        ):
            raise ValueError("Requires rank-three KV [pages, 64, 512]")
    pages = k_cache_lora.shape[0]
    if indices.ndim != 3 or indices.shape[:2] != (batch, sq):
        raise ValueError("Expected indices [B, SQ, TOPK]")
    topk = indices.shape[-1]
    if max_topk is not None and topk > max_topk:
        raise ValueError(f"indices must have topk <= {max_topk}")
    if indices.dtype != torch.int32:
        raise TypeError("indices must be INT32")
    if q_nope.dtype != torch.int8 or k_cache_lora.dtype != torch.int8:
        raise TypeError("Q and KV content must be INT8")
    if (
        q_rope.dtype not in (torch.bfloat16, torch.float16)
        or k_cache_rope.dtype != q_rope.dtype
    ):
        raise TypeError("RoPE tensors must have matching BF16 or FP16 dtype")
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        raise TypeError("scales must be FP32")
    rope = q_rope.shape[-1]
    if (
        q_rope.ndim != 4
        or rope not in (0, 64)
        or q_rope.shape != (batch, sq, heads, rope)
        or k_cache_rope.shape != (*k_cache_lora.shape[:-1], rope)
        or q_scale.shape != (batch, sq, heads, 1)
        or k_scale.shape != (*k_cache_lora.shape[:-1], 1)
    ):
        raise ValueError(
            "RoPE/scales must match content rows with trailing dimension 0 or 64 / 1"
        )
    if topk_length is not None:
        if topk_length_2d:
            if sq == 1 and topk_length.shape == (batch,):
                topk_length = topk_length[:, None]
            if topk_length.shape != (batch, sq) or topk_length.dtype != torch.int32:
                raise ValueError("topk_length must be INT32 [batch, queries]")
        elif topk_length.dtype != torch.int32 or topk_length.shape != (batch * sq,):
            raise ValueError("Expected int32 topk_length [B*SQ]")
    if attn_sink is not None and (
        attn_sink.shape != (heads,) or attn_sink.dtype != torch.float32
    ):
        raise ValueError("attn_sink must be FP32 [heads]")
    if out is not None and (
        out.shape != (batch, sq, heads, 512) or out.dtype != q_rope.dtype
    ):
        raise ValueError("out must match output shape and RoPE dtype")
    core_tensors = (
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        indices,
    )
    optional = tuple(t for t in (topk_length, attn_sink, out) if t is not None)
    device = q_nope.device
    if device.type != "cuda" or any(
        t.device != device for t in core_tensors + optional
    ):
        raise ValueError(f"all inputs must share a {device_label} device")
    if any(not t.is_contiguous() for t in core_tensors + optional):
        raise ValueError("all inputs and output must be contiguous")
    if require_aligned16 and any(
        t.numel() and t.data_ptr() % 16 for t in core_tensors[:6]
    ):
        raise NotImplementedError("requires 16-byte aligned content, RoPE and scales")
    if (
        out is not None
        and out.numel()
        and any(
            out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
            for tensor in core_tensors + optional[:-1]
        )
    ):
        raise ValueError("out must not alias an input")
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float))
    ):
        raise TypeError("softmax_scale must be a Python number")
    scale = (512 + rope) ** -0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("softmax_scale must be finite and positive")
    max_tokens = pages * 64
    if cache_tokens is None:
        tokens = max_tokens
    else:
        if (
            isinstance(cache_tokens, bool)
            or not isinstance(cache_tokens, int)
            or cache_tokens < 0
            or cache_tokens > max_tokens
        ):
            raise ValueError(
                f"cache_tokens must be an integer in [0, {max_tokens}], got {cache_tokens!r}"
            )
        tokens = cache_tokens
    return batch, sq, heads, pages, topk, rope, scale, tokens, topk_length
