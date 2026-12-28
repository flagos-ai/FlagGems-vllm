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

"""MetaX DeepSeek-V4.1 attention output projection."""

import logging
import weakref
from collections import OrderedDict
from threading import Lock
from typing import Callable, Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.dsv41_o_proj import _as_grouped_weight, _bf16_o_proj
from flaggems_vllm.runtime import device as runtime_device
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops.deep_gemm_fp8_o_proj import (
    _CAST_BLOCK,
    _FP8_TO_INT8,
    _QUANT_BLOCK,
    _compact_rope_supported,
    _fp8_to_int8_round_kernel,
    _launch_quant_int8,
    _quant_buffers,
    _weight_supported,
)
from flaggems_vllm.runtime.backend._metax.ops.w8a8_block_int8_bmm import (
    w8a8_block_int8_bmm,
)

logger = logging.getLogger(__name__)


_WEIGHT_CACHE = OrderedDict()
_WEIGHT_CACHE_LOCK = Lock()
_WEIGHT_CACHE_BYTES = 0
_WEIGHT_CACHE_LIMIT = 512 << 20


@triton.jit
def _rescale_weight_kernel(
    scale,
    out,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SG: tl.constexpr,
    SN: tl.constexpr,
    SK: tl.constexpr,
    FACTOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = (idx // (N * K)) * SG + ((idx // K) % N) * SN + (idx % K) * SK
    vals = tl.load(scale + offset, idx < G * N * K, other=0)
    tl.store(out + idx, vals * FACTOR, idx < G * N * K)


def _quantize_weight_int8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rescale an FP8 block-wise ``wo_a`` onto INT8 with ``amax / 127`` scales."""
    groups, columns, reduction = weight.shape
    out = torch.empty(
        (groups, columns, reduction), dtype=torch.int8, device=weight.device
    )
    n_elements = weight.numel()
    _fp8_to_int8_round_kernel[(triton.cdiv(n_elements, _CAST_BLOCK),)](
        weight.view(torch.int8),
        out,
        n_elements,
        BLOCK=_CAST_BLOCK,
        num_warps=4,
    )
    scale_out = torch.empty(scale.shape, dtype=scale.dtype, device=scale.device)
    _rescale_weight_kernel[(triton.cdiv(scale.numel(), _CAST_BLOCK),)](
        scale,
        scale_out,
        *scale.shape,
        *scale.stride(),
        _FP8_TO_INT8,
        BLOCK=_CAST_BLOCK,
        num_warps=4,
    )
    return out, scale_out


def _cached_weight(weight, scale, source_weight, source_scale):
    global _WEIGHT_CACHE_BYTES
    if source_weight.is_inference() or source_scale.is_inference():
        return _quantize_weight_int8(weight, scale)

    # Temporary grouped views can be recreated on every invocation.
    key = (
        id(source_weight),
        id(source_scale),
        source_weight._version,
        source_scale._version,
        weight.shape,
        weight.device,
        torch_device_fn.current_stream(weight.device).cuda_stream,
    )
    with _WEIGHT_CACHE_LOCK:
        entry = _WEIGHT_CACHE.get(key)
        if entry is not None:
            weight_ref, scale_ref, quantized, _ = entry
            if weight_ref() is source_weight and scale_ref() is source_scale:
                _WEIGHT_CACHE.move_to_end(key)
                return quantized

    quantized = _quantize_weight_int8(weight, scale)
    nbytes = sum(t.numel() * t.element_size() for t in quantized)
    # A cache miss during capture is only materialized on replay.
    if nbytes > _WEIGHT_CACHE_LIMIT or torch_device_fn.is_current_stream_capturing():
        return quantized

    with _WEIGHT_CACHE_LOCK:
        previous = _WEIGHT_CACHE.pop(key, None)
        if previous is not None:
            _WEIGHT_CACHE_BYTES -= previous[3]
        while _WEIGHT_CACHE and _WEIGHT_CACHE_BYTES + nbytes > _WEIGHT_CACHE_LIMIT:
            _, evicted = _WEIGHT_CACHE.popitem(last=False)
            _WEIGHT_CACHE_BYTES -= evicted[3]
        _WEIGHT_CACHE[key] = (
            weakref.ref(source_weight),
            weakref.ref(source_scale),
            quantized,
            nbytes,
        )
        _WEIGHT_CACHE_BYTES += nbytes
    return quantized


def _metax_bf16_gemm_config(T, G, N, K, device):
    """C550 prefill configurations measured with eight 512-wide heads per group."""
    if N != 1024 or K != 4096 or T > 8192:
        return None
    if G == 8 and T >= 512:
        config = (128, 128, 64, 8, 2)
    elif G == 16 and T >= 1024:
        config = (64, 128, 64, 4, 2)
    else:
        return None
    return config if "C550" in torch_device_fn.get_device_name(device) else None


def _dsv41_fp8_o_proj(
    o,
    positions,
    cos_sin_cache,
    weight,
    scale,
    source_weight,
    source_scale,
    z,
    heads_per_group,
    nope_dim,
    rope_dim,
):
    """Run the MetaX INT8 projection into the caller's grouped output view."""
    groups, _, rank = z.shape
    head_dim = nope_dim + rope_dim
    if (
        not _compact_rope_supported(head_dim, rope_dim)
        or head_dim % _QUANT_BLOCK
        or nope_dim % _QUANT_BLOCK != _QUANT_BLOCK - rope_dim
        or not weight.is_contiguous()
        or not _weight_supported(
            weight, scale, groups, rank, heads_per_group * head_dim
        )
    ):
        raise NotImplementedError("dsv41_o_proj: unsupported MetaX FP8 shape or layout")

    with torch_device_fn.device(o.device):
        act_i8, act_scale_i8 = _quant_buffers(o, groups, heads_per_group)
        weight_i8, weight_scale_i8 = _cached_weight(
            weight, scale, source_weight, source_scale
        )
        _launch_quant_int8(
            o,
            positions,
            cos_sin_cache,
            act_i8,
            act_scale_i8,
            0,
            groups,
            heads_per_group,
            rope_dim,
        )
        w8a8_block_int8_bmm(
            act_i8,
            weight_i8,
            act_scale_i8,
            weight_scale_i8,
            block_size=(_QUANT_BLOCK, _QUANT_BLOCK),
            z=z,
            output_dtype=torch.bfloat16,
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
    """Run the grouped wo_a projection and optional wo_b callback on MetaX."""
    logger.debug("GEMS_METAX DSV41_O_PROJ")
    device = attn_out.device
    if device.type != runtime_device.name:
        raise NotImplementedError("dsv41_o_proj requires a MetaX device")
    if attn_out.ndim != 3:
        raise ValueError("attn_out must be [num_tokens, num_heads, head_dim]")
    if attn_out.dtype != torch.bfloat16:
        raise NotImplementedError("dsv41_o_proj: attn_out must be bfloat16")
    if min(n_groups, heads_per_group, o_lora_rank) <= 0:
        raise ValueError("groups, heads per group and rank must be positive")
    if o_lora_rank % _QUANT_BLOCK:
        raise NotImplementedError("o_lora_rank must be a multiple of 128")

    head_dim = nope_dim + rope_dim
    tokens, padded_heads, attn_head_dim = attn_out.shape
    n_heads = n_groups * heads_per_group
    if attn_head_dim != head_dim or padded_heads < n_heads:
        raise ValueError(
            "attn_out does not match the requested head count or dimensions"
        )
    if not 0 < rope_dim <= nope_dim or rope_dim % 2 or head_dim & (head_dim - 1):
        raise NotImplementedError("dsv41_o_proj: unsupported RoPE dimensions")
    group_dim = heads_per_group * head_dim
    if group_dim % _QUANT_BLOCK:
        raise NotImplementedError("group width must be a multiple of 128")

    inputs = (attn_out, positions, cos_sin_cache, wo_a_weight)
    if wo_a_weight_scale is not None:
        inputs += (wo_a_weight_scale,)
    if any(t.device != device for t in inputs):
        raise ValueError("dsv41_o_proj: inputs must be on the attention device")
    if any(t.requires_grad for t in inputs):
        raise NotImplementedError("dsv41_o_proj does not support autograd")
    if (
        positions.shape != (tokens,)
        or positions.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.shape[1] != rope_dim
        or cos_sin_cache.stride(-1) != 1
        or attn_out.stride(-1) != 1
    ):
        raise ValueError("unsupported positions, RoPE cache or attention layout")

    fp8 = wo_a_weight.dtype == torch.float8_e4m3fn
    if wo_a_weight.dtype == torch.bfloat16:
        if wo_a_weight_scale is not None:
            raise ValueError("a BF16 wo_a takes no weight_scale")
    elif not fp8:
        raise NotImplementedError("wo_a must be FP8 (e4m3fn) or BF16")
    elif wo_a_weight_scale is None or wo_a_weight_scale.dtype != torch.float32:
        raise NotImplementedError("only FP32 128x128 block scales are supported")

    weight, scale = _as_grouped_weight(
        wo_a_weight, wo_a_weight_scale, n_groups, o_lora_rank, group_dim
    )
    if not weight.is_contiguous():
        raise ValueError("dsv41_o_proj: wo_a must be contiguous")
    out_shape = (tokens, n_groups * o_lora_rank)
    if out is None:
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
    elif (
        out.shape != out_shape
        or out.dtype != torch.bfloat16
        or out.device != device
        or not out.is_contiguous()
    ):
        raise ValueError(f"out must be contiguous {out_shape} bfloat16 on {device}")
    if tokens == 0:
        return out if wo_b_proj is None else wo_b_proj(out)

    o = attn_out[:, :n_heads, :]
    z = out.view(tokens, n_groups, o_lora_rank).permute(1, 0, 2)
    if fp8:
        _dsv41_fp8_o_proj(
            o,
            positions,
            cos_sin_cache,
            weight,
            scale,
            wo_a_weight,
            wo_a_weight_scale,
            z,
            heads_per_group,
            nope_dim,
            rope_dim,
        )
    else:
        config = _metax_bf16_gemm_config(
            tokens, n_groups, o_lora_rank, group_dim, device
        )
        with torch_device_fn.device(device):
            _bf16_o_proj(
                o,
                positions,
                cos_sin_cache,
                weight,
                z,
                nope_dim,
                rope_dim,
                gemm_config=config,
            )
    return out if wo_b_proj is None else wo_b_proj(out)
