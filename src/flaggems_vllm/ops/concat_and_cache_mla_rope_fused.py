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

"""Fused MLA RoPE + latent KV concat + paged cache write.

Aligns with vLLM master's ``torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused``:
RoPE is applied to ``q_pe`` and ``k_pe`` in place, then ``kv_c`` and the rotated
``k_pe`` are written into the paged ``kv_cache``. One Triton program per token.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

# enum Fp8KVCacheDataType (same as concat_and_cache_mla)
FP8_KV_CACHE_DATA_TYPE_AUTO = tl.constexpr(0)
FP8_KV_CACHE_DATA_TYPE_FP8E4M3 = tl.constexpr(1)
FP8_KV_CACHE_DATA_TYPE_FP8E5M2 = tl.constexpr(2)


@triton.jit
def _float32_to_fp8_bits(
    value,
    MANTISSA_BITS: tl.constexpr,
    MIN_EXPONENT: tl.constexpr,
    MAX_EXPONENT: tl.constexpr,
    EXPONENT_BIAS: tl.constexpr,
    MAX_FINITE: tl.constexpr,
):
    """Convert fp32 to fp8 bits with round-to-nearest-even and satfinite."""
    bits = value.to(tl.uint32, bitcast=True)
    one = (bits & 0) | 1
    sign = (bits >> 24) & 0x80
    exponent_bits = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exponent = exponent_bits.to(tl.int32) - 127
    significand = mantissa | 0x800000

    shift = tl.where(
        exponent < MIN_EXPONENT,
        23 - MANTISSA_BITS + MIN_EXPONENT - exponent,
        23 - MANTISSA_BITS,
    )
    shift = tl.minimum(tl.maximum(shift, 1), 31).to(tl.uint32)
    mantissa_out = (significand >> shift) & ((1 << MANTISSA_BITS) - 1)
    encoded = tl.where(
        exponent < MIN_EXPONENT,
        0,
        (exponent + EXPONENT_BIAS) << MANTISSA_BITS,
    ).to(tl.uint32)
    encoded |= mantissa_out

    remainder = significand & ((one << shift) - 1)
    halfway = one << (shift - 1)
    round_up = (remainder > halfway) | ((remainder == halfway) & ((encoded & 1) != 0))
    encoded += round_up.to(tl.uint32)

    is_nan = (exponent_bits == 0xFF) & (mantissa != 0)
    overflow = (exponent > MAX_EXPONENT) | (encoded > MAX_FINITE)
    result = tl.where(overflow, MAX_FINITE, encoded) | sign
    result = tl.where(is_nan, 0x7F, result)
    return result.to(tl.uint8)


@triton.jit
def _scaled_fp8_to_uint8(
    value,
    scale,
    KV_DTYPE: tl.constexpr,
    USE_NATIVE_FP8: tl.constexpr,
):
    scaled = value.to(tl.float32) / scale
    if USE_NATIVE_FP8:
        if KV_DTYPE == FP8_KV_CACHE_DATA_TYPE_FP8E4M3:
            quantized = scaled.to(tl.float8e4nv)
        else:
            quantized = scaled.to(tl.float8e5)
        return quantized.to(tl.uint8, bitcast=True)
    elif KV_DTYPE == FP8_KV_CACHE_DATA_TYPE_FP8E4M3:
        return _float32_to_fp8_bits(scaled, 3, -6, 8, 7, 0x7E)
    else:
        return _float32_to_fp8_bits(scaled, 2, -14, 15, 15, 0x7B)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("concat_and_cache_mla_rope_fused"),
    key=["num_tokens", "num_q_heads", "rot_dim", "kv_lora_rank", "KV_DTYPE"],
    strategy=["log", "default", "default", "default", "default"],
    restore_value=["q_pe_ptr", "k_pe_ptr", "kv_cache_ptr"],
    cache_version="concat-and-cache-mla-rope-fused-v1",
)
@triton.jit(do_not_specialize=["num_tokens"])
def concat_and_cache_mla_rope_fused_kernel(
    positions_ptr,  # in,  [num_tokens]
    q_pe_ptr,  # inout, [num_tokens, num_q_heads, rot_dim]
    k_pe_ptr,  # inout, [num_tokens, rot_dim]
    kv_c_ptr,  # in,  [num_tokens, kv_lora_rank]
    cos_sin_cache_ptr,  # in,  [max_position, 2, rot_dim // 2]
    slot_mapping_ptr,  # in,  [num_tokens]
    kv_cache_ptr,  # out, [num_blocks, block_size, kv_lora_rank + rot_dim]
    scale_ptr,  # in, scalar
    # strides
    q_pe_stride_token,
    q_pe_stride_head,
    k_pe_stride,
    kv_c_stride,
    block_stride,
    entry_stride,
    # dims
    num_q_heads,
    rot_dim,
    kv_lora_rank,
    block_size,
    # Only used as an autotune key; grid already encodes the token count.
    num_tokens,
    # configs
    IS_NEOX: tl.constexpr,
    KV_DTYPE: tl.constexpr,
    USE_NATIVE_FP8: tl.constexpr,
    EMBED_BLOCK: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
):
    token_idx = tl.program_id(0)
    slot_idx = tl.load(slot_mapping_ptr + token_idx)
    # DCP/padded tokens still apply RoPE; only their cache store is skipped.
    store_kv = slot_idx >= 0

    pos = tl.load(positions_ptr + token_idx)
    embed_dim = rot_dim // 2
    cs_base = cos_sin_cache_ptr + pos * rot_dim
    rope_dtype = q_pe_ptr.dtype.element_ty

    pairs = tl.arange(0, EMBED_BLOCK)
    pair_mask = pairs < embed_dim
    cos = tl.load(cs_base + pairs, mask=pair_mask, other=0.0)
    sin = tl.load(cs_base + embed_dim + pairs, mask=pair_mask, other=0.0)

    if IS_NEOX:
        # GPT-NeoX style: pair (i, i + embed_dim)
        x_off = pairs
        y_off = pairs + embed_dim
    else:
        # GPT-J style: pair (2i, 2i + 1)
        x_off = pairs * 2
        y_off = pairs * 2 + 1

    # ---- Q RoPE, in place, vectorized across heads and pairs ----
    q_base = q_pe_ptr + token_idx * q_pe_stride_token
    for h_start in range(0, num_q_heads, HEAD_BLOCK):
        heads = h_start + tl.arange(0, HEAD_BLOCK)
        head_mask = heads < num_q_heads
        q_mask = head_mask[:, None] & pair_mask[None, :]

        q_x_off = heads[:, None] * q_pe_stride_head + x_off[None, :]
        q_y_off = heads[:, None] * q_pe_stride_head + y_off[None, :]

        x = tl.load(q_base + q_x_off, mask=q_mask, other=0.0)
        y = tl.load(q_base + q_y_off, mask=q_mask, other=0.0)
        x_dst = (
            (x * cos[None, :]).to(rope_dtype) - (y * sin[None, :]).to(rope_dtype)
        ).to(rope_dtype)
        y_dst = (
            (y * cos[None, :]).to(rope_dtype) + (x * sin[None, :]).to(rope_dtype)
        ).to(rope_dtype)

        tl.store(
            q_base + q_x_off,
            x_dst.to(q_pe_ptr.dtype.element_ty),
            mask=q_mask,
        )
        tl.store(
            q_base + q_y_off,
            y_dst.to(q_pe_ptr.dtype.element_ty),
            mask=q_mask,
        )

    # ---- K RoPE, in place (single head) ----
    k_base = k_pe_ptr + token_idx * k_pe_stride
    kx = tl.load(k_base + x_off, mask=pair_mask, other=0.0)
    ky = tl.load(k_base + y_off, mask=pair_mask, other=0.0)
    kx_dst = ((kx * cos).to(rope_dtype) - (ky * sin).to(rope_dtype)).to(rope_dtype)
    ky_dst = ((ky * cos).to(rope_dtype) + (kx * sin).to(rope_dtype)).to(rope_dtype)
    kx_out = kx_dst.to(k_pe_ptr.dtype.element_ty)
    ky_out = ky_dst.to(k_pe_ptr.dtype.element_ty)
    tl.store(k_base + x_off, kx_out, mask=pair_mask)
    tl.store(k_base + y_off, ky_out, mask=pair_mask)

    if not store_kv:
        return

    # ---- Paged cache position ----
    block_id = slot_idx // block_size
    block_offset = slot_idx % block_size
    cache_base = kv_cache_ptr + block_id * block_stride + block_offset * entry_stride

    if KV_DTYPE != FP8_KV_CACHE_DATA_TYPE_AUTO:
        scale_val = tl.load(scale_ptr)

    # ---- Write kv_c section ----
    for start in range(0, kv_lora_rank, KV_BLOCK):
        idx = start + tl.arange(0, KV_BLOCK)
        mask = idx < kv_lora_rank
        val = tl.load(kv_c_ptr + token_idx * kv_c_stride + idx, mask=mask, other=0.0)
        if KV_DTYPE != FP8_KV_CACHE_DATA_TYPE_AUTO:
            val = _scaled_fp8_to_uint8(val, scale_val, KV_DTYPE, USE_NATIVE_FP8)
        tl.store(cache_base + idx, val, mask=mask)

    # ---- Write rotated k_pe section (after kv_lora_rank) ----
    kx_cache = kx_out
    ky_cache = ky_out
    if KV_DTYPE != FP8_KV_CACHE_DATA_TYPE_AUTO:
        kx_cache = _scaled_fp8_to_uint8(kx_cache, scale_val, KV_DTYPE, USE_NATIVE_FP8)
        ky_cache = _scaled_fp8_to_uint8(ky_cache, scale_val, KV_DTYPE, USE_NATIVE_FP8)
    tl.store(cache_base + kv_lora_rank + x_off, kx_cache, mask=pair_mask)
    tl.store(cache_base + kv_lora_rank + y_off, ky_cache, mask=pair_mask)


def concat_and_cache_mla_rope_fused(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
    kv_c: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_cache_dtype: str,
    kv_cache_scale: torch.Tensor,
) -> None:
    logger.debug("GEMS CONCAT_AND_CACHE_MLA_ROPE_FUSED")

    if runtime.device.vendor_name != "nvidia":
        raise NotImplementedError(
            "concat_and_cache_mla_rope_fused is currently NVIDIA-only"
        )

    if kv_cache.ndim == 4 and kv_cache.shape[2] == 1:
        kv_cache = kv_cache.squeeze(2)

    num_tokens = slot_mapping.size(0)
    if num_tokens == 0:
        return None

    if q_pe.ndim != 3:
        raise ValueError("q_pe must be [num_tokens, num_q_heads, rot_dim]")
    if k_pe.ndim != 2 or kv_c.ndim != 2 or kv_cache.ndim != 3:
        raise ValueError(
            "MLA rope cache expects q_pe[T,H,R], k_pe[T,R], KV[T,D], paged [B,P,D+R]"
        )
    # vLLM V1 may pad q/k/positions for CUDA graphs. slot_mapping
    # determines the actual token count; padded tail entries stay untouched.
    num_padded_tokens = q_pe.shape[0]
    if num_padded_tokens < num_tokens:
        raise ValueError("q_pe cannot contain fewer tokens than slot_mapping")
    if k_pe.shape[0] != num_padded_tokens:
        raise ValueError("k_pe must have the same padded token count as q_pe")
    if kv_c.shape[0] != num_padded_tokens or positions.shape != (num_padded_tokens,):
        raise ValueError("kv_c/positions must match q_pe's padded token count")

    num_q_heads, rot_dim = q_pe.shape[1], q_pe.shape[2]
    kv_lora_rank = kv_c.size(1)
    if k_pe.shape[1] != rot_dim:
        raise ValueError("k_pe's rot_dim must match q_pe")
    if rot_dim % 2 != 0:
        raise ValueError("rot_dim must be even")
    if kv_cache.shape[-1] != kv_lora_rank + rot_dim:
        raise ValueError("kv_cache's last dim must be kv_lora_rank + rot_dim")
    if q_pe.dtype != k_pe.dtype or k_pe.dtype != kv_c.dtype:
        raise ValueError("q_pe/k_pe/kv_c dtype mismatch")
    if q_pe.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(f"Unsupported input dtype: {q_pe.dtype}")
    if positions.dtype != torch.long or slot_mapping.dtype != torch.long:
        raise ValueError("positions and slot_mapping must be int64")
    if positions.stride(0) != 1 or slot_mapping.stride(0) != 1:
        raise NotImplementedError("positions and slot_mapping must be contiguous")
    if any(t.stride(-1) != 1 for t in (q_pe, k_pe, kv_c, kv_cache)):
        raise ValueError("MLA rope cache requires contiguous feature dimensions")
    if kv_cache.stride(1) < kv_cache.size(2):
        raise NotImplementedError("kv_cache rows must not overlap")
    if kv_cache.stride(0) < kv_cache.size(1) * kv_cache.stride(1):
        raise NotImplementedError("kv_cache blocks must not overlap")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != rot_dim:
        raise ValueError("cos_sin_cache must be [max_position, rot_dim]")
    if cos_sin_cache.dtype != q_pe.dtype:
        raise ValueError("cos_sin_cache must have the same dtype as q_pe")
    if not cos_sin_cache.is_contiguous():
        raise ValueError("cos_sin_cache must be contiguous")

    is_auto = kv_cache_dtype in ("auto", "float16", "bfloat16")
    kv_dtype_map = {
        "auto": FP8_KV_CACHE_DATA_TYPE_AUTO,
        "float16": FP8_KV_CACHE_DATA_TYPE_AUTO,
        "bfloat16": FP8_KV_CACHE_DATA_TYPE_AUTO,
        "fp8": FP8_KV_CACHE_DATA_TYPE_FP8E4M3,
        "fp8_e4m3": FP8_KV_CACHE_DATA_TYPE_FP8E4M3,
        "fp8_ds_mla": FP8_KV_CACHE_DATA_TYPE_FP8E4M3,
        "fp8_e5m2": FP8_KV_CACHE_DATA_TYPE_FP8E5M2,
    }
    kv_dtype = kv_dtype_map.get(kv_cache_dtype)
    if kv_dtype is None:
        raise ValueError(f"Unsupported kv_cache_dtype: {kv_cache_dtype}")
    kv_dtype = int(kv_dtype)
    if not is_auto and kv_cache.dtype != torch.uint8:
        raise ValueError("For FP8 kv_cache must be uint8 dtype")
    if is_auto and kv_cache.dtype != kv_c.dtype:
        raise ValueError("For unquantized mode kv_cache must match input dtype")
    if kv_cache_scale.numel() != 1:
        raise ValueError("kv_cache_scale must be scalar")
    if kv_cache_scale.dtype != torch.float32:
        raise ValueError("kv_cache_scale must be float32")

    device = kv_c.device
    for t in (
        positions,
        q_pe,
        k_pe,
        cos_sin_cache,
        slot_mapping,
        kv_cache,
        kv_cache_scale,
    ):
        if t.device != device:
            raise ValueError("MLA rope cache tensors must share the input device")

    # Ampere lacks Triton's fp8e4nv conversion. Use software conversions
    # before SM89; newer NVIDIA GPUs retain the native hardware path.
    use_native_fp8 = device.type == "cuda" and torch.cuda.get_device_capability(
        device
    ) >= (8, 9)

    grid = (num_tokens,)
    EMBED_BLOCK = triton.next_power_of_2(rot_dim // 2)

    with torch_device_fn.device(device):
        concat_and_cache_mla_rope_fused_kernel[grid](
            positions,
            q_pe,
            k_pe,
            kv_c,
            cos_sin_cache,
            slot_mapping,
            kv_cache,
            kv_cache_scale,
            q_pe.stride(0),
            q_pe.stride(1),
            k_pe.stride(0),
            kv_c.stride(0),
            kv_cache.stride(0),
            kv_cache.stride(1),
            num_q_heads,
            rot_dim,
            kv_lora_rank,
            kv_cache.size(1),
            num_tokens,
            IS_NEOX=is_neox,
            KV_DTYPE=kv_dtype,
            USE_NATIVE_FP8=use_native_fp8,
            EMBED_BLOCK=EMBED_BLOCK,
            enable_fp_fusion=(q_pe.dtype == torch.float32),
        )
    return None
