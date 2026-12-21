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

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fp8_storage import e4m3fn_ue8m0_scale
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_CACHE_BF16 = tl.constexpr(0)
_CACHE_FP8 = tl.constexpr(1)
_CACHE_PACKED_V4 = tl.constexpr(2)
_CACHE_PACKED_MXFP8 = 3


@triton.jit
def _quantize_ue8m0(values, NUM_BLOCKS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    tiles = tl.reshape(values, (NUM_BLOCKS, BLOCK_SIZE))
    absmax = tl.maximum(tl.max(tl.abs(tiles), axis=1), 1e-4)
    exponent = tl.ceil(tl.log2(absmax / 448.0))
    inv_scale = tl.exp2(-exponent)
    scaled = tiles * tl.reshape(inv_scale, (NUM_BLOCKS, 1))
    quantized = tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
    return quantized, exponent


@triton.jit
def _fused_deepseek_v4_kv_rope_insert_kernel(
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    fp8_scale,
    cache_block_size: tl.constexpr,
    cache_block_stride,
    cache_token_stride,
    CACHE_KIND: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    slot_id = tl.load(slot_mapping + token_idx)
    if slot_id < 0:
        return

    position = tl.load(position_ids + token_idx)
    cs_base = cos_sin_cache + position * 64
    pair_idx = tl.arange(0, 32)
    cos = tl.load(cs_base + pair_idx)
    sin = tl.load(cs_base + 32 + pair_idx)

    if CACHE_KIND == _CACHE_PACKED_V4:
        dims = tl.arange(0, 512)
        nope_values = tl.load(
            kv + token_idx * 512 + dims, mask=dims < 448, other=0.0
        ).to(tl.float32)
        rope_dims = tl.arange(0, 64)
        rope_values = tl.load(kv + token_idx * 512 + 448 + rope_dims).to(tl.float32)

        quantized, exponent = _quantize_ue8m0(nope_values, 8, 64)
        quantized = tl.reshape(quantized, (512,)).to(tl.uint8, bitcast=True)
        even, odd = tl.split(tl.reshape(rope_values, (32, 2)))
        rotated_rope = tl.interleave(
            even * cos - odd * sin, tl.fma(even, sin, odd * cos)
        )

        block_idx = slot_id // cache_block_size
        pos_in_block = slot_id % cache_block_size
        block_base = k_cache + block_idx * cache_block_stride
        token_base = block_base + pos_in_block * 576
        tl.store(token_base + dims, quantized, mask=dims < 448)
        rope_base = (token_base + 448).to(tl.pointer_type(tl.bfloat16))
        tl.store(rope_base + rope_dims, rotated_rope.to(tl.bfloat16))

        scale_base = block_base + cache_block_size * 576 + pos_in_block * 8
        scale_dims = tl.arange(0, 8)
        encoded = tl.minimum(tl.maximum(exponent + 127.0, 0.0), 255.0)
        tl.store(scale_base + scale_dims, encoded.to(tl.uint8), mask=scale_dims < 7)
        tl.store(scale_base + 7, tl.zeros((), dtype=tl.uint8))
        return

    dims = tl.arange(0, 512)
    values = tl.load(kv + token_idx * 512 + dims, mask=dims < 448, other=0.0).to(
        tl.float32
    )
    rope_dims = tl.arange(0, 64)
    rope_values = tl.load(kv + token_idx * 512 + 448 + rope_dims).to(tl.float32)
    even, odd = tl.split(tl.reshape(rope_values, (32, 2)))
    rotated_rope = tl.interleave(even * cos - odd * sin, tl.fma(even, sin, odd * cos))
    tiles = tl.reshape(values, (8, 64))
    rotated = tl.reshape(
        tl.where(tl.arange(0, 8)[:, None] == 7, rotated_rope[None, :], tiles),
        (512,),
    )

    if CACHE_KIND >= _CACHE_PACKED_V4:
        rotated = rotated.to(tl.bfloat16).to(tl.float32)

    block_idx = slot_id // cache_block_size
    pos_in_block = slot_id % cache_block_size
    block_base = k_cache + block_idx * cache_block_stride

    if CACHE_KIND == _CACHE_BF16:
        dst = block_base + pos_in_block * cache_token_stride + dims
        tl.store(dst, rotated.to(tl.bfloat16))
    elif CACHE_KIND == _CACHE_FP8:
        dst = block_base + pos_in_block * cache_token_stride + dims
        scaled = rotated * (1.0 / tl.load(fp8_scale))
        tl.store(dst, tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv))
    else:
        token_base = block_base + pos_in_block * 512
        quantized, exponent = _quantize_ue8m0(rotated, 16, 32)
        quantized = tl.reshape(quantized, (512,)).to(tl.uint8, bitcast=True)
        tl.store(token_base + dims, quantized)

        scale_base = block_base + cache_block_size * 512 + pos_in_block * 16
        scale_dims = tl.arange(0, 16)
        encoded = tl.minimum(tl.maximum(exponent + 127.0, 0.0), 255.0)
        tl.store(scale_base + scale_dims, encoded.to(tl.uint8))


@triton.jit
def _multiply_preserve_zero(left, right):
    # An FMA with a zero of the product's sign preserves signed zero.
    sign = (left.to(tl.int32, bitcast=True) ^ right.to(tl.int32, bitcast=True)) & (
        -2147483648
    )
    return tl.fma(left, right, sign.to(tl.float32, bitcast=True))


@triton.jit
def _quantize_gpu_groups(
    values,
    BLOCK_TOKENS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    ENCODE_FP8: tl.constexpr,
    CLAMP_GROUPS: tl.constexpr,
    DIVIDE_ABSMAX: tl.constexpr,
):
    groups: tl.constexpr = 512 // GROUP_SIZE
    tiles = tl.reshape(values, (BLOCK_TOKENS, groups, GROUP_SIZE))
    absmax = tl.maximum(tl.max(tl.abs(tiles), axis=2), 1e-4)
    code, inverse = e4m3fn_ue8m0_scale(absmax, DIVIDE_ABSMAX)
    scaled = tiles * inverse[:, :, None]
    if CLAMP_GROUPS:
        scaled = tl.clamp(scaled, -448.0, 448.0)
    quantized = ENCODE_FP8(scaled, tiles)
    return tl.reshape(quantized, (BLOCK_TOKENS, 512)), code.to(tl.uint8)


@triton.jit
def _insert_kv_gpu_tile(
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    fp8_scale,
    num_tokens,
    cache_block_stride,
    cache_token_stride,
    CACHE_BLOCK_SIZE: tl.constexpr,
    CACHE_KIND: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    ENCODE_FP8: tl.constexpr,
    SCALAR_SLOT_CHECK: tl.constexpr,
    PRESERVE_ZERO: tl.constexpr,
    FUSE_ODD_SINE: tl.constexpr,
    DIVIDE_ABSMAX: tl.constexpr,
    INLINE_MXFP8_SCALE: tl.constexpr,
):
    tokens = tl.program_id(0) * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    if SCALAR_SLOT_CHECK and BLOCK_TOKENS == 1:
        # A scalar slot test lets a skipped token leave before any vector work.
        slot = tl.load(slot_mapping + tl.program_id(0))
        if slot < 0:
            return
        slots = tl.full((1,), 0, tl.int64) + slot
    else:
        slots = tl.load(slot_mapping + tokens, tokens < num_tokens, other=-1)
    live = (tokens < num_tokens) & (slots >= 0)
    # Mask before following positions: skipped rows may have invalid position
    # IDs, including an entirely empty cos/sin table when all slots are negative.
    positions = tl.load(position_ids + tokens, live, other=0)
    pairs = tl.arange(0, 32)
    cs = cos_sin_cache + positions[:, None] * 64 + pairs[None, :]
    cosine = tl.load(cs, live[:, None], other=0.0)
    sine = tl.load(cs + 32, live[:, None], other=0.0)

    dims = tl.arange(0, 512)
    kv_base = kv + tokens[:, None].to(tl.int64) * 512
    # Read disjoint NoPE and RoPE ranges. The RoPE result replaces the
    # masked tail in the ordinary and MXFP8 cache paths.
    values = tl.load(
        kv_base + dims[None, :], live[:, None] & (dims[None, :] < 448), other=0
    ).to(tl.float32)
    rope_dims = tl.arange(0, 64)
    rope = tl.load(kv_base + 448 + rope_dims[None, :], live[:, None], other=0).to(
        tl.float32
    )
    even, odd = tl.split(tl.reshape(rope, (BLOCK_TOKENS, 32, 2)))
    if PRESERVE_ZERO:
        odd_sine = _multiply_preserve_zero(odd, sine)
    else:
        odd_sine = odd * sine
    negative_odd_sine = (odd_sine.to(tl.int32, bitcast=True) ^ -2147483648).to(
        tl.float32, bitcast=True
    )
    rotated_even = tl.fma(even, cosine, negative_odd_sine)
    if FUSE_ODD_SINE:
        rotated_odd = tl.fma(even, sine, odd * cosine)
    elif PRESERVE_ZERO:
        rotated_odd = tl.fma(odd, cosine, _multiply_preserve_zero(even, sine))
    else:
        rotated_odd = tl.fma(odd, cosine, even * sine)
    rotated_rope = tl.reshape(tl.join(rotated_even, rotated_odd), (BLOCK_TOKENS, 64))

    safe_slots = tl.maximum(slots, 0)
    blocks = safe_slots // CACHE_BLOCK_SIZE
    offsets = safe_slots % CACHE_BLOCK_SIZE
    page = k_cache + blocks[:, None] * cache_block_stride

    if CACHE_KIND == 2:
        payload, codes = _quantize_gpu_groups(
            values, BLOCK_TOKENS, 64, ENCODE_FP8, PRESERVE_ZERO, DIVIDE_ABSMAX
        )
        token = page + offsets[:, None] * 576
        tl.store(
            token + dims[None, :],
            payload,
            live[:, None] & (dims[None, :] < 448),
        )
        rope_dst = (token + 448).to(tl.pointer_type(tl.bfloat16))
        tl.store(
            rope_dst + rope_dims[None, :], rotated_rope.to(tl.bfloat16), live[:, None]
        )
        scale_dims = tl.arange(0, 8)
        scale = page + CACHE_BLOCK_SIZE * 576 + offsets[:, None] * 8
        # Write all eight bytes, including the mandatory zero padding byte.
        tl.store(
            scale + scale_dims[None, :],
            tl.where(scale_dims[None, :] < 7, codes, 0).to(tl.uint8),
            live[:, None],
        )
    else:
        rows = tl.reshape(values, (BLOCK_TOKENS, 8, 64))
        rotated = tl.reshape(
            tl.where(
                tl.arange(0, 8)[None, :, None] == 7,
                rotated_rope[:, None, :],
                rows,
            ),
            (BLOCK_TOKENS, 512),
        )
        if CACHE_KIND == 0:
            dst = page + offsets[:, None] * cache_token_stride + dims[None, :]
            tl.store(dst, rotated.to(tl.bfloat16), live[:, None])
        elif CACHE_KIND == 1:
            dst = page + offsets[:, None] * cache_token_stride + dims[None, :]
            # Per-tensor FP8 quantizes FP32 RoPE directly: no BF16 round trip.
            scaled = rotated * (1.0 / tl.load(fp8_scale))
            tl.store(
                dst.to(tl.pointer_type(tl.uint8)),
                ENCODE_FP8(tl.clamp(scaled, -448.0, 448.0), rotated),
                live[:, None],
            )
        else:
            # MXFP8, unlike per-tensor FP8, rounds RoPE to BF16 first.
            rounded = rotated.to(tl.bfloat16).to(tl.float32)
            payload, codes = _quantize_gpu_groups(
                rounded, BLOCK_TOKENS, 32, ENCODE_FP8, PRESERVE_ZERO, DIVIDE_ABSMAX
            )
            if INLINE_MXFP8_SCALE:
                token_base = page + offsets[:, None] * 528
                scale = token_base + 512
            else:
                token_base = page + offsets[:, None] * 512
                scale = page + CACHE_BLOCK_SIZE * 512 + offsets[:, None] * 16
            tl.store(token_base + dims[None, :], payload, live[:, None])
            scale_dims = tl.arange(0, 16)
            tl.store(scale + scale_dims[None, :], codes, live[:, None])


def _validate_inputs(
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    cache_block_size: int,
    fp8_scale: Optional[torch.Tensor] = None,
    kv_mxfp8: bool = False,
) -> Optional[int]:
    """Validate the shared vLLM contract; return the cache kind or None if empty."""
    if not (
        kv.is_contiguous()
        and kv.ndim == 2
        and kv.shape[1] == 512
        and kv.dtype == torch.bfloat16
    ):
        raise RuntimeError("kv must be contiguous bfloat16 [tokens, 512]")
    if not (
        k_cache.device == kv.device
        and k_cache.ndim == 3
        and cache_block_size > 0
        and k_cache.shape[1] == cache_block_size
        and k_cache.stride(2) == 1
    ):
        raise RuntimeError("k_cache must be a paged cache on the KV device")
    for tensor in (slot_mapping, position_ids):
        if not (
            tensor.device == kv.device
            and tensor.dtype == torch.int64
            and tensor.ndim == 1
            and tensor.is_contiguous()
        ):
            raise RuntimeError(
                "slots and positions must be contiguous int64 on the KV device"
            )
    if not (
        position_ids.shape[0] == kv.shape[0] and slot_mapping.shape[0] <= kv.shape[0]
    ):
        raise RuntimeError("positions must match KV rows; slots may omit padded rows")
    if not (
        cos_sin_cache.device == kv.device
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.shape[1] == 64
        and cos_sin_cache.is_contiguous()
    ):
        raise RuntimeError("cos_sin_cache must be contiguous float32 [max_pos, 64]")
    packed = k_cache.dtype == torch.uint8
    fp8 = k_cache.dtype == torch.float8_e4m3fn
    if not (packed or fp8 or k_cache.dtype == torch.bfloat16):
        raise RuntimeError("cache must be uint8, bfloat16 or float8_e4m3fn")
    cache_width = (528 if kv_mxfp8 else 584) if packed else 512
    if k_cache.shape[2] != cache_width:
        raise RuntimeError("cache row width does not match its dtype")
    if fp8 and not (
        fp8_scale is not None
        and fp8_scale.device == kv.device
        and fp8_scale.dtype == torch.float32
        and fp8_scale.numel() == 1
    ):
        raise RuntimeError("fp8 cache requires one float32 KV scale on the KV device")
    if slot_mapping.shape[0] == 0:
        return

    page_stride, token_stride, _ = k_cache.stride()
    if packed:
        if token_stride != cache_width:
            raise NotImplementedError("packed cache requires a contiguous page layout")
        page_elements = cache_block_size * cache_width
        if not kv_mxfp8 and (page_stride % 2 or k_cache.storage_offset() % 2):
            raise NotImplementedError("packed V4 requires BF16-aligned pages")
        cache_kind = 3 if kv_mxfp8 else 2
    else:
        if token_stride < cache_width:
            raise NotImplementedError("cache token records must not overlap")
        page_elements = (cache_block_size - 1) * token_stride + cache_width
        cache_kind = 1 if fp8 else 0
    if page_stride < page_elements:
        raise NotImplementedError("cache pages must not overlap")
    return cache_kind


def fused_deepseek_v4_kv_rope_insert(
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    cache_block_size: int,
    fp8_scale: Optional[torch.Tensor] = None,
    kv_mxfp8: bool = False,
) -> None:
    """Apply GPT-J RoPE to the last 64 KV dims and update the paged cache.

    KV is read-only contiguous BF16 [N,512]; process M<=N unique live slots.
    Negative slots are padding. Cache widths are 512 for BF16/per-tensor
    E4M3, 584 for packed V4, and 528 for packed MXFP8 (kv_mxfp8=True).
    Packed V4 stores scales at the end of each page. MXFP8 uses page-tail
    scales except on Hygon and THead, which store 16 scale bytes immediately
    after each token's 512 payload bytes.

    The NVIDIA path retains PR #1083's fixed one-warp/token mapping and
    explicit no-autotune exemption. Ascend supplies a backend override.
    """
    logger.debug("GEMS FUSED_DEEPSEEK_V4_KV_ROPE_INSERT")
    cache_kind = _validate_inputs(
        kv,
        k_cache,
        slot_mapping,
        position_ids,
        cos_sin_cache,
        cache_block_size,
        fp8_scale,
        kv_mxfp8,
    )
    if cache_kind is None:
        return

    with torch_device_fn.device(kv.device):
        _fused_deepseek_v4_kv_rope_insert_kernel[(slot_mapping.shape[0],)](
            kv,
            k_cache,
            slot_mapping,
            position_ids,
            cos_sin_cache,
            fp8_scale,
            cache_block_size,
            k_cache.stride(0),
            k_cache.stride(1),
            CACHE_KIND=cache_kind,
            num_warps=1,
        )
