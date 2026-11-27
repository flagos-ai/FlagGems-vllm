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

"""Ascend KV-only RoPE, quantization and insertion in the vLLM cache layout."""

import functools
import logging
from typing import Optional

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _get_vector_core_count(device_index: int) -> int:
    """Query once per device; do not bake a particular 910B SKU into the grid."""
    import torch_npu
    import triton.runtime.driver as driver

    with torch_npu.npu.device(device_index):
        try:
            props = driver.active.utils.get_device_properties(device_index)
            count = int(props["num_vectorcore"])
        except (AttributeError, KeyError, RuntimeError):
            # Older FlagTree runtimes expose the same device capability
            # through torch_npu instead of the Triton property dictionary.
            count = int(torch.npu.get_device_limit(device_index)["vector_core_num"])
    if not 1 <= count <= 65535:
        raise RuntimeError(f"invalid Ascend vector-core count: {count}")
    return count


@triton.jit
def _f32_to_e4m3_bits(values):
    """Encode E4M3FN with round-to-nearest-even and finite saturation."""
    bits = values.to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    magnitude_bits = bits & 0x7FFFFFFF
    clamped_bits = tl.minimum(magnitude_bits, 0x43E00000)
    # Round the retained three mantissa bits, including carry into the exponent.
    normal = ((clamped_bits + 0x7FFFF + ((clamped_bits >> 20) & 1)) >> 20) - 960
    magnitude = clamped_bits.to(tl.float32, bitcast=True)
    # At 2**14 the FP32 ULP equals an E4M3 subnormal step (2**-9).
    rounded = (magnitude + 16384.0).to(tl.int32, bitcast=True)
    subnormal = rounded - 0x46800000
    code = tl.where(clamped_bits >= 0x3C800000, normal, subnormal)
    code = tl.where(magnitude_bits > 0x7F800000, 0x7F, code)
    return (sign | code).to(tl.uint8)


@triton.jit
def _quantize_ue8m0(values):
    """Quantize each BF16-origin row; avoid scalar float-to-integer casts."""
    absmax = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-4)
    raw_scale = absmax / 448.0
    bits = raw_scale.to(tl.int32, bitcast=True)
    code = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    # code=e+127, so the reciprocal's biased exponent is 127-e=254-code.
    inverse = ((254 - code) << 23).to(tl.float32, bitcast=True)
    quantized = _f32_to_e4m3_bits(values * inverse[:, None])
    return quantized, code.to(tl.uint8)


@triton.jit
def _pack_v4_payload(data, rope, ROWS: tl.constexpr):
    # Two FP8 bytes per BF16-sized word keep the entire 576-byte payload in
    # one DMA write. The BF16 view is a bit carrier for the quantized prefix.
    lanes = tl.arange(0, 256)
    even = tl.broadcast_to((2 * lanes)[None, :], (ROWS, 256))
    odd = tl.broadcast_to((2 * lanes + 1)[None, :], (ROWS, 256))
    signed_bytes = data.to(tl.int8, bitcast=True)
    lo = tl.gather(signed_bytes, even, axis=1).to(tl.int32) & 255
    hi = tl.gather(signed_bytes, odd, axis=1).to(tl.int32)
    words = lo | (hi << 8)
    data_words = words.to(tl.int16).to(tl.bfloat16, bitcast=True)
    packed = tl.full((ROWS, 512), 0, tl.bfloat16)
    packed = al.insert_slice(packed, data_words, (0, 0), (ROWS, 256), (1, 1))
    return al.insert_slice(packed, rope.to(tl.bfloat16), (0, 224), (ROWS, 64), (1, 1))


@triton.jit
def _gather_angles(table, positions, slots, rows: tl.constexpr):
    # Fetch each indirect position as a contiguous row before rotating in UB.
    columns = tl.arange(0, 64)
    gathered = tl.full((rows, 64), 0.0, tl.float32)
    for i in range(rows):
        slot = al.get_element(slots, (i,))
        if slot >= 0:
            position = al.get_element(positions, (i,))
            angle_row = tl.load(table + position * 64 + columns)
            gathered = al.insert_slice(
                gathered, angle_row[None, :], (i, 0), (1, 64), (1, 1)
            )
    return gathered


@triton.jit
def _scatter_cache_rows(
    cache_bytes,
    cache_bf16,
    slots,
    payload,
    scales,
    block_stride,
    token_stride,
    PAGE_SIZE: tl.constexpr,
    CACHE_KIND: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    # Extract whole contiguous rows in UB. A tensor of indirect GM pointers
    # can lower to an element-by-element loop on the 910B SIMD path.
    columns = tl.arange(0, 512)
    for i in range(TILE_ROWS):
        slot = al.get_element(slots, (i,))
        if slot >= 0:
            slot32 = slot.to(tl.int32)
            block = slot32 // PAGE_SIZE
            offset = slot32 - block * PAGE_SIZE
            page = block.to(tl.int64) * block_stride
            row = al.extract_slice(payload, (i, 0), (1, 512), (1, 1)).reshape(512)
            if CACHE_KIND == 0:
                dst = (page + offset.to(tl.int64) * token_stride) // 2
                tl.store(cache_bf16 + dst + columns, row)
            else:
                dst = page + offset * 576
                tl.store(cache_bf16 + dst // 2 + columns, row, columns < 288)
                scale_row = al.extract_slice(scales, (i, 0), (1, 32), (1, 1)).reshape(
                    32
                )
                scale_dst = page + PAGE_SIZE * 576 + offset * 8
                lanes = tl.arange(0, 32)
                tl.store(cache_bytes + scale_dst + lanes, scale_row, lanes < 7)
                tl.store(cache_bytes + scale_dst + 7, tl.full((), 0, tl.uint8))


@triton.jit
def _insert_fp8_rows(
    kv,
    cache,
    slots,
    positions,
    table,
    scale,
    num_tokens,
    block_stride,
    token_stride,
    PAGE_SIZE: tl.constexpr,
    PROGRAMS: tl.constexpr,
    CACHE_KIND: tl.constexpr,
):
    # Row-local encoding limits the live FP32 intermediates in UB.
    columns = tl.arange(0, 512)
    pairs = tl.arange(0, 32)
    tokens_per_program = tl.cdiv(num_tokens, PROGRAMS)
    start = tl.program_id(0) * tokens_per_program
    if CACHE_KIND == 1:
        inverse_scale = 1.0 / tl.load(scale)
    for token in range(start, tl.minimum(start + tokens_per_program, num_tokens)):
        slot = tl.load(slots + token)
        if slot >= 0:
            position = tl.load(positions + token)
            row = tl.load(kv + token.to(tl.int64) * 512 + columns).to(tl.float32)
            even = tl.gather(row, 448 + 2 * pairs, axis=0)
            odd = tl.gather(row, 449 + 2 * pairs, axis=0)
            angle = table + position * 64 + pairs
            cosine = tl.load(angle)
            sine = tl.load(angle + 32)
            rope = tl.interleave(
                even * cosine - odd * sine, tl.fma(even, sine, odd * cosine)
            )
            rotated = tl.where(columns >= 448, tl.gather(rope, columns & 63, 0), row)
            slot32 = slot.to(tl.int32)
            page = slot32 // PAGE_SIZE
            offset = slot32 - page * PAGE_SIZE
            page_base = page.to(tl.int64) * block_stride
            if CACHE_KIND == 1:
                dst = page_base + offset.to(tl.int64) * token_stride
                tl.store(
                    cache + dst + columns, _f32_to_e4m3_bits(rotated * inverse_scale)
                )
            else:
                rounded = rotated.to(tl.bfloat16).to(tl.float32)
                quantized, codes = _quantize_ue8m0(rounded.reshape(16, 32))
                tl.store(
                    cache + page_base + offset * 512 + columns, quantized.reshape(512)
                )
                scale_dst = page_base + PAGE_SIZE * 512 + offset * 16
                tl.store(cache + scale_dst + tl.arange(0, 16), codes)


@triton.jit(
    do_not_specialize=["num_tokens", "cache_block_stride", "cache_token_stride"]
)
def _fused_deepseek_v4_kv_rope_insert_kernel(
    kv,
    cache_bytes,
    cache_bf16,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    fp8_scale,
    num_tokens,
    cache_block_stride,
    cache_token_stride,
    CACHE_BLOCK_SIZE: tl.constexpr,
    CACHE_KIND: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    if CACHE_KIND == 1 or CACHE_KIND == 3:
        _insert_fp8_rows(
            kv,
            cache_bytes,
            slot_mapping,
            position_ids,
            cos_sin_cache,
            fp8_scale,
            num_tokens,
            cache_block_stride,
            cache_token_stride,
            CACHE_BLOCK_SIZE,
            NUM_PROGRAMS,
            CACHE_KIND,
        )
    else:
        rows = tl.arange(0, TILE_ROWS)
        columns = tl.arange(0, 512)
        pairs = tl.arange(0, 32)
        num_tiles = tl.cdiv(num_tokens, TILE_ROWS)
        tiles_per_program = tl.cdiv(num_tiles, NUM_PROGRAMS)
        start = tl.program_id(0) * tiles_per_program

        for tile in range(start, tl.minimum(start + tiles_per_program, num_tiles)):
            tokens = tile * TILE_ROWS + rows
            valid = tokens < num_tokens
            slots = tl.load(slot_mapping + tokens, valid, other=-1)
            positions = tl.load(position_ids + tokens, valid, other=0)
            kv_offsets = tokens[:, None].to(tl.int64) * 512 + columns[None, :]
            values = tl.load(kv + kv_offsets, valid[:, None], other=0)
            if CACHE_KIND != 0:
                values = values.to(tl.float32)
            angles = _gather_angles(cos_sin_cache, positions, slots, TILE_ROWS)
            cosine = al.extract_slice(angles, (0, 0), (TILE_ROWS, 32), (1, 1))
            sine = al.extract_slice(angles, (0, 32), (TILE_ROWS, 32), (1, 1))
            even_idx = tl.broadcast_to(448 + 2 * pairs[None, :], (TILE_ROWS, 32))
            odd_idx = tl.broadcast_to(449 + 2 * pairs[None, :], (TILE_ROWS, 32))
            even = tl.gather(values, even_idx, axis=1).to(tl.float32)
            odd = tl.gather(values, odd_idx, axis=1).to(tl.float32)
            rotated_even = even * cosine - odd * sine
            rotated_odd = tl.fma(even, sine, odd * cosine)
            rope = tl.interleave(rotated_even, rotated_odd)
            if CACHE_KIND == 0:
                payload = al.insert_slice(
                    values, rope.to(tl.bfloat16), (0, 448), (TILE_ROWS, 64), (1, 1)
                )
                scales = tl.full((TILE_ROWS, 8), 0, tl.uint8)
            else:
                grouped = tl.reshape(values, (TILE_ROWS * 8, 64))
                quantized, codes = _quantize_ue8m0(grouped)
                payload = _pack_v4_payload(
                    quantized.reshape(TILE_ROWS, 512), rope, TILE_ROWS
                )
                # Pad the UB rows so slicing a token's scale bytes is 32B-aligned.
                scales = al.insert_slice(
                    tl.full((TILE_ROWS, 32), 0, tl.uint8),
                    tl.reshape(codes, (TILE_ROWS, 8)),
                    (0, 0),
                    (TILE_ROWS, 8),
                    (1, 1),
                )
            _scatter_cache_rows(
                cache_bytes,
                cache_bf16,
                slots,
                payload,
                scales,
                cache_block_stride,
                cache_token_stride,
                CACHE_BLOCK_SIZE,
                CACHE_KIND,
                TILE_ROWS,
            )


def _cache_views(kv, k_cache, cache_kind):
    """No-copy views only; the compiler never sees an FP8 cache pointer."""
    cache_bytes = k_cache.view(torch.uint8)
    if cache_kind == 0:
        cache_bf16 = k_cache
    elif cache_kind == 2:
        if any(s % 2 for s in k_cache.stride()[:-1]) or k_cache.storage_offset() % 2:
            raise NotImplementedError(
                "packed V4 requires BF16-aligned page/token strides and storage offset"
            )
        cache_bf16 = k_cache.view(torch.bfloat16)
    else:
        # Unused constexpr branches are eliminated, so no cache conversion or
        # temporary allocation is needed for FP8 and packed MXFP8.
        cache_bf16 = kv
    return cache_bytes, cache_bf16


def _launch_shape(num_tokens: int, device_index: int, cache_kind: int):
    core_count = _get_vector_core_count(device_index)
    # Keep each active vector core occupied for decode. Use wider contiguous
    # KV tiles after there are enough rows to fill the grid with that tile.
    tile_rows = (8, 1, 4, 1)[cache_kind]
    if num_tokens < core_count * tile_rows:
        tile_rows = 1
    return min(triton.cdiv(num_tokens, tile_rows), core_count), tile_rows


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
    """Rotate and optionally quantize KV, then update the paged SWA cache.

    BF16, per-tensor E4M3, packed V4 and packed MXFP8 retain the vLLM v0.32
    interface. Each program owns a contiguous range of input tiles. Quantized
    paths use smaller tiles to fit the quantization intermediates in UB.
    """
    # Backend exports are imported while the package is initializing.
    from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import _validate_inputs

    logger.debug("GEMS_ASCEND FUSED_DEEPSEEK_V4_KV_ROPE_INSERT")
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
    if kv.device.type not in ("npu", "privateuseone"):
        raise RuntimeError("the Ascend override requires an NPU device")
    if k_cache.shape[0] * cache_block_size >= 2**31:
        raise NotImplementedError("Ascend cache allocations must have <2^31 slots")

    cache_bytes, cache_bf16 = _cache_views(kv, k_cache, cache_kind)
    with torch_device_fn.device(kv.device):
        num_tokens = slot_mapping.numel()
        programs, tile_rows = _launch_shape(num_tokens, kv.device.index, cache_kind)
        _fused_deepseek_v4_kv_rope_insert_kernel[(programs,)](
            kv,
            cache_bytes,
            cache_bf16,
            slot_mapping,
            position_ids,
            cos_sin_cache,
            fp8_scale,
            num_tokens,
            cache_bytes.stride(0),
            cache_bytes.stride(1),
            CACHE_BLOCK_SIZE=cache_block_size,
            CACHE_KIND=cache_kind,
            NUM_PROGRAMS=programs,
            TILE_ROWS=tile_rows,
        )
