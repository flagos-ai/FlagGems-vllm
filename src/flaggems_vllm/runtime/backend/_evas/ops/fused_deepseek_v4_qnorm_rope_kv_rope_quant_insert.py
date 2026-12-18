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

"""EVAS fused DeepSeek-V4 Q RMSNorm + RoPE + KV RoPE + FP8 quantize & cache insert."""

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.runtime.backend._evas.utils.fp8 import float32_to_fp8e4m3_rne
from flag_gems.runtime.backend._evas.utils.int64 import compare_words
from flag_gems.runtime.backend._evas.utils.readonly_data import (
    _is_logically_contiguous,
    prepare_shared_readonly,
)

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)

HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
TOKEN_DATA_BYTES = 576
SCALE_BYTES_PER_TOKEN = 8


def _validate_contract(q, kv, cache, slots, positions, cos_sin, block_size):
    assert q.ndim == 3 and q.shape[2] == HEAD_DIM and q.shape[1] > 0
    assert kv.ndim == 2 and kv.shape[1] == HEAD_DIM
    assert q.dtype == kv.dtype == torch.bfloat16
    assert _is_logically_contiguous(q) and _is_logically_contiguous(kv)
    assert slots.ndim == positions.ndim == 1
    assert positions.shape[0] == q.shape[0]
    assert slots.shape[0] <= min(q.shape[0], kv.shape[0])
    assert block_size > 0
    assert cache.ndim == 2 and cache.dtype == torch.uint8
    assert cache.shape[1] == block_size * (TOKEN_DATA_BYTES + SCALE_BYTES_PER_TOKEN)
    assert cache.stride(1) == 1 and cache.stride(0) >= cache.shape[1]
    assert cache.stride(0) % 2 == 0
    assert cos_sin.ndim == 2 and cos_sin.shape[1] == ROPE_DIM
    assert cos_sin.dtype == torch.float32 and _is_logically_contiguous(cos_sin)
    return q.shape[0], q.shape[1], slots.shape[0]


@triton.jit
def _rotate(rope, cache, position):
    half = tl.arange(0, 32)
    cos = tl.load(cache + position * 64 + half)
    sin = tl.load(cache + position * 64 + 32 + half)
    even, odd = tl.split(tl.reshape(rope, (32, 2)))
    return tl.reshape(
        tl.join(even * cos - odd * sin, even * sin + odd * cos), (64,)
    ).to(tl.bfloat16)


@triton.jit
def _q_body(q, positions, cos_sin, eps, pid, HEADS: tl.constexpr):
    offsets = tl.arange(0, 512)
    rope_offsets = tl.arange(0, 64)
    base = q + pid.to(tl.int64) * 512
    values = tl.load(base + offsets).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(values * values, axis=0) / 512 + eps)
    normalized = values * inv_rms
    tl.store(base + offsets, normalized.to(tl.bfloat16), mask=offsets < 448)
    rope = tl.load(base + 448 + rope_offsets).to(tl.float32) * inv_rms
    position = tl.load(positions + pid // HEADS)
    tl.store(base + 448 + rope_offsets, _rotate(rope, cos_sin, position))


@triton.jit
def _kv_body(
    kv,
    cache,
    cache_fp8,
    cache_bf16,
    slots,
    positions,
    cos_sin,
    token,
    row_stride,
    BLOCK_SIZE: tl.constexpr,
):
    rope_offsets = tl.arange(0, 64)
    slot = tl.load(slots + token)
    if slot >= 0:
        base = kv + token.to(tl.int64) * 512
        position = tl.load(positions + token)
        rope = tl.load(base + 448 + rope_offsets).to(tl.float32)
        rotated = _rotate(rope, cos_sin, position)
        block = slot // BLOCK_SIZE
        offset = slot % BLOCK_SIZE
        block_offset = block.to(tl.int64) * row_stride
        token_offset = block_offset + offset * 576
        tl.store(cache_bf16 + (token_offset + 448) // 2 + rope_offsets, rotated)
        scale_base = cache + block_offset + BLOCK_SIZE * 576 + offset * 8
        cols = tl.arange(0, 64)
        for group in tl.static_range(0, 7):
            values = tl.load(base + group * 64 + cols).to(tl.float32)
            maximum = tl.maximum(tl.max(tl.abs(values), axis=0, keep_dims=True), 1e-4)
            bits = maximum.to(tl.uint32, bitcast=True)
            exponent = (
                (bits >> 23).to(tl.int32)
                - 8
                + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
            )
            scale = (exponent << 23).to(tl.float32, bitcast=True)
            finite = maximum < float("inf")
            scale = tl.where(finite, scale, maximum)
            nonfinite_exponent = (maximum == maximum).to(tl.int32) * 255
            encoded = tl.where(finite, exponent, nonfinite_exponent)
            quantized = float32_to_fp8e4m3_rne(tl.clamp(values / scale, -448.0, 448.0))
            tl.store(cache_fp8 + token_offset + group * 64 + cols, quantized)
            tl.store(scale_base + group + tl.arange(0, 1), encoded.to(tl.uint8))
        tl.store(scale_base + 7, 0)


@libentry()
@triton.jit(do_not_specialize=["pos_size", "pos_upper", "slot_size", "slot_cap"])
def _validate_positions_and_slots_kernel(
    pos_src,
    pos_dst,
    slot_src,
    slot_dst,
    flags,
    pos_size,
    pos_upper,
    slot_size,
    slot_cap,
    POS_WIDE: tl.constexpr,
    SLOT_WIDE: tl.constexpr,
    HAS_SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    zero = tl.full((BLOCK,), 0, tl.uint32)

    p_valid = offsets < pos_size
    if POS_WIDE:
        p_low = tl.load(pos_src + 2 * offsets, p_valid, other=0)
        p_high = tl.load(pos_src + 2 * offsets + 1, p_valid, other=0)
    else:
        p_low = tl.load(pos_src + offsets, p_valid, other=0)
        p_high = tl.where(p_low < 0, -1, 0)
    p_bound = tl.full((BLOCK,), pos_upper, tl.uint32)
    p_invalid = compare_words(p_low, p_high, zero, zero, "lt") | compare_words(
        p_low, p_high, p_bound, zero, "ge"
    )
    tl.store(pos_dst + offsets, p_low, p_valid)
    tl.store(flags + pid * 2, tl.sum((p_invalid & p_valid).to(tl.int32), 0))

    if HAS_SLOTS:
        s_valid = offsets < slot_size
        if SLOT_WIDE:
            s_low = tl.load(slot_src + 2 * offsets, s_valid, other=0)
            s_high = tl.load(slot_src + 2 * offsets + 1, s_valid, other=0)
        else:
            s_low = tl.load(slot_src + offsets, s_valid, other=0)
            s_high = tl.where(s_low < 0, -1, 0)
        s_neg = s_high < 0
        s_bound = tl.full((BLOCK,), slot_cap, tl.uint32)
        s_invalid = (~s_neg) & compare_words(s_low, s_high, s_bound, zero, "ge")
        tl.store(slot_dst + offsets, tl.where(s_neg, -1, s_low), s_valid)
        tl.store(flags + pid * 2 + 1, tl.sum((s_invalid & s_valid).to(tl.int32), 0))
    else:
        tl.store(flags + pid * 2 + 1, 0)


def _checked_positions_and_slots(positions, max_pos, slots, cache_capacity):
    if positions.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("QNorm position: expected int32 or int64 indices")
    if not 0 <= max_pos <= 2**31:
        raise NotImplementedError("EVAS QNorm position supports dimensions up to 2**31")
    has_slots = slots is not None and slots.numel() > 0
    if slots is not None:
        if slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64):
            raise RuntimeError(
                "concat_and_cache_mla requires int32 or int64 slot vectors"
            )
        if not 0 <= cache_capacity <= 2**31:
            raise NotImplementedError(
                "EVAS cache slot addressing supports up to 2**31 slots"
            )

    positions = positions.contiguous()
    pos_out = torch.empty(positions.shape, dtype=torch.int32, device=positions.device)
    slot_out = (
        torch.empty(slots.shape, dtype=torch.int32, device=slots.device)
        if slots is not None
        else None
    )
    if positions.numel() == 0:
        return pos_out, slot_out

    pos_wide = positions.dtype == torch.int64
    pos_ptr = (
        StridedBuffer(
            positions, shape=(2 * positions.numel(),), strides=(1,), dtype=torch.int32
        )
        if pos_wide
        else positions
    )
    if has_slots:
        slots = slots.contiguous()
        slot_wide = slots.dtype == torch.int64
        slot_ptr = (
            StridedBuffer(
                slots, shape=(2 * slots.numel(),), strides=(1,), dtype=torch.int32
            )
            if slot_wide
            else slots
        )
        slot_size = slots.numel()
    else:
        slot_wide = False
        slot_ptr = pos_ptr
        slot_size = 0

    blocks = triton.cdiv(max(positions.numel(), slot_size), 1024)
    flags = torch.empty((blocks, 2), dtype=torch.int32, device=positions.device)
    _validate_positions_and_slots_kernel[(blocks,)](
        pos_ptr,
        pos_out,
        slot_ptr,
        slot_out if has_slots else pos_out,
        flags,
        positions.numel(),
        max_pos,
        slot_size,
        cache_capacity if has_slots else 1,
        POS_WIDE=pos_wide,
        SLOT_WIDE=slot_wide,
        HAS_SLOTS=has_slots,
        BLOCK=1024,
        num_warps=1,
        num_stages=1,
    )
    flags_cpu = flags.cpu()
    if flags_cpu[:, 0].any().item():
        raise RuntimeError(
            f"QNorm position: index out of bounds for dimension of size {max_pos}"
        )
    if has_slots and flags_cpu[:, 1].any().item():
        raise RuntimeError("concat_and_cache_mla: slot index out of cache bounds")
    return pos_out, slot_out


@triton.jit
def _q_body_tiled(
    q,
    positions,
    cos_sin,
    eps,
    pid,
    HEADS: tl.constexpr,
    HEADS_TILE: tl.constexpr,
):
    tiles_per_tok: tl.constexpr = HEADS // HEADS_TILE
    token = pid // tiles_per_tok
    tile_in_tok = pid % tiles_per_tok
    h_offs = tl.arange(0, HEADS_TILE)
    col512 = tl.arange(0, 512)
    col64 = tl.arange(0, 64)
    half = tl.arange(0, 32)

    q_base = (token * HEADS + tile_in_tok * HEADS_TILE) * 512
    values = tl.load(q + (q_base + h_offs[:, None] * 512 + col512[None, :])).to(
        tl.float32
    )
    rope_raw = tl.load(
        q + ((q_base + 448) + h_offs[:, None] * 512 + col64[None, :])
    ).to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(values * values, axis=1, keep_dims=True) / 512 + eps)
    normalized = (values * inv_rms).to(tl.bfloat16)
    tl.store(q + (q_base + h_offs[:, None] * 512 + col512[None, :]), normalized)

    position = tl.load(positions + token)
    cos = tl.load(cos_sin + (position * 64 + half))
    sin = tl.load(cos_sin + (position * 64 + 32 + half))
    rope_norm = rope_raw * inv_rms
    even_f, odd_f = tl.split(tl.reshape(rope_norm, (HEADS_TILE * 32, 2)))
    cos_rep = tl.reshape(
        tl.broadcast_to(cos[None, :], (HEADS_TILE, 32)), (HEADS_TILE * 32,)
    )
    sin_rep = tl.reshape(
        tl.broadcast_to(sin[None, :], (HEADS_TILE, 32)), (HEADS_TILE * 32,)
    )
    rot_even_f = even_f * cos_rep - odd_f * sin_rep
    rot_odd_f = even_f * sin_rep + odd_f * cos_rep
    rotated = tl.reshape(tl.join(rot_even_f, rot_odd_f), (HEADS_TILE, 64)).to(
        tl.bfloat16
    )
    tl.store(q + ((q_base + 448) + h_offs[:, None] * 512 + col64[None, :]), rotated)


@libentry()
@triton.jit(do_not_specialize=["Q_PROGRAMS", "eps", "row_stride"])
def _fused_qnorm_rope_kv_rope_quant_insert_kernel(
    q,
    kv,
    cache,
    cache_fp8,
    cache_bf16,
    slots,
    positions,
    cos_sin,
    eps,
    row_stride,
    Q_PROGRAMS,
    HEADS: tl.constexpr,
    HAS_KV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEADS_TILE: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    if pid < Q_PROGRAMS:
        if HEADS_TILE > 1:
            _q_body_tiled(q, positions, cos_sin, eps, pid, HEADS, HEADS_TILE)
        else:
            _q_body(q, positions, cos_sin, eps, pid, HEADS)
    elif HAS_KV:
        _kv_body(
            kv,
            cache,
            cache_fp8,
            cache_bf16,
            slots,
            positions,
            cos_sin,
            pid - Q_PROGRAMS,
            row_stride,
            BLOCK_SIZE,
        )


def fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache, eps, cache_block_size
):
    logger.debug("GEMS_EVAS FUSED_DEEPSEEK_V4_QNORM_ROPE_KV_ROPE_QUANT_INSERT")
    cos_sin_cache = prepare_shared_readonly(
        cos_sin_cache, out=(q, k_cache), name="cos_sin_cache"
    )
    tokens, heads, kv_tokens = _validate_contract(
        q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache, cache_block_size
    )
    if not tokens:
        return

    if heads % 16 == 0 and tokens >= 32:
        heads_tile = 16
    elif heads % 8 == 0 and tokens >= 4:
        heads_tile = 8
    elif heads % 4 == 0 and tokens >= 2:
        heads_tile = 4
    else:
        heads_tile = 1

    q_programs = tokens * (heads // heads_tile)
    total_programs = q_programs + kv_tokens
    positions, slots = _checked_positions_and_slots(
        position_ids,
        cos_sin_cache.shape[0],
        slot_mapping if kv_tokens else None,
        k_cache.shape[0] * cache_block_size,
    )
    with torch_device_fn.device(q.device):
        _fused_qnorm_rope_kv_rope_quant_insert_kernel[(total_programs,)](
            q,
            kv if kv_tokens else None,
            k_cache if kv_tokens else None,
            k_cache.view(torch.float8_e4m3fn) if kv_tokens else None,
            k_cache.view(torch.bfloat16) if kv_tokens else None,
            slots,
            positions,
            cos_sin_cache,
            eps,
            k_cache.stride(0),
            q_programs,
            HEADS=heads,
            HAS_KV=kv_tokens > 0,
            BLOCK_SIZE=cache_block_size,
            HEADS_TILE=heads_tile,
            enable_fp_fusion=False,
            num_warps=1,
            num_stages=1,
        )
