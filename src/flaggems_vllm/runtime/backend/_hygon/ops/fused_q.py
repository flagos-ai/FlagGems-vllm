# Copyright 2026 FlagOS Contributors
# Copyright contributors to the vLLM project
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

"""Hygon BW1000 (gfx936) fused_q matching the public vLLM contract.

Every call allocates fresh, independent output tensors with no output slot
caching or module-level tensor caches. On gfx936 (64-lane wavefront, 80 CU):
- Standard contiguous BF16 -> FP8 inputs use 13-argument kernels with constant
  strides, precomputed per-CTA reciprocal scaling, short E4M3FN encoding,
  uint16-packed MQA RoPE stores, and branchless IEEE-754 UE8M0 quantization.
- Non-contiguous BF16 -> FP8 views (e.g. split QKV / transposed ql_nope) use
  the stride-aware packed kernel.
- Optional modes (has_indexer=False, quantize_mqa=False, interleaved RoPE,
  zero tokens, or non-gfx936 devices) use the general fallback kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_FP8_DTYPE = torch.float8_e4m3fn
_USE_FNUZ = False
_FP8_MAX = 448.0
_IS_GFX936_CACHE: dict[int, bool] = {}


def _is_hygon_gfx936(device_index: int) -> bool:
    cached = _IS_GFX936_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        target = triton.runtime.driver.active.get_current_target()
        result = (
            getattr(target, "backend", None) == "hip"
            and getattr(target, "arch", None) == "gfx936"
        )
    except Exception:
        result = False
    _IS_GFX936_CACHE[device_index] = result
    return result


def _select_hygon_route(
    num_tokens: int,
    num_q_heads: int,
) -> tuple[str, int, int, int]:
    """Select the measured gfx936 kernel route: (kind, mqa_heads, idx_heads, warps)."""
    if num_tokens <= 6 or num_q_heads % 2 != 0:
        return ("compact_3d", 2, 1, 1)
    if num_tokens < 96:
        return ("packed", 2, 4, 1)
    if num_tokens < 1024:
        if num_q_heads % 4 == 0:
            return ("packed", 4, 4, 2)
        return ("packed", 2, 4, 1)
    if num_q_heads % 4 == 0:
        return ("packed", 4, 8, 1)
    return ("packed", 2, 8, 1)


@triton.jit
def _get_cos_sin(
    cos_sin_cache_ptr,
    cos_sin_cache_stride,
    pos,
    HALF_ROT_DIM: tl.constexpr,
):
    block = tl.arange(0, HALF_ROT_DIM)
    cos = tl.load(cos_sin_cache_ptr + pos * cos_sin_cache_stride + block).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + pos * cos_sin_cache_stride + block + HALF_ROT_DIM
    ).to(tl.float32)
    return cos, sin


@triton.jit
def _fp8_ue8m0_quantize(vals, FP8_MAX: tl.constexpr, USE_FNUZ: tl.constexpr):
    """Quantize float32 values to FP8 E4M3 with a ue8m0 (power-of-2) scale."""
    vals = vals.to(tl.float32)
    amax = tl.max(tl.abs(vals))
    scale = tl.div_rn(tl.maximum(amax, 1e-4), FP8_MAX)
    scale = tl.math.exp2(tl.math.ceil(tl.math.log2(scale)))
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
    fp8_vals = tl.div_rn(vals, scale).to(fp8_dtype)
    return fp8_vals, scale


@triton.jit
def _encode_e4m3fn(values):
    """Short gfx936 FP32 -> E4M3FN encoder."""
    bits = values.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    sign = (bits >> 24) & 0x80
    rounded = magnitude + 0x7FFFF + ((magnitude >> 20) & 1)
    normal = tl.minimum((rounded >> 20) - 960, 126)
    # At 2**14, an FP32 ULP equals one E4M3FN subnormal step, 2**-9.
    biased = magnitude.to(tl.float32, bitcast=True) + 16384.0
    subnormal = biased.to(tl.uint32, bitcast=True) - 0x46800000
    code = tl.where(magnitude < 0x3C800000, subnormal, normal)
    # The gfx936 lowering saturates infinity and maps all NaNs to code 127.
    code = tl.where(magnitude > 0x7F800000, 127, code)
    return (sign | code).to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _amax_direct_scale_branchless(amax, CUTOFF: tl.constexpr):
    """Bit-exact ue8m0 scale exp2(ceil(log2(max(amax, 1e-4) / 448.0)))."""
    clamped = tl.maximum(amax, 1e-4)
    bits = clamped.to(tl.uint32, bitcast=True)
    exponent = bits & 0x7F800000
    mantissa = bits & 0x007FFFFF
    round_up = (mantissa > CUTOFF).to(tl.uint32) << 23
    direct = (exponent - 0x04000000 + round_up).to(tl.float32, bitcast=True)
    return tl.where(bits < 0x7F800000, direct, clamped)


@triton.jit
def _ue8m0_inv_scale_branchless(scale):
    """Bit-exact reciprocal of a ue8m0 power-of-2 scale (2^k -> 2^-k)."""
    bits = scale.to(tl.uint32, bitcast=True)
    inv_normal = (0x7F000000 - bits).to(tl.float32, bitcast=True)
    inv_special = tl.where(bits == 0x7F800000, 0.0, scale)
    return tl.where(bits < 0x7F800000, inv_normal, inv_special)


@triton.jit
def _fused_q_compact_3d_contig_kernel(
    pos_ptr,
    q_pe_ptr,
    q_pe_cos_sin_ptr,
    index_q_ptr,
    index_q_cos_sin_ptr,
    ql_nope_ptr,
    q_scale_ptr,
    index_weights_ptr,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_q_fp8_ptr,
    index_weights_out_ptr,
    mqa_q_fp8_ptr,
    NUM_Q_HEADS: tl.constexpr,
):
    """Contiguous 3D kernel for small decode batches (N <= 6) on gfx936."""
    tok_idx = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    head_idx = tl.program_id(2)
    mqa_stride0: tl.constexpr = NUM_Q_HEADS * 576
    nope_stride0: tl.constexpr = NUM_Q_HEADS * 512
    pe_stride0: tl.constexpr = NUM_Q_HEADS * 64

    if pid == 2:
        first_head = head_idx * 2
        if first_head >= NUM_Q_HEADS:
            return
        inv_scale = 1.0 / tl.load(q_scale_ptr)
        cols = tl.arange(0, 512)
        for local_head in range(2):
            q_head_idx = first_head + local_head
            if q_head_idx < NUM_Q_HEADS:
                vals = tl.load(
                    ql_nope_ptr + tok_idx * nope_stride0 + q_head_idx * 512 + cols
                ).to(tl.float32)
                tl.store(
                    mqa_q_fp8_ptr + tok_idx * mqa_stride0 + q_head_idx * 576 + cols,
                    _encode_e4m3fn(vals * inv_scale),
                )
        return

    if pid == 0:
        first_head = head_idx * 2
        if first_head >= NUM_Q_HEADS:
            return
        pos = tl.load(pos_ptr + tok_idx)
        cos, sin = _get_cos_sin(q_pe_cos_sin_ptr, 64, pos, 32)
        inv_scale = 1.0 / tl.load(q_scale_ptr)
        rot_off = tl.arange(0, 32)
        for local_head in range(2):
            q_head_idx = first_head + local_head
            if q_head_idx < NUM_Q_HEADS:
                src = q_pe_ptr + tok_idx * pe_stride0 + q_head_idx * 64
                x1 = tl.load(src + rot_off * 2).to(tl.float32)
                x2 = tl.load(src + rot_off * 2 + 1).to(tl.float32)
                r1 = (x1 * cos - x2 * sin) * inv_scale
                r2 = (x2 * cos + x1 * sin) * inv_scale
                e_u8 = _encode_e4m3fn(r1).to(tl.uint8, bitcast=True)
                o_u8 = _encode_e4m3fn(r2).to(tl.uint8, bitcast=True)
                packed16 = e_u8.to(tl.uint16) | (o_u8.to(tl.uint16) << 8)
                dst16 = (
                    mqa_q_fp8_ptr + tok_idx * mqa_stride0 + q_head_idx * 576 + 512
                ).to(tl.pointer_type(tl.uint16))
                tl.store(dst16 + rot_off, packed16)
        return

    if head_idx >= 32:
        return
    pos = tl.load(pos_ptr + tok_idx)
    cos, sin = _get_cos_sin(index_q_cos_sin_ptr, 64, pos, 32)
    col = tl.arange(0, 32)
    iq_base = index_q_ptr + tok_idx * 4096 + head_idx * 128
    left = tl.load(iq_base + col).to(tl.float32)
    right = tl.load(iq_base + 32 + col).to(tl.float32)
    tail0 = tl.load(iq_base + 64 + col).to(tl.float32)
    tail1 = tl.load(iq_base + 96 + col).to(tl.float32)
    left_rot = left * cos - right * sin
    right_rot = right * cos + left * sin
    amax = tl.max(
        tl.maximum(
            tl.maximum(tl.abs(left_rot), tl.abs(right_rot)),
            tl.maximum(tl.abs(tail0), tl.abs(tail1)),
        )
    )
    scale = _amax_direct_scale_branchless(amax, 0x00600000)
    inv_scale = _ue8m0_inv_scale_branchless(scale)
    dst = index_q_fp8_ptr + tok_idx * 4096 + head_idx * 128 + col
    tl.store(dst, _encode_e4m3fn(left_rot * inv_scale))
    tl.store(dst + 32, _encode_e4m3fn(right_rot * inv_scale))
    tl.store(dst + 64, _encode_e4m3fn(tail0 * inv_scale))
    tl.store(dst + 96, _encode_e4m3fn(tail1 * inv_scale))
    weight = tl.load(index_weights_ptr + tok_idx * 32 + head_idx).to(tl.float32)
    weight *= scale
    weight *= index_weights_softmax_scale
    weight *= index_weights_head_scale
    tl.store(index_weights_out_ptr + tok_idx * 32 + head_idx, weight)


@triton.jit
def _fused_q_packed_contig_kernel(
    pos_ptr,
    q_pe_ptr,
    q_pe_cos_sin_ptr,
    index_q_ptr,
    index_q_cos_sin_ptr,
    ql_nope_ptr,
    q_scale_ptr,
    index_weights_ptr,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_q_fp8_ptr,
    index_weights_out_ptr,
    mqa_q_fp8_ptr,
    NUM_Q_HEADS: tl.constexpr,
    MQA_HEADS: tl.constexpr,
    IDX_HEADS: tl.constexpr,
):
    """Contiguous packed kernel (MQA_HEADS/CTA + IDX_HEADS/CTA) on gfx936."""
    tl.static_assert(
        NUM_Q_HEADS % MQA_HEADS == 0 and 32 % IDX_HEADS == 0 and IDX_HEADS >= 2
    )
    mqa_groups: tl.constexpr = NUM_Q_HEADS // MQA_HEADS
    mqa_stride0: tl.constexpr = NUM_Q_HEADS * 576
    nope_stride0: tl.constexpr = NUM_Q_HEADS * 512
    pe_stride0: tl.constexpr = NUM_Q_HEADS * 64

    token = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)

    if task < mqa_groups:
        first_head = task * MQA_HEADS
        inv_scale = 1.0 / tl.load(q_scale_ptr)
        cols = tl.arange(0, 512)
        for local_head in range(MQA_HEADS):
            head = first_head + local_head
            vals = tl.load(ql_nope_ptr + token * nope_stride0 + head * 512 + cols).to(
                tl.float32
            )
            tl.store(
                mqa_q_fp8_ptr + token * mqa_stride0 + head * 576 + cols,
                _encode_e4m3fn(vals * inv_scale),
            )

        pos = tl.load(pos_ptr + token)
        rope_elems: tl.constexpr = MQA_HEADS * 32
        idx = tl.arange(0, rope_elems)
        h_off = idx // 32
        p_off = idx % 32
        cos = tl.load(q_pe_cos_sin_ptr + pos * 64 + p_off).to(tl.float32)
        sin = tl.load(q_pe_cos_sin_ptr + pos * 64 + 32 + p_off).to(tl.float32)
        g_head = first_head + h_off
        pe_src = q_pe_ptr + token * pe_stride0 + g_head * 64
        left = tl.load(pe_src + 2 * p_off).to(tl.float32)
        right = tl.load(pe_src + 2 * p_off + 1).to(tl.float32)
        even = (left * cos - right * sin) * inv_scale
        odd = (right * cos + left * sin) * inv_scale
        e_u8 = _encode_e4m3fn(even).to(tl.uint8, bitcast=True)
        o_u8 = _encode_e4m3fn(odd).to(tl.uint8, bitcast=True)
        packed16 = e_u8.to(tl.uint16) | (o_u8.to(tl.uint16) << 8)
        dest16 = (mqa_q_fp8_ptr + token * mqa_stride0 + g_head * 576 + 512).to(
            tl.pointer_type(tl.uint16)
        )
        tl.store(dest16 + p_off, packed16)
        return

    first_index = (task - mqa_groups) * IDX_HEADS
    pos = tl.load(pos_ptr + token)
    cos, sin = _get_cos_sin(index_q_cos_sin_ptr, 64, pos, 32)
    col = tl.arange(0, 32)
    heads = first_index + tl.arange(0, IDX_HEADS)
    src = index_q_ptr + token * 4096 + heads[:, None] * 128 + col[None, :]
    left = tl.load(src).to(tl.float32)
    right = tl.load(src + 32).to(tl.float32)
    tail0 = tl.load(src + 64).to(tl.float32)
    tail1 = tl.load(src + 96).to(tl.float32)
    left_rot = left * cos[None, :] - right * sin[None, :]
    right_rot = right * cos[None, :] + left * sin[None, :]
    local_max = tl.maximum(
        tl.maximum(tl.abs(left_rot), tl.abs(right_rot)),
        tl.maximum(tl.abs(tail0), tl.abs(tail1)),
    )
    amax = tl.max(local_max, axis=1)
    scale = _amax_direct_scale_branchless(amax, 0x00600000)
    inv_scale = _ue8m0_inv_scale_branchless(scale)[:, None]
    dst = index_q_fp8_ptr + token * 4096 + heads[:, None] * 128 + col[None, :]
    tl.store(dst, _encode_e4m3fn(left_rot * inv_scale))
    tl.store(dst + 32, _encode_e4m3fn(right_rot * inv_scale))
    tl.store(dst + 64, _encode_e4m3fn(tail0 * inv_scale))
    tl.store(dst + 96, _encode_e4m3fn(tail1 * inv_scale))
    weight = tl.load(index_weights_ptr + token * 32 + heads).to(tl.float32)
    weight *= scale
    weight *= index_weights_softmax_scale
    weight *= index_weights_head_scale
    tl.store(index_weights_out_ptr + token * 32 + heads, weight)


@triton.jit
def _fused_q_packed_strided_kernel(
    pos_ptr,
    q_pe_ptr,
    q_pe_stride0,
    q_pe_stride1,
    q_pe_cos_sin_ptr,
    q_pe_cos_sin_stride,
    index_q_ptr,
    index_q_stride0,
    index_q_stride1,
    index_q_cos_sin_ptr,
    index_q_cos_sin_stride,
    ql_nope_ptr,
    ql_nope_stride0,
    ql_nope_stride1,
    q_scale_ptr,
    index_weights_ptr,
    index_weights_stride,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_q_fp8_ptr,
    index_weights_out_ptr,
    mqa_q_fp8_ptr,
    NUM_Q_HEADS: tl.constexpr,
    MQA_HEADS: tl.constexpr,
    IDX_HEADS: tl.constexpr,
):
    """Stride-aware packed kernel for non-contiguous BF16 -> FP8 views."""
    tl.static_assert(
        NUM_Q_HEADS % MQA_HEADS == 0 and 32 % IDX_HEADS == 0 and IDX_HEADS >= 2
    )
    mqa_groups: tl.constexpr = NUM_Q_HEADS // MQA_HEADS
    mqa_stride0: tl.constexpr = NUM_Q_HEADS * 576

    token = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)

    if task < mqa_groups:
        first_head = task * MQA_HEADS
        inv_scale = 1.0 / tl.load(q_scale_ptr)
        cols = tl.arange(0, 512)
        for local_head in range(MQA_HEADS):
            head = first_head + local_head
            vals = tl.load(
                ql_nope_ptr + token * ql_nope_stride0 + head * ql_nope_stride1 + cols
            ).to(tl.float32)
            tl.store(
                mqa_q_fp8_ptr + token * mqa_stride0 + head * 576 + cols,
                _encode_e4m3fn(vals * inv_scale),
            )

        pos = tl.load(pos_ptr + token)
        rope_elems: tl.constexpr = MQA_HEADS * 32
        idx = tl.arange(0, rope_elems)
        h_off = idx // 32
        p_off = idx % 32
        cos = tl.load(q_pe_cos_sin_ptr + pos * q_pe_cos_sin_stride + p_off).to(
            tl.float32
        )
        sin = tl.load(q_pe_cos_sin_ptr + pos * q_pe_cos_sin_stride + 32 + p_off).to(
            tl.float32
        )
        g_head = first_head + h_off
        pe_src = q_pe_ptr + token * q_pe_stride0 + g_head * q_pe_stride1
        left = tl.load(pe_src + 2 * p_off).to(tl.float32)
        right = tl.load(pe_src + 2 * p_off + 1).to(tl.float32)
        even = (left * cos - right * sin) * inv_scale
        odd = (right * cos + left * sin) * inv_scale
        e_u8 = _encode_e4m3fn(even).to(tl.uint8, bitcast=True)
        o_u8 = _encode_e4m3fn(odd).to(tl.uint8, bitcast=True)
        packed16 = e_u8.to(tl.uint16) | (o_u8.to(tl.uint16) << 8)
        dest16 = (mqa_q_fp8_ptr + token * mqa_stride0 + g_head * 576 + 512).to(
            tl.pointer_type(tl.uint16)
        )
        tl.store(dest16 + p_off, packed16)
        return

    first_index = (task - mqa_groups) * IDX_HEADS
    pos = tl.load(pos_ptr + token)
    cos, sin = _get_cos_sin(index_q_cos_sin_ptr, index_q_cos_sin_stride, pos, 32)
    col = tl.arange(0, 32)
    heads = first_index + tl.arange(0, IDX_HEADS)
    src = (
        index_q_ptr
        + token * index_q_stride0
        + heads[:, None] * index_q_stride1
        + col[None, :]
    )
    left = tl.load(src).to(tl.float32)
    right = tl.load(src + 32).to(tl.float32)
    tail0 = tl.load(src + 64).to(tl.float32)
    tail1 = tl.load(src + 96).to(tl.float32)
    left_rot = left * cos[None, :] - right * sin[None, :]
    right_rot = right * cos[None, :] + left * sin[None, :]
    local_max = tl.maximum(
        tl.maximum(tl.abs(left_rot), tl.abs(right_rot)),
        tl.maximum(tl.abs(tail0), tl.abs(tail1)),
    )
    amax = tl.max(local_max, axis=1)
    scale = _amax_direct_scale_branchless(amax, 0x00600000)
    inv_scale = _ue8m0_inv_scale_branchless(scale)[:, None]
    dst = index_q_fp8_ptr + token * 4096 + heads[:, None] * 128 + col[None, :]
    tl.store(dst, _encode_e4m3fn(left_rot * inv_scale))
    tl.store(dst + 32, _encode_e4m3fn(right_rot * inv_scale))
    tl.store(dst + 64, _encode_e4m3fn(tail0 * inv_scale))
    tl.store(dst + 96, _encode_e4m3fn(tail1 * inv_scale))
    weight = tl.load(index_weights_ptr + token * index_weights_stride + heads).to(
        tl.float32
    )
    weight *= scale
    weight *= index_weights_softmax_scale
    weight *= index_weights_head_scale
    tl.store(index_weights_out_ptr + token * 32 + heads, weight)


@triton.jit
def _fused_q_fallback_kernel(
    pos_ptr,
    q_pe_ptr,
    q_pe_stride0,
    q_pe_stride1,
    NUM_Q_HEADS: tl.constexpr,
    q_pe_cos_sin_ptr,
    q_pe_cos_sin_stride,
    Q_PE_HALF_ROT_DIM: tl.constexpr,
    index_q_ptr,
    index_q_stride0,
    index_q_stride1,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    index_q_cos_sin_ptr,
    index_q_cos_sin_stride,
    INDEX_Q_HALF_ROT_DIM: tl.constexpr,
    index_q_fp8_ptr,
    index_q_fp8_stride0,
    index_q_fp8_stride1,
    INDEX_Q_HEAD_DIM: tl.constexpr,
    ql_nope_ptr,
    ql_nope_stride0,
    ql_nope_stride1,
    mqa_q_fp8_ptr,
    mqa_q_fp8_stride0,
    mqa_q_fp8_stride1,
    q_scale_ptr,
    QL_NOPE_DIM: tl.constexpr,
    QL_NOPE_BLOCK: tl.constexpr,
    q_pe_out_ptr,
    q_pe_out_stride0,
    q_pe_out_stride1,
    index_weights_ptr,
    index_weights_stride,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_weights_out_ptr,
    index_weights_out_stride,
    HAS_INDEXER: tl.constexpr,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    QUANTIZE_MQA: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    """General fallback kernel for arbitrary dims, modes, or non-gfx936 GPUs."""
    tok_idx = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    head_idx = tl.program_id(2)
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv

    if pid == 2:
        if not QUANTIZE_MQA:
            return
        first_head = head_idx * 2
        if first_head >= NUM_Q_HEADS:
            return
        scale = tl.load(q_scale_ptr)
        for local_head in range(2):
            q_head_idx = first_head + local_head
            if q_head_idx < NUM_Q_HEADS:
                ql_nope_off = tl.arange(0, QL_NOPE_BLOCK)
                ql_nope_mask = ql_nope_off < QL_NOPE_DIM
                ql_nope = tl.load(
                    ql_nope_ptr
                    + tok_idx * ql_nope_stride0
                    + q_head_idx * ql_nope_stride1
                    + ql_nope_off,
                    mask=ql_nope_mask,
                ).to(tl.float32)
                tl.store(
                    mqa_q_fp8_ptr
                    + tok_idx * mqa_q_fp8_stride0
                    + q_head_idx * mqa_q_fp8_stride1
                    + ql_nope_off,
                    (ql_nope / scale).to(fp8_dtype),
                    mask=ql_nope_mask,
                )
        return

    if pid == 0:
        first_head = head_idx * 2
        if first_head >= NUM_Q_HEADS:
            return
        pos = tl.load(pos_ptr + tok_idx)
        cos, sin = _get_cos_sin(
            q_pe_cos_sin_ptr, q_pe_cos_sin_stride, pos, Q_PE_HALF_ROT_DIM
        )
        scale = tl.load(q_scale_ptr)
        for local_head in range(2):
            q_head_idx = first_head + local_head
            if q_head_idx < NUM_Q_HEADS:
                rot_off = tl.arange(0, Q_PE_HALF_ROT_DIM)
                src = q_pe_ptr + tok_idx * q_pe_stride0 + q_head_idx * q_pe_stride1
                x1 = tl.load(src + rot_off * 2).to(tl.float32)
                x2 = tl.load(src + rot_off * 2 + 1).to(tl.float32)
                r1 = x1 * cos - x2 * sin
                r2 = x2 * cos + x1 * sin
                if QUANTIZE_MQA:
                    dst = (
                        mqa_q_fp8_ptr
                        + tok_idx * mqa_q_fp8_stride0
                        + q_head_idx * mqa_q_fp8_stride1
                        + QL_NOPE_DIM
                    )
                    tl.store(dst + rot_off * 2, (r1 / scale).to(fp8_dtype))
                    tl.store(dst + rot_off * 2 + 1, (r2 / scale).to(fp8_dtype))
                else:
                    out_ty = q_pe_out_ptr.dtype.element_ty
                    q_pe_dst = (
                        q_pe_out_ptr
                        + tok_idx * q_pe_out_stride0
                        + q_head_idx * q_pe_out_stride1
                    )
                    tl.store(q_pe_dst + rot_off * 2, r1.to(out_ty))
                    tl.store(q_pe_dst + rot_off * 2 + 1, r2.to(out_ty))
        return

    if not HAS_INDEXER or head_idx >= NUM_INDEX_Q_HEADS:
        return
    pos = tl.load(pos_ptr + tok_idx)
    index_q_block = tl.arange(0, INDEX_Q_HEAD_DIM)
    iq_base = index_q_ptr + tok_idx * index_q_stride0 + head_idx * index_q_stride1
    index_q = tl.load(iq_base + index_q_block).to(tl.float32)
    in_rope = index_q_block < 2 * INDEX_Q_HALF_ROT_DIM
    if INDEX_ROPE_INTERLEAVE:
        cos_idx = index_q_block // 2
        partner_offs = tl.where(in_rope, index_q_block ^ 1, index_q_block)
        sign = tl.where(index_q_block % 2 == 0, -1.0, 1.0)
    else:
        cos_idx = index_q_block % INDEX_Q_HALF_ROT_DIM
        partner_offs = tl.where(
            in_rope, index_q_block ^ INDEX_Q_HALF_ROT_DIM, index_q_block
        )
        sign = tl.where(index_q_block < INDEX_Q_HALF_ROT_DIM, -1.0, 1.0)
    cos_full = tl.load(
        index_q_cos_sin_ptr + pos * index_q_cos_sin_stride + cos_idx,
        mask=in_rope,
        other=1.0,
    ).to(tl.float32)
    sin_full = tl.load(
        index_q_cos_sin_ptr
        + pos * index_q_cos_sin_stride
        + INDEX_Q_HALF_ROT_DIM
        + cos_idx,
        mask=in_rope,
        other=0.0,
    ).to(tl.float32)
    partner = tl.load(iq_base + partner_offs).to(tl.float32)
    roped = index_q * cos_full + sign * partner * sin_full
    index_q = tl.where(in_rope, roped, index_q)
    index_q_fp8, index_q_scale = _fp8_ue8m0_quantize(index_q, FP8_MAX, USE_FNUZ)
    tl.store(
        index_q_fp8_ptr
        + tok_idx * index_q_fp8_stride0
        + head_idx * index_q_fp8_stride1
        + index_q_block,
        index_q_fp8,
    )
    index_weights = tl.load(
        index_weights_ptr + tok_idx * index_weights_stride + head_idx
    ).to(tl.float32)
    index_weights *= index_q_scale
    index_weights *= index_weights_softmax_scale
    index_weights *= index_weights_head_scale
    tl.store(
        index_weights_out_ptr + tok_idx * index_weights_out_stride + head_idx,
        index_weights,
    )


def fused_q(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    q_pe_cos_sin_cache: torch.Tensor,
    index_q: torch.Tensor | None,
    index_q_cos_sin_cache: torch.Tensor | None,
    ql_nope: torch.Tensor,
    q_scale: torch.Tensor,
    # Index weights
    index_weights: torch.Tensor | None,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
    has_indexer: bool = True,
    index_rope_interleave: bool = False,
    quantize_mqa: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse the MQA-query and indexer-query RoPE/quantization.

    Returns ``(index_q_fp8, index_weights_out, mqa_q)``. When ``quantize_mqa``
    is True (FlashInfer sparse, fp8 query) ``mqa_q`` is a single fp8 tensor
    packing ``[ql_nope; q_pe]``. When False (FlashMLA sparse, bf16 query) it is
    the RoPE'd ``q_pe`` in bf16; the caller pairs it with ``ql_nope`` as the
    ``(ql_nope, q_pe)`` tuple the backend expects.
    """
    if not q_pe.is_cuda:
        raise NotImplementedError("fused_q requires a Hygon GPU")

    device = q_pe.device
    dev_idx = device.index or 0
    pe_shape = q_pe.shape
    num_tokens = pe_shape[0]

    # Fast path for standard DeepSeek-V3.2 BF16 -> FP8 workload on gfx936.
    if (
        has_indexer
        and quantize_mqa
        and not index_rope_interleave
        and num_tokens > 0
        and len(pe_shape) == 3
        and pe_shape[2] == 64
        and index_q is not None
        and index_q_cos_sin_cache is not None
        and index_weights is not None
        and q_pe.dtype == torch.bfloat16
        and not _USE_FNUZ
        and _is_hygon_gfx936(dev_idx)
    ):
        num_q_heads = pe_shape[1]
        if (
            ql_nope.shape == (num_tokens, num_q_heads, 512)
            and index_q.shape == (num_tokens, 32, 128)
            and positions.shape == (num_tokens,)
            and index_weights.shape == (num_tokens, 32)
            and q_pe_cos_sin_cache.ndim == 2
            and index_q_cos_sin_cache.ndim == 2
            and q_pe_cos_sin_cache.shape[1] == 64
            and index_q_cos_sin_cache.shape[1] == 64
            and ql_nope.dtype == torch.bfloat16
            and index_q.dtype == torch.bfloat16
            and q_pe_cos_sin_cache.dtype == torch.bfloat16
            and index_q_cos_sin_cache.dtype == torch.bfloat16
            and positions.dtype == torch.int64
            and q_scale.dtype == torch.float32
            and index_weights.dtype == torch.float32
            and q_scale.numel() == 1
        ):
            # Contiguous 13-arg fast path (zero runtime strides).
            if (
                q_pe.is_contiguous()
                and ql_nope.is_contiguous()
                and index_q.is_contiguous()
                and q_pe_cos_sin_cache.is_contiguous()
                and index_q_cos_sin_cache.is_contiguous()
                and index_weights.is_contiguous()
                and positions.is_contiguous()
            ):
                index_q_fp8 = torch.empty(
                    (num_tokens, 32, 128), dtype=_FP8_DTYPE, device=device
                )
                index_weights_out = torch.empty(
                    (num_tokens, 32), dtype=torch.float32, device=device
                )
                mqa_q_fp8 = torch.empty(
                    (num_tokens, num_q_heads, 576), dtype=_FP8_DTYPE, device=device
                )
                kind, mqa_heads, idx_heads, num_warps = _select_hygon_route(
                    num_tokens, num_q_heads
                )
                if kind == "packed" and num_q_heads % mqa_heads == 0:
                    tasks = num_q_heads // mqa_heads + 32 // idx_heads
                    _fused_q_packed_contig_kernel[(num_tokens, tasks)](
                        positions,
                        q_pe,
                        q_pe_cos_sin_cache,
                        index_q,
                        index_q_cos_sin_cache,
                        ql_nope,
                        q_scale,
                        index_weights,
                        index_weights_softmax_scale,
                        index_weights_head_scale,
                        index_q_fp8,
                        index_weights_out,
                        mqa_q_fp8,
                        NUM_Q_HEADS=num_q_heads,
                        MQA_HEADS=mqa_heads,
                        IDX_HEADS=idx_heads,
                        num_warps=num_warps,
                    )
                    return index_q_fp8, index_weights_out, mqa_q_fp8

                grid_heads = 32 if num_q_heads <= 64 else (num_q_heads + 1) // 2
                _fused_q_compact_3d_contig_kernel[(num_tokens, 3, grid_heads)](
                    positions,
                    q_pe,
                    q_pe_cos_sin_cache,
                    index_q,
                    index_q_cos_sin_cache,
                    ql_nope,
                    q_scale,
                    index_weights,
                    index_weights_softmax_scale,
                    index_weights_head_scale,
                    index_q_fp8,
                    index_weights_out,
                    mqa_q_fp8,
                    NUM_Q_HEADS=num_q_heads,
                    num_warps=1,
                )
                return index_q_fp8, index_weights_out, mqa_q_fp8

            # Strided BF16 -> FP8 fast path (e.g. split QKV / transposed ql_nope).
            pe_s0, pe_s1, pe_s2 = q_pe.stride()
            nope_s0, nope_s1, nope_s2 = ql_nope.stride()
            iq_s0, iq_s1, iq_s2 = index_q.stride()
            pe_cs_s0, pe_cs_s1 = q_pe_cos_sin_cache.stride()
            iq_cs_s0, iq_cs_s1 = index_q_cos_sin_cache.stride()
            iw_s0, iw_s1 = index_weights.stride()
            if (
                pe_s2 == 1
                and nope_s2 == 1
                and iq_s2 == 1
                and pe_cs_s1 == 1
                and iq_cs_s1 == 1
                and iw_s1 == 1
                and positions.stride(0) == 1
                and num_q_heads % 2 == 0
            ):
                index_q_fp8 = torch.empty(
                    (num_tokens, 32, 128), dtype=_FP8_DTYPE, device=device
                )
                index_weights_out = torch.empty(
                    (num_tokens, 32), dtype=torch.float32, device=device
                )
                mqa_q_fp8 = torch.empty(
                    (num_tokens, num_q_heads, 576), dtype=_FP8_DTYPE, device=device
                )
                kind, mqa_heads, idx_heads, num_warps = _select_hygon_route(
                    num_tokens, num_q_heads
                )
                if kind != "packed" or num_q_heads % mqa_heads != 0:
                    mqa_heads, idx_heads, num_warps = 2, 4, 1
                tasks = num_q_heads // mqa_heads + 32 // idx_heads
                _fused_q_packed_strided_kernel[(num_tokens, tasks)](
                    positions,
                    q_pe,
                    pe_s0,
                    pe_s1,
                    q_pe_cos_sin_cache,
                    pe_cs_s0,
                    index_q,
                    iq_s0,
                    iq_s1,
                    index_q_cos_sin_cache,
                    iq_cs_s0,
                    ql_nope,
                    nope_s0,
                    nope_s1,
                    q_scale,
                    index_weights,
                    iw_s0,
                    index_weights_softmax_scale,
                    index_weights_head_scale,
                    index_q_fp8,
                    index_weights_out,
                    mqa_q_fp8,
                    NUM_Q_HEADS=num_q_heads,
                    MQA_HEADS=mqa_heads,
                    IDX_HEADS=idx_heads,
                    num_warps=num_warps,
                )
                return index_q_fp8, index_weights_out, mqa_q_fp8

    assert positions.ndim == 1
    assert positions.dtype == torch.int64
    assert q_pe.ndim == 3
    assert q_pe_cos_sin_cache.ndim == 2
    assert ql_nope.ndim == 3
    assert ql_nope.shape[:2] == q_pe.shape[:2]
    assert q_scale.dtype == torch.float32 and q_scale.numel() == 1

    num_tokens = positions.shape[0]
    num_q_heads = q_pe.shape[1]
    mqa_grid_heads = (num_q_heads + 1) // 2
    if not has_indexer:
        index_q_fp8 = torch.empty((1, 1, 1), dtype=_FP8_DTYPE, device=device)
        index_weights_out = torch.empty((1, 1), dtype=torch.float32, device=device)
        index_q_arg = q_pe
        index_q_cos_sin_arg = q_pe_cos_sin_cache
        index_weights_arg = q_scale
        num_index_q_heads = 1
        index_q_head_dim = 1
        iq_s0, iq_s1 = 0, 0
        iw_s0 = 0
    else:
        assert index_q is not None and index_q.ndim == 3
        assert index_q_cos_sin_cache is not None
        assert index_weights is not None
        index_q_arg = index_q
        index_q_cos_sin_arg = index_q_cos_sin_cache
        index_weights_arg = index_weights
        num_index_q_heads = index_q.shape[1]
        index_q_head_dim = index_q.shape[2]
        iq_s0, iq_s1 = index_q.stride(0), index_q.stride(1)
        iw_s0 = index_weights.stride(0)
        index_q_fp8 = torch.empty(index_q.shape, dtype=_FP8_DTYPE, device=device)
        index_weights_out = torch.empty(
            index_weights.shape, dtype=torch.float32, device=device
        )

    if quantize_mqa:
        mqa_q_fp8 = torch.empty(
            (q_pe.shape[0], q_pe.shape[1], ql_nope.shape[2] + q_pe.shape[2]),
            dtype=_FP8_DTYPE,
            device=device,
        )
        q_pe_out = mqa_q_fp8
        mqa_q = mqa_q_fp8
    else:
        q_pe_out = torch.empty(q_pe.shape, dtype=q_pe.dtype, device=device)
        mqa_q_fp8 = q_pe_out
        mqa_q = q_pe_out

    if num_tokens == 0:
        return index_q_fp8, index_weights_out, mqa_q

    grid_heads = max(mqa_grid_heads, num_index_q_heads)
    _fused_q_fallback_kernel[(num_tokens, 3, grid_heads)](
        positions,
        q_pe,
        q_pe.stride(0),
        q_pe.stride(1),
        num_q_heads,
        q_pe_cos_sin_cache,
        q_pe_cos_sin_cache.stride(0),
        q_pe_cos_sin_cache.shape[-1] // 2,
        index_q_arg,
        iq_s0,
        iq_s1,
        num_index_q_heads,
        index_q_cos_sin_arg,
        index_q_cos_sin_arg.stride(0),
        index_q_cos_sin_arg.shape[-1] // 2,
        index_q_fp8,
        index_q_fp8.stride(0),
        index_q_fp8.stride(1),
        index_q_head_dim,
        ql_nope,
        ql_nope.stride(0),
        ql_nope.stride(1),
        mqa_q_fp8,
        mqa_q_fp8.stride(0),
        mqa_q_fp8.stride(1),
        q_scale,
        ql_nope.shape[2],
        triton.next_power_of_2(ql_nope.shape[2]),
        q_pe_out,
        q_pe_out.stride(0),
        q_pe_out.stride(1),
        index_weights_arg,
        iw_s0,
        index_weights_softmax_scale,
        index_weights_head_scale,
        index_weights_out,
        index_weights_out.stride(0),
        HAS_INDEXER=has_indexer,
        INDEX_ROPE_INTERLEAVE=index_rope_interleave,
        QUANTIZE_MQA=quantize_mqa,
        FP8_MAX=_FP8_MAX,
        USE_FNUZ=_USE_FNUZ,
        num_warps=1,
    )
    return index_q_fp8, index_weights_out, mqa_q
