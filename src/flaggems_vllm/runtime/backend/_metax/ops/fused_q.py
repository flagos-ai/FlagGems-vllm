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

"""MetaX fused_q matching the public vLLM contract (validated on C550).

Every call allocates fresh, independent output tensors with no output slot
caching or module-level tensor caches. On MetaX GPUs (MACA, warp_size=64):
- Contiguous FP16/BF16/FP32 -> FP8 inputs use 13-argument kernels with constant
  strides, void-store exact power-of-two/general ``q_scale`` scaling (0 B shared
  memory on the MQA path), uint16-packed MQA RoPE stores, and branchless
  IEEE-754 UE8M0 quantization:
  - ``N == 1`` or ``(N <= 6, H <= 16)``: flat 1-head/CTA kernel (0 B smem).
  - ``2 <= N <= 6, H > 16``: packed ``(MQA=1, IDX=1)`` kernel (0 B smem).
  - ``7 <= N <= 24`` (even ``H``): packed ``(MQA=2, IDX=2)`` kernel (8 B smem).
  - ``N >= 25`` (``H % 4 == 0``): packed ``(MQA=4, IDX=4|8)`` kernel, switching
    to an equal-CTA ``BLOCK=16`` token-stripe schedule on large ``N`` to avoid
    L2/DRAM bank conflicts.
- Non-contiguous last-dim-contiguous views (e.g. padded ``q_pe`` or transposed
  ``ql_nope``) use matching stride-aware kernels sharing the same device helpers.
- Optional modes (``has_indexer=False``, ``quantize_mqa=False``, interleaved
  RoPE, arbitrary dims, or zero tokens) use the general fallback kernel.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


_FP8_DTYPE = torch.float8_e4m3fn
_USE_FNUZ = False
_FP8_MAX = 448.0
_AMAX_MANTISSA_CUTOFF = 0x00600000
_AMAX_GUARD_ULPS = 2

_ROUTE_FALLBACK = 0
_ROUTE_FLAT_1H = 1
_ROUTE_PACKED = 2

_FAST_DTYPES = frozenset((torch.bfloat16, torch.float16, torch.float32))


def _select_metax_route(
    num_tokens: int,
    num_q_heads: int,
    dtype: torch.dtype,
    *,
    guarded: bool = False,
) -> tuple[int, int, int, int, bool]:
    """Select the MetaX kernel route.

    Returns ``(route_kind, mqa_heads, idx_heads, block_tokens, use_guarded)``.
    """
    if num_tokens <= 1 or (num_tokens <= 6 and num_q_heads <= 16):
        return (_ROUTE_FLAT_1H, 1, 1, 1, guarded)
    if num_tokens <= 6:
        return (_ROUTE_PACKED, 1, 1, 1, guarded)
    if num_tokens <= 24:
        if num_q_heads % 2 == 0:
            return (_ROUTE_PACKED, 2, 2, 1, guarded)
        return (_ROUTE_FALLBACK, 1, 1, 1, True)
    if num_q_heads % 4 != 0:
        return (_ROUTE_FALLBACK, 1, 1, 1, True)
    if num_tokens < 96:
        return (_ROUTE_PACKED, 4, 8, 1, guarded)
    if dtype == torch.float32:
        if num_tokens >= 1024 and num_tokens % 16 == 0:
            return (_ROUTE_PACKED, 4, 8, 16, True)
        return (_ROUTE_PACKED, 4, 4, 1, guarded)
    if num_tokens > 1024 and num_tokens % 16 == 0:
        return (_ROUTE_PACKED, 4, 8, 16, guarded)
    return (_ROUTE_PACKED, 4, 8, 1, guarded)


def _compute_metax_grid(
    route_kind: int,
    num_tokens: int,
    num_q_heads: int,
    mqa_heads: int,
    idx_heads: int,
    block: int,
) -> tuple[int, ...]:
    if route_kind == _ROUTE_FLAT_1H:
        return (num_tokens, 2 * num_q_heads + 32)
    tasks = num_q_heads // mqa_heads + 32 // idx_heads
    if block > 1:
        return (tasks * block, num_tokens // block)
    return (num_tokens, tasks)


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
    """Encode FP32 to FP8 E4M3FN matching MACA hardware conversion semantics."""
    bits = values.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    sign = (bits >> 24) & 0x80
    rounded = magnitude + 0x7FFFF + ((magnitude >> 20) & 1)
    normal = tl.minimum((rounded >> 20) - 960, 126)
    biased = magnitude.to(tl.float32, bitcast=True) + 16384.0
    subnormal = biased.to(tl.uint32, bitcast=True) - 0x46800000
    code = tl.where(magnitude < 0x3C800000, subnormal, normal)
    code = tl.where(magnitude >= 0x7FC00000, 127, code)
    return (sign | code).to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _negate_bits(value):
    return (value.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)


@triton.jit
def _clear_exact_negative_zero(value):
    bits = value.to(tl.uint32, bitcast=True)
    return tl.where(bits == 0x80000000, 0, bits).to(tl.float32, bitcast=True)


@triton.jit
def _is_pow2_scale_bits(bits):
    # True iff scale is a positive normal power-of-two whose reciprocal is normal.
    return ((bits & 0x807FFFFF) == 0) & (bits >= 0x2F800000) & (bits <= 0x4F800000)


@triton.jit
def _index_scale_from_amax(amax, FP8_MAX: tl.constexpr):
    scale = tl.div_rn(tl.maximum(amax, 1e-4), FP8_MAX)
    return tl.math.exp2(tl.math.ceil(tl.math.log2(scale)))


@triton.jit
def _amax_direct_scale(
    amax,
    IS_SCALAR: tl.constexpr,
    GUARDED: tl.constexpr,
    GUARD_ULPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    # 448 = 1.75 * 2^8; bit-exact ue8m0 scale for all finite/Inf/NaN amax.
    clamped = tl.maximum(amax, 1e-4)
    bits = clamped.to(tl.uint32, bitcast=True)
    exponent = bits & 0x7F800000
    mantissa = bits & 0x007FFFFF
    round_up = (mantissa > CUTOFF).to(tl.uint32) << 23
    direct = (exponent - 0x04000000 + round_up).to(tl.float32, bitcast=True)
    if GUARDED:
        normal = (bits >= 0x04800000) & (bits < 0x7F800000)
        near = (mantissa >= CUTOFF - GUARD_ULPS) & (mantissa <= CUTOFF + GUARD_ULPS)
        need_guard = (~normal) | near
        if IS_SCALAR:
            if need_guard:
                direct = _index_scale_from_amax(amax, 448.0)
        else:
            if tl.max(need_guard.to(tl.int32)) != 0:
                fallback = _index_scale_from_amax(amax, 448.0)
                direct = tl.where(need_guard, fallback, direct)
        return direct
    return tl.where(bits < 0x7F800000, direct, clamped)


@triton.jit
def _ue8m0_inv_scale_branchless(scale):
    # Finite 2^k -> 2^-k; +Inf -> +0.0 (preserves +/-0 and Inf*0=NaN); NaN -> NaN.
    bits = scale.to(tl.uint32, bitcast=True)
    inv_normal = (0x7F000000 - bits).to(tl.float32, bitcast=True)
    inv_special = tl.where(bits == 0x7F800000, 0.0, scale)
    return tl.where(bits < 0x7F800000, inv_normal, inv_special)


@triton.jit
def _store_nope_scaled(values, scale, dst, COLS: tl.constexpr):
    # Void scf.if avoids MACA Triton staging tensor results through shared memory.
    bits = scale.to(tl.uint32, bitcast=True)
    if _is_pow2_scale_bits(bits):
        inv = (0x7F000000 - bits).to(tl.float32, bitcast=True)
        negzero = tl.full((COLS,), 0x80000000, tl.uint32).to(tl.float32, bitcast=True)
        tl.store(dst, _encode_e4m3fn(tl.fma(values, inv, negzero)))
    else:
        tl.store(dst, _encode_e4m3fn(values / scale))


@triton.jit
def _store_rope_scaled_packed16(
    left, right, cos, sin, scale, dest16, p_off, N_ELEMS: tl.constexpr
):
    negzero = tl.full((N_ELEMS,), 0x80000000, tl.uint32).to(tl.float32, bitcast=True)
    rs = tl.fma(right, sin, negzero)
    ls = tl.fma(left, sin, negzero)
    even = tl.fma(left, cos, _negate_bits(rs))
    odd = tl.fma(right, cos, ls)
    bits = scale.to(tl.uint32, bitcast=True)
    if _is_pow2_scale_bits(bits):
        inv = (0x7F000000 - bits).to(tl.float32, bitcast=True)
        even_b = _encode_e4m3fn(tl.fma(even, inv, negzero)).to(tl.uint8, bitcast=True)
        odd_b = _encode_e4m3fn(tl.fma(odd, inv, negzero)).to(tl.uint8, bitcast=True)
        packed16 = even_b.to(tl.uint16) | (odd_b.to(tl.uint16) << 8)
        tl.store(dest16 + p_off, packed16)
    else:
        even_b = _encode_e4m3fn(even / scale).to(tl.uint8, bitcast=True)
        odd_b = _encode_e4m3fn(odd / scale).to(tl.uint8, bitcast=True)
        packed16 = even_b.to(tl.uint16) | (odd_b.to(tl.uint16) << 8)
        tl.store(dest16 + p_off, packed16)


@triton.jit
def _write_mqa_packed(
    token,
    first_head,
    positions,
    q_pe,
    pe_n,
    pe_h,
    rope_cache,
    rope_cache_stride,
    source,
    in_n,
    in_h,
    scale_ptr,
    mqa_out,
    out_n,
    MQA_HEADS: tl.constexpr,
):
    # 1D (512,) NoPE + 1D (32 * MQA_HEADS,) uint16-packed RoPE keeps MQA at 0 B smem.
    scale = tl.load(scale_ptr)
    columns = tl.arange(0, 512)
    if MQA_HEADS == 4:
        for pair in tl.range(0, 2, num_stages=1, loop_unroll_factor=1):
            for tile in range(2):
                head = first_head + pair * 2 + tile
                values = tl.load(source + token * in_n + head * in_h + columns).to(
                    tl.float32
                )
                tl.store(
                    mqa_out + token * out_n + head * 576 + columns,
                    _encode_e4m3fn(values / scale),
                )
    else:
        bits = scale.to(tl.uint32, bitcast=True)
        if _is_pow2_scale_bits(bits):
            inv = (0x7F000000 - bits).to(tl.float32, bitcast=True)
            negzero = tl.full((512,), 0x80000000, tl.uint32).to(
                tl.float32, bitcast=True
            )
            for tile in tl.static_range(MQA_HEADS):
                head = first_head + tile
                values = tl.load(source + token * in_n + head * in_h + columns).to(
                    tl.float32
                )
                tl.store(
                    mqa_out + token * out_n + head * 576 + columns,
                    _encode_e4m3fn(tl.fma(values, inv, negzero)),
                )
        else:
            for tile in tl.static_range(MQA_HEADS):
                head = first_head + tile
                values = tl.load(source + token * in_n + head * in_h + columns).to(
                    tl.float32
                )
                tl.store(
                    mqa_out + token * out_n + head * 576 + columns,
                    _encode_e4m3fn(values / scale),
                )

    pos = tl.load(positions + token)
    n_elems: tl.constexpr = MQA_HEADS * 32
    idx = tl.arange(0, n_elems)
    h_off = idx // 32
    p_off = idx % 32
    cos = tl.load(rope_cache + pos * rope_cache_stride + p_off).to(tl.float32)
    sin = tl.load(rope_cache + pos * rope_cache_stride + 32 + p_off).to(tl.float32)
    g_head = first_head + h_off
    pe_src = q_pe + token * pe_n + g_head * pe_h
    left = tl.load(pe_src + 2 * p_off).to(tl.float32)
    right = tl.load(pe_src + 2 * p_off + 1).to(tl.float32)
    dest16 = (mqa_out + token * out_n + g_head * 576 + 512).to(
        tl.pointer_type(tl.uint16)
    )
    _store_rope_scaled_packed16(left, right, cos, sin, scale, dest16, p_off, n_elems)


@triton.jit
def _write_indexer_1head(
    token,
    head,
    positions,
    index_q,
    index_n,
    index_h,
    index_cache,
    index_cache_stride,
    index_weights,
    weight_stride,
    softmax_scale,
    head_scale,
    index_out,
    weights_out,
    GUARDED: tl.constexpr,
    GUARD_ULPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    pos = tl.load(positions + token)
    col = tl.arange(0, 32)
    cos = tl.load(index_cache + pos * index_cache_stride + col).to(tl.float32)
    sin = tl.load(index_cache + pos * index_cache_stride + 32 + col).to(tl.float32)
    src = index_q + token * index_n + head * index_h + col
    left = tl.load(src).to(tl.float32)
    right = tl.load(src + 32).to(tl.float32)
    tail0 = tl.load(src + 64).to(tl.float32)
    tail1 = tl.load(src + 96).to(tl.float32)
    left_rot = _clear_exact_negative_zero(left * cos + (-1.0 * right) * sin)
    right_rot = _clear_exact_negative_zero(right * cos + (1.0 * left) * sin)
    local_max = tl.maximum(
        tl.maximum(tl.abs(left_rot), tl.abs(right_rot)),
        tl.maximum(tl.abs(tail0), tl.abs(tail1)),
    )
    amax = tl.max(local_max, axis=0)
    scale = _amax_direct_scale(amax, True, GUARDED, GUARD_ULPS, CUTOFF)
    inv_scale = _ue8m0_inv_scale_branchless(scale)
    negzero = tl.full((32,), 0x80000000, tl.uint32).to(tl.float32, bitcast=True)
    dst = index_out + token * 4096 + head * 128 + col
    tl.store(dst, _encode_e4m3fn(tl.fma(left_rot, inv_scale, negzero)))
    tl.store(dst + 32, _encode_e4m3fn(tl.fma(right_rot, inv_scale, negzero)))
    tl.store(dst + 64, _encode_e4m3fn(tl.fma(tail0, inv_scale, negzero)))
    tl.store(dst + 96, _encode_e4m3fn(tl.fma(tail1, inv_scale, negzero)))
    weight = tl.load(index_weights + token * weight_stride + head).to(tl.float32)
    weight *= scale
    weight *= softmax_scale
    weight *= head_scale
    tl.store(weights_out + token * 32 + head, weight)


@triton.jit
def _write_indexer_packed(
    token,
    first_head,
    positions,
    index_q,
    index_n,
    index_h,
    index_cache,
    index_cache_stride,
    index_weights,
    weight_stride,
    softmax_scale,
    head_scale,
    index_out,
    weights_out,
    HEAD_TILE: tl.constexpr,
    GUARDED: tl.constexpr,
    GUARD_ULPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    tl.static_assert(HEAD_TILE >= 2)
    pos = tl.load(positions + token)
    cos, sin = _get_cos_sin(index_cache, index_cache_stride, pos, 32)
    col = tl.arange(0, 32)
    heads = first_head + tl.arange(0, HEAD_TILE)
    src = index_q + token * index_n + heads[:, None] * index_h + col[None, :]
    left = tl.load(src).to(tl.float32)
    right = tl.load(src + 32).to(tl.float32)
    tail0 = tl.load(src + 64).to(tl.float32)
    tail1 = tl.load(src + 96).to(tl.float32)
    left_rot = _clear_exact_negative_zero(
        left * cos[None, :] + (-1.0 * right) * sin[None, :]
    )
    right_rot = _clear_exact_negative_zero(
        right * cos[None, :] + (1.0 * left) * sin[None, :]
    )
    local_max = tl.maximum(
        tl.maximum(tl.abs(left_rot), tl.abs(right_rot)),
        tl.maximum(tl.abs(tail0), tl.abs(tail1)),
    )
    amax = tl.max(local_max, axis=1)
    scale = _amax_direct_scale(amax, False, GUARDED, GUARD_ULPS, CUTOFF)
    inv_scale = _ue8m0_inv_scale_branchless(scale)[:, None]
    negzero = tl.full((HEAD_TILE, 32), 0x80000000, tl.uint32).to(
        tl.float32, bitcast=True
    )
    dst = index_out + token * 4096 + heads[:, None] * 128 + col[None, :]
    tl.store(dst, _encode_e4m3fn(tl.fma(left_rot, inv_scale, negzero)))
    tl.store(dst + 32, _encode_e4m3fn(tl.fma(right_rot, inv_scale, negzero)))
    tl.store(dst + 64, _encode_e4m3fn(tl.fma(tail0, inv_scale, negzero)))
    tl.store(dst + 96, _encode_e4m3fn(tl.fma(tail1, inv_scale, negzero)))
    weight = tl.load(index_weights + token * weight_stride + heads).to(tl.float32)
    weight *= scale
    weight *= softmax_scale
    weight *= head_scale
    tl.store(weights_out + token * 32 + heads, weight)


@triton.jit
def _flat_1h_body(
    token,
    task,
    positions,
    q_pe,
    pe_n,
    pe_h,
    rope_cache,
    rope_cache_stride,
    index_q,
    index_n,
    index_h,
    index_cache,
    index_cache_stride,
    source,
    in_n,
    in_h,
    scale_ptr,
    index_weights,
    weight_stride,
    softmax_scale,
    head_scale,
    index_out,
    weights_out,
    mqa_out,
    HEADS: tl.constexpr,
    GUARDED: tl.constexpr,
    GUARD_ULPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    out_n: tl.constexpr = HEADS * 576
    if task < HEADS:
        scale = tl.load(scale_ptr)
        cols = tl.arange(0, 512)
        values = tl.load(source + token * in_n + task * in_h + cols).to(tl.float32)
        dst = mqa_out + token * out_n + task * 576 + cols
        _store_nope_scaled(values, scale, dst, 512)
        return
    rope_end: tl.constexpr = 2 * HEADS
    if task < rope_end:
        head = task - HEADS
        scale = tl.load(scale_ptr)
        pos = tl.load(positions + token)
        p_off = tl.arange(0, 32)
        cos = tl.load(rope_cache + pos * rope_cache_stride + p_off).to(tl.float32)
        sin = tl.load(rope_cache + pos * rope_cache_stride + 32 + p_off).to(tl.float32)
        pe_src = q_pe + token * pe_n + head * pe_h
        left = tl.load(pe_src + 2 * p_off).to(tl.float32)
        right = tl.load(pe_src + 2 * p_off + 1).to(tl.float32)
        dest16 = (mqa_out + token * out_n + head * 576 + 512).to(
            tl.pointer_type(tl.uint16)
        )
        _store_rope_scaled_packed16(left, right, cos, sin, scale, dest16, p_off, 32)
        return
    _write_indexer_1head(
        token,
        task - rope_end,
        positions,
        index_q,
        index_n,
        index_h,
        index_cache,
        index_cache_stride,
        index_weights,
        weight_stride,
        softmax_scale,
        head_scale,
        index_out,
        weights_out,
        GUARDED,
        GUARD_ULPS,
        CUTOFF,
    )


@triton.jit
def _packed_body(
    positions,
    q_pe,
    pe_n,
    pe_h,
    rope_cache,
    rope_cache_stride,
    index_q,
    index_n,
    index_h,
    index_cache,
    index_cache_stride,
    source,
    in_n,
    in_h,
    scale_ptr,
    index_weights,
    weight_stride,
    softmax_scale,
    head_scale,
    index_out,
    weights_out,
    mqa_out,
    HEADS: tl.constexpr,
    MQA_HEADS: tl.constexpr,
    IDX_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    GUARDED: tl.constexpr,
    GUARD_ULPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    tl.static_assert(
        HEADS % MQA_HEADS == 0
        and 32 % IDX_HEADS == 0
        and (MQA_HEADS == 1 or MQA_HEADS == 2 or MQA_HEADS == 4)
    )
    mqa_groups: tl.constexpr = HEADS // MQA_HEADS
    out_n: tl.constexpr = HEADS * 576
    if BLOCK == 1:
        token = tl.program_id(0).to(tl.int64)
        task = tl.program_id(1)
    else:
        slot = tl.program_id(0)
        token = (tl.program_id(1) * BLOCK + slot % BLOCK).to(tl.int64)
        task = slot // BLOCK
    if task < mqa_groups:
        _write_mqa_packed(
            token,
            task * MQA_HEADS,
            positions,
            q_pe,
            pe_n,
            pe_h,
            rope_cache,
            rope_cache_stride,
            source,
            in_n,
            in_h,
            scale_ptr,
            mqa_out,
            out_n,
            MQA_HEADS,
        )
        return
    first_index = (task - mqa_groups) * IDX_HEADS
    if IDX_HEADS == 1:
        _write_indexer_1head(
            token,
            first_index,
            positions,
            index_q,
            index_n,
            index_h,
            index_cache,
            index_cache_stride,
            index_weights,
            weight_stride,
            softmax_scale,
            head_scale,
            index_out,
            weights_out,
            GUARDED,
            GUARD_ULPS,
            CUTOFF,
        )
    else:
        _write_indexer_packed(
            token,
            first_index,
            positions,
            index_q,
            index_n,
            index_h,
            index_cache,
            index_cache_stride,
            index_weights,
            weight_stride,
            softmax_scale,
            head_scale,
            index_out,
            weights_out,
            IDX_HEADS,
            GUARDED,
            GUARD_ULPS,
            CUTOFF,
        )


@triton.jit
def _small_flat_1h_contig_kernel(
    positions,
    q_pe,
    rope_cache,
    index_q,
    index_cache,
    source,
    scale_ptr,
    index_weights,
    softmax_scale,
    head_scale,
    index_out,
    weights_out,
    mqa_out,
    HEADS: tl.constexpr,
    GUARDED: tl.constexpr,
    GUARD_ULPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    """13-argument contiguous 0 B smem flat 1-head/CTA kernel for small N."""
    pe_n: tl.constexpr = HEADS * 64
    in_n: tl.constexpr = HEADS * 512
    _flat_1h_body(
        tl.program_id(0).to(tl.int64),
        tl.program_id(1),
        positions,
        q_pe,
        pe_n,
        64,
        rope_cache,
        64,
        index_q,
        4096,
        128,
        index_cache,
        64,
        source,
        in_n,
        512,
        scale_ptr,
        index_weights,
        32,
        softmax_scale,
        head_scale,
        index_out,
        weights_out,
        mqa_out,
        HEADS,
        GUARDED,
        GUARD_ULPS,
        CUTOFF,
    )


@triton.jit
def _small_flat_1h_strided_kernel(
    positions,
    q_pe,
    pe_n,
    pe_h,
    rope_cache,
    rope_cache_stride,
    index_q,
    index_n,
    index_h,
    index_cache,
    index_cache_stride,
    source,
    in_n,
    in_h,
    scale_ptr,
    index_weights,
    weight_stride,
    softmax_scale,
    head_scale,
    index_out,
    weights_out,
    mqa_out,
    HEADS: tl.constexpr,
    GUARDED: tl.constexpr,
    GUARD_ULPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    """Stride-aware 0 B smem flat 1-head/CTA kernel for small N views."""
    _flat_1h_body(
        tl.program_id(0).to(tl.int64),
        tl.program_id(1),
        positions,
        q_pe,
        pe_n,
        pe_h,
        rope_cache,
        rope_cache_stride,
        index_q,
        index_n,
        index_h,
        index_cache,
        index_cache_stride,
        source,
        in_n,
        in_h,
        scale_ptr,
        index_weights,
        weight_stride,
        softmax_scale,
        head_scale,
        index_out,
        weights_out,
        mqa_out,
        HEADS,
        GUARDED,
        GUARD_ULPS,
        CUTOFF,
    )


@triton.jit
def _mqa_idx_packed_contig_kernel(
    positions,
    q_pe,
    rope_cache,
    index_q,
    index_cache,
    source,
    scale_ptr,
    index_weights,
    softmax_scale,
    head_scale,
    index_out,
    weights_out,
    mqa_out,
    HEADS: tl.constexpr,
    MQA_HEADS: tl.constexpr,
    IDX_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    GUARDED: tl.constexpr,
    GUARD_ULPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    """13-argument contiguous packed kernel (MQA_HEADS/CTA + IDX_HEADS/CTA)."""
    pe_n: tl.constexpr = HEADS * 64
    in_n: tl.constexpr = HEADS * 512
    _packed_body(
        positions,
        q_pe,
        pe_n,
        64,
        rope_cache,
        64,
        index_q,
        4096,
        128,
        index_cache,
        64,
        source,
        in_n,
        512,
        scale_ptr,
        index_weights,
        32,
        softmax_scale,
        head_scale,
        index_out,
        weights_out,
        mqa_out,
        HEADS,
        MQA_HEADS,
        IDX_HEADS,
        BLOCK,
        GUARDED,
        GUARD_ULPS,
        CUTOFF,
    )


@triton.jit
def _mqa_idx_packed_strided_kernel(
    positions,
    q_pe,
    pe_n,
    pe_h,
    rope_cache,
    rope_cache_stride,
    index_q,
    index_n,
    index_h,
    index_cache,
    index_cache_stride,
    source,
    in_n,
    in_h,
    scale_ptr,
    index_weights,
    weight_stride,
    softmax_scale,
    head_scale,
    index_out,
    weights_out,
    mqa_out,
    HEADS: tl.constexpr,
    MQA_HEADS: tl.constexpr,
    IDX_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    GUARDED: tl.constexpr,
    GUARD_ULPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    """Stride-aware packed kernel for non-contiguous views."""
    _packed_body(
        positions,
        q_pe,
        pe_n,
        pe_h,
        rope_cache,
        rope_cache_stride,
        index_q,
        index_n,
        index_h,
        index_cache,
        index_cache_stride,
        source,
        in_n,
        in_h,
        scale_ptr,
        index_weights,
        weight_stride,
        softmax_scale,
        head_scale,
        index_out,
        weights_out,
        mqa_out,
        HEADS,
        MQA_HEADS,
        IDX_HEADS,
        BLOCK,
        GUARDED,
        GUARD_ULPS,
        CUTOFF,
    )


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
    USE_NOPE_BIAS: tl.constexpr,
):
    """General fallback kernel for arbitrary dims or optional modes."""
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
                scaled = ql_nope / scale
                if USE_NOPE_BIAS:
                    ql_nope_fp8 = _encode_e4m3fn(scaled)
                else:
                    ql_nope_fp8 = scaled.to(fp8_dtype)
                tl.store(
                    mqa_q_fp8_ptr
                    + tok_idx * mqa_q_fp8_stride0
                    + q_head_idx * mqa_q_fp8_stride1
                    + ql_nope_off,
                    ql_nope_fp8,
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
    logger.debug("GEMS_METAX FUSED_Q")
    if not q_pe.is_cuda:
        raise NotImplementedError("fused_q requires a MetaX GPU")

    device = q_pe.device
    pe_shape = q_pe.shape
    num_tokens = pe_shape[0]

    # Fast path for standard DeepSeek-V3.2 FP16/BF16/FP32 -> FP8 workloads on MetaX.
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
        and not _USE_FNUZ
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
            and ql_nope.dtype in _FAST_DTYPES
            and q_pe.dtype in _FAST_DTYPES
            and index_q.dtype in _FAST_DTYPES
            and q_pe_cos_sin_cache.dtype in _FAST_DTYPES
            and index_q_cos_sin_cache.dtype in _FAST_DTYPES
            and index_weights.dtype in _FAST_DTYPES
            and positions.dtype == torch.int64
            and q_scale.dtype == torch.float32
            and q_scale.numel() == 1
        ):
            route_kind, mqa_heads, idx_heads, block, use_guarded = _select_metax_route(
                num_tokens, num_q_heads, ql_nope.dtype
            )
            if route_kind != _ROUTE_FALLBACK:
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
                        (num_tokens, num_q_heads, 576),
                        dtype=_FP8_DTYPE,
                        device=device,
                    )
                    grid = _compute_metax_grid(
                        route_kind, num_tokens, num_q_heads, mqa_heads, idx_heads, block
                    )
                    if route_kind == _ROUTE_FLAT_1H:
                        _small_flat_1h_contig_kernel[grid](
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
                            HEADS=num_q_heads,
                            GUARDED=use_guarded,
                            GUARD_ULPS=_AMAX_GUARD_ULPS,
                            CUTOFF=_AMAX_MANTISSA_CUTOFF,
                            num_warps=1,
                        )
                    else:
                        _mqa_idx_packed_contig_kernel[grid](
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
                            HEADS=num_q_heads,
                            MQA_HEADS=mqa_heads,
                            IDX_HEADS=idx_heads,
                            BLOCK=block,
                            GUARDED=use_guarded,
                            GUARD_ULPS=_AMAX_GUARD_ULPS,
                            CUTOFF=_AMAX_MANTISSA_CUTOFF,
                            num_warps=1,
                        )
                    return index_q_fp8, index_weights_out, mqa_q_fp8

                # Strided fast path (e.g. padded q_pe / transposed ql_nope).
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
                ):
                    index_q_fp8 = torch.empty(
                        (num_tokens, 32, 128), dtype=_FP8_DTYPE, device=device
                    )
                    index_weights_out = torch.empty(
                        (num_tokens, 32), dtype=torch.float32, device=device
                    )
                    mqa_q_fp8 = torch.empty(
                        (num_tokens, num_q_heads, 576),
                        dtype=_FP8_DTYPE,
                        device=device,
                    )
                    grid = _compute_metax_grid(
                        route_kind, num_tokens, num_q_heads, mqa_heads, idx_heads, block
                    )
                    if route_kind == _ROUTE_FLAT_1H:
                        _small_flat_1h_strided_kernel[grid](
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
                            HEADS=num_q_heads,
                            GUARDED=use_guarded,
                            GUARD_ULPS=_AMAX_GUARD_ULPS,
                            CUTOFF=_AMAX_MANTISSA_CUTOFF,
                            num_warps=1,
                        )
                    else:
                        _mqa_idx_packed_strided_kernel[grid](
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
                            HEADS=num_q_heads,
                            MQA_HEADS=mqa_heads,
                            IDX_HEADS=idx_heads,
                            BLOCK=block,
                            GUARDED=use_guarded,
                            GUARD_ULPS=_AMAX_GUARD_ULPS,
                            CUTOFF=_AMAX_MANTISSA_CUTOFF,
                            num_warps=1,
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
        USE_NOPE_BIAS=ql_nope.dtype == torch.bfloat16,
        num_warps=1,
    )
    return index_q_fp8, index_weights_out, mqa_q
