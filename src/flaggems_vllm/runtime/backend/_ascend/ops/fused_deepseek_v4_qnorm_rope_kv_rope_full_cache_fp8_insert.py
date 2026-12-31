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

"""Ascend specialization for DeepSeek-V4 Q-norm/RoPE + KV-RoPE FP8 cache insert.

Aligned contiguous tensors use packed pairs (INT32 input, INT16 output).
Up to 64 tokens, one kernel handles both Q and KV. Larger inputs use separate
Q and KV kernels. Strided caches and unaligned views use byte stores.

Q uses FP32 RMSNorm accumulation and RoPE, with a 2^-8 bias adjustment in
the large-input E4M3FN encoder. KV NoPE always uses exact FP32 rounding.
"""

import functools
import logging
from typing import NamedTuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


_DEFAULT_VECTOR_CORES = 40
_UNIFIED_MAX_TOKENS = 64
_LARGE_Q_MAX_BR = 64
_UNIFIED_Q_MAX_BR = 32
_KV_MAX_BKV = 64
_MAX_PROGRAMS_PER_LAUNCH = 65535
_UNPACKED_Q_MAX_HEADS = 16
_UNPACKED_Q_PROGRAMS_PER_CORE = 8


@functools.lru_cache(maxsize=16)
def _vector_core_count(device_index: int) -> int:
    """Return available Ascend vector-core count for the given NPU index."""
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        vc = props.get("num_vectorcore")
        if isinstance(vc, int) and vc > 0:
            return vc
    except Exception:
        pass
    try:
        import torch_npu  # noqa: F401

        with torch.npu.device(device_index):
            return int(torch.npu.get_device_limit(device_index)["vector_core_num"])
    except Exception:
        return _DEFAULT_VECTOR_CORES


def _choose_adaptive_br(n: int, h: int, num_cores: int, br_max: int) -> int:
    """Choose the largest power-of-2 row tile dividing H while saturating cores."""
    if h <= 0:
        return 1
    br = br_max
    while br > 1 and (h % br != 0 or (n * (h // br)) < num_cores):
        br //= 2
    return br


def _choose_kv_bkv(cache_block_size: int) -> int:
    """Select a KV tile of 16, 32 or 64 tokens. Partial tiles use scalar slots."""
    bkv = _KV_MAX_BKV
    while bkv > 16 and cache_block_size < bkv:
        bkv //= 2
    return bkv


# ---------------------------------------------------------------------------
# Shared Triton Unpack & OCP E4M3FN Software Encoders
# ---------------------------------------------------------------------------


@triton.jit
def _unpack_pair_f32(packed, IS_BF16: tl.constexpr):
    """Unpack packed INT32 (even, odd) BF16/FP16 pairs into FP32."""
    shift16 = tl.full((), 16, tl.int32)
    if IS_BF16 == 1:
        hi_mask = tl.full((), -65536, tl.int32)
        x_e = (packed << shift16).to(tl.float32, bitcast=True)
        x_o = (packed & hi_mask).to(tl.float32, bitcast=True)
    else:
        x_e = packed.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        x_o = (
            (packed >> shift16).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        )
    return x_e, x_o


@triton.jit
def _unpack_pair_f16_raw(packed):
    """Unpack packed INT32 (even, odd) FP16 pairs directly into FP16."""
    shift16 = tl.full((), 16, tl.int32)
    x_e = packed.to(tl.int16).to(tl.float16, bitcast=True)
    x_o = (packed >> shift16).to(tl.int16).to(tl.float16, bitcast=True)
    return x_e, x_o


@triton.jit
def _encode_f16_pair_s256_tshf_i16(y_e, y_o):
    """Encode a 2^-8-scaled FP16 pair into packed INT16 E4M3FN (<= 1 ULP, 0 NaN).

    Because Ascend 910B supports IEEE-754 FP16 subnormals without FTZ, scaling
    values by 2^-8 aligns FP16's exponent bias (15) with OCP E4M3FN's bias (7)
    across both normal and subnormal ranges. Clamping magnitude in int16 with
    `0x3F00` (1.75 = 448 / 256) compiles to a single native vector vmin.
    """
    b_e = y_e.to(tl.int16, bitcast=True)
    a_e = tl.minimum(
        tl.abs(y_e).to(tl.int16, bitcast=True), tl.full((), 0x3F00, tl.int16)
    )
    qe = (a_e >> tl.full((), 7, tl.int16)) | (
        (b_e >> tl.full((), 8, tl.int16)) & tl.full((), 128, tl.int16)
    )
    b_o = y_o.to(tl.int16, bitcast=True)
    a_o = tl.minimum(
        tl.abs(y_o).to(tl.int16, bitcast=True), tl.full((), 0x3F00, tl.int16)
    )
    hi_o = (a_o >> tl.full((), 7, tl.int16)) << tl.full((), 8, tl.int16)
    sign_o = b_o & tl.full((), -32768, tl.int16)
    return qe | hi_o | sign_o


@triton.jit
def _encode_f32_pair_s256_tshf_i16(v_e, v_o):
    return _encode_f16_pair_s256_tshf_i16(v_e.to(tl.float16), v_o.to(tl.float16))


@triton.jit
def _enc_abs16_to_code_i16(abs16):
    sub_m = (abs16 + tl.full((), 0.015625, tl.float16)).to(
        tl.int16, bitcast=True
    ) - tl.full((), 0x0400, tl.int16)
    best_m = tl.maximum(abs16.to(tl.int16, bitcast=True), sub_m)
    clamped = tl.minimum(best_m, tl.full((), 0x5F00, tl.int16))
    return (clamped - tl.full((), 0x1FC1, tl.int16)) >> tl.full((), 7, tl.int16)


@triton.jit
def _enc_f16_fast_i16(v16):
    code = _enc_abs16_to_code_i16(tl.abs(v16))
    sign = (v16.to(tl.int16, bitcast=True) >> tl.full((), 8, tl.int16)) & tl.full(
        (), 128, tl.int16
    )
    return code | sign


@triton.jit
def _encode_f16_pair_addpack_i16(v16_e, v16_o):
    """Unscaled 128-lane FP16/INT16 E4M3FN pair encoder (used in KV RoPE / small-N)."""
    qe = _enc_f16_fast_i16(v16_e)
    abs_o = tl.abs(v16_o)
    sub_o = (abs_o + tl.full((), 0.015625, tl.float16)).to(
        tl.int16, bitcast=True
    ) - tl.full((), 0x0400, tl.int16)
    clamped_o = tl.minimum(
        tl.maximum(abs_o.to(tl.int16, bitcast=True), sub_o),
        tl.full((), 0x5F00, tl.int16),
    )
    hi_o = (clamped_o - tl.full((), 0x1FC1, tl.int16)) & tl.full((), -128, tl.int16)
    sign_o = v16_o.to(tl.int16, bitcast=True) & tl.full((), -32768, tl.int16)
    return qe | (hi_o + hi_o) | sign_o


@triton.jit
def _encode_f32_pair_addpack_i16(first, second):
    return _encode_f16_pair_addpack_i16(first.to(tl.float16), second.to(tl.float16))


@triton.jit
def _f32_to_e4m3_i16_exact(x):
    """Bit-exact (0 ULP) saturated OCP E4M3FN RNE encoder for unrotated KV and unpacked stores."""
    FP8_MAX_F32_BITS: tl.constexpr = 0x43E00000
    NORMAL_ROUNDING_BIAS: tl.constexpr = 0x0007FFFF - 0x3C000000

    b = x.to(tl.int32, bitcast=True)
    a = tl.minimum(b & 0x7FFFFFFF, FP8_MAX_F32_BITS)
    t = a + NORMAL_ROUNDING_BIAS
    t += (a >> 20) & 1
    r_norm = t >> 20
    r_sub = (a.to(tl.float32, bitcast=True) * 512.0 + 8388608.0).to(
        tl.int32, bitcast=True
    ) - 0x4B000000
    r = tl.maximum(r_norm, tl.minimum(r_sub, 8))
    return (r | ((b >> 24) & 0x80)).to(tl.int16)


@triton.jit
def _encode_pair_i16_exact(first, second):
    qe = _f32_to_e4m3_i16_exact(first)
    qo = _f32_to_e4m3_i16_exact(second)
    return qe | (qo << tl.full((), 8, tl.int16))


# ---------------------------------------------------------------------------
# Large-N Q Kernels: 3-Block (128+64+64) & 4-Block (128+64+32+32)
# ---------------------------------------------------------------------------


@triton.jit
def _q_3blk_body(
    Q_I32,
    Q_OUT_I16,
    row_base,
    c128,
    c64,
    cos64,
    sin64,
    q_scale_inv,
    eps,
    APPLY_Q_NORM: tl.constexpr,
    IS_BF16: tl.constexpr,
    CONC_LOAD: tl.constexpr,
):
    if CONC_LOAD == 1:
        p0 = tl.load(Q_I32 + row_base[:, None] + c128[None, :])
        p1 = tl.load(Q_I32 + row_base[:, None] + 128 + c64[None, :])
        p2 = tl.load(Q_I32 + row_base[:, None] + 192 + c64[None, :])

    if APPLY_Q_NORM:
        if IS_BF16 == 0:
            if CONC_LOAD == 1:
                e0_h, o0_h = _unpack_pair_f16_raw(p0)
            else:
                e0_h, o0_h = _unpack_pair_f16_raw(
                    tl.load(Q_I32 + row_base[:, None] + c128[None, :])
                )
            e0_f, o0_f = e0_h.to(tl.float32), o0_h.to(tl.float32)
            sq = tl.sum(e0_f * e0_f + o0_f * o0_f, axis=1)

            if CONC_LOAD == 1:
                e1_h, o1_h = _unpack_pair_f16_raw(p1)
                e2_f, o2_f = _unpack_pair_f32(p2, 0)
            else:
                e1_h, o1_h = _unpack_pair_f16_raw(
                    tl.load(Q_I32 + row_base[:, None] + 128 + c64[None, :])
                )
                e2_f, o2_f = _unpack_pair_f32(
                    tl.load(Q_I32 + row_base[:, None] + 192 + c64[None, :]), 0
                )
            e1_f, o1_f = e1_h.to(tl.float32), o1_h.to(tl.float32)
            sq += tl.sum(e1_f * e1_f + o1_f * o1_f + e2_f * e2_f + o2_f * o2_f, axis=1)

            comb = tl.rsqrt(sq * (1.0 / 512.0) + eps) * q_scale_inv
            comb16 = comb.to(tl.float16)[:, None]
            r_e2 = (e2_f * cos64[None, :] - o2_f * sin64[None, :]) * comb[:, None]
            r_o2 = (e2_f * sin64[None, :] + o2_f * cos64[None, :]) * comb[:, None]
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 192 + c64[None, :],
                _encode_f32_pair_s256_tshf_i16(r_e2, r_o2),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
                _encode_f16_pair_s256_tshf_i16(e1_h * comb16, o1_h * comb16),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + c128[None, :],
                _encode_f16_pair_s256_tshf_i16(e0_h * comb16, o0_h * comb16),
            )
        else:
            if CONC_LOAD == 1:
                e0, o0 = _unpack_pair_f32(p0, 1)
            else:
                e0, o0 = _unpack_pair_f32(
                    tl.load(Q_I32 + row_base[:, None] + c128[None, :]), 1
                )
            sq = tl.sum(e0 * e0 + o0 * o0, axis=1)
            e0_h, o0_h = e0.to(tl.float16), o0.to(tl.float16)

            if CONC_LOAD == 1:
                e1, o1 = _unpack_pair_f32(p1, 1)
                e2, o2 = _unpack_pair_f32(p2, 1)
            else:
                p1_s = tl.load(Q_I32 + row_base[:, None] + 128 + c64[None, :])
                p2_s = tl.load(Q_I32 + row_base[:, None] + 192 + c64[None, :])
                e1, o1 = _unpack_pair_f32(p1_s, 1)
                e2, o2 = _unpack_pair_f32(p2_s, 1)
            sq += tl.sum(e1 * e1 + o1 * o1 + e2 * e2 + o2 * o2, axis=1)
            e1_h, o1_h = e1.to(tl.float16), o1.to(tl.float16)

            comb = tl.rsqrt(sq * (1.0 / 512.0) + eps) * q_scale_inv
            comb16 = comb.to(tl.float16)[:, None]
            r_e2 = (e2 * cos64[None, :] - o2 * sin64[None, :]) * comb[:, None]
            r_o2 = (e2 * sin64[None, :] + o2 * cos64[None, :]) * comb[:, None]
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 192 + c64[None, :],
                _encode_f32_pair_s256_tshf_i16(r_e2, r_o2),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
                _encode_f16_pair_s256_tshf_i16(e1_h * comb16, o1_h * comb16),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + c128[None, :],
                _encode_f16_pair_s256_tshf_i16(e0_h * comb16, o0_h * comb16),
            )
    else:
        if CONC_LOAD == 1:
            e0, o0 = _unpack_pair_f32(p0, IS_BF16)
            e1, o1 = _unpack_pair_f32(p1, IS_BF16)
            e2, o2 = _unpack_pair_f32(p2, IS_BF16)
        else:
            e0, o0 = _unpack_pair_f32(
                tl.load(Q_I32 + row_base[:, None] + c128[None, :]), IS_BF16
            )
            e1, o1 = _unpack_pair_f32(
                tl.load(Q_I32 + row_base[:, None] + 128 + c64[None, :]), IS_BF16
            )
            e2, o2 = _unpack_pair_f32(
                tl.load(Q_I32 + row_base[:, None] + 192 + c64[None, :]), IS_BF16
            )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + c128[None, :],
            _encode_f32_pair_s256_tshf_i16(e0 * q_scale_inv, o0 * q_scale_inv),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
            _encode_f32_pair_s256_tshf_i16(e1 * q_scale_inv, o1 * q_scale_inv),
        )
        cos_s, sin_s = cos64 * q_scale_inv, sin64 * q_scale_inv
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 192 + c64[None, :],
            _encode_f32_pair_s256_tshf_i16(
                e2 * cos_s[None, :] - o2 * sin_s[None, :],
                e2 * sin_s[None, :] + o2 * cos_s[None, :],
            ),
        )


@triton.jit
def _q_3blk_kernel(
    Q_I32,
    Q_OUT_I16,
    POS,
    COS_SIN,
    Q_SCALE_INV,
    eps,
    N,
    H: tl.constexpr,
    BR: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    IS_BF16: tl.constexpr,
    CONC_LOAD: tl.constexpr,
):
    tl.static_assert(H % BR == 0, "BR must divide H")
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32

    q_scale_inv = tl.load(Q_SCALE_INV).to(tl.float32) * (1.0 / 256.0)
    tiles_per_tok: tl.constexpr = H // BR
    n_i64 = tl.zeros((), dtype=tl.int64) + N
    total_tiles = n_i64 * tiles_per_tok

    row_off = tl.arange(0, BR).to(tl.int64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    is_rope64 = c64 >= 32
    off64 = c64 - 32

    for task in range(tl.program_id(0).to(tl.int64), total_tiles, tl.num_programs(0)):
        token = task // tiles_per_tok
        row_base = (token * H + (task % tiles_per_tok) * BR + row_off) * D_PAIR
        pos = tl.load(POS + token).to(tl.int64)
        cs_base = COS_SIN + pos * ROPE_DIM
        cos64 = tl.load(cs_base + off64, mask=is_rope64, other=1.0).to(tl.float32)
        sin64 = tl.load(cs_base + HALF_ROPE + off64, mask=is_rope64, other=0.0).to(
            tl.float32
        )
        _q_3blk_body(
            Q_I32,
            Q_OUT_I16,
            row_base,
            c128,
            c64,
            cos64,
            sin64,
            q_scale_inv,
            eps,
            APPLY_Q_NORM,
            IS_BF16,
            CONC_LOAD,
        )


@triton.jit
def _q_4blk_fp16_body(
    Q_I32,
    Q_OUT_I16,
    row_base,
    c128,
    c64,
    c32,
    q_cos,
    q_sin,
    q_scale_inv,
    eps,
    APPLY_Q_NORM: tl.constexpr,
):
    p0 = tl.load(Q_I32 + row_base[:, None] + c128[None, :])
    p1 = tl.load(Q_I32 + row_base[:, None] + 128 + c64[None, :])
    p2 = tl.load(Q_I32 + row_base[:, None] + 192 + c32[None, :])
    p3 = tl.load(Q_I32 + row_base[:, None] + 224 + c32[None, :])

    if APPLY_Q_NORM:
        e0_h, o0_h = _unpack_pair_f16_raw(p0)
        e0_f, o0_f = e0_h.to(tl.float32), o0_h.to(tl.float32)
        sq = tl.sum(e0_f * e0_f + o0_f * o0_f, axis=1)

        e1_h, o1_h = _unpack_pair_f16_raw(p1)
        e1_f, o1_f = e1_h.to(tl.float32), o1_h.to(tl.float32)
        sq += tl.sum(e1_f * e1_f + o1_f * o1_f, axis=1)

        e2_h, o2_h = _unpack_pair_f16_raw(p2)
        e3_f, o3_f = _unpack_pair_f32(p3, 0)
        e2_f, o2_f = e2_h.to(tl.float32), o2_h.to(tl.float32)
        sq += tl.sum(e2_f * e2_f + o2_f * o2_f + e3_f * e3_f + o3_f * o3_f, axis=1)

        comb = tl.rsqrt(sq * (1.0 / 512.0) + eps) * q_scale_inv
        comb16 = comb.to(tl.float16)[:, None]
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 192 + c32[None, :],
            _encode_f16_pair_s256_tshf_i16(e2_h * comb16, o2_h * comb16),
        )
        r_e = (e3_f * q_cos[None, :] - o3_f * q_sin[None, :]) * comb[:, None]
        r_o = (e3_f * q_sin[None, :] + o3_f * q_cos[None, :]) * comb[:, None]
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 224 + c32[None, :],
            _encode_f32_pair_s256_tshf_i16(r_e, r_o),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
            _encode_f16_pair_s256_tshf_i16(e1_h * comb16, o1_h * comb16),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + c128[None, :],
            _encode_f16_pair_s256_tshf_i16(e0_h * comb16, o0_h * comb16),
        )
    else:
        e0, o0 = _unpack_pair_f32(p0, 0)
        e1, o1 = _unpack_pair_f32(p1, 0)
        e2, o2 = _unpack_pair_f32(p2, 0)
        e3, o3 = _unpack_pair_f32(p3, 0)
        tl.store(
            Q_OUT_I16 + row_base[:, None] + c128[None, :],
            _encode_f32_pair_s256_tshf_i16(e0 * q_scale_inv, o0 * q_scale_inv),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
            _encode_f32_pair_s256_tshf_i16(e1 * q_scale_inv, o1 * q_scale_inv),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 192 + c32[None, :],
            _encode_f32_pair_s256_tshf_i16(e2 * q_scale_inv, o2 * q_scale_inv),
        )
        cos_s, sin_s = q_cos * q_scale_inv, q_sin * q_scale_inv
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 224 + c32[None, :],
            _encode_f32_pair_s256_tshf_i16(
                e3 * cos_s[None, :] - o3 * sin_s[None, :],
                e3 * sin_s[None, :] + o3 * cos_s[None, :],
            ),
        )


@triton.jit
def _q_4blk_fp16_kernel(
    Q_I32,
    Q_OUT_I16,
    POS,
    COS_SIN,
    Q_SCALE_INV,
    eps,
    N,
    H: tl.constexpr,
    BR: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
):
    tl.static_assert(H % BR == 0, "BR must divide H")
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32

    q_scale_inv = tl.load(Q_SCALE_INV).to(tl.float32) * (1.0 / 256.0)
    tiles_per_tok: tl.constexpr = H // BR
    n_i64 = tl.zeros((), dtype=tl.int64) + N
    total_tiles = n_i64 * tiles_per_tok

    row_off = tl.arange(0, BR).to(tl.int64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)

    for task in range(tl.program_id(0).to(tl.int64), total_tiles, tl.num_programs(0)):
        token = task // tiles_per_tok
        row_base = (token * H + (task % tiles_per_tok) * BR + row_off) * D_PAIR
        pos = tl.load(POS + token).to(tl.int64)
        cs_base = COS_SIN + pos * ROPE_DIM
        q_cos = tl.load(cs_base + c32).to(tl.float32)
        q_sin = tl.load(cs_base + HALF_ROPE + c32).to(tl.float32)
        _q_4blk_fp16_body(
            Q_I32,
            Q_OUT_I16,
            row_base,
            c128,
            c64,
            c32,
            q_cos,
            q_sin,
            q_scale_inv,
            eps,
            APPLY_Q_NORM,
        )


# ---------------------------------------------------------------------------
# Packed KV stores for individual tokens and contiguous batches
# ---------------------------------------------------------------------------


@triton.jit
def _store_kv_nope(src, dst, offsets, kv_scale, IS_BF16: tl.constexpr):
    even, odd = _unpack_pair_f32(tl.load(src + offsets), IS_BF16)
    tl.store(dst + offsets, _encode_pair_i16_exact(even * kv_scale, odd * kv_scale))


@triton.jit
def _store_kv_token(
    KV_I32,
    K_CACHE_I16,
    SLOT_MAPPING,
    POS,
    COS_SIN,
    tok,
    stride0,
    kv_scale,
    cache_block_size: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """Write one mapped token for the unified kernel or a non-batched KV tile."""
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)

    slot = tl.load(SLOT_MAPPING + tok).to(tl.int64)
    if slot >= 0:
        blk = slot // cache_block_size
        off = slot % cache_block_size
        sbase = KV_I32 + tok * D_PAIR
        dbase = K_CACHE_I16 + blk * stride0 + off * D_PAIR
        _store_kv_nope(sbase, dbase, c128, kv_scale, IS_BF16)
        _store_kv_nope(sbase, dbase, 128 + c64, kv_scale, IS_BF16)
        _store_kv_nope(sbase, dbase, 192 + c32, kv_scale, IS_BF16)
        pr = tl.load(sbase + 224 + c32)
        er, or_ = _unpack_pair_f32(pr, IS_BF16)
        pos = tl.load(POS + tok).to(tl.int64)
        cs_b = COS_SIN + pos * ROPE_DIM
        kv_cos = tl.load(cs_b + c32).to(tl.float32) * kv_scale
        kv_sin = tl.load(cs_b + HALF_ROPE + c32).to(tl.float32) * kv_scale
        # FP16 staging can double-round RoPE values near E4M3 midpoints.
        tl.store(
            dbase + 224 + c32,
            _encode_pair_i16_exact(
                er * kv_cos - or_ * kv_sin, er * kv_sin + or_ * kv_cos
            ),
        )


@triton.jit
def _kv_contig_batched_kernel(
    KV_I32,
    K_CACHE_I16,
    SLOT_MAPPING,
    POS,
    COS_SIN,
    FP8_SCALE,
    cache_block_size: tl.constexpr,
    k_cache_stride0_i16,
    num_tokens_insert,
    BKV: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32

    kv_scale = 1.0 / tl.load(FP8_SCALE).to(tl.float32)
    stride0 = tl.zeros((), dtype=tl.int64) + k_cache_stride0_i16
    n_ins_i64 = tl.zeros((), dtype=tl.int64) + num_tokens_insert
    num_tiles = (n_ins_i64 + BKV - 1) // BKV

    tok_r = tl.arange(0, BKV).to(tl.int64)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)

    for tile_id in range(tl.program_id(0).to(tl.int64), num_tiles, tl.num_programs(0)):
        tile_start = tile_id * BKV
        tok_off = tile_start + tok_r
        in_bounds = tok_off < n_ins_i64
        slots = tl.load(SLOT_MAPPING + tok_off, mask=in_bounds, other=-1).to(tl.int64)

        s0 = tl.load(SLOT_MAPPING + tile_start).to(tl.int64)
        is_full = (tile_start + BKV) <= n_ins_i64
        all_contig = tl.sum((slots == (s0 + tok_r)).to(tl.int32), axis=0) == BKV
        same_blk = (s0 >= 0) & (((s0 % cache_block_size) + BKV) <= cache_block_size)

        if is_full & all_contig & same_blk:
            blk = s0 // cache_block_size
            in_blk0 = s0 % cache_block_size
            src_base = KV_I32 + (tile_start + tok_r[:, None]) * D_PAIR
            dst_base = K_CACHE_I16 + blk * stride0 + (in_blk0 + tok_r[:, None]) * D_PAIR

            _store_kv_nope(src_base, dst_base, c64[None, :], kv_scale, IS_BF16)
            _store_kv_nope(src_base, dst_base, 64 + c64[None, :], kv_scale, IS_BF16)
            _store_kv_nope(src_base, dst_base, 128 + c64[None, :], kv_scale, IS_BF16)
            _store_kv_nope(src_base, dst_base, 192 + c32[None, :], kv_scale, IS_BF16)

            pr = tl.load(src_base + 224 + c32[None, :])
            er, or_ = _unpack_pair_f32(pr, IS_BF16)
            pos0 = tl.load(POS + tile_start).to(tl.int64)
            pos_v = tl.load(POS + tok_off).to(tl.int64)
            pos_contig = tl.sum((pos_v == (pos0 + tok_r)).to(tl.int32), axis=0) == BKV
            if pos_contig:
                cs_2d = COS_SIN + (pos0 + tok_r[:, None]) * ROPE_DIM
                kv_cos = tl.load(cs_2d + c32[None, :]).to(tl.float32) * kv_scale
                kv_sin = (
                    tl.load(cs_2d + HALF_ROPE + c32[None, :]).to(tl.float32) * kv_scale
                )
            else:
                cs_2d = COS_SIN + pos_v[:, None] * ROPE_DIM
                kv_cos = tl.load(cs_2d + c32[None, :]).to(tl.float32) * kv_scale
                kv_sin = (
                    tl.load(cs_2d + HALF_ROPE + c32[None, :]).to(tl.float32) * kv_scale
                )
            tl.store(
                dst_base + 224 + c32[None, :],
                _encode_pair_i16_exact(
                    er * kv_cos - or_ * kv_sin, er * kv_sin + or_ * kv_cos
                ),
            )
        else:
            for i in range(BKV):
                tok = tile_start + i
                if tok < n_ins_i64:
                    _store_kv_token(
                        KV_I32,
                        K_CACHE_I16,
                        SLOT_MAPPING,
                        POS,
                        COS_SIN,
                        tok,
                        stride0,
                        kv_scale,
                        cache_block_size,
                        IS_BF16,
                    )


# ---------------------------------------------------------------------------
# Unified Small-N Kernel (N <= 64): Single Launch for Q + KV
# ---------------------------------------------------------------------------


@triton.jit
def _unified_small_kernel(
    Q_I32,
    Q_OUT_I16,
    KV_I32,
    K_CACHE_I16,
    SLOT_MAPPING,
    POS,
    COS_SIN,
    FP8_SCALE,
    Q_SCALE_INV,
    eps,
    N,
    num_tokens_insert,
    k_cache_stride0_i16,
    H: tl.constexpr,
    BR: tl.constexpr,
    cache_block_size: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32

    q_scale_inv = tl.load(Q_SCALE_INV).to(tl.float32)
    kv_scale = 1.0 / tl.load(FP8_SCALE).to(tl.float32)
    stride0 = tl.zeros((), dtype=tl.int64) + k_cache_stride0_i16
    n_i64 = tl.zeros((), dtype=tl.int64) + N
    n_ins_i64 = tl.zeros((), dtype=tl.int64) + num_tokens_insert

    # Keep division and modulo valid when compiling a KV-only launch.
    tiles_per_tok: tl.constexpr = H // BR if H > 0 else 1
    q_total = n_i64 * tiles_per_tok if H > 0 else tl.zeros((), dtype=tl.int64)
    total_tasks = q_total + n_ins_i64

    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)
    row_off = tl.arange(0, BR).to(tl.int64)

    for task in range(tl.program_id(0).to(tl.int64), total_tasks, tl.num_programs(0)):
        if task < q_total:
            token = task // tiles_per_tok
            row_base = (token * H + (task % tiles_per_tok) * BR + row_off) * D_PAIR
            pos = tl.load(POS + token).to(tl.int64)
            cs_base = COS_SIN + pos * ROPE_DIM
            q_cos = tl.load(cs_base + c32).to(tl.float32)
            q_sin = tl.load(cs_base + HALF_ROPE + c32).to(tl.float32)

            p0 = tl.load(Q_I32 + row_base[:, None] + c128[None, :])
            p1 = tl.load(Q_I32 + row_base[:, None] + 128 + c64[None, :])
            p2 = tl.load(Q_I32 + row_base[:, None] + 192 + c32[None, :])
            p3 = tl.load(Q_I32 + row_base[:, None] + 224 + c32[None, :])

            if APPLY_Q_NORM:
                e0, o0 = _unpack_pair_f32(p0, IS_BF16)
                sq = tl.sum(e0 * e0 + o0 * o0, axis=1)
                e0_h, o0_h = e0.to(tl.float16), o0.to(tl.float16)

                e1, o1 = _unpack_pair_f32(p1, IS_BF16)
                sq += tl.sum(e1 * e1 + o1 * o1, axis=1)
                e1_h, o1_h = e1.to(tl.float16), o1.to(tl.float16)

                e2, o2 = _unpack_pair_f32(p2, IS_BF16)
                e3, o3 = _unpack_pair_f32(p3, IS_BF16)
                sq += tl.sum(e2 * e2 + o2 * o2 + e3 * e3 + o3 * o3, axis=1)

                comb = tl.rsqrt(sq * (1.0 / 512.0) + eps) * q_scale_inv
                comb16 = comb.to(tl.float16)[:, None]
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 192 + c32[None, :],
                    _encode_f32_pair_addpack_i16(
                        e2 * comb[:, None], o2 * comb[:, None]
                    ),
                )
                r_e = (e3 * q_cos[None, :] - o3 * q_sin[None, :]) * comb[:, None]
                r_o = (e3 * q_sin[None, :] + o3 * q_cos[None, :]) * comb[:, None]
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 224 + c32[None, :],
                    _encode_f32_pair_addpack_i16(r_e, r_o),
                )
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
                    _encode_f16_pair_addpack_i16(e1_h * comb16, o1_h * comb16),
                )
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + c128[None, :],
                    _encode_f16_pair_addpack_i16(e0_h * comb16, o0_h * comb16),
                )
            else:
                e0, o0 = _unpack_pair_f32(p0, IS_BF16)
                e1, o1 = _unpack_pair_f32(p1, IS_BF16)
                e2, o2 = _unpack_pair_f32(p2, IS_BF16)
                e3, o3 = _unpack_pair_f32(p3, IS_BF16)
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + c128[None, :],
                    _encode_f32_pair_addpack_i16(e0 * q_scale_inv, o0 * q_scale_inv),
                )
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
                    _encode_f32_pair_addpack_i16(e1 * q_scale_inv, o1 * q_scale_inv),
                )
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 192 + c32[None, :],
                    _encode_f32_pair_addpack_i16(e2 * q_scale_inv, o2 * q_scale_inv),
                )
                cos_s, sin_s = q_cos * q_scale_inv, q_sin * q_scale_inv
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 224 + c32[None, :],
                    _encode_f32_pair_addpack_i16(
                        e3 * cos_s[None, :] - o3 * sin_s[None, :],
                        e3 * sin_s[None, :] + o3 * cos_s[None, :],
                    ),
                )
        else:
            tok = task - q_total
            _store_kv_token(
                KV_I32,
                K_CACHE_I16,
                SLOT_MAPPING,
                POS,
                COS_SIN,
                tok,
                stride0,
                kv_scale,
                cache_block_size,
                IS_BF16,
            )


# Use the upstream non-TLE kernels for strided caches and unaligned views.
# Both outputs use FP32 round-to-nearest-even on this path.
@triton.jit
def _f32_to_e4m3_bits(x):
    return _f32_to_e4m3_i16_exact(x).to(tl.uint8)


@triton.jit
def _unpacked_q_kernel(
    q,
    q_fp8,
    position_ids,
    cos_sin_cache,
    q_fp8_scale_inv,
    eps,
    num_heads,
    num_tokens,
    H: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
):
    """Use FP32 for NoPE rounding when writing the unpacked layout."""
    HEAD_DIM: tl.constexpr = 512
    NOPE_DIM: tl.constexpr = 448
    NOPE_BLOCK: tl.constexpr = 256
    SECOND_NOPE_DIM: tl.constexpr = NOPE_DIM - NOPE_BLOCK
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE_DIM: tl.constexpr = 32

    pid = tl.program_id(0).to(tl.int64)
    row_block_size = tl.num_programs(0)
    q_scale_inv = tl.load(q_fp8_scale_inv).to(tl.float32)
    q_half = tl.arange(0, HALF_ROPE_DIM)
    for q_token in tl.range(pid, num_tokens, row_block_size):
        q_position = tl.load(position_ids + q_token)
        q_cs_base = cos_sin_cache + q_position * ROPE_DIM
        q_cos = tl.load(q_cs_base + q_half)
        q_sin = tl.load(q_cs_base + q_half + HALF_ROPE_DIM)

        for q_head_base in tl.range(0, num_heads, H):
            q_rows = q_token * num_heads + q_head_base + tl.arange(0, H)
            q_col = tl.arange(0, NOPE_BLOCK)
            q_offsets0 = q_rows[:, None] * HEAD_DIM + q_col[None, :]
            q_offsets1 = q_offsets0 + NOPE_BLOCK

            # Without TLE, load both input tiles directly into tensors.
            q_blk0 = tl.load(q + q_offsets0).to(tl.float32)
            q_blk1 = tl.load(q + q_offsets1).to(tl.float32)

            if APPLY_Q_NORM:
                q_square_sum = tl.sum(q_blk0 * q_blk0, axis=1) + tl.sum(
                    q_blk1 * q_blk1, axis=1
                )
                q_rstd = tl.rsqrt(q_square_sum / HEAD_DIM + eps)
            else:
                q_rstd = tl.full((H,), 1.0, tl.float32)
            q_combined_scale = q_rstd * q_scale_inv

            q_nope0_f32 = q_blk0 * q_combined_scale[:, None]
            q_nope0_u8 = _f32_to_e4m3_bits(q_nope0_f32)
            tl.store(q_fp8 + q_offsets0, q_nope0_u8)

            q_nope1_f32 = q_blk1 * q_combined_scale[:, None]
            q_nope1_u8 = _f32_to_e4m3_bits(q_nope1_f32)
            tl.store(
                q_fp8 + q_offsets1,
                q_nope1_u8,
                mask=q_col[None, :] < SECOND_NOPE_DIM,
            )

            q_pair_off = (
                q_rows[:, None, None] * HEAD_DIM
                + NOPE_DIM
                + q_half[None, :, None] * 2
                + tl.arange(0, 2)[None, None, :]
            )
            q_pair = tl.load(q + q_pair_off).to(tl.float32)
            q_even, q_odd = tl.split(q_pair)
            q_new_even = q_even * q_cos[None, :] - q_odd * q_sin[None, :]
            q_new_odd = q_even * q_sin[None, :] + q_odd * q_cos[None, :]

            q_rope_even_u8 = _f32_to_e4m3_bits(q_new_even * q_combined_scale[:, None])
            q_rope_odd_u8 = _f32_to_e4m3_bits(q_new_odd * q_combined_scale[:, None])
            q_rope_u8 = tl.join(q_rope_even_u8, q_rope_odd_u8)
            tl.store(q_fp8 + q_pair_off, q_rope_u8)


@triton.jit
def _unpacked_kv_kernel(
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    fp8_scale,
    cache_block_size: tl.constexpr,
    k_cache_stride0,
    k_cache_stride1,
    pid_offset,
    total_programs,
):
    """Rotate, scale, encode, and insert one token's 512-byte KV record."""
    HEAD_DIM: tl.constexpr = 512
    NOPE_DIM: tl.constexpr = 448
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE_DIM: tl.constexpr = 32
    QUANT_BLOCK: tl.constexpr = 64
    NUM_NOPE_BLOCKS: tl.constexpr = NOPE_DIM // QUANT_BLOCK

    kv_token = tl.program_id(0).to(tl.int64) + pid_offset
    if kv_token < total_programs:
        kv_slot = tl.load(slot_mapping + kv_token)
        if kv_slot >= 0:
            kv_base = kv + kv_token * HEAD_DIM
            kv_block = kv_slot // cache_block_size
            kv_in_block = kv_slot % cache_block_size
            kv_cache_token = (
                k_cache + kv_block * k_cache_stride0 + kv_in_block * k_cache_stride1
            )
            kv_scale = 1.0 / tl.load(fp8_scale).to(tl.float32)

            kv_group = tl.arange(0, 8)
            kv_quant_col = tl.arange(0, QUANT_BLOCK)
            kv_quant_off = kv_group[:, None] * QUANT_BLOCK + kv_quant_col[None, :]
            kv_nope = tl.load(kv_base + kv_quant_off).to(tl.float32)
            kv_nope_f32 = kv_nope * kv_scale
            kv_nope_u8 = _f32_to_e4m3_bits(kv_nope_f32)
            tl.store(
                kv_cache_token + kv_quant_off,
                kv_nope_u8,
                mask=(kv_group < NUM_NOPE_BLOCKS)[:, None],
            )

            kv_half = tl.arange(0, HALF_ROPE_DIM)
            kv_pair_off = kv_half[:, None] * 2 + tl.arange(0, 2)[None, :]
            kv_pair = tl.load(kv_base + NOPE_DIM + kv_pair_off).to(tl.float32)
            kv_position = tl.load(position_ids + kv_token)
            kv_cs_base = cos_sin_cache + kv_position * ROPE_DIM
            kv_cos = tl.load(kv_cs_base + kv_half)
            kv_sin = tl.load(kv_cs_base + kv_half + HALF_ROPE_DIM)
            kv_even, kv_odd = tl.split(kv_pair)
            kv_new_even = kv_even * kv_cos - kv_odd * kv_sin
            kv_new_odd = kv_even * kv_sin + kv_odd * kv_cos
            kv_even_u8 = _f32_to_e4m3_bits(kv_new_even * kv_scale)
            kv_odd_u8 = _f32_to_e4m3_bits(kv_new_odd * kv_scale)
            tl.store(
                kv_cache_token + NOPE_DIM + kv_pair_off,
                tl.join(kv_even_u8, kv_odd_u8),
            )


# ---------------------------------------------------------------------------
# Host validation and launch selection
# ---------------------------------------------------------------------------


class _Tensors(NamedTuple):
    """Input and output references shared by validation and all launch paths."""

    q: torch.Tensor
    kv: torch.Tensor
    q_fp8: torch.Tensor
    k_cache: torch.Tensor
    slot_mapping: torch.Tensor
    position_ids: torch.Tensor
    cos_sin_cache: torch.Tensor
    fp8_scale: torch.Tensor
    q_fp8_scale_inv: torch.Tensor

    def validate(self, cache_block_size: int) -> None:
        q, kv, q_fp8, k_cache = self.q, self.kv, self.q_fp8, self.k_cache
        for name, tensor in zip(self._fields, self):
            assert isinstance(tensor, torch.Tensor), f"{name} must be a torch.Tensor"
            assert tensor.device.type == "npu", f"{name} must be an NPU tensor"
            assert tensor.device == q.device, f"{name} must be on the same device as q"

        assert q.dim() == 3 and q.shape[2] == 512
        num_tokens = q.shape[0]
        assert q.is_contiguous() and kv.is_contiguous() and q_fp8.is_contiguous()
        assert q.dtype == kv.dtype and q.dtype in (torch.float16, torch.bfloat16)
        assert kv.shape == (num_tokens, 512) and q_fp8.shape == q.shape
        assert q_fp8.dtype == k_cache.dtype == torch.uint8

        assert k_cache.dim() == 3 and k_cache.stride(2) == 1
        assert k_cache.shape[1:] == (cache_block_size, 512)
        assert isinstance(cache_block_size, int) and cache_block_size > 0
        assert self.slot_mapping.dim() == 1 and self.slot_mapping.is_contiguous()
        assert self.slot_mapping.dtype == torch.int64
        assert self.slot_mapping.numel() <= num_tokens

        positions, table = self.position_ids, self.cos_sin_cache
        assert positions.shape == (num_tokens,) and positions.is_contiguous()
        assert positions.dtype == torch.int64
        assert table.dim() == 2 and table.shape[1] == 64
        assert table.dtype == torch.float32 and table.is_contiguous()
        for scale in (self.fp8_scale, self.q_fp8_scale_inv):
            assert scale.dtype == torch.float32 and scale.numel() == 1

    def can_pack(self) -> bool:
        """Packed addressing assumes dense pages and valid two-element views."""
        if not self.k_cache.is_contiguous():
            return False
        for tensor in (self.q, self.kv, self.q_fp8, self.k_cache):
            # PyTorch also checks the strides of singleton dimensions.
            if tensor.storage_offset() % 2 or any(s % 2 for s in tensor.stride()[:-1]):
                return False
        return True


def _launch_unified(tensors: _Tensors, eps, cache_block_size, apply_q_norm, num_cores):
    num_tokens, num_heads, _ = tensors.q.shape
    num_tokens_insert = tensors.slot_mapping.numel()
    br = _choose_adaptive_br(num_tokens, num_heads, num_cores, _UNIFIED_Q_MAX_BR)
    total_tasks = num_tokens * (num_heads // br) + num_tokens_insert
    multibuffer = br <= 16
    cache_i16 = tensors.k_cache.view(torch.int16)
    _unified_small_kernel[(min(num_cores, total_tasks),)](
        tensors.q.view(torch.int32),
        tensors.q_fp8.view(torch.int16),
        tensors.kv.view(torch.int32),
        cache_i16,
        tensors.slot_mapping,
        tensors.position_ids,
        tensors.cos_sin_cache,
        tensors.fp8_scale,
        tensors.q_fp8_scale_inv,
        float(eps),
        num_tokens,
        num_tokens_insert,
        cache_i16.stride(0),
        H=num_heads,
        BR=br,
        cache_block_size=cache_block_size,
        APPLY_Q_NORM=bool(apply_q_norm),
        IS_BF16=int(tensors.q.dtype == torch.bfloat16),
        num_warps=1,
        num_stages=2 if multibuffer else 1,
        multibuffer=multibuffer,
    )


def _launch_q(tensors: _Tensors, eps, apply_q_norm, num_cores, packed):
    num_tokens, num_heads, _ = tensors.q.shape
    if not packed:
        # Each program loops over all heads of a token.
        heads_per_program = _choose_adaptive_br(
            num_tokens, num_heads, 1, _UNPACKED_Q_MAX_HEADS
        )
        grid = min(num_tokens, num_cores * _UNPACKED_Q_PROGRAMS_PER_CORE)
        _unpacked_q_kernel[(grid,)](
            tensors.q,
            tensors.q_fp8,
            tensors.position_ids,
            tensors.cos_sin_cache,
            tensors.q_fp8_scale_inv,
            float(eps),
            num_heads,
            num_tokens,
            heads_per_program,
            bool(apply_q_norm),
            num_stages=1,
        )
        return

    br = _choose_adaptive_br(num_tokens, num_heads, num_cores, _LARGE_Q_MAX_BR)
    grid = (min(num_cores, num_tokens * (num_heads // br)),)
    multibuffer = br <= 32
    is_bf16 = tensors.q.dtype == torch.bfloat16
    if not is_bf16 and num_heads < 128:
        kernel = _q_4blk_fp16_kernel
        options = {}
    else:
        kernel = _q_3blk_kernel
        options = dict(
            IS_BF16=int(is_bf16), CONC_LOAD=int(not is_bf16 or num_heads >= 128)
        )
    kernel[grid](
        tensors.q.view(torch.int32),
        tensors.q_fp8.view(torch.int16),
        tensors.position_ids,
        tensors.cos_sin_cache,
        tensors.q_fp8_scale_inv,
        float(eps),
        num_tokens,
        H=num_heads,
        BR=br,
        APPLY_Q_NORM=bool(apply_q_norm),
        num_warps=1,
        num_stages=2 if multibuffer else 1,
        multibuffer=multibuffer,
        **options,
    )


def _launch_kv(tensors: _Tensors, cache_block_size, num_cores, packed):
    num_tokens_insert = tensors.slot_mapping.numel()
    if not packed:
        # Round large grids to whole core groups within the launch limit.
        step = _MAX_PROGRAMS_PER_LAUNCH // num_cores * num_cores
        for pid_offset in range(0, num_tokens_insert, step):
            grid = min(step, num_tokens_insert - pid_offset)
            if grid > num_cores:
                grid = -(-grid // num_cores) * num_cores
            _unpacked_kv_kernel[(grid,)](
                tensors.kv,
                tensors.k_cache,
                tensors.slot_mapping,
                tensors.position_ids,
                tensors.cos_sin_cache,
                tensors.fp8_scale,
                cache_block_size,
                tensors.k_cache.stride(0),
                tensors.k_cache.stride(1),
                pid_offset,
                num_tokens_insert,
                num_stages=1,
            )
        return

    bkv = _choose_kv_bkv(cache_block_size)
    num_tiles = (num_tokens_insert + bkv - 1) // bkv
    cache_i16 = tensors.k_cache.view(torch.int16)
    _kv_contig_batched_kernel[(min(num_cores, num_tiles),)](
        tensors.kv.view(torch.int32),
        cache_i16,
        tensors.slot_mapping,
        tensors.position_ids,
        tensors.cos_sin_cache,
        tensors.fp8_scale,
        cache_block_size=cache_block_size,
        k_cache_stride0_i16=cache_i16.stride(0),
        num_tokens_insert=num_tokens_insert,
        BKV=bkv,
        IS_BF16=int(tensors.kv.dtype == torch.bfloat16),
        num_warps=1,
        num_stages=1,
        multibuffer=False,
    )


def fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    q_fp8: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    fp8_scale: torch.Tensor,
    q_fp8_scale_inv: torch.Tensor,
    eps: float,
    cache_block_size: int,
    apply_q_norm: bool = True,
):
    """Apply Q norm/RoPE and KV RoPE, then store external-scale E4M3 bytes."""
    logger.debug(
        "GEMS_ASCEND FUSED_DEEPSEEK_V4_QNORM_ROPE_KV_ROPE_FULL_CACHE_FP8_INSERT"
    )
    tensors = _Tensors(
        q,
        kv,
        q_fp8,
        k_cache,
        slot_mapping,
        position_ids,
        cos_sin_cache,
        fp8_scale,
        q_fp8_scale_inv,
    )
    tensors.validate(cache_block_size)
    num_tokens, num_heads, _ = q.shape
    num_tokens_insert = slot_mapping.numel()
    if num_tokens == 0 or (num_heads == 0 and num_tokens_insert == 0):
        return

    device_index = q.device.index
    if device_index is None:
        device_index = torch.npu.current_device()
    num_cores = _vector_core_count(device_index)
    packed = tensors.can_pack()

    with torch.npu.device(device_index):
        if packed and num_tokens <= _UNIFIED_MAX_TOKENS:
            _launch_unified(tensors, eps, cache_block_size, apply_q_norm, num_cores)
            return

        # Q covers every token. Only the prefix with slot mappings updates KV.
        if num_heads:
            _launch_q(tensors, eps, apply_q_norm, num_cores, packed)
        if num_tokens_insert:
            _launch_kv(tensors, cache_block_size, num_cores, packed)


__all__ = ["fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert"]
