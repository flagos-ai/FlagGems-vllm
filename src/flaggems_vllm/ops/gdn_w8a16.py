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

import threading
from collections import OrderedDict

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

try:
    from triton.experimental.tle import language as _tle
    from triton.language.extra.cuda import libdevice as _libdevice

    _E32_NW2 = _tle.gpu.BlockEncoding([16, 4], [8, 4], [1, 2], [1, 0])
    _E64_NW2 = _tle.gpu.BlockEncoding([16, 8], [8, 4], [1, 2], [1, 0])
    _ENC_TLE_32_NW2 = tl.constexpr(_E32_NW2)
    _SK_32_NW2 = tl.constexpr(_tle.gpu.SlicedEncoding(1, _E32_NW2))
    _SV_32_NW2 = tl.constexpr(_tle.gpu.SlicedEncoding(0, _E32_NW2))
    _ENC_TLE_64_NW2 = tl.constexpr(_E64_NW2)
    _SK_64_NW2 = tl.constexpr(_tle.gpu.SlicedEncoding(1, _E64_NW2))
    _SV_64_NW2 = tl.constexpr(_tle.gpu.SlicedEncoding(0, _E64_NW2))
    _USE_TLE_DECODE = True
except (ImportError, AttributeError):  # pragma: no cover - non-CUDA backends
    _tle = _libdevice = None
    _ENC_TLE_32_NW2 = _SK_32_NW2 = _SV_32_NW2 = None
    _ENC_TLE_64_NW2 = _SK_64_NW2 = _SV_64_NW2 = None
    _USE_TLE_DECODE = False

_STATE_BLOCK_V = 32
_FP8_E4M3_MAX = tl.constexpr(448.0)
_FP8_SAFE_MAX = tl.constexpr(447.0)
_LOG2E = tl.constexpr(1.4426950408889634)
_INV_FP8_E4M3_MAX = tl.constexpr(1.0 / 448.0)
_INV_FP8_SAFE_MAX = tl.constexpr(1.0 / 447.0)
_MAX_COMPILED_CACHE = 256

# Direct compiled-kernel cache keyed on device, tensor dtypes, 16-byte pointer
# alignment, constexpr geometry, and launch params. Bypassing @libentry
# argument rebinding cuts host launch latency from ~70-350 us down to ~9 us.
_COMPILED_CACHE: OrderedDict[tuple[object, ...], object] = OrderedDict()
_COMPILED_CACHE_LOCK = threading.Lock()


def _cache_put(key: tuple[object, ...], compiled: object) -> None:
    with _COMPILED_CACHE_LOCK:
        _COMPILED_CACHE[key] = compiled
        _COMPILED_CACHE.move_to_end(key)
        if len(_COMPILED_CACHE) > _MAX_COMPILED_CACHE:
            _COMPILED_CACHE.popitem(last=False)


def _tensor_offsets_fit_int32(tensor: torch.Tensor) -> bool:
    if tensor.is_contiguous():
        return tensor.numel() < 2**31
    return (
        all(stride >= 0 for stride in tensor.stride())
        and sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        < 2**31
    )


@triton.jit
def _load_dynamic_fp8_state(
    state_fp8,
    state_scale,
    state_offsets,
    scale_offsets,
    mask_state,
    mask_v,
):
    values = tl.load(state_fp8 + state_offsets, mask=mask_state, other=0.0).to(
        tl.float32
    )
    channel_scale = tl.load(state_scale + scale_offsets, mask=mask_v, other=0.0).to(
        tl.float32
    )
    return values * channel_scale[None, :]


@triton.jit
def _store_dynamic_fp8_state(
    values,
    state_fp8,
    state_scale,
    state_offsets,
    scale_offsets,
    mask_state,
    mask_v,
    ACTIVATION_TYPE: tl.constexpr = tl.float32,
    LOW_PRECISION_AMAX: tl.constexpr = False,
):
    if LOW_PRECISION_AMAX:
        values_quant = values.to(ACTIVATION_TYPE).to(tl.float32)
        channel_amax = tl.max(tl.abs(values_quant), axis=0)
    else:
        values_quant = values
        channel_amax = tl.max(tl.abs(values), axis=0)
    valid_a = channel_amax > 0.0
    safe_amax = tl.where(valid_a, channel_amax, _FP8_E4M3_MAX)
    channel_scale = tl.where(valid_a, channel_amax * _INV_FP8_E4M3_MAX, 1.0)
    inv_scale = tl.fdiv(_FP8_E4M3_MAX, safe_amax)
    scaled = values_quant * inv_scale[None, :]
    # Preserve genuine NaN inputs instead of letting tl.clamp fold them to +-448.
    quantized = tl.where(
        scaled == scaled,
        tl.clamp(scaled, -_FP8_E4M3_MAX, _FP8_E4M3_MAX),
        scaled,
    ).to(state_fp8.dtype.element_ty)
    tl.store(state_scale + scale_offsets, channel_scale, mask=mask_v)
    tl.store(state_fp8 + state_offsets, quantized, mask=mask_state)


@triton.jit
def _prepare_qk(
    q_values,
    k_values,
    scale,
    ACTIVATION_TYPE: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
):
    # Kept for vendor backends (e.g. _mthreads) that reuse shared GDN helpers.
    q_low = q_values.to(ACTIVATION_TYPE)
    k_low = k_values.to(ACTIVATION_TYPE)
    if USE_QK_L2NORM:
        q_square = (q_low * q_low).to(tl.float32)
        k_square = (k_low * k_low).to(tl.float32)
        q_norm = tl.rsqrt(tl.sum(q_square, axis=0) + 1.0e-6)
        k_norm = tl.rsqrt(tl.sum(k_square, axis=0) + 1.0e-6)
        q_factor = (q_norm.to(ACTIVATION_TYPE) * scale.to(ACTIVATION_TYPE)).to(
            ACTIVATION_TYPE
        )
        q_low = (q_low * q_factor).to(ACTIVATION_TYPE)
        k_low = (k_low * k_norm.to(ACTIVATION_TYPE)).to(ACTIVATION_TYPE)
    else:
        q_low = (q_low * scale.to(ACTIVATION_TYPE)).to(ACTIVATION_TYPE)
    return q_low, k_low


@triton.jit
def _gdn_step(
    state_acc,
    q_low,
    k_low,
    v_values,
    decay,
    beta_value,
    ACTIVATION_TYPE: tl.constexpr,
    FP32_STATE_PRODUCTS: tl.constexpr,
    FP32_UPDATE_PRODUCTS: tl.constexpr,
):
    # Kept for vendor backends (e.g. _mthreads) that reuse shared GDN helpers.
    if FP32_STATE_PRODUCTS:
        state_acc *= decay.to(tl.float32)
        prediction_product = state_acc * k_low.to(tl.float32)[:, None]
    else:
        state_acc = (state_acc.to(ACTIVATION_TYPE) * decay.to(ACTIVATION_TYPE)).to(
            tl.float32
        )
        prediction_product = (state_acc.to(ACTIVATION_TYPE) * k_low[:, None]).to(
            tl.float32
        )
    residual = v_values.to(tl.float32) - tl.sum(prediction_product, axis=0)
    if FP32_UPDATE_PRODUCTS:
        residual *= beta_value.to(tl.float32)
        update_product = k_low.to(tl.float32)[:, None] * residual[None, :]
    else:
        residual = (residual.to(ACTIVATION_TYPE) * beta_value.to(ACTIVATION_TYPE)).to(
            tl.float32
        )
        update_product = (k_low[:, None] * residual.to(ACTIVATION_TYPE)[None, :]).to(
            tl.float32
        )
    state_acc += update_product
    if FP32_STATE_PRODUCTS:
        output_product = state_acc * q_low.to(tl.float32)[:, None]
    else:
        output_product = (state_acc.to(ACTIVATION_TYPE) * q_low[:, None]).to(tl.float32)
    output = tl.sum(output_product, axis=0)
    return state_acc, output


@triton.jit
def _load_state_slots(
    state_indices,
    num_accepted_tokens,
    i_n,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_SPEC_DECODING: tl.constexpr,
    INDEX_TYPE: tl.constexpr,
):
    if USE_STATE_INDICES:
        output_offset = i_n.to(tl.int64) * stride_indices_seq
        output_index = tl.load(state_indices + output_offset).to(tl.int64)
        if USE_SPEC_DECODING:
            accepted_offset = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            initial_offset = output_offset + accepted_offset * stride_indices_tok
            initial_index = tl.load(state_indices + initial_offset).to(tl.int64)
        else:
            initial_index = output_index
    else:
        initial_index = i_n.to(INDEX_TYPE)
        output_index = i_n.to(INDEX_TYPE)
    return initial_index, output_index


@libentry()
@triton.jit
def _convert_state_kernel(
    state,
    state_fp8,
    state_scale,
    state_indices,
    stride_indices: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    HV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    QUANTIZE: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_3D_GRID: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    i_v = tl.program_id(0)
    if USE_3D_GRID:
        i_sh = tl.program_id(2) * HV + tl.program_id(1)
    else:
        i_sh = tl.program_id(1)
    if USE_INT64_OFFSETS:
        i_sh = i_sh.to(tl.int64)

    if USE_STATE_INDICES:
        state_index = tl.load(state_indices + (i_sh // HV) * stride_indices).to(
            tl.int64
        )
        if QUANTIZE:
            if state_index < 0:
                return
        valid_state = state_index >= 0
        fp8_row = tl.where(valid_state, state_index, 0) * HV + i_sh % HV
    else:
        fp8_row = i_sh
        valid_state = True

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_state = mask_k[:, None] & mask_v[None, :]
    tile_offsets = o_k[:, None] * V + o_v[None, :]
    state_offsets = i_sh * K * V + tile_offsets
    fp8_offsets = fp8_row * K * V + tile_offsets
    scale_offsets = fp8_row * V + o_v
    if QUANTIZE:
        values = tl.load(state + state_offsets, mask=mask_state, other=0.0).to(
            tl.float32
        )
        _store_dynamic_fp8_state(
            values,
            state_fp8,
            state_scale,
            fp8_offsets,
            scale_offsets,
            mask_state,
            mask_v,
        )
    else:
        values = _load_dynamic_fp8_state(
            state_fp8,
            state_scale,
            fp8_offsets,
            scale_offsets,
            mask_state & valid_state,
            mask_v & valid_state,
        )
        tl.store(
            state + state_offsets, values.to(state.dtype.element_ty), mask=mask_state
        )


@triton.jit(do_not_specialize=["scale", "T_total"])
def _gdn_decode_tle_w8a16_fp8_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    state_fp8,
    state_scale,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    scale,
    T_total,
    stride_q_b: tl.constexpr,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_k: tl.constexpr,
    stride_k_b: tl.constexpr,
    stride_k_t: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_k_k: tl.constexpr,
    stride_v_b: tl.constexpr,
    stride_v_t: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_v_v: tl.constexpr,
    stride_g_b: tl.constexpr,
    stride_g_t: tl.constexpr,
    stride_g_h: tl.constexpr,
    stride_beta_b: tl.constexpr,
    stride_beta_t: tl.constexpr,
    stride_beta_h: tl.constexpr,
    stride_o_b: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_v: tl.constexpr,
    stride_state_s: tl.constexpr,
    stride_state_h: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_scale_s: tl.constexpr,
    stride_scale_h: tl.constexpr,
    stride_scale_v: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    ENC2D: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    USE_PACKED_INPUT: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_SPEC_DECODING: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_3D_GRID: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    SINGLE_TOKEN: tl.constexpr = True,
):
    # Pure FlagTree TLE zero-barrier single-token decode for K=V=128:
    # explicit BlockEncoding keeps K=128 warp-local (bar=0) while coalescing V.
    i_v = tl.program_id(0)
    if USE_3D_GRID:
        i_hv = tl.program_id(1)
        i_n = tl.program_id(2)
    else:
        i_nh = tl.program_id(1)
        i_n = i_nh // HV
        i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    idx_ty: tl.constexpr = tl.int64 if USE_INT64_OFFSETS else tl.int32
    if USE_PACKED_INPUT:
        i_b = tl.zeros([], dtype=idx_ty)
        i_t = tl.load(cu_seqlens + i_n).to(idx_ty)
        eos = tl.load(cu_seqlens + i_n + 1).to(idx_ty)
        seq_len = eos - i_t
        has_tok = seq_len > 0
    else:
        i_b = i_n.to(idx_ty)
        i_t = tl.zeros([], dtype=idx_ty)
        seq_len = T_total
        has_tok = True

    initial_state_index, output_state_index = _load_state_slots(
        state_indices,
        num_accepted_tokens,
        i_n,
        stride_indices_seq,
        stride_indices_tok,
        USE_STATE_INDICES,
        USE_SPEC_DECODING,
        INDEX_TYPE=idx_ty,
    )
    if USE_STATE_INDICES:
        neg_init = initial_state_index < 0
        output_state_valid = output_state_index >= 0
    else:
        neg_init = False
        output_state_valid = True

    if (not has_tok) or neg_init:
        if has_tok:
            o_vz = i_v * BV + tl.arange(0, BV)
            o_zero_base = i_b * stride_o_b + i_hv * stride_o_h + o_vz * stride_o_v
            zeros_o = tl.zeros([BV], dtype=o.dtype.element_ty)
            if SINGLE_TOKEN:
                tl.store(o + o_zero_base + i_t * stride_o_t, zeros_o)
            else:
                for token_offset in range(0, seq_len):
                    t_zero = i_t + token_offset.to(idx_ty)
                    tl.store(o + o_zero_base + t_zero * stride_o_t, zeros_o)
        return

    initial_state_index = initial_state_index.to(idx_ty)
    output_state_index = output_state_index.to(idx_ty)

    o_v = i_v * BV + tl.arange(0, BV)
    o_k = tl.arange(0, K)
    k_idx_2d = _tle.gpu.set_layout(
        o_k[:, None] + tl.zeros([1, BV], dtype=tl.int32), ENC2D
    )
    v_idx_2d = _tle.gpu.set_layout(
        tl.zeros([K, 1], dtype=tl.int32) + o_v[None, :], ENC2D
    )
    k_1d = _tle.gpu.set_layout(o_k, SK)
    v_1d = _tle.gpu.set_layout(o_v, SV)

    init_state_offs = (
        initial_state_index * stride_state_s
        + i_hv * stride_state_h
        + k_idx_2d * stride_state_k
        + v_idx_2d * stride_state_v
    )
    init_scale_offs = (
        initial_state_index * stride_scale_s
        + i_hv * stride_scale_h
        + v_1d * stride_scale_v
    )
    raw_fp8 = tl.load(state_fp8 + init_state_offs)
    ch_scale = tl.load(state_scale + init_scale_offs).to(tl.float32)

    q_base = i_b * stride_q_b + i_h * stride_q_h + k_1d * stride_q_k
    k_base = i_b * stride_k_b + i_h * stride_k_h + k_1d * stride_k_k
    v_base = i_b * stride_v_b + i_hv * stride_v_h + v_1d * stride_v_v
    g_base = i_b * stride_g_b + i_hv * stride_g_h
    beta_base = i_b * stride_beta_b + i_hv * stride_beta_h
    o_base = i_b * stride_o_b + i_hv * stride_o_h + v_1d * stride_o_v

    q1 = tl.load(q + q_base + i_t * stride_q_t).to(tl.float32)
    k1 = tl.load(k + k_base + i_t * stride_k_t).to(tl.float32)
    b_v = tl.load(v + v_base + i_t * stride_v_t).to(tl.float32)
    b_g = tl.load(g + g_base + i_t * stride_g_t).to(tl.float32)
    b_beta = tl.load(beta + beta_base + i_t * stride_beta_t).to(tl.float32)

    if USE_QK_L2NORM:
        q_inv = _libdevice.rsqrt(tl.sum(q1 * q1, axis=0) + 1.0e-6) * scale
        k_inv = _libdevice.rsqrt(tl.sum(k1 * k1, axis=0) + 1.0e-6)
    else:
        q_inv = scale
        k_inv = 1.0
    b_q = q1[:, None]
    b_k = k1[:, None]

    eff_scale = ch_scale * tl.math.exp2(b_g * _LOG2E)
    h_raw = raw_fp8.to(tl.float32)
    residual = (b_v - (tl.sum(h_raw * b_k, axis=0) * eff_scale) * k_inv) * b_beta
    h_new = h_raw * eff_scale[None, :] + b_k * (residual * k_inv)[None, :]
    b_o = tl.sum(h_new * b_q, axis=0) * q_inv
    tl.store(o + o_base + i_t * stride_o_t, b_o.to(o.dtype.element_ty))

    if not SINGLE_TOKEN:
        for token_offset in range(1, seq_len):
            t_idx = i_t + token_offset.to(idx_ty)
            q1 = tl.load(q + q_base + t_idx * stride_q_t).to(tl.float32)
            k1 = tl.load(k + k_base + t_idx * stride_k_t).to(tl.float32)
            b_v = tl.load(v + v_base + t_idx * stride_v_t).to(tl.float32)
            b_g = tl.load(g + g_base + t_idx * stride_g_t).to(tl.float32)
            b_beta = tl.load(beta + beta_base + t_idx * stride_beta_t).to(tl.float32)
            if USE_QK_L2NORM:
                q_inv = _libdevice.rsqrt(tl.sum(q1 * q1, axis=0) + 1.0e-6) * scale
                k_inv = _libdevice.rsqrt(tl.sum(k1 * k1, axis=0) + 1.0e-6)
            else:
                q_inv = scale
                k_inv = 1.0
            b_q = q1[:, None]
            b_k = k1[:, None]
            decay = tl.math.exp2(b_g * _LOG2E)
            h_new = h_new * decay
            residual = (b_v - tl.sum(h_new * b_k, axis=0) * k_inv) * b_beta
            h_new = h_new + b_k * (residual * k_inv)[None, :]
            b_o = tl.sum(h_new * b_q, axis=0) * q_inv
            tl.store(o + o_base + t_idx * stride_o_t, b_o.to(o.dtype.element_ty))

    amax = tl.max(tl.abs(h_new), axis=0)
    safe_amax = tl.maximum(amax, 1.0e-35)
    # Scale finite entries to <= 447.0 so FP8 rounding stays strictly in range
    # without a clamp pass while preserving NaNs naturally.
    inv_sc = _libdevice.fast_dividef(_FP8_SAFE_MAX, safe_amax)
    sc_out = tl.where(amax > 0.0, safe_amax * _INV_FP8_SAFE_MAX, 0.0)
    q_fp8 = (h_new * inv_sc[None, :]).to(state_fp8.dtype.element_ty)

    if USE_STATE_INDICES:
        if output_state_valid:
            out_state_offs = (
                output_state_index * stride_state_s
                + i_hv * stride_state_h
                + k_idx_2d * stride_state_k
                + v_idx_2d * stride_state_v
            )
            out_scale_offs = (
                output_state_index * stride_scale_s
                + i_hv * stride_scale_h
                + v_1d * stride_scale_v
            )
            tl.store(state_fp8 + out_state_offs, q_fp8)
            tl.store(state_scale + out_scale_offs, sc_out)
    else:
        tl.store(state_fp8 + init_state_offs, q_fp8)
        tl.store(state_scale + init_scale_offs, sc_out)


@triton.jit(do_not_specialize=["scale"])
def _gdn_decode_fp16_state_w8a16_fp8_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    state_fp8,
    state_scale,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    scale,
    stride_q_b: tl.constexpr,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_k: tl.constexpr,
    stride_k_b: tl.constexpr,
    stride_k_t: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_k_k: tl.constexpr,
    stride_v_b: tl.constexpr,
    stride_v_t: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_v_v: tl.constexpr,
    stride_g_b: tl.constexpr,
    stride_g_t: tl.constexpr,
    stride_g_h: tl.constexpr,
    stride_beta_b: tl.constexpr,
    stride_beta_t: tl.constexpr,
    stride_beta_h: tl.constexpr,
    stride_o_b: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_v: tl.constexpr,
    stride_state_s: tl.constexpr,
    stride_state_h: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_scale_s: tl.constexpr,
    stride_scale_h: tl.constexpr,
    stride_scale_v: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    USE_PACKED_INPUT: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_SPEC_DECODING: tl.constexpr,
    USE_3D_GRID: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    USE_CUDA_FAST: tl.constexpr = False,
    USE_ENC: tl.constexpr = False,
    ENC2D: tl.constexpr = None,
    SK: tl.constexpr = None,
    SV: tl.constexpr = None,
):
    # Scale-normalized FP16 state decode for K=V=128 with QK L2 norm.
    # Keeping the updated state normalized by w_scale = max(eff_scale, |res|/256)
    # bounds every entry within [-704, 704] in FP16 for native e4m3x2<->f16x2
    # conversions and packed HFMA2, while dot products accumulate in FP32 FFMA
    # to avoid cancellation loss and zero states ignore stale state_scale.
    i_v = tl.program_id(0)
    if USE_3D_GRID:
        i_hv = tl.program_id(1)
        i_n = tl.program_id(2)
    else:
        i_nh = tl.program_id(1)
        i_n = i_nh // HV
        i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    idx_ty: tl.constexpr = tl.int64 if USE_INT64_OFFSETS else tl.int32
    if USE_PACKED_INPUT:
        i_b = tl.zeros([], dtype=idx_ty)
        i_t = tl.load(cu_seqlens + i_n).to(idx_ty)
        eos = tl.load(cu_seqlens + i_n + 1).to(idx_ty)
        if eos <= i_t:
            return
    else:
        i_b = i_n.to(idx_ty)
        i_t = tl.zeros([], dtype=idx_ty)

    initial_state_index, output_state_index = _load_state_slots(
        state_indices,
        num_accepted_tokens,
        i_n,
        stride_indices_seq,
        stride_indices_tok,
        USE_STATE_INDICES,
        USE_SPEC_DECODING,
        INDEX_TYPE=idx_ty,
    )
    if USE_STATE_INDICES:
        if initial_state_index < 0:
            o_v_zero = i_v * BV + tl.arange(0, BV)
            o_zero_offs = (
                i_b * stride_o_b
                + i_t * stride_o_t
                + i_hv * stride_o_h
                + o_v_zero * stride_o_v
            )
            tl.store(o + o_zero_offs, tl.zeros([BV], dtype=o.dtype.element_ty))
            return
        output_state_valid = output_state_index >= 0
    else:
        output_state_valid = True

    initial_state_index = initial_state_index.to(idx_ty)
    output_state_index = output_state_index.to(idx_ty)

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    if USE_ENC:
        k_idx_2d = _tle.gpu.set_layout(
            o_k[:, None] + tl.zeros([1, BV], dtype=tl.int32), ENC2D
        )
        v_idx_2d = _tle.gpu.set_layout(
            tl.zeros([K, 1], dtype=tl.int32) + o_v[None, :], ENC2D
        )
        k_1d = _tle.gpu.set_layout(o_k, SK)
        v_1d = _tle.gpu.set_layout(o_v, SV)
        init_state_offs = (
            initial_state_index * stride_state_s
            + i_hv * stride_state_h
            + k_idx_2d * stride_state_k
            + v_idx_2d * stride_state_v
        )
    else:
        k_1d = o_k
        v_1d = o_v
        init_state_offs = (
            initial_state_index * stride_state_s
            + i_hv * stride_state_h
            + o_k[:, None] * stride_state_k
            + o_v[None, :] * stride_state_v
        )
    init_scale_offs = (
        initial_state_index * stride_scale_s
        + i_hv * stride_scale_h
        + v_1d * stride_scale_v
    )
    raw_fp8 = tl.load(state_fp8 + init_state_offs)
    ch_scale = tl.load(state_scale + init_scale_offs)

    q_offs = i_b * stride_q_b + i_t * stride_q_t + i_h * stride_q_h + k_1d * stride_q_k
    k_offs = i_b * stride_k_b + i_t * stride_k_t + i_h * stride_k_h + k_1d * stride_k_k
    v_offs = i_b * stride_v_b + i_t * stride_v_t + i_hv * stride_v_h + v_1d * stride_v_v
    g_off = i_b * stride_g_b + i_t * stride_g_t + i_hv * stride_g_h
    beta_off = i_b * stride_beta_b + i_t * stride_beta_t + i_hv * stride_beta_h

    b_q = tl.load(q + q_offs).to(tl.float32)
    b_k = tl.load(k + k_offs).to(tl.float32)
    b_v = tl.load(v + v_offs).to(tl.float32)
    b_g = tl.load(g + g_off).to(tl.float32)
    b_beta = tl.load(beta + beta_off).to(tl.float32)

    if USE_CUDA_FAST:
        q_norm = b_q * _libdevice.rsqrt(tl.sum(b_q * b_q, axis=0) + 1.0e-6)
        k_f16 = (b_k * _libdevice.rsqrt(tl.sum(b_k * b_k, axis=0) + 1.0e-6)).to(
            tl.float16
        )
    else:
        q_norm = b_q * tl.rsqrt(tl.sum(b_q * b_q, axis=0) + 1.0e-6)
        k_f16 = (b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=0) + 1.0e-6)).to(tl.float16)

    raw_f16 = raw_fp8.to(tl.float16)
    eff_scale = ch_scale * tl.math.exp2(b_g * _LOG2E)
    pred_unscaled = tl.sum(raw_f16 * k_f16[:, None], axis=0).to(tl.float32)
    residual = (b_v - pred_unscaled * eff_scale) * b_beta

    # Only scan raw_f16 when a channel could suffer zero-state scale inflation
    # (pred == 0 while |residual| << eff_scale), avoiding a hot-path reduction.
    zero_state_risk = (
        (pred_unscaled == 0.0)
        & (eff_scale > 0.0)
        & (tl.abs(residual) < eff_scale * 0.05)
    )
    if USE_ENC:
        has_nz = tl.max(tl.abs(raw_f16), axis=0) > 0.0
        eff_scale = tl.where(zero_state_risk & (~has_nz), 0.0, eff_scale)
    else:
        if tl.max(zero_state_risk.to(tl.int32), axis=0) != 0:
            eff_scale = tl.where(tl.max(tl.abs(raw_f16), axis=0) > 0.0, eff_scale, 0.0)

    w_scale = tl.maximum(eff_scale, tl.abs(residual) * (1.0 / 256.0))
    # Guard against FP32 subnormals where 1 / w_scale overflows to Inf -> 0 * Inf = NaN.
    valid_w = w_scale > 1.0e-37
    safe_w = tl.where(valid_w, w_scale, 1.0)
    if USE_CUDA_FAST:
        inv_w = tl.where(valid_w, _libdevice.fast_dividef(1.0, safe_w), 0.0)
    else:
        inv_w = tl.where(valid_w, tl.fdiv(1.0, safe_w), 0.0)
    alpha_f16 = (eff_scale * inv_w).to(tl.float16)
    gamma_f16 = (residual * inv_w).to(tl.float16)

    h_f16 = tl.fma(k_f16[:, None], gamma_f16[None, :], raw_f16 * alpha_f16[None, :])
    b_o = tl.sum(h_f16.to(tl.float32) * q_norm[:, None], axis=0) * (w_scale * scale)

    o_offs = i_b * stride_o_b + i_t * stride_o_t + i_hv * stride_o_h + v_1d * stride_o_v
    tl.store(o + o_offs, b_o.to(o.dtype.element_ty))

    amax_s = tl.max(tl.abs(h_f16), axis=0).to(tl.float32)
    valid_a = amax_s > 0.0
    safe_amax_s = tl.where(valid_a, amax_s, _FP8_E4M3_MAX)
    # Scale to 447.0 so FP16 rounding stays strictly below 448.0 without a
    # clamp pass (which would either fold NaNs or spill registers on BV=64),
    # while preserving exact reconstruction via new_scale = w_scale / inv_s.
    if USE_CUDA_FAST:
        inv_s_f16 = tl.minimum(_libdevice.fast_dividef(447.0, safe_amax_s), 32768.0).to(
            tl.float16
        )
        new_scale = tl.where(
            valid_a, _libdevice.fast_dividef(w_scale, inv_s_f16.to(tl.float32)), 1.0
        )
    else:
        inv_s_f16 = tl.minimum(tl.fdiv(447.0, safe_amax_s), 32768.0).to(tl.float16)
        new_scale = tl.where(valid_a, tl.fdiv(w_scale, inv_s_f16.to(tl.float32)), 1.0)
    q_fp8 = (h_f16 * inv_s_f16[None, :]).to(state_fp8.dtype.element_ty)

    if USE_ENC:
        if output_state_valid:
            out_state_offs = (
                output_state_index * stride_state_s
                + i_hv * stride_state_h
                + k_idx_2d * stride_state_k
                + v_idx_2d * stride_state_v
            )
            out_scale_offs = (
                output_state_index * stride_scale_s
                + i_hv * stride_scale_h
                + v_1d * stride_scale_v
            )
            tl.store(state_scale + out_scale_offs, new_scale)
            tl.store(state_fp8 + out_state_offs, q_fp8)
    else:
        safe_out_idx = tl.where(output_state_valid, output_state_index, 0)
        out_state_offs = (
            safe_out_idx * stride_state_s
            + i_hv * stride_state_h
            + o_k[:, None] * stride_state_k
            + o_v[None, :] * stride_state_v
        )
        out_scale_offs = (
            safe_out_idx * stride_scale_s + i_hv * stride_scale_h + o_v * stride_scale_v
        )
        tl.store(state_scale + out_scale_offs, new_scale, mask=output_state_valid)
        tl.store(state_fp8 + out_state_offs, q_fp8, mask=output_state_valid)


@triton.jit(do_not_specialize=["scale"])
def _gdn_decode_fp32_state_w8a16_fp8_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    state_fp8,
    state_scale,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    scale,
    stride_q_b: tl.constexpr,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_k: tl.constexpr,
    stride_k_b: tl.constexpr,
    stride_k_t: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_k_k: tl.constexpr,
    stride_v_b: tl.constexpr,
    stride_v_t: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_v_v: tl.constexpr,
    stride_g_b: tl.constexpr,
    stride_g_t: tl.constexpr,
    stride_g_h: tl.constexpr,
    stride_beta_b: tl.constexpr,
    stride_beta_t: tl.constexpr,
    stride_beta_h: tl.constexpr,
    stride_o_b: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_v: tl.constexpr,
    stride_state_s: tl.constexpr,
    stride_state_h: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_scale_s: tl.constexpr,
    stride_scale_h: tl.constexpr,
    stride_scale_v: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_PACKED_INPUT: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_SPEC_DECODING: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_3D_GRID: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    i_v = tl.program_id(0)
    if USE_3D_GRID:
        i_hv = tl.program_id(1)
        i_n = tl.program_id(2)
    else:
        i_nh = tl.program_id(1)
        i_n = i_nh // HV
        i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    idx_ty: tl.constexpr = tl.int64 if USE_INT64_OFFSETS else tl.int32
    if USE_PACKED_INPUT:
        i_b = tl.zeros([], dtype=idx_ty)
        i_t = tl.load(cu_seqlens + i_n).to(idx_ty)
        eos = tl.load(cu_seqlens + i_n + 1).to(idx_ty)
        if eos <= i_t:
            return
    else:
        i_b = i_n.to(idx_ty)
        i_t = tl.zeros([], dtype=idx_ty)

    initial_state_index, output_state_index = _load_state_slots(
        state_indices,
        num_accepted_tokens,
        i_n,
        stride_indices_seq,
        stride_indices_tok,
        USE_STATE_INDICES,
        USE_SPEC_DECODING,
        INDEX_TYPE=idx_ty,
    )
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V
    if USE_STATE_INDICES:
        if initial_state_index < 0:
            o_zero_offs = (
                i_b * stride_o_b
                + i_t * stride_o_t
                + i_hv * stride_o_h
                + o_v * stride_o_v
            )
            tl.store(
                o + o_zero_offs,
                tl.zeros([BV], dtype=o.dtype.element_ty),
                mask=mask_v,
            )
            return
        output_state_valid = output_state_index >= 0
    else:
        output_state_valid = True

    initial_state_index = initial_state_index.to(idx_ty)
    output_state_index = output_state_index.to(idx_ty)

    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    mask_state = mask_k[:, None] & mask_v[None, :]

    init_state_offs = (
        initial_state_index * stride_state_s
        + i_hv * stride_state_h
        + o_k[:, None] * stride_state_k
        + o_v[None, :] * stride_state_v
    )
    init_scale_offs = (
        initial_state_index * stride_scale_s
        + i_hv * stride_scale_h
        + o_v * stride_scale_v
    )
    raw_fp8 = tl.load(state_fp8 + init_state_offs, mask=mask_state, other=0.0)
    ch_scale = tl.load(state_scale + init_scale_offs, mask=mask_v, other=0.0)

    q_offs = i_b * stride_q_b + i_t * stride_q_t + i_h * stride_q_h + o_k * stride_q_k
    k_offs = i_b * stride_k_b + i_t * stride_k_t + i_h * stride_k_h + o_k * stride_k_k
    v_offs = i_b * stride_v_b + i_t * stride_v_t + i_hv * stride_v_h + o_v * stride_v_v
    g_off = i_b * stride_g_b + i_t * stride_g_t + i_hv * stride_g_h
    beta_off = i_b * stride_beta_b + i_t * stride_beta_t + i_hv * stride_beta_h

    b_q = tl.load(q + q_offs, mask=mask_k, other=0.0).to(tl.float32)
    b_k = tl.load(k + k_offs, mask=mask_k, other=0.0).to(tl.float32)
    b_v = tl.load(v + v_offs, mask=mask_v, other=0.0).to(tl.float32)
    b_g = tl.load(g + g_off).to(tl.float32)
    b_beta = tl.load(beta + beta_off).to(tl.float32)

    if USE_QK_L2NORM:
        b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q, axis=0) + 1.0e-6) * scale)
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=0) + 1.0e-6)
    else:
        b_q = b_q * scale

    # Fold scalar decay into the per-V dequant scale to eliminate one 2D tile multiply.
    eff_scale = ch_scale * tl.math.exp2(b_g * _LOG2E)
    state_acc = raw_fp8.to(tl.float32) * eff_scale[None, :]
    residual = (b_v - tl.sum(state_acc * b_k[:, None], axis=0)) * b_beta
    state_acc = tl.fma(b_k[:, None], residual[None, :], state_acc)
    b_o = tl.sum(state_acc * b_q[:, None], axis=0)

    o_offs = i_b * stride_o_b + i_t * stride_o_t + i_hv * stride_o_h + o_v * stride_o_v
    tl.store(o + o_offs, b_o.to(o.dtype.element_ty), mask=mask_v)

    safe_out_idx = tl.where(output_state_valid, output_state_index, 0)
    out_state_offs = (
        safe_out_idx * stride_state_s
        + i_hv * stride_state_h
        + o_k[:, None] * stride_state_k
        + o_v[None, :] * stride_state_v
    )
    out_scale_offs = (
        safe_out_idx * stride_scale_s + i_hv * stride_scale_h + o_v * stride_scale_v
    )
    _store_dynamic_fp8_state(
        state_acc,
        state_fp8,
        state_scale,
        out_state_offs,
        out_scale_offs,
        mask_state & output_state_valid,
        mask_v & output_state_valid,
    )


@triton.jit
def _invert_unit_lower_tri(L, offs, BT: tl.constexpr):
    # Exact (I + L)^{-1} via 8x8 block-diagonal inversion and block Neumann doubling.
    # For 8x8 diagonal blocks M_d^8 = 0 (max binomial entry 20, zero blowup).
    # For strictly block-lower-triangular E = -D @ L_o, E^(BT/8) = 0 identically.
    eye = (offs[:, None] == offs[None, :]).to(tl.float32)
    same_blk = (offs[:, None] // 8) == (offs[None, :] // 8)
    m_diag = tl.where(same_blk, -L, 0.0)
    inv_diag = eye + m_diag
    power = tl.dot(m_diag, m_diag, input_precision="tf32")
    inv_diag = inv_diag + tl.dot(inv_diag, power, input_precision="tf32")
    power = tl.dot(power, power, input_precision="tf32")
    inv_diag = inv_diag + tl.dot(inv_diag, power, input_precision="tf32")

    off_diag = tl.where(same_blk, 0.0, L)
    coupling = -tl.dot(inv_diag, off_diag, input_precision="tf32")
    inv_mat = inv_diag + tl.dot(coupling, inv_diag, input_precision="tf32")
    if BT >= 32:
        coupling_sq = tl.dot(coupling, coupling, input_precision="tf32")
        inv_mat = inv_mat + tl.dot(coupling_sq, inv_mat, input_precision="tf32")
    return inv_mat


@triton.jit(
    do_not_specialize=[
        "scale",
        "T_total",
        "stride_q_b",
        "stride_k_b",
        "stride_v_b",
        "stride_g_b",
        "stride_beta_b",
        "stride_o_b",
    ]
)
def _gdn_fused_chunk_w8a16_fp8_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    state_fp8,
    state_scale,
    cu_seqlens,
    state_indices,
    scale,
    T_total: tl.int64,
    stride_q_b: tl.int64,
    stride_k_b: tl.int64,
    stride_v_b: tl.int64,
    stride_g_b: tl.int64,
    stride_beta_b: tl.int64,
    stride_o_b: tl.int64,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_k: tl.constexpr,
    stride_k_t: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_k_k: tl.constexpr,
    stride_v_t: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_v_v: tl.constexpr,
    stride_g_t: tl.constexpr,
    stride_g_h: tl.constexpr,
    stride_beta_t: tl.constexpr,
    stride_beta_h: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_v: tl.constexpr,
    stride_state_s: tl.constexpr,
    stride_state_h: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_scale_s: tl.constexpr,
    stride_scale_h: tl.constexpr,
    stride_scale_v: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_PACKED_INPUT: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_3D_GRID: tl.constexpr,
):
    # Single-kernel fused chunked GDN for K=V=128 with direct FP8 state I/O.
    # Eliminates all intermediate HBM allocations, QK-norm/convert launches,
    # and cu_seqlens host syncs while keeping H in registers across chunks.
    i_v = tl.program_id(0)
    if USE_3D_GRID:
        i_hv = tl.program_id(1)
        i_n = tl.program_id(2)
    else:
        i_nh = tl.program_id(1)
        i_n = i_nh // HV
        i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    if USE_PACKED_INPUT:
        i_b = tl.zeros([], dtype=tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos
    else:
        i_b = i_n.to(tl.int64)
        bos = tl.zeros([], dtype=tl.int64)
        seq_len = T_total

    if seq_len <= 0:
        return

    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    o_base = o + i_b * stride_o_b + i_hv * stride_o_h + o_v[None, :] * stride_o_v
    num_chunks = tl.cdiv(seq_len, BT)

    if USE_STATE_INDICES:
        state_idx = tl.load(state_indices + i_n.to(tl.int64) * stride_indices_seq).to(
            tl.int64
        )
        if state_idx < 0:
            zeros_o = tl.zeros([BT, BV], dtype=o.dtype.element_ty)
            for i_c in range(0, num_chunks):
                t_local = i_c * BT + o_t
                m_t = t_local < seq_len
                t_pos = bos + t_local
                tl.store(
                    o_base + t_pos[:, None] * stride_o_t, zeros_o, mask=m_t[:, None]
                )
            return
    else:
        state_idx = i_n.to(tl.int64)

    o_k = tl.arange(0, K)
    act_ty: tl.constexpr = q.dtype.element_ty
    # FP16's narrow exponent range (6.1e-5..65504) can overflow/underflow
    # dynamically scaled FP8 states and decayed chunk weights; use TF32 Tensor
    # Cores with FP32 dynamic range for FP16 while BF16 stays native BF16 TC.
    USE_TF32_DOTS: tl.constexpr = act_ty == tl.float16

    state_offs = (
        state_idx * stride_state_s
        + i_hv * stride_state_h
        + o_k[:, None] * stride_state_k
        + o_v[None, :] * stride_state_v
    )
    scale_offs = (
        state_idx * stride_scale_s + i_hv * stride_scale_h + o_v * stride_scale_v
    )
    h_acc = (
        tl.load(state_fp8 + state_offs).to(tl.float32)
        * tl.load(state_scale + scale_offs)[None, :]
    )

    q_base = q + i_b * stride_q_b + i_h * stride_q_h + o_k[None, :] * stride_q_k
    k_base = k + i_b * stride_k_b + i_h * stride_k_h + o_k[None, :] * stride_k_k
    v_base = v + i_b * stride_v_b + i_hv * stride_v_h + o_v[None, :] * stride_v_v
    g_base = g + i_b * stride_g_b + i_hv * stride_g_h
    beta_base = beta + i_b * stride_beta_b + i_hv * stride_beta_h

    strict_lower = o_t[:, None] > o_t[None, :]
    lower_eq = o_t[:, None] >= o_t[None, :]

    for i_c in range(0, num_chunks):
        t_local = i_c * BT + o_t
        m_t = t_local < seq_len
        t_pos = bos + t_local

        b_q = tl.load(
            q_base + t_pos[:, None] * stride_q_t, mask=m_t[:, None], other=0.0
        )
        b_k = tl.load(
            k_base + t_pos[:, None] * stride_k_t, mask=m_t[:, None], other=0.0
        )
        b_v = tl.load(
            v_base + t_pos[:, None] * stride_v_t, mask=m_t[:, None], other=0.0
        )
        b_g = tl.load(g_base + t_pos * stride_g_t, mask=m_t, other=0.0).to(tl.float32)
        b_beta = tl.load(beta_base + t_pos * stride_beta_t, mask=m_t, other=0.0).to(
            tl.float32
        )

        if USE_QK_L2NORM:
            q_f32 = b_q.to(tl.float32)
            k_f32 = b_k.to(tl.float32)
            q_f32 = q_f32 * tl.rsqrt(tl.sum(q_f32 * q_f32, axis=1) + 1.0e-6)[:, None]
            k_f32 = k_f32 * tl.rsqrt(tl.sum(k_f32 * k_f32, axis=1) + 1.0e-6)[:, None]
            b_q = q_f32.to(act_ty)
            b_k = k_f32.to(act_ty)

        g_cum = tl.cumsum(b_g, axis=0)
        # Padded slots have b_g == 0, so the final slot always holds the chunk's total gate.
        g_last = tl.sum(tl.where(o_t == BT - 1, g_cum, 0.0), axis=0)
        g_diff = g_cum[:, None] - g_cum[None, :]
        exp_g_diff = tl.where(lower_eq, tl.exp(tl.where(lower_eq, g_diff, 0.0)), 0.0)

        k_t = tl.trans(b_k)
        b_kk = tl.dot(b_k, k_t)
        strict_mask = strict_lower & m_t[:, None] & m_t[None, :]
        L_mat = tl.where(strict_mask, b_kk * (b_beta[:, None] * exp_g_diff), 0.0)
        t_mat = _invert_unit_lower_tri(L_mat, o_t, BT=BT)

        exp_g = tl.exp(g_cum)
        if USE_TF32_DOTS:
            kb = b_k.to(tl.float32) * (b_beta * exp_g)[:, None]
            vb = b_v.to(tl.float32) * b_beta[:, None]
            b_w = tl.dot(t_mat, kb, input_precision="tf32")
            b_u = tl.dot(t_mat, vb, input_precision="tf32")
            v_new = b_u - tl.dot(b_w, h_acc, input_precision="tf32")

            b_qk = tl.dot(b_q, k_t)
            causal_mask = lower_eq & m_t[:, None] & m_t[None, :]
            s_intra = tl.where(causal_mask, b_qk * exp_g_diff, 0.0)
            q_h = (
                tl.dot(b_q.to(tl.float32), h_acc, input_precision="tf32")
                * exp_g[:, None]
            )
            b_o = (q_h + tl.dot(s_intra, v_new, input_precision="tf32")) * scale
            tl.store(
                o_base + t_pos[:, None] * stride_o_t,
                b_o.to(o.dtype.element_ty),
                mask=m_t[:, None],
            )

            exp_g_tail = tl.where(m_t, tl.exp(tl.where(m_t, g_last - g_cum, 0.0)), 0.0)
            v_new_scaled = v_new * exp_g_tail[:, None]
            h_acc = h_acc * tl.exp(g_last) + tl.dot(
                k_t.to(tl.float32), v_new_scaled, input_precision="tf32"
            )
        else:
            t_act = t_mat.to(act_ty)
            kb = (b_k.to(tl.float32) * (b_beta * exp_g)[:, None]).to(act_ty)
            vb = (b_v.to(tl.float32) * b_beta[:, None]).to(act_ty)
            b_w = tl.dot(t_act, kb).to(act_ty)
            b_u = tl.dot(t_act, vb)

            h_act = h_acc.to(act_ty)
            v_new = b_u - tl.dot(b_w, h_act)

            b_qk = tl.dot(b_q, k_t)
            causal_mask = lower_eq & m_t[:, None] & m_t[None, :]
            s_intra = tl.where(causal_mask, b_qk * exp_g_diff, 0.0).to(act_ty)
            q_h = tl.dot(b_q, h_act) * exp_g[:, None]
            b_o = (q_h + tl.dot(s_intra, v_new.to(act_ty))) * scale
            tl.store(
                o_base + t_pos[:, None] * stride_o_t,
                b_o.to(o.dtype.element_ty),
                mask=m_t[:, None],
            )

            exp_g_tail = tl.where(m_t, tl.exp(tl.where(m_t, g_last - g_cum, 0.0)), 0.0)
            v_new_scaled = (v_new * exp_g_tail[:, None]).to(act_ty)
            h_acc = h_acc * tl.exp(g_last) + tl.dot(k_t, v_new_scaled)

    _store_dynamic_fp8_state(
        h_acc,
        state_fp8,
        state_scale,
        state_offs,
        scale_offs,
        True,
        True,
    )


@triton.jit(
    do_not_specialize=[
        "scale",
        "T_total",
        "stride_q_b",
        "stride_k_b",
        "stride_v_b",
        "stride_g_b",
        "stride_beta_b",
        "stride_o_b",
    ]
)
def _gdn_sequence_w8a16_fp8_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    state_fp8,
    state_scale,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    scale,
    T_total: tl.int64,
    stride_q_b: tl.int64,
    stride_k_b: tl.int64,
    stride_v_b: tl.int64,
    stride_g_b: tl.int64,
    stride_beta_b: tl.int64,
    stride_o_b: tl.int64,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_k: tl.constexpr,
    stride_k_t: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_k_k: tl.constexpr,
    stride_v_t: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_v_v: tl.constexpr,
    stride_g_t: tl.constexpr,
    stride_g_h: tl.constexpr,
    stride_beta_t: tl.constexpr,
    stride_beta_h: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_v: tl.constexpr,
    stride_state_s: tl.constexpr,
    stride_state_h: tl.constexpr,
    stride_state_k: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_scale_s: tl.constexpr,
    stride_scale_h: tl.constexpr,
    stride_scale_v: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_PACKED_INPUT: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_PER_TOKEN_STATE_INDICES: tl.constexpr,
    USE_SPEC_DECODING: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_3D_GRID: tl.constexpr,
):
    i_v = tl.program_id(0)
    if USE_3D_GRID:
        i_hv = tl.program_id(1)
        i_n = tl.program_id(2)
    else:
        i_nh = tl.program_id(1)
        i_n = i_nh // HV
        i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    if USE_PACKED_INPUT:
        i_b = tl.zeros([], dtype=tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        sequence_length = eos - bos
    else:
        i_b = i_n.to(tl.int64)
        bos = tl.zeros([], dtype=tl.int64)
        sequence_length = T_total

    if sequence_length <= 0:
        return

    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V
    o_base = o + i_b * stride_o_b + i_hv * stride_o_h + o_v * stride_o_v

    if USE_STATE_INDICES:
        initial_token_offset = tl.zeros([], dtype=tl.int64)
        if USE_SPEC_DECODING:
            initial_token_offset = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
        initial_state_index = tl.load(
            state_indices
            + i_n.to(tl.int64) * stride_indices_seq
            + initial_token_offset * stride_indices_tok
        ).to(tl.int64)
        if initial_state_index < 0:
            zeros_o = tl.zeros([BV], dtype=o.dtype.element_ty)
            for token_offset in range(0, sequence_length):
                i_t = (bos + token_offset).to(tl.int64)
                tl.store(o_base + i_t * stride_o_t, zeros_o, mask=mask_v)
            return
    else:
        initial_state_index = i_n.to(tl.int64)

    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    mask_state = mask_k[:, None] & mask_v[None, :]
    initial_state_offsets = (
        initial_state_index * stride_state_s
        + i_hv * stride_state_h
        + o_k[:, None] * stride_state_k
        + o_v[None, :] * stride_state_v
    )
    initial_scale_offsets = (
        initial_state_index * stride_scale_s
        + i_hv * stride_scale_h
        + o_v * stride_scale_v
    )
    state_acc = _load_dynamic_fp8_state(
        state_fp8,
        state_scale,
        initial_state_offsets,
        initial_scale_offsets,
        mask_state,
        mask_v,
    )

    q_base = q + i_b * stride_q_b + i_h * stride_q_h + o_k * stride_q_k
    k_base = k + i_b * stride_k_b + i_h * stride_k_h + o_k * stride_k_k
    v_base = v + i_b * stride_v_b + i_hv * stride_v_h + o_v * stride_v_v
    g_base = g + i_b * stride_g_b + i_hv * stride_g_h
    beta_base = beta + i_b * stride_beta_b + i_hv * stride_beta_h

    for token_offset in tl.range(
        0, sequence_length, loop_unroll_factor=1, num_stages=2
    ):
        i_t = (bos + token_offset).to(tl.int64)

        b_q = tl.load(q_base + i_t * stride_q_t, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(k_base + i_t * stride_k_t, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(v_base + i_t * stride_v_t, mask=mask_v, other=0.0).to(tl.float32)
        if USE_QK_L2NORM:
            b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q, axis=0) + 1.0e-6) * scale)
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=0) + 1.0e-6)
        else:
            b_q = b_q * scale

        decay = tl.math.exp2(tl.load(g_base + i_t * stride_g_t).to(tl.float32) * _LOG2E)
        beta_val = tl.load(beta_base + i_t * stride_beta_t).to(tl.float32)

        state_acc = state_acc * decay
        residual = (b_v - tl.sum(state_acc * b_k[:, None], axis=0)) * beta_val
        state_acc = tl.fma(b_k[:, None], residual[None, :], state_acc)
        b_o = tl.sum(state_acc * b_q[:, None], axis=0)

        tl.store(o_base + i_t * stride_o_t, b_o.to(o.dtype.element_ty), mask=mask_v)

        if USE_PER_TOKEN_STATE_INDICES:
            out_idx = tl.load(
                state_indices
                + i_n.to(tl.int64) * stride_indices_seq
                + token_offset.to(tl.int64) * stride_indices_tok
            ).to(tl.int64)
            out_valid = out_idx >= 0
            safe_out = tl.where(out_valid, out_idx, 0)
            out_state_offs = (
                safe_out * stride_state_s
                + i_hv * stride_state_h
                + o_k[:, None] * stride_state_k
                + o_v[None, :] * stride_state_v
            )
            out_scale_offs = (
                safe_out * stride_scale_s + i_hv * stride_scale_h + o_v * stride_scale_v
            )
            _store_dynamic_fp8_state(
                state_acc,
                state_fp8,
                state_scale,
                out_state_offs,
                out_scale_offs,
                mask_state & out_valid,
                mask_v & out_valid,
            )

    if not USE_PER_TOKEN_STATE_INDICES:
        _store_dynamic_fp8_state(
            state_acc,
            state_fp8,
            state_scale,
            initial_state_offsets,
            initial_scale_offsets,
            mask_state,
            mask_v,
        )


def _convert_state(
    state: torch.Tensor,
    state_fp8: torch.Tensor,
    state_scale: torch.Tensor,
    *,
    quantize: bool,
    state_indices: torch.Tensor | None = None,
) -> None:
    S, HV, K, V = state.shape
    use_3d_grid = S * HV > 65535
    grid = (
        (triton.cdiv(V, _STATE_BLOCK_V), HV, S)
        if use_3d_grid
        else (triton.cdiv(V, _STATE_BLOCK_V), S * HV)
    )
    _convert_state_kernel[grid](
        state,
        state_fp8,
        state_scale,
        state_indices,
        stride_indices=0 if state_indices is None else state_indices.stride(0),
        K=K,
        V=V,
        HV=HV,
        BK=triton.next_power_of_2(K),
        BV=_STATE_BLOCK_V,
        QUANTIZE=quantize,
        USE_STATE_INDICES=state_indices is not None,
        USE_3D_GRID=use_3d_grid,
        USE_INT64_OFFSETS=state_indices is not None
        or max(state.numel(), state_fp8.numel()) >= 2**31,
        num_warps=4,
        num_stages=1,
    )


def quantize_gdn_state_fp8(
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize a contiguous GDN state per V channel.

    Returns the native FP8 E4M3 state and an FP32 scale tensor with shape
    ``[S, HV, V]``. Each scale covers the K elements in one state channel.
    """
    if state.ndim != 4 or not state.is_contiguous():
        raise ValueError("state must be a contiguous [S, HV, K, V] tensor")
    if not hasattr(torch, "float8_e4m3fn"):  # ops-lint: ignore[NO_DYNAMIC_ATTR]
        raise RuntimeError("FP8 E4M3 is not available")

    S, HV, _, V = state.shape
    state_fp8 = torch.empty(state.shape, device=state.device, dtype=torch.float8_e4m3fn)
    state_scale = torch.empty((S, HV, V), device=state.device, dtype=torch.float32)
    _convert_state(state, state_fp8, state_scale, quantize=True)
    return state_fp8, state_scale


def dequantize_gdn_state_fp8(
    state_fp8: torch.Tensor,
    state_scale: torch.Tensor,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize a per-channel scaled native FP8 E4M3 GDN state."""
    if state_fp8.ndim != 4 or not state_fp8.is_contiguous():
        raise ValueError("state_fp8 must be a contiguous [S, HV, K, V] tensor")
    S, HV, _, V = state_fp8.shape
    if (
        state_scale.dtype != torch.float32
        or not state_scale.is_contiguous()
        or state_scale.shape != (S, HV, V)
    ):
        raise ValueError("state_scale must be contiguous FP32 with shape [S, HV, V]")
    state = torch.empty(state_fp8.shape, device=state_fp8.device, dtype=output_dtype)
    _convert_state(state, state_fp8, state_scale, quantize=False)
    return state


def _launch_cached(
    kernel_fn,
    cache_key: tuple[object, ...],
    grid: tuple[int, int, int],
    args: tuple[object, ...],
    device: torch.device,
    num_warps: int,
    num_stages: int,
) -> None:
    full_key = (*cache_key, num_warps, num_stages)
    with _COMPILED_CACHE_LOCK:
        compiled = _COMPILED_CACHE.get(full_key)
        if compiled is not None:
            _COMPILED_CACHE.move_to_end(full_key)
    if compiled is not None:
        if (
            device.index is not None
            and torch_device_fn.current_device() != device.index
        ):
            with torch_device_fn.device(device):
                compiled[grid](*args)
        else:
            compiled[grid](*args)
        return
    with torch_device_fn.device(device):
        compiled = kernel_fn[grid](*args, num_warps=num_warps, num_stages=num_stages)
    _cache_put(full_key, compiled)


def _validate_gdn_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state_fp8: torch.Tensor,
    state_scale: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    ssm_state_indices: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor | None,
) -> tuple[int, int, int, int, int, int, int, bool, bool, int, int]:
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError("q/k/v must be 4D and q/k must have matching shapes")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("q/k/v must use float16 or bfloat16 activations")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q/k/v must use the same dtype")

    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if v.shape[:2] != (B, T) or HV % H != 0:
        raise ValueError("v must share B/T with q and HV must be divisible by H")

    use_packed_input = cu_seqlens is not None
    N = B if cu_seqlens is None else cu_seqlens.numel() - 1
    if use_packed_input and B != 1:
        raise ValueError("packed input requires shape [1, total_tokens, ...]")

    if state_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError("state_fp8 must have dtype torch.float8_e4m3fn")
    if not state_fp8.is_contiguous() or state_fp8.shape[1:] != (HV, K, V):
        raise ValueError("state_fp8 must be contiguous with shape [S, HV, K, V]")
    if (
        state_scale.dtype != torch.float32
        or not state_scale.is_contiguous()
        or state_scale.shape != (state_fp8.shape[0], HV, V)
    ):
        raise ValueError("state_scale must be contiguous FP32 with shape [S, HV, V]")

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
        use_per_token_state_indices = False
    else:
        if ssm_state_indices.device != q.device or ssm_state_indices.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("ssm_state_indices must be an integer tensor on q.device")
        if ssm_state_indices.ndim not in (1, 2):
            raise ValueError("ssm_state_indices must be a 1D or 2D tensor")
        if ssm_state_indices.shape[0] != N:
            raise ValueError("ssm_state_indices must contain one row per sequence")
        use_per_token_state_indices = ssm_state_indices.ndim == 2
        stride_indices_seq = ssm_state_indices.stride(0)
        stride_indices_tok = (
            ssm_state_indices.stride(1) if use_per_token_state_indices else 0
        )

    if num_accepted_tokens is not None:
        if ssm_state_indices is None or ssm_state_indices.ndim != 2:
            raise ValueError(
                "num_accepted_tokens requires 2D per-token ssm_state_indices"
            )
        if (
            num_accepted_tokens.device != q.device
            or num_accepted_tokens.dtype not in (torch.int32, torch.int64)
            or not num_accepted_tokens.is_contiguous()
            or num_accepted_tokens.shape != (N,)
        ):
            raise ValueError(
                "num_accepted_tokens must be a contiguous integer tensor "
                "with shape [N] on q.device"
            )

    return (
        B,
        T,
        H,
        K,
        HV,
        V,
        N,
        use_packed_input,
        use_per_token_state_indices,
        stride_indices_seq,
        stride_indices_tok,
    )


def gdn_w8a16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    state_fp8: torch.Tensor,
    state_scale: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    max_sequence_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run recurrent GDN with dynamically scaled FP8 state.

    Packed inputs use shape ``[1, total_tokens, H, K]`` and ``cu_seqlens``
    describes each variable-length sequence. Non-packed inputs use shape
    ``[N, T, H, K]``. Decode dispatches to a scale-normalized FP16-state kernel
    for K=V=128 with QK L2 norm (N * HV > 8) or an FP32 folded-decay kernel for
    tiny-batch decode and general shapes. Non-speculative K=V=128 prefill uses
    a single-launch fused Tensor-Core chunked kernel with direct FP8 state I/O.
    ``initial_state`` is represented by ``state_fp8`` and its per-V-channel
    ``state_scale``; both tensors are always updated in-place and returned with
    the output. During speculative decoding, ``num_accepted_tokens`` selects the
    initial state slot for each sequence, and each candidate token writes both
    its FP8 state and scale to the matching slot in ``ssm_state_indices``.
    Packed decode callers may pass ``max_sequence_length=1`` to select the
    single-token fast path without synchronizing ``cu_seqlens`` back to CPU.
    """
    (
        B,
        T,
        H,
        K,
        HV,
        V,
        N,
        use_packed_input,
        use_per_token_state_indices,
        stride_indices_seq,
        stride_indices_tok,
    ) = _validate_gdn_inputs(
        q,
        k,
        v,
        state_fp8,
        state_scale,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
    )

    if T == 0 or N == 0:
        return (
            torch.empty((B, T, HV, V), device=q.device, dtype=q.dtype),
            state_fp8,
            state_scale,
        )

    o = torch.empty((B, T, HV, V), device=q.device, dtype=q.dtype)
    q_s = q.stride()
    k_s = k.stride()
    v_s = v.stride()
    g_s = g.stride()
    beta_s = beta.stride()
    o_s = o.stride()
    st_s = state_fp8.stride()
    sc_s = state_scale.stride()
    use_state_indices = ssm_state_indices is not None
    use_spec_decoding = num_accepted_tokens is not None
    use_3d_grid = N * HV > 65535

    dtypes_key = (
        q.device,
        q.dtype,
        g.dtype,
        beta.dtype,
        None if cu_seqlens is None else cu_seqlens.dtype,
        None if ssm_state_indices is None else ssm_state_indices.dtype,
        None if num_accepted_tokens is None else num_accepted_tokens.dtype,
    )
    align_key = (
        (q.data_ptr() & 15) == 0,
        (k.data_ptr() & 15) == 0,
        (v.data_ptr() & 15) == 0,
        (g.data_ptr() & 15) == 0,
        (beta.data_ptr() & 15) == 0,
        (o.data_ptr() & 15) == 0,
        (state_fp8.data_ptr() & 15) == 0,
        (state_scale.data_ptr() & 15) == 0,
        cu_seqlens is None or (cu_seqlens.data_ptr() & 15) == 0,
        ssm_state_indices is None or (ssm_state_indices.data_ptr() & 15) == 0,
        num_accepted_tokens is None or (num_accepted_tokens.data_ptr() & 15) == 0,
    )

    if (
        state_fp8.is_contiguous()
        and state_fp8.numel() < 2147483648
        and state_scale.is_contiguous()
        and state_scale.numel() < 2147483648
        and q.is_contiguous()
        and q.numel() < 2147483648
        and k.is_contiguous()
        and v.is_contiguous()
        and v.numel() < 2147483648
        and g.is_contiguous()
        and beta.is_contiguous()
    ):
        use_int64 = False
    else:
        use_int64 = not (
            _tensor_offsets_fit_int32(state_fp8)
            and _tensor_offsets_fit_int32(state_scale)
            and _tensor_offsets_fit_int32(q)
            and _tensor_offsets_fit_int32(k)
            and _tensor_offsets_fit_int32(v)
            and _tensor_offsets_fit_int32(g)
            and _tensor_offsets_fit_int32(beta)
            and _tensor_offsets_fit_int32(o)
        )

    single_token_per_sequence = max_sequence_length == 1 if use_packed_input else T == 1
    if single_token_per_sequence:
        # Zero unused strides so varying packed N/T never triggers JIT recompilation.
        if use_packed_input:
            dq_s = (0, q_s[1], q_s[2], q_s[3])
            dk_s = (0, k_s[1], k_s[2], k_s[3])
            dv_s = (0, v_s[1], v_s[2], v_s[3])
            dg_s = (0, g_s[1], g_s[2])
            db_s = (0, beta_s[1], beta_s[2])
            do_s = (0, o_s[1], o_s[2], o_s[3])
        else:
            dq_s = (q_s[0], 0, q_s[2], q_s[3])
            dk_s = (k_s[0], 0, k_s[2], k_s[3])
            dv_s = (v_s[0], 0, v_s[2], v_s[3])
            dg_s = (g_s[0], 0, g_s[2])
            db_s = (beta_s[0], 0, beta_s[2])
            do_s = (o_s[0], 0, o_s[2], o_s[3])

        if (
            K == 128
            and V == 128
            and _USE_TLE_DECODE
            and q.is_cuda
            and not (N * HV >= 320 and use_qk_l2norm_in_kernel)
        ):
            if N <= 2:
                bv, enc2d, sk, sv = 32, _ENC_TLE_32_NW2, _SK_32_NW2, _SV_32_NW2
            else:
                bv, enc2d, sk, sv = 64, _ENC_TLE_64_NW2, _SK_64_NW2, _SV_64_NW2
            num_v_tiles = 128 // bv
            grid = (num_v_tiles, HV, N) if use_3d_grid else (num_v_tiles, N * HV, 1)
            constexprs = (
                *dq_s,
                *dk_s,
                *dv_s,
                *dg_s,
                *db_s,
                *do_s,
                *st_s,
                *sc_s,
                stride_indices_seq,
                stride_indices_tok,
                H,
                HV,
                128,
                128,
                bv,
                enc2d,
                sk,
                sv,
                use_packed_input,
                use_state_indices,
                use_spec_decoding,
                use_qk_l2norm_in_kernel,
                use_3d_grid,
                use_int64,
                True,
            )
            args = (
                q,
                k,
                v,
                g,
                beta,
                o,
                state_fp8,
                state_scale,
                cu_seqlens,
                ssm_state_indices,
                num_accepted_tokens,
                float(scale),
                1,
                *constexprs,
            )
            _launch_cached(
                _gdn_decode_tle_w8a16_fp8_kernel,
                ("decode_tle", dtypes_key, align_key, constexprs),
                grid,
                args,
                q.device,
                num_warps=2,
                num_stages=1,
            )
            return o, state_fp8, state_scale

        if K == 128 and V == 128 and use_qk_l2norm_in_kernel and N * HV > 8:
            use_cuda_fast = _USE_TLE_DECODE and q.is_cuda
            if use_cuda_fast and 320 <= N * HV < 16384:
                bv, nw, use_enc = 64, 2, True
                enc2d, sk, sv = _ENC_TLE_64_NW2, _SK_64_NW2, _SV_64_NW2
            else:
                bv = 64 if N >= 64 else 32
                nw, use_enc, enc2d, sk, sv = 1, False, None, None, None
            num_v_tiles = 128 // bv
            grid = (num_v_tiles, HV, N) if use_3d_grid else (num_v_tiles, N * HV, 1)
            constexprs = (
                *dq_s,
                *dk_s,
                *dv_s,
                *dg_s,
                *db_s,
                *do_s,
                *st_s,
                *sc_s,
                stride_indices_seq,
                stride_indices_tok,
                H,
                HV,
                128,
                128,
                bv,
                use_packed_input,
                use_state_indices,
                use_spec_decoding,
                use_3d_grid,
                use_int64,
                use_cuda_fast,
                use_enc,
                enc2d,
                sk,
                sv,
            )
            args = (
                q,
                k,
                v,
                g,
                beta,
                o,
                state_fp8,
                state_scale,
                cu_seqlens,
                ssm_state_indices,
                num_accepted_tokens,
                float(scale),
                *constexprs,
            )
            _launch_cached(
                _gdn_decode_fp16_state_w8a16_fp8_kernel,
                ("decode_fp16", dtypes_key, align_key, constexprs),
                grid,
                args,
                q.device,
                num_warps=nw,
                num_stages=1,
            )
            return o, state_fp8, state_scale

        bk = triton.next_power_of_2(K)
        bv = (
            4
            if (N * HV <= 8 and K == 128 and V == 128)
            else min(_STATE_BLOCK_V, triton.next_power_of_2(V))
        )
        num_v_tiles = triton.cdiv(V, bv)
        grid = (num_v_tiles, HV, N) if use_3d_grid else (num_v_tiles, N * HV, 1)
        constexprs = (
            *dq_s,
            *dk_s,
            *dv_s,
            *dg_s,
            *db_s,
            *do_s,
            *st_s,
            *sc_s,
            stride_indices_seq,
            stride_indices_tok,
            H,
            HV,
            K,
            V,
            bk,
            bv,
            use_packed_input,
            use_state_indices,
            use_spec_decoding,
            use_qk_l2norm_in_kernel,
            use_3d_grid,
            use_int64,
        )
        args = (
            q,
            k,
            v,
            g,
            beta,
            o,
            state_fp8,
            state_scale,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            float(scale),
            *constexprs,
        )
        _launch_cached(
            _gdn_decode_fp32_state_w8a16_fp8_kernel,
            ("decode_fp32", dtypes_key, align_key, constexprs),
            grid,
            args,
            q.device,
            num_warps=1,
            num_stages=1,
        )
        return o, state_fp8, state_scale

    if use_packed_input:
        average_sequence_length = (
            max_sequence_length if max_sequence_length is not None else T // N
        )
        batch_strides = (0, 0, 0, 0, 0, 0)
    else:
        average_sequence_length = T
        batch_strides = (q_s[0], k_s[0], v_s[0], g_s[0], beta_s[0], o_s[0])

    use_fused_chunk = (
        not use_per_token_state_indices
        and not use_spec_decoding
        and K == 128
        and V == 128
        and average_sequence_length >= 4
    )
    if use_fused_chunk:
        if (average_sequence_length >= 24 and N >= 8) or (
            average_sequence_length >= 192 and N * HV >= 12
        ):
            bt, bv, num_stages = 32, 64, 1
        elif N * HV >= 64:
            bt, bv, num_stages = 16, 64, 1
        else:
            bt, bv, num_stages = 16, 32, 2
        num_v_tiles = 128 // bv
        grid = (num_v_tiles, HV, N) if use_3d_grid else (num_v_tiles, N * HV, 1)
        constexprs = (
            q_s[1],
            q_s[2],
            q_s[3],
            k_s[1],
            k_s[2],
            k_s[3],
            v_s[1],
            v_s[2],
            v_s[3],
            g_s[1],
            g_s[2],
            beta_s[1],
            beta_s[2],
            o_s[1],
            o_s[2],
            o_s[3],
            *st_s,
            *sc_s,
            stride_indices_seq,
            H,
            HV,
            128,
            128,
            bt,
            bv,
            use_packed_input,
            use_state_indices,
            use_qk_l2norm_in_kernel,
            use_3d_grid,
        )
        args = (
            q,
            k,
            v,
            g,
            beta,
            o,
            state_fp8,
            state_scale,
            cu_seqlens,
            ssm_state_indices,
            float(scale),
            T,
            *batch_strides,
            *constexprs,
        )
        _launch_cached(
            _gdn_fused_chunk_w8a16_fp8_kernel,
            ("chunk", dtypes_key, align_key, constexprs, num_stages),
            grid,
            args,
            q.device,
            num_warps=4,
            num_stages=num_stages,
        )
        return o, state_fp8, state_scale

    if (
        not use_per_token_state_indices
        and not use_spec_decoding
        and K == 128
        and V == 128
        and _USE_TLE_DECODE
        and q.is_cuda
    ):
        if use_packed_input:
            dq_s = (0, q_s[1], q_s[2], q_s[3])
            dk_s = (0, k_s[1], k_s[2], k_s[3])
            dv_s = (0, v_s[1], v_s[2], v_s[3])
            dg_s = (0, g_s[1], g_s[2])
            db_s = (0, beta_s[1], beta_s[2])
            do_s = (0, o_s[1], o_s[2], o_s[3])
        else:
            dq_s = q_s
            dk_s = k_s
            dv_s = v_s
            dg_s = g_s
            db_s = beta_s
            do_s = o_s
        if N == 1:
            bv, enc2d, sk, sv = 32, _ENC_TLE_32_NW2, _SK_32_NW2, _SV_32_NW2
        else:
            bv, enc2d, sk, sv = 64, _ENC_TLE_64_NW2, _SK_64_NW2, _SV_64_NW2
        num_v_tiles = 128 // bv
        grid = (num_v_tiles, HV, N) if use_3d_grid else (num_v_tiles, N * HV, 1)
        constexprs = (
            *dq_s,
            *dk_s,
            *dv_s,
            *dg_s,
            *db_s,
            *do_s,
            *st_s,
            *sc_s,
            stride_indices_seq,
            stride_indices_tok,
            H,
            HV,
            128,
            128,
            bv,
            enc2d,
            sk,
            sv,
            use_packed_input,
            use_state_indices,
            False,
            use_qk_l2norm_in_kernel,
            use_3d_grid,
            use_int64,
            False,
        )
        args = (
            q,
            k,
            v,
            g,
            beta,
            o,
            state_fp8,
            state_scale,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            float(scale),
            T,
            *constexprs,
        )
        _launch_cached(
            _gdn_decode_tle_w8a16_fp8_kernel,
            ("seq_tle", dtypes_key, align_key, constexprs),
            grid,
            args,
            q.device,
            num_warps=2,
            num_stages=1,
        )
        return o, state_fp8, state_scale

    bk = triton.next_power_of_2(K)
    bv = (
        8
        if (N == 1 and K == 128 and V == 128)
        else min(_STATE_BLOCK_V, triton.next_power_of_2(V))
    )
    num_v_tiles = triton.cdiv(V, bv)
    grid = (num_v_tiles, HV, N) if use_3d_grid else (num_v_tiles, N * HV, 1)
    constexprs = (
        q_s[1],
        q_s[2],
        q_s[3],
        k_s[1],
        k_s[2],
        k_s[3],
        v_s[1],
        v_s[2],
        v_s[3],
        g_s[1],
        g_s[2],
        beta_s[1],
        beta_s[2],
        o_s[1],
        o_s[2],
        o_s[3],
        *st_s,
        *sc_s,
        stride_indices_seq,
        stride_indices_tok,
        H,
        HV,
        K,
        V,
        bk,
        bv,
        use_packed_input,
        use_state_indices,
        use_per_token_state_indices,
        use_spec_decoding,
        use_qk_l2norm_in_kernel,
        use_3d_grid,
    )
    args = (
        q,
        k,
        v,
        g,
        beta,
        o,
        state_fp8,
        state_scale,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        float(scale),
        T,
        *batch_strides,
        *constexprs,
    )
    _launch_cached(
        _gdn_sequence_w8a16_fp8_kernel,
        ("seq", dtypes_key, align_key, constexprs),
        grid,
        args,
        q.device,
        num_warps=1,
        num_stages=2,
    )
    return o, state_fp8, state_scale
