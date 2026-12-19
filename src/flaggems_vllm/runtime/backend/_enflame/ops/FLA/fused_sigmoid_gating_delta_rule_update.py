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

import logging
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INDEX_DTYPES = (torch.int32, torch.int64)
_MAX_INT32 = 0x7FFFFFFF


@libentry()
@triton.jit(do_not_specialize=["N", "T", "pool", "indices_width"])
def _nv_gdn_update_kernel(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    N: tl.int64,
    T: tl.int64,
    pool: tl.int64,
    indices_width: tl.int64,
    META: tl.constexpr,
):
    H: tl.constexpr = META[0]
    HV: tl.constexpr = META[1]
    K: tl.constexpr = META[2]
    V: tl.constexpr = META[3]
    BK: tl.constexpr = META[4]
    BV: tl.constexpr = META[5]
    sq0: tl.constexpr = META[6]
    sq1: tl.constexpr = META[7]
    sq2: tl.constexpr = META[8]
    sq3: tl.constexpr = META[9]
    sk0: tl.constexpr = META[10]
    sk1: tl.constexpr = META[11]
    sk2: tl.constexpr = META[12]
    sk3: tl.constexpr = META[13]
    sv0: tl.constexpr = META[14]
    sv1: tl.constexpr = META[15]
    sv2: tl.constexpr = META[16]
    sv3: tl.constexpr = META[17]
    sa0: tl.constexpr = META[18]
    sa1: tl.constexpr = META[19]
    sa2: tl.constexpr = META[20]
    sa3: tl.constexpr = META[21]
    sb0: tl.constexpr = META[22]
    sb1: tl.constexpr = META[23]
    sb2: tl.constexpr = META[24]
    sA0: tl.constexpr = META[25]
    sdt0: tl.constexpr = META[26]
    sdt1: tl.constexpr = META[27]
    ss0: tl.constexpr = META[28]
    ss1: tl.constexpr = META[29]
    ss2: tl.constexpr = META[30]
    ss3: tl.constexpr = META[31]
    stride_cu: tl.constexpr = META[32]
    stride_indices_seq: tl.constexpr = META[33]
    stride_indices_tok: tl.constexpr = META[34]
    stride_accepted: tl.constexpr = META[35]
    beta: tl.constexpr = META[36]
    inv_beta: tl.constexpr = META[37]
    threshold: tl.constexpr = META[38]
    scale: tl.constexpr = META[39]
    USE_INITIAL_STATE: tl.constexpr = META[40]
    INPLACE_FINAL_STATE: tl.constexpr = META[41]
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr = META[42]
    IS_VARLEN: tl.constexpr = META[43]
    IS_CONTINUOUS_BATCHING: tl.constexpr = META[44]
    IS_STATE_TABLE: tl.constexpr = META[45]
    IS_SPEC_DECODING: tl.constexpr = META[46]
    IS_KDA: tl.constexpr = META[47]
    UNIT_BETA: tl.constexpr = META[48]
    TOKEN_MAJOR_UNINDEXED_H0: tl.constexpr = META[49]
    GRID_I32: tl.constexpr = META[50]

    nv: tl.constexpr = (V + BV - 1) // BV
    if GRID_I32:
        pid32 = tl.program_id(0)
        i_v = (pid32 % nv).to(tl.int64)
        i_nh32 = pid32 // nv
        i_n = (i_nh32 // HV).to(tl.int64)
        i_hv32 = i_nh32 % HV
        i_hv = i_hv32.to(tl.int64)
        i_h = (i_hv32 // (HV // H)).to(tl.int64)
    else:
        pid = tl.program_id(0).to(tl.int64)
        i_v = pid % nv
        i_nh = pid // nv
        i_n = i_nh // HV
        i_hv = i_nh % HV
        i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n * stride_cu).to(tl.int64)
        eos = tl.load(cu_seqlens + (i_n + 1) * stride_cu).to(tl.int64)
        seq_len = eos - bos
        batch = tl.zeros([], dtype=tl.int64)
        tok0 = bos
        global_tok0 = bos
    else:
        seq_len = T
        batch = i_n
        tok0 = tl.zeros([], dtype=tl.int64)
        global_tok0 = i_n * T

    if seq_len <= 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    base_o = o + (global_tok0 * HV + i_hv) * V
    final_state_stride: tl.constexpr = HV * V * K
    state_sub_offsets = i_hv * ss1 + o_v[:, None] * ss2 + o_k[None, :] * ss3

    state_idx = i_n
    valid = True
    if IS_CONTINUOUS_BATCHING:
        if IS_SPEC_DECODING:
            init_col = (
                tl.load(num_accepted_tokens + i_n * stride_accepted).to(tl.int64) - 1
            )
            col_ok = (init_col >= 0) & (init_col < indices_width)
            state_idx = tl.load(
                ssm_state_indices
                + i_n * stride_indices_seq
                + init_col * stride_indices_tok,
                mask=col_ok,
                other=0,
            ).to(tl.int64)
            valid = col_ok & (state_idx > 0) & (state_idx < pool)
        else:
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(
                tl.int64
            )
            valid = (state_idx > 0) & (state_idx < pool)
    elif TOKEN_MAJOR_UNINDEXED_H0:
        state_idx = global_tok0

    if not valid:
        zero_o = tl.zeros([BV], dtype=o.dtype.element_ty)
        for i_t in range(0, seq_len):
            tl.store(base_o + o_v, zero_o, mask=mask_v)
            if not INPLACE_FINAL_STATE:
                zero_h = tl.zeros([BV, BK], dtype=ht.dtype.element_ty)
                p_ht_zero = (
                    ht
                    + (global_tok0 + i_t) * final_state_stride
                    + i_hv * (V * K)
                    + o_v[:, None] * K
                    + o_k[None, :]
                )
                tl.store(p_ht_zero, zero_h, mask=mask_h)
            base_o += HV * V
        return

    if USE_INITIAL_STATE:
        p_h0 = h0 + state_idx * ss0 + state_sub_offsets
        b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)
    else:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)

    neg_A = -tl.exp(tl.load(A_log + i_hv * sA0).to(tl.float32))
    if not IS_KDA:
        dt_bias_val = tl.load(dt_bias + i_hv * sdt0).to(tl.float32)
    else:
        dt_bias_val = tl.load(
            dt_bias + i_hv * sdt0 + o_k * sdt1, mask=mask_k, other=0.0
        ).to(tl.float32)

    base_q = q + batch * sq0 + tok0 * sq1 + i_h * sq2
    base_k = k + batch * sk0 + tok0 * sk1 + i_h * sk2
    base_v = v + batch * sv0 + tok0 * sv1 + i_hv * sv2
    p_b = b + batch * sb0 + tok0 * sb1 + i_hv * sb2
    base_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2

    if seq_len == 1:
        q_off = o_k if sq3 == 1 else o_k.to(tl.int64) * sq3
        k_off = o_k if sk3 == 1 else o_k.to(tl.int64) * sk3
        v_off = o_v if sv3 == 1 else o_v.to(tl.int64) * sv3
        b_q = tl.load(base_q + q_off, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(base_k + k_off, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(base_v + v_off, mask=mask_v, other=0.0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)
        if not IS_KDA:
            a_val = tl.load(base_a).to(tl.float32)
        else:
            a_off = o_k if sa3 == 1 else o_k.to(tl.int64) * sa3
            a_val = tl.load(base_a + a_off, mask=mask_k, other=0.0).to(tl.float32)

        x = a_val + dt_bias_val
        if UNIT_BETA:
            xc = tl.minimum(x, threshold)
            m_sp = tl.maximum(xc, 0.0)
            sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
            softplus_x = tl.where(x <= threshold, sp_val, x)
        else:
            bx = beta * x
            bxc = tl.minimum(bx, threshold)
            m_sp = tl.maximum(bxc, 0.0)
            sp_val = inv_beta * (m_sp + tl.log(tl.exp(-m_sp) + tl.exp(bxc - m_sp)))
            softplus_x = tl.where(bx <= threshold, sp_val, x)
        b_g = neg_A * softplus_x
        b_beta = tl.sigmoid(b_b)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)
        b_q = b_q * scale

        if not IS_KDA:
            b_h *= tl.exp(b_g)
        else:
            b_h *= tl.exp(b_g)[None, :]

        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(base_o + o_v, b_o.to(o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            if IS_STATE_TABLE:
                final_state_idx = tl.load(
                    ssm_state_indices + i_n * stride_indices_seq
                ).to(tl.int64)
                if (final_state_idx > 0) & (final_state_idx < pool):
                    p_ht = ht + final_state_idx * ss0 + state_sub_offsets
                    tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mask_h)
            else:
                p_ht = ht + state_idx * ss0 + state_sub_offsets
                tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = (
                ht
                + global_tok0 * final_state_stride
                + i_hv * (V * K)
                + o_v[:, None] * K
                + o_k[None, :]
            )
            tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mask_h)
    else:
        for i_t in range(0, seq_len):
            t_idx = tok0 + i_t
            q_off = o_k if sq3 == 1 else o_k.to(tl.int64) * sq3
            k_off = o_k if sk3 == 1 else o_k.to(tl.int64) * sk3
            v_off = o_v if sv3 == 1 else o_v.to(tl.int64) * sv3
            cur_q = q + batch * sq0 + t_idx * sq1 + i_h * sq2
            cur_k = k + batch * sk0 + t_idx * sk1 + i_h * sk2
            cur_v = v + batch * sv0 + t_idx * sv1 + i_hv * sv2
            cur_b = b + batch * sb0 + t_idx * sb1 + i_hv * sb2
            cur_a = a + batch * sa0 + t_idx * sa1 + i_hv * sa2
            cur_o = o + ((global_tok0 + i_t) * HV + i_hv) * V
            b_q = tl.load(cur_q + q_off, mask=mask_k, other=0.0).to(tl.float32)
            b_k = tl.load(cur_k + k_off, mask=mask_k, other=0.0).to(tl.float32)
            b_v = tl.load(cur_v + v_off, mask=mask_v, other=0.0).to(tl.float32)
            b_b = tl.load(cur_b).to(tl.float32)

            if not IS_KDA:
                a_val = tl.load(cur_a).to(tl.float32)
            else:
                a_off = o_k if sa3 == 1 else o_k.to(tl.int64) * sa3
                a_val = tl.load(cur_a + a_off, mask=mask_k, other=0.0).to(tl.float32)

            x = a_val + dt_bias_val
            if UNIT_BETA:
                xc = tl.minimum(x, threshold)
                m_sp = tl.maximum(xc, 0.0)
                sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
                softplus_x = tl.where(x <= threshold, sp_val, x)
            else:
                bx = beta * x
                bxc = tl.minimum(bx, threshold)
                m_sp = tl.maximum(bxc, 0.0)
                sp_val = inv_beta * (m_sp + tl.log(tl.exp(-m_sp) + tl.exp(bxc - m_sp)))
                softplus_x = tl.where(bx <= threshold, sp_val, x)
            b_g = neg_A * softplus_x
            b_beta = tl.sigmoid(b_b)

            if USE_QK_L2NORM_IN_KERNEL:
                b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)
                b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)
            b_q = b_q * scale

            if not IS_KDA:
                b_h *= tl.exp(b_g)
            else:
                b_h *= tl.exp(b_g)[None, :]

            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= b_beta
            b_h += b_v[:, None] * b_k[None, :]
            b_o = tl.sum(b_h * b_q[None, :], 1)
            tl.store(cur_o + o_v, b_o.to(o.dtype.element_ty), mask=mask_v)

            if INPLACE_FINAL_STATE:
                if IS_STATE_TABLE:
                    col_in_bounds = i_t < indices_width
                    final_state_idx = tl.load(
                        ssm_state_indices
                        + i_n * stride_indices_seq
                        + i_t * stride_indices_tok,
                        mask=col_in_bounds,
                        other=0,
                    ).to(tl.int64)
                    idx_valid = (
                        col_in_bounds & (final_state_idx > 0) & (final_state_idx < pool)
                    )
                    safe_idx = tl.where(idx_valid, final_state_idx, 0)
                    p_ht = ht + safe_idx * ss0 + state_sub_offsets
                    tl.store(
                        p_ht,
                        b_h.to(ht.dtype.element_ty),
                        mask=mask_h & idx_valid,
                    )
                else:
                    p_ht = ht + state_idx * ss0 + state_sub_offsets
                    tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mask_h)
            else:
                p_ht = (
                    ht
                    + (global_tok0 + i_t) * final_state_stride
                    + i_hv * (V * K)
                    + o_v[:, None] * K
                    + o_k[None, :]
                )
                tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mask_h)


def _select_launch_params(N: int, HV: int, V: int) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    if max_bv <= 8:
        return max_bv, 1, 1
    if N * HV <= 512:
        return min(max_bv, 8), 1, 1
    return min(max_bv, 16), 1, 1


def _check_non_overlapping_positive_strides(
    shape: tuple[int, ...], strides: tuple[int, ...], name: str
) -> None:
    if any(s <= 0 for s in strides):
        raise ValueError(f"`{name}` must have positive strides (got {strides}).")
    ordered = sorted((st, sz) for st, sz in zip(strides, shape) if sz > 1)
    max_offset = 0
    for stride, size in ordered:
        if stride <= max_offset:
            raise ValueError(
                f"`{name}` must not have overlapping strides "
                f"(got shape={shape}, stride={strides})."
            )
        max_offset += (size - 1) * stride


@lru_cache(maxsize=256, typed=True)
def _resolve_launch_plan(
    q_meta: tuple,
    k_meta: tuple,
    v_meta: tuple,
    A_meta: tuple,
    a_meta: tuple,
    b_meta: tuple,
    dt_meta: tuple,
    h0_meta: tuple | None,
    cu_meta: tuple | None,
    idx_meta: tuple | None,
    acc_meta: tuple | None,
    beta: float,
    threshold: float,
    scale: float | None,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    is_kda: bool,
) -> tuple:
    q_shape, q_strides, q_dtype, dev = q_meta
    k_shape, k_strides, k_dtype, k_dev = k_meta
    v_shape, v_strides, v_dtype, v_dev = v_meta
    A_shape, A_strides, A_dtype, A_dev = A_meta
    a_shape, a_strides, a_dtype, a_dev = a_meta
    b_shape, b_strides, b_dtype, b_dev = b_meta
    dt_shape, dt_strides, dt_dtype, dt_dev = dt_meta

    if len(q_shape) != 4 or k_shape != q_shape or len(v_shape) != 4:
        raise ValueError(
            "q and k must share 4D [B, T, H, K] shape and v must be 4D [B, T, HV, V]."
        )
    B, T, H, K = q_shape
    HV, V = v_shape[2], v_shape[3]
    if v_shape[0] != B or v_shape[1] != T:
        raise ValueError(
            f"v batch/token dimensions {v_shape[:2]} must match q/k {(B, T)}."
        )
    if min(H, HV, K, V) <= 0 or HV % H != 0:
        raise ValueError(
            f"Invalid head/feature dimensions: H={H}, HV={HV}, K={K}, V={V}."
        )
    if K > 256:
        raise NotImplementedError(
            f"fused_sigmoid_gating_delta_rule_update supports K <= 256 (got K={K})."
        )

    if q_dtype not in _FLOAT_DTYPES:
        raise NotImplementedError(
            f"Unsupported q dtype {q_dtype}; expected FP16, BF16, or FP32."
        )
    if k_dtype != q_dtype or v_dtype != q_dtype:
        raise ValueError("q, k, and v must share the same floating-point dtype.")
    if (
        A_dtype not in _FLOAT_DTYPES
        or a_dtype not in _FLOAT_DTYPES
        or b_dtype not in _FLOAT_DTYPES
        or dt_dtype not in _FLOAT_DTYPES
    ):
        raise NotImplementedError(
            "A_log, a, b, and dt_bias must be FP16, BF16, or FP32 tensors."
        )

    if (
        isinstance(beta, bool)
        or not isinstance(beta, (int, float))
        or not math.isfinite(beta)
        or beta <= 0.0
    ):
        raise ValueError(f"beta must be finite and positive (got {beta}).")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
    ):
        raise ValueError(f"threshold must be finite (got {threshold}).")
    beta_f = float(beta)
    threshold_f = float(threshold)
    if scale is None:
        scale_f = K**-0.5
    else:
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0.0
        ):
            raise ValueError(f"scale must be finite and positive (got {scale}).")
        scale_f = float(scale)

    if (
        k_dev != dev
        or v_dev != dev
        or A_dev != dev
        or a_dev != dev
        or b_dev != dev
        or dt_dev != dev
    ):
        raise ValueError("All input tensors must be on the same device.")

    if A_shape != (HV,):
        raise ValueError(f"A_log must have shape ({HV},), got {A_shape}.")

    if len(b_shape) == 3:
        if b_shape != (B, T, HV):
            raise ValueError(f"3D b must have shape {(B, T, HV)}, got {b_shape}.")
        sb0, sb1, sb2 = b_strides
    elif len(b_shape) == 2 and B == 1 and b_shape[0] >= T and b_shape[1] == HV:
        sb0, sb1, sb2 = 0, b_strides[0], b_strides[1]
    else:
        raise ValueError(
            f"b must have shape [B, T, HV] or [>=T, HV] (when B=1); got {b_shape}."
        )

    if not is_kda:
        if len(a_shape) == 3:
            if a_shape != (B, T, HV):
                raise ValueError(
                    f"3D a must have shape {(B, T, HV)} when is_kda=False, "
                    f"got {a_shape}."
                )
            sa0, sa1, sa2, sa3 = a_strides[0], a_strides[1], a_strides[2], 0
        elif len(a_shape) == 2 and B == 1 and a_shape[0] >= T and a_shape[1] == HV:
            sa0, sa1, sa2, sa3 = 0, a_strides[0], a_strides[1], 0
        else:
            raise ValueError(
                "a must have shape [B, T, HV] or [>=T, HV] (when B=1) "
                f"for is_kda=False; got {a_shape}."
            )
        if dt_shape != (HV,):
            raise ValueError(
                f"dt_bias must have shape ({HV},) when is_kda=False, got {dt_shape}."
            )
        sdt0, sdt1 = dt_strides[0], 0
    else:
        if len(a_shape) == 4:
            if a_shape != (B, T, HV, K):
                raise ValueError(
                    f"4D a must have shape {(B, T, HV, K)} when is_kda=True, "
                    f"got {a_shape}."
                )
            sa0, sa1, sa2, sa3 = a_strides
        elif (
            len(a_shape) == 3
            and B == 1
            and a_shape[0] >= T
            and a_shape[1] == HV
            and a_shape[2] == K
        ):
            sa0, sa1, sa2, sa3 = 0, a_strides[0], a_strides[1], a_strides[2]
        else:
            raise ValueError(
                "a must have shape [B, T, HV, K] or [>=T, HV, K] (when B=1) "
                f"for is_kda=True; got {a_shape}."
            )
        if dt_shape == (HV, K):
            sdt0, sdt1 = dt_strides[0], dt_strides[1]
        elif dt_shape == (HV * K,):
            sdt0, sdt1 = K * dt_strides[0], dt_strides[0]
        else:
            raise ValueError(
                f"dt_bias must have shape ({HV * K},) or ({HV}, {K}) "
                f"when is_kda=True, got {dt_shape}."
            )

    if cu_meta is not None:
        cu_shape, cu_strides, cu_dtype, cu_dev = cu_meta
        if cu_dev != dev:
            raise ValueError("cu_seqlens must be on the same device as q.")
        if B != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {B} "
                "when using `cu_seqlens`."
            )
        if len(cu_shape) != 1 or cu_shape[0] < 1:
            raise ValueError("cu_seqlens must be a non-empty 1D tensor [N + 1].")
        if cu_dtype not in _INDEX_DTYPES:
            raise ValueError("cu_seqlens must have int32 or int64 dtype.")
        N = cu_shape[0] - 1
        stride_cu = cu_strides[0]
    else:
        N = B
        stride_cu = 0

    if inplace_final_state and h0_meta is None:
        raise ValueError(
            "inplace_final_state=True requires initial_state to be provided."
        )

    token_major_unindexed_h0 = False
    if h0_meta is not None:
        hs, ss, h0_dtype, h0_dev = h0_meta
        if h0_dev != dev:
            raise ValueError("initial_state must be on the same device as q.")
        if h0_dtype not in _FLOAT_DTYPES:
            raise NotImplementedError(
                f"Unsupported initial_state dtype {h0_dtype}; "
                "expected FP16, BF16, or FP32."
            )
        if len(hs) == 4 and hs[1:] == (HV, V, K):
            _check_non_overlapping_positive_strides(hs, ss, "initial_state")
        elif len(hs) == 2 and hs[1] >= HV * V * K and ss[1] == 1:
            _check_non_overlapping_positive_strides(hs, ss, "initial_state")
            ss = (ss[0], V * K, K, 1)
        else:
            raise ValueError(
                f"initial_state must have shape [pool, {HV}, {V}, {K}] or "
                f"contiguous 2D [pool, >={HV * V * K}], got {hs} (stride={ss})."
            )
        pool = hs[0]
        if idx_meta is None:
            if inplace_final_state:
                if pool < N:
                    raise ValueError(
                        f"initial_state pool ({pool}) is smaller than "
                        f"sequence count ({N})."
                    )
            else:
                if pool >= B * T and B * T > N:
                    token_major_unindexed_h0 = True
                elif pool < N:
                    raise ValueError(
                        f"initial_state pool ({pool}) is smaller than "
                        f"sequence count ({N})."
                    )
    else:
        pool = N
        h0_dtype = torch.float32
        ss = (HV * V * K, V * K, K, 1)

    is_state_table = False
    indices_width = 1
    stride_indices_seq, stride_indices_tok = 0, 0
    if idx_meta is not None:
        if h0_meta is None:
            raise ValueError("ssm_state_indices requires initial_state to be provided.")
        idx_shape, idx_strides, idx_dtype, idx_dev = idx_meta
        if idx_dev != dev:
            raise ValueError("ssm_state_indices must be on the same device as q.")
        if idx_dtype not in _INDEX_DTYPES:
            raise ValueError("ssm_state_indices must have int32 or int64 dtype.")
        if len(idx_shape) == 1:
            if idx_shape[0] < N:
                raise ValueError(
                    f"1D ssm_state_indices length ({idx_shape[0]}) must be >= N ({N})."
                )
            stride_indices_seq = idx_strides[0]
        elif len(idx_shape) == 2:
            if idx_shape[0] < N or idx_shape[1] <= 0:
                raise ValueError(
                    f"2D ssm_state_indices shape {idx_shape} must satisfy [>={N}, >=1]."
                )
            is_state_table = True
            indices_width = idx_shape[1]
            stride_indices_seq, stride_indices_tok = idx_strides
        else:
            raise ValueError("ssm_state_indices must be 1D or 2D.")

    stride_accepted = 0
    if acc_meta is not None:
        if idx_meta is None or not is_state_table:
            raise ValueError(
                "num_accepted_tokens requires a 2D ssm_state_indices table."
            )
        acc_shape, acc_strides, acc_dtype, acc_dev = acc_meta
        if acc_dev != dev:
            raise ValueError("num_accepted_tokens must be on the same device as q.")
        if acc_dtype not in _INDEX_DTYPES:
            raise ValueError("num_accepted_tokens must have int32 or int64 dtype.")
        if len(acc_shape) != 1 or acc_shape[0] < N:
            raise ValueError(
                f"num_accepted_tokens must be 1D with length >= N ({N}), "
                f"got {acc_shape}."
            )
        stride_accepted = acc_strides[0]

    final_shape = (B * T, HV, V, K)
    final_dtype = h0_dtype
    if B * T == 0:
        return (
            True,
            v_shape,
            q_dtype,
            final_shape,
            final_dtype,
            None,
            None,
            None,
            0,
            0,
            0,
            0,
        )
    if N == 0:
        raise ValueError(
            "Non-empty token tensor requires at least one sequence (N > 0)."
        )

    sq0 = 0 if B == 1 else q_strides[0]
    sk0 = 0 if B == 1 else k_strides[0]
    sv0 = 0 if B == 1 else v_strides[0]
    if B == 1:
        sa0 = 0
        sb0 = 0

    BK = 1 << (K - 1).bit_length() if K > 1 else 1
    BV, num_warps, num_stages = _select_launch_params(N, HV, V)
    NV = (V + BV - 1) // BV
    grid = (NV * N * HV,)

    meta = (
        H,
        HV,
        K,
        V,
        BK,
        BV,
        sq0,
        q_strides[1],
        q_strides[2],
        q_strides[3],
        sk0,
        k_strides[1],
        k_strides[2],
        k_strides[3],
        sv0,
        v_strides[1],
        v_strides[2],
        v_strides[3],
        sa0,
        sa1,
        sa2,
        sa3,
        sb0,
        sb1,
        sb2,
        A_strides[0],
        sdt0,
        sdt1,
        ss[0],
        ss[1],
        ss[2],
        ss[3],
        stride_cu,
        stride_indices_seq,
        stride_indices_tok,
        stride_accepted,
        beta_f,
        1.0 / beta_f,
        threshold_f,
        scale_f,
        h0_meta is not None,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        cu_meta is not None,
        idx_meta is not None,
        is_state_table,
        acc_meta is not None,
        is_kda,
        beta_f == 1.0,
        token_major_unindexed_h0,
    )
    return (
        False,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        grid,
        meta,
        (num_warps, num_stages),
        N,
        T,
        pool,
        indices_width,
    )


def _tensor_meta(t: torch.Tensor | None) -> tuple | None:
    if t is None:
        return None
    return (t.shape, t.stride(), t.dtype, t.device)


@lru_cache(maxsize=1)
def _nv_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny": (8, 1, 2),
        "small": (8, 2, 2),
        "medium": (8, 1, 2),
        "medium_fp32": (16, 2, 2),
        "wide_mid": (16, 1, 2),
        "wide": (8, 1, 2),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"fused_sigmoid_gating_delta_rule_update_{prof}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            bv = int(cfg.kwargs.get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_nv_launch_params(
    N: int,
    HV: int,
    V: int,
    q_dtype: torch.dtype,
    final_dtype: torch.dtype,
    is_state_table: bool,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _nv_tuned_policies()
    if max_bv <= 8:
        _, w, s = policies["tiny"]
        return max_bv, w, s
    nhv = N * HV
    if nhv <= 64:
        bv, w, s = policies["tiny"]
        return min(max_bv, bv), w, s
    if nhv <= 256:
        bv, w, s = policies["small"]
        return min(max_bv, bv), w, s
    if nhv >= 1024:
        key = "wide_mid" if (nhv <= 1536 and q_dtype != torch.float32) else "wide"
        bv, w, s = policies[key]
        return min(max_bv, bv), w, s
    if final_dtype == torch.float32:
        key = "wide" if (is_state_table and nhv >= 512) else "medium_fp32"
        bv, w, s = policies[key]
        return min(max_bv, bv), w, s
    bv, w, s = policies["medium"]
    return min(max_bv, bv), w, s


@lru_cache(maxsize=512, typed=True)
def _resolve_nv_launch_plan(
    q_meta: tuple,
    k_meta: tuple,
    v_meta: tuple,
    A_meta: tuple,
    a_meta: tuple,
    b_meta: tuple,
    dt_meta: tuple,
    h0_meta: tuple | None,
    cu_meta: tuple | None,
    idx_meta: tuple | None,
    acc_meta: tuple | None,
    beta: float,
    threshold: float,
    scale: float | None,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    is_kda: bool,
) -> tuple:
    plan = _resolve_launch_plan(
        q_meta,
        k_meta,
        v_meta,
        A_meta,
        a_meta,
        b_meta,
        dt_meta,
        h0_meta,
        cu_meta,
        idx_meta,
        acc_meta,
        beta,
        threshold,
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        is_kda,
    )
    (
        is_empty,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        _grid,
        meta,
        _launch_cfg,
        N,
        T,
        pool,
        indices_width,
    ) = plan
    if is_empty:
        return (
            is_empty,
            v_shape,
            q_dtype,
            final_shape,
            final_dtype,
            None,
            None,
            None,
            0,
            0,
            0,
            0,
        )

    HV, V = meta[1], meta[3]
    is_state_table = meta[45]
    bv, num_warps, num_stages = _select_nv_launch_params(
        N, HV, V, q_dtype, final_dtype, is_state_table
    )
    nv = (V + bv - 1) // bv
    total_blocks = nv * N * HV
    grid_i32 = total_blocks <= _MAX_INT32
    nv_meta = meta[:5] + (bv,) + meta[6:] + (grid_i32, num_warps, num_stages)
    grid = (total_blocks,)
    return (
        False,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        grid,
        nv_meta,
        (num_warps, num_stages),
        N,
        T,
        pool,
        indices_width,
    )


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    logger.debug("GEMS_ENFLAME FUSED_SIGMOID_GATING_DELTA_RULE_UPDATE")
    if isinstance(beta, bool) or isinstance(threshold, bool) or isinstance(scale, bool):
        raise ValueError("`beta`, `threshold`, and `scale` must not be bool.")
    (
        is_empty,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        grid,
        nv_meta,
        launch_cfg,
        N,
        T,
        pool,
        indices_width,
    ) = _resolve_nv_launch_plan(
        (q.shape, q.stride(), q.dtype, q.device),
        (k.shape, k.stride(), k.dtype, k.device),
        (v.shape, v.stride(), v.dtype, v.device),
        (A_log.shape, A_log.stride(), A_log.dtype, A_log.device),
        (a.shape, a.stride(), a.dtype, a.device),
        (b.shape, b.stride(), b.dtype, b.device),
        (dt_bias.shape, dt_bias.stride(), dt_bias.dtype, dt_bias.device),
        _tensor_meta(initial_state),
        _tensor_meta(cu_seqlens),
        _tensor_meta(ssm_state_indices),
        _tensor_meta(num_accepted_tokens),
        beta,
        threshold,
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        is_kda,
    )

    dev = q.device
    o = torch.empty(v_shape, dtype=q_dtype, device=dev)
    final_state = (
        initial_state
        if inplace_final_state
        else torch.empty(final_shape, dtype=final_dtype, device=dev)
    )
    if is_empty:
        return o, final_state

    num_warps, num_stages = launch_cfg
    with torch_device_fn.device(dev):
        _nv_gdn_update_kernel[grid](
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            o,
            initial_state,
            final_state,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            N,
            T,
            pool,
            indices_width,
            nv_meta,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return o, final_state


def _install():
    import importlib

    for module_name in (
        "flaggems_vllm.ops.FLA",
        "flaggems_vllm.ops",
    ):
        mod = importlib.import_module(module_name)
        current = getattr(mod, "fused_sigmoid_gating_delta_rule_update", None)
        if current is not None and getattr(current, "__module__", None) == (
            "flaggems_vllm.ops.FLA.fused_sigmoid_gating_delta_rule_update"
        ):
            setattr(
                mod,
                "fused_sigmoid_gating_delta_rule_update",
                fused_sigmoid_gating_delta_rule_update,
            )


try:
    _install()
except Exception:
    pass
