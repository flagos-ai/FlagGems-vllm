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
import sys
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
@triton.jit(
    do_not_specialize=[
        "N",
        "T",
        "pool",
        "indices_width",
        "scale",
        "lower_bound",
        "stride_beta_token",
    ]
)
def _fused_recurrent_kda_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    out,
    state,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    scale,
    lower_bound,
    N: tl.int64,
    T: tl.int64,
    pool: tl.int64,
    indices_width: tl.int64,
    stride_beta_token: tl.int64,
    META: tl.constexpr,
):
    H: tl.constexpr = META[0]
    K: tl.constexpr = META[1]
    V: tl.constexpr = META[2]
    BK: tl.constexpr = META[3]
    BV: tl.constexpr = META[4]
    sq1: tl.constexpr = META[5]
    sk1: tl.constexpr = META[6]
    sv1: tl.constexpr = META[7]
    sg1: tl.constexpr = META[8]
    so1: tl.constexpr = META[9]
    ss0: tl.constexpr = META[10]
    stride_indices_seq: tl.constexpr = META[11]
    stride_indices_tok: tl.constexpr = META[12]
    stride_accepted: tl.constexpr = META[13]
    IS_STATE_TABLE: tl.constexpr = META[14]
    IS_SPEC_DECODING: tl.constexpr = META[15]
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr = META[16]
    USE_GATE_IN_KERNEL: tl.constexpr = META[17]
    APPLY_BETA_SIGMOID: tl.constexpr = META[18]
    HAS_DT_BIAS: tl.constexpr = META[19]
    USE_LOWER_BOUND: tl.constexpr = META[20]
    GRID_I32: tl.constexpr = META[21]

    nv: tl.constexpr = (V + BV - 1) // BV
    if GRID_I32:
        pid32 = tl.program_id(0)
        i_v = (pid32 % nv).to(tl.int64)
        i_nh32 = pid32 // nv
        i_n = (i_nh32 // H).to(tl.int64)
        i_h = (i_nh32 % H).to(tl.int64)
    else:
        pid = tl.program_id(0).to(tl.int64)
        i_v = pid % nv
        i_nh = pid // nv
        i_n = i_nh // H
        i_h = i_nh % H

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    seq_len = eos - bos
    if seq_len <= 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_state = m_v[:, None] & m_k[None, :]

    if IS_SPEC_DECODING:
        init_col = tl.load(num_accepted_tokens + i_n * stride_accepted).to(tl.int64) - 1
        col_ok = (init_col >= 0) & (init_col < indices_width)
        state_idx = tl.load(
            state_indices + i_n * stride_indices_seq + init_col * stride_indices_tok,
            mask=col_ok,
            other=0,
        ).to(tl.int64)
        valid = col_ok & (state_idx > 0) & (state_idx < pool)
    else:
        state_idx = tl.load(state_indices + i_n * stride_indices_seq).to(tl.int64)
        valid = (state_idx > 0) & (state_idx < pool)

    p_out = out + bos * so1 + i_h * V + o_v
    if not valid:
        zero_o = tl.zeros([BV], dtype=out.dtype.element_ty)
        for _ in range(0, seq_len):
            tl.store(p_out, zero_o, mask=m_v)
            p_out += so1
        return

    if USE_GATE_IN_KERNEL:
        b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
        if HAS_DT_BIAS:
            b_bias = tl.load(dt_bias + i_h * K + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
        else:
            b_bias = tl.zeros([BK], dtype=tl.float32)
    else:
        b_a = 0.0
        b_bias = tl.zeros([BK], dtype=tl.float32)

    p_q = q + bos * sq1 + i_h * K + o_k
    p_k = k + bos * sk1 + i_h * K + o_k
    p_v = v + bos * sv1 + i_h * V + o_v
    p_g = g + bos * sg1 + i_h * K + o_k
    p_beta = beta + bos * stride_beta_token + i_h

    if state.dtype.element_ty == tl.float32:
        state_sub = i_h * (V * K) + o_v[:, None] * K + o_k[None, :]
        b_state = tl.load(
            state + state_idx * ss0 + state_sub, mask=m_state, other=0.0
        ).to(tl.float32)
        if seq_len == 1:
            b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
            b_k = tl.load(p_k, mask=m_k, other=0.0).to(tl.float32)
            b_v = tl.load(p_v, mask=m_v, other=0.0).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
                b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)
            else:
                b_q = b_q * scale

            b_gate = tl.load(p_g, mask=m_k, other=0.0).to(tl.float32)
            if USE_GATE_IN_KERNEL:
                x = b_gate + b_bias
                if USE_LOWER_BOUND:
                    b_gate = lower_bound * tl.sigmoid(b_a * x)
                else:
                    xc = tl.minimum(x, 20.0)
                    m_sp = tl.maximum(xc, 0.0)
                    sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
                    b_softplus = tl.where(x > 20.0, x, sp_val)
                    b_gate = -b_a * b_softplus

            b_state *= tl.exp(b_gate)[None, :]
            b_v -= tl.sum(b_state * b_k[None, :], 1)
            b_beta = tl.load(p_beta).to(tl.float32)
            if APPLY_BETA_SIGMOID:
                b_beta = tl.sigmoid(b_beta)
            b_v *= b_beta
            b_state += b_v[:, None] * b_k[None, :]
            b_out = tl.sum(b_state * b_q[None, :], 1)
            tl.store(p_out, b_out.to(out.dtype.element_ty), mask=m_v)

            if IS_STATE_TABLE & IS_SPEC_DECODING:
                dest_idx = tl.load(state_indices + i_n * stride_indices_seq).to(
                    tl.int64
                )
                if (dest_idx > 0) & (dest_idx < pool):
                    tl.store(
                        state + dest_idx * ss0 + state_sub,
                        b_state.to(state.dtype.element_ty),
                        mask=m_state,
                    )
            else:
                tl.store(
                    state + state_idx * ss0 + state_sub,
                    b_state.to(state.dtype.element_ty),
                    mask=m_state,
                )
        else:
            for i_t in range(0, seq_len):
                b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
                b_k = tl.load(p_k, mask=m_k, other=0.0).to(tl.float32)
                b_v = tl.load(p_v, mask=m_v, other=0.0).to(tl.float32)
                if USE_QK_L2NORM_IN_KERNEL:
                    b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
                    b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)
                else:
                    b_q = b_q * scale

                b_gate = tl.load(p_g, mask=m_k, other=0.0).to(tl.float32)
                if USE_GATE_IN_KERNEL:
                    x = b_gate + b_bias
                    if USE_LOWER_BOUND:
                        b_gate = lower_bound * tl.sigmoid(b_a * x)
                    else:
                        xc = tl.minimum(x, 20.0)
                        m_sp = tl.maximum(xc, 0.0)
                        sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
                        b_softplus = tl.where(x > 20.0, x, sp_val)
                        b_gate = -b_a * b_softplus

                b_state *= tl.exp(b_gate)[None, :]
                b_v -= tl.sum(b_state * b_k[None, :], 1)
                b_beta = tl.load(p_beta).to(tl.float32)
                if APPLY_BETA_SIGMOID:
                    b_beta = tl.sigmoid(b_beta)
                b_v *= b_beta
                b_state += b_v[:, None] * b_k[None, :]
                b_out = tl.sum(b_state * b_q[None, :], 1)
                tl.store(p_out, b_out.to(out.dtype.element_ty), mask=m_v)

                if IS_STATE_TABLE:
                    col_ok = i_t < indices_width
                    dest_idx = tl.load(
                        state_indices
                        + i_n * stride_indices_seq
                        + i_t * stride_indices_tok,
                        mask=col_ok,
                        other=0,
                    ).to(tl.int64)
                    if col_ok & (dest_idx > 0) & (dest_idx < pool):
                        tl.store(
                            state + dest_idx * ss0 + state_sub,
                            b_state.to(state.dtype.element_ty),
                            mask=m_state,
                        )
                elif i_t == seq_len - 1:
                    tl.store(
                        state + state_idx * ss0 + state_sub,
                        b_state.to(state.dtype.element_ty),
                        mask=m_state,
                    )

                p_q += sq1
                p_k += sk1
                p_v += sv1
                p_g += sg1
                p_beta += stride_beta_token
                p_out += so1
    else:
        # Row-wise 1D state accesses: recurring 2D fp16/bf16 tile stores corrupt
        # loop-carried state on this backend.
        if seq_len == 1:
            for r in tl.static_range(0, BV):
                v_idx = i_v * BV + r
                v_ok = v_idx < V
                row_mask = m_k & v_ok
                row_off = i_h * (V * K) + v_idx * K + o_k
                b_state_r = tl.load(
                    state + state_idx * ss0 + row_off, mask=row_mask, other=0.0
                ).to(tl.float32)
                b_q = tl.load(q + bos * sq1 + i_h * K + o_k, mask=m_k, other=0.0).to(
                    tl.float32
                )
                b_k = tl.load(k + bos * sk1 + i_h * K + o_k, mask=m_k, other=0.0).to(
                    tl.float32
                )
                b_vr = tl.load(
                    v + bos * sv1 + i_h * V + v_idx, mask=v_ok, other=0.0
                ).to(tl.float32)
                if USE_QK_L2NORM_IN_KERNEL:
                    b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
                    b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)
                else:
                    b_q = b_q * scale

                b_gate = tl.load(g + bos * sg1 + i_h * K + o_k, mask=m_k, other=0.0).to(
                    tl.float32
                )
                if USE_GATE_IN_KERNEL:
                    x = b_gate + b_bias
                    if USE_LOWER_BOUND:
                        b_gate = lower_bound * tl.sigmoid(b_a * x)
                    else:
                        xc = tl.minimum(x, 20.0)
                        m_sp = tl.maximum(xc, 0.0)
                        sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
                        b_softplus = tl.where(x > 20.0, x, sp_val)
                        b_gate = -b_a * b_softplus

                b_state_r *= tl.exp(b_gate)
                b_vr -= tl.sum(b_state_r * b_k, 0)
                b_beta = tl.load(beta + bos * stride_beta_token + i_h).to(tl.float32)
                if APPLY_BETA_SIGMOID:
                    b_beta = tl.sigmoid(b_beta)
                b_vr *= b_beta
                b_state_r += b_vr * b_k
                b_out_r = tl.sum(b_state_r * b_q, 0)
                tl.store(
                    out + bos * so1 + i_h * V + v_idx,
                    b_out_r.to(out.dtype.element_ty),
                    mask=v_ok,
                )

                if IS_STATE_TABLE & IS_SPEC_DECODING:
                    dest_idx = tl.load(state_indices + i_n * stride_indices_seq).to(
                        tl.int64
                    )
                    if (dest_idx > 0) & (dest_idx < pool) & v_ok:
                        tl.store(
                            state + dest_idx * ss0 + row_off,
                            b_state_r.to(state.dtype.element_ty),
                            mask=m_k,
                        )
                else:
                    tl.store(
                        state + state_idx * ss0 + row_off,
                        b_state_r.to(state.dtype.element_ty),
                        mask=row_mask,
                    )
        else:
            for r in tl.static_range(0, BV):
                v_idx = i_v * BV + r
                v_ok = v_idx < V
                row_mask = m_k & v_ok
                row_off = i_h * (V * K) + v_idx * K + o_k
                b_state_r = tl.load(
                    state + state_idx * ss0 + row_off, mask=row_mask, other=0.0
                ).to(tl.float32)
                for i_t in range(0, seq_len):
                    tok = bos + i_t
                    b_q = tl.load(
                        q + tok * sq1 + i_h * K + o_k, mask=m_k, other=0.0
                    ).to(tl.float32)
                    b_k = tl.load(
                        k + tok * sk1 + i_h * K + o_k, mask=m_k, other=0.0
                    ).to(tl.float32)
                    b_vr = tl.load(
                        v + tok * sv1 + i_h * V + v_idx, mask=v_ok, other=0.0
                    ).to(tl.float32)
                    if USE_QK_L2NORM_IN_KERNEL:
                        b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
                        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)
                    else:
                        b_q = b_q * scale

                    b_gate = tl.load(
                        g + tok * sg1 + i_h * K + o_k, mask=m_k, other=0.0
                    ).to(tl.float32)
                    if USE_GATE_IN_KERNEL:
                        x = b_gate + b_bias
                        if USE_LOWER_BOUND:
                            b_gate = lower_bound * tl.sigmoid(b_a * x)
                        else:
                            xc = tl.minimum(x, 20.0)
                            m_sp = tl.maximum(xc, 0.0)
                            sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
                            b_softplus = tl.where(x > 20.0, x, sp_val)
                            b_gate = -b_a * b_softplus

                    b_state_r *= tl.exp(b_gate)
                    b_vr -= tl.sum(b_state_r * b_k, 0)
                    b_beta = tl.load(beta + tok * stride_beta_token + i_h).to(
                        tl.float32
                    )
                    if APPLY_BETA_SIGMOID:
                        b_beta = tl.sigmoid(b_beta)
                    b_vr *= b_beta
                    b_state_r += b_vr * b_k
                    b_out_r = tl.sum(b_state_r * b_q, 0)
                    tl.store(
                        out + tok * so1 + i_h * V + v_idx,
                        b_out_r.to(out.dtype.element_ty),
                        mask=v_ok,
                    )

                    if IS_STATE_TABLE:
                        col_ok = i_t < indices_width
                        dest_idx = tl.load(
                            state_indices
                            + i_n * stride_indices_seq
                            + i_t * stride_indices_tok,
                            mask=col_ok,
                            other=0,
                        ).to(tl.int64)
                        if col_ok & (dest_idx > 0) & (dest_idx < pool) & v_ok:
                            tl.store(
                                state + dest_idx * ss0 + row_off,
                                b_state_r.to(state.dtype.element_ty),
                                mask=m_k,
                            )
                    elif i_t == seq_len - 1:
                        tl.store(
                            state + state_idx * ss0 + row_off,
                            b_state_r.to(state.dtype.element_ty),
                            mask=row_mask,
                        )


@lru_cache(maxsize=1)
def _tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny_fp32": (4, 1, 1),
        "small_fp32": (8, 1, 1),
        "wide_fp32": (4, 1, 1),
        "preact_1tok_fp32": (8, 1, 2),
        "tiny_half": (4, 1, 1),
        "mid_half": (8, 1, 1),
        "wide_half": (16, 1, 1),
    }
    for prof in tuple(policies):
        cfgs = runtime.get_tuned_config(f"fused_recurrent_kda_fwd_{prof}") or []
        if cfgs:
            cfg = cfgs[0]
            bv = int(cfg.kwargs.get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_launch_params(
    N: int,
    T: int,
    H: int,
    V: int,
    state_dtype: torch.dtype,
    use_gate_in_kernel: bool,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _tuned_policies()
    nh = N * H
    if state_dtype == torch.float32:
        if not use_gate_in_kernel and T == N and nh >= 256:
            key = "preact_1tok_fp32"
        elif nh <= 96:
            key = "tiny_fp32"
        elif nh <= 256:
            key = "small_fp32"
        else:
            key = "wide_fp32"
    else:
        if nh <= 64:
            key = "tiny_half"
        elif nh <= 512 and T >= 4 * N:
            key = "mid_half"
        else:
            key = "wide_half"
    bv, w, s = policies[key]
    return min(max_bv, bv), w, s


def _tensor_meta(t: torch.Tensor | None) -> tuple | None:
    if t is None:
        return None
    return (t.shape, t.stride(), t.dtype, t.device)


def _is_dense_contiguous(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    expected = 1
    for sz, st in zip(reversed(shape), reversed(strides)):
        if sz > 1:
            if st != expected:
                return False
            expected *= sz
    return True


@lru_cache(maxsize=512, typed=True)
def _resolve_kda_fwd_plan(
    q_meta: tuple,
    k_meta: tuple,
    v_meta: tuple,
    g_meta: tuple,
    b_meta: tuple,
    h0_meta: tuple | None,
    cu_meta: tuple | None,
    idx_meta: tuple | None,
    acc_meta: tuple | None,
    A_meta: tuple | None,
    dt_meta: tuple | None,
    out_meta: tuple | None,
    scale: float | None,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    lower_bound: float | None,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
) -> tuple:
    q_shape, q_strides, q_dtype, dev = q_meta
    k_shape, k_strides, k_dtype, k_dev = k_meta
    v_shape, v_strides, v_dtype, v_dev = v_meta
    g_shape, g_strides, g_dtype, g_dev = g_meta
    b_shape, b_strides, b_dtype, b_dev = b_meta

    if not inplace_final_state:
        raise NotImplementedError(
            "fused_recurrent_kda_fwd requires inplace_final_state=True."
        )
    if h0_meta is None:
        raise ValueError("`initial_state` is required for fused_recurrent_kda_fwd.")
    if cu_meta is None:
        raise ValueError("`cu_seqlens` is required for fused_recurrent_kda_fwd.")
    if idx_meta is None:
        raise ValueError("`ssm_state_indices` is required for fused_recurrent_kda_fwd.")

    if (
        len(q_shape) != 4
        or k_shape != q_shape
        or len(v_shape) != 4
        or len(g_shape) != 4
    ):
        raise ValueError("q, k, v, and g must be 4D tensors.")
    B, T, H, K = q_shape
    V = v_shape[3]
    if B != 1:
        raise ValueError(f"fused_recurrent_kda_fwd expects B=1, got B={B}.")
    if v_shape[:3] != (B, T, H) or g_shape != (B, T, H, K):
        raise ValueError("v must have shape [1, T, H, V] and g must have [1, T, H, K].")
    if b_shape != (B, T, H):
        raise ValueError(f"beta must have shape {(B, T, H)}, got {b_shape}.")
    if min(H, K, V) <= 0:
        raise ValueError(f"Invalid dimensions H={H}, K={K}, V={V}.")
    if K > 256:
        raise NotImplementedError(
            f"fused_recurrent_kda_fwd supports K <= 256 (got K={K})."
        )

    if q_dtype not in _FLOAT_DTYPES:
        raise NotImplementedError(
            f"Unsupported q dtype {q_dtype}; expected FP16, BF16, or FP32."
        )
    if k_dtype != q_dtype or v_dtype != q_dtype:
        raise ValueError("q, k, and v must share the same floating-point dtype.")
    if g_dtype not in _FLOAT_DTYPES or b_dtype not in _FLOAT_DTYPES:
        raise NotImplementedError("g and beta must be FP16, BF16, or FP32 tensors.")

    if q_strides[2:] != (K, 1) or k_strides[2:] != (K, 1) or g_strides[2:] != (K, 1):
        raise ValueError("q, k, and g must have dense [H, K] inner dimensions.")
    if v_strides[2:] != (V, 1):
        raise ValueError("v must have dense [H, V] inner dimensions.")
    if H > 1 and b_strides[2] != 1:
        raise ValueError("beta must be contiguous across heads.")
    if T > 1 and (
        q_strides[1] < H * K
        or k_strides[1] < H * K
        or v_strides[1] < H * V
        or g_strides[1] < H * K
        or b_strides[1] < H
    ):
        raise ValueError(
            "q, k, v, g, and beta must not have overlapping token strides."
        )

    s_shape, s_strides, s_dtype, s_dev = h0_meta
    cu_shape, cu_strides, cu_dtype, cu_dev = cu_meta
    idx_shape, idx_strides, idx_dtype, idx_dev = idx_meta

    if any(d != dev for d in (k_dev, v_dev, g_dev, b_dev, s_dev, cu_dev, idx_dev)):
        raise ValueError(
            "All KDA inputs and state metadata must share the same device."
        )

    if s_dtype not in _FLOAT_DTYPES:
        raise NotImplementedError(
            "initial_state must be an FP16, BF16, or FP32 tensor."
        )
    if len(s_shape) != 4 or s_shape[1:] != (H, V, K):
        raise ValueError(
            f"initial_state must have shape [pool, {H}, {V}, {K}], got {s_shape}."
        )
    pool = s_shape[0]
    if (
        s_strides[1:] != (V * K, K, 1)
        or s_strides[0] < H * V * K
        or (pool > 0 and s_strides[0] <= 0)
    ):
        raise ValueError(
            "initial_state must have dense [H, V, K] inner strides and disjoint slots."
        )

    if (
        len(cu_shape) != 1
        or cu_shape[0] < 1
        or cu_dtype not in _INDEX_DTYPES
        or (cu_shape[0] > 1 and cu_strides[0] != 1)
    ):
        raise ValueError("cu_seqlens must be a contiguous 1D int32/int64 tensor.")
    N = cu_shape[0] - 1

    if idx_dtype not in _INDEX_DTYPES or len(idx_shape) not in (1, 2):
        raise ValueError("ssm_state_indices must be a 1D or 2D int32/int64 tensor.")
    if len(idx_shape) == 1:
        if idx_shape[0] != N:
            raise ValueError(
                f"1D ssm_state_indices must have shape ({N},), got {idx_shape}."
            )
        if T != N:
            raise ValueError(
                f"1D ssm_state_indices requires T == N (got T={T}, N={N})."
            )
        if acc_meta is not None:
            raise ValueError(
                "num_accepted_tokens requires a 2D ssm_state_indices table."
            )
        is_state_table = False
        indices_width = 1
        stride_indices_seq, stride_indices_tok = idx_strides[0], 0
    else:
        if idx_shape[0] < N or idx_shape[1] <= 0:
            raise ValueError(
                f"2D ssm_state_indices shape {idx_shape} must satisfy [>={N}, >=1]."
            )
        is_state_table = True
        indices_width = idx_shape[1]
        stride_indices_seq, stride_indices_tok = idx_strides

    stride_accepted = 0
    if acc_meta is not None:
        acc_shape, acc_strides, acc_dtype, acc_dev = acc_meta
        if acc_dev != dev:
            raise ValueError("num_accepted_tokens must share the input device.")
        if acc_dtype not in _INDEX_DTYPES or len(acc_shape) != 1 or acc_shape[0] < N:
            raise ValueError(
                f"num_accepted_tokens must be 1D int32/int64 with length >= {N}."
            )
        stride_accepted = acc_strides[0]

    has_dt_bias = False
    use_lb = False
    lb_f = 0.0
    if use_gate_in_kernel:
        if A_meta is None:
            raise ValueError("`A_log` is required when use_gate_in_kernel=True.")
        A_shape, A_strides, A_dtype, A_dev = A_meta
        if A_dev != dev or A_dtype not in _FLOAT_DTYPES:
            raise ValueError("`A_log` must be a floating tensor on the input device.")
        if len(A_shape) != 1 or A_shape[0] != H or (H > 1 and A_strides[0] != 1):
            raise ValueError(f"`A_log` must be contiguous with shape ({H},).")
        if dt_meta is not None:
            dt_shape, dt_strides, dt_dtype, dt_dev = dt_meta
            if dt_dev != dev or dt_dtype not in _FLOAT_DTYPES:
                raise ValueError(
                    "`dt_bias` must be a floating tensor on the input device."
                )
            if math.prod(dt_shape) != H * K or not _is_dense_contiguous(
                dt_shape, dt_strides
            ):
                raise ValueError(f"`dt_bias` must be contiguous with {H * K} elements.")
            has_dt_bias = True
        if lower_bound is not None:
            if (
                isinstance(lower_bound, bool)
                or not isinstance(lower_bound, (int, float))
                or not math.isfinite(lower_bound)
            ):
                raise ValueError(f"`lower_bound` must be finite (got {lower_bound}).")
            lb_f = float(lower_bound)
            use_lb = True

    if scale is None:
        scale_f = K**-0.5
    else:
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0.0
        ):
            raise ValueError(f"`scale` must be finite and positive (got {scale}).")
        scale_f = float(scale)

    if out_meta is not None:
        o_shape, o_strides, o_dtype, o_dev = out_meta
        if o_dev != dev:
            raise ValueError("`out` must be on the same device as `q`.")
        if o_dtype not in _FLOAT_DTYPES:
            raise NotImplementedError("`out` must be FP16, BF16, or FP32.")
        if o_shape != v_shape:
            raise ValueError(f"`out` must have shape {v_shape}, got {o_shape}.")
        if o_strides[2:] != (V, 1) or (T > 1 and o_strides[1] < H * V):
            raise ValueError(
                "`out` must have dense [H, V] inner strides and disjoint token rows."
            )
        so1 = o_strides[1]
    else:
        so1 = H * V

    if T == 0:
        return (
            True,
            v_shape,
            v_dtype,
            None,
            None,
            None,
            N,
            0,
            pool,
            indices_width,
            scale_f,
            lb_f,
        )
    if N == 0:
        raise ValueError(
            "Non-empty token tensor requires at least one sequence (N > 0)."
        )

    BK = 1 << (K - 1).bit_length() if K > 1 else 1
    bv, num_warps, num_stages = _select_launch_params(
        N, T, H, V, s_dtype, use_gate_in_kernel
    )
    nv = (V + bv - 1) // bv
    total_blocks = nv * N * H
    grid_i32 = total_blocks <= _MAX_INT32
    grid = (total_blocks,)
    meta = (
        H,
        K,
        V,
        BK,
        bv,
        q_strides[1],
        k_strides[1],
        v_strides[1],
        g_strides[1],
        so1,
        s_strides[0],
        stride_indices_seq,
        stride_indices_tok,
        stride_accepted,
        is_state_table,
        acc_meta is not None,
        bool(use_qk_l2norm_in_kernel),
        bool(use_gate_in_kernel),
        bool(use_beta_sigmoid_in_kernel),
        has_dt_bias,
        use_lb,
        grid_i32,
        num_warps,
        num_stages,
    )
    return (
        False,
        v_shape,
        v_dtype,
        grid,
        meta,
        (num_warps, num_stages),
        N,
        T,
        pool,
        indices_width,
        scale_f,
        lb_f,
    )


def fused_recurrent_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recurrent KDA forward with optional fused gate/beta activation and state table.

    Matches vLLM 0.32 `vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent`.
    No online autotune is used because kernel replay mutates `initial_state` in place;
    launch policies are loaded from `tune_configs.yaml` (offline swept with external
    state reset and no CUDA Graph).
    """
    logger.debug("GEMS_ENFLAME FUSED_RECURRENT_KDA_FWD")
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v, g, beta)):
        raise ValueError("q, k, v, g, and beta must be torch.Tensor.")
    for opt_t in (
        initial_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        A_log,
        dt_bias,
        out,
    ):
        if opt_t is not None and not isinstance(opt_t, torch.Tensor):
            raise ValueError("Optional tensor arguments must be torch.Tensor or None.")
    if isinstance(scale, bool) or (
        use_gate_in_kernel and isinstance(lower_bound, bool)
    ):
        raise ValueError("`scale` and `lower_bound` must not be bool.")

    if torch.is_grad_enabled():
        grad_inputs = (
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            A_log if use_gate_in_kernel else None,
            dt_bias if use_gate_in_kernel else None,
            out,
        )
        if any(t is not None and t.requires_grad for t in grad_inputs):
            raise NotImplementedError("fused_recurrent_kda_fwd is inference-only.")

    (
        is_empty,
        out_shape,
        out_dtype,
        grid,
        meta,
        launch_cfg,
        N,
        T,
        pool,
        indices_width,
        scale_f,
        lb_f,
    ) = _resolve_kda_fwd_plan(
        _tensor_meta(q),
        _tensor_meta(k),
        _tensor_meta(v),
        _tensor_meta(g),
        _tensor_meta(beta),
        _tensor_meta(initial_state),
        _tensor_meta(cu_seqlens),
        _tensor_meta(ssm_state_indices),
        _tensor_meta(num_accepted_tokens),
        _tensor_meta(A_log) if use_gate_in_kernel else None,
        _tensor_meta(dt_bias) if use_gate_in_kernel else None,
        _tensor_meta(out),
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        lower_bound if use_gate_in_kernel else None,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
    )

    dev = q.device
    if out is None:
        out = torch.empty(out_shape, dtype=out_dtype, device=dev)
    if is_empty:
        return out, initial_state

    num_warps, num_stages = launch_cfg
    with torch_device_fn.device(dev):
        _fused_recurrent_kda_fwd_kernel[grid](
            q,
            k,
            v,
            g,
            beta,
            A_log if use_gate_in_kernel else None,
            dt_bias if use_gate_in_kernel else None,
            out,
            initial_state,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            scale_f,
            lb_f,
            N,
            T,
            pool,
            indices_width,
            beta.stride(1),
            meta,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out, initial_state


def _install_public_entrypoints():
    # SpecOpRegistrar swaps only the package namespace; mirror the generic module entrypoints too.
    ops_pkg = sys.modules.get("flaggems_vllm.ops")
    if ops_pkg is not None and hasattr(ops_pkg, "fused_recurrent_kda_fwd"):
        ops_pkg.fused_recurrent_kda_fwd = fused_recurrent_kda_fwd
    fla_pkg = sys.modules.get("flaggems_vllm.ops.FLA")
    if fla_pkg is not None and hasattr(fla_pkg, "fused_recurrent_kda_fwd"):
        fla_pkg.fused_recurrent_kda_fwd = fused_recurrent_kda_fwd
    fla_mod = sys.modules.get("flaggems_vllm.ops.FLA.fused_recurrent_kda_fwd")
    if fla_mod is not None and hasattr(fla_mod, "fused_recurrent_kda_fwd"):
        fla_mod.fused_recurrent_kda_fwd = fused_recurrent_kda_fwd


try:
    _install_public_entrypoints()
except Exception:
    pass

__all__ = ["fused_recurrent_kda_fwd"]
