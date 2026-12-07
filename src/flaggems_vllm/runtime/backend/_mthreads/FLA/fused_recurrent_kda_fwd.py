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
from collections import OrderedDict
from functools import lru_cache
from threading import Lock

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.FLA.fused_recurrent_kda_fwd import (
    _MAX_INT32,
    _resolve_kda_fwd_plan,
    _tensor_meta,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_MAX_GRID_YZ = 65535
_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1
_PREP_ROWS = 4
_PREP_WARPS = 4
_PREP_STAGES = 1
_TWO_STAGE_MAX_TH = 65536
DECODE_CACHE_SIZE = 256
decode_launch_cache: OrderedDict[tuple, object] = OrderedDict()
decode_launch_lock = Lock()
_COMPILATION_KNOBS = getattr(getattr(triton, "knobs", None), "compilation", None)


def _musa_ptr_key(ptrs: tuple[int, ...]) -> tuple[int, tuple[int, ...] | None]:
    align = 0
    seen: dict[int, int] = {}
    has_alias = False
    for idx, p in enumerate(ptrs):
        if (p & 15) == 0:
            align |= 1 << idx
        if p:
            if p in seen:
                has_alias = True
            else:
                seen[p] = idx
    if not has_alias:
        return align, None
    first: dict[int, int] = {}
    return align, tuple(
        first.setdefault(p, idx) if p else idx for idx, p in enumerate(ptrs)
    )


@triton.jit(
    do_not_specialize=[
        "scale",
        "lower_bound",
        "pool",
        "indices_width",
        "stride_beta_token",
    ]
)
def _mthreads_kda_fwd_kernel(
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
    K_EXACT: tl.constexpr = META[21]
    V_EXACT: tl.constexpr = META[22]
    GRID_3D: tl.constexpr = META[23]
    GRID_I32: tl.constexpr = META[24]

    nv: tl.constexpr = (V + BV - 1) // BV
    HEAD_STRIDE_I32: tl.constexpr = (H * V * K) <= 0x7FFFFFFF
    if GRID_3D:
        i_v32 = tl.program_id(0)
        i_h32 = tl.program_id(1)
        i_n = tl.program_id(2).to(tl.int64)
    elif GRID_I32:
        pid32 = tl.program_id(0)
        i_v32 = pid32 % nv
        rem32 = pid32 // nv
        i_h32 = rem32 % H
        i_n = (rem32 // H).to(tl.int64)
    else:
        pid = tl.program_id(0).to(tl.int64)
        i_v32 = (pid % nv).to(tl.int32)
        rem = pid // nv
        i_h32 = (rem % H).to(tl.int32)
        i_n = rem // H
    i_h = i_h32.to(tl.int64)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    seq_len = eos - bos
    if seq_len <= 0:
        return

    if BK >= 8:
        o_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    else:
        o_k = tl.arange(0, BK)
    if BV >= 8:
        offs_v = tl.max_contiguous(tl.multiple_of(tl.arange(0, BV), BV), BV)
    else:
        offs_v = tl.arange(0, BV)
    o_v = i_v32 * BV + offs_v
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

    base_out = out + bos * so1 + i_h * V
    if not valid:
        zero_o = tl.zeros([BV], dtype=out.dtype.element_ty)
        for _ in range(0, seq_len):
            if V_EXACT:
                tl.store(base_out + o_v, zero_o)
            else:
                tl.store(base_out + o_v, zero_o, mask=m_v)
            base_out += so1
        return

    head_state_off = (i_h32 * (V * K)) if HEAD_STRIDE_I32 else (i_h * (V * K))
    tile_off0 = (
        (o_v[:, None] * K + o_k[None, :])
        if HEAD_STRIDE_I32
        else (o_v.to(tl.int64)[:, None] * K + o_k.to(tl.int64)[None, :])
    )
    if K_EXACT and V_EXACT:
        b_state = tl.load(state + state_idx * ss0 + head_state_off + tile_off0).to(
            tl.float32
        )
    else:
        b_state = tl.load(
            state + state_idx * ss0 + head_state_off + tile_off0,
            mask=m_state,
            other=0.0,
        ).to(tl.float32)

    if USE_GATE_IN_KERNEL:
        b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
        if HAS_DT_BIAS:
            if K_EXACT:
                b_bias = tl.load(dt_bias + i_h * K + o_k).to(tl.float32)
            else:
                b_bias = tl.load(dt_bias + i_h * K + o_k, mask=m_k, other=0.0).to(
                    tl.float32
                )
        else:
            b_bias = tl.zeros([BK], dtype=tl.float32)
    else:
        b_a = 0.0
        b_bias = tl.zeros([BK], dtype=tl.float32)

    base_q = q + bos * sq1 + i_h * K
    base_k = k + bos * sk1 + i_h * K
    base_v = v + bos * sv1 + i_h * V
    base_g = g + bos * sg1 + i_h * K
    p_beta = beta + bos * stride_beta_token + i_h
    p_sidx_row = state_indices + i_n * stride_indices_seq

    for i_t in range(0, seq_len):
        if K_EXACT and V_EXACT:
            b_q = tl.load(base_q + o_k).to(tl.float32)
            b_k = tl.load(base_k + o_k).to(tl.float32)
            b_v = tl.load(base_v + o_v).to(tl.float32)
            b_gate = tl.load(base_g + o_k).to(tl.float32)
        else:
            b_q = tl.load(base_q + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_k = tl.load(base_k + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_v = tl.load(base_v + o_v, mask=m_v, other=0.0).to(tl.float32)
            b_gate = tl.load(base_g + o_k, mask=m_k, other=0.0).to(tl.float32)

        b_beta = tl.load(p_beta).to(tl.float32)
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)
        else:
            b_q = b_q * scale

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
        if APPLY_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)
        b_v = (b_v - tl.sum(b_state * b_k[None, :], 1)) * b_beta
        b_state = tl.fma(b_v[:, None], b_k[None, :], b_state)
        b_out = tl.sum(b_state * b_q[None, :], 1)
        if V_EXACT:
            tl.store(base_out + o_v, b_out.to(out.dtype.element_ty))
        else:
            tl.store(base_out + o_v, b_out.to(out.dtype.element_ty), mask=m_v)

        if IS_STATE_TABLE:
            col_ok = i_t < indices_width
            dest_idx = tl.load(
                p_sidx_row + i_t * stride_indices_tok,
                mask=col_ok,
                other=0,
            ).to(tl.int64)
            if col_ok & (dest_idx > 0) & (dest_idx < pool):
                tile_off = (
                    (o_v[:, None] * K + o_k[None, :])
                    if HEAD_STRIDE_I32
                    else (o_v.to(tl.int64)[:, None] * K + o_k.to(tl.int64)[None, :])
                )
                p_sd = state + dest_idx * ss0 + head_state_off + tile_off
                if K_EXACT and V_EXACT:
                    tl.store(p_sd, b_state.to(state.dtype.element_ty))
                else:
                    tl.store(p_sd, b_state.to(state.dtype.element_ty), mask=m_state)
        elif i_t == seq_len - 1:
            tile_off = (
                (o_v[:, None] * K + o_k[None, :])
                if HEAD_STRIDE_I32
                else (o_v.to(tl.int64)[:, None] * K + o_k.to(tl.int64)[None, :])
            )
            p_sd = state + state_idx * ss0 + head_state_off + tile_off
            if K_EXACT and V_EXACT:
                tl.store(p_sd, b_state.to(state.dtype.element_ty))
            else:
                tl.store(p_sd, b_state.to(state.dtype.element_ty), mask=m_state)

        base_q += sq1
        base_k += sk1
        base_v += sv1
        base_g += sg1
        p_beta += stride_beta_token
        base_out += so1


@triton.jit(
    do_not_specialize=[
        "TH",
        "scale",
        "lower_bound",
        "stride_beta_token",
    ]
)
def _mthreads_kda_prep_kernel(
    q,
    k,
    g,
    beta,
    A_log,
    dt_bias,
    prep_buf,
    TH: tl.int64,
    scale,
    lower_bound,
    stride_beta_token: tl.int64,
    META: tl.constexpr,
):
    H: tl.constexpr = META[0]
    K: tl.constexpr = META[1]
    BK: tl.constexpr = META[2]
    sq1: tl.constexpr = META[3]
    sk1: tl.constexpr = META[4]
    sg1: tl.constexpr = META[5]
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr = META[6]
    USE_GATE_IN_KERNEL: tl.constexpr = META[7]
    APPLY_BETA_SIGMOID: tl.constexpr = META[8]
    HAS_DT_BIAS: tl.constexpr = META[9]
    USE_LOWER_BOUND: tl.constexpr = META[10]
    K_EXACT: tl.constexpr = META[11]
    ROWS_PER_CTA: tl.constexpr = META[12]
    GRID_2D_H: tl.constexpr = META[13]

    o_r = tl.arange(0, ROWS_PER_CTA)
    if BK >= 8:
        o_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)[None, :]
    else:
        o_k = tl.arange(0, BK)[None, :]
    m_k = o_k < K

    if GRID_2D_H:
        i_t = tl.program_id(0).to(tl.int64)
        h_base = tl.program_id(1).to(tl.int64) * ROWS_PER_CTA
        i_h2d = h_base + o_r[:, None]
        i_h1d = h_base + o_r
        th2d = i_t * H + i_h2d
        th1d = i_t * H + i_h1d
        if K_EXACT:
            b_q = tl.load(q + i_t * sq1 + i_h2d * K + o_k).to(tl.float32)
            b_k = tl.load(k + i_t * sk1 + i_h2d * K + o_k).to(tl.float32)
            b_g = tl.load(g + i_t * sg1 + i_h2d * K + o_k).to(tl.float32)
        else:
            b_q = tl.load(q + i_t * sq1 + i_h2d * K + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
            b_k = tl.load(k + i_t * sk1 + i_h2d * K + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
            b_g = tl.load(g + i_t * sg1 + i_h2d * K + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
        b_b = tl.load(beta + i_t * stride_beta_token + i_h1d).to(tl.float32)
    else:
        base_th = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
        th2d = base_th + o_r[:, None]
        th1d = base_th + o_r
        m_th = th2d < TH
        m_th1d = th1d < TH
        i_t2d = th2d // H
        i_h2d = th2d % H
        m_rk = m_th if K_EXACT else (m_th & m_k)
        b_q = tl.load(q + i_t2d * sq1 + i_h2d * K + o_k, mask=m_rk, other=0.0).to(
            tl.float32
        )
        b_k = tl.load(k + i_t2d * sk1 + i_h2d * K + o_k, mask=m_rk, other=0.0).to(
            tl.float32
        )
        b_g = tl.load(g + i_t2d * sg1 + i_h2d * K + o_k, mask=m_rk, other=0.0).to(
            tl.float32
        )
        b_b = tl.load(
            beta + (th1d // H) * stride_beta_token + (th1d % H),
            mask=m_th1d,
            other=0.0,
        ).to(tl.float32)

    if USE_QK_L2NORM_IN_KERNEL:
        b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 1, keep_dims=True) + 1e-6)) * scale
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 1, keep_dims=True) + 1e-6)
    else:
        b_q = b_q * scale

    if USE_GATE_IN_KERNEL:
        if GRID_2D_H:
            b_a = tl.math.exp2(
                tl.load(A_log + i_h2d).to(tl.float32) * 1.4426950408889634
            )
            if HAS_DT_BIAS:
                if K_EXACT:
                    b_bias = tl.load(dt_bias + i_h2d * K + o_k).to(tl.float32)
                else:
                    b_bias = tl.load(dt_bias + i_h2d * K + o_k, mask=m_k, other=0.0).to(
                        tl.float32
                    )
                b_g = b_g + b_bias
        else:
            b_a = tl.math.exp2(
                tl.load(A_log + i_h2d, mask=m_th, other=0.0).to(tl.float32)
                * 1.4426950408889634
            )
            if HAS_DT_BIAS:
                m_rk2 = m_th if K_EXACT else (m_th & m_k)
                b_bias = tl.load(dt_bias + i_h2d * K + o_k, mask=m_rk2, other=0.0).to(
                    tl.float32
                )
                b_g = b_g + b_bias
        if USE_LOWER_BOUND:
            b_g = lower_bound * tl.sigmoid(b_a * b_g)
        else:
            xc = tl.minimum(b_g, 20.0)
            b_softplus = tl.where(
                b_g > 20.0,
                b_g,
                tl.math.log2(1.0 + tl.math.exp2(xc * 1.4426950408889634))
                * 0.6931471805599453,
            )
            b_g = -b_a * b_softplus

    b_decay = tl.math.exp2(b_g * 1.4426950408889634)
    if not K_EXACT:
        b_q = tl.where(m_k, b_q, 0.0)
        b_k = tl.where(m_k, b_k, 0.0)
        b_decay = tl.where(m_k, b_decay, 0.0)
    if APPLY_BETA_SIGMOID:
        b_b = tl.sigmoid(b_b)

    ROW_STRIDE: tl.constexpr = 3 * BK + 4
    row_base = th2d * ROW_STRIDE
    if GRID_2D_H:
        tl.store(prep_buf + row_base + o_k, b_q)
        tl.store(prep_buf + row_base + BK + o_k, b_k)
        tl.store(prep_buf + row_base + 2 * BK + o_k, b_decay)
        tl.store(prep_buf + th1d * ROW_STRIDE + 3 * BK, b_b)
    else:
        tl.store(prep_buf + row_base + o_k, b_q, mask=m_th)
        tl.store(prep_buf + row_base + BK + o_k, b_k, mask=m_th)
        tl.store(prep_buf + row_base + 2 * BK + o_k, b_decay, mask=m_th)
        tl.store(prep_buf + th1d * ROW_STRIDE + 3 * BK, b_b, mask=m_th1d)


@triton.jit(
    do_not_specialize=[
        "N",
        "pool",
        "indices_width",
    ]
)
def _mthreads_kda_state_kernel(
    prep_buf,
    v,
    out,
    state,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    N: tl.int64,
    pool: tl.int64,
    indices_width: tl.int64,
    META: tl.constexpr,
):
    H: tl.constexpr = META[0]
    K: tl.constexpr = META[1]
    V: tl.constexpr = META[2]
    BK: tl.constexpr = META[3]
    BV: tl.constexpr = META[4]
    sv1: tl.constexpr = META[5]
    so1: tl.constexpr = META[6]
    ss0: tl.constexpr = META[7]
    stride_indices_seq: tl.constexpr = META[8]
    stride_indices_tok: tl.constexpr = META[9]
    stride_accepted: tl.constexpr = META[10]
    IS_STATE_TABLE: tl.constexpr = META[11]
    IS_SPEC_DECODING: tl.constexpr = META[12]
    K_EXACT: tl.constexpr = META[13]
    V_EXACT: tl.constexpr = META[14]
    GRID_3D: tl.constexpr = META[15]
    GRID_I32: tl.constexpr = META[16]
    EVEN_BATCH: tl.constexpr = META[17]

    nv: tl.constexpr = (V + BV - 1) // BV
    HEAD_STRIDE_I32: tl.constexpr = (H * V * K) <= 0x7FFFFFFF
    if GRID_3D:
        i_v32 = tl.program_id(0)
        i_h32 = tl.program_id(1)
        pz = tl.program_id(2).to(tl.int64)
        if EVEN_BATCH:
            i_n = (N - 1) - ((pz >> 1) + (pz & 1) * (N >> 1))
        else:
            i_n = pz
    elif GRID_I32:
        pid32 = tl.program_id(0)
        i_v32 = pid32 % nv
        rem32 = pid32 // nv
        i_h32 = rem32 % H
        i_n = (rem32 // H).to(tl.int64)
    else:
        pid = tl.program_id(0).to(tl.int64)
        i_v32 = (pid % nv).to(tl.int32)
        rem = pid // nv
        i_h32 = (rem % H).to(tl.int32)
        i_n = rem // H
    i_h = i_h32.to(tl.int64)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    seq_len = eos - bos
    if seq_len <= 0:
        return

    if BK >= 8:
        o_k2d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)[None, :]
    else:
        o_k2d = tl.arange(0, BK)[None, :]
    if BV >= 8:
        offs_v = tl.max_contiguous(tl.multiple_of(tl.arange(0, BV), BV), BV)
    else:
        offs_v = tl.arange(0, BV)
    o_v = i_v32 * BV + offs_v
    m_k2d = o_k2d < K
    m_v = o_v < V
    m_state = m_v[:, None] & m_k2d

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

    base_out = out + bos * so1 + i_h * V
    if not valid:
        zero_o = tl.zeros([BV], dtype=out.dtype.element_ty)
        for _ in range(0, seq_len):
            if V_EXACT:
                tl.store(base_out + o_v, zero_o)
            else:
                tl.store(base_out + o_v, zero_o, mask=m_v)
            base_out += so1
        return

    head_state_off = (i_h32 * (V * K)) if HEAD_STRIDE_I32 else (i_h * (V * K))
    tile_off0 = (
        (o_v[:, None] * K + o_k2d)
        if HEAD_STRIDE_I32
        else (o_v.to(tl.int64)[:, None] * K + o_k2d.to(tl.int64))
    )
    if K_EXACT and V_EXACT:
        b_state = tl.load(state + state_idx * ss0 + head_state_off + tile_off0).to(
            tl.float32
        )
    else:
        b_state = tl.load(
            state + state_idx * ss0 + head_state_off + tile_off0,
            mask=m_state,
            other=0.0,
        ).to(tl.float32)

    ROW_STRIDE: tl.constexpr = 3 * BK + 4
    PREP_STEP: tl.constexpr = H * ROW_STRIDE
    p_prep = prep_buf + (bos * H + i_h) * ROW_STRIDE
    base_v = v + bos * sv1 + i_h * V
    p_sidx_row = state_indices + i_n * stride_indices_seq

    for i_t in range(0, seq_len):
        b_decay = tl.load(tl.broadcast_to(p_prep + 2 * BK + o_k2d, [BV, BK]))
        b_state *= b_decay

        b_k = tl.load(tl.broadcast_to(p_prep + BK + o_k2d, [BV, BK]))
        b_beta = tl.load(p_prep + 3 * BK)
        if V_EXACT:
            b_v = tl.load(base_v + o_v).to(tl.float32)
        else:
            b_v = tl.load(base_v + o_v, mask=m_v, other=0.0).to(tl.float32)
        b_v = (b_v - tl.sum(b_state * b_k, 1)) * b_beta
        b_state = tl.fma(b_v[:, None], b_k, b_state)

        b_q = tl.load(tl.broadcast_to(p_prep + o_k2d, [BV, BK]))
        b_out = tl.sum(b_state * b_q, 1)
        if V_EXACT:
            tl.store(base_out + o_v, b_out.to(out.dtype.element_ty))
        else:
            tl.store(base_out + o_v, b_out.to(out.dtype.element_ty), mask=m_v)

        if IS_STATE_TABLE:
            col_ok = i_t < indices_width
            dest_idx = tl.load(
                p_sidx_row + i_t * stride_indices_tok,
                mask=col_ok,
                other=0,
            ).to(tl.int64)
            if col_ok & (dest_idx > 0) & (dest_idx < pool):
                tile_off = (
                    (o_v[:, None] * K + o_k2d)
                    if HEAD_STRIDE_I32
                    else (o_v.to(tl.int64)[:, None] * K + o_k2d.to(tl.int64))
                )
                p_sd = state + dest_idx * ss0 + head_state_off + tile_off
                if K_EXACT and V_EXACT:
                    tl.store(p_sd, b_state.to(state.dtype.element_ty))
                else:
                    tl.store(p_sd, b_state.to(state.dtype.element_ty), mask=m_state)
        elif i_t == seq_len - 1:
            tile_off = (
                (o_v[:, None] * K + o_k2d)
                if HEAD_STRIDE_I32
                else (o_v.to(tl.int64)[:, None] * K + o_k2d.to(tl.int64))
            )
            p_sd = state + state_idx * ss0 + head_state_off + tile_off
            if K_EXACT and V_EXACT:
                tl.store(p_sd, b_state.to(state.dtype.element_ty))
            else:
                tl.store(p_sd, b_state.to(state.dtype.element_ty), mask=m_state)

        p_prep += PREP_STEP
        base_v += sv1
        base_out += so1


@lru_cache(maxsize=1)
def _mthreads_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny_fp32": (16, 4, 1),
        "small_fp32": (16, 4, 1),
        "wide_fp32": (64, 8, 1),
        "tiny_half": (16, 4, 1),
        "small_half": (32, 4, 1),
        "wide_half": (32, 4, 1),
        "stage2_fp32": (8, 4, 1),
        "stage2_half": (16, 4, 1),
    }
    for prof in tuple(policies):
        cfgs = runtime.get_tuned_config(f"fused_recurrent_kda_fwd_{prof}") or []
        if cfgs:
            cfg = cfgs[0]
            kw = cfg.kwargs or {}
            bv = int(kw.get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_mthreads_launch_params(
    N: int,
    H: int,
    V: int,
    act_dtype: torch.dtype,
    state_dtype: torch.dtype,
    use_two_stage: bool,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _mthreads_tuned_policies()
    if use_two_stage:
        key = (
            "stage2_fp32"
            if (act_dtype == torch.float32 or state_dtype == torch.float32)
            else "stage2_half"
        )
        bv, w, s = policies[key]
        return min(max_bv, bv), w, s

    nh = N * H
    if act_dtype == torch.float32 or state_dtype == torch.float32:
        if nh <= 128:
            key = "tiny_fp32"
        elif nh <= 512:
            key = "small_fp32"
        else:
            key = "wide_fp32"
    else:
        if nh <= 128:
            key = "tiny_half"
        elif nh <= 512:
            key = "small_half"
        else:
            key = "wide_half"
    bv, w, s = policies[key]
    return min(max_bv, bv), w, s


@lru_cache(maxsize=512, typed=True)
def _resolve_mthreads_kda_fwd_plan(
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
    plan = _resolve_kda_fwd_plan(
        q_meta,
        k_meta,
        v_meta,
        g_meta,
        b_meta,
        h0_meta,
        cu_meta,
        idx_meta,
        acc_meta,
        A_meta,
        dt_meta,
        out_meta,
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        lower_bound,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
    )
    (
        is_empty,
        out_shape,
        out_dtype,
        _grid,
        meta,
        _launch_cfg,
        N,
        T,
        pool,
        indices_width,
        scale_f,
        lb_f,
    ) = plan
    if is_empty:
        return (
            True,
            out_shape,
            out_dtype,
            None,
            None,
            None,
            (0, 0),
            0,
            0,
            0,
            0,
            scale_f,
            lb_f,
            None,
        )

    H = meta[0]
    K = meta[1]
    V = meta[2]
    BK = meta[3]
    th_total = T * H
    use_two_stage = (
        T > N and N * H >= 192 and V > 16 and BK >= 8 and th_total <= _TWO_STAGE_MAX_TH
    )
    bv, num_warps, num_stages = _select_mthreads_launch_params(
        N, H, V, q_meta[2], h0_meta[2], use_two_stage
    )
    nv = (V + bv - 1) // bv
    total_blocks = nv * H * N
    grid_3d = H <= _MAX_GRID_YZ and N <= _MAX_GRID_YZ
    grid_i32 = total_blocks <= _MAX_INT32
    mthreads_grid = (nv, H, N) if grid_3d else (total_blocks, 1, 1)
    k_exact = K == BK
    v_exact = V % bv == 0
    sb_tok = b_meta[1][1]
    mthreads_meta = (
        meta[:4]
        + (bv,)
        + meta[5:21]
        + (
            k_exact,
            v_exact,
            grid_3d,
            grid_i32,
        )
    )
    two_stage_spec = None
    even_batch = False
    grid_2d_h = False
    if use_two_stage:
        grid_2d_h = (
            H % _PREP_ROWS == 0
            and T <= _MAX_GRID_YZ
            and (H // _PREP_ROWS) <= _MAX_GRID_YZ
        )
        prep_grid = (
            (T, H // _PREP_ROWS, 1)
            if grid_2d_h
            else ((th_total + _PREP_ROWS - 1) // _PREP_ROWS, 1, 1)
        )
        even_batch = grid_3d and N >= 4 and (N & 1) == 0
        prep_meta = (
            H,
            K,
            BK,
            meta[5],
            meta[6],
            meta[8],
            meta[16],
            meta[17],
            meta[18],
            meta[19],
            meta[20],
            k_exact,
            _PREP_ROWS,
            grid_2d_h,
        )
        state_meta = (
            H,
            K,
            V,
            BK,
            bv,
            meta[7],
            meta[9],
            meta[10],
            meta[11],
            meta[12],
            meta[13],
            meta[14],
            meta[15],
            k_exact,
            v_exact,
            grid_3d,
            grid_i32,
            even_batch,
        )
        two_stage_spec = (
            th_total,
            3 * BK + 4,
            prep_grid,
            prep_meta,
            state_meta,
        )

    plan_sig = (
        q_meta[3].index,
        q_meta[2],
        k_meta[2],
        v_meta[2],
        g_meta[2],
        b_meta[2],
        A_meta[2] if (use_gate_in_kernel and A_meta is not None) else None,
        dt_meta[2] if (use_gate_in_kernel and dt_meta is not None) else None,
        out_dtype,
        h0_meta[2],
        cu_meta[2],
        idx_meta[2],
        acc_meta[2] if acc_meta is not None else None,
        _I32_MIN <= th_total <= _I32_MAX,
        _I32_MIN <= N <= _I32_MAX,
        _I32_MIN <= pool <= _I32_MAX,
        _I32_MIN <= indices_width <= _I32_MAX,
        _I32_MIN <= sb_tok <= _I32_MAX,
        use_two_stage,
        grid_2d_h,
        even_batch,
        mthreads_meta,
        num_warps,
        num_stages,
    )
    return (
        False,
        out_shape,
        out_dtype,
        mthreads_grid,
        mthreads_meta,
        two_stage_spec,
        (num_warps, num_stages),
        N,
        pool,
        indices_width,
        sb_tok,
        scale_f,
        lb_f,
        plan_sig,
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
    logger.debug("GEMS_MTHREADS FUSED_RECURRENT_KDA_FWD")
    if not (
        isinstance(q, torch.Tensor)
        and isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
        and isinstance(g, torch.Tensor)
        and isinstance(beta, torch.Tensor)
    ):
        raise ValueError("q, k, v, g, and beta must be torch.Tensor.")
    if (
        (initial_state is not None and not isinstance(initial_state, torch.Tensor))
        or (cu_seqlens is not None and not isinstance(cu_seqlens, torch.Tensor))
        or (
            ssm_state_indices is not None
            and not isinstance(ssm_state_indices, torch.Tensor)
        )
        or (
            num_accepted_tokens is not None
            and not isinstance(num_accepted_tokens, torch.Tensor)
        )
        or (A_log is not None and not isinstance(A_log, torch.Tensor))
        or (dt_bias is not None and not isinstance(dt_bias, torch.Tensor))
        or (out is not None and not isinstance(out, torch.Tensor))
    ):
        raise ValueError("Optional tensor arguments must be torch.Tensor or None.")
    if isinstance(scale, bool) or (
        use_gate_in_kernel and isinstance(lower_bound, bool)
    ):
        raise ValueError("`scale` and `lower_bound` must not be bool.")

    if torch.is_grad_enabled() and (
        q.requires_grad
        or k.requires_grad
        or v.requires_grad
        or g.requires_grad
        or beta.requires_grad
        or (initial_state is not None and initial_state.requires_grad)
        or (use_gate_in_kernel and A_log is not None and A_log.requires_grad)
        or (use_gate_in_kernel and dt_bias is not None and dt_bias.requires_grad)
        or (out is not None and out.requires_grad)
    ):
        raise NotImplementedError("fused_recurrent_kda_fwd is inference-only.")

    A_t = A_log if use_gate_in_kernel else None
    dt_t = dt_bias if use_gate_in_kernel else None
    (
        is_empty,
        out_shape,
        out_dtype,
        grid,
        mthreads_meta,
        two_stage_spec,
        launch_cfg,
        N,
        pool,
        indices_width,
        sb_tok,
        scale_f,
        lb_f,
        plan_sig,
    ) = _resolve_mthreads_kda_fwd_plan(
        _tensor_meta(q),
        _tensor_meta(k),
        _tensor_meta(v),
        _tensor_meta(g),
        _tensor_meta(beta),
        _tensor_meta(initial_state),
        _tensor_meta(cu_seqlens),
        _tensor_meta(ssm_state_indices),
        _tensor_meta(num_accepted_tokens),
        _tensor_meta(A_t),
        _tensor_meta(dt_t),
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
    inst_mode = bool(
        _COMPILATION_KNOBS is not None and _COMPILATION_KNOBS.instrumentation_mode
    )

    if two_stage_spec is not None and not _mthreads_kda_fwd_kernel.pre_run_hooks:
        th_total, prep_cols, prep_grid, prep_meta, state_meta = two_stage_spec
        prep_buf = torch.empty((th_total, prep_cols), dtype=torch.float32, device=dev)
        prep_args = (
            q,
            k,
            g,
            beta,
            A_t,
            dt_t,
            prep_buf,
            th_total,
            scale_f,
            lb_f,
            sb_tok,
            prep_meta,
        )
        state_args = (
            prep_buf,
            v,
            out,
            initial_state,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            N,
            pool,
            indices_width,
            state_meta,
        )
        if (
            _mthreads_kda_prep_kernel.pre_run_hooks
            or _mthreads_kda_state_kernel.pre_run_hooks
            or inst_mode
        ):
            with torch_device_fn.device(dev):
                _mthreads_kda_prep_kernel[prep_grid](
                    *prep_args,
                    num_warps=_PREP_WARPS,
                    num_stages=_PREP_STAGES,
                )
                _mthreads_kda_state_kernel[grid](
                    *state_args,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            return out, initial_state

        two_stage_tensors = (
            q,
            k,
            v,
            g,
            beta,
            A_t,
            dt_t,
            out,
            initial_state,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            prep_buf,
        )
        ptrs = tuple(0 if t is None else t.data_ptr() for t in two_stage_tensors)
        align, alias_sig = _musa_ptr_key(ptrs)
        cache_key = (plan_sig, align, alias_sig)
        with decode_launch_lock:
            compiled_pair = decode_launch_cache.get(cache_key)
            if compiled_pair is not None:
                decode_launch_cache.move_to_end(cache_key)

        if compiled_pair is not None and torch_device_fn.current_device() == dev.index:
            c_prep, c_state = compiled_pair
            c_prep[prep_grid](*prep_args)
            c_state[grid](*state_args)
            return out, initial_state

        with torch_device_fn.device(dev):
            if compiled_pair is None:
                c_prep = _mthreads_kda_prep_kernel[prep_grid](
                    *prep_args,
                    num_warps=_PREP_WARPS,
                    num_stages=_PREP_STAGES,
                )
                c_state = _mthreads_kda_state_kernel[grid](
                    *state_args,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
                compiled_pair = (c_prep, c_state)
                with decode_launch_lock:
                    decode_launch_cache.setdefault(cache_key, compiled_pair)
                    decode_launch_cache.move_to_end(cache_key)
                    if len(decode_launch_cache) > DECODE_CACHE_SIZE:
                        decode_launch_cache.popitem(last=False)
            else:
                c_prep, c_state = compiled_pair
                c_prep[prep_grid](*prep_args)
                c_state[grid](*state_args)
        return out, initial_state

    tensors = (
        q,
        k,
        v,
        g,
        beta,
        A_t,
        dt_t,
        out,
        initial_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
    )
    launch_args = (
        *tensors,
        scale_f,
        lb_f,
        pool,
        indices_width,
        sb_tok,
        mthreads_meta,
    )
    if _mthreads_kda_fwd_kernel.pre_run_hooks or inst_mode:
        with torch_device_fn.device(dev):
            _mthreads_kda_fwd_kernel[grid](
                *launch_args,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return out, initial_state

    ptrs = tuple(0 if t is None else t.data_ptr() for t in tensors)
    align, alias_sig = _musa_ptr_key(ptrs)
    cache_key = (plan_sig, align, alias_sig)
    with decode_launch_lock:
        compiled = decode_launch_cache.get(cache_key)
        if compiled is not None:
            decode_launch_cache.move_to_end(cache_key)

    if compiled is not None and torch_device_fn.current_device() == dev.index:
        compiled[grid](*launch_args)
        return out, initial_state

    with torch_device_fn.device(dev):
        if compiled is None:
            compiled = _mthreads_kda_fwd_kernel[grid](
                *launch_args,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            with decode_launch_lock:
                decode_launch_cache.setdefault(cache_key, compiled)
                decode_launch_cache.move_to_end(cache_key)
                if len(decode_launch_cache) > DECODE_CACHE_SIZE:
                    decode_launch_cache.popitem(last=False)
        else:
            compiled[grid](*launch_args)
    return out, initial_state


__all__ = ["fused_recurrent_kda_fwd"]
