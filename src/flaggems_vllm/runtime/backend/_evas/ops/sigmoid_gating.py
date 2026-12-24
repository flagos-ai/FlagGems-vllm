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

# SPDX-License-Identifier: Apache-2.0
# Retains the recurrent formulation from flash-linear-attention (MIT):
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang.
"""EVAS fused sigmoid gating delta rule update aligned to the vLLM/upstream contract.

Uses pure int32 addressing and 1-element vector exponentials required by EVAS EPU,
preserving the [pool, HV, V, K] / 2D [pool, >=HV*V*K] state layout, NULL_BLOCK_ID=0
semantics, GDN + KDA modes, speculative decoding tables, and tuple (o, final_state) API.
"""

from __future__ import annotations

import logging
import math

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.ops.FLA.fused_sigmoid_gating_delta_rule_update import (
    _resolve_launch_plan,
    _tensor_meta,
)
from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor
from ..FLA._offsets import check_offsets
from ..FLA.triton_ops_helper import exp

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["N", "T", "pool", "indices_width"])
def _evas_gdn_update_kernel(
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
    N,
    T,
    pool,
    indices_width,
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

    nv: tl.constexpr = (V + BV - 1) // BV
    pid = tl.program_id(0)
    i_v = pid % nv
    i_nh = pid // nv
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n * stride_cu)
        eos = tl.load(cu_seqlens + (i_n + 1) * stride_cu)
        seq_len = eos - bos
        batch = 0
        tok0 = bos
        global_tok0 = bos
    else:
        seq_len = T
        batch = i_n
        tok0 = 0
        global_tok0 = i_n * T

    if seq_len <= 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    v1 = tl.arange(0, 1)

    p_o = o + (global_tok0 * HV + i_hv) * V + o_v
    final_state_stride: tl.constexpr = HV * V * K
    state_sub_offsets = i_hv * ss1 + o_v[:, None] * ss2 + o_k[None, :] * ss3

    state_idx = i_n
    valid = True
    if IS_CONTINUOUS_BATCHING:
        if IS_SPEC_DECODING:
            init_col = tl.load(num_accepted_tokens + i_n * stride_accepted) - 1
            col_ok = (init_col >= 0) & (init_col < indices_width)
            safe_col = tl.where(col_ok, init_col, 0)
            state_idx = tl.load(
                ssm_state_indices
                + i_n * stride_indices_seq
                + safe_col * stride_indices_tok,
                mask=col_ok,
                other=0,
            )
            valid = col_ok & (state_idx > 0) & (state_idx < pool)
        else:
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq)
            valid = (state_idx > 0) & (state_idx < pool)
    elif TOKEN_MAJOR_UNINDEXED_H0:
        state_idx = global_tok0

    if not valid:
        zero_o = tl.zeros([BV], dtype=o.dtype.element_ty)
        for i_t in range(0, seq_len):
            tl.store(p_o, zero_o, mask=mask_v)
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
            p_o += HV * V
        return

    if USE_INITIAL_STATE:
        p_h0 = h0 + state_idx * ss0 + state_sub_offsets
        b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)
    else:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)

    # Keep scalar gate parameters on 1-element vectors so exp/log lower on EVAS.
    neg_A = -exp(tl.load(A_log + i_hv * sA0 + v1).to(tl.float32))
    if not IS_KDA:
        dt_bias_val = tl.load(dt_bias + i_hv * sdt0 + v1).to(tl.float32)
    else:
        dt_bias_val = tl.load(
            dt_bias + i_hv * sdt0 + o_k * sdt1, mask=mask_k, other=0.0
        ).to(tl.float32)

    p_q = q + batch * sq0 + tok0 * sq1 + i_h * sq2 + o_k * sq3
    p_k = k + batch * sk0 + tok0 * sk1 + i_h * sk2 + o_k * sk3
    p_v = v + batch * sv0 + tok0 * sv1 + i_hv * sv2 + o_v * sv3
    p_b = b + batch * sb0 + tok0 * sb1 + i_hv * sb2
    if not IS_KDA:
        p_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2
    else:
        p_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2 + o_k * sa3

    for i_t in range(0, seq_len):
        b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
        b_b = tl.load(p_b + v1).to(tl.float32)

        if not IS_KDA:
            a_val = tl.load(p_a + v1).to(tl.float32)
        else:
            a_val = tl.load(p_a, mask=mask_k, other=0.0).to(tl.float32)

        x = a_val + dt_bias_val
        if UNIT_BETA:
            xc = tl.minimum(x, threshold)
            m_sp = tl.maximum(xc, 0.0)
            sp_val = m_sp + tl.log(exp(-m_sp) + exp(xc - m_sp))
            softplus_x = tl.where(x <= threshold, sp_val, x)
        else:
            bx = beta * x
            bxc = tl.minimum(bx, threshold)
            m_sp = tl.maximum(bxc, 0.0)
            sp_val = inv_beta * (m_sp + tl.log(exp(-m_sp) + exp(bxc - m_sp)))
            softplus_x = tl.where(bx <= threshold, sp_val, x)

        b_g = neg_A * softplus_x
        b_beta = 1.0 / (1.0 + exp(-b_b))

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q, 0) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k, 0) + 1e-6)
        b_q = b_q * scale

        b_h = b_h * exp(b_g)[None, :]
        b_v = b_v - tl.sum(b_h * b_k[None, :], 1)
        b_v = b_v * b_beta
        b_h = b_h + b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            if IS_STATE_TABLE:
                col_in_bounds = i_t < indices_width
                safe_col = tl.where(col_in_bounds, i_t, 0)
                final_state_idx = tl.load(
                    ssm_state_indices
                    + i_n * stride_indices_seq
                    + safe_col * stride_indices_tok,
                    mask=col_in_bounds,
                    other=0,
                )
                valid_store = (
                    col_in_bounds.to(tl.int32)
                    * (final_state_idx > 0).to(tl.int32)
                    * (final_state_idx < pool).to(tl.int32)
                )
                if valid_store != 0:
                    p_ht = ht + final_state_idx * ss0 + state_sub_offsets
                    tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mask_h)
            elif i_t == seq_len - 1:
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

        p_q += sq1
        p_k += sk1
        p_v += sv1
        p_a += sa1
        p_b += sb1
        p_o += HV * V


def _prepare_readonly_float(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize non-unit-last-stride or split offset views for EVAS kernels."""
    if tensor.ndim > 0 and tensor.stride(-1) != 1:
        return tensor.contiguous()
    if (
        tensor.device.type == "lpu"
        and tensor.split_dim() != -1
        and (not tensor.is_contiguous() or tensor.storage_offset() != 0)
    ):
        return tensor.contiguous()
    return tensor


def _prepare_index_i32(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.dtype != torch.int32 or not tensor.is_contiguous():
        tensor = cast_tensor(tensor.contiguous(), torch.int32)
    if (
        tensor.device.type == "lpu"
        and tensor.split_dim() != -1
        and (not tensor.is_contiguous() or tensor.storage_offset() != 0)
    ):
        tensor = tensor.contiguous()
    return tensor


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
    """EVAS fused sigmoid gating delta rule update matching the vLLM contract."""
    logger.debug("GEMS_EVAS FUSED_SIGMOID_GATING_DELTA_RULE_UPDATE")
    if isinstance(beta, bool) or isinstance(threshold, bool) or isinstance(scale, bool):
        raise ValueError("`beta`, `threshold`, and `scale` must not be bool.")

    # Validate shapes, dtypes, devices, and non-overlapping strides on original inputs.
    plan = _resolve_launch_plan(
        _tensor_meta(q),
        _tensor_meta(k),
        _tensor_meta(v),
        _tensor_meta(A_log),
        _tensor_meta(a),
        _tensor_meta(b),
        _tensor_meta(dt_bias),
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

    check_offsets(
        q,
        k,
        v,
        a,
        b,
        initial_state,
        ssm_state_indices,
        sizes=() if inplace_final_state else (math.prod(final_shape),),
    )
    dev = q.device
    o = torch.zeros(v_shape, dtype=q_dtype, device=dev)
    final_state = (
        initial_state
        if inplace_final_state
        else torch.zeros(final_shape, dtype=final_dtype, device=dev)
    )
    if is_empty:
        return o, final_state

    # Materialize read-only operands with non-unit innermost strides or split offset views.
    q_w = _prepare_readonly_float(q)
    k_w = _prepare_readonly_float(k)
    v_w = _prepare_readonly_float(v)
    a_w = _prepare_readonly_float(a)
    b_w = _prepare_readonly_float(b)
    A_log_w = _prepare_readonly_float(A_log)
    dt_bias_w = _prepare_readonly_float(dt_bias)

    cu_i32 = _prepare_index_i32(cu_seqlens)
    idx_i32 = _prepare_index_i32(ssm_state_indices)
    acc_i32 = _prepare_index_i32(num_accepted_tokens)

    # Materialize initial_state only when innermost stride != 1 or LPU split view has offset.
    need_state_copy = False
    state_w = initial_state
    if initial_state is not None:
        inner_non_unit = initial_state.stride(-1) != 1
        split_non_contig = (
            initial_state.device.type == "lpu"
            and initial_state.split_dim() != -1
            and (
                not initial_state.is_contiguous() or initial_state.storage_offset() != 0
            )
        )
        if inner_non_unit or split_non_contig:
            state_w = initial_state.contiguous()
            need_state_copy = True

    # Re-resolve strides on prepared operands (preserves exact validation & cache hit rate).
    (
        _,
        _,
        _,
        _,
        _,
        _,
        meta,
        _,
        N,
        T,
        pool,
        indices_width,
    ) = _resolve_launch_plan(
        _tensor_meta(q_w),
        _tensor_meta(k_w),
        _tensor_meta(v_w),
        _tensor_meta(A_log_w),
        _tensor_meta(a_w),
        _tensor_meta(b_w),
        _tensor_meta(dt_bias_w),
        _tensor_meta(state_w),
        _tensor_meta(cu_i32),
        _tensor_meta(idx_i32),
        _tensor_meta(acc_i32),
        beta,
        threshold,
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        is_kda,
    )

    HV, K, V = meta[1], meta[2], meta[3]
    bk = max(triton.next_power_of_2(K), 2)
    bv = min(max(triton.next_power_of_2(V), 2), 16)
    nv = triton.cdiv(V, bv)
    evas_meta = meta[:4] + (bk, bv) + meta[6:]
    grid = (nv * N * HV,)

    ht_arg = state_w if inplace_final_state else final_state
    with torch_device_fn.device(dev):
        _evas_gdn_update_kernel[grid](
            A_log_w,
            a_w,
            b_w,
            dt_bias_w,
            q_w,
            k_w,
            v_w,
            o,
            state_w,
            ht_arg,
            cu_i32,
            idx_i32,
            acc_i32,
            N,
            T,
            pool,
            indices_width,
            evas_meta,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )

    if inplace_final_state and need_state_copy:
        initial_state.copy_(state_w)
    return o, final_state
