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
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
# mypy: ignore-errors
# EVAS single/dual-die adaptation of _ascend/fla/sigmoid_gating.py.
# Keeps its [slot, HV, K, V] state layout and output-only API.
import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import is_double_die_enabled
from flag_gems.runtime.backend._evas.utils.entry import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _sigmoid_gating_delta_rule_body(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    h0_indices,
    cu_seqlens,
    scale,
    T,
    i_v,
    i_nh,
    HEAD_BASE: tl.constexpr,
    GLOBAL_HV: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """
    Fused kernel that combines sigmoid gating computation with recurrent delta rule update.
    """
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = (HEAD_BASE + i_hv) // (GLOBAL_HV // H)

    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_b = b + bos * HV + i_hv
    p_o = o + (bos * HV + i_hv) * V + o_v

    # Gating computation pointers
    p_A_log = A_log + i_hv
    p_a = a + bos * HV + i_hv
    p_dt_bias = dt_bias + i_hv

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        idx = tl.load(h0_indices + i_n)
        tmp0 = tl.where(idx < 0, 0, idx)
        p_h0 = (
            h0_source
            + tmp0 * HV * K * V
            + i_hv * K * V
            + o_k[:, None] * V
            + o_v[None, :]
        )
        temp1 = tl.load(p_h0, mask=mask_h & (idx >= 0), other=0).to(tl.float32)
        b_h = temp1

    for i in range(0, T):
        # Load inputs
        b_q = tl.load(p_q + i * H * K, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k + i * H * K, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v + i * HV * V, mask=mask_v, other=0).to(tl.float32)
        b_b = tl.load(p_b + i * HV).to(tl.float32)

        # Compute sigmoid gating
        # Load gating parameters
        # Keep the gate exponential on the tensor path even for a one-head
        # shard: a constant-address scalar load leaves math.exp unlowered.
        b_A_log = tl.load(p_A_log + tl.arange(0, 1)).to(tl.float32)
        b_a = tl.load(p_a + i * HV).to(tl.float32)
        b_dt_bias = tl.load(p_dt_bias).to(tl.float32)

        # Compute g = -exp(A_log) * softplus(a + dt_bias)
        x = b_a + b_dt_bias
        beta_x = softplus_beta * x
        # Apply softplus with numerical stability
        softplus_x = tl.where(
            beta_x <= softplus_threshold,
            (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
            x,
        )
        b_g = -tl.exp(b_A_log) * softplus_x

        # Compute beta = sigmoid(b)
        b_beta = 1.0 / (1.0 + tl.exp(-b_b))

        # Apply L2 normalization if enabled
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / (tl.sqrt(tl.sum(b_q * b_q)) + 1e-6)
            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k)) + 1e-6)

        b_q = b_q * scale

        # Apply gating to hidden state: h *= exp(g)
        b_h *= tl.exp(b_g)

        # Delta rule: v -= sum(h * k, dim=0)
        b_v -= tl.sum(b_h * b_k[:, None], 0)

        # Apply beta gating: v *= beta
        b_v *= b_beta

        # Update hidden state: h += k[:, None] * v[None, :]
        b_h += b_k[:, None] * b_v[None, :]

        # Compute output: o = sum(h * q, dim=0)
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o + i * HV * V, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    # Store final state back to the selected cache slot.
    if USE_INITIAL_STATE:
        idx = tl.load(h0_indices + i_n)
        if idx >= 0:
            p_h0 = (
                h0_source
                + idx * HV * K * V
                + i_hv * K * V
                + o_k[:, None] * V
                + o_v[None, :]
            )
            tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)


@libentry()
@triton.jit(do_not_specialize=["T"])
def _sigmoid_gating_single_kernel(
    A_log,
    a,
    dt_bias,
    q,
    k,
    v,
    b,
    o,
    state,
    indices,
    cu_seqlens,
    softplus_beta,
    softplus_threshold,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    _sigmoid_gating_delta_rule_body(
        A_log,
        a,
        dt_bias,
        softplus_beta,
        softplus_threshold,
        q,
        k,
        v,
        b,
        o,
        state,
        indices,
        cu_seqlens,
        scale,
        T,
        tl.program_id(1),
        tl.program_id(0),
        0,
        HV,
        B,
        H,
        HV,
        K,
        V,
        BK,
        BV,
        USE_INITIAL_STATE,
        USE_QK_L2NORM_IN_KERNEL,
        IS_VARLEN,
    )


def _check_lpu(tensor, ref_device):
    """Every operand must live on the same LPU device."""
    if tensor.device != ref_device or tensor.device.type != "lpu":
        raise ValueError("all tensors must be on the same LPU device")


def _dense(tensor, ref_device):
    """Placement-check a small operand and make it dense for the kernel."""
    _check_lpu(tensor, ref_device)
    return tensor.contiguous()


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    softplus_beta: float,
    softplus_threshold: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: float = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor = None,
):
    """Update [slots, HV, K, V] state in place and return [B, T, HV, V].

    Dual-die output is split on HV (axis 2). Each sequence must own a distinct
    valid nonnegative state slot; negative slots use zero state without writeback.
    Packed sequence boundaries must cover the token axis and fit in int32.
    Small operands are materialised here; the state is re-sharded downstream,
    so it is the one input that need not be dense on entry.
    """

    logger.debug("GEMS_EVAS FUSED_SIGMOID_GATING_DELTA_RULE_UPDATE")
    # q/k/v/a/b/A_log/dt_bias: token-major operands, addressed with dense strides.
    if q.ndim != 4 or k.shape != q.shape:
        raise ValueError("q/k must be [B,T,H,K]")
    B, T, H, K = k.shape
    if v.ndim != 4 or v.shape[:2] != (B, T):
        raise ValueError("v must be [B,T,HV,V] over the same token axis")
    HV, V = v.shape[2:]
    if min(B, H, HV, K, V) <= 0 or HV % H:
        raise ValueError("invalid dimensions or HV is not divisible by H")
    for gate in (a, b):
        if tuple(gate.shape) not in ((B, T, HV), (B * T, HV)):
            raise ValueError("a/b must be [B,T,HV] or [B*T,HV]")
    if A_log.shape != (HV,) or dt_bias.shape != (HV,):
        raise ValueError("A_log/dt_bias must be [HV]")
    q, k, v, a, b, A_log, dt_bias = (
        _dense(t, q.device) for t in (q, k, v, a, b, A_log, dt_bias)
    )

    # cu_seqlens: packed sequence boundaries.
    if cu_seqlens is not None:
        if B != 1 or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError("packed sequences require B=1 and 1-D cu_seqlens")
        if cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must be an integer tensor")
        cu_seqlens = _dense(cu_seqlens, q.device)
    N = B if cu_seqlens is None else cu_seqlens.numel() - 1

    # initial_state_source: updated in place.
    if initial_state_source is not None:
        if initial_state_source.ndim != 4 or initial_state_source.shape[1:] != (
            HV,
            K,
            V,
        ):
            raise ValueError("state must be [slots,HV,K,V]")
        if initial_state_indices is None or initial_state_indices.shape != (N,):
            raise ValueError("state indices must contain one slot per sequence")
        _check_lpu(initial_state_source, q.device)
    if initial_state_indices is not None:
        if initial_state_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("initial_state_indices must be an integer tensor")
        initial_state_indices = _dense(initial_state_indices, q.device)

    if softplus_beta <= 0:
        raise ValueError("softplus_beta must be positive")

    if scale is None:
        scale = K**-0.5
    elif scale <= 0:
        raise ValueError("scale must be positive")
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 64)
    options = dict(
        B=B,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_INITIAL_STATE=initial_state_source is not None,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_VARLEN=cu_seqlens is not None,
        num_warps=1,
        num_stages=1,
    )
    dual = is_double_die_enabled() and HV > 1
    out = torch.ops.lpu.empty_with_format(
        list(v.shape),
        dtype=q.dtype,
        device=q.device,
        split_dim=2 if dual else None,
        die_affinity=None if dual else 0,
    )
    if T == 0:
        return out
    state_work = (
        initial_state_source
        if initial_state_source is None or initial_state_source.is_contiguous()
        else initial_state_source.contiguous()
    )
    _sigmoid_gating_single_kernel[(N * HV, triton.cdiv(V, BV))](
        A_log,
        a,
        dt_bias,
        q,
        k,
        v,
        b,
        out,
        state_work,
        initial_state_indices,
        cu_seqlens,
        softplus_beta,
        softplus_threshold,
        scale,
        T,
        HV=HV,
        **options,
    )
    if state_work is not initial_state_source:
        initial_state_source.copy_(state_work)
    return out
