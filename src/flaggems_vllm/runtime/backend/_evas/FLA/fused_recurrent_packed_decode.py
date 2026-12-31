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
"""EVAS packed single-token GDN decode kernel with pure int32 indexing."""

import logging
import math

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor
from ._offsets import check_offsets
from .triton_ops_helper import exp

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _round_beta(x, DTYPE: tl.constexpr):
    """Preserve explicit low-precision sigmoid(b) rounding without compiler elision."""
    bits = x.to(tl.uint32, bitcast=True)
    if DTYPE == tl.bfloat16:
        rounded = (bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000
        result = rounded.to(tl.float32, bitcast=True)
    elif DTYPE == tl.float16:
        rounded = (bits + 4095 + ((bits >> 13) & 1)) & 0xFFFFE000
        normal = rounded.to(tl.float32, bitcast=True)
        scaled = x * 16777216.0
        lower = tl.floor(scaled)
        fraction = scaled - lower
        up = (fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))
        subnormal = (lower + up.to(tl.float32)) * 5.960464477539063e-8
        result = tl.where(x < 6.103515625e-5, subnormal, normal)
    else:
        result = x
    return tl.where(x != x, x, result)


@libentry()
@triton.jit
def _packed_decode_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    ssm_state_indices,
    scale,
    pool,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    SPLIT_GRID: tl.constexpr,
):
    i_v = tl.program_id(0)
    if SPLIT_GRID:
        i_hv = tl.program_id(1)
        i_n = tl.program_id(2)
    else:
        i_nh = tl.program_id(1)
        i_n = i_nh // HV
        i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq)
    p_o = o + (i_n * HV + i_hv) * V + o_v

    # NULL_BLOCK_ID=0 and negative slots are padding; out-of-range slots also skip.
    if state_idx <= 0 or state_idx >= pool:
        zero = tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty)
        tl.store(p_o, zero, mask=mask_v)
        return

    p_h0 = (
        h0
        + state_idx * stride_init_state_token
        + i_hv * V * K
        + o_v[:, None] * K
        + o_k[None, :]
    )
    b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

    p_mixed = mixed_qkv + i_n * stride_mixed_qkv_tok
    q_off = i_h * K + o_k
    k_off = (H * K) + i_h * K + o_k
    v_off = (2 * H * K) + i_hv * V + o_v
    b_q = tl.load(p_mixed + q_off, mask=mask_k, other=0.0).to(tl.float32)
    b_k = tl.load(p_mixed + k_off, mask=mask_k, other=0.0).to(tl.float32)
    b_v = tl.load(p_mixed + v_off, mask=mask_v, other=0.0).to(tl.float32)

    if USE_QK_L2NORM_IN_KERNEL:
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q, 0) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k, 0) + 1e-6)
    b_q = b_q * scale

    # Keep scalar gate math on 1-element vectors so exp/log lower cleanly on EVAS.
    v1 = tl.arange(0, 1)
    a_val = tl.load(a + i_n * stride_a_tok + i_hv + v1).to(tl.float32)
    b_val = tl.load(b + i_n * stride_b_tok + i_hv + v1).to(tl.float32)
    A_log_val = tl.load(A_log + i_hv + v1).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv + v1).to(tl.float32)

    x = a_val + dt_bias_val
    xc = tl.minimum(x, SOFTPLUS_THRESHOLD)
    m_sp = tl.maximum(xc, 0.0)
    sp = m_sp + tl.log(exp(-m_sp) + exp(xc - m_sp))
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, sp, x)
    g_val = -exp(A_log_val) * softplus_x
    decay = exp(g_val)

    beta_raw = 1.0 / (1.0 + exp(-b_val))
    beta_val = _round_beta(beta_raw, b.dtype.element_ty)

    b_h = b_h * decay[None, :]
    b_v = b_v - tl.sum(b_h * b_k[None, :], 1)
    b_v = b_v * beta_val
    b_h = b_h + b_v[:, None] * b_k[None, :]
    b_o = tl.sum(b_h * b_q[None, :], 1)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    p_ht = (
        ht
        + state_idx * stride_final_state_token
        + i_hv * V * K
        + o_v[:, None] * K
        + o_k[None, :]
    )
    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


def _prepare_readonly(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize split non-contiguous or offset views safely for LPU kernels."""
    if (
        tensor.device.type == "lpu"
        and tensor.split_dim() != -1
        and (not tensor.is_contiguous() or tensor.storage_offset() != 0)
    ):
        return tensor.contiguous()
    return tensor


def fused_recurrent_gated_delta_rule_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EVAS single-token packed GDN decode updating [pool, HV, V, K] state in place."""
    logger.debug("GEMS_EVAS FUSED_RECURRENT_GATED_DELTA_RULE_PACKED_DECODE")

    if any(
        t.dtype not in _FLOAT_DTYPES
        for t in (mixed_qkv, a, b, A_log, dt_bias, initial_state, out)
    ):
        raise NotImplementedError("Packed decode supports FP16, BF16 and FP32.")
    if ssm_state_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("State indices must be int32 or int64.")
    if mixed_qkv.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        raise ValueError("mixed_qkv, a and b must be 2D tensors.")
    if A_log.ndim != 1 or dt_bias.ndim != 1 or ssm_state_indices.ndim != 1:
        raise ValueError("A_log, dt_bias and state indices must be 1D tensors.")
    if initial_state.ndim != 4:
        raise ValueError("initial_state must be a 4D tensor.")

    B = mixed_qkv.shape[0]
    pool, HV, V, K = initial_state.shape
    if min(HV, V, K) <= 0:
        raise ValueError("State head and feature dimensions must be positive.")
    if K > 256:
        raise NotImplementedError("Packed decode supports K <= 256.")
    if a.shape != (B, HV) or b.shape != (B, HV) or ssm_state_indices.shape != (B,):
        raise ValueError("Mismatched batch or head dimensions.")
    if A_log.shape != (HV,) or dt_bias.shape != (HV,):
        raise ValueError("A_log and dt_bias must have HV elements.")
    if out.shape != (B, 1, HV, V):
        raise ValueError("out must have shape (B, 1, HV, V).")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous.")

    sm, sa, sb, sh = (
        mixed_qkv.stride(),
        a.stride(),
        b.stride(),
        initial_state.stride(),
    )
    if B and mixed_qkv.shape[1] and sm[1] != 1:
        raise ValueError("mixed_qkv must be contiguous in the last dim.")
    if B and (sa[1] != 1 or sb[1] != 1):
        raise ValueError("a/b must be contiguous in the last dim.")
    if A_log.stride(0) != 1 or dt_bias.stride(0) != 1:
        raise ValueError("A_log/dt_bias must be contiguous.")
    if sh[3] != 1 or sh[2] != K or sh[1] != V * K or sh[0] < HV * V * K:
        raise ValueError("State must have dense HV/V/K dimensions and disjoint rows.")

    dev = mixed_qkv.device
    for tensor in (a, b, A_log, dt_bias, initial_state, out, ssm_state_indices):
        if tensor.device != dev:
            raise ValueError("All inputs must be on the same device.")

    qk_dim = mixed_qkv.shape[1] - HV * V
    if qk_dim <= 0 or qk_dim % (2 * K):
        raise ValueError("Packed Q/K width must be a positive multiple of 2*K.")
    H = qk_dim // (2 * K)
    if HV % H:
        raise ValueError("HV must be divisible by H.")
    if scale is None:
        scale = K**-0.5
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("scale must be finite and positive.")

    if B == 0:
        return out, initial_state

    check_offsets(initial_state, mixed_qkv, a, b, out, ssm_state_indices)
    mixed_w = _prepare_readonly(mixed_qkv)
    a_w = _prepare_readonly(a)
    b_w = _prepare_readonly(b)
    A_log_w = _prepare_readonly(A_log)
    dt_bias_w = _prepare_readonly(dt_bias)

    idx_w = ssm_state_indices
    if idx_w.dtype != torch.int32 or not idx_w.is_contiguous():
        idx_w = cast_tensor(idx_w.contiguous(), torch.int32)
    idx_w = _prepare_readonly(idx_w)

    # Ensure state is writable cleanly on LPU when split with non-zero offset.
    need_state_copy = (
        initial_state.device.type == "lpu"
        and initial_state.split_dim() != -1
        and (not initial_state.is_contiguous() or initial_state.storage_offset() != 0)
    )
    state_w = initial_state.contiguous() if need_state_copy else initial_state

    BK = max(triton.next_power_of_2(K), 2)
    BV = min(max(triton.next_power_of_2(V), 2), 16)
    NV = triton.cdiv(V, BV)
    split_grid = B * HV > 65535
    grid = (NV, HV, B) if split_grid else (NV, B * HV)

    with torch_device_fn.device(dev):
        _packed_decode_kernel[grid](
            mixed_w,
            a_w,
            b_w,
            A_log_w,
            dt_bias_w,
            out,
            state_w,
            state_w,
            idx_w,
            float(scale),
            pool,
            mixed_w.stride(0),
            a_w.stride(0),
            b_w.stride(0),
            state_w.stride(0),
            state_w.stride(0),
            idx_w.stride(0),
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=BK,
            BV=BV,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=bool(use_qk_l2norm_in_kernel),
            SPLIT_GRID=split_grid,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )

    if need_state_copy:
        initial_state.copy_(state_w)
    return out, initial_state
