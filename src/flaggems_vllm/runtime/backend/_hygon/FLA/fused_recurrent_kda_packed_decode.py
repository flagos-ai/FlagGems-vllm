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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.FLA.fused_recurrent_kda_packed_decode import (
    _MAX_INT32,
    _resolve_packed_decode_plan,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_MAX_GRID_YZ = 65535
_DEFAULT_HCU_STAGES = 2
_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _hygon_packed_decode_impl(
    mixed_qkv,
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    out,
    state,
    state_indices,
    META: tl.constexpr,
):
    H: tl.constexpr = META[0]
    K: tl.constexpr = META[1]
    V: tl.constexpr = META[2]
    BK: tl.constexpr = META[3]
    SUB_BV: tl.constexpr = META[4]
    UNROLL_V: tl.constexpr = META[5]
    stride_mixed_token: tl.constexpr = META[6]
    stride_g_token: tl.constexpr = META[7]
    stride_out_token: tl.constexpr = META[8]
    stride_state_token: tl.constexpr = META[9]
    USE_LOWER_BOUND: tl.constexpr = META[10]
    K_EXACT: tl.constexpr = META[11]
    V_EXACT: tl.constexpr = META[12]
    GRID_3D: tl.constexpr = META[13]
    GRID_I32: tl.constexpr = META[14]
    POOL: tl.constexpr = META[15]
    stride_beta_token: tl.constexpr = META[16]
    stride_state_indices: tl.constexpr = META[17]
    scale: tl.constexpr = META[18]
    lower_bound: tl.constexpr = META[19]
    ALIGNED_STATE: tl.constexpr = META[20]

    BV: tl.constexpr = SUB_BV * UNROLL_V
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

    if BK >= 8:
        o_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    else:
        o_k = tl.arange(0, BK)
    if SUB_BV >= 8:
        offs_sub = tl.max_contiguous(
            tl.multiple_of(tl.arange(0, SUB_BV), SUB_BV), SUB_BV
        )
    else:
        offs_sub = tl.arange(0, SUB_BV)

    base_v32 = i_v32 * BV
    state_idx = tl.load(state_indices + i_n * stride_state_indices).to(tl.int64)
    out_head = out + i_n * stride_out_token + i_h * V
    if (state_idx <= 0) | (state_idx >= POOL):
        zero_sub = tl.zeros([SUB_BV], dtype=out.dtype.element_ty)
        for u in tl.static_range(UNROLL_V):
            o_v = (
                (base_v32 + u * SUB_BV + offs_sub)
                if HEAD_STRIDE_I32
                else (base_v32.to(tl.int64) + u * SUB_BV + offs_sub.to(tl.int64))
            )
            if V_EXACT:
                tl.store(out_head + o_v, zero_sub)
            else:
                tl.store(out_head + o_v, zero_sub, mask=o_v < V)
        return

    p_mixed = mixed_qkv + i_n * stride_mixed_token
    if K_EXACT:
        b_q = tl.load(p_mixed + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k).to(tl.float32)
        b_g = tl.load(raw_g + i_n * stride_g_token + i_h * K + o_k).to(tl.float32)
        b_bias = tl.load(dt_bias + i_h * K + o_k).to(tl.float32)
    else:
        mask_k = o_k < K
        b_q = tl.load(p_mixed + i_h * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k, mask=mask_k, other=0.0).to(
            tl.float32
        )
        b_g = tl.load(
            raw_g + i_n * stride_g_token + i_h * K + o_k, mask=mask_k, other=0.0
        ).to(tl.float32)
        b_bias = tl.load(dt_bias + i_h * K + o_k, mask=mask_k, other=0.0).to(tl.float32)

    b_a = tl.math.exp2(tl.load(A_log + i_h).to(tl.float32) * _LOG2E)
    b_beta = tl.sigmoid(
        tl.load(raw_beta + i_n * stride_beta_token + i_h).to(tl.float32)
    )

    q_norm = tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6) * scale
    k_norm = tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)
    b_q *= q_norm
    b_k *= k_norm

    x = b_g + b_bias
    if USE_LOWER_BOUND:
        b_gate = lower_bound * tl.sigmoid(b_a * x)
    else:
        xc = tl.minimum(x, 20.0)
        m_sp = tl.maximum(xc, 0.0)
        sp_val = m_sp + tl.log(1.0 + tl.math.exp2(-tl.abs(xc) * _LOG2E))
        b_softplus = tl.where(x > 20.0, x, sp_val)
        b_gate = -b_a * b_softplus

    b_decay = tl.math.exp2(b_gate * _LOG2E)[None, :]
    head_state_off = (i_h32 * (V * K)) if HEAD_STRIDE_I32 else (i_h * (V * K))
    raw_state_off = state_idx * stride_state_token + head_state_off
    state_off = tl.multiple_of(raw_state_off, 16) if ALIGNED_STATE else raw_state_off
    state_head = state + state_off
    v_head = p_mixed + (2 * H * K) + i_h * V

    if UNROLL_V == 2 and K_EXACT and V_EXACT and HEAD_STRIDE_I32:
        o_v0 = tl.multiple_of(base_v32, SUB_BV) + offs_sub
        o_v1 = tl.multiple_of(base_v32 + SUB_BV, SUB_BV) + offs_sub
        p_s0 = state_head + (o_v0[:, None] * K + o_k[None, :])
        p_s1 = state_head + (o_v1[:, None] * K + o_k[None, :])
        b_s0 = tl.load(p_s0).to(tl.float32)
        b_s1 = tl.load(p_s1).to(tl.float32)
        b_v0 = tl.load(v_head + o_v0).to(tl.float32)
        b_v1 = tl.load(v_head + o_v1).to(tl.float32)

        b_s0 *= b_decay
        b_v0 = (b_v0 - tl.sum(b_s0 * b_k[None, :], 1)) * b_beta
        b_s0 = tl.fma(b_v0[:, None], b_k[None, :], b_s0)
        tl.store(
            out_head + o_v0, tl.sum(b_s0 * b_q[None, :], 1).to(out.dtype.element_ty)
        )
        tl.store(p_s0, b_s0.to(state.dtype.element_ty))

        b_s1 *= b_decay
        b_v1 = (b_v1 - tl.sum(b_s1 * b_k[None, :], 1)) * b_beta
        b_s1 = tl.fma(b_v1[:, None], b_k[None, :], b_s1)
        tl.store(
            out_head + o_v1, tl.sum(b_s1 * b_q[None, :], 1).to(out.dtype.element_ty)
        )
        tl.store(p_s1, b_s1.to(state.dtype.element_ty))
    else:
        for u in tl.static_range(UNROLL_V):
            o_v32 = (
                (tl.multiple_of(base_v32 + u * SUB_BV, SUB_BV) + offs_sub)
                if (ALIGNED_STATE and SUB_BV >= 8)
                else (base_v32 + u * SUB_BV + offs_sub)
            )
            tile_off = (
                (o_v32[:, None] * K + o_k[None, :])
                if HEAD_STRIDE_I32
                else (o_v32.to(tl.int64)[:, None] * K + o_k.to(tl.int64)[None, :])
            )
            o_v = o_v32 if HEAD_STRIDE_I32 else o_v32.to(tl.int64)
            p_s = state_head + tile_off
            p_o = out_head + o_v
            if K_EXACT and V_EXACT:
                b_s = tl.load(p_s).to(tl.float32)
                b_v = tl.load(v_head + o_v).to(tl.float32)
                b_s *= b_decay
                b_v = (b_v - tl.sum(b_s * b_k[None, :], 1)) * b_beta
                b_s = tl.fma(b_v[:, None], b_k[None, :], b_s)
                tl.store(p_o, tl.sum(b_s * b_q[None, :], 1).to(out.dtype.element_ty))
                tl.store(p_s, b_s.to(state.dtype.element_ty))
            else:
                mask_k = o_k < K
                mask_v = o_v < V
                mask_s = mask_v[:, None] & mask_k[None, :]
                b_s = tl.load(p_s, mask=mask_s, other=0.0).to(tl.float32)
                b_v = tl.load(v_head + o_v, mask=mask_v, other=0.0).to(tl.float32)
                b_s *= b_decay
                b_v = (b_v - tl.sum(b_s * b_k[None, :], 1)) * b_beta
                b_s = tl.fma(b_v[:, None], b_k[None, :], b_s)
                tl.store(
                    p_o,
                    tl.sum(b_s * b_q[None, :], 1).to(out.dtype.element_ty),
                    mask=mask_v,
                )
                tl.store(p_s, b_s.to(state.dtype.element_ty), mask=mask_s)


@libentry()
@triton.jit(
    do_not_specialize=[
        "mixed_qkv",
        "raw_g",
        "raw_beta",
        "A_log",
        "dt_bias",
        "out",
        "state",
        "state_indices",
    ]
)
def _hygon_packed_decode_kernel(
    mixed_qkv,
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    out,
    state,
    state_indices,
    META: tl.constexpr,
):
    _hygon_packed_decode_impl(
        mixed_qkv,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        out,
        state,
        state_indices,
        META,
    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "mixed_qkv",
        "raw_g",
        "raw_beta",
        "A_log",
        "dt_bias",
        "out",
        "state_indices",
    ]
)
def _hygon_packed_decode_aligned_state_kernel(
    mixed_qkv,
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    out,
    state,
    state_indices,
    META: tl.constexpr,
):
    _hygon_packed_decode_impl(
        mixed_qkv,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        out,
        state,
        state_indices,
        META,
    )


@lru_cache(maxsize=1)
def _hygon_tuned_policies() -> dict[str, tuple[int, int, int, int]]:
    policies: dict[str, tuple[int, int, int, int]] = {
        "tiny_fp32": (32, 1, 2, 2),
        "mid_fp32": (16, 1, 1, 2),
        "med_fp32": (16, 1, 2, 2),
        "wide_fp32": (8, 1, 1, 2),
        "tiny_half": (32, 1, 2, 2),
        "mid_half": (16, 1, 1, 2),
        "wide_half": (32, 1, 1, 2),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"fused_recurrent_kda_packed_decode_{prof}") or []
        )
        if cfgs:
            cfg = cfgs[0]
            kw = cfg.kwargs or {}
            bv = int(kw.get("BV", 0))
            unroll = int(kw.get("UNROLL_V", 1))
            if bv > 0 and unroll > 0 and bv % unroll == 0:
                policies[prof] = (
                    bv // unroll,
                    unroll,
                    int(cfg.num_warps),
                    int(cfg.num_stages),
                )
    return policies


def _select_hygon_launch_params(
    B: int,
    H: int,
    V: int,
    act_dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> tuple[int, int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _hygon_tuned_policies()
    bh = B * H
    if act_dtype == torch.float32 or state_dtype == torch.float32:
        if bh <= 96:
            key = "tiny_fp32"
        elif bh <= 256:
            key = "mid_fp32"
        elif bh <= 768:
            key = "med_fp32"
        else:
            key = "wide_fp32"
    else:
        if bh <= 96:
            key = "tiny_half"
        elif bh <= 512:
            key = "mid_half"
        else:
            key = "wide_half"
    sub_bv, unroll_v, w, s = policies[key]
    if sub_bv * unroll_v > max_bv:
        return max_bv, 1, w, s
    return sub_bv, unroll_v, w, s


@lru_cache(maxsize=512)
def _resolve_hygon_packed_decode_plan(
    m_meta: tuple,
    g_meta: tuple,
    b_meta: tuple,
    A_meta: tuple,
    dt_meta: tuple,
    s_meta: tuple,
    idx_meta: tuple,
    out_meta: tuple | None,
    lower_bound: float | None,
    scale: float | None,
) -> tuple:
    plan = _resolve_packed_decode_plan(
        m_meta,
        g_meta,
        b_meta,
        A_meta,
        dt_meta,
        s_meta,
        idx_meta,
        out_meta,
        lower_bound,
        scale,
    )
    (
        is_empty,
        out_shape,
        out_dtype,
        _grid,
        meta,
        _launch_cfg,
        B,
        pool,
        scale_f,
        lb_f,
    ) = plan
    if is_empty:
        return True, out_shape, out_dtype, None, None, 0, 0, False

    H = meta[0]
    K = meta[1]
    V = meta[2]
    BK = meta[3]
    s_dtype = s_meta[2]
    sub_bv, unroll_v, num_warps, num_stages = _select_hygon_launch_params(
        B, H, V, m_meta[2], s_dtype
    )
    bv = sub_bv * unroll_v
    nv = (V + bv - 1) // bv
    total_blocks = nv * H * B
    grid_3d = H <= _MAX_GRID_YZ and B <= _MAX_GRID_YZ
    grid_i32 = total_blocks <= _MAX_INT32
    hygon_grid = (nv, H, B) if grid_3d else (total_blocks,)
    k_exact = K == BK
    v_exact = V % bv == 0
    s_s0 = s_meta[1][0]
    aligned_state = (
        s_dtype != torch.float32
        and (B * H) > 512
        and k_exact
        and v_exact
        and (s_s0 % 16 == 0)
        and ((V * K) % 16 == 0)
        and (K % 16 == 0)
    )
    hygon_meta = (
        meta[:4]
        + (sub_bv, unroll_v)
        + meta[5:10]
        + (
            k_exact,
            v_exact,
            grid_3d,
            grid_i32,
            pool,
            b_meta[1][1],
            idx_meta[1][0],
            scale_f,
            lb_f,
            aligned_state,
        )
    )
    return (
        False,
        out_shape,
        out_dtype,
        hygon_grid,
        hygon_meta,
        num_warps,
        num_stages,
        aligned_state,
    )


def fused_recurrent_kda_packed_decode(
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_HYGON FUSED_RECURRENT_KDA_PACKED_DECODE")
    if not (
        isinstance(mixed_qkv, torch.Tensor)
        and isinstance(raw_g, torch.Tensor)
        and isinstance(raw_beta, torch.Tensor)
        and isinstance(A_log, torch.Tensor)
        and isinstance(dt_bias, torch.Tensor)
        and isinstance(initial_state, torch.Tensor)
        and isinstance(state_indices, torch.Tensor)
    ):
        raise ValueError("All required packed KDA arguments must be torch.Tensor.")
    if out is not None and not isinstance(out, torch.Tensor):
        raise ValueError("`out` must be a torch.Tensor or None.")
    if isinstance(scale, bool) or isinstance(lower_bound, bool):
        raise ValueError("`scale` and `lower_bound` must not be bool.")

    if torch.is_grad_enabled() and (
        mixed_qkv.requires_grad
        or raw_g.requires_grad
        or raw_beta.requires_grad
        or A_log.requires_grad
        or dt_bias.requires_grad
        or initial_state.requires_grad
        or (out is not None and out.requires_grad)
    ):
        raise NotImplementedError(
            "fused_recurrent_kda_packed_decode is inference-only."
        )

    dev = mixed_qkv.device
    (
        is_empty,
        out_shape,
        out_dtype,
        grid,
        hygon_meta,
        num_warps,
        num_stages,
        aligned_state,
    ) = _resolve_hygon_packed_decode_plan(
        (mixed_qkv.shape, mixed_qkv.stride(), mixed_qkv.dtype, dev),
        (raw_g.shape, raw_g.stride(), raw_g.dtype, raw_g.device),
        (raw_beta.shape, raw_beta.stride(), raw_beta.dtype, raw_beta.device),
        (A_log.shape, A_log.stride(), A_log.dtype, A_log.device),
        (dt_bias.shape, dt_bias.stride(), dt_bias.dtype, dt_bias.device),
        (
            initial_state.shape,
            initial_state.stride(),
            initial_state.dtype,
            initial_state.device,
        ),
        (
            state_indices.shape,
            state_indices.stride(),
            state_indices.dtype,
            state_indices.device,
        ),
        None if out is None else (out.shape, out.stride(), out.dtype, out.device),
        lower_bound,
        scale,
    )

    if out is None:
        out = torch.empty(out_shape, dtype=out_dtype, device=dev)
    if is_empty:
        return out, initial_state

    kernel = (
        _hygon_packed_decode_aligned_state_kernel
        if aligned_state
        else _hygon_packed_decode_kernel
    )
    if dev.index is not None and torch_device_fn.current_device() != dev.index:
        with torch_device_fn.device(dev):
            if num_stages == _DEFAULT_HCU_STAGES:
                kernel[grid](
                    mixed_qkv,
                    raw_g,
                    raw_beta,
                    A_log,
                    dt_bias,
                    out,
                    initial_state,
                    state_indices,
                    hygon_meta,
                    num_warps=num_warps,
                )
            else:
                kernel[grid](
                    mixed_qkv,
                    raw_g,
                    raw_beta,
                    A_log,
                    dt_bias,
                    out,
                    initial_state,
                    state_indices,
                    hygon_meta,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
    elif num_stages == _DEFAULT_HCU_STAGES:
        kernel[grid](
            mixed_qkv,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            out,
            initial_state,
            state_indices,
            hygon_meta,
            num_warps=num_warps,
        )
    else:
        kernel[grid](
            mixed_qkv,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            out,
            initial_state,
            state_indices,
            hygon_meta,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out, initial_state


__all__ = ["fused_recurrent_kda_packed_decode"]
