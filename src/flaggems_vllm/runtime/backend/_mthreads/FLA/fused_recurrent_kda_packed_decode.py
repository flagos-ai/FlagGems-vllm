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


@libentry()
@triton.jit(do_not_specialize=["scale", "lower_bound"])
def _mthreads_packed_decode_kernel(
    mixed_qkv,
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    out,
    state,
    state_indices,
    scale,
    lower_bound,
    META: tl.constexpr,
):
    H: tl.constexpr = META[0]
    K: tl.constexpr = META[1]
    V: tl.constexpr = META[2]
    BK: tl.constexpr = META[3]
    BV: tl.constexpr = META[4]
    stride_mixed_token: tl.constexpr = META[5]
    stride_g_token: tl.constexpr = META[6]
    stride_out_token: tl.constexpr = META[7]
    stride_state_token: tl.constexpr = META[8]
    USE_LOWER_BOUND: tl.constexpr = META[9]
    K_EXACT: tl.constexpr = META[10]
    V_EXACT: tl.constexpr = META[11]
    GRID_3D: tl.constexpr = META[12]
    GRID_I32: tl.constexpr = META[13]
    POOL: tl.constexpr = META[14]
    stride_beta_token: tl.constexpr = META[15]
    stride_state_indices: tl.constexpr = META[16]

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
    if BV >= 8:
        offs_v = tl.max_contiguous(tl.multiple_of(tl.arange(0, BV), BV), BV)
    else:
        offs_v = tl.arange(0, BV)
    o_v = i_v32 * BV + offs_v

    state_idx = tl.load(state_indices + i_n * stride_state_indices).to(tl.int64)
    p_out = out + i_n * stride_out_token + i_h * V + o_v
    if (state_idx <= 0) | (state_idx >= POOL):
        zero_v = tl.zeros([BV], dtype=out.dtype.element_ty)
        if V_EXACT:
            tl.store(p_out, zero_v)
        else:
            tl.store(p_out, zero_v, mask=o_v < V)
        return

    head_state_off = (i_h32 * (V * K)) if HEAD_STRIDE_I32 else (i_h * (V * K))
    tile_off = (
        (o_v[:, None] * K + o_k[None, :])
        if HEAD_STRIDE_I32
        else (o_v.to(tl.int64)[:, None] * K + o_k.to(tl.int64)[None, :])
    )
    p_state = state + state_idx * stride_state_token + head_state_off + tile_off
    p_mixed = mixed_qkv + i_n * stride_mixed_token

    if K_EXACT and V_EXACT:
        b_state = tl.load(p_state).to(tl.float32)
        b_q = tl.load(p_mixed + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k).to(tl.float32)
        b_v = tl.load(p_mixed + (2 * H * K) + i_h * V + o_v).to(tl.float32)
        b_g = tl.load(raw_g + i_n * stride_g_token + i_h * K + o_k).to(tl.float32)
        b_bias = tl.load(dt_bias + i_h * K + o_k).to(tl.float32)
    else:
        mask_k = o_k < K
        mask_v = o_v < V
        mask_state = mask_v[:, None] & mask_k[None, :]
        b_state = tl.load(p_state, mask=mask_state, other=0.0).to(tl.float32)
        b_q = tl.load(p_mixed + i_h * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k, mask=mask_k, other=0.0).to(
            tl.float32
        )
        b_v = tl.load(p_mixed + (2 * H * K) + i_h * V + o_v, mask=mask_v, other=0.0).to(
            tl.float32
        )
        b_g = tl.load(
            raw_g + i_n * stride_g_token + i_h * K + o_k, mask=mask_k, other=0.0
        ).to(tl.float32)
        b_bias = tl.load(dt_bias + i_h * K + o_k, mask=mask_k, other=0.0).to(tl.float32)

    b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
    b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)

    b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
    x = b_g + b_bias
    if USE_LOWER_BOUND:
        b_gate = lower_bound * tl.sigmoid(b_a * x)
    else:
        xc = tl.minimum(x, 20.0)
        m_sp = tl.maximum(xc, 0.0)
        sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
        b_softplus = tl.where(x > 20.0, x, sp_val)
        b_gate = -b_a * b_softplus

    b_state *= tl.exp(b_gate)[None, :]
    b_beta = tl.sigmoid(
        tl.load(raw_beta + i_n * stride_beta_token + i_h).to(tl.float32)
    )
    b_v = (b_v - tl.sum(b_state * b_k[None, :], 1)) * b_beta
    b_state = tl.fma(b_v[:, None], b_k[None, :], b_state)
    b_out = tl.sum(b_state * b_q[None, :], 1)

    if K_EXACT and V_EXACT:
        tl.store(p_out, b_out.to(out.dtype.element_ty))
        tl.store(p_state, b_state.to(state.dtype.element_ty))
    else:
        mask_k = o_k < K
        mask_v = o_v < V
        mask_state = mask_v[:, None] & mask_k[None, :]
        tl.store(p_out, b_out.to(out.dtype.element_ty), mask=mask_v)
        tl.store(p_state, b_state.to(state.dtype.element_ty), mask=mask_state)


@lru_cache(maxsize=1)
def _mthreads_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny_fp32": (16, 4, 1),
        "small_fp32": (16, 4, 1),
        "wide_fp32": (64, 8, 1),
        "tiny_half": (16, 4, 1),
        "small_half": (32, 4, 1),
        "wide_half": (16, 4, 1),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"fused_recurrent_kda_packed_decode_{prof}") or []
        )
        if cfgs:
            cfg = cfgs[0]
            kw = cfg.kwargs or {}
            bv = int(kw.get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_mthreads_launch_params(
    B: int,
    H: int,
    V: int,
    act_dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _mthreads_tuned_policies()
    bh = B * H
    if act_dtype == torch.float32:
        if bh <= 128:
            key = "tiny_fp32"
        else:
            key = "small_fp32"
    elif state_dtype == torch.float32:
        if bh <= 128:
            key = "tiny_fp32"
        elif bh <= 512:
            key = "small_fp32"
        else:
            key = "wide_fp32"
    else:
        if bh <= 64:
            key = "tiny_half"
        elif bh <= 512:
            key = "small_half"
        else:
            key = "wide_half"
    bv, w, s = policies[key]
    return min(max_bv, bv), w, s


@lru_cache(maxsize=512, typed=True)
def _resolve_mthreads_packed_decode_plan(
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
        return True, out_shape, out_dtype, None, None, 0, 0, scale_f, lb_f

    H = meta[0]
    K = meta[1]
    V = meta[2]
    BK = meta[3]
    bv, num_warps, num_stages = _select_mthreads_launch_params(
        B, H, V, m_meta[2], s_meta[2]
    )
    nv = (V + bv - 1) // bv
    total_blocks = nv * H * B
    grid_3d = H <= _MAX_GRID_YZ and B <= _MAX_GRID_YZ
    grid_i32 = total_blocks <= _MAX_INT32
    mthreads_grid = (nv, H, B) if grid_3d else (total_blocks,)
    k_exact = K == BK
    v_exact = V % bv == 0
    mthreads_meta = (
        meta[:4]
        + (bv,)
        + meta[5:10]
        + (
            k_exact,
            v_exact,
            grid_3d,
            grid_i32,
            pool,
            b_meta[1][1],
            idx_meta[1][0],
        )
    )
    return (
        False,
        out_shape,
        out_dtype,
        mthreads_grid,
        mthreads_meta,
        num_warps,
        num_stages,
        scale_f,
        lb_f,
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
    logger.debug("GEMS_MTHREADS FUSED_RECURRENT_KDA_PACKED_DECODE")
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

    (
        is_empty,
        out_shape,
        out_dtype,
        grid,
        mthreads_meta,
        num_warps,
        num_stages,
        scale_f,
        lb_f,
    ) = _resolve_mthreads_packed_decode_plan(
        (mixed_qkv.shape, mixed_qkv.stride(), mixed_qkv.dtype, mixed_qkv.device),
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

    dev = mixed_qkv.device
    if out is None:
        out = torch.empty(out_shape, dtype=out_dtype, device=dev)
    if is_empty:
        return out, initial_state

    if dev.index is not None and torch_device_fn.current_device() != dev.index:
        with torch_device_fn.device(dev):
            _mthreads_packed_decode_kernel[grid](
                mixed_qkv,
                raw_g,
                raw_beta,
                A_log,
                dt_bias,
                out,
                initial_state,
                state_indices,
                scale_f,
                lb_f,
                mthreads_meta,
                num_warps=num_warps,
                num_stages=num_stages,
            )
    else:
        _mthreads_packed_decode_kernel[grid](
            mixed_qkv,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            out,
            initial_state,
            state_indices,
            scale_f,
            lb_f,
            mthreads_meta,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out, initial_state


__all__ = ["fused_recurrent_kda_packed_decode"]
