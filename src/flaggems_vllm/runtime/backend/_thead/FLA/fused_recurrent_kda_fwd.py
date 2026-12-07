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
from flaggems_vllm.ops.FLA.fused_recurrent_kda_fwd import (
    _MAX_INT32,
    _resolve_kda_fwd_plan,
    _tensor_meta,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_MAX_GRID_YZ = 65535


@libentry()
@triton.jit(do_not_specialize=["scale", "lower_bound"])
def _thead_kda_fwd_kernel(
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
    POOL: tl.constexpr = META[25]
    WIDTH: tl.constexpr = META[26]
    stride_beta_token: tl.constexpr = META[27]

    nv: tl.constexpr = (V + BV - 1) // BV
    if GRID_3D:
        i_v = tl.program_id(0).to(tl.int64)
        i_h = tl.program_id(1).to(tl.int64)
        i_n = tl.program_id(2).to(tl.int64)
    elif GRID_I32:
        pid32 = tl.program_id(0)
        i_v = (pid32 % nv).to(tl.int64)
        rem32 = pid32 // nv
        i_h = (rem32 % H).to(tl.int64)
        i_n = (rem32 // H).to(tl.int64)
    else:
        pid = tl.program_id(0).to(tl.int64)
        i_v = pid % nv
        rem = pid // nv
        i_h = rem % H
        i_n = rem // H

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
        col_ok = (init_col >= 0) & (init_col < WIDTH)
        state_idx = tl.load(
            state_indices + i_n * stride_indices_seq + init_col * stride_indices_tok,
            mask=col_ok,
            other=0,
        ).to(tl.int64)
        valid = col_ok & (state_idx > 0) & (state_idx < POOL)
    else:
        state_idx = tl.load(state_indices + i_n * stride_indices_seq).to(tl.int64)
        valid = (state_idx > 0) & (state_idx < POOL)

    p_out = out + bos * so1 + i_h * V + o_v
    if not valid:
        zero_o = tl.zeros([BV], dtype=out.dtype.element_ty)
        for _ in range(0, seq_len):
            if V_EXACT:
                tl.store(p_out, zero_o)
            else:
                tl.store(p_out, zero_o, mask=m_v)
            p_out += so1
        return

    state_sub = i_h * (V * K) + o_v[:, None] * K + o_k[None, :]
    if K_EXACT and V_EXACT:
        b_state = tl.load(state + state_idx * ss0 + state_sub).to(tl.float32)
    else:
        b_state = tl.load(
            state + state_idx * ss0 + state_sub, mask=m_state, other=0.0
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

    p_q = q + bos * sq1 + i_h * K + o_k
    p_k = k + bos * sk1 + i_h * K + o_k
    p_v = v + bos * sv1 + i_h * V + o_v
    p_g = g + bos * sg1 + i_h * K + o_k
    p_beta = beta + bos * stride_beta_token + i_h

    for i_t in range(0, seq_len):
        if K_EXACT and V_EXACT:
            b_q = tl.load(p_q).to(tl.float32)
            b_k = tl.load(p_k).to(tl.float32)
            b_v = tl.load(p_v).to(tl.float32)
            b_gate = tl.load(p_g).to(tl.float32)
        else:
            b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
            b_k = tl.load(p_k, mask=m_k, other=0.0).to(tl.float32)
            b_v = tl.load(p_v, mask=m_v, other=0.0).to(tl.float32)
            b_gate = tl.load(p_g, mask=m_k, other=0.0).to(tl.float32)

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
        b_beta = tl.load(p_beta).to(tl.float32)
        if APPLY_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)
        b_v = (b_v - tl.sum(b_state * b_k[None, :], 1)) * b_beta
        b_state += b_v[:, None] * b_k[None, :]
        b_out = tl.sum(b_state * b_q[None, :], 1)
        if V_EXACT:
            tl.store(p_out, b_out.to(out.dtype.element_ty))
        else:
            tl.store(p_out, b_out.to(out.dtype.element_ty), mask=m_v)

        if IS_STATE_TABLE:
            col_ok = i_t < WIDTH
            dest_idx = tl.load(
                state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok,
                mask=col_ok,
                other=0,
            ).to(tl.int64)
            if col_ok & (dest_idx > 0) & (dest_idx < POOL):
                if K_EXACT and V_EXACT:
                    tl.store(
                        state + dest_idx * ss0 + state_sub,
                        b_state.to(state.dtype.element_ty),
                    )
                else:
                    tl.store(
                        state + dest_idx * ss0 + state_sub,
                        b_state.to(state.dtype.element_ty),
                        mask=m_state,
                    )
        elif i_t == seq_len - 1:
            if K_EXACT and V_EXACT:
                tl.store(
                    state + state_idx * ss0 + state_sub,
                    b_state.to(state.dtype.element_ty),
                )
            else:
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


@lru_cache(maxsize=1)
def _thead_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny_fp32": (4, 1, 2),
        "mid_fp32": (8, 1, 2),
        "small_fp32": (8, 1, 1),
        "wide_fp32": (16, 1, 1),
        "tiny_half": (16, 4, 1),
        "small_half": (8, 1, 1),
        "wide_half": (16, 1, 1),
        "fp32_out_tiny": (16, 4, 1),
        "fp32_out": (16, 2, 1),
        "unaligned_half": (16, 2, 1),
        "unaligned_fp32": (16, 8, 1),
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


def _select_thead_launch_params(
    N: int,
    T: int,
    H: int,
    K: int,
    V: int,
    ss0: int,
    act_dtype: torch.dtype,
    out_dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _thead_tuned_policies()
    nh = N * H
    is_fp32_out = act_dtype == torch.float32 or out_dtype == torch.float32
    # When BK >= 128 and state slot stride is not 16-element aligned, ppu-llc
    # requires >= 8 warps on FP32 outputs and >= 2 warps on FP16/BF16 outputs.
    if K > 64 and ss0 % 16 != 0:
        key = "unaligned_fp32" if is_fp32_out else "unaligned_half"
        bv, w, s = policies[key]
        min_w = 8 if is_fp32_out else 2
        return min(max_bv, bv), max(w, min_w), s

    # PPU SDK 2.0 ppu-llc requires >= 2 warps and BV <= 8 * num_warps when storing
    # 4-byte float32 outputs to avoid ldmatrix.x4 lowering crashes.
    if is_fp32_out:
        key = "fp32_out_tiny" if nh <= 24 else "fp32_out"
        bv, w, s = policies[key]
        w = max(w, 2)
        return min(max_bv, bv, w * 8), w, s

    if state_dtype == torch.float32:
        if nh <= 24:
            key = "tiny_fp32"
        elif nh <= 128 or H >= 96:
            key = "wide_fp32"
        elif nh <= 384:
            key = "mid_fp32"
        else:
            key = "small_fp32"
    else:
        if nh <= 24:
            key = "tiny_half"
        elif T <= N or N >= 32:
            key = "small_half"
        else:
            key = "wide_half"
    bv, w, s = policies[key]
    return min(max_bv, bv), w, s


@lru_cache(maxsize=512, typed=True)
def _resolve_thead_kda_fwd_plan(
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
        return True, out_shape, out_dtype, None, None, 0, 0, scale_f, lb_f

    H = meta[0]
    K = meta[1]
    V = meta[2]
    BK = meta[3]
    bv, num_warps, num_stages = _select_thead_launch_params(
        N, T, H, K, V, h0_meta[1][0], q_meta[2], out_dtype, h0_meta[2]
    )
    nv = (V + bv - 1) // bv
    total_blocks = nv * H * N
    grid_3d = H <= _MAX_GRID_YZ and N <= _MAX_GRID_YZ
    grid_i32 = total_blocks <= _MAX_INT32
    thead_grid = (nv, H, N) if grid_3d else (total_blocks,)
    k_exact = K == BK
    v_exact = V % bv == 0
    thead_meta = (
        meta[:4]
        + (bv,)
        + meta[5:21]
        + (
            k_exact,
            v_exact,
            grid_3d,
            grid_i32,
            pool,
            indices_width,
            b_meta[1][1],
            num_warps,
            num_stages,
        )
    )
    return (
        False,
        out_shape,
        out_dtype,
        thead_grid,
        thead_meta,
        num_warps,
        num_stages,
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
    logger.debug("GEMS_THEAD FUSED_RECURRENT_KDA_FWD")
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

    (
        is_empty,
        out_shape,
        out_dtype,
        grid,
        thead_meta,
        num_warps,
        num_stages,
        scale_f,
        lb_f,
    ) = _resolve_thead_kda_fwd_plan(
        (q.shape, q.stride(), q.dtype, q.device),
        (k.shape, k.stride(), k.dtype, k.device),
        (v.shape, v.stride(), v.dtype, v.device),
        (g.shape, g.stride(), g.dtype, g.device),
        (beta.shape, beta.stride(), beta.dtype, beta.device),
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

    with torch_device_fn.device(dev):
        _thead_kda_fwd_kernel[grid](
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
            thead_meta,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out, initial_state


__all__ = ["fused_recurrent_kda_fwd"]
