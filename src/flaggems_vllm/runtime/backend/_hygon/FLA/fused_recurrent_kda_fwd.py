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
from triton.compiler import CompiledKernel

from flaggems_vllm import runtime
from flaggems_vllm.ops.FLA.fused_recurrent_kda_fwd import (
    _MAX_INT32,
    _resolve_kda_fwd_plan,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

DECODE_CACHE_SIZE = 256
decode_launch_cache: OrderedDict[tuple, CompiledKernel] = OrderedDict()
decode_launch_lock = Lock()
_COMPILATION_KNOBS = getattr(getattr(triton, "knobs", None), "compilation", None)
_MAX_GRID_YZ = 65535
_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1
_TWO_GIB = 2**31


@triton.jit(
    do_not_specialize=[
        "pool",
        "indices_width",
        "scale",
        "lower_bound",
        "stride_beta_token",
    ]
)
def _hygon_kda_fwd_kernel(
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

    if BK >= 8:
        o_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    else:
        o_k = tl.arange(0, BK)
    if BV >= 8:
        offs_v = tl.max_contiguous(tl.multiple_of(tl.arange(0, BV), BV), BV)
    else:
        offs_v = tl.arange(0, BV)
    o_v = i_v * BV + offs_v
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
            if V_EXACT:
                tl.store(p_out, zero_o)
            else:
                tl.store(p_out, zero_o, mask=m_v)
            p_out += so1
        return

    state_sub = i_h * (V * K) + o_v[:, None] * K + o_k[None, :]
    if K_EXACT and V_EXACT:
        b_state = tl.load(
            state + state_idx * ss0 + state_sub,
            eviction_policy="evict_first",
        ).to(tl.float32)
    else:
        b_state = tl.load(
            state + state_idx * ss0 + state_sub,
            mask=m_state,
            other=0.0,
            eviction_policy="evict_first",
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
        b_state = tl.fma(b_v[:, None], b_k[None, :], b_state)
        b_out = tl.sum(b_state * b_q[None, :], 1)
        if V_EXACT:
            tl.store(p_out, b_out.to(out.dtype.element_ty))
        else:
            tl.store(p_out, b_out.to(out.dtype.element_ty), mask=m_v)

        if IS_STATE_TABLE:
            col_ok = i_t < indices_width
            dest_idx = tl.load(
                state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok,
                mask=col_ok,
                other=0,
            ).to(tl.int64)
            if col_ok & (dest_idx > 0) & (dest_idx < pool):
                if K_EXACT and V_EXACT:
                    tl.store(
                        state + dest_idx * ss0 + state_sub,
                        b_state.to(state.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                else:
                    tl.store(
                        state + dest_idx * ss0 + state_sub,
                        b_state.to(state.dtype.element_ty),
                        mask=m_state,
                        eviction_policy="evict_first",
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
def _hygon_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny_fp32": (32, 2, 1),
        "wide_fp32": (64, 4, 1),
        "wide_tp1_fp32": (128, 4, 1),
        "tiny_half": (16, 2, 1),
        "mid_half": (64, 4, 1),
        "wide_half": (32, 1, 1),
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


def _select_hygon_launch_params(
    N: int,
    T: int,
    H: int,
    V: int,
    act_dtype: torch.dtype,
    state_dtype: torch.dtype,
    use_gate_in_kernel: bool,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _hygon_tuned_policies()
    nh = N * H
    if act_dtype == torch.float32 or state_dtype == torch.float32:
        if nh <= 96 or (not use_gate_in_kernel and T == N and H <= 16):
            key = "tiny_fp32"
        elif H >= 96 or nh >= 768:
            key = "wide_tp1_fp32"
        else:
            key = "wide_fp32"
    else:
        if nh <= 96:
            key = "tiny_half"
        elif not use_gate_in_kernel or nh <= 256:
            key = "mid_half"
        else:
            key = "wide_half"
    bv, w, s = policies[key]
    return min(max_bv, bv), w, s


@lru_cache(maxsize=512, typed=True)
def _resolve_hygon_kda_fwd_plan(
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
            (0, 0),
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
    act_dtype = q_meta[2]
    s_dtype = h0_meta[2]
    bv, num_warps, num_stages = _select_hygon_launch_params(
        N, T, H, V, act_dtype, s_dtype, use_gate_in_kernel
    )
    nv = (V + bv - 1) // bv
    total_blocks = nv * H * N
    grid_3d = H <= _MAX_GRID_YZ and N <= _MAX_GRID_YZ
    grid_i32 = total_blocks <= _MAX_INT32
    hygon_grid = (nv, H, N) if grid_3d else (total_blocks, 1, 1)
    k_exact = K == BK
    v_exact = V % bv == 0
    sb_tok = b_meta[1][1]
    hygon_meta = meta[:4] + (bv,) + meta[5:21] + (k_exact, v_exact, grid_3d, grid_i32)
    plan_sig = (
        q_meta[3].index,
        q_meta[2],
        k_meta[2],
        v_meta[2],
        g_meta[2],
        b_meta[2],
        A_meta[2] if (use_gate_in_kernel and A_meta is not None) else q_meta[2],
        dt_meta[2] if (use_gate_in_kernel and dt_meta is not None) else q_meta[2],
        out_dtype,
        s_dtype,
        cu_meta[2],
        idx_meta[2],
        acc_meta[2] if acc_meta is not None else cu_meta[2],
        _I32_MIN <= pool <= _I32_MAX,
        _I32_MIN <= indices_width <= _I32_MAX,
        _I32_MIN <= sb_tok <= _I32_MAX,
        hygon_meta,
        num_warps,
        num_stages,
    )
    return (
        False,
        out_shape,
        out_dtype,
        hygon_grid,
        hygon_meta,
        (num_warps, num_stages),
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
    logger.debug("GEMS_HYGON FUSED_RECURRENT_KDA_FWD")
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

    h0_m = (
        (
            initial_state.shape,
            initial_state.stride(),
            initial_state.dtype,
            initial_state.device,
        )
        if initial_state is not None
        else None
    )
    cu_m = (
        (cu_seqlens.shape, cu_seqlens.stride(), cu_seqlens.dtype, cu_seqlens.device)
        if cu_seqlens is not None
        else None
    )
    idx_m = (
        (
            ssm_state_indices.shape,
            ssm_state_indices.stride(),
            ssm_state_indices.dtype,
            ssm_state_indices.device,
        )
        if ssm_state_indices is not None
        else None
    )
    acc_m = (
        (
            num_accepted_tokens.shape,
            num_accepted_tokens.stride(),
            num_accepted_tokens.dtype,
            num_accepted_tokens.device,
        )
        if num_accepted_tokens is not None
        else None
    )
    a_m = (
        (A_log.shape, A_log.stride(), A_log.dtype, A_log.device)
        if (use_gate_in_kernel and A_log is not None)
        else None
    )
    dt_m = (
        (dt_bias.shape, dt_bias.stride(), dt_bias.dtype, dt_bias.device)
        if (use_gate_in_kernel and dt_bias is not None)
        else None
    )
    out_m = (
        (out.shape, out.stride(), out.dtype, out.device) if out is not None else None
    )

    (
        is_empty,
        out_shape,
        out_dtype,
        grid,
        hygon_meta,
        launch_cfg,
        pool,
        indices_width,
        sb_tok,
        scale_f,
        lb_f,
        plan_sig,
    ) = _resolve_hygon_kda_fwd_plan(
        (q.shape, q.stride(), q.dtype, q.device),
        (k.shape, k.stride(), k.dtype, k.device),
        (v.shape, v.stride(), v.dtype, v.device),
        (g.shape, g.stride(), g.dtype, g.device),
        (beta.shape, beta.stride(), beta.dtype, beta.device),
        h0_m,
        cu_m,
        idx_m,
        acc_m,
        a_m,
        dt_m,
        out_m,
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
    A_t = A_log if use_gate_in_kernel else q
    dt_t = dt_bias if (use_gate_in_kernel and dt_bias is not None) else q
    acc_t = num_accepted_tokens if num_accepted_tokens is not None else cu_seqlens
    launch_args = (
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
        acc_t,
        scale_f,
        lb_f,
        pool,
        indices_width,
        sb_tok,
        hygon_meta,
    )
    if _hygon_kda_fwd_kernel.pre_run_hooks or (
        _COMPILATION_KNOBS is not None and _COMPILATION_KNOBS.instrumentation_mode
    ):
        with torch_device_fn.device(dev):
            _hygon_kda_fwd_kernel[grid](
                *launch_args,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return out, initial_state

    # Following `_hygon/ops/gdn_w8a16.py`: HCU specializes pointers on 16B
    # alignment and <2GiB storage range. Pack both into bitmasks so no per-call
    # generator frames or tuples are allocated on the hot dispatch path.
    align_mask = (
        ((q.data_ptr() & 15) == 0)
        | (((k.data_ptr() & 15) == 0) << 1)
        | (((v.data_ptr() & 15) == 0) << 2)
        | (((g.data_ptr() & 15) == 0) << 3)
        | (((beta.data_ptr() & 15) == 0) << 4)
        | (((A_t.data_ptr() & 15) == 0) << 5)
        | (((dt_t.data_ptr() & 15) == 0) << 6)
        | (((out.data_ptr() & 15) == 0) << 7)
        | (((initial_state.data_ptr() & 15) == 0) << 8)
        | (((cu_seqlens.data_ptr() & 15) == 0) << 9)
        | (((ssm_state_indices.data_ptr() & 15) == 0) << 10)
        | (((acc_t.data_ptr() & 15) == 0) << 11)
    )
    lt2g_mask = (
        (q.untyped_storage().size() < _TWO_GIB)
        | ((k.untyped_storage().size() < _TWO_GIB) << 1)
        | ((v.untyped_storage().size() < _TWO_GIB) << 2)
        | ((g.untyped_storage().size() < _TWO_GIB) << 3)
        | ((beta.untyped_storage().size() < _TWO_GIB) << 4)
        | ((A_t.untyped_storage().size() < _TWO_GIB) << 5)
        | ((dt_t.untyped_storage().size() < _TWO_GIB) << 6)
        | ((out.untyped_storage().size() < _TWO_GIB) << 7)
        | ((initial_state.untyped_storage().size() < _TWO_GIB) << 8)
        | ((cu_seqlens.untyped_storage().size() < _TWO_GIB) << 9)
        | ((ssm_state_indices.untyped_storage().size() < _TWO_GIB) << 10)
        | ((acc_t.untyped_storage().size() < _TWO_GIB) << 11)
    )
    cache_key = (plan_sig, align_mask, lt2g_mask)
    with decode_launch_lock:
        compiled = decode_launch_cache.get(cache_key)
        if compiled is not None and len(decode_launch_cache) >= DECODE_CACHE_SIZE:
            decode_launch_cache.move_to_end(cache_key)

    if compiled is not None and torch_device_fn.current_device() == dev.index:
        compiled[grid](*launch_args)
        return out, initial_state

    with torch_device_fn.device(dev):
        if compiled is None:
            compiled = _hygon_kda_fwd_kernel[grid](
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
