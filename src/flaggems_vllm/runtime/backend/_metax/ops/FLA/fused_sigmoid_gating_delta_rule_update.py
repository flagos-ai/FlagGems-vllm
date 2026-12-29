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
from flaggems_vllm.ops.FLA.fused_sigmoid_gating_delta_rule_update import (
    _MAX_INT32,
    _nv_gdn_update_kernel,
    _resolve_launch_plan,
    _tensor_meta,
)
from flaggems_vllm.runtime import torch_device_fn

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

logger = logging.getLogger(__name__)

_TLE_GATE_BS = 128


@lru_cache(maxsize=1)
def _metax_tle_gdn_update_available() -> bool:
    if tle is None or not hasattr(triton, "layout_tune"):
        return False
    try:
        from triton._common_ir import ENABLED as common_ir_enabled
    except ImportError:
        return False
    if not common_ir_enabled:
        return False
    gpu = getattr(tle, "gpu", None)
    return (
        gpu is not None and hasattr(gpu, "set_layout") and hasattr(gpu, "BlockEncoding")
    )


def _tle_resolve_bv(v_dim: int) -> int:
    if v_dim <= 64:
        return min(triton.next_power_of_2(v_dim), 32)
    return min(triton.next_power_of_2(v_dim), 64)


if tle is not None:

    @triton.jit
    def _tle_gate_precompute_kernel(
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        g_pre_ptr,
        beta_pre_ptr,
        total,
        HV,
        BS: tl.constexpr,
        SOFTPLUS_BETA: tl.constexpr,
        SOFTPLUS_THRESHOLD: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BS + tl.arange(0, BS)
        mask = offs < total
        i_hv = offs % HV

        A_log = tl.load(A_log_ptr + i_hv, mask=mask, other=0.0).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + i_hv, mask=mask, other=0.0).to(tl.float32)
        aa = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        bb = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        x = aa + dt_bias
        bx = SOFTPLUS_BETA * x
        bxc = tl.minimum(bx, SOFTPLUS_THRESHOLD)
        m_sp = tl.maximum(bxc, 0.0)
        sp_val = (1.0 / SOFTPLUS_BETA) * (
            m_sp + tl.log(tl.exp(-m_sp) + tl.exp(bxc - m_sp))
        )
        softplus_x = tl.where(bx <= SOFTPLUS_THRESHOLD, sp_val, x)
        g = -tl.exp(A_log) * softplus_x

        tl.store(g_pre_ptr + offs, tl.exp(g), mask=mask)
        tl.store(beta_pre_ptr + offs, tl.sigmoid(bb), mask=mask)

    @triton.jit
    def _tle_beta_precompute_kernel(
        b_ptr,
        beta_pre_ptr,
        total,
        BS: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BS + tl.arange(0, BS)
        mask = offs < total
        bb = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(beta_pre_ptr + offs, tl.sigmoid(bb), mask=mask)

    @triton.jit
    def _tle_kda_gate_precompute_kernel(
        a_ptr,
        dt_bias_ptr,
        A_log_ptr,
        g_pre_ptr,
        HV,
        K: tl.constexpr,
        BK: tl.constexpr,
        SOFTPLUS_BETA: tl.constexpr,
        SOFTPLUS_THRESHOLD: tl.constexpr,
    ):
        i = tl.program_id(axis=0)
        i_hv = i % HV
        o_k = tl.arange(0, BK)
        mask = o_k < K

        A_v = tl.load(A_log_ptr + i_hv).to(tl.float32)
        aa = tl.load(a_ptr + i.to(tl.int64) * K + o_k, mask=mask, other=0.0).to(
            tl.float32
        )
        dt = tl.load(
            dt_bias_ptr + i_hv.to(tl.int64) * K + o_k, mask=mask, other=0.0
        ).to(tl.float32)

        x = aa + dt
        bx = SOFTPLUS_BETA * x
        bxc = tl.minimum(bx, SOFTPLUS_THRESHOLD)
        m_sp = tl.maximum(bxc, 0.0)
        sp_val = (1.0 / SOFTPLUS_BETA) * (
            m_sp + tl.log(tl.exp(-m_sp) + tl.exp(bxc - m_sp))
        )
        g = -tl.exp(A_v) * tl.where(bx <= SOFTPLUS_THRESHOLD, sp_val, x)
        tl.store(g_pre_ptr + i.to(tl.int64) * K + o_k, tl.exp(g), mask=mask)

    @triton.jit
    def _tle_qk_l2norm_precompute_kernel(
        q_ptr,
        k_ptr,
        q_inv_ptr,
        k_inv_ptr,
        K: tl.constexpr,
        BK: tl.constexpr,
    ):
        i = tl.program_id(axis=0)
        offs = tl.arange(0, BK)
        mask = offs < K
        base = i.to(tl.int64) * K
        q_row = tl.load(q_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        k_row = tl.load(k_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q_row * q_row, axis=0) + 1e-6)
        k_inv = tl.rsqrt(tl.sum(k_row * k_row, axis=0) + 1e-6)
        tl.store(q_inv_ptr + i, q_inv)
        tl.store(k_inv_ptr + i, k_inv)

    @triton.jit
    def _tle_sigmoid_gating_delta_rule_bare_kernel(
        g_pre_ptr,
        beta_pre_ptr,
        q_inv_ptr,
        k_inv_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        h0_ptr,
        h0_indices_ptr,
        ht_ptr,
        scale,
        T,
        pool,
        H,
        HV,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_QK_L2NORM: tl.constexpr,
        IS_KDA: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        HAS_INDICES: tl.constexpr,
        INPLACE_FINAL_STATE: tl.constexpr,
        H_ENC: tl.constexpr,
    ):
        i_v = tl.program_id(axis=0)
        i_nh = tl.program_id(axis=1)
        i_n = i_nh // HV
        i_hv = i_nh % HV
        i_h = i_hv // (HV // H)

        o_k_row = tl.arange(0, BK)[None, :]
        o_v_abs = i_v * BV + tl.arange(0, BV)
        o_vc = o_v_abs[:, None]
        o_v_row = o_v_abs[None, :]
        mask_k = o_k_row < K
        mask_v = o_v_row < V
        mask_h = (o_vc < V) & mask_k

        if HAS_INDICES:
            state_idx = tl.load(h0_indices_ptr + i_n).to(tl.int64)
            valid = (state_idx > 0) & (state_idx < pool)
        else:
            state_idx = i_n.to(tl.int64)
            valid = True

        if not valid:
            zero_o = tl.zeros([1, BV], dtype=o_ptr.dtype.element_ty)
            for t in range(T):
                base_o = ((i_n.to(tl.int64) * T + t) * HV + i_hv) * V
                tl.store(o_ptr + base_o + o_v_row, zero_o, mask=mask_v)
            if not INPLACE_FINAL_STATE:
                zero_h = tl.zeros([BV, BK], dtype=ht_ptr.dtype.element_ty)
                base_hf = (i_n.to(tl.int64) * HV + i_hv) * (V * K)
                tl.store(ht_ptr + base_hf + o_vc * K + o_k_row, zero_h, mask=mask_h)
            return

        # State layout is [pool, HV, V, K] (contiguous K matches [BV, BK] tile).
        if USE_INITIAL_STATE:
            base_h0 = (state_idx * HV + i_hv) * (V * K)
            h = tl.load(
                h0_ptr + base_h0 + o_vc * K + o_k_row, mask=mask_h, other=0.0
            ).to(tl.float32)
        else:
            h = tl.zeros([BV, BK], dtype=tl.float32)

        # Keep each K-row reduction within a 16-lane group on MetaX C550.
        h = tle.gpu.set_layout(h, H_ENC)

        base_qk = (i_n.to(tl.int64) * T * H + i_h) * K
        base_v = (i_n.to(tl.int64) * T * HV + i_hv) * V
        step_qk = (H * K).to(tl.int64) if hasattr(H * K, "to") else H * K
        step_v = (HV * V).to(tl.int64) if hasattr(HV * V, "to") else HV * V

        for t in range(T):
            tok_qk = base_qk + t.to(tl.int64) * step_qk
            tok_v = base_v + t.to(tl.int64) * step_v
            k_row = tl.load(k_ptr + tok_qk + o_k_row, mask=mask_k, other=0.0).to(
                tl.float32
            )
            q_row = tl.load(q_ptr + tok_qk + o_k_row, mask=mask_k, other=0.0).to(
                tl.float32
            )
            v_row = tl.load(v_ptr + tok_v + o_v_row, mask=mask_v, other=0.0).to(
                tl.float32
            )

            if USE_QK_L2NORM:
                qk_idx = (i_n.to(tl.int64) * T + t) * H + i_h
                kinv_val = tl.load(k_inv_ptr + qk_idx).to(tl.float32)
                qinv_val = tl.load(q_inv_ptr + qk_idx).to(tl.float32)
                k_row = k_row * kinv_val
                q_row = q_row * qinv_val

            v_col = tl.permute(v_row, (1, 0))
            hv_idx = (i_n.to(tl.int64) * T + t) * HV + i_hv
            beta_pre = tl.load(beta_pre_ptr + hv_idx).to(tl.float32)

            if IS_KDA:
                decay_row = tl.load(
                    g_pre_ptr + hv_idx * K + o_k_row, mask=mask_k, other=1.0
                ).to(tl.float32)
                h = h * decay_row
            else:
                g_pre = tl.load(g_pre_ptr + hv_idx).to(tl.float32)
                h = h * g_pre

            delta_2d = tl.sum(h * k_row, axis=1, keep_dims=True)
            v_new_2d = (v_col - delta_2d) * beta_pre
            h = h + v_new_2d * k_row
            bo_2d = (
                tl.permute(tl.sum(h * q_row, axis=1, keep_dims=True), (1, 0)) * scale
            )

            tl.store(
                o_ptr + tok_v + o_v_row,
                bo_2d.to(o_ptr.dtype.element_ty),
                mask=mask_v,
            )

        if INPLACE_FINAL_STATE:
            base_ht = (state_idx * HV + i_hv) * (V * K)
        else:
            base_ht = (i_n.to(tl.int64) * HV + i_hv) * (V * K)
        tl.store(
            ht_ptr + base_ht + o_vc * K + o_k_row,
            h.to(ht_ptr.dtype.element_ty),
            mask=mask_h,
        )


@lru_cache(maxsize=1)
def _tuned_tle_gate_precompute():
    return triton.layout_tune()(_tle_gate_precompute_kernel)


@lru_cache(maxsize=1)
def _tuned_tle_beta_precompute():
    return triton.layout_tune()(_tle_beta_precompute_kernel)


@lru_cache(maxsize=1)
def _tuned_tle_kda_gate_precompute():
    return triton.layout_tune()(_tle_kda_gate_precompute_kernel)


@lru_cache(maxsize=1)
def _tuned_tle_qk_l2norm_precompute():
    return triton.layout_tune()(_tle_qk_l2norm_precompute_kernel)


@lru_cache(maxsize=1)
def _tuned_tle_bare_kernel():
    return triton.layout_tune()(_tle_sigmoid_gating_delta_rule_bare_kernel)


def _can_use_metax_tle_gdn_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor | None,
    inplace_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    ssm_state_indices: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor | None,
    is_kda: bool,
    is_state_table: bool,
    token_major_unindexed_h0: bool,
) -> bool:
    if not _metax_tle_gdn_update_available():
        return False
    if cu_seqlens is not None or num_accepted_tokens is not None or is_state_table:
        return False
    if token_major_unindexed_h0:
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    B, T, H, K = q.shape
    HV = v.shape[2]
    V = v.shape[3]
    if B <= 0 or T <= 0 or K <= 0 or V <= 0 or K > 128 or HV % H != 0:
        return False
    # When inplace_final_state=False and T > 1, API stores every token's state.
    if not inplace_final_state and T > 1:
        return False
    if not all(t.is_contiguous() for t in (q, k, v, a, b, A_log, dt_bias)):
        return False
    if b.shape != (B, T, HV) or A_log.shape != (HV,):
        return False
    if is_kda:
        if a.shape != (B, T, HV, K):
            return False
        if dt_bias.shape not in ((HV, K), (HV * K,)):
            return False
    else:
        if a.shape != (B, T, HV) or dt_bias.shape != (HV,):
            return False
    if initial_state is not None:
        if (
            initial_state.ndim != 4
            or initial_state.shape[1:] != (HV, V, K)
            or not initial_state.is_contiguous()
        ):
            return False
    if ssm_state_indices is not None:
        if ssm_state_indices.ndim != 1 or not ssm_state_indices.is_contiguous():
            return False
    return True


def _launch_metax_tle_gdn_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    initial_state: torch.Tensor | None,
    final_state: torch.Tensor,
    ssm_state_indices: torch.Tensor | None,
    beta: float,
    threshold: float,
    scale: float,
    pool: int,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    is_kda: bool,
) -> None:
    B, T, H, K = q.shape
    HV = v.shape[2]
    V = v.shape[3]
    BK = triton.next_power_of_2(K)
    BV = _tle_resolve_bv(V)
    NV = triton.cdiv(V, BV)
    num_warps = 2 if BK <= 64 else 4

    dev = q.device
    total = B * T * HV
    beta_pre = torch.empty(total, device=dev, dtype=torch.float32)

    if is_kda:
        g_pre = torch.empty(total * K, device=dev, dtype=torch.float32)
        _tuned_tle_beta_precompute()[(triton.cdiv(total, _TLE_GATE_BS),)](
            b, beta_pre, total, BS=_TLE_GATE_BS, num_warps=2
        )
        _tuned_tle_kda_gate_precompute()[(total,)](
            a,
            dt_bias,
            A_log,
            g_pre,
            HV,
            K=K,
            BK=BK,
            SOFTPLUS_BETA=float(beta),
            SOFTPLUS_THRESHOLD=float(threshold),
            num_warps=1,
        )
    else:
        g_pre = torch.empty(total, device=dev, dtype=torch.float32)
        _tuned_tle_gate_precompute()[(triton.cdiv(total, _TLE_GATE_BS),)](
            a,
            b,
            A_log,
            dt_bias,
            g_pre,
            beta_pre,
            total,
            HV,
            BS=_TLE_GATE_BS,
            SOFTPLUS_BETA=float(beta),
            SOFTPLUS_THRESHOLD=float(threshold),
            num_warps=2,
        )

    if use_qk_l2norm_in_kernel:
        n_rows = B * T * H
        q_inv = torch.empty(n_rows, device=dev, dtype=torch.float32)
        k_inv = torch.empty(n_rows, device=dev, dtype=torch.float32)
        _tuned_tle_qk_l2norm_precompute()[(n_rows,)](
            q, k, q_inv, k_inv, K=K, BK=BK, num_warps=1
        )
    else:
        q_inv = beta_pre
        k_inv = beta_pre

    h0_ptr = initial_state if initial_state is not None else beta_pre
    idx_ptr = ssm_state_indices if ssm_state_indices is not None else beta_pre

    _tuned_tle_bare_kernel()[(NV, B * HV)](
        g_pre,
        beta_pre,
        q_inv,
        k_inv,
        q,
        k,
        v,
        o,
        h0_ptr,
        idx_ptr,
        final_state,
        float(scale),
        T,
        pool,
        H,
        HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_QK_L2NORM=use_qk_l2norm_in_kernel,
        IS_KDA=is_kda,
        USE_INITIAL_STATE=initial_state is not None,
        HAS_INDICES=ssm_state_indices is not None,
        INPLACE_FINAL_STATE=inplace_final_state,
        H_ENC=tle.gpu.BlockEncoding([1, 1], [4, 16], [int(num_warps), 1], [1, 0]),
        num_warps=int(num_warps),
    )


@lru_cache(maxsize=1)
def _metax_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "small": (8, 1, 1),
        "wide": (16, 1, 1),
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


def _select_metax_launch_params(
    N: int,
    HV: int,
    T: int,
    V: int,
    q_dtype: torch.dtype,
    final_dtype: torch.dtype,
    is_state_table: bool,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _metax_tuned_policies()
    small = policies["small"]
    wide = policies["wide"]
    if max_bv <= 8:
        return max_bv, small[1], small[2]
    nhv = N * HV
    if (
        nhv <= 16
        or (is_state_table and T > N)
        or (final_dtype == torch.float32 and q_dtype != torch.float32)
    ):
        return min(max_bv, small[0]), small[1], small[2]
    return min(max_bv, wide[0]), wide[1], wide[2]


@lru_cache(maxsize=512, typed=True)
def _resolve_metax_launch_plan(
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

    HV = meta[1]
    V = meta[3]
    is_state_table = meta[45]
    bv, num_warps, num_stages = _select_metax_launch_params(
        N, HV, T, V, q_dtype, final_dtype, is_state_table
    )
    nv = (V + bv - 1) // bv
    total_blocks = nv * N * HV
    grid_i32 = total_blocks <= _MAX_INT32
    metax_meta = meta[:5] + (bv,) + meta[6:] + (grid_i32, num_warps, num_stages)
    metax_grid = (total_blocks,)
    return (
        False,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        metax_grid,
        metax_meta,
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
    logger.debug("GEMS_METAX FUSED_SIGMOID_GATING_DELTA_RULE_UPDATE")
    if isinstance(beta, bool) or isinstance(threshold, bool) or isinstance(scale, bool):
        raise ValueError("`beta`, `threshold`, and `scale` must not be bool.")
    (
        is_empty,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        grid,
        metax_meta,
        launch_cfg,
        N,
        T,
        pool,
        indices_width,
    ) = _resolve_metax_launch_plan(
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

    is_state_table = bool(metax_meta[45])
    token_major_unindexed_h0 = (
        initial_state is not None
        and ssm_state_indices is None
        and not inplace_final_state
        and initial_state.shape[0] >= q.shape[0] * q.shape[1]
        and q.shape[0] * q.shape[1] > N
    )
    if _can_use_metax_tle_gdn_update(
        A_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        initial_state,
        inplace_final_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        is_kda,
        is_state_table,
        token_major_unindexed_h0,
    ):
        eff_scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
        with torch_device_fn.device(dev):
            _launch_metax_tle_gdn_update(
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
                ssm_state_indices,
                beta,
                threshold,
                eff_scale,
                pool,
                inplace_final_state,
                use_qk_l2norm_in_kernel,
                is_kda,
            )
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
            metax_meta,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return o, final_state


__all__ = ["fused_sigmoid_gating_delta_rule_update"]
