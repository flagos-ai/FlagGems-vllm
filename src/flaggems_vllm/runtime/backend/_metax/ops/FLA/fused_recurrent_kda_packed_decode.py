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

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

logger = logging.getLogger(__name__)

_MAX_GRID_YZ = 65535


@lru_cache(maxsize=1)
def _metax_tle_kda_decode_available() -> bool:
    if tle is None or not hasattr(triton, "layout_tune"):
        return False
    try:
        from triton._common_ir import ENABLED as common_ir_enabled
    except ImportError:
        return False
    if not common_ir_enabled:
        return False
    gpu = getattr(tle, "gpu", None)
    metax = getattr(gpu, "metax", None)
    return (
        gpu is not None
        and metax is not None
        and hasattr(gpu, "set_layout")
        and hasattr(gpu, "BlockEncoding")
        and hasattr(metax, "iglp")
    )


if tle is not None:

    @triton.jit(do_not_specialize=["scale", "lower_bound"])
    def _metax_tle_packed_decode_kernel(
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
        stride_mixed_token,
        stride_g_token,
        stride_beta_token,
        stride_out_token,
        stride_state_token,
        stride_state_indices,
        H,
        POOL,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_LOWER_BOUND: tl.constexpr,
        ALIGNED: tl.constexpr,
        H_ENC: tl.constexpr,
    ):
        i_v = tl.program_id(0).to(tl.int64)
        i_nh = tl.program_id(1).to(tl.int64)
        i_n = i_nh // H
        i_h = i_nh % H

        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)

        state_idx = tl.load(state_indices + i_n * stride_state_indices).to(tl.int64)
        p_out = out + i_n * stride_out_token + i_h * V + o_v
        if (state_idx <= 0) | (state_idx >= POOL):
            zero_v = tl.zeros([BV], dtype=out.dtype.element_ty)
            if ALIGNED:
                tl.store(p_out, zero_v)
            else:
                tl.store(p_out, zero_v, mask=o_v < V)
            return

        p_state = (
            state
            + state_idx * stride_state_token
            + i_h * (V * K)
            + o_v[:, None] * K
            + o_k[None, :]
        )
        p_mixed = mixed_qkv + i_n * stride_mixed_token
        o_k2 = o_k[None, :]

        if ALIGNED:
            b_q = tl.load(p_mixed + i_h * K + o_k).to(tl.float32)
            b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k).to(tl.float32)
            b_v = tl.load(p_mixed + (2 * H * K) + i_h * V + o_v).to(tl.float32)
            b_g = tl.load(raw_g + i_n * stride_g_token + i_h * K + o_k2).to(tl.float32)
            b_bias = tl.load(dt_bias + i_h * K + o_k2).to(tl.float32)
        else:
            mask_k = o_k < K
            mask_k2 = o_k2 < K
            mask_v = o_v < V
            b_q = tl.load(p_mixed + i_h * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            b_v = tl.load(
                p_mixed + (2 * H * K) + i_h * V + o_v, mask=mask_v, other=0.0
            ).to(tl.float32)
            b_g = tl.load(
                raw_g + i_n * stride_g_token + i_h * K + o_k2, mask=mask_k2, other=0.0
            ).to(tl.float32)
            b_bias = tl.load(dt_bias + i_h * K + o_k2, mask=mask_k2, other=0.0).to(
                tl.float32
            )

        b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)) * scale
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)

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

        if ALIGNED:
            b_state = tl.load(p_state).to(tl.float32)
        else:
            mask_state = (o_v < V)[:, None] & (o_k < K)[None, :]
            b_state = tl.load(p_state, mask=mask_state, other=0.0).to(tl.float32)
        b_state = tle.gpu.set_layout(b_state, H_ENC)
        b_state *= tl.exp(b_gate)
        b_beta = tl.sigmoid(
            tl.load(raw_beta + i_n * stride_beta_token + i_h).to(tl.float32)
        )
        b_v = (b_v - tl.sum(b_state * b_k[None, :], 1)) * b_beta
        b_state += b_v[:, None] * b_k[None, :]
        b_out = tl.sum(b_state * b_q[None, :], 1)

        if ALIGNED:
            tl.store(p_out, b_out.to(out.dtype.element_ty))
            tl.store(p_state, b_state.to(state.dtype.element_ty))
        else:
            mask_k = o_k < K
            mask_v = o_v < V
            mask_state = mask_v[:, None] & mask_k[None, :]
            tl.store(p_out, b_out.to(out.dtype.element_ty), mask=mask_v)
            tl.store(p_state, b_state.to(state.dtype.element_ty), mask=mask_state)
        tle.gpu.metax.iglp(config_2=2, config_5=1, config_6=2)


@lru_cache(maxsize=1)
def _tuned_tle_packed_decode_kernel():
    return triton.layout_tune()(_metax_tle_packed_decode_kernel)


@libentry()
@triton.jit(do_not_specialize=["scale", "lower_bound"])
def _metax_packed_decode_kernel(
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

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    state_idx = tl.load(state_indices + i_n * stride_state_indices).to(tl.int64)
    p_out = out + i_n * stride_out_token + i_h * V + o_v
    if (state_idx <= 0) | (state_idx >= POOL):
        zero_v = tl.zeros([BV], dtype=out.dtype.element_ty)
        if V_EXACT:
            tl.store(p_out, zero_v)
        else:
            tl.store(p_out, zero_v, mask=o_v < V)
        return

    p_state = (
        state
        + state_idx * stride_state_token
        + i_h * (V * K)
        + o_v[:, None] * K
        + o_k[None, :]
    )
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
    b_state += b_v[:, None] * b_k[None, :]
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
def _metax_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny_fp32": (4, 1, 1),
        "small_fp32": (16, 1, 1),
        "wide_fp32": (8, 1, 1),
        "tiny_half": (32, 4, 1),
        "wide_half": (16, 1, 1),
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


def _select_metax_launch_params(
    B: int,
    H: int,
    V: int,
    act_dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _metax_tuned_policies()
    bh = B * H
    if state_dtype == torch.float32:
        if act_dtype != torch.float32 and bh <= 16:
            key = "tiny_fp32"
        elif act_dtype != torch.float32 and 48 <= bh <= 128:
            key = "small_fp32"
        else:
            key = "wide_fp32"
    else:
        key = "tiny_half" if bh <= 16 else "wide_half"
    bv, w, s = policies[key]
    return min(max_bv, bv), w, s


@lru_cache(maxsize=512, typed=True)
def _resolve_metax_packed_decode_plan(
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
    bv, num_warps, num_stages = _select_metax_launch_params(
        B, H, V, m_meta[2], s_meta[2]
    )
    nv = (V + bv - 1) // bv
    total_blocks = nv * H * B
    grid_3d = H <= _MAX_GRID_YZ and B <= _MAX_GRID_YZ
    grid_i32 = total_blocks <= _MAX_INT32
    metax_grid = (nv, H, B) if grid_3d else (total_blocks,)
    k_exact = K == BK
    v_exact = V % bv == 0
    metax_meta = (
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
            num_warps,
            num_stages,
        )
    )
    return (
        False,
        out_shape,
        out_dtype,
        metax_grid,
        metax_meta,
        num_warps,
        num_stages,
        scale_f,
        lb_f,
    )


def _can_use_metax_tle_kda_decode(
    B: int, H: int, K: int, V: int, state_dtype: torch.dtype
) -> bool:
    if not _metax_tle_kda_decode_available():
        return False
    # Measured on C550: TLE BlockEncoding+iglp (BV=16, 1 warp) beats the generic
    # MetaX kernel on half-precision state with K=128 and >=32 (B*H) heads,
    # while FP32 state and tiny batches prefer smaller BV in the existing path.
    if state_dtype not in (torch.float16, torch.bfloat16):
        return False
    if K != 128 or V < 16:
        return False
    if not (32 <= B * H <= _MAX_GRID_YZ):
        return False
    return True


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
    logger.debug("GEMS_METAX FUSED_RECURRENT_KDA_PACKED_DECODE")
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
        metax_meta,
        num_warps,
        num_stages,
        scale_f,
        lb_f,
    ) = _resolve_metax_packed_decode_plan(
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

    H, K, V = metax_meta[0], metax_meta[1], metax_meta[2]
    B = mixed_qkv.shape[0]
    if _can_use_metax_tle_kda_decode(B, H, K, V, initial_state.dtype):
        bk = max(triton.next_power_of_2(K), 64)
        bv = 16
        nw = 1
        nv = triton.cdiv(V, bv)
        with torch_device_fn.device(dev):
            _tuned_tle_packed_decode_kernel()[(nv, B * H)](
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
                metax_meta[5],
                metax_meta[6],
                metax_meta[15],
                metax_meta[7],
                metax_meta[8],
                metax_meta[16],
                H,
                metax_meta[14],
                K=K,
                V=V,
                BK=bk,
                BV=bv,
                USE_LOWER_BOUND=bool(metax_meta[9]),
                ALIGNED=(K == bk and V % bv == 0),
                H_ENC=tle.gpu.BlockEncoding([1, 1], [4, 16], [nw, 1], [1, 0]),
                num_warps=nw,
            )
        return out, initial_state

    with torch_device_fn.device(dev):
        _metax_packed_decode_kernel[grid](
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
            metax_meta,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out, initial_state


__all__ = ["fused_recurrent_kda_packed_decode"]
