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
    _resolve_packed_decode_plan,
    _tensor_meta,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _vector_core_count(device_index: int | None) -> int:
    try:
        return int(triton.runtime.driver.active.utils.get_aivector_core_num())
    except Exception:
        pass
    for mod_path in (
        "triton.backends.ascend.driver",
        "triton.backends.cann.driver",
    ):
        try:
            mod = __import__(mod_path, fromlist=["NPUUtils"])
            return int(mod.NPUUtils().get_aivector_core_num())
        except Exception:
            continue
    return 40


@libentry()
@triton.jit(
    do_not_specialize=[
        "B",
        "pool",
        "scale",
        "lower_bound",
        "stride_beta_token",
        "stride_state_indices",
        "BLOCKS",
        "EXTRA",
    ]
)
def _ascend_kda_packed_decode_kernel(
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
    B: tl.int64,
    pool: tl.int64,
    stride_beta_token: tl.int64,
    stride_state_indices: tl.int64,
    BLOCKS,
    EXTRA,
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

    nv: tl.constexpr = (V + BV - 1) // BV
    FULL_TILE: tl.constexpr = (K == BK) and ((V % BV) == 0)

    core = tl.program_id(0)
    first = core * BLOCKS + tl.minimum(core, EXTRA)
    last = first + BLOCKS + tl.where(core < EXTRA, 1, 0)

    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    linear = tl.arange(0, BV * BK)

    for pid in range(first, last):
        pid64 = pid.to(tl.int64)
        i_v = pid64 % nv
        i_nh = pid64 // nv
        i_n = i_nh // H
        i_h = i_nh % H

        o_v = i_v * BV + tl.arange(0, BV)
        mask_v = o_v < V
        state_idx = tl.load(state_indices + i_n * stride_state_indices).to(tl.int64)
        p_out = out + i_n * stride_out_token + i_h * V + o_v

        if (state_idx <= 0) | (state_idx >= pool):
            tl.store(p_out, tl.zeros([BV], dtype=out.dtype.element_ty), mask=mask_v)
        else:
            if FULL_TILE:
                p_state = (
                    state
                    + state_idx * stride_state_token
                    + i_h * (V * K)
                    + i_v * BV * K
                    + linear
                )
                b_state = tl.load(p_state).to(tl.float32).reshape((BV, BK))
            else:
                flat_v = i_v * BV + linear // BK
                flat_k = linear % BK
                p_state = (
                    state
                    + state_idx * stride_state_token
                    + i_h * (V * K)
                    + flat_v * K
                    + flat_k
                )
                state_mask = (flat_v < V) & (flat_k < K)
                b_state = (
                    tl.load(p_state, mask=state_mask, other=0.0)
                    .to(tl.float32)
                    .reshape((BV, BK))
                )

            p_mixed = mixed_qkv + i_n * stride_mixed_token
            b_q = tl.load(p_mixed + i_h * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
            b_v = tl.load(
                p_mixed + (2 * H * K) + i_h * V + o_v, mask=mask_v, other=0.0
            ).to(tl.float32)

            b_q = (b_q / tl.sqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k, 0) + 1e-6)

            b_g = tl.load(
                raw_g + i_n * stride_g_token + i_h * K + o_k, mask=mask_k, other=0.0
            ).to(tl.float32)
            b_bias = tl.load(dt_bias + i_h * K + o_k, mask=mask_k, other=0.0).to(
                tl.float32
            )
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
            b_v -= tl.sum(b_state * b_k[None, :], 1)
            b_beta = tl.sigmoid(
                tl.load(raw_beta + i_n * stride_beta_token + i_h).to(tl.float32)
            )
            b_v *= b_beta
            b_state += b_v[:, None] * b_k[None, :]
            b_out = tl.sum(b_state * b_q[None, :], 1)

            tl.store(p_out, b_out.to(out.dtype.element_ty), mask=mask_v)
            flat_state = b_state.reshape((BV * BK,)).to(state.dtype.element_ty)
            if FULL_TILE:
                tl.store(p_state, flat_state)
            else:
                tl.store(p_state, flat_state, mask=state_mask)


@lru_cache(maxsize=1)
def _ascend_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny": (32, 1, 1),
        "mid": (64, 1, 1),
        "wide": (128, 1, 1),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"fused_recurrent_kda_packed_decode_{prof}") or []
        )
        if cfgs:
            cfg = cfgs[0]
            bv = int((cfg.kwargs or {}).get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_ascend_launch_params(
    B: int,
    H: int,
    K: int,
    BK: int,
    V: int,
    s_strides: tuple[int, ...],
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    fast_layout = (
        K == BK and V == max_bv and s_strides[0] % 16 == 0 and s_strides[1] % 16 == 0
    )
    if not fast_layout:
        return min(max_bv, 8), 1, 1
    ub_cap_bv = 128 if BK <= 128 else 64
    max_bv = min(max_bv, ub_cap_bv)
    policies = _ascend_tuned_policies()
    bh = B * H
    if bh < 40:
        bv, w, s = policies["tiny"]
    elif bh < 160:
        bv, w, s = policies["mid"]
    else:
        bv, w, s = policies["wide"]
    return min(max_bv, bv), w, s


@lru_cache(maxsize=512, typed=True)
def _resolve_ascend_packed_decode_plan(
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
        return (
            True,
            out_shape,
            out_dtype,
            None,
            None,
            None,
            0,
            pool,
            scale_f,
            lb_f,
            0,
            0,
        )

    H, K, V, BK = meta[0], meta[1], meta[2], meta[3]
    bv, num_warps, num_stages = _select_ascend_launch_params(B, H, K, BK, V, s_meta[1])
    nv = (V + bv - 1) // bv
    total = nv * B * H
    dev = m_meta[3]
    cores = min(total, _vector_core_count(dev.index))
    blocks, extra = divmod(total, cores)
    asc_meta = meta[:4] + (bv,) + meta[5:10] + (num_warps, num_stages)
    return (
        False,
        out_shape,
        out_dtype,
        (cores,),
        asc_meta,
        (num_warps, num_stages),
        B,
        pool,
        scale_f,
        lb_f,
        blocks,
        extra,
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
    logger.debug("GEMS_ASCEND FUSED_RECURRENT_KDA_PACKED_DECODE")
    if not all(
        isinstance(t, torch.Tensor)
        for t in (
            mixed_qkv,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            initial_state,
            state_indices,
        )
    ):
        raise ValueError("All required packed KDA arguments must be torch.Tensor.")
    if out is not None and not isinstance(out, torch.Tensor):
        raise ValueError("`out` must be a torch.Tensor or None.")
    if isinstance(scale, bool) or isinstance(lower_bound, bool):
        raise ValueError("`scale` and `lower_bound` must not be bool.")

    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (
            mixed_qkv,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            initial_state,
            out,
        )
    ):
        raise NotImplementedError(
            "fused_recurrent_kda_packed_decode is inference-only."
        )

    (
        is_empty,
        out_shape,
        out_dtype,
        grid,
        asc_meta,
        launch_cfg,
        B,
        pool,
        scale_f,
        lb_f,
        blocks,
        extra,
    ) = _resolve_ascend_packed_decode_plan(
        _tensor_meta(mixed_qkv),
        _tensor_meta(raw_g),
        _tensor_meta(raw_beta),
        _tensor_meta(A_log),
        _tensor_meta(dt_bias),
        _tensor_meta(initial_state),
        _tensor_meta(state_indices),
        _tensor_meta(out),
        lower_bound,
        scale,
    )

    dev = mixed_qkv.device
    if out is None:
        out = torch.empty(out_shape, dtype=out_dtype, device=dev)
    if is_empty:
        return out, initial_state

    num_warps, num_stages = launch_cfg
    with torch_device_fn.device(dev):
        _ascend_kda_packed_decode_kernel[grid](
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
            B,
            pool,
            raw_beta.stride(1),
            state_indices.stride(0),
            blocks,
            extra,
            asc_meta,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out, initial_state


__all__ = ["fused_recurrent_kda_packed_decode"]
