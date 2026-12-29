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
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INDEX_DTYPES = (torch.int32, torch.int64)
_MAX_INT32 = 0x7FFFFFFF
_MAX_GRID_YZ = 65535
_DEFAULT_CUDA_STAGES = 3
_LOG2E = tl.constexpr(1.4426950408889634)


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
def _fused_recurrent_kda_packed_decode_kernel(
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
    scale: tl.constexpr = META[17]
    lower_bound: tl.constexpr = META[18]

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

    if BK >= 4:
        o_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    else:
        o_k = tl.arange(0, BK)
    if BV >= 4:
        offs_v = tl.max_contiguous(tl.multiple_of(tl.arange(0, BV), BV), BV)
    else:
        offs_v = tl.arange(0, BV)

    o_v = (
        (i_v32 * BV + offs_v)
        if HEAD_STRIDE_I32
        else (i_v32.to(tl.int64) * BV + offs_v.to(tl.int64))
    )

    state_idx = tl.load(state_indices + i_n * stride_state_indices).to(tl.int64)
    p_out = out + i_n * stride_out_token + i_h * V + o_v
    if (state_idx <= 0) | (state_idx >= POOL):
        zero_out = tl.zeros([BV], dtype=out.dtype.element_ty)
        if V_EXACT:
            tl.store(p_out, zero_out)
        else:
            tl.store(p_out, zero_out, mask=o_v < V)
        return

    row_head_off = (
        (i_h32 * (V * K) + o_v * K) if HEAD_STRIDE_I32 else (i_h * (V * K) + o_v * K)
    )
    p_state = (
        state + (state_idx * stride_state_token + row_head_off)[:, None] + o_k[None, :]
    )
    if K_EXACT & V_EXACT:
        b_state = tl.load(p_state).to(tl.float32)
    else:
        mask_state = (o_v < V)[:, None] & (o_k < K)[None, :]
        b_state = tl.load(p_state, mask=mask_state, other=0.0).to(tl.float32)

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

    if V_EXACT:
        b_v = tl.load(p_mixed + (2 * H * K) + i_h * V + o_v).to(tl.float32)
    else:
        b_v = tl.load(
            p_mixed + (2 * H * K) + i_h * V + o_v, mask=o_v < V, other=0.0
        ).to(tl.float32)

    b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
    b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)

    b_a = tl.math.exp2(tl.load(A_log + i_h).to(tl.float32) * _LOG2E)
    x = b_g + b_bias
    if USE_LOWER_BOUND:
        b_gate = lower_bound * tl.sigmoid(b_a * x)
    else:
        xc = tl.minimum(x, 20.0)
        m_sp = tl.maximum(xc, 0.0)
        sp_val = m_sp + tl.log(1.0 + tl.math.exp2(-tl.abs(xc) * _LOG2E))
        b_softplus = tl.where(x > 20.0, x, sp_val)
        b_gate = -b_a * b_softplus

    b_state *= tl.math.exp2(b_gate * _LOG2E)[None, :]
    b_v -= tl.sum(b_state * b_k[None, :], 1)
    b_beta = tl.sigmoid(
        tl.load(raw_beta + i_n * stride_beta_token + i_h).to(tl.float32)
    )
    b_v *= b_beta
    b_state += b_v[:, None] * b_k[None, :]
    b_out = tl.sum(b_state * b_q[None, :], 1)

    if V_EXACT:
        tl.store(p_out, b_out.to(out.dtype.element_ty))
    else:
        tl.store(p_out, b_out.to(out.dtype.element_ty), mask=o_v < V)

    if K_EXACT & V_EXACT:
        tl.store(p_state, b_state.to(state.dtype.element_ty))
    else:
        mask_state = (o_v < V)[:, None] & (o_k < K)[None, :]
        tl.store(p_state, b_state.to(state.dtype.element_ty), mask=mask_state)


@lru_cache(maxsize=1)
def _tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny_fp32": (16, 1, 3),
        "small_fp32": (16, 1, 3),
        "mid_fp32": (4, 1, 3),
        "wide_fp32": (16, 1, 3),
        "tiny_half": (4, 1, 3),
        "wide_half": (16, 1, 3),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"fused_recurrent_kda_packed_decode_{prof}") or []
        )
        if cfgs:
            cfg = cfgs[0]
            bv = int(cfg.kwargs.get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_launch_params(
    B: int, H: int, V: int, state_dtype: torch.dtype
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _tuned_policies()
    bh = B * H
    if state_dtype == torch.float32:
        if bh <= 96:
            key = "tiny_fp32"
        elif bh <= 256:
            key = "small_fp32"
        elif bh <= 768:
            key = "mid_fp32"
        else:
            key = "wide_fp32"
    else:
        key = "tiny_half" if bh <= 96 else "wide_half"
    bv, w, s = policies[key]
    return min(max_bv, bv), w, s


def _tensor_meta(t: torch.Tensor | None) -> tuple | None:
    if t is None:
        return None
    return (t.shape, t.stride(), t.dtype, t.device)


@lru_cache(maxsize=512, typed=True)
def _resolve_packed_decode_plan(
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
    m_shape, m_strides, m_dtype, dev = m_meta
    g_shape, g_strides, g_dtype, g_dev = g_meta
    b_shape, b_strides, b_dtype, b_dev = b_meta
    A_shape, A_strides, A_dtype, A_dev = A_meta
    dt_shape, dt_strides, dt_dtype, dt_dev = dt_meta
    s_shape, s_strides, s_dtype, s_dev = s_meta
    idx_shape, idx_strides, idx_dtype, idx_dev = idx_meta

    for dt_chk in (m_dtype, g_dtype, b_dtype, A_dtype, dt_dtype, s_dtype):
        if dt_chk not in _FLOAT_DTYPES:
            raise NotImplementedError(
                "fused_recurrent_kda_packed_decode supports FP16, BF16, and FP32."
            )
    if idx_dtype not in _INDEX_DTYPES:
        raise ValueError("`state_indices` must have int32 or int64 dtype.")

    if len(m_shape) != 2 or m_strides[1] != 1:
        raise ValueError("`mixed_qkv` must be 2D and contiguous in its last dim.")
    if len(g_shape) != 4 or g_shape[0] != 1:
        raise ValueError("`raw_g` must have shape [1, B, H, K].")
    if len(b_shape) != 3 or b_shape[0] != 1:
        raise ValueError("`raw_beta` must have shape [1, B, H].")
    if len(s_shape) != 4:
        raise ValueError("`initial_state` must have shape [cache, H, V, K].")

    pool, H, V, K = s_shape
    if min(H, V, K) <= 0:
        raise ValueError("State head and feature dimensions must be positive.")
    if K > 256:
        raise NotImplementedError(
            f"fused_recurrent_kda_packed_decode supports K <= 256 (got K={K})."
        )

    if g_strides[2:] != (K, 1):
        raise ValueError("`raw_g` must be contiguous within each token.")
    if b_strides[2] != 1:
        raise ValueError("`raw_beta` heads must be contiguous.")
    if (
        s_strides[1:] != (V * K, K, 1)
        or s_strides[0] < H * V * K
        or (pool > 0 and s_strides[0] <= 0)
    ):
        raise ValueError(
            "`initial_state` must have dense [H, V, K] inner strides "
            "and disjoint slots."
        )
    if len(idx_shape) != 1:
        raise ValueError("`state_indices` must be one-dimensional.")
    if len(A_shape) != 1 or (A_shape[0] > 1 and A_strides[0] != 1):
        raise ValueError("`A_log` must be contiguous and one-dimensional.")

    dt_numel = math.prod(dt_shape)
    expected_dt_stride = 1
    for sz, st in zip(reversed(dt_shape), reversed(dt_strides)):
        if sz > 1:
            if st != expected_dt_stride:
                raise ValueError("`dt_bias` must be contiguous.")
            expected_dt_stride *= sz

    if any(d != dev for d in (g_dev, b_dev, A_dev, dt_dev, s_dev, idx_dev)):
        raise ValueError("All packed KDA inputs must be on the same device.")

    B = m_shape[0]
    qkv_width = 2 * H * K + H * V
    if g_shape != (1, B, H, K):
        raise ValueError(f"Unexpected raw gate shape {g_shape}.")
    if b_shape != (1, B, H):
        raise ValueError(f"Unexpected raw beta shape {b_shape}.")
    if m_shape[1] != qkv_width:
        raise ValueError(f"Unexpected packed QKV shape {m_shape}.")
    if B > 1 and (m_strides[0] < qkv_width or g_strides[1] < H * K or b_strides[1] < H):
        raise ValueError("Packed KDA inputs must not have overlapping token strides.")
    if A_shape[0] != H or dt_numel != H * K:
        raise ValueError("`A_log` or `dt_bias` has an incompatible shape.")
    if idx_shape[0] != B:
        raise ValueError("`state_indices` must contain one entry per token.")

    if lower_bound is not None:
        if (
            isinstance(lower_bound, bool)
            or not isinstance(lower_bound, (int, float))
            or not math.isfinite(lower_bound)
        ):
            raise ValueError(f"`lower_bound` must be finite (got {lower_bound}).")
        lb_f = float(lower_bound)
        use_lb = True
    else:
        lb_f = 0.0
        use_lb = False

    if scale is None:
        scale_f = K**-0.5
    else:
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0.0
        ):
            raise ValueError(f"`scale` must be finite and positive (got {scale}).")
        scale_f = float(scale)

    out_shape = (1, B, H, V)
    if out_meta is not None:
        o_shape, o_strides, o_dtype, o_dev = out_meta
        if o_dev != dev:
            raise ValueError("`out` must be on the same device as `mixed_qkv`.")
        if o_dtype not in _FLOAT_DTYPES:
            raise NotImplementedError("`out` must be FP16, BF16, or FP32.")
        if o_shape != out_shape:
            raise ValueError(f"`out` must have shape {out_shape}, got {o_shape}.")
        if o_strides[2:] != (V, 1) or (B > 1 and o_strides[1] < H * V):
            raise ValueError(
                "`out` must have dense [H, V] inner strides and disjoint token rows."
            )
        so1 = o_strides[1]
    else:
        so1 = H * V

    if B == 0:
        return (
            True,
            out_shape,
            m_dtype,
            None,
            None,
            None,
            0,
            pool,
            scale_f,
            lb_f,
        )

    BK = 1 << (K - 1).bit_length() if K > 1 else 1
    bv, num_warps, num_stages = _select_launch_params(B, H, V, s_dtype)
    nv = (V + bv - 1) // bv
    total_blocks = nv * B * H
    grid_i32 = total_blocks <= _MAX_INT32
    grid = (total_blocks,)
    meta = (
        H,
        K,
        V,
        BK,
        bv,
        m_strides[0],
        g_strides[1],
        so1,
        s_strides[0],
        use_lb,
        grid_i32,
        num_warps,
        num_stages,
    )
    return (
        False,
        out_shape,
        m_dtype,
        grid,
        meta,
        (num_warps, num_stages),
        B,
        pool,
        scale_f,
        lb_f,
    )


@lru_cache(maxsize=512)
def _resolve_default_packed_decode_plan(
    m_shape: torch.Size,
    m_strides: tuple[int, ...],
    m_dtype: torch.dtype,
    m_dev: torch.device,
    g_shape: torch.Size,
    g_strides: tuple[int, ...],
    g_dtype: torch.dtype,
    g_dev: torch.device,
    b_shape: torch.Size,
    b_strides: tuple[int, ...],
    b_dtype: torch.dtype,
    b_dev: torch.device,
    A_shape: torch.Size,
    A_strides: tuple[int, ...],
    A_dtype: torch.dtype,
    A_dev: torch.device,
    dt_shape: torch.Size,
    dt_strides: tuple[int, ...],
    dt_dtype: torch.dtype,
    dt_dev: torch.device,
    s_shape: torch.Size,
    s_strides: tuple[int, ...],
    s_dtype: torch.dtype,
    s_dev: torch.device,
    idx_shape: torch.Size,
    idx_strides: tuple[int, ...],
    idx_dtype: torch.dtype,
    idx_dev: torch.device,
    out_meta: tuple | None,
    lower_bound: float | None,
    scale: float | None,
) -> tuple:
    (
        is_empty,
        out_shape,
        out_dtype,
        _grid1d,
        meta,
        launch_cfg,
        B,
        pool,
        scale_f,
        lb_f,
    ) = _resolve_packed_decode_plan(
        (m_shape, m_strides, m_dtype, m_dev),
        (g_shape, g_strides, g_dtype, g_dev),
        (b_shape, b_strides, b_dtype, b_dev),
        (A_shape, A_strides, A_dtype, A_dev),
        (dt_shape, dt_strides, dt_dtype, dt_dev),
        (s_shape, s_strides, s_dtype, s_dev),
        (idx_shape, idx_strides, idx_dtype, idx_dev),
        out_meta,
        lower_bound,
        scale,
    )
    if is_empty:
        return True, out_shape, out_dtype, None, None, 0, 0

    H, K, V, BK, bv, sm0, sg1, so1, ss0, use_lb, grid_i32 = meta[:11]
    num_warps, num_stages = launch_cfg
    nv = (V + bv - 1) // bv
    grid_3d = H <= _MAX_GRID_YZ and B <= _MAX_GRID_YZ
    grid = (nv, H, B) if grid_3d else (nv * B * H,)
    default_meta = (
        H,
        K,
        V,
        BK,
        bv,
        sm0,
        sg1,
        so1,
        ss0,
        use_lb,
        K == BK,
        V % bv == 0,
        grid_3d,
        grid_i32,
        pool,
        b_strides[1],
        idx_strides[0],
        scale_f,
        lb_f,
    )
    return False, out_shape, out_dtype, grid, default_meta, num_warps, num_stages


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
    """Single-token KDA decode from packed post-conv QKV, updating state in place.

    Matches vLLM 0.32 `vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent`.
    No online autotune is used because kernel replay mutates `initial_state` in place;
    launch policies are loaded from `tune_configs.yaml` (offline swept with external
    state reset and no CUDA Graph).
    """
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("GEMS FUSED_RECURRENT_KDA_PACKED_DECODE")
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
        default_meta,
        num_warps,
        num_stages,
    ) = _resolve_default_packed_decode_plan(
        mixed_qkv.shape,
        mixed_qkv.stride(),
        mixed_qkv.dtype,
        dev,
        raw_g.shape,
        raw_g.stride(),
        raw_g.dtype,
        raw_g.device,
        raw_beta.shape,
        raw_beta.stride(),
        raw_beta.dtype,
        raw_beta.device,
        A_log.shape,
        A_log.stride(),
        A_log.dtype,
        A_log.device,
        dt_bias.shape,
        dt_bias.stride(),
        dt_bias.dtype,
        dt_bias.device,
        initial_state.shape,
        initial_state.stride(),
        initial_state.dtype,
        initial_state.device,
        state_indices.shape,
        state_indices.stride(),
        state_indices.dtype,
        state_indices.device,
        None if out is None else (out.shape, out.stride(), out.dtype, out.device),
        lower_bound,
        scale,
    )

    if out is None:
        out = torch.empty(out_shape, dtype=out_dtype, device=dev)
    if is_empty:
        return out, initial_state

    if dev.index is not None and torch_device_fn.current_device() != dev.index:
        with torch_device_fn.device(dev):
            if num_stages == _DEFAULT_CUDA_STAGES:
                _fused_recurrent_kda_packed_decode_kernel[grid](
                    mixed_qkv,
                    raw_g,
                    raw_beta,
                    A_log,
                    dt_bias,
                    out,
                    initial_state,
                    state_indices,
                    default_meta,
                    num_warps=num_warps,
                )
            else:
                _fused_recurrent_kda_packed_decode_kernel[grid](
                    mixed_qkv,
                    raw_g,
                    raw_beta,
                    A_log,
                    dt_bias,
                    out,
                    initial_state,
                    state_indices,
                    default_meta,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
    elif num_stages == _DEFAULT_CUDA_STAGES:
        _fused_recurrent_kda_packed_decode_kernel[grid](
            mixed_qkv,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            out,
            initial_state,
            state_indices,
            default_meta,
            num_warps=num_warps,
        )
    else:
        _fused_recurrent_kda_packed_decode_kernel[grid](
            mixed_qkv,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            out,
            initial_state,
            state_indices,
            default_meta,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out, initial_state


__all__ = ["fused_recurrent_kda_packed_decode"]
