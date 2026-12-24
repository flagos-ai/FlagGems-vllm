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

import os

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import device as _runtime_device

_GATE_BT = int(os.environ.get("FG_KDA_GATE_BT", "16"))
_GATE_WARPS = int(os.environ.get("FG_KDA_GATE_WARPS", "4"))
_GATE_ROW_BLOCK = int(os.environ.get("FG_KDA_GATE_ROW_BLOCK", "2048"))


@triton.jit
def _kda_gate_beta_row_kernel(
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    gate,
    beta_out,
    lower_bound,
    softplus_beta: tl.constexpr,
    softplus_threshold: tl.constexpr,
    T,
    stride_g_batch: tl.constexpr,
    stride_g_token: tl.constexpr,
    stride_gate_batch: tl.constexpr,
    stride_beta_batch: tl.constexpr,
    stride_beta_token: tl.constexpr,
    stride_beta_out_batch: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    HD: tl.constexpr,
    HB: tl.constexpr,
    BT: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    i_t, i_b = tl.program_id(0), tl.program_id(1)
    o_t = i_t * BT + tl.arange(0, BT)
    o_c = tl.arange(0, HD)
    m_t = o_t < T
    m_tc = m_t[:, None]

    p_g = raw_g + i_b * stride_g_batch + o_t[:, None] * stride_g_token + o_c[None, :]
    b_g = tl.load(p_g, mask=m_tc, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        b_g += tl.load(dt_bias + o_c).to(tl.float32)[None, :]

    o_h = o_c // D
    b_a = tl.exp(tl.load(A_log + o_h).to(tl.float32))
    if USE_LOWER_BOUND:
        if USE_EXP2:
            b_gate = lower_bound * (
                1.0 / (1.0 + tl.exp2(-b_a[None, :] * b_g * 1.4426950408889634))
            )
        else:
            b_gate = lower_bound * tl.sigmoid(b_a[None, :] * b_g)
    else:
        b_scaled = b_g * softplus_beta
        b_softplus = tl.where(
            b_scaled > softplus_threshold,
            b_g,
            tl.log(1.0 + tl.exp(b_scaled)) / softplus_beta,
        )
        b_gate = -b_a[None, :] * b_softplus

    p_gate = gate + i_b * stride_gate_batch + o_t[:, None] * (H * D) + o_c[None, :]
    tl.store(p_gate, b_gate, mask=m_tc)

    o_b = tl.arange(0, HB)
    m_b = m_tc & (o_b[None, :] < H)
    b_beta = tl.load(
        raw_beta
        + i_b * stride_beta_batch
        + o_t[:, None] * stride_beta_token
        + o_b[None, :],
        mask=m_b,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        beta_out + i_b * stride_beta_out_batch + o_t[:, None] * H + o_b[None, :],
        tl.sigmoid(b_beta),
        mask=m_b,
    )


@triton.jit
def _kda_gate_beta_fwd_kernel(
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    gate,
    beta_out,
    lower_bound,
    softplus_beta: tl.constexpr,
    softplus_threshold: tl.constexpr,
    T,
    stride_g_batch: tl.constexpr,
    stride_g_token: tl.constexpr,
    stride_beta_batch: tl.constexpr,
    stride_beta_token: tl.constexpr,
    stride_gate_batch: tl.constexpr,
    stride_beta_out_batch: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    i_t, i_h, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T
    m_d = o_d < D

    p_g = (
        raw_g
        + i_b * stride_g_batch
        + o_t[:, None] * stride_g_token
        + i_h * D
        + o_d[None, :]
    )
    b_g = tl.load(p_g, mask=m_t[:, None] & m_d[None, :], other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        b_bias = tl.load(
            dt_bias + i_h * D + o_d,
            mask=m_d,
            other=0.0,
        ).to(tl.float32)
        b_g += b_bias[None, :]

    b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
    if USE_LOWER_BOUND:
        b_gate = lower_bound * tl.sigmoid(b_a * b_g)
    else:
        b_scaled = b_g * softplus_beta
        b_softplus = tl.where(
            b_scaled > softplus_threshold,
            b_g,
            tl.log(1.0 + tl.exp(b_scaled)) / softplus_beta,
        )
        b_gate = -b_a * b_softplus

    p_gate = (
        gate + i_b * stride_gate_batch + (o_t[:, None] * H + i_h) * D + o_d[None, :]
    )
    tl.store(
        p_gate,
        b_gate,
        mask=m_t[:, None] & m_d[None, :],
    )

    b_beta = tl.load(
        raw_beta + i_b * stride_beta_batch + o_t * stride_beta_token + i_h,
        mask=m_t,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        beta_out + i_b * stride_beta_out_batch + o_t * H + i_h,
        tl.sigmoid(b_beta),
        mask=m_t,
    )


def _launch_gate_row(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    gate: torch.Tensor,
    beta_out: torch.Tensor,
    lower_bound: float | None,
    softplus_beta: float,
    softplus_threshold: float,
) -> bool:
    if os.environ.get("FG_KDA_GATE_ROW", "1").strip() == "0":
        return False
    B, T, H, D = raw_g.shape
    hd = H * D
    if hd & (hd - 1):
        return False
    if raw_g.stride()[2:] != (D, 1) or raw_beta.stride(2) != 1:
        return False
    if gate.stride() != (T * H * D, H * D, D, 1):
        return False
    if beta_out.stride() != (T * H, H, 1):
        return False
    if A_log.numel() != H:
        return False
    bt = min(16, max(1, _GATE_ROW_BLOCK // hd))
    _kda_gate_beta_row_kernel[(triton.cdiv(T, bt), B)](
        raw_g,
        raw_beta,
        A_log,
        dt_bias if dt_bias is not None else A_log,
        gate,
        beta_out,
        float(lower_bound) if lower_bound is not None else 0.0,
        softplus_beta,
        softplus_threshold,
        T,
        raw_g.stride(0),
        raw_g.stride(1),
        gate.stride(0),
        raw_beta.stride(0),
        raw_beta.stride(1),
        beta_out.stride(0),
        H=H,
        D=D,
        HD=hd,
        HB=triton.next_power_of_2(H),
        BT=bt,
        HAS_DT_BIAS=dt_bias is not None,
        USE_LOWER_BOUND=lower_bound is not None,
        USE_EXP2=False,
        num_warps=4,
    )
    return True


def _launch_gate_kernel(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    gate: torch.Tensor,
    beta_out: torch.Tensor,
    lower_bound: float | None,
    softplus_beta: float,
    softplus_threshold: float,
) -> None:
    B, T, H, D = raw_g.shape
    if _launch_gate_row(
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        gate,
        beta_out,
        lower_bound,
        softplus_beta,
        softplus_threshold,
    ):
        return
    BT = _GATE_BT if T >= 128 else min(_GATE_BT, 16)
    _kda_gate_beta_fwd_kernel[(triton.cdiv(T, BT), H, B)](
        raw_g,
        raw_beta,
        A_log,
        dt_bias if dt_bias is not None else A_log,
        gate,
        beta_out,
        float(lower_bound) if lower_bound is not None else 0.0,
        float(softplus_beta),
        float(softplus_threshold),
        T,
        raw_g.stride(0),
        raw_g.stride(1),
        raw_beta.stride(0),
        raw_beta.stride(1),
        gate.stride(0),
        beta_out.stride(0),
        H,
        D,
        BT,
        triton.next_power_of_2(D),
        dt_bias is not None,
        lower_bound is not None,
        num_warps=_GATE_WARPS,
    )


def fused_kda_gate(
    g: torch.Tensor,
    A: torch.Tensor,
    head_k_dim: int,
    g_bias: torch.Tensor | None = None,
    beta: float = 1.0,
    threshold: float = 20.0,
    safe_gate: bool | float | None = None,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """GLM5Next and legacy FLA gate activation with FP32 output."""
    from flaggems_vllm.ops.fused_kda_gate import _normalize_gate_args

    g, A, head_k_dim, g_bias, safe_gate, lower_bound = _normalize_gate_args(
        g, A, head_k_dim, g_bias, safe_gate, lower_bound
    )
    if g.ndim < 1 or head_k_dim < 1 or A.numel() < 1:
        raise ValueError("KDA gate requires a nonempty head/key dimension")
    heads = A.numel()
    hidden = heads * head_k_dim
    if g.shape[-1] != hidden:
        raise ValueError("g.shape[-1] must equal A.numel() * head_k_dim")
    if g_bias is not None and g_bias.numel() != hidden:
        raise ValueError("g_bias must contain H * head_k_dim elements")
    if not g.is_contiguous():
        raise NotImplementedError("KDA gate requires contiguous inputs")
    if g_bias is not None and not g_bias.is_contiguous():
        raise NotImplementedError("KDA gate requires contiguous inputs")
    output = torch.empty(
        (*g.shape[:-1], heads, head_k_dim), device=g.device, dtype=torch.float32
    )
    tokens = g.numel() // hidden
    if tokens == 0:
        return output
    if not A.is_contiguous():
        A = A.contiguous()
    g4 = g.view(1, tokens, heads, head_k_dim)
    gate4 = output.view(1, tokens, heads, head_k_dim)
    dummy_beta = torch.empty((1, tokens, heads), dtype=torch.float32, device=g.device)
    bound = (-5.0 if lower_bound is None else lower_bound) if safe_gate else None
    _launch_gate_kernel(
        g4, dummy_beta, A, g_bias, gate4, dummy_beta, bound, beta, threshold
    )
    return output


def fused_kda_gate_beta(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM ``_fused_kda_gate_beta``: gate and ``sigmoid(beta)`` in one launch."""
    B, T, H, D = raw_g.shape
    assert raw_beta is not None
    assert raw_beta.shape == (B, T, H)
    assert raw_g.stride()[2:] == (D, 1)
    assert raw_beta.stride(2) == 1
    assert A_log.numel() == H
    gate = torch.empty((B, T, H, D), dtype=torch.float32, device=raw_g.device)
    beta_out = torch.empty((B, T, H), dtype=torch.float32, device=raw_beta.device)
    if T > 0:
        _launch_gate_kernel(
            raw_g, raw_beta, A_log, dt_bias, gate, beta_out, lower_bound, 1.0, 20.0
        )
    return gate, beta_out


if _runtime_device.vendor_name == "enflame":
    # Tests fall back to ops.FLA when the vendor FLA package path is absent.
    import flaggems_vllm.ops as _generic_ops_pkg
    import flaggems_vllm.ops.FLA as _generic_fla_pkg

    _generic_ops_pkg.fused_kda_gate = fused_kda_gate
    _generic_fla_pkg.fused_kda_gate = fused_kda_gate
    _generic_ops_pkg.fused_kda_gate_beta = fused_kda_gate_beta
    _generic_fla_pkg.fused_kda_gate_beta = fused_kda_gate_beta


__all__ = ["fused_kda_gate", "fused_kda_gate_beta"]
