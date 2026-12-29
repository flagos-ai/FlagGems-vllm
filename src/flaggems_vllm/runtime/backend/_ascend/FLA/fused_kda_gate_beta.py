# SPDX-License-Identifier: Apache-2.0
"""Ascend-specialised whole-row gate and beta activation kernel."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.chunk_kda import (
    _fused_kda_gate_beta as _generic_fused_kda_gate_beta,
)
from flaggems_vllm.ops.FLA.chunk_kda import _is_hcu_device

# Keep the whole row in one tile on Ascend; H*D >= 1024 is capped below.
_GATE_ROW_BLOCK = 16384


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
    NSTEPS: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    """Process ``NSTEPS`` consecutive ``BT``-token tiles per program."""
    i_tg, i_b = tl.program_id(0), tl.program_id(1)
    o_c = tl.arange(0, HD)
    o_b = tl.arange(0, HB)
    m_bcol = o_b[None, :] < H
    o_h = o_c // D
    b_a = tl.exp(tl.load(A_log + o_h).to(tl.float32))

    for s in tl.static_range(NSTEPS):
        i_t = i_tg * NSTEPS + s
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_tc = m_t[:, None]

        p_g = (
            raw_g + i_b * stride_g_batch + o_t[:, None] * stride_g_token + o_c[None, :]
        )
        b_g = tl.load(p_g, mask=m_tc, other=0.0).to(tl.float32)
        if HAS_DT_BIAS:
            b_g += tl.load(dt_bias + o_c).to(tl.float32)[None, :]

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

        m_b = m_tc & m_bcol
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
    """Launch the Ascend row kernel when the layout is supported."""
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

    block = _GATE_ROW_BLOCK
    if hd >= 1024:
        block = min(block, 8192)
    bt = min(16, max(1, block // hd))
    row_tiles = triton.cdiv(T, bt)
    if row_tiles >= 1024:
        nsteps = 4
    elif row_tiles >= 64:
        nsteps = 2
    else:
        nsteps = 1
    _kda_gate_beta_row_kernel[(triton.cdiv(row_tiles, nsteps), B)](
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
        NSTEPS=nsteps,
        HAS_DT_BIAS=dt_bias is not None,
        USE_LOWER_BOUND=lower_bound is not None,
        USE_EXP2=_is_hcu_device(),
        num_warps=2,
    )
    return True


def _fused_kda_gate_beta(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
    out_dtype: torch.dtype | None = None,
    beta_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, D = raw_g.shape
    assert raw_beta.shape == (B, T, H)
    assert raw_g.stride()[2:] == (D, 1)
    assert raw_beta.stride(2) == 1
    gate = torch.empty(
        (B, T, H, D), dtype=out_dtype or torch.float32, device=raw_g.device
    )
    beta = torch.empty(
        (B, T, H), dtype=beta_dtype or torch.float32, device=raw_beta.device
    )
    if T > 0 and not _launch_gate_row(
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        gate,
        beta,
        lower_bound,
        1.0,
        20.0,
    ):
        return _generic_fused_kda_gate_beta(
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            lower_bound,
            out_dtype=out_dtype,
            beta_dtype=beta_dtype,
        )
    return gate, beta


def fused_kda_gate_beta(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Activate the gate and beta, returning float32 tensors."""
    B, T, H, D = raw_g.shape
    assert raw_beta is not None
    assert raw_beta.shape == (B, T, H)
    assert raw_g.stride()[2:] == (D, 1)
    assert raw_beta.stride(2) == 1
    assert A_log.numel() == H
    return _fused_kda_gate_beta(raw_g, raw_beta, A_log, dt_bias, lower_bound)
