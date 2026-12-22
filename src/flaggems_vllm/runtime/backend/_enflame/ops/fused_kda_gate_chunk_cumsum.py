# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""GCU implementation of the KDA gate activation and chunk-local prefix sum."""

import logging
import math
import numbers

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.fused_kda_gate_chunk_cumsum import (
    _FLOAT_DTYPES,
    _check_tensor,
    _prepare_auto_indices,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

RCP_LN2 = 1.4426950216


@triton.jit
def _gate_activation(
    value,
    scale,
    beta,
    threshold,
    SAFE_GATE: tl.constexpr,
    LOWER_BOUND: tl.constexpr,
):
    if SAFE_GATE:
        return LOWER_BOUND * tl.sigmoid(scale * value)
    scaled = value * beta
    return scale * tl.where(
        scaled > threshold, value, (1.0 / beta) * tl.log(1.0 + tl.exp(scaled))
    )


@libentry()
@triton.jit(do_not_specialize=["cumsum_scale", "beta", "threshold", "T", "N_SEQ"])
def kda_gate_cumsum_kernel(
    g,
    A,
    y,
    g_bias,
    cu_seqlens,
    chunk_indices,
    cumsum_scale,
    beta,
    threshold,
    T,
    N_SEQ,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BH: tl.constexpr,
    W: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    LOWER_BOUND: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    AUTO_INDICES: tl.constexpr,
    WIDE: tl.constexpr,
    PADDED_C: tl.constexpr,
    FLAT_GRID: tl.constexpr,
    HGROUPS: tl.constexpr,
):
    if FLAT_GRID:
        pid = tl.program_id(0)
        i_t = pid // HGROUPS
        i_hg = pid % HGROUPS
        i_b = tl.program_id(1)
    else:
        i_t = tl.program_id(0)
        i_hg = tl.program_id(1)
        i_b = tl.program_id(2)
    i_h = i_hg * BH

    valid = True
    if IS_VARLEN:
        if AUTO_INDICES:
            total = tl.load(chunk_indices + N_SEQ).to(tl.int32)
            valid = i_t < total
            lo = 0
            hi = N_SEQ
            while lo < hi:
                mid = (lo + hi) // 2
                end = tl.load(chunk_indices + mid + 1).to(tl.int32)
                move = i_t >= end
                lo = tl.where(move, mid + 1, lo)
                hi = tl.where(move, hi, mid)
            i_n = tl.minimum(lo, N_SEQ - 1)
            st = i_t - tl.load(chunk_indices + i_n).to(tl.int32)
        else:
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
            st = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        if WIDE:
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        else:
            bos = tl.load(cu_seqlens + i_n).to(tl.int32)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        Tseq = eos - bos
        if AUTO_INDICES:
            valid = valid & (st * CHUNK < Tseq)
    else:
        if WIDE:
            bos = (i_b * T).to(tl.int64)
        else:
            bos = i_b * T
        st = i_t
        Tseq = T
    if AUTO_INDICES:
        if not valid:
            return

    o_t = st * CHUNK + tl.arange(0, BLOCK_T)
    o_c = tl.arange(0, W)
    m_t = o_t < Tseq
    if PADDED_C:
        m_c = o_c < BH * D
        m_g = m_t[:, None] & m_c[None, :]
    else:
        m_g = m_t[:, None]

    if WIDE:
        base = (bos * H + i_h) * D
        row_off = o_t.to(tl.int64) * (H * D)
    else:
        base = (bos * H + i_h) * D
        row_off = o_t * (H * D)
    p_g = g + base + row_off[:, None] + o_c[None, :]
    p_y = y + base + row_off[:, None] + o_c[None, :]

    b_g = tl.load(p_g, mask=m_g, other=0.0).to(tl.float32)
    b_bias = tl.zeros((W,), tl.float32)
    if HAS_BIAS:
        if PADDED_C:
            b_bias = tl.load(g_bias + i_h * D + o_c, mask=o_c < BH * D, other=0.0).to(
                tl.float32
            )
        else:
            b_bias = tl.load(g_bias + i_h * D + o_c).to(tl.float32)
        b_g = b_g + b_bias[None, :]

    if PADDED_C:
        b_a = tl.load(A + i_h + (o_c // D), mask=o_c < BH * D, other=0.0).to(tl.float32)
    else:
        b_a = tl.load(A + i_h + (o_c // D)).to(tl.float32)
    if SAFE_GATE:
        b_a = tl.exp(b_a)
    else:
        b_a = -tl.exp(b_a)
    b_gate = _gate_activation(
        b_g, b_a[None, :], beta, threshold, SAFE_GATE, LOWER_BOUND
    )

    o_i = tl.arange(0, BLOCK_T)
    m_cumsum = tl.where(o_i[:, None] >= o_i[None, :], 1.0, 0.0)
    b_y = tl.dot(m_cumsum, b_gate, allow_tf32=False) * cumsum_scale
    if BLOCK_T < CHUNK:
        pad_gate = _gate_activation(
            b_bias, b_a, beta, threshold, SAFE_GATE, LOWER_BOUND
        )
        pad_nf = (pad_gate != pad_gate) | (tl.abs(pad_gate) == float("inf"))
        b_y = tl.where(pad_nf[None, :], float("nan"), b_y)
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=m_g)


def _select_head_block(heads, chunks, batches, head_dim):
    if head_dim >= 16 and head_dim & (head_dim - 1) == 0:
        for bh in (4, 2):
            if (
                heads % bh == 0
                and bh * head_dim <= 512
                and chunks * (heads // bh) * batches >= 32
            ):
                return bh
    return 1


def fused_kda_gate_chunk_cumsum(
    raw_g: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None = None,
    beta: float = 1.0,
    threshold: float = 20.0,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype | None = torch.float,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME FUSED_KDA_GATE_CHUNK_CUMSUM")
    if not isinstance(raw_g, torch.Tensor):
        raise TypeError("raw_g must be a Tensor")
    if runtime.device.name == "cpu":
        raise NotImplementedError("This implementation requires an accelerator")
    if raw_g.device.type != runtime.device.name:
        raise NotImplementedError("raw_g must use the active accelerator backend")
    _check_tensor("raw_g", raw_g, raw_g.device, _FLOAT_DTYPES)
    if raw_g.ndim != 4:
        raise ValueError("raw_g must have shape [B,T,H,D]")
    B, T, H, D = raw_g.shape
    if H == 0 or D == 0:
        raise ValueError("H and D must be positive")
    if not isinstance(chunk_size, int) or chunk_size not in (32, 64, 128):
        raise NotImplementedError("chunk_size must be 32, 64 or 128")
    if not isinstance(safe_gate, bool):
        raise TypeError("safe_gate must be a Python bool")
    if not all(
        isinstance(value, numbers.Real) for value in (beta, threshold, lower_bound)
    ):
        raise TypeError("beta, threshold and lower_bound must be real scalars")
    if output_dtype is not None and not isinstance(output_dtype, torch.dtype):
        raise TypeError("output_dtype must be a torch.dtype or None")
    dtype = raw_g.dtype if output_dtype is None else output_dtype
    if dtype not in _FLOAT_DTYPES:
        raise NotImplementedError(f"output dtype {dtype} is unsupported")
    _check_tensor("A_log", A_log, raw_g.device, _FLOAT_DTYPES)
    if A_log.numel() != H:
        raise ValueError("A_log must have H elements")
    if g_bias is not None:
        _check_tensor("g_bias", g_bias, raw_g.device, _FLOAT_DTYPES)
        if g_bias.numel() != H * D:
            raise ValueError("g_bias must have H*D elements")
    if safe_gate:
        if not math.isfinite(lower_bound):
            raise ValueError("lower_bound must be finite")
    elif not math.isfinite(beta) or beta <= 0 or not math.isfinite(threshold):
        raise ValueError("softplus beta must be positive/finite and threshold finite")

    auto_indices = cu_seqlens is not None and chunk_indices is None
    grid_batches = B
    NT = triton.cdiv(T, chunk_size)
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError("Packed inputs require B=1")
        _check_tensor(
            "cu_seqlens", cu_seqlens, raw_g.device, (torch.int32, torch.int64)
        )
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError("cu_seqlens must have shape [N+1] with N>=1")
        if auto_indices:
            chunk_indices, NT = _prepare_auto_indices(cu_seqlens, T, chunk_size)
            grid_batches = 1
        else:
            _check_tensor(
                "chunk_indices",
                chunk_indices,
                raw_g.device,
                (torch.int32, torch.int64),
            )
            if chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2:
                raise ValueError("chunk_indices must have shape [NT,2]")
            NT = chunk_indices.shape[0]
            if T > 0 and NT == 0:
                raise ValueError("Nonempty packed input requires chunk indices")

    y = torch.empty_like(raw_g, dtype=dtype)
    if raw_g.numel() == 0:
        return y
    A_log = A_log.view(-1)
    if g_bias is not None:
        g_bias = g_bias.view(-1)

    bh = _select_head_block(H, NT, grid_batches, D)
    head_groups = triton.cdiv(H, bh)
    block_t = min(chunk_size, max(16, triton.next_power_of_2(min(T, chunk_size))))
    width = max(16, triton.next_power_of_2(bh * D))
    padded_c = width != bh * D
    wide = (T + chunk_size) * H * D * B >= 2**31
    is_varlen = cu_seqlens is not None
    has_bias = g_bias is not None
    n_seq = cu_seqlens.numel() - 1 if is_varlen else 0
    flat_grid = head_groups > 255
    if flat_grid:
        if NT * head_groups > 65535:
            raise NotImplementedError("Chunk/head grid exceeds the grid x limit")
        grid = (NT * head_groups, grid_batches)
    else:
        grid = (NT, head_groups, grid_batches)
    num_warps = bh

    with runtime.torch_device_fn.device(raw_g.device):
        kda_gate_cumsum_kernel[grid](
            raw_g,
            A_log,
            y,
            g_bias,
            cu_seqlens,
            chunk_indices,
            RCP_LN2,
            float(beta),
            float(threshold),
            T,
            n_seq,
            H,
            D,
            chunk_size,
            block_t,
            bh,
            width,
            safe_gate,
            float(lower_bound),
            has_bias,
            is_varlen,
            auto_indices,
            wide,
            padded_c,
            flat_grid,
            head_groups,
            num_warps=num_warps,
        )
    return y
