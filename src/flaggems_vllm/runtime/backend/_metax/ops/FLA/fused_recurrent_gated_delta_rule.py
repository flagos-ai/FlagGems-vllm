# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Retains the recurrent formulation from flash-linear-attention (MIT):
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang.
"""MetaX CommonIR/TLE recurrent GDN forward kernel.

Adapted from FlagTree CommonIR/MetaX example
``19-fused_recurrent_gated_delta_rule.py``. For FP32 recurrent state decode
(``T == 1``, ``K >= 128``), uses ``BV=8`` and MetaX TLE ``cpasync`` state
prefetch to overlap initial state loading with Q/K/V loads and normalization.
All other configurations fall back to the generic Triton implementation.
"""

from __future__ import annotations

import functools
import logging
import math

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule import (
    fused_recurrent_gated_delta_rule_fwd as _generic_fused_recurrent_gated_delta_rule_fwd,
)

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _metax_tle_gdn_available() -> bool:
    """Return True when MetaX CommonIR/TLE cpasync primitives are available."""
    if tle is None:
        return False
    try:
        from triton._common_ir import ENABLED
    except ImportError:
        return False
    if not ENABLED:
        return False
    gpu = getattr(tle, "gpu", None)
    return (
        gpu is not None
        and hasattr(gpu, "alloc")
        and hasattr(gpu, "copy")
        and hasattr(gpu, "async_commit_group")
        and hasattr(gpu, "async_wait_group")
        and hasattr(gpu, "local_ptr")
        and hasattr(gpu, "smem")
    )


@triton.jit
def _recurrent_gdn_tle_metax_kernel(
    Q,
    Kp,
    Vp,
    G,
    Beta,
    State,
    Out,
    Final,
    Cu,
    Indices,
    Accepted,
    scale,
    T: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    POOL: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
    SS: tl.constexpr,
    IX: tl.constexpr,
    WIDTH: tl.constexpr,
    VARLEN: tl.constexpr,
    INDEXED: tl.constexpr,
    TABLE: tl.constexpr,
    SPEC: tl.constexpr,
    INITIAL: tl.constexpr,
    INPLACE: tl.constexpr,
    VECTOR_BETA: tl.constexpr,
    NORMALIZE: tl.constexpr,
    HAS_G: tl.constexpr,
    HAS_BETA: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_TLE_CPASYNC: tl.constexpr,
):
    pid = tl.program_id(0)
    nv = tl.cdiv(V, BV)
    iv = pid % nv
    nh = pid // nv
    n, hv = nh // HV, nh % HV
    h = hv // (HV // H)
    if VARLEN:
        start = tl.load(Cu + n).to(tl.int64)
        end = tl.load(Cu + n + 1).to(tl.int64)
        batch = 0
    else:
        start, end = 0, T
        batch = n
    rk = tl.arange(0, BK)
    rv = iv * BV + tl.arange(0, BV)
    mask = (rv[:, None] < V) & (rk[None, :] < K)
    slot = n.to(tl.int64)
    valid = True
    if INDEXED:
        col = 0
        if SPEC:
            col = tl.load(Accepted + n).to(tl.int64) - 1
        valid = (col >= 0) & (col < WIDTH)
        slot = tl.load(Indices + n * IX[0] + col * IX[1], mask=valid, other=0).to(
            tl.int64
        )
        valid = valid & (slot > 0) & (slot < POOL)
    state_offsets = hv * SS[1] + rv[:, None] * SS[2] + rk[None, :] * SS[3]
    acc = tl.full((BV, BK), 0, tl.float32)
    if USE_TLE_CPASYNC and INITIAL and K == BK and V % BV == 0 and not INDEXED:
        state_tile = tle.gpu.alloc(
            [BV, BK],
            dtype=State.dtype.element_ty,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        if start < end:
            tle.gpu.copy(
                State + slot * SS[0] + state_offsets,
                state_tile,
                (BV, BK),
                is_async=True,
            )
            tle.gpu.async_commit_group()
    elif INITIAL:
        acc = tl.load(
            State + slot * SS[0] + state_offsets, mask=mask & valid, other=0
        ).to(tl.float32)
    for t in range(start, end):
        q = tl.load(
            Q + batch * QS[0] + t * QS[1] + h * QS[2] + rk * QS[3], rk < K, 0
        ).to(tl.float32)
        k = tl.load(
            Kp + batch * KS[0] + t * KS[1] + h * KS[2] + rk * KS[3], rk < K, 0
        ).to(tl.float32)
        v = tl.load(
            Vp + batch * VS[0] + t * VS[1] + hv * VS[2] + rv * VS[3], rv < V, 0
        ).to(tl.float32)
        if NORMALIZE:
            q = q / tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
            k = k / tl.sqrt(tl.sum(k * k, 0) + 1.0e-6)
        q *= scale
        if USE_TLE_CPASYNC and INITIAL and K == BK and V % BV == 0 and not INDEXED:
            if t == start:
                tle.gpu.async_wait_group(0)
                acc = tl.load(tle.gpu.local_ptr(state_tile)).to(tl.float32)
        if HAS_G:
            g = tl.load(G + batch * GS[0] + t * GS[1] + hv * GS[2]).to(tl.float32)
            acc *= tl.exp(g)
        delta = v - tl.sum(acc * k[None, :], 1)
        if HAS_BETA:
            bp = Beta + batch * BS[0] + t * BS[1] + hv * BS[2]
            if VECTOR_BETA:
                beta = tl.load(bp + rv * BS[3], rv < V, 0).to(tl.float32)
            else:
                beta = tl.load(bp).to(tl.float32)
            delta *= beta
        acc += delta[:, None] * k[None, :]
        o = tl.sum(acc * q[None, :], 1)
        tl.store(
            Out + ((batch * T + t) * HV + hv) * V + rv,
            o.to(Out.dtype.element_ty),
            rv < V,
        )
        if not INPLACE:
            tl.store(
                Final
                + ((batch * T + t) * HV + hv) * V * K
                + rv[:, None] * K
                + rk[None, :],
                acc.to(Final.dtype.element_ty),
                mask,
            )
        elif INDEXED:
            store = valid
            if TABLE:
                final_col = t - start
                dest = tl.load(
                    Indices + n * IX[0] + final_col * IX[1], final_col < WIDTH, 0
                ).to(tl.int64)
                store = store & (dest > 0) & (dest < POOL) & (final_col < WIDTH)
            else:
                store = store & (t == end - 1)
                dest = slot
            tl.store(
                Final + dest * SS[0] + state_offsets,
                acc.to(Final.dtype.element_ty),
                mask & store,
            )
    if INPLACE and not INDEXED:
        tl.store(
            Final + slot * SS[0] + state_offsets,
            acc.to(Final.dtype.element_ty),
            mask,
        )


def _should_use_metax_fp32_decode_fastpath(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
) -> bool:
    if (
        initial_state is None
        or initial_state.dtype != torch.float32
        or cu_seqlens is not None
    ):
        return False
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        return False
    B, T, H, K = q.shape
    V = v.shape[3]
    if B <= 0 or T != 1 or K < 128 or V % 8 != 0:
        return False
    return True


def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MetaX stride-aware recurrent GDN forward with TLE cpasync decode fast path."""
    if not _should_use_metax_fp32_decode_fastpath(q, k, v, initial_state, cu_seqlens):
        return _generic_fused_recurrent_gated_delta_rule_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state=initial_state,
            inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    logger.debug("GEMS_METAX FUSED_RECURRENT_GATED_DELTA_RULE_FWD")
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if v.shape[:2] != (B, T) or H == 0 or HV == 0 or HV % H != 0:
        return _generic_fused_recurrent_gated_delta_rule_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state=initial_state,
            inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
    ):
        raise ValueError("scale must be a finite number")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("q/k/v must be fp16, bf16, or fp32")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q, k, and v must share a dtype")

    N = B
    assert initial_state is not None
    if initial_state.ndim != 4 or initial_state.shape[1:] != (HV, V, K):
        raise ValueError("initial_state must have shape [pool,HV,V,K]")
    pool = initial_state.shape[0]
    if ssm_state_indices is None and pool != N:
        raise ValueError("Non-indexed initial_state must have N slots")
    ss = initial_state.stride()
    ix, width = (0, 0), 1
    if ssm_state_indices is not None:
        if ssm_state_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("State indices must be int32/int64")
        if ssm_state_indices.ndim not in (1, 2) or ssm_state_indices.shape[0] != N:
            raise ValueError("State indices must have shape [N] or [N,width]")
        if ssm_state_indices.ndim == 2:
            width = ssm_state_indices.shape[1]
            if width == 0:
                raise ValueError("State table cannot have zero width")
            ix = ssm_state_indices.stride()
        else:
            ix = (ssm_state_indices.stride(0), 0)
    if num_accepted_tokens is not None:
        if ssm_state_indices is None or ssm_state_indices.ndim != 2:
            raise ValueError("Accepted-token counts require a 2D state table")
        if (
            num_accepted_tokens.shape != (N,)
            or not num_accepted_tokens.is_contiguous()
            or num_accepted_tokens.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Accepted-token counts must be contiguous int32/int64 [N]")
    if g is not None and g.shape != (B, T, HV):
        raise ValueError("g must have shape [B,T,HV]")
    if beta is not None and beta.shape not in ((B, T, HV), (B, T, HV, V)):
        raise ValueError("beta must have shape [B,T,HV] or [B,T,HV,V]")
    for tensor in (
        k,
        v,
        g,
        beta,
        initial_state,
        ssm_state_indices,
        num_accepted_tokens,
    ):
        if tensor is not None and tensor.device != q.device:
            raise ValueError("All inputs must be on the same device")
    for tensor in (g, beta):
        if tensor is not None and tensor.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("g/beta must be floating point")

    o = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    final = (
        initial_state
        if inplace_final_state
        else torch.empty(
            (B * T, HV, V, K),
            dtype=initial_state.dtype,
            device=q.device,
        )
    )

    bv = 8
    bk = triton.next_power_of_2(K)
    use_tle_cpasync = (
        _metax_tle_gdn_available()
        and K == bk
        and ssm_state_indices is None
        and ss[3] == 1
    )
    bs = beta.stride() if beta is not None else (0, 0, 0)
    if len(bs) == 3:
        bs = (*bs, 0)
    total = N * HV * triton.cdiv(V, bv)
    _recurrent_gdn_tle_metax_kernel[(total,)](
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        o,
        final,
        None,
        ssm_state_indices,
        num_accepted_tokens,
        scale,
        T,
        H,
        HV,
        K,
        V,
        pool,
        q.stride(),
        k.stride(),
        v.stride(),
        g.stride() if g is not None else (0, 0, 0),
        bs,
        ss,
        ix,
        width,
        False,
        ssm_state_indices is not None,
        ssm_state_indices is not None and ssm_state_indices.ndim == 2,
        num_accepted_tokens is not None,
        True,
        inplace_final_state,
        beta is not None and beta.ndim == 4,
        use_qk_l2norm_in_kernel,
        g is not None,
        beta is not None,
        bk,
        bv,
        use_tle_cpasync,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return o, final
