# SPDX-License-Identifier: Apache-2.0
"""THead short dense KDA prefill with a register-resident state tile."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.data_movement import contiguous_copy, copy_to
from flaggems_vllm.ops.FLA.chunk_kda_with_fused_gate import (
    _CHUNK,
    _stage_bench,
    _validate,
)
from flaggems_vllm.ops.FLA.chunk_kda_with_fused_gate import (
    chunk_kda_with_fused_gate as _generic,
)
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

_MAX_GRID_Y = 65535
_MAX_INT32 = (1 << 31) - 1


def _use_short(q, v):
    if q.ndim != 4 or v.ndim != 4:
        return False
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    # One grid row per batch/head. Q/K/G, V and the V-first state use
    # flat int32 offsets. Both tuned value tiles must divide V exactly.
    return (
        0 < b * h <= _MAX_GRID_Y
        and 0 < t <= _CHUNK
        and dk == 64
        and dv > 0
        and dv % 8 == 0
        and b * h * max(t * dk, t * dv, dv * dk) <= _MAX_INT32
    )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("ckfg_short"),
    key=["H", "V", "NORM"],
    use_cuda_graph=False,
    do_bench=_stage_bench,
)
@triton.jit(do_not_specialize=["T"])
def _ckfg_short(
    Q,
    K,
    V_in,
    G,
    Beta,
    A_log,
    Bias,
    Initial,
    Out,
    Final,
    scale,
    T,
    H: tl.constexpr,
    V: tl.constexpr,
    NORM: tl.constexpr,
    BV: tl.constexpr,
):
    bh = tl.program_id(1)
    head = bh % H
    cols = tl.arange(0, 64)
    rows = tl.program_id(0) * BV + tl.arange(0, BV)
    indices = (bh * V + rows[:, None]) * 64 + cols[None, :]
    if Initial is None:
        state = tl.zeros((BV, 64), tl.float32)
    else:
        state = tl.load(Initial + indices).to(tl.float32)
    a = -tl.exp(tl.load(A_log + head).to(tl.float32))
    if Bias is not None:
        bias = tl.load(Bias + head * 64 + cols).to(tl.float32)
    for t in range(T):
        token = ((bh // H) * T + t) * H + head
        pos = token * 64 + cols
        q = tl.load(Q + pos).to(tl.float32)
        k = tl.load(K + pos).to(tl.float32)
        raw = tl.load(G + pos).to(tl.float32)
        v = tl.load(V_in + token * V + rows).to(tl.float32)
        beta = tl.load(Beta + token).to(tl.float32)
        if NORM:
            # Match the public operation's materialized low-precision norm.
            q *= tl.rsqrt(tl.sum(q * q, 0) + 1e-6)
            k *= tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
            q = q.to(Q.dtype.element_ty).to(tl.float32)
            k = k.to(K.dtype.element_ty).to(tl.float32)
        if Bias is not None:
            raw += bias
        softplus = tl.where(raw > 20.0, raw, tl.log(1.0 + tl.exp(raw)))
        state *= tl.exp(a * softplus)[None, :]
        delta = (v - tl.sum(state * k[None, :], 1)) * beta
        state += delta[:, None] * k[None, :]
        tl.store(Out + token * V + rows, tl.sum(state * q[None, :], 1) * scale)
    if Final is not None:
        tl.store(Final + indices, state)


def chunk_kda_with_fused_gate(
    q,
    k,
    v,
    raw_g,
    beta,
    A_log,
    g_bias,
    scale=None,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
    **kwargs,
):
    """Use a direct FP32 recurrence for a single dense chunk with 64 keys."""
    logger.debug("GEMS_THEAD CHUNK_KDA_WITH_FUSED_GATE")
    if cu_seqlens is not None or not _use_short(q, v):
        return _generic(
            q,
            k,
            v,
            raw_g,
            beta,
            A_log,
            g_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            **kwargs,
        )

    _validate(q, k, v, raw_g, beta, A_log, g_bias, initial_state, cu_seqlens, scale)
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    v = contiguous_copy(v)
    # Autotuning replays the recurrence. Keep v intact until all reads finish.
    out = torch.empty_like(v)
    final = (
        torch.empty((b, h, dv, dk), dtype=torch.float32, device=q.device)
        if output_final_state
        else None
    )
    _ckfg_short[lambda meta: (dv // meta["BV"], b * h)](
        contiguous_copy(q),
        contiguous_copy(k),
        v,
        contiguous_copy(raw_g),
        contiguous_copy(beta),
        contiguous_copy(A_log),
        contiguous_copy(g_bias) if g_bias is not None else None,
        contiguous_copy(initial_state) if initial_state is not None else None,
        out,
        final,
        dk**-0.5 if scale is None else scale,
        t,
        h,
        dv,
        use_qk_l2norm_in_kernel,
    )
    return copy_to(out, v), final
