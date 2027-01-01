# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Enflame GCU KDA pre-WY intra-chunk scores and triangular inverse."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk_indices import (
    build_chunk_indices,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk_kda_scaled_dot_kkt_fwd import (
    chunk_kda_scaled_dot_kkt_fwd,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.solve_tril import solve_tril
from flaggems_vllm.utils.kda_intra import validate_kda_intra

logger = logging.getLogger(__name__)

# GCU launch limits: grid.x <= 65535, grid.y <= 255.
_GRID_X_MAX = 65535


def _expand_heads(x, hv):
    b, t, h, dk = x.shape
    if h == hv:
        return x
    return (
        x.view(b, t, h, 1, dk)
        .expand(b, t, h, hv // h, dk)
        .contiguous()
        .view(b, t, hv, dk)
    )


@triton.jit
def _cast_aqk(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_tiles = (N + BLOCK - 1) // BLOCK
    for tile in range(pid, num_tiles, num_progs):
        i = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        tl.store(Y + i, tl.load(X + i, i < N, 0), i < N)


def chunk_kda_fwd_intra(
    q,
    k,
    gk=None,
    beta=None,
    scale=None,
    cu_seqlens=None,
    chunk_size=64,
    chunk_indices=None,
    safe_gate=False,
):
    """Return (Aqk, (I + L)^-1), both [B,T,HV,chunk_size] in q.dtype."""
    logger.debug("GEMS_ENFLAME CHUNK_KDA_FWD_INTRA")
    hv = validate_kda_intra(
        q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size
    )
    b, t, _, dk = q.shape
    scale = dk**-0.5 if scale is None else float(scale)
    if not t:
        aqk = torch.empty((b, t, hv, chunk_size), device=q.device, dtype=q.dtype)
        return aqk, torch.empty_like(aqk)
    # GCU: Triton reads int64 buffers with garbage values; normalize packed
    # metadata to int32 once and reuse it across both kernels.
    if cu_seqlens is not None and cu_seqlens.dtype == torch.int64:
        cu_seqlens = cu_seqlens.to(torch.int32)
    if chunk_indices is not None and chunk_indices.dtype == torch.int64:
        chunk_indices = chunk_indices.to(torch.int32)
    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = build_chunk_indices(cu_seqlens, chunk_size, t)
    q_exp = _expand_heads(q, hv)
    k_exp = _expand_heads(k, hv)
    a, aqk = chunk_kda_scaled_dot_kkt_fwd(
        q_exp,
        k_exp,
        gk=gk,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        output_dtype=torch.float32,
    )
    inv = solve_tril(
        a,
        cu_seqlens=cu_seqlens,
        output_dtype=q.dtype,
        chunk_indices=chunk_indices,
    )
    if aqk.dtype != q.dtype:
        out = torch.empty_like(aqk, dtype=q.dtype)
        grid = (min(triton.cdiv(aqk.numel(), 512), _GRID_X_MAX),)
        _cast_aqk[grid](aqk, out, aqk.numel(), 512)
        aqk = out
    return aqk, inv
