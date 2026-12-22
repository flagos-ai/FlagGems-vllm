# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""KDA intra-chunk QK scores and triangular inverse, before WY recomputation."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.FLA.chunk_kda_scaled_dot_kkt_fwd import (
    chunk_kda_scaled_dot_kkt_fwd,
)
from flaggems_vllm.ops.FLA.index import prepare_chunk_indices
from flaggems_vllm.ops.FLA.solve_tril import solve_tril

logger = logging.getLogger(__name__)


def _validate_intra(q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size):
    if q.ndim != 4 or k.shape != q.shape or gk is None or beta is None:
        raise ValueError("q/k, cumulative gk and beta are required")
    b, t, h, dk = q.shape
    if h < 1 or b < 1 or dk < 1 or dk > 256:
        raise ValueError("requires B,H>0 and 1<=K<=256")
    if gk.ndim != 4 or (gk.shape[0], gk.shape[1], gk.shape[3]) != (b, t, dk):
        raise ValueError("gk must have [B,T,HV,K] shape")
    hv = gk.shape[2]
    if hv < h or hv % h or beta.shape != (b, t, hv):
        raise ValueError("HV must be a multiple of H and beta must be [B,T,HV]")
    if chunk_size not in (16, 32, 64):
        raise NotImplementedError("chunk_size must be 16, 32 or 64")
    floats = (torch.float16, torch.bfloat16, torch.float32)
    if q.dtype not in floats or k.dtype != q.dtype:
        raise NotImplementedError("q and k must share a floating point dtype")
    if gk.dtype not in floats or beta.dtype not in floats:
        raise NotImplementedError("gk and beta must be floating point")
    tensors = (q, k, gk, beta)
    if any(x.device != q.device for x in tensors):
        raise ValueError("all inputs must share a device")
    if any(not x.is_contiguous() for x in tensors):
        raise NotImplementedError("contiguous seq-first inputs are required")
    if q.device.type == "cpu":
        raise NotImplementedError("a Triton accelerator is required")
    if torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
        raise NotImplementedError("only forward inference is supported")
    if scale is not None and not isinstance(scale, (float, int)):
        raise TypeError("scale must be a Python number")
    if cu_seqlens is not None:
        if (
            b != 1
            or cu_seqlens.ndim != 1
            or cu_seqlens.numel() < 2
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
            or cu_seqlens.device != q.device
            or not cu_seqlens.is_contiguous()
        ):
            raise ValueError("packed CU requires B=1 and contiguous device offsets")
    if chunk_indices is not None and (
        cu_seqlens is None
        or chunk_indices.ndim != 2
        or chunk_indices.shape[1] != 2
        or chunk_indices.dtype not in (torch.int32, torch.int64)
        or chunk_indices.device != q.device
        or not chunk_indices.is_contiguous()
    ):
        raise ValueError(
            "chunk_indices requires packed CU and device int32/int64 [N,2]"
        )
    return hv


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
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + i, tl.load(X + i, i < N, 0), i < N)


def _intra_kkt_solve(q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices):
    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    a, aqk = chunk_kda_scaled_dot_kkt_fwd(
        q,
        k,
        gk=gk,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        output_dtype=torch.float32,
    )
    inv = solve_tril(a, cu_seqlens=cu_seqlens, output_dtype=q.dtype)
    if aqk.dtype != q.dtype:
        out = torch.empty_like(aqk, dtype=q.dtype)
        _cast_aqk[(triton.cdiv(aqk.numel(), 512),)](aqk, out, aqk.numel(), 512)
        aqk = out
    return aqk, inv


def _chunk_kda_fwd_intra_reference(
    q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
):
    b, t, _, _ = q.shape
    hv = gk.shape[2]
    if not t:
        aqk = torch.empty((b, t, hv, chunk_size), device=q.device, dtype=q.dtype)
        return aqk, torch.empty_like(aqk)
    q = _expand_heads(q, hv)
    k = _expand_heads(k, hv)
    # Ascend's portable KKT uses a 16-pair grid, limited to 65535 programs.
    # Paginate complete chunks for large workloads; no cross-chunk dependency.
    pair_tiles = triton.cdiv(chunk_size, 16)
    limit = 65535
    # Indexed packed grids include the final padded rows of every sequence.
    if cu_seqlens is None:
        work_rows = b * t
    elif chunk_indices is not None:
        work_rows = chunk_indices.shape[0] * chunk_size
    else:
        work_rows = t + (cu_seqlens.numel() - 1) * (chunk_size - 1)
    if runtime.device.vendor_name == "ascend" and work_rows * hv * pair_tiles > limit:
        if cu_seqlens is not None:
            if getattr(torch.npu, "is_current_stream_capturing", lambda: True)():
                raise NotImplementedError("large packed KDA intra requires eager mode")
            offsets = cu_seqlens.tolist()
            spans = [(0, a, z) for a, z in zip(offsets, offsets[1:])]
        else:
            spans = [(ib, 0, t) for ib in range(b)]
        rows = (limit // (hv * pair_tiles * chunk_size)) * chunk_size
        if not rows:
            raise NotImplementedError("too many heads for the Ascend KKT grid")
        aqk = torch.empty((b, t, hv, chunk_size), device=q.device, dtype=q.dtype)
        inv = torch.empty_like(aqk)
        for ib, begin, end in spans:
            for start in range(begin, end, rows):
                sl = (slice(ib, ib + 1), slice(start, min(start + rows, end)))
                score, inverse = _intra_kkt_solve(
                    q[sl], k[sl], gk[sl], beta[sl], scale, None, chunk_size, None
                )
                aqk[sl].copy_(score)
                inv[sl].copy_(inverse)
        return aqk, inv
    return _intra_kkt_solve(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
    )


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
    """Return (Aqk, (I + L)^-1), both [B,T,HV,chunk_size] in q.dtype.

    q/k are [B,T,H,K], gk is chunk-local cumulative log2 gate in
    [B,T,HV,K] and beta is [B,T,HV]. L is the strict lower triangular
    gated KKT multiplied by row beta. Aqk is lower inclusive and scaled.
    Q/K may already be normalized; this operation does not normalize them.
    Packed CU must be monotonic, span [0,T], and supply all chunk indices
    exactly once if indices are passed. safe_gate is the vLLM algorithm
    hint; both paths compute the same mathematical operation.
    """
    logger.debug("GEMS CHUNK_KDA_FWD_INTRA")
    _validate_intra(q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size)
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    return _chunk_kda_fwd_intra_reference(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
    )
