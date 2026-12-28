# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Intra-token KDA tiles for MThreads."""

import logging
import math

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.FLA.chunk_kda_intra_token_parallel import (
    chunk_kda_fwd_intra_token_parallel as _generic,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

__all__ = ["chunk_kda_fwd_intra_token_parallel"]


def can_use_intra_tiles(q, k, gk, beta, aqk, akk, scale, cu, bt, bc, use_graph):
    """Leave unsupported layouts and all error reporting to the generic entry."""
    if (
        use_graph
        or type(bt) is not int
        or type(bc) is not int
        or bc <= 0
        or bt <= 0
        or bt % bc
        or not isinstance(scale, (float, int))
        or not math.isfinite(scale)
        or not isinstance(q, torch.Tensor)
        or q.ndim != 4
        or q.dtype not in (torch.float16, torch.bfloat16)
    ):
        return False
    batch, tokens, heads, width = q.shape
    device = q.device
    if (
        device.type != runtime.device.name
        or not batch
        or not tokens
        or not heads
        or width not in (64, 128)
        or batch * tokens * heads * max(width, bt) >= 2**31
    ):
        return False

    tensors = (q, k, gk, beta, aqk, akk)
    if cu is not None:
        if (
            batch != 1
            or not isinstance(cu, torch.Tensor)
            or cu.dtype not in (torch.int32, torch.int64)
            or cu.ndim != 1
            or not 2 <= cu.numel() <= 17
        ):
            return False
        tensors += (cu,)
    for tensor in tensors:
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != device
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or tensor.requires_grad
        ):
            return False
    if (
        k.shape != q.shape
        or k.dtype != q.dtype
        or gk.shape != q.shape
        or gk.dtype != torch.float32
        or beta.shape != (batch, tokens, heads)
        or beta.dtype != torch.float32
        or aqk.shape != (batch, tokens, heads, bt)
        or aqk.dtype != q.dtype
        or akk.shape != (batch, tokens, heads, bc)
        or akk.dtype != torch.float32
    ):
        return False

    # data_ptr includes any storage offset. Recheck both byte ranges on every call.
    a, b = aqk.data_ptr(), akk.data_ptr()
    a_end, b_end = a + aqk.nbytes, b + akk.nbytes
    if a < b_end and b < a_end:
        return False
    for tensor in (q, k, gk, beta, cu):
        if tensor is not None:
            start = tensor.data_ptr()
            end = start + tensor.nbytes
            if (start < a_end and a < end) or (start < b_end and b < end):
                return False
    return True


@triton.jit
def intra_position(token, Cu, T, N):
    if Cu is not None:
        # The greatest start <= token is valid even with duplicate offsets.
        # Only the number of starts is bounded, not their spacing.
        seq = tl.arange(0, 16)
        starts = tl.load(Cu + seq, seq < N, 0).to(tl.int32)
        local = token - tl.max(tl.where(starts <= token, starts, 0), axis=0)
    else:
        local = token % T
    return local


@triton.jit
def write_intra_rows(
    Q,
    K,
    G,
    Beta,
    Aqk,
    Akk,
    scale,
    token,
    heads,
    local,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    rows = token * H + heads
    offset = rows[:, None] * D + tl.arange(0, D)[None, :]
    q = tl.load(Q + offset).to(tl.float32)
    k_beta = tl.load(K + offset).to(tl.float32) * tl.load(Beta + rows)[:, None]
    gate = tl.load(G + offset)
    col = local % BC
    qk_base = rows * BT + local % BT - col
    for j in range(0, col + 1):
        other = offset + (j - col) * (H * D)
        key = tl.load(K + other).to(tl.float32)
        weighted = key * tl.exp2(gate - tl.load(G + other))
        qk = tl.sum(q * weighted, axis=1) * scale
        kk = tl.sum(k_beta * weighted, axis=1)
        tl.store(Aqk + qk_base + j, qk)
        tl.store(Akk + rows * BC + j, kk * tl.where(j == col, 0.0, 1.0))


@triton.jit(do_not_specialize=["T"])
def _short_intra_kernel(
    Q,
    K,
    G,
    Beta,
    Aqk,
    Akk,
    scale,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BJ: tl.constexpr,
):
    # A short sequence has few independent tokens. Reduce multiple columns
    # per program so the reduction lanes can work on them concurrently.
    token = tl.program_id(0)
    head = tl.program_id(1)
    row = token * H + head
    local = token % T
    col = local % BC
    offset = row * D + tl.arange(0, D)
    q = tl.load(Q + offset).to(tl.float32)
    k_beta = tl.load(K + offset).to(tl.float32) * tl.load(Beta + row)
    gate = tl.load(G + offset)

    for start in range(0, col + 1, BJ):
        j = start + tl.arange(0, BJ)
        other = offset[None, :] + (j[:, None] - col) * (H * D)
        key = tl.load(K + other, j[:, None] <= col, 0).to(tl.float32)
        g = tl.load(G + other, j[:, None] <= col, 0)
        weighted = key * tl.exp2(gate[None, :] - g)
        qk = tl.sum(q[None, :] * weighted, axis=1) * scale
        kk = tl.sum(k_beta[None, :] * weighted, axis=1)
        tl.store(Aqk + row * BT + local % BT - col + j, qk, j <= col)
        tl.store(Akk + row * BC + j, kk * tl.where(j == col, 0.0, 1.0), j <= col)


@triton.jit(do_not_specialize=["T", "N"])
def _intra_kernel(
    Q,
    K,
    G,
    Beta,
    Aqk,
    Akk,
    Cu,
    scale,
    T,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
):
    # Keep neighbouring head tiles of a token adjacent in the launch grid.
    token = tl.program_id(1)
    heads = tl.program_id(0) * BH + tl.arange(0, BH)
    local = intra_position(token, Cu, T, N)
    write_intra_rows(Q, K, G, Beta, Aqk, Akk, scale, token, heads, local, H, D, BT, BC)


def chunk_kda_fwd_intra_token_parallel(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    sub_chunk_size: int = 16,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write the causal diagonal sub-blocks into the caller's output buffers."""
    logger.debug("GEMS_MTHREADS CHUNK_KDA_FWD_INTRA_TOKEN_PARALLEL")
    args = (q, k, gk, beta, Aqk, Akk)
    bt, bc = chunk_size, sub_chunk_size
    if not can_use_intra_tiles(*args, scale, cu_seqlens, bt, bc, use_graph):
        return _generic(*args, scale, cu_seqlens, bt, bc, use_graph)

    batch, t, heads, width = q.shape
    tokens = batch * t
    # On a small grid use more independent programs and reduce four
    # columns at once. Long sequences instead amortize lookup over heads.
    short = cu_seqlens is None and tokens * heads <= 8192
    if not short and (heads % 8 or tokens > 65535):
        return _generic(*args, scale, cu_seqlens, bt, bc, use_graph)

    with torch_device_fn.device(q.device):
        if short:
            _short_intra_kernel[(tokens, heads)](
                *args,
                float(scale),
                t,
                heads,
                width,
                bt,
                bc,
                BJ=4,
                num_warps=2,
                num_stages=1,
            )
        else:
            n = 0 if cu_seqlens is None else cu_seqlens.numel() - 1
            _intra_kernel[(heads // 8, tokens)](
                *args,
                cu_seqlens,
                float(scale),
                t,
                n,
                heads,
                width,
                bt,
                bc,
                BH=8,
                num_warps=4,
                num_stages=1,
            )
    return Aqk, Akk
