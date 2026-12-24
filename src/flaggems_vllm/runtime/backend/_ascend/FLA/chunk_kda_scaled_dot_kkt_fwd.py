# SPDX-License-Identifier: Apache-2.0
"""Causal FP32 KKT and QKT on Ascend.

For each chunk and head, pack K * 2**delta, Q * 2**delta and K * 2**-delta
in contiguous planes. Both products use the same transposed third plane.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.chunk_kda_scaled_dot_kkt_fwd import (
    _kda_kkt_zero,
    _validate_inputs,
)
from flaggems_vllm.ops.FLA.chunk_kda_scaled_dot_kkt_fwd import (
    chunk_kda_scaled_dot_kkt_fwd as _generic,
)
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts

logger = logging.getLogger(__name__)


@triton.jit
def _kkt_chunk(CU, CI, T, NSEQ, group, H: tl.constexpr, INDEXED: tl.constexpr):
    chunk = group // H
    head = group - chunk * H
    if INDEXED:
        seq = tl.load(CI + chunk * 2)
        part = tl.load(CI + chunk * 2 + 1)
        valid = (seq >= 0) & (seq < NSEQ) & (part >= 0)
        bos = tl.load(CU + seq.to(tl.int32), valid, 0).to(tl.int32)
        eos = tl.load(CU + seq.to(tl.int32) + 1, valid, 0).to(tl.int32)
        start = tl.where(
            valid & (part < tl.cdiv(eos - bos, 64)), bos + part.to(tl.int32) * 64, eos
        )
    else:
        nt = tl.cdiv(T, 64)
        batch = chunk // nt
        start = batch * T + (chunk - batch * nt) * 64
        eos = batch * T + T
    return start, eos, head


@triton.jit(do_not_specialize=["T", "NSEQ"])
def _kkt_pack(
    Q,
    Key,
    G,
    CU,
    CI,
    P,
    Direct,
    T,
    NSEQ,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    INDEXED: tl.constexpr,
):
    pid = tl.program_id(0)
    group = pid // 2
    row = (pid % 2) * 32
    start, end, h = _kkt_chunk(CU, CI, T, NSEQ, group, H, INDEXED)
    rr = row + tl.arange(0, 32)
    rows = start + rr
    d = tl.arange(0, BK)
    idx = (rows * H + h)[:, None] * K + d[None, :]
    mask = (rows[:, None] < end) & (d[None, :] < K)
    # A per-feature origin cancels common offsets before exponentiation.
    anchor = tl.load(G + (start * H + h) * K + d, (start < end) & (d < K), 0.0)
    g = tl.load(G + idx, mask, 0.0)
    delta = tl.where(rows[:, None] < end, g - anchor[None, :], 0.0)
    # A single outlier selects direct differences for the entire chunk.
    # Cumulative log2 gates decay by at most one bit per token, so a 64-row
    # chunk spans at most 63 bits.  Keep both factors normal in FP32
    # ([2**-80, 2**80]) rather than sending every realistic fused-gate chunk
    # to the serial per-column fallback.
    bad = tl.max(tl.abs(delta)) > 80.0
    tl.store(Direct + pid, bad.to(tl.int32))
    if bad:
        return
    q = tl.load(Q + idx, mask, 0.0).to(tl.float32)
    k = tl.load(Key + idx, mask, 0.0).to(tl.float32)
    p = P + group * 3 * 64 * BK + rr[:, None] * BK + d[None, :]
    left = tl.exp2(delta)
    tl.store(p, k * left)
    tl.store(p + 64 * BK, q * left)
    tl.store(p + 128 * BK, k * tl.exp2(-delta))


@triton.jit(do_not_specialize=["T", "NSEQ"])
def _kkt_cube(
    Q,
    Key,
    G,
    Beta,
    A,
    Aqk,
    CU,
    CI,
    P,
    Direct,
    scale,
    T,
    NSEQ,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    INDEXED: tl.constexpr,
):
    group = tl.program_id(0)
    start, end, h = _kkt_chunk(CU, CI, T, NSEQ, group, H, INDEXED)
    if start >= end:
        return
    rr = tl.arange(0, 64)
    rows = start + rr
    d = tl.arange(0, BK)
    flag = tl.load(Direct + group * 2) | tl.load(Direct + group * 2 + 1)
    col_split = tl.program_id(1)
    # Only the fast cube path needs the extra column programs.  On the direct
    # fallback the 64-column serial loop dominates, so split its columns across
    # four programs (the shape that matters most is the fused-gate T=512
    # benchmark, where unbounded softplus gates make every chunk take it).
    if flag == 0 and col_split != 0:
        return
    beta = tl.load(Beta + rows * H + h, rows < end, 0.0)
    # Preserve the causal differences when a factored exponential could
    # overflow or underflow, even if the final value is representable.
    if flag != 0:
        idx = (rows * H + h)[:, None] * K + d[None, :]
        mask = (rows[:, None] < end) & (d[None, :] < K)
        q = tl.load(Q + idx, mask, 0.0).to(tl.float32)
        k = tl.load(Key + idx, mask, 0.0).to(tl.float32)
        g = tl.load(G + idx, mask, 0.0)
        ncols = tl.minimum(64, end - start)
        for dc in tl.static_range(16):
            c = col_split * 16 + dc
            if c < ncols:
                off = ((start + c) * H + h) * K + d
                kv = tl.load(Key + off, d < K, 0.0).to(tl.float32)
                gv = tl.load(G + off, d < K, 0.0)
                w = kv[None, :] * tl.exp2(g - gv[None, :])
                ka = tl.sum(k * w, 1) * beta
                qa = tl.sum(q * w, 1) * scale
                dst = (rows * H + h) * 64 + c
                tl.store(A + dst, tl.where(rr > c, ka, 0.0), rows < end)
                tl.store(Aqk + dst, tl.where(rr >= c, qa, 0.0), rows < end)
        return
    p = P + group * 3 * 64 * BK
    inc = rr[:, None] * BK + d[None, :]
    k1 = tl.load(p + inc)
    q1 = tl.load(p + 64 * BK + inc)
    right = tl.load(p + 128 * BK + inc)
    ka = tl.dot(k1, tl.trans(right), input_precision="ieee")
    qa = tl.dot(q1, tl.trans(right), input_precision="ieee")
    out = (rows * H + h)[:, None] * 64 + rr[None, :]
    tl.store(
        A + out,
        tl.where(rr[:, None] > rr[None, :], ka * beta[:, None], 0.0),
        rows[:, None] < end,
    )
    tl.store(
        Aqk + out,
        tl.where(rr[:, None] >= rr[None, :], qa * scale, 0.0),
        rows[:, None] < end,
    )


def _can_use_cube(q, gk, beta, cu_seqlens, chunk_indices, chunk_size, output_dtype):
    _, t, h, dk = q.shape
    if not (
        q.device.type == "npu"
        and t > 0
        and chunk_size == 64
        and 64 <= dk <= 128
        and q.dtype in (torch.float16, torch.bfloat16)
        and gk.dtype == beta.dtype == output_dtype == torch.float32
        and (
            cu_seqlens is None
            or (chunk_indices is not None and cu_seqlens.numel() < 2**31)
        )
        # The tile uses int32 offsets, including masked lanes in the tail.
        and q.numel() + 64 * h * dk + 128 < 2**31
    ):
        return False
    try:
        get_device_core_counts(q.device)
    except RuntimeError:
        return False
    return True


def chunk_kda_scaled_dot_kkt_fwd(
    q,
    k,
    gk=None,
    beta=None,
    scale=None,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=64,
    output_dtype=torch.float32,
):
    logger.debug("GEMS_ASCEND CHUNK_KDA_SCALED_DOT_KKT_FWD")
    nseq = _validate_inputs(
        q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size, output_dtype
    )
    if not _can_use_cube(
        q, gk, beta, cu_seqlens, chunk_indices, chunk_size, output_dtype
    ):
        return _generic(
            q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size, output_dtype
        )

    b, t, h, dk = q.shape
    scale = dk**-0.5 if scale is None else float(scale)
    indexed = chunk_indices is not None
    bk = triton.next_power_of_2(dk)
    chunks = chunk_indices.shape[0] if indexed else b * triton.cdiv(t, chunk_size)
    groups = chunks * h
    # Limit scratch space for three padded FP32 planes and two flags per group.
    if groups * (3 * chunk_size * bk + 2) * 4 > 256 * 1024**2:
        return _generic(
            q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size, output_dtype
        )
    a = torch.empty((b, t, h, chunk_size), device=q.device, dtype=output_dtype)
    aqk = torch.empty_like(a)
    # Zero omitted chunks and the upper triangle on the direct path.
    _kda_kkt_zero[(triton.cdiv(a.numel(), 4096),)](a, aqk, a.numel(), 4096)
    if not groups:
        return a, aqk
    packed = torch.empty((groups, 3, 64, bk), device=q.device, dtype=torch.float32)
    flags = torch.empty((groups, 2), device=q.device, dtype=torch.int32)
    _kkt_pack[(groups * 2,)](
        q,
        k,
        gk,
        cu_seqlens,
        chunk_indices,
        packed,
        flags,
        t,
        nseq,
        h,
        dk,
        bk,
        indexed,
        num_warps=4,
        num_stages=1,
    )
    _kkt_cube[(groups, 4)](
        q,
        k,
        gk,
        beta,
        a,
        aqk,
        cu_seqlens,
        chunk_indices,
        packed,
        flags,
        scale,
        t,
        nseq,
        h,
        dk,
        bk,
        indexed,
        num_warps=4,
        num_stages=1,
    )
    return a, aqk
