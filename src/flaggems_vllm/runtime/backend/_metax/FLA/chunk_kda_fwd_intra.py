# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MetaX C550 pre-WY KDA scores and triangular inverse."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.chunk_kda_fwd_intra import (
    _chunk_kda_fwd_intra_reference,
    _validate_intra,
)
from flaggems_vllm.ops.FLA.index import prepare_chunk_indices
from flaggems_vllm.ops.FLA.solve_tril import solve_tril

logger = logging.getLogger(__name__)


@triton.jit
def _score(
    Q,
    Kp,
    G,
    Beta,
    A,
    Aq,
    CU,
    CI,
    scale,
    T: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    M: tl.constexpr,
    BK: tl.constexpr,
    PACKED: tl.constexpr,
):
    chunk, tile, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    h = bh % HV
    qh = h // (HV // H)
    if PACKED:
        seq = tl.load(CI + 2 * chunk)
        sub = tl.load(CI + 2 * chunk + 1)
        start = tl.load(CU + seq) + sub * C
        end = tl.load(CU + seq + 1)
    else:
        start = (bh // HV) * T + chunk * C
        end = (bh // HV + 1) * T
    rr = tile * M + tl.arange(0, M)
    cc = tl.arange(0, C)
    rows = start + rr
    cols = start + cc
    first = start + tile * M
    if first >= end:
        return
    vr = (rows < end) & (rr < C)
    vc = (cols < end) & (cc < (tile + 1) * M)
    a = tl.zeros((M, C), tl.float32)
    aq = tl.zeros((M, C), tl.float32)
    for bk in range(tl.cdiv(D, BK)):
        d = bk * BK + tl.arange(0, BK)
        ro = (rows[:, None] * H + qh) * D + d[None, :]
        co = (cols[:, None] * H + qh) * D + d[None, :]
        gro = (rows[:, None] * HV + h) * D + d[None, :]
        gco = (cols[:, None] * HV + h) * D + d[None, :]
        rm = vr[:, None] & (d[None, :] < D)
        cm = vc[:, None] & (d[None, :] < D)
        q = tl.load(Q + ro, rm, 0).to(tl.float32)
        k = tl.load(Kp + ro, rm, 0).to(tl.float32)
        g = tl.load(G + gro, rm, 0).to(tl.float32)
        kc = tl.load(Kp + co, cm, 0).to(tl.float32)
        gc = tl.load(G + gco, cm, 0).to(tl.float32)
        anchor = tl.load(G + (first * HV + h) * D + d, d < D, 0).to(tl.float32)
        x = tl.where(rm, g - anchor[None, :], 0.0)
        y = tl.where(cm, anchor[None, :] - gc, 0.0)
        # Fall back to direct pairwise evaluation for extreme gate spans.
        safe = (tl.max(tl.max(tl.abs(x), 1), 0) <= 60.0) & (
            tl.max(tl.max(tl.abs(y), 1), 0) <= 60.0
        )
        if safe:
            left = tl.exp2(x)
            right = (kc * tl.exp2(y)).to(tl.bfloat16)
            a += tl.dot((k * left).to(tl.bfloat16), tl.trans(right))
            aq += tl.dot((q * left).to(tl.bfloat16), tl.trans(right))
        else:
            for j in range(C):
                peer = start + j
                m = (peer < end) & (d < D) & (j < (tile + 1) * M)
                ko = tl.load(Kp + (peer * H + qh) * D + d, m, 0).to(tl.float32)
                go = tl.load(G + (peer * HV + h) * D + d, m, 0).to(tl.float32)
                causal = vr & (rr >= j) & (peer < end)
                delta = tl.where(
                    causal[:, None] & (d[None, :] < D), g - go[None, :], 0.0
                )
                w = ko[None, :] * tl.exp2(delta)
                ak = tl.sum(k * w, 1)
                qk = tl.sum(q * w, 1)
                a += tl.where(cc[None, :] == j, tl.where(causal, ak, 0.0)[:, None], 0.0)
                aq += tl.where(
                    cc[None, :] == j, tl.where(causal, qk, 0.0)[:, None], 0.0
                )
    b = tl.load(Beta + rows * HV + h, vr, 0).to(tl.float32)
    out = (rows[:, None] * HV + h) * C + cc[None, :]
    valid = cols[None, :] < end
    tl.store(
        A + out,
        tl.where(valid & (rr[:, None] > cc[None, :]), a * b[:, None], 0.0),
        vr[:, None],
    )
    tl.store(
        Aq + out,
        tl.where(valid & (rr[:, None] >= cc[None, :]), aq * scale, 0.0),
        vr[:, None],
    )


def _launch_score(
    q, k, g, beta, scale, cu=None, ci=None, chunk=64, m=16, bk=64, warps=4
):
    B, T, H, D = q.shape
    HV = g.shape[2]
    a = torch.empty((B, T, HV, chunk), device=q.device, dtype=torch.float32)
    aq = torch.empty_like(a, dtype=q.dtype)
    count = triton.cdiv(T, chunk) if cu is None else len(ci)
    _score[(count, chunk // m, B * HV)](
        q,
        k,
        g,
        beta,
        a,
        aq,
        cu,
        ci,
        scale,
        T,
        H,
        HV,
        D,
        chunk,
        m,
        bk,
        cu is not None,
        num_warps=warps,
        num_stages=1,
    )
    return a, aq


@triton.jit
def _inverse(
    A,
    OUT,
    CU,
    CI,
    T: tl.constexpr,
    H: tl.constexpr,
    C: tl.constexpr,
    PACKED: tl.constexpr,
):
    chunk, bh = tl.program_id(0), tl.program_id(1)
    h = bh % H
    if PACKED:
        seq = tl.load(CI + 2 * chunk)
        sub = tl.load(CI + 2 * chunk + 1)
        start = tl.load(CU + seq) + sub * C
        end = tl.load(CU + seq + 1)
    else:
        start = (bh // H) * T + chunk * C
        end = (bh // H + 1) * T
    r = tl.arange(0, C)
    rows = start + r
    addr = (rows[:, None] * H + h) * C + r[None, :]
    mask = (
        (rows[:, None] < end) & ((start + r[None, :]) < end) & (r[:, None] > r[None, :])
    )
    lower = tl.load(A + addr, mask, 0).to(tl.float32)
    identity = (r[:, None] == r[None, :]).to(tl.float32)
    # A norm bound keeps the half-precision power products well conditioned.
    # General inputs use a full-precision right-looking triangular solve.
    bounded = tl.max(tl.sum(tl.abs(lower), 1), 0) <= 0.9
    if bounded:
        inv = identity - lower
        power = lower
        for i in tl.static_range(1, 5 if C == 32 else 6 if C == 64 else 4):
            power = tl.dot(power.to(tl.float16), power.to(tl.float16))
            inv = inv + tl.dot(inv.to(tl.float16), power.to(tl.float16))
    else:
        inv = identity
        for j in range(C - 1):
            pivot = tl.sum(tl.where(r[:, None] == j, inv, 0.0), 0)
            coef = tl.sum(tl.where(r[None, :] == j, lower, 0.0), 1)
            inv = inv - coef[:, None] * pivot[None, :]
    inv = tl.where((r[:, None] >= r[None, :]) & ((start + r[None, :]) < end), inv, 0.0)
    tl.store(OUT + addr, inv.to(OUT.dtype.element_ty), rows[:, None] < end)


def _launch_inverse(a, cu=None, ci=None, warps=4, dtype=torch.bfloat16):
    B, T, H, C = a.shape
    out = torch.empty(a.shape, device=a.device, dtype=dtype)
    count = triton.cdiv(T, C) if cu is None else len(ci)
    _inverse[(count, B * H)](
        a, out, cu, ci, T, H, C, cu is not None, num_warps=warps, num_stages=1
    )
    return out


@triton.jit
def _leaf32(lower, bounded):
    r = tl.arange(0, 32)
    identity = (r[:, None] == r[None, :]).to(tl.float32)
    if bounded:
        x = identity - lower
        power = lower
        for i in tl.static_range(1, 5):
            power = tl.dot(power.to(tl.float16), power.to(tl.float16))
            x = x + tl.dot(x.to(tl.float16), power.to(tl.float16))
    else:
        x = identity
        for j in range(31):
            pivot = tl.sum(tl.where(r[:, None] == j, x, 0.0), 0)
            coef = tl.sum(tl.where(r[None, :] == j, lower, 0.0), 1)
            x = x - coef[:, None] * pivot[None, :]
    return tl.where(r[:, None] >= r[None, :], x, 0.0)


@triton.jit
def _inverse_block(
    A, OUT, CU, CI, T: tl.constexpr, H: tl.constexpr, PACKED: tl.constexpr
):
    chunk, bh = tl.program_id(0), tl.program_id(1)
    h = bh % H
    if PACKED:
        seq = tl.load(CI + 2 * chunk)
        sub = tl.load(CI + 2 * chunk + 1)
        start = tl.load(CU + seq) + sub * 64
        end = tl.load(CU + seq + 1)
    else:
        start = (bh // H) * T + chunk * 64
        end = (bh // H + 1) * T
    r = tl.arange(0, 32)
    rows0 = start + r
    rows1 = start + 32 + r
    off0 = (rows0[:, None] * H + h) * 64 + r[None, :]
    off1 = (rows1[:, None] * H + h) * 64 + r[None, :]
    m0 = rows0 < end
    m1 = rows1 < end
    causal = r[:, None] > r[None, :]
    l0 = tl.load(A + off0, m0[:, None] & m0[None, :] & causal, 0).to(tl.float32)
    l1 = tl.load(A + off1 + 32, m1[:, None] & m1[None, :] & causal, 0).to(tl.float32)
    l10 = tl.load(A + off1, m1[:, None] & m0[None, :], 0).to(tl.float32)
    bound0 = tl.max(tl.sum(tl.abs(l0), 1), 0) <= 0.9
    bound1 = tl.max(tl.sum(tl.abs(l1) + tl.abs(l10), 1), 0) <= 0.9
    bounded = bound0 & bound1
    d0 = _leaf32(l0, bounded)
    d1 = _leaf32(l1, bounded)
    if bounded:
        mid = tl.dot(d1.to(tl.float16), l10.to(tl.float16))
        cross = -tl.dot(mid.to(tl.float16), d0.to(tl.float16))
    else:
        mid = tl.dot(d1, l10, input_precision="ieee")
        cross = -tl.dot(mid, d0, input_precision="ieee")
    tl.store(
        OUT + off0, tl.where(m0[None, :], d0, 0.0).to(OUT.dtype.element_ty), m0[:, None]
    )
    tl.store(OUT + off0 + 32, 0.0, m0[:, None])
    tl.store(
        OUT + off1,
        tl.where(m0[None, :], cross, 0.0).to(OUT.dtype.element_ty),
        m1[:, None],
    )
    tl.store(
        OUT + off1 + 32,
        tl.where(m1[None, :], d1, 0.0).to(OUT.dtype.element_ty),
        m1[:, None],
    )


def _launch_inverse_block(a, cu=None, ci=None, warps=4, dtype=torch.bfloat16):
    B, T, H, C = a.shape
    assert C == 64
    out = torch.empty_like(a, dtype=dtype)
    count = triton.cdiv(T, C) if cu is None else len(ci)
    _inverse_block[(count, B * H)](
        a, out, cu, ci, T, H, cu is not None, num_warps=warps, num_stages=1
    )
    return out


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
    """MetaX fast path for the shared pre-WY API (both outputs in q.dtype)."""
    logger.debug("GEMS_METAX CHUNK_KDA_FWD_INTRA")
    hv = _validate_intra(q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size)
    b, t, _, dk = q.shape
    scale = dk**-0.5 if scale is None else float(scale)
    with torch.cuda.device(q.device):
        supported = (
            q.dtype == torch.bfloat16
            and gk.dtype == beta.dtype == torch.float32
            and dk in (60, 64, 128, 256)
            and chunk_size in (32, 64)
            and t > 0
            and b * hv <= 65535
            and max(gk.numel(), b * t * hv * chunk_size) < 2**31
        )
        if not supported:
            return _chunk_kda_fwd_intra_reference(
                q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
            )
        # A single 64-row head does not amortize the serial FP32 inverse
        # branch on C550. The portable pipeline has lower worst-case latency.
        if chunk_size == 64 and b * t * hv <= 64:
            return _chunk_kda_fwd_intra_reference(
                q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
            )
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)

        small_packed = (
            chunk_size == 64 and cu_seqlens is not None and t * hv <= 4096 and dk == 128
        )
        # Fixed configurations measured on C550 (MACA 3.7.2/3.8.2).
        if chunk_size == 32:
            m, bk, warps = 32, 64, 8
        elif cu_seqlens is not None and t <= 1024 and dk == 128 and not small_packed:
            m, bk, warps = 32, 64, 8
        else:
            m, bk, warps = 32, 128 if dk == 128 else 64, 4
        logger.debug("GEMS_METAX KDA INTRA")
        a, aq = _launch_score(
            q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size, m, bk, warps
        )
        if small_packed:
            # For small packed workloads the existing 16-row solve has a
            # shorter high-row-norm critical path than the 32-row leaf solve.
            inv = solve_tril(a, cu_seqlens=cu_seqlens, output_dtype=q.dtype)
        elif chunk_size == 64:
            inv = _launch_inverse_block(a, cu_seqlens, chunk_indices, 2, q.dtype)
        else:
            inv = _launch_inverse(a, cu_seqlens, chunk_indices, 2, q.dtype)
        return aq, inv
