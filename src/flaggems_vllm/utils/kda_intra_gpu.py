# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared gated BF16 score tiles and guarded triangular solves for GPU backends."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.index import prepare_chunk_indices
from flaggems_vllm.ops.FLA.solve_tril import solve_tril
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.kda_intra import portable_kda_intra, validate_kda_intra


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
    FUSE_INVERSE: tl.constexpr,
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
    lower = tl.where(valid & (rr[:, None] > cc[None, :]), a * b[:, None], 0.0)
    if FUSE_INVERSE:
        # One program owns the complete chunk, including any padded tail.
        tl.static_assert(M == C)
        lower = tl.where(vr[:, None], lower, 0.0)
        # L**C = 0. FP32 squarings give the finite series
        # (I-L)(I+L**2)...(I+L**(C/2)) in real arithmetic. For larger
        # row norms avoid growth of intermediate powers by substitution.
        norm = tl.max(tl.sum(tl.abs(lower), 1), 0)
        if norm <= 4.0:
            x = (rr[:, None] == cc[None, :]).to(tl.float32) - lower
            power = lower
            for i in tl.static_range(4 if C == 32 else 5):
                power = tl.dot(power, power, input_precision="ieee")
                x += tl.dot(x, power, input_precision="ieee")
            lower = x
        else:
            x = (rr[:, None] == cc[None, :]).to(tl.float32)
            for j in range(C - 1):
                pivot = tl.sum(tl.where(rr[:, None] == j, x, 0.0), 0)
                coef = tl.sum(tl.where(cc[None, :] == j, lower, 0.0), 1)
                x = x - coef[:, None] * pivot[None, :]
            lower = x
    tl.store(A + out, lower, vr[:, None])
    tl.store(
        Aq + out,
        tl.where(valid & (rr[:, None] >= cc[None, :]), aq * scale, 0.0),
        vr[:, None],
    )


def _launch_score(
    q,
    k,
    g,
    beta,
    scale,
    cu=None,
    ci=None,
    chunk=64,
    m=16,
    bk=64,
    warps=4,
    fuse_inverse=False,
):
    B, T, H, D = q.shape
    HV = g.shape[2]
    a = torch.empty(
        (B, T, HV, chunk),
        device=q.device,
        dtype=q.dtype if fuse_inverse else torch.float32,
    )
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
        fuse_inverse,
        num_warps=warps,
        num_stages=1,
    )
    return a, aq


def gpu_kda_intra(q, k, gk, beta, scale, cu, chunk, ci, config, *, fuse_single=False):
    hv = validate_kda_intra(q, k, gk, beta, scale, cu, ci, chunk)
    b, t, _, dk = q.shape
    scale = dk**-0.5 if scale is None else float(scale)
    single = fuse_single and dk == 64 and t == 64 and b * hv == 1 and cu is None
    with torch_device_fn.device(q.device):
        if not (
            q.dtype == torch.bfloat16
            and gk.dtype == beta.dtype == torch.float32
            and dk in (60, 64, 128, 256)
            and chunk in (32, 64)
            and t > 0
            and (chunk == 32 or single or b * t * hv > 64)
            and b * hv <= 65535
            and max(gk.numel(), b * t * hv * chunk) < 2**31
        ):
            return portable_kda_intra(q, k, gk, beta, scale, cu, chunk, ci)
        if cu is not None and ci is None:
            ci = prepare_chunk_indices(cu, chunk)
        bk, warps = config(dk, chunk, b * t * hv)
        fused = chunk == 32 or single
        a, aq = _launch_score(
            q,
            k,
            gk,
            beta,
            scale,
            cu,
            ci,
            chunk,
            chunk if fused else 32,
            bk,
            warps,
            fuse_inverse=fused,
        )
        if fused:
            return aq, a
        # Shorter FP32 dependency chain for high-norm, positive K inputs.
        return aq, solve_tril(a, cu_seqlens=cu, output_dtype=q.dtype)
