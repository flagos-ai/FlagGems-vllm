"""Fused single-launch megaMHC kernels for the MetaX (MACA) backend.

Each launch fuses residual update, projection, Sinkhorn mixing,
pre-aggregation, and weighted RMSNorm. ``_mhc_dot`` assigns the full projection
to one program per token block. ``_mhc_coop`` and ``_mhc_split`` divide the
projection across programs and use cooperative and last-arrival finishing,
respectively. ``_pack_mhc_weights`` stages weights in TLE shared memory before
the fused operator is called.
"""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu as tle_gpu

HIDDEN = 4096
STREAMS = 4
PROJ = 24
PADDED_PROJ = 32


@triton.jit
def _pack_mhc_weights(Fn, W, K: tl.constexpr, BK: tl.constexpr):
    """Transpose ``fn`` [24, K] fp32 into the MMA operand ``W`` [K, 32] bf16.

    The 32 x BK source tile is staged in TLE shared memory with a coalesced
    global read, transposed in registers and written back as 32 contiguous
    bf16 lanes per k, which is the layout the projection's ``tl.dot`` consumes.
    """
    pid = tl.program_id(0)
    k0 = pid * BK
    kb = tl.arange(0, BK)
    n32 = tl.arange(0, 32)
    tile = tle_gpu.alloc((32, BK), tl.float32, nv_mma_shared_layout=False)
    i2 = tl.broadcast_to(n32[:, None], (32, BK))
    j2 = tl.broadcast_to(kb[None, :], (32, BK))
    src = tl.load(Fn + tl.minimum(n32, 23)[:, None] * K + (k0 + kb)[None, :])
    src = tl.where((n32 < 24)[:, None], src, 0.0)
    tl.store(tle_gpu.local_ptr(tile, (i2, j2)), src)
    tl.debug_barrier()
    staged = tl.load(tle_gpu.local_ptr(tile, (i2, j2)))
    tl.store(
        W + (k0 + kb)[:, None] * 32 + n32[None, :], tl.trans(staged).to(tl.bfloat16)
    )


@triton.jit
def _sinkhorn(cmb, EPS: tl.constexpr, ROUNDS: tl.constexpr):
    """Softmax over the last axis then ROUNDS Birkhoff row/column scalings."""
    e = tl.exp(cmb - tl.max(cmb, 2)[:, :, None])
    cmb = e / tl.sum(e, 2)[:, :, None] + EPS
    cmb = cmb / (tl.sum(cmb, 1)[:, None, :] + EPS)
    for _ in tl.static_range(ROUNDS - 1):
        cmb = cmb / (tl.sum(cmb, 2)[:, :, None] + EPS)
        cmb = cmb / (tl.sum(cmb, 1)[:, None, :] + EPS)
    return cmb


@triton.jit
def _finish(
    Updated,
    Y,
    Norm,
    Mix,
    Scale,
    Base,
    NewPost,
    NewComb,
    rows,
    safe,
    acc,
    sum_sq,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    NS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    BKT: tl.constexpr,
    TMASK: tl.constexpr,
    DOTAIL: tl.constexpr = True,
):
    """Shared tail: logits -> pre/post/Sinkhorn, then the collapse and RMSNorm.

    Called by the single-split kernel directly and by the split-K kernel from the
    one CTA that wins the per-row-block arrival counter.
    """
    n32 = tl.arange(0, 32)
    nkt = tl.arange(0, BKT)
    nchunk: tl.constexpr = H // BKT
    yrow = rows[:, None] * H
    # Reads are clamped to the last real row so a short final block touches one
    # row's bytes instead of `BM` garbage rows; stores stay on `rows` (padded
    # allocation, masked when the block is partial).
    uprow_r = safe[:, None] * K
    yrow_r = safe[:, None] * H
    n32b = n32[None, :]
    act = rows[:, None] < T

    rms = tl.rsqrt(sum_sq / K + RMS_EPS)
    s0 = tl.load(Scale + 0)
    s1 = tl.load(Scale + 1)
    s2 = tl.load(Scale + 2)
    sc = tl.where(n32 < 4, s0, tl.where(n32 < 8, s1, s2))
    base = tl.load(Base + tl.minimum(n32, 23), mask=n32 < 24, other=0.0)
    mix = acc * rms[:, None] * sc[None, :] + base[None, :]
    tl.store(Mix + rows[:, None] * 32 + n32b, mix)
    tl.debug_barrier()

    mrow = Mix + rows[:, None] * 32
    pre = tl.sigmoid(tl.load(mrow + tl.arange(0, 4)[None, :])) + PRE_EPS
    post = tl.sigmoid(tl.load(mrow + 4 + tl.arange(0, 4)[None, :])) * POST_SCALE
    tl.store(NewPost + rows[:, None] * 4 + tl.arange(0, 4)[None, :], post)
    comb = tl.reshape(tl.load(mrow + 8 + tl.arange(0, 16)[None, :]), (BM, 4, 4))
    comb = _sinkhorn(comb, SINK_EPS, ROUNDS)
    tl.store(
        NewComb + rows[:, None] * 16 + tl.arange(0, 16)[None, :],
        tl.reshape(comb, (BM, 16)),
    )
    q0 = tl.sum(pre * (tl.arange(0, 4) == 0).to(tl.float32)[None, :], 1)
    q1 = tl.sum(pre * (tl.arange(0, 4) == 1).to(tl.float32)[None, :], 1)
    q2 = tl.sum(pre * (tl.arange(0, 4) == 2).to(tl.float32)[None, :], 1)
    q3 = tl.sum(pre * (tl.arange(0, 4) == 3).to(tl.float32)[None, :], 1)

    if not DOTAIL:
        return
    tl.debug_barrier()
    ss2 = tl.zeros((BM, BKT), tl.float32)
    for c in tl.range(0, nchunk, num_stages=2):
        h2 = (c * BKT + nkt)[None, :]
        f0 = tl.load(Updated + uprow_r + h2).to(tl.float32)
        f1 = tl.load(Updated + uprow_r + H + h2).to(tl.float32)
        f2 = tl.load(Updated + uprow_r + 2 * H + h2).to(tl.float32)
        f3 = tl.load(Updated + uprow_r + 3 * H + h2).to(tl.float32)
        nin = (
            f0 * q0[:, None] + f1 * q1[:, None] + f2 * q2[:, None] + f3 * q3[:, None]
        ).to(tl.bfloat16)
        if TMASK:
            tl.store(Y + yrow + h2, nin, mask=act)
        else:
            tl.store(Y + yrow + h2, nin)
        nf = nin.to(tl.float32)
        ss2 += nf * nf

    tl.debug_barrier()
    rstd = tl.rsqrt(tl.sum(ss2, 1) / H + NORM_EPS)
    for c in tl.range(0, nchunk, num_stages=2):
        h = c * BKT + nkt
        h2 = h[None, :]
        w = tl.load(Norm + h).to(tl.float32)
        if TMASK:
            nb = tl.load(Y + yrow_r + h2, mask=act, other=0.0).to(tl.float32)
            tl.store(
                Y + yrow + h2,
                (nb * rstd[:, None] * w[None, :]).to(tl.bfloat16),
                mask=act,
            )
        else:
            nb = tl.load(Y + yrow_r + h2).to(tl.float32)
            tl.store(Y + yrow + h2, (nb * rstd[:, None] * w[None, :]).to(tl.bfloat16))


@triton.jit
def _mhc_dot(
    X,
    Residual,
    Post,
    Comb,
    W,
    Scale,
    Base,
    Norm,
    Updated,
    NewPost,
    NewComb,
    Y,
    Mix,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BKT: tl.constexpr,
    TMASK: tl.constexpr,
    W_BF16: tl.constexpr,
    NS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    DOTAIL: tl.constexpr = True,
    DOSYNC: tl.constexpr = True,
):
    """One 16/32-row block per program over the full K (no split)."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    safe = tl.minimum(rows, T - 1)
    xrow = safe[:, None] * H
    rrow = safe[:, None] * K
    uprow = rows[:, None] * K
    n32 = tl.arange(0, 32)
    nk = tl.arange(0, BK)
    nchunk: tl.constexpr = H // BK

    pp = Post + safe * 4
    p0 = tl.load(pp + 0)
    p1 = tl.load(pp + 1)
    p2 = tl.load(pp + 2)
    p3 = tl.load(pp + 3)
    cp = Comb + safe * 16
    c00 = tl.load(cp + 0)
    c01 = tl.load(cp + 1)
    c02 = tl.load(cp + 2)
    c03 = tl.load(cp + 3)
    c10 = tl.load(cp + 4)
    c11 = tl.load(cp + 5)
    c12 = tl.load(cp + 6)
    c13 = tl.load(cp + 7)
    c20 = tl.load(cp + 8)
    c21 = tl.load(cp + 9)
    c22 = tl.load(cp + 10)
    c23 = tl.load(cp + 11)
    c30 = tl.load(cp + 12)
    c31 = tl.load(cp + 13)
    c32 = tl.load(cp + 14)
    c33 = tl.load(cp + 15)

    ss = tl.zeros((BM, BK), tl.float32)
    for c in tl.range(0, nchunk, num_stages=NS):
        h2 = (c * BK + nk)[None, :]
        xf = tl.load(X + xrow + h2).to(tl.float32)
        r0 = tl.load(Residual + rrow + h2).to(tl.float32)
        r1 = tl.load(Residual + rrow + H + h2).to(tl.float32)
        r2 = tl.load(Residual + rrow + 2 * H + h2).to(tl.float32)
        r3 = tl.load(Residual + rrow + 3 * H + h2).to(tl.float32)
        u0 = (
            xf * p0[:, None]
            + r0 * c00[:, None]
            + r1 * c10[:, None]
            + r2 * c20[:, None]
            + r3 * c30[:, None]
        ).to(tl.bfloat16)
        u1 = (
            xf * p1[:, None]
            + r0 * c01[:, None]
            + r1 * c11[:, None]
            + r2 * c21[:, None]
            + r3 * c31[:, None]
        ).to(tl.bfloat16)
        u2 = (
            xf * p2[:, None]
            + r0 * c02[:, None]
            + r1 * c12[:, None]
            + r2 * c22[:, None]
            + r3 * c32[:, None]
        ).to(tl.bfloat16)
        u3 = (
            xf * p3[:, None]
            + r0 * c03[:, None]
            + r1 * c13[:, None]
            + r2 * c23[:, None]
            + r3 * c33[:, None]
        ).to(tl.bfloat16)
        tl.store(Updated + uprow + h2, u0)
        tl.store(Updated + uprow + H + h2, u1)
        tl.store(Updated + uprow + 2 * H + h2, u2)
        tl.store(Updated + uprow + 3 * H + h2, u3)
        f0 = u0.to(tl.float32)
        f1 = u1.to(tl.float32)
        f2 = u2.to(tl.float32)
        f3 = u3.to(tl.float32)
        ss += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3

    tl.debug_barrier()
    acc0 = tl.zeros((BM, 32), tl.float32)
    acc1 = tl.zeros((BM, 32), tl.float32)
    acc2 = tl.zeros((BM, 32), tl.float32)
    acc3 = tl.zeros((BM, 32), tl.float32)
    wcol = n32[None, :]
    wsel = (n32 < 24)[:, None]
    wn = tl.minimum(n32, 23)
    for c in tl.range(0, nchunk, num_stages=NS):
        k0 = (c * BK + nk)[:, None]
        h2 = (c * BK + nk)[None, :]
        if W_BF16:
            w0 = tl.load(W + k0 * 32 + wcol)
            w1 = tl.load(W + (H + k0) * 32 + wcol)
            w2 = tl.load(W + (2 * H + k0) * 32 + wcol)
            w3 = tl.load(W + (3 * H + k0) * 32 + wcol)
        else:
            wk = wn[:, None] * K + (c * BK + nk)[None, :]
            w0 = tl.trans(tl.where(wsel, tl.load(W + wk), 0.0).to(tl.bfloat16))
            w1 = tl.trans(tl.where(wsel, tl.load(W + wk + H), 0.0).to(tl.bfloat16))
            w2 = tl.trans(tl.where(wsel, tl.load(W + wk + 2 * H), 0.0).to(tl.bfloat16))
            w3 = tl.trans(tl.where(wsel, tl.load(W + wk + 3 * H), 0.0).to(tl.bfloat16))
        a0 = tl.load(Updated + uprow + h2)
        a1 = tl.load(Updated + uprow + H + h2)
        a2 = tl.load(Updated + uprow + 2 * H + h2)
        a3 = tl.load(Updated + uprow + 3 * H + h2)
        acc0 = tl.dot(a0, w0, acc0)
        acc1 = tl.dot(a1, w1, acc1)
        acc2 = tl.dot(a2, w2, acc2)
        acc3 = tl.dot(a3, w3, acc3)

    acc = acc0 + acc1 + acc2 + acc3
    _finish(
        Updated,
        Y,
        Norm,
        Mix,
        Scale,
        Base,
        NewPost,
        NewComb,
        rows,
        safe,
        acc,
        tl.sum(ss, 1),
        T,
        H,
        K,
        BM,
        BK,
        NS,
        RMS_EPS,
        PRE_EPS,
        SINK_EPS,
        POST_SCALE,
        ROUNDS,
        NORM_EPS,
        BKT,
        TMASK,
    )


@triton.jit
def _mhc_split(
    X,
    Residual,
    Post,
    Comb,
    W,
    Scale,
    Base,
    Norm,
    Updated,
    NewPost,
    NewComb,
    Y,
    Mix,
    PartAcc,
    PartSq,
    Ready,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    CH: tl.constexpr,
    S: tl.constexpr,
    BKT: tl.constexpr,
    TMASK: tl.constexpr,
    W_BF16: tl.constexpr,
    NS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    DOTAIL: tl.constexpr = True,
):
    """K-split form: ``S`` CTAs share one row block, ``CH = H // S`` columns each.

    Each CTA writes its slice of ``Updated`` plus its partial ``acc[BM, 32]`` and
    ``sum(upd^2)[BM]``, then bumps the per-row-block arrival counter (acq_rel).
    The last CTA reduces the partials and runs the epilogue plus the full-row
    pre-aggregation / RMSNorm; its acquire orders the producers' ``Updated``
    writes before those reads.
    """
    pid_rb = tl.program_id(0)
    pid_s = tl.program_id(1)
    rows = pid_rb * BM + tl.arange(0, BM)
    safe = tl.minimum(rows, T - 1)
    xrow = safe[:, None] * H
    rrow = safe[:, None] * K
    uprow = rows[:, None] * K
    n32 = tl.arange(0, 32)
    nk = tl.arange(0, BK)
    c0 = pid_s * CH
    nchunk: tl.constexpr = CH // BK

    pp = Post + safe * 4
    p0 = tl.load(pp + 0)
    p1 = tl.load(pp + 1)
    p2 = tl.load(pp + 2)
    p3 = tl.load(pp + 3)
    cp = Comb + safe * 16
    c00 = tl.load(cp + 0)
    c01 = tl.load(cp + 1)
    c02 = tl.load(cp + 2)
    c03 = tl.load(cp + 3)
    c10 = tl.load(cp + 4)
    c11 = tl.load(cp + 5)
    c12 = tl.load(cp + 6)
    c13 = tl.load(cp + 7)
    c20 = tl.load(cp + 8)
    c21 = tl.load(cp + 9)
    c22 = tl.load(cp + 10)
    c23 = tl.load(cp + 11)
    c30 = tl.load(cp + 12)
    c31 = tl.load(cp + 13)
    c32 = tl.load(cp + 14)
    c33 = tl.load(cp + 15)

    ss = tl.zeros((BM, BK), tl.float32)
    for c in tl.range(0, nchunk, num_stages=NS):
        h2 = (c0 + c * BK + nk)[None, :]
        xf = tl.load(X + xrow + h2).to(tl.float32)
        r0 = tl.load(Residual + rrow + h2).to(tl.float32)
        r1 = tl.load(Residual + rrow + H + h2).to(tl.float32)
        r2 = tl.load(Residual + rrow + 2 * H + h2).to(tl.float32)
        r3 = tl.load(Residual + rrow + 3 * H + h2).to(tl.float32)
        u0 = (
            xf * p0[:, None]
            + r0 * c00[:, None]
            + r1 * c10[:, None]
            + r2 * c20[:, None]
            + r3 * c30[:, None]
        ).to(tl.bfloat16)
        u1 = (
            xf * p1[:, None]
            + r0 * c01[:, None]
            + r1 * c11[:, None]
            + r2 * c21[:, None]
            + r3 * c31[:, None]
        ).to(tl.bfloat16)
        u2 = (
            xf * p2[:, None]
            + r0 * c02[:, None]
            + r1 * c12[:, None]
            + r2 * c22[:, None]
            + r3 * c32[:, None]
        ).to(tl.bfloat16)
        u3 = (
            xf * p3[:, None]
            + r0 * c03[:, None]
            + r1 * c13[:, None]
            + r2 * c23[:, None]
            + r3 * c33[:, None]
        ).to(tl.bfloat16)
        tl.store(Updated + uprow + h2, u0)
        tl.store(Updated + uprow + H + h2, u1)
        tl.store(Updated + uprow + 2 * H + h2, u2)
        tl.store(Updated + uprow + 3 * H + h2, u3)
        f0 = u0.to(tl.float32)
        f1 = u1.to(tl.float32)
        f2 = u2.to(tl.float32)
        f3 = u3.to(tl.float32)
        ss += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3

    acc0 = tl.zeros((BM, 32), tl.float32)
    acc1 = tl.zeros((BM, 32), tl.float32)
    acc2 = tl.zeros((BM, 32), tl.float32)
    acc3 = tl.zeros((BM, 32), tl.float32)
    wcol = n32[None, :]
    wsel = (n32 < 24)[:, None]
    wn = tl.minimum(n32, 23)
    for c in tl.range(0, nchunk, num_stages=NS):
        k0 = (c0 + c * BK + nk)[:, None]
        h2 = (c0 + c * BK + nk)[None, :]
        if W_BF16:
            w0 = tl.load(W + k0 * 32 + wcol)
            w1 = tl.load(W + (H + k0) * 32 + wcol)
            w2 = tl.load(W + (2 * H + k0) * 32 + wcol)
            w3 = tl.load(W + (3 * H + k0) * 32 + wcol)
        else:
            wk = wn[:, None] * K + (c0 + c * BK + nk)[None, :]
            w0 = tl.trans(tl.where(wsel, tl.load(W + wk), 0.0)).to(tl.bfloat16)
            w1 = tl.trans(tl.where(wsel, tl.load(W + wk + H), 0.0)).to(tl.bfloat16)
            w2 = tl.trans(tl.where(wsel, tl.load(W + wk + 2 * H), 0.0)).to(tl.bfloat16)
            w3 = tl.trans(tl.where(wsel, tl.load(W + wk + 3 * H), 0.0)).to(tl.bfloat16)
        a0 = tl.load(Updated + uprow + h2)
        a1 = tl.load(Updated + uprow + H + h2)
        a2 = tl.load(Updated + uprow + 2 * H + h2)
        a3 = tl.load(Updated + uprow + 3 * H + h2)
        acc0 = tl.dot(a0, w0, acc0)
        acc1 = tl.dot(a1, w1, acc1)
        acc2 = tl.dot(a2, w2, acc2)
        acc3 = tl.dot(a3, w3, acc3)
    acc = acc0 + acc1 + acc2 + acc3

    slot = pid_rb * S + pid_s
    base = slot * BM
    row32 = tl.arange(0, BM)[:, None] * 32 + n32[None, :]
    rowg = tl.arange(0, BM)
    tl.store(PartAcc + base * 32 + row32, acc)
    tl.store(PartSq + base + rowg, tl.sum(ss, 1))

    ready = tl.atomic_add(Ready + pid_rb, 1, sem="acq_rel", scope="gpu")
    if ready % S == S - 1:
        acc_t = tl.zeros((BM, 32), tl.float32)
        sq_t = tl.zeros((BM,), tl.float32)
        for i in tl.static_range(0, S):
            b = (pid_rb * S + i) * BM
            acc_t += tl.load(PartAcc + b * 32 + row32)
            sq_t += tl.load(PartSq + b + rowg)
        _finish(
            Updated,
            Y,
            Norm,
            Mix,
            Scale,
            Base,
            NewPost,
            NewComb,
            rows,
            safe,
            acc_t,
            sq_t,
            T,
            H,
            K,
            BM,
            BK,
            NS,
            RMS_EPS,
            PRE_EPS,
            SINK_EPS,
            POST_SCALE,
            ROUNDS,
            NORM_EPS,
            BKT,
            TMASK,
            DOTAIL,
        )


@triton.jit
def _mhc_coop(
    X,
    Residual,
    Post,
    Comb,
    W,
    Scale,
    Base,
    Norm,
    Updated,
    NewPost,
    NewComb,
    Y,
    Mix,
    Pre,
    Rstd,
    PartAcc,
    PartSq,
    PartG,
    Ready,
    Flag,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    TR: tl.constexpr,
    BK: tl.constexpr,
    CH: tl.constexpr,
    S: tl.constexpr,
    BKT: tl.constexpr,
    TMASK: tl.constexpr,
    W_BF16: tl.constexpr,
    NS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    DOTAIL: tl.constexpr = True,
    DOSYNC: tl.constexpr = True,
):
    """K-split with a cooperative tail.

    ``BM`` rows drive the MMA projection (``tl.dot`` needs M >= 16), but the
    epilogue, Sinkhorn and collapse only touch ``TR <= BM`` rows: a 1-token step
    would otherwise pay a 16-row Sinkhorn and a 16-row collapse for one real row.
    ``TR`` is the next power of two above the real token count of a lone row
    block, and the partial scratch is laid out with stride ``TR`` so the elected
    CTA reloads exactly those rows.

    Each CTA accumulates the 4x4 Gram of the four streams, so
    ``sum(nin^2) = pre^T G pre`` and the RMS scale is known before the collapse:
    the tail is one streaming pass, split across the block's CTAs.
    """
    pid_rb = tl.program_id(0)
    pid_s = tl.program_id(1)
    m_rows = pid_rb * BM + tl.arange(0, BM)
    m_safe = tl.minimum(m_rows, T - 1)
    rows = pid_rb * BM + tl.arange(0, TR)
    safe = tl.minimum(rows, T - 1)
    n32 = tl.arange(0, 32)
    nk = tl.arange(0, BK)
    c0 = pid_s * CH
    nchunk: tl.constexpr = CH // BK

    pp = Post + m_safe * 4
    p0 = tl.load(pp + 0)
    p1 = tl.load(pp + 1)
    p2 = tl.load(pp + 2)
    p3 = tl.load(pp + 3)
    cp = Comb + m_safe * 16
    c00 = tl.load(cp + 0)
    c01 = tl.load(cp + 1)
    c02 = tl.load(cp + 2)
    c03 = tl.load(cp + 3)
    c10 = tl.load(cp + 4)
    c11 = tl.load(cp + 5)
    c12 = tl.load(cp + 6)
    c13 = tl.load(cp + 7)
    c20 = tl.load(cp + 8)
    c21 = tl.load(cp + 9)
    c22 = tl.load(cp + 10)
    c23 = tl.load(cp + 11)
    c30 = tl.load(cp + 12)
    c31 = tl.load(cp + 13)
    c32 = tl.load(cp + 14)
    c33 = tl.load(cp + 15)

    # ---- A: post-processing over BM rows + Gram over the first TR rows ----------
    xrow = m_safe[:, None] * H
    rrow = m_safe[:, None] * K
    uprow = m_rows[:, None] * K
    g00 = tl.zeros((TR,), tl.float32)
    g11 = tl.zeros((TR,), tl.float32)
    g22 = tl.zeros((TR,), tl.float32)
    g33 = tl.zeros((TR,), tl.float32)
    g01 = tl.zeros((TR,), tl.float32)
    g02 = tl.zeros((TR,), tl.float32)
    g03 = tl.zeros((TR,), tl.float32)
    g12 = tl.zeros((TR,), tl.float32)
    g13 = tl.zeros((TR,), tl.float32)
    g23 = tl.zeros((TR,), tl.float32)
    for c in tl.range(0, nchunk, num_stages=NS):
        h2 = (c0 + c * BK + nk)[None, :]
        xf = tl.load(X + xrow + h2).to(tl.float32)
        r0 = tl.load(Residual + rrow + h2).to(tl.float32)
        r1 = tl.load(Residual + rrow + H + h2).to(tl.float32)
        r2 = tl.load(Residual + rrow + 2 * H + h2).to(tl.float32)
        r3 = tl.load(Residual + rrow + 3 * H + h2).to(tl.float32)
        u0 = (
            xf * p0[:, None]
            + r0 * c00[:, None]
            + r1 * c10[:, None]
            + r2 * c20[:, None]
            + r3 * c30[:, None]
        ).to(tl.bfloat16)
        u1 = (
            xf * p1[:, None]
            + r0 * c01[:, None]
            + r1 * c11[:, None]
            + r2 * c21[:, None]
            + r3 * c31[:, None]
        ).to(tl.bfloat16)
        u2 = (
            xf * p2[:, None]
            + r0 * c02[:, None]
            + r1 * c12[:, None]
            + r2 * c22[:, None]
            + r3 * c32[:, None]
        ).to(tl.bfloat16)
        u3 = (
            xf * p3[:, None]
            + r0 * c03[:, None]
            + r1 * c13[:, None]
            + r2 * c23[:, None]
            + r3 * c33[:, None]
        ).to(tl.bfloat16)
        tl.store(Updated + uprow + h2, u0)
        tl.store(Updated + uprow + H + h2, u1)
        tl.store(Updated + uprow + 2 * H + h2, u2)
        tl.store(Updated + uprow + 3 * H + h2, u3)
        if TR == BM:
            f0 = u0.to(tl.float32)
            f1 = u1.to(tl.float32)
            f2 = u2.to(tl.float32)
            f3 = u3.to(tl.float32)
        else:
            # a lone tiny row block: accumulate the Gram on the real rows only
            # instead of the 16-row padded projection tile
            xt = tl.load(X + safe[:, None] * H + h2).to(tl.float32)
            q0t = tl.load(Post + safe * 4 + 0)
            q1t = tl.load(Post + safe * 4 + 1)
            q2t = tl.load(Post + safe * 4 + 2)
            q3t = tl.load(Post + safe * 4 + 3)
            s0t = tl.load(Residual + safe[:, None] * K + h2).to(tl.float32)
            s1t = tl.load(Residual + safe[:, None] * K + H + h2).to(tl.float32)
            s2t = tl.load(Residual + safe[:, None] * K + 2 * H + h2).to(tl.float32)
            s3t = tl.load(Residual + safe[:, None] * K + 3 * H + h2).to(tl.float32)
            k00 = tl.load(Comb + safe * 16 + 0)
            k01 = tl.load(Comb + safe * 16 + 1)
            k02 = tl.load(Comb + safe * 16 + 2)
            k03 = tl.load(Comb + safe * 16 + 3)
            k10 = tl.load(Comb + safe * 16 + 4)
            k11 = tl.load(Comb + safe * 16 + 5)
            k12 = tl.load(Comb + safe * 16 + 6)
            k13 = tl.load(Comb + safe * 16 + 7)
            k20 = tl.load(Comb + safe * 16 + 8)
            k21 = tl.load(Comb + safe * 16 + 9)
            k22 = tl.load(Comb + safe * 16 + 10)
            k23 = tl.load(Comb + safe * 16 + 11)
            k30 = tl.load(Comb + safe * 16 + 12)
            k31 = tl.load(Comb + safe * 16 + 13)
            k32 = tl.load(Comb + safe * 16 + 14)
            k33 = tl.load(Comb + safe * 16 + 15)
            f0 = (
                (
                    xt * q0t[:, None]
                    + s0t * k00[:, None]
                    + s1t * k10[:, None]
                    + s2t * k20[:, None]
                    + s3t * k30[:, None]
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            f1 = (
                (
                    xt * q1t[:, None]
                    + s0t * k01[:, None]
                    + s1t * k11[:, None]
                    + s2t * k21[:, None]
                    + s3t * k31[:, None]
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            f2 = (
                (
                    xt * q2t[:, None]
                    + s0t * k02[:, None]
                    + s1t * k12[:, None]
                    + s2t * k22[:, None]
                    + s3t * k32[:, None]
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            f3 = (
                (
                    xt * q3t[:, None]
                    + s0t * k03[:, None]
                    + s1t * k13[:, None]
                    + s2t * k23[:, None]
                    + s3t * k33[:, None]
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
        g00 += tl.sum(f0 * f0, 1)
        g11 += tl.sum(f1 * f1, 1)
        g22 += tl.sum(f2 * f2, 1)
        g33 += tl.sum(f3 * f3, 1)
        g01 += tl.sum(f0 * f1, 1)
        g02 += tl.sum(f0 * f2, 1)
        g03 += tl.sum(f0 * f3, 1)
        g12 += tl.sum(f1 * f2, 1)
        g13 += tl.sum(f1 * f3, 1)
        g23 += tl.sum(f2 * f3, 1)

    # ---- B: projection over BM rows --------------------------------------------
    acc0 = tl.zeros((BM, 32), tl.float32)
    acc1 = tl.zeros((BM, 32), tl.float32)
    acc2 = tl.zeros((BM, 32), tl.float32)
    acc3 = tl.zeros((BM, 32), tl.float32)
    wcol = n32[None, :]
    wsel = (n32 < 24)[:, None]
    wn = tl.minimum(n32, 23)
    for c in tl.range(0, nchunk, num_stages=NS):
        k0 = (c0 + c * BK + nk)[:, None]
        h2 = (c0 + c * BK + nk)[None, :]
        if W_BF16:
            w0 = tl.load(W + k0 * 32 + wcol)
            w1 = tl.load(W + (H + k0) * 32 + wcol)
            w2 = tl.load(W + (2 * H + k0) * 32 + wcol)
            w3 = tl.load(W + (3 * H + k0) * 32 + wcol)
        else:
            wk = wn[:, None] * K + (c0 + c * BK + nk)[None, :]
            w0 = tl.trans(tl.where(wsel, tl.load(W + wk), 0.0)).to(tl.bfloat16)
            w1 = tl.trans(tl.where(wsel, tl.load(W + wk + H), 0.0)).to(tl.bfloat16)
            w2 = tl.trans(tl.where(wsel, tl.load(W + wk + 2 * H), 0.0)).to(tl.bfloat16)
            w3 = tl.trans(tl.where(wsel, tl.load(W + wk + 3 * H), 0.0)).to(tl.bfloat16)
        a0 = tl.load(Updated + uprow + h2)
        a1 = tl.load(Updated + uprow + H + h2)
        a2 = tl.load(Updated + uprow + 2 * H + h2)
        a3 = tl.load(Updated + uprow + 3 * H + h2)
        acc0 = tl.dot(a0, w0, acc0)
        acc1 = tl.dot(a1, w1, acc1)
        acc2 = tl.dot(a2, w2, acc2)
        acc3 = tl.dot(a3, w3, acc3)
    acc = acc0 + acc1 + acc2 + acc3

    # ---- publish partials for the TR rows --------------------------------------
    slot = pid_rb * S + pid_s
    base = slot * BM
    row32 = tl.arange(0, BM)[:, None] * 32 + n32[None, :]
    rowgt = tl.arange(0, TR)
    tl.store(PartAcc + base * 32 + row32, acc)
    tl.store(PartSq + base + rowgt, g00 + g11 + g22 + g33)
    tl.store(PartG + base * 10 + 0 * BM + rowgt, g00)
    tl.store(PartG + base * 10 + 1 * BM + rowgt, g11)
    tl.store(PartG + base * 10 + 2 * BM + rowgt, g22)
    tl.store(PartG + base * 10 + 3 * BM + rowgt, g33)
    tl.store(PartG + base * 10 + 4 * BM + rowgt, g01)
    tl.store(PartG + base * 10 + 5 * BM + rowgt, g02)
    tl.store(PartG + base * 10 + 6 * BM + rowgt, g03)
    tl.store(PartG + base * 10 + 7 * BM + rowgt, g12)
    tl.store(PartG + base * 10 + 8 * BM + rowgt, g13)
    tl.store(PartG + base * 10 + 9 * BM + rowgt, g23)

    # ---- arrival barrier --------------------------------------------------------
    if DOSYNC:
        ready = tl.atomic_add(Ready + pid_rb, 1, sem="acq_rel", scope="gpu")
        gen = ready // S + 1
        target = gen * S
        cur = tl.load(Ready + pid_rb, volatile=True)
        while cur < target:
            cur = tl.load(Ready + pid_rb, volatile=True)
        tl.atomic_add(Ready + pid_rb, 0, sem="acquire", scope="gpu")
    else:
        ready = tl.full((), S - 1, tl.int32)
        gen = 1
        target = S

    elected = ready % S == S - 1
    if elected:
        acc_t = tl.zeros((TR, 32), tl.float32)
        t00 = tl.zeros((TR,), tl.float32)
        t11 = tl.zeros((TR,), tl.float32)
        t22 = tl.zeros((TR,), tl.float32)
        t33 = tl.zeros((TR,), tl.float32)
        t01 = tl.zeros((TR,), tl.float32)
        t02 = tl.zeros((TR,), tl.float32)
        t03 = tl.zeros((TR,), tl.float32)
        t12 = tl.zeros((TR,), tl.float32)
        t13 = tl.zeros((TR,), tl.float32)
        t23 = tl.zeros((TR,), tl.float32)
        row32t = tl.arange(0, TR)[:, None] * 32 + n32[None, :]
        rowgt = tl.arange(0, TR)
        for i in tl.static_range(0, S):
            b = (pid_rb * S + i) * BM
            acc_t += tl.load(PartAcc + b * 32 + row32t)
            t00 += tl.load(PartG + b * 10 + 0 * BM + rowgt)
            t11 += tl.load(PartG + b * 10 + 1 * BM + rowgt)
            t22 += tl.load(PartG + b * 10 + 2 * BM + rowgt)
            t33 += tl.load(PartG + b * 10 + 3 * BM + rowgt)
            t01 += tl.load(PartG + b * 10 + 4 * BM + rowgt)
            t02 += tl.load(PartG + b * 10 + 5 * BM + rowgt)
            t03 += tl.load(PartG + b * 10 + 6 * BM + rowgt)
            t12 += tl.load(PartG + b * 10 + 7 * BM + rowgt)
            t13 += tl.load(PartG + b * 10 + 8 * BM + rowgt)
            t23 += tl.load(PartG + b * 10 + 9 * BM + rowgt)
        sum_sq = t00 + t11 + t22 + t33
        rms = tl.rsqrt(sum_sq / K + RMS_EPS)
        s0 = tl.load(Scale + 0)
        s1 = tl.load(Scale + 1)
        s2 = tl.load(Scale + 2)
        sc = tl.where(n32 < 4, s0, tl.where(n32 < 8, s1, s2))
        basev = tl.load(Base + tl.minimum(n32, 23), mask=n32 < 24, other=0.0)
        mix = acc_t * rms[:, None] * sc[None, :] + basev[None, :]
        tl.store(Mix + rows[:, None] * 32 + n32[None, :], mix)
        tl.debug_barrier()
        mrow = Mix + rows[:, None] * 32
        pre = tl.sigmoid(tl.load(mrow + tl.arange(0, 4)[None, :])) + PRE_EPS
        post = tl.sigmoid(tl.load(mrow + 4 + tl.arange(0, 4)[None, :])) * POST_SCALE
        tl.store(NewPost + rows[:, None] * 4 + tl.arange(0, 4)[None, :], post)
        comb = tl.reshape(tl.load(mrow + 8 + tl.arange(0, 16)[None, :]), (TR, 4, 4))
        comb = _sinkhorn(comb, SINK_EPS, ROUNDS)
        tl.store(
            NewComb + rows[:, None] * 16 + tl.arange(0, 16)[None, :],
            tl.reshape(comb, (TR, 16)),
        )
        tl.store(Pre + rows[:, None] * 4 + tl.arange(0, 4)[None, :], pre)
        q0 = tl.sum(pre * (tl.arange(0, 4) == 0).to(tl.float32)[None, :], 1)
        q1 = tl.sum(pre * (tl.arange(0, 4) == 1).to(tl.float32)[None, :], 1)
        q2 = tl.sum(pre * (tl.arange(0, 4) == 2).to(tl.float32)[None, :], 1)
        q3 = tl.sum(pre * (tl.arange(0, 4) == 3).to(tl.float32)[None, :], 1)
        nin_ss = (
            q0 * q0 * t00
            + q1 * q1 * t11
            + q2 * q2 * t22
            + q3 * q3 * t33
            + 2.0
            * (
                q0 * q1 * t01
                + q0 * q2 * t02
                + q0 * q3 * t03
                + q1 * q2 * t12
                + q1 * q3 * t13
                + q2 * q3 * t23
            )
        )
        tl.store(Rstd + rows, tl.rsqrt(nin_ss / H + NORM_EPS))
        tl.atomic_xchg(Flag + pid_rb, gen, sem="release", scope="gpu")
    elif DOSYNC:
        cur2 = tl.load(Flag + pid_rb, volatile=True)
        while cur2 < gen:
            cur2 = tl.load(Flag + pid_rb, volatile=True)
        tl.atomic_add(Flag + pid_rb, 0, sem="acquire", scope="gpu")

    prow = rows[:, None] * 4
    q0 = tl.load(Pre + prow + 0)
    q1 = tl.load(Pre + prow + 1)
    q2 = tl.load(Pre + prow + 2)
    q3 = tl.load(Pre + prow + 3)
    rstd = tl.load(Rstd + rows)

    # ---- cooperative single-pass tail over TR rows and this CTA's columns ------
    if not DOTAIL:
        return
    nkt = tl.arange(0, BKT)
    act = rows[:, None] < T
    uprow_r = safe[:, None] * K
    yrow = rows[:, None] * H
    for c in tl.range(0, CH // BKT, num_stages=2):
        h = c0 + c * BKT + nkt
        h2 = h[None, :]
        f0 = tl.load(Updated + uprow_r + h2).to(tl.float32)
        f1 = tl.load(Updated + uprow_r + H + h2).to(tl.float32)
        f2 = tl.load(Updated + uprow_r + 2 * H + h2).to(tl.float32)
        f3 = tl.load(Updated + uprow_r + 3 * H + h2).to(tl.float32)
        nin = (f0 * q0 + f1 * q1 + f2 * q2 + f3 * q3).to(tl.bfloat16).to(tl.float32)
        w = tl.load(Norm + h).to(tl.float32)
        out = (nin * rstd[:, None] * w[None, :]).to(tl.bfloat16)
        if TMASK:
            tl.store(Y + yrow + h2, out, mask=act)
        else:
            tl.store(Y + yrow + h2, out)
