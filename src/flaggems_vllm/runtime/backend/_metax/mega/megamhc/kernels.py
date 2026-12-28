"""Fused single-launch megaMHC kernels for the MetaX (MACA) backend.

Each launch fuses residual update, projection, Sinkhorn mixing,
pre-aggregation, and weighted RMSNorm. ``_mhc_dot`` assigns the full projection
to one program per token block. ``_mhc_coop`` and ``_mhc_split`` divide the
projection across programs and use cooperative and last-arrival finishing,
respectively. ``_pack_mhc_weights`` transposes and pads the projection weights
before the fused operator is called.
"""

import triton
import triton.language as tl

HIDDEN = 4096
STREAMS = 4
PROJ = 24
PADDED_PROJ = 32

_PATH_SINGLE = tl.constexpr(0)
_PATH_COOPERATIVE = tl.constexpr(1)
_PATH_LAST_ARRIVAL = tl.constexpr(2)
_PROJ = tl.constexpr(PROJ)


@triton.jit
def _pack_mhc_weights(
    Fn, W, K: tl.constexpr, BK: tl.constexpr, N: tl.constexpr, PADDED_N: tl.constexpr
):
    """Transpose FP32 weights to the BF16 MMA layout and zero padded lanes."""
    columns = tl.program_id(0) * BK + tl.arange(0, BK)
    rows = tl.arange(0, PADDED_N)
    weights = tl.load(
        Fn + rows[:, None] * K + columns[None, :],
        mask=rows[:, None] < N,
        other=0.0,
    )
    packed = tl.trans(weights.to(tl.bfloat16))
    tl.store(W + columns[:, None] * PADDED_N + rows[None, :], packed)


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
def _load_mhc_coefficients(Post, Comb, rows):
    """Load coefficient columns as vectors without unsupported tensor slicing."""
    row4 = rows * 4
    row16 = rows * 16
    return (
        tl.load(Post + row4 + 0),
        tl.load(Post + row4 + 1),
        tl.load(Post + row4 + 2),
        tl.load(Post + row4 + 3),
        tl.load(Comb + row16 + 0),
        tl.load(Comb + row16 + 1),
        tl.load(Comb + row16 + 2),
        tl.load(Comb + row16 + 3),
        tl.load(Comb + row16 + 4),
        tl.load(Comb + row16 + 5),
        tl.load(Comb + row16 + 6),
        tl.load(Comb + row16 + 7),
        tl.load(Comb + row16 + 8),
        tl.load(Comb + row16 + 9),
        tl.load(Comb + row16 + 10),
        tl.load(Comb + row16 + 11),
        tl.load(Comb + row16 + 12),
        tl.load(Comb + row16 + 13),
        tl.load(Comb + row16 + 14),
        tl.load(Comb + row16 + 15),
    )


@triton.jit
def _update_mhc_streams(
    X,
    Residual,
    Updated,
    rows,
    safe,
    h_idx,
    coeffs,
    H: tl.constexpr,
    K: tl.constexpr,
):
    """Apply the four residual updates, keeping the BF16 update boundary."""
    xrow = safe[:, None] * H
    rrow = safe[:, None] * K
    h2 = h_idx[None, :]
    (
        p0,
        p1,
        p2,
        p3,
        c00,
        c01,
        c02,
        c03,
        c10,
        c11,
        c12,
        c13,
        c20,
        c21,
        c22,
        c23,
        c30,
        c31,
        c32,
        c33,
    ) = coeffs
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
    uprow = rows[:, None] * K
    tl.store(Updated + uprow + h2, u0)
    tl.store(Updated + uprow + H + h2, u1)
    tl.store(Updated + uprow + 2 * H + h2, u2)
    tl.store(Updated + uprow + 3 * H + h2, u3)
    f0 = u0.to(tl.float32)
    f1 = u1.to(tl.float32)
    f2 = u2.to(tl.float32)
    f3 = u3.to(tl.float32)
    return f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3


@triton.jit
def _load_mhc_projection_weights(
    W,
    h_idx,
    n32,
    H: tl.constexpr,
    K: tl.constexpr,
    W_BF16: tl.constexpr,
):
    """Load the four projection tiles from packed or source weights."""
    if W_BF16:
        kcol = h_idx[:, None]
        wcol = n32[None, :]
        w0 = tl.load(W + kcol * 32 + wcol)
        w1 = tl.load(W + (H + kcol) * 32 + wcol)
        w2 = tl.load(W + (2 * H + kcol) * 32 + wcol)
        w3 = tl.load(W + (3 * H + kcol) * 32 + wcol)
    else:
        wsel = (n32 < _PROJ)[:, None]
        wn = tl.minimum(n32, _PROJ - 1)
        wk = wn[:, None] * K + h_idx[None, :]
        w0 = tl.trans(tl.where(wsel, tl.load(W + wk), 0.0).to(tl.bfloat16))
        w1 = tl.trans(tl.where(wsel, tl.load(W + wk + H), 0.0).to(tl.bfloat16))
        w2 = tl.trans(tl.where(wsel, tl.load(W + wk + 2 * H), 0.0).to(tl.bfloat16))
        w3 = tl.trans(tl.where(wsel, tl.load(W + wk + 3 * H), 0.0).to(tl.bfloat16))
    return w0, w1, w2, w3


@triton.jit
def _project(
    X,
    Residual,
    Post,
    Comb,
    W,
    Updated,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    CH: tl.constexpr,
    W_BF16: tl.constexpr,
    NS: tl.constexpr,
    PATH: tl.constexpr,
):
    """Update a hidden slice, then project its four rounded BF16 streams."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    # Outputs are padded to BM. Only reads of the original inputs need clamping.
    safe = tl.minimum(rows, T - 1)
    coeffs = _load_mhc_coefficients(Post, Comb, safe)
    if PATH == _PATH_SINGLE:
        cols = tl.arange(0, BK)
    else:
        cols = tl.program_id(1) * CH + tl.arange(0, BK)
    sum_sq = tl.zeros((BM, BK), tl.float32)
    for c in tl.range(0, CH // BK, num_stages=NS):
        sum_sq += _update_mhc_streams(
            X, Residual, Updated, rows, safe, cols + c * BK, coeffs, H, K
        )
    sq = tl.sum(sum_sq, 1)

    # The MMA reads Updated with a different distribution across warps.
    tl.debug_barrier()
    # Separate passes keep the residual tiles out of the MMA live range on MACA.
    n32 = tl.arange(0, 32)
    acc0 = tl.zeros((BM, 32), tl.float32)
    acc1 = tl.zeros((BM, 32), tl.float32)
    acc2 = tl.zeros((BM, 32), tl.float32)
    acc3 = tl.zeros((BM, 32), tl.float32)
    # Unroll the four BK=64 MMA tiles. Extending this to wide BK=128
    # operands would spill registers on the C550.
    UNROLL: tl.constexpr = 4 if BK == 64 and CH == 256 else 1
    for group in tl.range(0, CH // (BK * UNROLL), num_stages=NS):
        for tile in tl.static_range(UNROLL):
            h = cols + (group * UNROLL + tile) * BK
            w0, w1, w2, w3 = _load_mhc_projection_weights(W, h, n32, H, K, W_BF16)
            ptr = Updated + rows[:, None] * K + h[None, :]
            a0 = tl.load(ptr)
            a1 = tl.load(ptr + H)
            a2 = tl.load(ptr + 2 * H)
            a3 = tl.load(ptr + 3 * H)
            acc0 = tl.dot(a0, w0, acc0)
            acc1 = tl.dot(a1, w1, acc1)
            acc2 = tl.dot(a2, w2, acc2)
            acc3 = tl.dot(a3, w3, acc3)
    return acc0 + acc1 + acc2 + acc3, sq


@triton.jit
def _publish_projection(
    PartAcc, PartSq, Ready, acc, sq, BM: tl.constexpr, S: tl.constexpr
):
    block = tl.program_id(0)
    base = (block * S + tl.program_id(1)) * BM
    row = tl.arange(0, BM)
    tile = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(PartAcc + base * 32 + tile, acc)
    tl.store(PartSq + base + row, sq)
    # The scalar arrival must follow stores from every warp in this CTA.
    tl.debug_barrier()
    return tl.atomic_add(
        Ready + block, tl.full((), 1, tl.int64), sem="acq_rel", scope="gpu"
    )


@triton.jit
def _reduce_projection(
    PartAcc, PartSq, BM: tl.constexpr, M: tl.constexpr, S: tl.constexpr
):
    block = tl.program_id(0)
    row = tl.arange(0, M)
    col = tl.arange(0, 32)
    if M <= 2:
        offsets = (block * S + tl.arange(0, S)) * BM
        indices = offsets[:, None] + row[None, :]
        sq = tl.sum(tl.load(PartSq + indices), 0)
        acc = tl.sum(
            tl.load(PartAcc + indices[:, :, None] * 32 + col[None, None, :]), 0
        )
    else:
        # A full [S, M, 32] reduction spills registers on larger blocks.
        acc = tl.zeros((M, 32), tl.float32)
        sq = tl.zeros((M,), tl.float32)
        tile = row[:, None] * 32 + col[None, :]
        for i in tl.static_range(0, S):
            b = (block * S + i) * BM
            acc += tl.load(PartAcc + b * 32 + tile)
            sq += tl.load(PartSq + b + row)
    return acc, sq


@triton.jit
def _store_comb(
    Mix, NewComb, rows, M: tl.constexpr, SINK_EPS: tl.constexpr, ROUNDS: tl.constexpr
):
    mrow = Mix + rows[:, None] * 32
    comb = tl.reshape(tl.load(mrow + 8 + tl.arange(0, 16)[None, :]), (M, 4, 4))
    comb = _sinkhorn(comb, SINK_EPS, ROUNDS)
    tl.store(
        NewComb + rows[:, None] * 16 + tl.arange(0, 16)[None, :],
        tl.reshape(comb, (M, 16)),
    )


@triton.jit
def _mhc_generate_mix(
    Mix,
    Scale,
    Base,
    NewPost,
    NewComb,
    Pre,
    rows,
    acc,
    sum_sq,
    n32,
    M: tl.constexpr,
    K: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    PATH: tl.constexpr,
):
    """Generate projection mixes and the post/pre/comb outputs for each path."""
    rms = tl.rsqrt(sum_sq / K + RMS_EPS)
    s0 = tl.load(Scale + 0)
    s1 = tl.load(Scale + 1)
    s2 = tl.load(Scale + 2)
    sc = tl.where(n32 < 4, s0, tl.where(n32 < 8, s1, s2))
    base = tl.load(Base + tl.minimum(n32, _PROJ - 1), mask=n32 < _PROJ, other=0.0)
    mix = acc * rms[:, None] * sc[None, :] + base[None, :]
    tl.store(Mix + rows[:, None] * 32 + n32[None, :], mix)
    tl.debug_barrier()

    mrow = Mix + rows[:, None] * 32
    idx4 = tl.arange(0, 4)
    pre = tl.sigmoid(tl.load(mrow + idx4[None, :])) + PRE_EPS
    post = tl.sigmoid(tl.load(mrow + 4 + idx4[None, :])) * POST_SCALE
    tl.store(NewPost + rows[:, None] * 4 + idx4[None, :], post)
    if PATH == _PATH_COOPERATIVE:
        tl.store(Pre + rows[:, None] * 4 + idx4[None, :], pre)
    else:
        _store_comb(Mix, NewComb, rows, M, SINK_EPS, ROUNDS)
    return pre


@triton.jit
def _aggregate(Updated, uprow, h2, q0, q1, q2, q3, H: tl.constexpr):
    """Round the pre-aggregation before computing either RMSNorm operand."""
    f0 = tl.load(Updated + uprow + h2).to(tl.float32)
    f1 = tl.load(Updated + uprow + H + h2).to(tl.float32)
    f2 = tl.load(Updated + uprow + 2 * H + h2).to(tl.float32)
    f3 = tl.load(Updated + uprow + 3 * H + h2).to(tl.float32)
    return (
        f0 * q0[:, None] + f1 * q1[:, None] + f2 * q2[:, None] + f3 * q3[:, None]
    ).to(tl.bfloat16)


@triton.jit
def _aggregate_tiles(
    Updated,
    Y,
    rows,
    start,
    q0,
    q1,
    q2,
    q3,
    H: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    CH: tl.constexpr,
    BKT: tl.constexpr,
):
    """Stage rounded tiles in Y so the norm pass needs only one BF16 read."""
    uprow = rows[:, None] * K
    yrow = rows[:, None] * H
    ss = tl.zeros((M, BKT), tl.float32)
    for c in tl.range(0, CH // BKT, num_stages=2):
        h = start + c * BKT + tl.arange(0, BKT)
        nb = _aggregate(Updated, uprow, h[None, :], q0, q1, q2, q3, H)
        tl.store(Y + yrow + h[None, :], nb)
        nf = nb.to(tl.float32)
        ss += nf * nf
    return tl.sum(ss, 1)


@triton.jit
def _normalize_tiles(
    Y, Norm, rows, start, rstd, H: tl.constexpr, CH: tl.constexpr, BKT: tl.constexpr
):
    yrow = rows[:, None] * H
    for c in tl.range(0, CH // BKT, num_stages=2):
        h = start + c * BKT + tl.arange(0, BKT)
        w = tl.load(Norm + h).to(tl.float32)
        ptr = Y + yrow + h[None, :]
        nb = tl.load(ptr).to(tl.float32)
        tl.store(ptr, (nb * rstd[:, None] * w[None, :]).to(tl.bfloat16))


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
    acc,
    sum_sq,
    H: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BKT: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    PATH: tl.constexpr,
):
    """Single-split and last-arrival CTAs own all columns of the tail."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    pre = _mhc_generate_mix(
        Mix,
        Scale,
        Base,
        NewPost,
        NewComb,
        None,
        rows,
        acc,
        sum_sq,
        tl.arange(0, 32),
        BM,
        K,
        RMS_EPS,
        PRE_EPS,
        SINK_EPS,
        POST_SCALE,
        ROUNDS,
        PATH,
    )
    q0 = tl.sum(pre * (tl.arange(0, 4) == 0).to(tl.float32)[None, :], 1)
    q1 = tl.sum(pre * (tl.arange(0, 4) == 1).to(tl.float32)[None, :], 1)
    q2 = tl.sum(pre * (tl.arange(0, 4) == 2).to(tl.float32)[None, :], 1)
    q3 = tl.sum(pre * (tl.arange(0, 4) == 3).to(tl.float32)[None, :], 1)
    tl.debug_barrier()
    total = _aggregate_tiles(Updated, Y, rows, 0, q0, q1, q2, q3, H, K, BM, H, BKT)
    tl.debug_barrier()
    rstd = tl.rsqrt(total / H + NORM_EPS)
    _normalize_tiles(Y, Norm, rows, 0, rstd, H, H, BKT)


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
    W_BF16: tl.constexpr,
    NS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    """One row block owns the full projection and its shared fused tail."""
    acc, sum_sq = _project(
        X,
        Residual,
        Post,
        Comb,
        W,
        Updated,
        T,
        H,
        K,
        BM,
        BK,
        H,
        W_BF16,
        NS,
        _PATH_SINGLE,
    )
    _finish(
        Updated,
        Y,
        Norm,
        Mix,
        Scale,
        Base,
        NewPost,
        NewComb,
        acc,
        sum_sq,
        H,
        K,
        BM,
        BKT,
        RMS_EPS,
        PRE_EPS,
        SINK_EPS,
        POST_SCALE,
        ROUNDS,
        NORM_EPS,
        _PATH_SINGLE,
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
    W_BF16: tl.constexpr,
    NS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    """K split with a last-arrival CTA reducing the projection partials."""
    acc, sum_sq = _project(
        X,
        Residual,
        Post,
        Comb,
        W,
        Updated,
        T,
        H,
        K,
        BM,
        BK,
        CH,
        W_BF16,
        NS,
        _PATH_LAST_ARRIVAL,
    )
    ticket = _publish_projection(PartAcc, PartSq, Ready, acc, sum_sq, BM, S)
    if ticket % S != S - 1:
        return
    acc, sum_sq = _reduce_projection(PartAcc, PartSq, BM, BM, S)
    _finish(
        Updated,
        Y,
        Norm,
        Mix,
        Scale,
        Base,
        NewPost,
        NewComb,
        acc,
        sum_sq,
        H,
        K,
        BM,
        BKT,
        RMS_EPS,
        PRE_EPS,
        SINK_EPS,
        POST_SCALE,
        ROUNDS,
        NORM_EPS,
        _PATH_LAST_ARRIVAL,
    )


@triton.jit
def _wait(ptr, target):
    # Poll cheaply, then acquire the writes published by the releasing CTA.
    flag = tl.load(ptr, volatile=True)
    while flag < target:
        flag = tl.load(ptr, volatile=True)
    tl.atomic_add(ptr, tl.full((), 0, tl.int64), sem="acquire", scope="gpu")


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
    W_BF16: tl.constexpr,
    NS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    """Cooperative K split with a BF16-faithful RMSNorm tail.

    Each row block advances Ready by S tickets twice per launch. The last
    arrival publishes the pre weights (odd phase), then the inverse RMS (even
    phase). The stream-local workspace keeps both INT64 counters across replays.
    """
    acc, sum_sq = _project(
        X,
        Residual,
        Post,
        Comb,
        W,
        Updated,
        T,
        H,
        K,
        BM,
        BK,
        CH,
        W_BF16,
        NS,
        _PATH_COOPERATIVE,
    )
    ticket = _publish_projection(PartAcc, PartSq, Ready, acc, sum_sq, BM, S)
    pid_rb = tl.program_id(0)
    pid_s = tl.program_id(1)
    base = (pid_rb * S + pid_s) * BM
    norm_row = tl.arange(0, TR)
    rows = pid_rb * BM + norm_row
    phase = ticket // S + 1
    if ticket % S == S - 1:
        acc_t, sq_t = _reduce_projection(PartAcc, PartSq, BM, TR, S)
        n32 = tl.arange(0, 32)
        _mhc_generate_mix(
            Mix,
            Scale,
            Base,
            NewPost,
            NewComb,
            Pre,
            rows,
            acc_t,
            sq_t,
            n32,
            TR,
            K,
            RMS_EPS,
            PRE_EPS,
            SINK_EPS,
            POST_SCALE,
            ROUNDS,
            _PATH_COOPERATIVE,
        )
        tl.debug_barrier()
        tl.atomic_xchg(Flag + pid_rb, phase, sem="release", scope="gpu")
    else:
        _wait(Flag + pid_rb, phase)

    pre_row = Pre + rows * 4
    q0 = tl.load(pre_row)
    q1 = tl.load(pre_row + 1)
    q2 = tl.load(pre_row + 2)
    q3 = tl.load(pre_row + 3)
    nkt = tl.arange(0, BKT)
    uprow = rows[:, None] * K
    yrow = rows[:, None] * H
    if CH == BKT:
        h = pid_s * CH + nkt
        nin = _aggregate(Updated, uprow, h[None, :], q0, q1, q2, q3, H).to(tl.float32)
        partial = tl.sum(nin * nin, 1)
    else:
        partial = _aggregate_tiles(
            Updated, Y, rows, pid_s * CH, q0, q1, q2, q3, H, K, TR, CH, BKT
        )
    # The first rendezvous has consumed PartSq, so it can hold the norm partials.
    tl.store(PartSq + base + norm_row, partial)
    tl.debug_barrier()
    norm_ticket = tl.atomic_add(
        Ready + pid_rb, tl.full((), 1, tl.int64), sem="acq_rel", scope="gpu"
    )
    # The first arrival computes Sinkhorn while the other CTAs finish the norm.
    if norm_ticket % S == 0:
        _store_comb(Mix, NewComb, rows, TR, SINK_EPS, ROUNDS)
    if norm_ticket % S == S - 1:
        total = tl.zeros((TR,), tl.float32)
        for i in tl.static_range(0, S):
            total += tl.load(PartSq + (pid_rb * S + i) * BM + norm_row)
        tl.store(Rstd + rows, tl.rsqrt(total / H + NORM_EPS))
        tl.debug_barrier()
        tl.atomic_xchg(Flag + pid_rb, phase + 1, sem="release", scope="gpu")
    else:
        _wait(Flag + pid_rb, phase + 1)
    rstd = tl.load(Rstd + rows, volatile=True)
    if CH == BKT:
        h = pid_s * CH + nkt
        w = tl.load(Norm + h).to(tl.float32)
        tl.store(
            Y + yrow + h[None, :], (nin * rstd[:, None] * w[None, :]).to(tl.bfloat16)
        )
    else:
        _normalize_tiles(Y, Norm, rows, pid_s * CH, rstd, H, CH, BKT)
