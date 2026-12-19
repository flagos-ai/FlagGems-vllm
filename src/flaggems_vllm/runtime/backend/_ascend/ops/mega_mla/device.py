# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import triton
import triton.experimental.tle as tle
import triton.language as tl

from . import ws

pipe = tle.dsa.ascend.PIPE


QI_BATCH = tl.constexpr(0)
QI_START = tl.constexpr(1)
QI_SPAN = tl.constexpr(2)
QI_USED = tl.constexpr(3)
QI_OFFSET = tl.constexpr(4)
QI_ACTIVE = tl.constexpr(5)
QUERY_MODE_FLAT = tl.constexpr(0)
QUERY_MODE_LENGTHS = tl.constexpr(1)
QUERY_MODE_REUSE = tl.constexpr(2)
INT32_MAX = tl.constexpr(2147483647)


@triton.jit
def _query_span(tok, CU_Q, T: tl.constexpr, B: tl.constexpr, PB: tl.constexpr):
    """Batch owning a token and that batch's [start, end) token range (packed sequences)."""
    b = tl.arange(0, PB)
    ends = tl.load(CU_Q + 1 + b, b < B, INT32_MAX)
    batch = tl.minimum(tl.sum((tok >= ends).to(tl.int32), 0), B - 1)
    start = tl.maximum(tl.minimum(tl.load(CU_Q + batch, batch > 0, 0), T), 0)
    end = tl.maximum(start, tl.minimum(tl.load(CU_Q + batch + 1), T))
    return batch, start, end


# fmt: off
@triton.jit
def _query_batch_active(
    tok, CU_Q, USED_Q, QUERY_INFO, T: tl.constexpr, B: tl.constexpr, PB: tl.constexpr, MODE: tl.constexpr
    # fmt: on
):
    """Batch owning a token, and whether the token is a live query of that batch."""
    if MODE == QUERY_MODE_REUSE:
        batch = tl.load(QUERY_INFO + tok * 8 + QI_BATCH)
        active = tl.load(QUERY_INFO + tok * 8 + QI_ACTIVE)
    else:
        if MODE == QUERY_MODE_LENGTHS:
            batch, start, end = _query_span(tok, CU_Q, T, B, PB)
            used = tl.minimum(tl.maximum(tl.load(USED_Q + batch), 0), end - start)
        else:
            S: tl.constexpr = T // B
            batch = tok // S
            start = batch * S
            used = S
        active = ((tok >= start) & (tok < start + used)).to(tl.int32)
    return batch, active


# fmt: off
@triton.jit
def _build_query_info(
    CU_Q, USED_Q, QUERY_INFO, T: tl.constexpr, B: tl.constexpr, PB: tl.constexpr, MODE: tl.constexpr
    # fmt: on
):
    """query_info[t] = (batch, start, span, used, offset, active, 0, 0) for every token."""
    tok = tl.program_id(0)
    batch, active = _query_batch_active(tok, CU_Q, USED_Q, QUERY_INFO, T, B, PB, MODE)
    if MODE == QUERY_MODE_LENGTHS:
        _, start, end = _query_span(tok, CU_Q, T, B, PB)
        span = end - start
        used = tl.minimum(tl.maximum(tl.load(USED_Q + batch), 0), span)
    else:
        S: tl.constexpr = T // B
        start, span, used = batch * S, S, S
    row = QUERY_INFO + tok * 8
    tl.store(row + QI_BATCH, batch)
    tl.store(row + QI_START, start)
    tl.store(row + QI_SPAN, span)
    tl.store(row + QI_USED, used)
    tl.store(row + QI_OFFSET, tok - start)
    tl.store(row + QI_ACTIVE, active)
    tl.store(row + 6, 0)
    tl.store(row + 7, 0)


@triton.jit
def _gemm_block(
    A,
    W,
    C,
    nb,
    M: tl.constexpr,
    K: tl.constexpr,
    C_STRIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    offs_m = tl.arange(0, BM)
    offs_n = nb * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    a_ptrs = A + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    b_ptrs = W + offs_n[:, None].to(tl.int64) * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, m_mask[:, None], 0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK
    tl.store(
        C + offs_m[:, None].to(tl.int64) * C_STRIDE + offs_n[None, :],
        acc.to(tl.bfloat16),
        m_mask[:, None],
    )


@triton.jit
def _gemm_tiles(
    A,
    W,
    C,
    pid,
    N: tl.constexpr,
    K: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    CORES: tl.constexpr,
    MT: tl.constexpr,
    T: tl.constexpr,
    GBM: tl.constexpr,
    M0: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    NCOL: tl.constexpr = N // BN
    for i in range(pid, NCOL * MT, CORES):
        nb = i % NCOL
        mt = i // NCOL
        row0 = max(0, min(mt * GBM, T - GBM))
        _gemm_block(
            A + row0.to(tl.int64) * K,
            W,
            C + row0.to(tl.int64) * ROW_STRIDE,
            nb,
            M0,
            K,
            ROW_STRIDE,
            GBM,
            BN,
            BK,
        )


@triton.jit
def _rms_norm_row(
    A, G, Y, row, W: tl.constexpr, BW: tl.constexpr, ROW_STRIDE: tl.constexpr
):
    col = tl.arange(0, BW)
    mask = col < W
    x = tl.load(A + row.to(tl.int64) * ROW_STRIDE + col, mask, 0.0).to(tl.float32)
    var = tl.sum(x * x, 0) / W
    g = tl.load(G + col, mask, 0.0)
    y = x * ws._rsqrt(var + ws.RMS_EPS) * g
    tl.store(Y + row.to(tl.int64) * W + col, y.to(tl.bfloat16), mask)


@triton.jit
def _kv_norm_rope_encode_row(
    PROJ_KV,
    GFK,
    COS,
    SIN,
    KV_ROT,
    SLOTS,
    CU_Q,
    USED_Q,
    QUERY_INFO,
    KCACHE,
    t,
    row,
    ROW_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    PB: tl.constexpr,
    MODE: tl.constexpr,
):
    lane = tl.arange(0, 32)
    gh = tl.arange(0, 16)
    ghm = gh < 14
    pair = tl.arange(0, 2)[:, None] * 16 + tl.arange(0, 16)[None, :]
    c64 = tl.arange(0, 64)
    src = PROJ_KV + row.to(tl.int64) * ROW_STRIDE
    xh = tl.load(src + gh[:, None] * 32 + lane[None, :], ghm[:, None], 0.0).to(
        tl.float32
    )
    xe, xo = tl.split(tl.reshape(tl.load(src + 448 + c64), (2, 16, 2)))
    xe = xe.to(tl.float32)
    xo = xo.to(tl.float32)
    var = (tl.sum(xh * xh) + tl.sum(xe * xe) + tl.sum(xo * xo)) / ws.HEAD_DIM
    inv = ws._rsqrt(var + ws.RMS_EPS)
    yh = (
        (xh * inv * tl.load(GFK + gh[:, None] * 32 + lane[None, :], ghm[:, None], 0.0))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    ge, go = tl.split(tl.reshape(tl.load(GFK + 448 + c64), (2, 16, 2)))
    ye = (xe * inv * ge).to(tl.bfloat16).to(tl.float32)
    yo = (xo * inv * go).to(tl.bfloat16).to(tl.float32)
    re, ro = ws._rope_pairs(
        ye,
        yo,
        tl.load(COS + t.to(tl.int64) * 32 + pair),
        tl.load(SIN + t.to(tl.int64) * 32 + pair),
    )
    yr = tl.interleave(re, ro).to(tl.bfloat16).to(tl.float32)
    dst = KV_ROT + row.to(tl.int64) * ws.HEAD_DIM
    tl.store(dst + gh[:, None] * 32 + lane[None, :], yh.to(tl.bfloat16), ghm[:, None])
    tl.store(
        dst + 448 + tl.arange(0, 2)[:, None] * 32 + lane[None, :], yr.to(tl.bfloat16)
    )
    slot = tl.load(SLOTS + t)
    _, active = _query_batch_active(t, CU_Q, USED_Q, QUERY_INFO, T, B, PB, MODE)
    if (slot >= PAGE_SIZE) & (slot < PAGE_ROWS) & (active != 0):

        base = (slot.to(tl.int64) // PAGE_SIZE) * PAGE_STRIDE + (slot % PAGE_SIZE).to(
            tl.int64
        ) * ws.HEAD_DIM
        tl.store(
            KCACHE + base + gh[:, None] * 32 + lane[None, :],
            yh.to(tl.bfloat16),
            ghm[:, None],
        )
        tl.store(
            KCACHE + base + 448 + tl.arange(0, 2)[:, None] * 32 + lane[None, :],
            yr.to(tl.bfloat16),
        )


@triton.jit
def _kv_norm_rope_encode_rows(
    PROJ_KV,
    GFK,
    COS,
    SIN,
    KV_ROT,
    SLOTS,
    CU_Q,
    USED_Q,
    QUERY_INFO,
    KCACHE,
    row0,
    R: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    PB: tl.constexpr,
    MODE: tl.constexpr,
):
    col = tl.arange(0, ws.HEAD_DIM)
    lane = tl.arange(0, 32)
    gh = tl.arange(0, 16)
    ghm = gh < 14
    last8 = tl.arange(0, 8) == 7
    gfull = tl.load(GFK + col)
    gh_g = tl.where(ghm[:, None], tl.reshape(gfull, (16, 32)).to(tl.float32), 0.0)
    ge_g, go_g = tl.split(tl.reshape(gfull, (8, 32, 2)))
    ge_g = tl.reshape(
        tl.sum(tl.where(last8[:, None], ge_g.to(tl.float32), 0.0), 0), (2, 16)
    )
    go_g = tl.reshape(
        tl.sum(tl.where(last8[:, None], go_g.to(tl.float32), 0.0), 0), (2, 16)
    )
    tok0 = row0.to(tl.int64)
    ang = tl.arange(0, R * 32)
    inang = ang < (T - row0) * 32
    c = tl.reshape(tl.load(COS + tok0 * 32 + ang, inang, 0.0), (R, 32))
    sn = tl.reshape(tl.load(SIN + tok0 * 32 + ang, inang, 0.0), (R, 32))
    for i in range(R):
        if row0 + i < T:
            x = tl.load(PROJ_KV + (tok0 + i) * ROW_STRIDE + col)
            xh = tl.where(ghm[:, None], tl.reshape(x, (16, 32)).to(tl.float32), 0.0)
            even, odd = tl.split(tl.reshape(x, (8, 32, 2)))
            xe = tl.reshape(
                tl.sum(tl.where(last8[:, None], even.to(tl.float32), 0.0), 0), (2, 16)
            )
            xo = tl.reshape(
                tl.sum(tl.where(last8[:, None], odd.to(tl.float32), 0.0), 0), (2, 16)
            )
            var = (tl.sum(xh * xh) + tl.sum(xe * xe) + tl.sum(xo * xo)) / ws.HEAD_DIM
            inv = ws._rsqrt(var + ws.RMS_EPS)
            yh = (xh * inv * gh_g).to(tl.bfloat16).to(tl.float32)
            ye = (xe * inv * ge_g).to(tl.bfloat16).to(tl.float32)
            yo = (xo * inv * go_g).to(tl.bfloat16).to(tl.float32)
            one = tl.arange(0, R)[:, None] == i
            ci = tl.sum(tl.where(one, c, 0.0), 0)
            si = tl.sum(tl.where(one, sn, 0.0), 0)
            re, ro = ws._rope_pairs(
                ye, yo, tl.reshape(ci, (2, 16)), tl.reshape(si, (2, 16))
            )
            yr = tl.interleave(re, ro).to(tl.bfloat16)
            dst = KV_ROT + (tok0 + i) * ws.HEAD_DIM
            tl.store(
                dst + gh[:, None] * 32 + lane[None, :], yh.to(tl.bfloat16), ghm[:, None]
            )
            tl.store(dst + 448 + tl.arange(0, 2)[:, None] * 32 + lane[None, :], yr)
            slot = tl.load(SLOTS + row0 + i)
            _, active = _query_batch_active(
                row0 + i, CU_Q, USED_Q, QUERY_INFO, T, B, PB, MODE
            )
            if (slot >= PAGE_SIZE) & (slot < PAGE_ROWS) & (active != 0):
                base = (slot.to(tl.int64) // PAGE_SIZE) * PAGE_STRIDE + (
                    slot % PAGE_SIZE
                ).to(tl.int64) * ws.HEAD_DIM
                tl.store(
                    KCACHE + base + gh[:, None] * 32 + lane[None, :],
                    yh.to(tl.bfloat16),
                    ghm[:, None],
                )
                tl.store(
                    KCACHE + base + 448 + tl.arange(0, 2)[:, None] * 32 + lane[None, :],
                    yr,
                )


@triton.jit
def _rope_q_rows(QFULL, COS, SIN, Q, row0, H: tl.constexpr, R: tl.constexpr):
    rows = row0 + tl.arange(0, R)
    base = rows.to(tl.int64)[:, None] * ws.HEAD_DIM
    head = tl.arange(0, ws.HEAD_DIM)
    head_mask = head < 448
    i = tl.arange(0, 32)
    even, odd = tl.split(
        tl.reshape(tl.load(QFULL + base + 448 + tl.arange(0, 64)[None, :]), (R, 32, 2))
    )
    tok = (rows // H).to(tl.int64)
    re, ro = ws._rope_pairs(
        even.to(tl.float32),
        odd.to(tl.float32),
        tl.load(COS + tok[:, None] * 32 + i[None, :]),
        tl.load(SIN + tok[:, None] * 32 + i[None, :]),
    )
    tl.store(
        Q + base + head[None, :],
        (
            tl.load(QFULL + base + head[None, :], head_mask[None, :], 0.0).to(
                tl.float32
            )
            / ws.QUERY_SQRT_DIM
        ).to(tl.bfloat16),
        head_mask[None, :],
    )
    tl.store(
        Q + base + 448 + tl.arange(0, 64)[None, :],
        (tl.interleave(re, ro) / ws.QUERY_SQRT_DIM).to(tl.bfloat16),
    )


@triton.jit
def _rope_q_rows_flat(QFULL, COS, SIN, Q, row0, H: tl.constexpr, R: tl.constexpr):
    RT: tl.constexpr = R // H
    W: tl.constexpr = ws.HEAD_DIM
    tok0 = (row0 // H).to(tl.int64)
    c = tl.reshape(tl.load(COS + tok0 * 32 + tl.arange(0, RT * 32)), (RT, 32))
    sn = tl.reshape(tl.load(SIN + tok0 * 32 + tl.arange(0, RT * 32)), (RT, 32))
    for i in tl.static_range(R // 8):
        r0 = row0 + i * 8
        x = tl.load(QFULL + r0.to(tl.int64) * W + tl.arange(0, 8 * W))
        even, odd = tl.split(tl.reshape(x, (8, 8, 32, 2)))
        ti = (8 * i) // H
        one = tl.arange(0, RT)[:, None] == ti
        ci = tl.sum(tl.where(one, c, 0.0), 0)
        si = tl.sum(tl.where(one, sn, 0.0), 0)
        last = tl.arange(0, 8)[None, :, None] == 7
        e7 = tl.sum(tl.where(last, even.to(tl.float32), 0.0), 1)
        o7 = tl.sum(tl.where(last, odd.to(tl.float32), 0.0), 1)
        re, ro = ws._rope_pairs(e7, o7, ci[None, :], si[None, :])
        tail = tl.reshape(tl.interleave(re, ro), (8, 1, 64))
        y = (
            tl.where(last, tail, tl.reshape(x, (8, 8, 64)).to(tl.float32))
            / ws.QUERY_SQRT_DIM
        ).to(tl.bfloat16)
        tl.store(Q + r0.to(tl.int64) * W + tl.arange(0, 8 * W), tl.reshape(y, (8 * W,)))


# fmt: off
@triton.jit
def _zero_rows_offset(sid, ZERO, CACHE, ROWS: tl.constexpr):
    return (tl.cast(ZERO, tl.int64) - tl.cast(CACHE, tl.int64)) // 2 + sid.to(tl.int64) * (ROWS * ws.HEAD_DIM)


@triton.jit
def _gather_rows(
    IDX, TABLE, LEN, TOPK, CACHE, zero, tok, batch, cols, c0, out_base, mask_base, cfg: tl.constexpr,
    PAGED: tl.constexpr, HAS_CACHE_LEN: tl.constexpr
):
    """Copy GR index rows (zero rows where the index is invalid) of one token into one chunk of the KV
    workspace and write the chunk's mask.  cols: the chunk's GR index columns; c0: its first workspace
    row inside the block at out_base / mask_base.  cfg = (WIDTH, PAGE, PAGES, STRIDE, TABLE_COLS,
    HAS_TOPK, TOPK_PER_TOKEN) describes the cache the indices refer to."""
    WIDTH, PAGE, PAGES, STRIDE, TABLE_COLS, HAS_TOPK, TOPK_PER_TOKEN = cfg
    rr = tl.arange(0, cols.shape[0])
    idx = tl.load(IDX + tok.to(tl.int64) * WIDTH + cols, cols < WIDTH, 0)
    valid = (cols < WIDTH) & (idx >= 0)
    if HAS_TOPK:
        valid = valid & (cols < tl.load(TOPK + (tok if TOPK_PER_TOKEN else batch)))
    limit = TABLE_COLS * PAGE if PAGED else PAGES * PAGE
    if HAS_CACHE_LEN:
        limit = tl.minimum(tl.maximum(tl.load(LEN + batch), 0), limit)
    valid = valid & (idx < limit)
    if PAGED:
        idx = tl.where(valid, idx, 0)
        page = tl.load(TABLE + batch.to(tl.int64) * TABLE_COLS + idx // PAGE)
        valid = valid & (page >= 0) & (page < PAGES)
        phys = tl.where(valid, page, 0) * PAGE + idx % PAGE
    else:
        phys = idx
    if STRIDE == PAGE * ws.HEAD_DIM:
        row = phys.to(tl.int64) * ws.HEAD_DIM
    else:
        row = (phys // PAGE).to(tl.int64) * STRIDE + (phys % PAGE) * ws.HEAD_DIM
    base = valid.to(tl.int64) * (row - zero) + zero
    dcols = tl.arange(0, ws.HEAD_DIM)
    tl.store(out_base + (c0 + rr[:, None]).to(tl.int64) * ws.HEAD_DIM + dcols[None, :],
             tl.load(CACHE + base[:, None] + dcols[None, :]))
    tl.store(mask_base + c0 + rr, tl.where(valid, 0.0, ws.MASK_VALUE))


@triton.jit
def _gather_list(
    WS_KV, WS_MASK, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, CMP_IDX, CMP_TABLE, CMP_LEN, CMP_TOPK,
    CMP_CACHE, ZERO_ROWS, CU_Q, USED_Q, QUERY_INFO, sid, T, NSUB, NUM_BLOCKS, WIN_BLOCKS, KP, BKV, GR, PAGED,
    HAS_CACHE_LEN, B, PB, MODE, WIN, CMP, BLK0, NBLK, CHUNKS, LO, HI
):
    """Gather items [LO, HI) of the token-major list (item = token x one of the NBLK blocks from BLK0 on
    x one chunk of CHUNKS), strided over the NSUB vector sub-cores; HI < 0 runs to the end of the list.
    BLK0 >= WIN_BLOCKS selects the compressed cache, otherwise the window cache."""
    span: tl.constexpr = NBLK * CHUNKS
    zero_win = _zero_rows_offset(sid, ZERO_ROWS, KCACHE, GR)
    zero_cmp = _zero_rows_offset(sid, ZERO_ROWS, CMP_CACHE, GR)
    hi: tl.constexpr = T * span if HI < 0 else HI
    for it in range(LO + (sid + NSUB - LO % NSUB) % NSUB, hi, NSUB):
        tok = it // span
        rem = it - tok * span
        blk = BLK0 + rem // CHUNKS
        c = (rem - (rem // CHUNKS) * CHUNKS) * GR
        batch, _ = _query_batch_active(tok, CU_Q, USED_Q, QUERY_INFO, T, B, PB, MODE)
        kv_base = WS_KV + (tok * KP + blk * BKV).to(tl.int64) * ws.HEAD_DIM
        mask_base = WS_MASK + tok * KP + blk * BKV
        if BLK0 >= WIN_BLOCKS:
            _gather_rows(
                CMP_IDX, CMP_TABLE, CMP_LEN, CMP_TOPK, CMP_CACHE, zero_cmp, tok, batch,
                (blk - WIN_BLOCKS) * BKV + c + tl.arange(0, GR), c, kv_base, mask_base, CMP, PAGED, HAS_CACHE_LEN,
            )
        else:
            _gather_rows(
                WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, zero_win, tok, batch,
                blk * BKV + c + tl.arange(0, GR), c, kv_base, mask_base, WIN, PAGED, HAS_CACHE_LEN,
            )


@triton.jit
def _gather_deferred(
    sid, tok, WS_KV, WS_MASK, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, CMP_IDX, CMP_TABLE, CMP_LEN,
    CMP_TOPK, CMP_CACHE, ZERO_ROWS, CU_Q, USED_Q, QUERY_INFO, T, NUM_BLOCKS, WIN_BLOCKS, KP, BKV, CHUNKS, DEF,
    GR, PAGED, HAS_CACHE_LEN, B, PB, MODE, WIN, CMP
):
    """Gather all window blocks and the last DEF chunks of the compressed blocks of one token (the first
    CHUNKS - DEF chunks came from _gather_list), alternating chunks between the two vector sub-cores."""
    batch, _ = _query_batch_active(tok, CU_Q, USED_Q, QUERY_INFO, T, B, PB, MODE)
    zero_win = _zero_rows_offset(sid, ZERO_ROWS, KCACHE, GR)
    zero_cmp = _zero_rows_offset(sid, ZERO_ROWS, CMP_CACHE, GR)
    PER: tl.constexpr = CHUNKS // 2
    HALF: tl.constexpr = DEF // 2
    for w in range(0, WIN_BLOCKS * PER):
        blk = w // PER
        c = ((w - blk * PER) * 2 + sid % 2) * GR
        _gather_rows(
            WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, zero_win, tok, batch, blk * BKV + c + tl.arange(0, GR),
            c, WS_KV + (tok * KP + blk * BKV).to(tl.int64) * ws.HEAD_DIM, WS_MASK + tok * KP + blk * BKV,
            WIN, PAGED, HAS_CACHE_LEN,
        )
    if DEF > 0:
        for e in range(0, (NUM_BLOCKS - WIN_BLOCKS) * HALF):
            b = e // HALF
            c = (CHUNKS - DEF + (e - b * HALF) * 2 + sid % 2) * GR
            blk = WIN_BLOCKS + b
            _gather_rows(
                CMP_IDX, CMP_TABLE, CMP_LEN, CMP_TOPK, CMP_CACHE, zero_cmp, tok, batch,
                b * BKV + c + tl.arange(0, GR), c, WS_KV + (tok * KP + blk * BKV).to(tl.int64) * ws.HEAD_DIM,
                WS_MASK + tok * KP + blk * BKV, CMP, PAGED, HAS_CACHE_LEN,
            )
# fmt: on


@triton.jit
def _softmax_update(s, sm, ss):
    m_new = tl.maximum(sm, tl.max(s, 1))
    base = tl.where(m_new == ws.NEG_INF, 0.0, m_new)
    alpha = tl.where(sm == ws.NEG_INF, 0.0, tl.exp(sm - base))
    p = tl.exp(s - base[:, None])
    return m_new, ss * alpha + tl.sum(p, 1)


@triton.jit
def _attn_qk_pass(
    q,
    kv,
    t,
    slot,
    s_ws,
    KP: tl.constexpr,
    HP: tl.constexpr,
    BKV: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    H: tl.constexpr,
):
    heads = tl.arange(0, HP)
    rk = tl.arange(0, BKV)
    cols = tl.arange(0, ws.HEAD_DIM)
    s_base = s_ws + slot.to(tl.int64) * (HP * NUM_BLOCKS * BKV)
    q_t = tl.load(
        q + (t * H + heads[:, None]) * ws.HEAD_DIM + cols[None, :],
        (heads < H)[:, None],
        0.0,
    )
    for j in tl.range(0, NUM_BLOCKS, num_stages=1):
        kvt = tl.load(
            kv
            + (t * KP + j * BKV) * ws.HEAD_DIM
            + rk[:, None] * ws.HEAD_DIM
            + cols[None, :]
        )
        s = tl.dot(q_t, tl.trans(kvt))
        tl.store(
            s_base + heads[:, None] * (NUM_BLOCKS * BKV) + (j * BKV + rk)[None, :], s
        )


@triton.jit
def _sm_tile(row_s, mask_t, off: tl.constexpr, c: tl.constexpr, BKV: tl.constexpr):
    cols = off * BKV + tl.arange(0, c * BKV)
    s = tl.load(row_s + cols[None, :])
    valid = tl.load(mask_t + cols) == 0.0
    s = tl.where(valid[None, :], s, ws.NEG_INF)
    return s, tl.max(s, 1)


@triton.jit
def _sm_e(s, base):
    e = tl.exp(s - base[:, None])
    return e, tl.sum(e, 1)


@triton.jit
def _sm_store(row_p, e, inv_l, off: tl.constexpr, c: tl.constexpr, BKV: tl.constexpr):
    cols = off * BKV + tl.arange(0, c * BKV)
    tl.store(row_p + cols[None, :], (e * inv_l[:, None]).to(tl.bfloat16))


@triton.jit
def _attn_softmax(
    s_ws,
    p_ws,
    mask,
    SINK,
    t,
    slot,
    KP: tl.constexpr,
    HP: tl.constexpr,
    HQ: tl.constexpr,
    BKV: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    H: tl.constexpr,
    GROUPS: tl.constexpr,
    GSTEP: tl.constexpr,
    g0,
    ROWS: tl.constexpr,
    row0,
    sready_id,
    sfree_id,
    pfree_id,
    pready_id,
    ONE_PASS: tl.constexpr,
):
    rk = tl.arange(0, BKV)
    mask_t = mask + t * KP
    if ONE_PASS:
        tl.static_assert(
            NUM_BLOCKS <= 8, "the one-pass softmax takes at most 8 KV blocks"
        )
        if NUM_BLOCKS >= 4:
            cA: tl.constexpr = 4
        elif NUM_BLOCKS >= 2:
            cA: tl.constexpr = 2
        else:
            cA: tl.constexpr = 1
        if NUM_BLOCKS - cA >= 4:
            cB: tl.constexpr = 4
        elif NUM_BLOCKS - cA >= 2:
            cB: tl.constexpr = 2
        else:
            cB: tl.constexpr = NUM_BLOCKS - cA
        cC: tl.constexpr = NUM_BLOCKS - cA - cB
    tle.dsa.ascend.sync_block_wait(
        "cube", "vector", sready_id + slot, pipe.PIPE_FIX, pipe.PIPE_MTE2
    )
    first = True
    for i in tl.static_range(GROUPS):
        heads = (g0 + i * GSTEP) * HQ + row0 + tl.arange(0, ROWS)
        row_s = (
            s_ws
            + slot.to(tl.int64) * (HP * NUM_BLOCKS * BKV)
            + heads.to(tl.int64)[:, None] * (NUM_BLOCKS * BKV)
        )
        row_p = (
            p_ws
            + slot.to(tl.int64) * (HP * NUM_BLOCKS * BKV)
            + heads.to(tl.int64)[:, None] * (NUM_BLOCKS * BKV)
        )
        if ONE_PASS:
            sink = tl.load(SINK + heads, heads < H, ws.NEG_INF)
            sA, mA = _sm_tile(row_s, mask_t, 0, cA, BKV)
            if cB > 0:
                sB, mB = _sm_tile(row_s, mask_t, cA, cB, BKV)
            if cC > 0:
                sC, mC = _sm_tile(row_s, mask_t, cA + cB, cC, BKV)
            m = tl.maximum(sink, mA)
            if cB > 0:
                m = tl.maximum(m, mB)
            if cC > 0:
                m = tl.maximum(m, mC)
            base = tl.where(m == ws.NEG_INF, 0.0, m)
            if first:
                tle.dsa.ascend.sync_block_wait(
                    "cube", "vector", pfree_id + slot, pipe.PIPE_MTE2, pipe.PIPE_MTE3
                )
                first = False
            eA, denom = _sm_e(sA, base)
            if cB > 0:
                eB, lB = _sm_e(sB, base)
                denom += lB
            if cC > 0:
                eC, lC = _sm_e(sC, base)
                denom += lC
            denom += tl.exp(sink - base)
            denom = tl.where(denom > 0.0, denom, 1.0)
            inv_l = 1.0 / denom
            _sm_store(row_p, eA, inv_l, 0, cA, BKV)
            if cB > 0:
                _sm_store(row_p, eB, inv_l, cA, cB, BKV)
            if cC > 0:
                _sm_store(row_p, eC, inv_l, cA + cB, cC, BKV)
        else:
            sm = tl.full((ROWS,), ws.NEG_INF, tl.float32)
            ss = tl.zeros((ROWS,), tl.float32)
            for j in tl.range(0, NUM_BLOCKS):
                s = tl.load(row_s + (j * BKV + rk)[None, :])
                valid = tl.load(mask_t + j * BKV + rk) == 0.0
                s = tl.where(valid[None, :], s, ws.NEG_INF)
                sm, ss = _softmax_update(s, sm, ss)
            sink = tl.load(SINK + heads, heads < H, ws.NEG_INF)
            m_final = tl.maximum(sm, sink)
            base = tl.where(m_final == ws.NEG_INF, 0.0, m_final)
            w = tl.where(sm == ws.NEG_INF, 0.0, tl.exp(sm - base))
            denom = ss * w + tl.exp(sink - base)
            denom = tl.where(denom > 0.0, denom, 1.0)
            inv_l = 1.0 / denom
            if first:
                tle.dsa.ascend.sync_block_wait(
                    "cube", "vector", pfree_id + slot, pipe.PIPE_MTE2, pipe.PIPE_MTE3
                )
                first = False
            for j in tl.range(0, NUM_BLOCKS):
                s = tl.load(row_s + (j * BKV + rk)[None, :])
                valid = tl.load(mask_t + j * BKV + rk) == 0.0
                s = tl.where(valid[None, :], s, ws.NEG_INF)
                p = (
                    tl.where(s == ws.NEG_INF, 0.0, tl.exp(s - base[:, None]))
                    * inv_l[:, None]
                )
                tl.store(row_p + (j * BKV + rk)[None, :], p.to(tl.bfloat16))
    tle.dsa.ascend.sync_block_set(
        "vector", "cube", sfree_id + slot, pipe.PIPE_MTE2, pipe.PIPE_FIX
    )
    tle.dsa.ascend.sync_block_set(
        "vector", "cube", pready_id + slot, pipe.PIPE_MTE3, pipe.PIPE_MTE2
    )


@triton.jit
def _attn_pv_pass(
    p_ws,
    kv,
    OUT,
    t,
    tok,
    slot,
    KP: tl.constexpr,
    HP: tl.constexpr,
    BKV: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    H: tl.constexpr,
    pready_id,
    pfree_id,
):
    heads = tl.arange(0, HP)
    rk = tl.arange(0, BKV)
    cols = tl.arange(0, ws.HEAD_DIM)
    p_base = p_ws + slot.to(tl.int64) * (HP * NUM_BLOCKS * BKV)
    tle.dsa.ascend.sync_block_wait(
        "vector", "cube", pready_id + slot, pipe.PIPE_MTE3, pipe.PIPE_MTE2
    )
    acc = tl.zeros((HP, ws.HEAD_DIM), tl.float32)
    for j in tl.range(0, NUM_BLOCKS, num_stages=1):
        kvt = tl.load(
            kv
            + (t * KP + j * BKV) * ws.HEAD_DIM
            + rk[:, None] * ws.HEAD_DIM
            + cols[None, :]
        )
        p = tl.load(
            p_base + heads[:, None] * (NUM_BLOCKS * BKV) + (j * BKV + rk)[None, :]
        )
        acc = tl.dot(p, kvt, acc)
    tl.store(
        OUT + (tok * H + heads[:, None]) * ws.HEAD_DIM + cols[None, :],
        acc.to(tl.bfloat16),
        (heads < H)[:, None],
    )
    tle.dsa.ascend.sync_block_set(
        "cube", "vector", pfree_id + slot, pipe.PIPE_MTE2, pipe.PIPE_MTE3
    )
