# SPDX-License-Identifier: Apache-2.0
"""Indexed KDA Gram tiles for Ascend 910B."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["NSEQ"])
def _kda_kkt_packed_910b(
    Q,
    Key,
    Gate,
    Beta,
    A,
    Aqk,
    CU,
    CI,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    NSEQ,
    TILE: tl.constexpr,
):
    tile, head, index = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    # Tile rows r and N-1-r own N+1 lower-triangle tiles together.
    n: tl.constexpr = BT // TILE
    r = tile // (n + 1)
    c = tile % (n + 1)
    row_tile = tl.where(c > r, n - 1 - r, r)
    col_tile = tl.where(c > r, c - r - 1, c)

    seq = tl.load(CI + index * 2).to(tl.int64)
    sub = tl.load(CI + index * 2 + 1).to(tl.int64)
    if seq < 0 or seq >= NSEQ or sub < 0:
        return
    bos = tl.load(CU + seq).to(tl.int64)
    eos = tl.load(CU + seq + 1).to(tl.int64)
    if sub >= tl.cdiv(eos - bos, BT):
        return
    first = bos + sub * BT
    if first + row_tile * TILE >= eos:
        return

    lane = tl.arange(0, TILE)
    rr = row_tile * TILE + lane
    cc = col_tile * TILE + lane
    rows = first + rr
    cols = first + cc
    d = tl.arange(0, BK)
    ro = (rows[:, None] * H + head) * K + d[None, :]
    co = (cols[:, None] * H + head) * K + d[None, :]
    row_mask = (rows[:, None] < eos) & (d[None, :] < K)
    col_mask = (cols[:, None] < eos) & (d[None, :] < K)
    q = tl.load(Q + ro, row_mask, other=0).to(tl.float32)
    k = tl.load(Key + ro, row_mask, other=0).to(tl.float32)
    gr = tl.load(Gate + ro, row_mask, other=0).to(tl.float32)
    kc = tl.load(Key + co, col_mask, other=0).to(tl.float32)
    gc = tl.load(Gate + co, col_mask, other=0).to(tl.float32)
    beta = tl.load(Beta + rows * H + head, rows < eos, other=0).to(tl.float32)

    weight = kc[None, :, :] * tl.exp2(gr[:, None, :] - gc[None, :, :])
    kk = tl.sum(k[:, None, :] * weight, 2) * beta[:, None]
    qk = tl.sum(q[:, None, :] * weight, 2) * scale
    out = (rows[:, None] * H + head) * BT + cc[None, :]
    tl.store(A + out, tl.where(rr[:, None] > cc[None, :], kk, 0.0), rows[:, None] < eos)
    tl.store(
        Aqk + out, tl.where(rr[:, None] >= cc[None, :], qk, 0.0), rows[:, None] < eos
    )


def launch_packed_kkt(q, k, gk, beta, a, aqk, cu_seqlens, chunk_indices, scale):
    """Write selected lower tiles into the pre-zeroed outputs."""
    _, _, heads, features = q.shape
    chunk_size = a.shape[-1]
    tile = 8
    n = chunk_size // tile
    grid = (n * (n + 1) // 2, heads, chunk_indices.shape[0])
    _kda_kkt_packed_910b[grid](
        q,
        k,
        gk,
        beta,
        a,
        aqk,
        cu_seqlens,
        chunk_indices,
        scale,
        heads,
        features,
        chunk_size,
        triton.next_power_of_2(features),
        cu_seqlens.numel() - 1,
        tile,
        num_warps=4,
        num_stages=1,
    )
