# SPDX-License-Identifier: Apache-2.0
"""HCU logits filtering: expert TopK or sorting-free exact TopP, then scatter/mask."""
import ctypes
import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._hygon.ops import _topk_hg as hg

logger = logging.getLogger(__name__)

# Row state codes for sorting-free exact TopP
_STATE_ACTIVE = tl.constexpr(0)
_STATE_DONE = tl.constexpr(1)
_STATE_READY_COMPACT = tl.constexpr(2)
_STATE_TIE_ONLY = tl.constexpr(3)
_STATE_OVERFLOW = tl.constexpr(4)


@triton.jit
def _score(x):
    bits = x.to(tl.float32).to(tl.uint32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    ordered = bits ^ tl.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    return tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0xFFFFFFFF, ordered)


@triton.jit
def _score_to_float(s):
    raw = s ^ tl.where((s >> 31) != 0, 0x80000000, 0xFFFFFFFF).to(tl.uint32)
    return raw.to(tl.float32, bitcast=True)


@triton.jit
def _key(x, index):
    return (_score(x).to(tl.uint64) << 32) | (0xFFFFFFFF - index.to(tl.uint32)).to(
        tl.uint64
    )


@triton.jit
def _pack_logits(
    X, Y, N: tl.constexpr, RS: tl.constexpr, CS: tl.constexpr, BLOCK: tl.constexpr
):
    row, block = tl.program_id(0), tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(
        X + row.to(tl.int64) * RS + cols.to(tl.int64) * CS, cols < N, other=0
    ).to(tl.float32)
    tl.store(Y + row.to(tl.int64) * N + cols, value, cols < N)


@triton.jit
def _copy_logits(
    X, Y, N: tl.constexpr, RS: tl.constexpr, CS: tl.constexpr, BLOCK: tl.constexpr
):
    row, block = tl.program_id(0), tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(
        X + row.to(tl.int64) * RS + cols.to(tl.int64) * CS, cols < N, other=0
    )
    tl.store(Y + row.to(tl.int64) * N + cols, value, cols < N)


@triton.jit
def _k_control(
    K, C, B: tl.constexpr, N: tl.constexpr, KS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.arange(0, BLOCK)
    value = tl.load(K + row * KS, row < B, other=1).to(tl.int64)
    valid = ((value >= 1) & (value <= tl.minimum(2048, N))) | (value == N)
    tl.store(C, tl.max(tl.where((row < B) & valid, value, 0), 0).to(tl.int32))
    tl.store(C + 1, tl.sum(((row < B) & ~valid).to(tl.int32), 0))


@lru_cache(None)
def _hip_runtime():
    from triton.backends.hcu.driver import _get_path_to_hip_runtime_dylib

    library = ctypes.CDLL(_get_path_to_hip_runtime_dylib())
    library.hipMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    library.hipMemcpy.restype = ctypes.c_int
    return library


def _k_extent(k, vocab):
    control = torch.empty((2,), dtype=torch.int32, device=k.device)
    _k_control[(1,)](
        k,
        control,
        k.numel(),
        vocab,
        k.stride(0),
        triton.next_power_of_2(k.numel()),
        num_warps=4,
    )
    # Match Ascend's dynamic max(k) synchronization without a Torch compute/copy op.
    torch.cuda.current_stream(k.device).synchronize()
    result = (ctypes.c_int32 * 2)()
    status = _hip_runtime().hipMemcpy(
        ctypes.addressof(result), control.data_ptr(), 8, 2
    )
    if status:
        raise RuntimeError(f"HIP control transfer failed: {status}")
    if result[1]:
        raise ValueError("each k must be in [1, 2048] or equal vocab_size")
    return int(result[0])


@triton.jit
def _filter_scatter(
    V,
    Indices,
    P,
    K,
    Y,
    N: tl.constexpr,
    L: tl.constexpr,
    PS: tl.constexpr,
    KS: tl.constexpr,
    HAS_P: tl.constexpr,
    HAS_K: tl.constexpr,
    SELECT: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr = 1,
    ROW_BLOCK: tl.constexpr = 1,
):
    row, block = tl.program_id(0), tl.program_id(1)
    rank = tl.arange(0, SELECT)
    values = tl.load(V + row * L + rank, rank < L, other=-float("inf"))
    indices = tl.load(Indices + row * L + rank, rank < L, other=0).to(tl.int32)
    limit = tl.load(K + row * KS).to(tl.int32) if HAS_K else L
    keep = (rank < L) & (rank < limit)
    if HAS_P:
        p = tl.load(P + row * PS).to(tl.float32)
        maximum = tl.load(V + row * L).to(tl.float32)
        weight = tl.where(keep, tl.exp(values.to(tl.float32) - maximum), 0.0)
        prob = weight / tl.sum(weight, 0)
        exclusive = tl.cumsum(prob, 0) - prob
        keep &= (exclusive <= p) | (rank == 0)
        if not HAS_K:
            if p == 1.0:
                rows = tl.arange(0, ROW_BLOCK)
                all_p = tl.load(P + rows * PS, rows < ROWS, other=1.0)
                if tl.min((all_p == 1.0).to(tl.int32), 0) != 0:
                    keep = rank < L
    cols = block * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + row.to(tl.int64) * N + cols, -float("inf"), cols < N)
    # Every CTA initializes and scatters only its own output interval.
    tl.debug_barrier()
    owned = (indices >= block * BLOCK) & (indices < (block + 1) * BLOCK)
    tl.store(Y + row.to(tl.int64) * N + indices, values, keep & owned)


@triton.jit
def _cutoff(
    V,
    Indices,
    P,
    K,
    C,
    L: tl.constexpr,
    PS: tl.constexpr,
    KS: tl.constexpr,
    HAS_P: tl.constexpr,
    HAS_K: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr = 1,
    ROW_BLOCK: tl.constexpr = 1,
):
    row = tl.program_id(0)
    limit = tl.load(K + row * KS).to(tl.int32) if HAS_K else L
    maximum = tl.load(V + row * L).to(tl.float32)
    denom = 0.0
    if HAS_P:
        p = tl.load(P + row * PS).to(tl.float32)
        for start in range(0, L, BLOCK):
            rank = start + tl.arange(0, BLOCK)
            values = tl.load(V + row * L + rank, rank < L, other=-float("inf"))
            denom += tl.sum(tl.where(rank < limit, tl.exp(values - maximum), 0.0), 0)
    previous = 0.0
    cutoff = tl.full((), 0xFFFFFFFFFFFFFFFF, tl.uint64)
    for start in range(0, L, BLOCK):
        rank = start + tl.arange(0, BLOCK)
        values = tl.load(V + row * L + rank, rank < L, other=-float("inf"))
        indices = tl.load(Indices + row * L + rank, rank < L, other=0)
        keep = (rank < L) & (rank < limit)
        if HAS_P:
            prob = tl.where(keep, tl.exp(values - maximum) / denom, 0.0)
            exclusive = tl.cumsum(prob, 0) + previous - prob
            previous += tl.sum(prob, 0)
            keep &= (exclusive <= p) | (rank == 0)
        cutoff = tl.minimum(
            cutoff, tl.min(tl.where(keep, _key(values, indices), 0xFFFFFFFFFFFFFFFF), 0)
        )
    if HAS_P and not HAS_K:
        if p == 1.0:
            rows = tl.arange(0, ROW_BLOCK)
            all_p = tl.load(P + rows * PS, rows < ROWS, other=1.0)
            if tl.min((all_p == 1.0).to(tl.int32), 0) != 0:
                cutoff = tl.full((), 0, tl.uint64)
    tl.store(C + row, cutoff)


@triton.jit
def _apply_cutoff(
    X, C, Y, N: tl.constexpr, RS: tl.constexpr, CS: tl.constexpr, BLOCK: tl.constexpr
):
    row, block = tl.program_id(0), tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        X + row.to(tl.int64) * RS + cols.to(tl.int64) * CS, cols < N, other=0
    )
    keep = _key(values, cols) >= tl.load(C + row)
    tl.store(
        Y + row.to(tl.int64) * N + cols, tl.where(keep, values, -float("inf")), cols < N
    )


@triton.jit
def _whole_row_top_k_top_p(
    X,
    P,
    K,
    Y,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    PS: tl.constexpr,
    KS: tl.constexpr,
    HAS_P: tl.constexpr,
    HAS_K: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < N
    orig = tl.load(
        X + row.to(tl.int64) * RS + cols.to(tl.int64) * CS, mask=valid, other=0
    )
    orig_key = _key(orig, cols)
    limit = tl.load(K + row * KS).to(tl.int32) if HAS_K else N

    all_p_one = False
    if HAS_P and not HAS_K:
        p = tl.load(P + row * PS).to(tl.float32)
        if p == 1.0:
            r_idx = tl.arange(0, ROW_BLOCK)
            all_p = tl.load(P + r_idx * PS, r_idx < ROWS, other=1.0)
            all_p_one = tl.min((all_p == 1.0).to(tl.int32), 0) != 0

    if all_p_one:
        cutoff = tl.full((), 0, tl.uint64)
    else:
        keys = tl.where(valid, orig_key, 0)
        ordered = tl.sort(keys, descending=True)
        keep = valid & (cols < limit)
        if HAS_P:
            p = tl.load(P + row * PS).to(tl.float32)
            top_key = tl.max(keys, 0)
            top_score = (top_key >> 32).to(tl.uint32)
            if (top_score >= 0xFF800000) | (top_score <= 0x007FFFFF):
                keep &= cols == 0
            else:
                row_max = _score_to_float(top_score)
                ord_scores = (ordered >> 32).to(tl.uint32)
                ord_vals = _score_to_float(ord_scores)
                w = tl.where(keep, tl.exp(ord_vals - row_max), 0.0)
                denom = tl.sum(w, 0)
                prob = w / denom
                excl = tl.cumsum(prob, 0) - prob
                keep &= (excl <= p) | (cols == 0)
        cutoff = tl.min(tl.where(keep, ordered, 0xFFFFFFFFFFFFFFFF), 0)

    out_val = tl.where(orig_key >= cutoff, orig, -float("inf"))
    tl.store(Y + row.to(tl.int64) * N + cols, out_val, mask=valid)


# ---------------------------------------------------------------------------
# Sorting-free exact TopP pipeline for large N (k is None) — 5-kernel fast path
# ---------------------------------------------------------------------------
# State layout per row:
#   fstate[row, 8] (float32):
#     0: row_max
#     1: row_denom
#     2: row_min_finite
#     3: lo_d
#     4: hi_d
#     5: target (p * row_denom)
#     6: p_val
#     7: fallback_m_above
#   istate[row, 8] (uint32):
#     0: status (_STATE_*)
#     1: row_max_score
#     2: lo_score
#     3: hi_score
#     4: row_min_score
#     5: fallback_lo_score
#     6: fallback_hi_score
#     7: reserved
#   zero_buf (single hipMemsetAsync):
#     counters[rows, 4] (int32): [stats_arr, hist0_arr, total_cand, reserved]
#     hist0[rows, 256] (int32)


@triton.jit
def _topp_stats_reduce_body(
    TileMaxKey,
    TileMaxVal,
    TileMinVal,
    TileSumExp,
    P,
    FState,
    IState,
    Cutoff,
    row,
    N: tl.constexpr,
    G: tl.constexpr,
    CHUNK_G: tl.constexpr,
    PS: tl.constexpr,
    ROWS: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    row_i64 = row.to(tl.int64)
    max_key = tl.full((), 0, tl.uint64)
    row_max = tl.full((), -float("inf"), tl.float32)
    row_min = tl.full((), float("inf"), tl.float32)

    for start in range(0, G, CHUNK_G):
        g = start + tl.arange(0, CHUNK_G)
        vg = g < G
        off = row_i64 * G + g
        mk = tl.load(TileMaxKey + off, mask=vg, other=0)
        fm = tl.load(TileMaxVal + off, mask=vg, other=-float("inf"))
        fn = tl.load(TileMinVal + off, mask=vg, other=float("inf"))
        max_key = tl.maximum(max_key, tl.max(mk, 0))
        row_max = tl.maximum(row_max, tl.max(fm, 0))
        row_min = tl.minimum(row_min, tl.min(fn, 0))

    denom = tl.full((), 0.0, tl.float32)
    safe_rmax = tl.where(row_max == -float("inf"), 0.0, row_max)
    for start in range(0, G, CHUNK_G):
        g = start + tl.arange(0, CHUNK_G)
        vg = g < G
        off = row_i64 * G + g
        fm = tl.load(TileMaxVal + off, mask=vg, other=-float("inf"))
        se = tl.load(TileSumExp + off, mask=vg, other=0.0)
        has_fin = vg & (fm > -float("inf"))
        denom += tl.sum(tl.where(has_fin, se * tl.exp(fm - safe_rmax), 0.0), 0)

    p = tl.load(P + row * PS).to(tl.float32)
    all_p_one = False
    if p == 1.0:
        r_idx = tl.arange(0, ROW_BLOCK)
        all_p = tl.load(P + r_idx * PS, r_idx < ROWS, other=1.0)
        all_p_one = tl.min((all_p == 1.0).to(tl.int32), 0) != 0

    max_score = (max_key >> 32).to(tl.uint32)
    min_score = _score(row_min)
    status = tl.full((), _STATE_ACTIVE, tl.uint32)
    lo_d = tl.full((), 0.0, tl.float32)
    hi_d = tl.full((), 0.0, tl.float32)
    lo_score = min_score
    hi_score = max_score

    if all_p_one:
        tl.store(Cutoff + row, tl.full((), 0, tl.uint64))
        status = tl.full((), _STATE_DONE, tl.uint32)
    elif (max_score >= 0xFF800000) | (max_score <= 0x007FFFFF):
        tl.store(Cutoff + row, max_key)
        status = tl.full((), _STATE_DONE, tl.uint32)
    elif (p <= 0.0) | (p != p):
        tl.store(Cutoff + row, max_key)
        status = tl.full((), _STATE_DONE, tl.uint32)
    elif p >= 1.0:
        tl.store(Cutoff + row, tl.full((), 0, tl.uint64))
        status = tl.full((), _STATE_DONE, tl.uint32)
    else:
        span = row_max - row_min
        if span <= 0.0:
            status = tl.full((), _STATE_TIE_ONLY, tl.uint32)
            lo_score = max_score
            hi_score = max_score
        else:
            # Proven upper bound: d* <= ln(N / ((1 - p) * denom))
            one_minus_p = 1.0 - p
            ratio = N / tl.maximum(one_minus_p * denom, 1e-30)
            theo_hi = tl.log(tl.maximum(ratio, 1.0)) + 0.08
            hi_d = tl.minimum(span * 1.0001 + 1e-3, tl.minimum(theo_hi, 88.0))
            status = tl.full((), _STATE_ACTIVE, tl.uint32)

    fb = row_i64 * 8
    ib = row_i64 * 8
    tl.store(FState + fb + 0, row_max)
    tl.store(FState + fb + 1, denom)
    tl.store(FState + fb + 2, row_min)
    tl.store(FState + fb + 3, lo_d)
    tl.store(FState + fb + 4, hi_d)
    tl.store(FState + fb + 5, p * denom)
    tl.store(FState + fb + 6, p)

    tl.store(IState + ib + 0, status)
    tl.store(IState + ib + 1, max_score)
    tl.store(IState + ib + 2, lo_score)
    tl.store(IState + ib + 3, hi_score)
    tl.store(IState + ib + 4, min_score)


@triton.jit
def _topp_stats_fused(
    X,
    P,
    TileMaxKey,
    TileMaxVal,
    TileMinVal,
    TileSumExp,
    FState,
    IState,
    Cutoff,
    Counters,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    G: tl.constexpr,
    CHUNK_G: tl.constexpr,
    BLOCK: tl.constexpr,
    PS: tl.constexpr,
    ROWS: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    cols = g * BLOCK + tl.arange(0, BLOCK)
    valid = cols < N
    val = tl.load(
        X + row_i64 * RS + cols.to(tl.int64) * CS, mask=valid, other=-float("inf")
    ).to(tl.float32)

    is_nan = valid & (val != val)
    is_posinf = valid & (val == float("inf"))
    is_finite = valid & (val > -float("inf")) & (val < float("inf"))

    fmax = tl.max(tl.where(is_finite, val, -float("inf")), 0)
    fmin = tl.min(tl.where(is_finite, val, float("inf")), 0)
    safe_fmax = tl.where(fmax == -float("inf"), 0.0, fmax)
    sum_exp = tl.sum(tl.where(is_finite, tl.exp(val - safe_fmax), 0.0), 0)

    if tl.max((is_nan | is_posinf).to(tl.int32), 0) != 0:
        s = _score(val)
        k = tl.where(
            valid,
            (s.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(tl.uint64),
            0,
        )
        max_key = tl.max(k, 0)
    else:
        best_col = tl.min(tl.where(valid & (val == fmax), cols, N), 0)
        max_key = (_score(fmax).to(tl.uint64) << 32) | (
            0xFFFFFFFF - best_col.to(tl.uint32)
        ).to(tl.uint64)

    off = row_i64 * G + g
    tl.store(TileMaxKey + off, max_key)
    tl.store(TileMaxVal + off, fmax)
    tl.store(TileMinVal + off, fmin)
    tl.store(TileSumExp + off, sum_exp)

    tl.debug_barrier()
    old = tl.atomic_add(Counters + row_i64 * 4 + 0, 1, sem="acq_rel", scope="gpu")
    if old == G - 1:
        tl.debug_barrier()
        _topp_stats_reduce_body(
            TileMaxKey,
            TileMaxVal,
            TileMinVal,
            TileSumExp,
            P,
            FState,
            IState,
            Cutoff,
            row,
            N,
            G,
            CHUNK_G,
            PS,
            ROWS,
            ROW_BLOCK,
        )


@triton.jit
def _topp_hist0_fused(
    X,
    FState,
    IState,
    Hist,
    BelowMass,
    Cutoff,
    Counters,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    G: tl.constexpr,
    CHUNK_G: tl.constexpr,
    BLOCK: tl.constexpr,
    BINS: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    ib = row_i64 * 8
    status = tl.load(IState + ib + 0)
    if status != _STATE_ACTIVE:
        return

    fb = row_i64 * 8
    row_max = tl.load(FState + fb + 0)
    hi_d = tl.load(FState + fb + 4)

    cols = g * BLOCK + tl.arange(0, BLOCK)
    valid = cols < N
    val = tl.load(
        X + row_i64 * RS + cols.to(tl.int64) * CS, mask=valid, other=-float("inf")
    ).to(tl.float32)
    is_finite = valid & (val > -float("inf"))
    d = row_max - val

    in_band = is_finite & (d >= 0.0) & (d < hi_d)
    inv_w = BINS / hi_d
    b = (d * inv_w).to(tl.int32)
    b = tl.minimum(tl.maximum(b, 0), BINS - 1)
    h = tl.histogram(b, BINS, mask=in_band)
    bins = tl.arange(0, BINS)
    tl.atomic_add(Hist + row_i64 * BINS + bins, h)

    below = is_finite & (d >= hi_d)
    if tl.max(below.to(tl.int32), 0) != 0:
        mb = tl.sum(tl.where(below, tl.exp(-d), 0.0), 0)
    else:
        mb = tl.full((), 0.0, tl.float32)
    tl.store(BelowMass + row_i64 * G + g, mb)

    tl.debug_barrier()
    old = tl.atomic_add(Counters + row_i64 * 4 + 1, 1, sem="acq_rel", scope="gpu")
    if old == G - 1:
        tl.debug_barrier()
        denom = tl.load(FState + fb + 1)
        target = tl.load(FState + fb + 5)
        max_score = tl.load(IState + ib + 1)
        min_score = tl.load(IState + ib + 4)

        hist = tl.load(Hist + row_i64 * BINS + bins)
        m_below = tl.full((), 0.0, tl.float32)
        for start in range(0, G, CHUNK_G):
            gg = start + tl.arange(0, CHUNK_G)
            vg = gg < G
            m_below += tl.sum(
                tl.load(BelowMass + row_i64 * G + gg, mask=vg, other=0.0), axis=0
            )

        eps = 2e-5 * denom
        if target > denom - m_below + eps:
            # Far-tail overflow (only possible if hi_d hit 88.0 underflow cap)
            if hi_d >= 88.0:
                tl.store(Cutoff + row, tl.full((), 0, tl.uint64))
                tl.store(IState + ib + 0, tl.full((), _STATE_DONE, tl.uint32))
            else:
                tl.store(IState + ib + 2, min_score)
                tl.store(IState + ib + 3, min_score)
                tl.store(IState + ib + 0, tl.full((), _STATE_TIE_ONLY, tl.uint32))
            return

        step = hi_d / BINS
        d_left = bins.to(tl.float32) * step
        d_right = (bins.to(tl.float32) + 1.0) * step
        h_f = hist.to(tl.float32)
        low_b = h_f * tl.exp(-d_right)
        high_b = h_f * tl.exp(-d_left)

        cum_l = tl.cumsum(low_b, 0)
        cum_u = tl.cumsum(high_b, 0)
        tot_l = tl.sum(low_b, 0)
        tot_u = tl.sum(high_b, 0)
        suf_l_after = tot_l - cum_l
        suf_u_after = tot_u - cum_u

        tight_l = tl.maximum(cum_l, denom - m_below - suf_u_after)
        tight_u = tl.minimum(cum_u, denom - m_below - suf_l_after)

        b_lo = tl.min(tl.where(tight_u >= target - eps, bins, BINS), 0)
        b_lo = tl.minimum(b_lo, BINS - 1)
        b_hi = tl.min(tl.where(tight_l > target + eps, bins, BINS), 0)
        b_hi = tl.minimum(tl.maximum(b_hi, b_lo), BINS - 1)

        new_lo_d = b_lo.to(tl.float32) * step
        new_hi_d = (b_hi.to(tl.float32) + 1.0) * step

        hi_val = row_max - new_lo_d
        lo_val = row_max - new_hi_d
        hi_sc = tl.where(new_lo_d <= 0.0, max_score, _score(hi_val))
        lo_sc = _score(lo_val)
        hi_sc = tl.minimum(max_score, hi_sc + 2)
        lo_sc = tl.where(lo_sc > 0x00800002, lo_sc - 2, 0x00800000)
        lo_sc = tl.minimum(lo_sc, hi_sc)

        tl.store(IState + ib + 2, lo_sc)
        tl.store(IState + ib + 3, hi_sc)
        if lo_sc == hi_sc:
            tl.store(IState + ib + 0, tl.full((), _STATE_TIE_ONLY, tl.uint32))
        else:
            tl.store(IState + ib + 0, tl.full((), _STATE_READY_COMPACT, tl.uint32))


@triton.jit
def _topp_compact_tile(
    X,
    FState,
    IState,
    CandBuf,
    Counters,
    TileAboveMass,
    TileAboveCnt,
    TileCandCnt,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    ib = row_i64 * 8
    status = tl.load(IState + ib + 0)
    if status == _STATE_DONE:
        return

    row_max = tl.load(FState + row_i64 * 8 + 0)
    lo_sc = tl.load(IState + ib + 2)
    hi_sc = tl.load(IState + ib + 3)

    cols = g * BLOCK + tl.arange(0, BLOCK)
    valid = cols < N
    val = tl.load(
        X + row_i64 * RS + cols.to(tl.int64) * CS, mask=valid, other=-float("inf")
    ).to(tl.float32)
    s = _score(val)

    is_above = valid & (s > hi_sc) & (s <= 0xFF7FFFFF)
    is_cand = valid & (s >= lo_sc) & (s <= hi_sc)

    above_cnt = tl.sum(is_above.to(tl.int32), 0)
    if above_cnt > 0:
        above_mass = tl.sum(tl.where(is_above, tl.exp(val - row_max), 0.0), 0)
    else:
        above_mass = tl.full((), 0.0, tl.float32)
    cand_cnt = tl.sum(is_cand.to(tl.int32), 0)

    off = row_i64 * G + g
    tl.store(TileAboveMass + off, above_mass)
    tl.store(TileAboveCnt + off, above_cnt)
    tl.store(TileCandCnt + off, cand_cnt)

    if (status == _STATE_READY_COMPACT) & (cand_cnt > 0):
        if tl.load(Counters + row_i64 * 4 + 2) < CAPACITY:
            pos = tl.atomic_add(
                Counters + row_i64 * 4 + 2 + tl.zeros([BLOCK], dtype=tl.int32),
                1,
                mask=is_cand,
            )
            key = (s.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(
                tl.uint64
            )
            tl.store(
                CandBuf + row_i64 * CAPACITY + pos,
                key,
                mask=is_cand & (pos < CAPACITY),
            )


@triton.jit
def _topp_finish_cutoff(
    X,
    FState,
    IState,
    CandBuf,
    TileAboveMass,
    TileAboveCnt,
    TileCandCnt,
    Cutoff,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    G: tl.constexpr,
    CHUNK_G: tl.constexpr,
    BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    ib = row_i64 * 8
    status = tl.load(IState + ib + 0)
    if status == _STATE_DONE:
        return

    fb = row_i64 * 8
    row_max = tl.load(FState + fb + 0)
    denom = tl.load(FState + fb + 1)
    p = tl.load(FState + fb + 6)
    lo_sc = tl.load(IState + ib + 2)
    hi_sc = tl.load(IState + ib + 3)
    min_sc = tl.load(IState + ib + 4)

    m_above = tl.full((), 0.0, tl.float32)
    cnt_above = tl.full((), 0, tl.int32)
    total_cand = tl.full((), 0, tl.int32)
    for start in range(0, G, CHUNK_G):
        g = start + tl.arange(0, CHUNK_G)
        vg = g < G
        off = row_i64 * G + g
        m_above += tl.sum(tl.load(TileAboveMass + off, mask=vg, other=0.0), 0)
        cnt_above += tl.sum(tl.load(TileAboveCnt + off, mask=vg, other=0), 0)
        total_cand += tl.sum(tl.load(TileCandCnt + off, mask=vg, other=0), 0)

    if (status == _STATE_READY_COMPACT) & (total_cand <= CAPACITY):
        if (cnt_above > 0) & (m_above / denom > p):
            tl.store(Cutoff + row, (hi_sc.to(tl.uint64) + 1) << 32)
            tl.store(IState + ib + 0, tl.full((), _STATE_DONE, tl.uint32))
            return
        if total_cand == 0:
            if lo_sc <= min_sc:
                tl.store(Cutoff + row, lo_sc.to(tl.uint64) << 32)
                tl.store(IState + ib + 0, tl.full((), _STATE_DONE, tl.uint32))
            else:
                tl.store(FState + fb + 7, m_above)
                tl.store(IState + ib + 5, min_sc)
                tl.store(IState + ib + 6, lo_sc)
                tl.store(IState + ib + 0, tl.full((), _STATE_OVERFLOW, tl.uint32))
            return

        lane = tl.arange(0, CAPACITY)
        valid_c = lane < total_cand
        keys = tl.load(CandBuf + row_i64 * CAPACITY + lane, mask=valid_c, other=0)
        s = (keys >> 32).to(tl.uint32)
        v = _score_to_float(s)
        w = tl.where(valid_c, tl.exp(v - row_max), 0.0)

        total_m = m_above + tl.sum(w, 0)
        if (lo_sc > min_sc) & (total_m / denom <= p):
            tl.store(FState + fb + 7, total_m)
            tl.store(IState + ib + 5, min_sc)
            tl.store(IState + ib + 6, lo_sc)
            tl.store(IState + ib + 0, tl.full((), _STATE_OVERFLOW, tl.uint32))
            return

        lo_s = tl.min(tl.where(valid_c, s, 0xFFFFFFFF), 0)
        hi_s = tl.max(tl.where(valid_c, s, 0), 0)

        # 8 float32 midpoint steps narrow ~2200 candidates down to ~8 elements
        for _ in range(8):
            if lo_s < hi_s:
                lo_v = _score_to_float(lo_s)
                hi_v = _score_to_float(hi_s)
                mid_s = _score(0.5 * (lo_v + hi_v))
                if (mid_s >= lo_s) & (mid_s < hi_s):
                    m_gt = m_above + tl.sum(tl.where(valid_c & (s > mid_s), w, 0.0), 0)
                    if m_gt / denom <= p:
                        hi_s = mid_s
                    else:
                        lo_s = mid_s + 1

        # Exact snap to surviving candidate scores avoids bisecting empty ULP gaps
        if lo_s < hi_s:
            in_r = valid_c & (s >= lo_s) & (s <= hi_s)
            s_min = tl.min(tl.where(in_r, s, 0xFFFFFFFF), 0)
            s_max = tl.max(tl.where(in_r, s, 0), 0)
            if s_min > s_max:
                hi_s = lo_s
            else:
                lo_s = s_min
                hi_s = s_max

        # Finish remaining few candidates with snap-assisted exact 32-bit search
        while lo_s < hi_s:
            mid = lo_s + ((hi_s - lo_s) >> 1)
            m_gt = m_above + tl.sum(tl.where(valid_c & (s > mid), w, 0.0), 0)
            if m_gt / denom <= p:
                hi_s = mid
            else:
                lo_s = mid + 1
            if lo_s < hi_s:
                in_r = valid_c & (s >= lo_s) & (s <= hi_s)
                s_min = tl.min(tl.where(in_r, s, 0xFFFFFFFF), 0)
                s_max = tl.max(tl.where(in_r, s, 0), 0)
                if s_min > s_max:
                    hi_s = lo_s
                else:
                    lo_s = s_min
                    hi_s = s_max

        t_star = lo_s
        is_eq = valid_c & (s == t_star)
        c_eq = tl.sum(is_eq.to(tl.int32), 0)
        if c_eq == 0:
            cutoff = t_star.to(tl.uint64) << 32
        elif c_eq == 1:
            cutoff = tl.min(tl.where(is_eq, keys, 0xFFFFFFFFFFFFFFFF), 0)
        else:
            m_gt = m_above + tl.sum(tl.where(valid_c & (s > t_star), w, 0.0), 0)
            c_gt = cnt_above + tl.sum((valid_c & (s > t_star)).to(tl.int32), 0)
            w_eq = tl.exp(_score_to_float(t_star) - row_max)
            m_est = tl.where(
                w_eq > 0.0, ((p * denom - m_gt) / w_eq).to(tl.int32) + 1, c_eq
            )
            m = tl.minimum(tl.maximum(m_est, 0), c_eq)
            for _ in range(2):
                if m > 0:
                    if (m_gt + (m - 1).to(tl.float32) * w_eq) / denom > p:
                        m -= 1
                if m < c_eq:
                    if (m_gt + m.to(tl.float32) * w_eq) / denom <= p:
                        m += 1
            if (c_gt == 0) & (m < 1):
                m = tl.minimum(1, c_eq)
            if m <= 0:
                cutoff = (t_star.to(tl.uint64) + 1) << 32
            elif m >= c_eq:
                cutoff = t_star.to(tl.uint64) << 32
            else:
                cols_c = (0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(tl.int32)
                c_lo = tl.min(tl.where(is_eq, cols_c, N), 0)
                c_hi = tl.max(tl.where(is_eq, cols_c, 0), 0)
                while c_lo < c_hi:
                    c_mid = (c_lo + c_hi) >> 1
                    cnt_le = tl.sum((is_eq & (cols_c <= c_mid)).to(tl.int32), 0)
                    if cnt_le >= m:
                        c_hi = c_mid
                    else:
                        c_lo = c_mid + 1
                cutoff = (t_star.to(tl.uint64) << 32) | (
                    0xFFFFFFFF - c_lo.to(tl.uint32)
                ).to(tl.uint64)
        tl.store(Cutoff + row, cutoff)
        tl.store(IState + ib + 0, tl.full((), _STATE_DONE, tl.uint32))
        return

    if status == _STATE_TIE_ONLY:
        v_eq = _score_to_float(lo_sc)
        w_eq = tl.exp(v_eq - row_max)
        m_est = tl.where(
            w_eq > 0.0,
            ((p * denom - m_above) / w_eq).to(tl.int32) + 1,
            total_cand,
        )
        m = tl.minimum(tl.maximum(m_est, 0), total_cand)
        for _ in range(2):
            if m > 0:
                if (m_above + (m - 1).to(tl.float32) * w_eq) / denom > p:
                    m -= 1
            if m < total_cand:
                if (m_above + m.to(tl.float32) * w_eq) / denom <= p:
                    m += 1
        if (cnt_above == 0) & (m < 1):
            m = tl.minimum(1, total_cand)

        if m <= 0:
            cutoff = (lo_sc.to(tl.uint64) + 1) << 32
        elif m >= total_cand:
            cutoff = lo_sc.to(tl.uint64) << 32
        else:
            target_idx = m - 1
            running = tl.full((), 0, tl.int32)
            found_g = tl.full((), 0, tl.int32)
            found_prefix = tl.full((), 0, tl.int32)
            found = False
            for start in range(0, G, CHUNK_G):
                g = start + tl.arange(0, CHUNK_G)
                vg = g < G
                cnts = tl.load(TileCandCnt + row_i64 * G + g, mask=vg, other=0)
                inc = tl.cumsum(cnts, 0) + running
                exc = inc - cnts
                hit = vg & (exc <= target_idx) & (target_idx < inc)
                if (not found) & (tl.max(hit.to(tl.int32), 0) != 0):
                    found_g = tl.min(tl.where(hit, g, G), 0)
                    found_prefix = tl.sum(tl.where(hit, exc, 0), 0)
                    found = True
                running += tl.sum(cnts, 0)
            cols = found_g * BLOCK + tl.arange(0, BLOCK)
            valid_t = cols < N
            val_t = tl.load(
                X + row_i64 * RS + cols.to(tl.int64) * CS,
                mask=valid_t,
                other=-float("inf"),
            ).to(tl.float32)
            is_eq = valid_t & (_score(val_t) == lo_sc)
            eq_rank = found_prefix + tl.cumsum(is_eq.to(tl.int32), 0) - 1
            col_star = tl.sum(tl.where(is_eq & (eq_rank == target_idx), cols, 0), 0)
            cutoff = (lo_sc.to(tl.uint64) << 32) | (
                0xFFFFFFFF - col_star.to(tl.uint32)
            ).to(tl.uint64)

        tl.store(Cutoff + row, cutoff)
        tl.store(IState + ib + 0, tl.full((), _STATE_DONE, tl.uint32))
        return

    # Rare overflow (> CAPACITY): hand off to dedicated refinement kernel
    tl.store(FState + fb + 7, m_above)
    tl.store(IState + ib + 5, lo_sc)
    tl.store(IState + ib + 6, hi_sc)
    tl.store(IState + ib + 0, tl.full((), _STATE_OVERFLOW, tl.uint32))


@triton.jit
def _topp_fallback_refine(
    X,
    FState,
    IState,
    Cutoff,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    ib = row_i64 * 8
    status = tl.load(IState + ib + 0)
    if status != _STATE_OVERFLOW:
        return

    fb = row_i64 * 8
    row_max = tl.load(FState + fb + 0)
    denom = tl.load(FState + fb + 1)
    p = tl.load(FState + fb + 6)
    m_above = tl.load(FState + fb + 7)
    lo_s = tl.load(IState + ib + 5)
    hi_s = tl.load(IState + ib + 6)

    for _ in range(32):
        if lo_s < hi_s:
            mid = lo_s + ((hi_s - lo_s) >> 1)
            m_gt = tl.full((), 0.0, tl.float32)
            for g in range(G):
                cols = g * BLOCK + tl.arange(0, BLOCK)
                valid = cols < N
                val = tl.load(
                    X + row_i64 * RS + cols.to(tl.int64) * CS,
                    mask=valid,
                    other=-float("inf"),
                ).to(tl.float32)
                s = _score(val)
                in_hi = valid & (s > mid) & (s <= hi_s)
                m_gt += tl.sum(tl.where(in_hi, tl.exp(val - row_max), 0.0), 0)
            if (m_above + m_gt) / denom <= p:
                m_above += m_gt
                hi_s = mid
            else:
                lo_s = mid + 1

    t_star = lo_s
    m_gt = tl.full((), 0.0, tl.float32)
    c_gt = tl.full((), 0, tl.int32)
    c_eq = tl.full((), 0, tl.int32)
    for g in range(G):
        cols = g * BLOCK + tl.arange(0, BLOCK)
        valid = cols < N
        val = tl.load(
            X + row_i64 * RS + cols.to(tl.int64) * CS,
            mask=valid,
            other=-float("inf"),
        ).to(tl.float32)
        s = _score(val)
        gt = valid & (s > t_star) & (s <= 0xFF7FFFFF)
        eq = valid & (s == t_star)
        m_gt += tl.sum(tl.where(gt, tl.exp(val - row_max), 0.0), 0)
        c_gt += tl.sum(gt.to(tl.int32), 0)
        c_eq += tl.sum(eq.to(tl.int32), 0)

    if c_eq == 0:
        tl.store(Cutoff + row, t_star.to(tl.uint64) << 32)
        return

    v_eq = _score_to_float(t_star)
    w_eq = tl.exp(v_eq - row_max)
    m_est = tl.where(w_eq > 0.0, ((p * denom - m_gt) / w_eq).to(tl.int32) + 1, c_eq)
    m = tl.minimum(tl.maximum(m_est, 0), c_eq)
    for _ in range(2):
        if m > 0:
            if (m_gt + (m - 1).to(tl.float32) * w_eq) / denom > p:
                m -= 1
        if m < c_eq:
            if (m_gt + m.to(tl.float32) * w_eq) / denom <= p:
                m += 1
    if (c_gt == 0) & (m < 1):
        m = tl.minimum(1, c_eq)

    if m <= 0:
        cutoff = (t_star.to(tl.uint64) + 1) << 32
    elif m >= c_eq:
        cutoff = t_star.to(tl.uint64) << 32
    else:
        target_idx = m - 1
        seen = tl.full((), 0, tl.int32)
        col_star = tl.full((), 0, tl.int32)
        for g in range(G):
            cols = g * BLOCK + tl.arange(0, BLOCK)
            valid = cols < N
            val = tl.load(
                X + row_i64 * RS + cols.to(tl.int64) * CS,
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            is_eq = valid & (_score(val) == t_star)
            cnt_g = tl.sum(is_eq.to(tl.int32), 0)
            if (seen <= target_idx) & (target_idx < seen + cnt_g):
                eq_rank = seen + tl.cumsum(is_eq.to(tl.int32), 0) - 1
                col_star = tl.sum(tl.where(is_eq & (eq_rank == target_idx), cols, 0), 0)
            seen += cnt_g
        cutoff = (t_star.to(tl.uint64) << 32) | (
            0xFFFFFFFF - col_star.to(tl.uint32)
        ).to(tl.uint64)
    tl.store(Cutoff + row, cutoff)


def _top_p_sorting_free(logits, p, output):
    rows, n = logits.shape
    rs, cs = logits.stride(0), logits.stride(1)
    ps = p.stride(0)
    device = logits.device
    row_block = triton.next_power_of_2(rows)

    if n <= 4096:
        block = triton.next_power_of_2(n)
        num_warps = 16 if block >= 4096 else (8 if block >= 2048 else 4)
        _whole_row_top_k_top_p[(rows,)](
            logits,
            p,
            logits,
            output,
            n,
            rs,
            cs,
            ps,
            0,
            True,
            False,
            block,
            rows,
            row_block,
            num_warps=num_warps,
            num_stages=1,
        )
        return output

    if rows <= 8 and n >= 32768:
        block = 2048
        bins0 = 1024
        capacity = 1024
    else:
        block = 4096
        bins0 = 256
        capacity = 4096
    g = triton.cdiv(n, block)
    chunk_g = min(32, triton.next_power_of_2(g))

    cmp_block = 2048
    cmp_g = triton.cdiv(n, cmp_block)
    cmp_chunk_g = min(32, triton.next_power_of_2(cmp_g))

    tile_max_key = torch.empty((rows, g), dtype=torch.uint64, device=device)
    tile_max_val = torch.empty((rows, g), dtype=torch.float32, device=device)
    tile_min_val = torch.empty((rows, g), dtype=torch.float32, device=device)
    tile_sum_exp = torch.empty((rows, g), dtype=torch.float32, device=device)
    fstate = torch.empty((rows, 8), dtype=torch.float32, device=device)
    istate = torch.empty((rows, 8), dtype=torch.uint32, device=device)
    cutoff = torch.empty((rows,), dtype=torch.uint64, device=device)

    zero_buf = torch.empty((rows * (4 + bins0),), dtype=torch.int32, device=device)
    counters = zero_buf[: rows * 4]
    hist0 = zero_buf[rows * 4 :]

    above_mass = torch.empty((rows, cmp_g), dtype=torch.float32, device=device)
    below_mass = torch.empty((rows, g), dtype=torch.float32, device=device)

    cand_buf = torch.empty((rows, capacity), dtype=torch.uint64, device=device)
    tile_above_cnt = torch.empty((rows, cmp_g), dtype=torch.int32, device=device)
    tile_cand_cnt = torch.empty((rows, cmp_g), dtype=torch.int32, device=device)

    opts4 = hg._launch_options(num_warps=4)
    app_block = 2048 if rows >= 16 else 1024

    tasks = [
        (
            _topp_stats_fused,
            (rows, g),
            (
                logits,
                p,
                tile_max_key,
                tile_max_val,
                tile_min_val,
                tile_sum_exp,
                fstate,
                istate,
                cutoff,
                counters,
                n,
                rs,
                cs,
                g,
                chunk_g,
                block,
                ps,
                rows,
                row_block,
            ),
            opts4,
        ),
        (
            _topp_hist0_fused,
            (rows, g),
            (
                logits,
                fstate,
                istate,
                hist0,
                below_mass,
                cutoff,
                counters,
                n,
                rs,
                cs,
                g,
                chunk_g,
                block,
                bins0,
            ),
            opts4,
        ),
        (
            _topp_compact_tile,
            (rows, cmp_g),
            (
                logits,
                fstate,
                istate,
                cand_buf,
                counters,
                above_mass,
                tile_above_cnt,
                tile_cand_cnt,
                n,
                rs,
                cs,
                cmp_g,
                cmp_block,
                capacity,
            ),
            opts4,
        ),
        (
            _topp_finish_cutoff,
            (rows,),
            (
                logits,
                fstate,
                istate,
                cand_buf,
                above_mass,
                tile_above_cnt,
                tile_cand_cnt,
                cutoff,
                n,
                rs,
                cs,
                cmp_g,
                cmp_chunk_g,
                cmp_block,
                capacity,
            ),
            opts4,
        ),
        (
            _topp_fallback_refine,
            (rows,),
            (
                logits,
                fstate,
                istate,
                cutoff,
                n,
                rs,
                cs,
                g,
                block,
            ),
            opts4,
        ),
        (
            _apply_cutoff,
            (rows, triton.cdiv(n, app_block)),
            (
                logits,
                cutoff,
                output,
                n,
                rs,
                cs,
                app_block,
            ),
            opts4,
        ),
    ]
    plan_key = (
        "topp-sorting-free-v4",
        torch.cuda.current_device(),
        rows,
        n,
        rs,
        cs,
        ps,
        str(logits.dtype),
        str(p.dtype),
    )
    size_bytes = zero_buf.numel() * zero_buf.element_size()
    commands = [
        (0, size_bytes, 1, 1, 0, 0, [zero_buf.data_ptr()]),
        *hg._batch(plan_key, tasks),
    ]
    hg._launch_batch(commands, device)
    return output


# ---------------------------------------------------------------------------
# Sorting-free exact TopK+TopP pipeline for small k (1 <= length <= 64, large N)
# Uses Pigeonhole Tile-Max lower bound: k-th largest tile max <= true k-th value.
# ---------------------------------------------------------------------------


@triton.jit
def _topk_tile_max_fused(
    X,
    K,
    TileMax,
    TLo,
    MaxS,
    Counters,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    KS: tl.constexpr,
    G: tl.constexpr,
    PAD_G: tl.constexpr,
    BLOCK: tl.constexpr,
    LENGTH: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    cols = g * BLOCK + tl.arange(0, BLOCK)
    valid = cols < N
    val = tl.load(
        X + row_i64 * RS + cols.to(tl.int64) * CS, mask=valid, other=-float("inf")
    ).to(tl.float32)
    s = _score(val)
    tmax = tl.max(tl.where(valid, s, 0), 0)
    tl.store(TileMax + row_i64 * G + g, tmax)

    tl.debug_barrier()
    old = tl.atomic_add(Counters + row_i64 * 4 + 0, 1, sem="acq_rel", scope="gpu")
    if old == G - 1:
        tl.debug_barrier()
        gg = tl.arange(0, PAD_G)
        t = tl.load(TileMax + row_i64 * G + gg, mask=gg < G, other=0)
        sorted_t = tl.sort(t, descending=True)
        k_row = tl.load(K + row * KS).to(tl.int32)
        k_clamped = tl.minimum(tl.maximum(k_row, 1), LENGTH)
        t_lo = tl.sum(tl.where(gg == (k_clamped - 1), sorted_t, 0), 0)
        tl.store(TLo + row, t_lo)
        tl.store(MaxS + row, tl.max(t, 0))


@triton.jit
def _topk_compact_finish_fused(
    X,
    P,
    K,
    TileMax,
    TLo,
    CandBuf,
    KeptCols,
    Status,
    Counters,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    PS: tl.constexpr,
    KS: tl.constexpr,
    HAS_P: tl.constexpr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
    SELECT: tl.constexpr,
    LENGTH: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    t_lo = tl.load(TLo + row)
    my_tmax = tl.load(TileMax + row_i64 * G + g)

    # Pigeonhole pruning: ~84% of tiles have my_tmax < t_lo and do zero X reads!
    if my_tmax >= t_lo:
        cols = g * BLOCK + tl.arange(0, BLOCK)
        valid = cols < N
        val = tl.load(
            X + row_i64 * RS + cols.to(tl.int64) * CS, mask=valid, other=-float("inf")
        ).to(tl.float32)
        s = _score(val)
        is_cand = valid & (s >= t_lo)
        cnt = tl.sum(is_cand.to(tl.int32), 0)
        if cnt > 0:
            prev_tot = tl.atomic_add(Counters + row_i64 * 4 + 2, cnt)
            if prev_tot < CAPACITY:
                pos = tl.atomic_add(
                    Counters + row_i64 * 4 + 3 + tl.zeros([BLOCK], dtype=tl.int32),
                    1,
                    mask=is_cand,
                )
                key = (s.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(
                    tl.uint64
                )
                tl.store(
                    CandBuf + row_i64 * CAPACITY + pos,
                    key,
                    mask=is_cand & (pos < CAPACITY),
                )

    tl.debug_barrier()
    old = tl.atomic_add(Counters + row_i64 * 4 + 1, 1, sem="acq_rel", scope="gpu")
    if old == G - 1:
        tl.debug_barrier()
        total_cand = tl.load(Counters + row_i64 * 4 + 2)
        if total_cand <= CAPACITY:
            lane = tl.arange(0, CAPACITY)
            valid_c = lane < total_cand
            keys = tl.load(CandBuf + row_i64 * CAPACITY + lane, mask=valid_c, other=0)
            ordered = tl.sort(keys, descending=True)
            k_row = tl.load(K + row * KS).to(tl.int32)
            k_lim = tl.minimum(tl.maximum(k_row, 1), LENGTH)
            keep = (lane < k_lim) & (lane < total_cand)
            if HAS_P:
                p_val = tl.load(P + row * PS).to(tl.float32)
                top_s = (tl.max(keys, 0) >> 32).to(tl.uint32)
                if (top_s >= 0xFF800000) | (top_s <= 0x007FFFFF):
                    keep &= lane == 0
                else:
                    row_max = _score_to_float(top_s)
                    ord_v = _score_to_float((ordered >> 32).to(tl.uint32))
                    w = tl.where(keep, tl.exp(ord_v - row_max), 0.0)
                    prob = w / tl.sum(w, 0)
                    excl = tl.cumsum(prob, 0) - prob
                    keep &= (excl <= p_val) | (lane == 0)
            col_ids = (0xFFFFFFFF - (ordered & 0xFFFFFFFF)).to(tl.int32)
            out_cols = tl.where(keep, col_ids, -1)
            tl.store(
                KeptCols + row_i64 * SELECT + lane,
                out_cols,
                mask=lane < SELECT,
            )
            tl.store(Status + row, tl.full((), _STATE_DONE, tl.uint32))
        else:
            tl.store(Status + row, tl.full((), _STATE_OVERFLOW, tl.uint32))


@triton.jit
def _topk_fallback_refine(
    X,
    P,
    K,
    TileMax,
    TLo,
    MaxS,
    CandBuf,
    KeptCols,
    Status,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    PS: tl.constexpr,
    KS: tl.constexpr,
    HAS_P: tl.constexpr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
    SELECT: tl.constexpr,
    LENGTH: tl.constexpr,
):
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    st = tl.load(Status + row)
    if st != _STATE_OVERFLOW:
        return

    k_row = tl.load(K + row * KS).to(tl.int32)
    k_lim = tl.minimum(tl.maximum(k_row, 1), LENGTH)
    lo_s = tl.load(TLo + row)
    hi_s = tl.load(MaxS + row)

    # Exact 32-bit binary search for k-th largest score t_k:
    # smallest t such that count(s > t) < k_lim
    for _ in range(32):
        if lo_s < hi_s:
            mid = lo_s + ((hi_s - lo_s) >> 1)
            cnt_gt = tl.full((), 0, tl.int32)
            for g in range(G):
                if tl.load(TileMax + row_i64 * G + g) > mid:
                    cols = g * BLOCK + tl.arange(0, BLOCK)
                    valid = cols < N
                    val = tl.load(
                        X + row_i64 * RS + cols.to(tl.int64) * CS,
                        mask=valid,
                        other=-float("inf"),
                    ).to(tl.float32)
                    cnt_gt += tl.sum((valid & (_score(val) > mid)).to(tl.int32), 0)
            if cnt_gt < k_lim:
                hi_s = mid
            else:
                lo_s = mid + 1

    t_k = lo_s
    # Count strictly greater elements to know how many ties at t_k to take
    cnt_gt = tl.full((), 0, tl.int32)
    for g in range(G):
        if tl.load(TileMax + row_i64 * G + g) > t_k:
            cols = g * BLOCK + tl.arange(0, BLOCK)
            valid = cols < N
            val = tl.load(
                X + row_i64 * RS + cols.to(tl.int64) * CS,
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            cnt_gt += tl.sum((valid & (_score(val) > t_k)).to(tl.int32), 0)

    ties_need = tl.maximum(k_lim - cnt_gt, 0)
    # Compact exact k_lim keys into CandBuf[row, :k_lim] (in ascending col order for ties!)
    written_gt = tl.full((), 0, tl.int32)
    written_eq = tl.full((), 0, tl.int32)
    for g in range(G):
        if tl.load(TileMax + row_i64 * G + g) >= t_k:
            cols = g * BLOCK + tl.arange(0, BLOCK)
            valid = cols < N
            val = tl.load(
                X + row_i64 * RS + cols.to(tl.int64) * CS,
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            s = _score(val)
            is_gt = valid & (s > t_k)
            is_eq = valid & (s == t_k)
            c_gt = tl.sum(is_gt.to(tl.int32), 0)
            c_eq = tl.sum(is_eq.to(tl.int32), 0)
            key = (s.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(
                tl.uint64
            )
            if c_gt > 0:
                pos_gt = written_gt + tl.cumsum(is_gt.to(tl.int32), 0) - 1
                tl.store(
                    CandBuf + row_i64 * CAPACITY + pos_gt,
                    key,
                    mask=is_gt & (pos_gt < k_lim),
                )
                written_gt += c_gt
            if (c_eq > 0) & (written_eq < ties_need):
                eq_idx = written_eq + tl.cumsum(is_eq.to(tl.int32), 0) - 1
                take_eq = is_eq & (eq_idx < ties_need)
                pos_eq = cnt_gt + eq_idx
                tl.store(
                    CandBuf + row_i64 * CAPACITY + pos_eq,
                    key,
                    mask=take_eq & (pos_eq < k_lim),
                )
                written_eq += c_eq

    tl.debug_barrier()
    lane = tl.arange(0, SELECT)
    valid_k = lane < k_lim
    keys = tl.load(CandBuf + row_i64 * CAPACITY + lane, mask=valid_k, other=0)
    ordered = tl.sort(keys, descending=True)
    keep = valid_k
    if HAS_P:
        p_val = tl.load(P + row * PS).to(tl.float32)
        top_s = (tl.max(keys, 0) >> 32).to(tl.uint32)
        if (top_s >= 0xFF800000) | (top_s <= 0x007FFFFF):
            keep &= lane == 0
        else:
            row_max = _score_to_float(top_s)
            ord_v = _score_to_float((ordered >> 32).to(tl.uint32))
            w = tl.where(keep, tl.exp(ord_v - row_max), 0.0)
            prob = w / tl.sum(w, 0)
            excl = tl.cumsum(prob, 0) - prob
            keep &= (excl <= p_val) | (lane == 0)
    col_ids = (0xFFFFFFFF - (ordered & 0xFFFFFFFF)).to(tl.int32)
    out_cols = tl.where(keep, col_ids, -1)
    tl.store(KeptCols + row_i64 * SELECT + lane, out_cols)


@triton.jit
def _topk_fill_scatter(
    X,
    KeptCols,
    Y,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    SELECT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    start = blk * BLOCK
    cols = start + tl.arange(0, BLOCK)
    tl.store(Y + row_i64 * N + cols, -float("inf"), mask=cols < N)
    tl.debug_barrier()
    kc = tl.load(KeptCols + row_i64 * SELECT + tl.arange(0, SELECT))
    owned = (kc >= start) & (kc < start + BLOCK)
    if tl.max(owned.to(tl.int32), 0) != 0:
        safe_kc = tl.where(owned, kc, 0).to(tl.int64)
        vals = tl.load(X + row_i64 * RS + safe_kc * CS, mask=owned, other=0)
        tl.store(Y + row_i64 * N + safe_kc, vals, mask=owned)


def _top_k_small_pigeonhole(logits, p, k, length, output):
    rows, n = logits.shape
    rs, cs = logits.stride(0), logits.stride(1)
    ps = p.stride(0) if p is not None else 0
    ks = k.stride(0)
    p_arg = p if p is not None else logits
    device = logits.device

    block = 1024 if n <= 262144 else 2048
    g = triton.cdiv(n, block)
    pad_g = triton.next_power_of_2(g)
    select = triton.next_power_of_2(length)
    capacity = max(256, 4 * select)
    out_block = 2048 if rows >= 16 else 1024

    tile_max = torch.empty((rows, g), dtype=torch.uint32, device=device)
    t_lo = torch.empty((rows,), dtype=torch.uint32, device=device)
    max_s = torch.empty((rows,), dtype=torch.uint32, device=device)
    cand_buf = torch.empty((rows, capacity), dtype=torch.uint64, device=device)
    kept_cols = torch.empty((rows, select), dtype=torch.int32, device=device)
    status = torch.empty((rows,), dtype=torch.uint32, device=device)
    counters = torch.empty((rows, 4), dtype=torch.int32, device=device)

    opts4 = hg._launch_options(num_warps=4)
    tasks = [
        (
            _topk_tile_max_fused,
            (rows, g),
            (
                logits,
                k,
                tile_max,
                t_lo,
                max_s,
                counters,
                n,
                rs,
                cs,
                ks,
                g,
                pad_g,
                block,
                length,
            ),
            opts4,
        ),
        (
            _topk_compact_finish_fused,
            (rows, g),
            (
                logits,
                p_arg,
                k,
                tile_max,
                t_lo,
                cand_buf,
                kept_cols,
                status,
                counters,
                n,
                rs,
                cs,
                ps,
                ks,
                p is not None,
                g,
                block,
                capacity,
                select,
                length,
            ),
            opts4,
        ),
        (
            _topk_fallback_refine,
            (rows,),
            (
                logits,
                p_arg,
                k,
                tile_max,
                t_lo,
                max_s,
                cand_buf,
                kept_cols,
                status,
                n,
                rs,
                cs,
                ps,
                ks,
                p is not None,
                g,
                block,
                capacity,
                select,
                length,
            ),
            opts4,
        ),
        (
            _topk_fill_scatter,
            (rows, triton.cdiv(n, out_block)),
            (
                logits,
                kept_cols,
                output,
                n,
                rs,
                cs,
                select,
                out_block,
            ),
            opts4,
        ),
    ]
    plan_key = (
        "topk-pigeonhole-v1",
        torch.cuda.current_device(),
        rows,
        n,
        rs,
        cs,
        ps,
        ks,
        p is not None,
        length,
        str(logits.dtype),
        str(p.dtype) if p is not None else "none",
        str(k.dtype),
    )
    size_bytes = counters.numel() * counters.element_size()
    commands = [
        (0, size_bytes, 1, 1, 0, 0, [counters.data_ptr()]),
        *hg._batch(plan_key, tasks),
    ]
    hg._launch_batch(commands, device)
    return output


# ---------------------------------------------------------------------------
# Sorting-free exact TopK(+TopP) pipeline for 1 <= length <= 2048, N > 4096
# 1-pass linear histogram + compact + in-register 32-bit snap binary search.
# Smooth across all k up to 2048 (no 1023/1024 cliff, no tl.sort on >1024).
# ---------------------------------------------------------------------------
# State layout per row:
#   fstate[row, 4] (float32): [row_max, row_min, inv_span, p_val]
#   istate[row, 8] (uint32):
#     0: status (_STATE_*)
#     1: max_score
#     2: min_score
#     3: lo_score (compact lower bound)
#     4: k_lim (row k)
#     5: fin_cnt (total finite elements in row)
#     6: fallback_lo_s
#     7: fallback_hi_s
#   zero_buf (single hipMemsetAsync):
#     counters[rows, 4] (int32): [minmax_arr, hist_arr, total_cand, write_pos]
#     hist[rows, BINS] (int32)


@triton.jit
def _topk_med_minmax_fused(
    X,
    P,
    K,
    TileMaxKey,
    TileMaxVal,
    TileMinVal,
    TileFinCnt,
    FState,
    IState,
    Cutoff,
    Counters,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    PS: tl.constexpr,
    KS: tl.constexpr,
    HAS_P: tl.constexpr,
    G: tl.constexpr,
    CHUNK_G: tl.constexpr,
    BLOCK: tl.constexpr,
    LENGTH: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    cols = g * BLOCK + tl.arange(0, BLOCK)
    valid = cols < N
    val = tl.load(
        X + row_i64 * RS + cols.to(tl.int64) * CS, mask=valid, other=-float("inf")
    ).to(tl.float32)

    is_nan = valid & (val != val)
    is_posinf = valid & (val == float("inf"))
    is_finite = valid & (val > -float("inf")) & (val < float("inf"))

    fmax = tl.max(tl.where(is_finite, val, -float("inf")), 0)
    fmin = tl.min(tl.where(is_finite, val, float("inf")), 0)
    fcnt = tl.sum(is_finite.to(tl.int32), 0)

    if tl.max((is_nan | is_posinf).to(tl.int32), 0) != 0:
        s = _score(val)
        k = tl.where(
            valid,
            (s.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(tl.uint64),
            0,
        )
        max_key = tl.max(k, 0)
    else:
        best_col = tl.min(tl.where(valid & (val == fmax), cols, N), 0)
        max_key = (_score(fmax).to(tl.uint64) << 32) | (
            0xFFFFFFFF - best_col.to(tl.uint32)
        ).to(tl.uint64)

    off = row_i64 * G + g
    tl.store(TileMaxKey + off, max_key)
    tl.store(TileMaxVal + off, fmax)
    tl.store(TileMinVal + off, fmin)
    tl.store(TileFinCnt + off, fcnt)

    tl.debug_barrier()
    old = tl.atomic_add(Counters + row_i64 * 4 + 0, 1, sem="acq_rel", scope="gpu")
    if old == G - 1:
        tl.debug_barrier()
        max_k = tl.full((), 0, tl.uint64)
        rmax = tl.full((), -float("inf"), tl.float32)
        rmin = tl.full((), float("inf"), tl.float32)
        tot_fin = tl.full((), 0, tl.int32)
        for start in range(0, G, CHUNK_G):
            gg = start + tl.arange(0, CHUNK_G)
            vg = gg < G
            o = row_i64 * G + gg
            max_k = tl.maximum(
                max_k, tl.max(tl.load(TileMaxKey + o, mask=vg, other=0), 0)
            )
            rmax = tl.maximum(
                rmax, tl.max(tl.load(TileMaxVal + o, mask=vg, other=-float("inf")), 0)
            )
            rmin = tl.minimum(
                rmin, tl.min(tl.load(TileMinVal + o, mask=vg, other=float("inf")), 0)
            )
            tot_fin += tl.sum(tl.load(TileFinCnt + o, mask=vg, other=0), 0)

        k_row = tl.load(K + row * KS).to(tl.int32)
        k_lim = tl.minimum(tl.maximum(k_row, 1), LENGTH)
        p_val = (
            tl.load(P + row * PS).to(tl.float32)
            if HAS_P
            else tl.full((), 1.0, tl.float32)
        )
        max_sc = (max_k >> 32).to(tl.uint32)
        min_sc = _score(rmin)

        status = tl.full((), _STATE_ACTIVE, tl.uint32)
        lo_sc = min_sc
        fb_lo = min_sc
        fb_hi = max_sc
        inv_span = tl.full((), 0.0, tl.float32)

        if max_sc <= 0x007FFFFF:
            # All -inf: output is all -inf regardless of k/p
            tl.store(Cutoff + row, max_k)
            status = tl.full((), _STATE_DONE, tl.uint32)
        elif max_sc >= 0xFF800000:
            # Contains NaN or +inf
            if HAS_P:
                tl.store(Cutoff + row, max_k)
                status = tl.full((), _STATE_DONE, tl.uint32)
            else:
                status = tl.full((), _STATE_OVERFLOW, tl.uint32)
                fb_lo = tl.full((), 0, tl.uint32)
                fb_hi = tl.full((), 0xFFFFFFFF, tl.uint32)
        elif HAS_P and ((p_val <= 0.0) | (p_val != p_val)):
            tl.store(Cutoff + row, max_k)
            status = tl.full((), _STATE_DONE, tl.uint32)
        elif k_lim == 1:
            tl.store(Cutoff + row, max_k)
            status = tl.full((), _STATE_DONE, tl.uint32)
        elif tot_fin <= k_lim:
            # Every finite element is inside top-k!
            if not HAS_P:
                tl.store(Cutoff + row, tl.full((), 0x00800000, tl.uint64) << 32)
                status = tl.full((), _STATE_DONE, tl.uint32)
            else:
                lo_sc = tl.full((), 0x00800000, tl.uint32)
                status = tl.full((), _STATE_READY_COMPACT, tl.uint32)
        else:
            span = rmax - rmin
            if span <= 0.0:
                status = tl.full((), _STATE_OVERFLOW, tl.uint32)
                fb_lo = max_sc
                fb_hi = max_sc
            else:
                eff_span = span * 1.0001 + 1e-3
                inv_span = 1.0 / eff_span
                status = tl.full((), _STATE_ACTIVE, tl.uint32)

        fb = row_i64 * 4
        ib = row_i64 * 8
        tl.store(FState + fb + 0, rmax)
        tl.store(FState + fb + 1, rmin)
        tl.store(FState + fb + 2, inv_span)
        tl.store(FState + fb + 3, p_val)

        tl.store(IState + ib + 0, status)
        tl.store(IState + ib + 1, max_sc)
        tl.store(IState + ib + 2, min_sc)
        tl.store(IState + ib + 3, lo_sc)
        tl.store(IState + ib + 4, k_lim.to(tl.uint32))
        tl.store(IState + ib + 5, tot_fin.to(tl.uint32))
        tl.store(IState + ib + 6, fb_lo)
        tl.store(IState + ib + 7, fb_hi)


@triton.jit
def _topk_med_hist_fused(
    X,
    FState,
    IState,
    Hist,
    Counters,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
    BINS: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    ib = row_i64 * 8
    status = tl.load(IState + ib + 0)
    if status != _STATE_ACTIVE:
        return

    fb = row_i64 * 4
    rmax = tl.load(FState + fb + 0)
    inv_span = tl.load(FState + fb + 2)

    cols = g * BLOCK + tl.arange(0, BLOCK)
    valid = cols < N
    val = tl.load(
        X + row_i64 * RS + cols.to(tl.int64) * CS, mask=valid, other=-float("inf")
    ).to(tl.float32)
    is_finite = valid & (val > -float("inf"))
    d = rmax - val
    b = (d * (BINS * inv_span)).to(tl.int32)
    b = tl.minimum(tl.maximum(b, 0), BINS - 1)
    h = tl.histogram(b, BINS, mask=is_finite)
    bins = tl.arange(0, BINS)
    tl.atomic_add(Hist + row_i64 * BINS + bins, h)

    tl.debug_barrier()
    old = tl.atomic_add(Counters + row_i64 * 4 + 1, 1, sem="acq_rel", scope="gpu")
    if old == G - 1:
        tl.debug_barrier()
        k_lim = tl.load(IState + ib + 4).to(tl.int32)
        min_sc = tl.load(IState + ib + 2)
        max_sc = tl.load(IState + ib + 1)

        hist = tl.load(Hist + row_i64 * BINS + bins)
        cs = tl.cumsum(hist, 0)
        b_k = tl.min(tl.where(cs >= k_lim, bins, BINS), 0)
        b_k = tl.minimum(b_k, BINS - 1)

        # Conservative lower score bound for bin b_k (2-ULP safety margin)
        hi_d_bk = (b_k.to(tl.float32) + 1.0) / (BINS * inv_span)
        lo_val = rmax - hi_d_bk
        lo_sc = _score(lo_val)
        lo_sc = tl.where(lo_sc > 0x00800002, lo_sc - 2, 0x00800000)
        lo_sc = tl.maximum(lo_sc, min_sc)
        lo_sc = tl.minimum(lo_sc, max_sc)

        tl.store(IState + ib + 3, lo_sc)
        tl.store(IState + ib + 0, tl.full((), _STATE_READY_COMPACT, tl.uint32))


@triton.jit
def _topk_med_compact_tile(
    X,
    IState,
    CandBuf,
    Counters,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    ib = row_i64 * 8
    status = tl.load(IState + ib + 0)
    if status != _STATE_READY_COMPACT:
        return

    lo_sc = tl.load(IState + ib + 3)
    cols = g * BLOCK + tl.arange(0, BLOCK)
    valid = cols < N
    val = tl.load(
        X + row_i64 * RS + cols.to(tl.int64) * CS, mask=valid, other=-float("inf")
    ).to(tl.float32)
    s = _score(val)
    is_cand = valid & (s >= lo_sc) & (s <= 0xFF7FFFFF)
    cnt = tl.sum(is_cand.to(tl.int32), 0)
    if cnt > 0:
        prev_tot = tl.atomic_add(Counters + row_i64 * 4 + 2, cnt)
        if prev_tot < CAPACITY:
            pos = tl.atomic_add(
                Counters + row_i64 * 4 + 3 + tl.zeros([BLOCK], dtype=tl.int32),
                1,
                mask=is_cand,
            )
            key = (s.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(
                tl.uint64
            )
            tl.store(
                CandBuf + row_i64 * CAPACITY + pos,
                key,
                mask=is_cand & (pos < CAPACITY),
            )


@triton.jit
def _topk_med_finish_cutoff(
    FState,
    IState,
    CandBuf,
    Counters,
    Cutoff,
    N: tl.constexpr,
    HAS_P: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    ib = row_i64 * 8
    status = tl.load(IState + ib + 0)
    if status != _STATE_READY_COMPACT:
        return

    total_cand = tl.load(Counters + row_i64 * 4 + 2)
    k_lim = tl.load(IState + ib + 4).to(tl.int32)
    fin_cnt = tl.load(IState + ib + 5).to(tl.int32)
    min_sc = tl.load(IState + ib + 2)
    max_sc = tl.load(IState + ib + 1)
    eff_k = tl.minimum(k_lim, fin_cnt)

    if (total_cand > CAPACITY) | (total_cand < eff_k):
        tl.store(IState + ib + 6, min_sc)
        tl.store(IState + ib + 7, max_sc)
        tl.store(IState + ib + 0, tl.full((), _STATE_OVERFLOW, tl.uint32))
        return

    lane = tl.arange(0, CAPACITY)
    valid_c = lane < total_cand
    keys = tl.load(CandBuf + row_i64 * CAPACITY + lane, mask=valid_c, other=0)
    s = (keys >> 32).to(tl.uint32)

    # Step 1: exact k-th largest key k_cutoff (in-register 32-bit snap binary search)
    if total_cand == eff_k:
        k_cutoff = tl.min(tl.where(valid_c, keys, 0xFFFFFFFFFFFFFFFF), 0)
    else:
        lo_s = tl.min(tl.where(valid_c, s, 0xFFFFFFFF), 0)
        hi_s = tl.max(tl.where(valid_c, s, 0), 0)

        for _ in range(8):
            if lo_s < hi_s:
                lo_v = _score_to_float(lo_s)
                hi_v = _score_to_float(hi_s)
                mid_s = _score(0.5 * (lo_v + hi_v))
                if (mid_s >= lo_s) & (mid_s < hi_s):
                    cnt_gt = tl.sum((valid_c & (s > mid_s)).to(tl.int32), 0)
                    if cnt_gt < eff_k:
                        hi_s = mid_s
                    else:
                        lo_s = mid_s + 1

        if lo_s < hi_s:
            in_r = valid_c & (s >= lo_s) & (s <= hi_s)
            s_min = tl.min(tl.where(in_r, s, 0xFFFFFFFF), 0)
            s_max = tl.max(tl.where(in_r, s, 0), 0)
            if s_min > s_max:
                hi_s = lo_s
            else:
                lo_s = s_min
                hi_s = s_max

        while lo_s < hi_s:
            mid = lo_s + ((hi_s - lo_s) >> 1)
            cnt_gt = tl.sum((valid_c & (s > mid)).to(tl.int32), 0)
            if cnt_gt < eff_k:
                hi_s = mid
            else:
                lo_s = mid + 1
            if lo_s < hi_s:
                in_r = valid_c & (s >= lo_s) & (s <= hi_s)
                s_min = tl.min(tl.where(in_r, s, 0xFFFFFFFF), 0)
                s_max = tl.max(tl.where(in_r, s, 0), 0)
                if s_min > s_max:
                    hi_s = lo_s
                else:
                    lo_s = s_min
                    hi_s = s_max

        t_k = lo_s
        cnt_gt = tl.sum((valid_c & (s > t_k)).to(tl.int32), 0)
        ties_need = eff_k - cnt_gt
        is_eq_k = valid_c & (s == t_k)
        c_eq_k = tl.sum(is_eq_k.to(tl.int32), 0)
        if ties_need >= c_eq_k:
            k_cutoff = t_k.to(tl.uint64) << 32
        elif ties_need <= 0:
            k_cutoff = (t_k.to(tl.uint64) + 1) << 32
        elif c_eq_k == 1:
            k_cutoff = tl.min(tl.where(is_eq_k, keys, 0xFFFFFFFFFFFFFFFF), 0)
        else:
            cols_c = (0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(tl.int32)
            c_lo = tl.min(tl.where(is_eq_k, cols_c, N), 0)
            c_hi = tl.max(tl.where(is_eq_k, cols_c, 0), 0)
            while c_lo < c_hi:
                c_mid = (c_lo + c_hi) >> 1
                cnt_le = tl.sum((is_eq_k & (cols_c <= c_mid)).to(tl.int32), 0)
                if cnt_le >= ties_need:
                    c_hi = c_mid
                else:
                    c_lo = c_mid + 1
            k_cutoff = (t_k.to(tl.uint64) << 32) | (0xFFFFFFFF - c_lo.to(tl.uint32)).to(
                tl.uint64
            )

    if not HAS_P:
        tl.store(Cutoff + row, k_cutoff)
        tl.store(IState + ib + 0, tl.full((), _STATE_DONE, tl.uint32))
        return

    # Step 2: exact Top-P cutoff over the exact top-k subset (in_topk)
    fb = row_i64 * 4
    rmax = tl.load(FState + fb + 0)
    p_val = tl.load(FState + fb + 3)
    if p_val >= 1.0:
        tl.store(Cutoff + row, k_cutoff)
        tl.store(IState + ib + 0, tl.full((), _STATE_DONE, tl.uint32))
        return

    in_topk = valid_c & (keys >= k_cutoff)
    v = _score_to_float(s)
    w = tl.where(in_topk, tl.exp(v - rmax), 0.0)
    denom = tl.sum(w, 0)

    lo_s = tl.min(tl.where(in_topk, s, 0xFFFFFFFF), 0)
    hi_s = tl.max(tl.where(in_topk, s, 0), 0)

    for _ in range(8):
        if lo_s < hi_s:
            lo_v = _score_to_float(lo_s)
            hi_v = _score_to_float(hi_s)
            mid_s = _score(0.5 * (lo_v + hi_v))
            if (mid_s >= lo_s) & (mid_s < hi_s):
                m_gt = tl.sum(tl.where(in_topk & (s > mid_s), w, 0.0), 0)
                if m_gt / denom <= p_val:
                    hi_s = mid_s
                else:
                    lo_s = mid_s + 1

    if lo_s < hi_s:
        in_r = in_topk & (s >= lo_s) & (s <= hi_s)
        s_min = tl.min(tl.where(in_r, s, 0xFFFFFFFF), 0)
        s_max = tl.max(tl.where(in_r, s, 0), 0)
        if s_min > s_max:
            hi_s = lo_s
        else:
            lo_s = s_min
            hi_s = s_max

    while lo_s < hi_s:
        mid = lo_s + ((hi_s - lo_s) >> 1)
        m_gt = tl.sum(tl.where(in_topk & (s > mid), w, 0.0), 0)
        if m_gt / denom <= p_val:
            hi_s = mid
        else:
            lo_s = mid + 1
        if lo_s < hi_s:
            in_r = in_topk & (s >= lo_s) & (s <= hi_s)
            s_min = tl.min(tl.where(in_r, s, 0xFFFFFFFF), 0)
            s_max = tl.max(tl.where(in_r, s, 0), 0)
            if s_min > s_max:
                hi_s = lo_s
            else:
                lo_s = s_min
                hi_s = s_max

    t_star = lo_s
    is_eq = in_topk & (s == t_star)
    c_eq = tl.sum(is_eq.to(tl.int32), 0)
    if c_eq == 0:
        p_cutoff = t_star.to(tl.uint64) << 32
    elif c_eq == 1:
        p_cutoff = tl.min(tl.where(is_eq, keys, 0xFFFFFFFFFFFFFFFF), 0)
    else:
        m_gt = tl.sum(tl.where(in_topk & (s > t_star), w, 0.0), 0)
        c_gt = tl.sum((in_topk & (s > t_star)).to(tl.int32), 0)
        w_eq = tl.exp(_score_to_float(t_star) - rmax)
        m_est = tl.where(
            w_eq > 0.0, ((p_val * denom - m_gt) / w_eq).to(tl.int32) + 1, c_eq
        )
        m = tl.minimum(tl.maximum(m_est, 0), c_eq)
        for _ in range(2):
            if m > 0:
                if (m_gt + (m - 1).to(tl.float32) * w_eq) / denom > p_val:
                    m -= 1
            if m < c_eq:
                if (m_gt + m.to(tl.float32) * w_eq) / denom <= p_val:
                    m += 1
        if (c_gt == 0) & (m < 1):
            m = tl.minimum(1, c_eq)
        if m <= 0:
            p_cutoff = (t_star.to(tl.uint64) + 1) << 32
        elif m >= c_eq:
            p_cutoff = t_star.to(tl.uint64) << 32
        else:
            cols_c = (0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(tl.int32)
            c_lo = tl.min(tl.where(is_eq, cols_c, N), 0)
            c_hi = tl.max(tl.where(is_eq, cols_c, 0), 0)
            while c_lo < c_hi:
                c_mid = (c_lo + c_hi) >> 1
                cnt_le = tl.sum((is_eq & (cols_c <= c_mid)).to(tl.int32), 0)
                if cnt_le >= m:
                    c_hi = c_mid
                else:
                    c_lo = c_mid + 1
            p_cutoff = (t_star.to(tl.uint64) << 32) | (
                0xFFFFFFFF - c_lo.to(tl.uint32)
            ).to(tl.uint64)

    tl.store(Cutoff + row, tl.maximum(k_cutoff, p_cutoff))
    tl.store(IState + ib + 0, tl.full((), _STATE_DONE, tl.uint32))


@triton.jit
def _topk_med_fallback_refine(
    X,
    FState,
    IState,
    Cutoff,
    N: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    HAS_P: tl.constexpr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    ib = row_i64 * 8
    status = tl.load(IState + ib + 0)
    if status != _STATE_OVERFLOW:
        return

    fb = row_i64 * 4
    rmax = tl.load(FState + fb + 0)
    p_val = tl.load(FState + fb + 3)
    k_lim = tl.load(IState + ib + 4).to(tl.int32)
    lo_s = tl.load(IState + ib + 6)
    hi_s = tl.load(IState + ib + 7)

    # Exact 32-bit binary search for k-th largest score t_k
    for _ in range(32):
        if lo_s < hi_s:
            mid = lo_s + ((hi_s - lo_s) >> 1)
            cnt_gt = tl.full((), 0, tl.int32)
            for g in range(G):
                cols = g * BLOCK + tl.arange(0, BLOCK)
                valid = cols < N
                val = tl.load(
                    X + row_i64 * RS + cols.to(tl.int64) * CS,
                    mask=valid,
                    other=-float("inf"),
                ).to(tl.float32)
                cnt_gt += tl.sum((valid & (_score(val) > mid)).to(tl.int32), 0)
            if cnt_gt < k_lim:
                hi_s = mid
            else:
                lo_s = mid + 1

    t_k = lo_s
    cnt_gt = tl.full((), 0, tl.int32)
    c_eq_k = tl.full((), 0, tl.int32)
    for g in range(G):
        cols = g * BLOCK + tl.arange(0, BLOCK)
        valid = cols < N
        val = tl.load(
            X + row_i64 * RS + cols.to(tl.int64) * CS,
            mask=valid,
            other=-float("inf"),
        ).to(tl.float32)
        sc = _score(val)
        cnt_gt += tl.sum((valid & (sc > t_k)).to(tl.int32), 0)
        c_eq_k += tl.sum((valid & (sc == t_k)).to(tl.int32), 0)

    ties_need = k_lim - cnt_gt
    if ties_need <= 0:
        k_cutoff = (t_k.to(tl.uint64) + 1) << 32
    elif ties_need >= c_eq_k:
        k_cutoff = t_k.to(tl.uint64) << 32
    else:
        target_idx = ties_need - 1
        seen = tl.full((), 0, tl.int32)
        col_star = tl.full((), 0, tl.int32)
        for g in range(G):
            cols = g * BLOCK + tl.arange(0, BLOCK)
            valid = cols < N
            val = tl.load(
                X + row_i64 * RS + cols.to(tl.int64) * CS,
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            is_eq = valid & (_score(val) == t_k)
            cg = tl.sum(is_eq.to(tl.int32), 0)
            if (seen <= target_idx) & (target_idx < seen + cg):
                eq_rank = seen + tl.cumsum(is_eq.to(tl.int32), 0) - 1
                col_star = tl.sum(tl.where(is_eq & (eq_rank == target_idx), cols, 0), 0)
            seen += cg
        k_cutoff = (t_k.to(tl.uint64) << 32) | (0xFFFFFFFF - col_star.to(tl.uint32)).to(
            tl.uint64
        )

    if (not HAS_P) | (p_val >= 1.0):
        tl.store(Cutoff + row, k_cutoff)
        return

    # Compute exact top-k softmax denominator
    denom = tl.full((), 0.0, tl.float32)
    for g in range(G):
        cols = g * BLOCK + tl.arange(0, BLOCK)
        valid = cols < N
        val = tl.load(
            X + row_i64 * RS + cols.to(tl.int64) * CS,
            mask=valid,
            other=-float("inf"),
        ).to(tl.float32)
        key = (_score(val).to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(
            tl.uint64
        )
        in_tk = valid & (key >= k_cutoff) & (val > -float("inf"))
        denom += tl.sum(tl.where(in_tk, tl.exp(val - rmax), 0.0), 0)

    p_lo = t_k
    p_hi = tl.load(IState + ib + 1)
    for _ in range(32):
        if p_lo < p_hi:
            mid = p_lo + ((p_hi - p_lo) >> 1)
            m_gt = tl.full((), 0.0, tl.float32)
            for g in range(G):
                cols = g * BLOCK + tl.arange(0, BLOCK)
                valid = cols < N
                val = tl.load(
                    X + row_i64 * RS + cols.to(tl.int64) * CS,
                    mask=valid,
                    other=-float("inf"),
                ).to(tl.float32)
                sc = _score(val)
                key = (sc.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(
                    tl.uint64
                )
                in_hi = valid & (key >= k_cutoff) & (sc > mid) & (sc <= 0xFF7FFFFF)
                m_gt += tl.sum(tl.where(in_hi, tl.exp(val - rmax), 0.0), 0)
            if m_gt / denom <= p_val:
                p_hi = mid
            else:
                p_lo = mid + 1

    t_p = p_lo
    m_gt = tl.full((), 0.0, tl.float32)
    c_gt = tl.full((), 0, tl.int32)
    c_eq = tl.full((), 0, tl.int32)
    for g in range(G):
        cols = g * BLOCK + tl.arange(0, BLOCK)
        valid = cols < N
        val = tl.load(
            X + row_i64 * RS + cols.to(tl.int64) * CS,
            mask=valid,
            other=-float("inf"),
        ).to(tl.float32)
        sc = _score(val)
        key = (sc.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(tl.uint64)
        in_tk = valid & (key >= k_cutoff)
        gt = in_tk & (sc > t_p) & (sc <= 0xFF7FFFFF)
        eq = in_tk & (sc == t_p)
        m_gt += tl.sum(tl.where(gt, tl.exp(val - rmax), 0.0), 0)
        c_gt += tl.sum(gt.to(tl.int32), 0)
        c_eq += tl.sum(eq.to(tl.int32), 0)

    if c_eq == 0:
        p_cutoff = t_p.to(tl.uint64) << 32
    else:
        w_eq = tl.exp(_score_to_float(t_p) - rmax)
        m_est = tl.where(
            w_eq > 0.0, ((p_val * denom - m_gt) / w_eq).to(tl.int32) + 1, c_eq
        )
        m = tl.minimum(tl.maximum(m_est, 0), c_eq)
        for _ in range(2):
            if m > 0:
                if (m_gt + (m - 1).to(tl.float32) * w_eq) / denom > p_val:
                    m -= 1
            if m < c_eq:
                if (m_gt + m.to(tl.float32) * w_eq) / denom <= p_val:
                    m += 1
        if (c_gt == 0) & (m < 1):
            m = tl.minimum(1, c_eq)
        if m <= 0:
            p_cutoff = (t_p.to(tl.uint64) + 1) << 32
        elif m >= c_eq:
            p_cutoff = t_p.to(tl.uint64) << 32
        else:
            target_idx = m - 1
            seen = tl.full((), 0, tl.int32)
            col_star = tl.full((), 0, tl.int32)
            for g in range(G):
                cols = g * BLOCK + tl.arange(0, BLOCK)
                valid = cols < N
                val = tl.load(
                    X + row_i64 * RS + cols.to(tl.int64) * CS,
                    mask=valid,
                    other=-float("inf"),
                ).to(tl.float32)
                sc = _score(val)
                key = (sc.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint32)).to(
                    tl.uint64
                )
                is_eq = valid & (key >= k_cutoff) & (sc == t_p)
                cg = tl.sum(is_eq.to(tl.int32), 0)
                if (seen <= target_idx) & (target_idx < seen + cg):
                    eq_rank = seen + tl.cumsum(is_eq.to(tl.int32), 0) - 1
                    col_star = tl.sum(
                        tl.where(is_eq & (eq_rank == target_idx), cols, 0), 0
                    )
                seen += cg
            p_cutoff = (t_p.to(tl.uint64) << 32) | (
                0xFFFFFFFF - col_star.to(tl.uint32)
            ).to(tl.uint64)

    tl.store(Cutoff + row, tl.maximum(k_cutoff, p_cutoff))


def _top_k_medium_hist(logits, p, k, length, output):
    rows, n = logits.shape
    rs, cs = logits.stride(0), logits.stride(1)
    ps = p.stride(0) if p is not None else 0
    ks = k.stride(0)
    p_arg = p if p is not None else logits
    device = logits.device

    if rows <= 8 and n >= 32768:
        block = 2048
        bins = 512
    else:
        block = 4096
        bins = 256
    g = triton.cdiv(n, block)
    chunk_g = min(32, triton.next_power_of_2(g))

    if length <= 512:
        capacity = 1024
    elif length <= 1536:
        capacity = 2048
    else:
        capacity = 4096

    cmp_block = 2048
    cmp_g = triton.cdiv(n, cmp_block)
    app_block = 2048 if rows >= 16 else 1024

    tile_max_key = torch.empty((rows, g), dtype=torch.uint64, device=device)
    tile_max_val = torch.empty((rows, g), dtype=torch.float32, device=device)
    tile_min_val = torch.empty((rows, g), dtype=torch.float32, device=device)
    tile_fin_cnt = torch.empty((rows, g), dtype=torch.int32, device=device)
    fstate = torch.empty((rows, 4), dtype=torch.float32, device=device)
    istate = torch.empty((rows, 8), dtype=torch.uint32, device=device)
    cutoff = torch.empty((rows,), dtype=torch.uint64, device=device)
    cand_buf = torch.empty((rows, capacity), dtype=torch.uint64, device=device)

    zero_buf = torch.empty((rows * (4 + bins),), dtype=torch.int32, device=device)
    counters = zero_buf[: rows * 4]
    hist = zero_buf[rows * 4 :]

    opts4 = hg._launch_options(num_warps=4)
    tasks = [
        (
            _topk_med_minmax_fused,
            (rows, g),
            (
                logits,
                p_arg,
                k,
                tile_max_key,
                tile_max_val,
                tile_min_val,
                tile_fin_cnt,
                fstate,
                istate,
                cutoff,
                counters,
                n,
                rs,
                cs,
                ps,
                ks,
                p is not None,
                g,
                chunk_g,
                block,
                length,
            ),
            opts4,
        ),
        (
            _topk_med_hist_fused,
            (rows, g),
            (
                logits,
                fstate,
                istate,
                hist,
                counters,
                n,
                rs,
                cs,
                g,
                block,
                bins,
            ),
            opts4,
        ),
        (
            _topk_med_compact_tile,
            (rows, cmp_g),
            (
                logits,
                istate,
                cand_buf,
                counters,
                n,
                rs,
                cs,
                cmp_block,
                capacity,
            ),
            opts4,
        ),
        (
            _topk_med_finish_cutoff,
            (rows,),
            (
                fstate,
                istate,
                cand_buf,
                counters,
                cutoff,
                n,
                p is not None,
                capacity,
            ),
            opts4,
        ),
        (
            _topk_med_fallback_refine,
            (rows,),
            (
                logits,
                fstate,
                istate,
                cutoff,
                n,
                rs,
                cs,
                p is not None,
                g,
                block,
            ),
            opts4,
        ),
        (
            _apply_cutoff,
            (rows, triton.cdiv(n, app_block)),
            (
                logits,
                cutoff,
                output,
                n,
                rs,
                cs,
                app_block,
            ),
            opts4,
        ),
    ]
    plan_key = (
        "topk-med-hist-v1",
        torch.cuda.current_device(),
        rows,
        n,
        rs,
        cs,
        ps,
        ks,
        p is not None,
        length,
        capacity,
        str(logits.dtype),
        str(p.dtype) if p is not None else "none",
        str(k.dtype),
    )
    size_bytes = zero_buf.numel() * zero_buf.element_size()
    commands = [
        (0, size_bytes, 1, 1, 0, 0, [zero_buf.data_ptr()]),
        *hg._batch(plan_key, tasks),
    ]
    hg._launch_batch(commands, device)
    return output


def _top_k_top_p(
    logits,
    p=None,
    k=None,
    *,
    topk_len_override=None,
    p_is_one_override=None,
    fused=True,
):
    if p is None and k is None:
        raise ValueError("p and k cannot both be None")
    if logits.ndim != 2:
        raise ValueError("logits must be 2D [batch, vocab]")
    if logits.device.type != "cuda" or logits.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise NotImplementedError("HCU filtering supports FP16/BF16/FP32 device logits")
    rows, n = logits.shape
    if n == 0:
        raise ValueError("vocab dimension must be non-empty")
    for name, value in [("p", p), ("k", k)]:
        if value is not None and (
            value.shape != (rows,) or value.device != logits.device
        ):
            raise ValueError(f"{name} must have shape [batch] on the logits device")
    if k is not None and k.dtype not in (torch.int32, torch.int64):
        raise ValueError("k must use int32 or int64")
    if p is not None and not p.is_floating_point():
        raise ValueError("p must be floating point")
    if k is None and topk_len_override not in (None, n):
        raise ValueError("p-only filtering requires topk_len_override == vocab_size")
    output = torch.empty((rows, n), dtype=logits.dtype, device=logits.device)
    if rows == 0:
        return output
    with torch.cuda.device(logits.device):
        if n == 1 or (k is None and p_is_one_override is True):
            _copy_logits[(rows, triton.cdiv(n, 1024))](
                logits, output, n, logits.stride(0), logits.stride(1), 1024
            )
            return output
        if fused and k is None:
            return _top_p_sorting_free(logits, p, output)
        length = (
            n
            if k is None
            else (
                _k_extent(k, n) if topk_len_override is None else int(topk_len_override)
            )
        )
        if not (1 <= length <= min(2048, n) or length == n):
            raise ValueError(
                "topk_len_override must be in [1, 2048] or equal vocab_size"
            )
        if fused and k is not None:
            if n <= 4096:
                block = triton.next_power_of_2(n)
                num_warps = 16 if block >= 4096 else (8 if block >= 2048 else 4)
                p_arg = p if p is not None else logits
                ps = p.stride(0) if p is not None else 0
                _whole_row_top_k_top_p[(rows,)](
                    logits,
                    p_arg,
                    k,
                    output,
                    n,
                    logits.stride(0),
                    logits.stride(1),
                    ps,
                    k.stride(0),
                    p is not None,
                    True,
                    block,
                    rows,
                    triton.next_power_of_2(rows),
                    num_warps=num_warps,
                    num_stages=1,
                )
                return output
            if 1 <= length <= 64 and n >= max(8192, length * 2048):
                return _top_k_small_pigeonhole(logits, p, k, length, output)
            if 1 <= length <= 2048:
                return _top_k_medium_hist(logits, p, k, length, output)
        x = logits
        if logits.dtype != torch.float32 or logits.stride(1) != 1:
            x = torch.empty((rows, n), dtype=torch.float32, device=logits.device)
            _pack_logits[(rows, triton.cdiv(n, 1024))](
                logits, x, n, logits.stride(0), logits.stride(1), 1024
            )
        values, indices = hg._hygon_optimized_topk(x, length)
        p_arg = p if p is not None else logits
        k_arg = k if k is not None else logits
        ps = p.stride(0) if p is not None else 0
        ks = k.stride(0) if k is not None else 0
        if fused and length <= 1024:
            _filter_scatter[(rows, triton.cdiv(n, 1024))](
                values,
                indices,
                p_arg,
                k_arg,
                output,
                n,
                length,
                ps,
                ks,
                p is not None,
                k is not None,
                triton.next_power_of_2(length),
                1024,
                rows,
                triton.next_power_of_2(rows),
                num_warps=4,
                num_stages=1,
            )
        else:
            cutoff = torch.empty((rows,), dtype=torch.uint64, device=logits.device)
            _cutoff[(rows,)](
                values,
                indices,
                p_arg,
                k_arg,
                cutoff,
                length,
                ps,
                ks,
                p is not None,
                k is not None,
                min(2048, triton.next_power_of_2(length)),
                rows,
                triton.next_power_of_2(rows),
                num_warps=4,
            )
            _apply_cutoff[(rows, triton.cdiv(n, 1024))](
                logits,
                cutoff,
                output,
                n,
                logits.stride(0),
                logits.stride(1),
                1024,
                num_warps=4,
            )
    return output


def top_k_top_p(
    logits, p=None, k=None, *, topk_len_override=None, p_is_one_override=None
):
    """Preserve original logits at the selected positions; return independent output."""
    logger.debug("GEMS_HYGON TOP_K_TOP_P")
    return _top_k_top_p(
        logits,
        p,
        k,
        topk_len_override=topk_len_override,
        p_is_one_override=p_is_one_override,
    )


def top_k_top_p_split(
    logits, p=None, k=None, *, topk_len_override=None, p_is_one_override=None
):
    """Frozen split baseline used only by this task's tests and benchmarks."""
    return _top_k_top_p(
        logits,
        p,
        k,
        topk_len_override=topk_len_override,
        p_is_one_override=p_is_one_override,
        fused=False,
    )
