# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""SM90 score-only FlashTopK prefill selection."""

import logging

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

from flaggems_vllm.ops.cooperative_topk import (
    _masked_histogram,
    _memory_interval,
    _ordered_key,
    _radix_digit,
)

logger = logging.getLogger(__name__)

K = tl.constexpr(2048)
BINS = tl.constexpr(256)
_HAS_TLE_SCAN = tl.constexpr(tle is not None and hasattr(tle, "cumsum"))
_HAS_TLE_LOCAL = tl.constexpr(tle is not None and hasattr(tle, "gpu"))


@triton.jit
def _coarse(key):
    # Compress the sign, exponent and three high mantissa bits into a
    # monotone bucket. Saturating either tail only widens the exact band.
    positive = key >= 0x80000000
    magnitude = tl.where(positive, key, ~key) & 0x7FFFFFFF
    window = (magnitude >> 20).to(tl.int32) - (120 * 8 - 1)
    digit = tl.minimum(tl.maximum(window, 0), 126)
    return tl.where(
        key == 0xFFFFFFFF, 255, tl.where(positive, 128 + digit, 127 - digit)
    )


@triton.jit
def _starting_shift(delta):
    return tl.where(
        delta >> 24 != 0,
        24,
        tl.where(delta >> 16 != 0, 16, tl.where(delta >> 8 != 0, 8, 0)),
    )


@triton.jit
def _next(histogram, rank):
    digit, rank = _radix_digit(histogram, rank)
    size = tl.sum(tl.where(tl.arange(0, BINS) == digit, histogram, 0), 0)
    return digit, rank, size


@triton.jit
def _refine(keys, live, rank):
    lo = tl.min(tl.where(live, keys, 0xFFFFFFFF), 0)
    hi = tl.max(tl.where(live, keys, 0), 0)
    shift = _starting_shift(lo ^ hi)
    prefix = lo & (tl.full((), 0xFFFFFF00, tl.uint32) << shift).to(tl.uint32)
    if lo == hi:
        prefix = lo
    else:
        while shift >= 0:
            digits = ((keys >> shift) & 255).to(tl.int32)
            hist = _masked_histogram(digits, live, BINS)
            digit, rank, size = _next(hist, rank)
            prefix = prefix | (digit << shift)
            live &= digits == digit
            shift = tl.where(size == rank, -8, shift - 8)
    return prefix, rank


@triton.jit
def _refine_compact(keys, band, rank, size, CAP: tl.constexpr):
    position = tl.where(band, tl.cumsum(band.to(tl.int32), 0) - 1, 0)
    scratch = tle.gpu.alloc((CAP,), tl.uint32, nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(scratch, (position,)), keys, band)
    slot = tl.arange(0, CAP)
    compact = tl.load(tle.gpu.local_ptr(scratch, (slot,)), slot < size, other=0)
    ordered = tl.sort(compact, descending=True)
    cutoff = tl.max(tl.where(slot == rank - 1, ordered, 0), 0)
    greater = tl.sum(((slot < size) & (compact > cutoff)).to(tl.int32), 0)
    return cutoff, rank - greater


@triton.jit
def _private_coarse_hist(key, valid, lanes, COPIES: tl.constexpr):
    # Padding separates a hot digit's private counters across shared banks.
    slots: tl.constexpr = 512 * COPIES
    scratch = tle.gpu.alloc(
        (slots,),
        tl.int32,
        init_value=tl.full((slots,), 0, tl.int32),
        nv_mma_shared_layout=False,
    )
    at = key + (lanes & (COPIES - 1)) * 257
    ptr = tle.gpu.local_ptr(scratch, (at,))
    tl.atomic_add(ptr, 1, valid, sem="relaxed", scope="cta")
    lane = tl.arange(0, 256 * COPIES)
    src = lane + lane // 256
    counts = tl.load(tle.gpu.local_ptr(scratch, (src,)))
    return tl.sum(tl.reshape(counts, (COPIES, 256)), 0)


@triton.jit
def _short(
    S,
    L,
    O,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), WIDTH)
    o = O + row.to(tl.int64) * OUT_STRIDE
    if length <= K:
        short_ids = tl.arange(0, K)
        tl.store(o + short_ids, tl.where(short_ids < length, short_ids, -1))
    else:
        ids = tl.arange(0, BLOCK)
        valid = ids < length
        values = tl.load(S + row.to(tl.int64) * STRIDE + ids, valid, 0)
        keys = _ordered_key(values)
        if length - K <= 4:
            # The complement is tiny. Remove lowest keys, dropping the
            # largest local ID first for equal keys.
            use = valid
            for _ in range(0, length - K):
                bottom = tl.min(tl.where(use, keys, 0xFFFFFFFF), 0)
                drop_id = tl.max(tl.where(use & (keys == bottom), ids, -1), 0)
                use &= ids != drop_id
        else:
            digit = _coarse(keys)
            if _HAS_TLE_LOCAL:
                hist = _private_coarse_hist(digit, valid, ids, 4)
            else:
                hist = _masked_histogram(digit, valid, BINS)
            bucket, rank, size = _next(hist, K)
            band = valid & (digit == bucket)
            above = valid & (digit > bucket)
            if rank != size:
                if _HAS_TLE_LOCAL and size <= BINS:
                    key, rank = _refine_compact(keys, band, rank, size, BINS)
                else:
                    key, rank = _refine(keys, band, rank)
                eq = band & (keys == key)
                if _HAS_TLE_LOCAL and tl.sum(eq.to(tl.int32), 0) <= rank:
                    band &= keys >= key
                else:
                    eq_rank = tl.cumsum(eq.to(tl.int32), 0)
                    band &= (keys > key) | (eq & (eq_rank <= rank))
            use = above | band
        dest = tl.cumsum(use.to(tl.int32), 0) - 1
        tl.store(o + dest, ids, use)


@triton.jit
def _choose(
    L,
    H,
    M,
    P,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    META_FIELDS: tl.constexpr = 3,
    PART_FIELDS: tl.constexpr = 2,
):
    row = tl.program_id(0)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), WIDTH)
    if length > K:
        part = tl.arange(0, BLOCK)
        digit = tl.arange(0, BINS)
        live = part * TILE < length
        h = tl.load(
            H + (row.to(tl.int64) * TILES + part[:, None]) * BINS + digit[None, :],
            live[:, None],
            0,
        ).to(tl.int32)
        cnt = tl.sum(h, 0)
        bucket, rank, size = _next(cnt, K)
        meta = M + row * META_FIELDS
        tl.store(meta, bucket)
        tl.store(meta + 1, rank)
        tl.store(meta + 2, size)
        high = tl.sum(tl.where(digit[None, :] > bucket, h, 0), 1)
        band = tl.sum(tl.where(digit[None, :] == bucket, h, 0), 1)
        offs = P + (row.to(tl.int64) * TILES + part) * PART_FIELDS
        if _HAS_TLE_SCAN:
            high_prefix, _ = tle.cumsum(high, axis=0)
            band_prefix, _ = tle.cumsum(band, axis=0)
        else:
            high_prefix = tl.cumsum(high, 0) - high
            band_prefix = tl.cumsum(band, 0) - band
        tl.store(offs, high_prefix, live)
        tl.store(offs + 1, band_prefix, live)


@triton.jit
def _threshold_split_search(key, live, rank):
    low = tl.min(tl.where(live, key, 0xFFFFFFFF), 0)
    high = tl.max(tl.where(live, key, 0), 0)
    split = tl.arange(0, 4).to(tl.uint32)
    while low < high:
        span = high - low
        offset = (span >> 2) * split + (((span & 3) * split + 3) >> 2)
        pivot = low + offset
        counts = tl.sum(
            (live[:, None] & (key[:, None] >= pivot[None, :])).to(tl.int32), 0
        )
        enough = counts >= rank
        new_low = tl.max(tl.where(enough, pivot, low), 0)
        new_high = tl.min(tl.where(enough, high, pivot - 1), 0)
        low, high = new_low, new_high
    above = tl.sum((live & (key > low)).to(tl.int32), 0)
    return low, rank - above


@triton.jit
def _prefix_offsets(
    C,
    P,
    M,
    size,
    rank,
    row,
    length,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
    BAND: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    u = tl.arange(0, BLOCK)
    live = u < size
    key = tl.load(C + row.to(tl.int64) * BAND + u, live, 0)
    threshold, ties = _threshold_split_search(key, live, rank)
    eq = live & (key == threshold)
    part = tl.arange(0, PARTS)
    active = part * TILE < length
    off = P + (row.to(tl.int64) * TILES + part) * 4
    before = tl.load(off + 1, active, 0)
    at = tl.maximum(before - 1, 0)
    partial_tie = tl.sum(eq.to(tl.int32), 0) > ties
    if partial_tie:
        rr = tl.cumsum(eq.to(tl.int32), 0)
        keep = live & ((key > threshold) | (eq & (rr <= ties)))
        before_ties = tl.gather(rr, at, axis=0)
        tl.store(off + 3, tl.where(before > 0, before_ties, 0), active)
    else:
        keep = live & (key >= threshold)
        ties = 2147483647
    picked = tl.cumsum(keep.to(tl.int32), 0)
    picked_before = tl.gather(picked, at, axis=0)
    tl.store(M + 3, threshold.to(tl.int32, bitcast=True))
    tl.store(M + 4, ties)
    tl.store(off + 2, tl.where(before > 0, picked_before, 0), active)


@triton.jit
def _digit(key, shift, base):
    step = key >> tl.maximum(shift, 0)
    delta = tl.where(step > base, step - base, 0)
    scaled = tl.minimum(delta, 255).to(tl.int32)
    return tl.where(shift >= 0, scaled, _coarse(key))


@triton.jit
def _project_sample(S, length):
    sample = tl.arange(0, 32)
    position = ((2 * sample + 1) * length) // 64
    key = _ordered_key(tl.load(S + position))
    first = tl.min(key, 0)
    last = tl.max(key, 0)
    span = last - first
    high16 = tl.where(span >> 16 != 0, 16, 0)
    rest = span >> high16
    high8 = tl.where(rest >> 8 != 0, 8, 0)
    rest >>= high8
    high4 = tl.where(rest >> 4 != 0, 4, 0)
    rest >>= high4
    high2 = tl.where(rest >> 2 != 0, 2, 0)
    rest >>= high2
    high1 = tl.where(rest >> 1 != 0, 1, 0)
    shift = tl.maximum(high16 + high8 + high4 + high2 + high1 - 6, 0)
    first_bin = first >> shift
    base = tl.where(first_bin > 64, first_bin - 64, 0)
    shift = tl.where(span <= (1 << 20), shift, -1)
    return shift, base


@triton.jit
def _plan_projection(S, L, M, WIDTH: tl.constexpr, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), WIDTH)
    if length > K:
        shift, base = _project_sample(S + row.to(tl.int64) * STRIDE, length)
        tl.store(M + row * 7 + 5, shift)
        tl.store(M + row * 7 + 6, base.to(tl.int32, bitcast=True))


@triton.jit
def _tile_hist_projection(
    S,
    L,
    H,
    M,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
    PROJECT: tl.constexpr,
    INLINE_PROJECTION: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), WIDTH)
    start = tile * TILE
    if (length > K) & (start < length):
        source = S + row.to(tl.int64) * STRIDE
        if INLINE_PROJECTION:
            shift, base = _project_sample(source, length)
        elif PROJECT:
            shift = tl.load(M + row * 7 + 5)
            base = tl.load(M + row * 7 + 6).to(tl.uint32, bitcast=True)
        else:
            shift = tl.full((), -1, tl.int32)
            base = tl.full((), 0, tl.uint32)
        if (INLINE_PROJECTION or not PROJECT) and tile == 0:
            tl.store(M + row * 7 + 5, shift)
            tl.store(M + row * 7 + 6, base.to(tl.int32, bitcast=True))
        i = start + tl.arange(0, TILE)
        key = _ordered_key(tl.load(source + i, i < length, 0))
        digit = _digit(key, shift, base)
        counts = _masked_histogram(digit, i < length, BINS)
        tl.store(
            H + (row.to(tl.int64) * TILES + tile) * BINS + tl.arange(0, BINS),
            counts.to(tl.uint16),
        )


@triton.jit
def _collect_with_bounds(
    S,
    L,
    M,
    P,
    C,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
    BAND: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), WIDTH)
    start = tile * TILE
    if (length > K) & (start < length):
        meta = M + row * 7
        rank = tl.load(meta + 1)
        size = tl.load(meta + 2)
        if rank != size:
            bucket = tl.load(meta)
            shift = tl.load(meta + 5)
            base = tl.load(meta + 6).to(tl.uint32, bitcast=True)
            off = P + (row.to(tl.int64) * TILES + tile) * 4
            i = start + tl.arange(0, TILE)
            key = _ordered_key(
                tl.load(S + row.to(tl.int64) * STRIDE + i, i < length, 0)
            )
            live = (i < length) & (_digit(key, shift, base) == bucket)
            if size <= BAND:
                pos = tl.load(off + 1) + tl.cumsum(live.to(tl.int32), 0) - 1
                tl.store(C + row.to(tl.int64) * BAND + pos, key, live)
            else:
                lo = tl.min(tl.where(live, key, 0xFFFFFFFF), 0)
                hi = tl.max(tl.where(live, key, 0), 0)
                tl.store(off + 2, lo.to(tl.int32, bitcast=True))
                tl.store(off + 3, hi.to(tl.int32, bitcast=True))


@triton.jit
def _dense_bounds(
    S, length, bucket, rank, lo, hi, proj_shift, proj_base, TILE: tl.constexpr
):
    u = tl.arange(0, TILE)
    shift = _starting_shift(lo ^ hi)
    prefix_mask = (tl.full((), 0xFFFFFF00, tl.uint32) << shift).to(tl.uint32)
    prefix = lo & prefix_mask
    if hi == lo:
        prefix = lo
    else:
        while shift >= 0:
            total = tl.full((BINS,), 0, tl.int32)
            for start in range(0, length, TILE):
                i = start + u
                x = tl.load(S + i, i < length, 0)
                key = _ordered_key(x)
                band = (
                    (i < length)
                    & (_digit(key, proj_shift, proj_base) == bucket)
                    & ((key & prefix_mask) == prefix)
                )
                digits = ((key >> shift) & 255).to(tl.int32)
                total += _masked_histogram(digits, band, BINS)
            digit, rank, size = _next(total, rank)
            prefix |= digit << shift
            prefix_mask |= (255 << shift).to(tl.uint32)
            shift = tl.where(rank == size, -8, shift - 8)
    return prefix, rank


@triton.jit
def _resolve_with_bounds(
    S,
    L,
    M,
    P,
    C,
    O,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
    BAND: tl.constexpr,
    PARTS: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), WIDTH)
    if length > K:
        meta = M + row * 7
        rank = tl.load(meta + 1)
        size = tl.load(meta + 2)
        if rank != size:
            if size <= BAND:
                if size <= 256:
                    _prefix_offsets(
                        C,
                        P,
                        meta,
                        size,
                        rank,
                        row,
                        length,
                        TILES,
                        TILE,
                        BAND,
                        PARTS,
                        256,
                    )
                elif size <= 1024:
                    _prefix_offsets(
                        C,
                        P,
                        meta,
                        size,
                        rank,
                        row,
                        length,
                        TILES,
                        TILE,
                        BAND,
                        PARTS,
                        1024,
                    )
                elif size <= 2048:
                    _prefix_offsets(
                        C,
                        P,
                        meta,
                        size,
                        rank,
                        row,
                        length,
                        TILES,
                        TILE,
                        BAND,
                        PARTS,
                        2048,
                    )
                else:
                    _prefix_offsets(
                        C,
                        P,
                        meta,
                        size,
                        rank,
                        row,
                        length,
                        TILES,
                        TILE,
                        BAND,
                        PARTS,
                        BAND,
                    )
            else:
                part = tl.arange(0, PARTS)
                valid = part * TILE < length
                offsets = P + (row.to(tl.int64) * TILES + part) * 4
                lo = tl.min(
                    tl.load(offsets + 2, valid, -1).to(tl.uint32, bitcast=True), 0
                )
                hi = tl.max(
                    tl.load(offsets + 3, valid, 0).to(tl.uint32, bitcast=True), 0
                )
                if lo == hi:
                    # Tile band prefixes already give the required tie order.
                    tl.store(meta + 4, -1)
                else:
                    tl.store(meta + 4, -2)
                    bucket = tl.load(meta)
                    proj_shift = tl.load(meta + 5)
                    proj_base = tl.load(meta + 6).to(tl.uint32, bitcast=True)
                    row_score = S + row.to(tl.int64) * STRIDE
                    out = O + row.to(tl.int64) * OUT_STRIDE
                    threshold, ties = _dense_bounds(
                        row_score,
                        length,
                        bucket,
                        rank,
                        lo,
                        hi,
                        proj_shift,
                        proj_base,
                        TILE,
                    )
                    before_kept = 0
                    before_tied = 0
                    for start in range(0, length, TILE):
                        i = start + tl.arange(0, TILE)
                        x = tl.load(row_score + i, i < length, 0)
                        key = _ordered_key(x)
                        digit = _digit(key, proj_shift, proj_base)
                        band = (i < length) & (digit == bucket)
                        eq = band & (key == threshold)
                        ties_at = before_tied + tl.cumsum(eq.to(tl.int32), 0)
                        keep = ((i < length) & (digit > bucket)) | (
                            band & ((key > threshold) | (eq & (ties_at <= ties)))
                        )
                        pos = before_kept + tl.cumsum(keep.to(tl.int32), 0) - 1
                        tl.store(out + pos, i, keep)
                        before_kept += tl.sum(keep.to(tl.int32), 0)
                        before_tied += tl.sum(eq.to(tl.int32), 0)


@triton.jit
def _scatter_with_bounds(
    S,
    L,
    M,
    P,
    O,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
    BAND: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), WIDTH)
    start = tile * TILE
    out = O + row.to(tl.int64) * OUT_STRIDE
    if length <= K:
        if tile == 0:
            short_ids = tl.arange(0, K)
            tl.store(out + short_ids, tl.where(short_ids < length, short_ids, -1))
    elif start < length:
        meta = M + row * 7
        rank = tl.load(meta + 1)
        size = tl.load(meta + 2)
        equal_dense = False
        if (rank != size) & (size > BAND):
            equal_dense = tl.load(meta + 4) == -1
        if (rank == size) | (size <= BAND) | equal_dense:
            bucket = tl.load(meta)
            off = P + (row.to(tl.int64) * TILES + tile) * 4
            i = start + tl.arange(0, TILE)
            x = tl.load(S + row.to(tl.int64) * STRIDE + i, i < length, 0)
            key = _ordered_key(x)
            proj_shift = tl.load(meta + 5)
            proj_base = tl.load(meta + 6).to(tl.uint32, bitcast=True)
            digit = _digit(key, proj_shift, proj_base)
            high = (i < length) & (digit > bucket)
            band = (i < length) & (digit == bucket)
            count_before = tl.load(off)
            if rank == size:
                count_before += tl.load(off + 1)
            elif equal_dense:
                band_before = tl.load(off + 1)
                band_rank = band_before + tl.cumsum(band.to(tl.int32), 0)
                count_before += tl.minimum(band_before, rank)
                band &= band_rank <= rank
            else:
                count_before += tl.load(off + 2)
                threshold = tl.load(meta + 3).to(tl.uint32, bitcast=True)
                ties = tl.load(meta + 4)
                if ties == 2147483647:
                    band &= key >= threshold
                else:
                    eq = band & (key == threshold)
                    eq_pos = tl.load(off + 3) + tl.cumsum(eq.to(tl.int32), 0)
                    band &= (key > threshold) | (eq & (eq_pos <= ties))
            keep = high | band
            pos = count_before + tl.cumsum(keep.to(tl.int32), 0) - 1
            tl.store(out + pos, i, keep)


def _launch_ordered(scores, lengths, out, *, tile, workspace, band=4096):
    rows, width = scores.shape
    tiles = triton.cdiv(width, tile)
    grid = (tiles, rows)
    parts_block = triton.next_power_of_2(tiles)
    stride = scores.stride(0)
    shape = (width, stride, out.stride(0))
    hist, meta, parts, candidates = workspace
    # Replicating the short sample replaces a launch on small grids.
    inline_projection = rows <= 32
    if not inline_projection:
        _plan_projection[(rows,)](scores, lengths, meta, width, stride, num_warps=1)
    _tile_hist_projection[grid](
        scores,
        lengths,
        hist,
        meta,
        width,
        stride,
        tiles,
        tile,
        True,
        inline_projection,
        num_warps=4,
    )
    _choose[(rows,)](
        lengths,
        hist,
        meta,
        parts,
        width,
        tile,
        tiles,
        parts_block,
        7,
        4,
        num_warps=8,
    )
    _collect_with_bounds[grid](
        scores,
        lengths,
        meta,
        parts,
        candidates,
        width,
        stride,
        tiles,
        tile,
        band,
        num_warps=4,
    )
    _resolve_with_bounds[(rows,)](
        scores,
        lengths,
        meta,
        parts,
        candidates,
        out,
        *shape,
        tiles,
        tile,
        band,
        parts_block,
        num_warps=8,
    )
    _scatter_with_bounds[grid](
        scores,
        lengths,
        meta,
        parts,
        out,
        *shape,
        tiles,
        tile,
        band,
        num_warps=4,
    )


def flash_topk_prefill_select_sm90(scores, lengths, out, workspace):
    """Launch the score-only selector on the current SM90 stream."""
    logger.debug("GEMS_NVIDIA FLASH_TOPK_PREFILL_SELECT")

    from flaggems_vllm.ops.flash_topk import (
        TOP_K,
        _prefill_selector_tile,
        flash_topk_prefill_selector_workspace_specs,
    )

    if (
        scores.ndim != 2
        or scores.layout != torch.strided
        or scores.dtype != torch.float32
        or scores.stride(1) != 1
        or scores.stride(0) < scores.shape[1]
    ):
        raise ValueError("scores must be FP32 [rows, width] with contiguous columns")
    rows, width = scores.shape
    specs = flash_topk_prefill_selector_workspace_specs(rows, width)
    if (
        lengths.device != scores.device
        or lengths.dtype != torch.int32
        or lengths.shape != (rows,)
        or lengths.layout != torch.strided
        or not lengths.is_contiguous()
    ):
        raise ValueError("lengths must be contiguous INT32 [rows] on the score device")
    if (
        out.device != scores.device
        or out.dtype != torch.int32
        or out.shape != (rows, TOP_K)
        or out.layout != torch.strided
        or out.stride(1) != 1
        or out.stride(0) < TOP_K
    ):
        raise ValueError("out must be INT32 [rows, 2048] with contiguous columns")
    if workspace is not None and (
        not isinstance(workspace, (tuple, list)) or len(workspace) != len(specs)
    ):
        raise ValueError("invalid FlashTopK selector workspace")

    if workspace is not None:
        for buf, (shape, dtype) in zip(workspace, specs):
            if (
                buf.shape != shape
                or buf.dtype != dtype
                or buf.device != scores.device
                or buf.layout != torch.strided
                or not buf.is_contiguous()
            ):
                raise ValueError("invalid FlashTopK selector workspace tensor")

    occupied = [_memory_interval(scores), _memory_interval(lengths)]
    for buf in (out, *(workspace or ())):
        start, end = _memory_interval(buf)
        if any(start < right and left < end for left, right in occupied):
            raise ValueError("FlashTopK output and workspace cannot alias")
        occupied.append((start, end))

    if not rows:
        return out

    with torch.cuda.device(scores.device):
        if not specs:
            _short[(rows,)](
                scores,
                lengths,
                out,
                width,
                scores.stride(0),
                out.stride(0),
                triton.next_power_of_2(max(width, 1)),
                num_warps=8,
            )
            return out

        if workspace is None:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError(
                    "FlashTopK capture requires preallocated selector workspace"
                )
            workspace = tuple(
                torch.empty(shape, dtype=dtype, device=scores.device)
                for shape, dtype in specs
            )
        tile = _prefill_selector_tile(rows, width)
        _launch_ordered(scores, lengths, out, tile=tile, workspace=workspace)
    return out
