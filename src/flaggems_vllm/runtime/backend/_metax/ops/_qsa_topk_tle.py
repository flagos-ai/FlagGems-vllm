# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact adaptive radix selection with TLE shared-memory compaction.

A radix boundary bucket is retained in full while it fits the local sort.
Overfull buckets are refined to all 32 FP32 bits; exact ties use ascending IDs.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from flaggems_vllm.ops.grouped_topk import _pack_val_idx_fp32, _unpack_val_idx_fp32

logger = logging.getLogger(__name__)


@triton.jit
def _radix_topk(
    X,
    L,
    O,
    S: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    DIGIT: tl.constexpr,
    CAP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, B)
    q = tl.arange(0, CAP)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), N)
    if length <= K:
        tl.store(O + row * K + q, tl.where(q < length, q, -1), mask=q < K)
    else:
        v = tl.load(X + row * S + j, j < length, other=0.0)
        v = tl.where(v == 0.0, 0.0, v)
        v = tl.where(v != v, float("nan"), v)
        keys = _pack_val_idx_fp32(v, j)
        scores = (keys >> 32).to(tl.uint32)
        active = j < length
        need = tl.full((), K, tl.int32)
        threshold = tl.full((), 0, tl.uint32)
        count = length
        bins = tl.arange(0, 1 << DIGIT)
        step = 0
        while (count > CAP) & (step < triton.cdiv(32, DIGIT)):
            shift = tl.maximum(32 - DIGIT * (step + 1), 0)
            digit = ((scores >> shift) & ((1 << DIGIT) - 1)).to(tl.int32)
            hist = tl.histogram(digit, 1 << DIGIT, mask=active)
            above = tl.sum(hist, 0) - tl.cumsum(hist, 0)
            cut = tl.max(tl.where((above < need) & (above + hist >= need), bins, 0), 0)
            need -= tl.sum(tl.where(bins > cut, hist, 0), 0)
            count = K - need + tl.sum(tl.where(bins == cut, hist, 0), 0)
            threshold |= cut.to(tl.uint32) << shift
            active &= digit == cut
            step += 1
        if count <= CAP:
            take = (j < length) & (scores >= threshold)
        else:
            greater = (j < length) & (scores > threshold)
            equal = (j < length) & (scores == threshold)
            equal_rank = tl.cumsum(equal.to(tl.int32), 0)
            take = greater | (equal & (equal_rank <= need))
            count = K
        slot = tl.cumsum(take.to(tl.int32), 0) - 1
        buf = tle.gpu.alloc((CAP,), tl.uint64, nv_mma_shared_layout=False)
        ptr = tle.gpu.local_ptr(buf, (tl.minimum(tl.maximum(slot, 0), CAP - 1),))
        tl.store(ptr, keys, mask=take)
        tl.debug_barrier()
        packed = tl.load(tle.gpu.local_ptr(buf, (q,)), mask=q < count, other=0)
        packed = tl.sort(packed, descending=True)
        _, idx = _unpack_val_idx_fp32(packed)
        tl.store(O + row * K + q, idx.to(tl.int32), mask=q < K)


@triton.jit
def _score_key32(v, idx):
    v = tl.where(v == 0.0, 0.0, v)
    v = tl.where(v != v, float("nan"), v)
    return (_pack_val_idx_fp32(v, idx) >> 32).to(tl.uint32)


@triton.jit
def _fused_stream_topk(
    X,
    L,
    O,
    S: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    CAP: tl.constexpr,
    SAMPLE: tl.constexpr,
    B: tl.constexpr,
    PARTIAL: tl.constexpr = False,
    ONLY_WITHIN_WIDTH: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    raw_length = tl.load(L + row)
    if ONLY_WITHIN_WIDTH and raw_length > N:
        return
    length = tl.minimum(tl.maximum(raw_length, 0), N)
    q = tl.arange(0, CAP)
    if length <= K:
        tl.store(O + row * K + q, tl.where(q < length, q, -1), mask=q < K)
    elif length <= 1024:
        small_j = tl.arange(0, 1024)
        small_v = tl.load(X + row * S + small_j, mask=small_j < length, other=0.0)
        small_keys = _score_key32(small_v, small_j).to(tl.uint64) << 32 | (
            65535 - small_j
        ).to(tl.uint64)
        small_keys = tl.where(
            small_j < length, small_keys, tl.full((1024,), 0, tl.uint64)
        )
        if PARTIAL:
            partial_keys0 = tl.topk(small_keys, K)
            partial_ids0 = _unpack_val_idx_fp32(partial_keys0)[1]
            tl.store(O + row * K + tl.arange(0, K), partial_ids0.to(tl.int32))
        else:
            small_keys = tl.sort(small_keys, descending=True)
            small_ids = _unpack_val_idx_fp32(small_keys)[1]
            tl.store(O + row * K + small_j, small_ids.to(tl.int32), mask=small_j < K)
    else:
        if CAP == 1024:
            capacity = tl.full((), 1024, tl.int32)
        else:
            capacity = tl.where(length <= 8192, 1024, 2048)
        buffer = tle.gpu.alloc((CAP,), tl.int32, nv_mma_shared_layout=False)
        # Create TLE local pointers before the dynamic scan/retry loops.
        base = tle.gpu.local_ptr(buffer, (0,))
        sj = tl.arange(0, SAMPLE)
        sid = sj * length // SAMPLE
        sv = tl.load(X + row * S + sid)
        sk = tl.sort(_score_key32(sv, sid), descending=True)
        target = (K + capacity) // 2
        rank = tl.minimum(target * SAMPLE // length, SAMPLE - 1)
        pivot = tl.sum(tl.where(sj == rank, sk, 0), 0)
        j = tl.arange(0, TILE)
        attempt = 0
        running = True
        count = tl.full((), 0, tl.int32)
        while (attempt < 3) & running:
            count = tl.full((), 0, tl.int32)
            stop = tl.where(length == N, N // TILE, tl.cdiv(length, TILE))
            for start in range(stop):
                idx = start * TILE + j
                v = tl.load(X + row * S + idx, mask=idx < length, other=0.0)
                take = (idx < length) & (_score_key32(v, idx) >= pivot)
                local = tl.cumsum(take.to(tl.int32), 0) - 1
                pos = count + local
                tl.store(
                    base + tl.minimum(tl.maximum(pos, 0), CAP - 1),
                    idx,
                    mask=take & (pos < capacity),
                )
                count += tl.sum(take.to(tl.int32), 0)
            if N % TILE != 0:
                if length == N:
                    tj = tl.arange(0, triton.next_power_of_2(N % TILE))
                    ti = N // TILE * TILE + tj
                    tv = tl.load(X + row * S + ti, mask=ti < length, other=0.0)
                    tt = (ti < length) & (_score_key32(tv, ti) >= pivot)
                    tp = count + tl.cumsum(tt.to(tl.int32), 0) - 1
                    tl.store(
                        base + tl.minimum(tl.maximum(tp, 0), CAP - 1),
                        ti,
                        mask=tt & (tp < capacity),
                    )
                    count += tl.sum(tt.to(tl.int32), 0)
            tl.debug_barrier()
            # A full scan certifies that all top-K scores are retained.
            accepted = (count >= K) & (count <= capacity)
            delta = (target - count) * SAMPLE // length
            delta = tl.where(delta == 0, tl.where(count < K, 1, -1), delta)
            rank = tl.minimum(tl.maximum(rank + delta, 0), SAMPLE - 1)
            new_pivot = tl.sum(tl.where(sj == rank, sk, 0), 0)
            running = ~accepted & (new_pivot != pivot)
            pivot = new_pivot
            attempt += 1
        if (count >= K) & (count <= capacity):
            if length <= 8192:
                small_q = tl.arange(0, 1024)
                small_idx = tl.load(base + small_q, mask=small_q < count, other=0)
                small_v = tl.load(
                    X + row * S + small_idx, mask=small_q < count, other=0.0
                )
                small_keys = _score_key32(small_v, small_idx).to(tl.uint64) << 32 | (
                    65535 - small_idx
                ).to(tl.uint64)
                small_keys = tl.where(
                    small_q < count, small_keys, tl.full((1024,), 0, tl.uint64)
                )
                if PARTIAL:
                    partial_keys1 = tl.topk(small_keys, K)
                    partial_ids1 = _unpack_val_idx_fp32(partial_keys1)[1]
                    tl.store(O + row * K + tl.arange(0, K), partial_ids1.to(tl.int32))
                else:
                    small_keys = tl.sort(small_keys, descending=True)
                    small_ids = _unpack_val_idx_fp32(small_keys)[1]
                    tl.store(
                        O + row * K + small_q, small_ids.to(tl.int32), mask=small_q < K
                    )
            else:
                long_idx = tl.load(base + q, mask=q < count, other=0)
                long_v = tl.load(X + row * S + long_idx, mask=q < count, other=0.0)
                long_keys = _score_key32(long_v, long_idx).to(tl.uint64) << 32 | (
                    65535 - long_idx
                ).to(tl.uint64)
                long_keys = tl.where(
                    q < count, long_keys, tl.full((CAP,), 0, tl.uint64)
                )
                if PARTIAL:
                    partial_keys2 = tl.topk(long_keys, K)
                    partial_ids2 = _unpack_val_idx_fp32(partial_keys2)[1]
                    tl.store(O + row * K + tl.arange(0, K), partial_ids2.to(tl.int32))
                else:
                    long_keys = tl.sort(long_keys, descending=True)
                    long_ids = _unpack_val_idx_fp32(long_keys)[1]
                    tl.store(O + row * K + q, long_ids.to(tl.int32), mask=q < K)
        elif (N > 8192) & (length <= 8192):
            _radix_topk(X, L, O, S, 8192, K, 8192, 8, 1024)
        else:
            _radix_topk(X, L, O, S, N, K, B, 8, 1024)


@triton.jit
def _wide_topk_tiles(
    X,
    L,
    P,
    S: tl.constexpr,
    N: tl.constexpr,
    PARTS: tl.constexpr,
    TILE: tl.constexpr,
    K: tl.constexpr,
    CAP: tl.constexpr,
    SHORT_LIMIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    start = part * TILE
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), N)
    if length > max(K, SHORT_LIMIT) and start < length:
        j = tl.arange(0, TILE)
        idx = start + j
        valid = idx < length
        extent = tl.minimum(length - start, TILE)
        v = tl.load(X + row * S + idx, valid, other=0.0)
        v = tl.where(v == 0.0, 0.0, v)
        v = tl.where(v != v, float("nan"), v)
        # Keep the score ordering of the narrow implementation and use all
        # 32 low bits for the ascending index tie-break.
        raw = v.to(tl.uint32, bitcast=True)
        scores = tl.where((raw & 0x80000000) != 0, ~raw, raw | 0x80000000)
        packed = (scores.to(tl.uint64) << 32) | (~idx.to(tl.uint32)).to(tl.uint64)

        count = extent
        active = valid
        need = tl.full((), K, tl.int32)
        threshold = tl.full((), 0, tl.uint32)
        bins = tl.arange(0, 256)
        step = 0
        while (count > CAP) & (step < 4):
            shift = 24 - step * 8
            digit = ((scores >> shift) & 255).to(tl.int32)
            hist = tl.histogram(digit, 256, mask=active)
            above = tl.sum(hist, 0) - tl.cumsum(hist, 0)
            cut = tl.max(tl.where((above < need) & (above + hist >= need), bins, 0), 0)
            need -= tl.sum(tl.where(bins > cut, hist, 0), 0)
            count = K - need + tl.sum(tl.where(bins == cut, hist, 0), 0)
            threshold |= cut.to(tl.uint32) << shift
            active &= digit == cut
            step += 1
        if count <= CAP:
            take = valid & (scores >= threshold)
        else:
            equal = valid & (scores == threshold)
            equal_rank = tl.cumsum(equal.to(tl.int32), 0)
            take = (valid & (scores > threshold)) | (equal & (equal_rank <= need))
            count = K

        slot = tl.cumsum(take.to(tl.int32), 0) - 1
        shared = tle.gpu.alloc((CAP,), tl.uint64, nv_mma_shared_layout=False)
        ptr = tle.gpu.local_ptr(shared, (tl.minimum(tl.maximum(slot, 0), CAP - 1),))
        tl.store(ptr, packed, mask=take)
        tl.debug_barrier()
        q = tl.arange(0, CAP)
        chosen = tl.load(tle.gpu.local_ptr(shared, (q,)), mask=q < count, other=0)
        chosen = tl.sort(chosen, descending=True)
        tl.store(P + (row * PARTS + part) * K + q, chosen, mask=q < K)


@triton.jit
def _wide_topk_merge(
    P,
    L,
    O,
    N: tl.constexpr,
    K: tl.constexpr,
    INPUTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    GROUP: tl.constexpr,
    SPAN: tl.constexpr,
    FINAL: tl.constexpr,
    SHORT_LIMIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    first = group * GROUP
    j = tl.arange(0, GROUP * K)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), N)
    if SHORT_LIMIT and length <= SHORT_LIMIT:
        return
    if FINAL and length <= K:
        tl.store(O + row * K + j, tl.where(j < length, j, -1), mask=j < K)
    else:
        active = tl.cdiv(length, SPAN)
        if length > K and first < active:
            tile = first + j // K
            keys = tl.load(
                P + row * INPUTS * K + first * K + j,
                mask=(tile < INPUTS) & (tile < active),
                other=0,
            ).to(tl.uint64)
            keys = tl.sort(keys, descending=True)
            if FINAL:
                idx = (~keys.to(tl.uint32)).to(tl.int32)
                tl.store(O + row * K + j, idx, mask=j < K)
            else:
                tl.store(O + (row * OUTPUTS + group) * K + j, keys, mask=j < K)


def wide_ragged_topk(logits, lengths, output, k):
    """TLE tile selection followed by bounded exact merge levels."""
    rows, columns = logits.shape
    if not rows:
        return None
    # Each graph can contain both short and genuinely long requests.
    # Short rows use one bounded exact selector, independently of batch size.
    # Longer rows retain exact 32-bit index merging, selected on the device.
    short_limit = 8192
    if short_limit:
        _fused_stream_topk[(rows,)](
            logits,
            lengths,
            output,
            logits.stride(0),
            short_limit,
            k,
            4096,
            1024,
            1024,
            8192,
            PARTIAL=False,
            ONLY_WITHIN_WIDTH=True,
            num_warps=8,
        )
    tile, group = 4096, 4
    parts = triton.cdiv(columns, tile)
    current = torch.empty((rows, parts, k), device=logits.device, dtype=torch.int64)
    _wide_topk_tiles[(rows, parts)](
        logits,
        lengths,
        current,
        logits.stride(0),
        columns,
        parts,
        tile,
        k,
        1024,
        short_limit,
        num_warps=8,
    )
    span = tile
    while parts > group:
        next_parts = triton.cdiv(parts, group)
        target = torch.empty(
            (rows, next_parts, k), device=logits.device, dtype=torch.int64
        )
        _wide_topk_merge[(rows, next_parts)](
            current,
            lengths,
            target,
            columns,
            k,
            parts,
            next_parts,
            group,
            span,
            False,
            short_limit,
            num_warps=8,
        )
        current = target
        parts = next_parts
        span *= group
    _wide_topk_merge[(rows, 1)](
        current,
        lengths,
        output,
        columns,
        k,
        parts,
        1,
        group,
        span,
        True,
        short_limit,
        num_warps=8,
    )
    return None
