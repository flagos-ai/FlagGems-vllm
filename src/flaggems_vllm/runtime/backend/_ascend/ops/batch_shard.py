# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Ascend batch-sharded sampling with fully initialized collective payloads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import get_element

try:
    from triton.language.extra.cann.extension import insert_slice
except ImportError:
    insert_slice = None

if TYPE_CHECKING:
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.sample.batch_shard import BatchShardMetadata
    from vllm.v1.worker.gpu.sample.output import SamplerOutput


@triton.jit
def _scalar_widen(src, dst, col):
    v0 = tl.load(src + col + 0).to(tl.int64)
    v1 = tl.load(src + col + 1).to(tl.int64)
    v2 = tl.load(src + col + 2).to(tl.int64)
    v3 = tl.load(src + col + 3).to(tl.int64)
    v4 = tl.load(src + col + 4).to(tl.int64)
    v5 = tl.load(src + col + 5).to(tl.int64)
    v6 = tl.load(src + col + 6).to(tl.int64)
    v7 = tl.load(src + col + 7).to(tl.int64)
    wide = tl.join(
        tl.join(tl.join(v0, v4), tl.join(v2, v6)),
        tl.join(tl.join(v1, v5), tl.join(v3, v7)),
    ).reshape(8)
    _lp_write_block(dst + col, wide, 8)


@triton.jit
def _pack_sampler_two_aligned_rows(dst, pairs, sampled, rejected):
    pair_input = tl.make_block_ptr(pairs, (2, 32), (33, 1), (0, 0), (2, 32), (1, 0))
    input_words = tl.load(pair_input)

    first_sampled = tl.load(sampled).to(tl.int64)
    # Reuse the sampled count as the UB seed. The loop replaces every lane.
    values = tl.join(first_sampled, first_sampled)
    values = tl.join(values, values).reshape(4)
    for _ in tl.static_range(5):
        values = tl.cat(values, values, can_reorder=True)
    values = values.reshape(2, 32, 2)

    for pair in tl.range(0, 32, loop_unroll_factor=8):
        first = get_element(input_words, (0, pair))
        second = get_element(input_words, (1, pair))
        x0 = first.to(tl.int32).to(tl.int64)
        x1 = first >> 32
        y0 = second.to(tl.int32).to(tl.int64)
        y1 = second >> 32
        values = insert_slice(
            values, x0[None, None, None], (0, pair, 0), (1, 1, 1), (1, 1, 1)
        )
        values = insert_slice(
            values, x1[None, None, None], (0, pair, 1), (1, 1, 1), (1, 1, 1)
        )
        values = insert_slice(
            values, y0[None, None, None], (1, pair, 0), (1, 1, 1), (1, 1, 1)
        )
        values = insert_slice(
            values, y1[None, None, None], (1, pair, 1), (1, 1, 1), (1, 1, 1)
        )

    # Skip the second row's first token to keep both input spans 8-byte aligned.
    prefix_out = tl.make_block_ptr(dst, (2, 64), (68, 1), (0, 0), (2, 64), (1, 0))
    tl.store(prefix_out, values.reshape(2, 64))

    # The omitted tokens straddle the two input rows and share one aligned word.
    split = tl.load(pairs + 32)
    first_last = split.to(tl.int32).to(tl.int64)
    second_first = split >> 32
    first_rejected = tl.load(rejected).to(tl.int64)
    middle = tl.join(
        tl.join(first_last, first_rejected), tl.join(first_sampled, second_first)
    )
    _lp_write_block(dst + 64, middle.reshape(4), 4)

    y_sampled = tl.load(sampled + 1).to(tl.int64)
    y_rejected = tl.load(rejected + 1).to(tl.int64)
    _lp_write_block(dst + 67 + 65, tl.join(y_sampled, y_rejected), 2)


@triton.jit
def _pack_sampler_output_ascend(
    send,
    send_words,
    tokens,
    token_stride,
    sampled,
    rejected,
    nans,
    cu,
    local_reqs,
    S: tl.constexpr,
    WORD_COPY: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    token_pairs=None,
):
    req = tl.program_id(0)
    if token_pairs is not None and S == 65 and K == 65 and WIDTH == 67 and nans is None:
        if tl.num_programs(0) == local_reqs and local_reqs % 2 == 0:
            head = 2 * req
            if head < local_reqs:
                _pack_sampler_two_aligned_rows(
                    send + head * WIDTH,
                    token_pairs + req * 65,
                    sampled + head,
                    rejected + head,
                )
            return
    dst_words = send_words + req * (2 * WIDTH)
    if sampled is not None and req < local_reqs:
        dst = send + req * WIDTH
        if S:
            src = tokens + req * token_stride
            if WORD_COPY:
                _copy_exact_words(dst_words, src, 2 * S)
            else:
                for chunk in range(S // 8):
                    _scalar_widen(src, dst, 8 * chunk)
                if S % 8 & 4:
                    col = S // 8 * 8
                    v0 = tl.load(src + col).to(tl.int64)
                    v1 = tl.load(src + col + 1).to(tl.int64)
                    v2 = tl.load(src + col + 2).to(tl.int64)
                    v3 = tl.load(src + col + 3).to(tl.int64)
                    values = tl.join(tl.join(v0, v2), tl.join(v1, v3)).reshape(4)
                    _lp_write_block(dst + col, values, 4)
                if S % 8 & 2:
                    col = S // 8 * 8 + (S % 8 & 4)
                    v0 = tl.load(src + col).to(tl.int64)
                    v1 = tl.load(src + col + 1).to(tl.int64)
                    _lp_write_block(dst + col, tl.join(v0, v1), 2)
                if S & 1:
                    tl.store(dst + S - 1, tl.load(src + S - 1).to(tl.int64))
        num_sampled = tl.load(sampled + req).to(tl.int64)
        num_rejected = tl.load(rejected + req).to(tl.int64)
        if K - S == 2:
            zero = tl.full((), 0, tl.int64)
            tail = tl.join(tl.join(zero, num_sampled), tl.join(zero, num_rejected))
            _lp_write_block(dst + S, tail.reshape(4), 4)
        else:
            for col in range(S, K):
                tl.store(dst + col, 0)
            if K <= 8:
                _lp_write_block(dst + K, tl.join(num_sampled, num_rejected), 2)
            else:
                tl.store(dst + K, num_sampled)
                tl.store(dst + K + 1, num_rejected)
        if nans is not None:
            start = tl.load(cu + req)
            end = tl.load(cu + req + 1)
            total = tl.full((), 0, tl.int64)
            for i in range(start, end):
                total += tl.load(nans + i).to(tl.int64)
            tl.store(dst + K + 2, total)
    else:
        for w in range(2 * WIDTH):
            tl.store(dst_words + w, 0)


@triton.jit
def _fp64_to_fp32_bits(lo, hi):
    # Round binary64 to nearest even using integer words, including subnormals.
    sign = hi & -2147483648
    exponent = (hi >> 20) & 2047
    fraction_hi = hi & 0xFFFFF
    payload = (fraction_hi << 3) | ((lo >> 29) & 7)
    head = payload | 0x800000
    tail = lo & 0x1FFFFFFF
    round_even = (tail > 0x10000000) | ((tail == 0x10000000) & ((head & 1) != 0))
    exp_normal = tl.minimum(253, tl.maximum(0, exponent - 897))
    normal = (exp_normal << 23) + head + round_even.to(tl.int32)
    shift = tl.maximum(1, tl.minimum(24, 897 - exponent))
    retained = head >> shift
    half = tl.full((), 1, tl.int32) << (shift - 1)
    remainder = head & ((half << 1) - 1)
    round_sub = (remainder > half) | (
        (remainder == half) & ((tail != 0) | ((retained & 1) != 0))
    )
    subnormal = retained + round_sub.to(tl.int32)
    rounded = tl.where(exponent >= 897, normal, tl.where(exponent >= 873, subnormal, 0))
    inf = 0x7F800000
    rounded = tl.where(exponent >= 1151, inf, rounded)
    nan = (exponent == 2047) & ((fraction_hi | lo) != 0)
    return sign | tl.where(nan, inf | 0x400000 | payload, rounded)


@triton.jit
def _load_lp_score(src, col, SCORE64: tl.constexpr, SCORE16: tl.constexpr):
    if SCORE64:
        return _fp64_to_fp32_bits(tl.load(src + 2 * col), tl.load(src + 2 * col + 1))
    values = tl.load(src + col)
    if SCORE16:
        raw = values.to(tl.int32) & 0xFFFF
        if SCORE16 == 2:  # bfloat16 has the same exponent width as FP32
            return raw << 16
        sign = (raw & 0x8000) << 16
        exponent = (raw >> 10) & 31
        mantissa = raw & 1023
        bits = ((exponent + 112) << 23) | (mantissa << 13)
        if exponent == 0:
            bits = 0
            if mantissa != 0:
                steps = 0
                while mantissa < 1024:
                    mantissa <<= 1
                    steps += 1
                bits = ((113 - steps) << 23) | ((mantissa & 1023) << 13)
        elif exponent == 31:
            bits = 0x7F800000 | (mantissa << 13)
        return sign | bits
    if values.dtype == tl.int32:
        return values
    return values.to(tl.float32).to(tl.int32, bitcast=True)


@triton.jit
def _load_lp_id(src, col, ID_WORDS: tl.constexpr):
    if ID_WORDS:
        return tl.load(src + 2 * col), tl.load(src + 2 * col + 1)
    lo = tl.load(src + col)
    return lo, lo >> 31


@triton.jit
def _lp_read_block(src, B: tl.constexpr):
    return tl.load(tl.make_block_ptr(src, (B,), (1,), (0,), (B,), (0,)))


@triton.jit
def _lp_write_block(dst, values, B: tl.constexpr):
    tl.store(tl.make_block_ptr(dst, (B,), (1,), (0,), (B,), (0,)), values)


@triton.jit
def _pack_lp_tile(
    id_out,
    score_out,
    src_ids,
    src_scores,
    offset,
    active,
    B: tl.constexpr,
    S: tl.constexpr,
    FULL_SRC: tl.constexpr,
    ID_WORDS: tl.constexpr,
    SCORE64: tl.constexpr,
    SCORE16: tl.constexpr,
):
    if ID_WORDS and SCORE16 and B >= 16:
        # Keep wide 16-bit rows vectorized, including a partially valid tile.
        # Source IDs use two int32 words per column.
        if active:
            if FULL_SRC:
                ids = _lp_read_block(src_ids + 2 * offset, 2 * B)
                raw = _lp_read_block(src_scores + offset, B)
            else:
                words = 2 * offset + tl.arange(0, 2 * B)
                cols = offset + tl.arange(0, B)
                ids = tl.load(src_ids + words, mask=words < 2 * S, other=0)
                raw = tl.load(src_scores + cols, mask=cols < S, other=0)
            if SCORE16 == 2:
                # BF16 occupies the high half of an FP32 word, including -0.
                score_bits = raw.to(tl.int32) << 16
            else:
                half = raw.to(tl.float16, bitcast=True)
                score_bits = half.to(tl.float32).to(tl.int32, bitcast=True)
            if not FULL_SRC:
                score_bits = tl.where(cols < S, score_bits, -8388608)  # FP32 -inf
        else:
            ids = tl.full((2 * B,), 0, tl.int32)
            score_bits = tl.full((B,), -8388608, tl.int32)
        _lp_write_block(id_out, ids, 2 * B)
        _lp_write_block(score_out, score_bits, B)
        return
    copied = 0
    if S:
        if active:
            if FULL_SRC or offset + B <= S:
                if B == 1:
                    lo, hi = _load_lp_id(src_ids, offset, ID_WORDS)
                    tl.store(id_out, lo)
                    tl.store(id_out + 1, hi)
                    tl.store(
                        score_out, _load_lp_score(src_scores, offset, SCORE64, SCORE16)
                    )
                else:
                    if ID_WORDS:
                        ids = _lp_read_block(src_ids + 2 * offset, 2 * B)
                        _lp_write_block(id_out, ids, 2 * B)
                    else:
                        for i in range(B):
                            lo, hi = _load_lp_id(src_ids, offset + i, False)
                            tl.store(id_out + 2 * i, lo)
                            tl.store(id_out + 2 * i + 1, hi)
                    if SCORE64 or SCORE16:
                        for i in range(B):
                            bits = _load_lp_score(
                                src_scores, offset + i, SCORE64, SCORE16
                            )
                            tl.store(score_out + i, bits)
                    else:
                        values = _lp_read_block(src_scores + offset, B)
                        if values.dtype == tl.int32:
                            bits = values
                        else:
                            bits = values.to(tl.float32).to(tl.int32, bitcast=True)
                        _lp_write_block(score_out, bits, B)
                copied = B
            elif not FULL_SRC:
                copied = tl.maximum(0, S - offset)
                for i in range(copied):
                    lo, hi = _load_lp_id(src_ids, offset + i, ID_WORDS)
                    tl.store(id_out + 2 * i, lo)
                    tl.store(id_out + 2 * i + 1, hi)
                    tl.store(
                        score_out + i,
                        _load_lp_score(src_scores, offset + i, SCORE64, SCORE16),
                    )
    if B == 1:
        if copied == 0:
            tl.store(id_out, 0)
            tl.store(id_out + 1, 0)
            tl.store(score_out, -8388608)  # FP32 -inf bits
    else:
        for i in range(copied, B):
            tl.store(id_out + 2 * i, 0)
            tl.store(id_out + 2 * i + 1, 0)
            tl.store(score_out + i, -8388608)


@triton.jit
def _fill_lp_seeded(dst, N: tl.constexpr, WORD: tl.constexpr):
    if N < 16:
        for i in tl.static_range(N):
            tl.store(dst + i, WORD)
    else:
        # This program owns the seed and all later words. Initialize the seed
        # before its exact load and copy it to disjoint output slices.
        for i in tl.static_range(8):
            tl.store(dst + i, WORD)
        values = _lp_read_block(dst, 8)
        PACKS: tl.constexpr = N // 8 - 1
        for shift in tl.static_range(0, 9):
            if (PACKS >> shift) & 1:
                offset = 8 * (1 + (PACKS & ((1 << shift) - 1)))
                _lp_write_block(dst + offset, values, 8 << shift)
            if (PACKS >> (shift + 1)) & 1 or PACKS >= 1 << (shift + 2):
                values = tl.cat(values, values, can_reorder=True)
        for i in tl.static_range(N // 8 * 8, N):
            tl.store(dst + i, WORD)


@triton.jit
def _fill_packed64(dst, N: tl.constexpr, WORD: tl.constexpr):
    value = tl.full((), WORD, tl.int64)
    if N & 1:
        tl.store(dst + N - 1, value)
    if N >= 2:
        values = tl.join(value, value)
        for shift in tl.static_range(1, 10):
            if (N >> shift) & 1:
                offset = (N >> (shift + 1)) << (shift + 1)
                _lp_write_block(dst + offset, values, 1 << shift)
            if N >= 1 << (shift + 1):
                if shift == 1:
                    values = tl.join(values, values).reshape(4)
                else:
                    values = tl.cat(values, values, can_reorder=True)


@triton.jit
def _fill_scores_packed64(dst, words, offset, N: tl.constexpr):
    if N and offset % 2 == 0:
        _fill_packed64(words + offset // 2, N // 2, -36028792732385280)
        if N & 1:
            tl.store(dst + offset + N - 1, -8388608)
    elif N:
        tl.store(dst + offset, -8388608)
        _fill_packed64(words + (offset + 1) // 2, (N - 1) // 2, -36028792732385280)
        if N % 2 == 0:
            tl.store(dst + offset + N - 1, -8388608)


@triton.jit
def _fill_packed64_dynamic(dst, length, WORD: tl.constexpr, MAX: tl.constexpr):
    value = tl.full((), WORD, tl.int64)
    if length & 1:
        tl.store(dst + length - 1, value)
    if MAX >= 2:
        values = tl.join(value, value)
        for shift in tl.static_range(1, 10):
            if MAX >= 1 << shift and length & (1 << shift):
                offset = (length >> (shift + 1)) << (shift + 1)
                _lp_write_block(dst + offset, values, 1 << shift)
            if MAX >= 1 << (shift + 1):
                if shift == 1:
                    values = tl.join(values, values).reshape(4)
                else:
                    values = tl.cat(values, values, can_reorder=True)


@triton.jit
def _fill_packed64_bounded(dst, length, WORD: tl.constexpr, BLOCK: tl.constexpr):
    if length > 0:
        value = tl.full((), WORD, tl.int64)
        values = tl.join(tl.join(value, value), tl.join(value, value)).reshape(4)
        for shift in tl.static_range(3, 12):
            if 1 << shift <= BLOCK:
                values = tl.cat(values, values, can_reorder=True)
        target = tl.make_block_ptr(dst, (length,), (1,), (0,), (BLOCK,), (0,))
        tl.store(target, values, boundary_check=(0,))


@triton.jit
def _fill_scores_packed64_dynamic(dst, pairs, offset, count, MAX: tl.constexpr):
    head = offset & 1
    paired = count - head
    if head:
        tl.store(dst + offset, -8388608)
    if paired & 1:
        tl.store(dst + offset + count - 1, -8388608)
    _fill_packed64_dynamic(
        pairs + ((offset + head) >> 1), paired >> 1, -36028792732385280, MAX // 2
    )


@triton.jit
def _copy_narrow_words(dst, src, N: tl.constexpr):
    # Overlap two full blocks to keep both transfers within the row.
    remainder: tl.constexpr = N & (N - 1)
    if remainder & (remainder - 1):
        for shift in tl.static_range(1, 8):
            if (1 << shift) < N and N < (2 << shift):
                tail = N - (1 << shift)
                _lp_write_block(dst, _lp_read_block(src, 1 << shift), 1 << shift)
                _lp_write_block(
                    dst + tail, _lp_read_block(src + tail, 1 << shift), 1 << shift
                )
    else:
        _copy_exact_words(dst, src, N)


@triton.jit
def _half_bits(raw, SCORE16: tl.constexpr):
    raw = raw.to(tl.int32) & 0xFFFF
    if SCORE16 == 2:
        return raw << 16
    sign = (raw & 0x8000) << 16
    exponent = (raw >> 10) & 31
    mantissa = raw & 1023
    if exponent == 0:
        bits = (mantissa.to(tl.float32) * 5.960464477539063e-8).to(
            tl.int32, bitcast=True
        )
    elif exponent == 31:
        bits = 0x7F800000 | (mantissa << 13)
    else:
        bits = ((exponent + 112) << 23) | (mantissa << 13)
    return sign | bits


@triton.jit
def _half_pair_from_raw(raw, SCORE16: tl.constexpr):
    first = _half_bits(raw, SCORE16).to(tl.uint32).to(tl.uint64)
    second = _half_bits(raw >> 16, SCORE16).to(tl.uint32).to(tl.uint64)
    return (first | (second << 32)).to(tl.int64)


@triton.jit
def _half_group_source64_values(
    raw_scores, source64, offset, source_count, SCORE16: tl.constexpr
):
    base = offset // 4
    shift = (offset & 3) * 16
    if shift == 0:
        first = tl.load(source64 + base).to(tl.uint64)
        second = tl.load(source64 + base + 1).to(tl.uint64)
    elif base + 2 < source_count // 4:
        a = tl.load(source64 + base).to(tl.uint64)
        b = tl.load(source64 + base + 1).to(tl.uint64)
        c = tl.load(source64 + base + 2).to(tl.uint64)
        first = (a >> shift) | (b << (64 - shift))
        second = (b >> shift) | (c << (64 - shift))
    else:
        # Rebuild all eight scores when the last 64-bit load would overread.
        first = tl.full((), 0, tl.uint64)
        second = tl.full((), 0, tl.uint64)
        for i in tl.static_range(4):
            first |= tl.load(raw_scores + offset + i).to(tl.uint16).to(tl.uint64) << (
                16 * i
            )
            second |= tl.load(raw_scores + offset + 4 + i).to(tl.uint16).to(
                tl.uint64
            ) << (16 * i)
    p0 = _half_pair_from_raw(first, SCORE16)
    p1 = _half_pair_from_raw(first >> 32, SCORE16)
    p2 = _half_pair_from_raw(second, SCORE16)
    p3 = _half_pair_from_raw(second >> 32, SCORE16)
    values = tl.join(tl.join(p0, p2), tl.join(p1, p3)).reshape(4)
    return values


@triton.jit
def _bf16_even_pair(words, index, HEAD: tl.constexpr):
    current = tl.load(words + index).to(tl.uint32).to(tl.uint64)
    if HEAD:
        next_word = tl.load(words + index + 1).to(tl.uint32).to(tl.uint64)
        return ((current & 0xFFFF0000) | ((next_word & 0xFFFF) << 48)).to(tl.int64)
    return (((current & 0xFFFF) << 16) | ((current & 0xFFFF0000) << 32)).to(tl.int64)


@triton.jit
def _copy_bf16_even_pairs(
    scores,
    pairs,
    offset,
    src,
    words,
    S: tl.constexpr,
    HEAD: tl.constexpr,
    FUSE_PADDING: tl.constexpr,
):
    if HEAD:
        tl.store(scores + offset, _load_lp_score(src, 0, False, 2))
    count: tl.constexpr = (S - HEAD) // 2
    dst = pairs + (offset + HEAD) // 2
    for group in tl.static_range(count // 4):
        base = 4 * group
        p0 = _bf16_even_pair(words, base, HEAD)
        p1 = _bf16_even_pair(words, base + 1, HEAD)
        p2 = _bf16_even_pair(words, base + 2, HEAD)
        p3 = _bf16_even_pair(words, base + 3, HEAD)
        packed = tl.join(tl.join(p0, p2), tl.join(p1, p3)).reshape(4)
        _lp_write_block(dst + base, packed, 4)
    if FUSE_PADDING:
        pad = tl.full((), -36028792732385280, tl.int64)
        if HEAD:
            last = tl.load(words + S // 2 - 1).to(tl.uint32) & 0xFFFF0000
            last_and_pad = (
                (pad.to(tl.uint64) & 0xFFFFFFFF00000000) | last.to(tl.uint64)
            ).to(tl.int64)
            _lp_write_block(dst + count, tl.join(last_and_pad, pad), 2)
        else:
            last = _bf16_even_pair(words, count - 1, 0)
            _lp_write_block(dst + count - 1, tl.join(last, pad), 2)
            tl.store(scores + offset + S + 2, -8388608)
    else:
        for index in tl.static_range(count // 4 * 4, count):
            tl.store(dst + index, _bf16_even_pair(words, index, HEAD))
        if HEAD:
            tl.store(scores + offset + S - 1, _load_lp_score(src, S - 1, False, 2))


@triton.jit
def _all_fp16_normal(word):
    exponent = word & 0x7C007C007C007C00
    low_boundary = exponent + 0x7C007C007C007C00
    high_boundary = exponent + 0x0400040004000400
    msb: tl.constexpr = 0x8000800080008000
    return (low_boundary ^ high_boundary) & msb == msb


@triton.jit
def _pack_normal_fp16_pair(raw):
    components = (raw & 0xFFFF) | ((raw & 0xFFFF0000) << 16)
    signs = components & 0x0000800000008000
    bits = ((components ^ signs) << 13) + 0x3800000038000000
    return (bits | (signs << 16)).to(tl.int64)


@triton.jit
def _convert_fp16_ub_group(a, b, c, shift):
    # The shift is the same for every group. Mask the complementary shift to
    # keep a 64-bit shift out of the zero-offset case.
    inverse_shift = (-shift) & 63
    first = tl.where(shift == 0, a, (a >> shift) | (b << inverse_shift))
    second = tl.where(shift == 0, b, (b >> shift) | (c << inverse_shift))
    first_normal = _all_fp16_normal(first)
    second_normal = _all_fp16_normal(second)
    if first_normal & second_normal:
        p0 = _pack_normal_fp16_pair(first)
        p1 = _pack_normal_fp16_pair(first >> 32)
        p2 = _pack_normal_fp16_pair(second)
        p3 = _pack_normal_fp16_pair(second >> 32)
    else:
        p0 = _half_pair_from_raw(first, 1)
        p1 = _half_pair_from_raw(first >> 32, 1)
        p2 = _half_pair_from_raw(second, 1)
        p3 = _half_pair_from_raw(second >> 32, 1)
    return tl.join(tl.join(p0, p2), tl.join(p1, p3)).reshape(4)


@triton.jit
def _copy_fp16_ub_prefix(
    scores, pairs, offset, src, source64, source_offset, source_count
):
    head = offset & 1
    start = source_offset + head
    base = start // 4
    remainder = start & 3
    shift = remainder * 16
    raw = _lp_read_block(source64 + base, 16).to(tl.uint64)
    tail = tl.full((), 0, tl.uint64)
    if remainder != 0:
        if base + 16 < source_count // 4:
            tail = tl.load(source64 + base + 16).to(tl.uint64)
        else:
            for i in range(remainder):
                tail |= tl.load(src + head + 64 - remainder + i).to(tl.uint16).to(
                    tl.uint64
                ) << (16 * i)
    group0 = _convert_fp16_ub_group(
        get_element(raw, (0,)),
        get_element(raw, (1,)),
        get_element(raw, (2,)),
        shift,
    )
    group1 = _convert_fp16_ub_group(
        get_element(raw, (2,)),
        get_element(raw, (3,)),
        get_element(raw, (4,)),
        shift,
    )
    group2 = _convert_fp16_ub_group(
        get_element(raw, (4,)),
        get_element(raw, (5,)),
        get_element(raw, (6,)),
        shift,
    )
    group3 = _convert_fp16_ub_group(
        get_element(raw, (6,)),
        get_element(raw, (7,)),
        get_element(raw, (8,)),
        shift,
    )
    group4 = _convert_fp16_ub_group(
        get_element(raw, (8,)),
        get_element(raw, (9,)),
        get_element(raw, (10,)),
        shift,
    )
    group5 = _convert_fp16_ub_group(
        get_element(raw, (10,)),
        get_element(raw, (11,)),
        get_element(raw, (12,)),
        shift,
    )
    group6 = _convert_fp16_ub_group(
        get_element(raw, (12,)),
        get_element(raw, (13,)),
        get_element(raw, (14,)),
        shift,
    )
    group7 = _convert_fp16_ub_group(
        get_element(raw, (14,)),
        get_element(raw, (15,)),
        tail,
        shift,
    )
    first = tl.cat(
        tl.cat(group0, group1, can_reorder=True),
        tl.cat(group2, group3, can_reorder=True),
        can_reorder=True,
    )
    second = tl.cat(
        tl.cat(group4, group5, can_reorder=True),
        tl.cat(group6, group7, can_reorder=True),
        can_reorder=True,
    )
    _lp_write_block(
        pairs + (offset + head) // 2, tl.cat(first, second, can_reorder=True), 32
    )
    edge = (1 - head) * 64
    tl.store(scores + offset + edge, _load_lp_score(src, edge, False, 1))


@triton.jit
def _assemble_aligned_bf16_words(a, b):
    p0 = _expand_bf16_pair(a)
    p1 = _expand_bf16_pair(a >> 32)
    p2 = _expand_bf16_pair(b)
    p3 = _expand_bf16_pair(b >> 32)
    return tl.join(tl.join(p0, p2), tl.join(p1, p3)).reshape(4)


@triton.jit
def _expand_bf16_pair(raw):
    return (((raw & 0xFFFF) << 16) | ((raw & 0xFFFF0000) << 32)).to(tl.int64)


@triton.jit
def _fp16_normal_bits(word):
    # The sums differ in bit 15 of a half-word exactly for exponents 1 through 30.
    exponent = word & 0x7C007C007C007C00
    return (exponent + 0x7C007C007C007C00) ^ (exponent + 0x0400040004000400)


@triton.jit
def _assemble_16_fp16(a, b, c, d):
    valid = (
        _fp16_normal_bits(a)
        & _fp16_normal_bits(b)
        & _fp16_normal_bits(c)
        & _fp16_normal_bits(d)
    )
    msb: tl.constexpr = 0x8000800080008000
    if valid & msb == msb:
        a0 = _pack_normal_fp16_pair(a)
        a1 = _pack_normal_fp16_pair(a >> 32)
        b0 = _pack_normal_fp16_pair(b)
        b1 = _pack_normal_fp16_pair(b >> 32)
        c0 = _pack_normal_fp16_pair(c)
        c1 = _pack_normal_fp16_pair(c >> 32)
        d0 = _pack_normal_fp16_pair(d)
        d1 = _pack_normal_fp16_pair(d >> 32)
    else:
        a0 = _half_pair_from_raw(a, 1)
        a1 = _half_pair_from_raw(a >> 32, 1)
        b0 = _half_pair_from_raw(b, 1)
        b1 = _half_pair_from_raw(b >> 32, 1)
        c0 = _half_pair_from_raw(c, 1)
        c1 = _half_pair_from_raw(c >> 32, 1)
        d0 = _half_pair_from_raw(d, 1)
        d1 = _half_pair_from_raw(d >> 32, 1)
    first = tl.join(tl.join(a0, b0), tl.join(a1, b1)).reshape(4)
    second = tl.join(tl.join(c0, d0), tl.join(c1, d1)).reshape(4)
    return tl.cat(first, second, can_reorder=True)


@triton.jit
def _copy_aligned_half_64(src_words, dst_pairs, SCORE16: tl.constexpr):
    raw = _lp_read_block(src_words, 16).to(tl.uint64)
    if SCORE16 == 1:
        group0 = _assemble_16_fp16(
            get_element(raw, (0,)),
            get_element(raw, (1,)),
            get_element(raw, (2,)),
            get_element(raw, (3,)),
        )
        group1 = _assemble_16_fp16(
            get_element(raw, (4,)),
            get_element(raw, (5,)),
            get_element(raw, (6,)),
            get_element(raw, (7,)),
        )
        group2 = _assemble_16_fp16(
            get_element(raw, (8,)),
            get_element(raw, (9,)),
            get_element(raw, (10,)),
            get_element(raw, (11,)),
        )
        group3 = _assemble_16_fp16(
            get_element(raw, (12,)),
            get_element(raw, (13,)),
            get_element(raw, (14,)),
            get_element(raw, (15,)),
        )
        first = tl.cat(group0, group1, can_reorder=True)
        second = tl.cat(group2, group3, can_reorder=True)
        _lp_write_block(dst_pairs, tl.cat(first, second, can_reorder=True), 32)
    else:
        group0 = _assemble_aligned_bf16_words(
            get_element(raw, (0,)),
            get_element(raw, (1,)),
        )
        group1 = _assemble_aligned_bf16_words(
            get_element(raw, (2,)),
            get_element(raw, (3,)),
        )
        group2 = _assemble_aligned_bf16_words(
            get_element(raw, (4,)),
            get_element(raw, (5,)),
        )
        group3 = _assemble_aligned_bf16_words(
            get_element(raw, (6,)),
            get_element(raw, (7,)),
        )
        group4 = _assemble_aligned_bf16_words(
            get_element(raw, (8,)),
            get_element(raw, (9,)),
        )
        group5 = _assemble_aligned_bf16_words(
            get_element(raw, (10,)),
            get_element(raw, (11,)),
        )
        group6 = _assemble_aligned_bf16_words(
            get_element(raw, (12,)),
            get_element(raw, (13,)),
        )
        group7 = _assemble_aligned_bf16_words(
            get_element(raw, (14,)),
            get_element(raw, (15,)),
        )
        first = tl.cat(
            tl.cat(group0, group1, can_reorder=True),
            tl.cat(group2, group3, can_reorder=True),
            can_reorder=True,
        )
        second = tl.cat(
            tl.cat(group4, group5, can_reorder=True),
            tl.cat(group6, group7, can_reorder=True),
            can_reorder=True,
        )
        _lp_write_block(dst_pairs, tl.cat(first, second, can_reorder=True), 32)


@triton.jit
def _pack_half_group(
    src_ids,
    id_out,
    row_ids,
    ids_stride,
    ids_pitch,
    ranks,
    src,
    src_words,
    dst_words,
    SCORE16: tl.constexpr,
):
    for i in range(4):
        _copy_exact_words(id_out + 2 * ids_pitch * i, src_ids + ids_stride * i, 130)
        tl.store(row_ids + ids_pitch * i + 65, tl.load(ranks + src + i).to(tl.int64))
        _copy_aligned_half_64(src_words + 16 * i, dst_words + 32 * i, SCORE16)
    tail = tl.load(src_words + 64).to(tl.uint64)
    if SCORE16 == 1:
        first = _half_pair_from_raw(tail, 1)
        second = _half_pair_from_raw(tail >> 32, 1)
    else:
        first = _expand_bf16_pair(tail)
        second = _expand_bf16_pair(tail >> 32)
    _lp_write_block(dst_words + 128, tl.join(first, second), 2)


@triton.jit
def _copy_half_row_pairs(
    scores,
    pairs,
    offset,
    src,
    source64,
    source_offset,
    source_count,
    S: tl.constexpr,
    HEAD: tl.constexpr,
    SCORE16: tl.constexpr,
    FULL_STORE: tl.constexpr,
    FUSE_PADDING: tl.constexpr = False,
):
    if SCORE16 == 2 and source64.dtype.element_ty == tl.int32:
        _copy_bf16_even_pairs(
            scores,
            pairs,
            offset,
            src,
            source64 + source_offset // 2,
            S,
            HEAD,
            FUSE_PADDING,
        )
        return
    # Handle an odd leading score separately so each 64-bit store belongs to one row.
    if HEAD and S:
        tl.store(scores + offset, _load_lp_score(src, 0, False, SCORE16))
    PAIRS: tl.constexpr = (S - HEAD) // 2
    dst = pairs + (offset + HEAD) // 2
    if PAIRS == 32 and FULL_STORE:
        g0 = _half_group_source64_values(
            src - source_offset, source64, source_offset + HEAD, source_count, SCORE16
        )
        g1 = _half_group_source64_values(
            src - source_offset,
            source64,
            source_offset + HEAD + 8,
            source_count,
            SCORE16,
        )
        g2 = _half_group_source64_values(
            src - source_offset,
            source64,
            source_offset + HEAD + 16,
            source_count,
            SCORE16,
        )
        g3 = _half_group_source64_values(
            src - source_offset,
            source64,
            source_offset + HEAD + 24,
            source_count,
            SCORE16,
        )
        g4 = _half_group_source64_values(
            src - source_offset,
            source64,
            source_offset + HEAD + 32,
            source_count,
            SCORE16,
        )
        g5 = _half_group_source64_values(
            src - source_offset,
            source64,
            source_offset + HEAD + 40,
            source_count,
            SCORE16,
        )
        g6 = _half_group_source64_values(
            src - source_offset,
            source64,
            source_offset + HEAD + 48,
            source_count,
            SCORE16,
        )
        g7 = _half_group_source64_values(
            src - source_offset,
            source64,
            source_offset + HEAD + 56,
            source_count,
            SCORE16,
        )
        first = tl.cat(
            tl.cat(g0, g1, can_reorder=True),
            tl.cat(g2, g3, can_reorder=True),
            can_reorder=True,
        )
        second = tl.cat(
            tl.cat(g4, g5, can_reorder=True),
            tl.cat(g6, g7, can_reorder=True),
            can_reorder=True,
        )
        _lp_write_block(dst, tl.cat(first, second, can_reorder=True), 32)
    else:
        for group in range(PAIRS // 4):
            values = _half_group_source64_values(
                src - source_offset,
                source64,
                source_offset + HEAD + 8 * group,
                source_count,
                SCORE16,
            )
            _lp_write_block(dst + 4 * group, values, 4)
    for pair in tl.static_range(PAIRS // 4 * 4, PAIRS):
        col = HEAD + 2 * pair
        low = tl.load(src + col).to(tl.uint16).to(tl.uint32)
        high = tl.load(src + col + 1).to(tl.uint16).to(tl.uint32)
        tl.store(dst + pair, _half_pair_from_raw(low | (high << 16), SCORE16))
    if (S - HEAD) & 1:
        tl.store(scores + offset + S - 1, _load_lp_score(src, S - 1, False, SCORE16))


@triton.jit
def _pack_small_ragged(
    send_ids,
    send_words,
    send_scores,
    src_ids,
    ids_stride,
    src_scores,
    scores_stride,
    ranks,
    cu,
    local_reqs,
    pairs,
    K: tl.constexpr,
):
    req = tl.program_id(0)
    count = 0
    start = tl.full((), 0, cu.dtype.element_ty)
    if req < local_reqs:
        start = tl.load(cu + req)
        count = tl.minimum(K, tl.load(cu + req + 1) - start).to(tl.int32)
    for pos in range(count):
        src = start + pos
        row = req * K + pos
        ids = src_ids + src * ids_stride
        _copy_narrow_words(send_words + row * 16, ids, 14)
        tl.store(send_ids + row * 8 + 7, tl.load(ranks + src).to(tl.int64))
        _copy_narrow_words(send_scores + row * 7, src_scores + src * scores_stride, 7)

    for live_rows in tl.static_range(K):
        if count == live_rows:
            start_row = req * K + live_rows
            _fill_packed64(send_ids + start_row * 8, (K - live_rows) * 8, 0)
            _fill_scores_packed64(
                send_scores, pairs, start_row * 7, (K - live_rows) * 7
            )


@triton.jit
def _pack_logprobs_ascend(
    send_ids,
    send_words,
    ids_pitch,
    send_scores,
    scores_pitch,
    src_ids,
    ids_stride,
    src_scores,
    scores_stride,
    ranks,
    cu,
    local_reqs,
    K: tl.constexpr,
    C: tl.constexpr,
    S: tl.constexpr,
    TILE: tl.constexpr,
    ID_WORDS: tl.constexpr,
    SCORE64: tl.constexpr,
    SCORE16: tl.constexpr,
    score_pairs=None,
    half_source_words=None,
    half_source_count=0,
    WHOLE_REQUEST: tl.constexpr = False,
    DENSE_ROWS: tl.constexpr = False,
    FILL_UNUSED: tl.constexpr = True,
):
    if WHOLE_REQUEST:
        _pack_small_ragged(
            send_ids,
            send_words,
            send_scores,
            src_ids,
            ids_stride,
            src_scores,
            scores_stride,
            ranks,
            cu,
            local_reqs,
            score_pairs,
            K,
        )
        return

    req, pos, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = req * K + pos
    active = False
    src = tl.full((), 0, cu.dtype.element_ty) if cu is not None else 0
    complete = False
    GROUP_HALF: tl.constexpr = (
        (SCORE16 == 1 or SCORE16 == 2) and C == 65 and S == 65 and K % 4 == 0
    )
    if DENSE_ROWS:
        src = row
        active = True
    elif ranks is not None:
        if req < local_reqs:
            start = tl.load(cu + req)
            end = tl.load(cu + req + 1)
            src = start + pos
            if GROUP_HALF:
                count = end - start
                active = pos < count
                complete = start % 4 == 0 and count == K
            else:
                active = src < end
    # Collective payloads require initialized padding. Preallocated kernel
    # callers may instead own the unused rows and require them untouched.
    if not FILL_UNUSED:
        if not active:
            return
    id_out = send_words + row * (2 * ids_pitch)
    score_out = send_scores + row * scores_pitch
    if S:
        src_ids += src * ids_stride
        src_scores += src * scores_stride

    if half_source_words is not None:
        offset = row * C
        row_ids = send_ids + row * ids_pitch
        # A four-row group covers 260 scores, an integral number of source words.
        # The first program in each group owns its entire output span.
        if GROUP_HALF:
            if complete and scores_stride == 65:
                if pos % 4 == 0:
                    _pack_half_group(
                        src_ids,
                        id_out,
                        row_ids,
                        ids_stride,
                        ids_pitch,
                        ranks,
                        src,
                        half_source_words + (src * 65) // 4,
                        score_pairs + offset // 2,
                        SCORE16,
                    )
                return
        if active:
            _copy_exact_words(id_out, src_ids, 2 * S)
            rank = tl.load(ranks + src).to(tl.int64)
            if SCORE16 == 2 and C - S == 3:
                zero = tl.full((), 0, tl.int64)
                suffix = tl.join(tl.join(zero, zero), tl.join(zero, rank)).reshape(4)
                _lp_write_block(row_ids + S, suffix, 4)
            else:
                _fill_packed64(row_ids + S, C - S, 0)
                tl.store(row_ids + C, rank)
            source_offset = src * scores_stride
            # Choose an aligned output interval entirely inside this row.
            FULL_STORE: tl.constexpr = SCORE16 == 2 or K > 8
            FUSE_PADDING: tl.constexpr = (
                SCORE16 == 2
                and half_source_words.dtype.element_ty == tl.int32
                and C - S == 3
                and S % 8 == 2
            )
            if SCORE16 == 1 and S == 65 and C == 65:
                _copy_fp16_ub_prefix(
                    send_scores,
                    score_pairs,
                    offset,
                    src_scores,
                    half_source_words,
                    source_offset,
                    half_source_count,
                )
            elif C & 1 and offset & 1:
                _copy_half_row_pairs(
                    send_scores,
                    score_pairs,
                    offset,
                    src_scores,
                    half_source_words,
                    source_offset,
                    half_source_count,
                    S,
                    1,
                    SCORE16,
                    FULL_STORE,
                    FUSE_PADDING,
                )
            else:
                _copy_half_row_pairs(
                    send_scores,
                    score_pairs,
                    offset,
                    src_scores,
                    half_source_words,
                    source_offset,
                    half_source_count,
                    S,
                    0,
                    SCORE16,
                    FULL_STORE,
                    FUSE_PADDING,
                )
            if not FUSE_PADDING:
                _fill_scores_packed64(send_scores, score_pairs, offset + S, C - S)
        else:
            _fill_packed64(row_ids, C + 1, 0)
            _fill_scores_packed64(send_scores, score_pairs, offset, C)
        return

    if (
        C == S
        and C == 21
        and ID_WORDS
        and not SCORE16
        and not SCORE64
        and score_pairs is None
        and ranks is not None
    ):
        row_ids = send_ids + row * ids_pitch
        if active:
            _copy_narrow_words(id_out, src_ids, 2 * S)
            _copy_narrow_words(score_out, src_scores, S)
            tl.store(row_ids + C, tl.load(ranks + src).to(tl.int64))
        else:
            _fill_packed64(row_ids, C + 1, 0)
            _fill_lp_seeded(score_out, C, -8388608)
        return

    if not SCORE16 and not SCORE64 and score_pairs is not None:
        if active:
            _copy_narrow_words(id_out, src_ids, 2 * S)
            _copy_narrow_words(score_out, src_scores, S)
            rank = tl.load(ranks + src).to(tl.int64)
            row_ids = send_ids + row * ids_pitch
            if C - S == 3:
                zero = tl.full((), 0, tl.int64)
                suffix = tl.join(tl.join(zero, zero), tl.join(zero, rank)).reshape(4)
                _lp_write_block(row_ids + S, suffix, 4)
            else:
                _fill_packed64(row_ids + S, C - S, 0)
                tl.store(row_ids + C, rank)
            if S < C:
                _fill_scores_packed64(send_scores, score_pairs, row * C + S, C - S)
        if FILL_UNUSED and pos == 0:
            num_rows = 0
            if req < local_reqs:
                begin = tl.load(cu + req)
                num_rows = tl.minimum(K, tl.load(cu + req + 1) - begin).to(tl.int32)
            if num_rows < K:
                holes = K - num_rows
                first = req * K + num_rows
                if C == 33 and S == 31 and K <= 8:
                    # Round 8 * 34 IDs and 8 * 33 / 2 score pairs up to powers of two.
                    _fill_packed64_bounded(
                        send_ids + first * (C + 1), holes * (C + 1), 0, 512
                    )
                    offset = first * C
                    length = holes * C
                    head = offset & 1
                    paired = length - head
                    if head:
                        tl.store(send_scores + offset, -8388608)
                    if paired & 1:
                        tl.store(send_scores + offset + length - 1, -8388608)
                    _fill_packed64_bounded(
                        score_pairs + ((offset + head) >> 1),
                        paired >> 1,
                        -36028792732385280,
                        256,
                    )
                else:
                    _fill_packed64_dynamic(
                        send_ids + first * (C + 1),
                        holes * (C + 1),
                        0,
                        K * (C + 1),
                    )
                    _fill_scores_packed64_dynamic(
                        send_scores,
                        score_pairs,
                        first * C,
                        holes * C,
                        K * C,
                    )
        return

    PREFIX: tl.constexpr = C // TILE * TILE
    TAIL: tl.constexpr = C - PREFIX
    if (
        ranks is not None
        and C <= 65
        and C == TILE + 1
        and (not S or ID_WORDS)
        and not SCORE64
        and not SCORE16
    ):
        if not S or src_scores.dtype.element_ty == tl.int32:
            if K <= 8 and ids_pitch == C + 1 and scores_pitch == C:
                if active:
                    if S:
                        _copy_exact_words(id_out, src_ids, 2 * S)
                        _copy_exact_words(score_out, src_scores, S)
                    _fill_lp_seeded(id_out + 2 * S, 2 * (C - S), 0)
                    _fill_lp_seeded(score_out + S, C - S, -8388608)
                    rank = tl.load(ranks + src).to(tl.int64)
                    tl.store(send_ids + row * ids_pitch + C, rank)
                if FILL_UNUSED and pos == 0:
                    num_rows = 0
                    if ranks is not None:
                        if req < local_reqs:
                            begin = tl.load(cu + req)
                            end = tl.load(cu + req + 1)
                            num_rows = tl.minimum(K, end - begin).to(tl.int32)
                    holes = K - num_rows
                    if holes:
                        first = req * K + num_rows
                        ids = send_words + first * (2 * (C + 1))
                        scores = send_scores + first * C
                        for p in tl.static_range(1, K + 1):
                            if holes == p:
                                _fill_lp_seeded(ids, p * 2 * (C + 1), 0)
                                _fill_lp_seeded(scores, p * C, -8388608)
                return
    if (
        ranks is not None
        and C <= 65
        and C <= TILE + 1
        and (not S or ID_WORDS)
        and not SCORE64
        and not SCORE16
    ):
        if not S or src_scores.dtype.element_ty == tl.int32:
            # This grid assigns a whole narrow output row to one program.
            rank = tl.full((), 0, tl.int64)
            if active:
                if S:
                    _copy_exact_words(id_out, src_ids, 2 * S)
                    _copy_exact_words(score_out, src_scores, S)
                _fill_lp_seeded(id_out + 2 * S, 2 * (C - S), 0)
                _fill_lp_seeded(score_out + S, C - S, -8388608)
                rank = tl.load(ranks + src).to(tl.int64)
            else:
                _fill_lp_seeded(id_out, 2 * C, 0)
                _fill_lp_seeded(score_out, C, -8388608)
            tl.store(send_ids + row * ids_pitch + C, rank)
            return
    if C == TILE + 1 and S == C and ID_WORDS and not SCORE64 and not SCORE16:
        if src_scores.dtype.element_ty == tl.int32:
            # One program owns the prefix, single-column tail, and rank.
            rank = tl.full((), 0, tl.int64)
            if active:
                ids = _lp_read_block(src_ids, 2 * TILE)
                _lp_write_block(id_out, ids, 2 * TILE)
                bits = _lp_read_block(src_scores, TILE)
                _lp_write_block(score_out, bits, TILE)
                if TILE <= 256:
                    tail = _lp_read_block(src_ids + 2 * TILE, 2)
                    _lp_write_block(id_out + 2 * TILE, tail, 2)
                else:
                    lo, hi = _load_lp_id(src_ids, TILE, True)
                    tl.store(id_out + 2 * TILE, lo)
                    tl.store(id_out + 2 * TILE + 1, hi)
                tl.store(score_out + TILE, tl.load(src_scores + TILE))
                rank = tl.load(ranks + src).to(tl.int64)
            else:
                for i in range(C):
                    tl.store(id_out + 2 * i, 0)
                    tl.store(id_out + 2 * i + 1, 0)
                    tl.store(score_out + i, -8388608)
            tl.store(send_ids + row * ids_pitch + C, rank)
            return
    if PREFIX:
        offset = tile * TILE
        _pack_lp_tile(
            id_out + 2 * offset,
            score_out + offset,
            src_ids,
            src_scores,
            offset,
            active,
            TILE,
            S,
            S >= PREFIX,
            ID_WORDS,
            SCORE64,
            SCORE16,
        )
    # The last program in the row is the sole rank and tail writer.
    if PREFIX <= TILE or tile == PREFIX // TILE - 1:
        for shift in tl.static_range(0, 11):
            if (TAIL >> shift) & 1:
                offset = PREFIX + ((TAIL >> (shift + 1)) << (shift + 1))
                _pack_lp_tile(
                    id_out + 2 * offset,
                    score_out + offset,
                    src_ids,
                    src_scores,
                    offset,
                    active,
                    1 << shift,
                    S,
                    S == C,
                    ID_WORDS,
                    SCORE64,
                    SCORE16,
                )
        rank = tl.full((), 0, tl.int64)
        if ranks is not None:
            if active:
                rank = tl.load(ranks + src).to(tl.int64)
        tl.store(send_ids + row * ids_pitch + C, rank)


@triton.jit
def _copy_exact_words(dst, src, N: tl.constexpr):
    # Partition the extent into full power-of-two blocks. No inactive lanes
    # are read or written; a one-word remainder uses scalar memory ops.
    for shift in tl.static_range(1, 31):
        if (N >> shift) & 1:
            words = ((N >> (shift + 1)) << (shift + 1)) + tl.arange(0, 1 << shift)
            tl.store(dst + words, tl.load(src + words))
    if N & 1:
        tl.store(dst + N - 1, tl.load(src + N - 1))


@triton.jit(do_not_specialize=["ids_stride", "scores_stride", "k"])
def _unpack_logprobs_ascend(
    gathered_ids,
    gathered_words,
    ids_stride,
    gathered_scores,
    scores_stride,
    src_indices,
    cu,
    ids_words,
    scores,
    ranks,
    k,
    C: tl.constexpr,
):
    req, pos = tl.program_id(0), tl.program_id(1)
    start = tl.load(cu + req)
    if pos < tl.load(cu + req + 1) - start:
        src = tl.load(src_indices + req) * k + pos
        dst = start + pos
        # The input stride counts int64 IDs. Each ID occupies two int32 words.
        id_src = gathered_words + src * (2 * ids_stride)
        id_dst = ids_words + dst * (2 * C)
        if C == 7 or C == 21:
            _copy_narrow_words(id_dst, id_src, 2 * C)
        else:
            _copy_exact_words(id_dst, id_src, 2 * C)
        rank = tl.load(gathered_ids + src * ids_stride + C)
        tl.store(ranks + dst, rank)
        score_src = gathered_scores + src * scores_stride
        score_dst = scores + dst * C
        if C == 7 or C == 21:
            _copy_narrow_words(score_dst, score_src, C)
        else:
            _copy_exact_words(score_dst, score_src, C)


def _packed_lp_views(scores, ids_pitch, source_scores, cols, source_cols, k, score16):
    if (
        not 6 <= cols <= 65
        or not source_cols
        or ids_pitch != cols + 1
        or scores.stride(0) != cols
        or not scores.is_contiguous()
        or scores.storage_offset() % 2
    ):
        return None, None, 0
    if score16:
        if not source_scores.is_contiguous() or source_scores.storage_offset() % 4:
            return None, None, 0
        if score16 == 2 and source_cols != source_scores.size(1):
            # Build BF16 word views from the columns the kernel will pack.
            source_scores = source_scores.narrow(1, 0, source_cols)
            if not source_scores.is_contiguous():
                return None, None, 0
        raw = source_scores.view(-1)
        if score16 == 2 and 8 <= source_cols <= 32 and source_cols % 2 == 0:
            half_words = raw.view(torch.int32)
        else:
            half_words = raw.narrow(0, 0, (raw.numel() // 4) * 4).view(torch.int64)
        half_count = raw.numel()
    elif source_scores.dtype == torch.int32 and cols - source_cols <= 3 and k <= 8:
        half_words = None
        half_count = 0
    else:
        return None, None, 0
    flat = scores.view(-1)
    score_pairs = flat.narrow(0, 0, (flat.numel() // 2) * 2).view(torch.int64)
    return score_pairs, half_words, half_count


def _lp_pack_whole_request(id_words, score_pairs, c, s, k):
    return (
        score_pairs is not None
        and id_words is not None
        and c == s == 7
        and 1 < k <= 4
        and id_words.stride(0) % 2 == 0
        and id_words.storage_offset() % 2 == 0
    )


def _dense_wide_rows(offsets, cap, local_reqs, k):
    # The input contract caps each request at k rows. If the full
    # capacity is occupied, every row has an identity mapping.
    return (
        cap == local_reqs
        and len(offsets) == local_reqs + 1
        and int(offsets[0]) == 0
        and int(offsets[-1]) == local_reqs * k
    )


def _launch_pack_logprobs(
    send_ids,
    send_scores,
    ids,
    scores,
    ranks,
    cu,
    local_reqs,
    k,
    c,
    *,
    offsets=None,
    fill_unused=True,
):
    """Pack into existing buffers with their actual row strides."""
    cap = send_ids.shape[0] // k if fill_unused else local_reqs
    src_cols = min(ids.shape[1], c) if ids is not None else 0
    # Omit the source operands so Triton specializes the zero-width fill.
    if not src_cols:
        ids = scores = None
    id_words = ids is not None and ids.dtype == torch.int64
    if id_words:
        ids = ids.view(torch.int32)
    score64 = scores is not None and scores.dtype == torch.float64
    score16 = 0
    score32 = scores is not None and scores.dtype == torch.float32
    if scores is not None:
        if score64 or score32:
            scores = scores.view(torch.int32)
        elif scores.dtype in (torch.float16, torch.bfloat16):
            score16 = 1 if scores.dtype == torch.float16 else 2
            scores = scores.view(torch.int16)
    tile = min(1024, 1 << (c.bit_length() - 1))
    score_words = send_scores.view(torch.int32)
    score_pairs, half_words, half_count = None, None, 0
    if ranks is not None and id_words and (score32 or score16):
        score_pairs, half_words, half_count = _packed_lp_views(
            score_words, send_ids.stride(0), scores, c, src_cols, k, score16
        )
    whole_request = (
        fill_unused
        and not score16
        and _lp_pack_whole_request(ids, score_pairs, c, src_cols, k)
    )
    grid = (cap,) if whole_request else (cap, k, max(1, c // tile))
    _pack_logprobs_ascend[grid](
        send_ids,
        send_ids.view(torch.int32),
        send_ids.stride(0),
        score_words,
        send_scores.stride(0),
        ids,
        ids.stride(0) if ids is not None else 0,
        scores,
        scores.stride(0) if scores is not None else 0,
        ranks,
        cu,
        local_reqs,
        K=k,
        C=c,
        S=src_cols,
        TILE=tile,
        ID_WORDS=id_words,
        SCORE64=score64,
        SCORE16=score16,
        score_pairs=score_pairs,
        half_source_words=half_words,
        half_source_count=half_count,
        WHOLE_REQUEST=whole_request,
        FILL_UNUSED=fill_unused,
        DENSE_ROWS=(
            ranks is not None
            and c == src_cols == tile + 1
            and 64 <= tile <= 256
            and id_words
            and score32
            and offsets is not None
            and _dense_wide_rows(offsets, cap, local_reqs, k)
        ),
        num_warps=1,
        num_stages=2 if c == src_cols == 1025 and id_words and score32 else 1,
    )


def _gather_logprobs(
    lp, metadata, global_batch, local_batch, logprobs_dims, device, all_gather
) -> LogprobsTensors:
    from vllm.v1.outputs import LogprobsTensors

    cap = metadata.max_num_reqs_per_rank
    k = metadata.max_num_logits_per_req
    c = 1 + max(logprobs_dims)
    send_ids = torch.empty((cap * k, c + 1), dtype=torch.int64, device=device)
    send_scores = torch.empty((cap * k, c), dtype=torch.float32, device=device)
    if cap and k:
        ids = scores = ranks = None
        if lp is not None:
            ids, scores, ranks = (
                lp.logprob_token_ids,
                lp.logprobs,
                lp.selected_token_ranks,
            )
        _launch_pack_logprobs(
            send_ids,
            send_scores,
            ids,
            scores,
            ranks,
            local_batch.cu_num_logits if lp is not None else None,
            metadata.num_local_reqs,
            k,
            c,
            offsets=getattr(local_batch, "cu_num_logits_np", None),
        )
    gathered_ids = all_gather(send_ids, dim=0)
    gathered_scores = all_gather(send_scores, dim=0)

    n = global_batch.num_reqs
    total = int(global_batch.cu_num_logits_np[-1])
    ids = torch.empty((total, c), dtype=torch.int64, device=device)
    scores = torch.empty((total, c), dtype=torch.float32, device=device)
    ranks = torch.empty(total, dtype=torch.int64, device=device)
    if n and total:
        gathered_score_words = gathered_scores.view(torch.int32)
        score_words = scores.view(torch.int32)
        _unpack_logprobs_ascend[(n, k)](
            gathered_ids,
            gathered_ids.view(torch.int32),
            gathered_ids.stride(0),
            gathered_score_words,
            gathered_score_words.stride(0),
            metadata.gathered_src_indices,
            global_batch.cu_num_logits,
            ids.view(torch.int32),
            score_words,
            ranks,
            k,
            c,
            num_warps=1,
            num_stages=1,
        )
    return LogprobsTensors(
        logprob_token_ids=ids,
        logprobs=scores,
        selected_token_ranks=ranks,
        cu_num_generated_tokens=(
            global_batch.cu_num_logits_np.tolist() if total != n else None
        ),
    )


@triton.jit
def _unpack_sampler_ascend(
    gathered,
    gathered_words,
    stride,
    indices,
    token_words,
    sampled,
    rejected,
    nans,
    K: tl.constexpr,
):
    req = tl.program_id(0)
    offset = tl.load(indices + req) * stride
    row = gathered + offset
    if K:
        token_src = gathered_words + 2 * offset
        token_dst = token_words + req * (2 * K)
        if K > 4 and K < 8:
            _copy_narrow_words(token_dst, token_src, 2 * K)
        else:
            _copy_exact_words(token_dst, token_src, 2 * K)
    if K >= 8 and (K & (K - 1)) == 0:
        tl.store(sampled + req, tl.load(gathered_words + 2 * (offset + K)))
        tl.store(rejected + req, tl.load(gathered_words + 2 * (offset + K + 1)))
        if nans is not None:
            tl.store(nans + req, tl.load(gathered_words + 2 * (offset + K + 2)))
    else:
        tl.store(sampled + req, tl.load(row + K).to(tl.int32))
        tl.store(rejected + req, tl.load(row + K + 1).to(tl.int32))
        if nans is not None:
            tl.store(nans + req, tl.load(row + K + 2).to(tl.int32))


def _sampler_pairs(tokens, source_cols):
    if (
        insert_slice is None
        or tokens is None
        or tokens.dtype != torch.int32
        or source_cols != 65
        or tokens.shape[1] != 65
        or not tokens.is_contiguous()
        or tokens.storage_offset() % 2
    ):
        return None
    flat = tokens.view(-1)
    return flat.narrow(0, 0, flat.numel() // 2 * 2).view(torch.int64)


_HAS_LAYOUT = False


class _ShardKernel(triton.KernelInterface):
    """Map the common logical grid to Ascend's per-request launchers."""

    def __init__(self, launch):
        self.fn = launch

    @property
    def jit_function(self):
        return self

    def run(self, *args, grid, warmup=False, num_warps=1, num_stages=1, **kwargs):
        # Let Python bind arguments and defaults on the launcher.
        return self.fn(*args, _grid=grid, **kwargs)


def _has_shard_work(meta):
    """Validate the logical grid before Ascend chooses its physical tiles."""
    grid = meta.pop("_grid")
    n = meta["NUM_REQS"]
    if not n:
        return False
    if meta["USE_LAYOUT"]:
        raise ValueError("Ascend does not support the CUDA layout path")
    dims = (triton.cdiv(n, meta["BLOCK_ROWS"]),)
    if "num_logprob_cols" in meta:
        dims += (meta["max_num_logits_per_req"],)
    if tuple(grid(meta) if callable(grid) else grid) != dims:
        raise ValueError(f"Expected a full batch shard grid of {dims}")
    return True


def _row_view(tensor, stride, cols):
    if tensor.stride(0) == stride and tensor.shape[1] == cols:
        return tensor
    return tensor.as_strided((tensor.shape[0], cols), (stride, 1))


@_ShardKernel
def _pack_sampler_output_kernel(
    packed_ptr,
    packed_stride,
    sampled_token_ids_ptr,
    sampled_token_ids_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    num_nans_ptr,
    local_cu_num_logits_ptr,
    max_num_logits_per_req,
    num_src_cols,
    BLOCK_SIZE,
    NUM_REQS,
    BLOCK_ROWS=1,
    WARPS=1,
    USE_LAYOUT=False,
    *,
    _grid,
):
    if not _has_shard_work(locals()):
        return
    width = min(num_src_cols, max_num_logits_per_req)
    tokens = sampled_token_ids_ptr if width else None
    words = tokens is not None and tokens.dtype == torch.int64
    pairs = None
    if words:
        tokens = tokens.view(torch.int32)
    elif num_nans_ptr is None and sampled_token_ids_stride == width:
        pairs = _sampler_pairs(tokens, width)
    _pack_sampler_output_ascend[(NUM_REQS,)](
        packed_ptr,
        packed_ptr.view(torch.int32),
        tokens,
        sampled_token_ids_stride * (2 if words else 1),
        num_sampled_ptr,
        num_rejected_ptr,
        num_nans_ptr,
        local_cu_num_logits_ptr,
        NUM_REQS,
        width,
        WORD_COPY=words,
        K=max_num_logits_per_req,
        WIDTH=packed_stride,
        token_pairs=pairs,
        num_warps=1,
        num_stages=1,
    )


@_ShardKernel
def _unpack_gathered_output_kernel(
    gathered_ptr,
    gathered_stride,
    gathered_src_indices_ptr,
    sampled_token_ids_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    num_nans_ptr,
    max_num_logits_per_req,
    BLOCK_SIZE,
    NUM_REQS,
    BLOCK_ROWS=1,
    WARPS=1,
    USE_LAYOUT=False,
    *,
    _grid,
):
    if not _has_shard_work(locals()):
        return
    _unpack_sampler_ascend[(NUM_REQS,)](
        gathered_ptr,
        gathered_ptr.view(torch.int32),
        gathered_stride,
        gathered_src_indices_ptr,
        sampled_token_ids_ptr.view(torch.int32),
        num_sampled_ptr,
        num_rejected_ptr,
        num_nans_ptr,
        K=max_num_logits_per_req,
        num_warps=1,
        num_stages=1,
    )


@_ShardKernel
def _pack_logprobs_kernel(
    send_ids_ptr,
    send_ids_stride,
    send_logprobs_ptr,
    send_logprobs_stride,
    src_ids_ptr,
    src_ids_stride,
    src_logprobs_ptr,
    src_logprobs_stride,
    selected_token_ranks_ptr,
    local_cu_num_logits_ptr,
    max_num_logits_per_req,
    num_logprob_cols,
    num_src_cols,
    BLOCK_SIZE,
    NUM_REQS,
    BLOCK_ROWS=1,
    WARPS=1,
    USE_LAYOUT=False,
    PACK_RANK=False,
    *,
    _grid,
):
    if not _has_shard_work(locals()):
        return
    _launch_pack_logprobs(
        _row_view(send_ids_ptr, send_ids_stride, num_logprob_cols + 1),
        _row_view(send_logprobs_ptr, send_logprobs_stride, num_logprob_cols),
        _row_view(src_ids_ptr, src_ids_stride, num_src_cols),
        _row_view(src_logprobs_ptr, src_logprobs_stride, num_src_cols),
        selected_token_ranks_ptr,
        local_cu_num_logits_ptr,
        NUM_REQS,
        max_num_logits_per_req,
        num_logprob_cols,
        fill_unused=False,
    )


@_ShardKernel
def _unpack_logprobs_kernel(
    gathered_ids_ptr,
    gathered_ids_stride,
    gathered_logprobs_ptr,
    gathered_logprobs_stride,
    gathered_src_indices_ptr,
    cu_num_logits_ptr,
    logprob_token_ids_ptr,
    logprobs_ptr,
    selected_token_ranks_ptr,
    max_num_logits_per_req,
    num_logprob_cols,
    BLOCK_SIZE,
    NUM_REQS,
    BLOCK_ROWS=1,
    WARPS=1,
    USE_LAYOUT=False,
    *,
    _grid,
):
    if not _has_shard_work(locals()):
        return
    if not logprob_token_ids_ptr.numel():
        return
    _unpack_logprobs_ascend[(NUM_REQS, max_num_logits_per_req)](
        gathered_ids_ptr,
        gathered_ids_ptr.view(torch.int32),
        gathered_ids_stride,
        gathered_logprobs_ptr.view(torch.int32),
        gathered_logprobs_stride,
        gathered_src_indices_ptr,
        cu_num_logits_ptr,
        logprob_token_ids_ptr.view(torch.int32),
        logprobs_ptr.view(torch.int32),
        selected_token_ranks_ptr,
        max_num_logits_per_req,
        num_logprob_cols,
        num_warps=1,
        num_stages=1,
    )


def gather_sampler_output(
    local_output: SamplerOutput | None,
    metadata: BatchShardMetadata,
    device: torch.device,
    global_batch: InputBatch,
    local_batch: InputBatch,
    gather_num_nans: bool = False,
    logprobs_dims: tuple[int, int] | None = None,
) -> SamplerOutput:
    """Restore rank-major batch-sharded sampling outputs on Ascend."""
    from vllm.distributed.communication_op import tensor_model_parallel_all_gather
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    if device.type == "cpu":
        raise NotImplementedError("gather_sampler_output requires an accelerator")

    cap = metadata.max_num_reqs_per_rank
    k = metadata.max_num_logits_per_req
    local_reqs = metadata.num_local_reqs
    width = k + 2 + int(gather_num_nans)
    send = torch.empty((cap, width), dtype=torch.int64, device=device)
    local = local_output if local_reqs else None
    if cap:
        tokens = local.sampled_token_ids if local is not None else None
        src_cols = min(tokens.shape[1], k) if tokens is not None else 0
        if not src_cols:
            tokens = None
        word_copy = tokens is not None and tokens.dtype == torch.int64
        if word_copy:
            tokens = tokens.view(torch.int32)
        nans = None
        if local is not None and gather_num_nans:
            nans = local.num_nans
            assert nans is not None
        _pack_sampler_output_ascend[(cap,)](
            send,
            send.view(torch.int32),
            tokens,
            tokens.stride(0) if tokens is not None else 0,
            local.num_sampled if local is not None else None,
            local.num_rejected if local is not None else None,
            nans,
            local_batch.cu_num_logits if nans is not None else None,
            local_reqs,
            src_cols,
            WORD_COPY=word_copy,
            K=k,
            WIDTH=width,
            token_pairs=(
                _sampler_pairs(tokens, src_cols)
                if k == 65
                and not gather_num_nans
                and local_reqs == cap
                and cap % 2 == 0
                else None
            ),
            num_warps=1,
            num_stages=1,
        )
    gathered = tensor_model_parallel_all_gather(send, dim=0)

    lp = None
    if logprobs_dims is not None:
        lp = _gather_logprobs(
            local.logprobs_tensors if local is not None else None,
            metadata,
            global_batch,
            local_batch,
            logprobs_dims,
            device,
            tensor_model_parallel_all_gather,
        )

    n = metadata.gathered_src_indices.shape[0]
    tokens = torch.empty((n, k), dtype=torch.int64, device=device)
    sampled = torch.empty(n, dtype=torch.int32, device=device)
    rejected = torch.empty(n, dtype=torch.int32, device=device)
    nans = torch.empty(n, dtype=torch.int32, device=device) if gather_num_nans else None
    if n:
        _unpack_sampler_ascend[(n,)](
            gathered,
            gathered.view(torch.int32),
            gathered.stride(0),
            metadata.gathered_src_indices,
            tokens.view(torch.int32),
            sampled,
            rejected,
            nans,
            K=k,
            num_warps=1,
            num_stages=1,
        )
    return SamplerOutput(
        sampled_token_ids=tokens,
        logprobs_tensors=lp,
        num_nans=nans,
        num_sampled=sampled,
        num_rejected=rejected,
    )
