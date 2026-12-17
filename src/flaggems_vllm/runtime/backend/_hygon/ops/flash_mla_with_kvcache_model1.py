# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MODEL1 sparse decode for Hygon HCU with a BW1101/gfx938 specialization.

Each packed KV page contains 576 bytes per token (448 E4M3 NoPE values and
64 BF16 RoPE values), then eight scale bytes per token (seven UE8M0 scales
and one padding byte). The fused attention kernels dequantize inside QK,
online softmax and PV, using BF16 operands with FP32 accumulators.
Packed addresses use explicit two-dimensional TLE blocked layouts. Query
staging uses TLE shared buffers; matrix products use regular Triton dot.
Main and extra indices each address their own paged cache. An index outside
that cache's token capacity is masked in the KV loads and the softmax.

On gfx938, 128 main and up to 512 extra indices use 64-token tiles and a
native 64-partition schedule. Live lengths select direct, analytic or
cached GPU scheduling. B32 extra partitions expand into independent
request segments, longest first, retaining the original partial slots
and combine order. Single-partition requests write the final result
directly. LSE excludes the attention sink, which scales the final output.

Other supported Hygon layouts retain the original MODEL1 implementation.
The host allocates tensors, takes zero-copy views and reads metadata.
"""

import torch
import triton
import triton.experimental.tle as tle_api
import triton.experimental.tle.language as tle
import triton.language as tl

HEADS = tl.constexpr(64)
HEAD_DIM = tl.constexpr(512)
NOPE_DIM = tl.constexpr(448)
TOKEN_BYTES = tl.constexpr(576)
SCALE_BYTES = tl.constexpr(8)
LN2 = tl.constexpr(0.6931471805599453)
LOG2E = 1.4426950408889634
_BW1101_TLE_PRIMITIVES = ("gpu.set_layout", "gpu.alloc", "gpu.local_ptr")

# Compute units on the card, and the two partition counts _partition_count
# chooses between (a sweep over 80..160 puts them here).
COMPUTE_UNITS = 80
SMALL_BATCH_PARTS = 120
LARGE_BATCH_PARTS = 104
# Cost of starting a request, in tiles, when balancing partitions: a partition
# that also starts a request pays for a Q load, a first tile and a final write.
SCHEDULE_OVERHEAD = 5
# Warps per _attention program. A sweep over 4..16 puts the best at 8: fewer
# warps spill registers, more get a worse dot layout from the compiler.
ATTENTION_WARPS = 8
# No software pipelining of the tile loop. This has to be passed explicitly:
# the default would stage a tile across the loop, and registers are the limit.
ATTENTION_STAGES = 1
# _combine: heads per program and warps. One head per program spreads a few
# long requests best but launches batch*64 programs, most of which return at
# once; a sweep over 1..64 puts the best at 4.
COMBINE_HEADS = 4
COMBINE_WARPS = 4


@triton.jit
def _request_tiles(
    lengths, extra_lengths, b, HAS_EXTRA: tl.constexpr, BLOCK_N: tl.constexpr
):
    """Tiles of request b: its main tiles (at least one), then its extra tiles."""
    tiles = (tl.maximum(tl.load(lengths + b), 1) + BLOCK_N - 1) // BLOCK_N
    if HAS_EXTRA:
        tiles += (tl.maximum(tl.load(extra_lengths + b), 0) + BLOCK_N - 1) // BLOCK_N
    return tiles


@triton.jit
def _schedule(
    lengths,
    extra_lengths,
    metadata,
    split_prefix,
    batch,
    PARTS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    OVERHEAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program fills the partitions greedily: each request costs its tiles
    plus OVERHEAD, and each partition takes up to an even share of the total.
    Per partition it records the first request, its first tile, the last
    request, its end tile (exclusive), and which split of the first request
    the partition holds; split_prefix numbers every request's splits."""
    total = 0
    for b in range(batch):
        total += (
            _request_tiles(lengths, extra_lengths, b, HAS_EXTRA, BLOCK_N) + OVERHEAD
        )
    payload = (total + PARTS - 1) // PARTS + OVERHEAD
    tl.store(split_prefix, 0)
    now_idx = 0
    now_block = 0
    now_split = 0
    splits = 0
    for part in range(PARTS):
        base = metadata + part * 8
        tl.store(base, now_idx)
        tl.store(base + 1, now_block)
        tl.store(base + 4, now_split)
        remain = payload
        going = now_idx < batch
        while going:
            rest = (
                _request_tiles(lengths, extra_lengths, now_idx, HAS_EXTRA, BLOCK_N)
                - now_block
            )
            if remain >= rest + OVERHEAD:
                splits += now_split + 1
                tl.store(split_prefix + now_idx + 1, splits)
                remain -= rest + OVERHEAD
                now_idx += 1
                now_block = 0
                now_split = 0
                going = now_idx < batch
            else:
                if remain > OVERHEAD:
                    now_block += remain - OVERHEAD
                    now_split += 1
                going = False
        if now_block > 0:
            tl.store(base + 2, now_idx)
            tl.store(base + 3, now_block)
        else:
            tl.store(base + 2, now_idx - 1)
            tl.store(
                base + 3,
                _request_tiles(
                    lengths,
                    extra_lengths,
                    tl.maximum(now_idx - 1, 0),
                    HAS_EXTRA,
                    BLOCK_N,
                ),
            )


@triton.jit
def _tile_tokens(
    t,
    main_tiles,
    main_indices,
    extra_indices,
    length,
    extra_length,
    CACHE_CAPACITY: tl.constexpr,
    EXTRA_CACHE_CAPACITY: tl.constexpr,
    TOPK: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Token ids of tile t (main tiles first, then extra tiles) and which are valid."""
    is_main = t < main_tiles
    position = tl.where(is_main, t, t - main_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    token = tl.load(
        tl.where(is_main, main_indices, extra_indices) + position,
        position < tl.where(is_main, TOPK, EXTRA_TOPK),
        other=-1,
    )
    capacity = tl.where(is_main, CACHE_CAPACITY, EXTRA_CACHE_CAPACITY).to(tl.uint32)
    valid = (position < tl.where(is_main, length, extra_length)) & (
        token.to(tl.uint32) < capacity
    )
    return token, valid


@triton.jit
def _tile_bytes(
    t,
    token,
    valid,
    main_tiles,
    cache,
    page_stride,
    extra_cache,
    extra_page_stride,
    PAGE_SHIFT: tl.constexpr,
    EXTRA_PAGE_SHIFT: tl.constexpr,
    PACK_WIDE: tl.constexpr = False,
    BYTE_LOADS: tl.constexpr = False,
):
    """Tile t's packed bytes: the NoPE values as e4m3, the RoPE values as BF16,
    and the eight scale bytes as one int64."""
    d = tl.arange(0, HEAD_DIM)
    is_main = t < main_tiles
    # A select between constant page sizes keeps the divisibility of the
    # addresses visible to the compiler, so the loads stay vectorized.
    page_size = tl.where(is_main, 1 << PAGE_SHIFT, 1 << EXTRA_PAGE_SHIFT)
    page = (token >> tl.where(is_main, PAGE_SHIFT, EXTRA_PAGE_SHIFT)).to(tl.int64)
    slot = token & (page_size - 1)
    row = tl.where(is_main, cache, extra_cache) + page * tl.where(
        is_main, page_stride, extra_page_stride
    )
    data = row + slot * TOKEN_BYTES
    if PACK_WIDE:
        dword = tl.arange(0, 128)
        raw_packed = tl.load(
            data.to(tl.pointer_type(tl.uint32))[:, None] + dword[None, :],
            valid[:, None] & (dword[None, :] < NOPE_DIM // 4),
            other=0,
        )
        even_raw = tl.join(raw_packed.to(tl.uint8), (raw_packed >> 16).to(tl.uint8))
        odd_raw = tl.join(
            (raw_packed >> 8).to(tl.uint8), (raw_packed >> 24).to(tl.uint8)
        )
        raw = tl.reshape(tl.join(even_raw, odd_raw), (token.shape[0], HEAD_DIM)).to(
            tl.float8e4nv, bitcast=True
        )
        packed = tl.load(
            (data + NOPE_DIM).to(tl.pointer_type(tl.uint64))[:, None]
            + tl.arange(0, 16)[None, :],
            valid[:, None],
            other=0,
        )
        even = tl.join(packed.to(tl.uint16), (packed >> 32).to(tl.uint16))
        odd = tl.join((packed >> 16).to(tl.uint16), (packed >> 48).to(tl.uint16))
        rope = tl.reshape(tl.join(even, odd), (token.shape[0], 64)).to(
            tl.bfloat16, bitcast=True
        )
    else:
        raw = tl.load(
            data.to(tl.pointer_type(tl.float8e4nv))[:, None] + d[None, :],
            valid[:, None] & (d[None, :] < NOPE_DIM),
            other=0.0,
        )
        if BYTE_LOADS:
            # Even a BF16 load can be misaligned on an odd page or storage offset.
            ptr = (data + NOPE_DIM)[:, None] + 2 * tl.arange(0, 64)[None, :]
            lo = tl.load(ptr, valid[:, None], other=0).to(tl.uint16)
            hi = tl.load(ptr + 1, valid[:, None], other=0).to(tl.uint16)
            rope = (lo | (hi << 8)).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        else:
            rope = tl.load(
                (data + NOPE_DIM).to(tl.pointer_type(tl.bfloat16))[:, None]
                + tl.arange(0, 64)[None, :],
                valid[:, None],
                other=0.0,
            )
    # An invalid lane loads raw == 0, which dequantizes to 0 under any scale;
    # 0x0808... just keeps that scale a normal number.
    scale_ptr = row + TOKEN_BYTES * page_size + slot * SCALE_BYTES
    if BYTE_LOADS:
        byte = tl.arange(0, SCALE_BYTES)
        exponent = tl.load(scale_ptr[:, None] + byte[None, :], valid[:, None], other=8)
        scales = tl.sum(exponent.to(tl.int64) << (8 * byte[None, :]).to(tl.int64), 1)
    else:
        scales = tl.load(
            scale_ptr.to(tl.pointer_type(tl.int64)), valid, other=0x0808080808080808
        )
    return raw, rope, scales


@triton.jit
def _dequant(
    raw, rope, scales, BLOCK_N: tl.constexpr, DEQUANT_F32: tl.constexpr = False
):
    """[BLOCK_N, HEAD_DIM] BF16 tile from one tile's packed bytes."""
    d = tl.arange(0, HEAD_DIM)
    g = tl.arange(0, 8)
    exponent = ((scales[:, None] >> (8 * g[None, :]).to(tl.int64)) & 255).to(tl.int32)
    exponent = tl.reshape(
        tl.broadcast_to(exponent[:, :, None], (BLOCK_N, 8, 64)), (BLOCK_N, HEAD_DIM)
    )
    # A ue8m0 scale is a power of two, so its byte is already an FP32 exponent.
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    if DEQUANT_F32:
        value = (raw.to(tl.float32) * scale).to(tl.bfloat16)
    else:
        value = raw.to(tl.bfloat16) * scale.to(tl.bfloat16)
    # Broadcasting RoPE over the eight groups puts its 64 values exactly in the
    # last group, which is where the NoPE part ends.
    rope = tl.reshape(
        tl.broadcast_to(rope[:, None, :], (BLOCK_N, 8, 64)), (BLOCK_N, HEAD_DIM)
    )
    return tl.where(d[None, :] < NOPE_DIM, value, rope)


@triton.jit
def _sink_factor(sink, h, lse):
    """exp(lse) / (exp(lse) + exp(sink)), including sink = +-inf and lse = +inf."""
    sink_value = tl.load(sink + h)
    return tl.where(
        sink_value == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink_value - lse))
    )


@triton.jit
def _attention(
    q,
    cache,
    page_stride,
    CACHE_CAPACITY: tl.constexpr,
    indices,
    lengths,
    extra_cache,
    extra_page_stride,
    EXTRA_CACHE_CAPACITY: tl.constexpr,
    extra_indices,
    extra_lengths,
    metadata,
    split_prefix,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    batch,
    TOPK: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    EXTRA_PAGE_SHIFT: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DEQUANT_F32: tl.constexpr = False,
    MAX_SHAPE: tl.constexpr = False,
    PACK_WIDE: tl.constexpr = False,
    BYTE_LOADS: tl.constexpr = False,
):
    """One partition: for each request in its range, an online softmax over the
    partition's tiles, with Q, the KV tile and the accumulator in registers."""
    part = tl.program_id(0)
    first = tl.load(metadata + part * 8)
    if first >= batch:
        return
    first_tile = tl.load(metadata + part * 8 + 1)
    last = tl.load(metadata + part * 8 + 2)
    last_tile = tl.load(metadata + part * 8 + 3)
    first_split = tl.load(metadata + part * 8 + 4)
    h = tl.arange(0, HEADS)
    d = tl.arange(0, HEAD_DIM)
    rows = h[:, None] * HEAD_DIM + d[None, :]
    for b in range(first, last + 1):
        length = tl.load(lengths + b)
        if MAX_SHAPE:
            main_tiles = tl.cdiv(TOPK, BLOCK_N)
        else:
            main_tiles = (tl.maximum(length, 1) + BLOCK_N - 1) // BLOCK_N
        tiles = main_tiles
        extra_length = 0
        if HAS_EXTRA:
            extra_length = tl.load(extra_lengths + b)
            if MAX_SHAPE:
                tiles += tl.cdiv(EXTRA_TOPK, BLOCK_N)
            else:
                tiles += (tl.maximum(extra_length, 0) + BLOCK_N - 1) // BLOCK_N
        lo = tl.where(b == first, first_tile, 0)
        hi = tl.where(b == last, last_tile, tiles)
        main_ids = indices + b * TOPK
        extra_ids = extra_indices + b * EXTRA_TOPK
        m_i = tl.full((HEADS,), float("-inf"), tl.float32)
        l_i = tl.zeros((HEADS,), tl.float32)
        # O is accumulated transposed, see the P V dot below.
        acc_t = tl.zeros((HEAD_DIM, HEADS), tl.float32)
        for t in range(lo, hi):
            token, valid = _tile_tokens(
                t,
                main_tiles,
                main_ids,
                extra_ids,
                length,
                extra_length,
                CACHE_CAPACITY,
                EXTRA_CACHE_CAPACITY,
                TOPK,
                EXTRA_TOPK,
                BLOCK_N,
            )
            raw, rope, scales = _tile_bytes(
                t,
                token,
                valid,
                main_tiles,
                cache,
                page_stride,
                extra_cache,
                extra_page_stride,
                PAGE_SHIFT,
                EXTRA_PAGE_SHIFT,
                PACK_WIDE,
                BYTE_LOADS,
            )
            kv = _dequant(raw, rope, scales, BLOCK_N, DEQUANT_F32)
            # The transposed tile is both QK's B operand and P V's A operand,
            # so it is the only thing the compiler has to stage for the dots.
            kv_t = tl.trans(kv)
            # Q is read here rather than held across the loop; the compiler
            # hoists the load and its dot-operand staging out of it.
            q_tile = tl.load(q + b * HEADS * HEAD_DIM + rows)
            # S itself is not transposed, which keeps the softmax reduction
            # along axis 1: MFMA's output layout holds a row's columns within
            # a lane, so reducing over the KV axis stays lane-local.
            s = tl.dot(q_tile, kv_t) * scale_log2
            s = tl.where(valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp2(s - m_safe[:, None])
            alpha = tl.exp2(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, 1)
            # Rescaling first lets the MFMA accumulate straight into acc_t,
            # instead of producing a second [HEAD_DIM, HEADS] FP32 tile to add.
            # O^T = V^T P^T also spreads the dot over the warps evenly, which
            # O = P V does not: its M is only HEADS.
            acc_t *= alpha[None, :]
            acc_t = tl.dot(kv_t, tl.trans(p).to(tl.bfloat16), acc_t)
            m_i = m_new
        nonempty = (l_i != 0) if DEQUANT_F32 else (l_i > 0)
        factor = tl.where(nonempty, 1.0 / l_i, 0.0)
        log2_sum = tl.where(nonempty, m_i + tl.log2(l_i), float("-inf"))
        # Native FlashMLA reports +inf LSE for an empty or NaN denominator,
        # while the PV accumulator/output still propagates NaN cache values.
        natural = tl.where(l_i > 0, log2_sum * LN2, float("inf"))
        if MAX_SHAPE:
            whole_request = (
                tl.load(split_prefix + b + 1) - tl.load(split_prefix + b) == 1
            )
        else:
            whole_request = (lo == 0) & (hi == tiles)
        if HAS_SINK:
            # Folding the sink into the per-head factor keeps it off the
            # [HEAD_DIM, HEADS] tile. It only applies when this partition owns
            # the whole request; otherwise _combine applies it after merging.
            factor = tl.where(
                whole_request, factor * _sink_factor(sink, h, natural), factor
            )
        # Transposed indices write acc_t out without transposing it back.
        result_t = acc_t * factor[None, :]
        columns = h[None, :] * HEAD_DIM + d[:, None]
        if whole_request:
            tl.store(out + b * HEADS * HEAD_DIM + columns, result_t.to(tl.bfloat16))
            tl.store(lse + b * HEADS + h, natural)
        else:
            split = tl.load(split_prefix + b) + tl.where(b == first, first_split, 0)
            tl.store(partial + split * HEADS * HEAD_DIM + columns, result_t)
            tl.store(partial_lse + split * HEADS + h, log2_sum)


@triton.jit
def _combine(
    partial,
    partial_lse,
    split_prefix,
    sink,
    out,
    lse,
    HAS_SINK: tl.constexpr,
    GROUP: tl.constexpr,
    PRESERVE_NAN: tl.constexpr = False,
    PREFETCH_PAIR: tl.constexpr = False,
):
    """Merge a request's splits (GROUP heads per program), then apply the sink."""
    b = tl.program_id(0)
    first = tl.load(split_prefix + b)
    end = tl.load(split_prefix + b + 1)
    if end - first > 1:
        h = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
        rows = h[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
        maximum = tl.full((GROUP,), float("-inf"), tl.float32)
        denominator = tl.zeros((GROUP,), tl.float32)
        result = tl.zeros((GROUP, HEAD_DIM), tl.float32)
        if PREFETCH_PAIR:
            value0 = tl.load(partial_lse + first * HEADS + h)
            value1 = tl.load(partial_lse + (first + 1) * HEADS + h)
            result0 = tl.load(partial + first * HEADS * HEAD_DIM + rows)
            result1 = tl.load(partial + (first + 1) * HEADS * HEAD_DIM + rows)
            maximum = tl.maximum(maximum, value0)
            safe = tl.where(maximum == float("-inf"), 0.0, maximum)
            alpha = tl.exp2(float("-inf") - safe)
            weight = tl.exp2(value0 - safe)
            result = result * alpha[:, None] + result0 * weight[:, None]
            denominator = denominator * alpha + weight
            new_maximum = tl.maximum(maximum, value1)
            safe = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
            alpha = tl.exp2(maximum - safe)
            weight = tl.exp2(value1 - safe)
            result = result * alpha[:, None] + result1 * weight[:, None]
            denominator = denominator * alpha + weight
            maximum = new_maximum
            first = first + 2
        for split in range(first, end):
            value = tl.load(partial_lse + split * HEADS + h)
            new_maximum = tl.maximum(maximum, value)
            safe = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
            alpha = tl.exp2(maximum - safe)
            weight = tl.exp2(value - safe)
            result = (
                result * alpha[:, None]
                + tl.load(partial + split * HEADS * HEAD_DIM + rows) * weight[:, None]
            )
            denominator = denominator * alpha + weight
            maximum = new_maximum
        valid = (denominator != 0) if PRESERVE_NAN else (denominator > 0)
        natural = tl.where(
            denominator > 0, (tl.log2(denominator) + maximum) * LN2, float("inf")
        )
        factor = tl.where(valid, 1.0 / denominator, 0.0)
        if HAS_SINK:
            factor *= _sink_factor(sink, h, natural)
        tl.store(
            out + b * HEADS * HEAD_DIM + rows,
            (result * factor[:, None]).to(tl.bfloat16),
        )
        tl.store(lse + b * HEADS + h, natural)


def _tiles_per_request(topk, extra_topk, has_extra, block_n):
    """Tiles a request takes at this width, counted from topk rather than from
    the live lengths, which only the kernels read."""
    return -(-topk // block_n) + (-(-extra_topk // block_n) if has_extra else 0)


def _tile_width(topk, extra_topk, has_extra):
    """Tile width for this call.

    What decides it is how many tiles a *request* has: with few tiles per
    request the per-request costs dominate and the finer width spreads the
    work over the partitions better, while a request with hundreds of tiles
    wants the per-tile fixed cost halved instead.
    """
    return 16 if _tiles_per_request(topk, extra_topk, has_extra, 16) <= 64 else 32


def _partition_count(batch, tiles, has_extra):
    """How many partitions to cut the work into.

    Two counts bound the useful range. Above ``no_split`` a request no longer
    fits in one partition's payload, so it is split and pays for a combine
    pass; above ``queue`` more partitions hold work than there are compute
    units, so the surplus workgroups wait behind the first wave. Which bound
    binds depends on the batch, hence three cases: too small for a request to
    fit however it is scheduled (go wide, the split is unavoidable), fitting
    within both bounds (a little above the unit count), and large enough that
    keeping requests whole would queue (use the queueing bound).

    With an extra cache a request is hundreds of tiles and both bounds land
    just above the unit count, which leaves nothing to trade: use the count.
    """
    if has_extra:
        return COMPUTE_UNITS
    cost = tiles + SCHEDULE_OVERHEAD
    no_split = batch * cost // tiles
    queue = COMPUTE_UNITS * cost // tiles
    if no_split < COMPUTE_UNITS:
        return SMALL_BATCH_PARTS
    if no_split <= queue:
        return LARGE_BATCH_PARTS
    return queue


def _is_hygon_device():
    try:
        from flaggems_vllm import runtime

        return runtime.device.vendor_name == "hygon"
    except Exception:
        return False


def _cache_supported(cache):
    if cache.ndim != 4:
        return False
    page = cache.shape[1]
    # The single KV head is always addressed at index zero. Only the page
    # stride may contain padding between the packed blocks.
    return (
        cache.shape[2] == 1
        and cache.shape[3] == 584
        and page > 0
        and page & (page - 1) == 0
        and cache.element_size() == 1
        and cache.stride(1) == 584
        and cache.stride(3) == 1
        and (cache.shape[0] <= 1 or cache.stride(0) >= page * 584)
    )


def _aligned_pages(cache):
    # MODEL1 pages may have trailing padding. The 576-byte token pitch,
    # 448-byte RoPE offset and 8-byte scale pitch preserve uint64 alignment.
    return cache.data_ptr() % 8 == 0 and cache.stride(0) % 8 == 0


def _cache_token_capacity(cache):
    # Indices are signed int32. One unsigned comparison also rejects negatives.
    return min(cache.shape[0] * cache.shape[1], 1 << 31)


def can_use_model1_hygon(
    q,
    kv,
    indices,
    out,
    lse,
    extra_kv=None,
    extra_indices=None,
    topk_length=None,
    extra_topk_length=None,
):
    """Whether this path can serve the call; callers fall back if not."""
    if not _is_hygon_device():
        return False
    if (
        q.dtype != torch.bfloat16
        or q.ndim != 4
        or tuple(q.shape[1:]) != (1, 64, 512)
        or not q.is_contiguous()
    ):
        return False
    if indices is None or not indices.is_contiguous():
        return False
    if topk_length is None or not _cache_supported(kv):
        return False
    if out is not None and (
        out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous()
    ):
        return False
    if lse is not None and (lse.dtype != torch.float32 or not lse.is_contiguous()):
        return False
    if extra_kv is not None:
        if (
            extra_indices is None
            or not extra_indices.is_contiguous()
            or extra_topk_length is None
            or not _cache_supported(extra_kv)
        ):
            return False
    return True


def sparse_decode_model1_hygon(
    q,
    kv,
    indices,
    *,
    attn_sink,
    topk_length,
    extra_kv,
    extra_indices,
    extra_topk_length,
    out,
    lse,
    sm_scale,
    sched_meta=None,
):
    """Writes out [B, 1, 64, 512] and lse [B, 64, 1]. The tile schedule is kept
    in sched_meta.tile_scheduler_metadata / num_splits and reused while set."""
    batch = q.shape[0]
    has_extra = extra_kv is not None
    # Prefill flattens query tokens, so its batch can exceed the request count.
    # Keep BW1101's native tile/partition rules for those rows as well.
    if (
        triton.runtime.driver.active.get_current_target().arch == "gfx938"
        and indices.shape[-1] == 128
        and (not has_extra or extra_indices.shape[-1] == 512)
    ):
        sparse_decode_native_flow(
            q,
            kv,
            indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_kv=extra_kv,
            extra_indices=extra_indices,
            extra_topk_length=extra_topk_length,
            out=out,
            lse=lse,
            sm_scale=sm_scale,
            sched_meta=sched_meta,
        )
        return
    kv = kv.view(torch.uint8)
    extra_cache = extra_kv.view(torch.uint8) if has_extra else kv
    extra_indices = extra_indices if has_extra else indices
    extra_lengths = extra_topk_length if has_extra else topk_length
    topk, extra_topk = indices.shape[-1], extra_indices.shape[-1]
    block_n = _tile_width(topk, extra_topk, has_extra)
    if sched_meta is not None and sched_meta.tile_scheduler_metadata is not None:
        metadata, split_prefix = (
            sched_meta.tile_scheduler_metadata,
            sched_meta.num_splits,
        )
        # The cached schedule was built for this many partitions.
        parts = metadata.shape[0]
    else:
        parts = _partition_count(
            batch, _tiles_per_request(topk, extra_topk, has_extra, block_n), has_extra
        )
        metadata = torch.empty((parts, 8), dtype=torch.int32, device=q.device)
        split_prefix = torch.empty((batch + 1,), dtype=torch.int32, device=q.device)
        # The schedule counts tiles, so it has to use the same width.
        _schedule[(1,)](
            topk_length,
            extra_lengths,
            metadata,
            split_prefix,
            batch,
            parts,
            has_extra,
            SCHEDULE_OVERHEAD,
            block_n,
            num_warps=1,
        )
        if sched_meta is not None:
            sched_meta.tile_scheduler_metadata, sched_meta.num_splits = (
                metadata,
                split_prefix,
            )
    # Every partition adds at most one split beyond one per request.
    partial = torch.empty(
        (batch + parts, 64, 512), dtype=torch.float32, device=q.device
    )
    partial_lse = torch.empty((batch + parts, 64), dtype=torch.float32, device=q.device)
    sink = attn_sink if attn_sink is not None else lse
    _attention[(parts,)](
        q,
        kv,
        kv.stride(0),
        _cache_token_capacity(kv),
        indices,
        topk_length,
        extra_cache,
        extra_cache.stride(0),
        _cache_token_capacity(extra_cache),
        extra_indices,
        extra_lengths,
        metadata,
        split_prefix,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        sm_scale * LOG2E,
        batch,
        topk,
        kv.shape[1].bit_length() - 1,
        has_extra,
        extra_topk,
        extra_cache.shape[1].bit_length() - 1,
        attn_sink is not None,
        block_n,
        BYTE_LOADS=not (_aligned_pages(kv) and _aligned_pages(extra_cache)),
        num_warps=ATTENTION_WARPS,
        num_stages=ATTENTION_STAGES,
    )
    _combine[(batch, 64 // COMBINE_HEADS)](
        partial,
        partial_lse,
        split_prefix,
        sink,
        out,
        lse,
        attn_sink is not None,
        COMBINE_HEADS,
        num_warps=COMBINE_WARPS,
    )


@triton.jit
def schedule_max_shape(
    metadata,
    prefix,
    batch,
    PARTS: tl.constexpr,
    TOPK: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    OVERHEAD: tl.constexpr,
    BK: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(max(TOPK, 1), BK) + (
        triton.cdiv(EXTRA_TOPK, BK) if HAS_EXTRA else 0
    )
    payload = tl.cdiv(batch * (tiles + OVERHEAD), PARTS) + OVERHEAD
    tl.store(prefix, 0)
    now_idx = 0
    now_block = 0
    now_split = 0
    splits = 0
    for part in range(PARTS):
        base = metadata + part * 8
        tl.store(base, now_idx)
        tl.store(base + 1, now_block)
        tl.store(base + 4, now_split)
        remain = payload
        going = now_idx < batch
        while going:
            rest = tiles - now_block
            if remain >= rest + OVERHEAD:
                splits += now_split + 1
                tl.store(prefix + now_idx + 1, splits)
                remain -= rest + OVERHEAD
                now_idx += 1
                now_block = 0
                now_split = 0
                going = now_idx < batch
            else:
                if remain > OVERHEAD:
                    now_block += remain - OVERHEAD
                    now_split += 1
                going = False
        if now_block > 0:
            tl.store(base + 2, now_idx)
            tl.store(base + 3, now_block)
        else:
            tl.store(base + 2, now_idx - 1)
            tl.store(base + 3, tiles)


@triton.jit
def _order_segments(
    lengths,
    extra_lengths,
    metadata,
    scratch,
    batch,
    PARTS: tl.constexpr,
    BK: tl.constexpr,
):
    """Expand native partitions into independent request segments, longest first."""
    # At most one extra split per partition boundary. 96 slots fit the
    # single-wave sort below on this B32 / 64-partition dispatch.
    tl.static_assert(PARTS == 64)
    part = tl.arange(0, PARTS)
    start_request = tl.load(metadata + part * 8)
    start_tile = tl.load(metadata + part * 8 + 1)
    last_request = tl.load(metadata + part * 8 + 2)
    end_tile = tl.load(metadata + part * 8 + 3)
    count = tl.maximum(last_request - start_request + 1, 0)
    first_slot = tl.cumsum(count, 0) - count
    total = tl.sum(count, 0)
    slots = batch + PARTS
    queue = scratch + slots * 3
    for offset in range(tl.max(count, 0)):
        valid = offset < count
        request = start_request + offset
        main_length = tl.load(lengths + request, valid, other=0)
        extra_length = tl.load(extra_lengths + request, valid, other=0)
        tiles = tl.cdiv(tl.maximum(main_length, 1), BK) + tl.cdiv(
            tl.maximum(extra_length, 0), BK
        )
        begin = tl.where(offset == 0, start_tile, 0)
        end = tl.where(request == last_request, end_tile, tiles)
        record = scratch + (first_slot + offset) * 3
        tl.store(record, request, valid)
        tl.store(record + 1, begin, valid)
        tl.store(record + 2, end, valid)
    tl.debug_barrier()
    slot = tl.arange(0, 128)
    requests = tl.load(scratch + slot * 3, slot < total, other=0)
    starts = tl.load(scratch + slot * 3 + 1, slot < total, other=0)
    ends = tl.load(scratch + slot * 3 + 2, slot < total, other=0)
    # The low seven bits break ties by original slot. Combine still reads
    # those original slots in the native order, independent of CTA order.
    keys = tl.where(slot < total, (ends - starts) * 128 + 127 - slot, -1)
    order = 127 - (tl.sort(keys, descending=True) & 127)
    record = queue + slot * 4
    tl.store(
        record,
        tl.where(slot < total, tl.gather(requests, order, axis=0), batch),
        slot < slots,
    )
    tl.store(record + 1, tl.gather(starts, order, axis=0), slot < total)
    tl.store(record + 2, tl.gather(ends, order, axis=0), slot < total)
    tl.store(record + 3, order, slot < total)


@triton.jit
def schedule_if_changed(
    lengths,
    extra_lengths,
    metadata,
    prefix,
    previous,
    batch,
    PARTS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    OVERHEAD: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_B: tl.constexpr,
    SORT_SEGMENTS: tl.constexpr = False,
):
    b = tl.arange(0, BLOCK_B)
    current = tl.load(lengths + b, b < batch, other=0)
    old = tl.load(previous + 1 + b, b < batch, other=0)
    changed = tl.sum((current != old).to(tl.int32), 0) != 0
    if HAS_EXTRA:
        extra = tl.load(extra_lengths + b, b < batch, other=0)
        old_extra = tl.load(previous + 1 + batch + b, b < batch, other=0)
        changed |= tl.sum((extra != old_extra).to(tl.int32), 0) != 0
    initialized = tl.load(previous)
    if (initialized == 0) | changed:
        _schedule(
            lengths,
            extra_lengths,
            metadata,
            prefix,
            batch,
            PARTS,
            HAS_EXTRA,
            OVERHEAD,
            BK,
        )
        if SORT_SEGMENTS:
            _order_segments(
                lengths,
                extra_lengths,
                metadata,
                previous + 1 + 2 * batch,
                batch,
                PARTS,
                BK,
            )
        tl.store(previous + 1 + b, current, b < batch)
        if HAS_EXTRA:
            tl.store(previous + 1 + batch + b, extra, b < batch)
        tl.store(previous, 1)


@triton.jit
def packed_scaled_pair(raw, factor, HIGH: tl.constexpr = False):
    convert: tl.constexpr = (
        "v_cvt_pk_f32_fp8_sdwa $0, $1 src0_sel:WORD_1"
        if HIGH
        else "v_cvt_pk_f32_fp8 $0, $1"
    )
    pair = tl.inline_asm_elementwise(
        convert, constraints="=v,v", args=[raw], dtype=tl.uint64, is_pure=True, pack=1
    )
    bf16 = tl.inline_asm_elementwise(
        "v_perm_b32 $0, $1, $2, $3",
        constraints="=v,v,v,s",
        args=[(pair >> 32).to(tl.uint32), pair.to(tl.uint32), 117834498],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return tl.inline_asm_elementwise(
        "v_pk_mul_bf16 $0, $1, $2",
        constraints="=v,v,v",
        args=[bf16, factor],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def dequant_matrix_pairs(raw, rope0, rope1, scales, dw, START: tl.constexpr):
    e0 = (scales >> 8 * (START // 64) & 255).to(tl.uint32)
    e1 = (scales >> 8 * (START // 64 + 1) & 255).to(tl.uint32)
    e = tl.where(dw < 16, e0, e1)
    factor = e << 23 | e << 7
    p0 = packed_scaled_pair(raw, factor)
    p1 = packed_scaled_pair(raw, factor, True)
    if START == 384:
        # Insert RoPE while each word still contains two adjacent BF16 values.
        p0 = tl.where(dw < 16, p0, rope0)
        p1 = tl.where(dw < 16, p1, rope1)
    return (p0, p1)


@triton.jit
def fetch_packed_qk_tensor4(data, scale_bytes, valid, dw):
    ptr = data.to(tl.pointer_type(tl.uint32))
    r0 = tl.load(ptr + dw, valid, other=0)
    r1 = tl.load(ptr + 32 + dw, valid, other=0)
    r2 = tl.load(ptr + 64 + dw, valid, other=0)
    tail = tl.max_constancy(valid & (dw < 16), [1, 1, 4, 4])
    r3 = tl.load(ptr + 96 + dw, tail, other=0)
    rp = (data + 448).to(tl.pointer_type(tl.uint64)) + dw % 16
    rope = tl.load(rp, valid, other=0)
    rope0 = rope.to(tl.uint32)
    rope1 = (rope >> 32).to(tl.uint32)
    scales = tl.load(
        scale_bytes.to(tl.pointer_type(tl.int64)), valid, other=578721382704613384
    )
    return r0, r1, r2, r3, rope0, rope1, scales


@triton.jit
def permute_qk_tensor4(x):
    return tl.reshape(tl.permute(x, (0, 1, 3, 2)), (64, 32), can_reorder=False)


@triton.jit
def pv_pair_offset(f, k):
    return (
        (f & 1)
        | (k & 6)
        | ((f & 2) << 2)
        | ((((f >> 2) ^ (f >> 3) ^ (f >> 5)) & 1) << 4)
        | ((k & 1) << 5)
        | ((f & 16) << 2)
        | ((f & 8) << 4)
        | ((f & 32) << 3)
        | ((k & 24) << 6)
        | ((f & 64) << 5)
    )


@triton.jit
def vector_pair_address(offset):
    # Move the low token-pair bit down beside the token bit. The two
    # 64-bit words held by each read lane then have consecutive addresses.
    pair_bit = (offset & 32) >> 4
    high_bit = (offset & 2) << 4
    bank_bit = (offset & 16) ^ ((offset & 2) << 3)
    address = (offset & ~(2 | 16 | 32)) | pair_bit | high_bit | bank_bit
    return address ^ (((address >> 7) & 1) * 20)


@triton.jit
def write_value_fragment(buffer, p0, p1, dw, store_n, WM: tl.constexpr):
    layout: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 1, 1, 4], [16, 1, 4, 1], [4 * WM, 1, 1, 1], [3, 0, 2, 1]
    )
    p0 = tle.gpu.set_layout(p0, layout)
    p1 = tle.gpu.set_layout(p1, layout)
    # Each pair of tokens contributes two adjacent 32-bit words. Load
    # them together, then select the required feature halfword.
    offset = vector_pair_address(pv_pair_offset(4 * dw, store_n // 2)) + (store_n & 1)
    ptr = tle.gpu.local_ptr(buffer, (offset,), [64, 2, 4, 4])
    tl.store(tl.join(ptr, ptr + 8), tl.join(p0, p1))


@triton.jit
def read_value_fragment(buffer, read_n, read_f):
    pair_words = tle.gpu.alloc(
        [2048],
        dtype=tl.uint64,
        layout=tle.gpu.swizzled_shared_layout(1, 1, 1, [0], [1], [1], [1], [0]),
        scope=tle.gpu.smem,
        alias=buffer,
        nv_mma_shared_layout=False,
    )
    offset = vector_pair_address(pv_pair_offset(read_f & -2, read_n & -2))
    aligned = tl.multiple_of(offset // 2, [1, 2])
    ptr = tle.gpu.local_ptr(pair_words, (aligned,), [128, 32])
    ptr = tl.multiple_of(ptr, [1, 16])
    index = tl.max_contiguous(ptr + (read_n & 1), [1, 2])
    bits = tl.load(index)
    selector = tl.where((read_f & 1) == 0, 0x05040100, 0x07060302)
    words = tl.inline_asm_elementwise(
        "v_perm_b32 $0, $1, $2, $3",
        constraints="=v,v,v,v",
        args=[(bits >> 32).to(tl.uint32), bits.to(tl.uint32), selector],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    low = words.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    high = (words >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    value = tl.reshape(tl.join(low, high), (128, 64), can_reorder=False)
    return value


@triton.jit
def stage_pv_pairs(
    buffer,
    p0,
    p1,
    dw,
    store_n,
    read_n,
    read_f,
    WM: tl.constexpr,
):
    write_value_fragment(buffer, p0, p1, dw, store_n, WM)
    tl.debug_barrier()
    value = read_value_fragment(buffer, read_n, read_f)
    tl.debug_barrier()
    return value


@triton.jit
def read_query_pairs(
    query, h, d, BH: tl.constexpr, START: tl.constexpr, GLOBAL_Q: tl.constexpr
):
    if GLOBAL_Q:
        ptr = query + h * 128 + d + START
    else:
        aligned = tl.multiple_of(d + START - (d & 1), [1, 1, 1, 1, 2])
        ptr = tle.gpu.local_ptr(query, (h, aligned), [4, BH, 2, 4, 4])
        ptr = tl.multiple_of(ptr, [1, 1, 1, 1, 16])
        ptr = tl.max_contiguous(ptr + (d & 1), [1, 1, 1, 1, 2])
    # Read four adjacent BF16 values together, then arrange them in the
    # same lane order as the packed keys before the matrix product.
    packed = tl.load(ptr)
    words = tl.join(packed.to(tl.uint32), (packed >> 32).to(tl.uint32))
    words = tl.reshape(
        tl.permute(words, (0, 1, 2, 4, 3, 5)), (4, BH, 64), can_reorder=False
    )
    lo = words.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    hi = (words >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    return tl.reshape(tl.join(lo, hi), (4, BH, 128), can_reorder=False)


@triton.jit
def qk_from_packed_pairs(query, p0, p1, score):
    p0, p1 = permute_qk_tensor4(p0), permute_qk_tensor4(p1)
    pairs = tl.join(p0, p1)
    lo = pairs.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    hi = (pairs >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    value = tl.reshape(tl.join(lo, hi), (64, 128), can_reorder=False)
    key = tl.permute(tl.reshape(value, (4, 16, 128), can_reorder=False), (0, 2, 1))
    return tl.dot(query, key, score, input_precision="ieee")


@triton.jit
def _add_i32(a, b):
    return a + b


@triton.jit
def store_fragment_resident(value, pointer, BF16: tl.constexpr):
    # Keep the per-lane accumulator layout through the global write.
    address = pointer.to(tl.uint64)
    if BF16:
        bits = value.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        store: tl.constexpr = "global_store_short $2, $1, off"
    else:
        bits = value.to(tl.uint32, bitcast=True)
        store: tl.constexpr = "global_store_dword $2, $1, off"
    tl.inline_asm_elementwise(
        store,
        "=v,v,v,~{memory}",
        [bits, address],
        tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def attention_raw_resident(
    q,
    cache,
    stride,
    CACHE_CAPACITY: tl.constexpr,
    indices,
    lengths,
    extra_cache,
    extra_stride,
    EXTRA_CACHE_CAPACITY: tl.constexpr,
    extra_indices,
    extra_lengths,
    meta,
    prefix,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    batch,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    MAX_SHAPE: tl.constexpr = False,
    FIXED_TILES: tl.constexpr = 0,
    FIXED_SPLITS: tl.constexpr = 0,
    SHORT_LIMIT: tl.constexpr = 0,
    ANALYTIC_B: tl.constexpr = 0,
    NATIVE_LANES: tl.constexpr = False,
    ORDERED_SEGMENTS: tl.constexpr = False,
    GLOBAL_Q: tl.constexpr = False,
    B16_MAIN: tl.constexpr = False,
    DEN_STAGE: tl.constexpr = 0,
    EARLY_INDICES: tl.constexpr = False,
):
    tl.static_assert(BK == 64 and (BH == 16) | (BH == 32) | (BH == 64))
    wm: tl.constexpr = BH // 16
    qh = tl.arange(0, BH)
    ng = tl.arange(0, 64)
    qk_load_words: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 1, 1, 4], [16, 1, 4, 1], [4 * wm, 1, 1, 1], [3, 0, 2, 1]
    )
    packed_grid = tle.gpu.set_layout(
        tl.reshape(tl.arange(0, 2048), (64, 2, 4, 4), can_reorder=False), qk_load_words
    )
    word_n = tl.max_constancy(packed_grid // 32, [1, 2, 4, 4])
    word_d = tl.max_contiguous(
        tl.multiple_of(packed_grid % 32, [1, 1, 1, 4]), [1, 1, 1, 4]
    )
    pv_words: tl.constexpr = tle.gpu.BlockEncoding([1, 2], [16, 4], [4 * wm, 1], [0, 1])
    pv_grid = tle.gpu.set_layout(
        tl.reshape(tl.arange(0, 4096), (128, 32), can_reorder=False), pv_words
    )
    pv_feature = pv_grid // 32
    pv_n = pv_grid % 32
    h = tl.arange(0, BH)
    vd = tl.arange(0, 128)
    hv = tl.arange(0, BH)
    part = tl.program_id(1)
    if ORDERED_SEGMENTS:
        first = tl.load(meta + part * 4)
        if first >= batch:
            return
        begin = tl.load(meta + part * 4 + 1)
        end = tl.load(meta + part * 4 + 2)
        partial_slot = tl.load(meta + part * 4 + 3)
        request_count = 1
        split0 = 0
    elif ANALYTIC_B:
        bi = tl.arange(0, ANALYTIC_B)
        lens = tl.load(lengths + bi, bi < batch, other=0)
        if HAS_EXTRA:
            extra_lens = tl.load(extra_lengths + bi, bi < batch, other=0)
        if ANALYTIC_B == 32 and HAS_EXTRA and TOPK == 128 and EXTRA_TOPK == 512:
            incomplete = (lens != TOPK) | (extra_lens != EXTRA_TOPK)
            uniform_full = (batch == 24) & (
                tl.max((incomplete & (bi < batch)).to(tl.int32), 0) == 0
            )
        else:
            uniform_full: tl.constexpr = False
        if uniform_full:
            # A full B24 row has ten tiles under the native schedule.
            # Dispatch the six-tile partitions first, keeping their original
            # slots for the numerical combine.
            part = tl.where(
                part < 48, (part % 24) * 2 + (part >= 24).to(tl.int32), part
            )
            first = tl.minimum(part // 2, batch)
            before = first * 2
            total = batch * 2
            split0 = part - before
            begin = split0 * 6
            last_tile = 10
            end = tl.minimum(begin + 6, last_tile)
        else:
            counts = tl.cdiv(tl.maximum(lens, 1), BK)
            if HAS_EXTRA:
                counts += tl.cdiv(tl.maximum(extra_lens, 0), BK)
            cost_sum = tl.sum(tl.where(bi < batch, counts + 5, 0), 0)
            capacity = tl.cdiv(cost_sum, 64)
            splits = tl.where(bi < batch, tl.cdiv(counts, capacity), 0)
            ends = tl.associative_scan(splits, 0, _add_i32)
            first = tl.sum(((bi < batch) & (ends <= part)).to(tl.int32), 0)
            before = tl.max(tl.where(ends <= part, ends, 0), 0)
            total = tl.max(ends, 0)
            split0 = part - before
            begin = split0 * capacity
            last_tile = tl.sum(
                tl.where(bi == tl.minimum(first, batch - 1), counts, 0), 0
            )
            end = tl.minimum(begin + capacity, last_tile)
        if tl.program_id(0) == 0:
            active = first < batch
            tl.store(meta + part * 8, first)
            tl.store(meta + part * 8 + 1, tl.where(active, begin, 0))
            tl.store(meta + part * 8 + 2, tl.minimum(first, batch - 1))
            tl.store(meta + part * 8 + 3, tl.where(active, end, last_tile))
            tl.store(meta + part * 8 + 4, tl.where(active, split0, 0))
            if active and split0 == 0:
                tl.store(prefix + first, before)
            if part == 0:
                tl.store(prefix + batch, total)
        if first >= batch:
            return
        request_count = 1
    elif FIXED_TILES:
        tl.static_assert(MAX_SHAPE and FIXED_SPLITS > 0)
        first = part // FIXED_SPLITS
        request_count = 1
        split0 = part % FIXED_SPLITS
        begin = split0 * FIXED_TILES
        end = begin + FIXED_TILES
    else:
        first = tl.load(meta + part * 8)
        if first >= batch:
            return
        begin = tl.load(meta + part * 8 + 1)
        last = tl.load(meta + part * 8 + 2)
        end = tl.load(meta + part * 8 + 3)
        split0 = tl.load(meta + part * 8 + 4)
        request_count = 1 if SHORT_LIMIT else last - first + 1
    base_h = tl.program_id(0) * BH
    if HAS_SINK and B16_MAIN:
        early_sink = tl.load(sink + base_h + h)
    for request in range(request_count):
        b = first + request
        length = tl.load(lengths + b)
        if FIXED_SPLITS == 1 and not B16_MAIN:
            if tl.program_id(0) == 0:
                tl.store(meta + part * 8 + 3, tl.cdiv(tl.maximum(length, 1), BK))
        if MAX_SHAPE:
            main_tiles = tl.cdiv(TOPK, BK)
        else:
            main_tiles = tl.cdiv(tl.maximum(length, 1), BK)
        extra_length = 0
        if HAS_EXTRA:
            extra_length = tl.load(extra_lengths + b)
        if MAX_SHAPE:
            tiles = main_tiles + (tl.cdiv(EXTRA_TOPK, BK) if HAS_EXTRA else 0)
        else:
            tiles = main_tiles + tl.cdiv(tl.maximum(extra_length, 0), BK)
        if FIXED_TILES:
            lo = begin
            hi = end
        else:
            lo = tl.where(request == 0, begin, 0)
            hi = tl.where(request == request_count - 1, end, tiles)
        ids = indices + b * TOPK
        extra_ids = extra_indices + b * EXTRA_TOPK
        if EARLY_INDICES:
            indices0 = tl.load(ids + ng)
            indices1 = tl.load(ids + 64 + ng)
            packed0 = tl.load(ids + word_n)
            packed1 = tl.load(ids + 64 + word_n)
        m = tl.full((BH,), float("-inf"), tl.float32)
        den = tl.full((BH,), 0.0, tl.float32)
        a0 = tl.full((128, BH), 0.0, tl.float32)
        a1 = tl.full((128, BH), 0.0, tl.float32)
        a2 = tl.full((128, BH), 0.0, tl.float32)
        a3 = tl.full((128, BH), 0.0, tl.float32)
        if GLOBAL_Q:
            query_source = q.to(tl.pointer_type(tl.uint64)) + (b * 64 + base_h) * 128
        else:
            q_words = tl.arange(0, 128)
            query = tl.load(
                q.to(tl.pointer_type(tl.uint64))
                + b * 64 * 128
                + (base_h + qh[:, None]) * 128
                + q_words[None, :]
            )
            query_source = tle.gpu.alloc(
                [BH, 128],
                dtype=tl.uint64,
                layout=tle.gpu.swizzled_shared_layout(
                    2, 1, 4, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                ),
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                alignment_bytes=16,
            )
            query_ptrs = tle.gpu.local_ptr(
                query_source, (qh[:, None], q_words[None, :]), [BH, 128]
            )
            tl.store(query_ptrs, query)
            tl.debug_barrier()
        q_layout: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 1, 1, 4],
            [1, 16, 1, 4, 1],
            [4, wm, 1, 1, 1],
            [4, 1, 3, 0, 2],
        )
        q_grid = tle.gpu.set_layout(
            tl.broadcast_to(
                tl.reshape(tl.arange(0, BH * 32), (1, BH, 2, 4, 4)),
                (4, BH, 2, 4, 4),
            ),
            q_layout,
        )
        q_read_h = tl.max_constancy(q_grid // 32, [1, 1, 2, 4, 4])
        q_read_d = tl.max_contiguous(
            tl.multiple_of(q_grid % 32, [1, 1, 1, 1, 4]), [1, 1, 1, 1, 4]
        )
        q0 = read_query_pairs(query_source, q_read_h, q_read_d, BH, 0, GLOBAL_Q)
        q1 = read_query_pairs(query_source, q_read_h, q_read_d, BH, 32, GLOBAL_Q)
        q2 = read_query_pairs(query_source, q_read_h, q_read_d, BH, 64, GLOBAL_Q)
        q3 = read_query_pairs(query_source, q_read_h, q_read_d, BH, 96, GLOBAL_Q)
        pv_layout: tl.constexpr = tle.gpu.swizzled_shared_layout(
            1, 1, 1, [0], [1], [1], [1], [0]
        )
        if GLOBAL_Q:
            pv_buffer = tle.gpu.alloc(
                [4096],
                dtype=tl.uint32,
                layout=pv_layout,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                alignment_bytes=16,
            )
        else:
            tl.debug_barrier()
            pv_buffer = tle.gpu.alloc(
                [4096],
                dtype=tl.uint32,
                layout=pv_layout,
                scope=tle.gpu.smem,
                alias=query_source,
                nv_mma_shared_layout=False,
            )
        if B16_MAIN:
            pv_second = tle.gpu.alloc(
                [4096],
                dtype=tl.uint32,
                layout=pv_layout,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                alignment_bytes=16,
            )
        for tile in (tl.static_range if SHORT_LIMIT else range)(
            0 if FIXED_TILES or SHORT_LIMIT else lo,
            SHORT_LIMIT if SHORT_LIMIT else FIXED_TILES if FIXED_TILES else hi,
        ):
            t = lo + tile if FIXED_SPLITS > 1 or SHORT_LIMIT else tile
            if not SHORT_LIMIT or tile == 0 or t < hi:
                main = True if B16_MAIN else t < main_tiles
                token_limit = tl.where(main, CACHE_CAPACITY, EXTRA_CACHE_CAPACITY).to(
                    tl.uint32
                )
                active_length = tl.where(main, length, extra_length)
                pos = tl.where(main, t, t - main_tiles) * 64 + ng
                if EARLY_INDICES:
                    token = tl.where(tile == 0, indices0, indices1)
                else:
                    token = tl.load(
                        tl.where(main, ids, extra_ids) + pos,
                        pos < tl.where(main, TOPK, EXTRA_TOPK),
                        other=-1,
                    )
                valid = (token.to(tl.uint32) < token_limit) & (pos < active_length)
                pos_m = tl.where(main, t, t - main_tiles) * 64 + word_n
                if EARLY_INDICES:
                    token_m = tl.where(tile == 0, packed0, packed1)
                else:
                    token_m = tl.load(
                        tl.where(main, ids, extra_ids) + pos_m,
                        pos_m < tl.where(main, TOPK, EXTRA_TOPK),
                        other=-1,
                    )
                token_m = tl.max_constancy(token_m, [1, 2, 4, 4])
                valid_m = tl.max_constancy(
                    (token_m.to(tl.uint32) < token_limit) & (pos_m < active_length),
                    [1, 2, 4, 4],
                )
                token_m = tl.where(valid_m, token_m, 0)
                page_size = tl.where(main, 1 << PAGE, 1 << EXTRA_PAGE)
                page_m = (token_m >> tl.where(main, PAGE, EXTRA_PAGE)).to(tl.int64)
                slot_m = token_m & page_size - 1
                row_m = tl.where(main, cache, extra_cache) + page_m * tl.where(
                    main, stride, extra_stride
                )
                data_m = row_m + slot_m * 576
                scales_m = row_m + page_size * 576 + slot_m * 8
                (r0, r1, r2, r3, rope0, rope1, scales) = fetch_packed_qk_tensor4(
                    data_m, scales_m, valid_m, word_d
                )
                (raw0, raw1, raw2, raw3) = (r0, r1, r2, r3)
                (raw_rope0, raw_rope1, raw_scales) = (rope0, rope1, scales)
                score = tl.full((4, BH, 16), 0.0, tl.float32)
                p20, p21 = dequant_matrix_pairs(
                    raw2, raw_rope0, raw_rope1, raw_scales, word_d, 256
                )
                score = qk_from_packed_pairs(q2, p20, p21, score)
                p30, p31 = dequant_matrix_pairs(
                    raw3, raw_rope0, raw_rope1, raw_scales, word_d, 384
                )
                score = qk_from_packed_pairs(q3, p30, p31, score)
                p00, p01 = dequant_matrix_pairs(
                    raw0, raw_rope0, raw_rope1, raw_scales, word_d, 0
                )
                score = qk_from_packed_pairs(q0, p00, p01, score)
                p10, p11 = dequant_matrix_pairs(
                    raw1, raw_rope0, raw_rope1, raw_scales, word_d, 128
                )
                score = qk_from_packed_pairs(q1, p10, p11, score)
                score = tl.reshape(
                    tl.permute(score, (1, 0, 2)), (BH, 64), can_reorder=False
                )
                valid_q = valid
                score = tl.where(valid_q[None, :], score, float("-inf"))
                new_m = tl.maximum(m, tl.max(score, 1))
                safe = tl.where(new_m == float("-inf"), 0.0, new_m)
                p = tl.exp2(tl.fma(score, scale_log2, -(safe * scale_log2)[:, None]))
                alpha = tl.exp2((m - safe) * scale_log2)
                if DEN_STAGE == 0:
                    den = den * alpha + tl.sum(p, 1)
                prob = tl.permute(p.to(tl.bfloat16), (1, 0))
                av = alpha
                if B16_MAIN:
                    # The next fragment may be written while the current buffer is read.
                    write_value_fragment(pv_buffer, p20, p21, word_d, word_n, wm)
                    tl.debug_barrier()
                    write_value_fragment(pv_second, p10, p11, word_d, word_n, wm)
                    a2 = tl.dot(
                        read_value_fragment(pv_buffer, pv_n, pv_feature),
                        prob,
                        a2 * av[None, :],
                        input_precision="ieee",
                    )
                    tl.debug_barrier()
                    write_value_fragment(pv_buffer, p00, p01, word_d, word_n, wm)
                    a1 = tl.dot(
                        read_value_fragment(pv_second, pv_n, pv_feature),
                        prob,
                        a1 * av[None, :],
                        input_precision="ieee",
                    )
                    tl.debug_barrier()
                    write_value_fragment(pv_second, p30, p31, word_d, word_n, wm)
                    a0 = tl.dot(
                        read_value_fragment(pv_buffer, pv_n, pv_feature),
                        prob,
                        a0 * av[None, :],
                        input_precision="ieee",
                    )
                    tl.debug_barrier()
                    a3 = tl.dot(
                        read_value_fragment(pv_second, pv_n, pv_feature),
                        prob,
                        a3 * av[None, :],
                        input_precision="ieee",
                    )
                else:
                    # Reuse the BF16 third quarter from QK before staging the other values.
                    a2 = tl.dot(
                        stage_pv_pairs(
                            pv_buffer,
                            p20,
                            p21,
                            word_d,
                            word_n,
                            pv_n,
                            pv_feature,
                            wm,
                        ),
                        prob,
                        a2 * av[None, :],
                        input_precision="ieee",
                    )
                    if DEN_STAGE == 1:
                        den = den * alpha + tl.sum(p, 1)
                    if NATIVE_LANES:
                        a1 = tl.dot(
                            stage_pv_pairs(
                                pv_buffer,
                                p10,
                                p11,
                                word_d,
                                word_n,
                                pv_n,
                                pv_feature,
                                wm,
                            ),
                            prob,
                            a1 * av[None, :],
                            input_precision="ieee",
                        )
                        a0 = tl.dot(
                            stage_pv_pairs(
                                pv_buffer,
                                p00,
                                p01,
                                word_d,
                                word_n,
                                pv_n,
                                pv_feature,
                                wm,
                            ),
                            prob,
                            a0 * av[None, :],
                            input_precision="ieee",
                        )
                        a3 = tl.dot(
                            stage_pv_pairs(
                                pv_buffer,
                                p30,
                                p31,
                                word_d,
                                word_n,
                                pv_n,
                                pv_feature,
                                wm,
                            ),
                            prob,
                            a3 * av[None, :],
                            input_precision="ieee",
                        )
                    else:
                        a0 = tl.dot(
                            stage_pv_pairs(
                                pv_buffer,
                                p00,
                                p01,
                                word_d,
                                word_n,
                                pv_n,
                                pv_feature,
                                wm,
                            ),
                            prob,
                            a0 * av[None, :],
                            input_precision="ieee",
                        )
                        a1 = tl.dot(
                            stage_pv_pairs(
                                pv_buffer,
                                p10,
                                p11,
                                word_d,
                                word_n,
                                pv_n,
                                pv_feature,
                                wm,
                            ),
                            prob,
                            a1 * av[None, :],
                            input_precision="ieee",
                        )
                        a3 = tl.dot(
                            stage_pv_pairs(
                                pv_buffer,
                                p30,
                                p31,
                                word_d,
                                word_n,
                                pv_n,
                                pv_feature,
                                wm,
                            ),
                            prob,
                            a3 * av[None, :],
                            input_precision="ieee",
                        )
                if DEN_STAGE == 2:
                    den = den * alpha + tl.sum(p, 1)
                if not SHORT_LIMIT:
                    tl.debug_barrier()
                m = new_m
        factor = tl.where(den != 0, 1.0 / den, 0.0)
        logs = tl.where(den != 0, tl.fma(m, scale_log2, tl.log2(den)), float("-inf"))
        natural = tl.where(den > 0, logs * 0.6931471805599453, float("inf"))
        if FIXED_TILES:
            whole: tl.constexpr = FIXED_SPLITS == 1
        elif MAX_SHAPE:
            whole = tl.load(prefix + b + 1) - tl.load(prefix + b) == 1
        else:
            whole = (lo == 0) & (hi == tiles)
        if HAS_SINK and (ANALYTIC_B != 16 or not HAS_EXTRA or whole):
            s = early_sink if B16_MAIN else tl.load(sink + base_h + h)
            gain = tl.where(s == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(s - natural)))
            factor = tl.where(whole, factor * gain, factor)
        fv = factor
        offset = (base_h + hv[None, :]) * 512 + vd[:, None]
        if whole:
            target_out = out + b * 64 * 512
            store_fragment_resident(a0 * fv[None, :], target_out + offset, True)
            store_fragment_resident(a1 * fv[None, :], target_out + offset + 128, True)
            store_fragment_resident(a2 * fv[None, :], target_out + offset + 256, True)
            store_fragment_resident(a3 * fv[None, :], target_out + offset + 384, True)
            tl.store(lse + b * 64 + base_h + h, natural)
            if B16_MAIN:
                if tl.program_id(0) == 0:
                    tl.store(meta + part * 8 + 3, tl.cdiv(tl.maximum(length, 1), BK))
        else:
            if ORDERED_SEGMENTS:
                split = partial_slot
            elif FIXED_SPLITS or ANALYTIC_B:
                split = part
            else:
                split = tl.load(prefix + b) + tl.where(b == first, split0, 0)
            target_partial = partial + split * 64 * 512
            store_fragment_resident(a0 * fv[None, :], target_partial + offset, False)
            store_fragment_resident(
                a1 * fv[None, :], target_partial + offset + 128, False
            )
            store_fragment_resident(
                a2 * fv[None, :], target_partial + offset + 256, False
            )
            store_fragment_resident(
                a3 * fv[None, :], target_partial + offset + 384, False
            )
            tl.store(partial_lse + split * 64 + base_h + h, logs)


def sparse_decode_native_flow(
    q,
    kv,
    indices,
    *,
    attn_sink,
    topk_length,
    extra_kv,
    extra_indices,
    extra_topk_length,
    out,
    lse,
    sm_scale,
    sched_meta=None,
):
    """Fuse packed KV decode, online attention, and FP32 split normalization."""
    batch = q.shape[0]
    extra = extra_kv is not None
    cache = kv.view(torch.uint8)
    extra_cache = extra_kv.view(torch.uint8) if extra else cache
    # Check the view addresses on every call. can_use_model1_hygon requires
    # contiguous BF16 Q [B, 1, 64, 512], so each head advances 1024 bytes.
    # A slice can still start between uint64 words in either TLE query path.
    packed_kv = _aligned_pages(cache) and (not extra or _aligned_pages(extra_cache))
    use_tle = not (extra and batch > 32) and packed_kv and q.data_ptr() % 8 == 0
    extra_ids = extra_indices if extra else indices
    extra_lengths = extra_topk_length if extra else topk_length
    topk = indices.shape[-1]
    extra_topk = extra_ids.shape[-1]
    bk = 64
    # The installed BW1101 native kernel allocates one scheduler partition per
    # compute unit (measured as64), independently of the BW1000 PR policy.
    parts = torch.cuda.get_device_properties(q.device).multi_processor_count
    # Only the TLE kernel understands implicit partitions and ordered segments.
    max_shape = (
        use_tle
        and not extra
        and parts == 64
        and batch in (16, 24, 32)
        and topk == 2 * bk
    )
    # For these unsplit main requests, the native payload covers both tiles,
    # and its remaining budget is too small to start the next request.
    unsplit = max_shape
    analytic = (
        use_tle
        and parts == 64
        and topk == 128
        and (
            (extra and extra_topk == 512 and batch in (8, 16, 24))
            or (not extra and batch == 8)
        )
    )
    ordered_segments = (
        use_tle
        and batch == 32
        and extra
        and parts == 64
        and topk == 128
        and extra_topk == 512
    )
    length_state_size = 1 + 2 * batch
    segment_slots = batch + parts
    # Three temporary words (request, begin, end) and four queue words
    # (request, begin, end, original split slot) per possible segment.
    state_size = length_state_size + (7 * segment_slots if ordered_segments else 0)
    key = (
        batch,
        parts,
        bk,
        topk,
        extra_topk,
        extra,
        q.device,
        max_shape,
        ordered_segments,
        use_tle,
    )
    # Same-shape views can switch paths. Keep both schedules alive for graphs
    # captured on a previously used layout.
    workspaces = getattr(sched_meta, "_native_flow_workspaces", None)
    workspace = workspaces.get(key) if workspaces is not None else None
    if workspace is None:
        if use_tle:
            is_tle_supported = getattr(tle_api, "is_tle_supported", None)
            if is_tle_supported is None or not is_tle_supported(_BW1101_TLE_PRIMITIVES):
                raise NotImplementedError(
                    "BW1101 FlashMLA requires FlagTree TLE support for "
                    + ", ".join(_BW1101_TLE_PRIMITIVES)
                )
        partial = partial_lse = None
        if not unsplit:
            partial = torch.empty(
                (segment_slots, 64, 512), dtype=torch.float32, device=q.device
            )
            partial_lse = torch.empty(
                (segment_slots, 64), dtype=torch.float32, device=q.device
            )
        workspace = (
            torch.empty((parts, 8), dtype=torch.int32, device=q.device),
            torch.empty(batch + 1, dtype=torch.int32, device=q.device),
            partial,
            partial_lse,
            (
                torch.empty(0, dtype=torch.int32, device=q.device)
                if max_shape
                else torch.zeros(state_size, dtype=torch.int32, device=q.device)
            ),
        )
        if max_shape:
            schedule_max_shape[(1,)](
                workspace[0],
                workspace[1],
                batch,
                parts,
                topk,
                extra_topk,
                extra,
                5,
                bk,
                num_warps=1,
            )
        if sched_meta is not None:
            if workspaces is None:
                workspaces = sched_meta._native_flow_workspaces = {}
            workspaces[key] = workspace
    if sched_meta is not None:
        sched_meta._native_flow_workspace = workspace
        sched_meta._native_flow_key = key
        sched_meta._bw1101_pipeline = "native_flow"
        sched_meta.tile_scheduler_metadata = workspace[0]
        sched_meta.num_splits = workspace[1]
        sched_meta._bw1101_schedule = (
            "direct_lengths"
            if max_shape
            else ("analytic_lengths" if analytic else "dynamic_lengths")
        )
    schedule, prefix, partial, partial_lse, previous_lengths = workspace
    if not max_shape and not analytic:
        schedule_if_changed[(1,)](
            topk_length,
            extra_lengths,
            schedule,
            prefix,
            previous_lengths,
            batch,
            parts,
            extra,
            5,
            bk,
            1 << (batch - 1).bit_length(),
            ordered_segments,
            num_warps=1,
        )
    # All maximum-capacity tiles are scheduled. Kernels read live lengths and
    # mask invalid entries, including when lengths change during graph replay.
    sink = attn_sink if attn_sink is not None else lse
    fixed_tiles = 2 if unsplit else 0
    fixed_splits = 1 if unsplit else 0
    if not use_tle:
        kernel = _attention
        grid = (parts,)
        tail = (True, max_shape, packed_kv, not packed_kv)
        warps = 8
        options = {"mmac_layout_force": 1}
        geometry = (64, 512, bk, warps)
    else:
        heads = 16
        # Match the fixed two-tile main schedule and the small analytic
        # main schedule with a query tile loaded once into shared memory.
        global_q = (
            not extra and batch in (8, 16, 24, 32) and not (max_shape or analytic)
        ) or (extra and batch == 24)
        kernel = attention_raw_resident
        grid = (64 // heads, batch * fixed_splits if fixed_tiles else parts)
        if ordered_segments:
            grid = (64 // heads, batch + parts)
        short_limit = (2 if extra else 1) if batch == 8 and parts == 64 else 0
        tail = (
            heads,
            max_shape,
            fixed_tiles,
            fixed_splits,
            short_limit,
            (1 << (batch - 1).bit_length()) if analytic else 0,
            heads == 16,
            ordered_segments,
            global_q,
            max_shape and batch == 16,
            (
                1
                if batch == 8 and not extra
                else 2 if batch == 8 or (max_shape and batch == 24) else 0
            ),
            max_shape and batch in (16, 24),
        )
        warps = 4 * (heads // 16)
        options = {"matrix_instr_nonkdim": 16, "kpack": 1, "mmac_layout_force": 1}
        geometry = (heads, 512, bk, warps)
    if sched_meta is not None:
        sched_meta._bw1101_attention_grid = grid
        sched_meta._bw1101_config = geometry
        sched_meta._bw1101_cta_order = "head_then_partition" if use_tle else "partition"
    if ordered_segments:
        schedule = previous_lengths[length_state_size + 3 * segment_slots :].view(
            segment_slots, 4
        )
        if sched_meta is not None:
            sched_meta._bw1101_segment_queue = schedule
            sched_meta._bw1101_cta_order = "head_then_longest_segment"
    kernel[grid](
        q,
        cache,
        cache.stride(0),
        _cache_token_capacity(cache),
        indices,
        topk_length,
        extra_cache,
        extra_cache.stride(0),
        _cache_token_capacity(extra_cache),
        extra_ids,
        extra_lengths,
        schedule,
        prefix,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        sm_scale * LOG2E,
        batch,
        topk,
        cache.shape[1].bit_length() - 1,
        extra,
        extra_topk,
        extra_cache.shape[1].bit_length() - 1,
        attn_sink is not None,
        bk,
        *tail,
        num_warps=warps,
        num_stages=1,
        **options,
    )
    if sched_meta is not None:
        sched_meta._bw1101_combine = "single_partition" if unsplit else "launched"
    if not unsplit:
        large_merge = extra and batch >= 24
        merge_heads = 8 if large_merge else 4
        merge_warps = 2 if large_merge else 4
        _combine[(batch, 64 // merge_heads)](
            partial,
            partial_lse,
            prefix,
            sink,
            out,
            lse,
            attn_sink is not None,
            merge_heads,
            True,
            batch == 8,
            num_warps=merge_warps,
        )
