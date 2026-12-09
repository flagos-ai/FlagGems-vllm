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
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.utils.libentry import libentry

HEADS = tl.constexpr(64)
HEAD_DIM = tl.constexpr(512)
NOPE_DIM = tl.constexpr(448)
TOKEN_BYTES = tl.constexpr(576)
SCALE_BYTES = tl.constexpr(8)
LN2 = tl.constexpr(0.6931471805599453)
LOG2E = 1.4426950408889634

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
    valid = (position < tl.where(is_main, length, extra_length)) & (token >= 0)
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
    raw = tl.load(
        data.to(tl.pointer_type(tl.float8e4nv))[:, None] + d[None, :],
        valid[:, None] & (d[None, :] < NOPE_DIM),
        other=0.0,
    )
    # BF16 pointer plus element offsets (not byte offsets) so the loads vectorize.
    rope = tl.load(
        (data + NOPE_DIM).to(tl.pointer_type(tl.bfloat16))[:, None]
        + tl.arange(0, 64)[None, :],
        valid[:, None],
        other=0.0,
    )
    # An invalid lane loads raw == 0, which dequantizes to 0 under any scale;
    # 0x0808... just keeps that scale a normal number.
    scales = tl.load(
        (row + TOKEN_BYTES * page_size + slot * SCALE_BYTES).to(
            tl.pointer_type(tl.int64)
        ),
        valid,
        other=0x0808080808080808,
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
    indices,
    lengths,
    extra_cache,
    extra_page_stride,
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
    page = cache.shape[1]
    return (
        cache.ndim == 4
        and cache.shape[2] == 1
        and cache.shape[3] == 584
        and page & (page - 1) == 0
        and cache.element_size() == 1
        and cache.stride(1) == 584
    )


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
        indices,
        topk_length,
        extra_cache,
        extra_cache.stride(0),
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
def _tle_arange(start: tl.constexpr, end: tl.constexpr, layout: tl.constexpr):
    return tle.gpu.set_layout(tl.arange(start, end), layout)


@triton.jit
def _tle_full(
    shape: tl.constexpr, value: tl.constexpr, dtype: tl.constexpr, layout: tl.constexpr
):
    return tle.gpu.set_layout(tl.full(shape, value, dtype), layout)


@triton.jit
def fetch_quarters(data, scale_bytes, valid, WORDS: tl.constexpr):
    nlayout: tl.constexpr = tle.gpu.SlicedEncoding(1, WORDS)
    data = tle.gpu.set_layout(data, nlayout)
    scale_bytes = tle.gpu.set_layout(scale_bytes, nlayout)
    valid = tle.gpu.set_layout(valid, nlayout)
    d = _tle_arange(0, 32, tle.gpu.SlicedEncoding(0, WORDS))
    pointers = tle.gpu.set_layout(
        data.to(tl.pointer_type(tl.uint32))[:, None] + d[None, :], WORDS
    )
    mask = tle.gpu.set_layout(tl.broadcast_to(valid[:, None], (64, 32)), WORDS)
    last_mask = tle.gpu.set_layout(valid[:, None] & (d[None, :] < 16), WORDS)
    raw_zero = _tle_full((64, 32), 0, tl.uint32, WORDS)
    r0 = tle.gpu.set_layout(tl.load(pointers, mask, other=raw_zero), WORDS)
    r1 = tle.gpu.set_layout(tl.load(pointers + 32, mask, other=raw_zero), WORDS)
    r2 = tle.gpu.set_layout(tl.load(pointers + 64, mask, other=raw_zero), WORDS)
    r3 = tle.gpu.set_layout(tl.load(pointers + 96, last_mask, other=raw_zero), WORDS)
    rope_layout: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 8], WORDS.threads_per_warp, WORDS.warps_per_cta, WORDS.order
    )
    rope_rows: tl.constexpr = tle.gpu.SlicedEncoding(1, rope_layout)
    rope_data = tle.gpu.set_layout(data, rope_rows)
    rope_valid = tle.gpu.set_layout(valid, rope_rows)
    rd = _tle_arange(0, 64, tle.gpu.SlicedEncoding(0, rope_layout))
    rope_ptrs = tle.gpu.set_layout(
        (rope_data + 448).to(tl.pointer_type(tl.uint32))[:, None] + rd[None, :] % 32,
        rope_layout,
    )
    rope_mask = tle.gpu.set_layout(
        tl.broadcast_to(rope_valid[:, None], (64, 64)), rope_layout
    )
    rope_zero = _tle_full((64, 64), 0, tl.uint32, rope_layout)
    rope = tle.gpu.set_layout(
        tl.load(rope_ptrs, rope_mask, other=rope_zero), rope_layout
    )
    scale_other = _tle_full((64,), 578721382704613384, tl.int64, nlayout)
    scales = tl.load(
        scale_bytes.to(tl.pointer_type(tl.int64)), valid, other=scale_other
    )
    return r0, r1, r2, r3, rope, scales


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
def dequant_prefetched(
    raw,
    rope,
    scales,
    START: tl.constexpr,
    GATHER: tl.constexpr,
    PARENT: tl.constexpr,
    OP: tl.constexpr = 1,
    QK_ORDER: tl.constexpr = False,
):
    if OP == 0:
        raw = tl.inline_asm_elementwise(
            "v_mov_b32 $0, $1",
            constraints="=v,v",
            args=[raw],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )
    words: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 4], GATHER.threads_per_warp, GATHER.warps_per_cta, GATHER.order
    )
    raw = tle.gpu.set_layout(raw, words)
    scales = tle.gpu.set_layout(scales, tle.gpu.SlicedEncoding(1, words))
    dw = _tle_arange(0, 32, layout=tle.gpu.SlicedEncoding(0, words))
    e0 = (scales >> 8 * (START // 64) & 255).to(tl.uint32)
    e1 = (scales >> 8 * (START // 64 + 1) & 255).to(tl.uint32)
    e = tl.where(dw[None, :] < 16, e0[:, None], e1[:, None])
    factor = e << 23 | e << 7
    pairs = tl.join(
        packed_scaled_pair(raw, factor), packed_scaled_pair(raw, factor, True)
    )
    low = pairs.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    high = (pairs >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    value = tle.gpu.set_layout(tl.reshape(tl.join(low, high), (64, 128)), GATHER)
    d = _tle_arange(0, 128, layout=tle.gpu.SlicedEncoding(0, GATHER))
    if START == 384:
        lo = (rope & 65535).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        hi = (rope >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        rope_values = tle.gpu.set_layout(tl.reshape(tl.join(lo, hi), (64, 128)), GATHER)
        value = tl.where(d[None, :] < 64, value, rope_values)
    return tle.gpu.set_layout(
        tl.permute(value, (1, 0)),
        tle.gpu.DotOperandEncoding(OP, PARENT, 16 if QK_ORDER else 4),
    )


@triton.jit
def cached_qk(
    query,
    raw,
    rope,
    scales,
    score,
    START: tl.constexpr,
    GATHER: tl.constexpr,
    PARENT: tl.constexpr,
):
    value = dequant_prefetched(raw, rope, scales, START, GATHER, PARENT, 1, True)
    return tl.dot(query, value, score, input_precision="ieee")


@triton.jit
def _add_i32(a, b):
    return a + b


@triton.jit
def attention_raw_resident(
    q,
    cache,
    stride,
    indices,
    lengths,
    extra_cache,
    extra_stride,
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
):
    tl.static_assert(BK == 64 and (BH == 16) | (BH == 32) | (BH == 64))
    wm: tl.constexpr = BH // 16
    qparent: tl.constexpr = tle.gpu.HcuMmaEncoding(3, [wm, 4], [16, 16, 16], False)
    vparent: tl.constexpr = tle.gpu.HcuMmaEncoding(3, [4, wm], [16, 16, 16], False)
    pv_layout: tl.constexpr = tle.gpu.DotOperandEncoding(0, vparent, 4)
    ph: tl.constexpr = tle.gpu.SlicedEncoding(1, qparent)
    vh: tl.constexpr = tle.gpu.SlicedEncoding(0, vparent)
    lanes: tl.constexpr = [16, 4] if NATIVE_LANES else [8, 8]
    order: tl.constexpr = [0, 1] if NATIVE_LANES else [1, 0]
    gather: tl.constexpr = tle.gpu.BlockEncoding([1, 16], lanes, [4 * wm, 1], order)
    words: tl.constexpr = tle.gpu.BlockEncoding([1, 4], lanes, [4 * wm, 1], order)
    query_gather: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [4, 16], [wm, 4], [1, 0])
    qh = _tle_arange(0, BH, layout=tle.gpu.SlicedEncoding(1, query_gather))
    qd = _tle_arange(0, 512, layout=tle.gpu.SlicedEncoding(0, query_gather))
    ng = _tle_arange(0, 64, layout=tle.gpu.SlicedEncoding(1, gather))
    h = _tle_arange(0, BH, layout=ph)
    vd = _tle_arange(0, 128, layout=tle.gpu.SlicedEncoding(1, vparent))
    hv = _tle_arange(0, BH, layout=vh)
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
        layout: tl.constexpr = tle.gpu.BlockEncoding([1], [64], [4 * wm], [0])
        bi = _tle_arange(0, ANALYTIC_B, layout=layout)
        lens = tl.load(lengths + bi, bi < batch, other=0)
        counts = tl.cdiv(tl.maximum(lens, 1), BK)
        if HAS_EXTRA:
            extra_lens = tl.load(extra_lengths + bi, bi < batch, other=0)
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
        last_tile = tl.sum(tl.where(bi == tl.minimum(first, batch - 1), counts, 0), 0)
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
    for request in range(request_count):
        b = first + request
        length = tl.load(lengths + b)
        if FIXED_SPLITS == 1:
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
        m = _tle_full((BH,), float("-inf"), tl.float32, ph)
        den = _tle_full((BH,), 0.0, tl.float32, ph)
        a0 = _tle_full((128, BH), 0.0, tl.float32, vparent)
        a1 = _tle_full((128, BH), 0.0, tl.float32, vparent)
        a2 = _tle_full((128, BH), 0.0, tl.float32, vparent)
        a3 = _tle_full((128, BH), 0.0, tl.float32, vparent)
        query = tl.load(q + b * 64 * 512 + (base_h + qh[:, None]) * 512 + qd[None, :])
        query_shared = tle.gpu.alloc(
            [BH, 512],
            dtype=tl.bfloat16,
            layout=tle.gpu.swizzled_shared_layout(
                8, 1, 4, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
            ),
            scope=tle.gpu.smem,
            init_value=query,
            nv_mma_shared_layout=False,
        )
        tl.debug_barrier()
        query_operand: tl.constexpr = tle.gpu.DotOperandEncoding(0, qparent, 16)
        query_memory: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 16], [16, 4], [4 * wm, 1], [0, 1]
        )
        query_h = _tle_arange(0, BH, tle.gpu.SlicedEncoding(1, query_memory))
        query_d = _tle_arange(0, 128, tle.gpu.SlicedEncoding(0, query_memory))
        q0 = tle.gpu.set_layout(
            tle.gpu.set_layout(
                tl.load(
                    tle.gpu.local_ptr(
                        query_shared, (query_h[:, None], query_d[None, :]), [BH, 128]
                    )
                ),
                query_memory,
            ),
            query_operand,
        )
        q1 = tle.gpu.set_layout(
            tle.gpu.set_layout(
                tl.load(
                    tle.gpu.local_ptr(
                        query_shared,
                        (query_h[:, None], (query_d + 128)[None, :]),
                        [BH, 128],
                    )
                ),
                query_memory,
            ),
            query_operand,
        )
        q2 = tle.gpu.set_layout(
            tle.gpu.set_layout(
                tl.load(
                    tle.gpu.local_ptr(
                        query_shared,
                        (query_h[:, None], (query_d + 256)[None, :]),
                        [BH, 128],
                    )
                ),
                query_memory,
            ),
            query_operand,
        )
        q3 = tle.gpu.set_layout(
            tle.gpu.set_layout(
                tl.load(
                    tle.gpu.local_ptr(
                        query_shared,
                        (query_h[:, None], (query_d + 384)[None, :]),
                        [BH, 128],
                    )
                ),
                query_memory,
            ),
            query_operand,
        )
        for tile in (tl.static_range if FIXED_TILES or SHORT_LIMIT else range)(
            0 if FIXED_TILES or SHORT_LIMIT else lo,
            SHORT_LIMIT if SHORT_LIMIT else FIXED_TILES if FIXED_TILES else hi,
        ):
            t = lo + tile if FIXED_SPLITS > 1 or SHORT_LIMIT else tile
            if not SHORT_LIMIT or tile == 0 or t < hi:
                main = t < main_tiles
                pos = tl.where(main, t, t - main_tiles) * 64 + ng
                token = tl.load(
                    tl.where(main, ids, extra_ids) + pos,
                    pos < tl.where(main, TOPK, EXTRA_TOPK),
                    other=_tle_full(
                        (64,), -1, tl.int32, tle.gpu.SlicedEncoding(1, gather)
                    ),
                )
                valid = (token >= 0) & (pos < tl.where(main, length, extra_length))
                token = tl.where(valid, token, 0)
                page_size = tl.where(main, 1 << PAGE, 1 << EXTRA_PAGE)
                page = (token >> tl.where(main, PAGE, EXTRA_PAGE)).to(tl.int64)
                slot = token & page_size - 1
                row = tl.where(main, cache, extra_cache) + page * tl.where(
                    main, stride, extra_stride
                )
                data = row + slot * 576
                scale_bytes = row + page_size * 576 + slot * 8
                (r0, r1, r2, r3, rope, scales) = fetch_quarters(
                    data, scale_bytes, valid, words
                )
                score = _tle_full((BH, 64), 0.0, tl.float32, qparent)
                score = cached_qk(q2, r2, rope, scales, score, 256, gather, qparent)
                if NATIVE_LANES:
                    k3 = dequant_prefetched(
                        r3, rope, scales, 384, gather, qparent, 1, True
                    )
                    score = tl.dot(q3, k3, score, input_precision="ieee")
                    k0 = dequant_prefetched(
                        r0, rope, scales, 0, gather, qparent, 1, True
                    )
                    score = tl.dot(q0, k0, score, input_precision="ieee")
                    k1 = dequant_prefetched(
                        r1, rope, scales, 128, gather, qparent, 1, True
                    )
                    score = tl.dot(q1, k1, score, input_precision="ieee")
                else:
                    score = cached_qk(q3, r3, rope, scales, score, 384, gather, qparent)
                    score = cached_qk(q0, r0, rope, scales, score, 0, gather, qparent)
                    score = cached_qk(q1, r1, rope, scales, score, 128, gather, qparent)
                valid_q = tle.gpu.set_layout(valid, tle.gpu.SlicedEncoding(0, qparent))
                score = tl.where(valid_q[None, :], score, float("-inf"))
                new_m = tl.maximum(m, tl.max(score, 1))
                safe = tl.where(new_m == float("-inf"), 0.0, new_m)
                p = tl.exp2(tl.fma(score, scale_log2, -(safe * scale_log2)[:, None]))
                alpha = tl.exp2((m - safe) * scale_log2)
                den = den * alpha + tl.sum(p, 1)
                prob = tle.gpu.set_layout(
                    tl.permute(p.to(tl.bfloat16), (1, 0)),
                    tle.gpu.DotOperandEncoding(1, vparent, 4),
                )
                av = tle.gpu.set_layout(alpha, vh)
                if NATIVE_LANES:
                    a1 = tl.dot(
                        tle.gpu.set_layout(k1, pv_layout),
                        prob,
                        a1 * av[None, :],
                        input_precision="ieee",
                    )
                    a0 = tl.dot(
                        tle.gpu.set_layout(k0, pv_layout),
                        prob,
                        a0 * av[None, :],
                        input_precision="ieee",
                    )
                    a3 = tl.dot(
                        tle.gpu.set_layout(k3, pv_layout),
                        prob,
                        a3 * av[None, :],
                        input_precision="ieee",
                    )
                    a2 = tl.dot(
                        dequant_prefetched(r2, rope, scales, 256, gather, vparent, 0),
                        prob,
                        a2 * av[None, :],
                        input_precision="ieee",
                    )
                else:
                    a0 = tl.dot(
                        dequant_prefetched(r0, rope, scales, 0, gather, vparent, 0),
                        prob,
                        a0 * av[None, :],
                        input_precision="ieee",
                    )
                    a1 = tl.dot(
                        dequant_prefetched(r1, rope, scales, 128, gather, vparent, 0),
                        prob,
                        a1 * av[None, :],
                        input_precision="ieee",
                    )
                    a2 = tl.dot(
                        dequant_prefetched(r2, rope, scales, 256, gather, vparent, 0),
                        prob,
                        a2 * av[None, :],
                        input_precision="ieee",
                    )
                    a3 = tl.dot(
                        dequant_prefetched(r3, rope, scales, 384, gather, vparent, 0),
                        prob,
                        a3 * av[None, :],
                        input_precision="ieee",
                    )
                tl.debug_barrier()
                m = new_m
        factor = tl.where(den != 0, 1.0 / den, 0.0)
        logs = tl.where(den != 0, tl.fma(m, scale_log2, tl.log2(den)), float("-inf"))
        natural = tl.where(den > 0, logs * 0.6931471805599453, float("inf"))
        if FIXED_TILES:
            whole = FIXED_SPLITS == 1
        elif MAX_SHAPE:
            whole = tl.load(prefix + b + 1) - tl.load(prefix + b) == 1
        else:
            whole = (lo == 0) & (hi == tiles)
        if HAS_SINK:
            s = tl.load(sink + base_h + h)
            gain = tl.where(s == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(s - natural)))
            factor = tl.where(whole, factor * gain, factor)
        fv = tle.gpu.set_layout(factor, vh)
        offset = (base_h + hv[None, :]) * 512 + vd[:, None]
        if whole:
            target_out = out + b * 64 * 512
            tl.store(target_out + offset, (a0 * fv[None, :]).to(tl.bfloat16))
            tl.store(target_out + offset + 128, (a1 * fv[None, :]).to(tl.bfloat16))
            tl.store(target_out + offset + 256, (a2 * fv[None, :]).to(tl.bfloat16))
            tl.store(target_out + offset + 384, (a3 * fv[None, :]).to(tl.bfloat16))
            tl.store(lse + b * 64 + base_h + h, natural)
        else:
            if ORDERED_SEGMENTS:
                split = partial_slot
            elif FIXED_SPLITS or ANALYTIC_B:
                split = part
            else:
                split = tl.load(prefix + b) + tl.where(b == first, split0, 0)
            target_partial = partial + split * 64 * 512
            tl.store(target_partial + offset, a0 * fv[None, :])
            tl.store(target_partial + offset + 128, a1 * fv[None, :])
            tl.store(target_partial + offset + 256, a2 * fv[None, :])
            tl.store(target_partial + offset + 384, a3 * fv[None, :])
            tl.store(partial_lse + split * 64 + base_h + h, logs)


# These launch entries reuse compiled kernels across layers with matching
# arguments. The Triton functions remain available for benchmark inspection.
_launch_raw_attention = libentry()(attention_raw_resident)
_launch_native_combine = libentry()(_combine)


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
    batch, _, query_heads, _ = q.shape
    extra = extra_kv is not None
    cache = kv.view(torch.uint8)
    extra_cache = extra_kv.view(torch.uint8) if extra else cache
    extra_ids = extra_indices if extra else indices
    extra_lengths = extra_topk_length if extra else topk_length
    topk = indices.shape[-1]
    extra_topk = extra_ids.shape[-1]
    bk = 64
    # The installed BW1101 native kernel allocates one scheduler partition per
    # compute unit (measured as64), independently of the BW1000 PR policy.
    parts = torch.cuda.get_device_properties(q.device).multi_processor_count
    max_shape = not extra and parts == 64 and batch in (16, 24, 32) and topk == 2 * bk
    analytic = (
        parts == 64
        and topk == 128
        and (
            (extra and extra_topk == 512 and batch in (8, 16, 24))
            or (not extra and batch == 8)
        )
    )
    ordered_segments = (
        batch == 32 and extra and parts == 64 and topk == 128 and extra_topk == 512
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
    )
    workspace = (
        getattr(sched_meta, "_native_flow_workspace", None)
        if sched_meta is not None
        else None
    )
    if workspace is None:
        workspace = (
            torch.empty((parts, 8), dtype=torch.int32, device=q.device),
            torch.empty(batch + 1, dtype=torch.int32, device=q.device),
            torch.empty((batch + parts, 64, 512), dtype=torch.float32, device=q.device),
            torch.empty((batch + parts, 64), dtype=torch.float32, device=q.device),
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
    else:
        assert sched_meta._native_flow_key == key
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
    # For these unsplit main requests, the native payload covers both tiles,
    # and its remaining budget is too small to start the next request.
    unsplit = max_shape
    fixed_tiles = 2 if unsplit else 0
    fixed_splits = 1 if unsplit else 0
    # Head tiles give smaller prefill batches more CTAs per native scheduling lane.
    # Keep the existing H64 path for larger row batches.
    use_legacy_prefill = extra and batch > (query_heads // 16) * parts
    if not use_legacy_prefill and not hasattr(tle.gpu, "HcuMmaEncoding"):
        raise NotImplementedError(
            "BW1101 native-flow MLA requires FlagTree HCU TLE MMA layouts"
        )
    if use_legacy_prefill:
        kernel = _attention
        grid = (parts,)
        tail = (True, max_shape)
        warps = 8
        options = {"mmac_layout_force": 1}
        geometry = (64, 512, bk, warps)
    else:
        heads = 16 if extra or batch in (8, 16, 24) else 32
        kernel = _launch_raw_attention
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
        )
        warps = 4 * (heads // 16)
        options = {}
        geometry = (heads, 512, bk, warps)
    if sched_meta is not None:
        sched_meta._bw1101_attention_grid = grid
        sched_meta._bw1101_config = geometry
        sched_meta._bw1101_cta_order = (
            "partition" if use_legacy_prefill else "head_then_partition"
        )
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
        indices,
        topk_length,
        extra_cache,
        extra_cache.stride(0),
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
    combine_group = 8 if analytic and batch == 24 and extra_cache.shape[1] == 256 else 4
    if sched_meta is not None:
        sched_meta._bw1101_combine = "single_partition" if unsplit else "launched"
        sched_meta._bw1101_combine_group = combine_group
    if not unsplit:
        _launch_native_combine[(batch, query_heads // combine_group)](
            partial,
            partial_lse,
            prefix,
            sink,
            out,
            lse,
            attn_sink is not None,
            combine_group,
            True,
            num_warps=combine_group,
        )
