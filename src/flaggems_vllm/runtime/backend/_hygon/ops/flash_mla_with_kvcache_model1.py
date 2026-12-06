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
import triton.language as tl
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import _layouts
from triton.experimental.gluon.language.amd.cdna3 import mfma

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


# Compatibility names requested by the installed HCU public layout reader.
if not hasattr(_layouts, "HCUMFMALayout"):
    _layouts.HCUMFMALayout = _layouts.AMDMFMALayout
if not hasattr(_layouts, "HCUWMMALayout"):
    _layouts.HCUWMMALayout = _layouts.AMDWMMALayout


@g.jit
def fetch_packed(data, scale_bytes, valid, WORDS: gl.constexpr):
    nlayout: gl.constexpr = gl.SliceLayout(1, WORDS)
    data = gl.convert_layout(data, nlayout)
    scale_bytes = gl.convert_layout(scale_bytes, nlayout)
    valid = gl.convert_layout(valid, nlayout)
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, WORDS))
    raw = gl.load(
        data.to(gl.pointer_type(gl.uint32))[:, None] + d[None, :],
        valid[:, None] & (d[None, :] < 112),
        other=0,
    )
    rd = gl.arange(0, 64, layout=gl.SliceLayout(0, WORDS))
    rope = gl.load(
        (data + 448).to(gl.pointer_type(gl.uint32))[:, None] + rd[None, :] % 32,
        valid[:, None],
        other=0,
    )
    scales = gl.load(
        scale_bytes.to(gl.pointer_type(gl.int64)), valid, other=0x0808080808080808
    )
    return raw, rope, scales


@g.jit
def split_packed(raw, WORDS: gl.constexpr):
    groups = gl.permute(gl.reshape(raw, (64, 2, 2, 32)), (0, 3, 1, 2))
    even, odd = gl.split(groups)
    r0, r2 = gl.split(even)
    r1, r3 = gl.split(odd)
    return (
        gl.convert_layout(r0, WORDS),
        gl.convert_layout(r1, WORDS),
        gl.convert_layout(r2, WORDS),
        gl.convert_layout(r3, WORDS),
    )


@g.jit
def packed_scaled_pair(raw, factor, HIGH: gl.constexpr = False):
    # E4M3 values and the power-of-two scale both fit BF16 exactly.
    # The packed multiply supplies the single product rounding step.
    convert: gl.constexpr = (
        "v_cvt_pk_f32_fp8_sdwa $0, $1 src0_sel:WORD_1"
        if HIGH
        else "v_cvt_pk_f32_fp8 $0, $1"
    )
    pair = gl.inline_asm_elementwise(
        convert,
        constraints="=v,v",
        args=[raw],
        dtype=gl.uint64,
        is_pure=True,
        pack=1,
    )
    bf16 = gl.inline_asm_elementwise(
        "v_perm_b32 $0, $1, $2, $3",
        constraints="=v,v,v,s",
        args=[(pair >> 32).to(gl.uint32), pair.to(gl.uint32), 0x07060302],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )
    return gl.inline_asm_elementwise(
        "v_pk_mul_bf16 $0, $1, $2",
        constraints="=v,v,v",
        args=[bf16, factor],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@g.jit
def dequant_prefetched(
    raw,
    rope,
    scales,
    START: gl.constexpr,
    GATHER: gl.constexpr,
    PARENT: gl.constexpr,
    OP: gl.constexpr = 1,
    QK_ORDER: gl.constexpr = False,
):
    if OP == 0:
        raw = gl.inline_asm_elementwise(
            "v_mov_b32 $0, $1",
            constraints="=v,v",
            args=[raw],
            dtype=gl.uint32,
            is_pure=False,
            pack=1,
        )
    words: gl.constexpr = gl.BlockedLayout(
        [1, 4], GATHER.threads_per_warp, GATHER.warps_per_cta, GATHER.order
    )
    raw = gl.convert_layout(raw, words)
    scales = gl.convert_layout(scales, gl.SliceLayout(1, words))
    dw = gl.arange(0, 32, layout=gl.SliceLayout(0, words))
    e0 = ((scales >> (8 * (START // 64))) & 255).to(gl.uint32)
    e1 = ((scales >> (8 * (START // 64 + 1))) & 255).to(gl.uint32)
    e = gl.where(dw[None, :] < 16, e0[:, None], e1[:, None])
    factor = (e << 23) | (e << 7)
    pairs = gl.join(
        packed_scaled_pair(raw, factor), packed_scaled_pair(raw, factor, True)
    )
    low = pairs.to(gl.uint16).to(gl.bfloat16, bitcast=True)
    high = (pairs >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    value = gl.convert_layout(gl.reshape(gl.join(low, high), (64, 128)), GATHER)
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, GATHER))
    if START == 384:
        lo = (rope & 65535).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        hi = (rope >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        rope_values = gl.convert_layout(gl.reshape(gl.join(lo, hi), (64, 128)), GATHER)
        value = gl.where(d[None, :] < 64, value, rope_values)
    # The BW1101 native QK instructions consume four 4-element fragments
    # from each lane's 16 contiguous features before advancing to the next
    # 64-feature group. PV uses the ordinary token reduction layout.
    return gl.convert_layout(
        gl.permute(value, (1, 0)),
        gl.DotOperandLayout(OP, PARENT, 16 if QK_ORDER else 4),
        assert_trivial=QK_ORDER and GATHER.order[0] == 0,
    )


@g.jit
def cached_qk(
    query,
    raw,
    rope,
    scales,
    score,
    START: gl.constexpr,
    GATHER: gl.constexpr,
    PARENT: gl.constexpr,
):
    value = dequant_prefetched(raw, rope, scales, START, GATHER, PARENT, 1, True)
    return mfma(query, value, score)


@g.jit
def _add_i32(a, b):
    return a + b


@g.jit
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
    TOPK: gl.constexpr,
    PAGE: gl.constexpr,
    HAS_EXTRA: gl.constexpr,
    EXTRA_TOPK: gl.constexpr,
    EXTRA_PAGE: gl.constexpr,
    HAS_SINK: gl.constexpr,
    BK: gl.constexpr,
    BH: gl.constexpr,
    MAX_SHAPE: gl.constexpr = False,
    FIXED_TILES: gl.constexpr = 0,
    FIXED_SPLITS: gl.constexpr = 0,
    SHORT_LIMIT: gl.constexpr = 0,
    ANALYTIC_B: gl.constexpr = 0,
    NATIVE_LANES: gl.constexpr = False,
    ORDERED_SEGMENTS: gl.constexpr = False,
):
    gl.static_assert(BK == 64 and ((BH == 16) | (BH == 32) | (BH == 64)))
    wm: gl.constexpr = BH // 16
    qparent: gl.constexpr = _layouts.AMDMFMALayout(3, [16, 16, 16], False, [wm, 4])
    vparent: gl.constexpr = _layouts.AMDMFMALayout(3, [16, 16, 16], False, [4, wm])
    pv_layout: gl.constexpr = gl.DotOperandLayout(0, vparent, 4)
    ph: gl.constexpr = gl.SliceLayout(1, qparent)
    vh: gl.constexpr = gl.SliceLayout(0, vparent)
    # On the four-wave H16 path, map a wave to 16 tokens. Each lane
    # fetches its 16 adjacent FP8 features as four words, so the native
    # width-16 QK fragment can be reinterpreted without a shared copy.
    lanes: gl.constexpr = [16, 4] if NATIVE_LANES else [8, 8]
    order: gl.constexpr = [0, 1] if NATIVE_LANES else [1, 0]
    gather: gl.constexpr = gl.BlockedLayout([1, 16], lanes, [4 * wm, 1], order)
    words: gl.constexpr = gl.BlockedLayout([1, 4], lanes, [4 * wm, 1], order)
    query_gather: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [wm, 4], [1, 0])
    qh = gl.arange(0, BH, layout=gl.SliceLayout(1, query_gather))
    qd = gl.arange(0, 512, layout=gl.SliceLayout(0, query_gather))
    ng = gl.arange(0, 64, layout=gl.SliceLayout(1, gather))
    h = gl.arange(0, BH, layout=ph)
    vd = gl.arange(0, 128, layout=gl.SliceLayout(1, vparent))
    hv = gl.arange(0, BH, layout=vh)
    part = gl.program_id(1)
    if ORDERED_SEGMENTS:
        first = gl.load(meta + part * 4)
        if first >= batch:
            return
        begin = gl.load(meta + part * 4 + 1)
        end = gl.load(meta + part * 4 + 2)
        partial_slot = gl.load(meta + part * 4 + 3)
        request_count = 1
        split0 = 0
    elif ANALYTIC_B:
        # With at most six payload tiles per partition, a final partial
        # request leaves at most five idle tiles, the cost of starting a
        # new request. Each partition therefore covers a single request.
        layout: gl.constexpr = gl.BlockedLayout([1], [64], [4 * wm], [0])
        bi = gl.arange(0, ANALYTIC_B, layout=layout)
        lens = gl.load(lengths + bi, bi < batch, other=0)
        counts = gl.cdiv(gl.maximum(lens, 1), BK)
        if HAS_EXTRA:
            extra_lens = gl.load(extra_lengths + bi, bi < batch, other=0)
            counts += gl.cdiv(gl.maximum(extra_lens, 0), BK)
        cost_sum = gl.sum(gl.where(bi < batch, counts + 5, 0), 0)
        capacity = gl.cdiv(cost_sum, 64)
        splits = gl.where(bi < batch, gl.cdiv(counts, capacity), 0)
        ends = gl.associative_scan(splits, 0, _add_i32)
        first = gl.sum(((bi < batch) & (ends <= part)).to(gl.int32), 0)
        before = gl.max(gl.where(ends <= part, ends, 0), 0)
        total = gl.max(ends, 0)
        split0 = part - before
        begin = split0 * capacity
        last_tile = gl.sum(gl.where(bi == gl.minimum(first, batch - 1), counts, 0), 0)
        end = gl.minimum(begin + capacity, last_tile)
        if gl.program_id(0) == 0:
            active = first < batch
            gl.store(meta + part * 8, first)
            gl.store(meta + part * 8 + 1, gl.where(active, begin, 0))
            gl.store(meta + part * 8 + 2, gl.minimum(first, batch - 1))
            gl.store(meta + part * 8 + 3, gl.where(active, end, last_tile))
            gl.store(meta + part * 8 + 4, gl.where(active, split0, 0))
            if active and split0 == 0:
                gl.store(prefix + first, before)
            if part == 0:
                gl.store(prefix + batch, total)
        if first >= batch:
            return
        request_count = 1
    elif FIXED_TILES:
        gl.static_assert(MAX_SHAPE and FIXED_SPLITS > 0)
        first = part // FIXED_SPLITS
        request_count = 1
        split0 = part % FIXED_SPLITS
        begin = split0 * FIXED_TILES
        end = begin + FIXED_TILES
    else:
        first = gl.load(meta + part * 8)
        if first >= batch:
            return
        begin = gl.load(meta + part * 8 + 1)
        last = gl.load(meta + part * 8 + 2)
        end = gl.load(meta + part * 8 + 3)
        split0 = gl.load(meta + part * 8 + 4)
        request_count = 1 if SHORT_LIMIT else last - first + 1
    base_h = gl.program_id(0) * BH
    for request in range(request_count):
        b = first + request
        length = gl.load(lengths + b)
        if FIXED_SPLITS == 1:
            if gl.program_id(0) == 0:
                gl.store(meta + part * 8 + 3, gl.cdiv(gl.maximum(length, 1), BK))
        if MAX_SHAPE:
            main_tiles = gl.cdiv(TOPK, BK)
        else:
            main_tiles = gl.cdiv(gl.maximum(length, 1), BK)
        extra_length = 0
        if HAS_EXTRA:
            extra_length = gl.load(extra_lengths + b)
        if MAX_SHAPE:
            tiles = main_tiles + (gl.cdiv(EXTRA_TOPK, BK) if HAS_EXTRA else 0)
        else:
            tiles = main_tiles + gl.cdiv(gl.maximum(extra_length, 0), BK)
        if FIXED_TILES:
            lo = begin
            hi = end
        else:
            lo = gl.where(request == 0, begin, 0)
            hi = gl.where(request == request_count - 1, end, tiles)
        ids = indices + b * TOPK
        extra_ids = extra_indices + b * EXTRA_TOPK
        m = gl.full((BH,), float("-inf"), gl.float32, ph)
        den = gl.full((BH,), 0.0, gl.float32, ph)
        a0 = gl.full((128, BH), 0.0, gl.float32, vparent)
        a1 = gl.full((128, BH), 0.0, gl.float32, vparent)
        a2 = gl.full((128, BH), 0.0, gl.float32, vparent)
        a3 = gl.full((128, BH), 0.0, gl.float32, vparent)
        query = gl.load(q + b * 64 * 512 + (base_h + qh[:, None]) * 512 + qd[None, :])
        query_shared = gl.allocate_shared_memory(
            gl.bfloat16, [BH, 512], gl.SwizzledSharedLayout(8, 1, 4, [1, 0])
        )
        query_shared.store(query)
        gl.thread_barrier()
        q0 = query_shared.slice(0, 128, 1).load(gl.DotOperandLayout(0, qparent, 16))
        q1 = query_shared.slice(128, 128, 1).load(gl.DotOperandLayout(0, qparent, 16))
        q2 = query_shared.slice(256, 128, 1).load(gl.DotOperandLayout(0, qparent, 16))
        q3 = query_shared.slice(384, 128, 1).load(gl.DotOperandLayout(0, qparent, 16))
        for tile in (gl.static_range if FIXED_TILES or SHORT_LIMIT else range)(
            0 if FIXED_TILES or SHORT_LIMIT else lo,
            SHORT_LIMIT if SHORT_LIMIT else (FIXED_TILES if FIXED_TILES else hi),
        ):
            t = lo + tile if FIXED_SPLITS > 1 or SHORT_LIMIT else tile
            if not SHORT_LIMIT or tile == 0 or t < hi:
                main = t < main_tiles
                pos = gl.where(main, t, t - main_tiles) * 64 + ng
                token = gl.load(
                    gl.where(main, ids, extra_ids) + pos,
                    pos < gl.where(main, TOPK, EXTRA_TOPK),
                    other=-1,
                )
                valid = (token >= 0) & (pos < gl.where(main, length, extra_length))
                token = gl.where(valid, token, 0)
                page_size = gl.where(main, 1 << PAGE, 1 << EXTRA_PAGE)
                page = (token >> gl.where(main, PAGE, EXTRA_PAGE)).to(gl.int64)
                slot = token & (page_size - 1)
                row = gl.where(main, cache, extra_cache) + page * gl.where(
                    main, stride, extra_stride
                )
                data = row + slot * 576
                scale_bytes = row + page_size * 576 + slot * 8
                raw, rope, scales = fetch_packed(data, scale_bytes, valid, words)
                r0, r1, r2, r3 = split_packed(raw, words)
                score = gl.full((BH, 64), 0.0, gl.float32, qparent)
                # Native accumulates the upper 256 features before the lower 256.
                score = cached_qk(q2, r2, rope, scales, score, 256, gather, qparent)
                if NATIVE_LANES:
                    # Keep the last three QK fragments in BF16 for PV. The first
                    # fragment (r2) remains packed across softmax to limit VGPR use.
                    k3 = dequant_prefetched(
                        r3, rope, scales, 384, gather, qparent, 1, True
                    )
                    score = mfma(q3, k3, score)
                    k0 = dequant_prefetched(
                        r0, rope, scales, 0, gather, qparent, 1, True
                    )
                    score = mfma(q0, k0, score)
                    k1 = dequant_prefetched(
                        r1, rope, scales, 128, gather, qparent, 1, True
                    )
                    score = mfma(q1, k1, score)
                else:
                    score = cached_qk(q3, r3, rope, scales, score, 384, gather, qparent)
                    score = cached_qk(q0, r0, rope, scales, score, 0, gather, qparent)
                    score = cached_qk(q1, r1, rope, scales, score, 128, gather, qparent)
                valid_q = gl.convert_layout(valid, gl.SliceLayout(0, qparent))
                score = gl.where(valid_q[None, :], score, float("-inf"))
                new_m = gl.maximum(m, gl.max(score, 1))
                safe = gl.where(new_m == float("-inf"), 0.0, new_m)
                p = gl.exp2(gl.fma(score, scale_log2, -(safe * scale_log2)[:, None]))
                alpha = gl.exp2((m - safe) * scale_log2)
                den = den * alpha + gl.sum(p, 1)
                prob = gl.convert_layout(
                    gl.permute(p.to(gl.bfloat16), (1, 0)),
                    gl.DotOperandLayout(1, vparent, 4),
                )
                av = gl.convert_layout(alpha, vh)
                if NATIVE_LANES:
                    a1 = mfma(gl.convert_layout(k1, pv_layout), prob, a1 * av[None, :])
                    a0 = mfma(gl.convert_layout(k0, pv_layout), prob, a0 * av[None, :])
                    a3 = mfma(gl.convert_layout(k3, pv_layout), prob, a3 * av[None, :])
                    a2 = mfma(
                        dequant_prefetched(r2, rope, scales, 256, gather, vparent, 0),
                        prob,
                        a2 * av[None, :],
                    )
                else:
                    a0 = mfma(
                        dequant_prefetched(r0, rope, scales, 0, gather, vparent, 0),
                        prob,
                        a0 * av[None, :],
                    )
                    a1 = mfma(
                        dequant_prefetched(r1, rope, scales, 128, gather, vparent, 0),
                        prob,
                        a1 * av[None, :],
                    )
                    a2 = mfma(
                        dequant_prefetched(r2, rope, scales, 256, gather, vparent, 0),
                        prob,
                        a2 * av[None, :],
                    )
                    a3 = mfma(
                        dequant_prefetched(r3, rope, scales, 384, gather, vparent, 0),
                        prob,
                        a3 * av[None, :],
                    )
                gl.thread_barrier()
                m = new_m
        factor = gl.where(den != 0, 1.0 / den, 0.0)
        logs = gl.where(den != 0, gl.fma(m, scale_log2, gl.log2(den)), float("-inf"))
        natural = gl.where(den > 0, logs * 0.6931471805599453, float("inf"))
        if FIXED_TILES:
            whole = FIXED_SPLITS == 1
        elif MAX_SHAPE:
            whole = gl.load(prefix + b + 1) - gl.load(prefix + b) == 1
        else:
            whole = (lo == 0) & (hi == tiles)
        if HAS_SINK:
            s = gl.load(sink + base_h + h)
            gain = gl.where(s == float("inf"), 0.0, 1.0 / (1.0 + gl.exp(s - natural)))
            factor = gl.where(whole, factor * gain, factor)
        fv = gl.convert_layout(factor, vh)
        offset = (base_h + hv[None, :]) * 512 + vd[:, None]
        if whole:
            target_out = out + b * 64 * 512
            gl.store(target_out + offset, (a0 * fv[None, :]).to(gl.bfloat16))
            gl.store(target_out + offset + 128, (a1 * fv[None, :]).to(gl.bfloat16))
            gl.store(target_out + offset + 256, (a2 * fv[None, :]).to(gl.bfloat16))
            gl.store(target_out + offset + 384, (a3 * fv[None, :]).to(gl.bfloat16))
            gl.store(lse + b * 64 + base_h + h, natural)
        else:
            if ORDERED_SEGMENTS:
                split = partial_slot
            elif FIXED_SPLITS or ANALYTIC_B:
                split = part
            else:
                split = gl.load(prefix + b) + gl.where(b == first, split0, 0)
            target_partial = partial + split * 64 * 512
            gl.store(target_partial + offset, a0 * fv[None, :])
            gl.store(target_partial + offset + 128, a1 * fv[None, :])
            gl.store(target_partial + offset + 256, a2 * fv[None, :])
            gl.store(target_partial + offset + 384, a3 * fv[None, :])
            gl.store(partial_lse + split * 64 + base_h + h, logs)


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
    if extra and batch > 32:
        kernel = _attention
        grid = (parts,)
        tail = (True, max_shape)
        warps = 8
        options = {"mmac_layout_force": 1}
        geometry = (64, 512, bk, warps)
    else:
        heads = 16 if extra or batch in (8, 16, 24) else 32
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
        )
        warps = 4 * (heads // 16)
        options = {}
        geometry = (heads, 512, bk, warps)
    if sched_meta is not None:
        sched_meta._bw1101_attention_grid = grid
        sched_meta._bw1101_config = geometry
        sched_meta._bw1101_cta_order = (
            "partition" if extra and batch > 32 else "head_then_partition"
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
    if sched_meta is not None:
        sched_meta._bw1101_combine = "single_partition" if unsplit else "launched"
    if not unsplit:
        _combine[(batch, 16)](
            partial,
            partial_lse,
            prefix,
            sink,
            out,
            lse,
            attn_sink is not None,
            4,
            True,
            num_warps=4,
        )
