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

"""MetaX C550 fused candidate-block selection for DeepSeek-V4.1 decode rows.

Replaces the 12-launch radix-select MetaX path with a 2-kernel fused pipeline
that never materializes the full ``[rows, nblocks]`` block-score matrix in
global memory:

1. ``_fused_score_screen_kernel`` -- dynamically partitions each row's live
   prefix ``[0, limit)`` across ``PARTS`` CTAs (zero host sync, CUDA-graph
   safe). For short rows (``limit <= K``), writes valid non-``-inf`` block IDs
   and ``-1`` padding directly to ``out``. For wide rows (``limit > K``),
   computes per-block maxima on the fly, screens each partition down to
   ``SLOTS`` candidates via register-clean value-space binning (sized to the
   runtime partition length ``<= 256 / 512 / 1024``, with a 3-pass streaming
   fallback for arbitrarily wider partitions), and records the largest omitted
   exact key per partition.
2. ``_merge_candidates_kernel`` -- one CTA per row merges the ``PARTS * SLOTS``
   candidate pool using a TLE shared-memory histogram + shared-memory boundary
   compaction, certifying exactness via ``max_omitted <= threshold``. Only when
   an adversarial distribution violates the certificate does it rescan the
   offending partitions directly from ``logits`` with exact 4-pass radix select.
"""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.select_candidate_blocks_cooperative import (
    AUTO_COOPERATIVE_MAX_ROWS,
    RADIX_TOPK_WORKSPACE_SIZE,
    SUPPORTED_K,
    _check_inputs,
    supports_cooperative_candidates,
)
from flaggems_vllm.utils import has_triton_tle

logger = logging.getLogger(__name__)

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle as _tle_pkg
        import triton.experimental.tle.language as tle

        try:
            _tle_prims = _tle_pkg.get_supported_primitives()
        except TypeError:
            _tle_prims = _tle_pkg.get_supported_primitives("metax")
        _HAS_TLE_SMEM = (
            hasattr(tle, "gpu")
            and "gpu.alloc" in _tle_prims
            and "gpu.local_ptr" in _tle_prims
        )
    except (AttributeError, ImportError, KeyError, TypeError, ValueError):
        tle = None  # type: ignore[assignment]
        _HAS_TLE_SMEM = False
else:
    tle = None  # type: ignore[assignment]
    _HAS_TLE_SMEM = False

# Cached per-(device, rows, parts, slots) scratch buffers so repeated calls and
# CUDA graph capture/replay perform zero device allocations.
_SCRATCH_CACHE: dict = {}


@lru_cache(maxsize=None)
def _is_c550(device):
    return runtime.torch_device_fn.get_device_name(device) == "MetaX C550"


def _get_scratch(rows: int, parts: int, slots: int, device: torch.device):
    key = (device, rows, parts, slots)
    buf = _SCRATCH_CACHE.get(key)
    if buf is None:
        # Layout per row: [parts * slots keys, parts * slots indices, parts omitted].
        buf = torch.empty(
            (rows, parts * (2 * slots + 1)), dtype=torch.int32, device=device
        )
        _SCRATCH_CACHE[key] = buf
    return buf


def _select_launch_config(rows: int, k: int, fast_8: bool, block_pow2: int):
    """Select (parts, slots, chunk, short_tile, screen_warps, merge_warps)."""
    if k == 2048:
        if rows <= 4:
            parts, slots = 128, 64  # pool=8192, 128..512 CTAs, <=1024 blocks/CTA
        else:
            parts, slots = 64, 64  # pool=4096, 320..4096 CTAs
    elif k == 1024:
        parts, slots = 32, 64  # pool=2048
    else:  # k == 512
        parts, slots = 32, 64  # pool=2048

    if fast_8:
        chunk = 512
        short_tile = min(512, k)
        screen_warps = 4
    else:
        chunk = triton.next_power_of_2(max(slots, min(512, 4096 // max(block_pow2, 1))))
        short_tile = triton.next_power_of_2(
            max(k // parts, min(k, max(64, 4096 // max(block_pow2, 1))))
        )
        screen_warps = min(4, max(1, chunk // 64))

    merge_warps = 8
    return parts, slots, chunk, short_tile, screen_warps, merge_warps


@triton.jit
def _max_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _fp32_to_ordered_key(x, valid):
    """Order-preserving fp32 -> uint32 key.

    Valid non-``-inf`` values map to ``>= 0x00800000`` with ``NaN -> 0xFFFFFFFF``
    and ``+inf -> 0xFF800000``. Invalid entries and ``-inf`` map to ``0``.
    """
    bits = x.to(tl.uint32, bitcast=True)
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    is_neg_inf = bits == 0xFF800000
    key = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    key = tl.where(is_nan, 0xFFFFFFFF, key)
    return tl.where(valid & (~is_neg_inf), key, 0)


@triton.jit
def _ordered_key_to_fp32(keys):
    """Invert _fp32_to_ordered_key for valid finite/inf keys."""
    raw = tl.where(keys >= 0x80000000, keys ^ 0x80000000, ~keys)
    return raw.to(tl.float32, bitcast=True)


@triton.jit
def _compute_block_scores_8_contig(
    row_logits_ptr,
    start_block,
    blocks,
    end,
    limit,
    TILE: tl.constexpr,
):
    """Fast contiguous block-max for BLOCK_SIZE == 8 using 3 pairwise maxima."""
    base_col = start_block.to(tl.int64) * 8
    rem = end.to(tl.int64) - base_col
    lane = tl.arange(0, TILE * 8)
    mask = lane < rem
    vals = tl.load(row_logits_ptr + base_col + lane, mask=mask, other=-float("inf"))
    x0, x1 = tl.split(tl.reshape(vals, (TILE * 4, 2)))
    x2, x3 = tl.split(tl.reshape(_max_with_nan(x0, x1), (TILE * 2, 2)))
    x4, x5 = tl.split(tl.reshape(_max_with_nan(x2, x3), (TILE, 2)))
    peak = _max_with_nan(x4, x5)
    peak = tl.where((end > 0) & (blocks == limit - 1), float("inf"), peak)
    return peak


@triton.jit
def _compute_block_scores_generic(
    row_logits_ptr,
    stride_col,
    blocks,
    end,
    limit,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
):
    """General block-max supporting arbitrary block_size and column stride."""
    lane = tl.arange(0, BLOCK_POW2)
    cols = blocks[:, None].to(tl.int64) * BLOCK_SIZE + lane[None, :].to(tl.int64)
    mask = (blocks[:, None] < limit) & (lane[None, :] < BLOCK_SIZE) & (cols < end)
    vals = tl.load(row_logits_ptr + cols * stride_col, mask=mask, other=-float("inf"))
    peak = tl.reduce(vals, 1, _max_with_nan)
    peak = tl.where((end > 0) & (blocks == limit - 1), float("inf"), peak)
    return peak


@triton.jit
def _boundary_bin(hist, rank, BINS: tl.constexpr):
    bins = tl.arange(0, BINS)
    suffix = tl.cumsum(hist, reverse=True)
    packed = tl.max(tl.where(suffix >= rank, (bins << 16) | (suffix - hist), 0))
    return packed >> 16, packed & 65535


@triton.jit
def _value_span_bins(vals, keys, valid, BINS: tl.constexpr):
    """Map fp32 values into [0, BINS - 1] linearly in value space (overflow-safe)."""
    finite = valid & (keys > 0) & (keys < 0xFF800000)
    lo = tl.min(tl.where(finite, vals, float("inf")))
    hi = tl.max(tl.where(finite, vals, -float("inf")))
    lo_h = lo * 0.5
    hi_h = hi * 0.5
    scale = (BINS - 2.0) / tl.maximum(hi_h - lo_h, 1e-20)
    buckets = tl.minimum(tl.maximum((vals * 0.5 - lo_h) * scale, 0.0), BINS - 2.0).to(
        tl.int32
    )
    return tl.where(keys >= 0xFF800000, BINS - 1, buckets)


@triton.jit
def _value_bins_with_range(vals, keys, lo_h, scale, BINS: tl.constexpr):
    """Bin fp32 values using a precomputed half-scaled (lo_h, scale) span."""
    buckets = tl.minimum(tl.maximum((vals * 0.5 - lo_h) * scale, 0.0), BINS - 2.0).to(
        tl.int32
    )
    return tl.where(keys >= 0xFF800000, BINS - 1, buckets)


@triton.jit
def _radix_digit(hist, left, RADIX: tl.constexpr):
    bins = tl.arange(0, RADIX)
    suffix = tl.cumsum(hist, reverse=True)
    packed = tl.max(tl.where(suffix >= left, (bins << 20) | (suffix - hist), 0))
    digit = (packed >> 20).to(tl.uint32)
    above = (packed & 0xFFFFF).to(tl.int32)
    return digit, left - above


@triton.jit
def _screen_single_tile_8(
    row_logits,
    start,
    stop,
    end,
    limit,
    dst_keys,
    dst_idxs,
    dst_omit,
    TILE: tl.constexpr,
    SLOTS: tl.constexpr,
    BINS: tl.constexpr,
):
    blocks = start + tl.arange(0, TILE)
    peak = _compute_block_scores_8_contig(row_logits, start, blocks, end, limit, TILE)
    keys = _fp32_to_ordered_key(peak, blocks < stop)
    valid = keys != 0
    buckets = _value_span_bins(peak, keys, valid, BINS)
    hist = tl.histogram(buckets, BINS, mask=valid)
    total_valid = tl.sum(hist)
    quota = tl.minimum(SLOTS, total_valid)
    cut, above = _boundary_bin(hist, tl.maximum(quota, 1), BINS)
    greater = valid & (buckets > cut)
    equal = valid & (buckets == cut)
    ranks = tl.cumsum(greater.to(tl.int32) | (equal.to(tl.int32) << 16))
    eq_rank = ranks >> 16
    keep = (quota > 0) & (greater | (equal & (eq_rank <= quota - above)))
    slot = tl.where(greater, (ranks & 65535) - 1, above + eq_rank - 1)
    omitted = tl.max(tl.where(valid & (~keep), keys, 0))
    tl.store(dst_keys + slot, keys.to(tl.int32, bitcast=True), mask=keep)
    tl.store(dst_idxs + slot, blocks.to(tl.int32), mask=keep)
    if quota < SLOTS:
        j_slot = tl.arange(0, SLOTS)
        tl.store(dst_keys + j_slot, 0, mask=j_slot >= quota)
    tl.store(dst_omit, omitted.to(tl.int32, bitcast=True))


@triton.jit
def _screen_stream_8(
    row_logits,
    start,
    stop,
    end,
    limit,
    dst_keys,
    dst_idxs,
    dst_omit,
    TILE: tl.constexpr,
    SLOTS: tl.constexpr,
    BINS: tl.constexpr,
):
    """Register-clean 3-pass streaming screen for partitions wider than 1024 blocks."""
    lane = tl.arange(0, TILE)
    lo = tl.full((), float("inf"), tl.float32)
    hi = tl.full((), -float("inf"), tl.float32)
    total_valid = tl.zeros((), dtype=tl.int32)

    for sb in tl.range(start, stop, TILE):
        blocks = sb + lane
        peak = _compute_block_scores_8_contig(row_logits, sb, blocks, end, limit, TILE)
        keys = _fp32_to_ordered_key(peak, blocks < stop)
        valid = keys != 0
        finite = valid & (keys < 0xFF800000)
        lo = tl.minimum(lo, tl.min(tl.where(finite, peak, float("inf"))))
        hi = tl.maximum(hi, tl.max(tl.where(finite, peak, -float("inf"))))
        total_valid += tl.sum(valid.to(tl.int32))

    quota = tl.minimum(SLOTS, total_valid)
    j_slot = tl.arange(0, SLOTS)
    if quota == 0:
        tl.store(dst_keys + j_slot, 0)
        tl.store(dst_omit, 0)
    else:
        lo_h = lo * 0.5
        hi_h = hi * 0.5
        scale = (BINS - 2.0) / tl.maximum(hi_h - lo_h, 1e-20)
        hist = tl.zeros((BINS,), dtype=tl.int32)
        for sb in tl.range(start, stop, TILE):
            blocks = sb + lane
            peak = _compute_block_scores_8_contig(
                row_logits, sb, blocks, end, limit, TILE
            )
            keys = _fp32_to_ordered_key(peak, blocks < stop)
            valid = keys != 0
            buckets = _value_bins_with_range(peak, keys, lo_h, scale, BINS)
            hist += tl.histogram(buckets, BINS, mask=valid)

        cut, above = _boundary_bin(hist, quota, BINS)
        need_eq = quota - above
        gt_off = tl.zeros((), dtype=tl.int32)
        eq_off = tl.zeros((), dtype=tl.int32)
        omitted_max = tl.full((), 0, tl.uint32)

        for sb in tl.range(start, stop, TILE):
            blocks = sb + lane
            peak = _compute_block_scores_8_contig(
                row_logits, sb, blocks, end, limit, TILE
            )
            keys = _fp32_to_ordered_key(peak, blocks < stop)
            valid = keys != 0
            buckets = _value_bins_with_range(peak, keys, lo_h, scale, BINS)
            greater = valid & (buckets > cut)
            equal = valid & (buckets == cut)
            ranks = tl.cumsum(greater.to(tl.int32) | (equal.to(tl.int32) << 16))
            gt_rank = gt_off + (ranks & 65535)
            eq_rank = eq_off + (ranks >> 16)
            keep = greater | (equal & (eq_rank <= need_eq))
            slot = tl.where(greater, gt_rank - 1, above + eq_rank - 1)
            tl.store(dst_keys + slot, keys.to(tl.int32, bitcast=True), mask=keep)
            tl.store(dst_idxs + slot, blocks.to(tl.int32), mask=keep)
            omitted_max = tl.maximum(
                omitted_max, tl.max(tl.where(valid & (~keep), keys, 0))
            )
            gt_off += tl.sum(greater.to(tl.int32))
            eq_off += tl.sum(equal.to(tl.int32))

        if quota < SLOTS:
            tl.store(dst_keys + j_slot, 0, mask=j_slot >= quota)
        tl.store(dst_omit, omitted_max.to(tl.int32, bitcast=True))


@triton.jit
def _screen_single_tile_generic(
    row_logits,
    stride_col,
    start,
    stop,
    end,
    limit,
    dst_keys,
    dst_idxs,
    dst_omit,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
    TILE: tl.constexpr,
    SLOTS: tl.constexpr,
    BINS: tl.constexpr,
):
    blocks = start + tl.arange(0, TILE)
    peak = _compute_block_scores_generic(
        row_logits, stride_col, blocks, end, limit, BLOCK_SIZE, BLOCK_POW2
    )
    keys = _fp32_to_ordered_key(peak, blocks < stop)
    valid = keys != 0
    buckets = _value_span_bins(peak, keys, valid, BINS)
    hist = tl.histogram(buckets, BINS, mask=valid)
    total_valid = tl.sum(hist)
    quota = tl.minimum(SLOTS, total_valid)
    cut, above = _boundary_bin(hist, tl.maximum(quota, 1), BINS)
    greater = valid & (buckets > cut)
    equal = valid & (buckets == cut)
    ranks = tl.cumsum(greater.to(tl.int32) | (equal.to(tl.int32) << 16))
    eq_rank = ranks >> 16
    keep = (quota > 0) & (greater | (equal & (eq_rank <= quota - above)))
    slot = tl.where(greater, (ranks & 65535) - 1, above + eq_rank - 1)
    omitted = tl.max(tl.where(valid & (~keep), keys, 0))
    tl.store(dst_keys + slot, keys.to(tl.int32, bitcast=True), mask=keep)
    tl.store(dst_idxs + slot, blocks.to(tl.int32), mask=keep)
    if quota < SLOTS:
        j_slot = tl.arange(0, SLOTS)
        tl.store(dst_keys + j_slot, 0, mask=j_slot >= quota)
    tl.store(dst_omit, omitted.to(tl.int32, bitcast=True))


@triton.jit
def _screen_stream_generic(
    row_logits,
    stride_col,
    start,
    stop,
    end,
    limit,
    dst_keys,
    dst_idxs,
    dst_omit,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
    TILE: tl.constexpr,
    SLOTS: tl.constexpr,
    BINS: tl.constexpr,
):
    lane = tl.arange(0, TILE)
    lo = tl.full((), float("inf"), tl.float32)
    hi = tl.full((), -float("inf"), tl.float32)
    total_valid = tl.zeros((), dtype=tl.int32)

    for sb in tl.range(start, stop, TILE):
        blocks = sb + lane
        peak = _compute_block_scores_generic(
            row_logits, stride_col, blocks, end, limit, BLOCK_SIZE, BLOCK_POW2
        )
        keys = _fp32_to_ordered_key(peak, blocks < stop)
        valid = keys != 0
        finite = valid & (keys < 0xFF800000)
        lo = tl.minimum(lo, tl.min(tl.where(finite, peak, float("inf"))))
        hi = tl.maximum(hi, tl.max(tl.where(finite, peak, -float("inf"))))
        total_valid += tl.sum(valid.to(tl.int32))

    quota = tl.minimum(SLOTS, total_valid)
    j_slot = tl.arange(0, SLOTS)
    if quota == 0:
        tl.store(dst_keys + j_slot, 0)
        tl.store(dst_omit, 0)
    else:
        lo_h = lo * 0.5
        hi_h = hi * 0.5
        scale = (BINS - 2.0) / tl.maximum(hi_h - lo_h, 1e-20)
        hist = tl.zeros((BINS,), dtype=tl.int32)
        for sb in tl.range(start, stop, TILE):
            blocks = sb + lane
            peak = _compute_block_scores_generic(
                row_logits, stride_col, blocks, end, limit, BLOCK_SIZE, BLOCK_POW2
            )
            keys = _fp32_to_ordered_key(peak, blocks < stop)
            valid = keys != 0
            buckets = _value_bins_with_range(peak, keys, lo_h, scale, BINS)
            hist += tl.histogram(buckets, BINS, mask=valid)

        cut, above = _boundary_bin(hist, quota, BINS)
        need_eq = quota - above
        gt_off = tl.zeros((), dtype=tl.int32)
        eq_off = tl.zeros((), dtype=tl.int32)
        omitted_max = tl.full((), 0, tl.uint32)

        for sb in tl.range(start, stop, TILE):
            blocks = sb + lane
            peak = _compute_block_scores_generic(
                row_logits, stride_col, blocks, end, limit, BLOCK_SIZE, BLOCK_POW2
            )
            keys = _fp32_to_ordered_key(peak, blocks < stop)
            valid = keys != 0
            buckets = _value_bins_with_range(peak, keys, lo_h, scale, BINS)
            greater = valid & (buckets > cut)
            equal = valid & (buckets == cut)
            ranks = tl.cumsum(greater.to(tl.int32) | (equal.to(tl.int32) << 16))
            gt_rank = gt_off + (ranks & 65535)
            eq_rank = eq_off + (ranks >> 16)
            keep = greater | (equal & (eq_rank <= need_eq))
            slot = tl.where(greater, gt_rank - 1, above + eq_rank - 1)
            tl.store(dst_keys + slot, keys.to(tl.int32, bitcast=True), mask=keep)
            tl.store(dst_idxs + slot, blocks.to(tl.int32), mask=keep)
            omitted_max = tl.maximum(
                omitted_max, tl.max(tl.where(valid & (~keep), keys, 0))
            )
            gt_off += tl.sum(greater.to(tl.int32))
            eq_off += tl.sum(equal.to(tl.int32))

        if quota < SLOTS:
            tl.store(dst_keys + j_slot, 0, mask=j_slot >= quota)
        tl.store(dst_omit, omitted_max.to(tl.int32, bitcast=True))


@triton.jit
def _fused_score_screen_kernel(
    logits_ptr,
    ends_ptr,
    out_ptr,
    scratch_ptr,
    stride_row,
    stride_col,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
    FAST_8: tl.constexpr,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    SLOTS: tl.constexpr,
    CHUNK: tl.constexpr,
    SHORT_TILE: tl.constexpr,
    BINS: tl.constexpr,
    HALF_OPT: tl.constexpr,
    HALF_SLOTS: tl.constexpr,
    HALF_POOL: tl.constexpr,
):
    p = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    end = tl.minimum(tl.maximum(tl.load(ends_ptr + row), 0), width)
    limit = tl.minimum((end + BLOCK_SIZE - 1) // BLOCK_SIZE, nblocks)
    row_logits = logits_ptr + row * stride_row

    # Fast path: live prefix has at most K blocks -> emit directly to out.
    if limit <= K:
        start_b = p * SHORT_TILE
        if start_b < K:
            blocks = start_b + tl.arange(0, SHORT_TILE)
            if start_b >= limit:
                tl.store(out_ptr + row * K + blocks, -1, mask=blocks < K)
            else:
                if FAST_8:
                    peak = _compute_block_scores_8_contig(
                        row_logits, start_b, blocks, end, limit, SHORT_TILE
                    )
                else:
                    peak = _compute_block_scores_generic(
                        row_logits,
                        stride_col,
                        blocks,
                        end,
                        limit,
                        BLOCK_SIZE,
                        BLOCK_POW2,
                    )
                valid = (blocks < limit) & (peak != -float("inf"))
                tl.store(
                    out_ptr + row * K + blocks,
                    tl.where(valid, blocks, -1),
                    mask=blocks < K,
                )
    elif HALF_OPT and (limit <= HALF_POOL):
        # Compact half-pool path when POOL == 8192 and limit <= 4096:
        # every partition has <= HALF_SLOTS (32) blocks, packed contiguously
        # into [0, HALF_POOL) so Stage 2 merges 4096 elements instead of 8192.
        per_part_h = (limit + PARTS - 1) // PARTS
        start_h = p * per_part_h
        stop_h = tl.minimum(start_h + per_part_h, limit)
        base_h = scratch_ptr + row * PARTS * (2 * SLOTS + 1)
        j_h = tl.arange(0, HALF_SLOTS)
        dst_k_h = base_h + p * HALF_SLOTS
        dst_i_h = base_h + HALF_POOL + p * HALF_SLOTS
        if start_h >= stop_h:
            tl.store(dst_k_h + j_h, 0)
        else:
            blocks_h = start_h + j_h
            if FAST_8:
                peak_h = _compute_block_scores_8_contig(
                    row_logits, start_h, blocks_h, end, limit, HALF_SLOTS
                )
            else:
                peak_h = _compute_block_scores_generic(
                    row_logits,
                    stride_col,
                    blocks_h,
                    end,
                    limit,
                    BLOCK_SIZE,
                    BLOCK_POW2,
                )
            keys_h = _fp32_to_ordered_key(peak_h, blocks_h < stop_h)
            tl.store(dst_k_h + j_h, keys_h.to(tl.int32, bitcast=True))
            tl.store(dst_i_h + j_h, blocks_h.to(tl.int32))
    else:
        # Wide path: partition [0, limit) dynamically across all PARTS CTAs.
        per_part = (limit + PARTS - 1) // PARTS
        start = p * per_part
        stop = tl.minimum(start + per_part, limit)
        chunk_len = tl.maximum(stop - start, 0)

        base = scratch_ptr + row * PARTS * (2 * SLOTS + 1)
        dst_keys = base + p * SLOTS
        dst_idxs = base + PARTS * SLOTS + p * SLOTS
        dst_omit = base + 2 * PARTS * SLOTS + p

        if chunk_len <= 0:
            j_slot = tl.arange(0, SLOTS)
            tl.store(dst_keys + j_slot, 0)
            tl.store(dst_omit, 0)
        elif chunk_len <= SLOTS:
            j_slot = tl.arange(0, SLOTS)
            blocks_s = start + j_slot
            if FAST_8:
                peak_s = _compute_block_scores_8_contig(
                    row_logits, start, blocks_s, end, limit, SLOTS
                )
            else:
                peak_s = _compute_block_scores_generic(
                    row_logits,
                    stride_col,
                    blocks_s,
                    end,
                    limit,
                    BLOCK_SIZE,
                    BLOCK_POW2,
                )
            keys_s = _fp32_to_ordered_key(peak_s, blocks_s < stop)
            tl.store(dst_keys + j_slot, keys_s.to(tl.int32, bitcast=True))
            tl.store(dst_idxs + j_slot, blocks_s.to(tl.int32))
            tl.store(dst_omit, 0)
        elif FAST_8:
            if chunk_len <= 256:
                _screen_single_tile_8(
                    row_logits,
                    start,
                    stop,
                    end,
                    limit,
                    dst_keys,
                    dst_idxs,
                    dst_omit,
                    256,
                    SLOTS,
                    BINS,
                )
            elif chunk_len <= 512:
                _screen_single_tile_8(
                    row_logits,
                    start,
                    stop,
                    end,
                    limit,
                    dst_keys,
                    dst_idxs,
                    dst_omit,
                    512,
                    SLOTS,
                    BINS,
                )
            elif chunk_len <= 1024:
                _screen_single_tile_8(
                    row_logits,
                    start,
                    stop,
                    end,
                    limit,
                    dst_keys,
                    dst_idxs,
                    dst_omit,
                    1024,
                    SLOTS,
                    BINS,
                )
            else:
                _screen_stream_8(
                    row_logits,
                    start,
                    stop,
                    end,
                    limit,
                    dst_keys,
                    dst_idxs,
                    dst_omit,
                    512,
                    SLOTS,
                    BINS,
                )
        else:
            if chunk_len <= CHUNK:
                _screen_single_tile_generic(
                    row_logits,
                    stride_col,
                    start,
                    stop,
                    end,
                    limit,
                    dst_keys,
                    dst_idxs,
                    dst_omit,
                    BLOCK_SIZE,
                    BLOCK_POW2,
                    CHUNK,
                    SLOTS,
                    BINS,
                )
            else:
                _screen_stream_generic(
                    row_logits,
                    stride_col,
                    start,
                    stop,
                    end,
                    limit,
                    dst_keys,
                    dst_idxs,
                    dst_omit,
                    BLOCK_SIZE,
                    BLOCK_POW2,
                    CHUNK,
                    SLOTS,
                    BINS,
                )


@triton.jit
def _recover_exact_row(
    row_logits,
    stride_col,
    out_row,
    scratch_base,
    work_ptr,
    end,
    limit,
    width,
    lower_threshold,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
    FAST_8: tl.constexpr,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    SLOTS: tl.constexpr,
    POOL: tl.constexpr,
    REC_TILE: tl.constexpr,
):
    """Exact 4-pass radix recovery scanning only partitions with omitted > threshold."""
    p_arr = tl.arange(0, PARTS)
    omits = tl.load(scratch_base + 2 * PARTS * SLOTS + p_arr).to(
        tl.uint32, bitcast=True
    )
    rescan = omits > lower_threshold
    tl.store(work_ptr + tl.cumsum(rescan.to(tl.int32)) - 1, p_arr, mask=rescan)
    tl.debug_barrier()
    n_rescan = tl.sum(rescan.to(tl.int32))

    slot = tl.arange(0, POOL)
    part_of_slot = slot // SLOTS
    slot_omit = tl.load(scratch_base + 2 * PARTS * SLOTS + part_of_slot).to(
        tl.uint32, bitcast=True
    )
    safe_keys = tl.load(scratch_base + slot).to(tl.uint32, bitcast=True)
    safe_valid = (slot_omit <= lower_threshold) & (safe_keys != 0)

    per_part = (limit + PARTS - 1) // PARTS
    lane = tl.arange(0, REC_TILE)

    total_valid = tl.sum(safe_valid.to(tl.int32))
    for ri in range(n_rescan):
        rp = tl.load(work_ptr + ri)
        p_start = rp * per_part
        p_stop = tl.minimum(p_start + per_part, limit)
        for sb in tl.range(p_start, p_stop, REC_TILE):
            blocks = sb + lane
            if FAST_8:
                peak = _compute_block_scores_8_contig(
                    row_logits, sb, blocks, end, limit, REC_TILE
                )
            else:
                peak = _compute_block_scores_generic(
                    row_logits, stride_col, blocks, end, limit, BLOCK_SIZE, BLOCK_POW2
                )
            tk = _fp32_to_ordered_key(peak, blocks < p_stop)
            total_valid += tl.sum((tk != 0).to(tl.int32))

    k_eff = tl.minimum(K, total_valid)
    if k_eff < K:
        oj = tl.arange(0, K)
        tl.store(out_row + oj, -1)
    if k_eff > 0:
        prefix = tl.full((), 0, tl.uint32)
        mask = tl.full((), 0, tl.uint32)
        left = k_eff
        for shift in tl.static_range(24, -1, -8):
            digits = ((safe_keys >> shift) & 255).to(tl.int32)
            hist = tl.histogram(
                digits, 256, mask=safe_valid & ((safe_keys & mask) == prefix)
            )
            for ri in range(n_rescan):
                rp = tl.load(work_ptr + ri)
                p_start = rp * per_part
                p_stop = tl.minimum(p_start + per_part, limit)
                for sb in tl.range(p_start, p_stop, REC_TILE):
                    blocks = sb + lane
                    if FAST_8:
                        peak = _compute_block_scores_8_contig(
                            row_logits, sb, blocks, end, limit, REC_TILE
                        )
                    else:
                        peak = _compute_block_scores_generic(
                            row_logits,
                            stride_col,
                            blocks,
                            end,
                            limit,
                            BLOCK_SIZE,
                            BLOCK_POW2,
                        )
                    tk = _fp32_to_ordered_key(peak, blocks < p_stop)
                    td = ((tk >> shift) & 255).to(tl.int32)
                    hist += tl.histogram(
                        td, 256, mask=(tk != 0) & ((tk & mask) == prefix)
                    )
            digit, left = _radix_digit(hist, left, 256)
            prefix |= digit << shift
            mask |= tl.full((), 255, tl.uint32) << shift

        gt = safe_valid & (safe_keys > prefix)
        eq = safe_valid & (safe_keys == prefix)
        er = tl.cumsum(eq.to(tl.int32))
        pos = tl.where(gt, tl.cumsum(gt.to(tl.int32)) - 1, k_eff - left + er - 1)
        safe_idx = tl.load(scratch_base + PARTS * SLOTS + slot)
        tl.store(out_row + pos, safe_idx, mask=gt | (eq & (er <= left)))
        greater_cnt = tl.sum(gt.to(tl.int32))
        equal_cnt = tl.sum(eq.to(tl.int32))

        for ri in range(n_rescan):
            rp = tl.load(work_ptr + ri)
            p_start = rp * per_part
            p_stop = tl.minimum(p_start + per_part, limit)
            for sb in tl.range(p_start, p_stop, REC_TILE):
                blocks = sb + lane
                if FAST_8:
                    peak = _compute_block_scores_8_contig(
                        row_logits, sb, blocks, end, limit, REC_TILE
                    )
                else:
                    peak = _compute_block_scores_generic(
                        row_logits,
                        stride_col,
                        blocks,
                        end,
                        limit,
                        BLOCK_SIZE,
                        BLOCK_POW2,
                    )
                tk = _fp32_to_ordered_key(peak, blocks < p_stop)
                tg = (tk != 0) & (tk > prefix)
                te = (tk != 0) & (tk == prefix)
                erank = equal_cnt + tl.cumsum(te.to(tl.int32))
                dst = tl.where(
                    tg,
                    greater_cnt + tl.cumsum(tg.to(tl.int32)) - 1,
                    k_eff - left + erank - 1,
                )
                tl.store(
                    out_row + dst,
                    blocks.to(tl.int32),
                    mask=tg | (te & (erank <= left)),
                )
                greater_cnt += tl.sum(tg.to(tl.int32))
                equal_cnt += tl.sum(te.to(tl.int32))


@triton.jit
def _merge_half_pool_exact(
    base,
    out_row,
    tmp_ptr,
    K: tl.constexpr,
    SUB_POOL: tl.constexpr,
    BINS: tl.constexpr,
    CAP: tl.constexpr,
    USE_TLE: tl.constexpr,
):
    """Exact merge over a contiguous SUB_POOL buffer with zero omitted blocks."""
    j = tl.arange(0, SUB_POOL)
    keys = tl.load(base + j).to(tl.uint32, bitcast=True)
    indices = tl.load(base + SUB_POOL + j)
    valid = keys != 0
    total_valid = tl.sum(valid.to(tl.int32))
    if total_valid <= K:
        oj = tl.arange(0, K)
        tl.store(out_row + oj, -1)
        tl.debug_barrier()
        pos = tl.cumsum(valid.to(tl.int32)) - 1
        tl.store(out_row + pos, indices, mask=valid)
    elif USE_TLE:
        vals = _ordered_key_to_fp32(keys)
        buckets = _value_span_bins(vals, keys, valid, BINS)
        smem_hist = tle.gpu.alloc(
            (BINS,),
            tl.int32,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        smem_buf = tle.gpu.alloc(
            (CAP,),
            tl.uint64,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        smem_cnt = tle.gpu.alloc(
            (1,),
            tl.int32,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        bins = tl.arange(0, BINS)
        tl.store(tle.gpu.local_ptr(smem_hist, (bins,)), 0)
        tl.store(tle.gpu.local_ptr(smem_cnt, (tl.arange(0, 1),)), 0)
        tl.debug_barrier()
        tl.atomic_add(
            tle.gpu.local_ptr(smem_hist, (buckets,)),
            1,
            mask=valid,
            sem="relaxed",
            scope="cta",
        )
        tl.debug_barrier()
        hist = tl.load(tle.gpu.local_ptr(smem_hist, (bins,)))
        cut, above = _boundary_bin(hist, K, BINS)
        need = K - above
        eq = valid & (buckets == cut)
        count = tl.sum(eq.to(tl.int32))
        if count <= CAP:
            greater = valid & (buckets > cut)
            res = tl.atomic_add(
                tle.gpu.local_ptr(smem_cnt, (tl.full((SUB_POOL,), 0, tl.int32),)),
                tl.where(greater, 1, 65536),
                mask=greater | eq,
                sem="relaxed",
                scope="cta",
            )
            tl.store(out_row + (res & 65535), indices, mask=greater)
            slot_c = tl.where(eq, res >> 16, 0)
            pair = (keys.to(tl.uint64) << 32) | indices.to(tl.uint32)
            tl.store(tle.gpu.local_ptr(smem_buf, (slot_c,)), pair, mask=eq)
            tl.debug_barrier()
            jc = tl.arange(0, CAP)
            packed = tl.load(tle.gpu.local_ptr(smem_buf, (jc,)))
            packed = tl.where(jc < count, packed, 0)
            ordered = tl.sort(packed, descending=True)
            tl.store(out_row + above + jc, ordered.to(tl.int32), mask=jc < need)
        else:
            threshold = tl.full((), 0, tl.uint32)
            eq_mask = eq
            left = need
            for shift in tl.static_range(24, -1, -8):
                digits = ((keys >> shift) & 255).to(tl.int32)
                digit, left = _radix_digit(
                    tl.histogram(digits, 256, mask=eq_mask), left, 256
                )
                threshold |= digit << shift
                eq_mask &= digits == digit
            greater = valid & (keys > threshold)
            equal = valid & (keys == threshold)
            ranks = tl.cumsum(greater.to(tl.int32) | (equal.to(tl.int32) << 16))
            eq_rank = ranks >> 16
            pos = tl.where(greater, (ranks & 65535) - 1, K - left + eq_rank - 1)
            tl.store(
                out_row + pos,
                indices,
                mask=greater | (equal & (eq_rank <= left)),
            )
    else:
        vals = _ordered_key_to_fp32(keys)
        buckets = _value_span_bins(vals, keys, valid, BINS)
        hist = tl.histogram(buckets, BINS, mask=valid)
        cut, above = _boundary_bin(hist, K, BINS)
        need = K - above
        eq = valid & (buckets == cut)
        count = tl.sum(eq.to(tl.int32))
        if count <= CAP:
            greater = valid & (buckets > cut)
            ranks = tl.cumsum(greater.to(tl.int32) | (eq.to(tl.int32) << 16))
            tl.store(out_row + (ranks & 65535) - 1, indices, mask=greater)
            slot_c = (ranks >> 16) - 1
            tl.store(tmp_ptr + slot_c, keys.to(tl.int32, bitcast=True), mask=eq)
            tl.store(tmp_ptr + CAP + slot_c, indices, mask=eq)
            tl.debug_barrier()
            jc = tl.arange(0, CAP)
            ck = tl.load(tmp_ptr + jc, mask=jc < count, other=0).to(
                tl.uint32, bitcast=True
            )
            ci = tl.load(tmp_ptr + CAP + jc, mask=jc < count, other=0).to(tl.uint32)
            ordered = tl.sort((ck.to(tl.uint64) << 32) | ci, descending=True)
            tl.store(out_row + above + jc, ordered.to(tl.int32), mask=jc < need)
        else:
            threshold = tl.full((), 0, tl.uint32)
            eq_mask = eq
            left = need
            for shift in tl.static_range(24, -1, -8):
                digits = ((keys >> shift) & 255).to(tl.int32)
                digit, left = _radix_digit(
                    tl.histogram(digits, 256, mask=eq_mask), left, 256
                )
                threshold |= digit << shift
                eq_mask &= digits == digit
            greater = valid & (keys > threshold)
            equal = valid & (keys == threshold)
            ranks = tl.cumsum(greater.to(tl.int32) | (equal.to(tl.int32) << 16))
            eq_rank = ranks >> 16
            pos = tl.where(greater, (ranks & 65535) - 1, K - left + eq_rank - 1)
            tl.store(
                out_row + pos,
                indices,
                mask=greater | (equal & (eq_rank <= left)),
            )


@triton.jit
def _merge_candidates_kernel(
    logits_ptr,
    ends_ptr,
    out_ptr,
    scratch_ptr,
    workspace_ptr,
    stride_row,
    stride_col,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
    FAST_8: tl.constexpr,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    SLOTS: tl.constexpr,
    POOL: tl.constexpr,
    BINS: tl.constexpr,
    CAP: tl.constexpr,
    REC_TILE: tl.constexpr,
    USE_TLE: tl.constexpr,
    HALF_OPT: tl.constexpr,
    HALF_POOL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    end = tl.minimum(tl.maximum(tl.load(ends_ptr + row), 0), width)
    limit = tl.minimum((end + BLOCK_SIZE - 1) // BLOCK_SIZE, nblocks)
    if HALF_OPT and ((limit > K) & (limit <= HALF_POOL)):
        out_row_h = out_ptr + row * K
        base_h = scratch_ptr + row * PARTS * (2 * SLOTS + 1)
        tmp_ptr_h = workspace_ptr.to(tl.pointer_type(tl.int32)) + row * (
            2 * CAP + PARTS
        )
        _merge_half_pool_exact(
            base_h, out_row_h, tmp_ptr_h, K, HALF_POOL, BINS, CAP, USE_TLE
        )
    elif limit > K:
        out_row = out_ptr + row * K
        base = scratch_ptr + row * PARTS * (2 * SLOTS + 1)
        j = tl.arange(0, POOL)
        keys = tl.load(base + j).to(tl.uint32, bitcast=True)
        indices = tl.load(base + PARTS * SLOTS + j)
        valid = keys != 0
        total_valid = tl.sum(valid.to(tl.int32))
        p_arr = tl.arange(0, PARTS)
        max_omitted = tl.max(
            tl.load(base + 2 * PARTS * SLOTS + p_arr).to(tl.uint32, bitcast=True)
        )

        if (total_valid <= K) & (max_omitted == 0):
            oj = tl.arange(0, K)
            tl.store(out_row + oj, -1)
            tl.debug_barrier()
            pos = tl.cumsum(valid.to(tl.int32)) - 1
            tl.store(out_row + pos, indices, mask=valid)
        else:
            if total_valid <= K:
                threshold = tl.full((), 0, tl.uint32)
            elif USE_TLE:
                vals = _ordered_key_to_fp32(keys)
                buckets = _value_span_bins(vals, keys, valid, BINS)
                smem_hist = tle.gpu.alloc(
                    (BINS,),
                    tl.int32,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=False,
                )
                smem_buf = tle.gpu.alloc(
                    (CAP,),
                    tl.uint64,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=False,
                )
                smem_cnt = tle.gpu.alloc(
                    (1,),
                    tl.int32,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=False,
                )
                bins = tl.arange(0, BINS)
                tl.store(tle.gpu.local_ptr(smem_hist, (bins,)), 0)
                tl.store(tle.gpu.local_ptr(smem_cnt, (tl.arange(0, 1),)), 0)
                tl.debug_barrier()
                tl.atomic_add(
                    tle.gpu.local_ptr(smem_hist, (buckets,)),
                    1,
                    mask=valid,
                    sem="relaxed",
                    scope="cta",
                )
                tl.debug_barrier()
                hist = tl.load(tle.gpu.local_ptr(smem_hist, (bins,)))
                cut, above = _boundary_bin(hist, K, BINS)
                need = K - above
                eq = valid & (buckets == cut)
                count = tl.sum(eq.to(tl.int32))
                if count <= CAP:
                    greater = valid & (buckets > cut)
                    res = tl.atomic_add(
                        tle.gpu.local_ptr(smem_cnt, (tl.full((POOL,), 0, tl.int32),)),
                        tl.where(greater, 1, 65536),
                        mask=greater | eq,
                        sem="relaxed",
                        scope="cta",
                    )
                    tl.store(out_row + (res & 65535), indices, mask=greater)
                    slot_c = tl.where(eq, res >> 16, 0)
                    pair = (keys.to(tl.uint64) << 32) | indices.to(tl.uint32)
                    tl.store(tle.gpu.local_ptr(smem_buf, (slot_c,)), pair, mask=eq)
                    tl.debug_barrier()
                    jc = tl.arange(0, CAP)
                    packed = tl.load(tle.gpu.local_ptr(smem_buf, (jc,)))
                    packed = tl.where(jc < count, packed, 0)
                    ordered = tl.sort(packed, descending=True)
                    threshold = tl.max(tl.where(jc == need - 1, ordered >> 32, 0)).to(
                        tl.uint32
                    )
                    tl.store(out_row + above + jc, ordered.to(tl.int32), mask=jc < need)
                else:
                    threshold = tl.full((), 0, tl.uint32)
                    eq_mask = eq
                    left = need
                    for shift in tl.static_range(24, -1, -8):
                        digits = ((keys >> shift) & 255).to(tl.int32)
                        digit, left = _radix_digit(
                            tl.histogram(digits, 256, mask=eq_mask), left, 256
                        )
                        threshold |= digit << shift
                        eq_mask &= digits == digit
                    greater = valid & (keys > threshold)
                    equal = valid & (keys == threshold)
                    ranks = tl.cumsum(greater.to(tl.int32) | (equal.to(tl.int32) << 16))
                    eq_rank = ranks >> 16
                    pos = tl.where(greater, (ranks & 65535) - 1, K - left + eq_rank - 1)
                    tl.store(
                        out_row + pos,
                        indices,
                        mask=greater | (equal & (eq_rank <= left)),
                    )
            else:
                tmp_ptr = workspace_ptr.to(tl.pointer_type(tl.int32)) + row * (
                    2 * CAP + PARTS
                )
                vals = _ordered_key_to_fp32(keys)
                buckets = _value_span_bins(vals, keys, valid, BINS)
                hist = tl.histogram(buckets, BINS, mask=valid)
                cut, above = _boundary_bin(hist, K, BINS)
                need = K - above
                eq = valid & (buckets == cut)
                count = tl.sum(eq.to(tl.int32))
                if count <= CAP:
                    greater = valid & (buckets > cut)
                    ranks = tl.cumsum(greater.to(tl.int32) | (eq.to(tl.int32) << 16))
                    tl.store(out_row + (ranks & 65535) - 1, indices, mask=greater)
                    slot_c = (ranks >> 16) - 1
                    tl.store(tmp_ptr + slot_c, keys.to(tl.int32, bitcast=True), mask=eq)
                    tl.store(tmp_ptr + CAP + slot_c, indices, mask=eq)
                    tl.debug_barrier()
                    jc = tl.arange(0, CAP)
                    ck = tl.load(tmp_ptr + jc, mask=jc < count, other=0).to(
                        tl.uint32, bitcast=True
                    )
                    ci = tl.load(tmp_ptr + CAP + jc, mask=jc < count, other=0).to(
                        tl.uint32
                    )
                    ordered = tl.sort((ck.to(tl.uint64) << 32) | ci, descending=True)
                    threshold = tl.max(tl.where(jc == need - 1, ordered >> 32, 0)).to(
                        tl.uint32
                    )
                    tl.store(out_row + above + jc, ordered.to(tl.int32), mask=jc < need)
                else:
                    threshold = tl.full((), 0, tl.uint32)
                    eq_mask = eq
                    left = need
                    for shift in tl.static_range(24, -1, -8):
                        digits = ((keys >> shift) & 255).to(tl.int32)
                        digit, left = _radix_digit(
                            tl.histogram(digits, 256, mask=eq_mask), left, 256
                        )
                        threshold |= digit << shift
                        eq_mask &= digits == digit
                    greater = valid & (keys > threshold)
                    equal = valid & (keys == threshold)
                    ranks = tl.cumsum(greater.to(tl.int32) | (equal.to(tl.int32) << 16))
                    eq_rank = ranks >> 16
                    pos = tl.where(greater, (ranks & 65535) - 1, K - left + eq_rank - 1)
                    tl.store(
                        out_row + pos,
                        indices,
                        mask=greater | (equal & (eq_rank <= left)),
                    )

            if max_omitted > threshold:
                tl.debug_barrier()
                work_ptr = workspace_ptr.to(tl.pointer_type(tl.int32)) + row * (
                    2 * CAP + PARTS
                )
                _recover_exact_row(
                    logits_ptr + row * stride_row,
                    stride_col,
                    out_row,
                    base,
                    work_ptr,
                    end,
                    limit,
                    width,
                    threshold,
                    BLOCK_SIZE,
                    BLOCK_POW2,
                    FAST_8,
                    K,
                    PARTS,
                    SLOTS,
                    POOL,
                    REC_TILE,
                )


def select_candidate_blocks_cooperative(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    workspace: torch.Tensor | None = None,
) -> None:
    """MetaX C550 fused ``select_candidate_blocks_cooperative``."""
    logger.debug("GEMS_METAX SELECT_CANDIDATE_BLOCKS_COOPERATIVE")
    _check_inputs(logits, row_ends, block_size, out)
    rows, width = logits.shape
    k = out.shape[1]
    nblocks = triton.cdiv(width, block_size)
    if not supports_cooperative_candidates(rows, nblocks, k):
        raise NotImplementedError(
            "select_candidate_blocks_cooperative supports 0 < rows <= "
            f"{AUTO_COOPERATIVE_MAX_ROWS}, k in {SUPPORTED_K} and nblocks % 4 == 0; "
            f"got rows={rows}, nblocks={nblocks}, k={k}"
        )
    if workspace is not None and (
        workspace.dtype != torch.uint8
        or workspace.numel() < RADIX_TOPK_WORKSPACE_SIZE
        or workspace.device != logits.device
    ):
        raise ValueError(
            "select_candidate_blocks_cooperative: workspace must be a uint8 buffer of "
            f">= {RADIX_TOPK_WORKSPACE_SIZE} bytes on the logits device"
        )
    if nblocks == 0:
        out.fill_(-1)
        return

    if workspace is None:
        workspace = _get_scratch(
            1, 1, RADIX_TOPK_WORKSPACE_SIZE // 8, logits.device
        ).view(torch.uint8)

    fast_8 = block_size == 8 and logits.stride(1) == 1
    block_pow2 = triton.next_power_of_2(block_size)
    parts, slots, chunk, short_tile, screen_warps, merge_warps = _select_launch_config(
        rows, k, fast_8, block_pow2
    )
    pool = parts * slots
    scratch = _get_scratch(rows, parts, slots, logits.device)
    screen_bins = 64
    merge_bins = 256 if pool <= 2048 else 512
    merge_cap = 128
    rec_tile = 512 if fast_8 else max(64, min(256, 4096 // max(block_pow2, 1)))
    use_tle = _HAS_TLE_SMEM and _is_c550(logits.device)
    half_opt = pool == 8192 and k == 2048
    half_slots = slots // 2
    half_pool = pool // 2

    _fused_score_screen_kernel[(parts, rows)](
        logits,
        row_ends,
        out,
        scratch,
        logits.stride(0),
        logits.stride(1),
        width,
        nblocks,
        BLOCK_SIZE=block_size,
        BLOCK_POW2=block_pow2,
        FAST_8=fast_8,
        K=k,
        PARTS=parts,
        SLOTS=slots,
        CHUNK=chunk,
        SHORT_TILE=short_tile,
        BINS=screen_bins,
        HALF_OPT=half_opt,
        HALF_SLOTS=half_slots,
        HALF_POOL=half_pool,
        num_warps=screen_warps,
        num_stages=1,
    )

    _merge_candidates_kernel[(rows,)](
        logits,
        row_ends,
        out,
        scratch,
        workspace,
        logits.stride(0),
        logits.stride(1),
        width,
        nblocks,
        BLOCK_SIZE=block_size,
        BLOCK_POW2=block_pow2,
        FAST_8=fast_8,
        K=k,
        PARTS=parts,
        SLOTS=slots,
        POOL=pool,
        BINS=merge_bins,
        CAP=merge_cap,
        REC_TILE=rec_tile,
        USE_TLE=use_tle,
        HALF_OPT=half_opt,
        HALF_POOL=half_pool,
        num_warps=merge_warps,
        num_stages=1,
    )
