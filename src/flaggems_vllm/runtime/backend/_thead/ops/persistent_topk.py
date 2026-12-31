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

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils.triton_version_utils import has_triton_tle

USED_TLE_PRIMITIVES = ("cumsum", "gpu.alloc", "gpu.local_ptr")

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle as tle_api

        HAS_TLE = bool(tle_api.is_tle_supported(USED_TLE_PRIMITIVES))
        if HAS_TLE:
            import triton.experimental.tle.language as tle
        else:
            tle = None
    except (ImportError, AttributeError):
        tle = None
        HAS_TLE = False
else:
    tle = None
    HAS_TLE = False

THREADS_PER_BLOCK = 1024
RADIX = 256
MEDIUN_HIST_BYTES = 2 * (RADIX + 128) * 4  # 3072
MEDIUM_SCALARS_BYTES = 5 * 4  # 20
MEDIUM_HEADER_SIZE = (MEDIUN_HIST_BYTES + MEDIUM_SCALARS_BYTES + 127) & (~127)  # 3200
MAX_BUFFERED_ITEMS = 4096
SMEM_MEDIUM = MEDIUM_HEADER_SIZE + 2 * MAX_BUFFERED_ITEMS * 4  # 35968
# PPU tier for a single row (2026-09-02): 96KB -> max_chunk_elements 24056
# -> chunk 16384 -> ctas_per_group 16 (measured best for num_rows==1:
# cpg16 1.61x vs generic cpg32 1.35x on seq=262144). Full 256KB would give
# cpg=8 (1.36x) for a lone row; 96KB lands on the cpg=16 sweet spot.
SMEM_TIER_R1 = 98304
RADIX_THRESHOLD = 32768
DECODE_BINS = 2048
HIST2048_THRESHOLD = 8192
FIXED_SMEM_LARGE = ((RADIX + RADIX + 5) * 4 + 15) & (~15)  # 2080
# Medium path with bin replay needs up to 32768 uint32 of shared_ordered.
# SMEM_MEDIUM_QUAD_C = 32768 → 128KB. Must fit within max_smem_per_block.
MEDIUM_REPLAY_SMEM = 32768 * 4  # 131072 bytes
# Medium/decode paths reuse shared_ordered's smem (mirroring vLLM's single
# extern __shared__ buffer). SMEM_MEDIUM // 4 = 8992 uint32s cover both the
# medium layout (8992) and the decode layout (8192).
SMEM_MEDIUM_QUAD = SMEM_MEDIUM // 4  # 8992
# Decode path layout constants (see histogram_2048_topk in persistent_topk.cuh)
DECODE_SBASE = 8192 - 8  # 8184
DECODE_RHIST = RADIX + 128  # 384
DECODE_BOFF = 2 * DECODE_RHIST  # 768
DECODE_DBUF = (DECODE_SBASE - DECODE_BOFF) // 2  # 3708

logger = logging.getLogger(__name__)


@triton.jit
def _convert_to_uint32_v2(x):
    bits = x.to(tl.uint32, bitcast=True)
    return tl.where((bits & 0x80000000) != 0, ~bits, (bits | 0x80000000))


@triton.jit
def _convert_to_uint8(x):
    # FP16 high 8 bits -> 256-bin coarse key (order-preserving).
    h = x.to(tl.float16)
    bits = h.to(tl.uint16, bitcast=True)
    key = tl.where((bits & 0x8000) != 0, ~bits, bits | 0x8000)
    return (key >> 8).to(tl.int32)


@triton.jit
def _decode_bin(x):
    # FP16 high 11 bits -> 2048-bin decode key (order-preserving).
    h = x.to(tl.float16)
    bits = h.to(tl.uint16, bitcast=True)
    key = tl.where((bits & 0x8000) != 0, ~bits, bits | 0x8000)
    return (key >> 5).to(tl.int32)


@triton.jit
def _barrier_with_atomic_add(
    arrival_counter_ptr,
    zeros,
    lane,
    thresold,
):
    tl.atomic_add(
        arrival_counter_ptr + zeros,
        1,
        mask=lane == 0,
        sem="release",
        scope="gpu",
    )
    # PPU: tl.atomic_add(ptr, 0, sem="acquire", scope="gpu") used as a spin
    # read never observes other CTAs' release writes at >= 8 CTAs (deadlock).
    # A volatile load sees the release-atomically-published counter (verified
    # on PPU-ZW810E: cross-CTA data written before the barrier is visible
    # after the spin).
    arrival_counter = tl.load(arrival_counter_ptr, volatile=True)
    while arrival_counter < thresold:
        arrival_counter = tl.load(arrival_counter_ptr, volatile=True)


@triton.jit
def _radix_prefix_mask(round_idx: tl.constexpr):
    # PPU: the generic `(~0) << shift` form is an int32 value mixed into
    # uint32 key arithmetic; mixed-type AND misbehaves on PPU-ZW810E
    # (rounds >= 1 match almost nothing). Build the mask as uint32.
    if round_idx == 0:
        return tl.full((), 0, tl.uint32)
    return tl.full((), 0xFFFFFFFF, tl.uint32) << (32 - round_idx * 8)


# Extracted from persistent_topk.cuh in https://github.com/vllm-project/vllm
@triton.jit
def _radix_topk(
    row_input,
    row_output,
    seq_len,
    my_chunk_start,
    CHUNK_SIZE: tl.constexpr,
    local_histogram_ptr,
    suffix_sum_ptr,
    shared_scalars_ptr,
    shared_ordered_ptr,
    g_histogram_ptr,
    g_state_ptr,
    cta_in_group,
    ctas_per_group,
    barrier_phase,
    iter_idx,
    TOPK: tl.constexpr,
    VEC_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    RADIX: tl.constexpr = 256

    my_chunk_end = my_chunk_start + CHUNK_SIZE
    my_chunk_end = min(my_chunk_end, seq_len)
    actual_chunk_size = my_chunk_end - my_chunk_start if my_chunk_start < seq_len else 0
    lane = tl.arange(0, BLOCK_SIZE)
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.uint32)
    zeros_2d = tl.zeros([BLOCK_SIZE, VEC_SIZE], dtype=tl.uint32)
    vec = tl.arange(0, VEC_SIZE)

    # -- Stage 1: Load chunk to shared memory as ordered uint32 --
    # TODO: remove rem_tiles, rem_elems
    n_vec_full = actual_chunk_size // (BLOCK_SIZE * VEC_SIZE)
    rem_tiles = (actual_chunk_size - n_vec_full * BLOCK_SIZE * VEC_SIZE) // BLOCK_SIZE
    rem_elems = actual_chunk_size % BLOCK_SIZE
    for t in tl.range(0, n_vec_full):
        base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        x = tl.load(row_input + my_chunk_start + offs)
        bits = _convert_to_uint32_v2(x)
        tl.store(shared_ordered_ptr + offs, bits)
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        x = tl.load(row_input + my_chunk_start + offs)
        bits = _convert_to_uint32_v2(x)
        tl.store(shared_ordered_ptr + offs, bits)
    if rem_elems > 0:
        offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
        in_range = lane < rem_elems
        x = tl.load(
            row_input + my_chunk_start + offs, mask=in_range, other=float("-inf")
        )
        bits = _convert_to_uint32_v2(x)
        tl.store(shared_ordered_ptr + offs, bits, mask=in_range)
    tl.debug_barrier()

    # -- Init radix select state --
    tl.store(shared_scalars_ptr + zeros, 0, mask=lane == 0)  # prefix
    tl.store(shared_scalars_ptr + 1 + zeros, TOPK, mask=lane == 0)  # remaining_k
    tl.debug_barrier()

    # -- Initial barrier --
    _barrier_with_atomic_add(
        g_state_ptr + 2,
        zeros,
        lane,
        (barrier_phase + 1) * ctas_per_group,
    )
    barrier_phase += 1
    # tl.debug_barrier()

    if cta_in_group == 0:
        tl.atomic_xchg(
            g_state_ptr + 3 + zeros, 0, mask=lane == 0, sem="relaxed", scope="gpu"
        )  # output_counter

    # -- Stage 2: 4 rounds of radix select --
    for round_idx in tl.static_range(0, 4):
        shift_bits = 24 - round_idx * 8
        prefix = tl.load(shared_scalars_ptr)
        remaining_k = tl.load(shared_scalars_ptr + 1)

        # current_hist inited zero in host-side or pre iter of group
        # PPU: dedicated buffer per round (no 3-buffer rotation). The rotation's
        # CTA0 zeroing raced with other CTAs' in-flight adds / reads on
        # PPU-ZW810E (gpu-scope atomic arrival order is not reliable across
        # the volatile-spin barrier): round>=3 reads could see stale data
        # from round 0, corrupting the pivot (observed low byte 0xC0 = round
        # 0's bin). Buffers are zeroed once per kernel launch by the host.
        current_hist_ptr = g_histogram_ptr + round_idx * RADIX

        tl.store(local_histogram_ptr + lane, 0, mask=lane < RADIX)
        tl.debug_barrier()

        # TODO: no vec load from smem
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
            offs = base[:, None] + vec[None, :]
            ordered = tl.load(shared_ordered_ptr + offs)
            mask = _radix_prefix_mask(round_idx)
            match = (ordered & mask) == prefix
            bucket = (ordered >> shift_bits) & 0xFF
            tl.atomic_add(
                local_histogram_ptr + bucket,
                1,
                mask=match,
                sem="relaxed",
                scope="cta",
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
            ordered = tl.load(shared_ordered_ptr + offs)
            mask = _radix_prefix_mask(round_idx)
            match = (ordered & mask) == prefix
            bucket = (ordered >> shift_bits) & 0xFF
            tl.atomic_add(
                local_histogram_ptr + bucket,
                1,
                mask=match,
                sem="relaxed",
                scope="cta",
            )
        if rem_elems > 0:
            offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
            in_range = lane < rem_elems
            ordered = tl.load(shared_ordered_ptr + offs, mask=in_range, other=0)
            mask = _radix_prefix_mask(round_idx)
            match = (ordered & mask) == prefix
            bucket = (ordered >> shift_bits) & 0xFF
            tl.atomic_add(
                local_histogram_ptr + bucket,
                1,
                mask=match & in_range,
                sem="relaxed",
                scope="cta",
            )
        tl.debug_barrier()

        counts = tl.load(local_histogram_ptr + lane, mask=lane < RADIX)
        tl.atomic_add(
            current_hist_ptr + lane,
            counts,
            mask=(counts > 0) & (lane < RADIX),
            sem="relaxed",
            scope="gpu",
        )

        _barrier_with_atomic_add(
            g_state_ptr + 2,
            zeros,
            lane,
            (barrier_phase + 1) * ctas_per_group,
        )
        barrier_phase += 1
        # PPU fix (2026-08-31): the first barrier's volatile-spin release
        # does not guarantee that other CTAs' relaxed gpu-scope histogram
        # adds are globally visible when this CTA reads the histogram below
        # (PPU-ZW810E: relaxed atomics can still be in flight after the
        # spin; observed per-CTA pivot split -> unmasked gt-store overflow
        # into the next row's output). A second barrier widens the window
        # for in-flight adds to land before the read. Verified: r4 k2048
        # 1000+ launches 0 failures (was 30-37.5%), 10/10 test rounds pass.
        _barrier_with_atomic_add(
            g_state_ptr + 2,
            zeros,
            lane,
            (barrier_phase + 1) * ctas_per_group,
        )
        barrier_phase += 1
        # tl.debug_barrier()

        g_counts = tl.load(current_hist_ptr + lane, mask=lane < RADIX, other=0)
        tl.store(suffix_sum_ptr + lane, g_counts, mask=lane < RADIX)
        tl.debug_barrier()

        for t in tl.static_range(0, 8):
            val = tl.load(suffix_sum_ptr + lane, mask=lane < RADIX)
            other_offs = lane + (1 << t)
            tmp = tl.load(suffix_sum_ptr + other_offs, mask=other_offs < RADIX, other=0)
            val += tmp
            tl.debug_barrier()
            tl.store(suffix_sum_ptr + lane, val, mask=lane < RADIX)
            tl.debug_barrier()

        tl.store(shared_scalars_ptr + 2 + zeros, 0, mask=lane == 0)  # threshold_bin
        tl.store(
            shared_scalars_ptr + 3 + zeros, remaining_k, mask=lane == 0
        )  # next_remaining_k
        tl.debug_barrier()

        count_ge = tl.load(suffix_sum_ptr + lane, mask=lane < RADIX, other=0)
        count_gt = tl.load(suffix_sum_ptr + lane + 1, mask=(lane + 1) < RADIX, other=0)
        threshold_mask = (
            (count_ge >= remaining_k) & (count_gt < remaining_k) & (lane < RADIX)
        )
        tl.store(shared_scalars_ptr + 2 + zeros, lane, mask=threshold_mask)
        tl.store(
            shared_scalars_ptr + 3 + zeros, remaining_k - count_gt, mask=threshold_mask
        )
        tl.debug_barrier()

        threshold_bin = tl.load(shared_scalars_ptr + 2 + zeros, mask=lane == 0, other=0)
        new_prefix = prefix | (threshold_bin << shift_bits)
        tl.store(shared_scalars_ptr + zeros, new_prefix, mask=lane == 0)
        next_remaining_k = tl.load(
            shared_scalars_ptr + 3 + zeros, mask=lane == 0, other=0
        )
        tl.store(shared_scalars_ptr + 1 + zeros, next_remaining_k, mask=lane == 0)
        tl.debug_barrier()
    # end 4 radix rounds

    # -- Count local > pivot elements --
    ordered_pivot = tl.load(shared_scalars_ptr)
    my_gt_count = tl.full((BLOCK_SIZE,), 0, dtype=tl.uint32)
    # TODO: no vec load from smem
    for t in tl.range(0, n_vec_full):
        base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        ordered = tl.load(shared_ordered_ptr + offs)
        gt_mask = ordered > ordered_pivot
        my_gt_count += tl.sum(gt_mask.to(tl.uint32), axis=-1)
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        ordered = tl.load(shared_ordered_ptr + offs)
        gt_mask = ordered > ordered_pivot
        my_gt_count += gt_mask.to(tl.uint32)
    if rem_elems > 0:
        offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
        in_range = lane < rem_elems
        ordered = tl.load(shared_ordered_ptr + offs, mask=in_range, other=0)
        gt_mask = (ordered > ordered_pivot) & in_range
        my_gt_count += gt_mask.to(tl.uint32)
    tl.debug_barrier()
    local_gt_count = tl.sum(my_gt_count)

    # -- Stage 3: Collect top-k indices --
    tl.store(local_histogram_ptr + zeros, 0, mask=lane == 0)
    gt_pos = tl.atomic_add(
        g_state_ptr + 3 + zeros,
        local_gt_count,
        mask=(lane == 0) & (local_gt_count > 0),
        sem="relaxed",
        scope="gpu",
    )
    tl.store(local_histogram_ptr + 1 + zeros, gt_pos, mask=lane == 0)
    tl.debug_barrier()
    gt_pos = tl.load(local_histogram_ptr + 1 + zeros)

    # TODO: no vec load from smem
    for t in tl.range(0, n_vec_full):
        base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        ordered = tl.load(shared_ordered_ptr + offs)
        gt_mask = ordered > ordered_pivot
        local_pos = tl.atomic_add(
            local_histogram_ptr + zeros_2d,
            1,
            mask=gt_mask,
            sem="relaxed",
            scope="cta",
        )
        tl.store(
            row_output + gt_pos[:, None] + local_pos,
            my_chunk_start + offs,
            mask=gt_mask,
        )
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        ordered = tl.load(shared_ordered_ptr + offs)
        gt_mask = ordered > ordered_pivot
        local_pos = tl.atomic_add(
            local_histogram_ptr + zeros,
            1,
            mask=gt_mask,
            sem="relaxed",
            scope="cta",
        )
        tl.store(row_output + gt_pos + local_pos, my_chunk_start + offs, mask=gt_mask)
    if rem_elems > 0:
        offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
        in_range = lane < rem_elems
        ordered = tl.load(shared_ordered_ptr + offs, mask=in_range, other=0)
        gt_mask = (ordered > ordered_pivot) & in_range
        local_pos = tl.atomic_add(
            local_histogram_ptr + zeros,
            1,
            mask=gt_mask,
            sem="relaxed",
            scope="cta",
        )
        tl.store(row_output + gt_pos + local_pos, my_chunk_start + offs, mask=gt_mask)

    _barrier_with_atomic_add(
        g_state_ptr + 2,
        zeros,
        lane,
        (barrier_phase + 1) * ctas_per_group,
    )
    barrier_phase += 1
    # tl.debug_barrier()

    # TODO: no vec load from smem
    for t in tl.range(0, n_vec_full):
        base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        ordered = tl.load(shared_ordered_ptr + offs)
        eq_mask = ordered == ordered_pivot
        eq_pos = tl.atomic_add(
            g_state_ptr + 3 + zeros_2d,
            1,
            mask=eq_mask,
            sem="relaxed",
            scope="gpu",
        )
        tl.store(
            row_output + eq_pos,
            my_chunk_start + offs,
            mask=eq_mask & (eq_pos < tl.full((), TOPK, tl.uint32)),
        )
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        ordered = tl.load(shared_ordered_ptr + offs)
        eq_mask = ordered == ordered_pivot
        eq_pos = tl.atomic_add(
            g_state_ptr + 3 + zeros,
            1,
            mask=eq_mask,
            sem="relaxed",
            scope="gpu",
        )
        tl.store(
            row_output + eq_pos,
            my_chunk_start + offs,
            mask=eq_mask & (eq_pos < tl.full((), TOPK, tl.uint32)),
        )
    if rem_elems > 0:
        offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
        in_range = lane < rem_elems
        ordered = tl.load(shared_ordered_ptr + offs, mask=in_range, other=0)
        eq_mask = (ordered == ordered_pivot) & in_range
        eq_pos = tl.atomic_add(
            g_state_ptr + 3 + zeros,
            1,
            mask=eq_mask,
            sem="relaxed",
            scope="gpu",
        )
        tl.store(
            row_output + eq_pos,
            my_chunk_start + offs,
            mask=eq_mask & (eq_pos < tl.full((), TOPK, tl.uint32)),
        )

    return barrier_phase

    # Medium path: 8K < seq_len <= 32K. Uses 2048-bin FP16-11bit histogram for


# Phase 1 (finer granularity → fewer elements in threshold bin), then 4-pass
# FP32 radix-256 refinement on the buffered threshold-bin elements.
@triton.jit
def _histogram_256_topk(
    row_input,
    row_output,
    seq_len,
    shared_ordered_ptr,
    TOPK: tl.constexpr,
    VEC_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    RADIX: tl.constexpr = 256
    DECODE_BINS: tl.constexpr = 2048
    MAX_BUFFERED_ITEMS: tl.constexpr = 4096
    BUF_TILES: tl.constexpr = (MAX_BUFFERED_ITEMS + BLOCK_SIZE - 1) // BLOCK_SIZE
    CLEAR_ROUNDS: tl.constexpr = DECODE_BINS // BLOCK_SIZE

    hist_ptr = shared_ordered_ptr
    hist0_ptr = shared_ordered_ptr
    hist1_ptr = shared_ordered_ptr + (RADIX + 128)
    buffered_indices = shared_ordered_ptr + DECODE_BINS
    medium_scalars = shared_ordered_ptr + DECODE_BINS + 2 * MAX_BUFFERED_ITEMS

    lane = tl.arange(0, BLOCK_SIZE)
    vec = tl.arange(0, VEC_SIZE)
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    zeros_2d = tl.zeros([BLOCK_SIZE, VEC_SIZE], dtype=tl.int32)

    n_vec_full = seq_len // (BLOCK_SIZE * VEC_SIZE)
    rem_tiles = (seq_len - n_vec_full * BLOCK_SIZE * VEC_SIZE) // BLOCK_SIZE
    rem_elems = seq_len % BLOCK_SIZE

    remaining_k = TOPK

    # -- Phase 1: 2048-bin histogram (FP16 high 11 bits) --
    for r in tl.static_range(0, CLEAR_ROUNDS):
        tl.store(hist_ptr + r * BLOCK_SIZE + lane, 0)
    tl.debug_barrier()
    for t in tl.range(0, n_vec_full):
        base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        x = tl.load(row_input + offs)
        bin_flat = _decode_bin(x).reshape(BLOCK_SIZE * VEC_SIZE)
        tl.atomic_add(hist_ptr + bin_flat, 1, sem="relaxed", scope="cta")
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        x = tl.load(row_input + offs)
        bin = _decode_bin(x)
        tl.atomic_add(hist_ptr + bin, 1, sem="relaxed", scope="cta")
    if rem_elems > 0:
        offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
        in_range = lane < rem_elems
        x = tl.load(row_input + offs, mask=in_range, other=float("-inf"))
        bin = _decode_bin(x)
        tl.atomic_add(hist_ptr + bin, 1, mask=in_range, sem="relaxed", scope="cta")
    tl.debug_barrier()

    # -- Streaming threshold search via tle.cumsum --
    THRESHOLD_ROUNDS: tl.constexpr = DECODE_BINS // BLOCK_SIZE
    threshold_found = tl.full((), False, dtype=tl.int1)
    last_value = tl.zeros((), dtype=tl.int32)
    cutoff = seq_len - TOPK
    for round_idx in tl.static_range(0, THRESHOLD_ROUNDS):
        if not threshold_found:
            round_bins = round_idx * BLOCK_SIZE + lane
            round_counts = tl.load(hist_ptr + round_bins).to(tl.int32)
            ps, round_total = tle.cumsum(round_counts, axis=0, reverse=False)
            ps = ps + last_value
            cum_total = last_value + round_total
            nps = ps + round_counts
            thr_mask = (ps <= cutoff) & (nps > cutoff)
            tl.store(medium_scalars + 1 + zeros, round_bins, mask=thr_mask)
            tl.store(
                medium_scalars + 2 + zeros, (seq_len - nps).to(tl.int32), mask=thr_mask
            )
            tl.store(medium_scalars + 0 + zeros, 0, mask=thr_mask)
            threshold_found = tl.reduce_or(thr_mask, axis=0)
            last_value = cum_total
    tl.debug_barrier()

    threshold_bin = tl.load(medium_scalars + 1)
    count_above = tl.load(medium_scalars + 2).to(tl.int32)
    remaining_k = TOPK - count_above

    # -- Early return: all top-K above threshold --
    if remaining_k <= 0:
        tl.store(medium_scalars + 0 + zeros, 0, mask=lane == 0)
        tl.debug_barrier()
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
            offs = base[:, None] + vec[None, :]
            x = tl.load(row_input + offs)
            bin = _decode_bin(x)
            above = (bin > threshold_bin).reshape(BLOCK_SIZE, VEC_SIZE)
            out_pos = tl.atomic_add(
                medium_scalars + 0 + zeros_2d, 1, mask=above, sem="relaxed", scope="cta"
            )
            tl.store(row_output + out_pos, offs, mask=above)
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
            x = tl.load(row_input + offs)
            above = _decode_bin(x) > threshold_bin
            out_pos = tl.atomic_add(
                medium_scalars + 0 + zeros, 1, mask=above, sem="relaxed", scope="cta"
            )
            tl.store(row_output + out_pos, offs.to(tl.int32), mask=above)
        if rem_elems > 0:
            offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
            in_range = lane < rem_elems
            x = tl.load(row_input + offs, mask=in_range, other=float("-inf"))
            above = in_range & (_decode_bin(x) > threshold_bin)
            out_pos = tl.atomic_add(
                medium_scalars + 0 + zeros, 1, mask=above, sem="relaxed", scope="cta"
            )
            tl.store(row_output + out_pos, offs.to(tl.int32), mask=above)
        tl.debug_barrier()
        return

    # -- Filter: output > threshold, buffer == threshold + build next histogram --
    tl.store(medium_scalars + 0 + zeros, 0, mask=lane == 0)
    tl.store(medium_scalars + 2 + zeros, 0, mask=lane == 0)
    tl.store(hist0_ptr + lane, 0, mask=lane < (RADIX + 1))
    tl.debug_barrier()
    for t in tl.range(0, n_vec_full):
        base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        x = tl.load(row_input + offs)
        bin = _decode_bin(x)
        above = (bin > threshold_bin).reshape(BLOCK_SIZE, VEC_SIZE)
        equal = (bin == threshold_bin).reshape(BLOCK_SIZE, VEC_SIZE)
        out_pos = tl.atomic_add(
            medium_scalars + 0 + zeros_2d, 1, mask=above, sem="relaxed", scope="cta"
        )
        tl.store(row_output + out_pos, offs, mask=above)
        buf_pos = tl.atomic_add(
            medium_scalars + 2 + zeros_2d, 1, mask=equal, sem="relaxed", scope="cta"
        )
        in_buf = equal & (buf_pos < MAX_BUFFERED_ITEMS)
        tl.store(buffered_indices + buf_pos, offs, mask=in_buf)
        fp32_bits = _convert_to_uint32_v2(x)
        next_bin_flat = ((fp32_bits >> 24) & 0xFF).reshape(BLOCK_SIZE * VEC_SIZE)
        tl.atomic_add(
            hist0_ptr + next_bin_flat,
            1,
            mask=in_buf.reshape(BLOCK_SIZE * VEC_SIZE),
            sem="relaxed",
            scope="cta",
        )
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        x = tl.load(row_input + offs)
        bin = _decode_bin(x)
        above = bin > threshold_bin
        equal = bin == threshold_bin
        out_pos = tl.atomic_add(
            medium_scalars + 0 + zeros, 1, mask=above, sem="relaxed", scope="cta"
        )
        tl.store(row_output + out_pos, offs.to(tl.int32), mask=above)
        buf_pos = tl.atomic_add(
            medium_scalars + 2 + zeros, 1, mask=equal, sem="relaxed", scope="cta"
        )
        in_buf = equal & (buf_pos < MAX_BUFFERED_ITEMS)
        tl.store(buffered_indices + buf_pos, offs.to(tl.int32), mask=in_buf)
        fp32_bits = _convert_to_uint32_v2(x)
        next_bin = (fp32_bits >> 24) & 0xFF
        tl.atomic_add(hist0_ptr + next_bin, 1, mask=in_buf, sem="relaxed", scope="cta")
    if rem_elems > 0:
        offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
        in_range = lane < rem_elems
        x = tl.load(row_input + offs, mask=in_range, other=float("-inf"))
        bin = _decode_bin(x)
        above = in_range & (bin > threshold_bin)
        equal = in_range & (bin == threshold_bin)
        out_pos = tl.atomic_add(
            medium_scalars + 0 + zeros, 1, mask=above, sem="relaxed", scope="cta"
        )
        tl.store(row_output + out_pos, offs.to(tl.int32), mask=above)
        buf_pos = tl.atomic_add(
            medium_scalars + 2 + zeros, 1, mask=equal, sem="relaxed", scope="cta"
        )
        in_buf = equal & (buf_pos < MAX_BUFFERED_ITEMS)
        tl.store(buffered_indices + buf_pos, offs.to(tl.int32), mask=in_buf)
        fp32_bits = _convert_to_uint32_v2(x)
        next_bin = (fp32_bits >> 24) & 0xFF
        tl.atomic_add(hist0_ptr + next_bin, 1, mask=in_buf, sem="relaxed", scope="cta")
    tl.debug_barrier()

    # -- Short circuit: if all buffered elements fit, output directly --
    raw_buf0 = tl.load(medium_scalars + 2)
    num_buffered = tl.minimum(raw_buf0, MAX_BUFFERED_ITEMS)
    if num_buffered <= remaining_k and remaining_k > 0:
        out_base = tl.load(medium_scalars + 0)
        for b in tl.range(0, BUF_TILES):
            offs_b = b * BLOCK_SIZE + lane
            valid = offs_b < num_buffered
            idx = tl.load(buffered_indices + offs_b, mask=valid, other=0)
            tl.store(row_output + out_base + offs_b, idx, mask=valid)
        tl.debug_barrier()
        return

    # -- 4-pass radix refinement --
    for pass_idx in tl.static_range(0, 4):
        if remaining_k > 0:
            src_buffer = pass_idx % 2
            dst_buffer = src_buffer ^ 1
            bit_offset: tl.constexpr = 24 - pass_idx * 8
            raw_buffered = tl.load(medium_scalars + 2 + src_buffer)
            num_buffered = tl.minimum(raw_buffered, MAX_BUFFERED_ITEMS)

            for st in tl.static_range(0, 8):
                stride = 1 << st
                sb = hist0_ptr if (st & 1) == 0 else hist1_ptr
                db = hist1_ptr if (st & 1) == 0 else hist0_ptr
                val = tl.load(sb + lane, mask=lane < RADIX, other=0)
                tmp = tl.load(sb + lane + stride, mask=(lane + stride) < RADIX, other=0)
                tl.store(db + lane, val + tmp, mask=lane < RADIX)
                tl.debug_barrier()

            count_ge = tl.load(hist0_ptr + lane, mask=lane < RADIX, other=0).to(
                tl.int32
            )
            count_gt = tl.load(
                hist0_ptr + lane + 1, mask=(lane + 1) < RADIX, other=0
            ).to(tl.int32)
            thr_mask = (
                (count_ge > remaining_k) & (count_gt <= remaining_k) & (lane < RADIX)
            )
            tl.store(medium_scalars + 1 + zeros, lane, mask=thr_mask)
            tl.store(medium_scalars + 2 + dst_buffer + zeros, 0, mask=thr_mask)
            tl.store(medium_scalars + 4 + zeros, remaining_k - count_gt, mask=thr_mask)
            tl.debug_barrier()

            threshold_bin = tl.load(medium_scalars + 1)
            remaining_k = remaining_k - tl.load(
                hist0_ptr + threshold_bin + 1, mask=(threshold_bin + 1) < RADIX, other=0
            ).to(tl.int32)

            if remaining_k == 0:
                for b in tl.range(0, BUF_TILES):
                    offs_b = b * BLOCK_SIZE + lane
                    valid_b = offs_b < num_buffered
                    buf_idx = tl.load(
                        buffered_indices + src_buffer * MAX_BUFFERED_ITEMS + offs_b,
                        mask=valid_b,
                        other=0,
                    )
                    logit_val = tl.load(
                        row_input + buf_idx, mask=valid_b, other=float("-inf")
                    )
                    bin = (_convert_to_uint32_v2(logit_val) >> bit_offset) & 0xFF
                    above = valid_b & (bin > threshold_bin)
                    out_pos = tl.atomic_add(
                        medium_scalars + 0 + zeros,
                        1,
                        mask=above,
                        sem="relaxed",
                        scope="cta",
                    )
                    tl.store(row_output + out_pos, buf_idx, mask=above)
                tl.debug_barrier()
                remaining_k = tl.full((), -1, dtype=tl.int32)

            if remaining_k > 0:
                tl.store(hist0_ptr + lane, 0, mask=lane < (RADIX + 1))
                tl.debug_barrier()
                curent_buf = buffered_indices + src_buffer * MAX_BUFFERED_ITEMS
                next_buf = buffered_indices + dst_buffer * MAX_BUFFERED_ITEMS
                for b in tl.range(0, BUF_TILES):
                    offs_b = b * BLOCK_SIZE + lane
                    valid_b = offs_b < num_buffered
                    buf_idx = tl.load(curent_buf + offs_b, mask=valid_b, other=0)
                    logit_val = tl.load(
                        row_input + buf_idx, mask=valid_b, other=float("-inf")
                    )
                    fp32_bits = _convert_to_uint32_v2(logit_val)
                    bin = (fp32_bits >> bit_offset) & 0xFF
                    above = valid_b & (bin > threshold_bin)
                    equal = valid_b & (bin == threshold_bin)
                    out_pos = tl.atomic_add(
                        medium_scalars + 0 + zeros,
                        1,
                        mask=above,
                        sem="relaxed",
                        scope="cta",
                    )
                    tl.store(row_output + out_pos, buf_idx, mask=above)
                    if pass_idx == 3:
                        slot = tl.atomic_add(
                            medium_scalars + 4 + zeros,
                            -1,
                            mask=equal,
                            sem="relaxed",
                            scope="cta",
                        ).to(tl.int32)
                        take = equal & (slot > 0)
                        tl.store(row_output + (TOPK - slot), buf_idx, mask=take)
                    else:
                        buffer_pos = tl.atomic_add(
                            medium_scalars + 2 + dst_buffer + zeros,
                            1,
                            mask=equal,
                            sem="relaxed",
                            scope="cta",
                        )
                        in_buf = equal & (buffer_pos < MAX_BUFFERED_ITEMS)
                        tl.store(next_buf + buffer_pos, buf_idx, mask=in_buf)
                        next_bin = (fp32_bits >> (bit_offset - 8)) & 0xFF
                        tl.atomic_add(
                            hist0_ptr + next_bin,
                            1,
                            mask=in_buf,
                            sem="relaxed",
                            scope="cta",
                        )
                tl.debug_barrier()


# histogram_2048_topk — production xiao implementation


@triton.jit
def _histogram_2048_topk(
    row_input,
    row_output,
    seq_len,
    shared_ordered_ptr,
    TOPK: tl.constexpr,
    VEC_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    DECODE_BINS_C: tl.constexpr = 2048
    RADIX_C: tl.constexpr = 256
    RHIST_C: tl.constexpr = RADIX_C + 128  # 384
    BOFF_C: tl.constexpr = 2 * RHIST_C  # 768
    DECODE_SBASE_C: tl.constexpr = 8184
    DBUF_C: tl.constexpr = (DECODE_SBASE_C - BOFF_C) // 2  # 3708
    NUM_BUF_TILES: tl.constexpr = (DBUF_C + BLOCK_SIZE - 1) // BLOCK_SIZE  # 4

    hist_ptr = shared_ordered_ptr
    buf0_ptr = shared_ordered_ptr + BOFF_C
    buf1_ptr = buf0_ptr + DBUF_C
    scalars_ptr = shared_ordered_ptr + DECODE_SBASE_C  # 8 scalars at [8184, 8192)
    # Bins stored at [8192, 8192+seq_len) for Phase 2 replay — no overlap with
    # histogram/buffers/scalars, avoids re-loading logits in Phase 2.
    BINS_OFF: tl.constexpr = 8192
    bins_store_ptr = shared_ordered_ptr + BINS_OFF

    lane = tl.arange(0, BLOCK_SIZE)
    vec = tl.arange(0, VEC_SIZE)
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    zeros_2d = tl.zeros([BLOCK_SIZE, VEC_SIZE], dtype=tl.int32)
    bins_2048 = tl.arange(0, DECODE_BINS_C)

    n_vec_full = seq_len // (BLOCK_SIZE * VEC_SIZE)
    rem_tiles = (seq_len - n_vec_full * BLOCK_SIZE * VEC_SIZE) // BLOCK_SIZE
    rem_elems = seq_len % BLOCK_SIZE

    # scalar slot enum: sTHR=0, sOUT=1, sREF=2, sFIN=3, sBUF0=4, sBUF1=5
    tl.store(scalars_ptr + 0 + zeros, 0, mask=lane == 0)  # sTHR
    tl.store(scalars_ptr + 1 + zeros, 0, mask=lane == 0)  # sOUT
    tl.store(scalars_ptr + 2 + zeros, 0, mask=lane == 0)  # sREF
    tl.store(scalars_ptr + 3 + zeros, 0, mask=lane == 0)  # sFIN
    tl.store(scalars_ptr + 4 + zeros, 0, mask=lane == 0)  # sBUF0
    tl.store(scalars_ptr + 5 + zeros, 0, mask=lane == 0)  # sBUF1

    # -- Phase 1: build 2048-bin histogram + store bins for Phase 2 replay --
    tl.store(hist_ptr + bins_2048, 0)
    tl.debug_barrier()
    # Vectorized tiles: 4 elements per thread per load (vLLM float4 pattern)
    for t in tl.range(0, n_vec_full):
        base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        x = tl.load(row_input + offs)
        bin = _decode_bin(x)
        bin_flat = bin.reshape(BLOCK_SIZE * VEC_SIZE)
        tl.atomic_add(hist_ptr + bin_flat, 1, sem="relaxed", scope="cta")
        tl.store(bins_store_ptr + offs.reshape(BLOCK_SIZE * VEC_SIZE), bin_flat)
    # Scalar tiles: tail elements that don't fill a full vec tile
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        x = tl.load(row_input + offs)
        bin = _decode_bin(x)
        tl.atomic_add(hist_ptr + bin, 1, sem="relaxed", scope="cta")
        tl.store(bins_store_ptr + offs, bin)
    if rem_elems > 0:
        offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
        in_range = lane < rem_elems
        x = tl.load(row_input + offs, mask=in_range, other=float("-inf"))
        bin = _decode_bin(x)
        tl.atomic_add(hist_ptr + bin, 1, mask=in_range, sem="relaxed", scope="cta")
        tl.store(bins_store_ptr + offs, bin, mask=in_range)
    tl.debug_barrier()

    # -- Streaming suffix sum via tle.cumsum on [BLOCK_SIZE] --
    THRESHOLD_ROUNDS: tl.constexpr = DECODE_BINS_C // BLOCK_SIZE
    threshold_found = tl.full((), False, dtype=tl.int1)
    last_value = tl.zeros((), dtype=tl.int32)
    cutoff = seq_len - TOPK
    for round_idx in tl.static_range(0, THRESHOLD_ROUNDS):
        if not threshold_found:
            round_bins = round_idx * BLOCK_SIZE + lane
            round_counts = tl.load(hist_ptr + round_bins).to(tl.int32)
            ps, round_total = tle.cumsum(round_counts, axis=0, reverse=False)
            ps = ps + last_value
            cum_total = last_value + round_total
            nps = ps + round_counts
            thr_mask = (ps <= cutoff) & (nps > cutoff)
            tl.store(scalars_ptr + 0 + zeros, round_bins, mask=thr_mask)
            tl.store(
                scalars_ptr + 2 + zeros, (seq_len - nps).to(tl.int32), mask=thr_mask
            )
            threshold_found = tl.reduce_or(thr_mask, axis=0)
            last_value = cum_total
    tl.debug_barrier()
    threshold_bin = tl.load(scalars_ptr + 0)
    count_above = tl.load(scalars_ptr + 2).to(tl.int32)
    remaining_k = TOPK - count_above

    # -- Phase 2: replay bins from smem, output above/buffer equal --
    # Vectorized tiles (same pattern as Phase 1)
    for t in tl.range(0, n_vec_full):
        base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        offs_flat = offs.reshape(BLOCK_SIZE * VEC_SIZE)
        bin_flat = tl.load(bins_store_ptr + offs_flat)
        above = (bin_flat > threshold_bin).reshape(BLOCK_SIZE, VEC_SIZE)
        equal = (bin_flat == threshold_bin).reshape(BLOCK_SIZE, VEC_SIZE)
        out_pos = tl.atomic_add(
            scalars_ptr + 1 + zeros_2d, 1, mask=above, sem="relaxed", scope="cta"
        )
        tl.store(row_output + out_pos, offs, mask=above)
        buf_pos = tl.atomic_add(
            scalars_ptr + 4 + zeros_2d, 1, mask=equal, sem="relaxed", scope="cta"
        )
        in_buf = equal & (buf_pos < DBUF_C)
        tl.store(buf0_ptr + buf_pos, offs, mask=in_buf)
    # Scalar tiles
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        bin = tl.load(bins_store_ptr + offs)
        above = bin > threshold_bin
        equal = bin == threshold_bin
        out_pos = tl.atomic_add(
            scalars_ptr + 1 + zeros, 1, mask=above, sem="relaxed", scope="cta"
        )
        tl.store(row_output + out_pos, offs, mask=above)
        buf_pos = tl.atomic_add(
            scalars_ptr + 4 + zeros, 1, mask=equal, sem="relaxed", scope="cta"
        )
        in_buf = equal & (buf_pos < DBUF_C)
        tl.store(buf0_ptr + buf_pos, offs, mask=in_buf)
    if rem_elems > 0:
        offs = (n_vec_full * VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
        in_range = lane < rem_elems
        bin = tl.load(bins_store_ptr + offs, mask=in_range, other=0)
        above = (bin > threshold_bin) & in_range
        equal = (bin == threshold_bin) & in_range
        out_pos = tl.atomic_add(
            scalars_ptr + 1 + zeros, 1, mask=above, sem="relaxed", scope="cta"
        )
        tl.store(row_output + out_pos, offs, mask=above)
        buf_pos = tl.atomic_add(
            scalars_ptr + 4 + zeros, 1, mask=equal, sem="relaxed", scope="cta"
        )
        in_buf = equal & (buf_pos < DBUF_C)
        tl.store(buf0_ptr + buf_pos, offs, mask=in_buf)
    tl.debug_barrier()

    # -- If buffered <= remaining_k: output all buffered, return --
    raw_buf0 = tl.load(scalars_ptr + 4)
    num_buffered = tl.minimum(raw_buf0, DBUF_C)
    if num_buffered <= remaining_k:
        out_base = tl.load(scalars_ptr + 1)  # sOUT
        for st in tl.static_range(0, NUM_BUF_TILES):
            offs = st * BLOCK_SIZE + lane
            valid = offs < num_buffered
            idx = tl.load(buf0_ptr + offs, mask=valid, other=0)
            tl.store(row_output + out_base + offs, idx, mask=valid)
        tl.debug_barrier()
        return

    # -- Phase 3: deferred 4-pass radix refinement on buffered elements --
    refine0_ptr = hist_ptr  # refine[0] at [0, RHIST_C)
    # Build initial refine histogram from FP32 MSB of buffered elements
    tl.store(refine0_ptr + lane, 0, mask=lane < RHIST_C)
    tl.debug_barrier()
    for st in tl.static_range(0, NUM_BUF_TILES):
        offs = st * BLOCK_SIZE + lane
        valid = offs < num_buffered
        idx = tl.load(buf0_ptr + offs, mask=valid, other=0)
        logit_val = tl.load(row_input + idx, mask=valid, other=float("-inf"))
        fp32_bits = _convert_to_uint32_v2(logit_val)
        next_bin = (fp32_bits >> 24) & 0xFF
        tl.atomic_add(refine0_ptr + next_bin, 1, mask=valid, sem="relaxed", scope="cta")
    tl.debug_barrier()

    for pass_idx in tl.static_range(0, 4):
        if remaining_k > 0:
            src_buf_ptr = buf0_ptr if (pass_idx % 2) == 0 else buf1_ptr
            dst_buf_ptr = buf1_ptr if (pass_idx % 2) == 0 else buf0_ptr
            buf_count_src_idx: tl.constexpr = 4 + (pass_idx % 2)
            buf_count_dst_idx: tl.constexpr = 4 + ((pass_idx % 2) ^ 1)
            bit_offset: tl.constexpr = 24 - pass_idx * 8

            # Suffix sum on refine histogram (8-step in-place)
            for st in tl.static_range(0, 8):
                val = tl.load(refine0_ptr + lane, mask=lane < RADIX_C, other=0)
                other_offs = lane + (1 << st)
                tmp = tl.load(
                    refine0_ptr + other_offs, mask=other_offs < RADIX_C, other=0
                )
                val = val + tmp
                tl.debug_barrier()
                tl.store(refine0_ptr + lane, val, mask=lane < RADIX_C)
                tl.debug_barrier()

            # Find threshold
            count_ge = tl.load(refine0_ptr + lane, mask=lane < RADIX_C, other=0).to(
                tl.int32
            )
            count_gt = tl.load(
                refine0_ptr + lane + 1, mask=(lane + 1) < RADIX_C, other=0
            ).to(tl.int32)
            threshold_mask = (
                (count_ge > remaining_k) & (count_gt <= remaining_k) & (lane < RADIX_C)
            )
            tl.store(scalars_ptr + 2 + zeros, 0, mask=lane == 0)  # sREF (threshold)
            tl.store(scalars_ptr + buf_count_dst_idx + zeros, 0, mask=lane == 0)
            tl.debug_barrier()
            tl.store(scalars_ptr + 2 + zeros, lane, mask=threshold_mask)
            tl.store(
                scalars_ptr + 3 + zeros, remaining_k - count_gt, mask=threshold_mask
            )  # sFIN
            tl.debug_barrier()

            ref_thr = tl.load(scalars_ptr + 2)
            count_gt_val = tl.load(
                refine0_ptr + ref_thr + 1, mask=(ref_thr + 1) < RADIX_C, other=0
            ).to(tl.int32)
            remaining_k = remaining_k - count_gt_val
            raw_buffered = tl.load(scalars_ptr + buf_count_src_idx)
            num_buf = tl.minimum(raw_buffered, DBUF_C)

            if remaining_k == 0:
                for st in tl.static_range(0, NUM_BUF_TILES):
                    offs = st * BLOCK_SIZE + lane
                    valid = offs < num_buf
                    idx = tl.load(src_buf_ptr + offs, mask=valid, other=0)
                    logit_val = tl.load(
                        row_input + idx, mask=valid, other=float("-inf")
                    )
                    fp32_bits = _convert_to_uint32_v2(logit_val)
                    bin = (fp32_bits >> bit_offset) & 0xFF
                    above = valid & (bin > ref_thr)
                    out_pos = tl.atomic_add(
                        scalars_ptr + 1 + zeros,
                        1,
                        mask=above,
                        sem="relaxed",
                        scope="cta",
                    )
                    tl.store(row_output + out_pos, idx, mask=above)
                tl.debug_barrier()
                remaining_k = tl.full((), -1, dtype=tl.int32)
            if remaining_k > 0:
                tl.store(refine0_ptr + lane, 0, mask=lane < RHIST_C)
                tl.debug_barrier()
                for st in tl.static_range(0, NUM_BUF_TILES):
                    offs = st * BLOCK_SIZE + lane
                    valid = offs < num_buf
                    idx = tl.load(src_buf_ptr + offs, mask=valid, other=0)
                    logit_val = tl.load(
                        row_input + idx, mask=valid, other=float("-inf")
                    )
                    fp32_bits = _convert_to_uint32_v2(logit_val)
                    bin = (fp32_bits >> bit_offset) & 0xFF
                    above = valid & (bin > ref_thr)
                    equal = valid & (bin == ref_thr)
                    out_pos = tl.atomic_add(
                        scalars_ptr + 1 + zeros,
                        1,
                        mask=above,
                        sem="relaxed",
                        scope="cta",
                    )
                    tl.store(row_output + out_pos, idx, mask=above)
                    if pass_idx == 3:
                        slot = tl.atomic_add(
                            scalars_ptr + 3 + zeros,
                            -1,
                            mask=equal,
                            sem="relaxed",
                            scope="cta",
                        ).to(tl.int32)
                        take = equal & (slot > 0)
                        tl.store(row_output + (TOPK - slot), idx, mask=take)
                    else:
                        buf_pos = tl.atomic_add(
                            scalars_ptr + buf_count_dst_idx + zeros,
                            1,
                            mask=equal,
                            sem="relaxed",
                            scope="cta",
                        )
                        in_buf = equal & (buf_pos < DBUF_C)
                        tl.store(dst_buf_ptr + buf_pos, idx, mask=in_buf)
                        next_bin = (fp32_bits >> (bit_offset - 8)) & 0xFF
                        tl.atomic_add(
                            refine0_ptr + next_bin,
                            1,
                            mask=in_buf,
                            sem="relaxed",
                            scope="cta",
                        )
                tl.debug_barrier()


@triton.jit
def persistent_topk_kernel(
    logits_ptr,
    output_ptr,
    lengths_ptr,
    num_rows,
    stride,
    TOPK: tl.constexpr,
    max_seq_len,
    CHUNK_SIZE: tl.constexpr,
    ctas_per_group,
    num_groups,
    g_histogram_ptr,
    g_state_ptr,
    VEC_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    RADIX_THRESHOLD: tl.constexpr = 32768
    RADIX: tl.constexpr = 256
    HIST2048_THRESHOLD: tl.constexpr = 8192

    pid = tl.program_id(0)
    group_id = pid // ctas_per_group
    cta_in_group = pid % ctas_per_group
    if pid >= num_groups * ctas_per_group:
        return  # TODO: remove
    if cta_in_group != 0 and max_seq_len <= RADIX_THRESHOLD:
        return
    local_histogram = tle.gpu.alloc(
        [RADIX],
        dtype=tl.uint32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    suffix_sum = tle.gpu.alloc(
        [RADIX],
        dtype=tl.uint32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    # TODO:why add 5 in FIXED_SMEM_LARGE
    shared_scalars = tle.gpu.alloc(
        [4],
        dtype=tl.uint32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    # shared_ordered is also reused (via offset pointers) by the medium and
    # decode paths, mirroring vLLM's single extern __shared__ buffer. Size it
    # to fit the larger of the large-path chunk and the medium/decode layout.
    # 16384 = next_power_of_2(SMEM_MEDIUM // 4 = 8992); alloc requires pow2.
    SMEM_MEDIUM_QUAD_C: tl.constexpr = 16384
    ordered_size: tl.constexpr = max(CHUNK_SIZE, SMEM_MEDIUM_QUAD_C)
    shared_ordered = tle.gpu.alloc(
        [ordered_size],
        dtype=tl.uint32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    local_histogram_ptr = tle.gpu.local_ptr(local_histogram, (0,))
    suffix_sum_ptr = tle.gpu.local_ptr(suffix_sum, (0,))
    shared_scalars_ptr = tle.gpu.local_ptr(shared_scalars, (0,))
    shared_ordered_ptr = tle.gpu.local_ptr(shared_ordered, (0,))

    g_histogram_base = g_histogram_ptr
    g_state_base = g_state_ptr
    barrier_phase = tl.zeros((), dtype=tl.uint32)
    total_iters = tl.cdiv(num_rows, num_groups)
    for i in tl.range(total_iters):
        row_idx = group_id + i * num_groups
        if row_idx < num_rows:
            seq_len = tl.load(lengths_ptr + row_idx)
            row_output = output_ptr + row_idx * TOPK
            row_in = tl.multiple_of(logits_ptr + row_idx * stride, VEC_SIZE * 4)
            # PPU: each row gets its own 4-buffer histogram group and its own
            # barrier/output state (zeroed once by the host per launch).
            g_histogram_ptr = g_histogram_base + row_idx * 4 * RADIX
            g_state_ptr = g_state_base + row_idx * 4
            barrier_phase = tl.zeros((), dtype=tl.uint32)
            if seq_len <= RADIX_THRESHOLD:
                if cta_in_group == 0:
                    if seq_len <= TOPK:
                        num_tiles: tl.constexpr = (TOPK + BLOCK_SIZE - 1) // BLOCK_SIZE
                        lane = tl.arange(0, BLOCK_SIZE)
                        for tile_idx in tl.static_range(0, num_tiles):
                            pos = tile_idx * BLOCK_SIZE + lane
                            take_row = pos < seq_len
                            tl.store(
                                row_output + pos,
                                pos.to(tl.int32),
                                mask=take_row,
                            )
                            take_pad = (pos >= seq_len) & (pos < TOPK)
                            tl.store(row_output + pos, -1, mask=take_pad)
                    elif seq_len <= HIST2048_THRESHOLD:
                        _histogram_2048_topk(
                            row_in,
                            row_output,
                            seq_len,
                            shared_ordered_ptr,
                            TOPK,
                            VEC_SIZE,
                            BLOCK_SIZE,
                        )
                    else:
                        _histogram_256_topk(
                            row_in,
                            row_output,
                            seq_len,
                            shared_ordered_ptr,
                            TOPK,
                            VEC_SIZE,
                            BLOCK_SIZE,
                        )
            else:
                my_chunk_start = cta_in_group * CHUNK_SIZE
                barrier_phase = _radix_topk(
                    row_in,
                    row_output,
                    seq_len,
                    my_chunk_start,
                    CHUNK_SIZE,
                    local_histogram_ptr,
                    suffix_sum_ptr,
                    shared_scalars_ptr,
                    shared_ordered_ptr,
                    g_histogram_ptr,
                    g_state_ptr,
                    cta_in_group,
                    ctas_per_group,
                    barrier_phase,
                    i,
                    TOPK,
                    VEC_SIZE,
                    BLOCK_SIZE,
                )
    return


@triton.jit
def _row_scale(src, n):
    # Pair the samples to estimate the central range. An isolated
    # extreme cannot expand this range. Sample across the row
    # so that monotone inputs are represented as well.
    lane = tl.arange(0, 64)
    a = tl.load(src + ((4 * lane + 1) * n // 256))
    b = tl.load(src + ((4 * lane + 3) * n // 256))
    lower = tl.maximum(a, b)
    upper = tl.minimum(a, b)
    lo = tl.min(tl.where(lower == -float("inf"), float("inf"), lower), 0)
    hi = tl.max(tl.where(upper == float("inf"), -float("inf"), upper), 0)
    span = hi - lo
    valid = (span > 0.0) & (span < float("inf"))
    center = tl.where(valid, 0.5 * lo + 0.5 * hi, 0.0)
    # For nonnegative activations with a mass at zero, put zero on
    # the lower side of a bucket boundary.
    center = tl.where(lo == 0.0, 0.0, center)
    # Map roughly four units of the transformed axis to the sampled span.
    # Saturation only merges buckets; the original keys resolve ties.
    scale = tl.where(valid, 4.25 / tl.maximum(span, 1.0e-35), 1.0)
    return center, scale


@triton.jit
def _row_bin(x, center, scale, BITS: tl.constexpr):
    # Monotone, piecewise linear buckets around the sampled center.
    # One sign bit and two exponent bits leave BITS - 3 bits per octave.
    half: tl.constexpr = 1 << (BITS - 1)
    y = 1.0 + tl.abs(x - center) * scale
    mag = (y.to(tl.uint32, bitcast=True) >> (26 - BITS)).to(tl.int32)
    mag = tl.minimum(mag - (127 << (BITS - 3)), half - 1)
    return tl.where(x <= center, half - 1 - mag, half + mag)


@triton.jit
def _row_large_bin(
    src,
    dst,
    n,
    center,
    scale,
    cutoff,
    start,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BITS: tl.constexpr,
):
    # Speculatively emit equal scores. If their full keys differ, redo
    # selection exactly. Winners and provisional ties occupy disjoint slots.
    front = 0
    tied = start
    low = tl.full([TILE], 0xFFFFFFFF, tl.uint32)
    high = tl.full([TILE], 0, tl.uint32)
    for base in range(0, n, TILE):
        i = base + tl.arange(0, TILE)
        x = tl.load(src + i, i < n, 0.0)
        b = _row_bin(x, center, scale, BITS)
        gt = (i < n) & (b > cutoff)
        tie = (i < n) & (b == cutoff)
        key = _convert_to_uint32_v2(x)
        low = tl.where(tie, tl.minimum(low, key), low)
        high = tl.where(tie, tl.maximum(high, key), high)
        flags = gt.to(tl.int32) + (tie.to(tl.int32) << 16)
        scan = tl.cumsum(flags, 0)
        pos = front + (scan & 65535) - 1
        slot = tied + (scan >> 16) - 1
        tl.store(dst + pos, i, gt)
        tl.store(dst + slot, i, tie & (slot < K))
        inc = tl.sum(flags, 0)
        front += inc & 65535
        tied += inc >> 16
    return tl.min(low, 0), tl.max(high, 0)


@triton.jit
def _row_cutoff(h, meta, total, remaining, BINS: tl.constexpr):
    bins = tl.arange(0, BINS)
    count = tl.load(h + bins)
    above = total - tl.cumsum(count, 0)
    match = (above < remaining) & (above + count >= remaining)
    z = tl.full([BINS], 0, tl.int32)
    tl.store(meta + z, bins, match)
    tl.store(meta + 1 + z, above, match)
    tl.store(meta + 2 + z, count, match)
    tl.debug_barrier()
    return tl.load(meta), tl.load(meta + 1), tl.load(meta + 2)


@triton.jit
def _row_radix_select(
    src, dst, n, h, meta, low, high, total, start, K: tl.constexpr, TILE: tl.constexpr
):
    # Only keys in the cutoff interval can still affect the result.
    # Skip common leading bytes and keep track of the surviving interval.
    diff = low ^ high
    first = (
        (diff < 256).to(tl.int32)
        + (diff < 65536).to(tl.int32)
        + (diff < 16777216).to(tl.int32)
    )
    remaining = K - start
    digit = tl.arange(0, 256)
    for step in range(first, 4):
        shift = 24 - 8 * step
        tl.store(h + digit, 0)
        tl.debug_barrier()
        for base in range(0, n, TILE):
            i = base + tl.arange(0, TILE)
            key = _convert_to_uint32_v2(tl.load(src + i, i < n, 0.0))
            b = ((key >> shift) & 255).to(tl.int32)
            active = (key >= low) & (key <= high) & (i < n)
            tl.atomic_add(h + b, 1, mask=active, sem="relaxed", scope="cta")
        tl.debug_barrier()
        selected, skipped, total = _row_cutoff(h, meta, total, remaining, 256)
        tail = (tl.full((), 1, tl.uint32) << shift) - 1
        mask = (tl.full((), 255, tl.uint32) << shift) | tail
        prefix = (low & ~mask) | (selected.to(tl.uint32) << shift)
        low = tl.maximum(low, prefix)
        high = tl.minimum(high, prefix | tail)
        remaining -= skipped
        tl.debug_barrier()
    front = 0
    tied = K - remaining
    for base in range(0, n, TILE):
        i = base + tl.arange(0, TILE)
        key = _convert_to_uint32_v2(tl.load(src + i, i < n, 0.0))
        gt = ((key > low) & (i < n)).to(tl.int32)
        eq = ((key == low) & (i < n)).to(tl.int32)
        pos = front + tl.cumsum(gt, 0) - 1
        tie_pos = tied + tl.cumsum(eq, 0) - 1
        tl.store(dst + pos, i, gt != 0)
        tl.store(dst + tie_pos, i, (eq != 0) & (tie_pos < K))
        front += tl.sum(gt, 0)
        tied += tl.sum(eq, 0)


# sample center + coarse pass + tail pass (or overflow handle)
@triton.jit
def _row_topk_kernel(
    logits,
    lengths,
    output,
    stride,
    out_stride,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BITS: tl.constexpr,
):
    row = tl.program_id(0)
    n = tl.load(lengths + row)
    src = logits + row.to(tl.int64) * stride
    dst = output + row.to(tl.int64) * out_stride
    if n <= K:
        i = tl.arange(0, K)
        tl.store(dst + i, tl.where(i < n, i, -1))
        return

    center, scale = _row_scale(src, n)
    BINS: tl.constexpr = 1 << BITS
    CAP: tl.constexpr = 32
    hist = tle.gpu.alloc(
        [BINS],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    # Scratch holds three cutoff scalars, then 32 indices and 32 FP32 keys
    # at offsets 32 and 64, respectively.
    scratch = tle.gpu.alloc(
        [128],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    h = tle.gpu.local_ptr(hist, (0,))
    meta = tle.gpu.local_ptr(scratch, (0,))
    bins = tl.arange(0, BINS)
    tl.store(h + bins, 0)
    tl.debug_barrier()
    for base in range(0, n, TILE):
        i = base + tl.arange(0, TILE)
        x = tl.load(src + i, i < n, 0.0)
        b = _row_bin(x, center, scale, BITS)
        tl.atomic_add(h + b, 1, mask=i < n, sem="relaxed", scope="cta")
    tl.debug_barrier()

    cutoff, start, size = _row_cutoff(h, meta, n, K, BINS)

    if size > CAP:
        low, high = _row_large_bin(
            src, dst, n, center, scale, cutoff, start, K, TILE, BITS
        )
        if low != high:
            tl.debug_barrier()
            _row_radix_select(src, dst, n, h, meta, low, high, size, start, K, TILE)
        return

    # Pack both counts into one scan. At most K winners and CAP candidates
    # are counted across the entire row, so neither field can overflow.
    front = 0
    tied = 0
    for base in range(0, n, TILE):
        i = base + tl.arange(0, TILE)
        x = tl.load(src + i, i < n, 0.0)
        b = _row_bin(x, center, scale, BITS)
        gt = (i < n) & (b > cutoff)
        tie = (i < n) & (b == cutoff)
        flags = gt.to(tl.int32) + (tie.to(tl.int32) << 16)
        scan = tl.cumsum(flags, 0)
        pos = front + (scan & 65535) - 1
        slot = tied + (scan >> 16) - 1
        tl.store(dst + pos, i, gt)
        tl.store(meta + 32 + slot, i, tie)
        tl.store(meta + 64 + slot, x.to(tl.int32, bitcast=True), tie)
        inc = tl.sum(flags, 0)
        front += inc & 65535
        tied += inc >> 16
    tl.debug_barrier()

    t = tl.arange(0, CAP)
    ids = tl.load(meta + 32 + t, t < size, 0)
    scores = tl.load(meta + 64 + t, t < size, 0).to(tl.float32, bitcast=True)
    keys = _convert_to_uint32_v2(scores)
    better = (keys[:, None] > keys[None, :]) | (
        (keys[:, None] == keys[None, :]) & (ids[:, None] < ids[None, :])
    )
    rank = tl.sum((better & (t[:, None] < size)).to(tl.int32), 0)
    tl.store(dst + start + rank, ids, (t < size) & (start + rank < K))


def persistent_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    k: int = 512,
    max_seq_len: int | None = None,
) -> None:
    """vLLM-compatible persistent topk decode.

    Args:
        logits:  [num_rows, stride] float32.
        lengths: [num_rows] int32, or [B, next_n] int32 for MTP.
        output:  [num_rows, k] int32 — pre-allocated output buffer.
        workspace: uint8 buffer (required). Used for internal
                   scratch if provided. Enables CUDAGraph compatibility
                   by avoiding internal torch.zeros allocation.
        k:       number of top elements to select. Must be 512/1024/2048.
        max_seq_len: global max seq_len across all rows.
    """
    assert logits.is_cuda, "persistent_topk: logits must be CUDA tensor"
    assert lengths.is_cuda, "persistent_topk: lengths must be CUDA tensor"
    assert output.is_cuda, "persistent_topk: output must be CUDA tensor"
    assert logits.dtype == torch.float32, "persistent_topk: only float32 supported"
    assert lengths.dtype == torch.int32, "persistent_topk: lengths must be int32"
    assert output.dtype == torch.int32, "persistent_topk: output must be int32"
    assert logits.dim() == 2, "persistent_topk: logits must be 2D"
    assert lengths.dim() in (1, 2), "persistent_topk: lengths must be 1D or 2D"
    assert lengths.is_contiguous(), "persistent_topk: lengths must be contiguous"
    assert output.dim() == 2, "persistent_topk: output must be 2D"

    num_rows = logits.size(0)
    stride = logits.stride(0)
    seq_lens = lengths.reshape(-1) if lengths.dim() == 2 else lengths
    assert (
        seq_lens.numel() == num_rows
    ), f"persistent_topk: lengths size mismatch: {seq_lens.numel()} vs {num_rows}"
    assert (
        output.size(0) == num_rows and output.size(1) == k
    ), f"persistent_topk: output size mismatch: ({output.size(0)}, {output.size(1)}) vs ({num_rows}, {k})"
    assert k in (
        512,
        1024,
        2048,
    ), f"persistent_topk supports k=512, k=1024, or k=2048, got k={k}"
    actual_max = max_seq_len if max_seq_len is not None else logits.shape[1]
    max_seq_len = min(logits.shape[1], actual_max)
    if num_rows == 0:
        return
    # One CTA per row avoids workspace initialization and cross-CTA
    # barriers. Read lengths on device so graph replay can change them.
    if (
        k == 512
        and max_seq_len <= 65536
        and logits.stride(1) == 1
        and output.stride(1) == 1
    ):
        # ZW810E has 64 SMs. Favor wide tiles for a few long rows,
        # then smaller CTAs for batches spanning more than two waves.
        if num_rows <= 8 and max_seq_len > 8192:
            tile, warps, bits = 4096, 16, 12
        elif num_rows <= 128:
            tile, warps, bits = 2048, 16, 10
        else:
            tile, warps, bits = 1024, 8, 10
        _row_topk_kernel[(num_rows,)](
            logits,
            seq_lens,
            output,
            stride,
            output.stride(0),
            k,
            tile,
            bits,
            num_warps=warps,
        )
        return

    device = logits.device
    device_props = torch.cuda.get_device_properties(device.index)
    max_smem_per_block = device_props.shared_memory_per_block_optin

    # PPU routing: persistent kernel (multi-CTA cooperative radix + decode/
    # medium single-CTA) for num_rows <= 32, per-row single-CTA kernel
    # (per_row_cta path) for num_rows > 32 — matching the generic
    # implementation's naming and dispatch.
    # Correctness: the cooperative radix path carries the double-barrier
    # fix (see _radix_topk) for the PPU-ZW810E relaxed gpu-atomic
    # visibility limitation; see 2026_08_25_persistent_topk_ppu_v0_2_log.md
    # for the analysis and platform limitation notes.
    if num_rows > 32:
        if max_smem_per_block >= 167968:
            from flaggems_vllm.ops.persistent_topk import launch_histogram_4096_topk

            launch_histogram_4096_topk(
                logits,
                seq_lens,
                output,
                k,
                VECS_PER_THREAD=8,
                BLOCK_SIZE=THREADS_PER_BLOCK,
                NUM_WARPS=THREADS_PER_BLOCK // 32,
            )
        else:
            from flaggems_vllm.ops.persistent_topk import launch_per_row_cta_topk

            launch_per_row_cta_topk(
                logits,
                seq_lens,
                output,
                k,
                BLOCK_SIZE=1024,
                NUM_WARPS=THREADS_PER_BLOCK // 32,
            )
        return

    num_sms = device_props.multi_processor_count
    # PPU smem-tier experiment (2026-09-02): the generic rows<=4 cap of
    # SMEM_MEDIUM (35KB -> cpg=32) is suboptimal on PPU-ZW810E — a 32-CTA
    # group's barrier wait (double barrier needs all 32 to arrive) costs
    # more than the extra threads save. Measured (seq=262144, k=512/2048,
    # do_bench): rows=1 cpg16 1.61x vs cpg32 1.35x; rows>=2 cpg8 1.38-1.56x
    # vs cpg32 0.75-1.18x. So: rows==1 uses the 96KB tier (cpg=16, best for
    # a single row), rows>=2 uses the full 256KB tier (cpg=8, more groups ->
    # rows 2-4 no longer serialize into 2 waves). SMEM_MEDIUM (medium-path
    # layout requirement) is retained for reference; smem_size below is
    # unused by the Triton launch (tle.gpu.alloc derives smem at compile
    # time), kept to mirror the generic host math.
    if num_rows == 1:
        effective_max_smem = min(max_smem_per_block, SMEM_TIER_R1)
    else:
        effective_max_smem = max_smem_per_block
    available_for_ordered = effective_max_smem - FIXED_SMEM_LARGE
    max_chunk_elements = available_for_ordered // 4  # sizeof(uint32)
    vec_size = 1
    if stride % 4 == 0:
        vec_size = 4
    elif stride % 2 == 0:
        vec_size = 2

    max_chunk_elements = (max_chunk_elements // vec_size) * vec_size
    min_chunk = vec_size * THREADS_PER_BLOCK
    max_chunk_elements = max(max_chunk_elements, min_chunk)
    max_chunk_elements = triton.next_power_of_2(max_chunk_elements)

    ctas_per_group = (stride + max_chunk_elements - 1) // max_chunk_elements
    chunk_size = (stride + ctas_per_group - 1) // ctas_per_group
    chunk_size = ((chunk_size + vec_size - 1) // vec_size) * vec_size
    chunk_size = triton.next_power_of_2(chunk_size)
    chunk_size = min(max_chunk_elements, chunk_size)
    while chunk_size > available_for_ordered // 4:
        max_chunk_elements = max_chunk_elements >> 1
        if max_chunk_elements < min_chunk:
            chunk_size = min_chunk
            assert chunk_size <= available_for_ordered // 4
            break
        ctas_per_group = (stride + max_chunk_elements - 1) // max_chunk_elements
        chunk_size = (stride + ctas_per_group - 1) // ctas_per_group
        chunk_size = ((chunk_size + vec_size - 1) // vec_size) * vec_size
        chunk_size = triton.next_power_of_2(chunk_size)
        chunk_size = min(max_chunk_elements, chunk_size)

    smem_size = FIXED_SMEM_LARGE + chunk_size * 4  # sizeof(uint32)
    smem_size = max(SMEM_MEDIUM, smem_size)

    max_threads_per_block = device_props.max_threads_per_block
    occupancy = max(1, max_threads_per_block // THREADS_PER_BLOCK)  # 1

    needs_cooperative = max_seq_len > RADIX_THRESHOLD
    if not needs_cooperative:
        ctas_per_group = 1
    hw_resident_cap = num_sms * occupancy
    max_resident_ctas = hw_resident_cap
    if needs_cooperative:
        # PPU tuning (Trial 3): drop the generic headroom reservation — the
        # cooperative launch is the only kernel on the stream and all 64 CTAs
        # fit on 64 SMs (verified: no deadlock, correctness 0 missed). One
        # extra group (e.g. rows=8 -> 8 groups x 8 CTAs) removes per-group
        # row serialization; rows=8/16/32 speedup 0.70->0.87 / 0.80 / 0.76.
        headroom = 0 if occupancy == 1 else 1
        if max_resident_ctas >= headroom + ctas_per_group:
            max_resident_ctas -= headroom
    num_groups = min(max_resident_ctas // ctas_per_group, num_rows)
    num_groups = max(1, num_groups)
    total_ctas = num_groups * ctas_per_group

    if needs_cooperative and total_ctas > hw_resident_cap:
        assert 0, "too many chunk"
    # RadixRowState layout:
    #     uint32_t histogram[3][256];
    #     uint32_t remaining_k;
    #     uint32_t prefix;
    #     int arrival_counter;
    #     int output_counter;
    histogram_bytes = RADIX * 4 * 4
    hist_total = num_rows * histogram_bytes
    g_state_size = num_rows * 4 * 4
    assert workspace.size(0) >= hist_total + g_state_size
    workspace[: (hist_total + g_state_size)] = 0
    g_histogram_size = hist_total
    g_histogram = (
        workspace[:g_histogram_size].view(torch.uint32).view(num_rows, 4, RADIX)
    )
    g_state = (
        workspace[g_histogram_size : g_histogram_size + g_state_size]
        .view(torch.int32)
        .view(num_rows, 4)
    )

    persistent_topk_kernel[(total_ctas,)](
        logits,
        output,
        seq_lens,
        num_rows,
        stride,
        k,
        max_seq_len,
        chunk_size,
        ctas_per_group,
        num_groups,
        g_histogram,
        g_state,
        VEC_SIZE=vec_size,
        BLOCK_SIZE=THREADS_PER_BLOCK,
        num_warps=THREADS_PER_BLOCK // 32,
    )
