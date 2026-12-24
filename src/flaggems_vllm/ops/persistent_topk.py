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

from flaggems_vllm import runtime
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

# flags to distinguish metax from other backends
SUPPORT_TLE_CUMSUM = tl.constexpr(True)
NEED_REDUNDANT_MASK = tl.constexpr(False)
SMEM_MASK_LOAD_ISSUE = tl.constexpr(False)
CROSS_CTA_SYNC_ISSUE = tl.constexpr(False)
BARRIER_SPIN_LIMIT = tl.constexpr(1 << 30)
TUNE_FOR_METAX = tl.constexpr(False)
USED_TLE_PRIMITIVES = ("cumsum", "gpu.alloc", "gpu.local_ptr")

if runtime.device.vendor_name == "metax":
    SUPPORT_TLE_CUMSUM = tl.constexpr(False)
    # The metax backend requires a mask on smem tensor loads, otherwise the vec-inference assertion fires.
    # refer to Problem 1 at https://github.com/flagos-ai/FlagTree/issues/1152
    NEED_REDUNDANT_MASK = tl.constexpr(True)
    # Masked smem load ignores the `other` param on the metax backend.
    # refer to Problem 5 at https://github.com/flagos-ai/FlagTree/issues/1152
    SMEM_MASK_LOAD_ISSUE = tl.constexpr(True)
    # refer to https://github.com/flagos-ai/FlagTree/issues/1051
    CROSS_CTA_SYNC_ISSUE = tl.constexpr(True)
    TUNE_FOR_METAX = tl.constexpr(True)
    USED_TLE_PRIMITIVES = ("gpu.alloc", "gpu.local_ptr")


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
    # TODO: every thread query, no following debug_barrier needed
    arrival_counter = tl.atomic_add(
        arrival_counter_ptr,
        0,
        sem="acquire",
        scope="gpu",
    )
    if not CROSS_CTA_SYNC_ISSUE:
        while arrival_counter < thresold:
            arrival_counter = tl.atomic_add(
                arrival_counter_ptr,
                0,
                sem="acquire",
                scope="gpu",
            )
    else:
        it = tl.zeros((), dtype=tl.int32)
        while (arrival_counter < thresold) & (it < BARRIER_SPIN_LIMIT):
            arrival_counter = tl.atomic_add(
                arrival_counter_ptr,
                0,
                sem="acquire",
                scope="gpu",
            )
            it += 1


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
        # Ring-slot clearing (next_hist per round) assumes every row is a radix
        # row. With non-radix rows interleaved (decode/medium/trivial), a later
        # radix row's first current_hist can read stale counts from an earlier
        # radix row. Clear all 3 slots at the start of each radix row; the
        # round-0 barrier below makes the clearing visible to all CTAs.
        tl.store(g_histogram_ptr + lane, 0, mask=lane < RADIX)
        tl.store(g_histogram_ptr + RADIX + lane, 0, mask=lane < RADIX)
        tl.store(g_histogram_ptr + 2 * RADIX + lane, 0, mask=lane < RADIX)
        tl.store(g_state_ptr + 3 + zeros, 0, mask=lane == 0)  # output_counter

    # -- Stage 2: 4 rounds of radix select --
    for round_idx in tl.static_range(0, 4):
        global_round = iter_idx * 4 + round_idx
        shift_bits = 24 - round_idx * 8
        prefix = tl.load(shared_scalars_ptr)
        remaining_k = tl.load(shared_scalars_ptr + 1)

        # current_hist inited zero in host-side or pre iter of group
        current_hist_ptr = g_histogram_ptr + (global_round % 3) * RADIX
        next_hist_ptr = g_histogram_ptr + ((global_round + 1) % 3) * RADIX

        tl.store(local_histogram_ptr + lane, 0, mask=lane < RADIX)
        tl.debug_barrier()

        # TODO: no vec load from smem
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC_SIZE + lane * VEC_SIZE
            offs = base[:, None] + vec[None, :]
            if not NEED_REDUNDANT_MASK:
                ordered = tl.load(shared_ordered_ptr + offs)
            else:
                ordered = tl.load(
                    shared_ordered_ptr + offs,
                    mask=(lane[:, None] < BLOCK_SIZE) & (vec[None, :] < VEC_SIZE),
                    other=0,
                )
            mask = 0 if round_idx == 0 else ((~0) << (32 - round_idx * 8))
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
            if not NEED_REDUNDANT_MASK:
                ordered = tl.load(shared_ordered_ptr + offs)
            else:
                ordered = tl.load(
                    shared_ordered_ptr + offs, mask=lane < BLOCK_SIZE, other=0
                )
            mask = 0 if round_idx == 0 else ((~0) << (32 - round_idx * 8))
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
            mask = 0 if round_idx == 0 else ((~0) << (32 - round_idx * 8))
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

        if cta_in_group == 0:
            tl.store(next_hist_ptr + lane, 0, mask=lane < RADIX)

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
        if not NEED_REDUNDANT_MASK:
            ordered = tl.load(shared_ordered_ptr + offs)
        else:
            ordered = tl.load(
                shared_ordered_ptr + offs,
                mask=(lane[:, None] < BLOCK_SIZE) & (vec[None, :] < VEC_SIZE),
                other=0,
            )
        gt_mask = ordered > ordered_pivot
        my_gt_count += tl.sum(gt_mask.to(tl.uint32), axis=-1)
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        if not NEED_REDUNDANT_MASK:
            ordered = tl.load(shared_ordered_ptr + offs)
        else:
            ordered = tl.load(
                shared_ordered_ptr + offs, mask=lane < BLOCK_SIZE, other=0
            )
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
        if not NEED_REDUNDANT_MASK:
            ordered = tl.load(shared_ordered_ptr + offs)
        else:
            ordered = tl.load(
                shared_ordered_ptr + offs,
                mask=(lane[:, None] < BLOCK_SIZE) & (vec[None, :] < VEC_SIZE),
                other=0,
            )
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
        if not NEED_REDUNDANT_MASK:
            ordered = tl.load(shared_ordered_ptr + offs)
        else:
            ordered = tl.load(
                shared_ordered_ptr + offs, mask=lane < BLOCK_SIZE, other=0
            )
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
        if not NEED_REDUNDANT_MASK:
            ordered = tl.load(shared_ordered_ptr + offs)
        else:
            ordered = tl.load(
                shared_ordered_ptr + offs,
                mask=(lane[:, None] < BLOCK_SIZE) & (vec[None, :] < VEC_SIZE),
                other=0,
            )
        eq_mask = ordered == ordered_pivot
        eq_pos = tl.atomic_add(
            g_state_ptr + 3 + zeros_2d,
            1,
            mask=eq_mask,
            sem="relaxed",
            scope="gpu",
        )
        tl.store(
            row_output + eq_pos, my_chunk_start + offs, mask=eq_mask & (eq_pos < TOPK)
        )
    for t in tl.range(0, rem_tiles):
        offs = (n_vec_full * VEC_SIZE + t) * BLOCK_SIZE + lane
        if not NEED_REDUNDANT_MASK:
            ordered = tl.load(shared_ordered_ptr + offs)
        else:
            ordered = tl.load(
                shared_ordered_ptr + offs, mask=lane < BLOCK_SIZE, other=0
            )
        eq_mask = ordered == ordered_pivot
        eq_pos = tl.atomic_add(
            g_state_ptr + 3 + zeros,
            1,
            mask=eq_mask,
            sem="relaxed",
            scope="gpu",
        )
        tl.store(
            row_output + eq_pos, my_chunk_start + offs, mask=eq_mask & (eq_pos < TOPK)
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
            row_output + eq_pos, my_chunk_start + offs, mask=eq_mask & (eq_pos < TOPK)
        )

    return barrier_phase


@triton.jit
def _rescan_route_histogram(
    x,
    idx,
    mask,
    zeros,
    shift_bits,
    digit_mask,
    prefix_mask,
    prefix,
    final_round,
    histogram_ptr,
    candidate_count_ptr,
    final_candidates_ptr,
    output_counter_ptr,
    row_output,
    FINAL_CANDIDATE_CAPACITY: tl.constexpr,
):
    ordered = _convert_to_uint32_v2(x)
    ordered_prefix = ordered & prefix_mask
    tl.atomic_add(
        histogram_ptr + ((ordered >> shift_bits) & digit_mask).to(tl.int32),
        1,
        mask=mask & (ordered_prefix == prefix),
        sem="relaxed",
        scope="cta",
    )
    if (FINAL_CANDIDATE_CAPACITY > 0) & final_round:
        eq_mask = mask & (ordered_prefix == prefix)
        eq_pos = tl.atomic_add(
            candidate_count_ptr + zeros,
            1,
            mask=eq_mask,
            sem="relaxed",
            scope="cta",
        )
        tl.store(
            final_candidates_ptr + eq_pos,
            idx,
            mask=eq_mask & (eq_pos < FINAL_CANDIDATE_CAPACITY),
        )
        gt_mask = mask & (ordered_prefix > prefix)
        gt_pos = tl.atomic_add(
            output_counter_ptr + zeros,
            1,
            mask=gt_mask,
            sem="relaxed",
            scope="cta",
        )
        tl.store(row_output + gt_pos, idx, mask=gt_mask)


@triton.jit
def _rescan_route_collect(
    ordered,
    idx,
    mask,
    zeros,
    pivot,
    row_input,
    row_output,
    output_counter_ptr,
    equal_base,
    equal_count,
    output_eq_counter_ptr,
):
    gt_mask = mask & (ordered > pivot)
    gt_pos = tl.atomic_add(
        output_counter_ptr + zeros,
        1,
        mask=gt_mask,
        sem="relaxed",
        scope="cta",
    )
    tl.store(row_output + gt_pos, idx, mask=gt_mask)
    eq_mask = mask & (ordered == pivot)
    eq_pos = tl.atomic_add(
        output_eq_counter_ptr + zeros,
        1,
        mask=eq_mask,
        sem="relaxed",
        scope="cta",
    )
    tl.store(
        row_output + equal_base + eq_pos, idx, mask=eq_mask & (eq_pos < equal_count)
    )


# ============================================================================
# Samll path: exact three FP32 histogram (11bit, 11bit, 10bit)
# For sequences seq_len < 8K.
# ============================================================================
# Adapted from:
# https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/topk_histogram_4096_overflow.cuh#L74
# When used for recover, vllm exact last two FP32 histogram (11bit, 10bit), but here
# we add extra param START_SHIFT_BIT, START_DIGIT_BIT and START_PREFIX_MASK for two FP32
# histogram (10bit, 10bit)
@triton.jit
def _exact_topk_rescan(
    row_input,
    row_output,
    seq_len,
    smem_ptr,
    SMEM_SIZE: tl.constexpr,  # count of uint32
    initial_prefix,
    initial_remaining,
    START_ROUND: tl.constexpr,
    FINAL_CANDIDATE_CAPACITY: tl.constexpr,
    START_SHIFT_BIT: tl.constexpr,
    START_DIGIT_BIT: tl.constexpr,
    START_PREFIX_MASK: tl.constexpr,
    TOPK: tl.constexpr,
    VEC_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # 1024
):
    HISTOGRAM_BINS: tl.constexpr = 2048
    BINS_PER_THREAD: tl.constexpr = HISTOGRAM_BINS // BLOCK_SIZE  # 2
    SMEM_SMALL_BYTES: tl.constexpr = ((2048 + 5) * 4 + 127) // 128 * 128  # 8320
    ROUNDS: tl.constexpr = 3
    WARP_SIZE: tl.constexpr = 32
    NUM_WARPS: tl.constexpr = 32
    EXACT_CANDIDATE_OFFSET: tl.constexpr = SMEM_SMALL_BYTES // 4  # 2080
    LOAD_SIZE: tl.constexpr = BLOCK_SIZE * VEC_SIZE  # 4096
    INT32_MAX: tl.constexpr = 2147483647
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    zeros_vec = tl.zeros([LOAD_SIZE], dtype=tl.int32)

    tl.static_assert(BLOCK_SIZE == 1024)
    tl.static_assert(
        EXACT_CANDIDATE_OFFSET + FINAL_CANDIDATE_CAPACITY <= SMEM_SIZE,
        "FINAL_CANDIDATE_CAPACITY overflow",
    )
    histogram_ptr = smem_ptr  # [HISTOGRAM_BINS]
    prefix_ptr = histogram_ptr + HISTOGRAM_BINS
    remaining_ptr = prefix_ptr + 1
    output_counter_ptr = remaining_ptr + 1
    candidate_count_ptr = output_counter_ptr + 1
    pivot_count_ptr = candidate_count_ptr + 1
    final_candidates_ptr = smem_ptr + EXACT_CANDIDATE_OFFSET

    tl.store(prefix_ptr + zeros, initial_prefix, mask=tl.arange(0, BLOCK_SIZE) == 0)
    tl.store(
        remaining_ptr + zeros, initial_remaining, mask=tl.arange(0, BLOCK_SIZE) == 0
    )
    tl.debug_barrier()

    vec_cnt = seq_len // LOAD_SIZE
    tail_cnt = (seq_len - vec_cnt * LOAD_SIZE + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    for round_idx in tl.static_range(START_ROUND, ROUNDS):
        tl.store(histogram_ptr + tl.arange(0, HISTOGRAM_BINS), 0)
        tl.debug_barrier()

        if (START_ROUND != 0) & (round_idx == START_ROUND):
            shift_bits, digit_mask, prefix_mask = (
                START_SHIFT_BIT,
                START_DIGIT_BIT,
                START_PREFIX_MASK,
            )
        elif round_idx == 0:
            shift_bits, digit_mask, prefix_mask = 21, 0x7FF, 0
        elif round_idx == 1:
            shift_bits, digit_mask, prefix_mask = 10, 0x7FF, 0xFFE00000
        else:
            shift_bits, digit_mask, prefix_mask = 0, 0x3FF, 0xFFFFFC00
        prefix = tl.load(prefix_ptr)
        final_round = round_idx == ROUNDS - 1
        if (FINAL_CANDIDATE_CAPACITY > 0) & final_round:
            tl.store(output_counter_ptr + zeros, 0, mask=tl.arange(0, BLOCK_SIZE) == 0)
            tl.store(candidate_count_ptr + zeros, 0, mask=tl.arange(0, BLOCK_SIZE) == 0)
            tl.debug_barrier()
        # scan_scores
        for i in range(vec_cnt):
            vec_offs = LOAD_SIZE * i + tl.arange(0, LOAD_SIZE)
            x = tl.load(row_input + vec_offs)
            _rescan_route_histogram(
                x,
                vec_offs,
                tl.full([LOAD_SIZE], 1, tl.int1),
                zeros_vec,
                shift_bits,
                digit_mask,
                prefix_mask,
                prefix,
                final_round,
                histogram_ptr,
                candidate_count_ptr,
                final_candidates_ptr,
                output_counter_ptr,
                row_output,
                FINAL_CANDIDATE_CAPACITY,
            )
        for i in range(tail_cnt):
            tail_offs = LOAD_SIZE * vec_cnt + BLOCK_SIZE * i + tl.arange(0, BLOCK_SIZE)
            x = tl.load(
                row_input + tail_offs, mask=tail_offs < seq_len, other=float("-inf")
            )
            _rescan_route_histogram(
                x,
                tail_offs,
                tail_offs < seq_len,
                zeros,
                shift_bits,
                digit_mask,
                prefix_mask,
                prefix,
                final_round,
                histogram_ptr,
                candidate_count_ptr,
                final_candidates_ptr,
                output_counter_ptr,
                row_output,
                FINAL_CANDIDATE_CAPACITY,
            )
        tl.debug_barrier()

        if not NEED_REDUNDANT_MASK:
            count0 = tl.load(histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD)
            count1 = tl.load(
                histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1
            )
        else:
            count0 = tl.load(
                histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD,
                mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
                other=0,
            )
            count1 = tl.load(
                histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1,
                mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
                other=0,
            )
        local_sum = count0 + count1
        remaining = tl.load(remaining_ptr)
        tl.debug_barrier()
        warp_inc = tl.cumsum(
            local_sum.reshape(NUM_WARPS, WARP_SIZE), axis=-1, reverse=False
        )
        warp_total = tl.sum(local_sum.reshape(NUM_WARPS, WARP_SIZE), axis=-1)
        warps = tl.arange(0, NUM_WARPS)
        lanes = tl.arange(0, WARP_SIZE)
        val = tl.where(lanes[None, :] > warps[:, None], warp_total[None, :], 0)
        warps_before = tl.sum(val, axis=-1)
        # exclusive suffix sum
        count_above = (warps_before[:, None] + warp_total[:, None] - warp_inc).reshape(
            BLOCK_SIZE
        )
        mask1 = (count_above < remaining) & (count_above + count1 >= remaining)
        bins1 = tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1
        tl.store(remaining_ptr + zeros, remaining - count_above, mask=mask1)
        tl.store(prefix_ptr + zeros, prefix | (bins1 << shift_bits), mask=mask1)
        if FINAL_CANDIDATE_CAPACITY > 0:
            tl.store(pivot_count_ptr + zeros, count1, mask=mask1)
        count_above += count1
        mask0 = (count_above < remaining) & (count_above + count0 >= remaining)
        bins0 = tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD
        tl.store(remaining_ptr + zeros, remaining - count_above, mask=mask0)
        tl.store(prefix_ptr + zeros, prefix | (bins0 << shift_bits), mask=mask0)
        if FINAL_CANDIDATE_CAPACITY > 0:
            tl.store(pivot_count_ptr + zeros, count0, mask=mask0)
        tl.debug_barrier()

    pivot = tl.load(prefix_ptr)
    if FINAL_CANDIDATE_CAPACITY == 0:
        tl.store(output_counter_ptr + zeros, 0, mask=tl.arange(0, BLOCK_SIZE) == 0)
    tl.store(histogram_ptr + zeros, 0, mask=tl.arange(0, BLOCK_SIZE) == 0)
    tl.debug_barrier()

    equal_count = tl.load(remaining_ptr)
    equal_base = TOPK - equal_count

    if FINAL_CANDIDATE_CAPACITY > 0:
        candidate_count = tl.load(candidate_count_ptr)
        if candidate_count <= FINAL_CANDIDATE_CAPACITY:
            iter_cnt = (candidate_count + BLOCK_SIZE - 1) // BLOCK_SIZE
            for j in range(iter_cnt):
                candiate_offs = BLOCK_SIZE * j + tl.arange(0, BLOCK_SIZE)
                idx = tl.load(
                    final_candidates_ptr + candiate_offs,
                    mask=candiate_offs < candidate_count,
                    other=INT32_MAX,
                )
                x = tl.load(
                    row_input + idx,
                    mask=candiate_offs < candidate_count,
                    other=float("-inf"),
                )
                ordered = _convert_to_uint32_v2(x)
                _rescan_route_collect(
                    ordered,
                    idx,
                    candiate_offs < candidate_count,
                    zeros,
                    pivot,
                    row_input,
                    row_output,
                    output_counter_ptr,
                    equal_base,
                    equal_count,
                    histogram_ptr,
                )
        elif candidate_count == tl.load(pivot_count_ptr):
            iter_cnt = (equal_count + BLOCK_SIZE - 1) // BLOCK_SIZE
            for j in range(iter_cnt):
                candiate_offs = BLOCK_SIZE * j + tl.arange(0, BLOCK_SIZE)
                idx = tl.load(
                    final_candidates_ptr + candiate_offs,
                    mask=candiate_offs < equal_count,
                    other=INT32_MAX,
                )
                tl.store(
                    row_output + equal_base + candiate_offs,
                    idx,
                    mask=candiate_offs < equal_count,
                )
        else:
            FINAL_PREFIX_MASK: tl.constexpr = 0xFFFFFC00
            for i in range(vec_cnt):
                vec_offs = LOAD_SIZE * i + tl.arange(0, LOAD_SIZE)
                x = tl.load(row_input + vec_offs)
                ordered = _convert_to_uint32_v2(x)
                _rescan_route_collect(
                    ordered,
                    vec_offs,
                    (ordered & FINAL_PREFIX_MASK) == (pivot & FINAL_PREFIX_MASK),
                    zeros_vec,
                    pivot,
                    row_input,
                    row_output,
                    output_counter_ptr,
                    equal_base,
                    equal_count,
                    histogram_ptr,
                )
            for i in range(tail_cnt):
                tail_offs = (
                    LOAD_SIZE * vec_cnt + BLOCK_SIZE * i + tl.arange(0, BLOCK_SIZE)
                )
                x = tl.load(
                    row_input + tail_offs, mask=tail_offs < seq_len, other=float("-inf")
                )
                ordered = _convert_to_uint32_v2(x)
                _rescan_route_collect(
                    ordered,
                    tail_offs,
                    (tail_offs < seq_len)
                    & ((ordered & FINAL_PREFIX_MASK) == (pivot & FINAL_PREFIX_MASK)),
                    zeros,
                    pivot,
                    row_input,
                    row_output,
                    output_counter_ptr,
                    equal_base,
                    equal_count,
                    histogram_ptr,
                )
    else:
        for i in range(vec_cnt):
            vec_offs = LOAD_SIZE * i + tl.arange(0, LOAD_SIZE)
            x = tl.load(row_input + vec_offs)
            ordered = _convert_to_uint32_v2(x)
            _rescan_route_collect(
                ordered,
                vec_offs,
                tl.full([LOAD_SIZE], 1, tl.int1),
                zeros_vec,
                pivot,
                row_input,
                row_output,
                output_counter_ptr,
                equal_base,
                equal_count,
                histogram_ptr,
            )
        for i in range(tail_cnt):
            tail_offs = LOAD_SIZE * vec_cnt + BLOCK_SIZE * i + tl.arange(0, BLOCK_SIZE)
            x = tl.load(
                row_input + tail_offs, mask=tail_offs < seq_len, other=float("-inf")
            )
            ordered = _convert_to_uint32_v2(x)
            _rescan_route_collect(
                ordered,
                tail_offs,
                tail_offs < seq_len,
                zeros,
                pivot,
                row_input,
                row_output,
                output_counter_ptr,
                equal_base,
                equal_count,
                histogram_ptr,
            )
    return


# ============================================================================
# Medium path: exact 12-bit FP32 histogram + 2-pass 10bit FP32 refinement
# For sequences 8K < seq_len <= 32K.
# ============================================================================
# Adapted from:
# https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/persistent_topk.cuh#L155
# vllm exact 11-bit FP32 histogram + 3-pass 8it FP32 refinement
@triton.jit
def _histogram_medium_topk(
    row_input,
    row_output,
    seq_len,
    smem_ptr,
    SMEM_SIZE: tl.constexpr,  # count of uint32
    TOPK: tl.constexpr,
    VEC_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # 1024
    MAX_BUFFERED_ITEMS: tl.constexpr,  # 4096
):
    LOAD_SIZE: tl.constexpr = BLOCK_SIZE * VEC_SIZE  # 4096
    HIST_BINS: tl.constexpr = 1024
    MEDIUM_HIST_BYTES: tl.constexpr = (HIST_BINS + 1) * 4  # 4100
    MEDIUM_SCALARS_BYTES: tl.constexpr = 5 * 4  # 20
    MEDIUM_HEADER_BYTES: tl.constexpr = (
        (MEDIUM_HIST_BYTES + MEDIUM_SCALARS_BYTES + 127) // 128 * 128
    )  # 4224
    SMEM_MEDIUM_BYTES: tl.constexpr = (
        MEDIUM_HEADER_BYTES + 2 * MAX_BUFFERED_ITEMS * 4
    )  # 36992
    COARSE_BINS: tl.constexpr = 4096
    BINS_PER_THREAD: tl.constexpr = COARSE_BINS // BLOCK_SIZE  # 4
    NUM_WARPS: tl.constexpr = 32
    WARP_SIZE: tl.constexpr = 32
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    zeros_vec = tl.zeros([LOAD_SIZE], dtype=tl.int32)

    tl.static_assert(BLOCK_SIZE == 1024)
    tl.static_assert(SMEM_MEDIUM_BYTES // 4 < SMEM_SIZE, "SMEM_MEDIUM_BYTES overflow")
    shared_histogram_ptr = smem_ptr
    shared_output_count_ptr = shared_histogram_ptr + MEDIUM_HIST_BYTES // 4
    shared_threshold_bin_ptr = shared_output_count_ptr + 1
    shared_threshold_bin_ptr = shared_output_count_ptr + 1
    shared_buffered_count0_ptr = shared_threshold_bin_ptr + 1
    shared_buffered_count1_ptr = shared_buffered_count0_ptr + 1
    shared_final_k_ptr = shared_buffered_count1_ptr + 1
    buffered_indices0_ptr = smem_ptr + MEDIUM_HEADER_BYTES // 4
    buffered_indices1_ptr = buffered_indices0_ptr + MAX_BUFFERED_ITEMS
    # reuse buffered_indices0_ptr as coarse_histogram
    tl.static_assert(
        MEDIUM_HEADER_BYTES // 4 + COARSE_BINS + BINS_PER_THREAD < SMEM_SIZE,
        "COARSE_BINS overflow",
    )
    coarse_histogram_ptr = (
        buffered_indices0_ptr  # [COARSE_BINS + COARSE_BINS_PER_THREAD]
    )

    remaining_k = tl.full((), TOPK, dtype=tl.uint32)
    # clear coarse_histogram
    tl.store(coarse_histogram_ptr + tl.arange(0, COARSE_BINS), 0)  # COARSE_BINS
    tl.store(
        coarse_histogram_ptr + COARSE_BINS + tl.arange(0, BLOCK_SIZE),
        0,
        mask=tl.arange(0, BLOCK_SIZE) < BINS_PER_THREAD,
    )  # BINS_PER_THREAD
    tl.debug_barrier()

    vec_cnt = seq_len // LOAD_SIZE
    tail_cnt = (seq_len - vec_cnt * LOAD_SIZE + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    for i in range(vec_cnt):
        vec_offs = LOAD_SIZE * i + tl.arange(0, LOAD_SIZE)
        x = tl.load(row_input + vec_offs)
        bins = _convert_to_uint32_v2(x) >> 20
        tl.atomic_add(
            coarse_histogram_ptr + bins,
            1,
            mask=tl.full([LOAD_SIZE], 1, tl.int1),
            sem="relaxed",
            scope="cta",
        )
    for i in range(tail_cnt):
        tail_offs = LOAD_SIZE * vec_cnt + BLOCK_SIZE * i + tl.arange(0, BLOCK_SIZE)
        x = tl.load(
            row_input + tail_offs, mask=tail_offs < seq_len, other=float("-inf")
        )
        bins = _convert_to_uint32_v2(x) >> 20
        tl.atomic_add(
            coarse_histogram_ptr + bins,
            1,
            mask=tail_offs < seq_len,
            sem="relaxed",
            scope="cta",
        )
    tl.debug_barrier()

    # select_coarse_bin
    if not NEED_REDUNDANT_MASK:
        count0 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD,
        )
        count1 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1
        )
        count2 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 2
        )
        count3 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 3
        )
    else:
        count0 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
        count1 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
        count2 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 2,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
        count3 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 3,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
    local_sum = count0 + count1 + count2 + count3
    tl.debug_barrier()
    warp_inc = tl.cumsum(
        local_sum.reshape(NUM_WARPS, WARP_SIZE), axis=-1, reverse=False
    )
    warp_total = tl.sum(local_sum.reshape(NUM_WARPS, WARP_SIZE), axis=-1)
    total = tl.sum(warp_total, axis=-1)
    warps = tl.arange(0, NUM_WARPS)
    lanes = tl.arange(0, WARP_SIZE)
    val = tl.where(lanes[None, :] < warps[:, None], warp_total[None, :], 0)
    warps_before = tl.sum(val, axis=-1)
    suffix0 = (total - warps_before[:, None] - warp_inc).reshape(BLOCK_SIZE) + local_sum
    tl.store(coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD, suffix0)
    suffix1 = suffix0 - count0
    tl.store(
        coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1, suffix1
    )
    suffix2 = suffix1 - count1
    tl.store(
        coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 2, suffix2
    )
    suffix3 = suffix2 - count2
    tl.store(
        coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 3, suffix3
    )
    tl.debug_barrier()
    mask = (suffix0 > TOPK) & (suffix1 <= TOPK)
    tl.store(
        shared_threshold_bin_ptr + zeros,
        tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD,
        mask,
    )
    if not NEED_REDUNDANT_MASK:
        suffix2 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 2
        )
    else:
        suffix2 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 2,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
    mask = (suffix1 > TOPK) & (suffix2 <= TOPK)
    tl.store(
        shared_threshold_bin_ptr + zeros,
        tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1,
        mask,
    )
    if not NEED_REDUNDANT_MASK:
        suffix3 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 3
        )
    else:
        suffix3 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 3,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
    mask = (suffix2 > TOPK) & (suffix3 <= TOPK)
    tl.store(
        shared_threshold_bin_ptr + zeros,
        tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 2,
        mask,
    )
    if not NEED_REDUNDANT_MASK:
        suffix4 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 4
        )
    else:
        suffix4 = tl.load(
            coarse_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 4,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
    mask = (suffix3 > TOPK) & (suffix4 <= TOPK)
    tl.store(
        shared_threshold_bin_ptr + zeros,
        tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 3,
        mask,
    )
    tl.debug_barrier()

    threshold_bin = tl.load(shared_threshold_bin_ptr)
    count_above = tl.load(coarse_histogram_ptr + threshold_bin + 1)
    threshold_bin_count = tl.load(coarse_histogram_ptr + threshold_bin) - count_above
    tl.store(shared_buffered_count0_ptr + zeros, 0, mask=tl.arange(0, BLOCK_SIZE) == 0)
    tl.store(shared_output_count_ptr + zeros, 0, mask=tl.arange(0, BLOCK_SIZE) == 0)
    tl.debug_barrier()

    # REMARK: On Metax backend, prefer nested if-else over if + return; it disables inlining and may corrupt SMEM loads.
    remaining_k -= count_above
    if (remaining_k > 0) & (threshold_bin_count <= MAX_BUFFERED_ITEMS):
        tl.store(shared_histogram_ptr + tl.arange(0, HIST_BINS), 0)  # [HIST_BINS]
        tl.store(
            shared_histogram_ptr + HIST_BINS + tl.arange(0, BLOCK_SIZE),
            0,
            mask=tl.arange(0, BLOCK_SIZE) == 0,
        )
        tl.debug_barrier()
        for i in range(vec_cnt):
            vec_offs = LOAD_SIZE * i + tl.arange(0, LOAD_SIZE)
            x = tl.load(row_input + vec_offs)
            ordered = _convert_to_uint32_v2(x)
            bins = ordered >> 20
            gt_mask = bins > threshold_bin
            output_pos = tl.atomic_add(
                shared_output_count_ptr + zeros_vec,
                1,
                mask=gt_mask,
                sem="relaxed",
                scope="cta",
            )
            tl.store(row_output + output_pos, vec_offs, mask=gt_mask)
            eq_mask = bins == threshold_bin
            buffer_pos = tl.atomic_add(
                shared_buffered_count0_ptr + zeros_vec,
                1,
                mask=eq_mask,
                sem="relaxed",
                scope="cta",
            )
            tl.store(
                buffered_indices0_ptr + buffer_pos,
                vec_offs,
                mask=eq_mask & (buffer_pos < MAX_BUFFERED_ITEMS),
            )
            next_bin = (ordered >> 10) & 0x3FF
            tl.atomic_add(
                shared_histogram_ptr + next_bin,
                1,
                mask=eq_mask & (buffer_pos < MAX_BUFFERED_ITEMS),
                sem="relaxed",
                scope="cta",
            )
        for i in range(tail_cnt):
            tail_offs = LOAD_SIZE * vec_cnt + BLOCK_SIZE * i + tl.arange(0, BLOCK_SIZE)
            x = tl.load(
                row_input + tail_offs, mask=tail_offs < seq_len, other=float("-inf")
            )
            ordered = _convert_to_uint32_v2(x)
            bins = ordered >> 20
            gt_mask = (tail_offs < seq_len) & (bins > threshold_bin)
            output_pos = tl.atomic_add(
                shared_output_count_ptr + zeros,
                1,
                mask=gt_mask,
                sem="relaxed",
                scope="cta",
            )
            tl.store(row_output + output_pos, tail_offs, mask=gt_mask)
            eq_mask = (tail_offs < seq_len) & (bins == threshold_bin)
            buffer_pos = tl.atomic_add(
                shared_buffered_count0_ptr + zeros,
                1,
                mask=eq_mask,
                sem="relaxed",
                scope="cta",
            )
            tl.store(
                buffered_indices0_ptr + buffer_pos,
                tail_offs,
                mask=eq_mask & (buffer_pos < MAX_BUFFERED_ITEMS),
            )
            next_bin = (ordered >> 10) & 0x3FF
            tl.atomic_add(
                shared_histogram_ptr + next_bin,
                1,
                mask=eq_mask & (buffer_pos < MAX_BUFFERED_ITEMS),
                sem="relaxed",
                scope="cta",
            )
        tl.debug_barrier()

        src_buffered_indices_ptr = buffered_indices0_ptr
        dst_buffered_indices_ptr = buffered_indices1_ptr
        src_buffered_count_ptr = shared_buffered_count0_ptr
        dst_buffered_count_ptr = shared_buffered_count1_ptr
        for pass_idx in tl.static_range(2):
            if remaining_k > 0:
                raw_buffered = tl.load(src_buffered_count_ptr)
                num_buffered = tl.minimum(raw_buffered, MAX_BUFFERED_ITEMS)

                if not NEED_REDUNDANT_MASK:
                    local_sum = tl.load(shared_histogram_ptr + tl.arange(0, BLOCK_SIZE))
                else:
                    local_sum = tl.load(
                        shared_histogram_ptr + tl.arange(0, BLOCK_SIZE),
                        mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
                        other=0,
                    )
                tl.debug_barrier()
                warp_inc = tl.cumsum(
                    local_sum.reshape(NUM_WARPS, WARP_SIZE), axis=-1, reverse=False
                )
                warp_total = tl.sum(local_sum.reshape(NUM_WARPS, WARP_SIZE), axis=-1)
                total = tl.sum(warp_total, axis=-1)
                warps = tl.arange(0, NUM_WARPS)
                lanes = tl.arange(0, WARP_SIZE)
                val = tl.where(lanes[None, :] < warps[:, None], warp_total[None, :], 0)
                warps_before = tl.sum(val, axis=-1)
                suffix0 = (total - warps_before[:, None] - warp_inc).reshape(
                    BLOCK_SIZE
                ) + local_sum
                tl.store(shared_histogram_ptr + tl.arange(0, BLOCK_SIZE), suffix0)
                tl.debug_barrier()
                if not NEED_REDUNDANT_MASK:
                    suffix1 = tl.load(
                        shared_histogram_ptr + tl.arange(0, BLOCK_SIZE) + 1
                    )
                else:
                    suffix1 = tl.load(
                        shared_histogram_ptr + tl.arange(0, BLOCK_SIZE) + 1,
                        mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
                        other=0,
                    )
                mask = (suffix0 > remaining_k) & (suffix1 <= remaining_k)
                tl.store(
                    shared_threshold_bin_ptr + zeros,
                    tl.arange(0, BLOCK_SIZE),
                    mask=mask,
                )
                tl.store(dst_buffered_count_ptr + zeros, 0, mask=mask)
                tl.store(shared_final_k_ptr + zeros, remaining_k - suffix1, mask=mask)
                tl.debug_barrier()

                threshold_bin = tl.load(shared_threshold_bin_ptr)
                remaining_k -= tl.load(shared_histogram_ptr + threshold_bin + 1)
                bit_offset = 10 - pass_idx * 10
                iter_cnt = (num_buffered + BLOCK_SIZE - 1) // BLOCK_SIZE

                if remaining_k == 0:
                    for j in range(iter_cnt):
                        buffer_offs = j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                        buffer_mask = buffer_offs < num_buffered
                        idx = tl.load(
                            src_buffered_indices_ptr + buffer_offs,
                            mask=buffer_mask,
                            other=0,
                        )
                        x = tl.load(
                            row_input + idx, mask=buffer_mask, other=float("-inf")
                        )
                        fp32_bits = _convert_to_uint32_v2(x)
                        bins = (fp32_bits >> bit_offset) & 0x3FF
                        output_pos = tl.atomic_add(
                            shared_output_count_ptr + zeros,
                            1,
                            mask=buffer_mask & (bins > threshold_bin),
                            sem="relaxed",
                            scope="cta",
                        )
                        tl.store(
                            row_output + output_pos,
                            idx,
                            mask=buffer_mask & (bins > threshold_bin),
                        )
                    tl.debug_barrier()
                else:
                    tl.debug_barrier()
                    tl.store(
                        shared_histogram_ptr + tl.arange(0, HIST_BINS), 0
                    )  # [HIST_BINS]
                    tl.store(
                        shared_histogram_ptr + HIST_BINS + tl.arange(0, BLOCK_SIZE),
                        0,
                        mask=tl.arange(0, BLOCK_SIZE) == 0,
                    )
                    tl.debug_barrier()
                    for j in range(iter_cnt):
                        buffer_offs = j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                        buffer_mask = buffer_offs < num_buffered
                        idx = tl.load(
                            src_buffered_indices_ptr + buffer_offs,
                            mask=buffer_mask,
                            other=0,
                        )
                        x = tl.load(
                            row_input + idx, mask=buffer_mask, other=float("-inf")
                        )
                        fp32_bits = _convert_to_uint32_v2(x)
                        bins = (fp32_bits >> bit_offset) & 0x3FF
                        gt_mask = buffer_mask & (bins > threshold_bin)
                        output_pos = tl.atomic_add(
                            shared_output_count_ptr + zeros,
                            1,
                            mask=gt_mask,
                            sem="relaxed",
                            scope="cta",
                        )
                        tl.store(row_output + output_pos, idx, mask=gt_mask)
                        eq_mask = buffer_mask & (bins == threshold_bin)
                        if pass_idx == 1:
                            # shared_final_k is uint32 here
                            slot = tl.atomic_add(
                                shared_final_k_ptr + zeros,
                                -1,
                                mask=eq_mask,
                                sem="relaxed",
                                scope="cta",
                            ).to(tl.int32, bitcast=True)
                            tl.store(
                                row_output + TOPK - slot, idx, mask=eq_mask & (slot > 0)
                            )
                        else:
                            buffer_pos = tl.atomic_add(
                                dst_buffered_count_ptr + zeros,
                                1,
                                mask=eq_mask,
                                sem="relaxed",
                                scope="cta",
                            )
                            tl.store(
                                dst_buffered_indices_ptr + buffer_pos, idx, mask=eq_mask
                            )
                            next_bit_offset = bit_offset - 10
                            next_bin = (fp32_bits >> next_bit_offset) & 0x3FF
                            tl.atomic_add(
                                shared_histogram_ptr + next_bin,
                                1,
                                mask=eq_mask,
                                sem="relaxed",
                                scope="cta",
                            )
                    tl.debug_barrier()
                    src_buffered_indices_ptr, dst_buffered_indices_ptr = (
                        dst_buffered_indices_ptr,
                        src_buffered_indices_ptr,
                    )
                    src_buffered_count_ptr, dst_buffered_count_ptr = (
                        dst_buffered_count_ptr,
                        src_buffered_count_ptr,
                    )
    elif remaining_k == 0:
        for i in range(vec_cnt):
            vec_offs = LOAD_SIZE * i + tl.arange(0, LOAD_SIZE)
            x = tl.load(row_input + vec_offs)
            bins = _convert_to_uint32_v2(x) >> 20
            output_pos = tl.atomic_add(
                shared_output_count_ptr + zeros_vec,
                1,
                mask=bins > threshold_bin,
                sem="relaxed",
                scope="cta",
            )
            tl.store(row_output + output_pos, vec_offs, mask=bins > threshold_bin)
        for i in range(tail_cnt):
            tail_offs = LOAD_SIZE * vec_cnt + BLOCK_SIZE * i + tl.arange(0, BLOCK_SIZE)
            x = tl.load(
                row_input + tail_offs, mask=tail_offs < seq_len, other=float("-inf")
            )
            bins = _convert_to_uint32_v2(x) >> 20
            output_pos = tl.atomic_add(
                shared_output_count_ptr + zeros,
                1,
                mask=(tail_offs < seq_len) & (bins > threshold_bin),
                sem="relaxed",
                scope="cta",
            )
            tl.store(
                row_output + output_pos,
                tail_offs,
                mask=(tail_offs < seq_len) & (bins > threshold_bin),
            )
        tl.debug_barrier()
    else:
        # (remaining_k > 0) & (threshold_bin_count > MAX_BUFFERED_ITEMS)
        # recover
        _exact_topk_rescan(
            row_input,
            row_output,
            seq_len,
            smem_ptr,
            SMEM_SIZE,
            threshold_bin << 20,  # initial_prefix
            remaining_k,  # initial_remaining
            1,  # START_ROUND
            4096,  # FINAL_CANDIDATE_CAPACITY
            10,  # START_SHIFT_BIT
            0x3FF,  # START_DIGIT_BIT
            0xFFF00000,  # START_PREFIX_MASK
            TOPK,
            VEC_SIZE,
            BLOCK_SIZE,
        )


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
    MAX_BUFFERED_ITEMS: tl.constexpr,
    SMEM_MEDIUM_QUAD_C: tl.constexpr,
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

    g_histogram_ptr += group_id * 3 * RADIX
    g_state_ptr += group_id * 4
    barrier_phase = tl.zeros((), dtype=tl.uint32)
    total_iters = tl.cdiv(num_rows, num_groups)
    for i in tl.range(total_iters):
        row_idx = group_id + i * num_groups
        if row_idx < num_rows:
            seq_len = tl.load(lengths_ptr + row_idx)
            row_output = output_ptr + row_idx * TOPK
            row_in = tl.multiple_of(logits_ptr + row_idx * stride, VEC_SIZE * 4)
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
                    elif (not TUNE_FOR_METAX) and seq_len <= HIST2048_THRESHOLD:
                        # _histogram_medium_topk performances better than _exact_topk_rescan on the metax backend
                        _exact_topk_rescan(
                            row_in,
                            row_output,
                            seq_len,
                            shared_ordered_ptr,
                            ordered_size,
                            0,  # initial_prefix
                            TOPK,  # initial_remaining
                            0,  # START_ROUND
                            0,  # FINAL_CANDIDATE_CAPACITY
                            0,  # START_SHIFT_BIT
                            0,  # START_DIGIT_BIT
                            0,  # START_PREFIX_MASK
                            TOPK,
                            VEC_SIZE,
                            BLOCK_SIZE,
                        )
                    else:
                        _histogram_medium_topk(
                            row_in,
                            row_output,
                            seq_len,
                            shared_ordered_ptr,
                            ordered_size,
                            TOPK,
                            VEC_SIZE,
                            BLOCK_SIZE,
                            MAX_BUFFERED_ITEMS,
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


# ════════════════════════════════════════════════════════════════════════════
# Per-Row CTA top-k path — per-row single-CTA kernel, dispatched when num_rows > 32.
# Ported from persistent_topk.py: 4-step radix (2048/2048/2048/1024 bins)
# with tle.cumsum streaming threshold search and _final_select_radix.
# Uses inverted sortable-key convention compared to vLLM-style paths above.
# ════════════════════════════════════════════════════════════════════════════

PER_ROW_CTA_SIGN_BIT = tl.constexpr(-(1 << 31))


@triton.jit
def _per_row_cta_float_to_sortable(val):
    bits = val.to(tl.int32, bitcast=True)
    sign_ext = bits >> 31
    mask = sign_ext | tl.full(bits.shape, PER_ROW_CTA_SIGN_BIT, dtype=tl.int32)
    return bits ^ mask


@triton.jit
def _per_row_cta_convert_to_sortable_uint32(x):
    bits = x.to(tl.uint32, bitcast=True)
    sign_mask = tl.full(bits.shape, 0x80000000, tl.uint32)
    sign_set = (bits & sign_mask) != 0
    inv = (~bits) & tl.full(bits.shape, 0x7FFFFFFF, tl.uint32)
    return tl.where(sign_set, bits, inv)


@triton.jit
def _per_row_cta_convert_to_fp16_hi11(x):
    h = x.to(tl.float16)
    bits = h.to(tl.uint16, bitcast=True)
    sign_mask = tl.full(bits.shape, 0x8000, tl.uint16)
    sign_set = (bits & sign_mask) != 0
    inv = (~bits) & tl.full(bits.shape, 0x7FFF, tl.uint16)
    mapped = tl.where(sign_set, bits, inv)
    return (mapped >> 5).to(tl.int32)


@triton.jit
def _per_row_cta_distribute_to_bins(
    x,
    in_range,
    ones,
    step_idx: tl.constexpr,
    logit_pattern,
    hist_base_ptr,
):
    RADIX11_MASK: tl.constexpr = 0x7FF
    RADIX10_MASK: tl.constexpr = 0x3FF
    key = _per_row_cta_convert_to_sortable_uint32(x)
    if step_idx == 0:
        digit = _per_row_cta_convert_to_fp16_hi11(x)
    elif step_idx == 1:
        digit = ((key >> 21) & RADIX11_MASK).to(tl.int32)
    elif step_idx == 2:
        digit = ((key >> 10) & RADIX11_MASK).to(tl.int32)
    else:
        digit = (key & RADIX10_MASK).to(tl.int32)

    if step_idx < 2:
        partial = in_range
    elif step_idx == 2:
        partial = in_range & (((key ^ logit_pattern) >> 21) == 0)
    else:
        partial = in_range & (((key ^ logit_pattern) >> 10) == 0)

    tl.atomic_add(
        hist_base_ptr + digit,
        ones,
        mask=partial,
        sem="relaxed",
        scope="cta",
    )


@triton.jit
def _per_row_cta_process_bins(
    x,
    in_range,
    found_ptrs,
    ones,
    offs,
    final_cnt_ptrs,
    step_idx: tl.constexpr,
    logit_pattern,
    threshold_bin_idx,
    write_directly,
    s_out_indices_ptr,
    hist_base_ptr,
    use_final,
    TOPK: tl.constexpr = 0,
    s_final_vals_ptr=None,
    s_out_logits_ptr=None,
    row_start=0,
    split_indices_ptr=None,
    USE_MULTI_BLOCKS: tl.constexpr = False,
    IS_MERGE_BLOCKS: tl.constexpr = False,
):
    FINAL_SORT_ITEMS: tl.constexpr = 2048
    RADIX11_MASK: tl.constexpr = 0x7FF
    RADIX10_MASK: tl.constexpr = 0x3FF

    key = _per_row_cta_convert_to_sortable_uint32(x)
    if step_idx == 0:
        digit = _per_row_cta_convert_to_fp16_hi11(x)
    elif step_idx == 1:
        digit = ((key >> 21) & RADIX11_MASK).to(tl.int32)
    elif step_idx == 2:
        digit = ((key >> 10) & RADIX11_MASK).to(tl.int32)
    else:
        digit = (key & RADIX10_MASK).to(tl.int32)

    if step_idx < 2:
        partial = in_range
    elif step_idx == 2:
        partial = in_range & (((key ^ logit_pattern) >> 21) == 0)
    else:
        partial = in_range & (((key ^ logit_pattern) >> 10) == 0)

    take_lt = partial & (digit < threshold_bin_idx) & write_directly
    out_pos_lt = tl.atomic_add(
        found_ptrs, ones, mask=take_lt, sem="relaxed", scope="cta"
    )
    if IS_MERGE_BLOCKS:
        split_idx = tl.load(
            split_indices_ptr + offs, mask=take_lt & (out_pos_lt < TOPK)
        )
        tl.store(
            s_out_indices_ptr + out_pos_lt,
            split_idx,
            mask=take_lt & (out_pos_lt < TOPK),
        )
    elif USE_MULTI_BLOCKS:
        tl.store(
            s_out_indices_ptr + out_pos_lt,
            (offs + row_start).to(tl.int32),
            mask=take_lt & (out_pos_lt < TOPK),
        )
        tl.store(s_out_logits_ptr + out_pos_lt, x, mask=take_lt & (out_pos_lt < TOPK))
    else:
        tl.store(
            s_out_indices_ptr + out_pos_lt,
            offs.to(tl.int32),
            mask=take_lt & (out_pos_lt < TOPK),
        )

    if step_idx == 3:
        take_eq = partial & (digit == threshold_bin_idx)
        out_pos_eq = tl.atomic_add(
            hist_base_ptr + digit, ones, mask=take_eq, sem="relaxed", scope="cta"
        )
        if IS_MERGE_BLOCKS:
            split_idx = tl.load(
                split_indices_ptr + offs, mask=take_eq & (out_pos_eq < TOPK)
            )
            tl.store(
                s_out_indices_ptr + out_pos_eq,
                split_idx,
                mask=take_eq & (out_pos_eq < TOPK),
            )
        elif USE_MULTI_BLOCKS:
            tl.store(
                s_out_indices_ptr + out_pos_eq,
                (offs + row_start).to(tl.int32),
                mask=take_eq & (out_pos_eq < TOPK),
            )
            tl.store(
                s_out_logits_ptr + out_pos_eq, x, mask=take_eq & (out_pos_eq < TOPK)
            )
        else:
            tl.store(
                s_out_indices_ptr + out_pos_eq,
                offs.to(tl.int32),
                mask=take_eq & (out_pos_eq < TOPK),
            )
    elif use_final:
        take_eq_final = partial & (digit == threshold_bin_idx)
        final_pos = tl.atomic_add(
            final_cnt_ptrs, ones, mask=take_eq_final, sem="relaxed", scope="cta"
        )
        if IS_MERGE_BLOCKS:
            split_idx = tl.load(
                split_indices_ptr + offs,
                mask=take_eq_final & (final_pos < FINAL_SORT_ITEMS),
            )
            tl.store(
                hist_base_ptr + final_pos,
                split_idx,
                mask=take_eq_final & (final_pos < FINAL_SORT_ITEMS),
            )
        elif USE_MULTI_BLOCKS:
            tl.store(
                hist_base_ptr + final_pos,
                (offs + row_start).to(tl.int32),
                mask=take_eq_final & (final_pos < FINAL_SORT_ITEMS),
            )
        else:
            tl.store(
                hist_base_ptr + final_pos,
                offs.to(tl.int32),
                mask=take_eq_final & (final_pos < FINAL_SORT_ITEMS),
            )
        tl.store(
            hist_base_ptr + (FINAL_SORT_ITEMS + final_pos),
            x.to(tl.int32, bitcast=True),
            mask=take_eq_final & (final_pos < FINAL_SORT_ITEMS),
        )


@triton.jit
def _per_row_cta_process_histogram_step(
    row_ptr,
    stride_xn,
    row_start,
    row_end,
    seq_len,
    step_idx: tl.constexpr,
    logit_pattern,
    threshold_bin_idx,
    s_step_thresholds_ptr,
    found_topk_values,
    hist_base_ptr,
    s_out_indices_ptr,
    s_final_cnt_ptr,
    s_found_topk_values_ptr,
    s_threshold_bin_idx_ptr,
    s_final_bin_size_ptr,
    assume_aligned,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_TLE: tl.constexpr,
):
    VEC: tl.constexpr = 4
    FINAL_SORT_ITEMS: tl.constexpr = 2048
    RADIX11_SIZE: tl.constexpr = 2048
    RADIX11_MASK: tl.constexpr = 0x7FF
    RADIX10_SIZE: tl.constexpr = 1024

    lane = tl.arange(0, BLOCK_SIZE)
    vec = tl.arange(0, VEC)
    ones = tl.full([BLOCK_SIZE], 1, tl.int32)
    ones_vec_2d = tl.full([BLOCK_SIZE, VEC], 1, tl.int32)
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    zeros_vec_2d = tl.zeros([BLOCK_SIZE, VEC], dtype=tl.int32)

    threshold_rounds: tl.constexpr = (
        RADIX10_SIZE // BLOCK_SIZE if step_idx == 3 else RADIX11_SIZE // BLOCK_SIZE
    )
    for clear_round in tl.static_range(0, threshold_rounds):
        clear_bins = clear_round * BLOCK_SIZE + lane
        tl.store(hist_base_ptr + clear_bins, 0)
    tl.debug_barrier()

    if step_idx == 2:
        logit_pattern = (threshold_bin_idx.to(tl.uint32) & RADIX11_MASK) << 21
    elif step_idx == 3:
        logit_pattern |= (threshold_bin_idx.to(tl.uint32) & RADIX11_MASK) << 10

    n_tiles = tl.cdiv(seq_len, BLOCK_SIZE)
    n_vec_full = seq_len // (BLOCK_SIZE * VEC)
    rem_tiles = (seq_len - n_vec_full * BLOCK_SIZE * VEC) // BLOCK_SIZE

    if assume_aligned:
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC + lane * VEC
            offs = base[:, None] + vec[None, :]
            x_vec = tl.load(row_ptr + offs)
            _per_row_cta_distribute_to_bins(
                x_vec,
                True,
                ones_vec_2d,
                step_idx,
                logit_pattern,
                hist_base_ptr,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC + t) * BLOCK_SIZE + lane
            x = tl.load(row_ptr + offs)
            _per_row_cta_distribute_to_bins(
                x,
                True,
                ones,
                step_idx,
                logit_pattern,
                hist_base_ptr,
            )
    elif stride_xn == 1:
        aligned_row_start = (row_start + VEC - 1) // VEC * VEC
        skip_elems = aligned_row_start - row_start
        row_len = row_end - aligned_row_start
        n_vec_full = row_len // (BLOCK_SIZE * VEC)
        rem_tiles = (row_len - n_vec_full * BLOCK_SIZE * VEC) // BLOCK_SIZE
        rem_elems = row_len % BLOCK_SIZE
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC + lane * VEC
            offs = base[:, None] + vec[None, :]
            x_vec = tl.load(row_ptr + aligned_row_start + offs)
            _per_row_cta_distribute_to_bins(
                x_vec,
                True,
                ones_vec_2d,
                step_idx,
                logit_pattern,
                hist_base_ptr,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC + t) * BLOCK_SIZE + lane
            x = tl.load(row_ptr + aligned_row_start + offs)
            _per_row_cta_distribute_to_bins(
                x,
                True,
                ones,
                step_idx,
                logit_pattern,
                hist_base_ptr,
            )
        if skip_elems > 0:
            offs = lane
            in_range = lane < skip_elems
            x = tl.load(row_ptr + row_start + offs, mask=in_range, other=float("-inf"))
            _per_row_cta_distribute_to_bins(
                x,
                in_range,
                ones,
                step_idx,
                logit_pattern,
                hist_base_ptr,
            )
        if rem_elems > 0:
            offs = (n_vec_full * VEC + rem_tiles) * BLOCK_SIZE + lane
            in_range = lane < rem_elems
            x = tl.load(
                row_ptr + aligned_row_start + offs, mask=in_range, other=float("-inf")
            )
            _per_row_cta_distribute_to_bins(
                x,
                in_range,
                ones,
                step_idx,
                logit_pattern,
                hist_base_ptr,
            )
    else:
        row_len = row_end - row_start
        n_tiles = tl.cdiv(row_len, BLOCK_SIZE)
        for t in tl.range(0, n_tiles):
            offs = t * BLOCK_SIZE + lane
            in_range = offs < row_len
            x = tl.load(
                row_ptr + row_start + offs * stride_xn,
                mask=in_range,
                other=float("-inf"),
            )
            _per_row_cta_distribute_to_bins(
                x,
                in_range,
                ones,
                step_idx,
                logit_pattern,
                hist_base_ptr,
            )
    last_value = tl.load(s_found_topk_values_ptr)
    tl.debug_barrier()

    threshold_bin_ptrs = s_threshold_bin_idx_ptr + zeros
    final_bin_size_ptrs = s_final_bin_size_ptr + zeros
    threshold_found = False
    for round_idx in tl.static_range(0, threshold_rounds):
        if not threshold_found:
            bins = round_idx * BLOCK_SIZE + lane
            if not NEED_REDUNDANT_MASK:
                counts = tl.load(hist_base_ptr + bins)
            else:
                counts = tl.load(
                    hist_base_ptr + bins,
                    mask=bins < threshold_rounds * BLOCK_SIZE,
                    other=0,
                )
            if HAS_TLE & SUPPORT_TLE_CUMSUM:
                prefix_sum, counts_total = tle.cumsum(counts, axis=0, reverse=False)
            else:
                counts_total = tl.sum(counts)
                prefix_sum = counts_total - tl.cumsum(counts, axis=0, reverse=True)
            prefix_sum = prefix_sum + last_value
            total_sum = last_value + counts_total
            next_prefix_sum = prefix_sum + counts
            threshold_mask = (prefix_sum < TOPK) & (next_prefix_sum >= TOPK)
            threshold_bin = bins
            threshold_bin_size = next_prefix_sum - prefix_sum
            tl.store(hist_base_ptr + bins, prefix_sum)
            tl.store(threshold_bin_ptrs, threshold_bin, mask=threshold_mask)
            tl.store(final_bin_size_ptrs, threshold_bin_size, mask=threshold_mask)
            found_round = tl.reduce_or(threshold_mask, axis=0)
            threshold_found = found_round
            last_value = total_sum

    tl.debug_barrier()
    threshold_bin_idx = tl.load(s_threshold_bin_idx_ptr)
    final_bin_size = tl.load(s_final_bin_size_ptr)

    use_final = final_bin_size <= FINAL_SORT_ITEMS
    write_directly = ((step_idx == 0) & (final_bin_size <= FINAL_SORT_ITEMS)) | (
        step_idx >= 1
    )

    found_ptrs = s_found_topk_values_ptr + zeros
    final_cnt_ptrs = s_final_cnt_ptr + zeros
    if assume_aligned:
        found_ptrs_vec_2d = s_found_topk_values_ptr + zeros_vec_2d
        final_cnt_ptrs_vec_2d = s_final_cnt_ptr + zeros_vec_2d
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC + lane * VEC
            offs = base[:, None] + vec[None, :]
            x_vec = tl.load(row_ptr + offs)
            _per_row_cta_process_bins(
                x_vec,
                True,
                found_ptrs_vec_2d,
                ones_vec_2d,
                offs,
                final_cnt_ptrs_vec_2d,
                step_idx,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                s_out_indices_ptr,
                hist_base_ptr,
                use_final,
                TOPK=TOPK,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC + t) * BLOCK_SIZE + lane
            x = tl.load(row_ptr + offs)
            _per_row_cta_process_bins(
                x,
                True,
                found_ptrs,
                ones,
                offs,
                final_cnt_ptrs,
                step_idx,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                s_out_indices_ptr,
                hist_base_ptr,
                use_final,
                TOPK=TOPK,
            )
    elif stride_xn == 1:
        aligned_row_start = (row_start + VEC - 1) // VEC * VEC
        skip_elems = aligned_row_start - row_start
        row_len = row_end - aligned_row_start
        n_vec_full = row_len // (BLOCK_SIZE * VEC)
        rem_tiles = (row_len - n_vec_full * BLOCK_SIZE * VEC) // BLOCK_SIZE
        rem_elems = row_len % BLOCK_SIZE
        found_ptrs_vec_2d = s_found_topk_values_ptr + zeros_vec_2d
        final_cnt_ptrs_vec_2d = s_final_cnt_ptr + zeros_vec_2d
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC + lane * VEC
            offs = base[:, None] + vec[None, :]
            x_vec = tl.load(row_ptr + aligned_row_start + offs)
            _per_row_cta_process_bins(
                x_vec,
                True,
                found_ptrs_vec_2d,
                ones_vec_2d,
                offs + skip_elems,
                final_cnt_ptrs_vec_2d,
                step_idx,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                s_out_indices_ptr,
                hist_base_ptr,
                use_final,
                TOPK=TOPK,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC + t) * BLOCK_SIZE + lane
            x = tl.load(row_ptr + aligned_row_start + offs)
            _per_row_cta_process_bins(
                x,
                True,
                found_ptrs,
                ones,
                offs + skip_elems,
                final_cnt_ptrs,
                step_idx,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                s_out_indices_ptr,
                hist_base_ptr,
                use_final,
                TOPK=TOPK,
            )
        if skip_elems > 0:
            offs = lane
            in_range = lane < skip_elems
            x = tl.load(row_ptr + row_start + offs, mask=in_range, other=float("-inf"))
            _per_row_cta_process_bins(
                x,
                in_range,
                found_ptrs,
                ones,
                offs,
                final_cnt_ptrs,
                step_idx,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                s_out_indices_ptr,
                hist_base_ptr,
                use_final,
                TOPK=TOPK,
            )
        if rem_elems > 0:
            offs = (n_vec_full * VEC + rem_tiles) * BLOCK_SIZE + lane
            in_range = lane < rem_elems
            x = tl.load(
                row_ptr + aligned_row_start + offs, mask=in_range, other=float("-inf")
            )
            _per_row_cta_process_bins(
                x,
                in_range,
                found_ptrs,
                ones,
                offs + skip_elems,
                final_cnt_ptrs,
                step_idx,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                s_out_indices_ptr,
                hist_base_ptr,
                use_final,
                TOPK=TOPK,
            )
    else:
        row_len = row_end - row_start
        n_tiles = tl.cdiv(row_len, BLOCK_SIZE)
        for t in tl.range(0, n_tiles):
            offs = t * BLOCK_SIZE + lane
            in_range = offs < row_len
            x = tl.load(
                row_ptr + row_start + offs * stride_xn,
                mask=in_range,
                other=float("-inf"),
            )
            _per_row_cta_process_bins(
                x,
                in_range,
                found_ptrs,
                ones,
                offs,
                final_cnt_ptrs,
                step_idx,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                s_out_indices_ptr,
                hist_base_ptr,
                use_final,
                TOPK=TOPK,
            )
    tl.debug_barrier()
    return (
        final_bin_size > FINAL_SORT_ITEMS,
        logit_pattern.to(tl.int32),
        threshold_bin_idx,
    )


@triton.jit
def _per_row_cta_final_radix_select(
    hist_base_ptr,
    s_out_indices_ptr,
    s_final_cnt_ptr,
    s_found_topk_values_ptr,
    s_radix_count_ptr,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FINAL_SORT_ITEMS: tl.constexpr,
    HAS_TLE: tl.constexpr,
):
    RADIX_BITS_FINAL: tl.constexpr = 8
    RADIX_SIZE_FINAL: tl.constexpr = 1 << RADIX_BITS_FINAL
    RADIX_MASK_FINAL: tl.constexpr = RADIX_SIZE_FINAL - 1
    DIGIT_START: tl.constexpr = 32 - RADIX_BITS_FINAL

    lane = tl.arange(0, BLOCK_SIZE)
    ones = tl.full([BLOCK_SIZE], 1, tl.int32)
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    bins = tl.arange(0, RADIX_SIZE_FINAL)

    radix_count_vec_ptr = s_radix_count_ptr + bins
    base_idx = tl.load(s_found_topk_values_ptr)
    final_cnt = tl.minimum(tl.load(s_final_cnt_ptr), FINAL_SORT_ITEMS)
    remain = tl.minimum(TOPK - base_idx, final_cnt)
    tl.debug_barrier()

    if remain > 0:
        desired = tl.zeros((), dtype=tl.uint32)
        desired_mask = tl.zeros((), dtype=tl.uint32)
        k_to_find = remain + 1

        for digit_pos in tl.static_range(DIGIT_START, -1, -RADIX_BITS_FINAL):
            tl.store(s_radix_count_ptr + lane, 0, mask=lane < RADIX_SIZE_FINAL)
            tl.debug_barrier()

            cnt_tiles = tl.cdiv(final_cnt, BLOCK_SIZE)
            for t in tl.range(0, cnt_tiles):
                pos = t * BLOCK_SIZE + lane
                valid = pos < final_cnt
                x_bits_i32 = tl.load(
                    hist_base_ptr + (FINAL_SORT_ITEMS + pos),
                    mask=valid,
                    other=0,
                )
                x = x_bits_i32.to(tl.float32, bitcast=True)
                key = _per_row_cta_convert_to_sortable_uint32(x)
                matches = (key & desired_mask) == desired
                digit = ((key >> digit_pos) & RADIX_MASK_FINAL).to(tl.int32)
                take = valid & matches
                tl.atomic_add(
                    s_radix_count_ptr + digit,
                    ones,
                    mask=take,
                    sem="relaxed",
                    scope="cta",
                )

            tl.debug_barrier()
            counts = tl.load(radix_count_vec_ptr)
            if not NEED_REDUNDANT_MASK:
                counts = tl.load(radix_count_vec_ptr)
            else:
                counts = tl.load(
                    radix_count_vec_ptr, mask=bins < RADIX_SIZE_FINAL, other=0
                )
            if HAS_TLE & SUPPORT_TLE_CUMSUM:
                prefix_sum, _ = tle.cumsum(counts, axis=0, reverse=False)
            else:
                prefix_sum = tl.sum(counts) - tl.cumsum(counts, axis=0, reverse=True)
            next_prefix_sum = prefix_sum + counts
            threshold_mask = (prefix_sum < k_to_find) & (next_prefix_sum >= k_to_find)
            threshold_init = tl.full((), RADIX_SIZE_FINAL, dtype=tl.int32)
            threshold_bin = tl.min(
                tl.where(threshold_mask, bins, threshold_init), axis=0
            ).to(tl.int32)
            threshold_bin = tl.where(
                threshold_bin == RADIX_SIZE_FINAL, RADIX_SIZE_FINAL - 1, threshold_bin
            )
            counts_lt = tl.max(
                tl.where(bins == threshold_bin, prefix_sum, 0), axis=0
            ).to(tl.int32)

            desired = desired | (threshold_bin.to(tl.uint32) << digit_pos)
            desired_mask = desired_mask | (
                tl.full((), RADIX_MASK_FINAL, dtype=tl.uint32) << digit_pos
            )
            k_to_find = k_to_find - counts_lt

        thr_key = desired
        found_ptrs = s_found_topk_values_ptr + zeros
        cnt_tiles = tl.cdiv(final_cnt, BLOCK_SIZE)
        for t in tl.range(0, cnt_tiles):
            pos = t * BLOCK_SIZE + lane
            valid = pos < final_cnt
            idx = tl.load(hist_base_ptr + pos, mask=valid, other=0)
            x_bits_i32 = tl.load(
                hist_base_ptr + (FINAL_SORT_ITEMS + pos),
                mask=valid,
                other=0,
            )
            x = x_bits_i32.to(tl.float32, bitcast=True)
            key = _per_row_cta_convert_to_sortable_uint32(x)
            take_lt = valid & (key < thr_key)
            out_pos_gt = tl.atomic_add(
                found_ptrs,
                ones,
                mask=take_lt,
                sem="relaxed",
                scope="cta",
            )
            tl.store(
                s_out_indices_ptr + out_pos_gt,
                idx,
                mask=take_lt & (out_pos_gt < TOPK),
            )

        tl.debug_barrier()
        cur = tl.load(s_found_topk_values_ptr)
        if cur < TOPK:
            for t in tl.range(0, cnt_tiles):
                cur = tl.load(s_found_topk_values_ptr)
                if cur < TOPK:
                    pos = t * BLOCK_SIZE + lane
                    valid = pos < final_cnt
                    idx = tl.load(hist_base_ptr + pos, mask=valid, other=0)
                    x_bits_i32 = tl.load(
                        hist_base_ptr + (FINAL_SORT_ITEMS + pos),
                        mask=valid,
                        other=0,
                    )
                    x = x_bits_i32.to(tl.float32, bitcast=True)
                    key = _per_row_cta_convert_to_sortable_uint32(x)
                    take_eq = valid & (key == thr_key)
                    out_pos_eq = tl.atomic_add(
                        found_ptrs,
                        ones,
                        mask=take_eq,
                        sem="relaxed",
                        scope="cta",
                    )
                    tl.store(
                        s_out_indices_ptr + out_pos_eq,
                        idx,
                        mask=take_eq & (out_pos_eq < TOPK),
                    )

    tl.debug_barrier()
    tl.store(s_found_topk_values_ptr, TOPK)


@triton.jit
def _per_row_cta_topk_selector(
    row_ptr,
    out_row,
    row_start,
    row_end,
    stride_xn,
    vocab_size,
    hist_base_ptr,
    s_final_cnt_ptr,
    s_threshold_bin_idx_ptr,
    s_final_bin_size_ptr,
    s_found_topk_values_ptr,
    s_step_thresholds_ptr,
    s_out_indices_ptr,
    s_radix_count_ptr,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_RADIX_FINAL: tl.constexpr,
    HAS_TLE: tl.constexpr,
):
    FINAL_SORT_ITEMS: tl.constexpr = 2048

    assume_aligned = (
        (row_start == 0)
        & (row_end == vocab_size)
        & (stride_xn == 1)
        & ((vocab_size % BLOCK_SIZE) == 0)
    )
    if assume_aligned:
        tl.assume(row_start == 0)
        tl.assume(row_end == vocab_size)
        tl.assume(stride_xn == 1)
        vocab_size = tl.multiple_of(vocab_size, BLOCK_SIZE)
    elif stride_xn == 1:
        tl.assume(stride_xn == 1)

    lane = tl.arange(0, BLOCK_SIZE)
    row_len = row_end - row_start
    if row_len <= TOPK:
        chunks: tl.constexpr = (TOPK + BLOCK_SIZE - 1) // BLOCK_SIZE
        for chunk_idx in tl.range(0, chunks):
            pos = chunk_idx * BLOCK_SIZE + lane
            take_row = pos < row_len
            tl.store(out_row + pos, (row_start + pos).to(tl.int32), mask=take_row)
            take_pad = (pos >= row_len) & (pos < TOPK)
            tl.store(out_row + pos, -1, mask=take_pad)
        return

    tl.store(s_final_cnt_ptr, 0)
    tl.store(s_found_topk_values_ptr, 0)

    logit_pattern = tl.zeros((), dtype=tl.uint32)
    continue_to_next_step = True
    logit_pattern = 0
    threshold_bin_idx = -1

    tl.debug_barrier()
    for step_idx in tl.static_range(0, 4):
        if continue_to_next_step:
            continue_to_next_step, logit_pattern, threshold_bin_idx = (
                _per_row_cta_process_histogram_step(
                    row_ptr,
                    stride_xn,
                    row_start,
                    row_end,
                    vocab_size,
                    step_idx,
                    logit_pattern,
                    threshold_bin_idx,
                    s_step_thresholds_ptr,
                    0,
                    hist_base_ptr,
                    s_out_indices_ptr,
                    s_final_cnt_ptr,
                    s_found_topk_values_ptr,
                    s_threshold_bin_idx_ptr,
                    s_final_bin_size_ptr,
                    assume_aligned=assume_aligned,
                    TOPK=TOPK,
                    BLOCK_SIZE=BLOCK_SIZE,
                    HAS_TLE=HAS_TLE,
                )
            )

    if not continue_to_next_step:
        if USE_RADIX_FINAL:
            _per_row_cta_final_radix_select(
                hist_base_ptr,
                s_out_indices_ptr,
                s_final_cnt_ptr,
                s_found_topk_values_ptr,
                s_radix_count_ptr,
                TOPK=TOPK,
                BLOCK_SIZE=BLOCK_SIZE,
                FINAL_SORT_ITEMS=FINAL_SORT_ITEMS,
                HAS_TLE=HAS_TLE,
            )
        else:
            base_idx = tl.load(s_found_topk_values_ptr)
            final_cnt = tl.minimum(tl.load(s_final_cnt_ptr), FINAL_SORT_ITEMS)
            sort_chunks = tl.cdiv(final_cnt, BLOCK_SIZE)
            for sort_chunk in tl.range(0, sort_chunks):
                pos = sort_chunk * BLOCK_SIZE + lane
                valid = pos < final_cnt
                logit_i_bits = tl.load(
                    hist_base_ptr + FINAL_SORT_ITEMS + pos,
                    mask=valid,
                    other=0,
                )
                logit_i = logit_i_bits.to(tl.float32, bitcast=True)
                out_rank = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
                for j in tl.range(0, final_cnt):
                    logit_j_bits = tl.load(hist_base_ptr + FINAL_SORT_ITEMS + j)
                    logit_j = logit_j_bits.to(tl.float32, bitcast=True)
                    better = (logit_i < logit_j) | ((logit_i == logit_j) & (pos < j))
                    out_rank = out_rank + (valid & better).to(tl.int32)
                dst_pos = base_idx + out_rank
                take = valid & (dst_pos < TOPK)
                idx_i = tl.load(hist_base_ptr + pos, mask=take, other=0)
                tl.store(s_out_indices_ptr + dst_pos, idx_i, mask=take)
            tl.debug_barrier()
            tl.store(s_found_topk_values_ptr, TOPK)

    flush_chunks: tl.constexpr = (TOPK + BLOCK_SIZE - 1) // BLOCK_SIZE
    for flush_chunk in tl.static_range(flush_chunks):
        pos = flush_chunk * BLOCK_SIZE + lane
        mask = pos < TOPK
        out_vals = tl.load(s_out_indices_ptr + pos, mask=mask, other=-1)
        tl.store(out_row + pos, out_vals, mask=mask)


# ════════════════════════════════════════════════════════════════════════════

K_SAMPLE = 4096
K_CAPACITY = 8192
K_MIN_SAMPLED_LENGTH_K512 = 98304  # 32768
K_MIN_SAMPLED_LENGTH_OTHER = 65536
SAMPLED_SMEM_BYTES = 144 * 1024


@triton.jit
def _sampled_ordered(x):
    return _per_row_cta_float_to_sortable(x).to(tl.uint32)


@triton.jit
def _sampled_coarse(key):
    return (key >> 21).to(tl.int32)


@triton.jit
def _sampled_select_bin(histogram_ptr, remaining, K_BINS: tl.constexpr):
    # suffix[b] counts the sample items whose bin is >= b, so the answer is the
    # largest b that still keeps at least that many of them.
    bins = tl.arange(0, K_BINS)
    counts = tl.load(histogram_ptr + bins)
    total = tl.sum(counts, axis=0)
    remaining = tl.minimum(remaining, total)
    suffix = total - tl.cumsum(counts, axis=0) + counts
    return tl.max(tl.where(suffix >= remaining, bins, 0), axis=0)


@triton.jit
def _sampled_reserve(hit, count_ptr, TILE: tl.constexpr):
    # One atomic per retained element. Triton has no warp ballot/popcount, and
    # the cumsum-based alternatives measured 2.6x-6x slower than the atomics.
    zeros = tl.zeros([TILE], dtype=tl.int32)
    ones = tl.full([TILE], 1, tl.int32)
    return tl.atomic_add(count_ptr + zeros, ones, mask=hit, sem="relaxed", scope="cta")


@triton.jit
def _sampled_threshold_emit(
    candidates_ptr,
    out_indices_ptr,
    count_ptr,
    radix_ptr,
    count_out_ptr,
    TOPK: tl.constexpr,
    K_CAPACITY: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    lane = tl.arange(0, BLOCK_SIZE)
    ones = tl.full([BLOCK_SIZE], 1, tl.int32)
    digits = tl.arange(0, 256)

    count = tl.minimum(tl.load(count_ptr), K_CAPACITY)
    n_tiles = tl.cdiv(count, BLOCK_SIZE)

    prefix = tl.zeros((), dtype=tl.uint32)
    prefix_mask = tl.zeros((), dtype=tl.uint32)
    remaining = tl.full((), TOPK, tl.int32)

    # -- Stage 1: 4 rounds of radix select, one byte per round --
    # Each round only counts candidates whose already-fixed high bytes match the
    # current prefix; after 4 rounds the prefix is the exact K-th largest key.
    for shift in tl.static_range(24, -1, -8):
        tl.store(radix_ptr + digits, 0)
        tl.debug_barrier()
        for t in tl.range(0, n_tiles):
            pos = t * BLOCK_SIZE + lane
            valid = pos < count
            packed = tl.load(candidates_ptr + pos, mask=valid, other=0)
            key = _sampled_ordered(
                (packed >> 32).to(tl.int32).to(tl.float32, bitcast=True)
            )
            match = valid & ((key & prefix_mask) == prefix)
            digit = ((key >> shift) & 255).to(tl.int32)
            tl.atomic_add(
                radix_ptr + digit, ones, mask=match, sem="relaxed", scope="cta"
            )
        tl.debug_barrier()
        counts = tl.load(radix_ptr + digits)
        total = tl.sum(counts, axis=0)
        suffix = total - tl.cumsum(counts, axis=0) + counts
        bin = tl.max(tl.where(suffix >= remaining, digits, 0), axis=0)
        above = tl.sum(tl.where(digits > bin, counts, 0), axis=0)
        remaining = remaining - above
        prefix = prefix | (bin.to(tl.uint32) << shift)
        prefix_mask = prefix_mask | (tl.full((), 255, tl.uint32) << shift)
        tl.debug_barrier()

    cutoff = prefix

    # -- Stage 2: emit above the cutoff, then fill the rest with ties --
    # Writes past TOPK are masked off instead of counted, so the equal-key group
    # may be truncated; the output is an unordered index set, order is free.
    tl.store(count_out_ptr, 0)
    tl.debug_barrier()

    for t in tl.range(0, n_tiles):
        pos = t * BLOCK_SIZE + lane
        valid = pos < count
        packed = tl.load(candidates_ptr + pos, mask=valid, other=0)
        idx = (packed & 0xFFFFFFFF).to(tl.int32)
        key = _sampled_ordered((packed >> 32).to(tl.int32).to(tl.float32, bitcast=True))
        hit = valid & (key > cutoff)
        offset = _sampled_reserve(hit, count_out_ptr, BLOCK_SIZE)
        tl.store(out_indices_ptr + offset, idx, mask=hit & (offset < TOPK))
    tl.debug_barrier()

    for t in tl.range(0, n_tiles):
        pos = t * BLOCK_SIZE + lane
        valid = pos < count
        packed = tl.load(candidates_ptr + pos, mask=valid, other=0)
        idx = (packed & 0xFFFFFFFF).to(tl.int32)
        key = _sampled_ordered((packed >> 32).to(tl.int32).to(tl.float32, bitcast=True))
        hit = valid & (key == cutoff)
        offset = _sampled_reserve(hit, count_out_ptr, BLOCK_SIZE)
        tl.store(out_indices_ptr + offset, idx, mask=hit & (offset < TOPK))


@triton.jit
def _sampled_topk_kernel(
    input_ptr,
    output_ptr,
    lengths_ptr,
    next_n,
    stride_xm,
    stride_xn,
    max_length,
    TOPK: tl.constexpr,
    TOPKP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    VEC_SIZE: tl.constexpr,
    K_SAMPLE: tl.constexpr,
    K_CAPACITY: tl.constexpr,
    K_MIN_SAMPLED_LENGTH: tl.constexpr,
    HISTOGRAM_SIZE: tl.constexpr,
    HAS_TLE: tl.constexpr,
):
    K_BINS: tl.constexpr = 2048
    TILE: tl.constexpr = BLOCK_SIZE * VEC_SIZE

    pid = tl.program_id(0)
    batch_id = pid // next_n
    batch_offset = pid % next_n
    seq_len = tl.load(lengths_ptr + batch_id)
    length = seq_len - next_n + batch_offset + 1
    length = tl.maximum(length, 0)
    length = tl.minimum(length, max_length)

    row = input_ptr + pid * stride_xm
    dst = output_ptr + pid * TOPK

    s_histogram = tle.gpu.alloc(
        [HISTOGRAM_SIZE],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_candidates = tle.gpu.alloc(
        [K_CAPACITY],
        dtype=tl.int64,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_out_indices = tle.gpu.alloc(
        [TOPKP],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_radix_counts = tle.gpu.alloc(
        [256],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_scalars = tle.gpu.alloc(
        [8],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    histogram_ptr = tle.gpu.local_ptr(s_histogram, (0,))
    candidates_ptr = tle.gpu.local_ptr(s_candidates, (0,))
    out_indices_ptr = tle.gpu.local_ptr(s_out_indices, (0,))
    radix_ptr = tle.gpu.local_ptr(s_radix_counts, (0,))
    scalars_ptr = tle.gpu.local_ptr(s_scalars, (0,))
    s_final_cnt_ptr = scalars_ptr + 0
    s_threshold_bin_idx_ptr = scalars_ptr + 1
    s_final_bin_size_ptr = scalars_ptr + 2
    s_found_topk_values_ptr = scalars_ptr + 3
    s_step_thresholds_ptr = scalars_ptr + 4
    count_ptr = scalars_ptr + 5

    lane = tl.arange(0, BLOCK_SIZE)
    vec = tl.arange(0, VEC_SIZE)

    # -- Stage 0: short rows skip sampling --
    # Heterogeneous batches mix row lengths and the host cannot read them (that
    # needs a D2H sync), so the split has to be decided per row here.
    if length < K_MIN_SAMPLED_LENGTH:
        _per_row_cta_topk_selector(
            row,
            dst,
            0,
            length,
            stride_xn,
            max_length,
            histogram_ptr,
            s_final_cnt_ptr,
            s_threshold_bin_idx_ptr,
            s_final_bin_size_ptr,
            s_found_topk_values_ptr,
            s_step_thresholds_ptr,
            out_indices_ptr,
            radix_ptr,
            TOPK=TOPK,
            BLOCK_SIZE=BLOCK_SIZE,
            USE_RADIX_FINAL=True,
            HAS_TLE=HAS_TLE,
        )
        return

    # -- Stage 1: 2048-bin coarse histogram over a uniform sample --
    # Sample whole warps evenly spread across the row: index = (i / 32) *
    # stride + i % 32 keeps the 32 lanes of a warp on consecutive addresses.
    bins = tl.arange(0, K_BINS)
    tl.store(histogram_ptr + bins, 0)
    tl.debug_barrier()

    si = tl.arange(0, K_SAMPLE)
    warp_stride = length // (K_SAMPLE // 32)
    sample_offs = (si // 32) * warp_stride + (si % 32)
    sampled = tl.load(row + sample_offs, mask=sample_offs < length, other=0.0)
    tl.atomic_add(
        histogram_ptr + _sampled_coarse(_sampled_ordered(sampled)),
        1,
        mask=sample_offs < length,
        sem="relaxed",
        scope="cta",
    )
    tl.debug_barrier()

    # -- Stage 2: cutoff bin --
    # vLLM targets kCapacity/2 survivors; 2 * TOPK measured faster here (fewer
    # atomics in stage 3) at the cost of thinner headroom before the fallback.
    remaining = tl.maximum((2 * TOPK * K_SAMPLE) // tl.maximum(length, 1), 1)
    bin = _sampled_select_bin(histogram_ptr, remaining, K_BINS)

    # -- Stage 3: compact survivors into smem --
    # Index and value are packed into one int64 slot (uint2 in vLLM terms), so a
    # survivor costs a single predicated store instead of two. Slots past
    # K_CAPACITY are dropped but still counted, which is what lets the overflow
    # check below fire instead of silently keeping a truncated set.
    tl.store(count_ptr, 0)
    tl.debug_barrier()
    num_vec_tiles = length // TILE
    for t in tl.range(0, num_vec_tiles):
        base = t * TILE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        x = tl.load(row + offs)
        keep = (_sampled_coarse(_sampled_ordered(x)) >= bin).reshape(TILE)
        offset = _sampled_reserve(keep, count_ptr, TILE)
        in_capacity = keep & (offset < K_CAPACITY)
        packed = (offs.reshape(TILE).to(tl.int64) & 0xFFFFFFFF) | (
            x.reshape(TILE).to(tl.int32, bitcast=True).to(tl.int64) << 32
        )
        tl.store(candidates_ptr + offset, packed, mask=in_capacity)
    tail = length - num_vec_tiles * TILE
    if tail > 0:
        base = num_vec_tiles * TILE + lane * VEC_SIZE
        offs = base[:, None] + vec[None, :]
        in_range = offs < length
        x = tl.load(row + offs, mask=in_range, other=float("-inf"))
        keep = (in_range & (_sampled_coarse(_sampled_ordered(x)) >= bin)).reshape(TILE)
        offset = _sampled_reserve(keep, count_ptr, TILE)
        in_capacity = keep & (offset < K_CAPACITY)
        packed = (offs.reshape(TILE).to(tl.int64) & 0xFFFFFFFF) | (
            x.reshape(TILE).to(tl.int32, bitcast=True).to(tl.int64) << 32
        )
        tl.store(candidates_ptr + offset, packed, mask=in_capacity)
    tl.debug_barrier()

    # -- Stage 4: exact select on the candidates, else on the whole row --
    # The sample only prescreens: any count outside [TOPK, K_CAPACITY] falls
    # back to the full-row selector, so a bad cutoff costs time, never accuracy.
    count = tl.load(count_ptr)
    if (count >= TOPK) & (count <= K_CAPACITY):
        _sampled_threshold_emit(
            candidates_ptr,
            out_indices_ptr,
            count_ptr,
            radix_ptr,
            s_found_topk_values_ptr,
            TOPK=TOPK,
            K_CAPACITY=K_CAPACITY,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        tl.debug_barrier()
        # Copy out in BLOCK_SIZE chunks: TOPK can exceed BLOCK_SIZE (K=2048 vs
        # 1024 lanes), and a single masked round would leave the upper half of
        # the row unwritten.
        for chunk in tl.static_range(0, (TOPK + BLOCK_SIZE - 1) // BLOCK_SIZE):
            out_off = chunk * BLOCK_SIZE + lane
            idx = tl.load(out_indices_ptr + out_off, mask=out_off < TOPK, other=-1)
            tl.store(dst + out_off, idx, mask=out_off < TOPK)
    else:
        _per_row_cta_topk_selector(
            row,
            dst,
            0,
            length,
            stride_xn,
            max_length,
            histogram_ptr,
            s_final_cnt_ptr,
            s_threshold_bin_idx_ptr,
            s_final_bin_size_ptr,
            s_found_topk_values_ptr,
            s_step_thresholds_ptr,
            out_indices_ptr,
            radix_ptr,
            TOPK=TOPK,
            BLOCK_SIZE=BLOCK_SIZE,
            USE_RADIX_FINAL=True,
            HAS_TLE=HAS_TLE,
        )


@triton.jit
def _per_row_cta_topk_wrapper(
    x_ptr,
    out_ptr,
    seq_lens_ptr,
    next_n,
    stride_xm,
    stride_xn,
    vocab_size,
    TOPK: tl.constexpr,
    TOPKP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_RADIX_FINAL: tl.constexpr,
    HAS_TLE: tl.constexpr,
    g_buf,
    g_buf_stride,
):
    HIST_SIZE: tl.constexpr = 4096
    RADIX_BITS_FINAL: tl.constexpr = 8
    RADIX_SIZE_FINAL: tl.constexpr = 1 << RADIX_BITS_FINAL

    pid = tl.program_id(0)
    batch_id = pid // next_n
    batch_offset = pid % next_n
    seq_len = tl.load(seq_lens_ptr + batch_id)
    row_start = 0
    row_len = seq_len - next_n + batch_offset + 1
    row_end = row_len

    x_ptr += pid * stride_xm
    out_ptr += pid * TOPK

    if HAS_TLE:
        s_histogram = tle.gpu.alloc(
            [HIST_SIZE],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        s_out_indices = tle.gpu.alloc(
            [TOPKP],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        s_final_cnt = tle.gpu.alloc(
            [1],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        s_threshold_bin_idx = tle.gpu.alloc(
            [1],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        s_final_bin_size = tle.gpu.alloc(
            [1],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        s_found_topk_values = tle.gpu.alloc(
            [1],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        s_step_thresholds = tle.gpu.alloc(
            [1],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        hist_base_ptr = tle.gpu.local_ptr(s_histogram, (0,))
        s_final_cnt_ptr = tle.gpu.local_ptr(s_final_cnt, (0,))
        s_threshold_bin_idx_ptr = tle.gpu.local_ptr(s_threshold_bin_idx, (0,))
        s_final_bin_size_ptr = tle.gpu.local_ptr(s_final_bin_size, (0,))
        s_found_topk_values_ptr = tle.gpu.local_ptr(s_found_topk_values, (0,))
        s_step_thresholds_ptr = tle.gpu.local_ptr(s_step_thresholds, (0,))
        s_out_indices_ptr = tle.gpu.local_ptr(s_out_indices, (0,))
        if USE_RADIX_FINAL:
            s_radix_counts = tle.gpu.alloc(
                [RADIX_SIZE_FINAL],
                dtype=tl.int32,
                layout=None,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            )
            s_radix_count_ptr = tle.gpu.local_ptr(s_radix_counts, (0,))
        else:
            s_radix_count_ptr = None
    else:
        g_buf += pid * g_buf_stride
        hist_base_ptr = g_buf
        if USE_RADIX_FINAL:
            s_radix_count_ptr = hist_base_ptr + HIST_SIZE
            s_out_indices_ptr = s_radix_count_ptr + RADIX_SIZE_FINAL
        else:
            s_radix_count_ptr = None
            s_out_indices_ptr = hist_base_ptr + HIST_SIZE
        s_final_cnt_ptr = s_out_indices_ptr + TOPKP
        s_threshold_bin_idx_ptr = s_final_cnt_ptr + 1
        s_final_bin_size_ptr = s_threshold_bin_idx_ptr + 1
        s_found_topk_values_ptr = s_final_bin_size_ptr + 1
        s_step_thresholds_ptr = s_found_topk_values_ptr + 1

    _per_row_cta_topk_selector(
        x_ptr,
        out_ptr,
        row_start,
        row_end,
        stride_xn,
        vocab_size,
        hist_base_ptr,
        s_final_cnt_ptr,
        s_threshold_bin_idx_ptr,
        s_final_bin_size_ptr,
        s_found_topk_values_ptr,
        s_step_thresholds_ptr,
        s_out_indices_ptr,
        s_radix_count_ptr,
        TOPK=TOPK,
        BLOCK_SIZE=BLOCK_SIZE,
        USE_RADIX_FINAL=USE_RADIX_FINAL,
        HAS_TLE=HAS_TLE,
    )


@triton.jit
def _extract_coarse_bin_N(x, BITS: tl.constexpr):
    h = x.to(tl.float16)
    bits = h.to(tl.uint16, bitcast=True)
    key = tl.where((bits & 0x8000) != 0, ~bits, bits | 0x8000)
    return (key >> (16 - BITS)).to(tl.uint32)


@triton.jit
def _histogram_4096_scatter(
    vecs0,
    row_offs,
    mask,
    zeros,
    out_ptr,
    s_counter_gt_ptr,
    s_counter_eq_ptr,
    s_tie_idx_ptr,
    s_tie_score_ptr,
    thr_bin,
    num_above,
    need_tie,
    HIST_BITS: tl.constexpr,
    TOPK: tl.constexpr,
):
    bins = _extract_coarse_bin_N(vecs0, HIST_BITS)
    gt_mask = mask & (bins > thr_bin)
    gt_pos = tl.atomic_add(
        s_counter_gt_ptr + zeros,
        1,
        mask=gt_mask,
        sem="relaxed",
        scope="cta",
    )
    tl.store(
        out_ptr + gt_pos,
        row_offs,
        mask=gt_mask,
    )
    eq_mask = mask & (bins == thr_bin)
    eq_pos = tl.atomic_add(
        s_counter_eq_ptr + zeros,
        1,
        mask=eq_mask,
        sem="relaxed",
        scope="cta",
    )
    if not need_tie:
        tl.store(
            out_ptr + num_above + eq_pos,
            row_offs,
            mask=eq_mask & ((num_above + eq_pos) < TOPK),
        )
    else:
        tl.store(
            s_tie_idx_ptr + eq_pos,
            row_offs,
            mask=eq_mask & (eq_pos < TOPK),
        )
        tl.store(
            s_tie_score_ptr + eq_pos,
            vecs0,
            mask=eq_mask & (eq_pos < TOPK),
        )


# ============================================================================
# Short path of filtered_topk_row: exact a 12bit FP32 histogram and some comparisons
# For logits num_rows > 32 and sequences seq_len < 32K.
# ============================================================================
# Adapted from:
# https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/topk_histogram_4096.cuh#L514
# vllm keeps logits data in registers, while we use shared memory (smem).
@triton.jit
def _histogram_4096_topk(
    row_input,
    row_output,
    length,
    TOPK: tl.constexpr,
    VEC_SIZE: tl.constexpr,  # 4
    BLOCK_SIZE: tl.constexpr,
    VECS_PER_THREAD: tl.constexpr,  # 8
):
    HIST_BITS: tl.constexpr = 12
    HIST_BINS: tl.constexpr = 1 << HIST_BITS  # 4096
    BINS_PER_THREAD: tl.constexpr = HIST_BINS // BLOCK_SIZE  # 4
    LOAD_SIZE: tl.constexpr = BLOCK_SIZE * VEC_SIZE  # 4096
    ELEMS_PER_THREAD: tl.constexpr = VECS_PER_THREAD * VEC_SIZE  # 32
    WARP_SIZE: tl.constexpr = 32
    NUM_WARPS: tl.constexpr = BLOCK_SIZE // WARP_SIZE  # 32
    MAX_TIES: tl.constexpr = 1024
    TIE_CAPACITY: tl.constexpr = max(TOPK, MAX_TIES)
    CACHE_SIZE: tl.constexpr = ELEMS_PER_THREAD * BLOCK_SIZE  # 32768
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    zeros_vec = tl.zeros([LOAD_SIZE], dtype=tl.int32)

    tl.static_assert(BLOCK_SIZE == 1024)
    # alloc smem
    s_scalar = tle.gpu.alloc(
        [8],
        dtype=tl.uint32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    # bin, above_count, equal_count in MatchBin
    s_bin_ptr = tle.gpu.local_ptr(s_scalar, (0,))
    s_above_count_ptr = tle.gpu.local_ptr(s_scalar, (1,))
    s_equal_count_ptr = tle.gpu.local_ptr(s_scalar, (2,))
    s_counter_gt_ptr = tle.gpu.local_ptr(s_scalar, (3,))
    s_counter_eq_ptr = tle.gpu.local_ptr(s_scalar, (4,))
    s_histogram = tle.gpu.alloc(
        [HIST_BINS],
        dtype=tl.uint32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_histogram_ptr = tle.gpu.local_ptr(s_histogram, (0,))
    # reuse histogram
    tl.static_assert(TIE_CAPACITY <= HIST_BINS, "TIE_CAPACITY overflow")
    s_tie_idx_ptr = s_histogram_ptr
    s_tie_score = tle.gpu.alloc(
        [TIE_CAPACITY],
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_tie_score_ptr = tle.gpu.local_ptr(s_tie_score, (0,))
    s_cache = tle.gpu.alloc(
        [CACHE_SIZE],
        dtype=tl.uint32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_cache_ptr = tle.gpu.local_ptr(s_cache, (0,))

    tl.store(s_histogram_ptr + tl.arange(0, HIST_BINS), 0)
    tl.store(s_counter_gt_ptr + zeros, 0, mask=tl.arange(0, BLOCK_SIZE) == 0)
    tl.store(s_counter_eq_ptr + zeros, 0, mask=tl.arange(0, BLOCK_SIZE) == 0)
    tl.debug_barrier()

    vec_cnt = length // LOAD_SIZE
    tail_cnt = (length - vec_cnt * LOAD_SIZE + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    for i in range(vec_cnt):
        vec_offs = LOAD_SIZE * i + tl.arange(0, LOAD_SIZE)
        x = tl.load(row_input + vec_offs)
        tl.store(s_cache_ptr + vec_offs, x.to(tl.uint32, bitcast=True))
        bins = _extract_coarse_bin_N(x, HIST_BITS)
        tl.atomic_add(
            s_histogram_ptr + bins,
            1,
            mask=tl.full([LOAD_SIZE], 1, dtype=tl.int1),
            sem="relaxed",
            scope="cta",
        )
    for j in range(tail_cnt):
        tail_offs = LOAD_SIZE * vec_cnt + tl.arange(0, BLOCK_SIZE) + BLOCK_SIZE * j
        x = tl.load(row_input + tail_offs, mask=tail_offs < length, other=float("-inf"))
        tl.store(
            s_cache_ptr + tail_offs,
            x.to(tl.uint32, bitcast=True),
            mask=tail_offs < length,
        )
        bins = _extract_coarse_bin_N(x, HIST_BITS)
        tl.atomic_add(
            s_histogram_ptr + bins,
            1,
            mask=tail_offs < length,
            sem="relaxed",
            scope="cta",
        )
    tl.debug_barrier()

    if not NEED_REDUNDANT_MASK:
        orig0 = tl.load(s_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD)
        orig1 = tl.load(
            s_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1
        )
        orig2 = tl.load(
            s_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 2
        )
        orig3 = tl.load(
            s_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 3
        )
    else:
        orig0 = tl.load(
            s_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
        orig1 = tl.load(
            s_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
        orig2 = tl.load(
            s_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 2,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
        orig3 = tl.load(
            s_histogram_ptr + tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 3,
            mask=tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE,
            other=0,
        )
    local_sum = orig0 + orig1 + orig2 + orig3
    warp_sum = tl.sum(local_sum.reshape(NUM_WARPS, WARP_SIZE), axis=-1)
    warp_inc = tl.cumsum(
        local_sum.reshape(NUM_WARPS, WARP_SIZE), axis=-1, reverse=False
    )
    warps = tl.arange(0, NUM_WARPS)
    lanes = tl.arange(0, WARP_SIZE)
    val = tl.where(lanes[None, :] < warps[:, None], warp_sum[None, :], 0)
    prefix = tl.sum(val, axis=-1)
    prefix = (prefix[:, None] + warp_inc).reshape(BLOCK_SIZE) - local_sum
    # find threshold - scan 4 bins, accumulate prefix
    prefix += orig0
    above = length - prefix
    mask = (above < TOPK) & (above + orig0 >= TOPK)
    tl.store(s_bin_ptr + zeros, tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD, mask)
    tl.store(s_above_count_ptr + zeros, above, mask)
    tl.store(s_equal_count_ptr + zeros, orig0, mask)
    prefix += orig1
    above = length - prefix
    mask = (above < TOPK) & (above + orig1 >= TOPK)
    tl.store(s_bin_ptr + zeros, tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 1, mask)
    tl.store(s_above_count_ptr + zeros, above, mask)
    tl.store(s_equal_count_ptr + zeros, orig1, mask)
    prefix += orig2
    above = length - prefix
    mask = (above < TOPK) & (above + orig2 >= TOPK)
    tl.store(s_bin_ptr + zeros, tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 2, mask)
    tl.store(s_above_count_ptr + zeros, above, mask)
    tl.store(s_equal_count_ptr + zeros, orig2, mask)
    prefix += orig3
    above = length - prefix
    mask = (above < TOPK) & (above + orig3 >= TOPK)
    tl.store(s_bin_ptr + zeros, tl.arange(0, BLOCK_SIZE) * BINS_PER_THREAD + 3, mask)
    tl.store(s_above_count_ptr + zeros, above, mask)
    tl.store(s_equal_count_ptr + zeros, orig3, mask)
    tl.debug_barrier()

    thr_bin = tl.load(s_bin_ptr)
    num_above = tl.load(s_above_count_ptr)
    num_equal = tl.load(s_equal_count_ptr)
    need_tie = num_equal + num_above > TOPK
    if not (need_tie & (num_equal > TOPK)):
        for i in range(vec_cnt):
            vec_offs = LOAD_SIZE * i + tl.arange(0, LOAD_SIZE)
            x = tl.load(s_cache_ptr + vec_offs).to(tl.float32, bitcast=True)
            _histogram_4096_scatter(
                x,
                vec_offs,
                tl.full([LOAD_SIZE], 1, dtype=tl.int1),
                zeros_vec,
                row_output,
                s_counter_gt_ptr,
                s_counter_eq_ptr,
                s_tie_idx_ptr,
                s_tie_score_ptr,
                thr_bin,
                num_above,
                need_tie,
                HIST_BITS,
                TOPK,
            )
        for i in range(tail_cnt):
            tail_offs = LOAD_SIZE * vec_cnt + tl.arange(0, BLOCK_SIZE) + BLOCK_SIZE * i
            x = tl.load(
                s_cache_ptr + tail_offs,
                mask=tail_offs < length,
                other=float("-inf"),
            ).to(tl.float32, bitcast=True)
            _histogram_4096_scatter(
                x,
                tail_offs,
                tail_offs < length,
                zeros,
                row_output,
                s_counter_gt_ptr,
                s_counter_eq_ptr,
                s_tie_idx_ptr,
                s_tie_score_ptr,
                thr_bin,
                num_above,
                need_tie,
                HIST_BITS,
                TOPK,
            )

        if not need_tie:
            return
        tl.debug_barrier()
        num_ties = tl.minimum(num_equal, TOPK)
        topk_remain = TOPK - num_above
        if num_ties <= WARP_SIZE:
            tie_id = tl.load(
                s_tie_idx_ptr + tl.arange(0, WARP_SIZE),
                mask=tl.arange(0, WARP_SIZE) < num_ties,
                other=0,
            )
            tie_score = tl.load(
                s_tie_score_ptr + tl.arange(0, WARP_SIZE),
                mask=tl.arange(0, WARP_SIZE) < num_ties,
                other=float("-inf"),
            )
            target_id = tl.load(
                s_tie_idx_ptr + tl.arange(0, WARP_SIZE),
                mask=tl.arange(0, WARP_SIZE) < num_ties,
                other=BLOCK_SIZE * ELEMS_PER_THREAD,
            )
            target_score = tl.load(
                s_tie_score_ptr + tl.arange(0, WARP_SIZE),
                mask=tl.arange(0, WARP_SIZE) < num_ties,
                other=float("-inf"),
            )
            if SMEM_MASK_LOAD_ISSUE:
                tie_score = tl.where(
                    tl.arange(0, WARP_SIZE) < num_ties, tie_score, float("-inf")
                )
                tie_id = tl.where(
                    tl.arange(0, WARP_SIZE) < num_ties,
                    tie_id,
                    BLOCK_SIZE * ELEMS_PER_THREAD,
                )
                target_id = tl.where(
                    tl.arange(0, WARP_SIZE) < num_ties,
                    target_id,
                    BLOCK_SIZE * ELEMS_PER_THREAD,
                )
                target_score = tl.where(
                    tl.arange(0, WARP_SIZE) < num_ties, target_score, float("-inf")
                )
            pred = (tie_score[:, None] > target_score[None, :]) | (
                (tie_score[:, None] == target_score[None, :])
                & (tie_id[:, None] < target_id[None, :])
            )
            gt_cnt = tl.sum(pred.to(tl.int32), axis=0)
            tl.store(
                row_output + num_above + gt_cnt,
                target_id,
                mask=(gt_cnt < topk_remain) & (tl.arange(0, WARP_SIZE) < num_ties),
            )
        elif num_ties <= WARP_SIZE * 2:
            tie_id0 = tl.load(
                s_tie_idx_ptr + tl.arange(0, WARP_SIZE),
                mask=tl.arange(0, WARP_SIZE) < num_ties,
                other=0,
            )
            tie_score0 = tl.load(
                s_tie_score_ptr + tl.arange(0, WARP_SIZE),
                mask=tl.arange(0, WARP_SIZE) < num_ties,
                other=float("-inf"),
            )
            tie_id1 = tl.load(
                s_tie_idx_ptr + WARP_SIZE + tl.arange(0, WARP_SIZE),
                mask=(WARP_SIZE + tl.arange(0, WARP_SIZE)) < num_ties,
                other=0,
            )
            tie_score1 = tl.load(
                s_tie_score_ptr + WARP_SIZE + tl.arange(0, WARP_SIZE),
                mask=(WARP_SIZE + tl.arange(0, WARP_SIZE)) < num_ties,
                other=float("-inf"),
            )
            target_id0 = tl.load(
                s_tie_idx_ptr + tl.arange(0, WARP_SIZE),
                mask=tl.arange(0, WARP_SIZE) < num_ties,
                other=BLOCK_SIZE * ELEMS_PER_THREAD,
            )
            target_score0 = tl.load(
                s_tie_score_ptr + tl.arange(0, WARP_SIZE),
                mask=tl.arange(0, WARP_SIZE) < num_ties,
                other=float("-inf"),
            )
            target_id1 = tl.load(
                s_tie_idx_ptr + WARP_SIZE + tl.arange(0, WARP_SIZE),
                mask=(WARP_SIZE + tl.arange(0, WARP_SIZE)) < num_ties,
                other=BLOCK_SIZE * ELEMS_PER_THREAD,
            )
            target_score1 = tl.load(
                s_tie_score_ptr + WARP_SIZE + tl.arange(0, WARP_SIZE),
                mask=(tl.arange(0, WARP_SIZE) + WARP_SIZE) < num_ties,
                other=float("-inf"),
            )
            if SMEM_MASK_LOAD_ISSUE:
                tie_score0 = tl.where(
                    tl.arange(0, WARP_SIZE) < num_ties, tie_score0, float("-inf")
                )
                tie_id0 = tl.where(
                    tl.arange(0, WARP_SIZE) < num_ties,
                    tie_id0,
                    BLOCK_SIZE * ELEMS_PER_THREAD,
                )
                tie_score1 = tl.where(
                    (WARP_SIZE + tl.arange(0, WARP_SIZE)) < num_ties,
                    tie_score1,
                    float("-inf"),
                )
                tie_id1 = tl.where(
                    (WARP_SIZE + tl.arange(0, WARP_SIZE)) < num_ties,
                    tie_id1,
                    BLOCK_SIZE * ELEMS_PER_THREAD,
                )
                target_id0 = tl.where(
                    tl.arange(0, WARP_SIZE) < num_ties,
                    target_id0,
                    BLOCK_SIZE * ELEMS_PER_THREAD,
                )
                target_score0 = tl.where(
                    tl.arange(0, WARP_SIZE) < num_ties, target_score0, float("-inf")
                )
                target_id1 = tl.where(
                    (WARP_SIZE + tl.arange(0, WARP_SIZE)) < num_ties,
                    target_id1,
                    BLOCK_SIZE * ELEMS_PER_THREAD,
                )
                target_score1 = tl.where(
                    (WARP_SIZE + tl.arange(0, WARP_SIZE)) < num_ties,
                    target_score1,
                    float("-inf"),
                )
            pred00 = (tie_score0[:, None] > target_score0[None, :]) | (
                (tie_score0[:, None] == target_score0[None, :])
                & (tie_id0[:, None] < target_id0[None, :])
            )
            r00 = tl.sum(pred00.to(tl.int32), axis=0)
            pred10 = (tie_score1[:, None] > target_score0[None, :]) | (
                (tie_score1[:, None] == target_score0[None, :])
                & (tie_id1[:, None] < target_id0[None, :])
            )
            r10 = tl.sum(pred10.to(tl.int32), axis=0)
            tl.store(
                row_output + num_above + (r00 + r10),
                target_id0,
                mask=((r00 + r10) < topk_remain) & (tl.arange(0, WARP_SIZE) < num_ties),
            )
            pred01 = (tie_score0[:, None] > target_score1[None, :]) | (
                (tie_score0[:, None] == target_score1[None, :])
                & (tie_id0[:, None] < target_id1[None, :])
            )
            r01 = tl.sum(pred01.to(tl.int32), axis=0)
            pred11 = (tie_score1[:, None] > target_score1[None, :]) | (
                (tie_score1[:, None] == target_score1[None, :])
                & (tie_id1[:, None] < target_id1[None, :])
            )
            r11 = tl.sum(pred11.to(tl.int32), axis=0)
            tl.store(
                row_output + num_above + (r01 + r11),
                target_id1,
                mask=((r01 + r11) < topk_remain)
                & ((WARP_SIZE + tl.arange(0, WARP_SIZE)) < num_ties),
            )
        else:
            # TODO: adapt tie_handle and tie_handle_large in
            # https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/topk_histogram_4096.cuh
            # now use _per_row_cta_final_radix_select for 4-pass 8bit radix select
            # TIE_CAPACITY can differ from the scan mask width when TOPK is 2048.
            tie_mask = tl.arange(0, TIE_CAPACITY) < num_equal
            tie_ids = tl.load(s_tie_idx_ptr + tl.arange(0, TIE_CAPACITY), mask=tie_mask)
            tl.store(s_cache_ptr + tl.arange(0, TIE_CAPACITY), tie_ids, mask=tie_mask)
            tie_scores = tl.load(
                s_tie_score_ptr + tl.arange(0, TIE_CAPACITY), mask=tie_mask
            )
            tl.store(
                s_cache_ptr + TIE_CAPACITY + tl.arange(0, TIE_CAPACITY),
                tie_scores.to(tl.uint32, bitcast=True),
                mask=tie_mask,
            )
            _per_row_cta_final_radix_select(
                s_cache_ptr,  # hist_base_ptr
                row_output,  # s_out_indices_ptr
                s_equal_count_ptr,  # s_final_cnt_ptr
                s_counter_gt_ptr,  # s_found_topk_values_ptr,
                s_histogram_ptr,  # s_radix_count_ptr
                TOPK,
                BLOCK_SIZE,
                TIE_CAPACITY,  # FINAL_SORT_ITEMS,
                True,  # HAS_TLE
            )
    else:
        # TODO: call exact_topk_refine_registers first as
        # https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/topk_histogram_4096.cuh#L638
        _exact_topk_rescan(
            row_input,
            row_output,
            length,
            s_histogram_ptr,
            HIST_BINS,
            0,  # initial_prefix
            TOPK,  # initial_remaining
            0,  # START_ROUND
            0,  # FINAL_CANDIDATE_CAPACITY
            0,  # START_SHIFT_BIT
            0,  # START_DIGIT_BIT
            0,  # START_PREFIX_MASK
            TOPK,
            VEC_SIZE,
            BLOCK_SIZE,
        )


@triton.jit
def _histogram_4096_topk_wrapper(
    logits,
    output,
    seq_lens,
    stride,
    TOPK: tl.constexpr,
    VEC_SIZE: tl.constexpr,
    VECS_PER_THREAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0).to(tl.int64)
    length = tl.load(seq_lens + row_id)
    if length <= TOPK:
        row_output = output + row_id * TOPK
        ids = tl.arange(0, TOPK)
        tl.store(row_output + ids, tl.where(ids < length, ids, -1))
    elif length <= VEC_SIZE * VECS_PER_THREAD * BLOCK_SIZE:
        # Short path
        row_input = tl.multiple_of(logits + row_id * stride, VEC_SIZE * 4)  # float-n
        row_output = output + row_id * TOPK
        _histogram_4096_topk(
            row_input,
            row_output,
            length,
            TOPK,
            VEC_SIZE,
            BLOCK_SIZE,
            VECS_PER_THREAD,
        )
    else:
        # TODO: replace with non-short-path of filtered_topk_row in
        # https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/persistent_topk.cuh#L804
        _per_row_cta_topk_wrapper(
            logits,
            output,
            seq_lens,
            1,  # next_n
            stride,  # stride_xm
            1,  # stride_xn
            stride,  # vocab_size
            TOPK=TOPK,
            TOPKP=TOPK,
            BLOCK_SIZE=BLOCK_SIZE,
            USE_RADIX_FINAL=True,
            HAS_TLE=True,
            g_buf=None,
            g_buf_stride=0,
        )


def launch_histogram_4096_topk(
    logits,
    seq_lens,
    output,
    k,
    VECS_PER_THREAD,
    BLOCK_SIZE,
    NUM_WARPS,
):
    num_rows = logits.size(0)
    stride = logits.stride(0)
    vec_size = 1
    if stride % 4 == 0:
        vec_size = 4
    elif stride % 2 == 0:
        vec_size = 2

    _histogram_4096_topk_wrapper[(num_rows,)](
        logits,
        output,
        seq_lens,
        stride,
        k,
        VEC_SIZE=vec_size,
        VECS_PER_THREAD=VECS_PER_THREAD,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=NUM_WARPS,
    )


def launch_per_row_cta_topk(
    logits,
    seq_lens,
    output,
    k,
    BLOCK_SIZE,
    NUM_WARPS,
):
    num_rows = logits.size(0)
    stride = logits.stride(0)
    if HAS_TLE:
        g_buf = None
    else:
        # HIST_SIZE + TOPKP + RADIX_SIZE_FINAL + 5 < 8192
        g_buf = torch.empty([num_rows, 8192], dtype=torch.int32, device=logits.device)
    _per_row_cta_topk_wrapper[(num_rows,)](
        logits,
        output,
        seq_lens,
        1,  # next_n
        stride,  # stride_xm
        1,  # stride_xn
        stride,  # vocab_size
        TOPK=k,
        TOPKP=max(k, 2048),
        BLOCK_SIZE=BLOCK_SIZE,
        USE_RADIX_FINAL=True,
        HAS_TLE=HAS_TLE,
        g_buf=g_buf,
        g_buf_stride=8192,
        num_warps=NUM_WARPS,
    )


def launch_persistent_topk(
    logits,
    seq_lens,
    output,
    workspace,
    k,
    max_seq_len,
    num_sms,
    max_smem_per_block,
    max_threads_per_block,
    BLOCK_SIZE,
    NUM_WARPS,
    MAX_BUFFERED_ITEMS,
):
    num_rows = logits.size(0)
    stride = logits.stride(0)

    def get_smem_medium():
        # refer to _histogram_medium_topk
        HIST_BINS = 1024
        MEDIUM_HIST_BYTES = (HIST_BINS + 1) * 4  # 4100
        MEDIUM_SCALARS_BYTES = 5 * 4  # 20
        MEDIUM_HEADER_BYTES = (
            (MEDIUM_HIST_BYTES + MEDIUM_SCALARS_BYTES + 127) // 128 * 128
        )  # 4224
        return triton.next_power_of_2(MEDIUM_HEADER_BYTES // 4 + 2 * MAX_BUFFERED_ITEMS)

    SMEM_MEDIUM_QUAD_C = get_smem_medium()
    SMEM_MEDIUM = SMEM_MEDIUM_QUAD_C * 4

    if num_rows <= 4:
        effective_max_smem = min(max_smem_per_block, SMEM_MEDIUM)
    elif num_rows <= 8:
        effective_max_smem = min(max_smem_per_block, 48 * 1024)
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
    min_chunk = vec_size * BLOCK_SIZE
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

    needs_cooperative = max_seq_len > RADIX_THRESHOLD
    if not needs_cooperative:
        ctas_per_group = 1
    occupancy = max(1, max_threads_per_block // BLOCK_SIZE)  # 1
    hw_resident_cap = num_sms * occupancy
    max_resident_ctas = hw_resident_cap
    if needs_cooperative:
        headroom = num_sms if occupancy > 1 else 1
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
    histogram_bytes = RADIX * 3 * 4
    radix_row_state_bytes = histogram_bytes + 4 * 4
    assert workspace.size(0) >= num_groups * radix_row_state_bytes
    workspace[: (num_groups * radix_row_state_bytes)] = 0
    g_histogram_size = num_groups * histogram_bytes
    g_state_size = num_groups * 4 * 4
    g_histogram = (
        workspace[:g_histogram_size].view(torch.uint32).view(num_groups, 3, RADIX)
    )
    g_state = (
        workspace[g_histogram_size : g_histogram_size + g_state_size]
        .view(torch.int32)
        .view(num_groups, 4)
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
        BLOCK_SIZE=BLOCK_SIZE,
        MAX_BUFFERED_ITEMS=MAX_BUFFERED_ITEMS,
        SMEM_MEDIUM_QUAD_C=SMEM_MEDIUM_QUAD_C,
        num_warps=NUM_WARPS,
    )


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

    device = logits.device
    device_props = torch.cuda.get_device_properties(device.index)
    if not HAS_TLE:
        launch_per_row_cta_topk(
            logits,
            seq_lens,
            output,
            k,
            BLOCK_SIZE=512,
            NUM_WARPS=512 // device_props.warp_size,
        )
        return

    max_smem_per_block = device_props.shared_memory_per_block_optin
    sampled_min_len = (
        K_MIN_SAMPLED_LENGTH_K512 if k == 512 else K_MIN_SAMPLED_LENGTH_OTHER
    )
    if (
        num_rows > 32
        and max_seq_len >= sampled_min_len
        and max_smem_per_block >= SAMPLED_SMEM_BYTES
    ):
        _sampled_topk_kernel[(num_rows,)](
            logits,
            output,
            seq_lens,
            1,  # next_n
            stride,  # stride_xm
            1,  # stride_xn
            max_seq_len,  # max_length
            TOPK=k,
            TOPKP=max(k, 2048),
            BLOCK_SIZE=1024,
            VEC_SIZE=(16 if stride % 16 == 0 else (4 if stride % 4 == 0 else 1)),
            K_SAMPLE=K_SAMPLE,
            K_CAPACITY=K_CAPACITY,
            K_MIN_SAMPLED_LENGTH=sampled_min_len,
            HISTOGRAM_SIZE=4096,
            HAS_TLE=True,
            num_warps=1024 // device_props.warp_size,
        )
        return

    if num_rows > 32:
        if max_smem_per_block >= 167968:
            # nvidia
            launch_histogram_4096_topk(
                logits,
                seq_lens,
                output,
                k,
                VECS_PER_THREAD=8,
                BLOCK_SIZE=THREADS_PER_BLOCK,
                NUM_WARPS=THREADS_PER_BLOCK // device_props.warp_size,
            )
        elif max_smem_per_block >= 53280:
            # metax
            launch_histogram_4096_topk(
                logits,
                seq_lens,
                output,
                k,
                VECS_PER_THREAD=1,
                BLOCK_SIZE=THREADS_PER_BLOCK,
                NUM_WARPS=THREADS_PER_BLOCK // device_props.warp_size,
            )
        else:
            launch_per_row_cta_topk(
                logits,
                seq_lens,
                output,
                k,
                BLOCK_SIZE=512,
                NUM_WARPS=512 // device_props.warp_size,
            )
        return

    device = logits.device
    device_props = torch.cuda.get_device_properties(device.index)
    num_sms = device_props.multi_processor_count
    max_smem_per_block = device_props.shared_memory_per_block_optin
    max_buffer_items = 4096 if max_smem_per_block >= 149520 else 2048
    launch_persistent_topk(
        logits,
        seq_lens,
        output,
        workspace,
        k,
        max_seq_len,
        num_sms,
        max_smem_per_block,
        device_props.max_threads_per_block,
        BLOCK_SIZE=THREADS_PER_BLOCK,
        NUM_WARPS=THREADS_PER_BLOCK // device_props.warp_size,
        MAX_BUFFERED_ITEMS=max_buffer_items,
    )
