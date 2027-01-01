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

"""Triton top_k_per_row_prefill for DeepSeek V4 prefill-phase topk selection.

Implement based on file python/tutorials/tle/deepseek_v32/01-topk_selector.py from repo
https://github.com/flagos-ai/FlagTree.git, align with vLLM implementation.

"""

import logging
import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

_LAUNCH_GEOMETRY = None
TLE_TOP_K_PRIMITIVES = ("cumsum", "gpu.alloc", "gpu.local_ptr")


def _launch_geometry():
    """(warp_size, max_threads_per_block) for this device, cached."""
    global _LAUNCH_GEOMETRY
    if _LAUNCH_GEOMETRY is None:
        warp, maxt = 32, 1024
        try:
            props = runtime.torch_device_fn.get_device_properties(0)
            warp = getattr(props, "warp_size", 0) or 32
            maxt = getattr(props, "max_threads_per_block", 0) or 1024
        except Exception:  # noqa: BLE001 - never let detection break dispatch
            pass
        _LAUNCH_GEOMETRY = (warp, maxt)
    return _LAUNCH_GEOMETRY


def _num_warps(block_size):
    """Warps covering a BLOCK_SIZE-wide tile, divided by the real warp size.

    `block_size // 32` assumed 32-lane warps and failed every launch on 64-lane
    parts; this is an identity on 32-lane ones.
    """
    warp, maxt = _launch_geometry()
    return max(1, min(block_size // warp, maxt // warp))


if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle as tle_api

        HAS_TLE = bool(
            tle_api.is_tle_supported(TLE_TOP_K_PRIMITIVES)
            and runtime.device.vendor_name != "hygon"
        )
        if HAS_TLE:
            import triton.experimental.tle.language as tle
        else:
            tle = None
    except (ImportError, AttributeError):
        tle_api = None
        tle = None
        HAS_TLE = False
else:
    tle_api = None
    tle = None
    HAS_TLE = False


logger = logging.getLogger(__name__)

# Start of shared implementation code for top_k_per_row_decode and top_k_per_row_prefill


@dataclass(frozen=True)
class SamplingPolicy:
    """Measured, platform-provided knobs for the sampled Top-K route."""

    min_rows: int = 1
    min_vocab: int = 0
    max_top_k: int = 0
    candidate_floor: int = 2048
    candidate_factor: int = 2
    low_watermark_num: int = 1
    low_watermark_den: int = 1
    sample_stride: int = 16
    sample_tiles: int = 1
    sample_bins: int = 2048
    key_drop_bits: int = 5
    tiled_sample: bool = False
    large_top_k: int = 0
    large_top_k_min_vocab: int = 0


def candidate_capacity(policy, top_k):
    """Candidate buffer size shared by sampled paths."""
    return max(
        policy.candidate_floor,
        triton.next_power_of_2(policy.candidate_factor * top_k),
    )


def should_sample(policy, logits, num_rows, stride1, top_k):
    """Apply the common sampled-route contract; callers may add strict gates."""
    vocab_size = logits.shape[1]
    max_top_k = min(policy.max_top_k or vocab_size, vocab_size)
    if (
        logits.dim() != 2
        or logits.dtype != torch.float32
        or stride1 != 1
        or num_rows < policy.min_rows
        or vocab_size < policy.min_vocab
        or top_k <= 0
        or top_k > max_top_k
    ):
        return False
    if (
        policy.large_top_k
        and top_k >= policy.large_top_k
        and vocab_size < policy.large_top_k_min_vocab
    ):
        return False
    cap = candidate_capacity(policy, top_k)
    return cap // top_k >= 2


def sampling_target_rank(policy, top_k):
    """Target the geometric midpoint between TOPK and the candidate capacity."""
    cap = candidate_capacity(policy, top_k)
    return int(math.sqrt(top_k * cap))


SORTING_ALGORITHM_THRESHOLD = 12288
SPLIT_WORK_THRESHOLD = 200 * 1000
NUM_THREADS_PER_BLOCK = 512
NUM_THREADS_PER_BLOCK_MANY_ROWS = 256
MULTIPLE_ROWS_LAUNCH_THRESHOLD = 4096
MULTIPLE_BLOCKS_PER_ROW_CONFIG = 10
NUM_THREADS_PER_BLOCK_MERGE = 1024


NUM_FILNAL_ITEMS = 2048
NUM_BINS = 2048
RADIX_BITS_FINAL = 8
RADIX_SIZE_FINAL = 1 << RADIX_BITS_FINAL
RADIX_FINAL_PREFILL_VOCAB_THRESHOLD = 65536


def _use_radix_final_for_prefill(vocab_size):
    return vocab_size >= RADIX_FINAL_PREFILL_VOCAB_THRESHOLD


def _prefill_vec():
    return 1 if runtime.device.name == "musa" else 4


def _prefill_launch_config(
    num_rows,
    block_size=None,
    many_rows_block_size=None,
):
    """Use smaller CTAs for many rows to reduce block-wide serialization."""
    block_size = NUM_THREADS_PER_BLOCK if block_size is None else block_size
    many_rows_block_size = (
        NUM_THREADS_PER_BLOCK_MANY_ROWS
        if many_rows_block_size is None
        else many_rows_block_size
    )
    block_size = (
        many_rows_block_size
        if runtime.device.vendor_name == "nvidia"
        and num_rows >= MULTIPLE_ROWS_LAUNCH_THRESHOLD
        else block_size
    )
    return block_size, _num_warps(block_size)


@triton.jit
def _convert_to_uint32(x):
    bits = x.to(tl.uint32, bitcast=True)
    sign_mask = tl.full(bits.shape, 0x80000000, tl.uint32)
    sign_set = (bits & sign_mask) != 0
    inv = (~bits) & tl.full(bits.shape, 0x7FFFFFFF, tl.uint32)
    return tl.where(sign_set, bits, inv)


@triton.jit
def _extract_bin_idx(
    x,
    in_range,
    pattern,
    STEP: tl.constexpr,
    FIRST_STEP_DROP_BITS: tl.constexpr = 5,
):
    is_partial_match = in_range
    if STEP == 0:
        h = x.to(tl.float16)
        bits = h.to(tl.uint16, bitcast=True)
        sign_mask = tl.full(bits.shape, 0x8000, tl.uint16)
        sign_set = (bits & sign_mask) != 0
        inv = (~bits) & tl.full(bits.shape, 0x7FFF, tl.uint16)
        mapped = tl.where(sign_set, bits, inv)
        bin_idx = (mapped >> FIRST_STEP_DROP_BITS).to(tl.uint32)
    else:
        bits = _convert_to_uint32(x)
        if STEP == 1:
            bin_idx = bits >> 21
        elif STEP == 2:
            bin_idx = (bits >> 10) & 0x7FF
            is_partial_match &= ((bits ^ pattern) >> 21) == 0
        elif STEP == 3:
            bin_idx = bits & 0x3FF
            is_partial_match &= ((bits ^ pattern) >> 10) == 0
    return bin_idx, is_partial_match


@triton.jit
def _convert_to_trt_uint16_hi11(x):
    h = x.to(tl.float16)
    bits = h.to(tl.uint16, bitcast=True)
    sign_mask = tl.full(bits.shape, 0x8000, tl.uint16)
    sign_set = (bits & sign_mask) != 0
    inv = (~bits) & tl.full(bits.shape, 0x7FFF, tl.uint16)
    mapped = tl.where(sign_set, bits, inv)
    return (mapped >> 5).to(tl.int32)


@triton.jit
def _distribute_to_bins(
    logits,
    in_range,
    ones,
    logit_pattern,
    s_histogram_ptr,
    STEP: tl.constexpr,
    FIRST_STEP_DROP_BITS: tl.constexpr = 5,
):
    bin_idx, is_partial_match = _extract_bin_idx(
        logits,
        in_range,
        logit_pattern,
        STEP=STEP,
        FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
    )
    tl.atomic_add(
        s_histogram_ptr + bin_idx,
        ones,
        mask=is_partial_match,
        sem="relaxed",
        scope="cta",
    )


@triton.jit
def _process_bins(
    logits,
    in_range,
    ones,
    offs,  # row_start based
    found_topk_values_ptrs,
    final_cnt_ptrs,
    logit_pattern,
    threshold_bin_idx,
    write_directly,
    use_final,
    row_start,
    indices_ptr,
    s_histogram_ptr,
    s_final_logits_ptr,
    s_out_indices_ptr,
    s_out_logits_ptr,
    STEP: tl.constexpr,
    TOPK: tl.constexpr,
    MULTIPLE_BLOCKS_PER_ROW: tl.constexpr,
    MERGE_BLOCKS: tl.constexpr,
    FIRST_STEP_DROP_BITS: tl.constexpr = 5,
    NUM_FINAL_ITEMS: tl.constexpr = NUM_FILNAL_ITEMS,
):
    bin_idx, is_partial_match = _extract_bin_idx(
        logits,
        in_range,
        logit_pattern,
        STEP=STEP,
        FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
    )
    take_lt = is_partial_match & (bin_idx < threshold_bin_idx) & write_directly
    out_pos_lt = tl.atomic_add(
        found_topk_values_ptrs,
        ones,
        mask=take_lt,
        sem="relaxed",
        scope="cta",
    )
    if MERGE_BLOCKS:
        indices = tl.load(
            indices_ptr + offs,
            mask=take_lt,
        )
        tl.store(
            s_out_indices_ptr + out_pos_lt,
            indices,
            mask=take_lt,
        )
    elif MULTIPLE_BLOCKS_PER_ROW:
        tl.store(
            s_out_indices_ptr + out_pos_lt,
            (offs + row_start).to(tl.int32),
            mask=take_lt,
        )
        tl.store(
            s_out_logits_ptr + out_pos_lt,
            logits,
            mask=take_lt,
        )
    else:
        tl.store(
            s_out_indices_ptr + out_pos_lt,
            offs.to(tl.int32),
            mask=take_lt,
        )

    if STEP < 3:
        if use_final:
            take_eq_final = is_partial_match & (bin_idx == threshold_bin_idx)
            final_pos = tl.atomic_add(
                final_cnt_ptrs,
                ones,
                mask=take_eq_final,
                sem="relaxed",
                scope="cta",
            )
            tl.store(
                s_final_logits_ptr + final_pos,
                logits,
                mask=take_eq_final & (final_pos < NUM_FINAL_ITEMS),
            )
            # s_histogram_ptr being used for indices in final sort
            if MERGE_BLOCKS:
                indices = tl.load(
                    indices_ptr + offs,
                    mask=take_eq_final & (final_pos < NUM_FINAL_ITEMS),
                )
                tl.store(
                    s_histogram_ptr + final_pos,
                    indices,
                    mask=take_eq_final & (final_pos < NUM_FINAL_ITEMS),
                )
            elif MULTIPLE_BLOCKS_PER_ROW:
                tl.store(
                    s_histogram_ptr + final_pos,
                    (offs + row_start).to(tl.int32),
                    mask=take_eq_final & (final_pos < NUM_FINAL_ITEMS),
                )
            else:
                tl.store(
                    s_histogram_ptr + final_pos,
                    offs.to(tl.int32),
                    mask=take_eq_final & (final_pos < NUM_FINAL_ITEMS),
                )
    else:
        take_eq = is_partial_match & (bin_idx == threshold_bin_idx)
        # s_histogram_ptr being used for exclude prefix sum
        out_pos_eq = tl.atomic_add(
            s_histogram_ptr + bin_idx,
            ones,
            mask=take_eq,
            sem="relaxed",
            scope="cta",
        )
        if MERGE_BLOCKS:
            indices = tl.load(
                indices_ptr + offs,
                mask=take_eq & (out_pos_eq < TOPK),
            )
            tl.store(
                s_out_indices_ptr + out_pos_eq,
                indices,
                mask=take_eq & (out_pos_eq < TOPK),
            )
        elif MULTIPLE_BLOCKS_PER_ROW:
            tl.store(
                s_out_indices_ptr + out_pos_eq,
                (offs + row_start).to(tl.int32),
                mask=take_eq & (out_pos_eq < TOPK),
            )
            tl.store(
                s_out_logits_ptr + out_pos_eq,
                logits,
                mask=take_eq & (out_pos_eq < TOPK),
            )
        else:
            tl.store(
                s_out_indices_ptr + out_pos_eq,
                offs.to(tl.int32),
                mask=take_eq & (out_pos_eq < TOPK),
            )


@triton.jit
def _process_histogram_step(
    logits_ptr,
    row_start,
    row_end,
    stride1,
    vocab_size,
    skip_elems,
    indices_ptr,
    logit_pattern,
    threshold_bin_idx,
    assume_aligned,
    s_histogram_ptr,
    s_final_logits_ptr,
    s_final_cnt_ptr,
    s_threshold_bin_idx_ptr,
    s_final_bin_size_ptr,
    s_found_topk_values_ptr,
    s_out_indices_ptr,
    s_out_logits_ptr,
    STEP: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_FINAL_ITEMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_TLE: tl.constexpr,
    MULTIPLE_BLOCKS_PER_ROW: tl.constexpr,
    MERGE_BLOCKS: tl.constexpr,
    VEC: tl.constexpr,
    THRESHOLD_SCAN_SIZE: tl.constexpr,
    FIRST_STEP_DROP_BITS: tl.constexpr,
    HIST_VEC: tl.constexpr = 0,
):
    RADIX11_SIZE: tl.constexpr = 2048
    RADIX11_MASK: tl.constexpr = 0x7FF
    RADIX10_SIZE: tl.constexpr = 1024
    FIRST_STEP_SIZE: tl.constexpr = 1 << (16 - FIRST_STEP_DROP_BITS)

    lane = tl.arange(0, BLOCK_SIZE)
    scan_lane = tl.arange(0, THRESHOLD_SCAN_SIZE)
    scan_zeros = tl.zeros([THRESHOLD_SCAN_SIZE], dtype=tl.int32)
    HIST_VEC_SIZE: tl.constexpr = VEC if HIST_VEC == 0 else HIST_VEC
    hist_vec = tl.arange(0, HIST_VEC_SIZE)
    hist_ones_vec_2d = tl.full([BLOCK_SIZE, HIST_VEC_SIZE], 1, tl.int32)
    vec = tl.arange(0, VEC)
    ones = tl.full([BLOCK_SIZE], 1, tl.int32)
    ones_vec_2d = tl.full([BLOCK_SIZE, VEC], 1, tl.int32)
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    zeros_vec_2d = tl.zeros([BLOCK_SIZE, VEC], dtype=tl.int32)

    threshold_rounds: tl.constexpr = (
        RADIX10_SIZE // THRESHOLD_SCAN_SIZE
        if STEP == 3
        else (
            FIRST_STEP_SIZE // THRESHOLD_SCAN_SIZE
            if STEP == 0
            else RADIX11_SIZE // THRESHOLD_SCAN_SIZE
        )
    )
    if THRESHOLD_SCAN_SIZE != BLOCK_SIZE:
        all_bins = tl.arange(0, RADIX11_SIZE)
        tl.store(s_histogram_ptr + all_bins, 0)
    else:
        for clear_round in tl.static_range(0, threshold_rounds):
            clear_bins = clear_round * THRESHOLD_SCAN_SIZE + scan_lane
            tl.store(s_histogram_ptr + clear_bins, 0)
    tl.debug_barrier()

    if STEP == 2:
        logit_pattern = (threshold_bin_idx.to(tl.uint32) & RADIX11_MASK) << 21
    elif STEP == 3:
        logit_pattern |= (threshold_bin_idx.to(tl.uint32) & RADIX11_MASK) << 10

    if assume_aligned:
        n_tiles = tl.cdiv(vocab_size, BLOCK_SIZE)
        n_vec_full = vocab_size // (BLOCK_SIZE * HIST_VEC_SIZE)
        rem_tiles = (vocab_size - n_vec_full * BLOCK_SIZE * HIST_VEC_SIZE) // BLOCK_SIZE
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * HIST_VEC_SIZE + lane * HIST_VEC_SIZE
            offs = base[:, None] + hist_vec[None, :]
            x_vec = tl.load(logits_ptr + offs)
            _distribute_to_bins(
                x_vec,
                True,
                hist_ones_vec_2d,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * HIST_VEC_SIZE + t) * BLOCK_SIZE + lane
            x = tl.load(logits_ptr + offs)
            _distribute_to_bins(
                x,
                True,
                ones,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
    elif (stride1 == 1) & (
        (HIST_VEC_SIZE == VEC) | (((row_start + skip_elems) % HIST_VEC_SIZE) == 0)
    ):
        aligned_row_ptr = tl.multiple_of(
            logits_ptr + row_start + skip_elems,
            HIST_VEC_SIZE * 4,
        )
        row_len = row_end - row_start - skip_elems
        n_vec_full = row_len // (BLOCK_SIZE * HIST_VEC_SIZE)
        rem_tiles = (row_len - n_vec_full * BLOCK_SIZE * HIST_VEC_SIZE) // BLOCK_SIZE
        rem_elems = row_len % BLOCK_SIZE
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * HIST_VEC_SIZE + lane * HIST_VEC_SIZE
            offs = base[:, None] + hist_vec[None, :]
            x_vec = tl.load(aligned_row_ptr + offs)
            _distribute_to_bins(
                x_vec,
                True,
                hist_ones_vec_2d,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * HIST_VEC_SIZE + t) * BLOCK_SIZE + lane
            x = tl.load(aligned_row_ptr + offs)
            _distribute_to_bins(
                x,
                True,
                ones,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
        if skip_elems > 0:
            offs = lane
            in_range = lane < skip_elems
            x = tl.load(
                logits_ptr + row_start + offs, mask=in_range, other=float("-inf")
            )
            _distribute_to_bins(
                x,
                in_range,
                ones,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
        if rem_elems > 0:
            offs = (n_vec_full * HIST_VEC_SIZE + rem_tiles) * BLOCK_SIZE + lane
            in_range = lane < rem_elems
            x = tl.load(aligned_row_ptr + offs, mask=in_range, other=float("-inf"))
            _distribute_to_bins(
                x,
                in_range,
                ones,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
    else:
        row_len = row_end - row_start
        n_tiles = tl.cdiv(row_len, BLOCK_SIZE)
        for t in tl.range(0, n_tiles):
            offs = t * BLOCK_SIZE + lane
            in_range = offs < row_len
            x = tl.load(
                logits_ptr + (row_start + offs) * stride1,
                mask=in_range,
                other=float("-inf"),
            )
            _distribute_to_bins(
                x,
                in_range,
                ones,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
    last_value = tl.load(s_found_topk_values_ptr)
    tl.debug_barrier()

    threshold_bin_ptrs = s_threshold_bin_idx_ptr + scan_zeros
    final_bin_size_ptrs = s_final_bin_size_ptr + scan_zeros
    threshold_found = tl.full((), False, dtype=tl.int1)
    for round_idx in tl.static_range(0, threshold_rounds):
        if not threshold_found:
            bins = round_idx * THRESHOLD_SCAN_SIZE + scan_lane
            counts = tl.load(s_histogram_ptr + bins)
            if HAS_TLE:
                prefix_sum, counts_total = tle.cumsum(
                    counts,
                    axis=0,
                    reverse=False,
                )
            else:
                counts_total = tl.sum(counts)
                prefix_sum = counts_total - tl.cumsum(counts, axis=0, reverse=True)
            prefix_sum = prefix_sum + last_value
            total_sum = last_value + counts_total
            next_prefix_sum = prefix_sum + counts
            threshold_mask = (prefix_sum < TOPK) & (next_prefix_sum >= TOPK)
            threshold_bin = bins
            threshold_bin_size = next_prefix_sum - prefix_sum
            if STEP == 3:
                tl.store(s_histogram_ptr + bins, prefix_sum)
            tl.store(threshold_bin_ptrs, threshold_bin, mask=threshold_mask)
            tl.store(final_bin_size_ptrs, threshold_bin_size, mask=threshold_mask)
            found_round = tl.reduce_or(threshold_mask, axis=0)
            threshold_found = found_round
            last_value = total_sum

    tl.debug_barrier()
    threshold_bin_idx = tl.load(s_threshold_bin_idx_ptr)
    final_bin_size = tl.load(s_final_bin_size_ptr)
    use_final = final_bin_size <= NUM_FINAL_ITEMS
    write_directly = ((STEP == 0) & (final_bin_size <= NUM_FINAL_ITEMS)) | (STEP >= 1)

    found_ptrs = s_found_topk_values_ptr + zeros
    final_cnt_ptrs = s_final_cnt_ptr + zeros
    if assume_aligned:
        found_ptrs_vec_2d = s_found_topk_values_ptr + zeros_vec_2d
        final_cnt_ptrs_vec_2d = s_final_cnt_ptr + zeros_vec_2d
        n_tiles = tl.cdiv(vocab_size, BLOCK_SIZE)
        n_vec_full = vocab_size // (BLOCK_SIZE * VEC)
        rem_tiles = (vocab_size - n_vec_full * BLOCK_SIZE * VEC) // BLOCK_SIZE
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC + lane * VEC
            offs = base[:, None] + vec[None, :]
            x_vec = tl.load(logits_ptr + offs)
            _process_bins(
                x_vec,
                True,
                ones_vec_2d,
                offs,
                found_ptrs_vec_2d,
                final_cnt_ptrs_vec_2d,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                use_final,
                row_start,
                indices_ptr,
                s_histogram_ptr,
                s_final_logits_ptr,
                s_out_indices_ptr,
                s_out_logits_ptr,
                STEP=STEP,
                TOPK=TOPK,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC + t) * BLOCK_SIZE + lane
            x = tl.load(logits_ptr + offs)
            _process_bins(
                x,
                True,
                ones,
                offs,
                found_ptrs,
                final_cnt_ptrs,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                use_final,
                row_start,
                indices_ptr,
                s_histogram_ptr,
                s_final_logits_ptr,
                s_out_indices_ptr,
                s_out_logits_ptr,
                STEP=STEP,
                TOPK=TOPK,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
    elif stride1 == 1:
        found_ptrs_vec_2d = s_found_topk_values_ptr + zeros_vec_2d
        final_cnt_ptrs_vec_2d = s_final_cnt_ptr + zeros_vec_2d
        aligned_row_ptr = tl.multiple_of(logits_ptr + row_start + skip_elems, VEC * 4)
        row_len = row_end - row_start - skip_elems
        n_vec_full = row_len // (BLOCK_SIZE * VEC)
        rem_tiles = (row_len - n_vec_full * BLOCK_SIZE * VEC) // BLOCK_SIZE
        rem_elems = row_len % BLOCK_SIZE
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC + lane * VEC
            offs = base[:, None] + vec[None, :]
            x_vec = tl.load(aligned_row_ptr + offs)
            _process_bins(
                x_vec,
                True,
                ones_vec_2d,
                offs + skip_elems,
                found_ptrs_vec_2d,
                final_cnt_ptrs_vec_2d,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                use_final,
                row_start,
                indices_ptr,
                s_histogram_ptr,
                s_final_logits_ptr,
                s_out_indices_ptr,
                s_out_logits_ptr,
                STEP=STEP,
                TOPK=TOPK,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC + t) * BLOCK_SIZE + lane
            x = tl.load(aligned_row_ptr + offs)
            _process_bins(
                x,
                True,
                ones,
                offs + skip_elems,
                found_ptrs,
                final_cnt_ptrs,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                use_final,
                row_start,
                indices_ptr,
                s_histogram_ptr,
                s_final_logits_ptr,
                s_out_indices_ptr,
                s_out_logits_ptr,
                STEP=STEP,
                TOPK=TOPK,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
        if skip_elems > 0:
            offs = lane
            in_range = lane < skip_elems
            x = tl.load(
                logits_ptr + row_start + offs, mask=in_range, other=float("-inf")
            )
            _process_bins(
                x,
                in_range,
                ones,
                offs,
                found_ptrs,
                final_cnt_ptrs,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                use_final,
                row_start,
                indices_ptr,
                s_histogram_ptr,
                s_final_logits_ptr,
                s_out_indices_ptr,
                s_out_logits_ptr,
                STEP=STEP,
                TOPK=TOPK,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
        if rem_elems > 0:
            offs = (n_vec_full * VEC + rem_tiles) * BLOCK_SIZE + lane
            in_range = lane < rem_elems
            x = tl.load(aligned_row_ptr + offs, mask=in_range, other=float("-inf"))
            _process_bins(
                x,
                in_range,
                ones,
                offs + skip_elems,
                found_ptrs,
                final_cnt_ptrs,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                use_final,
                row_start,
                indices_ptr,
                s_histogram_ptr,
                s_final_logits_ptr,
                s_out_indices_ptr,
                s_out_logits_ptr,
                STEP=STEP,
                TOPK=TOPK,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
    else:
        row_len = row_end - row_start
        n_tiles = tl.cdiv(row_len, BLOCK_SIZE)
        for t in tl.range(0, n_tiles):
            offs = t * BLOCK_SIZE + lane
            in_range = offs < row_len
            x = tl.load(
                logits_ptr + (row_start + offs) * stride1,
                mask=in_range,
                other=float("-inf"),
            )
            _process_bins(
                x,
                in_range,
                ones,
                offs,
                found_ptrs,
                final_cnt_ptrs,
                logit_pattern,
                threshold_bin_idx,
                write_directly,
                use_final,
                row_start,
                indices_ptr,
                s_histogram_ptr,
                s_final_logits_ptr,
                s_out_indices_ptr,
                s_out_logits_ptr,
                STEP=STEP,
                TOPK=TOPK,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
            )
    tl.debug_barrier()
    return final_bin_size > NUM_FINAL_ITEMS, logit_pattern, threshold_bin_idx


@triton.jit
def _final_select_radix(
    s_histogram_ptr,
    s_final_logits_ptr,
    s_final_cnt_ptr,
    s_found_topk_values_ptr,
    s_out_indices_ptr,
    s_out_logits_ptr,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MULTIPLE_BLOCKS_PER_ROW: tl.constexpr,
    NUM_FINAL_ITEMS: tl.constexpr,
    radix_scratch=None,
):
    RADIX_BITS_FINAL: tl.constexpr = 8
    RADIX_SIZE_FINAL: tl.constexpr = 1 << RADIX_BITS_FINAL
    RADIX_MASK_FINAL: tl.constexpr = RADIX_SIZE_FINAL - 1
    DIGIT_START: tl.constexpr = 32 - RADIX_BITS_FINAL

    lane = tl.arange(0, BLOCK_SIZE)
    ones = tl.full([BLOCK_SIZE], 1, tl.int32)
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    bins = tl.arange(0, RADIX_SIZE_FINAL)

    if radix_scratch is None:
        s_radix_counts = tle.gpu.alloc(
            [RADIX_SIZE_FINAL],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        s_radix_count_ptr = tle.gpu.local_ptr(s_radix_counts, (0,))
    else:
        s_radix_count_ptr = radix_scratch
    radix_count_vec_ptr = s_radix_count_ptr + bins
    base_idx = tl.load(s_found_topk_values_ptr)
    final_cnt = tl.minimum(tl.load(s_final_cnt_ptr), NUM_FINAL_ITEMS)
    remain = tl.minimum(TOPK - base_idx, final_cnt)
    tl.debug_barrier()

    if remain > 0:
        desired = tl.zeros((), dtype=tl.uint32)
        desired_mask = tl.zeros((), dtype=tl.uint32)
        k_to_find = remain + 1

        for digit_pos in tl.static_range(DIGIT_START, -1, -RADIX_BITS_FINAL):
            if k_to_find > 1:
                tl.store(s_radix_count_ptr + lane, 0, mask=lane < RADIX_SIZE_FINAL)
                tl.debug_barrier()

                cnt_tiles = tl.cdiv(final_cnt, BLOCK_SIZE)
                for t in tl.range(0, cnt_tiles):
                    pos = t * BLOCK_SIZE + lane
                    valid = pos < final_cnt
                    x = tl.load(
                        s_final_logits_ptr + pos,
                        mask=valid,
                        other=0,
                    )
                    key = _convert_to_uint32(x)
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
                prefix_sum, _ = tle.cumsum(counts, axis=0, reverse=False)
                next_prefix_sum = prefix_sum + counts
                threshold_mask = (prefix_sum < k_to_find) & (
                    next_prefix_sum >= k_to_find
                )
                threshold_init = tl.full((), RADIX_SIZE_FINAL, dtype=tl.int32)
                threshold_bin = tl.min(
                    tl.where(threshold_mask, bins, threshold_init), axis=0
                ).to(tl.int32)
                threshold_bin = tl.where(
                    threshold_bin == RADIX_SIZE_FINAL,
                    RADIX_SIZE_FINAL - 1,
                    threshold_bin,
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
            idx = tl.load(s_histogram_ptr + pos, mask=valid, other=0)
            x = tl.load(
                s_final_logits_ptr + pos,
                mask=valid,
                other=0,
            )
            key = _convert_to_uint32(x)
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
            if MULTIPLE_BLOCKS_PER_ROW:
                tl.store(
                    s_out_logits_ptr + out_pos_gt,
                    x,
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
                    idx = tl.load(s_histogram_ptr + pos, mask=valid, other=0)
                    x = tl.load(
                        s_final_logits_ptr + pos,
                        mask=valid,
                        other=0,
                    )
                    key = _convert_to_uint32(x)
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
                    if MULTIPLE_BLOCKS_PER_ROW:
                        tl.store(
                            s_out_logits_ptr + out_pos_eq,
                            x,
                            mask=take_eq & (out_pos_eq < TOPK),
                        )
        tl.debug_barrier()


FINAL_SELECT_RANK = tl.constexpr(0)
FINAL_SELECT_RADIX = tl.constexpr(1)


@triton.jit
def _final_select_rank(
    s_histogram_ptr,
    s_final_logits_ptr,
    s_final_cnt_ptr,
    s_found_topk_values_ptr,
    s_out_indices_ptr,
    s_out_logits_ptr,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MULTIPLE_BLOCKS_PER_ROW: tl.constexpr,
    NUM_FINAL_ITEMS: tl.constexpr,
):
    """Exact candidate selection for backends where radix selection loses."""
    lane = tl.arange(0, BLOCK_SIZE)
    base_idx = tl.load(s_found_topk_values_ptr)
    final_cnt = tl.minimum(tl.load(s_final_cnt_ptr), NUM_FINAL_ITEMS)
    sort_chunks = tl.cdiv(final_cnt, BLOCK_SIZE)
    for sort_chunk in tl.range(0, sort_chunks):
        pos = sort_chunk * BLOCK_SIZE + lane
        valid = pos < final_cnt
        logit_i = tl.load(s_final_logits_ptr + pos, mask=valid, other=0)
        out_rank = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
        for j in tl.range(0, final_cnt):
            logit_j = tl.load(s_final_logits_ptr + j)
            better = (logit_i < logit_j) | ((logit_i == logit_j) & (pos < j))
            out_rank = out_rank + (valid & better).to(tl.int32)
        dst_pos = base_idx + out_rank
        take = valid & (dst_pos < TOPK)
        idx_i = tl.load(s_histogram_ptr + pos, mask=take, other=0)
        tl.store(s_out_indices_ptr + dst_pos, idx_i, mask=take)
        if MULTIPLE_BLOCKS_PER_ROW:
            tl.store(s_out_logits_ptr + dst_pos, logit_i, mask=take)
    tl.debug_barrier()


@triton.jit
def _top_k_per_row_job(
    logits_ptr,
    out_indices_ptr,
    row_start,
    row_end,
    stride1,
    vocab_size,
    skip_elems,
    out_logits_ptr,
    indices_ptr,
    s_histogram_ptr,
    s_final_logits_ptr,
    s_final_cnt_ptr,
    s_threshold_bin_idx_ptr,
    s_final_bin_size_ptr,
    s_found_topk_values_ptr,
    s_out_indices_ptr,
    s_out_logits_ptr,
    TOPK: tl.constexpr,
    NUM_FINAL_ITEMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_RADIX_FINAL: tl.constexpr,
    HAS_TLE: tl.constexpr,
    MULTIPLE_BLOCKS_PER_ROW: tl.constexpr,
    MERGE_BLOCKS: tl.constexpr,
    VEC: tl.constexpr,
    FINAL_SELECT_MODE: tl.constexpr = FINAL_SELECT_RADIX,
    THRESHOLD_SCAN_SIZE: tl.constexpr = 0,
    FIRST_STEP_DROP_BITS: tl.constexpr = 5,
    HIST_VEC: tl.constexpr = 0,
):
    assume_aligned = (
        (row_start == 0)
        & (row_end == vocab_size)
        & (stride1 == 1)
        & ((vocab_size % BLOCK_SIZE) == 0)
    )
    if assume_aligned:
        tl.assume(row_start == 0)
        tl.assume(row_end == vocab_size)
        tl.assume(stride1 == 1)
        vocab_size = tl.multiple_of(vocab_size, BLOCK_SIZE)
    elif stride1 == 1:
        tl.assume(stride1 == 1)

    lane = tl.arange(0, BLOCK_SIZE)
    row_len = row_end - row_start
    if row_len <= TOPK:
        chunks: tl.constexpr = (TOPK + BLOCK_SIZE - 1) // BLOCK_SIZE
        for chunk_idx in tl.range(0, chunks):
            pos = chunk_idx * BLOCK_SIZE + lane
            take_row = pos < row_len
            if MULTIPLE_BLOCKS_PER_ROW:
                tl.store(
                    out_indices_ptr + pos,
                    (pos + row_start).to(tl.int32),
                    mask=take_row,
                )
                logits = tl.load(logits_ptr + pos + row_start, mask=take_row)
                tl.store(out_logits_ptr + pos, logits, mask=take_row)
            else:
                tl.store(
                    out_indices_ptr + pos,
                    pos.to(tl.int32),
                    mask=take_row,
                )
            take_pad = (pos >= row_len) & (pos < TOPK)
            tl.store(out_indices_ptr + pos, -1, mask=take_pad)
            if MULTIPLE_BLOCKS_PER_ROW:
                tl.store(out_logits_ptr + pos, float("-inf"), mask=take_pad)
        return
    tl.store(s_final_cnt_ptr, 0)
    tl.store(s_found_topk_values_ptr, 0)
    tl.debug_barrier()
    logit_pattern = tl.zeros((), dtype=tl.uint32)
    continue_to_next_step = tl.full((), True, dtype=tl.int1)
    threshold_bin_idx = tl.full((), -1, dtype=tl.int32)
    for step_idx in tl.static_range(0, 4):
        if continue_to_next_step:
            (
                continue_to_next_step,
                logit_pattern,
                threshold_bin_idx,
            ) = _process_histogram_step(
                logits_ptr,
                row_start,
                row_end,
                stride1,
                vocab_size,
                skip_elems,
                indices_ptr,
                logit_pattern,
                threshold_bin_idx,
                assume_aligned,
                s_histogram_ptr,
                s_final_logits_ptr,
                s_final_cnt_ptr,
                s_threshold_bin_idx_ptr,
                s_final_bin_size_ptr,
                s_found_topk_values_ptr,
                s_out_indices_ptr,
                s_out_logits_ptr,
                STEP=step_idx,
                TOPK=TOPK,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                BLOCK_SIZE=BLOCK_SIZE,
                HAS_TLE=HAS_TLE,
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                VEC=VEC,
                THRESHOLD_SCAN_SIZE=(
                    BLOCK_SIZE if THRESHOLD_SCAN_SIZE == 0 else THRESHOLD_SCAN_SIZE
                ),
                FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
                HIST_VEC=HIST_VEC,
            )

    if not continue_to_next_step:
        if USE_RADIX_FINAL and HAS_TLE:
            if FINAL_SELECT_MODE == FINAL_SELECT_RADIX:
                _final_select_radix(
                    s_histogram_ptr,
                    s_final_logits_ptr,
                    s_final_cnt_ptr,
                    s_found_topk_values_ptr,
                    s_out_indices_ptr,
                    s_out_logits_ptr,
                    TOPK=TOPK,
                    BLOCK_SIZE=BLOCK_SIZE,
                    MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                    NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                )
            else:
                _final_select_rank(
                    s_histogram_ptr,
                    s_final_logits_ptr,
                    s_final_cnt_ptr,
                    s_found_topk_values_ptr,
                    s_out_indices_ptr,
                    s_out_logits_ptr,
                    TOPK=TOPK,
                    BLOCK_SIZE=BLOCK_SIZE,
                    MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                    NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                )
        else:
            base_idx = tl.load(s_found_topk_values_ptr)
            # Guard against stale/oversized counts to avoid out-of-bounds accesses
            # in the shared-memory final buffers.
            final_cnt = tl.minimum(tl.load(s_final_cnt_ptr), NUM_FINAL_ITEMS)
            sort_chunks = tl.cdiv(final_cnt, BLOCK_SIZE)
            for sort_chunk in tl.range(0, sort_chunks):
                pos = sort_chunk * BLOCK_SIZE + lane
                valid = pos < final_cnt
                logit_i = tl.load(
                    s_final_logits_ptr + pos,
                    mask=valid,
                    other=0,
                )
                out_rank = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
                for j in tl.range(0, final_cnt):
                    logit_j = tl.load(s_final_logits_ptr + j)
                    better = (logit_i < logit_j) | ((logit_i == logit_j) & (pos < j))
                    out_rank = out_rank + (valid & better).to(tl.int32)
                dst_pos = base_idx + out_rank
                take = valid & (dst_pos < TOPK)
                idx_i = tl.load(
                    s_histogram_ptr + pos,
                    mask=take,
                    other=0,
                )
                tl.store(s_out_indices_ptr + dst_pos, idx_i, mask=take)
                if MULTIPLE_BLOCKS_PER_ROW:
                    tl.store(s_out_logits_ptr + dst_pos, logit_i, mask=take)
            tl.debug_barrier()

    # out_indices_ptr is identical to s_out_indices_ptr for non-tle
    if HAS_TLE:
        flush_chunks: tl.constexpr = (TOPK + BLOCK_SIZE - 1) // BLOCK_SIZE
        for flush_chunk in tl.static_range(flush_chunks):
            pos = flush_chunk * BLOCK_SIZE + lane
            mask = pos < TOPK
            out_vals = tl.load(s_out_indices_ptr + pos, mask=mask, other=-1)
            tl.store(out_indices_ptr + pos, out_vals, mask=mask)
            if MULTIPLE_BLOCKS_PER_ROW:
                split_logits = tl.load(
                    s_out_logits_ptr + pos, mask=mask, other=float("-inf")
                )
                tl.store(out_logits_ptr + pos, split_logits, mask=mask)


# End of shared implementation code for top_k_per_row_decode and top_k_per_row_prefill


@triton.jit
def tle_top_k_per_row_prefill(
    logits_ptr,
    out_indices_ptr,
    row_starts,
    row_ends,
    stride0,
    stride1,
    vocab_size,
    TOPK: tl.constexpr,
    TOPKP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_RADIX_FINAL: tl.constexpr,
    ROW_OFFSET: tl.constexpr,
    VEC: tl.constexpr,
    NUM_FINAL_ITEMS: tl.constexpr = NUM_FILNAL_ITEMS,
    FINAL_SELECT_MODE: tl.constexpr = FINAL_SELECT_RADIX,
    THRESHOLD_SCAN_SIZE: tl.constexpr = 0,
    FIRST_STEP_DROP_BITS: tl.constexpr = 5,
    HIST_VEC: tl.constexpr = 0,
):
    NUM_BINS: tl.constexpr = 2048

    row_id = tl.program_id(0) + ROW_OFFSET
    row_start = tl.load(row_starts + row_id)
    row_end = tl.load(row_ends + row_id)
    logits_ptr += row_id * stride0
    # float4 align
    x_off_mod = (row_id * stride0 + row_start) % VEC
    skip_elems = 0 if x_off_mod == 0 else VEC - x_off_mod
    out_indices_ptr += row_id * TOPK

    # used for histogram, indices in final sort and exclude prefix_sum
    s_histogram = tle.gpu.alloc(
        [NUM_BINS],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_final_logits = tle.gpu.alloc(
        [NUM_FINAL_ITEMS],
        dtype=tl.float32,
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
    s_histogram_ptr = tle.gpu.local_ptr(s_histogram, (0,))
    s_final_logits_ptr = tle.gpu.local_ptr(s_final_logits, (0,))
    s_out_indices_ptr = tle.gpu.local_ptr(s_out_indices, (0,))
    s_final_cnt_ptr = tle.gpu.local_ptr(s_final_cnt, (0,))
    s_threshold_bin_idx_ptr = tle.gpu.local_ptr(s_threshold_bin_idx, (0,))
    s_final_bin_size_ptr = tle.gpu.local_ptr(s_final_bin_size, (0,))
    s_found_topk_values_ptr = tle.gpu.local_ptr(s_found_topk_values, (0,))

    _top_k_per_row_job(
        logits_ptr,
        out_indices_ptr,
        row_start,
        row_end,
        stride1,
        vocab_size,
        skip_elems,
        None,
        None,
        s_histogram_ptr,
        s_final_logits_ptr,
        s_final_cnt_ptr,
        s_threshold_bin_idx_ptr,
        s_final_bin_size_ptr,
        s_found_topk_values_ptr,
        s_out_indices_ptr,
        None,
        TOPK=TOPK,
        NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
        BLOCK_SIZE=BLOCK_SIZE,
        USE_RADIX_FINAL=USE_RADIX_FINAL,
        HAS_TLE=True,
        MULTIPLE_BLOCKS_PER_ROW=False,
        MERGE_BLOCKS=False,
        VEC=VEC,
        FINAL_SELECT_MODE=FINAL_SELECT_MODE,
        THRESHOLD_SCAN_SIZE=(
            BLOCK_SIZE if THRESHOLD_SCAN_SIZE == 0 else THRESHOLD_SCAN_SIZE
        ),
        FIRST_STEP_DROP_BITS=FIRST_STEP_DROP_BITS,
        HIST_VEC=HIST_VEC,
    )


@triton.jit
def non_tle_top_k_per_row_prefill(
    logits_ptr,
    out_indices_ptr,
    row_starts,
    row_ends,
    stride0,
    stride1,
    vocab_size,
    s_histogram_ptr,
    s_final_logits_ptr,
    s_final_cnt_ptr,
    s_threshold_bin_idx_ptr,
    s_final_bin_size_ptr,
    s_found_topk_values_ptr,
    TOPK: tl.constexpr,
    NUM_FINAL_ITEMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROW_OFFSET: tl.constexpr,
    VEC: tl.constexpr,
    FINAL_SELECT_MODE: tl.constexpr = FINAL_SELECT_RADIX,
    MASK_NEGATIVE_INFINITY: tl.constexpr = False,
):
    NUM_BINS: tl.constexpr = 2048
    row_id = tl.program_id(0) + ROW_OFFSET
    row_start = tl.load(row_starts + row_id)
    row_end = tl.load(row_ends + row_id)
    logits_ptr += row_id * stride0
    # float4 align
    x_off_mod = (row_id * stride0 + row_start) % VEC
    skip_elems = 0 if x_off_mod == 0 else VEC - x_off_mod
    out_indices_ptr += row_id * TOPK

    s_histogram_ptr += row_id * NUM_BINS
    s_final_logits_ptr += row_id * NUM_FINAL_ITEMS
    s_final_cnt_ptr += row_id
    s_threshold_bin_idx_ptr += row_id
    s_final_bin_size_ptr += row_id
    s_found_topk_values_ptr += row_id

    _top_k_per_row_job(
        logits_ptr,
        out_indices_ptr,
        row_start,
        row_end,
        stride1,
        vocab_size,
        skip_elems,
        None,
        None,
        s_histogram_ptr,
        s_final_logits_ptr,
        s_final_cnt_ptr,
        s_threshold_bin_idx_ptr,
        s_final_bin_size_ptr,
        s_found_topk_values_ptr,
        out_indices_ptr,
        None,
        TOPK=TOPK,
        NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
        BLOCK_SIZE=BLOCK_SIZE,
        USE_RADIX_FINAL=False,
        HAS_TLE=False,
        MULTIPLE_BLOCKS_PER_ROW=False,
        MERGE_BLOCKS=False,
        VEC=VEC,
        FINAL_SELECT_MODE=FINAL_SELECT_MODE,
        THRESHOLD_SCAN_SIZE=BLOCK_SIZE,
        FIRST_STEP_DROP_BITS=5,
        HIST_VEC=0,
    )

    if MASK_NEGATIVE_INFINITY:
        # The selector writes one row per CTA, including short and empty rows.
        tl.debug_barrier()
        lanes = tl.arange(0, BLOCK_SIZE)
        for begin in tl.range(0, TOPK, BLOCK_SIZE):
            positions = begin + lanes
            index = tl.load(
                out_indices_ptr + positions, mask=positions < TOPK, other=-1
            )
            valid = (index >= 0) & (index < row_end - row_start)
            absolute = row_start.to(tl.int64) + index
            score = tl.load(logits_ptr + absolute * stride1, mask=valid, other=0.0)
            tl.store(
                out_indices_ptr + positions,
                -1,
                mask=valid & (score == -float("inf")),
            )


@triton.jit
def _ordered_key_fp16_prefix(x, DROP_BITS: tl.constexpr):
    bits = x.to(tl.float16).to(tl.uint16, bitcast=True)
    sign_set = (bits & 0x8000) != 0
    inv = (~bits) & 0x7FFF
    mapped = tl.where(sign_set, bits, inv)
    return (mapped >> DROP_BITS).to(tl.int32)


@triton.jit
def _sampled_top_k_long(
    logits_ptr,
    out_indices_ptr,
    row_id,
    row_start,
    row_len,
    stride0,
    stride1,
    TOPK: tl.constexpr,
    TOPKP: tl.constexpr,
    BLOCK: tl.constexpr,
    VEC: tl.constexpr,
    SAMPLE_TILES: tl.constexpr,
    SAMPLE_STRIDE: tl.constexpr,
    SAMPLE_BINS: tl.constexpr,
    CAP: tl.constexpr,
    KEY_DROP_BITS: tl.constexpr,
    LOW_WATERMARK_NUM: tl.constexpr,
    LOW_WATERMARK_DEN: tl.constexpr,
    TARGET_RANK: tl.constexpr,
    DECODE: tl.constexpr,
    TILED_SAMPLE: tl.constexpr,
    READ_BACK_CANDIDATE_VALUES: tl.constexpr,
    DIRECT_GLOBAL_OUTPUT: tl.constexpr,
):
    """Long-row body of the shared sampled-threshold Top-K route.

    The algorithm is platform-independent: estimate a threshold from a small
    sample, compact the survivors, then run exact radix selection over that
    candidate set. If the estimate misses the candidate window, derive the
    exact 32-bit boundary and collect candidates once more.
    """
    out_ptr = out_indices_ptr + row_id * TOPK
    base_ptr = logits_ptr + row_id * stride0 + row_start * stride1

    lane = tl.arange(0, BLOCK)
    vec = tl.arange(0, VEC)
    one1 = tl.full([BLOCK], 1, tl.int32)
    one2 = tl.full([BLOCK, VEC], 1, tl.int32)

    CAND_BINS: tl.constexpr = CAP if CAP > SAMPLE_BINS else SAMPLE_BINS
    hist = tle.gpu.alloc(
        [CAND_BINS],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    cand_val = tle.gpu.alloc(
        [CAP],
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    OUT_ITEMS: tl.constexpr = 1 if DIRECT_GLOBAL_OUTPUT else TOPKP
    out_smem = tle.gpu.alloc(
        [OUT_ITEMS],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    cand_count = tle.gpu.alloc(
        [1],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    found = tle.gpu.alloc(
        [1],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    hist_ptr = tle.gpu.local_ptr(hist, (0,))
    cand_idx_ptr = hist_ptr
    cand_val_ptr = tle.gpu.local_ptr(cand_val, (0,))
    out_smem_ptr = tle.gpu.local_ptr(out_smem, (0,))
    count_ptr = tle.gpu.local_ptr(cand_count, (0,))
    found_ptr = tle.gpu.local_ptr(found, (0,))

    bins = tl.arange(0, SAMPLE_BINS)
    for z in tl.range(0, SAMPLE_BINS, BLOCK):
        tl.store(hist_ptr + z + lane, 0)
    tl.debug_barrier()

    if TILED_SAMPLE:
        sample_span = tl.maximum(row_len // SAMPLE_TILES, BLOCK * VEC)
        for tile in tl.static_range(0, SAMPLE_TILES):
            off = tile * sample_span + lane * VEC
            offs = off[:, None] + vec[None, :]
            sample_valid = offs < row_len
            sample_x = tl.load(
                base_ptr + offs * stride1,
                mask=sample_valid,
                other=float("-inf"),
            )
            sample_key = _ordered_key_fp16_prefix(sample_x, DROP_BITS=KEY_DROP_BITS)
            tl.atomic_add(
                hist_ptr + sample_key,
                1,
                mask=sample_valid,
                sem="relaxed",
                scope="cta",
            )
        sample_count = SAMPLE_TILES * BLOCK * VEC
        target = tl.maximum(TOPK * sample_count // row_len, 1) * 3 // 2
    else:
        n_samples = row_len // SAMPLE_STRIDE
        for tile in tl.range(0, tl.cdiv(n_samples, BLOCK)):
            pos = (tile * BLOCK + lane) * SAMPLE_STRIDE
            stride_valid = pos < row_len
            stride_x = tl.load(
                base_ptr + pos * stride1,
                mask=stride_valid,
                other=float("-inf"),
            )
            stride_key = _ordered_key_fp16_prefix(
                stride_x,
                DROP_BITS=KEY_DROP_BITS,
            )
            tl.atomic_add(
                hist_ptr + stride_key,
                1,
                mask=stride_valid,
                sem="relaxed",
                scope="cta",
            )
        target = tl.maximum(TARGET_RANK // SAMPLE_STRIDE + 1, 1)

    tl.debug_barrier()
    counts = tl.load(hist_ptr + bins)
    prefix = tl.cumsum(counts, axis=0)
    threshold = tl.min(
        tl.where(prefix >= target, bins, SAMPLE_BINS),
        axis=0,
    ).to(tl.int32)
    threshold = tl.where(threshold == SAMPLE_BINS, SAMPLE_BINS - 1, threshold)
    cutoff = threshold + 1

    for z in tl.range(0, SAMPLE_BINS, BLOCK):
        tl.store(hist_ptr + z + lane, 0)
    tl.store(count_ptr, 0)
    tl.store(found_ptr, 0)
    tl.debug_barrier()

    n_vec = row_len // (BLOCK * VEC)
    for tile in tl.range(0, n_vec):
        off = tile * BLOCK * VEC + lane * VEC
        offs = off[:, None] + vec[None, :]
        x = tl.load(base_ptr + offs * stride1)
        b = _ordered_key_fp16_prefix(x, DROP_BITS=KEY_DROP_BITS)
        take = b < cutoff
        pos = tl.atomic_add(
            count_ptr + tl.zeros([BLOCK, VEC], tl.int32),
            one2,
            mask=take,
            sem="relaxed",
            scope="cta",
        )
        keep = take & (pos < CAP)
        tl.store(cand_idx_ptr + pos, offs.to(tl.int32), mask=keep)
        if not READ_BACK_CANDIDATE_VALUES:
            tl.store(cand_val_ptr + pos, x, mask=keep)

    tail = n_vec * BLOCK * VEC
    for tile in tl.range(0, tl.cdiv(row_len - tail, BLOCK)):
        pos_in_row = tail + tile * BLOCK + lane
        tail_valid = pos_in_row < row_len
        tail_x = tl.load(
            base_ptr + pos_in_row * stride1,
            mask=tail_valid,
            other=float("-inf"),
        )
        tail_key = _ordered_key_fp16_prefix(tail_x, DROP_BITS=KEY_DROP_BITS)
        tail_take = tail_valid & (tail_key < cutoff)
        pos = tl.atomic_add(
            count_ptr + tl.zeros([BLOCK], tl.int32),
            one1,
            mask=tail_take,
            sem="relaxed",
            scope="cta",
        )
        tail_keep = tail_take & (pos < CAP)
        tl.store(cand_idx_ptr + pos, pos_in_row.to(tl.int32), mask=tail_keep)
        if not READ_BACK_CANDIDATE_VALUES:
            tl.store(cand_val_ptr + pos, tail_x, mask=tail_keep)
    tl.debug_barrier()

    raw_count = tl.load(count_ptr)
    low_watermark = (TOPK * LOW_WATERMARK_NUM + LOW_WATERMARK_DEN - 1) // (
        LOW_WATERMARK_DEN
    )
    if (raw_count > CAP) | (raw_count < low_watermark):
        RBINS: tl.constexpr = 256
        rbins = tl.arange(0, RBINS)
        n_tiles = tl.cdiv(row_len, BLOCK)
        desired = tl.zeros((), dtype=tl.uint32)
        desired_mask = tl.zeros((), dtype=tl.uint32)
        k_left = TOPK + 1
        for digit_pos in tl.static_range(24, -1, -8):
            if k_left > 1:
                tl.store(hist_ptr + rbins, tl.zeros([RBINS], tl.int32))
                tl.debug_barrier()
                for tile in tl.range(0, n_tiles):
                    pos_in_row = tile * BLOCK + lane
                    radix_valid = pos_in_row < row_len
                    radix_x = tl.load(
                        base_ptr + pos_in_row * stride1,
                        mask=radix_valid,
                        other=0.0,
                    )
                    radix_key = _convert_to_uint32(radix_x)
                    digit = ((radix_key >> digit_pos) & (RBINS - 1)).to(tl.int32)
                    tl.atomic_add(
                        hist_ptr + digit,
                        one1,
                        mask=radix_valid & ((radix_key & desired_mask) == desired),
                        sem="relaxed",
                        scope="cta",
                    )
                tl.debug_barrier()
                radix_counts = tl.load(hist_ptr + rbins)
                radix_prefix = tl.cumsum(radix_counts, axis=0) - radix_counts
                hit = (radix_prefix < k_left) & (radix_prefix + radix_counts >= k_left)
                radix_bin = tl.min(
                    tl.where(hit, rbins, RBINS),
                    axis=0,
                ).to(tl.int32)
                radix_bin = tl.where(radix_bin == RBINS, RBINS - 1, radix_bin)
                counts_lt = tl.max(
                    tl.where(rbins == radix_bin, radix_prefix, 0),
                    axis=0,
                ).to(tl.int32)
                desired = desired | (radix_bin.to(tl.uint32) << digit_pos)
                desired_mask = desired_mask | (
                    tl.full((), RBINS - 1, dtype=tl.uint32) << digit_pos
                )
                k_left = k_left - counts_lt

        tl.store(count_ptr, 0)
        tl.store(found_ptr, 0)
        tl.debug_barrier()
        for equal in tl.static_range(0, 2):
            for tile in tl.range(0, n_tiles):
                pos_in_row = tile * BLOCK + lane
                collect_valid = pos_in_row < row_len
                collect_x = tl.load(
                    base_ptr + pos_in_row * stride1,
                    mask=collect_valid,
                    other=0.0,
                )
                collect_key = _convert_to_uint32(collect_x)
                if equal == 0:
                    collect_take = collect_valid & (collect_key < desired)
                else:
                    collect_take = collect_valid & (collect_key == desired)
                pos = tl.atomic_add(
                    count_ptr + tl.zeros([BLOCK], tl.int32),
                    one1,
                    mask=collect_take,
                    sem="relaxed",
                    scope="cta",
                )
                collect_keep = collect_take & (pos < CAP)
                tl.store(
                    cand_idx_ptr + pos,
                    pos_in_row.to(tl.int32),
                    mask=collect_keep,
                )
                if not READ_BACK_CANDIDATE_VALUES:
                    tl.store(cand_val_ptr + pos, collect_x, mask=collect_keep)
            tl.debug_barrier()

    if READ_BACK_CANDIDATE_VALUES:
        # On MThreads, one sequential read-back pass is cheaper than a second
        # scattered shared-memory store during candidate collection.
        c_have = tl.minimum(tl.load(count_ptr), CAP)
        for tile in tl.range(0, tl.cdiv(CAP, BLOCK)):
            pos = tile * BLOCK + lane
            valid = pos < c_have
            candidate_idx = tl.load(
                cand_idx_ptr + pos,
                mask=valid,
                other=0,
            )
            candidate_val = tl.load(
                base_ptr + candidate_idx * stride1,
                mask=valid,
                other=0.0,
            )
            tl.store(cand_val_ptr + pos, candidate_val, mask=valid)
        tl.debug_barrier()

    # On MetaX an outlined radix helper can reuse the caller's live candidate
    # indices for its histogram. Allocate both in the same scope for decode.
    if DECODE:
        radix_counts = tle.gpu.alloc(
            [1 << 8],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        radix_scratch = tle.gpu.local_ptr(radix_counts, (0,))
    else:
        radix_scratch = None

    if DIRECT_GLOBAL_OUTPUT:
        _final_select_radix(
            cand_idx_ptr,
            cand_val_ptr,
            count_ptr,
            found_ptr,
            out_ptr,
            None,
            TOPK=TOPK,
            BLOCK_SIZE=BLOCK,
            MULTIPLE_BLOCKS_PER_ROW=False,
            NUM_FINAL_ITEMS=CAP,
            radix_scratch=radix_scratch,
        )
    else:
        _final_select_radix(
            cand_idx_ptr,
            cand_val_ptr,
            count_ptr,
            found_ptr,
            out_smem_ptr,
            None,
            TOPK=TOPK,
            BLOCK_SIZE=BLOCK,
            MULTIPLE_BLOCKS_PER_ROW=False,
            NUM_FINAL_ITEMS=CAP,
            radix_scratch=radix_scratch,
        )
    tl.debug_barrier()

    if not DIRECT_GLOBAL_OUTPUT:
        n_have = tl.minimum(tl.load(count_ptr), TOPK)
        for z in tl.range(0, TOPK, BLOCK):
            out_pos = z + lane
            mask = out_pos < TOPK
            value = tl.load(
                out_smem_ptr + out_pos,
                mask=mask & (out_pos < n_have),
                other=-1,
            )
            tl.store(out_ptr + out_pos, value, mask=mask)


# MThreads compiles the long-row body more efficiently as a separate function.
# Keep the default helper inlinable; only MThreads forces the outlined call.
_sampled_top_k_long_outlined = _sampled_top_k_long
if runtime.device.name == "musa":
    _sampled_top_k_long_outlined = triton.jit(_sampled_top_k_long.fn, noinline=True)


@triton.jit
def _sampled_top_k_per_row_kernel(
    logits_ptr,
    out_indices_ptr,
    row_starts,
    row_ends,
    seq_lens_ptr,
    next_n,
    stride0,
    stride1,
    TOPK: tl.constexpr,
    TOPKP: tl.constexpr,
    BLOCK: tl.constexpr,
    VEC: tl.constexpr,
    SAMPLE_TILES: tl.constexpr,
    SAMPLE_STRIDE: tl.constexpr,
    SAMPLE_BINS: tl.constexpr,
    CAP: tl.constexpr,
    KEY_DROP_BITS: tl.constexpr,
    LOW_WATERMARK_NUM: tl.constexpr,
    LOW_WATERMARK_DEN: tl.constexpr,
    TARGET_RANK: tl.constexpr,
    DECODE: tl.constexpr,
    TILED_SAMPLE: tl.constexpr,
    OUTLINE_LONG: tl.constexpr,
    READ_BACK_CANDIDATE_VALUES: tl.constexpr,
    DIRECT_GLOBAL_OUTPUT: tl.constexpr,
):
    row_id = tl.program_id(0)
    if DECODE:
        batch_id = row_id // next_n
        batch_offset = row_id % next_n
        row_start = tl.zeros((), dtype=tl.int32)
        row_len = tl.load(seq_lens_ptr + batch_id) - next_n + batch_offset + 1
    else:
        row_start = tl.load(row_starts + row_id)
        row_end = tl.load(row_ends + row_id)
        row_len = row_end - row_start

    if row_len <= TOPK:
        out_ptr = out_indices_ptr + row_id * TOPK
        lane = tl.arange(0, BLOCK)
        for chunk in tl.static_range(0, (TOPK + BLOCK - 1) // BLOCK):
            pos = chunk * BLOCK + lane
            valid = pos < row_len
            tl.store(out_ptr + pos, pos.to(tl.int32), mask=valid)
            tl.store(out_ptr + pos, -1, mask=(pos >= row_len) & (pos < TOPK))
        return

    if OUTLINE_LONG:
        _sampled_top_k_long_outlined(
            logits_ptr,
            out_indices_ptr,
            row_id,
            row_start,
            row_len,
            stride0,
            stride1,
            TOPK=TOPK,
            TOPKP=TOPKP,
            BLOCK=BLOCK,
            VEC=VEC,
            SAMPLE_TILES=SAMPLE_TILES,
            SAMPLE_STRIDE=SAMPLE_STRIDE,
            SAMPLE_BINS=SAMPLE_BINS,
            CAP=CAP,
            KEY_DROP_BITS=KEY_DROP_BITS,
            LOW_WATERMARK_NUM=LOW_WATERMARK_NUM,
            LOW_WATERMARK_DEN=LOW_WATERMARK_DEN,
            TARGET_RANK=TARGET_RANK,
            DECODE=DECODE,
            TILED_SAMPLE=TILED_SAMPLE,
            READ_BACK_CANDIDATE_VALUES=READ_BACK_CANDIDATE_VALUES,
            DIRECT_GLOBAL_OUTPUT=DIRECT_GLOBAL_OUTPUT,
        )
    else:
        _sampled_top_k_long(
            logits_ptr,
            out_indices_ptr,
            row_id,
            row_start,
            row_len,
            stride0,
            stride1,
            TOPK=TOPK,
            TOPKP=TOPKP,
            BLOCK=BLOCK,
            VEC=VEC,
            SAMPLE_TILES=SAMPLE_TILES,
            SAMPLE_STRIDE=SAMPLE_STRIDE,
            SAMPLE_BINS=SAMPLE_BINS,
            CAP=CAP,
            KEY_DROP_BITS=KEY_DROP_BITS,
            LOW_WATERMARK_NUM=LOW_WATERMARK_NUM,
            LOW_WATERMARK_DEN=LOW_WATERMARK_DEN,
            TARGET_RANK=TARGET_RANK,
            DECODE=DECODE,
            TILED_SAMPLE=TILED_SAMPLE,
            READ_BACK_CANDIDATE_VALUES=READ_BACK_CANDIDATE_VALUES,
            DIRECT_GLOBAL_OUTPUT=DIRECT_GLOBAL_OUTPUT,
        )


def top_k_per_row_sampled(
    logits,
    indices,
    top_k,
    *,
    row_starts=None,
    row_ends=None,
    seq_lens=None,
    next_n=None,
    policy,
    capacity=None,
    block_size=None,
    num_warps=None,
    outline_long_path=False,
    enable_llc_opt=False,
    read_back_candidate_values=False,
    direct_global_output=False,
    target_rank=None,
):
    """Launch the shared sampled-threshold Top-K route."""
    if not HAS_TLE:
        raise NotImplementedError("sampled Top-K requires Triton TLE support")
    decode = seq_lens is not None
    if decode:
        assert next_n is not None
        row_starts = None
        row_ends = None
        num_rows = logits.shape[0]
        stride0 = logits.stride(0)
        stride1 = logits.stride(1)
    else:
        assert row_starts is not None and row_ends is not None
        num_rows = logits.shape[0]
        stride0 = logits.stride(0)
        stride1 = logits.stride(1)
    cap = candidate_capacity(policy, top_k) if capacity is None else capacity
    block = NUM_THREADS_PER_BLOCK if block_size is None else block_size
    warps = _num_warps(block) if num_warps is None else num_warps
    target_rank = (
        sampling_target_rank(policy, top_k) if target_rank is None else target_rank
    )
    llc_options = {}
    if enable_llc_opt:
        llc_options["enable_llc_opt"] = True
    _sampled_top_k_per_row_kernel[(num_rows,)](
        logits,
        indices,
        row_starts,
        row_ends,
        seq_lens,
        next_n,
        stride0,
        stride1,
        TOPK=top_k,
        TOPKP=triton.next_power_of_2(top_k),
        BLOCK=block,
        VEC=4,
        SAMPLE_TILES=policy.sample_tiles,
        SAMPLE_STRIDE=policy.sample_stride,
        SAMPLE_BINS=policy.sample_bins,
        CAP=cap,
        KEY_DROP_BITS=policy.key_drop_bits,
        LOW_WATERMARK_NUM=policy.low_watermark_num,
        LOW_WATERMARK_DEN=policy.low_watermark_den,
        TARGET_RANK=target_rank,
        DECODE=decode,
        TILED_SAMPLE=policy.tiled_sample,
        OUTLINE_LONG=outline_long_path,
        READ_BACK_CANDIDATE_VALUES=read_back_candidate_values,
        DIRECT_GLOBAL_OUTPUT=direct_global_output,
        num_warps=warps,
        **llc_options,
    )


def top_k_per_row_prefill(
    logits,
    row_starts,
    row_ends,
    indices,
    num_rows,
    stride0,
    stride1,
    top_k,
    *,
    block_size=None,
    many_rows_block_size=None,
    num_final_items=None,
    final_select_mode=None,
    mask_negative_infinity=False,
):
    """Top-K per row for prefill phase of DeepSeek V4 sparse attention.

    Selects top_k indices from a single row of logits using radix-based
    selection. Only valid elements within [row_start, row_end) are considered.

    Args:
        logits: [num_rows, vocab_size] float32 tensor.
        row_starts: [num_rows] int32 — start of valid range per row (inclusive).
        row_ends: [num_rows] int32 — end of valid range per row (exclusive).
        indices: [num_rows, top_k] int32 — output buffer, filled with 0-based indices
                 relative to row_starts[i]. Caller pre-allocates this.
        num_rows: number of rows.
        stride0: logits.stride(0), typically == vocab_size for contiguous tensor.
        stride1: logits.stride(1), typically == 1 for contiguous tensor.
        top_k: number of top elements per row.
        mask_negative_infinity: On the generic and MetaX paths, use the non-TLE
            selector and replace selected -inf indices with -1 for sparse attention.
    """
    logger.debug("GEMS TOP_K_PER_ROW_PREFILL")

    vocab_size = logits.shape[1]
    assert num_rows == logits.shape[0]
    num_final_items = NUM_FILNAL_ITEMS if num_final_items is None else num_final_items
    final_select_mode = (
        FINAL_SELECT_RADIX if final_select_mode is None else final_select_mode
    )
    if HAS_TLE and not mask_negative_infinity:
        topkp = triton.next_power_of_2(top_k)
        vec = _prefill_vec()
        block_size, num_warps = _prefill_launch_config(
            num_rows,
            block_size=block_size,
            many_rows_block_size=many_rows_block_size,
        )
        use_radix_final = _use_radix_final_for_prefill(vocab_size)
        num_insert_sort_blocks = (
            0 if use_radix_final else min(num_rows, SORTING_ALGORITHM_THRESHOLD)
        )
        if num_insert_sort_blocks > 0:
            tle_top_k_per_row_prefill[(num_insert_sort_blocks,)](
                logits,
                indices,
                row_starts,
                row_ends,
                stride0,
                stride1,
                vocab_size,
                TOPK=top_k,
                TOPKP=topkp,
                NUM_FINAL_ITEMS=num_final_items,
                BLOCK_SIZE=block_size,
                USE_RADIX_FINAL=False,
                ROW_OFFSET=0,
                VEC=vec,
                FINAL_SELECT_MODE=final_select_mode,
                num_warps=num_warps,
            )
        if num_rows > num_insert_sort_blocks:
            num_radix_sort_blocks = num_rows - num_insert_sort_blocks
            tle_top_k_per_row_prefill[(num_radix_sort_blocks,)](
                logits,
                indices,
                row_starts,
                row_ends,
                stride0,
                stride1,
                vocab_size,
                TOPK=top_k,
                TOPKP=topkp,
                NUM_FINAL_ITEMS=num_final_items,
                BLOCK_SIZE=block_size,
                USE_RADIX_FINAL=True,
                ROW_OFFSET=num_insert_sort_blocks,
                VEC=vec,
                FINAL_SELECT_MODE=final_select_mode,
                num_warps=num_warps,
            )
    else:
        # based on tle version
        device = logits.device
        block_size = NUM_THREADS_PER_BLOCK if block_size is None else block_size
        vec = _prefill_vec()
        s_histogram_ptr = torch.empty(
            (num_rows, NUM_BINS), device=device, dtype=torch.int32
        )
        s_final_logits_ptr = torch.empty(
            (num_rows, num_final_items), device=device, dtype=torch.float32
        )
        s_final_cnt_ptr = torch.empty((num_rows,), device=device, dtype=torch.int32)
        s_threshold_bin_idx_ptr = torch.empty(
            (num_rows,), device=device, dtype=torch.int32
        )
        s_final_bin_size_ptr = torch.empty(
            (num_rows,), device=device, dtype=torch.int32
        )
        s_found_topk_values_ptr = torch.empty(
            (num_rows,), device=device, dtype=torch.int32
        )
        non_tle_top_k_per_row_prefill[(num_rows,)](
            logits,
            indices,
            row_starts,
            row_ends,
            stride0,
            stride1,
            vocab_size,
            s_histogram_ptr,
            s_final_logits_ptr,
            s_final_cnt_ptr,
            s_threshold_bin_idx_ptr,
            s_final_bin_size_ptr,
            s_found_topk_values_ptr,
            TOPK=top_k,
            NUM_FINAL_ITEMS=num_final_items,
            BLOCK_SIZE=block_size,
            ROW_OFFSET=0,
            VEC=vec,
            FINAL_SELECT_MODE=final_select_mode,
            MASK_NEGATIVE_INFINITY=mask_negative_infinity,
            num_warps=_num_warps(block_size),
        )
