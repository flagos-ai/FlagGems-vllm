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

"""Triton top_k_per_row_decode for DeepSeek V4 decode-phase topk selection.

Implement based on file python/tutorials/tle/deepseek_v32/01-topk_selector.py from repo
https://github.com/flagos-ai/FlagTree.git, align with vLLM implementation.

"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.top_k_per_row_prefill import (
    FINAL_SELECT_RADIX,
    _final_select_rank,
)
from flaggems_vllm.utils.topk import normalize_decode_seq_lens
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

_LAUNCH_GEOMETRY = None
_MTHREADS_SM_COUNT = None
TLE_TOP_K_PRIMITIVES = ("cumsum", "gpu.alloc", "gpu.local_ptr")
MTHREADS_FINAL_ITEMS = 256
MTHREADS_THRESHOLD_SCAN_SIZE = 512

HAS_LLC_OPT = False
try:
    from triton.backends.mthreads.compiler import MUSAOptions

    HAS_LLC_OPT = "enable_llc_opt" in MUSAOptions.__dataclass_fields__
except (ImportError, AttributeError):
    pass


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


def _mthreads_split_plan(num_rows):
    """Return blocks per row, or 0 when one program per row fills the GPU."""
    global _MTHREADS_SM_COUNT
    if _MTHREADS_SM_COUNT is None:
        try:
            props = runtime.torch_device_fn.get_device_properties(0)
            _MTHREADS_SM_COUNT = int(getattr(props, "multi_processor_count", 0) or 0)
        except Exception:  # noqa: BLE001 - fall back to the generic default
            _MTHREADS_SM_COUNT = 0
    sm_count = _MTHREADS_SM_COUNT
    if not sm_count:
        return None
    # One program per row is enough once rows cover 1.5 full SM waves.
    if num_rows * 2 >= sm_count * 3:
        return 0
    # Spread small batches over about 2.67 waves, capped to keep the merge small.
    target_ctas = (sm_count * 8 + 2) // 3
    blocks = (target_ctas + num_rows // 2) // num_rows
    return min(28, max(3, blocks))


def _stage_launch_kwargs(num_stages):
    """Preserve backend-default stages unless a vendor opts into a value."""
    return {} if num_stages is None else {"num_stages": num_stages}


if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle as tle_api

        HAS_TLE = bool(tle_api.is_tle_supported(TLE_TOP_K_PRIMITIVES))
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

SORTING_ALGORITHM_THRESHOLD = 12288
SPLIT_WORK_THRESHOLD = 200 * 1000
NUM_THREADS_PER_BLOCK = 512
MULTIPLE_BLOCKS_PER_ROW_CONFIG = 10
NUM_THREADS_PER_BLOCK_MERGE = 1024
NUM_STAGES = None
NUM_STAGES_MERGE = None
NUM_FILNAL_ITEMS = 2048
NUM_BINS = 2048
RADIX_BITS_FINAL = 8
RADIX_SIZE_FINAL = 1 << RADIX_BITS_FINAL


@triton.jit
def _convert_to_uint32(x):
    bits = x.to(tl.uint32, bitcast=True)
    sign_mask = tl.full(bits.shape, 0x80000000, tl.uint32)
    sign_set = (bits & sign_mask) != 0
    inv = (~bits) & tl.full(bits.shape, 0x7FFFFFFF, tl.uint32)
    return tl.where(sign_set, bits, inv)


@triton.jit
def _extract_bin_idx(x, in_range, pattern, STEP: tl.constexpr):
    is_partial_match = in_range
    if STEP == 0:
        h = x.to(tl.float16)
        bits = h.to(tl.uint16, bitcast=True)
        sign_mask = tl.full(bits.shape, 0x8000, tl.uint16)
        sign_set = (bits & sign_mask) != 0
        inv = (~bits) & tl.full(bits.shape, 0x7FFF, tl.uint16)
        mapped = tl.where(sign_set, bits, inv)
        bin_idx = (mapped >> 5).to(tl.uint32)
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
):
    bin_idx, is_partial_match = _extract_bin_idx(
        logits,
        in_range,
        logit_pattern,
        STEP=STEP,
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
    NUM_FINAL_ITEMS: tl.constexpr = 2048,
):
    bin_idx, is_partial_match = _extract_bin_idx(
        logits,
        in_range,
        logit_pattern,
        STEP=STEP,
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
    BLOCK_SIZE: tl.constexpr,
    HAS_TLE: tl.constexpr,
    MULTIPLE_BLOCKS_PER_ROW: tl.constexpr,
    MERGE_BLOCKS: tl.constexpr,
    NUM_FINAL_ITEMS: tl.constexpr = 2048,
    THRESHOLD_SCAN_SIZE: tl.constexpr = 0,
):
    VEC: tl.constexpr = 4
    RADIX11_SIZE: tl.constexpr = 2048
    RADIX11_MASK: tl.constexpr = 0x7FF
    RADIX10_SIZE: tl.constexpr = 1024

    lane = tl.arange(0, BLOCK_SIZE)
    scan_size: tl.constexpr = (
        BLOCK_SIZE if THRESHOLD_SCAN_SIZE == 0 else THRESHOLD_SCAN_SIZE
    )
    scan_lane = tl.arange(0, scan_size)
    scan_zeros = tl.zeros([scan_size], dtype=tl.int32)
    vec = tl.arange(0, VEC)
    ones = tl.full([BLOCK_SIZE], 1, tl.int32)
    ones_vec_2d = tl.full([BLOCK_SIZE, VEC], 1, tl.int32)
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    zeros_vec_2d = tl.zeros([BLOCK_SIZE, VEC], dtype=tl.int32)

    threshold_rounds: tl.constexpr = (
        RADIX10_SIZE // scan_size if STEP == 3 else RADIX11_SIZE // scan_size
    )
    for clear_round in tl.static_range(0, threshold_rounds):
        clear_bins = clear_round * scan_size + scan_lane
        tl.store(s_histogram_ptr + clear_bins, 0)
    tl.debug_barrier()

    if STEP == 2:
        logit_pattern = (threshold_bin_idx.to(tl.uint32) & RADIX11_MASK) << 21
    elif STEP == 3:
        logit_pattern |= (threshold_bin_idx.to(tl.uint32) & RADIX11_MASK) << 10

    if assume_aligned:
        n_tiles = tl.cdiv(vocab_size, BLOCK_SIZE)
        n_vec_full = vocab_size // (BLOCK_SIZE * VEC)
        rem_tiles = (vocab_size - n_vec_full * BLOCK_SIZE * VEC) // BLOCK_SIZE
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC + lane * VEC
            offs = base[:, None] + vec[None, :]
            x_vec = tl.load(logits_ptr + offs)
            _distribute_to_bins(
                x_vec,
                True,
                ones_vec_2d,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC + t) * BLOCK_SIZE + lane
            x = tl.load(logits_ptr + offs)
            _distribute_to_bins(
                x,
                True,
                ones,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
            )
    elif stride1 == 1:
        aligned_row_ptr = tl.multiple_of(logits_ptr + row_start + skip_elems, VEC * 4)
        row_len = row_end - row_start - skip_elems
        n_vec_full = row_len // (BLOCK_SIZE * VEC)
        rem_tiles = (row_len - n_vec_full * BLOCK_SIZE * VEC) // BLOCK_SIZE
        rem_elems = row_len % BLOCK_SIZE
        for t in tl.range(0, n_vec_full):
            base = t * BLOCK_SIZE * VEC + lane * VEC
            offs = base[:, None] + vec[None, :]
            x_vec = tl.load(aligned_row_ptr + offs)
            _distribute_to_bins(
                x_vec,
                True,
                ones_vec_2d,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
            )
        for t in tl.range(0, rem_tiles):
            offs = (n_vec_full * VEC + t) * BLOCK_SIZE + lane
            x = tl.load(aligned_row_ptr + offs)
            _distribute_to_bins(
                x,
                True,
                ones,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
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
            )
        if rem_elems > 0:
            offs = (n_vec_full * VEC + rem_tiles) * BLOCK_SIZE + lane
            in_range = lane < rem_elems
            x = tl.load(aligned_row_ptr + offs, mask=in_range, other=float("-inf"))
            _distribute_to_bins(
                x,
                in_range,
                ones,
                logit_pattern,
                s_histogram_ptr,
                STEP=STEP,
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
            )
    last_value = tl.load(s_found_topk_values_ptr)
    tl.debug_barrier()

    threshold_bin_ptrs = s_threshold_bin_idx_ptr + scan_zeros
    final_bin_size_ptrs = s_final_bin_size_ptr + scan_zeros
    threshold_found = tl.full((), False, dtype=tl.int1)
    for round_idx in tl.static_range(0, threshold_rounds):
        if not threshold_found:
            bins = round_idx * scan_size + scan_lane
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
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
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
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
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
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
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
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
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
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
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
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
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
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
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
):
    NUM_FINAL_ITEMS: tl.constexpr = 2048
    RADIX_BITS_FINAL: tl.constexpr = 8
    RADIX_SIZE_FINAL: tl.constexpr = 1 << RADIX_BITS_FINAL
    RADIX_MASK_FINAL: tl.constexpr = RADIX_SIZE_FINAL - 1
    DIGIT_START: tl.constexpr = 32 - RADIX_BITS_FINAL

    lane = tl.arange(0, BLOCK_SIZE)
    ones = tl.full([BLOCK_SIZE], 1, tl.int32)
    zeros = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    bins = tl.arange(0, RADIX_SIZE_FINAL)

    s_radix_counts = tle.gpu.alloc(
        [RADIX_SIZE_FINAL],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_radix_count_ptr = tle.gpu.local_ptr(s_radix_counts, (0,))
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
    BLOCK_SIZE: tl.constexpr,
    USE_RADIX_FINAL: tl.constexpr,
    HAS_TLE: tl.constexpr,
    MULTIPLE_BLOCKS_PER_ROW: tl.constexpr,
    MERGE_BLOCKS: tl.constexpr,
    FINAL_SELECT_MODE: tl.constexpr = FINAL_SELECT_RADIX,
    NUM_FINAL_ITEMS: tl.constexpr = 2048,
    THRESHOLD_SCAN_SIZE: tl.constexpr = 0,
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
                logits = tl.load(
                    logits_ptr + (row_start + pos) * stride1, mask=take_row
                )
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
                BLOCK_SIZE=BLOCK_SIZE,
                HAS_TLE=HAS_TLE,
                MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
                MERGE_BLOCKS=MERGE_BLOCKS,
                NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
                THRESHOLD_SCAN_SIZE=(
                    BLOCK_SIZE if THRESHOLD_SCAN_SIZE == 0 else THRESHOLD_SCAN_SIZE
                ),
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
def tle_top_k_per_row_decode(
    logits_ptr,
    out_indices_ptr,
    seq_lens_ptr,
    next_n,
    stride0,
    stride1,
    vocab_size,
    out_logits_ptr,
    indices_ptr,
    TOPK: tl.constexpr,
    TOPKP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_RADIX_FINAL: tl.constexpr,
    MULTIPLE_BLOCKS_PER_ROW: tl.constexpr,
    MULTIPLE_BLOCKS_NUM: tl.constexpr,
    MERGE_BLOCKS: tl.constexpr,
    FINAL_SELECT_MODE: tl.constexpr = FINAL_SELECT_RADIX,
    NUM_FINAL_ITEMS: tl.constexpr = 2048,
    THRESHOLD_SCAN_SIZE: tl.constexpr = 0,
):
    NUM_BINS: tl.constexpr = 2048
    VEC: tl.constexpr = 4

    row_id = tl.program_id(0)
    batch_id = row_id // next_n
    batch_offset = row_id % next_n
    seq_len = tl.load(seq_lens_ptr + batch_id)
    row_start = 0
    row_len = seq_len - next_n + batch_offset + 1
    row_end = row_len

    if (not MULTIPLE_BLOCKS_PER_ROW) & (not MERGE_BLOCKS):
        out_indices_ptr += row_id * TOPK
    elif MULTIPLE_BLOCKS_PER_ROW:
        blk_id = tl.program_id(1)
        row_blk_size = row_end // MULTIPLE_BLOCKS_NUM
        row_start = row_blk_size * blk_id
        row_end = (
            row_end if blk_id == MULTIPLE_BLOCKS_NUM - 1 else row_start + row_blk_size
        )
        out_indices_ptr += row_id * MULTIPLE_BLOCKS_NUM * TOPK + blk_id * TOPK
        out_logits_ptr += row_id * MULTIPLE_BLOCKS_NUM * TOPK + blk_id * TOPK
    elif MERGE_BLOCKS:
        row_end = MULTIPLE_BLOCKS_NUM * TOPK
        indices_ptr += row_id * MULTIPLE_BLOCKS_NUM * TOPK
        out_indices_ptr += row_id * TOPK
    logits_ptr += row_id * stride0
    # float4 align
    x_off_mod = (row_id * stride0 + row_start) % VEC
    skip_elems = 0 if x_off_mod == 0 else VEC - x_off_mod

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
    if MULTIPLE_BLOCKS_PER_ROW:
        s_out_logits = tle.gpu.alloc(
            [TOPKP],
            dtype=tl.float32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        s_out_logits_ptr = tle.gpu.local_ptr(s_out_logits, (0,))
    else:
        s_out_logits_ptr = None

    _top_k_per_row_job(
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
        TOPK=TOPK,
        BLOCK_SIZE=BLOCK_SIZE,
        USE_RADIX_FINAL=USE_RADIX_FINAL,
        HAS_TLE=True,
        MULTIPLE_BLOCKS_PER_ROW=MULTIPLE_BLOCKS_PER_ROW,
        MERGE_BLOCKS=MERGE_BLOCKS,
        FINAL_SELECT_MODE=FINAL_SELECT_MODE,
        NUM_FINAL_ITEMS=NUM_FINAL_ITEMS,
        THRESHOLD_SCAN_SIZE=THRESHOLD_SCAN_SIZE,
    )


@triton.jit
def non_tle_top_k_per_row_decode(
    logits_ptr,
    out_indices_ptr,
    seq_lens_ptr,
    next_n,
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
    BLOCK_SIZE: tl.constexpr,
    FINAL_SELECT_MODE: tl.constexpr = FINAL_SELECT_RADIX,
    MASK_NEGATIVE_INFINITY: tl.constexpr = False,
):
    VEC: tl.constexpr = 4
    NUM_BINS: tl.constexpr = 2048
    NUM_FILNAL_ITEMS: tl.constexpr = 2048

    row_id = tl.program_id(0)
    batch_id = row_id // next_n
    batch_offset = row_id % next_n
    seq_len = tl.load(seq_lens_ptr + batch_id)
    row_start = 0
    row_len = seq_len - next_n + batch_offset + 1
    row_end = row_len

    out_indices_ptr += row_id * TOPK
    logits_ptr += row_id * stride0
    # float4 align
    x_off_mod = (row_id * stride0 + row_start) % VEC
    skip_elems = 0 if x_off_mod == 0 else VEC - x_off_mod

    s_histogram_ptr += row_id * NUM_BINS
    s_final_logits_ptr += row_id * NUM_FILNAL_ITEMS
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
        BLOCK_SIZE=BLOCK_SIZE,
        USE_RADIX_FINAL=False,
        HAS_TLE=False,
        MULTIPLE_BLOCKS_PER_ROW=False,
        MERGE_BLOCKS=False,
        FINAL_SELECT_MODE=FINAL_SELECT_MODE,
    )

    if MASK_NEGATIVE_INFINITY:
        # The selector writes one row per CTA, including its short-row path.
        tl.debug_barrier()
        lanes = tl.arange(0, BLOCK_SIZE)
        for begin in tl.range(0, TOPK, BLOCK_SIZE):
            positions = begin + lanes
            index = tl.load(
                out_indices_ptr + positions, mask=positions < TOPK, other=-1
            )
            valid = (index >= 0) & (index < row_len)
            score = tl.load(
                logits_ptr + index.to(tl.int64) * stride1, mask=valid, other=0.0
            )
            tl.store(
                out_indices_ptr + positions,
                -1,
                mask=valid & (score == -float("inf")),
            )


def top_k_per_row_decode(
    logits,
    next_n,
    seq_lens,
    indices,
    num_rows,
    stride0,
    stride1,
    top_k,
    *,
    block_size=None,
    merge_block_size=None,
    blocks_per_row=None,
    num_stages=None,
    num_stages_merge=None,
    final_select_mode=None,
    mask_negative_infinity=False,
):
    """Top-K per row for decode phase of DeepSeek V4.

    Selects top_k indices from each row's causal prefix using radix selection.

    Args:
        logits: [num_rows, vocab_size] float32 tensor.
        next_n: number of consecutive query rows per request.
        seq_lens: int32 lengths, either one exclusive end per query row
            ([num_rows] or [B, next_n]), or one last-query end per request
            ([B] or [B, 1]). The latter derives row i's end as
            seq_lens[i // next_n] - next_n + i % next_n + 1.
        indices: [num_rows, top_k] int32 — output buffer, filled with selected indices.
        num_rows: number of query rows, equal to logits.shape[0].
        stride0: logits.stride(0).
        stride1: logits.stride(1).
        top_k: number of top elements to select.
        mask_negative_infinity: On the generic and MetaX paths, use the non-TLE
            selector and replace selected -inf indices with -1 for sparse attention.
    """
    logger.debug("GEMS TOP_K_PER_ROW_DECODE")

    assert num_rows == logits.shape[0]
    seq_lens, next_n = normalize_decode_seq_lens(seq_lens, next_n, num_rows)
    if num_rows == 0:
        return
    vocab_size = logits.shape[1]
    block_size = NUM_THREADS_PER_BLOCK if block_size is None else block_size
    merge_block_size = (
        NUM_THREADS_PER_BLOCK_MERGE if merge_block_size is None else merge_block_size
    )
    blocks_per_row_specified = blocks_per_row is not None
    blocks_per_row = (
        MULTIPLE_BLOCKS_PER_ROW_CONFIG if blocks_per_row is None else blocks_per_row
    )
    num_stages = NUM_STAGES if num_stages is None else num_stages
    num_stages_merge = (
        NUM_STAGES_MERGE if num_stages_merge is None else num_stages_merge
    )
    final_select_mode = (
        FINAL_SELECT_RADIX if final_select_mode is None else final_select_mode
    )
    use_radix_final = vocab_size >= SORTING_ALGORITHM_THRESHOLD
    llc_options = (
        {"enable_llc_opt": True}
        if runtime.device.vendor_name == "mthreads" and HAS_LLC_OPT
        else {}
    )
    mthreads_kernel_options = {}
    use_split = vocab_size >= SPLIT_WORK_THRESHOLD
    if runtime.device.vendor_name == "mthreads":
        mthreads_kernel_options = {
            "NUM_FINAL_ITEMS": MTHREADS_FINAL_ITEMS,
            "THRESHOLD_SCAN_SIZE": MTHREADS_THRESHOLD_SCAN_SIZE,
        }
        if use_split and not blocks_per_row_specified:
            split_blocks = _mthreads_split_plan(num_rows)
            if split_blocks == 0:
                use_split = False
            elif split_blocks is not None:
                blocks_per_row = split_blocks
    if HAS_TLE and not mask_negative_infinity:
        topkp = triton.next_power_of_2(top_k)
        if not use_split:
            tle_top_k_per_row_decode[(num_rows,)](
                logits,
                indices,
                seq_lens,
                next_n,
                stride0,
                stride1,
                vocab_size,
                None,
                None,
                TOPK=top_k,
                TOPKP=topkp,
                BLOCK_SIZE=block_size,
                USE_RADIX_FINAL=use_radix_final,
                MULTIPLE_BLOCKS_PER_ROW=False,
                MULTIPLE_BLOCKS_NUM=1,
                MERGE_BLOCKS=False,
                FINAL_SELECT_MODE=final_select_mode,
                num_warps=_num_warps(block_size),
                **_stage_launch_kwargs(num_stages),
                **mthreads_kernel_options,
                **llc_options,
            )
        else:
            device = logits.device
            out_indices_aux = torch.empty(
                (num_rows, blocks_per_row, top_k),
                device=device,
                dtype=torch.int32,
            )
            out_logits_aux = torch.empty(
                (num_rows, blocks_per_row, top_k),
                device=device,
                dtype=torch.float32,
            )
            tle_top_k_per_row_decode[
                (
                    num_rows,
                    blocks_per_row,
                )
            ](
                logits,
                out_indices_aux,
                seq_lens,
                next_n,
                stride0,
                stride1,
                vocab_size,
                out_logits_aux,
                None,
                TOPK=top_k,
                TOPKP=topkp,
                BLOCK_SIZE=block_size,
                USE_RADIX_FINAL=use_radix_final,
                MULTIPLE_BLOCKS_PER_ROW=True,
                MULTIPLE_BLOCKS_NUM=blocks_per_row,
                MERGE_BLOCKS=False,
                FINAL_SELECT_MODE=final_select_mode,
                num_warps=_num_warps(block_size),
                **_stage_launch_kwargs(num_stages),
                **mthreads_kernel_options,
                **llc_options,
            )
            tle_top_k_per_row_decode[(num_rows,)](
                out_logits_aux,
                indices,
                seq_lens,
                next_n,
                blocks_per_row * top_k,
                1,
                blocks_per_row * top_k,
                None,
                out_indices_aux,
                TOPK=top_k,
                TOPKP=topkp,
                BLOCK_SIZE=merge_block_size,
                USE_RADIX_FINAL=use_radix_final,
                MULTIPLE_BLOCKS_PER_ROW=False,
                MULTIPLE_BLOCKS_NUM=blocks_per_row,
                MERGE_BLOCKS=True,
                FINAL_SELECT_MODE=final_select_mode,
                num_warps=_num_warps(merge_block_size),
                **_stage_launch_kwargs(num_stages_merge),
                **mthreads_kernel_options,
                **llc_options,
            )
    else:
        # based on tle version
        device = logits.device
        s_histogram_ptr = torch.empty(
            (num_rows, NUM_BINS), device=device, dtype=torch.int32
        )
        s_final_logits_ptr = torch.empty(
            (num_rows, NUM_FILNAL_ITEMS), device=device, dtype=torch.float32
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
        non_tle_top_k_per_row_decode[(num_rows,)](
            logits,
            indices,
            seq_lens,
            next_n,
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
            BLOCK_SIZE=block_size,
            FINAL_SELECT_MODE=final_select_mode,
            MASK_NEGATIVE_INFINITY=mask_negative_infinity,
            num_warps=_num_warps(block_size),
            **_stage_launch_kwargs(num_stages),
            **llc_options,
        )
