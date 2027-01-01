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
from dataclasses import replace
from importlib import import_module

import triton

from flaggems_vllm import runtime
from flaggems_vllm.ops.top_k_per_row_prefill import (
    NUM_BINS,
    NUM_FILNAL_ITEMS,
    NUM_THREADS_PER_BLOCK_MANY_ROWS,
    SamplingPolicy,
    _num_warps,
    _use_radix_final_for_prefill,
    candidate_capacity,
    should_sample,
    tle_top_k_per_row_prefill,
    top_k_per_row_sampled,
)
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

HAS_LLC_OPT = False
try:
    from triton.backends.mthreads.compiler import MUSAOptions

    HAS_LLC_OPT = "enable_llc_opt" in MUSAOptions.__dataclass_fields__
except (ImportError, AttributeError):
    pass

LLC_OPTIONS = {"enable_llc_opt": True} if HAS_LLC_OPT else {}


_common_prefill = import_module("flaggems_vllm.ops.top_k_per_row_prefill")
_generic_prefill = _common_prefill.top_k_per_row_prefill

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle

        HAS_TLE = True
    except ImportError:
        tle = None
        HAS_TLE = False
else:
    tle = None
    HAS_TLE = False

if HAS_TLE and runtime.device.vendor_name == "mthreads":
    # Some FlagTree wheels expose the TLE language but not the optional
    # is_tle_supported probe used by the generic module.
    _common_prefill.tle = tle
    _common_prefill.HAS_TLE = True


logger = logging.getLogger(__name__)


# Shorter rows are fixed-cost dominated and lose with sampling (S5000: vocab
# 8193 0.875 -> 0.706, vocab 16385 0.765 -> 0.835).
MIN_SPAN = 16384

MTHREADS_PREFILL_POLICY = SamplingPolicy(
    min_vocab=MIN_SPAN,
    candidate_floor=NUM_FILNAL_ITEMS,
    candidate_factor=2,
    sample_stride=16,
    sample_bins=NUM_BINS,
    key_drop_bits=5,
    large_top_k=2048,
    large_top_k_min_vocab=32768,
)
# Prefill launches one program per row, so few rows leave SMs idle. A 1024-wide
# block is 32 warps, the SM ceiling: it doubles threads per row but halves SM
# capacity, so widen only while num_rows <= SM count (S5000: wins at 60 rows,
# loses at 61).
_WIDE_BLOCK = 1024
_WIDE_MAX_ROWS = None
EXACT_FINAL_ITEMS = 128


def _wide_max_rows():
    """Largest num_rows for which the wide block still fits in one wave."""
    global _WIDE_MAX_ROWS
    if _WIDE_MAX_ROWS is None:
        try:
            props = runtime.torch_device_fn.get_device_properties(0)
            warp = getattr(props, "warp_size", 32) or 32
            sm = getattr(props, "multi_processor_count", 0)
            # The crossover was measured on 32-lane warps only.
            _WIDE_MAX_ROWS = sm if (warp == 32 and sm) else 0
        except Exception:  # noqa: BLE001 - detection must not break dispatch
            _WIDE_MAX_ROWS = 0
    return _WIDE_MAX_ROWS


def _generic_at_block(
    logits,
    row_starts,
    row_ends,
    indices,
    num_rows,
    stride0,
    stride1,
    top_k,
    block,
    nw=None,
):
    """Generic TLE dispatch at a chosen BLOCK_SIZE."""
    vocab_size = logits.shape[1]
    topkp = triton.next_power_of_2(top_k)
    use_radix_final = _use_radix_final_for_prefill(vocab_size)
    short_row = block == 1024 and vocab_size <= 2048
    first_step_drop_bits = 7 if short_row else 5
    threshold_scan_size = 512 if short_row else 1024
    hist_vec = (
        4
        if block == NUM_THREADS_PER_BLOCK_MANY_ROWS
        and stride1 == 1
        and stride0 % 4 == 0
        else 0
    )
    n_insert = 0 if use_radix_final else num_rows
    nw = _num_warps(block) if nw is None else nw

    if n_insert > 0:
        tle_top_k_per_row_prefill[(n_insert,)](
            logits,
            indices,
            row_starts,
            row_ends,
            stride0,
            stride1,
            vocab_size,
            TOPK=top_k,
            TOPKP=topkp,
            NUM_FINAL_ITEMS=EXACT_FINAL_ITEMS,
            BLOCK_SIZE=block,
            THRESHOLD_SCAN_SIZE=threshold_scan_size,
            FIRST_STEP_DROP_BITS=first_step_drop_bits,
            HIST_VEC=hist_vec,
            USE_RADIX_FINAL=False,
            ROW_OFFSET=0,
            VEC=1,
            num_warps=nw,
            **LLC_OPTIONS,
        )
    if num_rows > n_insert:
        tle_top_k_per_row_prefill[(num_rows - n_insert,)](
            logits,
            indices,
            row_starts,
            row_ends,
            stride0,
            stride1,
            vocab_size,
            TOPK=top_k,
            TOPKP=topkp,
            NUM_FINAL_ITEMS=EXACT_FINAL_ITEMS,
            BLOCK_SIZE=block,
            THRESHOLD_SCAN_SIZE=threshold_scan_size,
            FIRST_STEP_DROP_BITS=first_step_drop_bits,
            HIST_VEC=hist_vec,
            USE_RADIX_FINAL=True,
            ROW_OFFSET=n_insert,
            VEC=1,
            num_warps=nw,
            **LLC_OPTIONS,
        )


def top_k_per_row_prefill(
    logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
):
    """Top-K per row for DeepSeek V4 prefill with a sampled threshold."""
    logger.debug("GEMS_MTHREADS TOP_K_PER_ROW_PREFILL")
    vocab_size = logits.shape[1]
    if not should_sample(
        MTHREADS_PREFILL_POLICY,
        logits,
        num_rows,
        stride1,
        top_k,
    ):
        if HAS_TLE:
            # Small batches benefit from a wider tile. Large batches need more
            # resident CTAs; 256-wide / 8-warp tiles measured best on S5000.
            if num_rows <= _wide_max_rows():
                block, nw = _WIDE_BLOCK, None
            elif vocab_size <= 2048:
                block, nw = 1024, 8
            else:
                block, nw = 256, 8
            return _generic_at_block(
                logits,
                row_starts,
                row_ends,
                indices,
                num_rows,
                stride0,
                stride1,
                top_k,
                block,
                nw,
            )
        return _generic_prefill(
            logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
        )

    sample_stride = 32 if top_k >= 2048 else 16
    sample_key_drop_bits = 7 if top_k in (512, 2048) else 5
    policy = replace(
        MTHREADS_PREFILL_POLICY,
        sample_stride=sample_stride,
        sample_bins=1 << (16 - sample_key_drop_bits),
        key_drop_bits=sample_key_drop_bits,
    )
    n_final = candidate_capacity(policy, top_k)
    if top_k >= 2048:
        target_rank = 2400
    elif top_k == 512:
        target_rank = 832
    else:
        target_rank = None
    # Large batches benefit from the wider tile without paying for 32 warps.
    wide_batch = 0 < num_rows <= max(_wide_max_rows(), 64)
    block = _WIDE_BLOCK
    sample_warps = _num_warps(block) if wide_batch else 16
    top_k_per_row_sampled(
        logits,
        indices,
        top_k,
        row_starts=row_starts,
        row_ends=row_ends,
        policy=policy,
        capacity=n_final,
        block_size=block,
        num_warps=sample_warps,
        outline_long_path=True,
        enable_llc_opt=HAS_LLC_OPT,
        read_back_candidate_values=True,
        direct_global_output=num_rows >= 64,
        target_rank=target_rank,
    )
