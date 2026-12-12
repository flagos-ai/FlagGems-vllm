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

"""Shared pure-Triton helper kernels for plain-layout fused Marlin MoE backends."""

import triton
import triton.language as tl

# A nibble ORed into the mantissa of 2^7 (BF16) or 2^10 (FP16) gives that
# power plus the nibble exactly; subtracting 136 / 1032 removes the UINT4B8 bias.
INT4_BF16_MAGIC = tl.constexpr(0x43004300)
INT4_FP16_MAGIC = tl.constexpr(0x64006400)


@triton.jit
def zero_workspace_kernel(x_ptr, numel, BLOCK: tl.constexpr):
    """Zero a contiguous 1D workspace buffer with Triton."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offsets, 0, mask=offsets < numel)


@triton.jit
def atomic_align_kernel(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    counters_ptr,
    NUM_EXPERTS: tl.constexpr,
    NUM_ROUTES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_EXPERTS: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    ZERO_EXTRA_FLAG: tl.constexpr = False,
):
    """Single-CTA histogram and atomic scatter route aligner for MoE GEMMs."""
    route_offsets = tl.arange(0, BLOCK_ROUTES)
    valid_route = route_offsets < NUM_ROUTES
    ids = tl.load(topk_ids_ptr + route_offsets, mask=valid_route, other=0).to(tl.int32)
    counts = tl.histogram(ids, BLOCK_EXPERTS, mask=valid_route)
    padded_counts = tl.cdiv(counts, BLOCK_SIZE_M) * BLOCK_SIZE_M
    padded_starts = tl.cumsum(padded_counts, 0) - padded_counts
    tl.store(num_tokens_post_pad_ptr, tl.sum(padded_counts, 0))
    if ZERO_EXTRA_FLAG:
        # Element 1 doubles as a graph-safe auxiliary flag (e.g., FP8 NaN flag).
        tl.store(num_tokens_post_pad_ptr + 1, 0)

    expert_offsets = tl.arange(0, BLOCK_EXPERTS)
    tl.store(counters_ptr + expert_offsets, 0, mask=expert_offsets < NUM_EXPERTS)
    # Every thread must see the counter reset before assigning route ranks.
    tl.debug_barrier()
    ranks = tl.atomic_add(
        counters_ptr + ids, 1, mask=valid_route, sem="relaxed", scope="cta"
    )
    destinations = tl.gather(padded_starts, ids, axis=0) + ranks
    tl.store(sorted_token_ids_ptr + destinations, route_offsets, mask=valid_route)
    tl.store(
        expert_ids_ptr + destinations // BLOCK_SIZE_M,
        ids,
        mask=valid_route & (ranks % BLOCK_SIZE_M == 0),
    )

    # Atomic ranks occupy [0, counts); padding occupies [counts, padded_counts).
    padding_offsets = tl.arange(0, BLOCK_SIZE_M)
    padding_destinations = (
        padded_starts[:, None] + counts[:, None] + padding_offsets[None, :]
    )
    tl.store(
        sorted_token_ids_ptr + padding_destinations,
        NUM_ROUTES,
        mask=(expert_offsets[:, None] < NUM_EXPERTS)
        & (padding_offsets[None, :] < (padded_counts - counts)[:, None]),
    )


@triton.jit
def decode_uint4b8_words(
    word, ROWS: tl.constexpr, COLS: tl.constexpr, compute_type: tl.constexpr
):
    """int32 words of eight K-consecutive UINT4B8 nibbles, low nibble first, to
    [ROWS, COLS] values offset by 2^7 (BF16) or 2^10 (FP16)."""
    magic = INT4_BF16_MAGIC if compute_type == tl.bfloat16 else INT4_FP16_MAGIC
    # Pair j holds nibble j in its low half and nibble j + 4 in its high half.
    pair0 = (word & 0x000F000F) | magic
    pair1 = ((word >> 4) & 0x000F000F) | magic
    pair2 = ((word >> 8) & 0x000F000F) | magic
    pair3 = ((word >> 12) & 0x000F000F) | magic
    low0 = pair0.to(tl.int16).to(compute_type, bitcast=True)
    low1 = pair1.to(tl.int16).to(compute_type, bitcast=True)
    low2 = pair2.to(tl.int16).to(compute_type, bitcast=True)
    low3 = pair3.to(tl.int16).to(compute_type, bitcast=True)
    high0 = (pair0 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    high1 = (pair1 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    high2 = (pair2 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    high3 = (pair3 >> 16).to(tl.int16).to(compute_type, bitcast=True)
    even = tl.join(tl.join(low0, high0), tl.join(low2, high2))
    odd = tl.join(tl.join(low1, high1), tl.join(low3, high3))
    return tl.reshape(tl.join(even, odd), (ROWS, COLS))


__all__ = [
    "INT4_BF16_MAGIC",
    "INT4_FP16_MAGIC",
    "atomic_align_kernel",
    "decode_uint4b8_words",
    "zero_workspace_kernel",
]
