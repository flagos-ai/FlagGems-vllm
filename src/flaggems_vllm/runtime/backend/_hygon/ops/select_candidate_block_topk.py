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

"""Exact row-prefix top-k for DeepSeek candidate-block scores on BW1000."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.cooperative_topk import _ordered_key
from flaggems_vllm.ops.select_candidate_blocks_cooperative import (
    _pick_score_tile,
    _score_blocks,
)


@triton.jit(do_not_specialize=["width", "bound"])
def _score_kernel(
    logits,
    ends,
    scores,
    lengths,
    out,
    state,
    stride_row,
    stride_col,
    width,
    bound,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    DIRECT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    blocks = tile * TILE + tl.arange(0, TILE)
    end = tl.load(ends + row)
    limit = tl.minimum(tl.cdiv(tl.maximum(end, 0), BLOCK_SIZE), bound)
    if not DIRECT:
        if tile == 0:
            tl.store(lengths + row, limit)
        if tile * TILE >= limit:
            return
    reduced = _score_blocks(
        logits + row * stride_row,
        blocks,
        end,
        width,
        stride_col,
        BLOCK_SIZE,
        BLOCK_POW2,
    )
    if DIRECT:
        tl.store(
            out + row * K + blocks,
            tl.where((blocks < limit) & (reduced != -float("inf")), blocks, -1),
            blocks < K,
        )
    else:
        tl.store(scores + row * bound + blocks, reduced, blocks < limit)
        if state is not None and tile == 0:
            # Target 2k survivors. Only a verified count in [k, 4k] permits
            # selection from the bounded buffer, independent of score distribution.
            if limit > 4 * K:
                sample = tl.sort(reduced, descending=True)
                sample_size = tl.minimum(limit, TILE)
                rank = (2 * K * sample_size) // limit
                pivot = tl.gather(sample, rank[None], axis=0).reshape(())
                tl.store(state + row * 2, pivot.to(tl.int32, bitcast=True))
            tl.store(state + row * 2 + 1, 0)


@triton.jit
def _compact_kernel(
    scores,
    lengths,
    state,
    candidates,
    width,
    CAP: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    part = tl.program_id(0)
    n = tl.load(lengths + row)
    if n > CAP:
        pivot = tl.load(state + row * 2).to(tl.float32, bitcast=True)
        for start in range(part * BLOCK, n, PARTS * BLOCK):
            i = start + tl.arange(0, BLOCK)
            x = tl.load(
                scores + row.to(tl.int64) * width + i, i < n, other=-float("inf")
            )
            keep = (i < n) & (_ordered_key(x) >= _ordered_key(pivot))
            count = tl.sum(keep.to(tl.int32), 0)
            base = tl.atomic_add(state + row * 2 + 1, count, sem="relaxed")
            pos = base + tl.cumsum(keep.to(tl.int32)) - 1
            tl.store(candidates + row * CAP + pos, i, keep & (pos < CAP))


@triton.jit
def _exact_radix(row_scores, n, row_out, K: tl.constexpr, BLOCK: tl.constexpr):
    # A biased sample or a large boundary tie can miss the bounded fast path.
    # Find the exact kth FP32 key over the entire prefix, four bytes MSB first.
    prefix = tl.full((), 0, tl.uint32)
    need = K
    bins = tl.arange(0, 256)
    lane = tl.arange(0, BLOCK)
    for byte in tl.static_range(4):
        shift = 24 - 8 * byte
        hist = tl.full((256,), 0, tl.int32)
        for start in range(0, n, BLOCK):
            i = start + lane
            x = tl.load(row_scores + i, i < n, other=-float("inf"))
            key = _ordered_key(x)
            valid = i < n
            if byte > 0:
                valid &= (key >> (shift + 8)) == (prefix >> (shift + 8))
            hist += tl.histogram(((key >> shift) & 255).to(tl.int32), 256, mask=valid)
        suffix = tl.cumsum(hist, reverse=True)
        digit = tl.max(tl.where(suffix >= need, bins, 0), 0)
        need -= tl.sum(tl.where(bins > digit, hist, 0), 0)
        prefix |= digit.to(tl.uint32) << shift

    pos = 0
    ties = 0
    for end in range(n, 0, -BLOCK):
        # Visit newest ids first to retain the pinned block on a +inf tie.
        i = end - 1 - lane
        x = tl.load(row_scores + i, i >= 0, other=-float("inf"))
        key = _ordered_key(x)
        eq = (i >= 0) & (key == prefix)
        take = (i >= 0) & (
            (key > prefix) | (eq & (ties + tl.cumsum(eq.to(tl.int32)) <= need))
        )
        slot = pos + tl.cumsum(take.to(tl.int32)) - 1
        tl.store(row_out + slot, tl.where(x != -float("inf"), i, -1), take)
        pos += tl.sum(take.to(tl.int32), 0)
        ties += tl.sum(eq.to(tl.int32), 0)


@triton.jit
def _select_kernel(
    scores,
    lengths,
    out,
    state,
    candidates,
    width,
    K: tl.constexpr,
    CAP: tl.constexpr,
    SAMPLED: tl.constexpr,
):
    row = tl.program_id(0)
    n = tl.load(lengths + row)
    row_scores = scores + row.to(tl.int64) * width
    row_out = out + row * K
    if n <= K:
        j = tl.arange(0, K)
        x = tl.load(row_scores + j, j < n, other=-float("inf"))
        tl.store(row_out + j, tl.where(x != -float("inf"), j, -1))
    else:
        count = n
        if SAMPLED:
            if n > CAP:
                count = tl.load(state + row * 2 + 1)
        if (count >= K) & (count <= CAP):
            j = tl.arange(0, CAP)
            i = j
            if SAMPLED:
                if n > CAP:
                    i = tl.load(candidates + row * CAP + j, j < count, other=0)
            x = tl.load(row_scores + i, j < count, other=-float("inf"))
            key = _ordered_key(x)
            active = j < count
            need = K
            bins = tl.arange(0, 256)
            prefix = tl.full((), 0, tl.uint32)
            for byte in tl.static_range(4):
                shift = 24 - 8 * byte
                digits = ((key >> shift) & 255).to(tl.int32)
                hist = tl.histogram(digits, 256, mask=active)
                suffix = tl.cumsum(hist, reverse=True)
                digit = tl.max(tl.where(suffix >= need, bins, 0), 0)
                need -= tl.sum(tl.where(bins > digit, hist, 0), 0)
                prefix |= digit.to(tl.uint32) << shift
                active &= digits == digit
            newest = active & (i == n - 1)
            tied = active & ~newest
            tie_slots = need - tl.sum(newest.to(tl.int32), 0)
            take = (
                ((j < count) & (key > prefix))
                | newest
                | (tied & (tl.cumsum(tied.to(tl.int32)) <= tie_slots))
            )
            slot = tl.cumsum(take.to(tl.int32)) - 1
            tl.store(row_out + slot, tl.where(x != -float("inf"), i, -1), take)
        else:
            _exact_radix(row_scores, n, row_out, K, 2048)


def select_candidate_blocks_hygon(logits, ends, block_size, out, workspace, bound):
    rows, width = logits.shape
    k = out.shape[1]
    direct = bound <= k
    sampled = bound > 8192
    scores = lengths = state = None
    if not direct:
        # Live bounds change during decode. Per-call allocations are stream-safe
        # and avoid caching one score tensor for every distinct length.
        scores = torch.empty((rows, bound), device=logits.device, dtype=logits.dtype)
        lengths = torch.empty((rows,), device=ends.device, dtype=ends.dtype)
    if sampled:
        state = torch.empty((rows, 2), device=logits.device, dtype=torch.int32)

    tile, warps = _pick_score_tile(bound)
    tiles = triton.cdiv(k if direct else bound, tile)
    _score_kernel[(rows, tiles)](
        logits,
        ends,
        scores,
        lengths,
        out,
        state,
        logits.stride(0),
        logits.stride(1),
        width,
        bound,
        block_size,
        triton.next_power_of_2(block_size),
        k,
        tile,
        direct,
        num_warps=warps,
    )
    if direct:
        return

    if sampled:
        cap = 4 * k
        # Reuse the caller buffer when the full set of per-row slices fits.
        if (
            workspace is not None
            and workspace.numel() >= rows * cap * 4
            and workspace.is_contiguous()
            and workspace.data_ptr() % 4 == 0
        ):
            candidates = workspace.view(-1)[: rows * cap * 4].view(torch.int32)
        else:
            candidates = torch.empty(
                (rows, cap), device=scores.device, dtype=torch.int32
            )
        parts = min(triton.cdiv(bound, 512), max(16, 128 // rows))
        _compact_kernel[(parts, rows)](
            scores,
            lengths,
            state,
            candidates,
            bound,
            cap,
            parts,
            512,
            num_warps=4,
        )
    else:
        cap = triton.next_power_of_2(bound)
        candidates = None
    _select_kernel[(rows,)](
        scores, lengths, out, state, candidates, bound, k, cap, sampled, num_warps=8
    )
