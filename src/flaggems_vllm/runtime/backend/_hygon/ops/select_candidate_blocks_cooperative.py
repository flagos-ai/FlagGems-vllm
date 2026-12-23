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

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.cooperative_topk import _ordered_key
from flaggems_vllm.ops.select_candidate_blocks_cooperative import (
    AUTO_COOPERATIVE_MAX_ROWS,
    RADIX_TOPK_WORKSPACE_SIZE,
    SUPPORTED_K,
    _check_inputs,
    _max_with_nan,
    _pick_score_tile,
    supports_cooperative_candidates,
)

logger = logging.getLogger(__name__)


@triton.jit
def _score_blocks(
    row_logits,
    blocks,
    end,
    width,
    stride_col,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_POW2)
    cols = blocks[:, None] * BLOCK_SIZE + offsets[None, :]
    values = tl.load(
        row_logits + cols * stride_col,
        (offsets[None, :] < BLOCK_SIZE) & (cols < end) & (cols < width),
        other=-float("inf"),
    )
    reduced = tl.reduce(values, 1, _max_with_nan)
    # Pin the block holding the newest token.
    reduced = tl.where(
        (end > 0) & (blocks == (end - 1) // BLOCK_SIZE), float("inf"), reduced
    )
    return reduced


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
    FULL_TILES: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(0)
    blocks = tile * TILE + tl.arange(0, TILE)
    end = tl.load(ends + row)
    limit = tl.minimum(tl.cdiv(tl.maximum(end, 0), BLOCK_SIZE), bound)
    if not DIRECT:
        if tile == 0:
            tl.store(lengths + row, limit)
        if tile * TILE >= limit:
            return
    if FULL_TILES:
        # A contiguous whole tile is safe to read. Mask the live tail in
        # registers so the vector loads are independent of the device length.
        offsets = tile * (TILE * 8) + tl.arange(0, TILE * 8)
        data = tl.load(logits + row * stride_row + offsets)
        data = tl.where(offsets < end, data, -float("inf"))
        reduced = tl.reduce(tl.reshape(data, (TILE, 8)), 1, _max_with_nan)
        reduced = tl.where(
            (end > 0) & (blocks == (end - 1) // 8), float("inf"), reduced
        )
    else:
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
                # For long contiguous rows, sample two separated tiles to
                # reduce underfill without doubling the sort width. Pairwise
                # maxima roughly double the tail probability for sparse hits.
                sample = reduced
                rank = (2 * K * TILE) // limit
                if FULL_TILES:
                    if limit > 32 * K:
                        mid = (limit // (2 * TILE)) * (TILE * 8)
                        extra = tl.load(
                            logits + row * stride_row + mid + tl.arange(0, TILE * 8)
                        )
                        other = tl.max(tl.reshape(extra, (TILE, 8)), 1)
                        sample = tl.maximum(reduced, other)
                        rank = (4 * K * TILE) // limit
                sample = tl.sort(sample, descending=True)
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
            # The bounded keys fit in registers. Find the largest unsigned
            # threshold with at least K survivors, avoiding contended histograms.
            # Probe a four-exponent interval around a real candidate. Use it
            # only when the exact counts bracket the kth key.
            anchor = tl.max(tl.where(j == 0, key, 0), 0)
            low = ((anchor & 0xFF800000) - 0x00800000).to(tl.uint32)
            high = (low + 0x02000000).to(tl.uint32)
            above_low = tl.sum((active & (key >= low)).to(tl.int32), 0)
            above_high = tl.sum((active & (key >= high)).to(tl.int32), 0)
            narrow = (low < high) & (above_low >= K) & (above_high < K)
            prefix = tl.where(narrow, low, 0).to(tl.uint32)
            for bit in range(tl.where(narrow, 24, 31), -1, -1):
                pivot = prefix + (tl.full((), 1, tl.uint32) << bit)
                count_ge = tl.sum((active & (key >= pivot)).to(tl.int32), 0)
                prefix = tl.where(count_ge >= K, pivot, prefix)
            need = K - tl.sum((active & (key > prefix)).to(tl.int32), 0)
            active &= key == prefix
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


@lru_cache(maxsize=128)
def _launch_plan(device, rows, width, k):
    # Only full-width aligned FP32 decode uses this plan. Shape and device
    # determine all launch constants. Never retain tensors or stream handles.
    return {}


def _launch(plan, kernel, grid, warps, *args):
    if plan is None:
        kernel[grid](*args, num_warps=warps)
        return
    run = plan.get(kernel)
    if run is None:
        compiled = kernel[grid](*args, num_warps=warps)
        # Triton's compiled runner resolves the current stream on each call.
        plan[kernel] = compiled[(grid + (1, 1))[:3]]
    else:
        run(*args)


def select_candidate_blocks_cooperative(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    workspace: torch.Tensor | None = None,
    max_seq_len: int | None = None,
) -> None:
    """Select candidate blocks on BW1000. max_seq_len bounds blocks per row."""
    logger.debug("GEMS_HYGON SELECT_CANDIDATE_BLOCKS_COOPERATIVE")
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

    if max_seq_len is not None and max_seq_len < 0:
        raise ValueError("max_seq_len must be a non-negative upper bound in blocks")
    bound = nblocks if max_seq_len is None else min(nblocks, max_seq_len)
    direct = bound <= k
    sampled = bound > 8192
    scores = lengths = state = None
    if not direct:
        # Live bounds change during decode. Per-call allocations are stream-safe
        # and avoid caching one score tensor for every distinct length.
        scores = torch.empty((rows, bound), device=logits.device, dtype=logits.dtype)
        lengths = torch.empty((rows,), device=row_ends.device, dtype=row_ends.dtype)
    if sampled:
        state = torch.empty((rows, 2), device=logits.device, dtype=torch.int32)

    tile, warps = (512, 8) if sampled else _pick_score_tile(bound)
    tiles = triton.cdiv(k if direct else bound, tile)
    full_tiles = block_size == 8 and logits.stride(1) == 1 and tiles * tile * 8 <= width
    plan = None
    if (
        sampled
        and full_tiles
        and bound * 8 == width
        and logits.stride(0) == width
        and logits.data_ptr() % 16 == 0
        and row_ends.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
    ):
        plan = _launch_plan(logits.device, rows, width, k)
    _launch(
        plan,
        _score_kernel,
        (tiles, rows),
        warps,
        logits,
        row_ends,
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
        full_tiles,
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
            and workspace.data_ptr() % 16 == 0
        ):
            candidates = workspace.view(-1)[: rows * cap * 4].view(torch.int32)
        else:
            candidates = torch.empty(
                (rows, cap), device=scores.device, dtype=torch.int32
            )
        block = 256 if 1 < rows <= 4 else 512
        parts = min(triton.cdiv(bound, block), max(16, 512 // rows))
        _launch(
            plan,
            _compact_kernel,
            (parts, rows),
            4,
            scores,
            lengths,
            state,
            candidates,
            bound,
            cap,
            parts,
            block,
        )
    else:
        cap = triton.next_power_of_2(bound)
        candidates = None
    _launch(
        plan,
        _select_kernel,
        (rows,),
        8,
        scores,
        lengths,
        out,
        state,
        candidates,
        bound,
        k,
        cap,
        sampled,
    )
