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

"""Ascend decode candidate selection over the live prefix of padded rows."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.select_candidate_blocks_cooperative import (
    AUTO_COOPERATIVE_MAX_ROWS,
    RADIX_TOPK_WORKSPACE_SIZE,
    SUPPORTED_K,
    _check_inputs,
    _finalize_candidates_kernel,
    _max_with_nan,
    supports_cooperative_candidates,
)
from flaggems_vllm.runtime.backend._ascend.ops.persistent_topk import (
    _RADIX_ROW_SLOTS,
    _merge_segments,
    _psegmerge_seg_sort,
    _segmerge_probe,
    _segmerge_sort_config,
    persistent_topk,
    tle,
)

logger = logging.getLogger(__name__)


@triton.jit
def _score_prefix_8(
    logits,
    ends,
    scores,
    lengths,
    width,
    bound,
    stride_row,
    GROUPS: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0) // GROUPS
    group = tl.program_id(0) % GROUPS
    end = tl.minimum(tl.maximum(tl.load(ends + row), 0), width)
    limit = tl.minimum(tl.cdiv(end, 8), bound)
    if group == 0:
        tl.store(lengths + row, limit)
    # The newest block is pinned, so its partial token tail need not
    # participate in the max. Full tiles use contiguous, unmasked loads.
    for start in tl.range(group * TILE, limit, GROUPS * TILE):
        cols = start * 8 + tl.arange(0, TILE * 8)
        values = tl.load(logits + row * stride_row + cols)
        # Three pairwise maxima avoid a generic strided reduction by 8.
        x0, x1 = tl.split(tl.reshape(values, (TILE * 4, 2)))
        x2, x3 = tl.split(tl.reshape(_max_with_nan(x0, x1), (TILE * 2, 2)))
        x4, x5 = tl.split(tl.reshape(_max_with_nan(x2, x3), (TILE, 2)))
        peak = _max_with_nan(x4, x5)
        peak = tl.where(peak != peak, float("inf"), peak)
        blocks = start + tl.arange(0, TILE)
        peak = tl.where(blocks == limit - 1, float("inf"), peak)
        tl.store(scores + row * bound + blocks, peak)


@triton.jit(do_not_specialize=["width", "bound"])
def _score_prefix(
    logits,
    ends,
    scores,
    lengths,
    out,
    stride_row,
    stride_col,
    width,
    bound,
    BLOCK: tl.constexpr,
    PAD: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    DIRECT: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * TILE
    end = tl.minimum(tl.maximum(tl.load(ends + row), 0), width)
    limit = tl.minimum(tl.cdiv(end, BLOCK), bound)
    if not DIRECT:
        if start == 0:
            tl.store(lengths + row, limit)
        if start >= limit:
            return

    blocks = start + tl.arange(0, TILE)
    lane = tl.arange(0, PAD)
    cols = blocks[:, None] * BLOCK + lane[None, :]
    base = logits + row.to(tl.int64) * stride_row
    values = tl.load(
        base + cols * stride_col,
        (lane[None, :] < BLOCK) & (cols < end),
        other=-float("inf"),
    )
    # Use native reductions. A NaN lane must win even on hardware whose
    # floating-point max ignores NaNs.
    bits = values.to(tl.int32, bitcast=True)
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    peak = tl.max(tl.where(nan, float("inf"), values), 1)
    peak = tl.where(blocks == limit - 1, float("inf"), peak)
    if DIRECT:
        ids = tl.where((blocks < limit) & (peak != -float("inf")), blocks, -1)
        tl.store(out + row * K + blocks, ids, blocks < K)
    else:
        tl.store(scores + row * bound + blocks, peak)


@triton.jit
def _short_rows(scores, lengths, out, bound, K: tl.constexpr):
    row = tl.program_id(0)
    limit = tl.load(lengths + row)
    if limit <= K:
        ids = tl.arange(0, K)
        values = tl.load(scores + row * bound + ids, ids < limit, other=-float("inf"))
        tl.store(out + row * K + ids, tl.where(values != -float("inf"), ids, -1))


@triton.jit
def _sample_cutoff(scores, lengths, cutoffs, bound):
    row = tl.program_id(0)
    n = tl.load(lengths + row)
    # At 32768 blocks or more the target sample rank fits in 512.
    if n >= 32768:
        x = tl.load(scores + row * bound + tl.arange(0, 4096))
        props = tle.dsa.ascend.raw(
            "sort_1d_pack",
            x,
            tl.zeros([12288], tl.float32),
            True,
            512,
            0,
            1,
            out=tl.zeros([1024], tl.float32),
        )
        # Aim between k and the 4096-slot capacity. The hardware emits
        # interleaved (value, index) pairs, with values at even positions.
        rank = (2880 * 4096) // n
        cutoff = tl.sum(tl.gather(props, (rank * 2)[None], 0), 0)
        tl.store(cutoffs + row, cutoff)


@triton.jit
def _compact(scores, lengths, cutoffs, values, indices, counts, bound):
    row = tl.program_id(0)
    n = tl.load(lengths + row)
    total = tl.zeros((), tl.int32)
    used = tl.zeros((), tl.int32)
    if n >= 32768:
        cutoff = tl.load(cutoffs + row)
        for start in tl.range(0, n, 4096):
            ids = start + tl.arange(0, 4096)
            x = tl.load(scores + row * bound + ids, ids < n, other=-float("inf"))
            # CMPMODE 4 is >=. Keep ties and use the same packed predicate
            # to gather both scores and original block IDs.
            mask = tle.dsa.ascend.raw(
                "compare_scalar",
                x,
                cutoff,
                4,
                4096,
                out=tl.zeros([128], tl.uint32),
            )
            tl.debug_barrier()
            vals, cnt = tle.dsa.ascend.raw(
                "gather_mask_custom_pattern",
                x,
                mask,
                True,
                4096,
                1,
                1,
                8,
                1,
                out=[tl.zeros([4096], tl.float32), tl.zeros([1], tl.int64)],
            )
            idx, _ = tle.dsa.ascend.raw(
                "gather_mask_custom_pattern",
                ids,
                mask,
                True,
                4096,
                1,
                1,
                8,
                1,
                out=[tl.zeros([4096], tl.int32), tl.zeros([1], tl.int64)],
            )
            count = tl.sum(cnt.to(tl.int32), 0)
            # Keep each DMA destination aligned to 32 bytes.
            padded = (count + 7) // 8 * 8
            if used + padded <= 4096:
                lane = tl.arange(0, 4096)
                dst = row * 4096 + used + lane
                tl.store(
                    values + dst,
                    tl.where(lane < count, vals, -float("inf")),
                    lane < padded,
                )
                tl.store(indices + dst, idx, lane < padded)
            used += padded
            total += count
    # At least k entries beat every discarded score, and none may have
    # been truncated. Otherwise zero requests a full segmented selection.
    tl.store(counts + row, tl.where((total >= 2048) & (used <= 4096), used, 0))


@triton.jit
def _sort_candidates(x, ids):
    props = tle.dsa.ascend.raw(
        "sort_1d_pack",
        x,
        tl.zeros([16384], tl.float32),
        True,
        2048,
        0,
        0,
        out=tl.zeros([4096], tl.float32),
    )
    vals, pos = tle.dsa.ascend.raw(
        "unpack_sort",
        props,
        2048,
        out=[tl.zeros([2048], tl.float32), tl.zeros([2048], tl.int32)],
    )
    selected = tl.gather(ids.to(tl.float32, bitcast=True), pos, 0)
    return vals, selected.to(tl.int32, bitcast=True)


@triton.jit
def _finish_candidates(scores, lengths, values, indices, counts, out, bound):
    row = tl.program_id(0)
    n = tl.load(lengths + row)
    used = tl.load(counts + row)
    lane = tl.arange(0, 2048)
    # lengths is private scratch. Only unresolved rows retain a length
    # for the subsequent sort and merge launches during graph replay.
    if (n <= 2048) | (used > 0):
        tl.store(lengths + row, 0)
    if n <= 2048:
        short = tl.load(scores + row * bound + lane, lane < n, other=-float("inf"))
        tl.store(out + row * 2048 + lane, tl.where(short != -float("inf"), lane, -1))
    elif used > 0:
        offsets = tl.arange(0, 4096)
        x = tl.load(values + row * 4096 + offsets, offsets < used, other=-float("inf"))
        ids = tl.load(indices + row * 4096 + offsets, offsets < used, other=-1)
        best, selected = _sort_candidates(x, ids)
        tl.store(out + row * 2048 + lane, tl.where(best != -float("inf"), selected, -1))


def _sample_select(scores, lengths, out, bound):
    rows = scores.shape[0]
    cutoffs = torch.empty(rows, device=scores.device, dtype=torch.float32)
    counts = torch.empty(rows, device=scores.device, dtype=torch.int32)
    values = torch.empty((rows, 4096), device=scores.device, dtype=torch.float32)
    indices = torch.empty((rows, 4096), device=scores.device, dtype=torch.int32)
    _sample_cutoff[(rows,)](scores, lengths, cutoffs, bound)
    _compact[(rows,)](
        scores, lengths, cutoffs, values, indices, counts, bound, multibuffer=False
    )
    _finish_candidates[(rows,)](
        scores, lengths, values, indices, counts, out, bound, multibuffer=False
    )
    _select_segments(scores, lengths, out, 2048, bound, retry=True)


def _select_segments(scores, lengths, out, k, bound, retry=False):
    rows = scores.shape[0]
    # With one row per vector core, smaller segments let more cores
    # cooperate on a short live prefix. Otherwise reduce merge traffic.
    seg = 2048 if k == 2048 and 20 < rows <= 40 else 4096
    segs = triton.cdiv(bound, seg)
    props = torch.empty((rows, segs, 2 * k), device=scores.device, dtype=torch.float32)
    counts = torch.empty((rows, segs), device=scores.device, dtype=torch.int32)
    impl, tmp = _segmerge_sort_config(seg, k)
    if not retry:
        _short_rows[(rows,)](scores, lengths, out, bound, K=k)
    _psegmerge_seg_sort[(40,)](
        scores,
        lengths,
        props,
        counts,
        bound,
        1,
        0,
        rows * segs,
        segs,
        TOPK=k,
        SEG=seg,
        GRID=40,
        TMP_SZ=tmp,
        SORT_IMPL=impl,
        RETRY_ROWS=rows if retry else 0,
    )
    _merge_segments(
        props,
        counts,
        out,
        k,
        filter_padding=True,
        retry_lengths=lengths if retry else None,
    )


def select_candidate_blocks_cooperative(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    workspace: torch.Tensor | None = None,
    max_seq_len: int | None = None,
) -> None:
    """Select decode blocks on Ascend. max_seq_len bounds the prefix in blocks."""
    logger.debug("GEMS_ASCEND SELECT_CANDIDATE_BLOCKS_COOPERATIVE")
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
    # Cap each input tile at 2048 fp32 lanes for the vector core's local
    # buffers. Direct writes must cover every padding slot, even for bound=0.
    pad = triton.next_power_of_2(block_size)
    tile = max(1, (1024 if logits.stride(1) != 1 else 2048) // pad)
    if direct:
        tile = min(tile, k)
    scores = lengths = None
    if not direct:
        # Reserve the whole last tile. Ascend can lower a masked store
        # to a full vector write, which must not spill into the next row.
        # Only the live prefix in lengths participates in selection.
        bound = triton.cdiv(bound, tile) * tile
        scores = torch.empty((rows, bound), device=logits.device, dtype=torch.float32)
        lengths = torch.empty(rows, device=logits.device, dtype=torch.int32)

    if (
        not direct
        and block_size == 8
        and logits.is_contiguous()
        and width % 8192 == 0
        and bound % 1024 == 0
        and logits.numel() < 2**31
    ):
        # A 910B4 has 40 vector cores. Stripe larger batches so the last
        # partial wave does not hold up the entire score pass.
        groups = 5 if rows > 40 else 40 // rows
        _score_prefix_8[(rows * groups,)](
            logits,
            row_ends,
            scores,
            lengths,
            width,
            bound,
            logits.stride(0),
            GROUPS=groups,
            TILE=1024,
        )
    else:
        grid = (rows, triton.cdiv(k if direct else bound, tile))
        _score_prefix[grid](
            logits,
            row_ends,
            scores,
            lengths,
            out,
            logits.stride(0),
            logits.stride(1),
            width,
            bound,
            BLOCK=block_size,
            PAD=pad,
            K=k,
            TILE=tile,
            DIRECT=direct,
        )
    if direct:
        return

    if bound <= 131072 and _segmerge_probe():
        if (
            rows > 40
            and k == 2048
            and bound >= 32768
            and hasattr(tle.dsa.ascend.custom_ops, "compare_scalar")
            and hasattr(tle.dsa.ascend.custom_ops, "gather_mask_custom_pattern")
        ):
            return _sample_select(scores, lengths, out, bound)
        return _select_segments(scores, lengths, out, k, bound)

    # Keep all rows in one radix batch, including 64-row decode where
    # vLLM's standard 1 MiB workspace only accommodates 61 rows.
    size = rows * _RADIX_ROW_SLOTS * 4
    if (
        workspace is None
        or workspace.numel() < size
        or not workspace.is_contiguous()
        or workspace.storage_offset() % 4
    ):
        workspace = torch.empty(size, device=logits.device, dtype=torch.uint8)
    else:
        workspace = workspace.view(-1)[:size]
    persistent_topk(scores, lengths, out, workspace, k, bound)
    # Ascend's trivial top-k emits every in-range id, including -inf blocks.
    _finalize_candidates_kernel[(rows, triton.cdiv(k, 512))](
        out, scores, lengths, bound, k, 512
    )
