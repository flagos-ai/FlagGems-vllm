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

"""Block scoring and exact refinement of the kth score bucket on MUSA."""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.cooperative_topk import _ordered_key
from flaggems_vllm.ops.select_candidate_blocks_cooperative import (
    RADIX_TOPK_WORKSPACE_SIZE,
    _block_scores_kernel,
    _check_inputs,
    _max_with_nan,
)
from flaggems_vllm.ops.select_candidate_blocks_cooperative import (
    select_candidate_blocks_cooperative as _generic_select,
)
from flaggems_vllm.ops.select_candidate_blocks_cooperative import (
    supports_cooperative_candidates,
)
from flaggems_vllm.runtime.backend._mthreads.ops.cooperative_topk import HAS_TLE, tle

if HAS_TLE:
    from flaggems_vllm.runtime.backend._mthreads.ops.cooperative_topk import (
        _sum_matches,
    )

logger = logging.getLogger(__name__)


@triton.jit
def _small_select(scores, lengths, out, width, K: tl.constexpr, TILE: tl.constexpr):
    # One vector fits the row. Avoid persistent_topk's TLE allocation on MUSA.
    row = tl.program_id(0)
    n = tl.load(lengths + row)
    i = tl.arange(0, TILE)
    x = tl.load(scores + row * width + i, i < n, other=-float("inf"))
    ids = tl.where(x != -float("inf"), i, -1)
    if n <= K:
        tl.store(out + row * K + i, ids, i < n)
        return
    key = _ordered_key(x)
    prefix = tl.full((), 0, tl.uint32)
    for bit in range(31, -1, -1):
        pivot = prefix | (tl.full((), 1, tl.uint32) << bit)
        count = tl.sum(((i < n) & (key >= pivot)).to(tl.int32), 0)
        prefix = tl.where(count >= K, pivot, prefix)
    above = (i < n) & (key > prefix)
    need = K - tl.sum(above.to(tl.int32), 0)
    equal = (i < n) & (key == prefix)
    take = above | (equal & (tl.cumsum(equal.to(tl.int32), reverse=True) <= need))
    pos = tl.cumsum(take.to(tl.int32)) - 1
    tl.store(out + row * K + pos, ids, take)


@triton.jit
def _bucket(x):
    # Concentrate bins near positive block maxima. Keep NaNs above +inf.
    q = (tl.minimum(tl.maximum(x, 0.0), 3.96875) * 64).to(tl.int32)
    return tl.where(x != x, 255, q)


@triton.jit
def _score(
    logits,
    ends,
    scores,
    hist,
    out,
    width,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(1)
    p = tl.program_id(0)
    end = tl.load(ends + row)
    n = tl.cdiv(tl.maximum(0, tl.minimum(end, width * 8)), 8)
    bins = tl.arange(0, 256)
    dst = hist + (row * PARTS + p) * 256
    start = p * TILE
    if start >= tl.maximum(n, K):
        if n > K:
            tl.store(dst + bins, 0)
        return
    shm = tle.gpu.alloc(
        [256], tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False
    )
    ptr = tle.gpu.local_ptr(shm, (0,))
    tl.store(ptr + bins, 0)
    tl.debug_barrier()
    for offset in range(start, tl.maximum(n, K), PARTS * TILE):
        col = offset * 8 + tl.arange(0, TILE * 8)
        values = tl.load(logits + row.to(tl.int64) * width * 8 + col)
        values = tl.where(col < end, values, -float("inf"))
        ids = offset + tl.arange(0, TILE)
        x = tl.reduce(tl.reshape(values, (TILE, 8)), 1, _max_with_nan)
        x = tl.where((end > 0) & (ids == (end - 1) // 8), float("inf"), x)
        if n <= K:
            tl.store(out + row * K + ids, tl.where(x != -float("inf"), ids, -1))
        else:
            tl.store(scores + row.to(tl.int64) * width + ids, x)
            tl.atomic_add(ptr + _bucket(x), 1, mask=ids < n, sem="relaxed", scope="cta")
    tl.debug_barrier()
    if n > K:
        tl.store(dst + bins, tl.load(ptr + bins))


@triton.jit
def _threshold(hist, ends, state, K: tl.constexpr, PARTS: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(ends + row) <= K * 8:
        return
    p = tl.arange(0, PARTS)
    bins = tl.arange(0, 256)
    total = tl.sum(tl.load(hist + (row * PARTS + p[:, None]) * 256 + bins[None, :]), 0)
    suffix = tl.cumsum(total, reverse=True)
    hit = (suffix >= K) & (suffix - total < K)
    digit, above, equal = tl.reduce(
        (
            tl.where(hit, bins, 0),
            tl.where(hit, suffix - total, 0),
            tl.where(hit, total, 0),
        ),
        0,
        _sum_matches,
    )
    # Two independent cursors reserve output positions and boundary candidates.
    base = state + row * 5
    tl.store(base, digit)
    tl.store(base + 1, above)
    tl.store(base + 2, equal)
    tl.store(base + 3, 0)
    tl.store(base + 4, 0)


@triton.jit
def _compact(
    scores,
    ends,
    state,
    out,
    keys,
    ids,
    width,
    K: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    start = tl.program_id(0) * BLOCK
    n = tl.minimum(tl.cdiv(tl.maximum(tl.load(ends + row), 0), 8), width)
    if (n <= K) | (start >= n):
        return
    base = state + row * 5
    digit = tl.load(base)
    ne = tl.load(base + 2)
    i = start + tl.arange(0, BLOCK)
    x = tl.load(scores + row.to(tl.int64) * width + i, i < n, other=-float("inf"))
    q = _bucket(x)
    above = (i < n) & (q > digit)
    eq = (i < n) & (q == digit) & (ne <= CAP)
    rank, count = tle.cumsum(above.to(tl.int32) + (eq.to(tl.int32) << 16), axis=0)
    a = tl.atomic_add(base + 3, count & 65535, sem="relaxed")
    e = tl.atomic_add(base + 4, count >> 16, sem="relaxed")
    tl.store(out + row * K + a + (rank & 65535), i, above)
    pos = row * CAP + e + (rank >> 16)
    tl.store(keys + pos, _ordered_key(x), eq)
    tl.store(ids + pos, i, eq)


@triton.jit
def _finish(
    scores,
    ends,
    state,
    out,
    keys,
    ids,
    width,
    K: tl.constexpr,
    CAP: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(1)
    part = tl.program_id(0)
    n = tl.minimum(tl.cdiv(tl.maximum(tl.load(ends + row), 0), 8), width)
    if n <= K:
        return
    base = state + row * 5
    digit = tl.load(base)
    na = tl.load(base + 1)
    ne = tl.load(base + 2)
    dst = out + row * K + na
    need = K - na
    src = scores + row.to(tl.int64) * width
    if ne <= CAP:
        q = part * TILE + tl.arange(0, TILE)
        j = tl.arange(0, CAP)
        query = tl.load(keys + row * CAP + q, q < ne, other=0)
        other = tl.load(keys + row * CAP + j, j < ne, other=0)
        idx = tl.load(ids + row * CAP + q, q < ne, other=0)
        other_id = tl.load(ids + row * CAP + j, j < ne, other=0)
        higher = (other[None, :] > query[:, None]) | (
            (other[None, :] == query[:, None]) & (other_id[None, :] > idx[:, None])
        )
        rank = tl.sum(((j[None, :] < ne) & higher).to(tl.int32), 1)
        tl.store(
            dst + rank, tl.where(query == 0x007FFFFF, -1, idx), (q < ne) & (rank < need)
        )
    elif part == 0:
        # An oversized boundary bucket must be refined without truncation.
        lane = tl.arange(0, 1024)
        prefix = tl.full((), 0, tl.uint32)
        bins = tl.arange(0, 256)
        for byte in tl.static_range(4):
            shift = 24 - 8 * byte
            hist = tl.full((256,), 0, tl.int32)
            for start in range(0, n, 1024):
                i = start + lane
                x = tl.load(src + i, i < n, other=0.0)
                key = _ordered_key(x)
                valid = (i < n) & (_bucket(x) == digit)
                if byte > 0:
                    valid &= (key >> (shift + 8)) == (prefix >> (shift + 8))
                hist += tl.histogram(
                    ((key >> shift) & 255).to(tl.int32), 256, mask=valid
                )
            digit8 = tl.max(tl.where(tl.cumsum(hist, reverse=True) >= need, bins, 0), 0)
            need -= tl.sum(tl.where(bins > digit8, hist, 0), 0)
            prefix |= digit8.to(tl.uint32) << shift
        written = 0
        for end in range(n, 0, -1024):
            i = end - 1 - lane
            x = tl.load(src + i, i >= 0, other=0.0)
            key = _ordered_key(x)
            valid = (i >= 0) & (_bucket(x) == digit)
            tie = valid & (key == prefix)
            take = valid & (
                (key > prefix) | (tie & (tl.cumsum(tie.to(tl.int32)) <= need))
            )
            pos = written + tl.cumsum(take.to(tl.int32)) - 1
            tl.store(dst + pos, tl.where(x != -float("inf"), i, -1), take)
            written += tl.sum(take.to(tl.int32), 0)
            need -= tl.sum(tie.to(tl.int32), 0)


@lru_cache(maxsize=128)
def _launch_plan(device, rows, width, k):
    # Only aligned tensors use this plan. Keep no tensor or stream references.
    return {}


def _launch(plan, kernel, grid, warps, *args):
    run = plan.get(kernel) if plan is not None else None
    if run is None:
        compiled = kernel[grid](
            *args, num_warps=warps, llc_options="-mtgpu-opt-level=1"
        )
        if plan is not None:
            plan[kernel] = compiled[(grid + (1, 1))[:3]]
    else:
        run(*args)


def select_candidate_blocks_cooperative(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    workspace: torch.Tensor | None = None,
) -> None:
    """Select candidate blocks on MUSA, preserving the generic input contract."""
    logger.debug("GEMS_MTHREADS SELECT_CANDIDATE_BLOCKS_COOPERATIVE")
    _check_inputs(logits, row_ends, block_size, out)
    rows, k = out.shape
    width = triton.cdiv(logits.shape[1], block_size)
    small = 0 < width <= 2048 and block_size <= 64
    if not supports_cooperative_candidates(rows, width, k) or not (
        small
        or (
            HAS_TLE
            and block_size == 8
            and logits.is_contiguous()
            and logits.shape[1] % (512 * 8) == 0
            and width > 4 * k
        )
    ):
        return _generic_select(logits, row_ends, block_size, out, workspace)
    if workspace is not None and (
        workspace.dtype != torch.uint8
        or workspace.numel() < RADIX_TOPK_WORKSPACE_SIZE
        or workspace.device != logits.device
    ):
        raise ValueError(
            "select_candidate_blocks_cooperative: workspace must be a uint8 buffer of "
            f">= {RADIX_TOPK_WORKSPACE_SIZE} bytes on the logits device"
        )
    if small:
        scores = torch.empty((rows, width), device=logits.device, dtype=torch.float32)
        lengths = torch.empty(rows, device=logits.device, dtype=torch.int32)
        # The shared scoring kernel also initializes every output slot to -1.
        _block_scores_kernel[(rows, triton.cdiv(width, 128))](
            logits,
            row_ends,
            scores,
            lengths,
            out,
            logits.stride(0),
            logits.stride(1),
            logits.shape[1],
            width,
            block_size,
            triton.next_power_of_2(block_size),
            k,
            128,
        )
        _small_select[(rows,)](
            scores, lengths, out, width, k, triton.next_power_of_2(width)
        )
        return
    ends = row_ends
    # Thin batches need more CTAs per row to saturate S5000.
    parts = 64 if rows <= 4 else 32
    cap = 256
    hist = torch.empty((rows, parts, 256), device=logits.device, dtype=torch.int32)
    scores = torch.empty((rows, width), device=logits.device, dtype=torch.float32)
    # Keep cursors and boundary pairs together in the caller's scratch.
    size = rows * (5 + 2 * cap)
    if (
        workspace is not None
        and workspace.is_contiguous()
        and workspace.data_ptr() % 4 == 0
        and workspace.numel() >= size * 4
    ):
        scratch = workspace.view(-1)[: size * 4].view(torch.int32)
    else:
        scratch = torch.empty(size, device=logits.device, dtype=torch.int32)
    state = scratch[: rows * 5]
    keys = scratch[rows * 5 : rows * (5 + cap)].view(torch.uint32)
    ids = scratch[rows * (5 + cap) :]
    plan = None
    if all(t.data_ptr() % 16 == 0 for t in (logits, ends, out, scratch)):
        plan = _launch_plan(logits.device, rows, width, k)
    _launch(
        plan,
        _score,
        (parts, rows),
        8,
        logits,
        ends,
        scores,
        hist,
        out,
        width,
        k,
        parts,
        512,
    )
    _launch(plan, _threshold, (rows,), 8, hist, ends, state, k, parts)
    _launch(
        plan,
        _compact,
        (width // 512, rows),
        4,
        scores,
        ends,
        state,
        out,
        keys,
        ids,
        width,
        k,
        cap,
        512,
    )
    _launch(
        plan,
        _finish,
        (cap // 8, rows),
        8,
        scores,
        ends,
        state,
        out,
        keys,
        ids,
        width,
        k,
        cap,
        8,
    )
