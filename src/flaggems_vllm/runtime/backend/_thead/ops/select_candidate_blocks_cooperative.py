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

"""Candidate-block selection for DeepSeek-V4.1 decode rows (T-Head backend).

Self-contained reimplementation: this file no longer calls the shared
``flaggems_vllm.cooperative_topk`` entry point. That entry point is built to
handle arbitrary (rows, width, k) shapes, which means a generic dispatch
layer and a `workspace` scratch-buffer protocol sized for cases this op
never actually hits. Here ``nblocks`` (= width // block_size) is fixed by
the model config, so the whole op is specialized to that one shape and
fused into four kernel launches instead of the previous six
(block-scores, histogram, threshold, compact, finish, finalize):

    1. ``_score_hist_kernel`` -- per-block max score (same math as before)
       AND per-partition histogram bucket, in one pass, so the histogram
       step no longer re-reads ``scores`` from HBM after a separate kernel
       wrote it.
    2. ``_threshold_kernel`` -- per-row reduction across partitions'
       histograms to the exact bucket boundary. Unchanged logic.
    3. ``_compact_kernel`` -- ranks "above"/"equal" candidates per partition
       and writes ``out`` directly, reading the already-materialized
       ``scores`` (one value per block) instead of re-reading the raw
       logits (``block_size`` values per block). Rows with ``n <= k`` (every
       valid block is kept, no ranking needed) take a trivial
       ``0..n-1, -1``-padded path instead.
    4. ``_finish_kernel`` -- exact fp32 tie-break among same-bucket
       candidates, also reading ``scores`` rather than the raw logits for
       its rare capacity-overflow fallback.

Because kernels 1/3/4 only ever touch block indices ``< n`` (``n`` is this
row's valid block count, recomputed cheaply from ``row_ends`` in every
kernel that needs it, instead of being materialized into its own buffer),
nothing is ever read or written out of range: there's no separate
"finalize" pass, and no need to pre-fill ``out`` with -1 -- every row always
gets exactly ``k`` writes from kernel 3 (and kernel 4 when ``n > k``).

Known risk, please validate before trusting the output:
``_ordered_key`` below (turning an fp32 value into a monotonically ordered
uint32 for exact tie-breaking) is my own reconstruction of the usual
sign-bit-flip trick -- I did not have the source of the ``_ordered_key``
this file used to import from ``flaggems_vllm.ops.cooperative_topk``. Run
your correctness tests against the baseline's actual candidate sets (not
just the latency benchmark) before relying on this.

``workspace``/``RADIX_TOPK_WORKSPACE_SIZE`` are kept only so existing call
sites that pass ``workspace=...`` (e.g. the benchmark harness) keep
working; the argument is accepted and ignored, since this file no longer
needs the radix-select scratch buffer.

Load balancing: ``_score_hist_kernel`` and ``_compact_kernel`` split each
row's work across ``PARTS`` partitions by its *actual valid length* ``n``,
not by the fixed full ``NBLOCKS``. Splitting off ``NBLOCKS`` means
``chunk = cdiv(NBLOCKS, PARTS)`` can come out >= n whenever the row's real
``n`` is well below ``NBLOCKS`` (true for every shape here except the one
with the longest ``seq_len``) -- in that case only partition 0 ever starts
before ``n`` and does all the real work alone, while the rest of ``PARTS``
sit idle. Splitting off ``n`` instead keeps the intended PARTS-way split
regardless of how short a row's valid range is.

``BLOCK``/``FINISH_TILE`` below are plain hardcoded constants, not
autotuned: an earlier version of this file put ``_block_scores_kernel``'s
tile width under ``triton.autotune`` and measured *worse* arithmetic-mean
speedup than the original hardcoded value, almost certainly because the
per-(nblocks, rows) autotune search on first use wasn't fully amortized by
the benchmark harness's warmup. Tune these two constants by hand if you
want to search further.

Output rows are unsorted and ``-1`` padding may sit anywhere; consumers
treat each row as a set.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024  # unused; kept for call-site compatibility
AUTO_COOPERATIVE_MAX_ROWS = 64
SUPPORTED_K = (512, 1024, 2048)
CAPACITY = 256  # same tie-break capacity budget as the original wide path

# Inner-loop tile widths. Untuned on purpose -- see module docstring.
BLOCK = 128
FINISH_TILE = 64


@triton.jit
def _max_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _bucket(v):
    # Coarse bucket over the expected score range; clipping handles
    # outliers, NaN sinks to the top bucket so it never silently wins.
    bits = v.to(tl.uint32, bitcast=True)
    q = tl.minimum(tl.maximum(v * 32.0 + 128.0, 0.0), 255.0).to(tl.int32)
    return tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 255, q)


@triton.jit
def _ordered_key(v):
    # Monotonic bit-trick: ascending order of the result matches ascending
    # float order for all finite values (flip the sign bit for positives,
    # flip every bit for negatives). See the module docstring's caveat.
    bits = v.to(tl.uint32, bitcast=True)
    flip = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
    return bits ^ flip


@triton.jit
def _packed_ranks(above, equal, BLOCK: tl.constexpr):
    # One cumsum ranks both masks at once: a tile contributes fewer than
    # 65536 items, so the "above" count can't carry into the upper 16 bits
    # holding the "equal" count.
    tl.static_assert(BLOCK < 65536)
    packed = above.to(tl.uint32) + (equal.to(tl.uint32) << 16)
    ranks = tl.cumsum(packed)
    return (ranks & 65535).to(tl.int32), (ranks >> 16).to(tl.int32)


# ---------------------------------------------------------------------------
# Stage 1: per-block max score + per-partition histogram, fused into one
# launch (previously two kernels with a round-trip through `scores`).
# ---------------------------------------------------------------------------
@triton.jit
def _score_hist_kernel(
    logits,
    row_ends,
    scores,
    hist,
    stride_row,
    stride_col,
    PARTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    NBLOCKS: tl.constexpr,
    TILE: tl.constexpr,
):
    p = tl.program_id(0)
    r = tl.program_id(1).to(tl.int64)
    end = tl.load(row_ends + r)
    n = tl.minimum((tl.maximum(end, 0) + BLOCK_SIZE - 1) // BLOCK_SIZE, NBLOCKS)
    # Split THIS ROW'S valid range evenly across PARTS partitions, not the
    # fixed full NBLOCKS range: when the row's actual valid length n is much
    # smaller than NBLOCKS, cdiv(NBLOCKS, PARTS) can produce a chunk >= n, in
    # which case every partition past p=0 starts beyond n and does nothing --
    # all the real work serializes onto a single partition. Chunking off n
    # keeps the intended PARTS-way split regardless of how short n is.
    chunk = (n + PARTS - 1) // PARTS
    part_end = tl.minimum((p + 1) * chunk, n)
    h = tl.full((256,), 0, tl.int32)
    offsets = tl.arange(0, triton.next_power_of_2(BLOCK_SIZE))
    for blk_start in range(p * chunk, part_end, TILE):
        blocks = blk_start + tl.arange(0, TILE)
        valid_blk = blocks < part_end
        cols = blocks[:, None] * BLOCK_SIZE + offsets[None, :]
        values = tl.load(
            logits + r * stride_row + cols * stride_col,
            valid_blk[:, None]
            & (offsets[None, :] < BLOCK_SIZE)
            & (cols < end)
            & (cols < WIDTH),
            other=-float("inf"),
        )
        reduced = tl.reduce(values, 1, _max_with_nan)
        reduced = tl.where(
            (end > 0) & (blocks == (end - 1) // BLOCK_SIZE), float("inf"), reduced
        )
        tl.store(scores + r * NBLOCKS + blocks, reduced, valid_blk)
        h += tl.histogram(_bucket(reduced), 256, mask=valid_blk)
    tl.store(hist + (r * PARTS + p) * 256 + tl.arange(0, 256), h)


# ---------------------------------------------------------------------------
# Stage 2: per-row threshold bucket + per-partition prefix offsets.
# ---------------------------------------------------------------------------
@triton.jit
def _threshold_kernel(hist, state, K: tl.constexpr, PARTS: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, PARTS)
    b = tl.arange(0, 256)
    h = tl.load(hist + (r * PARTS + p[:, None]) * 256 + b[None, :])
    total = tl.sum(h, 0)
    suffix = tl.cumsum(total, reverse=True)
    d = tl.max(tl.where(suffix >= K, b, 0), 0)
    above = tl.sum(tl.where(b[None, :] > d, h, 0), 1)
    equal = tl.load(hist + (r * PARTS + p) * 256 + d)
    base = state + r * (2 * PARTS + 3)
    tl.store(base, d)
    tl.store(base + 1, tl.sum(above))
    tl.store(base + 2, tl.sum(equal))
    tl.store(base + 3 + p, tl.cumsum(above) - above)
    tl.store(base + 3 + PARTS + p, tl.cumsum(equal) - equal)


# ---------------------------------------------------------------------------
# Stage 3: compact -- reads the already-materialized `scores`, not the raw
# logits. Also handles the n <= K rows directly (no ranking needed).
# ---------------------------------------------------------------------------
@triton.jit
def _compact_kernel(
    scores,
    row_ends,
    out,
    state,
    keys,
    indices,
    PARTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NBLOCKS: tl.constexpr,
    K: tl.constexpr,
    CAPACITY: tl.constexpr,
    TILE: tl.constexpr,
):
    p = tl.program_id(0)
    r = tl.program_id(1).to(tl.int64)
    end = tl.load(row_ends + r)
    n = tl.minimum((tl.maximum(end, 0) + BLOCK_SIZE - 1) // BLOCK_SIZE, NBLOCKS)
    if n <= K:
        if p == 0:
            j = tl.arange(0, K)
            tl.store(out + r * K + j, tl.where(j < n, j, -1))
    else:
        base = state + r * (2 * PARTS + 3)
        d = tl.load(base)
        na = tl.load(base + 1)
        ne = tl.load(base + 2)
        ao = tl.load(base + 3 + p)
        eo = tl.load(base + 3 + PARTS + p)
        # Same fix as _score_hist_kernel: split this row's actual valid
        # range n across PARTS partitions, not the fixed full NBLOCKS range.
        chunk = (n + PARTS - 1) // PARTS
        part_end = tl.minimum((p + 1) * chunk, n)
        for blk_start in range(p * chunk, part_end, TILE):
            idx = blk_start + tl.arange(0, TILE)
            valid = idx < part_end
            v = tl.load(scores + r * NBLOCKS + idx, valid, other=-float("inf"))
            q = _bucket(v)
            a = valid & (q > d)
            e = valid & (q == d)
            ar, er = _packed_ranks(a, e, TILE)
            tl.store(out + r * K + ao + ar - 1, idx, a)
            ao += tl.sum(a.to(tl.int32))
            if ne <= CAPACITY:
                tl.store(keys + r * CAPACITY + eo + er - 1, _ordered_key(v), e)
                tl.store(indices + r * CAPACITY + eo + er - 1, idx, e)
                eo += tl.sum(e.to(tl.int32))
            elif ne == K - na:
                tl.store(out + r * K + na + eo + er - 1, idx, e)
                eo += tl.sum(e.to(tl.int32))


# ---------------------------------------------------------------------------
# Stage 4: finish -- exact tie-break, reading `scores` (not raw logits) for
# the rare capacity-overflow fallback too.
# ---------------------------------------------------------------------------
@triton.jit
def _finish_kernel(
    scores,
    row_ends,
    out,
    state,
    keys,
    indices,
    BLOCK_SIZE: tl.constexpr,
    NBLOCKS: tl.constexpr,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    CAPACITY: tl.constexpr,
    TILE: tl.constexpr,
    SCAN: tl.constexpr,
):
    part = tl.program_id(0)
    r = tl.program_id(1).to(tl.int64)
    end = tl.load(row_ends + r)
    n = tl.minimum((tl.maximum(end, 0) + BLOCK_SIZE - 1) // BLOCK_SIZE, NBLOCKS)
    if n <= K:
        return
    base = state + r * (2 * PARTS + 3)
    d = tl.load(base)
    na = tl.load(base + 1)
    ne = tl.load(base + 2)
    remain = K - na
    if ne <= CAPACITY:
        q = part * TILE + tl.arange(0, TILE)
        j = tl.arange(0, CAPACITY)
        valid_q = q < ne
        query = tl.load(keys + r * CAPACITY + q, valid_q, other=0)
        other = tl.load(keys + r * CAPACITY + j, j < ne, other=0)
        higher = (other[None, :] > query[:, None]) | (
            (other[None, :] == query[:, None]) & (j[None, :] < q[:, None])
        )
        rank = tl.sum(((j[None, :] < ne) & higher).to(tl.int32), 1)
        index = tl.load(indices + r * CAPACITY + q, valid_q, other=0)
        tl.store(out + r * K + na + rank, index, valid_q & (rank < remain))
    elif (ne != remain) & (part == 0):
        # Capacity overflow: exact integer-key refinement, re-scanning
        # `scores` (one value per block) rather than the raw logits.
        lo = tl.full((), 4294967295, tl.uint32)
        hi = tl.full((), 0, tl.uint32)
        for start in range(0, n, SCAN):
            i = start + tl.arange(0, SCAN)
            v = tl.load(scores + r * NBLOCKS + i, i < n, other=-float("inf"))
            valid = (i < n) & (_bucket(v) == d)
            key = _ordered_key(v)
            lo = tl.minimum(lo, tl.min(tl.where(valid, key, 4294967295), 0))
            hi = tl.maximum(hi, tl.max(tl.where(valid, key, 0), 0))
        exact = tl.full((), False, tl.int1)
        while (lo < hi) & ~exact:
            mid = lo + ((hi - lo) >> 1)
            cnt = tl.full((), 0, tl.int32)
            for start in range(0, n, SCAN):
                i = start + tl.arange(0, SCAN)
                v = tl.load(scores + r * NBLOCKS + i, i < n, other=-float("inf"))
                valid = (i < n) & (_bucket(v) == d)
                key = _ordered_key(v)
                cnt += tl.sum((valid & (key > mid)).to(tl.int32))
            exact = cnt == remain
            lo = tl.where(cnt >= remain, mid + 1, lo)
            hi = tl.where(cnt < remain, mid, hi)
        ng = tl.full((), 0, tl.int32)
        for start in range(0, n, SCAN):
            i = start + tl.arange(0, SCAN)
            v = tl.load(scores + r * NBLOCKS + i, i < n, other=-float("inf"))
            valid = (i < n) & (_bucket(v) == d)
            key = _ordered_key(v)
            ng += tl.sum((valid & (key > lo)).to(tl.int32))
        pos = na
        ties = tl.full((), 0, tl.int32)
        for start in range(0, n, SCAN):
            i = start + tl.arange(0, SCAN)
            v = tl.load(scores + r * NBLOCKS + i, i < n, other=-float("inf"))
            valid = (i < n) & (_bucket(v) == d)
            key = _ordered_key(v)
            gt = valid & (key > lo)
            eq = valid & (key == lo)
            er = tl.cumsum(eq.to(tl.int32))
            sel = tl.where(
                exact, valid & (key >= lo), gt | (eq & (ties + er <= remain - ng))
            )
            rank = tl.cumsum(sel.to(tl.int32))
            tl.store(out + r * K + pos + rank - 1, i, sel)
            ties += tl.sum(eq.to(tl.int32))
            pos += tl.sum(sel.to(tl.int32))


def supports_cooperative_candidates(num_rows: int, num_blocks: int, k: int) -> bool:
    """Whether `select_candidate_blocks_cooperative` takes `num_rows` rows of
    `num_blocks` blocks and `k` candidates (same bounds as vLLM)."""
    return (
        0 < num_rows <= AUTO_COOPERATIVE_MAX_ROWS
        and k in SUPPORTED_K
        and num_blocks % 4 == 0
    )


def _check_inputs(logits, row_ends, block_size, out):
    if logits.dim() != 2:
        raise ValueError("select_candidate_blocks_cooperative: logits must be 2D")
    if row_ends.dim() != 1 or not row_ends.is_contiguous():
        raise ValueError(
            "select_candidate_blocks_cooperative: row_ends must be contiguous 1D"
        )
    if out.dim() != 2 or not out.is_contiguous():
        raise ValueError(
            "select_candidate_blocks_cooperative: out must be contiguous 2D"
        )
    if not (logits.device == row_ends.device == out.device):
        raise ValueError(
            "select_candidate_blocks_cooperative: tensors must share one device"
        )
    if logits.dtype != torch.float32:
        raise NotImplementedError(
            f"select_candidate_blocks_cooperative: logits must be float32, got {logits.dtype}"
        )
    if row_ends.dtype != torch.int32:
        raise NotImplementedError(
            "select_candidate_blocks_cooperative: row_ends must be int32"
        )
    if out.dtype != torch.int32:
        raise NotImplementedError(
            "select_candidate_blocks_cooperative: out must be int32"
        )
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(
            "select_candidate_blocks_cooperative: block_size must be a positive int"
        )
    rows = logits.shape[0]
    if row_ends.shape[0] != rows or out.shape[0] != rows:
        raise ValueError(
            "select_candidate_blocks_cooperative: row counts of logits/row_ends/out differ"
        )
    if logits.stride(0) < 0 or logits.stride(1) < 0:
        raise NotImplementedError(
            "select_candidate_blocks_cooperative: negative logits strides"
        )


def _select_parts(rows: int) -> int:
    # nblocks here is always far above 16384 (it's the model's fixed full
    # block count), so this always wants the "many small CTAs" split; rows
    # above ~16 already have enough CTAs from the row dimension alone.
    return 8 if rows > 16 else 32


def select_candidate_blocks_cooperative(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    workspace: torch.Tensor | None = None,  # accepted, unused -- see docstring
) -> None:
    """vLLM-aligned `select_candidate_blocks_cooperative` for decode rows.

    Args:
        logits: [rows, width] fp32 logits; row `i` is valid below
            `row_ends[i]`. Any non-negative strides.
        row_ends: Contiguous [rows] int32 row lengths in logits columns.
        block_size: Columns per candidate block.
        out: Contiguous [rows, k] int32 candidate block ids, -1 padded,
            unsorted; see `supports_cooperative_candidates` for the shapes.
        workspace: Ignored. Kept only so existing callers that pass a
            scratch buffer (expecting the old `cooperative_topk`-based
            implementation) don't break.
    """
    logger.debug("GEMS_THEAD SELECT_CANDIDATE_BLOCKS_COOPERATIVE")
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

    device = logits.device
    parts = _select_parts(rows)

    scores = logits.new_empty((rows, nblocks))
    hist = torch.empty((rows, parts, 256), dtype=torch.int32, device=device)
    state = torch.empty((rows, 2 * parts + 3), dtype=torch.int32, device=device)
    keys = torch.empty((rows, CAPACITY), dtype=torch.uint32, device=device)
    indices = torch.empty((rows, CAPACITY), dtype=torch.int32, device=device)

    _score_hist_kernel[(parts, rows)](
        logits,
        row_ends,
        scores,
        hist,
        *logits.stride(),
        PARTS=parts,
        BLOCK_SIZE=block_size,
        WIDTH=width,
        NBLOCKS=nblocks,
        TILE=BLOCK,
    )
    _threshold_kernel[(rows,)](hist, state, K=k, PARTS=parts)
    _compact_kernel[(parts, rows)](
        scores,
        row_ends,
        out,
        state,
        keys,
        indices,
        PARTS=parts,
        BLOCK_SIZE=block_size,
        NBLOCKS=nblocks,
        K=k,
        CAPACITY=CAPACITY,
        TILE=BLOCK,
    )
    _finish_kernel[(triton.cdiv(CAPACITY, FINISH_TILE), rows)](
        scores,
        row_ends,
        out,
        state,
        keys,
        indices,
        BLOCK_SIZE=block_size,
        NBLOCKS=nblocks,
        K=k,
        PARTS=parts,
        CAPACITY=CAPACITY,
        TILE=FINISH_TILE,
        SCAN=BLOCK,
    )
