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

"""Paged QSA selection for Ascend: BF16/INT8 scores, group indices."""

import os
import threading
import warnings
from collections import OrderedDict
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.libdevice as libdevice

from flaggems_vllm.runtime.backend._ascend.ops.persistent_topk import persistent_topk

try:
    # The decode operator owns these two helpers; use it when it is installed.
    from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode import (
        _FILL_BLOCK,
        _fill_visible_indices,
    )
except ImportError:  # pragma: no cover - prefill ships without the decode op
    _FILL_BLOCK = 1024

    @triton.jit
    def _fill_visible_indices(
        visible_blocks_ptr,
        out_ptr,
        TOPK: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        """Write ``0..visible-1`` then ``-1`` for rows the top-k selects whole."""
        row = tl.program_id(0)
        n = tl.load(visible_blocks_ptr + row)
        lane = tl.arange(0, BLOCK)
        out_row = out_ptr + row * TOPK
        for c in tl.static_range(0, (TOPK + BLOCK - 1) // BLOCK):
            pos = c * BLOCK + lane
            tl.store(out_row + pos, pos, mask=pos < n)
            tl.store(out_row + pos, -1, mask=(pos >= n) & (pos < TOPK))


from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (
    _TLE_IMPORT_OK as _TLE_TOPK_OK,
)
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (
    SEGSORT_SEG,
    _run_segsort_route,
)
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (
    _top_k_per_row_prefill as _tle_top_k_with_ranges,
)

# Row window in which the shared pipeline still picks its 2-launch seg-sort
# route (the upstream constant).  Wider batches keep 11-launch threshold
# routing there, so QSA hands them to persistent_topk instead — 2-3 launches
# at a small device cost, without touching the shared operator.
_QSA_SEGSORT_ROWS = 64

# Wider batches used to fall back to persistent_topk (4 launches) because the
# shared pipeline switches to its ~11-launch threshold route past 64 rows.
# Calling the shared seg-sort route directly is cheaper: pad + sort + merge
# (3 launches), same hardware sort.  Measured top-k only: 128x16896 174->129 us,
# 512x16896 563->453 us, 128x8192 68->62 us, 512x8192 243->213 us.
_QSA_SEGSORT_BYTES = 96 * 1024 * 1024  # props scratch: rows*slots*2k*4
_QSA_SEGSORT_DIRECT = True
# Reuse the decode grouped score+select for dql=1 wide bf16 chunks.
_QSA_REUSE_DECODE = True


def _qsa_can_direct(rows: int, width: int, k: int) -> bool:
    """Whether the shared seg-sort route can serve this chunk exactly."""
    if not _QSA_SEGSORT_DIRECT or k != 512 or not _qsa_segsort_exact(width):
        return False
    seg_len = SEGSORT_SEG if width <= 8 * SEGSORT_SEG else 2 * SEGSORT_SEG
    segs = triton.cdiv(width, seg_len)
    slots = segs + (1 if segs > 4 else 0)
    return rows * slots * 2 * k * 4 <= _QSA_SEGSORT_BYTES


def _qsa_segsort_exact(columns: int) -> bool:
    """Whether the shared seg-sort geometry is exact for this width.

    The upstream route cuts 2048-wide segments up to 8*2048 columns and
    4096-wide beyond, and its 8-way merge drops part of the last way, so
    widths that land on exactly 8 segments (16384, 32768) must not use it.
    """
    if columns > 32768:
        return False
    seg_len = 2048 if columns <= 8 * 2048 else 4096
    return triton.cdiv(columns, seg_len) <= 7


# Score-kernel launch knobs (A/B'd on 910B, see docs §14).  Unrolling the page
# loop by 4 lets the compiler interleave the next page's DMA with the current
# dot: -24% at 512x16896 and bitwise-identical scores (8 is worse, 16 fails to
# compile).  Two program waves (40 blocks on 910B's 20 cube cores) add another
# -5%: each program's DMA stalls overlap across waves.
_SCORE_STAGES = 1
_SCORE_UNROLL = 4
_SCORE_NUM_WARPS = 4
_SCORE_WAVES = 2
_SCORE_MAX_PROGRAMS = 40

# Rows packed into one score tile (multi-token requests only).  A cube dot needs
# 16 rows, and one indexer row has 4 heads, so 16 rows x 4 heads is exactly one
# fragment: the page tile is loaded once for 16 rows and each head reuses it,
# instead of 16 dots whose 16 rows are 4/5 padding.  Scores stay bit-identical
# (the contraction dim is unchanged); the 910B UB budget allows 16 (q 4x4KB +
# K 64KB + acc 16KB + dot temp 16KB ~= 116KB of 192KB), 32 would not.
_SCORE_GROUP_ROWS = 16
# A/B switch: VLLM_QSA_NO_GROUP=1 forces the per-row kernel.
_SCORE_GROUP_OK = os.environ.get("VLLM_QSA_NO_GROUP", "") == ""


@lru_cache(maxsize=None)
def _score_programs(device_index):
    """Two program waves over the cube cores, capped at the measured optimum.

    A/B on 910B (20 cube cores): 40 blocks is 3-5% better than 20 because the
    per-program DMA stalls overlap across waves; 24/48/64 measurably regress.
    """
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        for key in ("cube_core_num", "aic_core_num", "num_aicore"):
            count = props.get(key)
            if type(count) is int and count > 0:
                return min(_SCORE_MAX_PROGRAMS, _SCORE_WAVES * count)
    except (AttributeError, RuntimeError, TypeError):
        pass
    return _SCORE_MAX_PROGRAMS


@lru_cache(maxsize=None)
def _is_910b(device_index):
    try:
        return torch.npu.get_device_name(device_index).startswith("Ascend910B")
    except (AttributeError, RuntimeError, TypeError):
        return False


def _score_pad_heads(device_index, heads: int) -> int:
    """Dot M for the score kernels: ``max(4, next_pow2(heads))`` on 910B.

    Mirrors ``qsa_select_paged_decode._score_pad_heads``.  ``tl.dot``'s M only
    has to cover the real heads (the cube pads M up to its fractal), so padding
    4 heads to 16 only widened the per-page epilogue and the fixpipe traffic.
    Head counts below 16 (1..8) are narrowed on 910B; 16/32/64 keep the legacy
    ``max(16, next_pow2(heads))``, and other SKUs keep M=16 until M<16 is
    verified there.
    """
    wide = max(16, triton.next_power_of_2(heads))
    narrow = max(4, triton.next_power_of_2(heads))
    if narrow >= wide:
        return wide
    return narrow if _is_910b(device_index) else wide


def _score_block_n(q, cache, table, width):
    index = q.device.index
    if index is None:
        index = torch.npu.current_device()
    eligible = (
        q.dtype in (torch.bfloat16, torch.int8)
        and q.shape[1:] == (4, 128)
        and cache.dtype == q.dtype
        and cache.shape[1:] == (192, 1, 128)
        and table.dtype == torch.int32
        and q.is_contiguous()
        and cache.is_contiguous()
        and table.is_contiguous()
        and 4096 <= width <= 25600
        and _is_910b(index)
    )
    # Use the page width itself (192) instead of padding to 256: the dot
    # accepts N=192 and the page tile no longer reads 64 dead rows.
    return cache.shape[1] if eligible else 32


@triton.jit(do_not_specialize=["ROWS", "REQUESTS"])
def _request_owners(
    Starts,
    Owners,
    STRIDE: tl.constexpr,
    ROWS,
    REQUESTS,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = tl.load(Starts)
    owners = tl.full((BLOCK,), 0, tl.int32)
    for request in range(REQUESTS):
        end = tl.load(Starts + (request + 1) * STRIDE) - base
        owners += (rows < ROWS) & (rows >= end)
    tl.store(Owners + rows, owners, mask=rows < ROWS)


# Scratch is pooled by row bucket with a byte budget: batch sizes change every
# step, and an exact-row cache would keep one workspace per size ever seen.
_SCRATCH_ROW_GRAN = 64
try:
    _SCRATCH_BUDGET_BYTES = max(
        0, int(float(os.environ.get("FLAGGEMS_QSA_SCRATCH_MB", "512")) * 1024 * 1024)
    )
except ValueError:
    _SCRATCH_BUDGET_BYTES = 512 * 1024 * 1024
_SCRATCH_LOCK = threading.Lock()
_SCRATCH: "OrderedDict[tuple, tuple]" = OrderedDict()
_SCRATCH_BYTES = 0


def _scratch_rows(rows: int) -> int:
    return max(
        _SCRATCH_ROW_GRAN, triton.cdiv(rows, _SCRATCH_ROW_GRAN) * _SCRATCH_ROW_GRAN
    )


def _stream_key():
    """Current device stream, so scratch is never shared across streams."""
    try:
        return torch.npu.current_stream()
    except (AttributeError, RuntimeError):
        return None


def _scratch_stats() -> dict:
    with _SCRATCH_LOCK:
        return {
            "entries": len(_SCRATCH),
            "bytes": _SCRATCH_BYTES,
            "budget": _SCRATCH_BUDGET_BYTES,
        }


def _scratch_reset() -> None:
    global _SCRATCH_BYTES
    with _SCRATCH_LOCK:
        _SCRATCH.clear()
        _SCRATCH_BYTES = 0


def _scratch_take(key, nbytes, factory, protect=(), stream=None):
    """LRU scratch, bounded by the budget and isolated per stream.

    Only same-stream entries are evicted: handing a just-freed block to a
    different stream could overlap a kernel that still reads it.  If nothing
    can be evicted the buffer is used uncached, so retention never exceeds the
    budget.
    """
    global _SCRATCH_BYTES
    stream = _stream_key() if stream is None else stream
    with _SCRATCH_LOCK:
        item = _SCRATCH.get(key)
        if item is not None:
            _SCRATCH.move_to_end(key)
            return item[0]
        if nbytes > _SCRATCH_BUDGET_BYTES:
            return factory()
        while _SCRATCH_BYTES + nbytes > _SCRATCH_BUDGET_BYTES:
            victim = next(
                (k for k in _SCRATCH if k[0] == stream and k not in protect), None
            )
            if victim is None:
                return factory()
            _, size = _SCRATCH.pop(victim)
            _SCRATCH_BYTES -= size
        buf = factory()
        _SCRATCH[key] = (buf, nbytes)
        _SCRATCH_BYTES += nbytes
        return buf


# persistent_topk's radix route splits the batch by workspace capacity and does
# not offset later batches, so every row passed to one call must fit in one
# batch: 20480 B/row (its 4264 int32 slots rounded up).  Cap the workspace so a
# huge batch splits into more chunks instead of allocating unbounded memory.
_TOPK_WS_BYTES_PER_ROW = 20480
_TOPK_WS_MAX_BYTES = 128 * 1024 * 1024
_LOGITS_CACHE: dict = {}
# 512 MiB of cached fp32 logits, bucketed by power-of-two row count so a step
# change in chunk_rows reuses the buffer instead of re-allocating.
_LOGITS_BUDGET = 128 * 1024 * 1024  # elements
_LOGITS_CACHE_OK = os.environ.get("VLLM_QSA_NO_LOGITS_CACHE", "") == ""
# The budget check and the insertion are one critical section: two host threads
# on different streams must not both pass the check and overfill the cache.
_LOGITS_LOCK = threading.Lock()


def _get_logits(rows, width, device, slack):
    """Reusable fp32 logits workspace (``slack`` reserved for tail aliasing)."""
    if not _LOGITS_CACHE_OK:
        return torch.empty(rows * width + slack, device=device, dtype=torch.float32)
    bucket = 1 << max(0, (rows - 1).bit_length())
    stream = _stream_key()
    key = (stream, device, bucket, width)
    need = rows * width + slack
    with _LOGITS_LOCK:
        buf = _LOGITS_CACHE.get(key)
        if buf is not None and buf.numel() >= need:
            return buf
        size = bucket * width + slack
        held = sum(t.numel() for t in _LOGITS_CACHE.values())
        if held + size > _LOGITS_BUDGET:
            # Trim this stream only; another stream may still be reading its
            # buffers and the allocator must not reuse them here.
            for stale in [k for k in _LOGITS_CACHE if k[0] == stream]:
                del _LOGITS_CACHE[stale]
            held = sum(t.numel() for t in _LOGITS_CACHE.values())
        buf = torch.empty(size, device=device, dtype=torch.float32)
        if held + size <= _LOGITS_BUDGET:
            _LOGITS_CACHE[key] = buf
        return buf


def _get_topk_workspace(device, rows: int, protect=()) -> torch.Tensor:
    """Cached persistent_topk workspace sized for one radix batch."""
    bucket = _scratch_rows(rows)
    size = max(1024 * 1024, bucket * _TOPK_WS_BYTES_PER_ROW)
    stream = _stream_key()

    def _make():
        return torch.empty((size,), dtype=torch.uint8, device=device)

    return _scratch_take(
        (stream, "topk_ws", device, bucket), size, _make, protect, stream
    )


def _get_row_starts(device, rows, protect=()):
    """Cached all-zero row starts for the TLE ranges entry.

    Every row selects ``[0, visible_blocks[row])``, so the ranges kernel is
    skipped by handing the pipeline a zero row-start buffer.  Building it with
    ``torch.zeros`` costs one launch per call (137us at small batches), so the
    buffer is cached per row bucket like the decode op does.
    """
    bucket = _scratch_rows(rows)
    stream = _stream_key()

    def _make():
        return torch.zeros((bucket,), dtype=torch.int32, device=device)

    return _scratch_take(
        (stream, "row_starts", device, bucket), bucket * 4, _make, protect, stream
    )


def _would_group(q, cache, table, width, rows, max_query_len, identity_owners):
    """Whether the packed group kernel can serve a chunk that starts at 0.

    Kept in one place: the grouped kernel never reads ``owners``, so the
    caller uses the same predicate to skip building them.
    """
    return (
        _SCORE_GROUP_OK
        and not identity_owners
        and q.shape[1] == 4
        and _score_block_n(q, cache, table, width) >= 128
        and rows >= _SCORE_GROUP_ROWS
        and (max_query_len or 0) >= _SCORE_GROUP_ROWS
    )


def _build_owners(q, table, starts):
    owners = torch.empty((q.shape[0],), device=q.device, dtype=torch.int32)
    _request_owners[(triton.cdiv(q.shape[0], 128),)](
        starts,
        owners,
        starts.stride(0),
        q.shape[0],
        table.shape[0],
        128,
        num_warps=4,
    )
    return owners


@triton.jit(do_not_specialize=["ROWS", "WIDTH", "OFFSET"])
def _paged_score_910b(
    Q,
    K,
    Table,
    Owners,
    Visible,
    Out,
    QS,
    KS,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SQ2: tl.constexpr,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SK3: tl.constexpr,
    ST0: tl.constexpr,
    ST1: tl.constexpr,
    SO0: tl.constexpr,
    SO1: tl.constexpr,
    SQS0: tl.constexpr,
    SKS0: tl.constexpr,
    SKS1: tl.constexpr,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    WIDTH,
    OFFSET,
    ROWS,
    TOPK,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WITH_SCALE: tl.constexpr,
    STAGES: tl.constexpr,
    UNROLL: tl.constexpr,
    IDENTITY_OWNERS: tl.constexpr,
):
    """Page-aligned cube score: a work item is one (row, page tile).

    ``BLOCK_N`` covers a whole page when ``PAGE <= BLOCK_N`` (192 -> 192), so
    the physical page is a scalar and the K load stays affine; a 128-column
    tile straddles two pages and forces a per-lane gather.  The row loop keeps
    q/visible/request outside the tile loop, so they are read once per row
    instead of once per tile (a 16k-wide row has ~88 pages).  The tile loop is
    split across ``num_programs(1)`` so a one-row batch still fills the cube
    cores, and each row walks only the pages inside its own visibility.
    HEADS is padded to ``BLOCK_H`` (16/32/64) and the transposed dot reduces
    along axis 0 -- the fast direction on Ascend.  Padded heads are zero in q,
    so their relu rows stay zero and add nothing.  Only the visible columns are
    written; every consumer here is length-aware.
    """
    tiles_per_page: tl.constexpr = triton.cdiv(PAGE, BLOCK_N)
    dims = tl.arange(0, 128)
    heads = tl.arange(0, BLOCK_H)
    offs = tl.arange(0, BLOCK_N)
    lane_tile = tl.program_id(1)
    for local_row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        row = local_row + OFFSET
        # Packed queries with one row per request: row == request, so the
        # owners kernel (one launch) is not needed at all.
        request = row if IDENTITY_OWNERS else tl.load(Owners + row)
        visible = tl.load(Visible + row)
        if visible > TOPK:
            query = tl.load(
                Q + row * SQ0 + heads[:, None] * SQ1 + dims[None, :] * SQ2,
                mask=heads[:, None] < HEADS,
                other=0,
            )
            if WITH_SCALE:
                qs = tl.load(QS + row * SQS0 + heads, mask=heads < HEADS, other=0.0).to(
                    tl.float32
                )
            # Row-bounded page loop: pages past ``visible`` are dead work (masked
            # dots still execute), so underfilled rows skip them entirely.
            # Clamp by WIDTH so a violating ``visible`` cannot walk past the table.
            row_tiles = tl.cdiv(tl.minimum(visible, WIDTH), PAGE) * tiles_per_page
            for tile in tl.range(
                lane_tile,
                row_tiles,
                tl.num_programs(1),
                num_stages=STAGES,
                loop_unroll_factor=UNROLL,
            ):
                page = tile // tiles_per_page
                offs_p = (tile % tiles_per_page) * BLOCK_N + offs
                columns = page * PAGE + offs_p
                physical = tl.load(Table + request * ST0 + page * ST1)
                # A hostile/buggy page_table entry must not read outside the
                # cache; invalid entries are out of contract, so their columns
                # just take whatever page 0 holds.
                safe_physical = tl.minimum(tl.maximum(physical, 0), NUM_PAGES - 1)
                live = (offs_p < PAGE) & (columns < WIDTH) & (columns < visible)
                # Descriptor form: the page is one affine 2D block, and the 64 lanes
                # past PAGE are zero-filled by boundary_check instead of a mask, so
                # the scalar pipe does not build 256x128 addresses per page.
                key_ptr = tl.make_block_ptr(
                    base=K + safe_physical.to(tl.int64) * SK0,
                    shape=(PAGE, 128),
                    strides=(SK1, SK3),
                    offsets=((tile % tiles_per_page) * BLOCK_N, 0),
                    block_shape=(BLOCK_N, 128),
                    order=(1, 0),
                )
                keys = tl.load(key_ptr, boundary_check=(0,), padding_option="zero")
                if WITH_SCALE:
                    ks = tl.load(
                        KS + safe_physical * SKS0 + offs_p * SKS1,
                        mask=live,
                        other=0.0,
                    ).to(tl.float32)
                    # relu on the exact int32 dot, then q_scale per head; both
                    # dequant scales are positive so k_scale factors out of the
                    # head sum (same form as the decode and grouped kernels).
                    prod = tl.maximum(
                        tl.dot(query, tl.trans(keys), out_dtype=tl.int32), 0
                    ).to(tl.float32)
                    score = tl.sum(prod * qs[:, None], axis=0) * ks
                else:
                    prod = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
                    score = tl.sum(libdevice.relu(prod), axis=0)
                tl.store(Out + local_row * SO0 + columns * SO1, score, mask=live)


@triton.jit
def _relu_dot(qh, kt):
    """Per-head score tile: relu(qh @ k^T); the caller sums the four heads.

    ``libdevice.relu`` (not ``tl.maximum(x, 0.0)``) lets the backend fold the
    relu into the L0C exit fixpipe ``pre_relu`` attribute, removing the
    vmax+vcmp/vsel NaN-fixup vector ops from the score epilogue.
    """
    return libdevice.relu(tl.dot(qh, kt, out_dtype=tl.float32))


@triton.jit
def _relu_dot_scaled(qh, kt, qs):
    """INT8 per-head score tile: ``q_scale * relu(dot)``.

    The int8 dot accumulates exactly in int32.  Both dequant scales are
    positive, so ``relu(qs * ks * dot) == qs * ks * relu(dot)`` and the
    per-column ``k_scale`` can be factored out of the four head tiles (applied
    once by the caller).  This saves three [GROUP_ROWS, BLOCK_N] fp32
    multiplies per page; it changes the fp32 rounding by ~1e-6 relative.
    """
    prod = tl.maximum(tl.dot(qh, kt, out_dtype=tl.int32), 0).to(tl.float32)
    return prod * qs[:, None]


@triton.jit(do_not_specialize=["ROWS", "WIDTH"])
def _paged_score_group_910b(
    Q,
    K,
    Table,
    Starts,
    Visible,
    Out,
    QS,
    KS,
    NUM_REQUESTS,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SQ2: tl.constexpr,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SK3: tl.constexpr,
    ST0: tl.constexpr,
    ST1: tl.constexpr,
    SO0: tl.constexpr,
    SO1: tl.constexpr,
    SQS0: tl.constexpr,
    SKS0: tl.constexpr,
    SKS1: tl.constexpr,
    START_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    WIDTH,
    ROWS,
    TOPK,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    WITH_SCALE: tl.constexpr,
    STAGES: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """Packed score tile for multi-token requests: one page, GROUP_ROWS rows.

    A request's consecutive rows share the same page table, so a page of K is
    loaded once and multiplied with a ``[GROUP_ROWS, 128]`` q block per head
    (4 heads, 16 rows = one cube fragment).  The four head tiles are reduced by
    element-wise adds, which keeps the 4-wide head axis out of a tensor layout
    (a ``[G, 4, BN]`` reduce scalarises on this backend).

    Requests are walked one by one, so a tile never mixes two requests; the
    tail of a request (``rows % GROUP_ROWS``) falls back to the per-row body.
    ``ROWS`` is the chunk row count and rows are chunk-local, matching the
    per-row kernel's offset contract.
    """
    tiles_per_page: tl.constexpr = triton.cdiv(PAGE, BLOCK_N)
    dims = tl.arange(0, 128)
    heads = tl.arange(0, BLOCK_H)
    rows_h = tl.arange(0, GROUP_ROWS)
    offs = tl.arange(0, BLOCK_N)
    lane_tile = tl.program_id(1)
    # Packed q/visible/output are zero-based; query_start_loc may start above
    # zero, so rebase every request onto the first entry (the per-row kernel
    # gets the same rebase from _request_owners).
    row_base = tl.load(Starts).to(tl.int32)
    for request in range(tl.program_id(0), NUM_REQUESTS, tl.num_programs(0)):
        # int32 keeps the row arithmetic and the store addresses narrow; the
        # caller guarantees packed rows fit (they index an int32 logits buffer).
        start = tl.load(Starts + request * START_STRIDE).to(tl.int32) - row_base
        end = tl.load(Starts + (request + 1) * START_STRIDE).to(tl.int32) - row_base
        lo = tl.maximum(start, 0)
        hi = tl.minimum(end, ROWS)
        full = (hi - lo) // GROUP_ROWS
        for group in range(0, full):
            r0 = lo + group * GROUP_ROWS
            rows = r0 + rows_h
            vis = tl.load(Visible + rows)
            vmax = tl.max(vis, axis=0)
            # q for the four heads: [GROUP_ROWS, 128] each, loaded once per
            # group (a page loop would otherwise re-read it 88 times).
            if vmax > TOPK:
                q0 = tl.load(Q + rows[:, None] * SQ0 + 0 * SQ1 + dims[None, :] * SQ2)
                q1 = tl.load(Q + rows[:, None] * SQ0 + 1 * SQ1 + dims[None, :] * SQ2)
                q2 = tl.load(Q + rows[:, None] * SQ0 + 2 * SQ1 + dims[None, :] * SQ2)
                q3 = tl.load(Q + rows[:, None] * SQ0 + 3 * SQ1 + dims[None, :] * SQ2)
                if WITH_SCALE:
                    qs0 = tl.load(QS + rows * SQS0 + 0).to(tl.float32)
                    qs1 = tl.load(QS + rows * SQS0 + 1).to(tl.float32)
                    qs2 = tl.load(QS + rows * SQS0 + 2).to(tl.float32)
                    qs3 = tl.load(QS + rows * SQS0 + 3).to(tl.float32)
                # Bounded by the widest row of the group; narrower rows mask their
                # store below, so the extra pages are loaded but never written.
                row_tiles = tl.cdiv(tl.minimum(vmax, WIDTH), PAGE) * tiles_per_page
                for tile in tl.range(
                    lane_tile,
                    row_tiles,
                    tl.num_programs(1),
                    num_stages=STAGES,
                    loop_unroll_factor=UNROLL,
                ):
                    page = tile // tiles_per_page
                    offs_p = (tile % tiles_per_page) * BLOCK_N + offs
                    columns = page * PAGE + offs_p
                    physical = tl.load(Table + request * ST0 + page * ST1)
                    safe_physical = tl.minimum(tl.maximum(physical, 0), NUM_PAGES - 1)
                    live = (offs_p < PAGE) & (columns < WIDTH) & (columns < vmax)
                    key_ptr = tl.make_block_ptr(
                        base=K + safe_physical.to(tl.int64) * SK0,
                        shape=(PAGE, 128),
                        strides=(SK1, SK3),
                        offsets=((tile % tiles_per_page) * BLOCK_N, 0),
                        block_shape=(BLOCK_N, 128),
                        order=(1, 0),
                    )
                    keys = tl.load(key_ptr, boundary_check=(0,), padding_option="zero")
                    kt = tl.trans(keys)
                    if WITH_SCALE:
                        ks = tl.load(
                            KS + safe_physical * SKS0 + offs_p * SKS1,
                            mask=live,
                            other=0.0,
                        ).to(tl.float32)
                        prod = _relu_dot_scaled(q0, kt, qs0)
                        prod += _relu_dot_scaled(q1, kt, qs1)
                        prod += _relu_dot_scaled(q2, kt, qs2)
                        prod += _relu_dot_scaled(q3, kt, qs3)
                        prod = prod * ks[None, :]
                    else:
                        prod = _relu_dot(q0, kt)
                        prod += _relu_dot(q1, kt)
                        prod += _relu_dot(q2, kt)
                        prod += _relu_dot(q3, kt)
                    tl.store(
                        Out + rows[:, None] * SO0 + columns[None, :] * SO1,
                        prod,
                        mask=live[None, :] & (columns[None, :] < vis[:, None]),
                    )
        # Request tail: not enough rows for a packed tile.
        for row in range(lo + full * GROUP_ROWS, hi):
            visible = tl.load(Visible + row)
            if visible > TOPK:
                query = tl.load(
                    Q + row * SQ0 + heads[:, None] * SQ1 + dims[None, :] * SQ2,
                    mask=heads[:, None] < HEADS,
                    other=0,
                )
                if WITH_SCALE:
                    qs = tl.load(
                        QS + row * SQS0 + heads, mask=heads < HEADS, other=0.0
                    ).to(tl.float32)
                row_tiles = tl.cdiv(tl.minimum(visible, WIDTH), PAGE) * tiles_per_page
                for tile in tl.range(
                    lane_tile,
                    row_tiles,
                    tl.num_programs(1),
                    num_stages=STAGES,
                    loop_unroll_factor=UNROLL,
                ):
                    page = tile // tiles_per_page
                    offs_p = (tile % tiles_per_page) * BLOCK_N + offs
                    columns = page * PAGE + offs_p
                    physical = tl.load(Table + request * ST0 + page * ST1)
                    safe_physical = tl.minimum(tl.maximum(physical, 0), NUM_PAGES - 1)
                    live = (offs_p < PAGE) & (columns < WIDTH) & (columns < visible)
                    key_ptr = tl.make_block_ptr(
                        base=K + safe_physical.to(tl.int64) * SK0,
                        shape=(PAGE, 128),
                        strides=(SK1, SK3),
                        offsets=((tile % tiles_per_page) * BLOCK_N, 0),
                        block_shape=(BLOCK_N, 128),
                        order=(1, 0),
                    )
                    keys = tl.load(key_ptr, boundary_check=(0,), padding_option="zero")
                    if WITH_SCALE:
                        ks = tl.load(
                            KS + safe_physical * SKS0 + offs_p * SKS1,
                            mask=live,
                            other=0.0,
                        ).to(tl.float32)
                        prod = tl.maximum(
                            tl.dot(query, tl.trans(keys), out_dtype=tl.int32), 0
                        ).to(tl.float32)
                        score = tl.sum(prod * qs[:, None], axis=0) * ks
                    else:
                        prod = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
                        score = tl.sum(libdevice.relu(prod), axis=0)
                    tl.store(Out + row * SO0 + columns * SO1, score, mask=live)


def _score(
    q,
    cache,
    table,
    starts,
    visible,
    output,
    *,
    offset=0,
    programs=None,
    owners=None,
    q_scale=None,
    k_scale=None,
    identity_owners=False,
    max_query_len=None,
    topk,
):
    """Write unscaled FP32 scores; output rows select a chunk of packed Q."""
    if q.device.type != "npu" or q.dtype not in (torch.bfloat16, torch.int8):
        raise NotImplementedError("Ascend QSA requires NPU BF16/INT8 Q/K")
    if cache.dtype != q.dtype:
        raise ValueError("Ascend QSA requires matching Q/K dtype")
    if (q_scale is None) != (k_scale is None):
        raise ValueError("Ascend QSA requires both q_scale and k_scale or neither")
    if (q.dtype == torch.int8) != (q_scale is not None):
        raise ValueError("Ascend QSA int8 requires q_scale and k_scale")
    if q.ndim != 3 or q.shape[-1] != 128 or not 1 <= q.shape[1] <= 64:
        raise ValueError("Ascend QSA supports D128 and H1..64")
    if cache.ndim != 4 or cache.shape[2:] != (1, 128):
        raise ValueError("Expected [pages,page_size,1,128] cache")
    if output.ndim != 2 or output.dtype != torch.float32:
        raise ValueError("Output must be FP32 [chunk_rows,width]")
    rows, width = output.shape
    if (
        offset < 0
        or offset + rows > q.shape[0]
        or (programs is not None and programs < 1)
    ):
        raise ValueError("Invalid chunk or program count")
    if table.ndim != 2 or starts.shape != (table.shape[0] + 1,):
        raise ValueError("Invalid request metadata shapes")
    if table.dtype not in (torch.int32, torch.int64) or starts.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Request metadata must be int32/int64")
    if visible.shape != (q.shape[0],) or visible.dtype != torch.int32:
        raise ValueError("Visibility must be int32 [packed_rows]")
    if not 0 < width <= table.shape[1] * cache.shape[1]:
        raise ValueError("Width exceeds page-table capacity")
    if any(t.device != q.device for t in (cache, table, starts, visible, output)):
        raise ValueError("All operands must be on the same NPU")
    if output.stride(1) != 1 or output.stride(0) < width:
        raise ValueError("Output rows must be nonoverlapping with unit column stride")
    if not rows:
        return output
    if not visible.is_contiguous():
        raise ValueError("Visibility must be contiguous")
    # Other layouts and workloads retain the conservative tile.
    block_n = _score_block_n(q, cache, table, width)
    index = q.device.index
    if index is None:
        index = torch.npu.current_device()
    block_h = _score_pad_heads(index, q.shape[1])
    if programs is None:
        programs = _score_programs(index)
    # Multi-token requests share a page table across their rows, so a page of K
    # can serve _SCORE_GROUP_ROWS rows at once.  Only the page-aligned 4-head
    # kernel has the packed tile; everything else keeps the per-row kernel.
    requests = table.shape[0]
    # The grouped kernel walks requests from the start of the packed array, so
    # it can only serve the first chunk; later chunks use the per-row kernel.
    use_group = offset == 0 and _would_group(
        q, cache, table, width, rows, max_query_len, identity_owners
    )
    if not use_group and not identity_owners and owners is None:
        owners = _build_owners(q, table, starts)
    with_scale = q_scale is not None
    if use_group:
        # One program per request (plus a page-lane split for small batches).
        grid0 = min(programs, requests)
        grid = (grid0, max(1, programs // grid0))
        _paged_score_group_910b[grid](
            q,
            cache,
            table,
            starts,
            visible,
            output,
            q_scale if with_scale else q,
            k_scale if with_scale else q,
            requests,
            *q.stride(),
            cache.stride(0),
            cache.stride(1),
            cache.stride(3),
            *table.stride(),
            *output.stride(),
            q_scale.stride(0) if with_scale else 0,
            k_scale.stride(0) if with_scale else 0,
            k_scale.stride(1) if with_scale else 0,
            START_STRIDE=starts.stride(0),
            HEADS=q.shape[1],
            PAGE=cache.shape[1],
            NUM_PAGES=cache.shape[0],
            WIDTH=width,
            ROWS=rows,
            TOPK=topk,
            BLOCK_N=block_n,
            BLOCK_H=block_h,
            GROUP_ROWS=_SCORE_GROUP_ROWS,
            WITH_SCALE=with_scale,
            STAGES=_SCORE_STAGES,
            UNROLL=_SCORE_UNROLL,
            num_warps=_SCORE_NUM_WARPS,
        )
        return output
    # Row-parallel grid plus a split of the page loop when rows < programs.
    grid0 = min(programs, rows)
    grid = (grid0, max(1, programs // grid0))
    _paged_score_910b[grid](
        q,
        cache,
        table,
        owners if owners is not None else q,
        visible,
        output,
        q_scale if with_scale else q,
        k_scale if with_scale else q,
        *q.stride(),
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        *table.stride(),
        *output.stride(),
        q_scale.stride(0) if with_scale else 0,
        k_scale.stride(0) if with_scale else 0,
        k_scale.stride(1) if with_scale else 0,
        HEADS=q.shape[1],
        PAGE=cache.shape[1],
        NUM_PAGES=cache.shape[0],
        WIDTH=width,
        OFFSET=offset,
        ROWS=rows,
        TOPK=topk,
        BLOCK_N=block_n,
        BLOCK_H=block_h,
        WITH_SCALE=with_scale,
        STAGES=_SCORE_STAGES,
        UNROLL=_SCORE_UNROLL,
        IDENTITY_OWNERS=identity_owners,
        num_warps=_SCORE_NUM_WARPS,
    )
    return output


def qsa_select_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
) -> None:
    """Write compressed-group indices for packed BF16/INT8 prefill queries.

    Q is [rows,H,128], H=1..64; K is [pages,page_size,1,128]. Metadata
    and all operands reside on the same NPU. Request offsets may start
    above zero. Visibility counts compressed groups and must not exceed
    the page-table capacity or ceil(max_seq_len/compress_ratio). Metadata
    values and finite Q/K are caller preconditions, without host reads.
    Visibility must be contiguous. Output must not overlap inputs.
    Output is contiguous int32 [rows,token_topk//compress_ratio], padded
    with -1. Selection order and tie-breaking are unspecified.

    INT8 variant: ``q``/``k_cache`` are int8 and carry dequant scales —
    ``q_scale`` [rows,H] and ``k_scale`` [pages,page_size,1] (fp16/fp32),
    scoring per CANN QuantLightningIndexer: ``relu(dot*q_scale*k_scale)``
    summed over heads. BF16 calls must not pass scales. Scales must be
    finite and non-negative: the epilogue applies relu before scaling and
    factors ``k_scale`` out of the head sum, which is equivalent only for a
    non-negative scale.

    When the whole compressed width fits in ``token_topk//compress_ratio``
    every visible column is selected, so the scores are skipped entirely
    and the indices are written directly.
    """
    for name, value in (
        ("token_topk", token_topk),
        ("compress_ratio", compress_ratio),
        ("max_query_len", max_query_len),
        ("max_seq_len", max_seq_len),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if compress_ratio <= 0 or token_topk <= 0 or token_topk % compress_ratio:
        raise ValueError("Invalid token TopK or compression ratio")
    k = token_topk // compress_ratio
    if k not in (512, 1024, 2048):
        raise NotImplementedError("Group TopK must be 512, 1024 or 2048")
    if q.device.type != "npu" or q.dtype not in (torch.bfloat16, torch.int8):
        raise NotImplementedError("Ascend QSA supports BF16/INT8 on NPU")
    if q.ndim != 3 or q.shape[2] != 128 or not 1 <= q.shape[1] <= 64:
        raise NotImplementedError("Ascend QSA supports H1..64 and D128")
    if k_cache.dtype != q.dtype or k_cache.ndim != 4 or k_cache.shape[2:] != (1, 128):
        raise ValueError("Expected same-dtype cache [pages,page_size,1,128]")
    if q.requires_grad or k_cache.requires_grad:
        raise NotImplementedError("QSA selection is inference-only")
    if any(
        t.device != q.device
        for t in (k_cache, page_table, query_start_loc, visible_blocks, block_indices)
    ):
        raise ValueError("All operands must be on the same NPU")
    if page_table.ndim != 2 or query_start_loc.shape != (page_table.shape[0] + 1,):
        raise ValueError("Invalid request metadata shapes")
    if any(
        t.dtype not in (torch.int32, torch.int64) for t in (page_table, query_start_loc)
    ):
        raise ValueError("Request metadata must be int32/int64")
    rows = q.shape[0]
    if (
        visible_blocks.shape != (rows,)
        or visible_blocks.dtype != torch.int32
        or not visible_blocks.is_contiguous()
    ):
        raise ValueError("Visibility must be int32 [rows]")
    if (
        block_indices.shape != (rows, k)
        or block_indices.dtype != torch.int32
        or not block_indices.is_contiguous()
    ):
        raise ValueError("Output must be contiguous int32 [rows,group_topk]")
    is_int8 = q.dtype == torch.int8
    if (q_scale is None) != (k_scale is None):
        raise ValueError("Pass both q_scale and k_scale, or neither")
    if is_int8 != (q_scale is not None):
        raise ValueError(
            "INT8 q/k_cache require q_scale and k_scale; BF16 must not pass them"
        )
    if is_int8:
        scales = (("q_scale", q_scale), ("k_scale", k_scale))
        for name, scale in scales:
            if scale.dtype not in (torch.float16, torch.float32):
                raise ValueError(f"{name} must be fp16/fp32, got {scale.dtype}")
        if q_scale.shape != (rows, q.shape[1]):
            raise ValueError(
                f"q_scale must be {(rows, q.shape[1])}, got {tuple(q_scale.shape)}"
            )
        if k_scale.shape != k_cache.shape[:3]:
            raise ValueError(
                f"k_scale must be {tuple(k_cache.shape[:3])}, "
                f"got {tuple(k_scale.shape)}"
            )
        if q_scale.device != q.device:
            raise ValueError("q_scale must be on the same device as q")
        if q_scale.stride() != (q.shape[1], 1):
            raise ValueError("q_scale must be contiguous")
        if k_scale.device != q.device:
            raise ValueError("k_scale must be on the same device as q")
        if k_scale.stride(-1) != 1 or k_scale.stride(1) != 1:
            raise ValueError("k_scale must be contiguous")
    if max_query_len < 0 or max_seq_len < 0:
        raise ValueError("Maximum lengths must be nonnegative")
    if not rows:
        return
    if (
        not all(k_cache.shape[:2])
        or not all(page_table.shape)
        or not max_query_len
        or not max_seq_len
    ):
        raise ValueError(
            "Nonempty queries require positive cache/table/maximum lengths"
        )
    capacity = page_table.shape[1] * k_cache.shape[1]
    width = min(
        capacity, triton.cdiv(triton.cdiv(max_seq_len, compress_ratio), 64) * 64
    )
    try:
        budget_mb = int(os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512"))
    except ValueError as exc:
        raise ValueError("Invalid logits budget") from exc
    if budget_mb < 0:
        raise ValueError("Logits budget must be nonnegative")
    if width <= k:
        # Select-all: every visible column fits, so the scores cannot affect
        # the result.  Same fast path as decode; one tiny kernel, no score/TopK.
        _fill_visible_indices[(rows,)](visible_blocks, block_indices, k, _FILL_BLOCK)
        return
    # One chunk unless the FP32 logits would exceed the workspace budget; the
    # old 16/32-row cap turned a 512-row batch into ~80 launches.
    chunk_rows = min(rows, max(1, budget_mb * 1024 * 1024 // (width * 4)))
    # Keep one persistent_topk call inside a single radix batch (see
    # _TOPK_WS_BYTES_PER_ROW); larger batches just make more chunks.
    chunk_rows = min(chunk_rows, max(1, _TOPK_WS_MAX_BYTES // _TOPK_WS_BYTES_PER_ROW))
    # dql=1 wide bf16 chunks are exactly the decode workload (one request per
    # row, 8-9 groups).  Reuse the decode grouped score+select: it hides the
    # top-k in the score and measured -21..-23% on 128/256/512 x 16896.
    reuse_decode = (
        _QSA_REUSE_DECODE
        and max_query_len == 1
        and q.dtype == torch.bfloat16
        and k == 512
        and width >= 15360
        and rows >= 8
        and q.shape[1] <= 16
        and page_table.shape[0] == rows
        and page_table.dtype == torch.int32
        and page_table.shape[1] * k_cache.shape[1] <= 17280
        and q.is_contiguous()
        and k_cache.is_contiguous()
    )
    if reuse_decode:
        try:
            from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode import (
                qsa_select_paged_decode as _decode_op,
            )

            for first in range(0, rows, chunk_rows):
                count = min(chunk_rows, rows - first)
                _decode_op(
                    q[first : first + count],
                    k_cache,
                    page_table[first : first + count],
                    visible_blocks[first : first + count],
                    token_topk,
                    compress_ratio,
                    1,
                    block_indices[first : first + count],
                )
            return
        except Exception as exc:  # noqa: BLE001 - fall back to the prefill path
            warnings.warn(
                "[flaggems_vllm] QSA prefill decode-grouped reuse failed "
                f"({type(exc).__name__}: {exc}); using the prefill score path",
                stacklevel=2,
            )
    # Packed queries with exactly one row per request: owner(row) == row, so
    # the owners kernel and its buffer are skipped entirely.
    identity_owners = max_query_len == 1 and page_table.shape[0] == rows
    with torch.npu.device(q.device):
        # The grouped kernel addresses requests through query_start_loc and
        # never reads owners; _score builds them on demand for per-row chunks,
        # so a single-chunk grouped call can skip the launch entirely.
        grouped = chunk_rows >= rows and _would_group(
            q, k_cache, page_table, width, rows, max_query_len, identity_owners
        )
        owners = (
            None
            if (identity_owners or grouped)
            else _build_owners(q, page_table, query_start_loc)
        )
        # No tail slack: the shared top-k always runs its pad kernel.
        pad_slack = 0
        flat = _get_logits(chunk_rows, width, q.device, pad_slack)
        logits = flat[: chunk_rows * width].view(chunk_rows, width)
        # Every row selects from [0, visible_blocks[row]), so the TLE range
        # pipeline needs no ranges kernel: hand it a zero row-start buffer and
        # the visibility counts as row ends (same trick as the decode op).
        row_starts = _get_row_starts(q.device, chunk_rows) if _TLE_TOPK_OK else None
        workspace = (
            _get_topk_workspace(q.device, chunk_rows)
            if (
                not _TLE_TOPK_OK
                or rows > _QSA_SEGSORT_ROWS
                or not _qsa_segsort_exact(width)
            )
            else None
        )
        for first in range(0, rows, chunk_rows):
            count = min(chunk_rows, rows - first)
            chunk = logits[:count]
            visible_chunk = visible_blocks[first : first + count]
            output_chunk = block_indices[first : first + count]
            _score(
                q,
                k_cache,
                page_table,
                query_start_loc,
                visible_blocks,
                chunk,
                offset=first,
                owners=owners,
                q_scale=q_scale,
                k_scale=k_scale,
                identity_owners=identity_owners,
                max_query_len=max_query_len,
                topk=k,
            )
            if (
                _TLE_TOPK_OK
                and count <= _QSA_SEGSORT_ROWS
                and _qsa_segsort_exact(width)
            ):
                _tle_top_k_with_ranges(
                    chunk,
                    row_starts[:count],
                    visible_chunk,
                    output_chunk,
                    count,
                    chunk.stride(0),
                    chunk.stride(1),
                    k,
                )
            elif _TLE_TOPK_OK and _qsa_can_direct(count, width, k):
                global _QSA_SEGSORT_DIRECT
                try:
                    _run_segsort_route(
                        chunk,
                        row_starts[:count],
                        visible_chunk,
                        output_chunk,
                        count,
                        chunk.stride(0),
                        k,
                        width,
                    )
                except Exception as exc:  # noqa: BLE001 - never break the op
                    _QSA_SEGSORT_DIRECT = False
                    warnings.warn(
                        "[flaggems_vllm] Ascend QSA prefill seg-sort route "
                        f"failed for width={width} ({type(exc).__name__}); "
                        "switching to persistent_topk for the rest of the "
                        "process",
                        stacklevel=2,
                    )
                    persistent_topk(
                        chunk,
                        visible_chunk,
                        output_chunk,
                        workspace,
                        k=k,
                        max_seq_len=width,
                    )
            else:
                persistent_topk(
                    chunk,
                    visible_chunk,
                    output_chunk,
                    workspace,
                    k=k,
                    max_seq_len=width,
                )


__all__ = ["qsa_select_paged_prefill"]
