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

import logging
import os
import threading
import warnings
from collections import OrderedDict
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.libdevice as libdevice

from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.runtime.backend._ascend.ops.persistent_topk import persistent_topk
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (
    _PROPS_BUDGET,
)
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (
    _TLE_IMPORT_OK as _TLE_TOPK_OK,
)
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (
    _run_segsort_route,
)
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (
    _top_k_per_row_prefill as _tle_top_k_with_ranges,
)
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import segsort_plan

logger = logging.getLogger(__name__)

_FILL_BLOCK = 1024
# Ascend caps coreDim at 65535; row-parallel launches must cap their grid and
# stride inside the kernel.
_MAX_KERNEL_GRID = 65535


@triton.jit
def _fill_visible_indices(
    visible_blocks_ptr,
    out_ptr,
    ROWS,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """Write ``0..visible-1`` then ``-1`` for rows the top-k selects whole.

    Grid-stride over rows: the select-all fast path can see >65535 packed
    tokens while the launch grid is capped.
    """
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        n = tl.load(visible_blocks_ptr + row)
        lane = tl.arange(0, BLOCK)
        out_row = out_ptr + row * TOPK
        for c in tl.static_range(0, (TOPK + BLOCK - 1) // BLOCK):
            pos = c * BLOCK + lane
            tl.store(out_row + pos, pos, mask=pos < n)
            tl.store(out_row + pos, -1, mask=(pos >= n) & (pos < TOPK))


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
# Share the seg-sort props pool budget: a route whose props would not fit the
# pool is sent to persistent_topk (which batches rows with row_offset and needs
# only a 1638-row workspace) instead of allocating an uncached temporary.
_QSA_SEGSORT_BYTES = _PROPS_BUDGET
_QSA_SEGSORT_DIRECT = True

# --- chunk pipeline --------------------------------------------------------
# Score (cube-heavy) and top-k (vector-heavy) run on two streams over
# double-buffered logits: chunk i's top-k overlaps chunk i+1's score, which is
# the structure the CANN baseline gets from its cube/vector pipelining.
# Kernel-mode scoring sums concurrent kernels twice, so the pipeline is opt-in.
_PIPE_ENABLED = os.environ.get("FLAGGEMS_QSA_PREFILL_PIPE", "0") == "1"
try:
    _PIPE_CHUNK_ROWS = max(
        256, int(os.environ.get("FLAGGEMS_QSA_PREFILL_PIPE_ROWS", "2048"))
    )
except ValueError:
    _PIPE_CHUNK_ROWS = 2048
_PIPE_STREAMS: dict = {}
_PIPE_LOCK = threading.Lock()


def _pipe_stream(device):
    """Second stream used by the chunk pipeline (one per device)."""
    index = device.index
    if index is None:
        index = torch.npu.current_device()
    stream = _PIPE_STREAMS.get(index)
    if stream is None:
        with _PIPE_LOCK:
            stream = _PIPE_STREAMS.get(index)
            if stream is None:
                stream = torch.npu.Stream(device=device)
                _PIPE_STREAMS[index] = stream
    return stream


def _chunk_topk(chunk, visible_chunk, output_chunk, count, width, k, row_starts):
    """Route one chunk's top-k (must run on the caller's current stream)."""
    global _QSA_SEGSORT_DIRECT
    if _TLE_TOPK_OK and count <= _QSA_SEGSORT_ROWS and _qsa_segsort_exact(width):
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
        return
    if _TLE_TOPK_OK and _qsa_can_direct(count, width, k):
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
            return
        except Exception as exc:  # noqa: BLE001 - never break the op
            _QSA_SEGSORT_DIRECT = False
            warnings.warn(
                "[flaggems_vllm] Ascend QSA prefill seg-sort route failed for "
                f"width={width} ({type(exc).__name__}); switching to "
                "persistent_topk for the rest of the process",
                stacklevel=2,
            )
    # Only the radix fallback needs a workspace; the TLE / seg-sort routes
    # above do not, so allocate it lazily instead of on every chunk (the old
    # eager allocation kept an unused 23-116 MiB buffer resident).
    persistent_topk(
        chunk,
        visible_chunk,
        output_chunk,
        _get_topk_workspace(chunk.device, count),
        k=k,
        max_seq_len=width,
    )


# Reuse the decode grouped score+select for dql=1 wide bf16 chunks.  The import
# is attempted once; a missing module disables the reuse instead of warning on
# every call.
_QSA_REUSE_DECODE = True
_DECODE_OP = None
_DECODE_IMPORT_TRIED = False


def _qsa_can_direct(rows: int, width: int, k: int) -> bool:
    """Whether the shared seg-sort route can serve this chunk exactly."""
    if not _QSA_SEGSORT_DIRECT or k != 512 or not _qsa_segsort_exact(width):
        return False
    _seg_len, segs = segsort_plan(width)
    slots = segs + (2 if segs >= 8 else 1 if segs > 4 else 0)
    return rows * slots * 2 * k * 4 <= _QSA_SEGSORT_BYTES


def _qsa_segsort_exact(columns: int) -> bool:
    """Whether the shared seg-sort geometry is exact for this width.

    The upstream route cuts 2048-wide segments up to 8192 columns and
    4096-wide beyond.  Eight segments used to be excluded because the shared
    merge fed SA + ways 4..7 into one 4-way pass and dropped part of the last
    way; the merge now does a 4-way pair for each half plus a 2-way final
    (``_ascend_topk_seg_merge_kernel``), which is exact and ~10x faster than
    the radix fallback at 16k rows.
    """
    if columns > 32768:
        return False
    _seg_len, segs = segsort_plan(columns)
    return segs <= 8


# Score-kernel launch knobs (A/B'd on 910B, see docs §14).  Unrolling the page
# loop by 4 lets the compiler interleave the next page's DMA with the current
# dot: -24% at 512x16896 and bitwise-identical scores (8 is worse, 16 fails to
# compile).  Two program waves (40 blocks on 910B's 20 cube cores) add another
# -5%: each program's DMA stalls overlap across waves.
_SCORE_STAGES = 1
_SCORE_UNROLL = 4
# The per-row kernel has one dot per iteration, so wide rows like a deeper
# unroll while narrow ones do not: UNROLL 8 vs 4 on budget_exact int8 measures
# 0.721 vs 0.713, but compact (1025 columns) drops 0.963 -> 0.832 and
# first_chunk (4096 columns, 16k rows) 0.871 -> 0.802.  Use 8 only from 8k up.
_ROW_UNROLL_WIDE = 8
# Exact int8 packed tile: 64 rows per page tile with the groups (not the pages)
# split across the program lanes.  budget_exact measures 1.09x the CANN baseline
# here against 0.72x for the per-row kernel; G=32 gives 1.05, and stages/unroll
# 1/4 is the best of (1,4)/(1,8)/(2,4)/(2,1).
_INT8_GROUP_ROWS = 64
# Kernel args for the int8 packed tile only; bf16 packed reuses
# _SCORE_STAGES/_SCORE_UNROLL (its 16..64-row tile was tuned with those).
_PACKED_STAGES = 1
_PACKED_UNROLL = 4
_SCORE_NUM_WARPS = 4
_SCORE_WAVES = 2
_SCORE_MAX_PROGRAMS = 40
# Small packed chunks cannot fill the 40-lane group grid with a 64-row tile,
# and the Ascend backend reserves a per-CTA workspace proportional to
# GROUP_ROWS (programs * GROUP_ROWS * 64 KiB: 152 MiB at G=64 / 40 CTAs, 40 MiB
# at G=16).  A 1691-row chunk is 26 groups, so only one wave runs (long100k
# 64.7 ms at G=64 vs 50.2 ms at G=16).  Thresholds: int8 and multi-request bf16
# use 16-row tiles below 4096 rows, single-request bf16 below 2560; a 3072-row
# chunk still prefers 64 rows on its own (7.3 vs 7.8 ms), so the threshold
# trades a few percent on dominant/tail for the memory target.  Single-request
# large chunks use 20 CTAs (one wave) and a 32-row tile: 20x32x64KB = 38 MiB
# of per-CTA workspace.  The dispatch gate keeps _INT8_GROUP_ROWS; only the
# packed-kernel tile/programs change.
_SMALL_PACKED_GROUP_ROWS = 16
_SMALL_PACKED_CHUNK_ROWS = 4096  # multi-request chunks below 64 groups use G=16
_SINGLE_PACKED_CHUNK_ROWS = 2560  # single-request: 40 groups at G=64 is the floor
_SINGLE_PACKED_GROUP_ROWS = 32  # single-request large chunks: 20 CTAs x G32 = 38 MiB
_LARGE_PACKED_GROUP_ROWS = 64

# Rows packed into one score tile (multi-token requests only).  A cube dot needs
# 16 rows, and one indexer row has 4 heads, so 16 rows x 4 heads is exactly one
# fragment: the page tile is loaded once for 16 rows and each head reuses it,
# instead of 16 dots whose 16 rows are 4/5 padding.  Scores stay bit-identical
# (the contraction dim is unchanged).  G=16/32/64 all compile and run on 910B
# (measured); larger G mainly grows the backend's per-CTA workspace
# (programs * G * 64 KiB), which is why the tile rules above cap it.
try:
    _SCORE_GROUP_ROWS = int(os.environ.get("FLAGGEMS_QSA_GROUP_ROWS", "64"))
except ValueError:
    _SCORE_GROUP_ROWS = 64
_SCORE_GROUP_ROWS = min(64, max(16, (_SCORE_GROUP_ROWS // 16) * 16))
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
        and 192 <= width <= 32768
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


# One byte budget for the whole prefill workspace.  It is split between the
# fp32 logits cache and the top-k scratch (default 1/2 + 1/2): before this the
# two caches had independent 512 MiB budgets, so a multi-shape sequence could
# keep ~1 GiB resident (long100k measured 1011 MiB peak).
try:
    _WORKSPACE_MB = max(
        0, int(float(os.environ.get("FLAGGEMS_QSA_WORKSPACE_MB", "168")))
    )
except ValueError:
    _WORKSPACE_MB = 168
_WORKSPACE_BYTES = _WORKSPACE_MB * 1024 * 1024

# Scratch is pooled by row bucket with a byte budget: batch sizes change every
# step, and an exact-row cache would keep one workspace per size ever seen.
# Keep at most half the workspace, so the logits side always has room for at
# least one chunk.
_SCRATCH_ROW_GRAN = 64
try:
    _SCRATCH_BUDGET_BYTES = min(
        _WORKSPACE_BYTES // 2,
        max(
            0,
            int(float(os.environ.get("FLAGGEMS_QSA_SCRATCH_MB", "128")) * 1024 * 1024),
        ),
    )
except ValueError:
    _SCRATCH_BUDGET_BYTES = min(_WORKSPACE_BYTES // 2, 128 * 1024 * 1024)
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


# persistent_topk's radix route walks rows in batches of Bmax and applies the
# row_offset phase itself, so the workspace only needs one batch.  Its layout
# is 4264 int32 slots per row (17056 B) and Bmax is capped at 65535 // G = 1638
# (G=40: the kernel launches (Bmax, G) blocks and coreDim <= 65535).
_TOPK_WS_BYTES_PER_ROW = 17056
_TOPK_WS_MAX_ROWS = 1638
_LOGITS_CACHE: dict = {}
# Hit / allocation / trim counters, read through _logits_stats().  A single
# entry larger than the budget is never cached and is counted as "uncached", so
# a batch sequence that keeps changing chunk_rows shows up as repeated
# allocations rather than as hits.
_LOGITS_STATS = {"hit": 0, "new": 0, "evict_all": 0, "uncached": 0}
# The fp32 logits get the rest of the workspace (default 84 MiB of 168 MiB).
# Row buckets are 64-row granular, so a step change in chunk_rows still reuses
# the buffer, but a single entry over the budget is allocated uncached.
_LOGITS_BUDGET = max(0, _WORKSPACE_BYTES - _SCRATCH_BUDGET_BYTES) // 4  # elements
# Even when the cache budget is zero (workspace disabled), keep the chunk at a
# sane size: a 1-row chunk would turn scoring into a launch storm.
_LOGITS_DEFAULT_MB = max(8, (_LOGITS_BUDGET * 4) // (1024 * 1024))
_LOGITS_CACHE_OK = os.environ.get("VLLM_QSA_NO_LOGITS_CACHE", "") == ""
# The budget check and the insertion are one critical section: two host threads
# on different streams must not both pass the check and overfill the cache.
_LOGITS_LOCK = threading.Lock()


def _get_logits(rows, width, device, slack, slot=0):
    """Reusable fp32 logits workspace (``slack`` reserved for tail aliasing).

    ``slot`` selects one of the double-buffered workspaces used by the chunk
    pipeline; the cache key carries it so the two buffers coexist.
    """
    if not _LOGITS_CACHE_OK:
        with _LOGITS_LOCK:
            _LOGITS_STATS["new"] += 1
            _LOGITS_STATS["uncached"] += 1
        return torch.empty(rows * width + slack, device=device, dtype=torch.float32)
    # Row bucket at the scratch granularity (64) instead of the next power of
    # two: long100k's 4510-row chunk used to round to 8192 and allocate 930 MiB
    # of logits for 537 MiB of real data.
    bucket = _scratch_rows(rows)
    stream = _stream_key()
    key = (stream, device, bucket, width, slot)
    need = rows * width + slack
    with _LOGITS_LOCK:
        buf = _LOGITS_CACHE.get(key)
        if buf is not None and buf.numel() >= need:
            _LOGITS_STATS["hit"] += 1
            return buf
        size = bucket * width + slack
        if size > _LOGITS_BUDGET:
            # Never trim a usable entry for a request that cannot be cached.
            _LOGITS_STATS["new"] += 1
            _LOGITS_STATS["uncached"] += 1
            return torch.empty(size, device=device, dtype=torch.float32)
        held = sum(t.numel() for t in _LOGITS_CACHE.values())
        if held + size > _LOGITS_BUDGET:
            # Trim this stream only; another stream may still be reading its
            # buffers and the allocator must not reuse them here.  Count a trim
            # only when it dropped something, so an oversized entry with an
            # empty cache reads as ``uncached`` rather than as an eviction.
            victims = [k for k in _LOGITS_CACHE if k[0] == stream]
            for stale in victims:
                del _LOGITS_CACHE[stale]
            if victims:
                _LOGITS_STATS["evict_all"] += 1
            held = sum(t.numel() for t in _LOGITS_CACHE.values())
        buf = torch.empty(size, device=device, dtype=torch.float32)
        _LOGITS_STATS["new"] += 1
        if held + size <= _LOGITS_BUDGET:
            _LOGITS_CACHE[key] = buf
        else:
            _LOGITS_STATS["uncached"] += 1
        return buf


def _logits_stats() -> dict:
    """Logits cache counters: hit / new / evict_all / uncached.

    ``new`` counts every allocation, including the disabled-cache mode
    (``VLLM_QSA_NO_LOGITS_CACHE``), where each allocation is also counted as
    ``uncached``.  ``evict_all`` counts only trims that dropped a buffer of
    this stream; an entry too large for the budget is ``uncached``, not evicted.
    """
    with _LOGITS_LOCK:
        return dict(_LOGITS_STATS)


def _get_topk_workspace(device, rows: int, protect=()) -> torch.Tensor:
    """Cached persistent_topk workspace sized for one radix batch.

    Rows beyond ``_TOPK_WS_MAX_ROWS`` are batched inside persistent_topk, so
    the workspace is capped there instead of growing with the chunk.
    """
    bucket = min(_scratch_rows(rows), _TOPK_WS_MAX_ROWS)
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


def _group_rows_for(max_query_len) -> int:
    """Rows packed into one score tile: 16.._SCORE_GROUP_ROWS, capped by the
    longest request (a request shorter than the tile only exercises the tail
    body, so it keeps the smaller tile)."""
    group_rows = 16
    longest = max_query_len or 0
    while group_rows * 2 <= _SCORE_GROUP_ROWS and group_rows * 2 <= longest:
        group_rows *= 2
    return group_rows


def _group_rows_for_dtype(dtype, max_query_len):
    """Rows per packed tile for this dtype.

    int8 is fixed at one 64-row tile (four rows x four heads fills the cube
    fragment and the group lanes amortise the k_scale load); bf16 follows the
    request length.  Both the operator's owners decision and ``_score`` call
    this, so the tile size cannot differ between the two stages.
    """
    if dtype == torch.int8:
        return _INT8_GROUP_ROWS
    return _group_rows_for(max_query_len)


def _would_group(
    q,
    cache,
    table,
    width,
    rows,
    max_query_len,
    identity_owners,
    group_rows=16,
    requests=None,
):
    """The one dispatch plan for a score call.

    The operator evaluates it for the unchunked batch (chunk 0); ``_score``
    passes the chunk's ``rows`` but always the full packed ``q``, so
    ``avg_rows`` stays batch-wide -- slicing ``q`` per chunk would change the
    short-request decision.

    Both the operator (to decide whether the owners buffer can be skipped) and
    ``_score`` (to pick the packed tile or the per-row kernel) call this, so the
    two decisions cannot drift apart.  Besides the dtype/shape gates it encodes
    the mixed-short-request rule: a *skewed* batch with at least eight requests,
    one request dominating the average, and an average under four packed tiles
    per request is mostly short-request tails, where the packed tile only adds
    per-tile setup (compact measures 0.94 with the per-row kernel against 0.80
    packed).  Uniform short batches pack fine, so skew -- not shortness alone --
    is the fallback condition (see the routing matrix in the prefill note).
    """
    if requests is None:
        requests = 1
    if q.dtype == torch.int8 and q.shape[0] < 8 * group_rows:
        # The int8 tile pays four dots per page tile, so it needs about eight
        # 64-row groups to amortise: 256 rows measure 1.47-1.51x packed against
        # 1.56-1.78x per-row, while 512 rows flip to 1.52-1.62x packed against
        # 1.32-1.37x per-row.  Gate on the whole batch (q), never the chunk:
        # a large batch split into 256-row chunks must keep the packed tile.
        return False
    avg_rows = q.shape[0] // max(1, requests)
    if (
        requests >= 8
        and avg_rows < 4 * group_rows
        # Skew guard: only a batch where one request dominates loses to the
        # per-row kernel.  Uniform short-request batches pack fine (measured
        # with the route forced either way: 8x128 / 16x64 / 64x64 give
        # 1.38-1.67x packed against 0.71-1.13x per-row), while compact's
        # 3200-row request next to 96..112-row ones leaves most short requests
        # with a tail and only two program waves (0.94 per-row vs 0.80 packed).
        and (max_query_len or 0) > 8 * avg_rows
    ):
        return False
    return (
        _SCORE_GROUP_OK
        and not identity_owners
        and q.shape[1] == 4
        and _score_block_n(q, cache, table, width) >= 128
        and rows >= group_rows
        and (max_query_len or 0) >= group_rows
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
        **DISABLE_AUTO_BLOCKIFY,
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


@triton.jit(do_not_specialize=["ROWS", "WIDTH", "OFFSET"])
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
    OFFSET,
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
    (4 heads; a cube fragment is 16 rows, so G=16/32/64 is 1/2/4 fragments).
    The four head tiles are reduced by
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
        # Clip to this chunk and rebase the rows onto it: the store indexes the
        # chunk-local logits buffer while q/visible stay packed.
        lo = tl.maximum(tl.maximum(start, OFFSET) - OFFSET, 0)
        hi = tl.minimum(end, OFFSET + ROWS) - OFFSET
        # A request can lie entirely outside this chunk: it starts after the
        # chunk ends (lo > hi) or ended before it begins.  Clamp the span so an
        # empty interval gives zero groups and the tail loop below stays empty;
        # this must not rely on how integer division rounds a negative
        # numerator (Ascend truncates today), and Triton has no ``continue``.
        full = tl.maximum(hi - lo, 0) // GROUP_ROWS
        # int8 splits the *groups* across the program lanes and runs the pages
        # serially: with one request the page split makes every lane walk all
        # groups (and reload their q tiles), which measured 26-57 ms where the
        # group split runs the same page tiles in 4.4 ms.  bf16 keeps the page
        # lanes it was tuned with.  ``split_groups`` names that coupling; it is
        # a local constexpr derived from an argument, so it adds no kernel
        # parameter and no compile variant (same form as tiles_per_page).
        split_groups: tl.constexpr = WITH_SCALE
        group_start = lane_tile if split_groups else 0
        group_step = tl.num_programs(1) if split_groups else 1
        for group in range(group_start, full, group_step):
            r0 = lo + group * GROUP_ROWS
            rows = r0 + rows_h
            packed = rows + OFFSET
            vis = tl.load(Visible + packed)
            vmax = tl.max(vis, axis=0)
            # q for the four heads: [GROUP_ROWS, 128] each, loaded once per
            # group (a page loop would otherwise re-read it 88 times).
            if vmax > TOPK:
                q0 = tl.load(Q + packed[:, None] * SQ0 + 0 * SQ1 + dims[None, :] * SQ2)
                q1 = tl.load(Q + packed[:, None] * SQ0 + 1 * SQ1 + dims[None, :] * SQ2)
                q2 = tl.load(Q + packed[:, None] * SQ0 + 2 * SQ1 + dims[None, :] * SQ2)
                q3 = tl.load(Q + packed[:, None] * SQ0 + 3 * SQ1 + dims[None, :] * SQ2)
                if WITH_SCALE:
                    qs0 = tl.load(QS + packed * SQS0 + 0).to(tl.float32)
                    qs1 = tl.load(QS + packed * SQS0 + 1).to(tl.float32)
                    qs2 = tl.load(QS + packed * SQS0 + 2).to(tl.float32)
                    qs3 = tl.load(QS + packed * SQS0 + 3).to(tl.float32)
                # Bounded by the widest row of the group; narrower rows mask their
                # store below, so the extra pages are loaded but never written.
                row_tiles = tl.cdiv(tl.minimum(vmax, WIDTH), PAGE) * tiles_per_page
                tile_start = 0 if split_groups else lane_tile
                tile_step = 1 if split_groups else tl.num_programs(1)
                for tile in tl.range(
                    tile_start,
                    row_tiles,
                    tile_step,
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
                        # Clamp in the int domain: libdevice.relu is fp32/fp16
                        # only, and relu(dot.to(fp32)) measured identical.
                        prod = (
                            tl.maximum(tl.dot(q0, kt, out_dtype=tl.int32), 0).to(
                                tl.float32
                            )
                            * qs0[:, None]
                        )
                        prod += (
                            tl.maximum(tl.dot(q1, kt, out_dtype=tl.int32), 0).to(
                                tl.float32
                            )
                            * qs1[:, None]
                        )
                        prod += (
                            tl.maximum(tl.dot(q2, kt, out_dtype=tl.int32), 0).to(
                                tl.float32
                            )
                            * qs2[:, None]
                        )
                        prod += (
                            tl.maximum(tl.dot(q3, kt, out_dtype=tl.int32), 0).to(
                                tl.float32
                            )
                            * qs3[:, None]
                        )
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
            prow = row + OFFSET
            visible = tl.load(Visible + prow)
            if visible > TOPK:
                query = tl.load(
                    Q + prow * SQ0 + heads[:, None] * SQ1 + dims[None, :] * SQ2,
                    mask=heads[:, None] < HEADS,
                    other=0,
                )
                if WITH_SCALE:
                    qsv = tl.load(
                        QS + prow * SQS0 + heads, mask=heads < HEADS, other=0.0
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
                        score = tl.sum(prod * qsv[:, None], axis=0) * ks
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
    group_rows = _group_rows_for_dtype(q.dtype, max_query_len)
    use_group = _would_group(
        q,
        cache,
        table,
        width,
        rows,
        max_query_len,
        identity_owners,
        group_rows,
        requests=starts.shape[0] - 1,
    )
    if not use_group and not identity_owners and owners is None:
        owners = _build_owners(q, table, starts)
    with_scale = q_scale is not None
    if use_group:
        kernel_group_rows = group_rows
        if q.dtype == torch.int8:
            # int8 prefers the 16-row tile up to 4096 rows (the 64-row tile
            # leaves the 40-lane group grid underfilled on the tails).
            small_limit = _SMALL_PACKED_CHUNK_ROWS
        else:
            small_limit = (
                _SMALL_PACKED_CHUNK_ROWS if requests > 1 else _SINGLE_PACKED_CHUNK_ROWS
            )
        if rows < small_limit:
            # Both dtypes: small chunks cannot fill the 40-lane grid with a
            # large tile, and a large tile also makes the backend reserve a
            # per-CTA workspace proportional to GROUP_ROWS (40 CTAs x G x 64KB:
            # 152 MiB at G=64, 40 MiB at G=16).
            kernel_group_rows = _SMALL_PACKED_GROUP_ROWS
        elif requests == 1:
            # Single-request chunks use one wave (20 CTAs) and a 32-row tile:
            # the per-CTA kernel workspace is programs * GROUP_ROWS * 64 KiB,
            # so 40x64=152 MiB -> 20x64=76 -> 20x32=38 MiB.  Multi-request
            # shapes keep 40 programs (20 CTAs cost them ~25%).
            if kernel_group_rows == _LARGE_PACKED_GROUP_ROWS:
                kernel_group_rows = _SINGLE_PACKED_GROUP_ROWS
            programs = min(programs, 20)
        # One program per request; the extra lanes split groups for int8 and
        # pages for small bf16 batches (``split_groups`` above).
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
            offset,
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
            GROUP_ROWS=kernel_group_rows,
            WITH_SCALE=with_scale,
            STAGES=_PACKED_STAGES if q.dtype == torch.int8 else _SCORE_STAGES,
            UNROLL=_PACKED_UNROLL if q.dtype == torch.int8 else _SCORE_UNROLL,
            num_warps=_SCORE_NUM_WARPS,
            **DISABLE_AUTO_BLOCKIFY,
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
        # Per-row keeps the measured wide-row unroll for int8 (UNROLL 4 -> 8 is
        # +6% on long100k when this path serves a wide chunk); the int8 packed
        # tile uses _PACKED_UNROLL above, bf16 packed uses _SCORE_UNROLL.
        UNROLL=(_ROW_UNROLL_WIDE if with_scale and width >= 8192 else _SCORE_UNROLL),
        IDENTITY_OWNERS=identity_owners,
        num_warps=_SCORE_NUM_WARPS,
        **DISABLE_AUTO_BLOCKIFY,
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
    global _DECODE_OP, _DECODE_IMPORT_TRIED, _QSA_REUSE_DECODE
    logger.debug("GEMS_ASCEND QSA_SELECT_PAGED_PREFILL")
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
    if width <= k:
        # Select-all: every visible column fits, so the scores cannot affect
        # the result.  Same fast path as decode; one tiny kernel, no score/TopK.
        _fill_visible_indices[(min(rows, _MAX_KERNEL_GRID),)](
            visible_blocks,
            block_indices,
            rows,
            k,
            _FILL_BLOCK,
            **DISABLE_AUTO_BLOCKIFY,
        )
        return
    # One chunk unless the FP32 logits would exceed the workspace budget; the
    # old 16/32-row cap turned a 512-row batch into ~80 launches.
    env_budget = os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB")
    if env_budget is None and _LOGITS_BUDGET > 0:
        # Derive from the cache budget in elements and align DOWN to the
        # 64-row bucket so _get_logits' rounded-up bucket still fits.
        max_rows = _LOGITS_BUDGET // width
        chunk_rows = max(1, (max_rows // _SCRATCH_ROW_GRAN) * _SCRATCH_ROW_GRAN)
        chunk_rows = min(rows, chunk_rows)
    else:
        try:
            budget_mb = int(
                env_budget if env_budget is not None else str(_LOGITS_DEFAULT_MB)
            )
        except ValueError as exc:
            raise ValueError("Invalid logits budget") from exc
        if budget_mb < 0:
            raise ValueError("Logits budget must be nonnegative")
        chunk_rows = min(rows, max(1, budget_mb * 1024 * 1024 // (width * 4)))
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
        if not _DECODE_IMPORT_TRIED:
            _DECODE_IMPORT_TRIED = True
            try:
                from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode import (
                    qsa_select_paged_decode as _op,
                )

                _DECODE_OP = _op
            except ImportError as exc:
                _QSA_REUSE_DECODE = False
                warnings.warn(
                    "[flaggems_vllm] QSA prefill decode-grouped reuse unavailable "
                    f"({exc}); using the prefill score path",
                    stacklevel=2,
                )
        if _DECODE_OP is not None:
            try:
                for first in range(0, rows, chunk_rows):
                    count = min(chunk_rows, rows - first)
                    _DECODE_OP(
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
                _QSA_REUSE_DECODE = False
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
            q,
            k_cache,
            page_table,
            width,
            rows,
            max_query_len,
            identity_owners,
            _group_rows_for_dtype(q.dtype, max_query_len),
            requests=page_table.shape[0],
        )
        owners = (
            None
            if (identity_owners or grouped)
            else _build_owners(q, page_table, query_start_loc)
        )
        # No tail slack: the shared top-k always runs its pad kernel.
        pad_slack = 0
        if _PIPE_ENABLED and rows > _PIPE_CHUNK_ROWS:
            # Finer chunks give the pipeline something to overlap.  Wide
            # chunks (>= 4k columns) are score-bound and like ~4k rows per
            # chunk; narrow ones are launch-bound and keep the budget chunk.
            if width >= 4096:
                chunk_rows = min(chunk_rows, _PIPE_CHUNK_ROWS)
            # The pipeline rotates two logits slots, so each chunk may use at
            # most half of the logits share (aligned down to the 64-row bucket).
            half = (
                (_LOGITS_BUDGET // 2) // width // _SCRATCH_ROW_GRAN
            ) * _SCRATCH_ROW_GRAN
            chunk_rows = min(chunk_rows, max(1, half))
        firsts = list(range(0, rows, chunk_rows))
        flats = [_get_logits(chunk_rows, width, q.device, pad_slack, slot=0)]
        if _PIPE_ENABLED and len(firsts) > 1:
            # Only the two-stream chunk pipeline rotates between two logits
            # slots; the serial loop below reads flats[0] for every chunk, so
            # an unconditional second slot doubles peak logits memory
            # (long100k: 930 MiB -> 1860 MiB) for nothing.
            flats.append(_get_logits(chunk_rows, width, q.device, pad_slack, slot=1))
        # Every row selects from [0, visible_blocks[row]), so the TLE range
        # pipeline needs no ranges kernel: hand it a zero row-start buffer and
        # the visibility counts as row ends (same trick as the decode op).
        row_starts = _get_row_starts(q.device, chunk_rows) if _TLE_TOPK_OK else None
        if _PIPE_ENABLED and len(firsts) > 1:
            main = torch.npu.current_stream()
            topk_stream = _pipe_stream(q.device)
            ready = torch.npu.Event()
            ready.record(main)
            topk_stream.wait_event(ready)
            ev_score = []
            ev_topk = []
            try:
                for index, first in enumerate(firsts):
                    count = min(chunk_rows, rows - first)
                    flat = flats[index % 2]
                    # Do not overwrite a buffer the top-k of chunk-2 still reads.
                    if index >= 2:
                        main.wait_event(ev_topk[index - 2])
                    chunk = flat[: count * width].view(count, width)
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
                    scored = torch.npu.Event()
                    scored.record(main)
                    ev_score.append(scored)
                    with torch.npu.stream(topk_stream):
                        topk_stream.wait_event(scored)
                        chunk_starts = (
                            _get_row_starts(q.device, chunk_rows)
                            if _TLE_TOPK_OK
                            else None
                        )
                        _chunk_topk(
                            chunk,
                            visible_blocks[first : first + count],
                            block_indices[first : first + count],
                            count,
                            width,
                            k,
                            chunk_starts,
                        )
                        done = torch.npu.Event()
                        done.record(topk_stream)
                    ev_topk.append(done)
                main.wait_event(ev_topk[-1])
                return
            except Exception as exc:  # noqa: BLE001 - fall back to the serial loop
                topk_stream.synchronize()
                warnings.warn(
                    "[flaggems_vllm] QSA prefill chunk pipeline failed "
                    f"({type(exc).__name__}: {exc}); using the serial loop",
                    stacklevel=2,
                )
        for first in firsts:
            count = min(chunk_rows, rows - first)
            chunk = flats[0][: count * width].view(count, width)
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
            _chunk_topk(
                chunk,
                visible_blocks[first : first + count],
                block_indices[first : first + count],
                count,
                width,
                k,
                row_starts,
            )


__all__ = ["qsa_select_paged_prefill"]
