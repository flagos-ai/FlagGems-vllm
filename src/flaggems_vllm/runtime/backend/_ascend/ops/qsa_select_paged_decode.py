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

"""QSA decode compressed-block selection (Ascend).

Same operator contract as ``flaggems_vllm.ops.qsa_select_paged_decode``
(see that module's docstring), plus an int8 variant for backends without
fp8: int8 q/k_cache carry per-token-head dequant scales (q_scale
[rows, heads], k_scale [blocks, page_size, 1]) and score per CANN's
QuantLightningIndexer semantics,
``score[c] = sum_h relu(qs_h * ks_c * (q_h . k_c)) / sqrt(head_dim)``.

Ascend specifics: scoring uses a page-tiled, persistent cube kernel
(``tl.dot`` on the AIC side): the physical page is a scalar per page body
so the K tile load is affine (the prerequisite for cube lowering on this
backend).  A work item is a whole row — ``q``/``visible``/``request`` load
once, then the page loop walks only the pages inside ``visible`` — and
``BLOCK_N`` covers a full page, so a page costs one dot instead of one per
128-column tile (measured ~1.9x on 910B at the production shape).  Rows
whose visible columns all fit ``block_topk`` skip scoring entirely, and
``columns <= block_topk`` skips the whole pipeline (the answer is [0,
visible) + -1 without any score).  Shapes that cannot use the dot path
(heads > 16 or non-pow2 head_dim) raise NotImplementedError.
Top-k runs the shared seg-sort kernels directly when the flagtree build
provides the TLE custom ops and the geometry is exact (``k == 512``, at most
7 segments, props scratch within budget): ``_run_segsort_nopad`` launches
just the segment sort and the merge, and the sort reads the last rows' tail
in place because the logits buffer is allocated with one segment of slack
(``_get_logits(..., slack=seg_len)``).  That is one launch fewer than the
shared route's pad + sort + merge, worth -11% of the top-k at rows=8 and
-0.5..-2% at 128..512.  Everything else (k != 512, > 7 segments, no TLE)
falls back to ``persistent_topk``.  ``top_k_per_row_prefill`` itself is
unmodified.
Wide bf16 batches (rows >= 8 on the hand-synced path; the auto-sync fallback
starts at 256; columns in the 8-9 group window) instead
take the grouped path: the cube stores the relu'd dot products of a 10-page
group into a per-group GM workspace, the vector reduces the heads and runs
one hardware sort per group, and a fused pair/final merge kernel finishes
(the two-kernel form is kept as a fallback).  A hand-written cube->vector
event per group lets the sort overlap the next group's dots (-18~-23% at 512
rows); it needs the bytecode-v4 workaround during this kernel's compilation
(see docs/qsa_guide/09) and falls back to the auto-sync form on failure.
FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0 disables only the hand-written sync; the
auto-sync grouped form still runs for rows >= 256.
Without TLE custom ops everything uses persistent_topk's radix-histogram
route (~300us/row).  The TLE path serves decode_query_len == 1 only; longer
speculative queries stay on persistent_topk.  Note that ``persistent_topk``
only accepts ``k in (512, 1024, 2048)``, so an Ascend ``block_topk`` outside
that set (the generic contract allows 1..4096) must be served by the TLE path
or it raises inside the shared op; production configs use 512/2048.
"""

import logging
import os
import subprocess
import tempfile
import threading
import warnings
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.backends.ascend.compiler as _ascend_compiler
import triton.language as tl
import triton.language.extra.cann.libdevice as libdevice

from flaggems_vllm.ops.qwen4.qsa_select_paged_decode import _MAX_BLOCK_TOPK
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.runtime.backend._ascend.ops.persistent_topk import persistent_topk
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (
    _SORT_IMPL_BASE,
    _TLE_IMPORT_OK,
    SEGSORT_SEG,
    SORT_TMP_MUL,
    _ascend_topk_seg_merge_kernel,
    _ascend_topk_seg_sort_kernel,
    _merge4_exhaust,
)

try:
    import triton.experimental.tle as tle
    import triton.language.extra.cann.extension as al
except ModuleNotFoundError:  # stock Triton: the grouped path stays off
    tle = None
    al = None

logger = logging.getLogger(__name__)

# Ascend supports bf16 (page-aligned compressed cache) and int8 (with
# dequant scales); fp8 cast kernels are missing on torch_npu for 910B.
_ASCEND_QSA_DTYPES = (torch.bfloat16, torch.int8)
_INT8_SCALE_DTYPES = (torch.float16, torch.float32)

_SCORE_MAX_BLOCK_N = 256
# Largest K pool (pages) that still favours the unmasked interior tile; see
# the load comment in the score kernel for the measured crossover.
_INTERIOR_UNMASKED_MAX_PAGES = 8192
_SCORE_NUM_WARPS = 4
# bf16 page-loop unrolling: 4 lets the compiler interleave the next page's DMA
# with the current dot (A/B on the old 256-wide tile: 1.07x/1.17x/1.22x at
# 32/128/512 rows).  With num_stages=1, unroll 8 costs +25% at 512 rows and 16
# costs +20%, so bf16 stays at 4.  Two program waves are NOT adopted:
# rows=1 regressed 0.84x.  (int8 has its own value below.)
_SCORE_UNROLL = 4
# int8 wants a deeper page loop: its tile is half the bytes and its epilogue is
# heavier, so more pages in flight pay off.  Re-tuned after the dot M dropped to
# 4 heads (the old tuning assumed M=16 and a 4x larger epilogue); interleaved
# A/B at rows=128/512: bf16 unroll=4 keeps -3.6~-4.7% from num_stages=1, int8
# unroll=8 + num_stages=1 is -5.6~-5.7%.  unroll=8 with the default num_stages
# is +25% for bf16, so the two knobs must move together.
# int8 re-swept after BLOCK_N dropped from 256 to 192: 16 is now the best
# unroll at rows 64/128/256/320/512 (-2..-5%); 8 stays the comment below for
# the old 256-wide tile.
_SCORE_UNROLL_INT8 = 16
# Small int8 batches still prefer 8: rows 2/4/8/16 measured +9..10% at 16,
# while rows>=32 is flat and the large shapes gain 2..5%.  Gate on rows.
_SCORE_INT8_UNROLL16_ROWS = 32
_SCORE_UNROLL_INT8_SMALL = 8
# Explicit pipeline depth: the compiler default is 2, but after the M change
# num_stages=1 is faster at every row count measured (1/8/32/53/64/128/512).
_SCORE_NUM_STAGES = 1
# Page lanes per row once the batch fills the cube cores.  Re-tuned after the
# M change: bf16 is best at 2 (rows=128/512 -4.7%/-1.8% vs 4 lanes; 8 lanes is
# +20%).  int8 starts at 2 as well but drops to _SCORE_PAGE_LANES_INT8 for
# rows >= _SCORE_INT8_ONE_LANE_ROWS (below).  Rows under the core count keep
# the cores//rows split (capped) so a tiny batch still fills the device.
_SCORE_PAGE_LANES = 2
# int8 prefers a single page lane once the batch is four cube-core widths
# wide.  Interleaved A/B (full op, 910B4, three rounds, unroll 8 / stages 1):
# rows=512 -2.1~-3.5%, 320 -3.5%, 256 -1.7~-4.1%; 128 is a coin flip
# (+2.6%/-2.8% across rounds) and 64/32/53 want two lanes, so the threshold
# sits at 256.  bf16 keeps two lanes (-3.5% at 512 otherwise).
_SCORE_PAGE_LANES_INT8 = 1
_SCORE_INT8_ONE_LANE_ROWS = 256
# Page lanes for batches smaller than the cube-core count (rows < cores).
# The historical split is ``cores // rows``, which gives rows=1 twenty CTAs of
# ~4 pages each; the per-program fixed cost then dominates (measured rows=1:
# 20 lanes 32.9 us vs 5..8 lanes 26.0 us for int8, 29.7 vs 25.5 for bf16).
# Cap the lane count instead; rows >= cores is unaffected.
_SCORE_SMALL_GRID_CAP = 8
# Mid batches (cores <= rows < the grouped threshold) want one more page lane:
# 20/24/32/40/48/53 rows measured 0/-1.2/-2.2/+2.7*/-1.7/-3.9% vs two lanes
# (*40 rows -5.2%), and never worse.  int8 keeps two lanes (3 measured +3~4%).
_SCORE_MID_LANES = 3

# ---------------------------------------------------------------------------
# Grouped score+select (bf16)
#
# The per-page epilogue forces one cube<->vector handshake per page.  This
# path pays it once per *group*: the cube stores the relu'd dot products of a
# whole group of pages into a GM workspace, and the vector reduces the heads
# and runs the hardware sort for that group.  The sort then hides under the
# next group's dots, so the separate top-k stage leaves the critical path.
# Measured on 910B4 (rows=512, columns=16896, full visible): score+segsort
# 3229 us -> grouped 2361 us + merge 110 us = 2514 us (-22%), capture
# 0.99999; see docs/qsa_guide/04_把选择藏进打分.md.
#
# Group geometry: GP pages per group with GP*PAGE_SIZE <= SEG (the pow2 sort
# width), so a group is never split across programs.  The shared merge kernel
# is exact only up to 7 ways and a one-kernel three-level merge faults, so 8..9
# groups go through the fused pair/final merge below.
_GROUPED_SEG = 2048
_GROUPED_MIN_ROWS = 256  # auto-sync path: the sort stays on the critical path
# Hand-synced path: the in-group sort overlaps the next group's dots, so even
# 8-row batches win once the row is split into two group lanes.
_GROUPED_SYNC_MIN_ROWS = 8
_GROUPED_MIN_GROUPS = 8
_GROUPED_MAX_GROUPS = 9
_GROUPED_TOPK = 512
# Score-kernel knob for the grouped path (swept separately from the per-page
# kernel: the group loop changes what the compiler can overlap).  The backend
# pipelines the loop itself, so a deep unroll only bloats the body: interleaved
# A/B of the whole op vs CANN (3 rounds, 910B4) gives unroll 2/3/4 at rows
# 32 = 0.786/0.791/0.729, 64 = 0.858/0.860/0.829, 128 = 0.892/0.885/0.840,
# 256 = 0.981/0.969/0.932, 320 = 0.970/0.965/0.931, 512 = 0.956/0.955/0.917.
# Two wins or ties everywhere (3 is within noise below 80 rows), so it
# replaces the old 4.
_GROUPED_UNROLL = 2
_GROUPED_NUM_STAGES = 1
_GROUPED_MULTIBUFFER = False
# Extra backend compile options for the grouped kernel (empty = defaults).
_GROUPED_COMPILE_OPTS = {}
# One-kernel merge (pairs + final) is the default; set False to fall back to
# the two-kernel form (kept for A/B and as a safety valve).
_GROUPED_FUSED_MERGE = True
# Group lanes per row: each program owns a subset of the row's 9 groups, so the
# row is split across GSPLIT CTAs.  Two lanes measured -5..-23% from rows=8 to
# 255 and neutral above (the workspace slot is per (row, group), so the split is
# safe for the hand-synced path; the auto-sync fallback reuses one slot per row
# and must stay at one lane).
_GROUPED_GSPLIT = 2
# The v4 bytecode swap below mutates a process-global compiler hook; serialize
# our own compiles so two loads cannot interleave save/restore and leave the
# workaround installed.  Other operators compiling in the same window are the
# upstream bug this workaround exists for; a Python lock cannot cover them.
_GROUPED_COMPILE_LOCK = threading.Lock()
# Fuse the two merge levels into the grouped kernel when one CTA owns the whole
# row (rows>=256; GSPLIT=2 is neutral there, so the row can stay in one CTA).
_GROUPED_ENABLED = tle is not None and _TLE_IMPORT_OK
# Opt-in cross-core pipeline: hand-written sync_block + per-group workspace
# slots.  It needs the bytecode-v4 workaround (CANN 9.2.1's bishengir-opt
# cannot parse the v6 bytecode that "sort_1d_pack + sync_block + tl.dot"
# emits), so it is off by default and applied only around this kernel's
# compilation.  Measured -13~-16% vs the auto-sync grouped path.
_GROUPED_SYNC_ENV = "FLAGGEMS_ASCEND_QSA_GROUPED_SYNC"


def _linalg_to_bc_v4(linalg, metadata, opt):
    with tempfile.TemporaryDirectory() as tmpdir:
        ttadapter_path = os.path.join(tmpdir, "kernel.ttadapter.mlir")
        bc_path = os.path.join(tmpdir, "kernel.mlirbc")
        Path(ttadapter_path).write_text(linalg)
        triton_mlir_opt_path = _ascend_compiler._get_triton_mlir_opt_path()
        subprocess.run(
            [
                triton_mlir_opt_path,
                ttadapter_path,
                "--emit-bytecode",
                "--emit-bytecode-version=4",
                "-o",
                bc_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with open(bc_path, "rb") as f:
            return f.read()


_GROUPED_MANUAL_OK = True


def _grouped_manual_sync() -> bool:
    if not _GROUPED_MANUAL_OK:
        return False
    return os.environ.get(_GROUPED_SYNC_ENV, "1") != "0"


def _grouped_min_rows() -> int:
    # The hand-synced pipeline wins from ~8 rows once the row is split into
    # two group lanes; the auto-sync fallback loses below 256 (the sort stays
    # on the critical path there).
    if _grouped_manual_sync():
        return _GROUPED_SYNC_MIN_ROWS
    return _GROUPED_MIN_ROWS


def _grouped_gsplit(rows: int, cores: int) -> int:
    """Group lanes per row for small batches.

    Two lanes is the default.  After BLOCK_N dropped to 192 the sweet spot
    moved: rows 48..79 want three lanes (rows=48/53/56/64 measured -2..-6%),
    while rows<=32 and >=80 want two (rows=32 g3 +1.7%, rows=80 +1.1%,
    rows=128 tie).  The old wave-efficiency rule picked three at 12/24/32;
    that was tuned for the 256-wide tile and is now wrong.
    """
    if 48 <= rows < 80:
        return 3
    return _GROUPED_GSPLIT


# Grouped scratch is pooled by row bucket, not by exact batch size: the
# serving batch changes every step, and an exact-row cache would retain one
# allocation (144 KiB/row at bf16, 288 KiB at fp32) per size ever seen.
# FP32 by default: the workspace holds per-head products, and rounding them
# to bf16 was a real (if rare) source of top-k inversions; bf16 is kept as
# an explicit *approximate* mode for memory-constrained deployments.
_GROUPED_WS_DTYPE = (
    torch.bfloat16
    if os.environ.get("FLAGGEMS_QSA_GROUPED_WS", "fp32").lower() == "bf16"
    else torch.float32
)
# The budget bounds *retained* scratch, not the memory one call needs: a call
# can hold several buffers at once (workspace + proposals + ...).  Eviction is
# same-stream only; when nothing can be evicted the request is served from an
# uncached temporary, so retention stays under the budget.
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
    """LRU scratch buffer, bounded by ``_SCRATCH_BUDGET_BYTES``.

    Entries are keyed by stream (first tuple element), and only entries of the
    *same* stream are evicted: reusing a freed block on another stream could
    overlap a kernel still reading it.  ``protect`` holds keys acquired earlier
    in the same call.  When retention would exceed the budget and nothing can
    be evicted, the buffer is returned uncached so the budget still holds.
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
                return factory()  # do not grow past the budget
            _, size = _SCRATCH.pop(victim)
            _SCRATCH_BYTES -= size
        buf = factory()
        _SCRATCH[key] = (buf, nbytes)
        _SCRATCH_BYTES += nbytes
        return buf


def _grouped_geometry(
    rows, columns, page_size, tiles_per_page, block_topk, is_int8, contiguous
):
    """``(gp, seg, group_cols, groups, slots)`` or None when unsupported."""
    if not (_GROUPED_ENABLED and contiguous and tiles_per_page == 1):
        return None
    if is_int8 or block_topk != _GROUPED_TOPK or rows < _grouped_min_rows():
        return None
    gp = max(1, _GROUPED_SEG // page_size)
    group_cols = gp * page_size
    if group_cols > _GROUPED_SEG:
        return None
    groups = triton.cdiv(columns, group_cols)
    if groups < _GROUPED_MIN_GROUPS or groups > _GROUPED_MAX_GROUPS:
        return None
    return gp, _GROUPED_SEG, group_cols, groups, groups + 2


def _grouped_ws_key(device, rows, pad_heads, seg, slots, stream=None):
    stream = _stream_key() if stream is None else stream
    return (
        stream,
        "grouped_ws",
        device,
        _scratch_rows(rows),
        pad_heads,
        seg,
        slots,
        _GROUPED_WS_DTYPE,
    )


def _get_grouped_ws(device, rows, pad_heads, seg, slots, protect=()):
    # One workspace slot per (row, group): the cube never overwrites a slot a
    # vector program is still reading, so the only cross-core dependency is
    # the "products ready" event per group.
    bucket = _scratch_rows(rows)
    dtype = _GROUPED_WS_DTYPE
    stream = _stream_key()
    key = _grouped_ws_key(device, rows, pad_heads, seg, slots, stream)
    nbytes = bucket * slots * pad_heads * seg * dtype.itemsize

    def _make():
        return torch.empty(
            (bucket * slots * pad_heads * seg,), dtype=dtype, device=device
        )

    return _scratch_take(key, nbytes, _make, protect, stream)


def _grouped_props_key(device, rows, slots, topk, stream=None):
    stream = _stream_key() if stream is None else stream
    return (stream, "grouped_props", device, _scratch_rows(rows), slots, topk)


def _get_grouped_props(device, rows, slots, topk, protect=()):
    bucket = _scratch_rows(rows)
    stream = _stream_key()
    key = _grouped_props_key(device, rows, slots, topk, stream)
    nbytes = bucket * slots * 2 * topk * 4

    def _make():
        return torch.empty(
            (bucket, slots, 2 * topk), dtype=torch.float32, device=device
        )

    return _scratch_take(key, nbytes, _make, protect, stream)


def _grouped_got_key(device, rows, stream=None):
    stream = _stream_key() if stream is None else stream
    return (stream, "grouped_got", device, _scratch_rows(rows))


def _get_grouped_got(device, rows, protect=()):
    bucket = _scratch_rows(rows)
    stream = _stream_key()

    def _make():
        return torch.empty((bucket, 2), dtype=torch.int32, device=device)

    return _scratch_take(
        _grouped_got_key(device, rows, stream), bucket * 2 * 4, _make, protect, stream
    )


def _get_logits(rows, columns, device, slack=0):
    """Ascend-local fp32 logits scratch, keyed per stream.

    The generic module's cache is device-wide; a per-stream key keeps two
    streams from writing the same buffer.
    """
    bucket = _scratch_rows(rows)
    size = bucket * columns + slack
    stream = _stream_key()
    key = (stream, "logits", device, bucket, columns, slack)

    def _make():
        return torch.empty(size, dtype=torch.float32, device=device)

    flat = _scratch_take(key, size * 4, _make, stream=stream)
    return flat[: rows * columns].view(rows, columns)


# Largest head count the score kernel serves (the dot's M must cover it).
_SCORE_MAX_HEADS = 16
_FILL_BLOCK = 1024


def _row_starts_key(device, rows: int, stream=None):
    stream = _stream_key() if stream is None else stream
    return (stream, "row_starts", device, _scratch_rows(rows))


def _get_row_starts(device, rows: int, protect=()) -> torch.Tensor:
    """Cached all-zero row starts for the TLE range entry.

    QSA's per-row range is ``[0, visible_blocks[row])``, so the TLE decode
    path does not need its ranges kernel when the row starts are all zero.
    """
    bucket = _scratch_rows(rows)
    stream = _stream_key()

    def _make():
        return torch.zeros((bucket,), dtype=torch.int32, device=device)

    return _scratch_take(
        _row_starts_key(device, rows, stream), bucket * 4, _make, protect, stream
    )


@lru_cache(maxsize=None)
def _score_programs(device_index):
    """Persistent grid size: ~cube core count (measured to saturate at 20
    on 910B), with a safe fallback when the property query fails."""
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        for key in ("cube_core_num", "aic_core_num", "num_aicore"):
            count = props.get(key)
            if isinstance(count, int) and count > 0:
                return min(20, count)
    except (AttributeError, RuntimeError, TypeError):
        pass
    return 20


@lru_cache(maxsize=None)
def _is_910b(device_index):
    """Same predicate as the prefill kernel's 910B gate."""
    try:
        return torch.npu.get_device_name(device_index).startswith("Ascend910B")
    except (AttributeError, RuntimeError, TypeError):
        return False


def _score_pad_heads(device_index, heads: int) -> int:
    """Dot M for the score kernel: ``max(4, next_pow2(heads))`` on 910B.

    ``tl.dot``'s M only has to cover the real heads -- the cube pads M up to
    its fractal internally -- so padding 4 heads to 16 only widened the
    per-page epilogue (relu / int32->fp32 / q_scale multiply / head reduce)
    and the fixpipe traffic.  Measured on 910B4 (rows=512, columns=16896,
    logits bit-identical to the M=16 kernel): int8 score 1276.0 -> 1123.4 us
    (-12.0%), bf16 1198.5 -> 1157.3 us (-3.4%).  Other SKUs keep M=16 until
    M<16 is verified there.
    """
    wide = max(16, triton.next_power_of_2(heads))  # legacy / non-910B
    narrow = max(4, triton.next_power_of_2(heads))  # only smaller for heads<=8
    if narrow >= wide:
        return wide
    index = device_index
    if index is None:
        index = torch_device_fn.current_device()
    return narrow if _is_910b(index) else wide


# persistent_topk's radix route batches rows by workspace capacity
# (~17056B/row) and its batch loop does not offset later batches — size the
# workspace so every row fits in one batch.
_TOPK_WS_BYTES_PER_ROW = 20480


def _get_topk_workspace(device, rows: int, protect=()) -> torch.Tensor:
    bucket = _scratch_rows(rows)
    size = max(1024 * 1024, bucket * _TOPK_WS_BYTES_PER_ROW)
    stream = _stream_key()

    def _make():
        return torch.empty((size,), dtype=torch.uint8, device=device)

    return _scratch_take(
        (stream, "topk_ws", device, bucket), size, _make, protect, stream
    )


# TLE topk (top_k_per_row_decode) is preferred when the flagtree build
# provides the dsa custom ops (measured ~torch.topk level, i.e. hundreds of
# us instead of persistent_topk's ~300us/row radix route).  Only
# decode_query_len == 1 maps onto its (next_n, seq_lens) contract without
# extra compute: row i then covers exactly [0, visible_blocks[i]).
# FLAGGEMS_ASCEND_QSA_TOPK=persistent forces the fallback (debug/benchmark).
_TLE_TOPK_ENABLED = _TLE_IMPORT_OK
_TLE_TOPK_ENV = "FLAGGEMS_ASCEND_QSA_TOPK"
_TLE_TOPK_BAD_VOCAB: set = set()  # per-vocab compile failures (UB overflow)

# Probed failure zones of the TLE pipeline (flagtree 0.7.1a1 + bishengir
# 1.2.0, tools/dbg_ascend_tle_topk_probe.py) — route around them until the
# upstream op is fixed:
#   * eight seg-sort segments (one more than the second merge level can hold):
#     the merge SILENTLY drops part of the last way
#   * vocab > 32768: outside the probed scope
#   * rowsort UB-overflows at vocab 5632-6144 (and possibly lower): those
#     raise at compile time and are caught per-vocab into _TLE_TOPK_BAD_VOCAB

# Rows split between the two topk backends (measured on 910B,
# columns=16896, k=512).  The shared top_k_per_row_prefill pipeline routes to
# seg-sort only for <= 64 rows (its upstream window); beyond that it would use
# the ~11-launch threshold pipeline, so QSA hands wider batches to
# persistent_topk instead.  Both branches are unmodified shared operators;
# this constant is QSA's own dispatch policy.

# For wider batches the shared pipeline would route to its ~11-launch
# threshold pipeline, so QSA used persistent_topk (4 launches: trivial +
# seg_sort + merge_level + merge_final).  Calling the shared seg-sort route
# directly is cheaper: 3 launches (pad + sort + merge) and the same hardware
# sort, measured at columns=16896 rows=128 186->130 us, rows=512 574->457 us.
# The route is private to top_k_per_row_prefill, so every guard it relies on
# is re-checked here and any failure falls back to persistent_topk.
_QSA_SEGSORT_BYTES = 96 * 1024 * 1024  # props scratch: rows*slots*2k*4


_SORT_PAD_DUMMY: dict = {}


def _get_sort_pad_dummy(device) -> torch.Tensor:
    """One-element scratch passed as the pad tensor when ``pad_rows == 0``.

    With ``pad_rows=0`` the sort kernel's ``row_id >= num_rows - pad_rows``
    branch is never taken, so this buffer is never read; the tail rows read
    the logits buffer directly (allocated with one segment of slack).
    """
    buf = _SORT_PAD_DUMMY.get(device)
    if buf is None:
        buf = torch.empty((1,), dtype=torch.float32, device=device)
        _SORT_PAD_DUMMY[device] = buf
    return buf


_TLE_TOPK_SEG_LEN = 2048  # upstream segment width up to 8 segments
_TLE_TOPK_MAX_SEGS = 7


def _tle_topk_safe(columns: int) -> bool:
    """Whether the shared seg-sort geometry is exact for this width.

    Mirrors the prefill op's rule: the upstream route cuts 2048-wide segments
    up to 8*2048 columns and 4096-wide beyond, and its second merge level only
    holds seven ways, so an eight-segment width must stay on persistent_topk.
    """
    if columns > 32768:
        return False
    seg_len = _TLE_TOPK_SEG_LEN if columns <= 8 * _TLE_TOPK_SEG_LEN else 4096
    return triton.cdiv(columns, seg_len) <= _TLE_TOPK_MAX_SEGS


def _segsort_geometry(rows: int, columns: int, topk: int):
    """``(seg_len, segs, slots)`` for the shared seg-sort geometry or None."""
    if topk != _GROUPED_TOPK or not _tle_topk_safe(columns):
        return None
    seg_len = SEGSORT_SEG if columns <= 8 * SEGSORT_SEG else 2 * SEGSORT_SEG
    segs = triton.cdiv(columns, seg_len)
    if segs > 7:  # exactness limit of the shared merge
        return None
    slots = segs + (1 if segs > 4 else 0)
    if rows * slots * 2 * topk * 4 > _QSA_SEGSORT_BYTES:
        return None
    return seg_len, segs, slots


def _run_segsort_nopad(logits, visible, out, rows, columns, topk, geometry) -> None:
    """Seg-sort top-k without the pad kernel (2 launches instead of 3)."""
    seg_len, segs, slots = geometry
    padw = segs * seg_len
    starts = _get_row_starts(logits.device, rows)
    props = _get_grouped_props(
        logits.device, rows, slots, topk, protect={_row_starts_key(logits.device, rows)}
    )
    _ascend_topk_seg_sort_kernel[(rows * segs,)](
        logits,
        starts,
        visible,
        _get_sort_pad_dummy(logits.device),
        props,
        logits.stride(0),
        rows,
        0,  # pad_rows: never take the copy branch
        TOPK=topk,
        SEGS=segs,
        SLOTS=slots,
        SEG_LEN=seg_len,
        PADW=padw,
        TMP_SZ=seg_len * SORT_TMP_MUL,
        SORT_IMPL=_SORT_IMPL_BASE,
        **DISABLE_AUTO_BLOCKIFY,
    )
    _ascend_topk_seg_merge_kernel[(rows,)](
        starts,
        visible,
        props,
        out,
        rows,
        TOPK=topk,
        SEGS=segs,
        SLOTS=slots,
        SEG_LEN=seg_len,
        **DISABLE_AUTO_BLOCKIFY,
    )


def _select_topk(
    logits,
    visible_blocks,
    block_indices,
    rows,
    columns,
    block_topk,
    decode_query_len,
    geometry=None,
) -> None:
    if (
        _TLE_TOPK_ENABLED
        and os.environ.get(_TLE_TOPK_ENV, "auto").lower() != "persistent"
        and decode_query_len == 1
        and columns not in _TLE_TOPK_BAD_VOCAB
        and geometry is not None
    ):
        try:
            # Two launches (sort + merge); the tail read uses the logits slack.
            _run_segsort_nopad(
                logits,
                visible_blocks,
                block_indices,
                rows,
                columns,
                block_topk,
                geometry,
            )
            return
        except Exception as exc:  # noqa: BLE001 - fall back, never break the op
            _TLE_TOPK_BAD_VOCAB.add(columns)
            warnings.warn(
                "[flaggems_vllm] Ascend QSA seg-sort route failed for "
                f"columns={columns} ({type(exc).__name__}); that vocab size "
                "falls back to persistent_topk",
                stacklevel=2,
            )
    # persistent_topk asserts k in (512, 1024, 2048); see the module docstring.
    persistent_topk(
        logits,
        visible_blocks,
        block_indices,
        _get_topk_workspace(logits.device, rows),
        k=block_topk,
        max_seq_len=columns,
    )


@triton.jit
def _fill_visible_indices(
    visible_blocks_ptr,
    out_ptr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """Write the full-selection top-k: ``0..visible-1`` then ``-1`` padding.

    Used when ``columns <= block_topk``: every visible column is selected, so
    the output does not depend on the scores at all.
    """
    row = tl.program_id(0)
    n = tl.load(visible_blocks_ptr + row)
    lane = tl.arange(0, BLOCK)
    out_row = out_ptr + row * TOPK
    for c in tl.static_range(0, (TOPK + BLOCK - 1) // BLOCK):
        pos = c * BLOCK + lane
        tl.store(out_row + pos, pos, mask=pos < n)
        tl.store(out_row + pos, -1, mask=(pos >= n) & (pos < TOPK))


@triton.jit
def _qsa_mqa_paged_score_page_kernel(
    q_ptr,
    k_cache_ptr,
    q_scale_ptr,
    k_scale_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_kscale_block,
    stride_table_req,
    stride_logits_row,
    columns,
    num_rows,
    num_pages,
    decode_query_len,
    block_topk,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WITH_SCALE: tl.constexpr,
    UNROLL: tl.constexpr,
    INTERIOR_UNMASKED: tl.constexpr,
) -> None:
    """Cube score kernel, two-level persistent loop (row outer, page inner).

    A work item is a whole row: ``q``/``visible``/``request`` are loaded once
    per row, then a page loop walks only the pages that fall inside
    ``visible`` (``cdiv(visible, PAGE_SIZE)``), so the rows' invisible pages
    cost nothing at all instead of one load+branch each.  The physical page
    is still a scalar inside the page body, so the K tile load stays affine —
    the prerequisite for ``tl.dot`` to lower to the cube unit (a per-lane
    gather scalarizes it).  ``BLOCK_N`` is sized to cover a whole page
    (page_size <= BLOCK_N), so each page is one dot and the per-page
    cube/vector sync is paid once per page instead of once per 128-column
    tile: with page_size=192 and 4 indexer heads, that alone is ~1.7x on
    910B (a 128-column tile leaves half of every second tile masked).

    Row-level parallelism is ``grid[0] = min(rows, cores)``; when the batch
    is smaller than the cube core count the page loop is additionally split
    across ``grid[1] = min(_SCORE_SMALL_GRID_CAP, cores // grid[0])`` programs,
    so a 1-row decode still uses the whole device.  At or above the core count
    each row's page stream is split into ``grid[1]`` lanes (2 for bf16 and for
    small int8 batches, 1 for int8 once rows >= 256, 3 for mid bf16): the rows'
    ``visible`` counts differ by up to 2x, and splitting the page stream keeps
    the cube/DMA pipes busy instead of ending on the unluckiest row.

    The indexer heads are zero-padded to PAD_HEADS = max(4, next_pow2(heads))
    on 910B (see ``_score_pad_heads``; the cube pads M internally, so a wider
    pad only widened the epilogue); padded heads contribute zero score.  int8
    (WITH_SCALE) dots natively to int32 — exact — then applies the dequant
    scales in fp32.
    """
    # Pages one K tile touches: the unmasked interior load (host-gated to
    # contiguous caches with one tile per page) may read this many pages past
    # its base, so the fast path needs that much slack in the cache.
    PAGE_SPAN: tl.constexpr = (BLOCK_N + PAGE_SIZE - 1) // PAGE_SIZE
    heads = tl.arange(0, PAD_HEADS)
    dims = tl.arange(0, BLOCK_D)
    offs = tl.arange(0, BLOCK_N)
    page_stride = tl.num_programs(1)
    lane_page = tl.program_id(1)
    inv_score_divisor = 1.0 / score_divisor
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        visible = tl.load(visible_blocks_ptr + row)
        # Rows whose visible columns all fit in block_topk are selected
        # wholesale by the top-k (both backends special-case them without
        # reading logits), so their scores are dead work — skip them.  The
        # logits row then keeps stale values, which is fine because every
        # consumer here is length-aware; a full-row-scanning top-k would
        # need -inf padding instead (see the module docstring).
        if visible > block_topk:
            request = row // decode_query_len
            qt = tl.load(
                q_ptr
                + row * stride_q_row
                + heads[:, None] * stride_q_head
                + dims[None, :],
                mask=heads[:, None] < NUM_HEADS,
                other=0.0,
            )
            if WITH_SCALE:
                qs = tl.load(
                    q_scale_ptr + row * NUM_HEADS + heads,
                    mask=heads < NUM_HEADS,
                    other=0.0,
                ).to(tl.float32)
            # Only the pages that hold visible columns: the tail beyond
            # ``visible`` is handled by the per-column ``live`` mask.  Fold
            # the ``columns`` bound into the visibility bound once per row
            # instead of comparing every column against both.
            vis = tl.minimum(visible, columns)
            num_tiles = tl.cdiv(vis, PAGE_SIZE) * TILES_PER_PAGE
            for tile in tl.range(
                lane_page, num_tiles, page_stride, loop_unroll_factor=UNROLL
            ):
                page = tile // TILES_PER_PAGE
                offs_p = (tile % TILES_PER_PAGE) * BLOCK_N + offs
                cols = page * PAGE_SIZE + offs_p
                physical_page = tl.load(
                    page_table_ptr + request * stride_table_req + page
                )
                # Clamp both bounds: a hostile page_table entry must not read
                # outside the cache.  Out-of-range pages are masked by ``live``.
                clamped_page = tl.minimum(tl.maximum(physical_page, 0), num_pages - 1)
                # ``clamped_page == physical_page`` is the in-range test for
                # both bounds at once (the clamp is the identity in range),
                # and ``cols < vis`` subsumes the old columns/visible pair.
                live = (
                    (cols < vis)
                    & (offs_p < PAGE_SIZE)
                    & (clamped_page == physical_page)
                )
                safe_page = clamped_page.to(tl.int64)
                k_ptrs = (
                    k_cache_ptr
                    + safe_page * stride_cache_block
                    + offs_p[:, None] * stride_cache_token
                    + dims[None, :]
                )
                if INTERIOR_UNMASKED:
                    if clamped_page <= num_pages - PAGE_SPAN:
                        # Interior page: the whole BLOCK_N-row tile (PAGE_SPAN
                        # pages worth) stays inside the cache, so one unmasked
                        # single-descriptor DMA is enough.  The columns past
                        # PAGE_SIZE are dropped by ``live``, so they never
                        # reach the logits.
                        keys = tl.load(k_ptrs)
                    else:
                        keys = tl.load(
                            k_ptrs,
                            mask=offs_p[:, None] < PAGE_SIZE,
                            other=0.0,
                        )
                else:
                    keys = tl.load(
                        k_ptrs,
                        mask=offs_p[:, None] < PAGE_SIZE,
                        other=0.0,
                    )
                if WITH_SCALE:
                    ks = tl.load(
                        k_scale_ptr + safe_page * stride_kscale_block + offs_p,
                        mask=offs_p < PAGE_SIZE,
                        other=0.0,
                    ).to(tl.float32)
                    # relu on the exact int32 dot: both dequant scales are
                    # positive, so relu(qs*ks*dot) == qs*ks*relu(dot).  Applying
                    # q_scale per head and k_scale once per column saves one
                    # [PAD_HEADS, BLOCK_N] fp32 multiply per page.
                    prod = tl.maximum(
                        tl.dot(qt, tl.trans(keys), out_dtype=tl.int32), 0
                    ).to(tl.float32)
                    score = tl.sum(prod * qs[:, None], axis=0) * ks
                else:
                    prod = tl.dot(qt, tl.trans(keys), out_dtype=tl.float32)
                    # ``libdevice.relu`` lowers to a library call that the
                    # backend folds into the L0C exit fixpipe ``pre_relu``
                    # (hivm-inline-fixpipe), so the relu costs nothing extra.
                    # ``tl.maximum(x, 0.0)`` cannot: it lowers to
                    # maxnumf -> vmax + vcmp/vsel NaN fixup, three vector ops
                    # per page that also block the fixpipe fusion.
                    score = tl.sum(libdevice.relu(prod), axis=0)
                # Padded q rows are exactly zero -> their dot rows are zero and
                # relu keeps them zero; no head mask needed on the output.
                tl.store(
                    logits_ptr + row * stride_logits_row + cols,
                    score * inv_score_divisor,
                    mask=live,
                )


@triton.jit
def _qsa_grouped_score_select_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    w_ptr,
    props_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    columns,
    num_rows,
    num_pages,
    decode_query_len,
    block_topk,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    UNROLL: tl.constexpr,
    INTERIOR_UNMASKED: tl.constexpr,
    GP: tl.constexpr,
    SEG: tl.constexpr,
    GROUP_COLS: tl.constexpr,
    GROUPS: tl.constexpr,
    SLOTS: tl.constexpr,
    TOPK: tl.constexpr,
    TMP_SZ: tl.constexpr,
    SORT_IMPL: tl.constexpr,
    MANUAL_SYNC: tl.constexpr = False,
    WS_SLOTS: tl.constexpr = 1,
    GSPLIT: tl.constexpr = 1,
) -> None:
    """Score + grouped select in one kernel (bf16).

    Mirrors ``_qsa_mqa_paged_score_page_kernel``'s page body, but instead of
    reducing the heads and storing one score vector per page, the cube
    stores the relu'd ``[PAD_HEADS, BLOCK_N]`` products into the row's GM
    workspace at the page's offset inside its group.  Once a group's pages
    are in, the vector sums the heads, masks the lanes past ``visible`` and
    runs one hardware sort for the group, emitting TOPK packed proposals.
    The per-page cube/vector handshake therefore becomes per-group.
    """
    PAGE_SPAN: tl.constexpr = (BLOCK_N + PAGE_SIZE - 1) // PAGE_SIZE
    heads = tl.arange(0, PAD_HEADS)
    dims = tl.arange(0, BLOCK_D)
    offs = tl.arange(0, BLOCK_N)
    p = tl.arange(0, SEG)
    oo = tl.arange(0, 2 * TOPK)
    tmp = tl.zeros([TMP_SZ], dtype=tl.float32)
    obuf = tl.zeros([2 * TOPK], dtype=tl.float32)
    inv_score_divisor = 1.0 / score_divisor
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        visible = tl.load(visible_blocks_ptr + row)
        vis = tl.minimum(visible, columns)
        if visible > TOPK:
            request = row // decode_query_len
            qt = tl.load(
                q_ptr
                + row * stride_q_row
                + heads[:, None] * stride_q_head
                + dims[None, :],
                mask=heads[:, None] < NUM_HEADS,
                other=0.0,
            )
            n_pages = tl.cdiv(vis, PAGE_SIZE)
            for g in tl.static_range(0, GROUPS):
                # Keep g constexpr so the sync_block event id (1 + g) is a
                # compile-time constant; GSPLIT only decides which CTAs run it.
                if g % GSPLIT == tl.program_id(1):
                    p0 = g * GP
                    n_here = tl.minimum(GP, n_pages - p0)
                    if n_here > 0:
                        for i in tl.range(0, n_here, loop_unroll_factor=UNROLL):
                            page = p0 + i
                            physical_page = tl.load(
                                page_table_ptr + request * stride_table_req + page
                            )
                            clamped_page = tl.minimum(
                                tl.maximum(physical_page, 0), num_pages - 1
                            )
                            safe_page = clamped_page.to(tl.int64)
                            k_ptrs = (
                                k_cache_ptr
                                + safe_page * stride_cache_block
                                + offs[:, None] * stride_cache_token
                                + dims[None, :]
                            )
                            if INTERIOR_UNMASKED:
                                if clamped_page <= num_pages - PAGE_SPAN:
                                    keys = tl.load(k_ptrs)
                                else:
                                    keys = tl.load(
                                        k_ptrs,
                                        mask=offs[:, None] < PAGE_SIZE,
                                        other=0.0,
                                    )
                            else:
                                keys = tl.load(
                                    k_ptrs,
                                    mask=offs[:, None] < PAGE_SIZE,
                                    other=0.0,
                                )
                            prod = libdevice.relu(
                                tl.dot(qt, tl.trans(keys), out_dtype=tl.float32)
                            )
                            off = i * PAGE_SIZE + offs
                            tl.store(
                                w_ptr
                                + (
                                    (row * WS_SLOTS + (g if MANUAL_SYNC else 0))
                                    * PAD_HEADS
                                    + heads[:, None]
                                )
                                * SEG
                                + off[None, :],
                                prod,
                                mask=(offs[None, :] < PAGE_SIZE) & (off[None, :] < SEG),
                            )
                        if MANUAL_SYNC:
                            al.sync_block_set(
                                "cube",
                                "vector",
                                1 + g,
                                al.PIPE.PIPE_FIX,
                                al.PIPE.PIPE_MTE2,
                            )
                            al.sync_block_wait(
                                "cube",
                                "vector",
                                1 + g,
                                al.PIPE.PIPE_FIX,
                                al.PIPE.PIPE_MTE2,
                            )
                        x = tl.load(
                            w_ptr
                            + (
                                (row * WS_SLOTS + (g if MANUAL_SYNC else 0)) * PAD_HEADS
                                + heads[:, None]
                            )
                            * SEG
                            + p[None, :]
                        ).to(tl.float32)
                        score = tl.sum(x, axis=0)
                        score = tl.where(
                            (p < GROUP_COLS) & (g * GROUP_COLS + p < vis),
                            score,
                            float("-inf"),
                        )
                        proposals = tle.dsa.ascend.raw(
                            "sort_1d_pack",
                            score * inv_score_divisor,
                            tmp,
                            True,
                            TOPK,
                            g * GROUP_COLS,
                            SORT_IMPL,
                            out=obuf,
                        )
                        tl.store(
                            props_ptr + (row * SLOTS + g) * 2 * TOPK + oo,
                            proposals,
                        )


@triton.jit
def _qsa_grouped_merge_kernel(
    row_starts,
    row_ends,
    props_ptr,
    got_ptr,
    out_indices_ptr,
    num_rows,
    TOPK: tl.constexpr,
    GROUPS: tl.constexpr,
    SLOTS: tl.constexpr,
    SEG_LEN: tl.constexpr,
    N_REST: tl.constexpr,
    GRID: tl.constexpr,
) -> None:
    """Both merge levels in one kernel: pairs (0-3, 4-7) then the 3-way final.

    One launch instead of two and no got round trip; the selections are
    bit-identical to the two-kernel form.  Measured -0.4% (rows=512) to
    -4.0% (rows=64) of the full op.
    """
    pid = tl.program_id(0)
    lanes = tl.arange(0, TOPK)
    oo = tl.arange(0, 2 * TOPK)
    in_ub = tle.dsa.alloc(
        [4 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    in_t = tle.dsa.to_tensor(in_ub)
    s_ub = tle.dsa.alloc([2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    for row_id in tl.range(pid, num_rows, GRID):
        row_len = tl.load(row_ends + row_id) - tl.load(row_starts + row_id)
        if row_len <= TOPK:
            tl.store(
                out_indices_ptr + row_id * TOPK + lanes,
                tl.where(lanes < row_len, lanes, -1),
            )
        else:
            base = props_ptr + row_id * SLOTS * 2 * TOPK
            l0 = tl.minimum(TOPK, tl.maximum(row_len, 0))
            l1 = tl.minimum(TOPK, tl.maximum(row_len - SEG_LEN, 0))
            l2 = tl.minimum(TOPK, tl.maximum(row_len - 2 * SEG_LEN, 0))
            l3 = tl.minimum(TOPK, tl.maximum(row_len - 3 * SEG_LEN, 0))
            l4 = tl.minimum(TOPK, tl.maximum(row_len - 4 * SEG_LEN, 0))
            l5 = tl.minimum(TOPK, tl.maximum(row_len - 5 * SEG_LEN, 0))
            l6 = tl.minimum(TOPK, tl.maximum(row_len - 6 * SEG_LEN, 0))
            l7 = tl.minimum(TOPK, tl.maximum(row_len - 7 * SEG_LEN, 0))
            for w in tl.static_range(0, 4):
                view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(base + w * 2 * TOPK + oo, view, [2 * TOPK])
            got_a = _merge4_exhaust(
                in_t, base + GROUPS * 2 * TOPK, 4, l0, l1, l2, l3, TOPK
            )
            for w in tl.static_range(0, 4):
                view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(base + (4 + w) * 2 * TOPK + oo, view, [2 * TOPK])
            got_b = _merge4_exhaust(
                in_t, base + (GROUPS + 1) * 2 * TOPK, 4, l4, l5, l6, l7, TOPK
            )
            for w in tl.static_range(0, 2):
                view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(base + (GROUPS + w) * 2 * TOPK + oo, view, [2 * TOPK])
            if N_REST == 1:
                view = tle.dsa.subview(in_ub, [2 * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(base + (GROUPS - 1) * 2 * TOPK + oo, view, [2 * TOPK])
            z = tl.zeros([], dtype=tl.int32)
            if N_REST == 1:
                # Nine groups: the last way is the 9th group, still outside
                # got_a/got_b.
                l_rest = tl.minimum(
                    TOPK, tl.maximum(row_len - (GROUPS - 1) * SEG_LEN, 0)
                )
            else:
                # Eight groups: got_b already contains the 8th group.  Passing
                # its length as a third way would merge group 7 twice (latent
                # bug found when rows < 56 started using the grouped path).
                l_rest = tl.zeros([], dtype=tl.int32)
            _merge4_exhaust(in_t, base, 2 + N_REST, got_a, got_b, l_rest, z, TOPK)
            tle.dsa.copy(base + oo, s_ub, [2 * TOPK])
            dval = tl.zeros([TOPK], dtype=tl.float32)
            didx = tl.zeros([TOPK], dtype=tl.int32)
            dval, didx = tle.dsa.ascend.raw(
                "unpack_sort", tle.dsa.to_tensor(s_ub), TOPK, out=[dval, didx]
            )
            tl.store(out_indices_ptr + row_id * TOPK + lanes, didx)


@triton.jit
def _qsa_grouped_merge_pairs_kernel(
    row_starts,
    row_ends,
    props_ptr,
    got_ptr,
    num_rows,
    TOPK: tl.constexpr,
    GROUPS: tl.constexpr,
    SLOTS: tl.constexpr,
    SEG_LEN: tl.constexpr,
    GRID: tl.constexpr,
) -> None:
    """Groups 0-3 -> slot GROUPS, groups 4-7 -> slot GROUPS+1 (4 ways each)."""
    pid = tl.program_id(0)
    in_ub = tle.dsa.alloc(
        [4 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    in_t = tle.dsa.to_tensor(in_ub)
    oo = tl.arange(0, 2 * TOPK)
    for row_id in tl.range(pid, num_rows, GRID):
        row_len = tl.load(row_ends + row_id) - tl.load(row_starts + row_id)
        if row_len > TOPK:
            base = props_ptr + row_id * SLOTS * 2 * TOPK
            l0 = tl.minimum(TOPK, tl.maximum(row_len, 0))
            l1 = tl.minimum(TOPK, tl.maximum(row_len - SEG_LEN, 0))
            l2 = tl.minimum(TOPK, tl.maximum(row_len - 2 * SEG_LEN, 0))
            l3 = tl.minimum(TOPK, tl.maximum(row_len - 3 * SEG_LEN, 0))
            l4 = tl.minimum(TOPK, tl.maximum(row_len - 4 * SEG_LEN, 0))
            l5 = tl.minimum(TOPK, tl.maximum(row_len - 5 * SEG_LEN, 0))
            l6 = tl.minimum(TOPK, tl.maximum(row_len - 6 * SEG_LEN, 0))
            l7 = tl.minimum(TOPK, tl.maximum(row_len - 7 * SEG_LEN, 0))
            for w in tl.static_range(0, 4):
                view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(base + w * 2 * TOPK + oo, view, [2 * TOPK])
            got_a = _merge4_exhaust(
                in_t, base + GROUPS * 2 * TOPK, 4, l0, l1, l2, l3, TOPK
            )
            for w in tl.static_range(0, 4):
                view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(base + (4 + w) * 2 * TOPK + oo, view, [2 * TOPK])
            got_b = _merge4_exhaust(
                in_t, base + (GROUPS + 1) * 2 * TOPK, 4, l4, l5, l6, l7, TOPK
            )
            tl.store(got_ptr + row_id * 2, got_a)
            tl.store(got_ptr + row_id * 2 + 1, got_b)


@triton.jit
def _qsa_grouped_merge_final_kernel(
    row_starts,
    row_ends,
    props_ptr,
    got_ptr,
    out_indices_ptr,
    num_rows,
    TOPK: tl.constexpr,
    GROUPS: tl.constexpr,
    SLOTS: tl.constexpr,
    SEG_LEN: tl.constexpr,
    N_REST: tl.constexpr,
    GRID: tl.constexpr,
) -> None:
    """Merge SA1 + SA2 (+ the last group) and unpack the indices."""
    pid = tl.program_id(0)
    lanes = tl.arange(0, TOPK)
    in_ub = tle.dsa.alloc(
        [4 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    in_t = tle.dsa.to_tensor(in_ub)
    oo = tl.arange(0, 2 * TOPK)
    s_ub = tle.dsa.alloc([2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    for row_id in tl.range(pid, num_rows, GRID):
        row_len = tl.load(row_ends + row_id) - tl.load(row_starts + row_id)
        if row_len <= TOPK:
            tl.store(
                out_indices_ptr + row_id * TOPK + lanes,
                tl.where(lanes < row_len, lanes, -1),
            )
        else:
            base = props_ptr + row_id * SLOTS * 2 * TOPK
            got_a = tl.load(got_ptr + row_id * 2)
            got_b = tl.load(got_ptr + row_id * 2 + 1)
            for w in tl.static_range(0, 2):
                view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(base + (GROUPS + w) * 2 * TOPK + oo, view, [2 * TOPK])
            if N_REST == 1:
                view = tle.dsa.subview(in_ub, [2 * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(base + (GROUPS - 1) * 2 * TOPK + oo, view, [2 * TOPK])
            z = tl.zeros([], dtype=tl.int32)
            l_rest = tl.minimum(TOPK, tl.maximum(row_len - (GROUPS - 1) * SEG_LEN, 0))
            _merge4_exhaust(in_t, base, 2 + N_REST, got_a, got_b, l_rest, z, TOPK)
            tle.dsa.copy(base + oo, s_ub, [2 * TOPK])
            dval = tl.zeros([TOPK], dtype=tl.float32)
            didx = tl.zeros([TOPK], dtype=tl.int32)
            dval, didx = tle.dsa.ascend.raw(
                "unpack_sort", tle.dsa.to_tensor(s_ub), TOPK, out=[dval, didx]
            )
            tl.store(out_indices_ptr + row_id * TOPK + lanes, didx)


def _run_grouped_score_select(
    q,
    k_cache,
    page_table,
    visible_blocks,
    block_indices,
    rows,
    columns,
    block_topk,
    decode_query_len,
    pad_heads,
    block_n,
    interior_unmasked,
    cores,
    geometry,
):
    gp, seg, group_cols, groups, slots = geometry
    device = q.device
    manual = _grouped_manual_sync()
    slots_used = groups if manual else 1
    # Pin everything this call acquires: the pool may evict to satisfy the
    # budget, and dropping a slot from the cache while this launch still uses
    # it would break the next acquisition.
    held = set()
    workspace = _get_grouped_ws(device, rows, pad_heads, seg, slots_used, protect=held)
    held.add(_grouped_ws_key(device, rows, pad_heads, seg, slots_used))
    props = _get_grouped_props(device, rows, slots, block_topk, protect=held)
    held.add(_grouped_props_key(device, rows, slots, block_topk))
    got = _get_grouped_got(device, rows, protect=held)
    held.add(_grouped_got_key(device, rows))
    row_starts = _get_row_starts(device, rows, protect=held)
    gsplit = _grouped_gsplit(rows, cores) if manual else 1

    def _launch(ws, manual_sync, lanes, ws_slots):
        # One place for the launch kwargs: the manual-sync retry below rebuilds
        # only (workspace, sync mode, lanes), so the two forms cannot drift.
        _qsa_grouped_score_select_kernel[(min(rows, cores), lanes)](
            q,
            k_cache,
            page_table,
            visible_blocks,
            ws,
            props,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            page_table.stride(0),
            columns,
            rows,
            k_cache.shape[0],
            decode_query_len,
            block_topk,
            float(q.shape[2] ** 0.5),
            PAGE_SIZE=k_cache.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            PAD_HEADS=pad_heads,
            BLOCK_N=block_n,
            BLOCK_D=triton.next_power_of_2(q.shape[2]),
            UNROLL=_GROUPED_UNROLL,
            INTERIOR_UNMASKED=interior_unmasked,
            GP=gp,
            SEG=seg,
            GROUP_COLS=group_cols,
            GROUPS=groups,
            SLOTS=slots,
            TOPK=block_topk,
            TMP_SZ=seg * 4,
            SORT_IMPL=_SORT_IMPL_BASE,
            MANUAL_SYNC=manual_sync,
            WS_SLOTS=ws_slots,
            GSPLIT=lanes,
            num_warps=_SCORE_NUM_WARPS,
            num_stages=_GROUPED_NUM_STAGES,
            multibuffer=_GROUPED_MULTIBUFFER,
            disable_auto_inject_block_sync=manual_sync,
            **DISABLE_AUTO_BLOCKIFY,
            **_GROUPED_COMPILE_OPTS,
        )

    if not manual:
        _launch(workspace, False, 1, 1)
    else:
        # sort_1d_pack + sync_block + tl.dot only compiles with the bytecode
        # v4 workaround; scope it to this launch's compilation and fall back
        # to the auto-sync form (which compiles unpatched) on any failure.
        with _GROUPED_COMPILE_LOCK:
            saved = _ascend_compiler.linalg_to_bc_by_triton_mlir_opt
            _ascend_compiler.linalg_to_bc_by_triton_mlir_opt = _linalg_to_bc_v4
            try:
                _launch(workspace, True, gsplit, groups)
            except Exception as exc:  # noqa: BLE001 - never break the op
                # Restore the compiler hook before retrying, so the fallback
                # compiles through the stock path.  The auto-sync form reuses
                # one workspace slot per row and must run one CTA per row.
                _ascend_compiler.linalg_to_bc_by_triton_mlir_opt = saved
                global _GROUPED_MANUAL_OK
                _GROUPED_MANUAL_OK = False
                warnings.warn(
                    "[flaggems_vllm] Ascend QSA hand-synced grouped path failed "
                    f"to compile ({type(exc).__name__}: {exc}); falling back to "
                    "the auto-sync grouped path for the rest of the process",
                    stacklevel=2,
                )
                _launch(
                    _get_grouped_ws(device, rows, pad_heads, seg, 1, protect=held),
                    False,
                    1,
                    1,
                )
            finally:
                _ascend_compiler.linalg_to_bc_by_triton_mlir_opt = saved

    # Merge grid: 200 CTAs measured -15% at rows=512 (one CTA per row is 26
    # waves); 48..127 rows want 32 CTAs (two waves over the 20 cores, 1.5-4
    # rows each), and tiny batches keep one CTA per row.
    if rows >= 256:
        merge_grid = 200
    elif rows >= 128:
        merge_grid = 100
    elif rows >= 48:
        # 48..127 rows: 32 CTAs (1.5-4 rows each) fill the 20 cores in two
        # waves; one CTA per row needs 3-7 waves.  Measured -2..-4% at 53/56/64.
        merge_grid = 32
    else:
        merge_grid = rows
    if _GROUPED_FUSED_MERGE:
        _qsa_grouped_merge_kernel[(merge_grid,)](
            row_starts,
            visible_blocks,
            props,
            got,
            block_indices,
            rows,
            TOPK=block_topk,
            GROUPS=groups,
            SLOTS=slots,
            SEG_LEN=group_cols,
            N_REST=groups - _GROUPED_MIN_GROUPS,
            GRID=merge_grid,
            **DISABLE_AUTO_BLOCKIFY,
        )
        return
    _qsa_grouped_merge_pairs_kernel[(merge_grid,)](
        row_starts,
        visible_blocks,
        props,
        got,
        rows,
        TOPK=block_topk,
        GROUPS=groups,
        SLOTS=slots,
        SEG_LEN=group_cols,
        GRID=merge_grid,
        **DISABLE_AUTO_BLOCKIFY,
    )
    _qsa_grouped_merge_final_kernel[(merge_grid,)](
        row_starts,
        visible_blocks,
        props,
        got,
        block_indices,
        rows,
        TOPK=block_topk,
        GROUPS=groups,
        SLOTS=slots,
        SEG_LEN=group_cols,
        N_REST=groups - _GROUPED_MIN_GROUPS,
        GRID=merge_grid,
        **DISABLE_AUTO_BLOCKIFY,
    )


def qsa_select_paged_decode(
    q,
    k_cache,
    page_table,
    visible_blocks,
    token_topk,
    compress_ratio,
    decode_query_len,
    block_indices,
    q_scale=None,
    k_scale=None,
) -> None:
    """See the generic module's docstring for the operator contract.

    int8 variant (Ascend): ``q`` int8 [rows, heads, head_dim] with
    ``q_scale`` [rows, heads] and ``k_cache`` int8 [blocks, page_size, 1,
    head_dim] with ``k_scale`` [blocks, page_size, 1] dequant scales
    (fp16 or fp32); scores follow the CANN QuantLightningIndexer formula.
    """
    logger.debug("GEMS_ASCEND QSA_SELECT_PAGED_DECODE")
    if q.dtype != k_cache.dtype:
        raise ValueError("QSA decode: q and k_cache must have the same dtype")
    if q.dtype not in _ASCEND_QSA_DTYPES:
        raise NotImplementedError(
            f"QSA decode: unsupported dtype {q.dtype}; "
            f"supported: {_ASCEND_QSA_DTYPES}"
        )
    is_int8 = q.dtype == torch.int8
    if (q_scale is None) != (k_scale is None):
        raise ValueError("QSA decode: pass both q_scale and k_scale, or neither")
    if is_int8 != (q_scale is not None and k_scale is not None):
        raise ValueError(
            "QSA decode: int8 q/k_cache require q_scale and k_scale; "
            "scales are only valid together with int8 inputs"
        )
    if is_int8:
        if q_scale.dtype not in _INT8_SCALE_DTYPES:
            raise ValueError(
                f"QSA decode: q_scale must be fp16/fp32, got {q_scale.dtype}"
            )
        if k_scale.dtype not in _INT8_SCALE_DTYPES:
            raise ValueError(
                f"QSA decode: k_scale must be fp16/fp32, got {k_scale.dtype}"
            )
    if q.ndim != 3:
        raise ValueError("QSA decode: q must be [rows, heads, head_dim]")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA decode: k_cache must be [blocks, page_size, 1, dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError(
            "QSA decode: k_cache head dim must match q "
            f"({k_cache.shape[3]} != {q.shape[2]})"
        )
    if any(
        t.device != q.device
        for t in (k_cache, page_table, visible_blocks, block_indices)
    ) or any(s is not None and s.device != q.device for s in (q_scale, k_scale)):
        raise ValueError("QSA decode: all operands must be on the same device")
    if page_table.ndim != 2 or page_table.dtype != torch.int32:
        raise ValueError("QSA decode: page_table must be int32 [requests, pages]")
    if visible_blocks.dtype != torch.int32:
        raise NotImplementedError(
            f"QSA decode: visible_blocks must be int32, got " f"{visible_blocks.dtype}"
        )
    if block_indices.dtype != torch.int32:
        raise TypeError("QSA decode: block_indices must be int32")
    if (
        q.stride(-1) != 1
        or k_cache.stride(-1) != 1
        or page_table.stride(-1) != 1
        or visible_blocks.stride(0) != 1
        or block_indices.stride(-1) != 1
    ):
        raise ValueError(
            "QSA decode: tensors must be contiguous in their innermost dim"
        )
    if compress_ratio <= 0 or token_topk % compress_ratio != 0:
        raise ValueError("QSA decode: token_topk must be a multiple of ratio")
    block_topk = token_topk // compress_ratio
    if block_topk < 1 or block_topk > _MAX_BLOCK_TOPK:
        raise NotImplementedError(
            f"QSA decode: block_topk must be in [1, {_MAX_BLOCK_TOPK}], "
            f"got {block_topk}"
        )
    rows = q.shape[0]
    if decode_query_len <= 0 or rows % decode_query_len != 0:
        raise ValueError("QSA decode: rows must be a multiple of query len")
    num_requests = rows // decode_query_len
    if page_table.shape[0] != num_requests:
        raise ValueError("QSA decode: page_table rows must equal num_requests")
    if visible_blocks.shape != (rows,):
        raise ValueError("QSA decode: visible_blocks must match query rows")
    if block_indices.shape != (rows, block_topk):
        raise ValueError(
            f"QSA decode: block_indices must be {(rows, block_topk)}, "
            f"got {tuple(block_indices.shape)}"
        )
    # The fill/top-k kernels address rows as ``row * block_topk``.
    if block_indices.stride(0) != block_topk:
        raise ValueError(
            "QSA decode: block_indices rows must be contiguous "
            f"(stride(0)={block_indices.stride(0)} != {block_topk})"
        )
    if is_int8:
        if q_scale.shape != (rows, q.shape[1]):
            raise ValueError(
                f"QSA decode: q_scale must be {(rows, q.shape[1])}, "
                f"got {tuple(q_scale.shape)}"
            )
        if k_scale.shape != k_cache.shape[:3]:
            raise ValueError(
                f"QSA decode: k_scale must be {tuple(k_cache.shape[:3])}, "
                f"got {tuple(k_scale.shape)}"
            )
        if q_scale.stride(-1) != 1 or q_scale.stride(0) != q.shape[1]:
            raise ValueError("QSA decode: q_scale must be contiguous")
        if k_scale.stride(-1) != 1 or k_scale.stride(1) != 1:
            raise ValueError("QSA decode: k_scale must be contiguous")
    if rows == 0:
        return

    columns = page_table.shape[1] * k_cache.shape[1]
    head_dim = q.shape[2]
    block_d = max(16, triton.next_power_of_2(head_dim))
    # The dot path needs exact-pow2 head_dim (no K-dim masking in the dot)
    # and heads within the dot's M cap; anything else is unsupported.
    if q.shape[1] > _SCORE_MAX_HEADS or head_dim != block_d:
        raise NotImplementedError(
            f"QSA decode: unsupported geometry heads={q.shape[1]} "
            f"head_dim={head_dim}; the Ascend score kernel supports "
            f"heads<=16 and pow2 head_dim"
        )
    with torch_device_fn.device(q.device):
        if columns <= block_topk:
            # Every visible column is selected: the answer is [0, visible) plus
            # -1 padding, independent of the scores.  Skip logits, scoring and
            # top-k entirely (short-context decode; the mixed case is handled
            # per row inside the score kernel).
            _fill_visible_indices[(rows,)](
                visible_blocks,
                block_indices,
                TOPK=block_topk,
                BLOCK=_FILL_BLOCK,
                **DISABLE_AUTO_BLOCKIFY,
            )
            return
        # One segment of slack after the last row lets the seg-sort read its
        # tail in place, which removes the pad kernel from the top-k route.
        sort_geom = (
            _segsort_geometry(rows, columns, block_topk)
            if _TLE_TOPK_ENABLED and decode_query_len == 1
            else None
        )
        # One dot per page: use the page width itself as BLOCK_N instead of
        # rounding up to a power of two.  The old 256-wide tile read 64 dead
        # rows per 192-column page (33% extra MTE1/fixpipe bytes); a plain
        # tl.dot accepts N=192 (verified against torch), so 192 pays off
        # 9-17% on bf16.  Pages whose width is not 16-aligned keep the pow2
        # form; wider pages still tile inside the page body.
        page_size = k_cache.shape[1]
        block_n = (
            page_size if page_size % 16 == 0 else triton.next_power_of_2(page_size)
        )
        block_n = min(_SCORE_MAX_BLOCK_N, max(128, block_n))
        tiles_per_page = triton.cdiv(k_cache.shape[1], block_n)
        # The unmasked interior tile reads BLOCK_N rows from the page base.
        # That is only provably in-bounds for a contiguous cache where the
        # whole tile stays in one page: a multi-tile page starts at an offset
        # and can overrun the page, and a strided cache has no "next page"
        # adjacency.  Everything else keeps the masked load (still correct).
        #
        # Cost of the unmasked form depends on whether the tile is exactly one
        # page:
        #   * BLOCK_N == page_size (the normal 192-column case): the tile reads
        #     exactly PAGE_SIZE rows, i.e. no extra bytes at all.  int8 measures
        #     -5.0..-7.1% at every pool size (2712/8192/16384/32768), so it takes
        #     the unmasked form unconditionally; bf16 is +/-0.5% (neutral) and
        #     keeps the historical pool cap to avoid churn.
        #   * BLOCK_N > page_size (unaligned or narrow pages): the tile reads
        #     rows past the page (PAGE_SPAN > 1).  That only pays while the cache
        #     is re-read (2712 pages +7%, 4096 +6%, 6144 +2%, 8192 even, 16384
        #     -4% with the old 256-wide tile), so large pools keep the masked
        #     form.
        one_page_tile = block_n == page_size
        interior_unmasked = (
            k_cache.is_contiguous()
            and tiles_per_page == 1
            and (
                k_cache.shape[0] <= _INTERIOR_UNMASKED_MAX_PAGES
                or (is_int8 and one_page_tile)
            )
        )
        index = q.device.index
        if index is None:
            index = torch_device_fn.current_device()
        pad_heads = _score_pad_heads(index, q.shape[1])
        cores = _score_programs(index)
        geometry = _grouped_geometry(
            rows,
            columns,
            k_cache.shape[1],
            tiles_per_page,
            block_topk,
            is_int8,
            k_cache.is_contiguous(),
        )
        if geometry is not None:
            _run_grouped_score_select(
                q,
                k_cache,
                page_table,
                visible_blocks,
                block_indices,
                rows,
                columns,
                block_topk,
                decode_query_len,
                pad_heads,
                block_n,
                interior_unmasked,
                cores,
                geometry,
            )
            return
        # The grouped path selects from its own proposals and never reads the
        # fp32 logits, so only allocate them once the per-page path is chosen.
        logits = _get_logits(
            rows,
            columns,
            q.device,
            slack=sort_geom[0] if sort_geom is not None else 0,
        )
        grid0 = min(rows, cores)
        # Once every cube core owns a row, split each row's page stream into
        # _SCORE_PAGE_LANES lanes (measured optimum for bf16 and int8 alike);
        # below that, keep splitting by cores//rows so a small batch still
        # fills the device.
        lanes = _SCORE_PAGE_LANES
        if not is_int8 and cores <= rows < _GROUPED_MIN_ROWS:
            lanes = _SCORE_MID_LANES
        if is_int8 and rows >= _SCORE_INT8_ONE_LANE_ROWS:
            lanes = _SCORE_PAGE_LANES_INT8
        grid1 = (
            lanes
            if rows >= cores
            else max(1, min(_SCORE_SMALL_GRID_CAP, cores // grid0))
        )
        grid = (grid0, grid1)
        if is_int8:
            unroll = (
                _SCORE_UNROLL_INT8
                if rows >= _SCORE_INT8_UNROLL16_ROWS
                else _SCORE_UNROLL_INT8_SMALL
            )
        else:
            unroll = _SCORE_UNROLL
        _qsa_mqa_paged_score_page_kernel[grid](
            q,
            k_cache,
            q_scale if is_int8 else q,
            k_scale if is_int8 else q,
            page_table,
            visible_blocks,
            logits,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_scale.stride(0) if is_int8 else 0,
            page_table.stride(0),
            logits.stride(0),
            columns,
            rows,
            k_cache.shape[0],
            decode_query_len,
            block_topk,
            float(head_dim**0.5),
            PAGE_SIZE=k_cache.shape[1],
            TILES_PER_PAGE=tiles_per_page,
            NUM_HEADS=q.shape[1],
            HEAD_DIM=head_dim,
            PAD_HEADS=pad_heads,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            WITH_SCALE=is_int8,
            UNROLL=unroll,
            INTERIOR_UNMASKED=interior_unmasked,
            num_warps=_SCORE_NUM_WARPS,
            num_stages=_SCORE_NUM_STAGES,
            **DISABLE_AUTO_BLOCKIFY,
        )
        _select_topk(
            logits,
            visible_blocks,
            block_indices,
            rows,
            columns,
            block_topk,
            decode_query_len,
            geometry=sort_geom,
        )


__all__ = ["qsa_select_paged_decode"]
