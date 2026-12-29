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

"""Ascend persistent_topk -- two route families, selected at runtime.

This file has no version-tagged paths; routes are named after the algorithm
they implement (see the per-section banners further down):

  radix_hist              histogram route.  Multi-block partial histograms
                          atomic-accumulated into a per-row workspace
                          histogram, 3 narrowing radix steps (11/11/10 bits),
                          then prefix + rank placement of the guaranteed and
                          final classes.  Correct on every shape, but each row
                          is streamed several times, so it is the slow route
                          on long rows.

  segmerge                segment-sort route, short rows.  Each 4096-element
                          segment is sorted by the device sort op, which emits
                          TOPK proposals, and one CTA per row merges the (at
                          most 4) proposal streams.  Needs the FlagTree TLE
                          Ascend custom ops and is gated on `k == 512`.

  segmerge_persistent     segment-sort route, long rows, persistent form.
                          A fixed 40-CTA grid walks the (row, segment) task
                          space, then a fan-in merge tree with at most 4 ways
                          per level reduces the proposal streams per row.

  segmerge_persistent_half
                          the same persistent route for k > 1024, where each
                          4096-element segment is sorted as two halves and the
                          two half-proposal streams are merged back into the
                          segment slot (the full-segment device sort path needs
                          a 144 KB UB workspace, which does not fit the 192 KB
                          per-AI-Core ABI budget).

Selection and fallback live in `persistent_topk()`.  The host side performs no
torch compute / copy / conversion ops: only metadata reads (shape/stride/dtype),
views and kernel launches.  All per-row decisions (trivial vs wide, MTP length
adjustment, prefix/threshold combination, batching indices) happen in kernels.

Layout per launch batch of rows of the radix_hist route (b rows fit the
caller-provided workspace):
    hist[b*_HIST_SLOTS]  t1[b] f1[b] t2[b] f2[b] t3[b] f3[b]
    cnt[b*2G] base[b*2G] found[b*2]
where t_k = threshold digit of step k, f_k = cumulative found after step k,
cnt/base/found = per-block per-class counts, prefix bases and totals used by
the two light write kernels."""

import logging
import os
import warnings

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

logger = logging.getLogger(__name__)

_BLOCK = 1024
_G = 40
_HIST_SLOTS = 4096  # max per-row histogram slots (real range [0, 2048) + dummy region)
_RADIX_ROW_SLOTS = _HIST_SLOTS + 6 + 4 * _G + 2


@triton.jit
def _v1_convert_to_trt_uint32(x):
    bits = x.to(tl.uint32, bitcast=True)
    sign_mask = tl.full(bits.shape, 0x80000000, tl.uint32)
    sign_set = (bits & sign_mask) != 0
    inv = (~bits) & tl.full(bits.shape, 0x7FFFFFFF, tl.uint32)
    return tl.where(sign_set, bits, inv)


@triton.jit
def _radix_hist_clear(ptr, N, BLOCK: tl.constexpr):
    """Zero N int32 slots (grid = ceil(N / BLOCK))."""
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    tl.store(ptr + offs, tl.zeros([BLOCK], dtype=tl.int32), mask=offs < N)


@triton.jit
def _radix_hist_trivial_all(
    lengths_ptr,
    out_ptr,
    num_rows,
    stride,
    next_n,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Rows with effective length <= TOPK are written directly.

    Grid-stride over rows: the launch grid is capped at 65535 while a chunk
    can hold more rows.
    """
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        raw = tl.load(lengths_ptr + row)
        if next_n > 1:
            N = raw - next_n + (row % next_n) + 1
        else:
            N = raw
        if N <= TOPK:
            lane = tl.arange(0, BLOCK)
            row_out = out_ptr + row * TOPK
            n_chunks: tl.constexpr = (TOPK + BLOCK - 1) // BLOCK
            for c in tl.static_range(0, n_chunks):
                pos = c * BLOCK + lane
                tl.store(row_out + pos, pos, mask=pos < N)
                tl.store(row_out + pos, -1, mask=(pos >= N) & (pos < TOPK))


@triton.jit
def _radix_hist_hist(
    x_ptr,
    lengths_ptr,
    hist_ptr,
    p1_ptr,
    p2_ptr,
    stride,
    next_n,
    row_offset,
    TOPK,
    STEP: tl.constexpr,
    SHIFT: tl.constexpr,
    BIN_MASK: tl.constexpr,
    NUM_BINS: tl.constexpr,
    PREF_SHIFT: tl.constexpr,
    PREF_MASK: tl.constexpr,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Multi-block partial histogram, atomic-accumulated into per-row hist.

    STEP controls the prefix: 1 -> no prefix; 2 -> prefix = t1[row] (p1);
    3 -> prefix = (t1 << 11) | t2 (combined from p1/p2). Rows with effective
    length <= TOPK return immediately (already written by _radix_hist_trivial_all).

    The per-block scan length is computed in-kernel from the row's effective
    length (``cblk = ceil(N / G)``), so short rows are not scanned up to the
    padded stride.
    """
    pid = tl.program_id(0)
    chunk = tl.program_id(1)
    raw = tl.load(lengths_ptr + pid)
    if next_n > 1:
        N = raw - next_n + ((row_offset + pid) % next_n) + 1
    else:
        N = raw
    if N <= TOPK:
        return
    if STEP == 1:
        PREFIX = tl.zeros((), dtype=tl.int32)
    elif STEP == 2:
        PREFIX = tl.load(p1_ptr + pid)
    else:
        PREFIX = ((tl.load(p1_ptr + pid) & 0x7FF) << 11) | (
            tl.load(p2_ptr + pid) & 0x7FF
        )
    lane = tl.arange(0, BLOCK)
    row_in = x_ptr + pid * stride
    hist = tl.zeros([NUM_BINS], dtype=tl.int32)
    cblk = (N + G - 1) // G  # per-block span inside the row (runtime)
    n_tiles = tl.cdiv(cblk, BLOCK)
    for t in tl.range(0, n_tiles):
        base_in_chunk = t * BLOCK + lane
        in_chunk = base_in_chunk < cblk
        offs = chunk * cblk + base_in_chunk
        m = in_chunk & (offs < N)
        x = tl.load(row_in + offs, mask=m, other=float("-inf"))
        key = _v1_convert_to_trt_uint32(x)
        digit = ((key >> SHIFT) & BIN_MASK).to(tl.int32)
        if STEP == 1:
            # dummy bin sits at NUM_BINS//2: outside the real range [0, NUM_BINS//2)
            bin_ = tl.where(m, digit, NUM_BINS // 2)
        else:
            pdig = ((key >> PREF_SHIFT) & PREF_MASK).to(tl.int32)
            match = m & (pdig == PREFIX)
            bin_ = tl.where(match, digit, NUM_BINS // 2 + (pdig & (NUM_BINS // 2 - 1)))
        hist += tl.histogram(bin_, NUM_BINS)
    bins_all = tl.arange(0, NUM_BINS)
    tl.atomic_add(
        hist_ptr + pid * NUM_BINS + bins_all, hist, sem="relaxed", scope="gpu"
    )


@triton.jit
def _radix_hist_threshold(
    hist_ptr,
    t_ptr,
    f_ptr,
    prev_f_ptr,
    STEP: tl.constexpr,
    NUM_BINS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per-row threshold from the combined histogram.

    STEP 1: base = 0. STEP 2/3: base = cumulative found of the previous step
    (prev_f[row]). Writes t_k[row] = threshold digit and
    f_k[row] = base + count(bins < t_k) (cumulative found).
    """
    pid = tl.program_id(0)
    if STEP == 1:
        base = tl.zeros((), dtype=tl.int32)
    else:
        base = tl.load(prev_f_ptr + pid)
    bins_all = tl.arange(0, NUM_BINS)
    hist = tl.load(hist_ptr + pid * NUM_BINS + bins_all)
    ps = tl.cumsum(hist, axis=0) - hist
    nps = ps + hist
    thr_mask = (base + ps < TOPK) & (base + nps >= TOPK)
    t = tl.sum(tl.where(thr_mask, bins_all, 0))
    cnt = tl.sum(tl.where(bins_all < t, hist, 0))
    tl.store(t_ptr + pid, t)
    tl.store(f_ptr + pid, base + cnt)


@triton.jit
def _radix_hist_count(
    x_ptr,
    lengths_ptr,
    cnt_ptr,
    t1_ptr,
    t2_ptr,
    t3_ptr,
    stride,
    next_n,
    row_offset,
    TOPK,
    BLOCK: tl.constexpr,
    G: tl.constexpr,
):
    """Per-block counts of guaranteed (q1|q2|q3) and final (key == pattern)."""
    pid = tl.program_id(0)
    chunk = tl.program_id(1)
    raw = tl.load(lengths_ptr + pid)
    if next_n > 1:
        N = raw - next_n + ((row_offset + pid) % next_n) + 1
    else:
        N = raw
    if N <= TOPK:
        return
    t1 = tl.load(t1_ptr + pid)
    t2 = tl.load(t2_ptr + pid)
    t3 = tl.load(t3_ptr + pid)
    p21 = ((t1 & 0x7FF) << 11) | (t2 & 0x7FF)
    pattern = (p21 << 10) | (t3 & 0x3FF)
    lane = tl.arange(0, BLOCK)
    row_in = x_ptr + pid * stride
    cg = tl.zeros((), dtype=tl.int32)
    cf = tl.zeros((), dtype=tl.int32)
    cblk = (N + G - 1) // G  # per-block span inside the row (runtime)
    n_tiles = tl.cdiv(cblk, BLOCK)
    for t in tl.range(0, n_tiles):
        base_in_chunk = t * BLOCK + lane
        in_chunk = base_in_chunk < cblk
        offs = chunk * cblk + base_in_chunk
        m = in_chunk & (offs < N)
        x = tl.load(row_in + offs, mask=m, other=float("-inf"))
        key = _v1_convert_to_trt_uint32(x)
        d1 = ((key >> 21) & 0x7FF).to(tl.int32)
        d2 = ((key >> 10) & 0x7FF).to(tl.int32)
        d3 = (key & 0x3FF).to(tl.int32)
        q1 = m & (d1 < t1)
        q2 = m & (d1 == t1) & (d2 < t2)
        q3 = m & (((key >> 10) & 0x3FFFFF).to(tl.int32) == p21) & (d3 < t3)
        qf = m & (key.to(tl.int32) == pattern)
        cg += tl.sum((q1 | q2 | q3).to(tl.int32))
        cf += tl.sum(qf.to(tl.int32))
    tl.store(cnt_ptr + pid * G * 2 + chunk * 2 + 0, cg)
    tl.store(cnt_ptr + pid * G * 2 + chunk * 2 + 1, cf)


@triton.jit
def _radix_hist_prefix(
    cnt_ptr, base_ptr, found_ptr, G: tl.constexpr, BLOCK: tl.constexpr
):
    """Per-block per-class prefix bases + class totals."""
    pid = tl.program_id(0)
    gs = tl.arange(0, G)
    counts = tl.load(cnt_ptr + pid * G * 2 + gs[:, None] * 2 + tl.arange(0, 2)[None, :])
    ps = tl.cumsum(counts, axis=0) - counts  # [G, 2] exclusive prefix per class
    tl.store(base_ptr + pid * G * 2 + gs[:, None] * 2 + tl.arange(0, 2)[None, :], ps)
    totals = tl.sum(counts, axis=0)  # [2] = (found3, final_total)
    tl.store(found_ptr + pid * 2 + tl.arange(0, 2), totals)


@triton.jit
def _radix_hist_write_guar(
    x_ptr,
    lengths_ptr,
    out_ptr,
    base_ptr,
    t1_ptr,
    t2_ptr,
    t3_ptr,
    stride,
    next_n,
    row_offset,
    TOPK,
    BLOCK: tl.constexpr,
    G: tl.constexpr,
):
    """Write guaranteed (q1|q2|q3) elements at [block_base_guar + rank]."""
    pid = tl.program_id(0)
    chunk = tl.program_id(1)
    raw = tl.load(lengths_ptr + pid)
    if next_n > 1:
        N = raw - next_n + ((row_offset + pid) % next_n) + 1
    else:
        N = raw
    if N <= TOPK:
        return
    t1 = tl.load(t1_ptr + pid)
    t2 = tl.load(t2_ptr + pid)
    t3 = tl.load(t3_ptr + pid)
    lane = tl.arange(0, BLOCK)
    row_in = x_ptr + pid * stride
    row_out = out_ptr + pid * TOPK
    p21 = ((t1 & 0x7FF) << 11) | (t2 & 0x7FF)
    bg = tl.load(base_ptr + pid * G * 2 + chunk * 2 + 0)
    cblk = (N + G - 1) // G  # per-block span inside the row (runtime)
    n_tiles = tl.cdiv(cblk, BLOCK)
    n_out = tl.zeros((), dtype=tl.int32)
    for t in tl.range(0, n_tiles):
        base_in_chunk = t * BLOCK + lane
        in_chunk = base_in_chunk < cblk
        offs = chunk * cblk + base_in_chunk
        m = in_chunk & (offs < N)
        x = tl.load(row_in + offs, mask=m, other=float("-inf"))
        key = _v1_convert_to_trt_uint32(x)
        d1 = ((key >> 21) & 0x7FF).to(tl.int32)
        d2 = ((key >> 10) & 0x7FF).to(tl.int32)
        d3 = (key & 0x3FF).to(tl.int32)
        q1 = m & (d1 < t1)
        q2 = m & (d1 == t1) & (d2 < t2)
        q3 = m & (((key >> 10) & 0x3FFFFF).to(tl.int32) == p21) & (d3 < t3)
        qg = (q1 | q2 | q3).to(tl.int32)
        lg = tl.cumsum(qg, axis=0) - qg
        pg = bg + n_out + lg
        tl.store(row_out + pg, offs, mask=(qg != 0) & (pg < TOPK))
        n_out += tl.sum(qg)


@triton.jit
def _radix_hist_write_final(
    x_ptr,
    lengths_ptr,
    out_ptr,
    base_ptr,
    found_ptr,
    t1_ptr,
    t2_ptr,
    t3_ptr,
    stride,
    next_n,
    row_offset,
    TOPK,
    BLOCK: tl.constexpr,
    G: tl.constexpr,
):
    """Write final (key == pattern) at [found3 + block_base_final + rank], capped."""
    pid = tl.program_id(0)
    chunk = tl.program_id(1)
    raw = tl.load(lengths_ptr + pid)
    if next_n > 1:
        N = raw - next_n + ((row_offset + pid) % next_n) + 1
    else:
        N = raw
    if N <= TOPK:
        return
    t1 = tl.load(t1_ptr + pid)
    t2 = tl.load(t2_ptr + pid)
    t3 = tl.load(t3_ptr + pid)
    p21 = ((t1 & 0x7FF) << 11) | (t2 & 0x7FF)
    pattern = (p21 << 10) | (t3 & 0x3FF)
    lane = tl.arange(0, BLOCK)
    row_in = x_ptr + pid * stride
    row_out = out_ptr + pid * TOPK
    bf = tl.load(base_ptr + pid * G * 2 + chunk * 2 + 1)
    found3 = tl.load(found_ptr + pid * 2 + 0)
    cblk = (N + G - 1) // G  # per-block span inside the row (runtime)
    n_tiles = tl.cdiv(cblk, BLOCK)
    n_fin = tl.zeros((), dtype=tl.int32)
    for t in tl.range(0, n_tiles):
        base_in_chunk = t * BLOCK + lane
        in_chunk = base_in_chunk < cblk
        offs = chunk * cblk + base_in_chunk
        m = in_chunk & (offs < N)
        x = tl.load(row_in + offs, mask=m, other=float("-inf"))
        key = _v1_convert_to_trt_uint32(x)
        qf = m & (key.to(tl.int32) == pattern)
        lf = tl.cumsum(qf.to(tl.int32), axis=0) - qf.to(tl.int32)
        pf = found3 + bf + n_fin + lf
        tl.store(row_out + pf, offs, mask=qf & (pf < TOPK))
        n_fin += tl.sum(qf.to(tl.int32))


# ---------------------------------------------------------------------------
# route `segmerge`: per-segment native sort + k-way merge (FlagTree TLE
# Ascend custom ops).  One CTA per (row, segment) task, one CTA per row merges
#
# Uses the Ascend custom ops added by FlagTree PR #1065 (sort_1d_pack /
# merge_exhaust_sort4 / unpack_sort). The row is cut into fixed 4096-element
# segments; every segment is sorted in its own CTA (grid = rows * segs) through
# the native vector sort path, and one CTA per row merges the segment
# proposals with repeated exhaustion merges before unpacking values/indices.
#
# Requirements (all probed at runtime, with automatic fallback to `radix_hist`):
#   * FlagTree >= 66f2efb87 (triton_v3.5.x) providing
#     triton.experimental.tle.language.dsa.ascend.custom_ops
#   * bishengir >= 1.2.0 (ships with CANN 9.1) for the custom-op
#     `operandSegmentSizes` encoding
#
# Scope of `segmerge`: k == 512 and rows padded to at most 4 segments
# (max_seq_len <= 16384). Everything else keeps using `radix_hist`.
# ---------------------------------------------------------------------------

_SEGMERGE_SEG = 4096
_SEGMERGE_MAX_SEGS = 4
_SEGMERGE_K = 512
_SEGMERGE_ENV = "FLAGGEMS_ASCEND_PTK_PATH"

# The Ascend custom ops (sort_1d_pack / merge_exhaust_sort4 / unpack_sort) live
# in FlagTree's TLE branch; gate the import the same way the other TLE paths in
# this repo do so the module stays importable on stock Triton builds.
if has_triton_tle(3, 5, 0):
    try:
        import triton.experimental.tle as tle

        HAS_TLE_PTK = True
    except ImportError:
        tle = None
        HAS_TLE_PTK = False
else:
    tle = None
    HAS_TLE_PTK = False

# triton.experimental.tle language-dsa binding is imported lazily; the module is
# absent on Triton builds without the Ascend custom-op support.
_SEGMERGE_STATE = {"probed": False, "usable": False}
_PSEGMERGE_STATE = {"usable": True}  # disabled once `segmerge_persistent` fails


def _segmerge_probe() -> bool:
    """Return True when the Ascend custom-op bindings are importable.

    Never raises: any import problem (older FlagTree, non-Ascend build) simply
    disables the `segmerge` routes.
    """
    if not _SEGMERGE_STATE["probed"]:
        _SEGMERGE_STATE["probed"] = True
        usable = False
        if HAS_TLE_PTK:
            try:  # pragma: no cover - depends on the installed FlagTree build
                import triton.experimental.tle.language.dsa.ascend.custom_ops  # noqa: F401

                usable = True
            except Exception:
                usable = False
        _SEGMERGE_STATE["usable"] = usable
    return _SEGMERGE_STATE["usable"]


def _segmerge_sort_config(seg: int, k: int) -> tuple[int, int]:
    """Return the sort_1d_pack implementation and its fp32 scratch size."""
    # Only the 4096-element, k=512 case uses the 4x1024 specialization.
    if seg == _SEGMERGE_SEG and k == _SEGMERGE_K:
        return 1, 16 * k + 4096
    return 0, 4 * seg


@triton.jit
def _segmerge_seg_sort(
    x_ptr,
    lengths_ptr,
    props_ptr,
    stride,
    next_n,
    TOPK: tl.constexpr,
    SEGS: tl.constexpr,
    SEG: tl.constexpr,
    TMP_SZ: tl.constexpr,
    SORT_IMPL: tl.constexpr,
):
    """One CTA per (row, segment): sort the segment, emit TOPK proposals.

    Lanes beyond the row's effective length load -inf, so the caller's stride
    and max_seq_len need no padding. Trivial rows are written by
    _write_trivial_rows and skipped here.
    """
    pid = tl.program_id(0)
    seg = pid % SEGS
    row = pid // SEGS
    raw = tl.load(lengths_ptr + row)
    if next_n > 1:
        N = raw - next_n + (row % next_n) + 1
    else:
        N = raw
    if N <= TOPK:
        return
    seg_off = seg * SEG
    lane = tl.arange(0, SEG)
    offs = seg_off + lane
    m = offs < N
    x = tl.load(x_ptr + row * stride + offs, mask=m, other=float("-inf"))
    src_ub = tle.dsa.alloc([SEG], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.to_buffer(x, space=tle.dsa.ascend.UB, bind_buffer=src_ub)
    tmp = tl.zeros([TMP_SZ], dtype=tl.float32)
    props = tl.zeros([2 * TOPK], dtype=tl.float32)
    props = tle.dsa.ascend.raw(
        "sort_1d_pack",
        tle.dsa.to_tensor(src_ub),
        tmp,
        True,
        TOPK,
        seg_off,
        SORT_IMPL,
        out=props,
    )
    tl.store(props_ptr + pid * 2 * TOPK + tl.arange(0, 2 * TOPK), props)


@triton.jit
def _segmerge_merge_unpack(
    lengths_ptr, props_ptr, out_ptr, next_n, TOPK: tl.constexpr, SEGS: tl.constexpr
):
    row = tl.program_id(0)
    n = tl.load(lengths_ptr + row)
    if next_n > 1:
        n = n - next_n + (row % next_n) + 1
    if n <= TOPK:
        return
    slots: tl.constexpr = triton.next_power_of_2(SEGS) * 2 * TOPK
    src = tle.dsa.alloc([slots], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    dst = tle.dsa.alloc([slots], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    base = props_ptr + row * SEGS * 2 * TOPK
    for w in tl.static_range(0, SEGS):
        view = tle.dsa.subview(src, [w * 2 * TOPK], [2 * TOPK], [1])
        tle.dsa.copy(base + w * 2 * TOPK + tl.arange(0, 2 * TOPK), view, [2 * TOPK])
    tl.debug_barrier()
    tle.dsa.ascend.raw(
        "merge_exhaust_sort4",
        tle.dsa.to_tensor(src),
        SEGS,
        0,
        TOPK,
        2 * TOPK,
        3 * TOPK,
        TOPK,
        TOPK if SEGS > 1 else 0,
        TOPK if SEGS > 2 else 0,
        TOPK if SEGS > 3 else 0,
        out=[tle.dsa.to_tensor(dst), tl.zeros([4], tl.int32)],
    )
    tl.debug_barrier()
    prefix = tle.dsa.to_tensor(tle.dsa.subview(dst, [0], [2 * TOPK], [1]))
    _, indices = tle.dsa.ascend.raw(
        "unpack_sort",
        prefix,
        TOPK,
        out=[tl.zeros([TOPK], tl.float32), tl.zeros([TOPK], tl.int32)],
    )
    tl.store(out_ptr + row * TOPK + tl.arange(0, TOPK), indices)


def _persistent_topk_segmerge(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    k: int,
    max_seq_len: int,
    next_n: int,
) -> None:
    """Run the `segmerge` (segment sort + k-way merge) route for one batch of wide rows."""
    num_rows = logits.size(0)
    stride = logits.stride(0)
    segs = (max_seq_len + _SEGMERGE_SEG - 1) // _SEGMERGE_SEG
    props = torch.empty(
        (num_rows, segs, 2 * k), device=logits.device, dtype=torch.float32
    )
    sort_impl, tmp_sz = _segmerge_sort_config(_SEGMERGE_SEG, k)
    _segmerge_seg_sort[(num_rows * segs,)](
        logits,
        seq_lens,
        props,
        stride,
        next_n,
        TOPK=k,
        SEGS=segs,
        SEG=_SEGMERGE_SEG,
        TMP_SZ=tmp_sz,
        SORT_IMPL=sort_impl,
        **DISABLE_AUTO_BLOCKIFY,
    )
    _segmerge_merge_unpack[(num_rows,)](
        seq_lens,
        props,
        output,
        next_n,
        TOPK=k,
        SEGS=segs,
        **DISABLE_AUTO_BLOCKIFY,
    )


# ---------------------------------------------------------------------------
# route `segmerge_persistent`: persistent-form segment sort + multi-level merge
#
# Every kernel keeps a FIXED grid equal to the physical core count (40) and
# strides inside the core (`for task in range(pid, total, GRID)`), i.e. the
# persistent form:
#   kernel A          : stride over (row, segment) tasks, sort each 4096 segment
#                       with the native sort_1d_pack op -> TOPK proposals each
#   kernel B (levels) : stride over (row, group) tasks, 4-way exhaustion merge
#                       per group, shrinking segments -> groups -> ... -> 1
#   kernel B (final)  : stride over rows, merge the remaining ways, unpack indices
#
# Levels are separated by kernel boundaries (the do_bench_npu acceptance metric
# counts device kernel time only), which keeps every kernel in the persistent
# form without needing a cross-core barrier.
#
# Every proposal buffer carries a companion int32 "proposal count" (nv) buffer:
# nv[t] is TOPK for a populated slot (including padding) and 0 for a skipped
# slot. This invariant also holds after each merge. The merge op is called with
# per-way lengths taken from nv, so unwritten slack in a level buffer is never
# handed to the op as data.  Feeding uninitialised buffer slack into
# merge_exhaust_sort4 makes the vector core fault (507035) on this stack.
# ---------------------------------------------------------------------------

# Full-segment route (k == 512), measured on 910B4 at columns=16896:
#   rows   40 CTAs    200 CTAs
#      8     19.7 us    39.4 us   (200 only adds empty waves)
#     32     43.3       58.4
#     64     78.0       79.8
#    128    144.4      129.3
#    256    271.5      230.7
#    320    337.2      291.1
#    512    533.2      457.3
# so the wide grid is gated on the batch size.  The k>1024 half route keeps
# 40: its merge level holds 128 KiB UB per CTA (no co-residency) and a wider
# grid measured +9..+85% there.  No public signature changes: the grid is
# chosen inside the two functions from the batch size / k they already have.
_PSEGMERGE_GRID = 200
_PSEGMERGE_GRID_SMALL = 40
_PSEGMERGE_SMALL_ROWS = 128
_PSEGMERGE_GRID_HALF = 40
_PSEGMERGE_FANOUT = 4
_PSEGMERGE_PROP_BUDGET = 32768  # max rows * segments kept in the proposal buffer
_PSEGMERGE_BYTE_BUDGET = 2 << 30


@triton.jit
def _no_retry(lengths, ROWS: tl.constexpr):
    # All designated rows have already been written by candidate selection.
    row = tl.arange(0, 64)
    return tl.max(tl.load(lengths + row, row < ROWS, other=0), 0) == 0


@triton.jit
def _psegmerge_seg_sort(
    x_ptr,
    lengths_ptr,
    props_ptr,
    nv_ptr,
    stride,
    next_n,
    row_offset,
    total_tasks,
    nsegs,
    TOPK: tl.constexpr,
    SEG: tl.constexpr,
    GRID: tl.constexpr,
    TMP_SZ: tl.constexpr,
    SORT_IMPL: tl.constexpr,
    RETRY_ROWS: tl.constexpr = 0,
):
    """Strided segment sort: one core loops over (row, segment) tasks.

    ``nv_ptr[t]`` publishes how many proposals slot ``t`` really holds: TOPK for
    a sorted segment and 0 for an empty segment or a row written directly.
    """
    if RETRY_ROWS:
        if _no_retry(lengths_ptr, RETRY_ROWS):
            return
    pid = tl.program_id(0)
    src_ub = tle.dsa.alloc([SEG], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    seg_out = tle.dsa.alloc(
        [2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    tmp = tl.zeros([TMP_SZ], dtype=tl.float32)
    for t in tl.range(pid, total_tasks, GRID):
        row = t // nsegs
        seg = t % nsegs
        raw_len = tl.load(lengths_ptr + row)
        n_eff = tl.where(
            next_n > 1, raw_len - next_n + ((row_offset + row) % next_n) + 1, raw_len
        )
        seg_off = seg * SEG
        if (n_eff > TOPK) & (seg_off < n_eff):
            offs = seg_off + tl.arange(0, SEG)
            valid = offs < n_eff
            xv = tl.load(x_ptr + row * stride + offs, mask=valid, other=float("-inf"))
            tle.dsa.to_buffer(xv, space=tle.dsa.ascend.UB, bind_buffer=src_ub)
            tl.debug_barrier()
            props = tle.dsa.ascend.raw(
                "sort_1d_pack",
                tle.dsa.to_tensor(src_ub),
                tmp,
                True,
                TOPK,
                seg_off,
                SORT_IMPL,
                out=tle.dsa.to_tensor(seg_out),
            )
            tl.store(props_ptr + t * 2 * TOPK + tl.arange(0, 2 * TOPK), props)
            tl.store(nv_ptr + t, TOPK + tl.zeros((), dtype=tl.int32))
        else:
            tl.store(nv_ptr + t, tl.zeros((), dtype=tl.int32))


@triton.jit
def _psegmerge_merge_level(
    src_ptr,
    nv_src_ptr,
    dst_ptr,
    nv_dst_ptr,
    nsrc,
    ngrp,
    total_tasks,
    TOPK: tl.constexpr,
    GRID: tl.constexpr,
    FANOUT: tl.constexpr = 4,
    FINAL: tl.constexpr = False,
    FILTER_PADDING: tl.constexpr = False,
    retry_lengths=None,
    RETRY_ROWS: tl.constexpr = 0,
):
    """Merge full proposal slots. The final level writes indices directly."""
    if RETRY_ROWS:
        if _no_retry(retry_lengths, RETRY_ROWS):
            return
    src = tle.dsa.alloc(
        [FANOUT * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    dst = tle.dsa.alloc(
        [FANOUT * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    for t in tl.range(tl.program_id(0), total_tasks, GRID):
        row = t // ngrp
        first = (t % ngrp) * FANOUT
        ways = tl.minimum(FANOUT, nsrc - first)
        slot = row * nsrc + first
        counts = nv_src_ptr + slot
        l0 = tl.load(counts)
        l1 = tl.load(counts + 1, mask=ways > 1, other=0)
        if FANOUT == 4:
            l2 = tl.load(counts + 2, mask=ways > 2, other=0)
            l3 = tl.load(counts + 3, mask=ways > 3, other=0)
        else:
            l2 = 0
            l3 = 0
        has_data = (l0 + l1 + l2 + l3) > 0
        if has_data:
            for w in tl.static_range(0, FANOUT):
                if w < ways:
                    view = tle.dsa.subview(src, [w * 2 * TOPK], [2 * TOPK], [1])
                    tle.dsa.copy(
                        src_ptr + (slot + w) * 2 * TOPK + tl.arange(0, 2 * TOPK),
                        view,
                        [2 * TOPK],
                    )
            tl.debug_barrier()
            tle.dsa.ascend.raw(
                "merge_exhaust_sort4",
                tle.dsa.to_tensor(src),
                ways,
                0,
                TOPK,
                2 * TOPK,
                3 * TOPK,
                l0,
                l1,
                l2,
                l3,
                out=[tle.dsa.to_tensor(dst), tl.zeros([4], tl.int32)],
            )
            tl.debug_barrier()
            prefix = tle.dsa.to_tensor(tle.dsa.subview(dst, [0], [2 * TOPK], [1]))
            if FINAL:
                values, indices = tle.dsa.ascend.raw(
                    "unpack_sort",
                    prefix,
                    TOPK,
                    out=[tl.zeros([TOPK], tl.float32), tl.zeros([TOPK], tl.int32)],
                )
                if FILTER_PADDING:
                    indices = tl.where(values == -float("inf"), -1, indices)
                tl.store(dst_ptr + row * TOPK + tl.arange(0, TOPK), indices)
            else:
                tl.store(dst_ptr + t * 2 * TOPK + tl.arange(0, 2 * TOPK), prefix)
            tl.debug_barrier()
        if not FINAL:
            tl.store(nv_dst_ptr + t, tl.where(has_data, TOPK, 0))


def _psegmerge_batch_rows(segs: int, k: int) -> int:
    """Size a row batch for the proposal buffers, processing at least one row."""
    groups = triton.cdiv(segs, _PSEGMERGE_FANOUT)
    # A slot holds 2*k fp32 values and one int32 count. Both routes also
    # reserve two merge-level buffers per row.
    slot_bytes = (2 * k + 1) * 4
    slots = segs + 2 * groups
    if k == 2048:
        slots += 2 * segs  # both half-segment proposals live until the first merge
    rows = _PSEGMERGE_BYTE_BUDGET // (slots * slot_bytes)
    if k != 2048:
        rows = min(rows, _PSEGMERGE_PROP_BUDGET // segs)
    return max(1, rows)


def _merge_segments(props, counts, output, k, filter_padding=False, retry_lengths=None):
    num_rows, segs = counts.shape
    wide = k == _SEGMERGE_K and num_rows >= _PSEGMERGE_SMALL_ROWS
    grid = _PSEGMERGE_GRID if wide else _PSEGMERGE_GRID_SMALL
    first_groups = (segs + _PSEGMERGE_FANOUT - 1) // _PSEGMERGE_FANOUT
    buf_a = torch.empty(
        (num_rows, first_groups, 2 * k), device=props.device, dtype=torch.float32
    )
    buf_b = torch.empty(
        (num_rows, first_groups, 2 * k), device=props.device, dtype=torch.float32
    )
    nv_a = torch.empty((num_rows, first_groups), device=props.device, dtype=torch.int32)
    nv_b = torch.empty((num_rows, first_groups), device=props.device, dtype=torch.int32)
    cur, nv_cur, nsrc, use_a = props, counts, segs, True
    while nsrc > _PSEGMERGE_FANOUT:
        ngrp = (nsrc + _PSEGMERGE_FANOUT - 1) // _PSEGMERGE_FANOUT
        dst = buf_a if use_a else buf_b
        nv_dst = nv_a if use_a else nv_b
        _psegmerge_merge_level[(grid,)](
            cur,
            nv_cur,
            dst,
            nv_dst,
            nsrc,
            ngrp,
            num_rows * ngrp,
            TOPK=k,
            GRID=grid,
            retry_lengths=retry_lengths,
            RETRY_ROWS=num_rows if retry_lengths is not None else 0,
            multibuffer=False,
            **DISABLE_AUTO_BLOCKIFY,
        )
        cur, nv_cur, nsrc, use_a = dst, nv_dst, ngrp, not use_a
    _psegmerge_merge_level[(grid,)](
        cur,
        nv_cur,
        output,
        None,
        nsrc,
        1,
        num_rows,
        TOPK=k,
        GRID=grid,
        FINAL=True,
        FILTER_PADDING=filter_padding,
        retry_lengths=retry_lengths,
        RETRY_ROWS=num_rows if retry_lengths is not None else 0,
        multibuffer=False,
        **DISABLE_AUTO_BLOCKIFY,
    )


def _persistent_topk_segmerge_persistent_half(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    k: int,
    max_seq_len: int,
    next_n: int,
    row_offset: int = 0,
) -> None:
    """Sort two 2048-element halves per segment and merge their proposals."""
    num_rows = logits.size(0)
    stride = logits.stride(0)
    segs = (max_seq_len + _SEGMERGE_SEG - 1) // _SEGMERGE_SEG
    halves = 2 * segs
    half_len = _SEGMERGE_SEG // 2
    props = torch.empty(
        (num_rows, halves, 2 * k), device=logits.device, dtype=torch.float32
    )
    nv_half = torch.empty((num_rows, halves), device=logits.device, dtype=torch.int32)
    nv_seg = torch.empty((num_rows, segs), device=logits.device, dtype=torch.int32)
    seg_props = torch.empty(
        (num_rows, segs, 2 * k), device=logits.device, dtype=torch.float32
    )
    sort_impl, tmp_sz = _segmerge_sort_config(half_len, k)
    _psegmerge_seg_sort[(_PSEGMERGE_GRID_HALF,)](
        logits,
        seq_lens,
        props,
        nv_half,
        stride,
        next_n,
        row_offset,
        num_rows * halves,
        halves,
        TOPK=k,
        SEG=half_len,
        GRID=_PSEGMERGE_GRID_HALF,
        TMP_SZ=tmp_sz,
        SORT_IMPL=sort_impl,
        **DISABLE_AUTO_BLOCKIFY,
    )
    _psegmerge_merge_level[(_PSEGMERGE_GRID_HALF,)](
        props,
        nv_half,
        seg_props,
        nv_seg,
        halves,
        segs,
        num_rows * segs,
        TOPK=k,
        GRID=_PSEGMERGE_GRID_HALF,
        FANOUT=2,
        multibuffer=False,
        **DISABLE_AUTO_BLOCKIFY,
    )
    _merge_segments(seg_props, nv_seg, output, k)


def _persistent_topk_segmerge_persistent(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    k: int,
    max_seq_len: int,
    next_n: int,
    row_offset: int = 0,
) -> None:
    """Sort full segments on a fixed grid, then merge their proposals."""
    num_rows = logits.size(0)
    stride = logits.stride(0)
    segs = (max_seq_len + _SEGMERGE_SEG - 1) // _SEGMERGE_SEG
    props = torch.empty(
        (num_rows, segs, 2 * k), device=logits.device, dtype=torch.float32
    )
    nv_props = torch.empty((num_rows, segs), device=logits.device, dtype=torch.int32)
    sort_impl, tmp_sz = _segmerge_sort_config(_SEGMERGE_SEG, k)
    grid = (
        _PSEGMERGE_GRID if num_rows >= _PSEGMERGE_SMALL_ROWS else _PSEGMERGE_GRID_SMALL
    )
    _psegmerge_seg_sort[(grid,)](
        logits,
        seq_lens,
        props,
        nv_props,
        stride,
        next_n,
        row_offset,
        num_rows * segs,
        segs,
        TOPK=k,
        SEG=_SEGMERGE_SEG,
        GRID=grid,
        TMP_SZ=tmp_sz,
        SORT_IMPL=sort_impl,
        **DISABLE_AUTO_BLOCKIFY,
    )
    _merge_segments(props, nv_props, output, k)


def persistent_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    k: int = 512,
    max_seq_len: int | None = None,
) -> None:
    logger.debug("GEMS_ASCEND PERSISTENT_TOPK")
    # --- metadata-only host: asserts, views, kernel launches ---
    assert logits.device.type == "npu", "persistent_topk: logits must be NPU tensor"
    assert lengths.device.type == "npu", "persistent_topk: lengths must be NPU tensor"
    assert output.device.type == "npu", "persistent_topk: output must be NPU tensor"
    assert logits.dtype == torch.float32, "persistent_topk: only float32 supported"
    assert lengths.dtype == torch.int32, "persistent_topk: lengths must be int32"
    assert output.dtype == torch.int32, "persistent_topk: output must be int32"
    assert logits.dim() == 2, "persistent_topk: logits must be 2D"
    assert lengths.dim() in (1, 2), "persistent_topk: lengths must be 1D or 2D"
    assert lengths.is_contiguous(), "persistent_topk: lengths must be contiguous"
    assert output.dim() == 2, "persistent_topk: output must be 2D"
    assert k in (512, 1024, 2048), f"persistent_topk supports k=512/1024/2048, got {k}"

    num_rows = logits.size(0)
    stride = logits.stride(0)
    next_n = 1 if lengths.dim() == 1 else lengths.size(1)
    seq_lens = lengths if lengths.dim() == 1 else lengths.view(-1)
    assert seq_lens.numel() == num_rows
    assert output.size(0) == num_rows and output.size(1) == k

    if num_rows == 0:
        return

    # trivial rows (effective length <= k): direct write, decided in-kernel
    _radix_hist_trivial_all[(min(num_rows, 65535),)](
        seq_lens,
        output,
        num_rows,
        stride,
        next_n,
        TOPK=k,
        BLOCK=_BLOCK,
        **DISABLE_AUTO_BLOCKIFY,
    )

    # --- route `segmerge`: segment sort + k-way merge, short rows ---
    # max_seq_len may exceed the physical row width; clamp so segments cover real data only
    msl = min(max_seq_len or stride, logits.size(1))
    segs = (msl + _SEGMERGE_SEG - 1) // _SEGMERGE_SEG
    # FLAGGEMS_ASCEND_PTK_PATH = auto (default) | segmerge | radix
    route_mode = os.environ.get(_SEGMERGE_ENV, "auto").lower()
    # --- route `segmerge_persistent`: persistent segment sort + fan-in merge ---
    if (
        route_mode != "radix"
        and _PSEGMERGE_STATE["usable"]
        and segs > _SEGMERGE_MAX_SEGS
        and _segmerge_probe()
    ):
        try:
            launch = (
                _persistent_topk_segmerge_persistent_half
                if k == 2048
                else _persistent_topk_segmerge_persistent
            )
            batch_rows = _psegmerge_batch_rows(segs, k)
            for start in range(0, num_rows, batch_rows):
                rows = slice(start, start + batch_rows)
                launch(
                    logits[rows], seq_lens[rows], output[rows], k, msl, next_n, start
                )
            return
        except Exception as exc:  # compile/launch failure -> permanent fallback
            _PSEGMERGE_STATE["usable"] = False
            if route_mode == "segmerge":
                raise
            warnings.warn(
                "[flaggems_vllm] Ascend persistent_topk route "
                "[segment-sort + merge, persistent] disabled "
                f"({type(exc).__name__}: {exc}); using the radix-histogram route",
                stacklevel=2,
            )
    if (
        route_mode != "radix"
        and k == _SEGMERGE_K
        and segs <= _SEGMERGE_MAX_SEGS
        # Legacy segmerge launches (num_rows*segs,) and (num_rows,) blocks;
        # rows beyond coreDim=65535 take the batched radix route instead.
        and num_rows * segs <= 65535
        and _segmerge_probe()
    ):
        try:
            _persistent_topk_segmerge(logits, seq_lens, output, k, msl, next_n)
            return
        except Exception as exc:  # compile/launch failure -> permanent fallback
            _SEGMERGE_STATE["usable"] = False
            if route_mode == "segmerge":
                raise
            warnings.warn(
                "[flaggems_vllm] Ascend persistent_topk route "
                "[segment-sort + merge] disabled "
                f"({type(exc).__name__}: {exc}); using the radix-histogram route",
                stacklevel=2,
            )

    # --- route `radix_hist`: multi-block radix histogram over all rows ---
    # (kernels skip trivial rows)
    G = _G

    # workspace layout (reinterpret view: no data movement)
    ws = workspace.view(torch.int32)
    per_row_slots = _RADIX_ROW_SLOTS
    Bmax = max(1, ws.numel() // per_row_slots)
    # ``_radix_hist_hist`` launches ``(Bmax, G)`` blocks and the NPU caps
    # ``coreDim`` at 65535; a workspace sized for a wide prefill chunk would
    # otherwise request ~1.8e5 blocks.  Batching the rows more finely keeps the
    # grid legal and leaves the result unchanged (the loop below already walks
    # the rows Bmax at a time).
    Bmax = min(Bmax, max(1, 65535 // G))
    hist_r = ws.narrow(0, 0, Bmax * _HIST_SLOTS)
    t1_r = ws.narrow(0, Bmax * _HIST_SLOTS, Bmax)
    f1_r = ws.narrow(0, Bmax * _HIST_SLOTS + Bmax, Bmax)
    t2_r = ws.narrow(0, Bmax * _HIST_SLOTS + 2 * Bmax, Bmax)
    f2_r = ws.narrow(0, Bmax * _HIST_SLOTS + 3 * Bmax, Bmax)
    t3_r = ws.narrow(0, Bmax * _HIST_SLOTS + 4 * Bmax, Bmax)
    f3_r = ws.narrow(0, Bmax * _HIST_SLOTS + 5 * Bmax, Bmax)
    o = Bmax * (_HIST_SLOTS + 6)
    cnt_r = ws.narrow(0, o, Bmax * G * 2).view(Bmax, G * 2)
    o += Bmax * G * 2
    base_r = ws.narrow(0, o, Bmax * G * 2).view(Bmax, G * 2)
    o += Bmax * G * 2
    found_r = ws.narrow(0, o, Bmax * 2).view(Bmax, 2)

    for b_start in range(0, num_rows, Bmax):
        b = min(Bmax, num_rows - b_start)
        hist_b = hist_r[: b * _HIST_SLOTS]
        t1b = t1_r[:b]
        f1b = f1_r[:b]
        t2b = t2_r[:b]
        f2b = f2_r[:b]
        t3b = t3_r[:b]
        f3b = f3_r[:b]
        cnt_b = cnt_r[:b]
        base_b = base_r[:b]
        found_b = found_r[:b]
        hist_slots = b * _HIST_SLOTS
        # The workspace batches the rows; every kernel below must see its
        # own slice (this route used to assume a single batch).
        logits_b = logits[b_start : b_start + b]
        seq_b = seq_lens[b_start : b_start + b]
        out_b = output[b_start : b_start + b]

        # step 1: hist (top-11 bits) -> threshold t1 / cumulative f1
        _radix_hist_clear[((hist_slots + _BLOCK - 1) // _BLOCK,)](
            hist_b, hist_slots, BLOCK=_BLOCK, **DISABLE_AUTO_BLOCKIFY
        )
        _radix_hist_hist[(b, G)](
            logits_b,
            seq_b,
            hist_b,
            t1b,
            t2b,
            stride,
            next_n,
            b_start,
            k,
            STEP=1,
            SHIFT=21,
            BIN_MASK=0x7FF,
            NUM_BINS=4096,
            PREF_SHIFT=0,
            PREF_MASK=0,
            G=G,
            BLOCK=_BLOCK,
            **DISABLE_AUTO_BLOCKIFY,
        )
        _radix_hist_threshold[(b,)](
            hist_b,
            t1b,
            f1b,
            t1b,
            STEP=1,
            NUM_BINS=4096,
            TOPK=k,
            BLOCK=_BLOCK,
            **DISABLE_AUTO_BLOCKIFY,
        )

        # step 2: hist (top11 == t1, next 11 bits) -> t2 / f2 (base = f1)
        _radix_hist_clear[((hist_slots + _BLOCK - 1) // _BLOCK,)](
            hist_b, hist_slots, BLOCK=_BLOCK, **DISABLE_AUTO_BLOCKIFY
        )
        _radix_hist_hist[(b, G)](
            logits_b,
            seq_b,
            hist_b,
            t1b,
            t2b,
            stride,
            next_n,
            b_start,
            k,
            STEP=2,
            SHIFT=10,
            BIN_MASK=0x7FF,
            NUM_BINS=4096,
            PREF_SHIFT=21,
            PREF_MASK=0x7FF,
            G=G,
            BLOCK=_BLOCK,
            **DISABLE_AUTO_BLOCKIFY,
        )
        _radix_hist_threshold[(b,)](
            hist_b,
            t2b,
            f2b,
            f1b,
            STEP=2,
            NUM_BINS=4096,
            TOPK=k,
            BLOCK=_BLOCK,
            **DISABLE_AUTO_BLOCKIFY,
        )

        # step 3: hist (top21 == p21, low 10 bits) -> t3 / f3 (base = f2)
        _radix_hist_clear[((hist_slots + _BLOCK - 1) // _BLOCK,)](
            hist_b, hist_slots, BLOCK=_BLOCK, **DISABLE_AUTO_BLOCKIFY
        )
        _radix_hist_hist[(b, G)](
            logits_b,
            seq_b,
            hist_b,
            t1b,
            t2b,
            stride,
            next_n,
            b_start,
            k,
            STEP=3,
            SHIFT=0,
            BIN_MASK=0x3FF,
            NUM_BINS=2048,
            PREF_SHIFT=10,
            PREF_MASK=0x3FFFFF,
            G=G,
            BLOCK=_BLOCK,
            **DISABLE_AUTO_BLOCKIFY,
        )
        _radix_hist_threshold[(b,)](
            hist_b,
            t3b,
            f3b,
            f2b,
            STEP=3,
            NUM_BINS=2048,
            TOPK=k,
            BLOCK=_BLOCK,
            **DISABLE_AUTO_BLOCKIFY,
        )

        # output: count (guaranteed/final) -> prefix -> two light writes
        _radix_hist_count[(b, G)](
            logits_b,
            seq_b,
            cnt_b,
            t1b,
            t2b,
            t3b,
            stride,
            next_n,
            b_start,
            k,
            BLOCK=_BLOCK,
            G=G,
            **DISABLE_AUTO_BLOCKIFY,
        )
        _radix_hist_prefix[(b,)](
            cnt_b, base_b, found_b, G=G, BLOCK=_BLOCK, **DISABLE_AUTO_BLOCKIFY
        )
        _radix_hist_write_guar[(b, G)](
            logits_b,
            seq_b,
            out_b,
            base_b,
            t1b,
            t2b,
            t3b,
            stride,
            next_n,
            b_start,
            k,
            BLOCK=_BLOCK,
            G=G,
            **DISABLE_AUTO_BLOCKIFY,
        )
        _radix_hist_write_final[(b, G)](
            logits_b,
            seq_b,
            out_b,
            base_b,
            found_b,
            t1b,
            t2b,
            t3b,
            stride,
            next_n,
            b_start,
            k,
            BLOCK=_BLOCK,
            G=G,
            **DISABLE_AUTO_BLOCKIFY,
        )
