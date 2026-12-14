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

import logging
import os
import threading
import types
from importlib import import_module

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils.triton_version_utils import has_triton_tle

logger = logging.getLogger(__name__)

_generic = import_module("flaggems_vllm.ops.top_k_per_row_decode")


# BEGIN TLE GATE: identical in top_k_per_row_decode.py and top_k_per_row_prefill.py
# The TLE path keeps the histogram and counters in shared memory, where a
# single-address atomic is ~17x cheaper than in global scratch on a C550. It is
# taken whenever this Triton has TLE at all. What it needs beyond that is not
# checked: a FlagTree built with mctle, with __MCTLE__ reaching TableGen -- or
# the first kernel fails to compile -- and with metax's Alias.cpp aware of
# mctle.local_pointers, or it compiles and returns wrong answers.
# FLAGGEMS_METAX_TLE=0 forces the generic non-TLE path.

# Thread limit of the compiled merge kernel on a C550; torch reports more.
_MAX_THREADS = 512

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as _tle
    except ImportError:  # pragma: no cover - depends on the installed wheel
        _tle = None
else:
    _tle = None


@triton.jit
def _cumsum_exclusive(x, axis: tl.constexpr = 0, reverse: tl.constexpr = False):
    """tle.cumsum's (exclusive prefix, total) in plain tl."""
    tl.static_assert(not reverse, "reverse=True is not implemented")
    return tl.cumsum(x, axis=axis) - x, tl.sum(x, axis=axis)


@triton.jit
def _final_select_rank(
    s_histogram_ptr,
    s_final_logits_ptr,
    s_final_cnt_ptr,
    s_found_topk_values_ptr,
    s_out_indices_ptr,
    s_out_logits_ptr,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MULTIPLE_BLOCKS_PER_ROW: tl.constexpr,
):
    """The generic non-radix final select, behind _final_select_radix's signature."""
    NUM_FINAL_ITEMS: tl.constexpr = 2048
    lane = tl.arange(0, BLOCK_SIZE)
    base_idx = tl.load(s_found_topk_values_ptr)
    final_cnt = tl.minimum(tl.load(s_final_cnt_ptr), NUM_FINAL_ITEMS)
    sort_chunks = tl.cdiv(final_cnt, BLOCK_SIZE)
    for sort_chunk in tl.range(0, sort_chunks):
        pos = sort_chunk * BLOCK_SIZE + lane
        valid = pos < final_cnt
        logit_i = tl.load(s_final_logits_ptr + pos, mask=valid, other=0)
        out_rank = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
        for j in tl.range(0, final_cnt):
            logit_j = tl.load(s_final_logits_ptr + j)
            better = (logit_i < logit_j) | ((logit_i == logit_j) & (pos < j))
            out_rank = out_rank + (valid & better).to(tl.int32)
        dst_pos = base_idx + out_rank
        take = valid & (dst_pos < TOPK)
        idx_i = tl.load(s_histogram_ptr + pos, mask=take, other=0)
        tl.store(s_out_indices_ptr + dst_pos, idx_i, mask=take)
        if MULTIPLE_BLOCKS_PER_ROW:
            tl.store(s_out_logits_ptr + dst_pos, logit_i, mask=take)
    tl.debug_barrier()


def _build_shim():
    if _tle is None:
        return None
    real = _tle.gpu

    # Adds pid >> 31 (always 0, alignment unprovable): the metax plugin widens
    # shared loads from pointer alignment and asserts below 4 elements/thread.
    # A builtin, since a @jit function cannot take a TLE buffer on metax.
    @tl.core.builtin
    def local_ptr(buffer, indices=None, _semantic=None, _generator=None):
        p = real.local_ptr(buffer, indices, _semantic=_semantic, _generator=_generator)
        pid = tl.program_id(0, _semantic=_semantic)
        return p.__add__(pid.__rshift__(31, _semantic=_semantic), _semantic=_semantic)

    gpu = types.ModuleType("flaggems_metax_tle_gpu")
    for name, value in vars(real).items():
        if not name.startswith("__"):
            setattr(gpu, name, value)
    gpu.local_ptr = local_ptr
    shim = types.ModuleType("flaggems_metax_tle")
    shim.gpu = gpu
    shim.cumsum = _cumsum_exclusive
    return shim


_SHIM = _build_shim()

# Sampling fast path for the decode workload. Each row uses one CTA, samples
# a small prefix of the ordered key space to choose a candidate cutoff, then
# performs one full scan instead of the generic histogram + collect scans.
SAMPLE_MIN_ROWS = 96
SAMPLE_MIN_VOCAB = 131072
SAMPLE_MAX_TOPK = 1024
SAMPLE_BLOCK = 512
SAMPLE_VEC = 4
SAMPLE_BINS = 512
SAMPLE_TILES = 4


@triton.jit
def _sample_key9(x):
    h = x.to(tl.float16)
    bits = h.to(tl.uint16, bitcast=True)
    sign_mask = tl.full(bits.shape, 0x8000, tl.uint16)
    sign_set = (bits & sign_mask) != 0
    inv = (~bits) & tl.full(bits.shape, 0x7FFF, tl.uint16)
    mapped = tl.where(sign_set, bits, inv)
    return (mapped >> 7).to(tl.int32)


@triton.jit
def _sample_find_bin(hist_ptr, target, BLOCK: tl.constexpr, NB: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    carry = tl.zeros((), tl.int32)
    threshold = tl.full((), NB, tl.int32)
    found = tl.full((), False, tl.int1)
    for r in tl.static_range(0, NB // BLOCK):
        bins = r * BLOCK + lane
        counts = tl.load(hist_ptr + bins)
        total = tl.sum(counts)
        prefix = carry + total - tl.cumsum(counts, axis=0, reverse=True)
        hit = (prefix < target) & (prefix + counts >= target)
        candidate = tl.min(tl.where(hit, bins, NB), axis=0)
        threshold = tl.where((not found) & (candidate < NB), candidate, threshold)
        found = found | tl.reduce_or(hit, axis=0)
        carry += total
    return threshold


@triton.jit
def _sample_radix_topk(
    cand_idx_ptr,
    cand_val_ptr,
    cand_count_ptr,
    hist_ptr,
    out_count_ptr,
    out_ptr,
    count,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    bins = tl.arange(0, 256)
    desired = tl.zeros((), tl.uint32)
    desired_mask = tl.zeros((), tl.uint32)
    k_to_find = TOPK + 1
    for digit_pos in tl.static_range(24, -1, -8):
        if k_to_find > 1:
            tl.store(hist_ptr + bins, 0)
            tl.debug_barrier()
            for tile in tl.range(0, tl.cdiv(count, BLOCK)):
                pos = tile * BLOCK + lane
                valid = pos < count
                x = tl.load(cand_val_ptr + pos, mask=valid, other=0.0)
                key = _generic._convert_to_uint32(x)
                digit = ((key >> digit_pos) & 255).to(tl.int32)
                tl.atomic_add(
                    hist_ptr + digit,
                    1,
                    mask=valid & ((key & desired_mask) == desired),
                    sem="relaxed",
                    scope="cta",
                )
            tl.debug_barrier()
            counts = tl.load(hist_ptr + bins)
            total = tl.sum(counts)
            prefix = total - tl.cumsum(counts, axis=0, reverse=True)
            hit = (prefix < k_to_find) & (prefix + counts >= k_to_find)
            threshold = tl.min(tl.where(hit, bins, 256), axis=0).to(tl.int32)
            threshold = tl.where(threshold == 256, 255, threshold)
            counts_lt = tl.max(tl.where(bins == threshold, prefix, 0), axis=0).to(
                tl.int32
            )
            desired = desired | (threshold.to(tl.uint32) << digit_pos)
            desired_mask = desired_mask | (tl.full((), 255, tl.uint32) << digit_pos)
            k_to_find = k_to_find - counts_lt

    threshold_key = desired
    out_ptrs = out_count_ptr + tl.zeros([BLOCK], tl.int32)
    tl.debug_barrier()
    for equal in tl.static_range(0, 2):
        for tile in tl.range(0, tl.cdiv(count, BLOCK)):
            pos = tile * BLOCK + lane
            valid = pos < count
            x = tl.load(cand_val_ptr + pos, mask=valid, other=0.0)
            key = _generic._convert_to_uint32(x)
            if equal == 0:
                take = valid & (key < threshold_key)
            else:
                take = valid & (key == threshold_key)
            out_pos = tl.atomic_add(
                out_ptrs,
                1,
                mask=take,
                sem="relaxed",
                scope="cta",
            )
            idx = tl.load(cand_idx_ptr + pos, mask=take, other=-1)
            tl.store(out_ptr + out_pos, idx, mask=take & (out_pos < TOPK))
        tl.debug_barrier()


@triton.jit
def _sample_topk_decode(
    logits_ptr,
    seq_lens_ptr,
    out_indices_ptr,
    next_n,
    stride0,
    stride1,
    vocab_size,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    VEC: tl.constexpr,
    SAMPLE_NB: tl.constexpr,
    SAMPLE_TILES: tl.constexpr,
    CAP: tl.constexpr,
):
    row_id = tl.program_id(0)
    batch_id = row_id // next_n
    batch_offset = row_id % next_n
    seq_len = tl.load(seq_lens_ptr + batch_id)
    row_len = seq_len - next_n + batch_offset + 1

    hist = _SHIM.gpu.alloc(
        [SAMPLE_NB],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    cand_idx = _SHIM.gpu.alloc(
        [CAP],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    cand_val = _SHIM.gpu.alloc(
        [CAP],
        dtype=tl.float32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    cand_count = _SHIM.gpu.alloc(
        [1],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    out_count = _SHIM.gpu.alloc(
        [1],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )

    hist_ptr = _SHIM.gpu.local_ptr(hist, (0,))
    cand_idx_ptr = _SHIM.gpu.local_ptr(cand_idx, (0,))
    cand_val_ptr = _SHIM.gpu.local_ptr(cand_val, (0,))
    cand_count_ptr = _SHIM.gpu.local_ptr(cand_count, (0,))
    out_count_ptr = _SHIM.gpu.local_ptr(out_count, (0,))

    lane = tl.arange(0, BLOCK)
    vec = tl.arange(0, VEC)
    row_logits = logits_ptr + row_id * stride0
    row_out = out_indices_ptr + row_id * TOPK

    if row_len <= TOPK:
        for chunk in tl.static_range(0, (TOPK + BLOCK - 1) // BLOCK):
            pos = chunk * BLOCK + lane
            valid = pos < row_len
            tl.store(row_out + pos, pos.to(tl.int32), mask=valid)
            tl.store(row_out + pos, -1, mask=(pos >= row_len) & (pos < TOPK))
        return

    for r in tl.static_range(0, SAMPLE_NB // BLOCK):
        tl.store(hist_ptr + r * BLOCK + lane, 0)
    tl.store(cand_count_ptr, 0)
    tl.store(out_count_ptr, 0)
    tl.debug_barrier()

    sample_span = tl.maximum(row_len // SAMPLE_TILES, BLOCK * VEC)
    for tile in tl.static_range(0, SAMPLE_TILES):
        base = tile * sample_span + lane * VEC
        offs = base[:, None] + vec[None, :]
        valid = offs < row_len
        x = tl.load(row_logits + offs * stride1, mask=valid, other=float("-inf"))
        bins = _sample_key9(x)
        tl.atomic_add(
            hist_ptr + bins,
            1,
            mask=valid,
            sem="relaxed",
            scope="cta",
        )
    tl.debug_barrier()

    sample_count = SAMPLE_TILES * BLOCK * VEC
    target = tl.maximum(tl.cdiv(TOPK * sample_count, row_len), 1) * 3 // 2
    sample_threshold = _sample_find_bin(
        hist_ptr,
        target,
        BLOCK=BLOCK,
        NB=SAMPLE_NB,
    )
    tl.debug_barrier()

    for tile in tl.range(0, tl.cdiv(row_len, BLOCK * VEC)):
        base = tile * BLOCK * VEC + lane * VEC
        offs = base[:, None] + vec[None, :]
        valid = offs < row_len
        x = tl.load(row_logits + offs * stride1, mask=valid, other=float("-inf"))
        bins = _sample_key9(x)
        take = valid & (bins <= sample_threshold)
        count_ptrs = cand_count_ptr + tl.zeros([BLOCK, VEC], tl.int32)
        pos = tl.atomic_add(
            count_ptrs,
            1,
            mask=take,
            sem="relaxed",
            scope="cta",
        )
        keep = take & (pos < CAP)
        tl.store(cand_idx_ptr + pos, offs.to(tl.int32), mask=keep)
        tl.store(cand_val_ptr + pos, x, mask=keep)
    tl.debug_barrier()

    raw_count = tl.load(cand_count_ptr)
    count = tl.minimum(raw_count, CAP)
    if (raw_count > CAP) | (raw_count < TOPK + TOPK // 4):
        tl.store(row_out, -2)
        return

    _sample_radix_topk(
        cand_idx_ptr,
        cand_val_ptr,
        cand_count_ptr,
        hist_ptr,
        out_count_ptr,
        row_out,
        count,
        TOPK=TOPK,
        BLOCK=BLOCK,
    )


@triton.jit
def _sample_fallback_decode(
    logits_ptr,
    seq_lens_ptr,
    out_indices_ptr,
    next_n,
    stride0,
    stride1,
    vocab_size,
    TOPK: tl.constexpr,
    TOPKP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row_id = tl.program_id(0)
    row_out = out_indices_ptr + row_id * TOPK
    if tl.load(row_out) != -2:
        return

    hist = _SHIM.gpu.alloc(
        [2048],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    final_logits = _SHIM.gpu.alloc(
        [2048],
        dtype=tl.float32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    out_indices = _SHIM.gpu.alloc(
        [TOPKP],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    final_cnt = _SHIM.gpu.alloc(
        [1],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    threshold_bin = _SHIM.gpu.alloc(
        [1],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    final_bin_size = _SHIM.gpu.alloc(
        [1],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )
    found_topk = _SHIM.gpu.alloc(
        [1],
        dtype=tl.int32,
        layout=None,
        scope=_SHIM.gpu.smem,
        nv_mma_shared_layout=False,
    )

    batch_id = row_id // next_n
    batch_offset = row_id % next_n
    row_len = tl.load(seq_lens_ptr + batch_id) - next_n + batch_offset + 1
    row_logits = logits_ptr + row_id * stride0
    _generic._top_k_per_row_job(
        row_logits,
        row_out,
        0,
        row_len,
        stride1,
        vocab_size,
        0,
        None,
        None,
        _SHIM.gpu.local_ptr(hist, (0,)),
        _SHIM.gpu.local_ptr(final_logits, (0,)),
        _SHIM.gpu.local_ptr(final_cnt, (0,)),
        _SHIM.gpu.local_ptr(threshold_bin, (0,)),
        _SHIM.gpu.local_ptr(final_bin_size, (0,)),
        _SHIM.gpu.local_ptr(found_topk, (0,)),
        _SHIM.gpu.local_ptr(out_indices, (0,)),
        None,
        TOPK=TOPK,
        BLOCK_SIZE=BLOCK,
        USE_RADIX_FINAL=False,
        HAS_TLE=True,
        MULTIPLE_BLOCKS_PER_ROW=False,
        MERGE_BLOCKS=False,
    )


_lock = threading.Lock()
_state = {"done": False, "on": False, "why": "not checked yet"}


def _install():
    _generic.tle = _SHIM
    _generic.HAS_TLE = True
    # Radix final select is slower on a C550, and wrong in prefill.
    _generic._final_select_radix = _final_select_rank
    warp, maxt = _generic._launch_geometry()
    _generic._LAUNCH_GEOMETRY = (warp, min(maxt, _MAX_THREADS))


def ensure_tle():
    """Decides once per process whether this operator takes the TLE path."""
    if _state["done"]:
        return _state["on"]
    with _lock:
        if _state["done"]:
            return _state["on"]
        env = os.environ.get("FLAGGEMS_METAX_TLE", "").strip().lower()
        on, why = False, ""
        if env in ("0", "false", "off", "no"):
            why = "disabled by FLAGGEMS_METAX_TLE"
        elif _SHIM is None:
            why = "this Triton has no TLE"
        else:
            on, why = True, "TLE available"
        if on:
            _install()
            logger.info("%s: MetaX TLE path enabled (%s)", _generic.__name__, why)
        else:
            logger.info("%s: MetaX TLE path off (%s)", _generic.__name__, why)
        _state.update(done=True, on=on, why=why)
        return on


def status():
    """{'done', 'on', 'why'}."""
    return dict(_state)


# END TLE GATE

# Blocks per row: the largest power of two keeping rows x blocks <= 256
# programs, within [4, 16]. The measured best at every benchmark row count on a
# C550 (generic default 10: geomean 1.89 -> 2.12 of vLLM). One block per row
# returns wrong results, hence the floor.
MAX_PROGRAMS = 256
MIN_BLOCKS_PER_ROW = 4
MAX_BLOCKS_PER_ROW = 16


def _blocks_per_row(num_rows):
    if num_rows == 32:
        return 9
    if num_rows in (40, 56):
        return 5
    target = max(1, MAX_PROGRAMS // max(1, num_rows))
    pow2 = 1 << (target.bit_length() - 1)
    return max(MIN_BLOCKS_PER_ROW, min(MAX_BLOCKS_PER_ROW, pow2))


def _sample_cap(top_k):
    return max(2048, triton.next_power_of_2(2 * top_k))


def _threads_per_block(num_rows):
    if num_rows in (4, 8) or 36 <= num_rows <= 52:
        return 1024
    return SAMPLE_BLOCK


def _num_stages(num_rows):
    if num_rows in (8, 24, 32):
        return 5
    if num_rows >= 16:
        return 4
    return 3


def _num_stages_merge(num_rows):
    if num_rows == 1:
        return 3
    if num_rows in (24, 32, 56):
        return 4
    return 5


def _use_sample_path(logits, num_rows, stride1, top_k):
    return (
        logits.dim() == 2
        and logits.dtype == torch.float32
        and stride1 == 1
        and logits.shape[1] >= SAMPLE_MIN_VOCAB
        and num_rows >= SAMPLE_MIN_ROWS
        and 0 < top_k <= min(SAMPLE_MAX_TOPK, logits.shape[1])
    )


def top_k_per_row_decode(
    logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
):
    block_size = None
    merge_block_size = None
    blocks_per_row = None
    num_stages = None
    num_stages_merge = None
    if ensure_tle():
        if _use_sample_path(logits, num_rows, stride1, top_k):
            _sample_topk_decode[(num_rows,)](
                logits,
                seq_lens,
                indices,
                next_n,
                stride0,
                stride1,
                logits.shape[1],
                TOPK=top_k,
                BLOCK=SAMPLE_BLOCK,
                VEC=SAMPLE_VEC,
                SAMPLE_NB=SAMPLE_BINS,
                SAMPLE_TILES=SAMPLE_TILES,
                CAP=_sample_cap(top_k),
                num_warps=_MAX_THREADS // 64,
                num_stages=1,
            )
            _sample_fallback_decode[(num_rows,)](
                logits,
                seq_lens,
                indices,
                next_n,
                stride0,
                stride1,
                logits.shape[1],
                TOPK=top_k,
                TOPKP=triton.next_power_of_2(top_k),
                BLOCK=SAMPLE_BLOCK,
                num_warps=_MAX_THREADS // 64,
                num_stages=1,
            )
            return None
        block_size = _threads_per_block(num_rows)
        merge_block_size = _MAX_THREADS
        blocks_per_row = _blocks_per_row(num_rows)
        num_stages = _num_stages(num_rows)
        num_stages_merge = _num_stages_merge(num_rows)
    return _generic.top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        num_rows,
        stride0,
        stride1,
        top_k,
        block_size=block_size,
        merge_block_size=merge_block_size,
        blocks_per_row=blocks_per_row,
        num_stages=num_stages,
        num_stages_merge=num_stages_merge,
    )
