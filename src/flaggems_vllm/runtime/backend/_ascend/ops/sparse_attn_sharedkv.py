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

"""Generalized Triton-Ascend SparseAttnSharedKV operator (SWA / CFA / SCFA).

Three unified, 100% device-driven regimes cover arbitrary batch sizes, ragged
lengths, wide page tables, and NPUGraph capture/replay with zero shape hardcoding:
  1. Small-Q decode (T <= 32) & v0 chunked SCFA: per-row page-burst / SIMD-64
     compact KV pack + wave-adaptive HEAD_BLOCK (16/32/64) Cube online-softmax.
  2. Prefill SWA & CFA: 40-core fused meta + race-free zero-fill page-burst pack
     -> full-D=512 SWA (staged for single-batch/short-T & v0; 3-stage AIC/AIV TLE
     pipeline for multi-batch v1/v2) / device-guarded 64/256-bucket CFA staged
     QK/Softmax & pure-Cube PV, plus a 64x128 split-D extra pass for >32K CFA.
  3. Prefill SCFA (v1/v2): FP16 page-burst pack + 64-token 4-bucket (64/128/256/512)
     block dispatch -> 4-stage fused Ori+SCFA Ascend TLE AIC/AIV pipeline (V0 casts
     Q->FP16 into an L2 ring buffer and gathers sparse KV; C1/V1/C2 jointly compute
     ori+sparse attention directly into output; v0 stays strictly zero-TLE).
"""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

bl = None
cann_ext = None
tle_ascend = None
cann_libdevice = None

_VALID_VERSIONS = frozenset(("v0", "v1", "v2"))
# Workspace budget for CFA compressed attention probabilities ([T, 64, cmp_bucket_slots] FP16).
_CFA_CPROB_BUDGET_BYTES = 256 * 1024 * 1024


def sparse_attn_sharedkv_version() -> str:
    """Read GET_FLAGGEMS_VERSION dynamically (defaults to v1); v0 never imports TLE."""
    version = os.getenv("GET_FLAGGEMS_VERSION", "v1")
    if version not in _VALID_VERSIONS:
        raise ValueError(
            f"Unsupported GET_FLAGGEMS_VERSION={version!r}; expected v0, v1, or v2."
        )
    return version


def _ensure_ascend_tle() -> None:
    """Lazy-import Ascend TLE & CANN extensions only for v1/v2."""
    global bl, cann_ext, tle_ascend, cann_libdevice
    try:
        import triton.extension.buffer.language as _bl
        import triton.language.extra.cann.extension as _cann_ext
        from triton.experimental.tle.language.dsa import ascend as _tle_ascend
        from triton.language.extra.cann import libdevice as _cann_libdevice
    except ImportError as err:
        raise RuntimeError(
            "SparseAttnSharedKV v1/v2 requires Ascend TLE extensions."
        ) from err
    bl = _bl
    cann_ext = _cann_ext
    tle_ascend = _tle_ascend
    cann_libdevice = _cann_libdevice


@lru_cache(maxsize=16)
def _query_num_cores(dev: int, op_type: str) -> int:
    try:
        import torch_npu  # noqa: F401

        torch.npu.set_device(dev)
        limits = torch.npu.get_device_limit(dev)
        key = "vector_core_num" if op_type == "vector" else "cube_core_num"
        return int(limits[key]) or (40 if op_type == "vector" else 20)
    except (ImportError, AttributeError, RuntimeError, KeyError, TypeError):
        return 40 if op_type == "vector" else 20


def get_num_cores(op_type: str = "cube") -> int:
    """Query physical Ascend Cube/Vector core count dynamically per active device."""
    try:
        dev = int(torch.npu.current_device())
    except (AttributeError, RuntimeError):
        return 40 if op_type == "vector" else 20
    return _query_num_cores(dev, op_type)


def _ascend_opts(*, multibuffer: bool, unit_flag: bool, **extra) -> dict[str, object]:
    """Ascend BiShengIR launch options keeping UB usage within 192 KB."""
    return {
        "multibuffer": multibuffer,
        "unit_flag": unit_flag,
        "limit_auto_multi_buffer_only_for_local_buffer": True,
        "limit_auto_multi_buffer_of_local_buffer": "no-l0c",
        "enable_ubuf_saving": True,
        **extra,
    }


_STAGE_OPTS = _ascend_opts(multibuffer=False, unit_flag=True, optimize_epilogue=False)
_QK_OPTS = {
    **_STAGE_OPTS,
    "multibuffer": True,
    "set_workspace_multibuffer": 2,
    "limit_auto_multi_buffer_only_for_local_buffer": False,
}
_NO_UF_OPTS = {**_STAGE_OPTS, "unit_flag": False}
_MB_NO_UF_OPTS = _ascend_opts(multibuffer=True, unit_flag=False)
_MB_UF_OPTS = _ascend_opts(multibuffer=True, unit_flag=True)
_SCFA_PIPE_OPTS = _ascend_opts(
    multibuffer=True, unit_flag=False, disable_auto_inject_block_sync=True
)


# ---------------------------------------------------------------------------
# Device-side O(log B) sequence lookup & swizzle helpers
# ---------------------------------------------------------------------------


@triton.jit
def _upper_bound(cu_q_ptr, row, BATCH):
    """Find first batch index b in [0, BATCH] with cu_seqlens_q[b + 1] > row."""
    lo, hi = tl.full((), 0, tl.int32), BATCH
    while lo < hi:
        mid = (lo + hi) >> 1
        if tl.load(cu_q_ptr + mid + 1) <= row:
            lo = mid + 1
        else:
            hi = mid
    return lo


@triton.jit
def _query_seq(cu_q_ptr, kv_lens_ptr, row, BATCH, ORI_COLS, SINGLE: tl.constexpr):
    """Return (batch, visible_kv) on device, or visible=0 for padding/out-of-range rows."""
    if SINGLE:
        b = tl.full((), 0, tl.int32)
    else:
        u = _upper_bound(cu_q_ptr, row, BATCH)
        first_q_start = tl.load(cu_q_ptr + u, u < BATCH, 0)
        b = tl.where((u < BATCH) & (row >= first_q_start), u, BATCH)
    seq_q_start = tl.load(cu_q_ptr + b, b < BATCH, 0)
    seq_q_end = tl.load(cu_q_ptr + b + 1, b < BATCH, 0)
    seq_kv_len = tl.load(kv_lens_ptr + b, b < BATCH, 0)
    ok = (
        (b < BATCH)
        & (row >= seq_q_start)
        & (row < seq_q_end)
        & (seq_q_start >= 0)
        & (seq_kv_len >= seq_q_end - seq_q_start)
        & (seq_kv_len <= ORI_COLS * 128)
    )
    return b, tl.where(ok, seq_kv_len - seq_q_end + row + 1, 0)


@triton.jit
def _burst_tok(raw_tok, pid, n_progs, T, TOKEN_BURST: tl.constexpr):
    """Group consecutive tokens per Cube core to maximize L2 sliding-window reuse."""
    local_it = (raw_tok - pid) // n_progs
    grp = local_it // TOKEN_BURST
    lane = local_it - grp * TOKEN_BURST
    burst_end = (T // (n_progs * TOKEN_BURST)) * (n_progs * TOKEN_BURST)
    return tl.where(
        raw_tok < burst_end,
        grp * n_progs * TOKEN_BURST + pid * TOKEN_BURST + lane,
        raw_tok,
    )


@triton.jit
def _resolve_paged_kv(
    kv_ptr, tbl_ptr, b, tok, valid, COLS, PAGES, offs_d, SINGLE: tl.constexpr
):
    """Translate logical KV indices through a 128-token page table and gather [N, 512] vectors."""
    lp = tok // 128
    valid = valid & (lp >= 0) & (lp < COLS)
    pg = tl.load(
        tbl_ptr + (0 if SINGLE else b.to(tl.int64) * COLS) + lp, mask=valid, other=-1
    )
    valid = valid & (pg >= 0) & (pg < PAGES)
    phys = tl.where(valid, pg.to(tl.int64) * 128 + tok % 128, 0)
    return (
        tl.load(
            kv_ptr + phys[:, None] * 512 + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ),
        valid,
    )


# ---------------------------------------------------------------------------
# Regime 1: Generalized small-Q decode & v0 chunked SCFA (2 kernels, zero merge)
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(
    do_not_specialize=[
        "row_start",
        "chunk_rows",
        "BATCH",
        "ORI_COLS",
        "ORI_PAGES",
        "CMP_COLS",
        "CMP_PAGES",
        "MAX_SLOTS",
    ]
)
def _decode_pack_kv_kernel(
    ori_kv_ptr,
    cmp_kv_ptr,
    ori_tbl_ptr,
    cmp_tbl_ptr,
    sp_idx_ptr,
    cu_q_ptr,
    kv_lens_ptr,
    compact_kv_ptr,
    slot_valid_ptr,
    actual_slots_ptr,
    row_start,
    chunk_rows,
    BATCH,
    ORI_COLS,
    ORI_PAGES,
    CMP_COLS,
    CMP_PAGES,
    MAX_SLOTS,
    SINGLE: tl.constexpr,
    MODE: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_SIMD: tl.constexpr,
    ORI_TOTAL_ROWS: tl.constexpr,
    CMP_TOTAL_ROWS: tl.constexpr,
):
    """Pack active ori/cmp KV into [chunk_rows, MAX_SLOTS, 512] via page bursts or SIMD gather.

    Per-row core partitioning eliminates wide-table empty-tile spinning, single-page slices
    use 2D block_ptr MTE2 bursts (split-D=256 when BLOCK_N=64 to stay within 192 KB UB),
    v1/v2 uses hardware index_select_simd for SCFA and cross-page boundaries (v0 stays zero-TLE),
    and tail padding up to the 128-slot Cube boundary is zero-filled without HBM reads.
    """
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    offs_n = tl.arange(0, BLOCK_N)
    if not USE_SIMD:
        offs_d = tl.arange(0, 512)
    cores_per_row = tl.maximum(1, n_progs // chunk_rows)
    row_groups = tl.minimum(chunk_rows, n_progs)

    if pid < row_groups * cores_per_row:
        my_grp = pid // cores_per_row
        sub = pid - my_grp * cores_per_row
        for lrow in range(my_grp, chunk_rows, row_groups):
            row = row_start + lrow
            b, vis = _query_seq(cu_q_ptr, kv_lens_ptr, row, BATCH, ORI_COLS, SINGLE)
            win_cnt = tl.minimum(vis, 128)
            if MODE == 0:
                actual = win_cnt
            else:
                cmp_cnt = tl.minimum(vis // RATIO, CMP_COLS * 128)
                actual = tl.where(
                    cmp_cnt > 0, 128 + (cmp_cnt if MODE == 1 else 512), win_cnt
                )
            if sub == 0:
                tl.store(actual_slots_ptr + lrow, actual)
            n_tiles = (((actual + 127) // 128) * 128) // BLOCK_N
            dst_base = compact_kv_ptr + (lrow.to(tl.int64) * MAX_SLOTS) * 512
            sv_row_base = slot_valid_ptr + lrow.to(tl.int64) * MAX_SLOTS

            for ti in range(sub, n_tiles, cores_per_row):
                slot_base = ti * BLOCK_N
                slots = slot_base + offs_n
                if slot_base >= actual:
                    if BLOCK_N == 64:
                        for db in tl.static_range(0, 512, 256):
                            tl.store(
                                tl.make_block_ptr(
                                    dst_base,
                                    (MAX_SLOTS, 512),
                                    (512, 1),
                                    (slot_base, db),
                                    (64, 256),
                                    (1, 0),
                                ),
                                tl.zeros(
                                    (64, 256), dtype=compact_kv_ptr.dtype.element_ty
                                ),
                            )
                    else:
                        tl.store(
                            tl.make_block_ptr(
                                dst_base,
                                (MAX_SLOTS, 512),
                                (512, 1),
                                (slot_base, 0),
                                (BLOCK_N, 512),
                                (1, 0),
                            ),
                            tl.zeros(
                                (BLOCK_N, 512), dtype=compact_kv_ptr.dtype.element_ty
                            ),
                        )
                    tl.store(
                        sv_row_base + slots,
                        tl.zeros((BLOCK_N,), dtype=tl.int8),
                    )
                else:
                    in_r = slots < actual
                    if MODE == 0 or slot_base < 128:
                        tok0 = tl.maximum(0, vis - 128) + slot_base
                        tok_end = tok0 + BLOCK_N - 1
                        lp0, lp1 = tok0 // 128, tok_end // 128
                        if (
                            (lp0 == lp1)
                            & (tok_end < vis)
                            & (slot_base + BLOCK_N <= win_cnt)
                            & (lp0 < ORI_COLS)
                        ):
                            pg0 = tl.load(
                                ori_tbl_ptr
                                + (0 if SINGLE else b.to(tl.int64) * ORI_COLS)
                                + lp0
                            )
                            if (pg0 >= 0) & (pg0 < ORI_PAGES):
                                if BLOCK_N == 64:
                                    for db in tl.static_range(0, 512, 256):
                                        v256 = tl.load(
                                            tl.make_block_ptr(
                                                ori_kv_ptr
                                                + pg0.to(tl.int64) * 128 * 512,
                                                (128, 512),
                                                (512, 1),
                                                (tok0 % 128, db),
                                                (64, 256),
                                                (1, 0),
                                            )
                                        )
                                        tl.store(
                                            tl.make_block_ptr(
                                                dst_base,
                                                (MAX_SLOTS, 512),
                                                (512, 1),
                                                (slot_base, db),
                                                (64, 256),
                                                (1, 0),
                                            ),
                                            v256.to(compact_kv_ptr.dtype.element_ty),
                                        )
                                else:
                                    vec = tl.load(
                                        tl.make_block_ptr(
                                            ori_kv_ptr + pg0.to(tl.int64) * 128 * 512,
                                            (128, 512),
                                            (512, 1),
                                            (tok0 % 128, 0),
                                            (BLOCK_N, 512),
                                            (1, 0),
                                        )
                                    )
                                    tl.store(
                                        tl.make_block_ptr(
                                            dst_base,
                                            (MAX_SLOTS, 512),
                                            (512, 1),
                                            (slot_base, 0),
                                            (BLOCK_N, 512),
                                            (1, 0),
                                        ),
                                        vec.to(compact_kv_ptr.dtype.element_ty),
                                    )
                                tl.store(
                                    sv_row_base + slots,
                                    tl.full((BLOCK_N,), 1, tl.int8),
                                )
                            else:
                                if BLOCK_N == 64:
                                    for db in tl.static_range(0, 512, 256):
                                        tl.store(
                                            tl.make_block_ptr(
                                                dst_base,
                                                (MAX_SLOTS, 512),
                                                (512, 1),
                                                (slot_base, db),
                                                (64, 256),
                                                (1, 0),
                                            ),
                                            tl.zeros(
                                                (64, 256),
                                                dtype=compact_kv_ptr.dtype.element_ty,
                                            ),
                                        )
                                else:
                                    tl.store(
                                        tl.make_block_ptr(
                                            dst_base,
                                            (MAX_SLOTS, 512),
                                            (512, 1),
                                            (slot_base, 0),
                                            (BLOCK_N, 512),
                                            (1, 0),
                                        ),
                                        tl.zeros(
                                            (BLOCK_N, 512),
                                            dtype=compact_kv_ptr.dtype.element_ty,
                                        ),
                                    )
                                tl.store(
                                    sv_row_base + slots,
                                    tl.zeros((BLOCK_N,), dtype=tl.int8),
                                )
                        else:
                            tok = tok0 + offs_n
                            if USE_SIMD:
                                lp = tok // 128
                                val = (
                                    in_r
                                    & (slots < win_cnt)
                                    & (tok >= 0)
                                    & (tok < vis)
                                    & (lp >= 0)
                                    & (lp < ORI_COLS)
                                )
                                pg = tl.load(
                                    ori_tbl_ptr
                                    + (0 if SINGLE else b.to(tl.int64) * ORI_COLS)
                                    + lp,
                                    mask=val,
                                    other=-1,
                                )
                                val = val & (pg >= 0) & (pg < ORI_PAGES)
                                if BLOCK_N == 64:
                                    for db in tl.static_range(0, 512, 256):
                                        v256 = cann_ext.index_select_simd(
                                            ori_kv_ptr,
                                            dim=0,
                                            index=tl.where(
                                                val, pg * 128 + tok % 128, offs_n
                                            ),
                                            src_shape=[ORI_TOTAL_ROWS, 512],
                                            src_offset=[-1, db],
                                            read_shape=[-1, 256],
                                        )
                                        v256 = tl.where(val[:, None], v256, 0)
                                        tl.store(
                                            tl.make_block_ptr(
                                                dst_base,
                                                (MAX_SLOTS, 512),
                                                (512, 1),
                                                (slot_base, db),
                                                (64, 256),
                                                (1, 0),
                                            ),
                                            v256.to(compact_kv_ptr.dtype.element_ty),
                                        )
                                else:
                                    vec = cann_ext.index_select_simd(
                                        ori_kv_ptr,
                                        dim=0,
                                        index=tl.where(
                                            val, pg * 128 + tok % 128, offs_n
                                        ),
                                        src_shape=[ORI_TOTAL_ROWS, 512],
                                        src_offset=[-1, 0],
                                        read_shape=[-1, 512],
                                    )
                                    vec = tl.where(val[:, None], vec, 0)
                                    tl.store(
                                        tl.make_block_ptr(
                                            dst_base,
                                            (MAX_SLOTS, 512),
                                            (512, 1),
                                            (slot_base, 0),
                                            (BLOCK_N, 512),
                                            (1, 0),
                                        ),
                                        vec.to(compact_kv_ptr.dtype.element_ty),
                                    )
                            else:
                                vec, val = _resolve_paged_kv(
                                    ori_kv_ptr,
                                    ori_tbl_ptr,
                                    b,
                                    tok,
                                    in_r & (slots < win_cnt) & (tok >= 0) & (tok < vis),
                                    ORI_COLS,
                                    ORI_PAGES,
                                    offs_d,
                                    SINGLE,
                                )
                                tl.store(
                                    tl.make_block_ptr(
                                        dst_base,
                                        (MAX_SLOTS, 512),
                                        (512, 1),
                                        (slot_base, 0),
                                        (BLOCK_N, 512),
                                        (1, 0),
                                    ),
                                    vec.to(compact_kv_ptr.dtype.element_ty),
                                )
                            tl.store(
                                sv_row_base + slots,
                                val.to(tl.int8),
                            )
                    elif MODE == 1:
                        c0 = slot_base - 128
                        lp0, c_lim = c0 // 128, vis // 128
                        pg0 = tl.load(
                            cmp_tbl_ptr
                            + (0 if SINGLE else b.to(tl.int64) * CMP_COLS)
                            + lp0,
                            mask=lp0 < CMP_COLS,
                            other=-1,
                        )
                        if (lp0 < CMP_COLS) & (pg0 >= 0) & (pg0 < CMP_PAGES):
                            c_val = (c0 + offs_n) < c_lim
                            vec = tl.load(
                                tl.make_block_ptr(
                                    cmp_kv_ptr + pg0.to(tl.int64) * 128 * 512,
                                    (128, 512),
                                    (512, 1),
                                    (c0 % 128, 0),
                                    (BLOCK_N, 512),
                                    (1, 0),
                                )
                            )
                            vec = tl.where(c_val[:, None], vec, 0)
                            tl.store(
                                tl.make_block_ptr(
                                    dst_base,
                                    (MAX_SLOTS, 512),
                                    (512, 1),
                                    (slot_base, 0),
                                    (BLOCK_N, 512),
                                    (1, 0),
                                ),
                                vec.to(compact_kv_ptr.dtype.element_ty),
                            )
                            tl.store(
                                sv_row_base + slots,
                                c_val.to(tl.int8),
                            )
                        else:
                            tl.store(
                                tl.make_block_ptr(
                                    dst_base,
                                    (MAX_SLOTS, 512),
                                    (512, 1),
                                    (slot_base, 0),
                                    (BLOCK_N, 512),
                                    (1, 0),
                                ),
                                tl.zeros(
                                    (BLOCK_N, 512),
                                    dtype=compact_kv_ptr.dtype.element_ty,
                                ),
                            )
                            tl.store(
                                sv_row_base + slots,
                                tl.zeros((BLOCK_N,), dtype=tl.int8),
                            )
                    else:
                        c_slot = slots - 128
                        tok = tl.load(
                            sp_idx_ptr + row.to(tl.int64) * 512 + c_slot,
                            mask=in_r & (c_slot < 512),
                            other=-1,
                        )
                        if USE_SIMD:
                            lp = tok // 128
                            val = (
                                in_r
                                & (tok >= 0)
                                & (tok < vis // RATIO)
                                & (lp >= 0)
                                & (lp < CMP_COLS)
                            )
                            pg = tl.load(
                                cmp_tbl_ptr
                                + (0 if SINGLE else b.to(tl.int64) * CMP_COLS)
                                + lp,
                                mask=val,
                                other=-1,
                            )
                            val = val & (pg >= 0) & (pg < CMP_PAGES)
                            if BLOCK_N == 64:
                                for db in tl.static_range(0, 512, 256):
                                    v256 = cann_ext.index_select_simd(
                                        cmp_kv_ptr,
                                        dim=0,
                                        index=tl.where(
                                            val, pg * 128 + tok % 128, offs_n
                                        ),
                                        src_shape=[CMP_TOTAL_ROWS, 512],
                                        src_offset=[-1, db],
                                        read_shape=[-1, 256],
                                    )
                                    v256 = tl.where(val[:, None], v256, 0)
                                    tl.store(
                                        tl.make_block_ptr(
                                            dst_base,
                                            (MAX_SLOTS, 512),
                                            (512, 1),
                                            (slot_base, db),
                                            (64, 256),
                                            (1, 0),
                                        ),
                                        v256.to(compact_kv_ptr.dtype.element_ty),
                                    )
                            else:
                                vec = cann_ext.index_select_simd(
                                    cmp_kv_ptr,
                                    dim=0,
                                    index=tl.where(val, pg * 128 + tok % 128, offs_n),
                                    src_shape=[CMP_TOTAL_ROWS, 512],
                                    src_offset=[-1, 0],
                                    read_shape=[-1, 512],
                                )
                                vec = tl.where(val[:, None], vec, 0)
                                tl.store(
                                    tl.make_block_ptr(
                                        dst_base,
                                        (MAX_SLOTS, 512),
                                        (512, 1),
                                        (slot_base, 0),
                                        (BLOCK_N, 512),
                                        (1, 0),
                                    ),
                                    vec.to(compact_kv_ptr.dtype.element_ty),
                                )
                        else:
                            vec, val = _resolve_paged_kv(
                                cmp_kv_ptr,
                                cmp_tbl_ptr,
                                b,
                                tok,
                                in_r & (tok >= 0) & (tok < vis // RATIO),
                                CMP_COLS,
                                CMP_PAGES,
                                offs_d,
                                SINGLE,
                            )
                            tl.store(
                                tl.make_block_ptr(
                                    dst_base,
                                    (MAX_SLOTS, 512),
                                    (512, 1),
                                    (slot_base, 0),
                                    (BLOCK_N, 512),
                                    (1, 0),
                                ),
                                vec.to(compact_kv_ptr.dtype.element_ty),
                            )
                        tl.store(sv_row_base + slots, val.to(tl.int8))


@libentry()
@triton.jit(do_not_specialize=["scale_log2", "row_start", "chunk_rows", "MAX_SLOTS"])
def _decode_attn_kernel(
    q_ptr,
    compact_kv_ptr,
    slot_valid_ptr,
    actual_slots_ptr,
    sinks_ptr,
    out_ptr,
    scale_log2,
    row_start,
    chunk_rows,
    MAX_SLOTS,
    HEAD_BLOCK: tl.constexpr,
    USE_BN256: tl.constexpr,
):
    """Single-pass Cube online-softmax attention (HEAD_BLOCK=16/32; 128+2x256 for SCFA)."""
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    h_blocks: tl.constexpr = 64 // HEAD_BLOCK
    offs_n = tl.arange(0, 128)
    if USE_BN256:
        offs_256 = tl.arange(0, 256)
    kv_dt: tl.constexpr = compact_kv_ptr.dtype.element_ty

    for task in range(pid, chunk_rows * h_blocks, n_progs):
        lrow = task // h_blocks
        hb_idx = task - lrow * h_blocks
        row = row_start + lrow
        offs_h = hb_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
        actual = tl.load(actual_slots_ptr + lrow)
        q_base = row.to(tl.int64) * 64 * 512
        q = tl.load(
            tl.make_block_ptr(
                q_ptr + q_base,
                (64, 512),
                (512, 1),
                (hb_idx * HEAD_BLOCK, 0),
                (HEAD_BLOCK, 512),
                (1, 0),
            )
        ).to(kv_dt)
        sink = tl.load(sinks_ptr + offs_h).to(tl.float32) * 1.4426950408889634
        kv_base = compact_kv_ptr + lrow.to(tl.int64) * MAX_SLOTS * 512
        sv_base = slot_valid_ptr + lrow.to(tl.int64) * MAX_SLOTS

        if USE_BN256:
            # SCFA path (actual is <=128 or 640): 128-slot ori (no acc*al) + 2x256 sparse blocks.
            if actual > 0:
                v0 = tl.load(sv_base + offs_n) != 0
                k0 = tl.load(
                    tl.make_block_ptr(
                        kv_base, (MAX_SLOTS, 512), (512, 1), (0, 0), (128, 512), (1, 0)
                    )
                )
                sc0 = tl.where(v0[None, :], tl.dot(q, tl.trans(k0)) * scale_log2, -1e9)
                rm = tl.maximum(sink, tl.max(sc0, axis=1))
                p0 = tl.exp2(sc0 - rm[:, None])
                rs = tl.exp2(sink - rm) + tl.sum(p0, axis=1)
                acc = tl.dot(p0.to(kv_dt), k0)
                for sb in range(128, actual, 256):
                    val = tl.load(sv_base + sb + offs_256) != 0
                    kv = tl.load(
                        tl.make_block_ptr(
                            kv_base,
                            (MAX_SLOTS, 512),
                            (512, 1),
                            (sb, 0),
                            (256, 512),
                            (1, 0),
                        )
                    )
                    sc = tl.where(
                        val[None, :], tl.dot(q, tl.trans(kv)) * scale_log2, -1e9
                    )
                    nm = tl.maximum(rm, tl.max(sc, axis=1))
                    p = tl.exp2(sc - nm[:, None])
                    al = tl.exp2(rm - nm)
                    rs = rs * al + tl.sum(p, axis=1)
                    acc = acc * al[:, None] + tl.dot(p.to(kv_dt), kv)
                    rm = nm
                out_t = (acc / rs[:, None]).to(out_ptr.dtype.element_ty)
            else:
                out_t = tl.zeros((HEAD_BLOCK, 512), dtype=out_ptr.dtype.element_ty)
        else:
            row_max, row_sum = sink, tl.full((HEAD_BLOCK,), 1.0, tl.float32)
            acc = tl.zeros((HEAD_BLOCK, 512), dtype=tl.float32)
            for sb in range(0, actual, 128):
                val = tl.load(sv_base + sb + offs_n) != 0
                kv = tl.load(
                    tl.make_block_ptr(
                        kv_base, (MAX_SLOTS, 512), (512, 1), (sb, 0), (128, 512), (1, 0)
                    )
                )
                sc = tl.where(val[None, :], tl.dot(q, tl.trans(kv)) * scale_log2, -1e9)
                nm = tl.maximum(row_max, tl.max(sc, axis=1))
                p = tl.exp2(sc - nm[:, None])
                al = tl.exp2(row_max - nm)
                row_sum = row_sum * al + tl.sum(p, axis=1)
                acc = acc * al[:, None] + tl.dot(p.to(kv_dt), kv)
                row_max = nm
            out_t = (acc / row_sum[:, None]).to(out_ptr.dtype.element_ty)

        out_bp = tl.make_block_ptr(
            out_ptr + q_base,
            (64, 512),
            (512, 1),
            (hb_idx * HEAD_BLOCK, 0),
            (HEAD_BLOCK, 512),
            (1, 0),
        )
        tl.store(out_bp, out_t)


@libentry()
@triton.jit(do_not_specialize=["scale_log2", "row_start", "chunk_rows", "MAX_SLOTS"])
def _decode_attn_hb64_kernel(
    q_ptr,
    compact_kv_ptr,
    slot_valid_ptr,
    actual_slots_ptr,
    sinks_ptr,
    out_ptr,
    scale_log2,
    row_start,
    chunk_rows,
    MAX_SLOTS,
    FAST_BN: tl.constexpr,
):
    """64-head split-D=256 Cube decode: 1-shot L0C-resident fast path (128/256) + general loop."""
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    offs_h, offs_n = tl.arange(0, 64), tl.arange(0, 128)
    if FAST_BN == 256:
        offs_256 = tl.arange(0, 256)
    sink = tl.load(sinks_ptr + offs_h).to(tl.float32) * 1.4426950408889634
    kv_dt: tl.constexpr = compact_kv_ptr.dtype.element_ty

    for lrow in range(pid, chunk_rows, n_progs):
        row = row_start + lrow
        actual = tl.load(actual_slots_ptr + lrow)
        q_base = row.to(tl.int64) * 64 * 512
        q0 = tl.load(
            tl.make_block_ptr(
                q_ptr + q_base, (64, 512), (512, 1), (0, 0), (64, 256), (1, 0)
            )
        ).to(kv_dt)
        q1 = tl.load(
            tl.make_block_ptr(
                q_ptr + q_base, (64, 512), (512, 1), (0, 256), (64, 256), (1, 0)
            )
        ).to(kv_dt)
        kv_base = compact_kv_ptr + lrow.to(tl.int64) * MAX_SLOTS * 512
        sv_base = slot_valid_ptr + lrow.to(tl.int64) * MAX_SLOTS
        out0_bp = tl.make_block_ptr(
            out_ptr + q_base, (64, 512), (512, 1), (0, 0), (64, 256), (1, 0)
        )
        out1_bp = tl.make_block_ptr(
            out_ptr + q_base, (64, 512), (512, 1), (0, 256), (64, 256), (1, 0)
        )

        if FAST_BN == 128:
            # SWA (max_slots=128): 1-shot L0C-resident pass (normalize in FP32 post-dot for BF16 precision).
            if actual > 0:
                val = tl.load(sv_base + offs_n) != 0
                k0 = tl.load(
                    tl.make_block_ptr(
                        kv_base, (MAX_SLOTS, 512), (512, 1), (0, 0), (128, 256), (1, 0)
                    )
                )
                sc = tl.dot(q0, tl.trans(k0))
                k1 = tl.load(
                    tl.make_block_ptr(
                        kv_base,
                        (MAX_SLOTS, 512),
                        (512, 1),
                        (0, 256),
                        (128, 256),
                        (1, 0),
                    )
                )
                sc = tl.where(
                    val[None, :], tl.dot(q1, tl.trans(k1), acc=sc) * scale_log2, -1e9
                )
                mx = tl.maximum(sink, tl.max(sc, axis=1))
                p = tl.exp2(sc - mx[:, None])
                inv = 1.0 / (tl.exp2(sink - mx) + tl.sum(p, axis=1))
                pf = p.to(kv_dt)
                tl.store(
                    out0_bp,
                    (tl.dot(pf, k0) * inv[:, None]).to(out_ptr.dtype.element_ty),
                )
                tl.store(
                    out1_bp,
                    (tl.dot(pf, k1) * inv[:, None]).to(out_ptr.dtype.element_ty),
                )
            else:
                tl.store(out0_bp, tl.zeros((64, 256), dtype=out_ptr.dtype.element_ty))
                tl.store(out1_bp, tl.zeros((64, 256), dtype=out_ptr.dtype.element_ty))
        elif FAST_BN == 256 and actual > 128 and actual <= 256:
            # CFA <=16K (129..256 packed slots): 1-shot BN=256 L0C-resident pass (post-dot FP32 norm).
            val = tl.load(sv_base + offs_256) != 0
            k0 = tl.load(
                tl.make_block_ptr(
                    kv_base, (MAX_SLOTS, 512), (512, 1), (0, 0), (256, 256), (1, 0)
                )
            )
            sc = tl.dot(q0, tl.trans(k0))
            k1 = tl.load(
                tl.make_block_ptr(
                    kv_base, (MAX_SLOTS, 512), (512, 1), (0, 256), (256, 256), (1, 0)
                )
            )
            sc = tl.where(
                val[None, :], tl.dot(q1, tl.trans(k1), acc=sc) * scale_log2, -1e9
            )
            mx = tl.maximum(sink, tl.max(sc, axis=1))
            p = tl.exp2(sc - mx[:, None])
            inv = 1.0 / (tl.exp2(sink - mx) + tl.sum(p, axis=1))
            pf = p.to(kv_dt)
            tl.store(
                out0_bp, (tl.dot(pf, k0) * inv[:, None]).to(out_ptr.dtype.element_ty)
            )
            tl.store(
                out1_bp, (tl.dot(pf, k1) * inv[:, None]).to(out_ptr.dtype.element_ty)
            )
        else:
            rm, rs = sink, tl.full((64,), 1.0, tl.float32)
            acc0, acc1 = tl.zeros((64, 256), dtype=tl.float32), tl.zeros(
                (64, 256), dtype=tl.float32
            )
            for sb in range(0, actual, 128):
                val = tl.load(sv_base + sb + offs_n) != 0
                k0 = tl.load(
                    tl.make_block_ptr(
                        kv_base, (MAX_SLOTS, 512), (512, 1), (sb, 0), (128, 256), (1, 0)
                    )
                )
                sc = tl.dot(q0, tl.trans(k0))
                k1 = tl.load(
                    tl.make_block_ptr(
                        kv_base,
                        (MAX_SLOTS, 512),
                        (512, 1),
                        (sb, 256),
                        (128, 256),
                        (1, 0),
                    )
                )
                sc = tl.where(
                    val[None, :], tl.dot(q1, tl.trans(k1), acc=sc) * scale_log2, -1e9
                )
                nm = tl.maximum(rm, tl.max(sc, axis=1))
                p = tl.exp2(sc - nm[:, None])
                al = tl.exp2(rm - nm)
                rs = rs * al + tl.sum(p, axis=1)
                pf = p.to(kv_dt)
                acc0 = acc0 * al[:, None] + tl.dot(pf, k0)
                acc1 = acc1 * al[:, None] + tl.dot(pf, k1)
                rm = nm
            inv = 1.0 / rs
            tl.store(out0_bp, (acc0 * inv[:, None]).to(out_ptr.dtype.element_ty))
            tl.store(out1_bp, (acc1 * inv[:, None]).to(out_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# Regime 2: 40-core fused meta + page-burst KV pack & staged Cube QK/PV
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["T", "BATCH", "ORI_COLS", "ORI_PAGES"])
def _pack_ori_exact_kernel(
    ori_kv_ptr,
    ori_tbl_ptr,
    cu_q_ptr,
    kv_lens_ptr,
    packed_k_ptr,
    packed_v_ptr,
    tok_b_ptr,
    tok_vis_ptr,
    T,
    BATCH,
    ORI_COLS,
    ORI_PAGES,
    SINGLE: tl.constexpr,
    WRITE_K: tl.constexpr,
    WRITE_V: tl.constexpr,
):
    """Fused vectorized multi-batch meta + 40-core half-page ori KV pack with race-free zero-fill."""
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    total_dst = T + 512 * BATCH

    # Step 1: Fused BLOCK=128 per-token (batch, visible_kv) precomputation (multi-batch only).
    if not SINGLE:
        offs_m = tl.arange(0, 128)
        for tile in range(pid, (T + 127) // 128, n_progs):
            toks = tile * 128 + offs_m
            in_r = toks < T
            b_out = tl.full((128,), BATCH - 1, tl.int32)
            vis_out = tl.zeros((128,), dtype=tl.int32)
            for bi in range(0, BATCH):
                seq_q_start, seq_q_end, seq_kv_len = (
                    tl.load(cu_q_ptr + bi),
                    tl.load(cu_q_ptr + bi + 1),
                    tl.load(kv_lens_ptr + bi),
                )
                ok = (
                    (seq_q_start >= 0)
                    & (seq_kv_len >= seq_q_end - seq_q_start)
                    & (seq_kv_len <= ORI_COLS * 128)
                )
                hit = in_r & (toks >= seq_q_start) & (toks < seq_q_end)
                b_out = tl.where(hit, bi, b_out)
                vis_out = tl.where(hit & ok, seq_kv_len - seq_q_end + toks + 1, vis_out)
            tl.store(tok_b_ptr + toks, b_out, mask=in_r)
            tl.store(tok_vis_ptr + toks, vis_out, mask=in_r)

    # Step 2: Clear causal prefix rows and trailing padded-Q rows (64x256 fits comfortably in UB).
    offs_r, offs_d = tl.arange(0, 64), tl.arange(0, 256)
    zk = tl.zeros((64, 256), dtype=packed_k_ptr.dtype.element_ty)
    zv = tl.zeros((64, 256), dtype=tl.float16)
    for bi in range(pid, BATCH, n_progs):
        seq_q_start, seq_q_end, seq_kv_len = (
            tl.load(cu_q_ptr + bi),
            tl.load(cu_q_ptr + bi + 1),
            tl.load(kv_lens_ptr + bi),
        )
        first_logical_page = (
            tl.maximum(0, seq_kv_len - tl.maximum(0, seq_q_end - seq_q_start) - 127)
            // 128
        )
        first_dst = tl.where(
            (seq_q_end > seq_q_start) & (seq_kv_len > 0),
            512 * bi + 255 + seq_q_end - seq_kv_len + first_logical_page * 128,
            512 * bi + 256 + seq_q_start,
        )
        win_min = 512 * bi + 128 + seq_q_start
        if win_min < first_dst and win_min >= 0:
            for ro in tl.static_range(0, 128, 64):
                rows = win_min + ro + offs_r
                rmask = (rows < first_dst) & (rows < total_dst)
                rows64 = rows[:, None].to(tl.int64)
                for db in tl.static_range(0, 512, 256):
                    if WRITE_K:
                        tl.store(
                            packed_k_ptr + rows64 * 512 + db + offs_d[None, :],
                            zk,
                            mask=rmask[:, None],
                        )
                    if WRITE_V:
                        tl.store(
                            packed_v_ptr + rows64 * 512 + db + offs_d[None, :],
                            zv,
                            mask=rmask[:, None],
                        )

    last_q_end = tl.load(cu_q_ptr + BATCH)
    if last_q_end < T:
        last_b = BATCH - 1
        last_q_start, last_kv_len = (
            tl.load(cu_q_ptr + last_b),
            tl.load(kv_lens_ptr + last_b),
        )
        last_logical_page = tl.minimum((last_kv_len - 1) // 128, ORI_COLS - 1)
        last_written_end = tl.where(
            (last_q_end > last_q_start) & (last_kv_len > 0) & (last_logical_page >= 0),
            512 * last_b
            + 255
            + last_q_end
            - last_kv_len
            + (last_logical_page + 1) * 128,
            512 * last_b + 256 + last_q_end,
        )
        pad_start = tl.maximum(512 * last_b + 128 + last_q_end, last_written_end)
        pad_end = tl.minimum(total_dst, 512 * last_b + 256 + T)
        if pad_start < pad_end:
            for pt in range(pid, (pad_end - pad_start + 63) // 64, n_progs):
                rows = pad_start + pt * 64 + offs_r
                rmask = rows < pad_end
                rows64 = rows[:, None].to(tl.int64)
                for db in tl.static_range(0, 512, 256):
                    if WRITE_K:
                        tl.store(
                            packed_k_ptr + rows64 * 512 + db + offs_d[None, :],
                            zk,
                            mask=rmask[:, None],
                        )
                    if WRITE_V:
                        tl.store(
                            packed_v_ptr + rows64 * 512 + db + offs_d[None, :],
                            zv,
                            mask=rmask[:, None],
                        )

    # Step 3: Copy active 128-token ori pages as 64x256 half-page MTE2 bursts across all vector cores.
    max_pages = (T + 127) // 128 + 3 * BATCH
    for htask in range(pid, max_pages * 2, n_progs):
        task = htask >> 1
        half = (htask & 1) * 64
        if SINGLE:
            b, local_p = tl.full((), 0, tl.int32), task
        else:
            b, acc_p, local_p, found = (
                tl.full((), 0, tl.int32),
                tl.full((), 0, tl.int32),
                tl.full((), 0, tl.int32),
                False,
            )
            for bi in range(0, BATCH):
                if not found:
                    seq_q_start, seq_q_end, seq_kv_len = (
                        tl.load(cu_q_ptr + bi),
                        tl.load(cu_q_ptr + bi + 1),
                        tl.load(kv_lens_ptr + bi),
                    )
                    first_logical_page = (
                        tl.maximum(0, seq_kv_len - (seq_q_end - seq_q_start) - 127)
                        // 128
                    )
                    last_logical_page = tl.where(
                        (seq_q_end > seq_q_start) & (seq_kv_len > 0),
                        (seq_kv_len - 1) // 128,
                        -1,
                    )
                    np_i = tl.maximum(0, last_logical_page - first_logical_page + 1)
                    if task < acc_p + np_i:
                        b, local_p, found = bi, task - acc_p, True
                    else:
                        acc_p += np_i
            if not found:
                b = BATCH

        if b < BATCH:
            seq_q_start, seq_q_end, seq_kv_len = (
                tl.load(cu_q_ptr + b),
                tl.load(cu_q_ptr + b + 1),
                tl.load(kv_lens_ptr + b),
            )
            if seq_q_end > seq_q_start and seq_kv_len > 0:
                lp = (
                    tl.maximum(0, seq_kv_len - (seq_q_end - seq_q_start) - 127) // 128
                    + local_p
                )
                if lp <= (seq_kv_len - 1) // 128 and lp < ORI_COLS:
                    pg = tl.load(
                        ori_tbl_ptr + (0 if SINGLE else b.to(tl.int64) * ORI_COLS) + lp
                    )
                    dst_row = 512 * b + 255 + seq_q_end - seq_kv_len + lp * 128 + half
                    pg_ok = (pg >= 0) & (pg < ORI_PAGES)
                    is_partial = (lp * 128 + half + 64) > seq_kv_len
                    row_valid = (lp * 128 + half + offs_r) < seq_kv_len
                    for db in tl.static_range(0, 512, 256):
                        chunk = (
                            tl.load(
                                tl.make_block_ptr(
                                    ori_kv_ptr + pg.to(tl.int64) * 128 * 512,
                                    (128, 512),
                                    (512, 1),
                                    (half, db),
                                    (64, 256),
                                    (1, 0),
                                )
                            )
                            if pg_ok
                            else zk
                        )
                        if is_partial:
                            chunk = tl.where(row_valid[:, None], chunk, 0)
                        if WRITE_K:
                            tl.store(
                                tl.make_block_ptr(
                                    packed_k_ptr,
                                    (total_dst, 512),
                                    (512, 1),
                                    (dst_row, db),
                                    (64, 256),
                                    (1, 0),
                                ),
                                chunk,
                            )
                        if WRITE_V:
                            tl.store(
                                tl.make_block_ptr(
                                    packed_v_ptr,
                                    (total_dst, 512),
                                    (512, 1),
                                    (dst_row, db),
                                    (64, 256),
                                    (1, 0),
                                ),
                                chunk.to(tl.float16) if pg_ok else zv,
                            )


@libentry()
@triton.jit(do_not_specialize=["BATCH", "CMP_COLS", "CMP_PAGES", "MAX_CMP"])
def _pack_cmp_pages_kernel(
    cmp_kv_ptr,
    cmp_tbl_ptr,
    kv_lens_ptr,
    packed_ck_ptr,
    packed_cv_ptr,
    meta_out_ptr,
    BATCH,
    CMP_COLS,
    CMP_PAGES,
    MAX_CMP,
    RATIO: tl.constexpr,
    SINGLE: tl.constexpr,
    WRITE_K: tl.constexpr,
    WRITE_V: tl.constexpr,
    WRITE_META: tl.constexpr,
    D_BLOCK: tl.constexpr,
):
    """Copy active 128-token compressed pages at MTE2 burst speed and write device dispatch meta."""
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    if pid == 0 and WRITE_META == 1:
        mc = tl.full((), 0, tl.int32)
        for bi in range(0, BATCH):
            mc = tl.maximum(
                mc, tl.minimum(tl.load(kv_lens_ptr + bi) // RATIO, CMP_COLS * 128)
            )
        tl.store(meta_out_ptr, mc)

    pages_per_b = (MAX_CMP + 127) // 128
    offs_page = tl.arange(0, 128)
    if WRITE_K:
        zk = tl.zeros((128, D_BLOCK), dtype=packed_ck_ptr.dtype.element_ty)
    if WRITE_V:
        zv = tl.zeros((128, D_BLOCK), dtype=tl.float16)
    for task in range(pid, BATCH * pages_per_b, n_progs):
        b = task // pages_per_b
        lp = task - b * pages_per_b
        c_lim = tl.minimum(tl.load(kv_lens_ptr + b) // RATIO, CMP_COLS * 128)
        dst_row = b * MAX_CMP + lp * 128
        if lp * 128 < c_lim and lp < CMP_COLS:
            pg = tl.load(
                cmp_tbl_ptr + (0 if SINGLE else b.to(tl.int64) * CMP_COLS) + lp
            )
            pg_ok = (pg >= 0) & (pg < CMP_PAGES)
            is_partial = (lp + 1) * 128 > c_lim
            row_valid = (lp * 128 + offs_page) < c_lim
            for db in tl.static_range(0, 512, D_BLOCK):
                if pg_ok:
                    chunk = tl.load(
                        tl.make_block_ptr(
                            cmp_kv_ptr + pg.to(tl.int64) * 128 * 512,
                            (128, 512),
                            (512, 1),
                            (0, db),
                            (128, D_BLOCK),
                            (1, 0),
                        )
                    )
                    if is_partial:
                        chunk = tl.where(row_valid[:, None], chunk, 0)
                    if WRITE_K:
                        tl.store(
                            tl.make_block_ptr(
                                packed_ck_ptr,
                                (BATCH * MAX_CMP, 512),
                                (512, 1),
                                (dst_row, db),
                                (128, D_BLOCK),
                                (1, 0),
                            ),
                            chunk,
                        )
                    if WRITE_V:
                        tl.store(
                            tl.make_block_ptr(
                                packed_cv_ptr,
                                (BATCH * MAX_CMP, 512),
                                (512, 1),
                                (dst_row, db),
                                (128, D_BLOCK),
                                (1, 0),
                            ),
                            chunk.to(tl.float16),
                        )
                else:
                    if WRITE_K:
                        tl.store(
                            tl.make_block_ptr(
                                packed_ck_ptr,
                                (BATCH * MAX_CMP, 512),
                                (512, 1),
                                (dst_row, db),
                                (128, D_BLOCK),
                                (1, 0),
                            ),
                            zk,
                        )
                    if WRITE_V:
                        tl.store(
                            tl.make_block_ptr(
                                packed_cv_ptr,
                                (BATCH * MAX_CMP, 512),
                                (512, 1),
                                (dst_row, db),
                                (128, D_BLOCK),
                                (1, 0),
                            ),
                            zv,
                        )
        elif (not WRITE_K) and lp == 0:
            # Keep SCFA FP16 fallback rows [b*MAX_CMP .. b*MAX_CMP+127] finite even when c_lim == 0.
            for db in tl.static_range(0, 512, D_BLOCK):
                tl.store(
                    tl.make_block_ptr(
                        packed_cv_ptr,
                        (BATCH * MAX_CMP, 512),
                        (512, 1),
                        (dst_row, db),
                        (128, D_BLOCK),
                        (1, 0),
                    ),
                    zv,
                )


@libentry()
@triton.jit(do_not_specialize=["scale_log2", "T", "BATCH", "ORI_COLS"])
def _prefill_swa_qk_kernel(
    ori_prob_ptr,
    q_ptr,
    packed_ok_ptr,
    sinks_ptr,
    cu_q_ptr,
    kv_lens_ptr,
    scale_log2,
    T,
    BATCH,
    ORI_COLS,
    SINGLE: tl.constexpr,
    TOKEN_BURST: tl.constexpr,
    USE_RECIP: tl.constexpr,
):
    """Lean standalone full-D=512 exp2 SWA QK + softmax (preserves BiShengIR multibuffer)."""
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    offs_h, offs_n = tl.arange(0, 64), tl.arange(0, 128)
    total_dst = T + 512 * BATCH
    sink_log2 = tl.load(sinks_ptr + offs_h).to(tl.float32) * 1.4426950408889634
    if SINGLE:
        first_q_start, first_q_end, first_kv_len = (
            tl.load(cu_q_ptr),
            tl.load(cu_q_ptr + 1),
            tl.load(kv_lens_ptr),
        )
        ok0 = (
            (first_q_start >= 0)
            & (first_kv_len >= first_q_end - first_q_start)
            & (first_kv_len <= ORI_COLS * 128)
        )

    for raw_tok in tl.range(pid, T, n_progs, loop_unroll_factor=1):
        tok = _burst_tok(raw_tok, pid, n_progs, T, TOKEN_BURST)
        tok64 = tok.to(tl.int64)
        if SINGLE:
            win_start = 128 + tok
            vis = tl.where(
                ok0 & (tok >= first_q_start) & (tok < first_q_end),
                first_kv_len - first_q_end + tok + 1,
                0,
            )
        else:
            b, vis = tl.load(cu_q_ptr + tok), tl.load(kv_lens_ptr + tok)
            win_start = 128 + tok + 512 * b
        valid_ori = offs_n >= tl.maximum(128 - vis, 0)
        q_tile = tl.load(
            tl.make_block_ptr(
                q_ptr + tok64 * 64 * 512,
                (64, 512),
                (512, 1),
                (0, 0),
                (64, 512),
                (1, 0),
            )
        )
        k_tile = tl.load(
            tl.make_block_ptr(
                packed_ok_ptr,
                (total_dst, 512),
                (512, 1),
                (win_start, 0),
                (128, 512),
                (1, 0),
            )
        )
        ori_sc = tl.where(
            valid_ori[None, :], tl.dot(q_tile, tl.trans(k_tile)) * scale_log2, -1e6
        )
        mx = tl.maximum(sink_log2, tl.max(ori_sc, axis=1))
        ori_p = tl.exp2(ori_sc - mx[:, None])
        den = tl.exp2(sink_log2 - mx) + tl.sum(ori_p, axis=1)
        inv_d = cann_libdevice.reciprocal(den) if USE_RECIP else (1.0 / den)
        tl.store(
            tl.make_block_ptr(
                ori_prob_ptr + tok64 * 64 * 128,
                (64, 128),
                (128, 1),
                (0, 0),
                (64, 128),
                (1, 0),
            ),
            (ori_p * inv_d[:, None]).to(tl.float16),
        )


@libentry()
@triton.jit(do_not_specialize=["scale_log2", "T", "BATCH", "ORI_COLS"])
def _prefill_swa_tle_kernel(
    q_ptr,
    packed_ori_k_ptr,
    packed_ori_v_ptr,
    cu_q_ptr,
    kv_lens_ptr,
    sc0,
    sc1,
    pr0,
    pr1,
    sinks_ptr,
    out_ptr,
    scale_log2,
    T,
    BATCH,
    ORI_COLS,
    NUM_WORKERS: tl.constexpr,
    SINGLE: tl.constexpr,
    TOKEN_BURST: tl.constexpr,
):
    """3-stage full-D=512 SWA AIC/AIV TLE pipeline (C0 QK || V0 Softmax || C1 PV, zero ori_probs HBM)."""
    for ev in tl.static_range(0, 2):
        tle_ascend.sync_block_set(
            "vector", "cube", ev, tle_ascend.PIPE.PIPE_MTE3, tle_ascend.PIPE.PIPE_MTE2
        )
    for ev in tl.static_range(2, 4):
        tle_ascend.sync_block_set(
            "cube", "vector", ev, tle_ascend.PIPE.PIPE_FIX, tle_ascend.PIPE.PIPE_MTE2
        )

    pid, sub_vec = tl.program_id(0), tle_ascend.sub_vec_id()
    offs_hv, offs_n = sub_vec * 32 + tl.arange(0, 32), tl.arange(0, 128)
    total_dst = T + 512 * BATCH
    num_steps = (T + NUM_WORKERS - 1) // NUM_WORKERS
    if SINGLE:
        first_q_start, first_q_end, first_kv_len = (
            tl.load(cu_q_ptr),
            tl.load(cu_q_ptr + 1),
            tl.load(kv_lens_ptr),
        )
        ok0 = (
            (first_q_start >= 0)
            & (first_kv_len >= first_q_end - first_q_start)
            & (first_kv_len <= ORI_COLS * 128)
        )
    sk_v = tl.load(sinks_ptr + offs_hv).to(tl.float32) * 1.4426950408889634

    for group in tl.range(0, (num_steps + 3) // 2):
        for lane in tl.static_range(0, 2):
            step = group * 2 + lane
            if lane == 0:
                c0_sc, c0_fev = sc0, 0
                v0_sc, v0_fev, v0_pr, v0_pev = sc1, 1, pr1, 3
                c1_pr, c1_pev = pr0, 2
            else:
                c0_sc, c0_fev = sc1, 1
                v0_sc, v0_fev, v0_pr, v0_pev = sc0, 0, pr0, 2
                c1_pr, c1_pev = pr1, 3

            # Stage C0 (AIC): full-D=512 QK dot -> L2 ring buffer sc[pid, 64, 128].
            raw0 = pid + step * NUM_WORKERS
            if raw0 < T:
                t0 = _burst_tok(raw0, pid, NUM_WORKERS, T, TOKEN_BURST)
                t0_64 = t0.to(tl.int64)
                b0 = 0 if SINGLE else tl.load(cu_q_ptr + t0)
                w0 = 128 + t0 + (0 if SINGLE else 512 * b0)
                tle_ascend.sync_block_wait(
                    "vector",
                    "cube",
                    c0_fev,
                    tle_ascend.PIPE.PIPE_MTE3,
                    tle_ascend.PIPE.PIPE_MTE2,
                )
                qt = tl.load(
                    tl.make_block_ptr(
                        q_ptr + t0_64 * 64 * 512,
                        (64, 512),
                        (512, 1),
                        (0, 0),
                        (64, 512),
                        (1, 0),
                    )
                )
                kt = tl.load(
                    tl.make_block_ptr(
                        packed_ori_k_ptr,
                        (total_dst, 512),
                        (512, 1),
                        (w0, 0),
                        (128, 512),
                        (1, 0),
                    )
                )
                tl.store(
                    tl.make_block_ptr(
                        c0_sc + pid * 64 * 128,
                        (64, 128),
                        (128, 1),
                        (0, 0),
                        (64, 128),
                        (1, 0),
                    ),
                    tl.dot(qt, tl.trans(kt)),
                )
                tle_ascend.sync_block_set(
                    "cube",
                    "vector",
                    4,
                    tle_ascend.PIPE.PIPE_FIX,
                    tle_ascend.PIPE.PIPE_MTE2,
                )

            # Stage V0 (AIV, 32 heads/sub-core): exp2 softmax -> L2 ring buffer pr[pid, 64, 128] FP16.
            raw1 = pid + (step - 1) * NUM_WORKERS
            if step >= 1 and raw1 < T:
                t1 = _burst_tok(raw1, pid, NUM_WORKERS, T, TOKEN_BURST)
                vis1 = (
                    tl.where(
                        ok0 & (t1 >= first_q_start) & (t1 < first_q_end),
                        first_kv_len - first_q_end + t1 + 1,
                        0,
                    )
                    if SINGLE
                    else tl.load(kv_lens_ptr + t1)
                )
                val1 = offs_n >= tl.maximum(128 - vis1, 0)
                tle_ascend.sync_block_wait(
                    "cube",
                    "vector",
                    4,
                    tle_ascend.PIPE.PIPE_FIX,
                    tle_ascend.PIPE.PIPE_MTE2,
                )
                sc = tl.load(
                    v0_sc + pid * 64 * 128 + offs_hv[:, None] * 128 + offs_n[None, :]
                )
                tle_ascend.sync_block_set(
                    "vector",
                    "cube",
                    v0_fev,
                    tle_ascend.PIPE.PIPE_MTE3,
                    tle_ascend.PIPE.PIPE_MTE2,
                )
                sc = tl.where(val1[None, :], sc * scale_log2, -1e6)
                mx = tl.maximum(sk_v, tl.max(sc, axis=1))
                pr = tl.exp2(sc - mx[:, None])
                inv = cann_libdevice.reciprocal(tl.exp2(sk_v - mx) + tl.sum(pr, axis=1))
                tle_ascend.sync_block_wait(
                    "cube",
                    "vector",
                    v0_pev,
                    tle_ascend.PIPE.PIPE_FIX,
                    tle_ascend.PIPE.PIPE_MTE2,
                )
                tl.store(
                    v0_pr + pid * 64 * 128 + offs_hv[:, None] * 128 + offs_n[None, :],
                    (pr * inv[:, None]).to(tl.float16),
                )
                tle_ascend.sync_block_set(
                    "vector",
                    "cube",
                    5,
                    tle_ascend.PIPE.PIPE_MTE3,
                    tle_ascend.PIPE.PIPE_MTE2,
                )

            # Stage C1 (AIC): full-D=512 FP16 PV dot -> direct FixPipe to out_ptr.
            raw2 = pid + (step - 2) * NUM_WORKERS
            if step >= 2 and raw2 < T:
                t2 = _burst_tok(raw2, pid, NUM_WORKERS, T, TOKEN_BURST)
                t2_64 = t2.to(tl.int64)
                b2 = 0 if SINGLE else tl.load(cu_q_ptr + t2)
                w2 = 128 + t2 + (0 if SINGLE else 512 * b2)
                tle_ascend.sync_block_wait(
                    "vector",
                    "cube",
                    5,
                    tle_ascend.PIPE.PIPE_MTE3,
                    tle_ascend.PIPE.PIPE_MTE2,
                )
                pt = tl.load(
                    tl.make_block_ptr(
                        c1_pr + pid * 64 * 128,
                        (64, 128),
                        (128, 1),
                        (0, 0),
                        (64, 128),
                        (1, 0),
                    )
                )
                vt = tl.load(
                    tl.make_block_ptr(
                        packed_ori_v_ptr,
                        (total_dst, 512),
                        (512, 1),
                        (w2, 0),
                        (128, 512),
                        (1, 0),
                    )
                )
                tl.store(
                    tl.make_block_ptr(
                        out_ptr + t2_64 * 64 * 512,
                        (64, 512),
                        (512, 1),
                        (0, 0),
                        (64, 512),
                        (1, 0),
                    ),
                    tl.dot(pt, vt).to(out_ptr.dtype.element_ty),
                )
                tle_ascend.sync_block_set(
                    "cube",
                    "vector",
                    c1_pev,
                    tle_ascend.PIPE.PIPE_FIX,
                    tle_ascend.PIPE.PIPE_MTE2,
                )


@libentry()
@triton.jit(
    do_not_specialize=["scale", "T", "BATCH", "ORI_COLS", "CMP_COLS", "MAX_CMP"]
)
def _prefill_cfa_qk_softmax(
    ori_prob_ptr,
    cmp_prob_ptr,
    lse_ptr,
    q_ptr,
    packed_ok_ptr,
    packed_ck_ptr,
    sinks_ptr,
    cu_q_ptr,
    kv_lens_ptr,
    guard_ptr,
    scale,
    T,
    BATCH,
    ORI_COLS,
    CMP_COLS,
    MAX_CMP,
    SINGLE: tl.constexpr,
    CMP_N: tl.constexpr,
    D_BLOCK: tl.constexpr,
    TOKEN_BURST: tl.constexpr,
    USE_RECIP: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    GUARD_MODE: tl.constexpr,
):
    """Device-guarded dual-bucket (64/256) CFA QK + softmax with optional LSE writeout."""
    if (GUARD_MODE == 1 and tl.load(guard_ptr) > 64) or (
        GUARD_MODE == 2 and tl.load(guard_ptr) <= 64
    ):
        return
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    offs_h, offs_n = tl.arange(0, 64), tl.arange(0, 128)
    offs_cn, offs_d = tl.arange(0, CMP_N), tl.arange(0, D_BLOCK)
    total_dst = T + 512 * BATCH
    sink = tl.load(sinks_ptr + offs_h).to(tl.float32)
    if SINGLE:
        first_q_start, first_q_end, first_kv_len = (
            tl.load(cu_q_ptr),
            tl.load(cu_q_ptr + 1),
            tl.load(kv_lens_ptr),
        )
        ok0 = (
            (first_q_start >= 0)
            & (first_kv_len >= first_q_end - first_q_start)
            & (first_kv_len <= ORI_COLS * 128)
        )

    for raw_tok in tl.range(pid, T, n_progs, loop_unroll_factor=1):
        tok = _burst_tok(raw_tok, pid, n_progs, T, TOKEN_BURST)
        tok64 = tok.to(tl.int64)
        if SINGLE:
            b, win_start = 0, 128 + tok
            vis = tl.where(
                ok0 & (tok >= first_q_start) & (tok < first_q_end),
                first_kv_len - first_q_end + tok + 1,
                0,
            )
        else:
            b, vis = tl.load(cu_q_ptr + tok), tl.load(kv_lens_ptr + tok)
            win_start = 128 + tok + 512 * b
        valid_ori = offs_n >= tl.maximum(128 - vis, 0)
        ori_sc = tl.zeros((64, 128), dtype=tl.float32)
        for db in tl.range(0, 512, D_BLOCK):
            q_tile = tl.load(
                q_ptr + (tok64 * 64 + offs_h[:, None]) * 512 + db + offs_d[None, :]
            )
            k_tile = tl.load(
                tl.make_block_ptr(
                    packed_ok_ptr,
                    (total_dst, 512),
                    (512, 1),
                    (win_start, db),
                    (128, D_BLOCK),
                    (1, 0),
                )
            )
            ori_sc = tl.dot(q_tile, tl.trans(k_tile), acc=ori_sc)
        cmp_sc = tl.zeros((64, CMP_N), dtype=tl.float32)
        for db in tl.range(0, 512, D_BLOCK):
            q_tile = tl.load(
                q_ptr + (tok64 * 64 + offs_h[:, None]) * 512 + db + offs_d[None, :]
            )
            ck_tile = tl.load(
                tl.make_block_ptr(
                    packed_ck_ptr,
                    (BATCH * MAX_CMP, 512),
                    (512, 1),
                    (b * MAX_CMP, db),
                    (CMP_N, D_BLOCK),
                    (1, 0),
                )
            )
            cmp_sc = tl.dot(q_tile, tl.trans(ck_tile), acc=cmp_sc)
        ori_sc = tl.where(valid_ori[None, :], ori_sc * scale, -1e6)
        valid_cmp = offs_cn < tl.minimum(vis // 128, CMP_COLS * 128)
        cmp_sc = tl.where(valid_cmp[None, :], cmp_sc * scale, -1e6)
        mx = tl.maximum(
            sink, tl.maximum(tl.max(ori_sc, axis=1), tl.max(cmp_sc, axis=1))
        )
        ori_p = tl.where(valid_ori[None, :], tl.exp(ori_sc - mx[:, None]), 0.0)
        cmp_p = tl.where(valid_cmp[None, :], tl.exp(cmp_sc - mx[:, None]), 0.0)
        den = tl.exp(sink - mx) + tl.sum(ori_p, axis=1) + tl.sum(cmp_p, axis=1)
        inv_d = cann_libdevice.reciprocal(den) if USE_RECIP else (1.0 / den)
        tl.store(
            ori_prob_ptr + (tok64 * 64 + offs_h[:, None]) * 128 + offs_n[None, :],
            ori_p * inv_d[:, None],
        )
        tl.store(
            cmp_prob_ptr + (tok64 * 64 + offs_h[:, None]) * CMP_N + offs_cn[None, :],
            cmp_p * inv_d[:, None],
        )
        if WRITE_LSE:
            tl.store(lse_ptr + tok64 * 64 + offs_h, mx + tl.log(den))


@libentry()
@triton.jit(do_not_specialize=["T", "BATCH", "MAX_CMP"])
def _prefill_staged_pv(
    out_ptr,
    ori_prob_ptr,
    cmp_prob_ptr,
    packed_ov_ptr,
    packed_cv_ptr,
    cu_q_ptr,
    guard_ptr,
    T,
    BATCH,
    MAX_CMP,
    SINGLE: tl.constexpr,
    HAS_CMP: tl.constexpr,
    CMP_N: tl.constexpr,
    TOKEN_BURST: tl.constexpr,
    GUARD_MODE: tl.constexpr,
):
    """Pure-Cube D=512 PV matmul (straight-line 2x128 dots when CMP_N=256)."""
    if (GUARD_MODE == 1 and tl.load(guard_ptr) > 64) or (
        GUARD_MODE == 2 and tl.load(guard_ptr) <= 64
    ):
        return
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    total_dst = T + 512 * BATCH
    if HAS_CMP:
        offs_h, offs_n = tl.arange(0, 64), tl.arange(0, 128)
        if CMP_N <= 128:
            offs_cn = tl.arange(0, CMP_N)

    for raw_tok in tl.range(pid, T, n_progs, loop_unroll_factor=2):
        tok = _burst_tok(raw_tok, pid, n_progs, T, TOKEN_BURST)
        tok64 = tok.to(tl.int64)
        b = 0 if SINGLE else tl.load(cu_q_ptr + tok)
        win_start = 128 + tok + (0 if SINGLE else 512 * b)
        p_t = tl.load(
            tl.make_block_ptr(
                ori_prob_ptr + tok64 * 64 * 128,
                (64, 128),
                (128, 1),
                (0, 0),
                (64, 128),
                (1, 0),
            )
        )
        v_t = tl.load(
            tl.make_block_ptr(
                packed_ov_ptr,
                (total_dst, 512),
                (512, 1),
                (win_start, 0),
                (128, 512),
                (1, 0),
            )
        )
        out = tl.dot(p_t, v_t)
        if HAS_CMP:
            if CMP_N <= 128:
                cp = tl.load(
                    cmp_prob_ptr
                    + (tok64 * 64 + offs_h[:, None]) * CMP_N
                    + offs_cn[None, :]
                )
                cv = tl.load(
                    tl.make_block_ptr(
                        packed_cv_ptr,
                        (BATCH * MAX_CMP, 512),
                        (512, 1),
                        (b * MAX_CMP, 0),
                        (CMP_N, 512),
                        (1, 0),
                    )
                )
                out = tl.dot(cp, cv, acc=out)
            else:
                cp0 = tl.load(
                    cmp_prob_ptr
                    + (tok64 * 64 + offs_h[:, None]) * 256
                    + offs_n[None, :]
                )
                cv0 = tl.load(
                    tl.make_block_ptr(
                        packed_cv_ptr,
                        (BATCH * MAX_CMP, 512),
                        (512, 1),
                        (b * MAX_CMP, 0),
                        (128, 512),
                        (1, 0),
                    )
                )
                out = tl.dot(cp0, cv0, acc=out)
                cp1 = tl.load(
                    cmp_prob_ptr
                    + (tok64 * 64 + offs_h[:, None]) * 256
                    + 128
                    + offs_n[None, :]
                )
                cv1 = tl.load(
                    tl.make_block_ptr(
                        packed_cv_ptr,
                        (BATCH * MAX_CMP, 512),
                        (512, 1),
                        (b * MAX_CMP + 128, 0),
                        (128, 512),
                        (1, 0),
                    )
                )
                out = tl.dot(cp1, cv1, acc=out)
        tl.store(
            tl.make_block_ptr(
                out_ptr + tok64 * 64 * 512,
                (64, 512),
                (512, 1),
                (0, 0),
                (64, 512),
                (1, 0),
            ),
            out.to(out_ptr.dtype.element_ty),
        )


@libentry()
@triton.jit(
    do_not_specialize=["scale_log2", "T", "BATCH", "ORI_COLS", "CMP_COLS", "MAX_CMP"]
)
def _prefill_cfa_extra_kernel(
    q_ptr,
    packed_ck_ptr,
    packed_cv_ptr,
    cu_q_ptr,
    kv_lens_ptr,
    lse_ptr,
    out_ptr,
    max_c_ptr,
    scale_log2,
    T,
    BATCH,
    ORI_COLS,
    CMP_COLS,
    MAX_CMP,
    START_CMP: tl.constexpr,
    SINGLE: tl.constexpr,
):
    """64-head x 128-token split-D online-LSE pass for >32K CFA (skips immediately if <=START_CMP)."""
    if tl.load(max_c_ptr) <= START_CMP:
        return
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    offs_h, offs_n, offs_d = tl.arange(0, 64), tl.arange(0, 128), tl.arange(0, 256)
    if SINGLE:
        first_q_start, first_q_end, first_kv_len = (
            tl.load(cu_q_ptr),
            tl.load(cu_q_ptr + 1),
            tl.load(kv_lens_ptr),
        )
        ok0 = (
            (first_q_start >= 0)
            & (first_kv_len >= first_q_end - first_q_start)
            & (first_kv_len <= ORI_COLS * 128)
        )

    for tok in tl.range(pid, T, n_progs, loop_unroll_factor=1):
        tok64 = tok.to(tl.int64)
        if SINGLE:
            b, vis = 0, tl.where(
                ok0 & (tok >= first_q_start) & (tok < first_q_end),
                first_kv_len - first_q_end + tok + 1,
                0,
            )
        else:
            b, vis = tl.load(cu_q_ptr + tok), tl.load(kv_lens_ptr + tok)
        c_lim = tl.minimum(vis // 128, CMP_COLS * 128)
        if c_lim > START_CMP:
            rm = tl.load(lse_ptr + tok64 * 64 + offs_h) * 1.4426950408889634
            for cb in range(START_CMP, c_lim, 128):
                val = (cb + offs_n) < c_lim
                sc = tl.zeros((64, 128), dtype=tl.float32)
                for db in tl.static_range(0, 512, 256):
                    q_t = tl.load(
                        tl.make_block_ptr(
                            q_ptr + tok64 * 64 * 512,
                            (64, 512),
                            (512, 1),
                            (0, db),
                            (64, 256),
                            (1, 0),
                        )
                    )
                    k_t = tl.load(
                        tl.make_block_ptr(
                            packed_ck_ptr,
                            (BATCH * MAX_CMP, 512),
                            (512, 1),
                            (b * MAX_CMP + cb, db),
                            (128, 256),
                            (1, 0),
                        )
                    )
                    sc = tl.dot(q_t, tl.trans(k_t), acc=sc)
                sc = tl.where(val[None, :], sc * scale_log2, -1e9)
                nm = tl.maximum(rm, tl.max(sc, axis=1))
                p = tl.where(val[None, :], tl.exp2(sc - nm[:, None]), 0.0)
                al = tl.exp2(rm - nm)
                rs = al + tl.sum(p, axis=1)
                inv_rs = 1.0 / rs
                w_old = al * inv_rs
                p_fp16 = (p * inv_rs[:, None]).to(tl.float16)
                for db in tl.static_range(0, 512, 256):
                    v_t = tl.load(
                        tl.make_block_ptr(
                            packed_cv_ptr,
                            (BATCH * MAX_CMP, 512),
                            (512, 1),
                            (b * MAX_CMP + cb, db),
                            (128, 256),
                            (1, 0),
                        )
                    )
                    pv = tl.dot(p_fp16, v_t)
                    old = tl.load(
                        out_ptr
                        + (tok64 * 64 + offs_h[:, None]) * 512
                        + db
                        + offs_d[None, :]
                    ).to(tl.float32)
                    tl.store(
                        out_ptr
                        + (tok64 * 64 + offs_h[:, None]) * 512
                        + db
                        + offs_d[None, :],
                        (old * w_old[:, None] + pv).to(out_ptr.dtype.element_ty),
                    )
                rm = nm + tl.log2(rs)


# ---------------------------------------------------------------------------
# Regime 3: 64-token 4-bucket dispatch + 4-stage fused Ori+SCFA TLE pipeline
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["T", "BATCH", "ORI_COLS", "CMP_COLS"])
def _scfa_blk_classify_kernel(
    sp_idx_ptr,
    cu_q_ptr,
    kv_lens_ptr,
    blk_bkt_ptr,
    T,
    BATCH,
    ORI_COLS,
    CMP_COLS,
    SINGLE: tl.constexpr,
):
    """Classify each 64-token block into SP_LEN bucket 0 (<=64), 1 (<=128), 2 (<=256), or 3 (<=512)."""
    pid, n_progs = tl.program_id(0), tl.num_programs(0)
    n_blks = (T + 63) // 64
    offs_t = tl.arange(0, 16)
    offs_64, offs_128, offs_256 = (
        64 + tl.arange(0, 64),
        128 + tl.arange(0, 128),
        256 + tl.arange(0, 256),
    )
    if SINGLE:
        first_q_start, first_q_end, first_kv_len = (
            tl.load(cu_q_ptr),
            tl.load(cu_q_ptr + 1),
            tl.load(kv_lens_ptr),
        )
        ok0 = (
            (first_q_start >= 0)
            & (first_kv_len >= first_q_end - first_q_start)
            & (first_kv_len <= ORI_COLS * 128)
        )
    for blk in range(pid, n_blks, n_progs):
        bkt = tl.full((), 0, tl.int32)
        b_start = blk * 64
        for sub in range(0, 64, 16):
            toks = b_start + sub + offs_t
            in_r = toks < T
            if SINGLE:
                vis = tl.where(
                    in_r & ok0 & (toks >= first_q_start) & (toks < first_q_end),
                    first_kv_len - first_q_end + toks + 1,
                    0,
                )
            else:
                vis = tl.load(kv_lens_ptr + toks, mask=in_r, other=0)
            clim = tl.minimum(vis // 4, CMP_COLS * 128)
            if bkt < 3:
                s = tl.load(
                    sp_idx_ptr + toks[:, None].to(tl.int64) * 512 + offs_256[None, :],
                    mask=in_r[:, None],
                    other=-1,
                )
                if tl.max(((s >= 0) & (s < clim[:, None])).to(tl.int32)) != 0:
                    bkt = tl.full((), 3, tl.int32)
            if bkt < 2:
                s = tl.load(
                    sp_idx_ptr + toks[:, None].to(tl.int64) * 512 + offs_128[None, :],
                    mask=in_r[:, None],
                    other=-1,
                )
                if tl.max(((s >= 0) & (s < clim[:, None])).to(tl.int32)) != 0:
                    bkt = tl.full((), 2, tl.int32)
            if bkt < 1:
                s = tl.load(
                    sp_idx_ptr + toks[:, None].to(tl.int64) * 512 + offs_64[None, :],
                    mask=in_r[:, None],
                    other=-1,
                )
                if tl.max(((s >= 0) & (s < clim[:, None])).to(tl.int32)) != 0:
                    bkt = tl.full((), 1, tl.int32)
        tl.store(blk_bkt_ptr + blk, bkt.to(tl.int8))


@libentry()
@triton.jit(do_not_specialize=["n_blks"])
def _scfa_blk_compact_kernel(blk_bkt_ptr, blk_lists_ptr, blk_cnts_ptr, n_blks):
    """Compact 64-token block IDs into 4 per-bucket lists in deterministic order (zero atomics)."""
    pid = tl.program_id(0)
    c = tl.full((), 0, tl.int32)
    base = pid * n_blks
    for bi in range(0, n_blks):
        if tl.load(blk_bkt_ptr + bi) == pid:
            tl.store(blk_lists_ptr + base + c, bi)
            c += 1
    tl.store(blk_cnts_ptr + pid, c)


@libentry()
@triton.jit(
    do_not_specialize=["scale", "T", "BATCH", "ORI_COLS", "CMP_COLS", "MAX_CMP"]
)
def _scfa_tle_pipeline_kernel(
    q_ptr,
    packed_ori_v_ptr,
    cmp_src_ptr,
    sp_idx_ptr,
    cu_q_ptr,
    kv_lens_ptr,
    blk_list_ptr,
    blk_cnt_ptr,
    qf0,
    qf1,
    kv0,
    kv1,
    kv2,
    kv3,
    val0,
    val1,
    val2,
    val3,
    osc0,
    osc1,
    sc0,
    sc1,
    op0,
    op1,
    op2,
    op3,
    pr0,
    pr1,
    pr2,
    pr3,
    sinks_ptr,
    out_ptr,
    scale,
    T,
    BATCH,
    ORI_COLS,
    CMP_COLS,
    MAX_CMP,
    SRC_ROWS: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    SINGLE: tl.constexpr,
    SP_LEN: tl.constexpr,
    USE_BLK: tl.constexpr,
):
    """4-stage fused Ori+SCFA AIC/AIV TLE pipeline (SP_LEN=64/128/256/512, pure FP16 dots, zero oacc)."""
    if USE_BLK:
        n_b = tl.load(blk_cnt_ptr)
        if n_b <= 0:
            return
        n_toks = n_b * 64
    else:
        n_toks = T
    for ev in tl.static_range(0, 2):
        tle_ascend.sync_block_set(
            "vector", "cube", ev, tle_ascend.PIPE.PIPE_MTE3, tle_ascend.PIPE.PIPE_MTE2
        )
    for ev in tl.static_range(10, 16):
        tle_ascend.sync_block_set(
            "cube", "vector", ev, tle_ascend.PIPE.PIPE_FIX, tle_ascend.PIPE.PIPE_MTE2
        )

    pid, sub_vec = tl.program_id(0), tle_ascend.sub_vec_id()
    offs_h, offs_hv = tl.arange(0, 64), sub_vec * 32 + tl.arange(0, 32)
    V0_STEP: tl.constexpr = 64 if SP_LEN >= 128 else 32
    C1_STEP: tl.constexpr = 128 if SP_LEN >= 128 else 64
    offs_v0 = tl.arange(0, V0_STEP)
    offs_n64, offs_n128, offs_c1, offs_nsp = (
        tl.arange(0, 64),
        tl.arange(0, 128),
        tl.arange(0, C1_STEP),
        tl.arange(0, SP_LEN),
    )
    offs_d256, offs_d512 = tl.arange(0, 256), tl.arange(0, 512)
    total_dst = T + 512 * BATCH
    num_steps = (n_toks + NUM_WORKERS - 1) // NUM_WORKERS
    if SINGLE:
        first_q_start, first_q_end, first_kv_len = (
            tl.load(cu_q_ptr),
            tl.load(cu_q_ptr + 1),
            tl.load(kv_lens_ptr),
        )
        ok0 = (
            (first_q_start >= 0)
            & (first_kv_len >= first_q_end - first_q_start)
            & (first_kv_len <= ORI_COLS * 128)
        )
    sk_v = tl.load(sinks_ptr + offs_hv).to(tl.float32)

    for group in tl.range(0, (num_steps + 6) // 4):
        for lane in tl.static_range(0, 4):
            step = group * 4 + lane
            if lane == 0:
                pk_q, pk_qev, pk_kv, pk_v, pk_ev = qf0, 14, kv0, val0, 10
                qk_q, qk_qev, qk_kv, qk_osc, qk_sc, qk_fev = qf1, 15, kv3, osc1, sc1, 1
                v1_osc, v1_sc, v1_v, v1_op, v1_p, v1_fev = osc0, sc0, val2, op2, pr2, 0
                c2_op, c2_p, c2_kv, c2_kev = op1, pr1, kv1, 11
            elif lane == 1:
                pk_q, pk_qev, pk_kv, pk_v, pk_ev = qf1, 15, kv1, val1, 11
                qk_q, qk_qev, qk_kv, qk_osc, qk_sc, qk_fev = qf0, 14, kv0, osc0, sc0, 0
                v1_osc, v1_sc, v1_v, v1_op, v1_p, v1_fev = osc1, sc1, val3, op3, pr3, 1
                c2_op, c2_p, c2_kv, c2_kev = op2, pr2, kv2, 12
            elif lane == 2:
                pk_q, pk_qev, pk_kv, pk_v, pk_ev = qf0, 14, kv2, val2, 12
                qk_q, qk_qev, qk_kv, qk_osc, qk_sc, qk_fev = qf1, 15, kv1, osc1, sc1, 1
                v1_osc, v1_sc, v1_v, v1_op, v1_p, v1_fev = osc0, sc0, val0, op0, pr0, 0
                c2_op, c2_p, c2_kv, c2_kev = op3, pr3, kv3, 13
            else:
                pk_q, pk_qev, pk_kv, pk_v, pk_ev = qf1, 15, kv3, val3, 13
                qk_q, qk_qev, qk_kv, qk_osc, qk_sc, qk_fev = qf0, 14, kv2, osc0, sc0, 0
                v1_osc, v1_sc, v1_v, v1_op, v1_p, v1_fev = osc1, sc1, val1, op1, pr1, 1
                c2_op, c2_p, c2_kv, c2_kev = op0, pr0, kv0, 10

            # Stage V0 (AIV): split-D=256 Q->FP16 cast into L2 ring buffer + conflict-free SIMD sparse gather.
            idx0 = pid + step * NUM_WORKERS
            if idx0 < n_toks:
                q0 = (
                    (tl.load(blk_list_ptr + (idx0 >> 6)) * 64 + (idx0 & 63))
                    if USE_BLK
                    else idx0
                )
                if q0 < T:
                    q0_64 = q0.to(tl.int64)
                    tle_ascend.sync_block_wait(
                        "cube",
                        "vector",
                        pk_ev,
                        tle_ascend.PIPE.PIPE_FIX,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )
                    tle_ascend.sync_block_wait(
                        "cube",
                        "vector",
                        pk_qev,
                        tle_ascend.PIPE.PIPE_FIX,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )
                    for db in tl.static_range(0, 512, 256):
                        qv = tl.load(
                            q_ptr
                            + (q0_64 * 64 + offs_hv[:, None]) * 512
                            + db
                            + offs_d256[None, :]
                        ).to(tl.float16)
                        tl.store(
                            pk_q
                            + (pid * 64 + offs_hv[:, None]) * 512
                            + db
                            + offs_d256[None, :],
                            qv,
                        )
                    if SINGLE:
                        b0, vis0 = 0, tl.where(
                            ok0 & (q0 >= first_q_start) & (q0 < first_q_end),
                            first_kv_len - first_q_end + q0 + 1,
                            0,
                        )
                    else:
                        b0, vis0 = tl.load(cu_q_ptr + q0), tl.load(kv_lens_ptr + q0)
                    cmp_lim = tl.minimum(vis0 // 4, CMP_COLS * 128)
                    b_off = 0 if SINGLE else b0 * MAX_CMP
                    for pbase in range(0, SP_LEN, V0_STEP * 2):
                        tid = pbase + sub_vec * V0_STEP + offs_v0
                        sidx = tl.load(sp_idx_ptr + q0_64 * 512 + tid)
                        val = (sidx >= 0) & (sidx < cmp_lim)
                        kv = cann_ext.index_select_simd(
                            cmp_src_ptr,
                            dim=0,
                            index=tl.where(
                                val, sidx + b_off, (SRC_ROWS - 64) + offs_v0
                            ),
                            src_shape=[SRC_ROWS, 512],
                            src_offset=[-1, 0],
                            read_shape=[-1, 512],
                        )
                        tl.store(
                            pk_kv
                            + pid * SP_LEN * 512
                            + tid[:, None] * 512
                            + offs_d512[None, :],
                            kv,
                        )
                        tl.store(pk_v + pid * SP_LEN + tid, val)
                    tle_ascend.sync_block_set(
                        "vector",
                        "cube",
                        6,
                        tle_ascend.PIPE.PIPE_MTE3,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )

            # Stage C1 (AIC): Pin FP16 Q[64, 512] in L1 once -> ori [64, 128] + sparse [64, SP_LEN] QK dots.
            idx1 = pid + (step - 1) * NUM_WORKERS
            if step >= 1 and idx1 < n_toks:
                q1 = (
                    (tl.load(blk_list_ptr + (idx1 >> 6)) * 64 + (idx1 & 63))
                    if USE_BLK
                    else idx1
                )
                if q1 < T:
                    b1 = 0 if SINGLE else tl.load(cu_q_ptr + q1)
                    win1 = 128 + q1 + (0 if SINGLE else 512 * b1)
                    tle_ascend.sync_block_wait(
                        "vector",
                        "cube",
                        qk_fev,
                        tle_ascend.PIPE.PIPE_MTE3,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )
                    tle_ascend.sync_block_wait(
                        "vector",
                        "cube",
                        6,
                        tle_ascend.PIPE.PIPE_MTE3,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )
                    q_lo = bl.to_buffer(
                        tl.load(
                            qk_q
                            + (pid * 64 + offs_h[:, None]) * 512
                            + offs_d256[None, :]
                        ),
                        tle_ascend.L1,
                    )
                    q_hi = bl.to_buffer(
                        tl.load(
                            qk_q
                            + (pid * 64 + offs_h[:, None]) * 512
                            + 256
                            + offs_d256[None, :]
                        ),
                        tle_ascend.L1,
                    )
                    osc = tl.zeros((64, 128), tl.float32)
                    oko0 = tl.load(
                        tl.make_block_ptr(
                            packed_ori_v_ptr,
                            (total_dst, 512),
                            (512, 1),
                            (win1, 0),
                            (128, 256),
                            (1, 0),
                        )
                    )
                    osc = tl.dot(
                        bl.to_tensor(q_lo, writable=False), tl.trans(oko0), acc=osc
                    )
                    oko1 = tl.load(
                        tl.make_block_ptr(
                            packed_ori_v_ptr,
                            (total_dst, 512),
                            (512, 1),
                            (win1, 256),
                            (128, 256),
                            (1, 0),
                        )
                    )
                    osc = tl.dot(
                        bl.to_tensor(q_hi, writable=False), tl.trans(oko1), acc=osc
                    )
                    tl.store(
                        qk_osc
                        + pid * 64 * 128
                        + offs_h[:, None] * 128
                        + offs_n128[None, :],
                        osc,
                    )
                    for nb in range(0, SP_LEN, C1_STEP):
                        sc = tl.zeros((64, C1_STEP), tl.float32)
                        k0 = tl.load(
                            qk_kv
                            + pid * SP_LEN * 512
                            + (nb + offs_c1[:, None]) * 512
                            + offs_d256[None, :]
                        )
                        sc = tl.dot(
                            bl.to_tensor(q_lo, writable=False), tl.trans(k0), acc=sc
                        )
                        k1 = tl.load(
                            qk_kv
                            + pid * SP_LEN * 512
                            + (nb + offs_c1[:, None]) * 512
                            + 256
                            + offs_d256[None, :]
                        )
                        sc = tl.dot(
                            bl.to_tensor(q_hi, writable=False), tl.trans(k1), acc=sc
                        )
                        tl.store(
                            qk_sc
                            + pid * 64 * SP_LEN
                            + offs_h[:, None] * SP_LEN
                            + nb
                            + offs_c1[None, :],
                            sc,
                        )
                    tle_ascend.sync_block_set(
                        "cube",
                        "vector",
                        7,
                        tle_ascend.PIPE.PIPE_FIX,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )
                    tle_ascend.sync_block_set(
                        "cube",
                        "vector",
                        qk_qev,
                        tle_ascend.PIPE.PIPE_FIX,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )

            # Stage V1 (AIV, 32 heads per sub-core): Joint normalized softmax over (sink, ori[128], cmp[SP_LEN]).
            idx2 = pid + (step - 2) * NUM_WORKERS
            if step >= 2 and idx2 < n_toks:
                q2 = (
                    (tl.load(blk_list_ptr + (idx2 >> 6)) * 64 + (idx2 & 63))
                    if USE_BLK
                    else idx2
                )
                if q2 < T:
                    if SINGLE:
                        vis2 = tl.where(
                            ok0 & (q2 >= first_q_start) & (q2 < first_q_end),
                            first_kv_len - first_q_end + q2 + 1,
                            0,
                        )
                    else:
                        vis2 = tl.load(kv_lens_ptr + q2)
                    val_ori = offs_n128 >= tl.maximum(128 - vis2, 0)
                    tle_ascend.sync_block_wait(
                        "cube",
                        "vector",
                        7,
                        tle_ascend.PIPE.PIPE_FIX,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )
                    osc = tl.load(
                        v1_osc
                        + pid * 64 * 128
                        + offs_hv[:, None] * 128
                        + offs_n128[None, :]
                    ).to(tl.float32)
                    osc = tl.where(val_ori[None, :], osc * scale, -1e6)
                    rm_o = tl.max(osc, axis=1)
                    op_u = tl.where(
                        val_ori[None, :],
                        tl.exp2((osc - rm_o[:, None]) * 1.4426950408889634),
                        0.0,
                    )
                    sum_o = tl.sum(op_u, axis=1)
                    sc = tl.load(
                        v1_sc
                        + pid * 64 * SP_LEN
                        + offs_hv[:, None] * SP_LEN
                        + offs_nsp[None, :]
                    ).to(tl.float32)
                    val_sp = tl.load(v1_v + pid * SP_LEN + offs_nsp) != 0
                    sc = tl.where(val_sp[None, :], sc * scale, -1e6)
                    rm = tl.maximum(sk_v, tl.maximum(rm_o, tl.max(sc, axis=1)))
                    pr = tl.where(
                        val_sp[None, :],
                        tl.exp2((sc - rm[:, None]) * 1.4426950408889634),
                        0.0,
                    )
                    al_o = tl.where(
                        rm_o > -9e5, tl.exp2((rm_o - rm) * 1.4426950408889634), 0.0
                    )
                    den = (
                        tl.exp2((sk_v - rm) * 1.4426950408889634)
                        + sum_o * al_o
                        + tl.sum(pr, axis=1)
                    )
                    inv_d = 1.0 / den
                    tl.store(
                        v1_p
                        + pid * 64 * SP_LEN
                        + offs_hv[:, None] * SP_LEN
                        + offs_nsp[None, :],
                        (pr * inv_d[:, None]).to(tl.float16),
                    )
                    tl.store(
                        v1_op
                        + pid * 64 * 128
                        + offs_hv[:, None] * 128
                        + offs_n128[None, :],
                        (op_u * (al_o * inv_d)[:, None]).to(tl.float16),
                    )
                    tle_ascend.sync_block_set(
                        "vector",
                        "cube",
                        v1_fev,
                        tle_ascend.PIPE.PIPE_MTE3,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )
                    tle_ascend.sync_block_set(
                        "vector",
                        "cube",
                        8,
                        tle_ascend.PIPE.PIPE_MTE3,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )

            # Stage C2 (AIC): Direct fused FP16 PV (ori[128] + sparse[SP_LEN]) -> out_ptr (eliminates Stage V2 & oacc).
            idx3 = pid + (step - 3) * NUM_WORKERS
            if step >= 3 and idx3 < n_toks:
                q3 = (
                    (tl.load(blk_list_ptr + (idx3 >> 6)) * 64 + (idx3 & 63))
                    if USE_BLK
                    else idx3
                )
                if q3 < T:
                    q3_64 = q3.to(tl.int64)
                    b3 = 0 if SINGLE else tl.load(cu_q_ptr + q3)
                    win3 = 128 + q3 + (0 if SINGLE else 512 * b3)
                    tle_ascend.sync_block_wait(
                        "vector",
                        "cube",
                        8,
                        tle_ascend.PIPE.PIPE_MTE3,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )
                    op_t = tl.load(
                        c2_op
                        + pid * 64 * 128
                        + offs_h[:, None] * 128
                        + offs_n128[None, :]
                    )
                    ov_t = tl.load(
                        tl.make_block_ptr(
                            packed_ori_v_ptr,
                            (total_dst, 512),
                            (512, 1),
                            (win3, 0),
                            (128, 512),
                            (1, 0),
                        )
                    )
                    acc = tl.dot(op_t, ov_t)
                    for nb in range(0, SP_LEN, 64):
                        p = tl.load(
                            c2_p
                            + pid * 64 * SP_LEN
                            + offs_h[:, None] * SP_LEN
                            + nb
                            + offs_n64[None, :]
                        )
                        v = tl.load(
                            c2_kv
                            + pid * SP_LEN * 512
                            + (nb + offs_n64[:, None]) * 512
                            + offs_d512[None, :]
                        )
                        acc = tl.dot(p, v, acc=acc)
                    tl.store(
                        out_ptr
                        + (q3_64 * 64 + offs_h[:, None]) * 512
                        + offs_d512[None, :],
                        acc,
                    )
                    tle_ascend.sync_block_set(
                        "cube",
                        "vector",
                        c2_kev,
                        tle_ascend.PIPE.PIPE_FIX,
                        tle_ascend.PIPE.PIPE_MTE2,
                    )


# ---------------------------------------------------------------------------
# Input validation & unified public entrypoint
# ---------------------------------------------------------------------------


def _present(tensor: Optional[torch.Tensor]) -> bool:
    return tensor is not None and tensor.numel() != 0


def _check_tensor(
    name: str, t: Optional[torch.Tensor], dev: torch.device, dt: torch.dtype, nd: int
) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if t.device != dev:
        raise ValueError(f"{name} must be on the same device as Q.")
    if not t.is_contiguous():
        raise NotImplementedError(
            f"{name} must be contiguous; no implicit copy is performed."
        )
    if t.dtype != dt:
        raise TypeError(f"{name} must have dtype {dt}, got {t.dtype}.")
    if t.ndim != nd:
        raise ValueError(f"{name} must be rank-{nd}, got rank-{t.ndim}.")
    return t


def _validate_host_metadata(
    total_q: int,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    ori_kv: torch.Tensor,
    ori_tbl: torch.Tensor,
    cmp_kv: Optional[torch.Tensor],
    cmp_tbl: Optional[torch.Tensor],
    cmp_ratio: int,
) -> None:
    """Validate eager host-mode metadata tensors on CPU (skipped during NPUGraph capture)."""
    cu_cpu = cu_q.detach().cpu().tolist()
    if int(cu_cpu[0]) != 0:
        raise ValueError("cu_seqlens_q must start at 0.")
    if any(right < left for left, right in zip(cu_cpu, cu_cpu[1:])):
        raise ValueError("cu_seqlens_q must be monotonically non-decreasing.")
    if any(length < 0 or length > total_q for length in cu_cpu):
        raise ValueError(f"cu_seqlens_q values must be within [0, {total_q}].")
    if int(cu_cpu[-1]) != total_q:
        raise ValueError(f"cu_seqlens_q[-1] must equal q.shape[0] ({total_q}).")

    ori_page_count = int(ori_kv.shape[0])
    ori_page_ids = ori_tbl.detach().cpu().reshape(-1).tolist()
    if any(page < 0 or page >= ori_page_count for page in ori_page_ids):
        raise ValueError(
            f"ori_block_table contains a physical page id outside [0, {ori_page_count})."
        )

    kv_lens_cpu = kv_lens.detach().cpu().tolist()
    if any(length < 0 for length in kv_lens_cpu):
        raise ValueError("seqused_kv values must be non-negative.")
    ori_capacity = int(ori_tbl.shape[1]) * int(ori_kv.shape[1])
    if any(length > ori_capacity for length in kv_lens_cpu):
        raise ValueError(
            f"seqused_kv exceeds ori_block_table capacity ({ori_capacity})."
        )

    if cmp_kv is not None and cmp_tbl is not None:
        if cmp_ratio not in (4, 128):
            raise ValueError(
                f"cmp_ratio must be 4 or 128 when cmp_kv is provided, got {cmp_ratio}."
            )
        cmp_page_count = int(cmp_kv.shape[0])
        cmp_page_ids = cmp_tbl.detach().cpu().reshape(-1).tolist()
        if any(page < 0 or page >= cmp_page_count for page in cmp_page_ids):
            raise ValueError(
                f"cmp_block_table contains a physical page id outside [0, {cmp_page_count})."
            )
        cmp_capacity = int(cmp_tbl.shape[1]) * int(cmp_kv.shape[1])
        if any((length // int(cmp_ratio)) > cmp_capacity for length in kv_lens_cpu):
            raise ValueError(
                f"compressed KV length exceeds cmp_block_table capacity ({cmp_capacity})."
            )


def sparse_attn_sharedkv(
    q: torch.Tensor,
    *,
    ori_kv: Optional[torch.Tensor] = None,
    cmp_kv: Optional[torch.Tensor] = None,
    ori_sparse_indices: Optional[torch.Tensor] = None,
    cmp_sparse_indices: Optional[torch.Tensor] = None,
    ori_block_table: Optional[torch.Tensor] = None,
    cmp_block_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_ori_kv: Optional[torch.Tensor] = None,
    cu_seqlens_cmp_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    metadata: object = None,
    softmax_scale: float = 0.0,
    cmp_ratio: int = 0,
    ori_mask_mode: int = 4,
    cmp_mask_mode: int = 3,
    ori_win_left: int = 127,
    ori_win_right: int = 0,
    layout_q: str = "TND",
    layout_kv: str = "PA_ND",
    return_softmax_lse: bool = False,
    host_q_lens: Optional[Sequence[int]] = None,
    host_kv_lens: Optional[Sequence[int]] = None,
    max_model_len: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (attention, empty_lse) for TND Q and paged shared KV on Ascend NPU."""
    logger.debug("GEMS_ASCEND SPARSE_ATTN_SHAREDKV")
    version = sparse_attn_sharedkv_version()
    use_tle = version != "v0"
    for cond, err, msg in (
        (
            q.device.type != "npu",
            NotImplementedError,
            "SparseAttnSharedKV is implemented only for Ascend NPU.",
        ),
        (
            q.dtype not in (torch.float16, torch.bfloat16),
            TypeError,
            "Q must be FP16 or BF16.",
        ),
        (
            q.ndim != 3 or tuple(q.shape[1:]) != (64, 512),
            ValueError,
            "Q must have shape [T, 64, 512].",
        ),
        (
            return_softmax_lse,
            NotImplementedError,
            "SparseAttnSharedKV does not return softmax LSE.",
        ),
        (
            layout_q != "TND" or layout_kv != "PA_ND",
            NotImplementedError,
            "SparseAttnSharedKV requires TND Q and PA_ND KV.",
        ),
        (
            (ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right)
            != (4, 3, 127, 0),
            NotImplementedError,
            "Only mask (4, 3) and window [127, 0] supported.",
        ),
        (
            any(
                _present(t)
                for t in (
                    ori_sparse_indices,
                    cu_seqlens_ori_kv,
                    cu_seqlens_cmp_kv,
                    seqused_q,
                )
            ),
            NotImplementedError,
            "Extra metadata unsupported.",
        ),
        (
            (host_q_lens is None) != (host_kv_lens is None),
            ValueError,
            "host_q_lens and host_kv_lens must be provided together.",
        ),
        (
            max_model_len is not None and max_model_len <= 0,
            ValueError,
            "max_model_len must be positive.",
        ),
    ):
        if cond:
            raise err(msg)
    if use_tle:
        _ensure_ascend_tle()

    dev, dt = q.device, q.dtype
    _check_tensor("q", q, dev, dt, 3)
    ori_kv = _check_tensor("ori_kv", ori_kv, dev, dt, 4)
    ori_tbl = _check_tensor("ori_block_table", ori_block_table, dev, torch.int32, 2)
    cu_q = _check_tensor("cu_seqlens_q", cu_seqlens_q, dev, torch.int32, 1)
    kv_lens = _check_tensor("seqused_kv", seqused_kv, dev, torch.int32, 1)
    sinks = _check_tensor("sinks", sinks, dev, torch.float32, 1)
    T, B = q.shape[0], cu_q.numel() - 1
    if tuple(ori_kv.shape[1:]) != (128, 1, 512) or sinks.shape != (64,):
        raise ValueError("ori_kv must be [P, 128, 1, 512] and sinks [64].")
    if B < 1 or kv_lens.numel() != B or ori_tbl.shape[0] != B:
        raise ValueError(
            "Batch dimensions of cu_seqlens_q, seqused_kv and ori_block_table must agree."
        )
    ql: tuple[int, ...] | None = None
    kl: tuple[int, ...] | None = None
    if host_q_lens is not None:
        ql = tuple(int(n) for n in host_q_lens)
        kl = tuple(int(n) for n in host_kv_lens)
        if (
            len(ql) != B
            or len(kl) != B
            or any(n < 0 for n in ql)
            or sum(ql) > T
            or any(k < n for n, k in zip(ql, kl))
        ):
            raise ValueError("Host Q/KV lengths are invalid for the given tensors.")
        if any(k > ori_tbl.shape[1] * 128 for k in kl):
            raise ValueError("Host KV length exceeds ori_block_table capacity.")

    capturing = bool(getattr(torch.npu, "is_current_stream_capturing", lambda: False)())

    # Resolve attention mode: 0 = SWA, 1 = CFA (ratio 128), 2 = SCFA (ratio 4 + 512 sparse indices).
    max_cmp_slots = 0
    if not _present(cmp_kv):
        if (
            _present(cmp_sparse_indices)
            or _present(cmp_block_table)
            or cmp_ratio not in (0, 1)
        ):
            raise ValueError(
                "SWA requires cmp_ratio in (0, 1) and no compressed inputs."
            )
        if not capturing and host_q_lens is not None:
            _validate_host_metadata(
                T, cu_q, kv_lens, ori_kv, ori_tbl, None, None, cmp_ratio
            )
        mode, ratio, cmp_kv_t, cmp_tbl_t, sp_idx_t = 0, 1, ori_kv, ori_tbl, ori_tbl
    else:
        cmp_kv_t = _check_tensor("cmp_kv", cmp_kv, dev, dt, 4)
        cmp_tbl_t = _check_tensor(
            "cmp_block_table", cmp_block_table, dev, torch.int32, 2
        )
        if tuple(cmp_kv_t.shape[1:]) != (128, 1, 512) or cmp_tbl_t.shape[0] != B:
            raise ValueError(
                "cmp_kv and cmp_block_table must match ori_kv layout and batch size."
            )
        if not capturing and host_q_lens is not None:
            _validate_host_metadata(
                T, cu_q, kv_lens, ori_kv, ori_tbl, cmp_kv_t, cmp_tbl_t, cmp_ratio
            )
        if _present(cmp_sparse_indices) or (T == 0 and cmp_sparse_indices is not None):
            sp_idx_t = _check_tensor(
                "cmp_sparse_indices", cmp_sparse_indices, dev, torch.int32, 3
            )
            if cmp_ratio != 4 or tuple(sp_idx_t.shape) != (T, 1, 512):
                raise ValueError(
                    "SCFA requires cmp_ratio=4 and cmp_sparse_indices [T, 1, 512]."
                )
            mode, ratio, max_cmp_slots = 2, 4, 512
        else:
            if cmp_ratio != 128:
                raise ValueError("CFA requires cmp_ratio=128.")
            mode, ratio, sp_idx_t = 1, 128, cmp_tbl_t
            max_cmp_slots = min(ori_tbl.shape[1], cmp_tbl_t.shape[1] * 128)
        if kl is not None and any((k // ratio) > cmp_tbl_t.shape[1] * 128 for k in kl):
            raise ValueError(
                "Host compressed KV length exceeds cmp_block_table capacity."
            )

    scale = 512**-0.5 if softmax_scale in (None, 0, 0.0) else float(softmax_scale)
    if not math.isfinite(scale):
        raise ValueError("softmax_scale must be finite.")
    out = torch.empty_like(q)
    empty_lse = torch.empty((0,), dtype=torch.float32, device=dev)
    if T == 0:
        return out, empty_lse

    n_cube, n_vec, single = get_num_cores("cube"), get_num_cores("vector"), B == 1
    max_slots = triton.cdiv(128 + max_cmp_slots, 128) * 128
    max_cmp_scfa = cmp_tbl_t.shape[1] * 128

    # Regime 1: Small-Q decode (all modes) & pure-Triton v0 / huge-batch SCFA chunked prefill.
    use_chunked_compact = (T <= 32 and T * max_slots <= 32768) or (
        mode == 2 and (not use_tle or B * max_cmp_scfa > 262144)
    )
    if use_chunked_compact:
        chunk = min(T, max(1, min(128, 81920 // max_slots)) if T > 32 else T)
        compact_kv_dt = torch.float16 if T > 32 else dt
        compact_kv = torch.empty(
            (chunk, max_slots, 512), dtype=compact_kv_dt, device=dev
        )
        slot_valid = torch.empty((chunk, max_slots), dtype=torch.int8, device=dev)
        actual_slots = torch.empty((chunk,), dtype=torch.int32, device=dev)
        use_simd = use_tle and compact_kv_dt == dt
        ori_rows = ori_kv.shape[0] * 128 if use_simd else 1
        cmp_rows = cmp_kv_t.shape[0] * 128 if use_simd else 1
        for row_start in range(0, T, chunk):
            chunk_rows = min(chunk, T - row_start)
            pack_block_n = (
                64
                if (use_simd and mode == 2)
                else (16 if (chunk_rows <= 4 or compact_kv_dt != dt) else 32)
            )
            _decode_pack_kv_kernel[
                (min(n_vec, chunk_rows * (max_slots // pack_block_n)),)
            ](
                ori_kv,
                cmp_kv_t,
                ori_tbl,
                cmp_tbl_t,
                sp_idx_t,
                cu_q,
                kv_lens,
                compact_kv,
                slot_valid,
                actual_slots,
                row_start,
                chunk_rows,
                B,
                ori_tbl.shape[1],
                ori_kv.shape[0],
                cmp_tbl_t.shape[1],
                cmp_kv_t.shape[0],
                max_slots,
                single,
                mode,
                ratio,
                pack_block_n,
                use_simd,
                ori_rows,
                cmp_rows,
                **(_MB_NO_UF_OPTS if use_simd else {}),
            )
            use_bn256 = mode == 2 and max_slots == 640
            if chunk_rows * 4 <= n_cube:
                _decode_attn_kernel[(min(n_cube, chunk_rows * 4),)](
                    q,
                    compact_kv,
                    slot_valid,
                    actual_slots,
                    sinks,
                    out,
                    scale * math.log2(math.e),
                    row_start,
                    chunk_rows,
                    max_slots,
                    16,
                    use_bn256,
                    **(_MB_UF_OPTS if use_bn256 else _MB_NO_UF_OPTS),
                )
            elif chunk_rows * 2 <= n_cube:
                _decode_attn_kernel[(min(n_cube, chunk_rows * 2),)](
                    q,
                    compact_kv,
                    slot_valid,
                    actual_slots,
                    sinks,
                    out,
                    scale * math.log2(math.e),
                    row_start,
                    chunk_rows,
                    max_slots,
                    32,
                    use_bn256,
                    **(_MB_UF_OPTS if use_bn256 else _MB_NO_UF_OPTS),
                )
            else:
                fast_bn = (
                    128
                    if mode == 0
                    else (
                        256
                        if (mode == 1 and max_slots >= 256)
                        else (128 if mode == 1 else 0)
                    )
                )
                _decode_attn_hb64_kernel[(min(n_cube, chunk_rows),)](
                    q,
                    compact_kv,
                    slot_valid,
                    actual_slots,
                    sinks,
                    out,
                    scale * math.log2(math.e),
                    row_start,
                    chunk_rows,
                    max_slots,
                    fast_bn,
                    **_MB_UF_OPTS,
                )
        return out, empty_lse

    # Shared Regime 2/3 Step 1: 40-core fused multi-batch meta + race-free zero-fill ori KV pack.
    meta_b = cu_q if single else torch.empty((T,), dtype=torch.int32, device=dev)
    meta_vis = kv_lens if single else torch.empty((T,), dtype=torch.int32, device=dev)
    need_ori_k = mode != 2
    packed_ori_k = (
        torch.empty((T + 512 * B, 512), dtype=dt, device=dev) if need_ori_k else q
    )
    packed_ori_v = torch.empty((T + 512 * B, 512), dtype=torch.float16, device=dev)
    _pack_ori_exact_kernel[(n_vec,)](
        ori_kv,
        ori_tbl,
        cu_q,
        kv_lens,
        packed_ori_k,
        packed_ori_v,
        meta_b,
        meta_vis,
        T,
        B,
        ori_tbl.shape[1],
        ori_kv.shape[0],
        single,
        need_ori_k,
        True,
        **_MB_NO_UF_OPTS,
    )

    # Regime 2: Generalized staged SWA & CFA prefill (+ multi-batch SWA TLE & dual-bucket CFA).
    if mode != 2:
        has_cmp = mode == 1
        if not has_cmp:
            if use_tle and (not single) and T >= n_cube * 32:
                sc_ring = [
                    torch.empty((n_cube, 64, 128), dtype=torch.float32, device=dev)
                    for _ in range(2)
                ]
                pr_ring = [
                    torch.empty((n_cube, 64, 128), dtype=torch.float16, device=dev)
                    for _ in range(2)
                ]
                swa_opts = (
                    dict(_SCFA_PIPE_OPTS, enable_reduce_sum_strength=True)
                    if version == "v2"
                    else _SCFA_PIPE_OPTS
                )
                _prefill_swa_tle_kernel[(n_cube,)](
                    q,
                    packed_ori_k,
                    packed_ori_v,
                    meta_b,
                    meta_vis,
                    *sc_ring,
                    *pr_ring,
                    sinks,
                    out,
                    scale * math.log2(math.e),
                    T,
                    B,
                    ori_tbl.shape[1],
                    n_cube,
                    False,
                    32,
                    **swa_opts,
                )
                return out, empty_lse
            ori_probs = torch.empty((T, 64, 128), dtype=torch.float16, device=dev)
            tb_qk = 32 if T >= n_cube * 32 else max(1, T // n_cube)
            tb_pv = 64 if T >= n_cube * 256 else tb_qk
            _prefill_swa_qk_kernel[(n_cube,)](
                ori_probs,
                q,
                packed_ori_k,
                sinks,
                meta_b,
                meta_vis,
                scale * math.log2(math.e),
                T,
                B,
                ori_tbl.shape[1],
                single,
                tb_qk,
                use_tle,
                **_QK_OPTS,
            )
            _prefill_staged_pv[(n_cube,)](
                out,
                ori_probs,
                ori_probs,
                packed_ori_v,
                packed_ori_v,
                meta_b,
                cu_q,
                T,
                B,
                128,
                single,
                False,
                64,
                tb_pv,
                0,
                **_STAGE_OPTS,
            )
            return out, empty_lse

        ori_probs = torch.empty((T, 64, 128), dtype=torch.float16, device=dev)

        tb_qk = 16 if T >= n_cube * 16 else max(1, T // n_cube)
        max_cprob_slots = _CFA_CPROB_BUDGET_BYTES // max(T * 64 * 2, 1)
        if max_cmp_slots <= 64 or max_cprob_slots < 128:
            cmp_bucket_slots = 64
        elif max_cmp_slots <= 128 or max_cprob_slots < 256:
            cmp_bucket_slots = 128
        else:
            cmp_bucket_slots = 256
        use_dual_bucket = cmp_bucket_slots > 64
        has_extra = max_cmp_slots > cmp_bucket_slots
        max_cmp = triton.cdiv(max(max_cmp_slots, cmp_bucket_slots), 128) * 128
        device_max_cmp_len = (
            torch.empty((1,), dtype=torch.int32, device=dev)
            if (use_dual_bucket or has_extra)
            else cu_q
        )
        packed_cmp_k = torch.zeros((B * max_cmp, 512), dtype=dt, device=dev)
        packed_cmp_v = torch.zeros((B * max_cmp, 512), dtype=torch.float16, device=dev)
        cmp_probs = torch.empty(
            (T, 64, cmp_bucket_slots), dtype=torch.float16, device=dev
        )
        run_lse = (
            torch.empty((T, 64), dtype=torch.float32, device=dev)
            if has_extra
            else sinks
        )
        _pack_cmp_pages_kernel[(n_cube,)](
            cmp_kv_t,
            cmp_tbl_t,
            kv_lens,
            packed_cmp_k,
            packed_cmp_v,
            device_max_cmp_len,
            B,
            cmp_tbl_t.shape[1],
            cmp_kv_t.shape[0],
            max_cmp,
            128,
            single,
            True,
            True,
            1 if (use_dual_bucket or has_extra) else 0,
            128,
            **_NO_UF_OPTS,
        )
        if use_dual_bucket:
            cmp_probs_64 = cmp_probs.view(-1)[: T * 64 * 64].view(T, 64, 64)
            _prefill_cfa_qk_softmax[(n_cube,)](
                ori_probs,
                cmp_probs_64,
                run_lse,
                q,
                packed_ori_k,
                packed_cmp_k,
                sinks,
                meta_b,
                meta_vis,
                device_max_cmp_len,
                scale,
                T,
                B,
                ori_tbl.shape[1],
                cmp_tbl_t.shape[1],
                max_cmp,
                single,
                64,
                256,
                tb_qk,
                use_tle,
                False,
                1,
                **_STAGE_OPTS,
            )
            _prefill_staged_pv[(n_cube,)](
                out,
                ori_probs,
                cmp_probs_64,
                packed_ori_v,
                packed_cmp_v,
                meta_b,
                device_max_cmp_len,
                T,
                B,
                max_cmp,
                single,
                True,
                64,
                tb_qk,
                1,
                **_NO_UF_OPTS,
            )
        _prefill_cfa_qk_softmax[(n_cube,)](
            ori_probs,
            cmp_probs,
            run_lse,
            q,
            packed_ori_k,
            packed_cmp_k,
            sinks,
            meta_b,
            meta_vis,
            device_max_cmp_len,
            scale,
            T,
            B,
            ori_tbl.shape[1],
            cmp_tbl_t.shape[1],
            max_cmp,
            single,
            cmp_bucket_slots,
            256,
            tb_qk,
            use_tle,
            has_extra,
            2 if use_dual_bucket else 0,
            **_STAGE_OPTS,
        )
        _prefill_staged_pv[(n_cube,)](
            out,
            ori_probs,
            cmp_probs,
            packed_ori_v,
            packed_cmp_v,
            meta_b,
            device_max_cmp_len,
            T,
            B,
            max_cmp,
            single,
            True,
            cmp_bucket_slots,
            tb_qk,
            2 if use_dual_bucket else 0,
            **_NO_UF_OPTS,
        )
        if has_extra:
            _prefill_cfa_extra_kernel[(n_cube,)](
                q,
                packed_cmp_k,
                packed_cmp_v,
                meta_b,
                meta_vis,
                run_lse,
                out,
                device_max_cmp_len,
                scale * math.log2(math.e),
                T,
                B,
                ori_tbl.shape[1],
                cmp_tbl_t.shape[1],
                max_cmp,
                cmp_bucket_slots,
                single,
                **_NO_UF_OPTS,
            )
        return out, empty_lse

    # Regime 3: Generalized v1/v2 4-stage fused Ori+SCFA TLE pipeline (FP16 dots, 64-tok 4-bucket dispatch).
    # Append 64 guaranteed-zero sentinel rows so masked-out SIMD gather lanes return 0.0 without extra UB.
    src_rows = max(64, B * max_cmp_scfa) + 64
    packed_cmp_v = (
        torch.zeros((src_rows, 512), dtype=torch.float16, device=dev)
        if max_cmp_scfa == 0
        else torch.empty((src_rows, 512), dtype=torch.float16, device=dev)
    )
    if max_cmp_scfa > 0:
        packed_cmp_v[src_rows - 64 :].zero_()
        _pack_cmp_pages_kernel[(n_cube,)](
            cmp_kv_t,
            cmp_tbl_t,
            kv_lens,
            packed_cmp_v,
            packed_cmp_v,
            cu_q,
            B,
            cmp_tbl_t.shape[1],
            cmp_kv_t.shape[0],
            max_cmp_scfa,
            4,
            single,
            False,
            True,
            0,
            128,
            **_NO_UF_OPTS,
        )
    q_fp16_ring = [
        torch.empty((n_cube, 64, 512), dtype=torch.float16, device=dev)
        for _ in range(2)
    ]
    sparse_kv_ring = [
        torch.empty((n_cube, 512, 512), dtype=torch.float16, device=dev)
        for _ in range(4)
    ]
    sparse_valid_ring = [
        torch.empty((n_cube, 512), dtype=torch.uint8, device=dev) for _ in range(4)
    ]
    ori_scores_ring = [
        torch.empty((n_cube, 64, 128), dtype=torch.float32, device=dev)
        for _ in range(2)
    ]
    sparse_scores_ring = [
        torch.empty((n_cube, 64, 512), dtype=torch.float32, device=dev)
        for _ in range(2)
    ]
    ori_probs_ring = [
        torch.empty((n_cube, 64, 128), dtype=torch.float16, device=dev)
        for _ in range(4)
    ]
    sparse_probs_ring = [
        torch.empty((n_cube, 64, 512), dtype=torch.float16, device=dev)
        for _ in range(4)
    ]
    pipe_opts = (
        dict(_SCFA_PIPE_OPTS, enable_reduce_sum_strength=True)
        if version == "v2"
        else _SCFA_PIPE_OPTS
    )
    use_blk = (T >= 512) or (max_cmp_scfa <= 256)
    if use_blk:
        n_blks = triton.cdiv(T, 64)
        blk_bkt = torch.empty((n_blks,), dtype=torch.int8, device=dev)
        blk_lists = torch.empty((4, n_blks), dtype=torch.int32, device=dev)
        blk_cnts = torch.empty((4,), dtype=torch.int32, device=dev)
        _scfa_blk_classify_kernel[(min(n_vec, n_blks),)](
            sp_idx_t,
            meta_b,
            meta_vis,
            blk_bkt,
            T,
            B,
            ori_tbl.shape[1],
            cmp_tbl_t.shape[1],
            single,
        )
        _scfa_blk_compact_kernel[(4,)](blk_bkt, blk_lists, blk_cnts, n_blks)
        for bi, sp_len in ((0, 64), (1, 128), (2, 256), (3, 512)):
            _scfa_tle_pipeline_kernel[(n_cube,)](
                q,
                packed_ori_v,
                packed_cmp_v,
                sp_idx_t,
                meta_b,
                meta_vis,
                blk_lists[bi],
                blk_cnts[bi:],
                *q_fp16_ring,
                *sparse_kv_ring,
                *sparse_valid_ring,
                *ori_scores_ring,
                *sparse_scores_ring,
                *ori_probs_ring,
                *sparse_probs_ring,
                sinks,
                out,
                scale,
                T,
                B,
                ori_tbl.shape[1],
                cmp_tbl_t.shape[1],
                max_cmp_scfa,
                src_rows,
                n_cube,
                single,
                sp_len,
                True,
                **pipe_opts,
            )
    else:
        _scfa_tle_pipeline_kernel[(n_cube,)](
            q,
            packed_ori_v,
            packed_cmp_v,
            sp_idx_t,
            meta_b,
            meta_vis,
            cu_q,
            cu_q,
            *q_fp16_ring,
            *sparse_kv_ring,
            *sparse_valid_ring,
            *ori_scores_ring,
            *sparse_scores_ring,
            *ori_probs_ring,
            *sparse_probs_ring,
            sinks,
            out,
            scale,
            T,
            B,
            ori_tbl.shape[1],
            cmp_tbl_t.shape[1],
            max_cmp_scfa,
            src_rows,
            n_cube,
            single,
            512,
            False,
            **pipe_opts,
        )
    return out, empty_lse
