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

"""Ascend SparseAttnSharedKV decode over a packed FP8 KV cache.

`sparse_attn_sharedkv` serves DeepSeek V4 shared-KV attention with a BF16/FP16
cache. This module implements the decode path over the packed FP8 cache (584
bytes/token vs 1024 for BF16): per page, 128 tokens of a 576-byte record (448
E4M3FN NoPE bytes + 64 BF16 RoPE values) followed by 128 * 8 bytes carrying the
seven UE8M0 group scales per token.

Device kernels live in `sparse_attn_sharedkv_fp8_kernels.py` and run as explicit
Mix-CV (`al.scope("cube")` / `al.scope("vector")`) using FlagTree TLE
`@dialect(name="cann")` + `tle_raw.call` BF16 Cube primitives (`cube_raw_ops.cpp`)
plus the self-contained vector `dequant_e4m3_ue8m0_rows.cpp` dequantizer.
Softmax uses running row-max subtraction and rescaling (with `denom > 0` zero
guards) across all modes.

`plan()` builds request-length/shape schedule metadata (`DecodeSchedule`) that
is reusable across all attention layers of a decode step. Per-layer block tables
and SCFA sparse indices (`ori_block_table`, `cmp_block_table`,
`cmp_sparse_indices`) are read directly and live on device inside
`dequant_e4m3_ue8m0_rows` and the attention kernels with zero cached map state.
"""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import (
    LAUNCH_OPTIONS,
    MAX_AIC_CORES,
    has_sharedkv_fp8_ops,
)
from flaggems_vllm.runtime.backend._ascend.ops.sparse_attn_sharedkv_fp8_helpers import (
    _HEAD_DIM,
    _HEADS,
    HEAD_DIM,
    HEADS,
    PAGE,
    PAGE_STRIDE,
    _load_sink_params,
)
from flaggems_vllm.runtime.backend._ascend.ops.sparse_attn_sharedkv_fp8_kernels import (
    _sharedkv_fp8_requests_kernel,
    _sharedkv_fp8_window_kernel,
)

logger = logging.getLogger(__name__)

NOPE_BYTES = 448
SCALE_GROUPS = 7
BLOCK_N = 128
WIDE_BLOCK_N = 256
# Per row in BF16 elements: output, scales, broadcast bias and two FP32 groups.
DEQUANT_SCRATCH_COLS = 512 + 16 + 128 + 2 * 2 * 64
WINDOW_DEQUANT_ROWS = 64
PROGRAM_LIMIT = MAX_AIC_CORES
SPLIT_K_MAX_BATCH = 32
SPLIT_K_MAX_TILES = 16
DEFAULT_SOFTMAX_SCALE = HEAD_DIM**-0.5

_SHAREDKV_LAUNCH_OPTIONS = {
    **LAUNCH_OPTIONS,
    "disable_auto_cv_work_space_manage": True,
}


def _compressed_extent(cmp_ratio, cmp_block_table, max_model_len):
    """Compressed positions a CFA call addresses, rounded up to a tile."""
    if cmp_ratio <= 1:
        return 0
    if cmp_block_table is None or cmp_block_table.ndim != 2:
        raise ValueError("CFA requires a rank-2 cmp_block_table.")
    extent = cmp_block_table.shape[1] * PAGE
    if max_model_len:
        extent = min(extent, -(-int(max_model_len) // int(cmp_ratio)))
    return max(PAGE, -(-extent // PAGE) * PAGE)


# --- device scheduling kernels ---


@triton.jit
def _schedule_counts_kernel(
    Seqused,
    WinCount,
    WinStart,
    Count,
    Tiles,
    MaxCmp,
    WINDOW: tl.constexpr,
    CMP_RATIO: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_BLOCK: tl.constexpr,
):
    """Per-request token counts, compressed extents, and tile counts from lengths."""
    rows = tl.arange(0, BATCH_BLOCK)
    valid = rows < BATCH
    used = tl.load(Seqused + rows, mask=valid, other=0)
    win = tl.minimum(used, WINDOW)
    max_cmp = tl.zeros((BATCH_BLOCK,), tl.int32)
    cmp_cnt = tl.zeros((BATCH_BLOCK,), tl.int32)
    if CMP_RATIO > 1:
        max_cmp = used // CMP_RATIO
        if HAS_INDICES:
            # Keep full TOPK width for any request with >=1 compressed token so
            # scattered -1 padding never drops trailing valid indices; per-layer
            # validity is checked live against CmpIndices and max_cmp.
            cmp_cnt = tl.where(used >= CMP_RATIO, TOPK, 0)
        else:
            cmp_cnt = tl.minimum(max_cmp, TOPK)
    count = win + cmp_cnt
    tl.store(WinCount + rows, win, mask=valid)
    tl.store(WinStart + rows, used - win, mask=valid)
    tl.store(Count + rows, count, mask=valid)
    tl.store(Tiles + rows, tl.maximum(1, tl.cdiv(count, TILE)), mask=valid)
    tl.store(MaxCmp + rows, max_cmp, mask=valid)


@triton.jit
def _schedule_assign_kernel(
    Tiles,
    Program,
    Offset,
    Loads,
    PROGRAMS: tl.constexpr,
    BATCH: tl.constexpr,
):
    """Greedy least-loaded program assignment of requests (ties -> lowest pid)."""
    lanes = tl.arange(0, PROGRAMS)
    loads = tl.zeros((PROGRAMS,), tl.int32)
    for request in range(BATCH):
        count = tl.load(Tiles + request)
        least = tl.min(loads)
        chosen = tl.min(tl.where(loads == least, lanes, PROGRAMS))
        tl.store(Program + request, chosen)
        tl.store(Offset + request, least)
        loads = tl.where(lanes == chosen, loads + count, loads)
    tl.store(Loads + lanes, loads)


@triton.jit
def _schedule_tasks_kernel(
    Tiles,
    Program,
    Offset,
    TaskRequests,
    TaskTiles,
    TaskFlags,
    TASK_STRIDE: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
):
    """Populate each program's request-tile queue (flags: 2=first, 4=last)."""
    request = tl.program_id(0)
    tiles = tl.arange(0, TILE_BLOCK)
    count = tl.load(Tiles + request)
    mine = tiles < count
    slot = tl.load(Program + request) * TASK_STRIDE + tl.load(Offset + request) + tiles
    flags = tl.where(tiles == 0, 2, 0) + tl.where(tiles + 1 == count, 4, 0)
    tl.store(TaskRequests + slot, request, mask=mine)
    tl.store(TaskTiles + slot, tiles, mask=mine)
    tl.store(TaskFlags + slot, flags, mask=mine)


@triton.jit
def _schedule_partitions_kernel(
    Tiles,
    TaskRequests,
    TaskTiles,
    TaskFlags,
    TaskPartitions,
    TaskCounts,
    PartitionOffsets,
    PartitionCounts,
    PROGRAMS: tl.constexpr,
    TASK_STRIDE: tl.constexpr,
    BATCH: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
):
    """Split-K contiguous partition assignment so adjacent tasks reuse Q in L1."""
    tiles = tl.arange(0, TILE_BLOCK)
    total_parts = 0
    for request in range(BATCH):
        total_parts += tl.load(Tiles + request)
    base_load = total_parts // PROGRAMS
    rem = total_parts % PROGRAMS
    big_load = base_load + 1
    split_pt = rem * big_load
    safe_base = tl.maximum(base_load, 1)

    taken = 0
    for request in range(BATCH):
        count = tl.load(Tiles + request)
        mine = tiles < count
        tl.store(PartitionOffsets + request, taken)
        tl.store(PartitionCounts + request, count)
        partition = taken + tl.cumsum(mine.to(tl.int32), 0) - 1
        in_big = partition < split_pt
        prog = tl.where(
            in_big,
            partition // big_load,
            rem + (partition - split_pt) // safe_base,
        )
        off = tl.where(
            in_big,
            partition % big_load,
            (partition - split_pt) % safe_base,
        )
        slot = prog * TASK_STRIDE + off
        tl.store(TaskRequests + slot, request, mask=mine)
        tl.store(TaskTiles + slot, tiles, mask=mine)
        tl.store(TaskFlags + slot, 6, mask=mine)
        tl.store(TaskPartitions + slot, partition, mask=mine)
        taken += count
    lanes = tl.arange(0, PROGRAMS)
    tl.store(
        TaskCounts + lanes,
        base_load + tl.where(lanes < rem, 1, 0),
    )


@triton.jit
def _sharedkv_fp8_merge_partitions_kernel(
    PartValues,
    PartLse,
    PartitionOffsets,
    PartitionCounts,
    Sinks,
    Out,
    MAX_PARTS: tl.constexpr,
    MERGE_HEADS: tl.constexpr,
):
    """Numerically stable merge of BF16 split-K partitions + attention sinks."""
    req = tl.program_id(0)
    head = tl.program_id(1) * MERGE_HEADS + tl.arange(0, MERGE_HEADS)
    col = tl.arange(0, _HEAD_DIM)
    base_part = tl.load(PartitionOffsets + req)
    count = tl.load(PartitionCounts + req)
    sink_clamped, sink_floor, sink_keep = _load_sink_params(Sinks, head)

    # Vectorized Pass 1: compute normalized partition weights outside the loop
    # so Pass 2 avoids both the zero-fill of acc and the final [H, D] rescale.
    p_idx = tl.arange(0, MAX_PARTS)
    p_mask = p_idx < count
    all_lse = tl.load(
        PartLse + (base_part + p_idx[:, None]).to(tl.int64) * _HEADS + head[None, :],
        mask=p_mask[:, None],
        other=-float("inf"),
    )
    safe_max = tl.maximum(tl.max(all_lse, axis=0), sink_floor)
    denom = tl.exp(sink_clamped - safe_max) + tl.sum(
        tl.exp(all_lse - safe_max[None, :]), axis=0
    )
    inv_d = sink_keep / (denom + 1e-30)

    part0 = base_part.to(tl.int64)
    w0 = tl.exp(tl.load(PartLse + part0 * _HEADS + head) - safe_max) * inv_d
    acc = (
        tl.load(
            PartValues
            + part0 * _HEADS * _HEAD_DIM
            + head[:, None] * _HEAD_DIM
            + col[None, :]
        ).to(tl.float32)
        * w0[:, None]
    )
    for idx in range(1, count):
        part = (base_part + idx).to(tl.int64)
        w = tl.exp(tl.load(PartLse + part * _HEADS + head) - safe_max) * inv_d
        p_val = tl.load(
            PartValues
            + part * _HEADS * _HEAD_DIM
            + head[:, None] * _HEAD_DIM
            + col[None, :]
        ).to(tl.float32)
        acc += p_val * w[:, None]
    tl.store(
        Out
        + req.to(tl.int64) * _HEADS * _HEAD_DIM
        + head[:, None] * _HEAD_DIM
        + col[None, :],
        acc.to(tl.bfloat16),
    )


def task_stride(batch, max_tokens, programs, tile_n=BLOCK_N):
    tiles = max(1, -(-max_tokens // tile_n))
    return -(-(batch * tiles) // programs) + tiles


# --- Host schedule (length/shape only) & direct live-table dispatch ---


class DecodeSchedule:
    """Reusable request-length/shape schedule metadata for one decode step.

    Decoupled from per-layer block tables and SCFA sparse indices: `plan()`
    populates only length-derived counts, task queues, and scratch workspaces,
    while attention kernels read live per-layer tables and indices directly.
    """

    def __init__(
        self,
        batch,
        seqused_kv,
        cmp_ratio,
        window,
        topk,
        has_indices,
        max_tokens,
        tile_n=BLOCK_N,
    ):
        device = seqused_kv.device
        self.batch = batch
        self.device = device
        self.window = window
        self.cmp_ratio = cmp_ratio
        self.topk = topk
        self.has_indices = has_indices
        self.max_tokens = max_tokens
        self.tile_n = tile_n
        self.seqused = seqused_kv
        # Inference tensors have no version counter. Their lengths must stay
        # immutable for the lifetime of the schedule, including graph replays.
        self.length_version = None if seqused_kv.is_inference() else seqused_kv._version
        fields = [
            torch.empty((batch,), dtype=torch.int32, device=device) for _ in range(5)
        ]
        _schedule_counts_kernel[(1,)](
            seqused_kv,
            *fields,
            WINDOW=window,
            CMP_RATIO=cmp_ratio,
            HAS_INDICES=has_indices,
            TOPK=topk,
            TILE=tile_n,
            BATCH=batch,
            BATCH_BLOCK=triton.next_power_of_2(max(1, batch)),
        )
        self.win_count, self.win_start, self.count, self.tiles, self.max_cmp = fields


def _window_programs(batch):
    """Whole-wave program count <= PROGRAM_LIMIT (exact divisor for b=1,4,8,32)."""
    waves = -(-batch // PROGRAM_LIMIT)
    return min(batch, -(-batch // waves))


def _alloc_program_scratch(schedule, programs, need_partial, need_acc=False, banks=2):
    dev = schedule.device
    tile_n = schedule.tile_n
    schedule.programs = programs
    schedule.tile = torch.zeros(
        (programs * banks, tile_n, HEAD_DIM), dtype=torch.bfloat16, device=dev
    )
    schedule.scores = torch.empty(
        (programs * banks, HEADS, tile_n), dtype=torch.float32, device=dev
    )
    schedule.weights = torch.empty(
        (programs * banks, HEADS, tile_n), dtype=torch.bfloat16, device=dev
    )
    schedule.partial = (
        torch.empty((programs * 2, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        if need_partial
        else torch.empty((1,), dtype=torch.bfloat16, device=dev)
    )
    schedule.acc = (
        torch.empty((programs, HEADS, HEAD_DIM), dtype=torch.float32, device=dev)
        if need_acc
        else torch.empty((1,), dtype=torch.float32, device=dev)
    )


def _setup_window(schedule):
    schedule.pipeline = "window"
    programs = _window_programs(schedule.batch)
    banks = 1 if schedule.batch == programs else 2
    _alloc_program_scratch(schedule, programs, False, False, banks=banks)


def _setup_requests(schedule):
    programs = min(PROGRAM_LIMIT, schedule.batch)
    dev = schedule.device
    tile_n = schedule.tile_n
    stride = task_stride(schedule.batch, schedule.max_tokens, programs, tile_n)
    # Greedy scheduling appends each task directly after the previous one.
    # Consumers stop at task_counts and never read unassigned slots.
    arrays = [
        torch.empty((programs, stride), dtype=torch.int32, device=dev) for _ in range(3)
    ]
    program = torch.empty((schedule.batch,), dtype=torch.int32, device=dev)
    offset = torch.empty((schedule.batch,), dtype=torch.int32, device=dev)
    counts = torch.empty((programs,), dtype=torch.int32, device=dev)
    _schedule_assign_kernel[(1,)](
        schedule.tiles,
        program,
        offset,
        counts,
        PROGRAMS=programs,
        BATCH=schedule.batch,
    )
    _schedule_tasks_kernel[(schedule.batch,)](
        schedule.tiles,
        program,
        offset,
        *arrays,
        TASK_STRIDE=stride,
        TILE_BLOCK=triton.next_power_of_2(max(1, -(-schedule.max_tokens // tile_n))),
    )
    schedule.pipeline = "requests"
    schedule.tasks = arrays
    schedule.task_counts = counts
    schedule.task_stride = stride
    schedule.task_partitions = torch.empty((1,), dtype=torch.int32, device=dev)
    schedule.part_lse = torch.empty((1,), dtype=torch.float32, device=dev)
    _alloc_program_scratch(schedule, programs, True, True)


def _setup_partition(schedule):
    dev = schedule.device
    tile_n = schedule.tile_n
    tiles = max(1, -(-schedule.max_tokens // tile_n))
    max_parts = schedule.batch * tiles
    programs = min(PROGRAM_LIMIT, max_parts)
    stride = max(1, -(-max_parts // programs))
    # Each program receives a contiguous prefix of partitions.
    arrays = [
        torch.empty((programs, stride), dtype=torch.int32, device=dev) for _ in range(4)
    ]
    schedule.pipeline = "partition"
    schedule.tasks = arrays[:3]
    schedule.task_partitions = arrays[3]
    schedule.task_counts = torch.empty((programs,), dtype=torch.int32, device=dev)
    schedule.task_stride = stride
    schedule.partition_stride = tiles
    schedule.partition_offsets = torch.empty(
        (schedule.batch,), dtype=torch.int32, device=dev
    )
    schedule.partition_counts = torch.empty(
        (schedule.batch,), dtype=torch.int32, device=dev
    )
    _schedule_partitions_kernel[(1,)](
        schedule.tiles,
        *arrays,
        schedule.task_counts,
        schedule.partition_offsets,
        schedule.partition_counts,
        PROGRAMS=programs,
        TASK_STRIDE=stride,
        BATCH=schedule.batch,
        TILE_BLOCK=triton.next_power_of_2(tiles),
    )
    schedule.partition_values = torch.empty(
        (max_parts, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=dev
    )
    schedule.part_lse = torch.empty((max_parts, HEADS), dtype=torch.float32, device=dev)
    banks = 1 if stride == 1 else 2
    _alloc_program_scratch(schedule, programs, False, False, banks=banks)


def _validate_live_inputs(
    schedule: DecodeSchedule,
    ori_block_table: torch.Tensor,
    cmp_block_table: Optional[torch.Tensor],
    cmp_sparse_indices: Optional[torch.Tensor],
    max_model_len: Optional[int],
):
    """Validate live per-layer block tables and sparse indices against schedule."""
    if ori_block_table.dim() != 2 or ori_block_table.shape[0] != schedule.batch:
        raise ValueError("ori_block_table must be [batch, cols] matching schedule.")
    if ori_block_table.shape[1] < 1:
        raise ValueError("ori_block_table must have at least one column.")
    if cmp_block_table is not None:
        if cmp_block_table.dim() != 2 or cmp_block_table.shape[0] != schedule.batch:
            raise ValueError("cmp_block_table must be [batch, cols] matching schedule.")
        if cmp_block_table.shape[1] < 1:
            raise ValueError("cmp_block_table must have at least one column.")
    if (cmp_sparse_indices is not None) != schedule.has_indices:
        raise ValueError("schedule sparse-index mode does not match inputs.")
    if cmp_sparse_indices is None:
        if schedule.topk != _compressed_extent(
            schedule.cmp_ratio, cmp_block_table, max_model_len
        ):
            raise ValueError(
                "Compressed capacity changed. Rebuild the decode schedule."
            )
        return None
    if cmp_sparse_indices.shape not in (
        (schedule.batch, schedule.topk),
        (schedule.batch, 1, schedule.topk),
    ):
        raise ValueError(
            "cmp_sparse_indices must have shape [batch, 1, topk] or [batch, topk] matching schedule."
        )
    return cmp_sparse_indices.view(schedule.batch, schedule.topk)


def plan(
    batch: int,
    seqused_kv: torch.Tensor,
    cmp_ratio: int,
    window: int,
    cmp_sparse_indices: Optional[torch.Tensor] = None,
    cmp_block_table: Optional[torch.Tensor] = None,
    max_model_len: Optional[int] = None,
) -> DecodeSchedule:
    """Build a schedule for one decode step. Keep seqused_kv unchanged across layers."""
    if batch <= 0 or seqused_kv.shape != (batch,) or not seqused_kv.is_contiguous():
        raise ValueError("seqused_kv must be a contiguous vector of batch lengths.")
    if seqused_kv.dtype != torch.int32:
        raise TypeError("seqused_kv must be int32.")
    if window != PAGE:
        raise ValueError(f"Packed FP8 decode requires a {PAGE}-token window.")
    selected = cmp_sparse_indices is not None
    topk = (
        int(cmp_sparse_indices.shape[-1])
        if selected
        else _compressed_extent(cmp_ratio, cmp_block_table, max_model_len)
    )
    max_tokens = window + (topk if cmp_ratio > 1 else 0)
    if cmp_ratio <= 1:
        tile_n = BLOCK_N
    elif max_tokens <= WIDE_BLOCK_N:
        # Short compressed prefixes fit in one 256-token tile: zero Split-K/merge.
        tile_n = WIDE_BLOCK_N
    elif (
        batch <= SPLIT_K_MAX_BATCH
        and batch * -(-max_tokens // BLOCK_N) > PROGRAM_LIMIT
        and batch * -(-max_tokens // WIDE_BLOCK_N) <= PROGRAM_LIMIT
    ):
        # Single-wave split-K at 256 tokens eliminates a second AIC wave and cuts
        # partition count and merge traffic by ~40%.
        tile_n = WIDE_BLOCK_N
    else:
        tile_n = BLOCK_N
    schedule = DecodeSchedule(
        batch,
        seqused_kv,
        cmp_ratio,
        window,
        topk,
        selected,
        max_tokens,
        tile_n=tile_n,
    )
    tiles = max(1, -(-max_tokens // tile_n))
    if cmp_ratio <= 1 or max_tokens <= WIDE_BLOCK_N:
        _setup_window(schedule)
    elif batch <= SPLIT_K_MAX_BATCH and tiles <= SPLIT_K_MAX_TILES:
        _setup_partition(schedule)
    else:
        _setup_requests(schedule)
    return schedule


def _dispatch(
    q,
    ori_kv,
    ori_block_table,
    cmp_kv,
    cmp_block_table,
    indices,
    sinks,
    softmax_scale,
    schedule,
):
    win_i64 = ori_kv.view(torch.int64).reshape(-1)
    ori_cols = int(ori_block_table.shape[1])
    single_pool = schedule.cmp_ratio <= 1
    cmp_i64 = win_i64 if single_pool else cmp_kv.view(torch.int64).reshape(-1)
    cmp_tbl = ori_block_table if cmp_block_table is None else cmp_block_table
    cmp_cols = int(cmp_tbl.shape[1])
    cmp_idx = ori_block_table if indices is None else indices
    topk_val = schedule.topk if schedule.has_indices else 1
    tile_n = schedule.tile_n
    dequant_rows = WINDOW_DEQUANT_ROWS

    if schedule.pipeline == "window":
        out = torch.empty_like(q)
        const_steps = (
            schedule.batch // schedule.programs
            if schedule.batch % schedule.programs == 0
            else 0
        )
        _sharedkv_fp8_window_kernel[(schedule.programs,)](
            q,
            win_i64,
            cmp_i64,
            ori_block_table,
            cmp_tbl,
            cmp_idx,
            schedule.win_start,
            schedule.count,
            schedule.win_count,
            schedule.max_cmp,
            sinks,
            schedule.tile,
            schedule.scores,
            schedule.weights,
            out,
            softmax_scale,
            schedule.batch,
            schedule.programs,
            ori_cols,
            cmp_cols,
            topk_val,
            TILE_N=tile_n,
            CONST_STEPS=const_steps,
            DEQUANT_ROWS=dequant_rows,
            SCRATCH_COLS=DEQUANT_SCRATCH_COLS,
            HAS_INDICES=schedule.has_indices,
            SINGLE_POOL=single_pool,
            CFA192_OPT=True,
            **_SHAREDKV_LAUNCH_OPTIONS,
        )
        return out

    is_split = schedule.pipeline == "partition"
    single_task = is_split and schedule.task_stride == 1
    out_buf = schedule.partition_values if is_split else torch.empty_like(q)

    _sharedkv_fp8_requests_kernel[(schedule.programs,)](
        q,
        win_i64,
        cmp_i64,
        ori_block_table,
        cmp_tbl,
        cmp_idx,
        schedule.win_start,
        schedule.count,
        schedule.win_count,
        schedule.max_cmp,
        sinks,
        *schedule.tasks,
        schedule.task_partitions,
        schedule.task_counts,
        schedule.tile,
        schedule.scores,
        schedule.weights,
        schedule.partial,
        schedule.acc,
        out_buf,
        schedule.part_lse,
        softmax_scale,
        ori_cols,
        cmp_cols,
        topk_val,
        schedule.task_stride,
        schedule.programs,
        TILE_N=tile_n,
        DEQUANT_ROWS=dequant_rows,
        SCRATCH_COLS=DEQUANT_SCRATCH_COLS,
        HAS_INDICES=schedule.has_indices,
        IS_SPLIT=is_split,
        SINGLE_TASK=single_task,
        CFA192_OPT=True,
        **_SHAREDKV_LAUNCH_OPTIONS,
    )
    if not is_split:
        return out_buf

    merged = torch.empty_like(q)
    max_parts = max(2, triton.next_power_of_2(max(1, schedule.partition_stride)))
    merge_heads = 16 if schedule.batch <= 12 else 32
    merge_mb = merge_heads <= 16
    _sharedkv_fp8_merge_partitions_kernel[(schedule.batch, HEADS // merge_heads)](
        schedule.partition_values,
        schedule.part_lse,
        schedule.partition_offsets,
        schedule.partition_counts,
        sinks,
        merged,
        MAX_PARTS=max_parts,
        MERGE_HEADS=merge_heads,
        enable_auto_bind_sub_block=False,
        disable_auto_cv_work_space_manage=True,
        multibuffer=merge_mb,
    )
    return merged


# --- public entry & validation ---


def is_packed_fp8_cache(cache) -> bool:
    """True when `cache` has the packed FP8 KV cache shape and dtype."""
    return (
        isinstance(cache, torch.Tensor)
        and cache.dtype == torch.uint8
        and cache.dim() == 2
        and cache.shape[1] == PAGE_STRIDE
    )


def _check(q, caches, tensors, cmp_ratio, mask_modes, window, layouts, lse):
    if q.device.type != "npu":
        raise NotImplementedError(
            "SparseAttnSharedKV is implemented only for Ascend NPU."
        )
    if not has_sharedkv_fp8_ops():
        raise NotImplementedError(
            "Packed FP8 SparseAttnSharedKV requires FlagTree TLE support with "
            "dequant_e4m3_ue8m0_rows and native Cube custom ops."
        )
    if q.dtype != torch.bfloat16:
        raise TypeError("The FP8 path requires BF16 Q.")
    if q.dim() != 3 or tuple(q.shape[1:]) != (HEADS, HEAD_DIM):
        raise ValueError(f"Q must have shape [batch, {HEADS}, {HEAD_DIM}].")
    if lse:
        raise NotImplementedError("SparseAttnSharedKV does not return softmax LSE.")
    if layouts != ("TND", "PA_ND"):
        raise NotImplementedError("SparseAttnSharedKV requires TND Q and PA_ND KV.")
    if window != (PAGE - 1, 0):
        raise NotImplementedError(f"The FP8 path supports a {PAGE}-token window only.")
    if mask_modes[0] != 4 or (cmp_ratio > 1 and mask_modes[1] != 3):
        raise NotImplementedError(
            "The FP8 path supports ori_mask_mode 4 and cmp_mask_mode 3 only."
        )
    for name, value in tensors.items():
        if value is None:
            continue
        if name not in ("q", "sinks") and value.dtype != torch.int32:
            raise TypeError(f"{name} must be int32.")
        if value.device != q.device:
            raise ValueError(f"{name} must be on the same device as Q.")
        if not value.is_contiguous():
            raise NotImplementedError(
                f"{name} must be contiguous; no implicit copy is performed."
            )
    for name, cache in caches.items():
        if not is_packed_fp8_cache(cache):
            raise TypeError(f"{name} must be a uint8 [pages, {PAGE_STRIDE}] cache.")
        if cache.device != q.device:
            raise ValueError(f"{name} must be on the same device as Q.")
        if not cache.is_contiguous():
            raise NotImplementedError(
                f"{name} must be contiguous; no implicit copy is performed."
            )
    if cmp_ratio > 1 and ("cmp_kv" not in caches or tensors["cmp_block_table"] is None):
        raise ValueError("Compressed attention requires cmp_kv and cmp_block_table.")
    if cmp_ratio <= 1 and "cmp_kv" in caches:
        raise ValueError("cmp_kv needs a compress ratio above one.")
    if tensors["cmp_sparse_indices"] is not None:
        if cmp_ratio != 4:
            raise ValueError("A sparse index list requires cmp_ratio 4.")
    elif cmp_ratio > 1 and cmp_ratio != 128:
        raise ValueError("Without a sparse index list, cmp_ratio must be 128.")


def sparse_attn_sharedkv_fp8(
    q: torch.Tensor,
    *,
    ori_kv: torch.Tensor,
    ori_block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_kv: torch.Tensor,
    sinks: torch.Tensor,
    cmp_kv: Optional[torch.Tensor] = None,
    cmp_block_table: Optional[torch.Tensor] = None,
    cmp_sparse_indices: Optional[torch.Tensor] = None,
    softmax_scale: float = 0,
    cmp_ratio: int = 0,
    ori_mask_mode: int = 4,
    cmp_mask_mode: int = 3,
    ori_win_left: int = PAGE - 1,
    ori_win_right: int = 0,
    layout_q: str = "TND",
    layout_kv: str = "PA_ND",
    return_softmax_lse: bool = False,
    max_model_len: Optional[int] = None,
    schedule: Optional[DecodeSchedule] = None,
    **unused,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode over the packed FP8 KV cache; returns (attention, empty_lse)."""
    logger.debug("GEMS_ASCEND SPARSE_ATTN_SHAREDKV_FP8")
    for name in ("ori_sparse_indices", "host_q_lens", "host_kv_lens"):
        if unused.get(name) is not None:
            raise NotImplementedError(f"{name} is not supported by the FP8 path.")
    caches = {"ori_kv": ori_kv}
    if cmp_kv is not None:
        caches["cmp_kv"] = cmp_kv
    _check(
        q,
        caches,
        {
            "q": q,
            "ori_block_table": ori_block_table,
            "cmp_block_table": cmp_block_table,
            "cmp_sparse_indices": cmp_sparse_indices,
            "cu_seqlens_q": cu_seqlens_q,
            "seqused_kv": seqused_kv,
            "sinks": sinks,
        },
        cmp_ratio,
        (ori_mask_mode, cmp_mask_mode),
        (ori_win_left, ori_win_right),
        (layout_q, layout_kv),
        return_softmax_lse,
    )
    if cu_seqlens_q.ndim != 1:
        raise ValueError("cu_seqlens_q must be a vector of batch + 1 offsets.")
    batch = cu_seqlens_q.numel() - 1
    if seqused_kv.shape != (batch,):
        raise ValueError("seqused_kv must contain one length per request.")
    if q.shape[0] != batch:
        raise NotImplementedError(
            "The FP8 path serves decode only: one query token per request."
        )
    if sinks.dtype != torch.float32 or sinks.shape != (HEADS,):
        raise TypeError(f"sinks must be float32 [{HEADS}].")
    if batch == 0:
        return torch.empty_like(q), torch.empty(
            (0,), dtype=torch.float32, device=q.device
        )
    scale = (
        DEFAULT_SOFTMAX_SCALE if softmax_scale in (0, None) else float(softmax_scale)
    )
    if cmp_sparse_indices is not None and cmp_sparse_indices.ndim not in (2, 3):
        raise ValueError("cmp_sparse_indices must have rank 2 or 3.")
    if schedule is not None and (
        schedule.batch != batch
        or schedule.device != q.device
        or schedule.cmp_ratio != cmp_ratio
        or schedule.window != ori_win_left + 1
        or schedule.seqused is not seqused_kv
        or (
            schedule.length_version is not None
            and schedule.length_version != seqused_kv._version
        )
    ):
        raise ValueError(
            "Rebuild the decode schedule for the current lengths and mode."
        )
    with torch.npu.device(q.device.index):
        if schedule is None:
            schedule = plan(
                batch,
                seqused_kv,
                cmp_ratio,
                ori_win_left + 1,
                cmp_sparse_indices,
                cmp_block_table,
                max_model_len,
            )
        indices = _validate_live_inputs(
            schedule,
            ori_block_table,
            cmp_block_table,
            cmp_sparse_indices,
            max_model_len,
        )
        out = _dispatch(
            q,
            ori_kv,
            ori_block_table,
            cmp_kv,
            cmp_block_table,
            indices,
            sinks,
            scale,
            schedule,
        )
    return out, torch.empty((0,), dtype=torch.float32, device=q.device)


sparse_attn_sharedkv_fp8.plan = plan
sparse_attn_sharedkv_fp8.is_packed_fp8_cache = is_packed_fp8_cache
