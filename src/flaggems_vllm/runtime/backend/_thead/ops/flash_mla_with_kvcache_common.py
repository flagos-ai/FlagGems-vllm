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

"""What the two FP8 sparse decode layouts on T-Head PPU have in common.

Shared attention constants, the split-request ``combine`` kernel, the
tile-partitioning scheduler, and reusable partial scratch buffers serving both
V32 (d_qk=576, 656 B/token) and MODEL1 (d_qk=512, 584 B/token, optional extra
KV cache) FlagTree TLE kernels.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    HEAD_DIM,
    HEADS,
    LN2,
    LOG2E,
    sink_factor,
)

__all__ = [
    "BLOCK_N",
    "COMBINE_HEADS",
    "COMBINE_WARPS",
    "HEAD_DIM",
    "HEADS",
    "LN2",
    "LOG2E",
    "PARTS",
    "choose_tail_splits",
    "combine",
    "combine_bf16_flat",
    "get_or_build_schedule",
    "get_partial_bf16_scratch",
    "get_partial_scratch",
    "sink_factor",
]

# KV tokens per tile for the PPU TLE kernels.
BLOCK_N = tl.constexpr(64)
# Partitions (one program each) matching the 20 MMA-capable SMs on PPU-ZW810E.
PARTS = 20
# combine: heads per program and warps; one head per program parallelizes best
# when a few long requests are spread over all partitions.
COMBINE_HEADS = 1
COMBINE_WARPS = 4

# Per-(device, stream) reusable scratch buffers for split-request partial
# outputs/LSE. Bypassed during CUDA graph capture so each captured graph owns
# private buffers; bounded to avoid unbounded stream-key growth.
_SCRATCH_POOL: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_BF16_SCRATCH_POOL: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_MAX_SCRATCH_ENTRIES = 16


def choose_tail_splits(rem: int, max_tiles: int, conc_slots: int = PARTS) -> int:
    """Choose wave-tail split factor k_tail so rem * k_tail fills conc_slots waves."""
    if rem <= 0 or max_tiles < 2:
        return 1
    if conc_slots % rem == 0:
        cand = conc_slots // rem
    elif (2 * conc_slots) % rem == 0:
        cand = (2 * conc_slots) // rem
    elif (3 * conc_slots) % rem == 0:
        cand = (3 * conc_slots) // rem
    else:
        cand = (conc_slots + rem - 1) // rem
    return max(1, min(cand, max_tiles, 8))


@triton.jit
def combine_bf16_flat(
    part_out,
    part_lse,
    sink,
    out,
    lse,
    o_s0,
    o_s2,
    lse_s0,
    lse_s1,
    N_FULL: tl.constexpr,
    K_TAIL: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Merge K_TAIL BF16 partial splits for tail requests N_FULL .. N_FULL + rem - 1."""
    rem_idx = tl.program_id(0)
    b = N_FULL + rem_idx
    h = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    d = tl.arange(0, HEAD_DIM)
    p_rows = h[:, None].to(tl.int64) * HEAD_DIM + d[None, :]
    maximum = tl.full((GROUP,), float("-inf"), tl.float32)
    denominator = tl.zeros((GROUP,), tl.float32)
    result = tl.zeros((GROUP, HEAD_DIM), tl.float32)
    for k in range(K_TAIL):
        slot = rem_idx * K_TAIL + k
        value = tl.load(part_lse + slot.to(tl.int64) * TOTAL_HEADS + h)
        new_maximum = tl.maximum(maximum, value)
        safe = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
        alpha = tl.exp2(maximum - safe)
        weight = tl.exp2(value - safe)
        part_val = tl.load(
            part_out + slot.to(tl.int64) * TOTAL_HEADS * HEAD_DIM + p_rows
        ).to(tl.float32)
        result = result * alpha[:, None] + part_val * weight[:, None]
        denominator = denominator * alpha + weight
        maximum = new_maximum
    valid = denominator > 0.0
    natural = tl.where(valid, (tl.log2(denominator) + maximum) * LN2, float("inf"))
    factor = tl.where(valid, 1.0 / denominator, 0.0)
    if HAS_SINK:
        factor *= sink_factor(sink, h, natural)
    tl.store(
        out + b.to(tl.int64) * o_s0 + h[:, None].to(tl.int64) * o_s2 + d[None, :],
        (result * factor[:, None]).to(tl.bfloat16),
    )
    tl.store(lse + b.to(tl.int64) * lse_s0 + h.to(tl.int64) * lse_s1, natural)


@triton.jit
def combine(
    partial,
    partial_lse,
    split_table,
    sink,
    out,
    lse,
    TOTAL_HEADS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Merge each split request recorded in split_table (PARTS x 3), then apply sink."""
    split_idx = tl.program_id(0)
    b = tl.load(split_table + split_idx * 3)
    if b < 0:
        return
    first = tl.load(split_table + split_idx * 3 + 1)
    end = tl.load(split_table + split_idx * 3 + 2)
    h = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    rows = h[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    maximum = tl.full((GROUP,), float("-inf"), tl.float32)
    denominator = tl.zeros((GROUP,), tl.float32)
    result = tl.zeros((GROUP, HEAD_DIM), tl.float32)
    for split in range(first, end):
        value = tl.load(partial_lse + split * TOTAL_HEADS + h)
        new_maximum = tl.maximum(maximum, value)
        safe = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
        alpha = tl.exp2(maximum - safe)
        weight = tl.exp2(value - safe)
        result = (
            result * alpha[:, None]
            + tl.load(partial + split * TOTAL_HEADS * HEAD_DIM + rows) * weight[:, None]
        )
        denominator = denominator * alpha + weight
        maximum = new_maximum
    valid = denominator > 0
    natural = tl.where(valid, (tl.log2(denominator) + maximum) * LN2, float("inf"))
    factor = tl.where(valid, 1.0 / denominator, 0.0)
    if HAS_SINK:
        factor *= sink_factor(sink, h, natural)
    tl.store(
        out + b * TOTAL_HEADS * HEAD_DIM + rows,
        (result * factor[:, None]).to(tl.bfloat16),
    )
    tl.store(lse + b * TOTAL_HEADS + h, natural)


@triton.jit
def _req_tiles(
    lengths,
    extra_lengths,
    b,
    topk,
    etopk,
    BN: tl.constexpr,
    MODE_M1: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    if not MODE_M1:
        return (topk + BN - 1) // BN
    main_len = tl.minimum(tl.load(lengths + b), topk)
    tiles = (tl.maximum(main_len, 1) + BN - 1) // BN
    if HAS_EXTRA:
        extra_len = tl.minimum(tl.load(extra_lengths + b), etopk)
        tiles += (tl.maximum(extra_len, 0) + BN - 1) // BN
    return tiles


@triton.jit
def _schedule_fp8(
    lengths,
    extra_lengths,
    metadata,
    split_table,
    batch,
    topk,
    etopk,
    PARTS_N: tl.constexpr,
    BN: tl.constexpr,
    MODE_M1: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    OVERHEAD: tl.constexpr,
):
    """Balance V32 or MODEL1 tiles evenly across PARTS_N partitions."""
    if not MODE_M1:
        fixed_tiles = (topk + BN - 1) // BN
        total = batch * (fixed_tiles + OVERHEAD)
    else:
        total = 0
        for b in range(batch):
            total += (
                _req_tiles(
                    lengths, extra_lengths, b, topk, etopk, BN, MODE_M1, HAS_EXTRA
                )
                + OVERHEAD
            )
    payload = (total + PARTS_N - 1) // PARTS_N + OVERHEAD
    for s in range(PARTS_N):
        tl.store(split_table + s * 3, -1)
    now_idx = 0
    now_block = 0
    now_split = 0
    req_slot_start = 0
    next_slot = 0
    num_split_reqs = 0
    for part in range(PARTS_N):
        base = metadata + part * 8
        tl.store(base, now_idx)
        tl.store(base + 1, now_block)
        first_idx = now_idx
        first_slot = -1
        last_slot = -1
        remain = payload
        going = now_idx < batch
        while going:
            rt = _req_tiles(
                lengths, extra_lengths, now_idx, topk, etopk, BN, MODE_M1, HAS_EXTRA
            )
            rest = rt - now_block
            if remain >= rest + OVERHEAD:
                if now_split > 0:
                    first_slot = next_slot
                    next_slot += 1
                    st = split_table + num_split_reqs * 3
                    tl.store(st, now_idx)
                    tl.store(st + 1, req_slot_start)
                    tl.store(st + 2, next_slot)
                    num_split_reqs += 1
                remain -= rest + OVERHEAD
                now_idx += 1
                now_block = 0
                now_split = 0
                going = now_idx < batch
            else:
                if remain > OVERHEAD:
                    if now_split == 0:
                        req_slot_start = next_slot
                    if now_idx == first_idx:
                        first_slot = next_slot
                    else:
                        last_slot = next_slot
                    next_slot += 1
                    now_block += remain - OVERHEAD
                    now_split += 1
                going = False
        if now_block > 0:
            tl.store(base + 2, now_idx)
            tl.store(base + 3, now_block)
        else:
            last_b = tl.maximum(now_idx - 1, 0)
            rt_last = _req_tiles(
                lengths, extra_lengths, last_b, topk, etopk, BN, MODE_M1, HAS_EXTRA
            )
            tl.store(base + 2, now_idx - 1)
            tl.store(base + 3, rt_last)
        tl.store(base + 4, first_slot)
        tl.store(base + 5, last_slot)


def get_partial_scratch(
    device: torch.device, slots: int, total_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reusable (partial, partial_lse) buffers (fresh during graph capture)."""
    if torch.cuda.is_current_stream_capturing():
        partial = torch.empty(
            (slots, total_heads, HEAD_DIM.value), dtype=torch.float32, device=device
        )
        partial_lse = torch.empty(
            (slots, total_heads), dtype=torch.float32, device=device
        )
        return partial, partial_lse
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = torch.cuda.current_stream(dev_idx).cuda_stream
    key = (dev_idx, stream_ptr)
    need_lse = slots * total_heads
    entry = _SCRATCH_POOL.get(key)
    if entry is None or entry[1].numel() < need_lse:
        if key not in _SCRATCH_POOL and len(_SCRATCH_POOL) >= _MAX_SCRATCH_ENTRIES:
            _SCRATCH_POOL.pop(next(iter(_SCRATCH_POOL)))
        cap = max(need_lse, 2 * PARTS * 128)
        partial_buf = torch.empty(
            (cap * HEAD_DIM.value,), dtype=torch.float32, device=device
        )
        lse_buf = torch.empty((cap,), dtype=torch.float32, device=device)
        entry = (partial_buf, lse_buf)
        _SCRATCH_POOL[key] = entry
    partial_buf, lse_buf = entry
    return (
        partial_buf[: need_lse * HEAD_DIM.value].view(
            slots, total_heads, HEAD_DIM.value
        ),
        lse_buf[:need_lse].view(slots, total_heads),
    )


def get_partial_bf16_scratch(
    device: torch.device, slots: int, total_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reusable BF16 partial output + FP32 partial LSE scratch buffers."""
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty(
                (slots, total_heads, HEAD_DIM.value),
                dtype=torch.bfloat16,
                device=device,
            ),
            torch.empty((slots, total_heads), dtype=torch.float32, device=device),
        )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = torch.cuda.current_stream(dev_idx).cuda_stream
    key = (dev_idx, stream_ptr)
    need_lse = slots * total_heads
    entry = _BF16_SCRATCH_POOL.get(key)
    if entry is None or entry[1].numel() < need_lse:
        if (
            key not in _BF16_SCRATCH_POOL
            and len(_BF16_SCRATCH_POOL) >= _MAX_SCRATCH_ENTRIES
        ):
            _BF16_SCRATCH_POOL.pop(next(iter(_BF16_SCRATCH_POOL)))
        cap = max(need_lse, 3 * PARTS * 128)
        partial_buf = torch.empty(
            (cap * HEAD_DIM.value,), dtype=torch.bfloat16, device=device
        )
        lse_buf = torch.empty((cap,), dtype=torch.float32, device=device)
        entry = (partial_buf, lse_buf)
        _BF16_SCRATCH_POOL[key] = entry
    partial_buf, lse_buf = entry
    return (
        partial_buf[: need_lse * HEAD_DIM.value].view(
            slots, total_heads, HEAD_DIM.value
        ),
        lse_buf[:need_lse].view(slots, total_heads),
    )


def get_or_build_schedule(
    sched_meta,
    device: torch.device,
    parts: int,
    batch: int,
    topk: int,
    etopk: int,
    lengths,
    extra_lengths,
    *,
    mode_m1: bool,
    has_extra: bool,
    bn: int = BLOCK_N.value,
    overhead: int = 1,
    metadata_shape: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    meta_shape = (parts, 1, 8) if metadata_shape is None else metadata_shape
    if (
        sched_meta is not None
        and sched_meta.tile_scheduler_metadata is not None
        and sched_meta.num_splits is not None
        and sched_meta.tile_scheduler_metadata.shape == meta_shape
        and sched_meta.tile_scheduler_metadata.dtype == torch.int32
        and sched_meta.num_splits.shape == (parts, 3)
        and sched_meta.num_splits.dtype == torch.int32
        and sched_meta.tile_scheduler_metadata.device == device
        and sched_meta.num_splits.device == device
    ):
        return sched_meta.tile_scheduler_metadata, sched_meta.num_splits
    metadata = torch.empty(meta_shape, dtype=torch.int32, device=device)
    split_table = torch.empty((parts, 3), dtype=torch.int32, device=device)
    _schedule_fp8[(1,)](
        lengths,
        extra_lengths,
        metadata,
        split_table,
        batch,
        topk,
        etopk,
        parts,
        bn,
        mode_m1,
        has_extra,
        overhead,
        num_warps=1,
    )
    if sched_meta is not None:
        sched_meta.tile_scheduler_metadata = metadata
        sched_meta.num_splits = split_table
    return metadata, split_table
