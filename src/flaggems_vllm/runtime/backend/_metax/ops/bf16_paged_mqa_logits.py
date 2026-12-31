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


"""Device-side work partitioning for C550 BF16 paged MQA decode."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.bf16_paged_mqa_logits import _clean_logits_kernel
from flaggems_vllm.ops.bf16_paged_mqa_logits import bf16_paged_mqa_logits as _generic

_PAGE_SIZE = 64
# Enough virtual partitions to divide a full 64-row decode across 104 CUs.
_VIRTUAL_SLOTS = 32 * 104
_MAX_WORKERS = 4 * 104


@lru_cache(maxsize=None)
def _is_c550(device):
    return runtime.torch_device_fn.get_device_name(device) == "MetaX C550"


@triton.jit
def _schedule_decode(
    lengths,
    schedule,
    active,
    capacity,
    ROWS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
):
    rows = tl.arange(0, BLOCK_ROWS)
    length = tl.load(lengths + rows, rows < ROWS, other=0)
    tiles = tl.cdiv(tl.minimum(tl.maximum(length, 0), capacity), 256)
    ends = tl.cumsum(tiles, axis=0)
    total = tl.sum(tiles, axis=0)
    slots = tl.program_id(0) * BLOCK_SLOTS + tl.arange(0, BLOCK_SLOTS)
    work = slots * (total // SLOTS) + tl.minimum(slots, total % SLOTS)
    preceding = (work[:, None] >= ends[None, :]) & (rows[None, :] < ROWS)
    row = tl.sum(preceding.to(tl.int32), axis=1)
    before = tl.sum(tl.where(preceding, tiles[None, :], 0), axis=1)
    offset = tl.where(row < ROWS, work - before, 0)
    # The final entry is a sentinel so a consumer can read a half-open range.
    tl.store(schedule + 2 * slots, row, slots <= SLOTS)
    tl.store(schedule + 2 * slots + 1, offset, slots <= SLOTS)
    if tl.program_id(0) == 0:
        tl.store(active, tl.minimum(total, SLOTS))


@triton.jit
def _score_page_range(
    q, cache, weights, pages, logits, row, first, last, length, columns, page_stride
):
    heads = tl.arange(0, 32)
    features = tl.arange(0, 128)
    lane = tl.arange(0, 64)
    query = tl.load(q + row * 4096 + heads[:, None] * 128 + features[None, :])
    weight = tl.load(weights + row * 32 + heads)
    for logical in range(first, last):
        physical = tl.load(pages + row * page_stride + logical).to(tl.int64)
        position = logical * 64 + lane
        keys = tl.load(
            cache + physical * 8192 + lane[:, None] * 128 + features[None, :],
            position[:, None] < length,
            other=0,
        )
        dot = tl.dot(query, tl.trans(keys))
        score = tl.sum(tl.maximum(dot, 0.0) * weight[:, None], axis=0)
        tl.store(logits + row * columns + position, score, position < length)


@triton.jit
def _scheduled_bf16_paged_mqa(
    q,
    cache,
    weights,
    lengths,
    pages,
    schedule,
    active,
    logits,
    columns,
    page_stride,
    ROWS: tl.constexpr,
    WORKERS: tl.constexpr,
):
    worker = tl.program_id(0)
    count = tl.load(active)
    start = worker * count // WORKERS
    stop = (worker + 1) * count // WORKERS
    if start < stop:
        row = tl.load(schedule + start * 2)
        first = tl.load(schedule + start * 2 + 1)
        end_row = tl.load(schedule + stop * 2)
        end_tile = tl.load(schedule + stop * 2 + 1)
        while (row < end_row) | ((row == end_row) & (first < end_tile)):
            length = tl.load(lengths + row, row < ROWS, other=0)
            length = tl.minimum(tl.maximum(length, 0), columns)
            last = tl.cdiv(length, 256)
            last = tl.where(row == end_row, tl.minimum(last, end_tile), last)
            if first < last:
                _score_page_range(
                    q,
                    cache,
                    weights,
                    pages,
                    logits,
                    row,
                    first * 4,
                    tl.minimum(last * 4, tl.cdiv(length, 64)),
                    length,
                    columns,
                    page_stride,
                )
            row += 1
            first = 0


def bf16_paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_table,
    schedule_metadata,
    max_context_len,
    clean_logits=False,
    logits_dtype=torch.float32,
):
    """Schedule eligible C550 decode rows using their live device lengths.

    The public schedule_metadata argument retains the generic API's semantics.
    This provider builds its own schedule on the current stream.
    """
    rows = q.shape[0]
    if not (
        8 <= rows <= 64
        and 8192 < max_context_len <= 66560
        and q.shape[1:] == (1, 32, 128)
        and q.dtype == kv_cache.dtype == torch.bfloat16
        and kv_cache.shape[1:] == (_PAGE_SIZE, 1, 128)
        and weights.shape == (rows, 32)
        and weights.dtype == logits_dtype == torch.float32
        and context_lens.shape == (rows, 1)
        and block_table.ndim == 2
        and block_table.shape[0] == rows
        and block_table.shape[1] * _PAGE_SIZE >= max_context_len
        and block_table.stride(1) == 1
        and context_lens.dtype == block_table.dtype == torch.int32
        and all(x.is_contiguous() for x in (q, kv_cache, weights, context_lens))
        and _is_c550(q.device)
    ):
        return _generic(
            q,
            kv_cache,
            weights,
            context_lens,
            block_table,
            schedule_metadata,
            max_context_len,
            clean_logits,
            logits_dtype,
        )

    schedule = torch.empty((_VIRTUAL_SLOTS + 1, 2), dtype=torch.int32, device=q.device)
    active = torch.empty((), dtype=torch.int32, device=q.device)
    logits = torch.empty((rows, max_context_len), dtype=logits_dtype, device=q.device)
    _schedule_decode[(triton.cdiv(_VIRTUAL_SLOTS + 1, 64),)](
        context_lens,
        schedule,
        active,
        max_context_len,
        ROWS=rows,
        BLOCK_ROWS=triton.next_power_of_2(rows),
        SLOTS=_VIRTUAL_SLOTS,
        BLOCK_SLOTS=64,
        num_warps=4,
    )
    workers = min(_MAX_WORKERS, rows * triton.cdiv(max_context_len, 2048))
    _scheduled_bf16_paged_mqa[(workers,)](
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        schedule,
        active,
        logits,
        max_context_len,
        block_table.stride(0),
        ROWS=rows,
        WORKERS=workers,
        num_warps=4,
        num_stages=1,
    )
    if clean_logits:
        _clean_logits_kernel[(rows, triton.cdiv(max_context_len, 256))](
            logits,
            context_lens,
            max_context_len,
            BLOCK=256,
            num_warps=4,
        )
    return logits
