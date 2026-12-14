# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Hygon thinking-budget kernels.

The common one-logits-row-per-request path updates marker state and logits in
one launch. Multiple speculative rows per request use separate launches so
that only one program writes each request's marker cache.
"""

import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry


@triton.jit
def _load_token(history, history_stride, input_ids, first_pos, req_idx, total, pos):
    if pos < total:
        return tl.load(history + req_idx * history_stride + pos)
    return tl.load(input_ids + first_pos + pos - total + 1)


@triton.jit
def _refresh_cache(
    req_idx,
    history,
    history_stride,
    total,
    last_start_ptr,
    last_end_ptr,
    scan_pos_ptr,
    start_ids,
    natural_end_ids,
    START_LEN: tl.constexpr,
    NATURAL_END_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    scan_pos = tl.load(scan_pos_ptr + req_idx)
    last_start = tl.load(last_start_ptr + req_idx)
    last_end = tl.load(last_end_ptr + req_idx)
    if scan_pos > total:
        scan_pos = 0
        last_start = -1
        last_end = -1

    if scan_pos == 0 and last_start < 0 and last_end < 0:
        # Scan newest blocks first. The first block containing either marker
        # supplies the latest relevant positions of both marker kinds.
        offsets = tl.arange(0, BLOCK)
        block_hi = total
        while block_hi > 0 and last_start < 0 and last_end < 0:
            block_lo = tl.maximum(block_hi - BLOCK, 0)
            pos = block_lo + offsets
            start_match = (pos < block_hi) & (pos + START_LEN <= total)
            for j in tl.static_range(0, START_LEN):
                token = tl.load(
                    history + req_idx * history_stride + pos + j,
                    mask=pos + j < total,
                    other=-1,
                )
                start_match &= token == tl.load(start_ids + j)
            end_match = (pos < block_hi) & (pos + NATURAL_END_LEN <= total)
            for j in tl.static_range(0, NATURAL_END_LEN):
                token = tl.load(
                    history + req_idx * history_stride + pos + j,
                    mask=pos + j < total,
                    other=-1,
                )
                end_match &= token == tl.load(natural_end_ids + j)
            last_start = tl.max(tl.where(start_match, pos, -1), 0)
            last_end = tl.max(tl.where(end_match, pos, -1), 0)
            block_hi = block_lo
    else:
        for pos in tl.range(scan_pos, total):
            if pos + START_LEN <= total:
                start_match = True
                for j in tl.static_range(0, START_LEN):
                    start_match &= tl.load(
                        history + req_idx * history_stride + pos + j
                    ) == tl.load(start_ids + j)
                if start_match:
                    last_start = pos
            if pos + NATURAL_END_LEN <= total:
                end_match = True
                for j in tl.static_range(0, NATURAL_END_LEN):
                    end_match &= tl.load(
                        history + req_idx * history_stride + pos + j
                    ) == tl.load(natural_end_ids + j)
                if end_match:
                    last_end = pos

    tl.store(last_start_ptr + req_idx, last_start)
    tl.store(last_end_ptr + req_idx, last_end)
    max_len = tl.maximum(START_LEN, NATURAL_END_LEN)
    tl.store(scan_pos_ptr + req_idx, tl.maximum(total - (max_len - 1), 0))
    return last_start, last_end


@triton.jit
def _cache_kernel(
    req_ids,
    budgets,
    history,
    history_stride,
    lengths,
    last_start,
    last_end,
    scan_pos,
    start_ids,
    natural_end_ids,
    START_LEN: tl.constexpr,
    NATURAL_END_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req_idx = tl.load(req_ids + tl.program_id(0))
    if tl.load(budgets + req_idx) >= 0:
        _refresh_cache(
            req_idx,
            history,
            history_stride,
            tl.load(lengths + req_idx),
            last_start,
            last_end,
            scan_pos,
            start_ids,
            natural_end_ids,
            START_LEN,
            NATURAL_END_LEN,
            BLOCK,
        )


@triton.jit
def _apply_kernel(
    logits,
    logits_stride,
    mapping,
    budgets,
    history,
    history_stride,
    lengths,
    input_ids,
    local_positions,
    last_start_ptr,
    last_end_ptr,
    scan_pos_ptr,
    start_ids,
    natural_end_ids,
    forced_end_ids,
    START_LEN: tl.constexpr,
    NATURAL_END_LEN: tl.constexpr,
    END_LEN: tl.constexpr,
    FUSED_CACHE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req_idx = tl.load(mapping + row)
    budget = tl.load(budgets + req_idx)
    if budget < 0:
        return
    local_pos = tl.load(local_positions + row)
    first_pos = row - local_pos
    total = tl.load(lengths + req_idx)
    effective_len = total + local_pos

    if FUSED_CACHE:
        last_start, last_end = _refresh_cache(
            req_idx,
            history,
            history_stride,
            total,
            last_start_ptr,
            last_end_ptr,
            scan_pos_ptr,
            start_ids,
            natural_end_ids,
            START_LEN,
            NATURAL_END_LEN,
            BLOCK,
        )
    else:
        last_start = tl.load(last_start_ptr + req_idx)
        last_end = tl.load(last_end_ptr + req_idx)

    # Include markers crossing from committed history into speculative input.
    for pos in tl.range(
        tl.maximum(total - START_LEN + 1, 0), effective_len - START_LEN + 1
    ):
        match = True
        for j in tl.static_range(0, START_LEN):
            match &= _load_token(
                history, history_stride, input_ids, first_pos, req_idx, total, pos + j
            ) == tl.load(start_ids + j)
        if match:
            last_start = pos
    for pos in tl.range(
        tl.maximum(total - NATURAL_END_LEN + 1, 0),
        effective_len - NATURAL_END_LEN + 1,
    ):
        match = True
        for j in tl.static_range(0, NATURAL_END_LEN):
            match &= _load_token(
                history, history_stride, input_ids, first_pos, req_idx, total, pos + j
            ) == tl.load(natural_end_ids + j)
        if match:
            last_end = pos

    if last_start < 0 or last_start <= last_end:
        return
    if effective_len - (last_start + START_LEN) < budget:
        return

    prefix_len = 0
    for count in tl.static_range(1, END_LEN):
        if count <= effective_len:
            match = True
            suffix = effective_len - count
            for j in tl.static_range(0, END_LEN):
                if j < count:
                    match &= _load_token(
                        history,
                        history_stride,
                        input_ids,
                        first_pos,
                        req_idx,
                        total,
                        suffix + j,
                    ) == tl.load(forced_end_ids + j)
            if match:
                prefix_len = count
    token_id = tl.load(forced_end_ids + prefix_len)
    tl.store(logits + row * logits_stride + token_id, 1.0e9)


_cache_entry = libentry()(_cache_kernel)
_apply_entry = libentry()(_apply_kernel)


def apply_thinking_budget(
    logits,
    req_ids,
    expanded_idx_mapping,
    thinking_token_budget,
    all_token_ids,
    total_len,
    input_ids,
    expanded_local_pos,
    cached_last_start,
    cached_last_end,
    cached_scan_pos,
    reasoning_start_token_ids,
    natural_reasoning_end_token_ids,
    reasoning_end_token_ids,
):
    if logits.device.type == "cpu":
        raise NotImplementedError("apply_thinking_budget requires an accelerator")
    if logits.stride(1) != 1 or all_token_ids.stride(1) != 1:
        raise ValueError("logits and all_token_ids require unit column stride")

    num_rows = logits.shape[0]
    start_len = reasoning_start_token_ids.shape[0]
    natural_end_len = natural_reasoning_end_token_ids.shape[0]
    end_len = reasoning_end_token_ids.shape[0]
    one_row_per_request = (
        req_ids is expanded_idx_mapping and req_ids.shape[0] == num_rows
    )

    with runtime.torch_device_fn.device(logits.device):
        if not one_row_per_request and req_ids.shape[0]:
            _cache_entry[(req_ids.shape[0],)](
                req_ids,
                thinking_token_budget,
                all_token_ids,
                all_token_ids.stride(0),
                total_len,
                cached_last_start,
                cached_last_end,
                cached_scan_pos,
                reasoning_start_token_ids,
                natural_reasoning_end_token_ids,
                START_LEN=start_len,
                NATURAL_END_LEN=natural_end_len,
                BLOCK=1024,
                num_warps=4,
                num_stages=1,
            )
        if num_rows:
            _apply_entry[(num_rows,)](
                logits,
                logits.stride(0),
                expanded_idx_mapping,
                thinking_token_budget,
                all_token_ids,
                all_token_ids.stride(0),
                total_len,
                input_ids,
                expanded_local_pos,
                cached_last_start,
                cached_last_end,
                cached_scan_pos,
                reasoning_start_token_ids,
                natural_reasoning_end_token_ids,
                reasoning_end_token_ids,
                START_LEN=start_len,
                NATURAL_END_LEN=natural_end_len,
                END_LEN=end_len,
                FUSED_CACHE=one_row_per_request,
                BLOCK=1024,
                num_warps=4,
                num_stages=1,
            )
