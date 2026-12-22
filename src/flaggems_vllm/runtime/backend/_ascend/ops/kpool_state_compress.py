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

"""Ascend 910B implementation of paged KPool state write and compression.

``GET_FLAGGEMS_VERSION`` is read on every call: ``v0`` runs pure Triton without
importing TLE extensions, ``v1`` adds ``tle.load(..., is_async=True)`` and 2D
burst load + UB tile reuse via ``tle.dsa.extract_slice`` on aligned
power-of-two pool chunks, and ``v2`` intentionally executes the ``v1`` path.
The caller owns unique destination slots and must not recycle a historical row
that this invocation still needs to read.
"""

from __future__ import annotations

import importlib
import os
import threading

import torch
import triton
import triton.language as tl

LAST_DISPATCH: dict[str, object] = {}
_CORE_COUNTS: dict[tuple[str, int | None], int] = {}
_TLE_LOCK = threading.Lock()
tle = None


def _load_tle():
    """Lazily import Triton TLE language primitives on Ascend v1/v2 calls."""
    global tle
    if tle is None:
        with _TLE_LOCK:
            if tle is None:
                try:
                    tle = importlib.import_module("triton.experimental.tle.language")
                except ImportError as exc:
                    raise RuntimeError(
                        "Ascend kpool_state_compress v1/v2 requires "
                        "triton.experimental.tle.language (set "
                        "GET_FLAGGEMS_VERSION=v0 for the pure-Triton path)"
                    ) from exc
    return tle


def _host_next_power_of_2(value: int) -> int:
    """Return the smallest power of two >= positive integer ``value``."""
    return 1 << (value - 1).bit_length()


def _host_cdiv(value: int, divisor: int) -> int:
    """Ceiling integer division without extra Triton host wrapper overhead."""
    return (value + divisor - 1) // divisor


def _ascend_core_count(device: torch.device) -> int:
    """Query physical Ascend AIV core count once per device."""
    key = (device.type, device.index)
    count = _CORE_COUNTS.get(key)
    if count is None:
        device_idx = 0 if device.index is None else device.index
        props = triton.runtime.driver.active.utils.get_device_properties(device_idx)
        count = max(1, int(props.get("num_vectorcore", props.get("num_aicore", 1))))
        _CORE_COUNTS[key] = count
    return count


def _validate_args(
    state_cache,
    indexer_cache,
    k,
    gate_score,
    ape,
    positions,
    cum_query_lens,
    seq_lens,
    state_slot_mapping,
    state_block_table,
    indexer_slot_mapping,
    index_kpool,
) -> None:
    """Validate Ascend device placement, shapes, dtypes, and non-negative strides."""
    tensors = (
        state_cache,
        indexer_cache,
        k,
        gate_score,
        ape,
        positions,
        cum_query_lens,
        seq_lens,
        state_slot_mapping,
        state_block_table,
        indexer_slot_mapping,
    )
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("all tensors must be on one device")
    if k.device.type != "npu":
        raise ValueError("Ascend kpool_state_compress requires NPU tensors")
    if (
        not isinstance(index_kpool, int)
        or isinstance(index_kpool, bool)
        or index_kpool <= 0
    ):
        raise ValueError("index_kpool must be a positive integer")
    if k.ndim != 2 or gate_score.shape != k.shape or k.shape[1] == 0:
        raise ValueError("k and gate_score must have equal [tokens, channels] shape")
    num_tokens, head_dim = k.shape
    if (
        state_cache.ndim != 3
        or state_cache.shape[-1] != 2 * head_dim
        or not state_cache.shape[0]
        or not state_cache.shape[1]
    ):
        raise ValueError("state_cache must be [blocks, block_size, 2*channels]")
    if (
        indexer_cache.ndim not in (3, 4)
        or indexer_cache.shape[-1] != head_dim
        or (indexer_cache.ndim == 4 and indexer_cache.shape[2] != 1)
    ):
        raise ValueError("indexer_cache must be [blocks, block_size, (1,), channels]")
    if not indexer_cache.shape[0] or not indexer_cache.shape[1]:
        raise ValueError("indexer_cache requires nonzero storage")
    if ape.ndim != 2 or ape.shape[0] < index_kpool or ape.shape[1] != head_dim:
        raise ValueError("ape must contain [pool, channels]")
    for meta in (positions, state_slot_mapping, indexer_slot_mapping):
        if meta.ndim != 1 or meta.numel() != num_tokens:
            raise ValueError("token metadata must have exactly tokens entries")
    if (
        cum_query_lens.ndim != 1
        or seq_lens.ndim != 1
        or cum_query_lens.shape != seq_lens.shape
    ):
        raise ValueError("cum_query_lens and seq_lens must have equal 1D shapes")
    if (
        state_block_table.ndim != 2
        or state_block_table.shape[0] != cum_query_lens.numel()
        or state_block_table.shape[1] == 0
    ):
        raise ValueError("state_block_table must be [requests, positive pages]")
    for meta in (
        positions,
        cum_query_lens,
        seq_lens,
        state_slot_mapping,
        state_block_table,
        indexer_slot_mapping,
    ):
        if meta.dtype not in (torch.int32, torch.int64):
            raise ValueError("metadata must be int32 or int64")
    for data in (state_cache, indexer_cache, k, gate_score, ape):
        if data.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("data must use fp32, fp16 or bf16")
    if any(min(tensor.stride()) < 0 for tensor in tensors):
        raise ValueError("negative strides are unsupported")


@triton.jit
def _load_masked(ptr, mask, USE_TLE: tl.constexpr):
    """Load masked data, attaching the TLE async-load hint on the Ascend v1 path."""
    if USE_TLE:
        return tle.load(ptr, mask=mask, other=0, is_async=True)
    return tl.load(ptr, mask=mask, other=0)


@triton.jit
def _compress_token_ascend(
    state_ptr,
    indexer_ptr,
    k_ptr,
    gate_ptr,
    ape_ptr,
    cum_q_ptr,
    seq_len_ptr,
    block_table_ptr,
    token_idx,
    idx_slot,
    token_pos,
    last_query_end,
    query_ends,
    num_tokens,
    bt_req_stride,
    state_num_blocks,
    state_max_pages,
    dim_offs,
    dim_mask,
    pool_offs,
    pool_mask,
    STATE_BS: tl.constexpr,
    INDEXER_BS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    REQ_POW2: tl.constexpr,
    USE_ASYNC_TLE: tl.constexpr,
):
    """Gather one token's pool window, apply softmax(gate + ape), and store into indexer_cache."""
    if REQ_POW2 == 1:
        req_id = 0
        query_end = last_query_end
        prev_end = 0
    else:
        req_id = tl.sum((token_idx >= query_ends).to(tl.int32), 0)
        query_end = tl.load(cum_q_ptr + req_id)
        prev_end = tl.load(cum_q_ptr + (req_id - 1), mask=req_id > 0, other=0)
    seq_len = tl.load(seq_len_ptr + req_id).to(tl.int32)
    req_start = seq_len - (query_end - prev_end)
    win_start = token_pos - (POOL_SIZE - 1)
    if (win_start >= req_start) & (token_pos < seq_len):
        # Scalar all-current fast path skips block-table lookup and paged history gather.
        src_rows = tl.minimum(
            tl.maximum(prev_end + win_start - req_start + pool_offs, 0), num_tokens - 1
        )
        cur_mask = pool_mask[:, None] & dim_mask[None, :]
        pool_k = _load_masked(
            k_ptr + src_rows[:, None] * HEAD_DIM + dim_offs[None, :],
            cur_mask,
            USE_ASYNC_TLE,
        ).to(tl.float32)
        pool_gate = _load_masked(
            gate_ptr + src_rows[:, None] * HEAD_DIM + dim_offs[None, :],
            cur_mask,
            USE_ASYNC_TLE,
        ).to(tl.float32)
    else:
        pool_pos = token_pos - (POOL_SIZE - 1 - pool_offs)
        eff_pos = tl.maximum(pool_pos, 0)
        is_current = (pool_pos >= req_start) & (pool_pos < seq_len)
        src_rows = tl.minimum(
            tl.maximum(prev_end + eff_pos - req_start, 0), num_tokens - 1
        )
        cur_mask = pool_mask[:, None] & is_current[:, None] & dim_mask[None, :]
        cur_k = _load_masked(
            k_ptr + src_rows[:, None] * HEAD_DIM + dim_offs[None, :],
            cur_mask,
            USE_ASYNC_TLE,
        ).to(tl.float32)
        cur_gate = _load_masked(
            gate_ptr + src_rows[:, None] * HEAD_DIM + dim_offs[None, :],
            cur_mask,
            USE_ASYNC_TLE,
        ).to(tl.float32)
        page_idx = tl.minimum(eff_pos // STATE_BS, state_max_pages - 1)
        phys_blk = tl.load(
            block_table_ptr + req_id * bt_req_stride + page_idx, mask=pool_mask, other=0
        ).to(tl.int64)
        phys_blk = tl.minimum(tl.maximum(phys_blk, 0), state_num_blocks - 1)
        hist_base = phys_blk[:, None] * (STATE_BS * 2 * HEAD_DIM) + (
            eff_pos % STATE_BS
        )[:, None] * (2 * HEAD_DIM)
        hist_mask = pool_mask[:, None] & (~is_current)[:, None] & dim_mask[None, :]
        hist_k = _load_masked(
            state_ptr + hist_base + dim_offs[None, :], hist_mask, USE_ASYNC_TLE
        ).to(tl.float32)
        hist_gate = _load_masked(
            state_ptr + hist_base + (HEAD_DIM + dim_offs[None, :]),
            hist_mask,
            USE_ASYNC_TLE,
        ).to(tl.float32)
        pool_k = tl.where(is_current[:, None], cur_k, hist_k)
        pool_gate = tl.where(is_current[:, None], cur_gate, hist_gate)
    ape_vals = _load_masked(
        ape_ptr + pool_offs[:, None] * HEAD_DIM + dim_offs[None, :],
        pool_mask[:, None] & dim_mask[None, :],
        USE_ASYNC_TLE,
    ).to(tl.float32)
    scores = tl.where(pool_mask[:, None], pool_gate + ape_vals, -float("inf"))
    exp_scores = tl.exp(scores - tl.max(scores, 0)[None, :])
    compressed = tl.sum(exp_scores * pool_k, 0) / tl.sum(exp_scores, 0)
    idx_base = (
        idx_slot // INDEXER_BS * (INDEXER_BS * HEAD_DIM)
        + idx_slot % INDEXER_BS * HEAD_DIM
    )
    tl.store(indexer_ptr + idx_base + dim_offs, compressed, mask=dim_mask)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_reqs",
        "bt_req_stride",
        "state_num_slots",
        "indexer_num_slots",
        "state_num_blocks",
        "state_max_pages",
    ]
)
def _kpool_state_compress_ascend_kernel(
    state_ptr,
    indexer_ptr,
    k_ptr,
    gate_ptr,
    ape_ptr,
    pos_ptr,
    cum_q_ptr,
    seq_len_ptr,
    state_slot_ptr,
    block_table_ptr,
    idx_slot_ptr,
    num_tokens,
    num_reqs,
    bt_req_stride,
    state_num_slots,
    indexer_num_slots,
    state_num_blocks,
    state_max_pages,
    STATE_BS: tl.constexpr,
    INDEXER_BS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_P: tl.constexpr,
    REQ_POW2: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
    USE_ASYNC_TLE: tl.constexpr,
):
    """Write contiguous current K/gate rows into paged state_cache and compress windows.

    Runtime dimensions and cache capacities use ``do_not_specialize`` so cache-size
    changes reuse the compiled binary without JIT misses.
    """
    group_idx = tl.program_id(0)
    dim_offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    dim_mask = dim_offs < HEAD_DIM
    last_query_end = tl.load(cum_q_ptr + (num_reqs - 1))

    # Ascend v1 fast path: for power-of-two pools (POOL_SIZE == BLOCK_P <= 8) with
    # TOKENS_PER_PROG >= BLOCK_P, load [BLOCK_P, BLOCK_D] once via async 2D MTE2 burst,
    # extract 1D rows via tle.dsa.extract_slice for contiguous 1D MTE3 state writes, and
    # reuse UB-resident tiles directly on aligned current-chunk windows.
    USE_CHUNK_TLE: tl.constexpr = (
        USE_ASYNC_TLE
        and (POOL_SIZE == BLOCK_P)
        and (TOKENS_PER_PROG >= BLOCK_P)
        and (BLOCK_P <= 8)
    )
    if USE_CHUNK_TLE:
        pool_offs = tl.arange(0, BLOCK_P)
        pool_mask = pool_offs < POOL_SIZE
        req_offs = tl.arange(0, REQ_POW2)
        query_ends = (
            tl.load(cum_q_ptr + req_offs, mask=req_offs < num_reqs, other=2147483647)
            if REQ_POW2 > 1
            else last_query_end
        )
        for chunk_idx in range(0, TOKENS_PER_PROG // BLOCK_P):
            chunk_base = group_idx * TOKENS_PER_PROG + chunk_idx * BLOCK_P
            token_offs = chunk_base + pool_offs
            in_bounds = token_offs < num_tokens
            k_chunk = tle.load(
                k_ptr + token_offs[:, None] * HEAD_DIM + dim_offs[None, :],
                mask=in_bounds[:, None] & dim_mask[None, :],
                other=0,
                is_async=True,
            )
            gate_chunk = tle.load(
                gate_ptr + token_offs[:, None] * HEAD_DIM + dim_offs[None, :],
                mask=in_bounds[:, None] & dim_mask[None, :],
                other=0,
                is_async=True,
            )
            for row_idx in tl.static_range(BLOCK_P):
                token_idx = chunk_base + row_idx
                state_slot = tl.load(
                    state_slot_ptr + token_idx, mask=token_idx < num_tokens, other=-1
                ).to(tl.int64)
                state_valid = (
                    (token_idx < num_tokens)
                    & (token_idx < last_query_end)
                    & (state_slot >= 0)
                    & (state_slot < state_num_slots)
                )
                safe_slot = tl.where(state_valid, state_slot, 0)
                state_base = safe_slot // STATE_BS * (STATE_BS * 2 * HEAD_DIM) + (
                    safe_slot % STATE_BS
                ) * (2 * HEAD_DIM)
                k_row = tl.reshape(
                    tle.dsa.extract_slice(k_chunk, [row_idx, 0], [1, BLOCK_D], [1, 1]),
                    (BLOCK_D,),
                )
                gate_row = tl.reshape(
                    tle.dsa.extract_slice(
                        gate_chunk, [row_idx, 0], [1, BLOCK_D], [1, 1]
                    ),
                    (BLOCK_D,),
                )
                tl.store(
                    state_ptr + state_base + dim_offs,
                    k_row,
                    mask=state_valid & dim_mask,
                )
                tl.store(
                    state_ptr + state_base + (HEAD_DIM + dim_offs),
                    gate_row,
                    mask=state_valid & dim_mask,
                )

            last_token = chunk_base + (BLOCK_P - 1)
            last_slot = tl.load(
                idx_slot_ptr + last_token, mask=last_token < num_tokens, other=-1
            ).to(tl.int64)
            last_pos = tl.load(
                pos_ptr + last_token, mask=last_token < num_tokens, other=-1
            ).to(tl.int32)
            has_early = False
            for early_idx in tl.static_range(BLOCK_P - 1):
                early_tok = chunk_base + early_idx
                early_slot = tl.load(
                    idx_slot_ptr + early_tok, mask=early_tok < num_tokens, other=-1
                ).to(tl.int64)
                early_pos = tl.load(
                    pos_ptr + early_tok, mask=early_tok < num_tokens, other=-1
                ).to(tl.int32)
                has_early = has_early | (
                    (early_tok < num_tokens)
                    & (early_tok < last_query_end)
                    & (early_slot >= 0)
                    & (early_slot < indexer_num_slots)
                    & (early_pos >= 0)
                )
            last_valid = (
                (last_token < num_tokens)
                & (last_token < last_query_end)
                & (last_slot >= 0)
                & (last_slot < indexer_num_slots)
                & (last_pos >= 0)
            )
            fast_done = (~has_early) & (~last_valid)
            if (~has_early) & last_valid:
                if REQ_POW2 == 1:
                    fast_req = 0
                    fast_qend = last_query_end
                    fast_prev = 0
                else:
                    fast_req = tl.sum((last_token >= query_ends).to(tl.int32), 0)
                    fast_qend = tl.load(cum_q_ptr + fast_req)
                    fast_prev = tl.load(
                        cum_q_ptr + (fast_req - 1), mask=fast_req > 0, other=0
                    )
                fast_seq = tl.load(seq_len_ptr + fast_req).to(tl.int32)
                fast_start = fast_seq - (fast_qend - fast_prev)
                fast_win = last_pos - (POOL_SIZE - 1)
                if (
                    (fast_win >= fast_start)
                    & (last_pos < fast_seq)
                    & (fast_prev + fast_win - fast_start == chunk_base)
                ):
                    fast_ape = tle.load(
                        ape_ptr + pool_offs[:, None] * HEAD_DIM + dim_offs[None, :],
                        mask=dim_mask[None, :],
                        other=0,
                        is_async=True,
                    ).to(tl.float32)
                    fast_scores = gate_chunk.to(tl.float32) + fast_ape
                    fast_exp = tl.exp(fast_scores - tl.max(fast_scores, 0)[None, :])
                    fast_comp = tl.sum(fast_exp * k_chunk.to(tl.float32), 0) / tl.sum(
                        fast_exp, 0
                    )
                    fast_base = (
                        last_slot // INDEXER_BS * (INDEXER_BS * HEAD_DIM)
                        + last_slot % INDEXER_BS * HEAD_DIM
                    )
                    tl.store(
                        indexer_ptr + fast_base + dim_offs, fast_comp, mask=dim_mask
                    )
                    fast_done = True
            if not fast_done:
                for local_idx in range(0, BLOCK_P):
                    token_idx = chunk_base + local_idx
                    idx_slot = tl.load(
                        idx_slot_ptr + token_idx, mask=token_idx < num_tokens, other=-1
                    ).to(tl.int64)
                    token_pos = tl.load(
                        pos_ptr + token_idx, mask=token_idx < num_tokens, other=-1
                    ).to(tl.int32)
                    if (
                        (token_idx < num_tokens)
                        & (token_idx < last_query_end)
                        & (idx_slot >= 0)
                        & (idx_slot < indexer_num_slots)
                        & (token_pos >= 0)
                    ):
                        _compress_token_ascend(
                            state_ptr,
                            indexer_ptr,
                            k_ptr,
                            gate_ptr,
                            ape_ptr,
                            cum_q_ptr,
                            seq_len_ptr,
                            block_table_ptr,
                            token_idx,
                            idx_slot,
                            token_pos,
                            last_query_end,
                            query_ends,
                            num_tokens,
                            bt_req_stride,
                            state_num_blocks,
                            state_max_pages,
                            dim_offs,
                            dim_mask,
                            pool_offs,
                            pool_mask,
                            STATE_BS,
                            INDEXER_BS,
                            HEAD_DIM,
                            POOL_SIZE,
                            REQ_POW2,
                            USE_ASYNC_TLE,
                        )
        return

    # General Ascend path (v0, non-power-of-two or long pools, or TOKENS_PER_PROG < BLOCK_P).
    for local_idx in range(0, TOKENS_PER_PROG):
        token_idx = group_idx * TOKENS_PER_PROG + local_idx
        state_slot = tl.load(
            state_slot_ptr + token_idx, mask=token_idx < num_tokens, other=-1
        ).to(tl.int64)
        state_valid = (
            (token_idx < num_tokens)
            & (token_idx < last_query_end)
            & (state_slot >= 0)
            & (state_slot < state_num_slots)
        )
        safe_slot = tl.where(state_valid, state_slot, 0)
        state_base = safe_slot // STATE_BS * (STATE_BS * 2 * HEAD_DIM) + (
            safe_slot % STATE_BS
        ) * (2 * HEAD_DIM)
        k_vec = _load_masked(
            k_ptr + token_idx * HEAD_DIM + dim_offs,
            (token_idx < num_tokens) & dim_mask,
            USE_ASYNC_TLE,
        )
        gate_vec = _load_masked(
            gate_ptr + token_idx * HEAD_DIM + dim_offs,
            (token_idx < num_tokens) & dim_mask,
            USE_ASYNC_TLE,
        )
        tl.store(state_ptr + state_base + dim_offs, k_vec, mask=state_valid & dim_mask)
        tl.store(
            state_ptr + state_base + (HEAD_DIM + dim_offs),
            gate_vec,
            mask=state_valid & dim_mask,
        )

    if POOL_SIZE == 1:
        for local_idx in range(0, TOKENS_PER_PROG):
            token_idx = group_idx * TOKENS_PER_PROG + local_idx
            idx_slot = tl.load(
                idx_slot_ptr + token_idx, mask=token_idx < num_tokens, other=-1
            ).to(tl.int64)
            token_pos = tl.load(
                pos_ptr + token_idx, mask=token_idx < num_tokens, other=-1
            ).to(tl.int32)
            if (
                (token_idx < num_tokens)
                & (token_idx < last_query_end)
                & (idx_slot >= 0)
                & (idx_slot < indexer_num_slots)
                & (token_pos >= 0)
            ):
                key_vec = _load_masked(
                    k_ptr + token_idx * HEAD_DIM + dim_offs, dim_mask, USE_ASYNC_TLE
                ).to(tl.float32)
                gate_val = _load_masked(
                    gate_ptr + token_idx * HEAD_DIM + dim_offs, dim_mask, USE_ASYNC_TLE
                ).to(tl.float32)
                ape_vec = _load_masked(ape_ptr + dim_offs, dim_mask, USE_ASYNC_TLE).to(
                    tl.float32
                )
                compressed = tl.where(
                    tl.abs(gate_val + ape_vec) < float("inf"), key_vec, float("nan")
                )
                idx_base = (
                    idx_slot // INDEXER_BS * (INDEXER_BS * HEAD_DIM)
                    + idx_slot % INDEXER_BS * HEAD_DIM
                )
                tl.store(indexer_ptr + idx_base + dim_offs, compressed, mask=dim_mask)
    else:
        req_offs = tl.arange(0, REQ_POW2)
        query_ends = (
            tl.load(cum_q_ptr + req_offs, mask=req_offs < num_reqs, other=2147483647)
            if REQ_POW2 > 1
            else last_query_end
        )
        pool_offs = tl.arange(0, BLOCK_P)
        pool_mask = pool_offs < POOL_SIZE
        for local_idx in range(0, TOKENS_PER_PROG):
            token_idx = group_idx * TOKENS_PER_PROG + local_idx
            idx_slot = tl.load(
                idx_slot_ptr + token_idx, mask=token_idx < num_tokens, other=-1
            ).to(tl.int64)
            token_pos = tl.load(
                pos_ptr + token_idx, mask=token_idx < num_tokens, other=-1
            ).to(tl.int32)
            if (
                (token_idx < num_tokens)
                & (token_idx < last_query_end)
                & (idx_slot >= 0)
                & (idx_slot < indexer_num_slots)
                & (token_pos >= 0)
            ):
                _compress_token_ascend(
                    state_ptr,
                    indexer_ptr,
                    k_ptr,
                    gate_ptr,
                    ape_ptr,
                    cum_q_ptr,
                    seq_len_ptr,
                    block_table_ptr,
                    token_idx,
                    idx_slot,
                    token_pos,
                    last_query_end,
                    query_ends,
                    num_tokens,
                    bt_req_stride,
                    state_num_blocks,
                    state_max_pages,
                    dim_offs,
                    dim_mask,
                    pool_offs,
                    pool_mask,
                    STATE_BS,
                    INDEXER_BS,
                    HEAD_DIM,
                    POOL_SIZE,
                    REQ_POW2,
                    USE_ASYNC_TLE,
                )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_reqs",
        "state_num_slots",
        "indexer_num_slots",
        "state_blk_s",
        "state_off_s",
        "state_dim_s",
        "idx_blk_s",
        "idx_off_s",
        "idx_dim_s",
    ]
)
def _scatter_strided_back_ascend_kernel(
    state_out_ptr,
    indexer_out_ptr,
    indexer_contig_ptr,
    k_ptr,
    gate_ptr,
    pos_ptr,
    cum_q_ptr,
    state_slot_ptr,
    idx_slot_ptr,
    num_tokens,
    num_reqs,
    state_num_slots,
    indexer_num_slots,
    state_blk_s,
    state_off_s,
    state_dim_s,
    idx_blk_s,
    idx_off_s,
    idx_dim_s,
    STATE_BS: tl.constexpr,
    INDEXER_BS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WRITE_STATE: tl.constexpr,
    WRITE_INDEXER: tl.constexpr,
):
    """Scatter only valid written rows into strided outputs on AIV (avoids AICPU ViewCopyAiCpu)."""
    token_idx = tl.program_id(0)
    dim_offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    dim_mask = dim_offs < HEAD_DIM
    last_query_end = tl.load(cum_q_ptr + (num_reqs - 1))
    if (token_idx >= num_tokens) | (token_idx >= last_query_end):
        return
    if WRITE_STATE:
        state_slot = tl.load(state_slot_ptr + token_idx).to(tl.int64)
        if (state_slot >= 0) & (state_slot < state_num_slots):
            k_row = tl.load(
                k_ptr + token_idx * HEAD_DIM + dim_offs, mask=dim_mask, other=0
            )
            gate_row = tl.load(
                gate_ptr + token_idx * HEAD_DIM + dim_offs, mask=dim_mask, other=0
            )
            state_base = (
                state_slot // STATE_BS * state_blk_s
                + state_slot % STATE_BS * state_off_s
            )
            tl.store(
                state_out_ptr + state_base + dim_offs * state_dim_s,
                k_row,
                mask=dim_mask,
            )
            tl.store(
                state_out_ptr + state_base + (HEAD_DIM + dim_offs) * state_dim_s,
                gate_row,
                mask=dim_mask,
            )
    if WRITE_INDEXER:
        idx_slot = tl.load(idx_slot_ptr + token_idx).to(tl.int64)
        token_pos = tl.load(pos_ptr + token_idx).to(tl.int32)
        if (idx_slot >= 0) & (idx_slot < indexer_num_slots) & (token_pos >= 0):
            src_base = (
                idx_slot // INDEXER_BS * (INDEXER_BS * HEAD_DIM)
                + idx_slot % INDEXER_BS * HEAD_DIM
            )
            idx_vals = tl.load(
                indexer_contig_ptr + src_base + dim_offs, mask=dim_mask, other=0
            )
            dst_base = (
                idx_slot // INDEXER_BS * idx_blk_s + idx_slot % INDEXER_BS * idx_off_s
            )
            tl.store(
                indexer_out_ptr + dst_base + dim_offs * idx_dim_s,
                idx_vals,
                mask=dim_mask,
            )


def kpool_state_compress(
    state_cache,
    indexer_cache,
    k,
    gate_score,
    ape,
    positions,
    cum_query_lens,
    seq_lens,
    state_slot_mapping,
    state_block_table,
    indexer_slot_mapping,
    index_kpool,
) -> None:
    """Mutate state and indexer caches in place on Ascend and return None.

    Invalid output slots are ignored. Requests with zero query length are allowed.
    Tokens beyond the last cumulative query end are padding and skip both cache writes.
    """
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    _validate_args(
        state_cache,
        indexer_cache,
        k,
        gate_score,
        ape,
        positions,
        cum_query_lens,
        seq_lens,
        state_slot_mapping,
        state_block_table,
        indexer_slot_mapping,
        index_kpool,
    )

    num_tokens, head_dim = k.shape
    num_reqs = cum_query_lens.numel()
    use_tle = version != "v0"
    LAST_DISPATCH.clear()
    LAST_DISPATCH.update(
        requested_version=version,
        implementation="v1" if use_tle else "v0",
        tle_async_load=use_tle,
        platform="npu",
    )
    if num_tokens == 0 or num_reqs == 0:
        return None

    # Triton-Ascend fails BlockPtrAnalysis on singleton reduction axes:
    # pad the tile axis to 2 and mask out the extra row.
    block_p = max(2, _host_next_power_of_2(index_kpool))
    pool_tile_budget = 1024
    if block_p > pool_tile_budget:
        raise ValueError(
            f"pool axis exceeds the Ascend per-program reduction bound ({pool_tile_budget})"
        )
    if use_tle:
        _load_tle()

    # Choose channel tile BLOCK_D within Ascend UB pool budget (power of two).
    block_d = min(
        128, _host_next_power_of_2(head_dim), max(1, pool_tile_budget // block_p)
    )
    block_d = 1 << (block_d.bit_length() - 1)
    grid_d = _host_cdiv(head_dim, block_d)
    num_cores = _ascend_core_count(k.device)

    # Size tokens-per-program from UB work budget, requiring >=2 waves on Ascend AIV cores.
    work_budget = 4096 if (block_p <= 4 and head_dim % 16 == 0) else 2048
    tokens_per_prog = min(
        8, _host_next_power_of_2(num_tokens), max(1, work_budget // (block_p * block_d))
    )
    min_programs = 2 * num_cores
    if _host_cdiv(num_tokens, tokens_per_prog) * grid_d < min_programs:
        target_tokens = max(1, (num_tokens * grid_d) // min_programs)
        tokens_per_prog = min(tokens_per_prog, 1 << (target_tokens.bit_length() - 1))
    grid = (_host_cdiv(num_tokens, tokens_per_prog), grid_d)

    # Non-unit inner strides trigger scalarized MTE2 gathers and AICPU ViewCopyAiCpu
    # on PyTorch copy_(). Normalize read-side tensors on AIV, run the contiguous main
    # kernel, and scatter only written rows back via an AIV kernel.
    orig_state, orig_indexer = state_cache, indexer_cache
    write_state = not orig_state.is_contiguous()
    write_indexer = not orig_indexer.is_contiguous()
    state_contig = orig_state if not write_state else orig_state.contiguous()
    indexer_contig = (
        orig_indexer
        if not write_indexer
        else torch.empty(
            orig_indexer.shape, dtype=orig_indexer.dtype, device=orig_indexer.device
        )
    )
    k_contig, gate_contig, ape_contig = (
        tensor if tensor.is_contiguous() else tensor.contiguous()
        for tensor in (k, gate_score, ape)
    )
    pos_contig, cum_q_contig, seq_contig, sslot_contig, islot_contig = (
        tensor if tensor.is_contiguous() else tensor.contiguous()
        for tensor in (
            positions,
            cum_query_lens,
            seq_lens,
            state_slot_mapping,
            indexer_slot_mapping,
        )
    )
    bt_contig = (
        state_block_table
        if state_block_table.stride(1) == 1
        else state_block_table.contiguous()
    )

    _kpool_state_compress_ascend_kernel[grid](
        state_contig,
        indexer_contig,
        k_contig,
        gate_contig,
        ape_contig,
        pos_contig,
        cum_q_contig,
        seq_contig,
        sslot_contig,
        bt_contig,
        islot_contig,
        num_tokens,
        num_reqs,
        bt_contig.stride(0),
        state_contig.shape[0] * state_contig.shape[1],
        indexer_contig.shape[0] * indexer_contig.shape[1],
        state_contig.shape[0],
        bt_contig.shape[1],
        state_contig.shape[1],
        indexer_contig.shape[1],
        head_dim,
        index_kpool,
        block_d,
        block_p,
        _host_next_power_of_2(num_reqs),
        tokens_per_prog,
        use_tle,
        multibuffer=False,
    )
    if write_state or write_indexer:
        scatter_block_d = min(128, _host_next_power_of_2(head_dim))
        _scatter_strided_back_ascend_kernel[
            (num_tokens, _host_cdiv(head_dim, scatter_block_d))
        ](
            orig_state,
            orig_indexer,
            indexer_contig,
            k_contig,
            gate_contig,
            pos_contig,
            cum_q_contig,
            sslot_contig,
            islot_contig,
            num_tokens,
            num_reqs,
            orig_state.shape[0] * orig_state.shape[1],
            orig_indexer.shape[0] * orig_indexer.shape[1],
            *orig_state.stride(),
            orig_indexer.stride(0),
            orig_indexer.stride(1),
            orig_indexer.stride(-1),
            orig_state.shape[1],
            orig_indexer.shape[1],
            head_dim,
            scatter_block_d,
            write_state,
            write_indexer,
            multibuffer=False,
        )
    return None


glm5_next_kpool_state_compress_and_write_cache_triton = kpool_state_compress
