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

"""Hygon DCU (gfx936) implementation of paged KPool state write and compression.

``GET_FLAGGEMS_VERSION`` is read on every call: ``v0`` uses compact ``kernarg``
specialization for contiguous layouts, unsigned slot div/mod, and scalar
all-current / single-request fast paths without importing TLE extensions, ``v1``
adds ``tle.extract_tile`` register-tile reuse for singleton pools and aligned
power-of-two prefill windows, and ``v2`` intentionally executes the ``v1`` path.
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
    """Lazily import Triton TLE language primitives on Hygon v1/v2 calls."""
    global tle
    if tle is None:
        with _TLE_LOCK:
            if tle is None:
                try:
                    tle = importlib.import_module("triton.experimental.tle.language")
                except ImportError as exc:
                    raise RuntimeError(
                        "Hygon kpool_state_compress v1/v2 requires "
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


def _hygon_cu_count(device: torch.device) -> int:
    """Query physical Hygon DCU compute-unit count once per device."""
    key = (device.type, device.index)
    count = _CORE_COUNTS.get(key)
    if count is None:
        device_idx = 0 if device.index is None else device.index
        count = max(
            1, int(torch.cuda.get_device_properties(device_idx).multi_processor_count)
        )
        _CORE_COUNTS[key] = count
    return count


def _is_packed_layout(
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
) -> bool:
    """Check whether all tensors use unit inner strides (compact contiguous layout)."""
    return state_block_table.stride(1) == 1 and all(
        tensor.is_contiguous()
        for tensor in (
            state_cache,
            indexer_cache,
            k,
            gate_score,
            ape,
            positions,
            cum_query_lens,
            seq_lens,
            state_slot_mapping,
            indexer_slot_mapping,
        )
    )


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
    """Validate Hygon device placement, shapes, dtypes, and non-negative strides."""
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
    if k.device.type != "cuda" or not torch.version.hip:
        raise ValueError("Hygon kpool_state_compress requires HIP/DCU tensors")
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
def _paged_slot_offset(slot, BLOCK_SIZE: tl.constexpr, blk_stride, off_stride):
    """Map non-negative slot index via uint64 div/mod so power-of-two lowers to shift/mask."""
    slot_u64 = slot.to(tl.uint64)
    return (slot_u64 // BLOCK_SIZE).to(tl.int64) * blk_stride + (
        slot_u64 % BLOCK_SIZE
    ).to(tl.int64) * off_stride


@triton.jit
def _compress_token_hygon(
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
    num_tokens,
    num_reqs,
    k_row_s,
    k_dim_s,
    gate_row_s,
    gate_dim_s,
    ape_pool_s,
    ape_dim_s,
    state_blk_s,
    state_off_s,
    state_dim_s,
    idx_blk_s,
    idx_off_s,
    idx_dim_s,
    cum_q_s,
    seq_s,
    bt_req_s,
    bt_page_s,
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
):
    """Gather one token's pool window, apply softmax(gate + ape), and store into indexer_cache."""
    if REQ_POW2 == 1:
        req_id = 0
        query_end = last_query_end
        prev_end = 0
    else:
        req_offs = tl.arange(0, REQ_POW2)
        query_ends = tl.load(
            cum_q_ptr + req_offs * cum_q_s, mask=req_offs < num_reqs, other=2147483647
        )
        req_id = tl.sum((token_idx >= query_ends).to(tl.int32), 0)
        query_end = tl.load(cum_q_ptr + req_id * cum_q_s)
        prev_end = tl.load(cum_q_ptr + (req_id - 1) * cum_q_s, mask=req_id > 0, other=0)
    seq_len = tl.load(seq_len_ptr + req_id * seq_s).to(tl.int64)
    req_start = seq_len - (query_end - prev_end)
    win_start = token_pos - (POOL_SIZE - 1)
    if (win_start >= req_start) & (token_pos < seq_len):
        # Scalar all-current fast path avoids block-table and paged history loads.
        src_rows = tl.minimum(
            tl.maximum(prev_end + win_start - req_start + pool_offs, 0), num_tokens - 1
        )
        cur_mask = pool_mask[:, None] & dim_mask[None, :]
        pool_k = tl.load(
            k_ptr + src_rows[:, None] * k_row_s + dim_offs[None, :] * k_dim_s,
            mask=cur_mask,
            other=0,
        ).to(tl.float32)
        pool_gate = tl.load(
            gate_ptr + src_rows[:, None] * gate_row_s + dim_offs[None, :] * gate_dim_s,
            mask=cur_mask,
            other=0,
        ).to(tl.float32)
    else:
        pool_pos = token_pos - (POOL_SIZE - 1 - pool_offs)
        eff_pos = tl.maximum(pool_pos, 0)
        is_current = (pool_pos >= req_start) & (pool_pos < seq_len)
        src_rows = tl.minimum(
            tl.maximum(prev_end + eff_pos - req_start, 0), num_tokens - 1
        )
        cur_mask = pool_mask[:, None] & is_current[:, None] & dim_mask[None, :]
        cur_k = tl.load(
            k_ptr + src_rows[:, None] * k_row_s + dim_offs[None, :] * k_dim_s,
            mask=cur_mask,
            other=0,
        ).to(tl.float32)
        cur_gate = tl.load(
            gate_ptr + src_rows[:, None] * gate_row_s + dim_offs[None, :] * gate_dim_s,
            mask=cur_mask,
            other=0,
        ).to(tl.float32)
        page_idx = tl.minimum(eff_pos // STATE_BS, state_max_pages - 1)
        phys_blk = tl.load(
            block_table_ptr + req_id * bt_req_s + page_idx * bt_page_s,
            mask=pool_mask,
            other=0,
        ).to(tl.int64)
        phys_blk = tl.minimum(tl.maximum(phys_blk, 0), state_num_blocks - 1)
        hist_base = (
            phys_blk[:, None] * state_blk_s
            + (eff_pos % STATE_BS)[:, None] * state_off_s
        )
        hist_mask = pool_mask[:, None] & (~is_current)[:, None] & dim_mask[None, :]
        hist_k = tl.load(
            state_ptr + hist_base + dim_offs[None, :] * state_dim_s,
            mask=hist_mask,
            other=0,
        ).to(tl.float32)
        hist_gate = tl.load(
            state_ptr + hist_base + (HEAD_DIM + dim_offs[None, :]) * state_dim_s,
            mask=hist_mask,
            other=0,
        ).to(tl.float32)
        pool_k = tl.where(is_current[:, None], cur_k, hist_k)
        pool_gate = tl.where(is_current[:, None], cur_gate, hist_gate)
    ape_vals = tl.load(
        ape_ptr + pool_offs[:, None] * ape_pool_s + dim_offs[None, :] * ape_dim_s,
        mask=pool_mask[:, None] & dim_mask[None, :],
        other=0,
    ).to(tl.float32)
    scores = tl.where(pool_mask[:, None], pool_gate + ape_vals, -float("inf"))
    exp_scores = tl.exp(scores - tl.max(scores, 0)[None, :])
    compressed = tl.sum(exp_scores * pool_k, 0) / tl.sum(exp_scores, 0)
    idx_base = _paged_slot_offset(idx_slot, INDEXER_BS, idx_blk_s, idx_off_s)
    tl.store(indexer_ptr + idx_base + dim_offs * idx_dim_s, compressed, mask=dim_mask)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_reqs",
        "state_num_slots",
        "indexer_num_slots",
        "state_num_blocks",
        "state_max_pages",
        "bt_req_s",
        "k_row_s_arg",
        "k_dim_s_arg",
        "gate_row_s_arg",
        "gate_dim_s_arg",
        "ape_pool_s_arg",
        "ape_dim_s_arg",
        "state_blk_s_arg",
        "state_off_s_arg",
        "state_dim_s_arg",
        "idx_blk_s_arg",
        "idx_off_s_arg",
        "idx_dim_s_arg",
        "pos_s_arg",
        "cum_q_s_arg",
        "seq_s_arg",
        "sslot_s_arg",
        "bt_page_s_arg",
        "islot_s_arg",
    ]
)
def _kpool_state_compress_hygon_kernel(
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
    k_row_s_arg,
    k_dim_s_arg,
    gate_row_s_arg,
    gate_dim_s_arg,
    ape_pool_s_arg,
    ape_dim_s_arg,
    state_blk_s_arg,
    state_off_s_arg,
    state_dim_s_arg,
    idx_blk_s_arg,
    idx_off_s_arg,
    idx_dim_s_arg,
    pos_s_arg,
    cum_q_s_arg,
    seq_s_arg,
    sslot_s_arg,
    bt_req_s,
    bt_page_s_arg,
    islot_s_arg,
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
    IS_CONTIGUOUS: tl.constexpr,
    USE_TILE_TLE: tl.constexpr,
):
    """Write current K/gate rows into paged state_cache and compress valid pool windows.

    When ``IS_CONTIGUOUS`` is True, callers pass ``None`` for compile-time-known strides
    so Triton omits them from the GPU ``kernarg`` buffer. Cache capacities and
    non-contiguous strides are ``do_not_specialize`` runtime values to prevent JIT
    variant explosion.
    """
    group_idx = tl.program_id(0)
    dim_offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    dim_mask = dim_offs < HEAD_DIM

    k_row_s = HEAD_DIM if IS_CONTIGUOUS else k_row_s_arg
    k_dim_s = 1 if IS_CONTIGUOUS else k_dim_s_arg
    gate_row_s = HEAD_DIM if IS_CONTIGUOUS else gate_row_s_arg
    gate_dim_s = 1 if IS_CONTIGUOUS else gate_dim_s_arg
    ape_pool_s = HEAD_DIM if IS_CONTIGUOUS else ape_pool_s_arg
    ape_dim_s = 1 if IS_CONTIGUOUS else ape_dim_s_arg
    state_blk_s = STATE_BS * 2 * HEAD_DIM if IS_CONTIGUOUS else state_blk_s_arg
    state_off_s = 2 * HEAD_DIM if IS_CONTIGUOUS else state_off_s_arg
    state_dim_s = 1 if IS_CONTIGUOUS else state_dim_s_arg
    idx_blk_s = INDEXER_BS * HEAD_DIM if IS_CONTIGUOUS else idx_blk_s_arg
    idx_off_s = HEAD_DIM if IS_CONTIGUOUS else idx_off_s_arg
    idx_dim_s = 1 if IS_CONTIGUOUS else idx_dim_s_arg
    pos_s = 1 if IS_CONTIGUOUS else pos_s_arg
    cum_q_s = 1 if IS_CONTIGUOUS else cum_q_s_arg
    seq_s = 1 if IS_CONTIGUOUS else seq_s_arg
    sslot_s = 1 if IS_CONTIGUOUS else sslot_s_arg
    bt_page_s = 1 if IS_CONTIGUOUS else bt_page_s_arg
    islot_s = 1 if IS_CONTIGUOUS else islot_s_arg

    last_query_end = tl.load(cum_q_ptr + (num_reqs - 1) * cum_q_s)

    # Single-token CTA fast path (TOKENS_PER_PROG == 1): issue metadata and 1D K/G loads
    # in parallel, write state without a 2D broadcast, and exit early when no output.
    if TOKENS_PER_PROG == 1:
        token_idx = group_idx
        in_bounds = token_idx < num_tokens
        state_slot = tl.load(
            state_slot_ptr + token_idx * sslot_s, mask=in_bounds, other=-1
        ).to(tl.int64)
        idx_slot = tl.load(
            idx_slot_ptr + token_idx * islot_s, mask=in_bounds, other=-1
        ).to(tl.int64)
        token_pos = tl.load(pos_ptr + token_idx * pos_s, mask=in_bounds, other=-1).to(
            tl.int64
        )
        k_vec = tl.load(
            k_ptr + token_idx * k_row_s + dim_offs * k_dim_s,
            mask=in_bounds & dim_mask,
            other=0,
        )
        gate_vec = tl.load(
            gate_ptr + token_idx * gate_row_s + dim_offs * gate_dim_s,
            mask=in_bounds & dim_mask,
            other=0,
        )
        active = in_bounds & (token_idx < last_query_end)
        state_valid = active & (state_slot >= 0) & (state_slot < state_num_slots)
        state_base = _paged_slot_offset(
            tl.where(state_valid, state_slot, 0), STATE_BS, state_blk_s, state_off_s
        )
        tl.store(
            state_ptr + state_base + dim_offs * state_dim_s,
            k_vec,
            mask=state_valid & dim_mask,
        )
        tl.store(
            state_ptr + state_base + (HEAD_DIM + dim_offs) * state_dim_s,
            gate_vec,
            mask=state_valid & dim_mask,
        )
        if not (
            active & (idx_slot >= 0) & (idx_slot < indexer_num_slots) & (token_pos >= 0)
        ):
            return
        if POOL_SIZE == 1:
            ape_vec = tl.load(
                ape_ptr + dim_offs * ape_dim_s, mask=dim_mask, other=0
            ).to(tl.float32)
            compressed = tl.where(
                tl.abs(gate_vec.to(tl.float32) + ape_vec) < float("inf"),
                k_vec.to(tl.float32),
                float("nan"),
            )
            idx_base = _paged_slot_offset(idx_slot, INDEXER_BS, idx_blk_s, idx_off_s)
            tl.store(
                indexer_ptr + idx_base + dim_offs * idx_dim_s, compressed, mask=dim_mask
            )
            return
        pool_offs = tl.arange(0, BLOCK_P)
        _compress_token_hygon(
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
            num_tokens,
            num_reqs,
            k_row_s,
            k_dim_s,
            gate_row_s,
            gate_dim_s,
            ape_pool_s,
            ape_dim_s,
            state_blk_s,
            state_off_s,
            state_dim_s,
            idx_blk_s,
            idx_off_s,
            idx_dim_s,
            cum_q_s,
            seq_s,
            bt_req_s,
            bt_page_s,
            state_num_blocks,
            state_max_pages,
            dim_offs,
            dim_mask,
            pool_offs,
            pool_offs < POOL_SIZE,
            STATE_BS,
            INDEXER_BS,
            HEAD_DIM,
            POOL_SIZE,
            REQ_POW2,
        )
        return

    # Multi-token CTA path: load [TOKENS_PER_PROG, BLOCK_D] K/G once and store into state_cache.
    token_offs = group_idx * TOKENS_PER_PROG + tl.arange(0, TOKENS_PER_PROG)
    in_bounds = token_offs < num_tokens
    state_slots = tl.load(
        state_slot_ptr + token_offs * sslot_s, mask=in_bounds, other=-1
    ).to(tl.int64)
    tile_mask = in_bounds[:, None] & dim_mask[None, :]
    k_tile = tl.load(
        k_ptr + token_offs[:, None] * k_row_s + dim_offs[None, :] * k_dim_s,
        mask=tile_mask,
        other=0,
    )
    gate_tile = tl.load(
        gate_ptr + token_offs[:, None] * gate_row_s + dim_offs[None, :] * gate_dim_s,
        mask=tile_mask,
        other=0,
    )
    active = in_bounds & (token_offs < last_query_end)
    state_valid = active & (state_slots >= 0) & (state_slots < state_num_slots)
    state_bases = _paged_slot_offset(
        tl.where(state_valid, state_slots, 0), STATE_BS, state_blk_s, state_off_s
    )[:, None]
    tl.store(
        state_ptr + state_bases + dim_offs[None, :] * state_dim_s,
        k_tile,
        mask=state_valid[:, None] & dim_mask[None, :],
    )
    tl.store(
        state_ptr + state_bases + (HEAD_DIM + dim_offs[None, :]) * state_dim_s,
        gate_tile,
        mask=state_valid[:, None] & dim_mask[None, :],
    )

    if POOL_SIZE == 1:
        for row_idx in tl.static_range(TOKENS_PER_PROG):
            token_idx = group_idx * TOKENS_PER_PROG + row_idx
            idx_slot = tl.load(
                idx_slot_ptr + token_idx * islot_s,
                mask=token_idx < num_tokens,
                other=-1,
            ).to(tl.int64)
            token_pos = tl.load(
                pos_ptr + token_idx * pos_s, mask=token_idx < num_tokens, other=-1
            ).to(tl.int64)
            if (
                (token_idx < num_tokens)
                & (token_idx < last_query_end)
                & (idx_slot >= 0)
                & (idx_slot < indexer_num_slots)
                & (token_pos >= 0)
            ):
                if USE_TILE_TLE:
                    # Reuse loaded [TOKENS_PER_PROG, BLOCK_D] tiles via TLE row extraction.
                    key_vec = tl.reshape(
                        tle.extract_tile(k_tile, [row_idx, 0], [1, BLOCK_D]), (BLOCK_D,)
                    ).to(tl.float32)
                    gate_val = tl.reshape(
                        tle.extract_tile(gate_tile, [row_idx, 0], [1, BLOCK_D]),
                        (BLOCK_D,),
                    ).to(tl.float32)
                else:
                    key_vec = tl.load(
                        k_ptr + token_idx * k_row_s + dim_offs * k_dim_s,
                        mask=dim_mask,
                        other=0,
                    ).to(tl.float32)
                    gate_val = tl.load(
                        gate_ptr + token_idx * gate_row_s + dim_offs * gate_dim_s,
                        mask=dim_mask,
                        other=0,
                    ).to(tl.float32)
                ape_vec = tl.load(
                    ape_ptr + dim_offs * ape_dim_s, mask=dim_mask, other=0
                ).to(tl.float32)
                compressed = tl.where(
                    tl.abs(gate_val + ape_vec) < float("inf"), key_vec, float("nan")
                )
                idx_base = _paged_slot_offset(
                    idx_slot, INDEXER_BS, idx_blk_s, idx_off_s
                )
                tl.store(
                    indexer_ptr + idx_base + dim_offs * idx_dim_s,
                    compressed,
                    mask=dim_mask,
                )
        return

    pool_offs = tl.arange(0, BLOCK_P)
    pool_mask = pool_offs < POOL_SIZE

    # Hygon v1 aligned-window TLE fast path: when POOL_SIZE == BLOCK_P == TOKENS_PER_PROG
    # and only the group's final token produces an aligned current-chunk window, reuse
    # k_tile/gate_tile via tle.extract_tile and return before the fallback loop.
    if USE_TILE_TLE and (POOL_SIZE == BLOCK_P) and (TOKENS_PER_PROG == BLOCK_P):
        last_token = group_idx * TOKENS_PER_PROG + (TOKENS_PER_PROG - 1)
        last_slot = tl.load(
            idx_slot_ptr + last_token * islot_s, mask=last_token < num_tokens, other=-1
        ).to(tl.int64)
        last_pos = tl.load(
            pos_ptr + last_token * pos_s, mask=last_token < num_tokens, other=-1
        ).to(tl.int64)
        has_early = False
        for early_idx in tl.static_range(TOKENS_PER_PROG - 1):
            early_tok = group_idx * TOKENS_PER_PROG + early_idx
            early_slot = tl.load(
                idx_slot_ptr + early_tok * islot_s,
                mask=early_tok < num_tokens,
                other=-1,
            ).to(tl.int64)
            early_pos = tl.load(
                pos_ptr + early_tok * pos_s, mask=early_tok < num_tokens, other=-1
            ).to(tl.int64)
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
        if (~has_early) & (~last_valid):
            return
        if (~has_early) & last_valid:
            if REQ_POW2 == 1:
                fast_req = 0
                fast_qend = last_query_end
                fast_prev = 0
            else:
                req_offs = tl.arange(0, REQ_POW2)
                query_ends = tl.load(
                    cum_q_ptr + req_offs * cum_q_s,
                    mask=req_offs < num_reqs,
                    other=2147483647,
                )
                fast_req = tl.sum((last_token >= query_ends).to(tl.int32), 0)
                fast_qend = tl.load(cum_q_ptr + fast_req * cum_q_s)
                fast_prev = tl.load(
                    cum_q_ptr + (fast_req - 1) * cum_q_s, mask=fast_req > 0, other=0
                )
            fast_seq = tl.load(seq_len_ptr + fast_req * seq_s).to(tl.int64)
            fast_start = fast_seq - (fast_qend - fast_prev)
            fast_win = last_pos - (POOL_SIZE - 1)
            if (
                (fast_win >= fast_start)
                & (last_pos < fast_seq)
                & (fast_prev + fast_win - fast_start == group_idx * TOKENS_PER_PROG)
            ):
                pool_k = tle.extract_tile(k_tile, [0, 0], [BLOCK_P, BLOCK_D]).to(
                    tl.float32
                )
                pool_gate = tle.extract_tile(gate_tile, [0, 0], [BLOCK_P, BLOCK_D]).to(
                    tl.float32
                )
                ape_vals = tl.load(
                    ape_ptr
                    + pool_offs[:, None] * ape_pool_s
                    + dim_offs[None, :] * ape_dim_s,
                    mask=dim_mask[None, :],
                    other=0,
                ).to(tl.float32)
                scores = pool_gate + ape_vals
                exp_scores = tl.exp(scores - tl.max(scores, 0)[None, :])
                compressed = tl.sum(exp_scores * pool_k, 0) / tl.sum(exp_scores, 0)
                fast_base = _paged_slot_offset(
                    last_slot, INDEXER_BS, idx_blk_s, idx_off_s
                )
                tl.store(
                    indexer_ptr + fast_base + dim_offs * idx_dim_s,
                    compressed,
                    mask=dim_mask,
                )
                return

    # General fallback loop (v0, unaligned/history/dense windows).
    for local_idx in range(0, TOKENS_PER_PROG):
        token_idx = group_idx * TOKENS_PER_PROG + local_idx
        idx_slot = tl.load(
            idx_slot_ptr + token_idx * islot_s, mask=token_idx < num_tokens, other=-1
        ).to(tl.int64)
        token_pos = tl.load(
            pos_ptr + token_idx * pos_s, mask=token_idx < num_tokens, other=-1
        ).to(tl.int64)
        if (
            (token_idx < num_tokens)
            & (token_idx < last_query_end)
            & (idx_slot >= 0)
            & (idx_slot < indexer_num_slots)
            & (token_pos >= 0)
        ):
            _compress_token_hygon(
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
                num_tokens,
                num_reqs,
                k_row_s,
                k_dim_s,
                gate_row_s,
                gate_dim_s,
                ape_pool_s,
                ape_dim_s,
                state_blk_s,
                state_off_s,
                state_dim_s,
                idx_blk_s,
                idx_off_s,
                idx_dim_s,
                cum_q_s,
                seq_s,
                bt_req_s,
                bt_page_s,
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
    """Mutate state and indexer caches in place on Hygon DCU and return None.

    Arbitrary positive strides are honored directly without intermediate copies.
    Invalid output slots are ignored, requests with zero query length are allowed,
    and tokens beyond the last cumulative query end skip both cache writes.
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
        tle_extract_tile=use_tle,
        platform="cuda",
    )
    if num_tokens == 0 or num_reqs == 0:
        return None

    block_p = _host_next_power_of_2(index_kpool)
    pool_tile_budget = 8192
    if block_p > pool_tile_budget:
        raise ValueError(
            f"pool axis exceeds the Hygon per-program reduction bound ({pool_tile_budget})"
        )
    if use_tle:
        _load_tle()

    # Choose channel tile BLOCK_D within register pool budget (power of two).
    block_d = min(
        128, _host_next_power_of_2(head_dim), max(1, pool_tile_budget // block_p)
    )
    block_d = 1 << (block_d.bit_length() - 1)
    grid_d = _host_cdiv(head_dim, block_d)
    num_cus = _hygon_cu_count(k.device)

    # Size tokens-per-program from work budget, requiring >=1 wave across physical CUs.
    tokens_per_prog = min(
        4, _host_next_power_of_2(num_tokens), max(1, 2048 // (block_p * block_d))
    )
    if _host_cdiv(num_tokens, tokens_per_prog) * grid_d < num_cus:
        target_tokens = max(1, (num_tokens * grid_d) // num_cus)
        tokens_per_prog = min(tokens_per_prog, 1 << (target_tokens.bit_length() - 1))
    grid = (_host_cdiv(num_tokens, tokens_per_prog), grid_d)

    # For compact layouts, pass None for compile-time-known strides so Triton omits them
    # from the GPU kernarg buffer (reducing cold-L2 kernarg latency on small launches).
    is_contiguous = _is_packed_layout(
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
    if is_contiguous:
        stride_args = (None,) * 16 + (state_block_table.stride(0), None, None)
    else:
        stride_args = (
            *k.stride(),
            *gate_score.stride(),
            *ape.stride(),
            *state_cache.stride(),
            indexer_cache.stride(0),
            indexer_cache.stride(1),
            indexer_cache.stride(-1),
            positions.stride(0),
            cum_query_lens.stride(0),
            seq_lens.stride(0),
            state_slot_mapping.stride(0),
            *state_block_table.stride(),
            indexer_slot_mapping.stride(0),
        )

    # Use 1 warp (64 lanes) when the reduction tile fits <=512 elements to eliminate
    # cross-warp LDS traffic during softmax reductions; use 4 warps for larger tiles.
    num_warps = 1 if (block_p * block_d <= 512) else 4
    _kpool_state_compress_hygon_kernel[grid](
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
        num_tokens,
        num_reqs,
        *stride_args,
        state_cache.shape[0] * state_cache.shape[1],
        indexer_cache.shape[0] * indexer_cache.shape[1],
        state_cache.shape[0],
        state_block_table.shape[1],
        state_cache.shape[1],
        indexer_cache.shape[1],
        head_dim,
        index_kpool,
        block_d,
        block_p,
        _host_next_power_of_2(num_reqs),
        tokens_per_prog,
        is_contiguous,
        use_tle,
        num_warps=num_warps,
        num_stages=1,
    )
    return None


glm5_next_kpool_state_compress_and_write_cache_triton = kpool_state_compress
