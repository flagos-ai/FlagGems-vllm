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

"""Commit recurrent state snapshots with deterministic last-token semantics."""

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import is_stream_capturing
from flag_gems.runtime.backend._evas.utils.entry import libentry


@libentry()
@triton.jit(do_not_specialize=["N"])
def _fill_neg_one_kernel(
    dst,
    N,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + offsets, tl.full((BLOCK,), -1, dtype=tl.int32), mask=offsets < N)


@triton.jit
def _destinations_kernel(
    cu,
    ids,
    accepted,
    destinations,
    N: tl.constexpr,
    SLOTS: tl.constexpr,
    LENGTH: tl.constexpr,
    TOKENS: tl.constexpr,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    VARLEN: tl.constexpr,
    TABLE: tl.constexpr,
    SPEC: tl.constexpr,
):
    seq = tl.minimum(tl.maximum(tl.program_id(0), 0), N - 1)
    if VARLEN:
        begin = tl.minimum(tl.maximum(tl.load(cu + seq), 0), TOKENS)
        end = tl.minimum(tl.maximum(tl.load(cu + seq + 1), begin), TOKENS)
    else:
        begin = seq * LENGTH
        end = begin + LENGTH
    if end > begin:
        if SPEC:
            first = tl.load(accepted + seq) - 1
        else:
            first = 0
        in_col = (first >= 0).to(tl.int32) * (first < WIDTH).to(tl.int32)
        if in_col != 0:
            initial_slot = tl.load(ids + seq * STRIDE + first)
            if initial_slot > 0:
                if initial_slot < SLOTS:
                    if TABLE:
                        for step in range(end - begin):
                            if step < WIDTH:
                                slot = tl.load(ids + seq * STRIDE + step)
                                if slot > 0:
                                    if slot < SLOTS:
                                        pos = tl.minimum(
                                            tl.maximum(begin + step, 0), TOKENS - 1
                                        )
                                        tl.store(destinations + pos, slot)
                    else:
                        last_pos = tl.minimum(tl.maximum(end - 1, 0), TOKENS - 1)
                        tl.store(destinations + last_pos, initial_slot)


@triton.jit
def _last_writer_kernel(
    destinations,
    last,
    SLOTS: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.minimum(tl.maximum(tl.program_id(0), 0), SLOTS - 1)
    winner = -1
    for base in range(0, TOKENS, BLOCK):
        positions = base + tl.arange(0, BLOCK)
        destination = tl.load(
            destinations + positions, mask=positions < TOKENS, other=-1
        )
        chunk_max = tl.max(tl.where(destination == slot, positions, -1), 0)
        winner = tl.maximum(winner, chunk_max)
    tl.store(last + slot, winner)


@triton.jit
def _commit_kernel(
    state,
    snapshots,
    last,
    SLOTS: tl.constexpr,
    TOKENS: tl.constexpr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    slot = tl.minimum(tl.maximum(tl.program_id(1), 0), SLOTS - 1)
    winner = tl.load(last + slot)
    if winner >= 0:
        winner = tl.minimum(tl.maximum(winner, 0), TOKENS - 1)
        tile = tl.minimum(tl.maximum(tile, 0), tl.cdiv(ELEMENTS, BLOCK) - 1)
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        safe_offsets = tl.minimum(offsets, ELEMENTS - 1)
        values = tl.load(
            snapshots + winner * ELEMENTS + safe_offsets,
            mask=offsets < ELEMENTS,
            other=0,
        )
        tl.store(
            state + slot * ELEMENTS + safe_offsets,
            values,
            mask=offsets < ELEMENTS,
        )


def commit_recurrent_snapshots(
    state,
    snapshots,
    cu_seqlens,
    indices,
    accepted_tokens,
    batch,
    length,
    *,
    table: bool | None = None,
    width: int | None = None,
):
    """Preserve untouched slots and commit the last valid token for each slot."""
    tokens, slots = batch * length, state.shape[0]
    if not tokens or not slots:
        return
    sequences = batch if cu_seqlens is None else cu_seqlens.numel() - 1
    if not sequences:
        return
    is_table = (indices.ndim == 2) if table is None else table
    table_width = (indices.shape[1] if is_table else 1) if width is None else width
    destinations = torch.empty((tokens,), dtype=torch.int32, device=state.device)
    last = torch.empty((slots,), dtype=torch.int32, device=state.device)
    # Eager Torch copies and Triton launches do not share all SDK events.
    # During graph capture only record operations, never wait on the host.
    capturing = is_stream_capturing(state.device)
    if not capturing:
        torch.lpu.synchronize()  # allow-torch-compute
    options = dict(num_warps=1, num_stages=1)
    fill_block = min(512, triton.next_power_of_2(tokens))
    _fill_neg_one_kernel[(triton.cdiv(tokens, fill_block),)](
        destinations,
        N=tokens,
        BLOCK=fill_block,
        **options,
    )
    _destinations_kernel[(sequences,)](
        cu_seqlens,
        indices,
        accepted_tokens,
        destinations,
        N=sequences,
        SLOTS=slots,
        LENGTH=length,
        TOKENS=tokens,
        STRIDE=indices.stride(0),
        WIDTH=table_width,
        VARLEN=cu_seqlens is not None,
        TABLE=is_table,
        SPEC=accepted_tokens is not None,
        **options,
    )
    _last_writer_kernel[(slots,)](
        destinations,
        last,
        SLOTS=slots,
        TOKENS=tokens,
        BLOCK=min(512, triton.next_power_of_2(tokens)),
        **options,
    )
    elements = state.shape[1] * state.shape[2] * state.shape[3]
    block = 512
    tiles = triton.cdiv(elements, block)
    _commit_kernel[(tiles, slots)](
        state,
        snapshots,
        last,
        SLOTS=slots,
        TOKENS=tokens,
        ELEMENTS=elements,
        BLOCK=block,
        **options,
    )
    # Finish the commit before the caller copies state back.
    if not capturing:
        torch.lpu.synchronize()  # allow-torch-compute
