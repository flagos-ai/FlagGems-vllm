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

"""``top_k_per_row_{decode,prefill}`` with a non-unrolled chunk loop."""


from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.ops.topk import pad_k
from flag_gems.runtime.backend._evas.utils.entry import libentry
from triton.language.extra import evas as tl_evas

from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor

logger = logging.getLogger(__name__)


@triton.jit
def _top_k_per_row_chunk(
    logits,
    stride0,
    stride1,
    local_pid,
    start,
    end,
    off,
    N: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    o = off + tl.arange(0, BLOCK)
    # Window masks may be selected after the read. Padded lanes must also
    # address a valid element of this nonempty row.
    safe_o = tl.where(o < N, o, 0)
    x = tl.load(
        logits + local_pid * stride0 + safe_o * stride1,
        mask=(o < N) & (o >= start) & (o < end),
        other=float("-inf"),
    )
    vals, idxs = tl_evas.topk(x, k=K_PAD, axis=0, largest=True)
    return vals, (idxs + off).to(tl.int32)


@triton.jit
def _top_k_per_row_body(
    logits,
    starts,
    ends,
    indices,
    stride0,
    stride1,
    local_pid,
    N: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    DECODE_NEXT_N: tl.constexpr,
):
    if DECODE_NEXT_N == 0:
        start = tl.load(starts + local_pid)
        end = tl.load(ends + local_pid)
    else:
        start = 0
        end = tl.load(ends + local_pid // DECODE_NEXT_N).to(tl.int32)
        if DECODE_NEXT_N > 1:
            end = tl.maximum(end - DECODE_NEXT_N + local_pid % DECODE_NEXT_N + 1, 0)
    vals, idxs = _top_k_per_row_chunk(
        logits, stride0, stride1, local_pid, start, end, 0, N, K_PAD, BLOCK
    )
    # Reuse chunk temporaries instead of allocating an unrolled copy of the
    # top-k workspace for every vocabulary chunk.
    for c in tl.range(1, NUM_CHUNKS, loop_unroll_factor=1):
        v, i = _top_k_per_row_chunk(
            logits,
            stride0,
            stride1,
            local_pid,
            start,
            end,
            c * BLOCK,
            N,
            K_PAD,
            BLOCK,
        )
        cand_v = tl.interleave(vals, v)
        cand_i = tl.interleave(idxs, i)
        vals, pick = tl_evas.topk(cand_v, k=K_PAD, axis=0, largest=True)
        idxs = tl.gather(cand_i, pick, 0)

    k = tl.arange(0, K_PAD)
    K_VALID = tl.minimum(K, tl.minimum(N, end) - tl.maximum(start, 0))
    K_VALID = tl.maximum(K_VALID, 0)
    in_k = k < K
    write_mask = k < K_VALID
    out_val = tl.where(write_mask, (idxs - start).to(tl.int32), -1)
    # Preserve the lane mask while selecting FLIR's indirect store path.
    out_offset = tl.where(in_k, local_pid * K + k, 0)
    tl.store(
        indices + out_offset,
        out_val,
        mask=in_k,
    )


@libentry()
@triton.jit
def _fill_neg1_tail_kernel(
    indices,
    num_rows,
    K: tl.constexpr,
    START_COL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = START_COL + tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (row < num_rows) & (col < K)
    tl.store(indices + row * K + col, -1, mask=mask)


@libentry()
@triton.jit
def top_k_per_row_kernel(
    logits,
    starts,
    ends,
    indices,
    stride0,
    stride1,
    N: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    DECODE_NEXT_N: tl.constexpr,
):
    _top_k_per_row_body(
        logits,
        starts,
        ends,
        indices,
        stride0,
        stride1,
        tl.program_id(0),
        N,
        K,
        K_PAD,
        BLOCK,
        NUM_CHUNKS,
        DECODE_NEXT_N,
    )


def _dense_zero_offset(t: torch.Tensor) -> torch.Tensor:
    if t.device.type == "lpu" and (not t.is_contiguous() or t.storage_offset() != 0):
        return t.clone(memory_format=torch.contiguous_format)
    return t.contiguous()


def _launch_windowed(logits, starts, ends, indices, num_rows, top_k, decode_next_n=0):
    if num_rows == 0 or top_k == 0:
        return

    indices_view = indices.reshape(num_rows, top_k)
    if indices_view.device.type == "lpu":
        indices_contig = torch.empty(
            (num_rows, top_k), dtype=indices_view.dtype, device=indices_view.device
        )
    else:
        indices_contig = indices_view.contiguous()
    n = logits.shape[1]
    if n == 0:
        block = min(1024, triton.next_power_of_2(top_k))
        with torch_device_fn.device(logits.device):
            _fill_neg1_tail_kernel[(num_rows, triton.cdiv(top_k, block))](
                indices_contig,
                num_rows,
                K=top_k,
                START_COL=0,
                BLOCK=block,
                num_warps=1,
                num_stages=1,
            )
        if indices_contig is not indices_view:
            indices_view.copy_(indices_contig)
        return

    actual_k = min(top_k, n)
    block, k_pad, n_chunks = pad_k(n, actual_k)
    # Leave workspace for window masks and merge candidates on chip.
    block = min(block, max(8192, k_pad))
    n_chunks = triton.cdiv(n, block)
    logits_contig = _dense_zero_offset(logits)
    if starts is not None and starts.dtype != torch.int32:
        starts = cast_tensor(starts, torch.int32)
    if ends.dtype != torch.int32:
        ends = cast_tensor(ends, torch.int32)
    starts_contig = _dense_zero_offset(starts) if starts is not None else None
    ends_contig = _dense_zero_offset(ends)
    with torch_device_fn.device(logits.device):
        top_k_per_row_kernel[(num_rows,)](
            logits_contig,
            starts_contig if starts_contig is not None else ends_contig,
            ends_contig,
            indices_contig,
            logits_contig.stride(0),
            logits_contig.stride(1),
            N=n,
            K=top_k,
            K_PAD=k_pad,
            BLOCK=block,
            NUM_CHUNKS=n_chunks,
            DECODE_NEXT_N=decode_next_n,
        )
        if k_pad < top_k:
            tail_block = min(1024, triton.next_power_of_2(top_k - k_pad))
            _fill_neg1_tail_kernel[(num_rows, triton.cdiv(top_k - k_pad, tail_block))](
                indices_contig,
                num_rows,
                K=top_k,
                START_COL=k_pad,
                BLOCK=tail_block,
                num_warps=1,
                num_stages=1,
            )
    if indices_contig is not indices_view:
        indices_view.copy_(indices_contig)


def top_k_per_row_prefill(
    logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
):
    logger.debug("GEMS_EVAS TOP_K_PER_ROW_PREFILL")
    _launch_windowed(
        logits,
        row_starts,
        row_ends,
        indices,
        num_rows,
        top_k,
    )


def top_k_per_row_decode(
    logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
):
    logger.debug("GEMS_EVAS TOP_K_PER_ROW_DECODE")
    if num_rows == 0 or top_k == 0:
        return
    rows_per_request = max(next_n, 1) if seq_lens.ndim == 1 else 1
    row_ends = seq_lens.reshape(-1)
    if row_ends.numel() < triton.cdiv(num_rows, rows_per_request):
        raise ValueError("seq_lens does not cover the requested decode rows")
    if row_ends.device != logits.device:
        if row_ends.dtype != torch.int32:
            row_ends = torch.tensor(row_ends.tolist(), dtype=torch.int32)
        device_ends = torch.empty_like(row_ends, device=logits.device)
        device_ends.copy_(row_ends)
        row_ends = device_ends
    elif row_ends.dtype != torch.int32:
        row_ends = cast_tensor(row_ends, torch.int32)
    _launch_windowed(
        logits[:num_rows],
        None,
        row_ends,
        indices,
        num_rows,
        top_k,
        decode_next_n=rows_per_request,
    )
