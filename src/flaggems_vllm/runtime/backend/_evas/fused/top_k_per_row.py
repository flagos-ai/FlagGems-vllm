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
):
    start = tl.load(starts + local_pid)
    end = tl.load(ends + local_pid)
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
    )


def _dense_zero_offset(t: torch.Tensor) -> torch.Tensor:
    if t.device.type == "lpu" and (not t.is_contiguous() or t.storage_offset() != 0):
        return t.clone(memory_format=torch.contiguous_format)
    return t.contiguous()


def _launch_windowed(logits, starts, ends, indices, num_rows, top_k, tag):
    logger.debug("GEMS EVAS %s (ev.topk)", tag)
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
    starts_contig = _dense_zero_offset(starts)
    ends_contig = _dense_zero_offset(ends)
    with torch_device_fn.device(logits.device):
        top_k_per_row_kernel[(num_rows,)](
            logits_contig,
            starts_contig,
            ends_contig,
            indices_contig,
            logits_contig.stride(0),
            logits_contig.stride(1),
            N=n,
            K=top_k,
            K_PAD=k_pad,
            BLOCK=block,
            NUM_CHUNKS=n_chunks,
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
    _launch_windowed(
        logits,
        row_starts,
        row_ends,
        indices,
        num_rows,
        top_k,
        "TOP_K_PER_ROW_PREFILL",
    )


def top_k_per_row_decode(
    logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
):
    if num_rows == 0 or top_k == 0:
        return
    device = logits.device
    if seq_lens.ndim == 2:
        row_ends = (
            seq_lens.reshape(-1)[:num_rows]
            .to(device=device, dtype=torch.int32)
            .clone(memory_format=torch.contiguous_format)
        )
    else:
        seq_1d = seq_lens.reshape(-1).to(device=device, dtype=torch.int32)
        if next_n <= 1:
            row_ends = seq_1d[:num_rows].clone(memory_format=torch.contiguous_format)
        else:
            row_idx = torch.arange(num_rows, dtype=torch.int32, device=device)
            batch_idx = torch.div(row_idx, next_n, rounding_mode="floor")
            offset_in_req = row_idx - batch_idx * next_n
            row_ends = (seq_1d[batch_idx] - next_n + offset_in_req + 1).clamp(min=0)
    zeros = torch.zeros(num_rows, dtype=torch.int32, device=device)
    _launch_windowed(
        logits[:num_rows],
        zeros,
        row_ends,
        indices,
        num_rows,
        top_k,
        "TOP_K_PER_ROW_DECODE",
    )
