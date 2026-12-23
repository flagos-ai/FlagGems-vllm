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

# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
#
# EVAS adaptation: EPU does not support int64, so index metadata is built in
# int32 using pure Triton kernels with zero PyTorch compute fallbacks.
import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import is_stream_capturing
from flag_gems.runtime.backend._evas.utils.entry import libentry

from .._cast import cast_tensor


@libentry()
@triton.jit(do_not_specialize=["N"])
def _prepare_lens_kernel(
    cu_seqlens,
    lens,
    N,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    start = tl.load(cu_seqlens + offs, mask=mask, other=0).to(tl.int32)
    end = tl.load(cu_seqlens + offs + 1, mask=mask, other=0).to(tl.int32)
    tl.store(lens + offs, end - start, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N"])
def _prepare_chunk_offsets_kernel(
    cu_seqlens,
    chunk_offsets,
    N,
    CHUNK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tl.store(chunk_offsets, tl.zeros((), dtype=tl.int32))
    running = tl.zeros((), dtype=tl.int32)
    for base in range(0, N, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        start = tl.load(cu_seqlens + offs, mask=mask, other=0).to(tl.int32)
        end = tl.load(cu_seqlens + offs + 1, mask=mask, other=0).to(tl.int32)
        seq_len = tl.maximum(end - start, 0)
        counts = tl.where(mask, (seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE, 0).to(
            tl.int32
        )
        scanned = tl.cumsum(counts, axis=0) + running
        tl.store(chunk_offsets + offs + 1, scanned, mask=mask)
        running = running + tl.sum(counts, axis=0)


@libentry()
@triton.jit(do_not_specialize=["N", "TOTAL_CHUNKS"])
def _fill_chunk_indices_kernel(
    chunk_offsets,
    out,
    N,
    TOTAL_CHUNKS,
    BLOCK: tl.constexpr,
):
    seq = tl.program_id(0)
    if seq < N:
        begin = tl.load(chunk_offsets + seq).to(tl.int32)
        end = tl.load(chunk_offsets + seq + 1).to(tl.int32)
        count = end - begin
        seq_vec = tl.full((BLOCK,), seq, dtype=tl.int32)
        for base in range(0, count, BLOCK):
            offs = base + tl.arange(0, BLOCK)
            mask = offs < count
            pos = begin + offs
            safe_pos = tl.minimum(tl.maximum(pos, 0), TOTAL_CHUNKS - 1)
            valid = mask & (pos >= 0) & (pos < TOTAL_CHUNKS)
            tl.store(out + safe_pos * 2, seq_vec, mask=valid)
            tl.store(out + safe_pos * 2 + 1, offs.to(tl.int32), mask=valid)


def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.IntTensor:
    if cu_seqlens.device.type != "lpu":
        vals = cu_seqlens.tolist()
        return torch.tensor(
            [b - a for a, b in zip(vals[:-1], vals[1:])],
            dtype=torch.int32,
            device=cu_seqlens.device,
        )
    indices = cast_tensor(cu_seqlens, torch.int32)
    if not indices.is_contiguous():
        indices = indices.contiguous()
    n = indices.numel() - 1
    lens = torch.empty((n,), dtype=torch.int32, device=indices.device)
    if n > 0:
        _prepare_lens_kernel[(triton.cdiv(n, 256),)](
            indices,
            lens,
            n,
            BLOCK=256,
            num_warps=1,
            num_stages=1,
        )
    return lens


def prepare_chunk_offsets(
    cu_seqlens: torch.LongTensor, chunk_size: int
) -> torch.IntTensor:
    if cu_seqlens.device.type != "lpu":
        vals = cu_seqlens.tolist()
        offsets = [0]
        for a, b in zip(vals[:-1], vals[1:]):
            length = max(b - a, 0)
            offsets.append(offsets[-1] + (length + chunk_size - 1) // chunk_size)
        return torch.tensor(offsets, dtype=torch.int32, device=cu_seqlens.device)
    indices = cast_tensor(cu_seqlens, torch.int32)
    if not indices.is_contiguous():
        indices = indices.contiguous()
    n = indices.numel() - 1
    out = torch.empty((n + 1,), dtype=torch.int32, device=indices.device)
    _prepare_chunk_offsets_kernel[(1,)](
        indices,
        out,
        n,
        CHUNK_SIZE=chunk_size,
        BLOCK=64,
        num_warps=1,
        num_stages=1,
    )
    return out


def prepare_chunk_metadata(cu_seqlens, chunk_size, chunk_indices, chunk_offsets):
    """Reuse offsets within this forward only. cu_seqlens can change in place."""
    if chunk_indices is not None and chunk_offsets is not None:
        return chunk_indices, chunk_offsets
    if is_stream_capturing(cu_seqlens.device):
        raise NotImplementedError(
            "EVAS graph capture requires precomputed chunk_indices and chunk_offsets"
        )
    if chunk_offsets is None:
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, chunk_size)
    if chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size, chunk_offsets)
    return chunk_indices, chunk_offsets


def prepare_chunk_indices(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    chunk_offsets: torch.Tensor | None = None,
) -> torch.IntTensor:
    """Eager allocation reads the chunk count on the host. Never do this in capture."""
    if cu_seqlens.device.type != "lpu":
        vals = cu_seqlens.tolist()
        pairs = []
        for seq_id, (a, b) in enumerate(zip(vals[:-1], vals[1:])):
            count = (max(b - a, 0) + chunk_size - 1) // chunk_size
            for chunk_id in range(count):
                pairs.append((seq_id, chunk_id))
        return torch.tensor(pairs, dtype=torch.int32, device=cu_seqlens.device).reshape(
            -1, 2
        )
    if is_stream_capturing(cu_seqlens.device):
        raise NotImplementedError(
            "Pass precomputed chunk_indices during EVAS graph capture"
        )
    if chunk_offsets is None:
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, chunk_size)
    if (
        chunk_offsets.device != cu_seqlens.device
        or chunk_offsets.shape != cu_seqlens.shape
    ):
        raise ValueError("chunk_offsets must match the device and shape of cu_seqlens")
    total_chunks = int(chunk_offsets[-1].item())
    if total_chunks < 0 or 2 * total_chunks >= (1 << 31):
        raise NotImplementedError("EVAS chunk indices require signed int32 offsets")
    out = torch.empty((total_chunks, 2), dtype=torch.int32, device=cu_seqlens.device)
    n = cu_seqlens.numel() - 1
    if total_chunks > 0 and n > 0:
        _fill_chunk_indices_kernel[(n,)](
            chunk_offsets,
            out,
            n,
            total_chunks,
            BLOCK=64,
            num_warps=1,
            num_stages=1,
        )
    return out
