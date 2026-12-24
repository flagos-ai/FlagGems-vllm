# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""GCU Triton builder for packed FLA chunk indices."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.utils import tensor_cache
from flaggems_vllm.runtime import torch_device_fn

# GCU launch limit: grid.x <= 65535.
_GRID_X_MAX = 65535
_FILL_BLOCK = 256


@triton.jit(do_not_specialize=["NSEQ"])
def _chunk_offsets_kernel(CU, OFFSETS, NSEQ, BT: tl.constexpr):
    tl.store(OFFSETS, 0)
    off = 0
    for i in range(0, NSEQ):
        start = tl.load(CU + i).to(tl.int32)
        end = tl.load(CU + i + 1).to(tl.int32)
        off += (end - start + BT - 1) // BT
        tl.store(OFFSETS + i + 1, off)


@triton.jit(do_not_specialize=["SEQ_BASE", "NSEQ"])
def _fill_chunk_indices_kernel(OFFSETS, CI, SEQ_BASE, NSEQ, BLOCK: tl.constexpr):
    seq = SEQ_BASE + tl.program_id(0)
    if seq >= NSEQ:
        return
    start = tl.load(OFFSETS + seq).to(tl.int32)
    count = tl.load(OFFSETS + seq + 1).to(tl.int32) - start
    for j in range(0, count, BLOCK):
        idx = j + tl.arange(0, BLOCK)
        mask = idx < count
        row = start + idx
        tl.store(CI + row * 2, tl.zeros([BLOCK], tl.int32) + seq, mask)
        tl.store(CI + row * 2 + 1, idx, mask)


@tensor_cache
def build_chunk_indices(
    cu_seqlens: torch.Tensor, chunk_size: int, t: int
) -> torch.Tensor:
    """Build int32 ``(seq, chunk)`` pairs for packed ``cu_seqlens`` on device.

    The first ``sum(ceil(len_i / chunk_size))`` rows hold the valid pairs;
    trailing rows are ``(-1, -1)`` sentinels skipped by indexed kernels.
    """
    nseq = cu_seqlens.numel() - 1
    max_chunks = triton.cdiv(t, chunk_size) + nseq - 1
    cu = cu_seqlens.to(torch.int32) if cu_seqlens.dtype == torch.int64 else cu_seqlens
    device = cu_seqlens.device
    offsets = torch.empty((nseq + 1,), dtype=torch.int32, device=device)
    chunk_indices = torch.full((max_chunks, 2), -1, dtype=torch.int32, device=device)
    with torch_device_fn.device(device):
        _chunk_offsets_kernel[(1,)](cu, offsets, nseq, BT=chunk_size)
        seq_base = 0
        while seq_base < nseq:
            count = min(nseq - seq_base, _GRID_X_MAX)
            _fill_chunk_indices_kernel[(count,)](
                offsets,
                chunk_indices,
                seq_base,
                nseq,
                BLOCK=_FILL_BLOCK,
            )
            seq_base += count
    return chunk_indices
