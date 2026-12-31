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

"""Zero KV cache blocks through a precomputed segment table.

This is the kernel behind vLLM's ``KVBlockZeroer.zero_block_ids``: the caller
builds the segment table once (one entry per layer buffer, per head group that
lives outside the block dimension, and per virtual block split), then each
serving step zeroes the pages of the newly allocated blocks in one launch.

A segment is an absolute byte address, the byte stride between two consecutive
logical blocks of that region, and the number of bytes one block owns there.
Zero bits are dtype agnostic, so pages are cleared as int32 words: FP8/INT8,
FP16/BF16 and FP32 caches share one path and only 4-byte alignment is needed.
The table is host-computed metadata that ``KVBlockZeroer.__init__`` has already
asserted on (alignment, block divisibility, one allocation), so this module
trusts its shape and values and only rejects an address tensor that would
truncate.

Binding from a vLLM plugin
--------------------------
vLLM's ``KVBlockZeroer.zero_block_ids(block_ids)`` keeps the launch contract in
``self._meta``; a plugin binds this op without copying any of it::

    def zero_block_ids(self, block_ids):
        meta = self._meta
        if meta is None or not block_ids:
            return
        flaggems_vllm.zero_block_ids(
            meta[0], meta[1], meta[2], block_ids, meta[3], meta[4]
        )

Installed as ``KVBlockZeroer.zero_block_ids = ...`` (idempotently, and with a
fallback to the original on failure) it routes every runner -- vLLM's own and
the plugin's fork -- through this module. ``meta[3]`` is ``max_chunks`` and
``meta[4]`` is ``blk_size``; the segment count is not needed because it equals
``seg_addrs.numel()``.
"""

import logging

import torch
import triton
import triton.language as tl

__all__ = ["zero_block_ids"]

logger = logging.getLogger(__name__)


@triton.jit
def _zero_block_ids_kernel(
    seg_addrs_ptr,
    seg_block_strides_ptr,
    seg_page_sizes_ptr,
    block_ids_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """Clear one chunk of one page of one segment of one block."""
    block_index = tl.program_id(0)
    seg_index = tl.program_id(1)
    chunk_index = tl.program_id(2)

    page_size = tl.load(seg_page_sizes_ptr + seg_index)
    chunk_offset = chunk_index.to(tl.int64) * BLOCK_SIZE
    if chunk_offset >= page_size:
        return

    seg_addr = tl.load(seg_addrs_ptr + seg_index)
    block_stride = tl.load(seg_block_strides_ptr + seg_index)
    block_id = tl.load(block_ids_ptr + block_index)
    ptr = tl.cast(seg_addr, tl.pointer_type(tl.int32))
    cols = chunk_offset + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    tl.store(
        ptr + block_id.to(tl.int64) * block_stride.to(tl.int64) + cols,
        tl.zeros([BLOCK_SIZE], dtype=tl.int32),
        mask=cols < page_size,
    )


def _stage_block_ids(block_ids, device):
    """Return a contiguous int64 device tensor of block IDs, or None."""
    if isinstance(block_ids, torch.Tensor):
        dtype = block_ids.dtype
        if dtype.is_floating_point or dtype.is_complex or dtype == torch.bool:
            raise ValueError(f"block_ids must be an integer tensor, got {dtype}")
        # ``to`` is a no-op when the tensor already matches, so keep the
        # stride-1 guarantee the kernel reads with.
        ids = block_ids.to(device=device, dtype=torch.int64, non_blocking=True)
        # Device IDs are trusted: scanning them for negatives would
        # synchronize the device on every serving step.
        return ids if ids.is_contiguous() else ids.contiguous()

    ids_list = list(block_ids)
    if not ids_list:
        return None
    # Let torch infer the dtype: a typed conversion would silently truncate a
    # float or bool ID list.
    ids = torch.tensor(ids_list)
    if ids.dtype != torch.int64:
        raise ValueError(f"block_ids must be integers, got a {ids.dtype} sequence")
    if min(ids_list) < 0:
        raise ValueError("block_ids must be non-negative")
    # Match vLLM's ``async_tensor_h2d``: a blocking copy would synchronize the
    # device on every step and dominate the kernel's cost (35 us vs 7 us).
    return ids.to(device, non_blocking=True)


def _prepare_zero_block_ids(
    seg_addrs,
    seg_block_strides,
    seg_page_sizes,
    block_ids,
    max_chunks,
    blk_size,
):
    """Validate launch arguments and stage block IDs; return None for no-op."""
    if seg_addrs.dtype not in (torch.int64, torch.uint64):
        # Anything narrower truncates store addresses silently.
        raise ValueError(f"seg_addrs must be int64 or uint64, got {seg_addrs.dtype}")
    for name, table in (
        ("seg_block_strides", seg_block_strides),
        ("seg_page_sizes", seg_page_sizes),
    ):
        if (
            table.dtype.is_floating_point
            or table.dtype.is_complex
            or table.dtype == torch.bool
        ):
            raise ValueError(f"{name} must be an integer tensor, got {table.dtype}")
    if (
        seg_block_strides.device != seg_addrs.device
        or seg_page_sizes.device != seg_addrs.device
    ):
        raise ValueError(
            "seg_addrs, seg_block_strides and seg_page_sizes must be on the "
            "same device"
        )
    n_segments = seg_addrs.numel()
    if seg_block_strides.numel() != n_segments or seg_page_sizes.numel() != n_segments:
        raise ValueError(
            "seg_addrs, seg_block_strides and seg_page_sizes must have the "
            f"same length, got {n_segments}, "
            f"{seg_block_strides.numel()} and {seg_page_sizes.numel()}"
        )
    seg_addrs = seg_addrs if seg_addrs.is_contiguous() else seg_addrs.contiguous()
    seg_block_strides = (
        seg_block_strides
        if seg_block_strides.is_contiguous()
        else seg_block_strides.contiguous()
    )
    seg_page_sizes = (
        seg_page_sizes
        if seg_page_sizes.is_contiguous()
        else seg_page_sizes.contiguous()
    )
    if (
        not isinstance(blk_size, int)
        or isinstance(blk_size, bool)
        or blk_size <= 0
        or blk_size & (blk_size - 1)
    ):
        raise ValueError(f"blk_size must be a positive power of two, got {blk_size!r}")
    if (
        not isinstance(max_chunks, int)
        or isinstance(max_chunks, bool)
        or max_chunks < 1
    ):
        raise ValueError(f"max_chunks must be a positive int, got {max_chunks!r}")

    if n_segments == 0:
        return None
    ids = _stage_block_ids(block_ids, seg_addrs.device)
    if ids is None or ids.numel() == 0:
        return None
    return (
        seg_addrs,
        seg_block_strides,
        seg_page_sizes,
        n_segments,
        ids,
        max_chunks,
        blk_size,
    )


def zero_block_ids(
    seg_addrs,
    seg_block_strides,
    seg_page_sizes,
    block_ids,
    max_chunks,
    blk_size,
):
    """Zero the KV cache pages of ``block_ids`` in every segment.

    ``seg_addrs`` holds one absolute byte address per segment; for the same
    segment entry, ``seg_block_strides`` is the byte distance between two
    consecutive logical blocks and ``seg_page_sizes`` the bytes one block owns,
    both divided by 4 because the kernel writes int32 words. ``max_chunks`` is
    ``ceil(max(seg_page_sizes) / blk_size)``; ``blk_size`` is the chunk width in
    words (a power of two, vLLM caps it at 1024) and comes from the cache
    layout, not from tuning.

    Block IDs may be a host list, staged with a non-blocking copy like vLLM's
    ``async_tensor_h2d``, or an integer device tensor, which is used as is.
    Host lists are checked for integer type and non-negative values; device
    tensors are trusted, since scanning them would synchronize the step.

    The call returns without launching when there is nothing to clear.
    """
    logger.debug("GEMS ZERO_BLOCK_IDS")
    prepared = _prepare_zero_block_ids(
        seg_addrs,
        seg_block_strides,
        seg_page_sizes,
        block_ids,
        max_chunks,
        blk_size,
    )
    if prepared is None:
        return
    (
        seg_addrs,
        seg_block_strides,
        seg_page_sizes,
        n_segments,
        ids,
        max_chunks,
        blk_size,
    ) = prepared

    _zero_block_ids_kernel[(ids.numel(), n_segments, max_chunks)](
        seg_addrs,
        seg_block_strides,
        seg_page_sizes,
        ids,
        BLOCK_SIZE=blk_size,
    )
