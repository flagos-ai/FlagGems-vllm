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
"""Ascend KV-block zeroing implementation.

The generic 3-D grid launches one program per (block, segment, chunk), which
is far too many small programs on Ascend. Here persistent programs stride over
(block, segment) page tasks and clear each page with a large contiguous store.
"""

import logging
import os
from contextlib import contextmanager
from threading import RLock

import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.zero_block_ids import _prepare_zero_block_ids
from flaggems_vllm.ops.zero_block_ids import zero_block_ids as _generic_zero_block_ids
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts

logger = logging.getLogger(__name__)

_BLOCK_SIZE = 8192
_ALL_BLOCKS_PARALLEL_LOCK = RLock()


@contextmanager
def _without_all_blocks_parallel():
    """Compile the manually grid-strided kernel without auto-blockify."""
    with _ALL_BLOCKS_PARALLEL_LOCK:
        previous = os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
        try:
            yield
        finally:
            if previous is not None:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous


@triton.jit(do_not_specialize=["num_tasks", "n_segments", "max_chunks", "blk_size"])
def _zero_block_ids_ascend_kernel(
    seg_addrs_ptr,
    seg_block_strides_ptr,
    seg_page_sizes_ptr,
    block_ids_ptr,
    num_tasks,
    n_segments,
    max_chunks,
    blk_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    max_words = max_chunks.to(tl.int64) * blk_size
    for task in range(pid, num_tasks, num_programs):
        seg_index = task % n_segments
        block_index = task // n_segments
        page_size = tl.load(seg_page_sizes_ptr + seg_index).to(tl.int64)
        limit = tl.minimum(page_size, max_words)
        seg_addr = tl.load(seg_addrs_ptr + seg_index)
        block_stride = tl.load(seg_block_strides_ptr + seg_index)
        block_id = tl.load(block_ids_ptr + block_index)
        ptr = tl.cast(seg_addr, tl.pointer_type(tl.int32))
        base = block_id.to(tl.int64) * block_stride.to(tl.int64)
        for start in range(0, limit, BLOCK_SIZE):
            cols = start + tl.arange(0, BLOCK_SIZE).to(tl.int64)
            tl.store(
                ptr + base + cols,
                tl.zeros([BLOCK_SIZE], dtype=tl.int32),
                mask=cols < limit,
            )


def zero_block_ids(
    seg_addrs,
    seg_block_strides,
    seg_page_sizes,
    block_ids,
    max_chunks,
    blk_size,
):
    """Ascend implementation of ``zero_block_ids``."""
    logger.debug("GEMS_ASCEND ZERO_BLOCK_IDS")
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
    num_tasks = ids.numel() * n_segments
    try:
        _, vector_cores = get_device_core_counts(seg_addrs.device)
    except RuntimeError:
        _generic_zero_block_ids(
            seg_addrs,
            seg_block_strides,
            seg_page_sizes,
            block_ids,
            max_chunks,
            blk_size,
        )
        return
    programs = min(num_tasks, vector_cores)

    with runtime.torch_device_fn.device(seg_addrs.device):
        with _without_all_blocks_parallel():
            _zero_block_ids_ascend_kernel[(programs,)](
                seg_addrs,
                seg_block_strides,
                seg_page_sizes,
                ids,
                num_tasks,
                n_segments,
                max_chunks,
                blk_size,
                BLOCK_SIZE=_BLOCK_SIZE,
                num_warps=4,
                num_stages=1,
                enable_auto_blockify=False,
            )


__all__ = ["zero_block_ids"]
