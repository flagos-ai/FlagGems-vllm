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

"""Ascend GPTQ packed-weight shuffle.

The 2/4-bit shuffle is a field de-interleave: even-indexed fields from each
int32 word are packed into bits [0, 16) and odd-indexed fields into [16, 32).
Packing with masks and shifts removes the per-field loop used by the generic
kernel. Programs stride over blocks persistently to amortize block launch
overhead on large weight matrices.

Autotune exemption: this Ascend path deliberately uses fixed, shape-derived
block sizes instead of @libtuner. The 2/4-bit kernel is bandwidth-bound and
the 3-bit block is capped at 2048 by the 192 KiB unified-buffer limit, so a
per-shape tuning search adds compile/benchmark overhead without meaningful
headroom. The generic NVIDIA path keeps its libtuner configuration.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.gptq_shuffle import (
    _gptq_shuffle_2_4_block,
    _gptq_shuffle_3bit_tile,
    _validate_gptq_shuffle_inputs,
)
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts

logger = logging.getLogger(__name__)

_BLOCK_4096 = 4096
_BLOCK_8192 = 8192
_LARGE_WORDS_THRESHOLD = 1_500_000


def _select_block_size(num_words: int) -> int:
    if num_words >= _LARGE_WORDS_THRESHOLD:
        return _BLOCK_8192
    return _BLOCK_4096


def _select_3bit_block_size(cols: int) -> int:
    next_pow2 = 1 << (cols - 1).bit_length() if cols > 1 else 1
    return min(2048, max(32, next_pow2))


@triton.jit(do_not_specialize=["num_words", "num_chunks"])
def _gptq_shuffle_2_4_ascend_kernel(
    q_weight_ptr,
    num_words,
    num_chunks,
    BIT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    offsets_in_block = tl.arange(0, BLOCK_SIZE)
    for chunk in range(pid, num_chunks, num_programs):
        offsets = chunk * BLOCK_SIZE + offsets_in_block
        mask = offsets < num_words
        _gptq_shuffle_2_4_block(q_weight_ptr, offsets, mask, BIT)


@triton.jit(do_not_specialize=["cols"])
def _gptq_shuffle_3bit_ascend_kernel(
    q_weight_ptr,
    cols,
    BLOCK_SIZE: tl.constexpr,
):
    _gptq_shuffle_3bit_tile(
        q_weight_ptr,
        cols,
        tl.program_id(0),
        tl.program_id(1),
        BLOCK_SIZE,
    )


def gptq_shuffle(q_weight: torch.Tensor, bit: int) -> None:
    """Ascend implementation of in-place GPTQ packed-weight shuffle."""
    logger.debug("GEMS_ASCEND GPTQ_SHUFFLE")
    q_weight, bit, rows, cols, device = _validate_gptq_shuffle_inputs(q_weight, bit)
    if rows == 0 or cols == 0 or bit == 8:
        return

    with runtime.torch_device_fn.device(device):
        if bit in (2, 4):
            num_words = rows * cols
            block_size = _select_block_size(num_words)
            num_chunks = (num_words + block_size - 1) // block_size
            try:
                _, vector_cores = get_device_core_counts(device)
            except RuntimeError:
                vector_cores = 0
            programs = min(num_chunks, vector_cores) if vector_cores > 0 else num_chunks
            _gptq_shuffle_2_4_ascend_kernel[(programs,)](
                q_weight,
                num_words,
                num_chunks,
                BIT=bit,
                BLOCK_SIZE=block_size,
            )
        else:
            num_groups = rows // 3
            block_size = _select_3bit_block_size(cols)
            grid = (
                (cols + block_size - 1) // block_size,
                num_groups,
            )
            _gptq_shuffle_3bit_ascend_kernel[grid](
                q_weight,
                cols,
                BLOCK_SIZE=block_size,
            )


__all__ = ["gptq_shuffle"]
