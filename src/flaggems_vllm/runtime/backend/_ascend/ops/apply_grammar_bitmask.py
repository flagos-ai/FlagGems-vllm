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
"""Ascend implementation of apply_grammar_bitmask.

The generic kernel unpacks each packed bitmask word with a broadcast tensor
shift, which scalarizes on Ascend and is orders of magnitude slower than the
bitwise-AND form used here. Its two-dimensional grid can also exceed Ascend's
coreDim limit on wide vocabularies with many mask rows. This kernel flattens
(mask, block) tasks, launches at most one program per physical vector core,
and uses a grid-stride loop inside the kernel; the forbidden-token mask is
built with ``word & (1 << bit)``.
"""

import logging

import torch
import triton
import triton.language as tl
import triton.runtime.driver as triton_driver

from flaggems_vllm import runtime
from flaggems_vllm.ops.apply_grammar_bitmask import (
    _stage_bitmask_workspaces,
    _validate_apply_grammar_bitmask_args,
)

try:
    from triton.compiler.errors import MLIRCompilationError as _MLIRCompilationError
except (ImportError, AttributeError):  # pragma: no cover - depends on Triton build
    _MLIRCompilationError = None

logger = logging.getLogger(__name__)

# One program handles this many logits tokens. 8192 is the largest tile that
# fits the Ascend unified buffer for the 2-D bit unpack and store; smaller
# tiles are retried if the compiler reports a UB overflow.
_BLOCK_SIZE_FALLBACKS = (8192, 4096, 2048, 1024)
_UB_OVERFLOW_MARKERS = ("ub overflow", "unified buffer", "unifiedbuffer")
_COMPILE_UB_OVERFLOW_MARKERS = _UB_OVERFLOW_MARKERS + ("out of memory",)

# Only successful queries are cached so a transient driver failure can recover
# on the next call instead of pinning the op to a single-program grid forever.
_VECTOR_CORE_CACHE: dict[int, int] = {}


def _is_ub_overflow_error(exc: Exception) -> bool:
    """Recognize compile-time UB-overflow errors from the Ascend compiler."""
    message = str(exc).lower()
    if _MLIRCompilationError is not None and isinstance(exc, _MLIRCompilationError):
        markers = _COMPILE_UB_OVERFLOW_MARKERS
    else:
        markers = _UB_OVERFLOW_MARKERS
    return any(marker in message for marker in markers)


def _vector_core_count(device_index: int) -> int:
    """Number of physical Ascend vector cores used to bound the launch grid."""
    cached = _VECTOR_CORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        props = triton_driver.active.utils.get_device_properties(device_index)
        cores = int(props["num_vectorcore"])
        if cores > 0:
            _VECTOR_CORE_CACHE[device_index] = cores
            return cores
    except Exception:  # noqa: BLE001
        pass
    try:
        props = runtime.torch_device_fn.get_device_properties(device_index)
        cores = int(props.vector_core_num)
        if cores > 0:
            _VECTOR_CORE_CACHE[device_index] = cores
            return cores
    except Exception:  # noqa: BLE001
        pass
    logger.warning(
        "apply_grammar_bitmask: unable to query Ascend vector core count for "
        "device %s; falling back to a single-program grid",
        device_index,
    )
    return 1


@triton.jit
def _apply_grammar_bitmask_ascend_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    num_blocks,
    total_tasks,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    # 1 << 31 wraps to INT32_MIN on the signed int32 path; the bitwise AND
    # still selects bit 31 of the packed word (covered by test_edges).
    bit_weights = (1 << tl.arange(0, 32))[None, :]
    words_per_block: tl.constexpr = BLOCK_SIZE // 32
    local_words = tl.arange(0, words_per_block)
    local_tokens = tl.arange(0, BLOCK_SIZE)
    num_words = (vocab_size + 31) // 32

    for task in range(pid, total_tasks, grid):
        bitmask_idx = task // num_blocks
        block_id = task % num_blocks

        mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
        req_idx = mapping_idx // MASK_STRIDE
        position_idx = mapping_idx % MASK_STRIDE
        logits_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
        num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
        logits_idx += position_idx
        if position_idx < num_req_logits:
            word_offsets = block_id * words_per_block + local_words
            packed_bitmask = tl.load(
                bitmask_ptr + bitmask_idx.to(tl.int64) * bitmask_stride + word_offsets,
                mask=word_offsets < num_words,
                other=0,
            )
            # A zero bit forbids the token. Multiplying/shifting the packed
            # word by a broadcast tensor is scalarized on Ascend; a bitwise AND
            # with the precomputed one-hot weights stays vectorized.
            forbidden = (packed_bitmask[:, None] & bit_weights) == 0
            forbidden = forbidden.reshape(BLOCK_SIZE)
            block_offset = block_id * BLOCK_SIZE + local_tokens
            tl.store(
                logits_ptr + logits_idx * logits_stride + block_offset,
                -float("inf"),
                mask=forbidden & (block_offset < vocab_size),
            )


def apply_grammar_bitmask(
    logits: torch.Tensor,
    grammar_req_indices: torch.Tensor,
    cu_num_logits: torch.Tensor,
    grammar_bitmask: torch.Tensor,
    mask_stride: int,
    logits_indices: torch.Tensor,
    bitmask: torch.Tensor,
) -> None:
    """Apply a grammar bitmask to ``logits`` in place on Ascend.

    Uses the generic implementation's shared argument validation and workspace
    staging helpers, and overrides only the Ascend kernel and launch.
    """
    logger.debug("GEMS_ASCEND APPLY_GRAMMAR_BITMASK")
    validated = _validate_apply_grammar_bitmask_args(
        logits,
        grammar_req_indices,
        cu_num_logits,
        grammar_bitmask,
        mask_stride,
        logits_indices,
        bitmask,
    )
    if validated is None:
        return
    mask_stride, vocab_size, num_masks, words, req_indices = validated

    with runtime.torch_device_fn.device(logits.device):
        _stage_bitmask_workspaces(
            grammar_req_indices,
            grammar_bitmask,
            mask_stride,
            req_indices,
            logits_indices,
            bitmask,
            num_masks,
            words,
        )
        device_index = logits.device.index
        if device_index is None:
            device_index = runtime.torch_device_fn.current_device()
        vector_cores = _vector_core_count(int(device_index))
        for block_size in _BLOCK_SIZE_FALLBACKS:
            num_blocks = triton.cdiv(vocab_size, block_size)
            total_tasks = num_masks * num_blocks
            grid = (min(total_tasks, vector_cores),)
            try:
                _apply_grammar_bitmask_ascend_kernel[grid](
                    logits,
                    logits.stride(0),
                    logits_indices,
                    cu_num_logits,
                    bitmask,
                    bitmask.stride(0),
                    vocab_size,
                    num_blocks,
                    total_tasks,
                    MASK_STRIDE=mask_stride,
                    BLOCK_SIZE=block_size,
                    num_warps=4,
                )
                return
            except Exception as exc:  # noqa: BLE001
                if not _is_ub_overflow_error(exc):
                    raise
                if block_size == _BLOCK_SIZE_FALLBACKS[-1]:
                    raise
                logger.warning(
                    "apply_grammar_bitmask: BLOCK_SIZE=%d overflows the Ascend "
                    "unified buffer; retrying with a smaller tile",
                    block_size,
                )


__all__ = ["apply_grammar_bitmask"]
