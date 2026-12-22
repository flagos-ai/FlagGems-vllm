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
import operator
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.runtime.driver as triton_driver

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)

# One program handles this many logits tokens. 8192 is the largest tile that
# fits the Ascend unified buffer for the 2-D bit unpack and store; smaller
# tiles are retried if the compiler reports a UB overflow.
BLOCK_SIZE = 8192
_BLOCK_SIZE_FALLBACKS = (8192, 4096, 2048, 1024)


@lru_cache(maxsize=None)
def _vector_core_count(device_index: int) -> int:
    """Number of physical Ascend vector cores used to bound the launch grid."""
    try:
        props = triton_driver.active.utils.get_device_properties(device_index)
        cores = int(props["num_vectorcore"])
        if cores > 0:
            return cores
    except Exception:  # noqa: BLE001
        pass
    try:
        props = runtime.torch_device_fn.get_device_properties(device_index)
        cores = int(props.vector_core_num)
        if cores > 0:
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

    Mirrors the contract, validation, and staging behavior of the generic
    ``flaggems_vllm.ops.apply_grammar_bitmask`` implementation; keep those
    checks in sync when the generic implementation changes.
    """
    logger.debug("GEMS_ASCEND APPLY_GRAMMAR_BITMASK")
    mask_stride = operator.index(mask_stride)
    if mask_stride < 0:
        raise ValueError(f"mask_stride must be non-negative, got {mask_stride}")
    if not isinstance(grammar_req_indices, torch.Tensor):
        raise TypeError("grammar_req_indices must be a torch.Tensor")
    if grammar_req_indices.dim() != 1 or grammar_req_indices.dtype != torch.int32:
        raise TypeError("grammar_req_indices must be a 1D int32 tensor")
    if grammar_req_indices.device.type != "cpu":
        raise ValueError("grammar_req_indices must be a CPU tensor")
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.device.type == "meta":
        raise NotImplementedError("apply_grammar_bitmask requires materialized logits")
    if logits.device.type == "cpu":
        raise NotImplementedError("apply_grammar_bitmask requires accelerator logits")
    # vLLM returns immediately when no request uses the grammar.
    if grammar_req_indices.numel() == 0:
        return

    if logits.dim() != 2:
        raise ValueError(f"logits must be 2D, got {logits.dim()}D")
    if not logits.dtype.is_floating_point:
        raise TypeError(f"logits must be floating-point, got {logits.dtype}")
    if logits.stride(1) != 1:
        raise ValueError("apply_grammar_bitmask requires unit logits column stride")
    num_logits, vocab_size = logits.shape
    if num_logits == 0 or vocab_size == 0:
        return
    if num_logits > 1 and logits.stride(0) < vocab_size:
        raise ValueError(
            f"logits rows must not overlap: row stride ({logits.stride(0)}) "
            f"must be at least vocab_size ({vocab_size})"
        )

    if not isinstance(cu_num_logits, torch.Tensor):
        raise TypeError("cu_num_logits must be a torch.Tensor")
    if cu_num_logits.dim() != 1 or cu_num_logits.dtype != torch.int32:
        raise TypeError("cu_num_logits must be a 1D int32 tensor")
    if cu_num_logits.stride(0) != 1:
        raise ValueError("cu_num_logits must have unit stride")
    if cu_num_logits.numel() < 2:
        raise ValueError("cu_num_logits must describe at least one request")
    if cu_num_logits.device != logits.device:
        raise ValueError("cu_num_logits must be on the logits device")
    num_reqs = cu_num_logits.numel() - 1

    if not isinstance(grammar_bitmask, torch.Tensor):
        raise TypeError("grammar_bitmask must be a torch.Tensor")
    if grammar_bitmask.dim() != 2 or grammar_bitmask.dtype != torch.int32:
        raise TypeError("grammar_bitmask must be a 2D int32 tensor")
    if grammar_bitmask.device.type != "cpu" and grammar_bitmask.device != logits.device:
        raise ValueError("grammar_bitmask must be a CPU tensor or on the logits device")
    if grammar_bitmask.shape[1] * 32 < vocab_size:
        raise ValueError(
            "grammar_bitmask rows must hold at least ceil(vocab_size / 32) "
            "int32 words"
        )

    # Validate the request indices with C-level min/max instead of one Python
    # iteration per index; only the (rare) error path scans for the culprit.
    req_indices = grammar_req_indices.tolist()
    if req_indices:
        low, high = min(req_indices), max(req_indices)
        if low < 0 or high >= num_reqs:
            bad = next(
                req_idx for req_idx in req_indices if not 0 <= req_idx < num_reqs
            )
            raise ValueError(f"grammar request index {bad} is outside [0, {num_reqs})")
    num_masks = grammar_bitmask.shape[0]
    expected_masks = len(req_indices) * mask_stride
    if num_masks != expected_masks:
        raise ValueError(
            f"grammar_bitmask has {num_masks} rows but the mapping needs "
            f"{expected_masks}"
        )

    if not isinstance(logits_indices, torch.Tensor):
        raise TypeError("logits_indices must be a torch.Tensor")
    if logits_indices.dim() != 1 or logits_indices.dtype != torch.int32:
        raise TypeError("logits_indices must be a 1D int32 workspace tensor")
    if logits_indices.stride(0) != 1:
        raise ValueError("logits_indices workspace requires unit stride")
    if logits_indices.device != logits.device:
        raise ValueError("logits_indices workspace must be on the logits device")
    if not isinstance(bitmask, torch.Tensor):
        raise TypeError("bitmask must be a torch.Tensor")
    if bitmask.dim() != 2 or bitmask.dtype != torch.int32:
        raise TypeError("bitmask must be a 2D int32 workspace tensor")
    if bitmask.stride(1) != 1:
        raise ValueError("bitmask workspace requires unit column stride")
    if bitmask.device != logits.device:
        raise ValueError("bitmask workspace must be on the logits device")
    if logits_indices.numel() < num_masks:
        raise ValueError(
            f"logits_indices workspace needs {num_masks} elements, "
            f"got {logits_indices.numel()}"
        )
    words = grammar_bitmask.shape[1]
    if bitmask.shape[0] < num_masks or bitmask.shape[1] < words:
        raise ValueError(
            f"bitmask workspace must be at least [{num_masks}, {words}], "
            f"got {tuple(bitmask.shape)}"
        )
    if bitmask.stride(0) < words:
        raise ValueError(
            f"bitmask workspace rows must not overlap: row stride "
            f"({bitmask.stride(0)}) must be at least {words}"
        )
    if num_masks == 0:
        return

    # Stage the mapping and the packed bitmask (vLLM's copy_to_uva step).
    with runtime.torch_device_fn.device(logits.device):
        bitmask[:num_masks, :words].copy_(grammar_bitmask)
        if mask_stride == 1:
            # mapping == grammar_req_indices in this common case: skip the
            # Python list expansion and the temporary CPU tensor entirely.
            logits_indices[:num_masks].copy_(grammar_req_indices)
        else:
            mapping = [
                req_idx * mask_stride + position
                for req_idx in req_indices
                for position in range(mask_stride)
            ]
            logits_indices[:num_masks].copy_(
                torch.tensor(mapping, dtype=torch.int32, device="cpu")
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
                if "ub overflow" not in str(exc).lower():
                    raise
                if block_size == _BLOCK_SIZE_FALLBACKS[-1]:
                    raise
                logger.warning(
                    "apply_grammar_bitmask: BLOCK_SIZE=%d overflows the Ascend "
                    "unified buffer; retrying with a smaller tile",
                    block_size,
                )


__all__ = ["apply_grammar_bitmask"]
