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

"""In-place grammar-bitmask masking of vLLM sampling logits.

Mirrors the Python-layer logic of
``StructuredOutputsWorker.apply_grammar_bitmask`` in
``vllm/v1/worker/gpu/structured_outputs.py`` (mapping construction, the
``num_masks`` consistency check, staging the two workspaces and the kernel
launch) while accepting only tensors and scalars: the request ids are
tensorised into ``grammar_req_indices`` by the caller.
"""

import logging
import operator

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("apply_grammar_bitmask"),
    key=["vocab_size", "num_masks"],
    strategy=["default", "log"],
    cache_version="small-block-tiles-v1",
)
@triton.jit
def _apply_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    # Only carried so the autotuner can key the tile size on the grid's first
    # dimension; the kernel itself is launched with exactly num_masks programs.
    num_masks,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    bitmask_idx = tl.program_id(0)
    # logits_indices encodes (request index, position within the request).
    mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
    req_idx = mapping_idx // MASK_STRIDE
    position_idx = mapping_idx % MASK_STRIDE
    logits_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
    logits_idx += position_idx
    # Adaptive verification may trim the logits of a request, so a bitmask row
    # whose position is beyond cu_num_logits must not write anything; skip its
    # bitmask load/unpack entirely.
    position_is_active = position_idx < num_req_logits
    if position_is_active:
        # Load the packed bitmask words of this logits tile. Bound the load by
        # the logical word count, not the workspace row stride, so a strided
        # workspace slice never reads past its rows.
        block_id = tl.program_id(1)
        bitmask_offset = block_id * (BLOCK_SIZE // 32) + tl.arange(0, BLOCK_SIZE // 32)
        num_words = (vocab_size + 31) // 32
        packed_bitmask = tl.load(
            bitmask_ptr + bitmask_idx.to(tl.int64) * bitmask_stride + bitmask_offset,
            mask=bitmask_offset < num_words,
            other=0,
        )
        # Unpack the bitmask: a zero bit forbids the token.
        bitmask = ((packed_bitmask[:, None] >> tl.arange(0, 32)[None, :]) & 1) == 0
        bitmask = bitmask.reshape(BLOCK_SIZE)

        # Apply the bitmask to the logits.
        block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        tl.store(
            logits_ptr + logits_idx * logits_stride + block_offset,
            -float("inf"),
            mask=bitmask & (block_offset < vocab_size),
        )


def _validate_apply_grammar_bitmask_args(
    logits,
    grammar_req_indices,
    cu_num_logits,
    grammar_bitmask,
    mask_stride,
    logits_indices,
    bitmask,
):
    """Validate shared ``apply_grammar_bitmask`` arguments.

    Returns normalized ``(mask_stride, vocab_size, num_masks, words,
    req_indices)`` or ``None`` for a valid no-op call.
    """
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
        return None

    if logits.dim() != 2:
        raise ValueError(f"logits must be 2D, got {logits.dim()}D")
    if not logits.dtype.is_floating_point:
        raise TypeError(f"logits must be floating-point, got {logits.dtype}")
    if logits.stride(1) != 1:
        raise ValueError("apply_grammar_bitmask requires unit logits column stride")
    num_logits, vocab_size = logits.shape
    if num_logits == 0 or vocab_size == 0:
        return None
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
        return None
    return mask_stride, vocab_size, num_masks, words, req_indices


def _stage_bitmask_workspaces(
    grammar_req_indices,
    grammar_bitmask,
    mask_stride,
    req_indices,
    logits_indices,
    bitmask,
    num_masks,
    words,
):
    """Stage the mapping and packed bitmask (vLLM's copy_to_uva step).

    Callers must hold the logits device context active. The copies are
    synchronous on the caller's current stream so temporary CPU tensors and
    caller-owned inputs stay valid until the copy completes.
    """
    bitmask[:num_masks, :words].copy_(grammar_bitmask)
    if mask_stride == 1:
        # mapping == grammar_req_indices in this common case: skip the Python
        # list expansion and the temporary CPU tensor entirely.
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


def apply_grammar_bitmask(
    logits: torch.Tensor,
    grammar_req_indices: torch.Tensor,
    cu_num_logits: torch.Tensor,
    grammar_bitmask: torch.Tensor,
    mask_stride: int,
    logits_indices: torch.Tensor,
    bitmask: torch.Tensor,
) -> None:
    """Apply a grammar bitmask to ``logits`` in place.

    Performs the Python-layer work of vLLM's
    ``StructuredOutputsWorker.apply_grammar_bitmask``: builds the bitmask-row
    to (request, position) mapping, stages it and the packed bitmask into the
    two workspaces, and launches the masking kernel.

    Args:
        logits: ``[num_logits, vocab_size]`` floating-point logits on the
            active accelerator device. The row stride must be at least
            ``vocab_size`` (a larger row stride is allowed); only the first
            ``vocab_size`` columns are written. For float8 logits the kernel
            stores ``-inf`` exactly like vLLM's kernel, so Triton saturates it
            to the format's finite minimum (-448 for e4m3fn, -57344 for e5m2).
            CPU logits are unsupported and raise ``NotImplementedError``;
            vllm-plugin-FL routes them to vLLM's native CPU worker.
        grammar_req_indices: int32 CPU ``[num_grammar_reqs]``; index of each
            grammar request inside the current batch (``cu_num_logits``).
        cu_num_logits: contiguous int32 ``[num_reqs + 1]`` prefix sums of the
            number of logits each request contributes.
        grammar_bitmask: int32 ``[num_masks, ceil(vocab_size / 32)]`` packed
            per-token allowed bits (1 = allowed); CPU or the logits device.
            ``num_masks`` must equal ``len(grammar_req_indices) * mask_stride``:
            each grammar request owns a fixed block of ``mask_stride`` rows
            (vLLM master layout).
        mask_stride: number of bitmask rows owned by each grammar request (one
            per verification position); vLLM's ``self.mask_stride``.
        logits_indices: contiguous int32 ``[>= num_masks]`` workspace on the
            logits device; receives the encoded (request, position) mapping.
        bitmask: int32 ``[>= num_masks, >= ceil(vocab_size / 32)]`` workspace
            on the logits device, with unit column stride and non-overlapping
            rows.

    Returns:
        None. ``logits`` is modified in place.
    """
    logger.debug("GEMS APPLY_GRAMMAR_BITMASK")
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
        grid = lambda meta: (num_masks, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))
        _apply_grammar_bitmask_kernel[grid](
            logits,
            logits.stride(0),
            logits_indices,
            cu_num_logits,
            bitmask,
            bitmask.stride(0),
            vocab_size,
            num_masks,
            MASK_STRIDE=mask_stride,
        )


__all__ = ["apply_grammar_bitmask"]
