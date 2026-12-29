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
"""Capture compact finite-logit supports from sampling logits.

Mirrors ``SamplingMaskTensors.from_logits`` in
``vllm/v1/worker/gpu/sample/output.py``: for each request slot produced by
``num_sampled_tokens``, write the ascending finite token ids (first
``max_num_kept``), the full finite count, and a one-bit-per-token mask.

The main kernel's LibTuner key includes a log2 bucket of the output-row count;
the first call in a new bucket performs a one-time config search.
"""

import logging
import operator

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@triton.jit
def _finite_logits_mask(logits):
    return (logits > -float("inf")) & (logits < float("inf"))


# Fixed 8-lane path for vocab_size <= 8: avoids FlagTree AABS shrinking
# BLOCK_SIZE below 8 before tl.reshape, and has no tunable perf parameters.
# num_output_rows is unused in the body and kept for launch parity.
@libentry()
@triton.jit
def _from_logits_small_vocab_kernel(
    logits_ptr,
    logits_row_stride,
    logits_col_stride,
    cu_num_logits_ptr,
    num_sampled_tokens_ptr,
    token_ids_ptr,
    token_ids_row_stride,
    packed_mask_ptr,
    packed_mask_row_stride,
    counts_ptr,
    vocab_size,
    max_num_kept,
    num_output_rows,
    ROWS_PER_REQUEST: tl.constexpr,
):
    output_row = tl.program_id(0).to(tl.int64)
    req_idx = output_row // ROWS_PER_REQUEST
    slot_idx = output_row % ROWS_PER_REQUEST
    if slot_idx >= tl.load(num_sampled_tokens_ptr + req_idx):
        tl.store(counts_ptr + output_row, 0)
        return

    source_row = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64) + slot_idx
    offsets = tl.arange(0, 8)
    logits = tl.load(
        logits_ptr
        + source_row * logits_row_stride
        + offsets.to(tl.int64) * logits_col_stride,
        mask=offsets < vocab_size,
        other=-float("inf"),
    )
    keep = _finite_logits_mask(logits)
    keep_i32 = keep.to(tl.int32)
    pos = tl.cumsum(keep_i32, axis=0) - keep_i32
    token_ids_row_ptr = token_ids_ptr + output_row * token_ids_row_stride
    tl.store(
        token_ids_row_ptr + pos.to(tl.int64),
        offsets.to(tl.int32),
        mask=keep & (pos < max_num_kept),
    )
    bits = keep_i32 << tl.arange(0, 8)
    mask_bytes = (vocab_size + 7) // 8
    tl.store(
        packed_mask_ptr + output_row * packed_mask_row_stride,
        tl.sum(bits, axis=0).to(tl.uint8),
        mask=mask_bytes > 0,
    )
    tl.store(
        counts_ptr + output_row,
        tl.sum(keep_i32, axis=0),
    )


# num_output_rows is not used by the kernel body; it participates in the
# LibTuner key so output-row-count buckets select different launch configs.
# Keep it specialized so LibEntry's launch cache also distinguishes buckets.
@libentry()
@libtuner(
    configs=runtime.get_tuned_config("from_logits"),
    key=["vocab_size", "ROWS_PER_REQUEST", "num_output_rows"],
    strategy=["default", "default", "log"],
    cache_version="from-logits-v4",
)
@triton.jit
def _from_logits_kernel(
    logits_ptr,
    logits_row_stride,
    logits_col_stride,
    cu_num_logits_ptr,
    num_sampled_tokens_ptr,
    token_ids_ptr,
    token_ids_row_stride,
    packed_mask_ptr,
    packed_mask_row_stride,
    counts_ptr,
    vocab_size,
    max_num_kept,
    num_output_rows,
    ROWS_PER_REQUEST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    output_row = tl.program_id(0)
    req_idx = output_row // ROWS_PER_REQUEST
    slot_idx = output_row % ROWS_PER_REQUEST
    if slot_idx >= tl.load(num_sampled_tokens_ptr + req_idx):
        tl.store(counts_ptr + output_row, 0)
        return

    row_i64 = output_row.to(tl.int64)
    source_row = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64) + slot_idx
    logits_row_ptr = logits_ptr + source_row * logits_row_stride
    token_ids_row_ptr = token_ids_ptr + row_i64 * token_ids_row_stride
    packed_mask_row_ptr = packed_mask_ptr + row_i64 * packed_mask_row_stride
    num_mask_bytes = tl.cdiv(vocab_size, 8)
    count = tl.zeros((), dtype=tl.int32)

    for start_idx in range(0, vocab_size, BLOCK_SIZE):
        offsets = start_idx + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(
            logits_row_ptr + offsets * logits_col_stride,
            mask=offsets < vocab_size,
            other=-float("inf"),
        )
        keep = _finite_logits_mask(logits)
        keep_i32 = keep.to(tl.int32)
        # Only the first max_num_kept finite ids are written; once the prefix
        # is full, skip the prefix scan and scatter for all later tiles while
        # still computing the full count and packed mask.
        if count < max_num_kept:
            pos = count + tl.cumsum(keep_i32, axis=0) - keep_i32
            tl.store(
                token_ids_row_ptr + pos,
                offsets.to(tl.int32),
                mask=keep & (pos < max_num_kept),
            )
        count += tl.sum(keep_i32)

        bits = tl.reshape(keep_i32, (BLOCK_SIZE // 8, 8)) << tl.arange(0, 8)[None, :]
        byte_offsets = start_idx // 8 + tl.arange(0, BLOCK_SIZE // 8)
        tl.store(
            packed_mask_row_ptr + byte_offsets,
            tl.sum(bits, axis=1).to(tl.uint8),
            mask=byte_offsets < num_mask_bytes,
        )

    tl.store(counts_ptr + output_row, count)


def _validate_from_logits(
    token_ids,
    packed_mask,
    counts,
    logits,
    cu_num_logits,
    num_sampled_tokens,
    vocab_size,
    max_num_kept,
    rows_per_request,
):
    """Validate from_logits arguments and return normalized launch metadata."""
    rows_per_request = operator.index(rows_per_request)
    if rows_per_request <= 0:
        raise ValueError(f"rows_per_request must be positive, got {rows_per_request}")
    vocab_size = operator.index(vocab_size)
    if vocab_size < 0:
        raise ValueError(f"vocab_size must be non-negative, got {vocab_size}")
    max_num_kept = operator.index(max_num_kept)
    if max_num_kept < 0:
        raise ValueError(f"max_num_kept must be non-negative, got {max_num_kept}")

    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.device.type == "meta":
        raise NotImplementedError("from_logits requires materialized logits")
    if logits.device.type == "cpu":
        raise NotImplementedError("from_logits requires accelerator logits")
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2D, got {logits.dim()}D")
    if not logits.dtype.is_floating_point:
        raise TypeError(f"logits must be floating-point, got {logits.dtype}")
    if logits.shape[1] != vocab_size:
        raise ValueError(
            f"logits width ({logits.shape[1]}) must equal vocab_size ({vocab_size})"
        )
    if max_num_kept > vocab_size:
        raise ValueError(
            f"max_num_kept ({max_num_kept}) must not exceed vocab_size ({vocab_size})"
        )

    if not isinstance(cu_num_logits, torch.Tensor):
        raise TypeError("cu_num_logits must be a torch.Tensor")
    if cu_num_logits.dim() != 1 or cu_num_logits.dtype != torch.int32:
        raise TypeError("cu_num_logits must be a 1D int32 tensor")
    if cu_num_logits.stride(0) != 1:
        raise ValueError("cu_num_logits must have unit stride")
    if cu_num_logits.device != logits.device:
        raise ValueError("cu_num_logits must be on the logits device")

    if not isinstance(num_sampled_tokens, torch.Tensor):
        raise TypeError("num_sampled_tokens must be a torch.Tensor")
    if num_sampled_tokens.dim() != 1 or num_sampled_tokens.dtype != torch.int32:
        raise TypeError("num_sampled_tokens must be a 1D int32 tensor")
    if num_sampled_tokens.stride(0) != 1:
        raise ValueError("num_sampled_tokens must have unit stride")
    if num_sampled_tokens.device != logits.device:
        raise ValueError("num_sampled_tokens must be on the logits device")

    num_reqs = num_sampled_tokens.shape[0]
    if cu_num_logits.numel() != num_reqs + 1:
        raise ValueError(
            f"cu_num_logits must have {num_reqs + 1} entries, "
            f"got {cu_num_logits.numel()}"
        )
    num_output_rows = num_reqs * rows_per_request
    mask_bytes = (vocab_size + 7) // 8

    if not isinstance(token_ids, torch.Tensor):
        raise TypeError("token_ids must be a torch.Tensor")
    if token_ids.dim() != 2 or token_ids.dtype != torch.int32:
        raise TypeError("token_ids must be a 2D int32 tensor")
    if token_ids.device != logits.device:
        raise ValueError("token_ids must be on the logits device")
    if tuple(token_ids.shape) != (num_output_rows, max_num_kept):
        raise ValueError(
            f"token_ids must have shape {(num_output_rows, max_num_kept)}, "
            f"got {tuple(token_ids.shape)}"
        )
    if token_ids.shape[1] > 0 and token_ids.stride(1) != 1:
        raise ValueError("token_ids must have unit column stride")
    if (
        token_ids.shape[0] > 1
        and token_ids.shape[1] > 0
        and token_ids.stride(0) < token_ids.shape[1]
    ):
        raise ValueError("token_ids rows must not overlap")

    if not isinstance(packed_mask, torch.Tensor):
        raise TypeError("packed_mask must be a torch.Tensor")
    if packed_mask.dim() != 2 or packed_mask.dtype != torch.uint8:
        raise TypeError("packed_mask must be a 2D uint8 tensor")
    if packed_mask.device != logits.device:
        raise ValueError("packed_mask must be on the logits device")
    if tuple(packed_mask.shape) != (num_output_rows, mask_bytes):
        raise ValueError(
            f"packed_mask must have shape {(num_output_rows, mask_bytes)}, "
            f"got {tuple(packed_mask.shape)}"
        )
    if packed_mask.shape[1] > 0 and packed_mask.stride(1) != 1:
        raise ValueError("packed_mask must have unit column stride")
    if (
        packed_mask.shape[0] > 1
        and packed_mask.shape[1] > 0
        and packed_mask.stride(0) < packed_mask.shape[1]
    ):
        raise ValueError("packed_mask rows must not overlap")

    if not isinstance(counts, torch.Tensor):
        raise TypeError("counts must be a torch.Tensor")
    if counts.dim() != 1 or counts.dtype != torch.int32:
        raise TypeError("counts must be a 1D int32 tensor")
    if counts.device != logits.device:
        raise ValueError("counts must be on the logits device")
    if counts.shape[0] != num_output_rows:
        raise ValueError(
            f"counts must have {num_output_rows} entries, got {counts.shape[0]}"
        )
    if counts.numel() > 0 and counts.stride(0) != 1:
        raise ValueError("counts must have unit stride")

    return rows_per_request, vocab_size, max_num_kept, num_output_rows


def from_logits(
    token_ids: torch.Tensor,
    packed_mask: torch.Tensor,
    counts: torch.Tensor,
    logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_sampled_tokens: torch.Tensor,
    vocab_size: int,
    max_num_kept: int,
    rows_per_request: int = 1,
) -> None:
    """Write the finite-logit support of active sampling rows.

    Args:
        token_ids: int32 ``[R, W]`` output; receives ascending finite token ids
            (truncated to ``max_num_kept`` = ``W``).
        packed_mask: uint8 ``[R, ceil(vocab_size / 8)]`` output; bit ``t % 8``
            of byte ``t // 8`` is set iff token ``t`` has finite logits.
        counts: int32 ``[R]`` output; full finite-token count for each row.
        logits: ``[total_num_logits, vocab_size]`` floating-point logits on
            the active accelerator device.
        cu_num_logits: int32 ``[num_reqs + 1]`` prefix sums of each request's
            logit rows.
        num_sampled_tokens: int32 ``[num_reqs]`` active output slots per
            request; slots at or above this value produce a zero count.
        vocab_size: vocabulary width, equal to ``logits.shape[1]``.
        max_num_kept: clamped compact width, equal to ``token_ids.shape[1]``.
        rows_per_request: fixed output rows allocated per request.

    Returns:
        None. The output tensors are modified in place.
    """
    logger.debug("GEMS FROM_LOGITS")
    rows_per_request, vocab_size, max_num_kept, num_output_rows = _validate_from_logits(
        token_ids,
        packed_mask,
        counts,
        logits,
        cu_num_logits,
        num_sampled_tokens,
        vocab_size,
        max_num_kept,
        rows_per_request,
    )

    if num_output_rows == 0:
        return

    with runtime.torch_device_fn.device(logits.device):
        kernel = (
            _from_logits_small_vocab_kernel if vocab_size <= 8 else _from_logits_kernel
        )
        kernel[(num_output_rows,)](
            logits,
            logits.stride(0),
            logits.stride(1),
            cu_num_logits,
            num_sampled_tokens,
            token_ids,
            token_ids.stride(0),
            packed_mask,
            packed_mask.stride(0),
            counts,
            vocab_size,
            max_num_kept,
            num_output_rows,
            ROWS_PER_REQUEST=rows_per_request,
            **DISABLE_AUTO_BLOCKIFY,
        )


__all__ = ["from_logits"]
