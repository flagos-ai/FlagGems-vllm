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

"""Enflame GCU in-place V2 grammar-bitmask masking of logits."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn


@triton.jit
def _v2_apply_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    bitmask_ptr,
    bitmask_stride,
    mapping_ptr,
    offsets_ptr,
    vocab_size,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    block_id = tl.program_id(0)
    mask_row = tl.program_id(1)
    mapping_index = tl.load(mapping_ptr + mask_row)
    req_index = mapping_index // MASK_STRIDE
    position = mapping_index % MASK_STRIDE
    start = tl.load(offsets_ptr + req_index).to(tl.int64)
    num_req_logits = tl.load(offsets_ptr + req_index + 1) - start
    if position < num_req_logits:
        words_per_block: tl.constexpr = BLOCK_SIZE // 32
        word_offset = block_id * words_per_block + tl.arange(0, words_per_block)
        num_words = (vocab_size + 31) // 32
        packed_bitmask = tl.load(
            bitmask_ptr + mask_row.to(tl.int64) * bitmask_stride + word_offset,
            mask=word_offset < num_words,
            other=0,
        )
        blocked = ((packed_bitmask[:, None] >> tl.arange(0, 32)[None, :]) & 1) == 0
        blocked = blocked.reshape(BLOCK_SIZE)
        token_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        tl.store(
            logits_ptr + (start + position) * logits_stride + token_offset,
            -float("inf"),
            mask=blocked & (token_offset < vocab_size),
        )


def v2_apply_grammar_bitmask(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    logits_indices: torch.Tensor,
    cu_num_logits: torch.Tensor,
    mask_stride: int,
) -> None:
    """Apply packed grammar masks for the logit rows selected by V2.

    Logits have shape [num_logits, vocab] with contiguous columns and optional
    row padding, and are updated in place with -inf on forbidden tokens. The
    bitmask is [num_masks, ceil(vocab / 32)] packed int32 words (1 = allowed),
    logits_indices is the flattened (request, position) mapping, and
    cu_num_logits holds the per-request logit count prefix sums. Mask rows whose
    position is beyond cu_num_logits leave logits untouched.
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2D, got {logits.dim()}D")
    vocab = logits.shape[1]
    if not logits.dtype.is_floating_point:
        raise TypeError(f"logits must be floating-point, got {logits.dtype}")
    if bitmask.dim() != 2:
        raise ValueError(f"bitmask must be 2D, got {bitmask.dim()}D")
    rows, words = bitmask.shape
    if not rows or not vocab:
        return
    if mask_stride < 1 or words != triton.cdiv(vocab, 32):
        raise ValueError("invalid V2 grammar mask stride or width")
    if (
        logits.stride(1) != 1
        or bitmask.stride(1) != 1
        or not logits_indices.is_contiguous()
        or not cu_num_logits.is_contiguous()
    ):
        raise NotImplementedError(
            "V2 grammar mask requires contiguous inner dimensions"
        )

    block_size = 1024
    grid = (triton.cdiv(vocab, block_size), rows)
    with torch_device_fn.device(logits.device):
        _v2_apply_grammar_bitmask_kernel[grid](
            logits,
            logits.stride(0),
            bitmask,
            bitmask.stride(0),
            logits_indices,
            cu_num_logits,
            vocab,
            MASK_STRIDE=mask_stride,
            BLOCK_SIZE=block_size,
        )


__all__ = ["v2_apply_grammar_bitmask"]
