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

"""MetaX adapter for the common vLLM logprob implementation."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops import logprob as _common
from flaggems_vllm.ops.logprob import LogprobsTensors, LogprobTokenIdsState
from flaggems_vllm.runtime.backend._metax.fused.top_k_per_row_prefill import (
    top_k_per_row_prefill,
)


@triton.jit
def _canonicalize_nan_sign_kernel(
    source,
    destination,
    source_stride0,
    source_stride1,
    num_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    FP32_MAGNITUDE_MASK: tl.constexpr = 0x7FFFFFFF
    FP32_POSITIVE_INF_BITS: tl.constexpr = 0x7F800000

    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = cols < num_cols
    values = tl.load(
        source + row * source_stride0 + cols * source_stride1,
        mask=valid,
        other=0.0,
    )
    bits = values.to(tl.uint32, bitcast=True)
    magnitude_bits = bits & FP32_MAGNITUDE_MASK
    is_nan = magnitude_bits > FP32_POSITIVE_INF_BITS
    canonical_bits = tl.where(is_nan, magnitude_bits, bits)
    tl.store(
        destination + row * num_cols + cols,
        canonical_bits.to(tl.float32, bitcast=True),
        mask=valid,
    )


def _metax_top_k_per_row_prefill(
    logits,
    row_starts,
    row_ends,
    indices,
    num_rows,
    stride0,
    stride1,
    top_k,
):
    selection_logits = torch.empty_like(logits, memory_format=torch.contiguous_format)
    block_size = 256
    _canonicalize_nan_sign_kernel[
        (num_rows, triton.cdiv(logits.shape[1], block_size))
    ](
        logits,
        selection_logits,
        stride0,
        stride1,
        logits.shape[1],
        BLOCK_SIZE=block_size,
    )
    return top_k_per_row_prefill(
        selection_logits,
        row_starts,
        row_ends,
        indices,
        num_rows,
        selection_logits.stride(0),
        selection_logits.stride(1),
        top_k,
    )


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state: "LogprobTokenIdsState | None" = None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> LogprobsTensors:
    """Compute logprobs with MetaX top-k selection and common scoring kernels."""
    _common.top_k_per_row_prefill = _metax_top_k_per_row_prefill
    return _common.compute_topk_scores(
        logits,
        num_logprobs,
        sampled_token_ids,
        cu_num_logits,
        logprob_token_ids_state,
        expanded_idx_mapping,
        max_per_req_token_ids,
        logits_mode,
    )
