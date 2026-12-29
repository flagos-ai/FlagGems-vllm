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

"""Enflame GCU V2 penalties with a read-only source and an independent output view."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn


def _validate_logits(logits):
    if logits.device.type != "gcu":
        raise NotImplementedError(
            "v2_apply_penalties requires an Enflame GCU logits tensor"
        )
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("logits must be FP16, BF16, or FP32")
    if logits.dim() != 2 or logits.stride(1) != 1:
        raise ValueError("logits must be a matrix with contiguous columns")
    rows, columns = logits.shape
    if rows > 1 and logits.stride(0) < columns:
        raise ValueError("logits rows must not overlap")
    return rows, columns


def _validate_vector(vector, device, dtypes, name, *, size=None):
    if vector.device != device or vector.dtype not in dtypes:
        raise TypeError(f"{name} has an unsupported device or dtype")
    if vector.dim() != 1 or vector.stride(0) != 1:
        raise ValueError(f"{name} must be a contiguous vector")
    if size is not None and vector.numel() != size:
        raise ValueError(f"{name} must have length {size}")


@triton.jit
def _penalties_kernel(
    input_logits_ptr,
    input_logits_stride,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    token_ids_ptr,
    expanded_local_pos_ptr,
    repetition_penalty_ptr,
    frequency_penalty_ptr,
    presence_penalty_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int32)
    rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx).to(tl.float32)
    freq_penalty = tl.load(frequency_penalty_ptr + req_state_idx).to(tl.float32)
    pres_penalty = tl.load(presence_penalty_ptr + req_state_idx).to(tl.float32)

    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(
        input_logits_ptr + token_idx * input_logits_stride + block,
        mask=mask,
        other=0.0,
    )
    logits = logits.to(tl.float32)

    output_bin_counts = tl.load(
        output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + block,
        mask=mask,
        other=0,
    )
    pos = tl.load(expanded_local_pos_ptr + token_idx).to(tl.int32)
    start_idx = token_idx - pos
    for prev_pos in tl.range(0, pos):
        prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1).to(tl.int32)
        match = tl.where(block == prev_token, 1, 0)
        output_bin_counts = output_bin_counts + match
    output_bin_mask = output_bin_counts > 0

    word_idx = block // 32
    bit_idx = block % 32
    packed = tl.load(
        prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + word_idx,
        mask=mask,
        other=0,
    )
    prompt_mask = ((packed >> bit_idx) & 1) != 0

    scale = tl.where(prompt_mask | output_bin_mask, rep_penalty, 1.0)
    logits = logits * tl.where(logits > 0.0, 1.0 / scale, scale)
    logits = logits - freq_penalty * output_bin_counts.to(tl.float32)
    logits = logits - pres_penalty * tl.where(output_bin_mask, 1.0, 0.0)
    tl.store(
        logits_ptr + token_idx * logits_stride + block,
        logits.to(logits_ptr.dtype.element_ty),
        mask=mask,
    )


def v2_apply_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> None:
    """Apply vLLM V2 repetition, frequency and presence penalties in place.

    Logits are FP16, BF16, or FP32 with shape [tokens, vocabulary], contiguous
    columns and optional row padding. Request vectors contain FP32 penalties.
    Per-request prompt bits (32 tokens per word) and output counts are int32
    matrices with contiguous columns. Integer token metadata uses the same
    flattened request/position convention as vLLM's V2 batch. For draft rows,
    prior draft tokens contribute to output counts only for that row. Counts,
    masks and metadata are read-only. All operands are on the same GCU device.
    Empty logits need no launch.
    """
    num_tokens, vocab_size = _validate_logits(logits)
    if num_tokens == 0 or vocab_size == 0:
        return

    for name, vector in (
        ("expanded_idx_mapping", expanded_idx_mapping),
        ("expanded_local_pos", expanded_local_pos),
    ):
        _validate_vector(
            vector, logits.device, (torch.int32, torch.int64), name, size=num_tokens
        )
    _validate_vector(
        token_ids,
        logits.device,
        (torch.int32, torch.int64),
        "token_ids",
    )
    if token_ids.numel() < num_tokens:
        raise ValueError("token_ids must cover all logits rows")
    num_requests = repetition_penalty.numel()
    if num_requests == 0:
        raise ValueError("at least one request slot is required for nonempty logits")
    for name, vector in (
        ("repetition_penalty", repetition_penalty),
        ("frequency_penalty", frequency_penalty),
        ("presence_penalty", presence_penalty),
    ):
        _validate_vector(
            vector, logits.device, (torch.float32,), name, size=num_requests
        )
    for name, matrix, width in (
        ("prompt_bin_mask", prompt_bin_mask, triton.cdiv(vocab_size, 32)),
        ("output_bin_counts", output_bin_counts, vocab_size),
    ):
        if matrix.device != logits.device or matrix.dtype != torch.int32:
            raise TypeError(f"{name} must contain int32 data on the logits device")
        if matrix.dim() != 2 or matrix.stride(1) != 1:
            raise ValueError(f"{name} must have contiguous columns")
        if matrix.size(0) < num_requests or matrix.size(1) < width:
            raise ValueError(f"{name} does not cover the request slots and vocabulary")

    with torch_device_fn.device(logits.device):
        source = logits.clone()
        block_size = 1024
        num_blocks = triton.cdiv(vocab_size, block_size)
        _penalties_kernel[(num_tokens, num_blocks)](
            source,
            source.stride(0),
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            token_ids,
            expanded_local_pos,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            prompt_bin_mask.stride(0),
            output_bin_counts,
            output_bin_counts.stride(0),
            vocab_size,
            BLOCK_SIZE=block_size,
        )
