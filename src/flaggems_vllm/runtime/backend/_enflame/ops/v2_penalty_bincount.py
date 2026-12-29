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

"""Enflame GCU V2 penalty bincount for updated request slots."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn


@triton.jit
def _clear_rows(out, mapping, width, stride, BLOCK: tl.constexpr):
    req = tl.load(mapping + tl.program_id(0)).to(tl.int32)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + req * stride + col, 0, mask=col < width)


@triton.jit
def _count_tokens(
    token_ids,
    mapping,
    prompt_len,
    prefill_len,
    prompt_dense,
    output_counts,
    prompt_stride,
    output_stride,
    token_stride,
    vocab,
    token_limit,
    BLOCK: tl.constexpr,
):
    batch_row = tl.program_id(0)
    req = tl.load(mapping + batch_row).to(tl.int32)
    n_prompt = tl.load(prompt_len + req).to(tl.int32)
    n_prefill = tl.load(prefill_len + req).to(tl.int32)
    lane = tl.arange(0, BLOCK)
    for start in range(0, token_limit, BLOCK):
        pos = start + lane
        in_buffer = pos < token_limit
        tok = tl.load(token_ids + req * token_stride + pos, mask=in_buffer, other=0).to(
            tl.int32
        )
        valid = (pos < n_prefill) & (tok >= 0) & (tok < vocab)
        is_prompt = valid & (pos < n_prompt)
        tl.store(
            prompt_dense + batch_row * prompt_stride + tok,
            1,
            mask=is_prompt,
        )
        is_output = valid & (pos >= n_prompt)
        tl.atomic_add(
            output_counts + req * output_stride + tok,
            1,
            sem="relaxed",
            mask=is_output,
        )


@triton.jit
def _pack_prompt(
    packed,
    dense,
    mapping,
    words,
    packed_stride,
    dense_stride,
    BLOCK: tl.constexpr,
):
    batch_row = tl.program_id(0)
    req = tl.load(mapping + batch_row).to(tl.int32)
    group = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    bit = tl.arange(0, 32)
    token = group[:, None] * 32 + bit[None, :]
    count = tl.load(dense + batch_row * dense_stride + token, group[:, None] < words, 0)
    code = tl.sum(tl.where(count != 0, 1 << bit[None, :], 0), axis=1)
    tl.store(packed + req * packed_stride + group, code, mask=group < words)


def v2_penalty_bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prefill_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_prefill_len: int,
) -> None:
    """Rebuild packed prompt bits and output counts for updated request slots."""
    num_reqs = expanded_idx_mapping.numel()
    vocab = output_bin_counts.shape[-1]
    if not num_reqs or not vocab:
        return
    words = triton.cdiv(vocab, 32)
    if prompt_bin_mask.shape[-1] != words:
        raise ValueError("prompt_bin_mask width must cover one bit per token")
    if (
        not expanded_idx_mapping.is_contiguous()
        or not prompt_len.is_contiguous()
        or not prefill_len.is_contiguous()
        or all_token_ids.stride(-1) != 1
        or prompt_bin_mask.stride(-1) != 1
        or output_bin_counts.stride(-1) != 1
    ):
        raise NotImplementedError(
            "V2 penalty counting requires contiguous inner dimensions"
        )
    if not 0 <= max_prefill_len <= all_token_ids.shape[-1]:
        raise ValueError("max_prefill_len is outside the token buffer")

    clear_block = 4096
    block = 256
    with torch_device_fn.device(output_bin_counts.device):
        _clear_rows[(num_reqs, triton.cdiv(vocab, clear_block))](
            output_bin_counts,
            expanded_idx_mapping,
            vocab,
            output_bin_counts.stride(0),
            clear_block,
        )
        if max_prefill_len == 0:
            _clear_rows[(num_reqs, triton.cdiv(words, block))](
                prompt_bin_mask,
                expanded_idx_mapping,
                words,
                prompt_bin_mask.stride(0),
                block,
            )
            return

        dense_stride = words * 32
        prompt_dense = output_bin_counts.new_zeros((num_reqs, dense_stride))
        _count_tokens[(num_reqs,)](
            all_token_ids,
            expanded_idx_mapping,
            prompt_len,
            prefill_len,
            prompt_dense,
            output_bin_counts,
            dense_stride,
            output_bin_counts.stride(0),
            all_token_ids.stride(0),
            vocab,
            max_prefill_len,
            BLOCK=block,
        )
        pack_block = 64
        _pack_prompt[(num_reqs, triton.cdiv(words, pack_block))](
            prompt_bin_mask,
            prompt_dense,
            expanded_idx_mapping,
            words,
            prompt_bin_mask.stride(0),
            dense_stride,
            pack_block,
        )
