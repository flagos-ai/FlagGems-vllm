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

"""Scalar sparse logit updates for the Ascend backend."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=None)
def _vector_core_num(device_index: int) -> int:
    import torch_npu

    return int(torch_npu.npu.get_device_properties(device_index).vector_core_num)


@triton.jit
def _bad_words_ascend_kernel(
    logits,
    row_stride,
    mapping,
    words,
    word_stride,
    offsets,
    offset_stride,
    counts,
    history,
    history_stride,
    prompt_lens,
    total_lens,
    inputs,
    positions,
    num_tokens,
):
    program = tl.program_id(0)
    rows_per_program = (num_tokens + tl.num_programs(0) - 1) // tl.num_programs(0)
    first = program * rows_per_program
    for row in range(first, min(first + rows_per_program, num_tokens)):
        req = tl.load(mapping + row)
        req_offsets = offsets + req * offset_stride
        req_words = words + req * word_stride
        local = tl.load(positions + row)
        prompt = tl.load(prompt_lens + req)
        committed = tl.load(total_lens + req) - prompt
        visible = committed + local
        for word in range(tl.load(counts + req)):
            start = tl.load(req_offsets + word)
            stop = tl.load(req_offsets + word + 1)
            prefix = stop - start - 1
            if (prefix >= 0) & (prefix <= visible):
                match = True
                i = 0
                while (i < prefix) & match:
                    pos = visible - prefix + i
                    if pos < committed:
                        actual = tl.load(history + req * history_stride + prompt + pos)
                    else:
                        actual = tl.load(inputs + row - local + 1 + (pos - committed))
                    match = actual == tl.load(req_words + start + i)
                    i += 1
                if match:
                    token = tl.load(req_words + stop - 1)
                    tl.store(logits + row * row_stride + token, -float("inf"))


def apply_bad_words(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    bad_word_token_ids: torch.Tensor,
    bad_word_offsets: torch.Tensor,
    num_bad_words: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    total_len: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    max_num_bad_words: int,
) -> None:
    """Apply vLLM bad-word masking with scalar conditional stores."""
    num_tokens = logits.shape[0]
    if num_tokens == 0 or max_num_bad_words == 0:
        return

    device_index = logits.device.index
    if device_index is None:
        device_index = torch.npu.current_device()
    _bad_words_ascend_kernel[(min(num_tokens, _vector_core_num(device_index)),)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        bad_word_token_ids,
        bad_word_token_ids.stride(0),
        bad_word_offsets,
        bad_word_offsets.stride(0),
        num_bad_words,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        total_len,
        input_ids,
        expanded_local_pos,
        num_tokens,
    )
