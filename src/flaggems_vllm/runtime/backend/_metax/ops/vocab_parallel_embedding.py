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

"""MetaX C550 tiled lookup for the public vocabulary-shard operator."""

import triton
import triton.language as tl

from flaggems_vllm import runtime


@triton.jit(do_not_specialize=["num_tokens"])
def _sharded_vocab_embedding(
    ids,
    weight,
    output,
    num_tokens,
    WIDTH: tl.constexpr,
    WEIGHT_STRIDE: tl.constexpr,
    ORIGINAL_START: tl.constexpr,
    ORIGINAL_END: tl.constexpr,
    ADDED_START: tl.constexpr,
    ADDED_END: tl.constexpr,
    ADDED_WEIGHT_START: tl.constexpr,
    TOKEN_TILE: tl.constexpr,
    COLUMN_TILE: tl.constexpr,
):
    tokens = tl.program_id(0) * TOKEN_TILE + tl.arange(0, TOKEN_TILE)
    columns = tl.program_id(1) * COLUMN_TILE + tl.arange(0, COLUMN_TILE)
    valid_token = tokens < num_tokens
    token_id = tl.load(ids + tokens, valid_token, other=0).to(tl.int64)
    original = (token_id >= ORIGINAL_START) & (token_id < ORIGINAL_END)
    added = (token_id >= ADDED_START) & (token_id < ADDED_END)
    local_row = tl.where(
        original, token_id - ORIGINAL_START, token_id - ADDED_START + ADDED_WEIGHT_START
    )
    selected = valid_token & (original | added)
    local_row = tl.where(selected, local_row, 0)
    in_width = columns < WIDTH
    values = tl.load(
        weight + local_row[:, None] * WEIGHT_STRIDE + columns[None, :],
        selected[:, None] & in_width[None, :],
        other=0,
    )
    tl.store(
        output + tokens[:, None] * WIDTH + columns[None, :],
        values,
        valid_token[:, None] & in_width[None, :],
    )


def launch_sharded_embedding(
    input_ids,
    weight,
    result,
    num_tokens,
    width,
    org_vocab_start_index,
    org_vocab_end_index,
    added_vocab_start_index,
    added_vocab_end_index,
    added_weight_start,
):
    with runtime.torch_device_fn.device(input_ids.device):
        _sharded_vocab_embedding[(triton.cdiv(num_tokens, 4), triton.cdiv(width, 512))](
            input_ids,
            weight,
            result,
            num_tokens,
            WIDTH=width,
            WEIGHT_STRIDE=weight.stride(0),
            ORIGINAL_START=org_vocab_start_index,
            ORIGINAL_END=org_vocab_end_index,
            ADDED_START=added_vocab_start_index,
            ADDED_END=added_vocab_end_index,
            ADDED_WEIGHT_START=added_weight_start,
            TOKEN_TILE=4,
            COLUMN_TILE=512,
            num_warps=4,
        )
