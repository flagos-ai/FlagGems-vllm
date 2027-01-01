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

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _supports_device(device):
    return (
        runtime.device.vendor_name == "metax"
        and runtime.torch_device_fn.get_device_name(device) == "MetaX C550"
    )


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


def vocab_parallel_embedding(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> torch.Tensor:
    """Read the current vLLM shard's embeddings and zero nonlocal tokens.

    The shard stores original rows, original vocabulary padding, then added
    rows. Each input ID uses global vocabulary numbering. The caller performs
    the tensor-parallel reduction on the returned BF16 tensor.
    """
    logger.debug("GEMS_METAX VOCAB_PARALLEL_EMBEDDING")
    if not input_ids.is_cuda or not _supports_device(input_ids.device):
        raise NotImplementedError("vocab_parallel_embedding requires MetaX C550")
    if (
        not input_ids.is_contiguous()
        or input_ids.dtype not in (torch.int32, torch.int64)
        or input_ids.device != weight.device
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or weight.stride(1) != 1
    ):
        raise ValueError(
            "Expected contiguous integer IDs and a column-contiguous BF16 shard"
        )
    if not (
        0 <= org_vocab_start_index <= org_vocab_end_index
        and 0 <= added_vocab_start_index <= added_vocab_end_index
        and num_org_vocab_padding >= 0
    ):
        raise ValueError("Invalid original or added vocabulary range")
    original_count = org_vocab_end_index - org_vocab_start_index
    added_count = added_vocab_end_index - added_vocab_start_index
    if (
        original_count
        and added_count
        and org_vocab_start_index < added_vocab_end_index
        and added_vocab_start_index < org_vocab_end_index
    ):
        raise ValueError("Original and added vocabulary ranges overlap")
    added_weight_start = original_count + num_org_vocab_padding
    if added_weight_start + added_count > weight.shape[0]:
        raise ValueError("Vocabulary ranges and padding exceed available shard rows")
    num_tokens, width = input_ids.numel(), weight.shape[1]
    result = torch.empty(
        (*input_ids.shape, width), dtype=weight.dtype, device=weight.device
    )
    if result.numel() == 0:
        return result
    launch_sharded_embedding(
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
    )
    return result


__all__ = ["vocab_parallel_embedding"]
