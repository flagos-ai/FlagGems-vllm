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

"""Gather and mask the local shard of a vLLM vocabulary embedding."""

import logging
import operator

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)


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


def _index(value, name):
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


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
    the tensor-parallel reduction on the returned tensor.
    """
    logger.debug("GEMS_ENFLAME VOCAB_PARALLEL_EMBEDDING")
    org_vocab_start_index = _index(org_vocab_start_index, "org_vocab_start_index")
    org_vocab_end_index = _index(org_vocab_end_index, "org_vocab_end_index")
    num_org_vocab_padding = _index(num_org_vocab_padding, "num_org_vocab_padding")
    added_vocab_start_index = _index(added_vocab_start_index, "added_vocab_start_index")
    added_vocab_end_index = _index(added_vocab_end_index, "added_vocab_end_index")

    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids must be a torch.Tensor")
    if input_ids.device.type in ("cpu", "meta"):
        raise NotImplementedError(
            "vocab_parallel_embedding requires materialized accelerator input_ids"
        )
    if runtime.device.vendor_name != "enflame":
        raise NotImplementedError("vocab_parallel_embedding requires enflame GCU")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"input_ids must be int32 or int64, got {input_ids.dtype}")
    if not input_ids.is_contiguous():
        raise ValueError("input_ids must be contiguous")

    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if weight.device != input_ids.device:
        raise ValueError("weight must be on the input_ids device")
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D, got {weight.dim()}D")
    if weight.dtype.is_complex:
        raise TypeError(
            f"vocab_parallel_embedding does not support dtype {weight.dtype}"
        )
    if weight.shape[1] > 0 and weight.stride(1) != 1:
        raise ValueError("weight must be column-contiguous")

    if org_vocab_start_index < 0 or org_vocab_end_index < org_vocab_start_index:
        raise ValueError("org_vocab range must be non-negative and non-reversed")
    if added_vocab_start_index < 0 or added_vocab_end_index < added_vocab_start_index:
        raise ValueError("added_vocab range must be non-negative and non-reversed")
    if num_org_vocab_padding < 0:
        raise ValueError("num_org_vocab_padding must be non-negative")

    original_count = org_vocab_end_index - org_vocab_start_index
    added_weight_start = original_count + num_org_vocab_padding
    num_tokens, width = input_ids.numel(), weight.shape[1]
    if weight.shape[0] == 0:
        return torch.zeros(
            (*input_ids.shape, width), dtype=weight.dtype, device=weight.device
        )
    added_count = added_vocab_end_index - added_vocab_start_index
    if added_weight_start + added_count > weight.shape[0]:
        raise ValueError("Vocabulary ranges and padding exceed available shard rows")
    result = torch.empty(
        (*input_ids.shape, width), dtype=weight.dtype, device=weight.device
    )
    if result.numel() == 0:
        return result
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
    return result


__all__ = ["vocab_parallel_embedding"]
