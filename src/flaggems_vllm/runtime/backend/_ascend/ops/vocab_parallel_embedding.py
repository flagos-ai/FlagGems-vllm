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

"""Ascend vocab-parallel embedding lookup.

Each program copies one row of the local vocabulary shard (or zeroes it when
the token belongs to another rank). A single wide row vector keeps the kernel
memory-bandwidth bound and avoids the generic LibTuner's per-call policy work.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.vocab_parallel_embedding import (
    _validate_vocab_parallel_embedding_inputs,
)
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts

logger = logging.getLogger(__name__)

_TILE_BYTES = 32768


@triton.jit(
    do_not_specialize=[
        "weight_stride",
        "org_vocab_start_index",
        "org_vocab_end_index",
        "added_vocab_start_index",
        "added_vocab_end_index",
        "added_row_offset",
    ]
)
def _vocab_parallel_embedding_ascend_kernel(
    out_ptr,
    input_ids_ptr,
    weight_ptr,
    num_tokens,
    embedding_dim,
    weight_stride,
    org_vocab_start_index,
    org_vocab_end_index,
    added_vocab_start_index,
    added_vocab_end_index,
    added_row_offset,
    BLOCK_SIZE: tl.constexpr,
    IS_DIVISIBLE: tl.constexpr,
    TOKEN_TILE: tl.constexpr,
):
    token_block = tl.program_id(0)
    column_tile = tl.program_id(1)
    offsets = column_tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets_i64 = offsets.to(tl.int64)
    mask = offsets < embedding_dim
    zeros = tl.zeros([BLOCK_SIZE], dtype=out_ptr.dtype.element_ty)

    for i in range(0, TOKEN_TILE):
        token_idx = token_block * TOKEN_TILE + i
        if token_idx < num_tokens:
            token_id = tl.load(input_ids_ptr + token_idx).to(tl.int64)
            in_org = (token_id >= org_vocab_start_index) & (
                token_id < org_vocab_end_index
            )
            in_added = (token_id >= added_vocab_start_index) & (
                token_id < added_vocab_end_index
            )
            valid = in_org | in_added
            dst_offs = token_idx.to(tl.int64) * embedding_dim + offsets_i64
            if valid:
                row = tl.where(
                    in_org,
                    token_id - org_vocab_start_index,
                    token_id + added_row_offset,
                )
                src_offs = row * weight_stride + offsets_i64
                if IS_DIVISIBLE:
                    values = tl.load(weight_ptr + src_offs)
                    tl.store(out_ptr + dst_offs, values)
                else:
                    values = tl.load(weight_ptr + src_offs, mask=mask, other=0)
                    tl.store(out_ptr + dst_offs, values, mask=mask)
            else:
                if IS_DIVISIBLE:
                    tl.store(out_ptr + dst_offs, zeros)
                else:
                    tl.store(out_ptr + dst_offs, zeros, mask=mask)


_MAX_TOKEN_TILE = 256
_FALLBACK_TARGET_PROGRAMS = 128
_VECTOR_CORES_CACHE = {}


def _get_vector_core_num(device) -> int:
    idx = 0 if device.index is None else int(device.index)
    cached = _VECTOR_CORES_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        _, cores = get_device_core_counts(device)
    except RuntimeError:
        return 0
    _VECTOR_CORES_CACHE[idx] = cores
    return cores


def _select_token_tile(num_tokens: int, target_programs: int) -> int:
    target = max(1, target_programs)
    return min(_MAX_TOKEN_TILE, max(1, (num_tokens + target - 1) // target))


def _select_block_size(embedding_dim: int, element_size: int) -> int:
    max_elems = max(1, _TILE_BYTES // max(1, element_size))
    max_pow2 = 1 << (max_elems.bit_length() - 1)
    dim_pow2 = 1 << (embedding_dim - 1).bit_length() if embedding_dim > 1 else 1
    return min(dim_pow2, max_pow2)


def vocab_parallel_embedding(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> torch.Tensor:
    """Ascend implementation of ``vocab_parallel_embedding``."""
    logger.debug("GEMS_ASCEND VOCAB_PARALLEL_EMBEDDING")
    (
        input_ids,
        weight,
        device,
        num_tokens,
        embedding_dim,
        org_vocab_start_index,
        org_vocab_end_index,
        added_vocab_start_index,
        added_vocab_end_index,
        added_row_offset,
    ) = _validate_vocab_parallel_embedding_inputs(
        input_ids,
        weight,
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    )
    result = torch.empty(
        (*input_ids.shape, embedding_dim), dtype=weight.dtype, device=device
    )
    if result.numel() == 0:
        return result

    block_size = _select_block_size(embedding_dim, weight.element_size())
    column_tiles = (embedding_dim + block_size - 1) // block_size
    vector_cores = _get_vector_core_num(device)
    target_blocks = (
        max(1, vector_cores // column_tiles)
        if vector_cores > 0
        else _FALLBACK_TARGET_PROGRAMS
    )
    token_tile = _select_token_tile(num_tokens, target_blocks)
    grid = (
        (num_tokens + token_tile - 1) // token_tile,
        column_tiles,
    )
    with runtime.torch_device_fn.device(device):
        _vocab_parallel_embedding_ascend_kernel[grid](
            result,
            input_ids,
            weight,
            num_tokens,
            embedding_dim,
            weight.stride(0),
            org_vocab_start_index,
            org_vocab_end_index,
            added_vocab_start_index,
            added_vocab_end_index,
            added_row_offset,
            BLOCK_SIZE=block_size,
            IS_DIVISIBLE=(embedding_dim % block_size == 0),
            TOKEN_TILE=token_tile,
        )
    return result


__all__ = ["vocab_parallel_embedding"]
