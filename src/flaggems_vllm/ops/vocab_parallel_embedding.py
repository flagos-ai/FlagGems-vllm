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
"""Fused vocab-parallel embedding lookup.

Drop-in replacement for vLLM's public ``vocab_parallel_embedding`` operator
(backed by ``torch.ops._C.vocab_parallel_embedding``): gather the embedding
rows owned by the current tensor-parallel rank and return zero rows for tokens
owned by other ranks, so the following all-reduce reconstructs the full
embedding.
"""

import logging
import operator

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("vocab_parallel_embedding"),
    key=["num_tokens", "embedding_dim"],
    strategy=["log", "log"],
    warmup=5,
    rep=20,
    cache_version="vocab-parallel-embedding-v2",
)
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
def _vocab_parallel_embedding_kernel(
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
):
    # num_tokens participates in the LibTuner key; the grid bounds token_idx.
    token_idx = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim

    token_id = tl.load(input_ids_ptr + token_idx).to(tl.int64)
    in_org = (token_id >= org_vocab_start_index) & (token_id < org_vocab_end_index)
    in_added = (token_id >= added_vocab_start_index) & (
        token_id < added_vocab_end_index
    )
    valid = in_org | in_added
    row = tl.where(
        in_org,
        token_id - org_vocab_start_index,
        token_id + added_row_offset,
    )
    safe_row = tl.where(valid, row, 0)

    offs64 = offs.to(tl.int64)
    src_offs = safe_row * weight_stride + offs64
    dst_offs = token_idx.to(tl.int64) * embedding_dim + offs64
    values = tl.load(weight_ptr + src_offs, mask=mask & valid, other=0.0)
    zero = tl.zeros([BLOCK_SIZE], dtype=out_ptr.dtype.element_ty)
    values = tl.where(valid, values, zero)
    tl.store(out_ptr + dst_offs, values, mask=mask)


def _index(value, name):
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


def _validate_vocab_parallel_embedding_inputs(
    input_ids,
    weight,
    org_vocab_start_index,
    org_vocab_end_index,
    num_org_vocab_padding,
    added_vocab_start_index,
    added_vocab_end_index,
):
    """Validate arguments and normalize scalar vocabulary-range inputs."""
    org_vocab_start_index = _index(org_vocab_start_index, "org_vocab_start_index")
    org_vocab_end_index = _index(org_vocab_end_index, "org_vocab_end_index")
    num_org_vocab_padding = _index(num_org_vocab_padding, "num_org_vocab_padding")
    added_vocab_start_index = _index(added_vocab_start_index, "added_vocab_start_index")
    added_vocab_end_index = _index(added_vocab_end_index, "added_vocab_end_index")

    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids must be a torch.Tensor")
    if input_ids.device.type == "meta":
        raise NotImplementedError(
            "vocab_parallel_embedding requires materialized input_ids"
        )
    if input_ids.device.type == "cpu":
        raise NotImplementedError(
            "vocab_parallel_embedding requires accelerator input_ids"
        )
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

    device = weight.device
    num_tokens, embedding_dim = input_ids.numel(), weight.shape[1]
    added_row_offset = (
        org_vocab_end_index
        - org_vocab_start_index
        + num_org_vocab_padding
        - added_vocab_start_index
    )
    return (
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
    """Gather this rank's embedding rows, zeroing tokens owned by other ranks.

    Args:
        input_ids: contiguous int32 or int64 token ids with any shape on the
            active accelerator device.
        weight: column-contiguous ``[num_rows, embedding_dim]`` shard weight
            with the same device as ``input_ids``. Rows may be padded by an
            arbitrary ``weight.stride(0)``.
        org_vocab_start_index: first original-vocabulary id owned by this rank.
        org_vocab_end_index: one past the last original-vocabulary id owned by
            this rank.
        num_org_vocab_padding: padding rows between the original and added
            vocabulary shards.
        added_vocab_start_index: first added-vocabulary (LoRA) id owned by this
            rank.
        added_vocab_end_index: one past the last added-vocabulary id owned by
            this rank.

    Returns:
        A new contiguous tensor of shape ``(*input_ids.shape, weight.shape[1])``
        with the same dtype and device as ``weight``.
    """
    logger.debug("GEMS VOCAB_PARALLEL_EMBEDDING")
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

    def grid(meta):
        return (num_tokens, triton.cdiv(embedding_dim, meta["BLOCK_SIZE"]))

    with runtime.torch_device_fn.device(device):
        _vocab_parallel_embedding_kernel[grid](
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
        )
    return result


__all__ = ["vocab_parallel_embedding"]
