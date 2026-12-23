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
from functools import lru_cache

import torch

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _supports_device(device):
    return (
        runtime.device.vendor_name == "metax"
        and runtime.torch_device_fn.get_device_name(device) == "MetaX C550"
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
    logger.debug("GEMS VOCAB_PARALLEL_EMBEDDING")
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
    from flaggems_vllm.runtime.backend._metax.ops.vocab_parallel_embedding import (
        launch_sharded_embedding,
    )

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
