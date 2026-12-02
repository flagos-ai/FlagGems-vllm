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

# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
#
# EVAS adaptation: EPU does not support int64, so the index math (including
# torch.repeat_interleave, which rejects Long) is done entirely in int32.
# The results are only consumed by kernels, which load them as int32 anyway,
# so no int64 cast is needed.
import torch
import triton

from .utils import tensor_cache


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.IntTensor:
    return (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int32)


@tensor_cache
def prepare_chunk_indices(
    cu_seqlens: torch.LongTensor, chunk_size: int
) -> torch.IntTensor:
    device = cu_seqlens.device
    chunk_counts = triton.cdiv(prepare_lens(cu_seqlens), chunk_size)
    cat_counts = torch.cat(  # allow-torch-compute
        [chunk_counts.new_zeros(1), chunk_counts]
    )
    chunk_offsets = cat_counts.cumsum(-1)  # allow-torch-compute
    chunk_arange = torch.arange(chunk_offsets[-1], device=device, dtype=torch.int32)
    seq_ids = torch.repeat_interleave(  # allow-torch-compute
        torch.arange(chunk_counts.numel(), device=device, dtype=torch.int32),
        chunk_counts,
    )
    chunk_ids = chunk_arange - torch.repeat_interleave(  # allow-torch-compute
        chunk_offsets[:-1], chunk_counts
    )
    return torch.stack([seq_ids, chunk_ids], 1)  # allow-torch-compute


@tensor_cache
def prepare_chunk_offsets(
    cu_seqlens: torch.LongTensor, chunk_size: int
) -> torch.IntTensor:
    chunk_counts = triton.cdiv(prepare_lens(cu_seqlens), chunk_size)
    cat_counts = torch.cat(  # allow-torch-compute
        [chunk_counts.new_zeros(1), chunk_counts]
    )
    return cat_counts.cumsum(-1)  # allow-torch-compute
