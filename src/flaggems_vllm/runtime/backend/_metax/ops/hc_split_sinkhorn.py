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

import logging
from contextlib import nullcontext
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.mhc.hc_split_sinkhorn import (
    hc_split_sinkhorn as _generic_hc_split_sinkhorn,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_SMALL_BATCH_LIMIT = 128


@lru_cache(maxsize=None)
def _is_c588(device_index):
    return "C588" in torch_device_fn.get_device_name(device_index)


@triton.jit
def _split_sinkhorn_small_batch(mixes, scale, base, pre, post, comb):
    token = tl.program_id(0)
    stream = tl.arange(0, 4)
    token_offset = token * 24
    pre_mix = tl.load(mixes + token_offset + stream) * tl.load(scale)
    pre_mix = pre_mix + tl.load(base + stream)
    post_index = 4 + stream
    post_mix = tl.load(mixes + token_offset + post_index) * tl.load(scale + 1)
    post_mix = post_mix + tl.load(base + post_index)
    tl.store(pre + token * 4 + stream, tl.sigmoid(pre_mix) + 1e-6)
    tl.store(post + token * 4 + stream, 2.0 * tl.sigmoid(post_mix))

    matrix_index = 4 * stream[:, None] + stream[None, :]
    mix_index = 8 + matrix_index
    weights = tl.load(mixes + token_offset + mix_index) * tl.load(scale + 2)
    weights = weights + tl.load(base + mix_index)
    weights = tl.exp(weights - tl.max(weights, axis=1)[:, None])
    weights = weights / tl.sum(weights, axis=1)[:, None] + 1e-6
    weights = weights / (tl.sum(weights, axis=0)[None, :] + 1e-6)
    # The initial row and column normalization counts as the first iteration.
    for _ in range(19):
        weights = weights / (tl.sum(weights, axis=1)[:, None] + 1e-6)
        weights = weights / (tl.sum(weights, axis=0)[None, :] + 1e-6)
    tl.store(comb + token * 16 + matrix_index, weights)


def _launch_small_batch(mixes, hc_scale, hc_base, num_tokens):
    outer_shape = mixes.shape[:-1]
    pre = mixes.new_empty((*outer_shape, 4))
    post = mixes.new_empty((*outer_shape, 4))
    comb = mixes.new_empty((*outer_shape, 4, 4))
    context = (
        nullcontext()
        if mixes.device.index == torch_device_fn.current_device()
        else torch_device_fn.device(mixes.device)
    )
    with context:
        _split_sinkhorn_small_batch[(num_tokens,)](
            mixes,
            hc_scale,
            hc_base,
            pre,
            post,
            comb,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return pre, post, comb


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_METAX HC_SPLIT_SINKHORN")
    if (
        hc_mult == 4
        and sinkhorn_iters == 20
        and eps == 1e-6
        and mixes.ndim >= 1
        and mixes.shape[-1] == 24
        and 1 <= (num_tokens := mixes.numel() // 24) <= _SMALL_BATCH_LIMIT
        and hc_scale.shape == (3,)
        and hc_base.shape == (24,)
        and mixes.dtype == hc_scale.dtype == hc_base.dtype == torch.float32
        and mixes.is_cuda
        and mixes.device == hc_scale.device == hc_base.device
        and mixes.is_contiguous()
        and hc_scale.is_contiguous()
        and hc_base.is_contiguous()
        and _is_c588(mixes.device.index)
    ):
        return _launch_small_batch(mixes, hc_scale, hc_base, num_tokens)
    return _generic_hc_split_sinkhorn(
        mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps
    )
