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

"""DeepSeek-V4 MoE gating: ``sqrt(softplus(x))`` then ``ev.topk``."""

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.ops.topk import pad_k
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.runtime.backend._evas.utils.readonly_data import (
    prepare_shared_readonly,
    preserve_readonly_contiguous,
)
from triton.language.extra import evas as ev

import flaggems_vllm.utils.triton_lang_extension as ext
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _topk_stable_equal_score_indices(
    scores,
    values,
    indices,
    N: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Match the generic kernel's smallest-expert-index rule on exact ties."""
    experts = tl.arange(0, BLOCK)
    slots = tl.arange(0, K_PAD)
    available = experts < N
    for rank in tl.static_range(K):
        value = tl.max(tl.where(slots == rank, values, -float("inf")), axis=0)
        winner = tl.min(tl.where(available & (scores == value), experts, BLOCK), axis=0)
        original = tl.max(tl.where(slots == rank, indices, -1), axis=0)
        winner = tl.where(winner < N, winner, original)
        indices = tl.where(slots == rank, winner, indices)
        available = available & (experts != winner)
    return indices


@libentry()
@triton.jit
def topk_softplus_sqrt_kernel(
    x_ptr,
    bias_ptr,
    input_ids_ptr,
    tid2eid_ptr,
    vals_ptr,
    idx_ptr,
    tei_ptr,
    stride0,
    stride1,
    rsf,
    N: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HASH: tl.constexpr,
    RENORM: tl.constexpr,
):
    pid = ext.program_id(0)
    o = tl.arange(0, BLOCK)
    k = tl.arange(0, K_PAD)
    valid = k < K

    x = tl.load(
        x_ptr + pid * stride0 + o * stride1,
        mask=o < N,
        other=0.0,
    ).to(tl.float32)
    raw = tl.sqrt(tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x))))

    if HASH:
        token_id = tl.load(input_ids_ptr + pid)
        i = tl.load(tid2eid_ptr + token_id * K + k, mask=valid, other=0).to(tl.int32)
        w = tl.gather(raw, i, 0)
    else:
        scores = raw
        if HAS_BIAS:
            scores = scores + tl.load(bias_ptr + o, mask=o < N, other=0.0).to(
                tl.float32
            )
        scores = tl.where(o < N, scores, -float("inf"))
        v, i = ev.topk(scores, k=K_PAD, axis=0, largest=True)
        i = i.to(tl.int32)
        i = _topk_stable_equal_score_indices(scores, v, i, N, K, K_PAD, BLOCK)
        if HAS_BIAS:
            w = tl.gather(raw, i, 0)
        else:
            w = v

    scale = rsf
    if RENORM:
        scale = rsf / (tl.sum(tl.where(valid, w, 0.0), axis=0) + 1e-8)
    tl.store(vals_ptr + pid * K + k, w * scale, mask=valid)
    tl.store(idx_ptr + pid * K + k, i, mask=valid)
    tl.store(
        tei_ptr + pid * K + k,
        (pid * K + k).to(tl.int32),
        mask=valid,
    )


def topk_softplus_sqrt(
    topk_weights,
    topk_indices,
    token_expert_indices,
    gating_output,
    renormalize,
    routed_scaling_factor,
    correction_bias=None,
    input_ids=None,
    tid2eid=None,
):
    logger.debug("GEMS EVAS TOPK_SOFTPLUS_SQRT (ev.topk)")
    num_tokens, num_experts = gating_output.shape
    if num_tokens == 0:
        return
    k = topk_weights.shape[1]
    assert topk_indices.dtype == torch.int32
    block, k_pad, n_chunks = pad_k(num_experts, k)
    assert n_chunks == 1, f"experts N={num_experts} exceeds on-chip BLOCK"

    use_hash = input_ids is not None and tid2eid is not None
    x = gating_output.contiguous()
    vals = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
    idx = topk_indices if topk_indices.is_contiguous() else topk_indices.contiguous()
    tei = (
        token_expert_indices
        if token_expert_indices.is_contiguous()
        else token_expert_indices.contiguous()
    )
    bias = (
        preserve_readonly_contiguous(correction_bias)
        if (correction_bias is not None and not use_hash)
        else x
    )
    ids = input_ids.contiguous() if use_hash else x
    if use_hash:
        table = prepare_shared_readonly(
            tid2eid,
            out=(topk_weights, topk_indices, token_expert_indices),
            name="tid2eid",
        )
        if not table.is_contiguous():
            table = table.contiguous()
    else:
        table = x

    with torch_device_fn.device(x.device):
        topk_softplus_sqrt_kernel[(num_tokens,)](
            x,
            bias,
            ids,
            table,
            vals,
            idx,
            tei,
            x.stride(0),
            x.stride(1),
            float(routed_scaling_factor),
            N=num_experts,
            K=k,
            K_PAD=k_pad,
            BLOCK=block,
            HAS_BIAS=correction_bias is not None,
            HASH=use_hash,
            RENORM=renormalize,
        )
    if vals is not topk_weights:
        topk_weights.copy_(vals)
    if idx is not topk_indices:
        topk_indices.copy_(idx)
    if tei is not token_expert_indices:
        token_expert_indices.copy_(tei)
