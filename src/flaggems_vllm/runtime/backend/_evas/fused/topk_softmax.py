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

"""MoE ``topk_softmax``: softmax then ``ev.topk``."""

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.ops.topk import pad_k
from flag_gems.runtime.backend._evas.utils.entry import libentry
from triton.language.extra import evas as ev

import flaggems_vllm.utils.triton_lang_extension as ext
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def topk_softmax_kernel(
    x_ptr,
    vals_ptr,
    idx_ptr,
    tei_ptr,
    stride0,
    stride1,
    total_rows,
    N: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    RENORM: tl.constexpr,
):
    pid = ext.program_id(0)
    o = tl.arange(0, BLOCK)
    k = tl.arange(0, K_PAD)

    x = tl.load(
        x_ptr + pid * stride0 + o * stride1,
        mask=o < N,
        other=-float("inf"),
    ).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    p = e / (tl.sum(e, axis=0) + 1e-8)
    v, i = ev.topk(p, k=K_PAD, axis=0, largest=True)
    valid = k < K
    if RENORM:
        v = v / (tl.sum(tl.where(valid, v, 0.0), axis=0) + 1e-8)
    tl.store(vals_ptr + pid * K + k, v, mask=valid)
    tl.store(idx_ptr + pid * K + k, i.to(tl.int32), mask=valid)
    tl.store(
        tei_ptr + pid * K + k,
        (k * total_rows + pid).to(tl.int32),
        mask=valid,
    )


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    e_score_correction_bias=None,
    is_padding: bool = False,
) -> None:
    logger.debug("GEMS EVAS TOPK_SOFTMAX (ev.topk)")
    num_tokens, num_experts = gating_output.shape
    if num_tokens == 0:
        return
    k = topk_weights.size(-1)
    assert k <= 32 and topk_indices.dtype == torch.int32
    block, k_pad, n_chunks = pad_k(num_experts, k)
    assert n_chunks == 1, f"experts N={num_experts} exceeds on-chip BLOCK"

    x = gating_output.contiguous()
    vals = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
    idx = topk_indices if topk_indices.is_contiguous() else topk_indices.contiguous()
    tei = (
        token_expert_indices
        if token_expert_indices.is_contiguous()
        else token_expert_indices.contiguous()
    )
    with torch_device_fn.device(x.device):
        topk_softmax_kernel[(num_tokens,)](
            x,
            vals,
            idx,
            tei,
            x.stride(0),
            x.stride(1),
            num_tokens,
            N=num_experts,
            K=k,
            K_PAD=k_pad,
            BLOCK=block,
            RENORM=renormalize,
        )
    if vals is not topk_weights:
        topk_weights.copy_(vals)
    if idx is not topk_indices:
        topk_indices.copy_(idx)
    if tei is not token_expert_indices:
        token_expert_indices.copy_(tei)
