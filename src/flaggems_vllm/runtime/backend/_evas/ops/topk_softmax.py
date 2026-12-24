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

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.ops.topk import pad_k
from flag_gems.runtime.backend._evas.utils.entry import libentry
from triton.language.extra import evas as ev

import flaggems_vllm.utils.triton_lang_extension as ext
from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def topk_softmax_kernel(
    x_ptr,
    vals_ptr,
    idx_ptr,
    tei_ptr,
    bias_ptr,
    pad_ptr,
    stride0,
    stride1,
    total_rows,
    N: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    RENORM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    pid = ext.program_id(0)
    o = tl.arange(0, BLOCK)
    k = tl.arange(0, K_PAD)
    valid = k < K

    x = tl.load(
        x_ptr + pid * stride0 + o * stride1,
        mask=o < N,
        other=-float("inf"),
    ).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    p = e / tl.sum(e, axis=0)
    if HAS_BIAS or HAS_PADDING:
        # Match shared routing for nonfinite rows and first-index ties.
        invalid = (x != x) | (x == float("inf"))
        valid_row = tl.sum(invalid.to(tl.int32), axis=0) == 0
        p = tl.where(valid_row & (p == p), p, 0.0)
        scores = p
        if HAS_BIAS:
            bias = tl.load(bias_ptr + o, mask=o < N, other=0.0).to(tl.float32)
            scores = p + bias
        scores = tl.where(o < N, scores, -float("inf"))
        v = tl.full((K_PAD,), 0.0, tl.float32)
        i = tl.full((K_PAD,), 0, tl.int32)
        for rank in range(K):
            peak = tl.max(scores, axis=0)
            expert = tl.min(tl.where(scores == peak, o, N), axis=0)
            value = tl.sum(tl.where(o == expert, p, 0.0), axis=0)
            v = tl.where(k == rank, value, v)
            i = tl.where(k == rank, expert, i)
            scores = tl.where(o == expert, -float("inf"), scores)
    else:
        v, i = ev.topk(p, k=K_PAD, axis=0, largest=True)

    if RENORM:
        selected_sum = tl.sum(tl.where(valid, v, 0.0), axis=0)
        v = v / tl.where(selected_sum > 0.0, selected_sum, 1.0)

    i_out = i.to(tl.int32)
    if HAS_PADDING:
        is_pad = tl.load(pad_ptr + pid) != 0
        v = tl.where(is_pad, 0.0, v)
        i_out = tl.where(is_pad, -1, i_out)

    tl.store(vals_ptr + pid * K + k, v, mask=valid)
    tl.store(idx_ptr + pid * K + k, i_out, mask=valid)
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
    e_score_correction_bias: torch.Tensor | None = None,
    is_padding: torch.Tensor | bool | None = None,
) -> None:
    logger.debug("GEMS_EVAS TOPK_SOFTMAX")
    if isinstance(is_padding, bool):
        if is_padding:
            raise TypeError("is_padding must be a boolean tensor or None")
        pad_tensor = None
    else:
        pad_tensor = is_padding
    num_tokens, num_experts = gating_output.shape
    if num_tokens == 0:
        return
    k = topk_weights.size(-1)
    assert k <= 32
    if topk_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_indices must have dtype torch.int32 or torch.int64")
    if token_expert_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            "token_expert_indices must have dtype torch.int32 or torch.int64"
        )
    block, k_pad, n_chunks = pad_k(num_experts, k)
    assert n_chunks == 1, f"experts N={num_experts} exceeds on-chip BLOCK"

    x = gating_output.contiguous()
    vals = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
    idx_needs_cast = topk_indices.dtype != torch.int32
    if idx_needs_cast:
        idx = torch.empty(
            topk_indices.shape, dtype=torch.int32, device=topk_indices.device
        )
    elif topk_indices.is_contiguous():
        idx = topk_indices
    else:
        idx = topk_indices.contiguous()

    tei_needs_cast = token_expert_indices.dtype != torch.int32
    if tei_needs_cast:
        tei = torch.empty(
            token_expert_indices.shape,
            dtype=torch.int32,
            device=token_expert_indices.device,
        )
    elif token_expert_indices.is_contiguous():
        tei = token_expert_indices
    else:
        tei = token_expert_indices.contiguous()

    has_bias = e_score_correction_bias is not None
    if has_bias:
        if (
            e_score_correction_bias.ndim != 1
            or e_score_correction_bias.numel() != num_experts
        ):
            raise ValueError(
                f"e_score_correction_bias must have shape ({num_experts},), "
                f"got {tuple(e_score_correction_bias.shape)}"
            )
        bias = e_score_correction_bias.contiguous()
    else:
        bias = vals

    has_padding = pad_tensor is not None
    if has_padding:
        if pad_tensor.ndim != 1 or pad_tensor.numel() != num_tokens:
            raise ValueError(
                f"is_padding must have shape ({num_tokens},), "
                f"got {tuple(pad_tensor.shape)}"
            )
        pad = (
            pad_tensor.contiguous()
            if pad_tensor.dtype in (torch.bool, torch.int32)
            else cast_tensor(pad_tensor.contiguous(), torch.int32)
        )
    else:
        pad = idx

    with torch_device_fn.device(x.device):
        topk_softmax_kernel[(num_tokens,)](
            x,
            vals,
            idx,
            tei,
            bias,
            pad,
            x.stride(0),
            x.stride(1),
            num_tokens,
            N=num_experts,
            K=k,
            K_PAD=k_pad,
            BLOCK=block,
            RENORM=renormalize,
            HAS_BIAS=has_bias,
            HAS_PADDING=has_padding,
            num_warps=1,
            num_stages=1,
        )
    if vals is not topk_weights:
        topk_weights.copy_(vals)
    if idx_needs_cast:
        topk_indices.copy_(cast_tensor(idx, topk_indices.dtype))
    elif idx is not topk_indices:
        topk_indices.copy_(idx)
    if tei_needs_cast:
        token_expert_indices.copy_(cast_tensor(tei, token_expert_indices.dtype))
    elif tei is not token_expert_indices:
        token_expert_indices.copy_(tei)
