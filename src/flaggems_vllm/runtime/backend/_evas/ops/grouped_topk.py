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

"""DeepSeek-V2/V3 grouped MoE gating: one kernel, multiple ``ev.topk``."""

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.ops.topk import pad_k
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.runtime.backend._evas.utils.readonly_data import (
    preserve_readonly_contiguous,
)
from triton.language.extra import evas as ev

import flaggems_vllm.utils.triton_lang_extension as ext
from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def grouped_topk_kernel(
    scores_ptr,
    bias_ptr,
    vals_ptr,
    idx_ptr,
    stride0,
    stride1,
    rsf,
    N: tl.constexpr,
    N_GROUP: tl.constexpr,
    EPG: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_GROUP_PAD: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_GROUP: tl.constexpr,
    HAS_SIGMOID: tl.constexpr,
    RENORM: tl.constexpr,
):
    pid = ext.program_id(0)
    o = tl.arange(0, BLOCK)
    valid_e = o < N

    s = tl.load(scores_ptr + pid * stride0 + o * stride1, mask=valid_e, other=0.0).to(
        tl.float32
    )
    if HAS_SIGMOID:
        s = 1.0 / (1.0 + tl.exp(-s))
    b = tl.load(bias_ptr + o, mask=valid_e, other=0.0).to(tl.float32)
    sb = tl.where(valid_e, s + b, -float("inf"))

    # 1) per-group top-2 sum -> group_scores[N_GROUP]
    g_offs = tl.arange(0, BLOCK_GROUP)
    group_scores = tl.full([BLOCK_GROUP], -float("inf"), dtype=tl.float32)
    for g in tl.static_range(N_GROUP):
        xg = tl.where((o // EPG) == g, sb, -float("inf"))
        v2, _ = ev.topk(xg, k=2, axis=0, largest=True)
        gs = tl.sum(v2, axis=0)
        group_scores = tl.where(g_offs == g, gs, group_scores)

    # 2) select topk_group groups
    _, gi = ev.topk(group_scores, k=TOPK_GROUP_PAD, axis=0, largest=True)
    gi = gi.to(tl.int32)
    tg = tl.arange(0, TOPK_GROUP_PAD)

    # 3) keep experts whose group is among selected; topk experts
    expert_g = (o // EPG).to(tl.int32)
    selected = o < 0
    for t in tl.static_range(TOPK_GROUP):
        gid = tl.sum(tl.where(tg == t, gi, 0))
        selected = selected | ((expert_g == gid) & valid_e)
    sel = tl.where(selected, sb, -float("inf"))
    _, i = ev.topk(sel, k=TOPK_PAD, axis=0, largest=True)
    i = i.to(tl.int32)
    w = tl.gather(s, i, 0)

    k = tl.arange(0, TOPK_PAD)
    valid_k = k < TOPK
    scale = rsf
    if RENORM:
        scale = rsf / (tl.sum(tl.where(valid_k, w, 0.0), axis=0) + 1e-20)
    tl.store(vals_ptr + pid * TOPK + k, w * scale, mask=valid_k)
    tl.store(idx_ptr + pid * TOPK + k, i, mask=valid_k)


def grouped_topk(
    scores: torch.Tensor,
    n_group: int,
    topk_group: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    bias: torch.Tensor,
    scoring_func: int = 0,
    is_padding: torch.Tensor | None = None,
):
    logger.debug("GEMS_EVAS GROUPED_TOPK")
    if is_padding is not None:
        raise NotImplementedError("grouped_topk padding requires NVIDIA CUDA")
    assert scores.ndim == 2
    num_tokens, num_experts = scores.shape
    assert num_experts % n_group == 0
    assert n_group <= 32 and topk <= 32 and topk_group <= n_group
    assert scoring_func in (0, 1)
    if bias.dtype != scores.dtype:
        bias = cast_tensor(bias, scores.dtype)
    if bias.ndim != 1:
        bias = bias.flatten()
    bias = preserve_readonly_contiguous(bias)
    assert bias.numel() == num_experts

    epg = num_experts // n_group
    assert epg >= 2, "group score needs top-2 within each group"

    block, topk_pad, n_chunks = pad_k(num_experts, topk)
    assert n_chunks == 1, f"grouped_topk needs full expert row on chip, N={num_experts}"
    tg_pad = triton.next_power_of_2(topk_group)
    block_g = triton.next_power_of_2(n_group)
    assert tg_pad <= block_g

    topk_values = torch.empty(
        (num_tokens, topk), device=scores.device, dtype=torch.float32
    )
    topk_indices = torch.empty(
        (num_tokens, topk), device=scores.device, dtype=torch.int32
    )
    if num_tokens == 0:
        return topk_values, topk_indices

    x = scores.contiguous()
    with torch_device_fn.device(x.device):
        grouped_topk_kernel[(num_tokens,)](
            x,
            bias,
            topk_values,
            topk_indices,
            *x.stride(),
            float(routed_scaling_factor),
            N=num_experts,
            N_GROUP=n_group,
            EPG=epg,
            TOPK_GROUP=topk_group,
            TOPK=topk,
            TOPK_GROUP_PAD=tg_pad,
            TOPK_PAD=topk_pad,
            BLOCK=block,
            BLOCK_GROUP=block_g,
            HAS_SIGMOID=scoring_func == 1,
            RENORM=renormalize,
        )
    return topk_values, topk_indices
