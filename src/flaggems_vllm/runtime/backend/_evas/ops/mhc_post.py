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

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.mhc.mhc_post import MixLayout

logger = logging.getLogger(__name__)


@triton.jit
def _mhc_post_generic_body(
    a_ptr,
    b_ptr,
    c_ptr,
    d_ptr,
    out_ptr,
    local_n,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_h = tl.program_id(1)
    h_off = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_off < H

    a_base = local_n * HC * HC
    b_base = local_n * HC * H
    c_base = local_n * HC
    d_base = local_n * H
    out_base = local_n * HC * H + pid_i * H

    x = tl.load(d_ptr + d_base + h_off, mask=h_mask, other=0.0).to(tl.float32)
    c_i = tl.load(c_ptr + c_base + pid_i).to(tl.float32)
    acc = c_i * x

    for j in tl.static_range(0, HC):
        a_ji = tl.load(a_ptr + a_base + j * HC + pid_i).to(tl.float32)
        residual_j = tl.load(
            b_ptr + b_base + j * H + h_off,
            mask=h_mask,
            other=0.0,
        ).to(tl.float32)
        acc += a_ji * residual_j

    tl.store(out_ptr + out_base + h_off, acc.to(tl.bfloat16), mask=h_mask)


@triton.jit
def _launch_mhc_post_generic(
    a_ptr,
    b_ptr,
    c_ptr,
    d_ptr,
    out_ptr,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    _mhc_post_generic_body(
        a_ptr,
        b_ptr,
        c_ptr,
        d_ptr,
        out_ptr,
        tl.program_id(2),
        H,
        HC,
        BLOCK_H,
    )


@triton.jit
def _mhc_post_hc4_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    d_ptr,
    out_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_h = tl.program_id(0)
    local_n = tl.program_id(1)
    h_off = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_off < H
    i_offs = tl.arange(0, 4)

    a_base = local_n * 16
    b_base = local_n * (4 * H)
    c_base = local_n * 4
    d_base = local_n * H

    x = tl.load(d_ptr + (d_base + h_off), mask=h_mask, other=0.0).to(tl.float32)
    c_vec = tl.load(c_ptr + (c_base + i_offs)).to(tl.float32)
    acc = c_vec[:, None] * x[None, :]

    for j in tl.static_range(0, 4):
        a_j = tl.load(a_ptr + (a_base + j * 4 + i_offs)).to(tl.float32)
        residual_j = tl.load(
            b_ptr + (b_base + j * H + h_off),
            mask=h_mask,
            other=0.0,
        ).to(tl.float32)
        acc += a_j[:, None] * residual_j[None, :]

    tl.store(
        out_ptr + (b_base + i_offs[:, None] * H + h_off[None, :]),
        acc.to(tl.bfloat16),
        mask=h_mask[None, :],
    )


def mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    mix_layout: MixLayout = MixLayout.TRANSPOSED,
) -> torch.Tensor:
    logger.debug("GEMS_EVAS MHC_POST")
    if not isinstance(mix_layout, MixLayout):
        raise TypeError(
            "mix_layout must be a MixLayout enum member, "
            f"got {type(mix_layout).__name__}"
        )
    if residual.dtype != torch.bfloat16:
        raise NotImplementedError("mHC post residual must use bfloat16")
    n, hc, hidden_size = residual.shape
    if x.shape != (n, hidden_size):
        raise ValueError(
            f"x must have shape ({n}, {hidden_size}), got {tuple(x.shape)}"
        )
    if post_layer_mix.shape not in ((n, hc, 1), (n, hc)):
        raise ValueError(
            f"post_layer_mix must have shape ({n}, {hc}, 1), got {tuple(post_layer_mix.shape)}"
        )
    if comb_res_mix.shape != (n, hc, hc):
        raise ValueError(
            f"comb_res_mix must have shape ({n}, {hc}, {hc}), got {tuple(comb_res_mix.shape)}"
        )

    out = torch.empty(
        (n, hc, hidden_size), dtype=residual.dtype, device=residual.device
    )
    if n == 0 or hidden_size == 0:
        return out

    if mix_layout is MixLayout.NATURAL:
        a = comb_res_mix.transpose(-1, -2).contiguous()
    else:
        a = comb_res_mix.contiguous()
    b = residual.contiguous()
    c = post_layer_mix.squeeze(-1).contiguous()
    d = x.contiguous()

    if hc == 4 and n >= 4:
        block_h = min(1024, max(16, triton.next_power_of_2(hidden_size)))
        grid = (triton.cdiv(hidden_size, block_h), n)
        _mhc_post_hc4_kernel[grid](
            a,
            b,
            c,
            d,
            out,
            H=hidden_size,
            BLOCK_H=block_h,
            num_warps=1,
            num_stages=1,
        )
        return out

    block_h = min(512, max(16, triton.next_power_of_2(hidden_size)))
    grid = (hc, triton.cdiv(hidden_size, block_h), n)

    _launch_mhc_post_generic[grid](
        a,
        b,
        c,
        d,
        out,
        H=hidden_size,
        HC=hc,
        BLOCK_H=block_h,
        num_warps=1,
        num_stages=1,
    )

    return out


__all__ = ["mhc_post"]
