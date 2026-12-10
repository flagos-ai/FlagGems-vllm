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

import triton
import triton.language as tl

from flaggems_vllm.ops.ihc.ihc_pre import (
    _BLOCK_D,
    _ihc_pre,
    _ihc_pre_stage1,
    _ihc_pre_stage2,
    _launch_ihc_pre,
)

logger = logging.getLogger(__name__)


@triton.jit
def _ihc_pre_short_row(
    X,
    W,
    Scale,
    Base,
    Y,
    Post,
    HC: tl.constexpr,
    D: tl.constexpr,
    STRIDE_N: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_D: tl.constexpr,
    STRIDE_S: tl.constexpr,
    STRIDE_B: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    HC_EPS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_D)
    valid = (h[:, None] < HC) & (d[None, :] < D)
    x = tl.load(
        X
        + row * STRIDE_N
        + h[:, None].to(tl.int64) * STRIDE_H
        + d[None, :].to(tl.int64) * STRIDE_D,
        valid,
        0,
    ).to(tl.float32)
    flat_size: tl.constexpr = BLOCK_H * BLOCK_D
    sumsq = tl.sum(tl.reshape(x * x, (flat_size,)), 0)
    inv_rms = tl.rsqrt(sumsq / (HC * D) + NORM_EPS)
    pre_scale = tl.load(Scale)
    post_scale = tl.load(Scale + STRIDE_S)
    weight_offset = h[:, None] * D + d[None, :]
    y = tl.full((BLOCK_D,), 0, tl.float32)
    # Keep the input tile live across the projections and the channel reduction.
    for c in tl.static_range(HC):
        pre_w = tl.load(W + c * HC * D + weight_offset, valid, 0)
        post_w = tl.load(W + (HC + c) * HC * D + weight_offset, valid, 0)
        pre_mix = tl.sum(tl.reshape(x * pre_w, (flat_size,)), 0)
        post_mix = tl.sum(tl.reshape(x * post_w, (flat_size,)), 0)
        pre = (
            tl.sigmoid(pre_mix * inv_rms * pre_scale + tl.load(Base + c * STRIDE_B))
            + HC_EPS
        )
        post = (
            MAGNITUDE
            * tl.sigmoid(
                post_mix * inv_rms * post_scale + tl.load(Base + (HC + c) * STRIDE_B)
            )
            + HC_EPS
        )
        channel = tl.sum(tl.where(h[:, None] == c, x, 0.0), 0)
        y += pre * channel
        tl.store(Post + row * HC + c, post)
    tl.store(Y + row * D + d, y, d < D)


@triton.jit
def _pack_ihc_inputs(
    X,
    Scale,
    Base,
    DenseX,
    DenseScale,
    DenseBase,
    D: tl.constexpr,
    HC: tl.constexpr,
    STRIDE_N: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_D: tl.constexpr,
    STRIDE_S: tl.constexpr,
    STRIDE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    hidden_block = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    d = hidden_block * BLOCK_D + tl.arange(0, BLOCK_D)
    x_row = X + (row // HC) * STRIDE_N + (row % HC) * STRIDE_H
    values = tl.load(x_row + d.to(tl.int64) * STRIDE_D, d < D, 0)
    tl.store(DenseX + row * D + d, values, d < D)
    if (row == 0) & (hidden_block == 0):
        gate = tl.arange(0, 2 * HC)
        tl.store(DenseBase + gate, tl.load(Base + gate * STRIDE_B))
        i = tl.arange(0, 2)
        tl.store(DenseScale + i, tl.load(Scale + i * STRIDE_S))


def _pack_strided_inputs(x, scale, base):
    block_d = 256
    n, hc, d = x.shape
    dense_x = x.new_empty(x.shape)
    dense_scale = scale.new_empty(scale.shape)
    dense_base = base.new_empty(base.shape)
    _pack_ihc_inputs[(triton.cdiv(d, block_d), n * hc)](
        x,
        scale,
        base,
        dense_x,
        dense_scale,
        dense_base,
        d,
        hc,
        *x.stride(),
        scale.stride(0),
        base.stride(0),
        block_d,
        num_warps=4,
    )
    return dense_x, dense_scale, dense_base


def _launch(x, weight, scale, base, magnitude, hc_eps, norm_eps, pipeline):
    n, hc, d = x.shape
    k = hc * d
    if n and hc <= 4 and k <= 1024:
        y = x.new_empty((n, d))
        post = weight.new_empty((n, hc))
        _ihc_pre_short_row[(n,)](
            x,
            weight,
            scale,
            base,
            y,
            post,
            hc,
            d,
            *x.stride(),
            scale.stride(0),
            base.stride(0),
            magnitude,
            hc_eps,
            norm_eps,
            triton.next_power_of_2(hc),
            triton.next_power_of_2(d),
            num_warps=4 if k <= 32 else 8,
            enable_fp_fusion=False,
        )
        return y, post

    # Independent K splits shorten each projection. On larger token grids
    # fewer splits reduce the workspace read by the second stage.
    block_m, block_k = 4, 256
    splits = 32 if n <= 512 else 16
    if not 32 <= n <= 8192 or hc != 4 or k % (block_k * splits):
        return _launch_ihc_pre(
            x, weight, scale, base, magnitude, hc_eps, norm_eps, pipeline
        )
    if x.stride(2) > 1:
        # Pack wide, strided prefill rows and both gate parameters in one launch.
        x, scale, base = _pack_strided_inputs(x, scale, base)
    else:
        x, scale, base = x.contiguous(), scale.contiguous(), base.contiguous()
    y = x.new_empty((n, d))
    post = weight.new_empty((n, hc))
    squares = weight.new_empty((splits, n))
    mix = weight.new_empty((splits, n, 2 * hc))
    _ihc_pre_stage1[(triton.cdiv(n, block_m), splits)](
        x,
        weight,
        squares,
        mix,
        n,
        X_STRIDE=k,
        K_CHUNK=k // splits,
        TWO_HC=2 * hc,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        NSPLIT=splits,
        NUM_STAGES=1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _ihc_pre_stage2[(n, triton.cdiv(d, _BLOCK_D))](
        x,
        mix,
        squares,
        scale,
        base,
        y,
        post,
        n,
        HIDDEN_SIZE=d,
        K_TOTAL=k,
        HC_MULT=hc,
        HC_POW2=hc,
        TWO_HC=2 * hc,
        NSPLIT=splits,
        BLOCK_S=splits,
        BLOCK_D=_BLOCK_D,
        MAGNITUDE=magnitude,
        NORM_EPS=norm_eps,
        HC_EPS=hc_eps,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y, post


def triton_ihc_pre(x, weight, scale, base, magnitude, hc_eps, norm_eps):
    logger.debug("GEMS_MTHREADS TRITON_IHC_PRE")
    return _ihc_pre(
        x, weight, scale, base, magnitude, hc_eps, norm_eps, _launcher=_launch
    )


def ihc_pre(x, weight, scale, base, magnitude, hc_eps, norm_eps):
    logger.debug("GEMS_MTHREADS IHC_PRE")
    return _ihc_pre(
        x, weight, scale, base, magnitude, hc_eps, norm_eps, _launcher=_launch
    )
