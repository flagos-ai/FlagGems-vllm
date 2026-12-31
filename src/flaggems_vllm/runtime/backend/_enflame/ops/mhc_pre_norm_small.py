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

"""GCU small-row mHC Pre + RMSNorm with FP32 projection and BF16 premix."""

import logging
import math
from numbers import Integral, Real
from operator import index

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

__all__ = ["mhc_pre_norm_small"]


@triton.jit
def _project_kernel(X, FN, P, K: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    g = tl.program_id(1)
    offs = tl.arange(0, BK)
    acc = tl.zeros((BK,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offs
        x = tl.load(X + row * K + kk).to(tl.float32)
        w = tl.load(FN + g * K + kk).to(tl.float32)
        acc += x * w
    tl.store(P + row * 24 + g, tl.sum(acc, 0))


@triton.jit
def _mix_kernel(
    P,
    X,
    SCALE,
    BASE,
    PRE,
    POST,
    COMB,
    K: tl.constexpr,
    BK: tl.constexpr,
    ITERS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINKHORN_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BK)
    sq_acc = tl.zeros((BK,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offs
        xv = tl.load(X + row * K + kk).to(tl.float32)
        sq_acc += xv * xv
    sq = tl.sum(sq_acc, 0)
    inv = 1.0 / tl.sqrt(sq / K + RMS_EPS)
    n = tl.arange(0, 4)
    pre_dot = tl.load(P + row * 24 + n)
    post_dot = tl.load(P + row * 24 + 4 + n)
    pre_z = (pre_dot * inv) * tl.load(SCALE) + tl.load(BASE + n)
    post_z = (post_dot * inv) * tl.load(SCALE + 1) + tl.load(BASE + 4 + n)
    pre = tl.sigmoid(pre_z) + PRE_EPS
    post = tl.sigmoid(post_z) * POST_MULT
    tl.store(PRE + row * 4 + n, pre)
    tl.store(POST + row * 4 + n, post)
    comb_offs = n[:, None] * 4 + n[None, :]
    z = (tl.load(P + row * 24 + 8 + comb_offs) * inv) * tl.load(SCALE + 2) + tl.load(
        BASE + 8 + comb_offs
    )
    e = tl.exp(z - tl.max(z, 1)[:, None])
    c = e / tl.sum(e, 1)[:, None] + SINKHORN_EPS
    c = c / (tl.sum(c, 0)[None, :] + SINKHORN_EPS)
    for _ in range(ITERS - 1):
        c = c / (tl.sum(c, 1)[:, None] + SINKHORN_EPS)
        c = c / (tl.sum(c, 0)[None, :] + SINKHORN_EPS)
    tl.store(COMB + row * 16 + comb_offs, c)


@triton.jit
def _premix_norm_kernel(
    X,
    PRE,
    GAMMA,
    OUT,
    D: tl.constexpr,
    BD: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BD)
    y = tl.load(X + row * 4 * D + d).to(tl.float32) * tl.load(PRE + row * 4)
    for j in tl.static_range(1, 4):
        x = tl.load(X + (row * 4 + j) * D + d).to(tl.float32)
        y += x * tl.load(PRE + row * 4 + j)
    # The native path rounds the premix to BF16 before RMSNorm.
    y = y.to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(y * y, 0) / D + NORM_EPS)
    w = tl.load(GAMMA + d).to(tl.float32)
    tl.store(OUT + row * D + d, ((y * inv) * w).to(tl.bfloat16))


def mhc_pre_norm_small(
    residual,
    fn,
    hc_scale,
    hc_base,
    norm_weight,
    *,
    rms_eps=1e-5,
    hc_pre_eps=1e-6,
    hc_sinkhorn_eps=1e-6,
    norm_eps=1e-5,
    hc_post_mult_value=2.0,
    sinkhorn_repeat=20,
):
    """Return FP32 post/comb and BF16 normalized layer input for N<=4."""
    if residual.ndim != 3 or residual.shape[1:] != (4, 4096):
        raise ValueError("residual must be [N,4,4096]")
    b = residual.shape[0]
    if b > 4:
        raise NotImplementedError("small-row path requires N <= 4")
    if residual.device.type != "gcu":
        raise NotImplementedError("mhc_pre_norm_small requires GCU")
    specs = (
        (residual, residual.shape, torch.bfloat16),
        (fn, (24, 16384), torch.float32),
        (hc_scale, (3,), torch.float32),
        (hc_base, (24,), torch.float32),
        (norm_weight, (4096,), torch.bfloat16),
    )
    for tensor, shape, dtype in specs:
        if tensor.shape != shape or tensor.device != residual.device:
            raise ValueError("mHC input shape/device mismatch")
        if tensor.dtype != dtype or not tensor.is_contiguous():
            raise NotImplementedError(
                "mHC requires contiguous BF16 residual/norm and FP32 coefficients"
            )
        if tensor.requires_grad:
            raise NotImplementedError("only forward inference is supported")
    if not isinstance(sinkhorn_repeat, Integral):
        raise ValueError("sinkhorn_repeat must be a host integer")
    iters = index(sinkhorn_repeat)
    if iters < 1:
        raise ValueError("sinkhorn_repeat must be positive")
    params = (rms_eps, hc_pre_eps, hc_sinkhorn_eps, norm_eps, hc_post_mult_value)
    if not all(isinstance(v, Real) and math.isfinite(v) and v >= 0 for v in params):
        raise ValueError("epsilons and post multiplier must be finite and nonnegative")
    rms_eps, hc_pre_eps, hc_sinkhorn_eps, norm_eps, hc_post_mult_value = map(
        float, params
    )

    logger.debug("GEMS_ENFLAME MHC_PRE_NORM_SMALL")
    post = torch.empty((b, 4), device=residual.device, dtype=torch.float32)
    comb = torch.empty((b, 4, 4), device=residual.device, dtype=torch.float32)
    out = torch.empty((b, 4096), device=residual.device, dtype=torch.bfloat16)
    if b:
        partial = torch.empty((b, 24), device=residual.device, dtype=torch.float32)
        pre = torch.empty((b, 4), device=residual.device, dtype=torch.float32)
        _project_kernel[(b, 24)](residual, fn, partial, 16384, 1024)
        _mix_kernel[(b,)](
            partial,
            residual,
            hc_scale,
            hc_base,
            pre,
            post,
            comb,
            16384,
            1024,
            iters,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
        )
        _premix_norm_kernel[(b,)](residual, pre, norm_weight, out, 4096, 4096, norm_eps)
    return post.view(b, 4, 1), comb, out
