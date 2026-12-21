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

"""Split the long reduction for short, four-stream mHC batches on MTT S5000."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn


@lru_cache(maxsize=None)
def _is_s5000(index):
    name = torch_device_fn.get_device_name(index)
    return "S5000" in name.upper().replace("_", " ").split()


def supports_split_projection(residual, fn):
    """Called after the shared dtype, parameter size and layout checks."""
    return (
        residual.ndim == 3
        and 1 <= residual.shape[0] <= 64
        and residual.shape[1:] == (4, 3584)
        and residual.is_contiguous()
        and fn.is_contiguous()
        and fn.device == residual.device
        and residual.device.type == "musa"
        and _is_s5000(residual.device.index)
    )


@triton.jit
def _project(X, W, Partial, K: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    row = tl.program_id(1)
    part = tl.program_id(2)
    k = part * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + token * K + k, k < K, 0).to(tl.float32)
    if row == 24:
        v = x * x
    else:
        w = tl.load(W + row * K + k, k < K, 0)
        v = x * w
    tl.store(Partial + (token * 25 + row) * PARTS + part, tl.sum(v, axis=0))


@triton.jit
def _mix(
    Partial,
    Scale,
    Bias,
    Pre,
    Post,
    Comb,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    P: tl.constexpr,
    RMS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    EPS: tl.constexpr,
    MULT: tl.constexpr,
    REPEAT: tl.constexpr,
):
    # One warp per token finishes the projection and the 4x4 Sinkhorn step.
    t = tl.program_id(0)
    p = tl.arange(0, P)
    ptr = Partial + t * 25 * PARTS
    norm = tl.rsqrt(tl.sum(tl.load(ptr + 24 * PARTS + p, p < PARTS, 0), 0) / K + RMS)
    i = tl.arange(0, 4)
    offsets = i[:, None] * PARTS + p[None, :]
    pre = tl.sum(tl.load(ptr + offsets, p[None, :] < PARTS, 0), 1) * norm
    post = tl.sum(tl.load(ptr + 4 * PARTS + offsets, p[None, :] < PARTS, 0), 1) * norm
    tl.store(
        Pre + t * 4 + i, tl.sigmoid(pre * tl.load(Scale) + tl.load(Bias + i)) + PRE_EPS
    )
    tl.store(
        Post + t * 4 + i,
        tl.sigmoid(post * tl.load(Scale + 1) + tl.load(Bias + 4 + i)) * MULT,
    )
    j = tl.arange(0, 16)
    cm = tl.sum(
        tl.load(ptr + (8 + j[:, None]) * PARTS + p[None, :], p[None, :] < PARTS, 0), 1
    )
    a = tl.reshape(cm * norm * tl.load(Scale + 2) + tl.load(Bias + 8 + j), (4, 4))
    a = tl.exp(a - tl.max(a, 1)[:, None])
    a = a / tl.sum(a, 1)[:, None] + EPS
    a = a / (tl.sum(a, 0)[None, :] + EPS)
    for _ in range(REPEAT - 1):
        a = a / (tl.sum(a, 1)[:, None] + EPS)
        a = a / (tl.sum(a, 0)[None, :] + EPS)
    tl.store(Comb + t * 16 + j, tl.reshape(a, (16,)))


@triton.jit
def _aggregate(X, Pre, Out, H: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1) * B + tl.arange(0, B)
    v = tl.full((B,), 0, tl.float32)
    for i in tl.static_range(4):
        v += tl.load(Pre + t * 4 + i) * tl.load(X + (t * 4 + i) * H + h, h < H, 0).to(
            tl.float32
        )
    tl.store(Out + t * H + h, v, h < H)


@triton.jit
def _mix_norm(
    Partial,
    Scale,
    Bias,
    Pre,
    Post,
    Comb,
    X,
    G,
    Y,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    P: tl.constexpr,
    RMS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    EPS: tl.constexpr,
    MULT: tl.constexpr,
    REPEAT: tl.constexpr,
    NORM: tl.constexpr,
):
    t = tl.program_id(0)
    # The two programs for each token are independent. The second one
    # recomputes the four gates to avoid waiting for the Sinkhorn iterations.
    if tl.program_id(1) == 0:
        _mix(
            Partial,
            Scale,
            Bias,
            Pre,
            Post,
            Comb,
            K,
            PARTS,
            P,
            RMS,
            PRE_EPS,
            EPS,
            MULT,
            REPEAT,
        )
    else:
        p = tl.arange(0, P)
        ptr = Partial + t * 25 * PARTS
        norm = tl.rsqrt(
            tl.sum(tl.load(ptr + 24 * PARTS + p, p < PARTS, 0), 0) / K + RMS
        )
        i = tl.arange(0, 4096)
        v = tl.full((4096,), 0, tl.float32)
        for j in tl.static_range(4):
            a = tl.sum(tl.load(ptr + j * PARTS + p, p < PARTS, 0), 0) * norm
            gate = tl.sigmoid(a * tl.load(Scale) + tl.load(Bias + j)) + PRE_EPS
            v += gate * tl.load(X + (t * 4 + j) * 3584 + i, i < 3584, 0.0).to(
                tl.float32
            )
        # Keep the BF16 boundary of the original weighted residual.
        z = v.to(tl.bfloat16).to(tl.float32)
        w = tl.load(G + i, i < 3584, 0.0).to(tl.float32)
        tl.store(
            Y + t * 3584 + i, z * tl.rsqrt(tl.sum(z * z, 0) / 3584 + NORM) * w, i < 3584
        )


def mhc_pre_split(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_weight=None,
    norm_eps=0.0,
):
    # A conventional GEMM has few output tiles at these batch sizes.
    # Reduce 512 columns per program in FP32, keeping the 24 projection
    # rows and the squared norm (row 24) in the same temporary buffer.
    m, _, h = residual.shape
    k = 4 * h
    block = 512
    parts = triton.cdiv(k, block)
    opts = dict(device=residual.device, dtype=torch.float32)
    partial = torch.empty((m, 25, parts), **opts)
    pre = torch.empty((m, 4), **opts)
    post = torch.empty((m, 4, 1), **opts)
    comb = torch.empty((m, 4, 4), **opts)
    out = torch.empty((m, h), dtype=residual.dtype, device=residual.device)
    with torch_device_fn.device(residual.device):
        _project[(m, 25, parts)](residual, fn, partial, k, parts, block)
        if norm_weight is not None:
            _mix_norm[(m, 2)](
                partial,
                hc_scale,
                hc_base,
                pre,
                post,
                comb,
                residual,
                norm_weight,
                out,
                k,
                parts,
                triton.next_power_of_2(parts),
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_eps,
                num_warps=4,
            )
            return post, comb, out
        _mix[(m,)](
            partial,
            hc_scale,
            hc_base,
            pre,
            post,
            comb,
            k,
            parts,
            triton.next_power_of_2(parts),
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            num_warps=1,
        )
        _aggregate[(m, triton.cdiv(h, 256))](residual, pre, out, h, 256)
    return post, comb, out
