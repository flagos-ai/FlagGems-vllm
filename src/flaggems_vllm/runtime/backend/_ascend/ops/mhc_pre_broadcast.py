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

"""Ascend first-layer mHC with four identical residual streams.

The projection is stored channel-first so each gate and each of the sixteen
Sinkhorn entries is a contiguous vector of tokens. Only the sum of the four
pre gates is needed to broadcast and normalize a row. Both the projection
and the collapsed row must round through BF16 before subsequent FP32 math.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def derive_fn_broadcast(fn: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """Fold input streams once at checkpoint load."""
    import flag_gems

    return flag_gems.sum_dim(fn.view(fn.shape[0], hc_mult, -1), [1]).contiguous()


def mhc_pre_broadcast(
    residual: torch.Tensor,
    fn_broadcast: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-6,
    hc_mult: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project a BF16 [T, H] residual and return residual, post, comb and input."""
    logger.debug("GEMS_ASCEND MHC_PRE_BROADCAST")
    if hc_mult != 4:
        raise NotImplementedError("mhc_pre_broadcast requires hc_mult == 4")
    assert residual.ndim == 2 and residual.dtype == torch.bfloat16
    tokens, hidden = residual.shape
    assert fn_broadcast.shape == (24, hidden) and fn_broadcast.dtype == torch.float32
    assert hc_scale.shape == (3,) and hc_scale.dtype == torch.float32
    assert hc_base.shape == (24,) and hc_base.dtype == torch.float32
    assert norm_weight is not None and norm_weight.shape == (hidden,)
    device = residual.device
    if any(x.device != device for x in (fn_broadcast, hc_scale, hc_base, norm_weight)):
        raise ValueError("mhc_pre_broadcast inputs must be on the same device")

    residual_out = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    post = torch.empty((tokens, 4, 1), dtype=torch.float32, device=device)
    comb = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    layer_input = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    if tokens == 0:
        return residual_out, post, comb, layer_input
    if hidden == 0:
        raise NotImplementedError("mhc_pre_broadcast requires a positive hidden size")

    x = residual.contiguous()
    fn = fn_broadcast.contiguous()
    projection = torch.empty((32, tokens), dtype=torch.bfloat16, device=device)
    sq = torch.empty(tokens, dtype=torch.float32, device=device)
    pre_sum = torch.empty_like(sq)

    # A single Cube tile underfills the device at decode. Parallelize over the
    # 24 independent dot products instead, without a separate weight cast.
    if tokens <= 8:
        _project_decode[(tokens * 24,)](
            x,
            fn,
            projection,
            sq,
            tokens,
            hidden,
            BLOCK_K=min(2048, triton.next_power_of_2(hidden)),
        )
    else:
        # A separate conversion launch costs more than it saves for short
        # prefills. For long sequences, pack once and reuse the padded weight
        # in all Cube tiles without caching tensors across calls.
        if tokens > 2048:
            weight = torch.empty((32, hidden), dtype=torch.bfloat16, device=device)
            _pack_weight[(32,)](fn, weight, hidden, BLOCK_K=2048)
        else:
            weight = fn
        block_m = min(128, max(16, triton.next_power_of_2(triton.cdiv(tokens, 16))))
        _project_prefill[(triton.cdiv(tokens, block_m),)](
            x,
            weight,
            projection,
            sq,
            tokens,
            hidden,
            BLOCK_M=block_m,
            BLOCK_K=256,
            BLOCK_SQ=128 if block_m == 128 else 256,
            ALIGNED=tokens % block_m == 0 and hidden % 256 == 0,
        )

    block_t = min(256, max(32, triton.next_power_of_2(triton.cdiv(tokens, 32))))
    _mix[(triton.cdiv(tokens, block_t),)](
        projection,
        sq,
        hc_scale.contiguous(),
        hc_base.contiguous(),
        pre_sum,
        post,
        comb,
        tokens,
        hidden,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        BLOCK_T=block_t,
    )

    norm_args = (x, pre_sum, norm_weight.contiguous(), residual_out, layer_input)
    if hidden <= 4096:
        # SIMD on Ascend supports non-power-of-two vectors. Use the exact
        # width for aligned rows and a masked tile for arbitrary tails.
        aligned = hidden % 256 == 0
        block_h = hidden if aligned else triton.next_power_of_2(hidden)
        rows = 4 if block_h <= 1280 else 2 if block_h <= 2560 else 1
        if tokens % rows:
            rows = 1
        cores = triton.runtime.driver.active.utils.get_device_properties(device.index)[
            "num_vectorcore"
        ]
        _broadcast_norm[(min(cores, tokens // rows),)](
            *norm_args, tokens, hidden, norm_eps, rows, block_h, aligned
        )
    else:
        _broadcast_norm_wide[(tokens,)](*norm_args, hidden, norm_eps, BLOCK_H=4096)
    return residual_out, post, comb, layer_input


@triton.jit
def _project_decode(X, W, PROJ, SQ, T, H, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    t = pid // 24
    c = pid % 24
    dot = 0.0
    sq = 0.0
    for k0 in range(0, H, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + t * H + k, k < H, 0.0).to(tl.float32)
        w = tl.load(W + c * H + k, k < H, 0.0).to(tl.bfloat16)
        dot += tl.sum(x * w.to(tl.float32), 0)
        if c == 0:
            sq += tl.sum(x * x, 0)
    tl.store(PROJ + c * T + t, dot.to(tl.bfloat16))
    if c == 0:
        tl.store(SQ + t, sq)


@triton.jit
def _pack_weight(W, PACKED, H, BLOCK_K: tl.constexpr):
    c = tl.program_id(0)
    for k0 in range(0, H, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(W + c * H + k, (k < H) & (c < 24), 0.0)
        tl.store(PACKED + c * H + k, w.to(tl.bfloat16), k < H)


@triton.jit
def _project_prefill(
    X,
    W,
    PROJ,
    SQ,
    T,
    H,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_SQ: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    c = tl.arange(0, 32)
    acc = tl.zeros((32, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        xp = X + t[:, None] * H + k[None, :]
        wp = W + c[:, None] * H + k[None, :]
        if ALIGNED:
            x = tl.load(xp)
            if W.dtype.element_ty == tl.float32:
                w = tl.load(wp, c[:, None] < 24, 0.0).to(tl.bfloat16)
            else:
                w = tl.load(wp)
        else:
            x = tl.load(xp, (t[:, None] < T) & (k[None, :] < H), 0.0)
            w = tl.load(wp, (c[:, None] < 24) & (k[None, :] < H), 0.0).to(tl.bfloat16)
        acc = tl.dot(w, tl.trans(x), acc)
    dst = PROJ + c[:, None] * T + t[None, :]
    tl.store(dst, acc.to(tl.bfloat16), None if ALIGNED else t[None, :] < T)

    # Keep the vector reduction separate from the Cube loop. Its tile
    # contains at most 16K FP32 elements, including for 128-token blocks.
    sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_SQ):
        k = k0 + tl.arange(0, BLOCK_SQ)
        xp = X + t[:, None] * H + k[None, :]
        if ALIGNED:
            x = tl.load(xp).to(tl.float32)
        else:
            x = tl.load(xp, (t[:, None] < T) & (k[None, :] < H), 0.0).to(tl.float32)
        sq += tl.sum(x * x, 1)
    tl.store(SQ + t, sq, None if ALIGNED else t < T)


@triton.jit
def _logit(PROJ, BASE, t, T, inv, scale, C: tl.constexpr):
    p = tl.load(PROJ + C * T + t, t < T, 0.0).to(tl.float32)
    return p * inv * scale + tl.load(BASE + C)


@triton.jit
def _softmax4(a, b, c, d, eps):
    m = tl.maximum(tl.maximum(a, b), tl.maximum(c, d))
    a = tl.exp(a - m)
    b = tl.exp(b - m)
    c = tl.exp(c - m)
    d = tl.exp(d - m)
    inv = 1.0 / (a + b + c + d)
    return a * inv + eps, b * inv + eps, c * inv + eps, d * inv + eps


@triton.jit
def _normalize4(a, b, c, d, eps):
    inv = 1.0 / (a + b + c + d + eps)
    return a * inv, b * inv, c * inv, d * inv


@triton.jit
def _interleave4(a, b, c, d):
    return tl.interleave(tl.interleave(a, c), tl.interleave(b, d))


@triton.jit
def _mix(
    PROJ,
    SQ,
    SCALE,
    BASE,
    PRE_SUM,
    POST,
    COMB,
    T,
    H,
    rms_eps,
    pre_eps,
    eps,
    post_mult,
    repeat,
    BLOCK_T: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = t < T
    # The four identical copies cancel in sum(x^2) / H.
    inv = tl.rsqrt(tl.load(SQ + t, mask, 0.0) / H + rms_eps)
    s0 = tl.load(SCALE)
    s1 = tl.load(SCALE + 1)
    s2 = tl.load(SCALE + 2)
    p0 = tl.sigmoid(_logit(PROJ, BASE, t, T, inv, s0, 0)) + pre_eps
    p1 = tl.sigmoid(_logit(PROJ, BASE, t, T, inv, s0, 1)) + pre_eps
    p2 = tl.sigmoid(_logit(PROJ, BASE, t, T, inv, s0, 2)) + pre_eps
    p3 = tl.sigmoid(_logit(PROJ, BASE, t, T, inv, s0, 3)) + pre_eps
    tl.store(PRE_SUM + t, p0 + p1 + p2 + p3, mask)

    q0 = tl.sigmoid(_logit(PROJ, BASE, t, T, inv, s1, 4)) * post_mult
    q1 = tl.sigmoid(_logit(PROJ, BASE, t, T, inv, s1, 5)) * post_mult
    q2 = tl.sigmoid(_logit(PROJ, BASE, t, T, inv, s1, 6)) * post_mult
    q3 = tl.sigmoid(_logit(PROJ, BASE, t, T, inv, s1, 7)) * post_mult
    post = tl.reshape(_interleave4(q0, q1, q2, q3), (BLOCK_T, 4))
    tl.store(POST + t[:, None] * 4 + tl.arange(0, 4)[None, :], post, mask[:, None])

    # Each 4x4 entry is a vector across tokens. Keep all Sinkhorn rounds
    # on chip and make repeat a runtime bound so 3/10/20 reuse the same loop.
    c00, c01, c02, c03 = _softmax4(
        _logit(PROJ, BASE, t, T, inv, s2, 8),
        _logit(PROJ, BASE, t, T, inv, s2, 9),
        _logit(PROJ, BASE, t, T, inv, s2, 10),
        _logit(PROJ, BASE, t, T, inv, s2, 11),
        eps,
    )
    c10, c11, c12, c13 = _softmax4(
        _logit(PROJ, BASE, t, T, inv, s2, 12),
        _logit(PROJ, BASE, t, T, inv, s2, 13),
        _logit(PROJ, BASE, t, T, inv, s2, 14),
        _logit(PROJ, BASE, t, T, inv, s2, 15),
        eps,
    )
    c20, c21, c22, c23 = _softmax4(
        _logit(PROJ, BASE, t, T, inv, s2, 16),
        _logit(PROJ, BASE, t, T, inv, s2, 17),
        _logit(PROJ, BASE, t, T, inv, s2, 18),
        _logit(PROJ, BASE, t, T, inv, s2, 19),
        eps,
    )
    c30, c31, c32, c33 = _softmax4(
        _logit(PROJ, BASE, t, T, inv, s2, 20),
        _logit(PROJ, BASE, t, T, inv, s2, 21),
        _logit(PROJ, BASE, t, T, inv, s2, 22),
        _logit(PROJ, BASE, t, T, inv, s2, 23),
        eps,
    )
    c00, c10, c20, c30 = _normalize4(c00, c10, c20, c30, eps)
    c01, c11, c21, c31 = _normalize4(c01, c11, c21, c31, eps)
    c02, c12, c22, c32 = _normalize4(c02, c12, c22, c32, eps)
    c03, c13, c23, c33 = _normalize4(c03, c13, c23, c33, eps)

    for _ in range(repeat - 1):
        c00, c01, c02, c03 = _normalize4(c00, c01, c02, c03, eps)
        c10, c11, c12, c13 = _normalize4(c10, c11, c12, c13, eps)
        c20, c21, c22, c23 = _normalize4(c20, c21, c22, c23, eps)
        c30, c31, c32, c33 = _normalize4(c30, c31, c32, c33, eps)
        c00, c10, c20, c30 = _normalize4(c00, c10, c20, c30, eps)
        c01, c11, c21, c31 = _normalize4(c01, c11, c21, c31, eps)
        c02, c12, c22, c32 = _normalize4(c02, c12, c22, c32, eps)
        c03, c13, c23, c33 = _normalize4(c03, c13, c23, c33, eps)

    # Interleave columns first, then rows, for a contiguous token-major store.
    a = _interleave4(c00, c10, c20, c30)
    b = _interleave4(c01, c11, c21, c31)
    c = _interleave4(c02, c12, c22, c32)
    d = _interleave4(c03, c13, c23, c33)
    comb = tl.reshape(_interleave4(a, b, c, d), (BLOCK_T, 16))
    tl.store(COMB + t[:, None] * 16 + tl.arange(0, 16)[None, :], comb, mask[:, None])


@triton.jit
def _broadcast_norm(
    X,
    PRE_SUM,
    WEIGHT,
    RESIDUAL_OUT,
    Y,
    T,
    H,
    norm_eps,
    ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    # Keep weights in UB across rows and overlap stores with the next tile.
    h = tl.arange(0, BLOCK_H)
    width = BLOCK_H if ALIGNED else H
    h_mask = None if ALIGNED else h < H
    w = tl.load(WEIGHT + h, h_mask, None if ALIGNED else 0.0)
    w = w.to(tl.bfloat16).to(tl.float32)
    for tile in range(tl.program_id(0), T // ROWS, tl.num_programs(0)):
        t = tile * ROWS + tl.arange(0, ROWS)
        pre = tl.load(PRE_SUM + t)
        idx = t[:, None] * width + h[None, :]
        mask = None if ALIGNED else h[None, :] < H
        x = tl.load(X + idx, mask, None if ALIGNED else 0.0)
        for i in tl.static_range(4):
            dst = (4 * t[:, None] + i) * width + h[None, :]
            tl.store(RESIDUAL_OUT + dst, x, mask)
        raw = (pre[:, None] * x.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        inv = tl.rsqrt(tl.sum(raw * raw, 1) / width + norm_eps)
        tl.store(Y + idx, raw * inv[:, None] * w[None, :], mask)


@triton.jit
def _broadcast_norm_wide(
    X, PRE_SUM, WEIGHT, RESIDUAL_OUT, Y, H, norm_eps, BLOCK_H: tl.constexpr
):
    # A wide row does not fit in one tile. Broadcast in the first pass only.
    t = tl.program_id(0)
    pre = tl.load(PRE_SUM + t)
    sq = 0.0
    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        x = tl.load(X + t * H + h, h < H, 0.0)
        for i in tl.static_range(4):
            tl.store(RESIDUAL_OUT + (4 * t + i) * H + h, x, h < H)
        raw = (pre * x.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        sq += tl.sum(raw * raw, 0)
    inv = tl.rsqrt(sq / H + norm_eps)
    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        x = tl.load(X + t * H + h, h < H, 0.0)
        raw = (pre * x.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        w = tl.load(WEIGHT + h, h < H, 0.0).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + t * H + h, raw * inv * w, h < H)
