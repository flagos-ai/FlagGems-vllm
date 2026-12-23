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

"""Two-stage mHC pre on MTT S5000 mirroring ``mate.mhc_pre``."""

from contextlib import nullcontext
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.mhc.mhc_pre import (
    _LLC_OPT,
    _mhc_pre_fn_packed_cached,
    mhc_pre_packed_reader_kernel,
)
from flaggems_vllm.runtime import torch_device_fn


@lru_cache(maxsize=None)
def _is_s5000(index):
    name = torch_device_fn.get_device_name(index)
    return "S5000" in name.upper().replace("_", " ").split()


def supports_split_projection(residual, fn):
    """Return True for MTT S5000 dense hc_mult == 4 shapes on the split-K path."""
    if not (
        residual.ndim == 3
        and residual.is_contiguous()
        and fn.is_contiguous()
        and fn.device == residual.device
        and residual.device.type == "musa"
        and _is_s5000(residual.device.index)
    ):
        return False
    n, hc_mult, hidden = residual.shape
    if hc_mult != 4 or fn.shape != (24, 4 * hidden):
        return False
    if hidden % 64 != 0:
        return False
    if hidden == 3584 and 1 <= n <= 64:
        return True
    if n == 512 and hidden in (1280, 2560):
        return True
    return False


def _stage1_block(m, k):
    """Choose the stage-1 split-K slice width dividing ``k``."""
    tiles = max(1, -(-m // 64))  # worst-case token tiles (reader BLOCK_M <= 128)
    target = 80 if m > 64 else 56  # measured CTA balance for stage 1 vs stage 2
    for block in (512, 256):
        if k % block == 0 and tiles * (k // block) >= target:
            return block
    # Fallback ensures the slice width always divides k.
    block = 256
    while block > 1 and k % block:
        block >>= 1
    return block


def _prune_stage2(configs, named_args, **kwargs):
    """Restrict tiny batches (M <= 4) to BH=32."""
    m = named_args.get("M")
    if m is not None and m <= 4:
        keep = [c for c in configs if c.kwargs.get("BH") == 32]
        if keep:
            return keep
    return configs


@triton.jit
def _sinkhorn(cmv, norm, Scale, Bias, EPS: tl.constexpr, REPEAT: tl.constexpr):
    j16 = tl.arange(0, 16)
    # Reduce comb logits and run the vectorized 4x4 Sinkhorn fixpoint.
    a = tl.reshape(cmv * norm * tl.load(Scale + 2) + tl.load(Bias + 8 + j16), (4, 4))
    a = tl.exp(a - tl.max(a, 1)[:, None])
    # Multiply by reciprocals to reduce division instructions.
    a = a * (1.0 / tl.sum(a, 1)[:, None]) + EPS
    a = a * (1.0 / (tl.sum(a, 0)[None, :] + EPS))
    for _ in range(REPEAT - 1):
        a = a * (1.0 / tl.sum(a, 1)[:, None]) + EPS
        a = a * (1.0 / (tl.sum(a, 0)[None, :] + EPS))
    return a


@triton.jit
def _mix_norm(
    D,
    S,
    X,
    Scale,
    Bias,
    Post,
    Comb,
    Out,
    G,
    M,
    PARTS: tl.constexpr,
    P: tl.constexpr,
    RMS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    EPS: tl.constexpr,
    MULT: tl.constexpr,
    REPEAT: tl.constexpr,
    NORM: tl.constexpr,
):
    # Both programs read the packed split-K buffers from the shared projection.
    t = tl.program_id(0)
    p = tl.arange(0, P)
    mask = p < PARTS
    row = (p * M + t) * 32
    sq = tl.sum(tl.load(S + p * M + t, mask, 0.0), 0)
    norm = tl.rsqrt(sq / 14336 + RMS)
    if tl.program_id(1) == 0:
        i4 = tl.arange(0, 4)
        j16 = tl.arange(0, 16)
        post = (
            tl.sum(tl.load(D + row[:, None] + 4 + i4[None, :], mask[:, None], 0.0), 0)
            * norm
        )
        cmv = tl.sum(
            tl.load(D + row[:, None] + 8 + j16[None, :], mask[:, None], 0.0), 0
        )
        a = _sinkhorn(cmv, norm, Scale, Bias, EPS, REPEAT)
        tl.store(
            Post + t * 4 + i4,
            tl.sigmoid(post * tl.load(Scale + 1) + tl.load(Bias + 4 + i4)) * MULT,
        )
        tl.store(Comb + t * 16 + j16, tl.reshape(a, (16,)))
    else:
        # Aggregate all four streams while the other program runs Sinkhorn.
        i = tl.arange(0, 4096)
        v = tl.full((4096,), 0, tl.float32)
        for j in tl.static_range(4):
            pre = tl.sum(tl.load(D + row + j, mask, 0.0), 0) * norm
            gate = tl.sigmoid(pre * tl.load(Scale) + tl.load(Bias + j)) + PRE_EPS
            v += gate * tl.load(X + (t * 4 + j) * 3584 + i, i < 3584, 0.0).to(
                tl.float32
            )
        # Preserve the rounding boundary before RMSNorm.
        z = v.to(tl.bfloat16).to(tl.float32)
        w = tl.load(G + i, i < 3584, 0.0).to(tl.float32)
        tl.store(
            Out + t * 3584 + i,
            z * tl.rsqrt(tl.sum(z * z, 0) / 3584 + NORM) * w,
            i < 3584,
        )


@triton.autotune(
    configs=[
        triton.Config({"BH": bh}, num_warps=w, num_stages=s)
        for bh, w, s in (
            (32, 1, 1),
            (32, 4, 1),
            (128, 1, 1),
            (128, 4, 1),
            (128, 4, 2),
            (512, 1, 1),
            (512, 4, 1),
            (512, 4, 2),
            (1024, 1, 2),
            (2048, 1, 2),
            (4096, 1, 2),
            (1024, 4, 2),
            (2048, 4, 2),
            (4096, 4, 2),
        )
    ],
    key=["M", "H", "PARTS"],
    prune_configs_by={"early_config_prune": _prune_stage2},
)
@triton.jit
def _sinkhorn_aggregate_fuse(
    D,  # (PARTS, M, 32) float32 packed-reader mix partials
    S,  # (PARTS, M) float32 squared-norm partials
    X,  # (M, 4, H) bfloat16 residual
    Scale,  # (3,) float32
    Bias,  # (24,) float32
    Post,  # (M, 4, 1) float32
    Comb,  # (M, 4, 4) float32
    Out,  # (M, H) bfloat16
    M,
    H,
    K,
    PARTS: tl.constexpr,
    P: tl.constexpr,
    BH: tl.constexpr,
    RMS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    EPS: tl.constexpr,
    MULT: tl.constexpr,
    REPEAT: tl.constexpr,
):
    # Issue partial loads first so cold misses overlap the aggregate and Sinkhorn.
    t = tl.program_id(0)
    h0 = tl.program_id(1) * BH
    p = tl.arange(0, P)
    i4 = tl.arange(0, 4)
    pmask = p < PARTS
    row = (p * M + t) * 32
    sq = tl.sum(tl.load(S + p * M + t, pmask, 0.0), 0)
    pre_l = tl.load(D + row[:, None] + i4[None, :], pmask[:, None], 0.0)
    post_l = tl.load(D + row[:, None] + 4 + i4[None, :], pmask[:, None], 0.0)
    norm = tl.rsqrt(sq / K + RMS)
    pre = tl.sum(pre_l, 0) * norm
    post = tl.sum(post_l, 0) * norm
    pre_b = tl.sigmoid(pre * tl.load(Scale) + tl.load(Bias + i4)) + PRE_EPS
    post_b = tl.sigmoid(post * tl.load(Scale + 1) + tl.load(Bias + 4 + i4)) * MULT
    # Load comb partials as one (P, 16) tile to overlap misses with Sinkhorn.
    j16 = tl.arange(0, 16)
    cmv = tl.sum(tl.load(D + row[:, None] + 8 + j16[None, :], pmask[:, None], 0.0), 0)
    # Aggregate in 256-wide chunks to keep register pressure bounded.
    for hs in range(0, BH, 256):
        hc = h0 + hs + tl.arange(0, 256)
        cmask = (hc < H) & (hc < h0 + BH)
        xv = tl.load(
            X + (t * 4 + i4[:, None]) * H + hc[None, :],
            mask=cmask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.sum(pre_b[:, None] * xv, axis=0)
        tl.store(Out + t * H + hc, acc.to(tl.bfloat16), mask=cmask)
    a = _sinkhorn(cmv, norm, Scale, Bias, EPS, REPEAT)
    # Only hidden tile 0 stores the token-local post/comb outputs.
    if tl.program_id(1) == 0:
        tl.store(Post + t * 4 + i4, post_b)
        tl.store(Comb + t * 16 + j16, tl.reshape(a, (16,)))


# Reuse stage-1 partial buffers per (device, stream, m, parts) across calls.
_STAGE1_CACHE: dict = {}


def _stage1_buffers(device, m, parts):
    # Include the stream so concurrent calls never share partial buffers.
    stream = torch.musa.current_stream(device.index).musa_stream
    key = (device.type, device.index, stream, m, parts)
    buf = _STAGE1_CACHE.get(key)
    if buf is None:
        if len(_STAGE1_CACHE) > 32:  # bounded: gate shapes only, safety net
            _STAGE1_CACHE.clear()
        opts = dict(device=device, dtype=torch.float32)
        buf = (
            torch.empty((parts, m, 32), **opts),
            torch.empty((parts, m), **opts),
        )
        _STAGE1_CACHE[key] = buf
    return buf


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
    # Split-K packed reader followed by fused Sinkhorn and residual aggregate.
    m, _, h = residual.shape
    k = 4 * h
    block = _stage1_block(m, k)
    parts = k // block
    opts = dict(device=residual.device, dtype=torch.float32)
    d_p, s_p = _stage1_buffers(residual.device, m, parts)
    post = torch.empty((m, 4, 1), **opts)
    comb = torch.empty((m, 4, 4), **opts)
    out = torch.empty((m, h), dtype=residual.dtype, device=residual.device)
    p_next = triton.next_power_of_2(parts)
    # Skip the device guard when already on the target device.
    launch_guard = (
        torch_device_fn.device(residual.device)
        if torch.musa.current_device() != residual.device.index
        else nullcontext()
    )
    with launch_guard:
        bt = _mhc_pre_fn_packed_cached(fn)
        x_flat = residual.view(m, k)
        reader_kwargs = dict(
            K_SPLIT_LEN=block,
            BLOCK_N=32,
            # Mirror the shared dispatch's unmasked branch for multiples of 128.
            MASK_M=(m % 128) != 0,
            **_LLC_OPT,
        )
        if m <= 64:
            # Pin the measured small-batch winner instead of autotuning.
            mhc_pre_packed_reader_kernel.fn[(triton.cdiv(m, 64), 1, parts)](
                x_flat,
                bt,
                d_p,
                s_p,
                m,
                k,
                BLOCK_M=64,
                BLOCK_K=128,
                num_warps=8,
                num_stages=2,
                **reader_kwargs,
            )
        else:
            mhc_pre_packed_reader_kernel[
                lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), 1, parts)
            ](x_flat, bt, d_p, s_p, m, k, **reader_kwargs)
        if norm_weight is not None:
            _mix_norm[(m, 2)](
                d_p,
                s_p,
                residual,
                hc_scale,
                hc_base,
                post,
                comb,
                out,
                norm_weight,
                m,
                parts,
                p_next,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_eps,
                num_warps=8,
                num_stages=1,
            )
            return post, comb, out
        _sinkhorn_aggregate_fuse[lambda meta: (m, triton.cdiv(h, meta["BH"]))](
            d_p,
            s_p,
            residual,
            hc_scale,
            hc_base,
            post,
            comb,
            out,
            m,
            h,
            k,
            parts,
            p_next,
            RMS=rms_eps,
            PRE_EPS=hc_pre_eps,
            EPS=hc_sinkhorn_eps,
            MULT=hc_post_mult_value,
            REPEAT=sinkhorn_repeat,
        )
    return post, comb, out
