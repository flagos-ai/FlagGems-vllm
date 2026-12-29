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

"""DeepSeek-V4-Flash Normal BF16 MegaMHC dispatch for Moore Threads MP31."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Tuple

import torch
import triton
import triton.language as tl

_HIDDEN = 4096
_STREAMS = 4
_HEADS = 24
_NUMERICS = (1e-6, 1e-6, 1e-6, 2.0, 1e-6)


@triton.jit
def _sinkhorn(cm):
    cm = tl.exp(cm - tl.max(cm, 2)[:, :, None])
    cm = cm / tl.sum(cm, 2)[:, :, None] + 1.0e-6
    cm = cm * (1.0 / (tl.sum(cm, 1)[:, None, :] + 1.0e-6))
    for _ in tl.static_range(19):
        cm = cm * (1.0 / (tl.sum(cm, 2)[:, :, None] + 1.0e-6))
        cm = cm * (1.0 / (tl.sum(cm, 1)[:, None, :] + 1.0e-6))
    return cm


@triton.jit
def _routing(
    comb_out,
    scale,
    bias,
    rows,
    base,
    rms,
    tokens,
    M: tl.constexpr,
):
    cols = tl.arange(0, 16)
    logits = tl.sum(tl.load(base[:, :, None] + 8 + cols[None, None, :]), 1)
    logits = (
        logits * rms[:, None] * tl.load(scale + 2) + tl.load(bias + 8 + cols)[None, :]
    )
    comb = _sinkhorn(tl.reshape(logits, (M, 4, 4)))
    tl.store(
        comb_out + rows[:, None] * 16 + cols[None, :],
        tl.reshape(comb, (M, 16)),
        mask=rows[:, None] < tokens,
    )


@triton.jit
def _norm_row(
    res_out,
    post_out,
    y_out,
    scale,
    bias,
    norm,
    part,
    t,
    SPLITS: tl.constexpr,
    EARLY: tl.constexpr = False,
):
    # With many short splits, overlap loading the row with the projection
    # reduction. Longer projections need those registers for the dot product.
    h = tl.arange(0, 4096)
    if EARLY:
        norm_w = tl.load(norm + h)
        residuals = ()
        for j in tl.static_range(4):
            residuals += (tl.load(res_out + t * 16384 + j * 4096 + h),)
    off = part + (t * SPLITS + tl.arange(0, SPLITS)) * 32
    rms = tl.rsqrt(tl.sum(tl.load(off + 24), 0) * (1.0 / 16384) + 1e-6)
    # Reduce the pre and post projections together, then apply their scales.
    cols = tl.arange(0, 8)
    mix = tl.sum(tl.load(off[:, None] + cols[None, :]), 0)
    shifted = tl.sigmoid(mix * rms * tl.load(scale + cols // 4) + tl.load(bias + cols))
    pre, post = tl.split(tl.trans(tl.reshape(shifted, (2, 4))))
    tl.store(post_out + t * 4 + tl.arange(0, 4), post * 2)
    p02, p13 = tl.split(tl.reshape(pre + 1e-6, (1, 2, 2)))
    p0, p2 = tl.split(p02)
    p1, p3 = tl.split(p13)
    coeffs = (p0, p1, p2, p3)
    layer = tl.full((4096,), 0, tl.float32)
    for j in tl.static_range(4):
        if EARLY:
            v = residuals[j]
        else:
            v = tl.load(res_out + t * 16384 + j * 4096 + h)
        layer += v.to(tl.float32) * coeffs[j]
    y = layer.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(y * y, 0) / 4096.0 + 1e-6)
    if not EARLY:
        norm_w = tl.load(norm + h)
    tl.store(y_out + t * 4096 + h, y * inv * norm_w.to(tl.float32))


@triton.jit
def _finish_tile(
    res_out,
    post_out,
    comb_out,
    y_out,
    scale,
    bias,
    norm,
    part,
    token,
    tokens,
    SPLITS: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    # Read all projections in a fixed split order, regardless of CTA arrival order.
    rows = token + tl.arange(0, M)
    idx = tl.arange(0, 4)
    splits = tl.arange(0, SPLITS)
    base = part + (rows[:, None] * SPLITS + splits[None, :]) * 32
    rms = tl.rsqrt(tl.sum(tl.load(base + 24), 1) * (1.0 / 16384) + 1e-6)
    mix = tl.sum(tl.load(base[:, :, None] + tl.arange(0, 8)[None, None, :]), 1)
    pre, post = tl.split(tl.permute(tl.reshape(mix, (M, 2, 4)), (0, 2, 1)))
    pre = (
        tl.sigmoid(pre * rms[:, None] * tl.load(scale) + tl.load(bias + idx)[None, :])
        + 1.0e-6
    )
    post = (
        tl.sigmoid(
            post * rms[:, None] * tl.load(scale + 1) + tl.load(bias + 4 + idx)[None, :]
        )
        * 2.0
    )
    tl.store(
        post_out + rows[:, None] * 4 + idx[None, :], post, mask=rows[:, None] < tokens
    )
    _routing(comb_out, scale, bias, rows, base, rms, tokens, M)
    p02, p13 = tl.split(tl.reshape(pre, (M, 2, 2)))
    p0, p2 = tl.split(p02)
    p1, p3 = tl.split(p13)
    src = tl.minimum(rows, tokens - 1)[:, None] * 16384
    # Reuse y for the rounded BF16 input to RMSNorm.
    ss = tl.full((M, B), 0, tl.float32)
    for j in range(4096 // B):
        h = j * B + tl.arange(0, B)
        offset = src + h[None, :]
        v = tl.load(res_out + offset).to(tl.float32) * p0[:, None]
        v += tl.load(res_out + offset + 4096).to(tl.float32) * p1[:, None]
        v += tl.load(res_out + offset + 8192).to(tl.float32) * p2[:, None]
        v += tl.load(res_out + offset + 12288).to(tl.float32) * p3[:, None]
        v = v.to(tl.bfloat16).to(tl.float32)
        ss += v * v
        tl.store(
            y_out + rows[:, None] * 4096 + h[None, :], v, mask=rows[:, None] < tokens
        )
    inv = tl.rsqrt(tl.sum(ss, 1) * (1.0 / 4096) + 1e-6)
    tl.debug_barrier()
    for j in range(4096 // B):
        h = j * B + tl.arange(0, B)
        ptr = y_out + rows[:, None] * 4096 + h[None, :]
        v = tl.load(ptr, mask=rows[:, None] < tokens, other=0).to(tl.float32)
        tl.store(
            ptr,
            v * inv[:, None] * tl.load(norm + h)[None, :].to(tl.float32),
            mask=rows[:, None] < tokens,
        )


@triton.jit
def _megamhc_kernel(
    x,
    residual,
    post,
    comb,
    fn,
    scale,
    bias,
    norm,
    res_out,
    post_out,
    comb_out,
    y_out,
    part,
    count,
    tokens,
    SPLITS: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    FULL: tl.constexpr,
    WIDE: tl.constexpr,
    EARLY_NORM: tl.constexpr,
    GROUP: tl.constexpr,
):
    tl.static_assert(4 % GROUP == 0)
    tl.static_assert(4096 % (SPLITS * K) == 0)
    pid = tl.program_id(0)
    tile = pid // SPLITS
    split = pid % SPLITS
    if SPLITS <= 8 and GROUP > 1:
        # Adjacent tiles reuse the same weight panel. Interleave complete
        # pairs and leave an unpaired final tile in its original order.
        # The single-stream path needs its registers for weight prefetch.
        pair = pid // (2 * SPLITS)
        if pair < tl.num_programs(0) // (2 * SPLITS):
            tile = pair * 2 + pid % 2
            split = (pid // 2) % SPLITS
    if WIDE:
        # A residual row spans 16384 elements. Widen before offset arithmetic.
        tile = tile.to(tl.int64)
    rows = tile * M + tl.arange(0, M)
    if FULL:
        src = rows
    elif SPLITS == 128:
        # For a single tile, use a fixed valid row for masked lanes.
        src = tl.where(rows < tokens, rows, 0)
    else:
        src = tl.minimum(rows, tokens - 1)
    heads = tl.arange(0, 32)
    # For longer projections the weight-major dot gives a better SQMMA
    # schedule. Restore the row-major layout once before publishing.
    TRANSPOSE: tl.constexpr = SPLITS <= 8 and GROUP == 2
    acc = tl.full((32, M) if TRANSPOSE else (M, 32), 0, tl.float32)
    sq = tl.full((M, K), 0, tl.float32)
    # Each program owns disjoint columns of all four streams. Round
    # before both the projection and the norm. The unused eight columns
    # of the 32-wide SQMMA operand alias valid weights and are discarded.
    # Load the 4 post and 16 combination coefficients once per tile slice.
    post_weights = ()
    mix_weights = ()
    for j in tl.static_range(4):
        post_weights += (tl.load(post + src * 4 + j),)
        for k in tl.static_range(4):
            mix_weights += (tl.load(comb + src * 16 + k * 4 + j),)
    for i in range(4096 // SPLITS // K):
        h = (i * SPLITS + split) * K + tl.arange(0, K)
        if GROUP == 1:
            # Issue the four weight loads ahead of the residual computation.
            weights = ()
            for j in tl.static_range(4):
                weights += (
                    tl.load(fn + (heads % 24)[:, None] * 16384 + j * 4096 + h[None, :]),
                )
        xv = tl.load(x + src[:, None] * 4096 + h[None, :]).to(tl.float32)
        r = residual + src[:, None] * 16384 + h[None, :]
        a = tl.load(r).to(tl.float32)
        b = tl.load(r + 4096).to(tl.float32)
        c = tl.load(r + 8192).to(tl.float32)
        d = tl.load(r + 12288).to(tl.float32)
        if GROUP > 1:
            z = tl.arange(0, GROUP * K)
            panel = (z // K) * 4096 + (i * SPLITS + split) * K + z % K
        for group in tl.static_range(4 // GROUP):
            pieces = ()
            for dest in tl.static_range(group * GROUP, (group + 1) * GROUP):
                v = xv * post_weights[dest][:, None]
                for k in tl.static_range(4):
                    v += (a, b, c, d)[k] * mix_weights[dest * 4 + k][:, None]
                q = v.to(tl.bfloat16)
                out = res_out + rows[:, None] * 16384 + dest * 4096 + h[None, :]
                if FULL:
                    tl.store(out, q)
                else:
                    tl.store(out, q, mask=rows[:, None] < tokens)
                qf = q.to(tl.float32)
                sq += qf * qf
                pieces += (q,)
            if GROUP == 1:
                w = weights[group]
            else:
                # Pack the rounded residuals in the same stream-major order
                # as the projection weights. Keep both TF32 operands in FP32.
                if GROUP == 2:
                    joined = tl.join(pieces[0], pieces[1])
                else:
                    joined = tl.reshape(
                        tl.join(
                            tl.join(pieces[0], pieces[2]), tl.join(pieces[1], pieces[3])
                        ),
                        (M, K, 4),
                    )
                qf = tl.reshape(tl.permute(joined, (0, 2, 1)), (M, GROUP * K)).to(
                    tl.float32
                )
                w = tl.load(
                    fn
                    + (heads % 24)[:, None] * 16384
                    + group * (GROUP * 4096)
                    + panel[None, :]
                )
            if TRANSPOSE:
                acc = tl.dot(w, tl.trans(qf), acc, input_precision="tf32")
            else:
                acc = tl.dot(qf, tl.trans(w), acc, input_precision="tf32")
    if TRANSPOSE:
        acc = tl.trans(acc)
    ptr = part + (rows * SPLITS + split) * 32
    tl.store(ptr[:, None] + heads[None, :], acc, mask=heads[None, :] < 24)
    tl.store(ptr + 24, tl.sum(sq, 1))
    tl.debug_barrier()
    # The low bits count arrivals for this tile. The next bit selects a
    # queue, so the first arrival can clear the previous queue without
    # waiting for this launch to finish. Contexts are stream-local.
    tl.static_assert((SPLITS & (SPLITS - 1)) == 0)
    # Space out tile counters and keep the two queues eight words apart.
    state = count + tile * 32
    ticket = tl.atomic_add(state, 1, sem="acq_rel", scope="gpu")
    rank = ticket & (SPLITS - 1)
    phase = (ticket & SPLITS) // SPLITS
    queue = state + 1 + phase * 8
    if rank == 0:
        tl.store(state + 1 + (1 - phase) * 8, 0)

    # Bound polling so unscheduled peers can make progress. The final
    # arrival can always finish all outstanding jobs on its own.
    ready = rank == SPLITS - 1
    n = 0
    while (ready == 0) & (n < 16):
        ready = (
            tl.atomic_add(state, 0, sem="acquire", scope="gpu") & (SPLITS - 1)
        ) == 0
        n += 1
    if ready:
        tl.debug_barrier()
        size = M if FULL else tl.minimum(M, tokens - tile * M)
        job = tl.atomic_add(queue, 1, sem="relaxed", scope="gpu")
        if SPLITS >= 16:
            # The padded scratch tile also covers a partial routing group.
            # Only valid rows need independent RMSNorm jobs.
            routing_jobs = tl.cdiv(size, ROWS)
            while job < size + routing_jobs:
                # Interleave the two independent tails, so both can start
                # as soon as the first workers observe a complete tile.
                if (job < 2 * routing_jobs) & (job % 2 == 0):
                    tokens_idx = tile * M + (job // 2) * ROWS + tl.arange(0, ROWS)
                    offsets = (
                        tokens_idx[:, None] * SPLITS + tl.arange(0, SPLITS)[None, :]
                    )
                    base = part + offsets * 32
                    rms = tl.rsqrt(tl.sum(tl.load(base + 24), 1) * (1.0 / 16384) + 1e-6)
                    _routing(comb_out, scale, bias, tokens_idx, base, rms, tokens, ROWS)
                else:
                    t = tile * M + tl.where(
                        job < 2 * routing_jobs, job // 2, job - routing_jobs
                    )
                    _norm_row(
                        res_out,
                        post_out,
                        y_out,
                        scale,
                        bias,
                        norm,
                        part,
                        t,
                        SPLITS,
                        EARLY_NORM,
                    )
                job = tl.atomic_add(queue, 1, sem="relaxed", scope="gpu")
        else:
            while job * ROWS < size:
                _finish_tile(
                    res_out,
                    post_out,
                    comb_out,
                    y_out,
                    scale,
                    bias,
                    norm,
                    part,
                    tile * M + job * ROWS,
                    tokens,
                    SPLITS,
                    ROWS,
                    2048 // ROWS,
                )
                job = tl.atomic_add(queue, 1, sem="relaxed", scope="gpu")


@triton.jit
def _small_kernel(
    X,
    R,
    Post,
    Comb,
    Fn,
    Scale,
    Base,
    Norm,
    Q,
    OutPost,
    OutComb,
    Y,
    Partial,
    Counter,
    SPLITS: tl.constexpr,
    HEADS: tl.constexpr,
):
    # Group zero publishes the residual. Every other head group reconstructs
    # the same BF16 slice locally instead of waiting on that store.
    s = tl.program_id(0)
    t = tl.program_id(1)
    # Put the longer Sinkhorn branch first in the launch order.
    g = (tl.program_id(2) + 8 // HEADS) % (24 // HEADS)
    K: tl.constexpr = 4096 // SPLITS
    h = s * K + tl.arange(0, K)
    n = g * HEADS + tl.arange(0, HEADS)
    x = tl.load(X + t * 4096 + h).to(tl.float32)
    r0 = tl.load(R + t * 16384 + h).to(tl.float32)
    r1 = tl.load(R + t * 16384 + 4096 + h).to(tl.float32)
    r2 = tl.load(R + t * 16384 + 8192 + h).to(tl.float32)
    r3 = tl.load(R + t * 16384 + 12288 + h).to(tl.float32)
    acc = tl.zeros((HEADS, K), tl.float32)
    ssq = tl.zeros((K,), tl.float32)
    # Keep the loop rolled. Unrolling all four weight loads spills registers
    # when a single CTA projects eight heads.
    for j in range(4):
        q = x * tl.load(Post + t * 4 + j)
        q += r0 * tl.load(Comb + t * 16 + j)
        q += r1 * tl.load(Comb + t * 16 + 4 + j)
        q += r2 * tl.load(Comb + t * 16 + 8 + j)
        q += r3 * tl.load(Comb + t * 16 + 12 + j)
        qr = q.to(tl.bfloat16)
        if g == 0:
            tl.store(Q + t * 16384 + j * 4096 + h, qr)
        v = qr.to(tl.float32)
        ssq += v * v
        w = tl.load(Fn + n[:, None] * 16384 + j * 4096 + h[None, :])
        acc += w * v[None, :]
    scratch = Partial + t * SPLITS * 32
    tl.store(scratch + s * 32 + n, tl.sum(acc, 1))
    # The first eight heads only feed post and RMSNorm. The last sixteen
    # only feed Sinkhorn. Give the two sets independent arrivals and norms
    # so their tails run concurrently without waiting for the other set.
    routing = g >= 8 // HEADS
    group = routing.to(tl.int32)
    if g == group * (8 // HEADS):
        tl.store(scratch + s * 32 + 24 + group, tl.sum(ssq, 0))
    tl.debug_barrier()
    counter = Counter + t * 2 + group
    ticket = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
    arrivals = tl.where(routing, 16 * SPLITS // HEADS, 8 * SPLITS // HEADS)
    if ticket == arrivals - 1:
        tl.debug_barrier()
        # The context is stream-local, so the next use follows kernel completion.
        tl.store(counter, 0)
        if routing:
            off = tl.arange(0, SPLITS) * 32
            rms = tl.rsqrt(tl.sum(tl.load(scratch + off + 25), 0) / 16384.0 + 1e-6)
            i = tl.arange(0, 4)
            pos = i[:, None] * 4 + i[None, :]
            cm = tl.zeros((4, 4), tl.float32)
            for k in tl.static_range(SPLITS):
                cm += tl.load(scratch + k * 32 + 8 + pos)
            cm = cm * rms * tl.load(Scale + 2) + tl.load(Base + 8 + pos)
            cm = tl.reshape(_sinkhorn(tl.reshape(cm, (1, 4, 4))), (4, 4))
            tl.store(OutComb + t * 16 + pos, cm)
        else:
            _norm_row(Q, OutPost, Y, Scale, Base, Norm, Partial, t, SPLITS)


TensorTuple = Tuple[torch.Tensor, ...]
MegaMHCOutputs = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(eq=False)
class MegaMHCContext:
    """A launch prepared for one token bucket, MUSA stream and model binding."""

    tokens: int
    device: torch.device
    _stream: int
    _static: TensorTuple
    _static_pointers: tuple[int, ...]
    _launch: Callable
    _scratch: TensorTuple
    _failed: bool = field(init=False, default=False)


def _validate_tensor(
    name: str,
    tensor: torch.Tensor,
    device: torch.device,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"MegaMHC {name} must be a torch.Tensor")
    if (
        tensor.device != device
        or tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.layout != torch.strided
        or tensor.requires_grad
        or not tensor.is_contiguous()
        or tensor.is_neg()
        or tensor.data_ptr() % 16
    ):
        raise NotImplementedError(
            f"MegaMHC {name} requires contiguous, 16-byte aligned {dtype} "
            f"with shape {shape} on {device} and without gradients"
        )


def _validate_inputs(inputs: TensorTuple, tokens: int, device: torch.device) -> None:
    bf16, fp32 = torch.bfloat16, torch.float32
    specs = (
        ("x", (tokens, _HIDDEN), bf16),
        ("residual", (tokens, _STREAMS, _HIDDEN), bf16),
        ("post_layer_mix", (tokens, _STREAMS, 1), fp32),
        ("comb_res_mix", (tokens, _STREAMS, _STREAMS), fp32),
        ("fn", (_HEADS, _STREAMS * _HIDDEN), fp32),
        ("hc_scale", (3,), fp32),
        ("hc_base", (_HEADS,), fp32),
        ("norm_weight", (_HIDDEN,), bf16),
    )
    for tensor, (name, shape, dtype) in zip(inputs, specs):
        _validate_tensor(name, tensor, device, shape, dtype)


def _projection_schedule(tiles: int, sms: int) -> Tuple[int, int]:
    """Return (K splits, streams per dot) for long MP31 projections."""
    # On S5000 the grouped projection fits six CTAs per SM. Halve the
    # split count when four splits would start a second wave.
    if tiles * 4 <= sms * 6:
        return 4, 2
    blocks = tiles * 2
    # Prefetching the weights and projecting one stream at a time fits seven
    # resident CTAs. Use that schedule only if it removes an entire wave.
    if triton.cdiv(blocks, sms * 7) < triton.cdiv(blocks, sms * 6):
        return 2, 1
    # At the same wave count the transposed two-stream dot wins once
    # the grouped schedule can fill two complete waves.
    if blocks >= sms * 12:
        return 2, 2
    return 2, 4


def create_mega_mhc_context(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
) -> MegaMHCContext:
    """Prepare one exact token bucket on its executing stream outside capture.

    The last four tensors are retained as the model binding. Prepare a separate
    context for each bucket, model binding or in-flight MUSA stream and keep it
    alive through graph replays. Any positive token count supports both eager
    execution and graph capture with the same prepared context.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError("MegaMHC x must be a torch.Tensor")
    device = x.device
    if device.type != "musa" or not hasattr(torch, "musa"):
        raise NotImplementedError("MP31 MegaMHC requires MUSA tensors")
    if x.ndim != 2 or x.shape[0] <= 0:
        raise NotImplementedError("Unsupported MP31 MegaMHC input shape")
    tokens = x.shape[0]
    inputs = (
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight,
    )
    _validate_inputs(inputs, tokens, device)
    with torch.musa.device(device):
        if torch.musa.get_device_capability(device) != (3, 1):
            raise NotImplementedError("MThreads MegaMHC requires the MP31 architecture")
        is_capturing = getattr(torch.musa, "is_current_stream_capturing", None)
        if is_capturing is not None and is_capturing():
            raise RuntimeError("Prepare the MegaMHC context before MUSA Graph capture")
        stream = torch.musa.current_stream(device).musa_stream
        # MP31 schedules measured offline. Split count determines scratch shape and
        # synchronization, so freeze it before capture and skip runtime tuning.
        # HEADS must be a power of two dividing both 8 and 16.
        if tokens <= 2:
            splits, heads = 2, 1
        else:
            splits, heads = 1, 2 if tokens <= 4 else 4
        use_vector = tokens <= 8
        if 8 < tokens <= 32:
            # One 32-warp CTA fits per SM. Double the heads per CTA when
            # six blocks per token no longer fit in one wave.
            sms = torch.musa.get_device_properties(device).multi_processor_count
            heads = 4 if tokens * (_HEADS // 4) <= sms else 8
            use_vector = tokens * (_HEADS // heads) <= sms
        if use_vector:
            warps = 32
            scratch = (
                torch.empty((tokens, splits, 32), dtype=torch.float32, device=device),
                torch.zeros((tokens, 2), dtype=torch.int32, device=device),
            )
            grid = (splits, tokens, _HEADS // heads)
            kernel = _small_kernel
            args = (splits, heads)
        else:
            tiles = triton.cdiv(tokens, 32)
            # Keep enough projection CTAs resident to share a tile's tail.
            # Beyond 128 tokens, grouping two routing rows reduces pressure.
            group = 2
            if tokens <= 32:
                splits, rows = 128, 1
            elif tokens <= 128:
                splits, rows = 64, 1
            elif tokens <= 160:
                splits, rows = 64, 2
            elif tokens <= 352:
                splits, rows = 32, 2
            elif tokens <= 512:
                splits, rows = 16, 2
            elif tokens <= 1028:
                splits, rows = 8, 4
            else:
                sms = torch.musa.get_device_properties(device).multi_processor_count
                splits, group = _projection_schedule(tiles, sms)
                rows = 4
            scratch = (
                torch.empty(
                    (tiles, 32, splits, 32), dtype=torch.float32, device=device
                ),
                torch.zeros((tiles, 32), dtype=torch.int32, device=device),
            )
            grid = (tiles * splits,)
            kernel = _megamhc_kernel
            wide = residual.numel() > 2**31
            # A single masked variant for four streams avoids a slower
            # full-tile specialization at the same register footprint.
            full = tokens % 32 == 0 and group != 4
            args = (tokens, splits, 32, 32, rows, full, wide, tokens <= 64, group)
            warps = 4
        # The vector kernel and long grouped projections benefit from LLC
        # scheduling. Keep it off only for the short tiled projections.
        options = dict(num_warps=warps, num_stages=1)
        if not use_vector and tokens <= 512:
            options["enable_llc_opt"] = False
        elif "TRITON_MUSA_ENABLE_LLC_OPT" not in os.environ:
            options["enable_llc_opt"] = True
        # Specialize with the validated output dtypes/alignment without launching.
        templates = (residual, post_layer_mix, comb_res_mix, x)
        kernel.warmup(
            *inputs,
            *templates,
            *scratch,
            *args,
            grid=grid,
            **options,
        )

    def launch(values, outputs):
        kernel[grid](*values, *outputs, *scratch, *args, **options)

    return MegaMHCContext(
        tokens,
        device,
        stream,
        inputs[4:],
        tuple(t.data_ptr() for t in inputs[4:]),
        launch,
        scratch,
    )


def _span(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.data_ptr()
    return start, start + tensor.numel() * tensor.element_size()


def _check_outputs(
    out: MegaMHCOutputs, inputs: TensorTuple, context: MegaMHCContext
) -> None:
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("MegaMHC out must be a four-tensor tuple")
    protected = [_span(tensor) for tensor in (*inputs, *context._scratch)]
    for index, (tensor, template) in enumerate(
        zip(out, (inputs[1], inputs[2], inputs[3], inputs[0]))
    ):
        _validate_tensor(
            f"out[{index}]", tensor, context.device, template.shape, template.dtype
        )
        start, end = _span(tensor)
        if any(
            start < protected_end and end > protected_start
            for protected_start, protected_end in protected
        ):
            raise ValueError(
                "MegaMHC out must not overlap inputs, workspace or other outputs"
            )
        protected.append((start, end))


def mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    n_splits: int = 1,
    tile_n: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    *,
    context: MegaMHCContext,
    out: MegaMHCOutputs | None = None,
) -> MegaMHCOutputs:
    """Enqueue one fused kernel and return residual, post mix, comb mix and BF16 y.

    Combination weights use vLLM's stored-transposed [source, destination]
    convention. The token bucket, model tensors and MUSA stream must match the
    prepared context.
    """
    numerics = (rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, norm_eps)
    launch_settings = (sinkhorn_repeat, n_splits, tile_n)
    if (
        not all(type(value) in (float, int) for value in numerics)
        or numerics != _NUMERICS
        or not all(type(value) is int for value in launch_settings)
        or launch_settings != (20, 1, 1)
        or norm_weight is None
    ):
        raise NotImplementedError("Unsupported MP31 MegaMHC numerical profile")
    if not isinstance(context, MegaMHCContext):
        raise TypeError("MegaMHC requires a MThreads context")
    if context._failed:
        raise RuntimeError("Prepare a new MegaMHC context after a failed launch")
    inputs = (
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight,
    )
    _validate_inputs(inputs, context.tokens, context.device)
    if any(
        tensor is not bound or tensor.data_ptr() != ptr
        for tensor, bound, ptr in zip(
            inputs[4:], context._static, context._static_pointers
        )
    ):
        raise ValueError("MegaMHC static tensors must match the context binding")
    stream = torch.musa.current_stream()
    if stream.device != context.device or stream.musa_stream != context._stream:
        raise ValueError("MegaMHC context belongs to a different MUSA device or stream")
    if out is None:
        out = tuple(torch.empty_like(inputs[index]) for index in (1, 2, 3, 0))
    else:
        _check_outputs(out, inputs, context)
    try:
        context._launch(inputs, out)
    except BaseException:
        context._failed = True
        raise
    return out


__all__ = ["create_mega_mhc_context", "mega_mhc"]
