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

"""Deferred shifted mHC for Hygon. Both stages use runtime row counts."""

import triton
import triton.language as tl

from flaggems_vllm.utils import libentry

from ._mhc_shared import _store_comb, _store_pre_post, tle
from .kernel import _project_tiles, _reduce_output_group


@libentry()
@triton.jit(do_not_specialize=["Post", "Comb", "Pre"])
def _boundary_partials_kernel(
    X,
    Residual,
    Post,
    Comb,
    Pre,
    Fn,
    Updated,
    Y,
    Mix,
    Sq,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    DIRECT: tl.constexpr,
):
    """Apply the pending Post and collapse the updated streams with the carried Pre."""
    tl.static_assert(H % BLOCK == 0)
    row = tl.program_id(0)
    tile = tl.program_id(1)
    group = tl.program_id(2)
    n = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    h = tile * BLOCK + lane
    offset = row * H + h
    # Issue scalar coefficient loads before reading the four residual streams.
    post = ()
    pre = ()
    comb = ()
    for i in tl.static_range(4):
        post += (tl.load(Post + row * 4 + i),)
        pre += (tl.load(Pre + row * 4 + i),)
    for i in tl.static_range(16):
        comb += (tl.load(Comb + row * 16 + i),)
    x = tl.load(X + offset).to(tl.float32)
    src = Residual + row * (4 * H) + h
    b0 = tl.load(src).to(tl.float32)
    b1 = tl.load(src + H).to(tl.float32)
    b2 = tl.load(src + 2 * H).to(tl.float32)
    b3 = tl.load(src + 3 * H).to(tl.float32)
    y = tl.zeros((BLOCK,), tl.float32)
    if DIRECT:
        # Each group owns eight projection columns. Only group zero writes
        # the common outputs and the sum of squares across all four streams.
        cols = group * 8 + tl.arange(0, 8)
        partial = tl.zeros((8, BLOCK), tl.float32)
        sq = tl.zeros((BLOCK,), tl.float32)

    for j in tl.static_range(4):
        # HIP deferred Post rounds each product before the add. The launch
        # disables implicit contraction. Keep the existing AITER FMA path separate.
        v = x * post[j]
        v += b0 * comb[j]
        v += b1 * comb[4 + j]
        v += b2 * comb[8 + j]
        v += b3 * comb[12 + j]
        updated = v.to(tl.bfloat16, fp_downcast_rounding="rtne")
        vf = updated.to(tl.float32)
        if not DIRECT or group == 0:
            tl.store(Updated + (row * 4 + j) * H + h, updated)
            y += vf * pre[j]
            if DIRECT:
                sq = tl.fma(vf, vf, sq)
        if DIRECT:
            w = tl.load(Fn + cols[:, None] * (4 * H) + j * H + h[None, :])
            partial = tl.fma(w, vf[None, :], partial)
    if DIRECT:
        tl.store(Mix + (tile * n + row) * 24 + cols, tl.sum(partial, 1))
        if group == 0:
            tl.store(Sq + tile * n + row, tl.sum(sq, 0))
    if not DIRECT or group == 0:
        tl.store(Y + offset, y.to(tl.bfloat16))


@libentry()
@triton.jit(do_not_specialize=["n"])
def _boundary_project_kernel(
    Updated,
    Fn,
    Partials,
    Sq,
    n,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    _project_tiles(Updated, Fn, Partials, Sq, n, False, K, SPLITS, BLOCK_M, BLOCK_K)


@triton.jit
def _boundary_norm_row(
    Y,
    Weight,
    Norm,
    Q,
    Scale,
    row,
    H: tl.constexpr,
    CHUNK: tl.constexpr,
    EPS: tl.constexpr,
    QUANT: tl.constexpr,
):
    # Match the native 2048-lane accumulation tree across the 5120 elements.
    idx = tl.arange(0, CHUNK)
    items = ()
    acc = tl.zeros((CHUNK,), tl.float32)
    for t in tl.static_range((H + CHUNK - 1) // CHUNK):
        h = idx + t * CHUNK
        x = tl.load(Y + row * H + h, h < H, 0.0).to(tl.float32)
        w = tl.load(Weight + h, h < H, 0.0).to(tl.float32)
        items += ((x, w),)
        acc += x * x
    inv = 1.0 / tl.sqrt_rn(tl.sum(acc, 0) / H + EPS)
    if QUANT:
        peak = tl.zeros((CHUNK,), tl.float32)
        tiles = ()
    for t in tl.static_range((H + CHUNK - 1) // CHUNK):
        h = idx + t * CHUNK
        x, w = items[t]
        val = (x * inv * w).to(tl.bfloat16)
        tl.store(Norm + row * H + h, val, h < H)
        if QUANT:
            # Both the amax and FP8 conversion must see the rounded BF16.
            tiles += (val,)
            peak = tl.maximum(peak, tl.abs(val.to(tl.float32)))
    if QUANT:
        scale = tl.maximum(tl.max(peak, 0) / 448.0, 1.0 / (448.0 * 512.0))
        tl.store(Scale + row, scale)
        # Share the reciprocal across the row. Correct the initial quotient
        # at FP8 rounding ties and preserve the sign bit of a zero quotient.
        recip = 1.0 / scale
        for t in tl.static_range((H + CHUNK - 1) // CHUNK):
            h = idx + t * CHUNK
            a = tiles[t].to(tl.float32)
            q = a * recip
            rem = tl.fma(-q, scale, a)
            q = tl.where(q == 0.0, q, tl.fma(rem, recip, q))
            q = tl.clamp(q, -448.0, 448.0)
            tl.store(Q + row * H + h, q.to(Q.dtype.element_ty), h < H)


@libentry()
@triton.jit(do_not_specialize=["n", "Scale", "Base"])
def _boundary_norm_mix_kernel(
    Y,
    Weight,
    Mix,
    Sq,
    Scale,
    Base,
    Norm,
    Q,
    QScale,
    Pre,
    Post,
    Comb,
    n,
    H: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    PAD: tl.constexpr,
    CHUNK: tl.constexpr,
    RMS_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    ITERS: tl.constexpr,
    QUANT: tl.constexpr,
    USE_TLE: tl.constexpr,
):
    """One grid hosts independent row norms, Sinkhorn and Pre/Post projections."""
    row = tl.program_id(0)
    group = tl.program_id(1)
    # Put the serial Sinkhorn chain in the first grid slice. The other
    # two slices can overlap with it and have no inter-program dependency.
    if group == 1:
        _boundary_norm_row(Y, Weight, Norm, Q, QScale, row, H, CHUNK, RMS_EPS, QUANT)
        return
    t = tl.arange(0, PAD)
    ssq = tl.sum(tl.load(Sq + t * n + row, t < SPLITS, 0.0), 0)
    inv = tl.rsqrt(ssq / (4 * H) + RMS_EPS)
    if group == 0:
        v = _reduce_output_group(Mix, row, n, SPLITS, BLOCK_S, 8, 16)
        _store_comb(
            tl.reshape(v, (4, 4)),
            inv,
            row,
            Scale,
            Base,
            Comb,
            4,
            HC_EPS,
            ITERS,
            USE_RECIPROCAL=True,
            UNROLL=ITERS - 1,
            FAST_RCP=True,
        )
    else:
        if USE_TLE:
            gates = _reduce_output_group(Mix, row, n, SPLITS, BLOCK_S, 0, 8)
            pre = tle.extract_tile(gates, [0], [4])
            post = tle.extract_tile(gates, [1], [4])
        else:
            pre = _reduce_output_group(Mix, row, n, SPLITS, BLOCK_S, 0, 4)
            post = _reduce_output_group(Mix, row, n, SPLITS, BLOCK_S, 4, 4)
        _store_pre_post(pre, post, inv, row, Scale, Base, Pre, Post, 4, HC_EPS, 2.0)
