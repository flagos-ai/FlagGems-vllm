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

"""MegaMHC Shifted kernels for DeepSeek-V4.1-Flash on Hygon BW1101."""

import triton
import triton.language as tl

# libtriton_jit imports this file by path, outside its package context.
from flaggems_vllm.runtime.backend._hygon.mega.megamhc_shifted._mhc_shared import (
    _coeff_epilogue,
    _store_comb,
    _store_pre_post,
    tle,
)
from flaggems_vllm.utils import libentry


@triton.jit
def _mega_mhc_shifted_post_stream(
    x, b0, b1, b2, b3, post, comb, j: tl.constexpr, MEGA: tl.constexpr
):
    # Both native paths use this FMA order. comb[i, j] maps input i to
    # output j. The first residual product rounds before the first FMA.
    value = tl.fma(post[j], x, comb[j] * b0)
    value = tl.fma(comb[4 + j], b1, value)
    value = tl.fma(comb[8 + j], b2, value)
    value = tl.fma(comb[12 + j], b3, value)
    if MEGA:
        return value.to(tl.bfloat16, fp_downcast_rounding="rtne")
    # AITER mhc_post_kernel_v3 truncates the FP32 result.
    bits = value.to(tl.uint32, bitcast=True) >> 16
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@libentry()
@triton.jit(do_not_specialize=["Post", "Comb", "Pre", "partial_width"])
def _mega_mhc_shifted_post_norm_kernel(
    X,
    Residual,
    Post,
    Comb,
    Pre,
    Weight,
    Updated,
    Layer,
    Scratch,
    Fn,
    partial_width,
    WIDE_OFFSETS: tl.constexpr,
    H: tl.constexpr,
    FUSE_PROJECTION: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    MEGA: tl.constexpr,
    TILES: tl.constexpr,
):
    """Update four streams and collapse them with the previous pre_mix."""
    tl.static_assert(H % (BLOCK * TILES) == 0)
    row = tl.program_id(0)
    if WIDE_OFFSETS:
        row = row.to(tl.int64)
    tile = tl.program_id(1)
    WIDTH: tl.constexpr = H // TILES
    start = tile * WIDTH
    # With fused projection, three programs independently form the
    # same rounded BF16 tile. Each owns eight projection columns.
    # Only group zero writes the residual, layer and row statistics.
    group = tl.program_id(2)
    if FUSE_PROJECTION:
        tl.static_assert(WIDTH == BLOCK)
        columns = group * 8 + tl.arange(0, 8)
        partial = tl.zeros((8, BLOCK), tl.float32)
    # partial_width is an address stride. Passing it at runtime keeps
    # the same Post binary when just the GEMM split count changes.
    nrows = tl.num_programs(0)
    if WIDE_OFFSETS:
        nrows = nrows.to(tl.int64)
    stats = Scratch + nrows * partial_width
    post = ()
    comb = ()
    pre = ()
    for j in tl.static_range(4):
        post += (tl.load(Post + row * 4 + j),)
        pre += (tl.load(Pre + row * 4 + j),)
    for j in tl.static_range(16):
        comb += (tl.load(Comb + row * 16 + j),)

    # Stage the BF16 slices before issuing the dependent FP32 FMA chains.
    slices = ()
    weights = ()
    for i in tl.static_range(WIDTH // BLOCK):
        h = start + i * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + row * H + h)
        offsets = row * 4 * H + h
        b0 = tl.load(Residual + offsets)
        b1 = tl.load(Residual + offsets + H)
        b2 = tl.load(Residual + offsets + 2 * H)
        b3 = tl.load(Residual + offsets + 3 * H)
        slices += ((x, b0, b1, b2, b3),)
        if TILES == 1:
            weights += (tl.load(Weight + h),)

    res_sq = tl.full((BLOCK,), 0.0, tl.float32)
    layer_sq = tl.full((BLOCK,), 0.0, tl.float32)
    values = ()
    for i in tl.static_range(WIDTH // BLOCK):
        h = start + i * BLOCK + tl.arange(0, BLOCK)
        offsets = row * 4 * H + h
        x = slices[i][0].to(tl.float32)
        b0 = slices[i][1].to(tl.float32)
        b1 = slices[i][2].to(tl.float32)
        b2 = slices[i][3].to(tl.float32)
        b3 = slices[i][4].to(tl.float32)
        layer = tl.full((BLOCK,), 0.0, tl.float32)
        for j in tl.static_range(4):
            v = _mega_mhc_shifted_post_stream(x, b0, b1, b2, b3, post, comb, j, MEGA)
            vf = v.to(tl.float32)
            if not FUSE_PROJECTION or group == 0:
                tl.store(Updated + offsets + j * H, v)
                layer += vf * pre[j]
                res_sq = tl.fma(vf, vf, res_sq)
            if FUSE_PROJECTION:
                # Reuse the exact BF16 Post result, with FP32 weights and
                # accumulation. Each split spans the same H tile in all
                # four streams, so the final reduction covers all 20480 K.
                weight_offsets = columns[:, None] * (4 * H) + j * H + h[None, :]
                w = tl.load(Fn + weight_offsets)
                partial = tl.fma(w, vf[None, :], partial)
        if FUSE_PROJECTION:
            partial_ptrs = Scratch + (tile * tl.num_programs(0) + row) * 24 + columns
            tl.store(partial_ptrs, tl.sum(partial, 1))
            if group != 0:
                return
        # hc_combine rounds to BF16 before the layer RMSNorm.
        out = layer.to(tl.bfloat16)
        collapsed = out.to(tl.float32)
        layer_sq = tl.fma(collapsed, collapsed, layer_sq)
        if TILES == 1:
            values += (collapsed,)
        else:
            tl.store(Layer + row * H + h, out)
    if TILES == 1:
        tl.store(stats + row, tl.sum(res_sq, 0))
        inv = tl.rsqrt(tl.sum(layer_sq, 0) / H + EPS)
        for i in tl.static_range(WIDTH // BLOCK):
            h = i * BLOCK + tl.arange(0, BLOCK)
            weight = weights[i].to(tl.float32)
            tl.store(Layer + row * H + h, values[i] * inv * weight)
    else:
        # With few rows we split H across CTAs. The final kernel can then
        # normalize Layer in place concurrently with the mix calculation.
        tl.store(stats + (2 * row) * TILES + tile, tl.sum(res_sq, 0))
        tl.store(stats + (2 * row + 1) * TILES + tile, tl.sum(layer_sq, 0))


@triton.jit
def _project_tiles(
    Updated,
    Fn,
    Partials,
    Sq,
    n,
    WIDE_OFFSETS: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute independent FP32 projection tiles directly from the BF16 post."""
    tl.static_assert(K % (SPLITS * BLOCK_K) == 0)
    tile = tl.program_id(0)
    split = tl.program_id(1)
    if K // SPLITS >= 8 * BLOCK_K:
        # Process a group of row tiles together for better L2 locality.
        pid = tile + split * tl.num_programs(0)
        tile, split = tl.swizzle2d(
            pid // SPLITS, pid % SPLITS, tl.num_programs(0), SPLITS, 8
        )
    if WIDE_OFFSETS:
        tile = tile.to(tl.int64)
        n = n.to(tl.int64)
    rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, 32)
    acc = tl.full((BLOCK_M, 32), 0.0, tl.float32)
    if Sq is not None:
        sums = tl.zeros((BLOCK_M,), tl.float32)
    for offset in range(0, K // SPLITS, BLOCK_K):
        k = split * (K // SPLITS) + offset + tl.arange(0, BLOCK_K)
        a = tl.load(
            Updated + rows[:, None] * K + k[None, :], rows[:, None] < n, other=0.0
        )
        w = tl.load(Fn + cols[:, None] * K + k[None, :], cols[:, None] < 24, other=0.0)
        af = a.to(tl.float32)
        if Sq is not None:
            # Deferred Post reuses the GEMM operand for the matching K split.
            sums += tl.sum(af * af, 1)
        acc = tl.dot(af, tl.trans(w), acc, input_precision="ieee")
    if Sq is not None:
        tl.store(Sq + split * n + rows, sums, rows < n)
    tl.store(
        Partials + (split * n + rows[:, None]) * 24 + cols[None, :],
        acc,
        (rows[:, None] < n) & (cols[None, :] < 24),
    )


@libentry()
@triton.jit(do_not_specialize=["n"])
def _mega_mhc_shifted_project_kernel(
    Updated,
    Fn,
    Partials,
    n,
    WIDE_OFFSETS: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Keep the existing launcher ABI. This path produces squares in Post.
    _project_tiles(
        Updated, Fn, Partials, None, n, WIDE_OFFSETS, K, SPLITS, BLOCK_M, BLOCK_K
    )


@triton.jit
def _reduce_output_group(
    Scratch,
    row,
    n,
    SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    START: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """Accumulate just one group of columns, in deterministic split order."""
    tl.static_assert(SPLITS % BLOCK_S == 0)
    s = tl.arange(0, BLOCK_S)
    cols = START + tl.arange(0, WIDTH)
    ptr = Scratch + (s[:, None] * n + row) * 24 + cols[None, :]
    total = tl.zeros((BLOCK_S, WIDTH), tl.float32)
    # Limit compile time for long reductions while preserving addition order.
    for i in tl.range(SPLITS // BLOCK_S, loop_unroll_factor=2):
        total += tl.load(ptr + i * BLOCK_S * n * 24)
    return tl.sum(total, 0)


@libentry()
@triton.jit(do_not_specialize=["n", "Scale", "Base"])
def _mega_mhc_shifted_mix_kernel(
    Scratch,
    Scale,
    Base,
    Pre,
    Post,
    Comb,
    Layer,
    Weight,
    n,
    WIDE_OFFSETS: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
    ITERS: tl.constexpr,
    USE_TLE: tl.constexpr,
    SPLIT_OUTPUTS: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EPS: tl.constexpr,
):
    """Finish the layer RMSNorm (tiled rows only) and compute the next mixes."""
    row = tl.program_id(0)
    if WIDE_OFFSETS:
        row = row.to(tl.int64)
        n = n.to(tl.int64)
    stats = Scratch + n * SPLITS * 24
    if TILES > 1:
        # One or two programs per row are reserved for the mixes.
        block = tl.program_id(1) - (2 if SPLIT_OUTPUTS else 1)
        t = tl.arange(0, BLOCK_T)
        if block >= 0:
            H: tl.constexpr = K // 4
            tl.static_assert(H % BLOCK_H == 0)
            h = block * BLOCK_H + tl.arange(0, BLOCK_H)
            layer = tl.load(Layer + row * H + h).to(tl.float32)
            weight = tl.load(Weight + h).to(tl.float32)
            sq = tl.sum(
                tl.load(stats + (row * 2 + 1) * TILES + t, t < TILES, other=0.0), 0
            )
            inv = tl.rsqrt(sq / H + EPS)
            tl.store(Layer + row * H + h, layer * inv * weight)
            return
        ssq = tl.sum(tl.load(stats + row * 2 * TILES + t, t < TILES, other=0.0), 0)
    else:
        ssq = tl.load(stats + row)

    if SPLIT_OUTPUTS:
        # Assign the first programs to the sixteen Sinkhorn columns,
        # then the eight gates. Neither group needs the other's partials.
        inv = tl.rsqrt(ssq / K + RMS_EPS)
        if tl.program_id(1) == 0:
            matrix = _reduce_output_group(Scratch, row, n, SPLITS, BLOCK_S, 8, 16)
            _store_comb(
                tl.reshape(matrix, (4, 4)),
                inv,
                row,
                Scale,
                Base,
                Comb,
                4,
                SINK_EPS,
                ITERS,
                USE_RECIPROCAL=SINK_EPS > 0.0,
                UNROLL=ITERS - 1 if ITERS == 20 else None,
            )
        else:
            gates = _reduce_output_group(Scratch, row, n, SPLITS, BLOCK_S, 0, 8)
            pre_proj = tle.extract_tile(gates, [0], [4])
            post_proj = tle.extract_tile(gates, [1], [4])
            _store_pre_post(
                pre_proj,
                post_proj,
                inv,
                row,
                Scale,
                Base,
                Pre,
                Post,
                4,
                PRE_EPS,
                POST_MULT,
            )
        return

    s = tl.arange(0, BLOCK_S)
    ptr = Scratch + (s[:, None] * n + row) * 24
    if USE_TLE:
        # Rotate [pre, post, comb] to [comb, padding, pre, post] so all
        # three groups are aligned subtiles of a single split reduction.
        col = (tl.arange(0, 32) + 8) % 32
        tl.static_assert(SPLITS % BLOCK_S == 0)
        acc = tl.full((BLOCK_S, 32), 0.0, tl.float32)
        for group in tl.static_range(SPLITS // BLOCK_S):
            group_ptr = ptr + group * BLOCK_S * n * 24
            acc += tl.load(group_ptr + col[None, :], col[None, :] < 24, other=0.0)
        proj = tl.sum(acc, 0)
        comb = tle.extract_tile(proj, [0], [16])
        pre = tle.extract_tile(proj, [6], [4])
        post = tle.extract_tile(proj, [7], [4])
    else:
        valid = s[:, None] < SPLITS
        k = tl.arange(0, 4)
        pre = tl.sum(tl.load(ptr + k[None, :], valid, other=0.0), 0)
        post = tl.sum(tl.load(ptr + 4 + k[None, :], valid, other=0.0), 0)
        comb = tl.sum(tl.load(ptr + 8 + tl.arange(0, 16)[None, :], valid, other=0.0), 0)
    _coeff_epilogue(
        pre,
        post,
        tl.reshape(comb, (4, 4)),
        ssq,
        row,
        Scale,
        Base,
        Pre,
        Post,
        Comb,
        K,
        RMS_EPS,
        4,
        PRE_EPS,
        SINK_EPS,
        POST_MULT,
        ITERS,
        USE_RECIPROCAL=SINK_EPS > 0.0,
        UNROLL=ITERS - 1 if ITERS == 20 else None,
    )
