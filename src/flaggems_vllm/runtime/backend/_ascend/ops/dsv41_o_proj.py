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

"""DeepSeek V4.1 grouped output projection for Ascend 910B."""

import weakref
from contextlib import nullcontext

import torch
import torch_npu
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

from flaggems_vllm.ops.dsv41_o_proj import _prepare_o_proj_inputs
from flaggems_vllm.runtime.backend._ascend.ops.deep_gemm_fp8_o_proj import (
    _e4m3_byte_to_f32,
)
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

if has_triton_tle_attrs(("dsa.extract_slice", "dsa.insert_slice")):
    import triton.experimental.tle.language as tle
else:
    tle = None


_PACKED_WEIGHTS = WeakTensorKeyDictionary()


@triton.jit
def _round_e4m3(value):
    """Round to the E4M3 grid via FP32's round-to-nearest-even addition."""
    bits = value.to(tl.int32, bitcast=True)
    exponent = tl.maximum(bits & 0x7F800000, 0x3C800000)
    # One FP32 ULP at this offset is one E4M3 ULP at 'value'. The
    # 1.5 mantissa keeps both neighbours in the same FP32 binade.
    bias_bits = (exponent + 0x0A400000) | (bits & -2147483648)
    bias = bias_bits.to(tl.float32, bitcast=True)
    return (value + bias) - bias


@triton.jit
def _rotate_quant(
    value,
    cos,
    sin,
    ROWS: tl.constexpr,
    FP8: tl.constexpr,
    WIDTH: tl.constexpr = 512,
    ROTATE: tl.constexpr = True,
):
    if ROTATE:
        tail = tle.dsa.extract_slice(
            value, offsets=(0, WIDTH - 64), sizes=(ROWS, 64), strides=(1, 1)
        )
        even, odd = tl.split(tl.reshape(tail, (ROWS, 32, 2)))
        re = even * cos + odd * sin
        ro = odd * cos - even * sin
        tail = tl.reshape(tl.join(re, ro), (ROWS, 64))
        value = tle.dsa.insert_slice(
            value, tail, offsets=(0, WIDTH - 64), sizes=(ROWS, 64), strides=(1, 1)
        )
    if FP8:
        blocks = tl.reshape(value, (ROWS * (WIDTH // 128), 128))
        amax = tl.maximum(tl.max(tl.abs(blocks), 1), 1e-10)
        # Correctly rounded FP32 division preserves E4M3 midpoint ties.
        scale = tl.div_rn(amax, 448.0)
        quotient = tl.div_rn(blocks, scale[:, None])
        q = _round_e4m3(quotient)
        value = tl.reshape(q * scale[:, None], (ROWS, WIDTH))
    return value


@libentry()
@triton.jit
def _prepare_gemv_weight(weight, scales, packed, N: tl.constexpr, BN: tl.constexpr):
    # Store each tile in [head, output channel, feature] order for vector DMA.
    tile = tl.program_id(0)
    group_block = tl.program_id(1)
    group = group_block // 32
    k_block = group_block % 32
    head = k_block // 4
    rows = group * N + tile * BN + tl.arange(0, BN)
    cols = tl.arange(0, 128)
    k = k_block * 128 + cols
    raw = tl.load(weight + rows[:, None] * 4096 + k[None, :])
    scale = tl.load(scales + (group * (N // 128) + tile * BN // 128) * 32 + k_block)
    value = _e4m3_byte_to_f32(raw)
    value = tl.where((raw.to(tl.int32) & 127) == 127, float("nan"), value)
    base = packed + ((group * (N // BN) + tile) * 8 + head) * BN * 512
    tl.store(
        base + tl.arange(0, BN)[:, None] * 512 + ((k_block % 4) * 128 + cols)[None, :],
        (value * scale).to(tl.bfloat16),
    )


@libentry()
@triton.jit
def _single_token_gemv(
    x,
    positions,
    cache,
    weight,
    out,
    head_stride: tl.constexpr,
    cache_stride: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    CORES: tl.constexpr,
):
    # A single token has no M tile to fill on Cube. Each vector program
    # quantizes its eight heads once and streams the packed output channels.
    group = tl.program_id(1)
    heads = tl.arange(0, 8)
    features = tl.arange(0, 512)
    pos = tl.load(positions)
    angles = cache + pos * cache_stride + tl.arange(0, 32)
    cos = tl.load(angles)
    sin = tl.load(angles + 32)
    value = tl.load(
        x + (group * 8 + heads[:, None]) * head_stride + features[None, :]
    ).to(tl.float32)
    value = _rotate_quant(value, cos[None, :], sin[None, :], 8, True)
    value = value.to(tl.bfloat16).to(tl.float32)
    lanes = tl.arange(0, BN)
    for tile in range(tl.program_id(0), N // BN, CORES):
        base = (
            weight
            + (group * N + tile * BN) * 4096
            + lanes[:, None] * 512
            + features[None, :]
        )
        acc = tl.full((BN,), 0.0, tl.float32)
        for head in tl.static_range(8):
            block = tl.load(base + head * BN * 512).to(tl.float32)
            activation = tle.dsa.extract_slice(
                value, offsets=(head, 0), sizes=(1, 512), strides=(1, 1)
            )
            acc += tl.sum(block * activation, 1)
        tl.store(out + group * N + tile * BN + lanes, acc.to(tl.bfloat16))


def _paired_tiling(tokens, groups, o, table):
    # Amortize the two-token DMA over dense, multi-group activation tiles.
    pitch = o.stride(0)
    if (
        groups in (8, 16)
        and 128 <= tokens <= 512
        and tokens * groups >= 2048
        and tokens & (tokens - 1) == 0
        and pitch == groups * 4096
        and table.shape[0] >= 8192
        and o.stride(1) == 512
        and table.stride(0) == 64
    ):
        return tokens, pitch
    return 0, 0


@triton.jit
def _prepare_paired_activations(
    X,
    POS,
    TABLE,
    A,
    T: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SC0: tl.constexpr,
    GROUPS: tl.constexpr,
    CORES: tl.constexpr,
):
    # Two adjacent tokens of the same group share a contiguous destination.
    heads = tl.arange(0, 16)
    columns = tl.arange(0, 512)
    freq = tl.arange(0, 32)
    for pair in range(tl.program_id(0), T * GROUPS // 2, CORES):
        row = pair * 16 + heads
        token = row // 8 % T
        head = row // (T * 8) * 8 + heads % 8
        src = X + token * SX0 + head * SX1
        value = tl.load(src[:, None] + columns[None, :]).to(tl.float32)
        pos = tl.load(POS + token)
        angles = TABLE + pos[:, None] * SC0 + freq[None, :]
        value = _rotate_quant(value, tl.load(angles), tl.load(angles + 32), 16, True)
        tl.store(A + row[:, None] * 512 + columns[None, :], value.to(tl.bfloat16))


@libentry()
@triton.jit
def _prepare_activations(
    X,
    POS,
    TABLE,
    A,
    T,
    SX0,
    SX1,
    SC0,
    HEADS: tl.constexpr,
    HPG: tl.constexpr,
    K: tl.constexpr,
    FP8: tl.constexpr,
    ROWS: tl.constexpr,
    CORES: tl.constexpr,
    WIDE: tl.constexpr = False,
    PAIR_T: tl.constexpr = 0,
    PAIR_SX0: tl.constexpr = 0,
):
    groups: tl.constexpr = HEADS // HPG
    if PAIR_T:
        _prepare_paired_activations(
            X, POS, TABLE, A, PAIR_T, PAIR_SX0, 512, 64, groups, CORES
        )
        return
    heads = tl.arange(0, ROWS)
    columns = tl.arange(0, 512)
    freq = tl.arange(0, 32)
    parts: tl.constexpr = tl.cdiv(HPG, ROWS)
    first = tl.program_id(0)
    if WIDE:
        first = first.to(tl.int64)
        T = tl.full((), 0, tl.int64) + T
    for tile in range(first, T * groups * parts, CORES):
        token = tile // (groups * parts)
        group = tile // parts % groups
        local = tile % parts * ROWS + heads
        in_group = local < HPG
        if HPG % ROWS:
            local = tl.minimum(local, HPG - 1)
        if WIDE:
            token = token.to(tl.int64)
            group = group.to(tl.int64)
            local = local.to(tl.int64)
        src = X + token * SX0 + (group * HPG + local) * SX1
        dst = A + (group * T + token) * K + local * 512
        value = tl.load(src[:, None] + columns[None, :]).to(tl.float32)
        pos = tl.load(POS + token)
        if WIDE:
            pos = pos.to(tl.int64)
        cos = tl.load(TABLE + pos * SC0 + freq)
        sin = tl.load(TABLE + pos * SC0 + 32 + freq)
        value = _rotate_quant(value, cos[None, :], sin[None, :], ROWS, FP8)
        if HPG % ROWS:
            tl.store(
                dst[:, None] + columns[None, :],
                value.to(tl.bfloat16),
                mask=in_group[:, None],
            )
        else:
            tl.store(dst[:, None] + columns[None, :], value.to(tl.bfloat16))


@triton.jit
def _decode_weight_tile(
    g,
    tile,
    W,
    S,
    B,
    SWG,
    SWN,
    SWK,
    SSG,
    SSN,
    SSK,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    n = (tile // (K // BK)) * BN + tl.arange(0, BN)
    k = (tile % (K // BK)) * BK + tl.arange(0, BK)
    raw = tl.load(W + g * SWG + n[:, None] * SWN + k[None, :] * SWK)
    s = tl.load(
        S
        + g * SSG
        + ((tile // (K // BK)) * BN // 128) * SSN
        + ((tile % (K // BK)) * BK // 128) * SSK
    )
    fp = _e4m3_byte_to_f32(raw)
    fp = tl.where((raw.to(tl.int32) & 127) == 127, float("nan"), fp)
    tl.store(
        B + g * N * K + k[:, None] * N + n[None, :], tl.trans((fp * s).to(tl.bfloat16))
    )


@libentry()
@triton.jit
def _prepare_weights(
    W,
    S,
    B,
    SWG,
    SWN,
    SWK,
    SSG,
    SSN,
    SSK,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    _decode_weight_tile(
        tl.program_id(1),
        tl.program_id(0),
        W,
        S,
        B,
        SWG,
        SWN,
        SWK,
        SSG,
        SSN,
        SSK,
        N,
        K,
        BN,
        BK,
    )


@libentry()
@triton.jit
def _prepare_wide_weights(
    W,
    S,
    B,
    SWG,
    SWN,
    SWK,
    SSG,
    SSN,
    SSK,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tiles: tl.constexpr = (N // BN) * (K // BK)
    for task in range(tl.program_id(0).to(tl.int64), G * tiles, tl.num_programs(0)):
        _decode_weight_tile(
            task // tiles,
            task % tiles,
            W,
            S,
            B,
            SWG,
            SWN,
            SWK,
            SSG,
            SSN,
            SSK,
            N,
            K,
            BN,
            BK,
        )


def _decoded_weight(
    original, original_scale, weight, scales, stream, gemv_tile, capturing
):
    # Cache each layout lazily on its owner. Stream-private reuse keeps a second
    # stream from consuming a partially built weight. Inference tensors lack a
    # mutation counter and are decoded afresh.
    cacheable = (
        not capturing
        and not original.is_inference()
        and not original_scale.is_inference()
    )
    layouts = {}
    if cacheable:
        key = (
            original.data_ptr(),
            original._version,
            original_scale.data_ptr(),
            original_scale._version,
            tuple(weight.shape),
            stream,
        )
        cached = _PACKED_WEIGHTS.get(original)
        if cached is not None and cached[0]() is original_scale and cached[1] == key:
            layouts = cached[2]
            if gemv_tile in layouts:
                return layouts[gemv_tile]
    g, n, k = weight.shape
    if gemv_tile:
        result = torch.empty(
            (g, n // gemv_tile, 8, gemv_tile, 512),
            device=weight.device,
            dtype=torch.bfloat16,
        )
        _prepare_gemv_weight[(n // gemv_tile, g * 32)](
            weight.view(torch.uint8),
            scales,
            result,
            n,
            gemv_tile,
            num_warps=4,
            num_stages=1,
        )
    else:
        result = torch.empty((g, k, n), device=weight.device, dtype=torch.bfloat16)
        tiles = (n // 32) * (k // 128)
        params = (
            weight.view(torch.uint8),
            scales,
            result,
            *weight.stride(),
            *scales.stride(),
        )
        if tiles * g > 65535 or weight.numel() >= 2**31:
            _prepare_wide_weights[(min(tiles * g, 1024),)](*params, g, n, k, 32, 128)
        else:
            _prepare_weights[(tiles, g)](*params, n, k, 32, 128)
    if cacheable:
        _PACKED_WEIGHTS[original] = (
            weakref.ref(original_scale),
            key,
            {**layouts, gemv_tile: result},
        )
    return result


@triton.jit
def _grouped_tile(
    tile,
    g,
    A,
    W,
    OUT,
    M,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SWG: tl.constexpr,
    SWK: tl.constexpr,
    SWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tile // (N // BN) * BM + tl.arange(0, BM)
    n = tile % (N // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK).to(tile.dtype)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        x = tl.load(
            A + (g * M + m[:, None]) * K + (start + k)[None, :],
            mask=m[:, None] < M,
            other=0.0,
        )
        w = tl.load(W + g * SWG + (start + k)[:, None] * SWK + n[None, :] * SWN)
        acc = tl.dot(x, w, acc)
    tl.store(
        OUT + (m[:, None] * G + g) * N + n[None, :],
        acc.to(tl.bfloat16),
        mask=m[:, None] < M,
    )


@libentry()
@triton.jit
def _grouped_projection(
    A,
    W,
    OUT,
    M,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SWG: tl.constexpr,
    SWK: tl.constexpr,
    SWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    _grouped_tile(
        tl.program_id(0),
        tl.program_id(1),
        A,
        W,
        OUT,
        M,
        G,
        N,
        K,
        SWG,
        SWK,
        SWN,
        BM,
        BN,
        BK,
    )


@libentry()
@triton.jit
def _grouped_projection_short_tail(
    A,
    W,
    OUT,
    M,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SWG: tl.constexpr,
    SWK: tl.constexpr,
    SWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Consecutive programs project different token tiles with the same weights.
    tile = tl.program_id(0)
    group = tl.program_id(1)
    row_tiles = tl.cdiv(M, BM)
    row = tile % row_tiles * BM
    col_tile = tile // row_tiles
    a = A + (group * M + row) * K
    w = W + group * SWG
    out = OUT + (row * G + group) * N
    if row + BM > M:
        _grouped_tile(
            col_tile, 0, a, w, out, M - row, G, N, K, SWG, SWK, SWN, 16, BN, BK
        )
    else:
        _grouped_tile(col_tile, 0, a, w, out, BM, G, N, K, SWG, SWK, SWN, BM, BN, BK)


@libentry()
@triton.jit
def _wide_grouped_projection(
    A,
    W,
    OUT,
    M,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SWG: tl.constexpr,
    SWK: tl.constexpr,
    SWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tiles = tl.cdiv(tl.full((), 0, tl.int64) + M, BM) * (N // BN)
    for task in range(tl.program_id(0).to(tl.int64), G * tiles, tl.num_programs(0)):
        _grouped_tile(
            task % tiles,
            task // tiles,
            A,
            W,
            OUT,
            M,
            G,
            N,
            K,
            SWG,
            SWK,
            SWN,
            BM,
            BN,
            BK,
        )


@libentry()
@triton.jit
def _fused_projection(
    X,
    POS,
    CS,
    W,
    OUT,
    T: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    N: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    CS0: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    SW2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FP8: tl.constexpr,
):
    pn = tl.program_id(0)
    group = tl.program_id(1)
    tok = tl.program_id(2) * BM + tl.arange(0, BM)
    safe = tl.minimum(tok, T - 1)
    k = tl.arange(0, BK)
    n = pn * BN + tl.arange(0, BN)
    freq = tl.arange(0, 32)
    pos = tl.load(POS + safe)
    cos = tl.load(CS + pos[:, None] * CS0 + freq[None, :])
    sin = tl.load(CS + pos[:, None] * CS0 + 32 + freq[None, :])
    acc = tl.zeros((BM, BN), tl.float32)
    for h in range(HPG):
        for block in tl.static_range(512 // BK):
            k0 = block * BK + k
            x = tl.load(
                X + safe[:, None] * SX0 + (group * HPG + h) * SX1 + k0[None, :]
            ).to(tl.float32)
            x = _rotate_quant(x, cos, sin, BM, FP8, BK, (block + 1) * BK == 512)
            w = tl.load(
                W + group * SW0 + (h * 512 + k0[:, None]) * SW1 + n[None, :] * SW2
            )
            acc = tl.dot(x.to(tl.bfloat16), w, acc)
    tl.store(
        OUT + (tok[:, None] * G + group) * N + n[None, :],
        acc.to(tl.bfloat16),
        mask=tok[:, None] < T,
    )


# The prefill group slices all use the same specialization. Keep their bound
# Triton kernels so the caller can enqueue the vector and Cube streams promptly.
_PREFILL_RUNNERS = {}
_PLANS = WeakTensorKeyDictionary()
_raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)
_tensor_guards = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)


def _launch_and_bind(kernel, grid, args, **options):
    compiled, _ = kernel[grid](*args, **options)
    return compiled[grid + (1,) * (3 - len(grid))]


def _run_kernel(kernel, grid, args, key, stream):
    runner = _PREFILL_RUNNERS.get(key)
    if runner is None:
        runner = _launch_and_bind(kernel, grid, args)
        if len(_PREFILL_RUNNERS) >= 256:
            _PREFILL_RUNNERS.clear()
        _PREFILL_RUNNERS[key] = runner
    else:
        runner(*args, stream=stream)
    return runner


def _tensor_spec(tensor):
    return (
        tensor.shape,
        tensor.stride(),
        tensor.dtype,
        tensor.device,
        tensor.requires_grad,
    )


def _metadata_guard(tensors):
    # A single metadata check avoids repeated Python shape/stride queries on decode.
    # Both implementations accept different allocations with the same tensor layout.
    if _tensor_guards is not None:
        try:
            return _tensor_guards(
                *tensors,
                dynamic_dims_sizes=[list(t.shape) for t in tensors],
                dynamic_dims_strides=[list(t.stride()) for t in tensors],
            ).check
        except (TypeError, RuntimeError):
            pass
    expected = tuple(_tensor_spec(t) for t in tensors)
    return lambda *current: expected == tuple(_tensor_spec(t) for t in current)


def _single_projection(kernel, grid, o, positions, table, weight, out, meta, **options):
    runner = _launch_and_bind(
        kernel, grid, (o, positions, table, weight, out, *meta), **options
    )

    def replay(o, positions, table, out, stream):
        runner(o, positions, table, weight, out, *meta, stream=stream)

    return replay


def _project(
    o, positions, table, original, original_scale, w3, ws3, out, stream, capturing
):
    tokens, heads, dim = o.shape
    groups, rank, k = w3.shape
    hpg = k // dim
    # Include the final padded Cube tile and all reachable strided input addresses.
    wide = (
        max(
            (tokens - 1) * o.stride(0) + (heads - 1) * o.stride(1) + dim - 1,
            (table.shape[0] - 1) * table.stride(0) + table.shape[1] - 1,
            (tokens + 127) * groups * max(k, rank),
            w3.numel(),
        )
        >= 2**31
        or groups * triton.cdiv(tokens, 16) * (rank // 128) > 65535
    )
    fp8 = ws3 is not None
    gemv_tile = 0
    if fp8 and not wide and tokens == 1 and hpg == 8 and groups in (1, 8):
        tile = 8 if groups == 1 else 32
        if groups * 32 * (rank // tile) <= 65535:
            gemv_tile = tile
    if fp8:
        w = _decoded_weight(
            original,
            original_scale,
            w3,
            ws3,
            stream,
            gemv_tile,
            capturing,
        )
    else:
        w = w3.transpose(1, 2)
    if gemv_tile:
        tiles = rank // gemv_tile
        cores = tiles if groups == 1 else min(5, tiles)
        return _single_projection(
            _single_token_gemv,
            (cores, groups),
            o,
            positions,
            table,
            w,
            out,
            (o.stride(1), table.stride(0), rank, gemv_tile, cores),
            num_warps=4,
            num_stages=1,
        )

    if not wide and ((tokens <= 32 and groups <= 8) or (groups == 1 and tokens <= 128)):
        bn = min(256, rank & -rank)
        # CANN 9.2.1 overflows the 910B UB with two unrolled 32x256 FP8
        # tiles per head. Process a full head for 16 tokens at a time.
        bm, bk = 16, 512
        return _single_projection(
            _fused_projection,
            (rank // bn, groups, triton.cdiv(tokens, bm)),
            o,
            positions,
            table,
            w,
            out,
            (
                tokens,
                groups,
                hpg,
                rank,
                o.stride(0),
                o.stride(1),
                table.stride(0),
                *w.stride(),
                bm,
                bn,
                bk,
                fp8,
            ),
        )

    if (
        fp8
        and not wide
        and not capturing
        and tokens >= 4096
        and tokens % 128 == 0
        and groups >= 8
        and hpg == 8
        and rank % 256 == 0
    ):
        from ._dsv41_o_proj_prefill import prefill_o_proj

        prefill_o_proj(o, positions, table, w, out)

        def replay(o, positions, table, out, stream):
            prefill_o_proj(o, positions, table, w, out)

        return replay

    activations = torch.empty(
        (groups, tokens, k), device=o.device, dtype=torch.bfloat16
    )
    rows = min(8, triton.next_power_of_2(hpg))
    cores = min(40, tokens * groups * triton.cdiv(hpg, rows))
    paired = (
        _paired_tiling(tokens, groups, o, table)
        if not wide and fp8 and hpg == 8
        else (0, 0)
    )
    act_meta = (
        tokens,
        o.stride(0),
        o.stride(1),
        table.stride(0),
        heads,
        hpg,
        k,
        fp8,
        rows,
        cores,
        wide,
        *paired,
    )
    prepare = _launch_and_bind(
        _prepare_activations, (cores,), (o, positions, table, activations, *act_meta)
    )
    bn = min(256, rank & -rank)
    if fp8:
        bm, bk = min(128, max(16, triton.next_power_of_2(tokens))), 256
    elif tokens <= 16:
        bm, bn, bk = 16, 128, 128
    else:
        bm, bk = 128, 128
    grid = (triton.cdiv(tokens, bm) * (rank // bn), groups)
    kernel = _grouped_projection
    if wide:
        grid = (min(grid[0] * groups, 1024),)
        kernel = _wide_grouped_projection
    elif fp8 and tokens > bm and 0 < tokens % bm <= 16:
        kernel = _grouped_projection_short_tail
    gemm_meta = (tokens, groups, rank, k, *w.stride(), bm, bn, bk)
    project = _launch_and_bind(kernel, grid, (activations, w, out, *gemm_meta))
    shape = activations.shape

    def replay(o, positions, table, out, stream):
        x = o.new_empty(shape)
        prepare(o, positions, table, x, *act_meta, stream=stream)
        project(x, w, out, *gemm_meta, stream=stream)

    return replay


def dsv41_o_proj(
    attn_out,
    positions,
    cos_sin_cache,
    wo_a_weight,
    wo_a_weight_scale,
    *,
    n_groups,
    heads_per_group,
    o_lora_rank,
    nope_dim=448,
    rope_dim=64,
    out=None,
    wo_b_proj=None,
):
    """Inverse RoPE, block quantization and grouped output projection on Ascend 910B.

    Version-tracked FP8 weights can reuse their decoded layout on the same stream.
    Use version-tracked updates (e.g. copy_) when replacing cached weight data.
    Graph capture and inference tensors decode weights on each invocation.
    """
    if tle is None:
        raise NotImplementedError(
            "Ascend dsv41_o_proj requires FlagTree TLE slice support"
        )
    device = attn_out.device
    if device.type != "npu":
        raise NotImplementedError("Ascend dsv41_o_proj requires NPU tensors")
    current_device = device.index == torch.npu.current_device()
    guard = nullcontext() if current_device else torch.npu.device(device)
    with guard:
        stream = (
            _raw_stream(device.index)
            if _raw_stream is not None
            else torch.npu.current_stream(device).npu_stream
        )
        capturing = torch.npu.is_current_stream_capturing()
        # A capture must read its actual weights on every graph replay. Inference
        # tensors have no mutation version with which to invalidate a cached pack.
        cacheable = (
            current_device
            and not capturing
            and out is None
            and wo_a_weight_scale is not None
            and not wo_a_weight.is_inference()
            and not wo_a_weight_scale.is_inference()
            and (wo_b_proj is None or callable(wo_b_proj))
        )
        if cacheable:
            tensors = (
                attn_out,
                positions,
                cos_sin_cache,
                wo_a_weight,
                wo_a_weight_scale,
            )
            key = (
                n_groups,
                heads_per_group,
                o_lora_rank,
                nope_dim,
                rope_dim,
                stream,
                attn_out.data_ptr() % 16,
                positions.data_ptr() % 16,
                cos_sin_cache.data_ptr() % 16,
                wo_a_weight.data_ptr(),
                wo_a_weight._version,
                wo_a_weight_scale.data_ptr(),
                wo_a_weight_scale._version,
            )
            cached = _PLANS.get(wo_a_weight)
            if (
                cached is not None
                and cached[0]() is wo_a_weight_scale
                and cached[1] == key
                and cached[2](*tensors)
            ):
                _, _, _, shape, replay = cached
                out = attn_out.new_empty_strided(shape, (shape[1], 1))
                replay(attn_out, positions, cos_sin_cache, out, stream)
                return wo_b_proj(out) if wo_b_proj is not None else out

        o, w3, ws3, out = _prepare_o_proj_inputs(
            attn_out,
            positions,
            cos_sin_cache,
            wo_a_weight,
            wo_a_weight_scale,
            n_groups,
            heads_per_group,
            o_lora_rank,
            nope_dim,
            rope_dim,
            out,
            wo_b_proj,
        )
        if o.shape[0]:
            replay = _project(
                o,
                positions,
                cos_sin_cache,
                wo_a_weight,
                wo_a_weight_scale,
                w3,
                ws3,
                out,
                stream,
                capturing,
            )
            if cacheable:
                _PLANS[wo_a_weight] = (
                    weakref.ref(wo_a_weight_scale),
                    key,
                    _metadata_guard(tensors),
                    out.shape,
                    replay,
                )
    return wo_b_proj(out) if wo_b_proj is not None else out
