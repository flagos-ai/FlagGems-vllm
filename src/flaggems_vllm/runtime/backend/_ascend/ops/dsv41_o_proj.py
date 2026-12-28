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

import logging
import threading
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

logger = logging.getLogger(__name__)


if has_triton_tle_attrs(("dsa.extract_slice", "dsa.insert_slice")):
    import triton.experimental.tle.language as tle
else:
    tle = None


if has_triton_tle_attrs(
    (
        "dsa.ascend.sync_block_all",
        "dsa.ascend.sync_block_set",
        "dsa.ascend.sync_block_wait",
        "dsa.ascend.sub_vec_id",
        "dsa.ascend.PIPE.PIPE_MTE2",
        "dsa.ascend.PIPE.PIPE_MTE3",
    )
):
    import triton.experimental.tle as tle_api
    from triton.experimental.tle.language.dsa.ascend import PIPE
else:
    tle_api = None


_PACKED_WEIGHTS = WeakTensorKeyDictionary()


@triton.jit
def _round_e4m3(value):
    """Round to the E4M3 grid via FP32's round-to-nearest-even addition."""
    bits = value.to(tl.int32, bitcast=True)
    exponent = tl.maximum(bits & 0x7F800000, 0x3C800000)
    # One ULP at the bias is one E4M3 ULP at 'value'. A 1.5 significand
    # leaves room on both sides, so both signs use the same positive bias.
    bias_bits = exponent + 0x0A400000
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
    PAIR_GATHER: tl.constexpr = False,
):
    if ROTATE:
        tail = tle.dsa.extract_slice(
            value, offsets=(0, WIDTH - 64), sizes=(ROWS, 64), strides=(1, 1)
        )
        if PAIR_GATHER:
            # Interleaved inverse GPT-J RoPE. XOR 1 selects the other lane
            # of each pair without splitting and rejoining all heads.
            paired = tl.gather(
                tl.reshape(tail, (ROWS * 64,)), tl.arange(0, ROWS * 64) ^ 1, axis=0
            )
            c = tl.reshape(tl.join(cos, cos), (1, 64))
            s = tl.reshape(tl.join(sin, -sin), (1, 64))
            tail = tail * c + tl.reshape(paired, (ROWS, 64)) * s
        else:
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
def _mark_nan_rows(W, FLAGS, N: tl.constexpr):
    # Two E4M3 payloads (0x7f, 0xff) represent NaN. A live NaN in the
    # weight poisons its entire output channel, even with a zero scale.
    for tile in range(tl.program_id(0), N // 2, 40):
        raw = tl.load(W + tile * 8192 + tl.arange(0, 8192))
        magnitude = (raw & 127).to(tl.float16)
        highest = tl.max(tl.reshape(magnitude, (2, 4096)), 1)
        tl.store(
            FLAGS + tile * 2 + tl.arange(0, 2),
            tl.where(highest == 127.0, float("nan"), 0.0),
        )


@libentry()
@triton.jit
def _fp8_gemv(X, POS, TABLE, W, S, FLAGS, Y, G: tl.constexpr):
    BN: tl.constexpr = 16
    BK: tl.constexpr = 1024
    # Distribute channel tiles evenly even if G does not divide 40.
    per_group: tl.constexpr = 1024 // BN
    pid = tl.program_id(0)
    first = pid * (G * per_group) // 40
    stop = (pid + 1) * (G * per_group) // 40
    angles = TABLE + tl.load(POS) * 64 + tl.arange(0, 32)
    cos = tl.load(angles)
    sin = tl.load(angles + 32)
    n = tl.arange(0, BN)
    k = tl.arange(0, BK)
    for group in range(first // per_group, (stop - 1) // per_group + 1):
        x = tl.reshape(tl.load(X + group * 4096 + tl.arange(0, 4096)), (8, 512))
        value = _rotate_quant(
            x.to(tl.float32), cos[None, :], sin[None, :], 8, True, PAIR_GATHER=True
        )
        blocks = tl.reshape(value, (32, 128))
        for tile in range(
            tl.maximum(first, group * per_group),
            tl.minimum(stop, (group + 1) * per_group),
        ):
            # Fold each 128 x 128 weight scale into the activation once.
            scale = tl.load(S + tile * BN // 128 * 32 + tl.arange(0, 32))
            a = tl.reshape(blocks * scale[:, None], (1, 4096))
            # Accumulate 64 FP32 partials before reducing each output channel.
            acc = tl.zeros((BN * 64,), tl.float32)
            for j in range(4096 // BK):
                raw = tl.load(W + (tile * BN + n[:, None]) * 4096 + j * BK + k[None, :])
                # Signed extension supplies the sign bit. Moving the E4M3
                # fields into FP16 leaves the exponent bias eight steps low.
                bits = ((raw.to(tl.int16) << 7) & -16385).to(tl.int16)
                w = bits.to(tl.float16, bitcast=True).to(tl.float32)
                v = tle.dsa.extract_slice(
                    a, offsets=(0, j * BK), sizes=(1, BK), strides=(1, 1)
                )
                stripe = tl.reshape(w * v, (BN, BK // 64, 64))
                acc += tl.reshape(tl.sum(stripe, axis=1), (BN * 64,))
            total = tl.sum(tl.reshape(acc, (BN, 64)), axis=1)
            cols = tile * BN + n
            tl.store(Y + cols, (total * 256.0 + tl.load(FLAGS + cols)).to(tl.bfloat16))


def _stream_gemv(o, positions, table, original, original_scale, out, groups, flags):
    # A dtype view shares storage without retaining the Python weight owner.
    raw = original.view(torch.int8)
    runner = _launch_and_bind(
        _fp8_gemv,
        (40,),
        (o, positions, table, raw, original_scale, flags, out, groups),
        num_stages=2,
        num_warps=4,
    )
    scale = weakref.ref(original_scale)

    def replay(o, positions, table, out, stream):
        runner(o, positions, table, raw, scale(), flags, out, groups, stream=stream)

    return replay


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


def _pair_groups(tokens, groups, o):
    return groups in (8, 16) and 128 <= tokens <= 512 and o.is_contiguous()


@triton.jit
def _prepare_dense_row(
    X, POS, TABLE, A, token, table_stride, pitch, COUNT: tl.constexpr
):
    # A row holds eight 512-wide heads. Neighbouring groups of the same
    # token share one position and one pair of sine and cosine vectors.
    heads: tl.constexpr = 8 * COUNT
    cols = tl.arange(0, COUNT * 4096)
    value = tl.reshape(tl.load(X + cols), (heads, 512)).to(tl.float32)
    angles = TABLE + tl.load(POS + token) * table_stride + tl.arange(0, 32)
    cos = tl.load(angles)
    sin = tl.load(angles + 32)
    value = _rotate_quant(
        value, cos[None, :], sin[None, :], heads, True, PAIR_GATHER=True
    )
    if COUNT == 1:
        tl.store(A + cols, tl.reshape(value.to(tl.bfloat16), (4096,)))
    else:
        dst = A + tl.arange(0, 2)[:, None] * pitch * 4096
        tl.store(
            dst + tl.arange(0, 4096)[None, :],
            tl.reshape(value.to(tl.bfloat16), (2, 4096)),
        )


@libentry()
@triton.jit
def _pack_fp8_tiles(W, S, PACK, META, BLOCKS: tl.constexpr):
    # Reorder one 128 x 128 scaling block for contiguous, K-major reads.
    # Keep its original scale for exceptional tiles so the fast path never
    # overflows while folding the decoder's factor of 256 into a scale.
    i = tl.arange(0, 128)
    for block in range(tl.program_id(0), BLOCKS, 40):
        row = (block // 32) * 128
        col = (block % 32) * 128
        raw = tl.load(W + (row + i[:, None]) * 4096 + col + i[None, :])
        tl.store(PACK + block * 16384 + i[:, None] * 128 + i[None, :], tl.trans(raw))
        scale = tl.load(S + block)
        magnitude = tl.reshape((raw & 127).to(tl.float16), (16384,))
        # 2**120 is the first power of two that overflows FP32 after *256.
        special = (tl.max(magnitude, 0) == 127.0) | (tl.abs(scale) >= 2.0**120)
        tl.store(META + block, tl.where(special, scale, scale * 256.0))
        tl.store(META + BLOCKS + block, special.to(tl.float32))


@libentry()
@triton.jit
def _fp8_projection(X, POS, TABLE, W, META, A, Y, T: tl.constexpr, G: tl.constexpr):
    # Each Cube and its two Vector subcores own a four-slot ring. The two
    # subcores each unpack half of the same 256 x 128 K tile. Their MTE3
    # stores must wait for the previous MTE2 read of the corresponding slot.
    pid = tl.program_id(0)
    tiles: tl.constexpr = G * 8
    base = A + G * T * 4096 + pid * 4 * 32768
    with tle_api.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id().to(tl.int32)
        for r in range(2 * pid + sub, T * (G // 2), 40):
            token = r // (G // 2)
            group = r % (G // 2) * 2
            _prepare_dense_row(
                X + r * 8192,
                POS,
                TABLE,
                A + (group * T + token) * 4096,
                token,
                64,
                T,
                2,
            )
        tle.dsa.ascend.sync_block_all("all_vector", 8)
        offsets = tl.arange(0, 16384)
        for tile in range(pid, tiles, 20):
            for j in range(16):
                slot = j % 4
                if tile >= 20 or j >= 4:
                    for event in tl.static_range(4):
                        if slot == event:
                            tle.dsa.ascend.sync_block_wait(
                                "cube",
                                "vector",
                                event + 4,
                                PIPE.PIPE_MTE2,
                                PIPE.PIPE_MTE3,
                            )
                block = tile * 32 + j * 2 + sub
                factor = tl.load(META + block)
                special = tl.load(META + G * 256 + block)
                raw = tl.load(W + block * 16384 + offsets)
                bits = ((raw.to(tl.int16) << 7) & -16385).to(tl.int16)
                if special != 0.0:
                    # Only 0x7f / 0xff produce a carry into exponent bit 14.
                    nan_bits = (bits | ((bits + 128) & 16384)).to(tl.int16)
                    half = nan_bits.to(tl.float16, bitcast=True) * tl.full(
                        (), 256.0, tl.float16
                    )
                else:
                    half = bits.to(tl.float16, bitcast=True)
                tl.store(
                    base + slot * 32768 + sub * 16384 + offsets,
                    (half.to(tl.float32) * factor).to(tl.bfloat16),
                )
                for event in tl.static_range(4):
                    if slot == event:
                        tle.dsa.ascend.sync_block_set("vector", "cube", event)
    with tle_api.scope(core_mode="cube"):
        m = tl.arange(0, T)
        n = tl.arange(0, 128)
        k = tl.arange(0, 256)
        for job in range(pid, tiles, 20):
            group = job // 8
            col = job % 8 * 128
            acc = tl.zeros((T, 128), tl.float32)
            for j in range(16):
                slot = j % 4
                for event in tl.static_range(4):
                    if slot == event:
                        tle.dsa.ascend.sync_block_wait("vector", "cube", event)
                # The first weight-ready event also publishes the activation.
                a = tl.load(A + (group * T + m[:, None]) * 4096 + j * 256 + k[None, :])
                b = tl.load(
                    base + slot * 32768 + k[:, None] * 128 + n[None, :], volatile=True
                )
                acc = tl.dot(a, b, acc)
                if job + 20 < tiles or j + 4 < 16:
                    for event in tl.static_range(4):
                        if slot == event:
                            tle.dsa.ascend.sync_block_set(
                                "cube",
                                "vector",
                                event + 4,
                                PIPE.PIPE_MTE2,
                                PIPE.PIPE_MTE3,
                            )
            tl.store(
                Y + (m[:, None] * G + group) * 1024 + col + n[None, :],
                acc.to(tl.bfloat16),
            )


def _compact_projection(o, positions, table, packed, out, groups, stream):
    tokens = o.shape[0]
    scratch = _get_scratch(o, stream, (groups * tokens * 4096 + 20 * 4 * 32768,))
    weight, meta = packed
    runner = _launch_mixed(
        _fp8_projection,
        (20,),
        (o, positions, table, weight, meta, scratch, out, tokens, groups),
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
        enable_auto_blockify=False,
    )

    def replay(o, positions, table, out, stream):
        runner(
            o,
            positions,
            table,
            weight,
            meta,
            scratch,
            out,
            tokens,
            groups,
            stream=stream,
        )

    return replay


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
    PAIR_GROUPS: tl.constexpr = False,
):
    groups: tl.constexpr = HEADS // HPG
    if PAIR_GROUPS:
        for pair in range(tl.program_id(0), T * (groups // 2), CORES):
            token = pair // (groups // 2)
            group = pair % (groups // 2) * 2
            _prepare_dense_row(
                X + pair * 8192,
                POS,
                TABLE,
                A + (group * T + token) * 4096,
                token,
                SC0,
                T,
                2,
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


def _packed_weight(original, original_scale, weight, scales, stream, layout, capturing):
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
            if layout in layouts:
                return layouts[layout]
    g, n, k = weight.shape
    if layout == "fp8_gemv":
        # The GEMV reads the original FP8 bytes. Only NaN flags are cached.
        result = torch.empty((g * n,), device=weight.device, dtype=torch.float32)
        _mark_nan_rows[(40,)](weight.view(torch.int8), result, g * n)
    elif layout == "fp8_tiles":
        blocks = g * (n // 128) * (k // 128)
        packed = torch.empty(
            (g, n // 128, k, 128), device=weight.device, dtype=torch.int8
        )
        meta = scales.new_empty((2, blocks))
        _pack_fp8_tiles[(40,)](weight.view(torch.int8), scales, packed, meta, blocks)
        result = (packed, meta)
    elif layout:
        # Integer layouts specify the number of rows per BF16 GEMV tile.
        result = torch.empty(
            (g, n // layout, 8, layout, 512),
            device=weight.device,
            dtype=torch.bfloat16,
        )
        _prepare_gemv_weight[(n // layout, g * 32)](
            weight.view(torch.uint8),
            scales,
            result,
            n,
            layout,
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
            {**layouts, layout: result},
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
# Look up replay plans by id without allocating a weak key per decode.
# Check both tensor identities before reusing a plan.
_PLANS = {}
_raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)
if _raw_stream is None:

    def _raw_stream(index):
        return torch.npu.current_stream(index).npu_stream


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


@triton.jit
def _project_dense_tile(column, x, w, out, valid, G: tl.constexpr, BM: tl.constexpr):
    # All pointers already address this group. The decoded weight is [4096, 1024].
    _grouped_tile(
        column, 0, x, w, out, valid, G, 1024, 4096, 4096 * 1024, 1024, 1, BM, 256, 256
    )


@libentry()
@triton.jit
def _pipelined_projection(
    X,
    POS,
    TABLE,
    W,
    OUT,
    A,
    T: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    CHUNK: tl.constexpr,
    WORKERS: tl.constexpr,
    SLOTS: tl.constexpr,
):
    # A tile covers BM tokens of one group pair. A single-group input
    # splits only along tokens. Each slot has its own ready and release events.
    tl.static_assert(T % BM <= 16)
    count: tl.constexpr = 1 if G == 1 else 2
    blocks: tl.constexpr = (T + BM - 1) // BM
    tiles: tl.constexpr = blocks * (G // count)
    stages: tl.constexpr = (tiles + CHUNK - 1) // CHUNK
    # Start with the partial wave so Cube can begin while Vector prepares
    # the first full wave. Both core types traverse the same tile ranges.
    first: tl.constexpr = tiles - (stages - 1) * CHUNK
    tile_size: tl.constexpr = count * BM * 4096
    pid = tl.program_id(0)
    with tle_api.scope(core_mode="vector"):
        worker = 2 * pid + tle.dsa.ascend.sub_vec_id().to(tl.int32)
        for stage in range(stages):
            slot = stage % SLOTS
            if stage >= SLOTS:
                for ev in tl.static_range(SLOTS):
                    if slot == ev:
                        tle.dsa.ascend.sync_block_wait("cube", "vector", ev + 4)
            start = tl.maximum(0, (stage - 1) * CHUNK + first)
            first_tile = start if SLOTS == stages else slot * CHUNK
            a = A + first_tile * tile_size
            active = tl.where(stage == 0, first, CHUNK)
            for row in range(worker, active * BM, WORKERS * 2):
                index = start * BM + row
                token = index % (blocks * BM)
                group = index // (blocks * BM) * count
                dest = row // BM * count * BM + row % BM
                if token < T:
                    _prepare_dense_row(
                        X + (token * G + group) * 4096,
                        POS,
                        TABLE,
                        a + dest * 4096,
                        token,
                        64,
                        BM,
                        count,
                    )
            # A Cube may consume rows written by any Vector worker.
            # Publish the slot only after all producers have finished.
            tle.dsa.ascend.sync_block_all("all_vector", 8)
            for ev in tl.static_range(SLOTS):
                if slot == ev:
                    tle.dsa.ascend.sync_block_set("vector", "cube", ev)

    with tle_api.scope(core_mode="cube"):
        for stage in range(stages):
            slot = stage % SLOTS
            for ev in tl.static_range(SLOTS):
                if slot == ev:
                    tle.dsa.ascend.sync_block_wait("vector", "cube", ev)
            start = tl.maximum(0, (stage - 1) * CHUNK + first)
            first_tile = start if SLOTS == stages else slot * CHUNK
            a = A + first_tile * tile_size
            active = tl.where(stage == 0, first, CHUNK)
            # Four 256-column projections per 1024-wide group.
            for job in range(pid, active * count * 4, WORKERS):
                local = job // 4
                tile = start + local // count
                group = tile // blocks * count + local % count
                row = tile % blocks * BM
                left = a + local * BM * 4096
                right = W + group * 4096 * 1024
                dest = OUT + (row * G + group) * 1024
                if T % BM != 0 and row + BM > T:
                    _project_dense_tile(job % 4, left, right, dest, T - row, G, 16)
                else:
                    _project_dense_tile(job % 4, left, right, dest, BM, G, BM)
            # Wait for all readers before returning a slot for reuse.
            if stage + SLOTS < stages:
                tle.dsa.ascend.sync_block_all("all_cube", 9)
                for ev in tl.static_range(SLOTS):
                    if slot == ev:
                        tle.dsa.ascend.sync_block_set("cube", "vector", ev + 4)


def _dense_projection(o, table, groups):
    # A cross-core barrier requires the entire 20 Cube / 40 Vector grid.
    if not (
        o.is_contiguous()
        and table.stride(0) == 64
        and callable(getattr(tle_api, "scope", None))
    ):
        return None, 0
    tokens = o.shape[0]
    if groups == 1 and tokens in (32, 64, 128, 1024):
        layout, chunk = 0, 5 if tokens == 1024 else 1
    elif groups in (8, 16) and tokens == 1:
        layout, chunk = "fp8_gemv", 0
    elif groups in (8, 16) and tokens in (32, 64, 128):
        layout, chunk = "fp8_tiles", 0
    elif groups in (8, 16) and tokens in (256, 257, 384, 512, 4096):
        # Five group pairs give 40 column tiles, two per Cube.
        layout, chunk = 0, 5
    else:
        return None, 0
    props = torch.npu.get_device_properties(o.device.index)
    if (
        getattr(props, "name", "").startswith("Ascend910B4")
        and getattr(props, "cube_core_num", 0) == 20
        and getattr(props, "vector_core_num", 0) == 40
    ):
        return layout, chunk
    return None, 0


# Plans on one stream can share scratch because the launches are ordered.
# The last plan to drop its strong reference releases the buffer.
_PIPELINE_BUFFERS = weakref.WeakValueDictionary()


def _launch_mixed(kernel, grid, args, **options):
    try:
        return _launch_and_bind(kernel, grid, args, **options)
    except Exception as exc:
        message = str(exc)
        if (
            type(exc).__name__ != "MLIRCompilationError"
            or "BytecodeToLinalgIRByBishengirOpt" not in message
            or "bytecode version 6" not in message
        ):
            raise

    # Older FlagTree packages use v6 by default. CANN 9.2.1 cannot read
    # sync_block attributes in that form. Share the QSA conversion lock.
    from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode import (
        _GROUPED_COMPILE_LOCK,
        _ascend_compiler,
        _linalg_to_bc_v4,
    )

    with _GROUPED_COMPILE_LOCK:
        saved = _ascend_compiler.linalg_to_bc_by_triton_mlir_opt
        owner = threading.get_ident()

        def emit(linalg, metadata, opt):
            if threading.get_ident() == owner:
                return _linalg_to_bc_v4(linalg, metadata, opt)
            return saved(linalg, metadata, opt)

        _ascend_compiler.linalg_to_bc_by_triton_mlir_opt = emit
        try:
            return _launch_and_bind(kernel, grid, args, **options)
        finally:
            _ascend_compiler.linalg_to_bc_by_triton_mlir_opt = saved


def _get_scratch(o, stream, scratch_shape):
    key = (o.device, stream, scratch_shape)
    scratch = _PIPELINE_BUFFERS.get(key)
    if scratch is None:
        scratch = o.new_empty(scratch_shape)
        _PIPELINE_BUFFERS[key] = scratch
    return scratch


def _pipeline_projection(o, positions, table, w, out, chunk, stream):
    tokens = o.shape[0]
    groups = w.shape[0]
    workers = 20
    bm = min(tokens, 128)
    # A short prefill fits in at most four waves. Avoid waiting for a
    # previous wave there, and bound longer sequences to two slots.
    tiles = triton.cdiv(tokens, bm) * (groups // min(groups, 2))
    stages = triton.cdiv(tiles, chunk)
    slots = stages if stages <= 4 else 2
    meta = (tokens, groups, bm, chunk, workers, slots)
    # A partial first wave only needs its live tiles if no slot is recycled.
    scratch_shape = (min(tiles, slots * chunk), min(groups, 2), bm, 4096)
    scratch = _get_scratch(o, stream, scratch_shape)
    runner = _launch_mixed(
        _pipelined_projection,
        (workers,),
        (o, positions, table, w, out, scratch, *meta),
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
        enable_auto_blockify=False,
    )

    def replay(o, positions, table, out, stream):
        runner(o, positions, table, w, out, scratch, *meta, stream=stream)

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
    if fp8:
        layout, chunk = None, 0
        if not wide and not capturing and hpg == 8 and rank == 1024:
            layout, chunk = _dense_projection(o, table, groups)
        if layout is None:
            if not wide and tokens == 1 and hpg == 8 and groups in (1, 8, 16):
                tile = 8 if groups == 1 else 32
                if groups * 32 * (rank // tile) <= 65535:
                    gemv_tile = tile
            layout = gemv_tile
        w = _packed_weight(
            original,
            original_scale,
            w3,
            ws3,
            stream,
            layout,
            capturing,
        )
        if layout == "fp8_gemv":
            return _stream_gemv(
                o, positions, table, original, original_scale, out, groups, w
            )
        if layout == "fp8_tiles":
            return _compact_projection(o, positions, table, w, out, groups, stream)
        if chunk:
            return _pipeline_projection(o, positions, table, w, out, chunk, stream)
    else:
        w = w3.transpose(1, 2)
    if gemv_tile:
        tiles = rank // gemv_tile
        cores = tiles if groups == 1 else min(40 // groups, tiles)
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
    paired = not wide and fp8 and hpg == 8 and _pair_groups(tokens, groups, o)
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
        paired,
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


def _plan_owner(weight):
    owner = id(weight)

    def discard(ref):
        entry = _PLANS.get(owner)
        if entry is not None and entry[0] is ref:
            _PLANS.pop(owner, None)

    return weakref.ref(weight, discard)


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

    Version-tracked FP8 weights can reuse their packed layout on the same stream.
    Use version-tracked updates (e.g. copy_) when replacing cached weight data.
    Graph capture and inference tensors rebuild weight data on each invocation.
    """
    logger.debug("GEMS_ASCEND DSV41_O_PROJ")
    if tle is None:
        raise NotImplementedError(
            "Ascend dsv41_o_proj requires FlagTree TLE slice support"
        )
    device = attn_out.device
    if device.type != "npu":
        raise NotImplementedError("Ascend dsv41_o_proj requires NPU tensors")
    current_device = device.index == torch.npu.current_device()
    stream = _raw_stream(device.index) if current_device else None
    capturing = current_device and torch.npu.is_current_stream_capturing()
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
        owner = id(wo_a_weight)
        cached = _PLANS.get(owner)
        if (
            cached is not None
            and cached[0]() is wo_a_weight
            and cached[1]() is wo_a_weight_scale
            and cached[2] == key
            and cached[3](*tensors)
        ):
            _, _, _, _, shape, replay = cached
            out = torch.empty_strided(
                shape, (shape[1], 1), device=device, dtype=torch.bfloat16
            )
            replay(attn_out, positions, cos_sin_cache, out, stream)
            return wo_b_proj(out) if wo_b_proj is not None else out
    guard = nullcontext() if current_device else torch.npu.device(device)
    with guard:
        if not current_device:
            stream = _raw_stream(device.index)
            capturing = torch.npu.is_current_stream_capturing()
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
                _PLANS[owner] = (
                    _plan_owner(wo_a_weight),
                    weakref.ref(wo_a_weight_scale),
                    key,
                    _metadata_guard(tensors),
                    out.shape,
                    replay,
                )
    return wo_b_proj(out) if wo_b_proj is not None else out
