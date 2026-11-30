# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Ascend 910B launch path for the shared vLLM MoE unpermute contract."""

import logging
import os
import threading
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl
from triton.language.extra.cann import extension as al

from flaggems_vllm.ops.moe_unpermute import _unpermute
from flaggems_vllm.ops.moe_unpermute import moe_unpermute as _general_unpermute


@triton.jit
def _materialize_negative_2d(
    X,
    Y,
    BASE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    YS0: tl.constexpr,
    YS1: tl.constexpr,
):
    logical = BASE + tl.program_id(0) * 256 + tl.arange(0, 256)
    row, col = logical // N, logical % N
    value = tl.load(X + row * XS0 + col * XS1, logical < M * N, other=0)
    tl.store(Y + row * YS0 + col * YS1, -value, logical < M * N)


def materialize_negative(y):
    """Resolve an NPU lazy negative view with the native physical layout."""
    if y.ndim != 2:
        raise NotImplementedError("Ascend negative activation view must be 2D")
    m, n = y.shape
    s0, s1 = y.stride()
    dense = (s0 == 1 and s1 == m) or (s1 == 1 and s0 == n)
    out = (
        torch.empty_strided(y.shape, y.stride(), dtype=y.dtype, device=y.device)
        if dense
        else torch.empty(y.shape, dtype=y.dtype, device=y.device)
    )
    total = m * n
    chunk_size = 65535 * 256
    for base in range(0, total, chunk_size):
        count = min(total - base, chunk_size)
        _materialize_negative_2d[(triton.cdiv(count, 256),)](
            y, out, base, m, n, s0, s1, *out.stride()
        )
    return out


@triton.jit
def _fp8_fields(bits, E5: tl.constexpr):
    # 910B cannot load an FP8 Triton tensor directly. Decode raw storage bytes.
    bits = bits.to(tl.uint16)
    if E5:
        half = bits << 8
        value = half.to(tl.float16, bitcast=True).to(tl.float32)
        nan = (bits & 127) > 124
    else:
        half = ((bits & 127) << 7) | ((bits & 128) << 8)
        value = half.to(tl.float16, bitcast=True).to(tl.float32) * 256.0
        nan = (bits & 127) == 127
    return value, nan


@triton.jit
def _decode_fp8(bits, E5: tl.constexpr):
    value, nan = _fp8_fields(bits, E5)
    signed_nan = ((bits.to(tl.uint32) & 128) << 24) | 0x7FC00000
    return tl.where(nan, signed_nan.to(tl.float32, bitcast=True), value)


@triton.jit
def _encode_fp8(value, E5: tl.constexpr):
    # The ULP of the rounding bias is one FP8 step. An FP32 addition thus
    # rounds directly to the target significand, including subnormals.
    mantissa: tl.constexpr = 2 if E5 else 3
    min_exp: tl.constexpr = (113 if E5 else 121) << 23
    cap: tl.constexpr = 0x47600000 if E5 else 0x43E00000
    bits = value.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    clipped = tl.minimum(magnitude, cap)
    exponent = tl.maximum(clipped & 0x7F800000, min_exp)
    bias = (exponent + ((23 - mantissa) << 23)).to(tl.float32, bitcast=True)
    rounded = clipped.to(tl.float32, bitcast=True) + bias
    code = ((exponent - min_exp) >> (23 - mantissa)) + (
        rounded.to(tl.int32, bitcast=True) & 31
    )
    return tl.where(magnitude > 0x7F800000, 127, code | ((bits >> 24) & 128)).to(
        tl.uint8
    )


@triton.jit
def _first_fp8_nan(previous, new, acc):
    # PyTorch evaluates acc + (activation * weight). A NaN already in the
    # accumulator wins, including an implicit NaN from an earlier 0 * inf.
    numeric_nan = (acc.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000
    return tl.where(previous != 0, previous, tl.where(numeric_nan, 127, new))


@triton.jit
def _weighted_codes(codes, decoded, bad_code, weight, E5: tl.constexpr):
    bits = weight.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    product = decoded * weight
    encoded = _encode_fp8(tl.where(product == 0.0, 0.0, product), E5)
    invalid = ((codes & 127) == 0) & (magnitude == 0x7F800000)
    if E5:
        invalid = invalid | (((codes & 127) == 124) & (magnitude == 0))
    lookup = tl.where(invalid, 127, encoded.to(tl.int32))
    lookup = tl.where(magnitude > 0x7F800000, (bits >> 24) | 127, lookup)
    return tl.where(bad_code, codes | 127, lookup) & 255


@triton.jit
def _make_scale_table(TABLE, E5: tl.constexpr, B: tl.constexpr):
    # In each positive weight bucket the FP8 magnitude crosses at most one
    # rounding boundary. Store the lower code and the exact FP32 transition.
    # The bucket fixes the exponent and four leading mantissa bits. Its width
    # is <= 1/16 of the weight, smaller than adjacent FP8 rounding boundaries.
    for tile in range(tl.program_id(0), 65536 // B, tl.num_programs(0)):
        i = tile * B + tl.arange(0, B)
        codes = i & 255
        start = ((i >> 8) + (119 << 4)) << 19
        bad = (codes & 127) > 124 if E5 else (codes & 127) == 127
        value = tl.where(bad, 0.0, _decode_fp8(codes, E5))
        base = _weighted_codes(
            codes, value, bad, start.to(tl.float32, bitcast=True), E5
        )
        lo = tl.full((B,), 0, tl.int32)
        hi = tl.full((B,), 1 << 19, tl.int32)
        for _ in range(20):
            mid = (lo + hi) >> 1
            w = (start + mid).to(tl.float32, bitcast=True)
            above = _weighted_codes(codes, value, bad, w, E5) > base
            lo = tl.where((lo < hi) & ~above, mid + 1, lo)
            hi = tl.where(above, mid, hi)
        tl.store(TABLE + i, (base << 20) | lo)


_scale_tables = {}
_scale_table_lock = threading.Lock()


def _scale_table(device, dtype):
    key = (device, dtype)
    with _scale_table_lock:
        table = _scale_tables.get(key)
        if table is None and not torch.npu.is_current_stream_capturing():
            table = torch.empty(
                65536, device=torch.device("npu", device), dtype=torch.int32
            )
            _make_scale_table[(40,)](
                table, dtype == torch.float8_e5m2, 256, **_SIMD_OPTIONS
            )
            # Publish the immutable format constants only after the producing
            # stream completes. Later calls can use any stream or capture them.
            torch.npu.current_stream(device).synchronize()
            _scale_tables[key] = table
        return table


@triton.jit
def _fp8_unpermute(
    Y,
    W,
    INV,
    OFF,
    OUT,
    TOKEN_BASE: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    E5: tl.constexpr,
    B: tl.constexpr,
    FLAT: tl.constexpr = False,
):
    if FLAT:
        tile = tl.program_id(0)
        token = (tile // triton.cdiv(H, B)).to(tl.int64)
        col = tile % triton.cdiv(H, B) * B + tl.arange(0, B)
    else:
        token = (TOKEN_BASE + tl.program_id(0)).to(tl.int64)
        col = tl.program_id(1) * B + tl.arange(0, B)
    width: tl.constexpr = H // 16 * 16
    if EP:
        valid_rows = tl.load(OFF + L)
    else:
        valid_rows = ROWS
    acc = tl.full((B,), 0, tl.float32)
    nan_code = tl.full((B,), 0, tl.int32)
    for j in tl.static_range(K):
        route = token * K + j
        row = tl.load(INV + route).to(tl.int64)
        valid = (row >= 0) & (row < valid_rows) & (row < ROWS)
        weight = tl.load(W + route, valid, other=0)
        value = tl.load(Y + row * width + col, valid & (col < width), other=0)
        input_nan = (value & 127) > 124 if E5 else (value & 127) == 127
        weight_bits = weight.to(tl.int32, bitcast=True)
        weight_nan = ((weight_bits & 0x7F800000) == 0x7F800000) & (
            (weight_bits & 0x007FFFFF) != 0
        )
        route_code = tl.where(
            input_nan,
            value.to(tl.int32) | 127,
            tl.where(weight_nan, 127 | ((weight_bits >> 24) & 128), 0),
        )
        nan_code = _first_fp8_nan(nan_code, tl.where(valid, route_code, 0), acc)
        decoded = tl.where(input_nan, 0.0, _decode_fp8(value, E5))
        safe_weight = tl.where(weight_nan, 0.0, weight)
        updated = _fma_rounded(decoded, safe_weight, acc)
        acc = tl.where(valid, updated, acc)
    # The CPU/native reduction starts from +0; summing a -0 route stays +0.
    acc = tl.where(acc == 0.0, 0.0, acc)
    encoded = tl.where(nan_code != 0, nan_code.to(tl.uint8), _encode_fp8(acc, E5))
    if K == 1:
        magnitude = weight_bits & 0x7FFFFFFF
        invalid = ((value & 127) == 0) & (magnitude == 0x7F800000)
        if E5:
            invalid = invalid | (((value & 127) == 124) & (magnitude == 0))
        encoded = tl.where(valid & invalid, 127, encoded).to(tl.uint8)
        # The unit-weight route is an exact byte conversion. This also keeps
        # signed NaN bits on 910B, whose FP32 path canonicalizes them.
        bits = value.to(tl.int32)
        direct = tl.where((bits & 127) == 0, 0, bits)
        direct = tl.where(input_nan, 127 | (bits & 128), direct)
        if E5:
            direct = tl.where((bits & 127) == 124, (bits & 128) | 123, direct)
        encoded = tl.where(valid & (weight == 1.0), direct.to(tl.uint8), encoded)
    tl.store(OUT + token * H + col, encoded, col < width)


@triton.jit
def _compensated_fma(value, weight, acc):
    # FP8 and UINT8 inputs have few significand bits. Split the FP32 weight so the
    # product residual and sum residual can round like a fused FP32 FMA.
    # Each part has <= 12 significant bits, so multiplication by an 8-bit
    # integer or a 4-bit FP8 significand is exact within the FP32 range.
    high = (weight.to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
    low = weight - high
    product = value * weight
    product_error = (value * high - product) + value * low
    summed = product + acc
    back = summed - product
    sum_error = (product - (summed - back)) + (acc - back)
    corrected = summed + (product_error + sum_error)
    return corrected, summed


@triton.jit
def _fma_rounded(value, weight, acc):
    corrected, summed = _compensated_fma(value, weight, acc)
    ordinary = tl.fma(weight, value, acc)
    return tl.where(tl.abs(summed) < float("inf"), corrected, ordinary)


@triton.jit
def _uint8_cast(acc):
    # CUDA truncates/saturates to u32, then narrows to u8. Every FP32 number
    # in [2**31, 2**32) has a zero low byte.
    safe = tl.where((acc >= 2147483648.0) | (acc != acc), 0.0, tl.maximum(acc, 0.0))
    return tl.where(acc >= 4294967296.0, 255, safe.to(tl.int32) & 255).to(tl.uint8)


@triton.jit
def _uint8_unpermute(
    Y,
    W,
    INV,
    OFF,
    OUT,
    TOKEN_BASE: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    B: tl.constexpr,
):
    token = (TOKEN_BASE + tl.program_id(0)).to(tl.int64)
    col = tl.program_id(1) * B + tl.arange(0, B)
    width: tl.constexpr = H // 16 * 16
    if EP:
        valid_rows = tl.load(OFF + L)
    else:
        valid_rows = ROWS
    acc = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(K):
        route = token * K + j
        row = tl.load(INV + route).to(tl.int64)
        valid = (row >= 0) & (row < valid_rows) & (row < ROWS)
        weight = tl.load(W + route, valid, other=0)
        value = tl.load(Y + row * width + col, valid & (col < width), other=0)
        acc = tl.where(valid, _fma_rounded(value.to(tl.float32), weight, acc), acc)
    tl.store(OUT + token * H + col, _uint8_cast(acc), col < width)


@triton.jit
def _float_pair(Y, indices, weights, t, col, limit, H: tl.constexpr):
    first = al.get_element(indices, (t * 2,))
    second = al.get_element(indices, (t * 2 + 1,))
    w0 = al.get_element(weights, (t * 2,))
    w1 = al.get_element(weights, (t * 2 + 1,))
    live0 = (first >= 0) & (first < limit)
    live1 = (second >= 0) & (second < limit)
    acc = tl.full(col.shape, 0.0, tl.float32)
    if live0 and live1:
        x0 = tl.load(Y + first * H + col, col < H, other=0)
        x1 = tl.load(Y + second * H + col, col < H, other=0)
        acc = tl.fma(x0.to(tl.float32), w0, acc)
        acc = tl.fma(x1.to(tl.float32), w1, acc)
    else:
        if live0:
            x0 = tl.load(Y + first * H + col, col < H, other=0)
            acc = tl.fma(x0.to(tl.float32), w0, acc)
        if live1:
            x1 = tl.load(Y + second * H + col, col < H, other=0)
            acc = tl.fma(x1.to(tl.float32), w1, acc)
    return acc


@triton.jit
def _rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    META: tl.constexpr,
):
    # Each core fetches the routes for a group of tokens in one DMA. Fetch
    # activations as contiguous vectors even when the rows are permuted.
    tiles: tl.constexpr = triton.cdiv(H, B)
    lane = tl.arange(0, B)
    limit = ROWS
    if EP:
        limit = tl.maximum(0, tl.minimum(tl.load(OFF + L), ROWS)).to(tl.int32)
    for job in range(tl.program_id(0), triton.cdiv(N, T) * tiles, tl.num_programs(0)):
        base = (job // tiles) * T
        col = (job % tiles) * B + lane
        meta = tl.arange(0, META)
        pos = base * K + meta
        indices = tl.load(INV + pos, (pos < N * K) & (meta < T * K), other=-1)
        weights = tl.load(W + pos, (pos < N * K) & (meta < T * K), other=0.0)
        for t in range(T if N % T == 0 else tl.minimum(T, N - base)):
            acc = tl.full((B,), 0.0, tl.float32)
            if K == 1 and FMT == 3:
                row = al.get_element(indices, (t,))
                wt = al.get_element(weights, (t,))
                result = tl.full((B,), 0, tl.uint8)
                if row >= 0 and row < limit:
                    raw = tl.load(Y + row * H + col, col < H, other=0)
                    product = raw.to(tl.float32) * wt
                    if wt >= 0.0 and wt <= 1.0:
                        result = product.to(tl.int32).to(tl.uint8)
                    else:
                        result = _uint8_cast(product)
            elif K == 2 and FMT == 0:
                acc = _float_pair(Y, indices, weights, t, col, limit, H)
            else:
                for j in tl.static_range(K):
                    row = al.get_element(indices, (t * K + j,))
                    wt = al.get_element(weights, (t * K + j,))
                    if row >= 0 and row < limit:
                        value = tl.load(Y + row * H + col, col < H, other=0)
                        if FMT == 3 and j != 0:
                            acc = _fma_rounded(value.to(tl.float32), wt, acc)
                        else:
                            acc = tl.fma(value.to(tl.float32), wt, acc)
            if K != 1 or FMT != 3:
                result = _uint8_cast(acc) if FMT == 3 else acc
            tl.store(OUT + (base + t) * H + col, result, col < H)


@triton.jit
def _store_split_row(dest, row, B: tl.constexpr):
    # B = 7 * 2**p. Store three aligned vectors without padding the row.
    unit: tl.constexpr = B // 7
    tl.store(
        dest + tl.arange(0, 4 * unit), al.extract_slice(row, (0,), (4 * unit,), (1,))
    )
    tl.store(
        dest + 4 * unit + tl.arange(0, 2 * unit),
        al.extract_slice(row, (4 * unit,), (2 * unit,), (1,)),
    )
    tl.store(
        dest + 6 * unit + tl.arange(0, unit),
        al.extract_slice(row, (6 * unit,), (unit,), (1,)),
    )


@triton.jit
def _split_uint8_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    META: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(H, B)
    gather: tl.constexpr = (B & (B - 1)) != 0
    # Replay unusual weights in smaller stripes to fit in the 910B UB.
    exact_width: tl.constexpr = 256 if gather else B
    lanes = tl.arange(0, triton.next_power_of_2(B))
    meta = tl.arange(0, META)
    for job in range(tl.program_id(0), triton.cdiv(N, T) * tiles, tl.num_programs(0)):
        base = job // tiles * T
        start = job % tiles * B
        col = start + lanes
        pos = base * K + meta
        active = (pos < N * K) & (meta < T * K)
        ids = tl.load(INV + pos, active, other=0)
        weights = tl.load(W + pos, active, other=0.0)
        live = (ids >= 0) & (ids < ROWS)
        values = tl.where(live, weights, 0.0)

        # Split each weight into a multiple of unit and a multiple of unit/8192.
        # Both partial sums are exact in FP32: K <= 8, x <= 255, and each
        # weight part has at most 13 bits. Rounding the combined sum can add
        # at most half a unit per route to the low part, which still fits.
        peak = tl.max(values, 0)
        exponent = tl.maximum(peak.to(tl.int32, bitcast=True) & 0x7F800000, 0x2F800000)
        unit_bits = exponent - (12 << 23)
        unit = unit_bits.to(tl.float32, bitcast=True)
        inv_unit = (0x7F000000 - unit_bits).to(tl.float32, bitcast=True)
        scaled = values * (inv_unit * 8192.0)
        raw = values.to(tl.int32, bitcast=True)
        in_range = (raw == 0) | ((raw >= 0x23000000) & (values <= 1024.0))
        on_grid = scaled == scaled.to(tl.int32).to(tl.float32)
        if gather:
            in_range = in_range & live
        fits = tl.min((in_range & on_grid).to(tl.int32), 0)

        for t in range(T if N % T == 0 else tl.minimum(T, N - base)):
            dest = OUT + (base + t) * H + start
            if fits:
                if gather:
                    routes = al.extract_slice(ids, (t * K,), (K,), (1,))
                    if B != 7168:
                        data = al.index_select_simd(
                            Y, 0, routes, [ROWS, H], [-1, start], [-1, B]
                        )
                high = tl.full((B,), 0.0, tl.float32)
                low = tl.full((B,), 0.0, tl.float32)
                acc = high
                for j in tl.static_range(K):
                    w = al.get_element(weights, (t * K + j,))
                    if B == 7168:
                        # Stream a whole expert row at a time. Keeping all
                        # eight in UB would leave less room for the FP32 sums.
                        route = al.extract_slice(routes, (j,), (1,), (1,))
                        data = al.index_select_simd(
                            Y, 0, route, [ROWS, H], [-1, start], [-1, B]
                        )
                        x = tl.reshape(data, (B,))
                    elif gather:
                        x = tl.reshape(
                            al.extract_slice(data, (j, 0), (1, B), (1, 1)), (B,)
                        )
                    else:
                        rid = al.get_element(ids, (t * K + j,))
                        valid = (rid >= 0) & (rid < ROWS)
                        w = tl.where(valid, w, 0.0)
                        row = tl.where(valid, rid, 0)
                        x = tl.load(Y + row * H + col, col < H, other=0)
                    wh = (w * inv_unit).to(tl.int32).to(tl.float32) * unit
                    high = tl.fma(x.to(tl.float32), wh, high)
                    low = tl.fma(x.to(tl.float32), w - wh, low)
                    acc = high + low
                    # Carry CUDA's rounded FP32 result into the next route.
                    low = acc - high
                result = acc.to(tl.int32).to(tl.uint8)
                if gather:
                    _store_split_row(dest, result, B)
                else:
                    tl.store(dest + lanes, result, col < H)
            else:
                for part in range(B // exact_width):
                    offset = part * exact_width + tl.arange(0, exact_width)
                    cols = start + offset
                    exact = tl.full((exact_width,), 0.0, tl.float32)
                    for slot in range(K):
                        rid = al.get_element(ids, (t * K + slot,))
                        if rid >= 0 and rid < ROWS:
                            w = al.get_element(weights, (t * K + slot,))
                            x = tl.load(Y + rid * H + cols, cols < H, other=0)
                            exact = _fma_rounded(x.to(tl.float32), w, exact)
                    tl.store(dest + offset, _uint8_cast(exact), cols < H)


@triton.jit
def _wide_uint8_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    META: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(H, B)
    gather: tl.constexpr = (B & (B - 1)) != 0
    # Replay unusual weights in smaller stripes to fit in the 910B UB.
    exact_width: tl.constexpr = 256 if gather else B
    meta = tl.arange(0, META)
    for job in range(tl.program_id(0), triton.cdiv(N, T) * tiles, tl.num_programs(0)):
        base = job // tiles * T
        start = job % tiles * B
        pos = base * K + meta
        active = (pos < N * K) & (meta < T * K)
        ids = tl.load(INV + pos, active, other=0)
        weights = tl.load(W + pos, active, other=0.0)
        live = (ids >= 0) & (ids < ROWS)
        values = tl.where(live, weights, 0.0)

        # Split each weight into a multiple of unit and a multiple of unit/8192.
        # Both partial sums are exact in FP32: K <= 8, x <= 255, and each
        # weight part has at most 13 bits. Rounding the combined sum can add
        # at most half a unit per route to the low part, which still fits.
        peak = tl.max(values, 0)
        exponent = tl.maximum(peak.to(tl.int32, bitcast=True) & 0x7F800000, 0x2F800000)
        unit_bits = exponent - (12 << 23)
        unit = unit_bits.to(tl.float32, bitcast=True)
        inv_unit = (0x7F000000 - unit_bits).to(tl.float32, bitcast=True)
        scaled = values * (inv_unit * 8192.0)
        raw = values.to(tl.int32, bitcast=True)
        in_range = (raw == 0) | ((raw >= 0x23000000) & (values <= 1024.0))
        on_grid = scaled == scaled.to(tl.int32).to(tl.float32)
        if gather:
            in_range = in_range & live
        fits = tl.min((in_range & on_grid).to(tl.int32), 0)

        high_weights = (values * inv_unit).to(tl.int32).to(tl.float32) * unit
        low_weights = values - high_weights
        for t in range(T if N % T == 0 else tl.minimum(T, N - base)):
            dest = OUT + (base + t) * H + start
            if fits:
                routes = al.extract_slice(ids, (t * K,), (K,), (1,))
                high = tl.full((B,), 0.0, tl.float32)
                low = tl.full((B,), 0.0, tl.float32)
                acc = high
                for group in tl.static_range(K // 4):
                    fetched = ()
                    for j in tl.static_range(4):
                        route = al.extract_slice(routes, (group * 4 + j,), (1,), (1,))
                        data = al.index_select_simd(
                            Y, 0, route, [ROWS, H], [-1, start], [-1, B]
                        )
                        fetched += (tl.reshape(data, (B,)),)
                    for j in tl.static_range(4):
                        slot = t * K + 4 * group + j
                        x = fetched[j].to(tl.float32)
                        wh = al.get_element(high_weights, (slot,))
                        wl = al.get_element(low_weights, (slot,))
                        if group == 0 and j == 0:
                            high = x * wh
                            acc = x * al.get_element(weights, (slot,))
                        else:
                            high = tl.fma(x, wh, high)
                            low = tl.fma(x, wl, low)
                            acc = high + low
                        low = acc - high
                _store_split_row(dest, acc.to(tl.int32).to(tl.uint8), B)
            else:
                for part in range(B // exact_width):
                    offset = part * exact_width + tl.arange(0, exact_width)
                    cols = start + offset
                    exact = tl.full((exact_width,), 0.0, tl.float32)
                    for slot in range(K):
                        rid = al.get_element(ids, (t * K + slot,))
                        if rid >= 0 and rid < ROWS:
                            w = al.get_element(weights, (t * K + slot,))
                            x = tl.load(Y + rid * H + cols, cols < H, other=0)
                            exact = _fma_rounded(x.to(tl.float32), w, exact)
                    tl.store(dest + offset, _uint8_cast(exact), cols < H)


@triton.jit
def _first_local_slot(mask):
    # K <= 8, so the isolated bit converts to an exact power of two in FP32.
    bit = (mask & -mask).to(tl.float32)
    return (bit.to(tl.int32, bitcast=True) >> 23) - 127


@triton.jit
def _uint8_ep_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    META: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(H, B)
    limit = tl.maximum(0, tl.minimum(tl.load(OFF + L), ROWS)).to(tl.int32)
    for job in range(tl.program_id(0), triton.cdiv(N, T) * tiles, tl.num_programs(0)):
        base = job // tiles * T
        col = job % tiles * B + tl.arange(0, B)
        pos = tl.arange(0, META)
        live = (pos < T * K) & (base * K + pos < N * K)
        ids = tl.load(INV + base * K + pos, live, other=-1)
        weights = tl.load(W + base * K + pos, live, other=0.0)
        local_values = tl.where((ids >= 0) & (ids < limit), weights, 0.0)

        # Split each local weight once per group. The same bounded dyadic
        # grid as _split_uint8_rows keeps the two FP32 partial sums exact.
        peak = tl.max(local_values, 0)
        exponent = tl.maximum(peak.to(tl.int32, bitcast=True) & 0x7F800000, 0x2F800000)
        unit_bits = exponent - (12 << 23)
        unit = unit_bits.to(tl.float32, bitcast=True)
        inv_unit = (0x7F000000 - unit_bits).to(tl.float32, bitcast=True)
        scaled = local_values * (inv_unit * 8192.0)
        bits = local_values.to(tl.int32, bitcast=True)
        bounded = (bits == 0) | ((bits >= 0x23000000) & (local_values <= 1024.0))
        on_grid = scaled == scaled.to(tl.int32).to(tl.float32)
        fits = tl.min((bounded & on_grid).to(tl.int32), 0)
        high_weights = (local_values * inv_unit).to(tl.int32).to(tl.float32) * unit
        low_weights = local_values - high_weights

        for t in range(tl.minimum(T, N - base)):
            remaining = 0
            for j in tl.static_range(K):
                candidate = al.get_element(ids, (t * K + j,))
                valid = (candidate >= 0) & (candidate < limit)
                remaining |= valid.to(tl.int32) << j
            result = tl.full((B,), 0, tl.uint8)
            if remaining != 0:
                first = _first_local_slot(remaining)
                row = al.get_element(ids, (t * K + first,))
                weight = al.get_element(weights, (t * K + first,))
                x = tl.load(Y + row * H + col, col < H, other=0).to(tl.float32)
                acc = x * weight
                remaining &= remaining - 1
                if fits:
                    if remaining != 0:
                        high = x * al.get_element(high_weights, (t * K + first,))
                        low = acc - high
                        while remaining != 0:
                            slot = _first_local_slot(remaining)
                            row = al.get_element(ids, (t * K + slot,))
                            x = tl.load(Y + row * H + col, col < H, other=0).to(
                                tl.float32
                            )
                            wh = al.get_element(high_weights, (t * K + slot,))
                            wl = al.get_element(low_weights, (t * K + slot,))
                            high = tl.fma(x, wh, high)
                            low = tl.fma(x, wl, low)
                            acc = high + low
                            low = acc - high
                            remaining &= remaining - 1
                    result = acc.to(tl.int32).to(tl.uint8)
                else:
                    while remaining != 0:
                        slot = _first_local_slot(remaining)
                        row = al.get_element(ids, (t * K + slot,))
                        x = tl.load(Y + row * H + col, col < H, other=0).to(tl.float32)
                        weight = al.get_element(weights, (t * K + slot,))
                        acc = _fma_rounded(x, weight, acc)
                        remaining &= remaining - 1
                    result = _uint8_cast(acc)
            tl.store(OUT + (base + t) * H + col, result, col < H)


@triton.jit
def _fp8_term(raw, weight, E5: tl.constexpr):
    value, bad = _fp8_fields(raw, E5)
    wb = weight.to(tl.int32, bitcast=True)
    weight_nan = (wb & 0x7FFFFFFF) > 0x7F800000
    negative = tl.where(bad, (raw & 128) != 0, wb < 0)
    # An explicit negative NaN has a distinct payload. Arithmetic invalid
    # operations on the 910B produce the default quiet NaN. Input NaNs take
    # precedence over a NaN weight in the CPU PyTorch multiplication.
    return value, bad | weight_nan, tl.where(negative, -1, 0x7FC00000)


@triton.jit
def _fp8_initial(raw, weight, E5: tl.constexpr):
    value, bad, tag = _fp8_term(raw, weight, E5)
    return tl.where(bad, tag, (value * weight).to(tl.int32, bitcast=True))


@triton.jit
def _fp8_accumulate(state, raw, weight, E5: tl.constexpr):
    value, bad, tag = _fp8_term(raw, weight, E5)
    summed = _fma_rounded(value, weight, state.to(tl.float32, bitcast=True))
    next_state = tl.where(bad, tag, summed.to(tl.int32, bitcast=True))
    return tl.where((state & 0x7FFFFFFF) > 0x7F800000, state, next_state)


@triton.jit
def _fp8_from_state(state, E5: tl.constexpr):
    acc = state.to(tl.float32, bitcast=True)
    encoded = _encode_fp8(tl.where(acc == 0.0, 0.0, acc), E5)
    return tl.where(state == -1, 255, encoded).to(tl.uint8)


@triton.jit
def _fp8_numeric(raw, E5: tl.constexpr):
    value, bad = _fp8_fields(raw, E5)
    if E5:
        return value
    return tl.where(bad, float("nan"), value)


@triton.jit
def _fp8_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    META: tl.constexpr,
    SCALE_TABLE: tl.constexpr = False,
):
    tiles: tl.constexpr = triton.cdiv(H, B)
    e5: tl.constexpr = FMT == 2
    check_single: tl.constexpr = EP and B >= 1024
    codes = tl.arange(0, 256)
    bad_code = (codes & 127) > 124 if e5 else (codes & 127) == 127
    decoded = tl.where(bad_code, 0.0, _decode_fp8(codes, e5))
    limit = ROWS
    if EP:
        limit = tl.maximum(0, tl.minimum(tl.load(OFF + L), ROWS)).to(tl.int32)
    for job in range(tl.program_id(0), triton.cdiv(N, T) * tiles, tl.num_programs(0)):
        base = job // tiles * T
        col = job % tiles * B + tl.arange(0, B)
        pos = tl.arange(0, META)
        index = base * K + pos
        live = (index < N * K) & (pos < T * K)
        ids = tl.load(INV + index, live, other=-1)
        weights = tl.load(W + index, live, other=0.0)
        for t in range(T if N % T == 0 else tl.minimum(T, N - base)):
            if K == 1:
                row = al.get_element(ids, (t,))
                wt = al.get_element(weights, (t,))
                result = tl.full((B,), 0, tl.uint8)
                if row >= 0 and row < limit:
                    value = tl.load(Y + row * H + col, col < H, other=0)
                    if SCALE_TABLE:
                        # Without EP, the fourth launch argument can carry the
                        # immutable scale table. Inputs and weights remain live.
                        bits = wt.to(tl.int32, bitcast=True)
                        if (bits >= 0x3B800000) & (bits < 0x43800000):
                            bucket = (bits >> 19) - (119 << 4)
                            word = tl.load(OFF + bucket * 256 + codes)
                            above = (bits & 0x7FFFF) >= (word & 0xFFFFF)
                            lookup = (word >> 20) + above.to(tl.int32)
                        else:
                            lookup = _weighted_codes(codes, decoded, bad_code, wt, e5)
                    else:
                        lookup = _weighted_codes(codes, decoded, bad_code, wt, e5)
                    result = tl.gather(lookup.to(tl.int8), value.to(tl.int32), 0).to(
                        tl.uint8
                    )
            elif K == 2:
                row0 = al.get_element(ids, (t * 2,))
                row1 = al.get_element(ids, (t * 2 + 1,))
                w0 = al.get_element(weights, (t * 2,))
                w1 = al.get_element(weights, (t * 2 + 1,))
                live0 = (row0 >= 0) & (row0 < limit)
                live1 = (row1 >= 0) & (row1 < limit)
                raw0 = tl.load(Y + tl.where(live0, row0, 0) * H + col, col < H, other=0)
                raw1 = tl.load(Y + tl.where(live1, row1, 0) * H + col, col < H, other=0)
                acc = tl.full((B,), 0.0, tl.float32)
                if live0:
                    acc = _fp8_numeric(raw0, e5) * w0
                if live1:
                    acc, _ = _compensated_fma(_fp8_numeric(raw1, e5), w1, acc)
                # A nonfinite intermediate stays nonfinite in the compensated
                # sum. Replay these tiles to recover the first NaN's sign or
                # the saturating infinity result, including skipped routes.
                magnitude = acc.to(tl.int32, bitcast=True) & 0x7FFFFFFF
                if tl.max((magnitude >= 0x7F800000).to(tl.int32), 0):
                    state = tl.where(live0, _fp8_initial(raw0, w0, e5), 0)
                    state = tl.where(live1, _fp8_accumulate(state, raw1, w1, e5), state)
                    result = _fp8_from_state(state, e5)
                else:
                    result = _encode_fp8(tl.where(acc == 0.0, 0.0, acc), e5)
            else:
                # Start with the first local expert. A single product suffices
                # there, and an all-remote token produces a zero row.
                first = K
                last = -1 if check_single else K - 1
                for j in tl.static_range(K):
                    row = al.get_element(ids, (t * K + j,))
                    local_row = (row >= 0) & (row < limit)
                    first = tl.minimum(first, tl.where(local_row, j, K))
                    if check_single:
                        last = tl.maximum(last, tl.where(local_row, j, -1))
                result = tl.full((B,), 0, tl.uint8)
                if first < K:
                    row = al.get_element(ids, (t * K + first,))
                    weight = al.get_element(weights, (t * K + first,))
                    raw = tl.load(Y + row * H + col, col < H, other=0)
                    if check_single and first == last:
                        # Each byte has only 256 possible weighted results.
                        lookup = _weighted_codes(codes, decoded, bad_code, weight, e5)
                        result = tl.gather(lookup.to(tl.int8), raw.to(tl.int32), 0).to(
                            tl.uint8
                        )
                    else:
                        state = _fp8_initial(raw, weight, e5)
                        for slot in range(first + 1, last + 1):
                            row = al.get_element(ids, (t * K + slot,))
                            if row >= 0 and row < limit:
                                weight = al.get_element(weights, (t * K + slot,))
                                raw = tl.load(Y + row * H + col, col < H, other=0)
                                state = _fp8_accumulate(state, raw, weight, e5)
                        result = _fp8_from_state(state, e5)
            tl.store(OUT + (base + t) * H + col, result, col < H)


@triton.jit
def _bounded_fp8_weight(weight):
    magnitude = weight.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    return (magnitude == 0) | ((magnitude >= 0x2F800000) & (magnitude <= 0x4F800000))


@triton.jit
def _fp8_ep_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    META: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(H, B)
    e5: tl.constexpr = FMT == 2
    codes = tl.arange(0, 256)
    bad_code = (codes & 127) > 124 if e5 else (codes & 127) == 127
    decoded = tl.where(bad_code, 0.0, _decode_fp8(codes, e5))
    limit = tl.maximum(0, tl.minimum(tl.load(OFF + L), ROWS)).to(tl.int32)
    for job in range(tl.program_id(0), triton.cdiv(N, T) * tiles, tl.num_programs(0)):
        base = job // tiles * T
        col = job % tiles * B + tl.arange(0, B)
        pos = tl.arange(0, META)
        index = base * K + pos
        live = (index < N * K) & (pos < T * K)
        ids = tl.load(INV + index, live, other=-1)
        weights = tl.load(W + index, live, other=0.0)
        for t in range(T if N % T == 0 else tl.minimum(T, N - base)):
            mask = 0
            for j in tl.static_range(K):
                row = al.get_element(ids, (t * K + j,))
                mask |= ((row >= 0) & (row < limit)).to(tl.int32) << j
            result = tl.full((B,), 0, tl.uint8)
            if mask != 0:
                first = _first_local_slot(mask)
                tail = mask & (mask - 1)
                third_onward = tail & (tail - 1)
                row = al.get_element(ids, (t * K + first,))
                weight = al.get_element(weights, (t * K + first,))
                raw = tl.load(Y + row * H + col, col < H, other=0)
                if tail == 0:
                    # Each byte has only 256 possible weighted results.
                    lookup = _weighted_codes(codes, decoded, bad_code, weight, e5)
                    result = tl.gather(lookup.to(tl.int8), raw.to(tl.int32), 0).to(
                        tl.uint8
                    )
                elif third_onward == 0:
                    last = _first_local_slot(tail)
                    row1 = al.get_element(ids, (t * K + last,))
                    w1 = al.get_element(weights, (t * K + last,))
                    raw1 = tl.load(Y + row1 * H + col, col < H, other=0)
                    acc = _fp8_numeric(raw, e5) * weight
                    acc, _ = _compensated_fma(_fp8_numeric(raw1, e5), w1, acc)
                    magnitude = acc.to(tl.int32, bitcast=True) & 0x7FFFFFFF
                    if tl.max((magnitude >= 0x7F800000).to(tl.int32), 0):
                        state = _fp8_initial(raw, weight, e5)
                        result = _fp8_from_state(
                            _fp8_accumulate(state, raw1, w1, e5), e5
                        )
                    else:
                        result = _encode_fp8(tl.where(acc == 0.0, 0.0, acc), e5)
                elif (third_onward & (third_onward - 1)) == 0:
                    # Fetch the other two local rows together, then accumulate
                    # in route order. Replay exceptional values to preserve NaN signs.
                    middle = _first_local_slot(tail)
                    last = _first_local_slot(third_onward)
                    row1 = al.get_element(ids, (t * K + middle,))
                    row2 = al.get_element(ids, (t * K + last,))
                    w1 = al.get_element(weights, (t * K + middle,))
                    w2 = al.get_element(weights, (t * K + last,))
                    raw1 = tl.load(Y + row1 * H + col, col < H, other=0)
                    raw2 = tl.load(Y + row2 * H + col, col < H, other=0)
                    if (
                        _bounded_fp8_weight(weight)
                        and _bounded_fp8_weight(w1)
                        and _bounded_fp8_weight(w2)
                    ):
                        acc = _fp8_numeric(raw, e5) * weight
                        acc, _ = _compensated_fma(_fp8_numeric(raw1, e5), w1, acc)
                        acc, _ = _compensated_fma(_fp8_numeric(raw2, e5), w2, acc)
                        magnitude = acc.to(tl.int32, bitcast=True) & 0x7FFFFFFF
                        replay = tl.max(magnitude, 0) >= 0x7F800000
                    else:
                        acc = tl.full((B,), 0.0, tl.float32)
                        replay = tl.full((), True, tl.int1)
                    if replay:
                        state = _fp8_initial(raw, weight, e5)
                        state = _fp8_accumulate(state, raw1, w1, e5)
                        state = _fp8_accumulate(state, raw2, w2, e5)
                        result = _fp8_from_state(state, e5)
                    else:
                        result = _encode_fp8(tl.where(acc == 0.0, 0.0, acc), e5)
                else:
                    state = _fp8_initial(raw, weight, e5)
                    for slot in range(first + 1, K):
                        row = al.get_element(ids, (t * K + slot,))
                        if row >= 0 and row < limit:
                            weight = al.get_element(weights, (t * K + slot,))
                            raw = tl.load(Y + row * H + col, col < H, other=0)
                            state = _fp8_accumulate(state, raw, weight, e5)
                    result = _fp8_from_state(state, e5)
            tl.store(OUT + (base + t) * H + col, result, col < H)


@triton.jit
def _fp8_ep_e4_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    META: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(H, B)
    e5: tl.constexpr = False
    codes = tl.arange(0, 256)
    bad_code = (codes & 127) == 127
    decoded = tl.where(bad_code, 0.0, _decode_fp8(codes, e5))
    limit = tl.maximum(0, tl.minimum(tl.load(OFF + L), ROWS)).to(tl.int32)
    for job in range(tl.program_id(0), triton.cdiv(N, T) * tiles, tl.num_programs(0)):
        base = job // tiles * T
        col = job % tiles * B + tl.arange(0, B)
        pos = tl.arange(0, META)
        index = base * K + pos
        live = (index < N * K) & (pos < T * K)
        ids = tl.load(INV + index, live, other=-1)
        weights = tl.load(W + index, live, other=0.0)
        valid = (ids >= 0) & (ids < limit)
        mag = weights.to(tl.int32, bitcast=True) & 0x7FFFFFFF
        # Only local weights contribute. Within these bounds all finite E4M3
        # products and FP32 rounding residuals are representable.
        ordinary = (mag == 0) | ((mag >= 0x2F800000) & (mag <= 0x4F800000))
        bounded = tl.min((~valid | ordinary).to(tl.int32), 0)
        slots = valid.to(tl.int32)
        for t in range(T if N % T == 0 else tl.minimum(T, N - base)):
            mask = 0
            for j in tl.static_range(K):
                local_slot = al.get_element(slots, (t * K + j,))
                mask |= local_slot << j
            result = tl.full((B,), 0, tl.uint8)
            if mask != 0:
                first = _first_local_slot(mask)
                row = al.get_element(ids, (t * K + first,))
                w0 = al.get_element(weights, (t * K + first,))
                r0 = tl.load(Y + row * H + col, col < H, other=0)
                tail = mask & (mask - 1)
                if tail == 0:
                    lookup = _weighted_codes(codes, decoded, bad_code, w0, e5)
                    result = tl.gather(lookup.to(tl.int8), r0.to(tl.int32), 0).to(
                        tl.uint8
                    )
                else:
                    replay = 1
                    if bounded:
                        peak_code = r0 & 127
                        acc = _fp8_fields(r0, e5)[0] * w0
                        rest = tail
                        while rest != 0:
                            slot = _first_local_slot(rest)
                            row = al.get_element(ids, (t * K + slot,))
                            weight = al.get_element(weights, (t * K + slot,))
                            raw = tl.load(Y + row * H + col, col < H, other=0)
                            peak_code = tl.maximum(peak_code, raw & 127)
                            acc, _ = _compensated_fma(
                                _fp8_fields(raw, e5)[0], weight, acc
                            )
                            rest &= rest - 1
                        if tl.max(peak_code.to(tl.int32), 0) < 127:
                            result = _encode_fp8(tl.where(acc == 0.0, 0.0, acc), e5)
                            replay = 0
                    if replay:
                        # Preserve route order and NaN signs on exceptional rows.
                        state = tl.full((B,), 0, tl.int32)
                        for slot in range(K):
                            row = al.get_element(ids, (t * K + slot,))
                            if row >= 0 and row < limit:
                                weight = al.get_element(weights, (t * K + slot,))
                                raw = tl.load(Y + row * H + col, col < H, other=0)
                                state = _fp8_accumulate(state, raw, weight, e5)
                        result = _fp8_from_state(state, e5)
            tl.store(OUT + (base + t) * H + col, result, col < H)


@triton.jit
def _encode_finite_e4_scaled(value):
    # The bit expansion yields value / 256, so its minimum normal exponent
    # matches FP16. Encode on that scale and canonicalize exact zeros.
    bits = tl.minimum(tl.abs(value), 1.75).to(tl.int32, bitcast=True)
    exponent = tl.maximum(bits & 0x7F800000, 113 << 23)
    bias = (exponent + (20 << 23)).to(tl.float32, bitcast=True)
    rounded = bits.to(tl.float32, bitcast=True) + bias
    code = ((exponent - (113 << 23)) >> 20) + (rounded.to(tl.int32, bitcast=True) & 31)
    return (code | ((value < 0.0).to(tl.int32) << 7)).to(tl.uint8)


@triton.jit
def _fp8_dense_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    META: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(H, B)
    e5: tl.constexpr = FMT == 2
    for job in range(tl.program_id(0), triton.cdiv(N, T) * tiles, tl.num_programs(0)):
        base = job // tiles * T
        col = job % tiles * B + tl.arange(0, B)
        pos = tl.arange(0, META)
        live = (pos < T * K) & (base * K + pos < N * K)
        ids = tl.load(INV + base * K + pos, live, other=0)
        weights = tl.load(W + base * K + pos, live, other=0.0)
        # Bound nonzero weights to [2**-32, 2**32]. Products, their rounding
        # residuals, and partial sums then fit in the normal FP32 range.
        magnitude = weights.to(tl.int32, bitcast=True) & 0x7FFFFFFF
        ordinary = (magnitude == 0) | (
            (magnitude >= 0x2F800000) & (magnitude <= 0x4F800000)
        )
        all_local = tl.min(((ids >= 0) & (ids < ROWS) & ordinary).to(tl.int32), 0)
        for t in range(T if N % T == 0 else tl.minimum(T, N - base)):
            result = tl.full((B,), 0, tl.uint8)
            replay = 1
            if all_local:
                acc = tl.full((B,), 0.0, tl.float32)
                largest_code = tl.full((B,), 0, tl.uint8)
                for j in tl.static_range(K):
                    row = al.get_element(ids, (t * K + j,))
                    weight = al.get_element(weights, (t * K + j,))
                    raw = tl.load(Y + row * H + col, col < H, other=0)
                    absolute = raw & 127
                    if not e5 or K != 2:
                        largest_code = tl.maximum(largest_code, absolute)
                    if e5:
                        half = raw.to(tl.uint16) << 8
                    else:
                        half = (absolute.to(tl.uint16) << 7) | (
                            (raw.to(tl.uint16) & 128) << 8
                        )
                    value = half.to(tl.float16, bitcast=True).to(tl.float32)
                    if j == 0:
                        acc = value * weight
                    elif not e5 and K == 2:
                        # With at most 20 weight bits and four activation bits,
                        # the FP32 product is exact, including its sign.
                        if (weight.to(tl.int32, bitcast=True) & 15) == 0:
                            acc = tl.fma(value, weight, acc)
                        else:
                            acc, _ = _compensated_fma(value, weight, acc)
                    else:
                        acc, _ = _compensated_fma(value, weight, acc)
                if e5 and K == 2:
                    # The E5M2 expansion preserves infinities and NaNs. A
                    # nonfinite term also makes the compensated sum nonfinite.
                    sum_bits = acc.to(tl.int32, bitcast=True) & 0x7FFFFFFF
                    finite = tl.max(sum_bits, 0) < 0x7F800000
                else:
                    finite = tl.max(largest_code.to(tl.int32), 0) < (124 if e5 else 127)
                if finite:
                    # E4M3's FP16 bit expansion decodes x / 256. Restore the
                    # exact power of two once, after the ordered reduction.
                    if not e5 and K == 2:
                        result = _encode_finite_e4_scaled(acc)
                    else:
                        if not e5:
                            acc = acc * 256.0
                        result = _encode_fp8(tl.where(acc == 0.0, 0.0, acc), e5)
                    replay = 0
            if replay:
                # Exceptional activations need the first NaN's sign. Keep
                # route order and exclude weights from skipped routes.
                state = tl.full((B,), 0, tl.int32)
                for j in range(K):
                    row = al.get_element(ids, (t * K + j,))
                    if row >= 0 and row < ROWS:
                        weight = al.get_element(weights, (t * K + j,))
                        raw = tl.load(Y + row * H + col, col < H, other=0)
                        state = _fp8_accumulate(state, raw, weight, e5)
                result = _fp8_from_state(state, e5)
            tl.store(OUT + (base + t) * H + col, result, col < H)


@triton.jit
def _gather_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    # Gather a group of independent expert rows into UB before starting the
    # ordered reduction. Split the hidden dimension into equal, aligned stripes.
    tiles: tl.constexpr = triton.cdiv(H, B)
    split_store: tl.constexpr = (B & (B - 1)) != 0
    pos = tl.arange(0, triton.next_power_of_2(T * K))
    lane = tl.arange(0, triton.next_power_of_2(B))
    limit = ROWS
    if EP:
        limit = tl.maximum(0, tl.minimum(tl.load(OFF + L), ROWS)).to(tl.int32)
    for job in range(tl.program_id(0), triton.cdiv(N, T) * tiles, tl.num_programs(0)):
        base = (job // tiles) * T
        tile_start = (job % tiles) * B
        start = tl.minimum(tile_start, H - B)
        idx = base * K + pos
        live = (pos < T * K) & (idx < N * K)
        ids = tl.load(INV + idx, live, other=0)
        weights = tl.load(W + idx, live, other=0.0)
        all_local = tl.min(((ids >= 0) & (ids < limit)).to(tl.int32), 0)
        for t in range(T if N % T == 0 else tl.minimum(T, N - base)):
            r = al.extract_slice(ids, (t * K,), (K,), (1,))
            acc = tl.full((B,), 0.0, tl.float32)
            if all_local:
                if B != 7168:
                    data = al.index_select_simd(
                        Y, 0, r, [ROWS, H], [-1, start], [-1, B]
                    )
                for j in tl.static_range(K):
                    if B == 7168:
                        route = al.extract_slice(r, (j,), (1,), (1,))
                        row_data = al.index_select_simd(
                            Y, 0, route, [ROWS, H], [-1, start], [-1, B]
                        )
                        value = tl.reshape(row_data, (B,)).to(tl.float32)
                    else:
                        value = tl.reshape(
                            al.extract_slice(data, (j, 0), (1, B), (1, 1)), (B,)
                        ).to(tl.float32)
                    weight = al.get_element(weights, (t * K + j,))
                    if j == 0:
                        acc = value * weight
                    else:
                        acc = tl.fma(value, weight, acc)
            else:
                for slot in range(K):
                    row = al.get_element(r, (slot,))
                    if row >= 0 and row < limit:
                        if split_store:
                            wide = tl.load(
                                Y + row * H + start + lane, lane < B, other=0
                            )
                            value = al.extract_slice(wide, (0,), (B,), (1,)).to(
                                tl.float32
                            )
                        else:
                            value = tl.load(Y + row * H + start + lane).to(tl.float32)
                        weight = al.get_element(weights, (t * K + slot,))
                        acc = tl.fma(value, weight, acc)
            dest = OUT + (base + t) * H + start
            if split_store:
                _store_split_row(dest, acc, B)
            else:
                tl.store(dest + lane, acc, start + lane >= tile_start)


@triton.jit
def _wide_gather_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    pos = tl.arange(0, triton.next_power_of_2(T * K))
    lane = tl.arange(0, triton.next_power_of_2(B))
    for job in range(tl.program_id(0), triton.cdiv(N, T), tl.num_programs(0)):
        base = job * T
        index = base * K + pos
        live = (pos < T * K) & (index < N * K)
        ids = tl.load(INV + index, live, other=0)
        weights = tl.load(W + index, live, other=0.0)
        # A masked metadata lane supplies a runtime +0 for the first FMA.
        # A literal zero lets the compiler fold it to a signed multiplication.
        tl.static_assert(T * K < triton.next_power_of_2(T * K))
        zero = al.get_element(weights, (T * K,))
        all_local = tl.min(((ids >= 0) & (ids < ROWS)).to(tl.int32), 0)
        for t in range(T if N % T == 0 else tl.minimum(T, N - base)):
            routes = al.extract_slice(ids, (t * K,), (K,), (1,))
            acc = tl.full((B,), 0.0, tl.float32)
            if all_local:
                # Keep four independent row reads in flight before consuming
                # them in route order. All eight rows together exceed the UB.
                for chunk in tl.static_range(K // 4):
                    values = ()
                    for j in tl.static_range(4):
                        route = al.extract_slice(routes, (chunk * 4 + j,), (1,), (1,))
                        data = al.index_select_simd(
                            Y, 0, route, [ROWS, H], [-1, 0], [-1, B]
                        )
                        values += (tl.reshape(data, (B,)),)
                    for j in tl.static_range(4):
                        value = values[j].to(tl.float32)
                        weight = al.get_element(weights, (t * K + chunk * 4 + j,))
                        if chunk == 0 and j == 0:
                            acc = tl.fma(value, weight, zero)
                        else:
                            acc = tl.fma(value, weight, acc)
            else:
                for slot in range(K):
                    row = al.get_element(routes, (slot,))
                    if row >= 0 and row < ROWS:
                        wide = tl.load(Y + row * H + lane, lane < B, other=0)
                        value = al.extract_slice(wide, (0,), (B,), (1,)).to(tl.float32)
                        weight = al.get_element(weights, (t * K + slot,))
                        acc = tl.fma(value, weight, acc)
            _store_split_row(OUT + (base + t) * H, acc, B)


@lru_cache(None)
def _is_910b(device):
    return torch.npu.get_device_name(device).startswith("Ascend910B")


@lru_cache(512)
def _tiling(device, dtype, n, h, k, local, ep, rows):
    cores = torch.npu.get_device_properties(device).vector_core_num
    fmt = {
        torch.float8_e4m3fn: 1,
        torch.float8_e5m2: 2,
        torch.uint8: 3,
    }.get(dtype, 0)
    block = min(triton.next_power_of_2(h), 2048 if fmt else 4096)
    if fmt and k == 1 and not ep and n >= cores and h >= 2048:
        block = min(triton.next_power_of_2(h), 4096)
    if n < cores:
        block = min(block, max(64, triton.next_power_of_2(triton.cdiv(n * h, cores))))
    if fmt in (1, 2) and (block < 256 or (k == 1 and block <= 512)):
        # At small widths apply the conversion directly. A 256-entry table
        # costs more than decoding a short row and can exceed the compiler's
        # UB budget when the gather has fewer than 256 output lanes.
        jobs = n * triton.cdiv(h, 256)
        if jobs > cores:
            # The general FP8 launcher splits this two-dimensional grid
            # at the CANN limit and supplies a global token offset per launch.
            return None
        return (
            _fp8_unpermute,
            (jobs, 1, 1),
            (0, n, h, k, local, ep, rows, fmt == 2, 256, True),
        )
    tiles = triton.cdiv(h, block)
    waves = triton.cdiv(triton.cdiv(n, 64) * tiles, cores)
    group = min(64, triton.cdiv(n, max(1, waves * cores // tiles)))
    kernel = _fp8_rows if fmt in (1, 2) else _rows
    if (
        fmt in (1, 2)
        and not ep
        and (
            (k == 2 and n >= 512 and block == 2048)
            or (k == 8 and n < cores and block == 2048)
        )
    ):
        kernel = _fp8_dense_rows
        if k == 8 and h % 2048 == 1024:
            # Cover the entire hidden row with equal stripes on small batches.
            block, group = 1024, 2
    if ep and k == 6 and n >= 512:
        if fmt in (1, 2) and block >= 1024:
            kernel = _fp8_ep_e4_rows if fmt == 1 else _fp8_ep_rows
        elif fmt == 3 and block == 2048:
            kernel = _uint8_ep_rows
    if n >= 512 and k == 8 and h >= 2048 and not ep and not fmt:
        # A group of eight int32 routes fits an aligned 32-byte UB vector.
        kernel, block, group = _gather_rows, 4096 if h >= 4096 else 2048, 16
        if h == 7168 and dtype in (torch.float16, torch.bfloat16):
            if n >= cores * 42:
                block, group = h, 42
                if n % (cores * 25) == 0:
                    # Full 25-token groups balance the reads across all cores.
                    kernel, group = _wide_gather_rows, 25
            else:
                block = h // 2
    if n >= 512 and k in (2, 8) and h >= 2048 and not ep and fmt == 3:
        kernel = _split_uint8_rows
        if k == 8 and h == 7168:
            block, group = h, 8
            if n >= cores * 64:
                kernel = _wide_uint8_rows
                waves = triton.cdiv(n, cores * 64)
                group = triton.cdiv(n, cores * waves)
        elif k == 8:
            block, group = (3584 if h % 3584 == 0 else 1024), 16
    constants = (n, h, k, local, ep, rows, fmt, block, group)
    if kernel not in (_gather_rows, _wide_gather_rows):
        constants += (triton.next_power_of_2(group * k),)
    jobs = triton.cdiv(n, group) * triton.cdiv(h, block)
    return kernel, (min(cores, jobs), 1, 1), constants


_SIMD_OPTIONS = dict(
    enable_auto_blockify=False, enable_fp_fusion=True, multibuffer=False
)


def _scale_args(device, dtype, kernel, constants):
    if kernel is _fp8_rows:
        n, h, k, _, ep = constants[:5]
        if k == 1 and not ep and n >= 40 and h >= 2048:
            table = _scale_table(device, dtype)
            if table is not None:
                return (*constants, True), table
    return constants, None


@lru_cache(512)
def _schedule(device, dtype, n, h, k, local, ep, rows):
    from triton.backends.ascend import utils

    if not _is_910b(device):
        return None
    tiling = _tiling(device, dtype, n, h, k, local, ep, rows)
    if tiling is None:
        return None
    kernel, grid, constants = tiling
    constants, table = _scale_args(device, dtype, kernel, constants)
    ptr = torch.uint8 if dtype in (torch.float8_e5m2, torch.float8_e4m3fn) else dtype
    compiled = kernel.warmup(
        ptr,
        torch.float32,
        torch.int32,
        torch.int64 if table is None else torch.int32,
        ptr,
        *constants,
        grid=grid,
        **_SIMD_OPTIONS,
    )
    # Verify the installed FlagTree SIMD launch ABI before using the CANN queue.
    launcher = compiled.run
    md = compiled.metadata
    ptrs = [name for name, ty in compiled.src.signature.items() if ty != "constexpr"]
    if (
        type(launcher).__module__ != "triton.backends.ascend.driver"
        or not utils.triton_support_ffts()
        or not md.arch.startswith("Ascend910B")
        or md.mix_mode != "aiv"
        or md.force_simt_only
        or md.debug
        or md.enable_auto_blockify is not False
        or getattr(md, "lock_num", 0) > 0
        or getattr(md, "workspace_size", 0) > 0
        or getattr(md, "debug_enabled", False)
        or getattr(md, "instrumentation_mode", "")
        or launcher.compile_only
        or launcher.enable_msprof_register_tensor
        or ptrs != ["Y", "W", "INV", "OFF", "OUT"]
    ):
        return None
    return compiled, compiled.function, grid[0], table


# The optional bridge validates tensor metadata and queues the compiled Triton kernel.
_HOST_SOURCE = r"""
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FlagOS Contributors
// Submit a compiled Triton SIMD kernel on the current torch-npu stream.
#include <pybind11/pybind11.h>
#include <runtime/runtime/rt.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/profiler/api.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <utility>

namespace py = pybind11;
using Key = std::array<int64_t, 8>;

struct Plan {
    Key key{};
    py::object owner;
    uintptr_t function{};
    uint32_t grid{};
    const void* scale_table{};
    bool reuse_submission{};
    std::array<uintptr_t, 5> argument_ptrs{};
    aclrtStream submit_stream{};
    std::function<int()> submit;
};

// FlagTree's FFTS SIMD ABI. The scheduler checks both metadata and signature.
struct Args {
    uint64_t control{};
    void *lock{}, *workspace{};
    const void *y{}, *w{}, *inv{}, *off{}, *out{};
    uint32_t grid_x{}, grid_y{1}, grid_z{1};
};

static inline int launch_packet(Args& args, const void* function, aclrtStream stream) {
    uint32_t size = 0;
    auto status = rtGetC2cCtrlAddr(&args.control, &size);
    if (status != RT_ERROR_NONE) return status;
    return rtKernelLaunch(function, args.grid_x, &args, sizeof(args), nullptr, stream);
}

static bool forward(Plan& last, py::handle out, py::handle y, py::handle w,
                    py::handle inv, py::handle off, py::handle schedule) {
    const bool ep = !off.is_none();
    std::array<py::handle, 5> objects{out, y, w, inv, off};
    std::array<const at::Tensor*, 5> t{};
    std::array<uintptr_t, 5> ptr{};
    std::array<int64_t, 5> bytes{};
    const int count = ep ? 5 : 4;
    constexpr int64_t max_offset = std::numeric_limits<int32_t>::max();
    for (int i = 0; i < count; ++i) {
        if (!THPVariable_CheckExact(objects[i].ptr())) {
            return false;
        }
        const auto& a = THPVariable_Unpack(objects[i].ptr());
        t[i] = &a;
        if (a.device().type() != c10::DeviceType::PrivateUse1 ||
            a.device() != t[0]->device() || a.layout() != c10::kStrided ||
            !a.is_contiguous() || a.storage_offset() || a.is_neg() || a.is_conj()) {
            return false;
        }
        const auto available = a.storage().nbytes();
        if (available > max_offset) {
            return false;
        }
        bytes[i] = static_cast<int64_t>(available);
        ptr[i] = reinterpret_cast<uintptr_t>(a.const_data_ptr());
        if (ptr[i] % 16) {
            return false;
        }
    }
    const auto dtype = t[0]->scalar_type();
    if (dtype != t[1]->scalar_type() || t[2]->scalar_type() != at::kFloat ||
        t[3]->scalar_type() != at::kInt || t[0]->dim() != 2 || t[1]->dim() != 2 ||
        t[2]->dim() != 2 ||
        (ep && (t[4]->dim() != 1 || t[4]->scalar_type() != at::kLong))) {
        return false;
    }
    switch (dtype) {
        case at::kHalf:
        case at::kBFloat16:
        case at::kFloat:
        case at::kByte:
        case at::ScalarType::Float8_e4m3fn:
        case at::ScalarType::Float8_e5m2:
            break;
        default:
            return false;
    }
    const int64_t n = t[0]->size(0), h = t[0]->size(1), k = t[2]->size(1);
    const int64_t local = ep ? t[4]->size(0) - 1 : 0;
    if (n < 1 || h < 512 || h > 16384 || k < 1 || k > 8 || local < 0 ||
        t[1]->size(1) != h || t[2]->size(0) != n) {
        return false;
    }
    const int64_t row = h * t[0]->element_size();
    if (row % 16 || n > bytes[0] / row || n > bytes[2] / (4 * k) ||
        n > bytes[3] / (4 * k) || (ep && local >= bytes[4] / 8)) {
        return false;
    }
    const int64_t rows = bytes[1] / row;
    if (!rows) {
        return false;
    }
    // Read extents are physical. Input-input aliasing is legal. An overlapping
    // output is handled by the general entry so it can snapshot the reads.
    const std::array<int64_t, 5> span{
        n * row, bytes[1], n * k * 4, n * k * 4, (local + 1) * 8};
    for (int i = 1; i < count; ++i) {
        if (ptr[i] < ptr[0] + span[0] && ptr[0] < ptr[i] + span[i]) {
            return false;
        }
    }
    auto task_stream = c10_npu::getCurrentNPUStream();
    const auto current = task_stream.device_index();
    if (current != t[0]->get_device()) {
        return false;
    }
    Key key{current, static_cast<int64_t>(dtype), n, h, k, local, ep, rows};
    if (!last.owner || key != last.key) {
        auto plan = schedule(current, out.attr("dtype"), n, h, k, local, ep, rows);
        if (plan.is_none()) {
            return false;
        }
        auto desc = plan.cast<py::tuple>();
        last.owner = desc;
        last.function = desc[1].cast<uintptr_t>();
        last.grid = desc[2].cast<uint32_t>();
        last.scale_table = !ep && desc.size() > 3 && !desc[3].is_none()
            ? THPVariable_Unpack(desc[3].ptr()).const_data_ptr() : nullptr;
        last.key = key;
        last.reuse_submission = ep && dtype == at::kBFloat16 && h == 4096 && k == 2 &&
                                local == 8 && n > 8 && n <= 48;
        last.submit = {};
    }
    auto stream = task_stream.stream(false);
    static const std::string op_name("flaggems_moe_unpermute");
    // Reusing a submission only saves host argument construction. Tensor
    // storage, physical extents, aliasing, hooks and stream are checked live.
    if (last.reuse_submission && last.submit && last.argument_ptrs == ptr &&
        last.submit_stream == stream) {
        at_npu::native::OpCommand::RunOpApiV3(op_name, last.submit, false, &task_stream);
        return true;
    }
    Args args;
    args.y = reinterpret_cast<const void*>(ptr[1]);
    args.w = reinterpret_cast<const void*>(ptr[2]);
    args.inv = reinterpret_cast<const void*>(ptr[3]);
    args.off = ep ? reinterpret_cast<const void*>(ptr[4]) : last.scale_table;
    args.out = reinterpret_cast<const void*>(ptr[0]);
    args.grid_x = last.grid;
    auto function = reinterpret_cast<const void*>(last.function);
    if (last.reuse_submission) {
        last.argument_ptrs = ptr;
        last.submit_stream = stream;
        last.submit = [args, function, stream]() -> int {
            Args packet = args;
            return launch_packet(packet, function, stream);
        };
        at_npu::native::OpCommand::RunOpApiV3(op_name, last.submit, false, &task_stream);
    } else {
        at_npu::native::OpCommand::RunOpApiV3(
            op_name, [args, function, stream]() mutable -> int {
                return launch_packet(args, function, stream);
            }, false, &task_stream);
    }
    return true;
}

struct LaunchState {
    Plan plan;
    py::object knobs, schedule;
    py::str runtime{"runtime"}, enter{"launch_enter_hook"}, leave{"launch_exit_hook"};
    py::str calls{"calls"};
};

static bool hook_active(py::handle runtime, py::handle key, py::handle calls) {
    py::object hook = runtime.attr(key);
    if (hook.is_none()) return false;
    auto callbacks = py::getattr(hook, calls, hook);
    int active = PyObject_IsTrue(callbacks.ptr());
    if (active < 0) throw py::error_already_set();
    return active != 0;
}

// Python has already bound the public arguments. Check live hooks, tensor
// metadata and the current stream on every call without repacking them.
static PyObject* launch_fast(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    if (n != 5 && n != 6) {
        PyErr_SetString(PyExc_TypeError,
                        "launch expects five arguments and an optional schedule");
        return nullptr;
    }
    auto* state = static_cast<LaunchState*>(
        PyCapsule_GetPointer(self, "fg.unpermute.plan"));
    if (!state) return nullptr;
    try {
        if (torch::profiler::impl::profilerEnabled()) Py_RETURN_FALSE;
        auto runtime = state->knobs.attr(state->runtime);
        if (hook_active(runtime, state->enter, state->calls) ||
            hook_active(runtime, state->leave, state->calls)) Py_RETURN_FALSE;
        auto schedule = n == 5 ? state->schedule.ptr() : args[5];
        return PyBool_FromLong(forward(state->plan, args[0], args[1], args[2],
                                      args[3], args[4], schedule));
    } catch (py::error_already_set& e) {
        e.restore();
    } catch (const py::builtin_exception& e) {
        e.set_error();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unknown Ascend kernel launch error");
    }
    return nullptr;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    static PyMethodDef method = {
        "launch", reinterpret_cast<PyCFunction>(launch_fast), METH_FASTCALL, nullptr
    };
    m.def("bind", [](py::object knobs, py::object schedule) {
        auto* state = new LaunchState{{}, std::move(knobs), std::move(schedule)};
        py::capsule owner(state, "fg.unpermute.plan",
                          [](void* p) { delete static_cast<LaunchState*>(p); });
        auto* launch = PyCFunction_NewEx(&method, owner.ptr(), nullptr);
        if (!launch) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(launch);
    });
}
"""


@lru_cache(1)
def _host_launch():
    if (
        triton.__version__ != "3.5.1"
        or os.getenv("TRITON_ENABLE_TASKQUEUE", "true").lower() not in ("true", "1")
        or any(
            os.getenv(key, "").lower() in ("true", "1")
            for key in (
                "TRITON_DEVICE_PRINT",
                "TRITON_ENABLE_SANITIZER",
                "TRITON_INTERPRET",
            )
        )
    ):
        return None
    from torch.utils.cpp_extension import load_inline

    cann = Path(
        os.getenv("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    )
    npu = Path(torch_npu.__file__).parent
    try:
        return load_inline(
            name="_fg_ascend_moe_unpermute_launch",
            cpp_sources=_HOST_SOURCE,
            extra_cflags=["-O2"],
            extra_include_paths=[
                str(cann / "include"),
                str(cann / "pkg_inc"),
                str(cann / "pkg_inc/profiling"),
                str(npu / "include"),
            ],
            extra_ldflags=[
                f"-L{npu}/lib",
                f"-L{cann}/lib64",
                "-ltorch_npu",
                "-lruntime",
            ],
            with_cuda=False,
            no_implicit_headers=True,
        ).bind(triton.knobs, _schedule)
    except (OSError, RuntimeError, ImportError, TypeError) as exc:
        logging.getLogger(__name__).warning(
            "Using general Ascend unpermute launch: %s", exc
        )
        return None


def _first_launch(out, y, weights, inverse, offsets):
    global _try_launch
    launcher = _host_launch()
    if launcher is None:
        return False
    _try_launch = launcher
    return launcher(out, y, weights, inverse, offsets)


_try_launch = _first_launch


def moe_unpermute(
    out: torch.Tensor,
    permuted_hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_permuted_idx: torch.Tensor,
    expert_first_token_offset: torch.Tensor | None = None,
) -> None:
    """Gather and reduce routed expert outputs into out on the current NPU stream."""
    if _try_launch(
        out,
        permuted_hidden_states,
        topk_weights,
        inv_permuted_idx,
        expert_first_token_offset,
    ):
        return
    _general_unpermute(
        out,
        permuted_hidden_states,
        topk_weights,
        inv_permuted_idx,
        expert_first_token_offset,
    )


def launch(y, w, inv, off, out, n, h, k, local, rows):
    """Launch only Ascend kernels; caller has checked raw storage and aliasing."""
    size = out.element_size()
    tiling = None
    if (
        0 < k <= 8
        and 512 <= h <= 16384
        and h * size % 16 == 0
        and rows > 0
        and max(n * h * size, rows * h * size, n * k * 4) <= 2**31 - 1
        and _is_910b(out.device.index)
    ):
        tiling = _tiling(
            out.device.index, out.dtype, n, h, k, local, off is not None, rows
        )
    if tiling is not None:
        kernel, grid, constants = tiling
        constants, table = _scale_args(out.device.index, out.dtype, kernel, constants)
        if out.dtype in (torch.float8_e5m2, torch.float8_e4m3fn):
            y, out = triton.reinterpret(y, tl.uint8), triton.reinterpret(out, tl.uint8)
        kernel[grid](
            y, w, inv, off if table is None else table, out, *constants, **_SIMD_OPTIONS
        )
        return
    tiles = triton.cdiv(h, 256)
    max_tokens = max(1, 65535 // tiles)
    if out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        e5 = out.dtype == torch.float8_e5m2
        y = triton.reinterpret(y, tl.uint8)
        out = triton.reinterpret(out, tl.uint8)
        for start in range(0, n, max_tokens):
            count = min(max_tokens, n - start)
            _fp8_unpermute[(count, tiles)](
                y,
                w,
                inv,
                off,
                out,
                start,
                n,
                h,
                k,
                local,
                off is not None,
                rows,
                e5,
                256,
                enable_fp_fusion=True,
            )
    elif out.dtype == torch.uint8:
        for start in range(0, n, max_tokens):
            count = min(max_tokens, n - start)
            _uint8_unpermute[(count, tiles)](
                y,
                w,
                inv,
                off,
                out,
                start,
                h,
                k,
                local,
                off is not None,
                rows,
                256,
                enable_fp_fusion=True,
            )
    else:
        for start in range(0, n, max_tokens):
            count = min(max_tokens, n - start)
            if count == n:
                chunk_w, chunk_inv, chunk_out = w, inv, out
            else:
                chunk_w = w[start : start + count]
                chunk_inv = inv[start * k : (start + count) * k]
                chunk_out = out[start : start + count]
            _unpermute.run(
                y,
                chunk_w,
                chunk_inv,
                off,
                chunk_out,
                count,
                h,
                k,
                local,
                off is not None,
                rows,
                False,
                grid=lambda meta: (count, triton.cdiv(h, meta["B"])),
                enable_fp_fusion=True,
                warmup=False,
            )
