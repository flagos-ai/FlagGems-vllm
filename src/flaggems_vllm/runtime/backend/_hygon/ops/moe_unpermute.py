# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Weighted expert-output gather on Hygon DCUs."""

from functools import lru_cache, partial

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.moe_unpermute import (
    _cache_runner_metadata,
    _get_raw_stream,
    _launch_portable,
    _native_cast,
)
from flaggems_vllm.ops.moe_unpermute import moe_unpermute as _generic_unpermute


@triton.jit
def _decode_fp8(bits, E5: tl.constexpr):
    # E5M2 is the upper byte of IEEE half. For E4M3, place the
    # significand in a half and compensate for the exponent bias.
    bits = bits.to(tl.uint16)
    if E5:
        half = bits << 8
        value = half.to(tl.float16, bitcast=True).to(tl.float32)
        nan = (bits & 127) > 124
    else:
        half = ((bits & 127) << 7) | ((bits & 128) << 8)
        value = half.to(tl.float16, bitcast=True).to(tl.float32) * 256.0
        nan = (bits & 127) == 127
    signed_nan = ((bits.to(tl.uint32) & 128) << 24) | 0x7FC00000
    return tl.where(nan, signed_nan.to(tl.float32, bitcast=True), value)


@triton.jit
def _encode_fp8(value, E5: tl.constexpr):
    bits = value.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    if E5:
        cap: tl.constexpr = 0x47600000  # 57344
        bias: tl.constexpr = 0x38000000
        shift: tl.constexpr = 21
        scale: tl.constexpr = 65536.0
    else:
        cap: tl.constexpr = 0x43E00000  # 448
        bias: tl.constexpr = 0x3C000000
        shift: tl.constexpr = 20
        scale: tl.constexpr = 512.0
    clipped = tl.minimum(magnitude, cap)
    rebased = clipped - bias
    normal = (rebased + ((1 << (shift - 1)) - 1) + ((rebased >> shift) & 1)) >> shift
    # Adding 2**23 rounds the scaled subnormal to an even integer.
    rounded = clipped.to(tl.float32, bitcast=True) * scale + 8388608.0
    subnormal = rounded.to(tl.uint32, bitcast=True) - 0x4B000000
    code = tl.where(clipped >= bias + 0x800000, normal, subnormal)
    return (tl.where(magnitude > 0x7F800000, 127, code) | ((bits >> 24) & 128)).to(
        tl.uint8
    )


@triton.jit
def _accumulate(value, weight, acc, FORMAT: tl.constexpr):
    if FORMAT:
        x = _decode_fp8(value, FORMAT == 2)
        updated = tl.fma(weight, x, acc)
        updated = tl.where(acc != acc, acc, updated)
        updated = tl.where(x != x, x, updated)
        # The CPU reference multiplies the activation by the route weight.
        # When both operands are NaN its FP8 byte takes the weight's sign.
        return tl.where(weight != weight, weight, updated)
    else:
        return tl.fma(weight, value.to(tl.float32), acc)


@triton.jit
def _reduce_rows(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    LOCAL: tl.constexpr,
    ROWS: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    FORMAT: tl.constexpr,
    SKIP_REMOTE: tl.constexpr,
):
    block = tl.program_id(0)
    tiles: tl.constexpr = tl.cdiv(H, B)
    token = block // tiles * M + tl.arange(0, M)
    col = block % tiles * B + tl.arange(0, B)
    if OFF is not None:
        # Keep even negative int64 limits in range when narrowing to int32.
        limit = tl.maximum(0, tl.minimum(tl.load(OFF + LOCAL), ROWS)).to(tl.int32)
    else:
        limit = ROWS
    acc = tl.full((M, B), 0, tl.float32)
    for j in tl.static_range(K):
        idx = token * K + j
        row = tl.load(INV + idx, token < N, -1)
        live = (row >= 0) & (row < limit)
        weight = tl.load(W + idx, token < N, 0)
        ptr = Y + row[:, None] * H + col[None, :]
        mask = live[:, None] & (col[None, :] < H)
        if SKIP_REMOTE:
            if tl.sum(live.to(tl.int32), 0) > 0:
                value = tl.load(ptr, mask, 0)
                acc = tl.where(
                    live[:, None], _accumulate(value, weight[:, None], acc, FORMAT), acc
                )
        else:
            value = tl.load(ptr, mask, 0)
            acc = tl.where(
                live[:, None], _accumulate(value, weight[:, None], acc, FORMAT), acc
            )
    if FORMAT:
        result = _encode_fp8(acc, FORMAT == 2)
    else:
        result = _native_cast(acc, OUT.dtype.element_ty, False)
    tl.store(
        OUT + token[:, None] * H + col[None, :],
        result,
        (token[:, None] < N) & (col[None, :] < H),
    )


@triton.jit
def _weighted_fp8_row(
    Y,
    W,
    INV,
    OFF,
    OUT,
    H: tl.constexpr,
    ROWS: tl.constexpr,
    B: tl.constexpr,
    FORMAT: tl.constexpr,
):
    # All columns of one token use the same weight. Convert each possible
    # byte once per CTA and gather the exact weighted result in registers/LDS.
    pid = tl.program_id(0)
    token = pid // tl.cdiv(H, B)
    col = pid % tl.cdiv(H, B) * B + tl.arange(0, B)
    row = tl.load(INV + token)
    live = (row >= 0) & (row < ROWS)
    bits = tl.load(Y + row * H + col, live & (col < H), 0)
    weight = tl.load(W + token)
    codes = tl.arange(0, 256)
    weighted = _accumulate(codes, weight, tl.full((256,), 0, tl.float32), FORMAT)
    lookup = _encode_fp8(weighted, FORMAT == 2)
    result = tl.gather(lookup, bits.to(tl.int32), axis=0)
    tl.store(OUT + token * H + col, tl.where(live, result, 0), col < H)


@triton.jit
def _reduce_bulk(
    Y,
    W,
    INV,
    OFF,
    OUT,
    H: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    B: tl.constexpr,
):
    # A scalar token per CTA keeps the K routing entries in scalar registers.
    # Issue independent row loads before their ordered FP32 reductions.
    pid = tl.program_id(0)
    tiles: tl.constexpr = (H + B - 1) // B
    token = pid // tiles
    tile = pid % tiles
    if K == 8 and OUT.dtype.element_ty == tl.float32 and H % (4 * B) == 0:
        # Consecutive tokens start at different columns within each four-tile
        # group. XOR visits every tile once and preserves the reduction order.
        tile = tile ^ (token & 3)
    col = tile * B + tl.arange(0, B)
    values = ()
    weights = ()
    valid = ()
    for j in tl.static_range(K):
        idx = token * K + j
        row = tl.load(INV + idx)
        live = (row >= 0) & (row < ROWS)
        value = tl.load(Y + row * H + col, live & (col < H), 0.0)
        values += (value.to(tl.float32),)
        weights += (tl.load(W + idx),)
        valid += (live,)
    acc = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(K):
        acc = tl.where(valid[j], tl.fma(weights[j], values[j], acc), acc)
    tl.store(
        OUT + token * H + col, _native_cast(acc, OUT.dtype.element_ty, False), col < H
    )


@triton.jit
def _reduce_bf16_pairs(
    Y,
    W,
    INV,
    OFF,
    OUT,
    H: tl.constexpr,
    LOCAL: tl.constexpr,
    ROWS: tl.constexpr,
    B: tl.constexpr,
):
    # Each uint32 carries two adjacent BF16 columns. Accumulate both in FP32
    # before rounding and packing them for a single store.
    Y = Y.to(tl.pointer_type(tl.uint32))
    OUT = OUT.to(tl.pointer_type(tl.uint32))
    width: tl.constexpr = H // 2
    pid = tl.program_id(0)
    token = pid // tl.cdiv(width, B)
    col = pid % tl.cdiv(width, B) * B + tl.arange(0, B)
    row0 = tl.load(INV + token * 2)
    row1 = tl.load(INV + token * 2 + 1)
    limit = tl.load(OFF + LOCAL)
    live0 = (row0 >= 0) & (row0 < ROWS) & (row0.to(tl.int64) < limit)
    live1 = (row1 >= 0) & (row1 < ROWS) & (row1.to(tl.int64) < limit)
    pair0 = tl.load(Y + row0 * width + col, live0 & (col < width), 0)
    pair1 = tl.load(Y + row1 * width + col, live1 & (col < width), 0)
    # A skipped first route contributes +0 even when its weight is NaN.
    w0 = tl.where(live0, tl.load(W + token * 2), 0.0)
    w1 = tl.load(W + token * 2 + 1)
    lo = tl.fma(w0, (pair0 << 16).to(tl.float32, bitcast=True), 0.0)
    hi = tl.fma(w0, (pair0 & 0xFFFF0000).to(tl.float32, bitcast=True), 0.0)
    lo = tl.where(live1, tl.fma(w1, (pair1 << 16).to(tl.float32, bitcast=True), lo), lo)
    hi = tl.where(
        live1, tl.fma(w1, (pair1 & 0xFFFF0000).to(tl.float32, bitcast=True), hi), hi
    )
    lo_bits = lo.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    hi_bits = hi.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    tl.store(OUT + token * width + col, lo_bits | (hi_bits << 16), col < width)


@lru_cache(maxsize=512)
def _schedule(dtype, n, h, k, local, ep, rows, pair_aligned):
    if (
        pair_aligned
        and ep
        and dtype == torch.bfloat16
        and k == 2
        and n > 1024
        and h >= 4096
    ):
        block = 512
        grid = (n * triton.cdiv(h // 2, block), 1, 1)
        return _reduce_bf16_pairs, grid, (h, local, rows, block), 2
    if not ep and dtype == torch.float32 and k == 1 and n >= 512 and h >= 4096:
        block = 1024
        grid = (n * triton.cdiv(h, block), 1, 1)
        return _reduce_bulk, grid, (h, k, rows, block), 2
    size = dtype.itemsize
    fmt = 1 if dtype == torch.float8_e4m3fn else 2 if dtype == torch.float8_e5m2 else 0
    skip_remote = ep and k > 2
    bulk = not ep and not fmt and n >= 2048 and k >= 8
    lookup = not ep and fmt and k == 1 and h >= 1024
    if lookup:
        m, block, warps = 1, 2048, 2
    elif bulk:
        m, block, warps = 1, 512 // size, 2
        if size == 1:
            block = 1024
            warps = 4
    elif n <= 128 or skip_remote:
        m, block, warps = 1, 1024, 2
    elif k == 1 and size == 4:
        m, block, warps = 4, 256, 2
    elif k == 1:
        m, block, warps = 1, 2048, 4
    elif ep and k == 2 and h >= 4096 and 512 < n <= 1024:
        m, block, warps = 4, 1024, 2
    elif fmt and not ep:
        m, block, warps = 4, 1024, 4
    else:
        m, block, warps = 2, 512, 2
    grid = (triton.cdiv(n, m) * triton.cdiv(h, block), 1, 1)
    if lookup:
        kernel = _weighted_fp8_row
        meta = (h, rows, block, fmt)
    elif bulk:
        kernel = _reduce_bulk
        meta = (h, k, rows, block)
    else:
        kernel = _reduce_rows
        meta = (n, h, k, local, rows, m, block, fmt, skip_remote)
    return kernel, grid, meta, warps


# Repeated batches try the last runner first. Alternating shapes can reuse
# earlier specializations after the same live storage and alias checks.
_last_runner = [None, None]
_runners_by_shape = {}


def _runner_key(out, w, off):
    return out.device, out.dtype, out.shape, w.shape, None if off is None else off.shape


def _submit(runner, addresses, device):
    stream = _get_raw_stream(device) if _get_raw_stream is not None else None
    hooks = triton.knobs.runtime
    enter, leave = hooks.launch_enter_hook, hooks.launch_exit_hook
    if (
        runner.native_launch is not None
        and stream is not None
        and (enter is None or type(enter) is triton.knobs.HookChain and not enter.calls)
        and (leave is None or type(leave) is triton.knobs.HookChain and not leave.calls)
    ):
        # The fixed HIP arguments precede the tensor pointers. Reuse the prefix
        # while the stream matches and supply live addresses on every call.
        bound_stream, launch = runner.stream_launcher
        if bound_stream != stream:
            launch = partial(
                runner.native_launch, *runner.prefix, stream, *runner.launch_args
            )
            runner.stream_launcher = stream, launch
        launch(*addresses, *runner.constants)
    else:
        runner(*addresses, *runner.constants, stream=stream)


def _launch_hygon(y, w, inv, off, out, n, h, k, local, rows, addresses):
    # The specialized kernels address full rows with signed 32-bit offsets.
    row_bytes = h * out.element_size()
    if (
        row_bytes % 16
        or not 1 <= k <= 16
        or rows <= 0
        or max(n * row_bytes, rows * row_bytes, n * k * 4, (local + 1) * 8) >= 2**31 - 1
    ):
        return _launch_portable(y, w, inv, off, out, n, h, k, local, rows)

    pair_aligned = (addresses[0] | addresses[-1]) % 4 == 0
    kernel, grid, meta, warps = _schedule(
        out.dtype, n, h, k, local, off is not None, rows, pair_aligned
    )
    y_ptr, out_ptr = y, out
    if out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        y_ptr = triton.reinterpret(y, tl.uint8)
        out_ptr = triton.reinterpret(out, tl.uint8)
    compiled = kernel[grid](y_ptr, w, inv, off, out_ptr, *meta, num_warps=warps)
    runner = compiled[grid]
    runner.constants = meta
    runner.check_metadata = None
    _cache_runner_metadata(runner, y, w, inv, off, out, n, h, k, local, rows, addresses)
    if runner.check_metadata is not None:
        launcher = compiled.run
        # HCU's Triton launcher takes the cooperative flag before the grid and
        # a profile scratch pointer after the function. Other ABIs use runner.
        runner.native_launch = None
        if (
            type(launcher).__module__ == "triton.backends.hcu.driver"
            and type(launcher).__name__ == "HIPLauncher"
            and getattr(launcher, "profile_scratch_size", None) == 0
            and not hasattr(launcher, "global_scratch_size")
            and getattr(compiled.metadata, "global_scratch_size", 0) == 0
            and getattr(launcher, "launch_cooperative_grid", None) is False
        ):
            runner.stream_launcher = (None, None)
            runner.native_launch = launcher.launch
            runner.prefix = (False, *grid)
            runner.launch_args = (
                compiled.function,
                None,
                compiled.packed_metadata,
                None,
                None,
                None,
            )
        key = _runner_key(out, w, off)
        if len(_runners_by_shape) >= 128 and key not in _runners_by_shape:
            _runners_by_shape.clear()
        _runners_by_shape[key] = runner
        _last_runner[off is not None] = runner


def moe_unpermute(
    out,
    permuted_hidden_states,
    topk_weights,
    inv_permuted_idx,
    expert_first_token_offset=None,
):
    y, w, inv, off = (
        permuted_hidden_states,
        topk_weights,
        inv_permuted_idx,
        expert_first_token_offset,
    )
    ep = off is not None
    runner = _last_runner[ep]
    if runner is not None and runner.guarded_launch(
        runner, out, y, w, inv, off, _submit
    ):
        return
    if (
        type(out) is torch.Tensor
        and type(w) is torch.Tensor
        and (off is None or type(off) is torch.Tensor)
    ):
        cached = _runners_by_shape.get(_runner_key(out, w, off))
        if (
            cached is not None
            and cached is not runner
            and cached.guarded_launch(cached, out, y, w, inv, off, _submit)
        ):
            _last_runner[ep] = cached
            return
    return _generic_unpermute(out, y, w, inv, off)
