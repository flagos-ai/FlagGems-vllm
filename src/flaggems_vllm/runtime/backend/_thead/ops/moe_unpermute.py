# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""PPU MoE unpermute using Python dispatch and Triton kernels.

Preserves native storage semantics and software FP8 rounding. Compiled kernels
are cached, while storage, aliases and the current stream are checked per call.
"""

from threading import RLock

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.moe_unpermute import (
    _SUPPORTED_DTYPES,
    _available,
    _check_storage,
    _native_cast,
    _snapshot_if_overlap,
)
from flaggems_vllm.utils import libentry, libtuner


@triton.jit
def _decode_e4m3fn(bits):
    """Decode E4M3FN storage without requiring an FP8 compiler type."""
    bits = bits.to(tl.uint32)
    magnitude = bits & 127
    normal = (magnitude << 20) + (120 << 23)
    subnormal = magnitude.to(tl.float32) * 0.001953125
    value = tl.where(magnitude < 8, subnormal.to(tl.uint32, bitcast=True), normal)
    value = tl.where(magnitude == 127, 0x7FC00000, value)
    return (value | ((bits & 128) << 24)).to(tl.float32, bitcast=True)


@triton.jit
def _decode_e5m2(bits):
    bits = bits.to(tl.uint32)
    magnitude = bits & 127
    normal = (magnitude << 21) + (112 << 23)
    subnormal = magnitude.to(tl.float32) * 0.0000152587890625
    value = tl.where(magnitude < 4, subnormal.to(tl.uint32, bitcast=True), normal)
    value = tl.where(magnitude >= 124, 0x7F800000 | ((magnitude & 3) << 21), value)
    return (value | ((bits & 128) << 24)).to(tl.float32, bitcast=True)


@triton.jit
def _encode_fp8(value, E4M3: tl.constexpr):
    """Round to nearest even, saturate finite, and preserve signed NaNs."""
    max_bits: tl.constexpr = 0x43E00000 if E4M3 else 0x47600000
    bias_bits: tl.constexpr = 0x3C000000 if E4M3 else 0x38000000
    min_normal_bits: tl.constexpr = 0x3C800000 if E4M3 else 0x38800000
    shift: tl.constexpr = 20 if E4M3 else 21
    subnormal_scale: tl.constexpr = 512.0 if E4M3 else 65536.0
    bits = value.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    clipped = tl.minimum(magnitude, max_bits)
    normal = clipped - bias_bits
    normal += ((1 << (shift - 1)) - 1) + ((normal >> shift) & 1)
    normal >>= shift
    subnormal = (clipped.to(tl.float32, bitcast=True) * subnormal_scale + 8388608.0).to(
        tl.uint32, bitcast=True
    ) - 0x4B000000
    encoded = tl.where(clipped >= min_normal_bits, normal, subnormal)
    encoded = tl.where(magnitude > 0x7F800000, 127, encoded)
    return (encoded | ((bits >> 24) & 128)).to(tl.uint8)


@triton.jit
def _unpermute_impl(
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
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
    SOFT_FP8: tl.constexpr,
):
    SOFT_E4M3: tl.constexpr = SOFT_FP8 and OUT.dtype.element_ty == tl.uint8
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * B + tl.arange(0, B)
    width: tl.constexpr = (
        H
        // (128 // OUT.dtype.element_ty.primitive_bitwidth)
        * (128 // OUT.dtype.element_ty.primitive_bitwidth)
    )
    if EP:
        valid_rows = tl.load(OFF + L)
    else:
        valid_rows = ROWS
    acc = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(K):
        index = token * K + j
        row = tl.load(INV + index).to(tl.int64)
        valid = (row >= 0) & (row < valid_rows) & (row < ROWS)
        weight = tl.load(W + index, valid, other=0)
        value = tl.load(Y + row * width + h, valid & (h < width), other=0.0)
        if SOFT_E4M3:
            value32 = _decode_e4m3fn(value)
        else:
            value32 = value.to(tl.float32)
        if not USE_PTX and (
            SOFT_E4M3
            or OUT.dtype.element_ty == tl.float8e4nv
            or OUT.dtype.element_ty == tl.float8e5
        ):
            sign = (value.to(tl.uint8, bitcast=True).to(tl.uint32) & 0x80) << 24
            signed_nan = (sign | 0x7FC00000).to(tl.float32, bitcast=True)
            value32 = tl.where(value32 != value32, signed_nan, value32)
        updated = tl.fma(weight, value32, acc)
        if not USE_PTX and (
            SOFT_E4M3
            or OUT.dtype.element_ty == tl.float8e4nv
            or OUT.dtype.element_ty == tl.float8e5
        ):
            nan_value = tl.where(value32 != value32, value32, weight)
            nan_value = tl.where(
                (value32 != value32) | (weight != weight), nan_value, acc
            )
            updated = tl.where(
                (value32 != value32) | (weight != weight) | (acc != acc),
                nan_value,
                updated,
            )
        # Native skips the whole FMA on remote routes, including signed zeros.
        acc = tl.where(valid, updated, acc)
    if SOFT_FP8:
        result = _encode_fp8(acc, SOFT_E4M3).to(OUT.dtype.element_ty, bitcast=True)
    else:
        result = _native_cast(acc, OUT.dtype.element_ty, USE_PTX)
    tl.store(OUT + token * H + h, result, h < width)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute"),
    key=["N", "H", "K", "EP"],
)
@triton.jit
def _unpermute(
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
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
):
    _unpermute_impl(Y, W, INV, OFF, OUT, N, H, K, L, EP, ROWS, USE_PTX, B, False)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute"),
    key=["N", "H", "K", "EP"],
)
@triton.jit
def _unpermute_fp8(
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
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
):
    _unpermute_impl(Y, W, INV, OFF, OUT, N, H, K, L, EP, ROWS, USE_PTX, B, True)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute_fp8_lookup"),
    key=["N", "H", "K", "EP", "E4"],
)
@triton.jit
def _unpermute_fp8_lookup(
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
    E4: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * B + tl.arange(0, B)
    width: tl.constexpr = H // 16 * 16
    limit = tl.load(OFF + L) if EP else ROWS
    bits = tl.arange(0, 256)
    table = _decode_e4m3fn(bits) if E4 else _decode_e5m2(bits)
    acc = tl.full((B,), 0, tl.float32)
    # Each CTA constructs an exact 256-entry register table. Gather lowering
    # replaces per-element software decoding; no global table or extra launch.
    for j in tl.range(0, K, loop_unroll_factor=1 if EP else K):
        index = token * K + j
        row = tl.load(INV + index).to(tl.int64)
        valid = (row >= 0) & (row < limit) & (row < ROWS)
        if valid:
            weight = tl.load(W + index)
            raw = tl.load(Y + row * width + h, h < width, other=0)
            value = tl.gather(table, raw.to(tl.int32), axis=0)
            updated = tl.fma(weight, value, acc)
            nan_value = tl.where(value != value, value, weight)
            nan_value = tl.where((value != value) | (weight != weight), nan_value, acc)
            acc = tl.where(
                (value != value) | (weight != weight) | (acc != acc),
                nan_value,
                updated,
            )
    tl.store(OUT + token * H + h, _encode_fp8(acc, E4), h < width)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute_tiled"),
    key=["N", "H", "K", "EP"],
)
@triton.jit
def _unpermute_tiled(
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
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    token = tl.program_id(0) * T + tl.arange(0, T)
    h = tl.program_id(1) * B + tl.arange(0, B)
    width: tl.constexpr = (
        H
        // (128 // OUT.dtype.element_ty.primitive_bitwidth)
        * (128 // OUT.dtype.element_ty.primitive_bitwidth)
    )
    limit = tl.load(OFF + L) if EP else ROWS
    acc = tl.full((T, B), 0, tl.float32)
    for j in tl.range(0, K, loop_unroll_factor=1):
        index = token * K + j
        row = tl.load(INV + index, token < N, other=-1).to(tl.int64)
        valid = (row >= 0) & (row < limit) & (row < ROWS) & (token < N)
        weight = tl.load(W + index, valid, other=0.0)
        value = tl.load(
            Y + row[:, None] * width + h[None, :],
            valid[:, None] & (h[None, :] < width),
            other=0.0,
        )
        acc = tl.where(
            valid[:, None], tl.fma(weight[:, None], value.to(tl.float32), acc), acc
        )
    tl.store(
        OUT + token[:, None].to(tl.int64) * H + h[None, :],
        _native_cast(acc, OUT.dtype.element_ty, False),
        (token[:, None] < N) & (h[None, :] < width),
    )


def _prune_stream_configs(configs, named_args, **kwargs):
    # Small top-k needs fewer CTAs; large top-k needs enough independent
    # requests to hide the gather latency without excessive register pressure.
    k = named_args["K"]
    output_bytes = named_args["N"] * named_args["H"] * named_args["OUT"].element_size()
    if k == 2 and output_bytes > 16777216:
        # Output/reset traffic pushes the working set past the cache-resident
        # regime. A whole-row CTA wins in a warm loop but loses with resets.
        return [config for config in configs if config.kwargs["B"] == 512]
    return [
        config
        for config in configs
        if (config.kwargs["B"] >= 1024 if k <= 2 else config.kwargs["B"] <= 1024)
    ]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute"),
    key=["N", "H", "K", "EP"],
    prune_configs_by={"early_config_prune": _prune_stream_configs},
    use_cuda_graph=True,
    cache_version="reset-aware-v1",
)
@triton.jit
def _unpermute_stream(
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
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
):
    if K <= 2:
        token = tl.program_id(0)
        block = tl.program_id(1)
    else:
        # Finish the hidden slices of eight nearby tokens before moving to
        # the next group, improving locality for both gathered rows and stores.
        tiles: tl.constexpr = triton.cdiv(H, B)
        pid = tl.program_id(0)
        first = pid // (8 * tiles) * 8
        group_size = tl.minimum(N - first, 8)
        within = pid % (8 * tiles)
        token = first + within % group_size
        block = within // group_size
    h = block * B + tl.arange(0, B)
    width: tl.constexpr = (
        H
        // (128 // OUT.dtype.element_ty.primitive_bitwidth)
        * (128 // OUT.dtype.element_ty.primitive_bitwidth)
    )
    limit = tl.load(OFF + L) if EP else ROWS
    cache: tl.constexpr = (
        ".cg"
        if K == 2 and N * H * OUT.dtype.element_ty.primitive_bitwidth > 134217728
        else ""
    )
    acc = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(K):
        row = tl.load(INV + token * K + j)
        valid = (row >= 0) & (row < limit) & (row < ROWS)
        weight = tl.load(W + token * K + j, valid, other=0.0)
        value = tl.load(
            Y + row * width + h,
            valid & (h < width),
            other=0.0,
            cache_modifier=cache,
        ).to(tl.float32)
        acc = tl.where(valid, tl.fma(weight, value, acc), acc)
    tl.store(OUT + token * H + h, acc.to(OUT.dtype.element_ty), h < width)


# Cache only code and shape/alignment constants. Storage, alias decisions,
# tensor addresses and the current stream are checked anew on every call.
_launchers = {}
_compile_lock = RLock()


def _prepare_launcher(y, w, inv, off, out, n, h, k, local, rows, addresses, key=None):
    ep = off is not None
    if key is None:
        alignment = tuple(p % 16 == 0 if p is not None else None for p in addresses)
        key = (out.device.index, out.dtype, n, h, k, local, ep, rows, alignment)
    runner = _launchers.get(key)
    if runner is None:
        if runtime.torch_device_fn.current_device() != out.device.index:
            with runtime.torch_device_fn.device(out.device):
                return _prepare_launcher(
                    y, w, inv, off, out, n, h, k, local, rows, addresses, key
                )
        with _compile_lock:
            runner = _launchers.get(key)
            if runner is None:
                entry = _unpermute
                fp8 = out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
                lookup = fp8 and n * h >= 1048576
                tiled = out.dtype == torch.uint8 and k >= 4 and n * h >= 16777216
                # All element offsets below are proven to fit signed i32. Keep
                # FP8/UINT8 conversions, small inputs and wide storage on
                # their original general kernels.
                stream = (
                    out.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and h >= 1024
                    and n * h >= 1048576
                    and k <= 8
                    and max(rows * h, n * h, n * k) < 2147483648
                )
                e4 = out.dtype == torch.float8_e4m3fn
                if fp8:
                    entry = _unpermute_fp8_lookup if lookup else _unpermute_fp8
                    if lookup or e4:
                        y = triton.reinterpret(y, tl.uint8)
                        out = triton.reinterpret(out, tl.uint8)
                elif tiled:
                    entry = _unpermute_tiled
                elif stream:
                    entry = _unpermute_stream
                if w.dtype != torch.float32:
                    w = triton.reinterpret(w, tl.float32)
                if inv.dtype != torch.int32:
                    inv = triton.reinterpret(inv, tl.int32)
                if ep and off.dtype != torch.int64:
                    off = triton.reinterpret(off, tl.int64)
                constants = (n, h, k, local, ep, rows, e4 if lookup else False)

                def grid_fn(meta):
                    if stream and k > 2:
                        return (n * triton.cdiv(h, meta["B"]), 1, 1)
                    return (
                        triton.cdiv(n, meta["T"]) if tiled else n,
                        triton.cdiv(h, meta["B"]),
                        1,
                    )

                compiled, meta = entry.run(
                    y,
                    w,
                    inv,
                    off,
                    out,
                    *constants,
                    grid=grid_fn,
                    enable_fp_fusion=True,
                    warmup=False,
                )
                runner = compiled[grid_fn(meta)]
                runner.constants = (*constants, meta["B"])
                if tiled:
                    runner.constants = (*runner.constants, meta["T"])
                runner.grid = grid_fn(meta)
                runner.launch_config = dict(
                    kernel=compiled.name, grid=runner.grid, **meta
                )
                if len(_launchers) >= 1024:
                    _launchers.clear()
                _launchers[key] = runner
    return runner


def _run_prepared(runner, addresses, device):
    if runtime.torch_device_fn.current_device() != device:
        with runtime.torch_device_fn.device(device):
            return _run_prepared(runner, addresses, device)
    stream = runtime.torch_device_fn.current_stream(device).cuda_stream
    # Use Triton's supported launcher so it manages hooks, scratch buffers and
    # the PPU launch ABI. Only code is cached; pointers and stream are current.
    runner(*addresses, *runner.constants, stream=stream)


def _launch(y, w, inv, off, out, n, h, k, local, rows, addresses):
    if addresses is None:
        addresses = (
            y.data_ptr(),
            w.data_ptr(),
            inv.data_ptr(),
            off.data_ptr() if off is not None else None,
            out.data_ptr(),
        )
    runner = _prepare_launcher(y, w, inv, off, out, n, h, k, local, rows, addresses)
    _run_prepared(runner, addresses, out.device.index)


def moe_unpermute(
    out: torch.Tensor,
    permuted_hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_permuted_idx: torch.Tensor,
    expert_first_token_offset: torch.Tensor | None = None,
) -> None:
    """Write the native vLLM 0.32 weighted expert reduction to ``out``.

    PPU: FP16/BF16/FP32, FP8 E4M3FN/E5M2 and UINT8. FP8 output
    saturates finite; UINT8 uses CUDA's float-to-u32 conversion then narrowing.
    Like native, shapes only supply N=out.size(0), H=out.size(1),
    K=weights.size(1) and the offset index=offsets.size(0)-1. Tensor strides
    are ignored: all data is accessed linearly from data_ptr(). Weights,
    inverse indices and offsets are interpreted as float32/int32/int64 bytes.
    This is native storage behavior, not logical strided-tensor arithmetic.
    Lazy negative/conjugate bits are first materialized by preserve-format
    copies, as in PyTorch's native custom-op dispatcher.

    Compact EP buffers, disjoint shared storage, storage offsets and tensors
    carrying requires_grad are accepted. Overlapping reads are snapshotted.
    This forward-only API does not provide an autograd formula. Returns None.
    Native out-of-storage/cross-device accesses remain unsupported. Routing
    indices/offset values must describe valid readable storage, as in vLLM.
    """
    y, w, inv, off = (
        permuted_hidden_states,
        topk_weights,
        inv_permuted_idx,
        expert_first_token_offset,
    )
    # Keep native Python-entry order and its alignment assertion.
    k = w.size(1)
    width = y.size(-1)
    assert (
        width * y.element_size()
    ) % 16 == 0, "unpermue kernel need hidden dim align to 16B"
    if y.dtype != out.dtype:
        raise RuntimeError("permuted_hidden_states dtype must be same as hidden_states")
    dtype = out.dtype
    if dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError("[moe permute]data type dispatch fail!")
    vendor = runtime.device.vendor_name
    if vendor != "thead" or out.device.type != "cuda":
        raise NotImplementedError("PPU moe_unpermute requires T-Head hardware")
    device = out.device
    if (
        y.device != device
        or w.device != device
        or inv.device != device
        or (off is not None and off.device != device)
    ):
        raise NotImplementedError("native cross-device raw-pointer access is undefined")
    # PyTorch's native custom-op dispatcher materializes lazy negative/conjugate
    # view bits before calling CUDA, using preserve-format copies. clone/copy_
    # are permitted memory operations, and match that dispatch normalization.
    original_out = out
    # Activation/output dtypes are real; only metadata may be conjugated.
    if out.is_neg():
        out = out.clone()
    if y.is_neg():
        y = y.clone()
    if w.is_neg() or w.is_conj():
        w = w.clone()
    if inv.is_neg() or inv.is_conj():
        inv = inv.clone()
    if off is not None and (off.is_neg() or off.is_conj()):
        off = off.clone()
    n, h = out.size(0), out.size(1)
    if n == 0 or h == 0:
        return
    size = out.element_size()
    output_bytes = n * h * size
    _check_storage(out, output_bytes)
    y_bytes = _available(y)
    if h % 4:
        raise NotImplementedError(
            "native CUDA asserts that output width is divisible by 4"
        )
    vector_width = h // (16 // size) * (16 // size)
    if vector_width == 0:
        return
    rows = y_bytes // (vector_width * size)
    local = 0 if off is None else off.size(0) - 1
    if local < 0:
        raise NotImplementedError("native expert offset index precedes backing storage")
    weights_bytes, inverse_bytes = n * k * 4, n * k * 4
    offset_bytes = 0 if off is None else (local + 1) * 8
    _check_storage(w, weights_bytes)
    _check_storage(inv, inverse_bytes)
    if off is not None:
        _check_storage(off, offset_bytes)
    # Resolve current pointers once; alias/storage decisions are never cached.
    target = out.data_ptr()
    end = target + output_bytes
    yp, wp, ip = y.data_ptr(), w.data_ptr(), inv.data_ptr()
    op = off.data_ptr() if off is not None else 0
    addresses = (yp, wp, ip, op if off is not None else None, target)
    if (
        (yp < end and target < yp + y_bytes)
        or (wp < end and target < wp + weights_bytes)
        or (ip < end and target < ip + inverse_bytes)
        or (op < end and target < op + offset_bytes)
    ):
        y = _snapshot_if_overlap(y, target, output_bytes, y_bytes)
        w = _snapshot_if_overlap(w, target, output_bytes, weights_bytes)
        inv = _snapshot_if_overlap(inv, target, output_bytes, inverse_bytes)
        if off is not None:
            off = _snapshot_if_overlap(off, target, output_bytes, offset_bytes)
        addresses = None
    if runtime.torch_device_fn.current_device() == device.index:
        _launch(y, w, inv, off, out, n, h, k, local, rows, addresses)
    else:
        with runtime.torch_device_fn.device(device):
            _launch(y, w, inv, off, out, n, h, k, local, rows, addresses)
    if out is not original_out:
        with torch.no_grad():
            original_out.copy_(out)
