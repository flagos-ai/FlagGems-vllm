# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MetaX MoE unpermute with vLLM 0.32 physical-storage semantics.

Backend registration leaves NVIDIA, MUSA and PPU execution unchanged. All
arithmetic runs in Triton; PyTorch is used only for metadata and memory copies.
FP8 conversion uses software rounding without CUDA PTX. Aligned byte formats
use packed uint32 gathers; other inputs retain the raw-byte path. Separate
row schedules preserve small-token concurrency and large-row bandwidth.
FP8 lookup tables are constructed inside each CTA on every invocation; K=1
tabulates the exact weighted conversion without changing FP32 arithmetic.
Compiled launchers cache code only. A CPU metadata bridge checks fresh storage
and aliases; special inputs retain Python validation. Every call resolves its
current pointers and stream, and respects Triton launch instrumentation hooks.
"""

import logging
from threading import RLock

import torch
import triton
import triton.language as tl
from triton import knobs as triton_knobs

from flaggems_vllm import runtime
from flaggems_vllm.ops.moe_unpermute import (
    _HOST_SOURCE,
    _SUPPORTED_DTYPES,
    _available,
    _check_storage,
    _native_cast,
    _snapshot_if_overlap,
)
from flaggems_vllm.utils import libentry, libtuner


@triton.jit
def _decode_fp8(bits, E4M3: tl.constexpr):
    """Decode FP8 bytes to FP32, retaining the sign of zeros and NaNs."""
    bits = bits.to(tl.uint32)
    magnitude = bits & 127
    if E4M3:
        normal = (magnitude << 20) + (120 << 23)
        subnormal = magnitude.to(tl.float32) * 0.001953125
        value = tl.where(magnitude < 8, subnormal.to(tl.uint32, bitcast=True), normal)
        value = tl.where(magnitude == 127, 0x7FC00000, value)
    else:
        normal = (magnitude << 21) + (112 << 23)
        subnormal = magnitude.to(tl.float32) * 0.0000152587890625
        value = tl.where(magnitude < 4, subnormal.to(tl.uint32, bitcast=True), normal)
        value = tl.where(magnitude >= 124, 0x7F800000 | ((magnitude & 3) << 21), value)
    return (value | ((bits & 128) << 24)).to(tl.float32, bitcast=True)


@triton.jit
def _encode_fp8(value, E4M3: tl.constexpr):
    """Nearest-even, saturate-finite conversion, including subnormal ties."""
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
def _weighted_fma(weight, value32, acc, FP8: tl.constexpr):
    updated = tl.fma(weight, value32, acc)
    if FP8:
        nan_value = tl.where(value32 != value32, value32, weight)
        nan_value = tl.where((value32 != value32) | (weight != weight), nan_value, acc)
        updated = tl.where(
            (value32 != value32) | (weight != weight) | (acc != acc), nan_value, updated
        )
    return updated


@triton.jit
def _byte_fma(weight, value, acc, FP8: tl.constexpr, E4M3: tl.constexpr):
    if FP8:
        value32 = _decode_fp8(value, E4M3)
    else:
        value32 = (value & 255).to(tl.float32)
    return _weighted_fma(weight, value32, acc, FP8)


@triton.jit
def _lookup_fma(table, weight, bits, acc, FP8: tl.constexpr):
    if FP8:
        value = tl.gather(table, (bits & 255).to(tl.int32), axis=0)
    else:
        value = (bits & 255).to(tl.float32)
    return _weighted_fma(weight, value, acc, FP8)


@triton.jit
def _packed_step(
    table,
    Y,
    W,
    index,
    row,
    group,
    mask,
    live,
    a0,
    a1,
    a2,
    a3,
    WIDTH: tl.constexpr,
    FP8: tl.constexpr,
    E4M3: tl.constexpr,
):
    weight = tl.load(W + index, live, other=0)
    bits = tl.load(Y + row * WIDTH + group, live & mask, other=0)
    b0 = _lookup_fma(table, weight, bits, a0, FP8)
    b1 = _lookup_fma(table, weight, bits >> 8, a1, FP8)
    b2 = _lookup_fma(table, weight, bits >> 16, a2, FP8)
    b3 = _lookup_fma(table, weight, bits >> 24, a3, FP8)
    return (
        tl.where(live, b0, a0),
        tl.where(live, b1, a1),
        tl.where(live, b2, a2),
        tl.where(live, b3, a3),
    )


@triton.jit
def _unpermute_packed_kernel(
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
    FP8: tl.constexpr,
    E4M3: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1) * (B // 4) + tl.arange(0, B // 4)
    width: tl.constexpr = H // 16 * 4
    valid_rows = tl.load(OFF + L) if EP else ROWS
    if FP8:
        table = _decode_fp8(tl.arange(0, 256), E4M3)
    else:
        table = tl.full((256,), 0, tl.float32)
    a0 = tl.full((B // 4,), 0, tl.float32)
    a1 = tl.full((B // 4,), 0, tl.float32)
    a2 = tl.full((B // 4,), 0, tl.float32)
    a3 = tl.full((B // 4,), 0, tl.float32)
    for route in tl.static_range(K):
        index = token * K + route
        row = tl.load(INV + index).to(tl.int64)
        live = (row >= 0) & (row < valid_rows) & (row < ROWS)
        if EP:
            # All lanes share the route, so remote experts skip every decode,
            # weight load and FMA, including NaN and signed-zero handling.
            if live:
                a0, a1, a2, a3 = _packed_step(
                    table,
                    Y,
                    W,
                    index,
                    row,
                    group,
                    group < width,
                    True,
                    a0,
                    a1,
                    a2,
                    a3,
                    width,
                    FP8,
                    E4M3,
                )
        else:
            a0, a1, a2, a3 = _packed_step(
                table,
                Y,
                W,
                index,
                row,
                group,
                group < width,
                live,
                a0,
                a1,
                a2,
                a3,
                width,
                FP8,
                E4M3,
            )
    if FP8:
        b0 = _encode_fp8(a0, E4M3).to(tl.uint32)
        b1 = _encode_fp8(a1, E4M3).to(tl.uint32)
        b2 = _encode_fp8(a2, E4M3).to(tl.uint32)
        b3 = _encode_fp8(a3, E4M3).to(tl.uint32)
    else:
        b0 = _native_cast(a0, tl.uint8, False).to(tl.uint32)
        b1 = _native_cast(a1, tl.uint8, False).to(tl.uint32)
        b2 = _native_cast(a2, tl.uint8, False).to(tl.uint32)
        b3 = _native_cast(a3, tl.uint8, False).to(tl.uint32)
    bits = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    tl.store(OUT + token * (H // 4) + group, bits, group < width)


@triton.jit
def _unpermute_fp8_k1_kernel(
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
    FP8: tl.constexpr,
    E4M3: tl.constexpr,
    B: tl.constexpr,
):
    tl.static_assert(K == 1 and FP8)
    token = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1) * (B // 4) + tl.arange(0, B // 4)
    width: tl.constexpr = H // 16 * 4
    row = tl.load(INV + token).to(tl.int64)
    limit = tl.load(OFF + L) if EP else ROWS
    live = (row >= 0) & (row < limit) & (row < ROWS)
    if live:
        weight = tl.load(W + token)
        # K=1 applies the same exact FP32 FMA and conversion to every byte
        # in this row. Build all 256 answers inside this CTA, on each call.
        table = _encode_fp8(
            _byte_fma(
                weight, tl.arange(0, 256), tl.full((256,), 0, tl.float32), True, E4M3
            ),
            E4M3,
        ).to(tl.uint32)
        bits = tl.load(Y + row * width + group, group < width, other=0)
        b0 = tl.gather(table, (bits & 255).to(tl.int32), axis=0)
        b1 = tl.gather(table, ((bits >> 8) & 255).to(tl.int32), axis=0)
        b2 = tl.gather(table, ((bits >> 16) & 255).to(tl.int32), axis=0)
        b3 = tl.gather(table, (bits >> 24).to(tl.int32), axis=0)
        result = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    else:
        result = tl.full((B // 4,), 0, tl.uint32)
    tl.store(OUT + token * (H // 4) + group, result, group < width)


@triton.jit
def _unpermute_kernel(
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
    FP8: tl.constexpr,
    E4M3: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * B + tl.arange(0, B)
    # Native reads packed input rows but retains the full output row stride.
    width: tl.constexpr = (
        H
        // (128 // OUT.dtype.element_ty.primitive_bitwidth)
        * (128 // OUT.dtype.element_ty.primitive_bitwidth)
    )
    valid_rows = tl.load(OFF + L) if EP else ROWS
    acc = tl.full((B,), 0, tl.float32)
    for route in tl.static_range(K):
        index = token * K + route
        row = tl.load(INV + index).to(tl.int64)
        live = (row >= 0) & (row < valid_rows) & (row < ROWS)
        weight = tl.load(W + index, live, other=0)
        value = tl.load(Y + row * width + h, live & (h < width), other=0)
        if FP8:
            value32 = _decode_fp8(value, E4M3)
        else:
            value32 = value.to(tl.float32)
        updated = tl.fma(weight, value32, acc)
        if FP8:
            # Hardware NaN propagation differs; retain the native FP8 sign.
            nan_value = tl.where(value32 != value32, value32, weight)
            nan_value = tl.where(
                (value32 != value32) | (weight != weight), nan_value, acc
            )
            updated = tl.where(
                (value32 != value32) | (weight != weight) | (acc != acc),
                nan_value,
                updated,
            )
        # Skip the complete FMA for remote routes, preserving signed zero.
        acc = tl.where(live, updated, acc)
    if FP8:
        result = _encode_fp8(acc, E4M3)
    else:
        result = _native_cast(acc, OUT.dtype.element_ty, False)
    tl.store(OUT + token * H + h, result, h < width)


def _entry(config, kernel=_unpermute_kernel):
    return libentry()(
        libtuner(
            configs=runtime.get_tuned_config(config),
            key=["N", "H", "K", "EP", "FP8", "E4M3"],
        )(kernel)
    )


_unpermute = _entry("metax_moe_unpermute")
_wide_entry = _entry("metax_moe_unpermute_wide")
_row_entry = _entry("metax_moe_unpermute_row")
_parallel_row_entry = _entry("metax_moe_unpermute_parallel_row")
_large_half_entry = _entry("metax_moe_unpermute_large_half")
_medium_row_entry = _entry("metax_moe_unpermute_medium_row")
_packed_wide_entry = _entry("metax_moe_unpermute_wide", _unpermute_packed_kernel)
_packed_row_entry = _entry("metax_moe_unpermute_row", _unpermute_packed_kernel)
_fp8_k1_entry = _entry("metax_moe_unpermute_fp8_k1", _unpermute_fp8_k1_kernel)


_launchers = {}
_compile_lock = RLock()
_host_prepare = None
_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_get_current_device = getattr(
    torch._C, "_cuda_getDevice", runtime.torch_device_fn.current_device
)


def _python_metadata(*args):
    return None


def _initialize_host_prepare():
    global _host_prepare
    with _compile_lock:
        if _host_prepare is None:
            try:
                from torch.utils.cpp_extension import load_inline

                # Shared source checks only fresh CPU tensor metadata, storage
                # capacity and aliases. It neither computes nor launches kernels.
                _host_prepare = load_inline(
                    name="_fg_metax_moe_unpermute_host",
                    cpp_sources=_HOST_SOURCE,
                    extra_cflags=["-O3"],
                    with_cuda=False,
                    no_implicit_headers=True,
                ).prepare
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "MetaX metadata bridge unavailable; using Python validation: %s",
                    exc,
                )
                _host_prepare = _python_metadata


def _prepare_launcher(y, w, inv, off, out, n, h, k, local, rows, addresses, key):
    runner = _launchers.get(key)
    if runner is None:
        if _get_current_device() != out.device.index:
            with runtime.torch_device_fn.device(out.device):
                return _prepare_launcher(
                    y, w, inv, off, out, n, h, k, local, rows, addresses, key
                )
        with _compile_lock:
            runner = _launchers.get(key)
            if runner is None:
                dtype = out.dtype
                entry = _unpermute
                if n >= 512:
                    if h <= 2048:
                        entry = _wide_entry
                    elif h <= 4096:
                        entry = (
                            _parallel_row_entry
                            if k > 1
                            and dtype in (torch.float16, torch.bfloat16, torch.float32)
                            else _row_entry
                        )
                    elif dtype in (torch.float16, torch.bfloat16):
                        entry = _large_half_entry
                    elif dtype == torch.float32:
                        entry = _parallel_row_entry
                    else:
                        entry = _row_entry
                if (
                    512 <= n <= 1024
                    and h == 4096
                    and k == 2
                    and dtype in (torch.float16, torch.bfloat16)
                ):
                    entry = _medium_row_entry
                fp8 = out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
                packed = (
                    n >= 512 and out.element_size() == 1 and key[-1][0] and key[-1][-1]
                )
                if packed:
                    entry = _packed_wide_entry if h <= 2048 else _packed_row_entry
                    if fp8 and k == 1 and h >= 1024:
                        entry = _fp8_k1_entry
                e4 = out.dtype == torch.float8_e4m3fn
                if packed:
                    y = triton.reinterpret(y, tl.uint32)
                    out = triton.reinterpret(out, tl.uint32)
                elif fp8:
                    y = triton.reinterpret(y, tl.uint8)
                    out = triton.reinterpret(out, tl.uint8)
                if w.dtype != torch.float32:
                    w = triton.reinterpret(w, tl.float32)
                if inv.dtype != torch.int32:
                    inv = triton.reinterpret(inv, tl.int32)
                if off is not None and off.dtype != torch.int64:
                    off = triton.reinterpret(off, tl.int64)
                constants = (n, h, k, local, off is not None, rows, fp8, e4)
                grid_fn = lambda meta: (n, triton.cdiv(h, meta["B"]), 1)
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
                runner.grid = grid_fn(meta)
                launcher = compiled.run
                direct = (
                    type(launcher).__module__ == "triton.backends.metax.driver"
                    and type(launcher).__name__ == "MacaLauncher"
                    and getattr(launcher, "global_scratch_size", 1) == 0
                    and getattr(launcher, "profile_scratch_size", 1) == 0
                    and not any(
                        str(s).startswith("tensordesc")
                        for s in compiled.src.signature.values()
                    )
                )
                runner.native_launch = launcher.launch if direct else None
                # MACA's ABI includes global/profile scratch before metadata.
                runner.native_args = (
                    compiled.function,
                    None,
                    None,
                    compiled.packed_metadata,
                    None,
                    None,
                    None,
                )
                runner.launch_config = dict(
                    kernel=compiled.name, grid=runner.grid, **meta
                )
                if len(_launchers) >= 1024:
                    _launchers.clear()
                _launchers[key] = runner
    return runner


def _run_prepared(runner, addresses, device):
    if _get_current_device() != device:
        with runtime.torch_device_fn.device(device):
            return _run_prepared(runner, addresses, device)
    stream = (
        _get_raw_stream(device)
        if _get_raw_stream is not None
        else runtime.torch_device_fn.current_stream(device).cuda_stream
    )
    args = (*addresses, *runner.constants)
    enter = triton_knobs.runtime.launch_enter_hook
    exit = triton_knobs.runtime.launch_exit_hook
    if (
        runner.native_launch is not None
        and (enter is None or type(enter) is triton_knobs.HookChain and not enter.calls)
        and (exit is None or type(exit) is triton_knobs.HookChain and not exit.calls)
    ):
        runner.native_launch(*runner.grid, stream, *runner.native_args, *args)
    else:
        runner(*args, stream=stream)


def _launch(y, w, inv, off, out, n, h, k, local, rows):
    addresses = (
        y.data_ptr(),
        w.data_ptr(),
        inv.data_ptr(),
        off.data_ptr() if off is not None else None,
        out.data_ptr(),
    )
    key = (
        out.device.index,
        out.dtype,
        n,
        h,
        k,
        local,
        off is not None,
        rows,
        tuple(p % 16 == 0 if p is not None else None for p in addresses),
    )
    runner = _prepare_launcher(
        y, w, inv, off, out, n, h, k, local, rows, addresses, key
    )
    _run_prepared(runner, addresses, out.device.index)


def moe_unpermute(
    out: torch.Tensor,
    permuted_hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_permuted_idx: torch.Tensor,
    expert_first_token_offset: torch.Tensor | None = None,
) -> None:
    """Write the FP32 weighted expert reduction to ``out`` on MetaX.

    Supports FP16/BF16/FP32, FP8 E4M3FN/E5M2 and UINT8. As in native vLLM,
    physical storage is read linearly, independently of logical strides.
    Metadata bytes are interpreted as FP32 weights, int32 indices and int64
    offsets. Overlapping reads are copied before writing the output. Empty
    N/H is a no-op; K=0 writes zeros. No backward formula is provided.
    """
    if runtime.device.vendor_name == "metax":
        if _host_prepare is None:
            _initialize_host_prepare()
        prepared = _host_prepare(
            out,
            permuted_hidden_states,
            topk_weights,
            inv_permuted_idx,
            expert_first_token_offset,
        )
        if prepared is not None:
            key, addresses = prepared
            runner = _launchers.get(key)
            if runner is None:
                runner = _prepare_launcher(
                    permuted_hidden_states,
                    topk_weights,
                    inv_permuted_idx,
                    expert_first_token_offset,
                    out,
                    key[2],
                    key[3],
                    key[4],
                    key[5],
                    key[7],
                    addresses,
                    key,
                )
            _run_prepared(runner, addresses, key[0])
            return
    y, w, inv, off = (
        permuted_hidden_states,
        topk_weights,
        inv_permuted_idx,
        expert_first_token_offset,
    )
    k = w.size(1)
    assert (
        y.size(-1) * y.element_size()
    ) % 16 == 0, "unpermue kernel need hidden dim align to 16B"
    if y.dtype != out.dtype:
        raise RuntimeError("permuted_hidden_states dtype must be same as hidden_states")
    dtype = out.dtype
    if dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError("[moe permute]data type dispatch fail!")
    if runtime.device.vendor_name != "metax" or out.device.type != "cuda":
        raise NotImplementedError("MetaX moe_unpermute requires MetaX hardware")
    device = out.device
    if (
        y.device != device
        or w.device != device
        or inv.device != device
        or (off is not None and off.device != device)
    ):
        raise NotImplementedError("native cross-device raw-pointer access is undefined")

    # Match native dispatch normalization using preserve-format memory copies.
    original_out = out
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
    if h % 4:
        raise NotImplementedError(
            "native CUDA asserts that output width is divisible by 4"
        )
    width = h // (16 // size) * (16 // size)
    if width == 0:
        return
    y_bytes = _available(y)
    rows = y_bytes // (width * size)
    local = 0 if off is None else off.size(0) - 1
    if local < 0:
        raise NotImplementedError("native expert offset index precedes backing storage")
    weights_bytes, inverse_bytes = n * k * 4, n * k * 4
    offset_bytes = 0 if off is None else (local + 1) * 8
    _check_storage(w, weights_bytes)
    _check_storage(inv, inverse_bytes)
    if off is not None:
        _check_storage(off, offset_bytes)

    target = out.data_ptr()
    y = _snapshot_if_overlap(y, target, output_bytes, y_bytes)
    w = _snapshot_if_overlap(w, target, output_bytes, weights_bytes)
    inv = _snapshot_if_overlap(inv, target, output_bytes, inverse_bytes)
    if off is not None:
        off = _snapshot_if_overlap(off, target, output_bytes, offset_bytes)
    _launch(y, w, inv, off, out, n, h, k, local, rows)
    if out is not original_out:
        with torch.no_grad():
            original_out.copy_(out)
