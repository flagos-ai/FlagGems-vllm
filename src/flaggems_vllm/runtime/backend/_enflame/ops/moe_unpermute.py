# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""vLLM 0.32 MoE reduction, including native storage semantics."""

import logging
from contextlib import nullcontext
from threading import RLock

import torch
import triton
import triton.language as tl
from triton import knobs as triton_knobs

from flaggems_vllm import runtime
from flaggems_vllm.ops.fp8_storage import decode_e4m3fn
from flaggems_vllm.utils import libentry, libtuner

_HYGON = tl.constexpr(runtime.device.vendor_name == "hygon")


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
def _native_cast(value, TYPE: tl.constexpr, USE_PTX: tl.constexpr):
    if not USE_PTX:
        if TYPE == tl.float8e4nv or TYPE == tl.float8e5:
            maximum: tl.constexpr = 448.0 if TYPE == tl.float8e4nv else 57344.0
            saturated = tl.minimum(tl.maximum(value, -maximum), maximum)
            saturated = tl.where(value != value, value, saturated)
            converted = saturated.to(TYPE, fp_downcast_rounding="rtne")
            # MUSA's FP8 intrinsics canonicalize NaNs to positive. Preserve
            # the reference's NaN sign explicitly in the stored FP8 byte.
            sign = (value.to(tl.uint32, bitcast=True) >> 24) & 0x80
            bits = tl.where(
                value != value, sign | 0x7F, converted.to(tl.uint8, bitcast=True)
            ).to(tl.uint8)
            return bits.to(TYPE, bitcast=True)
        elif TYPE == tl.uint8:
            # Convert only in-range values, then supply u32 saturation before
            # narrowing. 2**32-1 itself is not representable in float32.
            nonnegative = tl.maximum(value, 0.0)
            overflow = nonnegative >= 4294967296.0
            safe = tl.where(overflow | (value != value), 0.0, nonnegative)
            integer = safe.to(tl.uint32)
            integer = tl.where(overflow, 0xFFFFFFFF, integer).to(tl.uint32)
            return integer.to(tl.uint8)
        else:
            if TYPE == tl.float16 and _HYGON:
                # An empty tied-register asm keeps the rounded FP32 value live.
                # Otherwise HCU can fuse the FMA and cast into v_fma_mixlo_f16,
                # which rounds directly to FP16 at a midpoint.
                value = tl.inline_asm_elementwise(
                    "", "=v,0", [value], dtype=tl.float32, is_pure=True, pack=1
                )
            return value.to(TYPE)

    # CUDA __nv_fp8 constructors use round-to-nearest, saturate-finite. Plain
    # Triton casts need not use that overflow policy. Duplicate into a packed
    # PTX conversion and retain the low byte (also preserves native NaN bits).
    if TYPE == tl.float8e4nv:
        bits = tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $1;",
            constraints="=h,f",
            args=[value],
            dtype=tl.uint16,
            is_pure=True,
            pack=1,
        )
        return bits.to(tl.uint8).to(TYPE, bitcast=True)
    elif TYPE == tl.float8e5:
        bits = tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e5m2x2.f32 $0, $1, $1;",
            constraints="=h,f",
            args=[value],
            dtype=tl.uint16,
            is_pure=True,
            pack=1,
        )
        return bits.to(tl.uint8).to(TYPE, bitcast=True)
    elif TYPE == tl.uint8:
        # Match CUDA static_cast<uint8_t>(float): convert to u32 then narrow.
        return tl.inline_asm_elementwise(
            "cvt.rzi.u32.f32 $0, $1;",
            constraints="=r,f",
            args=[value],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        ).to(tl.uint8)
    else:
        return value.to(TYPE)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("moe_unpermute"),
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
    CAST_MODE: tl.constexpr,
    B: tl.constexpr,
):
    # Portable backends pass False. Ampere uses byte storage for E4M3
    # and supports E5M2 loads, but lacks both packed PTX conversions.
    USE_PTX: tl.constexpr = CAST_MODE != 0
    SOFT_FP8: tl.constexpr = CAST_MODE == 2
    E4M3: tl.constexpr = SOFT_FP8 and OUT.dtype.element_ty == tl.uint8
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * B + tl.arange(0, B)
    width: tl.constexpr = (
        H
        // (128 // OUT.dtype.element_ty.primitive_bitwidth)
        * (128 // OUT.dtype.element_ty.primitive_bitwidth)
    )
    if EP:
        # GCU scalar i64 pointer loads advance by 16 bytes; read both i32 halves.
        lo = tl.load(OFF + 2 * L).to(tl.uint32, bitcast=True).to(tl.int64)
        hi = tl.load(OFF + 2 * L + 1).to(tl.int64)
        valid_rows = (hi << 32) | lo
    else:
        valid_rows = ROWS
    acc = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(K):
        index = token * K + j
        row = tl.load(INV + index).to(tl.int64)
        valid = (row >= 0) & (row < valid_rows) & (row < ROWS)
        weight = tl.load(W + index, valid, other=0)
        value = tl.load(Y + row * width + h, valid & (h < width), other=0.0)
        if E4M3:
            value32 = decode_e4m3fn(value)
        else:
            value32 = value.to(tl.float32)
        if not USE_PTX and (
            OUT.dtype.element_ty == tl.float8e4nv or OUT.dtype.element_ty == tl.float8e5
        ):
            sign = (value.to(tl.uint8, bitcast=True).to(tl.uint32) & 0x80) << 24
            signed_nan = (sign | 0x7FC00000).to(tl.float32, bitcast=True)
            # GCU miscompiles bool OR of fp8-derived masks with scalar bools.
            is_nan_i = (value32 != value32).to(tl.int32)
            value32 = tl.where(is_nan_i != 0, signed_nan, value32)
        updated = tl.fma(weight, value32, acc)
        if not USE_PTX and (
            OUT.dtype.element_ty == tl.float8e4nv or OUT.dtype.element_ty == tl.float8e5
        ):
            w_nan_i = (weight != weight).to(tl.int32)
            any_nan_i = is_nan_i + w_nan_i
            nan_value = tl.where(is_nan_i != 0, value32, weight)
            nan_value = tl.where(any_nan_i != 0, nan_value, acc)
            acc_nan_i = (acc != acc).to(tl.int32)
            updated = tl.where(any_nan_i + acc_nan_i != 0, nan_value, updated)
        # Native skips the whole FMA on remote routes, including signed zeros.
        acc = tl.where(valid, updated, acc)
    if SOFT_FP8:
        # CUDA FMA canonicalizes NaNs regardless of the incoming FP8 sign.
        bits = tl.where(acc != acc, 0x7F, _encode_fp8(acc, E4M3))
        result = bits.to(tl.uint8).to(OUT.dtype.element_ty, bitcast=True)
        tl.store(OUT + token * H + h, result, h < width)
    else:
        tl.store(
            OUT + token * H + h,
            _native_cast(acc, OUT.dtype.element_ty, USE_PTX),
            h < width,
        )


def _materialize_lazy_view(tensor):
    # torch_gcu keeps lazy neg/conj bits through clone; CPU copy resolves them.
    return tensor.cpu().to(tensor.device)


def _available(tensor):
    return (
        tensor.untyped_storage().nbytes()
        - tensor.storage_offset() * tensor.element_size()
    )


def _check_storage(tensor, required):
    offset = tensor.storage_offset()
    if offset:
        required += offset * tensor.element_size()
    if tensor.untyped_storage().nbytes() < required:
        raise NotImplementedError("native raw-pointer access exceeds backing storage")


def _snapshot_if_overlap(tensor, target, output_bytes, read_bytes):
    # Recheck actual pointers every invocation: equal shapes do not imply the
    # same storage or alias relationship. The output pointer is shared below.
    start = tensor.data_ptr()
    if read_bytes and start < target + output_bytes and target < start + read_bytes:
        count = (read_bytes + tensor.element_size() - 1) // tensor.element_size()
        return tensor.as_strided((count,), (1,)).clone()
    return tensor


# Cache compiled code, never tensor identities or streams. The public entry
# checks current storage and overlaps before resolving a launcher.
_nvidia_launchers = {}
_compile_lock = RLock()
_host_prepare = None
_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_get_current_device = getattr(
    torch._C, "_cuda_getDevice", runtime.torch_device_fn.current_device
)


# CPU metadata only: no tensor compute, device allocation or kernel launch.
# Keep the optional bridge in this module, like the existing PPU implementation.
_HOST_SOURCE = r"""
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FlagOS Contributors
// Host metadata only. No tensor compute or CUDA launch.

#include <torch/csrc/autograd/python_variable.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <limits>

namespace py = pybind11;

static bool plain_tensor(py::handle obj) {
    // Tensor subclasses can override Python metadata access. Keep their
    // existing Python entry semantics rather than bypassing those overrides.
    return THPVariable_CheckExact(obj.ptr());
}

static int64_t available(const at::Tensor& t) {
    const __int128 bytes = static_cast<__int128>(t.storage().nbytes())
        - static_cast<__int128>(t.storage_offset()) * t.element_size();
    if (bytes < 0 || bytes > std::numeric_limits<int64_t>::max()) return -1;
    return static_cast<int64_t>(bytes);
}

static bool readable(const at::Tensor& t, __int128 bytes) {
    return bytes >= 0 && bytes <= available(t);
}

static py::object prepare(py::handle out_obj, py::handle y_obj,
                          py::handle w_obj, py::handle inv_obj,
                          py::handle off_obj) {
    const bool ep = !off_obj.is_none();
    if (!plain_tensor(out_obj) || !plain_tensor(y_obj)
        || !plain_tensor(w_obj) || !plain_tensor(inv_obj)
        || (ep && !plain_tensor(off_obj))) return py::none();
    const auto& out = THPVariable_Unpack(out_obj.ptr());
    const auto& y = THPVariable_Unpack(y_obj.ptr());
    const auto& w = THPVariable_Unpack(w_obj.ptr());
    const auto& inv = THPVariable_Unpack(inv_obj.ptr());
    const at::Tensor* off = ep ? &THPVariable_Unpack(off_obj.ptr()) : nullptr;
    if (!out.is_cuda() || out.dim() < 2 || y.dim() < 1 || w.dim() < 2
        || (ep && off->dim() < 1)) return py::none();
    for (const at::Tensor* t : {&out, &y, &w, &inv, off}) {
        if (!t) continue;
        if (t->device() != out.device() || t->layout() != c10::kStrided
            || t->is_neg() || t->is_conj()) return py::none();
    }
    if (y.scalar_type() != out.scalar_type()) return py::none();
    switch (out.scalar_type()) {
        case at::ScalarType::Half:
        case at::ScalarType::BFloat16:
        case at::ScalarType::Float:
        case at::ScalarType::Float8_e4m3fn:
        case at::ScalarType::Float8_e5m2:
        case at::ScalarType::Byte: break;
        default: return py::none();
    }
    const int64_t n = out.size(0), h = out.size(1), k = w.size(1);
    const int64_t size = out.element_size();
    if ((static_cast<__int128>(y.size(-1)) * size) % 16 != 0
        || n == 0 || h == 0 || h % 4 != 0) return py::none();
    const int64_t width = h / (16 / size) * (16 / size);
    if (width == 0) return py::none();
    const int64_t local = ep ? off->size(0) - 1 : 0;
    if (local < 0) return py::none();
    const __int128 output_bytes = static_cast<__int128>(n) * h * size;
    const __int128 route_bytes = static_cast<__int128>(n) * k * 4;
    const __int128 offset_bytes = ep ? (static_cast<__int128>(local) + 1) * 8 : 0;
    const int64_t y_bytes = available(y);
    if (y_bytes < 0 || !readable(out, output_bytes)
        || !readable(w, route_bytes) || !readable(inv, route_bytes)
        || (ep && !readable(*off, offset_bytes))) return py::none();
    const int64_t rows = y_bytes / (static_cast<__int128>(width) * size);
    const uintptr_t yp = reinterpret_cast<uintptr_t>(y.const_data_ptr());
    const uintptr_t wp = reinterpret_cast<uintptr_t>(w.const_data_ptr());
    const uintptr_t ip = reinterpret_cast<uintptr_t>(inv.const_data_ptr());
    const uintptr_t op = ep ? reinterpret_cast<uintptr_t>(off->const_data_ptr()) : 0;
    const uintptr_t target = reinterpret_cast<uintptr_t>(out.const_data_ptr());
    const __int128 end = static_cast<__int128>(target) + output_bytes;
    auto overlaps = [&](uintptr_t ptr, __int128 bytes) {
        return bytes > 0 && ptr < end
            && target < static_cast<__int128>(ptr) + bytes;
    };
    if (overlaps(yp, y_bytes) || overlaps(wp, route_bytes)
        || overlaps(ip, route_bytes) || overlaps(op, offset_bytes)) return py::none();
    py::object off_address = ep ? py::object(py::int_(op)) : py::none();
    py::object off_alignment = ep ? py::object(py::bool_(op % 16 == 0)) : py::none();
    auto addresses = py::make_tuple(yp, wp, ip, off_address, target);
    auto alignment = py::make_tuple(yp % 16 == 0, wp % 16 == 0, ip % 16 == 0,
                                     off_alignment, target % 16 == 0);
    auto key = py::make_tuple(out.device().index(), out_obj.attr("dtype"),
                             n, h, k, local, ep, rows, alignment);
    return py::make_tuple(key, addresses);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prepare", &prepare);
}
"""


def _python_metadata(*args):
    return None


def _initialize_host_prepare():
    """Optional CPU metadata bridge; the existing Python path remains complete."""
    global _host_prepare
    with _compile_lock:
        if _host_prepare is None:
            try:
                from torch.utils.cpp_extension import load_inline

                _host_prepare = load_inline(
                    name="_fg_nvidia_moe_unpermute_host",
                    cpp_sources=_HOST_SOURCE,
                    extra_cflags=["-O3"],
                    with_cuda=False,
                    no_implicit_headers=True,
                ).prepare
            except Exception as exc:
                # A compiler is optional. No native/torch compute fallback.
                logging.getLogger(__name__).warning(
                    "NVIDIA moe_unpermute metadata bridge unavailable; "
                    "using Python validation: %s",
                    exc,
                )
                _host_prepare = _python_metadata


def _prepare_nvidia_launcher(
    y, w, inv, off, out, n, h, k, local, rows, addresses, key=None
):
    ep = off is not None
    # Match LibEntry's tensor pointer specialization, including raw metadata
    # with unusual storage offsets. Dtypes are normalized only on a cold call.
    if key is None:
        alignment = tuple(p % 16 == 0 if p is not None else None for p in addresses)
        key = (out.device.index, out.dtype, n, h, k, local, ep, rows, alignment)
    runner = _nvidia_launchers.get(key)
    if runner is None:
        if _get_current_device() != out.device.index:
            with runtime.torch_device_fn.device(out.device):
                return _prepare_nvidia_launcher(
                    y, w, inv, off, out, n, h, k, local, rows, addresses, key
                )
        with _compile_lock:
            runner = _nvidia_launchers.get(key)
            if runner is None:
                if w.dtype != torch.float32:
                    w = triton.reinterpret(w, tl.float32)
                if inv.dtype != torch.int32:
                    inv = triton.reinterpret(inv, tl.int32)
                if ep and off.dtype != torch.int64:
                    off = triton.reinterpret(off, tl.int64)
                cast_mode = 1
                if out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and (
                    torch.cuda.get_device_capability(out.device) < (8, 9)
                ):
                    cast_mode = 2
                    if out.dtype == torch.float8_e4m3fn:
                        y = triton.reinterpret(y, tl.uint8)
                        out = triton.reinterpret(out, tl.uint8)
                constants = (n, h, k, local, ep, rows, cast_mode)
                grid_fn = lambda meta: (n, triton.cdiv(h, meta["B"]), 1)
                compiled, meta = _unpermute.run(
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
                grid = grid_fn(meta)
                runner = compiled[grid]
                runner.constants = (*constants, meta["B"])
                runner.grid = grid
                launcher = compiled.run
                # CUDA's native launcher has a stable fast binding for plain
                # pointer kernels. Keep the full Triton path for descriptors,
                # scratch, instrumentation and versions with a different ABI.
                direct = (
                    getattr(launcher, "global_scratch_size", 1) == 0
                    and getattr(launcher, "profile_scratch_size", 1) == 0
                    and hasattr(launcher, "arg_annotations")
                    and hasattr(launcher, "kernel_signature")
                    and not any(
                        str(s).startswith("tensordesc")
                        for s in compiled.src.signature.values()
                    )
                )
                runner.native_launch = launcher.launch if direct else None
                runner.native_args = (
                    compiled.function,
                    getattr(launcher, "launch_cooperative_grid", False),
                    getattr(launcher, "launch_pdl", False),
                    compiled.packed_metadata,
                    None,
                    None,
                    None,
                    None,
                    None,
                    getattr(launcher, "arg_annotations", None),
                    getattr(launcher, "kernel_signature", None),
                )
                if len(_nvidia_launchers) >= 1024:
                    _nvidia_launchers.clear()
                _nvidia_launchers[key] = runner
    return runner


def _launch_nvidia(y, w, inv, off, out, n, h, k, local, rows, addresses):
    runner = _prepare_nvidia_launcher(
        y, w, inv, off, out, n, h, k, local, rows, addresses
    )
    _run_prepared_nvidia(runner, addresses, out.device.index)


def _run_prepared_nvidia(runner, addresses, device):
    if _get_current_device() != device:
        with runtime.torch_device_fn.device(device):
            return _run_prepared_nvidia(runner, addresses, device)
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
        runner.native_launch(*runner.grid, stream, *runner.native_args, args)
    else:
        runner(*args, stream=stream)


_SUPPORTED_DTYPES = frozenset(
    (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.uint8,
    )
)


def _moe_unpermute(
    out: torch.Tensor,
    permuted_hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_permuted_idx: torch.Tensor,
    expert_first_token_offset: torch.Tensor | None = None,
) -> None:
    """Write the native vLLM 0.32 weighted expert reduction to ``out``.

    Supports FP16/BF16/FP32, FP8 E4M3FN/E5M2 and UINT8. FP8 output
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
    if runtime.device.vendor_name == "nvidia":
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
            runner = _nvidia_launchers.get(key)
            if runner is None:
                runner = _prepare_nvidia_launcher(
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
            _run_prepared_nvidia(runner, addresses, key[0])
            return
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
    if not (
        (vendor in ("nvidia", "hygon") and out.device.type == "cuda")
        or (vendor == "mthreads" and out.device.type == "musa")
        or (vendor == "ascend" and out.device.type == "npu")
        or (vendor == "enflame" and out.device.type == "gcu")
    ):
        raise NotImplementedError("moe_unpermute requires a supported accelerator")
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
        out = _materialize_lazy_view(out)
    if y.is_neg():
        if vendor == "ascend":
            from flaggems_vllm.runtime.backend._ascend.ops.moe_unpermute import (
                materialize_negative,
            )

            y = materialize_negative(y)
        else:
            y = _materialize_lazy_view(y)
    if w.is_neg() or w.is_conj():
        w = _materialize_lazy_view(w)
    if inv.is_neg() or inv.is_conj():
        inv = _materialize_lazy_view(inv)
    if off is not None and (off.is_neg() or off.is_conj()):
        off = _materialize_lazy_view(off)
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
        yp, wp, ip = y.data_ptr(), w.data_ptr(), inv.data_ptr()
        op = off.data_ptr() if off is not None else 0
    if vendor == "nvidia":
        addresses = (yp, wp, ip, op if off is not None else None, target)
        if _get_current_device() == device.index:
            _launch_nvidia(y, w, inv, off, out, n, h, k, local, rows, addresses)
        else:
            with runtime.torch_device_fn.device(device):
                _launch_nvidia(y, w, inv, off, out, n, h, k, local, rows, addresses)
    elif vendor == "ascend":
        from flaggems_vllm.runtime.backend._ascend.ops.moe_unpermute import launch

        w = w if w.dtype == torch.float32 else triton.reinterpret(w, tl.float32)
        inv = inv if inv.dtype == torch.int32 else triton.reinterpret(inv, tl.int32)
        if off is not None and off.dtype != torch.int64:
            off = triton.reinterpret(off, tl.int64)
        guard = (
            nullcontext()
            if runtime.torch_device_fn.current_device() == device.index
            else runtime.torch_device_fn.device(device)
        )
        with guard:
            launch(y, w, inv, off, out, n, h, k, local, rows)
    else:
        # Native metadata dtypes need no TensorWrapper allocation. Raw-byte
        # reinterpretation remains available for the native storage edge cases.
        w = w if w.dtype == torch.float32 else triton.reinterpret(w, tl.float32)
        inv = inv if inv.dtype == torch.int32 else triton.reinterpret(inv, tl.int32)
        if off is not None and off.dtype != torch.int32:
            off = triton.reinterpret(off, tl.int32)
        guard = (
            nullcontext()
            if runtime.torch_device_fn.current_device() == device.index
            else runtime.torch_device_fn.device(device)
        )
        with guard:
            _unpermute.run(
                y,
                w,
                inv,
                off,
                out,
                n,
                h,
                k,
                local,
                off is not None,
                rows,
                vendor == "nvidia",
                grid=lambda meta: (n, triton.cdiv(h, meta["B"])),
                enable_fp_fusion=True,
                warmup=False,
            )
    if out is not original_out:
        with torch.no_grad():
            original_out.copy_(out)


if runtime.device.vendor_name == "ascend":
    from flaggems_vllm.runtime.backend._ascend.ops.moe_unpermute import moe_unpermute
else:
    moe_unpermute = _moe_unpermute
