# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""DeepSeek V4 K-cache insertion with OCP E4M3 byte encoding on Ascend."""

import logging
import os
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

from flaggems_vllm.ops.quantize_and_insert_k_cache import _storage_may_alias
from flaggems_vllm.runtime.backend._ascend.fused.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (
    _ue8m0_scale,
)
from flaggems_vllm.runtime.backend._ascend.ops.per_token_group_quant_fp8 import (
    _f32_to_fp8_e4m3fn,
)


@triton.jit
def _insert(K, CACHE, SLOTS, N, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    for token in range(tl.program_id(0), N, tl.num_programs(0)):
        slot = tl.load(SLOTS + token)
        if slot != -1:
            page = CACHE + (slot // BLOCK).to(tl.int64) * STRIDE
            pos = slot % BLOCK
            data = page + pos * 576
            scales = page + BLOCK * 576 + pos * 8
            row = K + token * 512
            # Native group-by-group ordering also applies when K aliases CACHE.
            for group in tl.static_range(7):
                offsets = group * 64 + tl.arange(0, 64)
                x = tl.load(row + offsets).to(tl.float32)
                mag = tl.where(x == x, tl.abs(x), 0.0)
                amax = tl.maximum(tl.max(mag, 0), 1e-4)
                scale, code = _ue8m0_scale(amax / 448.0)
                y = x / scale
                y = tl.where(y == y, tl.clamp(y, -448.0, 448.0), -448.0)
                tl.store(data + offsets, _f32_to_fp8_e4m3fn(y))
                tl.store(scales + group, code.to(tl.uint8))
            tl.store(scales + 7, 0)
            # Write the original BF16 bit patterns using byte pointers. This
            # also supports narrow cache views and nonstandard page strides.
            for first in tl.static_range(0, 64, 16):
                bits = tl.load(row + 448 + first + tl.arange(0, 16)).to(
                    tl.uint16, bitcast=True
                )
                payload = tl.interleave(bits.to(tl.uint8), (bits >> 8).to(tl.uint8))
                tl.store(data + 448 + first * 2 + tl.arange(0, 32), payload)


@triton.jit
def _insert_one(K, CACHE, SLOTS, token, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    columns = tl.arange(0, 512)
    groups = tl.arange(0, 8)
    slot = tl.load(SLOTS + token)
    if slot != -1:
        page = CACHE + (slot // BLOCK).to(tl.int64) * STRIDE
        pos = slot % BLOCK
        data = page + pos * 576
        row = K + token * 512
        x = tl.reshape(tl.load(row + columns).to(tl.float32), (8, 64))
        magnitude = tl.where(x == x, tl.abs(x), 0.0)
        amax = tl.maximum(tl.max(magnitude, axis=1), 1e-4)
        scale, code = _ue8m0_scale(amax / 448.0)
        y = tl.reshape(x / scale[:, None], (512,))
        y = tl.where(y == y, tl.clamp(y, -448.0, 448.0), -448.0)
        tl.store(data + columns, _f32_to_fp8_e4m3fn(y), columns < 448)
        tl.store(
            page + BLOCK * 576 + pos * 8 + groups,
            tl.where(groups < 7, code, 0).to(tl.uint8),
        )
        bits = tl.load(row + 448 + tl.arange(0, 64)).to(tl.uint16, bitcast=True)
        payload = tl.interleave(bits.to(tl.uint8), (bits >> 8).to(tl.uint8))
        tl.store(data + 448 + tl.arange(0, 128), payload)


@triton.jit
def _insert_grouped(K, CACHE, SLOTS, N, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    for token in range(tl.program_id(0), N, tl.num_programs(0)):
        _insert_one(K, CACHE, SLOTS, token, BLOCK, STRIDE)


@triton.jit
def _insert_decode(K, CACHE, SLOTS, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    _insert_one(K, CACHE, SLOTS, tl.program_id(0), BLOCK, STRIDE)


def _decode_schedule(device, n, block, stride):
    if torch.npu.is_current_stream_capturing():
        return None
    return _compile_decode(device, n, block, stride)


@lru_cache(64)
def _compile_decode(device, n, block, stride):
    from triton.backends.ascend import utils

    compiled = _insert_decode.warmup(
        torch.bfloat16,
        torch.uint8,
        torch.int64,
        block,
        stride,
        grid=(n,),
        enable_auto_blockify=False,
    )
    md, launcher = compiled.metadata, compiled.run
    pointers = [t for t in compiled.src.signature.values() if t != "constexpr"]
    # Only this FlagTree SIMD ABI accepts the queue arguments in the C++ bridge.
    if (
        not md.arch.startswith("Ascend910B")
        or type(launcher).__module__ != "triton.backends.ascend.driver"
        or not utils.triton_support_ffts()
        or md.mix_mode != "aiv"
        or md.force_simt_only
        or md.enable_auto_blockify is not False
        or md.debug
        or launcher.compile_only
        or launcher.enable_msprof_register_tensor
        or getattr(md, "debug_enabled", False)
        or getattr(md, "instrumentation_mode", "")
        or getattr(md, "workspace_size", 0)
        or getattr(md, "lock_num", 0)
        or pointers != ["*bf16", "*u8", "*i64"]
    ):
        return None
    return compiled, compiled.function


_DECODE_LAUNCH_SOURCE = r"""// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FlagOS Contributors
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <pybind11/pybind11.h>
#include <runtime/runtime/rt.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace py = pybind11;

// The compiled kernel has three tensor pointers. Page size and stride are
// constexpr. The Python scheduler verifies the FFTS SIMD ABI before use.
struct Args {
    uint64_t control{};
    void *lock{}, *workspace{};
    const void *k{}, *cache{}, *slots{};
    uint32_t grid_x{}, grid_y{1}, grid_z{1};
};
static_assert(offsetof(Args, grid_x) == 6 * sizeof(uint64_t));
static_assert(sizeof(Args) == 64);

struct Plan {
    std::array<int64_t, 4> key{};
    py::object owner;
    const void* function{};
};

static bool launch(Plan& plan, py::handle k, py::handle cache, py::handle slots,
                   int64_t block, py::handle schedule) {
    if (!THPVariable_CheckExact(k.ptr()) || !THPVariable_CheckExact(cache.ptr()) ||
        !THPVariable_CheckExact(slots.ptr())) return false;
    const auto& x = THPVariable_Unpack(k.ptr());
    const auto& dst = THPVariable_Unpack(cache.ptr());
    const auto& idx = THPVariable_Unpack(slots.ptr());
    if (x.device().type() != c10::DeviceType::PrivateUse1 ||
        dst.device() != x.device() || idx.device() != x.device() ||
        x.scalar_type() != at::kBFloat16 || dst.scalar_type() != at::kByte ||
        idx.scalar_type() != at::kLong || x.dim() != 2 || x.size(1) != 512 ||
        dst.dim() != 2 || idx.dim() != 1 || !x.is_contiguous() ||
        !dst.is_contiguous() || !idx.is_contiguous()) return false;
    const int64_t n = idx.size(0), stride = dst.stride(0);
    if (n < 1 || n > 8 || n > x.size(0) || block <= 0 ||
        block > stride / 584 || stride != dst.size(1)) return false;

    const auto input = reinterpret_cast<uintptr_t>(x.const_data_ptr());
    const auto output = reinterpret_cast<uintptr_t>(dst.const_data_ptr());
    const auto mapping = reinterpret_cast<uintptr_t>(idx.const_data_ptr());
    const auto end = output + dst.nbytes();
    if (((input | output | mapping) & 15) ||
        (input < end && output < input + n * 1024) ||
        (mapping < end && output < mapping + n * sizeof(int64_t))) return false;

    auto stream = c10_npu::getCurrentNPUStream();
    if (stream.device_index() != x.get_device()) return false;
    std::array<int64_t, 4> key{x.get_device(), n, block, stride};
    if (!plan.owner || plan.key != key) {
        auto compiled = schedule(key[0], n, block, stride);
        if (compiled.is_none()) return false;
        auto desc = compiled.cast<py::tuple>();
        plan.function = reinterpret_cast<const void*>(desc[1].cast<uintptr_t>());
        plan.owner = desc[0];
        plan.key = key;
    }
    Args args;
    args.k = reinterpret_cast<const void*>(input);
    args.cache = reinterpret_cast<const void*>(output);
    args.slots = reinterpret_cast<const void*>(mapping);
    args.grid_x = static_cast<uint32_t>(n);
    const auto function = plan.function;
    const auto raw_stream = stream.stream(false);
    static const std::string op_name("flaggems_quantize_and_insert_k_cache");
    at_npu::native::OpCommand::RunOpApiV3(
        op_name, [args, function, raw_stream]() mutable -> int {
            uint32_t length = 0;
            auto status = rtGetC2cCtrlAddr(&args.control, &length);
            if (status != RT_ERROR_NONE) return status;
            return rtKernelLaunch(function, args.grid_x, &args, sizeof(args), nullptr, raw_stream);
        }, false, &stream);
    return true;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    auto plan = std::make_shared<Plan>();
    m.def("launch", [plan](py::handle k, py::handle cache, py::handle slots,
                           int64_t block, py::handle schedule) {
        return launch(*plan, k, cache, slots, block, schedule);
    });
}
"""


@lru_cache(1)
def _decode_launcher():
    if (
        triton.__version__ != "3.5.1"
        or os.getenv("TRITON_ENABLE_TASKQUEUE", "true").lower() not in {"true", "1"}
        or any(
            os.getenv(k, "").lower() in {"1", "true"}
            for k in (
                "TRITON_DEVICE_PRINT",
                "TRITON_ENABLE_SANITIZER",
                "TRITON_INTERPRET",
            )
        )
    ):
        return None
    from inspect import signature

    from torch.utils.cpp_extension import load_inline

    cann = Path(
        os.getenv("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    )
    npu = Path(torch_npu.__file__).parent
    # Older torch versions always prepend torch/extension.h.
    header_options = (
        {"no_implicit_headers": True}
        if "no_implicit_headers" in signature(load_inline).parameters
        else {}
    )
    try:
        return load_inline(
            name="_fg_ascend_k_cache_launch",
            cpp_sources=_DECODE_LAUNCH_SOURCE,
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
            **header_options,
        ).launch
    except (OSError, RuntimeError, ImportError) as exc:
        logging.getLogger(__name__).warning("Using standard Triton launch: %s", exc)
        return None


# The FlagTree 3.5 launcher accepts constexpr slots and an explicit stream.
# Cache compiled code only. Every launch uses this call's pointers and stream.
_launchers = {}


def _launch(kernel, k, cache, slots, n, block):
    stride = cache.stride(0)
    grid = (min(n, 32), 1, 1)
    if triton.__version__ != "3.5.1":
        kernel[grid](k, cache, slots, n, block, stride)
        return
    device = k.device
    addresses = (k.data_ptr(), cache.data_ptr(), slots.data_ptr())
    key = (
        kernel,
        device.index,
        n,
        block,
        stride,
        cache.dtype,
        slots.dtype,
        *(p % 16 for p in addresses),
    )
    entry = _launchers.get(key)
    if entry is None:
        compiled = kernel[grid](k, cache, slots, n, block, stride)
        if compiled is not None:
            if len(_launchers) >= 256:
                _launchers.clear()
            use_addresses = not (
                getattr(compiled.run, "enable_msprof_register_tensor", False)
                or getattr(compiled.metadata, "debug_enabled", False)
            )
            _launchers[key] = compiled[grid], use_addresses
    else:
        run, use_addresses = entry
        stream = torch.npu.current_stream(device).npu_stream
        # FlagTree otherwise queries CANN for the location of every pointer.
        # PyTorch already identifies the owning device of these live tensors.
        hooks = triton.knobs.runtime
        if (
            use_addresses
            and device.type == "npu"
            and device == cache.device == slots.device
            and not getattr(hooks.launch_enter_hook, "calls", hooks.launch_enter_hook)
            and not getattr(hooks.launch_exit_hook, "calls", hooks.launch_exit_hook)
            and not torch.autograd._profiler_enabled()  # allow-torch-compute: profiler state query
        ):
            run(*addresses, n, block, stride, stream=stream)
        else:
            run(k, cache, slots, n, block, stride, stream=stream)


def quantize_and_insert_k_cache(
    k, k_cache, slot_mapping, block_size=64, is_ue8m0=True, use_fnuz=False
):
    if is_ue8m0 and not use_fnuz and triton.__version__ == "3.5.1":
        # The bridge validates shape, layout, device and aliasing in one call.
        # Avoid querying the NPU and tensor metadata twice for decode.
        hooks = triton.knobs.runtime
        enter, leave = hooks.launch_enter_hook, hooks.launch_exit_hook
        launch = _decode_launcher()
        if (
            launch is not None
            and not getattr(enter, "calls", enter)
            and not getattr(leave, "calls", leave)
            and not torch.autograd._profiler_enabled()  # allow-torch-compute: profiler state query
            and launch(k, k_cache, slot_mapping, block_size, _decode_schedule)
        ):
            return
    assert (
        k.dim() == 2 and k.shape[1] == 512
    ), f"K must be [num_tokens, 512], got {k.shape}"
    assert k.dtype == torch.bfloat16, f"K must be bf16, got {k.dtype}"
    assert is_ue8m0, "Only support ue8m0 quantization."
    if use_fnuz:
        raise ValueError("use_fnuz=True requires a platform using FNUZ FP8")
    n = slot_mapping.shape[0]
    if not n:
        return
    if torch.npu.current_device() != k.device.index:
        with torch.npu.device(k.device):
            return quantize_and_insert_k_cache(
                k, k_cache, slot_mapping, block_size, is_ue8m0, use_fnuz
            )
    kernel = _insert
    if n >= 64 and not (
        _storage_may_alias(k, k_cache) or _storage_may_alias(slot_mapping, k_cache)
    ):
        kernel = _insert_grouped
    _launch(kernel, k, k_cache, slot_mapping, n, block_size)
