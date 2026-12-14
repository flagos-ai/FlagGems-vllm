# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Weighted expert-output gather on Hygon DCUs."""

import logging
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.moe_unpermute import _native_cast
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
    token = pid // tl.cdiv(H, B)
    col = pid % tl.cdiv(H, B) * B + tl.arange(0, B)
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


@lru_cache(maxsize=512)
def _schedule(device, dtype, n, h, k, local, ep, rows):
    size = dtype.itemsize
    fmt = 1 if dtype == torch.float8_e4m3fn else 2 if dtype == torch.float8_e5m2 else 0
    ptr_dtype = torch.uint8 if fmt else dtype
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
    types = (
        ptr_dtype,
        torch.float32,
        torch.int32,
        torch.int64 if ep else None,
        ptr_dtype,
    )
    if lookup:
        kernel = _weighted_fp8_row
        meta = (h, rows, block, fmt)
    elif bulk:
        kernel = _reduce_bulk
        meta = (h, k, rows, block)
    else:
        kernel = _reduce_rows
        meta = (n, h, k, local, rows, m, block, fmt, skip_remote)
    compiled = kernel.warmup(*types, *meta, grid=grid, num_warps=warps)
    # Accessing run materializes the device handle. Retain its owner below.
    hip = compiled.run
    pointers = [
        name for name, ty in compiled.src.signature.items() if ty != "constexpr"
    ]
    expected = ["Y", "W", "INV", *(["OFF"] if ep else []), "OUT"]
    metadata = compiled.metadata
    if (
        type(hip).__module__ != "triton.backends.hcu.driver"
        or getattr(hip, "profile_scratch_size", None) != 0
        or getattr(metadata, "global_scratch_size", 0) != 0
        or getattr(hip, "launch_cooperative_grid", True)
        or metadata.num_ctas != 1
        or pointers != expected
    ):
        return None
    return (
        compiled,
        compiled.function,
        grid[0],
        warps * metadata.warp_size,
        metadata.shared,
    )


_launch = None


def moe_unpermute(
    out,
    permuted_hidden_states,
    topk_weights,
    inv_permuted_idx,
    expert_first_token_offset=None,
):
    global _launch
    if _launch is None:
        _launch = load_launcher() or False
    hooks = triton.knobs.runtime
    enter, leave = hooks.launch_enter_hook, hooks.launch_exit_hook
    if (
        _launch
        and (enter is None or type(enter) is triton.knobs.HookChain and not enter.calls)
        and (leave is None or type(leave) is triton.knobs.HookChain and not leave.calls)
    ):
        if _launch(
            out,
            permuted_hidden_states,
            topk_weights,
            inv_permuted_idx,
            expert_first_token_offset,
            _schedule,
        ):
            return
    return _generic_unpermute(
        out,
        permuted_hidden_states,
        topk_weights,
        inv_permuted_idx,
        expert_first_token_offset,
    )


@lru_cache(maxsize=1)
def load_launcher():
    """Load the optional libtorch/HIP launcher for the Hygon Triton kernels."""
    try:
        from torch.utils.cpp_extension import ROCM_HOME, load_inline

        sdk = Path(ROCM_HOME)

        return load_inline(
            name="_fg_hygon_unpermute_launcher",
            cpp_sources=_LAUNCHER_SOURCE,
            with_cuda=False,
            no_implicit_headers=True,
            extra_include_paths=[str(sdk / "include")],
            extra_cflags=["-O3", "-D__HIP_PLATFORM_AMD__"],
            extra_ldflags=["-ltorch_hip", f"-L{sdk / 'lib'}", "-lamdhip64"],
        ).launch
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Using portable unpermute dispatch: %s", exc
        )
        return None


_LAUNCHER_SOURCE = r"""
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <array>
#include <hip/hip_runtime_api.h>
#include <memory>

namespace py = pybind11;
using Key = std::array<int64_t, 8>;

struct LastPlan {
    Key key{};
    py::object owner;
    hipFunction_t function = nullptr;
    unsigned blocks = 0, threads = 0, shared = 0;
};

struct Buffer {
    uintptr_t ptr;
    int64_t bytes;
    bool overlaps(const Buffer& out, int64_t read, int64_t written) const {
        return read && ptr < static_cast<__int128>(out.ptr) + written &&
               out.ptr < static_cast<__int128>(ptr) + read;
    }
};

// HCU compiles the tensor pointers followed by optional scratch pointers.
// The Python specialization verifies the argument list and scratch sizes.
static void submit(const LastPlan& plan, void* stream, const std::array<Buffer, 5>& b,
                   bool ep) {
    uintptr_t pointers[] = {b[1].ptr, b[2].ptr, b[3].ptr, ep ? b[4].ptr : b[0].ptr,
                            ep ? b[0].ptr : 0, 0, 0};
    void* args[] = {pointers, pointers+1, pointers+2, pointers+3,
                    pointers+4, pointers+5, pointers+6};
    auto status = hipModuleLaunchKernel(plan.function, plan.blocks, 1, 1,
                                        plan.threads, 1, 1, plan.shared,
                                        static_cast<hipStream_t>(stream), args, nullptr);
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Only geometry and compiled code are cached. Validate live tensor storage
    // on every invocation (including resize_, set_, aliases and non-default streams).
    auto cache = std::make_shared<LastPlan>();
    m.def("launch", [cache](py::handle out, py::handle y, py::handle w, py::handle inv,
                            py::handle off, py::handle plan) {
        const bool ep = !off.is_none();
        std::array<py::handle,5> objects{out, y, w, inv, off};
        std::array<const at::Tensor*,5> t{};
        std::array<Buffer,5> b{};
        for (int i = 0; i < (ep ? 5 : 4); ++i) {
            if (!THPVariable_CheckExact(objects[i].ptr())) return false;
            t[i] = &THPVariable_Unpack(objects[i].ptr());
            const auto& tensor = *t[i];
            if (!tensor.is_cuda() || tensor.device() != t[0]->device() ||
                tensor.layout() != c10::kStrided || tensor.is_neg() || tensor.is_conj())
                return false;
            auto bytes = static_cast<__int128>(tensor.storage().nbytes()) -
                         static_cast<__int128>(tensor.storage_offset()) * tensor.element_size();
            if (bytes < 0 || bytes > INT64_MAX) return false;
            b[i].bytes = static_cast<int64_t>(bytes);
        }
        auto dtype = t[0]->scalar_type();
        if (dtype != t[1]->scalar_type() || t[2]->scalar_type() != at::kFloat ||
            t[3]->scalar_type() != at::kInt || t[0]->dim() != 2 || t[1]->dim() != 2 ||
            t[2]->dim() != 2 || (ep && (t[4]->scalar_type() != at::kLong || t[4]->dim() != 1)))
            return false;
        switch (dtype) {
            case at::kHalf: case at::kBFloat16: case at::kFloat: case at::kByte:
            case at::ScalarType::Float8_e5m2: case at::ScalarType::Float8_e4m3fn: break;
            default: return false;
        }
        auto n = t[0]->size(0), h = t[0]->size(1), k = t[2]->size(1);
        auto local = ep ? t[4]->size(0)-1 : 0;
        auto row = static_cast<__int128>(h) * t[0]->element_size();
        if (!n || !h || k < 1 || k > 16 || local < 0 || t[1]->size(1) != h ||
            row % 16 || row >= INT32_MAX) return false;
        auto output = row * n, routes = static_cast<__int128>(n) * k * 4;
        auto offsets = (static_cast<__int128>(local) + 1) * 8;
        auto rows = static_cast<int64_t>(b[1].bytes / row);
        if (!rows || rows * row >= INT32_MAX || output >= INT32_MAX || routes >= INT32_MAX ||
            offsets >= INT32_MAX || output > b[0].bytes || routes > b[2].bytes ||
            routes > b[3].bytes || (ep && offsets > b[4].bytes)) return false;
        for (int i = 0; i < (ep ? 5 : 4); ++i) {
            b[i].ptr = reinterpret_cast<uintptr_t>(t[i]->const_data_ptr());
            if (b[i].ptr % 16) return false;
        }
        if (b[1].overlaps(b[0], b[1].bytes, output) || b[2].overlaps(b[0], routes, output) ||
            b[3].overlaps(b[0], routes, output) || (ep && b[4].overlaps(b[0], offsets, output)))
            return false;
        int32_t device = t[0]->get_device(), active;
        if (hipGetDevice(&active) != hipSuccess || active != device) return false;
        Key key{device, static_cast<int64_t>(dtype), n, h, k, local, ep, rows};
        if (!cache->owner || cache->key != key) {
            auto descriptor = plan(device, out.attr("dtype"), n, h, k, local, ep, rows);
            if (descriptor.is_none()) return false;
            auto fields = descriptor.cast<py::tuple>();
            cache->function = reinterpret_cast<hipFunction_t>(fields[1].cast<uintptr_t>());
            cache->blocks = fields[2].cast<unsigned>();
            cache->threads = fields[3].cast<unsigned>();
            cache->shared = fields[4].cast<unsigned>();
            cache->owner = fields[0];
            cache->key = key;
        }
        void* stream;
        if (aoti_torch_get_current_cuda_stream(device, &stream)) return false;
        submit(*cache, stream, b, ep);
        return true;
    });
}
"""
