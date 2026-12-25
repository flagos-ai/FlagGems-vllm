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

"""KV-only DeepSeek V4 insertion for Ascend."""

import logging
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import _validate_inputs
from flaggems_vllm.ops.insert_context_kv import insert_context_kv as _generic_insert
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_kv_rope_insert import (
    _f32_to_e4m3_bits,
    _get_vector_core_count,
    _quantize_ue8m0,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _bf16_fma,
    _insert_row,
    _plain_launch,
    _queue_enabled,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _insert_context_kv_kernel(
    kv,
    cache,
    cache_bf16,
    slots,
    positions,
    table,
    scale,
    count,
    page_stride,
    row_stride,
    BLOCK: tl.constexpr,
    KIND: tl.constexpr,
):
    # Partition consecutive input rows, keeping the irregular writes row-local.
    pid = tl.program_id(0).to(tl.int64)
    cores = tl.num_programs(0)
    if KIND == 1:
        inv = 1.0 / tl.load(scale)
    for token in range(pid * count // cores, (pid + 1) * count // cores):
        if KIND == 0:
            _insert_row(
                token,
                kv,
                cache,
                slots,
                positions,
                table,
                page_stride,
                row_stride,
                BLOCK,
            )
        else:
            slot = tl.load(slots + token)
            if slot >= 0:
                page = slot // BLOCK * page_stride
                row = slot % BLOCK
                src = kv + token * 512
                col = tl.arange(0, 512)
                data = tl.load(src + col).to(tl.float32)
                freq = table + tl.load(positions + token) * 64 + tl.arange(0, 32)
                cosine = tl.load(freq)
                sine = tl.load(freq + 32)
                pair = 2 * tl.arange(0, 32)[:, None] + tl.arange(0, 2)[None, :]
                even, odd = tl.split(tl.load(src + 448 + pair).to(tl.float32))
                # Match fma(even, sine, odd * cosine) in the imaginary lane.
                # A plain fma on this backend may round both products first.
                rope = _bf16_fma(
                    tl.join(even, even),
                    tl.join(cosine, sine),
                    tl.join(-(odd * sine), odd * cosine),
                )
                if KIND == 1:
                    dst = cache + page + row * row_stride
                    rotated = al.insert_slice(
                        data, tl.reshape(rope, (64,)), (448,), (64,), (1,)
                    )
                    tl.store(dst + col, _f32_to_e4m3_bits(rotated * inv))
                else:
                    # V4 stores all payloads before the per-token scale records.
                    offset = page + row * 576
                    quant, codes = _quantize_ue8m0(tl.reshape(data, (8, 64)))
                    tl.store(cache + offset + col, tl.reshape(quant, (512,)), col < 448)
                    tl.store(cache_bf16 + offset // 2 + 224 + pair, rope)
                    groups = tl.arange(0, 8)
                    scales = cache + page + BLOCK * 576 + row * 8
                    tl.store(scales + groups, tl.where(groups < 7, codes, 0))


# The regular FlagTree launcher checks every pointer through CANN on every
# call. For repeated layouts, validate live tensors and submit the same
# compiled SIMD kernel to torch-npu's current stream in a single host call.
_QUEUE_SOURCE = r"""
#include <array>
#include <cstring>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <runtime/runtime/rt.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace py = pybind11;
struct Layout {
    at::ScalarType dtype;
    std::vector<int64_t> sizes, strides;
};

// SIMD ABI: FFTS, null lock/workspace, five or six pointers, followed by
// up to three runtime i32 arguments and the three grid dimensions.
static_assert(sizeof(void*) == 8);
using Packet = std::array<uint64_t, 12>;
static py::object make_plan(py::tuple inputs, uintptr_t fn, int kind, int block,
                            std::vector<uint32_t> scalars, uint32_t grid) {
    const size_t n = kind == 1 ? 6 : 5;
    if (inputs.size() != n || kind < 0 || kind > 2 || !fn || !grid || scalars.size() > 3)
        throw py::value_error("Invalid insert_context_kv launch");
    std::array<Layout, 6> layouts{};
    for (size_t i = 0; i < n; ++i) {
        if (!THPVariable_CheckExact(inputs[i].ptr())) throw py::type_error("Expected Tensor");
        const auto& t = THPVariable_Unpack(inputs[i].ptr());
        layouts[i] = {t.scalar_type(), t.sizes().vec(), t.strides().vec()};
    }
    const auto device = THPVariable_Unpack(inputs[0].ptr()).device();
    Packet base{};
    const size_t start = kind == 0 ? 8 : 9;
    scalars.insert(scalars.end(), {grid, 1, 1});
    std::memcpy(base.data() + start, scalars.data(), scalars.size() * 4);
    const uint32_t bytes = (start * 8 + scalars.size() * 4 + 7) & ~7u;
    return py::cpp_function([=](py::handle kv, py::handle cache, py::handle slots,
                               py::handle positions, py::handle table, py::handle scale,
                               py::handle page) {
        if (!PyLong_CheckExact(page.ptr()) || scale.is_none() != (kind != 1)) return false;
        int overflow = 0;
        if (PyLong_AsLongLongAndOverflow(page.ptr(), &overflow) != block || overflow)
            return false;
        PyObject* values[] = {kv.ptr(), cache.ptr(), slots.ptr(), positions.ptr(),
                              table.ptr(), scale.ptr()};
        auto args = base;
        size_t j = 3;
        for (size_t i = 0; i < n; ++i) {
            if (!THPVariable_CheckExact(values[i])) return false;
            const auto& t = THPVariable_Unpack(values[i]);
            const auto& layout = layouts[i];
            if (t.device() != device || t.layout() != c10::kStrided || t.is_neg() || t.is_conj() ||
                t.scalar_type() != layout.dtype || !t.sizes().equals(layout.sizes) ||
                !t.strides().equals(layout.strides)) return false;
            auto ptr = reinterpret_cast<uintptr_t>(
                i == 1 ? t.mutable_data_ptr() : t.const_data_ptr());
            if (!ptr || (ptr & 15)) return false;
            args[j++] = ptr;
            // V4 has two typed aliases of the same cache pointer.
            if (i == 1 && kind == 2) args[j++] = ptr;
        }
        auto stream = c10_npu::getCurrentNPUStream();
        if (stream.device_index() != device.index()) return false;
        auto raw = stream.stream(false);
        static const std::string name("insert_context_kv");
        at_npu::native::OpCommand::RunOpApiV3(
            name, [args, raw, fn, grid, bytes]() mutable -> int {
                uint32_t len{};
                auto rc = rtGetC2cCtrlAddr(&args[0], &len);
                if (rc != RT_ERROR_NONE) return rc;
                return rtKernelLaunch(reinterpret_cast<const void*>(fn), grid,
                                      args.data(), bytes, nullptr, raw);
            }, false, &stream);
        return true;
    });
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("make_plan", &make_plan); }
"""


@lru_cache(maxsize=1)
def _queue_builder():
    try:
        import torch_npu
        from torch.utils.cpp_extension import load_inline

        cann = Path(os.environ["ASCEND_HOME_PATH"])
        npu = Path(torch_npu.__file__).parent
        return load_inline(
            name="_fg_insert_context_kv",
            cpp_sources=_QUEUE_SOURCE,
            extra_cflags=["-O3", "-fvisibility=hidden"],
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
        ).make_plan
    except (ImportError, KeyError, OSError, RuntimeError, TypeError) as exc:
        logger.warning("Using the standard Triton KV launcher: %s", exc)
        return None


def _bind(compiled, inputs, params, grid):
    # Only the verified torch-npu SIMD launcher has this argument layout.
    if compiled is None or not _queue_enabled():
        return None
    import torch_npu
    from triton.backends.ascend import driver, utils

    md, src = compiled.metadata, compiled.src
    block, kind = params[-2:]
    sig = tuple(src.signature.values())
    expected = (
        "*bf16",
        "*bf16" if kind == 0 else "*u8",
        "*bf16" if kind == 2 else "constexpr",
        "*i64",
        "*i64",
        "*fp32",
        "*fp32" if kind == 1 else "constexpr",
    )
    if (
        not torch_npu.npu.is_available()
        or inputs[0].device.type != torch._C._get_privateuse1_backend_name()
        or not 0 < grid <= 65535
        or type(block) is not int
        or not 0 < block < 2**31
        or type(compiled.run) is not getattr(driver, "NPULauncher", None)
        or type(compiled.function) is not int
        or not 0 < compiled.function < 2**64
        or compiled.run.compile_only
        or compiled.run.enable_msprof_register_tensor
        or getattr(utils, "backend_policy", None) != "torch_npu"
        or not getattr(utils, "triton_support_ffts", lambda: False)()
        or driver.force_disable_ffts()
        or not driver.is_ffts_supported(driver.get_ascend_arch_from_env())
        or md.triton_version != triton.__version__
        or md.name != "_insert_context_kv_kernel"
        or md.num_ctas != 1
        or tuple(md.cluster_dims) != (1, 1, 1)
        or md.bs_task_type != 10
        or md.compile_mode != "simd"
        or md.mix_mode != "aiv"
        or md.parallel_mode != "simd"
        or md.force_simt_only
        or md.enable_auto_blockify
        or md.debug
        or any(
            getattr(md, key, False)
            for key in (
                "debug_enabled",
                "debug_launch_hidden_arg",
                "instrumentation_mode",
                "lock_num",
                "workspace_size",
                "enable_sync_block_lock",
                "global_scratch_size",
                "profile_scratch_size",
            )
        )
        or src.fn is not _insert_context_kv_kernel.jit_function
        or not all(
            isinstance(x, dict) for x in (src.signature, src.constants, src.attrs)
        )
        or len(sig) != 12
        or tuple(src.signature) != tuple(src.fn.arg_names)
        or sig[:7] != expected
        or sig[10:] != ("constexpr", "constexpr")
        or any(t not in ("i32", "constexpr") for t in sig[7:10])
        or any(
            tuple(a) != ("tt.divisibility", 16)
            for attrs in src.attrs.values()
            for a in attrs
        )
        or any(type(t) is not torch.Tensor or t.data_ptr() % 16 for t in inputs)
    ):
        return None
    if set(src.constants) != {(i,) for i, t in enumerate(sig) if t == "constexpr"}:
        return None
    for i, ty in enumerate(sig):
        if ty == "constexpr":
            if src.constants.get((i,)) != (None if i < 7 else params[i - 7]):
                return None
        elif ty == "i32" and not 0 <= params[i - 7] < 2**31:
            return None
    with _build_lock:
        build = _queue_builder()
    if build is None:
        return None
    scalars = [v for i, v in enumerate(params[:3], 7) if sig[i] == "i32"]
    return build(inputs, compiled.function, kind, block, scalars, grid)


_build_lock = Lock()
_plan = None


def _can_submit():
    return (
        hasattr(torch, "npu")
        and _plain_launch()
        and not torch.autograd._profiler_enabled()  # allow-torch-compute: profiler state query
        and not getattr(torch.npu, "is_current_stream_capturing", lambda: True)()
    )


def insert_context_kv(attn, kv, positions, slot_mapping) -> None:
    """Rotate and insert mapped KV rows without materializing queries."""
    logger.debug("GEMS_ASCEND INSERT_CONTEXT_KV")
    global _plan
    if kv.dtype != torch.bfloat16 or not kv.shape[0] or attn.head_dim != 512:
        return _generic_insert(attn, kv, positions, slot_mapping)
    layer = attn.swa_cache_layer
    cache = layer.kv_cache
    block = layer.block_size
    table = attn.rotary_emb.cos_sin_cache
    dtype = cache.dtype
    scale = attn._flashinfer_fp8_kv_scale if dtype == torch.float8_e4m3fn else None
    plan = _plan
    if plan is not None and _can_submit():
        if plan[1](kv, cache, slot_mapping, positions, table, scale, block):
            return

    original = cache
    if dtype == torch.uint8:
        # A page can include extra alignment bytes after the last scale.
        pages = cache.shape[0]
        cache = cache.view(pages, -1)[:, : block * 584].view(pages, block, 584)
    elif dtype in (torch.bfloat16, torch.float8_e4m3fn):
        cache = cache.view(-1, block, attn.head_dim)
    else:
        raise NotImplementedError(
            "insert_context_kv supports BF16, E4M3FN and V4 uint8 caches"
        )

    kind = _validate_inputs(kv, cache, slot_mapping, positions, table, block, scale)
    if kind is None:
        return
    if kind == 1:
        cache = cache.view(torch.uint8)
    cache_bf16 = cache.view(torch.bfloat16) if kind == 2 else None
    count = slot_mapping.numel()
    params = (count, cache.stride(0), cache.stride(1), block, kind)
    with torch_device_fn.device(kv.device):
        grid = min(count, _get_vector_core_count(kv.device.index))
        compiled, _ = _insert_context_kv_kernel[(grid,)](
            kv,
            cache,
            cache_bf16,
            slot_mapping,
            positions,
            table,
            scale,
            *params,
            multibuffer=False,
        )
        if _can_submit():
            inputs = (kv, original, slot_mapping, positions, table)
            if scale is not None:
                inputs += (scale,)
            # The first launch has already updated the cache. Only prepare
            # an optional plan for later calls; never replay a submitted op.
            try:
                submit = _bind(compiled, inputs, params, grid)
            except (
                AttributeError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                OverflowError,
            ) as exc:
                logger.debug("Cannot bind Ascend KV launcher: %s", exc)
                return
            if submit is not None:
                _plan = (compiled, submit)
