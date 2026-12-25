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

"""Shared Ascend Cube primitives via FlagTree TLE @dialect(name="cann") + tle_raw.call."""

import os
import shutil
from functools import lru_cache
from pathlib import Path

import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

try:
    import triton.experimental.tle as tle
    import triton.experimental.tle.language.raw as tle_raw
    from triton.experimental.tle.raw import dialect
except (AttributeError, ImportError, RuntimeError):
    tle = None
    tle_raw = None
    dialect = None

# CommonIR tile.Pipe IDs for Cube synchronization.
TILE_PIPE_M = tl.constexpr(0)
TILE_PIPE_MTE1 = tl.constexpr(2)
TILE_PIPE_MTE2 = tl.constexpr(3)
TILE_PIPE_FIX = tl.constexpr(5)

QUANT_MODE_NO_QUANT = tl.constexpr(0)
QUANT_MODE_DEQF16 = tl.constexpr(11)
QUANT_MODE_F322BF16 = tl.constexpr(16)

_CUBE_CPP = str(Path(__file__).with_name("cube_raw_ops.cpp"))
# Features registered in stock FlagTree's Ascend TLE capability table.
_REGISTERED_TLE_FEATURES = (
    "scope",
    "dsa.alloc",
)
# TLE raw/pipe-sync APIs exist in stock FlagTree but are outside the default
# is_tle_supported() registry on releases without FlagTree#1805.
_REQUIRED_TLE_ATTRS = (
    "dsa.tile_set_flag",
    "dsa.tile_wait_flag",
    "raw.call",
)


_HAS_CANN_DIALECT = False
if dialect is not None and runtime.device.vendor_name == "ascend":
    try:
        # PIPE_MTE2 tells BiShengIR InsertLoadStoreForMixCV that GM pointer
        # inputs remain in GM rather than staging into on-chip cbuf.
        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_nd2nz_s8",
            pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
        )
        def _raw_nd2nz_s8(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_nd2nz_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
        )
        def _raw_nd2nz_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_load_l12l0a_s8",
            pipeline={"core": "cube", "pipe": "PIPE_MTE1"},
        )
        def _raw_load_l12l0a_s8(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_load_l12l0a_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE1"},
        )
        def _raw_load_l12l0a_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_load_l12l0b_s8",
            pipeline={"core": "cube", "pipe": "PIPE_MTE1"},
        )
        def _raw_load_l12l0b_s8(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_load_l12l0b_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE1"},
        )
        def _raw_load_l12l0b_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_mmad_s8",
            pipeline={"core": "cube", "pipe": "PIPE_M"},
        )
        def _raw_mmad_s8(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_mmad_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_M"},
        )
        def _raw_mmad_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_mmad_l1_s8",
            pipeline={"core": "cube", "pipe": "PIPE_M"},
        )
        def _raw_mmad_l1_s8(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_mmad_l1_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_M"},
        )
        def _raw_mmad_l1_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_fixpipe_s32_noquant",
            pipeline={"core": "cube", "pipe": "PIPE_FIX"},
        )
        def _raw_fixpipe_s32_noquant(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_fixpipe_s32_deqf16",
            pipeline={"core": "cube", "pipe": "PIPE_FIX"},
        )
        def _raw_fixpipe_s32_deqf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_fixpipe_f32_noquant",
            pipeline={"core": "cube", "pipe": "PIPE_FIX"},
        )
        def _raw_fixpipe_f32_noquant(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_CUBE_CPP,
            extern_func_name="cube_fixpipe_f32_to_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_FIX"},
        )
        def _raw_fixpipe_f32_to_bf16(*args, **kwargs): ...

        _HAS_CANN_DIALECT = True
    except (AttributeError, ImportError, RuntimeError, ValueError):
        _HAS_CANN_DIALECT = False


def _has_ccec() -> bool:
    if os.getenv("CCEC") and Path(os.getenv("CCEC")).is_file():
        return True
    if shutil.which("ccec") is not None:
        return True
    npu_compiler = os.getenv("TRITON_NPU_COMPILER_PATH")
    return bool(npu_compiler and (Path(npu_compiler) / "ccec").is_file())


def _is_dav_c220_mix_device() -> bool:
    """Verify the active NPU is a dav-c220 (Ascend 910B) device with 1:2 AIC:AIV cores."""
    if not runtime.torch_device_fn.is_available():
        return False
    try:
        device = runtime.torch_device_fn.current_device()
        num_cube, num_vec = get_device_core_counts(device)
        if num_vec != 2 * num_cube:
            return False
        arch = ""
        try:
            arch = str(triton.runtime.driver.active.get_current_target().arch or "")
        except (AttributeError, RuntimeError):
            pass
        if not arch:
            props = runtime.torch_device_fn.get_device_properties(device)
            arch = str(props.name or "")
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    # FlagTree's @dialect(name="cann") compiles Cube C++ for dav-c220-cube
    # (Ascend 910B family) with explicit 910B L1/L0 scratchpad byte offsets.
    return arch.startswith("Ascend910B")


@lru_cache(maxsize=1)
def cube_raw_ops_available() -> bool:
    """Return True when Ascend 910B TLE raw @dialect(name='cann') Cube compilation is available."""
    if (
        not _HAS_CANN_DIALECT
        or runtime.device.vendor_name != "ascend"
        or tle is None
        or tle_raw is None
        or dialect is None
    ):
        return False
    if not Path(_CUBE_CPP).is_file() or not _has_ccec():
        return False
    if not _is_dav_c220_mix_device():
        return False
    try:
        if not tle.is_tle_supported(_REGISTERED_TLE_FEATURES):
            return False
    except AttributeError:
        pass
    return has_triton_tle_attrs(_REQUIRED_TLE_ATTRS)


@triton.jit
def _i32(val):
    return (tl.full((), 0, tl.int64) + val).to(tl.int32)


@triton.jit
def _i64(val):
    return tl.full((), 0, tl.int64) + val


@triton.jit
def ensure_cube_mix_mode(src_ptr, dst_ptr):
    """Ensure stock FlagTree TritonToLinalg emits mix_mode='mix' for Cube raw kernels."""
    # TritonToLinalg only sets mix_mode='mix' (RT_DEV_BINARY_MAGIC_ELF) when
    # tt.dot is present. This untaken branch (program_id >= 0) keeps all ops on
    # the Cube pipeline (GM load -> dot -> GM store) with zero runtime work and
    # zero Vector/UB footprint.
    if tl.program_id(0) < 0:
        offs = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
        src = tl.load(src_ptr + offs)
        if src_ptr.dtype.element_ty == tl.int8:
            dummy = tl.dot(src, src, out_dtype=tl.int32)
            out_ptr = (
                dst_ptr
                if dst_ptr.dtype.element_ty == tl.int32
                else dst_ptr.to(tl.pointer_type(tl.int32))
            )
            tl.store(out_ptr + offs, dummy)
        else:
            dummy = tl.dot(src, src)
            out_ptr = (
                dst_ptr
                if dst_ptr.dtype.element_ty == tl.float32
                else dst_ptr.to(tl.pointer_type(tl.float32))
            )
            tl.store(out_ptr + offs, dummy)


@triton.jit
def cube_nd2nz_s8(src_ptr, l1_byte_off, rows, cols, src_stride, dst_nz_c0_stride):
    tle_raw.call(
        _raw_nd2nz_s8,
        [
            src_ptr,
            _i32(l1_byte_off),
            _i32(rows),
            _i32(cols),
            _i64(src_stride),
            _i32(dst_nz_c0_stride),
        ],
        output_indices=[],
    )


@triton.jit
def cube_nd2nz_bf16(src_ptr, l1_byte_off, rows, cols, src_stride, dst_nz_c0_stride):
    tle_raw.call(
        _raw_nd2nz_bf16,
        [
            src_ptr,
            _i32(l1_byte_off),
            _i32(rows),
            _i32(cols),
            _i64(src_stride),
            _i32(dst_nz_c0_stride),
        ],
        output_indices=[],
    )


@triton.jit
def cube_load_l12l0a_s8(
    l0a_byte_off,
    l1_byte_off,
    start_idx,
    dst_gap,
    src_stride,
    if_transpose,
    repeat_times,
    num_steps=1,
):
    tle_raw.call(
        _raw_load_l12l0a_s8,
        [
            _i32(l0a_byte_off),
            _i32(l1_byte_off),
            _i32(start_idx),
            _i32(dst_gap),
            _i32(src_stride),
            _i32(if_transpose),
            _i32(repeat_times),
            _i32(num_steps),
        ],
        output_indices=[],
    )


@triton.jit
def cube_load_l12l0a_bf16(
    l0a_byte_off,
    l1_byte_off,
    start_idx,
    dst_gap,
    src_stride,
    if_transpose,
    repeat_times,
    num_steps=1,
):
    tle_raw.call(
        _raw_load_l12l0a_bf16,
        [
            _i32(l0a_byte_off),
            _i32(l1_byte_off),
            _i32(start_idx),
            _i32(dst_gap),
            _i32(src_stride),
            _i32(if_transpose),
            _i32(repeat_times),
            _i32(num_steps),
        ],
        output_indices=[],
    )


@triton.jit
def cube_load_l12l0b_s8(
    l0b_byte_off,
    l1_byte_off,
    start_idx,
    dst_gap,
    src_stride,
    if_transpose,
    repeat_times,
    num_steps=1,
):
    tle_raw.call(
        _raw_load_l12l0b_s8,
        [
            _i32(l0b_byte_off),
            _i32(l1_byte_off),
            _i32(start_idx),
            _i32(dst_gap),
            _i32(src_stride),
            _i32(if_transpose),
            _i32(repeat_times),
            _i32(num_steps),
        ],
        output_indices=[],
    )


@triton.jit
def cube_load_l12l0b_bf16(
    l0b_byte_off,
    l1_byte_off,
    start_idx,
    dst_gap,
    src_stride,
    if_transpose,
    repeat_times,
    num_steps=1,
):
    tle_raw.call(
        _raw_load_l12l0b_bf16,
        [
            _i32(l0b_byte_off),
            _i32(l1_byte_off),
            _i32(start_idx),
            _i32(dst_gap),
            _i32(src_stride),
            _i32(if_transpose),
            _i32(repeat_times),
            _i32(num_steps),
        ],
        output_indices=[],
    )


@triton.jit
def cube_mmad_s8(l0c_byte_off, l0a_byte_off, l0b_byte_off, m, n, k, init_val):
    tle_raw.call(
        _raw_mmad_s8,
        [
            _i32(l0c_byte_off),
            _i32(l0a_byte_off),
            _i32(l0b_byte_off),
            _i32(m),
            _i32(n),
            _i32(k),
            _i32(init_val),
        ],
        output_indices=[],
    )


@triton.jit
def cube_mmad_bf16(l0c_byte_off, l0a_byte_off, l0b_byte_off, m, n, k, init_val):
    tle_raw.call(
        _raw_mmad_bf16,
        [
            _i32(l0c_byte_off),
            _i32(l0a_byte_off),
            _i32(l0b_byte_off),
            _i32(m),
            _i32(n),
            _i32(k),
            _i32(init_val),
        ],
        output_indices=[],
    )


@triton.jit
def cube_mmad_l1_s8(
    l0c_byte_off,
    a_l1_byte_off,
    b_l1_byte_off,
    m,
    k,
    n,
    transpose_b,
    init_val,
    start_step=0,
    drain_end=1,
):
    tle_raw.call(
        _raw_mmad_l1_s8,
        [
            _i32(l0c_byte_off),
            _i32(a_l1_byte_off),
            _i32(b_l1_byte_off),
            _i32(m),
            _i32(k),
            _i32(n),
            _i32(transpose_b),
            _i32(init_val),
            _i32(start_step),
            _i32(drain_end),
        ],
        output_indices=[],
    )


@triton.jit
def cube_mmad_l1_bf16(
    l0c_byte_off,
    a_l1_byte_off,
    b_l1_byte_off,
    m,
    k,
    n,
    transpose_b,
    init_val,
    start_step=0,
    drain_end=1,
):
    tle_raw.call(
        _raw_mmad_l1_bf16,
        [
            _i32(l0c_byte_off),
            _i32(a_l1_byte_off),
            _i32(b_l1_byte_off),
            _i32(m),
            _i32(k),
            _i32(n),
            _i32(transpose_b),
            _i32(init_val),
            _i32(start_step),
            _i32(drain_end),
        ],
        output_indices=[],
    )


@triton.jit
def cube_fixpipe_s32_noquant(
    dst_ptr, l0c_byte_off, n_size, m_size, src_stride, dst_stride
):
    tle_raw.call(
        _raw_fixpipe_s32_noquant,
        [
            dst_ptr,
            _i32(l0c_byte_off),
            _i32(n_size),
            _i32(m_size),
            _i32(src_stride),
            _i32(dst_stride),
        ],
        output_indices=[],
    )


@triton.jit
def cube_fixpipe_s32_deqf16(
    dst_ptr, l0c_byte_off, n_size, m_size, src_stride, dst_stride, deq_scalar
):
    tle_raw.call(
        _raw_fixpipe_s32_deqf16,
        [
            dst_ptr,
            _i32(l0c_byte_off),
            _i32(n_size),
            _i32(m_size),
            _i32(src_stride),
            _i32(dst_stride),
            _i64(deq_scalar),
        ],
        output_indices=[],
    )


@triton.jit
def cube_fixpipe_f32_noquant(
    dst_ptr, l0c_byte_off, n_size, m_size, src_stride, dst_stride
):
    tle_raw.call(
        _raw_fixpipe_f32_noquant,
        [
            dst_ptr,
            _i32(l0c_byte_off),
            _i32(n_size),
            _i32(m_size),
            _i32(src_stride),
            _i32(dst_stride),
        ],
        output_indices=[],
    )


@triton.jit
def cube_fixpipe_f32_to_bf16(
    dst_ptr, l0c_byte_off, n_size, m_size, src_stride, dst_stride
):
    tle_raw.call(
        _raw_fixpipe_f32_to_bf16,
        [
            dst_ptr,
            _i32(l0c_byte_off),
            _i32(n_size),
            _i32(m_size),
            _i32(src_stride),
            _i32(dst_stride),
        ],
        output_indices=[],
    )
