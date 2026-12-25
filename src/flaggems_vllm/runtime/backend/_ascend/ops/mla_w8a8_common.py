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

"""Shared capability detection, scratch/runner caching, and constants for Ascend FlashMLA."""

import functools
import importlib.util
import struct
from collections import OrderedDict
from pathlib import Path
from threading import RLock

import torch
import triton
import triton.language as tl
from triton import knobs

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import (
    cube_raw_ops_available,
)
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

try:
    from flagtree import _flagprism
except (ImportError, RuntimeError):
    _flagprism = None

try:
    import triton.experimental.tle as tle
    import triton.experimental.tle.language.raw as tle_raw
    from triton.experimental.tle.raw import dialect
except (ImportError, RuntimeError):
    tle = None
    tle_raw = None
    dialect = None

MAX_AIC_CORES = 20
ALIGN_I32 = 32  # 128-byte alignment for interior scratch pointers.

LAUNCH_OPTIONS = dict(
    enable_auto_bind_sub_block=False,
    disable_auto_inject_block_sync=True,
    disable_auto_cv_work_space_manage=True,
    enable_legacy_insert_load_store_for_mix_cv=True,
    multibuffer=False,
)

# Fixed FP32 dequantization scale (2^-14) for Fixpipe DEQF16 PV outputs so
# INT32 PV accumulations stay within FP16 range.
DEQ_SCALE_FP16 = 1.0 / 16384.0
DEQ_BITS_FP16 = tl.constexpr(
    struct.unpack("I", struct.pack("f", DEQ_SCALE_FP16))[0] & 0xFFFFE000
)
DEQ_INV_SCALE_FP16 = tl.constexpr(16384.0)

# Features registered in stock FlagTree's Ascend TLE capability table.
_REGISTERED_DSA_FEATURES = (
    "dsa.alloc",
    "dsa.subview",
    "dsa.to_buffer",
    "dsa.to_tensor",
)

# Pipe-sync, raw.call, and Ascend UB/sub_vec_id exist in stock FlagTree but
# are outside the default is_tle_supported() registry without FlagTree#1805.
_BASE_TLE_ATTRS = (
    *_REGISTERED_DSA_FEATURES,
    "dsa.tile_set_flag",
    "dsa.tile_wait_flag",
    "raw.call",
    "dsa.ascend.UB",
    "dsa.ascend.sub_vec_id",
)

_DEQUANT_CPP = Path(__file__).with_name("dequant_e4m3_ue8m0_rows.cpp")
_VEC_RAW_CPP = Path(__file__).with_name("mla_vec_raw_ops.cpp")


@functools.lru_cache(maxsize=1)
def ascend_mla_available() -> bool:
    """Return True when registered on Ascend with the FlagTree Ascend runtime."""
    return (
        runtime.device.vendor_name == "ascend"
        and importlib.util.find_spec("flagtree") is not None
        and importlib.util.find_spec("triton.language.extra.cann.extension") is not None
        and importlib.util.find_spec("triton.backends.ascend.driver") is not None
    )


@functools.lru_cache(maxsize=1)
def _has_tle_raw_mla_base() -> bool:
    if (
        not ascend_mla_available()
        or not cube_raw_ops_available()
        or tle is None
        or tle_raw is None
    ):
        return False
    try:
        if not tle.is_tle_supported(_REGISTERED_DSA_FEATURES):
            return False
    except AttributeError:
        pass
    return has_triton_tle_attrs(_BASE_TLE_ATTRS)


@functools.lru_cache(maxsize=1)
def has_dense_mla_ops() -> bool:
    return (
        _has_tle_raw_mla_base()
        and _VEC_RAW_CPP.is_file()
        and _vec_f16_to_s8_rint_2d is not None
    )


@functools.lru_cache(maxsize=1)
def has_sparse_mla_ops() -> bool:
    return (
        _has_tle_raw_mla_base()
        and _VEC_RAW_CPP.is_file()
        and _vec_f16_to_s8_rint_2d is not None
    )


@functools.lru_cache(maxsize=1)
def has_sharedkv_fp8_ops() -> bool:
    return _has_tle_raw_mla_base() and _DEQUANT_CPP.is_file()


if (
    dialect is not None
    and runtime.device.vendor_name == "ascend"
    and _VEC_RAW_CPP.is_file()
):
    try:

        @dialect(
            name="cann",
            file=_VEC_RAW_CPP,
            extern_func_name="vec_f16_to_s8_rint_2d",
            pipeline={"core": "vector", "pipe": "PIPE_V"},
        )
        def _vec_f16_to_s8_rint_2d(*args, **kwargs):
            raise NotImplementedError("CANN dialect op is only callable in Triton JIT")

    except (AttributeError, ImportError, RuntimeError, ValueError):
        _vec_f16_to_s8_rint_2d = None
else:
    _vec_f16_to_s8_rint_2d = None


@triton.jit
def _quantize_s8_rint_f16(x_f16):
    # Direct hardware vconv_f162s8r (RTNE + [-128, 127] saturation, zero FP32 widening).
    q = tle.dsa.to_tensor(tle.dsa.alloc(x_f16.shape, tl.int8, tle.dsa.ascend.UB))
    return tle_raw.call(_vec_f16_to_s8_rint_2d, [x_f16, q], output_indices=[1])


@triton.jit
def _quantize_s8_rint(x_f32):
    return _quantize_s8_rint_f16(x_f32.to(tl.float16))


_SCRATCH_LOCK = RLock()
_MAX_SCRATCH_BACKING = 16
_SCRATCH_BACKING: OrderedDict[tuple[str, int, int], torch.Tensor] = OrderedDict()

_RUNNER_LOCK = RLock()
_MAX_RUNNERS = 256
_COMPILED: OrderedDict[tuple[object, ...], object] = OrderedDict()
_RUNNERS: OrderedDict[tuple[object, ...], object] = OrderedDict()
_MISSING = object()


def current_npu_stream(dev_idx: int) -> int:
    from triton.runtime.driver import driver

    return driver.active.get_current_stream(dev_idx)


def lru_put(
    cache: OrderedDict, key: tuple[object, ...], val: object, limit: int
) -> None:
    cache[key] = val
    cache.move_to_end(key)
    if len(cache) > limit:
        cache.popitem(last=False)


def get_scratch_backing(
    namespace: str,
    device: torch.device,
    dev_idx: int,
    stream: int,
    needed_i32: int,
) -> torch.Tensor:
    """Return a bounded LRU per-(namespace, device, stream) int32 scratch buffer."""
    key = (namespace, dev_idx, stream)
    with _SCRATCH_LOCK:
        backing = _SCRATCH_BACKING.get(key)
        if backing is not None and backing.numel() >= needed_i32:
            _SCRATCH_BACKING.move_to_end(key)
            return backing
        backing = torch.empty(needed_i32, dtype=torch.int32, device=device)
        lru_put(_SCRATCH_BACKING, key, backing, _MAX_SCRATCH_BACKING)
        return backing


def _has_compile_hooks(fn: triton.runtime.JITFunction) -> bool:
    return bool(
        fn.pre_run_hooks
        or fn.debug
        or knobs.runtime.debug
        or (
            _flagprism is not None
            and _flagprism._registered_callbacks("apply_compile_options")
        )
    )


def launch_cached(
    fn: triton.runtime.JITFunction,
    cores: int,
    tensors: tuple[torch.Tensor, ...],
    scalars: tuple[object, ...],
    options: dict[str, object],
) -> None:
    """Launch a Triton kernel through the shared thread-safe compiled-runner cache."""
    grid = (cores,)
    device = tensors[0].device.index
    if device is None:
        device = 0
    if _has_compile_hooks(fn):
        fn[grid](*tensors, *scalars, **options)
        return

    # Ascend specializes pointers on divisibility by 16 and runtime ints on
    # value == 1 or divisibility by 16 unless excluded via do_not_specialize.
    alignment = tuple(t.data_ptr() % 16 == 0 for t in tensors)
    num_tensors = len(tensors)
    constexpr_indices = fn.constexprs
    non_spec = set(fn.do_not_specialize)
    arg_names = fn.arg_names
    scalar_entries = []
    for idx, val in enumerate(scalars):
        arg_idx = num_tensors + idx
        if arg_idx in constexpr_indices:
            scalar_entries.append((type(val), val))
        elif arg_idx in non_spec or arg_names[arg_idx] in non_spec:
            scalar_entries.append((type(val),))
        elif type(val) is int:
            scalar_entries.append((int, val == 1, val % 16 == 0))
        else:
            scalar_entries.append((type(val),))
    key = (fn, device, cores, alignment, tuple(scalar_entries), tuple(options.items()))
    with _RUNNER_LOCK:
        runner = _RUNNERS.get(key)
        if runner is not None:
            _RUNNERS.move_to_end(key)
        else:
            compiled = fn[grid](*tensors, *scalars, **options)
            if compiled is None:
                return
            lru_put(_RUNNERS, key, compiled[(cores, 1, 1)], _MAX_RUNNERS)
            return
    for (name, _), (value, namespace) in fn.used_global_vals.items():
        if namespace.get(name, _MISSING) != value:
            raise RuntimeError(
                f"Global variable {name} changed since kernel compilation"
            )
    runner(*tensors, *scalars, stream=current_npu_stream(device))


def launch_fast_runner(
    fn: triton.runtime.JITFunction,
    cores: int,
    dev_idx: int,
    stream: int,
    align_mask: int,
    tensors: tuple[torch.Tensor, ...],
    scalars: tuple[object, ...],
    constexpr_key: tuple[object, ...],
    options: dict[str, object] = LAUNCH_OPTIONS,
) -> None:
    """Thread-safe runner lookup using a caller-supplied alignment mask and constexpr key."""
    if _has_compile_hooks(fn):
        fn[(cores,)](*tensors, *scalars, **options)
        return

    key = (fn, dev_idx, cores, align_mask, constexpr_key)
    with _RUNNER_LOCK:
        runner = _RUNNERS.get(key)
        if runner is not None:
            _RUNNERS.move_to_end(key)
        else:
            comp_key = (fn, dev_idx, align_mask, constexpr_key)
            compiled = _COMPILED.get(comp_key)
            if compiled is None:
                compiled = fn[(cores,)](*tensors, *scalars, **options)
                if compiled is not None:
                    lru_put(_COMPILED, comp_key, compiled, _MAX_RUNNERS)
                    lru_put(_RUNNERS, key, compiled[(cores, 1, 1)], _MAX_RUNNERS)
                return
            _COMPILED.move_to_end(comp_key)
            runner = compiled[(cores, 1, 1)]
            lru_put(_RUNNERS, key, runner, _MAX_RUNNERS)
    runner(*tensors, *scalars, stream=stream)
