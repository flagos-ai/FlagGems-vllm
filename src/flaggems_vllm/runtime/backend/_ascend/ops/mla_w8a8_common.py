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

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import (  # noqa: F401
    QUANT_MODE_DEQF16,
    QUANT_MODE_F322BF16,
    QUANT_MODE_NO_QUANT,
    TILE_PIPE_FIX,
    TILE_PIPE_M,
    TILE_PIPE_MTE1,
    TILE_PIPE_MTE2,
    cube_raw_ops_available,
)
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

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

_DSA_FEATURES = (
    "dsa.alloc",
    "dsa.subview",
    "dsa.to_buffer",
    "dsa.to_tensor",
    "dsa.tile_set_flag",
    "dsa.tile_wait_flag",
    "raw.call",
)

_BASE_TLE_ATTRS = (
    *_DSA_FEATURES,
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
        if not tle.is_tle_supported(_DSA_FEATURES):
            return False
    except AttributeError:
        pass
    return has_triton_tle_attrs(_BASE_TLE_ATTRS)


@functools.lru_cache(maxsize=1)
def has_dense_mla_ops() -> bool:
    return _has_tle_raw_mla_base() and _VEC_RAW_CPP.is_file()


@functools.lru_cache(maxsize=1)
def has_sparse_mla_ops() -> bool:
    return _has_tle_raw_mla_base() and _VEC_RAW_CPP.is_file()


@functools.lru_cache(maxsize=1)
def has_sharedkv_fp8_ops() -> bool:
    return _has_tle_raw_mla_base() and _DEQUANT_CPP.is_file()


HAS_DENSE_MLA_OPS = has_dense_mla_ops()
HAS_SPARSE_MLA_OPS = has_sparse_mla_ops()
HAS_SHAREDKV_FP8_OPS = has_sharedkv_fp8_ops()


if dialect is not None and _VEC_RAW_CPP.is_file():

    @dialect(
        name="cann",
        file=_VEC_RAW_CPP,
        extern_func_name="vec_f16_to_s8_rint_2d",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
    )
    def _vec_f16_to_s8_rint_2d(*args, **kwargs):
        raise NotImplementedError("CANN dialect op is only callable in Triton JIT")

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
_SCRATCH_BACKING: dict[tuple[str, int, int], torch.Tensor] = {}


def current_npu_stream(dev_idx: int) -> int:
    from triton.runtime.driver import driver

    return driver.active.get_current_stream(dev_idx)


def get_scratch_backing(
    namespace: str,
    device: torch.device,
    dev_idx: int,
    stream: int,
    needed_i32: int,
) -> torch.Tensor:
    """Return a grow-only per-(namespace, device, stream) int32 scratch buffer."""
    key = (namespace, dev_idx, stream)
    with _SCRATCH_LOCK:
        backing = _SCRATCH_BACKING.get(key)
        if backing is None or backing.numel() < needed_i32:
            backing = torch.empty(needed_i32, dtype=torch.int32, device=device)
            _SCRATCH_BACKING[key] = backing
        return backing


def lru_put(
    cache: OrderedDict, key: tuple[object, ...], val: object, limit: int
) -> None:
    cache[key] = val
    cache.move_to_end(key)
    if len(cache) > limit:
        cache.popitem(last=False)
