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

"""Ascend dense paged W8A8 FlashMLA decode and shared MLA runtime helpers."""

import functools
import importlib.util
import logging
import math
import struct
from collections import OrderedDict
from pathlib import Path
from threading import RLock
from typing import Optional

import torch
import triton
import triton.language as tl
from triton import knobs

from flaggems_vllm import runtime
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
    D_CKV,
    D_ROPE,
    PAGE_SIZE,
    validate_dense_query_layout,
)
from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import (
    TILE_PIPE_FIX,
    TILE_PIPE_M,
    TILE_PIPE_MTE1,
    TILE_PIPE_MTE2,
    cube_fixpipe_f32_noquant,
    cube_fixpipe_s32_deqf16,
    cube_fixpipe_s32_noquant,
    cube_mmad_l1_bf16,
    cube_mmad_l1_s8,
    cube_nd2nz_bf16,
    cube_nd2nz_s8,
    cube_raw_ops_available,
    ensure_cube_mix_mode,
)
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

try:
    import triton.language.extra.cann.extension as al
except (AttributeError, ImportError, RuntimeError):
    al = None

try:
    from flaggems_vllm.runtime.backend._ascend.ops.attention import PIPE, stage_sync
except (AttributeError, ImportError, RuntimeError):
    PIPE = None
    stage_sync = None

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
    return _has_tle_raw_mla_base() and _VEC_RAW_CPP.is_file()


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


@triton.jit
def _cube_load_q_to_l1(
    Q,
    QR,
    q_l1_off,
    qr_l1_off,
    b,
    head,
    H: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    BAND: tl.constexpr,
):
    if S == 2 and BAND < H:
        q_row0 = b.to(tl.int64) * 2 * H + head
        q_row1 = q_row0 + H
        cube_nd2nz_s8(Q + q_row0 * 512, q_l1_off, BAND, 512, 512, M)
        cube_nd2nz_s8(Q + q_row1 * 512, q_l1_off + BAND * 32, BAND, 512, 512, M)
        cube_nd2nz_bf16(QR + q_row0 * 64, qr_l1_off, BAND, 64, 64, M)
        cube_nd2nz_bf16(QR + q_row1 * 64, qr_l1_off + BAND * 32, BAND, 64, 64, M)
    else:
        q_row = b.to(tl.int64) * S * H + head
        cube_nd2nz_s8(Q + q_row * 512, q_l1_off, M, 512, 512, M)
        cube_nd2nz_bf16(QR + q_row * 64, qr_l1_off, M, 64, 64, M)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3)


@triton.jit
def _cube_copy_k_chunk(
    K,
    Table,
    kc_l1_off,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    PAGES_PER_GRP: tl.constexpr = 6,
):
    p0 = ch * 2
    p_idx0 = tl.minimum(group * PAGES_PER_GRP + p0, pages - 1)
    p_idx1 = tl.minimum(group * PAGES_PER_GRP + p0 + 1, pages - 1)
    pg0 = tl.load(Table + tab_base + p_idx0).to(tl.int64)
    pg1 = tl.load(Table + tab_base + p_idx1).to(tl.int64)
    if pg1 == pg0 + 1:
        cube_nd2nz_s8(K + pg0 * (64 * 512), kc_l1_off, 128, 512, 512, 128)
    else:
        cube_nd2nz_s8(K + pg0 * (64 * 512), kc_l1_off, 64, 512, 512, 128)
        cube_nd2nz_s8(K + pg1 * (64 * 512), kc_l1_off + 64 * 32, 64, 512, 512, 128)


@triton.jit
def _cube_copy_kr_chunk(
    KR,
    Table,
    krc_l1_off,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    PAGES_PER_GRP: tl.constexpr = 6,
):
    p0 = ch * 2
    p_idx0 = tl.minimum(group * PAGES_PER_GRP + p0, pages - 1)
    p_idx1 = tl.minimum(group * PAGES_PER_GRP + p0 + 1, pages - 1)
    pg0 = tl.load(Table + tab_base + p_idx0).to(tl.int64)
    pg1 = tl.load(Table + tab_base + p_idx1).to(tl.int64)
    if pg1 == pg0 + 1:
        cube_nd2nz_bf16(KR + pg0 * (64 * 64), krc_l1_off, 128, 64, 64, 128)
    else:
        cube_nd2nz_bf16(KR + pg0 * (64 * 64), krc_l1_off, 64, 64, 64, 128)
        cube_nd2nz_bf16(KR + pg1 * (64 * 64), krc_l1_off + 64 * 32, 64, 64, 64, 128)


@triton.jit
def _cube_qk_s8_tile(
    q_l1_off,
    kc_l1_off,
    c_l0_off,
    C_dst,
    step_start: tl.constexpr,
    C_EV: tl.constexpr,
    WAIT_FIX: tl.constexpr,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
):
    if WAIT_FIX:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, C_EV)
    cube_mmad_l1_s8(c_l0_off, q_l1_off, kc_l1_off, M, 512, 128, 1, 1, step_start, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, C_EV)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, C_EV)
    dst_stride: tl.constexpr = 128 if PLANAR_CR else 384
    cube_fixpipe_s32_noquant(C_dst, c_l0_off, 128, M, M, dst_stride)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, C_EV)


@triton.jit
def _cube_rope_bf16_tile(
    qr_l1_off,
    krc_l1_off,
    r_l0_off,
    R_dst,
    K,
    Table,
    next_kc_l1_off,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    r_step: tl.constexpr,
    R_EV: tl.constexpr,
    WAIT_FIX: tl.constexpr,
    DRAIN_END: tl.constexpr,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
    DO_REFILL_NEXT_K: tl.constexpr,
    REFILL_NEXT_K,
):
    if DO_REFILL_NEXT_K:
        if REFILL_NEXT_K:
            _cube_copy_k_chunk(K, Table, next_kc_l1_off, tab_base, group + 1, pages, ch)
    if WAIT_FIX:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, R_EV)
    cube_mmad_l1_bf16(
        r_l0_off,
        qr_l1_off,
        krc_l1_off,
        M,
        64,
        128,
        1,
        1,
        r_step,
        1 if DRAIN_END else 0,
    )
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, R_EV)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, R_EV)
    dst_stride: tl.constexpr = 128 if PLANAR_CR else 384
    cube_fixpipe_f32_noquant(R_dst, r_l0_off, 128, M, M, dst_stride)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, R_EV)


@triton.jit
def _cube_qk_rope_window(
    q_l1_off,
    qr_l1_off,
    k_l1_base,
    next_k_l1_base,
    tmp_l1_base,
    K,
    KR,
    Table,
    C,
    R,
    tab_base,
    c_base,
    group,
    pages,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
    K_PRELOADED: tl.constexpr,
    REFILL_NEXT_K,
):
    DB_L0C: tl.constexpr = M <= 64
    TILE_L0C_BYTES: tl.constexpr = 512 * M
    tl.static_assert(tmp_l1_base + 3 * 16384 <= 512 * 1024)

    if not K_PRELOADED:
        _cube_copy_k_chunk(K, Table, k_l1_base, tab_base, group, pages, 0)
    _cube_copy_kr_chunk(KR, Table, tmp_l1_base, tab_base, group, pages, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    for ch in tl.static_range(0, 3):
        if ch == 0:
            if not K_PRELOADED:
                _cube_copy_k_chunk(
                    K, Table, k_l1_base + 65536, tab_base, group, pages, 1
                )
            _cube_copy_kr_chunk(
                KR, Table, tmp_l1_base + 16384, tab_base, group, pages, 1
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1)
        elif ch == 1:
            if not K_PRELOADED:
                _cube_copy_k_chunk(
                    K, Table, k_l1_base + 2 * 65536, tab_base, group, pages, 2
                )
            _cube_copy_kr_chunk(
                KR, Table, tmp_l1_base + 2 * 16384, tab_base, group, pages, 2
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 2)

        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, ch)
        ch_off = (ch * (M * 128)) if PLANAR_CR else (ch * 128)
        _cube_qk_s8_tile(
            q_l1_off,
            k_l1_base + ch * 65536,
            ((ch & 1) if DB_L0C else 0) * TILE_L0C_BYTES,
            C + c_base + ch_off,
            ch * 3,
            (ch & 1) if DB_L0C else 0,
            (ch >= 2) if DB_L0C else (ch >= 1),
            M,
            PLANAR_CR,
        )
        _cube_rope_bf16_tile(
            qr_l1_off,
            tmp_l1_base + ch * 16384,
            ((2 + (ch & 1)) if DB_L0C else 1) * TILE_L0C_BYTES,
            R + c_base + ch_off,
            K,
            Table,
            next_k_l1_base + ch * 65536,
            tab_base,
            group,
            pages,
            ch,
            ch * 3 + 2,
            (2 + (ch & 1)) if DB_L0C else 2,
            (ch >= 2) if DB_L0C else (ch >= 1),
            ch == 2,
            M,
            PLANAR_CR,
            not K_PRELOADED,
            REFILL_NEXT_K,
        )

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    if DB_L0C:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)


@triton.jit
def _cube_pv_single(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1_base,
    tmp_l1_base,
    K,
    Table,
    tab_base,
    refill_group,
    pages,
    DO_REFILL_K,
    M: tl.constexpr,
    PLANAR_P: tl.constexpr,
    NCHUNKS: tl.constexpr = 3,
    PAGES_PER_GRP: tl.constexpr = 6,
):
    PV_N: tl.constexpr = 256 if M <= 64 else 128
    PV_NT: tl.constexpr = 512 // PV_N
    P_CHUNK_BYTES: tl.constexpr = 128 * M
    tl.static_assert(tmp_l1_base + NCHUNKS * P_CHUNK_BYTES <= 512 * 1024)

    if PLANAR_P:
        cube_nd2nz_s8(p_gm_ptr, tmp_l1_base, M, 128, 128, M)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        cube_nd2nz_s8(p_gm_ptr + M * 128, tmp_l1_base + P_CHUNK_BYTES, M, 128, 128, M)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1)
        cube_nd2nz_s8(
            p_gm_ptr + 2 * (M * 128), tmp_l1_base + 2 * P_CHUNK_BYTES, M, 128, 128, M
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 2)
    else:
        cube_nd2nz_s8(p_gm_ptr, tmp_l1_base, M, NCHUNKS * 128, NCHUNKS * 128, M)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    for nt in tl.static_range(0, PV_NT):
        c_off = (nt & 1) * 65536
        if nt >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, nt & 1)
        for kt in tl.static_range(0, NCHUNKS):
            if PLANAR_P and nt == 0:
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, kt)
            cube_mmad_l1_s8(
                c_off,
                tmp_l1_base + kt * P_CHUNK_BYTES,
                v_l1_base + kt * 65536 + nt * (PV_N // 32) * 4096,
                M,
                128,
                PV_N,
                0,
                1 if kt == 0 else 0,
                nt * NCHUNKS + kt,
                0,
            )
            if nt == PV_NT - 1:
                if DO_REFILL_K:
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, kt)
                    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, kt)
                    _cube_copy_k_chunk(
                        K,
                        Table,
                        v_l1_base + kt * 65536,
                        tab_base,
                        refill_group,
                        pages,
                        kt,
                        PAGES_PER_GRP,
                    )

        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, nt & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, nt & 1)
        cube_fixpipe_s32_deqf16(
            pv_gm_ptr + nt * PV_N,
            c_off,
            PV_N,
            M,
            M,
            512,
            DEQ_BITS_FP16,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, nt & 1)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 1)


DENSE_FAST_L_SUM_THRESHOLD = tl.constexpr(12.0)


@triton.jit
def _vec_build_balanced_plan(
    Lens,
    Plan_gs,
    Plan_ge,
    Plan_ps,
    Plan_meta,
    core,
    BATCH,
    TASKS,
    CORES: tl.constexpr,
    G_TOKENS: tl.constexpr,
    GROUPS_PER_REQ: tl.constexpr,
):
    PLAN_CAP: tl.constexpr = 128 * GROUPS_PER_REQ
    offs_t = tl.arange(0, PLAN_CAP)
    offs_8 = tl.arange(0, 8)
    if GROUPS_PER_REQ == 1:
        lens_v = tl.load(Lens + offs_t, mask=offs_t < BATCH, other=0)
    else:
        req_idx = (offs_t >> 1) if GROUPS_PER_REQ == 2 else (offs_t // GROUPS_PER_REQ)
        lens_v = tl.load(Lens + req_idx, mask=req_idx < BATCH, other=0)
    g_v = tl.where(
        (offs_t < TASKS) & (lens_v > 0),
        (lens_v + G_TOKENS - 1) // G_TOKENS,
        0,
    )
    ends_v = tl.cumsum(g_v, axis=0)
    starts_v = ends_v - g_v
    w_total = tl.sum(g_v, axis=0)
    w_start = (w_total * core) // CORES
    w_end = (w_total * (core + 1)) // CORES
    in_core = (w_start < w_end) & (g_v > 0) & (starts_v < w_end) & (ends_v > w_start)
    gs_v = tl.where(in_core, tl.maximum(w_start - starts_v, 0), 0)
    ge_v = tl.where(in_core, tl.minimum(w_end - starts_v, g_v), 0)
    ps_v = tl.where(
        (gs_v == 0) & (ge_v == g_v),
        -1,
        tl.where(gs_v > 0, core * 2, core * 2 + 1),
    )
    has_any = tl.max(in_core.to(tl.int32), axis=0) != 0
    t_lo = tl.where(has_any, tl.min(tl.where(in_core, offs_t, PLAN_CAP), axis=0), 0)
    t_hi_excl = tl.where(has_any, tl.max(tl.where(in_core, offs_t, -1), axis=0) + 1, 0)
    tl.store(Plan_gs + core * PLAN_CAP + offs_t, gs_v)
    tl.store(Plan_ge + core * PLAN_CAP + offs_t, ge_v)
    tl.store(Plan_ps + core * PLAN_CAP + offs_t, ps_v)
    meta = tl.where(offs_8 == 0, t_lo, tl.where(offs_8 == 1, t_hi_excl, 0))
    tl.store(Plan_meta + core * 32 + offs_8, meta)


@triton.jit
def _vec_merge_one_slice(
    PartOut,
    PartM,
    PartL,
    c_first,
    c_last,
    w_total,
    r_base,
    offs_mr,
    offs_512,
    CORES: tl.constexpr,
    M: tl.constexpr,
    MERGE_R: tl.constexpr,
):
    m_all = tl.full((MERGE_R, 1), -float("inf"), dtype=tl.float32)
    for c in range(c_first, c_last + 1):
        cw0 = (w_total * c) // CORES
        cw1 = (w_total * (c + 1)) // CORES
        if cw0 < cw1:
            pslot = tl.where(c == c_first, c * 2 + 1, c * 2)
            ms = tl.load(PartM + pslot.to(tl.int64) * M + r_base + offs_mr)[:, None]
            m_all = tl.maximum(m_all, ms, propagate_nan=tl.PropagateNan.ALL)

    safe_m = tl.where(m_all > -float("inf"), m_all, 0.0)
    denom = tl.zeros((MERGE_R, 1), dtype=tl.float32)
    m_acc = tl.zeros((MERGE_R, 512), dtype=tl.float32)
    for c in range(c_first, c_last + 1):
        cw0 = (w_total * c) // CORES
        cw1 = (w_total * (c + 1)) // CORES
        if cw0 < cw1:
            pslot = tl.where(c == c_first, c * 2 + 1, c * 2)
            p_base = pslot.to(tl.int64) * M + r_base + offs_mr
            ms = tl.load(PartM + p_base)[:, None]
            ls = tl.load(PartL + p_base)[:, None]
            ws = ls * tl.exp(ms - safe_m)
            denom += ws
            po = tl.load(PartOut + p_base[:, None] * 512 + offs_512[None, :]).to(
                tl.float32
            )
            m_acc += po * ws

    is_empty = denom <= 0.0
    safe_lse = tl.where(is_empty, 0.0, safe_m + tl.log(tl.maximum(denom, 1.0e-30)))
    lse_fin = tl.where(is_empty, float("inf"), safe_lse)
    inv_d = tl.where(is_empty, 0.0, 1.0 / tl.maximum(denom, 1.0e-30))
    out_bf16 = tl.where(is_empty, 0.0, m_acc * inv_d).to(tl.bfloat16)
    return out_bf16, lse_fin


@triton.jit
def _vec_merge_balanced_splits(
    Lens,
    PartOut,
    PartM,
    PartL,
    Lse_tmp,
    Out,
    Lse,
    core,
    sub_id,
    offs_512,
    BATCH,
    TASKS,
    CORES: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    G_TOKENS: tl.constexpr,
    GROUPS_PER_REQ: tl.constexpr,
):
    al.sync_block_all("all_vector", 0)
    vid = core * 2 + sub_id
    PLAN_CAP: tl.constexpr = 128 * GROUPS_PER_REQ
    band: tl.constexpr = M // S
    offs_t = tl.arange(0, PLAN_CAP)
    if GROUPS_PER_REQ == 1:
        lens_v = tl.load(Lens + offs_t, mask=offs_t < BATCH, other=0)
    else:
        req_idx = (offs_t >> 1) if GROUPS_PER_REQ == 2 else (offs_t // GROUPS_PER_REQ)
        lens_v = tl.load(Lens + req_idx, mask=req_idx < BATCH, other=0)
    g_v = tl.where(
        (offs_t < TASKS) & (lens_v > 0),
        (lens_v + G_TOKENS - 1) // G_TOKENS,
        0,
    )
    ends_v = tl.cumsum(g_v, axis=0)
    starts_v = ends_v - g_v
    w_total = tl.sum(g_v, axis=0)
    cf_v = tl.full((PLAN_CAP,), CORES, dtype=tl.int32)
    cl_v = tl.full((PLAN_CAP,), -1, dtype=tl.int32)
    for c in range(CORES):
        cw0 = (w_total * c) // CORES
        cw1 = (w_total * (c + 1)) // CORES
        hit = (cw0 < cw1) & (g_v > 0) & (starts_v < cw1) & (ends_v > cw0)
        cf_v = tl.where(hit & (c < cf_v), c, cf_v)
        cl_v = tl.where(hit & (c > cl_v), c, cl_v)
    is_split_v = (g_v > 0) & (cf_v < cl_v)
    split_rank = tl.cumsum(is_split_v.to(tl.int32), axis=0) - 1
    num_splits = tl.sum(is_split_v.to(tl.int32), axis=0)

    MERGE_R: tl.constexpr = 4 if M >= 128 else (8 if band >= 16 else band)
    MERGE_GROUPS: tl.constexpr = band // MERGE_R
    offs_mr = tl.arange(0, MERGE_R)
    offs_2 = tl.arange(0, 2)

    if num_splits > 0:
        total_merge = num_splits * MERGE_GROUPS
        for mt in tl.range(vid, total_merge, CORES * 2, disable_licm=True):
            sp_idx = mt // MERGE_GROUPS
            h_off = (mt % MERGE_GROUPS) * MERGE_R
            match = is_split_v & (split_rank == sp_idx)
            m_t = tl.sum(tl.where(match, offs_t, 0), axis=0)
            m_b = m_t // GROUPS_PER_REQ
            h_base = (m_t % GROUPS_PER_REQ) * band
            c_first = tl.sum(tl.where(match, cf_v, 0), axis=0)
            c_last = tl.sum(tl.where(match, cl_v, 0), axis=0)

            if S == 1:
                out0, lse0 = _vec_merge_one_slice(
                    PartOut,
                    PartM,
                    PartL,
                    c_first,
                    c_last,
                    w_total,
                    h_off,
                    offs_mr,
                    offs_512,
                    CORES,
                    M,
                    MERGE_R,
                )
                r0 = m_b.to(tl.int64) * H + h_base + h_off + offs_mr
                tl.store(Out + r0[:, None] * 512 + offs_512[None, :], out0)
                tl.store(Lse + r0, lse0.reshape(MERGE_R))
            else:
                lse0 = tl.zeros((MERGE_R, 1), dtype=tl.float32)
                lse1 = tl.zeros((MERGE_R, 1), dtype=tl.float32)
                for q in range(2):
                    out_q, lse_q = _vec_merge_one_slice(
                        PartOut,
                        PartM,
                        PartL,
                        c_first,
                        c_last,
                        w_total,
                        q * band + h_off,
                        offs_mr,
                        offs_512,
                        CORES,
                        M,
                        MERGE_R,
                    )
                    r_q = (m_b.to(tl.int64) * 2 + q) * H + h_base + h_off + offs_mr
                    tl.store(Out + r_q[:, None] * 512 + offs_512[None, :], out_q)
                    lse0 = tl.where(q == 0, lse_q, lse0)
                    lse1 = tl.where(q == 1, lse_q, lse1)
                lse_pair = tl.where(offs_2[None, :] == 0, lse0, lse1)
                tl.store(
                    Lse
                    + (m_b.to(tl.int64) * H + h_base + h_off + offs_mr)[:, None] * 2
                    + offs_2[None, :],
                    lse_pair,
                )

    if S == 2:
        offs_band = tl.arange(0, band)
        for t_e in tl.range(vid, TASKS, CORES * 2, disable_licm=True):
            t_split = tl.sum(
                tl.where(offs_t == t_e, is_split_v.to(tl.int32), 0), axis=0
            )
            if t_split == 0:
                b_e = t_e // GROUPS_PER_REQ
                h_e = (t_e % GROUPS_PER_REQ) * band
                l0 = tl.load(Lse_tmp + (b_e.to(tl.int64) * 2) * H + h_e + offs_band)
                l1 = tl.load(Lse_tmp + (b_e.to(tl.int64) * 2 + 1) * H + h_e + offs_band)
                lse_blk = tl.where(offs_2[None, :] == 0, l0[:, None], l1[:, None])
                tl.store(
                    Lse
                    + (b_e.to(tl.int64) * H + h_e + offs_band)[:, None] * 2
                    + offs_2[None, :],
                    lse_blk,
                )


@triton.jit
def _vec_pv_db4_fast_full(
    C,
    R,
    P,
    c_sub_base,
    p_hi_base,
    slot,
    qs_buf,
    m_buf,
    l_buf,
    m_save_buf,
    l_save_buf,
    alpha_buf,
    step_buf,
    ks0,
    ks1,
    ks2,
    ks_s0,
    ks_s1,
    ks_s2,
    ks_max_s,
    offs_r,
    offs_128,
    SUB_M: tl.constexpr,
    ROW_TILE: tl.constexpr,
    NUM_TILES: tl.constexpr,
    CR_STRIDE: tl.constexpr,
    CH1_OFF: tl.constexpr,
    CH2_OFF: tl.constexpr,
    AS_DTYPE: tl.constexpr,
):
    """Branchless 1-digit fast path for M=128 full windows with peaked fallback.

    Caller guarantees ks_max_s <= 507.0 so step_t cannot overflow FP16 when
    not peaked; a single post-loop tl.min(l_buf) detects any late spike
    without inserting per-tile PIPE_V->PIPE_S scalar syncs in the hot loop.
    """
    tle.dsa.to_buffer(tle.dsa.to_tensor(m_buf, writable=False), bind_buffer=m_save_buf)
    tle.dsa.to_buffer(tle.dsa.to_tensor(l_buf, writable=False), bind_buffer=l_save_buf)
    for t in range(NUM_TILES):
        t_off = t * ROW_TILE
        qs_t = tle.dsa.to_tensor(
            tle.dsa.subview(qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        )
        m_prev_t = tle.dsa.to_tensor(
            tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        )
        l_prev_t = tle.dsa.to_tensor(
            tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        )

        row_c_off = c_sub_base + (t_off + offs_r)[:, None] * CR_STRIDE
        c0 = tl.load(C + row_c_off + offs_128[None, :])
        r0 = tl.load(R + row_c_off + offs_128[None, :])
        c1 = tl.load(C + row_c_off + (CH1_OFF + offs_128)[None, :])
        r1 = tl.load(R + row_c_off + (CH1_OFF + offs_128)[None, :])
        qk0 = qs_t * ks0
        s0 = (c0.to(tl.float32) + r0) * qk0

        c2 = tl.load(C + row_c_off + (CH2_OFF + offs_128)[None, :])
        r2 = tl.load(R + row_c_off + (CH2_OFF + offs_128)[None, :])
        qk1 = qs_t * ks1
        s1 = (c1.to(tl.float32) + r1) * qk1

        qk2 = qs_t * ks2
        s2 = (c2.to(tl.float32) + r2) * qk2

        t_max = tl.maximum(
            tl.maximum(s0, s1, propagate_nan=tl.PropagateNan.ALL),
            s2,
            propagate_nan=tl.PropagateNan.ALL,
        )
        m_local = tl.max(t_max, axis=1, keep_dims=True)
        safe_local = tl.maximum(m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL)
        m_now = tl.maximum(m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL)
        safe_now = tl.maximum(m_now, -1.0e30, propagate_nan=tl.PropagateNan.ALL)
        alpha_t = tl.exp(m_prev_t - safe_now)
        beta_t = tl.exp(m_local - safe_now)
        l_prev_scaled = l_prev_t * alpha_t

        row_p_off = (t_off + offs_r)[:, None] * CR_STRIDE
        weight0 = tl.exp(s0 - safe_local)
        prob_sum = weight0
        tl.store(
            P + p_hi_base + row_p_off + offs_128[None, :],
            _quantize_s8_rint_f16(weight0.to(tl.float16) * ks_s0),
        )
        weight1 = tl.exp(s1 - safe_local)
        prob_sum = prob_sum + weight1
        tl.store(
            P + p_hi_base + row_p_off + (CH1_OFF + offs_128)[None, :],
            _quantize_s8_rint_f16(weight1.to(tl.float16) * ks_s1),
        )
        weight2 = tl.exp(s2 - safe_local)
        prob_sum = prob_sum + weight2
        tl.store(
            P + p_hi_base + row_p_off + (CH2_OFF + offs_128)[None, :],
            _quantize_s8_rint_f16(weight2.to(tl.float16) * ks_s2),
        )

        local_sum = tl.sum(prob_sum, axis=1, keep_dims=True)
        l_now = l_prev_scaled + local_sum * beta_t
        inv_l_now = 1.0 / tl.maximum(l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
        acc_scale_t = l_prev_scaled * inv_l_now
        step_t = (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)) * beta_t * inv_l_now

        tle.dsa.to_buffer(
            m_now,
            bind_buffer=tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
        )
        tle.dsa.to_buffer(
            l_now,
            bind_buffer=tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
        )
        tle.dsa.to_buffer(
            acc_scale_t.to(AS_DTYPE),
            bind_buffer=tle.dsa.subview(
                alpha_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
            ),
        )
        tle.dsa.to_buffer(
            step_t,
            bind_buffer=tle.dsa.subview(
                step_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
            ),
        )
    peaked_hit = tl.min(tle.dsa.to_tensor(l_buf, writable=False)) < (
        DENSE_FAST_L_SUM_THRESHOLD
    )
    if peaked_hit:
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(m_save_buf, writable=False), bind_buffer=m_buf
        )
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(l_save_buf, writable=False), bind_buffer=l_buf
        )
    return peaked_hit


@triton.jit
def _accum_pv_tile(acc_sv, upd_h, acc_scale_h, step_f32, prev_fp32_step, is_first):
    """Accumulate one PV tile into acc_sv without yielding extra 16x512 UB buffers."""
    if prev_fp32_step != 0:
        need_split = step_f32 > 65504.0
        step_lo_h = tl.where(need_split, step_f32 * (1.0 / 4096.0), step_f32).to(
            tl.float16
        )
        step_hi_h = tl.where(need_split, 4096.0, 1.0).to(tl.float16)
        if is_first:
            tle.dsa.to_buffer((upd_h * step_lo_h) * step_hi_h, bind_buffer=acc_sv)
        else:
            acc_prev_h = tle.dsa.to_tensor(acc_sv, writable=False)
            tle.dsa.to_buffer(
                acc_prev_h * acc_scale_h + (upd_h * step_lo_h) * step_hi_h,
                bind_buffer=acc_sv,
            )
    else:
        step_h = step_f32.to(tl.float16)
        if is_first:
            tle.dsa.to_buffer(upd_h * step_h, bind_buffer=acc_sv)
        else:
            acc_prev_h = tle.dsa.to_tensor(acc_sv, writable=False)
            tle.dsa.to_buffer(
                acc_prev_h * acc_scale_h + upd_h * step_h, bind_buffer=acc_sv
            )


@triton.jit(do_not_specialize=["TASKS", "WIDTH", "FLAG_STRIDE", "BATCH"])
def window_pipeline(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Table,
    Lens,
    C,
    R,
    P,
    PV,
    PV_h,
    Out,
    Lse,
    TASKS,
    WIDTH,
    FLAG_STRIDE,
    CORES: tl.constexpr,
    SCALE: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    CAUSAL: tl.constexpr,
    M: tl.constexpr,
    BATCH,
    STRIDE: tl.constexpr,
    SPLIT_BALANCED: tl.constexpr = False,
):
    G_TOKENS: tl.constexpr = 384
    # The FP16 cast and RTNE digit contribute at most 1/32 and 1/2 rounding
    # error on [0, 127]. floor(127 / (1/32 + 1/2)) uses the full signed range.
    LOW_RADIX: tl.constexpr = 239.0
    PLANAR: tl.constexpr = M >= 64
    core = tl.program_id(0)

    GROUPS_PER_REQ: tl.constexpr = (H * S) // M
    PLAN_CAP: tl.constexpr = 128 * GROUPS_PER_REQ

    # Per-core scratch layout after PV ping-pong buffers (4 * M * 512 int32s/core):
    # - Flags:   CORES * FLAG_STRIDE * 16 int32s (unique 64B slot per step to
    #            avoid Ascend 910B AIC scalar D-cache stale reads across steps)
    # - When SPLIT_BALANCED: Plan_{gs,ge,ps} (3*PLAN_CAP*CORES), Plan_meta (32*CORES),
    #   PartOut (CORES*M*512 i32 = 2*CORES*M*512 f16), PartM/PartL (2*2*CORES*M f32),
    #   followed by Lse_tmp (BATCH * 2 * H f32).
    # - Otherwise: Plan (CORES * STRIDE i32), followed by Lse_tmp.
    flags_total_i32 = CORES * (FLAG_STRIDE.to(tl.int64) * 16)
    Flags = PV + CORES * (4 * M * 512)
    Plan = Flags + flags_total_i32
    if SPLIT_BALANCED:
        Plan_gs = Plan
        Plan_ge = Plan_gs + CORES * PLAN_CAP
        Plan_ps = Plan_ge + CORES * PLAN_CAP
        Plan_meta = Plan_ps + CORES * PLAN_CAP
        PartOut = (
            PV_h + (CORES * (4 * M * 512 + 3 * PLAN_CAP + 32) + flags_total_i32) * 2
        )
        PartM = (Plan_meta + CORES * 32 + CORES * (M * 512)).to(
            tl.pointer_type(tl.float32)
        )
        PartL = PartM + 2 * CORES * M
        Lse_tmp = PartL + 2 * CORES * M
    else:
        Lse_tmp = (Plan + CORES * STRIDE).to(tl.pointer_type(tl.float32))

    SUB_M: tl.constexpr = M // 2
    band: tl.constexpr = M // S
    ROW_TILE: tl.constexpr = 16 if SUB_M >= 16 else 8
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    PV_DB4: tl.constexpr = NUM_TILES == 4
    AS_DTYPE: tl.constexpr = tl.float16 if PV_DB4 else tl.float32
    USE_KSS2D: tl.constexpr = (S == 1) and (M == 64)

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, C)
        al.sync_block_wait("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        al.sync_block_set("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

        k0_l1_base: tl.constexpr = 0
        k1_l1_base: tl.constexpr = 3 * 65536
        q_l1_off: tl.constexpr = 6 * 65536
        qr_l1_off: tl.constexpr = q_l1_off + 512 * M
        tmp_l1_base: tl.constexpr = qr_l1_off + 128 * M
        tl.static_assert(tmp_l1_base + 48 * 1024 <= 512 * 1024)

        if SPLIT_BALANCED:
            c_iter_start = tl.load(Plan_meta + core * 32 + 0)
            c_iter_end = tl.load(Plan_meta + core * 32 + 1)
            c_iter_step = 1
        else:
            c_iter_start = core
            c_iter_end = TASKS
            c_iter_step = CORES

        c_flag_step = tl.full((), 0, dtype=tl.int64)
        for index in tl.range(c_iter_start, c_iter_end, c_iter_step, disable_licm=True):
            if SPLIT_BALANCED:
                b = index // GROUPS_PER_REQ
                head = (index % GROUPS_PER_REQ) * band
                n = tl.load(Lens + b)
                pages = tl.cdiv(n, 64)
                gs = tl.load(Plan_gs + core * PLAN_CAP + index)
                ge = tl.load(Plan_ge + core * PLAN_CAP + index)
                local_groups = ge - gs
            else:
                task = index
                if STRIDE:
                    task = tl.load(Plan + core * STRIDE + index // CORES)
                b = task // (H // band)
                head = task % (H // band) * band
                n = tl.load(Lens + b)
                pages = tl.cdiv(n, 64)
                gs = 0
                local_groups = tl.cdiv(n, G_TOKENS)
            if local_groups > 0:
                _cube_load_q_to_l1(Q, QR, q_l1_off, qr_l1_off, b, head, H, S, M, band)

                tab_base = b.to(tl.int64) * WIDTH
                slot_idx_0 = (core * 2).to(tl.int64)
                slot_idx_1 = (core * 2 + 1).to(tl.int64)
                c_base0 = slot_idx_0 * M * G_TOKENS
                c_base1 = slot_idx_1 * M * G_TOKENS
                p_hi_base_0 = slot_idx_0 * (2 * M * G_TOKENS)
                p_lo_base_0 = p_hi_base_0 + M * G_TOKENS
                pv_hi_base_0 = slot_idx_0 * (2 * M * 512)
                pv_lo_base_0 = pv_hi_base_0 + M * 512
                p_hi_base_1 = slot_idx_1 * (2 * M * G_TOKENS)
                p_lo_base_1 = p_hi_base_1 + M * G_TOKENS
                pv_hi_base_1 = slot_idx_1 * (2 * M * 512)
                pv_lo_base_1 = pv_hi_base_1 + M * 512
                _cube_qk_rope_window(
                    q_l1_off,
                    qr_l1_off,
                    k0_l1_base,
                    k1_l1_base,
                    tmp_l1_base,
                    K,
                    KR,
                    Table,
                    C,
                    R,
                    tab_base,
                    c_base0,
                    gs,
                    pages,
                    M,
                    PLANAR,
                    False,
                    local_groups > 1,
                )
                stage_sync(0, 0, False)

                for local_g in tl.range(0, local_groups, 2, disable_licm=True):
                    group = gs + local_g
                    # Even phase (slot 0): QK on k1 (group+1), PV on k0 (group) with refill to k0 (group+2).
                    has_next_0 = local_g + 1 < local_groups
                    if has_next_0:
                        _cube_qk_rope_window(
                            q_l1_off,
                            qr_l1_off,
                            k1_l1_base,
                            k0_l1_base,
                            tmp_l1_base,
                            K,
                            KR,
                            Table,
                            C,
                            R,
                            tab_base,
                            c_base1,
                            group + 1,
                            pages,
                            M,
                            PLANAR,
                            True,
                            False,
                        )
                        stage_sync(1, 0, False)

                    stage_sync(0, 1, True)
                    flag_off_0 = (core.to(tl.int64) * FLAG_STRIDE + c_flag_step) * 16
                    c_flag_step += 1
                    need_lo_0 = 1
                    use_fast_1d_0 = (n > 1024) & ((n - group * G_TOKENS) > 64)
                    if use_fast_1d_0:
                        f0_0 = tl.load(Flags + flag_off_0)
                        f1_0 = tl.load(Flags + flag_off_0 + 8)
                        need_lo_0 = tl.where((f0_0 | f1_0) != 0, 1, 0)

                    refill_k_0 = local_g + 2 < local_groups
                    _cube_pv_single(
                        P + p_hi_base_0,
                        PV_h + pv_hi_base_0,
                        k0_l1_base,
                        tmp_l1_base,
                        K,
                        Table,
                        tab_base,
                        group + 2,
                        pages,
                        refill_k_0 & (need_lo_0 == 0),
                        M,
                        PLANAR,
                    )
                    if need_lo_0 != 0:
                        _cube_pv_single(
                            P + p_lo_base_0,
                            PV_h + pv_lo_base_0,
                            k0_l1_base,
                            tmp_l1_base,
                            K,
                            Table,
                            tab_base,
                            group + 2,
                            pages,
                            refill_k_0,
                            M,
                            PLANAR,
                        )
                    stage_sync(0, 2, False)

                    # Odd phase (slot 1): QK on k0 (group+2), PV on k1 (group+1) with refill to k1 (group+3).
                    if has_next_0:
                        group1 = group + 1
                        has_next_1 = local_g + 2 < local_groups
                        if has_next_1:
                            _cube_qk_rope_window(
                                q_l1_off,
                                qr_l1_off,
                                k0_l1_base,
                                k1_l1_base,
                                tmp_l1_base,
                                K,
                                KR,
                                Table,
                                C,
                                R,
                                tab_base,
                                c_base0,
                                group + 2,
                                pages,
                                M,
                                PLANAR,
                                True,
                                False,
                            )
                            stage_sync(0, 0, False)

                        stage_sync(1, 1, True)
                        flag_off_1 = (
                            core.to(tl.int64) * FLAG_STRIDE + c_flag_step
                        ) * 16
                        c_flag_step += 1
                        need_lo_1 = 1
                        use_fast_1d_1 = (n > 1024) & ((n - group1 * G_TOKENS) > 64)
                        if use_fast_1d_1:
                            f0_1 = tl.load(Flags + flag_off_1)
                            f1_1 = tl.load(Flags + flag_off_1 + 8)
                            need_lo_1 = tl.where((f0_1 | f1_1) != 0, 1, 0)

                        refill_k_1 = local_g + 3 < local_groups
                        _cube_pv_single(
                            P + p_hi_base_1,
                            PV_h + pv_hi_base_1,
                            k1_l1_base,
                            tmp_l1_base,
                            K,
                            Table,
                            tab_base,
                            group + 3,
                            pages,
                            refill_k_1 & (need_lo_1 == 0),
                            M,
                            PLANAR,
                        )
                        if need_lo_1 != 0:
                            _cube_pv_single(
                                P + p_lo_base_1,
                                PV_h + pv_lo_base_1,
                                k1_l1_base,
                                tmp_l1_base,
                                K,
                                Table,
                                tab_base,
                                group + 3,
                                pages,
                                refill_k_1,
                                M,
                                PLANAR,
                            )
                        stage_sync(1, 2, False)
                if SPLIT_BALANCED:
                    al.sync_block_wait(
                        "vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
                    )
            if not SPLIT_BALANCED:
                al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

    with al.scope(core_mode="vector"):
        sub_id = al.sub_vec_id()
        if sub_id == 0:
            if SPLIT_BALANCED:
                _vec_build_balanced_plan(
                    Lens,
                    Plan_gs,
                    Plan_ge,
                    Plan_ps,
                    Plan_meta,
                    core,
                    BATCH,
                    TASKS,
                    CORES,
                    G_TOKENS,
                    GROUPS_PER_REQ,
                )
            elif STRIDE:
                requests = tl.arange(0, 128)
                lengths = tl.load(Lens + requests, mask=requests < BATCH, other=0)
                wave = tl.arange(0, STRIDE)
                start = wave * CORES
                tasks = start + core
                if tl.min(tl.where(requests < BATCH, lengths, 2147483647), 0) != tl.max(
                    lengths, 0
                ):
                    cost = lengths // G_TOKENS + (lengths % G_TOKENS != 0).to(tl.int32)
                    keys = tl.where(
                        requests < BATCH,
                        tl.minimum(cost, 131071) * 128 + 127 - requests,
                        -1,
                    )
                    ranked = 127 - (
                        al.sort(keys.to(tl.float32), descending=True).to(tl.int32) & 127
                    )
                    width = tl.minimum(CORES, TASKS - start)
                    slot_s = tl.where((wave & 1) == 0, tasks, start + width - 1 - core)
                    safe_slot = tl.minimum(tl.maximum(slot_s, 0), TASKS - 1)
                    req_rank = safe_slot // GROUPS_PER_REQ
                    b_r = tl.gather(ranked.to(tl.float32), req_rank, 0).to(tl.int32)
                    tasks = b_r * GROUPS_PER_REQ + (safe_slot % GROUPS_PER_REQ)
                tl.store(Plan + core * STRIDE + wave, tasks)
        al.sync_block_set("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        al.sync_block_wait("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

        sub = sub_id * SUB_M
        offs_8 = tl.arange(0, 8)
        offs_r = tl.arange(0, ROW_TILE)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        offs_512 = tl.arange(0, 512)
        offs_sub = tl.arange(0, SUB_M)

        ks_buf = tle.dsa.alloc([3, 128], tl.float32, tle.dsa.ascend.UB)
        if USE_KSS2D:
            ks_s2d_buf = tle.dsa.alloc(
                [3 * ROW_TILE, 128], tl.float16, tle.dsa.ascend.UB
            )
        acc_buf = tle.dsa.alloc([SUB_M, 512], tl.float16, tle.dsa.ascend.UB)
        # Keep row-stat buffers with keep_dims=True so broadcast operands stay
        # contiguous strided<[1, 1]> for vsub/vmul_2d. m_buf/l_buf are updated
        # in place per tile; alpha_buf/step_buf are ping-ponged for prior-slot PV.
        qs_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        m_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        l_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        alpha_buf = tle.dsa.alloc([2 * SUB_M, 1], AS_DTYPE, tle.dsa.ascend.UB)
        # Keep step_buf in FP32 so large k_scale (>507.7) never overflows FP16.
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        if PV_DB4:
            m_save_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
            l_save_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)

        CR_STRIDE: tl.constexpr = 128 if PLANAR else G_TOKENS
        CH1_OFF: tl.constexpr = (M * 128) if PLANAR else 128
        CH2_OFF: tl.constexpr = (2 * M * 128) if PLANAR else 256

        if SPLIT_BALANCED:
            v_iter_start = tl.load(Plan_meta + core * 32 + 0)
            v_iter_end = tl.load(Plan_meta + core * 32 + 1)
            v_iter_step = 1
        else:
            v_iter_start = core
            v_iter_end = TASKS
            v_iter_step = CORES

        v_flag_step = tl.full((), 0, dtype=tl.int64)
        for index in tl.range(v_iter_start, v_iter_end, v_iter_step, disable_licm=True):
            if SPLIT_BALANCED:
                b = index // GROUPS_PER_REQ
                head = (index % GROUPS_PER_REQ) * band
                gs = tl.load(Plan_gs + core * PLAN_CAP + index)
                ge = tl.load(Plan_ge + core * PLAN_CAP + index)
                pslot = tl.load(Plan_ps + core * PLAN_CAP + index)
                local_groups = ge - gs
            else:
                task = index
                if STRIDE:
                    task = tl.load(Plan + core * STRIDE + index // CORES)
                b = task // (H // band)
                head = task % (H // band) * band
                gs = 0
                pslot = -1
                local_groups = tl.cdiv(tl.load(Lens + b), G_TOKENS)
            if S == 2:
                q_sub = sub_id
                h_sub = head
                row_base = (b.to(tl.int64) * 2 + q_sub) * H + h_sub
            else:
                q_sub = 0
                h_sub = head + sub
                row_base = b.to(tl.int64) * H + h_sub

            n = tl.load(Lens + b)
            pages = tl.cdiv(n, 64)
            tab_base = b.to(tl.int64) * WIDTH

            if local_groups == 0:
                if not SPLIT_BALANCED:
                    if S == 2:
                        tl.store(
                            Lse_tmp + row_base + offs_sub,
                            tl.full((SUB_M,), float("inf"), tl.float32),
                        )
                    else:
                        empty_lse_off = b.to(tl.int64) * H + h_sub + offs_sub
                        tl.store(
                            Lse + empty_lse_off,
                            tl.full((SUB_M,), float("inf"), tl.float32),
                        )
                    for t in tl.static_range(NUM_TILES):
                        r_idx = row_base + t * ROW_TILE + offs_r
                        tl.store(
                            Out + r_idx[:, None] * 512 + offs_512[None, :],
                            tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16),
                        )
                    al.sync_block_set(
                        "vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
                    )
            else:
                causal_drop = 1 if (S == 2 and CAUSAL) else 0
                causal_sub = tl.where(sub_id == 0, causal_drop, 0)
                qs_all = tl.load(QS + row_base + offs_sub) * SCALE
                tle.dsa.to_buffer(
                    qs_all.reshape(SUB_M, 1),
                    bind_buffer=qs_buf,
                )
                tle.dsa.to_buffer(
                    tl.full((SUB_M, 1), -float("inf"), tl.float32),
                    bind_buffer=m_buf,
                )
                tle.dsa.to_buffer(
                    tl.zeros((SUB_M, 1), tl.float32),
                    bind_buffer=l_buf,
                )
                prev_lo_mask = tl.full((), 0, dtype=tl.int32)
                prev_fp32_step = tl.full((), 0, dtype=tl.int32)

                for local_g in tl.range(0, local_groups, disable_licm=True):
                    group = gs + local_g
                    slot = local_g % 2
                    prev_slot = 1 - slot
                    slot_idx = (core * 2 + slot).to(tl.int64)
                    flag_off = (core.to(tl.int64) * FLAG_STRIDE + v_flag_step) * 16
                    v_flag_step += 1
                    visible = n - group * G_TOKENS
                    valid = tl.maximum(visible - causal_sub, 0)

                    # Load 6 KS pages into [3, 128] and compute outlier/scale stats
                    # before stage_sync(slot, 0) to overlap with Cube QK+RoPE.
                    ks_max_v = tl.zeros((1, 64), dtype=tl.float32)
                    ks_sum_v = tl.zeros((1, 64), dtype=tl.float32)
                    if visible >= G_TOKENS:
                        for p in tl.static_range(6):
                            pg = tl.load(Table + tab_base + group * 6 + p).to(tl.int64)
                            ks_p = tl.load(KS + pg * 64 + offs_64)[None, :]
                            tle.dsa.to_buffer(
                                ks_p,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [p // 2, (p % 2) * 64], [1, 64], [1, 1]
                                ),
                            )
                            ks_max_v = tl.maximum(
                                ks_max_v, ks_p, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_sum_v += ks_p
                    else:
                        for p in tl.static_range(6):
                            p_idx = tl.minimum(group * 6 + p, pages - 1)
                            pg = tl.load(Table + tab_base + p_idx).to(tl.int64)
                            tok_mask = (p * 64 + offs_64) < visible
                            ks_p = tl.load(
                                KS + pg * 64 + offs_64, mask=tok_mask, other=0.0
                            )[None, :]
                            tle.dsa.to_buffer(
                                ks_p,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [p // 2, (p % 2) * 64], [1, 64], [1, 1]
                                ),
                            )
                            ks_max_v = tl.maximum(
                                ks_max_v, ks_p, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_sum_v += ks_p

                    ks0 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [0, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    ks1 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [1, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    ks2 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [2, 0], [1, 128], [1, 1]),
                        writable=False,
                    )

                    use_fast_1d = (n > 1024) & (visible > 64)
                    ks_max_s = tl.max(ks_max_v)
                    ks_sum_s = tl.sum(ks_sum_v)
                    eff_vis = tl.minimum(visible, G_TOKENS).to(tl.float32)
                    ks_outlier = (ks_max_s * eff_vis) > (4.0 * ks_sum_s)
                    l_prev_min = tl.min(tle.dsa.to_tensor(l_buf, writable=False))
                    use_grp_fast = (
                        use_fast_1d
                        & (not ks_outlier)
                        & (l_prev_min >= DENSE_FAST_L_SUM_THRESHOLD)
                    )
                    ks_inv_max = 127.0 / tl.maximum(
                        ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                    )
                    ks_s0 = (ks0 * ks_inv_max).to(tl.float16)
                    ks_s1 = (ks1 * ks_inv_max).to(tl.float16)
                    ks_s2 = (ks2 * ks_inv_max).to(tl.float16)
                    if USE_KSS2D:
                        if use_grp_fast:
                            tle.dsa.to_buffer(
                                tl.broadcast_to(ks_s0, (ROW_TILE, 128)),
                                bind_buffer=tle.dsa.subview(
                                    ks_s2d_buf, [0, 0], [ROW_TILE, 128], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                tl.broadcast_to(ks_s1, (ROW_TILE, 128)),
                                bind_buffer=tle.dsa.subview(
                                    ks_s2d_buf, [ROW_TILE, 0], [ROW_TILE, 128], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                tl.broadcast_to(ks_s2, (ROW_TILE, 128)),
                                bind_buffer=tle.dsa.subview(
                                    ks_s2d_buf,
                                    [2 * ROW_TILE, 0],
                                    [ROW_TILE, 128],
                                    [1, 1],
                                ),
                            )

                    stage_sync(slot, 0, True)

                    c_sub_base = (
                        (slot_idx * (M * G_TOKENS) + sub * 128)
                        if PLANAR
                        else ((slot_idx * M + sub) * G_TOKENS)
                    )
                    p_hi_base = (
                        (slot_idx * (2 * M * G_TOKENS) + sub * 128)
                        if PLANAR
                        else (slot_idx * (2 * M * G_TOKENS) + sub * G_TOKENS)
                    )
                    p_lo_base = p_hi_base + M * G_TOKENS
                    sub_lo_mask = tl.full((), 0, dtype=tl.int32)
                    # step_t <= ks_max_s * (16384/127); ks_max_s <= 507 guarantees FP16 safety.
                    sub_fp32_step = tl.where(ks_max_s > 507.0, 1, 0).to(tl.int32)
                    run_general = tl.full((), True, dtype=tl.int1)
                    if PV_DB4:
                        if (
                            (local_g > 0)
                            & use_grp_fast
                            & (valid >= G_TOKENS)
                            & (ks_max_s <= 507.0)
                        ):
                            run_general = _vec_pv_db4_fast_full(
                                C,
                                R,
                                P,
                                c_sub_base,
                                p_hi_base,
                                slot,
                                qs_buf,
                                m_buf,
                                l_buf,
                                m_save_buf,
                                l_save_buf,
                                alpha_buf,
                                step_buf,
                                ks0,
                                ks1,
                                ks2,
                                ks_s0,
                                ks_s1,
                                ks_s2,
                                ks_max_s,
                                offs_r,
                                offs_128,
                                SUB_M,
                                ROW_TILE,
                                NUM_TILES,
                                CR_STRIDE,
                                CH1_OFF,
                                CH2_OFF,
                                AS_DTYPE,
                            )

                    if run_general:
                        for t in range(NUM_TILES):
                            t_off = t * ROW_TILE
                            qs_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            m_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            l_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )

                            row_c_off = (
                                c_sub_base + (t_off + offs_r)[:, None] * CR_STRIDE
                            )
                            c0 = tl.load(C + row_c_off + offs_128[None, :])
                            r0 = tl.load(R + row_c_off + offs_128[None, :])
                            c1 = tl.load(C + row_c_off + (CH1_OFF + offs_128)[None, :])
                            r1 = tl.load(R + row_c_off + (CH1_OFF + offs_128)[None, :])
                            qk0 = qs_t * ks0
                            s0 = (c0.to(tl.float32) + r0) * qk0
                            if not PLANAR:
                                if valid < 128:
                                    s0 = tl.where(
                                        offs_128[None, :] < valid, s0, -float("inf")
                                    )
                            c2 = tl.load(C + row_c_off + (CH2_OFF + offs_128)[None, :])
                            r2 = tl.load(R + row_c_off + (CH2_OFF + offs_128)[None, :])
                            qk1 = qs_t * ks1
                            s1 = (c1.to(tl.float32) + r1) * qk1
                            if not PLANAR:
                                if valid < 256:
                                    s1 = tl.where(
                                        (128 + offs_128)[None, :] < valid,
                                        s1,
                                        -float("inf"),
                                    )
                            qk2 = qs_t * ks2
                            s2 = (c2.to(tl.float32) + r2) * qk2
                            if PLANAR:
                                if valid < G_TOKENS:
                                    # Keep window_pipeline inline; splitting or unwrapping
                                    # regresses BiShengIR UB liveness by +4% to +141%.
                                    if valid < 128:  # ops-lint: ignore[DEEP_NESTING]
                                        s0 = tl.where(
                                            offs_128[None, :] < valid, s0, -float("inf")
                                        )
                                    if valid < 256:
                                        s1 = tl.where(
                                            (128 + offs_128)[None, :] < valid,
                                            s1,
                                            -float("inf"),
                                        )
                                    s2 = tl.where(
                                        (256 + offs_128)[None, :] < valid,
                                        s2,
                                        -float("inf"),
                                    )
                            else:
                                if valid < G_TOKENS:
                                    s2 = tl.where(
                                        (256 + offs_128)[None, :] < valid,
                                        s2,
                                        -float("inf"),
                                    )

                            t_max = tl.maximum(
                                tl.maximum(s0, s1, propagate_nan=tl.PropagateNan.ALL),
                                s2,
                                propagate_nan=tl.PropagateNan.ALL,
                            )
                            m_local = tl.max(t_max, axis=1, keep_dims=True)
                            safe_local = tl.maximum(
                                m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                            )
                            if local_g == 0:
                                m_now = m_local
                                alpha_t = tl.zeros((ROW_TILE, 1), dtype=tl.float32)
                                beta_t = tl.full((ROW_TILE, 1), 1.0, dtype=tl.float32)
                                l_prev_scaled = tl.zeros(
                                    (ROW_TILE, 1), dtype=tl.float32
                                )
                            else:
                                m_now = tl.maximum(
                                    m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                                )
                                safe_now = tl.maximum(
                                    m_now, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                                )
                                alpha_t = tl.exp(m_prev_t - safe_now)
                                beta_t = tl.exp(m_local - safe_now)
                                l_prev_scaled = l_prev_t * alpha_t
                            use_fast_no_lo = (
                                (local_g > 0)
                                & use_grp_fast
                                & (valid >= G_TOKENS)
                                & (tl.min(l_prev_scaled) >= DENSE_FAST_L_SUM_THRESHOLD)
                            )

                            row_p_off = (t_off + offs_r)[:, None] * CR_STRIDE
                            if use_fast_no_lo:
                                weight0 = tl.exp(s0 - safe_local)
                                prob_sum = weight0
                                if USE_KSS2D:
                                    ks_m0 = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            ks_s2d_buf,
                                            [0, 0],
                                            [ROW_TILE, 128],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    )
                                else:
                                    ks_m0 = ks_s0
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint_f16(
                                        weight0.to(tl.float16) * ks_m0
                                    ),
                                )

                                weight1 = tl.exp(s1 - safe_local)
                                prob_sum = prob_sum + weight1
                                if USE_KSS2D:
                                    ks_m1 = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            ks_s2d_buf,
                                            [ROW_TILE, 0],
                                            [ROW_TILE, 128],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    )
                                else:
                                    ks_m1 = ks_s1
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH1_OFF + offs_128)[None, :],
                                    _quantize_s8_rint_f16(
                                        weight1.to(tl.float16) * ks_m1
                                    ),
                                )

                                weight2 = tl.exp(s2 - safe_local)
                                prob_sum = prob_sum + weight2
                                if USE_KSS2D:
                                    ks_m2 = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            ks_s2d_buf,
                                            [2 * ROW_TILE, 0],
                                            [ROW_TILE, 128],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    )
                                else:
                                    ks_m2 = ks_s2
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH2_OFF + offs_128)[None, :],
                                    _quantize_s8_rint_f16(
                                        weight2.to(tl.float16) * ks_m2
                                    ),
                                )

                                local_sum = tl.sum(prob_sum, axis=1, keep_dims=True)
                                l_now = l_prev_scaled + local_sum * beta_t
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )
                            else:
                                w0 = tl.exp(s0 - safe_local)
                                t_sum = w0
                                rk0 = w0 * ks0

                                w1 = tl.exp(s1 - safe_local)
                                t_sum = t_sum + w1
                                rk1 = w1 * ks1

                                w2 = tl.exp(s2 - safe_local)
                                t_sum = t_sum + w2
                                rk2 = w2 * ks2

                                local_sum = tl.sum(t_sum, axis=1, keep_dims=True)
                                if local_g == 0:
                                    l_now = local_sum
                                else:
                                    l_now = l_prev_scaled + local_sum * beta_t

                                tile_need_lo = (
                                    (not use_fast_1d)
                                    | ks_outlier
                                    | (
                                        (valid > 4)
                                        & (tl.min(l_now) < DENSE_FAST_L_SUM_THRESHOLD)
                                    )
                                )
                                tile_lo_i32 = tl.where(tile_need_lo, 1, 0).to(tl.int32)
                                sub_lo_mask = sub_lo_mask | (tile_lo_i32 << t)

                                high_t = tl.max(
                                    tl.maximum(
                                        tl.maximum(
                                            rk0, rk1, propagate_nan=tl.PropagateNan.ALL
                                        ),
                                        rk2,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    ),
                                    axis=1,
                                    keep_dims=True,
                                )
                                inv_step = 127.0 / tl.maximum(
                                    high_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (high_t * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )

                                q_f0 = rk0 * inv_step
                                q_hi0 = _quantize_s8_rint(q_f0)
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :], q_hi0
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P + p_lo_base + row_p_off + offs_128[None, :],
                                        _quantize_s8_rint(
                                            (q_f0 - q_hi0.to(tl.float32)) * LOW_RADIX
                                        ),
                                    )

                                q_f1 = rk1 * inv_step
                                q_hi1 = _quantize_s8_rint(q_f1)
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH1_OFF + offs_128)[None, :],
                                    q_hi1,
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P
                                        + p_lo_base
                                        + row_p_off
                                        + (CH1_OFF + offs_128)[None, :],
                                        _quantize_s8_rint(
                                            (q_f1 - q_hi1.to(tl.float32)) * LOW_RADIX
                                        ),
                                    )

                                q_f2 = rk2 * inv_step
                                q_hi2 = _quantize_s8_rint(q_f2)
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH2_OFF + offs_128)[None, :],
                                    q_hi2,
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P
                                        + p_lo_base
                                        + row_p_off
                                        + (CH2_OFF + offs_128)[None, :],
                                        _quantize_s8_rint(
                                            (q_f2 - q_hi2.to(tl.float32)) * LOW_RADIX
                                        ),
                                    )

                            tle.dsa.to_buffer(
                                m_now,
                                bind_buffer=tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                l_now,
                                bind_buffer=tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                acc_scale_t.to(AS_DTYPE),
                                bind_buffer=tle.dsa.subview(
                                    alpha_buf,
                                    [slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t,
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )

                    if use_fast_1d:
                        sub_need_lo = tl.where(sub_lo_mask != 0, 1, 0).to(tl.int32)
                        tl.store(
                            Flags + flag_off + sub_id * 8 + offs_8,
                            tl.zeros((8,), dtype=tl.int32) + sub_need_lo,
                        )

                    stage_sync(slot, 1, False)

                    # Accumulate prior window (local_g - 1, on prev_slot) while Cube computes PV(local_g).
                    if local_g > 0:
                        stage_sync(prev_slot, 2, True)
                        prior_idx = (core * 2 + prev_slot).to(tl.int64)
                        pv_hi_base = prior_idx * (2 * M * 512) + sub * 512
                        pv_lo_base = pv_hi_base + M * 512
                        done_pv_db4 = tl.full((), False, dtype=tl.int1)
                        if PV_DB4:
                            if (
                                (local_g > 1)
                                & (prev_lo_mask == 0)
                                & (prev_fp32_step == 0)
                            ):
                                pv0 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + offs_r[:, None] * 512
                                    + offs_512[None, :]
                                )
                                pv1 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + (ROW_TILE + offs_r)[:, None] * 512
                                    + offs_512[None, :]
                                )
                                st0 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al0 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                sv0 = tle.dsa.subview(
                                    acc_buf, [0, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv0, writable=False) * al0
                                    + pv0 * st0,
                                    bind_buffer=sv0,
                                )

                                pv2 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + (2 * ROW_TILE + offs_r)[:, None] * 512
                                    + offs_512[None, :]
                                )
                                st1 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al1 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                sv1 = tle.dsa.subview(
                                    acc_buf, [ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv1, writable=False) * al1
                                    + pv1 * st1,
                                    bind_buffer=sv1,
                                )

                                pv3 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + (3 * ROW_TILE + offs_r)[:, None] * 512
                                    + offs_512[None, :]
                                )
                                st2 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + 2 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al2 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + 2 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                sv2 = tle.dsa.subview(
                                    acc_buf, [2 * ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv2, writable=False) * al2
                                    + pv2 * st2,
                                    bind_buffer=sv2,
                                )

                                st3 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + 3 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al3 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + 3 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                sv3 = tle.dsa.subview(
                                    acc_buf, [3 * ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv3, writable=False) * al3
                                    + pv3 * st3,
                                    bind_buffer=sv3,
                                )
                                done_pv_db4 = tl.full((), True, dtype=tl.int1)
                        if not done_pv_db4:
                            for t in range(NUM_TILES):
                                t_off = t * ROW_TILE
                                prior_lo = (prev_lo_mask >> t) & 1
                                step_f32 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                acc_scale_h = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                acc_sv = tle.dsa.subview(
                                    acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                                )
                                pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[
                                    None, :
                                ]
                                if prior_lo != 0:
                                    upd_h = tl.load(
                                        PV_h + pv_hi_base + pv_off
                                    ) + tl.load(PV_h + pv_lo_base + pv_off) * tl.full(
                                        (), 1.0 / LOW_RADIX, dtype=tl.float16
                                    )
                                else:
                                    upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                                _accum_pv_tile(
                                    acc_sv,
                                    upd_h,
                                    acc_scale_h,
                                    step_f32,
                                    prev_fp32_step,
                                    local_g == 1,
                                )

                    prev_lo_mask = sub_lo_mask
                    prev_fp32_step = sub_fp32_step

                # All QK readers have finished. Cube can start the following
                # request while we drain PV. The next PV write is still gated
                # by the next request's P-ready signal.
                al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                # Final window accumulation & writeback.
                last = (local_groups - 1) % 2
                last_idx = (core * 2 + last).to(tl.int64)
                stage_sync(last, 2, True)
                pv_hi_base = last_idx * (2 * M * 512) + sub * 512
                pv_lo_base = pv_hi_base + M * 512
                first_empty = (n == 1) & (S == 2) & CAUSAL & (sub_id == 0)

                for t in range(NUM_TILES):
                    t_off = t * ROW_TILE
                    last_lo = (prev_lo_mask >> t) & 1
                    m_t = tle.dsa.to_tensor(
                        tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                        writable=False,
                    )
                    l_t = tle.dsa.to_tensor(
                        tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                        writable=False,
                    )
                    acc_scale_h = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            alpha_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    ).to(tl.float16)
                    step_f32 = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            step_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    )
                    acc_sv = tle.dsa.subview(
                        acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                    )
                    pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
                    if last_lo != 0:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                            PV_h + pv_lo_base + pv_off
                        ) * tl.full((), 1.0 / LOW_RADIX, dtype=tl.float16)
                    else:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                    _accum_pv_tile(
                        acc_sv,
                        upd_h,
                        acc_scale_h,
                        step_f32,
                        prev_fp32_step,
                        local_groups == 1,
                    )
                    acc_fin_h = tle.dsa.to_tensor(acc_sv, writable=False)

                    if SPLIT_BALANCED:
                        wrote_part = pslot >= 0
                        if wrote_part:
                            is_empty_p = (l_t <= 0.0) | first_empty
                            p_base = pslot.to(tl.int64) * M + sub + t_off
                            tl.store(
                                PartM + p_base + offs_r,
                                tl.where(is_empty_p, -float("inf"), m_t).reshape(
                                    ROW_TILE
                                ),
                            )
                            tl.store(
                                PartL + p_base + offs_r,
                                tl.where(is_empty_p, 0.0, l_t).reshape(ROW_TILE),
                            )
                            tl.store(
                                PartOut
                                + (p_base + offs_r)[:, None] * 512
                                + offs_512[None, :],
                                tl.where(
                                    is_empty_p,
                                    tl.full((), 0.0, dtype=tl.float16),
                                    acc_fin_h,
                                ),
                            )
                    else:
                        wrote_part = False
                    if not wrote_part:
                        if first_empty:
                            lse_t = tl.full(
                                (ROW_TILE, 1), float("inf"), dtype=tl.float32
                            )
                        else:
                            lse_t = m_t + tl.log(
                                tl.maximum(
                                    l_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                            )
                        if S == 2:
                            tl.store(
                                Lse_tmp + row_base + t_off + offs_r,
                                lse_t.reshape(ROW_TILE),
                            )
                        else:
                            lse_off = b.to(tl.int64) * H + h_sub + t_off + offs_r
                            tl.store(Lse + lse_off, lse_t.reshape(ROW_TILE))
                        if first_empty:
                            out_val = tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16)
                        else:
                            out_val = acc_fin_h.to(tl.float32).to(tl.bfloat16)
                        r_idx = row_base + t_off + offs_r
                        tl.store(
                            Out + r_idx[:, None] * 512 + offs_512[None, :], out_val
                        )

        if SPLIT_BALANCED:
            for b_emp in tl.range(core, BATCH, CORES, disable_licm=True):
                if tl.load(Lens + b_emp) <= 0:
                    for g_r in tl.static_range(GROUPS_PER_REQ):
                        if S == 2:
                            emp_base = (
                                b_emp.to(tl.int64) * 2 + sub_id
                            ) * H + g_r * band
                            tl.store(
                                Lse_tmp + emp_base + offs_sub,
                                tl.full((SUB_M,), float("inf"), tl.float32),
                            )
                        else:
                            emp_base = b_emp.to(tl.int64) * H + g_r * band + sub
                            tl.store(
                                Lse + emp_base + offs_sub,
                                tl.full((SUB_M,), float("inf"), tl.float32),
                            )
                        for t in tl.static_range(NUM_TILES):
                            r_idx = emp_base + t * ROW_TILE + offs_r
                            tl.store(
                                Out + r_idx[:, None] * 512 + offs_512[None, :],
                                tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16),
                            )
            _vec_merge_balanced_splits(
                Lens,
                PartOut,
                PartM,
                PartL,
                Lse_tmp,
                Out,
                Lse,
                core,
                sub_id,
                offs_512,
                BATCH,
                TASKS,
                CORES,
                H,
                S,
                M,
                G_TOKENS,
                GROUPS_PER_REQ,
            )
        elif S == 2:
            al.sync_block_all("all_vector", 0)
            vid = core * 2 + sub_id
            offs_2h = tl.arange(0, 2 * H)
            for b_e in tl.range(vid, BATCH, CORES * 2, disable_licm=True):
                blk = tl.load(Lse_tmp + b_e.to(tl.int64) * (2 * H) + offs_2h).reshape(
                    2, H
                )
                tl.store(
                    Lse + b_e.to(tl.int64) * (2 * H) + offs_2h,
                    tl.trans(blk).reshape(2 * H),
                )


@triton.jit
def empty_decode(Out, Lse):
    row = tl.program_id(0).to(tl.int64)
    channels = tl.arange(0, 512)
    tl.store(Out + row * 512 + channels, 0.0)
    tl.store(Lse + row, float("inf"))


@triton.jit
def scaled_page_scores(q, qr, k, kr, qs, ks, valid, SCALE: tl.constexpr):
    content = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
    rope = tl.dot(qr, tl.trans(kr), out_dtype=tl.float32)
    scores = (content.to(tl.float32) + rope) * qs[:, None] * ks[None, :] * SCALE
    return tl.where(valid[None, :], scores, -float("inf"))


@triton.jit(do_not_specialize=["WIDTH"])
def paged_decode(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Table,
    Length,
    Out,
    Lse,
    H: tl.constexpr,
    S: tl.constexpr,
    WIDTH,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    SPLITS: tl.constexpr,
):
    task = tl.program_id(0)
    if SPLITS > 1:
        split = task % SPLITS
        task = task // SPLITS
    batch = task // ((H // 16) * S)
    query = task // (H // 16) % S
    heads = task % (H // 16) * 16 + tl.arange(0, 16)
    rows = task * 16 + tl.arange(0, 16)
    channels = tl.arange(0, 512)
    lanes = tl.arange(0, 64)
    q = tl.load(Q + rows[:, None] * 512 + channels[None, :])
    qr = tl.load(QR + rows[:, None] * 64 + lanes[None, :])
    qs = tl.load(QS + rows)
    length = tl.load(Length + batch)
    if CAUSAL:
        length = tl.maximum(length - S + query + 1, 0)
    anchor = tl.full((16,), -float("inf"), tl.float32)
    norm = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, 512), 0.0, tl.float32)
    # Each remaining coefficient contributes <= 128*tolerance to each channel.
    tolerance = (0.0001 / 128.0) / tl.maximum(length, 1)
    pages = tl.cdiv(length, 64)
    first, end = 0, pages
    if SPLITS > 1:
        first, end = pages * split // SPLITS, pages * (split + 1) // SPLITS
    for page in range(first, end):
        physical = tl.load(Table + batch * WIDTH + page).to(tl.int64)
        token = physical * 64 + lanes
        valid = page * 64 + lanes < length
        k = tl.load(K + token[:, None] * 512 + channels[None, :])
        kr = tl.load(KR + token[:, None] * 64 + lanes[None, :])
        ks = tl.load(KS + token, mask=valid, other=0.0)
        score = scaled_page_scores(q, qr, k, kr, qs, ks, valid, SCALE)
        next_anchor = tl.maximum(anchor, tl.max(score, 1))
        correction = tl.exp(anchor - next_anchor)
        weights = tl.exp(score - next_anchor[:, None])
        norm = norm * correction + tl.sum(weights, 1)
        acc = acc * correction[:, None]
        residual = weights * ks[None, :]
        peak = tl.max(tl.abs(residual), 1)
        if SPLITS:
            # The split-KV INT8 path represents P * token_scale with a high
            # digit and a residual digit, then accumulates both INT32 PV dots.
            step = peak / 127.0
            scaled = residual / tl.where(step > 0, step, 1.0)[:, None]
            high = tl.maximum(-127.0, tl.minimum(127.0, tl.floor(scaled + 0.5))).to(
                tl.int8
            )
            low = tl.floor((scaled - high.to(tl.float32)) * 127.0 + 0.5).to(tl.int8)
            pv_hi = tl.dot(high, k, out_dtype=tl.int32).to(tl.float32)
            pv_lo = tl.dot(low, k, out_dtype=tl.int32).to(tl.float32)
            acc += (pv_hi + pv_lo * (1.0 / 127.0)) * step[:, None]
        else:
            while tl.max(peak, 0) > tolerance:
                exponent = (peak.to(tl.int32, bitcast=True) >> 23) - 6
                unit = (tl.maximum(exponent, 1) << 23).to(tl.float32, bitcast=True)
                scaled = residual / tl.where(peak > tolerance, unit, 1.0)[:, None]
                digit = tl.where(
                    peak[:, None] > tolerance,
                    tl.maximum(-127.0, tl.minimum(127.0, tl.floor(scaled + 0.5))),
                    0.0,
                ).to(tl.int8)
                product = tl.dot(digit, k, out_dtype=tl.int32)
                acc += product.to(tl.float32) * unit[:, None]
                residual -= digit.to(tl.float32) * unit[:, None]
                peak = tl.max(tl.abs(residual), 1)
        anchor = next_anchor
    if SPLITS > 1:
        slot = rows.to(tl.int64) * SPLITS + split
        tl.store(Out + slot[:, None] * 512 + channels[None, :], acc)
        tl.store(Lse + slot * 2, anchor)
        tl.store(Lse + slot * 2 + 1, norm)
    else:
        denominator = tl.where(norm > 0.0, norm, 1.0)
        tl.store(
            Out + rows[:, None] * 512 + channels[None, :], acc / denominator[:, None]
        )
        tl.store(
            Lse + (batch * H + heads) * S + query,
            tl.where(norm > 0.0, anchor + tl.log(denominator), float("inf")),
        )


@triton.jit
def portable_merge(
    Partial,
    Stats,
    Out,
    Lse,
    H: tl.constexpr,
    S: tl.constexpr,
    W: tl.constexpr,
    PAD: tl.constexpr,
    PAGE_H: tl.constexpr,
):
    row = tl.program_id(0)
    pages = tl.arange(0, PAD)
    channels = tl.arange(0, 512)
    idx = (row // H * PAGE_H + row % H).to(tl.int64) * W + pages
    maxima = tl.load(Stats + idx * 2, mask=pages < W, other=-float("inf"))
    norms = tl.load(Stats + idx * 2 + 1, mask=pages < W, other=0.0)
    maximum = tl.max(maxima, 0)
    factors = tl.exp(maxima - tl.where(maximum == -float("inf"), 0.0, maximum))
    denom = tl.sum(norms * factors, 0)
    out = tl.load(
        Partial + idx[:, None] * 512 + channels[None, :],
        mask=pages[:, None] < W,
        other=0.0,
    )
    value = tl.sum(out * factors[:, None], 0) / tl.where(denom > 0.0, denom, 1.0)
    tl.store(Out + row * 512 + channels, value)
    b = row // (H * S)
    query = row // H % S
    head = row % H
    tl.store(
        Lse + (b * H + head) * S + query,
        tl.where(denom > 0.0, maximum + tl.log(denom), float("inf")),
    )


def launch(fn, cores, tensors, scalars):
    options = {} if fn is paged_decode else LAUNCH_OPTIONS
    launch_cached(fn, cores, tensors, scalars, options)


def allocate_scratch(device, words, pv_words):
    # Reuse a thread-safe per-(device, stream) backing buffer across decode calls
    # while keeping interior typed views disjoint.
    p_words = words // 2
    total = 2 * words + p_words + pv_words
    dev_idx = device.index if device.index is not None else 0
    stream = current_npu_stream(dev_idx)
    buf = get_scratch_backing("dense_mla", device, dev_idx, stream, total)
    backing = buf[:total]
    c, r, p, pv = backing.split((words, words, p_words, pv_words))
    return c, r.view(torch.float32), p.view(torch.int8), pv


logger = logging.getLogger(__name__)


def flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = D_CKV,
    tile_scheduler_metadata=None,
    num_splits: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode paged INT8 MLA. An explicit split count selects the Triton split-KV path."""
    logger.debug("GEMS_ASCEND FLASH_MLA_WITH_KVCACHE_W8A8")
    if tile_scheduler_metadata is not None:
        raise NotImplementedError(
            "Ascend does not consume external tile scheduler metadata"
        )
    if num_splits is not None:
        if type(num_splits) is not int:
            raise TypeError("num_splits must be a Python integer or None")
        if num_splits not in (1, 2, 4, 8, 16):
            raise ValueError("num_splits must be one of 1, 2, 4, 8, 16")
    if not isinstance(causal, bool):
        raise TypeError("causal must be a bool")
    if softmax_scale is not None and not isinstance(softmax_scale, (int, float)):
        raise TypeError("softmax_scale must be a Python number")
    scale = (D_CKV + D_ROPE) ** -0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    validate_dense_query_layout(q_nope)
    if k_cache_lora.ndim not in (3, 4) or block_table.ndim != 2:
        raise ValueError("Expected paged KV cache and rank-2 block table")
    batch, queries, heads, dim = q_nope.shape
    cache_prefix = k_cache_lora.shape[:-1]
    if (
        dim != D_CKV
        or head_dim_v != D_CKV
        or k_cache_lora.shape[-1] != D_CKV
        or cache_prefix[1:] not in ((PAGE_SIZE,), (PAGE_SIZE, 1))
    ):
        raise ValueError(
            "Expected Sq=1/2, H=16/32/64/128, page=64, Dv=512 and one KV head"
        )
    tensors = (
        (q_nope, q_nope.shape, torch.int8),
        (q_rope, (*q_nope.shape[:-1], D_ROPE), torch.bfloat16),
        (q_scale, (*q_nope.shape[:-1], 1), torch.float32),
        (k_cache_lora, k_cache_lora.shape, torch.int8),
        (k_cache_rope, (*cache_prefix, D_ROPE), torch.bfloat16),
        (k_scale, (*cache_prefix, 1), torch.float32),
        (block_table, (batch, block_table.shape[1]), torch.int32),
        (cache_seqlens, (batch,), torch.int32),
    )
    device = q_nope.device
    if device.type != "npu":
        raise ValueError("Ascend dense MLA requires NPU tensors")
    if not ascend_mla_available():
        raise NotImplementedError("Ascend dense W8A8 MLA requires FlagTree on Ascend")
    for tensor, shape, dtype in tensors:
        if tensor.device != device or tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Expected {shape}, {dtype} on {device}")
        if not tensor.is_contiguous():
            raise ValueError("Ascend dense MLA requires contiguous input tensors")
    if out is None:
        out = torch.empty(q_nope.shape, device=device, dtype=q_rope.dtype)
    if lse is None:
        lse = torch.empty((batch, heads, queries), device=device, dtype=torch.float32)
    for tensor, shape, dtype in (
        (out, q_nope.shape, q_rope.dtype),
        (lse, (batch, heads, queries), torch.float32),
    ):
        if (
            tensor.device != device
            or tensor.shape != shape
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"Expected a contiguous output {shape}, {dtype} on {device}"
            )
    if batch:
        with torch.npu.device(device.index):
            tensors = (
                q_nope,
                q_rope,
                k_cache_lora,
                k_cache_rope,
                q_scale,
                k_scale,
                block_table,
                cache_seqlens,
            )
            width = block_table.shape[1]
            rows = batch * queries * heads
            if width == 0:
                empty_decode[(rows,)](out, lse)
            elif num_splits is not None:
                partial, stats = out, lse
                if num_splits > 1:
                    partial = torch.empty(
                        (rows, num_splits, D_CKV), device=device, dtype=torch.float32
                    )
                    stats = torch.empty(
                        (rows, num_splits, 2), device=device, dtype=torch.float32
                    )
                launch(
                    paged_decode,
                    rows // 16 * num_splits,
                    (*tensors, partial, stats),
                    (heads, queries, width, scale, causal, num_splits),
                )
                if num_splits > 1:
                    portable_merge[(rows,)](
                        partial,
                        stats,
                        out,
                        lse,
                        heads,
                        queries,
                        num_splits,
                        num_splits,
                        heads,
                    )
            elif width <= 6:
                tasks = batch * queries * (heads // 16)
                launch(
                    paged_decode,
                    tasks,
                    (*tensors, out, lse),
                    (heads, queries, width, scale, causal, 0),
                )
            else:
                _launch_long_window_or_fallback(
                    device,
                    q_nope,
                    q_rope,
                    k_cache_lora,
                    k_cache_rope,
                    q_scale,
                    k_scale,
                    block_table,
                    cache_seqlens,
                    out,
                    lse,
                    tensors,
                    batch,
                    queries,
                    heads,
                    rows,
                    width,
                    scale,
                    causal,
                )
    return out, lse


def _launch_long_window_or_fallback(
    device,
    q_nope,
    q_rope,
    k_cache_lora,
    k_cache_rope,
    q_scale,
    k_scale,
    block_table,
    cache_seqlens,
    out,
    lse,
    tensors,
    batch,
    queries,
    heads,
    rows,
    width,
    scale,
    causal,
):
    if not has_dense_mla_ops():
        launch(
            paged_decode,
            rows // 16,
            (*tensors, out, lse),
            (heads, queries, width, scale, causal, 1),
        )
        return

    g_tokens = 384
    pages_per_grp = 6
    window_rows = min(128, heads * queries)
    groups_per_req = (heads * queries) // window_rows
    tasks = batch * groups_per_req
    max_groups = max(1, triton.cdiv(width, pages_per_grp))
    split_balanced = batch <= 128 and width >= 12 and groups_per_req == 1
    if split_balanced:
        max_windows = tasks * max_groups
        cores = min(MAX_AIC_CORES, max_windows)
        plan_stride = 0
        max_steps_per_core = triton.cdiv(max_windows, cores) + 1
    else:
        cores = min(MAX_AIC_CORES, tasks)
        plan_stride = (
            max(8, triton.next_power_of_2(triton.cdiv(tasks, cores)))
            if batch <= 128
            else 0
        )
        max_steps_per_core = triton.cdiv(tasks, cores) * max_groups
    # Keep per-core Flags stride even so Flags size (16 i32/step) stays 128B-aligned.
    flag_stride = max(2, ((max_steps_per_core + 1) // 2) * 2)
    flags_words = cores * flag_stride * 16

    words = cores * 2 * window_rows * g_tokens
    lse_tmp_words = batch * queries * heads if queries == 2 else 0
    if split_balanced:
        plan_cap = 128 * groups_per_req
        pv_words = (
            cores * (5 * window_rows * 512 + 4 * window_rows + 3 * plan_cap + 32)
            + flags_words
            + lse_tmp_words
        )
    else:
        pv_words = (
            cores * (4 * window_rows * 512 + plan_stride) + flags_words + lse_tmp_words
        )

    c, r, p, pv = allocate_scratch(device, words, pv_words)
    kernel_tensors = (
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
        c,
        r,
        p,
        pv,
        pv.view(torch.float16),
        out,
        lse,
    )
    launch(
        window_pipeline,
        cores,
        kernel_tensors,
        (
            tasks,
            width,
            flag_stride,
            cores,
            scale,
            heads,
            queries,
            causal,
            window_rows,
            batch,
            plan_stride,
            split_balanced,
        ),
    )


flash_mla_with_kvcache_w8a8.is_available = ascend_mla_available
