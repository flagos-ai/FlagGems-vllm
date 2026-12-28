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

"""Ascend W8A16/W4A16 fused_marlin_moe implementation using FlagTree TLE."""

import ctypes
import logging
import os
import shutil
import weakref
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from dataclasses import fields
from functools import lru_cache
from operator import attrgetter
from pathlib import Path
from threading import RLock
from typing import Callable, NamedTuple, Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

try:
    import triton.language.extra.cann.extension as al
except (AttributeError, ImportError, RuntimeError):
    al = None

try:
    import triton.experimental.tle as tle
    import triton.experimental.tle.language.raw as tle_raw
    from triton.experimental.tle.raw import dialect
except (AttributeError, ImportError, OSError, RuntimeError):
    tle = None
    tle_raw = None
    dialect = None

try:
    from triton.experimental.tle import is_tle_supported
except (AttributeError, ImportError, RuntimeError):
    is_tle_supported = None

# CommonIR tile.Pipe IDs for Ascend 910B Cube synchronization (EVENT_ID0..5 only).
TILE_PIPE_M = tl.constexpr(0)
TILE_PIPE_MTE1 = tl.constexpr(2)
TILE_PIPE_MTE2 = tl.constexpr(3)
TILE_PIPE_FIX = tl.constexpr(5)

# General Long-K 4-bank L1 prefetch layout (384 KiB <= 512 KiB L1):
#   Bank b in 0..3: L1_A[b] = b * 0x18000 (32 KiB), L1_B[b] = b * 0x18000 + 0x08000 (64 KiB)
L1_BANK_STRIDE = tl.constexpr(0x18000)
L1_A0_OFF = tl.constexpr(0x00000)
L1_B0_OFF = tl.constexpr(0x08000)
L1_A1_OFF = tl.constexpr(0x18000)
L1_B1_OFF = tl.constexpr(0x20000)

# Short-K1024 resident half-panel layout (K == 1024, BN == 256 -> 384 KiB <= 512 KiB L1):
#   L1_B[0..7]: 0x00000 .. 0x3FFFF (8 x 32 KiB = 256 KiB resident 1024x128 B half)
#   L1_A[0..3]: 0x40000 .. 0x5FFFF (4 x 32 KiB = 128 KiB 4-bank A prefetch ring)
K1024_L1_B_BASE = tl.constexpr(0x00000)
K1024_L1_A_BASE = tl.constexpr(0x40000)
K1024_SLAB_BYTES = tl.constexpr(0x08000)

# Short-K resident panel layout (K == 256, BN == 256 -> 256 KiB <= 512 KiB L1):
#   L1_A0 [0x00000, 64 KiB], L1_A1 [0x10000, 64 KiB]
#   L1_B0 [0x20000, 64 KiB], L1_B1 [0x30000, 64 KiB]
SHORT_L1_A0_OFF = tl.constexpr(0x00000)
SHORT_L1_A1_OFF = tl.constexpr(0x10000)
SHORT_L1_B0_OFF = tl.constexpr(0x20000)
SHORT_L1_B1_OFF = tl.constexpr(0x30000)

# L0A (64 KiB), L0B (64 KiB), L0C (128 KiB) half-bank offsets.
L0_BANK0_OFF = tl.constexpr(0x00000)
L0_BANK1_OFF = tl.constexpr(0x08000)
L0C_0_OFF = tl.constexpr(0x00000)
L0C_1_OFF = tl.constexpr(0x10000)

_MARLIN_CUBE_CPP_REL = "marlin_raw_ops.cpp"
_MARLIN_CUBE_CPP_PATH = Path(__file__).with_name(_MARLIN_CUBE_CPP_REL)
# Features registered in stock FlagTree's Ascend TLE capability table.
_REGISTERED_TLE_FEATURES = (
    "scope",
    "dsa.alloc",
)
# Pipe-sync and raw.call APIs exist in stock FlagTree but are outside the
# default is_tle_supported() registry on releases without FlagTree#1805.
_REQUIRED_TLE_ATTRS = (
    "dsa.tile_set_flag",
    "dsa.tile_wait_flag",
    "raw.call",
)

_HAS_MARLIN_CUBE_DIALECT = False
if dialect is not None and runtime.device.vendor_name == "ascend":
    try:
        # PIPE_MTE2 tells BiShengIR InsertLoadStoreForMixCV that GM pointer
        # arguments stay in GM rather than staging into on-chip cbuf.
        @dialect(
            name="cann",
            file=_MARLIN_CUBE_CPP_REL,
            extern_func_name="marlin_nd2nz_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
        )
        def _raw_marlin_nd2nz_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_MARLIN_CUBE_CPP_REL,
            extern_func_name="marlin_load_l12l0a_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE1"},
        )
        def _raw_marlin_load_l12l0a_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_MARLIN_CUBE_CPP_REL,
            extern_func_name="marlin_load_l12l0b_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE1"},
        )
        def _raw_marlin_load_l12l0b_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_MARLIN_CUBE_CPP_REL,
            extern_func_name="marlin_mmad_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_M"},
        )
        def _raw_marlin_mmad_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_MARLIN_CUBE_CPP_REL,
            extern_func_name="marlin_fixpipe_f32_to_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
        )
        def _raw_marlin_fixpipe_f32_to_bf16(*args, **kwargs): ...

        _HAS_MARLIN_CUBE_DIALECT = True
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        _HAS_MARLIN_CUBE_DIALECT = False


@lru_cache(maxsize=1)
def marlin_cube_available() -> bool:
    """Return True when Ascend TLE tile_flag + atomic Cube compilation is available."""
    if (
        not _HAS_MARLIN_CUBE_DIALECT
        or runtime.device.vendor_name != "ascend"
        or tle is None
        or tle_raw is None
        or dialect is None
    ):
        return False
    try:
        if is_tle_supported is not None and not is_tle_supported(
            _REGISTERED_TLE_FEATURES
        ):
            return False
        if not callable(tle_raw.call) or not has_triton_tle_attrs(_REQUIRED_TLE_ATTRS):
            return False
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False
    if not _MARLIN_CUBE_CPP_PATH.is_file():
        return False
    ccec = os.environ.get("CCEC")
    if not ccec or not Path(ccec).is_file():
        ccec = shutil.which("ccec")
    if not ccec:
        directory = os.environ.get("TRITON_NPU_COMPILER_PATH")
        if not directory or not (Path(directory) / "ccec").is_file():
            return False
        ccec = Path(directory) / "ccec"
    linker = os.environ.get("LLVM_LINK")
    return bool(
        (linker and Path(linker).is_file())
        or Path(ccec).resolve().with_name("llvm-link").is_file()
        or shutil.which("llvm-link")
    )


@triton.jit
def _cube_i32(val):
    return (tl.full((), 0, tl.int64) + val).to(tl.int32)


@triton.jit
def _cube_i64(val):
    return tl.full((), 0, tl.int64) + val


@triton.jit
def ensure_cube_mix_mode(src_ptr, dst_ptr):
    """Ensure stock FlagTree TritonToLinalg emits mix_mode='mix' for Cube raw kernels."""
    if tl.program_id(0) < 0:
        offs = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
        src = tl.load(src_ptr + offs)
        dummy = tl.dot(src, src)
        tl.store(dst_ptr + offs, dummy.to(dst_ptr.dtype.element_ty))


@triton.jit
def _set_flag_b4(src_pipe: tl.constexpr, dst_pipe: tl.constexpr, bank):
    if bank == 0:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 0)
    elif bank == 1:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 1)
    elif bank == 2:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 2)
    else:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 3)


@triton.jit
def _wait_flag_b4(src_pipe: tl.constexpr, dst_pipe: tl.constexpr, bank):
    if bank == 0:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 0)
    elif bank == 1:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 1)
    elif bank == 2:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 2)
    else:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 3)


@triton.jit
def _set_flag_b2(
    src_pipe: tl.constexpr,
    dst_pipe: tl.constexpr,
    bank,
    EV0: tl.constexpr,
    EV1: tl.constexpr,
):
    if bank == 0:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, EV0)
    else:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, EV1)


@triton.jit
def _wait_flag_b2(
    src_pipe: tl.constexpr,
    dst_pipe: tl.constexpr,
    bank,
    EV0: tl.constexpr,
    EV1: tl.constexpr,
):
    if bank == 0:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, EV0)
    else:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, EV1)


@triton.jit
def _tile_set_flag_mod4(
    src_pipe: tl.constexpr, dst_pipe: tl.constexpr, idx: tl.constexpr
):
    if idx == 0 or idx == 4:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 0)
    elif idx == 1 or idx == 5:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 1)
    elif idx == 2 or idx == 6:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 2)
    else:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 3)


@triton.jit
def _tile_wait_flag_mod4(
    src_pipe: tl.constexpr, dst_pipe: tl.constexpr, idx: tl.constexpr
):
    if idx == 0 or idx == 4:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 0)
    elif idx == 1 or idx == 5:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 1)
    elif idx == 2 or idx == 6:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 2)
    else:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 3)


@triton.jit
def _tile_set_flag_next4(
    src_pipe: tl.constexpr, dst_pipe: tl.constexpr, idx: tl.constexpr
):
    if idx == 0 or idx == 4:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 3)
    elif idx == 1 or idx == 5:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 0)
    elif idx == 2 or idx == 6:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 1)
    else:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 2)


@triton.jit
def _tile_wait_flag_next4(
    src_pipe: tl.constexpr, dst_pipe: tl.constexpr, idx: tl.constexpr
):
    if idx == 0 or idx == 4:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 3)
    elif idx == 1 or idx == 5:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 0)
    elif idx == 2 or idx == 6:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 1)
    else:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 2)


@triton.jit
def _tile_set_flag_l0(
    src_pipe: tl.constexpr, dst_pipe: tl.constexpr, idx: tl.constexpr
):
    if idx == 0 or idx == 2 or idx == 4 or idx == 6:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 4)
    else:
        tle.dsa.tile_set_flag(src_pipe, dst_pipe, 5)


@triton.jit
def _tile_wait_flag_l0(
    src_pipe: tl.constexpr, dst_pipe: tl.constexpr, idx: tl.constexpr
):
    if idx == 0 or idx == 2 or idx == 4 or idx == 6:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 4)
    else:
        tle.dsa.tile_wait_flag(src_pipe, dst_pipe, 5)


@triton.jit
def _cube_nd2nz(
    src_ptr,
    src_off,
    l1_byte_off,
    rows,
    cols,
    src_stride,
    dst_nz_c0_stride,
):
    args = [
        src_ptr,
        _cube_i64(src_off),
        _cube_i32(l1_byte_off),
        _cube_i32(rows),
        _cube_i32(cols),
        _cube_i64(src_stride),
        _cube_i32(dst_nz_c0_stride),
    ]
    tle_raw.call(_raw_marlin_nd2nz_bf16, args, output_indices=[])


@triton.jit
def _cube_load_l12l0a(
    l0a_byte_off,
    l1_byte_off,
    start_idx,
    src_stride,
    repeat_times,
    num_steps,
):
    args = [
        _cube_i32(l0a_byte_off),
        _cube_i32(l1_byte_off),
        _cube_i32(start_idx),
        _cube_i32(src_stride),
        _cube_i32(repeat_times),
        _cube_i32(num_steps),
    ]
    tle_raw.call(_raw_marlin_load_l12l0a_bf16, args, output_indices=[])


@triton.jit
def _cube_load_l12l0b(
    l0b_byte_off,
    l1_byte_off,
    start_idx,
    src_step,
    src_stride,
    if_transpose,
    repeat_times,
    num_steps,
):
    args = [
        _cube_i32(l0b_byte_off),
        _cube_i32(l1_byte_off),
        _cube_i32(start_idx),
        _cube_i32(src_step),
        _cube_i32(src_stride),
        _cube_i32(if_transpose),
        _cube_i32(repeat_times),
        _cube_i32(num_steps),
    ]
    tle_raw.call(_raw_marlin_load_l12l0b_bf16, args, output_indices=[])


@triton.jit
def _cube_mmad(
    l0c_byte_off,
    l0a_byte_off,
    l0b_byte_off,
    m,
    k,
    n,
    init_c,
):
    args = [
        _cube_i32(l0c_byte_off),
        _cube_i32(l0a_byte_off),
        _cube_i32(l0b_byte_off),
        _cube_i32(m),
        _cube_i32(k),
        _cube_i32(n),
        _cube_i32(init_c),
    ]
    tle_raw.call(_raw_marlin_mmad_bf16, args, output_indices=[])


@triton.jit
def _cube_fixpipe(
    dst_ptr,
    dst_off,
    l0c_byte_off,
    n_size,
    m_size,
    src_stride,
    dst_stride,
):
    args = [
        dst_ptr,
        _cube_i64(dst_off),
        _cube_i32(l0c_byte_off),
        _cube_i32(n_size),
        _cube_i32(m_size),
        _cube_i32(src_stride),
        _cube_i32(dst_stride),
    ]
    tle_raw.call(_raw_marlin_fixpipe_f32_to_bf16, args, output_indices=[])


@triton.jit
def _cube_load_b_slab_to_l1(
    panel_ptr,
    panel_off,
    l1_b_off,
    BN: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
):
    if TRANSPOSE_B != 0:
        # N-major panel slab in GM: [BN, 128], stride 128.
        _cube_nd2nz(panel_ptr, panel_off, l1_b_off, BN, 128, 128, BN)
    else:
        # K-major panel slab in GM: [128, BN], stride BN.
        _cube_nd2nz(panel_ptr, panel_off, l1_b_off, 128, BN, BN, 128)


@triton.jit
def _cube_l1_to_l0a(
    l0a_off,
    l1_a_off,
    m_pad,
    K0_BLK: tl.constexpr,
    K_SUB1: tl.constexpr,
):
    m1 = m_pad >> 4
    _cube_load_l12l0a(l0a_off, l1_a_off, K0_BLK * m1, m1, K_SUB1, m1)


@triton.jit
def _cube_l1_to_l0b_full(
    l0b_off,
    l1_b_off,
    BN: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    K0_BLK: tl.constexpr,
    K_SUB1: tl.constexpr,
):
    N1: tl.constexpr = BN >> 4
    if TRANSPOSE_B != 0:
        # N-major L1 zN: fractal (n_blk, k_blk) at k_blk * N1 + n_blk (no transpose).
        _cube_load_l12l0b(l0b_off, l1_b_off, K0_BLK * N1, 0, 1, 0, K_SUB1 * N1, 1)
    else:
        # K-major L1 zN: fractal (k_blk, n_blk) at n_blk * 8 + k_blk (transpose 16x16).
        _cube_load_l12l0b(l0b_off, l1_b_off, K0_BLK, 1, 8, 1, N1, K_SUB1)


@triton.jit
def _cube_l1_to_l0b_half128(
    l0b_off,
    l1_b_off,
    N0_BLK: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
):
    if TRANSPOSE_B != 0:
        # N-major L1 zN: N1 = 16, K1 = 8, fractal at k_rel * 16 + N0_BLK.
        _cube_load_l12l0b(l0b_off, l1_b_off, N0_BLK, 16, 1, 0, 8, 8)
    else:
        # K-major L1 zN: K1 = 8, N1 = 16, fractal at N0_BLK * 8 + k_rel.
        _cube_load_l12l0b(l0b_off, l1_b_off, N0_BLK * 8, 1, 8, 1, 8, 8)


@triton.jit
def _cube_k128_slab_l0_pingpong(
    l1_a_off,
    l1_b_off,
    m_pad,
    BN: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    MAY_BE_FIRST: tl.constexpr,
    is_first_k,
    wait_fix_on_first,
    l1_bank,
    STATIC_BANK: tl.constexpr,
    L1_BANK_CONST: tl.constexpr = 0,
):
    """Consume one K128 slab from L1 via 2-bank L0A/L0B ping-pong (EVENT_ID4/5)."""
    # K sub-step 0 (k = 0..63) -> L0 bank 0 (EVENT_ID4).
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    _cube_l1_to_l0a(L0_BANK0_OFF, l1_a_off, m_pad, 0, 4)
    _cube_l1_to_l0b_full(L0_BANK0_OFF, l1_b_off, BN, TRANSPOSE_B, 0, 4)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)
    if MAY_BE_FIRST:
        if is_first_k != 0:
            if wait_fix_on_first != 0:
                tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)
    _cube_mmad(
        L0C_0_OFF,
        L0_BANK0_OFF,
        L0_BANK0_OFF,
        m_pad,
        64,
        BN,
        is_first_k if MAY_BE_FIRST else 0,
    )
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)

    # K sub-step 1 (k = 64..127) -> L0 bank 1 (EVENT_ID5).
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    _cube_l1_to_l0a(L0_BANK1_OFF, l1_a_off, m_pad, 4, 4)
    _cube_l1_to_l0b_full(L0_BANK1_OFF, l1_b_off, BN, TRANSPOSE_B, 4, 4)
    if STATIC_BANK:
        _tile_set_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, L1_BANK_CONST)
    else:
        _set_flag_b4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, l1_bank)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
    _cube_mmad(L0C_0_OFF, L0_BANK1_OFF, L0_BANK1_OFF, m_pad, 64, BN, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)


@triton.jit
def _marlin_cube_panel_short_k256(
    a_ptr,
    panel_ptr,
    out_ptr,
    a_off64,
    panel_off64,
    out_off64,
    count,
    OUT_STRIDE: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    wait_prev_fix,
    drain_fix_end,
):
    # Keep the entire 128 KiB K256xN256 panel resident in L1 across all M-tiles,
    # double-buffer A[m, 256] in L1, hold both K-halves of A in 64 KiB L0A across
    # left/right 128-col halves, and double-buffer L0B (32 KiB x 2) + L0C (64 KiB x 2).
    # Event map (all strictly in EVENT_ID0..5):
    #   (MTE2<->MTE1): 0/1 = L1 A ping-pong (0 also used for initial B load sync)
    #   (M<->MTE1):    0 = L0A both halves, 4 = L0B_0, 5 = L0B_1
    #   (M<->FIX):     2 = L0C_0 (cross-panel carry), 3 = L0C_1
    #   (FIX->MTE2):   0 = exit drain
    _cube_load_b_slab_to_l1(panel_ptr, panel_off64, SHORT_L1_B0_OFF, 256, TRANSPOSE_B)
    _cube_load_b_slab_to_l1(
        panel_ptr, panel_off64 + 32768, SHORT_L1_B1_OFF, 256, TRANSPOSE_B
    )
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    if wait_prev_fix == 0:
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)

    num_tiles = (count + 127) // 128

    # Prime M-tile 0 into L1_A0.
    vm0 = tl.minimum(count, 128)
    mp0 = ((vm0 + 15) // 16) * 16
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    _cube_nd2nz(a_ptr, a_off64, SHORT_L1_A0_OFF, vm0, 256, 256, mp0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    for t in range(num_tiles):
        cur = t & 1
        nxt = cur ^ 1
        start64 = _cube_i64(t) * 128
        vm = tl.minimum(count - t * 128, 128)
        mp = ((vm + 15) // 16) * 16

        # Prefetch M-tile t+1 into alternate L1 A bank.
        if t + 1 < num_tiles:
            nstart64 = _cube_i64(t + 1) * 128
            nvm = tl.minimum(count - (t + 1) * 128, 128)
            nmp = ((nvm + 15) // 16) * 16
            l1_a_nxt = tl.where(nxt == 0, SHORT_L1_A0_OFF, SHORT_L1_A1_OFF)
            _wait_flag_b2(TILE_PIPE_MTE1, TILE_PIPE_MTE2, nxt, 0, 1)
            _cube_nd2nz(a_ptr, a_off64 + nstart64 * 256, l1_a_nxt, nvm, 256, 256, nmp)
            _set_flag_b2(TILE_PIPE_MTE2, TILE_PIPE_MTE1, nxt, 0, 1)

        # Load both K-halves of A[t] into L0A_0 and L0A_1.
        _wait_flag_b2(TILE_PIPE_MTE2, TILE_PIPE_MTE1, cur, 0, 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
        l1_a_cur = tl.where(cur == 0, SHORT_L1_A0_OFF, SHORT_L1_A1_OFF)
        _cube_l1_to_l0a(L0_BANK0_OFF, l1_a_cur, mp, 0, 8)
        _cube_l1_to_l0a(L0_BANK1_OFF, l1_a_cur, mp, 8, 8)
        _set_flag_b2(TILE_PIPE_MTE1, TILE_PIPE_MTE2, cur, 0, 1)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)

        # Left 128 columns -> L0C_0.
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
        _cube_l1_to_l0b_half128(L0_BANK0_OFF, SHORT_L1_B0_OFF, 0, TRANSPOSE_B)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)

        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
        _cube_l1_to_l0b_half128(L0_BANK1_OFF, SHORT_L1_B1_OFF, 0, TRANSPOSE_B)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)

        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)
        _cube_mmad(L0C_0_OFF, L0_BANK0_OFF, L0_BANK0_OFF, mp, 128, 128, 1)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)

        # Prefetch right-128 kb=0 into L0B_0 while left-128 kb=1 executes.
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
        _cube_l1_to_l0b_half128(L0_BANK0_OFF, SHORT_L1_B0_OFF, 8, TRANSPOSE_B)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)

        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
        _cube_mmad(L0C_0_OFF, L0_BANK1_OFF, L0_BANK1_OFF, mp, 128, 128, 0)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)

        # Fixpipe left-128 concurrently with right-128 MTE1 + MAD.
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
        _cube_fixpipe(
            out_ptr,
            out_off64 + start64 * OUT_STRIDE,
            L0C_0_OFF,
            128,
            vm,
            mp,
            OUT_STRIDE,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)

        # Right 128 columns -> L0C_1.
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
        _cube_l1_to_l0b_half128(L0_BANK1_OFF, SHORT_L1_B1_OFF, 8, TRANSPOSE_B)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)

        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)
        _cube_mmad(L0C_1_OFF, L0_BANK0_OFF, L0_BANK0_OFF, mp, 128, 128, 1)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)

        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
        _cube_mmad(L0C_1_OFF, L0_BANK1_OFF, L0_BANK1_OFF, mp, 128, 128, 0)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 3)

        # Fixpipe right-128 concurrently with next M-tile's L0A load + left-128 MAD.
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 3)
        _cube_fixpipe(
            out_ptr,
            out_off64 + start64 * OUT_STRIDE + 128,
            L0C_1_OFF,
            128,
            vm,
            mp,
            OUT_STRIDE,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)

    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)
    if drain_fix_end != 0:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)


@triton.jit
def _marlin_cube_panel_short_k1024(
    a_ptr,
    panel_ptr,
    out_ptr,
    a_off64,
    panel_off64,
    out_off64,
    count,
    OUT_STRIDE: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    wait_prev_fix,
    drain_fix_end,
):
    # K == 1024, BN == 256, count > 128 (num_tiles >= 2):
    # Run two 128-col halves, keeping all 8 K128 slabs (256 KiB) of each half
    # resident in L1_B[0..7] while 4-bank prefetching A in L1_A[0..3] (128 KiB).
    num_tiles = (count + 127) // 128

    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    if wait_prev_fix == 0:
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)

    for n_half in tl.static_range(2):
        # Load all 8 K128 slabs of this 128-column half into L1_B[0..7].
        for kb_b in tl.static_range(8):
            L1_B_KB = K1024_L1_B_BASE + kb_b * K1024_SLAB_BYTES
            if TRANSPOSE_B != 0:
                _cube_nd2nz(
                    panel_ptr,
                    panel_off64 + kb_b * 32768 + n_half * 16384,
                    L1_B_KB,
                    128,
                    128,
                    128,
                    128,
                )
            else:
                _cube_nd2nz(
                    panel_ptr,
                    panel_off64 + kb_b * 32768 + n_half * 128,
                    L1_B_KB,
                    128,
                    128,
                    256,
                    128,
                )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

        for b in tl.static_range(4):
            _tile_set_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)

        # Prime slabs 0, 1, 2 of tile 0 (count > 128 guarantees tile 0 has 128 full rows).
        for p in tl.static_range(3):
            _tile_wait_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, p)
            _cube_nd2nz(
                a_ptr,
                a_off64 + p * 128,
                K1024_L1_A_BASE + p * K1024_SLAB_BYTES,
                128,
                128,
                1024,
                128,
            )
            _tile_set_flag_mod4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, p)

        for tile in range(num_tiles):
            start64 = _cube_i64(tile) * 128
            vm = tl.minimum(count - tile * 128, 128)
            mp = ((vm + 15) // 16) * 16
            c_bank = (n_half * num_tiles + tile) & 1
            l0c_cur = tl.where(c_bank == 0, L0C_0_OFF, L0C_1_OFF)

            for kb in tl.static_range(8):
                CUR = kb & 3
                NB = (kb + 3) & 3
                L0_OFF = L0_BANK0_OFF + (kb & 1) * (L0_BANK1_OFF - L0_BANK0_OFF)
                L1_A_CUR = K1024_L1_A_BASE + CUR * K1024_SLAB_BYTES
                L1_B_CUR = K1024_L1_B_BASE + kb * K1024_SLAB_BYTES
                L1_A_NXT = K1024_L1_A_BASE + NB * K1024_SLAB_BYTES
                NKB = (kb + 3) & 7

                if kb < 5:
                    _tile_wait_flag_next4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, kb)
                    _cube_nd2nz(
                        a_ptr,
                        a_off64 + start64 * 1024 + NKB * 128,
                        L1_A_NXT,
                        vm,
                        128,
                        1024,
                        mp,
                    )
                    _tile_set_flag_next4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, kb)
                else:
                    ntile = tile + 1
                    if ntile < num_tiles:
                        nstart64 = _cube_i64(ntile) * 128
                        nvm = tl.minimum(count - ntile * 128, 128)
                        nmp = ((nvm + 15) // 16) * 16
                        _tile_wait_flag_next4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, kb)
                        _cube_nd2nz(
                            a_ptr,
                            a_off64 + nstart64 * 1024 + NKB * 128,
                            L1_A_NXT,
                            nvm,
                            128,
                            1024,
                            nmp,
                        )
                        _tile_set_flag_next4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, kb)

                _tile_wait_flag_mod4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, kb)
                _tile_wait_flag_l0(TILE_PIPE_M, TILE_PIPE_MTE1, kb)
                _cube_l1_to_l0a(L0_OFF, L1_A_CUR, mp, 0, 8)
                _cube_l1_to_l0b_full(L0_OFF, L1_B_CUR, 128, TRANSPOSE_B, 0, 8)
                _tile_set_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, kb)
                _tile_set_flag_l0(TILE_PIPE_MTE1, TILE_PIPE_M, kb)

                if kb == 0:
                    _wait_flag_b2(TILE_PIPE_FIX, TILE_PIPE_M, c_bank, 2, 3)
                _tile_wait_flag_l0(TILE_PIPE_MTE1, TILE_PIPE_M, kb)
                _cube_mmad(
                    l0c_cur,
                    L0_OFF,
                    L0_OFF,
                    mp,
                    128,
                    128,
                    1 if kb == 0 else 0,
                )
                _tile_set_flag_l0(TILE_PIPE_M, TILE_PIPE_MTE1, kb)

            _set_flag_b2(TILE_PIPE_M, TILE_PIPE_FIX, c_bank, 2, 3)
            _wait_flag_b2(TILE_PIPE_M, TILE_PIPE_FIX, c_bank, 2, 3)
            _cube_fixpipe(
                out_ptr,
                out_off64 + start64 * OUT_STRIDE + n_half * 128,
                l0c_cur,
                128,
                vm,
                mp,
                OUT_STRIDE,
            )
            _set_flag_b2(TILE_PIPE_FIX, TILE_PIPE_M, c_bank, 2, 3)

        for b in tl.static_range(4):
            _tile_wait_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)
        if n_half == 0:
            # Ensure all MTE1 reads of L1_B finish before n_half=1 overwrites L1_B.
            tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)

    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)
    if drain_fix_end != 0:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)


@triton.jit
def _marlin_cube_panel_long_k(
    a_ptr,
    panel_ptr,
    out_ptr,
    a_off64,
    panel_off64,
    out_off64,
    count,
    K: tl.constexpr,
    BN: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    wait_prev_fix,
    drain_fix_end,
):
    # General Long-K panel GEMM (K % 128 == 0, BN <= 256, BN % 16 == 0):
    # 4-bank L1 prefetch ring (384 KiB <= 512 KiB, 3-ahead prime) overlapped
    # with 2-bank L0A/L0B ping-pong across all K128 slabs and M-tiles.
    K_SLABS: tl.constexpr = K // 128
    SLAB_ELEMS: tl.constexpr = BN * 128
    num_tiles = (count + 127) // 128

    for b in tl.static_range(4):
        _tile_set_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    if wait_prev_fix == 0:
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)

    if K_SLABS % 4 == 0:
        # Fast path: static 4-way bank unroll eliminates all dynamic bank branches.
        BLOCKS4: tl.constexpr = K_SLABS // 4
        pvm0 = tl.minimum(count, 128)
        pmp0 = ((pvm0 + 15) // 16) * 16
        for p in tl.static_range(3):
            _tile_wait_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, p)
            _cube_nd2nz(
                a_ptr,
                a_off64 + p * 128,
                p * L1_BANK_STRIDE,
                pvm0,
                128,
                K,
                pmp0,
            )
            _cube_load_b_slab_to_l1(
                panel_ptr,
                panel_off64 + p * SLAB_ELEMS,
                p * L1_BANK_STRIDE + L1_B0_OFF,
                BN,
                TRANSPOSE_B,
            )
            _tile_set_flag_mod4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, p)

        for tile in range(num_tiles):
            start64 = _cube_i64(tile) * 128
            vm = tl.minimum(count - tile * 128, 128)
            mp = ((vm + 15) // 16) * 16

            for blk4 in range(BLOCKS4):
                for b in tl.static_range(4):
                    NB = (b + 3) & 3
                    L1_A_CUR = b * L1_BANK_STRIDE
                    L1_B_CUR = b * L1_BANK_STRIDE + L1_B0_OFF
                    L1_A_NXT = NB * L1_BANK_STRIDE
                    L1_B_NXT = NB * L1_BANK_STRIDE + L1_B0_OFF

                    kb = blk4 * 4 + b
                    if b == 0:
                        # kb + 3 = blk4 * 4 + 3 < K_SLABS always stays in current tile.
                        nkb = kb + 3
                        _tile_wait_flag_next4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)
                        _cube_nd2nz(
                            a_ptr,
                            a_off64 + start64 * K + nkb * 128,
                            L1_A_NXT,
                            vm,
                            128,
                            K,
                            mp,
                        )
                        _cube_load_b_slab_to_l1(
                            panel_ptr,
                            panel_off64 + _cube_i64(nkb) * SLAB_ELEMS,
                            L1_B_NXT,
                            BN,
                            TRANSPOSE_B,
                        )
                        _tile_set_flag_next4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, b)
                    else:
                        raw_nkb = kb + 3
                        wrap = raw_nkb >= K_SLABS
                        ntile = tl.where(wrap, tile + 1, tile)
                        nkb = tl.where(wrap, raw_nkb - K_SLABS, raw_nkb)
                        if ntile < num_tiles:
                            nstart64 = _cube_i64(ntile) * 128
                            nvm = tl.minimum(count - ntile * 128, 128)
                            nmp = ((nvm + 15) // 16) * 16
                            _tile_wait_flag_next4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)
                            _cube_nd2nz(
                                a_ptr,
                                a_off64 + nstart64 * K + nkb * 128,
                                L1_A_NXT,
                                nvm,
                                128,
                                K,
                                nmp,
                            )
                            _cube_load_b_slab_to_l1(
                                panel_ptr,
                                panel_off64 + _cube_i64(nkb) * SLAB_ELEMS,
                                L1_B_NXT,
                                BN,
                                TRANSPOSE_B,
                            )
                            _tile_set_flag_next4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, b)

                    _tile_wait_flag_mod4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, b)
                    if b == 0:
                        is_first = tl.where(_cube_i32(blk4) == 0, 1, 0)
                        _cube_k128_slab_l0_pingpong(
                            L1_A_CUR,
                            L1_B_CUR,
                            mp,
                            BN,
                            TRANSPOSE_B,
                            True,
                            is_first,
                            1,
                            b,
                            True,
                            b,
                        )
                    else:
                        _cube_k128_slab_l0_pingpong(
                            L1_A_CUR,
                            L1_B_CUR,
                            mp,
                            BN,
                            TRANSPOSE_B,
                            False,
                            0,
                            0,
                            b,
                            True,
                            b,
                        )

            tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
            _cube_fixpipe(
                out_ptr,
                out_off64 + start64 * OUT_STRIDE,
                L0C_0_OFF,
                BN,
                vm,
                mp,
                OUT_STRIDE,
            )
            tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    else:
        # General fallback when K_SLABS is not a multiple of 4.
        total_slabs = num_tiles * K_SLABS
        for p in tl.static_range(3):
            if p < total_slabs:
                ptile = p // K_SLABS
                pkb = p % K_SLABS
                pstart64 = _cube_i64(ptile) * 128
                pvm = tl.minimum(count - ptile * 128, 128)
                pmp = ((pvm + 15) // 16) * 16
                _tile_wait_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, p)
                _cube_nd2nz(
                    a_ptr,
                    a_off64 + pstart64 * K + pkb * 128,
                    p * L1_BANK_STRIDE,
                    pvm,
                    128,
                    K,
                    pmp,
                )
                _cube_load_b_slab_to_l1(
                    panel_ptr,
                    panel_off64 + _cube_i64(pkb) * SLAB_ELEMS,
                    p * L1_BANK_STRIDE + L1_B0_OFF,
                    BN,
                    TRANSPOSE_B,
                )
                _tile_set_flag_mod4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, p)

        for g in range(total_slabs):
            ng = g + 3
            if ng < total_slabs:
                nb = ng & 3
                ntile = ng // K_SLABS
                nkb = ng % K_SLABS
                nstart64 = _cube_i64(ntile) * 128
                nvm = tl.minimum(count - ntile * 128, 128)
                nmp = ((nvm + 15) // 16) * 16
                _wait_flag_b4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, nb)
                _cube_nd2nz(
                    a_ptr,
                    a_off64 + nstart64 * K + nkb * 128,
                    nb * L1_BANK_STRIDE,
                    nvm,
                    128,
                    K,
                    nmp,
                )
                _cube_load_b_slab_to_l1(
                    panel_ptr,
                    panel_off64 + _cube_i64(nkb) * SLAB_ELEMS,
                    nb * L1_BANK_STRIDE + L1_B0_OFF,
                    BN,
                    TRANSPOSE_B,
                )
                _set_flag_b4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, nb)

            cur = g & 3
            tile = g // K_SLABS
            kb = g % K_SLABS
            start64 = _cube_i64(tile) * 128
            vm = tl.minimum(count - tile * 128, 128)
            mp = ((vm + 15) // 16) * 16
            l1_a_cur = cur * L1_BANK_STRIDE
            l1_b_cur = l1_a_cur + L1_B0_OFF
            _wait_flag_b4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, cur)
            is_first = tl.where(_cube_i32(kb) == 0, 1, 0)
            _cube_k128_slab_l0_pingpong(
                l1_a_cur,
                l1_b_cur,
                mp,
                BN,
                TRANSPOSE_B,
                True,
                is_first,
                1,
                cur,
                False,
            )
            if kb + 1 == K_SLABS:
                tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
                tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
                _cube_fixpipe(
                    out_ptr,
                    out_off64 + start64 * OUT_STRIDE,
                    L0C_0_OFF,
                    BN,
                    vm,
                    mp,
                    OUT_STRIDE,
                )
                tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)

    for b in tl.static_range(4):
        _tile_wait_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    if drain_fix_end != 0:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)


@triton.jit
def marlin_cube_panel_all_rows(
    a_ptr,
    panel_ptr,
    out_ptr,
    a_off,
    panel_off,
    out_off,
    count,
    K: tl.constexpr,
    BN: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    wait_prev_fix=0,
    drain_fix_end=1,
):
    if count > 0:
        a_off64 = _cube_i64(a_off)
        panel_off64 = _cube_i64(panel_off)
        out_off64 = _cube_i64(out_off)
        if K == 256 and BN == 256:
            _marlin_cube_panel_short_k256(
                a_ptr,
                panel_ptr,
                out_ptr,
                a_off64,
                panel_off64,
                out_off64,
                count,
                OUT_STRIDE,
                TRANSPOSE_B,
                wait_prev_fix,
                drain_fix_end,
            )
        elif K == 1024 and BN == 256:
            if count > 128:
                _marlin_cube_panel_short_k1024(
                    a_ptr,
                    panel_ptr,
                    out_ptr,
                    a_off64,
                    panel_off64,
                    out_off64,
                    count,
                    OUT_STRIDE,
                    TRANSPOSE_B,
                    wait_prev_fix,
                    drain_fix_end,
                )
            else:
                _marlin_cube_panel_long_k(
                    a_ptr,
                    panel_ptr,
                    out_ptr,
                    a_off64,
                    panel_off64,
                    out_off64,
                    count,
                    K,
                    BN,
                    OUT_STRIDE,
                    TRANSPOSE_B,
                    wait_prev_fix,
                    drain_fix_end,
                )
        else:
            _marlin_cube_panel_long_k(
                a_ptr,
                panel_ptr,
                out_ptr,
                a_off64,
                panel_off64,
                out_off64,
                count,
                K,
                BN,
                OUT_STRIDE,
                TRANSPOSE_B,
                wait_prev_fix,
                drain_fix_end,
            )


@triton.jit
def marlin_cube_stream_k128(
    a_ptr,
    panel_kb_ptr,
    a_off,
    panel_off,
    valid_m,
    m_pad,
    K_STRIDE: tl.constexpr,
    BN: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    kb,
    K_SLABS: tl.constexpr,
    wait_prev_fix=0,
):
    """Streaming single K128 slab for FIRST_STREAM tile 0 & stream_panel_kernel."""
    kb_i32 = _cube_i32(kb)
    bank = kb_i32 & 1
    l1_a = tl.where(bank == 0, L1_A0_OFF, L1_A1_OFF)
    l1_b = tl.where(bank == 0, L1_B0_OFF, L1_B1_OFF)
    if kb_i32 >= 2:
        _wait_flag_b2(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank, 0, 1)

    _cube_nd2nz(a_ptr, _cube_i64(a_off), l1_a, valid_m, 128, K_STRIDE, m_pad)
    _cube_load_b_slab_to_l1(panel_kb_ptr, _cube_i64(panel_off), l1_b, BN, TRANSPOSE_B)
    _set_flag_b2(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank, 0, 1)
    _wait_flag_b2(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank, 0, 1)

    is_first = tl.where(kb_i32 == 0, 1, 0)

    # K sub-step 0 (k = 0..63) -> L0 bank 0 (EVENT_ID4).
    if kb_i32 >= 1:
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    _cube_l1_to_l0a(L0_BANK0_OFF, l1_a, m_pad, 0, 4)
    _cube_l1_to_l0b_full(L0_BANK0_OFF, l1_b, BN, TRANSPOSE_B, 0, 4)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)
    if is_first != 0:
        if wait_prev_fix != 0:
            tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)
    _cube_mmad(
        L0C_0_OFF,
        L0_BANK0_OFF,
        L0_BANK0_OFF,
        m_pad,
        64,
        BN,
        is_first,
    )
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)

    # K sub-step 1 (k = 64..127) -> L0 bank 1 (EVENT_ID5).
    if kb_i32 >= 1:
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    _cube_l1_to_l0a(L0_BANK1_OFF, l1_a, m_pad, 4, 4)
    _cube_l1_to_l0b_full(L0_BANK1_OFF, l1_b, BN, TRANSPOSE_B, 4, 4)
    _set_flag_b2(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank, 0, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
    _cube_mmad(L0C_0_OFF, L0_BANK1_OFF, L0_BANK1_OFF, m_pad, 64, BN, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)

    if kb_i32 + 1 == K_SLABS:
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
        if K_SLABS >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)


@triton.jit
def marlin_cube_stream_chunk(
    a_ptr,
    panel_ptr,
    a_off,
    panel_off,
    valid_m,
    m_pad,
    K_STRIDE: tl.constexpr,
    BN: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    kb_start,
    CHUNK_K: tl.constexpr,
    wait_prev_fix=0,
):
    """Multi-slab K-chunk streaming via 4-bank L1 ring + 2-bank L0 ping-pong."""
    tl.static_assert(CHUNK_K > 0)
    SLAB_ELEMS: tl.constexpr = BN * 128
    a_off64 = _cube_i64(a_off)
    panel_off64 = _cube_i64(panel_off)

    for b in tl.static_range(4):
        _tile_set_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)

    if CHUNK_K % 4 == 0:
        # Fast path (CHUNK_K in {4, 8, 16}): static 4-way bank unroll.
        for p in tl.static_range(3):
            _tile_wait_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, p)
            _cube_nd2nz(
                a_ptr,
                a_off64 + p * 128,
                p * L1_BANK_STRIDE,
                valid_m,
                128,
                K_STRIDE,
                m_pad,
            )
            _cube_load_b_slab_to_l1(
                panel_ptr,
                panel_off64 + p * SLAB_ELEMS,
                p * L1_BANK_STRIDE + L1_B0_OFF,
                BN,
                TRANSPOSE_B,
            )
            _tile_set_flag_mod4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, p)

        BLOCKS4: tl.constexpr = CHUNK_K // 4
        for blk4 in range(BLOCKS4):
            for b in tl.static_range(4):
                NB = (b + 3) & 3
                L1_A_CUR = b * L1_BANK_STRIDE
                L1_B_CUR = b * L1_BANK_STRIDE + L1_B0_OFF
                L1_A_NXT = NB * L1_BANK_STRIDE
                L1_B_NXT = NB * L1_BANK_STRIDE + L1_B0_OFF
                ns = blk4 * 4 + b + 3
                if b == 0:
                    _tile_wait_flag_next4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)
                    _cube_nd2nz(
                        a_ptr,
                        a_off64 + _cube_i64(ns) * 128,
                        L1_A_NXT,
                        valid_m,
                        128,
                        K_STRIDE,
                        m_pad,
                    )
                    _cube_load_b_slab_to_l1(
                        panel_ptr,
                        panel_off64 + _cube_i64(ns) * SLAB_ELEMS,
                        L1_B_NXT,
                        BN,
                        TRANSPOSE_B,
                    )
                    _tile_set_flag_next4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, b)
                else:
                    if ns < CHUNK_K:
                        _tile_wait_flag_next4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)
                        _cube_nd2nz(
                            a_ptr,
                            a_off64 + _cube_i64(ns) * 128,
                            L1_A_NXT,
                            valid_m,
                            128,
                            K_STRIDE,
                            m_pad,
                        )
                        _cube_load_b_slab_to_l1(
                            panel_ptr,
                            panel_off64 + _cube_i64(ns) * SLAB_ELEMS,
                            L1_B_NXT,
                            BN,
                            TRANSPOSE_B,
                        )
                        _tile_set_flag_next4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, b)

                _tile_wait_flag_mod4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, b)
                if b == 0:
                    is_first_k = tl.where(
                        (_cube_i32(kb_start) == 0) & (_cube_i32(blk4) == 0), 1, 0
                    )
                    _cube_k128_slab_l0_pingpong(
                        L1_A_CUR,
                        L1_B_CUR,
                        m_pad,
                        BN,
                        TRANSPOSE_B,
                        True,
                        is_first_k,
                        wait_prev_fix,
                        b,
                        True,
                        b,
                    )
                else:
                    _cube_k128_slab_l0_pingpong(
                        L1_A_CUR,
                        L1_B_CUR,
                        m_pad,
                        BN,
                        TRANSPOSE_B,
                        False,
                        0,
                        0,
                        b,
                        True,
                        b,
                    )
    else:
        for p in tl.static_range(3):
            if p < CHUNK_K:
                _tile_wait_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, p)
                _cube_nd2nz(
                    a_ptr,
                    a_off64 + p * 128,
                    p * L1_BANK_STRIDE,
                    valid_m,
                    128,
                    K_STRIDE,
                    m_pad,
                )
                _cube_load_b_slab_to_l1(
                    panel_ptr,
                    panel_off64 + p * SLAB_ELEMS,
                    p * L1_BANK_STRIDE + L1_B0_OFF,
                    BN,
                    TRANSPOSE_B,
                )
                _tile_set_flag_mod4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, p)

        for s in range(CHUNK_K):
            ns = s + 3
            if ns < CHUNK_K:
                nb = ns & 3
                _wait_flag_b4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, nb)
                _cube_nd2nz(
                    a_ptr,
                    a_off64 + _cube_i64(ns) * 128,
                    nb * L1_BANK_STRIDE,
                    valid_m,
                    128,
                    K_STRIDE,
                    m_pad,
                )
                _cube_load_b_slab_to_l1(
                    panel_ptr,
                    panel_off64 + _cube_i64(ns) * SLAB_ELEMS,
                    nb * L1_BANK_STRIDE + L1_B0_OFF,
                    BN,
                    TRANSPOSE_B,
                )
                _set_flag_b4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, nb)

            cb = s & 3
            l1_a_cur = cb * L1_BANK_STRIDE
            l1_b_cur = l1_a_cur + L1_B0_OFF
            _wait_flag_b4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, cb)
            is_first_k = tl.where(
                (_cube_i32(kb_start) == 0) & (_cube_i32(s) == 0), 1, 0
            )
            _cube_k128_slab_l0_pingpong(
                l1_a_cur,
                l1_b_cur,
                m_pad,
                BN,
                TRANSPOSE_B,
                True,
                is_first_k,
                wait_prev_fix,
                cb,
                False,
            )

    for b in tl.static_range(4):
        _tile_wait_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, b)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)


@triton.jit
def marlin_cube_fixpipe(
    out_ptr,
    out_off,
    valid_m,
    m_pad,
    BN: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    drain_fix_end=1,
):
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
    _cube_fixpipe(
        out_ptr, _cube_i64(out_off), L0C_0_OFF, BN, valid_m, m_pad, OUT_STRIDE
    )
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    if drain_fix_end != 0:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)


@triton.jit
def marlin_cube_drain_fix(out_ptr):
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)


tle_api = tle

GROUP_SIZE = 128
# Per-device LRU cap for repacked integer weights + grouped scales (holds the
# largest single MoE layer, e.g. DeepSeek-V3 INT8 ~10.5 GiB, without thrashing
# while preventing unbounded multi-layer HBM growth).
WEIGHT_CACHE_BYTES = 12 << 30
WEIGHT_CACHE_ENTRIES = 8

# Features registered in stock FlagTree's Ascend TLE capability table.
REGISTERED_TLE_FEATURES = (
    "scope",
    "dsa.alloc",
    "dsa.copy",
    "dsa.extract_slice",
    "dsa.hint",
    "dsa.subview",
    "dsa.to_tensor",
)

# Ascend sync/sub_vec_id/raw primitives exist in stock FlagTree but are outside
# the default is_tle_supported() registry on releases without FlagTree#1805.
TLE_COMMON_FEATURES = (
    *REGISTERED_TLE_FEATURES,
    "dsa.ascend.sync_block_wait",
    "dsa.ascend.sync_block_set",
    "dsa.ascend.sync_block_all",
    "dsa.ascend.sub_vec_id",
)


def marlin_scale_shapes(experts, hidden, intermediate, group_size):
    """Output-major gate/up and down scale banks; -1 means one scale per channel."""
    return (
        (experts, 2 * intermediate, 1 if group_size == -1 else hidden // group_size),
        (experts, hidden, 1 if group_size == -1 else intermediate // group_size),
    )


@lru_cache(maxsize=1)
def no_auto_blockify_kwargs() -> dict:
    """Disable AutoBlockify per launch without mutating process-global os.environ."""
    try:
        from triton.backends.ascend.compiler import NPUOptions

        if any(field.name == "enable_auto_blockify" for field in fields(NPUOptions)):
            return {"enable_auto_blockify": False}
    except (ImportError, TypeError):
        pass
    return {}


def resolve_device_index(device: torch.device) -> int:
    return torch.npu.current_device() if device.index is None else device.index


def tensor_data_ptr(tensor):
    """Return tensor.data_ptr() for real tensors, or None for host-only stubs."""
    try:
        return tensor.data_ptr()
    except AttributeError:
        return None


@lru_cache(maxsize=1)
def supports_cann91_pipeline():
    """The expert-panel and split narrow projection schedules require CANN 9.1+."""
    try:
        from torch_npu.npu.utils import get_cann_version

        version = get_cann_version()
    except (ImportError, RuntimeError, AttributeError, OSError):
        return False
    if not version:
        return False
    parts = []
    for part in str(version).split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            return False
        parts.append(int(digits))
    return len(parts) == 2 and tuple(parts) >= (9, 1)


@lru_cache(maxsize=2)
def check_tle_support(bits: int) -> None:
    if tle_api is None:
        raise NotImplementedError("Ascend fused_marlin_moe requires Triton TLE support")
    if is_tle_supported is not None and not is_tle_supported(REGISTERED_TLE_FEATURES):
        raise NotImplementedError(
            f"Ascend Marlin MoE requires TLE primitives {REGISTERED_TLE_FEATURES}"
        )
    attrs = (
        *TLE_COMMON_FEATURES,
        "dsa.ascend.L1",
        "dsa.ascend.UB",
        "dsa.ascend.PIPE.PIPE_MTE2",
        "dsa.ascend.PIPE.PIPE_MTE3",
        "dsa.ascend.PIPE.PIPE_FIX",
    )
    if bits == 4:
        attrs += ("raw.call",)
    for name in attrs:
        namespace = tle_raw if name == "raw.call" else tle_api
        try:
            attrgetter("call" if name == "raw.call" else name)(namespace)
        except AttributeError as error:
            raise NotImplementedError(f"Missing TLE primitive {name}") from error
    if bits == 4:
        try:
            from triton.experimental.tle.language.dsa.ascend.custom_ops import (
                cast_int4_to_fp16,
            )
        except ImportError as error:
            raise NotImplementedError(
                "Ascend INT4 Marlin MoE requires ascend_cast_int4_to_fp16"
            ) from error
        if cast_int4_to_fp16 is None:
            raise NotImplementedError(
                "Ascend INT4 Marlin MoE requires ascend_cast_int4_to_fp16"
            )


@lru_cache(maxsize=32)
def weight_cache_offset(device_index: int) -> int:
    """Return the device's non-allocating GM alias for streaming packed weights."""
    if device_index is None:
        device_index = torch.npu.current_device()
    try:
        query = ctypes.CDLL("libruntime.so").rtGetL2CacheOffset
    except (OSError, AttributeError):
        return 0
    query.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]
    query.restype = ctypes.c_int
    offset = ctypes.c_uint64()
    # CANN maps the user-visible index to the driver device internally.
    with torch.npu.device(device_index):
        status = query(device_index, ctypes.byref(offset))
    return offset.value if status == 0 else 0


@triton.jit(do_not_specialize=["N", "K", "TASKS"])
def prepare_packed_kernel(
    W,
    S,
    Q,
    T,
    N,
    K,
    BN: tl.constexpr,
    TASKS,
    BITS: tl.constexpr,
    K_MAJOR: tl.constexpr,
):
    PACK: tl.constexpr = 8 // BITS
    BYTES: tl.constexpr = 128 // PACK
    groups = K // 128
    tiles_n = tl.cdiv(N, BN)
    n64 = tl.full((), 0, tl.int64) + N
    k_pack64 = tl.full((), 0, tl.int64) + (K // PACK)
    groups64 = tl.full((), 0, tl.int64) + groups
    for pid in range(tl.program_id(0), TASKS, tl.num_programs(0)):
        pn = pid % tiles_n
        g = ((pid // tiles_n) % groups).to(tl.int64)
        # Packed expert weights can exceed 2 GiB; widen before address products.
        e = (pid // (tiles_n * groups)).to(tl.int64)
        ns = pn * BN + tl.arange(0, BN)
        kh = tl.arange(0, BYTES)
        v = tl.load(
            W
            + (e * n64 + ns[:, None].to(tl.int64)) * k_pack64
            + g * BYTES
            + kh[None, :],
            ns[:, None] < N,
            other=0,
        )
        if K_MAJOR:
            # Store signed INT8 in contiguous (128, 256) K-major banks per N256 panel.
            group_base = (e * groups64 + g) * n64 * 128
            bank = group_base + (pn // (256 // BN)) * (128 * 256)
            tl.store(
                Q + bank + kh[:, None] * 256 + (ns % 256)[None, :],
                tl.trans((v ^ 0x80).to(tl.int8, bitcast=True)),
            )
        else:
            tl.store(
                Q
                + ((e * groups64 + g) * n64 + ns[:, None].to(tl.int64)) * BYTES
                + kh[None, :],
                v ^ (0x88 if BITS == 4 else 0x80),
                ns[:, None] < N,
            )
        s = tl.load(S + (e * n64 + ns.to(tl.int64)) * groups64 + g, ns < N, other=0)
        if T.dtype.element_ty != S.dtype.element_ty:
            s = s.to(tl.float32).to(T.dtype.element_ty)
        tl.store(T + (e * groups64 + g) * n64 + ns.to(tl.int64), s, ns < N)


class _CachedWeightBank(NamedTuple):
    weight_ref: weakref.ref
    scale_ref: weakref.ref
    meta: tuple
    packed: torch.Tensor
    grouped_scale: torch.Tensor
    stream_id: int
    ready: object
    nbytes: int


class _WeightCache:
    """Thread-safe per-device bounded LRU cache for repacked integer weight banks."""

    def __init__(
        self,
        max_bytes: int = WEIGHT_CACHE_BYTES,
        max_entries: int = WEIGHT_CACHE_ENTRIES,
    ):
        self.banks = defaultdict(OrderedDict)
        self.lock = RLock()
        self.max_bytes = max_bytes
        self.max_entries = max_entries

    def clear(self):
        with self.lock:
            self.banks.clear()

    def _trim(self, banks: OrderedDict, required: int):
        used = sum(entry.nbytes for entry in banks.values())
        while banks and (
            len(banks) >= self.max_entries or used + required > self.max_bytes
        ):
            _, evicted = banks.popitem(last=False)
            used -= evicted.nbytes

    def get(self, dev_idx: int, key: tuple, weight, scale, meta: tuple, stream_id: int):
        with self.lock:
            banks = self.banks[dev_idx]
            entry = banks.get(key)
            if (
                entry is not None
                and entry.weight_ref() is weight
                and entry.scale_ref() is scale
                and entry.meta == meta
            ):
                banks.move_to_end(key)
            else:
                banks.pop(key, None)
                return None
        if entry.stream_id != stream_id:
            stream = torch.npu.current_stream(weight.device)
            stream.wait_event(entry.ready)
            entry.packed.record_stream(stream)
            entry.grouped_scale.record_stream(stream)
        return entry.packed, entry.grouped_scale

    def put(
        self,
        dev_idx: int,
        key: tuple,
        weight: torch.Tensor,
        scale: torch.Tensor,
        meta: tuple,
        packed: torch.Tensor,
        grouped_scale: torch.Tensor,
        stream_id: int,
    ):
        size = packed.nbytes + grouped_scale.nbytes
        if size > self.max_bytes:
            return
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream(weight.device))

        def release(ref):
            with self.lock:
                banks = self.banks.get(dev_idx)
                if banks is None:
                    return
                current = banks.get(key)
                if current is not None and (
                    current.weight_ref is ref or current.scale_ref is ref
                ):
                    del banks[key]

        w_ref = weakref.ref(weight, release)
        s_ref = weakref.ref(scale, release)
        with self.lock:
            banks = self.banks[dev_idx]
            banks.pop(key, None)
            self._trim(banks, size)
            banks[key] = _CachedWeightBank(
                w_ref, s_ref, meta, packed, grouped_scale, stream_id, ready, size
            )


_WEIGHT_CACHE = _WeightCache()


class _ScaleSafetyCache:
    """Bounded weakref-keyed cache of FP16 scale-range safety flags (0 NPU bytes)."""

    def __init__(self, max_entries: int = 64):
        self.entries = OrderedDict()
        self.lock = RLock()
        self.max_entries = max_entries

    def get(self, key: int, scale, meta: tuple):
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None and entry[0]() is scale and entry[1] == meta:
                self.entries.move_to_end(key)
                return entry[2]
            self.entries.pop(key, None)
            return None

    def put(self, key: int, scale, meta: tuple, safe: bool):
        def release(ref):
            with self.lock:
                cur = self.entries.get(key)
                if cur is not None and cur[0] is ref:
                    del self.entries[key]

        s_ref = weakref.ref(scale, release)
        with self.lock:
            self.entries.pop(key, None)
            while len(self.entries) >= self.max_entries:
                self.entries.popitem(last=False)
            self.entries[key] = (s_ref, meta, safe)


_SCALE_SAFETY_CACHE = _ScaleSafetyCache()


@triton.jit(do_not_specialize=["N"])
def check_fp16_scale_safe_kernel(S, Flag, N):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    CHUNK: tl.constexpr = 2048
    offs = tl.arange(0, CHUNK)
    bad = tl.full((), 0, tl.int32)
    for base in range(pid * CHUNK, N, nprogs * CHUNK):
        idx = base + offs
        mask = idx < N
        v = tl.load(S + idx, mask, other=0.0).to(tl.float32)
        av = tl.abs(v)
        is_bad = mask & ((v != v) | (av > 4.0) | ((av > 0.0) & (av < 1e-4)))
        bad = bad | (tl.sum(is_bad.to(tl.int32)) > 0).to(tl.int32)
    tl.store(Flag + pid, bad)


def is_fp16_scale_safe(scale):
    """Return cached FP16 scale-range safety flag with zero steady-state host sync."""
    if (
        "_SCALE_SAFETY_CACHE" not in globals()
        or scale.dtype != torch.bfloat16
        or scale.is_inference()
    ):
        return False
    try:
        s_version = scale._version
    except RuntimeError:
        return False
    key = id(scale)
    meta = (s_version, scale.data_ptr(), tuple(scale.shape), scale.dtype)
    cached = _SCALE_SAFETY_CACHE.get(key, scale, meta)
    if cached is not None:
        return cached
    n = scale.numel()
    if n == 0:
        safe = True
    else:
        grid = min(triton.cdiv(n, 2048), get_device_core_counts(scale.device)[1])
        flag = torch.empty((grid,), device=scale.device, dtype=torch.int32)
        check_fp16_scale_safe_kernel[(grid,)](
            scale, flag, n, num_warps=1, **no_auto_blockify_kwargs()
        )
        safe = all(v == 0 for v in flag.tolist())
    _SCALE_SAFETY_CACHE.put(key, scale, meta, safe)
    return safe


def prepare_weights(
    weight: torch.Tensor,
    scale: torch.Tensor,
    bits: int = 4,
    k_major: bool = False,
    scale_dtype: Optional[torch.dtype] = None,
):
    """Repack integer weights and group scales with bounded per-device LRU caching."""
    out_scale_dtype = scale.dtype if scale_dtype is None else scale_dtype
    cacheable = not (weight.is_inference() or scale.is_inference())
    if cacheable:
        try:
            w_version = weight._version
            s_version = scale._version
        except RuntimeError:
            cacheable = False
            w_version = s_version = None
    else:
        w_version = s_version = None
    dev_idx = resolve_device_index(weight.device)
    stream_id = torch.npu.current_stream(weight.device).npu_stream
    key = (bits, k_major, out_scale_dtype, id(weight), id(scale))
    meta = (
        bits,
        k_major,
        out_scale_dtype,
        w_version,
        s_version,
        weight.data_ptr(),
        scale.data_ptr(),
        tuple(weight.shape),
        tuple(scale.shape),
        weight.dtype,
        scale.dtype,
    )
    if cacheable:
        hit = _WEIGHT_CACHE.get(dev_idx, key, weight, scale, meta, stream_id)
        if hit is not None:
            return hit

    expert_count, output_features, packed_k = weight.shape
    hidden_size = packed_k * (8 // bits)
    group_count = hidden_size // GROUP_SIZE
    packed_group = GROUP_SIZE // (8 // bits)
    tile_n = 32
    packed_shape = (
        (expert_count, group_count, output_features // 256, 128, 256)
        if k_major
        else (expert_count, group_count, output_features, packed_group)
    )
    packed = torch.empty(
        packed_shape,
        device=weight.device,
        dtype=torch.int8 if k_major else torch.uint8,
    )
    grouped_scale = torch.empty(
        (expert_count, group_count, output_features),
        device=scale.device,
        dtype=out_scale_dtype,
    )
    tasks = expert_count * group_count * triton.cdiv(output_features, tile_n)
    prepare_packed_kernel[(min(tasks, 1024),)](
        weight,
        scale,
        packed,
        grouped_scale,
        output_features,
        hidden_size,
        tile_n,
        tasks,
        bits,
        k_major,
        **no_auto_blockify_kwargs(),
    )
    if cacheable:
        _WEIGHT_CACHE.put(
            dev_idx, key, weight, scale, meta, packed, grouped_scale, stream_id
        )
    return packed, grouped_scale


try:
    if dialect is None:
        raise ImportError("tle.raw.dialect unavailable")

    @dialect(
        name="cann",
        file="marlin_raw_ops.cpp",
        extern_func_name="marlin_decode_64x256_v5",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        extra_buffers=(tl.float32, 16768),
    )
    def marlin_decode_64x256_v5(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_raw_ops.cpp",
        extern_func_name="marlin_decode_nmajor_s8_v3",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        extra_buffers=(tl.float32, 8576),
    )
    def marlin_decode_nmajor_s8_v3(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_raw_ops.cpp",
        extern_func_name="marlin_combine_bf16_v3",
        pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
    )
    def marlin_combine_bf16_v3(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_raw_ops.cpp",
        extern_func_name="marlin_count_routes_v1",
        pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
    )
    def marlin_count_routes_v1(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_raw_ops.cpp",
        extern_func_name="marlin_scatter_seg_v1",
        pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
    )
    def marlin_scatter_seg_v1(*args, **kwargs): ...

except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
    marlin_decode_64x256_v5 = None
    marlin_decode_nmajor_s8_v3 = None
    marlin_combine_bf16_v3 = None
    marlin_count_routes_v1 = None
    marlin_scatter_seg_v1 = None


@lru_cache(maxsize=1)
def supports_raw_decode():
    if (
        marlin_decode_64x256_v5 is None
        or marlin_decode_nmajor_s8_v3 is None
        or marlin_combine_bf16_v3 is None
        or marlin_count_routes_v1 is None
        or marlin_scatter_seg_v1 is None
        or tle is None
        or tle_raw is None
    ):
        return False
    try:
        if is_tle_supported is not None and not is_tle_supported(
            ("scope", "dsa.alloc", "dsa.subview", "dsa.to_buffer", "dsa.to_tensor")
        ):
            return False
        if (
            not callable(tle_raw.call)
            or not has_triton_tle_attrs(("raw.call",))
            or marlin_decode_64x256_v5.extra_buffers != (tl.float32, 16768)
            or marlin_decode_nmajor_s8_v3.extra_buffers != (tl.float32, 8576)
        ):
            return False
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False
    if not (Path(__file__).with_name("marlin_raw_ops.cpp")).is_file():
        return False
    ccec = os.environ.get("CCEC")
    if not ccec or not Path(ccec).is_file():
        ccec = shutil.which("ccec")
    if not ccec:
        directory = os.environ.get("TRITON_NPU_COMPILER_PATH")
        if not directory or not (Path(directory) / "ccec").is_file():
            return False
        ccec = Path(directory) / "ccec"
    linker = os.environ.get("LLVM_LINK")
    return bool(
        (linker and Path(linker).is_file())
        or Path(ccec).resolve().with_name("llvm-link").is_file()
        or shutil.which("llvm-link")
    )


@triton.jit
def decode_64x256(codes, scale):
    result = tle.dsa.to_tensor(
        tle.dsa.alloc([16384], tl.bfloat16, mem_addr_space=tle.dsa.ascend.UB)
    )
    return tle_raw.call(
        marlin_decode_64x256_v5, [codes, scale, result], output_indices=[2]
    )


@triton.jit
def decode_nmajor_s8(codes, scale, RB: tl.constexpr):
    result = tle.dsa.to_tensor(
        tle.dsa.alloc([RB * 128], tl.bfloat16, mem_addr_space=tle.dsa.ascend.UB)
    )
    out = tle_raw.call(
        marlin_decode_nmajor_s8_v3, [codes, scale, result], output_indices=[2]
    )
    return tl.reshape(out, (RB, 128))


@triton.jit
def raw_combine_rows(
    A,
    P,
    Inv,
    O,
    start_m,
    end_m,
    K,
    OUTPUT_STRIDE,
    T: tl.constexpr,
    HAS_INV: tl.constexpr,
    P_DTYPE: tl.constexpr,
):
    tl.static_assert(A.dtype.element_ty == tl.bfloat16)
    scratch_ub = tle.dsa.alloc(
        (64, 512),
        dtype=tl.float32,
        mem_addr_space=tle.dsa.ascend.UB,
    )
    head_sub = tle.dsa.subview(scratch_ub, [0, 0], [1, 16], [1, 1])
    tle.dsa.to_buffer(tl.zeros((1, 16), dtype=tl.float32), bind_buffer=head_sub)
    scratch = tle.dsa.to_tensor(scratch_ub)

    a_bp = tl.make_block_ptr(A, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    p_bp = tl.make_block_ptr(P, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    inv_bp = tl.make_block_ptr(Inv, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    o_bp = tl.make_block_ptr(O, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    args = [
        a_bp,
        p_bp,
        inv_bp,
        o_bp,
        tl.full((), 0, tl.int64) + start_m,
        tl.full((), 0, tl.int64) + end_m,
        tl.full((), 0, tl.int64) + K,
        tl.full((), 0, tl.int64) + OUTPUT_STRIDE,
        tl.full((), T, tl.int64),
        tl.full((), 1 if HAS_INV else 0, tl.int64),
        tl.full((), P_DTYPE, tl.int64),
        scratch,
    ]
    tle_raw.call(marlin_combine_bf16_v3, args, output_indices=[])


@triton.jit
def alloc_route_count_scratch():
    scratch_ub = tle.dsa.alloc(
        (40, 64),
        dtype=tl.int32,
        mem_addr_space=tle.dsa.ascend.UB,
    )
    head_sub = tle.dsa.subview(scratch_ub, [0, 0], [1, 16], [1, 1])
    tle.dsa.to_buffer(tl.zeros((1, 16), dtype=tl.int32), bind_buffer=head_sub)
    return tle.dsa.to_tensor(scratch_ub)


@triton.jit
def raw_count_routes(
    IDs,
    ChunkCounts,
    Inv,
    Offsets,
    chunk,
    R,
    E,
    BLOCK_B,
    BM,
    IS_I64,
    WRITE_OFFSETS,
    scratch,
):
    ids_bp = tl.make_block_ptr(IDs, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    cc_bp = tl.make_block_ptr(
        ChunkCounts, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0)
    )
    inv_bp = tl.make_block_ptr(Inv, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    off_bp = tl.make_block_ptr(Offsets, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    tle_raw.call(
        marlin_count_routes_v1,
        [
            ids_bp,
            cc_bp,
            inv_bp,
            off_bp,
            tl.full((), 0, tl.int64) + chunk,
            tl.full((), 0, tl.int64) + R,
            tl.full((), 0, tl.int64) + E,
            tl.full((), 0, tl.int64) + BLOCK_B,
            tl.full((), 0, tl.int64) + BM,
            tl.full((), 0, tl.int64) + IS_I64,
            tl.full((), 0, tl.int64) + WRITE_OFFSETS,
            scratch,
        ],
        output_indices=[],
    )


@triton.jit
def raw_scatter_seg(X, Inv, Out, start_m, end_m, seg_start, seg_rows, K, TopK):
    scratch_ub = tle.dsa.alloc(
        (64, 128),
        dtype=tl.float32,
        mem_addr_space=tle.dsa.ascend.UB,
    )
    head_sub = tle.dsa.subview(scratch_ub, [0, 0], [1, 16], [1, 1])
    tle.dsa.to_buffer(tl.zeros((1, 16), dtype=tl.float32), bind_buffer=head_sub)
    scratch = tle.dsa.to_tensor(scratch_ub)

    x_bp = tl.make_block_ptr(X, (1 << 40, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    inv_bp = tl.make_block_ptr(Inv, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    o_bp = tl.make_block_ptr(Out, (1 << 40, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    tle_raw.call(
        marlin_scatter_seg_v1,
        [
            x_bp,
            inv_bp,
            o_bp,
            tl.full((), 0, tl.int64) + start_m,
            tl.full((), 0, tl.int64) + end_m,
            tl.full((), 0, tl.int64) + seg_start,
            tl.full((), 0, tl.int64) + seg_rows,
            tl.full((), 0, tl.int64) + K,
            tl.full((), 0, tl.int64) + TopK,
            scratch,
        ],
        output_indices=[],
    )


@triton.jit
def load_weight_tile(
    Q,
    S,
    expert,
    col,
    kb,
    N: tl.constexpr,
    K: tl.constexpr,
    RB: tl.constexpr,
    BITS: tl.constexpr,
    RAW_DECODE: tl.constexpr = False,
):
    group_bytes: tl.constexpr = 128 // (8 // BITS)
    groups: tl.constexpr = K // 128
    base = (expert.to(tl.int64) * groups + kb) * N + col
    if Q.dtype.element_ty == tl.int8:
        # The remaining narrow tiles still use N-by-K scratch.
        tl.static_assert(BITS == 8 and N % 256 == 0 and 256 % RB == 0)
        row = tl.arange(0, RB)
        k = tl.arange(0, 128)
        bank = Q + (base - col % 256) * 128 + col % 256
        codes = tl.load(bank + k[:, None] * 256 + row[None, :])
        scale = tl.load(S + base + row).to(tl.float32)
        decoded = (codes.to(tl.float32) * scale[None, :]).to(tl.bfloat16)
        return tl.trans(decoded)
    if (
        RAW_DECODE
        and BITS == 8
        and S.dtype.element_ty == tl.bfloat16
        and (RB & (RB - 1)) == 0
        and RB <= 128
    ):
        q = tl.load(Q + base * group_bytes + tl.arange(0, RB * group_bytes))
        scales = tl.load(S + base + tl.arange(0, RB)).to(tl.float32)
        return decode_nmajor_s8(q, scales, RB)
    if BITS == 8 and (
        (S.dtype.element_ty == tl.float16 and RB == 256)
        or (S.dtype.element_ty == tl.bfloat16 and (RB & (RB - 1)) == 0)
    ):
        # Keep the expert-bank base separate from the 2-D DMA tile.
        rows = tl.arange(0, RB)
        columns = tl.arange(0, 128)
        packed = tl.load(Q + base * 128 + rows[:, None] * 128 + columns[None, :])
        scale = tl.load(S + base + rows)
        signed = packed.to(tl.int8, bitcast=True)
        if S.dtype.element_ty == tl.bfloat16:
            return (signed.to(tl.float32) * scale[:, None].to(tl.float32)).to(
                tl.bfloat16
            )
        else:
            return signed.to(tl.float16) * scale[:, None]
    elif RB & (RB - 1):
        tl.static_assert(BITS == 8)
        p = tl.make_block_ptr(
            Q + base * 128, (RB, 128), (128, 1), (0, 0), (RB, 128), (1, 0)
        )
        sp = tl.make_block_ptr(S + base, (RB, 1), (1, 1), (0, 0), (RB, 1), (1, 0))
        codes = tl.load(p).to(tl.int8, bitcast=True)
        scale = tl.load(sp)
        if S.dtype.element_ty == tl.bfloat16:
            return (codes.to(tl.float32) * scale.to(tl.float32)).to(tl.bfloat16)
        else:
            return codes.to(tl.float16) * scale
    q = tl.load(Q + base * group_bytes + tl.arange(0, RB * group_bytes))
    scales = tl.load(S + base + tl.arange(0, RB))
    if BITS == 4:
        h = tl.full((RB * 128,), 0, tl.float16)
        h = tle_raw.call("ascend_cast_int4_to_fp16", q, 0, RB * 128, out=h)
    else:
        h = q.to(tl.int8, bitcast=True).to(tl.float16)
    values_h = tl.reshape(h, (RB, 128))
    if scales.dtype == tl.float16:
        result = values_h * tl.reshape(scales, (RB, 1))
    else:
        result = (values_h.to(tl.float32) * scales.to(tl.float32)[:, None]).to(
            tl.bfloat16
        )
    return result


@triton.jit
def sync_ring_wait(SRC: tl.constexpr, DST: tl.constexpr, FLAG: tl.constexpr):
    if SRC == "vector":
        tle.dsa.ascend.sync_block_wait(
            SRC,
            DST,
            FLAG,
            sender_pipe=tle.dsa.ascend.PIPE.PIPE_MTE3,
            receiver_pipe=tle.dsa.ascend.PIPE.PIPE_MTE2,
        )
    else:
        tle.dsa.ascend.sync_block_wait(
            SRC,
            DST,
            FLAG,
            sender_pipe=tle.dsa.ascend.PIPE.PIPE_MTE2,
            receiver_pipe=tle.dsa.ascend.PIPE.PIPE_MTE3,
        )


@triton.jit
def decode_panel_k_rows(
    Q,
    S,
    Dest,
    expert,
    col,
    sub,
    kb,
    PITCH: tl.constexpr,
    K: tl.constexpr,
    FULL_PANEL: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
):
    # Each subcore writes full N256 rows of the same K128 panel.
    # Fused gate and up occupy different banks at the same in-bank offset.
    tl.static_assert(GATE_STRIDE % 512 == 0)
    first = col - sub * (GATE_STRIDE if GATE_STRIDE else 128)
    base = (expert.to(tl.int64) * (K // 128) + kb) * PITCH + first
    bank = Q + (base - first % 256) * 128 + first % 256
    n = tl.arange(0, 256)
    if GATE_STRIDE == 0:
        lanes = tl.arange(0, 16384)
        codes = tl.load(bank + sub * 16384 + lanes)
        scale = tl.load(S + base + n).to(tl.float32)
        value = decode_64x256(codes, scale)
        if not FULL_PANEL and kb >= 2:
            sync_ring_wait("cube", "vector", 4)
        tl.store(Dest + sub * 16384 + lanes, value)
    else:
        qcol = n % 128 + (n // 128) * (GATE_STRIDE * 128)
        scol = n % 128 + (n // 128) * GATE_STRIDE
        scale = tl.load(S + base + scol).to(tl.float32)
        for strip in tl.static_range(2):
            k = sub * 64 + strip * 32 + tl.arange(0, 32)
            codes = tl.load(bank + k[:, None] * 256 + qcol[None, :])
            value = (codes.to(tl.float32) * scale[None, :]).to(Dest.dtype.element_ty)
            if not FULL_PANEL and strip == 0 and kb >= 2:
                sync_ring_wait("cube", "vector", 4)
            tl.store(Dest + k[:, None] * 256 + n[None, :], value)


@triton.jit
def sync_ring_set(SRC: tl.constexpr, DST: tl.constexpr, FLAG: tl.constexpr):
    if SRC == "vector":
        tle.dsa.ascend.sync_block_set(
            SRC,
            DST,
            FLAG,
            sender_pipe=tle.dsa.ascend.PIPE.PIPE_MTE3,
            receiver_pipe=tle.dsa.ascend.PIPE.PIPE_MTE2,
        )
    else:
        tle.dsa.ascend.sync_block_set(
            SRC,
            DST,
            FLAG,
            sender_pipe=tle.dsa.ascend.PIPE.PIPE_MTE2,
            receiver_pipe=tle.dsa.ascend.PIPE.PIPE_MTE3,
        )


@triton.jit
def copy_decode_input(Source, Dest, row, COLS: tl.constexpr):
    ptr = tl.make_block_ptr(
        Source + row * COLS, (128, COLS), (COLS, 1), (0, 0), (128, COLS), (1, 0)
    )
    tle.dsa.copy(ptr, Dest, [128, COLS])


@triton.jit
def decode_ub_tile(q, s):
    signed = tle.dsa.to_tensor(q, writable=False).to(tl.int8, bitcast=True)
    scale = tle.dsa.to_tensor(s, writable=False)
    return signed.to(tl.float16) * scale


@triton.jit
def prefetch_weight_groups(
    Q,
    S,
    Work,
    expert,
    col,
    pid,
    sub,
    iteration,
    N: tl.constexpr,
    K: tl.constexpr,
    groups=None,
):
    if groups is None:
        groups = K // 128
    q0 = tle.dsa.alloc((128, 128), tl.uint8, tle.dsa.ascend.UB)
    q1 = tle.dsa.alloc((128, 128), tl.uint8, tle.dsa.ascend.UB)
    s0 = tle.dsa.alloc((128, 1), tl.float16, tle.dsa.ascend.UB)
    s1 = tle.dsa.alloc((128, 1), tl.float16, tle.dsa.ascend.UB)
    # Prefetch the next half tile while converting the current signed INT8 rows.
    first = expert.to(tl.int64) * (K // 128) * N + col + sub * 256
    ix = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    copy_decode_input(Q, q0, first, 128)
    copy_decode_input(S, s0, first, 1)
    for kb in range(groups):
        row = first + kb * N
        copy_decode_input(Q, q1, row + 128, 128)
        copy_decode_input(S, s1, row + 128, 1)
        h0 = decode_ub_tile(q0, s0)
        if iteration >= 4:
            sync_ring_wait("cube", "vector", 3)
        dest = Work + ((pid * 4 + (iteration & 3)) * 512 + sub * 256) * 128
        tl.store(dest + ix, h0)
        if kb + 1 < groups:
            copy_decode_input(Q, q0, row + N, 128)
            copy_decode_input(S, s0, row + N, 1)
        h1 = decode_ub_tile(q1, s1)
        tl.store(dest + 128 * 128 + ix, h1)
        sync_ring_set("vector", "cube", 2)
        iteration += 1
    return iteration


# Stagger wide FP16 workspaces by one 4 KiB page per Cube/Vector pair.
CORE_WORKSPACE_PADDING = 2048  # FP16 elements


@triton.jit
def silu_mul(gate, up):
    return tl.sigmoid(gate) * gate * up


@triton.jit
def streaming_weight_pointer(Q, OFFSET):
    # The alias reads the same packed bytes without displacing the decoded tiles in L2.
    return (Q.to(tl.uint64) + (tl.full((), 0, tl.uint64) + OFFSET)).to(Q.dtype)


@triton.jit
def load_a_tile(
    A,
    row,
    k_offset,
    K: tl.constexpr,
    BM: tl.constexpr,
    RowEnd=None,
    USE_BLOCK_PTR: tl.constexpr = False,
    RESIDENT: tl.constexpr = False,
):
    if RESIDENT:
        a = tle.dsa.extract_slice(A, [row, k_offset], [BM, 128], [1, 1])
    elif USE_BLOCK_PTR and RowEnd is not None:
        ptr = tl.make_block_ptr(
            A + row * K, (RowEnd - row, K), (K, 1), (0, k_offset), (BM, 128), (1, 0)
        )
        a = tl.load(ptr, boundary_check=(0,), padding_option="zero")
    elif USE_BLOCK_PTR:
        a = tl.load(
            tl.make_block_ptr(
                A + row * K, (BM, K), (K, 1), (0, k_offset), (BM, 128), (1, 0)
            )
        )
    else:
        mi = tl.arange(0, BM)
        ki = tl.arange(0, 128)
        ptr = A + (row + mi[:, None]) * K + k_offset + ki[None, :]
        if RowEnd is None:
            a = tl.load(ptr)
        else:
            a = tl.load(ptr, (row + mi[:, None]) < RowEnd, other=0)
    return a


@triton.jit
def load_cube_weight_stage(
    Work,
    pid,
    iteration,
    BN: tl.constexpr,
    PANEL_N: tl.constexpr = 0,
    STREAM_FIRST: tl.constexpr = False,
    STAGE_N: tl.constexpr = 0,
    K_MAJOR: tl.constexpr = False,
):
    ni = tl.arange(0, triton.next_power_of_2(BN))
    ki = tl.arange(0, 128)
    if K_MAJOR and not PANEL_N:
        tl.static_assert((BN == 512 or BN == 256) and PANEL_N == 0 and STAGE_N == 0)
        sync_ring_wait("vector", "cube", 2)
        stage = Work + (pid * 4 + (iteration & 3)) * 128 * BN
        b = tl.load(stage + ki[:, None] * BN + ni[None, :])
        sync_ring_set("cube", "vector", 3)
    elif PANEL_N:
        if STREAM_FIRST:
            sync_ring_wait("vector", "cube", 2)
        if K_MAJOR:
            tl.static_assert(BN == PANEL_N and BN == 256)
            b = tl.load(
                Work + iteration * PANEL_N * 128 + ki[:, None] * PANEL_N + ni[None, :]
            )
        elif BN & (BN - 1):
            ptr = tl.make_block_ptr(
                Work + iteration * PANEL_N * 128,
                (BN, 128),
                (128, 1),
                (0, 0),
                (BN, 128),
                (1, 0),
            )
            b = tl.trans(tl.load(ptr))
        else:
            b = tl.load(
                Work + iteration * PANEL_N * 128 + ni[None, :] * 128 + ki[:, None]
            )
        if STREAM_FIRST:
            sync_ring_set("cube", "vector", 4)
    else:
        EFF_STAGE_N: tl.constexpr = STAGE_N if STAGE_N > 0 else BN
        STAGES: tl.constexpr = (
            2
            if STAGE_N > 0
            else (4 if Work.dtype.element_ty == tl.float16 and BN == 512 else 2)
        )
        tl.static_assert((STAGES & (STAGES - 1)) == 0)
        sync_ring_wait("vector", "cube", 2)
        b = tl.load(
            Work
            + (pid * STAGES + (iteration & (STAGES - 1))) * EFF_STAGE_N * 128
            + ni[None, :] * 128
            + ki[:, None]
        )
        sync_ring_set("cube", "vector", 3)
    return b


@triton.jit
def dot_weight_pairs(
    a_all,
    Work,
    pid,
    iteration,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PANEL_N: tl.constexpr = 0,
    STREAM_FIRST: tl.constexpr = False,
    acc=None,
    row=None,
    RowEnd=None,
    USE_BLOCK_PTR: tl.constexpr = False,
    STAGE_N: tl.constexpr = 0,
    K_MAJOR: tl.constexpr = False,
):
    RESIDENT: tl.constexpr = row is None
    if RESIDENT:
        row = pid * 0
    if acc is None:
        acc = tl.full((BM, BN), 0, tl.float32)
    for pair in range(K // 256):
        # Fetch both K128 operands before the dependent pair of matrix multiplies.
        left = ()
        right = ()
        for half in tl.static_range(2):
            left += (
                load_a_tile(
                    a_all,
                    row,
                    pair * 256 + half * 128,
                    K,
                    BM,
                    RowEnd,
                    USE_BLOCK_PTR,
                    RESIDENT,
                ),
            )
            right += (
                load_cube_weight_stage(
                    Work,
                    pid,
                    iteration + half,
                    BN,
                    PANEL_N,
                    STREAM_FIRST,
                    STAGE_N,
                    K_MAJOR,
                ),
            )
        for half in tl.static_range(2):
            if (PANEL_N or K_MAJOR) and BM >= 96:
                # Only mark A: annotating the transposed B result keeps a dead
                # vtranspose alive on CANN 9.2+, causing CVPipelining to split
                # the Cube K-loop and drop explicit sync_block barriers.
                al.compile_hint(left[half], "dot_pad_only_k")
            acc = tl.dot(left[half], right[half], acc)
        iteration += 2
    if K % 256:
        a0 = load_a_tile(a_all, row, K - 128, K, BM, RowEnd, USE_BLOCK_PTR, RESIDENT)
        b0 = load_cube_weight_stage(
            Work, pid, iteration, BN, PANEL_N, STREAM_FIRST, STAGE_N, K_MAJOR
        )
        if (PANEL_N or K_MAJOR) and BM >= 96:
            al.compile_hint(a0, "dot_pad_only_k")
        acc = tl.dot(a0, b0, acc)
        iteration += 1
    return acc, iteration


@triton.jit
def dot_weight_pairs_contig512(
    a_all,
    Work,
    pid,
    iteration,
    K: tl.constexpr,
    BM: tl.constexpr,
    row=None,
    RowEnd=None,
    USE_BLOCK_PTR: tl.constexpr = False,
    acc_l=None,
    acc_r=None,
):
    RESIDENT: tl.constexpr = row is None
    if RESIDENT:
        row = pid * 0
    ki = tl.arange(0, 128)
    ni256 = tl.arange(0, 256)
    if acc_l is None:
        acc_l = tl.full((BM, 256), 0, tl.float32)
    if acc_r is None:
        acc_r = tl.full((BM, 256), 0, tl.float32)
    for pair in range(K // 256):
        a0 = load_a_tile(a_all, row, pair * 256, K, BM, RowEnd, USE_BLOCK_PTR, RESIDENT)
        sync_ring_wait("vector", "cube", 2)
        s0 = Work + (pid * 4 + (iteration & 3)) * 128 * 512
        b0_l = tl.load(s0 + ki[:, None] * 256 + ni256[None, :])
        b0_r = tl.load(s0 + 32768 + ki[:, None] * 256 + ni256[None, :])
        sync_ring_set("cube", "vector", 3)

        a1 = load_a_tile(
            a_all, row, pair * 256 + 128, K, BM, RowEnd, USE_BLOCK_PTR, RESIDENT
        )
        sync_ring_wait("vector", "cube", 2)
        s1 = Work + (pid * 4 + ((iteration + 1) & 3)) * 128 * 512
        b1_l = tl.load(s1 + ki[:, None] * 256 + ni256[None, :])
        b1_r = tl.load(s1 + 32768 + ki[:, None] * 256 + ni256[None, :])
        sync_ring_set("cube", "vector", 3)

        acc_l = tl.dot(a0, b0_l, acc_l)
        acc_r = tl.dot(a0, b0_r, acc_r)
        acc_l = tl.dot(a1, b1_l, acc_l)
        acc_r = tl.dot(a1, b1_r, acc_r)
        iteration += 2
    if K % 256:
        a0 = load_a_tile(a_all, row, K - 128, K, BM, RowEnd, USE_BLOCK_PTR, RESIDENT)
        sync_ring_wait("vector", "cube", 2)
        s0 = Work + (pid * 4 + (iteration & 3)) * 128 * 512
        b0_l = tl.load(s0 + ki[:, None] * 256 + ni256[None, :])
        b0_r = tl.load(s0 + 32768 + ki[:, None] * 256 + ni256[None, :])
        sync_ring_set("cube", "vector", 3)
        acc_l = tl.dot(a0, b0_l, acc_l)
        acc_r = tl.dot(a0, b0_r, acc_r)
        iteration += 1
    return acc_l, acc_r, iteration


@triton.jit
def cube_tile(
    A,
    Work,
    Output,
    row,
    col,
    pid,
    iteration,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    RowEnd=None,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    mi = tl.arange(0, BM)
    if K_MAJOR and BN == 512 and CONTIG_BN512:
        ki = tl.arange(0, 128)
        ni256 = tl.arange(0, 256)
        acc_l = tl.full((BM, 256), 0, tl.float32)
        acc_r = tl.full((BM, 256), 0, tl.float32)
        for kb in range(K // 128):
            a = load_a_tile(A, row, kb * 128, K, BM, RowEnd)
            sync_ring_wait("vector", "cube", 2)
            stage = Work + (pid * 4 + (iteration & 3)) * 128 * 512
            b_l = tl.load(stage + ki[:, None] * 256 + ni256[None, :])
            b_r = tl.load(stage + 32768 + ki[:, None] * 256 + ni256[None, :])
            sync_ring_set("cube", "vector", 3)
            acc_l = tl.dot(a, b_l, acc_l)
            acc_r = tl.dot(a, b_r, acc_r)
            iteration += 1
        tl.store(
            Output + (row + mi[:, None]) * N + col + ni256[None, :],
            acc_l.to(Output.dtype.element_ty),
        )
        tl.store(
            Output + (row + mi[:, None]) * N + col + 256 + ni256[None, :],
            acc_r.to(Output.dtype.element_ty),
        )
        return iteration
    ni = tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for kb in range(K // 128):
        a = load_a_tile(A, row, kb * 128, K, BM, RowEnd)
        b = load_cube_weight_stage(Work, pid, iteration, BN, K_MAJOR=K_MAJOR)
        acc = tl.dot(a, b, acc)
        iteration += 1
    tl.store(
        Output + (row + mi[:, None]) * N + col + ni[None, :],
        acc.to(Output.dtype.element_ty),
    )
    return iteration


@triton.jit
def cube_tile_pair(
    A,
    Work,
    Output,
    row,
    col,
    pid,
    iteration,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    RowEnd=None,
    PANEL_N: tl.constexpr = 0,
    STREAM_FIRST: tl.constexpr = False,
    STAGE_N: tl.constexpr = 0,
    USE_BLOCK_PTR: tl.constexpr = False,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    mi = tl.arange(0, triton.next_power_of_2(BM))
    if K_MAJOR and BN == 512 and CONTIG_BN512 and not PANEL_N and not STAGE_N:
        acc_l, acc_r, iteration = dot_weight_pairs_contig512(
            A,
            Work,
            pid,
            iteration,
            K,
            BM,
            row=row,
            RowEnd=RowEnd,
            USE_BLOCK_PTR=USE_BLOCK_PTR,
        )
        ni256 = tl.arange(0, 256)
        if USE_BLOCK_PTR and RowEnd is not None:
            cp_l = tl.make_block_ptr(
                Output + row * N + col,
                (RowEnd - row, 256),
                (N, 1),
                (0, 0),
                (BM, 256),
                (1, 0),
            )
            cp_r = tl.make_block_ptr(
                Output + row * N + col + 256,
                (RowEnd - row, 256),
                (N, 1),
                (0, 0),
                (BM, 256),
                (1, 0),
            )
            tl.store(cp_l, acc_l.to(Output.dtype.element_ty), boundary_check=(0,))
            tl.store(cp_r, acc_r.to(Output.dtype.element_ty), boundary_check=(0,))
        elif USE_BLOCK_PTR:
            cp_l = tl.make_block_ptr(
                Output + row * N + col, (BM, 256), (N, 1), (0, 0), (BM, 256), (1, 0)
            )
            cp_r = tl.make_block_ptr(
                Output + row * N + col + 256,
                (BM, 256),
                (N, 1),
                (0, 0),
                (BM, 256),
                (1, 0),
            )
            tl.store(cp_l, acc_l.to(Output.dtype.element_ty))
            tl.store(cp_r, acc_r.to(Output.dtype.element_ty))
        else:
            tl.store(
                Output + (row + mi[:, None]) * N + col + ni256[None, :],
                acc_l.to(Output.dtype.element_ty),
            )
            tl.store(
                Output + (row + mi[:, None]) * N + col + 256 + ni256[None, :],
                acc_r.to(Output.dtype.element_ty),
            )
        return iteration
    ni = tl.arange(0, triton.next_power_of_2(BN))
    RESIDENT: tl.constexpr = (
        not USE_BLOCK_PTR
        and K == 4096
        and (
            (BN == 512 and (BM == 32 or (BM == 16 and RowEnd is not None)))
            or (PANEL_N > 0 and BN == 256 and (BM == 16 or BM == 32))
        )
        and (A.dtype.element_ty == tl.float16)
    )
    if RESIDENT:
        all_k = tl.arange(0, K)
        if RowEnd is None:
            a_all = tl.load(A + (row + mi[:, None]) * K + all_k[None, :])
        else:
            a_all = tl.load(
                A + (row + mi[:, None]) * K + all_k[None, :],
                row + mi[:, None] < RowEnd,
                other=0,
            )
        acc, iteration = dot_weight_pairs(
            a_all, Work, pid, iteration, K, BM, BN, PANEL_N, STREAM_FIRST
        )
    elif (
        A.dtype.element_ty == tl.float16
        and BM == 64
        and BN == 512
        and not PANEL_N
        and not STAGE_N
        and K % 1024 == 0
        and N % 1024 == 0
    ):
        acc = tl.full((BM, BN), 0, tl.float32)
        for slab in range(K // 1024):
            kk = slab * 1024 + tl.arange(0, 1024)
            ptr = A + (row + mi[:, None]) * K + kk[None, :]
            if RowEnd is None:
                a_slab = tl.load(ptr)
            else:
                a_slab = tl.load(ptr, row + mi[:, None] < RowEnd, other=0)
            acc, iteration = dot_weight_pairs(
                a_slab, Work, pid, iteration, 1024, BM, BN, acc=acc
            )
    else:
        acc, iteration = dot_weight_pairs(
            A,
            Work,
            pid,
            iteration,
            K,
            BM,
            BN,
            PANEL_N,
            STREAM_FIRST,
            row=row,
            RowEnd=RowEnd,
            USE_BLOCK_PTR=USE_BLOCK_PTR,
            STAGE_N=STAGE_N,
            K_MAJOR=K_MAJOR,
        )
    if USE_BLOCK_PTR and RowEnd is not None:
        cp = tl.make_block_ptr(
            Output + row * N + col, (RowEnd - row, BN), (N, 1), (0, 0), (BM, BN), (1, 0)
        )
        tl.store(cp, acc.to(Output.dtype.element_ty), boundary_check=(0,))
    elif USE_BLOCK_PTR:
        cp = tl.make_block_ptr(
            Output + row * N + col, (BM, BN), (N, 1), (0, 0), (BM, BN), (1, 0)
        )
        tl.store(cp, acc.to(Output.dtype.element_ty))
    else:
        tl.store(
            Output + (row + mi[:, None]) * N + col + ni[None, :],
            acc.to(Output.dtype.element_ty),
        )
    return iteration


@triton.jit
def direct_cube_tile_pair(
    A,
    Routes,
    Counts,
    Offsets,
    Work,
    Output,
    expert,
    row,
    col,
    pid,
    iteration,
    K: tl.constexpr,
    N: tl.constexpr,
    TopK,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    mi = tl.arange(0, BM)
    begin = tl.load(Offsets + expert)
    count = tl.load(Counts + expert)
    SLAB_K: tl.constexpr = (
        2048 if (BM >= 32 and K == 4096) else (K & -K if (K & (K - 1)) != 0 else K)
    )
    if K_MAJOR and BN == 512 and CONTIG_BN512:
        acc_l = tl.full((BM, 256), 0, tl.float32)
        acc_r = tl.full((BM, 256), 0, tl.float32)
        a_buffer = tle.dsa.alloc((BM, SLAB_K), A.dtype.element_ty, tle.dsa.ascend.L1)
        for slab in range(K // SLAB_K):
            for local_row in tl.static_range(BM):
                route_row = row + local_row - begin
                if route_row < count:
                    token = tl.load(Routes + row + local_row) // TopK
                    source = tl.make_block_ptr(
                        A + token * K + slab * SLAB_K,
                        (1, SLAB_K),
                        (SLAB_K, 1),
                        (0, 0),
                        (1, SLAB_K),
                        (1, 0),
                    )
                    destination = tle.dsa.subview(
                        a_buffer, [local_row, 0], [1, SLAB_K], [1, 1]
                    )
                    tle.dsa.copy(source, destination, [1, SLAB_K])
            a_slab = tle.dsa.to_tensor(a_buffer, writable=False)
            acc_l, acc_r, iteration = dot_weight_pairs_contig512(
                a_slab, Work, pid, iteration, SLAB_K, BM, acc_l=acc_l, acc_r=acc_r
            )
        ni256 = tl.arange(0, 256)
        tl.store(
            Output + (row + mi[:, None]) * N + col + ni256[None, :],
            acc_l.to(Output.dtype.element_ty),
        )
        tl.store(
            Output + (row + mi[:, None]) * N + col + 256 + ni256[None, :],
            acc_r.to(Output.dtype.element_ty),
        )
        return iteration
    ni = tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for slab in tl.static_range(K // SLAB_K):
        a_buffer = tle.dsa.alloc((BM, SLAB_K), A.dtype.element_ty, tle.dsa.ascend.L1)
        for local_row in tl.static_range(BM):
            route_row = row + local_row - begin
            if route_row < count:
                token = tl.load(Routes + row + local_row) // TopK
                source = tl.make_block_ptr(
                    A + token * K + slab * SLAB_K,
                    (1, SLAB_K),
                    (SLAB_K, 1),
                    (0, 0),
                    (1, SLAB_K),
                    (1, 0),
                )
                destination = tle.dsa.subview(
                    a_buffer, [local_row, 0], [1, SLAB_K], [1, 1]
                )
                tle.dsa.copy(source, destination, [1, SLAB_K])
        a_slab = tle.dsa.to_tensor(a_buffer, writable=False)
        acc, iteration = dot_weight_pairs(
            a_slab, Work, pid, iteration, SLAB_K, BM, BN, acc=acc, K_MAJOR=K_MAJOR
        )
    tl.store(
        Output + (row + mi[:, None]) * N + col + ni[None, :],
        acc.to(Output.dtype.element_ty),
    )
    return iteration


@triton.jit
def direct_cube_gemm(
    A,
    Routes,
    Counts,
    Offsets,
    Work,
    Experts,
    Output,
    PID,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TASKS,
    GRID,
    TopK,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    iteration = 0
    for task in range(PID, TASKS, GRID):
        tile_id = task // (N // BN)
        col = task % (N // BN) * BN
        expert = tl.load(Experts + tile_id)
        if expert >= 0:
            iteration = direct_cube_tile_pair(
                A,
                Routes,
                Counts,
                Offsets,
                Work,
                Output,
                expert,
                tile_id * BM,
                col,
                PID,
                iteration,
                K,
                N,
                TopK,
                BM,
                BN,
                K_MAJOR,
                CONTIG_BN512,
            )


@triton.jit
def tail_task_info(Experts, Counts, Offsets, task, N: tl.constexpr):
    tile = task // (N // 128)
    panel = task % (N // 128)
    expert = tl.load(Experts + tile)
    active = expert >= 0
    paired = False
    remaining = 0
    if active:
        begin = tl.load(Offsets + expert)
        local_tile = tile - begin // 128
        active = local_tile % 2 == 0
        if active:
            remaining = tl.load(Counts + expert) - local_tile * 128
            paired = remaining > 128
    return active, paired, expert, tile, panel, remaining


@triton.jit
def cube_adaptive_gemm(
    A,
    Work,
    Experts,
    Output,
    Counts,
    Offsets,
    PID,
    N: tl.constexpr,
    K: tl.constexpr,
    TASKS,
    GRID,
):
    iteration = 0
    for task in range(PID, TASKS, GRID):
        active, paired, expert, tile, panel, remaining = tail_task_info(
            Experts, Counts, Offsets, task, N
        )
        if active:
            if paired:
                iteration = cube_tile_pair(
                    A,
                    Work,
                    Output,
                    tile * 128,
                    panel * 128,
                    PID,
                    iteration,
                    K,
                    N,
                    256,
                    128,
                    STAGE_N=512,
                    USE_BLOCK_PTR=True,
                )
            elif remaining <= 64:
                if panel < N // 512:
                    iteration = cube_tile_pair(
                        A,
                        Work,
                        Output,
                        tile * 128,
                        panel * 512,
                        PID,
                        iteration,
                        K,
                        N,
                        64,
                        512,
                        STAGE_N=512,
                        USE_BLOCK_PTR=True,
                    )
            else:
                if panel < N // 256:
                    iteration = cube_tile_pair(
                        A,
                        Work,
                        Output,
                        tile * 128,
                        panel * 256,
                        PID,
                        iteration,
                        K,
                        N,
                        128,
                        256,
                        STAGE_N=512,
                        USE_BLOCK_PTR=True,
                    )


@triton.jit
def dequantize_k_stages(
    Q,
    S,
    Work,
    expert,
    col,
    PID,
    SUB,
    iteration,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BITS: tl.constexpr,
    STAGE_N: tl.constexpr = 0,
    groups=None,
    K_MAJOR: tl.constexpr = False,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    if K_MAJOR:
        tl.static_assert(BITS == 8 and (BN == 512 or BN == 256) and STAGE_N == 0)
        columns = tl.arange(0, 256)
        lanes = tl.arange(0, 16384)
        if groups is None:
            groups = K // 128
        if BN == 512:
            q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
            q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
            s_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
            first = expert.to(tl.int64) * (K // 128) * N + col + SUB * 256
            if not CONTIG_BN512:
                rows = tl.arange(0, 64)
                scratch = rows[:, None] * BN + columns[None, :]
            if groups > 0:
                tle.dsa.copy(Q + first * 128 + lanes, q0_ub, [16384])
                tle.dsa.copy(S + first + columns, s_ub, [256])
            for kb in range(groups):
                group = first + kb * N
                block = Q + group * 128
                # Prefetch the second K64 half while scaling and decoding the first.
                tle.dsa.copy(block + 16384 + lanes, q1_ub, [16384])
                scale = tle.dsa.to_tensor(s_ub, writable=False).to(tl.float32)
                y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), scale)
                if iteration >= 4:
                    sync_ring_wait("cube", "vector", 3)
                if CONTIG_BN512:
                    stage = Work + (PID * 4 + (iteration & 3)) * 128 * BN + SUB * 32768
                    tl.store(stage + lanes, y0)
                else:
                    stage = Work + (PID * 4 + (iteration & 3)) * 128 * BN + SUB * 256
                    tl.store(stage + scratch, tl.reshape(y0, (64, 256)))
                # Overlap next group's 16 KiB Q and 512 B scale loads with MTE3(y0) and PIPE_V(y1).
                if kb + 1 < groups:
                    next_group = group + N
                    tle.dsa.copy(Q + next_group * 128 + lanes, q0_ub, [16384])
                    tle.dsa.copy(S + next_group + columns, s_ub, [256])
                y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), scale)
                if CONTIG_BN512:
                    tl.store(stage + 16384 + lanes, y1)
                else:
                    tl.store(stage + 64 * BN + scratch, tl.reshape(y1, (64, 256)))
                sync_ring_set("vector", "cube", 2)
                iteration += 1
            return iteration
        tl.static_assert(K % 256 == 0)
        # BN == 256: sub=0 decodes K rows 0..63, sub=1 decodes K rows 64..127.
        # Double-buffer even/odd K128 groups so MTE2, PIPE_V and MTE3 overlap.
        q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
        q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
        s0_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
        s1_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
        first = expert.to(tl.int64) * (K // 128) * N + col
        sub_q = SUB * 16384
        if groups > 0:
            tle.dsa.copy(Q + first * 128 + sub_q + lanes, q0_ub, [16384])
            tle.dsa.copy(S + first + columns, s0_ub, [256])
        for pair in range(groups // 2):
            g0 = first + pair * 2 * N
            g1 = g0 + N
            tle.dsa.copy(Q + g1 * 128 + sub_q + lanes, q1_ub, [16384])
            tle.dsa.copy(S + g1 + columns, s1_ub, [256])
            scale0 = tle.dsa.to_tensor(s0_ub, writable=False).to(tl.float32)
            y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), scale0)
            if iteration >= 4:
                sync_ring_wait("cube", "vector", 3)
            stage0 = Work + (PID * 4 + (iteration & 3)) * 128 * 256 + sub_q
            tl.store(stage0 + lanes, y0)
            sync_ring_set("vector", "cube", 2)
            iteration += 1
            if pair + 1 < groups // 2:
                g2 = g1 + N
                tle.dsa.copy(Q + g2 * 128 + sub_q + lanes, q0_ub, [16384])
                tle.dsa.copy(S + g2 + columns, s0_ub, [256])
            scale1 = tle.dsa.to_tensor(s1_ub, writable=False).to(tl.float32)
            y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), scale1)
            if iteration >= 4:
                sync_ring_wait("cube", "vector", 3)
            stage1 = Work + (PID * 4 + (iteration & 3)) * 128 * 256 + sub_q
            tl.store(stage1 + lanes, y1)
            sync_ring_set("vector", "cube", 2)
            iteration += 1
        return iteration
    if (
        BITS == 8
        and Work.dtype.element_ty == tl.float16
        and BN == 512
        and STAGE_N == 0
        and (K % 1024 or N % 1024)
    ):
        return prefetch_weight_groups(
            Q, S, Work, expert, col, PID, SUB, iteration, N, K, groups
        )
    EFF_STAGE_N: tl.constexpr = STAGE_N if STAGE_N > 0 else BN
    STAGES: tl.constexpr = (
        2
        if STAGE_N > 0
        else (4 if Work.dtype.element_ty == tl.float16 and BN == 512 else 2)
    )
    tl.static_assert((STAGES & (STAGES - 1)) == 0)
    VBN: tl.constexpr = BN // 2
    # BF16 decode widens to FP32 before scaling, so it needs more UB per row.
    # Built-in ascend_cast_int4_to_fp16 decodes up to 64 INT4 rows within UB.
    MAX_ROWS: tl.constexpr = (
        (256 if Work.dtype.element_ty == tl.float16 else 128) if BITS == 8 else 64
    )
    CB: tl.constexpr = VBN if VBN <= MAX_ROWS else MAX_ROWS
    ns = tl.arange(0, CB)
    ks = tl.arange(0, 128)
    if groups is None:
        groups = K // 128
    for kb in range(groups):
        for chunk in range(VBN // CB):
            result = load_weight_tile(
                Q,
                S,
                expert,
                col + SUB * VBN + chunk * CB,
                kb,
                N,
                K,
                CB,
                BITS,
                RAW_DECODE=RAW_DECODE,
            )
            # Wait once before overwriting either half of the GM stage.
            if iteration >= STAGES and chunk == 0:
                sync_ring_wait("cube", "vector", 3)
            offset = (
                (PID * STAGES + (iteration & (STAGES - 1))) * EFF_STAGE_N * 128
                + SUB * VBN * 128
                + chunk * CB * 128
            )
            tl.store(Work + offset + ns[:, None] * 128 + ks[None, :], result)
        # Notify Cube only after all subtiles have been stored.
        sync_ring_set("vector", "cube", 2)
        iteration += 1
    return iteration


@triton.jit
def drain_weight_ring(iteration, STAGES: tl.constexpr):
    for _ in range(tl.minimum(iteration, STAGES)):
        sync_ring_wait("cube", "vector", 3)


@triton.jit
def dequantize_adaptive_weights(
    Q,
    S,
    Experts,
    Counts,
    Offsets,
    Work,
    PID,
    SUB,
    N: tl.constexpr,
    K: tl.constexpr,
    TASKS,
    GRID,
    RAW_DECODE: tl.constexpr = False,
):
    iteration = 0
    for task in range(PID, TASKS, GRID):
        active, paired, expert, tile, panel, remaining = tail_task_info(
            Experts, Counts, Offsets, task, N
        )
        if active:
            if paired:
                iteration = dequantize_k_stages(
                    Q,
                    S,
                    Work,
                    expert,
                    panel * 128,
                    PID,
                    SUB,
                    iteration,
                    N,
                    K,
                    128,
                    8,
                    512,
                    RAW_DECODE=RAW_DECODE,
                )
            elif remaining <= 64:
                if panel < N // 512:
                    iteration = dequantize_k_stages(
                        Q,
                        S,
                        Work,
                        expert,
                        panel * 512,
                        PID,
                        SUB,
                        iteration,
                        N,
                        K,
                        512,
                        8,
                        512,
                        RAW_DECODE=RAW_DECODE,
                    )
            else:
                if panel < N // 256:
                    iteration = dequantize_k_stages(
                        Q,
                        S,
                        Work,
                        expert,
                        panel * 256,
                        PID,
                        SUB,
                        iteration,
                        N,
                        K,
                        256,
                        8,
                        512,
                        RAW_DECODE=RAW_DECODE,
                    )
    drain_weight_ring(iteration, 2)


@triton.jit
def cube_gemm(
    A,
    Work,
    Experts,
    Output,
    PID,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TASKS,
    GRID,
    MERGE: tl.constexpr,
    TILE: tl.constexpr = cube_tile,
    Counts=None,
    Offsets=None,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    iteration = 0
    for task in range(PID, TASKS, GRID):
        tile_id = task // (N // BN)
        col = task % (N // BN) * BN
        expert = tl.load(Experts + tile_id)
        active = expert >= 0
        if MERGE:
            begin = tl.load(Offsets + tl.maximum(expert, 0))
            active = active & ((tile_id - begin // 128) % 2 == 0)
        if active:
            if Counts is None:
                row_end = None
            else:
                row_end = tl.load(Offsets + expert) + tl.load(Counts + expert)
            if MERGE:
                next_expert = -2
                if tile_id + 1 < TASKS // (N // BN):
                    next_expert = tl.load(Experts + tile_id + 1)
                if next_expert == expert:
                    iteration = TILE(
                        A,
                        Work,
                        Output,
                        tile_id * 128,
                        col,
                        PID,
                        iteration,
                        K,
                        N,
                        256,
                        BN,
                        row_end,
                    )
                else:
                    iteration = TILE(
                        A,
                        Work,
                        Output,
                        tile_id * 128,
                        col,
                        PID,
                        iteration,
                        K,
                        N,
                        128,
                        BN,
                        row_end,
                    )
            else:
                iteration = TILE(
                    A,
                    Work,
                    Output,
                    tile_id * BM,
                    col,
                    PID,
                    iteration,
                    K,
                    N,
                    BM,
                    BN,
                    row_end,
                    K_MAJOR=K_MAJOR,
                    CONTIG_BN512=CONTIG_BN512,
                )


@triton.jit
def _dequantize_k_major_bn512(
    Q,
    S,
    Experts,
    Work,
    PID,
    SUB,
    N: tl.constexpr,
    K: tl.constexpr,
    TASKS,
    GRID,
    CONTIG_BN512: tl.constexpr,
):
    COLS: tl.constexpr = N // 512
    GROUPS: tl.constexpr = K // 128
    active_tasks = TASKS
    my_tasks = tl.where(PID < active_tasks, (active_tasks - 1 - PID) // GRID + 1, 0)
    columns = tl.arange(0, 256)
    lanes = tl.arange(0, 16384)
    q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    s_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    iteration = 0
    task = PID
    kb = 0
    group = tl.full((), 0, tl.int64)
    if not CONTIG_BN512:
        rows = tl.arange(0, 64)
        scratch = rows[:, None] * 512 + columns[None, :]
    if my_tasks > 0:
        expert0 = tl.load(Experts + task // COLS)
        group = expert0.to(tl.int64) * GROUPS * N + (task % COLS) * 512 + SUB * 256
        tle.dsa.copy(Q + group * 128 + lanes, q0_ub, [16384])
        tle.dsa.copy(S + group + columns, s_ub, [256])
    for _ in range(my_tasks * GROUPS):
        g0 = group
        tle.dsa.copy(Q + g0 * 128 + 16384 + lanes, q1_ub, [16384])
        scale = tle.dsa.to_tensor(s_ub, writable=False).to(tl.float32)
        y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), scale)
        if iteration >= 4:
            sync_ring_wait("cube", "vector", 3)
        if CONTIG_BN512:
            stage0 = Work + (PID * 4 + (iteration & 3)) * 128 * 512 + SUB * 32768
            tl.store(stage0 + lanes, y0)
        else:
            stage0 = Work + (PID * 4 + (iteration & 3)) * 128 * 512 + SUB * 256
            tl.store(stage0 + scratch, tl.reshape(y0, (64, 256)))
        kb += 1
        if kb < GROUPS:
            group = g0 + N
            tle.dsa.copy(Q + group * 128 + lanes, q0_ub, [16384])
            tle.dsa.copy(S + group + columns, s_ub, [256])
        else:
            kb = 0
            task += GRID
            if task < active_tasks:
                next_expert = tl.load(Experts + task // COLS)
                group = (
                    next_expert.to(tl.int64) * GROUPS * N
                    + (task % COLS) * 512
                    + SUB * 256
                )
                tle.dsa.copy(Q + group * 128 + lanes, q0_ub, [16384])
                tle.dsa.copy(S + group + columns, s_ub, [256])
        y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), scale)
        if CONTIG_BN512:
            tl.store(stage0 + 16384 + lanes, y1)
        else:
            tl.store(stage0 + 64 * 512 + scratch, tl.reshape(y1, (64, 256)))
        sync_ring_set("vector", "cube", 2)
        iteration += 1
    drain_weight_ring(iteration, 4)


@triton.jit
def _dequantize_k_major_bn256(
    Q,
    S,
    Experts,
    Work,
    PID,
    SUB,
    N: tl.constexpr,
    K: tl.constexpr,
    TASKS,
    GRID,
):
    COLS: tl.constexpr = N // 256
    GROUPS: tl.constexpr = K // 128
    PAIRS: tl.constexpr = GROUPS // 2
    active_tasks = TASKS
    my_tasks = tl.where(PID < active_tasks, (active_tasks - 1 - PID) // GRID + 1, 0)
    total_pairs = my_tasks * PAIRS
    columns = tl.arange(0, 256)
    lanes = tl.arange(0, 16384)
    q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    s0_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    s1_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    sub_q = SUB * 16384
    iteration = 0
    task = PID
    kb = 0
    group = tl.full((), 0, tl.int64)
    if my_tasks > 0:
        expert0 = tl.load(Experts + task // COLS)
        group = expert0.to(tl.int64) * GROUPS * N + (task % COLS) * 256
        tle.dsa.copy(Q + group * 128 + sub_q + lanes, q0_ub, [16384])
        tle.dsa.copy(S + group + columns, s0_ub, [256])
    for _ in range(total_pairs):
        g1 = group + N
        tle.dsa.copy(Q + g1 * 128 + sub_q + lanes, q1_ub, [16384])
        tle.dsa.copy(S + g1 + columns, s1_ub, [256])
        scale0 = tle.dsa.to_tensor(s0_ub, writable=False).to(tl.float32)
        y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), scale0)
        if iteration >= 4:
            sync_ring_wait("cube", "vector", 3)
        stage0 = Work + (PID * 4 + (iteration & 3)) * 128 * 256 + sub_q
        tl.store(stage0 + lanes, y0)
        sync_ring_set("vector", "cube", 2)
        iteration += 1
        kb += 2
        if kb < GROUPS:
            group = g1 + N
            tle.dsa.copy(Q + group * 128 + sub_q + lanes, q0_ub, [16384])
            tle.dsa.copy(S + group + columns, s0_ub, [256])
        else:
            kb = 0
            task += GRID
            if task < active_tasks:
                next_expert = tl.load(Experts + task // COLS)
                group = next_expert.to(tl.int64) * GROUPS * N + (task % COLS) * 256
                tle.dsa.copy(Q + group * 128 + sub_q + lanes, q0_ub, [16384])
                tle.dsa.copy(S + group + columns, s0_ub, [256])
        scale1 = tle.dsa.to_tensor(s1_ub, writable=False).to(tl.float32)
        y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), scale1)
        if iteration >= 4:
            sync_ring_wait("cube", "vector", 3)
        stage1 = Work + (PID * 4 + (iteration & 3)) * 128 * 256 + sub_q
        tl.store(stage1 + lanes, y1)
        sync_ring_set("vector", "cube", 2)
        iteration += 1
    drain_weight_ring(iteration, 4)


@triton.jit
def dequantize_weights(
    Q,
    S,
    Experts,
    Work,
    PID,
    SUB,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    TASKS,
    GRID,
    MERGE: tl.constexpr,
    BITS: tl.constexpr,
    Offsets=None,
    K_MAJOR: tl.constexpr = False,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
    CROSS_PREFETCH: tl.constexpr = False,
    ALL_ACTIVE: tl.constexpr = False,
):
    if K_MAJOR and not MERGE and CROSS_PREFETCH and (Offsets is not None or ALL_ACTIVE):
        tl.static_assert(BITS == 8 and (BN == 512 or BN == 256) and K % 256 == 0)
        if BN == 512:
            _dequantize_k_major_bn512(
                Q, S, Experts, Work, PID, SUB, N, K, TASKS, GRID, CONTIG_BN512
            )
            return
        _dequantize_k_major_bn256(Q, S, Experts, Work, PID, SUB, N, K, TASKS, GRID)
        return
    STAGES: tl.constexpr = (
        4 if K_MAJOR or (Work.dtype.element_ty == tl.float16 and BN == 512) else 2
    )
    iteration = 0
    for task in range(PID, TASKS, GRID):
        tile = task // (N // BN)
        col = task % (N // BN) * BN
        expert = tl.load(Experts + tile)
        active = expert >= 0
        if MERGE:
            begin = tl.load(Offsets + tl.maximum(expert, 0))
            active = active & ((tile - begin // 128) % 2 == 0)
        if active:
            iteration = dequantize_k_stages(
                Q,
                S,
                Work,
                expert,
                col,
                PID,
                SUB,
                iteration,
                N,
                K,
                BN,
                BITS,
                K_MAJOR=K_MAJOR,
                RAW_DECODE=RAW_DECODE,
                CONTIG_BN512=CONTIG_BN512,
            )
    drain_weight_ring(iteration, STAGES)


@triton.jit(
    do_not_specialize=["TASKS", "GRID", "TopK", "WEIGHT_OFFSET", "CORE_PADDING", "E"]
)
def gemm_kernel(
    A,
    Q,
    S,
    Experts,
    Work,
    Output,
    BM: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    TASKS,
    GRID,
    MERGE: tl.constexpr,
    BITS: tl.constexpr,
    Counts=None,
    Offsets=None,
    TAIL_TILES: tl.constexpr = False,
    Routes=None,
    TopK=1,
    WEIGHT_OFFSET=0,
    CORE_PADDING=0,
    K_MAJOR: tl.constexpr = False,
    E=0,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
    CROSS_PREFETCH: tl.constexpr = False,
):
    INPUT_BM: tl.constexpr = 128 if (MERGE or TAIL_TILES) else BM
    COLS_PER_TILE: tl.constexpr = (N // 128) if TAIL_TILES else (N // BN)
    Work = Work + tl.program_id(0) * CORE_PADDING
    with tle.scope(core_mode="cube"):
        cube_tasks = TASKS
        if Offsets is not None:
            if E > 0:
                cube_tasks = (tl.load(Offsets + E) // INPUT_BM) * COLS_PER_TILE
        if TAIL_TILES:
            cube_adaptive_gemm(
                A,
                Work,
                Experts,
                Output,
                Counts,
                Offsets,
                tl.program_id(0),
                N,
                K,
                cube_tasks,
                GRID,
            )
        elif Routes is not None:
            direct_cube_gemm(
                A,
                Routes,
                Counts,
                Offsets,
                Work,
                Experts,
                Output,
                tl.program_id(0),
                N,
                K,
                BM,
                BN,
                cube_tasks,
                GRID,
                TopK,
                K_MAJOR,
                CONTIG_BN512,
            )
        elif BITS == 8:
            cube_gemm(
                A,
                Work,
                Experts,
                Output,
                tl.program_id(0),
                N,
                K,
                BM,
                BN,
                cube_tasks,
                GRID,
                MERGE,
                cube_tile_pair,
                Counts,
                Offsets,
                K_MAJOR,
                CONTIG_BN512,
            )
        else:
            cube_gemm(
                A,
                Work,
                Experts,
                Output,
                tl.program_id(0),
                N,
                K,
                BM,
                BN,
                cube_tasks,
                GRID,
                MERGE,
                Offsets=Offsets,
            )
    with tle.scope(core_mode="vector"):
        Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
        S = streaming_weight_pointer(S, WEIGHT_OFFSET)
        vec_tasks = TASKS
        if Offsets is not None:
            if E > 0:
                vec_tasks = (tl.load(Offsets + E) // INPUT_BM) * COLS_PER_TILE
        if TAIL_TILES:
            dequantize_adaptive_weights(
                Q,
                S,
                Experts,
                Counts,
                Offsets,
                Work,
                tl.program_id(0),
                tle.dsa.ascend.sub_vec_id(),
                N,
                K,
                vec_tasks,
                GRID,
                RAW_DECODE=RAW_DECODE,
            )
        else:
            dequantize_weights(
                Q,
                S,
                Experts,
                Work,
                tl.program_id(0),
                tle.dsa.ascend.sub_vec_id(),
                N,
                K,
                BN,
                vec_tasks,
                GRID,
                MERGE,
                BITS,
                Offsets,
                K_MAJOR,
                RAW_DECODE=RAW_DECODE,
                CONTIG_BN512=CONTIG_BN512,
                CROSS_PREFETCH=CROSS_PREFETCH,
            )


@triton.jit
def compact_panel_tile(
    A,
    panel,
    output,
    row,
    col,
    pid,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    FIRST: tl.constexpr = False,
    RowEnd=None,
    K_MAJOR: tl.constexpr = False,
):
    cube_tile_pair(
        A,
        panel,
        output,
        row,
        col,
        pid,
        pid * 0,
        K,
        N,
        BM,
        BN,
        RowEnd,
        BN,
        FIRST,
        USE_BLOCK_PTR=RowEnd is not None,
        K_MAJOR=K_MAJOR,
    )


@triton.jit
def decode_expert_panel(
    Q,
    S,
    Work,
    vector_expert,
    vector_col,
    pid,
    sub,
    vector_iteration,
    WEIGHT_N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    FULL_PANEL: tl.constexpr,
    BITS: tl.constexpr,
    GATE_STRIDE: tl.constexpr = 0,
    RAW_DECODE: tl.constexpr = False,
):
    K_MAJOR: tl.constexpr = Q.dtype.element_ty == tl.int8
    VBN: tl.constexpr = BN // 2
    if vector_iteration >= STAGES:
        if FULL_PANEL and vector_iteration % 2 != 0:
            sync_ring_wait("cube", "vector", 7)
        else:
            sync_ring_wait("cube", "vector", 3)
    vector_stage = (pid * STAGES + vector_iteration % STAGES) * BN * K
    if K_MAJOR and GATE_STRIDE == 0:
        tl.static_assert(BN == 256 and WEIGHT_N % 512 == 0 and K % 256 == 0)
        lanes = tl.arange(0, 16384)
        cols = tl.arange(0, 256)
        q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
        q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
        s0_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
        s1_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
        first_col = vector_col - sub * 128
        base0 = vector_expert.to(tl.int64) * (K // 128) * WEIGHT_N + first_col
        q_start = (base0 - first_col % 256) * 128 + first_col % 256 + sub * 16384
        sub_q = sub * 16384
        PAIRS: tl.constexpr = K // 256
        tle.dsa.copy(Q + q_start + lanes, q0_ub, [16384])
        tle.dsa.copy(S + base0 + cols, s0_ub, [256])
        for pair in range(PAIRS):
            kb0 = pair * 2
            kb1 = kb0 + 1
            tle.dsa.copy(Q + q_start + kb1 * WEIGHT_N * 128 + lanes, q1_ub, [16384])
            tle.dsa.copy(S + base0 + kb1 * WEIGHT_N + cols, s1_ub, [256])
            sc0 = tle.dsa.to_tensor(s0_ub, writable=False).to(tl.float32)
            y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), sc0)
            if not FULL_PANEL and kb0 >= 2:
                sync_ring_wait("cube", "vector", 4)
            tl.store(Work + vector_stage + kb0 * 32768 + sub_q + lanes, y0)
            if not FULL_PANEL:
                sync_ring_set("vector", "cube", 2)
            if pair + 1 < PAIRS:
                kb2 = kb0 + 2
                tle.dsa.copy(Q + q_start + kb2 * WEIGHT_N * 128 + lanes, q0_ub, [16384])
                tle.dsa.copy(S + base0 + kb2 * WEIGHT_N + cols, s0_ub, [256])
            sc1 = tle.dsa.to_tensor(s1_ub, writable=False).to(tl.float32)
            y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), sc1)
            if not FULL_PANEL and kb1 >= 2:
                sync_ring_wait("cube", "vector", 4)
            tl.store(Work + vector_stage + kb1 * 32768 + sub_q + lanes, y1)
            if not FULL_PANEL:
                sync_ring_set("vector", "cube", 2)
    else:
        for kb in range(K // 128):
            if K_MAJOR:
                tl.static_assert(BN == 256 and WEIGHT_N % 512 == 0)
                decode_panel_k_rows(
                    Q,
                    S,
                    Work + vector_stage + kb * BN * 128,
                    vector_expert,
                    vector_col,
                    sub,
                    kb,
                    WEIGHT_N,
                    K,
                    FULL_PANEL,
                    GATE_STRIDE,
                )
            else:
                ns = tl.arange(0, triton.next_power_of_2(VBN))
                ks = tl.arange(0, 128)
                decoded = load_weight_tile(
                    Q,
                    S,
                    vector_expert,
                    vector_col,
                    kb,
                    WEIGHT_N,
                    K,
                    VBN,
                    BITS,
                    RAW_DECODE=RAW_DECODE,
                )
                if not FULL_PANEL and kb >= 2:
                    sync_ring_wait("cube", "vector", 4)
                if VBN & (VBN - 1):
                    dst = tl.make_block_ptr(
                        Work + vector_stage + (kb * BN + sub * VBN) * 128,
                        (VBN, 128),
                        (128, 1),
                        (0, 0),
                        (VBN, 128),
                        (1, 0),
                    )
                    tl.store(dst, decoded)
                else:
                    tl.store(
                        Work
                        + vector_stage
                        + kb * BN * 128
                        + (sub * VBN + ns[:, None]) * 128
                        + ks[None, :],
                        decoded,
                    )
            if not FULL_PANEL:
                sync_ring_set("vector", "cube", 2)
    if FULL_PANEL:
        if vector_iteration % 2 == 0:
            sync_ring_set("vector", "cube", 2)
        else:
            sync_ring_set("vector", "cube", 4)
    else:
        for _ in range(tl.minimum(K // 128, 2)):
            sync_ring_wait("cube", "vector", 4)


@triton.jit
def raw_project_panel_all_rows(
    A,
    Work,
    Output,
    panel_off,
    row,
    col,
    count,
    K: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    BN: tl.constexpr,
    FIRST_STREAM: tl.constexpr,
    K_MAJOR: tl.constexpr,
    wait_prev_fix=0,
    drain_fix_end=1,
):
    TRANSPOSE_B: tl.constexpr = 0 if K_MAJOR else 1
    tl.static_assert(A.dtype.element_ty == tl.bfloat16)
    row64 = row.to(tl.int64)
    panel_off64 = tl.full((), 0, tl.int64) + panel_off
    if FIRST_STREAM:
        valid0 = tl.minimum(count, 128)
        m_pad0 = ((valid0 + 15) // 16) * 16
        K_SLABS: tl.constexpr = K // 128
        for kb in range(K_SLABS):
            sync_ring_wait("vector", "cube", 2)
            marlin_cube_stream_k128(
                A,
                Work,
                row64 * K + kb * 128,
                panel_off64 + kb * BN * 128,
                valid0,
                m_pad0,
                K,
                BN,
                TRANSPOSE_B,
                kb,
                K_SLABS,
                wait_prev_fix,
            )
            sync_ring_set("cube", "vector", 4)
        if count > 128:
            # Overlap M-tile 0's Fixpipe with M-tile 1's MTE2+MTE1 in panel_all_rows.
            marlin_cube_fixpipe(
                Output,
                row64 * OUT_STRIDE + col,
                valid0,
                m_pad0,
                BN,
                OUT_STRIDE,
                0,
            )
            row_rest = (row + 128).to(tl.int64)
            marlin_cube_panel_all_rows(
                A,
                Work,
                Output,
                row_rest * K,
                panel_off64,
                row_rest * OUT_STRIDE + col,
                count - 128,
                K,
                BN,
                OUT_STRIDE,
                TRANSPOSE_B,
                1,
                drain_fix_end,
            )
        else:
            marlin_cube_fixpipe(
                Output,
                row64 * OUT_STRIDE + col,
                valid0,
                m_pad0,
                BN,
                OUT_STRIDE,
                drain_fix_end,
            )
    else:
        marlin_cube_panel_all_rows(
            A,
            Work,
            Output,
            row64 * K,
            panel_off64,
            row64 * OUT_STRIDE + col,
            count,
            K,
            BN,
            OUT_STRIDE,
            TRANSPOSE_B,
            wait_prev_fix,
            drain_fix_end,
        )


@triton.jit
def resident_down_panel(
    A,
    panel,
    Output,
    begin,
    col,
    count,
    pid,
    N: tl.constexpr,
    FIRST: tl.constexpr = False,
    K_MAJOR: tl.constexpr = True,
):
    # A K256 x N256 BF16/FP16 panel occupies 128 KiB. Pre-load both K128 weight
    # slabs once outside the M-tile loop so they stay resident in L1 across rows.
    b0 = load_cube_weight_stage(panel, pid, pid * 0, 256, 256, FIRST, K_MAJOR=K_MAJOR)
    b1 = load_cube_weight_stage(
        panel, pid, pid * 0 + 1, 256, 256, FIRST, K_MAJOR=K_MAJOR
    )
    end = begin + count
    for start in range(0, count, 128):
        row = begin + start
        a0 = load_a_tile(A, row, 0, 256, 128, end, True)
        a1 = load_a_tile(A, row, 128, 256, 128, end, True)
        al.compile_hint(a0, "dot_pad_only_k")
        al.compile_hint(a1, "dot_pad_only_k")
        acc = tl.dot(a0, b0, tl.full((128, 256), 0, tl.float32))
        acc = tl.dot(a1, b1, acc)
        dst = tl.make_block_ptr(
            Output + row * N + col,
            (count - start, 256),
            (N, 1),
            (0, 0),
            (128, 256),
            (1, 0),
        )
        tl.store(dst, acc.to(Output.dtype.element_ty), boundary_check=(0,))


@triton.jit
def _chunk_ring_dot_tile(
    A,
    panel,
    Output,
    row,
    col,
    RowEnd,
    pid,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SYNC_CHUNK: tl.constexpr,
    N_CHUNKS: tl.constexpr,
    WAIT_V: tl.constexpr,
    RELEASE_V: tl.constexpr,
):
    # Pure tl.dot chunked CV overlap for STAGES=1 K-major expert panels.
    acc = tl.full((BM, BN), 0, tl.float32)
    for c in range(N_CHUNKS):
        if WAIT_V:
            sync_ring_wait("vector", "cube", 2)
        kb0 = c * SYNC_CHUNK
        for p in range(SYNC_CHUNK // 2):
            k_idx0 = kb0 + p * 2
            k_idx1 = k_idx0 + 1
            a0 = load_a_tile(A, row, k_idx0 * 128, K, BM, RowEnd, USE_BLOCK_PTR=True)
            b0 = load_cube_weight_stage(
                panel, pid, k_idx0, BN, PANEL_N=BN, STREAM_FIRST=False, K_MAJOR=True
            )
            a1 = load_a_tile(A, row, k_idx1 * 128, K, BM, RowEnd, USE_BLOCK_PTR=True)
            b1 = load_cube_weight_stage(
                panel, pid, k_idx1, BN, PANEL_N=BN, STREAM_FIRST=False, K_MAJOR=True
            )
            if BM >= 96:
                al.compile_hint(a0, "dot_pad_only_k")
                al.compile_hint(a1, "dot_pad_only_k")
            acc = tl.dot(a0, b0, acc)
            acc = tl.dot(a1, b1, acc)
        if RELEASE_V:
            sync_ring_set("cube", "vector", 4)
    dst = tl.make_block_ptr(
        Output + row * N + col,
        (RowEnd - row, BN),
        (N, 1),
        (0, 0),
        (BM, BN),
        (1, 0),
    )
    tl.store(dst, acc.to(Output.dtype.element_ty), boundary_check=(0,))


@triton.jit
def project_panel_rows(
    A,
    panel,
    output,
    row,
    col,
    pid,
    count,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    FIRST: tl.constexpr,
    TAIL16: tl.constexpr,
    K_MAJOR: tl.constexpr = False,
):
    compact_panel_tile(
        A, panel, output, row, col, pid, K, N, BM, BN, FIRST, K_MAJOR=K_MAJOR
    )
    for start in range(BM, count, BM):
        remaining = count - start
        if TAIL16 and remaining <= 16:
            compact_panel_tile(
                A, panel, output, row + start, col, pid, K, N, 16, BN, K_MAJOR=K_MAJOR
            )
        elif remaining <= 32:
            compact_panel_tile(
                A, panel, output, row + start, col, pid, K, N, 32, BN, K_MAJOR=K_MAJOR
            )
        elif remaining <= 64:
            compact_panel_tile(
                A, panel, output, row + start, col, pid, K, N, 64, BN, K_MAJOR=K_MAJOR
            )
        else:
            compact_panel_tile(
                A, panel, output, row + start, col, pid, K, N, BM, BN, K_MAJOR=K_MAJOR
            )


@triton.jit
def _cube_chunk_ring_expert(
    A,
    Work_base,
    Output,
    panel_off64,
    cube_begin,
    cube_col,
    cube_count,
    tile_step,
    K: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    SYNC_CHUNK: tl.constexpr,
    N_CHUNKS: tl.constexpr,
):
    num_tiles = (cube_count + 127) // 128
    row0 = cube_begin.to(tl.int64)
    wait_prev = tl.where(tile_step > 0, 1, 0)
    if num_tiles == 1:
        valid0 = cube_count
        m_pad0 = ((valid0 + 15) // 16) * 16
        for c in range(N_CHUNKS):
            kb0 = c * SYNC_CHUNK
            sync_ring_wait("vector", "cube", 2)
            marlin_cube_stream_chunk(
                A,
                Work_base,
                row0 * K + kb0 * 128,
                panel_off64 + kb0 * BN * 128,
                valid0,
                m_pad0,
                K,
                BN,
                0,
                kb0,
                SYNC_CHUNK,
                wait_prev,
            )
            sync_ring_set("cube", "vector", 4)
        marlin_cube_fixpipe(Output, row0 * N + cube_col, valid0, m_pad0, BN, N, 0)
        tile_step += 1
    else:
        # Tile 0: consume chunks as Vector decodes them; hold Work for remaining tiles.
        for c in range(N_CHUNKS):
            kb0 = c * SYNC_CHUNK
            sync_ring_wait("vector", "cube", 2)
            marlin_cube_stream_chunk(
                A,
                Work_base,
                row0 * K + kb0 * 128,
                panel_off64 + kb0 * BN * 128,
                128,
                128,
                K,
                BN,
                0,
                kb0,
                SYNC_CHUNK,
                wait_prev,
            )
        marlin_cube_fixpipe(Output, row0 * N + cube_col, 128, 128, BN, N, 0)
        tile_step += 1
        # Middle tiles 1 .. num_tiles - 2 (no Vector sync needed).
        if num_tiles >= 3:
            mid_row = (cube_begin + 128).to(tl.int64)
            marlin_cube_panel_all_rows(
                A,
                Work_base,
                Output,
                mid_row * K,
                panel_off64,
                mid_row * N + cube_col,
                (num_tiles - 2) * 128,
                K,
                BN,
                N,
                0,
                1,
                0,
            )
            tile_step += 1
        # Last tile: release each chunk immediately so Vector overlaps next panel.
        last_start = (num_tiles - 1) * 128
        last_valid = cube_count - last_start
        last_mpad = ((last_valid + 15) // 16) * 16
        last_row = (cube_begin + last_start).to(tl.int64)
        for c in range(N_CHUNKS):
            kb0 = c * SYNC_CHUNK
            marlin_cube_stream_chunk(
                A,
                Work_base,
                last_row * K + kb0 * 128,
                panel_off64 + kb0 * BN * 128,
                last_valid,
                last_mpad,
                K,
                BN,
                0,
                kb0,
                SYNC_CHUNK,
                1,
            )
            sync_ring_set("cube", "vector", 4)
        marlin_cube_fixpipe(
            Output, last_row * N + cube_col, last_valid, last_mpad, BN, N, 0
        )
        tile_step += 1
    return tile_step


@triton.jit
def _prefetch_next_chunk_ring(
    Q,
    S,
    Counts,
    q0_ub,
    s0_ub,
    next_task,
    E,
    sub_q,
    lanes,
    cols,
    COLS: tl.constexpr,
    GROUPS: tl.constexpr,
    WEIGHT_N: tl.constexpr,
    BN: tl.constexpr,
):
    prefetched = 0
    if next_task < E * COLS:
        next_expert = next_task // COLS
        if tl.load(Counts + next_expert) > 0:
            next_col = next_task % COLS * BN
            next_base = next_expert.to(tl.int64) * GROUPS * WEIGHT_N + next_col
            next_q = (next_base - next_col % 256) * 128 + next_col % 256 + sub_q
            tle.dsa.copy(Q + next_q + lanes, q0_ub, [16384])
            tle.dsa.copy(S + next_base + cols, s0_ub, [256])
            prefetched = 1
    return prefetched


@triton.jit
def _vector_chunk_ring_panel(
    Q,
    S,
    Counts,
    Work,
    pid,
    sub,
    E,
    GRID,
    COLS: tl.constexpr,
    K: tl.constexpr,
    WEIGHT_N: tl.constexpr,
    BN: tl.constexpr,
):
    SYNC_CHUNK: tl.constexpr = 4 if K <= 1024 else (8 if K <= 8192 else 16)
    N_CHUNKS: tl.constexpr = (K // 128) // SYNC_CHUNK
    GROUPS: tl.constexpr = K // 128
    lanes = tl.arange(0, 16384)
    cols = tl.arange(0, 256)
    q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    s0_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    s1_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    panel_stage = pid * BN * K
    sub_q = sub * 16384
    vector_iteration = 0
    prefetched_next = 0
    for vector_task in range(pid, E * COLS, GRID):
        vector_expert = vector_task // COLS
        vector_count = tl.load(Counts + vector_expert)
        if vector_count > 0:
            first_col = vector_task % COLS * BN
            base0 = vector_expert.to(tl.int64) * GROUPS * WEIGHT_N + first_col
            q_start = (base0 - first_col % 256) * 128 + first_col % 256 + sub_q
            if prefetched_next == 0:
                tle.dsa.copy(Q + q_start + lanes, q0_ub, [16384])
                tle.dsa.copy(S + base0 + cols, s0_ub, [256])
            prefetched_next = 0
            for c in range(N_CHUNKS):
                kb_base = c * SYNC_CHUNK
                for p in range(SYNC_CHUNK // 2):
                    kb0 = kb_base + p * 2
                    kb1 = kb0 + 1
                    tle.dsa.copy(
                        Q + q_start + kb1 * WEIGHT_N * 128 + lanes,
                        q1_ub,
                        [16384],
                    )
                    tle.dsa.copy(S + base0 + kb1 * WEIGHT_N + cols, s1_ub, [256])
                    sc0 = tle.dsa.to_tensor(s0_ub, writable=False).to(tl.float32)
                    y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), sc0)
                    if p == 0 and vector_iteration >= 1:
                        sync_ring_wait("cube", "vector", 4)
                    tl.store(Work + panel_stage + kb0 * 32768 + sub_q + lanes, y0)
                    kb2 = kb0 + 2
                    if kb2 < GROUPS:
                        tle.dsa.copy(
                            Q + q_start + kb2 * WEIGHT_N * 128 + lanes,
                            q0_ub,
                            [16384],
                        )
                        tle.dsa.copy(S + base0 + kb2 * WEIGHT_N + cols, s0_ub, [256])
                    else:
                        prefetched_next = _prefetch_next_chunk_ring(
                            Q,
                            S,
                            Counts,
                            q0_ub,
                            s0_ub,
                            vector_task + GRID,
                            E,
                            sub_q,
                            lanes,
                            cols,
                            COLS,
                            GROUPS,
                            WEIGHT_N,
                            BN,
                        )
                    sc1 = tle.dsa.to_tensor(s1_ub, writable=False).to(tl.float32)
                    y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), sc1)
                    tl.store(Work + panel_stage + kb1 * 32768 + sub_q + lanes, y1)
                sync_ring_set("vector", "cube", 2)
            vector_iteration += 1
    if vector_iteration >= 1:
        for _ in range(N_CHUNKS):
            sync_ring_wait("cube", "vector", 4)


@triton.jit
def _cube_raw_panel_task(
    A,
    Work_base,
    Output,
    w_base_off,
    pid,
    cube_iteration,
    cube_begin,
    cube_col,
    cube_count,
    K: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    FULL_PANEL: tl.constexpr,
    K_MAJOR: tl.constexpr,
):
    if FULL_PANEL and cube_iteration % 2 == 0:
        sync_ring_wait("vector", "cube", 2)
    elif FULL_PANEL:
        sync_ring_wait("vector", "cube", 4)
    cube_stage = (pid * STAGES + cube_iteration % STAGES) * BN * K
    raw_project_panel_all_rows(
        A,
        Work_base,
        Output,
        w_base_off + cube_stage,
        cube_begin,
        cube_col,
        cube_count,
        K,
        N,
        BN,
        not FULL_PANEL,
        K_MAJOR,
        tl.where(cube_iteration > 0, 1, 0),
        0,
    )
    if FULL_PANEL and cube_iteration % 2 != 0:
        sync_ring_set("cube", "vector", 7)
    else:
        sync_ring_set("cube", "vector", 3)


@triton.jit
def _cube_dot_chunk_ring_expert(
    A,
    panel,
    Output,
    cube_begin,
    cube_col,
    cube_count,
    pid,
    K: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    SYNC_CHUNK: tl.constexpr,
    N_CHUNKS: tl.constexpr,
):
    end = cube_begin + cube_count
    num_tiles = (cube_count + 127) // 128
    if num_tiles == 1:
        if cube_count <= 32:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin,
                cube_col,
                end,
                pid,
                K,
                N,
                32,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                True,
                True,
            )
        elif cube_count <= 64:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin,
                cube_col,
                end,
                pid,
                K,
                N,
                64,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                True,
                True,
            )
        else:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin,
                cube_col,
                end,
                pid,
                K,
                N,
                128,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                True,
                True,
            )
    else:
        # Tile 0: consume chunks as Vector decodes them; hold panel for remaining tiles.
        _chunk_ring_dot_tile(
            A,
            panel,
            Output,
            cube_begin,
            cube_col,
            end,
            pid,
            K,
            N,
            128,
            BN,
            SYNC_CHUNK,
            N_CHUNKS,
            True,
            False,
        )
        # Middle tiles 1 .. num_tiles - 2 (no Vector sync needed).
        for start in range(128, (num_tiles - 1) * 128, 128):
            compact_panel_tile(
                A,
                panel,
                Output,
                cube_begin + start,
                cube_col,
                pid,
                K,
                N,
                128,
                BN,
                False,
                RowEnd=end,
                K_MAJOR=True,
            )
        # Last tile: release each chunk immediately so Vector overlaps next panel.
        last_start = (num_tiles - 1) * 128
        last_rem = cube_count - last_start
        if last_rem <= 32:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin + last_start,
                cube_col,
                end,
                pid,
                K,
                N,
                32,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                False,
                True,
            )
        elif last_rem <= 64:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin + last_start,
                cube_col,
                end,
                pid,
                K,
                N,
                64,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                False,
                True,
            )
        else:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin + last_start,
                cube_col,
                end,
                pid,
                K,
                N,
                128,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                False,
                True,
            )


@triton.jit
def _sync_full_panel_wait(cube_iteration, FULL_PANEL: tl.constexpr):
    if FULL_PANEL:
        if cube_iteration % 2 == 0:
            sync_ring_wait("vector", "cube", 2)
        else:
            sync_ring_wait("vector", "cube", 4)


@triton.jit
def _sync_full_panel_release(cube_iteration, FULL_PANEL: tl.constexpr):
    if FULL_PANEL and cube_iteration % 2 != 0:
        sync_ring_set("cube", "vector", 7)
    else:
        sync_ring_set("cube", "vector", 3)


@triton.jit(do_not_specialize=["E", "GRID", "WEIGHT_OFFSET", "CORE_PADDING"])
def expert_panel_kernel(
    A,
    Q,
    S,
    Counts,
    Offsets,
    Work,
    Output,
    K: tl.constexpr,
    N: tl.constexpr,
    WEIGHT_N: tl.constexpr,
    E,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GRID,
    BITS: tl.constexpr,
    STAGES: tl.constexpr = 1,
    EXPERT_OUTER: tl.constexpr = False,
    GateCache=None,
    PANEL_ROWS: tl.constexpr = 0,
    PANEL_STRIDE: tl.constexpr = 0,
    WEIGHT_OFFSET=0,
    FULL_PANEL: tl.constexpr = False,
    CORE_PADDING=0,
    RAW_DECODE: tl.constexpr = False,
    RAW_CUBE: tl.constexpr = False,
    CHUNK_RING: tl.constexpr = False,
):
    # Compact experts use 32-row offsets. Each launch covers whole column
    # panels, including the separately launched tail of a wide projection.
    tl.static_assert(BM == 32 or BM == 128)
    tl.static_assert(K % 256 == 0 and N % BN == 0 and BN % 32 == 0)
    K_MAJOR: tl.constexpr = Q.dtype.element_ty == tl.int8
    pid = tl.program_id(0)
    COLS: tl.constexpr = N // BN
    Work_base = Work
    w_base_off = pid.to(tl.int64) * CORE_PADDING
    Work = Work + tl.program_id(0) * CORE_PADDING
    with tle.scope(core_mode="cube"):
        cube_iteration = 0
        if GateCache is not None:
            # A panel contains matching gate/up columns. Vector consumes one
            # projection tile while Cube writes the next into the other slot.
            projection_tile = 0
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                count = tl.load(Counts + expert)
                if count > 0:
                    begin = tl.load(Offsets + expert)
                    panel = Work + pid * BN * K
                    for start in range(0, count, 128):
                        if projection_tile >= 2:
                            tle.dsa.ascend.sync_block_wait(
                                "vector",
                                "cube",
                                6,
                                sender_pipe=al.PIPE.PIPE_MTE2,
                                receiver_pipe=al.PIPE.PIPE_FIX,
                            )
                        cache_tile = (
                            GateCache + (pid * 2 + (projection_tile & 1)) * 128 * BN
                        )
                        inputs = A + (begin + start) * K
                        if start == 0:
                            cube_tile_pair(
                                inputs,
                                panel,
                                cache_tile,
                                pid * 0,
                                0,
                                pid,
                                pid * 0,
                                K,
                                BN,
                                128,
                                BN,
                                count - start,
                                BN,
                                True,
                                K_MAJOR=K_MAJOR,
                            )
                        else:
                            cube_tile_pair(
                                inputs,
                                panel,
                                cache_tile,
                                pid * 0,
                                0,
                                pid,
                                pid * 0,
                                K,
                                BN,
                                128,
                                BN,
                                count - start,
                                BN,
                                False,
                                K_MAJOR=K_MAJOR,
                            )
                        tle.dsa.ascend.sync_block_set(
                            "cube",
                            "vector",
                            5,
                            sender_pipe=al.PIPE.PIPE_FIX,
                            receiver_pipe=al.PIPE.PIPE_MTE2,
                        )
                        projection_tile += 1
                    sync_ring_set("cube", "vector", 3)
            for _ in range(tl.minimum(projection_tile, 2)):
                tle.dsa.ascend.sync_block_wait(
                    "vector",
                    "cube",
                    6,
                    sender_pipe=al.PIPE.PIPE_MTE2,
                    receiver_pipe=al.PIPE.PIPE_FIX,
                )
        elif RAW_CUBE:
            tl.static_assert(A.dtype.element_ty == tl.bfloat16)
            ensure_cube_mix_mode(A, Output)
            if CHUNK_RING:
                SYNC_CHUNK: tl.constexpr = 4 if K <= 1024 else (8 if K <= 8192 else 16)
                N_CHUNKS: tl.constexpr = (K // 128) // SYNC_CHUNK
                tile_step = 0
                panel_off64 = w_base_off + pid.to(tl.int64) * BN * K
                for cube_task in range(pid, E * COLS, GRID):
                    cube_expert = cube_task // COLS
                    cube_col = cube_task % COLS * BN
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        tile_step = _cube_chunk_ring_expert(
                            A,
                            Work_base,
                            Output,
                            panel_off64,
                            cube_begin,
                            cube_col,
                            cube_count,
                            tile_step,
                            K,
                            N,
                            BN,
                            SYNC_CHUNK,
                            N_CHUNKS,
                        )
                if tile_step > 0:
                    marlin_cube_drain_fix(Output)
            elif PANEL_ROWS:
                for task in range(pid, E * COLS, GRID):
                    expert = task // COLS
                    count = tl.load(Counts + expert)
                    if count > 0:
                        row = tl.load(Offsets + expert)
                        col = task % COLS * BN
                        raw_project_panel_all_rows(
                            A,
                            Work_base,
                            Output,
                            w_base_off + pid * K * BN,
                            row,
                            col,
                            count,
                            K,
                            PANEL_STRIDE,
                            BN,
                            True,
                            K_MAJOR,
                            tl.where(cube_iteration > 0, 1, 0),
                            0,
                        )
                        sync_ring_set("cube", "vector", 3)
                        cube_iteration += 1
            elif EXPERT_OUTER:
                for cube_expert in range(pid, E, GRID):
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        for col_idx in range(COLS):
                            cube_col = col_idx * BN
                            cube_stage = (
                                (pid * STAGES + cube_iteration % STAGES) * BN * K
                            )
                            raw_project_panel_all_rows(
                                A,
                                Work_base,
                                Output,
                                w_base_off + cube_stage,
                                cube_begin,
                                cube_col,
                                cube_count,
                                K,
                                N,
                                BN,
                                True,
                                K_MAJOR,
                                tl.where(cube_iteration > 0, 1, 0),
                                0,
                            )
                            sync_ring_set("cube", "vector", 3)
                            cube_iteration += 1
            else:
                for cube_task in range(pid, E * COLS, GRID):
                    cube_expert = cube_task // COLS
                    cube_col = cube_task % COLS * BN
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        _cube_raw_panel_task(
                            A,
                            Work_base,
                            Output,
                            w_base_off,
                            pid,
                            cube_iteration,
                            cube_begin,
                            cube_col,
                            cube_count,
                            K,
                            N,
                            BN,
                            STAGES,
                            FULL_PANEL,
                            K_MAJOR,
                        )
                        cube_iteration += 1
            if not CHUNK_RING and cube_iteration > 0:
                marlin_cube_drain_fix(Output)
        elif CHUNK_RING:
            SYNC_CHUNK: tl.constexpr = 4 if K <= 1024 else (8 if K <= 8192 else 16)
            N_CHUNKS: tl.constexpr = (K // 128) // SYNC_CHUNK
            panel = Work + pid * BN * K
            for cube_task in range(pid, E * COLS, GRID):
                cube_expert = cube_task // COLS
                cube_col = cube_task % COLS * BN
                cube_count = tl.load(Counts + cube_expert)
                if cube_count > 0:
                    cube_begin = tl.load(Offsets + cube_expert)
                    _cube_dot_chunk_ring_expert(
                        A,
                        panel,
                        Output,
                        cube_begin,
                        cube_col,
                        cube_count,
                        pid,
                        K,
                        N,
                        BN,
                        SYNC_CHUNK,
                        N_CHUNKS,
                    )
        elif PANEL_ROWS:
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                count = tl.load(Counts + expert)
                if count > 0:
                    row = tl.load(Offsets + expert)
                    col = task % COLS * BN
                    panel = Work + pid * K * BN
                    end = row + count
                    compact_panel_tile(
                        A,
                        panel,
                        Output,
                        row,
                        col,
                        pid,
                        K,
                        PANEL_STRIDE,
                        PANEL_ROWS,
                        BN,
                        True,
                        RowEnd=end,
                        K_MAJOR=K_MAJOR,
                    )
                    for start in range(PANEL_ROWS, count, 64):
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row + start,
                            col,
                            pid,
                            K,
                            PANEL_STRIDE,
                            64,
                            BN,
                            RowEnd=end,
                            K_MAJOR=K_MAJOR,
                        )
                    sync_ring_set("cube", "vector", 3)
        elif K == 256 and BN == 256:
            if EXPERT_OUTER:
                for cube_expert in range(pid, E, GRID):
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        for col_idx in range(COLS):
                            cube_col = col_idx * 256
                            cube_stage = (pid * STAGES + cube_iteration % STAGES) * (
                                256 * 256
                            )
                            resident_down_panel(
                                A,
                                Work + cube_stage,
                                Output,
                                cube_begin,
                                cube_col,
                                cube_count,
                                pid,
                                N,
                                FIRST=True,
                                K_MAJOR=K_MAJOR,
                            )
                            sync_ring_set("cube", "vector", 3)
                            cube_iteration += 1
            else:
                for cube_task in range(pid, E * COLS, GRID):
                    cube_expert = cube_task // COLS
                    cube_col = cube_task % COLS * 256
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        _sync_full_panel_wait(cube_iteration, FULL_PANEL)
                        cube_stage = (pid * STAGES + cube_iteration % STAGES) * (
                            256 * 256
                        )
                        resident_down_panel(
                            A,
                            Work + cube_stage,
                            Output,
                            cube_begin,
                            cube_col,
                            cube_count,
                            pid,
                            N,
                            FIRST=not FULL_PANEL,
                            K_MAJOR=K_MAJOR,
                        )
                        _sync_full_panel_release(cube_iteration, FULL_PANEL)
                        cube_iteration += 1
        elif BM == 32:
            # Consume only this expert's 32-row-aligned range.
            FIRST_STREAM: tl.constexpr = not FULL_PANEL
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                col = task % COLS * BN
                count = tl.load(Counts + expert)
                if count > 0:
                    row = tl.load(Offsets + expert)
                    remaining = tl.cdiv(count, 32) * 32
                    _sync_full_panel_wait(cube_iteration, FULL_PANEL)
                    panel = Work + (pid * STAGES + cube_iteration % STAGES) * BN * K
                    if remaining >= 128:
                        first_rows = 128
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            128,
                            BN,
                            FIRST_STREAM,
                            K_MAJOR=K_MAJOR,
                        )
                    elif remaining >= 64:
                        first_rows = 64
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            64,
                            BN,
                            FIRST_STREAM,
                            K_MAJOR=K_MAJOR,
                        )
                    else:
                        first_rows = 32
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            32,
                            BN,
                            FIRST_STREAM,
                            K_MAJOR=K_MAJOR,
                        )
                    row += first_rows
                    remaining -= first_rows
                    while remaining >= 128:
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            128,
                            BN,
                            K_MAJOR=K_MAJOR,
                        )
                        row += 128
                        remaining -= 128
                    if remaining >= 64:
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            64,
                            BN,
                            K_MAJOR=K_MAJOR,
                        )
                        row += 64
                        remaining -= 64
                    if remaining:
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            32,
                            BN,
                            K_MAJOR=K_MAJOR,
                        )
                    _sync_full_panel_release(cube_iteration, FULL_PANEL)
                    cube_iteration += 1
        elif EXPERT_OUTER:
            for cube_expert in range(pid, E, GRID):
                cube_count = tl.load(Counts + cube_expert)
                if cube_count > 0:
                    cube_begin = tl.load(Offsets + cube_expert)
                    for col_idx in range(COLS):
                        cube_col = col_idx * BN
                        cube_stage = (pid * STAGES + cube_iteration % STAGES) * BN * K
                        project_panel_rows(
                            A,
                            Work + cube_stage,
                            Output,
                            cube_begin,
                            cube_col,
                            pid,
                            cube_count,
                            K,
                            N,
                            BM,
                            BN,
                            True,
                            False,
                            K_MAJOR=K_MAJOR,
                        )
                        sync_ring_set("cube", "vector", 3)
                        cube_iteration += 1
        else:
            for cube_task in range(pid, E * COLS, GRID):
                cube_expert = cube_task // COLS
                cube_col = cube_task % COLS * BN
                cube_count = tl.load(Counts + cube_expert)
                if cube_count > 0:
                    cube_begin = tl.load(Offsets + cube_expert)
                    if FULL_PANEL and cube_iteration % 2 == 0:
                        sync_ring_wait("vector", "cube", 2)
                    elif FULL_PANEL:
                        sync_ring_wait("vector", "cube", 4)
                    cube_stage = (pid * STAGES + cube_iteration % STAGES) * BN * K
                    project_panel_rows(
                        A,
                        Work + cube_stage,
                        Output,
                        cube_begin,
                        cube_col,
                        pid,
                        cube_count,
                        K,
                        N,
                        BM,
                        BN,
                        not FULL_PANEL,
                        True,
                        K_MAJOR=K_MAJOR,
                    )
                    if FULL_PANEL and cube_iteration % 2 != 0:
                        sync_ring_set("cube", "vector", 7)
                    else:
                        sync_ring_set("cube", "vector", 3)
                    cube_iteration += 1
    with tle.scope(core_mode="vector"):
        Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
        S = streaming_weight_pointer(S, WEIGHT_OFFSET)
        sub = tle.dsa.ascend.sub_vec_id()
        VBN: tl.constexpr = BN // 2
        vector_iteration = 0
        if CHUNK_RING:
            _vector_chunk_ring_panel(
                Q, S, Counts, Work, pid, sub, E, GRID, COLS, K, WEIGHT_N, BN
            )
        elif EXPERT_OUTER:
            for vector_expert in range(pid, E, GRID):
                vector_count = tl.load(Counts + vector_expert)
                if vector_count > 0:
                    for col_idx in range(COLS):
                        vector_col = col_idx * BN + sub * VBN
                        decode_expert_panel(
                            Q,
                            S,
                            Work,
                            vector_expert,
                            vector_col,
                            pid,
                            sub,
                            vector_iteration,
                            WEIGHT_N,
                            K,
                            BN,
                            STAGES,
                            False,
                            BITS,
                            RAW_DECODE=RAW_DECODE,
                        )
                        vector_iteration += 1
        else:
            projection_tile = 0
            for vector_task in range(pid, E * COLS, GRID):
                vector_expert = vector_task // COLS
                if GateCache is not None:
                    vector_col = vector_task % COLS * VBN + sub * (N // 2)
                else:
                    vector_col = vector_task % COLS * BN + sub * VBN
                vector_count = tl.load(Counts + vector_expert)
                if vector_count > 0:
                    decode_expert_panel(
                        Q,
                        S,
                        Work,
                        vector_expert,
                        vector_col,
                        pid,
                        sub,
                        vector_iteration,
                        WEIGHT_N,
                        K,
                        BN,
                        STAGES,
                        FULL_PANEL,
                        BITS,
                        GATE_STRIDE=N // 2 if GateCache is not None else 0,
                        RAW_DECODE=RAW_DECODE,
                    )
                    vector_iteration += 1
                    if GateCache is not None:
                        ns = tl.arange(0, triton.next_power_of_2(VBN))
                        begin = tl.load(Offsets + vector_expert)
                        col = vector_task % COLS * VBN
                        rows = sub * 64 + tl.arange(0, 64)
                        tile_offsets = rows[:, None] * BN + ns[None, :]
                        for start in range(0, vector_count, 128):
                            tle.dsa.ascend.sync_block_wait(
                                "cube",
                                "vector",
                                5,
                                sender_pipe=al.PIPE.PIPE_FIX,
                                receiver_pipe=al.PIPE.PIPE_MTE2,
                            )
                            cache_tile = (
                                GateCache + (pid * 2 + (projection_tile & 1)) * 128 * BN
                            )
                            gate = tl.load(cache_tile + tile_offsets).to(tl.float32)
                            up = tl.load(cache_tile + tile_offsets + VBN).to(tl.float32)
                            activated = silu_mul(gate, up)
                            tle.dsa.ascend.sync_block_set(
                                "vector",
                                "cube",
                                6,
                                sender_pipe=al.PIPE.PIPE_MTE2,
                                receiver_pipe=al.PIPE.PIPE_FIX,
                            )
                            tl.store(
                                Output
                                + (begin + start + rows[:, None]) * (N // 2)
                                + col
                                + ns[None, :],
                                activated.to(Output.dtype.element_ty),
                                start + rows[:, None] < vector_count,
                            )
                            projection_tile += 1
        if not CHUNK_RING:
            if FULL_PANEL:
                for turn in range(
                    tl.maximum(vector_iteration - STAGES, 0), vector_iteration
                ):
                    if turn % 2 == 0:
                        sync_ring_wait("cube", "vector", 3)
                    else:
                        sync_ring_wait("cube", "vector", 7)
            else:
                drain_weight_ring(vector_iteration, STAGES)


@triton.jit(do_not_specialize=["E", "GRID", "WEIGHT_OFFSET", "CORE_PADDING"])
def stream_panel_kernel(
    A,
    Q,
    S,
    Counts,
    Offsets,
    Work,
    Output,
    K: tl.constexpr,
    N: tl.constexpr,
    WEIGHT_N: tl.constexpr,
    E,
    GRID,
    WEIGHT_OFFSET=0,
    CORE_PADDING=0,
    RAW_CUBE: tl.constexpr = False,
):
    # Compact-row streaming K128 4-stage ring (5 MiB total across 20 cores).
    # Avoids 40-140 MiB full-panel L2 thrashing when experts hold ~1 M128 tile.
    tl.static_assert(K % 256 == 0 and N % 256 == 0)
    pid = tl.program_id(0)
    COLS: tl.constexpr = N // 256
    Work_base = Work
    w_base_off = pid.to(tl.int64) * CORE_PADDING
    Work = Work + pid * CORE_PADDING
    with tle.scope(core_mode="cube"):
        iteration = 0
        if RAW_CUBE:
            tl.static_assert(A.dtype.element_ty == tl.bfloat16)
            ensure_cube_mix_mode(A, Output)
            K_SLABS: tl.constexpr = K // 128
            tile_step = 0
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                count = tl.load(Counts + expert)
                if count > 0:
                    begin = tl.load(Offsets + expert)
                    col = task % COLS * 256
                    for start in range(0, count, 128):
                        valid_m = tl.minimum(count - start, 128)
                        m_pad = ((valid_m + 15) // 16) * 16
                        row64 = (begin + start).to(tl.int64)
                        wait_prev = tl.where(tile_step > 0, 1, 0)
                        for kb in range(K_SLABS):
                            sync_ring_wait("vector", "cube", 2)
                            stage_off = w_base_off + (
                                pid.to(tl.int64) * 4 + (iteration & 3)
                            ) * (256 * 128)
                            marlin_cube_stream_k128(
                                A,
                                Work_base,
                                row64 * K + kb * 128,
                                stage_off,
                                valid_m,
                                m_pad,
                                K,
                                256,
                                0,
                                kb,
                                K_SLABS,
                                wait_prev,
                            )
                            sync_ring_set("cube", "vector", 3)
                            iteration += 1
                        marlin_cube_fixpipe(
                            Output,
                            row64 * N + col,
                            valid_m,
                            m_pad,
                            256,
                            N,
                            0,
                        )
                        tile_step += 1
            if tile_step > 0:
                marlin_cube_drain_fix(Output)
        else:
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                count = tl.load(Counts + expert)
                if count > 0:
                    begin = tl.load(Offsets + expert)
                    col = task % COLS * 256
                    end = begin + count
                    for start in range(0, count, 128):
                        remaining = count - start
                        if remaining <= 32:
                            iteration = cube_tile_pair(
                                A,
                                Work,
                                Output,
                                begin + start,
                                col,
                                pid,
                                iteration,
                                K,
                                N,
                                32,
                                256,
                                RowEnd=end,
                                USE_BLOCK_PTR=True,
                                K_MAJOR=True,
                            )
                        elif remaining <= 64:
                            iteration = cube_tile_pair(
                                A,
                                Work,
                                Output,
                                begin + start,
                                col,
                                pid,
                                iteration,
                                K,
                                N,
                                64,
                                256,
                                RowEnd=end,
                                USE_BLOCK_PTR=True,
                                K_MAJOR=True,
                            )
                        else:
                            iteration = cube_tile_pair(
                                A,
                                Work,
                                Output,
                                begin + start,
                                col,
                                pid,
                                iteration,
                                K,
                                N,
                                128,
                                256,
                                RowEnd=end,
                                USE_BLOCK_PTR=True,
                                K_MAJOR=True,
                            )
    with tle.scope(core_mode="vector"):
        Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
        S = streaming_weight_pointer(S, WEIGHT_OFFSET)
        sub = tle.dsa.ascend.sub_vec_id()
        iteration = 0
        for task in range(pid, E * COLS, GRID):
            expert = task // COLS
            count = tl.load(Counts + expert)
            if count > 0:
                col = task % COLS * 256
                for _ in range(0, count, 128):
                    iteration = dequantize_k_stages(
                        Q,
                        S,
                        Work,
                        expert,
                        col,
                        pid,
                        sub,
                        iteration,
                        WEIGHT_N,
                        K,
                        256,
                        8,
                        K_MAJOR=True,
                    )
        drain_weight_ring(iteration, 4)


@triton.jit
def _decode_strip_nmajor(
    Q,
    S,
    Matrix,
    expert,
    strip_col,
    slot,
    vp,
    n_vecs,
    K: tl.constexpr,
    N: tl.constexpr,
    STRIP_N: tl.constexpr,
    RAW_DECODE: tl.constexpr = False,
):
    N_PANELS: tl.constexpr = STRIP_N // 256
    HALF_COLS: tl.constexpr = STRIP_N // 128
    TOTAL_JOBS: tl.constexpr = HALF_COLS * (K // 128)
    r_idx = tl.arange(0, 128)
    c_idx = tl.arange(0, 128)
    expert64 = tl.full((), 0, tl.int64) + expert
    slot_base = (tl.full((), 0, tl.int64) + slot) * N_PANELS * K * 256
    for job in range(vp, TOTAL_JOBS, n_vecs):
        kb = job // HALF_COLS
        col_half = job % HALF_COLS
        p_idx = col_half // 2
        half = col_half % 2
        col = strip_col + col_half * 128
        weight = load_weight_tile(
            Q,
            S,
            expert64,
            col,
            kb,
            N,
            K,
            128,
            8,
            RAW_DECODE=RAW_DECODE,
        )
        dst_off = (
            slot_base
            + p_idx.to(tl.int64) * K * 256
            + kb.to(tl.int64) * 256 * 128
            + (half * 128 + r_idx[:, None]) * 128
            + c_idx[None, :]
        )
        tl.store(Matrix + dst_off, weight)


@triton.jit
def _fused_w2_dot_tile(
    A,
    panel_ptr,
    Output,
    row,
    col,
    RowEnd,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
):
    # Consume N-major decoded slabs [K // 128, 256, 128] directly via column-major
    # block pointers (order=(0, 1)) without Vector transpose.
    acc = tl.full((BM, 256), 0, tl.float32)
    for pair in range(K // 256):
        k0 = pair * 256
        k1 = k0 + 128
        a0 = load_a_tile(A, row, k0, K, BM, RowEnd, USE_BLOCK_PTR=True)
        b0 = tl.load(
            tl.make_block_ptr(
                panel_ptr + (pair * 2) * (256 * 128),
                (128, 256),
                (1, 128),
                (0, 0),
                (128, 256),
                (0, 1),
            )
        )
        a1 = load_a_tile(A, row, k1, K, BM, RowEnd, USE_BLOCK_PTR=True)
        b1 = tl.load(
            tl.make_block_ptr(
                panel_ptr + (pair * 2 + 1) * (256 * 128),
                (128, 256),
                (1, 128),
                (0, 0),
                (128, 256),
                (0, 1),
            )
        )
        if BM >= 96:
            al.compile_hint(a0, "dot_pad_only_k")
            al.compile_hint(a1, "dot_pad_only_k")
        acc = tl.dot(a0, b0, acc)
        acc = tl.dot(a1, b1, acc)
    dst = tl.make_block_ptr(
        Output + row * N + col,
        (RowEnd - row, 256),
        (N, 1),
        (0, 0),
        (BM, 256),
        (1, 0),
    )
    tl.store(dst, acc.to(Output.dtype.element_ty), boundary_check=(0,))


@triton.jit
def _fused_w2_dot_segment(
    A,
    panel_ptr,
    Output,
    begin,
    row_start,
    seg_cnt,
    seg_end,
    col,
    K: tl.constexpr,
    N: tl.constexpr,
):
    for local_m in range(0, seg_cnt, 128):
        cur_row = begin + row_start + local_m
        rem = seg_cnt - local_m
        if rem <= 32:
            _fused_w2_dot_tile(A, panel_ptr, Output, cur_row, col, seg_end, K, N, 32)
        elif rem <= 64:
            _fused_w2_dot_tile(A, panel_ptr, Output, cur_row, col, seg_end, K, N, 64)
        else:
            _fused_w2_dot_tile(A, panel_ptr, Output, cur_row, col, seg_end, K, N, 128)


@triton.jit(do_not_specialize=["E", "GRID", "WEIGHT_OFFSET"])
def fused_expert_matrix_w2_kernel(
    A,
    Q,
    S,
    Matrix,
    Counts,
    Offsets,
    Output,
    K: tl.constexpr,
    N: tl.constexpr,
    STRIP_N: tl.constexpr,
    E,
    GRID,
    WEIGHT_OFFSET=0,
    RAW_DECODE: tl.constexpr = False,
    RAW_CUBE: tl.constexpr = True,
):
    # Single-launch double-buffered N-major strip GEMM for wide-K low-E W2
    # (e.g. Mixtral M=1024/4096/16384): 40 AIVs decode strip s+1 directly into
    # Matrix[nxt] (no tl.trans) while 20 AICs project strip s via either
    # 4-bank L1 TLE Cube GEMM (RAW_CUBE=True) or pure tl.dot (RAW_CUBE=False).
    tl.static_assert(K % 256 == 0 and N % STRIP_N == 0 and STRIP_N % 256 == 0)
    pid = tl.program_id(0)
    N_PANELS: tl.constexpr = STRIP_N // 256
    NUM_STRIPS_PER_E: tl.constexpr = N // STRIP_N
    TOTAL_STRIPS = E * NUM_STRIPS_PER_E
    Matrix_base = Matrix
    with tle.scope(core_mode="cube"):
        if RAW_CUBE:
            tl.static_assert(A.dtype.element_ty == tl.bfloat16)
            ensure_cube_mix_mode(A, Output)
            cube_ran = 0
            # Wait for Vector prologue to finish decoding strip 0 into Matrix[0].
            tle.dsa.ascend.sync_block_all("all", 10)
            for s in range(TOTAL_STRIPS):
                cur = s & 1
                cur_e = s // NUM_STRIPS_PER_E
                cur_sc = (s % NUM_STRIPS_PER_E) * STRIP_N
                count = tl.load(Counts + cur_e)
                if count > 0:
                    begin = tl.load(Offsets + cur_e)
                    blk = tl.where(count <= 320, 16, tl.where(count <= 1280, 64, 128))
                    m_blocks = (count + blk - 1) // blk
                    total_blocks = N_PANELS * m_blocks
                    lo = (pid * total_blocks) // GRID
                    hi = ((pid + 1) * total_blocks) // GRID
                    for p_idx in range(N_PANELS):
                        p_lo = p_idx * m_blocks
                        p_hi = p_lo + m_blocks
                        seg_lo = tl.maximum(lo, p_lo)
                        seg_hi = tl.minimum(hi, p_hi)
                        if seg_lo < seg_hi:
                            row_start = (seg_lo - p_lo) * blk
                            row_end = tl.minimum((seg_hi - p_lo) * blk, count)
                            seg_cnt = row_end - row_start
                            row64 = (begin + row_start).to(tl.int64)
                            panel_off = (
                                (cur.to(tl.int64) * N_PANELS + p_idx.to(tl.int64))
                                * K
                                * 256
                            )
                            marlin_cube_panel_all_rows(
                                A,
                                Matrix_base,
                                Output,
                                row64 * K,
                                panel_off,
                                row64 * N + cur_sc + p_idx * 256,
                                seg_cnt,
                                K,
                                256,
                                N,
                                1,
                                tl.where(cube_ran > 0, 1, 0),
                                0,
                            )
                            cube_ran += 1
                tle.dsa.ascend.sync_block_all("all", 10)
            if cube_ran > 0:
                marlin_cube_drain_fix(Output)
        else:
            tle.dsa.ascend.sync_block_all("all", 10)
            for s in range(TOTAL_STRIPS):
                cur = s & 1
                cur_e = s // NUM_STRIPS_PER_E
                cur_sc = (s % NUM_STRIPS_PER_E) * STRIP_N
                count = tl.load(Counts + cur_e)
                if count > 0:
                    begin = tl.load(Offsets + cur_e)
                    blk = tl.where(count <= 320, 16, tl.where(count <= 1280, 64, 128))
                    m_blocks = (count + blk - 1) // blk
                    total_blocks = N_PANELS * m_blocks
                    lo = (pid * total_blocks) // GRID
                    hi = ((pid + 1) * total_blocks) // GRID
                    for p_idx in range(N_PANELS):
                        p_lo = p_idx * m_blocks
                        p_hi = p_lo + m_blocks
                        seg_lo = tl.maximum(lo, p_lo)
                        seg_hi = tl.minimum(hi, p_hi)
                        if seg_lo < seg_hi:
                            row_start = (seg_lo - p_lo) * blk
                            row_end = tl.minimum((seg_hi - p_lo) * blk, count)
                            seg_cnt = row_end - row_start
                            seg_end = begin + row_end
                            panel_ptr = (
                                Matrix_base
                                + (cur.to(tl.int64) * N_PANELS + p_idx.to(tl.int64))
                                * K
                                * 256
                            )
                            col = cur_sc + p_idx * 256
                            _fused_w2_dot_segment(
                                A,
                                panel_ptr,
                                Output,
                                begin,
                                row_start,
                                seg_cnt,
                                seg_end,
                                col,
                                K,
                                N,
                            )
                tle.dsa.ascend.sync_block_all("all", 10)
    with tle.scope(core_mode="vector"):
        Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
        S = streaming_weight_pointer(S, WEIGHT_OFFSET)
        sub = tle.dsa.ascend.sub_vec_id()
        vp = pid * 2 + sub
        n_vecs = 2 * GRID
        if TOTAL_STRIPS > 0:
            if tl.load(Counts) > 0:
                _decode_strip_nmajor(
                    Q,
                    S,
                    Matrix,
                    0,
                    0,
                    0,
                    vp,
                    n_vecs,
                    K,
                    N,
                    STRIP_N,
                    RAW_DECODE=RAW_DECODE,
                )
        tle.dsa.ascend.sync_block_all("all", 10)
        for s in range(TOTAL_STRIPS):
            nxt = (s & 1) ^ 1
            ns = s + 1
            if ns < TOTAL_STRIPS:
                nxt_e = ns // NUM_STRIPS_PER_E
                nxt_sc = (ns % NUM_STRIPS_PER_E) * STRIP_N
                if tl.load(Counts + nxt_e) > 0:
                    _decode_strip_nmajor(
                        Q,
                        S,
                        Matrix,
                        nxt_e,
                        nxt_sc,
                        nxt,
                        vp,
                        n_vecs,
                        K,
                        N,
                        STRIP_N,
                        RAW_DECODE=RAW_DECODE,
                    )
            tle.dsa.ascend.sync_block_all("all", 10)


@triton.jit(do_not_specialize=["expert", "WEIGHT_OFFSET"])
def decode_expert_matrix(
    Q,
    S,
    B,
    Counts,
    expert,
    K: tl.constexpr,
    N: tl.constexpr,
    WEIGHT_OFFSET=0,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_MATRIX: tl.constexpr = False,
):
    Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
    S = streaming_weight_pointer(S, WEIGHT_OFFSET)
    if tl.load(Counts + expert) > 0:
        index = tl.arange(0, 128)
        for job in range(tl.program_id(0), (K // 128) * (N // 128), tl.num_programs(0)):
            group = job // (N // 128)
            col_tile = job % (N // 128)
            col = col_tile * 128
            weight = load_weight_tile(
                Q,
                S,
                tl.cast(expert, tl.int64),
                col,
                group,
                N,
                K,
                128,
                8,
                RAW_DECODE=RAW_DECODE,
            )
            if CONTIG_MATRIX:
                # Tiled [N // 128, K, 128]: one contiguous 32 KiB store per 128x128 tile.
                tl.store(
                    B
                    + (col_tile.to(tl.int64) * K + group * 128 + index[:, None]) * 128
                    + index[None, :],
                    tl.trans(weight),
                )
            else:
                tl.store(
                    B + (group * 128 + index[:, None]) * N + col + index[None, :],
                    tl.trans(weight),
                )


@triton.jit
def expert_matrix_tile(
    A,
    B,
    Output,
    row,
    col,
    valid,
    K: tl.constexpr,
    N: tl.constexpr,
    FULL: tl.constexpr,
    CONTIG_MATRIX: tl.constexpr = False,
):
    rows = tl.arange(0, 128)
    reduction = tl.arange(0, 256)
    if CONTIG_MATRIX:
        cols128 = tl.arange(0, 128)
        acc0 = tl.full((128, 128), 0, tl.float32)
        acc1 = tl.full((128, 128), 0, tl.float32)
        b0_base = B + (col // 128).to(tl.int64) * K * 128
        b1_base = b0_base + K * 128
        for block in tl.range(K // 256):
            start = block * 256
            ap = A + (row + rows[:, None]) * K + start + reduction[None, :]
            if FULL:
                a = tl.load(ap)
            else:
                tail = tl.make_block_ptr(
                    A + row * K, (valid, K), (K, 1), (0, start), (128, 256), (1, 0)
                )
                a = tl.load(tail, boundary_check=(0,), padding_option="zero")
            b0 = tl.load(
                b0_base + (start + reduction[:, None]) * 128 + cols128[None, :]
            )
            b1 = tl.load(
                b1_base + (start + reduction[:, None]) * 128 + cols128[None, :]
            )
            al.compile_hint(a, "dot_pad_only_k")
            al.compile_hint(b0, "dot_pad_only_k")
            al.compile_hint(b1, "dot_pad_only_k")
            acc0 = tl.dot(a, b0, acc0)
            acc1 = tl.dot(a, b1, acc1)
        if FULL:
            tl.store(
                Output + (row + rows[:, None]) * N + col + cols128[None, :],
                acc0.to(Output.dtype.element_ty),
            )
            tl.store(
                Output + (row + rows[:, None]) * N + col + 128 + cols128[None, :],
                acc1.to(Output.dtype.element_ty),
            )
        else:
            tail0 = tl.make_block_ptr(
                Output + row * N, (valid, N), (N, 1), (0, col), (128, 128), (1, 0)
            )
            tail1 = tl.make_block_ptr(
                Output + row * N,
                (valid, N),
                (N, 1),
                (0, col + 128),
                (128, 128),
                (1, 0),
            )
            tl.store(tail0, acc0.to(Output.dtype.element_ty), boundary_check=(0,))
            tl.store(tail1, acc1.to(Output.dtype.element_ty), boundary_check=(0,))
    else:
        columns = tl.arange(0, 256)
        acc = tl.full((128, 256), 0, tl.float32)
        for block in tl.range(K // 256):
            start = block * 256
            ap = A + (row + rows[:, None]) * K + start + reduction[None, :]
            if FULL:
                a = tl.load(ap)
            else:
                tail = tl.make_block_ptr(
                    A + row * K, (valid, K), (K, 1), (0, start), (128, 256), (1, 0)
                )
                a = tl.load(tail, boundary_check=(0,), padding_option="zero")
            b = tl.load(B + (start + reduction[:, None]) * N + col + columns[None, :])
            al.compile_hint(a, "dot_pad_only_k")
            al.compile_hint(b, "dot_pad_only_k")
            acc = tl.dot(a, b, acc)
        cp = Output + (row + rows[:, None]) * N + col + columns[None, :]
        if FULL:
            tl.store(cp, acc.to(Output.dtype.element_ty))
        else:
            tail = tl.make_block_ptr(
                Output + row * N, (valid, N), (N, 1), (0, col), (128, 256), (1, 0)
            )
            tl.store(tail, acc.to(Output.dtype.element_ty), boundary_check=(0,))


@triton.jit
def project_expert_matrix(
    A,
    B,
    Output,
    Counts,
    Offsets,
    expert,
    K: tl.constexpr,
    N: tl.constexpr,
    CONTIG_MATRIX: tl.constexpr = False,
):
    with tle.scope(core_mode="cube"):
        count = tl.load(Counts + expert)
        start = tl.load(Offsets + expert)
        tiles_m = tl.cdiv(count, 128)
        tiles_n: tl.constexpr = N // 256
        # Adjacent Cube programs reuse the same columns of this decoded expert.
        group_m: tl.constexpr = 16
        for job in range(tl.program_id(0), tiles_m * tiles_n, tl.num_programs(0)):
            first = job // (group_m * tiles_n) * group_m
            height = tl.minimum(group_m, tiles_m - first)
            local = job % (group_m * tiles_n)
            m = first + local % height
            col = local // height * 256
            remaining = count - m * 128
            if remaining >= 128:
                expert_matrix_tile(
                    A,
                    B,
                    Output,
                    start + m * 128,
                    col,
                    128,
                    K,
                    N,
                    True,
                    CONTIG_MATRIX=CONTIG_MATRIX,
                )
            else:
                expert_matrix_tile(
                    A,
                    B,
                    Output,
                    start + m * 128,
                    col,
                    remaining,
                    K,
                    N,
                    False,
                    CONTIG_MATRIX=CONTIG_MATRIX,
                )


@triton.jit
def int8_grouped_projection(
    A,
    Q,
    S,
    Experts,
    Out,
    tiles,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    for job in range(tl.program_id(0), tiles, tl.num_programs(0)):
        tile = job // (N // BN)
        expert = tl.load(Experts + tile)
        if expert >= 0:
            rows = tile * BM + tl.arange(0, BM)
            cols = (job % (N // BN)) * BN + tl.arange(0, BN)
            ks = tl.arange(0, 128)
            acc = tl.full((BM, BN), 0, tl.float32)
            for group in range(K // 128):
                a = tl.load(
                    A + rows[:, None].to(tl.int64) * K + group * 128 + ks[None, :]
                )
                weight_rows = (expert.to(tl.int64) * (K // 128) + group) * N + cols
                codes = tl.load(Q + weight_rows[:, None] * 128 + ks[None, :]).to(
                    tl.int8, bitcast=True
                )
                scale = tl.load(S + weight_rows)
                weight = codes.to(tl.float16) * scale[:, None]
                acc = tl.dot(a, tl.trans(weight), acc=acc)
            tl.store(
                Out + rows[:, None].to(tl.int64) * N + cols[None, :], acc.to(tl.float16)
            )


def _gemm_env_int(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def expert_panel_stages(k, n, bm, e, cores, *, wide_input=False, fuse_swiglu=False):
    """Select buffering for a K x N projection, before any fused SwiGLU."""
    expert_outer = k <= 512 and bm != 32
    # Full panels use distinct ready/release flags for the two stages.
    full_w1 = (
        k == 4096
        and n == 512
        and bm in (32, 128)
        and e >= cores
        and not wide_input
        and not fuse_swiglu
        and _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_FULL_W1", 0) != 0
    )
    full_panel = full_w1 or (
        bm == 128
        and k % 1024 == 0
        and n % 1024 == 0
        and e >= cores
        and not wide_input
        and not fuse_swiglu
    )
    stages = 2 if expert_outer or full_panel else 1
    return stages, expert_outer, full_panel


def grouped_quantized_gemm(
    a,
    w,
    s,
    experts,
    out,
    bm,
    bits=4,
    counts=None,
    offsets=None,
    tail_tiles=False,
    expert_panel=False,
    routes=None,
    topk=1,
    fuse_swiglu=False,
    panel_rows=0,
    portable_int8=False,
    stream_panel=False,
    full_panel_override=False,
):
    n, k = out.shape[1], a.shape[1]
    cores = get_device_core_counts(a.device)[0]
    raw_decode = supports_raw_decode()
    raw_cube_mode = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_RAW_CUBE", 1)
    raw_cube_avail = (
        raw_cube_mode != 0 and marlin_cube_available() and a.dtype == torch.bfloat16
    )
    mixtral_opt = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_MIXTRAL_OPT", 1) != 0
    contig_bn512_en = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_CONTIG_BN512", 1) != 0
    cross_prefetch_en = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_CROSS_PREFETCH", 1) != 0
    raw_stream_cube = (
        raw_cube_avail
        and _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_RAW_STREAM_CUBE", 1) != 0
    )
    raw_panel_cube_mode = _gemm_env_int(
        "FLAGGEMS_ASCEND_MARLIN_RAW_PANEL_CUBE", raw_cube_mode
    )
    if portable_int8:
        # CANN allocates scratch per program. Iterate tiles on the physical cores
        # so large prefills cannot request scratch for the whole logical grid.
        tiles = (out.shape[0] // bm) * (n // 64)
        int8_grouped_projection[(min(tiles, cores),)](
            a,
            w,
            s,
            experts,
            out,
            tiles,
            n,
            k,
            bm,
            64,
            num_warps=1,
            **no_auto_blockify_kwargs(),
        )
        return
    # Each group128 weight tile is read once per projected row block.
    weight_offset = (
        weight_cache_offset(resolve_device_index(a.device))
        if bits == 8
        and (a.dtype == torch.float16 or expert_panel)
        and k % 1024 == 0
        and s.stride(1) % 1024 == 0
        else 0
    )
    core_padding = CORE_WORKSPACE_PADDING if weight_offset else 0
    if expert_panel:
        assert counts is not None and offsets is not None
        assert a.shape[0] == out.shape[0] == experts.numel() * bm
        if fuse_swiglu:
            n *= 2
        if (
            stream_panel
            and w.ndim == 5
            and not fuse_swiglu
            and k >= 1024
            and k % 256 == 0
            and n % 256 == 0
        ):
            stream_grid = min(w.shape[0] * (n // 256), cores)
            stream_work = torch.empty(
                stream_grid * (4 * 256 * 128 + core_padding),
                device=a.device,
                dtype=a.dtype,
            )
            stream_raw_opts = (
                {
                    "enable_auto_bind_sub_block": False,
                    "disable_auto_cv_work_space_manage": True,
                    "enable_legacy_insert_load_store_for_mix_cv": True,
                }
                if raw_stream_cube
                else {}
            )
            stream_panel_kernel[(stream_grid,)](
                a,
                w,
                s,
                counts,
                offsets,
                stream_work,
                out,
                k,
                n,
                s.stride(1),
                w.shape[0],
                stream_grid,
                WEIGHT_OFFSET=weight_cache_offset(resolve_device_index(a.device)),
                CORE_PADDING=core_padding,
                RAW_CUBE=raw_stream_cube,
                disable_auto_inject_block_sync=True,
                unit_flag=None if raw_stream_cube else True,
                sync_solver=None if raw_stream_cube else False,
                num_warps=1,
                enable_fp_fusion=False,
                multibuffer=False,
                **stream_raw_opts,
                **no_auto_blockify_kwargs(),
            )
            return
        panel_bn = 224 if panel_rows == 144 else 256
        panel_stages, expert_outer, full_panel = expert_panel_stages(
            k,
            n,
            bm,
            w.shape[0],
            cores,
            wide_input=bool(panel_rows),
            fuse_swiglu=fuse_swiglu,
        )
        if (
            full_panel_override
            and not expert_outer
            and not fuse_swiglu
            and not panel_rows
        ):
            panel_stages, full_panel = 2, True
        if (w.ndim == 5 or bits == 4) and k == 256 and n == 4096:
            # Two short down-projection panels fit the up-projection workspace.
            # Distribute column panels over cores with full-panel double buffering.
            panel_stages, expert_outer, full_panel = 2, False, True
        panel_grid = min(
            w.shape[0] if expert_outer else w.shape[0] * (n // panel_bn), cores
        )
        # Single-launch double-buffered N-major strip kernel for wide-K low-E W2
        # (e.g. Mixtral M=1024/4096/16384). Keeps 112 MiB L2-resident and eliminates
        # 16 sequential launches + Vector transpose.
        if (
            bits == 8
            and w.ndim == 4
            and bm == 32
            and not fuse_swiglu
            and k >= 8192
            and k % 256 == 0
            and n % 256 == 0
            and n == s.stride(1)
            and w.shape[0] < cores
            and a.shape[0] >= 512 * w.shape[0]
            and n <= panel_grid * panel_bn
            and _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_MIXTRAL_FUSED_W2", 1) != 0
        ):
            w2_strip4096 = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_W2_STRIP4096", 0) != 0
            strip_n = (
                4096
                if (w2_strip4096 and n >= 4096 and n % 4096 == 0)
                else (
                    2048
                    if (n >= 2048 and n % 2048 == 0)
                    else (1024 if (n >= 1024 and n % 1024 == 0) else n)
                )
            )
            if w2_strip4096 or 2 * strip_n <= panel_grid * panel_bn:
                matrix = torch.empty(
                    (2, strip_n // 256, k // 128, 256, 128),
                    device=a.device,
                    dtype=a.dtype,
                )
                fused_w2_raw_opts = (
                    {
                        "enable_auto_bind_sub_block": False,
                        "disable_auto_cv_work_space_manage": True,
                        "enable_legacy_insert_load_store_for_mix_cv": True,
                    }
                    if raw_cube_avail
                    else {}
                )
                fused_expert_matrix_w2_kernel[(cores,)](
                    a,
                    w,
                    s,
                    matrix,
                    counts,
                    offsets,
                    out,
                    k,
                    n,
                    strip_n,
                    w.shape[0],
                    cores,
                    WEIGHT_OFFSET=weight_offset,
                    RAW_DECODE=raw_decode,
                    RAW_CUBE=raw_cube_avail,
                    disable_auto_inject_block_sync=True,
                    unit_flag=None if raw_cube_avail else True,
                    sync_solver=None if raw_cube_avail else False,
                    num_warps=1,
                    enable_fp_fusion=False,
                    multibuffer=False,
                    **fused_w2_raw_opts,
                    **no_auto_blockify_kwargs(),
                )
                return
        # For a long reduction with many rows per expert, the existing panel
        # budget can hold one complete decoded matrix. Reuse it across row tiles.
        if (
            bm == 32
            and not fuse_swiglu
            and k >= 8192
            and k % 256 == 0
            and n % 256 == 0
            and n == s.stride(1)
            and w.shape[0] < cores
            and a.shape[0] >= 512 * w.shape[0]
            and n <= panel_grid * panel_bn
            and bits == 8
            and (
                a.dtype == torch.float16 or (mixtral_opt and a.dtype == torch.bfloat16)
            )
        ):
            contig_matrix = mixtral_opt
            matrix = torch.empty(
                (n // 128, k, 128) if contig_matrix else (k, n),
                device=a.device,
                dtype=a.dtype,
            )
            for expert in range(w.shape[0]):
                decode_expert_matrix[(2 * cores,)](
                    w,
                    s,
                    matrix,
                    counts,
                    expert,
                    k,
                    n,
                    num_warps=1,
                    multibuffer=False,
                    WEIGHT_OFFSET=weight_offset,
                    RAW_DECODE=raw_decode,
                    CONTIG_MATRIX=contig_matrix,
                    **no_auto_blockify_kwargs(),
                )
                project_expert_matrix[(cores,)](
                    a,
                    matrix,
                    out,
                    counts,
                    offsets,
                    expert,
                    k,
                    n,
                    CONTIG_MATRIX=contig_matrix,
                    unit_flag=True,
                    sync_solver=False,
                    num_warps=1,
                    multibuffer=True,
                    enable_preload=True,
                    enable_fp_fusion=False,
                    **no_auto_blockify_kwargs(),
                )
            return
        panel_work = torch.empty(
            panel_grid * (panel_stages * panel_bn * k + core_padding),
            device=a.device,
            dtype=a.dtype,
        )
        gate_cache = (
            torch.empty((panel_grid, 2, 128, panel_bn), device=a.device, dtype=a.dtype)
            if fuse_swiglu
            else None
        )
        sections = ((0, n, panel_bn),)
        if panel_rows and n % panel_bn:
            # The final narrower panel reads from the original pitched weight
            # matrix and writes into the matching columns of the output.
            tail = n % panel_bn
            sections = ((0, n - tail, panel_bn), (n - tail, tail, tail))
        for start, width, tile_n in sections:
            if width == n:
                weights, scales, destination = w, s, out
            else:
                weights = w.narrow(2, start, width)
                scales = s.narrow(2, start, width)
                destination = out.narrow(1, start, width)
            use_panel_cube = (
                raw_cube_avail
                and raw_panel_cube_mode != 0
                and not fuse_swiglu
                and tile_n <= 256
                and tile_n % 16 == 0
                and (
                    (k >= 1024 and n >= 1024)
                    if raw_panel_cube_mode == 1
                    else (k >= 512)
                )
            )
            sync_chunk = 4 if k <= 1024 else (8 if k <= 8192 else 16)
            chunk_ring_ok = (k // 128) % sync_chunk == 0 and (
                k // 128
            ) // sync_chunk <= 8
            use_chunk_ring = (
                panel_stages == 1
                and not full_panel
                and not expert_outer
                and (
                    not panel_rows
                    or (panel_rows == 96 and width == n and out.stride(0) == width)
                )
                and gate_cache is None
                and w.ndim == 5
                and tile_n == 256
                and k >= 512
                and chunk_ring_ok
                and _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_PANEL_CHUNKRING", 1) != 0
            )
            panel_raw_opts = (
                {
                    "enable_auto_bind_sub_block": False,
                    "disable_auto_cv_work_space_manage": True,
                    "enable_legacy_insert_load_store_for_mix_cv": True,
                }
                if use_panel_cube
                else {}
            )
            expert_panel_kernel[(panel_grid,)](
                a,
                weights,
                scales,
                counts,
                offsets,
                panel_work,
                destination,
                k,
                width,
                s.stride(1),
                w.shape[0],
                bm,
                tile_n,
                panel_grid,
                bits,
                panel_stages,
                expert_outer,
                GateCache=gate_cache,
                PANEL_ROWS=panel_rows,
                PANEL_STRIDE=out.stride(0),
                FULL_PANEL=full_panel,
                WEIGHT_OFFSET=weight_offset,
                RAW_DECODE=raw_decode,
                RAW_CUBE=use_panel_cube,
                CHUNK_RING=use_chunk_ring,
                disable_auto_inject_block_sync=True,
                unit_flag=None if use_panel_cube else True,
                sync_solver=None if use_panel_cube else False,
                num_warps=1,
                enable_fp_fusion=False,
                multibuffer=False,
                **panel_raw_opts,
                **no_auto_blockify_kwargs(),
            )
        return
    # Limit BN to fit two decoded BF16 weight tiles and both A tiles in L1.
    bn = min(n & -n, 512 if bits == 8 and bm <= 64 else 256, 32768 // bm)
    w1_bn256 = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_W1_BN256", 0)
    if (
        w1_bn256 > 0
        and w.ndim == 5
        and bits == 8
        and k == 4096
        and n == 512
        and bm <= 64
        and bn == 512
        and (routes is None or w1_bn256 >= 2)
    ):
        # 512 column tiles reduce wave-tail idle cores and use contiguous 32 KiB
        # MTE3 stores in the K-major double-buffered BN=256 decoder.
        bn = 256
    large_fp16 = bits == 8 and a.dtype == torch.float16 and bm == 128
    merge = (
        bm == 128
        and ((k == 256 and n == 4096) or (k == 4096 and n == 512))
        and not large_fp16
    )
    tail_tiles = tail_tiles and not large_fp16
    counts = None if large_fp16 else counts
    assert not tail_tiles or (
        bits == 8 and merge and counts is not None and offsets is not None
    )
    input_bm = bm
    if merge:
        assert offsets is not None and experts.numel() * input_bm == out.shape[0]
        bm, bn = 256, 128
    tasks = out.shape[0] // input_bm * (n // bn)
    grid = min(tasks, cores)
    if merge and k == 4096:
        grid = min(grid, 19)
    k_major = w.ndim == 5 and not merge and not tail_tiles and bn in (256, 512)
    if k_major:
        assert bits == 8 and bn in (256, 512) and not merge and not tail_tiles
        weight_offset = weight_cache_offset(resolve_device_index(a.device))
    stages = 4 if k_major or (a.dtype == torch.float16 and bn == 512) else 2
    work = torch.empty(
        (grid * (stages * (512 if tail_tiles else bn) * 128 + core_padding),),
        device=a.device,
        dtype=a.dtype,
    )
    # Wide FP16 tiles reuse L0C across projections. Use the Cube unit flags
    # for the handoff from matrix accumulation to the FIX writeback pipeline.
    wide_fp16 = (
        bits == 8 and a.dtype == torch.float16 and k % 1024 == 0 and n % 1024 == 0
    )
    use_unit_flag = wide_fp16 or (k_major and bm >= 128)
    use_contig_bn512 = contig_bn512_en and k_major and bn == 512
    use_cross_prefetch = cross_prefetch_en and k_major and not merge and not tail_tiles
    gemm_kernel[(grid,)](
        a,
        w,
        s,
        experts,
        work,
        out,
        bm,
        n,
        k,
        bn,
        tasks,
        grid,
        merge,
        bits,
        counts,
        offsets,
        tail_tiles,
        routes,
        topk,
        WEIGHT_OFFSET=weight_offset,
        K_MAJOR=k_major,
        E=w.shape[0] if offsets is not None else 0,
        RAW_DECODE=raw_decode,
        CONTIG_BN512=use_contig_bn512,
        CROSS_PREFETCH=use_cross_prefetch,
        disable_auto_inject_block_sync=True,
        unit_flag=True if use_unit_flag else None,
        sync_solver=False if use_unit_flag else None,
        CORE_PADDING=core_padding,
        num_warps=1,
        enable_fp_fusion=False,
        multibuffer=False,
        enable_preload=(
            True if bits == 8 and a.dtype == torch.float16 and bn == 512 else None
        ),
        **no_auto_blockify_kwargs(),
    )


MAX_RAW_ROUTE_EXPERTS = 512


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@triton.jit
def _lower_bounds_pow2(
    sorted_f32,
    queries_f32,
    EP: tl.constexpr,
    B: tl.constexpr,
    LOG2_B: tl.constexpr,
):
    """Vectorized lower_bound over a length-B power-of-2 sorted array (returns [0, B])."""
    tl.static_assert((1 << LOG2_B) == B)
    lo = tl.full((EP,), 0, tl.int32)
    for s in tl.static_range(LOG2_B):
        step = B >> (s + 1)
        val = tl.gather(sorted_f32, lo + (step - 1), 0)
        lo = tl.where(val < queries_f32, lo + step, lo)
    last = tl.gather(sorted_f32, lo, 0)
    return tl.where(last < queries_f32, lo + 1, lo)


@triton.jit(do_not_specialize=["R", "E", "CHUNKS"])
def count_routes(
    IDs,
    ChunkCounts,
    Inv,
    Offsets,
    R,
    E,
    CHUNKS,
    EP: tl.constexpr,
    B: tl.constexpr,
    LOG2_B: tl.constexpr,
    BM: tl.constexpr,
    WRITE_OFFSETS: tl.constexpr = False,
):
    lane = tl.arange(0, B)
    bins = tl.arange(0, EP)
    bins_f32 = bins.to(tl.float32)
    next_idx = tl.minimum(bins + 1, EP - 1)
    for chunk in range(tl.program_id(0), CHUNKS, tl.num_programs(0)):
        route = chunk * B + lane
        valid_lanes = tl.minimum(B, R - chunk * B)
        expert = tl.load(IDs + route, route < R, other=E).to(tl.int32)
        # The low bits keep routes stable within an expert. All keys fit FP32 exactly.
        key = al.sort((expert * B + lane).to(tl.float32), descending=False).to(tl.int32)
        group = key // B
        begin = _lower_bounds_pow2(group.to(tl.float32), bins_f32, EP, B, LOG2_B)
        following = tl.gather(begin.to(tl.float32), next_idx, 0).to(tl.int32)
        next_begin = tl.where(bins + 1 < E, following, valid_lanes)
        count = tl.where(bins < E, next_begin - begin, 0)
        tl.store(ChunkCounts + chunk * E + bins, count, bins < E)
        if WRITE_OFFSETS:
            padded = tl.cdiv(count, BM) * BM
            end = tl.cumsum(padded, 0)
            tl.store(Offsets + bins, end - padded, bins < E)
            tl.store(Offsets + E, tl.sum(padded, 0))
        rank = lane - tl.gather(begin.to(tl.float32), tl.minimum(group, EP - 1), 0).to(
            tl.int32
        )
        # A second on-chip sort restores input order for a contiguous GM write.
        ordered = al.sort(((key % B) * B + rank).to(tl.float32), descending=False).to(
            tl.int32
        )
        tl.store(Inv + route, ordered % B, route < R)


@triton.jit(do_not_specialize=["R", "E", "BLOCK_B", "CHUNKS", "BM"])
def count_routes_raw_kernel(
    IDs,
    ChunkCounts,
    Inv,
    Offsets,
    R,
    E,
    BLOCK_B,
    CHUNKS,
    BM,
    IS_I64: tl.constexpr,
    WRITE_OFFSETS: tl.constexpr = 0,
):
    scratch = alloc_route_count_scratch()
    for chunk in range(tl.program_id(0), CHUNKS, tl.num_programs(0)):
        raw_count_routes(
            IDs,
            ChunkCounts,
            Inv,
            Offsets,
            chunk,
            R,
            E,
            BLOCK_B,
            BM,
            IS_I64,
            WRITE_OFFSETS,
            scratch,
        )


@triton.jit(do_not_specialize=["E", "CHUNKS"])
def prefix_route_chunks(ChunkCounts, Counts, E, CHUNKS, C: tl.constexpr):
    group = tl.program_id(0) * 16 + tl.arange(0, 16)
    lane = tl.arange(0, C)
    total = tl.full((16,), 0, tl.int32)
    for start in range(0, CHUNKS, C):
        chunk = start + lane
        ptr = ChunkCounts + chunk[:, None] * E + group[None, :]
        mask = (chunk < CHUNKS)[:, None] & (group < E)[None, :]
        count = tl.load(ptr, mask, other=0)
        tl.store(ptr, total[None, :] + tl.cumsum(count, 0) - count, mask)
        total += tl.sum(count, 0)
    tl.store(Counts + group, total, group < E)


@triton.jit(do_not_specialize=["R", "E", "CHUNKS", "TILES"])
def scatter_routes(
    IDs,
    ChunkStarts,
    Offsets,
    Inv,
    Routes,
    Experts,
    R,
    E,
    EP: tl.constexpr,
    BM: tl.constexpr,
    B: tl.constexpr,
    CHUNKS,
    TILES,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    bins = tl.arange(0, EP)
    base_offsets = tl.load(Offsets + bins, bins < E, other=0)
    for chunk in range(pid, CHUNKS, nprogs):
        route = chunk * B + tl.arange(0, B)
        expert = tl.load(IDs + route, route < R, other=0).to(tl.int32)
        starts = base_offsets
        if CHUNKS > 1:
            starts = starts + tl.load(ChunkStarts + chunk * E + bins, bins < E, other=0)
        begin = tl.gather(starts.to(tl.float32, bitcast=True), expert, 0).to(
            tl.int32, bitcast=True
        )
        row = begin + tl.load(Inv + route, route < R, other=0)
        tl.store(Inv + route, row, route < R)
        if Routes is not None:
            tl.store(Routes + row, route, route < R)
    tile_lane = tl.arange(0, 64)
    for ex in range(pid, E + 1, nprogs):
        first = tl.load(Offsets + ex) // BM
        if ex < E:
            end = tl.load(Offsets + ex + 1) // BM
            expert_id = ex
        else:
            end = TILES
            expert_id = -1
        for start in range(first, end, 64):
            tile = start + tile_lane
            tl.store(Experts + tile, expert_id, tile < end)


@triton.jit(do_not_specialize=["E", "R"])
def sort_route_indices(
    IDs,
    Keys,
    Starts,
    Counts,
    Offsets,
    E,
    EP: tl.constexpr,
    R,
    B: tl.constexpr,
    BM: tl.constexpr,
    STEPS: tl.constexpr,
):
    # The composite key orders routes by expert and then by input position.
    lane = tl.arange(0, B)
    expert = tl.load(IDs + lane, lane < R, other=E).to(tl.int32)
    keys = al.sort((expert * B + lane).to(tl.float32), descending=False)
    tl.store(Keys + lane, keys.to(tl.int32), lane < R)
    bins = tl.arange(0, EP)
    lo = tl.full((EP,), 0, tl.int32)
    hi = tl.full((EP,), R, tl.int32)
    for _ in tl.static_range(STEPS):
        mid = (lo + hi) // 2
        val = tl.gather(keys, tl.minimum(mid, B - 1), 0)
        before = val < (bins * B).to(tl.float32)
        lo = tl.where((lo < hi) & before, mid + 1, lo)
        hi = tl.where(~before & (mid < hi), mid, hi)
    following = tl.gather(lo.to(tl.float32), tl.minimum(bins + 1, EP - 1), 0).to(
        tl.int32
    )
    count = tl.where(bins < E, tl.where(bins + 1 < E, following, R) - lo, 0)
    padded = tl.cdiv(count, BM) * BM
    end = tl.cumsum(padded.to(tl.float32), 0).to(tl.int32)
    tl.store(Starts + bins, lo, bins < E)
    tl.store(Counts + bins, count, bins < E)
    tl.store(Offsets + bins, end - padded, bins < E)
    tl.store(Offsets + E, tl.sum(padded, 0))


@triton.jit(do_not_specialize=["E", "TILES"])
def unpack_route_indices(
    Keys,
    Starts,
    Counts,
    Offsets,
    Routes,
    Experts,
    Inv,
    E,
    B: tl.constexpr,
    BM: tl.constexpr,
    TILES,
):
    lane = tl.arange(0, BM)
    for e in range(tl.program_id(0), E, tl.num_programs(0)):
        count = tl.load(Counts + e)
        start = tl.load(Starts + e)
        begin = tl.load(Offsets + e)
        for i in range(tl.cdiv(count, BM)):
            off = i * BM + lane
            route = tl.load(Keys + start + off, off < count, other=0) % B
            tl.store(Routes + begin + off, route, off < count)
            tl.store(Inv + route, begin + off, off < count)
            tl.store(Experts + begin // BM + i, e)
    if tl.program_id(0) == 0:
        used = tl.load(Offsets + E) // BM
        for i in range(used, TILES, 128):
            cols = i + tl.arange(0, 128)
            tl.store(Experts + cols, -1, cols < TILES)


def route_experts(ids, e, bm, padded, block, need_routes, sorted_routes=False):
    r = ids.numel()
    chunks = triton.cdiv(r, block)
    ep = max(32, triton.next_power_of_2(e))
    options = {"device": ids.device, "dtype": torch.int32}
    counts = torch.empty(e, **options)
    offsets = torch.empty(e + 1, **options)
    routes = torch.empty(padded, **options) if need_routes else None
    experts = torch.empty(padded // bm, **options)
    inv = torch.empty(r, **options)
    raw_route = _env_int("FLAGGEMS_ASCEND_MARLIN_RAW_ROUTE", 1)
    if sorted_routes and raw_route >= 2 and r >= 128 and supports_raw_decode():
        sorted_routes = False
    if sorted_routes:
        size = triton.next_power_of_2(r)
        keys = torch.empty(r, **options)
        starts = torch.empty(e, **options)
        sort_route_indices[(1,)](
            ids,
            keys,
            starts,
            counts,
            offsets,
            e,
            ep,
            r,
            size,
            bm,
            size.bit_length(),
            num_warps=1,
            multibuffer=False,
            **no_auto_blockify_kwargs(),
        )
        unpack_route_indices[(min(e, get_device_core_counts(ids.device)[1]),)](
            keys,
            starts,
            counts,
            offsets,
            routes,
            experts,
            inv,
            e,
            size,
            bm,
            padded // bm,
            num_warps=1,
            multibuffer=False,
            **no_auto_blockify_kwargs(),
        )
        return routes, counts, offsets, experts, inv
    chunk_counts = torch.empty((chunks, e), **options) if chunks > 1 else counts
    vector_cores = get_device_core_counts(ids.device)[1]
    write_offsets = chunks == 1
    if (
        raw_route != 0
        and supports_raw_decode()
        and r > 0
        and e <= MAX_RAW_ROUTE_EXPERTS
        and block <= 1024
        and ids.is_contiguous()
        and ids.dtype in (torch.int32, torch.int64)
    ):
        is_i64 = ids.dtype == torch.int64
        ids_i32 = ids.reshape(-1).view(torch.int32) if is_i64 else ids
        count_routes_raw_kernel[(min(chunks, vector_cores),)](
            ids_i32,
            chunk_counts,
            inv,
            offsets,
            r,
            e,
            block,
            chunks,
            bm,
            1 if is_i64 else 0,
            1 if write_offsets else 0,
            enable_auto_bind_sub_block=False,
            disable_auto_cv_work_space_manage=True,
            **no_auto_blockify_kwargs(),
        )
    else:
        count_routes[(min(chunks, vector_cores),)](
            ids,
            chunk_counts,
            inv,
            offsets,
            r,
            e,
            chunks,
            ep,
            block,
            block.bit_length() - 1,
            bm,
            write_offsets,
            num_warps=1,
            multibuffer=False,
            **no_auto_blockify_kwargs(),
        )
    if chunks > 1:
        prefix_route_chunks[(triton.cdiv(e, 16),)](
            chunk_counts,
            counts,
            e,
            chunks,
            min(32, triton.next_power_of_2(chunks)),
            **no_auto_blockify_kwargs(),
        )
    if not write_offsets:
        write_expert_offsets[(1,)](
            counts, offsets, e, ep, bm, **no_auto_blockify_kwargs()
        )
    scatter_grid = min(max(chunks, e + 1), vector_cores)
    scatter_routes[(scatter_grid,)](
        ids,
        chunk_counts,
        offsets,
        inv,
        routes,
        experts,
        r,
        e,
        ep,
        bm,
        block,
        chunks,
        padded // bm,
        num_warps=1,
        multibuffer=False,
        **no_auto_blockify_kwargs(),
    )
    return routes, counts, offsets, experts, inv


@triton.jit
def split_route_projection(
    X,
    Partial,
    Work,
    pid,
    R: tl.constexpr,
    T: tl.constexpr,
    GRID: tl.constexpr,
    SPLITS: tl.constexpr,
    K_MAJOR: tl.constexpr,
    CONTIG_BN512: tl.constexpr = False,
):
    # Distribute the 32 quantization groups across Cube cores for a small batch.
    KP: tl.constexpr = 4096 // SPLITS
    iteration = 0
    for task in range(pid, R * SPLITS, GRID):
        route = task // SPLITS
        activation = X + (route // T) * 4096 + (task % SPLITS) * KP
        iteration = cube_tile_pair(
            activation,
            Work,
            Partial + task * 512,
            pid * 0,
            pid * 0,
            pid,
            iteration,
            KP,
            512,
            1,
            512,
            K_MAJOR=K_MAJOR,
            CONTIG_BN512=CONTIG_BN512,
        )


@triton.jit
def decode_route_projection(
    Q,
    S,
    IDs,
    Work,
    pid,
    sub,
    R: tl.constexpr,
    GRID: tl.constexpr,
    SPLITS: tl.constexpr,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    K_MAJOR: tl.constexpr = Q.dtype.element_ty == tl.int8
    KP: tl.constexpr = 4096 // SPLITS
    iteration = 0
    for task in range(pid, R * SPLITS, GRID):
        expert = tl.load(IDs + task // SPLITS).to(tl.int32)
        group = expert.to(tl.int64) * 32 + (task % SPLITS) * (KP // 128)
        iteration = dequantize_k_stages(
            Q + group * 512 * 128,
            S + group * 512,
            Work,
            pid * 0,
            0,
            pid,
            sub,
            iteration,
            512,
            KP,
            512,
            8,
            K_MAJOR=K_MAJOR,
            RAW_DECODE=RAW_DECODE,
            CONTIG_BN512=CONTIG_BN512,
        )
    drain_weight_ring(
        iteration, 4 if K_MAJOR or Work.dtype.element_ty == tl.float16 else 2
    )


@triton.jit
def small_fused_kernel(
    X,
    Q1,
    S1,
    Q2,
    S2,
    IDs,
    P,
    EP,
    AX,
    H,
    Act,
    Z,
    W,
    O,
    K: tl.constexpr,
    N: tl.constexpr,
    M: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    PK: tl.constexpr,
    BN2: tl.constexpr,
    BITS: tl.constexpr,
    BN1: tl.constexpr,
    SPLITS: tl.constexpr = 1,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
    CROSS_PREFETCH: tl.constexpr = False,
    XScale=None,
    ActScale=None,
):
    SM: tl.constexpr = 1 if BITS == 8 else 16
    K_MAJOR: tl.constexpr = SPLITS > 1 and Q1.dtype.element_ty == tl.int8
    TILE: tl.constexpr = cube_tile_pair if BN2 == 512 else cube_tile
    ep = EP
    ax = AX
    h = H
    a = Act
    z = Z
    work = W
    pid = tl.program_id(0)
    # Every physical pair enters each barrier, including pairs with no routes.
    # Global barrier 10 is separate from the GEMM ring flags 2 and 3.
    with tle.scope(core_mode="cube"):
        if SPLITS > 1:
            split_route_projection(
                X, h, work, pid, M * T, T, G, SPLITS, K_MAJOR, CONTIG_BN512
            )
        else:
            tle.dsa.ascend.sync_block_all("all", 10)
            cube_gemm(
                ax,
                work,
                ep,
                h,
                pid,
                2 * N,
                K,
                SM,
                BN1,
                M * T * (2 * N // BN1),
                G,
                False,
                TILE,
            )
        tle.dsa.ascend.sync_block_all("all", 10)
        tle.dsa.ascend.sync_block_all("all", 10)
        cube_gemm(
            a,
            work,
            ep,
            z,
            pid,
            K,
            N,
            SM,
            BN2,
            M * T * (K // BN2),
            G,
            False,
            TILE,
            K_MAJOR=K_MAJOR,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        if SPLITS == 1:
            tle.dsa.ascend.sync_block_all("all", 10)
    with tle.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id()
        vp = pid * 2 + sub
        kk = tl.arange(0, PK)
        if SPLITS > 1:
            decode_route_projection(
                Q1,
                S1,
                IDs,
                work,
                pid,
                sub,
                M * T,
                G,
                SPLITS,
                RAW_DECODE=RAW_DECODE,
                CONTIG_BN512=CONTIG_BN512,
            )
        else:
            for route in range(vp, M * T, G * 2):
                expert = tl.load(IDs + route).to(tl.int32)
                tl.store(ep + route, expert)
                x = tl.load(X + (route // T) * K + kk, kk < K, other=0)
                tl.store(ax + route * SM * K + kk, x, kk < K)
                for row in range(1, SM):
                    tl.store(ax + (route * SM + row) * K + kk, 0, kk < K)
            tle.dsa.ascend.sync_block_all("all", 10)
            dequantize_weights(
                Q1,
                S1,
                ep,
                work,
                pid,
                sub,
                2 * N,
                K,
                BN1,
                M * T * (2 * N // BN1),
                G,
                False,
                BITS,
                RAW_DECODE=RAW_DECODE,
            )
        tle.dsa.ascend.sync_block_all("all", 10)
        for act_block in range(vp, M * T * SM * tl.cdiv(N, 256), G * 2):
            act_row = act_block // tl.cdiv(N, 256)
            act_col = act_block % tl.cdiv(N, 256) * 256 + tl.arange(0, 256)
            if SPLITS > 1:
                # Accumulate partial products in FP32, then apply the original
                # activation dtype boundary before evaluating SwiGLU in FP32.
                av = tl.full((256,), 0, tl.float32)
                bv = tl.full((256,), 0, tl.float32)
                for part in tl.static_range(SPLITS):
                    base = (act_row * SPLITS + part) * 512 + act_col
                    av += tl.load(h + base)
                    bv += tl.load(h + base + 256)
                av = av.to(X.dtype.element_ty).to(tl.float32)
                bv = bv.to(X.dtype.element_ty).to(tl.float32)
            else:
                av = tl.load(h + act_row * N * 2 + act_col, act_col < N, other=0).to(
                    tl.float32
                )
                bv = tl.load(
                    h + act_row * N * 2 + act_col + N, act_col < N, other=0
                ).to(tl.float32)
            if XScale is not None:
                xs = tl.load(XScale + act_row // T)
                av = av * xs
                bv = bv * xs
            value = silu_mul(av, bv)
            if ActScale is not None:
                va = tl.abs(value)
                amax = tl.max(tl.where(act_col < N, va, 0.0))
                has_nf = (amax != amax) | (amax > 3.3e38)
                act_s, inv_act_s = _pow2_row_scale(amax, has_nf)
                tl.store(ActScale + act_row, act_s)
                value = value * inv_act_s
            tl.store(a + act_row * N + act_col, value, act_col < N)
        tle.dsa.ascend.sync_block_all("all", 10)
        dequantize_weights(
            Q2,
            S2,
            ep,
            work,
            pid,
            sub,
            K,
            N,
            BN2,
            M * T * (K // BN2),
            G,
            False,
            BITS,
            K_MAJOR=K_MAJOR,
            RAW_DECODE=RAW_DECODE,
            CONTIG_BN512=CONTIG_BN512,
            CROSS_PREFETCH=CROSS_PREFETCH,
            ALL_ACTIVE=True,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        COLUMNS: tl.constexpr = 512 if SPLITS > 1 else 256
        for combine_block in range(vp, M * tl.cdiv(K, COLUMNS), G * 2):
            combine_row = combine_block // tl.cdiv(K, COLUMNS)
            combine_col = combine_block % tl.cdiv(K, COLUMNS) * COLUMNS + tl.arange(
                0, COLUMNS
            )
            total = tl.full((COLUMNS,), 0, tl.float32)
            for j in tl.range(T, loop_unroll_factor=T if SPLITS > 1 and T <= 8 else 1):
                restore_route = combine_row * T + j
                zv = tl.load(
                    z + restore_route * SM * K + combine_col, combine_col < K, other=0
                ).to(tl.float32)
                prob = tl.load(P + restore_route).to(tl.float32)
                if ActScale is not None:
                    prob = prob * tl.load(ActScale + restore_route)
                total = total + zv * prob
            if ActScale is not None:
                total = tl.where(total == 0.0, 0.0, total)
            tl.store(O + combine_row * K + combine_col, total, combine_col < K)
        if SPLITS == 1:
            tle.dsa.ascend.sync_block_all("all", 10)


@triton.jit
def project_route_intervals(
    A,
    Q,
    S,
    IDs,
    Work,
    Partial,
    K: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    TOP: tl.constexpr,
    GRID: tl.constexpr,
    VECTOR: tl.constexpr,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    # Partition the flattened (route, output tile, K pair) space across cores.
    # A core writes one FP32 fragment for each output tile its interval touches.
    pid = tl.program_id(0)
    K_MAJOR: tl.constexpr = Q.dtype.element_ty == tl.int8
    pairs: tl.constexpr = K // 256
    tiles: tl.constexpr = R * (N // 512)
    total: tl.constexpr = tiles * pairs
    start = pid * total // GRID
    stop = (pid + 1) * total // GRID
    iteration = 0
    for tile in range(start // pairs, tl.cdiv(stop, pairs)):
        route = tile // (N // 512)
        first_pair = tl.maximum(0, start - tile * pairs)
        stop_pair = tl.minimum(pairs, stop - tile * pairs)
        if VECTOR:
            col = (tile % (N // 512)) * 512
            expert = tl.load(IDs + route).to(tl.int32)
            offset = first_pair * 2 * N
            iteration = dequantize_k_stages(
                Q + offset * 128,
                S + offset,
                Work,
                expert,
                col,
                pid,
                tle.dsa.ascend.sub_vec_id(),
                iteration,
                N,
                K,
                512,
                8,
                groups=2 * (stop_pair - first_pair),
                K_MAJOR=K_MAJOR,
                RAW_DECODE=RAW_DECODE,
                CONTIG_BN512=CONTIG_BN512,
            )
        else:
            row = A + (route // TOP) * K
            k_offsets = tl.arange(0, 128)[None, :]
            if K_MAJOR and CONTIG_BN512:
                ki = tl.arange(0, 128)
                ni256 = tl.arange(0, 256)
                acc_l = tl.full((1, 256), 0, tl.float32)
                acc_r = tl.full((1, 256), 0, tl.float32)
                for pair in range(first_pair, stop_pair):
                    a0 = tl.load(row + pair * 256 + k_offsets)
                    sync_ring_wait("vector", "cube", 2)
                    s0 = Work + (pid * 4 + (iteration & 3)) * 128 * 512
                    b0_l = tl.load(s0 + ki[:, None] * 256 + ni256[None, :])
                    b0_r = tl.load(s0 + 32768 + ki[:, None] * 256 + ni256[None, :])
                    sync_ring_set("cube", "vector", 3)
                    a1 = tl.load(row + pair * 256 + 128 + k_offsets)
                    sync_ring_wait("vector", "cube", 2)
                    s1 = Work + (pid * 4 + ((iteration + 1) & 3)) * 128 * 512
                    b1_l = tl.load(s1 + ki[:, None] * 256 + ni256[None, :])
                    b1_r = tl.load(s1 + 32768 + ki[:, None] * 256 + ni256[None, :])
                    sync_ring_set("cube", "vector", 3)
                    acc_l = tl.dot(a0, b0_l, acc_l)
                    acc_r = tl.dot(a0, b0_r, acc_r)
                    acc_l = tl.dot(a1, b1_l, acc_l)
                    acc_r = tl.dot(a1, b1_r, acc_r)
                    iteration += 2
                tl.store(Partial + (tile + pid) * 512 + ni256[None, :], acc_l)
                tl.store(Partial + (tile + pid) * 512 + 256 + ni256[None, :], acc_r)
            else:
                acc = tl.full((1, 512), 0, tl.float32)
                for pair in range(first_pair, stop_pair):
                    a0 = tl.load(row + pair * 256 + k_offsets)
                    b0 = load_cube_weight_stage(
                        Work, pid, iteration, 512, K_MAJOR=K_MAJOR
                    )
                    a1 = tl.load(row + pair * 256 + 128 + k_offsets)
                    b1 = load_cube_weight_stage(
                        Work, pid, iteration + 1, 512, K_MAJOR=K_MAJOR
                    )
                    acc = tl.dot(a0, b0, acc)
                    acc = tl.dot(a1, b1, acc)
                    iteration += 2
                tl.store(Partial + (tile + pid) * 512 + tl.arange(0, 512)[None, :], acc)
    if VECTOR:
        drain_weight_ring(
            iteration, 4 if K_MAJOR or Work.dtype.element_ty == tl.float16 else 2
        )


@triton.jit
def read_route_projection(
    Partial,
    tile,
    lanes,
    K: tl.constexpr,
    TILES: tl.constexpr,
    GRID: tl.constexpr,
    DTYPE: tl.constexpr,
):
    # Invert the integer interval partition. Fragments for a tile are adjacent
    # at tile + core_id and are added in their original K order.
    pairs: tl.constexpr = K // 256
    total: tl.constexpr = TILES * pairs
    first = tl.cdiv((tile * pairs + 1) * GRID, total) - 1
    last = tl.cdiv((tile + 1) * pairs * GRID, total) - 1
    offset = Partial + (tile + first) * 512 + lanes
    value = tl.load(offset)
    for fragment in range(1, last - first + 1):
        value += tl.load(offset + fragment * 512)
    return value.to(DTYPE).to(tl.float32)


@triton.jit(do_not_specialize=["WEIGHT_OFFSET"])
def small_route_interval_kernel(
    X,
    Q1,
    S1,
    Q2,
    S2,
    IDs,
    Probabilities,
    Work,
    GateUp,
    Activated,
    Projected,
    Output,
    K: tl.constexpr,
    N: tl.constexpr,
    M: tl.constexpr,
    T: tl.constexpr,
    GRID: tl.constexpr,
    WEIGHT_OFFSET=0,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
    XScale=None,
    ActScale=None,
    ActF32=None,
):
    routes: tl.constexpr = M * T
    with tle.scope(core_mode="cube"):
        project_route_intervals(
            X,
            Q1,
            S1,
            IDs,
            Work,
            GateUp,
            K,
            2 * N,
            routes,
            T,
            GRID,
            False,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        if ActScale is not None:
            tle.dsa.ascend.sync_block_all("all", 10)
        tle.dsa.ascend.sync_block_all("all", 10)
        project_route_intervals(
            Activated,
            Q2,
            S2,
            IDs,
            Work,
            Projected,
            N,
            K,
            routes,
            1,
            GRID,
            False,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
    with tle.scope(core_mode="vector"):
        Q1 = streaming_weight_pointer(Q1, WEIGHT_OFFSET)
        S1 = streaming_weight_pointer(S1, WEIGHT_OFFSET)
        Q2 = streaming_weight_pointer(Q2, WEIGHT_OFFSET)
        S2 = streaming_weight_pointer(S2, WEIGHT_OFFSET)
        vector_id = 2 * tl.program_id(0) + tle.dsa.ascend.sub_vec_id()
        project_route_intervals(
            X,
            Q1,
            S1,
            IDs,
            Work,
            GateUp,
            K,
            2 * N,
            routes,
            T,
            GRID,
            True,
            RAW_DECODE=RAW_DECODE,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        lanes = tl.arange(0, 256)
        for block in range(vector_id, routes * (N // 256), 2 * GRID):
            route = block // (N // 256)
            col = block % (N // 256) * 256
            tile = route * (2 * N // 512) + col // 512
            gate = read_route_projection(
                GateUp,
                tile,
                col % 512 + lanes,
                K,
                routes * (2 * N // 512),
                GRID,
                X.dtype.element_ty,
            )
            up = read_route_projection(
                GateUp,
                tile + N // 512,
                col % 512 + lanes,
                K,
                routes * (2 * N // 512),
                GRID,
                X.dtype.element_ty,
            )
            if XScale is not None:
                xs = tl.load(XScale + route // T)
                gate = gate * xs
                up = up * xs
            val = silu_mul(gate, up)
            if ActF32 is not None:
                tl.store(ActF32 + route * N + col + lanes, val)
            else:
                tl.store(Activated + route * N + col + lanes, val)
        if ActScale is not None:
            tle.dsa.ascend.sync_block_all("all", 10)
            CHUNK: tl.constexpr = 1024
            offs = tl.arange(0, CHUNK)
            for route in range(vector_id, routes, 2 * GRID):
                amax = tl.full((), 0.0, tl.float32)
                for c0 in range(0, N, CHUNK):
                    v = tl.load(ActF32 + route * N + c0 + offs)
                    amax = tl.maximum(amax, tl.max(tl.abs(v)))
                has_nf = (amax != amax) | (amax > 3.3e38)
                act_s, inv_act_s = _pow2_row_scale(amax, has_nf)
                tl.store(ActScale + route, act_s)
                for c0 in range(0, N, CHUNK):
                    v = tl.load(ActF32 + route * N + c0 + offs)
                    tl.store(
                        Activated + route * N + c0 + offs,
                        (v * inv_act_s).to(tl.float16),
                    )
        tle.dsa.ascend.sync_block_all("all", 10)
        project_route_intervals(
            Activated,
            Q2,
            S2,
            IDs,
            Work,
            Projected,
            N,
            K,
            routes,
            1,
            GRID,
            True,
            RAW_DECODE=RAW_DECODE,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        for block in range(vector_id, M * (K // 256), 2 * GRID):
            row = block // (K // 256)
            col = block % (K // 256) * 256
            acc = tl.full((256,), 0, tl.float32)
            for slot in range(T):
                route = row * T + slot
                tile = route * (K // 512) + col // 512
                value = read_route_projection(
                    Projected,
                    tile,
                    col % 512 + lanes,
                    N,
                    routes * (K // 512),
                    GRID,
                    X.dtype.element_ty,
                )
                prob = tl.load(Probabilities + route).to(tl.float32)
                if ActScale is not None:
                    prob = prob * tl.load(ActScale + route)
                acc += value * prob
            if ActScale is not None:
                acc = tl.where(acc == 0.0, 0.0, acc)
            tl.store(Output + row * K + col + lanes, acc)


@lru_cache(maxsize=128)
def small_route_workspace_sizes(m, k, n, t, g, bits, first_columns, second_columns):
    r = m * t
    sm = 1 if bits == 8 else 16
    sizes = (
        r * sm * k,
        r * sm * 2 * n,
        r * sm * n,
        r * sm * k,
        g
        * (4 if max(first_columns, second_columns) == 512 else 2)
        * max(first_columns, second_columns)
        * GROUP_SIZE,
    )
    return sizes


def small_route_moe(x, w1, w2, s1, s2, p, ids, out, bits, fp16_compute=False):
    m, k = x.shape
    n = s1.shape[2] // 2
    t = ids.shape[1]
    g, vector_cores = get_device_core_counts(x.device)
    fp16_int8 = bits == 8 and (x.dtype == torch.float16 or fp16_compute)
    split_projection = bits == 8 and k == 4096 and n == 256
    wide_projection = (
        bits == 8
        and k % 1024 == 0
        and n % 1024 == 0
        and (fp16_int8 or supports_cann91_pipeline())
    )
    if wide_projection:
        routes = m * t
        g = min(
            g, routes * (2 * n // 512) * (k // 256), routes * (k // 512) * (n // 256)
        )
        # Each of the G-1 interval boundaries adds at most one extra fragment.
        gate_up = torch.empty(
            routes * 2 * n + (g - 1) * 512, device=x.device, dtype=torch.float32
        )
        projected = torch.empty(
            routes * k + (g - 1) * 512, device=x.device, dtype=torch.float32
        )
        use_f16 = (
            fp16_compute and s1.dtype == torch.float16 and s2.dtype == torch.float16
        )
        compute_dtype = torch.float16 if use_f16 else x.dtype
        if use_f16:
            x_in = torch.empty_like(x, dtype=torch.float16)
            x_scale = torch.empty(m, device=x.device, dtype=torch.float32)
            cast_bf16_to_fp16_rowscaled_kernel[(min(m, vector_cores),)](
                x, x_in, x_scale, m, k, num_warps=1, **no_auto_blockify_kwargs()
            )
            act_scale = torch.empty(routes, device=x.device, dtype=torch.float32)
            act_f32 = torch.empty((routes, n), device=x.device, dtype=torch.float32)
        else:
            x_in = x
            x_scale = act_scale = act_f32 = None
        activated = torch.empty((routes, n), device=x.device, dtype=compute_dtype)
        stages = 4 if fp16_int8 or w1.ndim == 5 else 2
        decode_buffer = torch.empty(
            g * stages * 512 * 128, device=x.device, dtype=compute_dtype
        )
        contig_bn512 = (
            _env_int("FLAGGEMS_ASCEND_MARLIN_CONTIG_BN512", 1) != 0
            and w1.dtype == torch.int8
        )
        small_route_interval_kernel[(g,)](
            x_in,
            w1,
            s1,
            w2,
            s2,
            ids,
            p,
            decode_buffer,
            gate_up,
            activated,
            projected,
            out,
            k,
            n,
            m,
            t,
            g,
            WEIGHT_OFFSET=weight_cache_offset(resolve_device_index(x.device)),
            RAW_DECODE=supports_raw_decode(),
            CONTIG_BN512=contig_bn512,
            XScale=x_scale,
            ActScale=act_scale,
            ActF32=act_f32,
            disable_auto_inject_block_sync=True,
            num_warps=1,
            enable_fp_fusion=False,
            multibuffer=False,
            **no_auto_blockify_kwargs(),
        )
        return
    first_columns = (
        512
        if split_projection and m * t > g // 2
        else (256 if bits == 8 or k > 4096 else GROUP_SIZE)
    )
    second_columns = min(k & -k, 512 if split_projection else 256)
    sizes = small_route_workspace_sizes(
        m, k, n, t, g, bits, first_columns, second_columns
    )
    splits = (16 if m * t <= g else 4) if split_projection else 1
    use_f16 = (
        fp16_compute
        and splits > 1
        and s1.dtype == torch.float16
        and s2.dtype == torch.float16
    )
    compute_dtype = torch.float16 if use_f16 else x.dtype
    if use_f16:
        x_in = torch.empty_like(x, dtype=torch.float16)
        x_scale = torch.empty(m, device=x.device, dtype=torch.float32)
        cast_bf16_to_fp16_rowscaled_kernel[(min(m, vector_cores),)](
            x, x_in, x_scale, m, k, num_warps=1, **no_auto_blockify_kwargs()
        )
        act_scale = torch.empty(m * t, device=x.device, dtype=torch.float32)
    else:
        x_in = x
        x_scale = act_scale = None
    if splits > 1:
        meta = ids
        buffers = [
            x_in,
            torch.empty((m * t, splits, 2 * n), device=x.device, dtype=torch.float32),
        ]
        buffers.extend(
            torch.empty(size, device=x.device, dtype=compute_dtype)
            for size in sizes[2:]
        )
    else:
        meta = torch.empty(m * t, device=x.device, dtype=torch.int32)
        buffers = [
            torch.empty(size, device=x.device, dtype=compute_dtype) for size in sizes
        ]
    contig_bn512 = (
        splits > 1
        and _env_int("FLAGGEMS_ASCEND_MARLIN_CONTIG_BN512", 1) != 0
        and w1.dtype == torch.int8
    )
    cross_prefetch = False
    small_fused_kernel[(g,)](
        x_in,
        w1,
        s1,
        w2,
        s2,
        ids,
        p,
        meta,
        *buffers,
        out,
        k,
        n,
        m,
        t,
        g,
        triton.next_power_of_2(k),
        second_columns,
        bits,
        first_columns,
        SPLITS=splits,
        RAW_DECODE=supports_raw_decode(),
        CONTIG_BN512=contig_bn512,
        CROSS_PREFETCH=cross_prefetch,
        XScale=x_scale,
        ActScale=act_scale,
        disable_auto_inject_block_sync=True,
        num_warps=1,
        enable_fp_fusion=False,
        multibuffer=False,
        **no_auto_blockify_kwargs(),
    )


@triton.jit
def _pow2_row_scale(amax, has_nf):
    """Exact power-of-2 row scale keeping values in FP16 range without host sync."""
    need = (~has_nf) & (amax > 0.0) & ((amax < 0.0625) | (amax > 64.0))
    clamped = tl.where(need, tl.maximum(tl.minimum(amax, 1.3e36), 1.0e-35), 1.0)
    exp_bits = clamped.to(tl.int32, bitcast=True) & 0x7F800000
    scale = tl.where(need, exp_bits.to(tl.float32, bitcast=True), 1.0)
    inv_bits = 0x7F000000 - exp_bits
    inv_scale = tl.where(need, inv_bits.to(tl.float32, bitcast=True), 1.0)
    return scale, inv_scale


@triton.jit(do_not_specialize=["M"])
def cast_bf16_to_fp16_rowscaled_kernel(X, Out, RowScale, M, K: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    if K <= 4096:
        PK: tl.constexpr = triton.next_power_of_2(K)
        cols = tl.arange(0, PK)
        mask = cols < K
        for row in range(pid, M, nprogs):
            r64 = row.to(tl.int64)
            v = tl.load(X + r64 * K + cols, mask, other=0.0).to(tl.float32)
            amax = tl.max(tl.where(mask, tl.abs(v), 0.0))
            has_nf = (amax != amax) | (amax > 3.3e38)
            scale, inv_scale = _pow2_row_scale(amax, has_nf)
            tl.store(RowScale + row, scale)
            tl.store(Out + r64 * K + cols, (v * inv_scale).to(tl.float16), mask)
    else:
        CHUNK: tl.constexpr = 2048
        offs = tl.arange(0, CHUNK)
        for row in range(pid, M, nprogs):
            r64 = row.to(tl.int64)
            amax = tl.full((), 0.0, tl.float32)
            for c0 in range(0, K, CHUNK):
                cols = c0 + offs
                mask = cols < K
                v = tl.load(X + r64 * K + cols, mask, other=0.0).to(tl.float32)
                amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(v), 0.0)))
                tl.store(Out + r64 * K + cols, v.to(tl.float16), mask)
            has_nf = (amax != amax) | (amax > 3.3e38)
            scale, inv_scale = _pow2_row_scale(amax, has_nf)
            tl.store(RowScale + row, scale)
            if scale != 1.0:
                for c0 in range(0, K, CHUNK):
                    cols = c0 + offs
                    mask = cols < K
                    v = tl.load(X + r64 * K + cols, mask, other=0.0).to(tl.float32)
                    tl.store(Out + r64 * K + cols, (v * inv_scale).to(tl.float16), mask)


@triton.jit(do_not_specialize=["R", "T"])
def scatter_row_scales_kernel(XScale, Inv, RowXScale, R, T):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    offs = tl.arange(0, 256)
    for base in range(pid * 256, R, nprogs * 256):
        idx = base + offs
        mask = idx < R
        pos = tl.load(Inv + idx, mask, other=0)
        s = tl.load(XScale + idx // T, mask, other=1.0)
        tl.store(RowXScale + pos, s, mask)


@triton.jit(do_not_specialize=["TOTAL", "E"])
def silu_rowscaled_fp16_kernel(
    H,
    Offsets,
    Counts,
    O,
    RowXScale,
    RowActScale,
    TOTAL,
    E,
    N: tl.constexpr,
    TileExperts=None,
    BM: tl.constexpr = 128,
    EXPERT_LOOP: tl.constexpr = False,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    if N <= 2048 and EXPERT_LOOP:
        PN: tl.constexpr = triton.next_power_of_2(N)
        RB: tl.constexpr = 16 if PN <= 256 else (8 if PN <= 1024 else 4)
        rlane = tl.arange(0, RB)
        cols = tl.arange(0, PN)
        cmask = cols < N
        for ex in range(pid, E, nprogs):
            begin = tl.load(Offsets + ex)
            count = tl.load(Counts + ex)
            end = begin + count
            for row0 in range(begin, end, RB):
                rows = row0 + rlane
                rmask = rows < end
                mask = rmask[:, None] & cmask[None, :]
                r64 = rows.to(tl.int64)[:, None]
                xs = tl.load(RowXScale + rows, rmask, other=1.0)[:, None]
                gate = (
                    tl.load(H + r64 * (2 * N) + cols[None, :], mask, other=0.0).to(
                        tl.float32
                    )
                    * xs
                )
                up = (
                    tl.load(H + r64 * (2 * N) + N + cols[None, :], mask, other=0.0).to(
                        tl.float32
                    )
                    * xs
                )
                act = silu_mul(gate, up)
                amax = tl.max(tl.abs(act), axis=1)
                has_nf = (amax != amax) | (amax > 3.3e38)
                act_s, inv_act_s = _pow2_row_scale(amax, has_nf)
                tl.store(RowActScale + rows, act_s, rmask)
                tl.store(
                    O + r64 * N + cols[None, :],
                    (act * inv_act_s[:, None]).to(tl.float16),
                    mask,
                )
    elif N <= 2048:
        active = TOTAL // N
        if Offsets is not None:
            active = tl.load(Offsets + E)
        PN: tl.constexpr = triton.next_power_of_2(N)
        RB: tl.constexpr = (
            BM
            if BM < (16 if PN <= 256 else (8 if PN <= 1024 else 4))
            else (16 if PN <= 256 else (8 if PN <= 1024 else 4))
        )
        rlane = tl.arange(0, RB)
        cols = tl.arange(0, PN)
        cmask = cols < N
        nblocks = tl.cdiv(active, RB)
        for blk in range(pid, nblocks, nprogs):
            row0 = blk * RB
            valid_end = active
            if TileExperts is not None:
                expert = tl.load(TileExperts + row0 // BM)
                valid_end = tl.load(Offsets + expert) + tl.load(Counts + expert)
            if row0 < valid_end:
                rows = row0 + rlane
                rmask = rows < valid_end
                mask = rmask[:, None] & cmask[None, :]
                r64 = rows.to(tl.int64)[:, None]
                xs = tl.load(RowXScale + rows, rmask, other=1.0)[:, None]
                gate = (
                    tl.load(H + r64 * (2 * N) + cols[None, :], mask, other=0.0).to(
                        tl.float32
                    )
                    * xs
                )
                up = (
                    tl.load(H + r64 * (2 * N) + N + cols[None, :], mask, other=0.0).to(
                        tl.float32
                    )
                    * xs
                )
                act = silu_mul(gate, up)
                amax = tl.max(tl.abs(act), axis=1)
                has_nf = (amax != amax) | (amax > 3.3e38)
                act_s, inv_act_s = _pow2_row_scale(amax, has_nf)
                tl.store(RowActScale + rows, act_s, rmask)
                tl.store(
                    O + r64 * N + cols[None, :],
                    (act * inv_act_s[:, None]).to(tl.float16),
                    mask,
                )
    else:
        active = TOTAL // N
        if Offsets is not None:
            active = tl.load(Offsets + E)
        CHUNK: tl.constexpr = 2048
        offs = tl.arange(0, CHUNK)
        for row in range(pid, active, nprogs):
            valid = True
            if TileExperts is not None:
                expert = tl.load(TileExperts + row // BM)
                valid_end = tl.load(Offsets + expert) + tl.load(Counts + expert)
                valid = row < valid_end
            if valid:
                r64 = row.to(tl.int64)
                xs = tl.load(RowXScale + row)
                amax = tl.full((), 0.0, tl.float32)
                for c0 in range(0, N, CHUNK):
                    cols = c0 + offs
                    mask = cols < N
                    g = (
                        tl.load(H + r64 * (2 * N) + cols, mask, other=0.0).to(
                            tl.float32
                        )
                        * xs
                    )
                    u = (
                        tl.load(H + r64 * (2 * N) + N + cols, mask, other=0.0).to(
                            tl.float32
                        )
                        * xs
                    )
                    act = silu_mul(g, u)
                    amax = tl.maximum(amax, tl.max(tl.abs(act)))
                    tl.store(O + r64 * N + cols, act.to(tl.float16), mask)
                has_nf = (amax != amax) | (amax > 3.3e38)
                act_s, inv_act_s = _pow2_row_scale(amax, has_nf)
                tl.store(RowActScale + row, act_s)
                if act_s != 1.0:
                    for c0 in range(0, N, CHUNK):
                        cols = c0 + offs
                        mask = cols < N
                        g = (
                            tl.load(H + r64 * (2 * N) + cols, mask, other=0.0).to(
                                tl.float32
                            )
                            * xs
                        )
                        u = (
                            tl.load(H + r64 * (2 * N) + N + cols, mask, other=0.0).to(
                                tl.float32
                            )
                            * xs
                        )
                        act = silu_mul(g, u)
                        tl.store(
                            O + r64 * N + cols, (act * inv_act_s).to(tl.float16), mask
                        )


@triton.jit(do_not_specialize=["N", "TOTAL", "E"])
def silu_kernel(
    H,
    Offsets,
    O,
    N,
    TOTAL,
    E,
    RB: tl.constexpr,
    NC: tl.constexpr,
    TileExperts=None,
    Counts=None,
    BM: tl.constexpr = 128,
):
    active = TOTAL // N
    if Offsets is not None:
        active = tl.load(Offsets + E)
    for block in range(
        tl.program_id(0), tl.cdiv(active, RB) * tl.cdiv(N, NC), tl.num_programs(0)
    ):
        row = (block // tl.cdiv(N, NC)) * RB
        col = (block % tl.cdiv(N, NC)) * NC
        input_rows = active
        if TileExperts is not None:
            expert = tl.load(TileExperts + row // BM)
            input_rows = tl.load(Offsets + expert) + tl.load(Counts + expert)
        pa = tl.make_block_ptr(
            H,
            shape=(input_rows, 2 * N),
            strides=(2 * N, 1),
            offsets=(row, col),
            block_shape=(RB, NC),
            order=(1, 0),
        )
        pb = tl.make_block_ptr(
            H,
            shape=(input_rows, 2 * N),
            strides=(2 * N, 1),
            offsets=(row, col + N),
            block_shape=(RB, NC),
            order=(1, 0),
        )
        po = tl.make_block_ptr(
            O,
            shape=(active, N),
            strides=(N, 1),
            offsets=(row, col),
            block_shape=(RB, NC),
            order=(1, 0),
        )
        a = tl.load(pa, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        b = tl.load(pb, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        out = silu_mul(a, b)
        tl.store(po, out.to(O.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=["K", "OUTPUT_STRIDE", "M"])
def combine_raw_kernel(
    A,
    P,
    Inv,
    O,
    K,
    OUTPUT_STRIDE,
    T: tl.constexpr,
    M,
    HAS_INV: tl.constexpr,
    P_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    base = M // nprogs
    rem = M % nprogs
    start_m = pid * base + tl.minimum(pid, rem)
    end_m = start_m + base + tl.where(pid < rem, 1, 0)
    raw_combine_rows(
        A,
        P,
        Inv,
        O,
        start_m,
        end_m,
        K,
        OUTPUT_STRIDE,
        T,
        HAS_INV,
        P_DTYPE,
    )


@triton.jit(do_not_specialize=["K", "OUTPUT_STRIDE", "M"])
def combine_kernel(
    A,
    P,
    Inv,
    O,
    K,
    OUTPUT_STRIDE,
    T: tl.constexpr,
    M,
    B: tl.constexpr,
    HAS_INV: tl.constexpr,
    PREFETCH_ROWS: tl.constexpr = False,
    RowActScale=None,
):
    if PREFETCH_ROWS:
        # Queue the indirect loads before the ordered FP32 reduction.
        tl.static_assert(HAS_INV and B <= 4096 and T <= 10)
        cols = tl.arange(0, B)
        for row in range(tl.program_id(0), M, tl.num_programs(0)):
            values = ()
            scales = ()
            for t in tl.static_range(T):
                pos = tl.load(Inv + row * T + t)
                values += (tl.load(A + pos * B + cols),)
                if RowActScale is not None:
                    scales += (tl.load(RowActScale + pos),)
            total = tl.full((B,), 0, tl.float32)
            for t in tl.static_range(T):
                prob = tl.load(P + row * T + t).to(tl.float32)
                if RowActScale is not None:
                    prob = prob * scales[t]
                total += values[t].to(tl.float32) * prob
            # Static unrolling may fold away the initial +0 and leave a -0.
            total = tl.where(total == 0.0, 0.0, total)
            tl.store(O + row * OUTPUT_STRIDE + cols, total)
        return
    UNROLL: tl.constexpr = T if A.dtype.element_ty == tl.float16 and T <= 8 else 1
    k64 = tl.full((), 0, tl.int64) + K
    os64 = tl.full((), 0, tl.int64) + OUTPUT_STRIDE
    tiles_k = tl.cdiv(K, B)
    for block in range(tl.program_id(0), M * tiles_k, tl.num_programs(0)):
        row = block // tiles_k
        cols = block % tiles_k * B + tl.arange(0, B)
        acc = tl.full((B,), 0, tl.float32)
        for t in tl.range(T, loop_unroll_factor=UNROLL):
            route = row * T + t
            pos = route
            if HAS_INV:
                pos = tl.load(Inv + route)
            prob = tl.load(P + route).to(tl.float32)
            if RowActScale is not None:
                prob = prob * tl.load(RowActScale + pos)
            a = tl.load(A + pos.to(tl.int64) * k64 + cols, cols < K, other=0).to(
                tl.float32
            )
            acc += a * prob
        if RowActScale is not None:
            acc = tl.where(acc == 0.0, 0.0, acc)
        tl.store(O + row.to(tl.int64) * os64 + cols, acc, cols < K)


def apply_swiglu(
    h, out, off=None, b=32, tile_experts=None, counts=None, bm=128, multibuffer=False
):
    silu_kernel[(get_device_core_counts(h.device)[1],)](
        h,
        off,
        out,
        out.shape[1],
        out.numel(),
        off.numel() - 1 if off is not None else -1,
        b,
        min(out.shape[1], 256),
        tile_experts,
        counts,
        bm,
        num_warps=1,
        multibuffer=multibuffer,
        enable_fp_fusion=False,
        **no_auto_blockify_kwargs(),
    )


def combine_expert_outputs(
    a, p, out, inv=None, b=4096, prefetch_rows=False, row_act_scale=None
):
    m, k = out.shape
    topk = p.shape[1]
    if (
        m > 0
        and row_act_scale is None
        and _env_int("FLAGGEMS_ASCEND_MARLIN_RAW_COMBINE", 1) != 0
        and supports_raw_decode()
        and a.dtype == torch.bfloat16
        and a.dtype == out.dtype
        and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and k >= 64
        and k % 64 == 0
        and out.stride(0) % 16 == 0
        and out.stride(1) == 1
        and a.stride(0) == k
        and a.stride(1) == 1
        and p.is_contiguous()
        and (inv is None or (inv.is_contiguous() and inv.dtype == torch.int32))
        and (a_ptr := tensor_data_ptr(a)) is not None
        and a_ptr % 32 == 0
        and (out_ptr := tensor_data_ptr(out)) is not None
        and out_ptr % 32 == 0
        and (p_ptr := tensor_data_ptr(p)) is not None
        and p_ptr % p.element_size() == 0
        and (
            inv is None
            or ((inv_ptr := tensor_data_ptr(inv)) is not None and inv_ptr % 4 == 0)
        )
    ):
        p_dtype = (
            0 if p.dtype == torch.float32 else (1 if p.dtype == torch.bfloat16 else 2)
        )
        p_i16 = p.reshape(-1).view(torch.int16)
        inv_i32 = (
            inv if inv is not None else a.reshape(-1).narrow(0, 0, 2).view(torch.int32)
        )
        grid = min(m, get_device_core_counts(a.device)[1])
        combine_raw_kernel[(grid,)](
            a,
            p_i16,
            inv_i32,
            out,
            k,
            out.stride(0),
            topk,
            m,
            inv is not None,
            p_dtype,
            enable_auto_bind_sub_block=False,
            disable_auto_cv_work_space_manage=True,
            **no_auto_blockify_kwargs(),
        )
        return
    combine_kernel[(get_device_core_counts(a.device)[1],)](
        a,
        p,
        inv if inv is not None else p,
        out,
        k,
        out.stride(0),
        topk,
        m,
        min(b, triton.next_power_of_2(k)),
        inv is not None,
        PREFETCH_ROWS=prefetch_rows,
        RowActScale=row_act_scale,
        num_warps=1,
        multibuffer=True,
        enable_fp_fusion=False,
        **no_auto_blockify_kwargs(),
    )


@triton.jit(do_not_specialize=["K", "T", "TILES"])
def pack_kernel(
    X,
    R,
    C,
    Offsets,
    Experts,
    O,
    K,
    T,
    BM: tl.constexpr,
    TILES,
    BR: tl.constexpr,
    PK: tl.constexpr,
    SKIP_PAD: tl.constexpr = False,
):
    k64 = tl.full((), 0, tl.int64) + K
    kk = tl.arange(0, PK)
    for task in range(tl.program_id(0), TILES * (BM // BR), tl.num_programs(0)):
        tile = task // (BM // BR)
        ex = tl.load(Experts + tile)
        if ex >= 0:
            begin = tl.load(Offsets + ex)
            count = tl.load(C + ex)
            row = task * BR + tl.arange(0, BR)
            local = row - begin
            if (not SKIP_PAD) or (task * BR - begin < count):
                route = tl.load(R + row, local < count, other=0)
                x = tl.load(
                    X + (route // T).to(tl.int64)[:, None] * k64 + kk[None, :],
                    (local < count)[:, None] & (kk < K)[None, :],
                    other=0,
                )
                if SKIP_PAD:
                    tl.store(
                        O + row.to(tl.int64)[:, None] * k64 + kk[None, :],
                        x,
                        (local < count)[:, None] & (kk < K)[None, :],
                    )
                else:
                    tl.store(
                        O + row.to(tl.int64)[:, None] * k64 + kk[None, :],
                        x,
                        (kk < K)[None, :],
                    )


@triton.jit(do_not_specialize=["M", "SEG_START", "SEG_ROWS", "K", "T"])
def scatter_seg_raw_kernel(X, Inv, Out, M, SEG_START, SEG_ROWS, K, T):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    base = M // nprogs
    rem = M % nprogs
    start_m = pid * base + tl.minimum(pid, rem)
    end_m = start_m + base + tl.where(pid < rem, 1, 0)
    raw_scatter_seg(X, Inv, Out, start_m, end_m, SEG_START, SEG_ROWS, K, T)


def pack_hidden_states(x, r, c, off, e, out, bm, t, br=4, skip_pad=False):
    if x.shape[0] * t <= c.numel() * bm // 2:
        # Sparse routing produces mostly padding: skip input loads for zero rows.
        pack_rows_kernel[(min(e.numel(), get_device_core_counts(x.device)[1]),)](
            x,
            r,
            c,
            off,
            e,
            out,
            x.shape[1],
            t,
            bm,
            e.numel(),
            triton.next_power_of_2(x.shape[1]),
            num_warps=1,
            multibuffer=False,
            **no_auto_blockify_kwargs(),
        )
        return
    # Padded 8192-column dense loads need room for masks and temporary buffers.
    if x.shape[1] > 4096:
        br = min(br, 2)
    pack_kernel[(get_device_core_counts(x.device)[1],)](
        x,
        r,
        c,
        off,
        e,
        out,
        x.shape[1],
        t,
        bm,
        e.numel(),
        br,
        triton.next_power_of_2(x.shape[1]),
        SKIP_PAD=skip_pad,
        num_warps=1,
        multibuffer=True,
        **no_auto_blockify_kwargs(),
    )


@triton.jit(do_not_specialize=["K", "T", "TILES"])
def pack_rows_kernel(
    X,
    R,
    C,
    Offsets,
    Experts,
    O,
    K,
    T,
    BM: tl.constexpr,
    TILES,
    PK: tl.constexpr,
):
    kk = tl.arange(0, PK)
    for tile in range(tl.program_id(0), TILES, tl.num_programs(0)):
        ex = tl.load(Experts + tile)
        if ex >= 0:
            begin = tl.load(Offsets + ex)
            count = tl.load(C + ex)
            for row in range(BM):
                local = tile * BM + row - begin
                value = tl.full((PK,), 0, X.dtype.element_ty)
                if local < count:
                    route = tl.load(R + tile * BM + row)
                    value = tl.load(X + (route // T) * K + kk, kk < K, other=0)
                tl.store(O + (tile * BM + row) * K + kk, value, kk < K)


@triton.jit(do_not_specialize=["E"])
def write_expert_offsets(Counts, Offsets, E, EP: tl.constexpr, BM: tl.constexpr):
    ei = tl.arange(0, EP)
    count = tl.load(Counts + ei, ei < E, other=0)
    padded = tl.cdiv(count, BM) * BM
    end = tl.cumsum(padded)
    tl.store(Offsets + ei, end - padded, ei < E)
    total = tl.sum(padded, 0)
    tl.store(Offsets + E, total)


@triton.jit
def _scatter_row_pow2_chunk(
    X,
    Inv,
    PackedX,
    src_base,
    inv_base,
    K: tl.constexpr,
    T: tl.constexpr,
    CHUNK: tl.constexpr,
    COL_OFF: tl.constexpr,
):
    cols = COL_OFF + tl.arange(0, CHUNK)
    with tle.dsa.hint(inter_no_alias=True):
        x = tl.load(X + src_base + cols)
    for r in tl.static_range(T):
        pos = tl.load(Inv + inv_base + r).to(tl.int64)
        with tle.dsa.hint(inter_no_alias=True):
            tl.store(PackedX + pos * K + cols, x)


@triton.jit(do_not_specialize=["M"])
def scatter_token_rows(X, Inv, PackedX, M, K: tl.constexpr, T: tl.constexpr):
    tl.static_assert(K >= 128 and K % 128 == 0 and K <= 8192 and T >= 1 and T <= 10)
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    base = M // nprogs
    rem = M % nprogs
    start_m = pid * base + tl.minimum(pid, rem)
    end_m = start_m + base + tl.where(pid < rem, 1, 0)
    for token in range(start_m, end_m):
        tok64 = tl.full((), 0, tl.int64) + token
        inv_base = tok64 * T
        src_base = tok64 * K
        if K >= 4096:
            _scatter_row_pow2_chunk(X, Inv, PackedX, src_base, inv_base, K, T, 4096, 0)
        if K >= 8192:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 4096, 4096
            )
        if (K & 2048) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 2048, (K // 4096) * 4096
            )
        if (K & 1024) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 1024, (K // 2048) * 2048
            )
        if (K & 512) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 512, (K // 1024) * 1024
            )
        if (K & 256) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 256, (K // 512) * 512
            )
        if (K & 128) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 128, (K // 256) * 256
            )


@triton.jit
def _zero_pad_pow2_chunk(
    PackedX,
    first_pad,
    end,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    COL_OFF: tl.constexpr,
    PAD_ROWS: tl.constexpr,
):
    cols = COL_OFF + tl.arange(0, CHUNK)
    zeros = tl.full((CHUNK,), 0, PackedX.dtype.element_ty)
    if PAD_ROWS > 1:
        zero_rows = tl.full((PAD_ROWS, CHUNK), 0, PackedX.dtype.element_ty)
        pad_lane = tl.arange(0, PAD_ROWS)
        tail_begin = first_pad + (end - first_pad) // PAD_ROWS * PAD_ROWS
        for row in range(first_pad, tail_begin, PAD_ROWS):
            row64 = tl.full((), 0, tl.int64) + row
            with tle.dsa.hint(inter_no_alias=True):
                tl.store(
                    PackedX + (row64 + pad_lane[:, None]) * K + cols[None, :],
                    zero_rows,
                )
    else:
        tail_begin = first_pad
    for row in range(tail_begin, end):
        row64 = tl.full((), 0, tl.int64) + row
        with tle.dsa.hint(inter_no_alias=True):
            tl.store(PackedX + row64 * K + cols, zeros)


@triton.jit(do_not_specialize=["E"])
def zero_expert_padding(Counts, Offsets, PackedX, E, BM: tl.constexpr, K: tl.constexpr):
    tl.static_assert(K >= 128 and K % 128 == 0 and K <= 8192)
    PAD_BIG: tl.constexpr = 8 if (BM >= 32 and K > 4096) else (16 if BM >= 32 else 1)
    PAD_SMALL: tl.constexpr = 16 if BM >= 32 else 1
    for expert in range(tl.program_id(0), E, tl.num_programs(0)):
        count = tl.load(Counts + expert)
        begin = tl.load(Offsets + expert)
        end = tl.load(Offsets + expert + 1)
        first_pad = begin + count
        if first_pad < end:
            if K >= 4096:
                _zero_pad_pow2_chunk(PackedX, first_pad, end, K, 4096, 0, PAD_BIG)
            if K >= 8192:
                _zero_pad_pow2_chunk(PackedX, first_pad, end, K, 4096, 4096, PAD_BIG)
            if (K & 2048) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 2048, (K // 4096) * 4096, PAD_SMALL
                )
            if (K & 1024) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 1024, (K // 2048) * 2048, PAD_SMALL
                )
            if (K & 512) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 512, (K // 1024) * 1024, PAD_SMALL
                )
            if (K & 256) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 256, (K // 512) * 512, PAD_SMALL
                )
            if (K & 128) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 128, (K // 256) * 256, PAD_SMALL
                )


@triton.jit(do_not_specialize=["start", "rows", "E"])
def clip_expert_ranges(
    Counts, Offsets, LocalCounts, LocalOffsets, start, rows, E, EP: tl.constexpr
):
    expert = tl.arange(0, EP)
    begin = tl.load(Offsets + expert, expert < E, other=0)
    count = tl.load(Counts + expert, expert < E, other=0)
    local_begin = tl.minimum(rows, tl.maximum(0, begin - start))
    local_end = tl.minimum(rows, tl.maximum(0, begin + count - start))
    tl.store(LocalCounts + expert, local_end - local_begin, expert < E)
    tl.store(LocalOffsets + expert, local_begin, expert < E)
    tl.store(
        LocalOffsets + E, tl.minimum(rows, tl.maximum(0, tl.load(Offsets + E) - start))
    )


logger = logging.getLogger(__name__)

MAX_EXPERTS = 512
MAX_HIDDEN_SIZE = 7168
MAX_INTERMEDIATE_SIZE = 14336
# Routing and projection workspace per batch, excluding prepared weights, I/O and allocator rounding.
GROUPED_WORKSPACE_BYTES = 1 << 30


@contextmanager
def disable_all_blocks_parallel():
    # Fallback for older FlagTree builds without NPUOptions.enable_auto_blockify.
    saved = os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = saved


def use_expert_panel(bits, dtype, k, n, bm, r, e, cores) -> bool:
    return (
        dtype in (torch.float16, torch.bfloat16)
        and bm == 128
        and supports_cann91_pipeline()
        and (
            (k == 4096 and n == 256 and r >= e * 64 and e >= cores)
            or (
                bits == 8
                and n > 256
                and k % 256 == 0
                and n % 256 == 0
                and r >= e * (128 if e < cores else 64)
            )
        )
    )


def padded_route_rows(r, e, bm):
    # Each nonempty expert can add at most BM - 1 rows.
    return triton.cdiv(r + min(e, r) * (bm - 1), bm) * bm


def panel_decode_bytes(k, n, bm, e, cores, *, wide_input=False, fuse_up=False):
    # Both GEMMs run on the same stream. Each decodes at most 256 columns per core.
    up_stages, _, _ = expert_panel_stages(
        k, 2 * n, bm, e, cores, wide_input=wide_input, fuse_swiglu=fuse_up
    )
    down_stages, _, _ = expert_panel_stages(n, k, bm, e, cores)
    return cores * 256 * max(up_stages * k, down_stages * n) * 2


def segmented_expert_moe(x, w1, w2, s1, s2, probabilities, ids, out, cores):
    """Process contiguous expert rows so a token batch split does not reread all experts."""
    m, k = x.shape
    # Token-row offsets in pack and combine are signed 32-bit element indices.
    if x.numel() > 2**31:
        return False
    e, _, gate_up = s1.shape
    n = gate_up // 2
    routes_total = ids.numel()
    topk = ids.shape[1]
    align = 32
    padded = padded_route_rows(routes_total, e, align)
    block = 1024
    chunks = triton.cdiv(routes_total, block)
    metadata_bytes = 4 * (
        padded + padded // align + routes_total + chunks * e + 4 * e + 2
    )
    panel_bytes = panel_decode_bytes(k, n, align, e, cores)
    w1_full_panel = False
    if (
        w1.ndim == 5
        and k <= 4096
        and n < k
        and _env_int("FLAGGEMS_ASCEND_MARLIN_SEG_W1_FULL", 1) != 0
    ):
        # Budget a 2-stage full panel for W1 (80 MiB at K=4096) so Cube stays
        # 100% 4-bank L1 without Chunk-Ring sync pauses when use_strips fits.
        full_panel_bytes = max(panel_bytes, cores * 256 * 2 * k * 2)
        full_avail = (
            GROUPED_WORKSPACE_BYTES
            - metadata_bytes
            - full_panel_bytes
            - CORE_WORKSPACE_PADDING * cores * 2
        )
        full_strip_budget = full_avail - 2 * padded * n
        alignment = 512 if w2.ndim == 5 else 256
        max_strip = 2048 if (supports_raw_decode() and k % 512 == 0) else 1024
        full_up_step = min(
            padded, full_strip_budget // (2 * (k + 2 * n)) // align * align
        )
        full_strip_w = min(
            k, max_strip, full_strip_budget // (2 * padded) // alignment * alignment
        )
        if full_up_step >= align and full_strip_w >= 256:
            panel_bytes = full_panel_bytes
            w1_full_panel = True
    available = (
        GROUPED_WORKSPACE_BYTES
        - metadata_bytes
        - panel_bytes
        - CORE_WORKSPACE_PADDING * cores * 2
    )
    # The down projection writes its own packed input rows after SwiGLU.
    bytes_per_row = 6 * n
    step = min(padded, (available - 2 * padded * k) // bytes_per_row // align * align)
    # Keeping SwiGLU outputs instead of projected rows can leave room for much
    # larger up-projection segments. The down projection then runs in column
    # strips, visiting all experts once per strip.
    strip_budget = available - 2 * padded * n
    up_step = min(padded, strip_budget // (2 * (k + 2 * n)) // align * align)
    # A 1024-2048 column strip keeps each top-k gather contiguous and bounds its working set.
    alignment = 512 if w2.ndim == 5 else 256
    max_strip = 2048 if (supports_raw_decode() and k % 512 == 0) else 1024
    strip_width = min(
        k, max_strip, strip_budget // (2 * padded) // alignment * alignment
    )
    use_strips = (
        n < k
        and up_step >= align
        and strip_width >= 256
        and (
            step < align
            or triton.cdiv(padded, step)
            > triton.cdiv(padded, up_step) + triton.cdiv(k, strip_width)
        )
    )
    if not use_strips:
        w1_full_panel = False
    if use_strips:
        step = up_step
    if step < align:
        return False
    use_seg_scatter = (
        _env_int("FLAGGEMS_ASCEND_MARLIN_SEG_SCATTER", 1) != 0
        and supports_raw_decode()
        and x.dtype in (torch.bfloat16, torch.float16)
        and k >= 16
        and k % 16 == 0
        and topk <= 16
        and x.is_contiguous()
        and (x_ptr := tensor_data_ptr(x)) is not None
        and x_ptr % 32 == 0
    )
    routes, counts, offsets, experts, inverse = route_experts(
        ids, e, align, padded, block, not use_seg_scatter
    )
    saved = torch.empty(
        (padded, n if use_strips else k), device=x.device, dtype=x.dtype
    )
    local_counts = torch.empty_like(counts)
    local_offsets = torch.empty_like(offsets)
    stream_ratio = _env_int("FLAGGEMS_ASCEND_MARLIN_STREAM_RATIO", 104)
    wide_stream = _env_int("FLAGGEMS_ASCEND_MARLIN_WIDE_STREAM", 0) != 0
    stream_w1 = (
        w1.ndim == 5
        and routes_total <= stream_ratio * e
        and k >= 1024
        and (n < 1024 or wide_stream)
    )
    stream_w2 = (
        wide_stream and w2.ndim == 5 and routes_total <= stream_ratio * e and n >= 1024
    )
    w2_full_panel = 2 * n <= k and w2.ndim == 5
    vector_cores = get_device_core_counts(x.device)[1]
    for start in range(0, padded, step):
        rows = min(step, padded - start)
        tiles = experts.narrow(0, start // align, rows // align)
        clip_expert_ranges[(1,)](
            counts,
            offsets,
            local_counts,
            local_offsets,
            start,
            rows,
            e,
            max(32, triton.next_power_of_2(e)),
            **no_auto_blockify_kwargs(),
        )
        packed = (
            torch.empty((rows, k), device=x.device, dtype=x.dtype)
            if use_strips
            else saved.narrow(0, start, rows)
        )
        if use_seg_scatter:
            scatter_seg_raw_kernel[(min(m, vector_cores),)](
                x.reshape(-1).view(torch.int16),
                inverse,
                packed.reshape(-1).view(torch.int16),
                m,
                start,
                rows,
                k,
                topk,
                enable_auto_bind_sub_block=False,
                disable_auto_cv_work_space_manage=True,
                **no_auto_blockify_kwargs(),
            )
        else:
            pack_hidden_states(
                x,
                routes.narrow(0, start, rows),
                local_counts,
                local_offsets,
                tiles,
                packed,
                align,
                topk,
                skip_pad=True,
            )
        hidden = torch.empty((rows, 2 * n), device=x.device, dtype=x.dtype)
        grouped_quantized_gemm(
            packed,
            w1,
            s1,
            tiles,
            hidden,
            align,
            8,
            local_counts,
            local_offsets,
            expert_panel=True,
            stream_panel=stream_w1,
            full_panel_override=w1_full_panel,
        )
        del packed
        activated = (
            saved.narrow(0, start, rows)
            if use_strips
            else torch.empty((rows, n), device=x.device, dtype=x.dtype)
        )
        apply_swiglu(
            hidden,
            activated,
            local_offsets,
            tile_experts=tiles,
            counts=local_counts,
            bm=align,
        )
        del hidden
        if not use_strips:
            grouped_quantized_gemm(
                activated,
                w2,
                s2,
                tiles,
                saved.narrow(0, start, rows),
                align,
                8,
                local_counts,
                local_offsets,
                expert_panel=True,
                stream_panel=stream_w2,
                full_panel_override=w2_full_panel,
            )
        del activated
    prefetch = x.dtype == torch.bfloat16 and 1 < topk <= 10
    if use_strips:
        for col in range(0, k, strip_width):
            width = min(k - col, strip_width)
            projected = torch.empty((padded, width), device=x.device, dtype=x.dtype)
            grouped_quantized_gemm(
                saved,
                (
                    w2.narrow(2, col // 256, width // 256)
                    if w2.ndim == 5
                    else w2.narrow(2, col, width)
                ),
                s2.narrow(2, col, width),
                experts,
                projected,
                align,
                8,
                counts,
                offsets,
                expert_panel=True,
                stream_panel=stream_w2,
                full_panel_override=w2_full_panel,
            )
            combine_expert_outputs(
                projected,
                probabilities,
                out.narrow(1, col, width),
                inverse,
                prefetch_rows=prefetch and width in (256, 512, 1024, 2048),
            )
            del projected
    else:
        combine_expert_outputs(
            saved,
            probabilities,
            out,
            inverse,
            prefetch_rows=prefetch and k == 4096,
        )
    return True


def run_quantized_moe(x, w1, w2, s1, s2, topk_weights, topk_ids, bits):
    """Return routed SwiGLU MoE with symmetric group128 weights."""
    if x.dtype not in (torch.bfloat16, torch.float16) or x.device.type != "npu":
        raise NotImplementedError(
            "The Ascend implementation supports BF16 and FP16 activations"
        )
    if bits == 4 and x.dtype != torch.bfloat16:
        raise NotImplementedError("Ascend INT4 requires BF16 activations")
    tensors = (x, w1, w2, s1, s2, topk_weights, topk_ids)
    if any((not a.is_contiguous() or a.device != x.device for a in tensors)):
        raise NotImplementedError("All inputs must be contiguous on the same NPU")
    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("Expected rank-2 activations and rank-3 weights")
    m, k = x.shape
    e, n2, kp = w1.shape
    n = n2 // 2
    pack = 8 // bits
    if (
        min(e, k, n) <= 0
        or e > MAX_EXPERTS
        or k > MAX_HIDDEN_SIZE
        or n > MAX_INTERMEDIATE_SIZE
    ):
        raise NotImplementedError(
            "Geometry exceeds the tested Ascend indexing and UB limits"
        )
    if (
        k % GROUP_SIZE
        or n % GROUP_SIZE
        or n2 % 2
        or (kp != k // pack)
        or (w2.shape != (e, k, n // pack))
    ):
        raise ValueError(f"Invalid INT{bits} weight geometry")
    if w1.dtype != torch.uint8 or w2.dtype != torch.uint8:
        raise NotImplementedError("Weights must contain uint8 quantization codes")
    if (
        (s1.shape, s2.shape) != marlin_scale_shapes(e, k, n, GROUP_SIZE)
        or s1.dtype != x.dtype
        or (s2.dtype != x.dtype)
    ):
        raise ValueError("Invalid group128 scale shape or dtype")
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != m
        or topk_weights.shape != topk_ids.shape
    ):
        raise ValueError("Invalid routing shape")
    if topk_ids.dtype not in (torch.int32, torch.int64) or topk_weights.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("Routing requires integer IDs and floating-point weights")
    t = topk_ids.shape[1]
    if t < 1 or t > e:
        raise ValueError("top_k must satisfy 1 <= top_k <= num_experts")
    if any(a.requires_grad for a in tensors):
        raise NotImplementedError("Forward inference only")
    out = torch.empty_like(x)
    if m == 0:
        return out
    cores, vector_cores = get_device_core_counts(x.device)
    # W8A16 keeps both the input and SwiGLU activations in their original
    # dtype. Per-group INT8 activation scaling can erase small, selected lanes.

    portable_int8 = (
        bits == 8 and x.dtype == torch.float16 and not supports_cann91_pipeline()
    )
    small_routes = 16 if n >= 2048 else 64
    if portable_int8:
        # Use standard Triton for FP16 INT8 on compilers without the CANN 9.1 pipeline.
        small_routes = 0
    if n > 4096:
        small_routes = min(small_routes, max(e - 1, 1))
    # For decode/mid-batch BF16 W8A16 where weights are FP16-range-safe,
    # compute in N-major FP16 with exact power-of-2 row scaling to avoid the
    # BF16 s8->f16->f32->bf16 PIPE_V decode ceiling while preserving full
    # BF16 activation range and improving mantissa precision (10-bit vs 7-bit).
    fp16_compute = (
        bits == 8
        and x.dtype == torch.bfloat16
        and supports_cann91_pipeline()
        and _env_int("FLAGGEMS_ASCEND_MARLIN_FP16_COMPUTE", 1) != 0
        and (
            (
                k % 1024 == 0
                and n % 1024 == 0
                and (m * t < 64 * e or (n > 4096 and m <= 512))
            )
            or (k == 4096 and n == 256 and m * t <= 3 * e)
        )
        and is_fp16_scale_safe(s1)
        and is_fp16_scale_safe(s2)
    )
    compute_dtype = torch.float16 if fp16_compute else x.dtype
    # Keep N-major storage for FP16 compute and large-M expansion layers,
    # while using K-major for large-M BF16 panel/segmented batches.
    k_major = (
        bits == 8
        and not fp16_compute
        and x.dtype == torch.bfloat16
        and k % 512 == 0
        and n % 256 == 0
        and (n <= k or (k % 1024 == 0 and n % 1024 == 0 and m <= 512))
        and supports_cann91_pipeline()
        and supports_raw_decode()
    )
    if fp16_compute:
        w1, s1 = prepare_weights(w1, s1, bits, False, scale_dtype=torch.float16)
        w2, s2 = prepare_weights(w2, s2, bits, False, scale_dtype=torch.float16)
    else:
        w1, s1 = prepare_weights(w1, s1, bits, k_major)
        w2, s2 = prepare_weights(w2, s2, bits, k_major)
    start = 0
    batch = m
    preserve_w4_bm128 = False
    while start < m:
        batch = min(batch, m - start)
        r = batch * t
        if r > small_routes:
            bm, use_small_m = grouped_route_geometry(
                batch, t, e, k, n, bits, compute_dtype, portable_int8
            )
            if batch == m:
                preserve_w4_bm128 = bits == 4 and bm == 128
            # Spread routes across vector cores when parallel raw routing is active;
            # otherwise keep a single chunk for small batches to avoid prefix-sum overhead.
            parallel_raw_route = (
                supports_raw_decode()
                and r > 128
                and e <= 512
                and _env_int("FLAGGEMS_ASCEND_MARLIN_RAW_ROUTE", 1) != 0
            )
            route_block = (
                min(1024, max(32, triton.next_power_of_2(r)))
                if r <= 1024 and not parallel_raw_route
                else min(
                    1024,
                    max(
                        32,
                        triton.next_power_of_2(triton.cdiv(r, vector_cores)),
                    ),
                )
            )
            route_chunks = triton.cdiv(r, route_block)
            panel = use_expert_panel(bits, compute_dtype, k, n, bm, r, e, cores)
            need_routes = use_small_m or (bits != 8 and not panel) or k != 4096
            if panel and n > 256 and r >= e * 128:
                bm = 32
            if preserve_w4_bm128 and bm < 128:
                # Keep adjacent-row merging if the split fits with the original BM.
                alignments = (128, bm)
            elif panel and bm == 128 and (n > 256 or k_major or bits == 4):
                # Try compact expert ranges before splitting the projections.
                alignments = (bm, 32)
            else:
                alignments = (bm,)

            # These schedules require both layer widths to be aligned. Panel
            # buffering is selected separately for each GEMM below.
            aligned_panel = panel and k % 1024 == 0 and n % 1024 == 0
            fuse_up = aligned_panel and bm == 32 and r >= e * 256 and not fp16_compute
            panel_rows = 0
            if aligned_panel and k > 2 * n:
                # Bound the first tile to avoid rereading a 64 + 32 tail.
                # A K-major bank must use full 256-column panels.
                if k_major and 64 * e <= r < 96 * e:
                    panel_rows = 96
                elif not k_major and 96 * e <= r <= 144 * e:
                    panel_rows = 144
            fixed_bytes = 4 * (
                (e * route_chunks if route_chunks > 1 else 0) + r + 2 * e + 1
            )
            if fuse_up:
                # Two 128x256 projection tiles per Cube core.
                fixed_bytes += cores * 2 * 128 * 256 * 2
            if (
                bits == 8
                and (compute_dtype == torch.float16 or panel)
                and k % 1024 == 0
                and (2 * n) % 1024 == 0
            ):
                fixed_bytes += CORE_WORKSPACE_PADDING * cores * 2
            for bm in alignments:
                padded = padded_route_rows(r, e, bm)
                decode_bytes = (
                    panel_decode_bytes(
                        k,
                        n,
                        bm,
                        e,
                        cores,
                        wide_input=bool(panel_rows),
                        fuse_up=fuse_up,
                    )
                    if panel
                    else cores * 4 * 512 * GROUP_SIZE * 2
                )
                # A panel's decode buffer is released before SwiGLU allocates
                # its output. The down projection reuses the packed input.
                hidden_bytes = padded * n * 2
                if panel and not fuse_up:
                    projection_bytes = 2 * hidden_bytes + max(
                        hidden_bytes, decode_bytes
                    )
                else:
                    projection_bytes = (
                        1 if fuse_up else 3
                    ) * hidden_bytes + decode_bytes
                workspace = (
                    fixed_bytes
                    + projection_bytes
                    + padded * k * 2
                    + 4 * ((padded if need_routes else 0) + padded // bm)
                )
                if fp16_compute:
                    workspace += batch * k * 2 + 4 * (batch + 2 * padded)
                if workspace <= GROUPED_WORKSPACE_BYTES:
                    break
            else:
                if (
                    start == 0
                    and batch == m
                    and aligned_panel
                    and e >= cores
                    and not fp16_compute
                    and segmented_expert_moe(
                        x, w1, w2, s1, s2, topk_weights, topk_ids, out, cores
                    )
                ):
                    return out
                if batch == 1:
                    raise NotImplementedError(
                        "One token exceeds the Ascend MoE workspace or indexing limit"
                    )
                batch = (batch + 1) // 2
                continue
        end = start + batch
        ids = topk_ids[start:end]
        if r <= small_routes:
            small_route_moe(
                x[start:end],
                w1,
                w2,
                s1,
                s2,
                topk_weights[start:end],
                ids,
                out[start:end],
                bits,
                fp16_compute=fp16_compute,
            )
        else:
            grouped_route_moe(
                x[start:end],
                w1,
                w2,
                s1,
                s2,
                topk_weights[start:end],
                ids,
                out[start:end],
                bits,
                bm,
                use_small_m,
                padded,
                route_block,
                need_routes,
                panel,
                fuse_up,
                panel_rows=panel_rows,
                portable_int8=portable_int8,
                fp16_compute=fp16_compute,
            )
        del ids
        start = end
    return out


def grouped_route_geometry(m, t, e, k, n, bits, dtype, portable_int8=False):
    r = m * t
    bm = (
        128
        if m >= 8192
        or (
            bits in (4, 8)
            and (
                dtype == torch.float16
                or (dtype == torch.bfloat16 and supports_cann91_pipeline())
            )
            and k == 4096
            and n == 256
            and r >= e * 64
        )
        or (
            bits == 8
            and (
                dtype == torch.float16
                or (dtype == torch.bfloat16 and supports_cann91_pipeline())
            )
            and n > 256
            and k % 256 == 0
            and n % 256 == 0
            and r >= e * 64
        )
        or (n > 4096 and r >= e * 64)
        else 64 if m >= 1024 or r >= e * 64 else 32 if m > 32 else 16
    )
    if bits == 8 and dtype == torch.float16 and k % 1024 == 0 and n % 1024 == 0:
        # Skewed experts can occupy several tiles. Shorter row tiles reduce
        # padding for wide inputs until the average exceeds eight routes.
        if r <= e:
            bm = 4
        elif k > 4096 and r <= 8 * e:
            bm = 16
        elif n > 4096 and 32 * e <= r <= 64 * e:
            # Keep 512-column GEMM tiles when the intermediate is wide.
            bm = 64
    elif (
        _env_int("FLAGGEMS_ASCEND_MARLIN_MIXTRAL_OPT", 1) != 0
        and bits == 8
        and dtype == torch.bfloat16
        and n > 4096
        and 64 * e <= r <= 96 * e
    ):
        # Avoid 2x BM=128 zero-padding on wide-N mid-batches (e.g. Mixtral M=256)
        # and unlock BN=512 contiguous K-major GEMM tiles.
        bm = 64
    elif (
        bits == 8
        and dtype == torch.bfloat16
        and supports_cann91_pipeline()
        and supports_raw_decode()
        and e >= 512
        and k % 1024 == 0
        and n % 1024 == 0
        and 16 * e <= r <= 24 * e
    ):
        # At ~20 routes/expert (e.g. Qwen M=1024), BM=32 avoids 2x padding while
        # keeping almost every expert in a single tile.
        bm = 32
    use_small_m = (
        bits == 8
        and k == 4096
        and n == 256
        and bm in (16, 32)
        and r <= e * 16
        and (
            dtype == torch.float16
            or (dtype == torch.bfloat16 and supports_cann91_pipeline())
        )
    )
    if use_small_m:
        # Once routed tails routinely exceed 16 rows, a second tile decodes
        # both projections' weights again. Keep one 32-row tile per expert.
        if dtype == torch.bfloat16 and 2 * r >= 19 * e:
            bm = 32
        else:
            bm = 8 if r <= 4 * e else 16
    elif (
        _env_int("FLAGGEMS_ASCEND_MARLIN_WIDE_GATHER", 1) != 0
        and bits == 8
        and dtype == torch.bfloat16
        and supports_cann91_pipeline()
        and supports_raw_decode()
        and e >= 128
        and k % 1024 == 0
        and n % 1024 == 0
        and r <= min(8 * e, 4096)
    ):
        use_small_m = True
        bm = 4 if r <= e else (8 if r <= 4 * e else 16)
    elif (
        bits == 8
        and dtype == torch.float16
        and e >= 128
        and k % 1024 == 0
        and n % 1024 == 0
        and r <= min(4 * e, 4096)
    ):
        # Gather the few rows of each active expert directly into Cube L1.
        # This also avoids scattering a padded activation matrix to GM.
        use_small_m = True
        bm = 4 if r <= e else 8
    elif bits == 4 and k == 4096 and e >= 128 and r <= min(8 * e, 4096):
        # Each Cube reads the selected rows into L1 without packing padding.
        bm, use_small_m = (8 if r <= 2 * e else 16), True
    if portable_int8:
        bm, use_small_m = 32, False
    return bm, use_small_m


def grouped_route_moe(
    x,
    w1,
    w2,
    s1,
    s2,
    topk_weights,
    topk_ids,
    out,
    bits,
    bm,
    use_small_m,
    padded,
    route_block,
    need_routes,
    panel,
    fuse_up,
    portable_int8=False,
    panel_rows=0,
    fp16_compute=False,
):
    m, k = x.shape
    e, _, n2 = s1.shape
    n = n2 // 2
    t = topk_ids.shape[1]
    raw_route_en = (
        supports_raw_decode()
        and e <= 512
        and _env_int("FLAGGEMS_ASCEND_MARLIN_RAW_ROUTE", 1) != 0
    )
    sort_limit = 128 if raw_route_en else 4096
    routes, counts, offsets, experts, inv = route_experts(
        topk_ids,
        e,
        bm,
        padded,
        route_block,
        need_routes,
        use_small_m and e >= 128 and m * t <= sort_limit,
    )
    use_f16 = (
        fp16_compute
        and not fuse_up
        and s1.dtype == torch.float16
        and s2.dtype == torch.float16
    )
    compute_dtype = torch.float16 if use_f16 else x.dtype
    vector_cores = get_device_core_counts(x.device)[1]
    if use_f16:
        x_in = torch.empty_like(x, dtype=torch.float16)
        x_scale = torch.empty(m, device=x.device, dtype=torch.float32)
        cast_bf16_to_fp16_rowscaled_kernel[(min(m, vector_cores),)](
            x,
            x_in,
            x_scale,
            m,
            k,
            num_warps=1,
            multibuffer=True,
            **no_auto_blockify_kwargs(),
        )
        row_x_scale = torch.empty(padded, device=x.device, dtype=torch.float32)
        r_total = m * t
        scatter_row_scales_kernel[(min(triton.cdiv(r_total, 256), vector_cores),)](
            x_scale,
            inv,
            row_x_scale,
            r_total,
            t,
            num_warps=1,
            **no_auto_blockify_kwargs(),
        )
        del x_scale
    else:
        x_in = x
        row_x_scale = None
    # Gather directly into Cube L1: full 4096-wide for BM<=16, or two 32x2048
    # L1 slabs for BM=32 (128 KiB L1 + 256 KiB weight stages <= 512 KiB L1).
    gather_l1 = use_small_m and (
        bm <= 16
        or (
            bm == 32
            and k == 4096
            and _env_int("FLAGGEMS_ASCEND_MARLIN_GATHER32", 1) != 0
        )
    )
    packed_x = (
        None
        if gather_l1
        else torch.empty((padded, k), device=x.device, dtype=compute_dtype)
    )
    if not gather_l1:
        if (bits == 8 or panel) and k % 128 == 0 and k <= 8192 and 1 <= t <= 10:
            if not panel and not (bits == 8 and k == 4096 and bm in (32, 64)):
                zero_expert_padding[(min(e, vector_cores),)](
                    counts,
                    offsets,
                    packed_x,
                    e,
                    bm,
                    k,
                    num_warps=1,
                    multibuffer=False,
                    **no_auto_blockify_kwargs(),
                )
            use_raw_scatter = (
                supports_raw_decode()
                and x_in.dtype in (torch.bfloat16, torch.float16)
                and k >= 16
                and k % 16 == 0
                and t <= 16
                and x_in.is_contiguous()
                and (x_ptr := tensor_data_ptr(x_in)) is not None
                and x_ptr % 32 == 0
                and (px_ptr := tensor_data_ptr(packed_x)) is not None
                and px_ptr % 32 == 0
            )
            if use_raw_scatter:
                scatter_seg_raw_kernel[(min(m, vector_cores),)](
                    x_in.reshape(-1).view(torch.int16),
                    inv,
                    packed_x.reshape(-1).view(torch.int16),
                    m,
                    0,
                    padded,
                    k,
                    t,
                    enable_auto_bind_sub_block=False,
                    disable_auto_cv_work_space_manage=True,
                    **no_auto_blockify_kwargs(),
                )
            else:
                scatter_token_rows[(min(m, vector_cores),)](
                    x_in,
                    inv,
                    packed_x,
                    m,
                    k,
                    t,
                    num_warps=1,
                    multibuffer=True,
                    **no_auto_blockify_kwargs(),
                )
        else:
            pack_hidden_states(
                x_in, routes, counts, offsets, experts, packed_x, bm, t, skip_pad=panel
            )
    h = torch.empty(
        (padded, n if fuse_up else 2 * n), device=x.device, dtype=compute_dtype
    )
    stream_ratio = _env_int("FLAGGEMS_ASCEND_MARLIN_STREAM_RATIO", 104)
    wide_stream = _env_int("FLAGGEMS_ASCEND_MARLIN_WIDE_STREAM", 0) != 0
    stream_w1 = (
        panel
        and not fuse_up
        and w1.ndim == 5
        and m * t <= stream_ratio * e
        and k >= 1024
        and (n < 1024 or wide_stream)
    )
    stream_w2 = (
        panel
        and wide_stream
        and w2.ndim == 5
        and m * t <= stream_ratio * e
        and n >= 1024
    )
    if gather_l1:
        grouped_quantized_gemm(
            x_in,
            w1,
            s1,
            experts,
            h,
            bm,
            bits,
            counts,
            offsets,
            routes=routes,
            topk=t,
        )
    elif not panel and bits == 8 and k == 4096 and bm in (32, 64):
        grouped_quantized_gemm(
            packed_x,
            w1,
            s1,
            experts,
            h,
            bm,
            bits,
            counts,
            offsets,
            portable_int8=portable_int8,
        )
    elif panel or (bits == 8 and k == 4096 and n == 256 and bm == 128):
        grouped_quantized_gemm(
            packed_x,
            w1,
            s1,
            experts,
            h,
            bm,
            bits,
            counts,
            offsets,
            True,
            panel,
            fuse_swiglu=fuse_up,
            panel_rows=panel_rows,
            stream_panel=stream_w1,
        )
    else:
        grouped_quantized_gemm(
            packed_x,
            w1,
            s1,
            experts,
            h,
            bm,
            bits,
            offsets=offsets,
            portable_int8=portable_int8,
        )
    if use_f16:
        del x_in
    del routes
    if fuse_up:
        a = h
        row_act_scale = None
    elif use_f16:
        a = torch.empty((padded, n), device=x.device, dtype=torch.float16)
        row_act_scale = torch.empty(padded, device=x.device, dtype=torch.float32)
        skip_pad = panel or bm in (32, 64)
        expert_loop = n <= 2048 and e >= vector_cores
        silu_rowscaled_fp16_kernel[(vector_cores,)](
            h,
            offsets,
            counts,
            a,
            row_x_scale,
            row_act_scale,
            a.numel(),
            e,
            n,
            experts if skip_pad else None,
            bm,
            EXPERT_LOOP=expert_loop,
            num_warps=1,
            multibuffer=False,
            enable_fp_fusion=False,
            **no_auto_blockify_kwargs(),
        )
        del row_x_scale
    else:
        a = torch.empty((padded, n), device=x.device, dtype=x.dtype)
        row_act_scale = None
        skip_pad = panel or bm in (32, 64)
        apply_swiglu(
            h,
            a,
            offsets,
            b=16 if (not panel and bm == 16) else 32,
            tile_experts=experts if skip_pad else None,
            counts=counts if skip_pad else None,
            bm=bm,
            multibuffer=(not panel and bm == 16),
        )
    del h
    z = (
        packed_x
        if packed_x is not None
        else torch.empty((padded, k), device=x.device, dtype=compute_dtype)
    )
    grouped_quantized_gemm(
        a,
        w2,
        s2,
        experts,
        z,
        bm,
        bits,
        counts=counts if panel else None,
        offsets=offsets,
        expert_panel=panel,
        portable_int8=portable_int8,
        stream_panel=stream_w2,
    )
    del a
    if use_f16:
        prefetch = k == 4096 and 1 < t <= 10
        combine_expert_outputs(
            z,
            topk_weights,
            out,
            inv,
            prefetch_rows=prefetch,
            row_act_scale=row_act_scale,
        )
        del row_act_scale
    else:
        # Full-width, contiguous rows fit 32-bit offsets within the batch budget.
        prefetch = k == 4096 and x.dtype == torch.bfloat16 and 1 < t <= 10
        combine_expert_outputs(z, topk_weights, out, inv, prefetch_rows=prefetch)


def fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: Optional[torch.Tensor],
    bias2: Optional[torch.Tensor],
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_type_id: int,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    activation: Optional[str] = None,
    activation_func: Optional[Callable] = None,
    moe_sum: Optional[Callable] = None,
    expert_map: Optional[torch.Tensor] = None,
    input_global_scale1: Optional[torch.Tensor] = None,
    input_global_scale2: Optional[torch.Tensor] = None,
    global_scale1: Optional[torch.Tensor] = None,
    global_scale2: Optional[torch.Tensor] = None,
    g_idx1: Optional[torch.Tensor] = None,
    g_idx2: Optional[torch.Tensor] = None,
    sort_indices1: Optional[torch.Tensor] = None,
    sort_indices2: Optional[torch.Tensor] = None,
    w1_zeros: Optional[torch.Tensor] = None,
    w2_zeros: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    intermediate_cache13: Optional[torch.Tensor] = None,
    intermediate_cache2: Optional[torch.Tensor] = None,
    is_k_full: bool = True,
    output: Optional[torch.Tensor] = None,
    input_dtype: Optional[torch.dtype] = None,
    inplace: bool = False,
    clamp_limit: Optional[float] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Ascend group128 INT8 with BF16/FP16 and INT4 with BF16 activations."""
    logger.debug("GEMS_ASCEND FUSED_MARLIN_MOE")
    from flaggems_vllm.ops.fused_marlin_moe import (
        QUANT_TYPE_UINT4B8,
        QUANT_TYPE_UINT8B128,
    )

    if (
        quant_type_id not in (QUANT_TYPE_UINT4B8, QUANT_TYPE_UINT8B128)
        or group_size != GROUP_SIZE
    ):
        raise NotImplementedError(
            f"Unsupported quant_type_id={quant_type_id} or group_size={group_size}. "
            "Ascend requires symmetric uint4b8 or uint8b128 weights with group_size=128."
        )
    if (
        activation not in (None, "silu")
        or apply_router_weight_on_input
        or inplace
        or not is_k_full
    ):
        raise NotImplementedError(
            "Only out-of-place SiLU with output router weights is supported"
        )
    options = (
        bias1,
        bias2,
        activation_func,
        moe_sum,
        expert_map,
        input_global_scale1,
        input_global_scale2,
        global_scale1,
        global_scale2,
        g_idx1,
        g_idx2,
        sort_indices1,
        sort_indices2,
        w1_zeros,
        w2_zeros,
        workspace,
        intermediate_cache13,
        intermediate_cache2,
        output,
        input_dtype,
        clamp_limit,
    )
    if any(v is not None for v in options):
        if any(v is not None for v in (g_idx1, g_idx2, sort_indices1, sort_indices2)):
            raise NotImplementedError("Ascend Marlin MoE does not support act_order")
        if input_dtype is not None:
            raise NotImplementedError(
                f"Ascend Marlin MoE does not support FP8 or other input_dtype overrides ({input_dtype})"
            )
        raise NotImplementedError(
            "Bias, extra quantization metadata, callbacks and caller-owned workspaces are unsupported"
        )
    bits = 4 if quant_type_id == QUANT_TYPE_UINT4B8 else 8
    check_tle_support(bits)
    if w1.ndim == 3 and global_num_experts not in (-1, w1.shape[0]):
        raise NotImplementedError("Expert parallel mappings are unsupported")
    if no_auto_blockify_kwargs():
        return run_quantized_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, bits
        )
    with disable_all_blocks_parallel():
        return run_quantized_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, bits
        )
