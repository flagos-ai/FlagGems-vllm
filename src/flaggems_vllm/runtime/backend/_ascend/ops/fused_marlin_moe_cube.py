# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend Cube GEMM orchestration in pure FlagTree TLE + 5 atomic Cube instructions.

All M-tile loops, K-slab loops, 4-bank L1 prefetch rings, 2-bank L0 ping-pong,
short-K256/K1024 resident-panel schedules, and hardware pipeline barriers
(tle.dsa.tile_set_flag / tle.dsa.tile_wait_flag on EVENT_ID0..5) are expressed
in Python @triton.jit TLE. ops/marlin_cube.cpp holds only the 5 single-instruction
Cube wrappers x {BF16, FP16}.
"""

import os
import shutil
from functools import lru_cache
from pathlib import Path

import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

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

_MARLIN_CUBE_CPP_REL = "marlin_cube.cpp"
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
            extern_func_name="marlin_nd2nz_fp16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
        )
        def _raw_marlin_nd2nz_fp16(*args, **kwargs): ...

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
            extern_func_name="marlin_load_l12l0a_fp16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE1"},
        )
        def _raw_marlin_load_l12l0a_fp16(*args, **kwargs): ...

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
            extern_func_name="marlin_load_l12l0b_fp16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE1"},
        )
        def _raw_marlin_load_l12l0b_fp16(*args, **kwargs): ...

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
            extern_func_name="marlin_mmad_fp16",
            pipeline={"core": "cube", "pipe": "PIPE_M"},
        )
        def _raw_marlin_mmad_fp16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_MARLIN_CUBE_CPP_REL,
            extern_func_name="marlin_fixpipe_f32_to_bf16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
        )
        def _raw_marlin_fixpipe_f32_to_bf16(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_MARLIN_CUBE_CPP_REL,
            extern_func_name="marlin_fixpipe_f32_to_fp16",
            pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
        )
        def _raw_marlin_fixpipe_f32_to_fp16(*args, **kwargs): ...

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
    IS_BF16: tl.constexpr,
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
    if IS_BF16:
        tle_raw.call(_raw_marlin_nd2nz_bf16, args, output_indices=[])
    else:
        tle_raw.call(_raw_marlin_nd2nz_fp16, args, output_indices=[])


@triton.jit
def _cube_load_l12l0a(
    l0a_byte_off,
    l1_byte_off,
    start_idx,
    src_stride,
    repeat_times,
    num_steps,
    IS_BF16: tl.constexpr,
):
    args = [
        _cube_i32(l0a_byte_off),
        _cube_i32(l1_byte_off),
        _cube_i32(start_idx),
        _cube_i32(src_stride),
        _cube_i32(repeat_times),
        _cube_i32(num_steps),
    ]
    if IS_BF16:
        tle_raw.call(_raw_marlin_load_l12l0a_bf16, args, output_indices=[])
    else:
        tle_raw.call(_raw_marlin_load_l12l0a_fp16, args, output_indices=[])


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
    IS_BF16: tl.constexpr,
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
    if IS_BF16:
        tle_raw.call(_raw_marlin_load_l12l0b_bf16, args, output_indices=[])
    else:
        tle_raw.call(_raw_marlin_load_l12l0b_fp16, args, output_indices=[])


@triton.jit
def _cube_mmad(
    l0c_byte_off,
    l0a_byte_off,
    l0b_byte_off,
    m,
    k,
    n,
    init_c,
    IS_BF16: tl.constexpr,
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
    if IS_BF16:
        tle_raw.call(_raw_marlin_mmad_bf16, args, output_indices=[])
    else:
        tle_raw.call(_raw_marlin_mmad_fp16, args, output_indices=[])


@triton.jit
def _cube_fixpipe(
    dst_ptr,
    dst_off,
    l0c_byte_off,
    n_size,
    m_size,
    src_stride,
    dst_stride,
    IS_BF16: tl.constexpr,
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
    if IS_BF16:
        tle_raw.call(_raw_marlin_fixpipe_f32_to_bf16, args, output_indices=[])
    else:
        tle_raw.call(_raw_marlin_fixpipe_f32_to_fp16, args, output_indices=[])


@triton.jit
def _cube_load_b_slab_to_l1(
    panel_ptr,
    panel_off,
    l1_b_off,
    BN: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    if TRANSPOSE_B != 0:
        # N-major panel slab in GM: [BN, 128], stride 128.
        _cube_nd2nz(panel_ptr, panel_off, l1_b_off, BN, 128, 128, BN, IS_BF16)
    else:
        # K-major panel slab in GM: [128, BN], stride BN.
        _cube_nd2nz(panel_ptr, panel_off, l1_b_off, 128, BN, BN, 128, IS_BF16)


@triton.jit
def _cube_l1_to_l0a(
    l0a_off,
    l1_a_off,
    m_pad,
    K0_BLK: tl.constexpr,
    K_SUB1: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    m1 = m_pad >> 4
    _cube_load_l12l0a(l0a_off, l1_a_off, K0_BLK * m1, m1, K_SUB1, m1, IS_BF16)


@triton.jit
def _cube_l1_to_l0b_full(
    l0b_off,
    l1_b_off,
    BN: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    K0_BLK: tl.constexpr,
    K_SUB1: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    N1: tl.constexpr = BN >> 4
    if TRANSPOSE_B != 0:
        # N-major L1 zN: fractal (n_blk, k_blk) at k_blk * N1 + n_blk (no transpose).
        _cube_load_l12l0b(
            l0b_off, l1_b_off, K0_BLK * N1, 0, 1, 0, K_SUB1 * N1, 1, IS_BF16
        )
    else:
        # K-major L1 zN: fractal (k_blk, n_blk) at n_blk * 8 + k_blk (transpose 16x16).
        _cube_load_l12l0b(l0b_off, l1_b_off, K0_BLK, 1, 8, 1, N1, K_SUB1, IS_BF16)


@triton.jit
def _cube_l1_to_l0b_half128(
    l0b_off,
    l1_b_off,
    N0_BLK: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    if TRANSPOSE_B != 0:
        # N-major L1 zN: N1 = 16, K1 = 8, fractal at k_rel * 16 + N0_BLK.
        _cube_load_l12l0b(l0b_off, l1_b_off, N0_BLK, 16, 1, 0, 8, 8, IS_BF16)
    else:
        # K-major L1 zN: K1 = 8, N1 = 16, fractal at N0_BLK * 8 + k_rel.
        _cube_load_l12l0b(l0b_off, l1_b_off, N0_BLK * 8, 1, 8, 1, 8, 8, IS_BF16)


@triton.jit
def _cube_k128_slab_l0_pingpong(
    l1_a_off,
    l1_b_off,
    m_pad,
    BN: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    IS_BF16: tl.constexpr,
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
    _cube_l1_to_l0a(L0_BANK0_OFF, l1_a_off, m_pad, 0, 4, IS_BF16)
    _cube_l1_to_l0b_full(L0_BANK0_OFF, l1_b_off, BN, TRANSPOSE_B, 0, 4, IS_BF16)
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
        IS_BF16,
    )
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)

    # K sub-step 1 (k = 64..127) -> L0 bank 1 (EVENT_ID5).
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    _cube_l1_to_l0a(L0_BANK1_OFF, l1_a_off, m_pad, 4, 4, IS_BF16)
    _cube_l1_to_l0b_full(L0_BANK1_OFF, l1_b_off, BN, TRANSPOSE_B, 4, 4, IS_BF16)
    if STATIC_BANK:
        _tile_set_flag_mod4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, L1_BANK_CONST)
    else:
        _set_flag_b4(TILE_PIPE_MTE1, TILE_PIPE_MTE2, l1_bank)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
    _cube_mmad(L0C_0_OFF, L0_BANK1_OFF, L0_BANK1_OFF, m_pad, 64, BN, 0, IS_BF16)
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
    IS_BF16: tl.constexpr,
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
    _cube_load_b_slab_to_l1(
        panel_ptr, panel_off64, SHORT_L1_B0_OFF, 256, TRANSPOSE_B, IS_BF16
    )
    _cube_load_b_slab_to_l1(
        panel_ptr, panel_off64 + 32768, SHORT_L1_B1_OFF, 256, TRANSPOSE_B, IS_BF16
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
    _cube_nd2nz(a_ptr, a_off64, SHORT_L1_A0_OFF, vm0, 256, 256, mp0, IS_BF16)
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
            _cube_nd2nz(
                a_ptr, a_off64 + nstart64 * 256, l1_a_nxt, nvm, 256, 256, nmp, IS_BF16
            )
            _set_flag_b2(TILE_PIPE_MTE2, TILE_PIPE_MTE1, nxt, 0, 1)

        # Load both K-halves of A[t] into L0A_0 and L0A_1.
        _wait_flag_b2(TILE_PIPE_MTE2, TILE_PIPE_MTE1, cur, 0, 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
        l1_a_cur = tl.where(cur == 0, SHORT_L1_A0_OFF, SHORT_L1_A1_OFF)
        _cube_l1_to_l0a(L0_BANK0_OFF, l1_a_cur, mp, 0, 8, IS_BF16)
        _cube_l1_to_l0a(L0_BANK1_OFF, l1_a_cur, mp, 8, 8, IS_BF16)
        _set_flag_b2(TILE_PIPE_MTE1, TILE_PIPE_MTE2, cur, 0, 1)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)

        # Left 128 columns -> L0C_0.
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
        _cube_l1_to_l0b_half128(L0_BANK0_OFF, SHORT_L1_B0_OFF, 0, TRANSPOSE_B, IS_BF16)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)

        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
        _cube_l1_to_l0b_half128(L0_BANK1_OFF, SHORT_L1_B1_OFF, 0, TRANSPOSE_B, IS_BF16)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)

        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)
        _cube_mmad(L0C_0_OFF, L0_BANK0_OFF, L0_BANK0_OFF, mp, 128, 128, 1, IS_BF16)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)

        # Prefetch right-128 kb=0 into L0B_0 while left-128 kb=1 executes.
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
        _cube_l1_to_l0b_half128(L0_BANK0_OFF, SHORT_L1_B0_OFF, 8, TRANSPOSE_B, IS_BF16)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)

        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
        _cube_mmad(L0C_0_OFF, L0_BANK1_OFF, L0_BANK1_OFF, mp, 128, 128, 0, IS_BF16)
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
            IS_BF16,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)

        # Right 128 columns -> L0C_1.
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
        _cube_l1_to_l0b_half128(L0_BANK1_OFF, SHORT_L1_B1_OFF, 8, TRANSPOSE_B, IS_BF16)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)

        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 4)
        _cube_mmad(L0C_1_OFF, L0_BANK0_OFF, L0_BANK0_OFF, mp, 128, 128, 1, IS_BF16)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)

        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
        _cube_mmad(L0C_1_OFF, L0_BANK1_OFF, L0_BANK1_OFF, mp, 128, 128, 0, IS_BF16)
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
            IS_BF16,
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
    IS_BF16: tl.constexpr,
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
                    IS_BF16,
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
                    IS_BF16,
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
                IS_BF16,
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
                        IS_BF16,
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
                            IS_BF16,
                        )
                        _tile_set_flag_next4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, kb)

                _tile_wait_flag_mod4(TILE_PIPE_MTE2, TILE_PIPE_MTE1, kb)
                _tile_wait_flag_l0(TILE_PIPE_M, TILE_PIPE_MTE1, kb)
                _cube_l1_to_l0a(L0_OFF, L1_A_CUR, mp, 0, 8, IS_BF16)
                _cube_l1_to_l0b_full(L0_OFF, L1_B_CUR, 128, TRANSPOSE_B, 0, 8, IS_BF16)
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
                    IS_BF16,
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
                IS_BF16,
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
    IS_BF16: tl.constexpr,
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
                IS_BF16,
            )
            _cube_load_b_slab_to_l1(
                panel_ptr,
                panel_off64 + p * SLAB_ELEMS,
                p * L1_BANK_STRIDE + L1_B0_OFF,
                BN,
                TRANSPOSE_B,
                IS_BF16,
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
                            IS_BF16,
                        )
                        _cube_load_b_slab_to_l1(
                            panel_ptr,
                            panel_off64 + _cube_i64(nkb) * SLAB_ELEMS,
                            L1_B_NXT,
                            BN,
                            TRANSPOSE_B,
                            IS_BF16,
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
                                IS_BF16,
                            )
                            _cube_load_b_slab_to_l1(
                                panel_ptr,
                                panel_off64 + _cube_i64(nkb) * SLAB_ELEMS,
                                L1_B_NXT,
                                BN,
                                TRANSPOSE_B,
                                IS_BF16,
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
                            IS_BF16,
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
                            IS_BF16,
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
                IS_BF16,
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
                    IS_BF16,
                )
                _cube_load_b_slab_to_l1(
                    panel_ptr,
                    panel_off64 + _cube_i64(pkb) * SLAB_ELEMS,
                    p * L1_BANK_STRIDE + L1_B0_OFF,
                    BN,
                    TRANSPOSE_B,
                    IS_BF16,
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
                    IS_BF16,
                )
                _cube_load_b_slab_to_l1(
                    panel_ptr,
                    panel_off64 + _cube_i64(nkb) * SLAB_ELEMS,
                    nb * L1_BANK_STRIDE + L1_B0_OFF,
                    BN,
                    TRANSPOSE_B,
                    IS_BF16,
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
                IS_BF16,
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
                    IS_BF16,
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
    IS_BF16: tl.constexpr,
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
                IS_BF16,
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
                    IS_BF16,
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
                    IS_BF16,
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
                IS_BF16,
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
    IS_BF16: tl.constexpr,
    wait_prev_fix=0,
):
    """Streaming single K128 slab for FIRST_STREAM tile 0 & stream_panel_kernel."""
    kb_i32 = _cube_i32(kb)
    bank = kb_i32 & 1
    l1_a = tl.where(bank == 0, L1_A0_OFF, L1_A1_OFF)
    l1_b = tl.where(bank == 0, L1_B0_OFF, L1_B1_OFF)
    if kb_i32 >= 2:
        _wait_flag_b2(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank, 0, 1)

    _cube_nd2nz(
        a_ptr, _cube_i64(a_off), l1_a, valid_m, 128, K_STRIDE, m_pad, IS_BF16
    )
    _cube_load_b_slab_to_l1(
        panel_kb_ptr, _cube_i64(panel_off), l1_b, BN, TRANSPOSE_B, IS_BF16
    )
    _set_flag_b2(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank, 0, 1)
    _wait_flag_b2(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank, 0, 1)

    is_first = tl.where(kb_i32 == 0, 1, 0)

    # K sub-step 0 (k = 0..63) -> L0 bank 0 (EVENT_ID4).
    if kb_i32 >= 1:
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    _cube_l1_to_l0a(L0_BANK0_OFF, l1_a, m_pad, 0, 4, IS_BF16)
    _cube_l1_to_l0b_full(L0_BANK0_OFF, l1_b, BN, TRANSPOSE_B, 0, 4, IS_BF16)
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
        IS_BF16,
    )
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)

    # K sub-step 1 (k = 64..127) -> L0 bank 1 (EVENT_ID5).
    if kb_i32 >= 1:
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    _cube_l1_to_l0a(L0_BANK1_OFF, l1_a, m_pad, 4, 4, IS_BF16)
    _cube_l1_to_l0b_full(L0_BANK1_OFF, l1_b, BN, TRANSPOSE_B, 4, 4, IS_BF16)
    _set_flag_b2(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank, 0, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 5)
    _cube_mmad(L0C_0_OFF, L0_BANK1_OFF, L0_BANK1_OFF, m_pad, 64, BN, 0, IS_BF16)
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
    IS_BF16: tl.constexpr,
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
                IS_BF16,
            )
            _cube_load_b_slab_to_l1(
                panel_ptr,
                panel_off64 + p * SLAB_ELEMS,
                p * L1_BANK_STRIDE + L1_B0_OFF,
                BN,
                TRANSPOSE_B,
                IS_BF16,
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
                        IS_BF16,
                    )
                    _cube_load_b_slab_to_l1(
                        panel_ptr,
                        panel_off64 + _cube_i64(ns) * SLAB_ELEMS,
                        L1_B_NXT,
                        BN,
                        TRANSPOSE_B,
                        IS_BF16,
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
                            IS_BF16,
                        )
                        _cube_load_b_slab_to_l1(
                            panel_ptr,
                            panel_off64 + _cube_i64(ns) * SLAB_ELEMS,
                            L1_B_NXT,
                            BN,
                            TRANSPOSE_B,
                            IS_BF16,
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
                        IS_BF16,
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
                        IS_BF16,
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
                    IS_BF16,
                )
                _cube_load_b_slab_to_l1(
                    panel_ptr,
                    panel_off64 + p * SLAB_ELEMS,
                    p * L1_BANK_STRIDE + L1_B0_OFF,
                    BN,
                    TRANSPOSE_B,
                    IS_BF16,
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
                    IS_BF16,
                )
                _cube_load_b_slab_to_l1(
                    panel_ptr,
                    panel_off64 + _cube_i64(ns) * SLAB_ELEMS,
                    nb * L1_BANK_STRIDE + L1_B0_OFF,
                    BN,
                    TRANSPOSE_B,
                    IS_BF16,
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
                IS_BF16,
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
    IS_BF16: tl.constexpr,
    drain_fix_end=1,
):
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
    _cube_fixpipe(
        out_ptr, _cube_i64(out_off), L0C_0_OFF, BN, valid_m, m_pad, OUT_STRIDE, IS_BF16
    )
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    if drain_fix_end != 0:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)


@triton.jit
def marlin_cube_drain_fix(out_ptr, IS_BF16: tl.constexpr):
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_MTE2, 0)
