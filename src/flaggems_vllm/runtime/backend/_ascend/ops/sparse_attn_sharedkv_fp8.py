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

"""Ascend SparseAttnSharedKV decode over a packed FP8 KV cache.

`sparse_attn_sharedkv` serves DeepSeek V4 shared-KV attention with a BF16/FP16
cache. This module implements the decode path over the packed FP8 cache (584
bytes/token vs 1024 for BF16): per page, 128 tokens of a 576-byte record (448
E4M3FN NoPE bytes + 64 BF16 RoPE values) followed by 128 * 8 bytes carrying the
seven UE8M0 group scales per token.

Device kernels run as explicit Mix-CV (`al.scope("cube")` / `al.scope("vector")`)
using FlagTree TLE `@dialect(name="cann")` + `tle_raw.call` BF16 Cube primitives
(`cube_raw_ops.cpp`) plus the self-contained vector `mla_vec_raw_ops.cpp`
dequantizer. Softmax uses running row-max subtraction and rescaling (with
`denom > 0` zero guards) across all modes.

`plan()` builds request-length/shape schedule metadata (`DecodeSchedule`) that
is reusable across all attention layers of a decode step. Per-layer block tables
and SCFA sparse indices (`ori_block_table`, `cmp_block_table`,
`cmp_sparse_indices`) are read directly and live on device inside
`dequant_e4m3_ue8m0_rows` and the attention kernels with zero cached map state.
"""

import logging
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import (
    QUANT_MODE_F322BF16,
    QUANT_MODE_NO_QUANT,
    TILE_PIPE_FIX,
    TILE_PIPE_M,
    TILE_PIPE_MTE1,
    TILE_PIPE_MTE2,
    _i64,
    cube_fixpipe_f32_noquant,
    cube_fixpipe_f32_to_bf16,
    cube_load_l12l0a_bf16,
    cube_load_l12l0b_bf16,
    cube_mmad_bf16,
    cube_nd2nz_bf16,
    ensure_cube_mix_mode,
)
from flaggems_vllm.runtime.backend._ascend.ops.flash_mla_with_kvcache_w8a8 import (
    LAUNCH_OPTIONS,
    MAX_AIC_CORES,
    PIPE,
    al,
    dialect,
    has_sharedkv_fp8_ops,
    tle,
    tle_raw,
)

_DEQUANT_CPP = str(Path(__file__).with_name("mla_vec_raw_ops.cpp"))

if dialect is not None and runtime.device.vendor_name == "ascend":
    try:

        @dialect(
            name="cann",
            file=_DEQUANT_CPP,
            extern_func_name="dequant_e4m3_ue8m0_rows_bf16_v3",
            pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
        )
        def _raw_dequant_e4m3_ue8m0_rows(*args, **kwargs): ...

    except (AttributeError, ImportError, RuntimeError, ValueError):
        _raw_dequant_e4m3_ue8m0_rows = None
else:
    _raw_dequant_e4m3_ue8m0_rows = None

HEADS = 64
SUB_HEADS = HEADS // 2
HEAD_DIM = 512
PAGE = 128
TOKEN_RECORD = 576
PAGE_STRIDE = (
    (PAGE * (TOKEN_RECORD + 8) + TOKEN_RECORD - 1) // TOKEN_RECORD * TOKEN_RECORD
)
SCALE_BLOCK = PAGE * TOKEN_RECORD

_HEADS = tl.constexpr(HEADS)
_SUB_HEADS = tl.constexpr(SUB_HEADS)
_HEAD_DIM = tl.constexpr(HEAD_DIM)
_PAGE = tl.constexpr(PAGE)
_PAGE_STRIDE = tl.constexpr(PAGE_STRIDE)
_TOKEN_RECORD = tl.constexpr(TOKEN_RECORD)
_SCALE_BLOCK = tl.constexpr(SCALE_BLOCK)


# --- shared BF16 Cube primitives (FlagTree TLE @dialect(name="cann")) ---


@triton.jit
def _cube_nd2nz_bf16(
    src_ptr,
    dst_l1_off,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    SRC_STRIDE: tl.constexpr = 0,
):
    cube_nd2nz_bf16(
        src_ptr,
        dst_l1_off,
        ROWS,
        COLS,
        COLS if SRC_STRIDE == 0 else SRC_STRIDE,
        ROWS,
    )


@triton.jit
def _fixpipe_l0c2gm(
    dst_ptr,
    src_l0_off,
    N: tl.constexpr,
    M: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    QUANT_MODE: tl.constexpr,
    FIX_EVENT: tl.constexpr = 0,
    WAIT_FIX: tl.constexpr = True,
):
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, FIX_EVENT)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, FIX_EVENT)
    if QUANT_MODE == QUANT_MODE_F322BF16:
        cube_fixpipe_f32_to_bf16(dst_ptr, src_l0_off, N, M, M, DST_STRIDE)
    else:
        cube_fixpipe_f32_noquant(dst_ptr, src_l0_off, N, M, M, DST_STRIDE)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, FIX_EVENT)
    if WAIT_FIX:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, FIX_EVENT)


@triton.jit
def _cube_qk_bf16(
    q_l1_off,
    kv_l1_off,
    s_l0_off,
    scores_ptr,
    TILE_N: tl.constexpr,
    DST_STRIDE: tl.constexpr = 0,
    FIX_EVENT: tl.constexpr = 0,
    WAIT_FIX: tl.constexpr = True,
):
    """BF16 QK: [64, 512] x [TILE_N, 512]^T -> [64, TILE_N] FP32 with L0 ping-pong."""
    K_BLOCKS_PER_STEP: tl.constexpr = 1024 // TILE_N
    K_STEPS: tl.constexpr = 32 // K_BLOCKS_PER_STEP
    PART_K: tl.constexpr = K_BLOCKS_PER_STEP * 16
    OUT_STRIDE: tl.constexpr = TILE_N if DST_STRIDE == 0 else DST_STRIDE
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    for ks in tl.static_range(0, K_STEPS):
        if ks >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        l0_off = (ks & 1) * 32768
        cube_load_l12l0a_bf16(
            l0_off,
            q_l1_off,
            ks * (K_BLOCKS_PER_STEP * 4),
            0,
            4,
            0,
            K_BLOCKS_PER_STEP,
            4,
        )
        cube_load_l12l0b_bf16(l0_off, kv_l1_off, ks * 64, 0, 1, 0, 64)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        cube_mmad_bf16(
            s_l0_off, l0_off, l0_off, 64, TILE_N, PART_K, 1 if ks == 0 else 0
        )
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    _fixpipe_l0c2gm(
        scores_ptr,
        s_l0_off,
        TILE_N,
        64,
        OUT_STRIDE,
        QUANT_MODE_NO_QUANT,
        FIX_EVENT,
        WAIT_FIX,
    )


@triton.jit
def _cube_pv_bf16_steps(
    p_l1_off,
    v_l1_off,
    o_l0_off,
    out_ptr,
    V_ROW_BLOCKS: tl.constexpr,
    K_STEPS: tl.constexpr,
    DIRECT_BF16: tl.constexpr,
    INIT_ZERO: tl.constexpr = True,
    DO_FIXPIPE: tl.constexpr = True,
):
    """BF16 PV with compile-time K_STEPS (32 tokens/step) in one L0C tile."""
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    for ks in tl.static_range(0, K_STEPS):
        if ks >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        l0_off = (ks & 1) * 32768
        cube_load_l12l0a_bf16(l0_off, p_l1_off, ks * 8, 0, 4, 0, 2, 4)
        cube_load_l12l0b_bf16(l0_off, v_l1_off, ks * 2, 0, V_ROW_BLOCKS, 1, 32, 2)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        cube_mmad_bf16(
            o_l0_off,
            l0_off,
            l0_off,
            64,
            512,
            32,
            1 if (INIT_ZERO and ks == 0) else 0,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    if K_STEPS >= 2:
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    if DO_FIXPIPE:
        QUANT_MODE: tl.constexpr = (
            QUANT_MODE_F322BF16 if DIRECT_BF16 else QUANT_MODE_NO_QUANT
        )
        _fixpipe_l0c2gm(out_ptr, o_l0_off, 512, 64, 512, QUANT_MODE)


@triton.jit
def _cube_pv_bf16(
    p_l1_off,
    v_l1_off,
    o_l0_off,
    out_ptr,
    TILE_N: tl.constexpr,
    DIRECT_BF16: tl.constexpr,
):
    """BF16 PV: [64, TILE_N] x [TILE_N, 512] -> [64, 512] in one L0C tile (part_k=32)."""
    _cube_pv_bf16_steps(
        p_l1_off, v_l1_off, o_l0_off, out_ptr, TILE_N // 16, TILE_N // 32, DIRECT_BF16
    )


@triton.jit
def _cube_pv_bf16_bounded(
    p_l1_off,
    v_l1_off,
    o_l0_off,
    out_ptr,
    count,
    TILE_N: tl.constexpr,
    DIRECT_BF16: tl.constexpr,
):
    """BF16 PV that skips trailing zero K-steps for partial single-tile/256-col tiles."""
    if TILE_N == 256:
        if count <= 128:
            _cube_pv_bf16_steps(
                p_l1_off, v_l1_off, o_l0_off, out_ptr, 16, 4, DIRECT_BF16
            )
        elif count <= 192:
            _cube_pv_bf16_steps(
                p_l1_off, v_l1_off, o_l0_off, out_ptr, 16, 6, DIRECT_BF16
            )
        else:
            _cube_pv_bf16_steps(
                p_l1_off, v_l1_off, o_l0_off, out_ptr, 16, 8, DIRECT_BF16
            )
    elif TILE_N == 128:
        if count <= 64:
            _cube_pv_bf16_steps(
                p_l1_off, v_l1_off, o_l0_off, out_ptr, 8, 2, DIRECT_BF16
            )
        elif count <= 96:
            _cube_pv_bf16_steps(
                p_l1_off, v_l1_off, o_l0_off, out_ptr, 8, 3, DIRECT_BF16
            )
        else:
            _cube_pv_bf16_steps(
                p_l1_off, v_l1_off, o_l0_off, out_ptr, 8, 4, DIRECT_BF16
            )
    else:
        _cube_pv_bf16_steps(
            p_l1_off,
            v_l1_off,
            o_l0_off,
            out_ptr,
            TILE_N // 16,
            TILE_N // 32,
            DIRECT_BF16,
        )


@triton.jit
def _cube_pv_split_half_hi(
    Weights,
    score_base,
    p_l1_0,
    p_l1_1,
    kv_l1_0,
    kv_l1_1,
    cc_l0_off,
    out_ptr,
    tile_rem,
    HALF_N: tl.constexpr,
    HALF_ROW_BLKS: tl.constexpr,
    HALF_PV_STEPS: tl.constexpr,
    TILE_N: tl.constexpr,
    CFA192_OPT: tl.constexpr,
):
    rem_hi = tile_rem - HALF_N
    if CFA192_OPT and TILE_N == 256:
        if tile_rem <= 192:
            _cube_nd2nz_bf16(Weights + score_base + HALF_N, p_l1_1, 64, 64, TILE_N)
            _cube_pv_bf16_steps(
                p_l1_0,
                kv_l1_0,
                cc_l0_off,
                out_ptr,
                HALF_ROW_BLKS,
                HALF_PV_STEPS,
                True,
                True,
                False,
            )
            if rem_hi <= 32:
                _cube_pv_bf16_steps(
                    p_l1_1, kv_l1_1, cc_l0_off, out_ptr, 4, 1, True, False, True
                )
            else:
                _cube_pv_bf16_steps(
                    p_l1_1, kv_l1_1, cc_l0_off, out_ptr, 4, 2, True, False, True
                )
        else:
            _cube_nd2nz_bf16(Weights + score_base + HALF_N, p_l1_1, 64, HALF_N, TILE_N)
            _cube_pv_bf16_steps(
                p_l1_0,
                kv_l1_0,
                cc_l0_off,
                out_ptr,
                HALF_ROW_BLKS,
                HALF_PV_STEPS,
                True,
                True,
                False,
            )
            if rem_hi <= 96:
                _cube_pv_bf16_steps(
                    p_l1_1, kv_l1_1, cc_l0_off, out_ptr, 8, 3, True, False, True
                )
            else:
                _cube_pv_bf16_steps(
                    p_l1_1, kv_l1_1, cc_l0_off, out_ptr, 8, 4, True, False, True
                )
    else:
        _cube_nd2nz_bf16(Weights + score_base + HALF_N, p_l1_1, 64, HALF_N, TILE_N)
        _cube_pv_bf16_steps(
            p_l1_0,
            kv_l1_0,
            cc_l0_off,
            out_ptr,
            HALF_ROW_BLKS,
            HALF_PV_STEPS,
            True,
            True,
            False,
        )
        if HALF_N == 64:
            if rem_hi <= 32:
                _cube_pv_bf16_steps(
                    p_l1_1, kv_l1_1, cc_l0_off, out_ptr, 4, 1, True, False, True
                )
            else:
                _cube_pv_bf16_steps(
                    p_l1_1, kv_l1_1, cc_l0_off, out_ptr, 4, 2, True, False, True
                )
        else:
            if rem_hi <= 64:
                _cube_pv_bf16_steps(
                    p_l1_1, kv_l1_1, cc_l0_off, out_ptr, 8, 2, True, False, True
                )
            elif rem_hi <= 96:
                _cube_pv_bf16_steps(
                    p_l1_1, kv_l1_1, cc_l0_off, out_ptr, 8, 3, True, False, True
                )
            else:
                _cube_pv_bf16_steps(
                    p_l1_1, kv_l1_1, cc_l0_off, out_ptr, 8, 4, True, False, True
                )


@triton.jit
def _cube_single_tile_split_half(
    Q,
    Tile,
    Scores,
    Weights,
    Out,
    q_l1_off,
    cc_l0_off,
    req,
    slot,
    out_slot,
    tile_rem,
    TILE_N: tl.constexpr,
    CFA192_OPT: tl.constexpr = True,
):
    """Overlap QK(half 0) with Vector dequant(half 1) for single-tile waves."""
    HALF_N: tl.constexpr = TILE_N // 2
    HALF_ROW_BLKS: tl.constexpr = HALF_N // 16
    HALF_PV_STEPS: tl.constexpr = HALF_N // 32
    kv_bytes: tl.constexpr = HALF_N * 1024
    p_bytes: tl.constexpr = HALF_N * 128
    kv_l1_0: tl.constexpr = 65536
    kv_l1_1: tl.constexpr = kv_l1_0 + kv_bytes
    p_l1_0: tl.constexpr = kv_l1_1 + kv_bytes
    p_l1_1: tl.constexpr = p_l1_0 + p_bytes
    tl.static_assert(p_l1_1 + p_bytes <= 512 * 1024)

    tile_base = slot.to(tl.int64) * TILE_N * 512
    score_base = slot.to(tl.int64) * 64 * TILE_N
    out_ptr = Out + out_slot.to(tl.int64) * 64 * 512

    _cube_nd2nz_bf16(Q + req.to(tl.int64) * 64 * 512, q_l1_off, 64, 512)
    _sync_vc(0, 0, True)
    _cube_nd2nz_bf16(Tile + tile_base, kv_l1_0, HALF_N, 512)
    # Overlap Half-0 Fixpipe(Scores) with Half-1 nd2nz + QK in upper 64 KiB L0C.
    _cube_qk_bf16(
        q_l1_off, kv_l1_0, cc_l0_off, Scores + score_base, HALF_N, TILE_N, 0, False
    )
    if tile_rem > HALF_N:
        _sync_vc(1, 0, True)
        if CFA192_OPT and TILE_N == 256:
            if tile_rem <= 192:
                _cube_nd2nz_bf16(Tile + tile_base + HALF_N * 512, kv_l1_1, 64, 512)
                _cube_qk_bf16(
                    q_l1_off,
                    kv_l1_1,
                    cc_l0_off + 65536,
                    Scores + score_base + HALF_N,
                    64,
                    TILE_N,
                    1,
                    True,
                )
            else:
                _cube_nd2nz_bf16(Tile + tile_base + HALF_N * 512, kv_l1_1, HALF_N, 512)
                _cube_qk_bf16(
                    q_l1_off,
                    kv_l1_1,
                    cc_l0_off + 65536,
                    Scores + score_base + HALF_N,
                    HALF_N,
                    TILE_N,
                    1,
                    True,
                )
        else:
            _cube_nd2nz_bf16(Tile + tile_base + HALF_N * 512, kv_l1_1, HALF_N, 512)
            _cube_qk_bf16(
                q_l1_off,
                kv_l1_1,
                cc_l0_off + 65536,
                Scores + score_base + HALF_N,
                HALF_N,
                TILE_N,
                1,
                True,
            )
    _sync_cv(0, 2, False, False)
    _sync_vc(0, 4, True)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    _cube_nd2nz_bf16(Weights + score_base, p_l1_0, 64, HALF_N, TILE_N)
    if tile_rem <= HALF_N:
        if HALF_N == 64 and tile_rem <= 32:
            _cube_pv_bf16_steps(p_l1_0, kv_l1_0, cc_l0_off, out_ptr, 4, 1, True)
        else:
            _cube_pv_bf16_steps(
                p_l1_0, kv_l1_0, cc_l0_off, out_ptr, HALF_ROW_BLKS, HALF_PV_STEPS, True
            )
    else:
        _cube_pv_split_half_hi(
            Weights,
            score_base,
            p_l1_0,
            p_l1_1,
            kv_l1_0,
            kv_l1_1,
            cc_l0_off,
            out_ptr,
            tile_rem,
            HALF_N,
            HALF_ROW_BLKS,
            HALF_PV_STEPS,
            TILE_N,
            CFA192_OPT,
        )


@triton.jit
def _cube_qk_192_bf16(q_l1_off, kv_l1_base, cc_l0_off, Tile, Scores, slot, count):
    """BF16 nd2nz + QK for <= 192 tokens stored in 128 + 64 row NZ blocks in L1."""
    tile_base = slot.to(tl.int64) * 256 * 512
    score_base = slot.to(tl.int64) * 64 * 256
    _cube_nd2nz_bf16(Tile + tile_base, kv_l1_base, 128, 512)
    _cube_qk_bf16(
        q_l1_off, kv_l1_base, cc_l0_off, Scores + score_base, 128, 256, 0, False
    )
    if count > 128:
        _cube_nd2nz_bf16(Tile + tile_base + 128 * 512, kv_l1_base + 131072, 64, 512)
        _cube_qk_bf16(
            q_l1_off,
            kv_l1_base + 131072,
            cc_l0_off + 65536,
            Scores + score_base + 128,
            64,
            256,
            1,
            True,
        )
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)


@triton.jit
def _window_cube_step_db_192(
    Q,
    Tile,
    Scores,
    Weights,
    Out,
    Count,
    q_l1,
    kv_l1_0,
    kv_l1_1,
    p_l1_0,
    p_l1_1,
    cc_l0,
    pid,
    programs,
    step,
    steps,
):
    """One Cube wave iteration with 2-bank 192-token L1 KV double buffering."""
    req = pid + step * programs
    bank = step & 1
    nbank = 1 - bank
    if step + 1 < steps:
        nreq = req + programs
        ncount = tl.load(Count + nreq)
        _cube_nd2nz_bf16(Q + nreq.to(tl.int64) * 64 * 512, q_l1, 64, 512)
        _sync_vc(nbank, 0, True)
        kv_n_off = tl.where(nbank == 0, kv_l1_0, kv_l1_1)
        _cube_qk_192_bf16(q_l1, kv_n_off, cc_l0, Tile, Scores, pid * 2 + nbank, ncount)
        _sync_cv(nbank, 2, False, False)

    _sync_vc(bank, 4, True)
    slot = pid * 2 + bank
    score_base = slot.to(tl.int64) * 64 * 256
    count = tl.load(Count + req)
    out_ptr = Out + req.to(tl.int64) * 64 * 512
    kv_c_off = tl.where(bank == 0, kv_l1_0, kv_l1_1)
    _cube_nd2nz_bf16(Weights + score_base, p_l1_0, 64, 128, 256)
    if count <= 128:
        if step + 2 < steps:
            _sync_cv(bank, 6, False, True)
        _cube_pv_bf16_steps(p_l1_0, kv_c_off, cc_l0, out_ptr, 8, 4, True)
    else:
        _cube_nd2nz_bf16(Weights + score_base + 128, p_l1_1, 64, 64, 256)
        if step + 2 < steps:
            _sync_cv(bank, 6, False, True)
        _cube_pv_bf16_steps(p_l1_0, kv_c_off, cc_l0, out_ptr, 8, 4, True, True, False)
        if count <= 160:
            _cube_pv_bf16_steps(
                p_l1_1, kv_c_off + 131072, cc_l0, out_ptr, 4, 1, True, False, True
            )
        else:
            _cube_pv_bf16_steps(
                p_l1_1, kv_c_off + 131072, cc_l0, out_ptr, 4, 2, True, False, True
            )


# --- shared vector dequant, sync, and online-softmax helpers ---


@triton.jit
def _sync_vc(bank, BASE_ID: tl.constexpr, WAIT: tl.constexpr):
    if bank == 0:
        if WAIT:
            al.sync_block_wait(
                "vector", "cube", BASE_ID, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
            )
        else:
            al.sync_block_set("vector", "cube", BASE_ID, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    else:
        if WAIT:
            al.sync_block_wait(
                "vector", "cube", BASE_ID + 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
            )
        else:
            al.sync_block_set(
                "vector", "cube", BASE_ID + 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
            )


@triton.jit
def _sync_cv_id(FLAG_ID: tl.constexpr, WAIT: tl.constexpr, FROM_MTE2: tl.constexpr):
    if FROM_MTE2:
        if WAIT:
            al.sync_block_wait(
                "cube", "vector", FLAG_ID, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3
            )
        else:
            al.sync_block_set("cube", "vector", FLAG_ID, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)
    elif WAIT:
        al.sync_block_wait("cube", "vector", FLAG_ID, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    else:
        al.sync_block_set("cube", "vector", FLAG_ID, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


@triton.jit
def _sync_cv(bank, BASE_ID: tl.constexpr, WAIT: tl.constexpr, FROM_MTE2: tl.constexpr):
    if bank == 0:
        _sync_cv_id(BASE_ID, WAIT, FROM_MTE2)
    else:
        _sync_cv_id(BASE_ID + 1, WAIT, FROM_MTE2)


@triton.jit
def _load_sink_params(Sinks, head):
    sink_val = tl.load(Sinks + head)
    sink_clamped = tl.minimum(sink_val, 1e30)
    sink_floor = tl.maximum(sink_clamped, -1e30)
    sink_keep = (sink_val != float("inf")).to(tl.float32)
    return sink_clamped, sink_floor, sink_keep


@triton.jit
def _alloc_dequant_scratch(DEQUANT_ROWS: tl.constexpr, SCRATCH_COLS: tl.constexpr):
    """Allocate uninitialized UB scratch for dequant with a 32-byte marker write."""
    scratch_ub = tle.dsa.alloc(
        (DEQUANT_ROWS, SCRATCH_COLS),
        dtype=tl.bfloat16,
        mem_addr_space=tle.dsa.ascend.UB,
    )
    head_sub = tle.dsa.subview(scratch_ub, [0, 0], [1, 16], [1, 1])
    tle.dsa.to_buffer(tl.zeros((1, 16), dtype=tl.bfloat16), bind_buffer=head_sub)
    return tle.dsa.to_tensor(scratch_ub)


@triton.jit
def _dequant_kv_tile(
    request,
    tile,
    slot,
    sub,
    win_cache_i64,
    cmp_cache_i64,
    OriTable,
    CmpTable,
    CmpIndices,
    win_start,
    win_count,
    count,
    max_cmp,
    ori_cols,
    cmp_cols,
    topk,
    Staged,
    scratch,
    SB: tl.constexpr,
    TILE_N: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    SINGLE_POOL: tl.constexpr,
):
    """Dequantize one TILE_N-token FP8 KV tile directly from live tables/indices."""
    pool_w = tl.make_block_ptr(
        win_cache_i64, (1 << 40, 1), (1, 1), (0, 0), (SB, 1), (1, 0)
    )
    pool_c = (
        pool_w
        if SINGLE_POOL
        else tl.make_block_ptr(
            cmp_cache_i64, (1 << 40, 1), (1, 1), (0, 0), (SB, 1), (1, 0)
        )
    )
    req_i64 = request.to(tl.int64)
    ori_tbl = tl.make_block_ptr(
        OriTable + req_i64 * ori_cols, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0)
    )
    cmp_tbl = (
        ori_tbl
        if SINGLE_POOL
        else tl.make_block_ptr(
            CmpTable + req_i64 * cmp_cols, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0)
        )
    )
    cmp_idx = (
        tl.make_block_ptr(
            CmpIndices + req_i64 * topk, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0)
        )
        if HAS_INDICES
        else ori_tbl
    )
    has_idx_i64 = 1 if HAS_INDICES else 0
    for piece in tl.static_range(0, TILE_N // (2 * SB)):
        first = tile * TILE_N + piece * 2 * SB + sub * SB
        target = slot * TILE_N + piece * 2 * SB + sub * SB
        if (piece == 0 and tile == 0) or first < count:
            dst = tl.make_block_ptr(
                Staged + target.to(tl.int64) * _HEAD_DIM,
                (SB, _HEAD_DIM),
                (_HEAD_DIM, 1),
                (0, 0),
                (SB, _HEAD_DIM),
                (1, 0),
            )
            tle_raw.call(
                _raw_dequant_e4m3_ue8m0_rows,
                [
                    pool_w,
                    pool_c,
                    ori_tbl,
                    cmp_tbl,
                    cmp_idx,
                    _i64(first),
                    _i64(win_start),
                    _i64(win_count),
                    _i64(count),
                    _i64(ori_cols),
                    _i64(cmp_cols),
                    _i64(max_cmp),
                    _i64(has_idx_i64),
                    _i64(_PAGE_STRIDE),
                    _i64(_TOKEN_RECORD),
                    _i64(_SCALE_BLOCK),
                    _i64(_PAGE),
                    dst,
                    scratch,
                ],
                output_indices=[],
            )


@triton.jit
def _dequant_single_tile_split_half(
    request,
    tile,
    slot,
    sub,
    win_cache_i64,
    cmp_cache_i64,
    OriTable,
    CmpTable,
    CmpIndices,
    win_start,
    win_count,
    count,
    max_cmp,
    ori_cols,
    cmp_cols,
    topk,
    Staged,
    SCRATCH_COLS: tl.constexpr,
    TILE_N: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    SINGLE_POOL: tl.constexpr,
    scratch=None,
    CFA192_OPT: tl.constexpr = True,
):
    """Split-half single-tile FP8 dequant overlapping half-1 with Cube QK(half-0)."""
    HALF_N: tl.constexpr = TILE_N // 2
    HALF_DQ: tl.constexpr = HALF_N // 2
    if scratch is None:
        scratch = _alloc_dequant_scratch(HALF_DQ, SCRATCH_COLS)
    tile_rem = count - tile * TILE_N
    _dequant_kv_tile(
        request,
        tile * 2,
        slot * 2,
        sub,
        win_cache_i64,
        cmp_cache_i64,
        OriTable,
        CmpTable,
        CmpIndices,
        win_start,
        win_count,
        count,
        max_cmp,
        ori_cols,
        cmp_cols,
        topk,
        Staged,
        scratch,
        HALF_DQ,
        HALF_N,
        HAS_INDICES,
        SINGLE_POOL,
    )
    _sync_vc(0, 0, False)
    if tile_rem > HALF_N:
        if CFA192_OPT and TILE_N == 256:
            if tile_rem <= HALF_N + 64:
                _dequant_kv_tile(
                    request,
                    tile * 4 + 2,
                    slot * 4 + 2,
                    sub,
                    win_cache_i64,
                    cmp_cache_i64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    win_start,
                    win_count,
                    count,
                    max_cmp,
                    ori_cols,
                    cmp_cols,
                    topk,
                    Staged,
                    scratch,
                    32,
                    64,
                    HAS_INDICES,
                    SINGLE_POOL,
                )
            else:
                _dequant_kv_tile(
                    request,
                    tile * 2 + 1,
                    slot * 2 + 1,
                    sub,
                    win_cache_i64,
                    cmp_cache_i64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    win_start,
                    win_count,
                    count,
                    max_cmp,
                    ori_cols,
                    cmp_cols,
                    topk,
                    Staged,
                    scratch,
                    HALF_DQ,
                    HALF_N,
                    HAS_INDICES,
                    SINGLE_POOL,
                )
        else:
            _dequant_kv_tile(
                request,
                tile * 2 + 1,
                slot * 2 + 1,
                sub,
                win_cache_i64,
                cmp_cache_i64,
                OriTable,
                CmpTable,
                CmpIndices,
                win_start,
                win_count,
                count,
                max_cmp,
                ori_cols,
                cmp_cols,
                topk,
                Staged,
                scratch,
                HALF_DQ,
                HALF_N,
                HAS_INDICES,
                SINGLE_POOL,
            )
        _sync_vc(1, 0, False)


@triton.jit
def _dequant_192_tile(
    request,
    slot,
    sub,
    win_cache_i64,
    cmp_cache_i64,
    OriTable,
    CmpTable,
    CmpIndices,
    win_start,
    win_count,
    count,
    max_cmp,
    ori_cols,
    cmp_cols,
    topk,
    Staged,
    scratch,
    HAS_INDICES: tl.constexpr,
    SINGLE_POOL: tl.constexpr,
):
    """Dequantize <= 192 tokens (64+64 for 0..127 and balanced 32+32 for 128..191)."""
    _dequant_kv_tile(
        request,
        0,
        slot * 2,
        sub,
        win_cache_i64,
        cmp_cache_i64,
        OriTable,
        CmpTable,
        CmpIndices,
        win_start,
        win_count,
        count,
        max_cmp,
        ori_cols,
        cmp_cols,
        topk,
        Staged,
        scratch,
        64,
        128,
        HAS_INDICES,
        SINGLE_POOL,
    )
    if count > 128:
        _dequant_kv_tile(
            request,
            2,
            slot * 4 + 2,
            sub,
            win_cache_i64,
            cmp_cache_i64,
            OriTable,
            CmpTable,
            CmpIndices,
            win_start,
            win_count,
            count,
            max_cmp,
            ori_cols,
            cmp_cols,
            topk,
            Staged,
            scratch,
            32,
            64,
            HAS_INDICES,
            SINGLE_POOL,
        )


@triton.jit
def _fold_pv_gm_bf16(
    Partial,
    Acc,
    Out,
    req,
    pv_bank_base,
    acc_base,
    head_base,
    alpha_v,
    beta_v,
    scale_v,
    is_first,
    is_last,
):
    """Fold [32, 512] BF16 Partial into L2-GM FP32 Acc / BF16 Out in [32, 128] chunks."""
    head = head_base + tl.arange(0, _SUB_HEADS)
    col128 = tl.arange(0, 128)
    out_base = req.to(tl.int64) * _HEADS * _HEAD_DIM
    for c_off in range(0, _HEAD_DIM, 128):
        cols = c_off + col128
        pv_slice = tl.load(
            Partial + pv_bank_base + head[:, None] * _HEAD_DIM + cols[None, :]
        ).to(tl.float32)
        pv_term = pv_slice * beta_v[:, None]
        if is_first:
            if is_last:
                out_val = (pv_term * scale_v[:, None]).to(tl.bfloat16)
                tl.store(
                    Out + out_base + head[:, None] * _HEAD_DIM + cols[None, :], out_val
                )
            else:
                tl.store(
                    Acc + acc_base + head[:, None] * _HEAD_DIM + cols[None, :], pv_term
                )
        else:
            acc_old = tl.load(
                Acc + acc_base + head[:, None] * _HEAD_DIM + cols[None, :]
            )
            acc_new = acc_old * alpha_v[:, None] + pv_term
            if is_last:
                out_val = (acc_new * scale_v[:, None]).to(tl.bfloat16)
                tl.store(
                    Out + out_base + head[:, None] * _HEAD_DIM + cols[None, :], out_val
                )
            else:
                tl.store(
                    Acc + acc_base + head[:, None] * _HEAD_DIM + cols[None, :], acc_new
                )


@triton.jit
def _compute_lse_weights(
    run_lse, tile_lse, sink_clamped, sink_floor, sink_keep, is_first
):
    """Branchless online-softmax LSE merge + sink scale (minimal V<->S sync)."""
    eff_run_lse = tl.where(is_first, -float("inf"), run_lse)
    m = tl.maximum(eff_run_lse, tile_lse)
    safe_m = tl.maximum(m, -1e30)
    w_old = tl.exp(eff_run_lse - safe_m)
    w_new = tl.exp(tile_lse - safe_m)
    w_tot = w_old + w_new
    inv_w = 1.0 / (w_tot + 1e-30)
    alpha_v = w_old * inv_w
    beta_v = w_new * inv_w
    new_lse = safe_m + tl.log(w_tot)

    safe_f = tl.maximum(new_lse, sink_floor)
    w_att = tl.exp(new_lse - safe_f)
    w_snk = tl.exp(sink_clamped - safe_f)
    scale_v = (w_att * sink_keep) / (w_att + w_snk + 1e-30)
    return alpha_v, beta_v, scale_v, new_lse


# --- Kernel 1: Single-tile decode (SWA 128 & short CFA/SCFA <=256, direct BF16 Fixpipe) ---


@triton.jit
def _window_softmax_and_store(
    Scores,
    Weights,
    CmpIndices,
    Count,
    WinCount,
    MaxCmp,
    sink_clamped,
    sink_floor,
    sink_keep,
    SOFTMAX_SCALE,
    topk,
    slot,
    req,
    head,
    inner,
    TILE_N: tl.constexpr,
    HAS_INDICES: tl.constexpr,
):
    """Numerically stable single-tile softmax with +-inf sink & zero-denom guards."""
    count = tl.load(Count + req)
    bank_base = slot.to(tl.int64) * 64 * TILE_N
    score = tl.load(Scores + bank_base + head[:, None] * TILE_N + inner[None, :])
    if HAS_INDICES:
        win_count = tl.load(WinCount + req)
        tok_valid = _compute_tile_tok_valid(
            CmpIndices,
            MaxCmp,
            req,
            0,
            count,
            win_count,
            topk,
            inner,
            TILE_N,
            True,
        )
        scaled = tl.where(tok_valid[None, :], score * SOFTMAX_SCALE, -float("inf"))
    else:
        scaled = score * SOFTMAX_SCALE
        if count < TILE_N:
            scaled = tl.where((inner < count)[None, :], scaled, -float("inf"))
    safe_max = tl.maximum(tl.max(scaled, 1), sink_floor)
    weight = tl.exp(scaled - safe_max[:, None])
    sink_w = tl.exp(sink_clamped - safe_max)
    denom = tl.sum(weight, 1) + sink_w
    inv_d = sink_keep / (denom + 1e-30)
    prob = weight * inv_d[:, None]
    tl.store(
        Weights + bank_base + head[:, None] * TILE_N + inner[None, :],
        prob.to(tl.bfloat16),
    )


@triton.jit
def _window_cube_step_db(
    Q,
    Tile,
    Scores,
    Weights,
    Out,
    q_l1,
    kv_l1_0,
    kv_l1_1,
    p_l1,
    cc_l0,
    pid,
    programs,
    step,
    steps,
    TILE_N: tl.constexpr,
):
    """One Cube wave iteration with 2-bank L1 KV double buffering (TILE_N <= 128)."""
    req = pid + step * programs
    bank = step & 1
    nbank = 1 - bank
    if step + 1 < steps:
        nreq = req + programs
        _cube_nd2nz_bf16(Q + nreq.to(tl.int64) * 64 * 512, q_l1, 64, 512)
        _sync_vc(nbank, 0, True)
        ntile_ptr = Tile + (pid * 2 + nbank).to(tl.int64) * TILE_N * 512
        nscore_ptr = Scores + (pid * 2 + nbank).to(tl.int64) * 64 * TILE_N
        kv_n_off = tl.where(nbank == 0, kv_l1_0, kv_l1_1)
        _cube_nd2nz_bf16(ntile_ptr, kv_n_off, TILE_N, 512)
        _cube_qk_bf16(q_l1, kv_n_off, cc_l0, nscore_ptr, TILE_N)
        _sync_cv(nbank, 2, False, False)

    _sync_vc(bank, 4, True)
    _cube_nd2nz_bf16(
        Weights + (pid * 2 + bank).to(tl.int64) * 64 * TILE_N, p_l1, 64, TILE_N
    )
    if step + 2 < steps:
        _sync_cv(bank, 6, False, True)
    out_ptr = Out + req.to(tl.int64) * 64 * 512
    kv_c_off = tl.where(bank == 0, kv_l1_0, kv_l1_1)
    _cube_pv_bf16(p_l1, kv_c_off, cc_l0, out_ptr, TILE_N, True)


@triton.jit
def _window_vec_step_db(
    WinCacheI64,
    CmpCacheI64,
    OriTable,
    CmpTable,
    CmpIndices,
    WinStart,
    Count,
    WinCount,
    MaxCmp,
    Sinks,
    Tile,
    Scores,
    Weights,
    sink_clamped,
    sink_floor,
    sink_keep,
    scratch,
    SOFTMAX_SCALE,
    pid,
    sub,
    programs,
    ori_cols,
    cmp_cols,
    topk,
    step,
    steps,
    head,
    inner,
    TILE_N: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    SINGLE_POOL: tl.constexpr,
):
    """One Vector wave iteration for 2-bank L1 pipeline (32-head wide softmax)."""
    req = pid + step * programs
    bank = step & 1
    _sync_cv(bank, 2, True, False)
    _window_softmax_and_store(
        Scores,
        Weights,
        CmpIndices,
        Count,
        WinCount,
        MaxCmp,
        sink_clamped,
        sink_floor,
        sink_keep,
        SOFTMAX_SCALE,
        topk,
        pid * 2 + bank,
        req,
        head,
        inner,
        TILE_N,
        HAS_INDICES,
    )
    _sync_vc(bank, 4, False)
    if step + 2 < steps:
        _sync_cv(bank, 6, True, True)
        freq = req + 2 * programs
        _dequant_kv_tile(
            freq,
            0,
            pid * 2 + bank,
            sub,
            WinCacheI64,
            CmpCacheI64,
            OriTable,
            CmpTable,
            CmpIndices,
            tl.load(WinStart + freq),
            tl.load(WinCount + freq),
            tl.load(Count + freq),
            tl.load(MaxCmp + freq),
            ori_cols,
            cmp_cols,
            topk,
            Tile,
            scratch,
            DEQUANT_ROWS,
            TILE_N,
            HAS_INDICES,
            SINGLE_POOL,
        )
        _sync_vc(bank, 0, False)


@triton.jit
def _sharedkv_fp8_window_kernel(
    Q,
    WinCacheI64,
    CmpCacheI64,
    OriTable,
    CmpTable,
    CmpIndices,
    WinStart,
    Count,
    WinCount,
    MaxCmp,
    Sinks,
    Tile,
    Scores,
    Weights,
    Out,
    SOFTMAX_SCALE,
    batch,
    programs,
    ori_cols,
    cmp_cols,
    topk,
    TILE_N: tl.constexpr,
    CONST_STEPS: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr,
    SCRATCH_COLS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    SINGLE_POOL: tl.constexpr,
    CFA192_OPT: tl.constexpr = True,
):
    """Single-tile decode (SWA 128 & short CFA/SCFA <=256) with direct BF16 output."""
    pid = tl.program_id(0)

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, Scores)
        q_l1: tl.constexpr = 0
        cc_l0: tl.constexpr = 0
        kv_bytes: tl.constexpr = TILE_N * 1024
        kv_l1_0: tl.constexpr = 65536
        kv_l1_1: tl.constexpr = kv_l1_0 + kv_bytes
        p_l1_single: tl.constexpr = kv_l1_0 + kv_bytes
        p_l1_db: tl.constexpr = kv_l1_1 + kv_bytes
        tl.static_assert(TILE_N == 128 or TILE_N == 256)
        # Single-bank L1 fits within 512 KiB; double-bank fits within 1 MiB (910B L1).
        tl.static_assert(p_l1_single + 64 * TILE_N * 2 <= 512 * 1024)
        tl.static_assert(p_l1_db + 64 * TILE_N * 2 <= 1024 * 1024)

        if CONST_STEPS == 1 and TILE_N == 256:
            count0 = tl.load(Count + pid)
            _cube_single_tile_split_half(
                Q,
                Tile,
                Scores,
                Weights,
                Out,
                q_l1,
                cc_l0,
                pid,
                pid,
                pid,
                count0,
                TILE_N,
                CFA192_OPT,
            )
        elif CONST_STEPS == 1:
            count0 = tl.load(Count + pid)
            _cube_nd2nz_bf16(Q + pid.to(tl.int64) * 64 * 512, q_l1, 64, 512)
            _sync_vc(0, 0, True)
            _cube_nd2nz_bf16(
                Tile + pid.to(tl.int64) * TILE_N * 512, kv_l1_0, TILE_N, 512
            )
            _cube_qk_bf16(
                q_l1, kv_l1_0, cc_l0, Scores + pid.to(tl.int64) * 64 * TILE_N, TILE_N
            )
            _sync_cv(0, 2, False, False)
            _sync_vc(0, 4, True)
            _cube_nd2nz_bf16(
                Weights + pid.to(tl.int64) * 64 * TILE_N, p_l1_single, 64, TILE_N
            )
            _cube_pv_bf16_bounded(
                p_l1_single,
                kv_l1_0,
                cc_l0,
                Out + pid.to(tl.int64) * 64 * 512,
                count0,
                TILE_N,
                True,
            )
        elif TILE_N <= 128:
            _cube_nd2nz_bf16(Q + pid.to(tl.int64) * 64 * 512, q_l1, 64, 512)
            _sync_vc(0, 0, True)
            _cube_nd2nz_bf16(
                Tile + (pid * 2).to(tl.int64) * TILE_N * 512, kv_l1_0, TILE_N, 512
            )
            _cube_qk_bf16(
                q_l1,
                kv_l1_0,
                cc_l0,
                Scores + (pid * 2).to(tl.int64) * 64 * TILE_N,
                TILE_N,
            )
            _sync_cv(0, 2, False, False)
            if CONST_STEPS > 1:
                for step in tl.static_range(0, CONST_STEPS):
                    _window_cube_step_db(
                        Q,
                        Tile,
                        Scores,
                        Weights,
                        Out,
                        q_l1,
                        kv_l1_0,
                        kv_l1_1,
                        p_l1_db,
                        cc_l0,
                        pid,
                        programs,
                        step,
                        CONST_STEPS,
                        TILE_N,
                    )
            else:
                steps = (batch - pid + programs - 1) // programs
                for step in range(steps):
                    _window_cube_step_db(
                        Q,
                        Tile,
                        Scores,
                        Weights,
                        Out,
                        q_l1,
                        kv_l1_0,
                        kv_l1_1,
                        p_l1_db,
                        cc_l0,
                        pid,
                        programs,
                        step,
                        steps,
                        TILE_N,
                    )
        else:
            steps = (
                CONST_STEPS
                if CONST_STEPS > 1
                else (batch - pid + programs - 1) // programs
            )
            ran_192 = tl.full((), False, dtype=tl.int1)
            if CFA192_OPT:
                max_c = tl.zeros((), dtype=tl.int32)
                for s in range(steps):
                    max_c = tl.maximum(max_c, tl.load(Count + pid + s * programs))
                if max_c <= 192:
                    # 192-token 2-bank L1 pipeline: Q 64K + KV0 192K + KV1 192K + P 24K = 472K <= 512K.
                    kv192_l1_0: tl.constexpr = 65536
                    kv192_l1_1: tl.constexpr = 262144
                    p192_l1_0: tl.constexpr = 458752
                    p192_l1_1: tl.constexpr = 475136
                    tl.static_assert(p192_l1_1 + 8192 <= 512 * 1024)
                    count0 = tl.load(Count + pid)
                    _cube_nd2nz_bf16(Q + pid.to(tl.int64) * 64 * 512, q_l1, 64, 512)
                    _sync_vc(0, 0, True)
                    _cube_qk_192_bf16(
                        q_l1, kv192_l1_0, cc_l0, Tile, Scores, pid * 2, count0
                    )
                    _sync_cv(0, 2, False, False)
                    for step in range(steps):
                        _window_cube_step_db_192(
                            Q,
                            Tile,
                            Scores,
                            Weights,
                            Out,
                            Count,
                            q_l1,
                            kv192_l1_0,
                            kv192_l1_1,
                            p192_l1_0,
                            p192_l1_1,
                            cc_l0,
                            pid,
                            programs,
                            step,
                            steps,
                        )
                    ran_192 = tl.full((), True, dtype=tl.int1)
            if not ran_192:
                for step in range(steps):
                    req = pid + step * programs
                    bank = step & 1
                    slot = pid * 2 + bank
                    count = tl.load(Count + req)
                    _cube_single_tile_split_half(
                        Q,
                        Tile,
                        Scores,
                        Weights,
                        Out,
                        q_l1,
                        cc_l0,
                        req,
                        slot,
                        req,
                        count,
                        TILE_N,
                        CFA192_OPT,
                    )
                    if step + 2 < steps:
                        _sync_cv(bank, 6, False, True)

    with al.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id()
        head_base = sub * _SUB_HEADS

        steps = (
            CONST_STEPS if CONST_STEPS > 1 else (batch - pid + programs - 1) // programs
        )
        # Fire dequant(0) and wake Cube FIRST so setup overlaps QK(0).
        slot0 = pid if CONST_STEPS == 1 else pid * 2
        scratch = _alloc_dequant_scratch(DEQUANT_ROWS, SCRATCH_COLS)

        if TILE_N == 256 and CONST_STEPS != 1 and CFA192_OPT:
            max_c = tl.zeros((), dtype=tl.int32)
            for s in range(steps):
                max_c = tl.maximum(max_c, tl.load(Count + pid + s * programs))
            if max_c <= 192:
                _dequant_192_tile(
                    pid,
                    pid * 2,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + pid),
                    tl.load(WinCount + pid),
                    tl.load(Count + pid),
                    tl.load(MaxCmp + pid),
                    ori_cols,
                    cmp_cols,
                    topk,
                    Tile,
                    scratch,
                    HAS_INDICES,
                    SINGLE_POOL,
                )
                _sync_vc(0, 0, False)
                if steps > 1:
                    req1 = pid + programs
                    _dequant_192_tile(
                        req1,
                        pid * 2 + 1,
                        sub,
                        WinCacheI64,
                        CmpCacheI64,
                        OriTable,
                        CmpTable,
                        CmpIndices,
                        tl.load(WinStart + req1),
                        tl.load(WinCount + req1),
                        tl.load(Count + req1),
                        tl.load(MaxCmp + req1),
                        ori_cols,
                        cmp_cols,
                        topk,
                        Tile,
                        scratch,
                        HAS_INDICES,
                        SINGLE_POOL,
                    )
                    _sync_vc(1, 0, False)
                inner = tl.arange(0, TILE_N)
                head0 = head_base + tl.arange(0, 16)
                head1 = head_base + 16 + tl.arange(0, 16)
                sink_clamped_0, sink_floor_0, sink_keep_0 = _load_sink_params(
                    Sinks, head0
                )
                sink_clamped_1, sink_floor_1, sink_keep_1 = _load_sink_params(
                    Sinks, head1
                )
                for step in range(steps):
                    req = pid + step * programs
                    bank = step & 1
                    _sync_cv(bank, 2, True, False)
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_0,
                        sink_floor_0,
                        sink_keep_0,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head0,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_1,
                        sink_floor_1,
                        sink_keep_1,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head1,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _sync_vc(bank, 4, False)
                    if step + 2 < steps:
                        _sync_cv(bank, 6, True, True)
                        freq = req + 2 * programs
                        _dequant_192_tile(
                            freq,
                            pid * 2 + bank,
                            sub,
                            WinCacheI64,
                            CmpCacheI64,
                            OriTable,
                            CmpTable,
                            CmpIndices,
                            tl.load(WinStart + freq),
                            tl.load(WinCount + freq),
                            tl.load(Count + freq),
                            tl.load(MaxCmp + freq),
                            ori_cols,
                            cmp_cols,
                            topk,
                            Tile,
                            scratch,
                            HAS_INDICES,
                            SINGLE_POOL,
                        )
                        _sync_vc(bank, 0, False)
            else:
                _dequant_single_tile_split_half(
                    pid,
                    0,
                    slot0,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + pid),
                    tl.load(WinCount + pid),
                    tl.load(Count + pid),
                    tl.load(MaxCmp + pid),
                    ori_cols,
                    cmp_cols,
                    topk,
                    Tile,
                    SCRATCH_COLS,
                    TILE_N,
                    HAS_INDICES,
                    SINGLE_POOL,
                    scratch,
                    CFA192_OPT,
                )
                inner = tl.arange(0, TILE_N)
                head0 = head_base + tl.arange(0, 16)
                head1 = head_base + 16 + tl.arange(0, 16)
                sink_clamped_0, sink_floor_0, sink_keep_0 = _load_sink_params(
                    Sinks, head0
                )
                sink_clamped_1, sink_floor_1, sink_keep_1 = _load_sink_params(
                    Sinks, head1
                )
                for step in range(steps):
                    req = pid + step * programs
                    bank = step & 1
                    nbank = 1 - bank
                    _sync_cv(0, 2, True, False)
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_0,
                        sink_floor_0,
                        sink_keep_0,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head0,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_1,
                        sink_floor_1,
                        sink_keep_1,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head1,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _sync_vc(0, 4, False)
                    if step >= 1 and step + 1 < steps:
                        _sync_cv(nbank, 6, True, True)
                    if step + 1 < steps:
                        nreq = req + programs
                        _dequant_single_tile_split_half(
                            nreq,
                            0,
                            pid * 2 + nbank,
                            sub,
                            WinCacheI64,
                            CmpCacheI64,
                            OriTable,
                            CmpTable,
                            CmpIndices,
                            tl.load(WinStart + nreq),
                            tl.load(WinCount + nreq),
                            tl.load(Count + nreq),
                            tl.load(MaxCmp + nreq),
                            ori_cols,
                            cmp_cols,
                            topk,
                            Tile,
                            SCRATCH_COLS,
                            TILE_N,
                            HAS_INDICES,
                            SINGLE_POOL,
                            scratch,
                            CFA192_OPT,
                        )
        elif TILE_N == 256:
            _dequant_single_tile_split_half(
                pid,
                0,
                slot0,
                sub,
                WinCacheI64,
                CmpCacheI64,
                OriTable,
                CmpTable,
                CmpIndices,
                tl.load(WinStart + pid),
                tl.load(WinCount + pid),
                tl.load(Count + pid),
                tl.load(MaxCmp + pid),
                ori_cols,
                cmp_cols,
                topk,
                Tile,
                SCRATCH_COLS,
                TILE_N,
                HAS_INDICES,
                SINGLE_POOL,
                scratch,
                CFA192_OPT,
            )
            inner = tl.arange(0, TILE_N)
            head0 = head_base + tl.arange(0, 16)
            head1 = head_base + 16 + tl.arange(0, 16)
            sink_clamped_0, sink_floor_0, sink_keep_0 = _load_sink_params(Sinks, head0)
            sink_clamped_1, sink_floor_1, sink_keep_1 = _load_sink_params(Sinks, head1)
            if CONST_STEPS == 1:
                _sync_cv(0, 2, True, False)
                _window_softmax_and_store(
                    Scores,
                    Weights,
                    CmpIndices,
                    Count,
                    WinCount,
                    MaxCmp,
                    sink_clamped_0,
                    sink_floor_0,
                    sink_keep_0,
                    SOFTMAX_SCALE,
                    topk,
                    slot0,
                    pid,
                    head0,
                    inner,
                    TILE_N,
                    HAS_INDICES,
                )
                _window_softmax_and_store(
                    Scores,
                    Weights,
                    CmpIndices,
                    Count,
                    WinCount,
                    MaxCmp,
                    sink_clamped_1,
                    sink_floor_1,
                    sink_keep_1,
                    SOFTMAX_SCALE,
                    topk,
                    slot0,
                    pid,
                    head1,
                    inner,
                    TILE_N,
                    HAS_INDICES,
                )
                _sync_vc(0, 4, False)
            else:
                for step in range(steps):
                    req = pid + step * programs
                    bank = step & 1
                    nbank = 1 - bank
                    _sync_cv(0, 2, True, False)
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_0,
                        sink_floor_0,
                        sink_keep_0,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head0,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_1,
                        sink_floor_1,
                        sink_keep_1,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head1,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _sync_vc(0, 4, False)
                    if step >= 1 and step + 1 < steps:
                        _sync_cv(nbank, 6, True, True)
                    if step + 1 < steps:
                        nreq = req + programs
                        _dequant_single_tile_split_half(
                            nreq,
                            0,
                            pid * 2 + nbank,
                            sub,
                            WinCacheI64,
                            CmpCacheI64,
                            OriTable,
                            CmpTable,
                            CmpIndices,
                            tl.load(WinStart + nreq),
                            tl.load(WinCount + nreq),
                            tl.load(Count + nreq),
                            tl.load(MaxCmp + nreq),
                            ori_cols,
                            cmp_cols,
                            topk,
                            Tile,
                            SCRATCH_COLS,
                            TILE_N,
                            HAS_INDICES,
                            SINGLE_POOL,
                            scratch,
                            CFA192_OPT,
                        )
        else:
            _dequant_kv_tile(
                pid,
                0,
                slot0,
                sub,
                WinCacheI64,
                CmpCacheI64,
                OriTable,
                CmpTable,
                CmpIndices,
                tl.load(WinStart + pid),
                tl.load(WinCount + pid),
                tl.load(Count + pid),
                tl.load(MaxCmp + pid),
                ori_cols,
                cmp_cols,
                topk,
                Tile,
                scratch,
                DEQUANT_ROWS,
                TILE_N,
                HAS_INDICES,
                SINGLE_POOL,
            )
            _sync_vc(0, 0, False)
            if CONST_STEPS != 1 and (CONST_STEPS > 1 or steps > 1):
                req1 = pid + programs
                _dequant_kv_tile(
                    req1,
                    0,
                    pid * 2 + 1,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + req1),
                    tl.load(WinCount + req1),
                    tl.load(Count + req1),
                    tl.load(MaxCmp + req1),
                    ori_cols,
                    cmp_cols,
                    topk,
                    Tile,
                    scratch,
                    DEQUANT_ROWS,
                    TILE_N,
                    HAS_INDICES,
                    SINGLE_POOL,
                )
                _sync_vc(1, 0, False)

            inner = tl.arange(0, TILE_N)
            head = head_base + tl.arange(0, _SUB_HEADS)
            sink_clamped, sink_floor, sink_keep = _load_sink_params(Sinks, head)

            if CONST_STEPS == 1:
                _sync_cv(0, 2, True, False)
                _window_softmax_and_store(
                    Scores,
                    Weights,
                    CmpIndices,
                    Count,
                    WinCount,
                    MaxCmp,
                    sink_clamped,
                    sink_floor,
                    sink_keep,
                    SOFTMAX_SCALE,
                    topk,
                    slot0,
                    pid,
                    head,
                    inner,
                    TILE_N,
                    HAS_INDICES,
                )
                _sync_vc(0, 4, False)
            elif CONST_STEPS > 1:
                for step in tl.static_range(0, CONST_STEPS):
                    _window_vec_step_db(
                        WinCacheI64,
                        CmpCacheI64,
                        OriTable,
                        CmpTable,
                        CmpIndices,
                        WinStart,
                        Count,
                        WinCount,
                        MaxCmp,
                        Sinks,
                        Tile,
                        Scores,
                        Weights,
                        sink_clamped,
                        sink_floor,
                        sink_keep,
                        scratch,
                        SOFTMAX_SCALE,
                        pid,
                        sub,
                        programs,
                        ori_cols,
                        cmp_cols,
                        topk,
                        step,
                        CONST_STEPS,
                        head,
                        inner,
                        TILE_N,
                        DEQUANT_ROWS,
                        HAS_INDICES,
                        SINGLE_POOL,
                    )
            else:
                for step in range(steps):
                    _window_vec_step_db(
                        WinCacheI64,
                        CmpCacheI64,
                        OriTable,
                        CmpTable,
                        CmpIndices,
                        WinStart,
                        Count,
                        WinCount,
                        MaxCmp,
                        Sinks,
                        Tile,
                        Scores,
                        Weights,
                        sink_clamped,
                        sink_floor,
                        sink_keep,
                        scratch,
                        SOFTMAX_SCALE,
                        pid,
                        sub,
                        programs,
                        ori_cols,
                        cmp_cols,
                        topk,
                        step,
                        steps,
                        head,
                        inner,
                        TILE_N,
                        DEQUANT_ROWS,
                        HAS_INDICES,
                        SINGLE_POOL,
                    )


# --- Kernel 2: Unified multi-tile request / split-K attention kernel ---


@triton.jit
def _compute_tile_tok_valid(
    CmpIndices,
    MaxCmp,
    req,
    tile,
    count,
    win_count,
    topk,
    inner,
    TILE_N: tl.constexpr,
    HAS_INDICES: tl.constexpr,
):
    """Per-token validity mask for one TILE_N tile (contiguous burst for tile > 0)."""
    col = tile * TILE_N + inner
    in_count = col < count
    if HAS_INDICES:
        max_cmp = tl.load(MaxCmp + req)
        if tile > 0:
            idx_off = tile * TILE_N - win_count + inner
            in_topk = in_count & (idx_off < topk)
            picked = tl.load(
                CmpIndices + req.to(tl.int64) * topk + idx_off,
                mask=in_topk,
                other=-1,
            )
            tok_valid = in_topk & (picked >= 0) & (picked < max_cmp)
        elif win_count < TILE_N:
            idx_off = tl.maximum(0, inner - win_count)
            in_cmp = in_count & (inner >= win_count) & (idx_off < topk)
            picked = tl.load(
                CmpIndices + req.to(tl.int64) * topk + idx_off,
                mask=in_cmp,
                other=-1,
            )
            tok_valid = (in_count & (inner < win_count)) | (
                in_cmp & (picked >= 0) & (picked < max_cmp)
            )
        else:
            tok_valid = in_count
    else:
        tok_valid = in_count
    return tok_valid


@triton.jit
def _tile_softmax_and_lse(
    Scores,
    bank_base,
    head,
    inner,
    tok_valid,
    SOFTMAX_SCALE,
    TILE_N: tl.constexpr,
):
    """Numerically stable per-tile softmax returning (prob [32, TILE_N], tile_lse [32])."""
    score = tl.load(Scores + bank_base + head[:, None] * TILE_N + inner[None, :])
    scaled = tl.where(tok_valid[None, :], score * SOFTMAX_SCALE, -float("inf"))
    tile_max = tl.max(scaled, 1)
    safe_tile_max = tl.maximum(tile_max, -1e30)
    weight = tl.exp(scaled - safe_tile_max[:, None])
    tile_sum = tl.sum(weight, 1)
    inv_sum = 1.0 / (tile_sum + 1e-30)
    prob = weight * inv_sum[:, None]
    tile_lse = safe_tile_max + tl.log(tile_sum)
    return prob, tile_lse


@triton.jit
def _split_tile_softmax_store(
    Scores,
    Weights,
    PartLse,
    bank_base,
    part_id,
    head_base,
    inner,
    tok_valid,
    SOFTMAX_SCALE,
    bank,
    wait_weights,
    TILE_N: tl.constexpr,
):
    """Per-tile softmax + PartLse/Weights store (32h at TN<=128, 16hx2 at TN==256)."""
    lse_base = part_id.to(tl.int64) * _HEADS
    if TILE_N <= 128:
        head = head_base + tl.arange(0, _SUB_HEADS)
        prob, tile_lse = _tile_softmax_and_lse(
            Scores, bank_base, head, inner, tok_valid, SOFTMAX_SCALE, TILE_N
        )
        tl.store(PartLse + lse_base + head, tile_lse)
        if wait_weights:
            _sync_cv(bank, 6, True, True)
        tl.store(
            Weights + bank_base + head[:, None] * TILE_N + inner[None, :],
            prob.to(tl.bfloat16),
        )
    else:
        head0 = head_base + tl.arange(0, 16)
        prob0, lse0 = _tile_softmax_and_lse(
            Scores, bank_base, head0, inner, tok_valid, SOFTMAX_SCALE, TILE_N
        )
        tl.store(PartLse + lse_base + head0, lse0)
        if wait_weights:
            _sync_cv(bank, 6, True, True)
        tl.store(
            Weights + bank_base + head0[:, None] * TILE_N + inner[None, :],
            prob0.to(tl.bfloat16),
        )
        head1 = head_base + 16 + tl.arange(0, 16)
        prob1, lse1 = _tile_softmax_and_lse(
            Scores, bank_base, head1, inner, tok_valid, SOFTMAX_SCALE, TILE_N
        )
        tl.store(PartLse + lse_base + head1, lse1)
        tl.store(
            Weights + bank_base + head1[:, None] * TILE_N + inner[None, :],
            prob1.to(tl.bfloat16),
        )


@triton.jit
def _requests_cube_step(
    Q,
    TaskRequests,
    TaskPartitions,
    Staged,
    Scores,
    Weights,
    Partial,
    Out,
    q_l1,
    kv_l1_0,
    kv_l1_1,
    p_l1,
    cc_l0,
    pid,
    task_stride,
    task,
    tasks,
    last_q_req,
    TILE_N: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    """One Cube iteration of 2-bank L1 multi-tile SCFA/CFA decode (TILE_N <= 128)."""
    bank = task & 1
    nbank = 1 - bank
    if task + 1 < tasks:
        nreq = tl.load(TaskRequests + pid * task_stride + task + 1)
        if nreq != last_q_req:
            _cube_nd2nz_bf16(Q + nreq.to(tl.int64) * 64 * 512, q_l1, 64, 512)
            last_q_req = nreq
        _sync_vc(nbank, 0, True)
        ntile_ptr = Staged + (pid * 2 + nbank).to(tl.int64) * TILE_N * 512
        nscore_ptr = Scores + (pid * 2 + nbank).to(tl.int64) * 64 * TILE_N
        kv_n_off = tl.where(nbank == 0, kv_l1_0, kv_l1_1)
        _cube_nd2nz_bf16(ntile_ptr, kv_n_off, TILE_N, 512)
        _cube_qk_bf16(q_l1, kv_n_off, cc_l0, nscore_ptr, TILE_N)
        _sync_cv(nbank, 2, False, False)

    _sync_vc(bank, 4, True)
    _cube_nd2nz_bf16(
        Weights + (pid * 2 + bank).to(tl.int64) * 64 * TILE_N,
        p_l1,
        64,
        TILE_N,
    )
    if IS_SPLIT:
        if task + 2 < tasks:
            _sync_cv(bank, 6, False, True)
        part_id = tl.load(TaskPartitions + pid * task_stride + task)
        pv_dst = Out + part_id.to(tl.int64) * 64 * 512
    else:
        pv_dst = Partial + (pid * 2 + bank).to(tl.int64) * 64 * 512
    kv_c_off = tl.where(bank == 0, kv_l1_0, kv_l1_1)
    _cube_pv_bf16(p_l1, kv_c_off, cc_l0, pv_dst, TILE_N, True)
    if not IS_SPLIT:
        _sync_cv(bank, 6, False, False)
    return last_q_req


@triton.jit
def _requests_vec_deferred_fold(
    Partial,
    Acc,
    Out,
    pid,
    nbank,
    task,
    prev_req,
    prev_tflag,
    run_lse,
    prev_lse,
    sink_clamped,
    sink_floor,
    sink_keep,
    acc_base,
    head_base,
):
    """1-task deferred LSE + BF16 PV fold (unconditional run_lse update)."""
    p_first = (prev_tflag & 2) != 0
    p_last = (prev_tflag & 4) != 0
    alpha_v, beta_v, scale_v, cand_lse = _compute_lse_weights(
        run_lse, prev_lse, sink_clamped, sink_floor, sink_keep, p_first
    )
    run_lse = tl.where(task > 0, cand_lse, run_lse)
    if task > 0:
        _sync_cv(nbank, 6, True, False)
        prev_pv = (pid * 2 + nbank).to(tl.int64) * _HEADS * _HEAD_DIM
        _fold_pv_gm_bf16(
            Partial,
            Acc,
            Out,
            prev_req,
            prev_pv,
            acc_base,
            head_base,
            alpha_v,
            beta_v,
            scale_v,
            p_first,
            p_last,
        )
    return run_lse


@triton.jit
def _sharedkv_fp8_requests_kernel(
    Q,
    WinCacheI64,
    CmpCacheI64,
    OriTable,
    CmpTable,
    CmpIndices,
    WinStart,
    Count,
    WinCount,
    MaxCmp,
    Sinks,
    TaskRequests,
    TaskTiles,
    TaskFlags,
    TaskPartitions,
    TaskCounts,
    Staged,
    Scores,
    Weights,
    Partial,
    Acc,
    Out,
    PartLse,
    SOFTMAX_SCALE,
    ori_cols,
    cmp_cols,
    topk,
    task_stride,
    task_programs,
    TILE_N: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr,
    SCRATCH_COLS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    SINGLE_TASK: tl.constexpr,
    CFA192_OPT: tl.constexpr = True,
):
    """Unified SCFA/CFA decode kernel with direct live tables & pure-TLE softmax."""
    pid = tl.program_id(0)

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, Scores)
        tasks = tl.where(
            pid < task_programs,
            tl.load(TaskCounts + tl.minimum(pid, task_programs - 1)),
            0,
        )
        if tasks > 0:
            q_l1: tl.constexpr = 0
            cc_l0: tl.constexpr = 0
            kv_bytes: tl.constexpr = TILE_N * 1024
            kv_l1_0: tl.constexpr = 65536
            kv_l1_1: tl.constexpr = kv_l1_0 + kv_bytes
            p_l1_single: tl.constexpr = kv_l1_0 + kv_bytes
            p_l1_db: tl.constexpr = kv_l1_1 + kv_bytes
            req0 = tl.load(TaskRequests + pid * task_stride)

            if SINGLE_TASK and TILE_N == 256:
                tile0 = tl.load(TaskTiles + pid * task_stride)
                tile_rem0 = tl.load(Count + req0) - tile0 * TILE_N
                part_id = tl.load(TaskPartitions + pid * task_stride)
                _cube_single_tile_split_half(
                    Q,
                    Staged,
                    Scores,
                    Weights,
                    Out,
                    q_l1,
                    cc_l0,
                    req0,
                    pid,
                    part_id,
                    tile_rem0,
                    TILE_N,
                    CFA192_OPT,
                )
            elif SINGLE_TASK:
                _cube_nd2nz_bf16(Q + req0.to(tl.int64) * 64 * 512, q_l1, 64, 512)
                _sync_vc(0, 0, True)
                _cube_nd2nz_bf16(
                    Staged + pid.to(tl.int64) * TILE_N * 512, kv_l1_0, TILE_N, 512
                )
                _cube_qk_bf16(
                    q_l1,
                    kv_l1_0,
                    cc_l0,
                    Scores + pid.to(tl.int64) * 64 * TILE_N,
                    TILE_N,
                )
                _sync_cv(0, 2, False, False)
                _sync_vc(0, 4, True)
                _cube_nd2nz_bf16(
                    Weights + pid.to(tl.int64) * 64 * TILE_N, p_l1_single, 64, TILE_N
                )
                part_id = tl.load(TaskPartitions + pid * task_stride)
                tile0 = tl.load(TaskTiles + pid * task_stride)
                tile_rem0 = tl.load(Count + req0) - tile0 * TILE_N
                _cube_pv_bf16_bounded(
                    p_l1_single,
                    kv_l1_0,
                    cc_l0,
                    Out + part_id.to(tl.int64) * 64 * 512,
                    tile_rem0,
                    TILE_N,
                    True,
                )
            else:
                slot0 = pid * 2
                _cube_nd2nz_bf16(Q + req0.to(tl.int64) * 64 * 512, q_l1, 64, 512)
                _sync_vc(0, 0, True)
                _cube_nd2nz_bf16(
                    Staged + slot0.to(tl.int64) * TILE_N * 512, kv_l1_0, TILE_N, 512
                )
                _cube_qk_bf16(
                    q_l1,
                    kv_l1_0,
                    cc_l0,
                    Scores + slot0.to(tl.int64) * 64 * TILE_N,
                    TILE_N,
                )
                _sync_cv(0, 2, False, False)
                last_q_req = req0
                for task in range(tasks):
                    last_q_req = _requests_cube_step(
                        Q,
                        TaskRequests,
                        TaskPartitions,
                        Staged,
                        Scores,
                        Weights,
                        Partial,
                        Out,
                        q_l1,
                        kv_l1_0,
                        kv_l1_1,
                        p_l1_db,
                        cc_l0,
                        pid,
                        task_stride,
                        task,
                        tasks,
                        last_q_req,
                        TILE_N,
                        IS_SPLIT,
                    )

    with al.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id()
        tasks = tl.where(
            pid < task_programs,
            tl.load(TaskCounts + tl.minimum(pid, task_programs - 1)),
            0,
        )
        if tasks > 0:
            scratch = _alloc_dequant_scratch(DEQUANT_ROWS, SCRATCH_COLS)
            # Fire dequant(0) and wake Cube FIRST so setup overlaps QK(0).
            slot0 = pid if SINGLE_TASK else pid * 2
            req0 = tl.load(TaskRequests + pid * task_stride)
            tile0 = tl.load(TaskTiles + pid * task_stride)
            win_count0 = tl.load(WinCount + req0)
            count0 = tl.load(Count + req0)
            max_cmp0 = tl.load(MaxCmp + req0)
            if SINGLE_TASK and TILE_N == 256:
                _dequant_single_tile_split_half(
                    req0,
                    tile0,
                    pid,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + req0),
                    win_count0,
                    count0,
                    max_cmp0,
                    ori_cols,
                    cmp_cols,
                    topk,
                    Staged,
                    SCRATCH_COLS,
                    TILE_N,
                    HAS_INDICES,
                    False,
                    scratch,
                    CFA192_OPT,
                )
            else:
                _dequant_kv_tile(
                    req0,
                    tile0,
                    slot0,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + req0),
                    win_count0,
                    count0,
                    max_cmp0,
                    ori_cols,
                    cmp_cols,
                    topk,
                    Staged,
                    scratch,
                    DEQUANT_ROWS,
                    TILE_N,
                    HAS_INDICES,
                    False,
                )
                _sync_vc(0, 0, False)

            head_base = sub * _SUB_HEADS
            inner = tl.arange(0, TILE_N)

            if SINGLE_TASK:
                _sync_cv(0, 2, True, False)
                bank_base = slot0.to(tl.int64) * 64 * TILE_N
                part_id = tl.load(TaskPartitions + pid * task_stride)
                tok_valid = _compute_tile_tok_valid(
                    CmpIndices,
                    MaxCmp,
                    req0,
                    tile0,
                    count0,
                    win_count0,
                    topk,
                    inner,
                    TILE_N,
                    HAS_INDICES,
                )
                _split_tile_softmax_store(
                    Scores,
                    Weights,
                    PartLse,
                    bank_base,
                    part_id,
                    head_base,
                    inner,
                    tok_valid,
                    SOFTMAX_SCALE,
                    0,
                    False,
                    TILE_N,
                )
                _sync_vc(0, 4, False)
            else:
                if not IS_SPLIT:
                    head = head_base + tl.arange(0, _SUB_HEADS)
                    acc_base = pid.to(tl.int64) * _HEADS * _HEAD_DIM
                    sink_clamped, sink_floor, sink_keep = _load_sink_params(Sinks, head)
                    run_lse = tl.full((_SUB_HEADS,), -float("inf"), tl.float32)
                    prev_lse = tl.full((_SUB_HEADS,), -float("inf"), tl.float32)
                    prev_req = req0
                    prev_tflag = tl.load(TaskFlags + pid * task_stride)

                if tasks > 1:
                    req1 = tl.load(TaskRequests + pid * task_stride + 1)
                    tile1 = tl.load(TaskTiles + pid * task_stride + 1)
                    _dequant_kv_tile(
                        req1,
                        tile1,
                        pid * 2 + 1,
                        sub,
                        WinCacheI64,
                        CmpCacheI64,
                        OriTable,
                        CmpTable,
                        CmpIndices,
                        tl.load(WinStart + req1),
                        tl.load(WinCount + req1),
                        tl.load(Count + req1),
                        tl.load(MaxCmp + req1),
                        ori_cols,
                        cmp_cols,
                        topk,
                        Staged,
                        scratch,
                        DEQUANT_ROWS,
                        TILE_N,
                        HAS_INDICES,
                        False,
                    )
                    _sync_vc(1, 0, False)

                for task in range(tasks):
                    bank = task & 1
                    nbank = 1 - bank
                    req = tl.load(TaskRequests + pid * task_stride + task)
                    tile = tl.load(TaskTiles + pid * task_stride + task)
                    if not IS_SPLIT:
                        tflag = tl.load(TaskFlags + pid * task_stride + task)
                    count = tl.load(Count + req)
                    win_count = tl.load(WinCount + req)

                    _sync_cv(bank, 2, True, False)
                    bank_base = (pid * 2 + bank).to(tl.int64) * 64 * TILE_N
                    tok_valid = _compute_tile_tok_valid(
                        CmpIndices,
                        MaxCmp,
                        req,
                        tile,
                        count,
                        win_count,
                        topk,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    if IS_SPLIT:
                        part_id = tl.load(TaskPartitions + pid * task_stride + task)
                        _split_tile_softmax_store(
                            Scores,
                            Weights,
                            PartLse,
                            bank_base,
                            part_id,
                            head_base,
                            inner,
                            tok_valid,
                            SOFTMAX_SCALE,
                            bank,
                            task >= 2,
                            TILE_N,
                        )
                    else:
                        prob, tile_lse = _tile_softmax_and_lse(
                            Scores,
                            bank_base,
                            head,
                            inner,
                            tok_valid,
                            SOFTMAX_SCALE,
                            TILE_N,
                        )
                        tl.store(
                            Weights
                            + bank_base
                            + head[:, None] * TILE_N
                            + inner[None, :],
                            prob.to(tl.bfloat16),
                        )
                    _sync_vc(bank, 4, False)

                    # Staged[bank] was already consumed by Cube before cv(bank, 2).
                    if task + 2 < tasks:
                        freq = tl.load(TaskRequests + pid * task_stride + task + 2)
                        ftile = tl.load(TaskTiles + pid * task_stride + task + 2)
                        _dequant_kv_tile(
                            freq,
                            ftile,
                            pid * 2 + bank,
                            sub,
                            WinCacheI64,
                            CmpCacheI64,
                            OriTable,
                            CmpTable,
                            CmpIndices,
                            tl.load(WinStart + freq),
                            tl.load(WinCount + freq),
                            tl.load(Count + freq),
                            tl.load(MaxCmp + freq),
                            ori_cols,
                            cmp_cols,
                            topk,
                            Staged,
                            scratch,
                            DEQUANT_ROWS,
                            TILE_N,
                            HAS_INDICES,
                            False,
                        )
                        _sync_vc(bank, 0, False)

                    if not IS_SPLIT:
                        run_lse = _requests_vec_deferred_fold(
                            Partial,
                            Acc,
                            Out,
                            pid,
                            nbank,
                            task,
                            prev_req,
                            prev_tflag,
                            run_lse,
                            prev_lse,
                            sink_clamped,
                            sink_floor,
                            sink_keep,
                            acc_base,
                            head_base,
                        )
                        prev_lse = tile_lse
                        prev_req = req
                        prev_tflag = tflag

                if not IS_SPLIT:
                    _requests_vec_deferred_fold(
                        Partial,
                        Acc,
                        Out,
                        pid,
                        (tasks - 1) & 1,
                        1,
                        prev_req,
                        prev_tflag,
                        run_lse,
                        prev_lse,
                        sink_clamped,
                        sink_floor,
                        sink_keep,
                        acc_base,
                        head_base,
                    )


logger = logging.getLogger(__name__)

NOPE_BYTES = 448
SCALE_GROUPS = 7
BLOCK_N = 128
WIDE_BLOCK_N = 256
# Per row in BF16 elements: output, scales, broadcast bias and two FP32 groups.
DEQUANT_SCRATCH_COLS = 512 + 16 + 128 + 2 * 2 * 64
WINDOW_DEQUANT_ROWS = 64
PROGRAM_LIMIT = MAX_AIC_CORES
SPLIT_K_MAX_BATCH = 32
SPLIT_K_MAX_TILES = 16
DEFAULT_SOFTMAX_SCALE = HEAD_DIM**-0.5

_SHAREDKV_LAUNCH_OPTIONS = {
    **LAUNCH_OPTIONS,
    "disable_auto_cv_work_space_manage": True,
}


def _compressed_extent(cmp_ratio, cmp_block_table, max_model_len):
    """Compressed positions a CFA call addresses, rounded up to a tile."""
    if cmp_ratio <= 1:
        return 0
    if cmp_block_table is None or cmp_block_table.ndim != 2:
        raise ValueError("CFA requires a rank-2 cmp_block_table.")
    extent = cmp_block_table.shape[1] * PAGE
    if max_model_len:
        extent = min(extent, -(-int(max_model_len) // int(cmp_ratio)))
    return max(PAGE, -(-extent // PAGE) * PAGE)


# --- device scheduling kernels ---


@triton.jit
def _schedule_counts_kernel(
    Seqused,
    WinCount,
    WinStart,
    Count,
    Tiles,
    MaxCmp,
    WINDOW: tl.constexpr,
    CMP_RATIO: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_BLOCK: tl.constexpr,
):
    """Per-request token counts, compressed extents, and tile counts from lengths."""
    rows = tl.arange(0, BATCH_BLOCK)
    valid = rows < BATCH
    used = tl.load(Seqused + rows, mask=valid, other=0)
    win = tl.minimum(used, WINDOW)
    max_cmp = tl.zeros((BATCH_BLOCK,), tl.int32)
    cmp_cnt = tl.zeros((BATCH_BLOCK,), tl.int32)
    if CMP_RATIO > 1:
        max_cmp = used // CMP_RATIO
        if HAS_INDICES:
            # Keep full TOPK width for any request with >=1 compressed token so
            # scattered -1 padding never drops trailing valid indices; per-layer
            # validity is checked live against CmpIndices and max_cmp.
            cmp_cnt = tl.where(used >= CMP_RATIO, TOPK, 0)
        else:
            cmp_cnt = tl.minimum(max_cmp, TOPK)
    count = win + cmp_cnt
    tl.store(WinCount + rows, win, mask=valid)
    tl.store(WinStart + rows, used - win, mask=valid)
    tl.store(Count + rows, count, mask=valid)
    tl.store(Tiles + rows, tl.maximum(1, tl.cdiv(count, TILE)), mask=valid)
    tl.store(MaxCmp + rows, max_cmp, mask=valid)


@triton.jit
def _schedule_assign_kernel(
    Tiles,
    Program,
    Offset,
    Loads,
    PROGRAMS: tl.constexpr,
    BATCH: tl.constexpr,
):
    """Greedy least-loaded program assignment of requests (ties -> lowest pid)."""
    lanes = tl.arange(0, PROGRAMS)
    loads = tl.zeros((PROGRAMS,), tl.int32)
    for request in range(BATCH):
        count = tl.load(Tiles + request)
        least = tl.min(loads)
        chosen = tl.min(tl.where(loads == least, lanes, PROGRAMS))
        tl.store(Program + request, chosen)
        tl.store(Offset + request, least)
        loads = tl.where(lanes == chosen, loads + count, loads)
    tl.store(Loads + lanes, loads)


@triton.jit
def _schedule_tasks_kernel(
    Tiles,
    Program,
    Offset,
    TaskRequests,
    TaskTiles,
    TaskFlags,
    TASK_STRIDE: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
):
    """Populate each program's request-tile queue (flags: 2=first, 4=last)."""
    request = tl.program_id(0)
    tiles = tl.arange(0, TILE_BLOCK)
    count = tl.load(Tiles + request)
    mine = tiles < count
    slot = tl.load(Program + request) * TASK_STRIDE + tl.load(Offset + request) + tiles
    flags = tl.where(tiles == 0, 2, 0) + tl.where(tiles + 1 == count, 4, 0)
    tl.store(TaskRequests + slot, request, mask=mine)
    tl.store(TaskTiles + slot, tiles, mask=mine)
    tl.store(TaskFlags + slot, flags, mask=mine)


@triton.jit
def _schedule_partitions_kernel(
    Tiles,
    TaskRequests,
    TaskTiles,
    TaskFlags,
    TaskPartitions,
    TaskCounts,
    PartitionOffsets,
    PartitionCounts,
    PROGRAMS: tl.constexpr,
    TASK_STRIDE: tl.constexpr,
    BATCH: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
):
    """Split-K contiguous partition assignment so adjacent tasks reuse Q in L1."""
    tiles = tl.arange(0, TILE_BLOCK)
    total_parts = 0
    for request in range(BATCH):
        total_parts += tl.load(Tiles + request)
    base_load = total_parts // PROGRAMS
    rem = total_parts % PROGRAMS
    big_load = base_load + 1
    split_pt = rem * big_load
    safe_base = tl.maximum(base_load, 1)

    taken = 0
    for request in range(BATCH):
        count = tl.load(Tiles + request)
        mine = tiles < count
        tl.store(PartitionOffsets + request, taken)
        tl.store(PartitionCounts + request, count)
        partition = taken + tl.cumsum(mine.to(tl.int32), 0) - 1
        in_big = partition < split_pt
        prog = tl.where(
            in_big,
            partition // big_load,
            rem + (partition - split_pt) // safe_base,
        )
        off = tl.where(
            in_big,
            partition % big_load,
            (partition - split_pt) % safe_base,
        )
        slot = prog * TASK_STRIDE + off
        tl.store(TaskRequests + slot, request, mask=mine)
        tl.store(TaskTiles + slot, tiles, mask=mine)
        tl.store(TaskFlags + slot, 6, mask=mine)
        tl.store(TaskPartitions + slot, partition, mask=mine)
        taken += count
    lanes = tl.arange(0, PROGRAMS)
    tl.store(
        TaskCounts + lanes,
        base_load + tl.where(lanes < rem, 1, 0),
    )


@triton.jit
def _sharedkv_fp8_merge_partitions_kernel(
    PartValues,
    PartLse,
    PartitionOffsets,
    PartitionCounts,
    Sinks,
    Out,
    MAX_PARTS: tl.constexpr,
    MERGE_HEADS: tl.constexpr,
):
    """Numerically stable merge of BF16 split-K partitions + attention sinks."""
    req = tl.program_id(0)
    head = tl.program_id(1) * MERGE_HEADS + tl.arange(0, MERGE_HEADS)
    col = tl.arange(0, _HEAD_DIM)
    base_part = tl.load(PartitionOffsets + req)
    count = tl.load(PartitionCounts + req)
    sink_clamped, sink_floor, sink_keep = _load_sink_params(Sinks, head)

    # Vectorized Pass 1: compute normalized partition weights outside the loop
    # so Pass 2 avoids both the zero-fill of acc and the final [H, D] rescale.
    p_idx = tl.arange(0, MAX_PARTS)
    p_mask = p_idx < count
    all_lse = tl.load(
        PartLse + (base_part + p_idx[:, None]).to(tl.int64) * _HEADS + head[None, :],
        mask=p_mask[:, None],
        other=-float("inf"),
    )
    safe_max = tl.maximum(tl.max(all_lse, axis=0), sink_floor)
    denom = tl.exp(sink_clamped - safe_max) + tl.sum(
        tl.exp(all_lse - safe_max[None, :]), axis=0
    )
    inv_d = sink_keep / (denom + 1e-30)

    part0 = base_part.to(tl.int64)
    w0 = tl.exp(tl.load(PartLse + part0 * _HEADS + head) - safe_max) * inv_d
    acc = (
        tl.load(
            PartValues
            + part0 * _HEADS * _HEAD_DIM
            + head[:, None] * _HEAD_DIM
            + col[None, :]
        ).to(tl.float32)
        * w0[:, None]
    )
    for idx in range(1, count):
        part = (base_part + idx).to(tl.int64)
        w = tl.exp(tl.load(PartLse + part * _HEADS + head) - safe_max) * inv_d
        p_val = tl.load(
            PartValues
            + part * _HEADS * _HEAD_DIM
            + head[:, None] * _HEAD_DIM
            + col[None, :]
        ).to(tl.float32)
        acc += p_val * w[:, None]
    tl.store(
        Out
        + req.to(tl.int64) * _HEADS * _HEAD_DIM
        + head[:, None] * _HEAD_DIM
        + col[None, :],
        acc.to(tl.bfloat16),
    )


def task_stride(batch, max_tokens, programs, tile_n=BLOCK_N):
    tiles = max(1, -(-max_tokens // tile_n))
    return -(-(batch * tiles) // programs) + tiles


# --- Host schedule (length/shape only) & direct live-table dispatch ---


class DecodeSchedule:
    """Reusable request-length/shape schedule metadata for one decode step.

    Decoupled from per-layer block tables and SCFA sparse indices: `plan()`
    populates only length-derived counts, task queues, and scratch workspaces,
    while attention kernels read live per-layer tables and indices directly.
    """

    def __init__(
        self,
        batch,
        seqused_kv,
        cmp_ratio,
        window,
        topk,
        has_indices,
        max_tokens,
        tile_n=BLOCK_N,
    ):
        device = seqused_kv.device
        self.batch = batch
        self.device = device
        self.window = window
        self.cmp_ratio = cmp_ratio
        self.topk = topk
        self.has_indices = has_indices
        self.max_tokens = max_tokens
        self.tile_n = tile_n
        self.seqused = seqused_kv
        # Inference tensors have no version counter. Their lengths must stay
        # immutable for the lifetime of the schedule, including graph replays.
        self.length_version = None if seqused_kv.is_inference() else seqused_kv._version
        fields = [
            torch.empty((batch,), dtype=torch.int32, device=device) for _ in range(5)
        ]
        _schedule_counts_kernel[(1,)](
            seqused_kv,
            *fields,
            WINDOW=window,
            CMP_RATIO=cmp_ratio,
            HAS_INDICES=has_indices,
            TOPK=topk,
            TILE=tile_n,
            BATCH=batch,
            BATCH_BLOCK=triton.next_power_of_2(max(1, batch)),
        )
        self.win_count, self.win_start, self.count, self.tiles, self.max_cmp = fields


def _window_programs(batch):
    """Whole-wave program count <= PROGRAM_LIMIT (exact divisor for b=1,4,8,32)."""
    waves = -(-batch // PROGRAM_LIMIT)
    return min(batch, -(-batch // waves))


def _alloc_program_scratch(schedule, programs, need_partial, need_acc=False, banks=2):
    dev = schedule.device
    tile_n = schedule.tile_n
    schedule.programs = programs
    schedule.tile = torch.zeros(
        (programs * banks, tile_n, HEAD_DIM), dtype=torch.bfloat16, device=dev
    )
    schedule.scores = torch.empty(
        (programs * banks, HEADS, tile_n), dtype=torch.float32, device=dev
    )
    schedule.weights = torch.empty(
        (programs * banks, HEADS, tile_n), dtype=torch.bfloat16, device=dev
    )
    schedule.partial = (
        torch.empty((programs * 2, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        if need_partial
        else torch.empty((1,), dtype=torch.bfloat16, device=dev)
    )
    schedule.acc = (
        torch.empty((programs, HEADS, HEAD_DIM), dtype=torch.float32, device=dev)
        if need_acc
        else torch.empty((1,), dtype=torch.float32, device=dev)
    )


def _setup_window(schedule):
    schedule.pipeline = "window"
    programs = _window_programs(schedule.batch)
    banks = 1 if schedule.batch == programs else 2
    _alloc_program_scratch(schedule, programs, False, False, banks=banks)


def _setup_requests(schedule):
    programs = min(PROGRAM_LIMIT, schedule.batch)
    dev = schedule.device
    tile_n = schedule.tile_n
    stride = task_stride(schedule.batch, schedule.max_tokens, programs, tile_n)
    # Greedy scheduling appends each task directly after the previous one.
    # Consumers stop at task_counts and never read unassigned slots.
    arrays = [
        torch.empty((programs, stride), dtype=torch.int32, device=dev) for _ in range(3)
    ]
    program = torch.empty((schedule.batch,), dtype=torch.int32, device=dev)
    offset = torch.empty((schedule.batch,), dtype=torch.int32, device=dev)
    counts = torch.empty((programs,), dtype=torch.int32, device=dev)
    _schedule_assign_kernel[(1,)](
        schedule.tiles,
        program,
        offset,
        counts,
        PROGRAMS=programs,
        BATCH=schedule.batch,
    )
    _schedule_tasks_kernel[(schedule.batch,)](
        schedule.tiles,
        program,
        offset,
        *arrays,
        TASK_STRIDE=stride,
        TILE_BLOCK=triton.next_power_of_2(max(1, -(-schedule.max_tokens // tile_n))),
    )
    schedule.pipeline = "requests"
    schedule.tasks = arrays
    schedule.task_counts = counts
    schedule.task_stride = stride
    schedule.task_partitions = torch.empty((1,), dtype=torch.int32, device=dev)
    schedule.part_lse = torch.empty((1,), dtype=torch.float32, device=dev)
    _alloc_program_scratch(schedule, programs, True, True)


def _setup_partition(schedule):
    dev = schedule.device
    tile_n = schedule.tile_n
    tiles = max(1, -(-schedule.max_tokens // tile_n))
    max_parts = schedule.batch * tiles
    programs = min(PROGRAM_LIMIT, max_parts)
    stride = max(1, -(-max_parts // programs))
    # Each program receives a contiguous prefix of partitions.
    arrays = [
        torch.empty((programs, stride), dtype=torch.int32, device=dev) for _ in range(4)
    ]
    schedule.pipeline = "partition"
    schedule.tasks = arrays[:3]
    schedule.task_partitions = arrays[3]
    schedule.task_counts = torch.empty((programs,), dtype=torch.int32, device=dev)
    schedule.task_stride = stride
    schedule.partition_stride = tiles
    schedule.partition_offsets = torch.empty(
        (schedule.batch,), dtype=torch.int32, device=dev
    )
    schedule.partition_counts = torch.empty(
        (schedule.batch,), dtype=torch.int32, device=dev
    )
    _schedule_partitions_kernel[(1,)](
        schedule.tiles,
        *arrays,
        schedule.task_counts,
        schedule.partition_offsets,
        schedule.partition_counts,
        PROGRAMS=programs,
        TASK_STRIDE=stride,
        BATCH=schedule.batch,
        TILE_BLOCK=triton.next_power_of_2(tiles),
    )
    schedule.partition_values = torch.empty(
        (max_parts, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=dev
    )
    schedule.part_lse = torch.empty((max_parts, HEADS), dtype=torch.float32, device=dev)
    banks = 1 if stride == 1 else 2
    _alloc_program_scratch(schedule, programs, False, False, banks=banks)


def _validate_live_inputs(
    schedule: DecodeSchedule,
    ori_block_table: torch.Tensor,
    cmp_block_table: Optional[torch.Tensor],
    cmp_sparse_indices: Optional[torch.Tensor],
    max_model_len: Optional[int],
):
    """Validate live per-layer block tables and sparse indices against schedule."""
    if ori_block_table.dim() != 2 or ori_block_table.shape[0] != schedule.batch:
        raise ValueError("ori_block_table must be [batch, cols] matching schedule.")
    if ori_block_table.shape[1] < 1:
        raise ValueError("ori_block_table must have at least one column.")
    if cmp_block_table is not None:
        if cmp_block_table.dim() != 2 or cmp_block_table.shape[0] != schedule.batch:
            raise ValueError("cmp_block_table must be [batch, cols] matching schedule.")
        if cmp_block_table.shape[1] < 1:
            raise ValueError("cmp_block_table must have at least one column.")
    if (cmp_sparse_indices is not None) != schedule.has_indices:
        raise ValueError("schedule sparse-index mode does not match inputs.")
    if cmp_sparse_indices is None:
        if schedule.topk != _compressed_extent(
            schedule.cmp_ratio, cmp_block_table, max_model_len
        ):
            raise ValueError(
                "Compressed capacity changed. Rebuild the decode schedule."
            )
        return None
    if cmp_sparse_indices.shape not in (
        (schedule.batch, schedule.topk),
        (schedule.batch, 1, schedule.topk),
    ):
        raise ValueError(
            "cmp_sparse_indices must have shape [batch, 1, topk] or [batch, topk] matching schedule."
        )
    return cmp_sparse_indices.view(schedule.batch, schedule.topk)


def plan(
    batch: int,
    seqused_kv: torch.Tensor,
    cmp_ratio: int,
    window: int,
    cmp_sparse_indices: Optional[torch.Tensor] = None,
    cmp_block_table: Optional[torch.Tensor] = None,
    max_model_len: Optional[int] = None,
) -> DecodeSchedule:
    """Build a schedule for one decode step. Keep seqused_kv unchanged across layers."""
    if batch <= 0 or seqused_kv.shape != (batch,) or not seqused_kv.is_contiguous():
        raise ValueError("seqused_kv must be a contiguous vector of batch lengths.")
    if seqused_kv.dtype != torch.int32:
        raise TypeError("seqused_kv must be int32.")
    if window != PAGE:
        raise ValueError(f"Packed FP8 decode requires a {PAGE}-token window.")
    selected = cmp_sparse_indices is not None
    topk = (
        int(cmp_sparse_indices.shape[-1])
        if selected
        else _compressed_extent(cmp_ratio, cmp_block_table, max_model_len)
    )
    max_tokens = window + (topk if cmp_ratio > 1 else 0)
    if cmp_ratio <= 1:
        tile_n = BLOCK_N
    elif max_tokens <= WIDE_BLOCK_N:
        # Short compressed prefixes fit in one 256-token tile: zero Split-K/merge.
        tile_n = WIDE_BLOCK_N
    elif (
        batch <= SPLIT_K_MAX_BATCH
        and batch * -(-max_tokens // BLOCK_N) > PROGRAM_LIMIT
        and batch * -(-max_tokens // WIDE_BLOCK_N) <= PROGRAM_LIMIT
    ):
        # Single-wave split-K at 256 tokens eliminates a second AIC wave and cuts
        # partition count and merge traffic by ~40%.
        tile_n = WIDE_BLOCK_N
    else:
        tile_n = BLOCK_N
    schedule = DecodeSchedule(
        batch,
        seqused_kv,
        cmp_ratio,
        window,
        topk,
        selected,
        max_tokens,
        tile_n=tile_n,
    )
    tiles = max(1, -(-max_tokens // tile_n))
    if cmp_ratio <= 1 or max_tokens <= WIDE_BLOCK_N:
        _setup_window(schedule)
    elif batch <= SPLIT_K_MAX_BATCH and tiles <= SPLIT_K_MAX_TILES:
        _setup_partition(schedule)
    else:
        _setup_requests(schedule)
    return schedule


def _dispatch(
    q,
    ori_kv,
    ori_block_table,
    cmp_kv,
    cmp_block_table,
    indices,
    sinks,
    softmax_scale,
    schedule,
):
    win_i64 = ori_kv.view(torch.int64).reshape(-1)
    ori_cols = int(ori_block_table.shape[1])
    single_pool = schedule.cmp_ratio <= 1
    cmp_i64 = win_i64 if single_pool else cmp_kv.view(torch.int64).reshape(-1)
    cmp_tbl = ori_block_table if cmp_block_table is None else cmp_block_table
    cmp_cols = int(cmp_tbl.shape[1])
    cmp_idx = ori_block_table if indices is None else indices
    topk_val = schedule.topk if schedule.has_indices else 1
    tile_n = schedule.tile_n
    dequant_rows = WINDOW_DEQUANT_ROWS

    if schedule.pipeline == "window":
        out = torch.empty_like(q)
        const_steps = (
            schedule.batch // schedule.programs
            if schedule.batch % schedule.programs == 0
            else 0
        )
        _sharedkv_fp8_window_kernel[(schedule.programs,)](
            q,
            win_i64,
            cmp_i64,
            ori_block_table,
            cmp_tbl,
            cmp_idx,
            schedule.win_start,
            schedule.count,
            schedule.win_count,
            schedule.max_cmp,
            sinks,
            schedule.tile,
            schedule.scores,
            schedule.weights,
            out,
            softmax_scale,
            schedule.batch,
            schedule.programs,
            ori_cols,
            cmp_cols,
            topk_val,
            TILE_N=tile_n,
            CONST_STEPS=const_steps,
            DEQUANT_ROWS=dequant_rows,
            SCRATCH_COLS=DEQUANT_SCRATCH_COLS,
            HAS_INDICES=schedule.has_indices,
            SINGLE_POOL=single_pool,
            CFA192_OPT=True,
            **_SHAREDKV_LAUNCH_OPTIONS,
        )
        return out

    is_split = schedule.pipeline == "partition"
    single_task = is_split and schedule.task_stride == 1
    out_buf = schedule.partition_values if is_split else torch.empty_like(q)

    _sharedkv_fp8_requests_kernel[(schedule.programs,)](
        q,
        win_i64,
        cmp_i64,
        ori_block_table,
        cmp_tbl,
        cmp_idx,
        schedule.win_start,
        schedule.count,
        schedule.win_count,
        schedule.max_cmp,
        sinks,
        *schedule.tasks,
        schedule.task_partitions,
        schedule.task_counts,
        schedule.tile,
        schedule.scores,
        schedule.weights,
        schedule.partial,
        schedule.acc,
        out_buf,
        schedule.part_lse,
        softmax_scale,
        ori_cols,
        cmp_cols,
        topk_val,
        schedule.task_stride,
        schedule.programs,
        TILE_N=tile_n,
        DEQUANT_ROWS=dequant_rows,
        SCRATCH_COLS=DEQUANT_SCRATCH_COLS,
        HAS_INDICES=schedule.has_indices,
        IS_SPLIT=is_split,
        SINGLE_TASK=single_task,
        CFA192_OPT=True,
        **_SHAREDKV_LAUNCH_OPTIONS,
    )
    if not is_split:
        return out_buf

    merged = torch.empty_like(q)
    max_parts = max(2, triton.next_power_of_2(max(1, schedule.partition_stride)))
    merge_heads = 16 if schedule.batch <= 12 else 32
    merge_mb = merge_heads <= 16
    _sharedkv_fp8_merge_partitions_kernel[(schedule.batch, HEADS // merge_heads)](
        schedule.partition_values,
        schedule.part_lse,
        schedule.partition_offsets,
        schedule.partition_counts,
        sinks,
        merged,
        MAX_PARTS=max_parts,
        MERGE_HEADS=merge_heads,
        enable_auto_bind_sub_block=False,
        disable_auto_cv_work_space_manage=True,
        multibuffer=merge_mb,
    )
    return merged


# --- public entry & validation ---


def is_packed_fp8_cache(cache) -> bool:
    """True when `cache` has the packed FP8 KV cache shape and dtype."""
    return (
        isinstance(cache, torch.Tensor)
        and cache.dtype == torch.uint8
        and cache.dim() == 2
        and cache.shape[1] == PAGE_STRIDE
    )


def _check(q, caches, tensors, cmp_ratio, mask_modes, window, layouts, lse):
    if q.device.type != "npu":
        raise NotImplementedError(
            "SparseAttnSharedKV is implemented only for Ascend NPU."
        )
    if not has_sharedkv_fp8_ops():
        raise NotImplementedError(
            "Packed FP8 SparseAttnSharedKV requires FlagTree TLE support with "
            "dequant_e4m3_ue8m0_rows and native Cube custom ops."
        )
    if q.dtype != torch.bfloat16:
        raise TypeError("The FP8 path requires BF16 Q.")
    if q.dim() != 3 or tuple(q.shape[1:]) != (HEADS, HEAD_DIM):
        raise ValueError(f"Q must have shape [batch, {HEADS}, {HEAD_DIM}].")
    if lse:
        raise NotImplementedError("SparseAttnSharedKV does not return softmax LSE.")
    if layouts != ("TND", "PA_ND"):
        raise NotImplementedError("SparseAttnSharedKV requires TND Q and PA_ND KV.")
    if window != (PAGE - 1, 0):
        raise NotImplementedError(f"The FP8 path supports a {PAGE}-token window only.")
    if mask_modes[0] != 4 or (cmp_ratio > 1 and mask_modes[1] != 3):
        raise NotImplementedError(
            "The FP8 path supports ori_mask_mode 4 and cmp_mask_mode 3 only."
        )
    for name, value in tensors.items():
        if value is None:
            continue
        if name not in ("q", "sinks") and value.dtype != torch.int32:
            raise TypeError(f"{name} must be int32.")
        if value.device != q.device:
            raise ValueError(f"{name} must be on the same device as Q.")
        if not value.is_contiguous():
            raise NotImplementedError(
                f"{name} must be contiguous; no implicit copy is performed."
            )
    for name, cache in caches.items():
        if not is_packed_fp8_cache(cache):
            raise TypeError(f"{name} must be a uint8 [pages, {PAGE_STRIDE}] cache.")
        if cache.device != q.device:
            raise ValueError(f"{name} must be on the same device as Q.")
        if not cache.is_contiguous():
            raise NotImplementedError(
                f"{name} must be contiguous; no implicit copy is performed."
            )
    if cmp_ratio > 1 and ("cmp_kv" not in caches or tensors["cmp_block_table"] is None):
        raise ValueError("Compressed attention requires cmp_kv and cmp_block_table.")
    if cmp_ratio <= 1 and "cmp_kv" in caches:
        raise ValueError("cmp_kv needs a compress ratio above one.")
    if tensors["cmp_sparse_indices"] is not None:
        if cmp_ratio != 4:
            raise ValueError("A sparse index list requires cmp_ratio 4.")
    elif cmp_ratio > 1 and cmp_ratio != 128:
        raise ValueError("Without a sparse index list, cmp_ratio must be 128.")


def sparse_attn_sharedkv_fp8(
    q: torch.Tensor,
    *,
    ori_kv: torch.Tensor,
    ori_block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_kv: torch.Tensor,
    sinks: torch.Tensor,
    cmp_kv: Optional[torch.Tensor] = None,
    cmp_block_table: Optional[torch.Tensor] = None,
    cmp_sparse_indices: Optional[torch.Tensor] = None,
    softmax_scale: float = 0,
    cmp_ratio: int = 0,
    ori_mask_mode: int = 4,
    cmp_mask_mode: int = 3,
    ori_win_left: int = PAGE - 1,
    ori_win_right: int = 0,
    layout_q: str = "TND",
    layout_kv: str = "PA_ND",
    return_softmax_lse: bool = False,
    max_model_len: Optional[int] = None,
    schedule: Optional[DecodeSchedule] = None,
    **unused,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode over the packed FP8 KV cache; returns (attention, empty_lse)."""
    logger.debug("GEMS_ASCEND SPARSE_ATTN_SHAREDKV_FP8")
    for name in ("ori_sparse_indices", "host_q_lens", "host_kv_lens"):
        if unused.get(name) is not None:
            raise NotImplementedError(f"{name} is not supported by the FP8 path.")
    caches = {"ori_kv": ori_kv}
    if cmp_kv is not None:
        caches["cmp_kv"] = cmp_kv
    _check(
        q,
        caches,
        {
            "q": q,
            "ori_block_table": ori_block_table,
            "cmp_block_table": cmp_block_table,
            "cmp_sparse_indices": cmp_sparse_indices,
            "cu_seqlens_q": cu_seqlens_q,
            "seqused_kv": seqused_kv,
            "sinks": sinks,
        },
        cmp_ratio,
        (ori_mask_mode, cmp_mask_mode),
        (ori_win_left, ori_win_right),
        (layout_q, layout_kv),
        return_softmax_lse,
    )
    if cu_seqlens_q.ndim != 1:
        raise ValueError("cu_seqlens_q must be a vector of batch + 1 offsets.")
    batch = cu_seqlens_q.numel() - 1
    if seqused_kv.shape != (batch,):
        raise ValueError("seqused_kv must contain one length per request.")
    if q.shape[0] != batch:
        raise NotImplementedError(
            "The FP8 path serves decode only: one query token per request."
        )
    if sinks.dtype != torch.float32 or sinks.shape != (HEADS,):
        raise TypeError(f"sinks must be float32 [{HEADS}].")
    if batch == 0:
        return torch.empty_like(q), torch.empty(
            (0,), dtype=torch.float32, device=q.device
        )
    scale = (
        DEFAULT_SOFTMAX_SCALE if softmax_scale in (0, None) else float(softmax_scale)
    )
    if cmp_sparse_indices is not None and cmp_sparse_indices.ndim not in (2, 3):
        raise ValueError("cmp_sparse_indices must have rank 2 or 3.")
    if schedule is not None and (
        schedule.batch != batch
        or schedule.device != q.device
        or schedule.cmp_ratio != cmp_ratio
        or schedule.window != ori_win_left + 1
        or schedule.seqused is not seqused_kv
        or (
            schedule.length_version is not None
            and schedule.length_version != seqused_kv._version
        )
    ):
        raise ValueError(
            "Rebuild the decode schedule for the current lengths and mode."
        )
    with torch.npu.device(q.device.index):
        if schedule is None:
            schedule = plan(
                batch,
                seqused_kv,
                cmp_ratio,
                ori_win_left + 1,
                cmp_sparse_indices,
                cmp_block_table,
                max_model_len,
            )
        indices = _validate_live_inputs(
            schedule,
            ori_block_table,
            cmp_block_table,
            cmp_sparse_indices,
            max_model_len,
        )
        out = _dispatch(
            q,
            ori_kv,
            ori_block_table,
            cmp_kv,
            cmp_block_table,
            indices,
            sinks,
            scale,
            schedule,
        )
    return out, torch.empty((0,), dtype=torch.float32, device=q.device)


sparse_attn_sharedkv_fp8.plan = plan
sparse_attn_sharedkv_fp8.is_packed_fp8_cache = is_packed_fp8_cache
