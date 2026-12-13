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

"""MUSA SwiGLU MoE with plain output-major INT4 or E4M3FN weights.

The weight layout matches the generic operator, not Marlin's int32 repack.
INT4 packs consecutive reduction elements low nibble first with bias eight.
Contiguous group-aligned INT4 and E4M3FN weights use vectorized int32 loads,
single-launch CTA route alignment for small/medium batches, parallel-route
decode GEMV for sparse routing, and MTT-S5000 tuned grouped GEMM.
Weights and scales are read live on every call, including graph replay.
"""

from enum import Enum
from typing import Callable, NamedTuple, Optional, Union

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.fused_marlin_moe import (
    QUANT_TYPE_FP8_E4M3,
    QUANT_TYPE_UINT4B8,
    align_marlin_routes_atomic,
    align_marlin_routes_no_tle,
    decode_uint4b8_words,
    plan_marlin_token_batch,
    tensors_overlap,
    validate_plain_marlin_moe_inputs,
    validate_plain_marlin_moe_options,
)
from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size_singleton
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops.moe_sum import moe_sum as _moe_sum
from flaggems_vllm.utils import libentry, libtuner

_SUPPORTED_QUANT_TYPES = (QUANT_TYPE_UINT4B8, QUANT_TYPE_FP8_E4M3)
_ATOMIC_ALIGN_MAX_ROUTES = 4096
_ATOMIC_ALIGN_MAX_EXPERTS = 1024
_MAX_WORKSPACE_BYTES = 1 << 30


class _Int4Tile(NamedTuple):
    bn: int
    bk: int
    num_warps: int
    num_stages: int
    swap_ab: bool
    n_tiles: int = 1


class _Fp8Tile(NamedTuple):
    bn: int
    bk: int
    num_warps: int
    use_i32: bool
    post_group: bool
    swap_ab: bool


def _align_routes(ids, bm, experts):
    """Align routed token indices into per-expert BM-padded blocks."""
    routes = ids.numel()
    # A single token's top-k experts are distinct, so singleton alignment wastes no grouping.
    if ids.shape[0] == 1 and routes <= 16:
        return moe_align_block_size_singleton(ids, bm)
    if routes <= _ATOMIC_ALIGN_MAX_ROUTES and experts <= _ATOMIC_ALIGN_MAX_EXPERTS:
        block_routes = triton.next_power_of_2(max(256, routes))
        return align_marlin_routes_atomic(
            ids,
            bm,
            experts,
            block_experts=max(16, triton.next_power_of_2(experts)),
            block_routes=block_routes,
            num_warps=16 if block_routes >= 1024 else 4,
        )
    alignment, _ = align_marlin_routes_no_tle(
        ids,
        bm,
        experts,
        zero_block=256,
    )
    return alignment


@triton.jit
def _int4_gemm(
    A,
    W,
    S,
    Weights,
    Routes,
    Experts,
    Padded,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    R,
    TOPK: tl.constexpr,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    GROUP: tl.constexpr,
    FIRST: tl.constexpr,
    ROUTER_INPUT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SWAP_AB: tl.constexpr,
    N_TILES: tl.constexpr,
    N_INNER: tl.constexpr,
):
    """Vectorized int32-word INT4 grouped GEMM with fused gate/up+SiLU on Stage 1."""
    if N_INNER:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    if pid_m * BM >= tl.load(Padded):
        return
    route = tl.load(Routes + pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    rmask = route < R
    expert = tl.load(Experts + pid_m).to(tl.int64)
    dtype: tl.constexpr = A.dtype.element_ty
    bias = tl.full((), 136.0 if dtype == tl.bfloat16 else 1032.0, dtype)
    words_k: tl.constexpr = BK // 8
    rk = tl.arange(0, BK)
    rw_k = tl.arange(0, words_k)
    row = route // TOPK if FIRST else route
    a_base = A + row[:, None] * K + rk[None, :]
    w_base = W + expert * stride_we + rw_k[None, :]
    s_base = S + expert * stride_se
    mul_rw: tl.constexpr = (FIRST and ROUTER_INPUT) or (not FIRST and not ROUTER_INPUT)
    if mul_rw:
        rw = tl.load(Weights + route, mask=rmask, other=0.0).to(tl.float32)

    num_k: tl.constexpr = K // BK
    if N_TILES > 1 and num_k == 2 and not FIRST:
        # Short-K down projection: keep both activation tiles in registers across N_TILES.
        a0 = tl.load(a_base, mask=rmask[:, None], other=0.0)
        a1 = tl.load(a_base + BK, mask=rmask[:, None], other=0.0)
        grp1: tl.constexpr = BK // GROUP
        for nt in tl.static_range(N_TILES):
            n = ((pid_n * N_TILES + nt) * BN + tl.arange(0, BN)).to(tl.int64)
            w0 = tl.load(w_base + n[:, None] * stride_wn)
            sc0 = tl.load(s_base + n * stride_sn)
            q0 = (decode_uint4b8_words(w0, BN, BK, dtype) - bias) * sc0[:, None]
            acc = tl.dot(q0, tl.trans(a0)) if SWAP_AB else tl.dot(a0, tl.trans(q0))
            w1 = tl.load(w_base + n[:, None] * stride_wn + words_k)
            sc1 = tl.load(s_base + n * stride_sn + grp1)
            q1 = (decode_uint4b8_words(w1, BN, BK, dtype) - bias) * sc1[:, None]
            acc = (
                tl.dot(q1, tl.trans(a1), acc)
                if SWAP_AB
                else tl.dot(a1, tl.trans(q1), acc)
            )
            if SWAP_AB:
                acc = tl.trans(acc)
            if mul_rw:
                acc *= rw[:, None]
            tl.store(
                C + route[:, None] * N + n[None, :], acc.to(dtype), mask=rmask[:, None]
            )
        return

    n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    w_ptrs = w_base + n[:, None] * stride_wn
    s_ptrs = s_base + n * stride_sn
    a_ptrs = a_base
    if FIRST:
        wu_ptrs = w_ptrs + N * stride_wn
        su_ptrs = s_ptrs + N * stride_sn
        up = tl.zeros((BN, BM) if SWAP_AB else (BM, BN), dtype=tl.float32)
    acc = tl.zeros((BN, BM) if SWAP_AB else (BM, BN), dtype=tl.float32)
    for tile in tl.range(num_k):
        a = tl.load(a_ptrs, mask=rmask[:, None], other=0.0)
        word = tl.load(w_ptrs)
        grp = tile * BK // GROUP
        sc = tl.load(s_ptrs + grp)
        q = (decode_uint4b8_words(word, BN, BK, dtype) - bias) * sc[:, None]
        acc = tl.dot(q, tl.trans(a), acc) if SWAP_AB else tl.dot(a, tl.trans(q), acc)
        if FIRST:
            word_u = tl.load(wu_ptrs)
            sc_u = tl.load(su_ptrs + grp)
            qu = (decode_uint4b8_words(word_u, BN, BK, dtype) - bias) * sc_u[:, None]
            up = tl.dot(qu, tl.trans(a), up) if SWAP_AB else tl.dot(a, tl.trans(qu), up)
            wu_ptrs += words_k
        a_ptrs += BK
        w_ptrs += words_k
    if SWAP_AB:
        acc = tl.trans(acc)
        if FIRST:
            up = tl.trans(up)
    if mul_rw:
        acc *= rw[:, None]
        if FIRST:
            up *= rw[:, None]
    if FIRST:
        gate = acc.to(dtype).to(tl.float32)
        up_v = up.to(dtype).to(tl.float32)
        acc = gate * tl.sigmoid(gate) * up_v
    tl.store(C + route[:, None] * N + n[None, :], acc.to(dtype), mask=rmask[:, None])


@triton.jit
def _int4_gemv(
    A,
    W,
    S,
    Weights,
    Ids,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    GROUP: tl.constexpr,
    FIRST: tl.constexpr,
    ROUTER_INPUT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FUSE_TOPK: tl.constexpr = False,
):
    """Vectorized int32-word INT4 GEMV for sparse decode batches."""
    row = tl.program_id(0).to(tl.int64)
    offs_n = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    offs_k = tl.arange(0, BK)
    words_k: tl.constexpr = BK // 8
    rw_k = tl.arange(0, words_k)
    dtype: tl.constexpr = A.dtype.element_ty
    bias = tl.full((), 136.0 if dtype == tl.bfloat16 else 1032.0, dtype)
    total = tl.zeros((BN,), dtype=tl.float32)
    n_slots: tl.constexpr = TOPK if (FUSE_TOPK and not FIRST) else 1
    for slot in tl.static_range(n_slots):
        route = row * TOPK + slot if (FUSE_TOPK and not FIRST) else row
        expert = tl.load(Ids + route).to(tl.int64)
        src_row = route // TOPK if FIRST else route
        a_ptrs = A + src_row * K + offs_k
        w_ptrs = W + expert * stride_we + offs_n[:, None] * stride_wn + rw_k[None, :]
        s_ptrs = S + expert * stride_se + offs_n * stride_sn
        acc = tl.zeros((BN,), dtype=tl.float32)
        if FIRST:
            up = tl.zeros((BN,), dtype=tl.float32)
            wu_ptrs = w_ptrs + N * stride_wn
            su_ptrs = s_ptrs + N * stride_sn
        for tile in tl.range(K // BK):
            a = tl.load(a_ptrs).to(tl.float32)
            grp = tile * BK // GROUP
            sc = tl.load(s_ptrs + grp)
            word = tl.load(w_ptrs)
            q = (decode_uint4b8_words(word, BN, BK, dtype) - bias) * sc[:, None]
            acc += tl.sum(q.to(tl.float32) * a[None, :], axis=1)
            if FIRST:
                sc_u = tl.load(su_ptrs + grp)
                word_u = tl.load(wu_ptrs)
                qu = (decode_uint4b8_words(word_u, BN, BK, dtype) - bias) * sc_u[
                    :, None
                ]
                up += tl.sum(qu.to(tl.float32) * a[None, :], axis=1)
                wu_ptrs += words_k
            a_ptrs += BK
            w_ptrs += words_k
        if (FIRST and ROUTER_INPUT) or (not FIRST and not ROUTER_INPUT):
            rw = tl.load(Weights + route).to(tl.float32)
            acc *= rw
            if FIRST:
                up *= rw
        if FIRST:
            gate = acc.to(dtype).to(tl.float32)
            up_v = up.to(dtype).to(tl.float32)
            total = gate * tl.sigmoid(gate) * up_v
        else:
            total += acc.to(dtype).to(tl.float32)
    tl.store(C + row * N + offs_n, total.to(dtype))


def _can_use_int4_word_path(w1, w2, s1, s2, k, n, group, quant):
    return (
        quant == QUANT_TYPE_UINT4B8
        and group >= 64
        and group % 64 == 0
        and k % 64 == 0
        and n % 64 == 0
        and w1.is_contiguous()
        and w2.is_contiguous()
        and s1.is_contiguous()
        and s2.is_contiguous()
        and w1.data_ptr() % 4 == 0
        and w2.data_ptr() % 4 == 0
    )


def _select_int4_plan(r, e, k, n, group):
    """Select BM and Stage-1/Stage-2 tile parameters tuned on MTT-S5000."""
    rpe = r / e
    bk128_ok = k % 128 == 0 and group % 128 == 0
    if rpe < 12.0:
        bm = 16
        s1_bn = 64
        s1_bk = 128 if bk128_ok else 64
        s1 = _Int4Tile(s1_bn, s1_bk, 4, 2, swap_ab=True)
    elif rpe < 48.0:
        bm = 32
        s1_bn = 64
        s1_bk = 128 if bk128_ok else 64
        s1 = _Int4Tile(s1_bn, s1_bk, 8, 2, swap_ab=False)
    else:
        bm = 64
        s1_bn = 64
        s1_bk = 128 if bk128_ok else 64
        s1 = _Int4Tile(s1_bn, s1_bk, 8, 2, swap_ab=False)

    s2_bn = 128 if k % 128 == 0 else 64
    if n == 256 and group % 128 == 0 and k % (s2_bn * 2) == 0:
        s2 = _Int4Tile(s2_bn, 128, 8, 2, swap_ab=True, n_tiles=2)
    else:
        s2_stages = 3 if bm >= 32 else 2
        s2 = _Int4Tile(s2_bn, 64, 8, s2_stages, swap_ab=False, n_tiles=1)
    return bm, s1, s2


@triton.jit
def _decode_fp8_words(w32, ROWS: tl.constexpr, COLS: tl.constexpr, DTYPE: tl.constexpr):
    """Unpack 4x E4M3FN bytes per int32 word via hardware float8e4nv conversion."""
    b0 = (w32 & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(DTYPE)
    b1 = ((w32 >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(DTYPE)
    b2 = ((w32 >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(DTYPE)
    b3 = ((w32 >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(DTYPE)
    return tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), (ROWS, COLS))


@triton.jit
def _silu_mul_kernel(X, Y, N: tl.constexpr, BS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BS + tl.arange(0, BS)
    dtype: tl.constexpr = X.dtype.element_ty
    g = tl.load(X + row * (2 * N) + offs).to(tl.float32)
    u = tl.load(X + row * (2 * N) + N + offs).to(tl.float32)
    tl.store(Y + row * N + offs, (g * tl.sigmoid(g) * u).to(dtype))


@triton.jit
def _fp8_word_dot(w32, a0, a1, a2, a3):
    """Accumulate four packed E4M3FN bytes in w32 against four FP32 activation lanes."""
    return (
        (w32 & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        * a0[None, :]
        + ((w32 >> 8) & 0xFF)
        .to(tl.uint8)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * a1[None, :]
        + ((w32 >> 16) & 0xFF)
        .to(tl.uint8)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * a2[None, :]
        + ((w32 >> 24) & 0xFF)
        .to(tl.uint8)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * a3[None, :]
    )


@triton.jit
def _fp8_gemv(
    A64,
    W32,
    S,
    Weights,
    Ids,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    GROUP: tl.constexpr,
    FIRST: tl.constexpr,
    ROUTER_INPUT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FUSE_TOPK: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """Vectorized int32-word E4M3FN GEMV using 4-lane int64 activation loads."""
    row = tl.program_id(0).to(tl.int64)
    offs_n = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    wk: tl.constexpr = BK // 4
    k4: tl.constexpr = K // 4
    rw_k = tl.arange(0, wk)
    total = tl.zeros((BN,), dtype=tl.float32)
    n_slots: tl.constexpr = TOPK if (FUSE_TOPK and not FIRST) else 1
    mul_rw: tl.constexpr = (FIRST and ROUTER_INPUT) or (not FIRST and not ROUTER_INPUT)
    for slot in tl.static_range(n_slots):
        route = row * TOPK + slot if (FUSE_TOPK and not FIRST) else row
        expert = tl.load(Ids + route).to(tl.int64)
        src_row = route // TOPK if FIRST else route
        a_ptrs = A64 + src_row * k4 + rw_k
        w_ptrs = W32 + expert * stride_we + offs_n[:, None] * stride_wn + rw_k[None, :]
        s_ptrs = S + expert * stride_se + offs_n * stride_sn
        acc = tl.zeros((BN,), dtype=tl.float32)
        if FIRST:
            up = tl.zeros((BN,), dtype=tl.float32)
            wu_ptrs = w_ptrs + N * stride_wn
            su_ptrs = s_ptrs + N * stride_sn
        for tile in tl.range(K // BK):
            a64 = tl.load(a_ptrs)
            a0 = (a64 & 0xFFFF).to(tl.int16).to(DTYPE, bitcast=True).to(tl.float32)
            a1 = (
                ((a64 >> 16) & 0xFFFF)
                .to(tl.int16)
                .to(DTYPE, bitcast=True)
                .to(tl.float32)
            )
            a2 = (
                ((a64 >> 32) & 0xFFFF)
                .to(tl.int16)
                .to(DTYPE, bitcast=True)
                .to(tl.float32)
            )
            a3 = (
                ((a64 >> 48) & 0xFFFF)
                .to(tl.int16)
                .to(DTYPE, bitcast=True)
                .to(tl.float32)
            )
            grp = 0 if GROUP == -1 else (tile * BK // GROUP)
            p = _fp8_word_dot(tl.load(w_ptrs), a0, a1, a2, a3)
            if GROUP == -1:
                acc += tl.sum(p, axis=1)
            else:
                acc += tl.sum(p, axis=1) * tl.load(s_ptrs + grp).to(tl.float32)
            if FIRST:
                pu = _fp8_word_dot(tl.load(wu_ptrs), a0, a1, a2, a3)
                if GROUP == -1:
                    up += tl.sum(pu, axis=1)
                else:
                    up += tl.sum(pu, axis=1) * tl.load(su_ptrs + grp).to(tl.float32)
                wu_ptrs += wk
            a_ptrs += wk
            w_ptrs += wk
        if GROUP == -1:
            acc *= tl.load(s_ptrs).to(tl.float32)
            if FIRST:
                up *= tl.load(su_ptrs).to(tl.float32)
        if mul_rw:
            rw = tl.load(Weights + route).to(tl.float32)
            acc *= rw
            if FIRST:
                up *= rw
        if FIRST:
            gate = acc.to(DTYPE).to(tl.float32)
            up_v = up.to(DTYPE).to(tl.float32)
            total = gate * tl.sigmoid(gate) * up_v
        else:
            total += acc.to(DTYPE).to(tl.float32)
    tl.store(C + row * N + offs_n, total.to(DTYPE))


@triton.jit
def _fp8_gemm(
    A,
    W,
    S,
    Weights,
    Routes,
    Experts,
    Padded,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    R,
    TOPK: tl.constexpr,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    GROUP: tl.constexpr,
    FIRST: tl.constexpr,
    ROUTER_INPUT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SWAP_AB: tl.constexpr,
    USE_I32: tl.constexpr,
    POST_GROUP: tl.constexpr,
):
    """Unfused E4M3FN grouped GEMM tuned for MTT-S5000 memory and MMA regimes."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_m * BM >= tl.load(Padded):
        return
    route = tl.load(Routes + pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    rmask = route < R
    expert = tl.load(Experts + pid_m).to(tl.int64)
    dtype: tl.constexpr = A.dtype.element_ty
    n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    rk = tl.arange(0, BK)
    row = route // TOPK if FIRST else route
    a_ptrs = A + row[:, None] * K + rk[None, :]
    wk: tl.constexpr = BK // 4
    w_ptrs = (
        W
        + expert * stride_we
        + n[:, None] * stride_wn
        + (tl.arange(0, wk)[None, :] if USE_I32 else rk[None, :])
    )
    w_step: tl.constexpr = wk if USE_I32 else BK
    s_ptrs = S + expert * stride_se + n * stride_sn
    acc = tl.zeros((BN, BM) if SWAP_AB else (BM, BN), dtype=tl.float32)

    if POST_GROUP and GROUP == 128 and BK == 64:
        # Accumulate two BK=64 sub-tiles before applying the per-128 scale once in FP32.
        for g in tl.range(K // 128):
            a0 = tl.load(a_ptrs, mask=rmask[:, None], other=0.0)
            w0 = (
                _decode_fp8_words(tl.load(w_ptrs), BN, BK, dtype)
                if USE_I32
                else tl.load(w_ptrs).to(dtype)
            )
            p = tl.dot(w0, tl.trans(a0)) if SWAP_AB else tl.dot(a0, tl.trans(w0))
            a1 = tl.load(a_ptrs + BK, mask=rmask[:, None], other=0.0)
            w1 = (
                _decode_fp8_words(tl.load(w_ptrs + w_step), BN, BK, dtype)
                if USE_I32
                else tl.load(w_ptrs + w_step).to(dtype)
            )
            p = tl.dot(w1, tl.trans(a1), p) if SWAP_AB else tl.dot(a1, tl.trans(w1), p)
            sc = tl.load(s_ptrs + g).to(tl.float32)
            acc += p * (sc[:, None] if SWAP_AB else sc[None, :])
            a_ptrs += 128
            w_ptrs += 2 * w_step
    else:
        for tile in tl.range(K // BK):
            a = tl.load(a_ptrs, mask=rmask[:, None], other=0.0)
            w = (
                _decode_fp8_words(tl.load(w_ptrs), BN, BK, dtype)
                if USE_I32
                else tl.load(w_ptrs).to(dtype)
            )
            if GROUP == -1:
                q = w
            else:
                grp = tile * BK // GROUP
                if S.dtype.element_ty == tl.float32 and dtype == tl.float16:
                    q = (w.to(tl.float32) * tl.load(s_ptrs + grp)[:, None]).to(dtype)
                else:
                    q = w * tl.load(s_ptrs + grp).to(dtype)[:, None]
            acc = (
                tl.dot(q, tl.trans(a), acc) if SWAP_AB else tl.dot(a, tl.trans(q), acc)
            )
            a_ptrs += BK
            w_ptrs += w_step
        if GROUP == -1:
            sc = tl.load(s_ptrs).to(tl.float32)
            acc *= sc[:, None] if SWAP_AB else sc[None, :]

    if SWAP_AB:
        acc = tl.trans(acc)
    if (FIRST and ROUTER_INPUT) or (not FIRST and not ROUTER_INPUT):
        rw = tl.load(Weights + route, mask=rmask, other=0.0).to(tl.float32)
        acc *= rw[:, None]
    tl.store(C + route[:, None] * N + n[None, :], acc.to(dtype), mask=rmask[:, None])


def _can_use_fp8_fast_path(w1, w2, s1, s2, k, n, group, quant):
    return (
        quant == QUANT_TYPE_FP8_E4M3
        and (group == -1 or (group >= 64 and group % 64 == 0))
        and k % 64 == 0
        and n % 64 == 0
        and w1.is_contiguous()
        and w2.is_contiguous()
        and s1.is_contiguous()
        and s2.is_contiguous()
        and w1.data_ptr() % 4 == 0
        and w2.data_ptr() % 4 == 0
    )


def _select_fp8_plan(r, e, k, n, group):
    """Select BM and Stage-1/Stage-2 E4M3FN tile parameters tuned on MTT-S5000."""
    rpe = r / e
    if rpe < 16.0:
        bm = 16
        s1 = _Fp8Tile(
            64,
            64,
            4,
            use_i32=True,
            post_group=(group == 128 and k % 128 == 0),
            swap_ab=True,
        )
        s2 = _Fp8Tile(64, 64, 4, use_i32=True, post_group=False, swap_ab=False)
    elif rpe < 36.0:
        bm = 32
        s1_bk = 128 if (k % 128 == 0 and (group == -1 or group % 128 == 0)) else 64
        s1 = _Fp8Tile(64, s1_bk, 8, use_i32=True, post_group=False, swap_ab=False)
        s2 = _Fp8Tile(64, 64, 4, use_i32=True, post_group=False, swap_ab=False)
    elif rpe < 72.0:
        bm = 64
        s1 = _Fp8Tile(64, 64, 4, use_i32=True, post_group=False, swap_ab=True)
        s2 = _Fp8Tile(64, 64, 4, use_i32=True, post_group=False, swap_ab=False)
    else:
        bm = 128
        s2_bn = 128 if k % 128 == 0 else 64
        s2_bk = 32 if (rpe >= 128.0 and (group == -1 or group % 32 == 0)) else 64
        s1 = _Fp8Tile(128, 64, 16, use_i32=False, post_group=False, swap_ab=False)
        s2 = _Fp8Tile(s2_bn, s2_bk, 16, use_i32=False, post_group=False, swap_ab=False)
    return bm, s1, s2


@triton.jit
def _decode_weight(
    W,
    S,
    expert,
    n,
    k,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDES: tl.constexpr,
    Q: tl.constexpr,
    GROUP: tl.constexpr,
    DTYPE: tl.constexpr,
):
    WE: tl.constexpr = STRIDES[0]
    WN: tl.constexpr = STRIDES[1]
    WK: tl.constexpr = STRIDES[2]
    SE: tl.constexpr = STRIDES[3]
    SN: tl.constexpr = STRIDES[4]
    SG: tl.constexpr = STRIDES[5]
    expert = expert.to(tl.int64)
    n = n.to(tl.int64)
    k = k.to(tl.int64)
    packed_k = k // 2 if Q == 0 else k
    code = tl.load(W + expert * WE + n * WN + packed_k * WK, (n < N) & (k < K), other=0)
    if Q == 0:
        value = (((code.to(tl.int32) >> (4 * (k.to(tl.int32) % 2))) & 15) - 8).to(
            tl.float32
        )
    else:
        value = code.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    group = tl.full(k.shape, 0, tl.int64) if GROUP == -1 else k // GROUP
    scale = tl.load(
        S + expert * SE + n * SN + group * SG, (n < N) & (k < K), other=0
    ).to(tl.float32)
    return (value * scale).to(DTYPE)


def _prune_gemm_configs(configs, named_args, **kwargs):
    bm = {**named_args, **kwargs}["BM"]
    bn = 32 if bm == 64 else 64
    return [config for config in configs if config.kwargs["BN"] == bn]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mthreads_marlin_moe_gemm"),
    key=["N", "K", "R", "Q", "FIRST", "BM", "GROUP"],
    prune_configs_by={"early_config_prune": _prune_gemm_configs},
)
@triton.jit
def _gemm(
    A,
    W,
    S,
    Weights,
    Routes,
    Experts,
    Padded,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDES: tl.constexpr,
    Q: tl.constexpr,
    GROUP: tl.constexpr,
    FIRST: tl.constexpr,
    ROUTER_INPUT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    block = tl.program_id(0)
    if block * BM >= tl.load(Padded):
        return
    route = tl.load(Routes + block * BM + tl.arange(0, BM)).to(tl.int64)
    expert = tl.load(Experts + block).to(tl.int64)
    n = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    rk = tl.arange(0, BK)
    dtype: tl.constexpr = A.dtype.element_ty
    acc = tl.zeros((BM, BN), tl.float32)
    if FIRST:
        up = tl.zeros((BM, BN), tl.float32)
    for base in range(tl.cdiv(K, BK)):
        k = base * BK + rk
        row = route // TOPK if FIRST else route
        a = tl.load(
            A + row[:, None] * K + k[None, :],
            (route[:, None] < R) & (k[None, :] < K),
            other=0,
        )
        w = _decode_weight(
            W,
            S,
            expert,
            n[:, None],
            k[None, :],
            2 * N if FIRST else N,
            K,
            STRIDES,
            Q,
            GROUP,
            dtype,
        )
        w = tl.where(n[:, None] < N, w, 0)
        acc = tl.dot(a, tl.trans(w), acc)
        if FIRST:
            wu = _decode_weight(
                W,
                S,
                expert,
                n[:, None] + N,
                k[None, :],
                2 * N,
                K,
                STRIDES,
                Q,
                GROUP,
                dtype,
            )
            wu = tl.where(n[:, None] < N, wu, 0)
            up = tl.dot(a, tl.trans(wu), up)
    if (FIRST and ROUTER_INPUT) or (not FIRST and not ROUTER_INPUT):
        rw = tl.load(Weights + route, route < R, other=0).to(tl.float32)
        acc *= rw[:, None]
        if FIRST:
            up *= rw[:, None]
    if FIRST:
        gate = acc.to(dtype).to(tl.float32)
        up = up.to(dtype).to(tl.float32)
        acc = gate * tl.sigmoid(gate) * up
    tl.store(
        C + route[:, None] * N + n[None, :],
        acc,
        (route[:, None] < R) & (n[None, :] < N),
    )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mthreads_marlin_moe_gemv"),
    key=["N", "K", "R", "Q", "FIRST", "GROUP"],
)
@triton.jit
def _gemv(
    A,
    W,
    S,
    Weights,
    Ids,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDES: tl.constexpr,
    Q: tl.constexpr,
    GROUP: tl.constexpr,
    FIRST: tl.constexpr,
    ROUTER_INPUT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    route = tl.program_id(0).to(tl.int64)
    expert = tl.load(Ids + route).to(tl.int64)
    n = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    rk = tl.arange(0, BK)
    dtype: tl.constexpr = A.dtype.element_ty
    accum = tl.zeros((BN, BK), tl.float32)
    if FIRST:
        up_accum = tl.zeros((BN, BK), tl.float32)
    row = route // TOPK if FIRST else route
    for base in range(tl.cdiv(K, BK)):
        k = base * BK + rk
        a = tl.load(A + row * K + k, k < K, other=0).to(tl.float32)
        w = _decode_weight(
            W,
            S,
            expert,
            n[:, None],
            k[None, :],
            2 * N if FIRST else N,
            K,
            STRIDES,
            Q,
            GROUP,
            dtype,
        ).to(tl.float32)
        accum += w * a[None, :]
        if FIRST:
            wu = _decode_weight(
                W,
                S,
                expert,
                n[:, None] + N,
                k[None, :],
                2 * N,
                K,
                STRIDES,
                Q,
                GROUP,
                dtype,
            ).to(tl.float32)
            up_accum += wu * a[None, :]
    acc = tl.sum(accum, 1)
    if FIRST:
        up = tl.sum(up_accum, 1)
    if (FIRST and ROUTER_INPUT) or (not FIRST and not ROUTER_INPUT):
        weight = tl.load(Weights + route).to(tl.float32)
        acc *= weight
        if FIRST:
            up *= weight
    if FIRST:
        gate = acc.to(dtype).to(tl.float32)
        up = up.to(dtype).to(tl.float32)
        acc = gate * tl.sigmoid(gate) * up
    tl.store(C + route * N + n, acc, n < N)


def _run_sparse_gemv(
    kernel,
    a1,
    w1_i32,
    w2_i32,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    out,
    k,
    n,
    topk,
    group_size,
    apply_router_weight_on_input,
    *,
    view_a2_i64: bool = False,
    extra_args: tuple = (),
):
    m = topk_ids.shape[0]
    r = m * topk
    bn = 16
    group_128 = group_size == -1 or group_size % 128 == 0
    bk1 = 128 if (k % 128 == 0 and group_128) else 64
    bk2 = 128 if (n % 128 == 0 and group_128) else 64
    intermediate = torch.empty((r, n), device=out.device, dtype=out.dtype)
    # Fuse top-k reduction into Stage 2 for narrow tiny-M decode to avoid
    # launching a separate moe_sum kernel over a short reduction dimension.
    fuse_topk = m <= 4 and n <= 512 and topk <= 8
    kernel[(r, n // bn)](
        a1,
        w1_i32,
        w1_scale,
        topk_weights,
        topk_ids,
        intermediate,
        n,
        k,
        topk,
        w1_i32.stride(0),
        w1_i32.stride(1),
        w1_scale.stride(0),
        w1_scale.stride(1),
        group_size,
        True,
        apply_router_weight_on_input,
        bn,
        bk1,
        False,
        *extra_args,
        num_warps=4,
    )
    a2 = intermediate.view(torch.int64) if view_a2_i64 else intermediate
    target = (
        out
        if fuse_topk
        else torch.empty((m, topk, k), device=out.device, dtype=out.dtype)
    )
    kernel[(m if fuse_topk else r, k // bn)](
        a2,
        w2_i32,
        w2_scale,
        topk_weights,
        topk_ids,
        target,
        k,
        n,
        topk,
        w2_i32.stride(0),
        w2_i32.stride(1),
        w2_scale.stride(0),
        w2_scale.stride(1),
        group_size,
        False,
        apply_router_weight_on_input,
        bn,
        bk2,
        fuse_topk,
        *extra_args,
        num_warps=8 if fuse_topk else 4,
    )
    if not fuse_topk:
        _moe_sum(target, out)


def _run_int4_chunk(
    hidden_states,
    w1_i32,
    w2_i32,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    out,
    k,
    n,
    e,
    topk,
    group_size,
    apply_router_weight_on_input,
):
    m = hidden_states.shape[0]
    r = m * topk
    if r <= e or m <= 4:
        _run_sparse_gemv(
            _int4_gemv,
            hidden_states,
            w1_i32,
            w2_i32,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            out,
            k,
            n,
            topk,
            group_size,
            apply_router_weight_on_input,
        )
        return

    intermediate = torch.empty((r, n), device=out.device, dtype=out.dtype)
    result = torch.empty((m, topk, k), device=out.device, dtype=out.dtype)

    bm, s1, s2 = _select_int4_plan(r, e, k, n, group_size)
    routes, experts, padded = _align_routes(topk_ids, bm, e)
    m_blocks = triton.cdiv(routes.numel(), bm)
    for a, w, s, c, first, nk, kk, tile in (
        (hidden_states, w1_i32, w1_scale, intermediate, True, n, k, s1),
        (intermediate, w2_i32, w2_scale, result, False, k, n, s2),
    ):
        n_blocks = nk // (tile.bn * tile.n_tiles)
        # Keep N inner when M-blocks dominate so adjacent SMs reuse A/W in L2.
        n_inner = m_blocks > n_blocks * 8
        grid = (n_blocks, m_blocks) if n_inner else (m_blocks, n_blocks)
        _int4_gemm[grid](
            a,
            w,
            s,
            topk_weights,
            routes,
            experts,
            padded,
            c,
            nk,
            kk,
            r,
            topk,
            w.stride(0),
            w.stride(1),
            s.stride(0),
            s.stride(1),
            group_size,
            first,
            apply_router_weight_on_input,
            bm,
            tile.bn,
            tile.bk,
            tile.swap_ab,
            tile.n_tiles,
            n_inner,
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
        )
    _moe_sum(result, out)


def _run_fp8_chunk(
    hidden_states,
    w1_fp8,
    w2_fp8,
    w1_i32,
    w2_i32,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    out,
    k,
    n,
    e,
    topk,
    group_size,
    apply_router_weight_on_input,
):
    m = hidden_states.shape[0]
    r = m * topk
    if hidden_states.data_ptr() % 8 == 0 and (
        m <= 4 or (r <= e and m <= 16 and n <= 512)
    ):
        tl_dtype = tl.bfloat16 if out.dtype == torch.bfloat16 else tl.float16
        _run_sparse_gemv(
            _fp8_gemv,
            hidden_states.view(torch.int64),
            w1_i32,
            w2_i32,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            out,
            k,
            n,
            topk,
            group_size,
            apply_router_weight_on_input,
            view_a2_i64=True,
            extra_args=(tl_dtype,),
        )
        return

    bm, s1, s2 = _select_fp8_plan(r, e, k, n, group_size)
    routes, experts, padded = _align_routes(topk_ids, bm, e)
    m_blocks = triton.cdiv(routes.numel(), bm)
    inter2 = torch.empty((r, 2 * n), device=out.device, dtype=out.dtype)
    intermediate = torch.empty((r, n), device=out.device, dtype=out.dtype)
    result = torch.empty((m, topk, k), device=out.device, dtype=out.dtype)

    w1_in = w1_i32 if s1.use_i32 else w1_fp8
    _fp8_gemm[(2 * n // s1.bn, m_blocks)](
        hidden_states,
        w1_in,
        w1_scale,
        topk_weights,
        routes,
        experts,
        padded,
        inter2,
        2 * n,
        k,
        r,
        topk,
        w1_in.stride(0),
        w1_in.stride(1),
        w1_scale.stride(0),
        w1_scale.stride(1),
        group_size,
        True,
        apply_router_weight_on_input,
        bm,
        s1.bn,
        s1.bk,
        s1.swap_ab,
        s1.use_i32,
        s1.post_group,
        num_warps=s1.num_warps,
        num_stages=1,
    )
    silu_bs = 256 if n % 256 == 0 else (128 if n % 128 == 0 else 64)
    _silu_mul_kernel[(r, n // silu_bs)](inter2, intermediate, n, silu_bs, num_warps=4)
    w2_in = w2_i32 if s2.use_i32 else w2_fp8
    _fp8_gemm[(k // s2.bn, m_blocks)](
        intermediate,
        w2_in,
        w2_scale,
        topk_weights,
        routes,
        experts,
        padded,
        result,
        k,
        n,
        r,
        topk,
        w2_in.stride(0),
        w2_in.stride(1),
        w2_scale.stride(0),
        w2_scale.stride(1),
        group_size,
        False,
        apply_router_weight_on_input,
        bm,
        s2.bn,
        s2.bk,
        s2.swap_ab,
        s2.use_i32,
        s2.post_group,
        num_warps=s2.num_warps,
        num_stages=1,
    )
    _moe_sum(result, out)


def _run_fallback_chunk(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    out,
    k,
    n,
    e,
    topk,
    group_size,
    quant_type_id,
    apply_router_weight_on_input,
):
    m = hidden_states.shape[0]
    r = m * topk
    # Reuse decoded weights across more rows when routing is dense.
    bm = 16 if r < e * 16 else 64
    # Direct vector reductions avoid padded matrix work for sparse routing.
    # FP16 INT4 vector conversion is not supported by this MUSA compiler.
    direct = hidden_states.dtype == torch.bfloat16 and (
        m <= 4 or (quant_type_id == QUANT_TYPE_FP8_E4M3 and r <= e)
    )
    if not direct:
        routes, experts, padded = _align_routes(topk_ids, bm, e)
    intermediate = torch.empty((r, n), device=out.device, dtype=out.dtype)
    result = torch.empty((m, topk, k), device=out.device, dtype=out.dtype)
    for a, w, s, c, first, nk, kk in (
        (hidden_states, w1, w1_scale, intermediate, True, n, k),
        (intermediate, w2, w2_scale, result, False, k, n),
    ):
        if quant_type_id == QUANT_TYPE_FP8_E4M3:
            w = w.view(torch.uint8)
        prefix = (a, w, s, topk_weights)
        suffix = (
            c,
            nk,
            kk,
            r,
            topk,
            (*w.stride(), *s.stride()),
            quant_type_id,
            group_size,
            first,
            apply_router_weight_on_input,
        )
        if direct:
            _gemv[lambda meta: (r, triton.cdiv(nk, meta["BN"]))](
                *prefix, topk_ids, *suffix
            )
        else:
            _gemm[
                lambda meta: (
                    triton.cdiv(routes.numel(), bm),
                    triton.cdiv(nk, meta["BN"]),
                )
            ](*prefix, routes, experts, padded, *suffix, bm)
    _moe_sum(result, out)


def _run_chunked(
    hidden_states,
    topk_weights,
    topk_ids,
    out,
    inplace,
    output,
    bytes_per_token,
    chunk_fn,
):
    m = hidden_states.shape[0]
    chunk_m = plan_marlin_token_batch(
        m,
        lambda tokens: tokens * bytes_per_token,
        _MAX_WORKSPACE_BYTES,
        backend_name="MUSA",
    )
    shifted_overlap = (
        not inplace
        and output is not None
        and output.data_ptr() != hidden_states.data_ptr()
        and tensors_overlap(output, hidden_states)
    )
    target = torch.empty_like(out) if (chunk_m < m and shifted_overlap) else out
    for start in range(0, m, chunk_m):
        end = min(start + chunk_m, m)
        chunk_fn(
            hidden_states[start:end],
            topk_weights[start:end],
            topk_ids[start:end],
            target[start:end],
        )
    if target is not out:
        out.copy_(target)
    return out


def _fused_marlin_moe_impl(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    *,
    apply_router_weight_on_input,
    inplace,
    output,
    group_size,
    quant_type_id,
):
    m, k, n, e, topk = _validate_inputs(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        output,
        inplace,
        group_size,
        quant_type_id,
    )
    out = hidden_states if inplace else output
    if out is None:
        out = torch.empty_like(hidden_states)
    if m == 0:
        return out

    with torch_device_fn.device(hidden_states.device):
        if _can_use_int4_word_path(
            w1, w2, w1_scale, w2_scale, k, n, group_size, quant_type_id
        ):
            w1_i32 = w1.view(torch.int32)
            w2_i32 = w2.view(torch.int32)
            return _run_chunked(
                hidden_states,
                topk_weights,
                topk_ids,
                out,
                inplace,
                output,
                topk * (n + k) * out.element_size(),
                lambda hs_c, tw_c, ids_c, out_c: _run_int4_chunk(
                    hs_c,
                    w1_i32,
                    w2_i32,
                    w1_scale,
                    w2_scale,
                    tw_c,
                    ids_c,
                    out_c,
                    k,
                    n,
                    e,
                    topk,
                    group_size,
                    apply_router_weight_on_input,
                ),
            )
        if _can_use_fp8_fast_path(
            w1, w2, w1_scale, w2_scale, k, n, group_size, quant_type_id
        ):
            w1_fp8 = w1.view(torch.float8_e4m3fn)
            w2_fp8 = w2.view(torch.float8_e4m3fn)
            w1_i32 = w1.view(torch.uint8).view(torch.int32)
            w2_i32 = w2.view(torch.uint8).view(torch.int32)
            return _run_chunked(
                hidden_states,
                topk_weights,
                topk_ids,
                out,
                inplace,
                output,
                topk * (3 * n + k) * out.element_size(),
                lambda hs_c, tw_c, ids_c, out_c: _run_fp8_chunk(
                    hs_c,
                    w1_fp8,
                    w2_fp8,
                    w1_i32,
                    w2_i32,
                    w1_scale,
                    w2_scale,
                    tw_c,
                    ids_c,
                    out_c,
                    k,
                    n,
                    e,
                    topk,
                    group_size,
                    apply_router_weight_on_input,
                ),
            )

        return _run_chunked(
            hidden_states,
            topk_weights,
            topk_ids,
            out,
            inplace,
            output,
            topk * (n + k) * out.element_size(),
            lambda hs_c, tw_c, ids_c, out_c: _run_fallback_chunk(
                hs_c,
                w1,
                w2,
                w1_scale,
                w2_scale,
                tw_c,
                ids_c,
                out_c,
                k,
                n,
                e,
                topk,
                group_size,
                quant_type_id,
                apply_router_weight_on_input,
            ),
        )


def _validate_inputs(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: Optional[torch.Tensor],
    inplace: bool,
    group_size: int,
    quant_type_id: int,
):
    is_int4 = quant_type_id == QUANT_TYPE_UINT4B8
    if hidden_states.device.type != "musa":
        raise ValueError("All tensors must reside on the same MUSA device")
    if (
        not isinstance(group_size, int)
        or isinstance(group_size, bool)
        or (
            group_size <= 0
            and not (quant_type_id == QUANT_TYPE_FP8_E4M3 and group_size == -1)
        )
    ):
        raise NotImplementedError("Unsupported quantization group size")
    shape = validate_plain_marlin_moe_inputs(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        output,
        inplace=inplace,
        group_size=group_size,
        packing=2 if is_int4 else 1,
        alignment=32,
        weight_dtypes=(
            (torch.uint8,) if is_int4 else (torch.uint8, torch.float8_e4m3fn)
        ),
        scale_dtypes=(
            (hidden_states.dtype,)
            if is_int4
            else (torch.float16, torch.bfloat16, torch.float32)
        ),
        backend_name="MUSA",
        allow_strided_scales=True,
        require_contiguous_weights=False,
        require_unit_group_stride=False,
        reject_requires_grad=True,
    )
    if group_size != -1 and (
        shape.hidden % group_size or shape.intermediate % group_size
    ):
        raise ValueError("Input dimensions must be divisible by group_size")
    return shape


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
    activation: Optional[Union[str, Enum]] = None,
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
    """Evaluate native INT4/FP8 SwiGLU MoE without quantizing activations."""
    if quant_type_id not in _SUPPORTED_QUANT_TYPES:
        raise NotImplementedError("Unsupported quant_type_id: MUSA supports INT4/FP8")
    validate_plain_marlin_moe_options(
        "MUSA",
        w1,
        global_num_experts=global_num_experts,
        activation=activation,
        input_dtype=input_dtype,
        is_k_full=is_k_full,
        inplace=inplace,
        output=output,
        act_order_tensors=(g_idx1, g_idx2, sort_indices1, sort_indices2),
        unsupported_options=(
            bias1,
            bias2,
            activation_func,
            moe_sum,
            expert_map,
            input_global_scale1,
            input_global_scale2,
            global_scale1,
            global_scale2,
            w1_zeros,
            w2_zeros,
            workspace,
            intermediate_cache13,
            intermediate_cache2,
            clamp_limit,
        ),
    )
    return _fused_marlin_moe_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        apply_router_weight_on_input=apply_router_weight_on_input,
        inplace=inplace,
        output=output,
        group_size=group_size,
        quant_type_id=quant_type_id,
    )


def fused_marlin_moe_w4a16_int4(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    *,
    activation="silu",
    group_size=128,
    apply_router_weight_on_input=False,
    inplace=False,
    swap_ab=True,
):
    """Evaluate W4A16 UINT4B8 SwiGLU MoE on MUSA.

    ``swap_ab`` is accepted for signature compatibility with other backends;
    MUSA selects per-stage tile orientation internally via ``_select_int4_plan``.
    """
    return fused_marlin_moe(
        hidden_states,
        w1,
        w2,
        None,
        None,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        QUANT_TYPE_UINT4B8,
        activation=activation,
        group_size=group_size,
        apply_router_weight_on_input=apply_router_weight_on_input,
        inplace=inplace,
    )


def fused_marlin_moe_w8a16_fp8(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    *,
    w1_scale,
    w2_scale,
    group_size=128,
    inplace=False,
    output=None,
):
    return fused_marlin_moe(
        hidden_states,
        w1,
        w2,
        None,
        None,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        QUANT_TYPE_FP8_E4M3,
        group_size=group_size,
        inplace=inplace,
        output=output,
    )


__all__ = [
    "fused_marlin_moe",
    "fused_marlin_moe_w4a16_int4",
    "fused_marlin_moe_w8a16_fp8",
]
