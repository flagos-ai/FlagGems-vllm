# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""PPU KDA projections implemented with Python dispatch and Triton kernels.

The aligned BF16 path fuses QKVG/F_A and rounds F_A before F_B. General
projections retain strided, complex, sparse and differentiable dispatch through
the shared Python wrappers. No native projection library or extension is used.
"""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from torch.autograd import forward_ad
from torch.sparse import SparseSemiStructuredTensor
from triton.language.extra import libdevice

from flaggems_vllm.utils import has_triton_tle_attrs, libentry

if has_triton_tle_attrs(("load",), 3, 6, 0):
    import triton.experimental.tle.language as tle
else:
    tle = None


@libentry()
@triton.jit
def _decode_input(
    X,
    W,
    Q,
    FA,
    M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FS: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    if M == 1:
        NQ: tl.constexpr = 6144 // 4
    else:
        NQ: tl.constexpr = tl.cdiv(M, BM) * (6144 // BN)
    if pid < NQ:
        if M == 1:
            cols = pid * 4 + tl.arange(0, 4)
            kk = tl.arange(0, 512)
            acc = tl.full((4, 512), 0, tl.float32)
            for base in range(14):
                k = base * 512 + kk
                a = tl.load(X + k).to(tl.float32)
                b = tl.load(W + cols[:, None] * 7168 + k[None, :]).to(tl.float32)
                acc = tl.fma(a[None, :], b, acc)
            tl.store(Q + cols, tl.sum(acc, 1))
        else:
            rows = (pid // (6144 // BN)) * BM + tl.arange(0, BM)
            cols = (pid % (6144 // BN)) * BN + tl.arange(0, BN)
            kk = tl.arange(0, BK)
            acc = tl.full((BM, BN), 0, tl.float32)
            for base in range(tl.cdiv(7168, BK)):
                k = base * BK + kk
                a = tl.load(X + rows[:, None] * 7168 + k[None, :], rows[:, None] < M, 0)
                b = tl.load(W + cols[None, :] * 7168 + k[:, None])
                acc = tl.dot(a, b, acc)
            tl.store(Q + rows[:, None] * 6144 + cols[None, :], acc, rows[:, None] < M)
    else:
        # Preserve a vector FP32 reduction for the narrow gate projection;
        # tensor MMA loses the small terms in the native cancellation cases.
        gate = pid - NQ
        NG: tl.constexpr = 35
        gate_rows = (gate // NG) * GM + tl.arange(0, GM)
        gate_cols = (gate % NG) * 4 + tl.arange(0, 4)
        GK: tl.constexpr = 512 if M == 1 else 256
        gate_kk = tl.arange(0, GK)
        gate_acc = tl.full((GM, 4, GK), 0, tl.float32)
        for gate_base in range(tl.cdiv(7168, GK)):
            gate_k = gate_base * GK + gate_kk
            gate_a = tl.load(
                X + gate_rows[:, None] * 7168 + gate_k[None, :],
                gate_rows[:, None] < M,
                0,
            ).to(tl.float32)
            gate_b = tl.load(
                W + (6144 + gate_cols[:, None]) * 7168 + gate_k[None, :]
            ).to(tl.float32)
            gate_acc = tl.fma(gate_a[:, None, :], gate_b[None, :, :], gate_acc)
        tl.store(
            FA + gate_rows[:, None] * FS + gate_cols[None, :],
            tl.sum(gate_acc, 2),
            gate_rows[:, None] < M,
        )


@libentry()
@triton.jit(do_not_specialize=["k_tiles"])
def _decode_input_large(
    X,
    W,
    Q,
    FA,
    k_tiles,
    M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GBM: tl.constexpr,
    GBN: tl.constexpr,
    LOAD_MODE: tl.constexpr,
    RUNTIME_LOOP: tl.constexpr,
):
    pid = tl.program_id(0)
    NQ: tl.constexpr = tl.cdiv(M, BM) * (6144 // BN)
    if pid < NQ:
        # Keep different row blocks adjacent to reuse the same weight tile.
        pm = pid % tl.cdiv(M, BM)
        pn = pid // tl.cdiv(M, BM)
        ap = tl.make_block_ptr(
            X,
            shape=(M, 7168),
            strides=(7168, 1),
            offsets=(pm * BM, 0),
            block_shape=(BM, BK),
            order=(1, 0),
        )
        bp = tl.make_block_ptr(
            W,
            shape=(7168, 6144),
            strides=(1, 7168),
            offsets=(0, pn * BN),
            block_shape=(BK, BN),
            order=(0, 1),
        )
        acc = tl.full((BM, BN), 0, tl.float32)
        tiles = k_tiles if RUNTIME_LOOP else 7168 // BK
        for _ in tl.range(tiles, loop_unroll_factor=1):
            if LOAD_MODE & 1:
                if M % BM == 0:
                    a = tle.load(ap, is_async=True)
                else:
                    a = tle.load(
                        ap, is_async=True, boundary_check=(0,), padding_option="zero"
                    )
            else:
                if M % BM == 0:
                    a = tl.load(ap)
                else:
                    a = tl.load(ap, boundary_check=(0,), padding_option="zero")
            if LOAD_MODE & 2:
                b = tle.load(bp, is_async=True)
            else:
                b = tl.load(bp)
            acc = tl.dot(a, b, acc)
            ap = tl.advance(ap, (0, BK))
            bp = tl.advance(bp, (BK, 0))
        rows = pm * BM + tl.arange(0, BM)
        cols = pn * BN + tl.arange(0, BN)
        tl.store(Q + rows[:, None] * 6144 + cols[None, :], acc, rows[:, None] < M)
    else:
        gate = pid - NQ
        part = gate % 56
        tile = gate // 56
        NG: tl.constexpr = (144 + GBN - 1) // GBN
        gr = (tile // NG) * GBM + tl.arange(0, GBM)
        gc = (tile % NG) * GBN + tl.arange(0, GBN)
        gk = part * 128 + tl.arange(0, 128)
        ga = tl.load(X + gr[:, None] * 7168 + gk[None, :], gr[:, None] < M, 0)
        gb = tl.load(
            W + (6144 + gc[None, :]) * 7168 + gk[:, None], gc[None, :] < 144, 0
        )
        gate_acc = tl.dot(ga, gb)
        tl.store(
            FA + (part * M + gr[:, None]) * 144 + gc[None, :],
            gate_acc,
            (gr[:, None] < M) & (gc[None, :] < 144),
        )


@libentry()
@triton.jit
def _decode_output(
    FA, FB, G, M: tl.constexpr, FS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, 128)
    a = tl.load(FA + rows[:, None] * FS + k[None, :], rows[:, None] < M, 0)
    b = tl.load(FB + cols[None, :] * 128 + k[:, None], cols[None, :] < 1536, 0)
    acc = tl.dot(a, b)
    tl.store(
        G + rows[:, None] * 1536 + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < 1536),
    )


_decode_launchers = {}


def _launch_decode(kernel, grid, tensors, *meta, num_stages=3):
    # Cache executable/launch metadata only. Every call supplies its own tensors
    # and obtains Triton's current stream; allocations and values are never kept.
    key = (kernel, tensors[0].device.index, grid, meta, num_stages)
    launcher = _decode_launchers.get(key)
    if launcher is None:
        compiled, _ = kernel[grid](*tensors, *meta, num_warps=4, num_stages=num_stages)
        if len(_decode_launchers) >= 256:
            _decode_launchers.pop(next(iter(_decode_launchers)))
        _decode_launchers[key] = compiled[grid]
    else:
        launcher(*tensors, *meta)


def _decode_small(x, weight, fb):
    # Fixed PPU-only schedules measured on all TP8 M=1..14 points. NVIDIA's
    # autotune configuration is unaffected. F_A keeps its vector FP32 order.
    m = x.size(0)
    fs = 140 if m == 1 else 144
    q = torch.empty((m, 6144), device=x.device, dtype=x.dtype)
    fa = torch.empty((m, fs), device=x.device, dtype=x.dtype)
    g = torch.empty((m, 1536), device=x.device, dtype=x.dtype)
    bm = 16
    gm = min(triton.next_power_of_2(m), 8) if m <= 8 else 4
    bk = 64 if m <= 8 else 128
    nq = 1536 if m == 1 else triton.cdiv(m, bm) * 96
    _launch_decode(
        _decode_input,
        (nq + triton.cdiv(m, gm) * 35, 1, 1),
        (x, weight, q, fa),
        m,
        bm,
        64,
        bk,
        fs,
        gm,
    )
    _launch_decode(
        _decode_output,
        (triton.cdiv(m, bm), 24, 1),
        (fa, fb, g),
        m,
        fs,
        bm,
        64,
    )
    return q, g, fa[:, 128:140]


def _decode_schedule(m):
    # Fixed schedules measured on PPU-ZW810E. Small matrices benefit from
    # ordinary loads; larger ones overlap input loads with tensor MMA.
    if m <= 32:
        bm, bn, bk = (16 if m <= 16 else 32), 64, 128
        gm, gn, mode, runtime, stages = 16, 64, 0, False, 3
    elif m <= 64:
        bm, bn, bk = 64, 128, 64
        gm, gn, mode, runtime, stages = 32, 32, 1, True, 4
    else:
        bm, bn, bk = 64, 128, 64
        gm, gn, mode, runtime, stages = 128, 32, 3, False, 3
    if tle is None:
        mode = 0
    return bm, bn, bk, gm, gn, mode, runtime, stages


def _decode_large(x, weight, fb):
    m = x.size(0)
    q = torch.empty((m, 6144), device=x.device, dtype=x.dtype)
    fa = torch.empty((m, 144), device=x.device, dtype=x.dtype)
    g = torch.empty((m, 1536), device=x.device, dtype=x.dtype)
    bm, bn, bk, gm, gn, mode, runtime, stages = _decode_schedule(m)
    splits = 56
    partial = torch.empty((splits, m, 144), device=x.device, dtype=torch.float32)
    nq = triton.cdiv(m, bm) * (6144 // bn)
    _launch_decode(
        _decode_input_large,
        (nq + triton.cdiv(m, gm) * triton.cdiv(144, gn) * splits, 1, 1),
        (x, weight, q, partial),
        7168 // bk,
        m,
        bm,
        bn,
        bk,
        gm,
        gn,
        mode,
        runtime,
        num_stages=stages,
    )
    # Reduce F_A once. Repeating all 56 partitions in every F_B tile spills
    # registers and multiplies the workspace traffic for larger batches.
    _launch_decode(
        _split_reduce,
        (triton.cdiv(m * 144, 256), 1, 1),
        (partial, fa),
        m * 144,
        splits,
        256,
    )
    _launch_decode(
        _decode_output,
        (triton.cdiv(m, 32), 24, 1),
        (fa, fb, g),
        m,
        144,
        32,
        64,
    )
    return q, g, fa[:, 128:140]


@libentry()
@triton.jit
def _projection_kernel(
    X,
    W,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XS: tl.constexpr,
    XK: tl.constexpr,
    WS: tl.constexpr,
    WK: tl.constexpr,
    OS: tl.constexpr,
    OK: tl.constexpr,
    COMPLEX: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    real = tl.full((BN,), 0, tl.float64)
    imag = tl.full((BN,), 0, tl.float64)
    for base in range(tl.cdiv(K, BK)):
        k = base * BK + kk
        a = tl.load(X + row * XS + k * XK, k < K, 0).to(tl.float64)
        b = tl.load(
            W + col[:, None] * WS + k[None, :] * WK,
            (col[:, None] < N) & (k[None, :] < K),
            0,
        ).to(tl.float64)
        if COMPLEX:
            ai = tl.load(X + row * XS + k * XK + 1, k < K, 0).to(tl.float64)
            bi = tl.load(
                W + col[:, None] * WS + k[None, :] * WK + 1,
                (col[:, None] < N) & (k[None, :] < K),
                0,
            ).to(tl.float64)
            real += tl.sum(a[None, :] * b - ai[None, :] * bi, 1)
            imag += tl.sum(a[None, :] * bi + ai[None, :] * b, 1)
        else:
            real += tl.sum(a[None, :] * b, 1)
    if OUT.dtype.element_ty == tl.float16 or OUT.dtype.element_ty == tl.bfloat16:
        real = real.to(tl.float32)
    tl.store(OUT + row * OS + col * OK, real, col < N)
    if COMPLEX:
        tl.store(OUT + row * OS + col * OK + 1, imag, col < N)


def _triton_projection(x, weight, *, physical=False):
    if not physical:
        x = x.clone() if x.is_neg() or x.is_conj() else x
        weight = weight.clone() if weight.is_neg() or weight.is_conj() else weight
    out = torch.empty((x.size(0), weight.size(0)), device=x.device, dtype=x.dtype)
    complex_input = x.is_complex()
    a = torch.view_as_real(x) if complex_input else x
    b = torch.view_as_real(weight) if complex_input else weight
    c = torch.view_as_real(out) if complex_input else out
    _projection_kernel[(x.size(0), triton.cdiv(weight.size(0), 16))](
        a,
        b,
        c,
        x.size(0),
        weight.size(0),
        x.size(1),
        *a.stride()[:2],
        *b.stride()[:2],
        *c.stride()[:2],
        complex_input,
        16,
        32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@libentry()
@triton.jit
def _vector_projection(
    X,
    W,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XS: tl.constexpr,
    XK: tl.constexpr,
    WS: tl.constexpr,
    WK: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    RTZ: tl.constexpr = False,
    TF32: tl.constexpr = False,
    ORDER: tl.constexpr = 1,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BN, BK), 0, tl.float32)
    for base in range(tl.cdiv(K, BK)):
        k = (base // ORDER) * (BK * ORDER) + kk * ORDER + base % ORDER
        a = tl.load(X + row * XS + k * XK, k < K, 0).to(tl.float32)
        b = tl.load(
            W + cols[:, None] * WS + k[None, :] * WK,
            (cols[:, None] < N) & (k[None, :] < K),
            0,
        ).to(tl.float32)
        if TF32:
            a = ((a.to(tl.int32, bitcast=True) + 4096) & -8192).to(
                tl.float32, bitcast=True
            )
            b = ((b.to(tl.int32, bitcast=True) + 4096) & -8192).to(
                tl.float32, bitcast=True
            )
        if RTZ == 1:
            acc = libdevice.fma_rz(a[None, :], b, acc)
        elif RTZ == 2:
            acc = libdevice.add_rz(libdevice.mul_rn(a[None, :], b), acc)
        elif RTZ == 3:
            acc = libdevice.add_rz(libdevice.mul_rz(a[None, :], b), acc)
        else:
            acc = tl.fma(a[None, :], b, acc)
    tl.store(OUT + row * N + cols, tl.sum(acc, 1), cols < N)


@libentry()
@triton.jit
def _float_copy(
    X,
    OUT,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + (i // COLS) * RS + (i % COLS) * CS, i < ROWS * COLS, 0)
    tl.store(OUT + i, value.to(tl.float32), i < ROWS * COLS)


def _fp32_projection(x, weight, *, physical=True):
    if not physical:
        x = x.clone() if x.is_neg() or x.is_conj() else x
        weight = weight.clone() if weight.is_neg() or weight.is_conj() else weight
    m, k = x.shape
    n = weight.size(0)
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    _vector_projection[(m, triton.cdiv(n, 4))](
        x,
        weight,
        out,
        m,
        n,
        k,
        *x.stride(),
        *weight.stride(),
        4,
        256,
        num_warps=4,
    )
    return out


@libentry()
@triton.jit
def _matmul_kernel(
    X,
    W,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XS: tl.constexpr,
    XK: tl.constexpr,
    WS: tl.constexpr,
    WK: tl.constexpr,
    XB: tl.constexpr,
    WB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PRECISION: tl.constexpr = "ieee",
    REVERSE: tl.constexpr = False,
    SPLITS: tl.constexpr = 1,
    ACC16: tl.constexpr = False,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    batch = tl.program_id(2) // SPLITS
    part = tl.program_id(2) % SPLITS
    CHUNK: tl.constexpr = ((K + SPLITS * BK - 1) // (SPLITS * BK)) * BK
    acc = tl.full(
        (BN, BM) if REVERSE else (BM, BN), 0, tl.float16 if ACC16 else tl.float32
    )
    for base in range(CHUNK // BK):
        k = part * CHUNK + base * BK + kk
        a = tl.load(
            X + batch * XB + rows[:, None] * XS + k[None, :] * XK,
            (rows[:, None] < M) & (k[None, :] < K),
            0,
        )
        b = tl.load(
            W + batch * WB + cols[None, :] * WS + k[:, None] * WK,
            (cols[None, :] < N) & (k[:, None] < K),
            0,
        )
        if PRECISION == "tf32" and X.dtype.element_ty == tl.float32:
            a = ((a.to(tl.int32, bitcast=True) + 4096) & -8192).to(
                tl.float32, bitcast=True
            )
            b = ((b.to(tl.int32, bitcast=True) + 4096) & -8192).to(
                tl.float32, bitcast=True
            )
        if REVERSE:
            acc = tl.dot(
                tl.trans(b),
                tl.trans(a),
                acc,
                input_precision=PRECISION,
                out_dtype=tl.float16 if ACC16 else tl.float32,
            )
        else:
            acc = tl.dot(
                a,
                b,
                acc,
                input_precision=PRECISION,
                out_dtype=tl.float16 if ACC16 else tl.float32,
            )
    if REVERSE:
        acc = tl.trans(acc)
    tl.store(
        OUT + ((batch * SPLITS + part) * M + rows[:, None]) * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@libentry()
@triton.jit
def _split_reduce(
    P, OUT, SIZE: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # PPU's FP16 accumulation mode also rounds each split-K reduction step
    # to FP16. Widening those partial sums changes the following F_B result.
    value = tl.full((BLOCK,), 0, P.dtype.element_ty)
    for part in tl.static_range(SPLITS):
        value = (
            value.to(tl.float32)
            + tl.load(P + part * SIZE + i, i < SIZE, 0).to(tl.float32)
        ).to(P.dtype.element_ty)
    tl.store(OUT + i, value, i < SIZE)


@libentry()
@triton.jit
def _fp32_mma_projection(
    X,
    W,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XS: tl.constexpr,
    XK: tl.constexpr,
    WS: tl.constexpr,
    WK: tl.constexpr,
    XB: tl.constexpr,
    WB: tl.constexpr,
    SPLITS: tl.constexpr = 1,
    TF32: tl.constexpr = False,
):
    lane = tl.arange(0, 128)
    r = tl.program_id(0) * 16 + (lane % 32) // 4
    c = tl.program_id(1) * 64 + (lane // 32) * 16 + (lane % 32) // 4
    batch = tl.program_id(2) // SPLITS
    part = tl.program_id(2) % SPLITS
    CHUNK: tl.constexpr = ((K + SPLITS * 4 - 1) // (SPLITS * 4)) * 4
    c0 = tl.full((128,), 0, tl.float32)
    c1 = tl.full((128,), 0, tl.float32)
    c2 = tl.full((128,), 0, tl.float32)
    c3 = tl.full((128,), 0, tl.float32)
    c4 = tl.full((128,), 0, tl.float32)
    c5 = tl.full((128,), 0, tl.float32)
    c6 = tl.full((128,), 0, tl.float32)
    c7 = tl.full((128,), 0, tl.float32)
    for base in range(CHUNK // 4):
        k = part * CHUNK + base * 4 + lane % 4
        a0 = tl.load(X + batch * XB + r * XS + k * XK, (r < M) & (k < K), 0)
        a1 = tl.load(X + batch * XB + (r + 8) * XS + k * XK, (r + 8 < M) & (k < K), 0)
        b0 = tl.load(W + batch * WB + c * WS + k * WK, (c < N) & (k < K), 0)
        b1 = tl.load(W + batch * WB + (c + 8) * WS + k * WK, (c + 8 < N) & (k < K), 0)
        if TF32:
            a0 = ((a0.to(tl.int32, bitcast=True) + 4096) & -8192).to(
                tl.float32, bitcast=True
            )
            a1 = ((a1.to(tl.int32, bitcast=True) + 4096) & -8192).to(
                tl.float32, bitcast=True
            )
            b0 = ((b0.to(tl.int32, bitcast=True) + 4096) & -8192).to(
                tl.float32, bitcast=True
            )
            b1 = ((b1.to(tl.int32, bitcast=True) + 4096) & -8192).to(
                tl.float32, bitcast=True
            )
        c0, c1, c2, c3, c4, c5, c6, c7 = tl.inline_asm_elementwise(
            "ppu.mma.sync.aligned.m16n16k4.row.col.f32.f32.f32.f32 "
            "{ $0, $1, $2, $3, $4, $5, $6, $7 }, "
            "{ $8, $9 }, { $10, $11 }, "
            "{ $12, $13, $14, $15, $16, $17, $18, $19 };",
            constraints="=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,0,1,2,3,4,5,6,7",
            args=(
                a0.to(tl.int32, bitcast=True),
                a1.to(tl.int32, bitcast=True),
                b0.to(tl.int32, bitcast=True),
                b1.to(tl.int32, bitcast=True),
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                c7,
            ),
            dtype=(
                tl.float32,
                tl.float32,
                tl.float32,
                tl.float32,
                tl.float32,
                tl.float32,
                tl.float32,
                tl.float32,
            ),
            is_pure=True,
            pack=1,
        )
    out_col = tl.program_id(1) * 64 + (lane // 32) * 16 + lane % 4
    base_out = OUT + (batch * SPLITS + part) * M * N
    tl.store(base_out + r * N + (out_col + 0), c0, (r < M) & ((out_col + 0) < N))
    tl.store(base_out + r * N + (out_col + 4), c1, (r < M) & ((out_col + 4) < N))
    tl.store(base_out + r * N + (out_col + 8), c2, (r < M) & ((out_col + 8) < N))
    tl.store(base_out + r * N + (out_col + 12), c3, (r < M) & ((out_col + 12) < N))
    tl.store(
        base_out + (r + 8) * N + (out_col + 0), c4, ((r + 8) < M) & ((out_col + 0) < N)
    )
    tl.store(
        base_out + (r + 8) * N + (out_col + 4), c5, ((r + 8) < M) & ((out_col + 4) < N)
    )
    tl.store(
        base_out + (r + 8) * N + (out_col + 8), c6, ((r + 8) < M) & ((out_col + 8) < N)
    )
    tl.store(
        base_out + (r + 8) * N + (out_col + 12),
        c7,
        ((r + 8) < M) & ((out_col + 12) < N),
    )


def _real_projection(x, weight):
    x = x.clone() if x.is_neg() or x.is_conj() else x
    weight = weight.clone() if weight.is_neg() or weight.is_conj() else weight
    if x.dtype == torch.float64:
        if x.ndim == 3:
            out = torch.empty(
                (*x.shape[:-1], weight.size(-2)), device=x.device, dtype=x.dtype
            )
            for batch in range(x.size(0)):
                out[batch].copy_(_triton_projection(x[batch], weight[batch]))
            return out
        return _triton_projection(x, weight)
    m, k = x.shape[-2:]
    n = weight.size(-2)
    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    narrow = n <= 256 and x.ndim == 2
    # Lt uses 128-value K partitions for FP32 F_A, while the legacy path and
    # narrower output projections use 64. Short F_A reductions stay unsplit.
    # Preserve those orders for cancellation and sparse/dense composition.
    chunk = 128
    if x.dtype == torch.float32:
        chunk = 64
        if narrow and n > 64:
            # Runtime policy metadata only; this does not invoke BLAS compute.
            blas = torch.backends.cuda.preferred_blas_library()  # allow-torch-compute
            if k <= 128 or blas.name == "Cublaslt":
                chunk = 128
    splits = triton.cdiv(k, chunk) if narrow and k >= 2 * chunk else 1
    acc16 = (
        x.dtype == torch.float16 and torch.backends.cuda.matmul.allow_fp16_accumulation
    )
    partial = (
        torch.empty(
            (splits, m, n),
            device=x.device,
            dtype=torch.float16 if acc16 else torch.float32,
        )
        if splits > 1
        else out
    )
    grid = (
        triton.cdiv(m, 16),
        triton.cdiv(n, 64),
        (x.size(0) if x.ndim == 3 else 1) * splits,
    )
    if x.dtype == torch.float32 and not torch.backends.cuda.matmul.allow_tf32:
        _fp32_mma_projection[grid](
            x,
            weight,
            partial,
            m,
            n,
            k,
            *x.stride()[-2:],
            *weight.stride()[-2:],
            x.stride(0) if x.ndim == 3 else 0,
            weight.stride(0) if weight.ndim == 3 else 0,
            splits,
            False,
            num_warps=4,
        )
    else:
        _matmul_kernel[grid](
            x,
            weight,
            partial,
            m,
            n,
            k,
            *x.stride()[-2:],
            *weight.stride()[-2:],
            x.stride(0) if x.ndim == 3 else 0,
            weight.stride(0) if weight.ndim == 3 else 0,
            16,
            64,
            32,
            PRECISION="tf32" if x.dtype == torch.float32 else "ieee",
            SPLITS=splits,
            ACC16=acc16,
            num_warps=4,
        )
    if splits > 1:
        _split_reduce[(triton.cdiv(m * n, 256),)](partial, out, m * n, splits, 256)
    return out


@libentry()
@triton.jit
def _complex_combine(A, B, C, D, OUT, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    real = tl.load(A + i, i < SIZE, 0) - tl.load(B + i, i < SIZE, 0)
    imag = tl.load(C + i, i < SIZE, 0) + tl.load(D + i, i < SIZE, 0)
    tl.store(OUT + 2 * i, real, i < SIZE)
    tl.store(OUT + 2 * i + 1, imag, i < SIZE)


def _complex_projection(x, weight):
    x = x.clone() if x.is_neg() or x.is_conj() else x
    weight = weight.clone() if weight.is_neg() or weight.is_conj() else weight
    a, b = torch.view_as_real(x), torch.view_as_real(weight)
    rr = _real_projection(a[..., 0], b[..., 0])
    ii = _real_projection(a[..., 1], b[..., 1])
    ri = _real_projection(a[..., 0], b[..., 1])
    ir = _real_projection(a[..., 1], b[..., 0])
    out = torch.empty(rr.shape, device=x.device, dtype=x.dtype)
    _complex_combine[(triton.cdiv(out.numel(), 256),)](
        rr,
        ii,
        ri,
        ir,
        torch.view_as_real(out),
        out.numel(),
        256,
    )
    return out


@libentry()
@triton.jit
def _bsr_projection(
    V,
    P,
    I,
    DENSE,
    OUT,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    DS: tl.constexpr,
    DK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    first, last = tl.load(P + row // BR), tl.load(P + row // BR + 1)
    for entry in range(first, last):
        block = tl.full((BLOCK,), 0, tl.float32)
        index = tl.load(I + entry)
        for k in tl.static_range(BC):
            v = tl.load(V + entry * BR * BC + (row % BR) * BC + k).to(tl.float32)
            d = tl.load(DENSE + col * DS + (index * BC + k) * DK, col < WIDTH, 0).to(
                tl.float32
            )
            block = tl.fma(v, d, block)
        acc += block
    tl.store(OUT + row * WIDTH + col, acc, col < WIDTH)


def _ordered_bsr(sparse, dense, right):
    rows, width = sparse.size(0), dense.size(0)
    values = sparse.values().contiguous()
    out = torch.empty((rows, width), device=dense.device, dtype=dense.dtype)
    _bsr_projection[(rows, triton.cdiv(width, 64))](
        values,
        sparse.crow_indices(),
        sparse.col_indices(),
        dense,
        out,
        rows,
        width,
        *values.shape[1:],
        *dense.stride(),
        64,
        num_warps=4,
    )
    return out.mT.contiguous() if right else out


@libentry()
@triton.jit
def _sparse_expand(
    V,
    P,
    I,
    OUT,
    TOTAL: tl.constexpr,
    COLS: tl.constexpr,
    NNZ: tl.constexpr,
    COO: tl.constexpr,
    ROW: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    element = flat // PARTS
    component = flat % PARTS
    row, col = element // COLS, element % COLS
    value = tl.full((BLOCK,), 0, OUT.dtype.element_ty)
    if COO:
        for entry in range(NNZ):
            rr, cc = tl.load(P + entry), tl.load(I + entry)
            v = tl.load(V + entry * PARTS + component)
            value = tl.where((row == rr) & (col == cc), value + v, value)
    else:
        entity = row // BR if ROW else col // BC
        first = tl.load(P + entity, flat < TOTAL, 0)
        last = tl.load(P + entity + 1, flat < TOTAL, 0)
        for offset in range(tl.max(last - first, 0)):
            entry = first + offset
            index = tl.load(I + entry, entry < last, -1)
            selected = index == (col // BC if ROW else row // BR)
            pos = entry * BR * BC + (row % BR) * BC + col % BC
            v = tl.load(V + pos * PARTS + component, (entry < last) & selected, 0)
            value += v
    tl.store(OUT + flat, value, flat < TOTAL)


@libentry()
@triton.jit
def _pack24(X, V, META, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 4)
    values = tl.load(X + group[:, None] * 4 + lane[None, :], group[:, None] < GROUPS, 0)
    first = tl.min(tl.where(values != 0, lane[None, :], 4), 1)
    first = tl.where(first == 4, 0, first)
    second = tl.min(
        tl.where((values != 0) & (lane[None, :] != first[:, None]), lane[None, :], 4), 1
    )
    second = tl.where(second == 4, tl.where(first == 1, 0, 1), second)
    a = tl.sum(tl.where(lane[None, :] == first[:, None], values, 0), 1)
    b = tl.sum(tl.where(lane[None, :] == second[:, None], values, 0), 1)
    tl.store(V + group * 2, a, group < GROUPS)
    tl.store(V + group * 2 + 1, b, group < GROUPS)
    tl.store(META + group, first | (second << 2), group < GROUPS)


@libentry()
@triton.jit
def _unpack24(V, META, OUT, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group, lane = pos // 4, pos % 4
    bits = tl.load(META + group, pos < TOTAL, 0).to(tl.int32)
    a = tl.load(V + group * 2, pos < TOTAL, 0)
    b = tl.load(V + group * 2 + 1, pos < TOTAL, 0)
    tl.store(
        OUT + pos,
        tl.where(lane == (bits & 3), a, tl.where(lane == (bits >> 2), b, 0)),
        pos < TOTAL,
    )


class PPUSemiStructuredTensor(SparseSemiStructuredTensor):
    """PPU 2:4 storage: two values and four index bits per group of four."""

    @staticmethod
    def __new__(cls, shape, packed, meta):
        value = torch.Tensor._make_wrapper_subclass(
            cls,
            shape,
            device=packed.device,
            dtype=packed.dtype,
            layout=torch.strided,
        )
        value.packed, value.meta = packed, meta
        return value

    def __init__(self, shape, packed, meta):
        pass

    def to_dense(self):
        out = torch.empty(self.shape, device=self.device, dtype=self.dtype)
        _unpack24[(triton.cdiv(out.numel(), 256),)](
            self.packed, self.meta, out, out.numel(), 256
        )
        return out


def compress_2_4(tensor):
    """Pack an already 2:4-masked matrix without a cuSPARSELt dependency."""
    if tensor.ndim != 2 or tensor.size(1) % 4:
        raise ValueError("PPU 2:4 storage requires a matrix with K divisible by four")
    tensor = tensor.contiguous()
    m, k = tensor.shape
    packed = torch.empty((m, k // 2), device=tensor.device, dtype=tensor.dtype)
    meta = torch.empty((m, k // 4), device=tensor.device, dtype=torch.uint8)
    _pack24[(triton.cdiv(meta.numel(), 128),)](tensor, packed, meta, meta.numel(), 128)
    return PPUSemiStructuredTensor(tensor.shape, packed, meta)


def _densify(tensor):
    if isinstance(tensor, PPUSemiStructuredTensor):
        return tensor.to_dense()
    if isinstance(tensor, SparseSemiStructuredTensor):
        raise NotImplementedError("Expected PPU 2:4 compressed storage")
    out = torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
    if not tensor._nnz():
        return torch.zeros(tensor.shape, device=tensor.device, dtype=tensor.dtype)
    coo = tensor.layout == torch.sparse_coo
    row = tensor.layout in (torch.sparse_csr, torch.sparse_bsr)
    if coo:
        ptr, index = tensor._indices().unbind(0)
        values = tensor._values()
    else:
        ptr = tensor.crow_indices() if row else tensor.ccol_indices()
        index = tensor.col_indices() if row else tensor.row_indices()
        values = tensor.values().detach()
    br, bc = values.shape[1:] if values.ndim == 3 else (1, 1)
    values = values.contiguous()
    parts = 2 if tensor.is_complex() else 1
    source = torch.view_as_real(values) if parts == 2 else values
    target = torch.view_as_real(out) if parts == 2 else out
    total = out.numel() * parts
    _sparse_expand[(triton.cdiv(total, 128),)](
        source,
        ptr,
        index,
        target,
        total,
        tensor.size(1),
        tensor._nnz(),
        coo,
        row,
        br,
        bc,
        parts,
        128,
        num_warps=4,
    )
    return out


def general_projection(x, weight):
    if x.size(-1) != weight.size(-1) or x.dtype != weight.dtype:
        raise RuntimeError(
            "KDA projection requires matching inner dimensions and dtypes"
        )
    if x.ndim == 3:
        if (
            all(x.shape)
            and weight.size(-2)
            and x.dtype in (torch.float32, torch.float64)
        ):
            return _real_projection(x, weight)
        out = torch.empty(
            (*x.shape[:-1], weight.size(-2)), device=x.device, dtype=x.dtype
        )
        for batch in range(x.size(0)):
            out[batch].copy_(general_projection(x[batch], weight[batch]))
        return out
    m, k = x.shape
    n = weight.size(0)
    compressed = isinstance(x, SparseSemiStructuredTensor) or isinstance(
        weight, SparseSemiStructuredTensor
    )
    if compressed:
        if x.dtype == torch.int8 and x.stride(0) % 16:
            raise RuntimeError("PPU INT8 compressed gate layout is not supported")
        left = _densify(x) if isinstance(x, SparseSemiStructuredTensor) else x
        right = (
            _densify(weight)
            if isinstance(weight, SparseSemiStructuredTensor)
            else weight
        )
        return _triton_projection(left, right)
    if x.layout != torch.strided or weight.layout != torch.strided:
        sparse, dense = (weight, x) if weight.layout != torch.strided else (x, weight)
        if sparse.layout == torch.sparse_bsr and dense.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            return _ordered_bsr(sparse, dense, weight.layout != torch.strided)
        left = _densify(x) if x.layout != torch.strided else x
        right = _densify(weight) if weight.layout != torch.strided else weight
        if not m or not n or not k:
            return torch.zeros((m, n), device=x.device, dtype=x.dtype)
        if (x.layout != torch.strided and not x._nnz()) or (
            weight.layout != torch.strided and not weight._nnz()
        ):
            out = torch.zeros(
                (n, m) if weight.layout == torch.sparse_coo else (m, n),
                device=x.device,
                dtype=x.dtype,
            )
            return out.mT if weight.layout == torch.sparse_coo else out
        out = _triton_projection(left, right)
        return out.mT.contiguous().mT if weight.layout == torch.sparse_coo else out
    if not m or not n or not k:
        return torch.zeros((m, n), device=x.device, dtype=x.dtype)
    if x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        raise NotImplementedError(f"PPU dense mm does not support {x.dtype}")
    if x.is_complex():
        return _complex_projection(x, weight)
    return _real_projection(x, weight)


def _skinny(x, weight):
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.layout != torch.strided
        or weight.layout != torch.strided
        or x.size(1) != weight.size(1)
        or x.stride(1) != 1
        or weight.stride(1) != 1
        or x.stride(0) % 8
        or weight.stride(0) % 8
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
    ):
        raise ValueError("Small-M KDA kernels require aligned dense BF16 storage")
    return _fp32_projection(x, weight)


def run_kda_projection_overlap(
    hidden_states, packed_weight, f_b_weight, aux_stream, events
):
    x, weight, fb = hidden_states, packed_weight, f_b_weight
    if x.device.type != "cuda":
        raise NotImplementedError("KDA projection requires a PPU device")
    if x.ndim != 2 or weight.ndim != 2 or fb.ndim != 2:
        raise ValueError("KDA projection expects three matrices")
    if weight.device != x.device or fb.device != x.device:
        raise ValueError("KDA projection inputs must share a device")
    if (
        aux_stream is not None
        and not torch.compiler.is_compiling()
        and aux_stream.device != x.device
    ):
        raise ValueError("aux_stream must belong to the input device")
    m = x.size(0)
    if m == 0:
        raise ValueError("skinny-N requires a positive token count")
    if weight.layout != torch.strided or isinstance(weight, SparseSemiStructuredTensor):
        raise RuntimeError("KDA packed weights must support row slicing")
    if m <= 14 and (
        isinstance(x, SparseSemiStructuredTensor)
        or isinstance(fb, SparseSemiStructuredTensor)
    ):
        raise ValueError("Small-M KDA kernels require dense BF16 storage")

    if (
        x.dtype == weight.dtype == fb.dtype == torch.bfloat16
        and x.size(1) == 7168
        and weight.shape == (6288, 7168)
        and fb.shape == (1536, 128)
        and not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._len_torch_dispatch_stack()
        and forward_ad._current_level < 0
        and not torch.is_autocast_enabled("cuda")  # allow-torch-compute
        and not (
            torch.is_grad_enabled() and any(t.requires_grad for t in (x, weight, fb))
        )
        and all(
            type(t) is torch.Tensor
            and t.is_contiguous()
            and not t.is_neg()
            and t.data_ptr() % 32 == 0
            for t in (x, weight, fb)
        )
    ):
        with (
            torch.cuda.device(x.device)
            if torch.cuda.current_device() != x.device.index
            else nullcontext()
        ):
            return (
                _decode_small(x, weight, fb)
                if m <= 14
                else _decode_large(x, weight, fb)
            )

    from flaggems_vllm.ops.run_kda_projection_overlap import (
        _autocast_operand,
        _gate_stream,
        _mm_projection,
        _record_projection_stream,
    )

    def project(a, b):
        if torch.is_autocast_enabled("cuda"):  # allow-torch-compute
            dtype = torch.get_autocast_dtype("cuda")  # allow-torch-compute
            a, b = _autocast_operand(a, dtype), _autocast_operand(b.mT, dtype).mT
        return _mm_projection(a, b)

    with (
        torch.cuda.device(x.device)
        if torch.cuda.current_device() != x.device.index
        else nullcontext()
    ):
        start, done = events
        if aux_stream is not None:
            start.record()
        q = _skinny(x, weight[:6144]) if m <= 2 else project(x, weight[:6144])
        with _gate_stream(aux_stream, start, done):
            if m == 1:
                fab = _skinny(x, weight[6144:6284])
                if fab.size(1) != 140 or fb.shape != (1536, 128):
                    raise ValueError("Invalid single-token KDA gate geometry")
                g = _fp32_projection(fab[:, :128], fb, physical=False)
            elif m <= 14:
                if weight.size(0) != 6288 or fb.shape != (1536, 128):
                    raise ValueError("Invalid small-M KDA gate geometry")
                fab = _skinny(x, weight[6144:])
                g = _fp32_projection(fab[:, :128], fb)
            else:
                fab = project(x, weight[6144:])
                g = project(fab[:, :128], fb)
        if aux_stream is not None:
            for value in (fab, g):
                _record_projection_stream(value)
        return q, g, fab[:, 128:140]
