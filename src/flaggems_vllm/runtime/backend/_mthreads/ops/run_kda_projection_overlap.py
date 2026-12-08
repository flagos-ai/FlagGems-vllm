# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MUSA implementation of the Kimi-K3 projection and auxiliary-stream join."""

from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.sparse import SparseSemiStructuredTensor

from flaggems_vllm.utils import libentry

_MUDNN_3_4_0 = 3400
_MUDNN_3_5_0 = 3500


@lru_cache(maxsize=1)
def projection_host():
    import torch_musa
    from torch.utils.cpp_extension import load_inline
    from torch_musa.utils.musa_extension import MUSA_HOME

    torch_musa_dir = Path(torch_musa.__file__).resolve().parent
    sdk = Path(MUSA_HOME)
    return load_inline(
        name="_fg_kda_musa_projection",
        cpp_sources=r"""
#include <ATen/autocast_mode.h>
#include <ATen/Functions.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_musa/csrc/aten/mudnn/BatchMatMul.h>
#include <torch_musa/csrc/aten/utils/MudnnUtils.h>
#include <torch_musa/csrc/aten/utils/Context.h>
#include <torch_musa/csrc/aten/musa/MUSAContext.h>
#include <mublas_v2.h>
#include <mudnn_graph.h>

static at::Tensor project(const at::Tensor& x, const at::Tensor& weight) {
    const c10::DeviceGuard guard(x.device());
    const auto m = x.size(-2), n = weight.size(-2), k = x.size(-1);
    auto shape = x.sizes().vec();
    shape.back() = n;
    if (!k) return at::zeros(shape, x.options());
    auto out = at::empty(shape, x.options());
    if (!out.numel()) return out;
    if (x.scalar_type() == at::kDouble) {
        auto a = weight.contiguous(), b = x.contiguous();
        // The FP64 BLAS path uses internal work outside the caller stream.
        // Fence the packed inputs and the result before buffers can be reused.
        C10_MUSA_CHECK(musaDeviceSynchronize());
        const double one = 1., zero = 0.;
        auto rc = mublasDgemm(at::musa::getCurrentMUSABlasHandle(), MUBLAS_OP_T,
            MUBLAS_OP_N, n, m, k, &one, a.data_ptr<double>(), k,
            b.data_ptr<double>(), k, &zero, out.data_ptr<double>(), n);
        TORCH_CHECK(rc == MUBLAS_STATUS_SUCCESS, "KDA muBLAS Dgemm failed: ", rc);
        C10_MUSA_CHECK(musaDeviceSynchronize());
        return out;
    }
    // Pass contiguous descriptor storage in its original orientation, as muDNN expects.
    auto right = weight.transpose(-2, -1);
    bool ta = at::musa::IsTranspose(x), tb = at::musa::IsTranspose(right);
    auto a = (ta ? x.transpose(-2, -1) : x).contiguous();
    auto b = (tb ? weight : right).contiguous();
    auto ma = at::musa::CreateMUTensor(a), mb = at::musa::CreateMUTensor(b);
    auto mc = at::musa::CreateMUTensor(out);
    // The batch dimension participates in muDNN's kernel selection.
    at::musa::BatchMatMul mm;
    at::musa::SetBatchMatMul(mm, at::musa::GetMatmulComputeModeFromCtx(x.scalar_type()),
                            ta, tb, 1., 0., 1.);
    auto rc = mm.Run(at::GetMudnnHandle(), mc, ma, mb, at::musa::InternalMemAlloc);
    TORCH_CHECK(rc == MUDNN_STATUS_SUCCESS, "KDA muDNN MatMul failed: ", rc);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("project", &project);
    m.attr("mudnn_version") = mudnnGetVersion();
    m.def("cache_token", [](const at::Tensor& t) {
        auto device = at::kPrivateUse1;
        TORCH_CHECK(t.numel() == 0 && t.device().type() == device);
        auto dtype = at::autocast::get_autocast_dtype(device);
        return at::autocast::cached_cast(dtype, t, device);
    });
}
""",
        no_implicit_headers=True,
        extra_include_paths=[str(torch_musa_dir.parent), str(sdk / "include")],
        extra_cflags=["-O1", "-DTORCH_MUSA_USE_MUDNN_C_API"],
        extra_ldflags=[
            f"-L{sdk / 'lib'}",
            "-lmudnn",
            "-lmublas",
            f"-L{torch_musa_dir / 'lib'}",
            "-lmusa_python",
        ],
    )


def _real_projection(x, weight):
    x = x.clone() if x.is_neg() else x
    weight = weight.clone() if weight.is_neg() else weight
    return projection_host().project(x, weight)


@triton.jit
def _skinny_kernel(
    X,
    W,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XS: tl.constexpr,
    XK: tl.constexpr,
    WS: tl.constexpr,
    WK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        kk = block * BK + k
        x = tl.load(
            X + row[:, None] * XS + kk[None, :] * XK,
            (row[:, None] < M) & (kk[None, :] < K),
            0,
        )
        w = tl.load(
            W + col[:, None] * WS + kk[None, :] * WK,
            (col[:, None] < N) & (kk[None, :] < K),
            0,
        )
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        Y + row[:, None] * N + col[None, :],
        acc,
        (row[:, None] < M) & (col[None, :] < N),
    )


def _mudnn_fp32_projection(x, weight):
    # muDNN selects the reduction from the FP32 input descriptors. BF16
    # GEMM with an FP32 accumulator can select a different reduction.
    operands = []
    for t in (x, weight):
        t = t.detach()
        if t.is_neg():
            t = torch._neg_view(t)
        operands.append(torch.empty_like(t, dtype=torch.float32).copy_(t))
    result = projection_host().project(*operands)
    return x.new_empty(result.shape).copy_(result)


def _fp32_projection(x, weight, *, physical=True):
    # Small-M native kernels read storage directly. Only the one-token F_B
    # projection observes the logical negative flag on its weight.
    if not physical and weight.is_neg():
        weight = weight.clone()
    if projection_host().mudnn_version != _MUDNN_3_4_0:
        return _mudnn_fp32_projection(x, weight)
    m, k = x.shape
    n = weight.size(0)
    out = x.new_empty((m, n))
    _skinny_kernel[(triton.cdiv(m, 16), triton.cdiv(n, 32))](
        x, weight, out, m, n, k, *x.stride(), *weight.stride(), 16, 32, 32
    )
    return out


@triton.jit
def _decode_skinny(X, W, Q, FA, M: tl.constexpr):
    # One S5000 tile covers 64 output channels. Keep the reduction in K order
    # for the native small-M FP32 accumulation, including cancellation cases.
    BN: tl.constexpr = 64
    BK: tl.constexpr = 512
    FS: tl.constexpr = 140 if M == 1 else 144
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    if M > 2:
        cols = cols + 6144
    # Only the last tile crosses the packed allocation. Wrap unused lanes
    # onto valid rows so all K loads remain aligned and unmasked.
    weight_rows = cols % 6288
    rows = tl.arange(0, 16)
    kk = tl.arange(0, BK)
    acc = tl.full((16, BN), 0, tl.float32)
    for block in range(7168 // BK):
        k = block * BK + kk
        x = tl.load(X + rows[:, None] * 7168 + k[None, :], rows[:, None] < M, 0)
        w = tl.load(W + weight_rows[:, None] * 7168 + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    if M <= 2:
        tl.store(
            Q + rows[:, None] * 6144 + cols[None, :],
            acc,
            (rows[:, None] < M) & (cols[None, :] < 6144),
        )
    gate_cols = cols - 6144
    tl.store(
        FA + rows[:, None] * FS + gate_cols[None, :],
        acc,
        (rows[:, None] < M) & (gate_cols[None, :] >= 0) & (gate_cols[None, :] < FS),
    )


@triton.jit
def _decode_gate(FA, FB, G, M: tl.constexpr):
    # F_A is rounded to BF16 in its own storage before F_B reads it.
    FS: tl.constexpr = 140 if M == 1 else 144
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 128)
    a = tl.load(FA + rows[:, None] * FS + k[None, :], rows[:, None] < M, 0)
    b = tl.load(FB + cols[:, None] * 128 + k[None, :])
    acc = tl.dot(a, tl.trans(b))
    tl.store(G + rows[:, None] * 1536 + cols[None, :], acc, rows[:, None] < M)


@triton.jit
def _fold_lanes(acc, BN: tl.constexpr, LANES: tl.constexpr):
    if LANES == 1:
        return tl.reshape(acc, (BN,))
    else:
        halves = tl.permute(tl.reshape(acc, (BN, 2, LANES // 2)), (0, 2, 1))
        left, right = tl.split(halves)
        return _fold_lanes(left + right, BN, LANES // 2)


@triton.jit
def _load_four(ptr, offsets, BN: tl.constexpr, LANES: tl.constexpr):
    v = tl.load(ptr + offsets).to(tl.float32)
    even, odd = tl.split(tl.reshape(v, (BN, LANES, 2, 2)))
    v0, v2 = tl.split(even)
    v1, v3 = tl.split(odd)
    return v0, v1, v2, v3


@triton.jit
def _small_m_dot(
    X,
    W,
    cols,
    K: tl.constexpr,
    BN: tl.constexpr,
    LANES: tl.constexpr,
    ROWS: tl.constexpr,
):
    # muDNN 3.5 small-M FP32 GEMV/GEMM accumulates four consecutive
    # products per lane, then combines lane sums from the widest pair down.
    kk = tl.arange(0, LANES * 4)
    rows = tl.arange(0, ROWS)
    acc = tl.full((ROWS, BN, LANES), 0, tl.float32)
    for block in tl.range(K // (LANES * 4), loop_unroll_factor=8):
        k = block * (LANES * 4) + kk
        a = _load_four(X, rows[:, None] * K + k[None, :], ROWS, LANES)
        b = _load_four(W, cols[:, None] * K + k[None, :], BN, LANES)
        for i in tl.static_range(4):
            acc = tl.fma(a[i][:, None, :], b[i][None, :, :], acc)
    sums = _fold_lanes(tl.reshape(acc, (ROWS * BN, LANES)), ROWS * BN, LANES)
    return tl.reshape(sums, (ROWS, BN))


@triton.jit
def _decode_skinny_fp32(X, W, Q, FA, M: tl.constexpr):
    BN: tl.constexpr = 8
    # Both decode tokens share one load of each packed weight tile.
    ROWS: tl.constexpr = 2 if M == 2 else 1
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    if M > 2:
        cols += 6144
    x = X + tl.program_id(1) * ROWS * 7168
    if M == 1 and tl.program_id(0) >= 6144 // BN:
        values = _small_m_dot(x, W, cols, 7168, BN, 32, ROWS)
    else:
        values = _small_m_dot(x, W, cols, 7168, BN, 16, ROWS)
    if M <= 2:
        tl.store(Q + rows[:, None] * 6144 + cols[None, :], values, cols[None, :] < 6144)
    fs: tl.constexpr = 140 if M == 1 else 144
    gate_cols = cols - 6144
    tl.store(
        FA + rows[:, None] * fs + gate_cols[None, :],
        values,
        (gate_cols[None, :] >= 0) & (gate_cols[None, :] < fs),
    )


@triton.jit
def _decode_gate_fp32(FA, FB, G, M: tl.constexpr):
    BN: tl.constexpr = 32
    fs: tl.constexpr = 140 if M == 1 else 144
    row = tl.program_id(1)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    values = _small_m_dot(FA + row * fs, FB, cols, 128, BN, 16 if M == 1 else 8, 1)
    tl.store(G + row * 1536 + cols, tl.reshape(values, (BN,)))


@lru_cache(maxsize=None)
def _supports_decode_tiles(device_index):
    # The 64x512 BF16 tile uses MP31 shared memory and warp geometry.
    return torch.musa.get_device_capability(device_index) == (3, 1)


@lru_cache(maxsize=128)
def _decode_launchers(device_index, m):
    # Cache programs per current device and shape. The guarded fast path
    # guarantees aligned BF16 pointers. Bind fresh addresses on every call.
    dtype = torch.bfloat16
    skinny = None
    ordered = m <= 14 and projection_host().mudnn_version == _MUDNN_3_5_0
    if m <= 14:
        skinny_kernel = _decode_skinny_fp32 if ordered else _decode_skinny
        tile = 8 if ordered else 64
        row_tiles = m if ordered and m > 2 else 1
        grid = (triton.cdiv(6288 if m <= 2 else 144, tile), row_tiles, 1)
        skinny = skinny_kernel.warmup(
            dtype, dtype, dtype, dtype, m, grid=grid, num_warps=4, num_stages=1
        )[grid]
    if ordered:
        gate_kernel, grid = _decode_gate_fp32, (1536 // 32, m, 1)
    else:
        gate_kernel, grid = _decode_gate, (triton.cdiv(m, 16), 24, 1)
    gate = gate_kernel.warmup(dtype, dtype, dtype, m, grid=grid, num_warps=4)[grid]
    return skinny, gate


def _decode(x, weight, fb, aux, start, done):
    m = x.size(0)
    skinny, gate = _decode_launchers(x.device.index, m)
    caller = torch.musa.current_stream()
    # An idle auxiliary stream has no outstanding dependencies. Execute on
    # the caller in that case and order future auxiliary work after the gate.
    # A busy auxiliary stream retains its gate branch and the caller joins it.
    inline = aux is None or (
        not torch.musa.is_current_stream_capturing() and aux.query()
    )
    gate_stream = caller if inline else aux
    g = x.new_empty((m, 1536))
    if aux is not None:
        start.record(caller)
    if not inline:
        start.wait(aux)
    try:
        try:
            if m <= 14:
                fa = x.new_empty((m, 140 if m == 1 else 144))
                # Only the one- and two-token specialization writes Q.
                q = x.new_empty((m, 6144)) if m <= 2 else None
                skinny(
                    x.data_ptr(),
                    weight.data_ptr(),
                    q.data_ptr() if q is not None else 0,
                    fa.data_ptr(),
                    m,
                    stream=gate_stream.musa_stream,
                )
            else:
                with nullcontext() if inline else torch.musa.stream(aux):
                    fa = projection_host().project(x, weight[6144:])
                if not inline:
                    fa.record_stream(caller)
            gate(
                fa.data_ptr(),
                fb.data_ptr(),
                g.data_ptr(),
                m,
                stream=gate_stream.musa_stream,
            )
        finally:
            if aux is not None:
                done.record(gate_stream)
        # Queue the gate first so the muDNN host setup overlaps its kernels.
        # The gate completion event covers F_A/F_B independently of Q.
        if m > 2:
            q = projection_host().project(x, weight[:6144])
    finally:
        # An already completed gate also satisfies the auxiliary dependency.
        # Avoid submitting a new wait packet to an otherwise idle MUSA queue.
        if aux is not None and (not inline or not done.query()):
            done.wait(aux if inline else caller)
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
def _complex_combine(A, B, C, D, OUT, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    real = tl.load(A + i, i < SIZE, 0) - tl.load(B + i, i < SIZE, 0)
    imag = tl.load(C + i, i < SIZE, 0) + tl.load(D + i, i < SIZE, 0)
    tl.store(OUT + 2 * i, real, i < SIZE)
    tl.store(OUT + 2 * i + 1, imag, i < SIZE)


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


class MUSASemiStructuredTensor(SparseSemiStructuredTensor):
    """KDA 2:4 storage: two values and four index bits per group of four."""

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
        raise ValueError("KDA 2:4 storage requires a matrix with K divisible by four")
    tensor = tensor.contiguous()
    m, k = tensor.shape
    packed = torch.empty((m, k // 2), device=tensor.device, dtype=tensor.dtype)
    meta = torch.empty((m, k // 4), device=tensor.device, dtype=torch.uint8)
    _pack24[(triton.cdiv(meta.numel(), 128),)](tensor, packed, meta, meta.numel(), 128)
    return MUSASemiStructuredTensor(tensor.shape, packed, meta)


def _densify(tensor):
    if isinstance(tensor, MUSASemiStructuredTensor):
        return tensor.to_dense()
    if isinstance(tensor, SparseSemiStructuredTensor):
        raise NotImplementedError("Expected KDA 2:4 compressed storage")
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


def _project_complex_parts(x, weight):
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


def general_projection(x, weight):
    if (
        x.device != weight.device
        or x.ndim != weight.ndim
        or x.ndim not in (2, 3)
        or (x.ndim == 3 and x.size(0) != weight.size(0))
    ):
        raise ValueError("Expected matrices or matching batches on one device")
    if x.size(-1) != weight.size(-1) or x.dtype != weight.dtype:
        raise RuntimeError(
            "KDA projection requires matching inner dimensions and dtypes"
        )
    if x.ndim == 3:
        if x.layout == weight.layout == torch.strided and x.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            return _real_projection(x, weight)
        out = torch.empty(
            (*x.shape[:-1], weight.size(-2)), device=x.device, dtype=x.dtype
        )
        for batch in range(x.size(0)):
            result = general_projection(x[batch], weight[batch])
            out[batch].copy_(result)
        return out
    m, k = x.shape
    n = weight.size(0)
    compressed = isinstance(x, SparseSemiStructuredTensor) or isinstance(
        weight, SparseSemiStructuredTensor
    )
    if compressed:
        if x.dtype == torch.int8 and x.stride(0) % 16:
            raise RuntimeError("KDA INT8 compressed gate layout is not supported")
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
        raise NotImplementedError(f"KDA dense mm does not support {x.dtype}")
    if x.is_complex():
        return _project_complex_parts(x, weight)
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


@contextmanager
def _gate_stream(aux, start, done):
    if aux is None:
        yield
        return
    try:
        with torch.musa.stream(aux):
            start.wait()
            try:
                yield
            finally:
                done.record()
    finally:
        done.wait()


def run_kda_projection_overlap(
    hidden_states, packed_weight, f_b_weight, aux_stream, events
):
    x, weight, fb = hidden_states, packed_weight, f_b_weight
    if x.device.type != "musa":
        raise NotImplementedError("KDA projection requires a MUSA device")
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

    from flaggems_vllm.ops.run_kda_projection_overlap import (
        _autocast_operand,
        _mm_projection,
        _record_projection_stream,
    )

    def project(a, b):
        if torch.compiler.is_compiling():
            return _mm_projection(a, b)
        if torch.is_autocast_enabled("musa"):  # allow-torch-compute
            dtype = torch.get_autocast_dtype("musa")  # allow-torch-compute
            a, b = _autocast_operand(a, dtype), _autocast_operand(b.mT, dtype).mT
        return _mm_projection(a, b)

    device_guard = nullcontext()
    if (
        not torch.compiler.is_compiling()
        and torch.musa.current_device() != x.device.index
    ):
        device_guard = torch.musa.device(x.device)
    with device_guard:
        start, done = events
        if (
            not torch.compiler.is_compiling()
            and m <= 128
            and x.shape[1] == 7168
            and weight.shape == (6288, 7168)
            and fb.shape == (1536, 128)
            and not torch.jit.is_tracing()
            and not torch._C._are_functorch_transforms_active()
            and not torch._C._len_torch_dispatch_stack()
            and torch.autograd.forward_ad._current_level < 0
            and not torch.is_autocast_enabled("musa")  # allow-torch-compute
            and all(
                type(t) in (torch.Tensor, torch.nn.Parameter)
                and t.layout == torch.strided
                and t.dtype == torch.bfloat16
                and t.is_contiguous()
                and not t.is_neg()
                and not (torch.is_grad_enabled() and t.requires_grad)
                and t.data_ptr() % 16 == 0
                for t in (x, weight, fb)
            )
            and _supports_decode_tiles(x.device.index)
            and (
                m > 14
                or projection_host().mudnn_version in (_MUDNN_3_4_0, _MUDNN_3_5_0)
            )
        ):
            return _decode(x, weight, fb, aux_stream, start, done)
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
