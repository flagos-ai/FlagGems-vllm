# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Kimi-K3 TP8 projections on Hygon DTK, using Triton and the DTK BLAS C API."""

import ctypes
from contextlib import ExitStack, nullcontext
from functools import lru_cache
from threading import local
from weakref import finalize

import torch
import triton
import triton.language as tl
from torch.sparse import SparseSemiStructuredTensor
from triton import knobs

from flaggems_vllm.utils import libentry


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


def _triton_projection(x, weight):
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


def _fp32_projection(x, weight, *, physical=True, wait_for=None):
    operands = []
    for tensor in (x, weight):
        if not physical and (tensor.is_neg() or tensor.is_conj()):
            tensor = tensor.clone()
        value = torch.empty(tensor.shape, device=tensor.device, dtype=torch.float32)
        _float_copy[(triton.cdiv(tensor.numel(), 256),)](
            tensor,
            value,
            *tensor.shape,
            *tensor.stride(),
            256,
        )
        operands.append(value)
    if wait_for is not None:
        wait_for.wait()
    result = _real_projection(*operands)
    return torch.empty(result.shape, device=x.device, dtype=x.dtype).copy_(result)


@triton.jit
def _fp32_tile(
    X, W, rows, cols, part, shift, M: tl.constexpr, N: tl.constexpr, BN: tl.constexpr
):
    # Reproduce DTK's eight partial SGEMM sums directly from BF16 storage.
    k = tl.arange(0, 32)
    acc = tl.full((16, BN), 0, tl.float32)
    for block in range(28):
        kk = ((block + shift) % 28 * 8 + part) * 32 + k
        a = tl.load(X + rows[:, None] * 7168 + kk[None, :], rows[:, None] < M, 0)
        b = tl.load(W + cols[:, None] * 7168 + kk[None, :], cols[:, None] < N, 0)
        acc = tl.dot(
            a.to(tl.float32), tl.trans(b.to(tl.float32)), acc, input_precision="ieee"
        )
    return acc


@triton.jit
def _bf16_q_tile(X, W, Q, tile, M: tl.constexpr, PARTS: tl.constexpr):
    rows = tl.arange(0, 16)
    cols = tile * 32 + tl.arange(0, 32)
    kk = tl.arange(0, 256)
    q = tl.full((16, 32), 0, tl.float32)
    # Each program owns a full output tile, so the caller stream can run Q
    # independently while the gate computes its own split-K reduction.
    for part in range(PARTS):
        partial = tl.full((16, 32), 0, tl.float32)
        for block in range(7168 // (PARTS * 256)):
            k = part * (7168 // PARTS) + block * 256 + kk
            a = tl.load(X + rows[:, None] * 7168 + k[None, :], rows[:, None] < M, 0)
            b = tl.load(W + cols[:, None] * 7168 + k[None, :])
            partial = tl.dot(a, tl.trans(b), partial)
        q += partial
    tl.store(Q + rows[:, None] * 6144 + cols[None, :], q, rows[:, None] < M)


@triton.jit
def _small_projection_tile(
    X, W, OUT, tile, M: tl.constexpr, N: tl.constexpr, ROTATE: tl.constexpr
):
    # Eight independent, interleaved SGEMM sums. Each workgroup reduces its
    # own 32 output columns in DTK order and writes BF16 directly.
    rows = tl.arange(0, 16)
    cols = tile * 32 + tl.arange(0, 32)
    split = tl.arange(0, 8)
    lane = tl.arange(0, 32)
    acc = tl.full((8, 16, 32), 0, tl.float32)
    shift = (tile // 2 % 8) * 2 if ROTATE else 0
    for i in range(28):
        k = ((i + shift) % 28) * 256 + split[:, None] * 32 + lane[None, :]
        a = tl.load(
            X + rows[None, :, None] * 7168 + k[:, None, :], rows[None, :, None] < M, 0
        )
        b = tl.load(
            W + cols[None, :, None] * 7168 + k[:, None, :], cols[None, :, None] < N, 0
        )
        acc = tl.dot(
            a.to(tl.float32),
            b.permute(0, 2, 1).to(tl.float32),
            acc,
            input_precision="ieee",
        )
    index = tl.full((1, 16, 32), 0, tl.int32)
    total = tl.gather(acc, index, 0)
    for part in tl.static_range(1, 8):
        total += tl.gather(acc, index + part, 0)
    tl.store(
        OUT + rows[:, None] * N + cols[None, :],
        tl.reshape(total, (16, 32)),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _small_q_fa(X, W, Q, FA, M: tl.constexpr, FS: tl.constexpr):
    tile = tl.program_id(0)
    if tile < 192:
        _small_projection_tile(X, W, Q, tile, M, 6144, True)
    else:
        _small_projection_tile(X, W + 6144 * 7168, FA, tile - 192, M, FS, False)


@triton.jit
def _q_and_gate_partial(X, W, Q, P, M: tl.constexpr):
    tile = tl.program_id(0)
    if tile < 192:
        _bf16_q_tile(X, W, Q, tile, M, 7 if M <= 6 else 4)
    else:
        part, n = (tile - 192) // 9, (tile - 192) % 9
        rows = tl.arange(0, 16)
        cols = n * 16 + tl.arange(0, 16)
        gate = _fp32_tile(X, W + 6144 * 7168, rows, cols, part, 0, M, 144, 16)
        tl.store(
            P + (part * M + rows[:, None]) * 144 + cols[None, :],
            gate,
            rows[:, None] < M,
        )


@triton.jit
def _decode_q(X, W, Q, M: tl.constexpr, PARTS: tl.constexpr):
    _bf16_q_tile(X, W, Q, tl.program_id(0), M, PARTS)


@triton.jit
def _wide_gate_partial(X, W, P, M: tl.constexpr, PARTS: tl.constexpr):
    # Split K to expose enough work for the narrow 144-column gate.
    rows = tl.program_id(1) * 32 + tl.arange(0, 32)
    cols = tl.program_id(0) * 16 + tl.arange(0, 16)
    part = tl.program_id(2)
    kk = part * (7168 // PARTS) + tl.arange(0, 128)
    a = X + rows[:, None] * 7168 + kk[None, :]
    b = W + cols[:, None] * 7168 + kk[None, :]
    acc = tl.full((32, 16), 0, tl.float32)
    for _ in range(7168 // (PARTS * 128)):
        acc = tl.dot(tl.load(a, rows[:, None] < M, 0), tl.trans(tl.load(b)), acc)
        a += 128
        b += 128
    tl.store(
        P + (part * M + rows[:, None]) * 144 + cols[None, :], acc, rows[:, None] < M
    )


@triton.jit
def _wide_gate(
    X, W, FB, P, COUNTS, G, FA, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr
):
    # Each row tile has four K splits. Its last producer has acquired every
    # partial sum and can immediately run the second projection.
    row_tile = tl.program_id(1)
    block = tl.program_id(0)
    tiles: tl.constexpr = (144 + BN - 1) // BN
    part, tile = block // tiles, block % tiles
    rows = row_tile * BM + tl.arange(0, BM)
    cols = tile * BN + tl.arange(0, BN)
    k = part * 1792 + tl.arange(0, 128)
    a = X + rows[:, None] * 7168 + k[None, :]
    b = W + cols[:, None] * 7168 + k[None, :]
    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(14):
        acc = tl.dot(tl.load(a), tl.trans(tl.load(b, cols[:, None] < 144, 0)), acc)
        a += 128
        b += 128
    tl.store(
        P + (part * M + rows[:, None]) * 144 + cols[None, :], acc, cols[None, :] < 144
    )
    tl.debug_barrier()
    ticket = tl.atomic_add(COUNTS + row_tile, 1, sem="acq_rel", scope="gpu")
    if ticket == 4 * tiles - 1:
        lane = tl.arange(0, 128)
        head = rows[:, None] * 144 + lane[None, :]
        tail = rows[:, None] * 144 + 128 + tl.arange(0, 16)[None, :]
        gate = tl.load(P + head)
        beta = tl.load(P + tail)
        for i in tl.static_range(1, 4):
            gate += tl.load(P + i * M * 144 + head)
            beta += tl.load(P + i * M * 144 + tail)
        rounded = gate.to(tl.bfloat16)
        tl.store(FA + head, rounded)
        tl.store(FA + tail, beta)
        for i in range(12):
            col = i * 128 + tl.arange(0, 128)
            fb = tl.load(FB + col[:, None] * 128 + lane[None, :])
            tl.store(
                G + rows[:, None] * 1536 + col[None, :], tl.dot(rounded, tl.trans(fb))
            )
        tl.atomic_xchg(COUNTS + row_tile, 0, sem="release", scope="gpu")


@lru_cache(maxsize=32)
def _wide_workspace(device, gate, m):
    # Allocate and initialize on the stream that owns the buffers. Each launch
    # finishes the entire reduction before the next launch on that stream.
    with torch.cuda.device(device), torch.cuda.stream(gate):
        parts = torch.empty((4 * m, 144), dtype=torch.float32, device=device)
        counters = torch.zeros((m // 16,), dtype=torch.int32, device=device)
    return parts, counters, parts.data_ptr(), counters.data_ptr()


@triton.jit
def _gate_tile(
    P,
    FB,
    G,
    FA,
    row_tile,
    col_tile,
    M: tl.constexpr,
    FS: tl.constexpr,
    PS: tl.constexpr,
    PARTS: tl.constexpr,
):
    rows = row_tile * 16 + tl.arange(0, 16)
    cols = col_tile * 32 + tl.arange(0, 32)
    k = tl.arange(0, 128)
    i = rows[:, None] * PS + k[None, :]
    valid = rows[:, None] < M
    a = tl.load(P + i, valid, 0)
    if PARTS > 1:
        for part in tl.static_range(1, PARTS):
            a += tl.load(P + part * M * PS + i, valid, 0)
        a = a.to(tl.bfloat16)
        # Materialize the entire native F_A/beta backing storage once.
        if col_tile == 0:
            tl.store(FA + rows[:, None] * FS + k[None, :], a, valid)
            tail = 128 + tl.arange(0, 16)
            j = rows[:, None] * PS + tail[None, :]
            mask = (rows[:, None] < M) & (tail[None, :] < FS)
            beta = tl.load(P + j, mask, 0)
            for part in tl.static_range(1, PARTS):
                beta += tl.load(P + part * M * PS + j, mask, 0)
            tl.store(FA + rows[:, None] * FS + tail[None, :], beta, mask)
    b = tl.load(FB + cols[:, None] * 128 + k[None, :])
    if M <= 14:
        result = tl.dot(
            a.to(tl.float32), tl.trans(b.to(tl.float32)), input_precision="ieee"
        )
    else:
        result = tl.dot(a, tl.trans(b))
    tl.store(G + rows[:, None] * 1536 + cols[None, :], result, rows[:, None] < M)


@triton.jit
def _decode_gate_finish(
    P, FB, G, FA, M: tl.constexpr, FS: tl.constexpr, PARTS: tl.constexpr
):
    _gate_tile(P, FB, G, FA, tl.program_id(0), tl.program_id(1), M, FS, FS, PARTS)


def _has_launch_hooks():
    enter = knobs.runtime.launch_enter_hook
    leave = knobs.runtime.launch_exit_hook
    return bool(getattr(enter, "calls", enter) or getattr(leave, "calls", leave))


@lru_cache(maxsize=256)
def _decode_launchers(device, m):
    bf, fp = torch.bfloat16, torch.float32
    fs = 140 if m == 1 else 144

    def prepare(kernel, types, constants, grid, warps):
        program = kernel.warmup(
            *types, *constants, grid=grid, num_warps=warps, num_stages=1
        )
        launch = program[grid]
        hip = program.run
        # Keep Triton's hooks and scratch allocator for instrumented launches.
        # Newer HCU launchers require a global scratch argument even at size zero.
        if (
            not hasattr(hip, "launch")
            or hasattr(hip, "global_scratch_size")
            or getattr(hip, "profile_scratch_size", None) != 0
            or getattr(hip, "launch_cooperative_grid", True)
        ):
            return lambda stream, *args: launch(*args, *constants, stream=stream)
        raw = hip.launch
        function, metadata = program.function, program.packed_metadata
        gx, gy, gz = grid

        def run(stream, *args):
            if _has_launch_hooks():
                launch(*args, *constants, stream=stream)
            else:
                raw(
                    False,
                    gx,
                    gy,
                    gz,
                    stream,
                    function,
                    None,
                    metadata,
                    None,
                    None,
                    None,
                    *args,
                    *constants,
                )

        return run

    if m in (32, 64):
        bm = bn = 16 if m == 32 else 32
        const = (m, bm, bn)
        fused = prepare(
            _wide_gate,
            (bf, bf, bf, fp, torch.int32, bf, bf),
            const,
            (4 * triton.cdiv(144, bn), m // bm, 1),
            2 if m == 32 else 4,
        )
        return _bw_q_gemm(device, m), fused, None

    if m <= 2:
        project = prepare(_small_q_fa, (bf, bf, bf, bf), (m, fs), (197, 1, 1), 4)
        finish = prepare(
            _decode_gate_finish, (bf, bf, bf, bf), (m, fs, 1), (1, 48, 1), 4
        )
        return None, project, finish

    if m <= 14:
        project = prepare(_q_and_gate_partial, (bf, bf, bf, fp), (m,), (264, 1, 1), 2)
        finish = prepare(
            _decode_gate_finish, (fp, bf, bf, bf), (m, fs, 8), (1, 48, 1), 4
        )
        return None, project, finish

    q = None
    if m <= 16:
        q = prepare(_decode_q, (bf, bf, bf), (m, 4), (192, 1, 1), 2)
    splits = 7 if m <= 16 else 4
    partial = prepare(
        _wide_gate_partial,
        (bf, bf, fp),
        (m, splits),
        (9, triton.cdiv(m, 32), splits),
        2,
    )
    finish = prepare(
        _decode_gate_finish,
        (fp, bf, bf, bf),
        (m, fs, splits),
        (triton.cdiv(m, 16), 48, 1),
        4,
    )
    return q, partial, finish


class _GateBlasHandle:
    """A thread-owned BLAS handle bound to one HIP stream."""

    def __init__(self, stream):
        lib = ctypes.CDLL("libhipblas.so")
        self.stream = stream
        self.handle = ctypes.c_void_p()
        _check_blas(lib.hipblasCreate(ctypes.byref(self.handle)))
        self._release = finalize(self, lib.hipblasDestroy, self.handle)
        _check_blas(
            lib.hipblasSetStream(self.handle, ctypes.c_void_p(stream.cuda_stream))
        )


_gate_blas = local()


def _gate_handle(stream):
    owner = getattr(_gate_blas, "owner", None)
    if owner is None or owner.stream != stream:
        owner = _gate_blas.owner = _GateBlasHandle(stream)
    return owner


def _native_gate_128(handle, xp, wp, fb, fa, g):
    # The vendor's staggered K traversal in F_A matters at BF16 rounding
    # boundaries. Feed the complete, 144-column result to the second GEMM.
    gemm = _hipblas_gemm(torch.bfloat16)
    dtype = _HIP_TYPE[torch.bfloat16]
    fa_ptr = fa.data_ptr()
    _check_blas(
        gemm(
            handle,
            _OP_T,
            _OP_N,
            144,
            128,
            7168,
            _ONE,
            wp + 2 * 6144 * 7168,
            dtype,
            7168,
            xp,
            dtype,
            7168,
            _ZERO,
            fa_ptr,
            dtype,
            144,
            _COMPUTE_32F,
            _GEMM_DEFAULT,
        )
    )
    _check_blas(
        gemm(
            handle,
            _OP_T,
            _OP_N,
            1536,
            128,
            128,
            _ONE,
            fb.data_ptr(),
            dtype,
            128,
            fa_ptr,
            dtype,
            144,
            _ZERO,
            g.data_ptr(),
            dtype,
            1536,
            _COMPUTE_32F,
            _GEMM_DEFAULT,
        )
    )


def _decode_128(x, weight, fb, aux, start, done, caller):
    empty = torch._C._dynamo.guards._empty_strided_cuda
    bf = torch.bfloat16
    q = empty((128, 6144), (6144, 1), bf)
    g = empty((128, 1536), (1536, 1), bf)
    fa = empty((128, 144), (144, 1), bf)
    xp, wp = x.data_ptr(), weight.data_ptr()
    run_q = _bw_q_gemm(x.device.index, 128)
    capture = torch.cuda.is_current_stream_capturing()
    ready = aux is not None and not capture and caller.query()
    if aux is not None and not ready:
        start.record(caller)
    if run_q is None:
        _decode_gemm(128, 6144, xp, wp, q)
    else:
        run_q(xp, wp, q)
    gate = caller if aux is None else aux
    if aux is not None:
        if ready:
            start.record(aux)
        elif capture or not start.query():
            start.wait(aux)
    try:
        if capture or aux is None:
            # Use the framework handle and its graph-managed BLAS workspace.
            with torch.cuda.stream(gate):
                _native_gate_128(torch.cuda.current_blas_handle(), xp, wp, fb, fa, g)
        else:
            _native_gate_128(_gate_handle(gate).handle, xp, wp, fb, fa, g)
    finally:
        if aux is not None:
            done.record(aux)
            if capture or not done.query():
                done.wait(caller)
    return q, g, fa.as_strided((128, 12), (144, 1), 128)


@lru_cache(maxsize=None)
def _bw_q_gemm(device, m):
    # Tensile solution indices are specific to the installed DTK library.
    # These workspace-free kernels preserve the native Q reduction on BW1000.
    solution = {32: 21065, 64: 21068, 128: 21207}.get(m)
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if solution is None or arch != "gfx936":
        return None
    lib = ctypes.CDLL("librocblas.so")
    version = ctypes.create_string_buffer(128)
    status = lib.rocblas_get_version_string(version, ctypes.c_size_t(len(version)))
    if status or version.value != b"5.2.0.2e172d3e3-dirty":
        return None
    gemm = lib.rocblas_gemm_ex
    ptr, i = ctypes.c_void_p, ctypes.c_int
    gemm.argtypes = (
        ptr,
        i,
        i,
        i,
        i,
        i,
        ptr,
        ptr,
        i,
        i,
        ptr,
        i,
        i,
        ptr,
        ptr,
        i,
        i,
        ptr,
        i,
        i,
        i,
        i,
        i,
        ctypes.c_uint32,
    )
    gemm.restype = i

    def run(x_ptr, w_ptr, out):
        q = out.data_ptr()
        # rocBLAS datatypes bf16_r and f32_r; solution-index algorithm.
        status = gemm(
            torch.cuda.current_blas_handle(),
            _OP_T,
            _OP_N,
            6144,
            m,
            7168,
            _ONE,
            w_ptr,
            168,
            7168,
            x_ptr,
            168,
            7168,
            _ZERO,
            q,
            168,
            6144,
            q,
            168,
            6144,
            151,
            1,
            solution,
            0,
        )
        if status in (2, 11):  # Unsupported solution or invalid value.
            _decode_gemm(m, 6144, x_ptr, w_ptr, out)
        else:
            _check_blas(status)

    return run


def _decode_gemm(m, n, x_ptr, w_ptr, out):
    gemm = _hipblas_gemm(torch.bfloat16)
    status = gemm(
        torch.cuda.current_blas_handle(),
        _OP_T,
        _OP_N,
        n,
        m,
        7168,
        _ONE,
        w_ptr,
        _HIP_TYPE[torch.bfloat16],
        7168,
        x_ptr,
        _HIP_TYPE[torch.bfloat16],
        7168,
        _ZERO,
        out.data_ptr(),
        _HIP_TYPE[torch.bfloat16],
        n,
        _COMPUTE_32F,
        _GEMM_DEFAULT,
    )
    _check_blas(status)


@lru_cache(maxsize=64)
def _stream_wrapper(stream_id, device_index, device_type):
    return torch.cuda.Stream(
        stream_id=stream_id, device_index=device_index, device_type=device_type
    )


@lru_cache(maxsize=256)
def _decode_guard(device, m, inference):
    # Dynamo's tensor guard checks type, dtype, dispatch keys, device, grad,
    # shape and strides. It stores metadata only, independent of user tensors.
    sample = torch.empty((0, 0), device=device, dtype=torch.bfloat16)
    return torch._C._dynamo.guards.TensorGuards(
        sample,
        sample,
        sample,
        dynamic_dims_sizes=[[m, 7168], [6288, 7168], [1536, 128]],
        dynamic_dims_strides=[[7168, 1], [7168, 1], [128, 1]],
    )


def _packed_decode(x, weight, fb, aux, start, done):
    m = x.size(0)
    fs = 140 if m == 1 else 144
    caller = _stream_wrapper(*torch._C._cuda_getCurrentStream(x.device.index))
    if m == 128:
        return _decode_128(x, weight, fb, aux, start, done, caller)
    run_q, partial, finish = _decode_launchers(x.device.index, m)
    gate = caller if aux is None else aux
    empty = torch._C._dynamo.guards._empty_strided_cuda
    bf, fp = torch.bfloat16, torch.float32
    xp, wp = x.data_ptr(), weight.data_ptr()
    stream = gate.cuda_stream
    capture = aux is not None and torch.cuda.is_current_stream_capturing()
    if finish is None:
        q = empty((m, 6144), (6144, 1), bf)
        fa = empty((m, 144), (144, 1), bf)
        g = empty((m, 1536), (1536, 1), bf)
        # Captured graphs can replay on another stream. Give each graph its own
        # counters and intermediate storage, with initialization in the graph.
        if torch.cuda.is_current_stream_capturing():
            workspace = torch.empty((4 * m, 144), device=x.device, dtype=fp)
            counters = torch.zeros((m // 16,), device=x.device, dtype=torch.int32)
            p_ptr, count_ptr = workspace.data_ptr(), counters.data_ptr()
        else:
            workspace, counters, p_ptr, count_ptr = _wide_workspace(x.device, gate, m)
        ready = aux is not None and not capture and caller.query()
        if aux is not None and not ready:
            start.record(caller)
        if run_q is None:
            _decode_gemm(m, 6144, xp, wp, q)
        else:
            run_q(xp, wp, q)
        if aux is not None:
            if ready:
                start.record(aux)
            elif capture or not start.query():
                start.wait(aux)
        try:
            partial(
                stream,
                xp,
                wp + 2 * 6144 * 7168,
                fb.data_ptr(),
                p_ptr,
                count_ptr,
                g.data_ptr(),
                fa.data_ptr(),
            )
        finally:
            if aux is not None:
                done.record(aux)
                if capture or not done.query():
                    done.wait(caller)
        return q, g, fa.as_strided((m, 12), (144, 1), 128)

    if m <= 14:
        q = empty((m, 6144), (6144, 1), bf)
        intermediate = (
            empty((m, fs), (fs, 1), bf) if m <= 2 else empty((8 * m, fs), (fs, 1), fp)
        )
        q_ptr, p_ptr = q.data_ptr(), intermediate.data_ptr()
        ready = aux is None or (not capture and aux.query())
        if ready:
            partial(caller.cuda_stream, xp, wp, q_ptr, p_ptr)
        fa = intermediate if m <= 2 else empty((m, fs), (fs, 1), bf)
        g = empty((m, 1536), (1536, 1), bf)
        if aux is not None:
            start.record(caller)
            if capture or not start.query():
                start.wait(aux)
        try:
            if not ready:
                partial(stream, xp, wp, q_ptr, p_ptr)
            finish(stream, p_ptr, fb.data_ptr(), g.data_ptr(), fa.data_ptr())
        finally:
            if aux is not None:
                done.record(aux)
                if capture or not done.query():
                    done.wait(caller)
        return q, g, fa.as_strided((m, 12), (fs, 1), 128)
    splits = 7 if m <= 16 else 4
    parts = empty((splits * m, fs), (fs, 1), fp)
    q = empty((m, 6144), (6144, 1), bf)
    fa = empty((m, fs), (fs, 1), bf)
    g = empty((m, 1536), (1536, 1), bf)
    if aux is not None:
        start.record(caller)
    if run_q is not None:
        run_q(caller.cuda_stream, xp, wp, q.data_ptr())
    else:
        _decode_gemm(m, 6144, xp, wp, q)
    if aux is not None and (capture or not start.query()):
        start.wait(aux)
    try:
        partial(stream, xp, wp + 2 * 6144 * 7168, parts.data_ptr())
        finish(stream, parts.data_ptr(), fb.data_ptr(), g.data_ptr(), fa.data_ptr())
    finally:
        if aux is not None:
            done.record(aux)
            if capture or not done.query():
                done.wait(caller)
    return q, g, fa.as_strided((m, 12), (fs, 1), 128)


# DTK's public hipBLAS C ABI. The host handle always follows the current stream.
_HIP_TYPE = {torch.float32: 0, torch.float16: 2, torch.bfloat16: 14}
_OP_N, _OP_T = 111, 112
_COMPUTE_32F, _GEMM_DEFAULT = 2, 160
_ONE = ctypes.pointer(ctypes.c_float(1))
_ZERO = ctypes.pointer(ctypes.c_float(0))


@lru_cache(maxsize=None)
def _hipblas_gemm(dtype, batched=False):
    lib = ctypes.CDLL("libhipblas.so")
    ptr, integer, stride = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    header = (ptr, integer, integer, integer, integer, integer)
    batch_suffix = "StridedBatched" if batched else ""
    if dtype in (torch.float32, torch.float64):
        precision = "S" if dtype == torch.float32 else "D"
        fn = getattr(lib, f"hipblas{precision}gemm{batch_suffix}")
        matrix = (ptr, integer)
        tail = ()
    else:
        fn = getattr(lib, f"hipblasGemm{batch_suffix}Ex")
        matrix = (ptr, integer, integer)
        tail = (integer, integer)
    if batched:
        matrix += (stride,)
        tail = (integer, *tail)
    fn.argtypes = (*header, ptr, *matrix, *matrix, ptr, *matrix, *tail)
    fn.restype = integer
    return fn


def _check_blas(status):
    if status:
        raise RuntimeError(f"Hygon KDA GEMM failed with status {status}")


class _LtAlgorithm(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint8 * 16), ("max_workspace", ctypes.c_size_t)]


class _LtResult(ctypes.Structure):
    _fields_ = [
        ("algo", _LtAlgorithm),
        ("workspace", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("waves", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


@lru_cache(maxsize=1)
def _hipblaslt():
    return ctypes.CDLL("libhipblaslt.so")


def _lt_projection(a, b, out, ta, tb, lda, ldb, k):
    lib = _hipblaslt()
    ptr, ref = ctypes.c_void_p, ctypes.byref
    m, n = out.shape[-2:]
    element = _HIP_TYPE[out.dtype]
    size = torch.backends.cuda.cublaslt_workspace_size()  # allow-torch-compute
    with ExitStack() as stack:

        def create(kind, *args):
            handle = ptr()
            prefix = "hipblasLt" + kind
            _check_blas(getattr(lib, prefix + "Create")(ref(handle), *args))
            stack.callback(getattr(lib, prefix + "Destroy"), handle)
            return handle

        def attr(set_attribute, desc, key, value):
            size = ctypes.c_size_t(ctypes.sizeof(value))
            _check_blas(set_attribute(desc, key, ref(value), size))

        handle = create("")
        op = create("MatmulDesc", _COMPUTE_32F, _HIP_TYPE[torch.float32])
        attr(lib.hipblasLtMatmulDescSetAttribute, op, 0, ctypes.c_int(ta))
        attr(lib.hipblasLtMatmulDescSetAttribute, op, 1, ctypes.c_int(tb))
        layouts = []
        for t, rows, cols, ld in (
            (a, k if ta == _OP_T else n, n if ta == _OP_T else k, lda),
            (b, m if tb == _OP_T else k, k if tb == _OP_T else m, ldb),
            (out, n, m, n),
        ):
            layout = create(
                "MatrixLayout",
                element,
                ctypes.c_uint64(rows),
                ctypes.c_uint64(cols),
                ctypes.c_int64(ld),
            )
            if out.ndim == 3 and out.size(0) > 1:
                attr(
                    lib.hipblasLtMatrixLayoutSetAttribute,
                    layout,
                    0,
                    ctypes.c_int(out.size(0)),
                )
                attr(
                    lib.hipblasLtMatrixLayoutSetAttribute,
                    layout,
                    1,
                    ctypes.c_int64(t.stride(0)),
                )
            layouts.append(layout)
        al, bl, cl = layouts
        pref = create("MatmulPreference")
        attr(lib.hipblasLtMatmulPreferenceSetAttribute, pref, 1, ctypes.c_uint64(size))
        result, count = _LtResult(), ctypes.c_int()
        status = lib.hipblasLtMatmulAlgoGetHeuristic(
            handle, op, al, bl, cl, cl, pref, 1, ref(result), ref(count)
        )
        if status == 7:  # HIPBLAS_STATUS_NOT_SUPPORTED
            return False
        _check_blas(status)
        if not count.value:
            return False
        workspace = out.new_empty((size,), dtype=torch.uint8)
        target = ptr(out.data_ptr())
        status = lib.hipblasLtMatmul(
            handle,
            op,
            _ONE,
            ptr(a.data_ptr()),
            al,
            ptr(b.data_ptr()),
            bl,
            _ZERO,
            target,
            cl,
            target,
            cl,
            ref(result.algo),
            ptr(workspace.data_ptr()),
            ctypes.c_size_t(size),
            ptr(torch.cuda.current_stream(out.device).cuda_stream),
        )
        _check_blas(status)
        return True


def _real_projection(x, weight):
    from flaggems_vllm.ops.run_kda_projection_overlap import _blas_operand

    x = x.clone() if x.is_neg() else x
    weight = weight.clone() if weight.is_neg() else weight
    m, k = x.shape[-2:]
    n = weight.size(-2)
    out = x.new_empty((*x.shape[:-1], n))
    a, ta, lda = _blas_operand(weight, transpose=False)
    b, tb, ldb = _blas_operand(x, transpose=True)
    ta, tb = (_OP_T if ta else _OP_N), (_OP_T if tb else _OP_N)
    if (
        x.dtype != torch.float64
        and torch.backends.cuda.preferred_blas_library()  # allow-torch-compute
        == torch._C._BlasBackend.Cublaslt
        and _lt_projection(a, b, out, ta, tb, lda, ldb, k)
    ):
        return out
    batched = x.ndim == 3 and x.size(0) > 1
    extended = x.dtype in (torch.float16, torch.bfloat16)

    def matrix(t, ld):
        args = [t.data_ptr()]
        if extended:
            args.append(_HIP_TYPE[x.dtype])
        args.append(ld)
        if batched:
            args.append(t.stride(0))
        return args

    one, zero = _ONE, _ZERO
    if x.dtype == torch.float64:
        one, zero = ctypes.byref(ctypes.c_double(1)), ctypes.byref(ctypes.c_double(0))
    tail = [x.size(0)] if batched else []
    if extended:
        tail.extend((_COMPUTE_32F, _GEMM_DEFAULT))
    fn = _hipblas_gemm(x.dtype, batched)
    status = fn(
        torch.cuda.current_blas_handle(),
        ta,
        tb,
        n,
        m,
        k,
        one,
        *matrix(a, lda),
        *matrix(b, ldb),
        zero,
        *matrix(out, n),
        *tail,
    )
    _check_blas(status)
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
    NNZ,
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
    a = tl.load(X + group * 4 + first, group < GROUPS, 0)
    b = tl.load(X + group * 4 + second, group < GROUPS, 0)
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


class HygonSemiStructuredTensor(SparseSemiStructuredTensor):
    """Hygon 2:4 storage: two values and four index bits per group of four."""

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
        raise ValueError("Hygon 2:4 storage requires a matrix with K divisible by four")
    tensor = tensor.contiguous()
    m, k = tensor.shape
    packed = torch.empty((m, k // 2), device=tensor.device, dtype=tensor.dtype)
    meta = torch.empty((m, k // 4), device=tensor.device, dtype=torch.uint8)
    _pack24[(triton.cdiv(meta.numel(), 128),)](tensor, packed, meta, meta.numel(), 128)
    return HygonSemiStructuredTensor(tensor.shape, packed, meta)


def _densify(tensor):
    if isinstance(tensor, HygonSemiStructuredTensor):
        return tensor.to_dense()
    if isinstance(tensor, SparseSemiStructuredTensor):
        raise NotImplementedError("Expected Hygon 2:4 compressed storage")
    out = torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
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
        if weight.ndim != 3 or x.size(0) != weight.size(0):
            raise ValueError("Expected matching batches for KDA projection")
        if not x.numel() or not weight.numel():
            return x.new_zeros((*x.shape[:-1], weight.size(-2)))
        if x.is_complex():
            return _complex_projection(x, weight)
        return _real_projection(x, weight)
    m, k = x.shape
    n = weight.size(0)
    compressed = isinstance(x, SparseSemiStructuredTensor) or isinstance(
        weight, SparseSemiStructuredTensor
    )
    if compressed:
        if x.dtype == torch.int8 and x.stride(0) % 16:
            raise RuntimeError("Hygon INT8 compressed gate layout is not supported")
        left = _densify(x) if isinstance(x, SparseSemiStructuredTensor) else x
        right = (
            _densify(weight)
            if isinstance(weight, SparseSemiStructuredTensor)
            else weight
        )
        return _triton_projection(left, right)
    if x.layout != torch.strided or weight.layout != torch.strided:
        sparse, dense = (weight, x) if weight.layout != torch.strided else (x, weight)
        if not sparse._nnz() or not m or not n or not k:
            if weight.layout == torch.sparse_coo:
                return torch.zeros((n, m), device=x.device, dtype=x.dtype).mT
            return torch.zeros((m, n), device=x.device, dtype=x.dtype)
        if sparse.layout == torch.sparse_bsr and dense.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            return _ordered_bsr(sparse, dense, weight.layout != torch.strided)
        left = _densify(x) if x.layout != torch.strided else x
        right = _densify(weight) if weight.layout != torch.strided else weight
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
        raise NotImplementedError(f"Hygon dense mm does not support {x.dtype}")
    if x.is_complex():
        return _complex_projection(x, weight)
    return _real_projection(x, weight)


def _skinny(x, weight, *, wait_for=None):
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
    return _fp32_projection(x, weight, wait_for=wait_for)


def run_kda_projection_overlap(
    hidden_states, packed_weight, f_b_weight, aux_stream, events
):
    x, weight, fb = hidden_states, packed_weight, f_b_weight
    device = x.device
    m = x.size(0) if x.ndim else 0
    compiling = torch.compiler.is_compiling()
    if (
        not compiling
        and type(x) is torch.Tensor
        and device.type == "cuda"
        and 1 <= m <= 128
        and not torch._C._is_tracing()
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._len_torch_dispatch_stack()
        and torch.autograd.forward_ad._current_level < 0
        and not torch.is_autocast_enabled("cuda")  # allow-torch-compute
        and _decode_guard(
            device, m, torch.is_inference_mode_enabled()  # allow-torch-compute
        ).check(x, weight, fb)
        and (x.data_ptr() | weight.data_ptr() | fb.data_ptr()) % 16 == 0
        and type(events) in (tuple, list)
        and len(events) == 2
        and (
            aux_stream is None
            or (
                type(aux_stream) is torch.cuda.Stream
                and aux_stream.device == device
                and type(events[0]) is type(events[1]) is torch.cuda.Event
            )
        )
        and not torch._C._get_cublas_allow_tf32()
        and torch._C._get_blas_preferred_backend() != torch._C._BlasBackend.Cublaslt
    ):
        if torch._C._cuda_getDevice() == device.index:
            return _packed_decode(x, weight, fb, aux_stream, *events)
        with torch.cuda.device(device):
            return _packed_decode(x, weight, fb, aux_stream, *events)

    if x.device.type != "cuda":
        raise NotImplementedError("KDA projection requires a Hygon device")
    if x.ndim != 2 or weight.ndim != 2 or fb.ndim != 2:
        raise ValueError("KDA projection expects three matrices")
    if weight.device != x.device or fb.device != x.device:
        raise ValueError("KDA projection inputs must share a device")
    if aux_stream is not None and not compiling and aux_stream.device != device:
        raise ValueError("aux_stream must belong to the input device")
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
        _gate_stream,
        _mm_projection,
        _record_projection_stream,
    )

    def project(a, b):
        if torch.is_autocast_enabled("cuda"):  # allow-torch-compute
            dtype = torch.get_autocast_dtype("cuda")  # allow-torch-compute
            a, b = _autocast_operand(a, dtype), _autocast_operand(b.mT, dtype).mT
        return _mm_projection(a, b)

    guard = nullcontext()
    if not compiling and torch.cuda.current_device() != device.index:
        guard = torch.cuda.device(device)
    with guard:
        start, done = events
        if aux_stream is not None:
            start.record()
        q = _skinny(x, weight[:6144]) if m <= 2 else project(x, weight[:6144])
        # On DTK the caller and gate streams share the host thread's hipBLAS
        # handle. Order their skinny SGEMMs while the gate input copies overlap Q.
        q_ready = None
        if m <= 2 and aux_stream is not None:
            q_ready = torch.cuda.current_stream(x.device).record_event()
        with _gate_stream(aux_stream, start, done):
            if m == 1:
                fab = _skinny(x, weight[6144:6284], wait_for=q_ready)
                if fab.size(1) != 140 or fb.shape != (1536, 128):
                    raise ValueError("Invalid single-token KDA gate geometry")
                g = _fp32_projection(fab[:, :128], fb, physical=False)
            elif m <= 14:
                if weight.size(0) != 6288 or fb.shape != (1536, 128):
                    raise ValueError("Invalid small-M KDA gate geometry")
                fab = _skinny(x, weight[6144:], wait_for=q_ready)
                g = _fp32_projection(fab[:, :128], fb)
            else:
                fab = project(x, weight[6144:])
                g = project(fab[:, :128], fb)
        if aux_stream is not None:
            for value in (fab, g):
                _record_projection_stream(value)
        return q, g, fab[:, 128:140]
