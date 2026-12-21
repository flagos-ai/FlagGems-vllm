# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Kimi-K3 TP8 decode projections on Hopper."""

from __future__ import annotations

import ctypes
import subprocess
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache
from math import prod
from threading import RLock

import torch
import triton
import triton.language as tl
from torch.autograd import forward_ad
from torch.sparse import SparseSemiStructuredTensor

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner


@libentry()
@libtuner(configs=runtime.get_tuned_config("kda_sparse_projection"), key=["D"])
@triton.jit
def _bsr_mm(
    Ptr,
    Idx,
    V,
    X,
    Out,
    D,
    VS: tl.constexpr,
    VR: tl.constexpr,
    VC: tl.constexpr,
    XD: tl.constexpr,
    XK: tl.constexpr,
    OR: tl.constexpr,
    OD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.program_id(1) * TILE + tl.arange(0, TILE)
    row = pid
    start = tl.load(Ptr + row // BR).to(tl.int64)
    end = tl.load(Ptr + row // BR + 1).to(tl.int64)
    total = tl.full((TILE,), 0, tl.float32)
    for entry in range(start, end):
        col = tl.load(Idx + entry).to(tl.int64)
        block = tl.full((TILE,), 0, tl.float32)
        for k in tl.static_range(BC):
            v = tl.load(V + entry * VS + (row % BR) * VR + k * VC).to(tl.float32)
            x = tl.load(X + lane * XD + (col * BC + k) * XK, lane < D, 0).to(tl.float32)
            block = tl.fma(v, x, block)
        total += block
    target = Out + row * OR + lane * OD
    tl.store(target, total, lane < D)


@libentry()
@libtuner(configs=runtime.get_tuned_config("kda_sparse_projection"), key=["D"])
@triton.jit
def _bsr_gather(
    Idx,
    X,
    Blocks,
    D,
    BC: tl.constexpr,
    XD: tl.constexpr,
    XK: tl.constexpr,
    TILE: tl.constexpr,
):
    entry = tl.program_id(0).to(tl.int64)
    ix = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = tl.load(Idx + entry).to(tl.int64)
    v = tl.load(X + (ix % D) * XD + (col * BC + ix // D) * XK, ix < BC * D, 0)
    tl.store(Blocks + (entry * BC * D) + ix, v, ix < BC * D)


@libentry()
@libtuner(configs=runtime.get_tuned_config("kda_bsr_accumulate"), key=["D"])
@triton.jit
def _bsr_accumulate(
    Row,
    Products,
    Out,
    D,
    N,
    BR: tl.constexpr,
    OR: tl.constexpr,
    OD: tl.constexpr,
    TILE: tl.constexpr,
):
    lane = tl.arange(0, TILE)
    first = tl.program_id(0).to(tl.int64) * TILE
    for base in range(first, N, tl.num_programs(0) * TILE):
        ix = base + lane
        entry = ix // (BR * D)
        row = tl.load(Row + entry, ix < N, 0).to(tl.int64) * BR + (ix // D) % BR
        value = tl.load(Products + ix, ix < N, 0)
        tl.atomic_add(Out + row * OR + (ix % D) * OD, value, ix < N, sem="relaxed")


def _bsr_unordered(ptr, index, values, dense, result):
    # Native small-block BSR rounds each block product to FP32, then performs
    # indexed accumulation. Keep that boundary even when TF32 is enabled.
    entries, br, bc = values.shape
    d = dense.size(0)
    rhs = dense.new_empty((entries, bc, d), dtype=torch.float32)
    _bsr_gather[lambda meta: (entries, triton.cdiv(bc * d, meta["TILE"]))](
        index.contiguous(), dense, rhs, d, bc, *dense.stride()
    )
    left = (
        values
        if values.dtype == torch.float32
        else torch.empty_like(values, dtype=torch.float32).copy_(values)
    )
    products = _general_projection(left, rhs.mT)
    lib = _cusparse()
    handle = ctypes.c_void_p()
    _check_sparse(lib.cusparseCreate(ctypes.byref(handle)))
    try:
        _check_sparse(
            lib.cusparseSetStream(
                handle,
                ctypes.c_void_p(torch.cuda.current_stream(dense.device).cuda_stream),
            )
        )
        row = index.new_empty((entries,), dtype=torch.int32)
        p32 = _copy_index(ptr, torch.int32)
        _check_sparse(
            lib.cusparseXcsr2coo(
                handle,
                ctypes.c_void_p(p32.data_ptr()),
                entries,
                ptr.numel() - 1,
                ctypes.c_void_p(row.data_ptr()),
                0,
            )
        )
        sm = torch.cuda.get_device_properties(dense.device).multi_processor_count
        n = products.numel()
        _bsr_accumulate[lambda meta: (min(triton.cdiv(n, meta["TILE"]), sm * 8),)](
            row, products, result, d, n, br, *result.stride()
        )
    finally:
        lib.cusparseDestroy(handle)


@lru_cache(maxsize=1)
def _cusparse():
    return ctypes.CDLL("libcusparse.so.12")


def _check_sparse(status):
    if status:
        message = _cusparse().cusparseGetErrorString
        message.argtypes = (ctypes.c_int,)
        message.restype = ctypes.c_char_p
        raise RuntimeError(f"KDA cuSPARSE status {status}: {message(status).decode()}")


def _copy_index(t, dtype):
    if t.dtype == dtype:
        return t.contiguous()
    return torch.empty(t.shape, dtype=dtype, device=t.device).copy_(t)


@libentry()
@libtuner(configs=runtime.get_tuned_config("kda_coo_scan"), key=["D"])
@triton.jit
def _coo_scan(Row, Col, Prefix, Totals, D, HEADS: tl.constexpr, TILE: tl.constexpr):
    block = tl.program_id(0)
    ix = block * TILE + tl.arange(0, TILE)
    v = tl.load(Row + ix, ix < D, 0)
    if HEADS:
        c = tl.load(Col + ix, ix < D, 0)
        r0 = tl.load(Row + ix - 1, (ix > 0) & (ix < D), 0)
        c0 = tl.load(Col + ix - 1, (ix > 0) & (ix < D), 0)
        v = ((ix < D) & ((ix == 0) | (v != r0) | (c != c0))).to(tl.int32)
    tl.store(Prefix + ix, tl.cumsum(v), ix < D)
    tl.store(Totals + block, tl.sum(v, 0))


@libentry()
@libtuner(configs=runtime.get_tuned_config("kda_coo_scan"), key=["D"])
@triton.jit
def _coo_scan_add(Prefix, Totals, D, TILE: tl.constexpr):
    block = tl.program_id(0)
    ix = block * TILE + tl.arange(0, TILE)
    offset = tl.load(Totals + block - 1, block > 0, 0)
    tl.store(Prefix + ix, tl.load(Prefix + ix, ix < D, 0) + offset, ix < D)


def _coo_prefix(row, col, heads=True):
    n = row.numel()
    # The scan and its uniform-add pass share the same partition.
    tile = runtime.get_tuned_config("kda_coo_scan")[0].kwargs["TILE"]
    blocks = triton.cdiv(n, tile)
    prefix, totals = torch.empty_like(row), row.new_empty((blocks,))
    _coo_scan[(blocks,)](row, col, prefix, totals, n, heads)
    if blocks > 1:
        sums = _coo_prefix(totals, totals, False)
        _coo_scan_add[(blocks,)](prefix, sums, n)
    return prefix


@libentry()
@libtuner(configs=runtime.get_tuned_config("kda_sparse_projection"), key=["D"])
@triton.jit
def _merge_entries(
    Row,
    Col,
    Order,
    Prefix,
    Values,
    Ri,
    Ci,
    Merged,
    D,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    ix = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    group = tl.load(Prefix + ix, ix < D, 0)
    prev = tl.load(Prefix + ix - 1, (ix > 0) & (ix < D), 0)
    head = (ix < D) & (group != prev)
    tl.store(Ri + group - 1, tl.load(Row + ix, head, 0), head)
    tl.store(Ci + group - 1, tl.load(Col + ix, head, 0), head)
    for component in tl.static_range(WIDTH):
        pos = ix
        active = head
        acc = tl.full((TILE,), 0, Values.dtype.element_ty)
        while tl.sum(active.to(tl.int32), 0) > 0:
            entry = tl.load(Order + pos, active, 0).to(tl.int64)
            v = tl.load(Values + entry * WIDTH + component, active, 0)
            acc = tl.where(active, acc + v, acc)
            pos += 1
            active = (
                active
                & (pos < D)
                & (tl.load(Prefix + pos, active & (pos < D), 0) == group)
            )
        tl.store(Merged + (group.to(tl.int64) - 1) * WIDTH + component, acc, head)


def _coo_entries(lib, handle, sparse, values):
    indices = sparse._indices()
    row, col = (_copy_index(x, torch.int32) for x in indices.unbind(0))
    if sparse.is_coalesced():
        return row, col, values

    # cuSPARSE sorts COO stably and permutes the identity map along with the
    # indices. Coalesce equal coordinates in their original order.
    n = values.numel()
    order = torch.empty_like(row)
    ptr, ref = ctypes.c_void_p, ctypes.byref
    args = (handle, *sparse.shape, n, ptr(row.data_ptr()), ptr(col.data_ptr()))
    size = ctypes.c_size_t()
    _check_sparse(lib.cusparseXcoosort_bufferSizeExt(*args, ref(size)))
    workspace = values.new_empty((size.value,), dtype=torch.uint8)
    _check_sparse(
        lib.cusparseCreateIdentityPermutation(handle, n, ptr(order.data_ptr()))
    )
    _check_sparse(
        lib.cusparseXcoosortByRow(
            *args, ptr(order.data_ptr()), ptr(workspace.data_ptr())
        )
    )
    prefix = _coo_prefix(row, col)
    count = int(prefix[-1].item())
    ri, ci = row.new_empty((count,)), col.new_empty((count,))
    merged = values.new_empty((count,))
    width = 2 if values.is_complex() else 1
    src = torch.view_as_real(values) if width == 2 else values
    dst = torch.view_as_real(merged) if width == 2 else merged
    _merge_entries[lambda meta: (triton.cdiv(n, meta["TILE"]),)](
        row, col, order, prefix, src, ri, ci, dst, n, width
    )
    return ri, ci, merged


def _csr_buffers(lib, handle, sparse, values):
    ptr, ref = ctypes.c_void_p, ctypes.byref
    rows, cols = sparse.shape
    if sparse.layout == torch.sparse_csr:
        return (
            sparse.crow_indices().contiguous(),
            sparse.col_indices().contiguous(),
            values,
        )
    if max(rows, cols, sparse._nnz()) >= 2**31:
        raise NotImplementedError("COO/CSC conversion needs int32 indices")
    if sparse.layout == torch.sparse_coo:
        row, col, values = _coo_entries(lib, handle, sparse, values)
        rp = row.new_empty((rows + 1,))
        _check_sparse(
            lib.cusparseXcoo2csr(
                handle, ptr(row.data_ptr()), col.numel(), rows, ptr(rp.data_ptr()), 0
            )
        )
        return rp, col, values

    original = sparse.ccol_indices()
    cp = _copy_index(original, torch.int32)
    ri = _copy_index(sparse.row_indices(), torch.int32)
    rp, col = cp.new_empty((rows + 1,)), torch.empty_like(ri)
    ordered = torch.empty_like(values)
    args = (
        handle,
        cols,
        rows,
        ri.numel(),
        ptr(values.data_ptr()),
        ptr(cp.data_ptr()),
        ptr(ri.data_ptr()),
        ptr(ordered.data_ptr()),
        ptr(rp.data_ptr()),
        ptr(col.data_ptr()),
        _CUDA_TYPE[values.dtype],
        1,
        0,
        1,
    )
    size = ctypes.c_size_t()
    _check_sparse(lib.cusparseCsr2cscEx2_bufferSize(*args, ref(size)))
    workspace = values.new_empty((size.value,), dtype=torch.uint8)
    _check_sparse(lib.cusparseCsr2cscEx2(*args, ptr(workspace.data_ptr())))
    return _copy_index(rp, original.dtype), _copy_index(col, original.dtype), ordered


def _cusparse_projection(sparse, dense, right):
    """Use the installed cuSPARSE runtime, including for the first invocation."""
    ptr, i64, ref = ctypes.c_void_p, ctypes.c_int64, ctypes.byref
    lib = _cusparse()
    coo = sparse.layout == torch.sparse_coo
    m, k = sparse.shape
    n = dense.size(0)
    if not m or not n or not sparse._nnz():
        out = (
            dense.new_zeros((m, n)) if coo or not right else dense.new_zeros((n, m)).mT
        )
        return out.mT if right else out
    rhs = dense.mT
    if rhs.is_conj() or rhs.is_neg():
        rhs = rhs.clone()
    if not (
        (rhs.stride(0) == 1 and rhs.stride(1) >= k)
        or (rhs.stride(1) == 1 and rhs.stride(0) >= n)
    ):
        rhs = rhs.contiguous()
    values = sparse._values() if coo else sparse.values()
    if values.is_neg() or values.is_conj():
        values = values.clone()
    values = values.contiguous()
    out = dense.new_empty((n, m)).mT if coo or right else dense.new_empty((m, n))
    with ExitStack() as stack:

        def create(name, destroy, *args):
            desc = ptr()
            _check_sparse(getattr(lib, name)(ref(desc), *args))
            stack.callback(getattr(lib, destroy), desc)
            return desc

        handle = create("cusparseCreate", "cusparseDestroy")
        stream = ptr(torch.cuda.current_stream(dense.device).cuda_stream)
        _check_sparse(lib.cusparseSetStream(handle, stream))
        rp, ci, values = _csr_buffers(lib, handle, sparse, values)
        dtype = _CUDA_TYPE[values.dtype]
        a = create(
            "cusparseCreateCsr",
            "cusparseDestroySpMat",
            i64(m),
            i64(k),
            i64(ci.numel()),
            ptr(rp.data_ptr()),
            ptr(ci.data_ptr()),
            ptr(values.data_ptr()),
            2 if rp.dtype == torch.int32 else 3,
            2 if ci.dtype == torch.int32 else 3,
            0,
            dtype,
        )
        row_major = out.stride(1) == 1 and out.stride(0) >= n
        rhs_row = not (rhs.stride(0) == 1 and rhs.stride(1) >= k)
        transpose = row_major != rhs_row

        def matrix(t, rows, cols, ld):
            return create(
                "cusparseCreateDnMat",
                "cusparseDestroyDnMat",
                i64(rows),
                i64(cols),
                i64(ld),
                ptr(t.data_ptr()),
                dtype,
                2 if row_major else 1,
            )

        b = matrix(
            rhs,
            n if transpose else k,
            k if transpose else n,
            rhs.stride(0 if rhs_row else 1),
        )
        c = matrix(out, m, n, out.stride(0 if row_major else 1))
        scalar = (
            ctypes.c_double
            if values.dtype in (torch.float64, torch.complex128)
            else ctypes.c_float
        )
        if values.is_complex():
            scalar = scalar * 2
        alpha, beta = scalar(1), scalar(0)
        compute = 0 if values.dtype in (torch.float16, torch.bfloat16) else dtype
        args = (
            handle,
            0,
            int(transpose),
            ref(alpha),
            a,
            b,
            ref(beta),
            c,
            compute,
            4 if coo else 6,
        )
        size = ctypes.c_size_t()
        _check_sparse(lib.cusparseSpMM_bufferSize(*args, ref(size)))
        work = values.new_empty((size.value,), dtype=torch.uint8)
        _check_sparse(lib.cusparseSpMM(*args, ptr(work.data_ptr())))
    if coo:
        out = out.contiguous()
    return out.mT if right else out


def _wide_bsr_projection(sparse, dense, right):
    # Legacy cuSPARSE BSR MM uses a column-major output for double and complex.
    lib = ctypes.CDLL("libcusparse.so.12")
    ptr, ref = ctypes.c_void_p, ctypes.byref
    handle, desc = ptr(), ptr()
    values = sparse.values().detach()
    if values.is_neg() or values.is_conj():
        values = values.clone()
    br, bc = values.shape[1:]
    if br != bc or br <= 1:
        raise NotImplementedError("cuSPARSE BSR MM requires square non-scalar blocks")
    column_blocks = not values.is_contiguous() and values.mT.is_contiguous()
    if not column_blocks:
        values = values.contiguous()
    rp, ci = sparse.crow_indices(), sparse.col_indices()
    rp = torch.empty_like(rp, dtype=torch.int32).copy_(rp).contiguous()
    ci = torch.empty_like(ci, dtype=torch.int32).copy_(ci).contiguous()
    rhs = dense.mT
    if rhs.is_conj() or rhs.is_neg():
        rhs = rhs.clone()
    if rhs.stride(0) != 1 and rhs.stride(1) != 1:
        rhs = rhs.contiguous()
    row_major = rhs.stride(1) == 1
    out = dense.new_empty((dense.size(0), sparse.size(0))).mT
    real = ctypes.c_float if values.dtype == torch.complex64 else ctypes.c_double
    scalar = real * 2 if values.is_complex() else real
    alpha, beta = scalar(1), scalar(0)
    name = {torch.float64: "D", torch.complex64: "C", torch.complex128: "Z"}[
        values.dtype
    ]

    def check(status):
        if status:
            raise RuntimeError(f"KDA cuSPARSE BSR MM status {status}")

    with ExitStack() as stack:
        check(lib.cusparseCreate(ref(handle)))
        stack.callback(lib.cusparseDestroy, handle)
        check(
            lib.cusparseSetStream(
                handle, ptr(torch.cuda.current_stream(dense.device).cuda_stream)
            )
        )
        check(lib.cusparseCreateMatDescr(ref(desc)))
        stack.callback(lib.cusparseDestroyMatDescr, desc)
        check(
            getattr(lib, f"cusparse{name}bsrmm")(
                handle,
                int(column_blocks),
                0,
                int(row_major),
                sparse.size(0) // br,
                dense.size(0),
                sparse.size(1) // bc,
                ci.numel(),
                ref(alpha),
                desc,
                ptr(values.data_ptr()),
                ptr(rp.data_ptr()),
                ptr(ci.data_ptr()),
                br,
                ptr(rhs.data_ptr()),
                rhs.stride(0 if row_major else 1),
                ref(beta),
                ptr(out.data_ptr()),
                out.stride(1),
            )
        )
    return out.mT if right else out.contiguous()


def _sparse_projection(x, weight):
    """Compute sparse @ dense.T, or its transpose for a sparse F_B weight."""
    right = weight.layout != torch.strided
    sparse, dense = (weight, x) if right else (x, weight)
    layout = sparse.layout
    coo = layout == torch.sparse_coo
    if layout == torch.sparse_bsr and dense.dtype in (
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        return _wide_bsr_projection(sparse, dense, right)
    if coo:
        if sparse.sparse_dim() != 2:
            raise RuntimeError("Sparse KDA matrices require two sparse dimensions")
        if sparse.dtype in (torch.bfloat16, torch.float16):
            raise NotImplementedError("CUDA COO mm does not implement BF16 or FP16")
    if coo or layout in (torch.sparse_csr, torch.sparse_csc):
        return _cusparse_projection(sparse, dense, right)
    if layout != torch.sparse_bsr:
        raise RuntimeError(f"Unsupported CUDA KDA sparse layout: {layout}")
    ptr, index, values = sparse.crow_indices(), sparse.col_indices(), sparse.values()
    rows, d = sparse.size(0), dense.size(0)
    dtype = dense.dtype
    accum_dtype = torch.float32
    storage = dense.new_zeros((d, rows) if right else (rows, d), dtype=accum_dtype)
    result = storage.mT if right else storage
    br, bc = values.shape[1:]
    if values.numel() and d:
        if dense.is_neg():
            dense = dense.clone()
        if values.is_neg():
            values = values.clone()
        if (
            torch.are_deterministic_algorithms_enabled()  # allow-torch-compute: read the deterministic-mode flag
            or index.numel() <= 16
            or max(index.numel(), ptr.numel() - 1) >= 2**31
        ):
            _bsr_mm[lambda meta: (rows, triton.cdiv(d, meta["TILE"]))](
                ptr.contiguous(),
                index.contiguous(),
                values,
                dense,
                result,
                d,
                *values.stride(),
                *dense.stride(),
                *result.stride(),
                br,
                bc,
            )
        else:
            _bsr_unordered(ptr, index, values, dense, result)
    if dtype != accum_dtype:
        result = torch.empty_like(result, dtype=dtype).copy_(result)
    return result.T if right else result


@lru_cache(maxsize=None)
def _cublas_gemm(dtype, batched=False):
    major = torch.version.cuda.split(".", 1)[0]
    library = ctypes.CDLL(f"libcublas.so.{major}")
    ptr, op, size = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    header = (ptr, op, op, size, size, size)
    if batched:
        prefix = {
            torch.float32: "S",
            torch.float64: "D",
            torch.complex64: "C",
            torch.complex128: "Z",
        }[dtype]
        fn = getattr(library, f"cublas{prefix}gemmStridedBatched_64")
        matrix = (ptr, size, size)  # data, leading dimension, batch stride
        fn.argtypes = (*header, ptr, *matrix, *matrix, ptr, *matrix, size)
    elif dtype in (torch.float16, torch.bfloat16):
        fn = library.cublasGemmEx_64
        matrix = (ptr, op, size)  # data, CUDA datatype, leading dimension
        fn.argtypes = (*header, ptr, *matrix, *matrix, ptr, *matrix, op, op)
    else:
        prefix = {
            torch.float32: "S",
            torch.float64: "D",
            torch.complex64: "C",
            torch.complex128: "Z",
        }[dtype]
        fn = getattr(library, f"cublas{prefix}gemm_v2_64")
        fn.argtypes = (*header, ptr, ptr, size, ptr, size, ptr, ptr, size)
    fn.restype = ctypes.c_int
    return fn


def _blas_operand(matrix, transpose):
    """Describe a matrix or its transpose in cuBLAS column-major convention."""
    rows, cols = matrix.shape[-2:]
    sr, sc = matrix.stride()[-2:]
    if sc == 1 and sr >= cols:
        return matrix, int(not transpose), sr
    if sr == 1 and sc >= rows:
        return matrix, int(transpose), sc
    # For an irregular weight, native mm packs its right operand (weight.T).
    # Packing the opposite orientation can select a different cuBLAS kernel.
    if not transpose:
        return matrix.mT.contiguous().mT, 0, rows
    return matrix.contiguous(), 0, cols


class _LtHeuristic(ctypes.Structure):
    _fields_ = [
        ("algorithm", ctypes.c_uint64 * 8),
        ("workspace", ctypes.c_size_t),
        ("status", ctypes.c_int),
        ("waves", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


@lru_cache(maxsize=1)
def _cublaslt():
    return ctypes.CDLL(f"libcublasLt.so.{torch.version.cuda.split('.')[0]}")


_CUDA_TYPE = {
    torch.float16: 2,
    torch.bfloat16: 14,
    torch.float32: 0,
    torch.float64: 1,
    torch.complex64: 4,
    torch.complex128: 5,
    torch.int8: 3,
}


def _lt_projection(
    a,
    b,
    out,
    ta,
    tb,
    lda,
    ldb,
    k,
    workspace_size=None,
    *,
    library=None,
    prefix="cublasLt",
):
    """Launch the first applicable BLASLt heuristic in column-major order."""
    explicit_workspace = workspace_size is not None
    lib = _cublaslt() if library is None else library
    ptr, i64, ref = ctypes.c_void_p, ctypes.c_int64, ctypes.byref
    m, n = out.size(-1), out.size(-2)

    def check(status):
        if status:
            raise RuntimeError(f"KDA {prefix} status {status}")

    with ExitStack() as stack:

        def descriptor(name, *args):
            handle = ptr()
            check(getattr(lib, prefix + name + "Create")(ref(handle), *args))
            stack.callback(getattr(lib, prefix + name + "Destroy"), handle)
            return handle

        def attribute(kind, obj, key, value):
            check(
                getattr(lib, prefix + kind + "SetAttribute")(
                    obj, key, ref(value), ctypes.sizeof(value)
                )
            )

        handle = descriptor("")
        wide = out.dtype in (torch.float64, torch.complex128)
        compute = 70 if wide else 68
        if out.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32:
            compute = 77
        data_type = _CUDA_TYPE[out.dtype]
        op = descriptor("MatmulDesc", compute, data_type)
        attribute("MatmulDesc", op, 3, ctypes.c_int(ta))
        attribute("MatmulDesc", op, 4, ctypes.c_int(tb))
        layouts = []
        for tensor, rows, cols, ld in (
            (a, k if ta else m, m if ta else k, lda),
            (b, n if tb else k, k if tb else n, ldb),
            (out, m, n, m),
        ):
            layout = descriptor(
                "MatrixLayout", data_type, i64(rows), i64(cols), i64(ld)
            )
            if out.ndim == 3:
                attribute("MatrixLayout", layout, 5, ctypes.c_int(out.size(0)))
                attribute("MatrixLayout", layout, 6, i64(tensor.stride(0)))
            layouts.append(layout)
        pref = descriptor("MatmulPreference")
        if workspace_size is None:
            # Read the configured cuBLASLt workspace limit.
            workspace_size = (
                torch.backends.cuda.cublaslt_workspace_size()  # allow-torch-compute
            )
        attribute("MatmulPreference", pref, 1, ctypes.c_size_t(workspace_size))
        for key, tensor in enumerate((a, b, out), 5):
            addr = tensor.data_ptr()
            alignment = min(256, addr & -addr)
            attribute("MatmulPreference", pref, key, ctypes.c_uint32(alignment))
        al, bl, cl = layouts
        result, count = _LtHeuristic(), ctypes.c_int()
        check(
            getattr(lib, prefix + "MatmulAlgoGetHeuristic")(
                handle, op, al, bl, cl, cl, pref, 1, ref(result), ref(count)
            )
        )
        if not count.value:
            return False
        # PPU can report a heuristic workspace larger than the preference.
        # Its native caller passes the explicit budget to Matmul in that case.
        allocation = workspace_size if explicit_workspace else result.workspace
        workspace = torch.empty(allocation, device=out.device, dtype=torch.uint8)
        real = ctypes.c_double if wide else ctypes.c_float
        scalar = real * 2 if out.is_complex() else real
        alpha, beta = scalar(1), scalar(0)
        status = getattr(lib, prefix + "Matmul")(
            handle,
            op,
            ref(alpha),
            ptr(a.data_ptr()),
            al,
            ptr(b.data_ptr()),
            bl,
            ref(beta),
            ptr(out.data_ptr()),
            cl,
            ptr(out.data_ptr()),
            cl,
            ref(result.algorithm),
            ptr(workspace.data_ptr()),
            ctypes.c_size_t(allocation),
            ptr(torch.cuda.current_stream(out.device).cuda_stream),
        )
        if status == 15:  # CUBLAS_STATUS_NOT_SUPPORTED
            return False
        check(status)
        return True


def _blas_projection(x, weight, out):
    # Query the handle on every launch to follow the current stream and math mode.
    handle = torch.cuda.current_blas_handle()
    m, k = x.shape[-2:]
    n = weight.size(-2)
    # The row-major output buffer is interpreted as out.T = weight @ x.T.
    a, trans_a, lda = _blas_operand(weight, transpose=False)
    b, trans_b, ldb = _blas_operand(x, transpose=True)
    if (
        x.dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128)
        and torch.backends.cuda.preferred_blas_library()  # allow-torch-compute: read the selected BLAS backend
        == torch._C._BlasBackend.Cublaslt
    ):
        if _lt_projection(a, b, out, trans_a, trans_b, lda, ldb, k):
            return out
    batched = x.ndim == 3
    gemm = _cublas_gemm(x.dtype, batched)
    header = (handle, trans_a, trans_b, n, m, k)
    if x.dtype in (torch.float16, torch.bfloat16):
        # cuBLAS requires alpha/beta to match the accumulator type. 0x3c00
        # is the IEEE binary16 representation of 1.
        if (
            x.dtype == torch.float16
            and torch.backends.cuda.matmul.allow_fp16_accumulation
        ):
            alpha, beta = ctypes.c_uint16(0x3C00), ctypes.c_uint16(0)
            compute = 64  # CUBLAS_COMPUTE_16F
        else:
            alpha, beta = ctypes.c_float(1), ctypes.c_float(0)
            compute = 68  # CUBLAS_COMPUTE_32F
        element_type = 2 if x.dtype == torch.float16 else 14  # CUDA_R_16F / CUDA_R_16BF
        status = gemm(
            *header,
            ctypes.byref(alpha),
            a.data_ptr(),
            element_type,
            lda,
            b.data_ptr(),
            element_type,
            ldb,
            ctypes.byref(beta),
            out.data_ptr(),
            element_type,
            n,
            compute,
            99,  # CUBLAS_GEMM_DEFAULT_TENSOR_OP
        )
    elif batched:
        real = (
            ctypes.c_double
            if x.dtype in (torch.float64, torch.complex128)
            else ctypes.c_float
        )
        scalar = real * 2 if x.is_complex() else real
        alpha, beta = scalar(1), scalar(0)
        status = gemm(
            *header,
            ctypes.byref(alpha),
            a.data_ptr(),
            lda,
            a.stride(0),
            b.data_ptr(),
            ldb,
            b.stride(0),
            ctypes.byref(beta),
            out.data_ptr(),
            n,
            out.stride(0),
            out.size(0),
        )
    else:
        real = (
            ctypes.c_double
            if x.dtype in (torch.float64, torch.complex128)
            else ctypes.c_float
        )
        scalar = real * 2 if x.is_complex() else real
        alpha, beta = scalar(1), scalar(0)
        status = gemm(
            *header,
            ctypes.byref(alpha),
            a.data_ptr(),
            lda,
            b.data_ptr(),
            ldb,
            ctypes.byref(beta),
            out.data_ptr(),
            n,
        )
    if status:
        raise RuntimeError(f"KDA {x.dtype} cuBLAS GEMM failed with status {status}")
    return out


@lru_cache(maxsize=1)
def _cusparselt():
    return ctypes.CDLL("libcusparseLt.so.0")


def _compressed_24_mm(sparse, rhs, out, transpose_result):
    """Create cuSPARSELt 0.x descriptors using its public 512-byte, aligned ABI."""
    lib = _cusparselt()
    ptr, i64, ref = ctypes.c_void_p, ctypes.c_int64, ctypes.byref
    m, n, k = sparse.size(0), rhs.size(1), rhs.size(0)
    dtype = _CUDA_TYPE[sparse.dtype]
    transpose = not rhs.is_contiguous()

    with ExitStack() as stack:
        buffers = []

        def descriptor(init, destroy, *args, parent=None):
            # The uint8 arrays in cusparseLt.h have alignas(16).
            storage = ctypes.create_string_buffer(512 + 15)
            desc = ptr((ctypes.addressof(storage) + 15) & ~15)
            buffers.append(storage)
            prefix = () if parent is None else (parent,)
            _check_sparse(getattr(lib, init)(*prefix, desc, *args))
            if destroy:
                stack.callback(getattr(lib, destroy), desc)
            return desc

        handle = descriptor("cusparseLtInit", "cusparseLtDestroy")

        def matrix(structured, rows, cols, ld, order):
            args = (i64(rows), i64(cols), i64(ld), 16, dtype, order)
            if structured:
                return descriptor(
                    "cusparseLtStructuredDescriptorInit",
                    "cusparseLtMatDescriptorDestroy",
                    *args,
                    0,
                    parent=handle,
                )
            return descriptor(
                "cusparseLtDenseDescriptorInit",
                "cusparseLtMatDescriptorDestroy",
                *args,
                parent=handle,
            )

        a = matrix(True, m, k, k, 2)
        b = matrix(
            False,
            n if transpose else k,
            k if transpose else n,
            k if transpose else n,
            2,
        )
        c = matrix(
            False, m, n, m if transpose_result else n, 1 if transpose_result else 2
        )
        mm = descriptor(
            "cusparseLtMatmulDescriptorInit",
            None,
            0,
            int(transpose),
            a,
            b,
            c,
            c,
            0 if sparse.dtype == torch.int8 else 2,
            parent=handle,
        )
        alg = descriptor(
            "cusparseLtMatmulAlgSelectionInit",
            "cusparseLtMatmulAlgSelectionDestroy",
            mm,
            0,
            parent=handle,
        )
        config = ctypes.c_int(sparse.alg_id_cusparselt)
        _check_sparse(
            lib.cusparseLtMatmulAlgSetAttribute(
                handle, alg, 0, ref(config), ctypes.c_size_t(ctypes.sizeof(config))
            )
        )
        plan = descriptor(
            "cusparseLtMatmulPlanInit",
            "cusparseLtMatmulPlanDestroy",
            mm,
            alg,
            parent=handle,
        )
        size = ctypes.c_size_t()
        _check_sparse(lib.cusparseLtMatmulGetWorkspace(handle, plan, ref(size)))
        workspace = out.new_empty((size.value,), dtype=torch.uint8)
        stream = ptr(torch.cuda.current_stream(out.device).cuda_stream)
        alpha, beta = ctypes.c_float(1), ctypes.c_float(0)
        _check_sparse(
            lib.cusparseLtMatmul(
                handle,
                plan,
                ref(alpha),
                ptr(sparse.packed.data_ptr()),
                ptr(rhs.data_ptr()),
                ref(beta),
                ptr(out.data_ptr()),
                ptr(out.data_ptr()),
                ptr(workspace.data_ptr()),
                ref(stream),
                1,
            )
        )


# C++ source for the JIT launcher.
_KDA_HOPPER_CPP = r"""// SPDX-License-Identifier: Apache-2.0

#include <ATen/autocast_mode.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <cublas_v2.h>

static at::Tensor project(const at::Tensor& x, const at::Tensor& w) {
    const auto m = x.size(0), k = x.size(1), n = w.size(0);
    TORCH_CHECK(x.is_cuda() && w.device() == x.device() && x.dim() == 2 && w.dim() == 2
        && x.layout() == at::kStrided && w.layout() == at::kStrided
        && x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16
        && w.size(1) == k && !x.is_neg() && !w.is_neg()
        && x.stride(1) == 1 && x.stride(0) >= k && w.stride(1) == 1 && w.stride(0) >= k,
        "expected BF16 matrices with packed rows");
    const c10::cuda::CUDAGuard guard(x.device());
    if (!m || !n || !k) return x.new_zeros({m,n});
    auto y = x.new_empty({m,n});
    float alpha = 1, beta = 0;
    auto handle = at::cuda::getCurrentCUDABlasHandle();
    auto status = cublasGemmEx_64(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,
        w.data_ptr(),CUDA_R_16BF,w.stride(0),x.data_ptr(),CUDA_R_16BF,x.stride(0),
        &beta,y.data_ptr(),CUDA_R_16BF,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,"KDA BF16 cuBLAS status ",status);
    return y;
}
// Allocate on the caller stream, then switch only for the two gate GEMMs.
static std::tuple<at::Tensor,at::Tensor,at::Tensor> packed(
        const at::Tensor& x,const at::Tensor& w,const at::Tensor& fb,uintptr_t aux_ptr) {
    const auto device=x.device();
    const c10::cuda::CUDAGuard guard(device);
    TORCH_CHECK(x.dim()==2 && w.dim()==2 && fb.dim()==2 && x.size(1)==7168
        && w.size(0)==6288 && w.size(1)==7168 && fb.size(0)==1536 && fb.size(1)==128);
    for (const auto* t : {&x,&w,&fb})
        TORCH_CHECK(t->device()==device && t->scalar_type()==at::kBFloat16
            && t->layout()==at::kStrided && t->is_contiguous() && !t->is_neg());
    auto m=x.size(0);
    auto q=x.new_empty({m,6144}), fab=x.new_empty({m,144}), g=x.new_empty({m,1536});
    auto gemm=[m](const at::Tensor& left,const at::Tensor& weight,const at::Tensor& out) {
        float alpha=1,beta=0;
        auto n=out.size(1),k=weight.size(1);
        auto status=cublasGemmEx_64(at::cuda::getCurrentCUDABlasHandle(),
            CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,weight.data_ptr(),CUDA_R_16BF,
            weight.stride(0),left.data_ptr(),CUDA_R_16BF,left.stride(0),
            &beta,out.data_ptr(),CUDA_R_16BF,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(status==CUBLAS_STATUS_SUCCESS,"KDA BF16 cuBLAS status ",status);
    };
    gemm(x,w,q);
    auto aux=c10::cuda::getStreamFromExternal(reinterpret_cast<cudaStream_t>(aux_ptr),x.get_device());
    const c10::cuda::CUDAStreamGuard aux_guard(aux);
    gemm(x,w.slice(0,6144),fab);
    gemm(fab,fb,g);
    return {q,g,fab.slice(1,128,140)};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("project", &project);
    module.def("packed", &packed);
    // A zero-element token follows the framework cache's clear/exit lifetime.
    // No input data passes through cached_cast and no cast kernel is launched.
    module.def("cache_token", [](const at::Tensor& token) {
        TORCH_CHECK(token.numel() == 0 && token.is_cuda());
        return at::autocast::cached_cast(at::autocast::get_autocast_dtype(at::kCUDA), token);
    });
}
"""


@lru_cache(maxsize=1)
def _packed_blas():
    if runtime.device.vendor_name == "hygon":
        from flaggems_vllm.runtime.backend._hygon.ops.run_kda_projection_overlap import (
            projection_host,
        )

        return projection_host()
    if runtime.device.vendor_name == "metax":
        from flaggems_vllm.runtime.backend._metax.ops.run_kda_projection_overlap import (
            autocast_cache,
        )

        return autocast_cache()
    if runtime.device.vendor_name == "thead":
        from flaggems_vllm.runtime.backend._thead.ops.run_kda_projection_overlap import (
            autocast_cache,
        )

        return autocast_cache()
    if runtime.device.vendor_name == "mthreads":
        from importlib import import_module

        # MUSA exposes cache_token directly from its Python backend.
        return import_module(
            "flaggems_vllm.runtime.backend._mthreads.ops.run_kda_projection_overlap"
        )
    from pathlib import Path

    try:
        from flaggems_vllm import _kda_hopper

        return _kda_hopper
    except ImportError:
        pass

    import nvidia
    from torch.utils.cpp_extension import CUDA_HOME, load_inline

    roots = [
        Path(base) / name
        for base in nvidia.__path__
        for name in ("cu13", "cublas", "cuda_runtime", "cuda_nvcc")
    ]
    if CUDA_HOME:
        roots.insert(0, Path(CUDA_HOME))
    # The fused host launcher is optional. cuBLAS itself has no build dependency.
    try:
        return load_inline(
            name="_fg_kda_bf16",
            cpp_sources=_KDA_HOPPER_CPP,
            no_implicit_headers=True,
            extra_cflags=[
                f"-I{root}/include" for root in roots if (root / "include").is_dir()
            ],
            extra_ldflags=[
                f"-L{root / sub}"
                for root in roots
                for sub in ("lib", "lib64")
                if (root / sub).is_dir()
            ]
            + [f"-l:libcublas.so.{torch.version.cuda.split('.')[0]}"],
        )
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None


def _semi_structured_projection(sparse, dense, *, transpose_result):
    if (
        not isinstance(sparse, torch.sparse.SparseSemiStructuredTensorCUSPARSELT)
        or sparse.dtype not in (torch.int8, torch.float16, torch.bfloat16)
        or sparse.packed is None
    ):
        raise NotImplementedError(
            "KDA 2:4 projections require INT8, FP16 or BF16 cuSPARSELt storage"
        )
    if isinstance(dense, SparseSemiStructuredTensor) or dense.layout != torch.strided:
        raise ValueError("cuSPARSELt requires one dense matrix")
    n, k = dense.shape
    tile = 16 // dense.element_size()  # cuSPARSELt dense alignment in elements
    padded_n = triton.cdiv(n, tile) * tile
    rhs = dense.T
    if n != padded_n:
        # Native pads the dense argument before transposing it for a sparse F_B.
        if transpose_result:
            padded = dense.new_zeros((padded_n, k))
            padded[:n].copy_(dense)
            rhs = padded.T
        else:
            rhs = dense.new_zeros((k, padded_n))
            rhs[:, :n].copy_(dense.T)
    elif not rhs.is_contiguous() and not dense.is_contiguous():
        # Match the native packed-transpose descriptor, including F_A's row
        # stride when it is a slice of F_A/beta. as_strided bounds the read.
        rhs = dense.as_strided((n, k), (k, 1)).T
    m = sparse.size(0)
    out = dense.new_empty((padded_n, m) if transpose_result else (m, padded_n))
    _compressed_24_mm(sparse, rhs, out, transpose_result)
    if n == padded_n:
        return out
    return out[:n] if transpose_result else out[:, :n].contiguous()


def _general_projection(x, weight):
    """Dense x @ weight.T, retaining the dtype boundary between F_A and F_B."""
    if runtime.device.vendor_name == "hygon":
        from flaggems_vllm.runtime.backend._hygon.ops.run_kda_projection_overlap import (
            general_projection,
        )

        return general_projection(x, weight)
    if runtime.device.vendor_name == "metax":
        from flaggems_vllm.runtime.backend._metax.ops.run_kda_projection_overlap import (
            general_projection,
        )

        return general_projection(x, weight)
    if runtime.device.vendor_name == "thead":
        from flaggems_vllm.runtime.backend._thead.ops.run_kda_projection_overlap import (
            general_projection,
        )

        return general_projection(x, weight)
    if runtime.device.vendor_name == "mthreads":
        from flaggems_vllm.runtime.backend._mthreads.ops.run_kda_projection_overlap import (
            general_projection,
        )

        return general_projection(x, weight)
    m, k = x.shape[-2:]
    n = weight.size(-2)
    if weight.size(-1) != k or x.dtype != weight.dtype:
        raise RuntimeError(
            "KDA projection requires matching inner dimensions and dtypes"
        )
    if x.ndim == 3:
        batch = x.size(0)
        if not batch or not m or not n or not k:
            return x.new_zeros((batch, m, n))
        if batch == 1:
            return _general_projection(x[0], weight[0]).unsqueeze(0)
        out = x.new_empty((batch, m, n))
        if x.dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
            return _blas_projection(
                x.clone() if x.is_neg() or x.is_conj() else x,
                weight.clone() if weight.is_neg() or weight.is_conj() else weight,
                out,
            )
        for i in range(batch):
            out[i].copy_(_general_projection(x[i], weight[i]))
        return out
    if isinstance(x, SparseSemiStructuredTensor):
        return _semi_structured_projection(x, weight, transpose_result=False)
    if isinstance(weight, SparseSemiStructuredTensor):
        return _semi_structured_projection(weight, x, transpose_result=True)
    sparse = x.layout != torch.strided or weight.layout != torch.strided
    if sparse:
        operand = weight if weight.layout != torch.strided else x
        if (
            operand.layout
            in (
                torch.sparse_coo,
                torch.sparse_csr,
                torch.sparse_csc,
                torch.sparse_bsr,
                torch.sparse_bsc,
            )
            and operand._nnz() == 0
        ):
            coo = operand.layout == torch.sparse_coo
            if coo and operand.sparse_dim() != 2:
                raise RuntimeError("Sparse KDA matrices require two sparse dimensions")
            if coo and operand.dtype in (
                torch.uint16,
                torch.uint32,
                torch.uint64,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
                torch.float8_e4m3fnuz,
                torch.float8_e5m2fnuz,
                torch.float8_e8m0fnu,
            ):
                raise NotImplementedError(
                    f"CUDA COO mm does not implement {operand.dtype}"
                )
            options = dict(device=x.device, dtype=x.dtype)
            if coo and operand is weight:
                return torch.zeros((n, m), **options).mT
            return torch.zeros((m, n), **options)
    if not sparse and (not m or not n or not k):
        return x.new_zeros((m, n))
    if x.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        raise NotImplementedError(
            f"CUDA matrix multiplication does not support {x.dtype}"
        )
    if sparse:
        return _sparse_projection(x, weight)
    out = x.new_empty((m, n))
    # Logical negative/conjugate views need their physical values materialized
    # before passing raw pointers to Triton or cuBLAS.
    if x.is_conj() or x.is_neg():
        x = x.clone()
    if weight.is_conj() or weight.is_neg():
        weight = weight.clone()
    return _blas_projection(x, weight, out)


_library = torch.library.Library("flaggems_vllm", "FRAGMENT")
_library.define("kda_dense_projection(Tensor x, Tensor weight) -> Tensor")
_dense_op = torch.ops.flaggems_vllm.kda_dense_projection.default


def _dense_cuda(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if runtime.device.vendor_name in ("thead", "metax", "hygon"):
        return _general_projection(x, weight)
    if (
        x.device != weight.device
        or x.ndim != weight.ndim
        or x.ndim not in (2, 3)
        or (x.ndim == 3 and x.size(0) != weight.size(0))
    ):
        raise ValueError(
            "Expected dense matrices or matching batches on one CUDA device"
        )
    if (
        x.dtype == weight.dtype == torch.bfloat16
        and x.ndim == weight.ndim == 2
        and x.stride(1) == weight.stride(1) == 1
        and x.stride(0) >= x.size(1)
        and weight.stride(0) >= weight.size(1)
        and not x.is_neg()
        and not weight.is_neg()
    ):
        launcher = _packed_blas()
        if launcher is not None:
            return launcher.project(x, weight)
    return _general_projection(x, weight)


if runtime.device.vendor_name != "mthreads":
    _library.impl("kda_dense_projection", _dense_cuda, "CUDA")


if runtime.device.vendor_name == "mthreads":
    _library.impl("kda_dense_projection", _general_projection, "PrivateUse1")

    @torch.library.impl(_library, "kda_dense_projection", "AutocastPrivateUse1")
    def _dense_musa_autocast(x, weight):
        dtype = torch.get_autocast_dtype("musa")  # allow-torch-compute
        with torch.amp.autocast("musa", enabled=False):
            if x.is_floating_point() and x.dtype not in (torch.float64, dtype):
                x = _amp_op(x, dtype)
            if weight.is_floating_point() and weight.dtype not in (
                torch.float64,
                dtype,
            ):
                weight = _amp_op(weight.mT, dtype).mT
            return _dense_op(x, weight)


@torch.library.register_fake(_dense_op)
def _dense_fake(x, weight):
    torch._check(
        x.ndim in (2, 3)
        and x.ndim == weight.ndim
        and x.dtype == weight.dtype
        and x.device == weight.device
    )
    torch._check(x.size(-1) == weight.size(-1))
    if x.ndim == 3:
        torch._check(x.size(0) == weight.size(0))
    return x.new_empty((*x.shape[:-1], weight.size(-2)))


@lru_cache(maxsize=1)
def _register_dense_sharding():
    from torch.distributed.tensor import Partial, Replicate, Shard
    from torch.distributed.tensor.experimental import register_sharding

    @register_sharding(torch.ops.flaggems_vllm.kda_dense_projection.default)
    def placements(x, weight):
        if x.ndim != 2:
            return [([Replicate()], [Replicate(), Replicate()])]
        return [
            ([Replicate()], [Replicate(), Replicate()]),
            ([Shard(0)], [Shard(0), Replicate()]),
            ([Shard(1)], [Replicate(), Shard(0)]),
            ([Partial()], [Shard(1), Shard(1)]),
            ([Partial()], [Partial(), Replicate()]),
            ([Partial()], [Replicate(), Partial()]),
        ]


def _projection(x, weight):
    if (
        x.layout == weight.layout == torch.strided
        and not isinstance(x, SparseSemiStructuredTensor)
        and not isinstance(weight, SparseSemiStructuredTensor)
    ):
        if torch.distributed.is_initialized():
            _register_dense_sharding()
        return _dense_op(x, weight)
    return _general_projection(x, weight)


@libtuner(configs=runtime.get_tuned_config("kda_tangent_add"), key=["N"])
@triton.jit
def _add_tangent_kernel(A, B, Out, N, BLOCK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < N
    a = tl.load(A + offset, valid, 0)
    b = tl.load(B + offset, valid, 0)
    tl.store(Out + offset, a + b, valid)


@torch.library.custom_op("flaggems_vllm::kda_add_tangents", mutates_args=())
def _add_tangents(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left, right = left.contiguous(), right.contiguous()
    out = torch.empty_like(left)
    if out.numel():
        # Addition works componentwise for complex projections.
        a, b, target = left, right, out
        if out.is_complex():
            a, b, target = (torch.view_as_real(t) for t in (left, right, out))
        n = target.numel()

        def grid(meta):
            return (triton.cdiv(n, meta["BLOCK"]),)

        _add_tangent_kernel[grid](a, b, target, n)
    return out


@_add_tangents.register_fake
def _add_tangents_fake(left, right):
    return left.new_empty(left.shape)


class _AddTangents(torch.autograd.Function):
    @staticmethod
    def forward(left, right):
        return _add_tangents(left, right)

    @staticmethod
    def jvp(ctx, left, right):
        if left is None:
            return right
        if right is None:
            return left
        return _apply_projection_function(_AddTangents, left, right)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def vmap(info, in_dims, left, right):
        left_dim, right_dim = in_dims
        batch = info.batch_size
        left = (
            left.expand(batch, *left.shape)
            if left_dim is None
            else left.movedim(left_dim, 0)
        )
        right = (
            right.expand(batch, *right.shape)
            if right_dim is None
            else right.movedim(right_dim, 0)
        )
        return _apply_projection_function(_AddTangents, left, right), 0

    @staticmethod
    def backward(ctx, grad):
        return grad, grad


def _conjugate_operand(t):
    if t.layout == torch.strided or not t.is_complex():
        return t.conj() if t.is_complex() else t
    # Sparse .conj() launches a physical conjugation kernel. Copy from a logical
    # conjugate of the strided values and reuse the existing index buffers.
    if t.layout == torch.sparse_coo:
        values = t._values()
        conjugated = torch.empty_like(values).copy_(values.conj())
        return torch.sparse_coo_tensor(
            t._indices(),
            conjugated,
            t.shape,
            is_coalesced=t.is_coalesced(),
            check_invariants=False,
        )
    row_compressed = t.layout in (torch.sparse_csr, torch.sparse_bsr)
    ptr = t.crow_indices() if row_compressed else t.ccol_indices()
    index = t.col_indices() if row_compressed else t.row_indices()
    values = t.values().detach() if not t.requires_grad else t.values()
    conjugated = torch.empty_like(values, memory_format=torch.contiguous_format).copy_(
        values.conj()
    )
    return torch.sparse_compressed_tensor(
        ptr, index, conjugated, t.shape, layout=t.layout, check_invariants=False
    )


class _DifferentiableProjection(torch.autograd.Function):
    """Match the autograd edge on native mm branches only."""

    @staticmethod
    def forward(x, wt):
        return _projection(x, wt.mT)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, wt = inputs
        # mm saves its right operand first, and only saves the operand
        # needed by each requested derivative. Save the actual transpose.
        ctx.save_for_backward(
            wt if ctx.needs_input_grad[0] else None,
            x if ctx.needs_input_grad[1] else None,
        )
        ctx.x_column_major = (
            x.layout == torch.strided
            and x.stride(-2) == 1
            and x.stride(-1) == x.size(-2)
        )
        ctx.w_row_major = (
            wt.layout == torch.strided
            and wt.stride(-2) == 1
            and wt.stride(-1) == wt.size(-2)
        )
        ctx.save_for_forward(*inputs)
        ctx.set_materialize_grads(False)

    @staticmethod
    def vmap(info, in_dims, x, wt):
        x_dim, weight_dim = in_dims
        batch = info.batch_size
        if weight_dim is not None:
            weight = wt.movedim(weight_dim, 0).mT
            if x_dim is None and x.ndim == 2 and x.requires_grad:
                # Native matmul folds the opposite operand for a shared input
                # that needs a gradient, then restores the output orientation.
                n, k = weight.shape[-2:]
                out = _mm_projection(weight.reshape(batch * n, k), x)
                return out.reshape(batch, n, x.size(0)).mT.contiguous(), 0

        else:
            weight = wt.mT
        x = x.expand(batch, *x.shape) if x_dim is None else x.movedim(x_dim, 0)
        prefix, m, k = x.shape[:-2], x.size(-2), x.size(-1)
        if weight_dim is None:
            # With a shared weight, native matmul folds the leading rows when
            # they are packed or a weight gradient needs that representation.
            if weight.ndim == 2 and (
                not x.numel() or weight.requires_grad or x.stride(0) == m * x.stride(1)
            ):
                rows = x.reshape(prod(prefix) * m, k)
                return (
                    _mm_projection(rows, weight).reshape(*prefix, m, weight.size(0)),
                    0,
                )
            weight = weight.expand(batch, *weight.shape)
        n = weight.size(-2)
        count = prod(prefix)
        out = _mm_projection(x.reshape(count, m, k), weight.reshape(count, n, k))
        return out.reshape(*prefix, m, n), 0

    @staticmethod
    def jvp(ctx, dx, dwt):
        x, wt = ctx.saved_tensors
        weight = wt.mT
        dw = dwt.mT if dwt is not None else None
        if dx is None:
            return _mm_projection(x, dw)
        if dw is None:
            return _mm_projection(dx, weight)
        return _apply_projection_function(
            _AddTangents, _mm_projection(dx, weight), _mm_projection(x, dw)
        )

    @staticmethod
    def backward(ctx, grad):
        wt, x = ctx.saved_tensors
        dx = dw = None
        if wt is not None:
            dx = (
                _mm_projection(_conjugate_operand(wt), grad).mT
                if ctx.x_column_major
                else _mm_projection(grad, _conjugate_operand(wt))
            )
        if x is not None:
            # The weight in the public interface is transposed before mm.
            # Preserve that last view even when the resulting gradient is packed.
            if ctx.w_row_major:
                dw = _mm_projection(grad.mT, _conjugate_operand(x).mT).mT
            else:
                dw = _mm_projection(_conjugate_operand(x).mT, grad.mT)
        return dx, dw


def _legacy_batch_level(t):
    # remove_batch_dim is a view. An absent level adds a singleton dimension,
    # while removing the final active level exposes a regular tensor.
    level = 0
    while torch._C._functorch.is_legacy_batchedtensor(t):
        level += 1
        t = torch._remove_batch_dim(t, level, 1, 0)
    return level


def _legacy_projection(x, weight):
    # autograd.grad(is_grads_batched=True) uses the legacy vmap interpreter.
    # Peel physical batch dimensions before BLAS so a shared operand gets
    # the same folded GEMM as the native mm batching rule.
    from types import SimpleNamespace

    x_level, weight_level = _legacy_batch_level(x), _legacy_batch_level(weight)
    level = max(x_level, weight_level)

    def unwrap(t, tensor_level):
        if tensor_level != level:
            return t, None
        return torch._remove_batch_dim(t, level, 1, 0), 0

    x, xd = unwrap(x, x_level)
    weight, wd = unwrap(weight, weight_level)
    batch = x.size(0) if xd is not None else weight.size(0)
    out, dim = _DifferentiableProjection.vmap(
        SimpleNamespace(batch_size=batch), (xd, wd), x, weight.mT
    )
    return torch._add_batch_dim(out, dim, level)


def _setup_dense_backward(ctx, inputs, output):
    x, weight = inputs
    ctx.save_for_backward(
        weight if ctx.needs_input_grad[0] else None,
        x if ctx.needs_input_grad[1] else None,
    )


def _dense_backward(ctx, grad):
    weight, x = ctx.saved_tensors
    dx = _dense_op(grad, weight.mH) if weight is not None else None
    dw = _dense_op(grad.mT, x.mH) if x is not None else None
    return dx, dw


torch.library.register_autograd(
    _dense_op, _dense_backward, setup_context=_setup_dense_backward
)


def _apply_projection_function(function, left, right):
    # Lower one transform at a time. Calling Function.apply across a lower
    # Functionalize layer would invoke its unsupported custom_function_call rule.
    from torch._C._functorch import TransformType, _unwrap_for_grad, _wrap_for_grad
    from torch._functorch.utils import enable_single_level_autograd_function
    from torch._subclasses.functional_tensor import FunctorchFunctionalizeAPI

    ft = torch._C._functorch
    if not torch._C._are_functorch_transforms_active() or not any(
        layer.key() == TransformType.Functionalize
        for layer in ft.get_interpreter_stack()
    ):
        return function.apply(left, right)
    from torch._functorch.pyfunctorch import retrieve_current_functorch_interpreter

    interpreter = retrieve_current_functorch_interpreter()
    level = interpreter.level()
    if interpreter.key() == TransformType.Functionalize:
        api = FunctorchFunctionalizeAPI(interpreter)
        args = api.unwrap_tensors((left, right))
        with api.redispatch_to_next():
            out = _apply_projection_function(function, *args)
        return api.wrap_tensors((out,))[0]
    if interpreter.key() == TransformType.Vmap:
        from torch._C._functorch import _add_batch_dim, _unwrap_batched
        from torch._functorch.autograd_function import VmapInfo

        (left, xd), (right, wd) = (_unwrap_batched(t, level) for t in (left, right))
        with interpreter.lower():
            out, dim = function.vmap(
                VmapInfo(interpreter.batch_size(), interpreter.randomness()),
                (xd, wd),
                left,
                right,
            )
        return _add_batch_dim(out, dim, level)

    class ProjectionLevel(torch.autograd.function._SingleLevelFunction):
        setup_context = staticmethod(function.setup_context)
        backward = staticmethod(function.backward)
        jvp = staticmethod(function.jvp)

        @staticmethod
        def forward(left, right):
            left, right = (_unwrap_for_grad(t, level) for t in (left, right))
            with torch.set_grad_enabled(True), forward_ad._set_fwd_grad_enabled(
                True
            ), interpreter.lower():
                out = _apply_projection_function(function, left, right)
            return _wrap_for_grad(out, level)

    with enable_single_level_autograd_function():
        return ProjectionLevel.apply(left, right)


def _mm_projection(x, weight):
    if (
        torch.compiler.is_compiling()
        and x.layout == weight.layout == torch.strided
        and not (
            isinstance(x, SparseSemiStructuredTensor)
            or isinstance(weight, SparseSemiStructuredTensor)
        )
    ):
        return _projection(x, weight)
    ft = torch._C._functorch
    if ft.is_legacy_batchedtensor(x) or ft.is_legacy_batchedtensor(weight):
        return _legacy_projection(x, weight)
    if (
        torch._C._are_functorch_transforms_active()
        or forward_ad._current_level >= 0
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    ):
        return _apply_projection_function(_DifferentiableProjection, x, weight.mT)
    return _projection(x, weight)


def _record_projection_stream(tensor):
    if torch.compiler.is_compiling():
        _record_caller_stream(tensor)
        return
    # Register the use on the underlying allocation, including all batches.
    transforms = torch._C._functorch
    while transforms.is_functorch_wrapped_tensor(tensor):
        tensor = transforms.get_unwrapped(tensor)
    from torch.distributed.tensor import DTensor

    if isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    _record_caller_stream(tensor)


@torch.library.custom_op("flaggems_vllm::kda_record_caller_stream", mutates_args=())
def _record_caller_stream(tensor: torch.Tensor) -> None:
    tensor.record_stream(torch.cuda.current_stream(tensor.device))


if runtime.device.vendor_name == "mthreads":

    @_record_caller_stream.register_kernel("musa")
    def _record_musa_caller_stream(tensor: torch.Tensor) -> None:
        tensor.record_stream(torch.musa.current_stream(tensor.device))


@_record_caller_stream.register_fake
def _record_caller_stream_fake(tensor):
    return None


# Mark the stream recording as effectful so FX retains it during graph cleanup.
torch.fx.node.has_side_effect(_record_caller_stream._opoverload)  # allow-torch-compute


_autocast_lock = RLock()


@lru_cache(maxsize=None)
def _autocast_token(device):
    return torch.empty(0, device=device, dtype=torch.float32, requires_grad=True)


def _amp_copy(t, dtype):
    if (
        type(t) in (torch.Tensor, torch.nn.Parameter)
        and t.layout == torch.strided
        and t.dtype == torch.float32
        and t.requires_grad
        and t.is_leaf
        and not t._is_view()
        and torch.is_autocast_cache_enabled()  # allow-torch-compute: read the autocast cache flag
        and not torch.is_inference_mode_enabled()  # allow-torch-compute: read the inference-mode flag
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._is_cached_tensor(t)
    ):
        launcher = _packed_blas()
        if launcher is not None:
            with _autocast_lock:
                token = launcher.cache_token(_autocast_token(t.device))
                if not hasattr(token, "_kda_casts"):
                    token._kda_casts = {}
                key = t._cdata
                if t.device.type == "musa":
                    stream = torch.musa.current_stream(t.device)
                else:
                    stream = torch.cuda.current_stream(t.device)
                if key not in token._kda_casts:
                    with torch.set_grad_enabled(True):
                        converted = torch.empty_like(t, dtype=dtype).copy_(t)
                    ready = stream.record_event()
                    token._kda_casts[key] = (t, converted, stream, ready)
                _, converted, producer, ready = token._kda_casts[key]
                if producer != stream:
                    stream.wait_event(ready)
                    converted.record_stream(stream)
                return converted
    return torch.empty_like(t, dtype=dtype).copy_(t)


_library.define("kda_amp_copy(Tensor x, ScalarType dtype) -> Tensor")
_amp_op = torch.ops.flaggems_vllm.kda_amp_copy.default
if runtime.device.vendor_name == "mthreads":
    _library.impl("kda_amp_copy", _amp_copy, "PrivateUse1")
else:
    _library.impl("kda_amp_copy", _amp_copy, "CUDA")


@torch.library.register_fake(_amp_op)
def _amp_fake(x, dtype):
    return torch.empty_like(x, dtype=dtype)


def _amp_setup(ctx, inputs, output):
    ctx.input_dtype = inputs[0].dtype


def _amp_backward(ctx, grad):
    return torch.empty_like(grad, dtype=ctx.input_dtype).copy_(grad), None


torch.library.register_autograd(_amp_op, _amp_backward, setup_context=_amp_setup)


def _autocast_operand(t, dtype):
    if not t.is_floating_point() or t.dtype in (torch.float64, dtype):
        return t
    # Cache membership and the lifetime of an AMP region are runtime state.
    # Capture the operation, so replay observes that state on every invocation.
    if (
        torch.compiler.is_compiling()
        and t.layout == torch.strided
        and t.dtype == torch.float32
    ):
        return _amp_op(t, dtype)
    return _amp_copy(t, dtype)


@lru_cache(maxsize=1)
def _skinny_kernels():
    # Use the underlying CuTe and CUDA primitives for their exact BF16
    # accumulation order. The public projection and its stream fork stay local.
    from vllm import _custom_ops
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
        SkinnyGemmConfig,
        shape_dynamic_skinny_gemm,
    )
    from vllm.models.kimi_k3.nvidia.ops.cute_dsl.kda_skinny_gemm import kda_skinny_gemm

    q_configs = {
        1: SkinnyGemmConfig(1, 64, 4, 2, 8),
        2: SkinnyGemmConfig(2, 64, 3, 2, 8),
    }
    return (
        shape_dynamic_skinny_gemm,
        q_configs,
        SkinnyGemmConfig(1, 224, 1, 2, 8),
        kda_skinny_gemm,
        _custom_ops.dsv3_fused_a_gemm,
    )


@lru_cache(maxsize=None)
def _gate_launchers(device_index, m):
    gates = _skinny_kernels()[3]
    gates._compile_n(m)
    gates._compile_k(m)
    return gates._compiled_n[device_index, m], gates._compiled_k[device_index, m]


@lru_cache(maxsize=None)
def _skinny_launcher(device_index, config):
    skinny = _skinny_kernels()[0]
    key = (torch.bfloat16, config, False)
    if key not in skinny._compiled:
        skinny._compile(*key)
    return skinny._compiled[key]


@contextmanager
def _gate_stream(aux, start, done):
    if aux is None:
        yield
        return
    try:
        with torch.cuda.stream(aux):
            start.wait()
            try:
                yield
            finally:
                done.record()
    finally:
        done.wait()


def _packed_decode(x, w, fb, aux, start, done):
    # All outputs are allocated on the caller stream. Joining before return
    # also orders the allocator's next use of those buffers.
    m = x.size(0)
    blas = _packed_blas() if m > 2 else None
    if m > 14 and blas is None:
        if aux is not None:
            start.record()
        q = _general_projection(x, w[:6144])
        with _gate_stream(aux, start, done):
            fab = _general_projection(x, w[6144:])
            g = _general_projection(fab[:, :128], fb)
        if aux is not None:
            for tensor in (fab, g):
                tensor.record_stream(torch.cuda.current_stream())
        return q, g, fab[:, 128:140]
    if m > 14:
        if aux is None:
            return blas.packed(x, w, fb, torch.cuda.current_stream().cuda_stream)
        start.record()
        start.wait(aux)
        try:
            return blas.packed(x, w, fb, aux.cuda_stream)
        finally:
            done.record(aux)
            done.wait()

    if m <= 2:
        from cuda.bindings.driver import CUstream

        _, configs, fab_config, _, fused_a = _skinny_kernels()
        run_q = _skinny_launcher(x.device.index, configs[m])
        if m == 1:
            run_fab = _skinny_launcher(x.device.index, fab_config)
    if m != 1:
        run_n, run_k = _gate_launchers(x.device.index, m)
    g = x.new_empty((m, 1536))
    fab = x.new_empty((m, 140 if m == 1 else 144))
    if aux is not None:
        start.record()
    if m <= 2:
        caller = torch.cuda.current_stream()
        q = x.new_empty((m, 6144))
        run_q(x, w[:6144], q, q, CUstream(caller.cuda_stream))
    else:
        q = (blas.project if blas is not None else _general_projection)(x, w[:6144])
    with _gate_stream(aux, start, done):
        if m == 1:
            stream = caller if aux is None else aux
            run_fab(x, w[6144:6284], fab, fab, CUstream(stream.cuda_stream))
            fa, beta = fab.split((128, 12), -1)
            fused_a(g, fa.as_strided((1, 128), (128, 1)), fb.t(), enable_pdl=True)
        else:
            run_n(x, w[6144:], fab)
            run_k(fab[:, :128], fb, g)
            beta = fab[:, 128:140]
    return q, g, beta


def run_kda_projection_overlap(
    hidden_states: torch.Tensor,
    packed_weight: torch.Tensor,
    f_b_weight: torch.Tensor,
    aux_stream: torch.cuda.Stream | None,
    events: tuple[torch.cuda.Event, torch.cuda.Event],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (QKVG, F_B(F_A), beta) for the vLLM 0.32 eager KDA projection.

    Runs eagerly. The supplied events order the gate projections on the
    auxiliary stream with the caller's current stream.
    """
    device = hidden_states.device
    if runtime.device.vendor_name == "hygon":
        from flaggems_vllm.runtime.backend._hygon.ops.run_kda_projection_overlap import (
            run_kda_projection_overlap as hygon_projection,
        )

        return hygon_projection(
            hidden_states, packed_weight, f_b_weight, aux_stream, events
        )
    if runtime.device.vendor_name == "metax":
        from flaggems_vllm.runtime.backend._metax.ops.run_kda_projection_overlap import (
            run_kda_projection_overlap as metax_projection,
        )

        return metax_projection(
            hidden_states, packed_weight, f_b_weight, aux_stream, events
        )
    if runtime.device.vendor_name == "thead":
        from flaggems_vllm.runtime.backend._thead.ops.run_kda_projection_overlap import (
            run_kda_projection_overlap as ppu_projection,
        )

        return ppu_projection(
            hidden_states, packed_weight, f_b_weight, aux_stream, events
        )
    if runtime.device.vendor_name == "mthreads":
        from flaggems_vllm.runtime.backend._mthreads.ops.run_kda_projection_overlap import (
            run_kda_projection_overlap as musa_projection,
        )

        return musa_projection(
            hidden_states, packed_weight, f_b_weight, aux_stream, events
        )
    if (
        runtime.device.vendor_name != "nvidia"
        or device.type != "cuda"
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        raise NotImplementedError("KDA projection overlap requires NVIDIA SM90")
    if hidden_states.ndim != 2 or packed_weight.ndim != 2 or f_b_weight.ndim != 2:
        raise ValueError("KDA projection expects three matrices")
    if packed_weight.device != device or f_b_weight.device != device:
        raise ValueError("KDA projection inputs must share a device")
    if (
        aux_stream is not None
        and not torch.compiler.is_compiling()
        and aux_stream.device != device
    ):
        raise ValueError("aux_stream must belong to the input device")
    start, done = events[0], events[1]
    m = hidden_states.size(0)
    if m == 0:
        raise ValueError("skinny-N requires a positive token count")
    if (
        hidden_states.dtype == packed_weight.dtype == f_b_weight.dtype == torch.bfloat16
        and not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._len_torch_dispatch_stack()
        and forward_ad._current_level < 0
        and not torch.is_autocast_enabled("cuda")  # allow-torch-compute
        and not (
            torch.is_grad_enabled()
            and any(t.requires_grad for t in (hidden_states, packed_weight, f_b_weight))
        )
        and (
            aux_stream is None
            or (type(start) is torch.cuda.Event and type(done) is torch.cuda.Event)
        )
        and hidden_states.size(1) == 7168
        and packed_weight.shape == (6288, 7168)
        and f_b_weight.shape == (1536, 128)
        and all(
            type(t) is torch.Tensor
            and t.layout == torch.strided
            and t.is_contiguous()
            and not t.is_neg()
            and t.data_ptr() % 32 == 0
            for t in (hidden_states, packed_weight, f_b_weight)
        )
        and hidden_states.stride(0) % 8 == 0
    ):
        with (
            torch.cuda.device(device)
            if torch.cuda.current_device() != device.index
            else nullcontext()
        ):
            return _packed_decode(
                hidden_states, packed_weight, f_b_weight, aux_stream, start, done
            )
    if packed_weight.layout != torch.strided or isinstance(
        packed_weight, SparseSemiStructuredTensor
    ):
        raise RuntimeError("KDA packed weights must support row slicing")
    if m <= 14:
        skinny, configs, fab_config, gates, fused_a = _skinny_kernels()
        if isinstance(hidden_states, SparseSemiStructuredTensor) or isinstance(
            f_b_weight, SparseSemiStructuredTensor
        ):
            raise ValueError("Small-M KDA kernels require dense BF16 storage")

    def project(x, w):
        if torch.is_autocast_enabled("cuda"):  # allow-torch-compute
            dtype = torch.get_autocast_dtype("cuda")  # allow-torch-compute
            # Native autocast sees the transposed right operand, which is a
            # view and therefore ineligible for the leaf-weight cache.
            x, w = _autocast_operand(x, dtype), _autocast_operand(w.mT, dtype).mT
        return _mm_projection(x, w)

    with (
        torch.cuda.device(device)
        if torch.cuda.current_device() != device.index
        else nullcontext()
    ):
        if aux_stream is not None:
            start.record()
        q_weight = packed_weight[:6144]
        qkvg = (
            skinny(hidden_states, q_weight, configs[m])
            if m <= 2
            else project(hidden_states, q_weight)
        )
        with _gate_stream(aux_stream, start, done):
            if m == 1:
                fab = skinny(hidden_states, packed_weight[6144:6284], fab_config)
                fa, beta = fab.split((128, 12), -1)
                g1 = hidden_states.new_empty((1, 1536))
                fused_a(
                    g1,
                    fa.as_strided((1, 128), (128, 1)),
                    f_b_weight.t(),
                    enable_pdl=True,
                )
            else:
                gate_weight = packed_weight[6144:]
                fab = (
                    gates.run_n(hidden_states, gate_weight)
                    if m <= 14
                    else project(hidden_states, gate_weight)
                )
                beta = fab[:, 128:140]
                g1 = (
                    gates.run_k(fab, f_b_weight)
                    if m <= 14
                    else project(fab[:, :128], f_b_weight)
                )
        if aux_stream is not None:
            for t in (fab, g1):
                _record_projection_stream(t)
                if (
                    forward_ad._current_level >= 0
                    and not torch._C._functorch.is_batchedtensor(t)
                ):
                    tangent = forward_ad.unpack_dual(t).tangent
                    if tangent is not None:
                        _record_projection_stream(tangent)
        return qkvg, g1, beta
