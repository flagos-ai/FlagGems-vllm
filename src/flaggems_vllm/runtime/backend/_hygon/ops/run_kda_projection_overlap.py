# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Kimi-K3 TP8 projections on Hygon DTK, using hipBLAS and Triton."""

from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.sparse import SparseSemiStructuredTensor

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
def _decode_partial(X, W, P, M: tl.constexpr, N: tl.constexpr, BN: tl.constexpr):
    tile, part = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, 16)
    cols = tile * BN + tl.arange(0, BN)
    acc = _fp32_tile(X, W, rows, cols, part, 0, M, N, BN)
    tl.store(
        P + (part * M + rows[:, None]) * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _packed_partial(X, W, P, M: tl.constexpr, FS: tl.constexpr):
    tile, part = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, 16)
    cols = tile * 64 + tl.arange(0, 64)
    n: tl.constexpr = 6144 + FS
    if M > 2 and tile < 96:
        # The dense Q branch benefits from wider contiguous K transactions.
        acc = tl.full((16, 64), 0, tl.float32)
        if part < 7:
            k = part * 1024 + tl.arange(0, 128)
            for block in range(8):
                kk = k + 128 * block
                a = tl.load(
                    X + rows[:, None] * 7168 + kk[None, :], rows[:, None] < M, 0
                )
                b = tl.load(W + cols[:, None] * 7168 + kk[None, :])
                acc = tl.dot(a, tl.trans(b), acc)
    else:
        shift = tl.where(tile < 96, (tile % 8) * 2, 0)
        acc = _fp32_tile(X, W, rows, cols, part, shift, M, n, 64)
    tl.store(
        P + (part * M + rows[:, None]) * n + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < n),
    )


@triton.jit
def _wide_gate_partial(X, W, P, M: tl.constexpr):
    # Four K partitions expose enough work for the narrow 144-column gate.
    rows = tl.program_id(1) * 32 + tl.arange(0, 32)
    cols = tl.program_id(0) * 16 + tl.arange(0, 16)
    part = tl.program_id(2)
    kk = part * 1792 + tl.arange(0, 128)
    a = X + rows[:, None] * 7168 + kk[None, :]
    b = W + cols[:, None] * 7168 + kk[None, :]
    acc = tl.full((32, 16), 0, tl.float32)
    for _ in range(14):
        acc = tl.dot(tl.load(a, rows[:, None] < M, 0), tl.trans(tl.load(b)), acc)
        a += 128
        b += 128
    tl.store(
        P + (part * M + rows[:, None]) * 144 + cols[None, :], acc, rows[:, None] < M
    )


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
    NEG_FB: tl.constexpr,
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
    if NEG_FB:
        b = -b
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
    _gate_tile(
        P, FB, G, FA, tl.program_id(0), tl.program_id(1), M, FS, FS, PARTS, False
    )


@triton.jit
def _packed_finish(
    P, FB, Q, G, FA, M: tl.constexpr, FS: tl.constexpr, NEG_FB: tl.constexpr
):
    tile = tl.program_id(0)
    n: tl.constexpr = 6144 + FS
    if tile < M * 24:
        i = tile * 256 + tl.arange(0, 256)
        j = (i // 6144) * n + i % 6144
        q = tl.load(P + j)
        for part in tl.static_range(1, 8):
            q += tl.load(P + part * M * n + j)
        tl.store(Q + i, q)
    else:
        _gate_tile(P + 6144, FB, G, FA, 0, tile - M * 24, M, FS, n, 8, NEG_FB)


@lru_cache(maxsize=256)
def _decode_launchers(device, m, neg_fb):
    # Cache programs only. Each launch uses the current tensors and stream.
    bf, fp = torch.bfloat16, torch.float32
    fs = 140 if m == 1 else 144

    def prepare(kernel, types, constants, grid, warps=4):
        program = kernel.warmup(
            *types, *constants, grid=grid, num_warps=warps, num_stages=1
        )
        program._init_handles()
        return projection_host().Program(program, grid)

    if m <= 6:
        # The packed grid covers 96 Q tiles and three F_A/beta tiles.
        packed = prepare(_packed_partial, (bf, bf, fp), (m, fs), (99, 8, 1), warps=2)
        finish = prepare(
            _packed_finish, (fp, bf, bf, bf, bf), (m, fs, neg_fb), (m * 24 + 48, 1, 1)
        )
        return packed, finish
    fa = None
    if m <= 14:
        fa = prepare(_decode_partial, (bf, bf, fp), (m, fs, 16), (9, 8, 1), warps=2)
    elif m >= 64:
        fa = prepare(
            _wide_gate_partial, (bf, bf, fp), (m,), (9, triton.cdiv(m, 32), 4), warps=2
        )
    parts = 8 if m <= 14 else 4 if m >= 64 else 1
    gate = prepare(
        _decode_gate_finish,
        (fp if parts > 1 else bf, bf, bf, bf),
        (m, fs, parts),
        (triton.cdiv(m, 16), 48, 1),
    )
    return fa, gate


_PROJECTION_HOST_CPP = r"""
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FlagOS Contributors
#include <ATen/autocast_mode.h>
#include <ATen/Context.h>
#include <ATen/hip/EmptyTensor.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/csrc/cuda/Event.h>
#include <torch/csrc/cuda/Stream.h>
#include <ATen/core/Tensor.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <rocblas/rocblas.h>
#include <torch/csrc/utils/pybind.h>

#include <array>
#include <memory>
#include <string_view>

namespace {

void check(hipblasStatus_t status) {
    TORCH_CHECK(status == HIPBLAS_STATUS_SUCCESS, "KDA hipBLAS status ", int(status));
}

template <typename T, auto Create, auto Destroy, typename... Args>
auto descriptor(Args... args) {
    T handle = nullptr;
    check(Create(&handle, args...));
    return std::unique_ptr<std::remove_pointer_t<T>, decltype(Destroy)>(handle, Destroy);
}

// The Lt preference changes the reduction order even for the same input and
// output layouts. Use DTK's heuristic with the configured workspace budget.
bool lt_gemm(const at::Tensor& a, const at::Tensor& b, at::Tensor& c,
             hipblasOperation_t ta, hipblasOperation_t tb, int lda, int ldb, int k,
             hipDataType type, const at::Tensor& workspace, hipStream_t stream) {
    auto handle = descriptor<hipblasLtHandle_t, hipblasLtCreate, hipblasLtDestroy>();
    auto op = descriptor<hipblasLtMatmulDesc_t, hipblasLtMatmulDescCreate,
                         hipblasLtMatmulDescDestroy>(HIPBLAS_COMPUTE_32F, HIP_R_32F);
    check(hipblasLtMatmulDescSetAttribute(op.get(), HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    check(hipblasLtMatmulDescSetAttribute(op.get(), HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    const int batches = c.dim() == 3 ? c.size(0) : 1;
    const int n = c.size(-1), m = c.size(-2);
    auto layout = [&](const at::Tensor& tensor, int rows, int cols, int ld) {
        auto desc = descriptor<hipblasLtMatrixLayout_t, hipblasLtMatrixLayoutCreate,
                               hipblasLtMatrixLayoutDestroy>(type, rows, cols, ld);
        if (batches > 1) {
            int64_t stride = tensor.stride(0);
            check(hipblasLtMatrixLayoutSetAttribute(desc.get(), HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                     &batches, sizeof(batches)));
            check(hipblasLtMatrixLayoutSetAttribute(desc.get(), HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                     &stride, sizeof(stride)));
        }
        return desc;
    };
    auto ad = layout(a, ta == HIPBLAS_OP_T ? k : n, ta == HIPBLAS_OP_T ? n : k, lda);
    auto bd = layout(b, tb == HIPBLAS_OP_T ? m : k, tb == HIPBLAS_OP_T ? k : m, ldb);
    auto cd = layout(c, n, m, n);
    auto pref = descriptor<hipblasLtMatmulPreference_t, hipblasLtMatmulPreferenceCreate,
                           hipblasLtMatmulPreferenceDestroy>();
    const uint64_t bytes = workspace.nbytes();
    check(hipblasLtMatmulPreferenceSetAttribute(pref.get(), HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &bytes, sizeof(bytes)));
    hipblasLtMatmulHeuristicResult_t result{};
    int count = 0;
    const auto status = hipblasLtMatmulAlgoGetHeuristic(handle.get(), op.get(), ad.get(), bd.get(),
        cd.get(), cd.get(), pref.get(), 1, &result, &count);
    if (status == HIPBLAS_STATUS_NOT_SUPPORTED) return false;
    check(status);
    if (!count) return false;
    const float one = 1, zero = 0;
    check(hipblasLtMatmul(handle.get(), op.get(), &one, a.data_ptr(), ad.get(), b.data_ptr(), bd.get(),
        &zero, c.data_ptr(), cd.get(), c.data_ptr(), cd.get(), &result.algo, workspace.data_ptr(), bytes, stream));
    return true;
}

template <typename T, auto Gemm, auto Batched>
void real_gemm(hipblasHandle_t handle, hipblasOperation_t ta, hipblasOperation_t tb,
               const at::Tensor& a, const at::Tensor& b, at::Tensor& c, int lda, int ldb, int k) {
    const int n = c.size(-1), m = c.size(-2);
    const T one = 1, zero = 0;
    if (c.dim() == 3 && c.size(0) > 1) {
        check(Batched(handle, ta, tb, n, m, k, &one, a.data_ptr<T>(), lda, a.stride(0),
                      b.data_ptr<T>(), ldb, b.stride(0), &zero, c.data_ptr<T>(), n, c.stride(0), c.size(0)));
    } else {
        check(Gemm(handle, ta, tb, n, m, k, &one, a.data_ptr<T>(), lda,
                   b.data_ptr<T>(), ldb, &zero, c.data_ptr<T>(), n));
    }
}

void project(const at::Tensor& a, const at::Tensor& b, at::Tensor c, bool trans_a, bool trans_b,
             int lda, int ldb, int k, uintptr_t handle_ptr, uintptr_t stream_ptr,
             const std::optional<at::Tensor>& workspace) {
    auto handle = reinterpret_cast<hipblasHandle_t>(handle_ptr);
    auto ta = trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    auto tb = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto dtype = c.scalar_type();
    if (dtype == at::kDouble) {
        return real_gemm<double, hipblasDgemm, hipblasDgemmStridedBatched>(handle, ta, tb, a, b, c, lda, ldb, k);
    }
    const auto type = dtype == at::kBFloat16 ? HIP_R_16BF : dtype == at::kHalf ? HIP_R_16F : HIP_R_32F;
    if (workspace && lt_gemm(a, b, c, ta, tb, lda, ldb, k, type, *workspace,
                            reinterpret_cast<hipStream_t>(stream_ptr))) return;
    if (dtype == at::kFloat) {
        return real_gemm<float, hipblasSgemm, hipblasSgemmStridedBatched>(handle, ta, tb, a, b, c, lda, ldb, k);
    }
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, "Unsupported KDA hipBLAS dtype");
    const int n = c.size(-1), m = c.size(-2);
    const float one = 1, zero = 0;
    if (c.dim() == 3 && c.size(0) > 1) {
        check(hipblasGemmStridedBatchedEx(handle, ta, tb, n, m, k, &one, a.data_ptr(), type, lda,
            a.stride(0), b.data_ptr(), type, ldb, b.stride(0), &zero, c.data_ptr(), type, n,
            c.stride(0), c.size(0), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    } else {
        check(hipblasGemmEx(handle, ta, tb, n, m, k, &one, a.data_ptr(), type, lda, b.data_ptr(),
            type, ldb, &zero, c.data_ptr(), type, n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }
}
namespace py = pybind11;

// The HCU launch ABI takes tensor pointers followed by two scratch pointers.
// These kernels have neither global nor profiling scratch. Keep the owning
// Triton program alive for the lifetime of its HIP module and function.
struct Program {
    py::object owner;
    hipFunction_t function;
    std::array<unsigned, 3> grid;
    unsigned threads, shared;
    Program(py::object program, std::array<unsigned, 3> dims)
        : owner(program), function(reinterpret_cast<hipFunction_t>(program.attr("function").cast<uintptr_t>())),
          grid(dims) {
        auto meta = program.attr("metadata");
        threads = meta.attr("num_warps").cast<unsigned>() * meta.attr("warp_size").cast<unsigned>();
        shared = meta.attr("shared").cast<unsigned>();
        TORCH_CHECK(!meta.attr("profile_scratch_size").cast<unsigned>(), "Unexpected KDA scratch");
    }
    template <typename... P>
    void launch(hipStream_t stream, P... pointers) const {
        uintptr_t scratch = 0;
        void* args[] = {static_cast<void*>(&pointers)..., &scratch, &scratch};
        C10_CUDA_CHECK(hipModuleLaunchKernel(function, grid[0], grid[1], grid[2],
                       threads, 1, 1, shared, stream, args, nullptr));
    }
};

// DTK solution indices are local to its installed Tensile library. This
// workspace-free BF16 solution was measured for the 128-token Q projection.
// On a different library or architecture let hipBLAS select its usual GEMM.
bool has_bw_gemm(int device) {
    static const bool library_matches = []() {
        char version[128]{};
        return rocblas_get_version_string(version, sizeof(version)) == rocblas_status_success &&
               std::string_view(version) == "5.2.0.2e172d3e3-dirty";
    }();
    auto arch = std::string_view(at::cuda::getDeviceProperties(device)->gcnArchName);
    return library_matches && arch.substr(0, arch.find(':')) == "gfx936";
}

// All buffers are allocated on the caller stream. Its wait on the gate event
// also orders reuse of these allocations after the auxiliary kernels.
py::object decode(const at::Tensor& x, const at::Tensor& w, const at::Tensor& fb,
                  py::object aux, py::sequence events, py::function prepare) {
    if (!x.is_cuda() || x.dim() != 2 || w.device() != x.device() || fb.device() != x.device()) return py::none();
    const auto m = x.size(0);
    if (m < 1 || m > 128 || x.size(1) != 7168 ||
        w.sizes() != at::IntArrayRef({6288, 7168}) ||
        fb.sizes() != at::IntArrayRef({1536, 128})) return py::none();
    for (auto t : {&x, &w, &fb}) {
        if (t->layout() != at::kStrided || t->scalar_type() != at::kBFloat16 ||
            !t->is_contiguous() || (m > 2 && t->is_neg()) || (at::GradMode::is_enabled() && t->requires_grad()) ||
            reinterpret_cast<uintptr_t>(t->const_data_ptr()) % 16) return py::none();
    }
    if (x.stride(0) != 7168 ||
        at::globalContext().blasPreferredBackend() == at::BlasBackend::Cublaslt ||
        at::globalContext().allowTF32CuBLAS()) return py::none();
    const c10::cuda::CUDAGuard guard(x.device());
    // The native skinny reads physical BF16 storage. Only the single-token
    // F_B projection observes its logical negative bit.
    auto kernels = prepare(x.get_device(), m, m == 1 && fb.is_neg()).cast<py::tuple>();
    const int fs = m == 1 ? 140 : 144;
    auto alloc = [&](int rows, int cols, at::ScalarType dtype) {
        return at::Tensor(at::detail::empty_cuda({rows, cols}, dtype, x.device(), c10::MemoryFormat::Contiguous));
    };
    auto raw = [](const at::Tensor& t){ return reinterpret_cast<uintptr_t>(t.const_data_ptr()); };
    const auto caller = c10::cuda::getCurrentCUDAStream(x.get_device());
    const auto gate = aux.is_none() ? caller : reinterpret_cast<THCPStream*>(aux.ptr())->cuda_stream;
    if (gate.device_index() != x.get_device()) return py::none();
    const auto gate_weights = raw(w) + 2LL * 6144 * 7168;
    auto gemm = [&](int n, uintptr_t weight, at::Tensor& out) {
        const float one = 1.f, zero = 0.f;
        auto handle = at::cuda::getCurrentCUDABlasHandle();
        if (m == 128 && n == 6144 && has_bw_gemm(x.get_device())) {
            constexpr int solution = 21207;
            auto status = rocblas_gemm_ex(reinterpret_cast<rocblas_handle>(handle),
                rocblas_operation_transpose, rocblas_operation_none, n, m, 7168,
                &one, reinterpret_cast<void*>(weight), rocblas_datatype_bf16_r, 7168,
                x.const_data_ptr(), rocblas_datatype_bf16_r, 7168, &zero,
                out.data_ptr(), rocblas_datatype_bf16_r, n, out.data_ptr(), rocblas_datatype_bf16_r, n,
                rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, solution, 0);
            if (status == rocblas_status_success) return;
            TORCH_CHECK(status == rocblas_status_not_implemented || status == rocblas_status_invalid_value,
                        "KDA rocBLAS GEMM status ", int(status));
        }
        check(hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
            n, m, 7168, &one, reinterpret_cast<void*>(weight), HIP_R_16BF, 7168,
            x.const_data_ptr(), HIP_R_16BF, 7168, &zero, out.data_ptr(), HIP_R_16BF, n,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    };
    at::cuda::CUDAEvent *start = nullptr, *done = nullptr;
    const bool capture = !aux.is_none() && caller.is_capturing();
    if (!aux.is_none()) {
        start = &reinterpret_cast<THCPEvent*>(events[0].ptr())->cuda_event;
        done = &reinterpret_cast<THCPEvent*>(events[1].ptr())->cuda_event;
        start->record(caller);
    }
    auto q = alloc(m, 6144, at::kBFloat16);
    if (m > 6 && m < 64) gemm(6144, raw(w), q);
    auto fa = alloc(m, fs, at::kBFloat16), g = alloc(m, 1536, at::kBFloat16);
    const int parts = m <= 14 ? 8 : (m >= 64 ? 4 : 1);
    auto fp = parts > 1 ? alloc(m * parts, m <= 6 ? 6144 + fs : fs, at::kFloat) : fa;
    // Completed events already satisfy the dependency. Always enqueue the
    // dependency during capture so subsequent graph replays keep the edge.
    if (start && (capture || !start->query())) start->block(gate);
    auto join = [&]() {
        if (done && (capture || !done->query())) done->block(caller);
    };
    try {
        if (m <= 6) {
            kernels[0].cast<const Program&>().launch(gate.stream(), raw(x), raw(w), raw(fp));
            kernels[1].cast<const Program&>().launch(gate.stream(), raw(fp), raw(fb), raw(q), raw(g), raw(fa));
        } else {
            if (parts > 1) {
                kernels[0].cast<const Program&>().launch(gate.stream(), raw(x), gate_weights, raw(fp));
            } else {
                c10::cuda::CUDAStreamGuard guard(gate);
                gemm(fs, gate_weights, fa);
            }
            kernels[1].cast<const Program&>().launch(gate.stream(), raw(fp), raw(fb), raw(g), raw(fa));
        }
    } catch (...) {
        if (done) done->record(gate);
        join();
        throw;
    }
    if (done) done->record(gate);
    // At larger M, submit the gate first to overlap its two short kernels
    // with the host setup and execution of the wide Q projection.
    try {
        if (m >= 64) gemm(6144, raw(w), q);
    } catch (...) { join(); throw; }
    join();
    return py::make_tuple(q, g, fa.as_strided({m, 12}, {fs, 1}, 128));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Program>(m, "Program").def(py::init<py::object, std::array<unsigned, 3>>());
    m.def("project", &project);
    m.def("decode", &decode);
    m.def("cache_token", [](const at::Tensor& t) {
        TORCH_CHECK(t.numel() == 0 && t.is_cuda());
        return at::autocast::cached_cast(at::autocast::get_autocast_dtype(at::kCUDA), t);
    });
}
"""


@lru_cache(maxsize=1)
def projection_host():
    from torch.utils.cpp_extension import ROCM_HOME, load_inline

    if ROCM_HOME is None:
        raise RuntimeError("Building the Hygon KDA launcher requires the DTK SDK")
    sdk = Path(ROCM_HOME)
    return load_inline(
        name="_fg_kda_hygon_projection",
        cpp_sources=_PROJECTION_HOST_CPP,
        no_implicit_headers=True,
        extra_include_paths=[str(sdk / "include")],
        extra_cflags=["-O2", "-D__HIP_PLATFORM_AMD__"],
        extra_ldflags=[
            f"-L{sdk / 'lib'}",
            "-lhipblas",
            "-lhipblaslt",
            "-lrocblas",
            "-ltorch_hip",
            "-lc10_hip",
            "-lamdhip64",
        ],
        with_cuda=False,
    )


def _real_projection(x, weight):
    from flaggems_vllm.ops.run_kda_projection_overlap import _blas_operand

    x = x.clone() if x.is_neg() else x
    weight = weight.clone() if weight.is_neg() else weight
    out = x.new_empty((*x.shape[:-1], weight.size(-2)))
    a, ta, lda = _blas_operand(weight, transpose=False)
    b, tb, ldb = _blas_operand(x, transpose=True)
    workspace = None
    if (
        x.dtype != torch.float64
        and torch.backends.cuda.preferred_blas_library()  # allow-torch-compute
        == torch._C._BlasBackend.Cublaslt
    ):
        # Query the configured hipBLASLt workspace budget in bytes.
        size = torch.backends.cuda.cublaslt_workspace_size()  # allow-torch-compute
        workspace = x.new_empty((size,), dtype=torch.uint8)
    projection_host().project(
        a,
        b,
        out,
        ta,
        tb,
        lda,
        ldb,
        x.size(-1),
        torch.cuda.current_blas_handle(),
        torch.cuda.current_stream(x.device).cuda_stream,
        workspace,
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
    if (
        not torch.compiler.is_compiling()
        and type(x) is type(weight) is type(fb) is torch.Tensor
        and x.dtype == torch.bfloat16
        and not torch.jit.is_tracing()
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._len_torch_dispatch_stack()
        and torch.autograd.forward_ad._current_level < 0
        and not torch.is_autocast_enabled("cuda")  # allow-torch-compute
        and type(events) in (tuple, list)
        and len(events) == 2
        and (
            aux_stream is None
            or (
                type(aux_stream) is torch.cuda.Stream
                and type(events[0]) is torch.cuda.Event
                and type(events[1]) is torch.cuda.Event
            )
        )
    ):
        result = projection_host().decode(
            x, weight, fb, aux_stream, events, _decode_launchers
        )
        if result is not None:
            return result
    if x.device.type != "cuda":
        raise NotImplementedError("KDA projection requires a Hygon device")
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
    if (
        not torch.compiler.is_compiling()
        and torch.cuda.current_device() != x.device.index
    ):
        guard = torch.cuda.device(x.device)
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
