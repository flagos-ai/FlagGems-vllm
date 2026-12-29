# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""The same KDA cases on H100, T-Head, MThreads, MetaX, Hygon and Ascend.

H100 uses native vLLM 0.32. The other platforms use a test-only PyTorch composition;
the candidate always remains the public flaggems_vllm operator. Backend gaps
must fail these cases, rather than reducing the matrix or relaxing assertions.
"""

import pytest
import torch
from torch.sparse import SparseSemiStructuredTensor

import flaggems_vllm as gems
from baseline import run_kda_projection_overlap as workload
from tests import conftest as cfg

pytestmark = [
    pytest.mark.skipif(
        gems.vendor_name
        not in (
            "nvidia",
            "thead",
            "mthreads",
            "metax",
            "hygon",
            "ascend",
            "enflame",
        )
        or not gems.runtime.torch_device_fn.is_available()
        or (
            gems.vendor_name == "nvidia"
            and torch.cuda.get_device_capability() != (9, 0)
        ),
        reason="NVIDIA SM90, T-Head PPU, MThreads MUSA, MetaX, Hygon or Ascend required",
    ),
]


IS_MUSA = gems.vendor_name == "mthreads"
IS_ASCEND = gems.vendor_name == "ascend"
DEVICE = gems.device
DEVICE_FN = gems.runtime.torch_device_fn


def _inputs(m):
    if DEVICE == "cuda":
        return workload.inputs(m)
    options = {"device": DEVICE, "dtype": torch.bfloat16}
    return (
        torch.randn((m, 7168), **options),
        torch.randn((6288, 7168), **options),
        torch.randn((1536, 128), **options),
        DEVICE_FN.Stream(),
        (DEVICE_FN.Event(), DEVICE_FN.Event()),
    )


def _randn_matrix(shape, dtype, *, requires_grad=False):
    # 910B supports complex storage, but its normal_ kernel only accepts reals.
    if IS_ASCEND and dtype.is_complex:
        return torch.randn(shape, dtype=dtype).to(DEVICE).requires_grad_(requires_grad)
    return torch.randn(shape, device=DEVICE, dtype=dtype, requires_grad=requires_grad)


def _ones(shape, dtype):
    if IS_ASCEND and dtype.is_complex:
        return torch.ones(shape, dtype=dtype).to(DEVICE)
    return torch.ones(shape, device=DEVICE, dtype=dtype)


def _assert_close(actual, expected, **kwargs):
    # aclnnIsClose excludes complex inputs. Keep the device/stride checks on
    # the original results, and compare the same complex values and tolerances.
    if IS_ASCEND and isinstance(actual, tuple):
        for a, b in zip(actual, expected, strict=True):
            _assert_close(a, b, **kwargs)
        return
    if IS_ASCEND and (actual.is_complex() or actual.dtype == torch.float64):
        assert actual.device == expected.device
        if kwargs.get("check_stride"):
            assert actual.stride() == expected.stride()
        actual, expected = actual.cpu(), expected.cpu()
    torch.testing.assert_close(actual, expected, **kwargs)


# Test-only PyTorch oracle. It is deliberately kept with the shared cases:
# production code and benchmarks must never call it. Small-M raw BF16 reads,
# detached outputs, F_A rounding and beta views follow the vLLM 0.32 contract.
# Sparse reference arithmetic runs on CPU; compressed 2:4 cases retain their
# original inputs and use PyTorch mm without substituting dense candidates.
_THEAD_DENSE_DTYPES = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)


def _thead_physical_bf16(tensor):
    # detach also removes forward-AD tangents, as the native raw-pointer kernels
    # do. Toggling the negative view bit exposes storage without negating data.
    tensor = tensor.detach()
    return torch._neg_view(tensor) if tensor.is_neg() else tensor


def _thead_check_skinny(x, weight):
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.layout != torch.strided
        or weight.layout != torch.strided
        or isinstance(x, SparseSemiStructuredTensor)
        or isinstance(weight, SparseSemiStructuredTensor)
        or x.size(1) != weight.size(1)
        or x.stride(1) != 1
        or weight.stride(1) != 1
        or x.stride(0) % 8
        or weight.stride(0) % 8
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
    ):
        raise ValueError("Small-M KDA kernels require aligned dense BF16 storage")


def _thead_skinny(x, weight):
    _thead_check_skinny(x, weight)
    with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
        return torch.mm(
            _thead_physical_bf16(x).float(), _thead_physical_bf16(weight).float().mT
        ).bfloat16()


def _thead_sparse_projection(x, weight):
    right = weight.layout != torch.strided
    sparse, dense = (weight, x) if right else (x, weight)
    m, n = x.size(0), weight.size(0)
    if sparse._nnz() == 0:
        out = torch.zeros(
            (n, m) if right and sparse.layout == torch.sparse_coo else (m, n),
            dtype=x.dtype,
            device="cpu" if IS_ASCEND else x.device,
        ).to(x.device)
        return out.mT if right and sparse.layout == torch.sparse_coo else out

    host_sparse, host_dense = sparse.cpu(), dense.cpu()
    if host_sparse.layout == torch.sparse_coo:
        # Preserve input order when merging duplicate coordinates. Framework
        # coalesce may reorder equal entries, changing cancellation results.
        matrix = torch.zeros(host_sparse.shape, dtype=host_sparse.dtype)
        for coordinate, value in zip(host_sparse._indices().T, host_sparse._values()):
            row, col = coordinate.tolist()
            matrix[row, col] = matrix[row, col] + value
    elif host_sparse.layout == torch.sparse_bsr and dense.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        values = host_sparse.values().float()
        pointers, indices = host_sparse.crow_indices(), host_sparse.col_indices()
        br, bc = values.shape[1:]
        matrix = torch.zeros((sparse.size(0), dense.size(0)), dtype=torch.float32)
        for row in range(pointers.numel() - 1):
            for entry in range(int(pointers[row]), int(pointers[row + 1])):
                block = torch.zeros((br, dense.size(0)), dtype=torch.float32)
                for k in range(bc):
                    column = int(indices[entry]) * bc + k
                    block = (
                        block.double()
                        + values[entry, :, k, None].double()
                        * host_dense[:, column].double()
                    ).float()
                matrix[row * br : (row + 1) * br] += block
        out = matrix.to(x.dtype)
        return (out.mT.contiguous() if right else out).to(x.device)
    else:
        matrix = host_sparse.to_dense()
    # Compute independently of both the candidate and vendor sparse libraries.
    out = torch.mm(matrix, host_dense.mT)
    if right:
        out = out.mT
        if sparse.layout != torch.sparse_coo:
            out = out.contiguous()
    return out.to(x.device)


def _musa_dense_reference(x, weight):
    def mm(a, b):
        # MUSA 5.2 BLAS cannot describe zero strides or general FP64 strides.
        if a.dtype == torch.float64 or 0 in a.stride() or 0 in b.stride():
            a, b = a.contiguous(), b.contiguous()
        if a.dtype == torch.float64:
            DEVICE_FN.synchronize(a.device)
            out = torch.mm(a, b.mT)
            DEVICE_FN.synchronize(a.device)
            return out
        return torch.mm(a, b.mT)

    if x.is_complex():
        return torch.complex(
            mm(x.real, weight.real) - mm(x.imag, weight.imag),
            mm(x.real, weight.imag) + mm(x.imag, weight.real),
        )
    return mm(x, weight)


def _thead_project(x, weight):
    if x.size(1) != weight.size(1) or (
        x.dtype != weight.dtype
        and not (IS_MUSA and torch.compiler.is_compiling())
        and not torch.is_autocast_enabled(x.device.type)
    ):
        raise RuntimeError("KDA projection requires matching dimensions and dtypes")
    if x.layout != torch.strided or weight.layout != torch.strided:
        return _thead_sparse_projection(x, weight)
    compressed = isinstance(x, SparseSemiStructuredTensor) or isinstance(
        weight, SparseSemiStructuredTensor
    )
    if compressed:

        def unpack(t):
            if not isinstance(t, SparseSemiStructuredTensor):
                return t.cpu()
            # Decode the storage on CPU independently of the candidate's kernel.
            bits = t.meta.cpu().long()
            columns = torch.stack((bits & 3, bits >> 2), -1)
            host = torch.zeros((*bits.shape, 4), dtype=t.dtype)
            host.scatter_(-1, columns, t.packed.cpu().reshape(*bits.shape, 2))
            return host.reshape(t.shape)

        a, b = unpack(x), unpack(weight)
        if x.dtype == torch.int8:
            if x.stride(0) % 16:
                raise RuntimeError("INT8 compressed gate layout is not supported")
            return torch.mm(a.int(), b.int().mT).to(x.dtype).to(x.device)
        # The compressed kernels accumulate in FP32 before narrowing outputs.
        return torch.mm(a.double(), b.double().mT).float().to(x.dtype).to(x.device)
    if (
        x.dtype not in _THEAD_DENSE_DTYPES
        and not compressed
        and not torch.is_autocast_enabled(x.device.type)
    ):
        raise NotImplementedError(f"KDA dense mm does not support {x.dtype}")
    if IS_MUSA:
        return _musa_dense_reference(x, weight)
    if IS_ASCEND:
        if x.dtype == torch.float8_e4m3fn and torch.is_autocast_enabled("npu"):
            x = x.cpu().to(torch.get_autocast_dtype("npu")).to(x.device)
        if x.dtype in (torch.float64, torch.complex128) or (
            not torch.compiler.is_compiling()
            and torch.autograd.forward_ad._current_level >= 0
            and torch._C._functorch.is_batchedtensor(x)
        ):
            # CANN Matmul excludes FP64 and its batched rule lacks forward AD.
            return torch.mm(x.cpu(), weight.cpu().mT).to(x.device)
    if x.is_complex():
        # Express complex mm through supported real mm, without calling PPU's
        # aborting complex BLAS stubs; autograd and batching remain independent.
        return torch.complex(
            torch.mm(x.real, weight.real.mT) - torch.mm(x.imag, weight.imag.mT),
            torch.mm(x.real, weight.imag.mT) + torch.mm(x.imag, weight.real.mT),
        )
    # Unlike the candidate this deliberately uses PyTorch compute and its
    # autograd, autocast and batching rules. It is a correctness oracle only.
    return torch.mm(x, weight.mT)


def _thead_reference(hidden_states, packed_weight, f_b_weight, aux_stream, events):
    """Return (QKVG, F_B(F_A), beta), without importing NVIDIA vLLM modules."""
    x, weight, fb = hidden_states, packed_weight, f_b_weight
    if x.ndim != 2 or weight.ndim != 2 or fb.ndim != 2:
        raise ValueError("KDA projection expects three matrices")
    if weight.device != x.device or fb.device != x.device:
        raise ValueError("KDA projection inputs must share a device")
    if aux_stream is not None and aux_stream.device != x.device:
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

    qkvg = (
        _thead_skinny(x, weight[:6144]) if m <= 2 else _thead_project(x, weight[:6144])
    )
    if m == 1:
        fab = _thead_skinny(x, weight[6144:6284])
        if fab.size(1) != 140 or fb.shape != (1536, 128):
            raise ValueError("Invalid single-token KDA gate geometry")
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            g1 = torch.mm(fab[:, :128].float(), fb.detach().float().mT).bfloat16()
    elif m <= 14:
        if weight.size(0) != 6288 or fb.shape != (1536, 128):
            raise ValueError("Invalid small-M KDA gate geometry")
        fab = _thead_skinny(x, weight[6144:])
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            g1 = torch.mm(fab[:, :128].float(), _thead_physical_bf16(fb).float().mT)
            g1 = g1.bfloat16()
    else:
        fab = _thead_project(x, weight[6144:])
        g1 = _thead_project(fab[:, :128], fb)
    return qkvg, g1, fab[:, 128:140]


@pytest.fixture(autouse=True)
def _platform_reference(monkeypatch):
    if gems.vendor_name in (
        "thead",
        "mthreads",
        "metax",
        "hygon",
        "ascend",
        "enflame",
    ):
        # Only replace the test's oracle resolver. Never replace the candidate,
        # native compute registrations, input constructors or CUDA APIs.
        monkeypatch.setattr(workload, "native", lambda: _thead_reference)


@pytest.fixture
def reproducible_blas():
    if gems.vendor_name == "hygon":
        # DTK's split-K FP64 GEMM can sum partials in a different order on
        # successive calls, including two calls to the reference alone.
        previous = torch.get_deterministic_debug_mode()
        try:
            torch.use_deterministic_algorithms(True)
            yield
        finally:
            torch.set_deterministic_debug_mode(previous)
        return
    # On C550, even two native FP32 GEMMs can produce different sums with the
    # default split-K reduction. The Lt backend has a reproducible reduction.
    if gems.vendor_name != "metax":
        yield
        return
    previous = torch.backends.cuda.preferred_blas_library()
    try:
        torch.backends.cuda.preferred_blas_library("cublaslt")
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(previous)


def _assert_outputs(outputs, reference, m):
    for actual, expected, width in zip(
        outputs, reference, (6144, 1536, 12), strict=True
    ):
        assert actual.shape == (m, width)
        assert actual.dtype == expected.dtype == torch.bfloat16
        assert actual.device == expected.device
        # Near cancellation, BF16 rounding in F_A can perturb g1 by more
        # than a few output ULPs. Check both vector agreement and absolute error.
        a, b = actual.float(), expected.float()
        torch.testing.assert_close(
            a, b, atol=max(0.01, 0.015 * b.abs().amax().item()), rtol=0.012
        )
        assert (
            torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
            > 0.999
        )
    assert outputs[2].stride() == ((140 if m == 1 else 144), 1)


# optest looks for op_timeout and the operator marker on the same function.
@pytest.mark.op_timeout(12600)
@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize(
    "m", (1, 2, 3, 14) if cfg.QUICK_MODE else workload.TOKEN_COUNTS
)
def test_run_kda_projection_overlap(m):
    args = _inputs(m)
    reference = workload.reference(*args[:3])
    native = workload.native()(*args)
    args[1][6284:].fill_(float("nan"))
    actual = gems.run_kda_projection_overlap(*args)
    _assert_outputs(actual, native, m)
    _assert_outputs(actual, reference, m)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("m", (1, 2, 8, 14, 16))
def test_eager_stream_ordering(m):
    args = _inputs(m)
    caller = DEVICE_FN.Stream()
    caller.wait_stream(DEVICE_FN.current_stream())
    with DEVICE_FN.stream(caller):
        for _ in range(2):
            args[0].normal_()
            outputs = gems.run_kda_projection_overlap(*args)
            # A consumer on the caller's stream must see both branches complete.
            snapshots = tuple(t.clone() for t in outputs)
            expected = workload.reference(*args[:3])
            _assert_outputs(outputs, expected, m)
            for copy, result in zip(snapshots, outputs, strict=True):
                torch.testing.assert_close(copy, result, rtol=0, atol=0)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("m", (3, 16))
def test_eager_single_stream(m):
    x, packed, fb, _, events = _inputs(m)
    outputs = gems.run_kda_projection_overlap(x, packed, fb, None, events)
    _assert_outputs(outputs, workload.reference(x, packed, fb), m)
    assert all(event.device is None for event in events)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("invalid", ("empty", "dtype", "strides", "packed", "fb"))
def test_unsupported(invalid):
    args = list(_inputs(2))
    x = args[0]
    if invalid == "empty":
        args[0] = x[:0]
    elif invalid == "dtype":
        args[0] = x.float()
    elif invalid == "strides":
        args[0] = x.T.contiguous().T
    elif invalid == "packed":
        args[1] = args[1][:-1]
    else:
        args[2] = args[2][:, :-1]
    with pytest.raises((ValueError, RuntimeError)):
        gems.run_kda_projection_overlap(*args)


@pytest.mark.run_kda_projection_overlap
def test_fa_bf16_rounding():
    x, w, fb, stream, events = _inputs(2)
    x.zero_()
    x[:, :2] = 1
    w.zero_()
    w[6144:6146, 0] = 1
    w[6145, 1] = 1 / 256  # 1 + 2^-8 is halfway between two BF16 values.
    fb.zero_()
    fb[:, 0] = -1
    fb[:, 1] = 1
    _, g1, _ = gems.run_kda_projection_overlap(x, w, fb, stream, events)
    torch.testing.assert_close(g1, torch.zeros_like(g1), rtol=0, atol=0)


@pytest.mark.run_kda_projection_overlap
def test_offset_contiguous_inputs():
    x, packed, fb, stream, events = _inputs(3)
    misaligned = x.new_empty(x.numel() + 1)[1:].view_as(x)
    for op in (workload.native(), gems.run_kda_projection_overlap):
        with pytest.raises(ValueError):
            op(misaligned, packed, fb, stream, events)


def _compare_native(args):
    expected = workload.native()(*args)
    actual = gems.run_kda_projection_overlap(*args)
    for result, native in zip(actual, expected, strict=True):
        assert result.stride() == native.stride()
        assert result.storage_offset() == native.storage_offset()
        if result.dtype in (torch.bfloat16, torch.float16):
            tol = 0.012 if result.dtype == torch.bfloat16 else 0.002
            amplitude = native.abs().amax().item() if native.numel() else 0
            torch.testing.assert_close(result, native, rtol=tol, atol=tol * amplitude)
        else:
            tol = 1e-10 if result.dtype in (torch.float64, torch.complex128) else 1e-4
            _assert_close(result, native, rtol=tol, atol=tol)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("m", [15, 16, 32, 65, 257])
def test_large_tp8(m):
    _compare_native(_inputs(m))


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize(
    "dtype",
    [
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ],
)
@pytest.mark.parametrize("layout", ["packed", "stride", "transpose", "expand"])
def test_general_matrices(dtype, layout):
    if gems.vendor_name == "enflame" and dtype in (
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        pytest.skip("enflame GCU has no native FP64 or complex arithmetic")
    m, k, rows, width = 17, 37, 6285, 19

    def make(h, w):
        def rand(*shape):
            return _randn_matrix(shape, dtype)

        if layout == "stride":
            return rand(h, 2 * w + 1)[:, 1::2]
        if layout == "transpose":
            return rand(w, h).mH
        if layout == "expand":
            return rand(1, w).expand(h, -1)
        return rand(h, w)

    _compare_native(
        (
            make(m, k),
            make(rows, k),
            make(width, 128),
            DEVICE_FN.Stream(),
            (DEVICE_FN.Event(), DEVICE_FN.Event()),
        )
    )


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize(
    "rows, k, width",
    [(6217, 11, 7), (6144, 37, 3), (110, 3, 7), (6291, 0, 5), (6284, 7, 0)],
)
def test_general_boundaries(rows, k, width):
    def rand(h, w):
        return torch.randn((h, w), device=DEVICE, dtype=torch.float32)

    fa_width = min(128, max(0, rows - 6144))
    _compare_native(
        (
            rand(16, k),
            rand(rows, k),
            rand(width, fa_width),
            None,
            (DEVICE_FN.Event(), DEVICE_FN.Event()),
        )
    )


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("k, rows", [(3584, 6284), (7168, 6287), (7168, 6304)])
def test_one_token_padding(k, rows):
    def rand(h, w):
        return torch.randn((h, w), device=DEVICE, dtype=torch.bfloat16)

    _compare_native(
        (
            rand(1, k + 8)[:, :k],
            rand(rows, k),
            rand(1536, 128),
            None,
            (DEVICE_FN.Event(), DEVICE_FN.Event()),
        )
    )


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("m,k", [(1, 3584), (1, 7168), (2, 7168), (3, 7168), (15, 32)])
def test_logical_negative_views(m, k):
    # Single nonzero dot-product terms make the sign observable on every
    # output and keep the native and Gems reductions exactly representable.
    opts = {"device": DEVICE, "dtype": torch.bfloat16}
    x = torch.zeros((m, k), **opts)
    x[:, -1] = 2
    w = torch.zeros((6288, k), **opts)
    w[:, -1] = 3
    fb = torch.zeros((1536, 128), **opts)
    fb[:, 0] = 5
    inputs = (x, w, fb)
    stream, events = DEVICE_FN.Stream(), (DEVICE_FN.Event(), DEVICE_FN.Event())
    native = workload.native()
    for index, tensor in enumerate(inputs):
        for negative in (torch._neg_view(tensor), -tensor):
            args = list(inputs)
            args[index] = negative
            expected = native(*args, stream, events)
            actual = gems.run_kda_projection_overlap(*args, stream, events)
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(
                    value, reference, rtol=0, atol=0, check_stride=True
                )
                assert value.storage_offset() == reference.storage_offset()


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("operand", ["hidden", "fb"])
@pytest.mark.parametrize(
    "layout,dtype",
    [
        ("coo", torch.float32),
        ("coo", torch.complex64),
        ("csr", torch.bfloat16),
        ("csr", torch.float64),
        ("csc", torch.float32),
        ("bsr", torch.float16),
        ("bsr", torch.complex128),
    ],
)
def test_general_sparse(operand, layout, dtype):
    if gems.vendor_name == "enflame" and dtype in (
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        pytest.skip("enflame GCU has no native FP64 or complex arithmetic")

    def rand(h, w):
        return _randn_matrix((h, w), dtype)

    x, w, fb = rand(16, 32), rand(6288, 32), rand(32, 128)
    matrix = x if operand == "hidden" else fb
    matrix[:, ::2] = 0
    matrix[:4, :] = 0
    if IS_ASCEND:
        matrix = matrix.cpu()
    if layout == "coo":
        matrix = matrix.to_sparse()
    elif layout == "csr":
        matrix = matrix.to_sparse_csr()
    elif layout == "csc":
        matrix = matrix.to_sparse_csc()
    else:
        if DEVICE == "musa" and dtype == torch.complex128:
            # MUSA 5.2 cannot build complex128 BSR from a dense tensor.
            matrix = matrix.cpu().to_sparse_bsr((4, 4)).to(DEVICE)
        else:
            matrix = matrix.to_sparse_bsr((4, 4))
    if IS_ASCEND:
        matrix = matrix.to(DEVICE)
    if operand == "hidden":
        x = matrix
    else:
        fb = matrix
    _compare_native(
        (x, w, fb, DEVICE_FN.Stream(), (DEVICE_FN.Event(), DEVICE_FN.Event()))
    )


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("dtype", [torch.bool, torch.int8, torch.int32, torch.int64])
def test_unimplemented_dense_dtypes(dtype):
    args = tuple(
        torch.zeros(shape, dtype=dtype, device=DEVICE)
        for shape in [(16, 7), (6288, 7), (3, 128)]
    )
    for op in (workload.native(), gems.run_kda_projection_overlap):
        with pytest.raises(NotImplementedError):
            op(*args, None, (None, None))


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("m", [1, 2, 3, 14, 15, 32])
def test_autocast(m):
    args = _inputs(m)
    with torch.autocast(DEVICE, dtype=torch.float16):
        _compare_native(args)


@pytest.mark.run_kda_projection_overlap
def test_general_mixed_dtype_autocast():
    args = (
        torch.randn(19, 17, device=DEVICE, dtype=torch.float32),
        torch.randn(6288, 17, device=DEVICE, dtype=torch.bfloat16),
        torch.randn(13, 128, device=DEVICE, dtype=torch.float16),
        None,
        (None, None),
    )
    with torch.autocast(DEVICE, dtype=torch.bfloat16):
        _compare_native(args)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_general_mm_gradients(dtype):
    if gems.vendor_name == "enflame" and dtype == torch.complex64:
        pytest.skip("enflame GCU has no native complex arithmetic")

    def tensor(*shape):
        return _randn_matrix(shape, dtype, requires_grad=True)

    args = (tensor(19, 11), tensor(6288, 11), tensor(17, 128))
    grads = []
    for op in (workload.native(), gems.run_kda_projection_overlap):
        outputs = op(*args, None, (None, None))
        loss = sum(t.real.sum() for t in outputs)
        grads.append(torch.autograd.grad(loss, args))
    for actual, expected in zip(*grads, strict=True):
        _assert_close(actual, expected, rtol=3e-4, atol=3e-4)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("m", [1, 2, 3, 14])
def test_small_native_autograd_edges(m):
    args = _inputs(m)
    args[0].requires_grad_()
    expected = workload.native()(*args)
    actual = gems.run_kda_projection_overlap(*args)
    assert [t.requires_grad for t in actual] == [t.requires_grad for t in expected]


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize(
    "m,k,gate_rows,fb_rows,strided",
    [(128, 1024, 144, 1536, False), (17, 37, 141, 19, False), (17, 37, 141, 19, True)],
)
def test_fp32_precision_switch(m, k, gate_rows, fb_rows, strided, reproducible_blas):
    if gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU torch.mm rejects float32 matmul precision 'medium' "
            "with TOPSATEN_STATUS_NOT_SUPPORT"
        )

    def rand(*shape):
        return torch.randn(shape, device=DEVICE, dtype=torch.float32)

    args = (
        rand(m, 2 * k)[:, ::2] if strided else rand(m, k),
        rand(k, 6144 + gate_rows).T if strided else rand(6144 + gate_rows, k),
        rand(fb_rows, 131)[:, :128] if strided else rand(fb_rows, 128),
        DEVICE_FN.Stream(),
        (DEVICE_FN.Event(), DEVICE_FN.Event()),
    )
    previous = torch.get_float32_matmul_precision()
    try:
        for precision in ("highest", "high", "medium", "highest"):
            torch.set_float32_matmul_precision(precision)
            native = workload.native()(*args)
            actual = gems.run_kda_projection_overlap(*args)
            for result, expected in zip(actual, native, strict=True):
                torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("strided", [False, True])
def test_fp16_accumulation_switch(strided):
    if gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU ignores allow_fp16_accumulation; the test requires "
            "bitwise equality with aten fp16 GEMM"
        )

    def rand(h, w):
        if strided:
            return torch.randn((h, 2 * w), device=DEVICE, dtype=torch.float16)[:, ::2]
        return torch.randn((h, w), device=DEVICE, dtype=torch.float16)

    args = (
        rand(128, 1024),
        rand(6288, 1024),
        rand(1536, 128),
        DEVICE_FN.Stream(),
        (DEVICE_FN.Event(), DEVICE_FN.Event()),
    )
    previous = torch.backends.cuda.matmul.allow_fp16_accumulation
    try:
        for enabled in (False, True, False):
            torch.backends.cuda.matmul.allow_fp16_accumulation = enabled
            native = workload.native()(*args)
            actual = gems.run_kda_projection_overlap(*args)
            for result, expected in zip(actual, native, strict=True):
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = previous


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("dual_inputs", [(0,), (1,), (2,), (0, 1, 2)])
def test_forward_ad(dual_inputs):
    def rand(h, w):
        return torch.randn((h, w), device=DEVICE, dtype=torch.float32)

    args = [rand(16, 32), rand(6288, 32), rand(19, 128)]
    stream, events = DEVICE_FN.Stream(), (DEVICE_FN.Event(), DEVICE_FN.Event())
    ad = torch.autograd.forward_ad
    # Forward AD is independent of the reverse-mode grad switch.
    with torch.no_grad(), ad.dual_level():
        for i in dual_inputs:
            args[i] = ad.make_dual(args[i], torch.randn_like(args[i]))
        native = workload.native()(*args, stream, events)
        actual = gems.run_kda_projection_overlap(*args, stream, events)
        for value, expected in zip(actual, native, strict=True):
            primal, tangent = ad.unpack_dual(value)
            native_primal, native_tangent = ad.unpack_dual(expected)
            torch.testing.assert_close(primal, native_primal)
            torch.testing.assert_close(tangent, native_tangent)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("m", [1, 2, 3, 14, 15])
def test_tp8_forward_ad_edges(m):
    x, w, fb, stream, events = _inputs(m)
    ad = torch.autograd.forward_ad
    with ad.dual_level():
        dual = ad.make_dual(x, torch.randn_like(x))
        native = workload.native()(dual, w, fb, stream, events)
        actual = gems.run_kda_projection_overlap(dual, w, fb, stream, events)
        for value, expected in zip(actual, native, strict=True):
            tangent = ad.unpack_dual(value).tangent
            reference = ad.unpack_dual(expected).tangent
            if reference is None:
                assert tangent is None
            else:
                assert tangent is not None
                torch.testing.assert_close(
                    tangent,
                    reference,
                    rtol=0.012,
                    atol=0.015 * reference.abs().max().item(),
                )


@pytest.mark.run_kda_projection_overlap
def test_func_jvp():
    inputs = tuple(
        torch.randn(shape, device=DEVICE, dtype=torch.float32, requires_grad=True)
        for shape in ((16, 32), (6288, 32), (19, 128))
    )
    directions = tuple(torch.randn_like(t) for t in inputs)
    stream, events = DEVICE_FN.Stream(), (DEVICE_FN.Event(), DEVICE_FN.Event())

    def derivatives(op):
        _, tangents = torch.func.jvp(
            lambda *args: op(*args, stream, events), inputs, directions
        )
        grads = torch.autograd.grad(sum(t.sum() for t in tangents), inputs)
        return (*tangents, *grads)

    native = derivatives(workload.native())
    actual = derivatives(gems.run_kda_projection_overlap)
    for result, expected in zip(actual, native, strict=True):
        torch.testing.assert_close(result, expected, rtol=2e-4, atol=2e-4)


def _compress_2_4(tensor):
    m, k = tensor.shape
    mask = torch.rand(m, k // 4, 4, device=DEVICE).argsort(dim=-1) < 2
    if gems.vendor_name == "thead":
        from flaggems_vllm.runtime.backend._thead.ops.run_kda_projection_overlap import (
            compress_2_4,
        )
    elif gems.vendor_name == "metax":
        from flaggems_vllm.runtime.backend._metax.ops.run_kda_projection_overlap import (
            compress_2_4,
        )
    elif gems.vendor_name == "hygon":
        from flaggems_vllm.runtime.backend._hygon.ops.run_kda_projection_overlap import (
            compress_2_4,
        )
    elif IS_ASCEND:
        from flaggems_vllm.runtime.backend._ascend.ops.run_kda_projection_overlap import (
            compress_2_4,
        )
    elif IS_MUSA:
        from flaggems_vllm.runtime.backend._mthreads.ops.run_kda_projection_overlap import (
            compress_2_4,
        )
    elif gems.vendor_name == "enflame":
        from flaggems_vllm.runtime.backend._enflame.ops.run_kda_projection_overlap import (
            compress_2_4,
        )
    else:
        return torch.sparse.to_sparse_semi_structured(tensor * mask.view(m, k))
    return compress_2_4(tensor * mask.view(m, k))


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "operand,m,k,gate_rows,aux,strided",
    [
        ("hidden", 32, 128, 144, False, False),
        ("hidden", 16, 64, 141, True, False),
        ("hidden", 32, 128, 144, True, True),
        ("fb", 32, 128, 144, False, False),
        ("fb", 17, 128, 141, True, False),
        ("both", 32, 128, 144, True, False),
    ],
)
def test_semi_structured(operand, m, k, gate_rows, aux, strided, dtype):
    def rand(*shape):
        return torch.randn(shape, device=DEVICE, dtype=dtype)

    hidden, fb = rand(m, k), rand(64, 128)
    if operand in ("hidden", "both"):
        hidden = _compress_2_4(hidden)
    if operand in ("fb", "both"):
        fb = _compress_2_4(fb)
    rows = 6144 + gate_rows
    packed = rand(rows, 2 * k)[:, ::2] if strided else rand(rows, k)
    args = (
        hidden,
        packed,
        fb,
        DEVICE_FN.Stream() if aux else None,
        (DEVICE_FN.Event(), DEVICE_FN.Event()),
    )
    expected = workload.native()(*args)
    actual = gems.run_kda_projection_overlap(*args)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0, check_stride=True)
        assert value.storage_offset() == reference.storage_offset()


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize(
    "gate_rows,limit,aux", [(144, 2, False), (160, 64, True), (136, 2, False)]
)
def test_int8_semi_structured(gate_rows, limit, aux):
    def rand(rows, cols):
        return torch.randint(
            -limit, limit + 1, (rows, cols), device=DEVICE, dtype=torch.int8
        )

    args = (
        _compress_2_4(rand(32, 128)),
        rand(6144 + gate_rows, 128),
        _compress_2_4(rand(64, 128)),
        DEVICE_FN.Stream() if aux else None,
        (DEVICE_FN.Event(), DEVICE_FN.Event()),
    )
    if gate_rows == 136:
        # Padding changes the RHS layout here. Hopper cuSPARSELt rejects the
        # resulting INT8 matmul descriptor in the native gate projection.
        for op in (workload.native(), gems.run_kda_projection_overlap):
            with pytest.raises(RuntimeError, match="(?i)not.supported"):
                op(*args)
        return
    expected = workload.native()(*args)
    actual = gems.run_kda_projection_overlap(*args)
    for value, reference, width in zip(actual, expected, (6144, 64, 12), strict=True):
        assert value.dtype == torch.int8 and value.shape == (32, width)
        torch.testing.assert_close(value, reference, rtol=0, atol=0, check_stride=True)
        assert value.storage_offset() == reference.storage_offset()


@pytest.mark.run_kda_projection_overlap
def test_tp8_semi_structured_fb():
    if gems.vendor_name == "enflame":
        pytest.skip(
            "bitwise equality with aten bf16 GEMM is unreachable on enflame GCU; "
            "Triton fp32 accumulation differs by one ULP on long-K reductions"
        )
    hidden, packed, fb, stream, events = _inputs(32)
    args = (hidden, packed, _compress_2_4(fb), stream, events)
    expected = workload.native()(*args)
    actual = gems.run_kda_projection_overlap(*args)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0, check_stride=True)


@pytest.mark.run_kda_projection_overlap
def test_small_semi_structured_fb_rejected():
    hidden, packed, fb, stream, events = _inputs(3)
    with pytest.raises(ValueError, match="dense BF16"):
        gems.run_kda_projection_overlap(
            hidden, packed, _compress_2_4(fb), stream, events
        )


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize(
    "dims,batch,aux",
    [
        ((0, None, None), 2, False),
        ((1, None, None), 2, True),
        ((None, 0, None), 2, True),
        ((None, None, 1), 2, False),
        ((0, 1, 0), 2, True),
        ((0, None, None), 0, False),
    ],
)
def test_vmap(dims, batch, aux):
    inputs = []
    for shape, dim in zip(((16, 32), (6288, 32), (64, 128)), dims, strict=True):
        shape = list(shape)
        if dim is not None:
            shape.insert(dim, batch)
        inputs.append(torch.randn(shape, dtype=torch.float32, device=DEVICE))
    stream = DEVICE_FN.Stream() if aux else None
    events = (DEVICE_FN.Event(), DEVICE_FN.Event())

    def run(op):
        return torch.vmap(lambda *args: op(*args, stream, events), in_dims=dims)(
            *inputs
        )

    expected = run(workload.native())
    actual = run(gems.run_kda_projection_overlap)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, check_stride=True)
        assert value.storage_offset() == reference.storage_offset()


@pytest.mark.run_kda_projection_overlap
def test_vmap_autograd():
    inputs = tuple(
        torch.randn(shape, device=DEVICE, requires_grad=True)
        for shape in ((16, 32), (2, 6288, 32), (64, 128))
    )

    def run(op):
        mapped = torch.vmap(
            lambda *a: op(*a, None, (None, None)), in_dims=(None, 0, None)
        )
        values = mapped(*inputs)
        grads = torch.autograd.grad(sum(t.sum() for t in values), inputs)
        return (*values, *grads)

    for result, expected in zip(
        run(gems.run_kda_projection_overlap), run(workload.native()), strict=True
    ):
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("dims", [(0, 0, 0), (1, None, None), (None, 1, None)])
def test_vmap_jvp(dims):
    inputs = tuple(
        torch.randn(shape, device=DEVICE, dtype=torch.float32)
        for shape in ((16, 32), (6288, 32), (64, 128))
    )
    directions = []
    for tensor, dim in zip(inputs, dims, strict=True):
        shape = list(tensor.shape)
        if dim is not None:
            shape.insert(dim, 2)
        directions.append(torch.randn(shape, device=tensor.device, dtype=tensor.dtype))

    def run(op):
        def jvp(*tangents):
            return torch.func.jvp(
                lambda *args: op(*args, None, (None, None)), inputs, tangents
            )[1]

        return torch.vmap(jvp, in_dims=dims)(*directions)

    expected = run(workload.native())
    actual = run(gems.run_kda_projection_overlap)
    for value, reference, width in zip(actual, expected, (6144, 64, 12), strict=True):
        assert value.shape == (2, 16, width)
        torch.testing.assert_close(value, reference, check_stride=True)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("m,k", [(1, 3584), (2, 7168), (16, 7168)])
def test_bf16_cancellation_matches_native(m, k):
    if gems.vendor_name == "enflame" and m > 14:
        pytest.skip(
            "reference aten bf16 GEMM accumulates this long-K small-N "
            "cancellation differently; bitwise equality is unreachable"
        )
    x = torch.ones((m, k), device=DEVICE, dtype=torch.bfloat16)
    w = x.new_ones((6288, k))
    w[:, 0], w[:, -1] = 2**30, -(2**30)
    fb = x.new_ones((1536, 128))
    args = (x, w, fb, DEVICE_FN.Stream(), (DEVICE_FN.Event(), DEVICE_FN.Event()))
    for actual, expected in zip(
        gems.run_kda_projection_overlap(*args), workload.native()(*args), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)


@pytest.mark.run_kda_projection_overlap
def test_fp8_autocast_and_post_forward_mutation(reproducible_blas):
    x = torch.randn((16, 32), device=DEVICE)
    w = torch.randn((6288, 32), device=DEVICE)
    fb = torch.randn((32, 128), device=DEVICE)
    with torch.autocast(DEVICE, dtype=torch.bfloat16):
        fp8 = (x.cpu() if IS_ASCEND else x).to(torch.float8_e4m3fn).to(DEVICE)
        _compare_native((fp8, w, fb, None, (None, None)))

    def grad(op):
        leaf = x.clone().requires_grad_()
        q, _, _ = op(leaf, w, fb, None, (None, None))
        with torch.no_grad():
            leaf.zero_()
        return torch.autograd.grad(q.sum(), leaf)[0]

    torch.testing.assert_close(
        grad(gems.run_kda_projection_overlap), grad(workload.native())
    )


@pytest.mark.run_kda_projection_overlap
def test_real_fx_replay():
    from torch.fx.experimental.proxy_tensor import make_fx

    x, w, fb = (
        torch.randn(shape, device=DEVICE) for shape in ((16, 32), (6288, 32), (64, 128))
    )

    def f(x, w, fb):
        return gems.run_kda_projection_overlap(x, w, fb, None, (None, None))

    graph = make_fx(f)(x, w, fb)
    actual = graph(x + 1, w - 1, fb + 2)
    expected = workload.native()(x + 1, w - 1, fb + 2, None, (None, None))
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.run_kda_projection_overlap
def test_coo_duplicate_cancellation():
    x = torch.ones((16, 32), device=DEVICE)
    w = x.new_ones((6288, 32))
    fb = x.new_ones((32, 128))
    row = torch.arange(16, device=DEVICE).repeat_interleave(3)
    index = torch.stack((row, torch.zeros_like(row)))
    vals = x.new_tensor([2**30, 1, -(2**30)]).repeat(16)
    x = torch.sparse_coo_tensor(index, vals, x.shape)
    _compare_native((x, w, fb, None, (None, None)))


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("transform", ["jvp_jvp", "jvp_vmap", "linearize"])
def test_composed_derivatives(transform):
    inputs = tuple(
        torch.randn(shape, device=DEVICE) for shape in ((16, 4), (6150, 4), (3, 6))
    )
    directions = tuple(torch.randn_like(t) for t in inputs)

    def run(op):
        def f(*xs):
            return op(*xs, None, (None, None))

        if transform == "linearize":
            _, derivative = torch.func.linearize(f, *inputs)
            return derivative(*directions)
        if transform == "jvp_vmap":
            batch = torch.stack((inputs[0], directions[0]))
            mapped = torch.vmap(lambda x: f(x, *inputs[1:]))
            return torch.func.jvp(mapped, (batch,), (batch,))[1]

        def derivative(*xs):
            return torch.func.jvp(f, xs, directions)[1]

        return torch.func.jvp(derivative, inputs, directions)[1]

    expected = run(workload.native())
    actual = run(gems.run_kda_projection_overlap)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize(
    "layout,dtype",
    [
        ("coo", torch.float16),
        ("coo", torch.bfloat16),
        ("coo", torch.bool),
        ("csr", torch.uint32),
        ("csc", torch.float8_e5m2),
        ("bsr", torch.int8),
        ("bsc", torch.float32),
        ("bsc", torch.complex64),
    ],
)
def test_empty_sparse_storage(layout, dtype):
    if gems.vendor_name == "enflame" and dtype.is_complex:
        pytest.skip("enflame GCU has no native complex arithmetic")

    def empty(h, w):
        index = torch.empty(0, device=DEVICE, dtype=torch.long)
        block = layout in ("bsr", "bsc")
        vals = torch.empty((0, 4, 4) if block else (0,), device=DEVICE, dtype=dtype)
        if layout == "coo":
            return torch.sparse_coo_tensor(index.reshape(2, 0), vals, (h, w))
        dim = h if layout in ("csr", "bsr") else w
        offsets = index.new_zeros(dim // (4 if block else 1) + 1)
        return getattr(torch, f"sparse_{layout}_tensor")(offsets, index, vals, (h, w))

    if IS_ASCEND and dtype in (torch.uint32, torch.float8_e5m2):
        packed = torch.ones((6288, 32)).to(dtype).to(DEVICE)
    elif gems.vendor_name == "metax" and dtype == torch.uint32:
        # MACA supports UInt32 fill, but not FP32-to-UInt32 device copies.
        packed = torch.ones((6288, 32), device=DEVICE, dtype=dtype)
    else:
        packed = torch.ones((6288, 32), device=DEVICE).to(dtype)
    args = (
        empty(16, 32),
        packed,
        empty(64, 128),
        None,
        (None, None),
    )
    expected = workload.native()(*args)
    for a, b in zip(gems.run_kda_projection_overlap(*args), expected, strict=True):
        assert (a.shape, a.dtype, a.stride()) == (b.shape, b.dtype, b.stride())
        if gems.vendor_name in ("metax", "ascend") and dtype == torch.uint32:
            # Reinterpret the same bits before copying the strided beta view.
            a, b = a.view(torch.int32), b.view(torch.int32)
        if IS_ASCEND and dtype == torch.float8_e5m2:
            a, b = a.view(torch.uint8), b.view(torch.uint8)
        assert torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize(
    "parameter,compiled", [(False, False), (True, False), (False, True)]
)
def test_amp_leaf_cache_lifetime(parameter, compiled):
    weights = [torch.ones(shape, device=DEVICE) for shape in ((6288, 8), (4, 128))]

    def run(op):
        x = torch.ones(16, 8, device=DEVICE, requires_grad=True)
        if parameter:
            x = torch.nn.Parameter(x)
        if compiled:
            op = torch.compile(op, backend="eager", fullgraph=True)
        with torch.autocast(DEVICE, dtype=torch.bfloat16), torch.no_grad():
            first = op(x, *weights, None, (None, None))[0]
            x.zero_()
            reused = op(x, *weights, None, (None, None))[0]
            torch.clear_autocast_cache()
            cleared = op(x, *weights, None, (None, None))[0]
            x.fill_(2)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            fresh = op(x, *weights, None, (None, None))[0]
        return first, reused, cleared, fresh

    for a, b in zip(
        run(gems.run_kda_projection_overlap), run(workload.native()), strict=True
    ):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("outer", ["functionalize", "jvp"])
def test_functionalized_jvp_all_operands(outer):
    args = tuple(torch.randn(s, device=DEVICE) for s in ((16, 8), (6152, 8), (3, 8)))
    directions = tuple(torch.ones_like(t) for t in args)

    def run(op):
        def fn(*tensors):
            return op(*tensors, None, (None, None))[1]

        if outer == "jvp":
            return torch.func.jvp(torch.func.functionalize(fn), args, directions)
        return torch.func.functionalize(lambda *ts: torch.func.jvp(fn, ts, directions))(
            *args
        )

    torch.testing.assert_close(
        run(gems.run_kda_projection_overlap), run(workload.native())
    )


@pytest.mark.run_kda_projection_overlap
def test_replay_input_gradients(reproducible_blas):
    from torch.fx.experimental.proxy_tensor import make_fx

    args = tuple(torch.randn(s, device=DEVICE) for s in ((16, 8), (6152, 8), (3, 8)))

    def run(op):
        graph = make_fx(lambda *ts: op(*ts, None, (None, None)))(*args)
        leaves = tuple(t.detach().requires_grad_() for t in args)
        return torch.autograd.grad(sum(t.sum() for t in graph(*leaves)), leaves)

    torch.testing.assert_close(
        run(gems.run_kda_projection_overlap), run(workload.native())
    )


@pytest.mark.run_kda_projection_overlap
@pytest.mark.usefixtures("reproducible_blas")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
def test_cublaslt_cancellation(dtype):
    if gems.vendor_name == "enflame" and dtype != torch.float32:
        pytest.skip("enflame GCU has no native FP64 or complex arithmetic")
    # The MUSA runtime selects muDNN/muBLAS by dtype and has no cuBLASLt
    # preference switch. Exercise the same cancellation inputs on that path.
    if DEVICE == "cuda":
        previous = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library("cublaslt")
    try:
        x, w, fb = (_ones(s, dtype) for s in ((128, 1024), (6288, 1024), (64, 128)))
        magnitude = 2**60 if dtype in (torch.float64, torch.complex128) else 2**30
        w[:, 0] = magnitude
        w[:, -1] = -magnitude
        args = (x, w, fb, DEVICE_FN.Stream(), (DEVICE_FN.Event(), DEVICE_FN.Event()))
        _assert_close(
            gems.run_kda_projection_overlap(*args),
            workload.native()(*args),
            atol=0,
            rtol=0,
        )
    finally:
        if DEVICE == "cuda":
            torch.backends.cuda.preferred_blas_library(previous)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("pos", [0, 2])
def test_bsr_deterministic(pos):
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        args = [
            torch.randn(s, device=DEVICE) for s in ((32, 128), (6288, 128), (32, 128))
        ]
        matrix = args[pos].cpu() if IS_ASCEND else args[pos]
        args[pos] = matrix.to_sparse_bsr((4, 4)).to(DEVICE)
        expected = workload.native()(*args, None, (None, None))
        for _ in range(3):
            torch.testing.assert_close(
                gems.run_kda_projection_overlap(*args, None, (None, None)),
                expected,
                atol=0,
                rtol=0,
            )
    finally:
        torch.set_deterministic_debug_mode(mode)


@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_uncoalesced_coo_cross_tile(dtype):
    if gems.vendor_name == "enflame" and dtype == torch.complex64:
        pytest.skip("enflame GCU has no native complex arithmetic")
    x = torch.zeros((16, 32), device=DEVICE, dtype=dtype)
    w = _ones((6288, 32), dtype)
    fb = _ones((64, 128), dtype)
    # Unsorted rows and duplicate groups crossing the prefix-scan boundary.
    rows = torch.arange(1032, device=DEVICE) % 3
    cols = torch.zeros_like(rows)
    vals = _ones(rows.shape, dtype)
    x = torch.sparse_coo_tensor(torch.stack((rows, cols)), vals, x.shape)
    args = (x, w, fb, None, (None, None))
    _assert_close(
        gems.run_kda_projection_overlap(*args), workload.native()(*args), rtol=0, atol=0
    )
