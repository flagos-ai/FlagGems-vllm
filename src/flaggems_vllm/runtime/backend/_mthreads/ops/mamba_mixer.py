# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Moore Threads MTT S5000 Triton implementation of the vLLM Mamba-1 mixer.

Adaptations for MUSA / MTGPU (warp size 128, not NVIDIA 32 or Hygon 64):
  * ``num_warps`` is halved versus the 64-lane source so a program still
    occupies about the same thread count (``num_warps=2`` == 256 threads).
  * FP32 ``tl.dot`` uses ``input_precision="ieee"``. S5000 TF32 is fast but
    the reference compares against IEEE linear, and default TF32 fails that.
  * Small-M projections use GEMV / Split-K instead of padded ``tl.dot`` tiles.
  * Larger-M projections use swizzled ``tl.dot`` tiles (``GROUP_M=8``).
  * Prefill Conv1D is tiled over tokens and channels, with a separate
    race-free cache-state update kernel.
  * Prefill selective scan (>64 tokens) is a single-kernel chunked
    associative scan (``BLOCK_T=16, BLOCK_I=8, num_warps=4``) carrying FP32
    state in registers across chunks per sequence.
  * Optional dt/B/C RMSNorm is one fused launch.
  * Compiled kernels are cached and relaunched directly, skipping
    ``@libentry`` / ``@libtuner`` dispatch (about 115-220 us on S5000).
  * TLE shared-memory staging is left off: S5000 has no TLE ``warp_id`` and
    the standard Triton path is the correctness baseline.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

try:
    from triton import knobs as _triton_knobs
    from triton.runtime import driver as _triton_driver
except ImportError:  # pragma: no cover - defensive fallback
    _triton_knobs = None
    _triton_driver = None

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_COMPILED: dict = {}
_ACT_POOL: dict[tuple[int, int], torch.Tensor] = {}
_SPLITK_POOL: dict[tuple[int, int], torch.Tensor] = {}
_SCAN3P_POOL: dict[tuple[int, int], torch.Tensor] = {}
_MAX_POOLED_SCRATCH_BYTES = 64 << 20
_MAX_SCAN3P_BYTES = 96 << 20

_CONV_BLOCK_I_DECODE = 64
_CONV_BLOCK_T_PREFILL = 32
_CONV_BLOCK_I_PREFILL = 64

_SCAN_BLOCK_I_SMALL = 16


# ---------------------------------------------------------------------------
# Linear kernels (GEMV / Split-K for small M, swizzled GEMM for larger M)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M", "N", "K", "sx_m", "sw_n", "sy_m"])
def _mthreads_gemv_kernel(
    X,
    W,
    BIAS,
    Y,
    M,
    N,
    K,
    sx_m,
    sx_k,
    sw_n,
    sw_k,
    sy_m,
    sy_n,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    x_row = X + pid_m * sx_m
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < K
        xv = tl.load(x_row + k * sx_k, mask=k_mask, other=0.0).to(tl.float32)
        wv = tl.load(
            W + offs_n[:, None] * sw_n + k[None, :] * sw_k,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    if HAS_BIAS:
        acc += tl.load(BIAS + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(
        Y + pid_m * sy_m + offs_n * sy_n,
        acc.to(Y.dtype.element_ty),
        mask=n_mask,
    )


@triton.jit(do_not_specialize=["M", "N", "K", "sx_m", "sw_n"])
def _mthreads_gemv_splitk_kernel(
    X,
    W,
    Y_PART,
    M,
    N,
    K,
    sx_m,
    sx_k,
    sw_n,
    sw_k,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    k_per_split = tl.cdiv(K, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BN,), dtype=tl.float32)
    x_row = X + pid_m * sx_m
    for k0 in range(k_start, k_end, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < k_end
        xv = tl.load(x_row + k * sx_k, mask=k_mask, other=0.0).to(tl.float32)
        wv = tl.load(
            W + offs_n[:, None] * sw_n + k[None, :] * sw_k,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(Y_PART + (pid_k * M + pid_m) * N + offs_n, acc, mask=n_mask)


@triton.jit(do_not_specialize=["M", "N", "sy_m"])
def _mthreads_reduce_splitk_kernel(
    Y_PART,
    BIAS,
    Y,
    M,
    N,
    sy_m,
    sy_n,
    HAS_BIAS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(Y_PART + (sk * M + pid_m) * N + offs_n, mask=n_mask, other=0.0)
    if HAS_BIAS:
        acc += tl.load(BIAS + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(
        Y + pid_m * sy_m + offs_n * sy_n,
        acc.to(Y.dtype.element_ty),
        mask=n_mask,
    )


@triton.jit(do_not_specialize=["M", "N", "K", "sx_m", "sw_n"])
def _mthreads_gemm_splitk_kernel(
    X,
    W,
    Y_PART,
    M,
    N,
    K,
    sx_m,
    sx_k,
    sw_n,
    sw_k,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_TF32X3: tl.constexpr,
):
    """Split-K GEMM partial accumulation into FP32 workspace."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    k_per_split = tl.cdiv(K, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_start, k_end, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < k_end
        x = tl.load(
            X + offs_m[:, None] * sx_m + k[None, :] * sx_k,
            mask=(offs_m[:, None] < M) & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            W + offs_n[None, :] * sw_n + k[:, None] * sw_k,
            mask=(offs_n[None, :] < N) & k_mask[:, None],
            other=0.0,
        )
        if X.dtype.element_ty == tl.float32:
            if USE_TF32X3:
                acc += tl.dot(x, w, out_dtype=tl.float32, input_precision="tf32x3")
            else:
                acc += tl.dot(x, w, out_dtype=tl.float32, input_precision="ieee")
        else:
            acc += tl.dot(x, w, out_dtype=tl.float32)
    tl.store(
        Y_PART + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit(do_not_specialize=["M", "N", "sy_m"])
def _mthreads_reduce_splitk_2d_kernel(
    Y_PART,
    BIAS,
    Y,
    M,
    N,
    sy_m,
    sy_n,
    HAS_BIAS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Reduce Split-K partial GEMM buffers and add optional bias."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    mask = (offs_m[:, None] < M) & n_mask[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(
            Y_PART + (sk * M + offs_m[:, None]) * N + offs_n[None, :],
            mask=mask,
            other=0.0,
        )
    if HAS_BIAS:
        acc += tl.load(BIAS + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    tl.store(
        Y + offs_m[:, None] * sy_m + offs_n[None, :] * sy_n,
        acc.to(Y.dtype.element_ty),
        mask=mask,
    )


@triton.jit(do_not_specialize=["M", "N", "K", "sx_m", "sw_n", "sy_m"])
def _mthreads_gemm_kernel(
    X,
    W,
    BIAS,
    Y,
    M,
    N,
    K,
    sx_m,
    sx_k,
    sw_n,
    sw_k,
    sy_m,
    sy_n,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    USE_TF32X3: tl.constexpr,
):
    """Y = X @ W.T + bias, with W stored as [N, K]."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + offs_k
        x = tl.load(
            X + offs_m[:, None] * sx_m + k[None, :] * sx_k,
            mask=(offs_m[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            W + offs_n[None, :] * sw_n + k[:, None] * sw_k,
            mask=(offs_n[None, :] < N) & (k[:, None] < K),
            other=0.0,
        )
        if X.dtype.element_ty == tl.float32:
            if USE_TF32X3:
                acc += tl.dot(x, w, out_dtype=tl.float32, input_precision="tf32x3")
            else:
                acc += tl.dot(x, w, out_dtype=tl.float32, input_precision="ieee")
        else:
            acc += tl.dot(x, w, out_dtype=tl.float32)

    if HAS_BIAS:
        bias = tl.load(BIAS + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc += bias[None, :]

    tl.store(
        Y + offs_m[:, None] * sy_m + offs_n[None, :] * sy_n,
        acc.to(Y.dtype.element_ty),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def _current_stream(dev_idx: int) -> int:
    if _triton_driver is not None:
        return _triton_driver.active.get_current_stream(dev_idx)
    return 0


def _alloc_scratch(
    dev: torch.device,
    dev_idx: int,
    stream: int,
    specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
) -> list[torch.Tensor]:
    """Allocate all non-overlapping intermediate scratch views from one pooled buffer."""
    offsets = []
    total_bytes = 0
    for shape, dt in specs:
        nbytes = dt.itemsize
        for dim in shape:
            nbytes *= dim
        offsets.append((total_bytes, nbytes, shape, dt))
        total_bytes += (nbytes + 511) & ~511
    if total_bytes <= _MAX_POOLED_SCRATCH_BYTES:
        key = (dev_idx, stream)
        buf = _ACT_POOL.get(key)
        if buf is None or buf.numel() < total_bytes:
            buf = torch.empty((total_bytes,), device=dev, dtype=torch.uint8)
            _ACT_POOL[key] = buf
    else:
        buf = torch.empty((total_bytes,), device=dev, dtype=torch.uint8)
    return [
        buf[off : off + nbytes].view(dt).view(shape)
        for off, nbytes, shape, dt in offsets
    ]


def _alloc_splitk(
    dev: torch.device,
    dev_idx: int,
    stream: int,
    split_k: int,
    m: int,
    n: int,
) -> torch.Tensor:
    """Return a pooled FP32 Split-K workspace buffer for [split_k, m, n]."""
    numel = split_k * m * n
    if numel * 4 <= _MAX_POOLED_SCRATCH_BYTES:
        key = (dev_idx, stream)
        buf = _SPLITK_POOL.get(key)
        if buf is None or buf.numel() < numel:
            buf = torch.empty((numel,), device=dev, dtype=torch.float32)
            _SPLITK_POOL[key] = buf
        return buf[:numel].view(split_k, m, n)
    return torch.empty((split_k, m, n), device=dev, dtype=torch.float32)


def _alloc_scan3p(
    dev: torch.device,
    dev_idx: int,
    stream: int,
    num_seqs: int,
    num_chunks: int,
    intermediate_size: int,
    state_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return 3 pooled FP32 buffers for 3-pass parallel chunk scan."""
    chunk_numel = num_seqs * num_chunks * intermediate_size * state_size
    total_numel = 3 * chunk_numel
    shape = (num_seqs, num_chunks, intermediate_size, state_size)
    if total_numel * 4 <= _MAX_SCAN3P_BYTES:
        key = (dev_idx, stream)
        buf = _SCAN3P_POOL.get(key)
        if buf is None or buf.numel() < total_numel:
            buf = torch.empty((total_numel,), device=dev, dtype=torch.float32)
            _SCAN3P_POOL[key] = buf
        return (
            buf[:chunk_numel].view(shape),
            buf[chunk_numel : 2 * chunk_numel].view(shape),
            buf[2 * chunk_numel : 3 * chunk_numel].view(shape),
        )
    return (
        torch.empty(shape, device=dev, dtype=torch.float32),
        torch.empty(shape, device=dev, dtype=torch.float32),
        torch.empty(shape, device=dev, dtype=torch.float32),
    )


def _launch_one(
    key: tuple,
    kernel,
    grid: tuple[int, int, int],
    args: tuple,
    kwargs: dict,
    cvals: tuple,
    num_warps: int,
    num_stages: int = 2,
    llc_options: str | None = None,
    stream: int = 0,
) -> None:
    comp = _COMPILED.get(key)
    if comp is None:
        extra = {"llc_options": llc_options} if llc_options else {}
        comp = kernel[grid](
            *args, **kwargs, num_warps=num_warps, num_stages=num_stages, **extra
        )
        if hasattr(comp, "_init_handles"):
            comp._init_handles()
        _COMPILED[key] = comp
        return

    if (
        _triton_knobs is not None
        and hasattr(comp, "run")
        and hasattr(comp, "function")
        and hasattr(comp, "packed_metadata")
    ):
        enter_hook = _triton_knobs.runtime.launch_enter_hook
        exit_hook = _triton_knobs.runtime.launch_exit_hook
        if not getattr(enter_hook, "calls", enter_hook):
            enter_hook = None
        if not getattr(exit_hook, "calls", exit_hook):
            exit_hook = None
        meta = (
            comp.launch_metadata(grid, stream, *args, *cvals)
            if (enter_hook is not None or exit_hook is not None)
            else None
        )
        comp.run(
            grid[0],
            grid[1],
            grid[2],
            stream,
            comp.function,
            comp.packed_metadata,
            meta,
            enter_hook,
            exit_hook,
            *args,
            *cvals,
        )
    else:
        comp[grid](*args, *cvals)


def _stride_spec(s: int) -> int:
    """Bucket a stride into Triton specialization equivalence classes (1, %16, other)."""
    return 1 if s == 1 else (16 if (s & 15) == 0 else 0)


def _launch_gemv_splitk(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    dev_idx: int,
    dtype: torch.dtype,
    x_align: bool,
    split_k: int,
    bn: int,
    bk: int,
    stream: int,
) -> None:
    m, k = x.shape
    n = weight.shape[0]
    has_bias = bias is not None
    sx_m, sx_k = x.stride(0), x.stride(1)
    sw_n, sw_k = weight.stride(0), weight.stride(1)
    sy_m, sy_n = out.stride(0), out.stride(1)
    spec_k = (_stride_spec(sx_k), _stride_spec(sw_k))
    spec_yn = _stride_spec(sy_n)

    y_part = _alloc_splitk(x.device, dev_idx, stream, split_k, m, n)
    grid1 = ((n + bn - 1) // bn, split_k, m)
    key1 = ("gemv_sk", dev_idx, dtype, x_align, split_k, bn, bk, spec_k)
    cvals1 = (split_k, bn, bk)
    _launch_one(
        key1,
        _mthreads_gemv_splitk_kernel,
        grid1,
        (x, weight, y_part, m, n, k, sx_m, sx_k, sw_n, sw_k),
        {"SPLIT_K": split_k, "BN": bn, "BK": bk},
        cvals1,
        2,
        num_stages=2,
        stream=stream,
    )

    red_bn = 64
    grid2 = (m, (n + red_bn - 1) // red_bn, 1)
    key2 = ("red_sk", dev_idx, dtype, has_bias, split_k, red_bn, spec_yn)
    cvals2 = (has_bias, split_k, red_bn)
    _launch_one(
        key2,
        _mthreads_reduce_splitk_kernel,
        grid2,
        (y_part, bias, out, m, n, sy_m, sy_n),
        {"HAS_BIAS": has_bias, "SPLIT_K": split_k, "BN": red_bn},
        cvals2,
        2,
        num_stages=2,
        stream=stream,
    )


def _launch_gemm_splitk(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    dev_idx: int,
    dtype: torch.dtype,
    x_align: bool,
    split_k: int,
    bm: int,
    bn: int,
    bk: int,
    nw: int,
    ns: int,
    stream: int,
    use_tf32x3: bool = False,
) -> None:
    m, k = x.shape
    n = weight.shape[0]
    has_bias = bias is not None
    sx_m, sx_k = x.stride(0), x.stride(1)
    sw_n, sw_k = weight.stride(0), weight.stride(1)
    sy_m, sy_n = out.stride(0), out.stride(1)
    spec_k = (_stride_spec(sx_k), _stride_spec(sw_k))
    spec_yn = _stride_spec(sy_n)

    y_part = _alloc_splitk(x.device, dev_idx, stream, split_k, m, n)
    grid1 = ((m + bm - 1) // bm, (n + bn - 1) // bn, split_k)
    key1 = (
        "gemm_sk",
        dev_idx,
        dtype,
        x_align,
        split_k,
        bm,
        bn,
        bk,
        nw,
        ns,
        use_tf32x3,
        spec_k,
    )
    cvals1 = (split_k, bm, bn, bk, use_tf32x3)
    _launch_one(
        key1,
        _mthreads_gemm_splitk_kernel,
        grid1,
        (x, weight, y_part, m, n, k, sx_m, sx_k, sw_n, sw_k),
        {
            "SPLIT_K": split_k,
            "BM": bm,
            "BN": bn,
            "BK": bk,
            "USE_TF32X3": use_tf32x3,
        },
        cvals1,
        nw,
        num_stages=ns,
        stream=stream,
    )

    red_bm, red_bn = 16, 64
    grid2 = ((m + red_bm - 1) // red_bm, (n + red_bn - 1) // red_bn, 1)
    key2 = ("red_sk_2d", dev_idx, dtype, has_bias, split_k, red_bm, red_bn, spec_yn)
    cvals2 = (has_bias, split_k, red_bm, red_bn)
    _launch_one(
        key2,
        _mthreads_reduce_splitk_2d_kernel,
        grid2,
        (y_part, bias, out, m, n, sy_m, sy_n),
        {"HAS_BIAS": has_bias, "SPLIT_K": split_k, "BM": red_bm, "BN": red_bn},
        cvals2,
        2,
        num_stages=2,
        stream=stream,
    )


def _linear_mthreads(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    dev_idx: int,
    dtype: torch.dtype,
    x_align: bool,
    stream: int = 0,
) -> None:
    m, k = x.shape
    n = weight.shape[0]
    has_bias = bias is not None
    sx_m, sx_k = x.stride(0), x.stride(1)
    sw_n, sw_k = weight.stride(0), weight.stride(1)
    sy_m, sy_n = out.stride(0), out.stride(1)

    if m <= 4:
        if n <= 256 and k >= 512:
            split_k = 8 if m == 1 else 4
            _launch_gemv_splitk(
                x, weight, bias, out, dev_idx, dtype, x_align, split_k, 16, 128, stream
            )
            return
        if n <= 1024 and k >= 1024:
            _launch_gemv_splitk(
                x, weight, bias, out, dev_idx, dtype, x_align, 4, 16, 128, stream
            )
            return

        bn, bk = (64, 64) if k <= 128 else (16, 128)
        grid = ((n + bn - 1) // bn, m, 1)
        spec = (_stride_spec(sx_k), _stride_spec(sw_k), _stride_spec(sy_n))
        key = ("gemv", dev_idx, dtype, x_align, has_bias, bn, bk, spec)
        cvals = (has_bias, bn, bk)
        _launch_one(
            key,
            _mthreads_gemv_kernel,
            grid,
            (x, weight, bias, out, m, n, k, sx_m, sx_k, sw_n, sw_k, sy_m, sy_n),
            {"HAS_BIAS": has_bias, "BN": bn, "BK": bk},
            cvals,
            2,
            num_stages=2,
            stream=stream,
        )
        return

    if m <= 16:
        if k >= 512 and n <= 256:
            _launch_gemv_splitk(
                x, weight, bias, out, dev_idx, dtype, x_align, 8, 16, 128, stream
            )
            return
        if k >= 512 and n <= 1024:
            if dtype == torch.float32:
                _launch_gemv_splitk(
                    x, weight, bias, out, dev_idx, dtype, x_align, 8, 16, 128, stream
                )
            else:
                _launch_gemm_splitk(
                    x,
                    weight,
                    bias,
                    out,
                    dev_idx,
                    dtype,
                    x_align,
                    8,
                    16,
                    16,
                    64,
                    2,
                    2,
                    stream,
                )
            return
        bm, bn, bk, nw, ns = 16, 16, 16, 2, 2
    elif n <= 256 and k >= 512:
        if m <= 64:
            _launch_gemm_splitk(
                x,
                weight,
                bias,
                out,
                dev_idx,
                dtype,
                x_align,
                8,
                16,
                16,
                64,
                2,
                2,
                stream,
            )
            return
        if dtype == torch.float32:
            _launch_gemm_splitk(
                x,
                weight,
                bias,
                out,
                dev_idx,
                dtype,
                x_align,
                8,
                64,
                32,
                16,
                4,
                2,
                stream,
            )
        else:
            _launch_gemm_splitk(
                x,
                weight,
                bias,
                out,
                dev_idx,
                dtype,
                x_align,
                4,
                32,
                64,
                16,
                4,
                1,
                stream,
            )
        return
    use_tf32x3 = False
    if dtype == torch.float32:
        use_tf32x3 = n > 256 and k >= 256
        if use_tf32x3:
            if m <= 1024:
                sk_bm = 32 if (m <= 128 and n < 2048) else 64
                _launch_gemm_splitk(
                    x,
                    weight,
                    bias,
                    out,
                    dev_idx,
                    dtype,
                    x_align,
                    4,
                    sk_bm,
                    64,
                    16,
                    4,
                    1,
                    stream,
                    use_tf32x3=True,
                )
                return
            bm, bn, bk, nw, ns = 64, 64, 16, 8, 1
        elif m <= 256:
            if k >= 1024 and n <= 1024:
                _launch_gemm_splitk(
                    x,
                    weight,
                    bias,
                    out,
                    dev_idx,
                    dtype,
                    x_align,
                    4,
                    32,
                    64,
                    16,
                    4,
                    1,
                    stream,
                )
                return
            bm, bn, bk, nw, ns = 32, 32, 16, 4, 1
        elif n <= 1024 and k >= 1024:
            bm, bn, bk, nw, ns = 64, 64, 16, 8, 2
        else:
            bm, bn, bk, nw, ns = 64, 64, 16, 4, 1
    else:
        if m <= 256:
            bm, bn, bk, nw, ns = 32, 32, 16, 4, 1
        elif n >= 2048:
            bm, bn, bk, nw, ns = 64, 128, 16, 8, 1
        else:
            bm, bn, bk, nw, ns = 64, 64, 16, 8, 1

    gemm_llc = (
        "-mtgpu-opt-level=1" if (dtype == torch.float32 and not use_tf32x3) else None
    )
    grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn), 1, 1)
    spec = (_stride_spec(sx_k), _stride_spec(sw_k), _stride_spec(sy_n))
    key = (
        "gemm",
        dev_idx,
        dtype,
        x_align,
        has_bias,
        bm,
        bn,
        bk,
        nw,
        ns,
        gemm_llc,
        use_tf32x3,
        spec,
    )
    cvals = (has_bias, bm, bn, bk, 8, use_tf32x3)
    _launch_one(
        key,
        _mthreads_gemm_kernel,
        grid,
        (x, weight, bias, out, m, n, k, sx_m, sx_k, sw_n, sw_k, sy_m, sy_n),
        {
            "HAS_BIAS": has_bias,
            "BM": bm,
            "BN": bn,
            "BK": bk,
            "GROUP_M": 8,
            "USE_TF32X3": use_tf32x3,
        },
        cvals,
        nw,
        num_stages=ns,
        llc_options=gemm_llc,
        stream=stream,
    )


# ---------------------------------------------------------------------------
# Conv1D kernels (Decode single-kernel, Small varlen, Parallel 2D prefill)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "intermediate_size",
        "num_sequences",
        "stride_w_i",
        "stride_w_k",
        "stride_state_slot",
        "stride_state_i",
        "stride_state_k",
    ]
)
def _mthreads_conv1d_varlen_kernel(
    PROJ,
    WEIGHT,
    BIAS,
    CONV_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    CONV_OUT,
    total_tokens,
    intermediate_size,
    num_sequences,
    stride_w_i,
    stride_w_k,
    stride_state_slot,
    stride_state_i,
    stride_state_k,
    HAS_BIAS: tl.constexpr,
    HAS_CONV_STATE: tl.constexpr,
    HAS_QUERY_START_LOC: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    IS_DECODE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Depthwise causal Conv1D for decode or small varlen prefill."""
    seq_id = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    channel_mask = channel < intermediate_size

    if IS_DECODE:
        seq_start = seq_id
        seq_end = seq_id + 1
    elif HAS_QUERY_START_LOC:
        seq_start = tl.load(QUERY_START_LOC + seq_id).to(tl.int32)
        seq_end = tl.load(QUERY_START_LOC + seq_id + 1).to(tl.int32)
    else:
        seq_start = 0
        seq_end = total_tokens

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    for token in range(seq_start, seq_end):
        acc = tl.zeros((BLOCK_I,), dtype=tl.float32)
        if HAS_BIAS:
            acc += tl.load(BIAS + channel, mask=channel_mask, other=0.0).to(tl.float32)

        for tap in tl.static_range(KERNEL_SIZE):
            source_token = token - (KERNEL_SIZE - 1 - tap)
            if source_token >= seq_start:
                value = tl.load(
                    PROJ + source_token * (2 * intermediate_size) + channel,
                    mask=channel_mask,
                    other=0.0,
                ).to(tl.float32)
            else:
                value = tl.full((BLOCK_I,), 0.0, dtype=tl.float32)
                if HAS_CONV_STATE:
                    if slot_valid and init_state:
                        history_idx = source_token - seq_start + KERNEL_SIZE - 1
                        value = tl.load(
                            CONV_STATE
                            + slot * stride_state_slot
                            + channel * stride_state_i
                            + history_idx * stride_state_k,
                            mask=channel_mask,
                            other=0.0,
                        ).to(tl.float32)

            weight = tl.load(
                WEIGHT + channel * stride_w_i + tap * stride_w_k,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
            acc += value * weight

        if APPLY_SILU:
            acc = acc / (1.0 + tl.exp(-acc))

        tl.store(
            CONV_OUT + token * intermediate_size + channel,
            acc.to(CONV_OUT.dtype.element_ty),
            mask=channel_mask,
        )

    if HAS_CONV_STATE:
        if slot_valid and (seq_end > seq_start):
            for j in tl.static_range(KERNEL_SIZE - 1):
                source_token = seq_end - (KERNEL_SIZE - 1) + j
                if source_token >= seq_start:
                    value = tl.load(
                        PROJ + source_token * (2 * intermediate_size) + channel,
                        mask=channel_mask,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    value = tl.full((BLOCK_I,), 0.0, dtype=tl.float32)
                    if init_state:
                        history_idx = source_token - seq_start + KERNEL_SIZE - 1
                        value = tl.load(
                            CONV_STATE
                            + slot * stride_state_slot
                            + channel * stride_state_i
                            + history_idx * stride_state_k,
                            mask=channel_mask,
                            other=0.0,
                        ).to(tl.float32)
                tl.store(
                    CONV_STATE
                    + slot * stride_state_slot
                    + channel * stride_state_i
                    + j * stride_state_k,
                    value.to(CONV_STATE.dtype.element_ty),
                    mask=channel_mask,
                )


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "intermediate_size",
        "num_sequences",
        "stride_w_i",
        "stride_w_k",
        "stride_state_slot",
        "stride_state_i",
        "stride_state_k",
    ]
)
def _mthreads_conv1d_prefill_kernel(
    PROJ,
    WEIGHT,
    BIAS,
    CONV_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    CONV_OUT,
    total_tokens,
    intermediate_size,
    num_sequences,
    stride_w_i,
    stride_w_k,
    stride_state_slot,
    stride_state_i,
    stride_state_k,
    HAS_BIAS: tl.constexpr,
    HAS_CONV_STATE: tl.constexpr,
    HAS_QUERY_START_LOC: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_I: tl.constexpr,
    LOG2_SEQS: tl.constexpr,
):
    """2D-tiled parallel causal Conv1D for prefill (reads CONV_STATE read-only)."""
    pid_t = tl.program_id(0)
    pid_i = tl.program_id(1)
    t_local = tl.arange(0, BLOCK_T)
    i_local = tl.arange(0, BLOCK_I)
    tok = pid_t * BLOCK_T + t_local
    channel = pid_i * BLOCK_I + i_local
    tok_mask = tok < total_tokens
    channel_mask = channel < intermediate_size

    if HAS_QUERY_START_LOC:
        lo = tl.zeros((BLOCK_T,), dtype=tl.int32)
        hi = tl.full((BLOCK_T,), num_sequences, dtype=tl.int32)
        for _ in tl.static_range(LOG2_SEQS):
            mid = (lo + hi + 1) >> 1
            qval = tl.load(
                QUERY_START_LOC + mid,
                mask=mid <= num_sequences,
                other=total_tokens + 1,
            ).to(tl.int32)
            cond = qval <= tok
            lo = tl.where(cond, mid, lo)
            hi = tl.where(cond, hi, mid - 1)
        seq_id = lo
        seq_start = tl.load(QUERY_START_LOC + seq_id, mask=tok_mask, other=0).to(
            tl.int32
        )
    else:
        seq_id = tl.zeros((BLOCK_T,), dtype=tl.int32)
        seq_start = tl.zeros((BLOCK_T,), dtype=tl.int32)

    if HAS_CONV_STATE:
        if HAS_CACHE_INDICES:
            slot = tl.load(
                CACHE_INDICES + seq_id, mask=tok_mask, other=NULL_BLOCK_ID
            ).to(tl.int32)
        else:
            slot = seq_id
        slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
        if HAS_INITIAL_STATE_PTR:
            init_state = tl.load(
                HAS_INITIAL_STATE + seq_id, mask=tok_mask, other=False
            ).to(tl.int1)
        else:
            init_state = tl.full((BLOCK_T,), INIT_ALL_TRUE, dtype=tl.int1)
        use_hist = slot_valid & init_state
    else:
        slot = tl.zeros((BLOCK_T,), dtype=tl.int32)
        use_hist = tl.zeros((BLOCK_T,), dtype=tl.int1)

    acc = tl.zeros((BLOCK_T, BLOCK_I), dtype=tl.float32)
    if HAS_BIAS:
        bias = tl.load(BIAS + channel, mask=channel_mask, other=0.0).to(tl.float32)
        acc += bias[None, :]

    for tap in tl.static_range(KERNEL_SIZE):
        source_token = tok - (KERNEL_SIZE - 1 - tap)
        from_proj = tok_mask & (source_token >= seq_start)
        val = tl.load(
            PROJ + source_token[:, None] * (2 * intermediate_size) + channel[None, :],
            mask=from_proj[:, None] & channel_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        if HAS_CONV_STATE:
            from_hist = tok_mask & (source_token < seq_start) & use_hist
            history_idx = source_token - seq_start + (KERNEL_SIZE - 1)
            hist_val = tl.load(
                CONV_STATE
                + slot[:, None] * stride_state_slot
                + channel[None, :] * stride_state_i
                + history_idx[:, None] * stride_state_k,
                mask=from_hist[:, None] & channel_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            val = tl.where(from_hist[:, None], hist_val, val)

        w = tl.load(
            WEIGHT + channel * stride_w_i + tap * stride_w_k,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        acc += val * w[None, :]

    if APPLY_SILU:
        acc = acc / (1.0 + tl.exp(-acc))

    tl.store(
        CONV_OUT + tok[:, None] * intermediate_size + channel[None, :],
        acc.to(CONV_OUT.dtype.element_ty),
        mask=tok_mask[:, None] & channel_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "intermediate_size",
        "stride_w_i",
        "stride_w_k",
        "stride_state_slot",
        "stride_state_i",
        "stride_state_k",
    ]
)
def _mthreads_conv1d_prefill_tiled_kernel(
    PROJ,
    WEIGHT,
    BIAS,
    CONV_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    CONV_OUT,
    total_tokens,
    intermediate_size,
    stride_w_i,
    stride_w_k,
    stride_state_slot,
    stride_state_i,
    stride_state_k,
    HAS_BIAS: tl.constexpr,
    HAS_CONV_STATE: tl.constexpr,
    HAS_QUERY_START_LOC: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    WRITE_CONV_STATE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NUM_SEQUENCES: tl.constexpr,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Per-sequence tiled causal Conv1D prefill with optional tail state writeback."""
    global_tile = tl.program_id(0)
    seq = 0
    if HAS_QUERY_START_LOC:
        if NUM_SEQUENCES > 1:
            seq_ids = tl.arange(0, BLOCK_SEQ)
            starts = tl.load(QUERY_START_LOC + seq_ids, seq_ids < NUM_SEQUENCES, 0)
            first_tiles = starts // BLOCK_T + seq_ids
            seq = tl.max(
                tl.where(
                    (seq_ids < NUM_SEQUENCES) & (first_tiles <= global_tile),
                    seq_ids,
                    0,
                ),
                0,
            )
        start = tl.load(QUERY_START_LOC + seq).to(tl.int32)
        end = tl.load(QUERY_START_LOC + seq + 1).to(tl.int32)
    else:
        start = 0
        end = total_tokens
    tile = global_tile - (start // BLOCK_T + seq)
    first_token = start + tile * BLOCK_T
    if first_token >= end:
        return

    token = first_token + tl.arange(0, BLOCK_T)
    channel = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    channel_mask = channel < intermediate_size
    mask = (token[:, None] < end) & channel_mask[None, :]

    slot_valid = False
    read_cache = False
    if HAS_CONV_STATE:
        slot = seq
        if HAS_CACHE_INDICES:
            slot = tl.load(CACHE_INDICES + seq).to(tl.int32)
        slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
        cache = CONV_STATE + slot * stride_state_slot + channel * stride_state_i
        if HAS_INITIAL_STATE_PTR:
            read_cache = slot_valid & tl.load(HAS_INITIAL_STATE + seq).to(tl.int1)
        else:
            read_cache = slot_valid & INIT_ALL_TRUE

    acc = tl.zeros((BLOCK_T, BLOCK_I), dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(BIAS + channel, mask=channel_mask, other=0.0).to(tl.float32)[
            None, :
        ]
    for tap in tl.static_range(KERNEL_SIZE):
        source = token + tap - (KERNEL_SIZE - 1)
        value = tl.load(
            PROJ + source[:, None] * (2 * intermediate_size) + channel[None, :],
            mask=mask & (source[:, None] >= start),
            other=0.0,
        ).to(tl.float32)
        if HAS_CONV_STATE and (HAS_INITIAL_STATE_PTR or INIT_ALL_TRUE):
            if tile == 0:
                history = source - start + (KERNEL_SIZE - 1)
                prior = tl.load(
                    cache[None, :] + history[:, None] * stride_state_k,
                    mask=mask & read_cache & (source[:, None] < start),
                    other=0.0,
                ).to(tl.float32)
                value = tl.where(source[:, None] < start, prior, value)
        weight = tl.load(
            WEIGHT + channel * stride_w_i + tap * stride_w_k,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        acc += value * weight[None, :]

    if APPLY_SILU:
        acc = acc / (1.0 + tl.exp(-acc))
    tl.store(
        CONV_OUT + token[:, None] * intermediate_size + channel[None, :],
        acc.to(CONV_OUT.dtype.element_ty),
        mask=mask,
    )

    if HAS_CONV_STATE and WRITE_CONV_STATE:
        if tile == 0 and slot_valid:
            for tap in tl.static_range(KERNEL_SIZE - 1):
                tail_token = end + tap - (KERNEL_SIZE - 1)
                tail_value = tl.load(
                    PROJ + tail_token * (2 * intermediate_size) + channel,
                    mask=channel_mask & (tail_token >= start),
                    other=0.0,
                )
                tl.store(
                    cache + tap * stride_state_k,
                    tail_value.to(CONV_STATE.dtype.element_ty),
                    mask=channel_mask,
                )


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "intermediate_size",
        "stride_state_slot",
        "stride_state_i",
        "stride_state_k",
    ]
)
def _mthreads_conv1d_state_update_kernel(
    PROJ,
    CONV_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    total_tokens,
    intermediate_size,
    stride_state_slot,
    stride_state_i,
    stride_state_k,
    HAS_QUERY_START_LOC: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Update Conv cache with the last K-1 input samples per sequence."""
    seq_id = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    channel_mask = channel < intermediate_size

    if HAS_QUERY_START_LOC:
        seq_start = tl.load(QUERY_START_LOC + seq_id).to(tl.int32)
        seq_end = tl.load(QUERY_START_LOC + seq_id + 1).to(tl.int32)
    else:
        seq_start = 0
        seq_end = total_tokens

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    if slot_valid and (seq_end > seq_start):
        for j in tl.static_range(KERNEL_SIZE - 1):
            source_token = seq_end - (KERNEL_SIZE - 1) + j
            if source_token >= seq_start:
                value = tl.load(
                    PROJ + source_token * (2 * intermediate_size) + channel,
                    mask=channel_mask,
                    other=0.0,
                ).to(tl.float32)
            else:
                value = tl.full((BLOCK_I,), 0.0, dtype=tl.float32)
                if init_state:
                    history_idx = source_token - seq_start + KERNEL_SIZE - 1
                    value = tl.load(
                        CONV_STATE
                        + slot * stride_state_slot
                        + channel * stride_state_i
                        + history_idx * stride_state_k,
                        mask=channel_mask,
                        other=0.0,
                    ).to(tl.float32)
            tl.store(
                CONV_STATE
                + slot * stride_state_slot
                + channel * stride_state_i
                + j * stride_state_k,
                value.to(CONV_STATE.dtype.element_ty),
                mask=channel_mask,
            )


# ---------------------------------------------------------------------------
# Fused 3-way RMSNorm kernel
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "stride_row",
        "eps",
        "w_dt",
        "w_bc",
        "off_b",
        "off_c",
    ]
)
def _mthreads_rms_norm_3way_kernel(
    X,
    DT_W,
    B_W,
    C_W,
    stride_row,
    stride_col,
    eps,
    w_dt,
    w_bc,
    off_b,
    off_c,
    HAS_DT_W: tl.constexpr,
    HAS_B_W: tl.constexpr,
    HAS_C_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused in-place RMSNorm for dt, B, and C segments across (tokens, 3)."""
    row = tl.program_id(0)
    seg = tl.program_id(1)
    col = tl.arange(0, BLOCK)

    if seg == 0:
        width = w_dt
        offset = 0
        has_w = HAS_DT_W
        w_ptr = DT_W
    elif seg == 1:
        width = w_bc
        offset = off_b
        has_w = HAS_B_W
        w_ptr = B_W
    else:
        width = w_bc
        offset = off_c
        has_w = HAS_C_W
        w_ptr = C_W

    mask = col < width
    ptr = X + row * stride_row + (offset + col) * stride_col
    x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    if has_w:
        gamma = tl.load(w_ptr + col, mask=mask, other=1.0).to(tl.float32)
    else:
        gamma = tl.full((BLOCK,), 1.0, dtype=tl.float32)
    tl.store(ptr, (x * inv_rms * gamma).to(X.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Selective Scan kernels (Small/Decode sequential + Large Chunked Parallel)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "intermediate_size",
        "time_step_rank",
        "params_width",
        "stride_dt_i",
        "stride_dt_r",
        "stride_a_i",
        "stride_a_s",
        "stride_state_slot",
        "stride_state_i",
        "stride_state_s",
    ]
)
def _mthreads_decode_scan_fused_dt_kernel(
    PROJ,
    CONV_OUT,
    SSM_PARAMS,
    DT_W,
    A,
    D,
    DT_BIAS,
    SSM_STATE,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    SCAN_OUT,
    intermediate_size,
    time_step_rank,
    params_width,
    stride_dt_i,
    stride_dt_r,
    stride_a_i,
    stride_a_s,
    stride_state_slot,
    stride_state_i,
    stride_state_s,
    HAS_DT_BIAS: tl.constexpr,
    HAS_SSM_STATE: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused dt_proj + single-step selective scan for small-batch decode."""
    seq_id = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    state_idx = tl.arange(0, BLOCK_S)
    channel_mask = channel < intermediate_size
    state_mask = state_idx < STATE_SIZE
    mask_is = channel_mask[:, None] & state_mask[None, :]

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    dt = tl.zeros((BLOCK_I,), dtype=tl.float32)
    for r0 in range(0, time_step_rank, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        rmask = r < time_step_rank
        xv = tl.load(SSM_PARAMS + seq_id * params_width + r, mask=rmask, other=0.0).to(
            tl.float32
        )
        wv = tl.load(
            DT_W + channel[:, None] * stride_dt_i + r[None, :] * stride_dt_r,
            mask=channel_mask[:, None] & rmask[None, :],
            other=0.0,
        ).to(tl.float32)
        dt += tl.sum(wv * xv[None, :], axis=1)

    if HAS_DT_BIAS:
        dt += tl.load(DT_BIAS + channel, mask=channel_mask, other=0.0).to(tl.float32)
    dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)

    state = tl.zeros((BLOCK_I, BLOCK_S), dtype=tl.float32)
    if HAS_SSM_STATE:
        if slot_valid and init_state:
            state = tl.load(
                SSM_STATE
                + slot * stride_state_slot
                + channel[:, None] * stride_state_i
                + state_idx[None, :] * stride_state_s,
                mask=mask_is,
                other=0.0,
            ).to(tl.float32)

    u = tl.load(
        CONV_OUT + seq_id * intermediate_size + channel,
        mask=channel_mask,
        other=0.0,
    ).to(tl.float32)
    a = tl.load(
        A + channel[:, None] * stride_a_i + state_idx[None, :] * stride_a_s,
        mask=mask_is,
        other=0.0,
    ).to(tl.float32)
    d = tl.load(D + channel, mask=channel_mask, other=0.0).to(tl.float32)
    b = tl.load(
        SSM_PARAMS + seq_id * params_width + time_step_rank + state_idx,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    c = tl.load(
        SSM_PARAMS + seq_id * params_width + time_step_rank + STATE_SIZE + state_idx,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)

    d_a = tl.exp(dt[:, None] * a)
    d_b = dt[:, None] * b[None, :]
    state = state * d_a + d_b * u[:, None]
    y = tl.sum(state * c[None, :], axis=1) + d * u

    gate = tl.load(
        PROJ + seq_id * (2 * intermediate_size) + intermediate_size + channel,
        mask=channel_mask,
        other=0.0,
    ).to(tl.float32)
    y = y * (gate / (1.0 + tl.exp(-gate)))
    tl.store(
        SCAN_OUT + seq_id * intermediate_size + channel,
        y.to(SCAN_OUT.dtype.element_ty),
        mask=channel_mask,
    )

    if HAS_SSM_STATE:
        if slot_valid:
            tl.store(
                SSM_STATE
                + slot * stride_state_slot
                + channel[:, None] * stride_state_i
                + state_idx[None, :] * stride_state_s,
                state.to(SSM_STATE.dtype.element_ty),
                mask=mask_is,
            )


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "intermediate_size",
        "num_sequences",
        "time_step_rank",
        "params_width",
        "stride_a_i",
        "stride_a_s",
        "stride_state_slot",
        "stride_state_i",
        "stride_state_s",
    ]
)
def _mthreads_selective_scan_varlen_kernel(
    PROJ,
    CONV_OUT,
    SSM_PARAMS,
    DT,
    A,
    D,
    DT_BIAS,
    SSM_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    SCAN_OUT,
    total_tokens,
    intermediate_size,
    num_sequences,
    time_step_rank,
    params_width,
    stride_a_i,
    stride_a_s,
    stride_state_slot,
    stride_state_i,
    stride_state_s,
    HAS_DT_BIAS: tl.constexpr,
    HAS_SSM_STATE: tl.constexpr,
    HAS_QUERY_START_LOC: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    IS_DECODE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Sequential recurrence per (sequence, channel tile) for decode & small prefill."""
    seq_id = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    state_idx = tl.arange(0, BLOCK_S)
    channel_mask = channel < intermediate_size
    state_mask = state_idx < STATE_SIZE

    if IS_DECODE:
        seq_start = seq_id
        seq_end = seq_id + 1
    elif HAS_QUERY_START_LOC:
        seq_start = tl.load(QUERY_START_LOC + seq_id).to(tl.int32)
        seq_end = tl.load(QUERY_START_LOC + seq_id + 1).to(tl.int32)
    else:
        seq_start = 0
        seq_end = total_tokens

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    state = tl.zeros((BLOCK_I, BLOCK_S), dtype=tl.float32)
    if HAS_SSM_STATE:
        if slot_valid and init_state:
            state = tl.load(
                SSM_STATE
                + slot * stride_state_slot
                + channel[:, None] * stride_state_i
                + state_idx[None, :] * stride_state_s,
                mask=channel_mask[:, None] & state_mask[None, :],
                other=0.0,
            ).to(tl.float32)

    a = tl.load(
        A + channel[:, None] * stride_a_i + state_idx[None, :] * stride_a_s,
        mask=channel_mask[:, None] & state_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    d = tl.load(D + channel, mask=channel_mask, other=0.0).to(tl.float32)

    for token in range(seq_start, seq_end):
        u = tl.load(
            CONV_OUT + token * intermediate_size + channel,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        dt = tl.load(
            DT + token * intermediate_size + channel, mask=channel_mask, other=0.0
        ).to(tl.float32)
        if HAS_DT_BIAS:
            dt += tl.load(DT_BIAS + channel, mask=channel_mask, other=0.0).to(
                tl.float32
            )
        dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)

        b = tl.load(
            SSM_PARAMS + token * params_width + time_step_rank + state_idx,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)
        c = tl.load(
            SSM_PARAMS + token * params_width + time_step_rank + STATE_SIZE + state_idx,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)

        d_a = tl.exp(dt[:, None] * a)
        d_b = dt[:, None] * b[None, :]
        state = state * d_a + d_b * u[:, None]
        y = tl.sum(state * c[None, :], axis=1) + d * u

        gate = tl.load(
            PROJ + token * (2 * intermediate_size) + intermediate_size + channel,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        y = y * (gate / (1.0 + tl.exp(-gate)))
        tl.store(
            SCAN_OUT + token * intermediate_size + channel,
            y.to(SCAN_OUT.dtype.element_ty),
            mask=channel_mask,
        )

    if HAS_SSM_STATE:
        if slot_valid and (seq_end > seq_start):
            tl.store(
                SSM_STATE
                + slot * stride_state_slot
                + channel[:, None] * stride_state_i
                + state_idx[None, :] * stride_state_s,
                state.to(SSM_STATE.dtype.element_ty),
                mask=channel_mask[:, None] & state_mask[None, :],
            )


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "intermediate_size",
        "time_step_rank",
        "params_width",
        "stride_a_i",
        "stride_a_s",
        "num_chunks_total",
    ]
)
def _mthreads_scan_p1_kernel(
    CONV_OUT,
    SSM_PARAMS,
    DT,
    A,
    DT_BIAS,
    QUERY_START_LOC,
    CHUNK_A,
    CHUNK_B,
    total_tokens,
    intermediate_size,
    time_step_rank,
    params_width,
    stride_a_i,
    stride_a_s,
    num_chunks_total,
    HAS_DT_BIAS: tl.constexpr,
    HAS_QUERY_START_LOC: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_I: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    """Pass 1 of 3-pass parallel chunk scan: per-chunk (prod_a, acc_b) summary."""
    cid = tl.program_id(0)
    pid_i = tl.program_id(1)
    seq = tl.program_id(2)
    if HAS_QUERY_START_LOC:
        s_start = tl.load(QUERY_START_LOC + seq).to(tl.int32)
        s_end = tl.load(QUERY_START_LOC + seq + 1).to(tl.int32)
    else:
        s_start = 0
        s_end = total_tokens
    c_start = s_start + cid * CHUNK_SIZE
    if c_start >= s_end:
        return
    c_end = tl.minimum(c_start + CHUNK_SIZE, s_end)

    channel = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    state_idx = tl.arange(0, BLOCK_S)
    cm = channel < intermediate_size
    sm = state_idx < STATE_SIZE
    cs_mask = cm[:, None] & sm[None, :]

    a = tl.load(
        A + channel[:, None] * stride_a_i + state_idx[None, :] * stride_a_s,
        mask=cs_mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_DT_BIAS:
        dt_bias = tl.load(DT_BIAS + channel, mask=cm, other=0.0).to(tl.float32)

    prod_a = tl.full((BLOCK_I, BLOCK_S), 1.0, dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_I, BLOCK_S), dtype=tl.float32)
    for tok in range(c_start, c_end):
        u = tl.load(
            CONV_OUT + tok * intermediate_size + channel, mask=cm, other=0.0
        ).to(tl.float32)
        dt = tl.load(DT + tok * intermediate_size + channel, mask=cm, other=0.0).to(
            tl.float32
        )
        if HAS_DT_BIAS:
            dt += dt_bias
        dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)
        b = tl.load(
            SSM_PARAMS + tok * params_width + time_step_rank + state_idx,
            mask=sm,
            other=0.0,
        ).to(tl.float32)
        da = tl.exp(dt[:, None] * a)
        db = (dt[:, None] * b[None, :]) * u[:, None]
        prod_a = prod_a * da
        acc_b = acc_b * da + db

    off = (
        (seq * num_chunks_total + cid) * intermediate_size + channel[:, None]
    ) * STATE_SIZE + state_idx[None, :]
    tl.store(CHUNK_A + off, prod_a, mask=cs_mask)
    tl.store(CHUNK_B + off, acc_b, mask=cs_mask)


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "intermediate_size",
        "num_chunks_total",
        "stride_state_slot",
        "stride_state_i",
        "stride_state_s",
    ]
)
def _mthreads_scan_p2_kernel(
    CHUNK_A,
    CHUNK_B,
    CHUNK_IN,
    SSM_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    total_tokens,
    intermediate_size,
    num_chunks_total,
    stride_state_slot,
    stride_state_i,
    stride_state_s,
    HAS_SSM_STATE: tl.constexpr,
    HAS_QUERY_START_LOC: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_I: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    """Pass 2 of 3-pass parallel chunk scan: prefix across chunks & update state."""
    seq = tl.program_id(0)
    pid_i = tl.program_id(1)
    if HAS_QUERY_START_LOC:
        s_start = tl.load(QUERY_START_LOC + seq).to(tl.int32)
        s_end = tl.load(QUERY_START_LOC + seq + 1).to(tl.int32)
    else:
        s_start = 0
        s_end = total_tokens
    nchunks = tl.cdiv(tl.maximum(s_end - s_start, 0), CHUNK_SIZE)

    channel = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    state_idx = tl.arange(0, BLOCK_S)
    cm = channel < intermediate_size
    sm = state_idx < STATE_SIZE
    cs_mask = cm[:, None] & sm[None, :]

    state = tl.zeros((BLOCK_I, BLOCK_S), dtype=tl.float32)
    slot_valid = False
    if HAS_SSM_STATE:
        slot = seq
        if HAS_CACHE_INDICES:
            slot = tl.load(CACHE_INDICES + seq).to(tl.int32)
        slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
        state_ptr = (
            SSM_STATE
            + slot * stride_state_slot
            + channel[:, None] * stride_state_i
            + state_idx[None, :] * stride_state_s
        )
        init_state = INIT_ALL_TRUE
        if HAS_INITIAL_STATE_PTR:
            init_state = tl.load(HAS_INITIAL_STATE + seq).to(tl.int1)
        if slot_valid and init_state:
            state = tl.load(state_ptr, mask=cs_mask, other=0.0).to(tl.float32)

    for cid in range(0, nchunks):
        off = (
            (seq * num_chunks_total + cid) * intermediate_size + channel[:, None]
        ) * STATE_SIZE + state_idx[None, :]
        tl.store(CHUNK_IN + off, state, mask=cs_mask)
        pa = tl.load(CHUNK_A + off, mask=cs_mask, other=1.0)
        pb = tl.load(CHUNK_B + off, mask=cs_mask, other=0.0)
        state = state * pa + pb

    if HAS_SSM_STATE:
        if slot_valid and nchunks > 0:
            tl.store(state_ptr, state.to(SSM_STATE.dtype.element_ty), mask=cs_mask)


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "intermediate_size",
        "time_step_rank",
        "params_width",
        "stride_a_i",
        "stride_a_s",
        "num_chunks_total",
    ]
)
def _mthreads_scan_p3_kernel(
    PROJ,
    CONV_OUT,
    SSM_PARAMS,
    DT,
    A,
    D,
    DT_BIAS,
    QUERY_START_LOC,
    CHUNK_IN,
    SCAN_OUT,
    total_tokens,
    intermediate_size,
    time_step_rank,
    params_width,
    stride_a_i,
    stride_a_s,
    num_chunks_total,
    HAS_DT_BIAS: tl.constexpr,
    HAS_QUERY_START_LOC: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_I: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    """Pass 3 of 3-pass parallel chunk scan: emit chunk outputs in parallel."""
    cid = tl.program_id(0)
    pid_i = tl.program_id(1)
    seq = tl.program_id(2)
    if HAS_QUERY_START_LOC:
        s_start = tl.load(QUERY_START_LOC + seq).to(tl.int32)
        s_end = tl.load(QUERY_START_LOC + seq + 1).to(tl.int32)
    else:
        s_start = 0
        s_end = total_tokens
    c_start = s_start + cid * CHUNK_SIZE
    if c_start >= s_end:
        return
    c_end = tl.minimum(c_start + CHUNK_SIZE, s_end)

    channel = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    state_idx = tl.arange(0, BLOCK_S)
    cm = channel < intermediate_size
    sm = state_idx < STATE_SIZE
    cs_mask = cm[:, None] & sm[None, :]

    off = (
        (seq * num_chunks_total + cid) * intermediate_size + channel[:, None]
    ) * STATE_SIZE + state_idx[None, :]
    state = tl.load(CHUNK_IN + off, mask=cs_mask, other=0.0)
    a = tl.load(
        A + channel[:, None] * stride_a_i + state_idx[None, :] * stride_a_s,
        mask=cs_mask,
        other=0.0,
    ).to(tl.float32)
    d = tl.load(D + channel, mask=cm, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        dt_bias = tl.load(DT_BIAS + channel, mask=cm, other=0.0).to(tl.float32)

    for tok in range(c_start, c_end):
        u = tl.load(
            CONV_OUT + tok * intermediate_size + channel, mask=cm, other=0.0
        ).to(tl.float32)
        dt = tl.load(DT + tok * intermediate_size + channel, mask=cm, other=0.0).to(
            tl.float32
        )
        if HAS_DT_BIAS:
            dt += dt_bias
        dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)
        bc = tok * params_width + time_step_rank + state_idx
        b = tl.load(SSM_PARAMS + bc, mask=sm, other=0.0).to(tl.float32)
        c = tl.load(SSM_PARAMS + bc + STATE_SIZE, mask=sm, other=0.0).to(tl.float32)
        state = (
            state * tl.exp(dt[:, None] * a) + (dt[:, None] * b[None, :]) * u[:, None]
        )
        y = tl.sum(state * c[None, :], axis=1) + d * u
        gate = tl.load(
            PROJ + tok * (2 * intermediate_size) + intermediate_size + channel,
            mask=cm,
            other=0.0,
        ).to(tl.float32)
        y = y * (gate / (1.0 + tl.exp(-gate)))
        tl.store(
            SCAN_OUT + tok * intermediate_size + channel,
            y.to(SCAN_OUT.dtype.element_ty),
            mask=cm,
        )


@triton.jit
def _ssm_scan_combine(a_l, b_l, a_r, b_r):
    return a_r * a_l, a_r * b_l + b_r


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "intermediate_size",
        "time_step_rank",
        "params_width",
        "stride_a_i",
        "stride_a_s",
        "stride_state_slot",
        "stride_state_i",
        "stride_state_s",
    ]
)
def _mthreads_scan_chunked_single_kernel(
    PROJ,
    CONV_OUT,
    SSM_PARAMS,
    DT,
    A,
    D,
    DT_BIAS,
    SSM_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    SCAN_OUT,
    total_tokens,
    intermediate_size,
    time_step_rank,
    params_width,
    stride_a_i,
    stride_a_s,
    stride_state_slot,
    stride_state_i,
    stride_state_s,
    HAS_DT_BIAS: tl.constexpr,
    HAS_SSM_STATE: tl.constexpr,
    HAS_QUERY_START_LOC: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Single-kernel chunked associative scan carrying FP32 state in registers."""
    seq_id = tl.program_id(0)
    if HAS_QUERY_START_LOC:
        seq_start = tl.load(QUERY_START_LOC + seq_id).to(tl.int32)
        seq_end = tl.load(QUERY_START_LOC + seq_id + 1).to(tl.int32)
    else:
        seq_start = 0
        seq_end = total_tokens
    if seq_end <= seq_start:
        return

    channel = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    state_idx = tl.arange(0, BLOCK_S)
    channel_mask = channel < intermediate_size
    state_mask = state_idx < STATE_SIZE
    mask_is = channel_mask[:, None] & state_mask[None, :]

    slot = seq_id
    slot_valid = False
    state = tl.zeros((BLOCK_I, BLOCK_S), dtype=tl.float32)
    if HAS_SSM_STATE:
        if HAS_CACHE_INDICES:
            slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
        slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
        if HAS_INITIAL_STATE_PTR:
            init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)
        else:
            init_state = INIT_ALL_TRUE
        if slot_valid and init_state:
            state = tl.load(
                SSM_STATE
                + slot * stride_state_slot
                + channel[:, None] * stride_state_i
                + state_idx[None, :] * stride_state_s,
                mask=mask_is,
                other=0.0,
            ).to(tl.float32)

    a = tl.load(
        A + channel[:, None] * stride_a_i + state_idx[None, :] * stride_a_s,
        mask=mask_is,
        other=0.0,
    ).to(tl.float32)
    d = tl.load(D + channel, mask=channel_mask, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        dt_bias = tl.load(DT_BIAS + channel, mask=channel_mask, other=0.0).to(
            tl.float32
        )

    t_offs = tl.arange(0, BLOCK_T)
    for base in range(seq_start, seq_end, BLOCK_T):
        tok = base + t_offs
        t_mask = tok < seq_end
        tc_mask = t_mask[:, None] & channel_mask[None, :]
        ts_mask = t_mask[:, None] & state_mask[None, :]
        tc = tok[:, None] * intermediate_size + channel[None, :]

        u = tl.load(CONV_OUT + tc, mask=tc_mask, other=0.0).to(tl.float32)
        dt = tl.load(DT + tc, mask=tc_mask, other=0.0).to(tl.float32)
        if HAS_DT_BIAS:
            dt += dt_bias[None, :]
        dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)
        dt = tl.where(t_mask[:, None], dt, 0.0)

        bc = tok[:, None] * params_width + time_step_rank + state_idx[None, :]
        b = tl.load(SSM_PARAMS + bc, mask=ts_mask, other=0.0).to(tl.float32)
        c = tl.load(SSM_PARAMS + bc + STATE_SIZE, mask=ts_mask, other=0.0).to(
            tl.float32
        )

        alpha = tl.where(
            t_mask[:, None, None], tl.exp(dt[:, :, None] * a[None, :, :]), 1.0
        )
        beta = dt[:, :, None] * b[:, None, :] * u[:, :, None]
        alpha, beta = tl.associative_scan((alpha, beta), 0, _ssm_scan_combine)
        states = alpha * state[None, :, :] + beta
        y = tl.sum(states * c[:, None, :], axis=2) + d[None, :] * u
        gate = tl.load(
            PROJ
            + tok[:, None] * (2 * intermediate_size)
            + intermediate_size
            + channel[None, :],
            mask=tc_mask,
            other=0.0,
        ).to(tl.float32)
        y = y * (gate / (1.0 + tl.exp(-gate)))
        tl.store(SCAN_OUT + tc, y.to(SCAN_OUT.dtype.element_ty), mask=tc_mask)
        state = tl.sum(
            tl.where(t_offs[:, None, None] == (BLOCK_T - 1), states, 0.0), axis=0
        )

    if HAS_SSM_STATE:
        if slot_valid:
            tl.store(
                SSM_STATE
                + slot * stride_state_slot
                + channel[:, None] * stride_state_i
                + state_idx[None, :] * stride_state_s,
                state.to(SSM_STATE.dtype.element_ty),
                mask=mask_is,
            )


def mamba_mixer(
    hidden_states: torch.Tensor,
    in_proj_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    x_proj_weight: torch.Tensor,
    dt_proj_weight: torch.Tensor,
    A: torch.Tensor,
    D: torch.Tensor,
    out_proj_weight: torch.Tensor,
    *,
    in_proj_bias: torch.Tensor | None = None,
    conv1d_bias: torch.Tensor | None = None,
    dt_proj_bias: torch.Tensor | None = None,
    out_proj_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    ssm_state: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    dt_norm_weight: torch.Tensor | None = None,
    b_norm_weight: torch.Tensor | None = None,
    c_norm_weight: torch.Tensor | None = None,
    use_rms_norm: bool = False,
    rms_norm_eps: float = 1e-5,
    activation: str | None = "silu",
    is_decode: bool = False,
    output: torch.Tensor | None = None,
    num_actual_tokens: int | None = None,
    null_block_id: int = 0,
) -> torch.Tensor:
    """Run the Mamba-1 mixer on Moore Threads MTT S5000."""
    logger.debug("GEMS_MTHREADS MAMBA_MIXER")
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must have shape [total_tokens, hidden_size]")
    dtype = hidden_states.dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(
            "mamba_mixer supports FP16, BF16 and FP32 activations only"
        )
    if activation not in (None, "silu", "swish", True):
        raise NotImplementedError(f"unsupported activation: {activation}")
    if is_decode and query_start_loc is not None:
        raise ValueError("query_start_loc must be omitted when is_decode=True")

    padded_tokens, hidden_size = hidden_states.shape
    if num_actual_tokens is None:
        total_tokens = padded_tokens
    else:
        if isinstance(num_actual_tokens, bool) or not isinstance(
            num_actual_tokens, int
        ):
            raise TypeError("num_actual_tokens must be an int or None")
        if not 0 <= num_actual_tokens <= padded_tokens:
            raise ValueError(
                f"num_actual_tokens must be in [0, {padded_tokens}], "
                f"got {num_actual_tokens}"
            )
        total_tokens = num_actual_tokens

    dev = hidden_states.device
    if output is not None:
        if output.ndim != 2 or output.shape[1] != hidden_size:
            raise ValueError(
                "output must have shape [>=num_actual_tokens, hidden_size]"
            )
        if output.shape[0] < total_tokens:
            raise ValueError("output has fewer rows than num_actual_tokens")
        if output.dtype != dtype:
            raise ValueError("output dtype must match hidden_states dtype")
        if output.device != dev:
            raise ValueError("output and hidden_states must be on the same device")

    if total_tokens == 0:
        if output is not None:
            return output
        return torch.empty((0, hidden_size), device=dev, dtype=dtype)

    if total_tokens < padded_tokens:
        hidden_states = hidden_states[:total_tokens]

    if (
        in_proj_weight.ndim != 2
        or in_proj_weight.shape[1] != hidden_size
        or in_proj_weight.shape[0] % 2
    ):
        raise ValueError(
            "in_proj_weight must have shape [2 * intermediate_size, hidden_size]"
        )
    intermediate_size = in_proj_weight.shape[0] // 2

    if conv1d_weight.ndim == 3:
        if conv1d_weight.shape[1] != 1:
            raise ValueError("3D conv1d_weight must have shape [I, 1, K]")
        kernel_size = conv1d_weight.shape[2]
        conv_w_stride_i = conv1d_weight.stride(0)
        conv_w_stride_k = conv1d_weight.stride(2)
    elif conv1d_weight.ndim == 2:
        kernel_size = conv1d_weight.shape[1]
        conv_w_stride_i = conv1d_weight.stride(0)
        conv_w_stride_k = conv1d_weight.stride(1)
    else:
        raise ValueError("conv1d_weight must be [I, K] or [I, 1, K]")
    if conv1d_weight.shape[0] != intermediate_size:
        raise ValueError("conv1d_weight dimensions do not match intermediate_size")
    if not 2 <= kernel_size <= 7:
        raise NotImplementedError(
            "vLLM-compatible causal Conv1D currently requires kernel_size in [2, 7]"
        )

    if x_proj_weight.ndim != 2 or x_proj_weight.shape[1] != intermediate_size:
        raise ValueError("x_proj_weight must have shape [R + 2*S, intermediate_size]")
    if dt_proj_weight.ndim != 2 or dt_proj_weight.shape[0] != intermediate_size:
        raise ValueError("dt_proj_weight must have shape [intermediate_size, R]")
    time_step_rank = dt_proj_weight.shape[1]
    if (x_proj_weight.shape[0] - time_step_rank) % 2:
        raise ValueError("x_proj_weight output dimension must equal R + 2*S")
    state_size = (x_proj_weight.shape[0] - time_step_rank) // 2
    if state_size < 1 or state_size > 64:
        raise NotImplementedError(
            "state_size must be in [1, 64] for this first Triton path"
        )
    if A.shape != (intermediate_size, state_size) or D.shape != (intermediate_size,):
        raise ValueError("A or D shape does not match intermediate_size/state_size")
    if out_proj_weight.shape != (hidden_size, intermediate_size):
        raise ValueError(
            "out_proj_weight must have shape [hidden_size, intermediate_size]"
        )

    if in_proj_bias is not None and in_proj_bias.shape != (2 * intermediate_size,):
        raise ValueError(f"in_proj_bias must have shape {(2 * intermediate_size,)}")
    if conv1d_bias is not None and conv1d_bias.shape != (intermediate_size,):
        raise ValueError(f"conv1d_bias must have shape {(intermediate_size,)}")
    if dt_proj_bias is not None:
        if dt_proj_bias.shape != (intermediate_size,):
            raise ValueError(f"dt_proj_bias must have shape {(intermediate_size,)}")
        if dt_proj_bias.dtype != torch.float32:
            raise ValueError("dt_proj_bias must be FP32, matching vLLM scan bias path")
    if out_proj_bias is not None and out_proj_bias.shape != (hidden_size,):
        raise ValueError(f"out_proj_bias must have shape {(hidden_size,)}")
    if A.dtype != torch.float32 or D.dtype != torch.float32:
        raise ValueError("A and D must be FP32")

    if is_decode:
        num_sequences = total_tokens
    elif query_start_loc is None:
        num_sequences = 1
    else:
        if query_start_loc.ndim != 1 or query_start_loc.dtype != torch.int32:
            raise ValueError("query_start_loc must be a 1D int32 tensor")
        num_sequences = query_start_loc.shape[0] - 1
        if num_sequences < 1:
            raise ValueError("query_start_loc must contain at least two entries")

    has_cache = conv_state is not None or ssm_state is not None
    if (conv_state is None) != (ssm_state is None):
        raise ValueError(
            "conv_state and ssm_state must either both be provided or both be omitted"
        )
    if has_cache:
        if conv_state.ndim != 3 or conv_state.shape[1:] != (
            intermediate_size,
            kernel_size - 1,
        ):
            raise ValueError("conv_state must have shape [cache_slots, I, K-1]")
        if ssm_state.ndim != 3 or ssm_state.shape[1:] != (
            intermediate_size,
            state_size,
        ):
            raise ValueError("ssm_state must have shape [cache_slots, I, S]")
        if conv_state.shape[0] != ssm_state.shape[0]:
            raise ValueError(
                "conv_state and ssm_state must have the same number of cache slots"
            )
        allowed_state_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        if (
            conv_state.dtype not in allowed_state_dtypes
            or ssm_state.dtype not in allowed_state_dtypes
        ):
            raise NotImplementedError(
                "conv_state and ssm_state must be FP16, BF16, or FP32"
            )
        if conv_state.dtype not in (dtype, torch.float32):
            raise NotImplementedError(
                "conv_state dtype must match hidden_states or be FP32"
            )
        if cache_indices is None and null_block_id == 0:
            raise ValueError(
                "cache_indices must be provided when using vLLM NULL_BLOCK_ID=0"
            )
        if conv_state.device != dev or ssm_state.device != dev:
            raise ValueError(
                "conv_state/ssm_state and hidden_states must be on the same device"
            )
    elif cache_indices is not None or has_initial_state is not None:
        raise ValueError(
            "cache_indices/has_initial_state require conv_state and ssm_state"
        )

    if cache_indices is not None:
        if (
            cache_indices.shape != (num_sequences,)
            or cache_indices.dtype != torch.int32
        ):
            raise ValueError("cache_indices must be int32 with shape [num_sequences]")
        if cache_indices.device != dev or not cache_indices.is_contiguous():
            raise ValueError("cache_indices must be contiguous on the same device")
    if has_initial_state is not None:
        if (
            has_initial_state.shape != (num_sequences,)
            or has_initial_state.dtype != torch.bool
        ):
            raise ValueError(
                "has_initial_state must be bool with shape [num_sequences]"
            )
        if has_initial_state.device != dev or not has_initial_state.is_contiguous():
            raise ValueError("has_initial_state must be contiguous on the same device")
    if query_start_loc is not None:
        if query_start_loc.device != dev or not query_start_loc.is_contiguous():
            raise ValueError("query_start_loc must be contiguous on the same device")

    if not (
        hidden_states.is_contiguous()
        and in_proj_weight.is_contiguous()
        and conv1d_weight.is_contiguous()
        and x_proj_weight.is_contiguous()
        and dt_proj_weight.is_contiguous()
        and A.is_contiguous()
        and D.is_contiguous()
        and out_proj_weight.is_contiguous()
    ):
        raise ValueError(
            "input/weight tensors must be contiguous in this implementation"
        )

    if (
        in_proj_weight.device != dev
        or conv1d_weight.device != dev
        or x_proj_weight.device != dev
        or dt_proj_weight.device != dev
        or A.device != dev
        or D.device != dev
        or out_proj_weight.device != dev
    ):
        raise ValueError("weights and hidden_states must be on the same device")

    if (
        in_proj_weight.dtype != dtype
        or conv1d_weight.dtype != dtype
        or x_proj_weight.dtype != dtype
        or dt_proj_weight.dtype != dtype
        or out_proj_weight.dtype != dtype
    ):
        raise ValueError("weight dtypes must match hidden_states dtype")

    for name, bias_t in (
        ("in_proj_bias", in_proj_bias),
        ("conv1d_bias", conv1d_bias),
        ("dt_proj_bias", dt_proj_bias),
        ("out_proj_bias", out_proj_bias),
    ):
        if bias_t is not None:
            if bias_t.device != dev or not bias_t.is_contiguous():
                raise ValueError(f"{name} must be contiguous on the same device")

    if use_rms_norm:
        if (
            (
                dt_norm_weight is not None
                and (
                    dt_norm_weight.numel() != time_step_rank
                    or not dt_norm_weight.is_contiguous()
                    or dt_norm_weight.device != dev
                )
            )
            or (
                b_norm_weight is not None
                and (
                    b_norm_weight.numel() != state_size
                    or not b_norm_weight.is_contiguous()
                    or b_norm_weight.device != dev
                )
            )
            or (
                c_norm_weight is not None
                and (
                    c_norm_weight.numel() != state_size
                    or not c_norm_weight.is_contiguous()
                    or c_norm_weight.device != dev
                )
            )
        ):
            raise ValueError(
                "RMSNorm weights must be contiguous on the same device with valid width"
            )
    elif (
        dt_norm_weight is not None
        or b_norm_weight is not None
        or c_norm_weight is not None
    ):
        raise ValueError("norm weights were supplied but use_rms_norm=False")

    dev_idx = dev.index if dev.index is not None else torch_device_fn.current_device()
    stream = _current_stream(dev_idx)
    x_align = (hidden_states.data_ptr() & 15) == 0

    fuse_decode_dt = is_decode and total_tokens <= 16
    params_width = time_step_rank + 2 * state_size
    if fuse_decode_dt:
        projected, conv_out, ssm_params, scan_out = _alloc_scratch(
            dev,
            dev_idx,
            stream,
            (
                ((total_tokens, 2 * intermediate_size), dtype),
                ((total_tokens, intermediate_size), dtype),
                ((total_tokens, params_width), dtype),
                ((total_tokens, intermediate_size), dtype),
            ),
        )
        dt = None
    else:
        projected, conv_out, ssm_params, dt, scan_out = _alloc_scratch(
            dev,
            dev_idx,
            stream,
            (
                ((total_tokens, 2 * intermediate_size), dtype),
                ((total_tokens, intermediate_size), dtype),
                ((total_tokens, params_width), dtype),
                ((total_tokens, intermediate_size), dtype),
                ((total_tokens, intermediate_size), dtype),
            ),
        )
    if output is None:
        output = torch.empty((total_tokens, hidden_size), device=dev, dtype=dtype)

    has_qsl = query_start_loc is not None
    has_cache_indices = cache_indices is not None
    has_init_ptr = has_initial_state is not None
    init_all_true = has_cache and is_decode and has_initial_state is None
    apply_silu = activation in ("silu", "swish", True)
    block_s = triton.next_power_of_2(state_size)
    cs_dtype = conv_state.dtype if has_cache else None
    ss_dtype = ssm_state.dtype if has_cache else None
    cs_align = ((conv_state.data_ptr() & 15) == 0) if has_cache else False
    ss_align = ((ssm_state.data_ptr() & 15) == 0) if has_cache else False
    has_conv_bias = conv1d_bias is not None
    has_dt_bias = dt_proj_bias is not None

    cs_s0 = conv_state.stride(0) if has_cache else 0
    cs_s1 = conv_state.stride(1) if has_cache else 0
    cs_s2 = conv_state.stride(2) if has_cache else 0
    ss_s0 = ssm_state.stride(0) if has_cache else 0
    ss_s1 = ssm_state.stride(1) if has_cache else 0
    ss_s2 = ssm_state.stride(2) if has_cache else 0

    # 1. in_proj
    _linear_mthreads(
        hidden_states,
        in_proj_weight,
        in_proj_bias,
        projected,
        dev_idx,
        dtype,
        x_align,
        stream,
    )

    # 2. Causal Conv1D
    if is_decode or total_tokens <= 64:
        cvals = (
            has_conv_bias,
            has_cache,
            has_qsl,
            has_cache_indices,
            has_init_ptr,
            init_all_true,
            is_decode,
            apply_silu,
            null_block_id,
            kernel_size,
            _CONV_BLOCK_I_DECODE,
        )
        key = ("conv1d_varlen", dev_idx, dtype, cs_dtype, cs_align, cvals)
        grid = (
            num_sequences,
            (intermediate_size + _CONV_BLOCK_I_DECODE - 1) // _CONV_BLOCK_I_DECODE,
            1,
        )
        args = (
            projected,
            conv1d_weight,
            conv1d_bias,
            conv_state,
            query_start_loc,
            cache_indices,
            has_initial_state,
            conv_out,
            total_tokens,
            intermediate_size,
            num_sequences,
            conv_w_stride_i,
            conv_w_stride_k,
            cs_s0,
            cs_s1,
            cs_s2,
        )
        kwargs = {
            "HAS_BIAS": has_conv_bias,
            "HAS_CONV_STATE": has_cache,
            "HAS_QUERY_START_LOC": has_qsl,
            "HAS_CACHE_INDICES": has_cache_indices,
            "HAS_INITIAL_STATE_PTR": has_init_ptr,
            "INIT_ALL_TRUE": init_all_true,
            "IS_DECODE": is_decode,
            "APPLY_SILU": apply_silu,
            "NULL_BLOCK_ID": null_block_id,
            "KERNEL_SIZE": kernel_size,
            "BLOCK_I": _CONV_BLOCK_I_DECODE,
        }
        _launch_one(
            key,
            _mthreads_conv1d_varlen_kernel,
            grid,
            args,
            kwargs,
            cvals,
            2,
            stream=stream,
        )
    else:
        use_tiled_conv = total_tokens >= 256 and num_sequences <= 16
        write_conv_state = has_cache and not has_init_ptr and not init_all_true
        if use_tiled_conv:
            block_i, block_t = 128, 16
            block_seq = triton.next_power_of_2(num_sequences)
            cvals = (
                has_conv_bias,
                has_cache,
                has_qsl,
                has_cache_indices,
                has_init_ptr,
                init_all_true,
                write_conv_state,
                apply_silu,
                null_block_id,
                kernel_size,
                num_sequences,
                block_seq,
                block_i,
                block_t,
            )
            key = ("conv1d_prefill_tiled", dev_idx, dtype, cs_dtype, cs_align, cvals)
            grid = (
                triton.cdiv(total_tokens, block_t) + num_sequences - 1,
                triton.cdiv(intermediate_size, block_i),
                1,
            )
            args = (
                projected,
                conv1d_weight,
                conv1d_bias,
                conv_state,
                query_start_loc,
                cache_indices,
                has_initial_state,
                conv_out,
                total_tokens,
                intermediate_size,
                conv_w_stride_i,
                conv_w_stride_k,
                cs_s0,
                cs_s1,
                cs_s2,
            )
            kwargs = {
                "HAS_BIAS": has_conv_bias,
                "HAS_CONV_STATE": has_cache,
                "HAS_QUERY_START_LOC": has_qsl,
                "HAS_CACHE_INDICES": has_cache_indices,
                "HAS_INITIAL_STATE_PTR": has_init_ptr,
                "INIT_ALL_TRUE": init_all_true,
                "WRITE_CONV_STATE": write_conv_state,
                "APPLY_SILU": apply_silu,
                "NULL_BLOCK_ID": null_block_id,
                "KERNEL_SIZE": kernel_size,
                "NUM_SEQUENCES": num_sequences,
                "BLOCK_SEQ": block_seq,
                "BLOCK_I": block_i,
                "BLOCK_T": block_t,
            }
            _launch_one(
                key,
                _mthreads_conv1d_prefill_tiled_kernel,
                grid,
                args,
                kwargs,
                cvals,
                4,
                stream=stream,
            )
        else:
            has_multi_seq = has_qsl and (num_sequences > 1)
            log2_seqs = max(1, num_sequences.bit_length())
            cvals = (
                has_conv_bias,
                has_cache,
                has_multi_seq,
                has_cache_indices,
                has_init_ptr,
                init_all_true,
                apply_silu,
                null_block_id,
                kernel_size,
                _CONV_BLOCK_T_PREFILL,
                _CONV_BLOCK_I_PREFILL,
                log2_seqs,
            )
            key = ("conv1d_prefill", dev_idx, dtype, cs_dtype, cs_align, cvals)
            grid = (
                (total_tokens + _CONV_BLOCK_T_PREFILL - 1) // _CONV_BLOCK_T_PREFILL,
                (intermediate_size + _CONV_BLOCK_I_PREFILL - 1)
                // _CONV_BLOCK_I_PREFILL,
                1,
            )
            args = (
                projected,
                conv1d_weight,
                conv1d_bias,
                conv_state,
                query_start_loc,
                cache_indices,
                has_initial_state,
                conv_out,
                total_tokens,
                intermediate_size,
                num_sequences,
                conv_w_stride_i,
                conv_w_stride_k,
                cs_s0,
                cs_s1,
                cs_s2,
            )
            kwargs = {
                "HAS_BIAS": has_conv_bias,
                "HAS_CONV_STATE": has_cache,
                "HAS_QUERY_START_LOC": has_multi_seq,
                "HAS_CACHE_INDICES": has_cache_indices,
                "HAS_INITIAL_STATE_PTR": has_init_ptr,
                "INIT_ALL_TRUE": init_all_true,
                "APPLY_SILU": apply_silu,
                "NULL_BLOCK_ID": null_block_id,
                "KERNEL_SIZE": kernel_size,
                "BLOCK_T": _CONV_BLOCK_T_PREFILL,
                "BLOCK_I": _CONV_BLOCK_I_PREFILL,
                "LOG2_SEQS": log2_seqs,
            }
            _launch_one(
                key,
                _mthreads_conv1d_prefill_kernel,
                grid,
                args,
                kwargs,
                cvals,
                2,
                stream=stream,
            )
        if has_cache and (not use_tiled_conv or not write_conv_state):
            cvals_u = (
                has_qsl,
                has_cache_indices,
                has_init_ptr,
                init_all_true,
                null_block_id,
                kernel_size,
                _CONV_BLOCK_I_PREFILL,
            )
            key_u = ("conv1d_state_upd", dev_idx, dtype, cs_dtype, cs_align, cvals_u)
            grid_u = (
                num_sequences,
                (intermediate_size + _CONV_BLOCK_I_PREFILL - 1)
                // _CONV_BLOCK_I_PREFILL,
                1,
            )
            args_u = (
                projected,
                conv_state,
                query_start_loc,
                cache_indices,
                has_initial_state,
                total_tokens,
                intermediate_size,
                cs_s0,
                cs_s1,
                cs_s2,
            )
            kwargs_u = {
                "HAS_QUERY_START_LOC": has_qsl,
                "HAS_CACHE_INDICES": has_cache_indices,
                "HAS_INITIAL_STATE_PTR": has_init_ptr,
                "INIT_ALL_TRUE": init_all_true,
                "NULL_BLOCK_ID": null_block_id,
                "KERNEL_SIZE": kernel_size,
                "BLOCK_I": _CONV_BLOCK_I_PREFILL,
            }
            _launch_one(
                key_u,
                _mthreads_conv1d_state_update_kernel,
                grid_u,
                args_u,
                kwargs_u,
                cvals_u,
                2,
                stream=stream,
            )

    # 3. x_proj
    _linear_mthreads(
        conv_out, x_proj_weight, None, ssm_params, dev_idx, dtype, True, stream
    )

    # 4. Optional fused 3-way RMSNorm
    if use_rms_norm:
        norm_block = triton.next_power_of_2(max(time_step_rank, state_size))
        cvals_n = (
            dt_norm_weight is not None,
            b_norm_weight is not None,
            c_norm_weight is not None,
            norm_block,
        )
        key_n = ("rms_norm_3way", dev_idx, dtype, cvals_n)
        args_n = (
            ssm_params,
            dt_norm_weight,
            b_norm_weight,
            c_norm_weight,
            ssm_params.stride(0),
            ssm_params.stride(1),
            rms_norm_eps,
            time_step_rank,
            state_size,
            time_step_rank,
            time_step_rank + state_size,
        )
        kwargs_n = {
            "HAS_DT_W": cvals_n[0],
            "HAS_B_W": cvals_n[1],
            "HAS_C_W": cvals_n[2],
            "BLOCK": norm_block,
        }
        _launch_one(
            key_n,
            _mthreads_rms_norm_3way_kernel,
            (total_tokens, 3, 1),
            args_n,
            kwargs_n,
            cvals_n,
            1,
            stream=stream,
        )

    # 5. dt_proj + 6. Selective Scan
    if fuse_decode_dt:
        block_r = min(64, max(16, triton.next_power_of_2(time_step_rank)))
        cvals_fd = (
            has_dt_bias,
            has_cache,
            has_cache_indices,
            has_init_ptr,
            init_all_true,
            null_block_id,
            state_size,
            block_s,
            _SCAN_BLOCK_I_SMALL,
            block_r,
        )
        key_fd = ("decode_scan_fused_dt", dev_idx, dtype, ss_dtype, ss_align, cvals_fd)
        grid_fd = (
            num_sequences,
            (intermediate_size + _SCAN_BLOCK_I_SMALL - 1) // _SCAN_BLOCK_I_SMALL,
            1,
        )
        _launch_one(
            key_fd,
            _mthreads_decode_scan_fused_dt_kernel,
            grid_fd,
            (
                projected,
                conv_out,
                ssm_params,
                dt_proj_weight,
                A,
                D,
                dt_proj_bias,
                ssm_state,
                cache_indices,
                has_initial_state,
                scan_out,
                intermediate_size,
                time_step_rank,
                params_width,
                dt_proj_weight.stride(0),
                dt_proj_weight.stride(1),
                A.stride(0),
                A.stride(1),
                ss_s0,
                ss_s1,
                ss_s2,
            ),
            {
                "HAS_DT_BIAS": has_dt_bias,
                "HAS_SSM_STATE": has_cache,
                "HAS_CACHE_INDICES": has_cache_indices,
                "HAS_INITIAL_STATE_PTR": has_init_ptr,
                "INIT_ALL_TRUE": init_all_true,
                "NULL_BLOCK_ID": null_block_id,
                "STATE_SIZE": state_size,
                "BLOCK_S": block_s,
                "BLOCK_I": _SCAN_BLOCK_I_SMALL,
                "BLOCK_R": block_r,
            },
            cvals_fd,
            2,
            num_stages=1,
            stream=stream,
        )
    else:
        dt_lowrank = ssm_params[:, :time_step_rank]
        _linear_mthreads(
            dt_lowrank, dt_proj_weight, None, dt, dev_idx, dtype, True, stream
        )

        if is_decode or total_tokens <= 64:
            cvals_s = (
                has_dt_bias,
                has_cache,
                has_qsl,
                has_cache_indices,
                has_init_ptr,
                init_all_true,
                is_decode,
                null_block_id,
                state_size,
                block_s,
                _SCAN_BLOCK_I_SMALL,
            )
            key_s = ("scan_varlen", dev_idx, dtype, ss_dtype, ss_align, cvals_s)
            grid_s = (
                num_sequences,
                (intermediate_size + _SCAN_BLOCK_I_SMALL - 1) // _SCAN_BLOCK_I_SMALL,
                1,
            )
            args_s = (
                projected,
                conv_out,
                ssm_params,
                dt,
                A,
                D,
                dt_proj_bias,
                ssm_state,
                query_start_loc,
                cache_indices,
                has_initial_state,
                scan_out,
                total_tokens,
                intermediate_size,
                num_sequences,
                time_step_rank,
                params_width,
                A.stride(0),
                A.stride(1),
                ss_s0,
                ss_s1,
                ss_s2,
            )
            kwargs_s = {
                "HAS_DT_BIAS": has_dt_bias,
                "HAS_SSM_STATE": has_cache,
                "HAS_QUERY_START_LOC": has_qsl,
                "HAS_CACHE_INDICES": has_cache_indices,
                "HAS_INITIAL_STATE_PTR": has_init_ptr,
                "INIT_ALL_TRUE": init_all_true,
                "IS_DECODE": is_decode,
                "NULL_BLOCK_ID": null_block_id,
                "STATE_SIZE": state_size,
                "BLOCK_S": block_s,
                "BLOCK_I": _SCAN_BLOCK_I_SMALL,
            }
            _launch_one(
                key_s,
                _mthreads_selective_scan_varlen_kernel,
                grid_s,
                args_s,
                kwargs_s,
                cvals_s,
                1,
                stream=stream,
            )
        else:
            use_3pass = (
                not is_decode
                and state_size <= 16
                and (
                    (
                        dtype != torch.float32
                        and (
                            (num_sequences == 1 and total_tokens >= 512)
                            or (
                                1 < num_sequences <= 8
                                and total_tokens >= 2048 * num_sequences
                            )
                        )
                    )
                    or (
                        dtype == torch.float32
                        and num_sequences == 1
                        and total_tokens >= 2048
                    )
                )
            )
            ran_3pass = False
            if use_3pass:
                if num_sequences == 1:
                    if total_tokens < 2048:
                        chunk_size, scan3p_bi = 64, 16
                    else:
                        chunk_size, scan3p_bi = 128, 32
                    max_seq = total_tokens
                else:
                    chunk_size, scan3p_bi = 64, 32
                    q_locs = query_start_loc.tolist() if has_qsl else [0, total_tokens]
                    max_seq = max(b - a for a, b in zip(q_locs[:-1], q_locs[1:]))
                if max_seq >= chunk_size * 2:
                    ran_3pass = True
                    num_chunks = (max_seq + chunk_size - 1) // chunk_size
                    chunk_a, chunk_b, chunk_in = _alloc_scan3p(
                        dev,
                        dev_idx,
                        stream,
                        num_sequences,
                        num_chunks,
                        intermediate_size,
                        state_size,
                    )
                    grid_p1 = (
                        num_chunks,
                        (intermediate_size + scan3p_bi - 1) // scan3p_bi,
                        num_sequences,
                    )
                    cvals_p1 = (
                        has_dt_bias,
                        has_qsl,
                        state_size,
                        block_s,
                        scan3p_bi,
                        chunk_size,
                    )
                    _launch_one(
                        ("scan_p1", dev_idx, dtype, cvals_p1),
                        _mthreads_scan_p1_kernel,
                        grid_p1,
                        (
                            conv_out,
                            ssm_params,
                            dt,
                            A,
                            dt_proj_bias,
                            query_start_loc,
                            chunk_a,
                            chunk_b,
                            total_tokens,
                            intermediate_size,
                            time_step_rank,
                            params_width,
                            A.stride(0),
                            A.stride(1),
                            num_chunks,
                        ),
                        {
                            "HAS_DT_BIAS": has_dt_bias,
                            "HAS_QUERY_START_LOC": has_qsl,
                            "STATE_SIZE": state_size,
                            "BLOCK_S": block_s,
                            "BLOCK_I": scan3p_bi,
                            "CHUNK_SIZE": chunk_size,
                        },
                        cvals_p1,
                        4,
                        num_stages=2,
                        stream=stream,
                    )
                    grid_p2 = (
                        num_sequences,
                        (intermediate_size + scan3p_bi - 1) // scan3p_bi,
                        1,
                    )
                    cvals_p2 = (
                        has_cache,
                        has_qsl,
                        has_cache_indices,
                        has_init_ptr,
                        init_all_true,
                        null_block_id,
                        state_size,
                        block_s,
                        scan3p_bi,
                        chunk_size,
                    )
                    _launch_one(
                        ("scan_p2", dev_idx, ss_dtype, ss_align, cvals_p2),
                        _mthreads_scan_p2_kernel,
                        grid_p2,
                        (
                            chunk_a,
                            chunk_b,
                            chunk_in,
                            ssm_state,
                            query_start_loc,
                            cache_indices,
                            has_initial_state,
                            total_tokens,
                            intermediate_size,
                            num_chunks,
                            ss_s0,
                            ss_s1,
                            ss_s2,
                        ),
                        {
                            "HAS_SSM_STATE": has_cache,
                            "HAS_QUERY_START_LOC": has_qsl,
                            "HAS_CACHE_INDICES": has_cache_indices,
                            "HAS_INITIAL_STATE_PTR": has_init_ptr,
                            "INIT_ALL_TRUE": init_all_true,
                            "NULL_BLOCK_ID": null_block_id,
                            "STATE_SIZE": state_size,
                            "BLOCK_S": block_s,
                            "BLOCK_I": scan3p_bi,
                            "CHUNK_SIZE": chunk_size,
                        },
                        cvals_p2,
                        4,
                        num_stages=2,
                        stream=stream,
                    )
                    cvals_p3 = (
                        has_dt_bias,
                        has_qsl,
                        state_size,
                        block_s,
                        scan3p_bi,
                        chunk_size,
                    )
                    _launch_one(
                        ("scan_p3", dev_idx, dtype, cvals_p3),
                        _mthreads_scan_p3_kernel,
                        grid_p1,
                        (
                            projected,
                            conv_out,
                            ssm_params,
                            dt,
                            A,
                            D,
                            dt_proj_bias,
                            query_start_loc,
                            chunk_in,
                            scan_out,
                            total_tokens,
                            intermediate_size,
                            time_step_rank,
                            params_width,
                            A.stride(0),
                            A.stride(1),
                            num_chunks,
                        ),
                        {
                            "HAS_DT_BIAS": has_dt_bias,
                            "HAS_QUERY_START_LOC": has_qsl,
                            "STATE_SIZE": state_size,
                            "BLOCK_S": block_s,
                            "BLOCK_I": scan3p_bi,
                            "CHUNK_SIZE": chunk_size,
                        },
                        cvals_p3,
                        4,
                        num_stages=2,
                        stream=stream,
                    )
            if not ran_3pass:
                if block_s <= 16:
                    scan_bt, scan_bi, scan_nw, scan_llc = 16, 8, 4, "-mtgpu-opt-level=1"
                elif block_s <= 32:
                    scan_bt, scan_bi, scan_nw, scan_llc = 16, 4, 4, "-mtgpu-opt-level=1"
                else:
                    scan_bt, scan_bi, scan_nw, scan_llc = 8, 4, 2, None

                cvals_ck = (
                    has_dt_bias,
                    has_cache,
                    has_qsl,
                    has_cache_indices,
                    has_init_ptr,
                    init_all_true,
                    null_block_id,
                    state_size,
                    block_s,
                    scan_bi,
                    scan_bt,
                )
                grid_ck = (
                    num_sequences,
                    (intermediate_size + scan_bi - 1) // scan_bi,
                    1,
                )
                _launch_one(
                    (
                        "scan_chunked_single",
                        dev_idx,
                        dtype,
                        ss_dtype,
                        ss_align,
                        cvals_ck,
                    ),
                    _mthreads_scan_chunked_single_kernel,
                    grid_ck,
                    (
                        projected,
                        conv_out,
                        ssm_params,
                        dt,
                        A,
                        D,
                        dt_proj_bias,
                        ssm_state,
                        query_start_loc,
                        cache_indices,
                        has_initial_state,
                        scan_out,
                        total_tokens,
                        intermediate_size,
                        time_step_rank,
                        params_width,
                        A.stride(0),
                        A.stride(1),
                        ss_s0,
                        ss_s1,
                        ss_s2,
                    ),
                    {
                        "HAS_DT_BIAS": has_dt_bias,
                        "HAS_SSM_STATE": has_cache,
                        "HAS_QUERY_START_LOC": has_qsl,
                        "HAS_CACHE_INDICES": has_cache_indices,
                        "HAS_INITIAL_STATE_PTR": has_init_ptr,
                        "INIT_ALL_TRUE": init_all_true,
                        "NULL_BLOCK_ID": null_block_id,
                        "STATE_SIZE": state_size,
                        "BLOCK_S": block_s,
                        "BLOCK_I": scan_bi,
                        "BLOCK_T": scan_bt,
                    },
                    cvals_ck,
                    scan_nw,
                    num_stages=1,
                    llc_options=scan_llc,
                    stream=stream,
                )

    # 7. out_proj
    _linear_mthreads(
        scan_out, out_proj_weight, out_proj_bias, output, dev_idx, dtype, True, stream
    )

    return output


__all__ = ["mamba_mixer"]
