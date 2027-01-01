# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
"""GLM5-Next gate activation and chunk-local prefix sum, forward only.

Ported from vLLM commit 373614f66dc8dc678faaf33223256f814238b7cb,
vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py:763-900.
The upstream file credits flash-linear-attention (MIT), Copyright (c)
2023-2025, Songlin Yang, Yu Zhang.

The original gate formulas and post-sum RCP_LN2 scaling are retained. The
FP32 inclusive scan replaces triangular matrix multiplication for
large launches. Backend overrides may select a matrix-prefix path for short launches.
Nonfinite values retain the upstream zero-times-NaN/Inf propagation. Changes:
repository tuner/device integration,
explicit metadata validation, empty handling, and a correctness-first device
path for packed inputs without precomputed indices. No vLLM dependency and no
Torch compute/copy fallback are used.
"""

import logging
import math
import numbers

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

if has_triton_tle_attrs(("gpu.set_layout",)):
    import triton.experimental.tle.language as tle
else:
    tle = None

logger = logging.getLogger(__name__)

RCP_LN2 = 1.4426950216
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Operator-local candidates follow the standalone gate PR's organization.
# Exemption from shared tune_configs.yaml: keep this reviewed operator family
# self-contained, retaining candidate values/order from the validated branch.
_BASE_CONFIGS = [
    triton.Config({"BD": bd}, num_warps=warps, num_stages=3)
    for bd in (32, 64)
    for warps in (2, 4, 8)
]


@triton.jit
def _gate_activation(
    value, scale, beta, threshold, SAFE_GATE: tl.constexpr, LOWER_BOUND: tl.constexpr
):
    if SAFE_GATE:
        return LOWER_BOUND / (1.0 + tl.exp(-(scale * value)))
    scaled = value * beta
    return scale * tl.where(
        scaled > threshold, value, (1.0 / beta) * tl.log(1.0 + tl.exp(scaled))
    )


@triton.jit
def _chunk_offsets_kernel(
    cu, offsets, N: tl.constexpr, BT: tl.constexpr, BLOCK: tl.constexpr
):
    n = tl.arange(0, BLOCK)
    start = tl.load(cu + n, n < N, other=0)
    end = tl.load(cu + n + 1, n < N, other=0)
    counts = tl.cdiv(end - start, BT)
    prefix = tl.cumsum(counts)
    tl.store(offsets, 0)
    tl.store(offsets + n + 1, prefix, n < N)


def _prepare_auto_indices(cu, tokens, chunk_size):
    n = cu.numel() - 1
    if n == 1 or tokens == 0:
        return None, triton.cdiv(tokens, chunk_size)
    offsets = torch.empty((n + 1,), dtype=torch.int64, device=cu.device)
    with runtime.torch_device_fn.device(cu.device):
        _chunk_offsets_kernel[(1,)](
            cu, offsets, n, chunk_size, triton.next_power_of_2(n)
        )
    # Sum ceil(length/BT) <= ceil(total/BT) + N - 1. This graph-safe upper
    # bound has at most N-1 surplus chunk IDs, instead of N copies of all T.
    return offsets, triton.cdiv(tokens, chunk_size) + n - 1


@triton.jit
def _chunk_metadata(
    i_t,
    i_b,
    cu,
    indices,
    T,
    BT: tl.constexpr,
    N: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    AUTO_INDICES: tl.constexpr,
    WIDE: tl.constexpr,
):
    valid = True
    if IS_VARLEN:
        if AUTO_INDICES:
            if N == 1:
                i_n = 0
            else:
                total = tl.load(indices + N)
                valid = i_t < total
                lo = 0
                hi = N
                while lo < hi:
                    mid = (lo + hi) // 2
                    end = tl.load(indices + mid + 1)
                    move = i_t >= end
                    lo = tl.where(move, mid + 1, lo)
                    hi = tl.where(move, hi, mid)
                i_n = tl.minimum(lo, N - 1)
                i_t = i_t - tl.load(indices + i_n).to(i_t.dtype)
        else:
            i_n = tl.load(indices + i_t * 2).to(tl.int32)
            i_t = tl.load(indices + i_t * 2 + 1).to(i_t.dtype)
        bos = tl.load(cu + i_n)
        eos = tl.load(cu + i_n + 1)
        if WIDE:
            bos = bos.to(tl.int64)
            eos = eos.to(tl.int64)
        T = eos - bos
        if AUTO_INDICES:
            valid = valid & (i_t * BT < T)
    else:
        bos = i_b * T
        if WIDE:
            bos = bos.to(tl.int64)
    return bos, i_t, T, valid


@triton.jit
def _sequence_head_offset(
    bos, head, H: tl.constexpr, D: tl.constexpr, WIDE: tl.constexpr
):
    if WIDE:
        bos = bos.to(tl.int64)
    return (bos * H + head) * D


@triton.jit
def _program_coordinates(
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    TUNE_T: tl.constexpr,
    TUNE_NT: tl.constexpr,
    TUNE_B: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
    PREFER_INT32_INDEX: tl.constexpr,
):
    i_t, i_bh = tl.program_id(1), tl.program_id(2)
    if HEAD_FIRST:
        # Adjacent programs visit adjacent heads instead of distant token
        # chunks of one head. Keep the same number of blocks and chunk pairs.
        linear = i_t + i_bh * TUNE_NT
        i_t = (linear // H) % TUNE_NT
        i_bh = linear % H + (linear // (H * TUNE_NT)) * H
    # Include a padded chunk in the bound so masked tail offsets cannot wrap.
    if not PREFER_INT32_INDEX or (TUNE_T + BT) * H * D * TUNE_B >= 2**31:
        i_t = i_t.to(tl.int64)
    if (TUNE_T + BT) * H * D * TUNE_B >= 2**31:
        i_bh = i_bh.to(tl.int64)
    return i_t, i_bh


@triton.jit
def _gate_prefix(
    b_gate,
    m_g,
    b_bias,
    b_a,
    beta,
    threshold,
    cumsum_scale,
    BLOCK_T: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    LOWER_BOUND: tl.constexpr,
):
    # A triangular dot multiplies future rows by zero. IEEE 0*NaN/Inf is NaN,
    # so preserve that behavior without requiring matrix hardware on a backend.
    # Include padded gate rows: their nonfinite values also affect the dot.
    o_c = tl.arange(0, BLOCK_T)
    nonfinite = (b_gate != b_gate) | (tl.abs(b_gate) == float("inf"))
    last_nonfinite = tl.max(tl.where(nonfinite, o_c[:, None], -1), axis=0)
    b_gate = tl.where(m_g, b_gate, 0.0)
    b_y = tl.cumsum(b_gate, axis=0)
    b_y = tl.where(o_c[:, None] < last_nonfinite[None, :], float("nan"), b_y)
    if BLOCK_T < BT:
        # The short physical tile omits some rows of the logical chunk.
        # A nonfinite padded gate in the original dot still contaminates every
        # visible row through 0*NaN/Inf. Evaluate one representative padded row.
        if HAS_BIAS:
            b_pad = b_bias
        else:
            b_pad = tl.full((BD,), 0.0, tl.float32)
        pad_gate = _gate_activation(b_pad, b_a, beta, threshold, SAFE_GATE, LOWER_BOUND)
        pad_nonfinite = (pad_gate != pad_gate) | (tl.abs(pad_gate) == float("inf"))
        b_y = tl.where(pad_nonfinite[None, :], float("nan"), b_y)
    b_y = tl.where(b_y == 0.0, 0.0, b_y) * cumsum_scale
    return b_y


@triton.jit(do_not_specialize=["T"])
def kda_gate_cumsum_fwd_kernel(
    g,
    A,
    y,
    g_bias,
    cu_seqlens,
    chunk_indices,
    cumsum_scale,
    beta,
    threshold,
    SAFE_GATE: tl.constexpr,
    LOWER_BOUND: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    AUTO_INDICES: tl.constexpr,
    TUNE_T: tl.constexpr,
    TUNE_NT: tl.constexpr,
    TUNE_B: tl.constexpr,
    TUNE_N: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
    PREFER_INT32_INDEX: tl.constexpr,
    ROW_LAYOUT: tl.constexpr = None,
    COL_LAYOUT: tl.constexpr = None,
):
    BLOCK_T: tl.constexpr = (
        triton.next_power_of_2(TUNE_T if TUNE_T < BT else BT) if HEAD_FIRST else BT
    )
    i_d = tl.program_id(0)
    i_t, i_bh = _program_coordinates(
        H, D, BT, TUNE_T, TUNE_NT, TUNE_B, HEAD_FIRST, PREFER_INT32_INDEX
    )
    i_b, i_h = i_bh // H, i_bh % H
    bos, i_t, T, valid = _chunk_metadata(
        i_t,
        i_b,
        cu_seqlens,
        chunk_indices,
        T,
        BT,
        TUNE_N,
        IS_VARLEN,
        AUTO_INDICES,
        (TUNE_T + BT) * H * D * TUNE_B >= 2**31,
    )
    if not valid:
        return

    rows = tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BD)
    if ROW_LAYOUT is not None:
        rows = tle.gpu.set_layout(rows, ROW_LAYOUT)
        cols = tle.gpu.set_layout(cols, COL_LAYOUT)
    o_t = i_t * BT + rows
    o_d = i_d * BD + cols
    m_t = o_t < T
    m_g = m_t[:, None] & (o_d[None, :] < D)
    base = _sequence_head_offset(
        bos, i_h, H, D, (TUNE_T + BT) * H * D * TUNE_B >= 2**31
    )
    p_g = g + base + o_t[:, None] * (H * D) + o_d[None, :]
    p_y = y + base + o_t[:, None] * (H * D) + o_d[None, :]

    b_g = tl.load(p_g, mask=m_g, other=0.0).to(tl.float32)
    b_bias = tl.full((BD,), 0.0, tl.float32)
    if HAS_BIAS:
        b_bias = tl.load(g_bias + i_h * D + o_d, mask=o_d < D, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]

    b_a = tl.load(A + i_h).to(tl.float32)
    b_a = tl.exp(b_a) if SAFE_GATE else -tl.exp(b_a)
    b_gate = _gate_activation(b_g, b_a, beta, threshold, SAFE_GATE, LOWER_BOUND)

    b_y = _gate_prefix(
        b_gate,
        m_g,
        b_bias,
        b_a,
        beta,
        threshold,
        cumsum_scale,
        BLOCK_T,
        BT,
        BD,
        HAS_BIAS,
        SAFE_GATE,
        LOWER_BOUND,
    )
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=m_g)


@triton.jit(do_not_specialize=["T"])
def _kda_gate_cumsum_dot_kernel(
    g,
    A,
    y,
    g_bias,
    cu_seqlens,
    chunk_indices,
    cumsum_scale,
    beta,
    threshold,
    SAFE_GATE: tl.constexpr,
    LOWER_BOUND: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    AUTO_INDICES: tl.constexpr,
    TUNE_T: tl.constexpr,
    TUNE_NT: tl.constexpr,
    TUNE_B: tl.constexpr,
    TUNE_N: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
    PREFER_INT32_INDEX: tl.constexpr,
):
    i_d = tl.program_id(0)
    i_t, i_bh = _program_coordinates(
        H, D, BT, TUNE_T, TUNE_NT, TUNE_B, HEAD_FIRST, PREFER_INT32_INDEX
    )
    i_b, i_h = i_bh // H, i_bh % H
    bos, i_t, T, valid = _chunk_metadata(
        i_t,
        i_b,
        cu_seqlens,
        chunk_indices,
        T,
        BT,
        TUNE_N,
        IS_VARLEN,
        AUTO_INDICES,
        (TUNE_T + BT) * H * D * TUNE_B >= 2**31,
    )
    if not valid:
        return

    o_t = i_t * BT + tl.arange(0, BT)
    o_d = i_d * BD + tl.arange(0, BD)
    m_t = o_t < T
    m_g = m_t[:, None] & (o_d[None, :] < D)
    base = _sequence_head_offset(
        bos, i_h, H, D, (TUNE_T + BT) * H * D * TUNE_B >= 2**31
    )
    p_g = g + base + o_t[:, None] * (H * D) + o_d[None, :]
    p_y = y + base + o_t[:, None] * (H * D) + o_d[None, :]

    b_g = tl.load(p_g, mask=m_g, other=0.0).to(tl.float32)
    b_bias = tl.full((BD,), 0.0, tl.float32)
    if HAS_BIAS:
        b_bias = tl.load(g_bias + i_h * D + o_d, mask=o_d < D, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]

    b_a = tl.load(A + i_h).to(tl.float32)
    b_a = tl.exp(b_a) if SAFE_GATE else -tl.exp(b_a)
    b_gate = _gate_activation(b_g, b_a, beta, threshold, SAFE_GATE, LOWER_BOUND)

    # Keep the upstream dot, including its nonfinite propagation behavior.
    # Padded rows contribute only to masked output rows for finite inputs.
    o_c = tl.arange(0, BT)
    m_cumsum = tl.where(o_c[:, None] >= o_c[None, :], 1.0, 0.0)
    b_y = tl.dot(m_cumsum, b_gate, allow_tf32=False) * cumsum_scale
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=m_g)


_CUMSUM_TUNE_KEY = [
    "H",
    "D",
    "BT",
    "IS_VARLEN",
    "AUTO_INDICES",
    "HAS_BIAS",
    "SAFE_GATE",
    "TUNE_T",
    "TUNE_NT",
    "TUNE_B",
    "TUNE_N",
    "HEAD_FIRST",
    "PREFER_INT32_INDEX",
]


def _build_cumsum_kernel(kernel, configs):
    tuned = libtuner(configs=configs, key=_CUMSUM_TUNE_KEY, use_cuda_graph=True)(kernel)
    inferred = triton.heuristics(
        {
            "HAS_BIAS": lambda args: args["g_bias"] is not None,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )(tuned)
    return libentry()(inferred)


def _check_tensor(name, tensor, device, dtypes):
    """Metadata-only checks; never normalize layout with a copy."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}")
    if tensor.dtype not in dtypes:
        raise NotImplementedError(f"{name} dtype {tensor.dtype} is unsupported")
    if not tensor.is_contiguous():
        raise NotImplementedError(f"{name} must be contiguous")


def _make_fused_kda_gate_chunk_cumsum(
    scan_kernel, *, kernel_selector=None, head_first=False, prefer_int32_index=False
):
    """Share input validation and launch plumbing across backend policies."""

    def fused_kda_gate_chunk_cumsum(
        raw_g: torch.Tensor,
        A_log: torch.Tensor,
        g_bias: torch.Tensor | None = None,
        beta: float = 1.0,
        threshold: float = 20.0,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_size: int = 64,
        output_dtype: torch.dtype | None = torch.float,
        safe_gate: bool = False,
        lower_bound: float = -5.0,
    ) -> torch.Tensor:
        """Return gate prefixes in log2 space, with the pinned vLLM semantics.

        Inputs are contiguous BTHD tensors. A_log has H elements and optional
        g_bias has H*D elements. Floating inputs/outputs support FP16/BF16/FP32.
        chunk_size supports 32/64/128. This is an inference-only implementation.

        Packed inputs require B=1 and valid int32/int64 cu_seqlens. Supplied
        chunk_indices are [NT,2] (sequence, sequence-local chunk) pairs. Values
        must describe the input exactly; metadata contents are not copied to the
        host for validation. Omitted indices use device prefix counts and a bounded chunk grid.
        Empty packed sequences are valid
        on this path. No Torch index-building helper is called.
        """
        logger.debug("GEMS FUSED_KDA_GATE_CHUNK_CUMSUM")
        if not isinstance(raw_g, torch.Tensor):
            raise TypeError("raw_g must be a Tensor")
        if runtime.device.name == "cpu":
            raise NotImplementedError("This implementation requires an accelerator")
        if raw_g.device.type != runtime.device.name:
            raise NotImplementedError("raw_g must use the active accelerator backend")
        _check_tensor("raw_g", raw_g, raw_g.device, _FLOAT_DTYPES)
        if raw_g.ndim != 4:
            raise ValueError("raw_g must have shape [B,T,H,D]")
        B, T, H, D = raw_g.shape
        if H == 0 or D == 0:
            raise ValueError("H and D must be positive")
        if not isinstance(chunk_size, int) or chunk_size not in (32, 64, 128):
            raise NotImplementedError("chunk_size must be 32, 64 or 128")
        if not isinstance(safe_gate, bool):
            raise TypeError("safe_gate must be a Python bool")
        if not all(
            isinstance(value, numbers.Real) for value in (beta, threshold, lower_bound)
        ):
            raise TypeError("beta, threshold and lower_bound must be real scalars")
        if output_dtype is not None and not isinstance(output_dtype, torch.dtype):
            raise TypeError("output_dtype must be a torch.dtype or None")
        dtype = raw_g.dtype if output_dtype is None else output_dtype
        if dtype not in _FLOAT_DTYPES:
            raise NotImplementedError(f"output dtype {dtype} is unsupported")
        _check_tensor("A_log", A_log, raw_g.device, _FLOAT_DTYPES)
        if A_log.numel() != H:
            raise ValueError("A_log must have H elements")
        if g_bias is not None:
            _check_tensor("g_bias", g_bias, raw_g.device, _FLOAT_DTYPES)
            if g_bias.numel() != H * D:
                raise ValueError("g_bias must have H*D elements")
        if safe_gate:
            if not math.isfinite(lower_bound):
                raise ValueError("lower_bound must be finite")
        elif not math.isfinite(beta) or beta <= 0 or not math.isfinite(threshold):
            raise ValueError(
                "softplus beta must be positive/finite and threshold finite"
            )

        auto_indices = cu_seqlens is not None and chunk_indices is None
        grid_batches = B
        NT = triton.cdiv(T, chunk_size)
        if cu_seqlens is not None:
            if B != 1:
                raise ValueError("Packed inputs require B=1")
            _check_tensor(
                "cu_seqlens", cu_seqlens, raw_g.device, (torch.int32, torch.int64)
            )
            if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
                raise ValueError("cu_seqlens must have shape [N+1] with N>=1")
            if auto_indices:
                chunk_indices, NT = _prepare_auto_indices(cu_seqlens, T, chunk_size)
                grid_batches = 1
            else:
                _check_tensor(
                    "chunk_indices",
                    chunk_indices,
                    raw_g.device,
                    (torch.int32, torch.int64),
                )
                if chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2:
                    raise ValueError("chunk_indices must have shape [NT,2]")
                NT = chunk_indices.shape[0]
                if T > 0 and NT == 0:
                    raise ValueError("Nonempty packed input requires chunk indices")
        if grid_batches * H > 65535:
            raise NotImplementedError("Sequence/batch times H exceeds the grid z limit")
        if head_first and NT * grid_batches * H >= 2**31:
            # The head-first program permutation uses a signed 32-bit linear ID.
            # Automatic-index grids include idle sequence/chunk combinations.
            raise NotImplementedError(
                "Head/chunk grid exceeds the 32-bit program limit"
            )

        y = torch.empty_like(raw_g, dtype=dtype)
        if raw_g.numel() == 0:
            return y
        # Contiguity was checked, so view cannot copy or launch a Torch kernel.
        A_log = A_log.view(-1)
        if g_bias is not None:
            g_bias = g_bias.view(-1)

        def grid(meta):
            return (triton.cdiv(D, meta["BD"]), NT, grid_batches * H)

        with runtime.torch_device_fn.device(raw_g.device):
            kernel = (
                scan_kernel
                if kernel_selector is None
                else kernel_selector(
                    raw_g.device,
                    H,
                    NT,
                    grid_batches,
                    chunk_size,
                    auto_indices,
                    T,
                    safe_gate,
                )
            )
            kernel[grid](
                g=raw_g,
                A=A_log,
                y=y,
                g_bias=g_bias,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                cumsum_scale=RCP_LN2,
                beta=beta,
                threshold=threshold,
                SAFE_GATE=safe_gate,
                LOWER_BOUND=lower_bound,
                T=T,
                H=H,
                D=D,
                BT=chunk_size,
                AUTO_INDICES=auto_indices,
                HEAD_FIRST=head_first,
                PREFER_INT32_INDEX=prefer_int32_index,
                # Cache-only metadata: T is do_not_specialize, and LibEntry's hot
                # launch bypasses the tuner. Both caches must distinguish workload.
                # N separates equal packed shapes with different sequence splits.
                TUNE_T=T,
                TUNE_NT=NT,
                TUNE_B=B,
                TUNE_N=cu_seqlens.numel() - 1 if cu_seqlens is not None else B,
            )
        return y

    return fused_kda_gate_chunk_cumsum


_scan_kernel = _build_cumsum_kernel(kda_gate_cumsum_fwd_kernel, _BASE_CONFIGS)
fused_kda_gate_chunk_cumsum = _make_fused_kda_gate_chunk_cumsum(_scan_kernel)
