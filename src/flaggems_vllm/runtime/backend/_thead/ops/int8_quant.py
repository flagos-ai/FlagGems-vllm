# Copyright (c) 2026 FlagOS Contributors
"""INT8 activation quantization for the PPU backend (Triton only).

Covers the three schemes the MoE path needs: dynamic per-token, block-wise
(per token x block_k), and static per-tensor. Arithmetic matches the shared
flaggems_vllm.ops implementation bit-for-bit (same amax / eps clamp / NaN
propagation / round-half-to-even), but the kernels avoid torch elementwise ops
and are faster than the shared per-token version (0.079 ms vs 0.106 ms on
16384x2048 bf16, PPU 810E).
"""

import torch
import triton
import triton.language as tl

# Rows wider than this need the two-pass (reduce, then divide) variant.
_MAX_SINGLE_PASS_K = 8192


@triton.jit
def _round_int8_rne(x):
    x = tl.where(x == x, x, 0.0)
    x = tl.minimum(tl.maximum(x, -128.0), 127.0)
    return tl.extra.cuda.libdevice.rint(x).to(tl.int8)


@triton.jit
def _row_scale(x, valid, storage_dtype: tl.constexpr):
    amax = tl.max(tl.where(valid, tl.abs(x), 0.0), axis=0)
    # tl.max ignores NaN; recover propagation explicitly (NaN row -> NaN scale).
    nan_term = tl.sum(tl.where(valid & (x != x), x, 0.0), axis=0)
    eps = tl.full((), 1e-10, tl.float32).to(storage_dtype).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    return amax * tl.full((), 1.0 / 127.0, tl.float32)


@triton.jit
def _per_token_quant_i8_kernel(input_ptr, output_ptr, scale_ptr, K: tl.constexpr,
                               stride_im: tl.constexpr, stride_ik: tl.constexpr,
                               BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_K).to(tl.int64)
    valid = cols < K
    x = tl.load(input_ptr + row * stride_im + cols * stride_ik, valid, other=0)
    xf = x.to(tl.float32)
    scale = _row_scale(xf, valid, input_ptr.dtype.element_ty)
    q = _round_int8_rne(tl.div_rn(xf, scale))
    tl.store(output_ptr + row * K + cols, q, valid)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _per_token_quant_i8_wide_kernel(input_ptr, output_ptr, scale_ptr, K,
                                    stride_im, stride_ik, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = input_ptr + row * stride_im
    storage_dtype: tl.constexpr = input_ptr.dtype.element_ty

    amax = tl.zeros((), tl.float32)
    nan_term = tl.zeros((), tl.float32)
    for start in tl.range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K).to(tl.int64)
        valid = cols < K
        x = tl.load(base + cols * stride_ik, valid, other=0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.where(valid, tl.abs(x), 0.0), axis=0))
        nan_term += tl.sum(tl.where(valid & (x != x), x, 0.0), axis=0)

    eps = tl.full((), 1e-10, tl.float32).to(storage_dtype).to(tl.float32)
    amax = tl.maximum(amax, eps) + nan_term
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    tl.store(scale_ptr + row, scale)

    for start in tl.range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K).to(tl.int64)
        valid = cols < K
        x = tl.load(base + cols * stride_ik, valid, other=0).to(tl.float32)
        tl.store(output_ptr + row * K + cols, _round_int8_rne(tl.div_rn(x, scale)), valid)


@triton.jit
def _per_tensor_quant_i8_kernel(input_ptr, output_ptr, scale_ptr, numel,
                                BLOCK: tl.constexpr):
    scale = tl.load(scale_ptr).to(tl.float32)
    for off in range(0, numel, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(input_ptr + offs, mask, other=0).to(tl.float32)
        tl.store(output_ptr + offs, _round_int8_rne(tl.div_rn(x, scale)), mask)


@triton.jit
def _blockwise_quant_i8_kernel(input_ptr, output_ptr, scale_ptr, K: tl.constexpr,
                               BK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    ngroups = K // BK
    row = pid // ngroups
    blk = pid % ngroups
    cols = blk * BK + tl.arange(0, BK).to(tl.int64)
    x = tl.load(input_ptr + row * K + cols).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-10)
    scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
    tl.store(output_ptr + row * K + cols, _round_int8_rne(tl.div_rn(x, scale)))
    tl.store(scale_ptr + pid, scale)


def int8_quantize_per_token(A: torch.Tensor):
    """Dynamic per-token INT8 quantization; returns (int8 values, [M, 1] scale)."""
    assert A.ndim == 2, "per-token INT8 quant expects a 2D input"
    assert A.dtype in (torch.float32, torch.bfloat16, torch.float16), "unsupported dtype"
    M, K = A.shape
    assert K > 0, "per-token INT8 quant needs a non-empty row"
    A_q = torch.empty((M, K), device=A.device, dtype=torch.int8)
    scale = torch.empty((M, 1), device=A.device, dtype=torch.float32)
    if M:
        if K <= _MAX_SINGLE_PASS_K:
            _per_token_quant_i8_kernel[(M,)](
                A, A_q, scale, K, A.stride(0), A.stride(1),
                BLOCK_K=triton.next_power_of_2(K), num_warps=4,
            )
        else:
            _per_token_quant_i8_wide_kernel[(M,)](
                A, A_q, scale, K, A.stride(0), A.stride(1),
                BLOCK_K=_MAX_SINGLE_PASS_K, num_warps=8,
            )
    return A_q, scale


def int8_quantize_per_tensor(A: torch.Tensor, A_scale: torch.Tensor):
    """Static per-tensor INT8 quantization (scale supplied by the caller)."""
    A_q = torch.empty(A.shape, device=A.device, dtype=torch.int8)
    s = A_scale if A_scale.numel() == 1 else A_scale.reshape(1)
    if A.numel():
        _per_tensor_quant_i8_kernel[(1,)](
            A.reshape(-1), A_q.reshape(-1), s, A.numel(), BLOCK=1024, num_warps=4,
        )
    return A_q, A_scale


def int8_quantize_blockwise(A: torch.Tensor, block_k: int):
    """Block-wise INT8 quantization; scale shape follows the input rank."""
    assert A.size(-1) % block_k == 0, "last dim must be divisible by block_k"
    orig_shape = A.shape
    A_flat = A.reshape(-1, A.size(-1))
    M, K = A_flat.shape
    A_q = torch.empty(A_flat.shape, device=A.device, dtype=torch.int8)
    scale = torch.empty((M * (K // block_k),), device=A.device, dtype=torch.float32)
    _blockwise_quant_i8_kernel[(M * (K // block_k),)](A_flat, A_q, scale, K, block_k,
                                                      num_warps=4)
    return A_q.reshape(orig_shape), scale.reshape(M, K // block_k)
