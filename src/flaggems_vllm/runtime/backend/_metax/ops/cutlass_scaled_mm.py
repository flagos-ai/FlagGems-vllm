# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.cutlass_scaled_mm import cutlass_scaled_mm as _generic

logger = logging.getLogger(__name__)

# (M, K, N) -> (row tile, column tile, stages, swap inputs, unroll)
_TILES = {
    (512, 1536, 8192): (128, 128, 1, True, 1),
    (1024, 384, 7168): (64, 128, 1, False, 3),
    (1024, 2048, 7168): (128, 128, 1, True, 1),
    (1024, 7168, 2048): (128, 64, 2, True, 1),
}


@triton.jit
def _scaled_mm_i8(
    A,
    B,
    C,
    SA,
    SB,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SWAP: tl.constexpr,
    UNROLL: tl.constexpr,
):
    tl.static_assert(M % BM == 0 and N % BN == 0 and K % (128 * UNROLL) == 0)
    pid = tl.program_id(0)
    row = pid % (M // BM) * BM + tl.arange(0, BM)
    col = pid // (M // BM) * BN + tl.arange(0, BN)
    k = tl.arange(0, 128)
    a_ptr = A + row[:, None] * K + k[None, :]
    b_ptr = B + col[:, None] * K + k[None, :]
    if SWAP:
        acc = tl.zeros((BN, BM), tl.int32)
    else:
        acc = tl.zeros((BM, BN), tl.int32)
    for group in range(K // (128 * UNROLL)):
        for part in tl.static_range(UNROLL):
            base = (group * UNROLL + part) * 128
            a = tl.load(a_ptr + base)
            b = tl.load(b_ptr + base)
            if SWAP:
                acc = tl.dot(b, tl.trans(a), acc, out_dtype=tl.int32)
            else:
                acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
    if SWAP:
        result = tl.trans(acc)
    else:
        result = acc
    # Preserve the public operator's two FP32 multiplications before BF16 rounding.
    value = result.to(tl.float32) * tl.load(SA + row)[:, None]
    value = value * tl.load(SB + col)[None, :]
    tl.store(C + row[:, None] * N + col[None, :], value.to(tl.bfloat16))


@lru_cache(maxsize=None)
def _is_c550(device):
    return torch.cuda.get_device_name(device) == "MetaX C550"


def cutlass_scaled_mm(c, a, b, a_scale, b_scale, bias=None):
    """Write a per-token and per-output-channel scaled INT8 projection to c."""
    logger.debug("GEMS_METAX CUTLASS_SCALED_MM")
    if a.ndim == b.ndim == 2 and bias is None:
        m, k = a.shape
        n = b.shape[1]
        tile = _TILES.get((m, k, n))
        if (
            tile is not None
            and a.is_cuda
            and a.dtype == b.dtype == torch.int8
            and c.dtype == torch.bfloat16
            and b.shape == (k, n)
            and b.stride() == (1, k)
            and c.shape == (m, n)
            and a_scale.dtype == b_scale.dtype == torch.float32
            and a_scale.numel() == m
            and b_scale.numel() == n
            and b.device == a.device
            and all(
                t.device == a.device and t.is_contiguous()
                for t in (a, c, a_scale, b_scale)
            )
            and not any(t.is_neg() for t in (a, b, c, a_scale, b_scale))
            and _is_c550(a.device)
        ):
            bm, bn, stages, swap, unroll = tile
            with torch.cuda.device(a.device):
                _scaled_mm_i8[(m // bm * (n // bn),)](
                    a,
                    b,
                    c,
                    a_scale,
                    b_scale,
                    m,
                    k,
                    n,
                    bm,
                    bn,
                    swap,
                    unroll,
                    num_warps=4,
                    num_stages=stages,
                )
            return None
    return _generic(c, a, b, a_scale, b_scale, bias)


__all__ = ["cutlass_scaled_mm"]
