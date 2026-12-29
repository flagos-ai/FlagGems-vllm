# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# Token-parallel formulation adapted from flash-linear-attention:
# fla/ops/kda/chunk_intra_token_parallel.py at be38e04703b9.
# Upstream portions retain the following MIT license.
#
# MIT License
#
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Token-parallel diagonal sub-blocks for chunk Kimi Delta Attention."""

import logging
import math

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

__all__ = ["chunk_kda_fwd_intra_token_parallel"]


@triton.jit(do_not_specialize=["T", "N", "tile_base"])
def _chunk_kda_intra_token_parallel_kernel(
    Q,
    K_ptr,
    G,
    Beta,
    Aqk,
    Akk,
    Cu,
    scale,
    T,
    N,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BH: tl.constexpr,
    tile_base=None,
):
    token = tl.program_id(0).to(tl.int64)
    head_tile = tl.program_id(1).to(tl.int64)
    if tile_base is not None:
        # Ascend paginates oversized grids in flattened token/head-tile order.
        tile = tile_base + token
        head_tiles = tl.cdiv(HV, BH)
        token = tile // head_tiles
        head_tile = tile % head_tiles
    heads = head_tile * BH + tl.arange(0, BH)
    if IS_VARLEN:
        # Upper-bound search also handles empty sequences between real tokens.
        if token >= tl.load(Cu + N).to(tl.int64):
            return
        left = 0
        right = N
        while left < right:
            mid = (left + right) // 2
            end = tl.load(Cu + mid + 1).to(tl.int64)
            if token < end:
                right = mid
            else:
                left = mid + 1
        begin = tl.load(Cu + left).to(tl.int64)
        local_t = token - begin
    else:
        local_t = token % T
        begin = token - local_t

    channels = tl.arange(0, BK)
    qk_heads = heads // (HV // H)
    valid = (heads[:, None] < HV) & (channels[None, :] < K)
    qk_offset = qk_heads[:, None] * K + channels[None, :]
    g_offset = heads[:, None] * K + channels[None, :]
    q_i = tl.load(Q + token * H * K + qk_offset, valid, 0).to(tl.float32)
    k_i = tl.load(K_ptr + token * H * K + qk_offset, valid, 0).to(tl.float32)
    g_i = tl.load(G + token * HV * K + g_offset, valid, 0).to(tl.float32)
    beta_i = tl.load(Beta + token * HV + heads, heads < HV, 0).to(tl.float32)
    k_beta = k_i * beta_i[:, None]

    chunk_begin = (local_t // BT) * BT
    sub_begin = chunk_begin + ((local_t % BT) // BC) * BC
    for j in range(sub_begin, local_t + 1):
        other = begin + j
        k_j = tl.load(K_ptr + other * H * K + qk_offset, valid, 0).to(tl.float32)
        g_j = tl.load(G + other * HV * K + g_offset, valid, 0).to(tl.float32)
        weighted_key = tl.where(valid, k_j * tl.exp2(g_i - g_j), 0.0)
        qk = tl.sum(q_i * weighted_key, axis=1) * scale
        kk = tl.sum(k_beta * weighted_key, axis=1) * tl.where(j < local_t, 1.0, 0.0)
        tl.store(Aqk + (token * HV + heads) * BT + j % BT, qk, heads < HV)
        tl.store(Akk + (token * HV + heads) * BC + j - sub_begin, kk, heads < HV)


def _tune_intra_kernel(configs, key):
    tuner = libtuner(
        configs=configs,
        key=key,
        use_cuda_graph=False,
    )
    return libentry()(tuner(_chunk_kda_intra_token_parallel_kernel))


_tune_keys = ["H", "HV", "K", "BT", "BC", "IS_VARLEN"]
_configs = runtime.get_tuned_config("chunk_kda_fwd_intra_token_parallel")
_vendor = runtime.device.vendor_name
_metax_short_dense_kernel = None
if _vendor == "metax":
    # Distinct tuner and launch caches keep a short dense choice from leaking
    # into long or packed workloads that share the same JIT signature.
    _short_dense_configs = runtime.get_tuned_config(
        "chunk_kda_fwd_intra_token_parallel_short_dense"
    )
    _metax_short_dense_kernel = _tune_intra_kernel(
        _configs + _short_dense_configs, [*_tune_keys, "T"]
    )
_intra_kernel = _tune_intra_kernel(_configs, _tune_keys)


if _vendor == "nvidia":

    @libentry()
    @libtuner(
        configs=runtime.get_tuned_config("chunk_kda_fwd_intra_token_parallel_aligned"),
        key=["H", "K", "BT", "BC", "IS_VARLEN", "ROWS"],
        use_cuda_graph=False,
    )
    @triton.jit(do_not_specialize=["T", "N"])
    def _chunk_kda_intra_aligned_kernel(
        Q,
        K_ptr,
        G,
        Beta,
        Aqk,
        Akk,
        Cu,
        scale,
        T,
        N,
        H: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        ROWS: tl.constexpr,
        BH: tl.constexpr,
    ):
        token = tl.program_id(0) * ROWS
        rows = token * H + tl.program_id(1) * BH + tl.arange(0, BH)
        offsets = rows[:, None] * K + tl.arange(0, K)[None, :]
        q = tl.load(Q + offsets).to(tl.float32)
        k = tl.load(K_ptr + offsets).to(tl.float32)
        gate = tl.load(G + offsets).to(tl.float32)
        k_beta = k * tl.load(Beta + rows).to(tl.float32)[:, None]
        if IS_VARLEN:
            # Taking the latest valid start also handles repeated offsets.
            seq = tl.arange(0, 16)
            starts = tl.load(Cu + seq, seq < N, 0).to(tl.int32)
            local = token - tl.max(tl.where(starts <= token, starts, 0), axis=0)
        else:
            local = token % T
        col = local % BC
        if ROWS == 2:
            # The second row shares the prefix unless it starts a sequence
            # or sub-block. Its diagonal is always computed separately.
            if IS_VARLEN:
                local1 = token + 1 - tl.max(tl.where(starts <= token + 1, starts, 0), 0)
            else:
                local1 = (token + 1) % T
            col1 = local1 % BC
            q1 = tl.load(Q + offsets + H * K).to(tl.float32)
            k1 = tl.load(K_ptr + offsets + H * K).to(tl.float32)
            gate1 = tl.load(G + offsets + H * K).to(tl.float32)
            kb1 = k1 * tl.load(Beta + rows + H).to(tl.float32)[:, None]
            diag1 = k1 * tl.exp2(gate1 - gate1)
            qk1 = tl.sum(q1 * diag1, axis=1) * scale
            kk1 = tl.sum(kb1 * diag1, axis=1) * 0.0
            tl.store(Aqk + (rows + H) * BT + local1 % BT, qk1)
            tl.store(Akk + (rows + H) * BC + col1, kk1)

        for distance in tl.static_range(0, BC):
            if distance == 0:
                key = k
                g = gate
            else:
                # Single rows can overlap two loads per loop bound check.
                if ROWS == 2 or distance % 2 == 0:
                    if distance > col:
                        return
                other = offsets - distance * (H * K)
                if ROWS == 2:
                    key = tl.load(K_ptr + other).to(tl.float32)
                    g = tl.load(G + other).to(tl.float32)
                else:
                    key = tl.load(K_ptr + other, distance <= col, 0).to(tl.float32)
                    g = tl.load(G + other, distance <= col, 0).to(tl.float32)
            weighted = key * tl.exp2(gate - g)
            qk = tl.sum(q * weighted, axis=1) * scale
            kk = tl.sum(k_beta * weighted, axis=1)
            if distance == 0:
                # Keep NaNs from invalid products on the diagonal.
                kk *= 0.0
            dest_q = rows * BT + local % BT - distance
            dest_k = rows * BC + col - distance
            if ROWS == 2:
                w1 = key * tl.exp2(gate1 - g)
                qk1 = tl.sum(q1 * w1, axis=1) * scale
                kk1 = tl.sum(kb1 * w1, axis=1)
                tl.store(Aqk + dest_q, qk)
                tl.store(Akk + dest_k, kk)
                tl.store(Aqk + dest_q + H * BT, qk1, col1 != 0)
                tl.store(Akk + dest_k + H * BC, kk1, col1 != 0)
            else:
                tl.store(Aqk + dest_q, qk, distance <= col)
                tl.store(Akk + dest_k, kk, distance <= col)


def chunk_kda_fwd_intra_token_parallel(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    sub_chunk_size: int = 16,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write causal diagonal sub-blocks, returning the original output buffers.

    q/k are [B,T,H,K], gk is [B,T,HV,K], beta is [B,T,HV],
    Aqk is [B,T,HV,BT], and Akk is [B,T,HV,BC]. gk contains already
    accumulated base-2 gates; no gate activation or normalization is performed.
    HV must be a positive multiple of H. All tensors must be contiguous on
    one accelerator, with float16, bfloat16 or float32 elements (q/k must
    share a dtype). Accumulation is float32. K is in [1,256].

    For each sequence-local token i, only j in its current BC sub-block with
    j <= i is written. Aqk uses column j % BT; Akk uses the sub-block-local
    column. Its finite-input diagonal is zero. All other elements remain
    unchanged. NaN/Inf follow the underlying floating-point arithmetic,
    including NaN from an invalid product on the diagonal.

    Packed varlen requires B=1 and a contiguous device int32/int64
    cu_seqlens: nondecreasing, starting at zero, ending at T. Empty sequences
    are allowed. These data-dependent preconditions are the caller's
    responsibility; this wrapper does not synchronize to inspect them.

    Noncontiguous layouts, overlapping outputs/inputs, autograd and Graph
    mode are unsupported. No CPU or external-library fallback is used.
    """
    logger.debug("GEMS CHUNK_KDA_FWD_INTRA_TOKEN_PARALLEL")
    tensors = (q, k, gk, beta, Aqk, Akk)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("q, k, gk, beta, Aqk and Akk must be tensors")
    if use_graph:
        raise NotImplementedError("Graph mode is not supported")
    if q.device.type == "cpu":
        raise NotImplementedError(
            "chunk_kda_fwd_intra_token_parallel requires an accelerator"
        )
    if any(tensor.device != q.device for tensor in tensors):
        raise ValueError("all tensors must be on the same device")
    if any(
        tensor.layout != torch.strided or not tensor.is_contiguous()
        for tensor in tensors
    ):
        raise NotImplementedError("only contiguous strided tensors are supported")
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if any(tensor.dtype not in dtypes for tensor in tensors):
        raise NotImplementedError("only float16, bfloat16 and float32 are supported")
    if q.dtype != k.dtype:
        raise ValueError("q and k must have the same dtype")
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        raise NotImplementedError(
            "only forward inference without autograd is supported"
        )
    if q.ndim != 4 or k.shape != q.shape or gk.ndim != 4:
        raise ValueError(
            "q/k must have equal [B,T,H,K] shapes and gk must be rank four"
        )
    B, T, H, K = q.shape
    HV = gk.shape[2]
    if H <= 0 or HV <= 0 or HV % H:
        raise ValueError("HV must be a positive multiple of positive H")
    if not 1 <= K <= 256:
        raise NotImplementedError("K must be in [1,256]")
    if gk.shape != (B, T, HV, K) or beta.shape != (B, T, HV):
        raise ValueError("gk or beta shape does not match q and HV")
    BT, BC = chunk_size, sub_chunk_size
    if type(BT) is not int or type(BC) is not int or BC <= 0 or BT <= 0 or BT % BC:
        raise ValueError(
            "chunk sizes must be positive integers with BT divisible by BC"
        )
    if Aqk.shape != (B, T, HV, BT) or Akk.shape != (B, T, HV, BC):
        raise ValueError("Aqk/Akk must have shapes [B,T,HV,BT] and [B,T,HV,BC]")
    if not isinstance(scale, (float, int)) or not math.isfinite(scale):
        raise ValueError("scale must be a finite real scalar")

    inputs = (q, k, gk, beta)
    N = B
    if cu_seqlens is not None:
        if not isinstance(cu_seqlens, torch.Tensor):
            raise TypeError("cu_seqlens must be a tensor")
        if B != 1 or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError(
                "packed varlen requires B=1 and at least two sequence offsets"
            )
        if cu_seqlens.device != q.device or cu_seqlens.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("cu_seqlens must be int32/int64 on the input device")
        if not cu_seqlens.is_contiguous():
            raise NotImplementedError("cu_seqlens must be contiguous")
        N = cu_seqlens.numel() - 1
        inputs += (cu_seqlens,)

    # Contiguous tensors occupy one byte interval, including storage offsets.
    for output, others in ((Aqk, inputs + (Akk,)), (Akk, inputs)):
        if not output.numel():
            continue
        start = output.data_ptr()
        end = start + output.numel() * output.element_size()
        for other in others:
            other_start = other.data_ptr()
            other_end = other_start + other.numel() * other.element_size()
            if other.numel() and start < other_end and other_start < end:
                raise NotImplementedError(
                    "outputs must not overlap inputs or each other"
                )
    if B == 0 or T == 0:
        return Aqk, Akk

    def grid(meta):
        return (B * T, triton.cdiv(HV, meta["BH"]))

    kernel = _intra_kernel
    if (
        _metax_short_dense_kernel is not None
        and cu_seqlens is None
        and B * T <= 256
        and HV >= 16
        and K <= 128
    ):
        kernel = _metax_short_dense_kernel
    with torch_device_fn.device(q.device):
        # Both head tiles must divide H, with all offsets in signed int32.
        if (
            _vendor == "nvidia"
            and H == HV
            and H % 4 == 0
            and K == 128
            and BT == 64
            and BC == 16
            and q.dtype in (torch.float16, torch.bfloat16)
            and (cu_seqlens is None or N <= 16)
            and B * T * H * K < 2**31
            and H <= 65535
        ):
            # Pair tokens only when even the wider tile leaves 8192 programs.
            rows = 2 if B * T % 2 == 0 and B * T * H >= 65536 else 1

            def aligned_grid(meta):
                return (B * T // rows, H // meta["BH"])

            _chunk_kda_intra_aligned_kernel[aligned_grid](
                q,
                k,
                gk,
                beta,
                Aqk,
                Akk,
                cu_seqlens,
                float(scale),
                T=T,
                N=N,
                H=H,
                K=K,
                BT=BT,
                BC=BC,
                ROWS=rows,
                IS_VARLEN=cu_seqlens is not None,
            )
            return Aqk, Akk
        if _vendor == "ascend":
            from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda_intra_token_parallel import (
                get_intra_launch,
            )

            launch = get_intra_launch(
                kernel, B * T, triton.cdiv(HV, _configs[0].kwargs["BH"])
            )
        else:
            launch = kernel[grid]
        launch(
            q,
            k,
            gk,
            beta,
            Aqk,
            Akk,
            cu_seqlens,
            float(scale),
            T=T,
            N=N,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            BC=BC,
            BK=triton.next_power_of_2(K),
            IS_VARLEN=cu_seqlens is not None,
        )
    return Aqk, Akk
