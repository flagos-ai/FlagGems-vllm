# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Generic FlagTree (Triton) implementation and shared helpers for recompute_w_u_fwd.

Aligns with the KDA recompute_w_u_fwd interface in vLLM:
  vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py

Returns ``(w, u, None, kg)`` with exact low-precision truncation before matmul.
Backend overrides live under:
  - ``flaggems_vllm.runtime.backend._ascend.FLA.recompute_w_u_fwd``
  - ``flaggems_vllm.runtime.backend._hygon.FLA.recompute_w_u_fwd``
  - ``flaggems_vllm.runtime.backend._metax.ops.FLA.recompute_w_u_fwd``
  - ``flaggems_vllm.runtime.backend._mthreads.FLA.recompute_w_u_fwd``
  - ``flaggems_vllm.runtime.backend._thead.FLA.recompute_w_u_fwd``
"""

import logging
from contextlib import nullcontext
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["recompute_w_u_fwd"]


# ---------------------------------------------------------------------------
# Shared host validation & packed-sequence index preparation
# ---------------------------------------------------------------------------


def _check_tensor(
    name: str,
    value: torch.Tensor,
    shape: Tuple[int, ...],
    expected_device: torch.device,
    dtypes: Tuple[torch.dtype, ...],
) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if value.device != expected_device:
        raise ValueError(f"{name} must be on {expected_device}")
    if value.dtype not in dtypes:
        raise NotImplementedError(f"{name} dtype {value.dtype} is unsupported")
    if not value.is_contiguous():
        raise NotImplementedError(f"{name} must be contiguous")
    if value.numel() >= 2**31:
        raise NotImplementedError(f"{name} offsets must fit in signed int32")


def _validate_inputs(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    q: Optional[torch.Tensor],
    gk: Optional[torch.Tensor],
) -> Tuple[int, int, int, int, int, int, torch.device, torch.dtype]:
    if not isinstance(k, torch.Tensor) or k.ndim != 4:
        raise ValueError("k must have shape (B, T, H, K)")
    input_device, dtype = k.device, k.dtype
    if input_device.type == "cpu":
        raise NotImplementedError("recompute_w_u_fwd requires device tensors")
    if dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError("recompute_w_u_fwd supports BF16 and FP16 only")
    if not k.is_contiguous():
        raise NotImplementedError("k must be contiguous")
    B, T, H, K = k.shape
    if min(B, H, K) <= 0 or not isinstance(v, torch.Tensor) or v.ndim != 4:
        raise ValueError("B, H, K and V must be positive")
    V = v.shape[-1]
    if V <= 0:
        raise ValueError("V must be positive")
    if k.numel() >= 2**31:
        raise NotImplementedError("k offsets must fit in signed int32")
    _check_tensor("v", v, (B, T, H, V), input_device, (dtype,))

    if not isinstance(A, torch.Tensor) or A.ndim != 4:
        raise ValueError("A must have shape (B, T, H, BT)")
    BT = A.shape[-1]
    if BT not in (16, 32, 64, 128):
        raise NotImplementedError("chunk size BT must be 16, 32, 64 or 128")
    _check_tensor("A", A, (B, T, H, BT), input_device, (dtype,))
    _check_tensor("beta", beta, (B, T, H), input_device, (dtype, torch.float32))
    if gk is None:
        raise NotImplementedError("recompute_w_u_fwd requires gk")
    _check_tensor("gk", gk, (B, T, H, K), input_device, (torch.float32,))
    if q is not None:
        _check_tensor("q", q, (B, T, H, K), input_device, (dtype,))
    return B, T, H, K, V, BT, input_device, dtype


def _device_context(tensor_device: torch.device):
    if tensor_device.index == torch_device_fn.current_device():
        return nullcontext()
    return torch_device_fn.device(tensor_device)


@libentry()
@triton.jit
def _make_chunk_indices(
    cu,
    indices,
    N: tl.constexpr,
    NT: tl.constexpr,
    BT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    task = tl.program_id(0)
    seq = tl.arange(0, BLOCK)
    begin = tl.load(cu + seq, seq < N, 0)
    end = tl.load(cu + seq + 1, seq < N, 0)
    count = tl.where(seq < N, tl.cdiv(end - begin, BT), 0)
    prefix = tl.cumsum(count)
    owner = tl.min(tl.where((task < prefix) & (seq < N), seq, N), 0)
    start = tl.sum(tl.where(seq < owner, count, 0), 0)
    tl.store(indices + task * 2, tl.where(owner < N, owner, -1))
    tl.store(indices + task * 2 + 1, task - start)


def _prepare_indices(
    input_device: torch.device,
    B: int,
    T: int,
    BT: int,
    cu_seqlens: Optional[torch.Tensor],
    chunk_indices: Optional[torch.Tensor],
    *,
    allow_inline_short: bool = False,
    allow_inline_long: bool = False,
    allow_skip_single_indices: bool = False,
) -> Tuple[int, Optional[torch.Tensor], bool]:
    if cu_seqlens is None:
        if chunk_indices is not None:
            raise ValueError("chunk_indices requires cu_seqlens")
        return triton.cdiv(T, BT), None, False

    if B != 1 or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("packed sequences require B=1 and 1D cu_seqlens")
    _check_tensor(
        "cu_seqlens",
        cu_seqlens,
        cu_seqlens.shape,
        input_device,
        (torch.int32, torch.int64),
    )
    N = cu_seqlens.numel() - 1
    if N > 4096:
        raise NotImplementedError("at most 4096 packed sequences are supported")

    if chunk_indices is not None:
        if chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2:
            raise ValueError("chunk_indices must have shape (NT, 2)")
        _check_tensor(
            "chunk_indices",
            chunk_indices,
            chunk_indices.shape,
            input_device,
            (torch.int32, torch.int64),
        )
        if T and not chunk_indices.shape[0]:
            raise ValueError("nonempty input requires chunk_indices")
        if (
            allow_skip_single_indices
            and N == 1
            and chunk_indices.shape[0] == triton.cdiv(T, BT)
        ):
            return chunk_indices.shape[0], None, False
        return chunk_indices.shape[0], chunk_indices, False

    if N == 1:
        return triton.cdiv(T, BT), None, False
    if allow_inline_short and 1 < N <= 8 and T <= BT:
        return (N if T else 0), None, True

    NT = triton.cdiv(T, BT) + N - 1 if T else 0
    if allow_inline_long and N <= 8:
        return NT, None, True

    generated_indices = torch.empty((NT, 2), device=input_device, dtype=torch.int64)
    if NT:
        _make_chunk_indices[(NT,)](
            cu_seqlens,
            generated_indices,
            N,
            NT,
            BT,
            triton.next_power_of_2(N),
            num_warps=4,
            num_stages=1,
        )
    return NT, generated_indices, True


# ---------------------------------------------------------------------------
# Generic packed-sequence helpers & portable Triton kernel
# ---------------------------------------------------------------------------


@triton.jit
def _short_packed_bounds(
    offsets, tokens, owner, count: tl.constexpr, tile: tl.constexpr
):
    seq = tl.arange(0, tile)
    starts = tl.load(offsets + seq, seq < count, other=0)
    ends = tl.load(offsets + seq + 1, seq < count, other=0)
    start = tl.load(offsets + owner)
    end = tl.load(offsets + owner + 1)
    packed_chunk = tl.sum(((seq < owner) & (ends > starts)).to(tl.int32), 0)
    valid = (start >= 0) & (end > start) & (end <= tokens)
    return start.to(tl.int32), end.to(tl.int32), packed_chunk, valid


@triton.jit
def _packed_sequence_bounds(offsets, tokens, chunk, block: tl.constexpr):
    start = tl.load(offsets)
    end = tl.load(offsets + 1)
    valid = (
        (start >= 0) & (start <= end) & (end <= tokens) & (chunk * block < end - start)
    )
    return start.to(tl.int32), end.to(tl.int32), valid


@triton.jit
def _inline_packed_long(offsets, token_count, chunk, N: tl.constexpr):
    i = tl.arange(0, 8)
    a = tl.load(offsets + i, i < N, other=0).to(tl.int32)
    b = tl.load(offsets + i + 1, i < N, other=0).to(tl.int32)
    counts = tl.cdiv(tl.maximum(b - a, 0), 64)
    end_chunks = tl.cumsum(counts)
    previous = end_chunks - counts
    belongs = (chunk >= previous) & (chunk < end_chunks) & (i < N)
    found = tl.sum(belongs.to(tl.int32), 0) == 1
    start = tl.sum(tl.where(belongs, a, 0), 0)
    end = tl.sum(tl.where(belongs, b, 0), 0)
    local = chunk - tl.sum(tl.where(belongs, previous, 0), 0)
    return (
        start,
        end,
        local,
        found & (start >= 0) & (end > start) & (end <= token_count),
    )


@libentry()
@triton.jit(do_not_specialize=["T"])
def recompute_w_u_fwd_kernel(
    k,
    kg,
    v,
    beta,
    w,
    u,
    A,
    gk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
    SEQUENCES: tl.constexpr = 0,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    valid = True
    if IS_VARLEN and chunk_indices is None:
        if SEQUENCES > 1:
            bos, eos, _, valid = _short_packed_bounds(cu_seqlens, T, i_t, SEQUENCES, 8)
            i_t = 0
        else:
            bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, i_t, BT)
    elif IS_VARLEN and PADDED_INDICES:
        valid = tl.load(chunk_indices + i_t * 2) >= 0

    if valid:
        if IS_VARLEN:
            if chunk_indices is not None:
                i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
                i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            T = eos - bos
        else:
            bos = i_b * T

        p_b = tl.make_block_ptr(
            beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
        )
        p_A = tl.make_block_ptr(
            A + (bos * H + i_h) * BT,
            (T, BT),
            (H * BT, 1),
            (i_t * BT, 0),
            (BT, BT),
            (1, 0),
        )
        b_b = tl.load(p_b, boundary_check=(0,), padding_option="zero")
        b_A = tl.load(p_A, boundary_check=(0, 1), padding_option="zero")

        for i_v in range(tl.cdiv(V, BV)):
            p_v = tl.make_block_ptr(
                v + (bos * H + i_h) * V,
                (T, V),
                (H * V, 1),
                (i_t * BT, i_v * BV),
                (BT, BV),
                (1, 0),
            )
            p_u = tl.make_block_ptr(
                u + (bos * H + i_h) * V,
                (T, V),
                (H * V, 1),
                (i_t * BT, i_v * BV),
                (BT, BV),
                (1, 0),
            )
            b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
            b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
            b_u = tl.dot(b_A, b_vb, input_precision="ieee")
            tl.store(p_u, b_u.to(p_u.dtype.element_ty), boundary_check=(0, 1))

        for i_k in range(tl.cdiv(K, BK)):
            p_k = tl.make_block_ptr(
                k + (bos * H + i_h) * K,
                (T, K),
                (H * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            p_gk = tl.make_block_ptr(
                gk + (bos * H + i_h) * K,
                (T, K),
                (H * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            p_w = tl.make_block_ptr(
                w + (bos * H + i_h) * K,
                (T, K),
                (H * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            p_kg = tl.make_block_ptr(
                kg + (bos * H + i_h) * K,
                (T, K),
                (H * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_gk = tl.load(p_gk, boundary_check=(0, 1), padding_option="zero")
            b_kb = b_k * b_b[:, None] * tl.exp2(b_gk)
            last_idx = min(i_t * BT + BT, T) - 1
            o_k = i_k * BK + tl.arange(0, BK)
            b_gn = tl.load(
                gk + ((bos + last_idx) * H + i_h) * K + o_k, mask=o_k < K, other=0.0
            )
            tl.store(
                p_kg,
                (b_k * tl.exp2(b_gn - b_gk)).to(p_kg.dtype.element_ty),
                boundary_check=(0, 1),
            )
            b_w = tl.dot(b_A, b_kb.to(b_k.dtype), input_precision="ieee")
            tl.store(p_w, b_w.to(p_w.dtype.element_ty), boundary_check=(0, 1))


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    q: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
    """Compute ``(w, u, None, kg)`` for KDA chunked prefill."""
    logger.debug("GEMS RECOMPUTE_W_U_FWD")
    B, T, H, K, V, BT, input_device, _ = _validate_inputs(k, v, beta, A, q, gk)
    w = torch.empty_like(k)
    u = torch.empty_like(v)
    kg = torch.empty_like(k)

    with _device_context(input_device):
        NT, chunk_indices, generated = _prepare_indices(
            input_device, B, T, BT, cu_seqlens, chunk_indices
        )
        if not T:
            return w, u, None, kg

        seqs = (
            cu_seqlens.numel() - 1
            if cu_seqlens is not None and chunk_indices is None
            else 0
        )
        recompute_w_u_fwd_kernel[(NT, B * H)](
            k,
            kg,
            v,
            beta,
            w,
            u,
            A,
            gk,
            cu_seqlens,
            chunk_indices,
            T,
            H,
            K,
            V,
            BT,
            64,
            64,
            cu_seqlens is not None,
            generated,
            seqs,
            num_warps=4,
            num_stages=2 if BT <= 64 else 1,
        )
    return w, u, None, kg
