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
"""Portable Triton implementation and shared helpers for KDA ``chunk_gla_fwd_o_gk``.

Implements the channel-gated Kimi Delta Attention (KDA) output stage matching
``vllm.model_executor.layers.fla.ops.kda.chunk_gla_fwd_o_gk``:

  - ``bq = (q * scale).to(q.dtype)``
  - ``qg = (bq * exp2(g)).to(q.dtype)``
  - ``o = (qg @ h^T + tril(A).to(v.dtype) @ v).to(o.dtype)``

State ``h`` uses ``(total_chunks, H, V, K)`` or ``(B, chunks, H, V, K)``
(``V``-first) layout. ``A`` accepts ``bf16``, ``fp16``, or ``fp32``. Output
``o`` is written in place and returned.

Backend overrides live under:
  - ``flaggems_vllm.runtime.backend._ascend.FLA.chunk_gla_fwd_o_gk``
  - ``flaggems_vllm.runtime.backend._hygon.FLA.chunk_gla_fwd_o_gk``
  - ``flaggems_vllm.runtime.backend._metax.FLA.chunk_gla_fwd_o_gk``
"""

import logging
import math
from contextlib import nullcontext
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["chunk_gla_fwd_o_gk"]

_VALID_CHUNK_SIZES = (16, 32, 64, 128)


# ---------------------------------------------------------------------------
# Shared validation & device helpers
# ---------------------------------------------------------------------------


def _device_context(dev: torch.device):
    if dev.type == "cpu":
        return nullcontext()
    if dev.index is not None and dev.index == torch_device_fn.current_device():
        return nullcontext()
    return torch_device_fn.device(dev)


def _check_tensor(
    name: str,
    value: torch.Tensor,
    shape: Tuple[int, ...],
    device: torch.device,
    dtypes: Tuple[torch.dtype, ...],
) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if value.device != device:
        raise ValueError(f"{name} must be on {device}")
    if value.dtype not in dtypes:
        raise NotImplementedError(f"{name} dtype {value.dtype} is unsupported")
    if not value.is_contiguous():
        raise NotImplementedError(f"{name} must be contiguous")
    if value.numel() >= 2**31:
        raise NotImplementedError(f"{name} offsets must fit in signed int32")


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    a0, b0 = a.data_ptr(), b.data_ptr()
    return a0 < b0 + b.numel() * b.element_size() and (
        b0 < a0 + a.numel() * a.element_size()
    )


def _validate_inputs(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    o: torch.Tensor,
    scale: float,
    chunk_size: int,
) -> Tuple[int, int, int, int, int, int, int, torch.device, torch.dtype]:
    if not isinstance(q, torch.Tensor) or q.ndim != 4:
        raise ValueError("q must have shape (B, T, H, K)")
    if q.device.type == "cpu":
        raise NotImplementedError("chunk_gla_fwd_o_gk requires an accelerator device")
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError("chunk_gla_fwd_o_gk supports BF16 and FP16 only")
    if not q.is_contiguous():
        raise NotImplementedError("q must be contiguous")

    B, T, H, K = q.shape
    if min(B, H, K) <= 0 or not isinstance(v, torch.Tensor) or v.ndim != 4:
        raise ValueError("B, H, K and V must be positive")
    V = v.shape[-1]
    if V <= 0:
        raise ValueError("V must be positive")
    input_device = q.device
    dtype = q.dtype

    _check_tensor("v", v, (B, T, H, V), input_device, (dtype,))
    if max(q.numel(), v.numel()) >= 2**31:
        raise NotImplementedError("tensor offsets must fit in signed int32")
    if chunk_size not in _VALID_CHUNK_SIZES:
        raise NotImplementedError("chunk_size must be 16, 32, 64, or 128")
    BT = chunk_size

    _check_tensor("g", g, (B, T, H, K), input_device, (torch.float32,))
    _check_tensor("A", A, (B, T, H, BT), input_device, (dtype, torch.float32))
    _check_tensor("o", o, (B, T, H, V), input_device, (dtype,))

    if not isinstance(h, torch.Tensor) or h.ndim not in (4, 5):
        raise ValueError("h must have shape (chunks, H, V, K) or (B, chunks, H, V, K)")
    if h.ndim == 5:
        expected_h_shape = (B, h.shape[1], H, V, K)
        state_chunks = B * h.shape[1]
    else:
        expected_h_shape = (h.shape[0], H, V, K)
        state_chunks = h.shape[0]
    _check_tensor("h", h, expected_h_shape, input_device, (dtype,))

    if any(_overlaps(o, x) for x in (q, v, g, A, h)):
        raise ValueError("o must not overlap any input tensor")
    if (
        not isinstance(scale, (float, int))
        or isinstance(scale, bool)
        or not math.isfinite(scale)
    ):
        raise ValueError("scale must be a finite Python number")

    return B, T, H, K, V, BT, state_chunks, input_device, dtype


# ---------------------------------------------------------------------------
# Device-side packed varlen index builder & sequence bound helpers
# ---------------------------------------------------------------------------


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
    count = tl.where(seq < N, tl.cdiv(tl.maximum(end - begin, 0), BT), 0)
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
    allow_inline: bool = False,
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
            raise ValueError("nonempty input requires chunk indices")
        if (
            allow_skip_single_indices
            and N == 1
            and chunk_indices.shape[0] == triton.cdiv(T, BT)
        ):
            return chunk_indices.shape[0], None, False
        return chunk_indices.shape[0], chunk_indices, False

    if N == 1:
        return triton.cdiv(T, BT), None, False

    NT = triton.cdiv(T, BT) + N - 1 if T else 0
    if allow_inline and N <= 8:
        return NT, None, True
    indices = torch.empty((NT, 2), device=input_device, dtype=torch.int64)
    if NT:
        _make_chunk_indices[(NT,)](
            cu_seqlens,
            indices,
            N,
            NT,
            BT,
            triton.next_power_of_2(N),
            num_warps=4,
            num_stages=1,
        )
    return NT, indices, True


@triton.jit
def _packed_sequence_bounds(offsets, tokens, chunk, block: tl.constexpr):
    start = tl.load(offsets)
    end = tl.load(offsets + 1)
    valid = (
        (start >= 0) & (start <= end) & (end <= tokens) & (chunk * block < end - start)
    )
    return start.to(tl.int32), end.to(tl.int32), valid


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
def _inline_packed_bounds(
    offsets, token_count, chunk, N: tl.constexpr, BT: tl.constexpr = 64
):
    i = tl.arange(0, 8)
    a = tl.load(offsets + i, i < N, other=0).to(tl.int32)
    b = tl.load(offsets + i + 1, i < N, other=0).to(tl.int32)
    counts = tl.cdiv(tl.maximum(b - a, 0), BT)
    end_chunks = tl.cumsum(counts)
    prev = end_chunks - counts
    belongs = (chunk >= prev) & (chunk < end_chunks) & (i < N)
    found = tl.sum(belongs.to(tl.int32), 0) == 1
    start = tl.sum(tl.where(belongs, a, 0), 0)
    end = tl.sum(tl.where(belongs, b, 0), 0)
    local = chunk - tl.sum(tl.where(belongs, prev, 0), 0)
    return (
        start,
        end,
        local,
        found & (start >= 0) & (end > start) & (end <= token_count),
    )


# ---------------------------------------------------------------------------
# Portable / NVIDIA Triton kernels
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["T"])
def chunk_gla_fwd_o_gk_kernel(
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
    INLINE_N: tl.constexpr = 0,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    valid = True
    local_t = i_t
    if IS_VARLEN and chunk_indices is None:
        if INLINE_N > 1:
            bos, eos, local_t, valid = _inline_packed_bounds(
                cu_seqlens, T, i_t, INLINE_N, BT
            )
        else:
            bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, i_t, BT)
    elif IS_VARLEN and PADDED_INDICES:
        valid = tl.load(chunk_indices + i_t * 2) >= 0

    if valid:
        if IS_VARLEN:
            i_tg = i_t
            if chunk_indices is not None:
                i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
                local_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            length = eos - bos
        else:
            NT = tl.cdiv(T, BT)
            i_tg = i_b * NT + i_t
            bos = i_b * T
            length = T

        m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
        b_o = tl.zeros([BT, BV], dtype=tl.float32)
        h_base = h + (i_tg * H + i_h).to(tl.int64) * (V * K)

        for i_k in range(tl.cdiv(K, BK)):
            p_q = tl.make_block_ptr(
                q + (bos * H + i_h) * K,
                (length, K),
                (H * K, 1),
                (local_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            p_g = tl.make_block_ptr(
                g + (bos * H + i_h) * K,
                (length, K),
                (H * K, 1),
                (local_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            p_h = tl.make_block_ptr(
                h_base,
                (V, K),
                (K, 1),
                (i_v * BV, i_k * BK),
                (BV, BK),
                (1, 0),
            )
            b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
            b_q = (b_q.to(tl.float32) * scale).to(b_q.dtype)
            b_g = tl.load(p_g, boundary_check=(0, 1), padding_option="zero")
            b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(b_q.dtype)
            b_h = tl.load(p_h, boundary_check=(0, 1), padding_option="zero")
            b_o = tl.dot(
                b_qg, tl.trans(b_h).to(b_qg.dtype), acc=b_o, input_precision="ieee"
            )

        p_v = tl.make_block_ptr(
            v + (bos * H + i_h) * V,
            (length, V),
            (H * V, 1),
            (local_t * BT, i_v * BV),
            (BT, BV),
            (1, 0),
        )
        p_A = tl.make_block_ptr(
            A + (bos * H + i_h) * BT,
            (length, BT),
            (H * BT, 1),
            (local_t * BT, 0),
            (BT, BT),
            (1, 0),
        )
        p_o = tl.make_block_ptr(
            o + (bos * H + i_h) * V,
            (length, V),
            (H * V, 1),
            (local_t * BT, i_v * BV),
            (BT, BV),
            (1, 0),
        )
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
        b_A = tl.load(p_A, boundary_check=(0, 1), padding_option="zero")
        b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
        b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@libentry()
@triton.jit(do_not_specialize=["T"])
def _chunk_gla_fwd_o_gk_128_kernel(
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    valid = True
    local_t = i_t
    if IS_VARLEN and chunk_indices is None:
        bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, i_t, BT)
    elif IS_VARLEN and PADDED_INDICES:
        valid = tl.load(chunk_indices + i_t * 2) >= 0

    if valid:
        if IS_VARLEN:
            i_tg = i_t
            if chunk_indices is not None:
                i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
                local_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            length = eos - bos
        else:
            NT = tl.cdiv(T, BT)
            i_tg = i_b * NT + i_t
            bos = i_b * T
            length = T

        rows = local_t * BT + tl.arange(0, BT)
        cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
        ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
        ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
        base = bos * H + i_h
        h_base = h + (i_tg * H + i_h).to(tl.int64) * (V * K)
        m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]

        if (local_t + 1) * BT <= length:
            q_offs = (base + rows[:, None] * H) * K + ck[None, :]
            h_offs = cv[:, None] * K + ck[None, :]
            b_q = (tl.load(q + q_offs).to(tl.float32) * scale).to(q.dtype.element_ty)
            b_g = tl.load(g + q_offs)
            b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
            b_h = tl.load(h_base + h_offs)
            b_o = tl.zeros([BT, V], dtype=tl.float32)
            b_o = tl.dot(b_qg, tl.trans(b_h), acc=b_o, input_precision="ieee")
            a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
            v_offs = (base + rows[:, None] * H) * V + cv[None, :]
            b_A = tl.load(A + a_offs)
            b_v = tl.load(v + v_offs)
            b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
            b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
            tl.store(o + v_offs, b_o.to(o.dtype.element_ty))
        else:
            rmask = rows < length
            q_offs = (base + rows[:, None] * H) * K + ck[None, :]
            h_offs = cv[:, None] * K + ck[None, :]
            b_q = (
                tl.load(q + q_offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                * scale
            ).to(q.dtype.element_ty)
            b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0)
            b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
            b_h = tl.load(h_base + h_offs)
            b_o = tl.zeros([BT, V], dtype=tl.float32)
            b_o = tl.dot(b_qg, tl.trans(b_h), acc=b_o, input_precision="ieee")
            a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
            v_offs = (base + rows[:, None] * H) * V + cv[None, :]
            b_A = tl.load(A + a_offs, mask=rmask[:, None], other=0.0)
            b_v = tl.load(v + v_offs, mask=rmask[:, None], other=0.0)
            b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
            b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
            tl.store(o + v_offs, b_o.to(o.dtype.element_ty), mask=rmask[:, None])


def chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    o: torch.Tensor,
    scale: float,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Compute KDA chunk output ``o`` in place and return ``o``."""
    logger.debug("GEMS CHUNK_GLA_FWD_O_GK")
    B, T, H, K, V, BT, state_chunks, input_device, _dtype = _validate_inputs(
        q, v, g, A, h, o, scale, chunk_size
    )
    with _device_context(input_device):
        NT, chunk_indices, generated = _prepare_indices(
            input_device,
            B,
            T,
            BT,
            cu_seqlens,
            chunk_indices,
            allow_skip_single_indices=True,
        )
        minimum = triton.cdiv(T, BT) if generated else NT * B
        maximum = NT if cu_seqlens is not None else NT * B
        if not minimum <= state_chunks <= maximum:
            raise ValueError("h has the wrong number of chunks")
        if not T:
            return o

        if BT == 64 and K == 128 and V == 128:
            _chunk_gla_fwd_o_gk_128_kernel[(NT, B * H)](
                q,
                v,
                g,
                h,
                o,
                A,
                cu_seqlens,
                chunk_indices,
                float(scale),
                T,
                H,
                K,
                V,
                BT,
                cu_seqlens is not None,
                generated,
                num_warps=4,
                num_stages=2,
            )
            return o

        BK = 64
        BV = 64
        chunk_gla_fwd_o_gk_kernel[(triton.cdiv(V, BV), NT, B * H)](
            q,
            v,
            g,
            h,
            o,
            A,
            cu_seqlens,
            chunk_indices,
            float(scale),
            T,
            H,
            K,
            V,
            BT,
            BK,
            BV,
            cu_seqlens is not None,
            generated,
            num_warps=4,
            num_stages=2,
        )
    return o
