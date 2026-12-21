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

"""Fused Triton replacement for the AscendC ``kda_gate_cumsum`` operator.

The AscendC kernel parallelises varlen work as only ``seqNum * hv`` blocks,
so each block serially walks a whole sequence token by token on a handful of
AIV cores (varlen prefill uses <2% of the vector cores).  This Triton version
keeps the exact AscendC semantics while launching one program per
(chunk, head) tile:

    gate[t, h, d] = lower_bound * sigmoid((g[t, h, d] + dt_bias[h, d]) * exp(A_log[h]))
    gk[t, h, d]  = RCP_LN2 * sum_{t' in [chunk_start, t]} gate[t', h, d]

where chunk boundaries are aligned to each sequence start and the cumsum
resets every chunk (see
csrc/attention/kda_gate_cumsum/op_kernel/kda_gate_cumsum.cpp, ProcessTask /
ProcessChunk).
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

RCP_LN2 = tl.constexpr(1.4426950408889634)
MAX_CHUNK_SIZE = 1024

_SUPPORTED_G_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit(do_not_specialize=["lower_bound", "H", "T", "num_seqs", "chunk_size"])
def kda_gate_cumsum_kernel(
    g,
    A_log,
    dt_bias,
    cu_seqlens,
    chunk_indices,
    gk,
    lower_bound,
    H,
    T,
    num_seqs,
    head_dim,
    chunk_size,
    stride_gt,
    stride_gh,
    stride_gd,
    stride_a,
    stride_b,
    stride_cu,
    stride_ci0,
    stride_ci1,
    stride_ot,
    stride_oh,
    stride_od,
    BLOCK_D: tl.constexpr,
    BT: tl.constexpr,
    USE_CUMSUM_OP: tl.constexpr,
):
    i_c, i_h = tl.program_id(0), tl.program_id(1)
    seq_idx = tl.load(chunk_indices + i_c * stride_ci0).to(tl.int32)
    chunk_idx = tl.load(chunk_indices + i_c * stride_ci0 + stride_ci1).to(tl.int32)
    if seq_idx < 0 or seq_idx >= num_seqs or chunk_idx < 0:
        return
    bos = tl.maximum(tl.load(cu_seqlens + seq_idx * stride_cu).to(tl.int32), 0)
    eos = tl.minimum(tl.load(cu_seqlens + (seq_idx + 1) * stride_cu).to(tl.int32), T)
    start = bos + chunk_idx * chunk_size
    if start >= eos:
        return
    end = tl.minimum(start + chunk_size, eos)

    b_a = tl.load(A_log + i_h * stride_a).to(tl.float32)
    o_d = tl.arange(0, BLOCK_D)
    m_d = o_d < head_dim
    b_bias = tl.load(
        dt_bias + (i_h * head_dim + o_d) * stride_b,
        mask=m_d,
        other=0.0,
    ).to(tl.float32)

    # g/gk are [1, T, H, D]; strides are passed explicitly so strided views work.
    o_t = tl.arange(0, BT)
    m_t = start + o_t < end
    offs_g = (
        (start + o_t)[:, None] * stride_gt
        + (i_h * stride_gh)
        + o_d[None, :] * stride_gd
    )
    mask = m_t[:, None] & m_d[None, :]

    b_g = tl.load(g + offs_g, mask=mask, other=0.0).to(tl.float32)
    b_g = (b_g + b_bias[None, :]) * tl.exp(b_a)
    b_gate = lower_bound * tl.sigmoid(b_g)

    if USE_CUMSUM_OP:
        b_o = tl.cumsum(b_gate, axis=0)
    else:
        # Mask-dot cumsum: same result, friendlier to vector engines when the
        # associative scan lowers poorly.
        o_i = tl.arange(0, BT)
        m_s = tl.where(o_i[:, None] >= o_i[None, :], 1.0, 0.0).to(tl.float32)
        b_o = tl.dot(m_s, b_gate, allow_tf32=False)
    b_o = b_o * RCP_LN2

    offs_o = (
        (start + o_t)[:, None] * stride_ot
        + (i_h * stride_oh)
        + o_d[None, :] * stride_od
    )
    tl.store(gk + offs_o, b_o, mask=mask)


def _validate_inputs(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    lower_bound: float,
    chunk_size: int,
):
    Tensor = torch.Tensor
    if not (
        (type(g) is Tensor or isinstance(g, Tensor))
        and (type(A_log) is Tensor or isinstance(A_log, Tensor))
        and (type(dt_bias) is Tensor or isinstance(dt_bias, Tensor))
        and (type(cu_seqlens) is Tensor or isinstance(cu_seqlens, Tensor))
        and (type(chunk_indices) is Tensor or isinstance(chunk_indices, Tensor))
    ):
        raise ValueError(
            "g, A_log, dt_bias, cu_seqlens and chunk_indices must be tensors"
        )
    lb_t = type(lower_bound)
    if lb_t is not float and (
        lb_t is bool or not isinstance(lower_bound, (int, float))
    ):
        raise ValueError("lower_bound must be a float or int")
    cs_t = type(chunk_size)
    if (
        cs_t is not int and (cs_t is bool or not isinstance(chunk_size, int))
    ) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if chunk_size > MAX_CHUNK_SIZE:
        raise NotImplementedError(
            f"chunk_size > {MAX_CHUNK_SIZE} is not supported (got {chunk_size})"
        )

    dev = g.device
    if dev.type == "cpu":
        raise NotImplementedError(
            "g, A_log, dt_bias, cu_seqlens and chunk_indices must be on one accelerator device"
        )
    if (
        A_log.device != dev
        or dt_bias.device != dev
        or cu_seqlens.device != dev
        or chunk_indices.device != dev
    ):
        raise ValueError(
            "g, A_log, dt_bias, cu_seqlens and chunk_indices must be on one device"
        )

    g_dt = g.dtype
    if g_dt is not torch.bfloat16 and g_dt not in _SUPPORTED_G_DTYPES:
        raise NotImplementedError(
            f"g dtype {g_dt} is not supported; expected fp16, bf16 or fp32"
        )
    if A_log.dtype is not torch.float32 or dt_bias.dtype is not torch.float32:
        raise NotImplementedError("A_log and dt_bias must have dtype float32")
    cu_dt = cu_seqlens.dtype
    ci_dt = chunk_indices.dtype
    if cu_dt is not torch.int64 and cu_dt is not torch.int32:
        if cu_dt.is_floating_point or cu_dt is torch.bool:
            raise ValueError("cu_seqlens must be an integer tensor")
        raise NotImplementedError(
            "cu_seqlens and chunk_indices must have dtype int32 or int64"
        )
    if ci_dt is not torch.int64 and ci_dt is not torch.int32:
        if ci_dt.is_floating_point or ci_dt is torch.bool:
            raise ValueError("chunk_indices must be an integer tensor")
        raise NotImplementedError(
            "cu_seqlens and chunk_indices must have dtype int32 or int64"
        )

    g_shape = g.shape
    if len(g_shape) != 4:
        raise ValueError(f"expected g to be 4D [1, T, H, D], got {len(g_shape)}D")
    B, T, H, D = g_shape
    if B != 1 or H < 1 or D < 1:
        raise ValueError(
            f"expected g shape [1, T, H>=1, D>=1], got [{B}, {T}, {H}, {D}]"
        )
    a_shape = A_log.shape
    if len(a_shape) != 1 or a_shape[0] != H:
        raise ValueError(f"expected A_log shape [{H}], got {list(a_shape)}")
    b_shape = dt_bias.shape
    if len(b_shape) != 1 or b_shape[0] != H * D:
        raise ValueError(f"expected dt_bias shape [{H * D}], got {list(b_shape)}")
    cu_shape = cu_seqlens.shape
    if len(cu_shape) != 1 or cu_shape[0] < 1:
        raise ValueError(f"expected 1D non-empty cu_seqlens, got {list(cu_shape)}")
    if T > 0 and cu_shape[0] < 2:
        raise ValueError("cu_seqlens must have at least 2 elements when T > 0")
    ci_shape = chunk_indices.shape
    if len(ci_shape) != 2 or ci_shape[1] != 2:
        raise ValueError(f"expected chunk_indices shape [NT, 2], got {list(ci_shape)}")
    if T > 0 and ci_shape[0] < 1:
        raise ValueError("chunk_indices cannot be empty when T > 0")

    return dev, T, H, D, cu_shape[0] - 1, ci_shape[0]


def kda_gate_cumsum_triton(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    lower_bound: float,
    chunk_size: int = 64,
    num_warps: int = 4,
    use_cumsum_op: bool = True,
) -> torch.Tensor:
    """Compute the fused safe-gate + chunk-local cumsum in one Triton kernel.

    Args:
        g: ``[1, T, H, D]`` BSND gate input (bf16/fp32/fp16), any strides.
        A_log: ``[H]`` fp32 log-decay per head.
        dt_bias: ``[H * D]`` fp32 gate bias.
        cu_seqlens: ``[num_seqs + 1]`` int32/int64 device tensor.
        chunk_indices: ``[NT, 2]`` int32/int64 device tensor from
            :func:`prepare_chunk_indices` (pairs of (seq_idx, chunk_idx),
            chunk boundaries aligned to each sequence start).
        lower_bound: negative gate bound (e.g. -5.0).

    Returns:
        ``[1, T, H, D]`` fp32 contiguous tensor with the chunk-local cumsum of
        the gate, pre-multiplied by ``1 / ln(2)`` for ``chunk_kda_fwd``.
    """
    logger.debug("GEMS_ENFLAME KDA_GATE_CUMSUM")
    dev, T, H, D, num_seqs, NT = _validate_inputs(
        g, A_log, dt_bias, cu_seqlens, chunk_indices, lower_bound, chunk_size
    )
    gk = torch.empty((1, T, H, D), dtype=torch.float32, device=dev)
    if T == 0 or NT == 0:
        return gk

    # GCU stores int64 tensors in a narrowed 4-byte layout that Triton loads
    # at i64 width read interleaved garbage from; keep index loads in int32.
    if cu_seqlens.dtype is not torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)
    if chunk_indices.dtype is not torch.int32:
        chunk_indices = chunk_indices.to(torch.int32)

    eff_t = T if T < chunk_size else chunk_size
    BT = 16 if eff_t <= 16 else (1 << (eff_t - 1).bit_length())
    BLOCK_D = 16 if D <= 16 else (1 << (D - 1).bit_length())

    kda_gate_cumsum_kernel[(NT, H)](
        g,
        A_log,
        dt_bias,
        cu_seqlens,
        chunk_indices,
        gk,
        float(lower_bound),
        H,
        T,
        num_seqs,
        D,
        chunk_size,
        g.stride(1),
        g.stride(2),
        g.stride(3),
        A_log.stride(0),
        dt_bias.stride(0),
        cu_seqlens.stride(0),
        chunk_indices.stride(0),
        chunk_indices.stride(1),
        gk.stride(1),
        gk.stride(2),
        gk.stride(3),
        BLOCK_D=BLOCK_D,
        BT=BT,
        USE_CUMSUM_OP=use_cumsum_op,
        num_warps=num_warps,
        num_stages=2,
    )
    return gk
