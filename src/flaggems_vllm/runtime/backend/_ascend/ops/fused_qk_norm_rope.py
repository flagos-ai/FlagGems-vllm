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

"""Read GPT-J pairs as two stride-2 tiles: no cross-lane permute on Ascend.

On Ascend the generic interleaved (GPT-J) path is 35-40x slower than the
pair-tile path for the same shape (143us vs 3.0us on 910B4): the register
permute (``tl.reshape`` / ``tl.split`` / ``tl.join``) drops the predicate mask
layout, so the masked lanes no longer line up with the loaded tile and the
resulting shuffle dominates the runtime. This module therefore reads the GPT-J
pairs directly as two stride-2 tiles (even and odd columns of the same head,
i.e. ``qkv[..., 2 * i]`` paired with ``qkv[..., 2 * i + 1]``), which needs no
cross-lane permute.

The module is self-contained so the Ascend lane can be delivered on its own:
the validation, the in-place contract, the shape derivation (``half_rotary``,
``is_neox``, head rows, grid, warps, stages) and the NeoX / non-power-of-two
fallback kernels are byte-identical copies of the portable module's
``_validate_and_plan``, ``_launch_paired``, ``_launch_generic`` and
``_launch``; only the interleaved pair-tile kernel is Ascend-specific.

The public signature is identical to the generic function.
"""

import logging
import os
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import tunables

logger = logging.getLogger(__name__)


# Reused scratch buffers for the Ascend + TRITON_ALL_BLOCKS_PARALLEL=1 path.
# The buffer only ever backs one launch at a time (same stream, launch then
# copy back), so reusing it avoids paying an allocation + first-touch page
# fault on every call.  Keyed by (shape, dtype, device index); a differently
# shaped call gets its own buffer.
_SCRATCH_CACHE = {}


def _scratch_for(ref):
    key = (tuple(ref.shape), ref.dtype, ref.device.index)
    buf = _SCRATCH_CACHE.get(key)
    if buf is None:
        buf = torch.empty_like(ref)
        _SCRATCH_CACHE[key] = buf
    return buf


_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


_CACHE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


_SUPPORTED_HEAD_DIMS = (64, 128, 256)


_TOKEN_HEADS_PER_WARP = (-1, 0, 1, 2, 4, 8)


# Rows (heads) of the 2D tile one program owns. A single head is only 128/256
# elements wide, i.e. one or two memory instructions per warp, so the kernel
# batches consecutive heads to reach a full-CTA tile.
# Default cap for rows-per-program; vendors can retune via
# FGV_QK_NORM_ROPE_HEAD_ROWS / FGV_QK_NORM_ROPE_NUM_WARPS (utils/tunables.py).
_HEAD_ROWS = tunables.token_heads_cap(16)


@triton.jit(do_not_specialize=["eps"])
def _fused_qk_norm_rope_kernel(
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    qkv_stride_t,
    cache_stride_p,
    eps,
    num_heads_q: tl.constexpr,
    num_heads_k: tl.constexpr,
    head_dim: tl.constexpr,
    head_block: tl.constexpr,
    half_block: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    IS_NEOX: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    STRIDE_ALIGN: tl.constexpr,
):
    # One program per (token, block of HEAD_BLOCK consecutive q/k heads). The
    # packed head index of a row is just ``rows``: the q heads [0, num_heads_q)
    # are followed by the k heads, and each row picks its own RMSNorm weight by
    # that index, so a block may straddle the q/k boundary.
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    cols = tl.arange(0, head_block)
    row_mask = rows < num_heads_q + num_heads_k
    col_mask = cols < head_dim
    mask = row_mask[:, None] & col_mask[None, :]

    if STRIDE_ALIGN > 1:
        # The row stride spans whole heads, which lets the compiler vectorize
        # the tile loads/stores instead of falling back to narrow accesses on
        # an unprovable alignment.
        qkv_stride_t = tl.multiple_of(qkv_stride_t, STRIDE_ALIGN)
    x_ptrs = qkv_ptr + token * qkv_stride_t + rows[:, None] * head_dim + cols[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    # Ascend: a predicate-masked load keeps the predicate attached to the
    # register tile, and the register-only reshape/split below then silently
    # drops lanes (whole rows garbage in the interleaved path). Materializing
    # the zeros with a select detaches the predicate. Verified on 910B4.
    x = tl.where(mask, x, 0.0)
    is_k = rows >= num_heads_q
    # Both weight vectors are tiny and L1-resident; selecting by value keeps the
    # row's weight choice branch-free.
    w_q = tl.load(q_weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    w_k = tl.load(k_weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    w = tl.where(is_k[:, None], w_k[None, :], w_q[None, :])

    var = tl.sum(x * x, axis=1) / head_dim
    inv_rms = tl.rsqrt(var + eps)
    # Same association as the C++ kernel: (rms_rcp * weight) * element.
    x_norm = x * (inv_rms[:, None] * w)

    if rotary_dim > 0:
        pos = tl.load(positions_ptr + token).to(tl.int64)
        cache = cos_sin_cache_ptr + pos * cache_stride_p
        if IS_NEOX:
            # Fallback for ratios the contiguous-half chunking does not cover:
            # reload the partner lanes (still in L1) and re-normalize them with
            # the identical fp32 expression.
            partner = tl.where(
                cols < half_rotary, cols + half_rotary, cols - half_rotary
            )
            sign = tl.where(cols < half_rotary, -1.0, 1.0)
            cos_idx = cols % half_rotary
            rot_mask = col_mask & (cols < rotary_dim)
            rot2 = row_mask[:, None] & rot_mask[None, :]
            cos = tl.load(cache + cos_idx, mask=rot_mask, other=1.0).to(tl.float32)
            sin = tl.load(cache + half_rotary + cos_idx, mask=rot_mask, other=0.0).to(
                tl.float32
            )
            x_p = tl.load(x_ptrs + (partner - cols)[None, :], mask=rot2, other=0.0)
            w_qp = tl.load(q_weight_ptr + partner, mask=rot_mask, other=0.0).to(
                tl.float32
            )
            w_kp = tl.load(k_weight_ptr + partner, mask=rot_mask, other=0.0).to(
                tl.float32
            )
            w_p = tl.where(is_k[:, None], w_kp[None, :], w_qp[None, :])
            n_p = x_p.to(tl.float32) * (inv_rms[:, None] * w_p)
            x_norm = x_norm * cos[None, :] + sign[None, :] * n_p * sin[None, :]
        else:
            # Interleaved (GPT-J) pairs ``2j`` with ``2j + 1``, which are
            # adjacent: the pairing is a two-way interleave of the last tile
            # axis, so a register-only reshape/split/join permutes it and no
            # partner reload (nor partner weight reload) is needed.
            j = tl.arange(0, half_block)
            rot_h = j < half_rotary
            cos_h = tl.load(cache + j, mask=rot_h, other=1.0).to(tl.float32)
            sin_h = tl.load(cache + half_rotary + j, mask=rot_h, other=0.0).to(
                tl.float32
            )
            even, odd = tl.split(tl.reshape(x_norm, (HEAD_BLOCK, half_block, 2)))
            n_even = even * cos_h[None, :] - odd * sin_h[None, :]
            n_odd = odd * cos_h[None, :] + even * sin_h[None, :]
            x_norm = tl.reshape(tl.join(n_even, n_odd), (HEAD_BLOCK, head_block))

    tl.store(x_ptrs, x_norm.to(INPUT_DTYPE), mask=mask)


@triton.jit(do_not_specialize=["eps"])
def _fused_qk_norm_rope_neox_kernel(
    qkv_ptr,
    qkv_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    qkv_stride_t,
    cache_stride_p,
    eps,
    num_heads_q: tl.constexpr,
    num_heads_k: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    STRIDE_ALIGN: tl.constexpr,
):
    """NeoX-paired variant: the row is read as ``[lo | hi | tail]`` tiles.

    NeoX pairs ``d`` with ``d + rotary_dim / 2``, so the rotary slice is two
    contiguous halves. Loading them as separate (uniformly strided) tiles keeps
    the rotation a pure elementwise op -- no permute/split of a wide tile, which
    makes the PPU backend's ``ppu-llc`` crash, and no per-lane partner reload.
    """
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    row_mask = rows < num_heads_q + num_heads_k
    if STRIDE_ALIGN > 1:
        qkv_stride_t = tl.multiple_of(qkv_stride_t, STRIDE_ALIGN)
    row_off = qkv_ptr + token * qkv_stride_t + rows[:, None] * head_dim
    out_row_off = qkv_out_ptr + token * qkv_stride_t + rows[:, None] * head_dim
    is_k = rows >= num_heads_q

    lo_c = tl.arange(0, half_rotary)
    lo_ptrs = row_off + lo_c[None, :]
    out_lo_ptrs = out_row_off + lo_c[None, :]
    hi_ptrs = row_off + (half_rotary + lo_c)[None, :]
    out_hi_ptrs = out_row_off + (half_rotary + lo_c)[None, :]
    lo = tl.load(lo_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    hi = tl.load(hi_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    acc = tl.sum(lo * lo, axis=1) + tl.sum(hi * hi, axis=1)
    if TAIL_BLOCK > 0:
        tc = tl.arange(0, TAIL_BLOCK) + rotary_dim
        t_valid = tc < head_dim
        tmask = row_mask[:, None] & t_valid[None, :]
        t_ptrs = row_off + tc[None, :]
        out_t_ptrs = out_row_off + tc[None, :]
        tail = tl.load(t_ptrs, mask=tmask, other=0.0).to(tl.float32)
        acc += tl.sum(tail * tail, axis=1)
        w_t = tl.where(
            is_k[:, None],
            tl.load(k_weight_ptr + tc, mask=t_valid, other=0.0).to(tl.float32)[None, :],
            tl.load(q_weight_ptr + tc, mask=t_valid, other=0.0).to(tl.float32)[None, :],
        )

    inv_rms = tl.rsqrt(acc / head_dim + eps)
    w_lo = tl.where(
        is_k[:, None],
        tl.load(k_weight_ptr + lo_c).to(tl.float32)[None, :],
        tl.load(q_weight_ptr + lo_c).to(tl.float32)[None, :],
    )
    w_hi = tl.where(
        is_k[:, None],
        tl.load(k_weight_ptr + half_rotary + lo_c).to(tl.float32)[None, :],
        tl.load(q_weight_ptr + half_rotary + lo_c).to(tl.float32)[None, :],
    )
    n_lo = lo * (inv_rms[:, None] * w_lo)
    n_hi = hi * (inv_rms[:, None] * w_hi)

    pos = tl.load(positions_ptr + token).to(tl.int64)
    cache = cos_sin_cache_ptr + pos * cache_stride_p
    cos = tl.load(cache + lo_c).to(tl.float32)
    sin = tl.load(cache + half_rotary + lo_c).to(tl.float32)
    out_lo = n_lo * cos[None, :] - n_hi * sin[None, :]
    out_hi = n_hi * cos[None, :] + n_lo * sin[None, :]

    tl.store(out_lo_ptrs, out_lo.to(INPUT_DTYPE), mask=row_mask[:, None])
    tl.store(out_hi_ptrs, out_hi.to(INPUT_DTYPE), mask=row_mask[:, None])
    if TAIL_BLOCK > 0:
        tl.store(
            out_t_ptrs,
            (tail * (inv_rms[:, None] * w_t)).to(INPUT_DTYPE),
            mask=tmask,
        )


class _Plan(NamedTuple):
    """Validated, backend-agnostic launch plan for :func:`fused_qk_norm_rope`.

    ``_validate_and_plan`` is the single source of truth for argument
    validation and for the in-place shape derivation; a vendor-specialized
    entry point only adds a kernel and a routing decision, then reuses this
    plan unchanged (see ``runtime/backend/_ascend/ops/fused_qk_norm_rope.py``).
    """

    is_neox: bool
    rotary_dim: int
    half_rotary: int
    head_block: int
    half_block: int
    head_rows: int
    tail_block: int
    num_warps: int
    num_stages: int
    grid: tuple
    qkv_stride_t: int
    input_dtype: object
    stride_align: int
    eps_value: float


def _validate_and_plan(
    qkv: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    head_dim: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    position_ids: torch.Tensor,
    forced_token_heads_per_warp: int = -1,
) -> Optional[_Plan]:
    """Validate the public arguments and derive the shared launch plan.

    Returns ``None`` for the degenerate empty launch (no tokens, or no q/k
    heads), which the public entry points turn into the documented no-op.
    """
    if qkv.dim() != 2:
        raise ValueError(
            f"qkv must be 2D [num_tokens, num_heads * head_dim], got {qkv.dim()}D"
        )
    if qkv.device.type == "cpu":
        # Any accelerator backend is fine here: the kernel is plain Triton.
        raise NotImplementedError(
            f"fused_qk_norm_rope needs an accelerator device, got {qkv.device}"
        )
    if qkv.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"fused_qk_norm_rope supports qkv dtypes {_SUPPORTED_DTYPES}, "
            f"got {qkv.dtype}"
        )
    if qkv.stride(1) != 1:
        raise ValueError(
            f"qkv last dimension must be contiguous, got stride {qkv.stride(1)}"
        )
    if head_dim not in _SUPPORTED_HEAD_DIMS:
        raise NotImplementedError(
            f"fused_qk_norm_rope supports head_dim in {_SUPPORTED_HEAD_DIMS}, "
            f"got {head_dim}"
        )
    if num_heads_q < 0 or num_heads_k < 0 or num_heads_v < 0:
        raise ValueError(
            "head counts must be non-negative, got "
            f"num_heads_q={num_heads_q}, num_heads_k={num_heads_k}, "
            f"num_heads_v={num_heads_v}"
        )

    total_heads = num_heads_q + num_heads_k + num_heads_v
    expected = total_heads * head_dim
    if qkv.shape[1] != expected:
        raise ValueError(
            "qkv.shape[1] must be (num_heads_q + num_heads_k + num_heads_v) * "
            f"head_dim = {expected}, got {qkv.shape[1]}"
        )

    for name, weight in (("q_weight", q_weight), ("k_weight", k_weight)):
        if weight.dim() != 1 or weight.numel() != head_dim:
            raise ValueError(
                f"{name} must be 1D with {head_dim} elements, "
                f"got shape {tuple(weight.shape)}"
            )
        if weight.device != qkv.device:
            raise ValueError(f"{name} must live on {qkv.device}, got {weight.device}")
        if weight.dtype != qkv.dtype:
            raise NotImplementedError(
                f"{name} dtype must match qkv dtype {qkv.dtype}, " f"got {weight.dtype}"
            )
        if weight.stride(0) != 1:
            raise ValueError(f"{name} must be contiguous")

    if cos_sin_cache.dim() != 2:
        raise ValueError(
            f"cos_sin_cache must be 2D [max_positions, rotary_dim], "
            f"got {cos_sin_cache.dim()}D"
        )
    if cos_sin_cache.device != qkv.device:
        raise ValueError(
            f"cos_sin_cache must live on {qkv.device}, got {cos_sin_cache.device}"
        )
    if cos_sin_cache.dtype not in _CACHE_DTYPES:
        raise NotImplementedError(
            f"cos_sin_cache supports dtypes {_CACHE_DTYPES}, "
            f"got {cos_sin_cache.dtype}"
        )
    rotary_dim = cos_sin_cache.shape[1]
    if rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be even, got {rotary_dim}")
    if rotary_dim > head_dim:
        raise ValueError(
            f"rotary_dim must not exceed head_dim={head_dim}, got {rotary_dim}"
        )
    if rotary_dim > 0 and cos_sin_cache.stride(1) != 1:
        raise ValueError(
            "cos_sin_cache last dimension must be contiguous, "
            f"got stride {cos_sin_cache.stride(1)}"
        )
    # vLLM's kernel rotates `rotary_dim / num_elems_per_thread` whole lane
    # chunks and pairs them with a `(rotary_dim / 2) / num_elems_per_thread`
    # offset computed with integer division, which is only exact when
    # rotary_dim / 2 is a multiple of head_dim / 32.
    grain = head_dim // 16
    if rotary_dim and rotary_dim % grain != 0:
        raise ValueError(
            f"rotary_dim must be a multiple of {grain} for head_dim={head_dim} "
            f"(vLLM lane-granularity constraint), got {rotary_dim}"
        )

    if position_ids.dim() != 1:
        raise ValueError(f"position_ids must be 1D, got {position_ids.dim()}D")
    n_tokens = qkv.shape[0]
    if position_ids.numel() != n_tokens:
        raise ValueError(
            "position_ids must hold one entry per token "
            f"({n_tokens}), got {position_ids.numel()}"
        )
    if position_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"position_ids must be int32 or int64, got {position_ids.dtype}"
        )
    if position_ids.device != qkv.device:
        raise ValueError(
            f"position_ids must live on {qkv.device}, got {position_ids.device}"
        )
    if eps is None or float(eps) < 0:
        raise ValueError(f"eps must be non-negative, got {eps}")
    if forced_token_heads_per_warp not in _TOKEN_HEADS_PER_WARP:
        raise ValueError(
            "forced_token_heads_per_warp must be one of "
            f"{_TOKEN_HEADS_PER_WARP}, got {forced_token_heads_per_warp}"
        )

    num_qk_heads = num_heads_q + num_heads_k
    if n_tokens == 0 or num_qk_heads == 0:
        return None

    half_rotary = rotary_dim // 2
    head_block = triton.next_power_of_2(head_dim)
    # One program owns ``head_rows`` consecutive q/k heads. A tile whose rows
    # are mostly padding still costs full bandwidth, so shrink it until the
    # padded height is within 25% of the real q+k head count. Two rows is the
    # floor: a one-row tile would leave the RMSNorm reduction entirely across
    # warps (measured slower, and it trips a miscompile on long inputs).
    # Guarded by tests/test_fused_qk_norm_rope.py::
    # test_mla_core_shape_matches_literal_reference; no public Triton issue is
    # linked yet, so keep the floor until the miscompile has a standalone repro.
    head_rows = max(2, min(_HEAD_ROWS, triton.next_power_of_2(num_qk_heads)))
    while (
        head_rows > 2
        and triton.cdiv(num_qk_heads, head_rows) * head_rows > 1.25 * num_qk_heads
    ):
        head_rows //= 2
    # Eight warps win as soon as a tile spans several rows (H100: the 16x128
    # tile drops from 28.5us to 20.9us); narrow tiles stay at four.
    num_warps = tunables.norm_rope_warps(8 if head_rows >= 8 else 4)
    # No autotuner: this is a single-launch, bandwidth/latency-bound op whose
    # launch parameters follow directly from the shape (see above), so autotune
    # is intentionally exempted for this operator.
    grid = (n_tokens, triton.cdiv(num_qk_heads, head_rows))
    qkv_stride_t = qkv.stride(0)
    tail_block = (
        0 if rotary_dim >= head_dim else triton.next_power_of_2(head_dim - rotary_dim)
    )
    return _Plan(
        is_neox=bool(is_neox),
        rotary_dim=rotary_dim,
        half_rotary=half_rotary,
        head_block=head_block,
        half_block=head_block // 2,
        head_rows=head_rows,
        tail_block=tail_block,
        num_warps=num_warps,
        num_stages=tunables.norm_rope_stages(2),
        grid=grid,
        qkv_stride_t=qkv_stride_t,
        input_dtype=tl.bfloat16 if qkv.dtype == torch.bfloat16 else tl.float16,
        stride_align=8 if qkv_stride_t % 8 == 0 else 1,
        eps_value=float(eps),
    )


def _launch_paired(
    plan: _Plan,
    kernel,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    head_dim: int,
    out_qkv=None,
) -> None:
    """Launch a paired-tile kernel (NeoX, or a vendor interleaved variant)."""
    out = qkv if out_qkv is None else out_qkv
    with torch_device_fn.device(qkv.device):
        kernel[plan.grid](
            qkv,
            out,
            q_weight,
            k_weight,
            cos_sin_cache,
            position_ids,
            plan.qkv_stride_t,
            cos_sin_cache.stride(0),
            plan.eps_value,
            num_heads_q=num_heads_q,
            num_heads_k=num_heads_k,
            head_dim=head_dim,
            rotary_dim=plan.rotary_dim,
            half_rotary=plan.half_rotary,
            TAIL_BLOCK=plan.tail_block,
            INPUT_DTYPE=plan.input_dtype,
            HEAD_BLOCK=plan.head_rows,
            STRIDE_ALIGN=plan.stride_align,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
        )


def _launch_generic(
    plan: _Plan,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    head_dim: int,
) -> None:
    """Launch the portable full-row kernel from the plan."""
    with torch_device_fn.device(qkv.device):
        _fused_qk_norm_rope_kernel[plan.grid](
            qkv,
            q_weight,
            k_weight,
            cos_sin_cache,
            position_ids,
            plan.qkv_stride_t,
            cos_sin_cache.stride(0),
            plan.eps_value,
            num_heads_q=num_heads_q,
            num_heads_k=num_heads_k,
            head_dim=head_dim,
            head_block=plan.head_block,
            half_block=plan.half_block,
            rotary_dim=plan.rotary_dim,
            half_rotary=plan.half_rotary,
            IS_NEOX=plan.is_neox,
            INPUT_DTYPE=plan.input_dtype,
            HEAD_BLOCK=plan.head_rows,
            STRIDE_ALIGN=plan.stride_align,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
        )


def _launch(
    plan: _Plan,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    head_dim: int,
) -> None:
    """Launch the portable path: NeoX paired kernel, else the generic kernel.

    Ascend / TRITON_ALL_BLOCKS_PARALLEL note
    ----------------------------------------
    ``flag_gems`` exports ``TRITON_ALL_BLOCKS_PARALLEL=1`` when it is imported
    (``flag_gems.runtime.backend._ascend.fused.sparse_attention``), and the
    production ``vllm-plugin-fl`` path always imports it, so Ascend runs keep
    that variable set.  Under it, an in-place kernel that reads and writes the
    same buffer across a large grid (96+ programs) leaves token 0's q rows
    unwritten on Ascend -- deterministically, and ``tl.debug_barrier()`` does
    not help; writing to a separate output buffer does.  We therefore launch
    the NeoX kernel into a scratch buffer on Ascend and copy back only the
    q/k region.  The gate is deliberately narrow (npu + the variable set):
    NVIDIA/MUSA/Hygon are correct in-place, and this module must not change
    global env state.  Cost: one ``empty_like(qkv)`` allocation and a q/k-sized
    copy per call, Ascend + ABP=1 only.
    """
    needs_scratch = (
        qkv.device.type == "npu"
        and os.environ.get("TRITON_ALL_BLOCKS_PARALLEL", "0") == "1"
    )
    logger.debug(
        "fused_qk_norm_rope: device=%s abp=%r scratch=%s",
        qkv.device.type,
        os.environ.get("TRITON_ALL_BLOCKS_PARALLEL"),
        needs_scratch,
    )
    scratch = None
    if needs_scratch and plan.is_neox and plan.rotary_dim > 0:
        # Reused buffer: the kernel writes every q/k element it loads (masks
        # only trim rows beyond nq+nk), and only that region is copied back,
        # so stale bytes from a previous call cannot reach the result.
        scratch = _scratch_for(qkv)
    if plan.is_neox and plan.rotary_dim > 0:
        _launch_paired(
            plan,
            _fused_qk_norm_rope_neox_kernel,
            qkv,
            q_weight,
            k_weight,
            cos_sin_cache,
            position_ids,
            num_heads_q,
            num_heads_k,
            head_dim,
            out_qkv=scratch,
        )
        if scratch is not None:
            # v is not written by this kernel; copying the whole qkv would
            # publish uninitialised rows.
            qkv[:, : (num_heads_q + num_heads_k) * head_dim].copy_(
                scratch[:, : (num_heads_q + num_heads_k) * head_dim]
            )
        return
    _launch_generic(
        plan,
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        position_ids,
        num_heads_q,
        num_heads_k,
        head_dim,
    )


# No-autotune exemption: num_warps, num_stages, HEAD_BLOCK and STRIDE_ALIGN all
# come from the shared ``_validate_and_plan`` plan, so this module only adds a
# geometry-free kernel -- there is no vendor-specific knob for a sweep to pick.


@triton.jit(do_not_specialize=["eps"])
def _fused_qk_norm_rope_intl_kernel(
    qkv_ptr,
    qkv_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    qkv_stride_t,
    cache_stride_p,
    eps,
    num_heads_q: tl.constexpr,
    num_heads_k: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    STRIDE_ALIGN: tl.constexpr,
):
    """Interleaved-pair variant of the NeoX kernel (``is_neox=False``).

    GPT-J order pairs ``2j`` with ``2j + 1``, so the rotary slice splits into an
    even and an odd stride-2 tile. Reading them as two tiles makes the rotation
    the same pure elementwise op as the NeoX path, with no permute of a wide
    tile: the generic kernel builds the pairs with
    ``tl.reshape``/``tl.split``/``tl.join``, which on Ascend costs ~140us for a
    4-token shape against ~3us here (910B4, see
    ``ascend/reports/20261129-op1op2-overhead.md``). Only used on that backend;
    every other backend keeps the generic kernel.

    ``half_rotary`` must be a power of two (the ``tl.arange`` extent), the same
    precondition the NeoX kernel already has; the host only routes here when it
    holds, otherwise the generic kernel handles the shape.
    """
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    row_mask = rows < num_heads_q + num_heads_k
    if STRIDE_ALIGN > 1:
        qkv_stride_t = tl.multiple_of(qkv_stride_t, STRIDE_ALIGN)
    row_off = qkv_ptr + token * qkv_stride_t + rows[:, None] * head_dim
    out_row_off = qkv_out_ptr + token * qkv_stride_t + rows[:, None] * head_dim
    is_k = rows >= num_heads_q

    pair = tl.arange(0, half_rotary)
    even_c = 2 * pair
    even_ptrs = row_off + even_c[None, :]
    odd_ptrs = even_ptrs + 1
    out_even_ptrs = out_row_off + even_c[None, :]
    out_odd_ptrs = out_even_ptrs + 1
    even = tl.load(even_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    odd = tl.load(odd_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    acc = tl.sum(even * even, axis=1) + tl.sum(odd * odd, axis=1)
    if TAIL_BLOCK > 0:
        tc = tl.arange(0, TAIL_BLOCK) + rotary_dim
        t_valid = tc < head_dim
        tmask = row_mask[:, None] & t_valid[None, :]
        t_ptrs = row_off + tc[None, :]
        out_t_ptrs = out_row_off + tc[None, :]
        tail = tl.load(t_ptrs, mask=tmask, other=0.0).to(tl.float32)
        acc += tl.sum(tail * tail, axis=1)
        w_t = tl.where(
            is_k[:, None],
            tl.load(k_weight_ptr + tc, mask=t_valid, other=0.0).to(tl.float32)[None, :],
            tl.load(q_weight_ptr + tc, mask=t_valid, other=0.0).to(tl.float32)[None, :],
        )

    inv_rms = tl.rsqrt(acc / head_dim + eps)
    w_even = tl.where(
        is_k[:, None],
        tl.load(k_weight_ptr + even_c).to(tl.float32)[None, :],
        tl.load(q_weight_ptr + even_c).to(tl.float32)[None, :],
    )
    w_odd = tl.where(
        is_k[:, None],
        tl.load(k_weight_ptr + even_c + 1).to(tl.float32)[None, :],
        tl.load(q_weight_ptr + even_c + 1).to(tl.float32)[None, :],
    )
    n_even = even * (inv_rms[:, None] * w_even)
    n_odd = odd * (inv_rms[:, None] * w_odd)

    pos = tl.load(positions_ptr + token).to(tl.int64)
    cache = cos_sin_cache_ptr + pos * cache_stride_p
    cos = tl.load(cache + pair).to(tl.float32)
    sin = tl.load(cache + half_rotary + pair).to(tl.float32)
    out_even = n_even * cos[None, :] - n_odd * sin[None, :]
    out_odd = n_odd * cos[None, :] + n_even * sin[None, :]

    tl.store(out_even_ptrs, out_even.to(INPUT_DTYPE), mask=row_mask[:, None])
    tl.store(out_odd_ptrs, out_odd.to(INPUT_DTYPE), mask=row_mask[:, None])
    if TAIL_BLOCK > 0:
        tl.store(
            out_t_ptrs,
            (tail * (inv_rms[:, None] * w_t)).to(INPUT_DTYPE),
            mask=tmask,
        )


def fused_qk_norm_rope(
    qkv: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    head_dim: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    position_ids: torch.Tensor,
    forced_token_heads_per_warp: int = -1,
) -> None:
    """Apply QK-RMSNorm + RoPE to ``qkv`` in place (Ascend specialization).

    Same contract as the portable ``fused_qk_norm_rope``; only the interleaved
    (GPT-J) route differs -- see the module docstring.
    """
    plan = _validate_and_plan(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight,
        k_weight,
        cos_sin_cache,
        is_neox,
        position_ids,
        forced_token_heads_per_warp,
    )
    if plan is None:
        return
    if (
        not plan.is_neox
        and plan.rotary_dim > 0
        and (plan.half_rotary & (plan.half_rotary - 1)) == 0
    ):
        import os as _os

        # Ascend + TRITON_ALL_BLOCKS_PARALLEL=1 miscompiles an in-place kernel
        # that reads and writes one buffer across a large grid: token 0's q
        # rows stay unwritten, deterministically.  tl.debug_barrier() does not
        # help; a separate output buffer does.  flag_gems exports that variable
        # on import, so production Ascend runs always have it.  Write through a
        # scratch buffer and copy back only q/k -- v is not written here, so a
        # whole-tensor copy would publish uninitialised rows.  Cost: one
        # empty_like(qkv) + a q/k-sized copy, npu + ABP=1 only.
        needs_scratch = (
            qkv.device.type == "npu"
            and _os.environ.get("TRITON_ALL_BLOCKS_PARALLEL", "0") == "1"
        )
        logger.debug(
            "fused_qk_norm_rope(intl): device=%s abp=%r scratch=%s",
            qkv.device.type,
            _os.environ.get("TRITON_ALL_BLOCKS_PARALLEL"),
            needs_scratch,
        )
        # Reused buffer; only the q/k region is copied back, and the kernel
        # writes that whole region (masks trim rows beyond nq+nk).
        scratch = _scratch_for(qkv) if needs_scratch else None
        _launch_paired(
            plan,
            _fused_qk_norm_rope_intl_kernel,
            qkv,
            q_weight,
            k_weight,
            cos_sin_cache,
            position_ids,
            num_heads_q,
            num_heads_k,
            head_dim,
            out_qkv=scratch,
        )
        if scratch is not None:
            qkv[:, : (num_heads_q + num_heads_k) * head_dim].copy_(
                scratch[:, : (num_heads_q + num_heads_k) * head_dim]
            )
        return
    _launch(
        plan,
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        position_ids,
        num_heads_q,
        num_heads_k,
        head_dim,
    )


__all__ = ["fused_qk_norm_rope"]
