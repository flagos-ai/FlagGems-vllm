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
"""Standalone Triton implementation of fused QK-RMSNorm + partial RoPE + gate
split for MThreads (MUSA / MTT S5000).

MUSA needs its own copy because the platform's standard stack is FlagTree
0.7.0 / Triton 3.6.0 and the launch geometry is selected for that backend: one
program per (token, q-or-k head), every load issued before the math, and a
warp count chosen from the grid (``_musa_warps``).  The
portable module under ``flaggems_vllm/ops/`` also carries the Ascend/thead
overrides and the ``_num_warps_override`` hook threaded through ``_prepare``;
this copy owns the merged single-launch kernel and the platform's warp choice
instead, so no vendor branch is evaluated at runtime.

vLLM counterpart: ``vllm.model_executor.layers.fused_qk_norm_rope``
(``fused_qk_rmsnorm_rope_gate``), used by the Qwen3.5 attention path with
``attn_output_gate`` and NeoX-style partial RoPE. The unfused reference
sequence is ``split -> GemmaRMSNorm -> RoPE -> gate chunk``; this module
collapses it into a single launch.

Layout: ``q_gate`` is ``(n_tokens, num_q_heads * 2 * head_dim)`` holding
``[q | gate]`` per head, ``k`` is ``(n_tokens, num_kv_heads * head_dim)``.
The norm weights are the GemmaRMSNorm *effective* weight (``1 + weight``); the
cos/sin cache is ``(max_pos, rotary_dim)`` packed as ``[cos | sin]`` with the
half split at ``rotary_dim // 2``. Rotation is NeoX style, i.e. pairs
``(i, i + rotary_dim // 2)``.

No torch compute operator is used on the production path: buffers are created
with ``torch.empty`` and every element of the result comes from the Triton
kernel.
"""

import logging
from typing import NamedTuple, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import tunables

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_CACHE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _qk_rmsnorm_rope_head(
    x,
    w,
    x_rot1,
    x_rot2,
    w_rot1,
    w_rot2,
    cos,
    sin,
    out_base,
    head_offs,
    head_mask,
    rot_offs,
    rot_mask,
    eps,
    norm_beta,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HAS_PASS: tl.constexpr,
):
    """RMSNorm over the full head + partial NeoX RoPE on pre-loaded values.

    The caller issues every load (x/w, the rotary halves of both, cos/sin and
    the gate copy) before any arithmetic, so their memory latency overlaps
    instead of serialising behind the reduction; this helper is the single
    copy of the math and the stores, shared by the q and k head sets.
    """
    var = tl.sum(x * x, axis=0) / head_dim
    inv_rms = tl.rsqrt(var + eps)
    wf = w.to(tl.float32) + norm_beta
    # Round-trip through INPUT_DTYPE so the RoPE input matches the storage
    # precision of the unfused (norm -> memory -> rope) reference.
    x_norm = (x * inv_rms * wf).to(INPUT_DTYPE).to(tl.float32)
    # --- Pass-through tail [rotary_dim, head_dim): norm only, no rotation ---
    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= rotary_dim)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)
    # --- Partial NeoX RoPE on the first rotary_dim elements ---
    xr1 = (
        (x_rot1.to(tl.float32) * inv_rms * (w_rot1.to(tl.float32) + norm_beta))
        .to(INPUT_DTYPE)
        .to(tl.float32)
    )
    xr2 = (
        (x_rot2.to(tl.float32) * inv_rms * (w_rot2.to(tl.float32) + norm_beta))
        .to(INPUT_DTYPE)
        .to(tl.float32)
    )
    cosf = cos.to(tl.float32)
    sinf = sin.to(tl.float32)
    o1 = xr1 * cosf - xr2 * sinf
    o2 = xr2 * cosf + xr1 * sinf
    tl.store(out_base + rot_offs, o1, mask=rot_mask)
    tl.store(out_base + half_rotary + rot_offs, o2, mask=rot_mask)


@triton.jit(do_not_specialize=["eps", "norm_beta"])
def _fused_qk_rmsnorm_rope_gate_kernel(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    positions_stride_m,
    positions_stride_t,
    q_gate_stride_t,
    k_stride_t,
    q_out_stride_t,
    k_out_stride_t,
    gate_out_stride_t,
    cache_stride_p,
    eps,
    norm_beta,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    TOKEN_I64: tl.constexpr,
):
    # int64 only when the host checked that ``token * stride`` can overflow
    # int32; the 32-bit address path avoids the extra int64 multiply per
    # head on MUSA (~1-3% of the kernel at tokens >= 16).
    if TOKEN_I64:
        token = tl.program_id(0).to(tl.int64)
    else:
        token = tl.program_id(0)
    head = tl.program_id(1)
    is_k = head >= num_q_heads
    local_head = tl.where(is_k, head - num_q_heads, head)

    # The q/k head sets are merged branch-free: every address is a
    # ``tl.where`` over *offsets*, so no pointer is ever selected by a
    # runtime scalar and no value crosses a runtime branch.  A ``if is_k:``
    # region that defines the base pointers and is used after the merge
    # makes mtgpu (``operand #0 does not dominate this use``) and Hygon
    # (silent fp16 miscompilation of the pointer phi) reject the kernel;
    # duplicating the body into both arms does not help -- the merge itself
    # is what those backends cannot lower -- while this form compiles on
    # both and stays a single launch on MUSA.
    in_base = tl.where(is_k, k_ptr, q_gate_ptr) + tl.where(
        is_k,
        token * k_stride_t + local_head * head_dim,
        token * q_gate_stride_t + local_head * 2 * head_dim,
    )
    w_ptr = tl.where(is_k, k_weight_ptr, q_weight_ptr)
    out_base = (
        tl.where(is_k, k_out_ptr, q_out_ptr)
        + token * tl.where(is_k, k_out_stride_t, q_out_stride_t)
        + local_head * head_dim
    )
    gate_out_base = gate_out_ptr + token * gate_out_stride_t + local_head * head_dim

    head_offs = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, HEAD_BLOCK), HEAD_BLOCK), HEAD_BLOCK
    )
    head_mask = head_offs < head_dim
    rot_offs = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, ROT_HALF_BLOCK), ROT_HALF_BLOCK), ROT_HALF_BLOCK
    )
    rot_mask = rot_offs < half_rotary

    # Issue every load up front so their latencies overlap instead of
    # serialising behind the RMSNorm reduction (worth 6-16% on MUSA):
    # the gate copy (q heads only, predicated), the full head values and
    # weights, the rotary halves of both, and the positions -> cos/sin chain
    # (the longest dependency in the kernel).  For MRoPE the three position
    # loads go first -- they head that chain; plain positions ride with the
    # rest, which measured ~2-3% faster than putting the single load first.
    gate_mask = head_mask & (is_k == 0)
    if HAS_MROPE:
        # int64 position keeps the cache address away from int32 overflow.
        pos_t = tl.load(positions_ptr + token * positions_stride_t).to(tl.int64)
        pos_h = tl.load(
            positions_ptr + positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
        pos_w = tl.load(
            positions_ptr + 2 * positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
    g = tl.load(in_base + head_dim + head_offs, mask=gate_mask, other=0.0)
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0)
    x_rot1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0)
    x_rot2 = tl.load(in_base + half_rotary + rot_offs, mask=rot_mask, other=0.0)
    w_rot1 = tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0)
    w_rot2 = tl.load(w_ptr + half_rotary + rot_offs, mask=rot_mask, other=0.0)
    if HAS_MROPE:
        # 2-D MRoPE on the *frequency* index (vLLM layout): every third
        # frequency belongs to the H/W position, the rest to the text one.
        is_h = (rot_offs % 3 == 1) & (rot_offs < 3 * MROPE_SECTION_H)
        is_w = (rot_offs % 3 == 2) & (rot_offs < 3 * MROPE_SECTION_W)
        pos = tl.where(is_h, pos_h, tl.where(is_w, pos_w, pos_t))
    else:
        pos = tl.load(positions_ptr + token * positions_stride_t).to(tl.int64)
    cache_offset = pos * cache_stride_p
    cos = tl.load(cos_sin_cache_ptr + cache_offset + rot_offs, mask=rot_mask, other=0.0)
    sin = tl.load(
        cos_sin_cache_ptr + cache_offset + half_rotary + rot_offs,
        mask=rot_mask,
        other=0.0,
    )

    _qk_rmsnorm_rope_head(
        x,
        w,
        x_rot1,
        x_rot2,
        w_rot1,
        w_rot2,
        cos,
        sin,
        out_base,
        head_offs,
        head_mask,
        rot_offs,
        rot_mask,
        eps,
        norm_beta,
        head_dim,
        rotary_dim,
        half_rotary,
        INPUT_DTYPE,
        HAS_PASS,
    )

    tl.store(gate_out_base + head_offs, g, mask=gate_mask)


class _LaunchPlan(NamedTuple):
    """Validated inputs plus the launch constants of the MUSA launch."""

    n_tokens: int
    q_out: torch.Tensor
    k_out: torch.Tensor
    gate_out: torch.Tensor
    positions_stride_m: int
    positions_stride_t: int
    half_rotary: int
    head_block: int
    rot_half_block: int
    num_warps: int
    num_stages: int
    input_dtype: object
    has_pass: bool
    has_mrope: bool
    mrope_section_h: int
    mrope_section_w: int
    eps: float
    norm_beta: float
    token_i64: bool


def _musa_warps(
    n_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_block: int,
    has_mrope: bool,
) -> int:
    """MUSA (MTT S5000) warp count for the per-head gate kernel.

    The launch is one program per (token, head) and, after the load hoist,
    almost every shape is fastest with **one warp**: one warp covers the
    256-lane head block with 8 elements per thread and does the RMSNorm sum
    with a warp shuffle instead of a cross-warp shared-memory reduction.
    The one exception is a small MRoPE grid (fewer programs than S5000's 60
    SMs): its per-program latency dominates, and 8 warps (one lane per thread)
    shorten it.  Measured on S5000, official cases, 3-round medians, 96-112
    different kernels per point (bf16/fp16):

    * MRoPE, ``programs < 60`` (e.g. tokens=1, 18 programs): 8 warps,
      5.4-5.6 us vs 5.7-5.8 us at 1 warp
    * every other shape (tokens 1/4/37 plain, tokens 4/37 MRoPE): 1 warp,
      e.g. tokens=37 plain 5.2 us vs 6.1 us at 2 warps and 7.1 us at 4;
      tokens=4 plain 3.9-4.1 us vs 4.2-4.3 us at 4 warps

    ``gate_warps`` still lets ``FGV_GATE_NUM_WARPS`` override the result, and
    ``_num_warps_override`` overrides this function.
    """
    programs = n_tokens * (num_q_heads + num_kv_heads)
    if has_mrope and programs < 60:
        warps = 8
    else:
        warps = 1
    # One lane per thread is the natural ceiling; never drop below the
    # head-block floor that keeps a wide head from exceeding the register
    # file.
    max_useful = max(1, head_block // 32)
    min_useful = max(1, head_block // 256)
    return max(min_useful, min(warps, max_useful))


def _prepare(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section: Optional[Sequence[int]] = None,
    norm_beta: float = 0.0,
    *,
    _num_warps_override: Optional[int] = None,
) -> _LaunchPlan:
    """Validate arguments, allocate outputs, and derive launch metadata.

    This is the single copy of the dtype/stride/MRoPE contract (including
    ``_CACHE_DTYPES``) on this backend.  It also owns
    ``HEAD_BLOCK``/``ROT_HALF_BLOCK``/``num_warps``/``num_stages`` so the
    launch geometry is derived from the shape in one place.
    """
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
        raise ValueError(
            f"rotary_dim must be a positive even integer <= head_dim, "
            f"got rotary_dim={rotary_dim}, head_dim={head_dim}"
        )
    if num_q_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("num_q_heads, num_kv_heads and head_dim must be positive")
    if q_gate.ndim != 2 or k.ndim != 2:
        raise ValueError("q_gate and k must be 2-D")
    if q_gate.dtype not in _SUPPORTED_DTYPES or k.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            "fused_qk_rmsnorm_rope_gate supports bfloat16/float16 only, got "
            f"{q_gate.dtype}/{k.dtype}"
        )
    if q_gate.dtype != k.dtype:
        raise ValueError("q_gate and k must share a dtype")
    if q_gate.device != k.device:
        raise ValueError("q_gate and k must live on the same device")
    if q_gate.shape[0] != k.shape[0]:
        raise ValueError("q_gate and k must share the token dimension")
    if q_gate.shape[1] != num_q_heads * 2 * head_dim:
        raise ValueError(
            f"q_gate last dim must be num_q_heads * 2 * head_dim, got "
            f"{q_gate.shape[1]} vs {num_q_heads * 2 * head_dim}"
        )
    if k.shape[1] != num_kv_heads * head_dim:
        raise ValueError(
            f"k last dim must be num_kv_heads * head_dim, got {k.shape[1]} vs "
            f"{num_kv_heads * head_dim}"
        )
    if q_gate.stride(-1) != 1 or k.stride(-1) != 1:
        raise ValueError("q_gate and k must have unit stride on the last dim")
    for name, weight in (("q_weight", q_weight), ("k_weight", k_weight)):
        if weight.numel() != head_dim or weight.ndim != 1:
            raise ValueError(f"{name} must be 1-D with head_dim elements")
        if not weight.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if weight.dtype != q_gate.dtype or weight.device != q_gate.device:
            raise ValueError(f"{name} dtype/device must match q_gate")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != rotary_dim:
        raise ValueError(
            "cos_sin_cache must be (max_pos, rotary_dim), got "
            f"{tuple(cos_sin_cache.shape)} for rotary_dim={rotary_dim}"
        )
    if cos_sin_cache.stride(-1) != 1:
        raise ValueError("cos_sin_cache must have unit stride on the last dim")
    # The cache is read and promoted to fp32 inside the kernel, so it may use
    # any floating dtype independently of the inputs (vLLM dispatches the two
    # separately as well: qk_t from q_gate, cos_sin_t from the cache).
    if cos_sin_cache.dtype not in _CACHE_DTYPES:
        raise NotImplementedError(
            f"cos_sin_cache supports {_CACHE_DTYPES}, got {cos_sin_cache.dtype}"
        )
    if positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be int32 or int64")
    if not positions.is_contiguous():
        raise ValueError("positions must be contiguous")
    if mrope_section is not None:
        if len(mrope_section) != 3:
            raise ValueError("mrope_section must contain the T/H/W frequency counts")
        if sum(mrope_section) != rotary_dim // 2:
            raise ValueError(
                "mrope_section must sum to rotary_dim // 2, got "
                f"{tuple(mrope_section)} and rotary_dim={rotary_dim}"
            )
        if positions.ndim != 2 or positions.shape[0] != 3:
            raise ValueError("mrope_section requires a (3, n_tokens) positions tensor")
        if positions.shape[1] < q_gate.shape[0]:
            raise ValueError("positions must cover every token")
        positions_stride_m = positions.stride(0)
        positions_stride_t = positions.stride(1)
    else:
        if positions.ndim != 1:
            raise ValueError("1-D positions expected when mrope_section is None")
        if positions.numel() < q_gate.shape[0]:
            raise ValueError("positions must cover every token")
        positions_stride_m = 0
        positions_stride_t = positions.stride(0)
    if positions.device != q_gate.device:
        raise ValueError("positions must live on the q_gate device")
    if eps < 0:
        raise ValueError("eps must be non-negative")

    n_tokens = q_gate.shape[0]
    q_out = torch.empty(
        (n_tokens, num_q_heads * head_dim), dtype=q_gate.dtype, device=q_gate.device
    )
    k_out = torch.empty(
        (n_tokens, num_kv_heads * head_dim), dtype=k.dtype, device=k.device
    )
    gate_out = torch.empty_like(q_out)

    half_rotary = rotary_dim // 2
    head_block = tunables.gate_head_block(triton.next_power_of_2(head_dim))
    rot_half_block = tunables.gate_rot_half_block(triton.next_power_of_2(half_rotary))
    # No autotuner: this is a bandwidth/latency-bound kernel whose launch
    # parameters follow directly from the shape, so autotune is intentionally
    # exempted per AGENTS.md rule 3.  ``_musa_warps`` owns the MUSA warp count
    # (1 warp, or 8 for a tiny MRoPE grid); the private override wins, then
    # the env switch.
    num_warps = tunables.gate_warps(
        _num_warps_override
        if _num_warps_override is not None
        else _musa_warps(
            n_tokens,
            num_q_heads,
            num_kv_heads,
            head_block,
            mrope_section is not None,
        )
    )
    # 32-bit token arithmetic unless ``token * stride`` could exceed int32.
    # The check covers every tensor/position offset the kernel computes from
    # ``token`` (the cos/sin cache offset already uses int64 positions).
    max_stride = max(
        q_gate.stride(0),
        k.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        gate_out.stride(0),
        positions_stride_t,
        2 * positions_stride_m,
    )
    max_row = max(
        q_gate.shape[-1],
        k.shape[-1],
        q_out.shape[-1],
        k_out.shape[-1],
        gate_out.shape[-1],
    )
    token_i64 = (n_tokens * max_stride + max_row) >= 2**31 - 1

    return _LaunchPlan(
        n_tokens=n_tokens,
        q_out=q_out,
        k_out=k_out,
        gate_out=gate_out,
        positions_stride_m=positions_stride_m,
        positions_stride_t=positions_stride_t,
        half_rotary=half_rotary,
        head_block=head_block,
        rot_half_block=rot_half_block,
        num_warps=num_warps,
        num_stages=tunables.gate_stages(2),
        input_dtype=(tl.bfloat16 if q_gate.dtype == torch.bfloat16 else tl.float16),
        has_pass=rotary_dim < head_dim,
        has_mrope=mrope_section is not None,
        mrope_section_h=(int(mrope_section[1]) if mrope_section is not None else 0),
        mrope_section_w=(int(mrope_section[2]) if mrope_section is not None else 0),
        eps=float(eps),
        norm_beta=float(norm_beta),
        token_i64=token_i64,
    )


def fused_qk_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section: Optional[Sequence[int]] = None,
    norm_beta: float = 0.0,
    *,
    _num_warps_override: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused split + QK-RMSNorm + partial RoPE + gate copy for Qwen3.5 attn.

    Args:
        q_gate: ``(n_tokens, num_q_heads * 2 * head_dim)`` per head ``[q|gate]``.
        k: ``(n_tokens, num_kv_heads * head_dim)``.
        q_weight: ``(head_dim,)`` RMSNorm weight (``norm_beta`` is added to it).
        k_weight: ``(head_dim,)`` RMSNorm weight (``norm_beta`` is added to it).
        cos_sin_cache: ``(max_pos, rotary_dim)`` packed ``[cos | sin]``.
        positions: ``(>= n_tokens,)`` int32/int64 text positions, or
            ``(3, >= n_tokens)`` int32/int64 2-D MRoPE positions.
        eps: RMSNorm epsilon.
        num_q_heads: number of query heads (after TP split).
        num_kv_heads: number of kv heads (after TP split).
        head_dim: per-head dimension.
        rotary_dim: rotated prefix length, even and ``<= head_dim``.
        mrope_section: ``(T, H, W)`` frequency counts for 2-D MRoPE; requires a
            ``(3, n_tokens)`` positions tensor and must sum to
            ``rotary_dim // 2``.
        norm_beta: scalar added to the RMSNorm weight (Gemma-style ``1 + w``).

    Returns:
        ``(q_out, k_out, gate_out)``, the first two rotated/normalized and the
        last the raw (pre-sigmoid) gate; all contiguous, same dtype as input.

    The keyword-only ``_num_warps_override`` is a private hook kept for parity
    with the portable signature; it overrides the shape-derived MUSA warp
    count (``FGV_GATE_NUM_WARPS`` still wins, as in the other backends).
    """
    logger.debug("GEMS_MTHREADS FUSED_QK_RMSNORM_ROPE_GATE")
    plan = _prepare(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        eps,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        mrope_section,
        norm_beta,
        _num_warps_override=_num_warps_override,
    )
    if plan.n_tokens == 0:
        return plan.q_out, plan.k_out, plan.gate_out

    args = (
        q_gate,
        k,
        plan.q_out,
        plan.k_out,
        plan.gate_out,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        plan.positions_stride_m,
        plan.positions_stride_t,
        q_gate.stride(0),
        k.stride(0),
        plan.q_out.stride(0),
        plan.k_out.stride(0),
        plan.gate_out.stride(0),
        cos_sin_cache.stride(0),
        plan.eps,
        plan.norm_beta,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        plan.half_rotary,
    )
    constexprs = dict(
        INPUT_DTYPE=plan.input_dtype,
        HEAD_BLOCK=plan.head_block,
        ROT_HALF_BLOCK=plan.rot_half_block,
        HAS_PASS=plan.has_pass,
        HAS_MROPE=plan.has_mrope,
        MROPE_SECTION_H=plan.mrope_section_h,
        MROPE_SECTION_W=plan.mrope_section_w,
        TOKEN_I64=plan.token_i64,
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
    )
    with torch_device_fn.device(q_gate.device):
        _fused_qk_rmsnorm_rope_gate_kernel[(plan.n_tokens, num_q_heads + num_kv_heads)](
            *args, **constexprs
        )
    return plan.q_out, plan.k_out, plan.gate_out


__all__ = ["fused_qk_rmsnorm_rope_gate"]
