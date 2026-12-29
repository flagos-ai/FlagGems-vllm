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

"""Two token-tiled launches replace the merged pointer-select kernel on Ascend.

Triton-Ascend's
``TritonToUnstructureIncubated`` pass cannot lower the merged q/k pointer
select (``tl.where`` over two different base pointers) that the portable
single-launch kernel builds, so that kernel never compiles on a cold cache
here.  The head-per-program form is also the wrong geometry: 37 tokens x 28
heads is 1036 programs spending 0.127 ms on 0.47 MB of data.  This module
therefore launches the token-tiled kernel twice -- q with ``HAS_GATE=True``
and k with ``HAS_GATE=False`` -- so each launch owns exactly one base pointer
and one program covers up to 32 heads (37 x 2 programs).  The validation
contract and the shared launch constants are carried by a local copy of
``_prepare`` so this module has no dependency on the portable operator file;
the copy is kept byte-identical to it.
"""

from typing import NamedTuple, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import tunables

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


_CACHE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _default_warps(head_block: int) -> int:
    """Portable launch geometry for the per-head gate kernel.

    A 256-wide head block (``head_block // 64 == 4``) is the measured default;
    ``gate_warps`` still lets an environment override change it.  Vendors with
    their own measurement pass ``_num_warps_override`` to
    ``fused_qk_rmsnorm_rope_gate`` instead of branching here.
    """
    return max(1, head_block // 64)


class _LaunchPlan(NamedTuple):
    """Validated inputs plus the launch constants shared by every vendor."""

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
    ``_CACHE_DTYPES``) for this vendor module; it is the byte-identical copy of
    the portable ``_prepare`` so the operator file can be delivered on its own.
    It also owns ``HEAD_BLOCK``/``ROT_HALF_BLOCK``/``num_warps``/``num_stages`` so
    a vendor launch cannot drift from the portable one.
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
    # No autotuner: this is a bandwidth/latency-bound kernel and the launch
    # parameters are exposed as env overrides through utils/tunables.py
    # (FGV_* switches) instead of an in-process search, so autotune is
    # intentionally exempted per AGENTS.md rule 3.  A vendor module may pin the
    # warp count through the private override; the env switch still wins.
    num_warps = tunables.gate_warps(
        _num_warps_override
        if _num_warps_override is not None
        else _default_warps(head_block)
    )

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
    )


# No-autotune exemption: ROWS, HEAD_BLOCK, num_warps and num_stages are derived
# on the host from the head count and the 192 KB unified buffer, so the geometry
# is the fix rather than a search space -- a timed sweep has nothing to pick.

# Head rows per program for the Ascend token-tiled launch. 32 rows of
# ``head_dim`` in fp32 stay under ~96 KB of unified buffer per program (the
# 910B vector core holds 192 KB), which folds 24 q heads into a single
# program per token and halves the number of tiny programs for long token
# counts.
_TOKEN_TILE_ROWS = 32


@triton.jit(do_not_specialize=["eps", "norm_beta"])
def _fused_qk_rmsnorm_rope_gate_tok_kernel(
    in_ptr,
    w_ptr,
    out_ptr,
    gate_out_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    positions_stride_m,
    positions_stride_t,
    in_stride_t,
    out_stride_t,
    gate_stride_t,
    cache_stride_p,
    eps,
    norm_beta,
    num_heads,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    IN_ROW_STRIDE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
):
    """Token-tiled variant of the q/k body: one program per ``ROWS`` heads.

    Same math as ``_qk_rmsnorm_rope_head`` (including its ``INPUT_DTYPE``
    round-trip before the rotation), but the whole ``(ROWS, head_dim)`` tile is
    loaded, normalized and stored with row-wise reductions instead of one
    program per head. Ascend charges a fixed cost per program: the head-per-
    program form needs ``tokens * heads`` of them (1036 for 37 tokens, 24 q plus
    4 kv heads) and spends 0.127 ms on a shape whose data is 0.47 MB, while the
    same work in ``tokens * ceil(heads / ROWS)`` programs is ~10x fewer. Only
    used on that backend; every other backend keeps the single-launch merged
    form, whose pointer-``tl.where`` this one deliberately does not need (each
    launch owns one base pointer).

    One launch still handles one head set (q or k): selecting the base pointer
    by ``program_id`` would reintroduce the pointer select that
    ``TritonToUnstructureIncubated`` cannot lower on Ascend.
    """
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    head_mask = head < num_heads
    head_offs = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, HEAD_BLOCK), HEAD_BLOCK), HEAD_BLOCK
    )
    col_mask = head_offs < head_dim
    mask = head_mask[:, None] & col_mask[None, :]
    row_off = in_ptr + token * in_stride_t + head[:, None] * IN_ROW_STRIDE

    x = tl.load(row_off + head_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    # Gate copy first: its load/store pair is independent of the norm, so
    # issuing it before the math overlaps one HBM round trip (same reason the
    # per-head kernel loads the gate up front).
    if HAS_GATE:
        g = tl.load(row_off + head_dim + head_offs[None, :], mask=mask, other=0.0)
        tl.store(
            gate_out_ptr
            + token * gate_stride_t
            + head[:, None] * head_dim
            + head_offs[None, :],
            g,
            mask=mask,
        )

    var = tl.sum(x * x, axis=1) / head_dim
    inv_rms = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + head_offs, mask=col_mask, other=0.0).to(tl.float32) + norm_beta
    # Round-trip through INPUT_DTYPE so the RoPE input matches the storage
    # precision of the unfused (norm -> memory -> rope) reference.
    x_norm = (x * inv_rms[:, None] * w[None, :]).to(INPUT_DTYPE).to(tl.float32)

    out_off = out_ptr + token * out_stride_t + head[:, None] * head_dim
    if HAS_PASS:
        pass_mask = mask & (head_offs >= rotary_dim)[None, :]
        tl.store(out_off + head_offs[None, :], x_norm, mask=pass_mask)

    # Partial NeoX RoPE: recomputed on the smaller block (the reload hits L1),
    # exactly like the per-head kernel.
    rot_offs = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, ROT_HALF_BLOCK), ROT_HALF_BLOCK), ROT_HALF_BLOCK
    )
    rot_mask = rot_offs < half_rotary
    rmask = head_mask[:, None] & rot_mask[None, :]
    x_rot1 = tl.load(row_off + rot_offs[None, :], mask=rmask, other=0.0).to(tl.float32)
    x_rot2 = tl.load(
        row_off + half_rotary + rot_offs[None, :],
        mask=rmask,
        other=0.0,
    ).to(tl.float32)
    w_rot1 = (
        tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32) + norm_beta
    )
    w_rot2 = (
        tl.load(
            w_ptr + half_rotary + rot_offs,
            mask=rot_mask,
            other=0.0,
        ).to(tl.float32)
        + norm_beta
    )
    n1 = (x_rot1 * inv_rms[:, None] * w_rot1[None, :]).to(INPUT_DTYPE).to(tl.float32)
    n2 = (x_rot2 * inv_rms[:, None] * w_rot2[None, :]).to(INPUT_DTYPE).to(tl.float32)

    pos_t = tl.load(positions_ptr + token * positions_stride_t).to(tl.int64)
    if HAS_MROPE:
        pos_h = tl.load(
            positions_ptr + positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
        pos_w = tl.load(
            positions_ptr + 2 * positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
        is_h = (rot_offs % 3 == 1) & (rot_offs < 3 * MROPE_SECTION_H)
        is_w = (rot_offs % 3 == 2) & (rot_offs < 3 * MROPE_SECTION_W)
        pos = tl.where(is_h, pos_h, tl.where(is_w, pos_w, pos_t))
    else:
        pos = pos_t
    cache_offset = pos * cache_stride_p
    cos = tl.load(
        cos_sin_cache_ptr + cache_offset + rot_offs,
        mask=rot_mask,
        other=0.0,
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_offset + half_rotary + rot_offs,
        mask=rot_mask,
        other=0.0,
    ).to(tl.float32)

    o1 = n1 * cos[None, :] - n2 * sin[None, :]
    o2 = n2 * cos[None, :] + n1 * sin[None, :]
    tl.store(out_off + rot_offs[None, :], o1, mask=rmask)
    tl.store(
        out_off + half_rotary + rot_offs[None, :],
        o2,
        mask=rmask,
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
    """Fused QK-RMSNorm + partial RoPE + gate via Ascend token-tiled launches.

    Same public contract as the portable implementation, including the private
    ``_num_warps_override`` vendor hook; validation, output allocation and the
    shared launch constants come from the local ``_prepare`` copy.
    """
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

    common = dict(
        cos_sin_cache_ptr=cos_sin_cache,
        positions_ptr=positions,
        positions_stride_m=plan.positions_stride_m,
        positions_stride_t=plan.positions_stride_t,
        cache_stride_p=cos_sin_cache.stride(0),
        eps=plan.eps,
        norm_beta=plan.norm_beta,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        half_rotary=plan.half_rotary,
        INPUT_DTYPE=plan.input_dtype,
        HEAD_BLOCK=plan.head_block,
        ROT_HALF_BLOCK=plan.rot_half_block,
        HAS_PASS=plan.has_pass,
        HAS_MROPE=plan.has_mrope,
        MROPE_SECTION_H=plan.mrope_section_h,
        MROPE_SECTION_W=plan.mrope_section_w,
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
    )
    q_rows = min(triton.next_power_of_2(num_q_heads), _TOKEN_TILE_ROWS)
    k_rows = min(triton.next_power_of_2(num_kv_heads), _TOKEN_TILE_ROWS)
    with torch_device_fn.device(q_gate.device):
        _fused_qk_rmsnorm_rope_gate_tok_kernel[
            (plan.n_tokens, triton.cdiv(num_q_heads, q_rows))
        ](
            q_gate,
            q_weight,
            plan.q_out,
            plan.gate_out,
            in_stride_t=q_gate.stride(0),
            out_stride_t=plan.q_out.stride(0),
            gate_stride_t=plan.gate_out.stride(0),
            num_heads=num_q_heads,
            IN_ROW_STRIDE=2 * head_dim,
            ROWS=q_rows,
            HAS_GATE=True,
            **common,
        )
        _fused_qk_rmsnorm_rope_gate_tok_kernel[
            (plan.n_tokens, triton.cdiv(num_kv_heads, k_rows))
        ](
            k,
            k_weight,
            plan.k_out,
            plan.gate_out,
            in_stride_t=k.stride(0),
            out_stride_t=plan.k_out.stride(0),
            gate_stride_t=plan.gate_out.stride(0),
            num_heads=num_kv_heads,
            IN_ROW_STRIDE=head_dim,
            ROWS=k_rows,
            HAS_GATE=False,
            **common,
        )
    return plan.q_out, plan.k_out, plan.gate_out


__all__ = ["fused_qk_rmsnorm_rope_gate"]
