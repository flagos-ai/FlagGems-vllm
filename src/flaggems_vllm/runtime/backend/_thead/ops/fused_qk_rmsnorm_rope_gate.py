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

"""PPU needs its own copy: on PPU-ZW810E the best warp count flips with shape.

The 18-cell launch-shape x warps x stages factorial on PPU-ZW810E (2 shapes,
median of 5 rounds, PPU event quantum 0.04 us) leaves no single geometry that
clears both acceptance points: ``[37,12288]`` (plain RoPE, 28 q+kv heads)
reaches 1.120x vendor at 2 warps but 0.984x at the portable 4, while
``[37,8192]`` (MRoPE(11,11,10), 18 q+kv heads) reaches 1.080x at 4 warps but
only 1.059x at 2 (acceptance line 1.06).  ``num_stages`` cannot break the tie:
the kernel has no pipelineable loop, so stages 1/2/3 spread at most 0.08 us
with no consistent direction.  The warp choice is therefore made per shape, on
the host, before the launch; a single portable default cannot express it.
``FGV_GATE_NUM_WARPS`` still wins over ``_ppu_warps``.

Everything else is the portable implementation, copied into this file so the
operator is standalone: it imports nothing from the portable package.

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

One merged q/k launch, the form PPU lowers: the Ascend token-tiled two-launch
replacement is not copied here.

No torch compute operator is used on the production path: buffers are created
with ``torch.empty`` and every element of the result comes from the Triton
kernel.
"""

from typing import NamedTuple, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import tunables

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_CACHE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _qk_rmsnorm_rope_head(
    in_base,
    w_ptr,
    out_base,
    cos_sin_cache_ptr,
    positions_ptr,
    token,
    positions_stride_m,
    positions_stride_t,
    cache_stride_p,
    eps,
    norm_beta,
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
):
    """RMSNorm over the full head + partial NeoX RoPE for one (token, head).

    ``in_base``/``w_ptr``/``out_base`` are passed fully resolved by the caller,
    which selects them branch-free (``tl.where`` over offsets): this helper is
    the single copy of the body, shared by the q and k head sets.
    """
    # --- RMSNorm: variance over the full head_dim ---
    head_offs = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, HEAD_BLOCK), HEAD_BLOCK), HEAD_BLOCK
    )
    head_mask = head_offs < head_dim
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / head_dim
    inv_rms = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32) + norm_beta
    # Round-trip through INPUT_DTYPE so the RoPE input matches the storage
    # precision of the unfused (norm -> memory -> rope) reference.
    x_norm = (x * inv_rms * w).to(INPUT_DTYPE).to(tl.float32)

    # --- Pass-through tail [rotary_dim, head_dim): norm only, no rotation ---
    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= rotary_dim)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)

    # --- Partial NeoX RoPE on the first rotary_dim elements ---
    # Triton cannot slice a sub-vector of x_norm, so the normalized rotary
    # halves are recomputed on a smaller block (the reload hits L1).
    rot_offs = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, ROT_HALF_BLOCK), ROT_HALF_BLOCK), ROT_HALF_BLOCK
    )
    rot_mask = rot_offs < half_rotary
    x_rot1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    x_rot2 = tl.load(in_base + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    w_rot1 = (
        tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32) + norm_beta
    )
    w_rot2 = (
        tl.load(w_ptr + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        + norm_beta
    )
    x_rot1 = (x_rot1 * inv_rms * w_rot1).to(INPUT_DTYPE).to(tl.float32)
    x_rot2 = (x_rot2 * inv_rms * w_rot2).to(INPUT_DTYPE).to(tl.float32)

    # int64 position keeps the cache address away from int32 overflow.
    pos_t = tl.load(positions_ptr + token * positions_stride_t).to(tl.int64)
    if HAS_MROPE:
        # 2-D MRoPE on the *frequency* index (vLLM layout): every third
        # frequency belongs to the H/W position, the rest to the text one.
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
        cos_sin_cache_ptr + cache_offset + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_offset + half_rotary + rot_offs,
        mask=rot_mask,
        other=0.0,
    ).to(tl.float32)

    o1 = x_rot1 * cos - x_rot2 * sin
    o2 = x_rot2 * cos + x_rot1 * sin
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
):
    # int64 so that token * stride does not overflow int32 for large batches.
    token = tl.program_id(0).to(tl.int64)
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
    # both and stays a single launch.  Ascend cannot lower this pointer
    # select at all, which is why its vendor module ships a token-tiled
    # two-launch replacement; PPU lowers it and keeps this single launch.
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
    # Only q heads own a gate chunk.  The predicate (not a branch) keeps the
    # copy off the k path, and issuing the load here -- before the norm/RoPE
    # math below -- overlaps its HBM round trip with that work.  Loaded after
    # the body it exposes a full memory latency (~12% of the kernel at
    # tokens <= 4 on PPU/Hygon).
    gate_mask = (head_offs < head_dim) & (is_k == 0)
    g = tl.load(in_base + head_dim + head_offs, mask=gate_mask, other=0.0)

    _qk_rmsnorm_rope_head(
        in_base,
        w_ptr,
        out_base,
        cos_sin_cache_ptr,
        positions_ptr,
        token,
        positions_stride_m,
        positions_stride_t,
        cache_stride_p,
        eps,
        norm_beta,
        head_dim,
        rotary_dim,
        half_rotary,
        INPUT_DTYPE,
        HEAD_BLOCK,
        ROT_HALF_BLOCK,
        HAS_PASS,
        HAS_MROPE,
        MROPE_SECTION_H,
        MROPE_SECTION_W,
    )

    tl.store(gate_out_base + head_offs, g, mask=gate_mask)


def _ppu_warps(
    mrope_section: Optional[Sequence[int]],
    num_q_heads: int,
    num_kv_heads: int,
    head_block: int,
) -> int:
    """PPU-ZW810E warp count for the per-head gate kernel.

    Two warps is the measured choice for the wide plain-RoPE launch (28 q+kv
    heads); every MRoPE shape and every narrower head block keeps the
    head-block geometry (``head_block // 64``, i.e. 4 warps at 256 lanes).
    See the module docstring for the 18-cell evidence.  ``gate_warps`` still
    lets ``FGV_GATE_NUM_WARPS`` override the result, and
    ``_num_warps_override`` overrides this function.
    """
    if mrope_section is None and num_q_heads + num_kv_heads > 20:
        return 2
    return max(1, head_block // 64)


class _LaunchPlan(NamedTuple):
    """Validated inputs plus the launch constants used by this launch."""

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
    ``_CACHE_DTYPES``), and it also owns
    ``HEAD_BLOCK``/``ROT_HALF_BLOCK``/``num_warps``/``num_stages``.  This
    module is standalone: nothing here is shared with, or imported by, the
    portable implementation.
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
    # intentionally exempted per AGENTS.md rule 3.  The PPU rule below picks
    # the shape-dependent default; the private override and the env switch
    # both still win.
    num_warps = tunables.gate_warps(
        _num_warps_override
        if _num_warps_override is not None
        else _ppu_warps(mrope_section, num_q_heads, num_kv_heads, head_block)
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

    The keyword-only ``_num_warps_override`` is a private hook (kept for
    signature parity with the portable entry point); it is not part of the
    public contract and ``None`` (the default) keeps the PPU rule above.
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
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
    )
    with torch_device_fn.device(q_gate.device):
        _fused_qk_rmsnorm_rope_gate_kernel[(plan.n_tokens, num_q_heads + num_kv_heads)](
            *args, **constexprs
        )
    return plan.q_out, plan.k_out, plan.gate_out


__all__ = ["fused_qk_rmsnorm_rope_gate"]
