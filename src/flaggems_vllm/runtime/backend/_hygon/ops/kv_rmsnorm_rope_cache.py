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

"""Hygon DCU v0/v1/v2 optimized KV RMSNorm + RoPE + paged-KV cache writeback.

``GET_FLAGGEMS_VERSION`` selects the implementation on every call:
- ``v0``: standard Triton only (no TLE import or calls, zero cross-warp barriers).
- ``v1`` / ``v2`` (default ``v1``): Triton + HCU TLE (``gpu.alloc`` /
  ``gpu.local_ptr`` / ``gpu.copy``) to merge the RoPE halves in LDS and issue
  coalesced full-row writes.
"""

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_VERSION_ENV = "GET_FLAGGEMS_VERSION"
_PA_MODES = ("PA", "PA_BNSD")
_UNIMPLEMENTED_MODES = ("Norm", "PA_NZ", "PA_BLK_BNSD", "PA_BLK_NZ")
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_GRID = 65535

# HCU TLE GPU primitives, imported lazily on the first v1/v2 call.
gpu = None


def resolve_version() -> str:
    """Return the implementation ``GET_FLAGGEMS_VERSION`` selects for this call."""
    version = os.environ.get(_VERSION_ENV, "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    return version


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _row_stride(tensor: torch.Tensor, name: str, unit_dim: int, width: int) -> int:
    """Validate a 4-D ``[outer, 1, inner, width]`` or ``[outer, inner, 1, width]`` tensor."""
    if tensor.dim() != 4 or tensor.shape[unit_dim] != 1 or tensor.shape[3] != width:
        raise ValueError(
            f"{name} has invalid shape {tuple(tensor.shape)} for width {width}"
        )
    outer, inner = (
        (tensor.shape[0], tensor.shape[2])
        if unit_dim == 1
        else (tensor.shape[0], tensor.shape[1])
    )
    so, si = (
        (tensor.stride(0), tensor.stride(2))
        if unit_dim == 1
        else (tensor.stride(0), tensor.stride(1))
    )
    if outer == 0 or inner == 0:
        return width
    if tensor.stride(3) != 1:
        raise ValueError(f"{name} must have unit stride in its last dimension")
    if inner == 1:
        if outer > 1 and so < width:
            raise ValueError(f"{name} rows must not overlap")
        return so if outer > 1 else width
    if si < width or (outer > 1 and so != inner * si):
        raise ValueError(f"{name} must have equally spaced non-overlapping rows")
    return si


def _check_arguments(
    kv, gamma, cos, sin, index, k_cache, ckv_cache, scales, cache_mode
):
    if cache_mode not in _PA_MODES:
        if cache_mode in _UNIMPLEMENTED_MODES:
            raise NotImplementedError(
                f"cache_mode {cache_mode!r} is not implemented; only PA / PA_BNSD"
            )
        raise ValueError(f"unsupported cache_mode {cache_mode!r}")
    if any(scale is not None for scale in scales):
        raise NotImplementedError(
            "quantized caches (scales / offsets) are not implemented"
        )
    if kv.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"kv must be float16 or bfloat16, got {kv.dtype}")
    for name, tensor in (
        ("gamma", gamma),
        ("cos", cos),
        ("sin", sin),
        ("index", index),
        ("k_cache", k_cache),
        ("ckv_cache", ckv_cache),
    ):
        if tensor.device != kv.device:
            raise ValueError(f"{name} must be on {kv.device}, got {tensor.device}")
    for name, tensor in (("gamma", gamma), ("cos", cos), ("sin", sin)):
        if tensor.dtype not in _FLOAT_DTYPES:
            raise ValueError(
                f"{name} must be floating point (fp16/bf16/fp32), got {tensor.dtype}"
            )
    if (
        gamma.dim() != 1
        or not _is_pow2(gamma.shape[0])
        or (gamma.shape[0] > 1 and gamma.stride(0) != 1)
    ):
        raise ValueError(
            f"gamma must be contiguous 1-D with power-of-2 length, got {tuple(gamma.shape)}"
        )
    rms_dim = gamma.shape[0]
    if cos.dim() != 4 or cos.shape[-1] < 2 or not _is_pow2(cos.shape[-1]):
        raise ValueError(
            f"cos must be 4-D with even power-of-2 last dim, got {tuple(cos.shape)}"
        )
    rope_dim = cos.shape[-1]
    if cos.shape != sin.shape or cos.shape[:3] != kv.shape[:3]:
        raise ValueError(
            f"cos and sin must have shape {tuple(kv.shape[:3]) + (rope_dim,)}"
        )
    row_kv = _row_stride(kv, "kv", 1, rms_dim + rope_dim)
    row_cos = _row_stride(cos, "cos", 1, rope_dim)
    row_sin = _row_stride(sin, "sin", 1, rope_dim)
    n_tokens = kv.shape[0] * kv.shape[2]
    if index.dtype != torch.int64:
        raise TypeError(f"index must be int64, got {index.dtype}")
    if (
        index.dim() != 1
        or index.shape[0] != n_tokens
        or (n_tokens > 1 and index.stride(0) != 1)
    ):
        raise ValueError(
            f"index must be contiguous 1-D with {n_tokens} elements, got {tuple(index.shape)}"
        )
    row_caches = []
    for name, cache, width in (
        ("k_cache", k_cache, rope_dim),
        ("ckv_cache", ckv_cache, rms_dim),
    ):
        if cache.dtype != kv.dtype:
            if cache.dtype == torch.int8:
                raise NotImplementedError(
                    f"{name} int8 quantization is not implemented"
                )
            raise ValueError(
                f"{name} dtype {cache.dtype} must match kv dtype {kv.dtype}"
            )
        row_caches.append(_row_stride(cache, name, 2, width))
    if k_cache.shape[:2] != ckv_cache.shape[:2]:
        raise ValueError(
            f"k_cache {tuple(k_cache.shape[:2])} and ckv_cache "
            f"{tuple(ckv_cache.shape[:2])} block mismatch"
        )
    if n_tokens > 0 and k_cache.shape[0] * k_cache.shape[1] == 0:
        raise ValueError("caches must be non-empty when n_tokens > 0")
    if n_tokens * max(row_kv, row_cos, row_sin, rms_dim, rope_dim) >= 2**31:
        raise ValueError(f"{n_tokens} tokens exceed int32 row offsets; split the call")
    return (
        n_tokens,
        rms_dim,
        rope_dim,
        (row_kv, row_cos, row_sin, row_caches[0], row_caches[1]),
    )


def _alloc_outputs(kv, rms_dim: int, rope_dim: int, is_output_kv: bool):
    if is_output_kv:
        k_rope = torch.empty(
            tuple(kv.shape[:-1]) + (rope_dim,), dtype=kv.dtype, device=kv.device
        )
        c_kv = torch.empty(
            tuple(kv.shape[:-1]) + (rms_dim,), dtype=kv.dtype, device=kv.device
        )
    else:
        k_rope = torch.empty((0,), dtype=kv.dtype, device=kv.device)
        c_kv = torch.empty((0,), dtype=kv.dtype, device=kv.device)
    return k_rope, c_kv


def _tile(n_tokens: int):
    """Return ``(tokens_per_program, num_warps)``; 1 wavefront carries 1 row."""
    return (1, 1) if n_tokens <= 512 else (2, 2)


@triton.jit
def _compute_kv_tile(
    kv_ptr,
    gamma,
    cos_ptr,
    sin_ptr,
    index_ptr,
    tile,
    n_tokens,
    epsilon,
    row_kv,
    row_cos,
    row_sin,
    RMS_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BT: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """Shared pure-Triton RMSNorm + interleaved RoPE computation for one tile."""
    HALF: tl.constexpr = ROPE_DIM // 2
    cols = tl.arange(0, RMS_DIM)
    half = tl.arange(0, HALF)
    rows = tile * BT + tl.arange(0, BT)
    reads = rows if ALIGNED else tl.minimum(rows, n_tokens - 1)
    slot = tl.load(index_ptr + reads)
    slot_ok = slot >= 0
    safe_slot = tl.where(slot_ok, slot, 0)

    x = tl.load(kv_ptr + reads[:, None] * row_kv + cols[None, :]).to(tl.float32)
    inv_rms = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) * (1.0 / RMS_DIM) + epsilon)
    y = (x * inv_rms[:, None] * gamma).to(kv_ptr.dtype.element_ty)

    # Direct [BT, HALF] loads keep each wavefront independent with zero barriers.
    rope_base = kv_ptr + reads[:, None] * row_kv + RMS_DIM
    even = tl.load(rope_base + 2 * half[None, :]).to(tl.float32)
    odd = tl.load(rope_base + 2 * half[None, :] + 1).to(tl.float32)
    cos_base = cos_ptr + reads[:, None] * row_cos
    sin_base = sin_ptr + reads[:, None] * row_sin
    cos1 = tl.load(cos_base + half[None, :]).to(tl.float32)
    cos2 = tl.load(cos_base + HALF + half[None, :]).to(tl.float32)
    sin1 = tl.load(sin_base + half[None, :]).to(tl.float32)
    sin2 = tl.load(sin_base + HALF + half[None, :]).to(tl.float32)
    first = (even * cos1 - odd * sin1).to(kv_ptr.dtype.element_ty)
    second = (odd * cos2 + even * sin2).to(kv_ptr.dtype.element_ty)
    return rows, safe_slot, slot_ok, y, first, second


@triton.jit
def _kv_rr_cache_v0_kernel(
    kv_ptr,
    gamma_ptr,
    cos_ptr,
    sin_ptr,
    index_ptr,
    k_cache_ptr,
    ckv_cache_ptr,
    k_rope_ptr,
    c_kv_ptr,
    n_tokens,
    epsilon,
    row_kv,
    row_cos,
    row_sin,
    row_k_cache,
    row_ckv_cache,
    RMS_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BT: tl.constexpr,
    OUTPUT_KV: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """Standard pure-Triton grid-stride RMSNorm + RoPE + paged cache kernel."""
    HALF: tl.constexpr = ROPE_DIM // 2
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    n_tiles = tl.cdiv(n_tokens, BT)
    cols = tl.arange(0, RMS_DIM)
    half = tl.arange(0, HALF)
    # 2-D load keeps gamma in the same [BT, RMS_DIM] layout as x (zero cross-warp LDS).
    gamma = tl.load(gamma_ptr + 0 * tl.arange(0, BT)[:, None] + cols[None, :]).to(
        tl.float32
    )

    for tile in range(pid, n_tiles, n_progs):
        rows, slot, slot_ok, y, first, second = _compute_kv_tile(
            kv_ptr,
            gamma,
            cos_ptr,
            sin_ptr,
            index_ptr,
            tile,
            n_tokens,
            epsilon,
            row_kv,
            row_cos,
            row_sin,
            RMS_DIM,
            ROPE_DIM,
            BT,
            ALIGNED,
        )
        out_mask = None if ALIGNED else (rows < n_tokens)[:, None]
        cache_mask = (
            slot_ok[:, None] if ALIGNED else ((rows < n_tokens) & slot_ok)[:, None]
        )
        if OUTPUT_KV:
            tl.store(
                c_kv_ptr + rows[:, None] * RMS_DIM + cols[None, :], y, mask=out_mask
            )
            tl.store(
                k_rope_ptr + rows[:, None] * ROPE_DIM + half[None, :],
                first,
                mask=out_mask,
            )
            tl.store(
                k_rope_ptr + rows[:, None] * ROPE_DIM + HALF + half[None, :],
                second,
                mask=out_mask,
            )
        k_rows = k_cache_ptr + slot[:, None] * row_k_cache
        tl.store(
            ckv_cache_ptr + slot[:, None] * row_ckv_cache + cols[None, :],
            y,
            mask=cache_mask,
        )
        tl.store(k_rows + half[None, :], first, mask=cache_mask)
        tl.store(k_rows + HALF + half[None, :], second, mask=cache_mask)


@triton.jit
def _kv_rr_cache_v1_kernel(
    kv_ptr,
    gamma_ptr,
    cos_ptr,
    sin_ptr,
    index_ptr,
    k_cache_ptr,
    ckv_cache_ptr,
    k_rope_ptr,
    c_kv_ptr,
    n_tokens,
    epsilon,
    row_kv,
    row_cos,
    row_sin,
    row_k_cache,
    row_ckv_cache,
    RMS_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BT: tl.constexpr,
    OUTPUT_KV: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """Triton + HCU TLE: grid-stride kernel merging RoPE halves in LDS for row copies."""
    HALF: tl.constexpr = ROPE_DIM // 2
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    n_tiles = tl.cdiv(n_tokens, BT)
    cols = tl.arange(0, RMS_DIM)
    half = tl.arange(0, HALF)
    rope_cols = tl.arange(0, ROPE_DIM)
    gamma = tl.load(gamma_ptr + 0 * tl.arange(0, BT)[:, None] + cols[None, :]).to(
        tl.float32
    )
    local = gpu.alloc((BT * ROPE_DIM,), kv_ptr.dtype.element_ty)
    base = gpu.local_ptr(local, (0,))
    row = tl.arange(0, BT)[:, None] * ROPE_DIM

    for tile in range(pid, n_tiles, n_progs):
        rows, slot, slot_ok, y, first, second = _compute_kv_tile(
            kv_ptr,
            gamma,
            cos_ptr,
            sin_ptr,
            index_ptr,
            tile,
            n_tokens,
            epsilon,
            row_kv,
            row_cos,
            row_sin,
            RMS_DIM,
            ROPE_DIM,
            BT,
            ALIGNED,
        )
        out_mask = None if ALIGNED else (rows < n_tokens)[:, None]
        cache_mask = (
            slot_ok[:, None] if ALIGNED else ((rows < n_tokens) & slot_ok)[:, None]
        )
        if OUTPUT_KV:
            tl.store(
                c_kv_ptr + rows[:, None] * RMS_DIM + cols[None, :], y, mask=out_mask
            )
        tl.store(
            ckv_cache_ptr + slot[:, None] * row_ckv_cache + cols[None, :],
            y,
            mask=cache_mask,
        )

        tl.store(base + row + half[None, :], first)
        tl.store(base + row + HALF + half[None, :], second)
        tl.debug_barrier()
        if OUTPUT_KV:
            out_dst = k_rope_ptr + (
                rows[:, None] * ROPE_DIM + rope_cols[None, :]
            ).reshape((BT * ROPE_DIM,))
            if ALIGNED:
                gpu.copy(local, out_dst, (BT * ROPE_DIM,))
            else:
                out_flat = tl.broadcast_to(out_mask, (BT, ROPE_DIM)).reshape(
                    (BT * ROPE_DIM,)
                )
                gpu.copy(local, out_dst, (BT * ROPE_DIM,), mask=out_flat)
        dst = k_cache_ptr + (slot[:, None] * row_k_cache + rope_cols[None, :]).reshape(
            (BT * ROPE_DIM,)
        )
        cache_flat = tl.broadcast_to(cache_mask, (BT, ROPE_DIM)).reshape(
            (BT * ROPE_DIM,)
        )
        gpu.copy(local, dst, (BT * ROPE_DIM,), mask=cache_flat)
        if tile + n_progs < n_tiles:
            tl.debug_barrier()


def _load_tle():
    global gpu
    if gpu is not None:
        return
    try:
        import triton.experimental.tle as tle
        import triton.experimental.tle.language.gpu as gpu_module

        if not tle.is_tle_supported("gpu.copy") or not all(
            callable(getattr(gpu_module, name, None))
            for name in ("alloc", "local_ptr", "copy")
        ):
            raise AttributeError("HCU TLE gpu primitives are unavailable")
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            "kv_rmsnorm_rope_cache v1/v2 requires FlagTree-HCU with TLE gpu.alloc/local_ptr/copy"
        ) from error
    gpu = gpu_module


def _launch(
    kernel,
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    k_rope,
    c_kv,
    n_tokens,
    epsilon,
    rms_dim,
    rope_dim,
    rows,
    output_kv,
):
    tokens, warps = _tile(n_tokens)
    n_tiles = triton.cdiv(n_tokens, tokens)
    grid = (min(n_tiles, _MAX_GRID),)
    return kernel[grid](
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache,
        ckv_cache,
        k_rope,
        c_kv,
        n_tokens,
        float(epsilon),
        *rows,
        RMS_DIM=rms_dim,
        ROPE_DIM=rope_dim,
        BT=tokens,
        OUTPUT_KV=output_kv,
        ALIGNED=n_tokens % tokens == 0,
        num_warps=warps,
    )


def kv_rmsnorm_rope_cache(
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    k_rope_scale=None,
    c_kv_scale=None,
    k_rope_offset=None,
    c_kv_offset=None,
    epsilon=1e-5,
    cache_mode="Norm",
    is_output_kv=False,
):
    """Apply RMSNorm + RoPE to a fused KV projection and update paged caches.

    Follows the ``torch_npu.npu_kv_rmsnorm_rope_cache`` interface contract.

    Args:
        kv: Fused KV projection of shape ``[batch, 1, seq_len, rms_dim + rope_dim]``
            (float16 or bfloat16). The first ``rms_dim`` channels are normalized
            and the trailing ``rope_dim`` channels receive interleaved RoPE.
        gamma: Contiguous 1-D RMSNorm weight of shape ``[rms_dim]`` (power of 2).
        cos: Cosine frequencies of shape ``[batch, 1, seq_len, rope_dim]``.
        sin: Sine frequencies of shape ``[batch, 1, seq_len, rope_dim]``.
        index: Contiguous 1-D ``int64`` slot ids of length ``batch * seq_len``;
            negative slots skip cache writeback.
        k_cache: Paged RoPE cache ``[num_pages, page_size, 1, rope_dim]`` updated
            in place.
        ckv_cache: Paged compressed-KV cache ``[num_pages, page_size, 1, rms_dim]``
            updated in place.
        k_rope_scale: Optional quantization scale for ``k_cache``; non-``None``
            raises ``NotImplementedError``.
        c_kv_scale: Optional quantization scale for ``ckv_cache``; non-``None``
            raises ``NotImplementedError``.
        k_rope_offset: Optional quantization offset for ``k_cache``; non-``None``
            raises ``NotImplementedError``.
        c_kv_offset: Optional quantization offset for ``ckv_cache``; non-``None``
            raises ``NotImplementedError``.
        epsilon: RMSNorm epsilon (default ``1e-5``).
        cache_mode: Paged-cache layout. Defaults to ``"Norm"`` to match
            ``torch_npu.npu_kv_rmsnorm_rope_cache``; only ``"PA"`` and
            ``"PA_BNSD"`` are implemented (other known modes raise
            ``NotImplementedError``).
        is_output_kv: If ``True``, also return materialized ``(k_rope, c_kv)``;
            otherwise return empty 0-element tensors in the last two tuple slots.

    Returns:
        4-tuple ``(k_cache, ckv_cache, k_rope, c_kv)``.
    """
    logger.debug("GEMS_HYGON KV_RMSNORM_ROPE_CACHE")
    version = resolve_version()
    if version != "v0":
        _load_tle()
    n_tokens, rms_dim, rope_dim, rows = _check_arguments(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache,
        ckv_cache,
        (k_rope_scale, c_kv_scale, k_rope_offset, c_kv_offset),
        cache_mode,
    )
    k_rope, c_kv = _alloc_outputs(kv, rms_dim, rope_dim, bool(is_output_kv))
    if n_tokens == 0:
        return k_cache, ckv_cache, k_rope, c_kv
    kernel = _kv_rr_cache_v0_kernel if version == "v0" else _kv_rr_cache_v1_kernel
    _launch(
        kernel,
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache,
        ckv_cache,
        k_rope,
        c_kv,
        n_tokens,
        epsilon,
        rms_dim,
        rope_dim,
        rows,
        bool(is_output_kv),
    )
    return k_cache, ckv_cache, k_rope, c_kv
