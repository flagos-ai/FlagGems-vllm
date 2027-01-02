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

"""Ascend NPU v0/v1/v2 optimized KV RMSNorm + RoPE + paged-KV cache writeback.

``GET_FLAGGEMS_VERSION`` selects the implementation on every call:
- ``v0``: standard Triton only (no TLE import or calls).
- ``v1`` / ``v2`` (default ``v1``): Triton + Ascend TLE (``tle.dsa.parallel``,
  ``extract_slice``, ``insert_slice``, ``extract_element``,
  ``tle.dsa.ascend.compile_hint``) with a persistent vector-core grid and
  overlapping parallel row writebacks.
"""

import logging
import os

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend import IS_ASCEND_910_TRITON_35

logger = logging.getLogger(__name__)

_VERSION_ENV = "GET_FLAGGEMS_VERSION"
_PA_MODES = ("PA", "PA_BNSD")
_UNIMPLEMENTED_MODES = ("Norm", "PA_NZ", "PA_BLK_BNSD", "PA_BLK_NZ")
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Ascend TLE module (imported lazily on the first v1/v2 call) and per-device core cache.
tle = None
_NUM_CORES = {}
_DEFAULT_VECTOR_CORES = 40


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


def _device_index(device=None) -> int:
    if device is not None and getattr(device, "index", None) is not None:
        return int(device.index)
    if hasattr(torch, "npu") and torch.npu.is_available():
        return int(torch.npu.current_device())
    return 0


def _num_vector_cores(device=None) -> int:
    dev_idx = _device_index(device)
    cores = _NUM_CORES.get(dev_idx)
    if cores is None:
        try:
            cores = int(
                triton.runtime.driver.active.utils.get_device_properties(dev_idx)[
                    "num_vectorcore"
                ]
            )
        except Exception as error:
            logger.warning(
                "Failed to query num_vectorcore for Ascend device %d (%s); "
                "falling back to %d",
                dev_idx,
                error,
                _DEFAULT_VECTOR_CORES,
            )
            cores = _DEFAULT_VECTOR_CORES
        _NUM_CORES[dev_idx] = cores
    return cores


def _tile(n_tokens: int, rms_dim: int = 512, v0_out: bool = False, device=None) -> int:
    """Return power-of-2 tokens per program sized to AICore count and 192 KB UB."""
    ub_cap = (8192 if v0_out else 16384) // max(rms_dim, 512)
    max_bt = 1 << (ub_cap.bit_length() - 1) if ub_cap >= 1 else 1
    target = triton.cdiv(n_tokens, max(1, _num_vector_cores(device) // 2))
    bt = 1 << (target - 1).bit_length() if target > 1 else 1
    return min(max_bt, bt)


@triton.jit
def _rmsnorm_rows(x, gamma, eps, RMS_DIM: tl.constexpr):
    """RMSNorm along the last axis; division matches ``torch_npu`` bf16 rounding."""
    variance = tl.sum(x * x, axis=1) * (1.0 / RMS_DIM)
    return x / tl.sqrt(variance + eps)[:, None] * gamma[None, :]


@triton.jit
def _store_rows(
    ckv_rows,
    k_rows,
    y,
    first,
    second,
    mask,
    RMS_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    HALF: tl.constexpr = ROPE_DIM // 2
    half = tl.arange(0, HALF)
    tl.store(ckv_rows + tl.arange(0, RMS_DIM)[None, :], y, mask=mask)
    tl.store(k_rows + half[None, :], first, mask=mask)
    tl.store(k_rows + HALF + half[None, :], second, mask=mask)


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
    ROW_KV: tl.constexpr,
    ROW_COS: tl.constexpr,
    ROW_SIN: tl.constexpr,
    ROW_K_CACHE: tl.constexpr,
    ROW_CKV_CACHE: tl.constexpr,
    RMS_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BT: tl.constexpr,
    OUTPUT_KV: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """Standard Triton: persistent vector-core grid for RMSNorm, RoPE, and paged caches."""
    HALF: tl.constexpr = ROPE_DIM // 2
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    n_tiles = tl.cdiv(n_tokens, BT)
    cols = tl.arange(0, RMS_DIM)
    half = tl.arange(0, HALF)
    rope_cols = tl.arange(0, ROPE_DIM)
    gamma = tl.load(gamma_ptr + cols).to(tl.float32)

    for tile in range(pid, n_tiles, n_progs):
        rows = tile * BT + tl.arange(0, BT)
        in_range = None if ALIGNED else (rows < n_tokens)
        mask = None if ALIGNED else in_range[:, None]
        zero = None if ALIGNED else 0.0

        x = tl.load(
            kv_ptr + rows[:, None] * ROW_KV + cols[None, :], mask=mask, other=zero
        ).to(tl.float32)
        y = _rmsnorm_rows(x, gamma, epsilon, RMS_DIM).to(kv_ptr.dtype.element_ty)

        rope = tl.load(
            kv_ptr + rows[:, None] * ROW_KV + RMS_DIM + rope_cols[None, :],
            mask=mask,
            other=zero,
        )
        even, odd = tl.split(tl.reshape(rope, (BT, HALF, 2)))
        cos1 = tl.load(
            cos_ptr + rows[:, None] * ROW_COS + half[None, :], mask=mask, other=zero
        ).to(tl.float32)
        cos2 = tl.load(
            cos_ptr + rows[:, None] * ROW_COS + HALF + half[None, :],
            mask=mask,
            other=zero,
        ).to(tl.float32)
        sin1 = tl.load(
            sin_ptr + rows[:, None] * ROW_SIN + half[None, :], mask=mask, other=zero
        ).to(tl.float32)
        sin2 = tl.load(
            sin_ptr + rows[:, None] * ROW_SIN + HALF + half[None, :],
            mask=mask,
            other=zero,
        ).to(tl.float32)
        first = (even.to(tl.float32) * cos1 - odd.to(tl.float32) * sin1).to(
            kv_ptr.dtype.element_ty
        )
        second = (odd.to(tl.float32) * cos2 + even.to(tl.float32) * sin2).to(
            kv_ptr.dtype.element_ty
        )

        if OUTPUT_KV:
            tl.store(c_kv_ptr + rows[:, None] * RMS_DIM + cols[None, :], y, mask=mask)
            tl.store(
                k_rope_ptr + rows[:, None] * ROPE_DIM + half[None, :],
                first,
                mask=mask,
            )
            tl.store(
                k_rope_ptr + rows[:, None] * ROPE_DIM + HALF + half[None, :],
                second,
                mask=mask,
            )

        # Scalar slot fast path for BT=1; unmasked 2-D store when all slots >= 0.
        if BT == 1:
            slot_0 = tl.load(index_ptr + tile).to(tl.int64)
            if slot_0 >= 0:
                tl.store(ckv_cache_ptr + slot_0 * ROW_CKV_CACHE + cols[None, :], y)
                tl.store(k_cache_ptr + slot_0 * ROW_K_CACHE + half[None, :], first)
                tl.store(
                    k_cache_ptr + slot_0 * ROW_K_CACHE + HALF + half[None, :], second
                )
        else:
            slot = tl.load(
                index_ptr + rows, mask=in_range, other=None if ALIGNED else -1
            ).to(tl.int64)
            if tl.min(slot, axis=0) >= 0:
                _store_rows(
                    ckv_cache_ptr + slot[:, None] * ROW_CKV_CACHE,
                    k_cache_ptr + slot[:, None] * ROW_K_CACHE,
                    y,
                    first,
                    second,
                    None,
                    RMS_DIM,
                    ROPE_DIM,
                )
            else:
                valid = (slot >= 0)[:, None]
                safe = tl.where(slot >= 0, slot, 0)
                _store_rows(
                    ckv_cache_ptr + safe[:, None] * ROW_CKV_CACHE,
                    k_cache_ptr + safe[:, None] * ROW_K_CACHE,
                    y,
                    first,
                    second,
                    valid,
                    RMS_DIM,
                    ROPE_DIM,
                )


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
    ROW_KV: tl.constexpr,
    ROW_COS: tl.constexpr,
    ROW_SIN: tl.constexpr,
    ROW_K_CACHE: tl.constexpr,
    ROW_CKV_CACHE: tl.constexpr,
    RMS_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BT: tl.constexpr,
    OUTPUT_KV: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """Triton + Ascend TLE: persistent grid with overlapping parallel row writebacks."""
    HALF: tl.constexpr = ROPE_DIM // 2
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    n_tiles = tl.cdiv(n_tokens, BT)
    cols = tl.arange(0, RMS_DIM)
    rope_cols = tl.arange(0, ROPE_DIM)
    gamma = tl.load(gamma_ptr + cols).to(tl.float32)

    for tile in range(pid, n_tiles, n_progs):
        rows = tile * BT + tl.arange(0, BT)
        in_range = None if ALIGNED else (rows < n_tokens)
        mask = None if ALIGNED else in_range[:, None]
        zero = None if ALIGNED else 0.0
        slot = tl.load(index_ptr + rows, mask=in_range, other=None if ALIGNED else -1)

        x = tl.load(
            kv_ptr + rows[:, None] * ROW_KV + cols[None, :], mask=mask, other=zero
        ).to(tl.float32)
        y = _rmsnorm_rows(x, gamma, epsilon, RMS_DIM).to(kv_ptr.dtype.element_ty)

        rope = tl.load(
            kv_ptr + rows[:, None] * ROW_KV + RMS_DIM + rope_cols[None, :],
            mask=mask,
            other=zero,
        )
        even = tle.dsa.extract_slice(rope, (0, 0), (BT, HALF), (1, 2)).to(tl.float32)
        odd = tle.dsa.extract_slice(rope, (0, 1), (BT, HALF), (1, 2)).to(tl.float32)
        cos = tl.load(
            cos_ptr + rows[:, None] * ROW_COS + rope_cols[None, :],
            mask=mask,
            other=zero,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + rows[:, None] * ROW_SIN + rope_cols[None, :],
            mask=mask,
            other=zero,
        ).to(tl.float32)
        cos1 = tle.dsa.extract_slice(cos, (0, 0), (BT, HALF), (1, 1))
        cos2 = tle.dsa.extract_slice(cos, (0, HALF), (BT, HALF), (1, 1))
        sin1 = tle.dsa.extract_slice(sin, (0, 0), (BT, HALF), (1, 1))
        sin2 = tle.dsa.extract_slice(sin, (0, HALF), (BT, HALF), (1, 1))
        first = (even * cos1 - odd * sin1).to(kv_ptr.dtype.element_ty)
        second = (odd * cos2 + even * sin2).to(kv_ptr.dtype.element_ty)
        k_tile = tle.dsa.insert_slice(
            tl.zeros((BT, ROPE_DIM), dtype=kv_ptr.dtype.element_ty),
            first,
            (0, 0),
            (BT, HALF),
            (1, 1),
        )
        k_tile = tle.dsa.insert_slice(k_tile, second, (0, HALF), (BT, HALF), (1, 1))

        if OUTPUT_KV:
            tl.store(c_kv_ptr + rows[:, None] * RMS_DIM + cols[None, :], y, mask=mask)
            tl.store(
                k_rope_ptr + rows[:, None] * ROPE_DIM + rope_cols[None, :],
                k_tile,
                mask=mask,
            )

        for i in tle.dsa.parallel(BT):
            slot_i = tle.dsa.extract_element(slot, (i,))
            y_i = tle.dsa.extract_slice(y, (i, 0), (1, RMS_DIM), (1, 1))
            if IS_ASCEND_910_TRITON_35:
                tle.dsa.ascend.compile_hint(y_i, "disable_bubble_up")
            y_i = tl.reshape(y_i, (RMS_DIM,))
            k_i = tle.dsa.extract_slice(k_tile, (i, 0), (1, ROPE_DIM), (1, 1))
            if IS_ASCEND_910_TRITON_35:
                tle.dsa.ascend.compile_hint(k_i, "disable_bubble_up")
            k_i = tl.reshape(k_i, (ROPE_DIM,))
            if slot_i >= 0:
                tl.store(ckv_cache_ptr + slot_i * ROW_CKV_CACHE + cols, y_i)
                tl.store(k_cache_ptr + slot_i * ROW_K_CACHE + rope_cols, k_i)


def _load_tle():
    global tle
    if tle is not None:
        return
    try:
        import triton.experimental.tle as tle_module

        needed = ("parallel", "extract_slice", "insert_slice", "extract_element")
        if not all(hasattr(tle_module.dsa, n) for n in needed):
            raise AttributeError("tle.dsa is incomplete")
        if not hasattr(tle_module.dsa.ascend, "compile_hint"):
            raise AttributeError("tle.dsa.ascend.compile_hint is missing")
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            "kv_rmsnorm_rope_cache v1/v2 requires FlagTree with Ascend TLE support"
        ) from error
    tle = tle_module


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
    is_v1 = kernel is _kv_rr_cache_v1_kernel
    tokens = _tile(
        n_tokens, rms_dim, v0_out=(not is_v1) and output_kv, device=kv.device
    )
    n_tiles = triton.cdiv(n_tokens, tokens)
    grid = (min(_num_vector_cores(kv.device), n_tiles),)
    row_kv, row_cos, row_sin, row_k_cache, row_ckv_cache = rows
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
        ROW_KV=row_kv,
        ROW_COS=row_cos,
        ROW_SIN=row_sin,
        ROW_K_CACHE=row_k_cache,
        ROW_CKV_CACHE=row_ckv_cache,
        RMS_DIM=rms_dim,
        ROPE_DIM=rope_dim,
        BT=tokens,
        OUTPUT_KV=output_kv,
        ALIGNED=n_tokens % tokens == 0,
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
    logger.debug("GEMS_ASCEND KV_RMSNORM_ROPE_CACHE")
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
