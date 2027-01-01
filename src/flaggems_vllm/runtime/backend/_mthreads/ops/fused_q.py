# Copyright 2026 FlagOS Contributors
# Copyright contributors to the vLLM project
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

"""MUSA specialization of the vLLM fused_q operator with FlagTree TLE.

Uses compile-time TLE capability gating with safe pure-Triton fallback,
combining FlagTree MUSA TLE primitives for contiguous BF16 workloads:
- Inlined ``tle.gpu.set_layout`` + ``tle.gpu.BlockEncoding`` on NoPE paths
  (``width=8`` on ``N >= 384`` merged MQA paths, ``width=16`` on ``N <= 96``).
- ``tle.extract_tile`` + ``tle.insert_tile`` register-only Indexer sub-tile
  RoPE/quantization (2-head fused Indexer for ``N=384, H=16``; 1-head 128-elem
  coalesced Indexer for ``N=96/384, H=64``).
- Generalized ``MERGED_MQA`` + compact grid for ``H=16/32, N >= 384`` and
  32-lane paired Indexer RoPE for ``N >= 1536`` / ``N=384, H=32``.

Keeps synchronous ``tl.load`` since single-warp fused_q has no multi-stage
pipeline to hide async copy wait latency. Set ``FLAG_GEMS_MTHREADS_FUSED_Q_TLE``
before import to ``auto`` (default), ``off``/``0``, ``layout``/``1``,
``layout8``/``8``, or ``layout16``/``16``.
"""

import inspect
import logging
import os
import types
from functools import lru_cache

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_TLE_MODE_ENV = "FLAG_GEMS_MTHREADS_FUSED_Q_TLE"
_TLE_MODE = os.getenv(_TLE_MODE_ENV, "auto").strip().lower()
if _TLE_MODE not in (
    "auto",
    "off",
    "0",
    "layout",
    "1",
    "layout8",
    "8",
    "layout16",
    "16",
):
    raise ValueError(
        f"{_TLE_MODE_ENV} must be auto, off/0, layout/1, layout8/8, or layout16/16"
    )

_TLE_DIAGNOSTICS: dict[str, str] = {}
tle_api = tle = None
if _TLE_MODE not in ("off", "0"):
    try:
        import triton.experimental.tle as tle_api

        try:
            import triton.experimental.tle.language as tle
        except ImportError:
            tle = tle_api
    except (ImportError, OSError, RuntimeError) as exc:
        _TLE_DIAGNOSTICS["import"] = f"{type(exc).__name__}: {exc}"
        if _TLE_MODE != "auto":
            raise RuntimeError(
                f"Cannot import FlagTree TLE for {_TLE_MODE_ENV}={_TLE_MODE}"
            ) from exc


def _mthreads_primitives(available):
    """FlagTree's legacy API takes the backend package name, not the MUSA target."""
    backend = inspect.signature(available).parameters.get("backend_name")
    if backend is None:
        return available()
    if backend.kind == inspect.Parameter.KEYWORD_ONLY:
        return available(backend_name="mthreads")
    return available("mthreads")


def _tle_primitive_unavailable_reason(name: str) -> str | None:
    """Return None when FlagTree exposes the requested MUSA TLE primitive."""
    if tle is None:
        return _TLE_DIAGNOSTICS.get("import", "TLE module unavailable")
    try:
        obj = tle
        for part in name.split("."):
            obj = getattr(obj, part, None)
        if not callable(obj):
            return f"{tle.__name__}.{name} is missing or not callable"
        if name == "gpu.set_layout" and not callable(
            getattr(tle.gpu, "BlockEncoding", None)
        ):
            return f"{tle.__name__}.gpu.BlockEncoding is missing or not callable"
        check = getattr(tle_api, "is_tle_supported", None)
        available = getattr(tle_api, "get_supported_primitives", None)
        if callable(check):
            if not check(name):
                return f"is_tle_supported({name!r}) returned False"
        elif callable(available):
            supported = _mthreads_primitives(available)
            if name not in supported and f"tle.{name}" not in supported:
                return f"{name} absent from get_supported_primitives()"
    except (
        AttributeError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _init_tle_layout() -> bool:
    if _TLE_MODE in ("off", "0"):
        _TLE_DIAGNOSTICS["gpu.set_layout"] = "disabled by mode"
        return False
    reason = _tle_primitive_unavailable_reason("gpu.set_layout")
    _TLE_DIAGNOSTICS["gpu.set_layout"] = reason or "available"
    if reason is None:
        return True
    if _TLE_MODE != "auto":
        raise RuntimeError(
            f"Requested MUSA TLE mode {_TLE_MODE} requires tle.gpu.set_layout: "
            f"{reason}. Use auto to fall back when unavailable."
        )
    return False


def _init_tle_tile() -> bool:
    if _TLE_MODE in ("off", "0"):
        _TLE_DIAGNOSTICS["extract_tile"] = "disabled by mode"
        _TLE_DIAGNOSTICS["insert_tile"] = "disabled by mode"
        return False
    reasons = {}
    for prim in ("extract_tile", "insert_tile"):
        reason = _tle_primitive_unavailable_reason(prim)
        _TLE_DIAGNOSTICS[prim] = reason or "available"
        if reason is not None:
            reasons[prim] = reason
    return not reasons


def _make_unavailable_tle_gpu():
    """ModuleType stub so Triton's AST scanners can resolve attributes when TLE is off."""
    stub = types.ModuleType("_unavailable_tle_gpu")
    stub.BlockEncoding = None
    stub.set_layout = None
    return stub


def _make_unavailable_tle_tile():
    """ModuleType stub so Triton's AST scanners can resolve tile ops when disabled."""
    stub = types.ModuleType("_unavailable_tle_tile")
    stub.extract_tile = None
    stub.insert_tile = None
    return stub


_USE_TLE_LAYOUT = _init_tle_layout()
_USE_TLE_TILE = _init_tle_tile()
# Keep attribute resolution safe for Triton's ContainsReturnChecker and
# DependenciesFinder, which walk untaken constexpr branches inside runtime ifs.
tle_gpu = tle.gpu if _USE_TLE_LAYOUT else _make_unavailable_tle_gpu()
tle_tile = tle if _USE_TLE_TILE else _make_unavailable_tle_tile()


@lru_cache(maxsize=None)
def _layout_supported(device: torch.device) -> bool:
    """Single-warp BlockEncoding([W], [32], [1], [0]) requires a 32-lane MUSA warp."""
    target = triton.runtime.driver.active.get_current_target()
    if target.warp_size == 32:
        return True
    if _TLE_MODE != "auto":
        raise RuntimeError(
            f"Expected a 32-lane warp on {device}, got {target.warp_size}"
        )
    return False


def _nope_layout_width(
    n: int, h: int, dtype: torch.dtype, device: torch.device, use_fixed: bool
) -> int:
    """Select compile-time NoPE BlockEncoding width (0=pure Triton, 8, or 16).

    - width=8 is used on merged MQA large-token workloads (N >= 384) to match
      128-bit per-thread BF16 load waves and 8-byte FP8 vector stores.
    - width=16 matches the default 16-element NoPE vector layout with zero
      spills on small/medium shapes (N <= 96).
    """
    if not (use_fixed and dtype == torch.bfloat16):
        return 0
    if not _USE_TLE_LAYOUT or not _layout_supported(device):
        return 0
    if _TLE_MODE in ("layout8", "8"):
        return 8
    if _TLE_MODE in ("layout16", "16"):
        return 16
    if n >= 384:
        return 8
    return 16


_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_USE_FNUZ = False
_DUMMY_CACHE: dict[tuple, torch.Tensor] = {}
_MEASURED_TOKENS = (1, 6, 24, 96, 384, 1536, 4096)
_MEASURED_HEADS = (16, 32, 64)
_SMALL_COMPACT = {
    torch.bfloat16: {(1, 32), (1, 64), (6, 16), (24, 16), (96, 16), (96, 32), (96, 64)},
    torch.float16: {(1, 32), (1, 64), (24, 16), (96, 16), (96, 64)},
    torch.float32: {(1, 32), (1, 64), (6, 16), (6, 32), (96, 16)},
}


def _dummy(shape: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (shape, dtype, device)
    t = _DUMMY_CACHE.get(key)
    if t is None:
        t = torch.empty(shape, dtype=dtype, device=device)
        _DUMMY_CACHE[key] = t
    return t


@triton.jit
def _get_cos_sin(
    cos_sin_cache_ptr,
    cos_sin_cache_stride,
    pos,
    HALF_ROT_DIM: tl.constexpr,
):
    block = tl.arange(0, HALF_ROT_DIM)
    cos = tl.load(cos_sin_cache_ptr + pos * cos_sin_cache_stride + block)
    cos = cos.to(tl.float32)
    sin = tl.load(cos_sin_cache_ptr + pos * cos_sin_cache_stride + block + HALF_ROT_DIM)
    sin = sin.to(tl.float32)
    return cos, sin


@triton.jit
def _fp8_ue8m0_quantize(vals, FP8_MAX: tl.constexpr, USE_FNUZ: tl.constexpr):
    """Quantize float32 values to FP8 E4M3 with a ue8m0 (power-of-2) scale.

    Returns (fp8_vals, scale) so the caller can store them or reuse the scale.
    """
    vals = vals.to(tl.float32)
    amax = tl.max(tl.abs(vals))
    scale = tl.div_rn(tl.maximum(amax, 1e-4), FP8_MAX)
    scale = tl.math.exp2(tl.math.ceil(tl.math.log2(scale)))
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
    fp8_vals = tl.div_rn(vals, scale).to(fp8_dtype)
    return fp8_vals, scale


@triton.jit
def _guarded_reciprocal(scale):
    bits = scale.to(tl.uint32, bitcast=True)
    # These positive powers of two have exact normal FP32 reciprocals.
    can_multiply = (
        (bits >= 0x33800000) & (bits <= 0x4B800000) & ((bits & 0x007FFFFF) == 0)
    )
    inverse = (tl.full((), 0x7F000000, tl.uint32) - bits).to(tl.float32, bitcast=True)
    return can_multiply, inverse


@triton.jit
def _full_kernel(
    pos_ptr,
    # MQA query PE: RoPE + FP8 pack into output tail
    q_pe_ptr,
    q_pe_stride0,
    q_pe_stride1,
    NUM_Q_HEADS: tl.constexpr,
    q_pe_cos_sin_ptr,
    q_pe_cos_sin_stride,
    Q_PE_HALF_ROT_DIM: tl.constexpr,
    # Index Q RoPE
    index_q_ptr,
    index_q_stride0,
    index_q_stride1,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    index_q_cos_sin_ptr,
    index_q_cos_sin_stride,
    INDEX_Q_HALF_ROT_DIM: tl.constexpr,
    # Index Q Quantize
    index_q_fp8_ptr,
    index_q_fp8_stride0,
    index_q_fp8_stride1,
    INDEX_Q_HEAD_DIM: tl.constexpr,
    # MQA query pack: quantize ql_nope and RoPE+quantize q_pe into mqa_q_fp8
    ql_nope_ptr,
    ql_nope_stride0,
    ql_nope_stride1,
    mqa_q_fp8_ptr,
    mqa_q_fp8_stride0,
    mqa_q_fp8_stride1,
    q_scale_ptr,
    QL_NOPE_DIM: tl.constexpr,
    QL_NOPE_BLOCK: tl.constexpr,
    # bf16 MQA query RoPE output (when QUANTIZE_MQA is False); the NoPE part is
    # consumed directly from ql_nope, so only the RoPE'd q_pe is written here.
    q_pe_out_ptr,
    q_pe_out_stride0,
    q_pe_out_stride1,
    # Index weights
    index_weights_ptr,
    index_weights_stride,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_weights_out_ptr,
    index_weights_out_stride,
    HAS_INDEXER: tl.constexpr,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    QUANTIZE_MQA: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
    COMPACT_GRID: tl.constexpr,
    NOPE_RECIPROCAL: tl.constexpr,
    NOPE_LAYOUT_WIDTH: tl.constexpr = 0,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    if COMPACT_GRID:
        mqa_groups: tl.constexpr = (NUM_Q_HEADS + 1) // 2
        index_end: tl.constexpr = mqa_groups + NUM_INDEX_Q_HEADS
        task = tl.program_id(1)
        pid = tl.where(task < mqa_groups, 0, tl.where(task < index_end, 1, 2))
        head_idx = tl.where(
            task < mqa_groups,
            task,
            tl.where(task < index_end, task - mqa_groups, task - index_end),
        )
    else:
        pid = tl.program_id(1)
        head_idx = tl.program_id(2)
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv

    if pid == 2:
        # ql_nope quantize + pack into the front of mqa_q_fp8. On the bf16
        # query path ql_nope is consumed as-is (no pack), so skip entirely.
        if not QUANTIZE_MQA:
            return
        if 2 * head_idx >= NUM_Q_HEADS:
            return

        scale = tl.load(q_scale_ptr)
        use_reciprocal = False
        inverse_scale = scale
        if NOPE_RECIPROCAL:
            scale_bits = scale.to(tl.uint32, bitcast=True)
            # Restrict the fast path to positive powers of two in [2^-24, 2^24].
            # Exponent inversion gives an exact FP32 reciprocal in this range.
            use_reciprocal = (
                (scale_bits >= 0x33800000)
                & (scale_bits <= 0x4B800000)
                & ((scale_bits & 0x007FFFFF) == 0)
            )
            exponent_bias = tl.full((), 0x7F000000, tl.uint32)
            inverse_scale = (exponent_bias - scale_bits).to(tl.float32, bitcast=True)
        for local_head in range(2):
            q_head_idx = head_idx * 2 + local_head
            if q_head_idx < NUM_Q_HEADS:
                if NOPE_LAYOUT_WIDTH > 0:
                    nope_layout: tl.constexpr = tle_gpu.BlockEncoding(
                        [NOPE_LAYOUT_WIDTH], [32], [1], [0]
                    )
                    ql_nope_off = tle_gpu.set_layout(
                        tl.arange(0, QL_NOPE_BLOCK), nope_layout
                    )
                else:
                    ql_nope_off = tl.arange(0, QL_NOPE_BLOCK)
                ql_nope_mask = ql_nope_off < QL_NOPE_DIM
                ql_nope = tl.load(
                    ql_nope_ptr
                    + tok_idx * ql_nope_stride0
                    + q_head_idx * ql_nope_stride1
                    + ql_nope_off,
                    mask=ql_nope_mask,
                ).to(tl.float32)
                if use_reciprocal:
                    scaled = ql_nope * inverse_scale
                else:
                    scaled = ql_nope / scale
                ql_nope_fp8 = scaled.to(fp8_dtype)
                tl.store(
                    mqa_q_fp8_ptr
                    + tok_idx * mqa_q_fp8_stride0
                    + q_head_idx * mqa_q_fp8_stride1
                    + ql_nope_off,
                    ql_nope_fp8,
                    mask=ql_nope_mask,
                )
        return
    elif pid == 0:
        # q_pe RoPE + quantize + pack into the tail of mqa_q_fp8.
        if 2 * head_idx >= NUM_Q_HEADS:
            return

        pos = tl.load(pos_ptr + tok_idx)
        cos, sin = _get_cos_sin(
            q_pe_cos_sin_ptr,
            q_pe_cos_sin_stride,
            pos,
            Q_PE_HALF_ROT_DIM,
        )

        scale = tl.load(q_scale_ptr)
        for local_head in range(2):
            q_head_idx = head_idx * 2 + local_head
            if q_head_idx < NUM_Q_HEADS:
                rot_off = tl.arange(0, Q_PE_HALF_ROT_DIM)
                x1 = tl.load(
                    q_pe_ptr
                    + tok_idx * q_pe_stride0
                    + q_head_idx * q_pe_stride1
                    + rot_off * 2,
                ).to(tl.float32)
                x2 = tl.load(
                    q_pe_ptr
                    + tok_idx * q_pe_stride0
                    + q_head_idx * q_pe_stride1
                    + rot_off * 2
                    + 1
                ).to(tl.float32)
                r1 = x1 * cos - x2 * sin
                r2 = x2 * cos + x1 * sin
                if QUANTIZE_MQA:
                    tl.store(
                        mqa_q_fp8_ptr
                        + tok_idx * mqa_q_fp8_stride0
                        + q_head_idx * mqa_q_fp8_stride1
                        + QL_NOPE_DIM
                        + rot_off * 2,
                        (r1 / scale).to(fp8_dtype),
                    )
                    tl.store(
                        mqa_q_fp8_ptr
                        + tok_idx * mqa_q_fp8_stride0
                        + q_head_idx * mqa_q_fp8_stride1
                        + QL_NOPE_DIM
                        + rot_off * 2
                        + 1,
                        (r2 / scale).to(fp8_dtype),
                    )
                else:
                    # bf16 query: write the RoPE'd q_pe unquantized.
                    out_ty = q_pe_out_ptr.dtype.element_ty
                    q_pe_dst = (
                        q_pe_out_ptr
                        + tok_idx * q_pe_out_stride0
                        + q_head_idx * q_pe_out_stride1
                    )
                    tl.store(q_pe_dst + rot_off * 2, r1.to(out_ty))
                    tl.store(q_pe_dst + rot_off * 2 + 1, r2.to(out_ty))
        return
    elif pid == 1:
        # Index Q RoPE + fp8 quant, all in registers. The roped bf16 index_q is
        # never consumed (only the fp8 below is), so we avoid an in-place
        # store-then-reload round-trip.
        if not HAS_INDEXER:
            return
        if head_idx >= NUM_INDEX_Q_HEADS:
            return

        pos = tl.load(pos_ptr + tok_idx)
        index_q_block = tl.arange(0, INDEX_Q_HEAD_DIM)
        iq_base = index_q_ptr + tok_idx * index_q_stride0 + head_idx * index_q_stride1
        index_q = tl.load(iq_base + index_q_block).to(tl.float32)

        # RoPE in registers (interleaved for GLM-5.2, NeoX for DeepSeek-V3.2),
        # gathering the rotation partner from the read-only input.
        in_rope = index_q_block < 2 * INDEX_Q_HALF_ROT_DIM
        if INDEX_ROPE_INTERLEAVE:
            cos_idx = index_q_block // 2
            partner_offs = tl.where(in_rope, index_q_block ^ 1, index_q_block)
            sign = tl.where(index_q_block % 2 == 0, -1.0, 1.0)
        else:
            cos_idx = index_q_block % INDEX_Q_HALF_ROT_DIM
            partner_offs = tl.where(
                in_rope, index_q_block ^ INDEX_Q_HALF_ROT_DIM, index_q_block
            )
            sign = tl.where(index_q_block < INDEX_Q_HALF_ROT_DIM, -1.0, 1.0)
        cos_full = tl.load(
            index_q_cos_sin_ptr + pos * index_q_cos_sin_stride + cos_idx,
            mask=in_rope,
            other=1.0,
        ).to(tl.float32)
        sin_full = tl.load(
            index_q_cos_sin_ptr
            + pos * index_q_cos_sin_stride
            + INDEX_Q_HALF_ROT_DIM
            + cos_idx,
            mask=in_rope,
            other=0.0,
        ).to(tl.float32)
        partner = tl.load(iq_base + partner_offs).to(tl.float32)
        roped = index_q * cos_full + sign * partner * sin_full
        index_q = tl.where(in_rope, roped, index_q)

        # Index Q Quantize (from registers)
        index_q_fp8, index_q_scale = _fp8_ue8m0_quantize(index_q, FP8_MAX, USE_FNUZ)
        tl.store(
            index_q_fp8_ptr
            + tok_idx * index_q_fp8_stride0
            + head_idx * index_q_fp8_stride1
            + index_q_block,
            index_q_fp8,
        )

        # Index weights update
        index_weights = tl.load(
            index_weights_ptr + tok_idx * index_weights_stride + head_idx
        )
        index_weights = index_weights.to(tl.float32)
        index_weights *= index_q_scale
        index_weights *= index_weights_softmax_scale
        index_weights *= index_weights_head_scale
        tl.store(
            index_weights_out_ptr + tok_idx * index_weights_out_stride + head_idx,
            index_weights,
        )


def _generic_fused_q(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    q_pe_cos_sin_cache: torch.Tensor,
    index_q: torch.Tensor | None,
    index_q_cos_sin_cache: torch.Tensor | None,
    ql_nope: torch.Tensor,
    q_scale: torch.Tensor,
    # Index weights
    index_weights: torch.Tensor | None,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
    has_indexer: bool = True,
    index_rope_interleave: bool = False,
    quantize_mqa: bool = True,
    *,
    variant: str = "baseline",
    nope_layout_width: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = positions.shape[0]
    num_q_heads = q_pe.shape[1]
    # Grid's 3rd dim must cover the MQA-pack heads (pid 0/2 iterate 2 heads
    # each) and, when present, the indexer heads (pid 1).
    mqa_grid_heads = (num_q_heads + 1) // 2
    if not has_indexer:
        # Shared layer: cached 1-element dummies; pid 1 skipped by HAS_INDEXER
        # and never dereferences them.
        index_q = _dummy((1, 1, 1), q_pe.dtype, q_pe.device)
        index_q_cos_sin_cache = q_pe_cos_sin_cache
        index_weights = _dummy((1, 1), torch.float32, q_pe.device)
    assert index_q is not None and index_q.ndim == 3
    assert index_q_cos_sin_cache is not None
    assert index_weights is not None
    num_index_q_heads = index_q.shape[1]
    index_q_head_dim = index_q.shape[2]
    grid_heads = max(mqa_grid_heads, num_index_q_heads)
    if quantize_mqa:
        # fp8 path: pack [ql_nope; q_pe] into a single fp8 tensor.
        mqa_q_fp8 = torch.empty(
            q_pe.shape[0],
            q_pe.shape[1],
            ql_nope.shape[2] + q_pe.shape[2],
            dtype=_FP8_DTYPE,
            device=q_pe.device,
        )
        # Placeholder; pid 0 packs q_pe into mqa_q_fp8 instead.
        q_pe_out = mqa_q_fp8
        mqa_q = mqa_q_fp8
    else:
        # bf16 path: only the RoPE'd q_pe is produced; ql_nope used directly.
        q_pe_out = torch.empty_like(q_pe)
        mqa_q_fp8 = q_pe_out  # unused placeholder for the fp8 pack pointer
        mqa_q = q_pe_out

    index_q_fp8 = torch.empty_like(index_q, dtype=_FP8_DTYPE)
    index_weights_out = torch.empty_like(index_weights, dtype=torch.float32)

    if num_tokens == 0:
        return index_q_fp8, index_weights_out, mqa_q

    compact_grid = variant in ("compact", "combined") and has_indexer and quantize_mqa
    launch_grid = (
        (num_tokens, 2 * mqa_grid_heads + num_index_q_heads)
        if compact_grid
        else (num_tokens, 3, grid_heads)
    )
    _full_kernel[launch_grid](
        positions,
        q_pe,
        q_pe.stride(0),
        q_pe.stride(1),
        num_q_heads,
        q_pe_cos_sin_cache,
        q_pe_cos_sin_cache.stride(0),
        q_pe_cos_sin_cache.shape[-1] // 2,
        index_q,
        index_q.stride(0),
        index_q.stride(1),
        num_index_q_heads,
        index_q_cos_sin_cache,
        index_q_cos_sin_cache.stride(0),
        index_q_cos_sin_cache.shape[-1] // 2,
        index_q_fp8,
        index_q_fp8.stride(0),
        index_q_fp8.stride(1),
        index_q_head_dim,
        ql_nope,
        ql_nope.stride(0),
        ql_nope.stride(1),
        mqa_q_fp8,
        mqa_q_fp8.stride(0),
        mqa_q_fp8.stride(1),
        q_scale,
        ql_nope.shape[2],
        triton.next_power_of_2(ql_nope.shape[2]),
        q_pe_out,
        q_pe_out.stride(0),
        q_pe_out.stride(1),
        index_weights,
        index_weights.stride(0),
        index_weights_softmax_scale,
        index_weights_head_scale,
        index_weights_out,
        index_weights_out.stride(0),
        HAS_INDEXER=has_indexer,
        INDEX_ROPE_INTERLEAVE=index_rope_interleave,
        QUANTIZE_MQA=quantize_mqa,
        FP8_MAX=_FP8_MAX,
        USE_FNUZ=_USE_FNUZ,
        COMPACT_GRID=compact_grid,
        NOPE_RECIPROCAL=variant in ("nope_reciprocal", "combined"),
        NOPE_LAYOUT_WIDTH=nope_layout_width,
        num_warps=1,
    )
    return index_q_fp8, index_weights_out, mqa_q


@triton.jit
def _head_first(token, head, N: tl.constexpr, GROUPS: tl.constexpr = 32):
    slot = head * N + token
    return slot // GROUPS, slot % GROUPS


@triton.jit
def _write_mqa_same_cta(
    pos_ptr,
    q_pe_ptr,
    q_pe_cos_sin_ptr,
    ql_nope_ptr,
    mqa_q_fp8_ptr,
    q_scale_ptr,
    token,
    head,
):
    scale = tl.load(q_scale_ptr)
    can_multiply, inverse = _guarded_reciprocal(scale)
    pos = tl.load(pos_ptr + token)
    cos, sin = _get_cos_sin(q_pe_cos_sin_ptr, 64, pos, 32)
    nope_cols = tl.arange(0, 512)
    rope_cols = tl.arange(0, 32)
    for local_head in range(2):
        row = token * 64 + 2 * head + local_head
        dst = mqa_q_fp8_ptr + row * 576

        value = tl.load(ql_nope_ptr + row * 512 + nope_cols).to(tl.float32)
        if can_multiply:
            scaled = value * inverse
        else:
            scaled = value / scale
        tl.store(dst + nope_cols, scaled.to(tl.float8e4nv))

        pe = q_pe_ptr + row * 64 + rope_cols * 2
        x = tl.load(pe).to(tl.float32)
        y = tl.load(pe + 1).to(tl.float32)
        first = x * cos - y * sin
        second = y * cos + x * sin
        if can_multiply:
            first = first * inverse
            second = second * inverse
        else:
            first = first / scale
            second = second / scale
        first_fp8 = first.to(tl.float8e4nv)
        second_fp8 = second.to(tl.float8e4nv)
        rope_dst = dst + 512
        tl.store(rope_dst + 2 * rope_cols, first_fp8)
        tl.store(rope_dst + 2 * rope_cols + 1, second_fp8)


@triton.jit
def _fixed_kernel(
    pos_ptr,
    q_pe_ptr,
    q_pe_cos_sin_ptr,
    index_q_ptr,
    index_q_cos_sin_ptr,
    index_q_fp8_ptr,
    ql_nope_ptr,
    mqa_q_fp8_ptr,
    q_scale_ptr,
    index_weights_ptr,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_weights_out_ptr,
    N: tl.constexpr,
    H: tl.constexpr,
    MERGED_MQA: tl.constexpr,
    COMPACT_GRID: tl.constexpr,
    INTERLEAVE_W2: tl.constexpr,
    NOPE_RECIPROCAL: tl.constexpr,
    ROPE_RECIPROCAL: tl.constexpr,
    MASKED_PARTNER: tl.constexpr,
    NOPE_LAYOUT_WIDTH: tl.constexpr = 0,
    INDEXER_MODE: tl.constexpr = 0,
):
    groups: tl.constexpr = H // 2
    index_ctas: tl.constexpr = 16 if INDEXER_MODE == 3 else 32
    token = tl.program_id(0).to(tl.int64)
    if INTERLEAVE_W2:
        task = tl.program_id(1)
        part = (task & 2) >> 1
        head = (task.to(tl.uint32) // 4).to(tl.int32) * 2 + (task & 1)
    elif COMPACT_GRID:
        task = tl.program_id(1)
        part = tl.where(task < groups, 0, 1)
        head = tl.where(task < groups, task, task - groups)
        if not MERGED_MQA:
            index_end: tl.constexpr = groups + index_ctas
            part = tl.where(task < index_end, part, 2)
            head = tl.where(task < index_end, head, task - index_end)
    else:
        part = tl.program_id(1)
        head = tl.program_id(2)

    if not MERGED_MQA and part == 2:
        if 2 * head >= H:
            return
        nope_scale = tl.load(q_scale_ptr)
        nope_can_multiply = False
        nope_inverse = nope_scale
        if NOPE_RECIPROCAL:
            nope_can_multiply, nope_inverse = _guarded_reciprocal(nope_scale)
        for local_head in range(2):
            nope_head = 2 * head + local_head
            if nope_head < H:
                row = token * H + nope_head
                if NOPE_LAYOUT_WIDTH > 0:
                    nope_layout: tl.constexpr = tle_gpu.BlockEncoding(
                        [NOPE_LAYOUT_WIDTH], [32], [1], [0]
                    )
                    cols = tle_gpu.set_layout(tl.arange(0, 512), nope_layout)
                else:
                    cols = tl.arange(0, 512)
                value = tl.load(ql_nope_ptr + row * 512 + cols).to(tl.float32)
                if nope_can_multiply:
                    scaled = value * nope_inverse
                else:
                    scaled = value / nope_scale
                tl.store(mqa_q_fp8_ptr + row * 576 + cols, scaled.to(tl.float8e4nv))
        return

    elif part == 0:
        if MERGED_MQA:
            token, head = _head_first(token.to(tl.int32), head, N, groups)
            token = token.to(tl.int64)
        if 2 * head >= H:
            return
        if MERGED_MQA:
            if NOPE_LAYOUT_WIDTH > 0:
                # Keep tle.gpu.set_layout directly in the top-level kernel so
                # FlagTree/MUSA preserves vector stores and avoids helper spills.
                scale = tl.load(q_scale_ptr)
                can_multiply, inverse = _guarded_reciprocal(scale)
                pos = tl.load(pos_ptr + token)
                cos, sin = _get_cos_sin(q_pe_cos_sin_ptr, 64, pos, 32)
                nope_layout: tl.constexpr = tle_gpu.BlockEncoding(
                    [NOPE_LAYOUT_WIDTH], [32], [1], [0]
                )
                nope_cols = tle_gpu.set_layout(tl.arange(0, 512), nope_layout)
                rope_cols = tl.arange(0, 32)
                for local_head in range(2):
                    row = token * H + 2 * head + local_head
                    dst = mqa_q_fp8_ptr + row * 576

                    value = tl.load(ql_nope_ptr + row * 512 + nope_cols).to(tl.float32)
                    if can_multiply:
                        scaled = value * inverse
                    else:
                        scaled = value / scale
                    tl.store(dst + nope_cols, scaled.to(tl.float8e4nv))

                    pe = q_pe_ptr + row * 64 + rope_cols * 2
                    x = tl.load(pe).to(tl.float32)
                    y = tl.load(pe + 1).to(tl.float32)
                    first = x * cos - y * sin
                    second = y * cos + x * sin
                    if can_multiply:
                        first = first * inverse
                        second = second * inverse
                    else:
                        first = first / scale
                        second = second / scale
                    first_fp8 = first.to(tl.float8e4nv)
                    second_fp8 = second.to(tl.float8e4nv)
                    rope_dst = dst + 512
                    tl.store(rope_dst + 2 * rope_cols, first_fp8)
                    tl.store(rope_dst + 2 * rope_cols + 1, second_fp8)
            else:
                _write_mqa_same_cta(
                    pos_ptr,
                    q_pe_ptr,
                    q_pe_cos_sin_ptr,
                    ql_nope_ptr,
                    mqa_q_fp8_ptr,
                    q_scale_ptr,
                    token,
                    head,
                )
        else:
            pos = tl.load(pos_ptr + token)
            cos, sin = _get_cos_sin(q_pe_cos_sin_ptr, 64, pos, 32)
            scale = tl.load(q_scale_ptr)
            rope_can_multiply = False
            inverse = scale
            if ROPE_RECIPROCAL:
                rope_can_multiply, inverse = _guarded_reciprocal(scale)
            cols = tl.arange(0, 32)
            for local_head in range(2):
                rope_head = head * 2 + local_head
                if rope_head < H:
                    row = token * H + rope_head
                    pe = q_pe_ptr + row * 64 + cols * 2
                    x = tl.load(pe).to(tl.float32)
                    y = tl.load(pe + 1).to(tl.float32)
                    first = x * cos - y * sin
                    second = y * cos + x * sin
                    if rope_can_multiply:
                        first = first * inverse
                        second = second * inverse
                    else:
                        first = first / scale
                        second = second / scale
                    dst = mqa_q_fp8_ptr + row * 576 + 512 + cols * 2
                    tl.store(dst, first.to(tl.float8e4nv))
                    tl.store(dst + 1, second.to(tl.float8e4nv))
        return

    elif part == 1:
        if head >= index_ctas:
            return
        pos = tl.load(pos_ptr + token)
        if INDEXER_MODE == 3:
            # 2-head fused Indexer using FlagTree TLE extract_tile/insert_tile.
            cols32 = tl.arange(0, 32)
            cos = tl.load(index_q_cos_sin_ptr + pos * 64 + cols32).to(tl.float32)
            sin = tl.load(index_q_cos_sin_ptr + pos * 64 + 32 + cols32).to(tl.float32)
            base2 = (token * 32 + 2 * head) * 128
            wide_offs = tl.arange(0, 256)
            wide_iq = tl.load(index_q_ptr + base2 + wide_offs).to(tl.float32)
            out_i8 = tl.full((256,), 0, tl.int8)

            x0 = tle_tile.extract_tile(wide_iq, 0, (32,))
            y0 = tle_tile.extract_tile(wide_iq, 1, (32,))
            ta0 = tle_tile.extract_tile(wide_iq, 2, (32,))
            tb0 = tle_tile.extract_tile(wide_iq, 3, (32,))
            f0 = x0 * cos - y0 * sin
            s0 = y0 * cos + x0 * sin
            m0 = tl.maximum(
                tl.maximum(tl.abs(f0), tl.abs(s0)),
                tl.maximum(tl.abs(ta0), tl.abs(tb0)),
            )
            sc0 = _index_scale(tl.max(m0))
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(f0, sc0).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                0,
            )
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(s0, sc0).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                1,
            )
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(ta0, sc0).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                2,
            )
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(tb0, sc0).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                3,
            )
            w0_off = token * 32 + 2 * head
            w0 = tl.load(index_weights_ptr + w0_off)
            w0 = w0 * sc0 * index_weights_softmax_scale * index_weights_head_scale
            tl.store(index_weights_out_ptr + w0_off, w0)

            x1 = tle_tile.extract_tile(wide_iq, 4, (32,))
            y1 = tle_tile.extract_tile(wide_iq, 5, (32,))
            ta1 = tle_tile.extract_tile(wide_iq, 6, (32,))
            tb1 = tle_tile.extract_tile(wide_iq, 7, (32,))
            f1 = x1 * cos - y1 * sin
            s1 = y1 * cos + x1 * sin
            m1 = tl.maximum(
                tl.maximum(tl.abs(f1), tl.abs(s1)),
                tl.maximum(tl.abs(ta1), tl.abs(tb1)),
            )
            sc1 = _index_scale(tl.max(m1))
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(f1, sc1).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                4,
            )
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(s1, sc1).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                5,
            )
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(ta1, sc1).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                6,
            )
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(tb1, sc1).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                7,
            )
            w1_off = token * 32 + 2 * head + 1
            w1 = tl.load(index_weights_ptr + w1_off)
            w1 = w1 * sc1 * index_weights_softmax_scale * index_weights_head_scale
            tl.store(index_weights_out_ptr + w1_off, w1)

            tl.store(
                index_q_fp8_ptr + base2 + wide_offs,
                out_i8.to(tl.float8e4nv, bitcast=True),
            )
        elif INDEXER_MODE == 2:
            # 1-head 128-element Indexer using FlagTree TLE extract_tile/insert_tile.
            cols32 = tl.arange(0, 32)
            cos = tl.load(index_q_cos_sin_ptr + pos * 64 + cols32).to(tl.float32)
            sin = tl.load(index_q_cos_sin_ptr + pos * 64 + 32 + cols32).to(tl.float32)
            base = (token * 32 + head) * 128
            offs128 = tl.arange(0, 128)
            iq128 = tl.load(index_q_ptr + base + offs128).to(tl.float32)
            x0 = tle_tile.extract_tile(iq128, 0, (32,))
            y0 = tle_tile.extract_tile(iq128, 1, (32,))
            ta0 = tle_tile.extract_tile(iq128, 2, (32,))
            tb0 = tle_tile.extract_tile(iq128, 3, (32,))
            f0 = x0 * cos - y0 * sin
            s0 = y0 * cos + x0 * sin
            m0 = tl.maximum(
                tl.maximum(tl.abs(f0), tl.abs(s0)),
                tl.maximum(tl.abs(ta0), tl.abs(tb0)),
            )
            sc0 = _index_scale(tl.max(m0))
            out_i8 = tl.full((128,), 0, tl.int8)
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(f0, sc0).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                0,
            )
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(s0, sc0).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                1,
            )
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(ta0, sc0).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                2,
            )
            out_i8 = tle_tile.insert_tile(
                out_i8,
                tl.div_rn(tb0, sc0).to(tl.float8e4nv).to(tl.int8, bitcast=True),
                3,
            )
            tl.store(
                index_q_fp8_ptr + base + offs128,
                out_i8.to(tl.float8e4nv, bitcast=True),
            )
            weight_offset = token * 32 + head
            weight = tl.load(index_weights_ptr + weight_offset)
            weight *= sc0
            weight *= index_weights_softmax_scale
            weight *= index_weights_head_scale
            tl.store(index_weights_out_ptr + weight_offset, weight)
        elif INDEXER_MODE == 1:
            # 32-lane paired Indexer RoPE without redundant partner reloads.
            base = (token * 32 + head) * 128
            cols = tl.arange(0, 32)
            x = tl.load(index_q_ptr + base + cols).to(tl.float32)
            y = tl.load(index_q_ptr + base + 32 + cols).to(tl.float32)
            cos = tl.load(index_q_cos_sin_ptr + pos * 64 + cols).to(tl.float32)
            sin = tl.load(index_q_cos_sin_ptr + pos * 64 + 32 + cols).to(tl.float32)
            first = x * cos - y * sin
            second = y * cos + x * sin
            tail_a = tl.load(index_q_ptr + base + 64 + cols).to(tl.float32)
            tail_b = tl.load(index_q_ptr + base + 96 + cols).to(tl.float32)
            rope_max = tl.maximum(tl.abs(first), tl.abs(second))
            tail_max = tl.maximum(tl.abs(tail_a), tl.abs(tail_b))
            index_scale = _index_scale(tl.max(tl.maximum(rope_max, tail_max)))
            _index_store(index_q_fp8_ptr + base + cols, first, index_scale)
            _index_store(index_q_fp8_ptr + base + 32 + cols, second, index_scale)
            _index_store(index_q_fp8_ptr + base + 64 + cols, tail_a, index_scale)
            _index_store(index_q_fp8_ptr + base + 96 + cols, tail_b, index_scale)
            weight_offset = token * 32 + head
            weight = tl.load(index_weights_ptr + weight_offset)
            weight *= index_scale
            weight *= index_weights_softmax_scale
            weight *= index_weights_head_scale
            tl.store(index_weights_out_ptr + weight_offset, weight)
        else:
            cols = tl.arange(0, 128)
            base = (token * 32 + head) * 128
            value = tl.load(index_q_ptr + base + cols).to(tl.float32)
            in_rope = cols < 64
            sign = tl.where(cols < 32, -1.0, 1.0)
            cache = index_q_cos_sin_ptr + pos * 64 + cols % 32
            cos = tl.load(cache, mask=in_rope, other=1.0).to(tl.float32)
            sin = tl.load(cache + 32, mask=in_rope, other=0.0).to(tl.float32)
            if MASKED_PARTNER:
                partner = tl.load(
                    index_q_ptr + base + (cols ^ 32), mask=in_rope, other=0
                )
            else:
                partner_cols = tl.where(in_rope, cols ^ 32, cols)
                partner = tl.load(index_q_ptr + base + partner_cols)
            roped = value * cos + sign * partner.to(tl.float32) * sin
            values = tl.where(in_rope, roped, value)
            fp8, index_scale = _fp8_ue8m0_quantize(values, 448.0, False)
            tl.store(index_q_fp8_ptr + base + cols, fp8)
            weight_offset = token * 32 + head
            weight = tl.load(index_weights_ptr + weight_offset)
            weight *= index_scale
            weight *= index_weights_softmax_scale
            weight *= index_weights_head_scale
            tl.store(index_weights_out_ptr + weight_offset, weight)


@triton.jit
def _scale_mqa(values, scale):
    bits = scale.to(tl.uint32, bitcast=True)
    is_power2 = (bits >= 0x33800000) & (bits <= 0x4B800000) & ((bits & 0x007FFFFF) == 0)
    if is_power2:
        inv = (tl.full((), 0x7F000000, tl.uint32) - bits).to(tl.float32, bitcast=True)
        scaled = values * inv
    else:
        scaled = values / scale
    return scaled


@triton.jit
def _index_scale(amax):
    ratio = tl.div_rn(tl.maximum(amax, 1e-4), 448.0)
    return tl.math.exp2(tl.math.ceil(tl.math.log2(ratio)))


@triton.jit
def _index_store(out, values, scale):
    tl.store(out, tl.div_rn(values, scale).to(tl.float8e4nv))


@triton.jit
def _mqarope(q, cos, sin, out, head, cols, scale):
    pe = q + head * 64 + cols * 2
    x = tl.load(pe).to(tl.float32)
    y = tl.load(pe + 1).to(tl.float32)
    first = x * cos - y * sin
    second = y * cos + x * sin
    dst = out + head * 576 + 512 + cols * 2
    tl.store(dst, _scale_mqa(first, scale).to(tl.float8e4nv))
    tl.store(dst + 1, _scale_mqa(second, scale).to(tl.float8e4nv))


@triton.jit
def _mqanope(q, out, head, cols, scale):
    values = tl.load(q + head * 512 + cols).to(tl.float32)
    tl.store(out + head * 576 + cols, _scale_mqa(values, scale).to(tl.float8e4nv))


@triton.jit
def _n1_h16_kernel(
    positions,
    q_pe,
    q_cache,
    index_q,
    index_cache,
    index_out,
    nope,
    mqa_out,
    q_scale,
    weights,
    softmax_scale,
    head_scale,
    weights_out,
    NOPE_LAYOUT_WIDTH: tl.constexpr = 0,
):
    # 8 MQA RoPE tasks, 32 Indexer tasks, and 8 MQA NoPE tasks.
    task = tl.program_id(1)
    if task < 8:
        pos = tl.load(positions)
        scale = tl.load(q_scale)
        lane = tl.arange(0, 64)
        head = task * 2 + lane // 32
        cols = lane % 32
        cos = tl.load(q_cache + pos * 64 + cols).to(tl.float32)
        sin = tl.load(q_cache + pos * 64 + 32 + cols).to(tl.float32)
        _mqarope(q_pe, cos, sin, mqa_out, head, cols, scale)
    elif task < 40:
        head = task - 8
        pos = tl.load(positions)
        base = head * 128
        # Each lane reuses both halves of one Indexer RoPE pair.
        # Reduce both rotated and both unrotated values before quantizing.
        cols = tl.arange(0, 32)
        x = tl.load(index_q + base + cols).to(tl.float32)
        y = tl.load(index_q + base + 32 + cols).to(tl.float32)
        cos = tl.load(index_cache + pos * 64 + cols).to(tl.float32)
        sin = tl.load(index_cache + pos * 64 + 32 + cols).to(tl.float32)
        first = x * cos + (-y) * sin
        second = y * cos + x * sin
        tail_a = tl.load(index_q + base + 64 + cols).to(tl.float32)
        tail_b = tl.load(index_q + base + 96 + cols).to(tl.float32)
        rope_max = tl.maximum(tl.abs(first), tl.abs(second))
        tail_max = tl.maximum(tl.abs(tail_a), tl.abs(tail_b))
        scale = _index_scale(tl.max(tl.maximum(rope_max, tail_max)))
        _index_store(index_out + base + cols, first, scale)
        _index_store(index_out + base + 32 + cols, second, scale)
        _index_store(index_out + base + 64 + cols, tail_a, scale)
        _index_store(index_out + base + 96 + cols, tail_b, scale)

        weight = tl.load(weights + head)
        weight *= scale
        weight *= softmax_scale
        weight *= head_scale
        tl.store(weights_out + head, weight)
    else:
        group = task - 40
        scale = tl.load(q_scale)
        if NOPE_LAYOUT_WIDTH > 0:
            nope_layout: tl.constexpr = tle_gpu.BlockEncoding(
                [NOPE_LAYOUT_WIDTH], [32], [1], [0]
            )
            lane = tle_gpu.set_layout(tl.arange(0, 1024), nope_layout)
            # Two contiguous input heads, with a 64-element RoPE gap in the output.
            values = tl.load(nope + group * 1024 + lane).to(tl.float32)
            dst = mqa_out + group * 1152 + lane + (lane // 512) * 64
            tl.store(dst, _scale_mqa(values, scale).to(tl.float8e4nv))
        else:
            lane = tl.arange(0, 1024)
            _mqanope(nope, mqa_out, group * 2 + lane // 512, lane % 512, scale)


def _use_fixed_layout(
    positions, q_pe, q_pe_cache, index_q, index_cache, ql_nope, q_scale, weights
):
    n, h, r = q_pe.shape
    if n not in _MEASURED_TOKENS or h not in _MEASURED_HEADS or r != 64:
        return False
    if q_pe.dtype not in _SMALL_COMPACT:
        return False
    if (
        positions.shape != (n,)
        or ql_nope.shape != (n, h, 512)
        or index_q.shape != (n, 32, 128)
        or weights.shape != (n, 32)
        or q_pe_cache.shape[1] != 64
        or index_cache.shape[1] != 64
    ):
        return False
    queries = (q_pe, q_pe_cache, index_q, index_cache, ql_nope)
    return (
        weights.dtype == torch.float32
        and all(t.dtype == q_pe.dtype for t in queries)
        and all(t.is_contiguous() for t in (*queries, positions, q_scale, weights))
    )


def fused_q(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    q_pe_cos_sin_cache: torch.Tensor,
    index_q: torch.Tensor | None,
    index_q_cos_sin_cache: torch.Tensor | None,
    ql_nope: torch.Tensor,
    q_scale: torch.Tensor,
    index_weights: torch.Tensor | None,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
    has_indexer: bool = True,
    index_rope_interleave: bool = False,
    quantize_mqa: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse MQA/Indexer RoPE, E4M3FN quantization and index-weight scaling on MUSA."""
    logger.debug("GEMS_MTHREADS FUSED_Q")
    if q_pe.device.type != "musa":
        raise NotImplementedError("fused_q requires a MUSA device")
    if (
        positions.ndim != 1
        or positions.dtype != torch.int64
        or not positions.is_contiguous()
    ):
        raise ValueError("fused_q requires contiguous int64 positions")
    if q_pe.ndim != 3 or ql_nope.ndim != 3 or ql_nope.shape[:2] != q_pe.shape[:2]:
        raise ValueError(
            "q_pe and ql_nope must have matching token and head dimensions"
        )
    n, h, rope = q_pe.shape
    if positions.numel() != n or q_scale.dtype != torch.float32 or q_scale.numel() != 1:
        raise ValueError(
            "positions must match the token count and q_scale must be a float32 scalar"
        )
    if (
        rope < 2
        or rope & (rope - 1)
        or q_pe_cos_sin_cache.ndim != 2
        or q_pe_cos_sin_cache.shape[1] != rope
    ):
        raise NotImplementedError("unsupported MQA RoPE dimensions")
    tensors = (q_pe, q_pe_cos_sin_cache, ql_nope)
    if has_indexer:
        if index_q is None or index_q_cos_sin_cache is None or index_weights is None:
            raise ValueError("Indexer inputs are required when has_indexer is enabled")
        if (
            index_q.ndim != 3
            or index_q.shape[0] != n
            or index_weights.shape != index_q.shape[:2]
            or index_q_cos_sin_cache.ndim != 2
        ):
            raise ValueError("invalid fused_q Indexer shapes")
        indexed = index_q.shape[2]
        rotated = index_q_cos_sin_cache.shape[1]
        if (
            not (2 <= rotated <= indexed)
            or rotated & (rotated - 1)
            or indexed & (indexed - 1)
        ):
            raise NotImplementedError("unsupported Indexer RoPE dimensions")
        tensors += (index_q, index_q_cos_sin_cache, index_weights)
    if any(t.device != q_pe.device for t in (*tensors, positions, q_scale)):
        raise ValueError("all fused_q inputs must be on the same MUSA device")
    if any(t.stride(-1) != 1 for t in tensors):
        raise NotImplementedError("fused_q requires a contiguous innermost dimension")

    use_fixed = (
        has_indexer
        and quantize_mqa
        and not index_rope_interleave
        and _use_fixed_layout(
            positions,
            q_pe,
            q_pe_cos_sin_cache,
            index_q,
            index_q_cos_sin_cache,
            ql_nope,
            q_scale,
            index_weights,
        )
    )
    dtype = q_pe.dtype
    nope_layout_width = _nope_layout_width(n, h, dtype, q_pe.device, use_fixed)
    tle_active = nope_layout_width > 0
    merged = (
        use_fixed
        and dtype == torch.bfloat16
        and n >= 384
        and (h == 64 or (tle_active and h in (16, 32)))
    )
    use_n1_h16 = use_fixed and dtype == torch.bfloat16 and (n, h) == (1, 16)
    narrow = use_fixed and (
        merged
        or n <= 96
        or (h == 64 and n >= 384)
        or ((n, h) == (384, 32) and dtype == torch.float32)
    )
    if not narrow:
        variant = "baseline"
        if use_fixed:
            if n >= 1536:
                variant = "compact" if dtype == torch.float32 else "combined"
            elif h == 16:
                variant = "combined"
            else:
                variant = "nope_reciprocal"
        return _generic_fused_q(
            positions,
            q_pe,
            q_pe_cos_sin_cache,
            index_q,
            index_q_cos_sin_cache,
            ql_nope,
            q_scale,
            index_weights,
            index_weights_softmax_scale,
            index_weights_head_scale,
            has_indexer,
            index_rope_interleave,
            quantize_mqa,
            variant=variant,
            nope_layout_width=nope_layout_width,
        )

    index_out = torch.empty_like(index_q, dtype=_FP8_DTYPE)
    weights_out = torch.empty_like(index_weights, dtype=torch.float32)
    mqa = torch.empty((n, h, 576), dtype=_FP8_DTYPE, device=q_pe.device)
    operands = (
        positions,
        q_pe,
        q_pe_cos_sin_cache,
        index_q,
        index_q_cos_sin_cache,
        index_out,
        ql_nope,
        mqa,
        q_scale,
        index_weights,
        index_weights_softmax_scale,
        index_weights_head_scale,
        weights_out,
    )
    if use_n1_h16:
        _n1_h16_kernel[(1, 48)](
            *operands,
            NOPE_LAYOUT_WIDTH=nope_layout_width,
            num_warps=1,
        )
        return index_out, weights_out, mqa

    # Indexer strategy: 0=default 128-lane, 1=paired 32-lane,
    # 2=TLE extract/insert_tile 1-head, 3=TLE extract/insert_tile 2-head.
    indexer_mode = 0
    if tle_active:
        if n >= 1536 or (n == 384 and h == 32):
            indexer_mode = 1
        elif n == 384 and h == 16:
            indexer_mode = 3 if _USE_TLE_TILE else 1
        elif h == 64 and n in (96, 384) and _USE_TLE_TILE:
            indexer_mode = 2

    interleave_w2 = merged and h == 64 and n == 384
    # Keep the measured reciprocal policy for small H=64 workloads.
    bf16_short_reciprocal = dtype == torch.bfloat16 and h == 64 and n in (24, 96)
    compact = (merged and h in (16, 32)) or (
        not merged and not bf16_short_reciprocal and (n, h) in _SMALL_COMPACT[dtype]
    )
    index_ctas = 16 if indexer_mode == 3 else 32
    if interleave_w2:
        grid = (n, 64)
    elif merged and compact:
        grid = (n, h // 2 + index_ctas)
    elif merged:
        grid = (n, 2, 32)
    elif compact:
        grid = (n, h + index_ctas)
    else:
        grid = (n, 3, 32)

    _fixed_kernel[grid](
        *operands,
        n,
        h,
        merged,
        compact,
        interleave_w2,
        bf16_short_reciprocal or (h == 64 and n >= 384),
        False,
        merged,
        NOPE_LAYOUT_WIDTH=nope_layout_width,
        INDEXER_MODE=indexer_mode,
        num_warps=1,
    )
    return index_out, weights_out, mqa


__all__ = ["fused_q"]
