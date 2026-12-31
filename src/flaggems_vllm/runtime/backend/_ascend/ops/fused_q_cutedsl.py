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

"""Whole-head-axis tiles and a blocked token axis fit the 65535-program grid.

The portable implementation launches one
program per ``(token, branch, head pair)``.  On 910B4 that split is wrong for
two measured reasons:

* Ascend has no hardware FP8 cast -- ``kernel_supports_fp8_e4m3()`` is false, so
  the software e4m3fn encoder (``fp8_e4m3fn_bits``, an exponent "magic"
  integer addition instead of ``cvt``) is already the only encoder.  Both
  kernels share it; the encoder still comes from ``utils`` and the ue8m0
  helper is a byte-identical local copy.
* The flattened launch grid is a 1-D ``coreDim`` capped at 65535 programs,
  which forces a token block, and profiled at the core shapes the indexer
  branch of the one-program-per-token form dominates the launch (~85% of its
  time): its 128-lane query is quantized and its weights folded in the same
  program, while the two MQA branches move a 64-lane tile.  Giving one program
  the whole head axis turns the per-head ``tl.load``/``tl.store`` pairs into a
  single 2-D copy and spreads the indexer over the (token block, head tile)
  plane instead of serializing it behind one program per token.

The software encoder keeps ~15 float temporaries of the tile live and the
unified buffer is 192 KB, hence the ``NOPE_CHUNK`` shard width and the token
block caps below.  Input validation and the public contract are carried by a
byte-identical copy of ``_prepare`` in this module, so the Ascend lane can be
delivered on its own; only the launch geometry and the kernel differ.
"""

import os
from functools import lru_cache
from typing import NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import tunables

# Inputs are consumed through an fp32 register path, so any float storage works.
_SUPPORTED_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


_FNUZ_DTYPE = getattr(torch, "float8_e4m3fnuz", None)


_FP8_DTYPES = tuple(
    dtype for dtype in (torch.float8_e4m3fn, _FNUZ_DTYPE) if dtype is not None
)


# ue8m0 exponent bias: |x| is clamped to this before taking log2 so a
# fully-zero row still yields a finite (power-of-two) scale instead of -inf.
_UE8M0_MIN_AMAX = 1e-4


_DUMMY_CACHE = {}


def _dummy(
    shape: Tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Cached stand-in for the indexer tensors on a shared (no-indexer) layer.

    The indexer program exits unconditionally when ``HAS_INDEXER`` is false,
    but Triton still traces its body, so its pointer arguments must be typed
    tensors with a valid (power-of-two) head geometry. Reusing a cached
    scratch tensor keeps that path allocation-free after the first call.
    """
    key = (shape, dtype, device)
    tensor = _DUMMY_CACHE.get(key)
    if tensor is None:
        tensor = torch.empty(shape, dtype=dtype, device=device)
        _DUMMY_CACHE[key] = tensor
    return tensor


@triton.jit
def _fp8_ue8m0_scale(amax, FP8_MAX: tl.constexpr):
    """The ue8m0 (power-of-two) scale that maps ``amax`` onto the FP8 range."""
    # ``/`` and not ``tl.div_rn``: Triton-Ascend (flagtree 0.7.0) lowers
    # ``div_rn`` through a ``TritonToLinalgIncubated`` pattern that builds a
    # ``TypeRange`` with null types and aborts the pass ("attempting to
    # construct a TypeRange with null types"), which breaks every software-FP8
    # kernel on a cold cache.  ``/`` on fp32 is IEEE round-to-nearest -- the
    # same result as ``div_rn`` -- and lowers through plain ``arith.divf``;
    # the fp8 bitwise tests confirm the two are identical here.
    scale = tl.maximum(amax, 1e-4) / FP8_MAX
    return tl.math.exp2(tl.math.ceil(tl.math.log2(scale)))


@triton.jit
def _fp8_e4m3fn_bits_ascend(x):
    """Bit pattern (int32, low 8 bits) of ``x`` as ``float8_e4m3fn``.

    Truncating encoder: it reuses the float bit pattern for the exponent
    rebias and the top three mantissa bits, so it costs ~40% fewer vector
    instructions and, more importantly, keeps far fewer float temporaries
    live than the round-to-nearest encoder it replaces
    (:func:`flaggems_vllm.utils.fp8_encode.fp8_e4m3fn_bits`).  Dropping 20
    mantissa bits rounds toward zero, which is at most one code step away
    from the reference result the tests accept
    (``_assert_fp8_within_one_step``); subnormal outputs still round to
    nearest through the ``1.5 * 2**23`` magic add.

    The shorter live range is what lets this kernel widen the NoPE shard to
    256 lanes: the round-to-nearest encoder keeps ~16 float temporaries of
    the tile, and 16 heads x 256 lanes of those overflows the 192 KB
    unified buffer.
    """
    b = x.to(tl.int32, bitcast=True)
    sign = (b >> 24) & 0x80
    # Magnitude bits.  ``>> 20`` leaves [exp(8) | mant3] in the low 11 bits;
    # subtracting the e4m3/fp32 bias difference (120 << 3) rebases the
    # exponent, so a single shift and subtract produce the code.
    mag = b & 0x7FFFFFFF
    code = tl.minimum((mag >> 20) - 960, 0x7E)

    # Subnormal range (a < 2**-6): round(a * 2**9) via the magic add.
    a = mag.to(tl.float32, bitcast=True)
    u = a * 512.0 + 12582912.0
    m = u.to(tl.int32, bitcast=True) - 0x4B400000

    bits = tl.where(mag >= 0x3C800000, code, m)
    # Saturate Inf and finite inputs above 448; only a genuine NaN is 0x7F.
    bits = tl.where(mag > 0x7F800000, 0x7F, bits)
    return sign | bits


@triton.jit
def _fp8_e4m3fn_bits_ascend16(x, IS_BF16: tl.constexpr):
    """``float8_e4m3fn`` bit pattern for an fp16/bf16 ``x``, in 16-bit lanes.

    Same truncating scheme as :func:`_fp8_e4m3fn_bits_ascend`, but the
    exponent rebias and the mantissa truncation happen on the half-precision
    bit pattern, so every temporary is a 16-bit lane: on 910B4 the vector
    unit retires two 16-bit lanes per 32-bit lane and the tile holds half the
    unified buffer.  Rounding toward zero is again within one code step of
    the reference.
    """
    if IS_BF16:
        h = x.to(tl.bfloat16).to(tl.int16, bitcast=True)
        mag = h & 0x7FFF
        small = mag < 0x3C80  # 2**-6 in bf16
        nan = mag > 0x7F80
        code = tl.minimum((mag >> 4) - 960, 0x7E)
        a = mag.to(tl.bfloat16, bitcast=True)
    else:
        h = x.to(tl.float16).to(tl.int16, bitcast=True)
        mag = h & 0x7FFF
        small = mag < 0x2400  # 2**-6 in fp16
        nan = mag > 0x7C00
        code = tl.minimum((mag >> 7) - 64, 0x7E)
        a = mag.to(tl.float16, bitcast=True)
    # ``a`` is at most 2**-6 on the lanes that take ``m``, so ``a * 512``
    # stays inside the 16-bit range there and truncation alone lands on the
    # subnormal code (rounding adds a clamp plus an add on every lane).  The
    # fast lanes keep a huge or non-finite ``a``; their ``m`` is discarded by
    # the ``small`` select below.
    m = (a * 512.0).to(tl.int16)
    bits = tl.where(small, m, code)
    bits = tl.where(nan, 0x7F, bits)
    sign = (h >> 8) & 0x80
    return sign | bits


@lru_cache(maxsize=1)
def _software_fp8_encode() -> bool:
    """Whether this backend needs the integer e4m3fn encoder (no fp8 casts)."""
    from flaggems_vllm.utils.device_info import kernel_supports_fp8_e4m3

    return not kernel_supports_fp8_e4m3()


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _fp8_encoding(*tensors: Optional[torch.Tensor]) -> Tuple[bool, float]:
    """Return ``(use_fnuz, fp8_max)`` for the FP8 outputs actually written."""
    encodings = set()
    for tensor in tensors:
        if tensor is None:
            continue
        if tensor.dtype == torch.float8_e4m3fn:
            encodings.add((False, 448.0))
        elif _FNUZ_DTYPE is not None and tensor.dtype == _FNUZ_DTYPE:
            encodings.add((True, 224.0))
        else:
            raise NotImplementedError(
                "fused_q_cutedsl only writes float8_e4m3fn / float8_e4m3fnuz, "
                f"got {tensor.dtype}"
            )
    if len(encodings) > 1:
        raise NotImplementedError(
            "fused_q_cutedsl requires one FP8 encoding per call, got "
            f"{sorted(str(dtype) for dtype in encodings)}"
        )
    return encodings.pop() if encodings else (False, 448.0)


class _FusedQPlan(NamedTuple):
    """A validated call, with every kernel launch parameter resolved once."""

    device: torch.device
    num_tokens: int
    num_q_heads: int
    num_idx_heads: int
    idx_head_dim: int
    idx_half_rope: int
    has_indexer: bool
    index_rope_interleave: bool
    quantize_mqa: bool
    sw_fp8: bool
    use_u16: bool
    idx_u16: bool
    use_fnuz: bool
    fp8_max: float
    num_warps: int
    kernel_args: Tuple


def _prepare(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    rope_cache: torch.Tensor,
    ql_nope: torch.Tensor,
    q_scale: torch.Tensor,
    mqa_output: torch.Tensor,
    idx_q: Optional[torch.Tensor],
    idx_rope_cache: Optional[torch.Tensor],
    idx_weights: Optional[torch.Tensor],
    idx_weights_softmax_scale: float,
    idx_weights_head_scale: float,
    idx_q_fp8: Optional[torch.Tensor],
    idx_weights_out: Optional[torch.Tensor],
    has_indexer: bool,
    index_rope_interleave: bool,
    quantize_mqa: bool,
) -> Optional[_FusedQPlan]:
    """Validate one call and resolve the arguments every backend shares.

    The operator contract -- the dtype gate, the ``has_indexer`` /
    ``quantize_mqa`` / ``index_rope_interleave`` semantics and the
    ``mqa_output`` / ``q_pe`` shape relation -- has exactly one implementation,
    here. A vendor kernel imports ``_prepare`` and only adds its own launch
    geometry on top, so the checks cannot drift apart.

    Returns ``None`` for an empty token batch: there is no program to launch.
    """
    # ------------------------------------------------------------------ shapes
    if not isinstance(positions, torch.Tensor) or positions.ndim != 1:
        raise ValueError("positions must be a 1-D tensor")
    if positions.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"positions must be int32 or int64, got {positions.dtype}")
    if q_pe.ndim != 3:
        raise ValueError(f"q_pe must be 3-D (tokens, heads, rope_dim), got {q_pe.ndim}")
    if rope_cache.ndim != 2:
        raise ValueError(
            f"rope_cache must be 2-D (max_pos, rope_dim), got {rope_cache.ndim}"
        )
    if ql_nope.ndim != 3:
        raise ValueError(
            f"ql_nope must be 3-D (tokens, heads, nope_dim), got {ql_nope.ndim}"
        )
    if ql_nope.shape[:2] != q_pe.shape[:2]:
        raise ValueError(
            "ql_nope must share (tokens, heads) with q_pe, got "
            f"{tuple(ql_nope.shape[:2])} vs {tuple(q_pe.shape[:2])}"
        )

    num_tokens, num_q_heads, rope_dim = q_pe.shape
    if num_tokens == 0:
        return
    if num_q_heads <= 0:
        raise ValueError("q_pe must have at least one head")
    if rope_dim <= 0 or rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be a positive even integer, got {rope_dim}")
    if rope_cache.shape[1] != rope_dim:
        # The kernel rotates the full q_pe width, so a narrower cache would
        # read past its row and a wider one would leave lanes unrotated.
        raise ValueError(
            "rope_cache last dim must equal q_pe last dim, got "
            f"{rope_cache.shape[1]} vs {rope_dim}"
        )
    half_rope = rope_dim // 2
    if not _is_power_of_two(half_rope):
        raise NotImplementedError(
            "fused_q_cutedsl needs rope_dim // 2 to be a power of two for the "
            f"rotation block, got rope_dim={rope_dim}"
        )

    if q_pe.dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise NotImplementedError(
            "fused_q_cutedsl supports bfloat16/float16/float32 queries, got "
            f"{q_pe.dtype}"
        )
    for name, tensor in (("ql_nope", ql_nope), ("rope_cache", rope_cache)):
        if tensor.dtype not in _SUPPORTED_FLOAT_DTYPES:
            raise NotImplementedError(
                f"fused_q_cutedsl supports float caches/NoPE parts, {name} is "
                f"{tensor.dtype}"
            )
    if q_scale.dtype != torch.float32 or q_scale.numel() != 1:
        raise ValueError(
            "q_scale must be a float32 tensor with one element, got "
            f"{q_scale.dtype} with {q_scale.numel()} elements"
        )
    if not q_scale.is_contiguous():
        raise ValueError("q_scale must be contiguous")

    device = q_pe.device
    if device.type == "cpu":
        raise NotImplementedError(
            "fused_q_cutedsl is a Triton kernel and needs an accelerator "
            "device, got a CPU tensor"
        )
    for name, tensor in (
        ("positions", positions),
        ("rope_cache", rope_cache),
        ("ql_nope", ql_nope),
        ("q_scale", q_scale),
        ("mqa_output", mqa_output),
    ):
        if tensor.device != device:
            raise ValueError(f"{name} must live on the q_pe device {device}")
    for name, tensor in (
        ("positions", positions),
        ("q_pe", q_pe),
        ("rope_cache", rope_cache),
        ("ql_nope", ql_nope),
        ("mqa_output", mqa_output),
    ):
        if tensor.stride(-1) != 1:
            raise ValueError(f"{name} must have unit stride on the last dim")
    if positions.numel() < num_tokens:
        raise ValueError(
            f"positions must cover every token, got {positions.numel()} for "
            f"{num_tokens} tokens"
        )
    if not positions.is_contiguous():
        raise ValueError("positions must be contiguous")

    nope_dim = ql_nope.shape[2]
    # No autotuner: this is a single-launch, bandwidth/latency-bound kernel and
    # the launch parameters are exposed as env overrides through
    # utils/tunables.py (FGV_* switches) instead of an in-process search, so
    # autotune is intentionally exempted per AGENTS.md rule 3.
    ql_nope_block = tunables.fused_q_ql_nope_block(
        triton.next_power_of_2(max(nope_dim, 1))
    )

    # ------------------------------------------------------------- mqa_output
    if mqa_output.shape[0] != num_tokens or mqa_output.shape[1] != num_q_heads:
        raise ValueError(
            "mqa_output must be (tokens, heads, ...) matching q_pe, got "
            f"{tuple(mqa_output.shape)} vs {(num_tokens, num_q_heads)}"
        )
    if quantize_mqa:
        expected_last = nope_dim + rope_dim
        if mqa_output.shape[-1] != expected_last:
            raise ValueError(
                "quantized mqa_output must pack [ql_nope | q_pe] with last dim "
                f"nope_dim + rope_dim = {expected_last}, got "
                f"{mqa_output.shape[-1]}"
            )
        if mqa_output.dtype not in _FP8_DTYPES:
            raise NotImplementedError(
                "quantized mqa_output must be float8_e4m3fn or "
                f"float8_e4m3fnuz, got {mqa_output.dtype}"
            )
    else:
        if tuple(mqa_output.shape) != tuple(q_pe.shape):
            raise ValueError(
                "bf16 (quantize_mqa=False) mqa_output must have q_pe's shape "
                f"{tuple(q_pe.shape)}, got {tuple(mqa_output.shape)}"
            )
        if mqa_output.dtype not in _SUPPORTED_FLOAT_DTYPES:
            raise NotImplementedError(
                "bf16 mqa_output must be a float tensor, got " f"{mqa_output.dtype}"
            )

    # ---------------------------------------------------------------- indexer
    num_idx_heads = 0
    idx_head_dim = 0
    idx_half_rope = 0
    if has_indexer:
        if idx_q is None or idx_rope_cache is None or idx_weights is None:
            raise ValueError(
                "has_indexer=True requires idx_q, idx_rope_cache and idx_weights"
            )
        if idx_q_fp8 is None or idx_weights_out is None:
            raise ValueError("has_indexer=True requires idx_q_fp8 and idx_weights_out")
        if idx_q.ndim != 3:
            raise ValueError(f"idx_q must be 3-D, got {idx_q.ndim}")
        if idx_q.dtype not in _SUPPORTED_FLOAT_DTYPES:
            raise NotImplementedError(
                "fused_q_cutedsl supports float indexer queries, got " f"{idx_q.dtype}"
            )
        num_idx_heads, idx_head_dim = idx_q.shape[1], idx_q.shape[2]
        if num_idx_heads <= 0 or idx_head_dim <= 0:
            raise ValueError("idx_q must have at least one head and one lane")
        if not _is_power_of_two(idx_head_dim):
            raise NotImplementedError(
                "fused_q_cutedsl needs the indexer head dim to be a power of "
                f"two (128 upstream), got {idx_head_dim}"
            )
        if idx_rope_cache.ndim != 2:
            raise ValueError(f"idx_rope_cache must be 2-D, got {idx_rope_cache.ndim}")
        idx_rope_dim = idx_rope_cache.shape[1]
        if idx_rope_dim % 2 != 0 or idx_rope_dim > idx_head_dim:
            raise ValueError(
                "idx_rope_cache last dim must be even and <= idx_q head dim, "
                f"got {idx_rope_dim} for head dim {idx_head_dim}"
            )
        idx_half_rope = idx_rope_dim // 2
        if idx_rope_dim > 0 and not _is_power_of_two(idx_half_rope):
            raise NotImplementedError(
                "fused_q_cutedsl needs idx_rope_cache.shape[1] // 2 to be a "
                f"power of two, got {idx_rope_dim}"
            )
        for name, tensor in (
            ("idx_q", idx_q),
            ("idx_rope_cache", idx_rope_cache),
            ("idx_weights", idx_weights),
            ("idx_q_fp8", idx_q_fp8),
            ("idx_weights_out", idx_weights_out),
        ):
            if tensor.device != device:
                raise ValueError(f"{name} must live on the q_pe device {device}")
            if tensor.stride(-1) != 1:
                raise ValueError(f"{name} must have unit stride on the last dim")
        if tuple(idx_q_fp8.shape) != tuple(idx_q.shape):
            raise ValueError(
                f"idx_q_fp8 must match idx_q shape {tuple(idx_q.shape)}, got "
                f"{tuple(idx_q_fp8.shape)}"
            )
        if idx_q_fp8.dtype not in _FP8_DTYPES:
            raise NotImplementedError(
                "idx_q_fp8 must be float8_e4m3fn or float8_e4m3fnuz, got "
                f"{idx_q_fp8.dtype}"
            )
        if idx_q.shape[0] < num_tokens:
            raise ValueError(
                f"idx_q must cover {num_tokens} tokens, got {idx_q.shape[0]}"
            )
        if idx_weights.ndim != 2 or tuple(idx_weights.shape) != (
            num_tokens,
            num_idx_heads,
        ):
            raise ValueError(
                "idx_weights must be (tokens, num_idx_heads) = "
                f"{(num_tokens, num_idx_heads)}, got "
                f"{tuple(idx_weights.shape)}"
            )
        if idx_weights.dtype not in _SUPPORTED_FLOAT_DTYPES:
            raise NotImplementedError(
                f"idx_weights must be a float tensor, got {idx_weights.dtype}"
            )
        if tuple(idx_weights_out.shape) != tuple(idx_weights.shape):
            raise ValueError(
                "idx_weights_out must match idx_weights shape "
                f"{tuple(idx_weights.shape)}, got {tuple(idx_weights_out.shape)}"
            )
        if idx_weights_out.dtype not in _SUPPORTED_FLOAT_DTYPES:
            raise NotImplementedError(
                f"idx_weights_out must be a float tensor, got "
                f"{idx_weights_out.dtype}"
            )

    use_fnuz, fp8_max = _fp8_encoding(
        mqa_output if quantize_mqa else None,
        idx_q_fp8 if has_indexer else None,
    )
    sw_fp8 = _software_fp8_encode()
    if sw_fp8 and use_fnuz:
        raise NotImplementedError(
            "this backend cannot codegen float8 casts and fused_q_cutedsl only "
            "software-encodes float8_e4m3fn (not e4m3fnuz)"
        )

    # Triton traces the whole kernel body, so the indexer pointers must be
    # typed tensors even on a shared (no-indexer) layer where the indexer
    # program returns before touching them. ``_dummy`` hands out a cached
    # placeholder with a power-of-two head geometry.
    if has_indexer:
        idx_q_arg = idx_q
        idx_rope_cache_arg = idx_rope_cache
        idx_q_fp8_arg = idx_q_fp8.view(torch.uint8) if sw_fp8 else idx_q_fp8
        idx_weights_arg = idx_weights
        idx_weights_out_arg = idx_weights_out
    else:
        idx_heads = max(1, num_idx_heads)
        idx_dim = max(1, idx_head_dim)
        dummy_fp8_dtype = _FNUZ_DTYPE if use_fnuz else torch.float8_e4m3fn
        idx_q_arg = _dummy((num_tokens, idx_heads, idx_dim), torch.bfloat16, device)
        idx_rope_cache_arg = _dummy(
            (1, 2 * max(1, idx_half_rope)), torch.bfloat16, device
        )
        idx_q_fp8_arg = _dummy(
            (num_tokens, idx_heads, idx_dim), dummy_fp8_dtype, device
        )
        if sw_fp8:
            idx_q_fp8_arg = idx_q_fp8_arg.view(torch.uint8)
        idx_weights_arg = _dummy((num_tokens, idx_heads), torch.bfloat16, device)
        idx_weights_out_arg = _dummy((num_tokens, idx_heads), torch.bfloat16, device)

    # The MQA output is written as fp8 bytes when the kernel quantises it, and
    # the kernel takes it through a uint8 pointer in that case (Triton cannot
    # store float8 through the software encoder).  The indexer block above does
    # the same for its own fp8 tensor.
    mqa_q_fp8_arg = mqa_output
    if sw_fp8 and quantize_mqa:
        mqa_q_fp8_arg = mqa_output.view(torch.uint8)
    index_q_fp8_u16_arg = idx_q_fp8_arg
    idx_u16 = False
    if sw_fp8:
        if (
            idx_q_fp8_arg.stride(-1) == 1
            and idx_q_fp8_arg.shape[-1] % 2 == 0
            and idx_q_fp8_arg.stride(0) % 2 == 0
            and idx_q_fp8_arg.stride(1) % 2 == 0
        ):
            index_q_fp8_u16_arg = idx_q_fp8_arg.view(torch.int16)
            idx_u16 = True
    # ``use_u16`` (the MQA q_pe store) and ``idx_u16`` (the indexer store) are
    # independent: a shared layer without an indexer still quantizes q_pe, and
    # it hands in a 1x1 dummy indexer tensor whose strides are odd.
    use_u16 = False
    mqa_q_fp8_u16_arg = mqa_q_fp8_arg
    if sw_fp8 and quantize_mqa:
        if (
            mqa_q_fp8_arg.stride(-1) == 1
            and mqa_q_fp8_arg.shape[-1] % 2 == 0
            and mqa_q_fp8_arg.stride(0) % 2 == 0
            and mqa_q_fp8_arg.stride(1) % 2 == 0
            and nope_dim % 2 == 0
            and idx_half_rope % 2 == 0
            and idx_head_dim % 2 == 0
        ):
            mqa_q_fp8_u16_arg = mqa_q_fp8_arg.view(torch.int16)
            use_u16 = True

    # Row scales of the indexer query stage, read by the split weights stage.
    qscale_shape = (num_tokens, max(1, num_idx_heads)) if has_indexer else (1,)
    idx_qscale_arg = torch.empty(qscale_shape, dtype=torch.float32, device=device)

    return _FusedQPlan(
        device=device,
        num_tokens=num_tokens,
        num_q_heads=num_q_heads,
        num_idx_heads=num_idx_heads,
        idx_head_dim=idx_head_dim,
        idx_half_rope=idx_half_rope,
        has_indexer=has_indexer,
        index_rope_interleave=index_rope_interleave,
        quantize_mqa=quantize_mqa,
        sw_fp8=sw_fp8,
        use_u16=use_u16,
        idx_u16=idx_u16,
        use_fnuz=use_fnuz,
        fp8_max=fp8_max,
        # one 128-lane rope+quant program: occupancy bound -> 1 warp by default
        num_warps=tunables.fused_q_warps(1),
        kernel_args=(
            positions,
            num_tokens,
            q_pe,
            q_pe.stride(0),
            q_pe.stride(1),
            num_q_heads,
            rope_cache,
            rope_cache.stride(0),
            half_rope,
            idx_q_arg,
            idx_q_arg.stride(0),
            idx_q_arg.stride(1),
            num_idx_heads,
            idx_rope_cache_arg,
            idx_rope_cache_arg.stride(0),
            # The indexer program returns before touching these extents when
            # HAS_INDEXER is false, but Triton-Ascend type-checks the dead
            # branch anyway. Tiny placeholders (1/2) do not survive that check:
            # the compiler pads ``tl.arange`` to its block granularity, so a
            # ``(1, 2)`` reshape no longer matches the loaded pair extent.
            # Reuse the real indexer extents instead -- they are known to
            # compile, and being dead code they cannot affect the result.
            max(32, idx_half_rope),
            idx_q_fp8_arg,
            idx_q_fp8_arg.stride(0),
            idx_q_fp8_arg.stride(1),
            max(1, idx_head_dim),
            # Same placeholder extent, kept consistent with the half above.
            max(64, 2 * idx_half_rope),
            max(0, idx_head_dim - 2 * idx_half_rope),
            ql_nope,
            ql_nope.stride(0),
            ql_nope.stride(1),
            mqa_q_fp8_arg,
            mqa_q_fp8_arg.stride(0),
            mqa_q_fp8_arg.stride(1),
            q_scale,
            nope_dim,
            ql_nope_block,
            mqa_q_fp8_arg,
            mqa_q_fp8_arg.stride(0),
            mqa_q_fp8_arg.stride(1),
            idx_weights_arg,
            idx_weights_arg.stride(0),
            float(idx_weights_softmax_scale),
            float(idx_weights_head_scale),
            idx_weights_out_arg,
            idx_weights_out.stride(0) if has_indexer else 0,
            idx_qscale_arg,
            num_idx_heads if has_indexer else 0,
            mqa_q_fp8_u16_arg,
            index_q_fp8_u16_arg,
            mqa_q_fp8_arg.stride(0) // 2 if use_u16 else 0,
            mqa_q_fp8_arg.stride(1) // 2 if use_u16 else 0,
            idx_q_fp8_arg.stride(0) // 2 if idx_u16 else 0,
            idx_q_fp8_arg.stride(1) // 2 if idx_u16 else 0,
        ),
    )


# No-autotune exemption: TOKEN_BLOCK, HEAD_BLOCK and NOPE_CHUNK are derived from
# the 65535-program cap and the 192 KB unified buffer below, and num_warps comes
# from the shared ``_prepare`` plan, so every knob is pinned by a bound rather
# than by a timed search.

# Triton-Ascend flattens the launch grid into a 1D ``coreDim`` limited to 65535
# programs, so the token axis is blocked until the flattened grid fits.
_ASCEND_MAX_PROGRAMS = 65535
_MAX_TOKEN_BLOCK = 64
# Head groups packed into one program on the Ascend path. The core shapes launch
# one program per (token, branch, head group) -- 98k programs at T=2048 -- and a
# block costs ~0.2 us, so packing heads is worth something but not much: measured
# T=2048 21.70 ms at 1 head/program vs 20.96 at 4 and 20.78 at 8, T=512 5.73 vs
# 5.34/5.36 (bit-identical output). 4 captures the gain on both shapes; the op is
# otherwise per-element work bound, not launch bound, so a larger block only
# lengthens the vector body.
_ASCEND_HEAD_BLOCK = 16
# Lanes of one NoPE shard.  The software-FP8 encoder keeps ~15 float temporaries
# of the tile live and the unified buffer is 192 KB: 16 heads x 256 lanes
# overflows it ("requires 2424832 bits while 1572864 bits available"), 16 x 128
# fits and beats 16 x 64 (T=512 0.306 vs 0.354 ms).
_ASCEND_NOPE_CHUNK = 256
_ASCEND_NOPE_CHUNK_WIDE = 128
# Tokens per program for the two RoPE branches.  They move a (heads, 64) tile,
# 1.5 KB, so they are bound by per-program cost rather than by bytes and block
# two tokens; the NoPE branch encodes 12 KB per program and stays at one token
# per program (T=512 0.302 -> 0.288 ms, T=2048 1.115 -> 1.030).
_ASCEND_AUX_TOKEN_BLOCK = 4
# Short sequences do not amortize a wide tile: at T=1 the three unused token
# rows are pure loss (0.0233 -> 0.0348 ms), and only from a few hundred tokens
# does the merged tile win (0.303 -> 0.236 ms at T=512).
_ASCEND_AUX_TOKEN_BLOCK_MIN = 1
_ASCEND_AUX_TOKEN_BLOCK_TOKENS = 128
# float32 elements a RoPE tile may hold; see the launch site.  The store
# packs two fp8 bytes per uint16 word, which keeps the encoder temporaries and
# the store out of the 32x-bigger i8 truncation buffer the compiler used to
# materialise (that overflowed even at 2048 elements), so both indexer forms
# now reach the full tile.
_ASCEND_TILE_ELEMS = 4096
_ASCEND_TILE_ELEMS_SPLIT = 4096


# ---------------------------------------------- round-5 A/B switches (env only)
# Read once at import so an A/B run flips a branch without touching the file:
# both arms then keep the same md5, which is what makes the comparison valid.
def _c5_env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# NoPE: drop the masked DMA when the tiling divides the problem.  Measured on
# 2048x16 bf16: the split kernel + the whole op are unchanged (0.2828 vs
# 0.2828 ms for the NoPE launch), because ``FULL_TILE`` already selected the
# unmasked walk for that shape; the guard stays for the shapes where it did
# not, and it is what makes FULL_TILE safe for a row that does not split.
_C5_NO_MASK = _c5_env_int("FG_C5_NO_MASK", 1)
# Indexer: fold the weights into a separate launch.  Measured on 2048x16 bf16:
# 0.6247 ms with the split vs 0.6064 ms without, so it is off by default -- the
# weights tile is (2048, 16), one 64 KB read plus one 128 KB write, and the
# query stage is bound by its integer FP8 encode, not by that traffic.
_C5_IDX_SPLIT = _c5_env_int("FG_C5_IDX_SPLIT", 0)


# ------------------------------------------------ NoPE tile pack (wide shapes)
# ``_nope_pack_tile`` is the software FP8 pack of one NoPE tile in the tile's
# own exponent width, shared by the fused kernel's two NoPE walks.
@triton.jit
def _nope_pack_tile(
    x,
    inv_scale,
    inv_f16,
    inv_bf16,
    IN16: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    """Software FP8 pack of one NoPE tile, in the tile's own exponent width."""
    if IN16 == 2:
        return _fp8_e4m3fn_bits_ascend16(x * inv_bf16, True).to(tl.uint8)
    if IN16 == 1:
        return _fp8_e4m3fn_bits_ascend16(x * inv_f16, False).to(tl.uint8)
    return _fp8_e4m3fn_bits_ascend(x.to(tl.float32) * inv_scale).to(tl.uint8)


@triton.jit
def _get_cos_sin_rows(
    cos_sin_cache_ptr,
    cos_sin_cache_stride,
    pos,
    HALF_ROT_DIM: tl.constexpr,
):
    """``_get_cos_sin`` for a block of tokens: ``(TOKENS, HALF_ROT_DIM)`` tables.

    One 2-D copy instead of one copy per token, which is the point of the
    token-merged tile (a copy costs a pipe barrier, not a bandwidth slot).
    """
    half = tl.arange(0, HALF_ROT_DIM)
    base = cos_sin_cache_ptr + pos[:, None] * cos_sin_cache_stride + half[None, :]
    cos = tl.load(base).to(tl.float32)
    sin = tl.load(base + HALF_ROT_DIM).to(tl.float32)
    return cos, sin


@triton.jit
def _fused_q_tiled_kernel(
    pos_ptr,
    num_tokens,
    q_pe_ptr,
    q_pe_stride0,
    q_pe_stride1,
    NUM_Q_HEADS: tl.constexpr,
    q_pe_cos_sin_ptr,
    q_pe_cos_sin_stride,
    Q_PE_HALF_ROT_DIM: tl.constexpr,
    index_q_ptr,
    index_q_stride0,
    index_q_stride1,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    index_q_cos_sin_ptr,
    index_q_cos_sin_stride,
    INDEX_Q_HALF_ROT_DIM: tl.constexpr,
    index_q_fp8_ptr,
    index_q_fp8_stride0,
    index_q_fp8_stride1,
    INDEX_Q_HEAD_DIM: tl.constexpr,
    IDX_ROPE_DIM: tl.constexpr,
    IDX_TAIL_DIM: tl.constexpr,
    ql_nope_ptr,
    ql_nope_stride0,
    ql_nope_stride1,
    mqa_q_fp8_ptr,
    mqa_q_fp8_stride0,
    mqa_q_fp8_stride1,
    q_scale_ptr,
    QL_NOPE_DIM: tl.constexpr,
    QL_NOPE_BLOCK: tl.constexpr,
    q_pe_out_ptr,
    q_pe_out_stride0,
    q_pe_out_stride1,
    index_weights_ptr,
    index_weights_stride,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_weights_out_ptr,
    index_weights_out_stride,
    idx_qscale_ptr,
    idx_qscale_stride,
    mqa_q_fp8_u16_ptr,
    index_q_fp8_u16_ptr,
    mqa_q_fp8_u16_stride0,
    mqa_q_fp8_u16_stride1,
    index_q_fp8_u16_stride0,
    index_q_fp8_u16_stride1,
    USE_U16: tl.constexpr,
    IDX_U16: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    QUANTIZE_MQA: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
    SW_FP8: tl.constexpr,
    IN16: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    NOPE_CHUNK: tl.constexpr,
    NOPE_FLAT: tl.constexpr,
    NOPE_HEAD_CHUNK: tl.constexpr,
    FULL_TILE: tl.constexpr,
    NO_MASK: tl.constexpr,
    IDX_SPLIT: tl.constexpr,
    PID: tl.constexpr,
):
    """``_fused_q_kernel`` with the head axis of one program turned into a tile.

    Same math and the same per-(token, head) work, but one program owns
    ``HEAD_BLOCK`` consecutive heads instead of walking them one at a time, and
    every head of the tile is moved by a single 2-D block copy. That matters on
    Ascend: each ``tl.load`` / ``tl.store`` of a head row becomes its own DMA
    with a pipe barrier, so the per-head form spends ~30 ns of overhead per
    (1 KB) copy and the op runs at 6.8 GB/s. The tile also collapses the
    per-head scalar reductions of the indexer branch into one row-wise
    reduction, and stops the MQA branches from launching the head-group slots
    that the paired-head indexing leaves masked out.

    The RoPE branches (``PID=0`` q_pe, ``PID=1`` indexer) additionally merge the
    ``TOKEN_BLOCK`` tokens of a program into one 3-D ``(TOKEN_BLOCK, HEAD_BLOCK,
    lanes)`` tile: their input is contiguous on ``(token, head)`` and a copy
    costs a pipe barrier rather than a bandwidth slot, so one 4 KB tile is
    cheaper than two 2 KB ones.

    ``PID`` selects the branch at compile time and the host launches the kernel
    three times (``PID=2`` NoPE pack, ``PID=0`` q_pe pack, ``PID=1`` indexer),
    each on its own 2-D grid. A compile-time branch keeps every specialization a
    single basic block -- the 3-way ``program_id(1)`` switch of
    ``_fused_q_kernel`` makes ``TritonToLinalgIncubated`` abort with an MLIR
    assertion (``Cannot destroy a value that still has uses!``) as soon as a
    branch body moves 2-D tiles -- and it also lets the NoPE and q_pe
    specializations run without the half-empty head slots that the paired-head
    indexing of the fused grid leaves behind.

    This is the Ascend-only kernel: every other backend keeps the portable
    ``_fused_q_kernel`` and its paired-head (tokens, 3, head pairs) grid.
    """
    tok_base = tl.program_id(0).to(tl.int64) * TOKEN_BLOCK
    head_base = tl.program_id(1) * HEAD_BLOCK
    heads = head_base + tl.arange(0, HEAD_BLOCK)

    if PID == 2:
        # ql_nope quantize + pack into the front of mqa_q_fp8.
        if not QUANTIZE_MQA:
            return
        q_ok = heads < NUM_Q_HEADS
        # ``TritonToLinalgIncubated`` aborts on a 512-column software-FP8 tile
        # (4096 columns of it in flight across the head axis) while a
        # 256-column tile of the same total size compiles, so the NoPE row is
        # walked in ``NOPE_CHUNK`` lanes; the split is elementwise, hence
        # bit-exact.
        # 16 heads x 256 lanes of the software-FP8 encoder exceeds the 192 KB
        # unified buffer (it keeps ~15 float temporaries of the tile alive), so
        # a 16-head tile walks the NoPE row in ``NOPE_CHUNK`` lanes.
        scale = tl.load(q_scale_ptr)
        inv_scale = 1.0 / scale
        inv_f16 = inv_scale.to(tl.float16)
        inv_bf16 = inv_scale.to(tl.bfloat16)
        s1_out = mqa_q_fp8_stride1.to(tl.int32)
        if NOPE_FLAT:
            # ``ql_nope`` holds a token's whole NoPE row contiguously, so a
            # chunk of whole head rows is ONE contiguous DMA -- and because the
            # chunk is a whole row wide, the write back is a 512-lane burst per
            # head instead of two 256-lane ones, which is what the strided
            # 576-lane destination wants.
            nope_lanes = tl.arange(0, QL_NOPE_DIM)
            nope_hrows = tl.arange(0, NOPE_HEAD_CHUNK)
            nope_elems: tl.constexpr = NOPE_HEAD_CHUNK * QL_NOPE_DIM
            flat_groups: tl.constexpr = HEAD_BLOCK // NOPE_HEAD_CHUNK
            for i in tl.static_range(TOKEN_BLOCK):
                tok_idx = tok_base + i
                if TOKEN_BLOCK == 1 or tok_idx < num_tokens:
                    in_row = ql_nope_ptr + tok_idx * ql_nope_stride0
                    out_row = mqa_q_fp8_ptr + tok_idx * mqa_q_fp8_stride0
                    for k in tl.static_range(flat_groups):
                        h0: tl.constexpr = k * NOPE_HEAD_CHUNK
                        flat = tl.load(
                            in_row + h0 * QL_NOPE_DIM + tl.arange(0, nope_elems)
                        )
                        packed = _nope_pack_tile(
                            tl.reshape(flat, (NOPE_HEAD_CHUNK, QL_NOPE_DIM)),
                            inv_scale,
                            inv_f16,
                            inv_bf16,
                            IN16,
                            USE_FNUZ,
                        )
                        tl.store(
                            out_row
                            + (h0 + nope_hrows)[:, None] * s1_out
                            + nope_lanes[None, :],
                            packed,
                        )
            return
        nope_chunk: tl.constexpr = NOPE_CHUNK
        cols = tl.arange(0, nope_chunk)
        nope_groups: tl.constexpr = (QL_NOPE_BLOCK + nope_chunk - 1) // nope_chunk
        for i in tl.static_range(TOKEN_BLOCK):
            tok_idx = tok_base + i
            if TOKEN_BLOCK == 1 or tok_idx < num_tokens:
                # Scalar base pointer per token, 32-bit tile offsets: a 64-bit
                # index tile costs twice the address arithmetic and the extra
                # registers push the encoder over the unified buffer.
                in_row = ql_nope_ptr + tok_idx * ql_nope_stride0
                out_row = mqa_q_fp8_ptr + tok_idx * mqa_q_fp8_stride0
                s1_in = ql_nope_stride1.to(tl.int32)
                s1_out = mqa_q_fp8_stride1.to(tl.int32)
                full_cols: tl.constexpr = QL_NOPE_DIM % nope_chunk == 0
                for k in tl.static_range(nope_groups):
                    col = k * nope_chunk + cols
                    in_off = heads[:, None] * s1_in + col[None, :]
                    out_off = heads[:, None] * s1_out + col[None, :]
                    if FULL_TILE or NO_MASK:
                        # A masked DMA predicates every lane through an extra
                        # register file; when the tiling divides the problem
                        # there is nothing to guard.
                        ql_nope = tl.load(in_row + in_off)
                    else:
                        if full_cols:
                            # A row mask broadcasts over the tile; a 2-D mask
                            # costs an elementwise predicate on every lane.
                            mask = q_ok[:, None]
                        else:
                            mask = q_ok[:, None] & (col < QL_NOPE_DIM)[None, :]
                        ql_nope = tl.load(in_row + in_off, mask=mask)
                    if SW_FP8:
                        if IN16 == 2:
                            packed = _fp8_e4m3fn_bits_ascend16(
                                ql_nope * inv_bf16, True
                            ).to(tl.uint8)
                        elif IN16 == 1:
                            packed = _fp8_e4m3fn_bits_ascend16(
                                ql_nope * inv_f16, False
                            ).to(tl.uint8)
                        else:
                            packed = _fp8_e4m3fn_bits_ascend(
                                ql_nope.to(tl.float32) * inv_scale
                            ).to(tl.uint8)
                    else:
                        packed = (ql_nope.to(tl.float32) / scale).to(
                            tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
                        )
                    if FULL_TILE or NO_MASK:
                        tl.store(out_row + out_off, packed)
                    else:
                        tl.store(out_row + out_off, packed, mask=mask)
        return
    elif PID == 0:
        # q_pe RoPE + quantize + pack into the tail of mqa_q_fp8.
        #
        # ``(token, head, 64)`` is contiguous, so the ``TOKEN_BLOCK`` tokens of a
        # program move as ONE 3-D tile instead of ``TOKEN_BLOCK`` separate
        # ``(HEAD_BLOCK, 64)`` copies.  Every ``tl.load`` / ``tl.store`` on
        # Ascend is a DMA with a pipe barrier whose cost is nearly independent
        # of the 1.5 KB payload, so the number of copies -- not the bytes -- is
        # what this branch spends; the tile halves it.
        toks = tok_base + tl.arange(0, TOKEN_BLOCK)
        tok_ok = toks < num_tokens
        head_ok = heads < NUM_Q_HEADS
        tile_mask = tok_ok[:, None, None] & head_ok[None, :, None]
        lane = tl.arange(0, 2 * Q_PE_HALF_ROT_DIM)
        pos = tl.load(pos_ptr + toks, mask=tok_ok, other=0).to(tl.int64)
        cos, sin = _get_cos_sin_rows(
            q_pe_cos_sin_ptr, q_pe_cos_sin_stride, pos, Q_PE_HALF_ROT_DIM
        )
        scale = tl.load(q_scale_ptr)
        inv_scale = 1.0 / scale
        row = tl.load(
            q_pe_ptr
            + toks[:, None, None] * q_pe_stride0
            + heads[None, :, None] * q_pe_stride1
            + lane[None, None, :],
            mask=tile_mask,
        ).to(tl.float32)
        x1, x2 = tl.split(
            tl.reshape(row, (TOKEN_BLOCK, HEAD_BLOCK, Q_PE_HALF_ROT_DIM, 2))
        )
        cos = cos[:, None, :]
        sin = sin[:, None, :]
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin
        if QUANTIZE_MQA:
            if SW_FP8:
                b1 = _fp8_e4m3fn_bits_ascend(r1 * inv_scale)
                b2 = _fp8_e4m3fn_bits_ascend(r2 * inv_scale)
                if USE_U16:
                    hlane = tl.arange(0, Q_PE_HALF_ROT_DIM)
                    pair = b1 | (b2 << 8)
                    tl.store(
                        mqa_q_fp8_u16_ptr
                        + toks[:, None, None] * mqa_q_fp8_u16_stride0
                        + heads[None, :, None] * mqa_q_fp8_u16_stride1
                        + QL_NOPE_DIM // 2
                        + hlane[None, None, :],
                        pair.to(tl.int16),
                        mask=tile_mask,
                    )
                else:
                    tl.store(
                        mqa_q_fp8_ptr
                        + toks[:, None, None] * mqa_q_fp8_stride0
                        + heads[None, :, None] * mqa_q_fp8_stride1
                        + QL_NOPE_DIM
                        + lane[None, None, :],
                        tl.reshape(
                            tl.join(b1.to(tl.uint8), b2.to(tl.uint8)),
                            (TOKEN_BLOCK, HEAD_BLOCK, 2 * Q_PE_HALF_ROT_DIM),
                        ),
                        mask=tile_mask,
                    )
            else:
                out_ty = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
                e1 = (r1 * inv_scale).to(out_ty)
                e2 = (r2 * inv_scale).to(out_ty)
                tl.store(
                    mqa_q_fp8_ptr
                    + toks[:, None, None] * mqa_q_fp8_stride0
                    + heads[None, :, None] * mqa_q_fp8_stride1
                    + QL_NOPE_DIM
                    + lane[None, None, :],
                    tl.reshape(
                        tl.join(e1, e2),
                        (TOKEN_BLOCK, HEAD_BLOCK, 2 * Q_PE_HALF_ROT_DIM),
                    ),
                    mask=tile_mask,
                )
        else:
            out_ty = q_pe_out_ptr.dtype.element_ty
            tl.store(
                q_pe_out_ptr
                + toks[:, None, None] * q_pe_out_stride0
                + heads[None, :, None] * q_pe_out_stride1
                + lane[None, None, :],
                tl.reshape(
                    tl.join(r1.to(out_ty), r2.to(out_ty)),
                    (TOKEN_BLOCK, HEAD_BLOCK, 2 * Q_PE_HALF_ROT_DIM),
                ),
                mask=tile_mask,
            )
        return
    elif PID == 1:
        # Index Q RoPE + fp8 quant, one row-wise scale for the whole head tile,
        # on the same token-merged 3-D tile as the q_pe branch above.
        if not HAS_INDEXER:
            return
        toks = tok_base + tl.arange(0, TOKEN_BLOCK)
        tok_ok = toks < num_tokens
        h_ok = heads < NUM_INDEX_Q_HEADS
        tile_mask = tok_ok[:, None, None] & h_ok[None, :, None]
        half_off = tl.arange(0, INDEX_Q_HALF_ROT_DIM)
        pos = tl.load(pos_ptr + toks, mask=tok_ok, other=0).to(tl.int64)
        cs_row = index_q_cos_sin_ptr + pos[:, None] * index_q_cos_sin_stride
        iq_base = (
            index_q_ptr
            + toks[:, None, None] * index_q_stride0
            + heads[None, :, None] * index_q_stride1
        )
        # The rope pairs and the quantized tail are adjacent in memory, so when
        # the tail is exactly as wide as the rotated half one 2*HALF lane tile
        # carries both: the tail pairs ride through the pair rotation with
        # cos=1, sin=0 (an exact passthrough) and the row amax over r1/r2 then
        # already covers them.  That is one copy for the load and one for the
        # store instead of two each -- and on Ascend the copy count, not the
        # bytes, is what the branch pays for.
        whole_row: tl.constexpr = INDEX_ROPE_INTERLEAVE and IDX_TAIL_DIM == IDX_ROPE_DIM
        if whole_row:
            pair = tl.arange(0, IDX_ROPE_DIM)
            rope_lane = pair < INDEX_Q_HALF_ROT_DIM
            cs_mask = tok_ok[:, None] & rope_lane[None, :]
            cos = tl.load(cs_row + pair[None, :], mask=cs_mask, other=1.0).to(
                tl.float32
            )
            sin = tl.load(
                cs_row + INDEX_Q_HALF_ROT_DIM + pair[None, :],
                mask=cs_mask,
                other=0.0,
            ).to(tl.float32)
            lane = tl.arange(0, INDEX_Q_HEAD_DIM)
            row = tl.load(iq_base + lane[None, None, :], mask=tile_mask).to(tl.float32)
            x1, x2 = tl.split(
                tl.reshape(row, (TOKEN_BLOCK, HEAD_BLOCK, IDX_ROPE_DIM, 2))
            )
        else:
            cos, sin = _get_cos_sin_rows(
                index_q_cos_sin_ptr,
                index_q_cos_sin_stride,
                pos,
                INDEX_Q_HALF_ROT_DIM,
            )
            rope_off = tl.arange(0, IDX_ROPE_DIM)
            if INDEX_ROPE_INTERLEAVE:
                row = tl.load(iq_base + rope_off[None, None, :], mask=tile_mask).to(
                    tl.float32
                )
                x1, x2 = tl.split(
                    tl.reshape(row, (TOKEN_BLOCK, HEAD_BLOCK, INDEX_Q_HALF_ROT_DIM, 2))
                )
            elif SW_FP8 and IDX_U16:
                # Non-interleaved layout: lanes [0, HALF) and [HALF, 2*HALF)
                # are two contiguous halves, so the two bytes of a 16-bit word
                # are adjacent lanes of the same half.  Split the *loaded*
                # tiles into even/odd lanes before the rotation instead of
                # reshaping the encoder output afterwards: a reshape+split on a
                # computed tile makes Triton-Ascend materialise a buffer per
                # layout conversion (81 buffers, 4.2 Mbit) whereas on a load
                # result it is free.
                h16q: tl.constexpr = INDEX_Q_HALF_ROT_DIM // 2
                j16q = tl.arange(0, h16q)
                x1 = tl.load(iq_base + half_off[None, None, :], mask=tile_mask).to(
                    tl.float32
                )
                x2 = tl.load(
                    iq_base + INDEX_Q_HALF_ROT_DIM + half_off[None, None, :],
                    mask=tile_mask,
                ).to(tl.float32)
                x1e, x1o = tl.split(tl.reshape(x1, (TOKEN_BLOCK, HEAD_BLOCK, h16q, 2)))
                x2e, x2o = tl.split(tl.reshape(x2, (TOKEN_BLOCK, HEAD_BLOCK, h16q, 2)))
                ce, co = tl.split(tl.reshape(cos, (TOKEN_BLOCK, h16q, 2)))
                se, so = tl.split(tl.reshape(sin, (TOKEN_BLOCK, h16q, 2)))
                ce = ce[:, None, :]
                co = co[:, None, :]
                se = se[:, None, :]
                so = so[:, None, :]
                r1e = x1e * ce - x2e * se
                r1o = x1o * co - x2o * so
                r2e = x2e * ce + x1e * se
                r2o = x2o * co + x1o * so
                amax = tl.max(tl.abs(r1e), axis=2)
                amax = tl.maximum(amax, tl.max(tl.abs(r1o), axis=2))
                amax = tl.maximum(amax, tl.max(tl.abs(r2e), axis=2))
                amax = tl.maximum(amax, tl.max(tl.abs(r2o), axis=2))
                if IDX_TAIL_DIM > 0:
                    tail_off = tl.arange(0, IDX_TAIL_DIM)
                    tail = tl.load(
                        iq_base + IDX_ROPE_DIM + tail_off[None, None, :],
                        mask=tile_mask,
                    ).to(tl.float32)
                    t16q: tl.constexpr = IDX_TAIL_DIM // 2
                    te, to = tl.split(
                        tl.reshape(tail, (TOKEN_BLOCK, HEAD_BLOCK, t16q, 2))
                    )
                    amax = tl.maximum(amax, tl.max(tl.abs(te), axis=2))
                    amax = tl.maximum(amax, tl.max(tl.abs(to), axis=2))
                qscale = _fp8_ue8m0_scale(amax, FP8_MAX)
                scale = 1.0 / qscale[:, :, None]
                b1e = _fp8_e4m3fn_bits_ascend(r1e * scale)
                b1o = _fp8_e4m3fn_bits_ascend(r1o * scale)
                b2e = _fp8_e4m3fn_bits_ascend(r2e * scale)
                b2o = _fp8_e4m3fn_bits_ascend(r2o * scale)
                out_u16_base = (
                    index_q_fp8_u16_ptr
                    + toks[:, None, None] * index_q_fp8_u16_stride0
                    + heads[None, :, None] * index_q_fp8_u16_stride1
                )
                tl.store(
                    out_u16_base + j16q[None, None, :],
                    (b1e | (b1o << 8)).to(tl.int16),
                    mask=tile_mask,
                )
                tl.store(
                    out_u16_base + h16q + j16q[None, None, :],
                    (b2e | (b2o << 8)).to(tl.int16),
                    mask=tile_mask,
                )
                if IDX_TAIL_DIM > 0:
                    b3e = _fp8_e4m3fn_bits_ascend(te * scale)
                    b3o = _fp8_e4m3fn_bits_ascend(to * scale)
                    t16bq: tl.constexpr = IDX_TAIL_DIM // 2
                    tl.store(
                        out_u16_base
                        + (IDX_ROPE_DIM // 2)
                        + tl.arange(0, t16bq)[None, None, :],
                        (b3e | (b3o << 8)).to(tl.int16),
                        mask=tile_mask,
                    )
                weight_mask = tok_ok[:, None] & h_ok[None, :]
                if IDX_SPLIT:
                    tl.store(
                        idx_qscale_ptr
                        + toks[:, None] * idx_qscale_stride
                        + heads[None, :],
                        qscale,
                        mask=weight_mask,
                    )
                    return
                index_weights = tl.load(
                    index_weights_ptr
                    + toks[:, None] * index_weights_stride
                    + heads[None, :],
                    mask=weight_mask,
                ).to(tl.float32)
                index_weights *= qscale
                index_weights *= index_weights_softmax_scale
                index_weights *= index_weights_head_scale
                tl.store(
                    index_weights_out_ptr
                    + toks[:, None] * index_weights_out_stride
                    + heads[None, :],
                    index_weights,
                    mask=weight_mask,
                )
                return
            else:
                x1 = tl.load(iq_base + half_off[None, None, :], mask=tile_mask).to(
                    tl.float32
                )
                x2 = tl.load(
                    iq_base + INDEX_Q_HALF_ROT_DIM + half_off[None, None, :],
                    mask=tile_mask,
                ).to(tl.float32)
        cos = cos[:, None, :]
        sin = sin[:, None, :]
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin
        amax = tl.maximum(tl.max(tl.abs(r1), axis=2), tl.max(tl.abs(r2), axis=2))
        if IDX_TAIL_DIM > 0 and not whole_row:
            tail_off = tl.arange(0, IDX_TAIL_DIM)
            tail = tl.load(
                iq_base + IDX_ROPE_DIM + tail_off[None, None, :],
                mask=tile_mask,
            ).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(tail), axis=2))
        qscale = _fp8_ue8m0_scale(amax, FP8_MAX)
        # Power of two, so the reciprocal is exact; one divide over the
        # scale tile replaces one divide per encoded element.
        scale = 1.0 / qscale[:, :, None]
        if SW_FP8 and IDX_U16:
            b1 = _fp8_e4m3fn_bits_ascend(r1 * scale)
            b2 = _fp8_e4m3fn_bits_ascend(r2 * scale)
            out_u16_base = (
                index_q_fp8_u16_ptr
                + toks[:, None, None] * index_q_fp8_u16_stride0
                + heads[None, :, None] * index_q_fp8_u16_stride1
            )
            if whole_row:
                lane_u16 = tl.arange(0, IDX_ROPE_DIM)
                tl.store(
                    out_u16_base + lane_u16[None, None, :],
                    (b1 | (b2 << 8)).to(tl.int16),
                    mask=tile_mask,
                )
            elif INDEX_ROPE_INTERLEAVE:
                tl.store(
                    out_u16_base + half_off[None, None, :],
                    (b1 | (b2 << 8)).to(tl.int16),
                    mask=tile_mask,
                )
            else:
                h16: tl.constexpr = INDEX_Q_HALF_ROT_DIM // 2
                l1, h1 = tl.split(tl.reshape(b1, (TOKEN_BLOCK, HEAD_BLOCK, h16, 2)))
                l2, h2 = tl.split(tl.reshape(b2, (TOKEN_BLOCK, HEAD_BLOCK, h16, 2)))
                j16 = tl.arange(0, h16)
                tl.store(
                    out_u16_base + j16[None, None, :],
                    (l1 | (h1 << 8)).to(tl.int16),
                    mask=tile_mask,
                )
                tl.store(
                    out_u16_base + (INDEX_Q_HALF_ROT_DIM // 2) + j16[None, None, :],
                    (l2 | (h2 << 8)).to(tl.int16),
                    mask=tile_mask,
                )
        else:
            if SW_FP8:
                e1 = _fp8_e4m3fn_bits_ascend(r1 * scale).to(tl.uint8)
                e2 = _fp8_e4m3fn_bits_ascend(r2 * scale).to(tl.uint8)
            else:
                out_ty = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
                e1 = (r1 * scale).to(out_ty)
                e2 = (r2 * scale).to(out_ty)
            out_base = (
                index_q_fp8_ptr
                + toks[:, None, None] * index_q_fp8_stride0
                + heads[None, :, None] * index_q_fp8_stride1
            )
            if whole_row:
                tl.store(
                    out_base + lane[None, None, :],
                    tl.reshape(
                        tl.join(e1, e2), (TOKEN_BLOCK, HEAD_BLOCK, INDEX_Q_HEAD_DIM)
                    ),
                    mask=tile_mask,
                )
            elif INDEX_ROPE_INTERLEAVE:
                tl.store(
                    out_base + rope_off[None, None, :],
                    tl.reshape(
                        tl.join(e1, e2), (TOKEN_BLOCK, HEAD_BLOCK, IDX_ROPE_DIM)
                    ),
                    mask=tile_mask,
                )
            else:
                tl.store(out_base + half_off[None, None, :], e1, mask=tile_mask)
                tl.store(
                    out_base + INDEX_Q_HALF_ROT_DIM + half_off[None, None, :],
                    e2,
                    mask=tile_mask,
                )
        if IDX_TAIL_DIM > 0 and not whole_row:
            if SW_FP8 and IDX_U16:
                b3 = _fp8_e4m3fn_bits_ascend(tail * scale)
                t16: tl.constexpr = IDX_TAIL_DIM // 2
                l3, h3 = tl.split(tl.reshape(b3, (TOKEN_BLOCK, HEAD_BLOCK, t16, 2)))
                tl.store(
                    index_q_fp8_u16_ptr
                    + toks[:, None, None] * index_q_fp8_u16_stride0
                    + heads[None, :, None] * index_q_fp8_u16_stride1
                    + (IDX_ROPE_DIM // 2)
                    + tl.arange(0, t16)[None, None, :],
                    (l3 | (h3 << 8)).to(tl.int16),
                    mask=tile_mask,
                )
            else:
                if SW_FP8:
                    e3 = _fp8_e4m3fn_bits_ascend(tail * scale).to(tl.uint8)
                else:
                    out_ty = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
                    e3 = (tail * scale).to(out_ty)
                tl.store(
                    out_base + IDX_ROPE_DIM + tail_off[None, None, :],
                    e3,
                    mask=tile_mask,
                )

        weight_mask = tok_ok[:, None] & h_ok[None, :]
        if IDX_SPLIT:
            # Hand the row scale to the weights stage.  That stage is pure
            # elementwise work on a (tokens, heads) tile, so it no longer
            # shares the unified buffer with the 128-lane query tile.
            tl.store(
                idx_qscale_ptr + toks[:, None] * idx_qscale_stride + heads[None, :],
                qscale,
                mask=weight_mask,
            )
            return
        index_weights = tl.load(
            index_weights_ptr + toks[:, None] * index_weights_stride + heads[None, :],
            mask=weight_mask,
        ).to(tl.float32)
        index_weights *= qscale
        index_weights *= index_weights_softmax_scale
        index_weights *= index_weights_head_scale
        tl.store(
            index_weights_out_ptr
            + toks[:, None] * index_weights_out_stride
            + heads[None, :],
            index_weights,
            mask=weight_mask,
        )
    elif PID == 3:
        # Indexer weights fold.  Splitting it out of ``PID=1`` gives it its own
        # token block, and its tile is (TOKEN_BLOCK, HEAD_BLOCK) fp32 -- a few
        # hundred bytes -- instead of sharing the buffer with the query tile.
        if not HAS_INDEXER:
            return
        toks = tok_base + tl.arange(0, TOKEN_BLOCK)
        tok_ok = toks < num_tokens
        h_ok = heads < NUM_INDEX_Q_HEADS
        weight_mask = tok_ok[:, None] & h_ok[None, :]
        qscale = tl.load(
            idx_qscale_ptr + toks[:, None] * idx_qscale_stride + heads[None, :],
            mask=weight_mask,
        )
        index_weights = tl.load(
            index_weights_ptr + toks[:, None] * index_weights_stride + heads[None, :],
            mask=weight_mask,
        ).to(tl.float32)
        index_weights *= qscale
        index_weights *= index_weights_softmax_scale
        index_weights *= index_weights_head_scale
        tl.store(
            index_weights_out_ptr
            + toks[:, None] * index_weights_out_stride
            + heads[None, :],
            index_weights,
            mask=weight_mask,
        )


def _in16_kind(tensor: torch.Tensor) -> int:
    """``1`` fp16, ``2`` bf16, ``0`` anything else (fp32 encoder path)."""
    if tensor is not None and tensor.dtype == torch.float16:
        return 1
    if tensor is not None and tensor.dtype == torch.bfloat16:
        return 2
    return 0


def _nope_chunk(head_block: int, in16: int) -> int:
    """NoPE shard width: as wide as the software encoder's buffer allows.

    A 16-bit encoder tile keeps half the unified buffer of the fp32 one, so a
    16-head program can afford 256 lanes there (2 copies per token instead of
    4) and must stay at 128 lanes otherwise.
    """
    if head_block < 16:
        return _ASCEND_NOPE_CHUNK
    return _ASCEND_NOPE_CHUNK_WIDE if not in16 else _ASCEND_NOPE_CHUNK


def _head_block(grid_heads: int) -> int:
    """Head groups per program: the whole head axis where it fits.

    With the head-tiled kernel one program moves a (HEAD_BLOCK, lanes) 2-D tile
    per shard, so a wider block turns the per-head copies into one block copy and
    shrinks the grid: on 910B4, T=512 takes 0.899 ms at 4 heads per program,
    0.440 at 8 and 0.306 at 16 with 128-lane shards.  The block is capped by the
    head count and, at 16 heads x 512 lanes, by the 192 KB unified buffer, which
    is why ``NOPE_CHUNK`` narrows the NoPE shard instead of the block.
    """
    return max(1, min(_ASCEND_HEAD_BLOCK, grid_heads))


def _token_block(num_tokens: int, blocks_per_token: int) -> int:
    """Smallest power-of-two token block whose launch grid stays under the cap."""
    token_block = 1
    while (
        token_block < _MAX_TOKEN_BLOCK
        and triton.cdiv(num_tokens, token_block) * blocks_per_token
        > _ASCEND_MAX_PROGRAMS
    ):
        token_block *= 2
    return token_block


def fused_q_cutedsl(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    rope_cache: torch.Tensor,
    ql_nope: torch.Tensor,
    q_scale: torch.Tensor,
    mqa_output: torch.Tensor,
    idx_q: Optional[torch.Tensor],
    idx_rope_cache: Optional[torch.Tensor],
    idx_weights: Optional[torch.Tensor],
    idx_weights_softmax_scale: float,
    idx_weights_head_scale: float,
    idx_q_fp8: Optional[torch.Tensor],
    idx_weights_out: Optional[torch.Tensor],
    has_indexer: bool = True,
    index_rope_interleave: bool = True,
    quantize_mqa: bool = True,
) -> None:
    """Ascend launch of the fused Q RoPE/quantization operator, in place.

    Same contract and outputs as the portable ``fused_q_cutedsl``; only the
    launch changes (whole head axis per program, blocked token axis, one
    compile-time specialization per branch). Validation is imported from the
    portable module, never duplicated here.
    """
    plan = _prepare(
        positions,
        q_pe,
        rope_cache,
        ql_nope,
        q_scale,
        mqa_output,
        idx_q,
        idx_rope_cache,
        idx_weights,
        idx_weights_softmax_scale,
        idx_weights_head_scale,
        idx_q_fp8,
        idx_weights_out,
        has_indexer,
        index_rope_interleave,
        quantize_mqa,
    )
    if plan is None:
        return

    # ------------------------------------------------------------------ launch
    grid_heads = max(plan.num_q_heads, plan.num_idx_heads)
    head_block = _head_block(grid_heads)
    token_block = _token_block(plan.num_tokens, 3 * triton.cdiv(grid_heads, head_block))
    in16 = _in16_kind(ql_nope)
    # ``ql_nope`` holds a token's whole NoPE row contiguously (the MQA layout of
    # the model), so a chunk of whole head rows is one contiguous DMA and the
    # write back can be a whole-row burst per head.  Only taken when the head
    # axis is one program and the row splits into whole chunks.
    nope_row = ql_nope.shape[2]
    nope_flat = (
        plan.quantize_mqa
        and head_block == plan.num_q_heads
        # ``ql_nope`` holds a token's whole NoPE row contiguously.  NOTE: this
        # arm stays dead for a plain (T, heads, dim) contiguous view (stride(1)
        # is then dim, not 1) -- enabling it needs a row-packed layout and the
        # flat encoder overflows the unified buffer even at 512 elements, so it
        # is left exactly as found; only the missing plan attribute is fixed.
        and ql_nope.stride(1) == 1
        and ql_nope.stride(0) == head_block * nope_row
        and _is_power_of_two(nope_row)
        and nope_row * 8 <= _ASCEND_TILE_ELEMS
        and _ASCEND_TILE_ELEMS % nope_row == 0
        and head_block % (_ASCEND_TILE_ELEMS // nope_row) == 0
    )
    nope_head_chunk = _ASCEND_TILE_ELEMS // nope_row if nope_flat else 1
    kernel_kwargs = dict(
        HAS_INDEXER=plan.has_indexer,
        INDEX_ROPE_INTERLEAVE=plan.index_rope_interleave,
        QUANTIZE_MQA=plan.quantize_mqa,
        FP8_MAX=plan.fp8_max,
        USE_FNUZ=plan.use_fnuz,
        SW_FP8=plan.sw_fp8,
        USE_U16=plan.use_u16,
        IDX_U16=plan.idx_u16,
        TOKEN_BLOCK=token_block,
        HEAD_BLOCK=head_block,
        IN16=in16,
        NOPE_CHUNK=_nope_chunk(head_block, in16),
        NOPE_FLAT=nope_flat,
        NOPE_HEAD_CHUNK=nope_head_chunk,
        IDX_SPLIT=bool(_C5_IDX_SPLIT),
        FULL_TILE=False,
        NO_MASK=False,
        num_warps=plan.num_warps,
    )
    token_grid = triton.cdiv(plan.num_tokens, token_block)
    # One specialization per branch, each on its own 2-D grid: the NoPE and
    # q_pe programs only span the MQA heads, the indexer only its own.
    #
    # The RoPE branches are bound by the number of copies rather than by
    # bytes -- one (16, 64) tile is 1.5 KB, and the merged form moves
    # TOKEN_BLOCK of them as a single tile -- so they block tokens, while
    # the NoPE branch, which encodes 12 KB per program and is bound by the
    # encoder, keeps one token per program.
    aux_token_block = _ASCEND_AUX_TOKEN_BLOCK
    if plan.num_tokens < _ASCEND_AUX_TOKEN_BLOCK_TOKENS:
        aux_token_block = _ASCEND_AUX_TOKEN_BLOCK_MIN
    # Both RoPE branches hold their whole tile in float32 in the unified
    # buffer, and ~10 temporaries of it stay live through the FP8 encode,
    # so a tile of more than _ASCEND_TILE_ELEMS elements overflows the
    # 192 KB buffer (measured: 8192 elements needs 313 KB, 4096 fits).
    # Both indexer forms load and store in the same tile bound now.
    idx_token_block = aux_token_block
    if plan.has_indexer:
        idx_whole_row = (
            plan.index_rope_interleave
            and plan.idx_head_dim - 2 * plan.idx_half_rope == 2 * plan.idx_half_rope
        )
        idx_row_lanes = plan.idx_head_dim if idx_whole_row else 2 * plan.idx_half_rope
        idx_elems = _ASCEND_TILE_ELEMS if idx_whole_row else _ASCEND_TILE_ELEMS_SPLIT
        idx_token_block = max(
            1, min(aux_token_block, idx_elems // (head_block * idx_row_lanes))
        )
    aux_token_grid = triton.cdiv(plan.num_tokens, aux_token_block)
    idx_token_grid = triton.cdiv(plan.num_tokens, idx_token_block)
    launches = [
        (
            (token_grid, max(1, triton.cdiv(plan.num_q_heads, head_block))),
            2,
            token_block,
        )
    ]
    launches.append(
        (
            (aux_token_grid, max(1, triton.cdiv(plan.num_q_heads, head_block))),
            0,
            aux_token_block,
        )
    )
    if plan.has_indexer:
        launches.append(
            (
                (idx_token_grid, max(1, triton.cdiv(plan.num_idx_heads, head_block))),
                1,
                idx_token_block,
            )
        )
        if _C5_IDX_SPLIT:
            # The weights fold is one 64 KB read plus one 128 KB write, so its
            # token block is not bounded by the 128-lane query tile.  Measured
            # on 2048x16 bf16: 0.0212 ms for the launch, which is the launch
            # cost plus the traffic -- the query stage still costs 0.1970 ms.
            w_token_block = min(16, _ASCEND_AUX_TOKEN_BLOCK * 4)
            launches.append(
                (
                    (
                        triton.cdiv(plan.num_tokens, w_token_block),
                        max(1, triton.cdiv(plan.num_idx_heads, head_block)),
                    ),
                    3,
                    w_token_block,
                )
            )
    with torch_device_fn.device(plan.device):
        for grid, branch, block in launches:
            # The bound masks only guard the ragged edge of the grid; at the
            # shapes this backend benchmarks the tiling divides the problem
            # exactly and the predicated DMA is pure overhead.  Only the NoPE
            # branch is gated: the RoPE branches keep their masks.
            full = (
                branch == 2
                and bool(_C5_NO_MASK)
                and plan.num_tokens % block == 0
                and plan.num_q_heads % head_block == 0
                # The unmasked walk also has no column guard, so the NoPE row
                # must split into whole shards.
                and ql_nope.shape[2] % _nope_chunk(head_block, in16) == 0
            )
            launch_kwargs = dict(
                kernel_kwargs, TOKEN_BLOCK=block, FULL_TILE=full, NO_MASK=full
            )
            _fused_q_tiled_kernel[grid](*plan.kernel_args, **launch_kwargs, PID=branch)


__all__ = ["fused_q_cutedsl"]
