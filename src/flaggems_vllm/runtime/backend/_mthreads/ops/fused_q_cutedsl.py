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
"""Standalone Triton implementation of the fused Q-side RoPE + FP8
quantization for MThreads (MUSA / MTT S5000).

MUSA needs its own copy because the platform's standard stack is FlagTree
0.7.0 / Triton 3.6.0 and the launch geometry is chosen for that backend: one
program per (token, branch, head pair) with the plain per-head 128-wide
vector, i.e. no device-specific tiling.  FP8 output goes through the same
bit-exact software e4m3fn encoder as the rest of this backend (the backend's
fp8 staging tiles are 256 lanes wide) because the platform has no native fp8
cast, and there is no cuTe-DSL runtime here, so
``is_fused_q_cutedsl_supported`` stays as the vLLM-facing gate and always
answers ``False``; callers take this Triton path.

vLLM counterpart: ``vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl``.
vLLM carries two implementations of the same fused operator: the portable
Triton ``vllm.models.deepseek_v32.common.kernels.fused_q`` and the
cuTe-DSL-only ``fused_q_cutedsl`` selected on sm100 by
``is_fused_q_cutedsl_supported``. This module ports the *Triton* semantics
behind the cuTe public signature, so a caller keeps a single call site while
the kernel stays portable (any accelerator Triton targets, any sm_xx).

One launch fuses three independent pieces of per-token work:

* ``pid == 0`` -- MQA query RoPE: rotate ``q_pe`` (interleaved pairs) with the
  per-position cos/sin cache and write it into the *tail* of ``mqa_output``.
  With ``quantize_mqa`` the rotated values are divided by the scalar
  ``q_scale`` and stored as FP8; without it they are stored unquantized in
  ``mqa_output``'s dtype (bf16 query path -- ``ql_nope`` is then consumed
  as-is, unpacked).
* ``pid == 2`` -- MQA query NoPE pack: ``ql_nope / q_scale`` stored as FP8 in
  the *front* of ``mqa_output`` (skipped entirely when not ``quantize_mqa``).
* ``pid == 1`` -- indexer query RoPE + FP8 quantize + weight folding. The
  rotated ``idx_q`` is never materialized: RoPE happens in registers, the
  whole 128-wide head is quantized with a *per-(token, head)* ue8m0
  (power-of-two) scale, and that scale is folded into the indexer weights
  together with both caller scales, because an FP8 Q tensor has no companion
  scale tensor downstream.

Paths and the exact tensors each one writes:

============================  ============  ==================================
``quantize_mqa`` / indexer    writes        ``mqa_output`` layout
============================  ============  ==================================
``True`` / ``has_indexer``    all three     ``(T, H, nope_dim + rope_dim)``,
                                            FP8, ``[ql_nope | q_pe]``
``True`` / no indexer         ``mqa_output`` same as above; idx_* are ``None``
``False`` / ``has_indexer``   mqa + idx     ``(T, H, rope_dim)``, bf16: only the
                                            RoPE'd ``q_pe``
``False`` / no indexer        ``mqa_output`` ``(T, H, rope_dim)``, bf16
============================  ============  ==================================

No torch compute operator is used on the production path: host code reads
metadata (``shape`` / ``stride`` / ``dtype`` / ``device``) and launches the
kernel; every element of ``mqa_output`` / ``idx_q_fp8`` / ``idx_weights_out``
comes from Triton.
"""

from functools import lru_cache
from typing import NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import tunables
from flaggems_vllm.utils.fp8_encode import fp8_e4m3fn_bits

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
def _get_cos_sin(
    cos_sin_cache_ptr,
    cos_sin_cache_stride,
    pos,
    HALF_ROT_DIM: tl.constexpr,
):
    block = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, HALF_ROT_DIM), HALF_ROT_DIM), HALF_ROT_DIM
    )
    cos = tl.load(cos_sin_cache_ptr + pos * cos_sin_cache_stride + block)
    cos = cos.to(tl.float32)
    sin = tl.load(cos_sin_cache_ptr + pos * cos_sin_cache_stride + block + HALF_ROT_DIM)
    sin = sin.to(tl.float32)
    return cos, sin


@triton.jit
def _fp8_ue8m0_scale(amax, FP8_MAX: tl.constexpr):
    """The ue8m0 (power-of-two) scale that maps ``amax`` onto the FP8 range."""
    # ``/`` and not ``tl.div_rn``: the platform compiler (flagtree 0.7.0)
    # lowers ``div_rn`` through a ``TritonToLinalgIncubated`` pattern that
    # builds a ``TypeRange`` with null types and aborts the pass ("attempting
    # to construct a TypeRange with null types"), which breaks every
    # software-FP8 kernel on a cold cache.  ``/`` on fp32 is IEEE
    # round-to-nearest -- the same result as ``div_rn`` -- and lowers through
    # plain ``arith.divf``; the fp8 bitwise tests confirm the two are identical
    # here.
    scale = tl.maximum(amax, 1e-4) / FP8_MAX
    return tl.math.exp2(tl.math.ceil(tl.math.log2(scale)))


@triton.jit
def _fp8_ue8m0_quantize(vals, FP8_MAX: tl.constexpr):
    """Quantize float32 values to FP8 E4M3 with a ue8m0 (power-of-2) scale.

    Returns (fp8_vals, scale) so the caller can store them or reuse the scale.
    """
    vals = vals.to(tl.float32)
    scale = _fp8_ue8m0_scale(tl.max(tl.abs(vals)), FP8_MAX)
    return vals / scale, scale


@triton.jit
def _fused_q_kernel(
    pos_ptr,
    num_tokens,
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
    IDX_ROPE_DIM: tl.constexpr,
    IDX_TAIL_DIM: tl.constexpr,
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
    SW_FP8: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    tok_base = tl.program_id(0).to(tl.int64) * TOKEN_BLOCK
    pid = tl.program_id(1)
    head_base = tl.program_id(2) * HEAD_BLOCK

    if pid == 2:
        # ql_nope quantize + pack into the front of mqa_q_fp8. On the bf16
        # query path ql_nope is consumed as-is (no pack), so skip entirely.
        if not QUANTIZE_MQA:
            return
        if 2 * head_base >= NUM_Q_HEADS:
            return

        for i in tl.static_range(TOKEN_BLOCK):
            tok_idx = tok_base + i
            if TOKEN_BLOCK == 1 or tok_idx < num_tokens:
                scale = tl.load(q_scale_ptr)
                for hb in tl.static_range(HEAD_BLOCK):
                    head_idx = head_base + hb
                    for local_head in range(2):
                        q_head_idx = head_idx * 2 + local_head
                        if q_head_idx < NUM_Q_HEADS:
                            ql_nope_off = tl.max_contiguous(
                                tl.multiple_of(
                                    tl.arange(0, QL_NOPE_BLOCK), QL_NOPE_BLOCK
                                ),
                                QL_NOPE_BLOCK,
                            )
                            ql_nope_mask = ql_nope_off < QL_NOPE_DIM
                            ql_nope = tl.load(
                                ql_nope_ptr
                                + tok_idx * ql_nope_stride0
                                + q_head_idx * ql_nope_stride1
                                + ql_nope_off,
                                mask=ql_nope_mask,
                            ).to(tl.float32)
                            if SW_FP8:
                                ql_nope_fp8 = fp8_e4m3fn_bits(ql_nope / scale).to(
                                    tl.uint8
                                )
                            else:
                                ql_nope_fp8 = (ql_nope / scale).to(
                                    tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
                                )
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
        if 2 * head_base >= NUM_Q_HEADS:
            return

        for i in tl.static_range(TOKEN_BLOCK):
            tok_idx = tok_base + i
            if TOKEN_BLOCK == 1 or tok_idx < num_tokens:
                # int64 position keeps the cache address away from int32 overflow.
                pos = tl.load(pos_ptr + tok_idx).to(tl.int64)
                cos, sin = _get_cos_sin(
                    q_pe_cos_sin_ptr,
                    q_pe_cos_sin_stride,
                    pos,
                    Q_PE_HALF_ROT_DIM,
                )

                scale = tl.load(q_scale_ptr)
                for hb in tl.static_range(HEAD_BLOCK):
                    head_idx = head_base + hb
                    for local_head in range(2):
                        q_head_idx = head_idx * 2 + local_head
                        if q_head_idx < NUM_Q_HEADS:
                            # Load the interleaved (x1, x2) pairs as one contiguous
                            # row and de-interleave in registers: flagtree 0.7.0
                            # mis-lowers the two stride-2 loads below in the
                            # software-FP8 specialization -- the odd lane reads as
                            # 0, so the tail lost its sin term. The split/join form
                            # is bit-identical on a contiguous access pattern and
                            # is what pid 1 already does.
                            row_off = tl.arange(0, 2 * Q_PE_HALF_ROT_DIM)
                            row = tl.load(
                                q_pe_ptr
                                + tok_idx * q_pe_stride0
                                + q_head_idx * q_pe_stride1
                                + row_off,
                            ).to(tl.float32)
                            x1, x2 = tl.split(tl.reshape(row, (Q_PE_HALF_ROT_DIM, 2)))
                            r1 = x1 * cos - x2 * sin
                            r2 = x2 * cos + x1 * sin
                            if QUANTIZE_MQA:
                                e1 = (
                                    fp8_e4m3fn_bits(r1 / scale).to(tl.uint8)
                                    if SW_FP8
                                    else (r1 / scale).to(
                                        tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
                                    )
                                )
                                e2 = (
                                    fp8_e4m3fn_bits(r2 / scale).to(tl.uint8)
                                    if SW_FP8
                                    else (r2 / scale).to(
                                        tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
                                    )
                                )
                                # One contiguous store: the two stride-2 uint8
                                # stores below are mis-lowered by the platform
                                # compiler in this specialization as well.
                                tl.store(
                                    mqa_q_fp8_ptr
                                    + tok_idx * mqa_q_fp8_stride0
                                    + q_head_idx * mqa_q_fp8_stride1
                                    + QL_NOPE_DIM
                                    + row_off,
                                    tl.reshape(
                                        tl.join(e1, e2), (2 * Q_PE_HALF_ROT_DIM,)
                                    ),
                                )
                            else:
                                # bf16 query: write the RoPE'd q_pe unquantized.
                                out_ty = q_pe_out_ptr.dtype.element_ty
                                q_pe_dst = (
                                    q_pe_out_ptr
                                    + tok_idx * q_pe_out_stride0
                                    + q_head_idx * q_pe_out_stride1
                                )
                                # One contiguous store as well: two stride-2
                                # bf16 stores are mis-lowered the same way.
                                tl.store(
                                    q_pe_dst + row_off,
                                    tl.reshape(
                                        tl.join(r1.to(out_ty), r2.to(out_ty)),
                                        (2 * Q_PE_HALF_ROT_DIM,),
                                    ),
                                )
        return
    elif pid == 1:
        # Index Q RoPE + fp8 quant, all in registers. The roped bf16 index_q is
        # never consumed (only the fp8 below is), so we avoid an in-place
        # store-then-reload round-trip.
        #
        # Every access here is contiguous. The earlier form built the rotation
        # partner, the cos/sin row and the store offset with permuted offset
        # vectors (``i ^ 1``, ``i % HALF``, ``i // 2``); the platform compiler
        # lowers such gathers to per-element scalar loads, and branch 1 cost
        # 16.91 ms of the op's 19.97 ms at T=2048 -- four times the device time
        # of branch 2 while touching a quarter of its bytes. So the pair is now
        # de-interleaved in registers (the same split/join form branch 0 uses)
        # and the cos/sin row is read as two contiguous half rows.
        if not HAS_INDEXER:
            return
        if head_base >= NUM_INDEX_Q_HEADS:
            return

        for i in tl.static_range(TOKEN_BLOCK):
            tok_idx = tok_base + i
            if TOKEN_BLOCK == 1 or tok_idx < num_tokens:
                # pos and the cos/sin row depend on the token only.
                pos = tl.load(pos_ptr + tok_idx).to(tl.int64)
                half_off = tl.arange(0, INDEX_Q_HALF_ROT_DIM)
                rope_off = tl.arange(0, IDX_ROPE_DIM)
                cs_base = index_q_cos_sin_ptr + pos * index_q_cos_sin_stride
                cos = tl.load(cs_base + half_off).to(tl.float32)
                sin = tl.load(cs_base + INDEX_Q_HALF_ROT_DIM + half_off).to(tl.float32)
                for hb in tl.static_range(HEAD_BLOCK):
                    head_idx = head_base + hb
                    if head_idx < NUM_INDEX_Q_HEADS:
                        iq_base = (
                            index_q_ptr
                            + tok_idx * index_q_stride0
                            + head_idx * index_q_stride1
                        )
                        if INDEX_ROPE_INTERLEAVE:
                            # (x1, x2) pairs -> the two halves in registers.
                            row = tl.load(iq_base + rope_off).to(tl.float32)
                            x1, x2 = tl.split(
                                tl.reshape(row, (INDEX_Q_HALF_ROT_DIM, 2))
                            )
                        else:
                            # NeoX: the partner is the other contiguous half.
                            x1 = tl.load(iq_base + half_off).to(tl.float32)
                            x2 = tl.load(iq_base + INDEX_Q_HALF_ROT_DIM + half_off).to(
                                tl.float32
                            )
                        r1 = x1 * cos - x2 * sin
                        r2 = x2 * cos + x1 * sin
                        amax = tl.maximum(tl.max(tl.abs(r1)), tl.max(tl.abs(r2)))
                        if IDX_TAIL_DIM > 0:
                            # Lanes past the rotated part are only quantized.
                            tail_off = tl.arange(0, IDX_TAIL_DIM)
                            tail = tl.load(iq_base + IDX_ROPE_DIM + tail_off).to(
                                tl.float32
                            )
                            amax = tl.maximum(amax, tl.max(tl.abs(tail)))
                        index_q_scale = _fp8_ue8m0_scale(amax, FP8_MAX)
                        if SW_FP8:
                            e1 = fp8_e4m3fn_bits(r1 / index_q_scale).to(tl.uint8)
                            e2 = fp8_e4m3fn_bits(r2 / index_q_scale).to(tl.uint8)
                        else:
                            out_ty = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
                            e1 = (r1 / index_q_scale).to(out_ty)
                            e2 = (r2 / index_q_scale).to(out_ty)
                        out_base = (
                            index_q_fp8_ptr
                            + tok_idx * index_q_fp8_stride0
                            + head_idx * index_q_fp8_stride1
                        )
                        if INDEX_ROPE_INTERLEAVE:
                            tl.store(
                                out_base + rope_off,
                                tl.reshape(tl.join(e1, e2), (IDX_ROPE_DIM,)),
                            )
                        else:
                            tl.store(out_base + half_off, e1)
                            tl.store(out_base + INDEX_Q_HALF_ROT_DIM + half_off, e2)
                        if IDX_TAIL_DIM > 0:
                            if SW_FP8:
                                e3 = fp8_e4m3fn_bits(tail / index_q_scale).to(tl.uint8)
                            else:
                                out_ty = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
                                e3 = (tail / index_q_scale).to(out_ty)
                            tl.store(out_base + IDX_ROPE_DIM + tail_off, e3)

                        # Index weights update
                        index_weights = tl.load(
                            index_weights_ptr
                            + tok_idx * index_weights_stride
                            + head_idx
                        )
                        index_weights = index_weights.to(tl.float32)
                        index_weights *= index_q_scale
                        index_weights *= index_weights_softmax_scale
                        index_weights *= index_weights_head_scale
                        tl.store(
                            index_weights_out_ptr
                            + tok_idx * index_weights_out_stride
                            + head_idx,
                            index_weights,
                        )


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


def _cuda_device_capability(device: torch.device) -> Optional[Tuple[int, int]]:
    """``torch.cuda.get_device_capability`` that is total on non-CUDA hosts."""
    try:
        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_capability(device)
    except Exception:
        return None


def is_fused_q_cutedsl_supported(
    q_pe: torch.Tensor,
    index_q: Optional[torch.Tensor],
    ql_nope: torch.Tensor,
    *,
    has_indexer: bool,
    quantize_mqa: bool,
) -> bool:
    """vLLM's cuTe-DSL gate, kept for callers that must pick an implementation.

    This mirrors ``vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl.
    is_fused_q_cutedsl_supported`` exactly: sm100 (capability ``(10, 0)`` or
    newer), bf16 ``q_pe`` with 64 rope lanes, bf16 ``ql_nope`` with 512 lanes
    on the quantized path, ``q_pe`` heads a multiple of 4, and -- when the
    indexer is present -- bf16 ``index_q`` with 128 lanes and a head count
    that is a multiple of 16.

    Note that the *Triton* port in this module is not restricted to that
    envelope (it runs on any Triton backend and any capability); the predicate
    is only a drop-in replacement for the upstream gate, and is therefore
    deliberately kept out of ``__all__`` so it is never registered as an
    operator.

    Returns ``False`` on any host without CUDA.
    """
    capability = _cuda_device_capability(
        q_pe.device if isinstance(q_pe, torch.Tensor) else torch.device("cuda")
    )
    if capability is None or capability[0] < 10:
        return False
    if not (
        q_pe.dtype == torch.bfloat16
        and q_pe.shape[-1] == 64
        and (
            not quantize_mqa
            or (ql_nope.dtype == torch.bfloat16 and ql_nope.shape[-1] == 512)
        )
        # One warp per head group; a non-multiple would trip the kernel's own
        # assert instead of falling back to Triton.
        and q_pe.shape[1] % 4 == 0
    ):
        return False
    return not has_indexer or (
        index_q is not None
        and index_q.dtype == torch.bfloat16
        and index_q.shape[1] % 16 == 0
        and index_q.shape[-1] == 128
    )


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
    """Validate one call and resolve everything the launch needs.

    The operator contract -- the dtype gate, the ``has_indexer`` /
    ``quantize_mqa`` / ``index_rope_interleave`` semantics and the
    ``mqa_output`` / ``q_pe`` shape relation -- has exactly one implementation,
    here, so the checks cannot drift apart from the launch geometry.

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
            # HAS_INDEXER is false, but the compiler type-checks the dead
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
        ),
    )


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
    """Fused MQA-query and indexer-query RoPE/quantization, in place.

    Drop-in replacement for vLLM's cuTe ``fused_q_cutedsl``: the three outputs
    are caller-allocated and mutated, nothing is returned.

    Args:
        positions: ``(>= n_tokens,)`` int32/int64 positions into ``rope_cache``.
        q_pe: ``(n_tokens, num_q_heads, rope_dim)`` bf16 query rotary part.
            ``rope_dim`` must be even and equal to ``rope_cache.shape[1]``.
        rope_cache: ``(max_pos, rope_dim)`` packed ``[cos | sin]`` cache, half
            split at ``rope_dim // 2``; rotation pairs ``(2i, 2i + 1)``.
        ql_nope: ``(n_tokens, num_q_heads, nope_dim)`` query NoPE part, read
            only when ``quantize_mqa`` (it is consumed unpacked otherwise).
        q_scale: float32, one element. Divides both query halves before the
            FP8 cast on the quantized path.
        mqa_output: quantized path: ``(n_tokens, num_q_heads,
            nope_dim + rope_dim)`` FP8, written as ``[ql_nope | q_pe]``.
            bf16 path: ``(n_tokens, num_q_heads, rope_dim)`` float, receives
            the RoPE'd ``q_pe`` only.
        idx_q: ``(n_tokens, num_idx_heads, idx_head_dim)`` indexer query;
            ``idx_head_dim`` must be a power of two (128 upstream).
        idx_rope_cache: ``(max_pos, idx_rope_dim)`` packed ``[cos | sin]``
            cache for the indexer; ``idx_rope_dim // 2`` must be a power of
            two and ``idx_rope_dim <= idx_head_dim``. Lanes past the rotated
            prefix (including the whole head when ``idx_rope_dim == 0``) are
            passed through unrotated.
        idx_weights: ``(n_tokens, num_idx_heads)`` indexer weights, folded in
            place of a companion Q scale.
        idx_weights_softmax_scale: softmax scale multiplied into the weights.
        idx_weights_head_scale: head scale multiplied into the weights.
        idx_q_fp8: ``(n_tokens, num_idx_heads, idx_head_dim)`` FP8 output.
        idx_weights_out: same shape as ``idx_weights``; receives
            ``idx_weights * q_scale_ue8m0 * idx_weights_softmax_scale *
            idx_weights_head_scale``.
        has_indexer: when ``False`` the five ``idx_*`` tensors are ignored
            (``None`` upstream) and the indexer program exits immediately.
        index_rope_interleave: ``True`` rotates ``(2i, 2i + 1)`` pairs (GLM
            style); ``False`` uses NeoX pairs ``(i, i + rope_dim // 2)``
            (DeepSeek-V3.2 style).
        quantize_mqa: ``True`` writes the packed FP8 ``[ql_nope | q_pe]``;
            ``False`` writes only the RoPE'd ``q_pe`` in ``mqa_output``.

    Raises:
        ValueError: malformed shapes/strides/dtypes that a caller can fix.
        NotImplementedError: an FP8 flavour, head geometry or device this
            kernel does not implement (never a silent torch fallback).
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
    # One program per (token, branch, head pair), which is the geometry the
    # kernel indexes with: the branch id is the middle axis and each program
    # owns one token and one head pair. Fixed for MUSA -- there is no
    # device-specific override of this launch.
    grid = (
        plan.num_tokens,
        3,
        max((plan.num_q_heads + 1) // 2, plan.num_idx_heads),
    )
    kernel_kwargs = dict(
        HAS_INDEXER=plan.has_indexer,
        INDEX_ROPE_INTERLEAVE=plan.index_rope_interleave,
        QUANTIZE_MQA=plan.quantize_mqa,
        FP8_MAX=plan.fp8_max,
        USE_FNUZ=plan.use_fnuz,
        SW_FP8=plan.sw_fp8,
        TOKEN_BLOCK=1,
        HEAD_BLOCK=1,
        num_warps=plan.num_warps,
    )
    with torch_device_fn.device(plan.device):
        _fused_q_kernel[grid](*plan.kernel_args, **kernel_kwargs)


__all__ = ["fused_q_cutedsl"]
