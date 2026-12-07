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

"""Hygon fused_q with the existing vLLM public contract.

On gfx936, use the measured compact BF16 grids for H=16/32 and merge each
four-head MQA tile for N=1536/4096, H=64. The measured H=64 shapes also use
the short NoPE encoder. N=96, H=64 places the head group on grid axis zero.
N=96, H=32 uses the short encoder and merges four MQA heads per CTA.
The general path uses the original three-way grid. Supported BF16 shapes
can reuse caller-owned outputs through out= with one-warp launches.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

_FP8_DTYPE = torch.float8_e4m3fn
_USE_FNUZ = False
_FP8_MAX = 448.0
_DUMMY_CACHE: dict[tuple, torch.Tensor] = {}
SMALL_TOKENS = (1, 6, 24)
_HEAD_FIRST_SHAPE = (96, 64)
_MERGE4_BIAS_SHAPE = (96, 32)
_SMALL_PLANS = {
    (n, h): ((n, 3, 32), (n, 32, 128), (n, 32), (n, h, 576))
    for n in SMALL_TOKENS
    for h in (16, 32, 64)
}
_OUTPUT_PLANS = {
    **_SMALL_PLANS,
    _HEAD_FIRST_SHAPE: ((96, 3, 32), (96, 32, 128), (96, 32), (96, 64, 576)),
    _MERGE4_BIAS_SHAPE: ((96, 3, 32), (96, 32, 128), (96, 32), (96, 32, 576)),
}
_SLOT_INPUTS = (
    "positions",
    "q_pe",
    "q_pe_cos_sin_cache",
    "index_q",
    "index_q_cos_sin_cache",
    "ql_nope",
    "q_scale",
    "index_weights",
)


class _PreparedFusedQOut(NamedTuple):
    slot: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    tensors: tuple[torch.Tensor, ...]
    grid: tuple[int, ...]
    heads: int
    pe_strides: tuple[int, int]
    nope_strides: tuple[int, int]
    mqa_row_stride: int
    head_first: bool
    merge_mqa_rope: bool


def allocate_fused_q_slot(
    n: int, h: int, *, device: torch.device | str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Allocate one caller-owned slot for a supported BF16 FP8-output shape.

    Allocate once during setup and reuse the returned tuple after its consumers
    have read it. The default device is the current GPU. Unsupported shapes
    return None for the allocating path.
    """
    plan = _OUTPUT_PLANS.get((n, h))
    if plan is None:
        return None
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("fused_q output slots require a GPU device")
    _, index_shape, weight_shape, mqa_shape = plan
    return (
        torch.empty(index_shape, dtype=_FP8_DTYPE, device=device),
        torch.empty(weight_shape, dtype=torch.float32, device=device),
        torch.empty(mqa_shape, dtype=_FP8_DTYPE, device=device),
    )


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
def _encode_nope_e4m3fn(values):
    bits = values.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    sign = (bits >> 24) & 0x80
    rounded = magnitude + 0x7FFFF + ((magnitude >> 20) & 1)
    normal = tl.minimum((rounded >> 20) - 960, 126)
    # At 2**14, an FP32 ULP equals one E4M3FN subnormal step, 2**-9.
    biased = magnitude.to(tl.float32, bitcast=True) + 16384.0
    subnormal = biased.to(tl.uint32, bitcast=True) - 0x46800000
    code = tl.where(magnitude < 0x3C800000, subnormal, normal)
    # The gfx936 lowering saturates infinity and maps all NaNs to code 127.
    code = tl.where(magnitude > 0x7F800000, 127, code)
    return (sign | code).to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _fused_q_kernel(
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
    USE_PDL: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
    GROUPED_GRID: tl.constexpr,
    USE_NOPE_BIAS: tl.constexpr,
    NOPE_HEADS_PER_CTA: tl.constexpr,
    MERGE_MQA_ROPE: tl.constexpr,
    HEAD_FIRST: tl.constexpr = False,
):
    tok_idx = tl.program_id(2 if HEAD_FIRST else 0).to(tl.int64)
    if MERGE_MQA_ROPE:
        # The leading partitions cover Indexer. The last covers complete MQA heads.
        mqa_groups: tl.constexpr = NUM_Q_HEADS // NOPE_HEADS_PER_CTA
        partition = tl.program_id(1)
        tile = tl.program_id(2)
        is_mqa = partition == NUM_INDEX_Q_HEADS // mqa_groups
        pid = tl.where(is_mqa, 2, 1)
        head_idx = tl.where(is_mqa, tile, partition * mqa_groups + tile)
    elif GROUPED_GRID:
        q_groups: tl.constexpr = (NUM_Q_HEADS + 1) // 2
        index_end: tl.constexpr = q_groups + NUM_INDEX_Q_HEADS
        task = tl.program_id(1)
        pid = tl.where(task < q_groups, 0, tl.where(task < index_end, 1, 2))
        head_idx = tl.where(
            task < q_groups,
            task,
            tl.where(task < index_end, task - q_groups, task - index_end),
        )
    else:
        pid = tl.program_id(1)
        head_idx = tl.program_id(0 if HEAD_FIRST else 2)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv

    if pid != 1:
        rope_heads_per_cta: tl.constexpr = NOPE_HEADS_PER_CTA if MERGE_MQA_ROPE else 2
        if MERGE_MQA_ROPE:
            first_head = head_idx * NOPE_HEADS_PER_CTA
        else:
            if pid == 2 and not QUANTIZE_MQA:
                return
            first_head = head_idx * tl.where(pid == 2, NOPE_HEADS_PER_CTA, 2)
        if first_head >= NUM_Q_HEADS:
            return

        scale = tl.load(q_scale_ptr)
        if MERGE_MQA_ROPE or pid == 2:
            # Quantize NoPE into the front of each packed head.
            for local_head in range(NOPE_HEADS_PER_CTA):
                q_head_idx = first_head + local_head
                if q_head_idx < NUM_Q_HEADS:
                    ql_nope_off = tl.arange(0, QL_NOPE_BLOCK)
                    ql_nope_mask = ql_nope_off < QL_NOPE_DIM
                    ql_nope = tl.load(
                        ql_nope_ptr
                        + tok_idx * ql_nope_stride0
                        + q_head_idx * ql_nope_stride1
                        + ql_nope_off,
                        mask=ql_nope_mask,
                    ).to(tl.float32)
                    scaled = ql_nope / scale
                    if USE_NOPE_BIAS:
                        ql_nope_fp8 = _encode_nope_e4m3fn(scaled)
                    else:
                        ql_nope_fp8 = scaled.to(fp8_dtype)
                    tl.store(
                        mqa_q_fp8_ptr
                        + tok_idx * mqa_q_fp8_stride0
                        + q_head_idx * mqa_q_fp8_stride1
                        + ql_nope_off,
                        ql_nope_fp8,
                        mask=ql_nope_mask,
                    )
            if not MERGE_MQA_ROPE:
                return

        # Apply RoPE with one position and one cos/sin pair per CTA.
        pos = tl.load(pos_ptr + tok_idx)
        cos, sin = _get_cos_sin(
            q_pe_cos_sin_ptr,
            q_pe_cos_sin_stride,
            pos,
            Q_PE_HALF_ROT_DIM,
        )

        for local_head in range(rope_heads_per_cta):
            q_head_idx = first_head + local_head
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
    else:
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


def _validate_output_slot(out, shapes, device, inputs):
    if not isinstance(out, tuple) or len(out) != 3:
        raise ValueError("out must be a three-tensor tuple from allocate_fused_q_slot")
    for value, shape, dtype in zip(
        out, shapes, (_FP8_DTYPE, torch.float32, _FP8_DTYPE)
    ):
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != shape
            or value.dtype != dtype
            or value.device != device
            or not value.is_contiguous()
        ):
            raise ValueError(
                "out tensors must match the expected shape, dtype, device and layout"
            )

    # Require separate allocations. Views of the same storage can alias even
    # when their first element addresses differ.
    storage = {value.untyped_storage().data_ptr() for value in out}
    if len(storage) != len(out) or any(
        value.untyped_storage().data_ptr() in storage for value in inputs
    ):
        raise ValueError(
            "out buffers must have independent storage and cannot alias inputs"
        )


def _prepare_out(out, tensors):
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise ValueError("out requires all fused_q input tensors")
    positions, q_pe, pe_cache, index_q, index_cache, ql_nope, q_scale, weights = tensors
    device = q_pe.device
    if positions.ndim != 1 or q_pe.ndim != 3:
        raise ValueError("out requires rank-1 positions and rank-3 q_pe")
    n, h = positions.shape[0], q_pe.shape[1]
    plan = _OUTPUT_PLANS.get((n, h))
    if (
        plan is None
        or device.type != "cuda"
        or positions.dtype != torch.int64
        or q_pe.shape != (n, h, 64)
        or ql_nope.shape != (n, h, 512)
        or index_q.shape != plan[1]
        or weights.shape != plan[2]
        or weights.dtype != torch.float32
        or q_scale.dtype != torch.float32
        or q_scale.numel() != 1
        or pe_cache.ndim != 2
        or index_cache.ndim != 2
        or pe_cache.shape[-1] != 64
        or index_cache.shape[-1] != 64
        or q_pe.stride(-1) != 1
        or ql_nope.stride(-1) != 1
        or ql_nope.device != device
        or any(
            value.dtype != torch.bfloat16
            for value in (q_pe, ql_nope, index_q, pe_cache, index_cache)
        )
        or any(
            value.device != device or not value.is_contiguous()
            for value in (positions, pe_cache, index_q, index_cache, q_scale, weights)
        )
    ):
        raise ValueError("out requires a supported BF16 fused_q shape with FP8 outputs")

    _validate_output_slot(out, plan[1:], device, tensors)
    shape = (n, h)
    use_n96_schedule = False
    if shape in (_HEAD_FIRST_SHAPE, _MERGE4_BIAS_SHAPE) and not _USE_FNUZ:
        target = triton.runtime.driver.active.get_current_target()
        use_n96_schedule = target.backend == "hip" and target.arch == "gfx936"
    head_first = use_n96_schedule and shape == _HEAD_FIRST_SHAPE
    merge_mqa_rope = use_n96_schedule and shape == _MERGE4_BIAS_SHAPE
    if head_first:
        grid = (32, 3, n)
    elif merge_mqa_rope:
        grid = (n, 5, 8)
    else:
        grid = plan[0]
    return _PreparedFusedQOut(
        out,
        tensors,
        grid,
        h,
        q_pe.stride()[:2],
        ql_nope.stride()[:2],
        h * 576,
        head_first,
        merge_mqa_rope,
    )


def prepare_fused_q_out(out, inputs) -> _PreparedFusedQOut:
    """Validate the tensors and output slot, then cache the launch metadata.

    Prepare outside the hot path and pass the result as fused_q(..., out=...).
    Input contents and scalar weights can change between calls. Prepare again
    after replacing a tensor or changing an input or output tensor's shape,
    stride, or storage.
    """
    if (
        not inputs.get("has_indexer", True)
        or inputs.get("index_rope_interleave", False)
        or not inputs.get("quantize_mqa", True)
    ):
        raise ValueError("out requires a supported BF16 fused_q shape with FP8 outputs")
    return _prepare_out(out, tuple(inputs[name] for name in _SLOT_INPUTS))


def fused_q(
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
    # Allocate before calling. Prepare once for repeated calls with fixed tensors.
    out: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | _PreparedFusedQOut | None
    ) = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse the MQA-query and indexer-query RoPE/quantization.

    Returns ``(index_q_fp8, index_weights_out, mqa_q)``. When ``quantize_mqa``
    is True (FlashInfer sparse, fp8 query) ``mqa_q`` is a single fp8 tensor
    packing ``[ql_nope; q_pe]``. When False (FlashMLA sparse, bf16 query) it is
    the RoPE'd ``q_pe`` in bf16; the caller pairs it with ``ql_nope`` as the
    ``(ql_nope, q_pe)`` tuple the backend expects.

    For N in (1, 6, 24) and H in (16, 32, 64), or N=96 and H in (32, 64), the
    BF16 FP8-output path accepts a preallocated slot. Prepare it once when reusing
    the same input tensors and fixed storage and layout.

        q_pe = small_inputs["q_pe"]
        n, h = q_pe.shape[:2]
        slot = allocate_fused_q_slot(n, h, device=q_pe.device)
        prepared = prepare_fused_q_out(slot, small_inputs)
        outputs = fused_q(**small_inputs, out=prepared)

    Use fused_q(**small_inputs, out=slot) for full slot validation on each
    call. On one stream, submit the Indexer and MLA reads before the next
    write to the slot. Use independent slots for overlapping consumers.

    Omit out to allocate the outputs on each call or to use other shapes.

        outputs = fused_q(**inputs)
    """
    if out is not None:
        if not has_indexer or index_rope_interleave or not quantize_mqa:
            raise ValueError(
                "out requires a supported BF16 fused_q shape with FP8 outputs"
            )
        if isinstance(out, _PreparedFusedQOut):
            tensors = out.tensors
            if (
                positions is not tensors[0]
                or q_pe is not tensors[1]
                or q_pe_cos_sin_cache is not tensors[2]
                or index_q is not tensors[3]
                or index_q_cos_sin_cache is not tensors[4]
                or ql_nope is not tensors[5]
                or q_scale is not tensors[6]
                or index_weights is not tensors[7]
            ):
                raise ValueError(
                    "Prepared out belongs to a different fused_q input binding. "
                    "Call prepare_fused_q_out again."
                )
            prepared = out
        else:
            prepared = _prepare_out(
                out,
                (
                    positions,
                    q_pe,
                    q_pe_cos_sin_cache,
                    index_q,
                    index_q_cos_sin_cache,
                    ql_nope,
                    q_scale,
                    index_weights,
                ),
            )

        index_out, weights_out, mqa_out = prepared.slot
        pe_stride0, pe_stride1 = prepared.pe_strides
        nope_stride0, nope_stride1 = prepared.nope_strides
        _fused_q_kernel[prepared.grid](
            positions,
            q_pe,
            pe_stride0,
            pe_stride1,
            prepared.heads,
            q_pe_cos_sin_cache,
            64,
            32,
            index_q,
            4096,
            128,
            32,
            index_q_cos_sin_cache,
            64,
            32,
            index_out,
            4096,
            128,
            128,
            ql_nope,
            nope_stride0,
            nope_stride1,
            mqa_out,
            prepared.mqa_row_stride,
            576,
            q_scale,
            512,
            512,
            mqa_out,
            prepared.mqa_row_stride,
            576,
            index_weights,
            32,
            index_weights_softmax_scale,
            index_weights_head_scale,
            weights_out,
            32,
            HAS_INDEXER=True,
            INDEX_ROPE_INTERLEAVE=False,
            QUANTIZE_MQA=True,
            FP8_MAX=_FP8_MAX,
            USE_FNUZ=_USE_FNUZ,
            GROUPED_GRID=False,
            USE_NOPE_BIAS=prepared.head_first or prepared.merge_mqa_rope,
            NOPE_HEADS_PER_CTA=4 if prepared.merge_mqa_rope else 2,
            MERGE_MQA_ROPE=prepared.merge_mqa_rope,
            HEAD_FIRST=prepared.head_first,
            USE_PDL=False,
            num_warps=1,
        )
        return prepared.slot

    if q_pe.device.type != "cuda":
        raise NotImplementedError("fused_q requires a Hygon GPU")
    assert positions.ndim == 1
    assert positions.dtype == torch.int64
    assert q_pe.ndim == 3
    assert q_pe_cos_sin_cache.ndim == 2
    assert ql_nope.ndim == 3
    assert ql_nope.shape[:2] == q_pe.shape[:2]
    assert q_scale.dtype == torch.float32 and q_scale.numel() == 1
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

    head_first_shape = (num_tokens, num_q_heads) == _HEAD_FIRST_SHAPE
    merge4_bias_shape = (num_tokens, num_q_heads) == _MERGE4_BIAS_SHAPE
    measured_shape = (
        (num_tokens in (384, 1536, 4096) or head_first_shape or merge4_bias_shape)
        and num_q_heads in (16, 32, 64)
        and has_indexer
        and quantize_mqa
        and not index_rope_interleave
        and num_index_q_heads == 32
        and (ql_nope.shape[2], q_pe.shape[2], index_q_head_dim) == (512, 64, 128)
        and ql_nope.dtype == q_pe.dtype == index_q.dtype == torch.bfloat16
    )
    use_bw1000_policy = False
    if measured_shape:
        target = triton.runtime.driver.active.get_current_target()
        use_bw1000_policy = target.backend == "hip" and target.arch == "gfx936"
    grouped_grid = (
        use_bw1000_policy and num_q_heads in (16, 32) and not merge4_bias_shape
    )
    use_nope_bias = (
        use_bw1000_policy and (num_q_heads == 64 or merge4_bias_shape) and not _USE_FNUZ
    )
    head_first = use_nope_bias and head_first_shape
    merge_mqa_rope = use_nope_bias and (merge4_bias_shape or num_tokens in (1536, 4096))
    effective_nope_heads = 4 if merge_mqa_rope else 2
    if head_first:
        launch_grid = (grid_heads, 3, num_tokens)
    elif merge_mqa_rope:
        mqa_groups = num_q_heads // effective_nope_heads
        partitions = num_index_q_heads // mqa_groups + 1
        launch_grid = (num_tokens, partitions, mqa_groups)
    elif grouped_grid:
        launch_grid = (num_tokens, 2 * mqa_grid_heads + num_index_q_heads)
    else:
        launch_grid = (num_tokens, 3, grid_heads)
    _fused_q_kernel[launch_grid](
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
        GROUPED_GRID=grouped_grid,
        USE_NOPE_BIAS=use_nope_bias,
        NOPE_HEADS_PER_CTA=effective_nope_heads,
        MERGE_MQA_ROPE=merge_mqa_rope,
        HEAD_FIRST=head_first,
        USE_PDL=False,
        num_warps=1,
    )
    return index_q_fp8, index_weights_out, mqa_q
