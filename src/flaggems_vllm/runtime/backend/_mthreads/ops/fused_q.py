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

"""MUSA specialization of the vLLM fused_q operator."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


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
        num_warps=1,
    )
    return index_q_fp8, index_weights_out, mqa_q


@triton.jit
def _head_first(token, head, N: tl.constexpr):
    slot = head * N + token
    return slot // 32, slot % 32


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
):
    token = tl.program_id(0).to(tl.int64)
    if INTERLEAVE_W2:
        task = tl.program_id(1)
        part = (task & 2) >> 1
        head = (task.to(tl.uint32) // 4).to(tl.int32) * 2 + (task & 1)
    elif COMPACT_GRID:
        groups: tl.constexpr = H // 2
        task = tl.program_id(1)
        part = tl.where(task < groups, 0, 1)
        head = tl.where(task < groups, task, task - groups)
        if not MERGED_MQA:
            index_end: tl.constexpr = groups + 32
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
            token, head = _head_first(token.to(tl.int32), head, N)
            token = token.to(tl.int64)
        if 2 * head >= H:
            return
        if MERGED_MQA:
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
        pos = tl.load(pos_ptr + token)
        cols = tl.arange(0, 128)
        base = (token * 32 + head) * 128
        value = tl.load(index_q_ptr + base + cols).to(tl.float32)
        in_rope = cols < 64
        sign = tl.where(cols < 32, -1.0, 1.0)
        cache = index_q_cos_sin_ptr + pos * 64 + cols % 32
        cos = tl.load(cache, mask=in_rope, other=1.0).to(tl.float32)
        sin = tl.load(cache + 32, mask=in_rope, other=0.0).to(tl.float32)
        if MASKED_PARTNER:
            partner = tl.load(index_q_ptr + base + (cols ^ 32), mask=in_rope, other=0)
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
    merged = use_fixed and dtype == torch.bfloat16 and h == 64 and n >= 384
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
        _n1_h16_kernel[(1, 48)](*operands, num_warps=1)
        return index_out, weights_out, mqa

    interleave_w2 = merged and n == 384
    # Keep the measured reciprocal policy for small H=64 workloads.
    bf16_short_reciprocal = dtype == torch.bfloat16 and h == 64 and n in (24, 96)
    compact = not bf16_short_reciprocal and (n, h) in _SMALL_COMPACT[dtype]
    if interleave_w2:
        grid = (n, 64)
    elif merged:
        grid = (n, 2, 32)
    elif compact:
        grid = (n, h + 32)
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
        num_warps=1,
    )
    return index_out, weights_out, mqa


__all__ = ["fused_q"]
