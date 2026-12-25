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

"""Shared MThreads PH1 (MTT S5000) MUSA LLVM IR primitives and MLA helpers."""

import functools
import hashlib
import os
import tempfile
from pathlib import Path

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language import core as tl_core

from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    HEAD_DIM,
    HEADS,
    LN2,
    sink_factor,
    uniform_tile_part,
)
from flaggems_vllm.utils import libentry

MTHREADS_CAPABILITY = (3, 1)

NOPE_DIM_M1 = tl.constexpr(448)
ROPE_DIM = tl.constexpr(64)
KV_DATA_BYTES_M1 = tl.constexpr(576)
KV_SCALE_BYTES_M1 = tl.constexpr(8)

KV_TOKEN_BYTES_V32 = tl.constexpr(656)
SCALE_OFF_V32 = tl.constexpr(512)
ROPE_OFF_V32 = tl.constexpr(528)

FP32_EXPONENT_SHIFT = tl.constexpr(23)
EXPONENT_BITS = tl.constexpr(8)
EXPONENT_MASK = tl.constexpr(255)

TOKEN_TILE = tl.constexpr(64)
TOKEN_TILE_FP8 = tl.constexpr(128)
PIPELINE_HALVES = tl.constexpr(2)
HALF_DIM = tl.constexpr(256)
PV_TILE = tl.constexpr(128)
FIRST_HALF_DATA_BYTES = tl.constexpr(256)
SECOND_HALF_DATA_BYTES_M1 = tl.constexpr(192)

EXPONENTS_PER_WORD = tl.constexpr(4)
WORDS_PER_HALF = tl.constexpr(64)
DATA_COPY_ELEMENTS = tl.constexpr(4)
COPY16_BYTES = tl.constexpr(16)
COPY16_ELEMENTS = tl.constexpr(8)
PACKED_LANES_8 = tl.constexpr(32)
PACKED_LANES_16 = tl.constexpr(16)
SECOND_HALF_WORDS_M1 = tl.constexpr(48)
ROPE_LANES = tl.constexpr(8)

METADATA_STRIDE = tl.constexpr(8)
EMPTY_SCORE = tl.constexpr(-1.0e30)

ATTENTION_WARPS = 8
CONSUMER_WARPS = tl.constexpr(8)
PRODUCER_WARPS = tl.constexpr(4)
BOTH_CONSUMER_WARPS = tl.constexpr(16)
SCHEDULE_WARPS = 4

_BF16_VEC_OPTS = {
    "num_warps": ATTENTION_WARPS,
    "num_stages": 1,
    "exp2_native": True,
    "exp2_vector_width": 4,
    "fp32_vector_width": 4,
    "local_max_vector_width": 4,
    "canonicalize_lane_shuffles": True,
    "mp31_vector_arithmetic": True,
    # Scoped per-kernel after #1434 removed the process-wide env default.
    "enable_llc_opt": True,
}

_V32_FP8_OPTS = {
    "num_warps": 4,
    "num_stages": 1,
    "exp2_native": True,
    "exp2_vector_width": 4,
    "fp32_vector_width": 4,
    "fp8_downcast_burst4": True,
    "local_max_vector_width": 4,
    "canonicalize_lane_shuffles": True,
    "mp31_vector_arithmetic": True,
    "enable_backend_opt": False,
    "enable_llc_opt": False,
    "llc_options": (
        "-mtgpu-opt-level=2 -mtgpu-combine-instr-with-burst=0 "
        "-mtgpu-combine-fop-instr=1 -misched=mtgpu-max-ilp"
    ),
}


# ============================================================================
# Consolidated MUSA LLVM IR primitives linked via Triton extern_libs
# ============================================================================

_MUSA_IR = r"""
target triple = "musa"

declare <4 x half> @llvm.musa.e4m32f16.rn.bst4(<4 x i8>)
declare <4 x bfloat> @llvm.musa.mul.bhf.bst4.vv(<4 x half>, <4 x float>)
declare void @llvm.musa.lma.wait()
declare void @llvm.musa.loop.transparent.outermost()
declare void @llvm.musa.memcpy.g2s.robust.v4(ptr addrspace(3), ptr addrspace(1), i32, <4 x i32>, i32)
declare void @llvm.musa.memcpy.g2s.wait()
declare <4 x float> @llvm.musa.max.f.bst4.src02(<4 x float>, <4 x float>)
declare <2 x float> @llvm.musa.max.f.bst2.src02(<2 x float>, <2 x float>)
declare <2 x float> @llvm.musa.add.f.bst2.src01(<2 x float>, <2 x float>)
declare float @llvm.maxnum.f32(float, float)
declare <2 x float> @llvm.musa.exp2.f.bst2(<2 x float>)

define i32 @mla_lma_complete(i32 %token) alwaysinline nounwind {
  call void @llvm.musa.lma.wait()
  ret i32 %token
}

define i32 @mla_outer_loop(i32 %token) alwaysinline nounwind {
  call void @llvm.musa.loop.transparent.outermost()
  ret i32 %token
}

define i64 @mla_decode_four(i32 %bytes, float %scale) alwaysinline nounwind readnone {
  %v = bitcast i32 %bytes to <4 x i8>
  %h = call <4 x half> @llvm.musa.e4m32f16.rn.bst4(<4 x i8> %v)
  %s0 = insertelement <4 x float> poison, float %scale, i32 0
  %s = shufflevector <4 x float> %s0, <4 x float> poison, <4 x i32> zeroinitializer
  %b = call <4 x bfloat> @llvm.musa.mul.bhf.bst4.vv(<4 x half> %h, <4 x float> %s)
  %result = bitcast <4 x bfloat> %b to i64
  ret i64 %result
}

define i32 @mla_copy_complete(i32 %token) alwaysinline nounwind {
  call void @llvm.musa.memcpy.g2s.wait()
  ret i32 %token
}

define float @mla_max8(float %a0, float %a1, float %a2, float %a3,
                       float %a4, float %a5, float %a6, float %a7)
    alwaysinline nounwind readnone {
  %l0 = insertelement <4 x float> poison, float %a0, i32 0
  %l1 = insertelement <4 x float> %l0, float %a1, i32 1
  %l2 = insertelement <4 x float> %l1, float %a2, i32 2
  %l3 = insertelement <4 x float> %l2, float %a3, i32 3
  %r0 = insertelement <4 x float> poison, float %a4, i32 0
  %r1 = insertelement <4 x float> %r0, float %a5, i32 1
  %r2 = insertelement <4 x float> %r1, float %a6, i32 2
  %r3 = insertelement <4 x float> %r2, float %a7, i32 3
  %v = call <4 x float> @llvm.musa.max.f.bst4.src02(<4 x float> %l3, <4 x float> %r3)
  %lo = shufflevector <4 x float> %v, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %hi = shufflevector <4 x float> %v, <4 x float> poison, <2 x i32> <i32 2, i32 3>
  %p = call <2 x float> @llvm.musa.max.f.bst2.src02(<2 x float> %lo, <2 x float> %hi)
  %x = extractelement <2 x float> %p, i32 0
  %y = extractelement <2 x float> %p, i32 1
  %z = call float @llvm.maxnum.f32(float %x, float %y)
  ret float %z
}

define float @mla_sum8(float %a0, float %a1, float %a2, float %a3,
                       float %a4, float %a5, float %a6, float %a7)
    alwaysinline nounwind readnone {
  %l0 = insertelement <4 x float> poison, float %a0, i32 0
  %l1 = insertelement <4 x float> %l0, float %a1, i32 1
  %l2 = insertelement <4 x float> %l1, float %a2, i32 2
  %l3 = insertelement <4 x float> %l2, float %a3, i32 3
  %r0 = insertelement <4 x float> poison, float %a4, i32 0
  %r1 = insertelement <4 x float> %r0, float %a5, i32 1
  %r2 = insertelement <4 x float> %r1, float %a6, i32 2
  %r3 = insertelement <4 x float> %r2, float %a7, i32 3
  %v = fadd <4 x float> %l3, %r3
  %lo = shufflevector <4 x float> %v, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %hi = shufflevector <4 x float> %v, <4 x float> poison, <2 x i32> <i32 2, i32 3>
  %p = call <2 x float> @llvm.musa.add.f.bst2.src01(<2 x float> %lo, <2 x float> %hi)
  %x = extractelement <2 x float> %p, i32 0
  %y = extractelement <2 x float> %p, i32 1
  %z = fadd float %x, %y
  ret float %z
}

define i64 @mla_exp2_two(float %a, float %b) alwaysinline nounwind readnone {
  %v0 = insertelement <2 x float> poison, float %a, i32 0
  %v1 = insertelement <2 x float> %v0, float %b, i32 1
  %r = call <2 x float> @llvm.musa.exp2.f.bst2(<2 x float> %v1)
  %i = bitcast <2 x float> %r to i64
  ret i64 %i
}
""" + "".join(
    f"""
define i32 @mla_robust_copy_{w}(i32 %dst, i64 %src, i64 %base, i64 %size) alwaysinline nounwind {{
  %d = inttoptr i32 %dst to ptr addrspace(3)
  %s = inttoptr i64 %src to ptr addrspace(1)
  %b = bitcast i64 %base to <2 x i32>
  %z = bitcast i64 %size to <2 x i32>
  %desc = shufflevector <2 x i32> %b, <2 x i32> %z, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  call void @llvm.musa.memcpy.g2s.robust.v4(ptr addrspace(3) %d, ptr addrspace(1) %s,
                                           i32 {w}, <4 x i32> %desc, i32 0)
  ret i32 %dst
}}
"""
    for w in (8, 16)
)


@functools.lru_cache(maxsize=4)
def _materialize_ir(cache_dir: str) -> str:
    digest = hashlib.sha256(_MUSA_IR.encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"mla-musa-primitives-{digest}.ll"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False
        ) as tmp:
            tmp.write(_MUSA_IR)
        os.replace(tmp.name, path)
    return str(path)


def _extern_libs():
    cache_dir = os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton/cache"))
    return {"mla_musa": _materialize_ir(cache_dir)}


@tl_core.extern
def decode_four(raw_bytes, scale, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [raw_bytes, scale],
        {(tl.uint32, tl.float32): ("mla_decode_four", tl.uint64)},
        is_pure=True,
        _semantic=_semantic,
    )


@tl_core.extern
def lma_wait(token, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [token],
        {(tl.int32,): ("mla_lma_complete", tl.int32)},
        is_pure=False,
        _semantic=_semantic,
    )


@tl_core.extern
def outer_loop(token, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [token],
        {(tl.int32,): ("mla_outer_loop", tl.int32)},
        is_pure=False,
        _semantic=_semantic,
    )


@tl_core.extern
def copy_eight(dst, src, base, size, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [dst, src, base, size],
        {(tl.uint32, tl.uint64, tl.uint64, tl.uint64): ("mla_robust_copy_8", tl.int32)},
        is_pure=False,
        _semantic=_semantic,
    )


@tl_core.extern
def copy_sixteen(dst, src, base, size, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [dst, src, base, size],
        {
            (tl.uint32, tl.uint64, tl.uint64, tl.uint64): (
                "mla_robust_copy_16",
                tl.int32,
            )
        },
        is_pure=False,
        _semantic=_semantic,
    )


@tl_core.extern
def copy_wait(token, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [token],
        {(tl.int32,): ("mla_copy_complete", tl.int32)},
        is_pure=False,
        _semantic=_semantic,
    )


@tl_core.extern
def max8(a, b, c, d, e, f, g, h, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [a, b, c, d, e, f, g, h],
        {(tl.float32,) * 8: ("mla_max8", tl.float32)},
        is_pure=True,
        _semantic=_semantic,
    )


@tl_core.extern
def sum8(a, b, c, d, e, f, g, h, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [a, b, c, d, e, f, g, h],
        {(tl.float32,) * 8: ("mla_sum8", tl.float32)},
        is_pure=True,
        _semantic=_semantic,
    )


@tl_core.extern
def exp2_two(a, b, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [a, b],
        {(tl.float32, tl.float32): ("mla_exp2_two", tl.uint64)},
        is_pure=True,
        _semantic=_semantic,
    )


# ============================================================================
# Shared TLE layouts and helper routines
# ============================================================================

_C2 = tl.constexpr(tle.gpu.BlockEncoding([1, 8], [4, 8], [8, 1], [1, 0]))
_CQ2 = tl.constexpr(tle.gpu.BlockEncoding([1, 1], [4, 8], [8, 1], [1, 0]))
_CV4 = tl.constexpr(tle.gpu.BlockEncoding([1, 2], [4, 8], [8, 1], [1, 0]))
_PC = tl.constexpr(tle.gpu.BlockEncoding([1, 1], [4, 8], [4, 1], [1, 0]))
_SC4 = tl.constexpr(tle.gpu.BlockEncoding([4, 1], [32, 1], [1, 4], [0, 1]))
_SC4_COL = tl.constexpr(tle.gpu.SlicedEncoding(0, _SC4))


@tl_core.builtin
def _inline(fn, args, _semantic=None, _generator=None):
    """Inline nested JIT helpers inside isolated warp-specialized regions."""
    fn = tl_core._unwrap_if_constexpr(fn)
    args = tl_core._unwrap_if_constexpr(args)
    if isinstance(args, tl_core.tuple):
        args = tuple(args.values)
    return _generator.inline_JitFunction(fn, args, kwargs={})


@libentry()
@triton.jit
def _make_schedule(
    lengths,
    extra_lengths,
    metadata,
    split_prefix,
    batch,
    parts,
    TOPK: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    part = tl.program_id(0)
    request = tl.arange(0, BLOCK)
    length = tl.minimum(tl.load(lengths + request, request < batch, other=0), TOPK)
    tiles = (tl.maximum(length, 1) + TOKEN_TILE - 1) // TOKEN_TILE
    if HAS_EXTRA:
        extra_length = tl.minimum(
            tl.load(extra_lengths + request, request < batch, other=0), EXTRA_TOPK
        )
        tiles += (tl.maximum(extra_length, 0) + TOKEN_TILE - 1) // TOKEN_TILE
    tiles = tl.where(request < batch, tiles, 0)
    end = tl.cumsum(tiles, 0)
    start = end - tiles
    total = tl.sum(tiles, 0)
    payload = (total + parts - 1) // parts
    begin = part * payload
    limit = tl.minimum(begin + payload, total)
    first = tl.sum(((request < batch) & (end <= begin)).to(tl.int32), 0)
    last = tl.sum(((request < batch) & (end < limit)).to(tl.int32), 0)
    first_start = tl.sum(tl.where(request < first, tiles, 0), 0)
    last_start = tl.sum(tl.where(request < last, tiles, 0), 0)
    tl.store(metadata + part * METADATA_STRIDE, first)
    tl.store(metadata + part * METADATA_STRIDE + 1, begin - first_start)
    tl.store(metadata + part * METADATA_STRIDE + 2, last)
    tl.store(metadata + part * METADATA_STRIDE + 3, limit - last_start)
    tl.store(metadata + part * METADATA_STRIDE + 4, part - first_start // payload)
    if part == 0:
        splits = (end - 1) // payload - start // payload + 1
        splits = tl.where(request < batch, splits, 0)
        tl.store(split_prefix, 0)
        tl.store(split_prefix + request + 1, tl.cumsum(splits, 0), request < batch)


@libentry()
@triton.jit
def _combine_hg(
    partial,
    partial_lse,
    split_prefix,
    sink,
    out,
    lse,
    batch,
    parts,
    slots,
    TILES: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_UNIFORM: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Merge splits for multi-head-group calls (h_q = 64 * HEAD_GROUPS > 64)."""
    bhg = tl.program_id(0)
    b = bhg // HEAD_GROUPS
    hg = bhg % HEAD_GROUPS
    if IS_UNIFORM:
        total_tiles = batch * TILES
        p0 = uniform_tile_part(b * TILES, total_tiles, parts)
        p1 = uniform_tile_part((b + 1) * TILES - 1, total_tiles, parts)
        first = b + p0
        end = b + p1 + 1
    else:
        first = tl.load(split_prefix + b)
        end = tl.load(split_prefix + b + 1)
    if end - first <= 1:
        return
    h = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    rows = h[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    slot_base = hg * slots
    maximum = tl.full((GROUP,), float("-inf"), tl.float32)
    denominator = tl.zeros((GROUP,), tl.float32)
    result = tl.zeros((GROUP, HEAD_DIM), tl.float32)
    for split in range(first, end):
        idx = slot_base + split
        value = tl.load(partial_lse + idx * HEADS + h)
        new_max = tl.maximum(maximum, value)
        safe = tl.where(new_max == float("-inf"), 0.0, new_max)
        alpha = tl.exp2(maximum - safe)
        weight = tl.exp2(value - safe)
        piece = tl.load(partial + idx * HEADS * HEAD_DIM + rows).to(tl.float32)
        result = result * alpha[:, None] + piece * weight[:, None]
        denominator = denominator * alpha + weight
        maximum = new_max
    valid = denominator > 0
    natural = tl.where(valid, (tl.log2(denominator) + maximum) * LN2, float("inf"))
    factor = tl.where(valid, 1.0 / denominator, 0.0)
    if HAS_SINK:
        factor *= sink_factor(sink + hg * HEADS, h, natural)
    tl.store(
        out + bhg * HEADS * HEAD_DIM + rows,
        (result * factor[:, None]).to(tl.bfloat16),
    )
    tl.store(lse + bhg * HEADS + h, natural)


@triton.jit
def _unpack_bf16_quads(packed):
    pairs = tl.reshape(
        tl.join(packed.to(tl.uint32), (packed >> 32).to(tl.uint32)),
        (TOKEN_TILE, HALF_DIM // 2),
    )
    values = tl.reshape(
        tl.join(pairs.to(tl.uint16), (pairs >> 16).to(tl.uint16)),
        (TOKEN_TILE, HALF_DIM),
    )
    return tle.gpu.set_layout(values.to(tl.bfloat16, bitcast=True), _C2)


@triton.jit
def _load_m1_raw0(raw_buf, scales):
    pr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(256, 320) - 256)[:, None], (TOKEN_TILE, PACKED_LANES_8)
        ),
        _CQ2,
    )
    pc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(HEAD_DIM, 544) - HEAD_DIM)[None, :], (TOKEN_TILE, PACKED_LANES_8)
        ),
        _CQ2,
    )
    raw = tl.load(
        tle.gpu.local_ptr(raw_buf, (pr, pc * DATA_COPY_ELEMENTS)).to(
            tl.pointer_type(tl.uint64, 3)
        ),
        volatile=False,
    )
    r1 = tle.gpu.set_layout(tl.arange(320, 384) - 320, tle.gpu.SlicedEncoding(1, _CV4))
    sc_word = tl.load(
        tle.gpu.local_ptr(scales, (r1 * PIPELINE_HALVES,)), volatile=False
    )
    return raw, sc_word


@triton.jit
def _load_m1_raw1(raw_buf, raw_rope, scales):
    pr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(256, 320) - 256)[:, None], (TOKEN_TILE, PACKED_LANES_8)
        ),
        _CQ2,
    )
    pc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(HEAD_DIM, 544) - HEAD_DIM)[None, :], (TOKEN_TILE, PACKED_LANES_8)
        ),
        _CQ2,
    )
    raw = tl.load(
        tle.gpu.local_ptr(raw_buf, (pr, pc * DATA_COPY_ELEMENTS)).to(
            tl.pointer_type(tl.uint64, 3)
        ),
        volatile=False,
    )
    r1 = tle.gpu.set_layout(tl.arange(320, 384) - 320, tle.gpu.SlicedEncoding(1, _CV4))
    sc_word = tl.load(
        tle.gpu.local_ptr(scales, (r1 * PIPELINE_HALVES + 1,)), volatile=False
    )
    vr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(320, 384) - 320)[:, None], (TOKEN_TILE, WORDS_PER_HALF)
        ),
        _CV4,
    )
    vc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(544, 608) - 544)[None, :], (TOKEN_TILE, WORDS_PER_HALF)
        ),
        _CV4,
    )
    rcol = tl.where(vc >= SECOND_HALF_WORDS_M1, (vc - SECOND_HALF_WORDS_M1) * 4, 0)
    rope = tl.load(
        tle.gpu.local_ptr(raw_rope, (vr, rcol)).to(tl.pointer_type(tl.uint64, 3)),
        mask=vc >= SECOND_HALF_WORDS_M1,
        other=0,
        volatile=False,
    )
    return raw, rope, sc_word


@triton.jit
def _expand_m1_raw0(raw, sc_word):
    words = tle.gpu.set_layout(
        tl.reshape(
            tl.join(raw.to(tl.uint32), (raw >> 32).to(tl.uint32)),
            (TOKEN_TILE, WORDS_PER_HALF),
        ),
        _CV4,
    )
    vc = tle.gpu.set_layout(tl.arange(544, 608) - 544, tle.gpu.SlicedEncoding(0, _CV4))
    exp = (
        sc_word[:, None]
        >> (vc[None, :] // (WORDS_PER_HALF // EXPONENTS_PER_WORD) * EXPONENT_BITS)
    ) & EXPONENT_MASK
    scale_bits = tl.where(exp == 0, 0x00400000, exp << FP32_EXPONENT_SHIFT)
    packed = decode_four(words, scale_bits.to(tl.float32, bitcast=True))
    return _inline(_unpack_bf16_quads, (packed,))


@triton.jit
def _expand_m1_raw1(raw, rope, sc_word):
    words = tle.gpu.set_layout(
        tl.reshape(
            tl.join(raw.to(tl.uint32), (raw >> 32).to(tl.uint32)),
            (TOKEN_TILE, WORDS_PER_HALF),
        ),
        _CV4,
    )
    vc = tle.gpu.set_layout(tl.arange(544, 608) - 544, tle.gpu.SlicedEncoding(0, _CV4))
    exp = (
        sc_word[:, None]
        >> (vc[None, :] // (WORDS_PER_HALF // EXPONENTS_PER_WORD) * EXPONENT_BITS)
    ) & EXPONENT_MASK
    exp = tl.where(vc[None, :] < SECOND_HALF_WORDS_M1, exp, 0)
    scale_bits = tl.where(exp == 0, 0x00400000, exp << FP32_EXPONENT_SHIFT)
    packed = decode_four(words, scale_bits.to(tl.float32, bitcast=True))
    packed = tl.where(vc[None, :] < SECOND_HALF_WORDS_M1, packed, rope)
    return _inline(_unpack_bf16_quads, (packed,))


@triton.jit
def _load_v32_raw(k, scales, HALF: tl.constexpr):
    pr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(256, 320) - 256)[:, None], (TOKEN_TILE, PACKED_LANES_8)
        ),
        _CQ2,
    )
    pc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(HEAD_DIM, 544) - HEAD_DIM)[None, :], (TOKEN_TILE, PACKED_LANES_8)
        ),
        _CQ2,
    )
    raw = tl.load(
        tle.gpu.local_ptr(k, (pr, pc * DATA_COPY_ELEMENTS)).to(
            tl.pointer_type(tl.uint64, 3)
        ),
        volatile=False,
    )
    r1 = tle.gpu.set_layout(tl.arange(320, 384) - 320, tle.gpu.SlicedEncoding(1, _CV4))
    s0 = tl.load(tle.gpu.local_ptr(scales, (r1 * 4 + HALF * 2,)), volatile=False)
    s1 = tl.load(tle.gpu.local_ptr(scales, (r1 * 4 + HALF * 2 + 1,)), volatile=False)
    return raw, s0, s1


@triton.jit
def _expand_v32_raw(raw, s0, s1):
    words = tle.gpu.set_layout(
        tl.reshape(
            tl.join(raw.to(tl.uint32), (raw >> 32).to(tl.uint32)),
            (TOKEN_TILE, WORDS_PER_HALF),
        ),
        _CV4,
    )
    vc = tle.gpu.set_layout(tl.arange(544, 608) - 544, tle.gpu.SlicedEncoding(0, _CV4))
    scale = tl.where(vc[None, :] < 32, s0[:, None], s1[:, None])
    return _inline(_unpack_bf16_quads, (decode_four(words, scale),))


@triton.jit
def _exp2_pairs(x):
    """exp2 over the 64x64 score tile, two thread-local values per instruction."""
    x = tl.permute(tl.reshape(x, (64, 2, 2, 2, 8)), (0, 4, 1, 2, 3))
    x0, x1 = tl.split(x)
    x00, x01 = tl.split(x0)
    x10, x11 = tl.split(x1)
    a0, a4 = tl.split(x00)
    a2, a6 = tl.split(x01)
    a1, a5 = tl.split(x10)
    a3, a7 = tl.split(x11)
    p04 = exp2_two(a0, a4)
    p26 = exp2_two(a2, a6)
    p15 = exp2_two(a1, a5)
    p37 = exp2_two(a3, a7)
    b0 = (p04 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    b4 = (p04 >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    b2 = (p26 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    b6 = (p26 >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    b1 = (p15 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    b5 = (p15 >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    b3 = (p37 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    b7 = (p37 >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    y = tl.join(
        tl.join(tl.join(b0, b4), tl.join(b2, b6)),
        tl.join(tl.join(b1, b5), tl.join(b3, b7)),
    )
    return tl.reshape(tl.permute(y, (0, 2, 3, 4, 1)), (64, 64))


@triton.jit
def _row_reduce(x, MAXIMUM: tl.constexpr):
    x = tl.permute(tl.reshape(x, (64, 2, 2, 2, 8)), (0, 4, 1, 2, 3))
    x0, x1 = tl.split(x)
    x00, x01 = tl.split(x0)
    x10, x11 = tl.split(x1)
    a0, a4 = tl.split(x00)
    a2, a6 = tl.split(x01)
    a1, a5 = tl.split(x10)
    a3, a7 = tl.split(x11)
    if MAXIMUM:
        partial = max8(a0, a1, a2, a3, a4, a5, a6, a7)
        result = tl.max(partial, 1)
    else:
        partial = sum8(a0, a1, a2, a3, a4, a5, a6, a7)
        result = tl.sum(partial, 1)
    return result


@triton.jit
def _pack_kv(value):
    # Tied empty asm keeps packed uint32 pairs intact across PV unpack (proven +9-11% A/B).
    lo, hi = tl.split(
        tl.reshape(value.to(tl.uint16, bitcast=True), (TOKEN_TILE, HALF_DIM // 2, 2))
    )
    packed = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
    return tl.inline_asm_elementwise(
        "", constraints="=R,0", args=[packed], dtype=tl.uint32, is_pure=False, pack=1
    )


@triton.jit
def _unpack_piece(packed, PIECE: tl.constexpr):
    part = tle.extract_tile(packed, index=PIECE, tile_shape=(TOKEN_TILE, PV_TILE // 2))
    part = tl.inline_asm_elementwise(
        "", constraints="=R,0", args=[part], dtype=tl.uint32, is_pure=False, pack=1
    )
    values = tl.reshape(
        tl.join(part.to(tl.uint16), (part >> 16).to(tl.uint16)), (TOKEN_TILE, PV_TILE)
    )
    return tle.gpu.set_layout(values.to(tl.bfloat16, bitcast=True), _C2)


@triton.jit
def _online_softmax(
    score, maximum, denominator, score_to_log2, ps, alpha_shared, h, pempty, pfull, sp
):
    new_max = tl.maximum(maximum, _inline(_row_reduce, (score, True)))
    alpha = tl.exp2((maximum - new_max) * score_to_log2)
    p = _inline(_exp2_pairs, ((score - new_max[:, None]) * score_to_log2,))
    denominator = denominator * alpha + _inline(_row_reduce, (p, False))
    tle.gpu.barrier_wait(pempty, phaseIdx=sp)
    tl.store(tle.gpu.local_ptr(ps), p.to(tl.bfloat16))
    tl.store(tle.gpu.local_ptr(alpha_shared, (h,)), alpha)
    lma_wait(tl.full((), 0, tl.int32))
    tle.gpu.barrier_arrive(pfull, phaseIdx=sp)
    return new_max, denominator, alpha


@triton.jit
def _pv_accum(
    packed_kv, o0, o1, alpha, ps, v0, v1, v_free, pempty, sp, HALF: tl.constexpr
):
    tl.store(
        tle.gpu.set_layout(tle.gpu.local_ptr(v0), _C2),
        _inline(_unpack_piece, (packed_kv, 0)),
    )
    acc0 = tle.gpu.wgmma(ps, v0, o0 * alpha[:, None])
    tl.store(
        tle.gpu.set_layout(tle.gpu.local_ptr(v1), _C2),
        _inline(_unpack_piece, (packed_kv, 1)),
    )
    acc1 = tle.gpu.wgmma(ps, v1, o1 * alpha[:, None])
    o0 = tle.gpu.wgmma_wait(0, acc0)
    o1 = tle.gpu.wgmma_wait(0, acc1)
    if HALF == 0:
        tle.gpu.barrier_arrive(v_free, phaseIdx=sp)
    else:
        tle.gpu.barrier_arrive(pempty, phaseIdx=sp)
    return o0, o1


@triton.jit
def _finish_and_store(
    req_hg,
    slot,
    unsplit,
    phase,
    h,
    vcol,
    maximum,
    denominator,
    o0,
    o1,
    score_to_log2,
    inverse_shared,
    final,
    done,
    out,
    lse,
    partial,
    partial_lse,
    sink_base,
    HALF: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
):
    row = HEADS * HEAD_DIM
    if HALF == 0:
        inverse = tl.where(denominator > 0, 1.0 / denominator, 0.0)
        lse2 = tl.where(
            denominator > 0,
            tl.log2(denominator) + maximum * score_to_log2,
            float("-inf"),
        )
        if WHOLE_ONLY:
            natural_lse = tl.where(denominator > 0, lse2 * LN2, float("inf"))
            tl.store(lse + req_hg * HEADS + h, natural_lse)
            if HAS_SINK:
                inverse *= _inline(sink_factor, (sink_base, h, natural_lse))
        elif unsplit:
            natural_lse = tl.where(denominator > 0, lse2 * LN2, float("inf"))
            tl.store(lse + req_hg * HEADS + h, natural_lse)
            if HAS_SINK:
                inverse *= _inline(sink_factor, (sink_base, h, natural_lse))
        else:
            tl.store(partial_lse + slot * HEADS + h, lse2)
        tl.store(tle.gpu.local_ptr(inverse_shared, (h,)), inverse)
        lma_wait(tl.full((), 0, tl.int32))
        tle.gpu.barrier_arrive(final, phaseIdx=phase)
    else:
        tle.gpu.barrier_wait(final, phaseIdx=phase)
        inverse = tl.load(tle.gpu.local_ptr(inverse_shared, (h,)))
    offset = h[:, None] * HEAD_DIM + HALF * HALF_DIM + vcol[None, :]
    if WHOLE_ONLY:
        out_addr = out + req_hg * row + offset
        tl.store(out_addr, (o0 * inverse[:, None]).to(tl.bfloat16))
        tl.store(out_addr + PV_TILE, (o1 * inverse[:, None]).to(tl.bfloat16))
    elif unsplit:
        out_addr = out + req_hg * row + offset
        tl.store(out_addr, (o0 * inverse[:, None]).to(tl.bfloat16))
        tl.store(out_addr + PV_TILE, (o1 * inverse[:, None]).to(tl.bfloat16))
    else:
        partial_addr = partial + slot * row + offset
        tl.store(partial_addr, (o0 * inverse[:, None]).to(tl.bfloat16))
        tl.store(partial_addr + PV_TILE, (o1 * inverse[:, None]).to(tl.bfloat16))
    tle.gpu.barrier_arrive(done, phaseIdx=phase)
    tle.gpu.barrier_wait(done, phaseIdx=phase)
