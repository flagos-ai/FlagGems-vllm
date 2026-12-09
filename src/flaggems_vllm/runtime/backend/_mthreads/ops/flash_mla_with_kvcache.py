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

"""Unified MODEL1 and V32 FP8 sparse MLA decode for MThreads PH1 (MTT S5000).

Both layouts use an 8/8/4 warp-specialized SQMMA pipeline:
- One 4-warp producer gathers packed FP8 KV pages via bounded async G2S copies
  (``@llvm.musa.memcpy.g2s.robust.v4``) with hardware out-of-range zero fill.
- Two 8-warp consumers split the 512-dim head/value space into 256-dim halves,
  dequantize FP8 E4M3 quadruples in registers with native MUSA burst vector
  instructions (``e4m32f16.rn.bst4`` + ``mul.bhf.bst4.vv``), and accumulate
  BF16 QK/PV products via SQMMA.

MODEL1 (584 B/token) caches its balanced tile schedule in ``sched_meta`` across
repeated layers of a forward step (matching the CUDA/Hygon/MetaX contract).
V32 (656 B/token) has uniform ``topk`` per request and derives exact Bresenham
partition ranges inline via ``uniform_part_range`` with zero schedule launch.
"""

import functools
import hashlib
import os
import tempfile
from pathlib import Path

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language import core as tl_core

from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    HEAD_DIM,
    HEADS,
    LN2,
    LOG2E,
    combine,
    combine_uniform,
    combine_uniform_many,
    dispatch_vendor_sparse,
    model1_inputs_supported,
    sink_factor,
    uniform_part_range,
    v32_inputs_supported,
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
SCALE_COPY_BYTES_M1 = tl.constexpr(4)
PACKED_LANES_8 = tl.constexpr(32)
PACKED_LANES_16 = tl.constexpr(16)
SECOND_HALF_WORDS_M1 = tl.constexpr(48)
ROPE_ELEMENT_BASE_M1 = tl.constexpr(192)
ROPE_LANES = tl.constexpr(8)

METADATA_STRIDE = tl.constexpr(8)
EMPTY_SCORE = tl.constexpr(-1.0e30)

ATTENTION_WARPS = 8
CONSUMER_WARPS = tl.constexpr(8)
PRODUCER_WARPS = tl.constexpr(4)
BOTH_CONSUMER_WARPS = tl.constexpr(16)
SCHEDULE_WARPS = 4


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
    for w in (4, 16)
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
def copy_four(dst, src, base, size, _semantic=None):
    return tl_core.extern_elementwise(
        "",
        "",
        [dst, src, base, size],
        {(tl.uint32, tl.uint64, tl.uint64, tl.uint64): ("mla_robust_copy_4", tl.int32)},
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


@triton.jit
def _load_raw_words(k):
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
    raw_ptr = tle.gpu.local_ptr(k, (pr, pc * DATA_COPY_ELEMENTS)).to(
        tl.pointer_type(tl.uint64, 3)
    )
    raw = tl.load(raw_ptr, volatile=True)
    words = tl.reshape(
        tl.join(raw.to(tl.uint32), (raw >> 32).to(tl.uint32)),
        (TOKEN_TILE, WORDS_PER_HALF),
    )
    return tle.gpu.set_layout(words, _CV4)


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
def _decode_m1(k, scales, HALF: tl.constexpr):
    words = _inline(_load_raw_words, (k,))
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
    scale_word = tl.load(
        tle.gpu.local_ptr(scales, (vr * PIPELINE_HALVES + HALF,)), volatile=True
    )
    exponent = (
        scale_word >> (vc // (WORDS_PER_HALF // EXPONENTS_PER_WORD) * EXPONENT_BITS)
    ) & EXPONENT_MASK
    if HALF == 1:
        exponent = tl.where(vc < SECOND_HALF_WORDS_M1, exponent, 0)
    scale_bits = tl.where(exponent == 0, 0x00400000, exponent << FP32_EXPONENT_SHIFT)
    scale = scale_bits.to(tl.float32, bitcast=True)
    packed = decode_four(words, scale)
    if HALF == 1:
        rope_ptr = tle.gpu.local_ptr(k, (vr, vc * DATA_COPY_ELEMENTS)).to(
            tl.pointer_type(tl.uint64, 3)
        )
        rope = tl.load(
            rope_ptr, mask=vc >= SECOND_HALF_WORDS_M1, other=0, volatile=True
        )
        packed = tl.where(vc < SECOND_HALF_WORDS_M1, packed, rope)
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
    # Tied empty asm keeps packed uint32 pairs intact across softmax.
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
    score,
    maximum,
    denominator,
    score_to_log2,
    ps,
    alpha_shared,
    h,
    pempty,
    pfull,
    sp,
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
    request,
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
    sink,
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
            tl.store(lse + request * HEADS + h, natural_lse)
            if HAS_SINK:
                inverse *= _inline(sink_factor, (sink, h, natural_lse))
        elif unsplit:
            natural_lse = tl.where(denominator > 0, lse2 * LN2, float("inf"))
            tl.store(lse + request * HEADS + h, natural_lse)
            if HAS_SINK:
                inverse *= _inline(sink_factor, (sink, h, natural_lse))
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
        out_addr = out + request * row + offset
        tl.store(out_addr, (o0 * inverse[:, None]).to(tl.bfloat16))
        tl.store(out_addr + PV_TILE, (o1 * inverse[:, None]).to(tl.bfloat16))
    elif unsplit:
        out_addr = out + request * row + offset
        tl.store(out_addr, (o0 * inverse[:, None]).to(tl.bfloat16))
        tl.store(out_addr + PV_TILE, (o1 * inverse[:, None]).to(tl.bfloat16))
    else:
        partial_addr = partial + slot * row + offset
        tl.store(partial_addr, (o0 * inverse[:, None]).to(tl.bfloat16))
        tl.store(partial_addr + PV_TILE, (o1 * inverse[:, None]).to(tl.bfloat16))
    tle.gpu.barrier_arrive(done, phaseIdx=phase)
    tle.gpu.barrier_wait(done, phaseIdx=phase)


# ============================================================================
# MODEL1 producer / consumer / attention kernel (584 B/token)
# ============================================================================


@triton.jit
def _produce_m1(
    cache,
    indices,
    lengths,
    extra_cache,
    extra_indices,
    extra_lengths,
    metadata,
    kstage,
    kb,
    scales,
    mask_shared,
    full0,
    full1,
    empty0,
    empty1,
    sync,
    batch,
    stride_i64,
    pages,
    extra_stride_i64,
    extra_pages,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    EXTRA_PAGE_LOG2: tl.constexpr,
):
    part = tl.program_id(0)
    first = tl.load(metadata + part * METADATA_STRIDE)
    first_block = tl.load(metadata + part * METADATA_STRIDE + 1)
    last = tl.load(metadata + part * METADATA_STRIDE + 2)
    last_block = tl.load(metadata + part * METADATA_STRIDE + 3)
    row = tle.gpu.set_layout(tl.arange(0, TOKEN_TILE), tle.gpu.SlicedEncoding(1, _PC))
    source_row = row % 8 * 8 + row // 8
    rr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(64, 128) - 64)[:, None], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    cc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(256, 272) - 256)[None, :], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    rrope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(128, 192) - 128)[:, None], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    crope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(384, 392) - 384)[None, :], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    step = 0
    for request in tl.range(first, tl.minimum(last + 1, batch), num_stages=1):
        outer_loop(tl.full((), 0, tl.int32))
        main_length = tl.minimum(tl.load(lengths + request), TOPK)
        main_blocks = (tl.maximum(main_length, 1) + TOKEN_TILE - 1) // TOKEN_TILE
        total_blocks = main_blocks
        extra_length = 0
        if EXTRA:
            extra_length = tl.minimum(tl.load(extra_lengths + request), EXTRA_TOPK)
            total_blocks += (tl.maximum(extra_length, 0) + TOKEN_TILE - 1) // TOKEN_TILE
        begin = tl.where(request == first, first_block, 0)
        end = tl.where(request == last, last_block, total_blocks)
        for block in tl.range(begin, end, num_stages=1):
            if EXTRA:
                is_extra = block >= main_blocks
                block_offset = (
                    tl.where(is_extra, block - main_blocks, block) * TOKEN_TILE
                )
                ids = tl.where(
                    is_extra,
                    extra_indices + request * EXTRA_TOPK,
                    indices + request * TOPK,
                )
                valid_length = tl.where(is_extra, extra_length, main_length)
                topk = tl.where(is_extra, EXTRA_TOPK, TOPK)
                selected_cache = tl.where(is_extra, extra_cache, cache)
                page = tl.where(is_extra, EXTRA_PAGE, PAGE)
                shift = tl.where(is_extra, EXTRA_PAGE_LOG2, PAGE_LOG2)
                stride = tl.where(is_extra, extra_stride_i64, stride_i64)
                npages = tl.where(is_extra, extra_pages, pages)
            else:
                block_offset = block * TOKEN_TILE
                ids = indices + request * TOPK
                valid_length = main_length
                topk = TOPK
                selected_cache = cache
                page = PAGE
                shift = PAGE_LOG2
                stride = stride_i64
                npages = pages
            token = tl.load(
                ids + block_offset + source_row,
                mask=block_offset + source_row < topk,
                other=-1,
            )
            good = (
                (block_offset + source_row < valid_length)
                & (token >= 0)
                & (token < npages * page)
            )
            token = tl.where(good, token, npages * page)
            page_base = selected_cache + (token >> shift).to(tl.int64) * stride
            base = page_base + (token & (page - 1)) * KV_DATA_BYTES_M1
            scale_base = (
                page_base
                + page * KV_DATA_BYTES_M1
                + (token & (page - 1)) * KV_SCALE_BYTES_M1
            )
            bound = tl.maximum(npages - 1, 0).to(tl.uint64) * stride.to(
                tl.uint64
            ) + tl.full((), 1, tl.uint64) * page * (
                KV_DATA_BYTES_M1 + KV_SCALE_BYTES_M1
            )
            for half in tl.static_range(2):
                if half == 0:
                    tle.gpu.barrier_wait(empty0, phaseIdx=step & 1)
                    k = kstage
                    tl.store(tle.gpu.local_ptr(mask_shared, (row,)), good.to(tl.int32))
                else:
                    tle.gpu.barrier_wait(empty1, phaseIdx=step & 1)
                    k = kb
                src = base[:, None] + half * FIRST_HALF_DATA_BYTES + cc * COPY16_BYTES
                if half == 1:
                    src = tl.where(
                        cc < SECOND_HALF_DATA_BYTES_M1 // COPY16_BYTES,
                        src,
                        selected_cache + bound,
                    )
                copy_sixteen(
                    tle.gpu.local_ptr(k, (rr, cc * COPY16_ELEMENTS))
                    .to(tl.uint64)
                    .to(tl.uint32),
                    src.to(tl.uint64),
                    selected_cache.to(tl.uint64),
                    bound,
                )
                if half == 1:
                    copy_sixteen(
                        tle.gpu.local_ptr(
                            k, (rrope, ROPE_ELEMENT_BASE_M1 + crope * COPY16_ELEMENTS)
                        )
                        .to(tl.uint64)
                        .to(tl.uint32),
                        (base[:, None] + NOPE_DIM_M1 + crope * COPY16_BYTES).to(
                            tl.uint64
                        ),
                        selected_cache.to(tl.uint64),
                        bound,
                    )
                copy_four(
                    tle.gpu.local_ptr(scales, (row * PIPELINE_HALVES + half,))
                    .to(tl.uint64)
                    .to(tl.uint32),
                    (scale_base + half * SCALE_COPY_BYTES_M1).to(tl.uint64),
                    selected_cache.to(tl.uint64),
                    bound,
                )
                copy_wait(tl.full((), 0, tl.int32))
                lma_wait(tl.full((), 0, tl.int32))
                tle.gpu.barrier_arrive(sync, phaseIdx=half)
                tle.gpu.barrier_wait(sync, phaseIdx=half)
                lma_wait(tl.full((), 0, tl.int32))
                if half == 0:
                    tle.gpu.barrier_arrive(full0, phaseIdx=step & 1)
                else:
                    tle.gpu.barrier_arrive(full1, phaseIdx=step & 1)
            step += 1


@triton.jit
def _consume_m1(
    q,
    lengths,
    extra_lengths,
    metadata,
    prefix,
    partial,
    partial_lse,
    qa,
    qb,
    ka,
    kb,
    kstage,
    scales,
    mask_shared,
    ps,
    v0,
    v1,
    v_free,
    alpha_shared,
    inverse_shared,
    qready,
    full0,
    full1,
    empty0,
    empty1,
    quant_ready,
    pfull,
    pempty,
    final,
    done,
    batch,
    score_to_log2,
    TOPK: tl.constexpr,
    EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    HALF: tl.constexpr,
    out,
    lse,
    sink,
    HAS_SINK: tl.constexpr,
):
    part = tl.program_id(0)
    first = tl.load(metadata + part * METADATA_STRIDE)
    first_block = tl.load(metadata + part * METADATA_STRIDE + 1)
    last = tl.load(metadata + part * METADATA_STRIDE + 2)
    last_block = tl.load(metadata + part * METADATA_STRIDE + 3)
    first_split = tl.load(metadata + part * METADATA_STRIDE + 4)
    h = tl.arange(0, HEADS)
    row = HEADS * HEAD_DIM
    vcol = tl.arange(0, PV_TILE)
    step = 0
    for request in tl.range(first, tl.minimum(last + 1, batch), num_stages=1):
        outer_loop(tl.full((), 0, tl.int32))
        main_blocks = (
            tl.maximum(tl.minimum(tl.load(lengths + request), TOPK), 1) + TOKEN_TILE - 1
        ) // TOKEN_TILE
        total_blocks = main_blocks
        if EXTRA:
            total_blocks += (
                tl.maximum(tl.minimum(tl.load(extra_lengths + request), EXTRA_TOPK), 0)
                + TOKEN_TILE
                - 1
            ) // TOKEN_TILE
        begin = tl.where(request == first, first_block, 0)
        end = tl.where(request == last, last_block, total_blocks)
        slot = tl.load(prefix + request) + tl.where(request == first, first_split, 0)
        unsplit = tl.load(prefix + request + 1) - tl.load(prefix + request) == 1
        qt = tle.load(
            q
            + request * row
            + h[:, None] * HEAD_DIM
            + HALF * HALF_DIM
            + tl.arange(0, HALF_DIM)[None, :],
            is_async=True,
        )
        if HALF == 0:
            tl.store(tle.gpu.local_ptr(qa), qt)
        else:
            tl.store(tle.gpu.local_ptr(qb), qt)
        lma_wait(tl.full((), 0, tl.int32))
        phase = (request - first) & 1
        tle.gpu.barrier_arrive(qready, phaseIdx=phase)
        tle.gpu.barrier_wait(qready, phaseIdx=phase)
        maximum = tl.full((HEADS,), EMPTY_SCORE, tl.float32)
        denominator = tl.zeros((HEADS,), tl.float32)
        o0 = tl.zeros((HEADS, PV_TILE), tl.float32)
        o1 = tl.zeros((HEADS, PV_TILE), tl.float32)
        for _block in tl.range(begin, end, num_stages=1):
            sp = step & 1
            if HALF == 0:
                tle.gpu.barrier_wait(full0, phaseIdx=sp)
                kv = _inline(_decode_m1, (kstage, scales, 0))
                valid = (
                    tl.load(tle.gpu.local_ptr(mask_shared, (h,)), volatile=True) != 0
                )
                tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(ka), _C2), kv)
                packed_kv = _inline(_pack_kv, (kv,))
                init_s = tl.broadcast_to(
                    tl.where(valid[None, :], 0.0, float("-inf")), (HEADS, TOKEN_TILE)
                )
                score = tle.gpu.wgmma(qa, ka, init_s, trans_b=True)
                tle.gpu.barrier_wait(quant_ready, phaseIdx=sp)
                score = tle.gpu.wgmma(qb, kb, score, trans_b=True)
                score = tle.gpu.wgmma_wait(0, score)
                tle.gpu.barrier_arrive(empty0, phaseIdx=sp)
                tle.gpu.barrier_arrive(empty1, phaseIdx=sp)
                maximum, denominator, alpha = _inline(
                    _online_softmax,
                    (
                        score,
                        maximum,
                        denominator,
                        score_to_log2,
                        ps,
                        alpha_shared,
                        h,
                        pempty,
                        pfull,
                        sp,
                    ),
                )
            else:
                tle.gpu.barrier_wait(full1, phaseIdx=sp)
                kv = _inline(_decode_m1, (kb, scales, 1))
                tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(kb), _C2), kv)
                lma_wait(tl.full((), 0, tl.int32))
                tle.gpu.barrier_arrive(quant_ready, phaseIdx=sp)
                packed_kv = _inline(_pack_kv, (kv,))
                tle.gpu.barrier_wait(pfull, phaseIdx=sp)
                alpha = tl.load(tle.gpu.local_ptr(alpha_shared, (h,)))
                tle.gpu.barrier_wait(v_free, phaseIdx=sp)
            o0, o1 = _inline(
                _pv_accum,
                (packed_kv, o0, o1, alpha, ps, v0, v1, v_free, pempty, sp, HALF),
            )
            step += 1
        _inline(
            _finish_and_store,
            (
                request,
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
                sink,
                HALF,
                HAS_SINK,
                False,
            ),
        )


@libentry()
@triton.jit
def _attention_m1_ws(
    q,
    cache,
    indices,
    lengths,
    extra_cache,
    extra_indices,
    extra_lengths,
    metadata,
    prefix,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    batch,
    stride_i64,
    pages,
    extra_stride_i64,
    extra_pages,
    score_to_log2,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    EXTRA: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    EXTRA_PAGE_LOG2: tl.constexpr,
):
    qa = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    qb = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    ka = tle.gpu.alloc((TOKEN_TILE, HALF_DIM), tl.bfloat16)
    kb = tle.gpu.alloc((TOKEN_TILE, HALF_DIM), tl.bfloat16)
    kstage = tle.gpu.alloc((TOKEN_TILE, FIRST_HALF_DATA_BYTES // 2), tl.bfloat16)
    ps = tle.gpu.alloc((HEADS, TOKEN_TILE), tl.bfloat16)
    v0 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    v1 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    v_free = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    scales = tle.gpu.alloc(
        (TOKEN_TILE * PIPELINE_HALVES,), tl.uint32, nv_mma_shared_layout=False
    )
    mask_shared = tle.gpu.alloc((TOKEN_TILE,), tl.int32, nv_mma_shared_layout=False)
    alpha = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    inverse = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    qready = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    full0 = tle.gpu.alloc_barrier(arrive_count=PRODUCER_WARPS)
    full1 = tle.gpu.alloc_barrier(arrive_count=PRODUCER_WARPS)
    empty0 = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    empty1 = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    quant_ready = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pfull = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pempty = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    producer_sync = tle.gpu.alloc_barrier(arrive_count=PRODUCER_WARPS)
    final = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    done = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    common = (
        q,
        lengths,
        extra_lengths,
        metadata,
        prefix,
        partial,
        partial_lse,
        qa,
        qb,
        ka,
        kb,
        kstage,
        scales,
        mask_shared,
        ps,
        v0,
        v1,
        v_free,
        alpha,
        inverse,
        qready,
        full0,
        full1,
        empty0,
        empty1,
        quant_ready,
        pfull,
        pempty,
        final,
        done,
        batch,
        score_to_log2,
        TOPK,
        EXTRA,
        EXTRA_TOPK,
    )
    tle.gpu.warp_specialize(
        [
            (_consume_m1, common + (0, out, lse, sink, HAS_SINK)),
            (_consume_m1, common + (1, out, lse, sink, HAS_SINK)),
            (
                _produce_m1,
                (
                    cache,
                    indices,
                    lengths,
                    extra_cache,
                    extra_indices,
                    extra_lengths,
                    metadata,
                    kstage,
                    kb,
                    scales,
                    mask_shared,
                    full0,
                    full1,
                    empty0,
                    empty1,
                    producer_sync,
                    batch,
                    stride_i64,
                    pages,
                    extra_stride_i64,
                    extra_pages,
                    TOPK,
                    PAGE,
                    EXTRA,
                    EXTRA_TOPK,
                    EXTRA_PAGE,
                    PAGE_LOG2,
                    EXTRA_PAGE_LOG2,
                ),
            ),
        ],
        worker_num_warps=[8, 4],
        worker_num_regs=[224, 64],
    )


# ============================================================================
# V32 producer / consumer / attention kernel (656 B/token, zero schedule)
# ============================================================================


@triton.jit
def _produce_v32(
    cache,
    indices,
    raw_a,
    raw_b,
    krope,
    scales,
    mask_shared,
    raw_empty,
    rope_empty,
    raw_full,
    batch,
    parts,
    stride_i64,
    pages,
    TOPK: tl.constexpr,
    TILES: tl.constexpr,
    PAGE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    part = tl.program_id(0)
    begin_g, end_g = _inline(uniform_part_range, (part, batch * TILES, parts))
    has_work = begin_g < end_g
    first = tl.where(has_work, begin_g // TILES, 0)
    first_block = begin_g - first * TILES
    last = tl.where(has_work, (end_g - 1) // TILES, -1)
    last_block = end_g - last * TILES
    row = tle.gpu.set_layout(tl.arange(0, TOKEN_TILE), tle.gpu.SlicedEncoding(1, _PC))
    source_row = row % 8 * 8 + row // 8
    rr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(64, 128) - 64)[:, None], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    cc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(256, 272) - 256)[None, :], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    rrope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(128, 192) - 128)[:, None], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    crope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(384, 392) - 384)[None, :], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    cap = pages * PAGE
    bound = (
        tl.maximum(pages - 1, 0).to(tl.uint64) * stride_i64.to(tl.uint64)
        + tl.full((), 1, tl.uint64) * PAGE * KV_TOKEN_BYTES_V32
    )
    step = 0
    for request in tl.range(first, last + 1, num_stages=1):
        outer_loop(tl.full((), 0, tl.int32))
        begin = tl.where(request == first, first_block, 0)
        end = tl.where(request == last, last_block, TILES)
        ids = indices + request * TOPK
        for block in tl.range(begin, end, num_stages=1):
            sp = step & 1
            pos = block * TOKEN_TILE + source_row
            token = tl.load(ids + pos, mask=pos < TOPK, other=-1)
            good = (pos < TOPK) & (token >= 0) & (token < cap)
            token = tl.where(good, token, cap)
            if IS_CONTIG:
                base = cache + token.to(tl.int64) * KV_TOKEN_BYTES_V32
            else:
                base = (
                    cache
                    + (token >> PAGE_LOG2).to(tl.int64) * stride_i64
                    + (token & (PAGE - 1)) * KV_TOKEN_BYTES_V32
                )
            # Launch 80.5% of each token (FP8 NoPE + scales) as soon as raw buffers free,
            # overlapping HBM latency across the previous tile's QK, softmax, and PV.
            tle.gpu.barrier_wait(raw_empty, phaseIdx=sp)
            copy_sixteen(
                tle.gpu.local_ptr(scales, (row * 4,)).to(tl.uint64).to(tl.uint32),
                (base + SCALE_OFF_V32).to(tl.uint64),
                cache.to(tl.uint64),
                bound,
            )
            copy_sixteen(
                tle.gpu.local_ptr(raw_a, (rr, cc * COPY16_ELEMENTS))
                .to(tl.uint64)
                .to(tl.uint32),
                (base[:, None] + cc * COPY16_BYTES).to(tl.uint64),
                cache.to(tl.uint64),
                bound,
            )
            copy_sixteen(
                tle.gpu.local_ptr(raw_b, (rr, cc * COPY16_ELEMENTS))
                .to(tl.uint64)
                .to(tl.uint32),
                (base[:, None] + FIRST_HALF_DATA_BYTES + cc * COPY16_BYTES).to(
                    tl.uint64
                ),
                cache.to(tl.uint64),
                bound,
            )
            tle.gpu.barrier_wait(rope_empty, phaseIdx=sp)
            tl.store(tle.gpu.local_ptr(mask_shared, (row,)), good.to(tl.int32))
            copy_sixteen(
                tle.gpu.local_ptr(krope, (rrope, crope * COPY16_ELEMENTS))
                .to(tl.uint64)
                .to(tl.uint32),
                (base[:, None] + ROPE_OFF_V32 + crope * COPY16_BYTES).to(tl.uint64),
                cache.to(tl.uint64),
                bound,
            )
            copy_wait(tl.full((), 0, tl.int32))
            lma_wait(tl.full((), 0, tl.int32))
            tle.gpu.barrier_arrive(raw_full, phaseIdx=sp)
            step += 1


@triton.jit
def _consume_v32(
    q,
    partial,
    partial_lse,
    qa,
    qb,
    qrope,
    raw_a,
    raw_b,
    k_bf16,
    krope,
    scales,
    mask_shared,
    ps,
    v0,
    v1,
    v_free,
    alpha_shared,
    inverse_shared,
    qready,
    raw_empty,
    rope_empty,
    raw_full,
    ka_free,
    kb_ready,
    pfull,
    pempty,
    final,
    done,
    batch,
    parts,
    score_to_log2,
    TILES: tl.constexpr,
    HALF: tl.constexpr,
    out,
    lse,
    sink,
    HAS_SINK: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
):
    part = tl.program_id(0)
    begin_g, end_g = _inline(uniform_part_range, (part, batch * TILES, parts))
    has_work = begin_g < end_g
    first = tl.where(has_work, begin_g // TILES, 0)
    first_block = begin_g - first * TILES
    last = tl.where(has_work, (end_g - 1) // TILES, -1)
    last_block = end_g - last * TILES
    h = tl.arange(0, HEADS)
    vcol = tl.arange(0, PV_TILE)
    step = 0
    for request in tl.range(first, last + 1, num_stages=1):
        outer_loop(tl.full((), 0, tl.int32))
        begin = tl.where(request == first, first_block, 0)
        end = tl.where(request == last, last_block, TILES)
        slot = request + part
        unsplit = (begin == 0) & (end == TILES)
        q_base = q + request * HEADS * 576
        qt = tle.load(
            q_base
            + h[:, None] * 576
            + HALF * HALF_DIM
            + tl.arange(0, HALF_DIM)[None, :],
            is_async=True,
        )
        if HALF == 0:
            tl.store(tle.gpu.local_ptr(qa), qt)
        else:
            tl.store(tle.gpu.local_ptr(qb), qt)
            qr = tle.load(
                q_base + h[:, None] * 576 + 512 + tl.arange(0, ROPE_DIM)[None, :],
                is_async=True,
            )
            tl.store(tle.gpu.local_ptr(qrope), qr)
        lma_wait(tl.full((), 0, tl.int32))
        phase = (request - first) & 1
        tle.gpu.barrier_arrive(qready, phaseIdx=phase)
        tle.gpu.barrier_wait(qready, phaseIdx=phase)
        maximum = tl.full((HEADS,), EMPTY_SCORE, tl.float32)
        denominator = tl.zeros((HEADS,), tl.float32)
        o0 = tl.zeros((HEADS, PV_TILE), tl.float32)
        o1 = tl.zeros((HEADS, PV_TILE), tl.float32)
        for _block in tl.range(begin, end, num_stages=1):
            sp = step & 1
            tle.gpu.barrier_wait(raw_full, phaseIdx=sp)
            if HALF == 0:
                raw, s0, s1 = _inline(_load_v32_raw, (raw_a, scales, 0))
                valid = (
                    tl.load(tle.gpu.local_ptr(mask_shared, (h,)), volatile=False) != 0
                )
            else:
                raw, s0, s1 = _inline(_load_v32_raw, (raw_b, scales, 1))
            lma_wait(tl.full((), 0, tl.int32))
            tle.gpu.barrier_arrive(raw_empty, phaseIdx=sp)
            if HALF == 0:
                kv = _inline(_expand_v32_raw, (raw, s0, s1))
                tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(k_bf16), _C2), kv)
                init_s = tl.broadcast_to(
                    tl.where(valid[None, :], 0.0, float("-inf")), (HEADS, TOKEN_TILE)
                )
                score = tle.gpu.wgmma_wait(
                    0, tle.gpu.wgmma(qa, k_bf16, init_s, trans_b=True)
                )
                tle.gpu.barrier_arrive(ka_free, phaseIdx=sp)
                tle.gpu.barrier_wait(kb_ready, phaseIdx=sp)
                score = tle.gpu.wgmma(qb, k_bf16, score, trans_b=True)
                score = tle.gpu.wgmma(qrope, krope, score, trans_b=True)
                score = tle.gpu.wgmma_wait(0, score)
                tle.gpu.barrier_arrive(rope_empty, phaseIdx=sp)
                maximum, denominator, alpha = _inline(
                    _online_softmax,
                    (
                        score,
                        maximum,
                        denominator,
                        score_to_log2,
                        ps,
                        alpha_shared,
                        h,
                        pempty,
                        pfull,
                        sp,
                    ),
                )
            else:
                tle.gpu.barrier_wait(ka_free, phaseIdx=sp)
                kv = _inline(_expand_v32_raw, (raw, s0, s1))
                tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(k_bf16), _C2), kv)
                lma_wait(tl.full((), 0, tl.int32))
                tle.gpu.barrier_arrive(kb_ready, phaseIdx=sp)
                tle.gpu.barrier_wait(pfull, phaseIdx=sp)
                alpha = tl.load(tle.gpu.local_ptr(alpha_shared, (h,)))
                tle.gpu.barrier_wait(v_free, phaseIdx=sp)
            # Re-expand compact FP8 bytes in registers (2 us ALU) to avoid holding
            # a 32-register packed BF16 tile live across QK + softmax.
            packed_kv = _inline(_pack_kv, (_inline(_expand_v32_raw, (raw, s0, s1)),))
            o0, o1 = _inline(
                _pv_accum,
                (packed_kv, o0, o1, alpha, ps, v0, v1, v_free, pempty, sp, HALF),
            )
            step += 1
        _inline(
            _finish_and_store,
            (
                request,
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
                sink,
                HALF,
                HAS_SINK,
                WHOLE_ONLY,
            ),
        )


@libentry()
@triton.jit
def _attention_v32_ws(
    q,
    cache,
    indices,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    batch,
    parts,
    stride_i64,
    pages,
    score_to_log2,
    TOPK: tl.constexpr,
    TILES: tl.constexpr,
    PAGE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WHOLE_ONLY: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    qa = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    qb = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    qrope = tle.gpu.alloc((HEADS, ROPE_DIM), tl.bfloat16)
    raw_a = tle.gpu.alloc(
        (TOKEN_TILE, FIRST_HALF_DATA_BYTES // 2),
        tl.bfloat16,
        nv_mma_shared_layout=False,
    )
    raw_b = tle.gpu.alloc(
        (TOKEN_TILE, FIRST_HALF_DATA_BYTES // 2),
        tl.bfloat16,
        nv_mma_shared_layout=False,
    )
    k_bf16 = tle.gpu.alloc((TOKEN_TILE, HALF_DIM), tl.bfloat16)
    krope = tle.gpu.alloc((TOKEN_TILE, ROPE_DIM), tl.bfloat16)
    ps = tle.gpu.alloc((HEADS, TOKEN_TILE), tl.bfloat16)
    v0 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    v1 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    scales = tle.gpu.alloc((TOKEN_TILE * 4,), tl.float32, nv_mma_shared_layout=False)
    mask_shared = tle.gpu.alloc((TOKEN_TILE,), tl.int32, nv_mma_shared_layout=False)
    alpha = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    inverse = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    v_free = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    qready = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    raw_empty = tle.gpu.alloc_barrier(
        arrive_count=BOTH_CONSUMER_WARPS, init=tle.gpu.READY
    )
    rope_empty = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    raw_full = tle.gpu.alloc_barrier(arrive_count=PRODUCER_WARPS)
    ka_free = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    kb_ready = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pfull = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pempty = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    final = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    done = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    common = (
        q,
        partial,
        partial_lse,
        qa,
        qb,
        qrope,
        raw_a,
        raw_b,
        k_bf16,
        krope,
        scales,
        mask_shared,
        ps,
        v0,
        v1,
        v_free,
        alpha,
        inverse,
        qready,
        raw_empty,
        rope_empty,
        raw_full,
        ka_free,
        kb_ready,
        pfull,
        pempty,
        final,
        done,
        batch,
        parts,
        score_to_log2,
        TILES,
    )
    tle.gpu.warp_specialize(
        [
            (_consume_v32, common + (0, out, lse, sink, HAS_SINK, WHOLE_ONLY)),
            (_consume_v32, common + (1, out, lse, sink, HAS_SINK, WHOLE_ONLY)),
            (
                _produce_v32,
                (
                    cache,
                    indices,
                    raw_a,
                    raw_b,
                    krope,
                    scales,
                    mask_shared,
                    raw_empty,
                    rope_empty,
                    raw_full,
                    batch,
                    parts,
                    stride_i64,
                    pages,
                    TOPK,
                    TILES,
                    PAGE,
                    PAGE_LOG2,
                    IS_CONTIG,
                ),
            ),
        ],
        worker_num_warps=[8, 4],
        worker_num_regs=[208, 64],
    )


# ============================================================================
# Host wrappers and backend entry point
# ============================================================================


@functools.cache
def _mp_count(device_index: int) -> int:
    return torch.musa.get_device_properties(device_index).multi_processor_count


@functools.cache
def _is_ph1(device_index: int) -> bool:
    try:
        return (
            tuple(torch.musa.get_device_capability(device_index)) == MTHREADS_CAPABILITY
        )
    except Exception:
        return False


def can_use_model1(
    q,
    kv,
    indices,
    out,
    lse,
    extra_kv=None,
    extra_indices=None,
    topk_length=None,
    extra_topk_length=None,
):
    return _is_ph1(q.device.index or 0) and model1_inputs_supported(
        q,
        kv,
        indices,
        out,
        lse,
        extra_kv,
        extra_indices,
        topk_length,
        extra_topk_length,
        alignment=16,
    )


def can_use_v32(q, kv, indices, out, lse, topk_length=None):
    return _is_ph1(q.device.index or 0) and v32_inputs_supported(
        q, kv, indices, out, lse, topk_length, alignment=16
    )


def sparse_decode_model1(
    q,
    kv,
    indices,
    *,
    attn_sink,
    topk_length,
    extra_kv,
    extra_indices,
    extra_topk_length,
    out,
    lse,
    sm_scale,
    sched_meta=None,
):
    batch = q.shape[0]
    kv_u8 = kv.view(torch.uint8)
    has_extra = extra_kv is not None
    extra_u8 = extra_kv.view(torch.uint8) if has_extra else kv_u8
    extra_ids = extra_indices if has_extra else indices
    extra_len = extra_topk_length if has_extra else topk_length
    topk = indices.shape[-1]
    extra_topk = extra_ids.shape[-1] if has_extra else 0
    if sched_meta is not None and sched_meta.tile_scheduler_metadata is not None:
        metadata = sched_meta.tile_scheduler_metadata
        prefix = sched_meta.num_splits
        parts = metadata.shape[0]
    else:
        parts = _mp_count(q.device.index or 0)
        metadata = torch.empty(
            (parts, METADATA_STRIDE.value), dtype=torch.int32, device=q.device
        )
        prefix = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
        _make_schedule[(parts,)](
            topk_length,
            extra_len,
            metadata,
            prefix,
            batch,
            parts,
            topk,
            extra_topk,
            has_extra,
            triton.next_power_of_2(batch),
            num_warps=SCHEDULE_WARPS,
        )
        if sched_meta is not None:
            sched_meta.tile_scheduler_metadata = metadata
            sched_meta.num_splits = prefix
    partial = torch.empty(
        (batch + parts, 64, 512), dtype=torch.bfloat16, device=q.device
    )
    partial_lse = torch.empty((batch + parts, 64), dtype=torch.float32, device=q.device)
    sink = attn_sink if attn_sink is not None else lse
    _attention_m1_ws[(parts,)](
        q,
        kv_u8,
        indices,
        topk_length,
        extra_u8,
        extra_ids,
        extra_len,
        metadata,
        prefix,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        batch,
        kv_u8.stride(0),
        kv_u8.shape[0],
        extra_u8.stride(0) if has_extra else 0,
        extra_u8.shape[0] if has_extra else 0,
        float(sm_scale * LOG2E),
        topk,
        kv_u8.shape[1],
        has_extra,
        extra_topk,
        extra_u8.shape[1] if has_extra else 1,
        attn_sink is not None,
        PAGE_LOG2=kv_u8.shape[1].bit_length() - 1,
        EXTRA_PAGE_LOG2=(extra_u8.shape[1].bit_length() - 1) if has_extra else 0,
        num_warps=ATTENTION_WARPS,
        num_stages=1,
        extern_libs=_extern_libs(),
    )
    group = 1 if batch <= 16 else (2 if batch <= 64 else 4)
    combine[(batch, 64 // group)](
        partial,
        partial_lse,
        prefix,
        sink,
        out,
        lse,
        attn_sink is not None,
        group,
        num_warps=2 if batch <= 64 else 4,
    )


def _choose_v32_parts(batch: int, tiles: int, max_parts: int) -> int:
    """Pick PH1 V32 partition count balancing occupancy against straddle/combine cost."""
    total_tiles = batch * tiles
    if total_tiles <= max_parts:
        return total_tiles
    opt_tiles = (total_tiles + max_parts - 1) // max_parts
    # Prefer whole-request partitions (zero combine, zero request straddling) when
    # the extra tiles/MP stays within the ~6-tile combine + straddle cost.
    reqs_per_part = (batch + max_parts - 1) // max_parts
    if batch % reqs_per_part == 0:
        whole_parts = batch // reqs_per_part
        if reqs_per_part * tiles <= opt_tiles + 6:
            return whole_parts
    # For small batches, prefer the largest exact divisor of tiles fitting in
    # max_parts so every CTA owns one request without straddling.
    if batch < max_parts:
        max_splits = min(tiles, max_parts // batch)
        margin = 3 if batch <= 8 else 1
        for splits in range(max_splits, 0, -1):
            if tiles % splits == 0:
                if tiles // splits <= opt_tiles + margin:
                    return batch * splits
                break
    return max_parts


def sparse_decode_v32(
    q,
    kv,
    indices,
    *,
    attn_sink,
    out,
    lse,
    sm_scale,
    scale_fmt=None,
):
    batch = q.shape[0]
    topk = indices.shape[-1]
    kv_u8 = kv.view(torch.uint8)
    page_size = kv_u8.shape[1]
    page_stride = kv_u8.stride(0)
    is_contig = page_stride == page_size * KV_TOKEN_BYTES_V32.value
    tiles = triton.cdiv(topk, TOKEN_TILE.value)
    parts = _choose_v32_parts(batch, tiles, _mp_count(q.device.index or 0))
    whole_only = batch % parts == 0
    if whole_only:
        partial = partial_lse = lse
    else:
        partial = torch.empty(
            (batch + parts, 64, 512), dtype=torch.bfloat16, device=q.device
        )
        partial_lse = torch.empty(
            (batch + parts, 64), dtype=torch.float32, device=q.device
        )
    sink = attn_sink if attn_sink is not None else lse
    _attention_v32_ws[(parts,)](
        q,
        kv_u8,
        indices,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        batch,
        parts,
        page_stride,
        kv_u8.shape[0],
        float(sm_scale * LOG2E),
        topk,
        tiles,
        page_size,
        page_size.bit_length() - 1,
        attn_sink is not None,
        whole_only,
        is_contig,
        num_warps=ATTENTION_WARPS,
        num_stages=1,
        extern_libs=_extern_libs(),
    )
    if not whole_only:
        if batch <= 4 and parts >= 16:
            max_splits = triton.next_power_of_2(
                min(parts, (parts + batch - 1) // batch + 1)
            )
            if batch <= 2:
                block_d, chunk, warps = 64, min(16, max_splits), 2 if batch == 1 else 1
            else:
                block_d, chunk, warps = 128, min(8, max_splits), 1
            combine_uniform_many[(batch * 64 * (512 // block_d),)](
                partial,
                partial_lse,
                sink,
                out,
                lse,
                batch,
                parts,
                tiles,
                attn_sink is not None,
                max_splits,
                chunk,
                block_d,
                num_warps=warps,
            )
        else:
            group = 1 if batch <= 16 else (2 if batch <= 64 else 4)
            combine_uniform[(batch, 64 // group)](
                partial,
                partial_lse,
                sink,
                out,
                lse,
                batch,
                parts,
                tiles,
                attn_sink is not None,
                group,
                num_warps=2 if batch <= 64 else 4,
            )


def flash_mla_with_kvcache(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits=None,
    softmax_scale=None,
    causal=False,
    is_fp8_kvcache=False,
    indices=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    topk_length=None,
    extra_topk_length=None,
    out=None,
    scale_fmt=None,
):
    """Sparse FP8 MLA decode on MThreads PH1; falls back to generic otherwise."""
    return dispatch_vendor_sparse(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        tile_scheduler_metadata,
        num_splits,
        softmax_scale,
        causal,
        is_fp8_kvcache,
        indices,
        attn_sink,
        extra_k_cache,
        extra_indices_in_kvcache,
        topk_length,
        extra_topk_length,
        out,
        scale_fmt,
        usable=_is_ph1(q.device.index or 0),
        can_use_model1=can_use_model1,
        run_model1=sparse_decode_model1,
        can_use_v32=can_use_v32,
        run_v32=sparse_decode_v32,
    )
