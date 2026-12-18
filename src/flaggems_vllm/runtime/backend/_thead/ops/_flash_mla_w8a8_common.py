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

"""Shared helpers, constants, and unified TLE probes for T-Head PPU W8A8 FlashMLA."""

from __future__ import annotations

import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.runtime.cache import get_cache_manager

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
except ImportError:
    tle_api = None
    tle = None

HEAD_DIM_NOPE = 512
HEAD_DIM_ROPE = 64
HEAD_DIM_TOTAL = HEAD_DIM_NOPE + HEAD_DIM_ROPE
PAGE_BLOCK_SIZE = 64
LOG2_E = tl.constexpr(1.4426950408889634)
LN_2 = tl.constexpr(0.6931471805599453)
MIN_PROBABILITY_SCALE = tl.constexpr(1.0e-30)

PPU_W8A8_DENSE_TLE_PRIMITIVES = (
    "gpu.alloc",
    "gpu.copy",
    "gpu.local_ptr",
    "gpu.buffered_tensor.subslice",
)
PPU_W8A8_SPARSE_TLE_PRIMITIVES = (
    "gpu.alloc",
    "gpu.local_ptr",
)


@functools.lru_cache(maxsize=1)
def is_thead_vendor() -> bool:
    """Return True when the active FlagGems-vllm backend is T-Head PPU."""
    try:
        from flaggems_vllm import runtime

        return runtime.device.vendor_name == "thead"
    except Exception:
        return False


@functools.lru_cache(maxsize=8)
def is_ppu_tle_supported(primitives: tuple[str, ...]) -> bool:
    """Check T-Head PPU backend and required FlagTree TLE primitives via tle_api."""
    if tle_api is None or not is_thead_vendor():
        return False
    try:
        return bool(tle_api.is_tle_supported(primitives))
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def sdk_clang() -> tuple[Path, bytes] | None:
    """Locate PPU SDK clang++ and return (path, version_bytes), or None if absent."""
    path = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")) / "bin" / "clang++"
    if not path.is_file():
        return None
    return path, subprocess.check_output([str(path), "--version"])


def compile_ppu_bitcode(
    source: bytes,
    *,
    source_name: str,
    ll_name: str,
    lib_key: str,
    flags: tuple[str, ...],
    temp_prefix: str,
) -> dict[str, str]:
    """Compile localized PPU C++ device source to cached LLVM bitcode (.ll)."""
    compiler, version = sdk_clang()
    digest = hashlib.sha256(
        source + version + str(compiler).encode() + repr(flags).encode()
    ).hexdigest()
    cache = get_cache_manager(digest)
    path = cache.get_file(ll_name)
    if path is None:
        with tempfile.TemporaryDirectory(prefix=temp_prefix) as temp:
            src_path = Path(temp) / source_name
            src_path.write_bytes(source)
            out_path = Path(temp) / ll_name
            subprocess.run(
                [str(compiler), *flags, str(src_path), "-o", str(out_path)], check=True
            )
            path = cache.put(out_path.read_bytes(), ll_name)
    return {lib_key: path}


# Shared PPU-ZW810E freestanding C++ inline-asm prelude for dense and sparse
# native W8A8 MLA bitcode modules (expects constexpr int BN and CUBE in scope).
PPU_W8A8_NATIVE_PRELUDE = rb"""
using u32 = unsigned;
using u16 = unsigned short;
using u64 = unsigned long long;
using i8 = signed char;
template <class T> using G = T __attribute__((address_space(1)));
template <class T> using S = T __attribute__((address_space(3)));

extern "C" u32 tid_x() asm("llvm.nvvm.read.ptx.sreg.tid.x");
extern "C" void sync() asm("llvm.nvvm.barrier0");
extern "C" float ex2(float) asm("llvm.nvvm.ex2.approx.ftz.f");
extern "C" float lg2(float) asm("llvm.nvvm.lg2.approx.ftz.f");
extern "C" void commit() asm("llvm.nvvm.cp.async.commit.group");
extern "C" void wait0(int) asm("llvm.nvvm.cp.async.wait.group");
extern "C" int shfl(int, int, int, int) asm("llvm.nvvm.shfl.sync.idx.i32");

#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("clang loop unroll(full)")

struct F { u32 f[4]; };
struct C { int c[8]; };
struct FC { float c[8]; };

INLINE void mma(C &c, F a, F b) {
  asm("ppu.mma.sync.aligned.m16n16k32.row.col.satfinite.s32.s8.s8.s32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+r"(c.c[0]), "+r"(c.c[1]), "+r"(c.c[2]), "+r"(c.c[3]),
        "+r"(c.c[4]), "+r"(c.c[5]), "+r"(c.c[6]), "+r"(c.c[7])
      : "r"(a.f[0]), "r"(a.f[1]), "r"(a.f[2]), "r"(a.f[3]),
        "r"(b.f[0]), "r"(b.f[1]), "r"(b.f[2]), "r"(b.f[3]));
}

INLINE void umma(C &c, F a, F b) {
  asm("ppu.tc01.mma.sync.aligned.m16n16k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+r"(c.c[0]), "+r"(c.c[1]), "+r"(c.c[2]), "+r"(c.c[3]),
        "+r"(c.c[4]), "+r"(c.c[5]), "+r"(c.c[6]), "+r"(c.c[7])
      : "r"(a.f[0]), "r"(a.f[1]), "r"(a.f[2]), "r"(a.f[3]),
        "r"(b.f[0]), "r"(b.f[1]), "r"(b.f[2]), "r"(b.f[3]));
}

INLINE void fmma(FC &c, F a, F b) {
  asm("ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c.c[0]), "+f"(c.c[1]), "+f"(c.c[2]), "+f"(c.c[3]),
        "+f"(c.c[4]), "+f"(c.c[5]), "+f"(c.c[6]), "+f"(c.c[7])
      : "r"(a.f[0]), "r"(a.f[1]), "r"(a.f[2]), "r"(a.f[3]),
        "r"(b.f[0]), "r"(b.f[1]), "r"(b.f[2]), "r"(b.f[3]));
}

INLINE u32 perm(u32 x, u32 y, u32 code) {
  u32 z;
  asm("ppu.prmt.b32 %0,%1,%2,%3;" : "=r"(z) : "r"(x), "r"(y), "r"(code));
  return z;
}

INLINE int round_nearest(float x) {
  int v;
  asm("ppu.cvt.rni.s32.f32 %0,%1;" : "=r"(v) : "f"(x));
  return v;
}

INLINE u32 pack_probabilities(const u32 (&z)[4]) {
  u32 ab = perm(z[0], z[1], 0x5410), cd = perm(z[2], z[3], 0x5410);
  return perm(ab, cd, 0x6420);
}

INLINE u16 bf(float x) {
  u32 a = __builtin_bit_cast(u32, x);
  return (a + 0x7fff + ((a >> 16) & 1)) >> 16;
}

INLINE u32 sw(int t, int col) {
  return ((col / CUBE) * BN + t) * CUBE +
         ((col % CUBE) ^ ((t & ((CUBE / 16) - 1)) * 16));
}

INLINE int dp4a(u32 a, u32 b, int c) {
  int r;
  asm("ppu.dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
"""


@functools.lru_cache(maxsize=16)
def has_ppu_sparse_fast_path_hw(
    device_index: int, min_smem_bytes: int = 262144
) -> bool:
    """Check PPU TLE and hardware SMEM/arch capabilities for the sparse fast path."""
    if not is_ppu_tle_supported(PPU_W8A8_SPARSE_TLE_PRIMITIVES):
        return False
    props = torch.cuda.get_device_properties(device_index)
    return (
        props.major >= 8
        and props.warp_size == 32
        and props.shared_memory_per_block_optin >= min_smem_bytes
    )


@triton.jit
def sum_and_max(sum_left, max_left, sum_right, max_right):
    return sum_left + sum_right, tl.maximum(max_left, max_right)


@triton.constexpr_function
def swizzled_2d(vec, max_phase):
    return tle.gpu.swizzled_shared_layout(
        vec, 1, max_phase, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )


@triton.jit
def sort_requests_kernel(Lengths, Order, batch_size, N: tl.constexpr):
    offs = tl.arange(0, N)
    mask = offs < batch_size
    lens = tl.load(Lengths + offs, mask=mask, other=-1)
    first = tl.load(Lengths)
    # Uniform batches skip bitonic sort to avoid unnecessary register traffic.
    all_eq = tl.sum(tl.where(mask & (lens != first), 1, 0)) == 0
    if all_eq:
        tl.store(Order + offs, offs.to(tl.int32), mask=mask)
    else:
        keys = (lens.to(tl.int64) << 32) | (N - 1 - offs).to(tl.int64)
        sorted_keys = tl.sort(keys, descending=True)
        order = (N - 1 - (sorted_keys & 0xFFFFFFFF)).to(tl.int32)
        tl.store(Order + offs, order, mask=mask)


@triton.jit
def prep_flat_q2_kernel(
    Lengths,
    FlatOrder,
    EffLengths,
    batch_size,
    CAUSAL: tl.constexpr,
    SORT_REQUESTS: tl.constexpr,
    N: tl.constexpr,
):
    offs = tl.arange(0, N)
    mask = offs < batch_size
    lens = tl.load(Lengths + offs, mask=mask, other=-1)
    if SORT_REQUESTS:
        first = tl.load(Lengths)
        all_eq = tl.sum(tl.where(mask & (lens != first), 1, 0)) == 0
        if all_eq:
            order = offs.to(tl.int32)
        else:
            keys = (lens.to(tl.int64) << 32) | (N - 1 - offs).to(tl.int64)
            sorted_keys = tl.sort(keys, descending=True)
            order = (N - 1 - (sorted_keys & 0xFFFFFFFF)).to(tl.int32)
    else:
        order = offs.to(tl.int32)
    # Place q=1 and q=0 of the same request adjacently so their KV pages reuse L2.
    tl.store(FlatOrder + offs * 2, order * 2 + 1, mask=mask)
    tl.store(FlatOrder + offs * 2 + 1, order * 2, mask=mask)
    len_q0 = tl.maximum(lens - 1, 0) if CAUSAL else lens
    tl.store(EffLengths + offs * 2, len_q0, mask=mask)
    tl.store(EffLengths + offs * 2 + 1, lens, mask=mask)


@triton.jit
def merge_dense_splits_kernel(
    PartOut,
    PartLSE,
    PartErr,
    Out,
    LSE,
    Err,
    lse_stride0,
    lse_stride1,
    lse_stride2,
    total_heads,
    heads_per_query,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    TRACK_ERR: tl.constexpr,
):
    """Merge Split-K partial outputs/LSE (and propagate non-finite error bounds)."""
    pid = tl.program_id(0)
    b = pid // total_heads
    th = pid % total_heads
    q_idx = th // heads_per_query
    h_idx = th % heads_per_query
    s = tl.arange(0, SPLITS_POW2)
    s_mask = s < SPLITS
    base_s = (b * SPLITS + s) * total_heads + th
    lse_s = tl.load(PartLSE + base_s, s_mask, -float("inf"))
    m = tl.max(lse_s, axis=0)
    m_safe = tl.where(m > -1e29, m, 0.0)
    w = tl.where(s_mask & (lse_s > -1e29), tl.exp(lse_s - m_safe), 0.0)
    w_sum = tl.sum(w, axis=0)
    inv = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    d = tl.arange(0, 512)
    acc = tl.zeros((512,), dtype=tl.float32)
    for si in tl.static_range(SPLITS):
        pos = (b * SPLITS + si) * total_heads + th
        lsi = tl.load(PartLSE + pos)
        if lsi > -1e29:
            acc += (
                tl.exp(lsi - m_safe)
                * inv
                * tl.load(PartOut + pos.to(tl.int64) * 512 + d)
            )
    tl.store(Out + (b * total_heads + th).to(tl.int64) * 512 + d, acc.to(OUT_DTYPE))
    tl.store(
        LSE + b * lse_stride0 + h_idx * lse_stride1 + q_idx * lse_stride2,
        tl.where(w_sum > 0.0, m_safe + tl.log(w_sum), float("inf")),
    )
    if TRACK_ERR:
        err_s = tl.load(PartErr + base_s, s_mask, 0.0)
        # Propagate any non-finite split bound (overflow/underflow) even if PartLSE==-inf.
        has_nonfinite = tl.sum((s_mask & (~(err_s < 1e30))).to(tl.int32), axis=0) > 0
        err_tot = tl.where(has_nonfinite, float("inf"), tl.sum(w * inv * err_s, axis=0))
        tl.store(Err + b * total_heads + th, err_tot)
