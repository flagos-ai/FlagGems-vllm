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
"""tle.raw implementation of ``flash_mla_sparse_fwd`` for gfx938.

The HIP source is inlined below and written to a temporary file, because the
raw dialect reads its device source from a file.

The sparse MLA inner loop needs the KV tile to reach shared memory without
passing through registers, and needs the gather's waits placed by hand. A Triton
kernel spends 128 VGPRs on Q and 128 on the accumulator, which is everything a
wave can address, so it has nothing left for that pipeline and routes K through
registers and a second LDS copy instead.

The HIP source next to this file is the kernel body; it is emitted through
``tle.raw`` as a dialect, so the launch, the grid and the ABI are still Triton's.
One entry point per (query width, attn_sink, topk_length) keeps every variant
straight-line code with no run-time flags.
"""

import tempfile
from pathlib import Path

import torch
import triton

_HIP_SOURCE = r'''
// Sparse MLA prefill (flash_mla_sparse_fwd) for gfx938 (BW1101), embedded in a Triton kernel through tle.raw.
//
// One work group is 64 heads of one query token: 4 waves of 16 heads, grid = (HQ / 64, SQ). The data path:
//   * KV rows are gathered straight into LDS by `buffer_load_dwordx4 ... idxen offen lds`: the row number comes from a
//     per-lane index, so no register ever holds a KV element.
//   * QK reads K with ds_read_b128 against Q held in registers. P stays in the QK accumulators and is used directly as
//     the PV operand.
//   * PV reads V with the transposing ds_read_m32x16, so V is stored once in its natural [key, d] order.
//   * Software pipeline: s_waitcnt vmcnt(N) + s_barrier + sched_barrier(0) place every wait by hand.
// Why this is not plain Triton: a Triton kernel needs 128 VGPRs for Q plus 128 for the accumulator, which is all of the
// 256 a wave can address, so it has no room for a K/V pipeline and must route K through registers and a second LDS copy.
//
// The data path follows the structure of the gfx93 sparse prefill kernel in the vendor flash_mla library, MIT licensed,
// https://developer.sourcefind.cn/codes/OpenDAS/flashmla at csrc/gfx93/prefill/sparse/phase1.cuh: 64-head work groups,
// KV gathered to LDS with idxen buffer loads, ds_read_m32x16 for V. The code is a separate implementation. What it adds is a wider gather (128-256 B of a KV row per DMA instruction instead of 64 B),
// the Q load placed after the index wait so it overlaps the first K gather, and the output tile written out through LDS.
#include <stdint.h>
#include <type_traits>

#define G1 __attribute__((address_space(1)))
#define G3 __attribute__((address_space(3)))

typedef __bf16 bf2_t __attribute__((ext_vector_type(2)));
typedef __bf16 bf4_t __attribute__((ext_vector_type(4)));
typedef __bf16 bf8_t __attribute__((ext_vector_type(8)));
typedef __fp16 h8_t __attribute__((ext_vector_type(8)));
typedef float f4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u2_t __attribute__((ext_vector_type(2)));
typedef int i4_t __attribute__((ext_vector_type(4)));
union Bf8 {
  bf8_t v;
  bf4_t h[2];
};

#define SCHED() __builtin_amdgcn_sched_barrier(0)
#define WAIT_BAR(N) asm volatile("s_waitcnt vmcnt(" #N ")\n\ts_barrier\n\t" ::: "memory")
#define BAR() asm volatile("s_barrier\n\t" ::: "memory")

template <int I, int N> struct Unroll {
  template <typename F> static __device__ __forceinline__ void run(F &&f) {
    f(std::integral_constant<int, I>{});
    Unroll<I + 1, N>::run(f);
  }
};
template <int N> struct Unroll<N, N> {
  template <typename F> static __device__ __forceinline__ void run(F &&) {}
};

__device__ __forceinline__ f4_t mmac(bf4_t a, bf4_t b, f4_t c) {
  return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, true, false);
}
__device__ __forceinline__ uint32_t rfl(uint32_t x) { return __builtin_amdgcn_readfirstlane(x); }

// gather one 16-key x 32-column tile (one wave's share of a 64-key x 32-column chunk) into LDS
template <int SOFF>
__device__ __forceinline__ void dma_row(int row, int col_bytes, uint32_t lds_addr, u4_t rsrc) {
  u2_t io;
  io[0] = (uint32_t)row;
  io[1] = (uint32_t)col_bytes;
  asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, %3 idxen offen offset:0, lds\n\t"
               :
               : "v"(io), "s"(lds_addr), "s"(rsrc), "s"(SOFF)
               : "memory");
}

__device__ __forceinline__ float wmax(float x) {
  x = fmaxf(x, __shfl_xor(x, 32, 64));
  return fmaxf(x, __shfl_xor(x, 16, 64));
}
__device__ __forceinline__ float wsum(float x) {
  x += __shfl_xor(x, 32, 64);
  return x + __shfl_xor(x, 16, 64);
}

// wide K: segment sg = KC/2 holds chunks 2sg,2sg+1 of the wave's 16 keys as [16 keys][128 B] (2 KiB per wave region, 4 regions = 8 KiB per segment slot).
// krd0/krd1 are the per-lane read addresses of the segment's first/second 32-column chunk (granule index is XOR-swizzled by key).
template <int KC>
__device__ __forceinline__ void qk_gemm(const bf8_t &q, G3 char *krd0, G3 char *krd1, f4_t *accs) {
  Bf8 qq;
  qq.v = q;
  constexpr int slot = ((KC / 2) % 2) * 8192;
  G3 char *p = (KC & 1) ? krd1 : krd0;
#pragma unroll
  for (int t = 0; t < 4; t++) {
    Bf8 kk;
    kk.v = *(G3 bf8_t *)(p + slot + t * 2048);
    accs[t] = mmac(qq.h[0], kk.h[0], accs[t]);
    accs[t] = mmac(qq.h[1], kk.h[1], accs[t]);
  }
}
template <int KT, int NI>
__device__ __forceinline__ void pv_gemm(const bf4_t &p, G3 __fp16 *vrd, f4_t *acc) {
  constexpr int off = KT * 4096;
  h8_t d = __builtin_amdgcn_ds_read_m32x16f16_alt(vrd, off);
  Bf8 v;
  v.v = __builtin_bit_cast(bf8_t, d);
  acc[NI * 2] = mmac(p, v.h[0], acc[NI * 2]);
  acc[NI * 2 + 1] = mmac(p, v.h[1], acc[NI * 2 + 1]);
}

template <int DQK, bool HAS_SINK, bool HAS_TLEN>
__device__ __forceinline__ void sparse_mla_fwd(G1 const uint16_t *q, G1 const uint16_t *kv, G1 const int *indices,
                                               G1 const int *topk_len_ptr, G1 const float *sink, G1 uint16_t *out,
                                               G1 float *max_logits, G1 float *lse_out, float sm_scale,
                                               float sm_scale_log2, int stride_qm, int stride_qh, int stride_kvn,
                                               int stride_tm, int stride_om, int stride_oh, int stride_mm,
                                               int stride_lm, int skv, int topk) {
  constexpr int NQC = DQK / 32;  // 32-column chunks of one query row
  constexpr int KSW_MASK = 7;    // XOR swizzle of the K granules by key & 7: conflict-free ds_read_b128 for small and large KV alike
  __shared__ __attribute__((aligned(16))) uint16_t smem[8192 + 2048];
  const int tid = threadIdx.x;
  const int warp = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int tok = blockIdx.y;
  const int hb = blockIdx.x;
  const int tlen = HAS_TLEN ? min(max(topk_len_ptr[tok], 0), topk) : topk;
  const int nblk = (tlen + 63) >> 6;

  const uint32_t smem_b = (uint32_t)(uintptr_t)smem;
  G3 char *sm3 = (G3 char *)smem;
  G3 int *sidx = (G3 int *)(sm3 + 16384);

  bf8_t qr[NQC];
  // ---- buffer resources
  u4_t rk;
  {
    uint64_t b = (uint64_t)kv;
    rk[0] = rfl((uint32_t)b);
    rk[1] = rfl((uint32_t)(b >> 32) | ((uint32_t)(stride_kvn * 2) << 16) | 0x40000000u);
    rk[2] = rfl((uint32_t)skv);
    rk[3] = 0x00020000u;
  }
  u4_t ri;
  {
    uint64_t b = (uint64_t)(indices + (size_t)tok * stride_tm);
    ri[0] = rfl((uint32_t)b);
    ri[1] = rfl((uint32_t)(b >> 32) | 0x40000000u);
    ri[2] = 0x80000000u;
    ri[3] = 0x00020000u;
  }

  // ---- indices of a 1024-key window to LDS
  auto load_indices = [&](int win) {
    const int first = warp * 256 + lane * 4;
    if (first < tlen - win * 1024) {
      const uint32_t lds = rfl(smem_b + 16384 + warp * 1024);
      const uint32_t voff = lane * 16 + warp * 1024;
      const uint32_t soff = win * 4096;
      asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, %3 offen offset:0, lds\n\t"
                   :
                   : "v"(voff), "s"(lds), "s"(ri), "s"(soff)
                   : "memory");
    }
  };
  // entries at or beyond the token's valid length (and beyond the window) must read as invalid; an index buffer shorter than the window leaves stale LDS
  auto fix_tail = [&](int win) {
    const int base = win * 1024;
    if (base + 1024 > tlen) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int i = tid + r * 256;
        if (base + i >= tlen) sidx[i] = -1;
      }
      SCHED();
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n\t" ::: "memory");
      SCHED();
    }
  };
  load_indices(0);
  SCHED();
  asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n\t" ::: "memory");
  SCHED();
  fix_tail(0);
  // ---- Q to registers: head = lane%16 (+16*warp), d = 8*(lane/16) + 32*chunk
  {
    G1 const uint16_t *qb = q + (size_t)tok * stride_qm + (size_t)(hb * 64 + warp * 16 + (lane & 15)) * stride_qh +
                            (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < NQC; i++) qr[i] = *(G1 const bf8_t *)(qb + i * 32);
  }

  // lane mapping of the K gather and of the K/V LDS reads
  // wide V: slot kt holds [16 keys][256 B] of one 128-col group (wave w wrote keys 4w..4w+3). The 64 B window q of key r sits at position q^(r&3), so the
  // 16 lanes of one LDS cycle (4 keys x 4 granules) cover a whole 256 B bank period.
  G3 __fp16 *vrdq[4];
  {
    const int r = lane >> 2, c = lane & 3;
#pragma unroll
    for (int q = 0; q < 4; q++) vrdq[q] = (G3 __fp16 *)(sm3 + r * 256 + 64 * (q ^ (r & 3)) + c * 16);
  }
  const int vw_key = lane >> 4, vw_gl = lane & 15;
  const int vw_voff = (((vw_gl >> 2) ^ (vw_key & 3)) * 4 + (vw_gl & 3)) * 16;   // byte offset of the granule this lane fetches inside the 256 B segment
  // wide K gather: lane s of instr i covers key 8*i + (s>>3), 16B slot gs = s&7 holding granule (gs ^ ((key>>1)&7)) of the key's 128 B segment
  const int kw_gs = lane & 7;
  int kw_key[2], kw_gran[2];
  kw_key[0] = lane >> 3;       kw_gran[0] = kw_gs ^ (kw_key[0] & KSW_MASK);
  kw_key[1] = 8 + (lane >> 3); kw_gran[1] = kw_gs ^ (kw_key[1] & KSW_MASK);
  const uint32_t kw_dst = smem_b + warp * 2048;  // + (sg&1)*8192 + i*1024
  // reader: key = lane&15, granule g = lane>>4 (0..3) inside the 64 B chunk; chunk cc adds 4 granules
  const int kr_key = lane & 15, kr_g = (lane >> 4) & 3;
  G3 char *krd0 = sm3 + kr_key * 128 + ((kr_g) ^ (kr_key & KSW_MASK)) * 16;
  G3 char *krd1 = sm3 + kr_key * 128 + ((4 + kr_g) ^ (kr_key & KSW_MASK)) * 16;

  f4_t acc[32];
#pragma unroll
  for (int i = 0; i < 32; i++) acc[i] = f4_t{0.f, 0.f, 0.f, 0.f};
  float row_max = -INFINITY, row_sum = 0.f;
  const float mscale = sm_scale_log2;

  for (int blk = 0; blk < nblk; blk++) {
    if ((blk & 15) == 0 && blk > 0) {
      load_indices(blk >> 4);
      SCHED();
      asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n\t" ::: "memory");
      SCHED();
      fix_tail(blk >> 4);
    }
    const int ibase = (blk & 15) * 64;
    int kw_id[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int id = sidx[ibase + warp * 16 + kw_key[i]];
      kw_id[i] = id == -1 ? skv : id;
    }

    f4_t accs[4];
#pragma unroll
    for (int t = 0; t < 4; t++) accs[t] = f4_t{0.f, 0.f, 0.f, 0.f};

    // ---- QK, wide gather: 8 segments of 128 B per key (2 chunks each), double buffered, walked from the last segment down.
    auto lks = [&](auto SG) {
      constexpr int sg = decltype(SG)::value;
      dma_row<sg * 128>(kw_id[0], kw_gran[0] * 16, rfl(kw_dst + (sg & 1) * 8192), rk);
      dma_row<sg * 128>(kw_id[1], kw_gran[1] * 16, rfl(kw_dst + (sg & 1) * 8192 + 1024), rk);
    };
    lks(std::integral_constant<int, NQC / 2 - 1>{});
    lks(std::integral_constant<int, NQC / 2 - 2>{});
    SCHED();
    WAIT_BAR(2);
    SCHED();
    Unroll<0, NQC / 2 - 2>::run([&](auto I) {
      constexpr int sg = NQC / 2 - 1 - decltype(I)::value;
      qk_gemm<2 * sg + 1>(qr[2 * sg + 1], krd0, krd1, accs);
      qk_gemm<2 * sg>(qr[2 * sg], krd0, krd1, accs);
      SCHED();
      BAR();
      SCHED();
      lks(std::integral_constant<int, sg - 2>{});
      SCHED();
      WAIT_BAR(2);
      SCHED();
    });
    qk_gemm<3>(qr[3], krd0, krd1, accs);
    qk_gemm<2>(qr[2], krd0, krd1, accs);
    SCHED();
    WAIT_BAR(0);
    SCHED();
    qk_gemm<1>(qr[1], krd0, krd1, accs);
    qk_gemm<0>(qr[0], krd0, krd1, accs);
    SCHED();
    BAR();
    SCHED();

    // ---- mask invalid tokens: key within block = 16*t + 4*(lane/16) + j
    {
      const int g = lane >> 4;
#pragma unroll
      for (int t = 0; t < 4; t++) {
        i4_t ids = *(G3 i4_t *)(sidx + ibase + t * 16 + g * 4);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          if ((uint32_t)ids[j] >= (uint32_t)skv) accs[t][j] = -INFINITY;
        }
      }
    }

    // ---- online softmax
    float bmax = -INFINITY;
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
      for (int j = 0; j < 4; j++) bmax = fmaxf(bmax, accs[t][j]);
    bmax = wmax(bmax);
    const float prev_max = row_max;
    row_max = fmaxf(row_max, bmax);
    const float cur = row_max == -INFINITY ? 0.f : row_max;
    if (blk > 0) {
      const float sc = __builtin_amdgcn_exp2f((prev_max - cur) * mscale);
      row_sum *= sc;
#pragma unroll
      for (int i = 0; i < 32; i++) acc[i] *= sc;
    }
    const float mx_s = cur * mscale;
    bf4_t p[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      float e[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        e[j] = __builtin_amdgcn_exp2f(accs[t][j] * mscale - mx_s);
        row_sum += e[j];
      }
      bf2_t lo = __builtin_hcu_cvt_pk_bf16_f32(0, e[0], 0, e[1], 0);
      bf2_t hi = __builtin_hcu_cvt_pk_bf16_f32(0, e[2], 0, e[3], 0);
      p[t] = bf4_t{lo[0], lo[1], hi[0], hi[1]};
    }
    // ---- V gather indices
    int vrow[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const int id = sidx[ibase + t * 16 + warp * 4 + vw_key];
      vrow[t] = id == -1 ? skv : id;
    }
    SCHED();
    BAR();
    SCHED();

    // ---- PV: slot t holds the 16 keys of tile t for one 128-column group
    auto lv = [&](auto KT, auto NG) {
      constexpr int kt = decltype(KT)::value, ng = decltype(NG)::value;
      dma_row<ng * 256>(vrow[kt], vw_voff, rfl(smem_b + warp * 1024 + kt * 4096), rk);
    };
    auto C = [](int v) { return v; };
    (void)C;
    lv(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    lv(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
    lv(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{});
    lv(std::integral_constant<int, 3>{}, std::integral_constant<int, 0>{});
    SCHED();
    WAIT_BAR(3);
    SCHED();
    Unroll<0, 4>::run([&](auto N) { pv_gemm<0, decltype(N)::value>(p[0], vrdq[decltype(N)::value % 4], acc); });
    SCHED();
    WAIT_BAR(2);
    SCHED();
    lv(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    Unroll<0, 4>::run([&](auto N) { pv_gemm<1, decltype(N)::value>(p[1], vrdq[decltype(N)::value % 4], acc); });
    SCHED();
    WAIT_BAR(2);
    SCHED();
    lv(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    Unroll<0, 4>::run([&](auto N) { pv_gemm<2, decltype(N)::value>(p[2], vrdq[decltype(N)::value % 4], acc); });
    SCHED();
    WAIT_BAR(2);
    SCHED();
    lv(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    Unroll<0, 4>::run([&](auto N) { pv_gemm<3, decltype(N)::value>(p[3], vrdq[decltype(N)::value % 4], acc); });
    SCHED();
    WAIT_BAR(2);
    SCHED();
    lv(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
    // groups 1 and 2: compute group g while group g+1 streams in
    Unroll<1, 3>::run([&](auto GI) {
      constexpr int g = decltype(GI)::value;
      Unroll<0, 4>::run([&](auto N) { pv_gemm<0, g * 4 + decltype(N)::value>(p[0], vrdq[decltype(N)::value % 4], acc); });
      SCHED();
      WAIT_BAR(2);
      SCHED();
      lv(std::integral_constant<int, 0>{}, std::integral_constant<int, g + 1>{});
      Unroll<0, 4>::run([&](auto N) { pv_gemm<1, g * 4 + decltype(N)::value>(p[1], vrdq[decltype(N)::value % 4], acc); });
      SCHED();
      WAIT_BAR(2);
      SCHED();
      lv(std::integral_constant<int, 1>{}, std::integral_constant<int, g + 1>{});
      Unroll<0, 4>::run([&](auto N) { pv_gemm<2, g * 4 + decltype(N)::value>(p[2], vrdq[decltype(N)::value % 4], acc); });
      SCHED();
      WAIT_BAR(2);
      SCHED();
      lv(std::integral_constant<int, 2>{}, std::integral_constant<int, g + 1>{});
      Unroll<0, 4>::run([&](auto N) { pv_gemm<3, g * 4 + decltype(N)::value>(p[3], vrdq[decltype(N)::value % 4], acc); });
      SCHED();
      WAIT_BAR(2);
      SCHED();
      lv(std::integral_constant<int, 3>{}, std::integral_constant<int, g + 1>{});
    });
    // last group: no more loads
    Unroll<0, 4>::run([&](auto N) { pv_gemm<0, 12 + decltype(N)::value>(p[0], vrdq[decltype(N)::value % 4], acc); });
    SCHED();
    WAIT_BAR(2);
    SCHED();
    Unroll<0, 4>::run([&](auto N) { pv_gemm<1, 12 + decltype(N)::value>(p[1], vrdq[decltype(N)::value % 4], acc); });
    SCHED();
    WAIT_BAR(1);
    SCHED();
    Unroll<0, 4>::run([&](auto N) { pv_gemm<2, 12 + decltype(N)::value>(p[2], vrdq[decltype(N)::value % 4], acc); });
    SCHED();
    WAIT_BAR(0);
    SCHED();
    Unroll<0, 4>::run([&](auto N) { pv_gemm<3, 12 + decltype(N)::value>(p[3], vrdq[decltype(N)::value % 4], acc); });
    SCHED();
    BAR();
    SCHED();
  }
  // ---- epilogue
  const float sum = wsum(row_sum);
  const bool bad = (sum == 0.f) || (sum != sum);
  const float inv = bad ? 1.f : 1.f / sum;
  const float lse = bad ? INFINITY : row_max * sm_scale + __logf(sum);
  float oscale = inv;
  if constexpr (HAS_SINK) {
    const float sk = sink[hb * 64 + warp * 16 + (lane & 15)];
    float f;
    if (sk == INFINITY) f = 0.f;
    else if (lse == INFINITY) f = 1.f;
    else f = 1.f / (1.f + __builtin_amdgcn_exp2f((sk - lse) * 1.4426950408889634f));
    oscale = inv * f;
  }
  const int row = warp * 16 + (lane & 15);
  // Stage the wave's 16 heads x 512 d tile through LDS so that a store instruction covers whole 256 B half-rows rather than 16 rows of
  // 64 B. Each wave owns 4 KiB of the (by now idle) K/V ring, so the tile goes out in four 128-d column quarters that reuse that region.
  {
    G3 char *st = sm3 + warp * 4096;
    G1 uint16_t *ob0 = out + (size_t)tok * stride_om + (size_t)(hb * 64 + warp * 16) * stride_oh;
#pragma unroll
    for (int qd = 0; qd < 4; qd++) {                      // 128-d quarter  (acc pairs qd*8 .. qd*8+7)
#pragma unroll
      for (int ni = 0; ni < 4; ni++) {                    // 32-d column group within the quarter
        float a0[4], a1[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          a0[j] = acc[(qd * 4 + ni) * 2][j] * oscale;
          a1[j] = acc[(qd * 4 + ni) * 2 + 1][j] * oscale;
        }
        bf2_t r0 = __builtin_hcu_cvt_pk_bf16_f32(0, a0[0], 0, a1[0], 0);
        bf2_t r1 = __builtin_hcu_cvt_pk_bf16_f32(0, a0[1], 0, a1[1], 0);
        bf2_t r2 = __builtin_hcu_cvt_pk_bf16_f32(0, a0[2], 0, a1[2], 0);
        bf2_t r3 = __builtin_hcu_cvt_pk_bf16_f32(0, a0[3], 0, a1[3], 0);
        bf8_t res = bf8_t{r0[0], r0[1], r1[0], r1[1], r2[0], r2[1], r3[0], r3[1]};
        // lane holds head (lane&15), d = 32*ni + 8*(lane>>4) .. +7 of this quarter ; LDS tile [16 heads][128 d] pitch 256 B, granule swizzle by head
        const int h = lane & 15, g = ni * 4 + (lane >> 4);              // 16 B granule index 0..15 within the 256 B row
        *(G3 bf8_t *)(st + h * 256 + ((g ^ (h & 7)) * 16)) = res;
      }
      // each wave touches only its own region: a wave-level barrier suffices
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      // read back as [16 heads][128 d]: 16 rows x 256 B; one instruction = 4 rows (64 lanes x 16 B), 4 instructions
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int rr = i * 4 + (lane >> 4), gg = lane & 15;
        bf8_t v = *(G3 bf8_t *)(st + rr * 256 + ((gg ^ (rr & 7)) * 16));
        *(G1 bf8_t *)(ob0 + (size_t)rr * stride_oh + qd * 128 + gg * 8) = v;
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
  }
  if (lane < 16) {
    const int hh = hb * 64 + row;
    max_logits[(size_t)tok * stride_mm + hh] = ((HAS_TLEN && tlen == 0) || sum == 0.f) ? -INFINITY : row_max * sm_scale;
    lse_out[(size_t)tok * stride_lm + hh] = lse;
  }
}

// tle.raw entry points: one per (query width, attn_sink, topk_length) so that each variant is compiled as straight-line code
// with no run-time flags. The argument order is the order the Triton launcher kernel passes them in.
#define SPARSE_MLA_ENTRY(NAME, DQK_, SINK_, TLEN_)                                                                     \
  __device__ void NAME(G1 const uint16_t *q, G1 const uint16_t *kv, G1 const int *indices, G1 const int *topk_len_ptr,  \
                       G1 const float *sink, G1 uint16_t *out, G1 float *max_logits, G1 float *lse_out,                \
                       float sm_scale, float sm_scale_log2, int stride_qm, int stride_qh, int stride_kvn,              \
                       int stride_tm, int stride_om, int stride_oh, int stride_mm, int stride_lm, int skv,             \
                       int topk) {                                                                                     \
    sparse_mla_fwd<DQK_, SINK_, TLEN_>(q, kv, indices, topk_len_ptr, sink, out, max_logits, lse_out, sm_scale,        \
                                       sm_scale_log2, stride_qm, stride_qh, stride_kvn, stride_tm, stride_om,          \
                                       stride_oh, stride_mm, stride_lm, skv, topk);                                    \
  }
SPARSE_MLA_ENTRY(SparseMlaFwd512_00, 512, false, false)
SPARSE_MLA_ENTRY(SparseMlaFwd512_01, 512, false, true)
SPARSE_MLA_ENTRY(SparseMlaFwd512_10, 512, true, false)
SPARSE_MLA_ENTRY(SparseMlaFwd512_11, 512, true, true)
SPARSE_MLA_ENTRY(SparseMlaFwd576_00, 576, false, false)
SPARSE_MLA_ENTRY(SparseMlaFwd576_01, 576, false, true)
SPARSE_MLA_ENTRY(SparseMlaFwd576_10, 576, true, false)
SPARSE_MLA_ENTRY(SparseMlaFwd576_11, 576, true, true)
'''

LOG2E = 1.4426950408889634


def _entry_name(dqk: int, has_sink: bool, has_tlen: bool) -> str:
    return f"SparseMlaFwd{dqk}_{int(has_sink)}{int(has_tlen)}"


_KERNELS = {}


def _kernel(dqk: int, has_sink: bool, has_tlen: bool):
    key = (dqk, has_sink, has_tlen)
    kernel = _KERNELS.get(key)
    if kernel is not None:
        return kernel

    from triton.experimental.tle.raw import dialect
    import triton.experimental.tle.language.raw as tle_raw

    source = Path(tempfile.mkstemp(suffix=".hip")[1])
    source.write_text(_HIP_SOURCE)

    @dialect(name="hip",
             file=source,
             extern_func_name=_entry_name(dqk, has_sink, has_tlen))
    def body(*args, **kwargs):
        ...

    @triton.jit
    def kernel_impl(q, kv, indices, topk_len, sink, out, max_logits, lse,
                    sm_scale, sm_scale_log2, stride_qm, stride_qh, stride_kvn,
                    stride_tm, stride_om, stride_oh, stride_mm, stride_lm, skv,
                    topk):
        tle_raw.call(body, [
            q,
            kv,
            indices,
            topk_len,
            sink,
            out,
            max_logits,
            lse,
            sm_scale,
            sm_scale_log2,
            stride_qm,
            stride_qh,
            stride_kvn,
            stride_tm,
            stride_om,
            stride_oh,
            stride_mm,
            stride_lm,
            skv,
            topk,
        ])

    _KERNELS[key] = kernel_impl
    return kernel_impl


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink=None,
    topk_length=None,
):
    """Same contract as the Triton kernel in ``flashmla_sparse``."""
    sq, hq, dqk = q.shape
    skv = kv.shape[0]
    topk = indices.shape[-1]

    out = torch.empty((sq, hq, d_v), device=q.device, dtype=q.dtype)
    max_logits = torch.empty((sq, hq), device=q.device, dtype=torch.float32)
    lse = torch.empty((sq, hq), device=q.device, dtype=torch.float32)
    if sq == 0:
        return out, max_logits, lse

    has_sink = attn_sink is not None
    has_tlen = topk_length is not None
    # The entry points are compiled per flag, so an absent operand still needs a
    # valid pointer; anything readable will do because the flag folds the load away.
    topk_len_arg = topk_length if has_tlen else indices
    sink_arg = attn_sink if has_sink else max_logits

    kernel = _kernel(dqk, has_sink, has_tlen)
    kernel[(hq // 64, sq)](
        q,
        kv,
        indices,
        topk_len_arg,
        sink_arg,
        out,
        max_logits,
        lse,
        float(sm_scale),
        float(sm_scale * LOG2E),
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        indices.stride(0),
        out.stride(0),
        out.stride(1),
        max_logits.stride(0),
        lse.stride(0),
        skv,
        topk,
        num_warps=4,
    )
    return out, max_logits, lse
