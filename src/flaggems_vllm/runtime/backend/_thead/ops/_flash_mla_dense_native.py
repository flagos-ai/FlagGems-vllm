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

"""PPU-ZW810E localized native INT8 MMA + 64-SM dp4a repair for dense W8A8 MLA.

Stock FlagTree PPU (0.7.1.dev20261208) spills 43-464 registers on pure Triton/TLE
dense W8A8 kernels (13% INT8 Tensor Core utilization, ~0.56x vs native BF16).
This module keeps scheduling, split-K reduction, and Python dispatch in Triton
while confining the zero-spill inner MMA loop and 64-SM exact FP32 dp4a repair
helper to localized PPU LLVM bitcode compiled on demand via the PPU SDK clang++.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language import core
from triton.runtime.cache import get_cache_manager

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

from flaggems_vllm.runtime.backend._thead.ops._flash_mla_w8a8_common import (
    HEAD_DIM_NOPE,
    has_ppu_sparse_fast_path_hw,
    prep_flat_q2_kernel,
    sort_requests_kernel,
)

# Repair workspace cap: up to 128 simultaneously flagged heads use adaptive Split-K
# (n_bad * rs <= 256 so split repair always finishes in 1 wave; 4 MiB FP32);
# >128 flagged heads run single-split directly to Out.
MAX_REPAIR_SPLIT_HEADS = 128
MAX_REPAIR_SPLITS = 16
REPAIR_GRID_CTAS = 256
MAX_SPLIT_WORKSPACE_BYTES = 512 * 1024 * 1024

# Localized PPU dense W8A8 MMA kernel (zero register spills across BH=16/32/64):
# - Double-buffered cp.async.cg paged KV + BF16 RoPE loads (zero-fills out-of-range
#   tail tokens so NaNs in inactive cache slots are never read into SMEM).
# - Q kept in registers (qfrag[16], qrfrag[4]) with exact zero-variance tile-0
#   calibration (std_iso = ||q_h||_2 * RMS(||k_t||_2) / 24 gated by empirical std0).
# - Fixed-anchor U8xS8 PV MMA accumulating directly into INT32 with sound L1 error
#   and INT32 overflow guards (any flagged head is repaired in exact FP32).
NATIVE_DENSE_SOURCE = rb"""
#ifndef BH_VAL
#define BH_VAL 64
#endif
#ifndef BN_VAL
#define BN_VAL 128
#endif
#ifndef W_VAL
#define W_VAL 16
#endif
#ifndef PV_HW
#define PV_HW 2
#endif
#ifndef SPLITS
#define SPLITS 1
#endif
#ifndef PACKED_Q2
#define PACKED_Q2 0
#endif
#ifndef CAUSAL_Q2
#define CAUSAL_Q2 0
#endif
#ifndef USE_ORDER
#define USE_ORDER 0
#endif
#ifndef FLAT_Q2
#define FLAT_Q2 0
#endif

constexpr int BH = BH_VAL, BN = BN_VAL, W = W_VAL, CUBE = 256, ROPE = 64;
constexpr float FACTOR = 250.0f;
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
extern "C" float sqrtf_approx(float) asm("llvm.nvvm.sqrt.approx.ftz.f");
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

INLINE u32 word(S<i8> *s, int t, int col) {
  return *(S<u32> *)(s + sw(t, col));
}

INLINE int dp4a(u32 a, u32 b, int c) {
  int r;
  asm("ppu.dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

INLINE float bf2f(u16 x) {
  return __builtin_bit_cast(float, ((u32)x) << 16);
}

INLINE float sq_bf2(u32 w) {
  float a = bf2f((u16)(w & 0xffff)), b = bf2f((u16)(w >> 16));
  return a * a + b * b;
}

INLINE float fshfl_xor(float v, int mask) {
  return __builtin_bit_cast(
      float, shfl(-1, __builtin_bit_cast(int, v), (tid_x() & 31) ^ mask, 31));
}

extern "C" u32 ppu_dense_mla(
    u64 qp, u64 qrp, u64 vp, u64 krp, u64 qsp, u64 ksp,
    u64 tblp, u64 lenp, u64 orderp, u64 outp, u64 lsep, u64 errp,
    u32 shared, int raw_batch, int headblock, int split_idx,
    int slot_heads, int table_stride, float scale_log2) {
  constexpr int WM = BH / 16, WN = W / WM, NT = BN / 16 / WN;
  unsigned tid = tid_x(), lane = tid & 31, warp = tid >> 5;
  unsigned score_warp = (warp % WM) * WN + warp / WM;
  unsigned hm = score_warp / WN, wn = score_warp % WN;
  unsigned lr = lane >> 2, quad = lane & 3;
  int head = hm * 16 + lr;

  int slot_id = USE_ORDER ? ((G<int> *)orderp)[raw_batch] : raw_batch;
  int real_b = FLAT_Q2 ? (slot_id >> 1) : slot_id;
  int seqlen = ((G<int> *)lenp)[slot_id];

  int total_tiles = (seqlen + BN - 1) / BN;
  int tile_begin = (SPLITS > 1) ? (total_tiles * split_idx) / SPLITS : 0;
  int tile_end = (SPLITS > 1) ? (total_tiles * (split_idx + 1)) / SPLITS : total_tiles;
  int src_begin = tile_begin * BN;
  int src_end = tile_end * BN;
  if (src_end > seqlen) src_end = seqlen;
  int eff_end =
      (CAUSAL_Q2 && hm < (WM / 2) && src_end == seqlen && seqlen > 0)
          ? (seqlen - 1)
          : src_end;
  int split_len = src_end > src_begin ? (src_end - src_begin) : 0;
  int eff_len_h = eff_end > src_begin ? (eff_end - src_begin) : 0;

  G<int> *tbl = (G<int> *)tblp + (u64)real_b * table_stride;
  G<float> *ks = (G<float> *)ksp;
  G<i8> *v = (G<i8> *)vp;
  u64 q_head_base = (u64)slot_id * slot_heads + headblock * BH + head;
  G<u32> *q = (G<u32> *)qp + q_head_base * 128;
  G<u32> *qr = (G<u32> *)qrp + q_head_base * 32;
  float qs[2] = {((G<float> *)qsp)[q_head_base] * scale_log2,
                 ((G<float> *)qsp)[q_head_base + 8] * scale_log2};

  S<i8> *tiles = (S<i8> *)(u64)shared;
  S<i8> *ropes = tiles + 2 * BN * 512;
  S<u32> *packed = (S<u32> *)(ropes + 2 * BN * ROPE * 2);
  S<float> *allscales = (S<float> *)(packed + BH * BN / 4);
  S<float> *sums = allscales + 2 * BN;

  int total_pages = (seqlen + 63) >> 6;
  float anchor = 1e-30f;
  float z_peak = 0.f;
  if (split_len > 0) {
    int p0 = tbl[src_begin >> 6];
    float k_loc = (tid < 64 && (int)tid < split_len) ? ks[(u64)p0 * 64 + tid] : 0.f;
    float k_sum = k_loc;
    UNROLL for (int a = 1; a < 32; a *= 2) k_sum += fshfl_xor(k_sum, a);
    if (lane == 0 && warp < 2) sums[warp] = k_sum;
    sync();
    float cnt = split_len < 64 ? (float)split_len : 64.f;
    float kmean = (sums[0] + sums[1]) / cnt;
    anchor = kmean * 0.95f;
    if (!(anchor > 1e-30f)) anchor = 1e-30f;
    float ln_l = split_len > 2 ? lg2((float)split_len) * 0.69314718f : 0.69314718f;
    float raw_z = sqrtf_approx(2.f * ln_l);
    float cap_z =
        (split_len <= 4096) ? 3.36f : ((split_len <= 8192) ? 3.30f : 3.26f);
    z_peak = (raw_z * 0.92f < cap_z) ? (raw_z * 0.92f) : cap_z;
  }
  float factor = FACTOR / anchor;

  F qrfrag[4];
  UNROLL for (int k = 0; k < 4; ++k) {
    int off = k * 8 + quad;
    qrfrag[k] = {{qr[off], qr[off + 4], qr[off + 8 * 32], qr[off + 8 * 32 + 4]}};
  }
  F qfrag[16];
  UNROLL for (int k = 0; k < 16; ++k) {
    int off = k * 8 + quad;
    qfrag[k] = {{q[off], q[off + 4], q[off + 8 * 128], q[off + 8 * 128 + 4]}};
  }

  constexpr int pv_head_warps = PV_HW, pv_feature_warps = W / PV_HW;
  constexpr int head_tiles = WM / pv_head_warps;
  constexpr int feature_tiles = 512 / (16 * pv_feature_warps);
  unsigned value_warp = (warp * 5) % W;
  const int pv_head = value_warp / pv_feature_warps;
  const int pv_feature = value_warp % pv_feature_warps;
  C value_acc[head_tiles][feature_tiles] = {};
  float den[2] = {0.f, 0.f}, err[2] = {0.f, 0.f};
  float m_shift[2] = {0.f, 0.f};

  constexpr int PER = BN / W;
  auto copy_tile = [&](int src, int slot) {
    int pg_idx = src >> 6;
    int p0 = pg_idx < total_pages ? tbl[pg_idx] : 0;
    int p1 = (BN == 128 && (pg_idx + 1) < total_pages) ? tbl[pg_idx + 1] : p0;
    int t_base = warp * PER;
    int pg = (t_base < 64) ? p0 : p1;
    u64 tok_pg_base = (u64)pg * 64 + (t_base & 63);
    u64 v_base = (u64)(v + tok_pg_base * 512) + lane * 16;
    UNROLL for (int j = 0; j < PER; ++j) {
      int t = t_base + j;
      bool good = (src + t) < src_end;
      u32 dst = shared + slot * BN * 512 + sw(t, lane * 16);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :: "r"(dst), "l"(v_base + (u64)j * 512),
                      "r"(good ? 16 : 0) : "memory");
    }
    u64 kr_base = krp + (tok_pg_base + (lane >> 3)) * 128 + (lane & 7) * 16;
    UNROLL for (int j = 0; j < PER / 4; ++j) {
      int tt = t_base + j * 4 + (lane >> 3);
      bool good = (src + tt) < src_end;
      u32 dst = shared + 2 * BN * 512 + slot * BN * 128 + tt * 128 +
                (((lane & 7) * 16) ^ ((tt & 7) * 16));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :: "r"(dst), "l"(kr_base + (u64)j * 4 * 128),
                      "r"(good ? 16 : 0) : "memory");
    }
    if (lane < PER) {
      int tt = t_base + lane;
      bool good = (src + tt) < src_end;
      u32 dst = (u32)(u64)(allscales + slot * BN + tt);
      u64 src_s = (u64)(ks + tok_pg_base + lane);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                   :: "r"(dst), "l"(src_s), "r"(good ? 4 : 0) : "memory");
    }
    commit();
  };

  // Peel tile-0 empirical mean0 and exact zero-variance std_iso (gated by std0).
  if (split_len > 0) {
    copy_tile(src_begin, 0);
    wait0(0);
    sync();
    {
      u32 smbase = shared;
      S<float> *scales = allscales;
      C scores0[NT] = {};
      UNROLL for (int k = 0; k < 16; ++k)
        UNROLL for (int j = 0; j < NT; ++j) {
          int t = (wn + j * WN) * 16 + (lane & 7) + (lane & 16) / 2;
          int col = k * 32 + (lane & 8) * 2;
          u32 addr = smbase + sw(t, col);
          F b;
          asm("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
              : "=r"(b.f[0]), "=r"(b.f[1]), "=r"(b.f[2]), "=r"(b.f[3])
              : "r"(addr) : "memory");
          mma(scores0[j], qfrag[k], b);
        }
      float m0[2] = {-1e30f, -1e30f}, s0[2] = {0.f, 0.f}, s2[2] = {0.f, 0.f};
      UNROLL for (int j = 0; j < NT; ++j) {
        int nt = wn + j * WN;
        FC rr0 = {};
        UNROLL for (int k = 0; k < 4; ++k) {
          int tt = nt * 16 + (lane & 7) + (lane & 16) / 2;
          int col = k * 32 + (lane & 8) * 2;
          u32 addr = shared + 2 * BN * 512 + tt * 128 + (col ^ ((tt & 7) * 16));
          F f;
          asm("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
              : "=r"(f.f[0]), "=r"(f.f[1]), "=r"(f.f[2]), "=r"(f.f[3])
              : "r"(addr) : "memory");
          fmma(rr0, qrfrag[k], f);
        }
        UNROLL for (int i = 0; i < 4; ++i) {
          int t = nt * 16 + quad + i * 4;
          if ((src_begin + t) < eff_end) {
            UNROLL for (int rr = 0; rr < 2; ++rr) {
              float lg =
                  ((float)scores0[j].c[rr * 4 + i] + rr0.c[rr * 4 + i]) *
                  qs[rr] * scales[t];
              m0[rr] = lg > m0[rr] ? lg : m0[rr];
              s0[rr] += lg;
              s2[rr] += lg * lg;
            }
          }
        }
      }
      int t0_cnt_tile = split_len < BN ? split_len : BN;
      float inv_cnt_tile = t0_cnt_tile > 0 ? (1.f / (float)t0_cnt_tile) : 0.f;
      int t0_cnt_h = eff_len_h < BN ? eff_len_h : BN;
      float inv_cnt_h = t0_cnt_h > 0 ? (1.f / (float)t0_cnt_h) : 0.f;

      float k2_warp = 0.f;
      UNROLL for (int j = 0; j < PER; ++j) {
        int t = warp * PER + j;
        if (t < t0_cnt_tile) {
          int k2_i = 0;
          UNROLL for (int c4 = 0; c4 < 4; ++c4) {
            u32 kw = word(tiles, t, lane * 16 + c4 * 4);
            k2_i = dp4a(kw, kw, k2_i);
          }
          u32 krw = *(S<u32> *)(ropes + t * 128 + ((lane * 4) ^ ((t & 7) * 16)));
          float k2_t = (float)k2_i + sq_bf2(krw);
          UNROLL for (int m = 16; m >= 1; m >>= 1) k2_t += fshfl_xor(k2_t, m);
          float ksc = scales[t];
          k2_warp += k2_t * ksc * ksc;
        }
      }
      float q_norm[2];
      UNROLL for (int rr = 0; rr < 2; ++rr) {
        int q2_i = 0;
        UNROLL for (int k = 0; k < 16; ++k) {
          q2_i = dp4a(qfrag[k].f[rr * 2], qfrag[k].f[rr * 2], q2_i);
          q2_i = dp4a(qfrag[k].f[rr * 2 + 1], qfrag[k].f[rr * 2 + 1], q2_i);
        }
        float q2_r = 0.f;
        UNROLL for (int k = 0; k < 4; ++k)
          q2_r += sq_bf2(qrfrag[k].f[rr * 2]) + sq_bf2(qrfrag[k].f[rr * 2 + 1]);
        float q2_tot = (float)q2_i + q2_r;
        q2_tot += fshfl_xor(q2_tot, 1);
        q2_tot += fshfl_xor(q2_tot, 2);
        q_norm[rr] = sqrtf_approx(q2_tot > 0.f ? q2_tot : 0.f) * qs[rr];
      }
      UNROLL for (int rr = 0; rr < 2; ++rr) {
        float mx = m0[rr];
        float x1 = fshfl_xor(mx, 1); mx = x1 > mx ? x1 : mx;
        float x2 = fshfl_xor(mx, 2); mx = x2 > mx ? x2 : mx;
        float sm = s0[rr]; sm += fshfl_xor(sm, 1); sm += fshfl_xor(sm, 2);
        float q2 = s2[rr]; q2 += fshfl_xor(q2, 1); q2 += fshfl_xor(q2, 2);
        if (quad == 0) {
          sums[wn * BH + head + 8 * rr] = mx;
          sums[(WN + wn) * BH + head + 8 * rr] = sm;
          sums[(2 * WN + wn) * BH + head + 8 * rr] = q2;
        }
      }
      if (lane == 0) sums[3 * WN * BH + warp] = k2_warp;
      sync();
      float k2_sum = 0.f;
      UNROLL for (int w = 0; w < W; ++w) k2_sum += sums[3 * WN * BH + w];
      float k_rms =
          sqrtf_approx(k2_sum * inv_cnt_tile > 0.f ? k2_sum * inv_cnt_tile : 0.f) *
          (1.f / 24.f);
      sync();
      UNROLL for (int rr = 0; rr < 2; ++rr) {
        int hr = head + 8 * rr;
        float mt = -1e30f, st = 0.f, qt = 0.f;
        UNROLL for (int w = 0; w < WN; ++w) {
          float vm = sums[w * BH + hr];
          mt = vm > mt ? vm : mt;
          st += sums[(WN + w) * BH + hr];
          qt += sums[(2 * WN + w) * BH + hr];
        }
        float mean0 = st * inv_cnt_h;
        float var0 = qt * inv_cnt_h - mean0 * mean0;
        float std0 = var0 > 0.f ? sqrtf_approx(var0) : 0.f;
        float std_iso = q_norm[rr] * k_rms;
        float std_use =
            (std0 >= 0.60f * std_iso && std0 <= 1.50f * std_iso) ? std_iso : std0;
        float est_peak = mean0 + std_use * z_peak;
        float ms = (eff_len_h > BN)
                       ? est_peak
                       : ((eff_len_h > 0 && mt > -1e29f) ? mt : 0.f);
        m_shift[rr] = ms;
        if (wn == 0 && quad == 0) sums[3 * WN * BH + hr] = ms;
      }
      sync();
    }
  } else {
    if (wn == 0 && quad == 0) {
      sums[3 * WN * BH + head] = 0.f;
      sums[3 * WN * BH + head + 8] = 0.f;
    }
    sync();
  }

  for (int src = src_begin; src < src_end; src += BN) {
    int slot = ((src - src_begin) / BN) & 1;
    if (src > src_begin) {
      wait0(0);
      sync();
    }
    u32 smbase = shared + slot * BN * 512;
    S<float> *scales = allscales + slot * BN;
    if (src + BN < src_end) copy_tile(src + BN, 1 - slot);

    C scores[NT] = {};
    {
      F bs[NT];
      UNROLL for (int j = 0; j < NT; ++j) {
        int t = (wn + j * WN) * 16 + (lane & 7) + (lane & 16) / 2;
        u32 addr = smbase + sw(t, (lane & 8) * 2);
        asm("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(bs[j].f[0]), "=r"(bs[j].f[1]), "=r"(bs[j].f[2]),
              "=r"(bs[j].f[3])
            : "r"(addr)
            : "memory");
      }
      UNROLL for (int k = 0; k < 16; ++k) {
        F bn[NT];
        if (k + 1 < 16) {
          UNROLL for (int j = 0; j < NT; ++j) {
            int t = (wn + j * WN) * 16 + (lane & 7) + (lane & 16) / 2;
            int col = (k + 1) * 32 + (lane & 8) * 2;
            u32 addr = smbase + sw(t, col);
            asm("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, "
                "[%4];"
                : "=r"(bn[j].f[0]), "=r"(bn[j].f[1]), "=r"(bn[j].f[2]),
                  "=r"(bn[j].f[3])
                : "r"(addr)
                : "memory");
          }
        }
        UNROLL for (int j = 0; j < NT; ++j)
          mma(scores[j], qfrag[k], bs[j]);
        if (k + 1 < 16) {
          UNROLL for (int j = 0; j < NT; ++j) bs[j] = bn[j];
        }
      }
    }
    FC rrscore[NT];
    UNROLL for (int j = 0; j < NT; ++j)
      UNROLL for (int e = 0; e < 8; ++e) rrscore[j].c[e] = (float)scores[j].c[e];
    UNROLL for (int k = 0; k < 4; ++k) {
      F fs[NT];
      UNROLL for (int j = 0; j < NT; ++j) {
        int tt = (wn + j * WN) * 16 + (lane & 7) + (lane & 16) / 2;
        int col = k * 32 + (lane & 8) * 2;
        u32 addr = shared + 2 * BN * 512 + slot * BN * 128 + tt * 128 +
                   (col ^ ((tt & 7) * 16));
        asm("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(fs[j].f[0]), "=r"(fs[j].f[1]), "=r"(fs[j].f[2]),
              "=r"(fs[j].f[3])
            : "r"(addr)
            : "memory");
      }
      UNROLL for (int j = 0; j < NT; ++j)
        fmma(rrscore[j], qrfrag[k], fs[j]);
    }
    UNROLL for (int j = 0; j < NT; ++j) {
      int nt = wn + j * WN;
      float kscs[4];
      bool valids[4];
      UNROLL for (int i = 0; i < 4; ++i) {
        int t = nt * 16 + quad + i * 4;
        kscs[i] = scales[t];
        valids[i] = (src + t) < eff_end;
      }
      UNROLL for (int rr = 0; rr < 2; ++rr) {
        u32 z[4];
        UNROLL for (int i = 0; i < 4; ++i) {
          float ksc = kscs[i];
          bool valid = valids[i];
          float p = valid ? ex2(rrscore[j].c[rr * 4 + i] * (qs[rr] * ksc) -
                                m_shift[rr])
                          : 0.f;
          den[rr] += p;
          float norm = p * (ksc * factor);
          u32 qv = (u32)round_nearest(norm < 255.f ? norm : 255.f);
          z[i] = qv;
          float res = __builtin_fabsf(norm - (float)qv);
          bool unsafe = valid && !(p < 1e16f);
          err[rr] += unsafe ? __builtin_inff() : res;
        }
        int offset =
            (hm * (BN / 32) + nt / 2) * 128 + (rr * 2 + (nt & 1)) * 32 + lane;
        packed[offset] = pack_probabilities(z);
      }
    }
    sync();
    UNROLL for (int k = 0; k < BN / 32; ++k) {
      F ah[head_tiles];
      UNROLL for (int m = 0; m < head_tiles; ++m)
        UNROLL for (int i = 0; i < 4; ++i) {
          int off =
              ((pv_head + m * pv_head_warps) * (BN / 32) + k) * 128 + i * 32 + lane;
          ah[m].f[i] = packed[off];
        }
      {
        int r8 = lane & 7;
        int t = k * 32 + (lane & 24) + (r8 >> 1) + ((r8 & 1) << 2);
        u32 r0, r1, r2, r3;
        u32 a0 = smbase + sw(t, 16 * pv_feature);
        asm("ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, "
            "[%4];"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
            : "r"(a0)
            : "memory");
        UNROLL for (int j = 0; j < feature_tiles; ++j) {
          u32 n0 = 0, n1 = 0, n2 = 0, n3 = 0;
          if (j + 1 < feature_tiles) {
            u32 an =
                smbase + sw(t, 16 * (pv_feature + (j + 1) * pv_feature_warps));
            asm("ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                "{%0,%1,%2,%3}, [%4];"
                : "=r"(n0), "=r"(n1), "=r"(n2), "=r"(n3)
                : "r"(an)
                : "memory");
          }
          F b = {{perm(r0, r1, 0x6420), perm(r2, r3, 0x6420),
                  perm(r0, r1, 0x7531), perm(r2, r3, 0x7531)}};
          UNROLL for (int m = 0; m < head_tiles; ++m)
            umma(value_acc[m][j], ah[m], b);
          r0 = n0;
          r1 = n1;
          r2 = n2;
          r3 = n3;
        }
      }
    }
  }

  UNROLL for (int r = 0; r < 2; ++r) {
    float z = den[r]; z += fshfl_xor(z, 1); z += fshfl_xor(z, 2);
    float a = err[r]; a += fshfl_xor(a, 1); a += fshfl_xor(a, 2);
    if (quad == 0) {
      sums[wn * BH + head + 8 * r] = z;
      sums[WN * BH + wn * BH + head + 8 * r] = a;
    }
  }
  sync();

  UNROLL for (int m = 0; m < head_tiles; ++m)
    UNROLL for (int r = 0; r < 2; ++r) {
      int hr = (pv_head + m * pv_head_warps) * 16 + lr + 8 * r;
      float total = 0.f, delta = 0.f;
      UNROLL for (int n = 0; n < WN; ++n) {
        total += sums[n * BH + hr];
        delta += sums[(n + WN) * BH + hr];
      }
      float ms_fin = sums[3 * WN * BH + hr];
      float inv_tot = total > 0.f ? (1.f / total) : 0.f;
      float unit = (anchor / FACTOR) * inv_tot;

      u64 ix;
      if constexpr (SPLITS > 1) {
        if constexpr (FLAT_Q2) {
          ix = ((u64)real_b * SPLITS + split_idx) * (2 * slot_heads) +
               (u64)(slot_id & 1) * slot_heads + headblock * BH + hr;
        } else {
          ix = ((u64)real_b * SPLITS + split_idx) * slot_heads +
               headblock * BH + hr;
        }
      } else {
        ix = (u64)slot_id * slot_heads + headblock * BH + hr;
      }

      if (quad == 0 && pv_feature == 0) {
        int eff_end_hr =
            (CAUSAL_Q2 && hr < (BH / 2) && src_end == seqlen && seqlen > 0)
                ? (seqlen - 1)
                : src_end;
        bool empty_h = (eff_end_hr <= src_begin);
        float bound = delta * unit * 128.f;
        // 62000 * 255 * 128 = 2.02e9 < INT32_MAX guarantees zero INT32 overflow.
        if (!(anchor <= 1e16f && total > 0.f && total < 1e30f &&
              split_len <= 62000)) {
          bound = empty_h ? 0.f : __builtin_inff();
        }
        ((G<float> *)errp)[ix] = bound;
        float lse_val = total > 0.f
                            ? (ms_fin + lg2(total)) * 0.6931471805599453f
                            : -__builtin_inff();
        if constexpr (SPLITS == 1) {
          u64 lse_ix;
          if constexpr (FLAT_Q2) {
            lse_ix = (u64)real_b * (2 * slot_heads) +
                     (u64)(headblock * BH + hr) * 2 + (slot_id & 1);
          } else if constexpr (PACKED_Q2) {
            int q_out = hr >= (BH / 2) ? 1 : 0;
            int h_out = hr - q_out * (BH / 2);
            lse_ix = (u64)real_b * BH + (u64)h_out * 2 + q_out;
          } else {
            lse_ix = ix;
          }
          ((G<float> *)lsep)[lse_ix] =
              total > 0.f ? lse_val : __builtin_inff();
        } else {
          ((G<float> *)lsep)[ix] = lse_val;
        }
      }

      UNROLL for (int j = 0; j < feature_tiles; ++j)
        UNROLL for (int a = 0; a < 4; ++a) {
          float outv = (float)value_acc[m][j].c[r * 4 + a] * unit;
          int c16 = ((a & 1) * 4 + quad) * 2 + (a >> 1);
          u64 dest =
              ix * 512 + (pv_feature + j * pv_feature_warps) * 16 + c16;
          if constexpr (SPLITS == 1)
            ((G<u16> *)outp)[dest] = bf(outv);
          else
            ((G<float> *)outp)[dest] = outv;
        }
    }
  return tid;
}
"""

# GPU-only CUDA-Graph-safe exact FP32 dp4a repair running across all 64 vector SMs:
# 1) ppu_compact_bad: single-CTA scan of Err[0..B*Q*H-1] (~0.006 ms)
# 2) ppu_repair_splitk: 256-CTA x 16-warp adaptive Split-K (rs in {16,8,4,2,1})
#    returning immediately in ~0.005 ms when n_bad == 0
# 3) ppu_repair_merge: merges rs > 1 repair splits in ~0.015 ms
NATIVE_DENSE_REPAIR_SOURCE = rb"""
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
extern "C" int shfl(int, int, int, int) asm("llvm.nvvm.shfl.sync.idx.i32");

#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("clang loop unroll(full)")

struct U32x4 { u32 x, y, z, w; };

INLINE U32x4 ld128(u64 addr) {
  U32x4 r;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(addr) : "memory");
  return r;
}

INLINE int dp4a(u32 a, u32 b, int c) {
  int r;
  asm("ppu.dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

INLINE float fshfl_xor(float v, int mask) {
  return __builtin_bit_cast(
      float, shfl(-1, __builtin_bit_cast(int, v), (tid_x() & 31) ^ mask, 31));
}

INLINE float bf2f(u16 x) {
  return __builtin_bit_cast(float, ((u32)x) << 16);
}

INLINE u16 f2bf(float x) {
  u32 a = __builtin_bit_cast(u32, x);
  return (a + 0x7fff + ((a >> 16) & 1)) >> 16;
}

INLINE int atomic_add_g(G<int> *p, int v) {
  int old;
  asm volatile("atom.global.add.s32 %0, [%1], %2;"
               : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

extern "C" u32 ppu_compact_bad(u64 errp, u64 bad_idsp, u64 bad_cntp, int total_n) {
  unsigned tid = tid_x();
  G<float> *err = (G<float> *)errp;
  G<int> *ids = (G<int> *)bad_idsp;
  G<int> *cnt = (G<int> *)bad_cntp;
  if (tid == 0) cnt[0] = 0;
  sync();
  for (int i = (int)tid; i < total_n; i += 512) {
    float eb = err[i];
    if (!(eb <= 0.14f)) {
      int pos = atomic_add_g(cnt, 1);
      ids[pos] = i;
    }
  }
  return tid;
}

extern "C" u32 ppu_repair_splitk(
    u64 qp, u64 qrp, u64 vp, u64 krp, u64 qsp, u64 ksp,
    u64 tblp, u64 lenp, u64 outp, u64 lsep,
    u64 bad_idsp, u64 bad_cntp, u64 rpart_outp, u64 rpart_mp, u64 rpart_dp,
    u32 shared, int cta_id, int grid_n, int total_heads, int heads, int queries,
    int causal, int table_stride, float scale_log2) {
  int n_bad = ((G<int> *)bad_cntp)[0];
  if (n_bad <= 0) return 0;

  int rs = (n_bad <= 16) ? 16
         : ((n_bad <= 32) ? 8
         : ((n_bad <= 64) ? 4
         : ((n_bad <= 128) ? 2 : 1)));
  int total_work = n_bad * rs;
  if (cta_id >= total_work) return 0;

  unsigned tid = tid_x(), lane = tid & 31, warp = tid >> 5;
  G<int> *bad_ids = (G<int> *)bad_idsp;
  G<u32> *kr = (G<u32> *)krp;
  G<float> *ks = (G<float> *)ksp;
  S<float> *sm_acc = (S<float> *)(u64)shared;
  S<float> *sm_m = sm_acc + 16 * 512;
  S<float> *sm_d = sm_m + 16;

  for (int wi = cta_id; wi < total_work; wi += grid_n) {
    int bi = wi / rs;
    int sp = wi % rs;
    int pid = bad_ids[bi];
    int batch = pid / total_heads;
    int th_idx = pid % total_heads;
    int q_idx = th_idx / heads;
    int h_idx = th_idx % heads;
    int seqlen = ((G<int> *)lenp)[batch];
    int eff_len =
        (causal && queries == 2 && q_idx == 0 && seqlen > 0) ? (seqlen - 1) : seqlen;
    G<int> *tbl = (G<int> *)tblp + (u64)batch * table_stride;

    float qs_val = ((G<float> *)qsp)[pid] * scale_log2;
    U32x4 qw = ld128(qp + (u64)pid * 512 + lane * 16);
    u32 qrw = ((G<u32> *)qrp)[(u64)pid * 32 + lane];
    float qr0 = bf2f((u16)(qrw & 0xffff));
    float qr1 = bf2f((u16)(qrw >> 16));

    float acc[16] = {};
    float m_i = -__builtin_inff();
    float d_i = 0.f;

    int n_pages = (eff_len + 63) >> 6;
    int p_begin = (n_pages * sp) / rs;
    int p_end = (n_pages * (sp + 1)) / rs;
    for (int p = p_begin + (int)warp; p < p_end; p += 16) {
      int pg = tbl[p];
      int tok_start = p * 64;
      int tok_cnt = eff_len - tok_start;
      if (tok_cnt > 64) tok_cnt = 64;
      u64 pg_tok0 = (u64)pg * 64;
      if (tok_cnt > 0) {
        U32x4 kw = ld128(vp + pg_tok0 * 512 + lane * 16);
        u32 krw = kr[pg_tok0 * 32 + lane];
        float ksc = ks[pg_tok0];
        for (int t = 0; t < tok_cnt; ++t) {
          U32x4 kw_n = kw;
          u32 krw_n = krw;
          float ksc_n = ksc;
          if (t + 1 < tok_cnt) {
            u64 tn = pg_tok0 + t + 1;
            kw_n = ld128(vp + tn * 512 + lane * 16);
            krw_n = kr[tn * 32 + lane];
            ksc_n = ks[tn];
          }
          int dot = dp4a(qw.x, kw.x, 0);
          dot = dp4a(qw.y, kw.y, dot);
          dot = dp4a(qw.z, kw.z, dot);
          dot = dp4a(qw.w, kw.w, dot);
          float rdot =
              qr0 * bf2f((u16)(krw & 0xffff)) + qr1 * bf2f((u16)(krw >> 16));
          float sum_l = (float)dot + rdot;
          UNROLL for (int m = 16; m >= 1; m >>= 1) sum_l += fshfl_xor(sum_l, m);
          float lg = sum_l * qs_val * ksc;
          float pr;
          if (lg > m_i) {
            float al = d_i > 0.f ? ex2(m_i - lg) : 0.f;
            d_i = d_i * al + 1.f;
            m_i = lg;
            pr = 1.f;
            UNROLL for (int i = 0; i < 16; ++i) acc[i] *= al;
          } else {
            pr = ex2(lg - m_i);
            d_i += pr;
          }
          float wv = pr * ksc;
          u32 kws[4] = {kw.x, kw.y, kw.z, kw.w};
          UNROLL for (int wi4 = 0; wi4 < 4; ++wi4) {
            u32 w = kws[wi4];
            acc[wi4 * 4 + 0] += wv * (float)(i8)(w & 0xff);
            acc[wi4 * 4 + 1] += wv * (float)(i8)((w >> 8) & 0xff);
            acc[wi4 * 4 + 2] += wv * (float)(i8)((w >> 16) & 0xff);
            acc[wi4 * 4 + 3] += wv * (float)(i8)((w >> 24) & 0xff);
          }
          kw = kw_n;
          krw = krw_n;
          ksc = ksc_n;
        }
      }
    }

    UNROLL for (int i = 0; i < 16; ++i)
      sm_acc[warp * 512 + lane * 16 + i] = acc[i];
    if (lane == 0) {
      sm_m[warp] = m_i;
      sm_d[warp] = d_i;
    }
    sync();

    if (warp == 0) {
      float mg = -__builtin_inff();
      UNROLL for (int w = 0; w < 16; ++w) {
        float mw = sm_m[w];
        if (sm_d[w] > 0.f && mw > mg) mg = mw;
      }
      float dg = 0.f;
      float w_scale[16];
      UNROLL for (int w = 0; w < 16; ++w) {
        float sw_v = sm_d[w] > 0.f ? ex2(sm_m[w] - mg) : 0.f;
        w_scale[w] = sw_v;
        dg += sm_d[w] * sw_v;
      }
      if (rs == 1) {
        float inv = dg > 0.f ? (1.f / dg) : 0.f;
        if (lane == 0) {
          u64 lse_ix = (u64)batch * total_heads + (u64)h_idx * queries + q_idx;
          ((G<float> *)lsep)[lse_ix] =
              dg > 0.f ? (mg + lg2(dg)) * 0.6931471805599453f : __builtin_inff();
        }
        G<u16> *o_row = (G<u16> *)outp + (u64)pid * 512 + lane * 16;
        UNROLL for (int i = 0; i < 16; ++i) {
          float v_sum = 0.f;
          UNROLL for (int w = 0; w < 16; ++w)
            v_sum += sm_acc[w * 512 + lane * 16 + i] * w_scale[w];
          o_row[i] = f2bf(v_sum * inv);
        }
      } else {
        u64 slot = (u64)bi * 16 + sp;
        if (lane == 0) {
          ((G<float> *)rpart_mp)[slot] = mg;
          ((G<float> *)rpart_dp)[slot] = dg;
        }
        G<float> *po_row = (G<float> *)rpart_outp + slot * 512 + lane * 16;
        UNROLL for (int i = 0; i < 16; ++i) {
          float v_sum = 0.f;
          UNROLL for (int w = 0; w < 16; ++w)
            v_sum += sm_acc[w * 512 + lane * 16 + i] * w_scale[w];
          po_row[i] = v_sum;
        }
      }
    }
    sync();
  }
  return tid;
}

extern "C" u32 ppu_repair_merge(
    u64 outp, u64 lsep, u64 bad_idsp, u64 bad_cntp,
    u64 rpart_outp, u64 rpart_mp, u64 rpart_dp,
    int bi, int total_heads, int heads, int queries) {
  int n_bad = ((G<int> *)bad_cntp)[0];
  if (n_bad <= 0 || n_bad > 128 || bi >= n_bad) return 0;
  int rs = (n_bad <= 16) ? 16 : ((n_bad <= 32) ? 8 : ((n_bad <= 64) ? 4 : 2));
  int pid = ((G<int> *)bad_idsp)[bi];
  int batch = pid / total_heads;
  int th_idx = pid % total_heads;
  int q_idx = th_idx / heads;
  int h_idx = th_idx % heads;
  G<float> *rm = (G<float> *)rpart_mp + (u64)bi * 16;
  G<float> *rd = (G<float> *)rpart_dp + (u64)bi * 16;
  float mg = -__builtin_inff();
  for (int s = 0; s < rs; ++s) {
    if (rd[s] > 0.f && rm[s] > mg) mg = rm[s];
  }
  float dg = 0.f;
  float ws[16];
  for (int s = 0; s < rs; ++s) {
    float sw_v = rd[s] > 0.f ? ex2(rm[s] - mg) : 0.f;
    ws[s] = sw_v;
    dg += rd[s] * sw_v;
  }
  float inv = dg > 0.f ? (1.f / dg) : 0.f;
  unsigned tid = tid_x();
  if (tid == 0) {
    u64 lse_ix = (u64)batch * total_heads + (u64)h_idx * queries + q_idx;
    ((G<float> *)lsep)[lse_ix] =
        dg > 0.f ? (mg + lg2(dg)) * 0.6931471805599453f : __builtin_inff();
  }
  for (int d = (int)tid; d < 512; d += 128) {
    float acc = 0.f;
    for (int s = 0; s < rs; ++s)
      acc += ((G<float> *)rpart_outp)[((u64)bi * 16 + s) * 512 + d] * ws[s];
    ((G<u16> *)outp)[(u64)pid * 512 + d] = f2bf(acc * inv);
  }
  return tid;
}
"""


@lru_cache(maxsize=1)
def _sdk_clang():
    path = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")) / "bin" / "clang++"
    if not path.is_file():
        return None
    return path, subprocess.check_output([str(path), "--version"])


@lru_cache(maxsize=None)
def _dense_native_library(
    bh: int,
    bn: int,
    warps: int,
    pv_hw: int,
    splits: int,
    packed_q2: bool,
    causal_q2: bool,
    use_order: bool,
    flat_q2: bool,
) -> dict[str, str]:
    compiler, version = _sdk_clang()
    flags = (
        "-target",
        "nvptx64-nvidia-cuda",
        "-x",
        "c++",
        "-std=c++17",
        "-Os",
        "-ffreestanding",
        "-nostdinc",
        "-S",
        "-emit-llvm",
        f"-DBH_VAL={bh}",
        f"-DBN_VAL={bn}",
        f"-DW_VAL={warps}",
        f"-DPV_HW={pv_hw}",
        f"-DSPLITS={splits}",
        f"-DPACKED_Q2={int(packed_q2)}",
        f"-DCAUSAL_Q2={int(causal_q2)}",
        f"-DUSE_ORDER={int(use_order)}",
        f"-DFLAT_Q2={int(flat_q2)}",
    )
    digest = hashlib.sha256(
        NATIVE_DENSE_SOURCE + version + str(compiler).encode() + repr(flags).encode()
    ).hexdigest()
    cache = get_cache_manager(digest)
    name = "ppu_dense_mla.ll"
    path = cache.get_file(name)
    if path is None:
        with tempfile.TemporaryDirectory(prefix="ppu-dense-mla-") as temp:
            source = Path(temp) / "flash_mla_dense_w8a8.cpp"
            source.write_bytes(NATIVE_DENSE_SOURCE)
            output = Path(temp) / name
            subprocess.run(
                [str(compiler), *flags, str(source), "-o", str(output)], check=True
            )
            path = cache.put(output.read_bytes(), name)
    return {"dense_mla": path}


@lru_cache(maxsize=1)
def _dense_repair_library() -> dict[str, str]:
    compiler, version = _sdk_clang()
    flags = (
        "-target",
        "nvptx64-nvidia-cuda",
        "-x",
        "c++",
        "-std=c++17",
        "-O2",
        "-ffreestanding",
        "-nostdinc",
        "-S",
        "-emit-llvm",
    )
    digest = hashlib.sha256(
        NATIVE_DENSE_REPAIR_SOURCE
        + version
        + str(compiler).encode()
        + repr(flags).encode()
    ).hexdigest()
    cache = get_cache_manager(digest)
    name = "ppu_dense_repair.ll"
    path = cache.get_file(name)
    if path is None:
        with tempfile.TemporaryDirectory(prefix="ppu-dense-rep-") as temp:
            source = Path(temp) / "flash_mla_dense_repair.cpp"
            source.write_bytes(NATIVE_DENSE_REPAIR_SOURCE)
            output = Path(temp) / name
            subprocess.run(
                [str(compiler), *flags, str(source), "-o", str(output)], check=True
            )
            path = cache.put(output.read_bytes(), name)
    return {"dense_repair": path}


@core.extern
def _call_dense_mla(*args, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        list(args),
        {
            (tl.uint64,) * 12
            + (tl.uint32,)
            + (tl.int32,) * 5
            + (tl.float32,): ("ppu_dense_mla", tl.uint32)
        },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def _call_compact_bad(*args, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        list(args),
        {(tl.uint64,) * 3 + (tl.int32,): ("ppu_compact_bad", tl.uint32)},
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def _call_repair_splitk(*args, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        list(args),
        {
            (tl.uint64,) * 15
            + (tl.uint32,)
            + (tl.int32,) * 7
            + (tl.float32,): ("ppu_repair_splitk", tl.uint32)
        },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def _call_repair_merge(*args, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        list(args),
        {(tl.uint64,) * 7 + (tl.int32,) * 4: ("ppu_repair_merge", tl.uint32)},
        is_pure=False,
        _semantic=_semantic,
    )


@triton.jit(do_not_specialize=["slot_heads", "table_stride", "scale_log2"])
def native_dense_mla_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Lengths,
    BatchOrder,
    Out,
    LSE,
    Err,
    slot_heads,
    table_stride,
    scale_log2,
    SMEM_I32: tl.constexpr,
):
    shared = tle.gpu.alloc(
        (SMEM_I32,), tl.int32, scope=tle.gpu.smem, nv_mma_shared_layout=False
    )
    ptr = (
        tle.gpu.local_ptr(shared, (tl.full((), 0, tl.int32),))
        .to(tl.uint64)
        .to(tl.uint32)
    )
    _call_dense_mla(
        Q.to(tl.uint64),
        QR.to(tl.uint64),
        KV.to(tl.uint64),
        KR.to(tl.uint64),
        QS.to(tl.uint64),
        KS.to(tl.uint64),
        Table.to(tl.uint64),
        Lengths.to(tl.uint64),
        BatchOrder.to(tl.uint64),
        Out.to(tl.uint64),
        LSE.to(tl.uint64),
        Err.to(tl.uint64),
        ptr,
        tl.program_id(2),
        tl.program_id(0),
        tl.program_id(1),
        slot_heads.to(tl.int32),
        table_stride.to(tl.int32),
        scale_log2.to(tl.float32),
    )


@triton.jit(do_not_specialize=["total_n"])
def native_compact_bad_kernel(Err, BadIds, BadCnt, total_n):
    _call_compact_bad(
        Err.to(tl.uint64),
        BadIds.to(tl.uint64),
        BadCnt.to(tl.uint64),
        total_n.to(tl.int32),
    )


@triton.jit(
    do_not_specialize=[
        "grid_n",
        "total_heads",
        "heads",
        "queries",
        "causal",
        "table_stride",
        "scale_log2",
    ]
)
def native_repair_splitk_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Lengths,
    Out,
    LSE,
    BadIds,
    BadCnt,
    RPO,
    RPM,
    RPD,
    grid_n,
    total_heads,
    heads,
    queries,
    causal,
    table_stride,
    scale_log2,
):
    shared = tle.gpu.alloc(
        (16384,), tl.int32, scope=tle.gpu.smem, nv_mma_shared_layout=False
    )
    ptr = (
        tle.gpu.local_ptr(shared, (tl.full((), 0, tl.int32),))
        .to(tl.uint64)
        .to(tl.uint32)
    )
    _call_repair_splitk(
        Q.to(tl.uint64),
        QR.to(tl.uint64),
        KV.to(tl.uint64),
        KR.to(tl.uint64),
        QS.to(tl.uint64),
        KS.to(tl.uint64),
        Table.to(tl.uint64),
        Lengths.to(tl.uint64),
        Out.to(tl.uint64),
        LSE.to(tl.uint64),
        BadIds.to(tl.uint64),
        BadCnt.to(tl.uint64),
        RPO.to(tl.uint64),
        RPM.to(tl.uint64),
        RPD.to(tl.uint64),
        ptr,
        tl.program_id(0),
        grid_n.to(tl.int32),
        total_heads.to(tl.int32),
        heads.to(tl.int32),
        queries.to(tl.int32),
        causal.to(tl.int32),
        table_stride.to(tl.int32),
        scale_log2.to(tl.float32),
    )


@triton.jit(do_not_specialize=["total_heads", "heads", "queries"])
def native_repair_merge_kernel(
    Out, LSE, BadIds, BadCnt, RPO, RPM, RPD, total_heads, heads, queries
):
    _call_repair_merge(
        Out.to(tl.uint64),
        LSE.to(tl.uint64),
        BadIds.to(tl.uint64),
        BadCnt.to(tl.uint64),
        RPO.to(tl.uint64),
        RPM.to(tl.uint64),
        RPD.to(tl.uint64),
        tl.program_id(0),
        total_heads.to(tl.int32),
        heads.to(tl.int32),
        queries.to(tl.int32),
    )


@triton.jit
def native_merge_splits_kernel(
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
):
    pid = tl.program_id(0)
    b = pid // total_heads
    th = pid % total_heads
    q_idx = th // heads_per_query
    h_idx = th % heads_per_query
    s = tl.arange(0, SPLITS_POW2)
    s_mask = s < SPLITS
    base_s = (b * SPLITS + s) * total_heads + th
    lse_s = tl.load(PartLSE + base_s, s_mask, -float("inf"))
    err_s = tl.load(PartErr + base_s, s_mask, 0.0)
    # Propagate any non-finite split bound (overflow/underflow) even if PartLSE==-inf.
    has_nonfinite = tl.sum((s_mask & (~(err_s < 1e30))).to(tl.int32), axis=0) > 0
    m = tl.max(lse_s, axis=0)
    m_safe = tl.where(m > -1e29, m, 0.0)
    w = tl.where(s_mask & (lse_s > -1e29), tl.exp(lse_s - m_safe), 0.0)
    w_sum = tl.sum(w, axis=0)
    inv = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    err_tot = tl.where(has_nonfinite, float("inf"), tl.sum(w * inv * err_s, axis=0))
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
    tl.store(Out + (b * total_heads + th).to(tl.int64) * 512 + d, acc.to(tl.bfloat16))
    tl.store(
        LSE + b * lse_stride0 + h_idx * lse_stride1 + q_idx * lse_stride2,
        tl.where(w_sum > 0.0, m_safe + tl.log(w_sum), float("inf")),
    )
    tl.store(Err + b * total_heads + th, err_tot)


def select_native_dense_config(
    tensors: tuple[torch.Tensor, ...],
    batch: int,
    queries: int,
    heads: int,
    table_pages: int,
    num_splits_override: Optional[int],
    is_varlen: bool,
    mean_pages: int,
) -> Optional[dict[str, int | bool]]:
    """Return PPU native dense W8A8 launch parameters, or None to use Triton/TLE."""
    q, qr, kv, kr, qs, ks, table, lengths = tensors
    if batch <= 0 or heads <= 0 or tle is None:
        return None
    if qr.dtype != torch.bfloat16 or kr.dtype != torch.bfloat16:
        return None
    if _sdk_clang() is None:
        return None
    if not all(t.is_contiguous() for t in (q, qr, kv, kr, qs, ks, table, lengths)):
        return None

    packed_q2 = False
    flat_q2 = False
    if queries == 1 and heads == 16:
        bh, bn, warps, pv_hw, smem_i32 = 16, 64, 4, 1, 32768
    elif queries == 1 and heads == 32:
        bh, bn, warps, pv_hw, smem_i32 = 32, 64, 8, 1, 32768
    elif queries == 1 and heads >= 64 and heads % 64 == 0:
        bh, bn, warps, pv_hw, smem_i32 = 64, 128, 16, 2, 65536
    elif queries == 2 and heads == 16:
        bh, bn, warps, pv_hw, smem_i32 = 32, 64, 8, 1, 32768
        packed_q2 = True
    elif queries == 2 and heads == 32:
        bh, bn, warps, pv_hw, smem_i32 = 64, 128, 16, 2, 65536
        packed_q2 = True
    elif queries == 2 and heads >= 64 and heads % 64 == 0 and batch <= 1024:
        bh, bn, warps, pv_hw, smem_i32 = 64, 128, 16, 2, 65536
        flat_q2 = True
    else:
        return None

    dev_idx = (
        q.device.index if q.device.index is not None else torch.cuda.current_device()
    )
    if not has_ppu_sparse_fast_path_hw(dev_idx, min_smem_bytes=smem_i32 * 4):
        return None

    total_heads = queries * heads
    slot_heads = heads if flat_q2 else total_heads
    num_slots = batch * 2 if flat_q2 else batch
    head_blocks = slot_heads // bh
    base_ctas = head_blocks * num_slots
    eff_pages = mean_pages if is_varlen else table_pages

    if num_splits_override is not None:
        splits = num_splits_override
    else:
        # Target >= 20 concurrent MMA SMs (40 for 2-CTA/SM BH=16/32) and cap
        # per-split sequence length for long caches and varlen tail balance.
        target_ctas = 40 if bh <= 32 else 20
        splits = 1
        if base_ctas < target_ctas:
            for cand in (2, 4, 8):
                if base_ctas * cand >= target_ctas:
                    splits = cand
                    break
            else:
                splits = 8
        if eff_pages >= 384:  # average/uniform >= 24,576 tokens
            splits = max(splits, 4)
        elif base_ctas <= 128 and (
            eff_pages >= 192 or (is_varlen and table_pages >= 256)
        ):
            # Split-K=2 halves long varlen straggler waves and eliminates wave
            # quantization on 128-CTA grids (e.g. Q=2 H=32 L=16384). Larger
            # grids (>=256 CTAs) already hide varlen waves via longest-first sort.
            splits = max(splits, 2)

        min_pages_per_split = 2 if bn == 64 else 4
        while splits > 1 and table_pages < splits * min_pages_per_split:
            splits //= 2
        while (
            splits > 1
            and batch * splits * total_heads * HEAD_DIM_NOPE * 4
            > MAX_SPLIT_WORKSPACE_BYTES
        ):
            splits //= 2

    return {
        "bh": bh,
        "bn": bn,
        "warps": warps,
        "pv_hw": pv_hw,
        "smem_i32": smem_i32,
        "splits": splits,
        "packed_q2": packed_q2,
        "flat_q2": flat_q2,
    }


class NativeDenseMLAState:
    """Pre-compiled bitcode handles and zero-reallocation workspace for PPU native W8A8."""

    def __init__(
        self,
        *,
        batch: int,
        queries: int,
        heads: int,
        splits: int,
        softmax_scale: float,
        causal: bool,
        use_order: bool,
        native_cfg: dict[str, int | bool],
        device: torch.device,
    ):
        self.batch = batch
        self.queries = queries
        self.heads = heads
        self.total_heads = queries * heads
        self.splits = splits
        self.causal = causal
        self.use_order = use_order
        self.bh = int(native_cfg["bh"])
        self.bn = int(native_cfg["bn"])
        self.warps = int(native_cfg["warps"])
        self.pv_hw = int(native_cfg["pv_hw"])
        self.smem_i32 = int(native_cfg["smem_i32"])
        self.packed_q2 = bool(native_cfg["packed_q2"])
        self.flat_q2 = bool(native_cfg["flat_q2"])
        self.causal_q2 = bool(self.packed_q2 and causal)
        self.native_use_order = bool(self.flat_q2 or use_order)
        self.scale_log2 = float(softmax_scale * 1.4426950408889634)
        self.native_lib = _dense_native_library(
            self.bh,
            self.bn,
            self.warps,
            self.pv_hw,
            self.splits,
            self.packed_q2,
            self.causal_q2,
            self.native_use_order,
            self.flat_q2,
        )
        self.repair_lib = _dense_repair_library()

        f32 = torch.float32
        total_n = batch * self.total_heads
        rep_rows = min(MAX_REPAIR_SPLIT_HEADS, total_n)
        self.bad_ids = torch.empty((total_n,), dtype=torch.int32, device=device)
        self.bad_cnt = torch.empty((1,), dtype=torch.int32, device=device)
        self.rep_part_out = torch.empty(
            (rep_rows, MAX_REPAIR_SPLITS, HEAD_DIM_NOPE), dtype=f32, device=device
        )
        self.rep_part_m = torch.empty(
            (rep_rows, MAX_REPAIR_SPLITS), dtype=f32, device=device
        )
        self.rep_part_d = torch.empty(
            (rep_rows, MAX_REPAIR_SPLITS), dtype=f32, device=device
        )

    def run(
        self,
        *,
        q: torch.Tensor,
        qr: torch.Tensor,
        kv: torch.Tensor,
        kr: torch.Tensor,
        qs: torch.Tensor,
        ks: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        output: torch.Tensor,
        logsumexp: torch.Tensor,
        lse_strides: tuple[int, int, int],
        flat_order: Optional[torch.Tensor],
        eff_lengths: Optional[torch.Tensor],
        batch_order: Optional[torch.Tensor],
        part_out: Optional[torch.Tensor],
        part_lse: Optional[torch.Tensor],
        part_err: Optional[torch.Tensor],
        err_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.flat_q2:
            n_pow2 = triton.next_power_of_2(max(self.batch, 16))
            prep_flat_q2_kernel[(1,)](
                cache_seqlens,
                flat_order,
                eff_lengths,
                self.batch,
                self.causal,
                self.use_order,
                n_pow2,
                num_warps=4,
            )
            order_arg, lengths_arg = flat_order, eff_lengths
            slot_heads = self.heads
            grid = (self.heads // self.bh, self.splits, self.batch * 2)
        else:
            if self.use_order and batch_order is not None:
                n_pow2 = triton.next_power_of_2(self.batch)
                sort_requests_kernel[(1,)](
                    cache_seqlens, batch_order, self.batch, n_pow2, num_warps=4
                )
                order_arg = batch_order
            else:
                order_arg = cache_seqlens
            lengths_arg = cache_seqlens
            slot_heads = self.total_heads
            grid = (self.total_heads // self.bh, self.splits, self.batch)

        tgt_out = part_out if self.splits > 1 else output
        tgt_lse = part_lse if self.splits > 1 else logsumexp
        tgt_err = part_err if self.splits > 1 else err_buf
        native_dense_mla_kernel[grid](
            q,
            qr,
            kv,
            kr,
            qs,
            ks,
            block_table,
            lengths_arg,
            order_arg,
            tgt_out,
            tgt_lse,
            tgt_err,
            slot_heads,
            block_table.stride(0),
            self.scale_log2,
            self.smem_i32,
            num_warps=self.warps,
            num_stages=1,
            extern_libs=self.native_lib,
        )
        total_n = self.batch * self.total_heads
        if self.splits > 1:
            lse_s0, lse_s1, lse_s2 = lse_strides
            native_merge_splits_kernel[(total_n,)](
                part_out,
                part_lse,
                part_err,
                output,
                logsumexp,
                err_buf,
                lse_s0,
                lse_s1,
                lse_s2,
                self.total_heads,
                self.heads,
                self.splits,
                triton.next_power_of_2(self.splits),
                num_warps=4,
            )
        native_compact_bad_kernel[(1,)](
            err_buf,
            self.bad_ids,
            self.bad_cnt,
            total_n,
            num_warps=16,
            num_stages=1,
            extern_libs=self.repair_lib,
        )
        native_repair_splitk_kernel[(REPAIR_GRID_CTAS,)](
            q,
            qr,
            kv,
            kr,
            qs,
            ks,
            block_table,
            cache_seqlens,
            output,
            logsumexp,
            self.bad_ids,
            self.bad_cnt,
            self.rep_part_out,
            self.rep_part_m,
            self.rep_part_d,
            REPAIR_GRID_CTAS,
            self.total_heads,
            self.heads,
            self.queries,
            int(self.causal),
            block_table.stride(0),
            self.scale_log2,
            num_warps=16,
            num_stages=1,
            extern_libs=self.repair_lib,
        )
        native_repair_merge_kernel[(min(MAX_REPAIR_SPLIT_HEADS, total_n),)](
            output,
            logsumexp,
            self.bad_ids,
            self.bad_cnt,
            self.rep_part_out,
            self.rep_part_m,
            self.rep_part_d,
            self.total_heads,
            self.heads,
            self.queries,
            num_warps=4,
            num_stages=1,
            extern_libs=self.repair_lib,
        )
        return output, logsumexp
