// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <maca.h>
#include <math.h>

typedef unsigned uint2_ __attribute__((ext_vector_type(2)));
typedef unsigned uint4_ __attribute__((ext_vector_type(4)));
typedef int int4_ __attribute__((ext_vector_type(4)));
typedef float float2_ __attribute__((ext_vector_type(2)));
typedef float float4_ __attribute__((ext_vector_type(4)));
#define GLOBAL __attribute__((address_space(1)))
#define SHARED __attribute__((address_space(3)))

namespace {
template <class T>
__device__ __forceinline__ const GLOBAL T *input(long long p) {
  return (const GLOBAL T *)(__UINTPTR_TYPE__)p;
}
template <class T> __device__ __forceinline__ GLOBAL T *output(long long p) {
  return (GLOBAL T *)(__UINTPTR_TYPE__)p;
}
__device__ __forceinline__ int uniform(int x) {
  return __builtin_mxc_readfirstlane(x);
}
__device__ __forceinline__ long long uniform(long long x) {
  return (
      long long)((unsigned long long)(unsigned)uniform((int)x) |
                 ((unsigned long long)(unsigned)uniform((int)(x >> 32)) << 32));
}
__device__ __forceinline__ void sync() {
  __builtin_mxc_arrive_bsmcnt(0);
  __builtin_mxc_barrier_ex(2);
}
__device__ __forceinline__ unsigned perm(unsigned hi, unsigned lo,
                                         unsigned selector) {
  return __builtin_mxc_byte_perm(hi, lo, selector);
}
__device__ __forceinline__ int4_ mma(unsigned a, unsigned b, int4_ c) {
  return __builtin_mxc_mma_16x16x16i8((int)a, (int)b, c);
}
__device__ __forceinline__ float4_ rope_mma(uint2_ a, uint2_ b, float4_ c,
                                            int bf16) {
  if (bf16)
    return __builtin_mxc_mma_16x16x16bf16(a, b, c);
  return __builtin_mxc_mma_16x16x16f16(a, b, c);
}
__device__ __forceinline__ unsigned pack_bf16(float a, float b) {
  auto pair = __builtin_mxc_cvt_pk_f32tobf16((float2_){a, b});
  return *(unsigned *)&pair;
}
template <bool LoadRope = true>
__device__ __forceinline__ void load_query_fragments(
    long long qp, long long qrp, long long qrow, int group,
    unsigned (&query)[32], uint2_ (&query_rope)[4]) {
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint4_ words = *input<uint4_>(qp + qrow * 512 + k * 64 + group * 16);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      query[4 * k + j] = words[j];
  }
#pragma unroll
  for (int k = 0; k < (LoadRope ? 2 : 0); ++k) {
    const uint4_ words =
        *input<uint4_>(qrp + (qrow * 64 + group * 16 + k * 8) * 2);
    query_rope[2 * k] = (uint2_){words[0], words[1]};
    query_rope[2 * k + 1] = (uint2_){words[2], words[3]};
  }
}
template <int Items>
__device__ __forceinline__ void permute_v_fragment(unsigned a, unsigned b,
                                                   unsigned c, unsigned d,
                                                   int col,
                                                   unsigned (&words)[Items]) {
  if constexpr (Items == 2) {
    const unsigned selector = 0x05040100u + (col & 2) * 0x01010101u;
    const unsigned u = perm(b, a, selector), v = perm(d, c, selector);
    words[0] = perm(v, u, 0x06040200);
    words[1] = perm(v, u, 0x07050301);
  } else {
    const unsigned u = perm(b, a, 0x05040100), v = perm(d, c, 0x05040100);
    const unsigned w = perm(b, a, 0x07060302), z = perm(d, c, 0x07060302);
    words[0] = perm(v, u, 0x06040200);
    words[1] = perm(v, u, 0x07050301);
    words[2] = perm(z, w, 0x06040200);
    words[3] = perm(z, w, 0x07050301);
  }
}

#if defined(FMLA_STAGE_SMALL)
#ifndef HEADS
#define HEADS 16
#endif
constexpr int NW = 64 / HEADS, NR = 4 / NW, QV = 8 / NW;

__device__ __forceinline__ int koff(int token, int dim) {
  return token * 128 + (dim ^ (((token >> 1) & 7) * 16));
}
__device__ __forceinline__ int roff(int token, int dim) {
  return token * 64 + (dim ^ (((token >> 1) & 3) * 16));
}
template <bool Fp32Output = false>
__device__ __forceinline__ void store_small_output(
    const float4_ (&acc)[QV * 4], long long op, long long pp, long long lsep,
    long long sp, int batch, int head, int allheads, int hq, int sq,
    int batches, int splits, int split, int bf16, int wn, int group,
    float maximum, float denominator) {
  const long long outrow = ((long long)batch * allheads + head) * 512;
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    const int dim = chunk * 128 + wn * (128 / NW) + group * (4 * QV);
    if (splits == 1) {
      if constexpr (Fp32Output) {
#pragma unroll
        for (int i = 0; i < 4 * QV; ++i)
          output<float>(op)[outrow + dim + i] =
              acc[chunk * QV + i % QV][i / QV];
      } else if (bf16) {
#pragma unroll
        for (int v = 0; v < QV / 2; ++v) {
          uint4_ packed;
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const int i = v * 8 + w * 2;
            packed[w] = pack_bf16(acc[chunk * QV + i % QV][i / QV],
                                  acc[chunk * QV + (i + 1) % QV][(i + 1) / QV]);
          }
          *output<uint4_>(op + (outrow + dim + v * 8) * 2) = packed;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4 * QV; ++i)
          output<_Float16>(op)[outrow + dim + i] =
              (_Float16)acc[chunk * QV + i % QV][i / QV];
      }
    } else {
#pragma unroll
      for (int v = 0; v < QV; ++v) {
        float4_ packed;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = v * 4 + j;
          packed[j] = acc[chunk * QV + i % QV][i / QV];
        }
        const long long index =
            (long long)split * batches * allheads * 512 + outrow + dim + v * 4;
        *output<float4_>(pp + index * 4) = packed;
      }
    }
  }
  if (group == 0 && wn == 0) {
    const long long r = (long long)batch * allheads + head;
    if (splits == 1)
      output<float>(
          lsep)[((long long)batch * hq + head % hq) * sq + head / hq] =
          denominator > 0.f ? maximum * 0.6931471805599453f + logf(denominator)
                            : INFINITY;
    else {
      output<float>(sp)[(long long)(split * 2) * batches * allheads + r] =
          maximum;
      output<float>(sp)[(long long)(split * 2 + 1) * batches * allheads + r] =
          denominator;
    }
  }
}
#elif defined(FMLA_STAGE_SCORES)
__device__ __forceinline__ float max4(float4_ x) {
  return fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
}
__device__ __forceinline__ float sum4(float4_ x) {
  return (x[0] + x[1]) + (x[2] + x[3]);
}
__device__ __forceinline__ int koff(int token, int dim) {
  return token * 256 + (dim ^ (((token >> 2) & 7) * 16));
}
__device__ __forceinline__ int roff(int token, int dim) {
  return token * 64 + (dim ^ (((token >> 2) & 3) * 16));
}
__device__ __forceinline__ uint4_ pack_uint16_prob_half(
    const float4_ (&weighted)[4], float inv, int half) {
  uint4_ packed;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int i = half * 8 + w * 2;
    const unsigned lo =
        __float_as_uint(weighted[i % 4][i / 4] * inv + 8388608.f);
    const unsigned hi =
        __float_as_uint(weighted[(i + 1) % 4][(i + 1) / 4] * inv + 8388608.f);
    packed[w] = __builtin_mxc_byte_perm(hi, lo, 0x05040100);
  }
  return packed;
}
#elif defined(FMLA_STAGE_VALUES)
#ifndef VDIM
#define VDIM 512
#endif
__device__ __forceinline__ int voffset(int token, int dim) {
  return token * VDIM + (dim ^ (((token >> 4) & 1) * 64));
}
__device__ __forceinline__ int poffset(int head, int token) {
  return head * 64 + (token ^ (((head >> 1) & 3) * 16));
}
__device__ __forceinline__ unsigned quantize(unsigned value, float factor) {
  const float biased = __uint_as_float(value | 0x4b000000u);
  const float normalized = fmaf(biased, factor, -8388608.f * factor);
  return __float_as_uint(normalized + 8388736.f);
}
__device__ __forceinline__ void store_quantized_prob_quad(
    unsigned a, unsigned b, float factor, unsigned char *prob_hi,
    unsigned char *prob_lo, int dest) {
  const unsigned x0 = quantize(a & 65535u, factor),
                 x1 = quantize(a >> 16, factor),
                 x2 = quantize(b & 65535u, factor),
                 x3 = quantize(b >> 16, factor);
  const unsigned p01 = perm(x1, x0, 0x05040100), p23 = perm(x3, x2, 0x05040100);
  *(unsigned *)(prob_hi + dest) = perm(p23, p01, 0x07050301);
  *(unsigned *)(prob_lo + dest) = perm(p23, p01, 0x06040200) ^ 0x80808080u;
}
#endif
} // namespace

extern "C" __device__ __attribute__((const)) float
reciprocal(float) __asm("llvm.mxc.rcp.f32");
