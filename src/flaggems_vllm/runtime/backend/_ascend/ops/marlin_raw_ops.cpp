// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Ascend 910B raw Cube (dav-c220-cube) and Vector (dav-c220-vec) helpers
// for fused_marlin_moe compiled via FlagTree TLE @dialect(name="cann").
#include <cstdint>

#if defined(__DAV_CUBE__)

template <typename T> struct MarlinCubeMemref1D {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[1];
  int64_t strides[1];
};

namespace {

constexpr int64_t kMaxNd2NzU16Stride = 65535;

template <typename ElemT>
__aicore__ __attribute__((always_inline)) void
marlin_nd2nz_impl(MarlinCubeMemref1D<__gm__ ElemT> *src, int64_t src_off,
                  int32_t l1_byte_off, int32_t rows, int32_t cols,
                  int64_t src_stride, int32_t dst_nz_c0_stride) {
  __cbuf__ ElemT *dst_ptr = reinterpret_cast<__cbuf__ ElemT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l1_byte_off)));
  __gm__ ElemT *src_ptr = src->aligned + src->offset + src_off;
  if (src_stride <= kMaxNd2NzU16Stride) {
    copy_gm_to_cbuf_multi_nd2nz_b16(
        dst_ptr, src_ptr, 0, 1, static_cast<uint16_t>(rows),
        static_cast<uint16_t>(cols), 0, static_cast<uint16_t>(src_stride),
        static_cast<uint16_t>(dst_nz_c0_stride), 1, 0);
  } else {
    for (int64_t r = 0; r < rows; ++r) {
      copy_gm_to_cbuf_multi_nd2nz_b16(
          dst_ptr + r * 16, src_ptr + r * src_stride, 0, 1, 1,
          static_cast<uint16_t>(cols), 0, 0,
          static_cast<uint16_t>(dst_nz_c0_stride), 0, 0);
    }
  }
}

template <typename ElemT>
__aicore__ __attribute__((always_inline)) void
marlin_load_l12l0a_impl(int32_t l0a_byte_off, int32_t l1_byte_off,
                        int32_t start_idx, int32_t src_stride,
                        int32_t repeat_times, int32_t num_steps) {
  __cbuf__ ElemT *src_ptr = reinterpret_cast<__cbuf__ ElemT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l1_byte_off)));
  __ca__ ElemT *dst_base = reinterpret_cast<__ca__ ElemT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0a_byte_off)));
  const int32_t dst_step = repeat_times * 256;
  for (int32_t step = 0; step < num_steps; ++step) {
    load_cbuf_to_ca(dst_base + step * dst_step,
                    src_ptr + (start_idx + step) * 256, 0,
                    static_cast<uint8_t>(repeat_times),
                    static_cast<uint16_t>(src_stride), 0, 0, false, inc);
  }
}

template <typename ElemT>
__aicore__ __attribute__((always_inline)) void
marlin_load_l12l0b_impl(int32_t l0b_byte_off, int32_t l1_byte_off,
                        int32_t start_idx, int32_t src_step, int32_t src_stride,
                        int32_t if_transpose, int32_t repeat_times,
                        int32_t num_steps) {
  __cbuf__ ElemT *src_ptr = reinterpret_cast<__cbuf__ ElemT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l1_byte_off)));
  __cb__ ElemT *dst_base = reinterpret_cast<__cb__ ElemT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0b_byte_off)));
  const int32_t dst_step = repeat_times * 256;
  for (int32_t step = 0; step < num_steps; ++step) {
    if (if_transpose != 0) {
      load_cbuf_to_cb(dst_base + step * dst_step,
                      src_ptr + (start_idx + step * src_step) * 256, 0,
                      static_cast<uint8_t>(repeat_times),
                      static_cast<uint16_t>(src_stride), 0, 0, true, inc);
    } else {
      load_cbuf_to_cb(dst_base + step * dst_step,
                      src_ptr + (start_idx + step * src_step) * 256, 0,
                      static_cast<uint8_t>(repeat_times),
                      static_cast<uint16_t>(src_stride), 0, 0, false, inc);
    }
  }
}

template <typename ElemT>
__aicore__ __attribute__((always_inline)) void
marlin_mmad_impl(int32_t l0c_byte_off, int32_t l0a_byte_off,
                 int32_t l0b_byte_off, int32_t m, int32_t k, int32_t n,
                 int32_t init_c) {
  __cc__ float *c = reinterpret_cast<__cc__ float *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0c_byte_off)));
  __ca__ ElemT *a = reinterpret_cast<__ca__ ElemT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0a_byte_off)));
  __cb__ ElemT *b = reinterpret_cast<__cb__ ElemT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0b_byte_off)));
  mad(c, a, b, static_cast<uint16_t>(m), static_cast<uint16_t>(k),
      static_cast<uint16_t>(n), 0, false, false, init_c != 0);
}

template <bool IsBf16, typename ElemT>
__aicore__ __attribute__((always_inline)) void
marlin_fixpipe_impl(MarlinCubeMemref1D<__gm__ ElemT> *dst, int64_t dst_off,
                    int32_t l0c_byte_off, int32_t n_size, int32_t m_size,
                    int32_t src_stride, int32_t dst_stride) {
  constexpr QuantMode_t kQMode =
      IsBf16 ? QuantMode_t::F322BF16 : QuantMode_t::F322F16;
  set_nd_para(static_cast<uint64_t>(1ULL | (1ULL << 16) | (1ULL << 32)));
  __gm__ ElemT *dst_ptr = dst->aligned + dst->offset + dst_off;
  __cc__ float *src_ptr = reinterpret_cast<__cc__ float *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0c_byte_off)));
  copy_matrix_cc_to_gm(dst_ptr, src_ptr, 0, static_cast<uint16_t>(n_size),
                       static_cast<uint16_t>(m_size),
                       static_cast<uint32_t>(dst_stride),
                       static_cast<uint16_t>(src_stride), 0, kQMode, 0, false,
                       true);
}

}  // namespace

extern "C" {

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_nd2nz_bf16(MarlinCubeMemref1D<__gm__ bfloat16_t> *src,
                               int64_t src_off, int32_t l1_byte_off,
                               int32_t rows, int32_t cols, int64_t src_stride,
                               int32_t dst_nz_c0_stride) {
  marlin_nd2nz_impl<bfloat16_t>(src, src_off, l1_byte_off, rows, cols,
                                src_stride, dst_nz_c0_stride);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_nd2nz_fp16(MarlinCubeMemref1D<__gm__ half> *src,
                               int64_t src_off, int32_t l1_byte_off,
                               int32_t rows, int32_t cols, int64_t src_stride,
                               int32_t dst_nz_c0_stride) {
  marlin_nd2nz_impl<half>(src, src_off, l1_byte_off, rows, cols, src_stride,
                          dst_nz_c0_stride);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_load_l12l0a_bf16(int32_t l0a_byte_off, int32_t l1_byte_off,
                                     int32_t start_idx, int32_t src_stride,
                                     int32_t repeat_times, int32_t num_steps) {
  marlin_load_l12l0a_impl<bfloat16_t>(l0a_byte_off, l1_byte_off, start_idx,
                                      src_stride, repeat_times, num_steps);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_load_l12l0a_fp16(int32_t l0a_byte_off, int32_t l1_byte_off,
                                     int32_t start_idx, int32_t src_stride,
                                     int32_t repeat_times, int32_t num_steps) {
  marlin_load_l12l0a_impl<half>(l0a_byte_off, l1_byte_off, start_idx,
                                src_stride, repeat_times, num_steps);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_load_l12l0b_bf16(int32_t l0b_byte_off, int32_t l1_byte_off,
                                     int32_t start_idx, int32_t src_step,
                                     int32_t src_stride, int32_t if_transpose,
                                     int32_t repeat_times, int32_t num_steps) {
  marlin_load_l12l0b_impl<bfloat16_t>(l0b_byte_off, l1_byte_off, start_idx,
                                      src_step, src_stride, if_transpose,
                                      repeat_times, num_steps);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_load_l12l0b_fp16(int32_t l0b_byte_off, int32_t l1_byte_off,
                                     int32_t start_idx, int32_t src_step,
                                     int32_t src_stride, int32_t if_transpose,
                                     int32_t repeat_times, int32_t num_steps) {
  marlin_load_l12l0b_impl<half>(l0b_byte_off, l1_byte_off, start_idx, src_step,
                                src_stride, if_transpose, repeat_times,
                                num_steps);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_mmad_bf16(int32_t l0c_byte_off, int32_t l0a_byte_off,
                              int32_t l0b_byte_off, int32_t m, int32_t k,
                              int32_t n, int32_t init_c) {
  marlin_mmad_impl<bfloat16_t>(l0c_byte_off, l0a_byte_off, l0b_byte_off, m, k,
                               n, init_c);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_mmad_fp16(int32_t l0c_byte_off, int32_t l0a_byte_off,
                              int32_t l0b_byte_off, int32_t m, int32_t k,
                              int32_t n, int32_t init_c) {
  marlin_mmad_impl<half>(l0c_byte_off, l0a_byte_off, l0b_byte_off, m, k, n,
                         init_c);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_fixpipe_f32_to_bf16(
    MarlinCubeMemref1D<__gm__ bfloat16_t> *dst, int64_t dst_off,
    int32_t l0c_byte_off, int32_t n_size, int32_t m_size, int32_t src_stride,
    int32_t dst_stride) {
  marlin_fixpipe_impl<true, bfloat16_t>(dst, dst_off, l0c_byte_off, n_size,
                                        m_size, src_stride, dst_stride);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_marlin_fixpipe_f32_to_fp16(MarlinCubeMemref1D<__gm__ half> *dst,
                                        int64_t dst_off, int32_t l0c_byte_off,
                                        int32_t n_size, int32_t m_size,
                                        int32_t src_stride,
                                        int32_t dst_stride) {
  marlin_fixpipe_impl<false, half>(dst, dst_off, l0c_byte_off, n_size, m_size,
                                   src_stride, dst_stride);
}

}  // extern "C"

#endif  // defined(__DAV_CUBE__)

#if defined(__DAV_VEC__)

template <typename T> struct MarlinVector {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[1];
  int64_t strides[1];
};

template <typename T> struct MarlinMemref2D {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
};

namespace {

// Scale 32 rows x 256 cols of FP16 integer codes into BF16 using bank-staggered
// FP32 buffers:
//   scales_local = scratch + 0      (256 floats  =  1024 B, +0   mod 1024 B)
//   prod_in      = scratch + 320    (8192 floats = 32768 B, +256 mod 1024 B)
//   prod_out     = scratch + 8576   (8192 floats = 32768 B, +512 mod 1024 B)
// Each repeat of vmul advances 32 blocks (1024 B), so the three operands stay
// in three disjoint 8-bank UB groups on every cycle with zero bank conflicts.
[aicore] __attribute__((always_inline)) void
marlin_vmul_32x256(__ubuf__ float *prod_out, __ubuf__ float *prod_in,
                   __ubuf__ float *scales_local) {
#pragma unroll
  for (int col = 192; col >= 0; col -= 64) {
    vmul(prod_out + col, prod_in + col, scales_local + col, 32, 1, 1, 1, 32, 32,
         0);
  }
}

// Pipelined N-major scaling for rows x 128 contiguous FP16 integer codes.
// Broadcasts 32 row scales via one vbrcb into bank +0 and scales all 32 rows
// with two repeat-32 vector vmuls (zero PIPE_V->PIPE_S sync, zero short-repeat
// scalar loop), staggering prod_in (+256 mod 1024 B) and prod_out (+512 mod
// 1024 B) across disjoint UB bank groups.
// Scratch layout (8576 floats = 33.5 KiB):
//   bias     = scratch + 0     ( 256 floats =  1024 B, +0   mod 1024 B)
//   prod_in  = scratch + 320   (4096 floats = 16384 B, +256 mod 1024 B)
//   prod_out = scratch + 4480  (4096 floats = 16384 B, +512 mod 1024 B)
[aicore] __attribute__((always_inline)) void
marlin_scale_nmajor_rows(__ubuf__ half *exact, __ubuf__ float *scales,
                         __ubuf__ bfloat16_t *result, __ubuf__ float *scratch,
                         int64_t rows) {
  auto *bias = scratch;
  auto *prod_in = scratch + 320;
  auto *prod_out = scratch + 4480;
  if (rows <= 0)
    return;

  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(0), static_cast<uint64_t>(-1));
  int64_t first = 0;
  int64_t cur = rows < 32 ? rows : 32;
  vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(bias),
        reinterpret_cast<__ubuf__ uint32_t *>(scales), 1, 8,
        static_cast<uint8_t>((cur + 7) / 8));
  vconv_f162f32(prod_in, exact, static_cast<uint8_t>(cur * 2), 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  while (true) {
    vmul(prod_out, prod_in, bias, static_cast<uint8_t>(cur), 1, 1, 0, 16, 16,
         1);
    vmul(prod_out + 64, prod_in + 64, bias, static_cast<uint8_t>(cur), 1, 1, 0,
         16, 16, 1);
    pipe_barrier(PIPE_V);
    const int64_t next_first = first + cur;
    if (next_first < rows) {
      const int64_t next_cur =
          (rows - next_first) < 32 ? (rows - next_first) : 32;
      // Overlap BF16 cast of finished strip with next strip's vbrcb + widening.
      vconv_f322bf16r(result + first * 128, prod_out,
                      static_cast<uint8_t>(cur * 2), 1, 1, 4, 8);
      vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(bias),
            reinterpret_cast<__ubuf__ uint32_t *>(scales + next_first), 1, 8,
            static_cast<uint8_t>((next_cur + 7) / 8));
      vconv_f162f32(prod_in, exact + next_first * 128,
                    static_cast<uint8_t>(next_cur * 2), 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      first = next_first;
      cur = next_cur;
    } else {
      vconv_f322bf16r(result + first * 128, prod_out,
                      static_cast<uint8_t>(cur * 2), 1, 1, 4, 8);
      break;
    }
  }
}

// Read one routing probability from GM scalar dcache (p_dtype: 0=fp32, 1=bf16,
// 2=fp16) without touching UB, avoiding PIPE_S UB-read stalls.
[aicore] __attribute__((always_inline)) float
marlin_read_prob_f32(__gm__ const int16_t *p_raw, int64_t idx,
                     int64_t p_dtype) {
  if (p_dtype == 0) {
    return reinterpret_cast<__gm__ const float *>(p_raw)[idx];
  }
  const uint16_t raw =
      reinterpret_cast<__gm__ const uint16_t *>(p_raw)[idx];
  union {
    uint32_t u;
    float f;
  } cvt;
  if (p_dtype == 1) {
    cvt.u = static_cast<uint32_t>(raw) << 16;
    return cvt.f;
  }
  const uint32_t sign = static_cast<uint32_t>(raw & 0x8000u) << 16;
  uint32_t exp = (raw >> 10) & 31u;
  uint32_t frac = raw & 1023u;
  if (exp == 0u) {
    if (frac == 0u) {
      cvt.u = sign;
      return cvt.f;
    }
    exp = 113u;
    while ((frac & 1024u) == 0u) {
      frac <<= 1;
      --exp;
    }
  } else {
    exp = (exp == 31u) ? 255u : (exp + 112u);
  }
  cvt.u = sign | (exp << 23) | ((frac & 1023u) << 13);
  return cvt.f;
}

[aicore] __attribute__((always_inline)) void
marlin_set_mte2_v_slot(int slot) {
  if (slot == 0) {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  } else if (slot == 1) {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  } else if (slot == 2) {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  } else {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  }
}

[aicore] __attribute__((always_inline)) void
marlin_wait_mte2_v_slot(int slot) {
  if (slot == 0) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  } else if (slot == 1) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  } else if (slot == 2) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  } else {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  }
}

[aicore] __attribute__((always_inline)) void
marlin_set_v_mte2_slot(int slot) {
  if (slot == 0) {
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  } else if (slot == 1) {
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  } else if (slot == 2) {
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  } else {
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  }
}

[aicore] __attribute__((always_inline)) void
marlin_wait_v_mte2_slot(int slot) {
  if (slot == 0) {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  } else if (slot == 1) {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  } else if (slot == 2) {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  } else {
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  }
}

// 4-slot MTE2-prefetch, zero-scalar-UB router combine for BF16/FP16 rows.
// Accumulates in exact t = 0..topk-1 FP32 order, normalizes -0.0 -> +0.0 via
// vadds(+0.0f), and keeps up to 4 random HBM gathers in flight across row and
// chunk boundaries while overlapping MTE2 || PIPE_V || MTE3.
// Scratch layout (28864 floats = 112.75 KiB inside 128 KiB UB scratch):
//   in_buf[0..3]  = base + 0..6144   (4 x 4096 b16 = 32768 B, +0   mod 1024 B)
//   out_buf[0..1] = base + 8192..10240 (2 x 4096 b16 = 16384 B, +0 mod 1024 B)
//   acc0          = base + 12288     (4096 f32 = 16384 B, +0   mod 1024 B)
//   tmp0          = base + 16448     (4096 f32 = 16384 B, +256 mod 1024 B)
//   acc1          = base + 20608     (4096 f32 = 16384 B, +512 mod 1024 B)
//   tmp1          = base + 24768     (4096 f32 = 16384 B, +768 mod 1024 B)
template <bool IsBf16, typename ElemT>
[aicore] __attribute__((always_inline)) void marlin_combine_impl(
    MarlinMemref2D<__gm__ ElemT> *a_mem,
    MarlinMemref2D<__gm__ int16_t> *p_mem,
    MarlinMemref2D<__gm__ int32_t> *inv_mem,
    MarlinMemref2D<__gm__ ElemT> *o_mem, int64_t start_m, int64_t end_m,
    int64_t k, int64_t output_stride, int64_t topk, int64_t has_inv,
    int64_t p_dtype, MarlinMemref2D<__ubuf__ float> *scratch) {
  if (start_m >= end_m || k <= 0 || topk <= 0)
    return;

  auto *base = scratch->aligned + scratch->offset;
  auto *out_u16_0 = reinterpret_cast<__ubuf__ uint16_t *>(base + 8192);
  auto *out_u16_1 = reinterpret_cast<__ubuf__ uint16_t *>(base + 10240);
  auto *acc0 = base + 12288;
  auto *tmp0 = base + 16448;
  auto *acc1 = base + 20608;
  auto *tmp1 = base + 24768;

  auto *a_gm =
      reinterpret_cast<__gm__ uint16_t *>(a_mem->aligned + a_mem->offset);
  auto *p_raw =
      reinterpret_cast<__gm__ const int16_t *>(p_mem->aligned + p_mem->offset);
  auto *inv_gm = reinterpret_cast<__gm__ const int32_t *>(inv_mem->aligned +
                                                          inv_mem->offset);
  auto *o_gm =
      reinterpret_cast<__gm__ uint16_t *>(o_mem->aligned + o_mem->offset);

  // Wait for any Triton scratch initialization before MTE2 overwrites base.
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(0), static_cast<uint64_t>(-1));

  int64_t p_row = start_m;
  int64_t p_col = 0;
  int64_t p_t = 0;
  int32_t in_issued = 0;
  int32_t in_consumed = 0;
  int32_t out_step = 0;

  // Prime up to 3 gathers into in_buf[0..2] before the main loop so 4 gathers
  // stay in flight concurrently on MTE2.
  for (int32_t prime = 0; prime < 3; ++prime) {
    if (p_row >= end_m)
      break;
    const int64_t r_idx = p_row * topk + p_t;
    const int64_t pos = has_inv ? static_cast<int64_t>(inv_gm[r_idx]) : r_idx;
    const int64_t p_rem = k - p_col;
    const int64_t p_chunk = p_rem < 4096 ? p_rem : 4096;
    const uint16_t p_burst = static_cast<uint16_t>(p_chunk / 16);
    const int slot = in_issued & 3;
    auto *dst_u16 =
        reinterpret_cast<__ubuf__ uint16_t *>(base + static_cast<int64_t>(slot) * 2048);
    copy_gm_to_ubuf(dst_u16, a_gm + pos * k + p_col, 0, 1, p_burst, 0, 0);
    marlin_set_mte2_v_slot(slot);
    ++in_issued;
    ++p_t;
    if (p_t == topk) {
      p_t = 0;
      p_col += 4096;
      if (p_col >= k) {
        p_col = 0;
        ++p_row;
      }
    }
  }

  for (int64_t row = start_m; row < end_m; ++row) {
    const int64_t route_base = row * topk;
    for (int64_t col_off = 0; col_off < k; col_off += 4096) {
      const int64_t rem = k - col_off;
      const int64_t chunk = rem < 4096 ? rem : 4096;
      const uint8_t rep = static_cast<uint8_t>(chunk / 64);
      const uint16_t burst = static_cast<uint16_t>(chunk / 16);

      __ubuf__ float *acc_cur = acc0;
      __ubuf__ float *acc_next = acc1;
      for (int64_t t = 0; t < topk; ++t) {
        // Keep up to 4 random gathers in flight across row/chunk boundaries.
        if (p_row < end_m) {
          const int64_t p_route = p_row * topk + p_t;
          const int64_t p_pos =
              has_inv ? static_cast<int64_t>(inv_gm[p_route]) : p_route;
          const int64_t p_rem = k - p_col;
          const int64_t p_chunk = p_rem < 4096 ? p_rem : 4096;
          const uint16_t p_burst = static_cast<uint16_t>(p_chunk / 16);
          const int nslot = in_issued & 3;
          if (in_issued >= 4) {
            marlin_wait_v_mte2_slot(nslot);
          }
          auto *dst_u16 = reinterpret_cast<__ubuf__ uint16_t *>(
              base + static_cast<int64_t>(nslot) * 2048);
          copy_gm_to_ubuf(dst_u16, a_gm + p_pos * k + p_col, 0, 1, p_burst, 0,
                          0);
          marlin_set_mte2_v_slot(nslot);
          ++in_issued;
          ++p_t;
          if (p_t == topk) {
            p_t = 0;
            p_col += 4096;
            if (p_col >= k) {
              p_col = 0;
              ++p_row;
            }
          }
        }

        const int cslot = in_consumed & 3;
        auto *in_ptr = reinterpret_cast<__ubuf__ ElemT *>(
            base + static_cast<int64_t>(cslot) * 2048);
        marlin_wait_mte2_v_slot(cslot);
        if constexpr (IsBf16) {
          vconv_bf162f32(tmp0, in_ptr, rep, 1, 1, 8, 4);
        } else {
          vconv_f162f32(tmp0, in_ptr, rep, 1, 1, 8, 4);
        }
        marlin_set_v_mte2_slot(cslot);
        ++in_consumed;
        pipe_barrier(PIPE_V);

        float w = marlin_read_prob_f32(p_raw, route_base + t, p_dtype);
        if (t == 0) {
          vmuls(acc0, tmp0, w, rep, 1, 1, 8, 8);
          acc_cur = acc0;
          acc_next = acc1;
        } else {
          vmuls(tmp1, tmp0, w, rep, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
          vadd(acc_next, acc_cur, tmp1, rep, 1, 1, 1, 8, 8, 8);
          __ubuf__ float *swap_tmp = acc_cur;
          acc_cur = acc_next;
          acc_next = swap_tmp;
        }
        pipe_barrier(PIPE_V);
      }

      // Preserve +0.0 on muted/zero routes (-0.0f + 0.0f == +0.0f).
      float zero = 0.0f;
      vadds(tmp0, acc_cur, zero, rep, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);

      const int oslot = out_step & 1;
      auto *out_u16 = oslot == 0 ? out_u16_0 : out_u16_1;
      auto *out_ptr = reinterpret_cast<__ubuf__ ElemT *>(out_u16);
      if (out_step >= 2) {
        wait_flag(PIPE_MTE3, PIPE_V, oslot == 0 ? EVENT_ID6 : EVENT_ID7);
      }
      if constexpr (IsBf16) {
        vconv_f322bf16r(out_ptr, tmp0, rep, 1, 1, 4, 8);
      } else {
        vconv_f322f16(out_ptr, tmp0, rep, 1, 1, 4, 8);
      }
      set_flag(PIPE_V, PIPE_MTE3, oslot == 0 ? EVENT_ID4 : EVENT_ID5);
      // Ensure tmp0 read finishes before the next tile writes tmp0.
      pipe_barrier(PIPE_V);
      wait_flag(PIPE_V, PIPE_MTE3, oslot == 0 ? EVENT_ID4 : EVENT_ID5);
      copy_ubuf_to_gm(o_gm + row * output_stride + col_off, out_u16, 0, 1,
                      burst, 0, 0);
      set_flag(PIPE_MTE3, PIPE_V, oslot == 0 ? EVENT_ID6 : EVENT_ID7);
      ++out_step;
    }
  }

  // Drain every outstanding V->MTE2 and MTE3->V event flag cleanly.
  const int32_t drain_in = in_consumed < 4 ? in_consumed : 4;
  for (int32_t d = 0; d < drain_in; ++d) {
    marlin_wait_v_mte2_slot((in_consumed - 1 - d) & 3);
  }
  if (out_step >= 1) {
    const int s0 = (out_step - 1) & 1;
    wait_flag(PIPE_MTE3, PIPE_V, s0 == 0 ? EVENT_ID6 : EVENT_ID7);
  }
  if (out_step >= 2) {
    const int s1 = (out_step - 2) & 1;
    wait_flag(PIPE_MTE3, PIPE_V, s1 == 0 ? EVENT_ID6 : EVENT_ID7);
  }
  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
  set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
  wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
}

[aicore] __attribute__((always_inline)) void
marlin_set_mte2_mte3_hi(int slot) {
  if (slot == 0) {
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
  } else if (slot == 1) {
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5);
  } else if (slot == 2) {
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);
  } else {
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
  }
}

[aicore] __attribute__((always_inline)) void
marlin_wait_mte2_mte3_hi(int slot) {
  if (slot == 0) {
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4);
  } else if (slot == 1) {
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5);
  } else if (slot == 2) {
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);
  } else {
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
  }
}

[aicore] __attribute__((always_inline)) void
marlin_set_mte3_mte2_hi(int slot) {
  if (slot == 0) {
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
  } else if (slot == 1) {
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
  } else if (slot == 2) {
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
  } else {
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
  }
}

[aicore] __attribute__((always_inline)) void
marlin_wait_mte3_mte2_hi(int slot) {
  if (slot == 0) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
  } else if (slot == 1) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
  } else if (slot == 2) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
  } else {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
  }
}

}  // namespace

// One contiguous K64 x N256 K-major INT8 strip with FP32 scale input
// (16768-float UB scratch, repeat=128 contiguous vconv + reverse-stripe vmul).
extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_decode_64x256_v5(MarlinVector<__ubuf__ int8_t> *codes,
                                     MarlinVector<__ubuf__ float> *scale,
                                     MarlinVector<__ubuf__ bfloat16_t> *output,
                                     MarlinVector<__ubuf__ float> *scratch) {
  auto *packed = codes->aligned + codes->offset;
  auto *scales = scale->aligned + scale->offset;
  auto *result = output->aligned + output->offset;
  auto *exact = reinterpret_cast<__ubuf__ half *>(result);
  auto *base = scratch->aligned + scratch->offset;
  auto *scales_local = base;
  auto *prod_in = base + 320;
  auto *prod_out = base + 8576;

  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  vmuls(scales_local, scales, 1.0f, 4, 1, 1, 8, 8);
  vconv_s82f16(exact, packed, 128, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  // Half 0 (rows 0..31).
  vconv_f162f32(prod_in, exact, 128, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  marlin_vmul_32x256(prod_out, prod_in, scales_local);
  pipe_barrier(PIPE_V);

  // Overlap half-0 BF16 cast with half-1 FP16->FP32 widening.
  vconv_f322bf16r(result, prod_out, 128, 1, 1, 4, 8);
  vconv_f162f32(prod_in, exact + 32 * 256, 128, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  // Half 1 (rows 32..63).
  marlin_vmul_32x256(prod_out, prod_in, scales_local);
  pipe_barrier(PIPE_V);
  vconv_f322bf16r(result + 32 * 256, prod_out, 128, 1, 1, 4, 8);
}

// One contiguous K64 x N256 K-major INT8 strip with native BF16 scale input
// (16768-float UB scratch, repeat=128 contiguous vconv + reverse-stripe vmul).
extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_decode_64x256_bf16s_v5(
    MarlinVector<__ubuf__ int8_t> *codes,
    MarlinVector<__ubuf__ bfloat16_t> *scale_bf16,
    MarlinVector<__ubuf__ bfloat16_t> *output,
    MarlinVector<__ubuf__ float> *scratch) {
  auto *packed = codes->aligned + codes->offset;
  auto *scales = scale_bf16->aligned + scale_bf16->offset;
  auto *result = output->aligned + output->offset;
  auto *exact = reinterpret_cast<__ubuf__ half *>(result);
  auto *base = scratch->aligned + scratch->offset;
  auto *scales_local = base;
  auto *prod_in = base + 320;
  auto *prod_out = base + 8576;

  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  vconv_bf162f32(scales_local, scales, 4, 1, 1, 8, 4);
  vconv_s82f16(exact, packed, 128, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  // Half 0 (rows 0..31).
  vconv_f162f32(prod_in, exact, 128, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  marlin_vmul_32x256(prod_out, prod_in, scales_local);
  pipe_barrier(PIPE_V);

  // Overlap half-0 BF16 cast with half-1 FP16->FP32 widening.
  vconv_f322bf16r(result, prod_out, 128, 1, 1, 4, 8);
  vconv_f162f32(prod_in, exact + 32 * 256, 128, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  // Half 1 (rows 32..63).
  marlin_vmul_32x256(prod_out, prod_in, scales_local);
  pipe_barrier(PIPE_V);
  vconv_f322bf16r(result + 32 * 256, prod_out, 128, 1, 1, 4, 8);
}

// Fast 256-element BF16 -> FP32 scale widening in norm mask mode (no MOV CTRL).
extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_cvt_bf16_to_f32_256_v1(
    MarlinVector<__ubuf__ bfloat16_t> *src,
    MarlinVector<__ubuf__ float> *dst) {
  auto *in = src->aligned + src->offset;
  auto *out = dst->aligned + dst->offset;
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  vconv_bf162f32(out, in, 4, 1, 1, 8, 4);
}

// One K32 x N256 K-major INT8 strip (used by fused gate/up panel decode).
extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_decode_32x256_v2(MarlinVector<__ubuf__ int8_t> *codes,
                                     MarlinVector<__ubuf__ float> *scale,
                                     MarlinVector<__ubuf__ bfloat16_t> *output,
                                     MarlinVector<__ubuf__ float> *scratch) {
  auto *packed = codes->aligned + codes->offset;
  auto *scales = scale->aligned + scale->offset;
  auto *result = output->aligned + output->offset;
  auto *exact = reinterpret_cast<__ubuf__ half *>(result);
  auto *base = scratch->aligned + scratch->offset;
  auto *scales_local = base;
  auto *prod_in = base + 320;
  auto *prod_out = base + 8576;

  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  vmuls(scales_local, scales, 1.0f, 4, 1, 1, 8, 8);
  vconv_s82f16(exact, packed, 64, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);

  vconv_f162f32(prod_in, exact, 128, 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  marlin_vmul_32x256(prod_out, prod_in, scales_local);
  pipe_barrier(PIPE_V);
  vconv_f322bf16r(result, prod_out, 128, 1, 1, 4, 8);
}

// N-major signed INT8 (stored as uint8 bytes encoding v ^ 0x80) -> BF16.
// Supports up to 128 rows x 128 columns with an 8576-float UB scratch.
extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_decode_nmajor_s8_v3(
    MarlinVector<__ubuf__ uint8_t> *codes,
    MarlinVector<__ubuf__ float> *scale,
    MarlinVector<__ubuf__ bfloat16_t> *output,
    MarlinVector<__ubuf__ float> *scratch) {
  auto *packed =
      reinterpret_cast<__ubuf__ int8_t *>(codes->aligned + codes->offset);
  auto *scales = scale->aligned + scale->offset;
  auto *result = output->aligned + output->offset;
  auto *exact = reinterpret_cast<__ubuf__ half *>(result);
  const int64_t rows = scale->sizes[0];

  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  vconv_s82f16(exact, packed, static_cast<uint8_t>(rows), 1, 1, 8, 4);
  pipe_barrier(PIPE_V);
  marlin_scale_nmajor_rows(exact, scales, result,
                           scratch->aligned + scratch->offset, rows);
}

// N-major packed signed INT4 (uint8 bytes encoding v ^ 0x88, lo nibble first)
// -> BF16. Supports up to 128 rows x 128 columns with an 8576-float UB scratch.
extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_decode_nmajor_s4_v3(
    MarlinVector<__ubuf__ uint8_t> *codes,
    MarlinVector<__ubuf__ float> *scale,
    MarlinVector<__ubuf__ bfloat16_t> *output,
    MarlinVector<__ubuf__ float> *scratch) {
  auto *packed = codes->aligned + codes->offset;
  auto *scales = scale->aligned + scale->offset;
  auto *result = output->aligned + output->offset;
  auto *exact = reinterpret_cast<__ubuf__ half *>(result);
  const int64_t rows = scale->sizes[0];

  set_mask_count();
  set_vector_mask(0, static_cast<uint64_t>(rows * 128));
  vconv_s42f16(exact, packed, 1, 1, 1, 8, 2);
  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  pipe_barrier(PIPE_V);
  marlin_scale_nmajor_rows(exact, scales, result,
                           scratch->aligned + scratch->offset, rows);
}

extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_combine_bf16_v3(
    MarlinMemref2D<__gm__ bfloat16_t> *a_mem,
    MarlinMemref2D<__gm__ int16_t> *p_mem,
    MarlinMemref2D<__gm__ int32_t> *inv_mem,
    MarlinMemref2D<__gm__ bfloat16_t> *o_mem, int64_t start_m, int64_t end_m,
    int64_t k, int64_t output_stride, int64_t topk, int64_t has_inv,
    int64_t p_dtype, MarlinMemref2D<__ubuf__ float> *scratch) {
  marlin_combine_impl<true, bfloat16_t>(a_mem, p_mem, inv_mem, o_mem, start_m,
                                        end_m, k, output_stride, topk, has_inv,
                                        p_dtype, scratch);
}

extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_combine_fp16_v3(
    MarlinMemref2D<__gm__ half> *a_mem,
    MarlinMemref2D<__gm__ int16_t> *p_mem,
    MarlinMemref2D<__gm__ int32_t> *inv_mem,
    MarlinMemref2D<__gm__ half> *o_mem, int64_t start_m, int64_t end_m,
    int64_t k, int64_t output_stride, int64_t topk, int64_t has_inv,
    int64_t p_dtype, MarlinMemref2D<__ubuf__ float> *scratch) {
  marlin_combine_impl<false, half>(a_mem, p_mem, inv_mem, o_mem, start_m, end_m,
                                   k, output_stride, topk, has_inv, p_dtype,
                                   scratch);
}

// Zero-UB-read chunk histogram + stable in-chunk rank assignment for MoE routing.
// Keeps the 512-expert counter array in Scalar L1 DCache (uint16_t cnt[512]),
// writes ranks, counts, and (when write_offsets != 0 for single-chunk routes)
// BM-padded expert offsets write-only to UB, and flushes exact byte lengths to
// GM via copy_ubuf_to_gm_align_b32 (arbitrary r and e without alignment loss).
// Uses EVENT_ID4 and PIPE_ALL barriers so calls inside Triton loops never
// collide with BiShengIR InsertSync event IDs (0..3).
// Scratch layout (2560 int32 = 10 KiB UB):
//   ranks_ub   = base +    0 (1024 int32 = 4096 B, 32B aligned)
//   cnt_ub     = base + 1024 ( 512 int32 = 2048 B, 32B aligned)
//   offsets_ub = base + 1536 ( 513 int32 = 2052 B, 32B aligned)
extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_count_routes_v1(
    MarlinMemref2D<__gm__ int32_t> *ids_mem,
    MarlinMemref2D<__gm__ int32_t> *chunk_counts_mem,
    MarlinMemref2D<__gm__ int32_t> *inv_mem,
    MarlinMemref2D<__gm__ int32_t> *offsets_mem, int64_t chunk, int64_t r,
    int64_t e, int64_t block_b, int64_t bm, int64_t is_i64,
    int64_t write_offsets, MarlinMemref2D<__ubuf__ int32_t> *scratch_ub) {
  const int64_t start = chunk * block_b;
  const int64_t rem = r - start;
  if (rem <= 0 || e <= 0)
    return;
  const int64_t valid = rem < block_b ? rem : block_b;

  auto *ids_gm = reinterpret_cast<__gm__ const int32_t *>(ids_mem->aligned +
                                                          ids_mem->offset);
  auto *chunk_counts_gm = chunk_counts_mem->aligned + chunk_counts_mem->offset;
  auto *inv_gm = inv_mem->aligned + inv_mem->offset;
  auto *base = scratch_ub->aligned + scratch_ub->offset;
  auto *ranks_ub = base;
  auto *cnt_ub = base + 1024;
  auto *offsets_ub = base + 1536;

  // Ensure initial Triton UB marker write completes before scalar UB stores.
  pipe_barrier(PIPE_ALL);

  uint16_t cnt[512];
  for (int64_t j = 0; j < e; ++j) {
    cnt[j] = 0;
  }
  if (is_i64 != 0) {
    auto *ids64 = reinterpret_cast<__gm__ const int64_t *>(ids_gm);
    for (int64_t i = 0; i < valid; ++i) {
      int64_t eid = ids64[start + i];
      if (eid < 0) {
        eid = 0;
      } else if (eid >= e) {
        eid = e - 1;
      }
      ranks_ub[i] = static_cast<int32_t>(cnt[eid]++);
    }
  } else {
    for (int64_t i = 0; i < valid; ++i) {
      int32_t eid = ids_gm[start + i];
      if (eid < 0) {
        eid = 0;
      } else if (eid >= static_cast<int32_t>(e)) {
        eid = static_cast<int32_t>(e - 1);
      }
      ranks_ub[i] = static_cast<int32_t>(cnt[eid]++);
    }
  }
  for (int64_t j = 0; j < e; ++j) {
    cnt_ub[j] = static_cast<int32_t>(cnt[j]);
  }
  if (write_offsets != 0) {
    int32_t off = 0;
    const int32_t bm32 = static_cast<int32_t>(bm);
    for (int64_t j = 0; j < e; ++j) {
      offsets_ub[j] = off;
      const int32_t c = static_cast<int32_t>(cnt[j]);
      off += ((c + bm32 - 1) / bm32) * bm32;
    }
    offsets_ub[e] = off;
  }

  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
  copy_ubuf_to_gm_align_b32(
      reinterpret_cast<__gm__ float *>(inv_gm + start),
      reinterpret_cast<__ubuf__ float *>(ranks_ub), 0, 1,
      static_cast<uint32_t>(valid) * 4U, 0, 0, 0, 0);
  copy_ubuf_to_gm_align_b32(
      reinterpret_cast<__gm__ float *>(chunk_counts_gm + chunk * e),
      reinterpret_cast<__ubuf__ float *>(cnt_ub), 0, 1,
      static_cast<uint32_t>(e) * 4U, 0, 0, 0, 0);
  if (write_offsets != 0) {
    auto *offsets_gm = offsets_mem->aligned + offsets_mem->offset;
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ float *>(offsets_gm),
        reinterpret_cast<__ubuf__ float *>(offsets_ub), 0, 1,
        static_cast<uint32_t>(e + 1) * 4U, 0, 0, 0, 0);
  }
  pipe_barrier(PIPE_ALL);
}

// True 4-slot MTE2-prefetch, zero-scalar-UB hidden-state packer for BF16/FP16 rows.
// Primes up to 3 random MTE2 gathers ahead before issuing MTE3 on the oldest slot,
// keeping MTE2 || MTE3 continuously overlapped across row and chunk boundaries.
// Uses EVENT_ID4..EVENT_ID7 and PIPE_ALL entry/exit barriers to avoid colliding
// with BiShengIR InsertSync event IDs (0..3).
// Scratch layout (10240 floats = 40 KiB UB):
//   buf[0..3] = base + 0..6144 (4 x 4096 b16 = 32 KiB)
//   zero_buf  = base + 8192    (1 x 4096 b16 =  8 KiB)
extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_pack_rows_v1(
    MarlinMemref2D<__gm__ int16_t> *x_mem,
    MarlinMemref2D<__gm__ int32_t> *routes_mem,
    MarlinMemref2D<__gm__ int32_t> *counts_mem,
    MarlinMemref2D<__gm__ int32_t> *offsets_mem,
    MarlinMemref2D<__gm__ int32_t> *experts_mem,
    MarlinMemref2D<__gm__ int16_t> *out_mem, int64_t tile_start,
    int64_t tile_step, int64_t num_tiles, int64_t bm, int64_t k, int64_t topk,
    MarlinMemref2D<__ubuf__ float> *scratch_ub) {
  if (tile_start >= num_tiles || bm <= 0 || k <= 0 || topk <= 0)
    return;

  auto *x_gm =
      reinterpret_cast<__gm__ uint16_t *>(x_mem->aligned + x_mem->offset);
  auto *routes_gm = reinterpret_cast<__gm__ const int32_t *>(
      routes_mem->aligned + routes_mem->offset);
  auto *counts_gm = reinterpret_cast<__gm__ const int32_t *>(
      counts_mem->aligned + counts_mem->offset);
  auto *offsets_gm = reinterpret_cast<__gm__ const int32_t *>(
      offsets_mem->aligned + offsets_mem->offset);
  auto *experts_gm = reinterpret_cast<__gm__ const int32_t *>(
      experts_mem->aligned + experts_mem->offset);
  auto *out_gm =
      reinterpret_cast<__gm__ uint16_t *>(out_mem->aligned + out_mem->offset);

  auto *base = scratch_ub->aligned + scratch_ub->offset;
  auto *zero_u16 = reinterpret_cast<__ubuf__ uint16_t *>(base + 8192);

  // Initialize one 4096-element (8 KiB) zero strip once (0x0000 for BF16/FP16).
  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  vector_dup(reinterpret_cast<__ubuf__ half *>(zero_u16), static_cast<half>(0),
             32, 1, 1, 8, 0);
  pipe_barrier(PIPE_ALL);

  int64_t slot_out_off[4];
  uint16_t slot_burst[4];
  int64_t head = 0;
  int64_t tail = 0;

  for (int64_t tile = tile_start; tile < num_tiles; tile += tile_step) {
    const int32_t ex = experts_gm[tile];
    if (ex < 0)
      continue;
    const int64_t begin = static_cast<int64_t>(offsets_gm[ex]);
    const int64_t count = static_cast<int64_t>(counts_gm[ex]);
    const int64_t tile_base = tile * bm;
    for (int64_t r = 0; r < bm; ++r) {
      const int64_t row = tile_base + r;
      const int64_t local = row - begin;
      if (local >= 0 && local < count) {
        const int64_t token = static_cast<int64_t>(routes_gm[row]) / topk;
        for (int64_t col_off = 0; col_off < k; col_off += 4096) {
          const int64_t rem = k - col_off;
          const int64_t chunk = rem < 4096 ? rem : 4096;
          const uint16_t burst = static_cast<uint16_t>(chunk / 16);
          const int hslot = static_cast<int>(head & 3);
          if (head >= 4) {
            marlin_wait_mte3_mte2_hi(hslot);
          }
          auto *buf_u16 = reinterpret_cast<__ubuf__ uint16_t *>(
              base + static_cast<int64_t>(hslot) * 2048);
          copy_gm_to_ubuf(buf_u16, x_gm + token * k + col_off, 0, 1, burst, 0,
                          0);
          marlin_set_mte2_mte3_hi(hslot);
          slot_out_off[hslot] = row * k + col_off;
          slot_burst[hslot] = burst;
          ++head;
          if (head - tail >= 4) {
            const int tslot = static_cast<int>(tail & 3);
            auto *tbuf_u16 = reinterpret_cast<__ubuf__ uint16_t *>(
                base + static_cast<int64_t>(tslot) * 2048);
            marlin_wait_mte2_mte3_hi(tslot);
            copy_ubuf_to_gm(out_gm + slot_out_off[tslot], tbuf_u16, 0, 1,
                            slot_burst[tslot], 0, 0);
            marlin_set_mte3_mte2_hi(tslot);
            ++tail;
          }
        }
      } else {
        for (int64_t col_off = 0; col_off < k; col_off += 4096) {
          const int64_t rem = k - col_off;
          const int64_t chunk = rem < 4096 ? rem : 4096;
          const uint16_t burst = static_cast<uint16_t>(chunk / 16);
          copy_ubuf_to_gm(out_gm + row * k + col_off, zero_u16, 0, 1, burst, 0,
                          0);
        }
      }
    }
  }

  while (tail < head) {
    const int tslot = static_cast<int>(tail & 3);
    auto *tbuf_u16 = reinterpret_cast<__ubuf__ uint16_t *>(
        base + static_cast<int64_t>(tslot) * 2048);
    marlin_wait_mte2_mte3_hi(tslot);
    copy_ubuf_to_gm(out_gm + slot_out_off[tslot], tbuf_u16, 0, 1,
                    slot_burst[tslot], 0, 0);
    marlin_set_mte3_mte2_hi(tslot);
    ++tail;
  }

  const int64_t drain = tail < 4 ? tail : 4;
  for (int64_t d = 0; d < drain; ++d) {
    marlin_wait_mte3_mte2_hi(static_cast<int>((tail - 1 - d) & 3));
  }
  pipe_barrier(PIPE_ALL);
}

// Persistent 4-slot MTE2-prefetch token scatter for segmented_expert_moe.
// Each AIV scans tokens [start_m, end_m), filters inv[m*topk + 0..topk-1] into
// [seg_start, seg_start + seg_rows), reads X[m] ONCE per active token, and
// issues back-to-back MTE3 copies to all matching destinations in packed_x
// (skipping padding rows entirely; expert_panel_kernel bounds by local_counts).
// Uses EVENT_ID4..EVENT_ID7 and PIPE_ALL entry/exit barriers.
// Scratch layout (8192 floats = 32 KiB UB):
//   buf[0..3] = base + 0..6144 (4 x 4096 b16 = 32 KiB)
extern "C"[aicore] __attribute__((always_inline)) void
_mlir_ciface_marlin_scatter_seg_v1(
    MarlinMemref2D<__gm__ int16_t> *x_mem,
    MarlinMemref2D<__gm__ int32_t> *inv_mem,
    MarlinMemref2D<__gm__ int16_t> *out_mem, int64_t start_m, int64_t end_m,
    int64_t seg_start, int64_t seg_rows, int64_t k, int64_t topk,
    MarlinMemref2D<__ubuf__ float> *scratch_ub) {
  if (start_m >= end_m || seg_rows <= 0 || k <= 0 || topk <= 0)
    return;

  auto *x_gm =
      reinterpret_cast<__gm__ uint16_t *>(x_mem->aligned + x_mem->offset);
  auto *inv_gm = reinterpret_cast<__gm__ const int32_t *>(inv_mem->aligned +
                                                          inv_mem->offset);
  auto *out_gm =
      reinterpret_cast<__gm__ uint16_t *>(out_mem->aligned + out_mem->offset);
  auto *base = scratch_ub->aligned + scratch_ub->offset;

  pipe_barrier(PIPE_ALL);

  const int64_t seg_end = seg_start + seg_rows;
  int64_t slot_local_rows[4][16];
  int32_t slot_cnt[4];
  int64_t slot_col_off[4];
  uint16_t slot_burst[4];
  int64_t head = 0;
  int64_t tail = 0;

  for (int64_t m = start_m; m < end_m; ++m) {
    int64_t dst_rows[16];
    int32_t cnt = 0;
    const int64_t inv_base = m * topk;
    for (int64_t t = 0; t < topk; ++t) {
      const int64_t row = static_cast<int64_t>(inv_gm[inv_base + t]);
      if (row >= seg_start && row < seg_end) {
        dst_rows[cnt++] = row - seg_start;
      }
    }
    if (cnt == 0)
      continue;

    for (int64_t col_off = 0; col_off < k; col_off += 4096) {
      const int64_t rem = k - col_off;
      const int64_t chunk = rem < 4096 ? rem : 4096;
      const uint16_t burst = static_cast<uint16_t>(chunk / 16);
      const int hslot = static_cast<int>(head & 3);
      if (head >= 4) {
        marlin_wait_mte3_mte2_hi(hslot);
      }
      auto *buf_u16 = reinterpret_cast<__ubuf__ uint16_t *>(
          base + static_cast<int64_t>(hslot) * 2048);
      copy_gm_to_ubuf(buf_u16, x_gm + m * k + col_off, 0, 1, burst, 0, 0);
      marlin_set_mte2_mte3_hi(hslot);
      slot_cnt[hslot] = cnt;
      slot_col_off[hslot] = col_off;
      slot_burst[hslot] = burst;
      for (int32_t j = 0; j < cnt; ++j) {
        slot_local_rows[hslot][j] = dst_rows[j];
      }
      ++head;
      if (head - tail >= 4) {
        const int tslot = static_cast<int>(tail & 3);
        auto *tbuf_u16 = reinterpret_cast<__ubuf__ uint16_t *>(
            base + static_cast<int64_t>(tslot) * 2048);
        const int32_t tcnt = slot_cnt[tslot];
        const int64_t tcol = slot_col_off[tslot];
        const uint16_t tburst = slot_burst[tslot];
        marlin_wait_mte2_mte3_hi(tslot);
        for (int32_t j = 0; j < tcnt; ++j) {
          copy_ubuf_to_gm(out_gm + slot_local_rows[tslot][j] * k + tcol,
                          tbuf_u16, 0, 1, tburst, 0, 0);
        }
        marlin_set_mte3_mte2_hi(tslot);
        ++tail;
      }
    }
  }

  while (tail < head) {
    const int tslot = static_cast<int>(tail & 3);
    auto *tbuf_u16 = reinterpret_cast<__ubuf__ uint16_t *>(
        base + static_cast<int64_t>(tslot) * 2048);
    const int32_t tcnt = slot_cnt[tslot];
    const int64_t tcol = slot_col_off[tslot];
    const uint16_t tburst = slot_burst[tslot];
    marlin_wait_mte2_mte3_hi(tslot);
    for (int32_t j = 0; j < tcnt; ++j) {
      copy_ubuf_to_gm(out_gm + slot_local_rows[tslot][j] * k + tcol, tbuf_u16,
                      0, 1, tburst, 0, 0);
    }
    marlin_set_mte3_mte2_hi(tslot);
    ++tail;
  }

  const int64_t drain = tail < 4 ? tail : 4;
  for (int64_t d = 0; d < drain; ++d) {
    marlin_wait_mte3_mte2_hi(static_cast<int>((tail - 1 - d) & 3));
  }
  pipe_barrier(PIPE_ALL);
}

#endif  // defined(__DAV_VEC__)
