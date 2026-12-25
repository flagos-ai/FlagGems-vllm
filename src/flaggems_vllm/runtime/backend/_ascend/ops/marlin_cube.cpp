// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Atomic Ascend 910B (dav-c220-cube) Cube instruction wrappers for Marlin via
// FlagTree TLE @dialect(name="cann") + tle_raw.call.
//
// Contains ONLY 5 single-instruction wrappers x {BF16, FP16} (nd2nz, l1->l0a,
// l1->l0b, mmad, fixpipe). All M-tile loops, K-slab loops, L1/L0/L0C memory
// layouts, and pipeline barriers live strictly in Python @triton.jit TLE
// (_marlin_cube.py).
#include <cstdint>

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
