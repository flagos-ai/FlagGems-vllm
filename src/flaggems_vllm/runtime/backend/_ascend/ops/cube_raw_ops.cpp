// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Self-contained Ascend 910B (dav-c220-cube) Cube primitives compiled via
// FlagTree TLE @dialect(name="cann") + tle_raw.call, without compiler custom-op
// registration or AscendNPU-IR header dependencies.
//
// Physical on-chip scratchpad byte offsets are passed explicitly (L1: 512 KiB,
// L0A: 64 KiB, L0B: 64 KiB, L0C: 128 KiB). Pipeline barriers remain the
// caller's responsibility via native tle.dsa.tile_{set,wait}_flag.
#include <cstdint>

template <typename T> struct Memref1D {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[1];
  int64_t strides[1];
};

namespace {

constexpr int64_t kMaxNd2NzU16Stride = 65535;

template <typename T>
__aicore__ __attribute__((always_inline)) void
nd2nz_impl(Memref1D<__gm__ T> *src, int32_t l1_byte_off, int32_t rows,
           int32_t cols, int64_t src_stride, int32_t dst_nz_c0_stride) {
  __cbuf__ T *dst_ptr = reinterpret_cast<__cbuf__ T *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l1_byte_off)));
  __gm__ T *src_ptr = src->aligned + src->offset;
  if (src_stride <= kMaxNd2NzU16Stride) {
    if constexpr (sizeof(T) == 1) {
      copy_gm_to_cbuf_multi_nd2nz_b8(
          dst_ptr, src_ptr, 0, 1, static_cast<uint16_t>(rows),
          static_cast<uint16_t>(cols), 0, static_cast<uint16_t>(src_stride),
          static_cast<uint16_t>(dst_nz_c0_stride), 1, 1);
    } else {
      copy_gm_to_cbuf_multi_nd2nz_b16(
          dst_ptr, src_ptr, 0, 1, static_cast<uint16_t>(rows),
          static_cast<uint16_t>(cols), 0, static_cast<uint16_t>(src_stride),
          static_cast<uint16_t>(dst_nz_c0_stride), 1, 1);
    }
  } else {
    constexpr int64_t kC0Elems = 32 / sizeof(T);
    for (int64_t r = 0; r < rows; ++r) {
      if constexpr (sizeof(T) == 1) {
        copy_gm_to_cbuf_multi_nd2nz_b8(
            dst_ptr + r * kC0Elems, src_ptr + r * src_stride, 0, 1, 1,
            static_cast<uint16_t>(cols), 0, 0,
            static_cast<uint16_t>(dst_nz_c0_stride), 0, 1);
      } else {
        copy_gm_to_cbuf_multi_nd2nz_b16(
            dst_ptr + r * kC0Elems, src_ptr + r * src_stride, 0, 1, 1,
            static_cast<uint16_t>(cols), 0, 0,
            static_cast<uint16_t>(dst_nz_c0_stride), 0, 1);
      }
    }
  }
}

template <typename T>
__aicore__ __attribute__((always_inline)) void
load_l12l0a_impl(int32_t l0a_byte_off, int32_t l1_byte_off, int32_t start_idx,
                 int32_t dst_gap, int32_t src_stride, int32_t if_transpose,
                 int32_t repeat_times, int32_t num_steps) {
  __cbuf__ T *src_ptr = reinterpret_cast<__cbuf__ T *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l1_byte_off)));
  const int32_t step_bytes = repeat_times * 512;
  for (int32_t step = 0; step < num_steps; ++step) {
    __ca__ T *dst_ptr = reinterpret_cast<__ca__ T *>(static_cast<uint64_t>(
        static_cast<uint32_t>(l0a_byte_off + step * step_bytes)));
    if (if_transpose) {
      load_cbuf_to_ca(dst_ptr, src_ptr, static_cast<uint16_t>(start_idx + step),
                      static_cast<uint8_t>(repeat_times),
                      static_cast<uint16_t>(src_stride),
                      static_cast<uint16_t>(dst_gap), 0, 1, inc);
    } else {
      load_cbuf_to_ca(dst_ptr, src_ptr, static_cast<uint16_t>(start_idx + step),
                      static_cast<uint8_t>(repeat_times),
                      static_cast<uint16_t>(src_stride),
                      static_cast<uint16_t>(dst_gap), 0, 0, inc);
    }
  }
}

template <typename T>
__aicore__ __attribute__((always_inline)) void
load_l12l0b_impl(int32_t l0b_byte_off, int32_t l1_byte_off, int32_t start_idx,
                 int32_t dst_gap, int32_t src_stride, int32_t if_transpose,
                 int32_t repeat_times, int32_t num_steps) {
  __cbuf__ T *src_ptr = reinterpret_cast<__cbuf__ T *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l1_byte_off)));
  const int32_t step_bytes = repeat_times * 512;
  for (int32_t step = 0; step < num_steps; ++step) {
    __cb__ T *dst_ptr = reinterpret_cast<__cb__ T *>(static_cast<uint64_t>(
        static_cast<uint32_t>(l0b_byte_off + step * step_bytes)));
    if (if_transpose) {
      load_cbuf_to_cb(dst_ptr, src_ptr, static_cast<uint16_t>(start_idx + step),
                      static_cast<uint8_t>(repeat_times),
                      static_cast<uint16_t>(src_stride),
                      static_cast<uint16_t>(dst_gap), 0, 1, inc);
    } else {
      load_cbuf_to_cb(dst_ptr, src_ptr, static_cast<uint16_t>(start_idx + step),
                      static_cast<uint8_t>(repeat_times),
                      static_cast<uint16_t>(src_stride),
                      static_cast<uint16_t>(dst_gap), 0, 0, inc);
    }
  }
}

template <typename DstT, typename InT>
__aicore__ __attribute__((always_inline)) void
mmad_impl(int32_t l0c_byte_off, int32_t l0a_byte_off, int32_t l0b_byte_off,
          int32_t m, int32_t n, int32_t k, int32_t init_val) {
  __cc__ DstT *c = reinterpret_cast<__cc__ DstT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0c_byte_off)));
  __ca__ InT *a = reinterpret_cast<__ca__ InT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0a_byte_off)));
  __cb__ InT *b = reinterpret_cast<__cb__ InT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0b_byte_off)));
  mad(c, a, b, static_cast<uint16_t>(m), static_cast<uint16_t>(k),
      static_cast<uint16_t>(n), 0, false, false, init_val != 0);
}

template <typename DstT, typename InT>
__aicore__ __attribute__((always_inline)) void
mmad_l1_impl(int32_t l0c_byte_off, int32_t a_l1_byte_off, int32_t b_l1_byte_off,
             int32_t m, int32_t k, int32_t n, int32_t transpose_b,
             int32_t init_val, int32_t start_step, int32_t drain_end) {
  constexpr int32_t kC0 = 32 / sizeof(InT);
  const int32_t m_blocks = m / 16;
  const int32_t n_blocks = n / 16;
  const int32_t k_blocks = k / kC0;
  const int32_t max_mn = m_blocks >= n_blocks ? m_blocks : n_blocks;
  const int32_t half_chunk = 64 / max_mn;
  const int32_t chunk = k_blocks < half_chunk ? k_blocks : half_chunk;
  const int32_t steps = k_blocks / chunk;

  for (int32_t step = 0; step < steps; ++step) {
    const int32_t gstep = start_step + step;
    const int32_t bank = gstep & 1;
    const int32_t l0_off = bank * 32768;
    if (gstep >= 2) {
      if (bank == 0) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      } else {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
      }
    }
    load_l12l0a_impl<InT>(l0_off, a_l1_byte_off, step * chunk * m_blocks, 0,
                          m_blocks, 0, chunk, m_blocks);
    if constexpr (sizeof(InT) == 1) {
      if (transpose_b != 0) {
        load_l12l0b_impl<int8_t>(l0_off, b_l1_byte_off,
                                 step * chunk * n_blocks, 0, 1, 0,
                                 n_blocks * chunk, 1);
      } else {
        __cbuf__ int8_t *b_ptr = reinterpret_cast<__cbuf__ int8_t *>(
            static_cast<uint64_t>(static_cast<uint32_t>(b_l1_byte_off)));
        for (int32_t kb = 0; kb < chunk; ++kb) {
          __cb__ int8_t *dst_ptr = reinterpret_cast<__cb__ int8_t *>(
              static_cast<uint64_t>(
                  static_cast<uint32_t>(l0_off + kb * n_blocks * 512)));
          load_cbuf_to_cb_transpose(
              dst_ptr, b_ptr, static_cast<uint16_t>(step * chunk + kb),
              static_cast<uint8_t>(n / 32), static_cast<uint16_t>(k_blocks), 1,
              inc, 0);
        }
      }
    } else {
      load_l12l0b_impl<bfloat16_t>(l0_off, b_l1_byte_off,
                                   step * chunk * n_blocks, 0, 1, 0,
                                   n_blocks * chunk, 1);
    }
    if (bank == 0) {
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
    } else {
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
    }
    mmad_impl<DstT, InT>(l0c_byte_off, l0_off, l0_off, m, n, chunk * kC0,
                         (init_val != 0 && step == 0) ? 1 : 0);
    if (bank == 0) {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    } else {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    }
  }
  if (drain_end != 0) {
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    if (start_step + steps >= 2) {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    }
  }
}

template <typename DstT, typename SrcT, QuantMode_t QMode>
__aicore__ __attribute__((always_inline)) void
fixpipe_l0c2gm_impl(Memref1D<__gm__ DstT> *dst, int32_t l0c_byte_off,
                    int32_t n_size, int32_t m_size, int32_t src_stride,
                    int32_t dst_stride, int64_t deq_scalar) {
  set_nd_para(1);
  if constexpr (QMode == QuantMode_t::DEQF16) {
    set_quant_pre(static_cast<uint64_t>(deq_scalar));
  }
  __gm__ DstT *dst_ptr = dst->aligned + dst->offset;
  __cc__ SrcT *src_ptr = reinterpret_cast<__cc__ SrcT *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l0c_byte_off)));
  copy_matrix_cc_to_gm(dst_ptr, src_ptr, 0, static_cast<uint16_t>(n_size),
                       static_cast<uint16_t>(m_size),
                       static_cast<uint32_t>(dst_stride),
                       static_cast<uint16_t>(src_stride), 0, QMode, 0, false,
                       true);
}

} // namespace

extern "C" {

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_nd2nz_s8(Memref1D<__gm__ int8_t> *src, int32_t l1_byte_off,
                           int32_t rows, int32_t cols, int64_t src_stride,
                           int32_t dst_nz_c0_stride) {
  nd2nz_impl<int8_t>(src, l1_byte_off, rows, cols, src_stride,
                     dst_nz_c0_stride);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_nd2nz_bf16(Memref1D<__gm__ bfloat16_t> *src,
                             int32_t l1_byte_off, int32_t rows, int32_t cols,
                             int64_t src_stride, int32_t dst_nz_c0_stride) {
  nd2nz_impl<bfloat16_t>(src, l1_byte_off, rows, cols, src_stride,
                         dst_nz_c0_stride);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_load_l12l0a_s8(int32_t l0a_byte_off, int32_t l1_byte_off,
                                 int32_t start_idx, int32_t dst_gap,
                                 int32_t src_stride, int32_t if_transpose,
                                 int32_t repeat_times, int32_t num_steps) {
  load_l12l0a_impl<int8_t>(l0a_byte_off, l1_byte_off, start_idx, dst_gap,
                           src_stride, if_transpose, repeat_times, num_steps);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_load_l12l0a_bf16(int32_t l0a_byte_off, int32_t l1_byte_off,
                                   int32_t start_idx, int32_t dst_gap,
                                   int32_t src_stride, int32_t if_transpose,
                                   int32_t repeat_times, int32_t num_steps) {
  load_l12l0a_impl<bfloat16_t>(l0a_byte_off, l1_byte_off, start_idx, dst_gap,
                               src_stride, if_transpose, repeat_times,
                               num_steps);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_load_l12l0b_s8(int32_t l0b_byte_off, int32_t l1_byte_off,
                                 int32_t start_idx, int32_t dst_gap,
                                 int32_t src_stride, int32_t if_transpose,
                                 int32_t repeat_times, int32_t num_steps) {
  load_l12l0b_impl<int8_t>(l0b_byte_off, l1_byte_off, start_idx, dst_gap,
                           src_stride, if_transpose, repeat_times, num_steps);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_load_l12l0b_bf16(int32_t l0b_byte_off, int32_t l1_byte_off,
                                   int32_t start_idx, int32_t dst_gap,
                                   int32_t src_stride, int32_t if_transpose,
                                   int32_t repeat_times, int32_t num_steps) {
  load_l12l0b_impl<bfloat16_t>(l0b_byte_off, l1_byte_off, start_idx, dst_gap,
                               src_stride, if_transpose, repeat_times,
                               num_steps);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_load_l12l0b_transpose_s8(
    int32_t l0b_byte_off, int32_t l1_byte_off, int32_t start_idx,
    int32_t repeat_times, int32_t src_stride, int32_t dst_gap,
    int32_t dst_frac_gap, int32_t num_steps, int32_t dst_step_bytes) {
  __cbuf__ int8_t *src_ptr = reinterpret_cast<__cbuf__ int8_t *>(
      static_cast<uint64_t>(static_cast<uint32_t>(l1_byte_off)));
  for (int32_t step = 0; step < num_steps; ++step) {
    __cb__ int8_t *dst_ptr = reinterpret_cast<__cb__ int8_t *>(
        static_cast<uint64_t>(static_cast<uint32_t>(
            l0b_byte_off + step * dst_step_bytes)));
    load_cbuf_to_cb_transpose(
        dst_ptr, src_ptr, static_cast<uint16_t>(start_idx + step),
        static_cast<uint8_t>(repeat_times), static_cast<uint16_t>(src_stride),
        static_cast<uint16_t>(dst_gap), inc,
        static_cast<uint16_t>(dst_frac_gap));
  }
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_mmad_s8(int32_t l0c_byte_off, int32_t l0a_byte_off,
                          int32_t l0b_byte_off, int32_t m, int32_t n, int32_t k,
                          int32_t init_val) {
  mmad_impl<int32_t, int8_t>(l0c_byte_off, l0a_byte_off, l0b_byte_off, m, n, k,
                             init_val);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_mmad_bf16(int32_t l0c_byte_off, int32_t l0a_byte_off,
                            int32_t l0b_byte_off, int32_t m, int32_t n,
                            int32_t k, int32_t init_val) {
  mmad_impl<float, bfloat16_t>(l0c_byte_off, l0a_byte_off, l0b_byte_off, m, n,
                               k, init_val);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_mmad_l1_s8(int32_t l0c_byte_off, int32_t a_l1_byte_off,
                             int32_t b_l1_byte_off, int32_t m, int32_t k,
                             int32_t n, int32_t transpose_b, int32_t init_val,
                             int32_t start_step, int32_t drain_end) {
  mmad_l1_impl<int32_t, int8_t>(l0c_byte_off, a_l1_byte_off, b_l1_byte_off, m,
                                k, n, transpose_b, init_val, start_step,
                                drain_end);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_mmad_l1_bf16(int32_t l0c_byte_off, int32_t a_l1_byte_off,
                               int32_t b_l1_byte_off, int32_t m, int32_t k,
                               int32_t n, int32_t transpose_b,
                               int32_t init_val, int32_t start_step,
                               int32_t drain_end) {
  mmad_l1_impl<float, bfloat16_t>(l0c_byte_off, a_l1_byte_off, b_l1_byte_off, m,
                                  k, n, transpose_b, init_val, start_step,
                                  drain_end);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_fixpipe_s32_noquant(Memref1D<__gm__ int32_t> *dst,
                                      int32_t l0c_byte_off, int32_t n_size,
                                      int32_t m_size, int32_t src_stride,
                                      int32_t dst_stride) {
  fixpipe_l0c2gm_impl<int32_t, int32_t, QuantMode_t::NoQuant>(
      dst, l0c_byte_off, n_size, m_size, src_stride, dst_stride, 0);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_fixpipe_s32_deqf16(Memref1D<__gm__ half> *dst,
                                     int32_t l0c_byte_off, int32_t n_size,
                                     int32_t m_size, int32_t src_stride,
                                     int32_t dst_stride, int64_t deq_scalar) {
  fixpipe_l0c2gm_impl<half, int32_t, QuantMode_t::DEQF16>(
      dst, l0c_byte_off, n_size, m_size, src_stride, dst_stride, deq_scalar);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_fixpipe_f32_noquant(Memref1D<__gm__ float> *dst,
                                      int32_t l0c_byte_off, int32_t n_size,
                                      int32_t m_size, int32_t src_stride,
                                      int32_t dst_stride) {
  fixpipe_l0c2gm_impl<float, float, QuantMode_t::NoQuant>(
      dst, l0c_byte_off, n_size, m_size, src_stride, dst_stride, 0);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_cube_fixpipe_f32_to_bf16(Memref1D<__gm__ bfloat16_t> *dst,
                                      int32_t l0c_byte_off, int32_t n_size,
                                      int32_t m_size, int32_t src_stride,
                                      int32_t dst_stride) {
  fixpipe_l0c2gm_impl<bfloat16_t, float, QuantMode_t::F322BF16>(
      dst, l0c_byte_off, n_size, m_size, src_stride, dst_stride, 0);
}

} // extern "C"
