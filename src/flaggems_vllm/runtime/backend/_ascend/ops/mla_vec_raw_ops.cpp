// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Self-contained Ascend 910B (dav-c220-vec) vector FP16->INT8 RTNE saturating
// conversion compiled via FlagTree TLE @dialect(name="cann") + tle_raw.call.
#include <cstdint>

template <typename T> struct Memref2D {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
};

extern "C" {

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_vec_f16_to_s8_rint_2d(Memref2D<__ubuf__ half> *src,
                                   Memref2D<__ubuf__ int8_t> *dst) {
  __ubuf__ half *src_ptr = src->aligned + src->offset;
  __ubuf__ int8_t *dst_ptr = dst->aligned + dst->offset;
  const int64_t total = src->sizes[0] * src->sizes[1];
  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
  constexpr int64_t kMaxSpan = 255 * 128;
  for (int64_t off = 0; off < total; off += kMaxSpan) {
    const int64_t rem = total - off;
    const int64_t count = rem < kMaxSpan ? rem : kMaxSpan;
    const uint8_t repeats = static_cast<uint8_t>((count + 127) >> 7);
    vconv_f162s8r(dst_ptr + off, src_ptr + off, repeats, 1, 1, 4, 8);
  }
}

} // extern "C"
