// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
using namespace __cce_scalar;

// Rank-one memref descriptor used by the FlagTree raw-call ABI.
template <typename T> struct MemRef1D {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[1];
  int64_t strides[1];
};

// The generic integer cast preserves overflow with extra vector passes and
// exceeds 910B UB capacity for 128x128 state tiles. This helper only receives
// rounded integral FP16 values in [-127, 127].
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_gdn_bounded_fp16_to_words(MemRef1D<__ubuf__ half> *src,
                                       int32_t count,
                                       MemRef1D<__ubuf__ uint32_t> *dst) {
  set_mask_count();
  set_vector_mask(0, static_cast<uint64_t>(count));
  auto *bytes = reinterpret_cast<__ubuf__ int8_t *>(dst->aligned + dst->offset);
  vconv_f162s8z(bytes, src->aligned + src->offset, 1, 1, 1, 4, 8);
  set_mask_norm();
  set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}
