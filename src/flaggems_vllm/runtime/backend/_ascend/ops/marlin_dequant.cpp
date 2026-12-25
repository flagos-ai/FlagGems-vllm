// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>

template <typename T> struct MarlinVector {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[1];
  int64_t strides[1];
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
