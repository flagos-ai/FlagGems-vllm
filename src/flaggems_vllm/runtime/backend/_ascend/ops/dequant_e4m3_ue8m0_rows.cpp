// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Self-contained Ascend 910B (dav-c220-vec) FP8 E4M3FN + UE8M0 row dequantizer
// for SharedKV FP8 decode, compiled via FlagTree TLE @dialect(name="cann").
// Adapted from FlagTree #1581 (@monellz) to remove AscendNPU-IR Utils.h and
// compiler custom-op registration dependencies.
#include <cstdint>

template <typename T>
struct Memref2D {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
};

static inline [aicore] int64_t clamp_min(int64_t a, int64_t b) { return a < b ? a : b; }
static inline [aicore] int64_t clamp_max(int64_t a, int64_t b) { return a > b ? a : b; }

#define INTRINSIC(NAME, ...) NAME(__VA_ARGS__)

extern "C" [aicore] __attribute__((always_inline)) void
_mlir_ciface_dequant_e4m3_ue8m0_rows_bf16(
    Memref2D<__gm__ int64_t> *win_pool,
    Memref2D<__gm__ int64_t> *cmp_pool,
    Memref2D<__gm__ int32_t> *ori_table,
    Memref2D<__gm__ int32_t> *cmp_table,
    Memref2D<__gm__ int32_t> *cmp_indices, int64_t first_row,
    int64_t win_start, int64_t win_count, int64_t count, int64_t ori_cols,
    int64_t cmp_cols, int64_t max_cmp, int64_t has_indices, int64_t page_stride,
    int64_t record_bytes, int64_t scale_offset, int64_t page_slots,
    Memref2D<__gm__ bfloat16_t> *dst,
    Memref2D<__ubuf__ bfloat16_t> *scratch) {
  auto wp = (__gm__ uint8_t *)(win_pool->aligned + win_pool->offset);
  auto cp = (__gm__ uint8_t *)(cmp_pool->aligned + cmp_pool->offset);
  auto ot = ori_table->aligned + ori_table->offset;
  auto ct = cmp_table->aligned + cmp_table->offset;
  auto ci = cmp_indices->aligned + cmp_indices->offset;
  const int64_t ot_stride = ori_table->strides[0];
  const int64_t ct_stride = cmp_table->strides[0];
  const int64_t ci_stride = cmp_indices->strides[0];
  const int64_t rows = scratch->sizes[0];
  auto final_buf = (__ubuf__ uint16_t *)(scratch->aligned + scratch->offset);
  auto scales = final_buf + rows * 512;
  auto raw = (__ubuf__ uint8_t *)(final_buf + rows * 528);
  const int64_t wc = clamp_max((int64_t)0, win_count);
  const int64_t valid_rows = clamp_min(rows, clamp_max((int64_t)0, count - first_row));
  INTRINSIC(set_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
  INTRINSIC(wait_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_mask_count);
  INTRINSIC(set_vector_mask, 0, rows * (16 + record_bytes / 2));
  INTRINSIC(vector_dup, (__ubuf__ half *)scales, (half)0, (uint8_t)1,
            (uint16_t)1, 1, (uint8_t)8, 0);
  INTRINSIC(set_flag, PIPE_V, PIPE_MTE2, EVENT_ID7);
  INTRINSIC(wait_flag, PIPE_V, PIPE_MTE2, EVENT_ID7);
  for (int64_t i = 0; i < rows; ++i) {
    const int64_t row = first_row + i;
    if (row < 0 || row >= count) continue;
    if (row < wc) {
      const int64_t pos = win_start + row;
      if (pos < 0) continue;
      const int64_t page_idx = pos / page_slots;
      const int64_t slot = pos % page_slots;
      if (page_idx >= ori_cols) continue;
      const int64_t page = ot[page_idx * ot_stride];
      if (page < 0) continue;
      const int64_t rest = clamp_min(rows - i, clamp_min(wc, count) - row);
      const int64_t run = clamp_min(rest, page_slots - slot);
      copy_gm_to_ubuf_align_b8(raw + i * record_bytes,
                               wp + page * page_stride + slot * record_bytes, 0,
                               1, (uint32_t)(run * record_bytes), 0, 0, 0, 0);
      copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t *)(scales + i * 16),
                               wp + page * page_stride + scale_offset + slot * 8,
                               0, (uint16_t)run, 8, 0, 0, 0, 0);
      i += run - 1;
    } else if (has_indices == 0) {
      const int64_t pos = row - wc;
      if (pos >= max_cmp) continue;
      const int64_t page_idx = pos / page_slots;
      const int64_t slot = pos % page_slots;
      if (page_idx >= cmp_cols) continue;
      const int64_t page = ct[page_idx * ct_stride];
      if (page < 0) continue;
      const int64_t rest = clamp_min(rows - i, clamp_min(count - row, max_cmp - pos));
      const int64_t run = clamp_min(rest, page_slots - slot);
      copy_gm_to_ubuf_align_b8(raw + i * record_bytes,
                               cp + page * page_stride + slot * record_bytes, 0,
                               1, (uint32_t)(run * record_bytes), 0, 0, 0, 0);
      copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t *)(scales + i * 16),
                               cp + page * page_stride + scale_offset + slot * 8,
                               0, (uint16_t)run, 8, 0, 0, 0, 0);
      i += run - 1;
    } else {
      const int64_t idx_pos = row - wc;
      const int64_t picked = ci[idx_pos * ci_stride];
      if (picked < 0 || picked >= max_cmp) continue;
      const int64_t page_idx = picked / page_slots;
      const int64_t slot = picked % page_slots;
      if (page_idx >= cmp_cols) continue;
      const int64_t page = ct[page_idx * ct_stride];
      if (page < 0) continue;
      const int64_t rest = clamp_min(rows - i, count - row);
      const int64_t max_run = clamp_min(rest, clamp_min(max_cmp - picked, page_slots - slot));
      int64_t run = 1;
      while (run < max_run && ci[(idx_pos + run) * ci_stride] == picked + run) ++run;
      copy_gm_to_ubuf_align_b8(raw + i * record_bytes,
                               cp + page * page_stride + slot * record_bytes, 0,
                               1, (uint32_t)(run * record_bytes), 0, 0, 0, 0);
      copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t *)(scales + i * 16),
                               cp + page * page_stride + scale_offset + slot * 8,
                               0, (uint16_t)run, 8, 0, 0, 0, 0);
      i += run - 1;
    }
  }
  INTRINSIC(set_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
  INTRINSIC(wait_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
  INTRINSIC(set_mask_norm);
  INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
  for (int64_t group = 0; group < 4; ++group) {
    INTRINSIC(vconv_s82f16, (__ubuf__ half *)(final_buf + group * 128),
              (__ubuf__ int8_t *)(raw + group * 128), (uint8_t)rows,
              (uint16_t)1, (uint16_t)1, (uint16_t)32, (uint16_t)18);
  }
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_mask_count);
  INTRINSIC(set_vector_mask, 0, rows * 512);
  INTRINSIC(vconv_f162s16r, (__ubuf__ int16_t *)final_buf, (__ubuf__ half *)final_buf,
            (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vadds, (__ubuf__ int16_t *)final_buf, (__ubuf__ int16_t *)final_buf,
            (int16_t)1, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vshl, final_buf, final_buf, (uint16_t)7, (uint8_t)1, (uint16_t)1,
            (uint16_t)1, (uint16_t)8, (uint16_t)8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_vector_mask, 0, 128);
  INTRINSIC(vector_dup, (__ubuf__ int16_t *)raw, (int16_t)0xbfff, (uint8_t)1,
            (uint16_t)1, 1, (uint8_t)8, 0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_vector_mask, 0, rows * 512);
  INTRINSIC(vand, final_buf, final_buf, (__ubuf__ uint16_t *)raw, (uint8_t)1,
            (uint16_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8,
            (uint16_t)0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vadds, (__ubuf__ int16_t *)final_buf, (__ubuf__ int16_t *)final_buf,
            (int16_t)-128, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vmuls, (__ubuf__ half *)final_buf, (__ubuf__ half *)final_buf, (half)256,
            1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(copy_ubuf_to_ubuf, (__ubuf__ uint8_t *)(final_buf + 448), raw + 448, 0,
            rows, 4, 14, 28);
  INTRINSIC(pipe_barrier, PIPE_V);
  auto bias = (__ubuf__ uint16_t *)raw;
  auto temp = bias + rows * 128;
  INTRINSIC(set_mask_norm);
  INTRINSIC(set_vector_mask, 0, 255);
  INTRINSIC(vector_dup, (__ubuf__ int16_t *)bias, (int16_t)0x000f, (uint8_t)1,
            (uint16_t)1, 1, (uint8_t)8, 0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
  INTRINSIC(vreducev2, temp, scales, bias, (uint8_t)(rows / 8), (uint16_t)1,
            (uint8_t)0, (uint16_t)8, (uint16_t)0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_mask_count);
  INTRINSIC(set_vector_mask, 0, rows * 8);
  INTRINSIC(vconv_u82f16, (__ubuf__ half *)scales, (__ubuf__ uint8_t *)temp,
            (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vconv_f162s16r, (__ubuf__ int16_t *)scales, (__ubuf__ half *)scales,
            (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);
  INTRINSIC(pipe_barrier, PIPE_V);
  auto work = (__ubuf__ float *)temp;
  auto tmp16 = (__ubuf__ uint16_t *)work;
  auto low = tmp16 + rows * 8;
  INTRINSIC(vadds, (__ubuf__ int16_t *)low, (__ubuf__ int16_t *)scales,
            (int16_t)-1, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, (__ubuf__ int16_t *)tmp16, (__ubuf__ int16_t *)scales,
            (int16_t)1, 1, 1, 1, 8, 8);
  INTRINSIC(vshl, scales, scales, (uint16_t)7, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vshr, tmp16, tmp16, (uint16_t)8, 1, 1, 1, 8, 8, 0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vshr, low, low, (uint16_t)15, 1, 1, 1, 8, 8, 0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vor, tmp16, tmp16, low, 1, 1, 1, 1, 8, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vshl, tmp16, tmp16, (uint16_t)6, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vor, scales, scales, tmp16, 1, 1, 1, 1, 8, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vconv_bf162f32, work, (__ubuf__ bfloat16_t *)scales, 1, 1, 1, 8, 4);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_mask_norm);
  if (valid_rows > 0) {
    INTRINSIC(set_vector_mask, 0, (uint64_t)-1);
    INTRINSIC(vbrcb, (__ubuf__ uint32_t *)bias, (__ubuf__ uint32_t *)work, 1, 8,
              (uint8_t)valid_rows);
    INTRINSIC(pipe_barrier, PIPE_V);
    const auto repeat = (uint8_t)valid_rows;
    for (int64_t group = 0; group < 7; ++group) {
      auto target = final_buf + group * 64;
      INTRINSIC(vconv_f162f32, work, (__ubuf__ half *)target, repeat, 1, 1, 8, 32);
      INTRINSIC(pipe_barrier, PIPE_V);
      INTRINSIC(vmul, work, work, (__ubuf__ float *)bias + group * 8, repeat, 1,
                1, 0, 8, 8, 8);
      INTRINSIC(pipe_barrier, PIPE_V);
      INTRINSIC(vconv_f322bf16r, (__ubuf__ bfloat16_t *)target, work, repeat, 1,
                1, 32, 8);
      INTRINSIC(pipe_barrier, PIPE_V);
    }
  }
  INTRINSIC(set_mask_norm);
  INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
  INTRINSIC(set_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
  INTRINSIC(copy_ubuf_to_gm_align_b8,
            (__gm__ uint8_t *)(dst->aligned + dst->offset),
            (__ubuf__ uint8_t *)final_buf, 0, 1, rows * 512 * 2, 0, 0, 0, 0);
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_S, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_S, EVENT_ID5);
}
