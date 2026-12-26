// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Self-contained Ascend 910B (dav-c220-vec) vector raw helpers compiled via
// FlagTree TLE @dialect(name="cann") + tle_raw.call:
// - vec_f16_to_s8_rint_2d: FP16->INT8 RTNE saturating conversion for W8A8 MLA
// - dequant_e4m3_ue8m0_rows_bf16_v3: FP8 E4M3FN + UE8M0 row dequantizer for
//   SharedKV FP8 decode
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

static inline [aicore] int64_t clamp_min(int64_t a, int64_t b) { return a < b ? a : b; }
static inline [aicore] int64_t clamp_max(int64_t a, int64_t b) { return a > b ? a : b; }

#define INTRINSIC(NAME, ...) NAME(__VA_ARGS__)

static inline [aicore] __attribute__((always_inline)) void
scale_and_bf16_dual_work(
    __ubuf__ uint16_t *final_base,
    __ubuf__ float *bias_base,
    __ubuf__ float *work0,
    __ubuf__ float *work1,
    uint8_t repeat) {
  // Software-pipelined dual-work FP16 -> FP32 -> *scale -> BF16 across 7 groups.
  // Bank-staggered work0 (+256 B) and work1 (+512 B) vs bias (+0 B) cut PIPE_V
  // barriers from 12 to 6 and avoid UB bank conflicts.
  INTRINSIC(vconv_f162f32, work0, (__ubuf__ half *)(final_base + 0),
            (uint8_t)(2 * repeat), 1, 1, 8, 16);
  INTRINSIC(pipe_barrier, PIPE_V);

  INTRINSIC(vmul, work0, work0, bias_base + 0 * 8, repeat, 1, 1, 0, 16, 16, 8);
  INTRINSIC(vmul, work0 + 64, work0 + 64, bias_base + 4 * 8, repeat, 1, 1, 0,
            16, 16, 8);
  INTRINSIC(vconv_f162f32, work1, (__ubuf__ half *)(final_base + 64),
            (uint8_t)(2 * repeat), 1, 1, 8, 16);
  INTRINSIC(pipe_barrier, PIPE_V);

  INTRINSIC(vconv_f322bf16r, (__ubuf__ bfloat16_t *)(final_base + 0), work0,
            (uint8_t)(2 * repeat), 1, 1, 16, 8);
  INTRINSIC(vmul, work1, work1, bias_base + 1 * 8, repeat, 1, 1, 0, 16, 16, 8);
  INTRINSIC(vmul, work1 + 64, work1 + 64, bias_base + 5 * 8, repeat, 1, 1, 0,
            16, 16, 8);
  INTRINSIC(pipe_barrier, PIPE_V);

  INTRINSIC(vconv_f322bf16r, (__ubuf__ bfloat16_t *)(final_base + 64), work1,
            (uint8_t)(2 * repeat), 1, 1, 16, 8);
  INTRINSIC(vconv_f162f32, work0, (__ubuf__ half *)(final_base + 128),
            (uint8_t)(2 * repeat), 1, 1, 8, 16);
  INTRINSIC(pipe_barrier, PIPE_V);

  INTRINSIC(vmul, work0, work0, bias_base + 2 * 8, repeat, 1, 1, 0, 16, 16, 8);
  INTRINSIC(vmul, work0 + 64, work0 + 64, bias_base + 6 * 8, repeat, 1, 1, 0,
            16, 16, 8);
  INTRINSIC(vconv_f162f32, work1, (__ubuf__ half *)(final_base + 192),
            repeat, 1, 1, 8, 32);
  INTRINSIC(pipe_barrier, PIPE_V);

  INTRINSIC(vconv_f322bf16r, (__ubuf__ bfloat16_t *)(final_base + 128), work0,
            (uint8_t)(2 * repeat), 1, 1, 16, 8);
  INTRINSIC(vmul, work1, work1, bias_base + 3 * 8, repeat, 1, 1, 0, 8, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);

  INTRINSIC(vconv_f322bf16r, (__ubuf__ bfloat16_t *)(final_base + 192), work1,
            repeat, 1, 1, 32, 8);
}

extern "C" [aicore] __attribute__((always_inline)) void
_mlir_ciface_dequant_e4m3_ue8m0_rows_bf16_v3(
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
  const int64_t rows = dst->sizes[0];
  const int64_t scratch_bytes = scratch->sizes[0] * scratch->sizes[1] * 2;
  auto dst_gm = (__gm__ uint8_t *)(dst->aligned + dst->offset);
  auto final_buf = (__ubuf__ uint16_t *)(scratch->aligned + scratch->offset);
  auto scales = final_buf + rows * 512;
  auto raw = (__ubuf__ uint8_t *)(final_buf + rows * 528);
  const int64_t wc = clamp_max((int64_t)0, win_count);
  const int64_t valid_rows = clamp_min(rows, clamp_max((int64_t)0, count - first_row));
  const bool pow2_page = (page_slots == 128);

  if (valid_rows <= 0) {
    INTRINSIC(set_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
    INTRINSIC(wait_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
    INTRINSIC(set_mask_count);
    INTRINSIC(set_vector_mask, 0, rows * 512);
    INTRINSIC(vector_dup, (__ubuf__ half *)final_buf, (half)0, (uint8_t)1,
              (uint16_t)1, 1, (uint8_t)8, 0);
    INTRINSIC(set_mask_norm);
    INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
    INTRINSIC(set_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
    INTRINSIC(wait_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
    INTRINSIC(copy_ubuf_to_gm_align_b8, dst_gm, (__ubuf__ uint8_t *)final_buf,
              0, 1, (uint32_t)(rows * 512 * 2), 0, 0, 0, 0);
    INTRINSIC(set_flag, PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    INTRINSIC(wait_flag, PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    INTRINSIC(set_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
    INTRINSIC(wait_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
    INTRINSIC(set_flag, PIPE_MTE3, PIPE_S, EVENT_ID5);
    INTRINSIC(wait_flag, PIPE_MTE3, PIPE_S, EVENT_ID5);
    return;
  }

  // A full strip contained in one page needs no zero-fill or vreducev2.
  const bool window_strip = first_row + rows <= wc;
  const bool prefix_strip = first_row >= wc && has_indices == 0;
  const int64_t pos0 = window_strip ? win_start + first_row : first_row - wc;
  const int64_t page_idx0 = pow2_page ? (pos0 >> 7) : (pos0 / page_slots);
  const int64_t slot0 = pow2_page ? (pos0 & 127) : (pos0 % page_slots);
  int64_t page = -1;
  if (valid_rows == rows && first_row >= 0 && pos0 >= 0 &&
      slot0 + rows <= page_slots) {
    if (window_strip && page_idx0 < ori_cols)
      page = ot[page_idx0 * ot_stride];
    else if (prefix_strip && page_idx0 < cmp_cols && pos0 + rows <= max_cmp)
      page = ct[page_idx0 * ct_stride];
  }

  auto packed = (__ubuf__ uint8_t *)(scales + rows * 8);
  uint64_t invalid_mask = 0ULL;
  const bool use_reg_inv_mask = (rows <= 64);

  if (page >= 0) {
    auto pool = window_strip ? wp : cp;
    INTRINSIC(set_flag, PIPE_V, PIPE_MTE2, EVENT_ID7);
    INTRINSIC(wait_flag, PIPE_V, PIPE_MTE2, EVENT_ID7);
    copy_gm_to_ubuf_align_b8(raw,
                             pool + page * page_stride + slot0 * record_bytes,
                             0, 1, (uint32_t)(rows * record_bytes), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(packed,
                             pool + page * page_stride + scale_offset + slot0 * 8,
                             0, 1, (uint32_t)(rows * 8), 0, 0, 0, 0);
  } else {
    if (!use_reg_inv_mask) {
      INTRINSIC(set_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
      INTRINSIC(wait_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
      INTRINSIC(pipe_barrier, PIPE_V);
      INTRINSIC(set_mask_count);
      INTRINSIC(set_vector_mask, 0, rows * (16 + record_bytes / 2));
      INTRINSIC(vector_dup, (__ubuf__ half *)scales, (half)0, (uint8_t)1,
                (uint16_t)1, 1, (uint8_t)8, 0);
    }
    INTRINSIC(set_flag, PIPE_V, PIPE_MTE2, EVENT_ID7);
    INTRINSIC(wait_flag, PIPE_V, PIPE_MTE2, EVENT_ID7);

    int64_t last_ct_pidx = -1;
    int64_t last_ct_page = -1;
    int64_t last_ot_pidx = -1;
    int64_t last_ot_page = -1;

    for (int64_t i = 0; i < rows; ++i) {
      const int64_t row = first_row + i;
      if (row < 0 || row >= count) {
        if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
        continue;
      }
      if (row < wc) {
        const int64_t pos = win_start + row;
        if (pos < 0) {
          if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
          continue;
        }
        const int64_t pidx = pow2_page ? (pos >> 7) : (pos / page_slots);
        const int64_t sl = pow2_page ? (pos & 127) : (pos % page_slots);
        if (pidx >= ori_cols) {
          if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
          continue;
        }
        if (pidx != last_ot_pidx) {
          last_ot_pidx = pidx;
          last_ot_page = ot[pidx * ot_stride];
        }
        const int64_t pg = last_ot_page;
        if (pg < 0) {
          if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
          continue;
        }
        const int64_t rest = clamp_min(rows - i, clamp_min(wc, count) - row);
        const int64_t run = clamp_min(rest, page_slots - sl);
        copy_gm_to_ubuf_align_b8(raw + i * record_bytes,
                                 wp + pg * page_stride + sl * record_bytes, 0,
                                 1, (uint32_t)(run * record_bytes), 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t *)(scales + i * 16),
                                 wp + pg * page_stride + scale_offset + sl * 8,
                                 0, (uint16_t)run, 8, 0, 0, 0, 0);
        i += run - 1;
      } else if (has_indices == 0) {
        const int64_t pos = row - wc;
        if (pos >= max_cmp) {
          if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
          continue;
        }
        const int64_t pidx = pow2_page ? (pos >> 7) : (pos / page_slots);
        const int64_t sl = pow2_page ? (pos & 127) : (pos % page_slots);
        if (pidx >= cmp_cols) {
          if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
          continue;
        }
        if (pidx != last_ct_pidx) {
          last_ct_pidx = pidx;
          last_ct_page = ct[pidx * ct_stride];
        }
        const int64_t pg = last_ct_page;
        if (pg < 0) {
          if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
          continue;
        }
        const int64_t rest = clamp_min(rows - i, clamp_min(count - row, max_cmp - pos));
        const int64_t run = clamp_min(rest, page_slots - sl);
        copy_gm_to_ubuf_align_b8(raw + i * record_bytes,
                                 cp + pg * page_stride + sl * record_bytes, 0,
                                 1, (uint32_t)(run * record_bytes), 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t *)(scales + i * 16),
                                 cp + pg * page_stride + scale_offset + sl * 8,
                                 0, (uint16_t)run, 8, 0, 0, 0, 0);
        i += run - 1;
      } else {
        const int64_t idx_pos = row - wc;
        const int64_t picked = ci[idx_pos * ci_stride];
        if (picked < 0 || picked >= max_cmp) {
          if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
          continue;
        }
        const int64_t pidx = pow2_page ? (picked >> 7) : (picked / page_slots);
        const int64_t sl = pow2_page ? (picked & 127) : (picked % page_slots);
        if (pidx >= cmp_cols) {
          if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
          continue;
        }
        if (pidx != last_ct_pidx) {
          last_ct_pidx = pidx;
          last_ct_page = ct[pidx * ct_stride];
        }
        const int64_t pg = last_ct_page;
        if (pg < 0) {
          if (use_reg_inv_mask) invalid_mask |= (1ULL << i);
          continue;
        }
        const int64_t rest = clamp_min(rows - i, count - row);
        const int64_t max_run = clamp_min(rest, clamp_min(max_cmp - picked, page_slots - sl));
        int64_t run = 1;
        while (run < max_run && ci[(idx_pos + run) * ci_stride] == picked + run) ++run;
        copy_gm_to_ubuf_align_b8(raw + i * record_bytes,
                                 cp + pg * page_stride + sl * record_bytes, 0,
                                 1, (uint32_t)(run * record_bytes), 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t *)(scales + i * 16),
                                 cp + pg * page_stride + scale_offset + sl * 8,
                                 0, (uint16_t)run, 8, 0, 0, 0, 0);
        i += run - 1;
      }
    }
  }

  INTRINSIC(set_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
  INTRINSIC(wait_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);

  INTRINSIC(set_mask_norm);
  INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
#pragma unroll
  for (int64_t group = 0; group < 3; ++group) {
    INTRINSIC(vconv_s82f16, (__ubuf__ half *)(final_buf + group * 128),
              (__ubuf__ int8_t *)(raw + group * 128), (uint8_t)rows,
              (uint16_t)1, (uint16_t)1, (uint16_t)32, (uint16_t)18);
  }
  // Group 3: only 64 NoPE elements (384..447); 448..511 are BF16 RoPE.
  INTRINSIC(set_vector_mask, (uint64_t)0, (uint64_t)-1);
  INTRINSIC(vconv_s82f16, (__ubuf__ half *)(final_buf + 384),
            (__ubuf__ int8_t *)(raw + 384), (uint8_t)rows,
            (uint16_t)1, (uint16_t)1, (uint16_t)32, (uint16_t)18);
  INTRINSIC(pipe_barrier, PIPE_V);

  INTRINSIC(set_mask_count);
  INTRINSIC(set_vector_mask, 0, 128);
  INTRINSIC(vector_dup, (__ubuf__ int16_t *)raw, (int16_t)0xbfff, (uint8_t)1,
            (uint16_t)1, 1, (uint8_t)8, 0);
  INTRINSIC(set_vector_mask, 0, rows * 512);
  INTRINSIC(vadds, (__ubuf__ half *)final_buf, (__ubuf__ half *)final_buf,
            (half)1537, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vshl, final_buf, final_buf, (uint16_t)7, (uint8_t)1, (uint16_t)1,
            (uint16_t)1, (uint16_t)8, (uint16_t)8);
  INTRINSIC(pipe_barrier, PIPE_V);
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
  if (page < 0) {
    INTRINSIC(set_mask_norm);
    INTRINSIC(set_vector_mask, 0, 255);
    INTRINSIC(vector_dup, (__ubuf__ int16_t *)bias, (int16_t)0x000f, (uint8_t)1,
              (uint16_t)1, 1, (uint8_t)8, 0);
    INTRINSIC(pipe_barrier, PIPE_V);
    INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
    INTRINSIC(vreducev2, temp, scales, bias, (uint8_t)(rows / 8), (uint16_t)1,
              (uint8_t)0, (uint16_t)8, (uint16_t)0);
    INTRINSIC(pipe_barrier, PIPE_V);
    packed = (__ubuf__ uint8_t *)temp;
  }
  INTRINSIC(set_mask_count);
  INTRINSIC(set_vector_mask, 0, rows * 8);
  INTRINSIC(vconv_u82f16, (__ubuf__ half *)scales, packed,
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

  if (rows == 64 && valid_rows > 32) {
    // 2x32-row Stage 2 with dual-work bank-staggering (+256/+512 B) AND
    // overlapped MTE3(rows 0..31) || PIPE_V(rows 32..valid_rows-1).
    // scales [65536..67584) is dead after vconv_bf162f32; reuse [65536..115200):
    //   bias_f32 [65536..81920)  (+0 mod 1024)
    //   work0    [82176..98560)  (+256 mod 1024)
    //   work1    [98816..115200) (+512 mod 1024) <= 116736 B.
    auto base_u8 = (__ubuf__ uint8_t *)final_buf;
    auto bias_f32 = (__ubuf__ float *)(base_u8 + 65536);
    auto work0 = (__ubuf__ float *)(base_u8 + 82176);
    auto work1 = (__ubuf__ float *)(base_u8 + 98816);
    // Note: work == temp == base_u8 + 83968 overlaps work0 [82176..98560),
    // but vbrcb only reads work [83968..86016) (2048 B) into bias_f32 [65536..81920)
    // which is strictly disjoint! After vbrcb completes, work is dead.
    INTRINSIC(set_mask_norm);
    INTRINSIC(set_vector_mask, 0, (uint64_t)-1);
    INTRINSIC(vbrcb, (__ubuf__ uint32_t *)bias_f32, (__ubuf__ uint32_t *)work,
              1, 8, (uint8_t)valid_rows);
    INTRINSIC(pipe_barrier, PIPE_V);

    // First half: rows 0..31
    scale_and_bf16_dual_work(final_buf, bias_f32, work0, work1, (uint8_t)32);
    const uint32_t inv_lo = (uint32_t)(invalid_mask & 0xFFFFFFFFULL);
    if (inv_lo != 0U) {
      INTRINSIC(pipe_barrier, PIPE_V);
      INTRINSIC(set_mask_count);
      INTRINSIC(set_vector_mask, 0, 512);
      for (int64_t i = 0; i < 32; ++i) {
        if ((inv_lo & (1U << i)) != 0U) {
          INTRINSIC(vector_dup, (__ubuf__ half *)(final_buf + i * 512), (half)0,
                    (uint8_t)1, (uint16_t)1, 1, (uint8_t)8, 0);
        }
      }
      INTRINSIC(set_mask_norm);
      INTRINSIC(set_vector_mask, 0, (uint64_t)-1);
    }
    INTRINSIC(set_flag, PIPE_V, PIPE_MTE3, EVENT_ID6);
    INTRINSIC(wait_flag, PIPE_V, PIPE_MTE3, EVENT_ID6);
    INTRINSIC(copy_ubuf_to_gm_align_b8, dst_gm, (__ubuf__ uint8_t *)final_buf,
              0, 1, (uint32_t)(32 * 512 * 2), 0, 0, 0, 0);

    // Second half: rows 32..valid_rows-1 (overlaps MTE3 of rows 0..31!)
    const uint8_t rep_hi = (uint8_t)(valid_rows - 32);
    scale_and_bf16_dual_work(final_buf + 32 * 512, bias_f32 + 32 * 64,
                             work0, work1, rep_hi);
    const uint32_t inv_hi = (uint32_t)(invalid_mask >> 32);
    if (inv_hi != 0U) {
      INTRINSIC(pipe_barrier, PIPE_V);
      INTRINSIC(set_mask_count);
      INTRINSIC(set_vector_mask, 0, 512);
      for (int64_t i = 0; i < 32; ++i) {
        if ((inv_hi & (1U << i)) != 0U) {
          INTRINSIC(vector_dup, (__ubuf__ half *)(final_buf + (32 + i) * 512),
                    (half)0, (uint8_t)1, (uint16_t)1, 1, (uint8_t)8, 0);
        }
      }
    }
    INTRINSIC(set_mask_norm);
    INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
    INTRINSIC(set_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
    INTRINSIC(wait_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
    INTRINSIC(copy_ubuf_to_gm_align_b8, dst_gm + 32 * 512 * 2,
              (__ubuf__ uint8_t *)(final_buf + 32 * 512), 0, 1,
              (uint32_t)(32 * 512 * 2), 0, 0, 0, 0);
  } else {
    INTRINSIC(set_mask_norm);
    if (valid_rows > 0) {
      INTRINSIC(set_vector_mask, 0, (uint64_t)-1);
      if (rows == 64) {
        auto base_u8 = (__ubuf__ uint8_t *)final_buf;
        auto bias_f32 = (__ubuf__ float *)(base_u8 + 65536);
        auto work0 = (__ubuf__ float *)(base_u8 + 82176);
        auto work1 = (__ubuf__ float *)(base_u8 + 98816);
        INTRINSIC(vbrcb, (__ubuf__ uint32_t *)bias_f32, (__ubuf__ uint32_t *)work,
                  1, 8, (uint8_t)valid_rows);
        INTRINSIC(pipe_barrier, PIPE_V);
        scale_and_bf16_dual_work(final_buf, bias_f32, work0, work1,
                                 (uint8_t)valid_rows);
      } else if (rows == 32 && scratch_bytes >= 74240) {
        // Single-pass 32-row bank-staggered dual-work inside the 116,736 B scratch:
        //   final_buf [0..32768)
        //   bias_f32  [32768..40960) (+0 mod 1024; strictly below work [41984..43008))
        //   work0     [41216..57600) (+256 mod 1024)
        //   work1     [57856..74240) (+512 mod 1024) <= 116736 B.
        auto base_u8 = (__ubuf__ uint8_t *)final_buf;
        auto bias_f32 = (__ubuf__ float *)(base_u8 + 32768);
        auto work0 = (__ubuf__ float *)(base_u8 + 41216);
        auto work1 = (__ubuf__ float *)(base_u8 + 57856);
        INTRINSIC(vbrcb, (__ubuf__ uint32_t *)bias_f32, (__ubuf__ uint32_t *)work,
                  1, 8, (uint8_t)valid_rows);
        INTRINSIC(pipe_barrier, PIPE_V);
        scale_and_bf16_dual_work(final_buf, bias_f32, work0, work1,
                                 (uint8_t)valid_rows);
      } else {
        INTRINSIC(vbrcb, (__ubuf__ uint32_t *)bias, (__ubuf__ uint32_t *)work,
                  1, 8, (uint8_t)valid_rows);
        INTRINSIC(pipe_barrier, PIPE_V);
        const auto repeat = (uint8_t)valid_rows;
#pragma unroll
        for (int64_t group = 0; group < 3; ++group) {
          auto target = final_buf + group * 64;
          INTRINSIC(vconv_f162f32, work, (__ubuf__ half *)target,
                    (uint8_t)(2 * repeat), 1, 1, 8, 16);
          INTRINSIC(pipe_barrier, PIPE_V);
          INTRINSIC(vmul, work, work, (__ubuf__ float *)bias + group * 8, repeat,
                    1, 1, 0, 16, 16, 8);
          INTRINSIC(vmul, work + 64, work + 64,
                    (__ubuf__ float *)bias + (group + 4) * 8, repeat, 1, 1, 0,
                    16, 16, 8);
          INTRINSIC(pipe_barrier, PIPE_V);
          INTRINSIC(vconv_f322bf16r, (__ubuf__ bfloat16_t *)target, work,
                    (uint8_t)(2 * repeat), 1, 1, 16, 8);
          INTRINSIC(pipe_barrier, PIPE_V);
        }
        auto target = final_buf + 3 * 64;
        INTRINSIC(vconv_f162f32, work, (__ubuf__ half *)target, repeat, 1, 1, 8, 32);
        INTRINSIC(pipe_barrier, PIPE_V);
        INTRINSIC(vmul, work, work, (__ubuf__ float *)bias + 3 * 8, repeat, 1, 1,
                  0, 8, 8, 8);
        INTRINSIC(pipe_barrier, PIPE_V);
        INTRINSIC(vconv_f322bf16r, (__ubuf__ bfloat16_t *)target, work, repeat, 1,
                  1, 32, 8);
      }
      INTRINSIC(pipe_barrier, PIPE_V);
    }
    if (use_reg_inv_mask && invalid_mask != 0ULL) {
      INTRINSIC(set_mask_count);
      INTRINSIC(set_vector_mask, 0, 512);
      for (int64_t i = 0; i < rows; ++i) {
        if ((invalid_mask & (1ULL << i)) != 0ULL) {
          INTRINSIC(vector_dup, (__ubuf__ half *)(final_buf + i * 512), (half)0,
                    (uint8_t)1, (uint16_t)1, 1, (uint8_t)8, 0);
        }
      }
    }
    INTRINSIC(set_mask_norm);
    INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
    INTRINSIC(set_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
    INTRINSIC(wait_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
    INTRINSIC(copy_ubuf_to_gm_align_b8, dst_gm, (__ubuf__ uint8_t *)final_buf,
              0, 1, (uint32_t)(rows * 512 * 2), 0, 0, 0, 0);
  }

  INTRINSIC(set_flag, PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_S, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_S, EVENT_ID5);
}
