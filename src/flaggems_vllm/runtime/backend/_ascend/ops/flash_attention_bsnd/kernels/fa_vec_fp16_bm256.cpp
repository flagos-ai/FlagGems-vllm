// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Custom AscendC Vector (dav-c220-vec) persistent BM=256 (2x128 Q-tiles)
// FlashAttention primitive (cann_fp16_bm256: zero-conversion VM=32 FP16
// Softmax, FP32 O accumulation, BF16 BSND store, optional FP32 LSE).

#include "Utils.h"

namespace {

constexpr uint64_t FULL_MASK_64 = 0xffffffffffffffffULL;
constexpr uint32_t NEG_INF_F32_BITS = 0xff800000U;

__aiv__ __attribute__((always_inline)) void
sync_wait_scores_ready(int32_t slot) {
  if (slot == 0) {
    wait_flag_dev(0);
  } else if (slot == 1) {
    wait_flag_dev(1);
  } else {
    wait_flag_dev(2);
  }
}

__aiv__ __attribute__((always_inline)) void
sync_set_probs_ready(int32_t slot) {
  if (slot == 0) {
    ffts_cross_core_sync(PIPE_MTE3, 0x321);
  } else if (slot == 1) {
    ffts_cross_core_sync(PIPE_MTE3, 0x421);
  } else {
    ffts_cross_core_sync(PIPE_MTE3, 0x521);
  }
}

__aiv__ __attribute__((always_inline)) void
sync_wait_pv_ready(int32_t slot) {
  if (slot == 0) {
    wait_flag_dev(6);
  } else if (slot == 1) {
    wait_flag_dev(7);
  } else {
    wait_flag_dev(8);
  }
}

__aiv__ __attribute__((always_inline)) void
finalize_half(__ubuf__ float *acc_ub, __ubuf__ float *m_all, __ubuf__ float *l_all,
              __ubuf__ float *inv_l_ub, __ubuf__ float *lse_ub, __ubuf__ float *alpha_brc,
              __ubuf__ bfloat16_t *out_bf16, __gm__ bfloat16_t *out_gm,
              __gm__ float *lse_gm, int32_t out_row_stride_elems, int32_t valid_q_rows,
              int32_t has_sink, float sink_val,
              int32_t is_causal, int32_t half_q_start, int32_t diag_shift,
              int32_t write_lse) {
  constexpr int32_t ROWS = 64;
  constexpr int32_t D = 128;
  if (valid_q_rows <= 0) {
    return;
  }
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  for (int32_t r = 0; r < ROWS; ++r) {
    float lv = l_all[r];
    bool empty_row = (is_causal != 0) && ((half_q_start + r + diag_shift) < 0);
    inv_l_ub[r] = (!empty_row && lv > 0.0f) ? (1.0f / lv) : 0.0f;
    if (write_lse != 0) {
      lse_ub[r] = (!empty_row && lv > 0.0f) ? lv : 1.0f;
    }
  }
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

  set_mask_norm();
  set_vector_mask(0, FULL_MASK_64);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(alpha_brc),
        reinterpret_cast<__ubuf__ uint32_t *>(inv_l_ub), 1, 8, ROWS / 8);
  pipe_barrier(PIPE_V);
  vmul(acc_ub, acc_ub, alpha_brc, ROWS, 1, 1, 0, 16, 16, 1);
  vmul(acc_ub + 64, acc_ub + 64, alpha_brc, ROWS, 1, 1, 0, 16, 16, 1);
  pipe_barrier(PIPE_V);

  if (write_lse != 0) {
    vln(lse_ub, lse_ub, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(lse_ub, m_all, lse_ub, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (is_causal != 0) {
      set_flag(PIPE_V, PIPE_S, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
      __ubuf__ uint32_t *lse_u32 = reinterpret_cast<__ubuf__ uint32_t *>(lse_ub);
      for (int32_t r = 0; r < valid_q_rows; ++r) {
        bool empty_row = ((half_q_start + r + diag_shift) < 0);
        if (empty_row) {
          if (has_sink != 0) {
            lse_ub[r] = sink_val;
          } else {
            lse_u32[r] = NEG_INF_F32_BITS;
          }
        }
      }
      set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    }
  }

  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  vconv_f322bf16r(out_bf16, acc_ub, (ROWS * D) / 64, 1, 1, 4, 8);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

  for (int32_t r = 0; r < valid_q_rows; ++r) {
    copy_ubuf_to_gm_align_b16(
        out_gm + static_cast<int64_t>(r) * out_row_stride_elems,
        out_bf16 + r * D,
        0, 1, D * 2, 0, 0, 0, 0);
  }
  if (write_lse != 0) {
    copy_ubuf_to_gm_align_b32(
        lse_gm, lse_ub, 0, 1, static_cast<uint32_t>(valid_q_rows) * 4U, 0, 0, 0, 0);
  }
  set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

} // namespace

extern "C" {

__aiv__ __attribute__((always_inline)) void
_mlir_ciface_fa_bsnd_vec_fp16_bm256_bf16(
    int64_t sc_sub_base_addr,
    int64_t p_sub_base_addr,
    int64_t pv_sub_base_addr,
    int64_t out_a_sub_addr,
    int64_t out_b_sub_addr,
    int64_t lse_a_sub_addr,
    int64_t lse_b_sub_addr,
    int32_t out_row_stride_elems,
    int32_t skv,
    int32_t tile_num_st,
    int32_t valid_qa_rows,
    int32_t valid_qb_rows,
    int32_t has_sink,
    float sink_val,
    int32_t is_causal,
    int32_t qa_row_start_sub,
    int32_t qb_row_start_sub,
    int32_t diag_shift,
    int32_t write_lse,
    memref_t<__ubuf__ float, 1> *ub_mr) {
  constexpr int32_t VM = 32;
  constexpr int32_t COLS = 512;
  constexpr int32_t TILE_COLS = 128;
  constexpr int32_t TILE_ELEMS = VM * TILE_COLS;
  constexpr uint32_t TILE_BYTES = TILE_ELEMS * 2;
  constexpr int32_t ROWS = 64;
  constexpr int32_t D = 128;
  constexpr int32_t CHUNK_ELEMS = VM * COLS;
  constexpr int32_t REPEATS_F16 = CHUNK_ELEMS / 128;
  constexpr uint32_t PV_BYTES    = ROWS * D * 4;

  constexpr int64_t GM_TILE_BYTES = 128LL * 128 * 2;
  constexpr int64_t SC_HALF_BYTES = 4LL * GM_TILE_BYTES;
  constexpr int64_t SC_SLOT_BYTES = 2LL * SC_HALF_BYTES;
  constexpr int64_t P_HALF_BYTES  = 4LL * GM_TILE_BYTES;
  constexpr int64_t P_SLOT_BYTES  = 2LL * P_HALF_BYTES;
  constexpr int64_t PV_HALF_BYTES = 128LL * 128 * 4;
  constexpr int64_t PV_SLOT_BYTES = 2LL * PV_HALF_BYTES;

  __ubuf__ float *ub = ub_mr->aligned + ub_mr->offset;
  __ubuf__ float *acc_a = ub;
  __ubuf__ float *acc_b = ub + 8192;
  __ubuf__ half *buf_h[2] = {
      reinterpret_cast<__ubuf__ half *>(ub + 16384),
      reinterpret_cast<__ubuf__ half *>(ub + 24576),
  };
  __ubuf__ float *pv_a_ub   = ub + 16384;
  __ubuf__ float *pv_b_ub   = ub + 24576;
  __ubuf__ half  *t0_h      = reinterpret_cast<__ubuf__ half *>(ub + 32768);
  __ubuf__ half  *t1_h      = reinterpret_cast<__ubuf__ half *>(ub + 36864);
  __ubuf__ float *state     = ub + 38912;
  __ubuf__ float *alpha_brc = ub + 39552;
  __ubuf__ float *brc_f32   = ub + 40064;
  __ubuf__ half  *brc_h     = reinterpret_cast<__ubuf__ half *>(ub + 40576);
  __ubuf__ float *row_red   = ub + 40832;
  __ubuf__ float *new_m     = ub + 40896;
  __ubuf__ half  *red_h     = reinterpret_cast<__ubuf__ half *>(ub + 40960);
  __ubuf__ float *inv_l_ub  = ub + 41024;

  __ubuf__ float *m_all = state;
  __ubuf__ float *l_all = state + 128;

  if (has_sink != 0) {
    for (int32_t r = 0; r < 128; ++r) {
      m_all[r] = sink_val;
      l_all[r] = 1.0f;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  }

  const int32_t num_st = tile_num_st;
  if (num_st <= 0) {
    __ubuf__ bfloat16_t *out_bf16 = reinterpret_cast<__ubuf__ bfloat16_t *>(buf_h[0]);
    if (valid_qa_rows > 0 || valid_qb_rows > 0) {
      __ubuf__ uint32_t *z = reinterpret_cast<__ubuf__ uint32_t *>(out_bf16);
      for (int32_t i = 0; i < (ROWS * D) / 2; ++i) {
        z[i] = 0U;
      }
      if (write_lse != 0) {
        __ubuf__ uint32_t *lse_u32 = reinterpret_cast<__ubuf__ uint32_t *>(new_m);
        for (int32_t r = 0; r < ROWS; ++r) {
          if (has_sink != 0) {
            new_m[r] = sink_val;
          } else {
            lse_u32[r] = NEG_INF_F32_BITS;
          }
        }
      }
      set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
      __gm__ bfloat16_t *out_a_gm = reinterpret_cast<__gm__ bfloat16_t *>(out_a_sub_addr);
      for (int32_t r = 0; r < valid_qa_rows; ++r) {
        copy_ubuf_to_gm_align_b16(
            out_a_gm + static_cast<int64_t>(r) * out_row_stride_elems,
            out_bf16 + r * D, 0, 1, D * 2, 0, 0, 0, 0);
      }
      __gm__ bfloat16_t *out_b_gm = reinterpret_cast<__gm__ bfloat16_t *>(out_b_sub_addr);
      for (int32_t r = 0; r < valid_qb_rows; ++r) {
        copy_ubuf_to_gm_align_b16(
            out_b_gm + static_cast<int64_t>(r) * out_row_stride_elems,
            out_bf16 + r * D, 0, 1, D * 2, 0, 0, 0, 0);
      }
      if (write_lse != 0) {
        if (valid_qa_rows > 0) {
          copy_ubuf_to_gm_align_b32(
              reinterpret_cast<__gm__ float *>(lse_a_sub_addr), new_m,
              0, 1, static_cast<uint32_t>(valid_qa_rows) * 4U, 0, 0, 0, 0);
        }
        if (valid_qb_rows > 0) {
          copy_ubuf_to_gm_align_b32(
              reinterpret_cast<__gm__ float *>(lse_b_sub_addr), new_m,
              0, 1, static_cast<uint32_t>(valid_qb_rows) * 4U, 0, 0, 0, 0);
        }
      }
      set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
      wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    return;
  }

  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

  const int32_t total_steps = num_st + 2;

  for (int32_t step = 0; step < total_steps; ++step) {
    if (step < num_st) {
      const int32_t slot = step % 3;
      const int32_t rem = skv - step * 512;
      const int32_t valid_cols = (rem < 512) ? rem : 512;
      const bool first_no_sink = (step == 0 && has_sink == 0);

      const int64_t sc_slot_base = sc_sub_base_addr + static_cast<int64_t>(slot) * SC_SLOT_BYTES;
      const int64_t p_slot_base  = p_sub_base_addr  + static_cast<int64_t>(slot) * P_SLOT_BYTES;

      const int64_t sc_chunk_bases[4] = {
          sc_slot_base,
          sc_slot_base + TILE_BYTES,
          sc_slot_base + SC_HALF_BYTES,
          sc_slot_base + SC_HALF_BYTES + TILE_BYTES,
      };
      const int64_t p_chunk_bases[4] = {
          p_slot_base,
          p_slot_base + TILE_BYTES,
          p_slot_base + P_HALF_BYTES,
          p_slot_base + P_HALF_BYTES + TILE_BYTES,
      };

      sync_wait_scores_ready(slot);

      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
      #pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        copy_gm_to_ubuf_align_b16(
            buf_h[0] + j * TILE_ELEMS,
            reinterpret_cast<__gm__ half *>(sc_chunk_bases[0] + static_cast<int64_t>(j) * GM_TILE_BYTES),
            0, 1, TILE_BYTES, 0, 0, 0, 0);
      }
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      for (int32_t c = 0; c < 4; ++c) {
        const int32_t cur = c & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t row_off = c * VM;

        if (c + 1 < 4) {
          if (nxt == 0) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              copy_gm_to_ubuf_align_b16(
                  buf_h[0] + j * TILE_ELEMS,
                  reinterpret_cast<__gm__ half *>(sc_chunk_bases[c + 1] + static_cast<int64_t>(j) * GM_TILE_BYTES),
                  0, 1, TILE_BYTES, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          } else {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              copy_gm_to_ubuf_align_b16(
                  buf_h[1] + j * TILE_ELEMS,
                  reinterpret_cast<__gm__ half *>(sc_chunk_bases[c + 1] + static_cast<int64_t>(j) * GM_TILE_BYTES),
                  0, 1, TILE_BYTES, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
          }
        }

        if (cur == 0) {
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        __ubuf__ half  *sc        = buf_h[cur];
        __ubuf__ float *m_ptr     = state + row_off;
        __ubuf__ float *l_ptr     = state + 128 + row_off;
        __ubuf__ float *alpha_ptr = state + (2 + slot) * 128 + row_off;

        const int32_t step_kv_start = step * COLS;
        const int32_t chunk_q_start = (c < 2) ? (qa_row_start_sub + c * VM) : (qb_row_start_sub + (c - 2) * VM);
        const bool need_causal = (is_causal != 0) && (step_kv_start + COLS > chunk_q_start + diag_shift + 1);
        if (valid_cols < COLS || need_causal) {
          set_flag(PIPE_V, PIPE_S, EVENT_ID0);
          wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
          const half neg_big = static_cast<half>(-60000.0f);
          for (int32_t r = 0; r < VM; ++r) {
            int32_t row_lim = valid_cols;
            if (is_causal != 0) {
              int32_t c_lim = (chunk_q_start + r) + diag_shift + 1 - step_kv_start;
              if (c_lim < 0) c_lim = 0;
              if (c_lim < row_lim) row_lim = c_lim;
            }
            if (row_lim < COLS) {
              for (int32_t j = 0; j < 4; ++j) {
                int32_t tile_valid = row_lim - j * TILE_COLS;
                if (tile_valid < 0) tile_valid = 0;
                if (tile_valid < TILE_COLS) {
                  __ubuf__ half *rowp = sc + j * TILE_ELEMS + r * TILE_COLS;
                  for (int32_t col = tile_valid; col < TILE_COLS; ++col) {
                    rowp[col] = neg_big;
                  }
                }
              }
            }
          }
          set_flag(PIPE_S, PIPE_V, EVENT_ID0);
          wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }

        set_mask_norm();
        set_vector_mask(FULL_MASK_64, FULL_MASK_64);
        vmax(t0_h, sc + 0 * TILE_ELEMS, sc + 1 * TILE_ELEMS, VM, 1, 1, 1, 8, 8, 8);
        vmax(t1_h, sc + 2 * TILE_ELEMS, sc + 3 * TILE_ELEMS, VM, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(t1_h, t0_h, t1_h, VM, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmax(red_h, t1_h, VM, 1, 1, 8, ONLY_VALUE);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0, VM);
        vconv_f162f32(row_red, red_h, 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        if (first_no_sink) {
          vmuls(m_ptr, row_red, 1.0f, 1, 1, 1, 8, 8);
          set_mask_norm();
          set_vector_mask(0, FULL_MASK_64);
          vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brc_f32),
                reinterpret_cast<__ubuf__ uint32_t *>(row_red), 2, 16, VM / 8);
          vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brc_f32 + 8),
                reinterpret_cast<__ubuf__ uint32_t *>(row_red), 2, 16, VM / 8);
          pipe_barrier(PIPE_V);
        } else {
          vmax(new_m, m_ptr, row_red, 1, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);
          vsub(alpha_ptr, m_ptr, new_m, 1, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);
          vexp(alpha_ptr, alpha_ptr, 1, 1, 1, 8, 8);
          vmuls(m_ptr, new_m, 1.0f, 1, 1, 1, 8, 8);
          set_mask_norm();
          set_vector_mask(0, FULL_MASK_64);
          vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brc_f32),
                reinterpret_cast<__ubuf__ uint32_t *>(new_m), 2, 16, VM / 8);
          vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brc_f32 + 8),
                reinterpret_cast<__ubuf__ uint32_t *>(new_m), 2, 16, VM / 8);
          pipe_barrier(PIPE_V);
        }
        vconv_f322f16(brc_h, brc_f32, 8, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(FULL_MASK_64, FULL_MASK_64);
        #pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          vsub(sc + j * TILE_ELEMS, sc + j * TILE_ELEMS, brc_h, VM, 1, 1, 0, 8, 8, 1);
        }
        pipe_barrier(PIPE_V);

        vexp(sc, sc, REPEATS_F16, 1, 1, 8, 8);
        if (cur == 0) {
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        } else {
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        }
        pipe_barrier(PIPE_V);

        if (cur == 0) {
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
          #pragma unroll
          for (int32_t j = 0; j < 4; ++j) {
            copy_ubuf_to_gm_align_b16(
                reinterpret_cast<__gm__ half *>(p_chunk_bases[c] + static_cast<int64_t>(j) * GM_TILE_BYTES),
                sc + j * TILE_ELEMS,
                0, 1, TILE_BYTES, 0, 0, 0, 0);
          }
          set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        } else {
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
          #pragma unroll
          for (int32_t j = 0; j < 4; ++j) {
            copy_ubuf_to_gm_align_b16(
                reinterpret_cast<__gm__ half *>(p_chunk_bases[c] + static_cast<int64_t>(j) * GM_TILE_BYTES),
                sc + j * TILE_ELEMS,
                0, 1, TILE_BYTES, 0, 0, 0, 0);
          }
          if (c == 3) {
            sync_set_probs_ready(slot);
          }
          set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        }

        vadd(t0_h, sc + 0 * TILE_ELEMS, sc + 1 * TILE_ELEMS, VM, 1, 1, 1, 8, 8, 8);
        vadd(t1_h, sc + 2 * TILE_ELEMS, sc + 3 * TILE_ELEMS, VM, 1, 1, 1, 8, 8, 8);
        if (cur == 0) {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        } else {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        }
        if (!first_no_sink) {
          set_mask_count();
          set_vector_mask(0, VM);
          vmul(l_ptr, l_ptr, alpha_ptr, 1, 1, 1, 1, 8, 8, 8);
          set_mask_norm();
          set_vector_mask(FULL_MASK_64, FULL_MASK_64);
        }
        pipe_barrier(PIPE_V);
        vadd(t1_h, t0_h, t1_h, VM, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcadd(red_h, t1_h, VM, 1, 1, 8, false);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0, VM);
        vconv_f162f32(row_red, red_h, 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        if (first_no_sink) {
          vmuls(l_ptr, row_red, 1.0f, 1, 1, 1, 8, 8);
        } else {
          vadd(l_ptr, l_ptr, row_red, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
      }
    }

    if (step >= 2) {
      const int32_t pv_st = step - 2;
      const int32_t prevslot = pv_st % 3;
      const int64_t pv_slot_base = pv_sub_base_addr + static_cast<int64_t>(prevslot) * PV_SLOT_BYTES;
      __gm__ float *pv_a_gm = reinterpret_cast<__gm__ float *>(pv_slot_base);
      __gm__ float *pv_b_gm = reinterpret_cast<__gm__ float *>(pv_slot_base + PV_HALF_BYTES);

      sync_wait_pv_ready(prevslot);

      if (pv_st == 0) {
        copy_gm_to_ubuf_align_b32(acc_a, pv_a_gm, 0, 1, PV_BYTES, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(acc_b, pv_b_gm, 0, 1, PV_BYTES, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      } else {
        __ubuf__ float *alpha_a = state + (2 + prevslot) * 128;
        __ubuf__ float *alpha_b = state + (2 + prevslot) * 128 + 64;

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf_align_b32(pv_a_ub, pv_a_gm, 0, 1, PV_BYTES, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        copy_gm_to_ubuf_align_b32(pv_b_ub, pv_b_gm, 0, 1, PV_BYTES, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

        set_mask_norm();
        set_vector_mask(0, FULL_MASK_64);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(alpha_brc),
              reinterpret_cast<__ubuf__ uint32_t *>(alpha_a), 1, 8, ROWS / 8);
        pipe_barrier(PIPE_V);
        vmul(acc_a, acc_a, alpha_brc, ROWS, 1, 1, 0, 16, 16, 1);
        vmul(acc_a + 64, acc_a + 64, alpha_brc, ROWS, 1, 1, 0, 16, 16, 1);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vadd(acc_a, acc_a, pv_a_ub, (ROWS * D) / 64, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(alpha_brc),
              reinterpret_cast<__ubuf__ uint32_t *>(alpha_b), 1, 8, ROWS / 8);
        pipe_barrier(PIPE_V);
        vmul(acc_b, acc_b, alpha_brc, ROWS, 1, 1, 0, 16, 16, 1);
        vmul(acc_b + 64, acc_b + 64, alpha_brc, ROWS, 1, 1, 0, 16, 16, 1);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vadd(acc_b, acc_b, pv_b_ub, (ROWS * D) / 64, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        pipe_barrier(PIPE_V);
      }
    }
  }

  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

  __ubuf__ bfloat16_t *out_bf16 = reinterpret_cast<__ubuf__ bfloat16_t *>(buf_h[0]);
  finalize_half(
      acc_a, m_all, l_all, inv_l_ub, new_m, alpha_brc, out_bf16,
      reinterpret_cast<__gm__ bfloat16_t *>(out_a_sub_addr),
      reinterpret_cast<__gm__ float *>(lse_a_sub_addr),
      out_row_stride_elems, valid_qa_rows,
      has_sink, sink_val, is_causal, qa_row_start_sub, diag_shift, write_lse);
  finalize_half(
      acc_b, m_all + 64, l_all + 64, inv_l_ub, new_m, alpha_brc, out_bf16,
      reinterpret_cast<__gm__ bfloat16_t *>(out_b_sub_addr),
      reinterpret_cast<__gm__ float *>(lse_b_sub_addr),
      out_row_stride_elems, valid_qb_rows,
      has_sink, sink_val, is_causal, qb_row_start_sub, diag_shift, write_lse);
}

} // extern "C"
