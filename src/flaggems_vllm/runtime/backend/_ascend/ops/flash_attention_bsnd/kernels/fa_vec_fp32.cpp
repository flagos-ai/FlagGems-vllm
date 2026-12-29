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
// Custom AscendC Vector (dav-c220-vec) persistent Q-tile FlashAttention
// primitive (cann_fp32: full FP32 SCORES/Softmax, BF16 PROBS/OUT, optional LSE).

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

} // namespace

extern "C" {

__aiv__ __attribute__((always_inline)) void
_mlir_ciface_fa_bsnd_vec_fp32_bf16(
    int64_t sc_sub_base_addr,
    int64_t p_sub_base_addr,
    int64_t pv_sub_base_addr,
    int64_t out_sub_addr,
    int64_t lse_sub_addr,
    int32_t out_row_stride_elems,
    int32_t skv,
    int32_t tile_num_st,
    int32_t valid_q_rows,
    int32_t has_sink,
    float sink_val,
    int32_t is_causal,
    int32_t q_row_start_sub,
    int32_t diag_shift,
    int32_t write_lse,
    memref_t<__ubuf__ float, 1> *ub_mr) {
  constexpr int32_t VM = 16;
  constexpr int32_t COLS = 512;
  constexpr int32_t ROWS = 64;
  constexpr int32_t D = 128;
  constexpr int32_t CHUNK_ELEMS = VM * COLS;
  constexpr int32_t REPEATS_ALL = CHUNK_ELEMS / 64;
  constexpr uint32_t SCORE_BYTES = CHUNK_ELEMS * 4;
  constexpr uint32_t PROB_BYTES  = CHUNK_ELEMS * 2;
  constexpr uint32_t PV_BYTES    = ROWS * D * 4;

  constexpr int64_t SC_SLOT_BYTES = 128LL * 512 * 4;
  constexpr int64_t P_SLOT_BYTES  = 128LL * 512 * 2;
  constexpr int64_t PV_SLOT_BYTES = 128LL * 128 * 4;

  __ubuf__ float *ub = ub_mr->aligned + ub_mr->offset;
  __ubuf__ float *acc_ub = ub;
  __ubuf__ float *score_buf[2] = {ub + 8192, ub + 16384};
  __ubuf__ bfloat16_t *prob_buf[2] = {
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub + 24576),
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub + 28672),
  };
  __ubuf__ float *pv_ub     = ub + 32768;
  __ubuf__ float *state     = ub + 40960;
  __ubuf__ float *alpha_brc = ub + 41280;
  __ubuf__ float *tmp       = ub + 41792;
  __ubuf__ float *tmp0      = tmp;
  __ubuf__ float *tmp1      = tmp + 1024;
  __ubuf__ float *row_red   = tmp + 1152;
  __ubuf__ float *new_m     = tmp + 1216;
  __ubuf__ float *inv_l_ub  = tmp + 1280;

  __ubuf__ float *m_all = state;
  __ubuf__ float *l_all = state + 64;

  if (has_sink != 0) {
    for (int32_t r = 0; r < ROWS; ++r) {
      m_all[r] = sink_val;
      l_all[r] = 1.0f;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  }

  const int32_t num_st = tile_num_st;
  if (num_st <= 0) {
    if (valid_q_rows > 0) {
      __ubuf__ bfloat16_t *out_bf16 = prob_buf[0];
      __ubuf__ uint32_t *z = reinterpret_cast<__ubuf__ uint32_t *>(out_bf16);
      for (int32_t i = 0; i < (ROWS * D) / 2; ++i) {
        z[i] = 0U;
      }
      if (write_lse != 0) {
        __ubuf__ uint32_t *lse_u32 = reinterpret_cast<__ubuf__ uint32_t *>(new_m);
        for (int32_t r = 0; r < valid_q_rows; ++r) {
          if (has_sink != 0) {
            new_m[r] = sink_val;
          } else {
            lse_u32[r] = NEG_INF_F32_BITS;
          }
        }
      }
      set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
      __gm__ bfloat16_t *out_gm = reinterpret_cast<__gm__ bfloat16_t *>(out_sub_addr);
      for (int32_t r = 0; r < valid_q_rows; ++r) {
        copy_ubuf_to_gm_align_b16(
            out_gm + static_cast<int64_t>(r) * out_row_stride_elems,
            out_bf16 + r * D, 0, 1, D * 2, 0, 0, 0, 0);
      }
      if (write_lse != 0) {
        __gm__ float *lse_gm = reinterpret_cast<__gm__ float *>(lse_sub_addr);
        copy_ubuf_to_gm_align_b32(
            lse_gm, new_m, 0, 1, static_cast<uint32_t>(valid_q_rows) * 4U, 0, 0, 0, 0);
      }
      set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
      wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    return;
  }

  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

  const int32_t total_steps = num_st + 2;

  for (int32_t step = 0; step < total_steps; ++step) {
    if (step < num_st) {
      const int32_t slot = step % 3;
      const int32_t rem = skv - step * 512;
      const int32_t valid_cols = (rem < 512) ? rem : 512;
      const bool first_no_sink = (step == 0 && has_sink == 0);

      __gm__ float *scores_gm = reinterpret_cast<__gm__ float *>(
          sc_sub_base_addr + static_cast<int64_t>(slot) * SC_SLOT_BYTES);
      __gm__ bfloat16_t *probs_gm = reinterpret_cast<__gm__ bfloat16_t *>(
          p_sub_base_addr + static_cast<int64_t>(slot) * P_SLOT_BYTES);

      sync_wait_scores_ready(slot);

      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      copy_gm_to_ubuf_align_b32(score_buf[0], scores_gm, 0, 1, SCORE_BYTES, 0, 0, 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      set_mask_norm();
      set_vector_mask(0, FULL_MASK_64);

      for (int32_t c = 0; c < 4; ++c) {
        const int32_t ping = c & 1;
        const int32_t next_ping = ping ^ 1;
        const int32_t row_off = c * VM;

        if (c + 1 < 4) {
          if (next_ping == 0) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf_align_b32(score_buf[0], scores_gm + (c + 1) * CHUNK_ELEMS, 0, 1, SCORE_BYTES, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          } else {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            copy_gm_to_ubuf_align_b32(score_buf[1], scores_gm + (c + 1) * CHUNK_ELEMS, 0, 1, SCORE_BYTES, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
          }
        }

        if (ping == 0) {
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        __ubuf__ float *score = score_buf[ping];
        __ubuf__ bfloat16_t *prob = prob_buf[ping];
        __ubuf__ float *m_ptr = state + row_off;
        __ubuf__ float *l_ptr = state + 64 + row_off;
        __ubuf__ float *alpha_ptr = state + (2 + slot) * 64 + row_off;

        const int32_t step_kv_start = step * COLS;
        const int32_t chunk_q_start = q_row_start_sub + row_off;
        const bool need_causal = (is_causal != 0) && (step_kv_start + COLS > chunk_q_start + diag_shift + 1);
        if (valid_cols < COLS || need_causal) {
          set_flag(PIPE_V, PIPE_S, EVENT_ID0);
          wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
          for (int32_t r = 0; r < VM; ++r) {
            int32_t row_lim = valid_cols;
            if (is_causal != 0) {
              int32_t c_lim = (chunk_q_start + r) + diag_shift + 1 - step_kv_start;
              if (c_lim < 0) c_lim = 0;
              if (c_lim < row_lim) row_lim = c_lim;
            }
            if (row_lim < COLS) {
              __ubuf__ float *rowp = score + r * COLS;
              for (int32_t col = row_lim; col < COLS; ++col) {
                rowp[col] = -1e30f;
              }
            }
          }
          set_flag(PIPE_S, PIPE_V, EVENT_ID0);
          wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }

        vcgmax(tmp0, score, REPEATS_ALL, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcgmax(tmp1, tmp0, VM, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcgmax(row_red, tmp1, VM / 8, 1, 1, 8);
        pipe_barrier(PIPE_V);

        if (first_no_sink) {
          set_mask_count();
          set_vector_mask(0, VM);
          vmuls(m_ptr, row_red, 1.0f, 1, 1, 1, 8, 8);
          set_mask_norm();
          set_vector_mask(0, FULL_MASK_64);
          vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(tmp0),
                reinterpret_cast<__ubuf__ uint32_t *>(row_red), 1, 8, VM / 8);
          pipe_barrier(PIPE_V);
        } else {
          set_mask_count();
          set_vector_mask(0, VM);
          vmax(new_m, m_ptr, row_red, 1, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);
          vsub(alpha_ptr, m_ptr, new_m, 1, 1, 1, 1, 8, 8, 8);
          pipe_barrier(PIPE_V);
          vexp(alpha_ptr, alpha_ptr, 1, 1, 1, 8, 8);
          vmuls(m_ptr, new_m, 1.0f, 1, 1, 1, 8, 8);
          set_mask_norm();
          set_vector_mask(0, FULL_MASK_64);
          vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(tmp0),
                reinterpret_cast<__ubuf__ uint32_t *>(new_m), 1, 8, VM / 8);
          pipe_barrier(PIPE_V);
        }

        #pragma unroll
        for (int32_t sub = 0; sub < 8; ++sub) {
          vsub(score + sub * 64, score + sub * 64, tmp0, VM, 1, 1, 0, 64, 64, 1);
        }
        pipe_barrier(PIPE_V);

        vexp(score, score, REPEATS_ALL, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        if (ping == 0) {
          wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        } else {
          wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
        vconv_f322bf16r(prob, score, REPEATS_ALL, 1, 1, 4, 8);
        if (ping == 0) {
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        } else {
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        }

        vcgadd(tmp0, score, REPEATS_ALL, 1, 1, 8);
        if (ping == 0) {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        } else {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        }
        if (!first_no_sink) {
          set_mask_count();
          set_vector_mask(0, VM);
          vmul(l_ptr, l_ptr, alpha_ptr, 1, 1, 1, 1, 8, 8, 8);
          set_mask_norm();
          set_vector_mask(0, FULL_MASK_64);
        }
        pipe_barrier(PIPE_V);
        vcgadd(tmp1, tmp0, VM, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcgadd(row_red, tmp1, VM / 8, 1, 1, 8);
        pipe_barrier(PIPE_V);

        if (ping == 0) {
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        } else {
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        }
        copy_ubuf_to_gm_align_b16(probs_gm + c * CHUNK_ELEMS, prob, 0, 1, PROB_BYTES, 0, 0, 0, 0);
        if (c == 3) {
          sync_set_probs_ready(slot);
        }
        if (ping == 0) {
          set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        } else {
          set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        set_mask_count();
        set_vector_mask(0, VM);
        if (first_no_sink) {
          vmuls(l_ptr, row_red, 1.0f, 1, 1, 1, 8, 8);
        } else {
          vadd(l_ptr, l_ptr, row_red, 1, 1, 1, 1, 8, 8, 8);
        }
        set_mask_norm();
        set_vector_mask(0, FULL_MASK_64);
        pipe_barrier(PIPE_V);
      }
    }

    if (step >= 2) {
      const int32_t pv_st = step - 2;
      const int32_t prevslot = pv_st % 3;
      __gm__ float *pv_gm = reinterpret_cast<__gm__ float *>(
          pv_sub_base_addr + static_cast<int64_t>(prevslot) * PV_SLOT_BYTES);

      sync_wait_pv_ready(prevslot);

      if (pv_st == 0) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        copy_gm_to_ubuf_align_b32(acc_ub, pv_gm, 0, 1, PV_BYTES, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      } else {
        __ubuf__ float *alpha_ptr = state + (2 + prevslot) * 64;
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        copy_gm_to_ubuf_align_b32(pv_ub, pv_gm, 0, 1, PV_BYTES, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        set_mask_norm();
        set_vector_mask(0, FULL_MASK_64);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(alpha_brc),
              reinterpret_cast<__ubuf__ uint32_t *>(alpha_ptr), 1, 8, ROWS / 8);
        pipe_barrier(PIPE_V);
        vmul(acc_ub, acc_ub, alpha_brc, ROWS, 1, 1, 0, 16, 16, 1);
        vmul(acc_ub + 64, acc_ub + 64, alpha_brc, ROWS, 1, 1, 0, 16, 16, 1);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        vadd(acc_ub, acc_ub, pv_ub, (ROWS * D) / 64, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        pipe_barrier(PIPE_V);
      }
    }
  }

  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

  if (valid_q_rows > 0) {
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    for (int32_t r = 0; r < ROWS; ++r) {
      float lv = l_all[r];
      bool empty_row = (is_causal != 0) && ((q_row_start_sub + r + diag_shift) < 0);
      inv_l_ub[r] = (!empty_row && lv > 0.0f) ? (1.0f / lv) : 0.0f;
      if (write_lse != 0) {
        new_m[r] = (!empty_row && lv > 0.0f) ? lv : 1.0f;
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
      vln(new_m, new_m, 1, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      vadd(new_m, m_all, new_m, 1, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      if (is_causal != 0) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        __ubuf__ uint32_t *lse_u32 = reinterpret_cast<__ubuf__ uint32_t *>(new_m);
        for (int32_t r = 0; r < valid_q_rows; ++r) {
          bool empty_row = ((q_row_start_sub + r + diag_shift) < 0);
          if (empty_row) {
            if (has_sink != 0) {
              new_m[r] = sink_val;
            } else {
              lse_u32[r] = NEG_INF_F32_BITS;
            }
          }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
      }
    }

    __ubuf__ bfloat16_t *out_bf16 = prob_buf[0];
    vconv_f322bf16r(out_bf16, acc_ub, (ROWS * D) / 64, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    __gm__ bfloat16_t *out_gm = reinterpret_cast<__gm__ bfloat16_t *>(out_sub_addr);
    for (int32_t r = 0; r < valid_q_rows; ++r) {
      copy_ubuf_to_gm_align_b16(
          out_gm + static_cast<int64_t>(r) * out_row_stride_elems,
          out_bf16 + r * D,
          0, 1, D * 2, 0, 0, 0, 0);
    }
    if (write_lse != 0) {
      __gm__ float *lse_gm = reinterpret_cast<__gm__ float *>(lse_sub_addr);
      copy_ubuf_to_gm_align_b32(
          lse_gm, new_m, 0, 1, static_cast<uint32_t>(valid_q_rows) * 4U, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
  }
}

} // extern "C"
