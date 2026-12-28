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
// Custom AscendC Cube (dav-c220-cube) persistent BM=256 (2x128 Q-tiles)
// FlashAttention primitive (cann_fp16_bm256: shared K/V in 480 KB L1,
// contiguous [4, 128, 128] FP16 SCORES/PROBS, FP16 V, sequential PV_a/PV_b).

#include "Utils.h"

namespace {

constexpr uint64_t L1_Qb_OFF = 0x00000ULL;
constexpr uint64_t L1_K0_OFF = 0x08000ULL;
constexpr uint64_t L1_K1_OFF = 0x10000ULL;
constexpr uint64_t L1_V_OFF  = 0x18000ULL;
constexpr uint64_t L1_Pa_OFF = 0x38000ULL;
constexpr uint64_t L1_Pb_OFF = 0x58000ULL;

constexpr uint64_t L0A_Qa_OFF = 0x00000ULL;
constexpr uint64_t L0A_Qb_OFF = 0x08000ULL;
constexpr uint64_t L0A_Pa_OFF = 0x08000ULL;
constexpr uint64_t L0A_Pb_OFF = 0x0C000ULL;

constexpr uint64_t L0B_0_OFF  = 0x00000ULL;
constexpr uint64_t L0B_1_OFF  = 0x08000ULL;

constexpr uint64_t L0C_0_OFF  = 0x00000ULL;
constexpr uint64_t L0C_1_OFF  = 0x10000ULL;

__aicore__ __attribute__((always_inline)) void
sync_set_scores_ready(int32_t slot) {
  if (slot == 0) {
    ffts_cross_core_sync(PIPE_FIX, 0x021);
  } else if (slot == 1) {
    ffts_cross_core_sync(PIPE_FIX, 0x121);
  } else {
    ffts_cross_core_sync(PIPE_FIX, 0x221);
  }
}

__aicore__ __attribute__((always_inline)) void
sync_wait_probs_ready(int32_t slot) {
  if (slot == 0) {
    wait_flag_dev(3);
  } else if (slot == 1) {
    wait_flag_dev(4);
  } else {
    wait_flag_dev(5);
  }
}

__aicore__ __attribute__((always_inline)) void
sync_set_pv_ready(int32_t slot) {
  if (slot == 0) {
    ffts_cross_core_sync(PIPE_FIX, 0x621);
  } else if (slot == 1) {
    ffts_cross_core_sync(PIPE_FIX, 0x721);
  } else {
    ffts_cross_core_sync(PIPE_FIX, 0x821);
  }
}

template <typename T>
__aicore__ __attribute__((always_inline)) void
nd2nz_b16(__cbuf__ T *dst, __gm__ T *src,
          uint16_t m_rows, uint16_t k_cols, uint16_t src_d_stride) {
  copy_gm_to_cbuf_multi_nd2nz_b16(
      dst, src, 0, 1, m_rows, k_cols, 0, src_d_stride, m_rows, 1, 0);
}

template <typename T>
__aicore__ __attribute__((always_inline)) void
l1_zn_to_l0a_zz(__ca__ T *l0a, __cbuf__ T *l1,
                uint32_t M, uint32_t K, uint32_t M_l1,
                uint32_t m0_blk, uint32_t k0_blk) {
  uint32_t m_blks = M >> 4;
  uint32_t k_blks = K >> 4;
  uint32_t m_l1_blks = M_l1 >> 4;
  for (uint32_t i = 0; i < m_blks; ++i) {
    load_cbuf_to_ca(
        l0a + i * k_blks * 256,
        l1 + (k0_blk * m_l1_blks + m0_blk + i) * 256,
        0, k_blks, m_l1_blks, 0, 0, false, inc);
  }
}

__aicore__ __attribute__((always_inline)) void
l1_k128_to_l0b_kt(__cb__ bfloat16_t *l0b, __cbuf__ bfloat16_t *l1_k) {
  load_cbuf_to_cb(l0b, l1_k, 0, 64, 1, 0, 0, false, inc);
}

__aicore__ __attribute__((always_inline)) void
l1_v512_slice64_to_l0b_f16(__cb__ half *l0b, __cbuf__ half *l1_v,
                           uint32_t k0_blk) {
  for (uint32_t i = 0; i < 4; ++i) {
    load_cbuf_to_cb(
        l0b + i * 8 * 256,
        l1_v + (k0_blk + i) * 256,
        0, 8, 32, 0, 0, true, inc);
  }
}

__aicore__ __attribute__((always_inline)) void
fixpipe_l0c_to_gm_f16(__gm__ half *dst, __cc__ float *src,
                      uint16_t m_size, uint16_t n_size, uint32_t dst_d_stride) {
  copy_matrix_cc_to_gm(
      dst, src, 0, n_size, m_size, dst_d_stride, m_size,
      0, QuantMode_t::F322F16, 0, false, true);
}

__aicore__ __attribute__((always_inline)) void
fixpipe_l0c_to_gm_f32(__gm__ float *dst, __cc__ float *src,
                      uint16_t m_size, uint16_t n_size, uint32_t dst_d_stride) {
  copy_matrix_cc_to_gm(
      dst, src, 0, n_size, m_size, dst_d_stride, m_size,
      0, QuantMode_t::NoQuant, 0, false, true);
}

__aicore__ __attribute__((always_inline)) void
run_qk_256(__gm__ bfloat16_t *gm_k, __gm__ bfloat16_t *gm_k_next,
           __gm__ half *gm_sc_a, __gm__ half *gm_sc_b, int32_t slot_qk,
           bool load_p, __gm__ half *gm_pa, __gm__ half *gm_pb, int32_t slot_pv) {
  auto *l1_qb = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_Qb_OFF);
  auto *l1_k0 = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K0_OFF);
  auto *l1_k1 = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K1_OFF);
  auto *l1_pa = reinterpret_cast<__cbuf__ half *>(L1_Pa_OFF);
  auto *l1_pb = reinterpret_cast<__cbuf__ half *>(L1_Pb_OFF);

  auto *l0a_qa = reinterpret_cast<__ca__ bfloat16_t *>(L0A_Qa_OFF);
  auto *l0a_qb = reinterpret_cast<__ca__ bfloat16_t *>(L0A_Qb_OFF);
  auto *l0b0   = reinterpret_cast<__cb__ bfloat16_t *>(L0B_0_OFF);
  auto *l0b1   = reinterpret_cast<__cb__ bfloat16_t *>(L0B_1_OFF);
  auto *l0c0   = reinterpret_cast<__cc__ float *>(L0C_0_OFF);
  auto *l0c1   = reinterpret_cast<__cc__ float *>(L0C_1_OFF);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  l1_k128_to_l0b_kt(l0b0, l1_k0);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  nd2nz_b16(l1_k0, gm_k + 2 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  mad(l0c0, l0a_qa, l0b0, 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  l1_zn_to_l0a_zz(l0a_qb, l1_qb, 128, 128, 128, 0, 0);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  fixpipe_l0c_to_gm_f16(gm_sc_a + 0 * 16384, l0c0, 128, 128, 128);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
  mad(l0c1, l0a_qb, l0b0, 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  l1_k128_to_l0b_kt(l0b1, l1_k1);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);

  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  nd2nz_b16(l1_k1, gm_k + 3 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

  if (load_p) {
    sync_wait_probs_ready(slot_pv);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    #pragma unroll
    for (int32_t jj = 0; jj < 4; ++jj) {
      nd2nz_b16(l1_pa + jj * 16384, gm_pa + jj * 16384, 128, 128, 128);
    }
    #pragma unroll
    for (int32_t jj = 0; jj < 4; ++jj) {
      nd2nz_b16(l1_pb + jj * 16384, gm_pb + jj * 16384, 128, 128, 128);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
  }

  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
  fixpipe_l0c_to_gm_f16(gm_sc_b + 0 * 16384, l0c1, 128, 128, 128);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  mad(l0c0, l0a_qa, l0b1, 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  fixpipe_l0c_to_gm_f16(gm_sc_a + 1 * 16384, l0c0, 128, 128, 128);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  mad(l0c1, l0a_qb, l0b1, 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  l1_k128_to_l0b_kt(l0b0, l1_k0);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

  if (gm_k_next != nullptr) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    nd2nz_b16(l1_k0, gm_k_next + 0 * 16384, 128, 128, 128);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  }

  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
  fixpipe_l0c_to_gm_f16(gm_sc_b + 1 * 16384, l0c1, 128, 128, 128);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  mad(l0c0, l0a_qa, l0b0, 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  fixpipe_l0c_to_gm_f16(gm_sc_a + 2 * 16384, l0c0, 128, 128, 128);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  mad(l0c1, l0a_qb, l0b0, 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  l1_k128_to_l0b_kt(l0b1, l1_k1);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);

  if (gm_k_next != nullptr) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    nd2nz_b16(l1_k1, gm_k_next + 1 * 16384, 128, 128, 128);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  }

  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
  fixpipe_l0c_to_gm_f16(gm_sc_b + 2 * 16384, l0c1, 128, 128, 128);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  mad(l0c0, l0a_qa, l0b1, 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  fixpipe_l0c_to_gm_f16(gm_sc_a + 3 * 16384, l0c0, 128, 128, 128);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  mad(l0c1, l0a_qb, l0b1, 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
  fixpipe_l0c_to_gm_f16(gm_sc_b + 3 * 16384, l0c1, 128, 128, 128);
  sync_set_scores_ready(slot_qk);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
}

__aicore__ __attribute__((always_inline)) void
run_pv_256(__gm__ half *gm_v_next, __gm__ float *gm_pv_a, __gm__ float *gm_pv_b, int32_t slot_pv) {
  auto *l1_v  = reinterpret_cast<__cbuf__ half *>(L1_V_OFF);
  auto *l1_pa = reinterpret_cast<__cbuf__ half *>(L1_Pa_OFF);
  auto *l1_pb = reinterpret_cast<__cbuf__ half *>(L1_Pb_OFF);
  __ca__ half *l0a_p[2] = {
      reinterpret_cast<__ca__ half *>(L0A_Pa_OFF),
      reinterpret_cast<__ca__ half *>(L0A_Pb_OFF),
  };
  __cb__ half *l0b[2] = {
      reinterpret_cast<__cb__ half *>(L0B_0_OFF),
      reinterpret_cast<__cb__ half *>(L0B_1_OFF),
  };
  auto *l0c0 = reinterpret_cast<__cc__ float *>(L0C_0_OFF);
  auto *l0c1 = reinterpret_cast<__cc__ float *>(L0C_1_OFF);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  #pragma unroll
  for (uint32_t ks = 0; ks < 8; ++ks) {
    uint32_t cur = ks & 1U;
    if (cur == 0) {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    } else {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    l1_zn_to_l0a_zz(l0a_p[cur], l1_pa, 128, 64, 128, 0, ks * 4);
    l1_v512_slice64_to_l0b_f16(l0b[cur], l1_v, ks * 4);
    set_flag(PIPE_MTE1, PIPE_M, cur);
    wait_flag(PIPE_MTE1, PIPE_M, cur);
    mad(l0c0, l0a_p[cur], l0b[cur], 128, 64, 128, 0, 0, 0, (ks == 0));
    if (cur == 0) {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    } else {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  fixpipe_l0c_to_gm_f32(gm_pv_a, l0c0, 128, 128, 128);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  #pragma unroll
  for (uint32_t ks = 0; ks < 8; ++ks) {
    uint32_t cur = ks & 1U;
    if (cur == 0) {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    } else {
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    l1_zn_to_l0a_zz(l0a_p[cur], l1_pb, 128, 64, 128, 0, ks * 4);
    l1_v512_slice64_to_l0b_f16(l0b[cur], l1_v, ks * 4);
    set_flag(PIPE_MTE1, PIPE_M, cur);
    wait_flag(PIPE_MTE1, PIPE_M, cur);
    mad(l0c1, l0a_p[cur], l0b[cur], 128, 64, 128, 0, 0, 0, (ks == 0));
    if (cur == 0) {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    } else {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
  }

  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

  if (gm_v_next != nullptr) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    nd2nz_b16(l1_v, gm_v_next, 512, 128, 128);
  }

  set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
  fixpipe_l0c_to_gm_f32(gm_pv_b, l0c1, 128, 128, 128);
  sync_set_pv_ready(slot_pv);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
}

} // namespace

extern "C" {

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_fa_bsnd_cube_fp16_bm256_bf16(
    int64_t q_addr,
    int64_t k_base_addr,
    int64_t v_base_addr,
    int64_t sc_base_addr,
    int64_t p_base_addr,
    int64_t pv_base_addr,
    int32_t num_st,
    memref_t<__cbuf__ bfloat16_t, 1> *dummy) {
  (void)dummy;
  set_nd_para((uint64_t)(1ULL | (1ULL << 16) | (1ULL << 32)));

  auto *gm_qa  = reinterpret_cast<__gm__ bfloat16_t *>(q_addr);
  auto *gm_qb  = reinterpret_cast<__gm__ bfloat16_t *>(q_addr + 128LL * 128 * 2);
  auto *l1_qb  = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_Qb_OFF);
  auto *l1_k0  = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K0_OFF);
  auto *l1_k1  = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K1_OFF);
  auto *l1_v   = reinterpret_cast<__cbuf__ half *>(L1_V_OFF);
  auto *l1_pa  = reinterpret_cast<__cbuf__ half *>(L1_Pa_OFF);
  auto *l1_pb  = reinterpret_cast<__cbuf__ half *>(L1_Pb_OFF);
  auto *l0a_qa = reinterpret_cast<__ca__ bfloat16_t *>(L0A_Qa_OFF);

  nd2nz_b16(l1_k0, gm_qa, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  nd2nz_b16(l1_qb, gm_qb, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  l1_zn_to_l0a_zz(l0a_qa, l1_k0, 128, 128, 128, 0, 0);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

  constexpr int64_t KV_STACK_BYTES = 512LL * 128 * 2;
  constexpr int64_t SC_HALF_BYTES  = 128LL * 512 * 2;
  constexpr int64_t SC_SLOT_BYTES  = 2LL * SC_HALF_BYTES;
  constexpr int64_t P_HALF_BYTES   = 128LL * 512 * 2;
  constexpr int64_t P_SLOT_BYTES   = 2LL * P_HALF_BYTES;
  constexpr int64_t PV_HALF_BYTES  = 128LL * 128 * 4;
  constexpr int64_t PV_SLOT_BYTES  = 2LL * PV_HALF_BYTES;

  if (num_st >= 1) {
    auto *gm_k0 = reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    nd2nz_b16(l1_k0, gm_k0 + 0 * 16384, 128, 128, 128);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    nd2nz_b16(l1_k1, gm_k0 + 1 * 16384, 128, 128, 128);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  }

  if (num_st >= 1) {
    auto *gm_k0 = reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr);
    auto *gm_k1 = (num_st >= 2) ? reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr + KV_STACK_BYTES) : nullptr;
    auto *gm_sc0_a = reinterpret_cast<__gm__ half *>(sc_base_addr);
    auto *gm_sc0_b = reinterpret_cast<__gm__ half *>(sc_base_addr + SC_HALF_BYTES);
    run_qk_256(gm_k0, gm_k1, gm_sc0_a, gm_sc0_b, 0, false, nullptr, nullptr, 0);
  }
  if (num_st >= 2) {
    auto *gm_k1 = reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr + KV_STACK_BYTES);
    auto *gm_k2 = (num_st >= 3) ? reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr + 2LL * KV_STACK_BYTES) : nullptr;
    auto *gm_sc1_a = reinterpret_cast<__gm__ half *>(sc_base_addr + SC_SLOT_BYTES);
    auto *gm_sc1_b = reinterpret_cast<__gm__ half *>(sc_base_addr + SC_SLOT_BYTES + SC_HALF_BYTES);
    run_qk_256(gm_k1, gm_k2, gm_sc1_a, gm_sc1_b, 1, false, nullptr, nullptr, 0);
  }

  if (num_st >= 1) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    nd2nz_b16(l1_v, reinterpret_cast<__gm__ half *>(v_base_addr), 512, 128, 128);
  }

  for (int32_t step = 2; step < num_st; ++step) {
    int32_t pv_st   = step - 2;
    int32_t slot_qk = step % 3;
    int32_t slot_pv = pv_st % 3;
    auto *gm_k      = reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr + static_cast<int64_t>(step) * KV_STACK_BYTES);
    auto *gm_k_next = (step + 1 < num_st)
        ? reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr + static_cast<int64_t>(step + 1) * KV_STACK_BYTES)
        : nullptr;
    auto *gm_sc_a = reinterpret_cast<__gm__ half *>(sc_base_addr + static_cast<int64_t>(slot_qk) * SC_SLOT_BYTES);
    auto *gm_sc_b = reinterpret_cast<__gm__ half *>(sc_base_addr + static_cast<int64_t>(slot_qk) * SC_SLOT_BYTES + SC_HALF_BYTES);
    auto *gm_pa   = reinterpret_cast<__gm__ half *>(p_base_addr + static_cast<int64_t>(slot_pv) * P_SLOT_BYTES);
    auto *gm_pb   = reinterpret_cast<__gm__ half *>(p_base_addr + static_cast<int64_t>(slot_pv) * P_SLOT_BYTES + P_HALF_BYTES);
    auto *gm_v_next = (pv_st + 1 < num_st)
        ? reinterpret_cast<__gm__ half *>(v_base_addr + static_cast<int64_t>(pv_st + 1) * KV_STACK_BYTES)
        : nullptr;
    auto *gm_pv_a = reinterpret_cast<__gm__ float *>(pv_base_addr + static_cast<int64_t>(slot_pv) * PV_SLOT_BYTES);
    auto *gm_pv_b = reinterpret_cast<__gm__ float *>(pv_base_addr + static_cast<int64_t>(slot_pv) * PV_SLOT_BYTES + PV_HALF_BYTES);

    run_qk_256(gm_k, gm_k_next, gm_sc_a, gm_sc_b, slot_qk, true, gm_pa, gm_pb, slot_pv);
    run_pv_256(gm_v_next, gm_pv_a, gm_pv_b, slot_pv);
  }

  int32_t ep_start = (num_st >= 2) ? (num_st - 2) : 0;
  for (int32_t pv_st = ep_start; pv_st < num_st; ++pv_st) {
    int32_t slot_pv = pv_st % 3;
    auto *gm_pa   = reinterpret_cast<__gm__ half *>(p_base_addr + static_cast<int64_t>(slot_pv) * P_SLOT_BYTES);
    auto *gm_pb   = reinterpret_cast<__gm__ half *>(p_base_addr + static_cast<int64_t>(slot_pv) * P_SLOT_BYTES + P_HALF_BYTES);
    auto *gm_v_next = (pv_st + 1 < num_st)
        ? reinterpret_cast<__gm__ half *>(v_base_addr + static_cast<int64_t>(pv_st + 1) * KV_STACK_BYTES)
        : nullptr;
    auto *gm_pv_a = reinterpret_cast<__gm__ float *>(pv_base_addr + static_cast<int64_t>(slot_pv) * PV_SLOT_BYTES);
    auto *gm_pv_b = reinterpret_cast<__gm__ float *>(pv_base_addr + static_cast<int64_t>(slot_pv) * PV_SLOT_BYTES + PV_HALF_BYTES);

    sync_wait_probs_ready(slot_pv);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    #pragma unroll
    for (int32_t jj = 0; jj < 4; ++jj) {
      nd2nz_b16(l1_pa + jj * 16384, gm_pa + jj * 16384, 128, 128, 128);
    }
    #pragma unroll
    for (int32_t jj = 0; jj < 4; ++jj) {
      nd2nz_b16(l1_pb + jj * 16384, gm_pb + jj * 16384, 128, 128, 128);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    run_pv_256(gm_v_next, gm_pv_a, gm_pv_b, slot_pv);
  }

  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
}

} // extern "C"
