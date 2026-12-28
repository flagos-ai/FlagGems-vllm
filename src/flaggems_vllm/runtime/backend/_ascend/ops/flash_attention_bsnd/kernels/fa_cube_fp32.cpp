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
// Custom AscendC Cube (dav-c220-cube) persistent Q-tile FlashAttention
// primitive (cann_fp32: BM=128, BS=512, D=128, BF16 Q/K/V/P, FP32 SCORES/PV).
// Targets Ascend 910C (512 KB L1, 64 KB L0A, 64 KB L0B, 128 KB L0C).

#include "Utils.h"

namespace {

constexpr uint64_t L1_Q_OFF  = 0x00000ULL;
constexpr uint64_t L1_K0_OFF = 0x08000ULL;
constexpr uint64_t L1_K1_OFF = 0x10000ULL;
constexpr uint64_t L1_K2_OFF = 0x18000ULL;
constexpr uint64_t L1_K3_OFF = 0x20000ULL;
constexpr uint64_t L1_V_OFF  = 0x28000ULL;
constexpr uint64_t L1_P_OFF  = 0x48000ULL;

constexpr uint64_t L0A_Q_OFF  = 0x00000ULL;
constexpr uint64_t L0A_P0_OFF = 0x08000ULL;
constexpr uint64_t L0A_P1_OFF = 0x0C000ULL;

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

__aicore__ __attribute__((always_inline)) void
nd2nz_bf16(__cbuf__ bfloat16_t *dst, __gm__ bfloat16_t *src,
           uint16_t m_rows, uint16_t k_cols, uint16_t src_d_stride) {
  copy_gm_to_cbuf_multi_nd2nz_b16(
      dst, src, 0, 1, m_rows, k_cols, 0, src_d_stride, m_rows, 1, 0);
}

__aicore__ __attribute__((always_inline)) void
l1_zn_to_l0a_zz(__ca__ bfloat16_t *l0a, __cbuf__ bfloat16_t *l1,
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
l1_v512_slice64_to_l0b(__cb__ bfloat16_t *l0b, __cbuf__ bfloat16_t *l1_v,
                       uint32_t k0_blk) {
  for (uint32_t i = 0; i < 4; ++i) {
    load_cbuf_to_cb(
        l0b + i * 8 * 256,
        l1_v + (k0_blk + i) * 256,
        0, 8, 32, 0, 0, true, inc);
  }
}

__aicore__ __attribute__((always_inline)) void
fixpipe_l0c_to_gm_f32(__gm__ float *dst, __cc__ float *src,
                      uint16_t m_size, uint16_t n_size, uint32_t dst_d_stride) {
  copy_matrix_cc_to_gm(
      dst, src, 0, n_size, m_size, dst_d_stride, m_size,
      0, QuantMode_t::NoQuant, 0, false, true);
}

template <int C0, int C1>
__aicore__ __attribute__((always_inline)) void
run_qk_only(__gm__ bfloat16_t *gm_k, __gm__ float *gm_sc, int32_t slot_qk) {
  auto *l0a_q = reinterpret_cast<__ca__ bfloat16_t *>(L0A_Q_OFF);
  __cbuf__ bfloat16_t *l1_k[4] = {
      reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K0_OFF),
      reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K1_OFF),
      reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K2_OFF),
      reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K3_OFF),
  };
  __cb__ bfloat16_t *l0b[2] = {
      reinterpret_cast<__cb__ bfloat16_t *>(L0B_0_OFF),
      reinterpret_cast<__cb__ bfloat16_t *>(L0B_1_OFF),
  };
  __cc__ float *l0c[2] = {
      reinterpret_cast<__cc__ float *>(L0C_0_OFF),
      reinterpret_cast<__cc__ float *>(L0C_1_OFF),
  };

  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  nd2nz_bf16(l1_k[0], gm_k + 0 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  nd2nz_bf16(l1_k[1], gm_k + 1 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  nd2nz_bf16(l1_k[2], gm_k + 2 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
  nd2nz_bf16(l1_k[3], gm_k + 3 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  l1_k128_to_l0b_kt(l0b[0], l1_k[0]);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, C0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  mad(l0c[C0], l0a_q, l0b[0], 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_FIX, C0);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  l1_k128_to_l0b_kt(l0b[1], l1_k[1]);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

  wait_flag(PIPE_M, PIPE_FIX, C0);
  fixpipe_l0c_to_gm_f32(gm_sc + 0, l0c[C0], 128, 128, 512);
  set_flag(PIPE_FIX, PIPE_M, C0);

  wait_flag(PIPE_FIX, PIPE_M, C1);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  mad(l0c[C1], l0a_q, l0b[1], 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_M, PIPE_FIX, C1);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  l1_k128_to_l0b_kt(l0b[0], l1_k[2]);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

  wait_flag(PIPE_M, PIPE_FIX, C1);
  fixpipe_l0c_to_gm_f32(gm_sc + 128, l0c[C1], 128, 128, 512);
  set_flag(PIPE_FIX, PIPE_M, C1);

  wait_flag(PIPE_FIX, PIPE_M, C0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  mad(l0c[C0], l0a_q, l0b[0], 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_FIX, C0);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  l1_k128_to_l0b_kt(l0b[1], l1_k[3]);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

  wait_flag(PIPE_M, PIPE_FIX, C0);
  fixpipe_l0c_to_gm_f32(gm_sc + 256, l0c[C0], 128, 128, 512);
  set_flag(PIPE_FIX, PIPE_M, C0);

  wait_flag(PIPE_FIX, PIPE_M, C1);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  mad(l0c[C1], l0a_q, l0b[1], 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_M, PIPE_FIX, C1);

  wait_flag(PIPE_M, PIPE_FIX, C1);
  fixpipe_l0c_to_gm_f32(gm_sc + 384, l0c[C1], 128, 128, 512);
  sync_set_scores_ready(slot_qk);
  set_flag(PIPE_FIX, PIPE_M, C1);
}

template <int C0, int C1>
__aicore__ __attribute__((always_inline)) void
run_steady_qk_pv(__gm__ bfloat16_t *gm_k, __gm__ float *gm_sc, int32_t slot_qk,
                 __gm__ bfloat16_t *gm_p, __gm__ bfloat16_t *gm_v,
                 __gm__ float *gm_pv, int32_t slot_pv) {
  auto *l0a_q = reinterpret_cast<__ca__ bfloat16_t *>(L0A_Q_OFF);
  __cbuf__ bfloat16_t *l1_k[4] = {
      reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K0_OFF),
      reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K1_OFF),
      reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K2_OFF),
      reinterpret_cast<__cbuf__ bfloat16_t *>(L1_K3_OFF),
  };
  auto *l1_v = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_V_OFF);
  auto *l1_p = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_P_OFF);
  __ca__ bfloat16_t *l0a_p[2] = {
      reinterpret_cast<__ca__ bfloat16_t *>(L0A_P0_OFF),
      reinterpret_cast<__ca__ bfloat16_t *>(L0A_P1_OFF),
  };
  __cb__ bfloat16_t *l0b[2] = {
      reinterpret_cast<__cb__ bfloat16_t *>(L0B_0_OFF),
      reinterpret_cast<__cb__ bfloat16_t *>(L0B_1_OFF),
  };
  __cc__ float *l0c[2] = {
      reinterpret_cast<__cc__ float *>(L0C_0_OFF),
      reinterpret_cast<__cc__ float *>(L0C_1_OFF),
  };

  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  nd2nz_bf16(l1_k[0], gm_k + 0 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  nd2nz_bf16(l1_k[1], gm_k + 1 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  nd2nz_bf16(l1_k[2], gm_k + 2 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
  nd2nz_bf16(l1_k[3], gm_k + 3 * 16384, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  nd2nz_bf16(l1_v, gm_v, 512, 128, 128);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  l1_k128_to_l0b_kt(l0b[0], l1_k[0]);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, C0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  mad(l0c[C0], l0a_q, l0b[0], 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_FIX, C0);

  sync_wait_probs_ready(slot_pv);
  nd2nz_bf16(l1_p, gm_p, 128, 512, 512);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  l1_k128_to_l0b_kt(l0b[1], l1_k[1]);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

  wait_flag(PIPE_M, PIPE_FIX, C0);
  fixpipe_l0c_to_gm_f32(gm_sc + 0, l0c[C0], 128, 128, 512);
  set_flag(PIPE_FIX, PIPE_M, C0);

  wait_flag(PIPE_FIX, PIPE_M, C1);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  mad(l0c[C1], l0a_q, l0b[1], 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_M, PIPE_FIX, C1);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  l1_k128_to_l0b_kt(l0b[0], l1_k[2]);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

  wait_flag(PIPE_M, PIPE_FIX, C1);
  fixpipe_l0c_to_gm_f32(gm_sc + 128, l0c[C1], 128, 128, 512);
  set_flag(PIPE_FIX, PIPE_M, C1);

  wait_flag(PIPE_FIX, PIPE_M, C0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  mad(l0c[C0], l0a_q, l0b[0], 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_FIX, C0);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  l1_k128_to_l0b_kt(l0b[1], l1_k[3]);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

  wait_flag(PIPE_M, PIPE_FIX, C0);
  fixpipe_l0c_to_gm_f32(gm_sc + 256, l0c[C0], 128, 128, 512);
  set_flag(PIPE_FIX, PIPE_M, C0);

  wait_flag(PIPE_FIX, PIPE_M, C1);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
  mad(l0c[C1], l0a_q, l0b[1], 128, 128, 128, 0, 0, 0, true);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_M, PIPE_FIX, C1);

  wait_flag(PIPE_M, PIPE_FIX, C1);
  fixpipe_l0c_to_gm_f32(gm_sc + 384, l0c[C1], 128, 128, 512);
  sync_set_scores_ready(slot_qk);
  set_flag(PIPE_FIX, PIPE_M, C1);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
  wait_flag(PIPE_FIX, PIPE_M, C0);
  #pragma unroll
  for (uint32_t ks = 0; ks < 8; ++ks) {
    uint32_t cur = ks & 1U;
    wait_flag(PIPE_M, PIPE_MTE1, cur);
    l1_zn_to_l0a_zz(l0a_p[cur], l1_p, 128, 64, 128, 0, ks * 4);
    l1_v512_slice64_to_l0b(l0b[cur], l1_v, ks * 4);
    set_flag(PIPE_MTE1, PIPE_M, cur);
    wait_flag(PIPE_MTE1, PIPE_M, cur);
    mad(l0c[C0], l0a_p[cur], l0b[cur], 128, 64, 128, 0, 0, 0, (ks == 0));
    set_flag(PIPE_M, PIPE_MTE1, cur);
  }
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_M, PIPE_FIX, C0);
  wait_flag(PIPE_M, PIPE_FIX, C0);
  fixpipe_l0c_to_gm_f32(gm_pv, l0c[C0], 128, 128, 128);
  sync_set_pv_ready(slot_pv);
  set_flag(PIPE_FIX, PIPE_M, C0);
}

template <int C0>
__aicore__ __attribute__((always_inline)) void
run_pv_only(__gm__ bfloat16_t *gm_p, __gm__ bfloat16_t *gm_v,
            __gm__ float *gm_pv, int32_t slot_pv) {
  auto *l1_v = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_V_OFF);
  auto *l1_p = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_P_OFF);
  __ca__ bfloat16_t *l0a_p[2] = {
      reinterpret_cast<__ca__ bfloat16_t *>(L0A_P0_OFF),
      reinterpret_cast<__ca__ bfloat16_t *>(L0A_P1_OFF),
  };
  __cb__ bfloat16_t *l0b[2] = {
      reinterpret_cast<__cb__ bfloat16_t *>(L0B_0_OFF),
      reinterpret_cast<__cb__ bfloat16_t *>(L0B_1_OFF),
  };
  __cc__ float *l0c[2] = {
      reinterpret_cast<__cc__ float *>(L0C_0_OFF),
      reinterpret_cast<__cc__ float *>(L0C_1_OFF),
  };

  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  nd2nz_bf16(l1_v, gm_v, 512, 128, 128);
  sync_wait_probs_ready(slot_pv);
  nd2nz_bf16(l1_p, gm_p, 128, 512, 512);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
  wait_flag(PIPE_FIX, PIPE_M, C0);
  #pragma unroll
  for (uint32_t ks = 0; ks < 8; ++ks) {
    uint32_t cur = ks & 1U;
    wait_flag(PIPE_M, PIPE_MTE1, cur);
    l1_zn_to_l0a_zz(l0a_p[cur], l1_p, 128, 64, 128, 0, ks * 4);
    l1_v512_slice64_to_l0b(l0b[cur], l1_v, ks * 4);
    set_flag(PIPE_MTE1, PIPE_M, cur);
    wait_flag(PIPE_MTE1, PIPE_M, cur);
    mad(l0c[C0], l0a_p[cur], l0b[cur], 128, 64, 128, 0, 0, 0, (ks == 0));
    set_flag(PIPE_M, PIPE_MTE1, cur);
  }
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_M, PIPE_FIX, C0);
  wait_flag(PIPE_M, PIPE_FIX, C0);
  fixpipe_l0c_to_gm_f32(gm_pv, l0c[C0], 128, 128, 128);
  sync_set_pv_ready(slot_pv);
  set_flag(PIPE_FIX, PIPE_M, C0);
}

} // namespace

extern "C" {

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_fa_bsnd_cube_fp32_bf16(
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

  auto *gm_q  = reinterpret_cast<__gm__ bfloat16_t *>(q_addr);
  auto *l1_q  = reinterpret_cast<__cbuf__ bfloat16_t *>(L1_Q_OFF);
  auto *l0a_q = reinterpret_cast<__ca__ bfloat16_t *>(L0A_Q_OFF);
  nd2nz_bf16(l1_q, gm_q, 128, 128, 128);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  l1_zn_to_l0a_zz(l0a_q, l1_q, 128, 128, 128, 0, 0);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);

  constexpr int64_t KV_STACK_BYTES = 512LL * 128 * 2;
  constexpr int64_t SC_SLOT_BYTES  = 128LL * 512 * 4;
  constexpr int64_t P_SLOT_BYTES   = 128LL * 512 * 2;
  constexpr int64_t PV_SLOT_BYTES  = 128LL * 128 * 4;

  if (num_st >= 1) {
    run_qk_only<0, 1>(
        reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr),
        reinterpret_cast<__gm__ float *>(sc_base_addr),
        0);
  }
  if (num_st >= 2) {
    run_qk_only<0, 1>(
        reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr + KV_STACK_BYTES),
        reinterpret_cast<__gm__ float *>(sc_base_addr + SC_SLOT_BYTES),
        1);
  }

  int32_t parity = 0;
  for (int32_t step = 2; step < num_st; ++step) {
    int32_t pv_st   = step - 2;
    int32_t slot_qk = step % 3;
    int32_t slot_pv = pv_st % 3;
    auto *gm_k  = reinterpret_cast<__gm__ bfloat16_t *>(k_base_addr + static_cast<int64_t>(step) * KV_STACK_BYTES);
    auto *gm_sc = reinterpret_cast<__gm__ float *>(sc_base_addr + static_cast<int64_t>(slot_qk) * SC_SLOT_BYTES);
    auto *gm_p  = reinterpret_cast<__gm__ bfloat16_t *>(p_base_addr + static_cast<int64_t>(slot_pv) * P_SLOT_BYTES);
    auto *gm_v  = reinterpret_cast<__gm__ bfloat16_t *>(v_base_addr + static_cast<int64_t>(pv_st) * KV_STACK_BYTES);
    auto *gm_pv = reinterpret_cast<__gm__ float *>(pv_base_addr + static_cast<int64_t>(slot_pv) * PV_SLOT_BYTES);

    if (parity == 0) {
      run_steady_qk_pv<0, 1>(gm_k, gm_sc, slot_qk, gm_p, gm_v, gm_pv, slot_pv);
    } else {
      run_steady_qk_pv<1, 0>(gm_k, gm_sc, slot_qk, gm_p, gm_v, gm_pv, slot_pv);
    }
    parity ^= 1;
  }

  int32_t ep_start = (num_st >= 2) ? (num_st - 2) : 0;
  for (int32_t pv_st = ep_start; pv_st < num_st; ++pv_st) {
    int32_t slot_pv = pv_st % 3;
    auto *gm_p  = reinterpret_cast<__gm__ bfloat16_t *>(p_base_addr + static_cast<int64_t>(slot_pv) * P_SLOT_BYTES);
    auto *gm_v  = reinterpret_cast<__gm__ bfloat16_t *>(v_base_addr + static_cast<int64_t>(pv_st) * KV_STACK_BYTES);
    auto *gm_pv = reinterpret_cast<__gm__ float *>(pv_base_addr + static_cast<int64_t>(slot_pv) * PV_SLOT_BYTES);
    if (parity == 0) {
      run_pv_only<0>(gm_p, gm_v, gm_pv, slot_pv);
    } else {
      run_pv_only<1>(gm_p, gm_v, gm_pv, slot_pv);
    }
    parity ^= 1;
  }

  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
}

} // extern "C"
