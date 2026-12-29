# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hygon HCU (gfx936, BW1000) dense MLA decode via FlagTree TLE raw mmac kernels.

Fast path (bf16, d=576, dv=512, s_q=1, h_kv=1, causal=True, block_size multiple of 64):
- TLE raw HIP ``__device__`` fragment compiled by DTK clang and inlined into a
  Triton launcher: direct global-to-LDS ``buffer_load ... lds`` DMA slices for K,
  LDS-staged ``v_mmac_f32_16x16x16_bf16`` QK, shuffle-reduced online softmax with
  fixed-period (P=8) accumulator rescaling, and matrix-LDS-read PV with V DMA.
- Optional split-KV selected by a calibrated cost model with a Triton combine
  kernel; direct output when ``num_splits == 1``.
Other shapes/dtypes or unavailable TLE raw fall back to ``flash_mla_generic``
(Triton implementation, no torch compute fallback).
"""

import functools
import hashlib
import logging
import math
import os
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla import _force_triton_flash_mla
from flaggems_vllm.ops.flash_mla import flash_mla as flash_mla_generic
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_LOG2E = 1.4426950408889634
_BLOCK_H = 64
_NUM_WARPS = 4

_COMBINE_BLOCK_H_SMALL = 64
_COMBINE_BLOCK_D_SMALL = 256
_COMBINE_WARPS_SMALL = 4
_COMBINE_BLOCK_H_LARGE = 128
_COMBINE_BLOCK_D_LARGE = 128
_COMBINE_WARPS_LARGE = 8

# Portions of the low-level DMA/mmac inline-assembly helpers in _HIP_SRC are adapted
# from flashmla-das (MIT license, Hygon), with a custom softmax and host pipeline.
_HIP_SRC = r"""
struct PtrWrapper { uint32_t former; uint32_t latter; };
constexpr int kBlockN = 64;
#define GM __attribute__((address_space(1)))
typedef float v4f __attribute__((ext_vector_type(4)));
typedef long long index_t;
typedef unsigned short u16;
// uint32_t from stdint
typedef unsigned int uint32x4_t __attribute__((ext_vector_type(4)));
typedef unsigned int uint32x2_t __attribute__((ext_vector_type(2)));
typedef __bf16 Element;
    typedef  __bf16  __fp16x8_t __attribute__((ext_vector_type(8)));
    typedef  __bf16  __fp16x4_t __attribute__((ext_vector_type(4)));
    typedef  __bf16  __fp16x2_t __attribute__((ext_vector_type(2)));

    union Bf16_storage {
        __fp16x8_t data_128;
        __fp16x4_t data_64[2];
        __fp16x2_t data_32[4];
        uint16_t data_array[8];
    };
    union Bf16_storage_x4 {
        __fp16x4_t data_64;
        __fp16x2_t data_32[2];
        uint16_t data[4];
    };

namespace flash {
template<typename Element, int k_idx, int k_mod = 4>
__forceinline__ __device__ void qk_gemm(const __fp16x8_t& q_data, Element* k_lds_read_ptr, v4f* accs_f32)
{
    typedef  __bf16  __fp16x8_t __attribute__((ext_vector_type(8)));
    typedef  __bf16  __fp16x4_t __attribute__((ext_vector_type(4)));
    union Bf16_storage {
        __fp16x8_t data_128;
        __fp16x4_t data_64[2];
        uint16_t data_array[8];
    };
    constexpr int k_idx_even = k_idx % k_mod;
    constexpr int n_offset = 16 * 32;
    constexpr int k_offset = k_idx_even * 64 * 32;
    Bf16_storage q_reg;
    Bf16_storage k_reg;
    q_reg.data_128 = q_data;
    k_reg.data_128 = *reinterpret_cast<__fp16x8_t*>(k_lds_read_ptr + k_offset);
    accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[0], k_reg.data_64[0], accs_f32[0]);
    accs_f32[0] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[1], k_reg.data_64[1], accs_f32[0]);

    k_reg.data_128 = *reinterpret_cast<__fp16x8_t*>(k_lds_read_ptr + k_offset + 1 * n_offset);
    accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[0], k_reg.data_64[0], accs_f32[1]);
    accs_f32[1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[1], k_reg.data_64[1], accs_f32[1]);


    k_reg.data_128 = *reinterpret_cast<__fp16x8_t*>(k_lds_read_ptr + k_offset + 2 * n_offset);
    accs_f32[2] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[0], k_reg.data_64[0], accs_f32[2]);
    accs_f32[2] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[1], k_reg.data_64[1], accs_f32[2]);
    k_reg.data_128 = *reinterpret_cast<__fp16x8_t*>(k_lds_read_ptr + k_offset + 3 * n_offset);
    accs_f32[3] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[0], k_reg.data_64[0], accs_f32[3]);
    accs_f32[3] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg.data_64[1], k_reg.data_64[1], accs_f32[3]);
}

typedef  __bf16  __fp16x4_t __attribute__((ext_vector_type(4)));

template<int k_idx, int n_idx_val>
__forceinline__ __device__ void pv_gemm(const __fp16x4_t& p, int v_lds_read_ptr, v4f* acco_f32)
{
    constexpr int k_idx_even = k_idx;
    constexpr int n_offset = 16 * 32 * 2;
    typedef  __bf16  __fp16x8_t __attribute__((ext_vector_type(8)));
    union Bf16_storage {
        __fp16x8_t data_128;
        __fp16x4_t data_64[2];
        uint16_t data_array[8];
    };
    constexpr int k_offset = k_idx_even * 16 * 128 * 2;
    // #if 1
    Bf16_storage v_reg;

    v_reg.data_128 = __builtin_amdgcn_ds_read_m32x16f16_alt((__attribute__((address_space(3)))
        __fp16*)(v_lds_read_ptr), k_offset + (n_idx_val % 4) * n_offset);
    acco_f32[n_idx_val * 2] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p, v_reg.data_64[0], acco_f32[n_idx_val * 2]);
    acco_f32[n_idx_val * 2 + 1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p, v_reg.data_64[1], acco_f32[n_idx_val *
        2 + 1]);
}
}
using namespace flash;
struct ParamsShim {
    __attribute__((address_space(1))) const Element *k_ptr;
    int k_row_stride;
    long long k_batch_stride;
    int q_head_per_hk;
    int q_seq_per_hk;
    float scale_softmax_log2;
};
static __shared__ __bf16 kv_lds[10240]; // 20 KB LDS (native 5-slot K / V staging buffer)
__device__ __forceinline__ float xor_shfl16(float v, int lane) {
    int r = __builtin_amdgcn_ds_bpermute(((lane ^ 16) & 63) << 2, __builtin_bit_cast(int, v));
    return __builtin_bit_cast(float, r);
}
__device__ __forceinline__ float xor_shfl32(float v, int lane) {
    int r = __builtin_amdgcn_ds_bpermute(((lane ^ 32) & 63) << 2, __builtin_bit_cast(int, v));
    return __builtin_bit_cast(float, r);
}
__device__ __forceinline__ u16 rne_bf16(float x) {
    unsigned u = __builtin_bit_cast(unsigned, x);
    u = u + 0x7fffu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}

struct ScoresArr {
    float v[16];
    __device__ float &operator()(int, int i) { return v[i]; }
};

__device__ void MlaRawV2(
    GM const u16 *Q, GM const u16 *Kv, GM const int *BT, GM const int *LENS,
    GM u16 *O, GM float *LSE,
    float scale_log2e, int split_len, int h_q, int d, int dv, int ps,
    int sq_b, int sq_h, int sbt_b, int so_s, int so_b, int so_h, int sl_s, int sl_b,
    int num_splits, int out_direct)
{
    const int m_id = blockIdx.x;
    const int b_id = blockIdx.y;
    const int s_id = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane_idx = tid & 63;
    const int warp_idx = tid >> 6;
    const int m_local = lane_idx & 15;
    const int g = lane_idx >> 4;
    const int m_row = warp_idx * 16 + m_local; // 0..63 head index in group
    const int h_glob = m_id * 64 + m_row;

    __bf16 *k_lds = kv_lds;
    __bf16 *v_lds = kv_lds;
    ParamsShim params;
    params.k_ptr = reinterpret_cast<GM const Element *>(Kv);
    params.k_row_stride = d; // 576 elements
    params.k_batch_stride = d;
    params.q_head_per_hk = h_q;
    params.q_seq_per_hk = 128;
    params.scale_softmax_log2 = scale_log2e;

    const int seq_len = LENS[b_id];
    const int kv_start = s_id * split_len;
    int kv_end = kv_start + split_len;
    if (kv_end > seq_len) kv_end = seq_len;
    const int n_tok = kv_end > kv_start ? (kv_end - kv_start) : 0;
    const int n_full = n_tok >> 6;
    const int rem = n_tok & 63;
    const int bt_row = b_id * sbt_b;

    GM const u16 *qrow = Q + (long long)b_id * sq_b + (long long)h_glob * sq_h + (lane_idx / 16) * 8;
    Bf16_storage q_reg[18];
    if (h_glob < h_q) {
        #pragma unroll
        for (int i = 0; i < 18; ++i) {
            q_reg[i].data_128 = *reinterpret_cast<GM const __fp16x8_t *>(qrow + i * 32);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 18; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) q_reg[i].data_array[e] = 0;
        }
    }

    v4f acco_f32[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acco_f32[i] = (v4f){0.f, 0.f, 0.f, 0.f};
    float m_ref = -INFINITY, l_i = 0.f, l_local = 0.f, m_since = -INFINITY;

    auto run_block = [&](int block_idx_dummy, int cur_row0, int rem_rows_bound, bool is_tail, bool is_boundary) {
        (void)block_idx_dummy;
    int virtual_row_ = lane_idx / 8;//0
    int virtual_col_ = lane_idx % 8;//0
    int swizzle_col_ = virtual_row_ ^ virtual_col_;
    int row_ = lane_idx / 4;//0
    // 8->9 9->8
    // row_ = (row_ >= 8 ) ^ row_;
    int col_ = swizzle_col_ % 4;

    auto calc_row_and_col_k = [&]() -> std::tuple<int, int> {
        constexpr int elements_per_thread = 8;
            int row_offset = row_ * 4 + warp_idx;
            int col_offset = col_ * 8;
        return {row_offset, col_offset};
    };

    auto buffer_load_lds_k = [&](int row_offset, int col, int k_idx, int block_idx, index_t offset_k) {
        constexpr int element_size = 2;
        PtrWrapper glob_ptr_k;
        *(uint64_t*)&glob_ptr_k = reinterpret_cast<uint64_t>(params.k_ptr) + offset_k * 2;
        glob_ptr_k.latter |= ((params.k_row_stride * 2) << 16);
        glob_ptr_k.latter |= 0x40000000;
        uint32x4_t global_addr_k = {0};
        global_addr_k[0] = __builtin_amdgcn_readfirstlane(glob_ptr_k.former);
        global_addr_k[1] = __builtin_amdgcn_readfirstlane(glob_ptr_k.latter);
        global_addr_k[2] = rem_rows_bound;
        global_addr_k[3] = 0x00020000;

        constexpr int elements_per_thread = 8;
        int col_offset = col;
        int offset_v = col_offset * 2;

        int ldsAddrPerWave = reinterpret_cast<size_t>(k_lds) + warp_idx * 16 * 32 * 2 + (k_idx % 5) * 64 * 32 * 2;
        typedef uint32_t uint32x2_t __attribute__((ext_vector_type(2)));
        uint32x2_t index_offset = {0};
        index_offset[0] = row_offset;
        index_offset[1] = offset_v;
        const int offset_s = k_idx * 32 * 2;


        asm volatile(
            "s_mov_b32 m0, %1 \n\t"
            "s_nop 0 \n\t"
            "buffer_load_dwordx4 %0, %2, %3 , idxen offen  offset:0, lds \n" ::"v"(index_offset),
            "s"(ldsAddrPerWave), "s"(global_addr_k), "s"(offset_s)
        :);


    };

    auto k_lds_read_offset = [&] () -> int {
        int row = lane_idx % 16;
        int col = lane_idx / 16;
        col = (row / 2) ^ col;
        col = col % 4;
        // row = (row >= 8) ^ row;
        const auto lds_offset = row * 32 + col * 8;
        // #endif
        return lds_offset;
    };

    auto calc_row_and_col_v = [&](int i) -> int {
        int row = lane_idx / 4;
        // int col = lane_idx % 4;
        int row_offset = row + i * 16;
        // int col_offset = col * 8 + warp_idx * 32;
        return row_offset;
    };
    const int v_lds_read_ptr = reinterpret_cast<size_t>(v_lds + lane_idx * 8);
    Element* k_lds_read_ptr = (k_lds + k_lds_read_offset());
    int col_offset_v = (lane_idx % 4) * 8 + warp_idx * 32;
    auto buffer_load_lds_v = [&](int row_offset, int col, int k_idx, int n_idx, int block_idx, index_t offset_k) {
        constexpr int element_size = 2;
        PtrWrapper glob_ptr_k;
        *(uint64_t*)&glob_ptr_k = reinterpret_cast<uint64_t>(params.k_ptr) + offset_k * 2;
        glob_ptr_k.latter |= ((params.k_row_stride * 2) << 16);
        glob_ptr_k.latter |= 0x40000000;
        uint32x4_t global_addr_k = {0};
        global_addr_k[0] = __builtin_amdgcn_readfirstlane(glob_ptr_k.former);
        global_addr_k[1] = __builtin_amdgcn_readfirstlane(glob_ptr_k.latter);
        global_addr_k[2] = rem_rows_bound;
        global_addr_k[3] = 0x00020000;
        constexpr int elements_per_thread = 8;
        int col_offset = col;
        // int v_idx = row_offset;
        int offset_v = col_offset * 2;

        int ldsAddrPerWave = reinterpret_cast<size_t>(v_lds) + warp_idx * 16 * 32 * 2 + (k_idx) * 128 * 16 * 2;

        typedef uint32_t uint32x2_t __attribute__((ext_vector_type(2)));
        uint32x2_t index_offset = {0};
        index_offset[0] = row_offset;
        index_offset[1] = offset_v;
        const int offset_s = n_idx * 128 * 2;

        asm volatile(
            "s_mov_b32 m0, %1 \n\t"
            "s_nop 0 \n\t"
            "buffer_load_dwordx4 %0, %2, %3 , idxen offen  offset:0, lds \n" ::"v"(index_offset),
            "s"(ldsAddrPerWave), "s"(global_addr_k), "s"(offset_s)
        :);



    };

        const int block_idx = 0;
        // QK body (uses block_idx for calls; set outer block_idx to 0 so rem_rows_bound applies)
        int cur_block_table = cur_row0;

        v4f accs_f32[4];
        for (int i = 0; i < 4; i++)
        {
            accs_f32[i].x = 0.0f;
            accs_f32[i].y = 0.0f;
            accs_f32[i].z = 0.0f;
            accs_f32[i].w = 0.0f;
        }
        index_t offset_k = (index_t)(cur_block_table) * params.k_batch_stride;
        auto [row_offset, col] = calc_row_and_col_k();
        #define LOAD_K_AND_QK_GEMM(k)     \
        { \
            constexpr int k_val = (k);  \
            buffer_load_lds_k(row_offset, col, k_val - 4, block_idx, offset_k); \
            flash::qk_gemm<Element, k_val, 5>(q_reg[k_val].data_128, k_lds_read_ptr, accs_f32); \
                                      \
            asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");       \
                              \
        }

        {
            constexpr int k_val = (17);
            buffer_load_lds_k(row_offset, col, k_val, block_idx, offset_k);
            buffer_load_lds_k(row_offset, col, k_val - 1, block_idx, offset_k);
            buffer_load_lds_k(row_offset, col, k_val - 2, block_idx, offset_k);
            buffer_load_lds_k(row_offset, col, k_val - 3, block_idx, offset_k);
            buffer_load_lds_k(row_offset, col, k_val - 4, block_idx, offset_k);

            asm volatile("s_waitcnt vmcnt(4) \n\t s_barrier\n\t");

            flash::qk_gemm<Element, k_val, 5>(q_reg[k_val].data_128, k_lds_read_ptr, accs_f32);

            asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");


            LOAD_K_AND_QK_GEMM(16);
            LOAD_K_AND_QK_GEMM(15);
            LOAD_K_AND_QK_GEMM(14);
            LOAD_K_AND_QK_GEMM(13);
            LOAD_K_AND_QK_GEMM(12);
            LOAD_K_AND_QK_GEMM(11);
            LOAD_K_AND_QK_GEMM(10);
            LOAD_K_AND_QK_GEMM(9);
            LOAD_K_AND_QK_GEMM(8);
            LOAD_K_AND_QK_GEMM(7);
            LOAD_K_AND_QK_GEMM(6);
            LOAD_K_AND_QK_GEMM(5);
            LOAD_K_AND_QK_GEMM(4);
            // LOAD_K_AND_QK_GEMM(3);

            flash::qk_gemm<Element, k_val - 14, 5>(q_reg[k_val - 14].data_128, k_lds_read_ptr, accs_f32);

            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");


            flash::qk_gemm<Element, k_val - 15, 5>(q_reg[k_val - 15].data_128, k_lds_read_ptr, accs_f32);

            asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");


            flash::qk_gemm<Element, k_val - 16, 5>(q_reg[k_val - 16].data_128, k_lds_read_ptr, accs_f32);

            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");


            flash::qk_gemm<Element, k_val - 17, 5>(q_reg[k_val - 17].data_128, k_lds_read_ptr, accs_f32);

            asm volatile("s_barrier\n\t");

        }

        ScoresArr scores;
        float lmax = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int col = (i & 3) + g * 4 + (i >> 2) * 16;
            float sv = (is_tail && col >= rem_rows_bound) ? -INFINITY : (accs_f32[i & 3][i >> 2] * scale_log2e);
            scores(0, i) = sv;
            lmax = fmaxf(lmax, sv);
            m_since = fmaxf(m_since, sv);
        }
        if (is_boundary || m_ref == -INFINITY) {
            float l_add_prev = l_local;
            l_add_prev = l_add_prev + xor_shfl16(l_add_prev, lane_idx);
            l_add_prev = l_add_prev + xor_shfl32(l_add_prev, lane_idx);
            float rmax = fmaxf(m_since, xor_shfl16(m_since, lane_idx));
            rmax = fmaxf(rmax, xor_shfl32(rmax, lane_idx));
            float m_new_ref = fmaxf(m_ref, rmax);
            float alpha = (m_ref == -INFINITY) ? 0.f : __builtin_amdgcn_exp2f(m_ref - m_new_ref);
            l_i = (l_i + l_add_prev) * alpha;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                acco_f32[i].x *= alpha; acco_f32[i].y *= alpha; acco_f32[i].z *= alpha; acco_f32[i].w *= alpha;
            }
            m_ref = m_new_ref;
            l_local = 0.f;
            m_since = -INFINITY;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float pv = __builtin_amdgcn_exp2f(scores(0, i) - m_ref);
            scores(0, i) = pv;
            l_local += pv;
        }
        auto float2bf16 = [] (float s) -> uint16_t { uint32_t x = __builtin_bit_cast(unsigned, s); return
        (uint16_t)(x >> 16); };
        const index_t offset_kv_tile = (index_t)cur_row0 * (long long)d;
        Bf16_storage_x4 p[4];
        for (int i = 0; i < 4; i++)
        {
            p[i].data[0] = float2bf16(scores(0, i * 4));
            p[i].data[1] = float2bf16(scores(0, i * 4 + 1));
            p[i].data[2] = float2bf16(scores(0, i * 4 + 2));
            p[i].data[3] = float2bf16(scores(0, i * 4 + 3));
        }
        int row_offset_v[4];
        for (int i = 0; i < 4; i++)
        {
            row_offset_v[i] = calc_row_and_col_v(i);
        }
        // __syncthreads();
        // #if 1
        {
            constexpr int k_val = (0);
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, 0, block_idx, offset_k);
            buffer_load_lds_v(row_offset_v[k_val + 1], col_offset_v, k_val + 1, 0, block_idx, offset_k);
            buffer_load_lds_v(row_offset_v[k_val + 2], col_offset_v, k_val + 2, 0, block_idx, offset_k);
            buffer_load_lds_v(row_offset_v[k_val + 3], col_offset_v, k_val + 3, 0, block_idx, offset_k);
                            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");
                __builtin_amdgcn_sched_barrier(0);
            flash::pv_gemm<k_val, 0>(p[k_val + 0].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val, 1>(p[k_val + 0].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val, 2>(p[k_val + 0].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val, 3>(p[k_val + 0].data_64, v_lds_read_ptr, acco_f32);
                            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
                __builtin_amdgcn_sched_barrier(0);
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, 1, block_idx, offset_k);

            flash::pv_gemm<k_val + 1, 0>(p[k_val + 1].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val + 1, 1>(p[k_val + 1].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val + 1, 2>(p[k_val + 1].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val + 1, 3>(p[k_val + 1].data_64, v_lds_read_ptr, acco_f32);
                __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
                __builtin_amdgcn_sched_barrier(0);
            buffer_load_lds_v(row_offset_v[k_val + 1], col_offset_v, k_val + 1, 1, block_idx, offset_k);

            flash::pv_gemm<k_val + 2, 0>(p[k_val + 2].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val + 2, 1>(p[k_val + 2].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val + 2, 2>(p[k_val + 2].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val + 2, 3>(p[k_val + 2].data_64, v_lds_read_ptr, acco_f32);
                __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
                __builtin_amdgcn_sched_barrier(0);
            buffer_load_lds_v(row_offset_v[k_val + 2], col_offset_v, k_val + 2, 1, block_idx, offset_k);

            flash::pv_gemm<k_val + 3, 0>(p[k_val + 3].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val + 3, 1>(p[k_val + 3].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val + 3, 2>(p[k_val + 3].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<k_val + 3, 3>(p[k_val + 3].data_64, v_lds_read_ptr, acco_f32);
                __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
                __builtin_amdgcn_sched_barrier(0);
            buffer_load_lds_v(row_offset_v[k_val + 3], col_offset_v, k_val + 3, 1, block_idx, offset_k);

        }
        #define LOAD_V_AND_PV_GEMM(n) \
        {                                   \
            constexpr int k_val = (0);   \
            constexpr int n_val = (n);   \
            flash::pv_gemm<k_val, n_val * 4>(p[k_val + 0].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val, n_val * 4 + 1>(p[k_val + 0].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val, n_val * 4 + 2>(p[k_val + 0].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val, n_val * 4 + 3>(p[k_val + 0].data_64, v_lds_read_ptr, acco_f32);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
            buffer_load_lds_v(row_offset_v[k_val], col_offset_v, k_val, n_val + 1, block_idx, offset_k); \
            flash::pv_gemm<k_val + 1, n_val * 4>(p[k_val + 1].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val + 1, n_val * 4 + 1>(p[k_val + 1].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val + 1, n_val * 4 + 2>(p[k_val + 1].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val + 1, n_val * 4 + 3>(p[k_val + 1].data_64, v_lds_read_ptr, acco_f32);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
                buffer_load_lds_v(row_offset_v[k_val + 1], col_offset_v, k_val + 1, n_val + 1, block_idx, offset_k); \
            flash::pv_gemm<k_val + 2, n_val * 4>(p[k_val + 2].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val + 2, n_val * 4 + 1>(p[k_val + 2].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val + 2, n_val * 4 + 2>(p[k_val + 2].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val + 2, n_val * 4 + 3>(p[k_val + 2].data_64, v_lds_read_ptr, acco_f32);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
        buffer_load_lds_v(row_offset_v[k_val + 2], col_offset_v, k_val + 2, n_val + 1, block_idx, offset_k); \
            flash::pv_gemm<k_val + 3, n_val * 4>(p[k_val + 3].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val + 3, n_val * 4 + 1>(p[k_val + 3].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val + 3, n_val * 4 + 2>(p[k_val + 3].data_64, v_lds_read_ptr, acco_f32);  \
            flash::pv_gemm<k_val + 3, n_val * 4 + 3>(p[k_val + 3].data_64, v_lds_read_ptr, acco_f32);  \
                __builtin_amdgcn_sched_barrier(0); \
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");  \
                __builtin_amdgcn_sched_barrier(0); \
            buffer_load_lds_v(row_offset_v[k_val + 3], col_offset_v, k_val + 3, n_val + 1, block_idx, offset_k); \
        }
        LOAD_V_AND_PV_GEMM(1);
        LOAD_V_AND_PV_GEMM(2);
        {
            constexpr int n_val = (3);
            flash::pv_gemm<0, 12>(p[0].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<0, 13>(p[0].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<0, 14>(p[0].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<0, 15>(p[0].data_64, v_lds_read_ptr, acco_f32);
                __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
                __builtin_amdgcn_sched_barrier(0);

            flash::pv_gemm<1, 12>(p[1].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<1, 13>(p[1].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<1, 14>(p[1].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<1, 15>(p[1].data_64, v_lds_read_ptr, acco_f32);
                __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");
                __builtin_amdgcn_sched_barrier(0);

            flash::pv_gemm<2, 12>(p[2].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<2, 13>(p[2].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<2, 14>(p[2].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<2, 15>(p[2].data_64, v_lds_read_ptr, acco_f32);
                __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
                __builtin_amdgcn_sched_barrier(0);

            flash::pv_gemm<3, 12>(p[3].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<3, 13>(p[3].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<3, 14>(p[3].data_64, v_lds_read_ptr, acco_f32);
            flash::pv_gemm<3, 15>(p[3].data_64, v_lds_read_ptr, acco_f32);
                __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_barrier\n\t");
                __builtin_amdgcn_sched_barrier(0);
        }



    };

    for (int tile = 0; tile < n_full; ++tile) {
        const int tok_base = kv_start + tile * 64;
        const int page_id = BT[bt_row + tok_base / ps];
        const int cur_row0 = page_id * ps + (tok_base % ps);
        run_block(0, cur_row0, seq_len - tok_base, false, (tile % 8) == 0);
    }

    if (rem > 0) {
        const int tok_base = kv_start + n_full * 64;
        // Zero LDS staging so masked rows never contribute NaN bits to PV (0 * x).
        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        for (int idx = tid; idx < 10240; idx += 256) kv_lds[idx] = (__bf16)0;
        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        const int page_id = BT[bt_row + tok_base / ps];
        const int cur_row0 = page_id * ps + (tok_base % ps);
        run_block(0, cur_row0, rem, true, true);
    }

    l_local = l_local + xor_shfl16(l_local, lane_idx);
    l_local = l_local + xor_shfl32(l_local, lane_idx);
    l_i += l_local;
    const float inv_l = l_i > 0.f ? (1.f / l_i) : 0.f;
    const int out_h = h_glob;
    if (out_h < h_q) {
        if (out_direct) {
            GM u16 *obase = O + (long long)b_id * so_b + (long long)out_h * so_h;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int col = ni * 32 + g * 2 + j * 8;
                    u16 e0 = rne_bf16(acco_f32[ni * 2][j] * inv_l);
                    u16 e1 = rne_bf16(acco_f32[ni * 2 + 1][j] * inv_l);
                    unsigned packed = (unsigned)e0 | ((unsigned)e1 << 16);
                    *reinterpret_cast<GM unsigned *>(obase + col) = packed;
                }
            }
        } else {
            GM u16 *obase = O + (long long)s_id * so_s + (long long)b_id * so_b + (long long)out_h * so_h;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int col = ni * 32 + g * 2 + j * 8;
                    u16 e0 = rne_bf16(acco_f32[ni * 2][j] * inv_l);
                    u16 e1 = rne_bf16(acco_f32[ni * 2 + 1][j] * inv_l);
                    unsigned packed = (unsigned)e0 | ((unsigned)e1 << 16);
                    *reinterpret_cast<GM unsigned *>(obase + col) = packed;
                }
            }
            if (g == 0) {
                float lse = (l_i > 0.f) ? (__builtin_log2f(l_i) + m_ref) : -INFINITY;
                LSE[s_id * sl_s + b_id * sl_b + out_h] = lse;
            }
        }
    }
}
"""


def _load_tle_raw_modules():
    try:
        from triton._flagtree_backend import FLAGTREE_BACKEND

        if FLAGTREE_BACKEND != "hcu":
            return None, None
        import triton.experimental.tle as tle_pkg
        import triton.experimental.tle.language.raw as tle_raw
        from triton.experimental.tle.raw import dialect as tle_dialect
        from triton.experimental.tle.raw.hcu.runtime import HCUJITFunction  # noqa: F401

        if not tle_pkg.is_tle_supported(("raw.call",)) or not callable(tle_raw.call):
            return None, None
        return tle_raw, tle_dialect
    except Exception:
        return None, None


_TLE_RAW, _TLE_DIALECT = _load_tle_raw_modules()
_raw_main_kernel = None


def _materialize_hip_source() -> Path:
    digest = hashlib.sha256(_HIP_SRC.encode("utf-8")).hexdigest()[:16]
    candidates = (
        Path.home() / ".flaggems" / "tle_raw",
        Path(tempfile.gettempdir()) / "flaggems_vllm_tle_raw",
    )
    for cache_dir in candidates:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            hip_path = cache_dir / f"flash_mla_raw_{digest}.hip"
            if not hip_path.exists():
                tmp_path = cache_dir / f".flash_mla_raw_{digest}_{os.getpid()}.tmp"
                tmp_path.write_text(_HIP_SRC, encoding="utf-8")
                os.replace(tmp_path, hip_path)
            return hip_path
        except OSError:
            continue
    raise RuntimeError("Unable to materialize flash_mla TLE raw HIP fragment")


if _TLE_RAW is not None:
    _HIP_FRAGMENT_PATH = _materialize_hip_source()

    @_TLE_DIALECT(
        name="hip",
        file=_HIP_FRAGMENT_PATH,
        extern_func_name="MlaRawV2",
    )
    def _mla_raw_fragment(*_args): ...

    @triton.jit
    def _mla_raw_launcher(
        Q,
        Kv,
        BT,
        LENS,
        O,
        LSE,
        scale_log2e,
        split_len,
        h_q,
        d,
        dv,
        ps,
        sq_b,
        sq_h,
        sbt_b,
        so_s,
        so_b,
        so_h,
        sl_s,
        sl_b,
        num_splits,
        out_direct,
    ):
        _TLE_RAW.call(
            _mla_raw_fragment,
            [
                Q,
                Kv,
                BT,
                LENS,
                O,
                LSE,
                scale_log2e,
                split_len,
                h_q,
                d,
                dv,
                ps,
                sq_b,
                sq_h,
                sbt_b,
                so_s,
                so_b,
                so_h,
                sl_s,
                sl_b,
                num_splits,
                out_direct,
            ],
        )

    _raw_main_kernel = _mla_raw_launcher


@functools.lru_cache(maxsize=None)
def _is_gfx936(device_index: int) -> bool:
    try:
        props = torch.cuda.get_device_properties(device_index)
        arch = getattr(props, "gcnArchName", "") or ""
        return "gfx936" in str(arch)
    except Exception:
        return False


def _get_device_index(device: torch.device) -> int:
    return int(
        device.index if device.index is not None else torch.cuda.current_device()
    )


@functools.lru_cache(maxsize=None)
def _get_num_cus(device_index: int) -> int:
    try:
        return max(
            1, int(torch.cuda.get_device_properties(device_index).multi_processor_count)
        )
    except Exception:
        return 80


def _choose_num_splits(
    n_head_groups: int,
    b: int,
    max_seqlen_pad: int,
    block_size: int,
    device: torch.device,
) -> tuple[int, int]:
    align = math.lcm(64, block_size)
    # Calibrated cost model for the 4-warp BH=64 TLE raw kernel (~3 CTAs resident per CU).
    wave_slots = max(1, 3 * _get_num_cus(_get_device_index(device)))
    base_ctas = max(1, n_head_groups * b)
    best_ns, best_len, best_cost = (
        1,
        math.ceil(max_seqlen_pad / align) * align,
        float("inf"),
    )
    for ns in range(1, 65):
        split_len = math.ceil(math.ceil(max_seqlen_pad / ns) / align) * align
        nse = max(1, math.ceil(max_seqlen_pad / split_len))
        if nse > 64:
            continue
        tiles_per_split = math.ceil(split_len / 64)
        n_ctas = base_ctas * nse
        if n_ctas < wave_slots:
            waves = (wave_slots / n_ctas) ** 1.5
        else:
            waves = math.ceil(n_ctas / wave_slots)
        overhead = 0 if nse == 1 else 12 * nse
        cost = tiles_per_split * waves + overhead
        if cost < best_cost:
            best_ns, best_len, best_cost = nse, split_len, cost
    return best_ns, best_len


def _supports_raw(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
    causal,
) -> bool:
    if not (
        _raw_main_kernel is not None
        and causal is True
        and s_q == 1
        and h_kv == 1
        and d == 576
        and dv == 512
        and b > 0
        and h_q > 0
        and max_seqlen_pad > 0
        and block_size >= 64
        and (block_size % 64) == 0
        and q.dtype == torch.bfloat16
        and blocked_k.dtype == q.dtype
        and block_table.dtype == torch.int32
        and cache_seqlens.dtype == torch.int32
        and q.device.type == "cuda"
        and blocked_k.device == q.device
        and block_table.device == q.device
        and cache_seqlens.device == q.device
        and blocked_k.numel() // d < 2**31
        and block_table.numel() < 2**31
    ):
        return False
    if q.dim() == 4:
        if tuple(q.shape) != (b, s_q, h_q, d):
            return False
    elif q.dim() == 3:
        if tuple(q.shape) != (b * s_q, h_q, d):
            return False
    else:
        return False
    if block_table.dim() != 2 or block_table.shape[0] != b or block_table.shape[1] < 1:
        return False
    if cache_seqlens.dim() != 1 or cache_seqlens.shape[0] != b:
        return False
    return blocked_k.shape[-1] == d and blocked_k.shape[-2] == h_kv


@triton.jit
def flash_mla_splitk_combine_kernel(
    O_accum,
    LSE_accum,
    O,
    stride_oa_split,
    stride_oa_b,
    stride_oa_h,
    stride_lse_split,
    stride_lse_b,
    stride_o_b,
    stride_o_h,
    head_num,
    HEAD_DIM_V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b_id = tl.program_id(0)
    hb = tl.program_id(1)
    db = tl.program_id(2)

    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < head_num
    offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM_V

    max_lse = tl.full([BLOCK_H], value=float("-inf"), dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(
            LSE_accum + s * stride_lse_split + b_id * stride_lse_b + offs_h,
            mask=mask_h,
            other=float("-inf"),
        )
        max_lse = tl.maximum(max_lse, lse_s)

    safe_max = tl.where(max_lse != float("-inf"), max_lse, 0.0)

    sum_w = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(
            LSE_accum + s * stride_lse_split + b_id * stride_lse_b + offs_h,
            mask=mask_h,
            other=float("-inf"),
        )
        active = mask_h & (lse_s > float("-inf"))
        w = tl.where(active, tl.exp2(lse_s - safe_max), 0.0)
        sum_w += w
        o_s = tl.load(
            O_accum
            + s * stride_oa_split
            + b_id * stride_oa_b
            + offs_h[:, None] * stride_oa_h
            + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc += w[:, None] * o_s

    safe_sum = tl.where(sum_w > 0.0, sum_w, 1.0)
    out = acc / safe_sum[:, None]
    tl.store(
        O + b_id * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :],
        out.to(O.dtype.element_ty),
        mask=mask_h[:, None] & mask_d[None, :],
    )


def _launch_combine(o_accum, lse_accum, b, s_q, h_q, dv, num_splits):
    if num_splits == 1:
        return o_accum.view([b, s_q, h_q, dv])
    if num_splits <= 3:
        cbh, cbd, cnw = (
            _COMBINE_BLOCK_H_SMALL,
            _COMBINE_BLOCK_D_SMALL,
            _COMBINE_WARPS_SMALL,
        )
    else:
        cbh, cbd, cnw = (
            _COMBINE_BLOCK_H_LARGE,
            _COMBINE_BLOCK_D_LARGE,
            _COMBINE_WARPS_LARGE,
        )
    o = torch.empty([b * s_q, h_q, dv], dtype=o_accum.dtype, device=o_accum.device)
    grid_combine = (b, triton.cdiv(h_q, cbh), triton.cdiv(dv, cbd))
    flash_mla_splitk_combine_kernel[grid_combine](
        o_accum,
        lse_accum,
        o,
        o_accum.stride(0),
        o_accum.stride(1),
        o_accum.stride(2),
        lse_accum.stride(0),
        lse_accum.stride(1),
        o.stride(0),
        o.stride(1),
        h_q,
        HEAD_DIM_V=dv,
        NUM_SPLITS=num_splits,
        BLOCK_H=cbh,
        BLOCK_D=cbd,
        num_warps=cnw,
        num_stages=1,
    )
    return o.view([b, s_q, h_q, dv])


def _run_raw(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    d,
    dv,
):
    q_flat = q.contiguous().view([-1, h_q, d])
    kv_flat = blocked_k.contiguous().view([-1, d])
    bt_c = block_table.contiguous()
    lens_c = cache_seqlens.contiguous()

    n_head_groups = triton.cdiv(h_q, _BLOCK_H)
    num_splits, split_len = _choose_num_splits(
        n_head_groups, b, max_seqlen_pad, block_size, q.device
    )

    o_accum = torch.empty([num_splits, b, h_q, dv], dtype=q.dtype, device=q.device)
    lse_accum = torch.empty([num_splits, b, h_q], dtype=torch.float32, device=q.device)
    out = torch.empty([b * s_q, h_q, dv], dtype=q.dtype, device=q.device)
    direct = 1 if num_splits == 1 else 0
    o_ptr = out if direct else o_accum
    so_b = out.stride(0) if direct else o_accum.stride(1)

    sm_scale_log2e = (1.0 / math.sqrt(d)) * _LOG2E
    _raw_main_kernel[(n_head_groups, b, num_splits)](
        q_flat,
        kv_flat,
        bt_c,
        lens_c,
        o_ptr,
        lse_accum,
        sm_scale_log2e,
        split_len,
        h_q,
        d,
        dv,
        block_size,
        q_flat.stride(0),
        q_flat.stride(1),
        bt_c.stride(0),
        o_accum.stride(0),
        so_b,
        dv,
        lse_accum.stride(0),
        lse_accum.stride(1),
        num_splits,
        direct,
        num_warps=_NUM_WARPS,
        num_stages=1,
    )
    if direct:
        return out.view([b, s_q, h_q, dv])
    return _launch_combine(o_accum, lse_accum, b, s_q, h_q, dv, num_splits)


def flash_mla(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
    causal,
):
    """Hygon HCU MLA decode entry point."""
    logger.debug("GEMS_HYGON FLASH_MLA")
    if not _force_triton_flash_mla() and _supports_raw(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    ):
        with torch_device_fn.device(q.device):
            if _is_gfx936(_get_device_index(q.device)):
                try:
                    return _run_raw(
                        q,
                        block_table,
                        blocked_k,
                        max_seqlen_pad,
                        block_size,
                        b,
                        s_q,
                        cache_seqlens,
                        h_q,
                        d,
                        dv,
                    )
                except Exception as exc:
                    if isinstance(exc, torch.OutOfMemoryError):
                        raise
                    logger.warning(
                        "flash_mla TLE raw path failed, using generic: %s", exc
                    )

    return flash_mla_generic(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    )
