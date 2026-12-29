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

"""Hygon HCU (gfx936, BW1000) dense MLA decode with a compact TLE raw mmac kernel.

Fast path (bf16, d=576, dv=512, s_q=1, h_kv=1, causal=True, block_size multiple of 64):
- The main mmac loop stays in one compact TLE raw HIP ``__device__`` kernel (~250
  lines, down from ~585) because non-raw TLE / pure Triton ``tl.dot`` alternatives
  were measured at ~0.23-0.30x of vendor-native latency on this FlagTree HCU build
  due to LDS layout-conversion barriers and register spills. The raw body uses
  direct global-to-LDS ``buffer_load ... lds`` DMA for K and V, ``v_mmac`` QK/PV from
  LDS, and periodic-rescale online softmax; host split-KV selection and the combine
  kernel remain plain Triton/Python.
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
// Compact MLA mmac/DMA device kernel; K and V share a 20 KiB LDS staging buffer.
#include <stdint.h>
typedef __bf16 bf16_t;
typedef float v4f __attribute__((ext_vector_type(4)));
typedef unsigned short u16;
typedef unsigned int u32;
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef bf16_t bf16x8 __attribute__((ext_vector_type(8)));
typedef bf16_t bf16x4 __attribute__((ext_vector_type(4)));
#define GM __attribute__((address_space(1)))
#define AS3 __attribute__((address_space(3)))

static __shared__ bf16_t kv_lds[10240]; // 20 KiB: 5 K slots or 4 V slots

union Bf16x8 { bf16x8 v8; bf16x4 v4[2]; u16 u[8]; };
union Bf16x4 { bf16x4 v4; u16 u[4]; };

__device__ __forceinline__ void qk_gemm(const Bf16x8& q, bf16_t* k_lds_rd, int slot_k, v4f* acc) {
    bf16_t* base = k_lds_rd + slot_k * (64 * 32);
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        Bf16x8 kr;
        kr.v8 = *reinterpret_cast<bf16x8*>(base + n * (16 * 32));
        acc[n] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q.v4[0], kr.v4[0], acc[n]);
        acc[n] = __builtin_amdgcn_mmac_f32_16x16x16bf16(q.v4[1], kr.v4[1], acc[n]);
    }
}

template<int k_idx, int n_idx>
__device__ __forceinline__ void pv_gemm(bf16x4 p, int v_lds_ptr, v4f* acco) {
    Bf16x8 vr;
    vr.v8 = __builtin_amdgcn_ds_read_m32x16f16_alt(
        (__fp16 AS3*)(size_t)v_lds_ptr, k_idx * (16 * 128 * 2) + (n_idx % 4) * (16 * 32 * 2));
    acco[n_idx * 2]     = __builtin_amdgcn_mmac_f32_16x16x16bf16(p, vr.v4[0], acco[n_idx * 2]);
    acco[n_idx * 2 + 1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p, vr.v4[1], acco[n_idx * 2 + 1]);
}
#define PV_ROW(K, NB) \
    pv_gemm<K, NB * 4 + 0>(p[K].v4, v_lds_rd, acco); \
    pv_gemm<K, NB * 4 + 1>(p[K].v4, v_lds_rd, acco); \
    pv_gemm<K, NB * 4 + 2>(p[K].v4, v_lds_rd, acco); \
    pv_gemm<K, NB * 4 + 3>(p[K].v4, v_lds_rd, acco);
// Direct global-to-LDS DMA of one 8-bf16 slice per lane (m0 selects LDS slot).
__device__ __forceinline__ void dma_slice(
    u32 lds_byte_addr, u32 row_idx, u32 col_byte, GM const bf16_t* tile_kv,
    int row_stride_b, u32 soff, int num_rows)
{
    struct { u32 lo, hi; } pw;
    *(uint64_t*)&pw = reinterpret_cast<uint64_t>(tile_kv);
    pw.hi |= ((u32)row_stride_b << 16) | 0x40000000u;
    u32x4 rsrc = {(u32)__builtin_amdgcn_readfirstlane(pw.lo),
                  (u32)__builtin_amdgcn_readfirstlane(pw.hi), (u32)num_rows, 0x00020000u};
    u32x2 vaddr = {row_idx, col_byte};
    asm volatile(
        "s_mov_b32 m0, %1 \n\t"
        "s_nop 0 \n\t"
        "buffer_load_dwordx4 %0, %2, %3 , idxen offen  offset:0, lds \n"
        :: "v"(vaddr), "s"(lds_byte_addr), "s"(rsrc), "s"(soff) :);
}
#define WAIT_VMCNT(N) asm volatile("s_waitcnt vmcnt(" #N ") \n\t s_barrier\n\t" ::: "memory")

__device__ __forceinline__ float shfl_xor(float v, int lane, int m) {
    int r = __builtin_amdgcn_ds_bpermute(((lane ^ m) & 63) << 2, __builtin_bit_cast(int, v));
    return __builtin_bit_cast(float, r);
}
__device__ __forceinline__ u16 rne_bf16(float x) {
    unsigned u = __builtin_bit_cast(unsigned, x);
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ void MlaDenseMmac(
    GM const u16 *Q, GM const u16 *Kv_raw, GM const int *BT, GM const int *LENS,
    GM u16 *O, GM float *LSE,
    float scale_log2e, int split_len, int h_q, int d, int dv, int ps,
    int sq_b, int sq_h, int sbt_b, int so_s, int so_b, int so_h, int sl_s, int sl_b,
    int num_splits, int out_direct)
{
    (void)dv; (void)num_splits;
    const int m_id = blockIdx.x, b_id = blockIdx.y, s_id = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 63, warp = tid >> 6;
    const int m_local = lane & 15, g = lane >> 4;
    const int h_glob = m_id * 64 + warp * 16 + m_local;
    const int lds_base = (u32)(size_t)kv_lds;
    GM const bf16_t* kv_base = (GM const bf16_t*)Kv_raw;

    // Per-lane K LDS read pointer (swizzled) and K/V DMA coordinates.
    const int k_row = lane % 16;
    bf16_t* k_lds_rd = kv_lds + k_row * 32 + ((((k_row / 2) ^ (lane / 16)) & 3) * 8);
    const int k_row_dma = (lane / 4) * 4 + warp;
    const int k_col_dma_b = (((lane / 8) ^ (lane % 8)) % 4) * 16;
    const int v_lds_rd = (int)(size_t)(kv_lds + lane * 8);
    const int v_col_dma_b = ((lane % 4) * 8 + warp * 32) * 2;

    // Preload Q into mmac A fragments (18 chunks x 32 columns).
    Bf16x8 q_frag[18];
    GM const bf16_t* qbase = (GM const bf16_t*)Q + (long long)b_id * sq_b + (long long)h_glob * sq_h;
    #pragma unroll
    for (int i = 0; i < 18; ++i) {
        if (h_glob < h_q) q_frag[i].v8 = *reinterpret_cast<GM const bf16x8*>(qbase + (lane / 16) * 8 + i * 32);
        else { for (int e = 0; e < 8; ++e) q_frag[i].u[e] = 0; }
    }

    v4f acco[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acco[i] = (v4f){0.f, 0.f, 0.f, 0.f};
    float m_ref = -INFINITY, l_i = 0.f, l_local = 0.f, m_since = -INFINITY;

    auto run_block = [&](int cur_row0, int rem_rows_bound, bool is_tail, bool is_boundary) {
        GM const bf16_t* tile_kv = kv_base + (long long)cur_row0 * d;
        // K chunk -> LDS slot (k_chunk % 5); V batch n_batch reads 128 V columns per batch.
        auto load_k = [&](int k_chunk) {
            u32 lds = (u32)lds_base + warp * 1024 + (k_chunk % 5) * 4096;
            dma_slice(lds, k_row_dma, k_col_dma_b, tile_kv, d * 2, k_chunk * 64, rem_rows_bound);
        };
        auto load_v = [&](int k_sub, int n_batch) {
            u32 lds = (u32)lds_base + warp * 1024 + k_sub * 4096;
            dma_slice(lds, (lane / 4) + k_sub * 16, v_col_dma_b, tile_kv, d * 2, n_batch * 256, rem_rows_bound);
        };

        v4f accq[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) accq[i] = (v4f){0.f, 0.f, 0.f, 0.f};

        // QK software pipeline over 18 column chunks (17..0), 5 LDS slots.
        #pragma unroll
        for (int c = 17; c >= 13; --c) load_k(c);
        WAIT_VMCNT(4);
        qk_gemm(q_frag[17], k_lds_rd, 2, accq);
        WAIT_VMCNT(3);
        #pragma unroll
        for (int c = 16; c >= 4; --c) {
            load_k(c - 4);
            qk_gemm(q_frag[c], k_lds_rd, c % 5, accq);
            WAIT_VMCNT(3);
        }
        qk_gemm(q_frag[3], k_lds_rd, 3, accq);
        WAIT_VMCNT(2);
        qk_gemm(q_frag[2], k_lds_rd, 2, accq);
        WAIT_VMCNT(1);
        qk_gemm(q_frag[1], k_lds_rd, 1, accq);
        WAIT_VMCNT(0);
        qk_gemm(q_frag[0], k_lds_rd, 0, accq);
        asm volatile("s_barrier");

        // Online softmax (fixed rescale cadence P=8) and bf16 P fragments.
        float svals[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int col = (i & 3) + g * 4 + (i >> 2) * 16;
            float sv = (is_tail && col >= rem_rows_bound) ? -INFINITY : (accq[i & 3][i >> 2] * scale_log2e);
            svals[i] = sv;
            m_since = fmaxf(m_since, sv);
        }
        if (is_boundary || m_ref == -INFINITY) {
            l_local += shfl_xor(l_local, lane, 16);
            l_local += shfl_xor(l_local, lane, 32);
            float rmax = fmaxf(m_since, shfl_xor(m_since, lane, 16));
            rmax = fmaxf(rmax, shfl_xor(rmax, lane, 32));
            float m_new = fmaxf(m_ref, rmax);
            float alpha = (m_ref == -INFINITY) ? 0.f : __builtin_amdgcn_exp2f(m_ref - m_new);
            l_i = (l_i + l_local) * alpha;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                acco[i].x *= alpha; acco[i].y *= alpha; acco[i].z *= alpha; acco[i].w *= alpha;
            }
            m_ref = m_new;
            l_local = 0.f;
            m_since = -INFINITY;
        }
        Bf16x4 p[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float pv = __builtin_amdgcn_exp2f(svals[k * 4 + j] - m_ref);
                l_local += pv;
                p[k].u[j] = (u16)(__builtin_bit_cast(unsigned, pv) >> 16);
            }
        }

        // PV pipeline: V in 4 batches of 128 columns (4 x 4 KiB k-subslots).
        auto pv_sync = [&](int n) {
            __builtin_amdgcn_sched_barrier(0);
            if (n == 3) asm volatile("s_waitcnt vmcnt(3) \n\t s_barrier\n\t");
            else asm volatile("s_waitcnt vmcnt(2) \n\t s_barrier\n\t");
            __builtin_amdgcn_sched_barrier(0);
        };
        #pragma unroll
        for (int k = 0; k < 4; ++k) load_v(k, 0);
        pv_sync(3);
        PV_ROW(0, 0)
        pv_sync(2); load_v(0, 1); PV_ROW(1, 0)
        pv_sync(2); load_v(1, 1); PV_ROW(2, 0)
        pv_sync(2); load_v(2, 1); PV_ROW(3, 0)
        pv_sync(2); load_v(3, 1);
#define PV_K_STEP(K, NB, NEXT) PV_ROW(K, NB) pv_sync(2); load_v(K, NEXT);
#define PV_STEPPED(NB, NEXT) PV_K_STEP(0, NB, NEXT) PV_K_STEP(1, NB, NEXT) PV_K_STEP(2, NB, NEXT) PV_K_STEP(3, NB, NEXT)
        PV_STEPPED(1, 2)
        PV_STEPPED(2, 3)
        PV_ROW(0, 3)
        pv_sync(2);
        PV_ROW(1, 3)
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(1) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        PV_ROW(2, 3)
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        PV_ROW(3, 3)
        asm volatile("s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
    };

    const int seq_len = LENS[b_id];
    const int kv_start = s_id * split_len;
    int kv_end = kv_start + split_len;
    if (kv_end > seq_len) kv_end = seq_len;
    const int n_tok = kv_end > kv_start ? (kv_end - kv_start) : 0;
    const int n_full = n_tok >> 6;
    const int rem = n_tok & 63;
    const int bt_row = b_id * sbt_b;

    for (int tile = 0; tile < n_full; ++tile) {
        const int tok_base = kv_start + tile * 64;
        const int cur_row0 = BT[bt_row + tok_base / ps] * ps + (tok_base % ps);
        run_block(cur_row0, seq_len - tok_base, false, (tile % 8) == 0);
    }
    if (rem > 0) {
        const int tok_base = kv_start + n_full * 64;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        for (int i = tid; i < 10240; i += 256) kv_lds[i] = (bf16_t)0;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        const int cur_row0 = BT[bt_row + tok_base / ps] * ps + (tok_base % ps);
        run_block(cur_row0, rem, true, true);
    }

    l_local += shfl_xor(l_local, lane, 16);
    l_local += shfl_xor(l_local, lane, 32);
    l_i += l_local;
    const float inv_l = l_i > 0.f ? (1.f / l_i) : 0.f;
    if (h_glob < h_q) {
        long long row_off = out_direct ? ((long long)b_id * so_b + (long long)h_glob * so_h)
                                       : ((long long)s_id * so_s + (long long)b_id * so_b + (long long)h_glob * so_h);
        GM u16* obase = O + row_off;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col = ni * 32 + g * 2 + j * 8;
                u16 e0 = rne_bf16(acco[ni * 2][j] * inv_l);
                u16 e1 = rne_bf16(acco[ni * 2 + 1][j] * inv_l);
                *reinterpret_cast<GM unsigned*>(obase + col) = (unsigned)e0 | ((unsigned)e1 << 16);
            }
        }
        if (!out_direct && g == 0) {
            LSE[s_id * sl_s + b_id * sl_b + h_glob] = (l_i > 0.f) ? (__builtin_log2f(l_i) + m_ref) : -INFINITY;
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
        extern_func_name="MlaDenseMmac",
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
