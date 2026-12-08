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

// MODEL1 (584 B/token) and V32 (656 B/token) sparse FP8 decode cores for
// MetaX C550 (xcore1000), linked into Triton kernels via extern_libs.
//
// Both entry points use 512 threads (8 waves of 64 lanes) per partition:
// - Loader role (n = t >> 5, sub = t & 31) reads 2 values per 64-wide group of
//   token n, dequantizes e4m3 pairs to BF16, and writes XOR-swizzled shared
//   memory tiles free of bank conflicts.
// - Waves w and w + 4 own heads 16 * (w & 3) .. +15 and output/NoPE columns
//   256 * (w >> 2) .. +255 (and RoPE columns 32 * (w >> 2) .. +31 for V32).
#include <maca.h>
#include <math.h>

typedef float float4_ __attribute__((ext_vector_type(4)));
typedef float float2_ __attribute__((ext_vector_type(2)));
typedef unsigned int uint2_ __attribute__((ext_vector_type(2)));
typedef unsigned int uint4_ __attribute__((ext_vector_type(4)));
typedef int int4_ __attribute__((ext_vector_type(4)));

namespace {

constexpr int HEADS = 64;
constexpr int DIM = 512;
constexpr int NOPE_M1 = 448;
constexpr int GROUPS_M1 = NOPE_M1 / 64;
constexpr int GROUPS_V32 = DIM / 64;
constexpr int TOKEN_BYTES_M1 = 576;
constexpr int TOKEN_BYTES_V32 = 656;
constexpr int SCALE_OFF_V32 = 512;
constexpr int ROPE_OFF_V32 = 528;
constexpr int BLOCK = 16;
constexpr int Q_STEPS = DIM / 16 / 2;  // 16 k-steps per wave's 256-col half
constexpr int ACC_TILES = 16;
constexpr int DEQUANT_FROM = 2, DEQUANT_QK = 5, SCORES_AT = 8;
static_assert(DEQUANT_FROM + 2 * (DEQUANT_QK - 1) < Q_STEPS && GROUPS_M1 - DEQUANT_QK <= 4, "");
static_assert(GROUPS_V32 - DEQUANT_QK <= 4, "");
constexpr float LN2 = 0.6931471805599453f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr unsigned long long FULL_WAVE_MASK = ~0ULL;
constexpr int INFO_LAST = 1, INFO_WHOLE = 2, INFO_MAIN = 4;

__device__ __forceinline__ float4_ mma(uint2_ a, uint2_ b, float4_ c) {
    return __builtin_mxc_mma_16x16x16bf16(b, a, c);
}

// Barrier on shared-memory accesses only (outstanding global loads go on).
__device__ __forceinline__ void block_sync() {
    __builtin_mxc_arrive_bsmcnt(0);
    __builtin_mxc_barrier_ex(2);
}

__device__ __forceinline__ unsigned perm(unsigned hi, unsigned lo, unsigned selector) {
    return __builtin_mxc_byte_perm(hi, lo, selector);
}

__device__ __forceinline__ unsigned bf16_pack(float lo, float hi) {
    auto v = __builtin_mxc_cvt_pk_f32tobf16((float2_){lo, hi});
    return *(unsigned *)&v;
}

__device__ __forceinline__ unsigned bf16_pack_fast(float lo, float hi) {
    return perm(__float_as_uint(hi) + 0x8000u, __float_as_uint(lo) + 0x8000u, 0x07060302);
}

// 2^x via hardware instruction; results below 2^-126 flush to zero.
__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("exp_f32 %0, %1" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ bool wave_any(bool pred) {
    return __any_sync(FULL_WAVE_MASK, pred);
}

__device__ __forceinline__ float wave_shfl_xor(float v, int mask) {
    return __shfl_xor_sync(FULL_WAVE_MASK, v, mask, 64);
}

__device__ __forceinline__ int wave_shfl_xor(int v, int mask) {
    return __shfl_xor_sync(FULL_WAVE_MASK, v, mask, 64);
}

// Two e4m3 bytes (low 16 bits of w) times power-of-two 2^(e - 127) as packed BF16.
__device__ __forceinline__ unsigned dequant_pair_pow2(unsigned w, unsigned e) {
    float2_ x = {__uint_as_float((w << 20) & 0x07F00000u), __uint_as_float((w << 12) & 0x07F00000u)};
    x = __builtin_mxc_pk_mul_f32(x, (float2_){0x1p120f, 0x1p120f});
    const float scale = __uint_as_float(e << 23);
    x = __builtin_mxc_pk_mul_f32(x, (float2_){scale, scale});
    const unsigned magnitude = perm(__float_as_uint(x[1]), __float_as_uint(x[0]), 0x07060302);
    return (perm(w, w, 0x01000000) & 0x80008000u) | magnitude;
}

// Two e4m3 bytes (low or high half of w) scaled by FP32 into packed BF16.
// Uses two pk_mul_f32 steps (overflow-safe for any FP32 scale up to FLT_MAX);
// Trunc=true is bit-exact for ue8m0 power-of-two scales, while Trunc=false adds
// 0x8000u for <= 0.5 BF16 ULP rounding. (Note: __builtin_mxc_cvt_pk_f8tobf16 is
// low-throughput on xcore1000 and regresses V32/MODEL1 by >50%.)
template <bool High, bool Trunc>
__device__ __forceinline__ unsigned dequant_pair_v32(unsigned w, float scale) {
    float2_ x = High
        ? (float2_){__uint_as_float((w << 4) & 0x07F00000u), __uint_as_float((w >> 4) & 0x07F00000u)}
        : (float2_){__uint_as_float((w << 20) & 0x07F00000u), __uint_as_float((w << 12) & 0x07F00000u)};
    x = __builtin_mxc_pk_mul_f32(x, (float2_){0x1p120f, 0x1p120f});
    x = __builtin_mxc_pk_mul_f32(x, (float2_){scale, scale});
    const unsigned u0 = __float_as_uint(x[0]) + (Trunc ? 0u : 0x8000u);
    const unsigned u1 = __float_as_uint(x[1]) + (Trunc ? 0u : 0x8000u);
    const unsigned magnitude = perm(u1, u0, 0x07060302);
    const unsigned signs = perm(w, w, High ? 0x03020200u : 0x01000000u) & 0x80008000u;
    return signs ^ magnitude;
}

#define GLOBAL __attribute__((address_space(1)))
template <typename T> __device__ __forceinline__ const GLOBAL T *global(const void *p) {
    return (const GLOBAL T *)(__UINTPTR_TYPE__)p;
}

__device__ __forceinline__ int uniform(int x) { return __builtin_mxc_readfirstlane(x); }
__device__ __forceinline__ float uniform(float x) { return __int_as_float(uniform(__float_as_int(x))); }
__device__ __forceinline__ long long uniform(long long x) {
    const unsigned lo = (unsigned)uniform((int)x), hi = (unsigned)uniform((int)(x >> 32));
    return (long long)((unsigned long long)hi << 32 | lo);
}

__device__ __forceinline__ void update_softmax(
    const float scores[4], float lane_max, float &m, float &l, float4_ acc[ACC_TILES], float p[4]) {
    if (wave_any(lane_max > m + 8.f)) {
        float tile_max = fmaxf(lane_max, wave_shfl_xor(lane_max, 16));
        tile_max = fmaxf(tile_max, wave_shfl_xor(tile_max, 32));
        const bool raise = tile_max > m + 8.f;
        const float alpha = raise ? exp2f(m - tile_max) : 1.f;
        m = raise ? tile_max : m;
        l *= alpha;
#pragma unroll
        for (int j = 0; j < ACC_TILES; ++j)
            acc[j] *= alpha;
    }
    const float m_safe = m == -INFINITY ? 0.f : m;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = fast_exp2(scores[i] - m_safe);
        l += p[i];
    }
}

__device__ __forceinline__ void init_v_base(int v_base[4], int row, int group, int column0) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v_base[i] = (4 * group + i) * DIM + ((16 * (row & 3) + 4 * (row >> 2)) ^ (((4 * group + i) & 7) << 3)) + column0;
}

template <typename AfterQ>
__device__ __forceinline__ void accumulate_pv(
    const unsigned short *k_tile, const int v_base[4], const float p[4], float4_ acc[ACC_TILES], AfterQ after_q) {
    const uint2_ p_frag = {bf16_pack_fast(p[0], p[1]), bf16_pack_fast(p[2], p[3])};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint2_ x0 = *(const uint2_ *)(k_tile + v_base[0] + 64 * q);
        const uint2_ x1 = *(const uint2_ *)(k_tile + v_base[1] + 64 * q);
        const uint2_ x2 = *(const uint2_ *)(k_tile + v_base[2] + 64 * q);
        const uint2_ x3 = *(const uint2_ *)(k_tile + v_base[3] + 64 * q);
        const uint2_ f0 = {perm(x1.x, x0.x, 0x05040100), perm(x3.x, x2.x, 0x05040100)};
        const uint2_ f1 = {perm(x1.x, x0.x, 0x07060302), perm(x3.x, x2.x, 0x07060302)};
        const uint2_ f2 = {perm(x1.y, x0.y, 0x05040100), perm(x3.y, x2.y, 0x05040100)};
        const uint2_ f3 = {perm(x1.y, x0.y, 0x07060302), perm(x3.y, x2.y, 0x07060302)};
        acc[4 * q] = mma(p_frag, f0, acc[4 * q]);
        acc[4 * q + 1] = mma(p_frag, f1, acc[4 * q + 1]);
        acc[4 * q + 2] = mma(p_frag, f2, acc[4 * q + 2]);
        acc[4 * q + 3] = mma(p_frag, f3, acc[4 * q + 3]);
        after_q(q);
    }
}

__device__ __forceinline__ void flush_request_output(
    int b, bool is_whole, long long split_slot, int head, int group, int wave, int column0,
    long long out_ptr, long long lse_ptr, long long partial_ptr, long long partial_lse_ptr,
    long long sink_ptr, float sink_value, float &m, float &l, float4_ acc[ACC_TILES]) {
    l += wave_shfl_xor(l, 16);
    l += wave_shfl_xor(l, 32);
    const bool nonempty = l > 0.f;
    float factor = nonempty ? 1.f / l : 0.f;
    const float log2_sum = nonempty ? m + log2f(l) : -INFINITY;
    float lse_value = log2_sum;
    long long out_index;
    if (is_whole) {
        const float natural = nonempty ? log2_sum * LN2 : INFINITY;
        if (sink_ptr)
            factor *= sink_value == INFINITY ? 0.f : 1.f / (1.f + exp2f((sink_value - natural) * LOG2E));
        lse_value = natural;
        out_index = (long long)b * HEADS + head;
    } else {
        out_index = split_slot * HEADS + head;
    }
    if (group == 0 && wave < 4)
        ((float *)(is_whole ? lse_ptr : partial_lse_ptr))[out_index] = lse_value;
    unsigned short *out_row = (unsigned short *)(is_whole ? out_ptr : partial_ptr) + out_index * DIM + column0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float4_ v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] = (float4_){acc[4 * q][i], acc[4 * q + 1][i], acc[4 * q + 2][i], acc[4 * q + 3][i]} * factor;
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const bool odd = group & 1;
            const uint2_ w0 = {bf16_pack(v[i][0], v[i][1]), bf16_pack(v[i][2], v[i][3])};
            const uint2_ w1 = {bf16_pack(v[i + 1][0], v[i + 1][1]), bf16_pack(v[i + 1][2], v[i + 1][3])};
            const uint2_ send = odd ? w0 : w1, mine = odd ? w1 : w0;
            const uint2_ got = {(unsigned)wave_shfl_xor((int)send.x, 16),
                                (unsigned)wave_shfl_xor((int)send.y, 16)};
            *(uint4_ *)(out_row + 64 * q + 16 * (i + odd) + 8 * (group >> 1)) =
                odd ? (uint4_){got.x, got.y, mine.x, mine.y} : (uint4_){mine.x, mine.y, got.x, got.y};
        }
        asm volatile("" ::: "memory");
    }
    m = -INFINITY;
    l = 0.f;
#pragma unroll
    for (int j = 0; j < ACC_TILES; ++j)
        acc[j] = (float4_){0.f, 0.f, 0.f, 0.f};
}

// ============================================================================
// MODEL1 layout helpers (584 bytes/token, page-oriented scales)
// ============================================================================

struct CachesM1 {
    const unsigned char *cache;
    long long page_stride;
    int page_shift;
    const unsigned char *extra_cache;
    long long extra_page_stride;
    int extra_page_shift;
};

struct LoadedM1 {
    unsigned nope[GROUPS_M1];
    unsigned rope;
    unsigned scale_lo, scale_hi;
    int valid;
};

__device__ __forceinline__ LoadedM1 load_token_m1(const CachesM1 &c, int token, int info, int sub) {
    LoadedM1 v;
    v.valid = token >= 0;
    const unsigned safe = v.valid ? (unsigned)token : 0u;
    auto from = [&](const unsigned char *cache, long long page_stride, int page_shift) {
        const unsigned shift = (unsigned)page_shift & 31u;
        const unsigned page = safe >> shift, slot = safe & ((1u << shift) - 1u);
        const unsigned char *page_base = cache + (unsigned long long)page * (unsigned long long)page_stride;
        const unsigned char *data = page_base + (slot * TOKEN_BYTES_M1 + 2 * sub);
#pragma unroll
        for (int k = 0; k < GROUPS_M1; ++k)
            v.nope[k] = *global<unsigned short>(data + 64 * k);
        v.rope = *global<unsigned>(data + NOPE_M1 + 2 * sub);
        const uint2_ scales = *global<uint2_>(page_base + ((TOKEN_BYTES_M1 << shift) + slot * 8));
        v.scale_lo = scales.x;
        v.scale_hi = scales.y;
    };
    if (uniform(info) & INFO_MAIN) {
        asm volatile("");
        from(c.cache, c.page_stride, c.page_shift);
    } else {
        asm volatile("");
        from(c.extra_cache, c.extra_page_stride, c.extra_page_shift);
    }
    return v;
}

__device__ __forceinline__ void masked_m1(LoadedM1 &v) {
    v.rope = v.valid ? v.rope : 0u;
    v.scale_lo = v.valid ? v.scale_lo : 0u;
    v.scale_hi = v.valid ? v.scale_hi : 0u;
}

__device__ __forceinline__ unsigned dequant_group_m1(const LoadedM1 &v, int k) {
    const unsigned e = ((k < 4 ? v.scale_lo : v.scale_hi) >> (8 * (k & 3))) & 255u;
    return dequant_pair_pow2(v.nope[k], e);
}

struct WordsM1 {
    unsigned w[GROUPS_M1 + 1];
};

// ============================================================================
// V32 layout helpers (656 bytes/token: 512 FP8 + 4 FP32 scales + 64 BF16 RoPE)
// ============================================================================

// Each loader thread (sub in 0..31) owns 16 contiguous FP8 NoPE bytes belonging
// to a single 128-element scale group (sub >> 3). RoPE is loaded directly via
// L1-cached uint4_ reads inside mla_partition_v32 so all 64 KB LDS hold the
// 3-buffer NoPE + 2-buffer score exchange (1 block_sync per tile).
struct LoadedV32 {
    uint4_ nope;
    float scale;
    int valid;
};

struct PairU4 {
    uint4_ a, b;
};

template <bool Contiguous>
__device__ __forceinline__ const unsigned char *token_ptr_v32(
    const unsigned char *cache, long long page_stride, int page_shift, unsigned safe) {
    if (Contiguous) {
        return cache + (unsigned long long)safe * (unsigned long long)TOKEN_BYTES_V32;
    } else {
        const unsigned shift = (unsigned)page_shift & 31u;
        const unsigned page = safe >> shift, slot = safe & ((1u << shift) - 1u);
        return cache + (unsigned long long)page * (unsigned long long)page_stride +
               (unsigned long long)slot * TOKEN_BYTES_V32;
    }
}

template <bool Contiguous>
__device__ __forceinline__ LoadedV32 load_nope_v32(
    const unsigned char *cache, long long page_stride, int page_shift, unsigned cap_u, int token, int sub) {
    LoadedV32 v;
    v.valid = (unsigned)token < cap_u;
    const unsigned char *tok_base =
        token_ptr_v32<Contiguous>(cache, page_stride, page_shift, v.valid ? (unsigned)token : 0u);
    v.nope = *global<uint4_>(tok_base + 16 * sub);
    v.scale = *global<float>(tok_base + SCALE_OFF_V32 + 4 * (sub >> 3));
    return v;
}

template <bool Contiguous>
__device__ __forceinline__ uint4_ load_rope_v32(
    const unsigned char *cache, long long page_stride, int page_shift, unsigned cap_u, int token, int rope_off_bytes) {
    const bool ok = (unsigned)token < cap_u;
    const unsigned char *tok_base =
        token_ptr_v32<Contiguous>(cache, page_stride, page_shift, ok ? (unsigned)token : 0u);
    const uint4_ r = *global<uint4_>(tok_base + rope_off_bytes);
    return ok ? r : (uint4_){0u, 0u, 0u, 0u};
}

template <bool Trunc>
__device__ __forceinline__ unsigned dequant_group_v32(const LoadedV32 &v, int k) {
    const unsigned word = (k < 2) ? v.nope.x : ((k < 4) ? v.nope.y : ((k < 6) ? v.nope.z : v.nope.w));
    return (k & 1) ? dequant_pair_v32<true, Trunc>(word, v.scale)
                   : dequant_pair_v32<false, Trunc>(word, v.scale);
}

}  // namespace

// MODEL1 expects callers (Python wrapper) to pass indices already validated or
// within capacity (negative values denote masked entries). Keeping bounds
// checks out of the 3-buffer inner pipeline preserves full register occupancy
// (~206 regs, 0 spills) and avoids the +22% stall on extra_topk=8192.
extern "C" __device__ __attribute__((used, always_inline)) float mla_partition(
    long long q_ptr, long long cache_ptr, long long page_stride, int page_shift,
    long long extra_cache_ptr, long long extra_page_stride, int extra_page_shift,
    long long indices_ptr, int topk, long long extra_indices_ptr, int extra_topk,
    long long lengths_ptr, long long extra_lengths_ptr, int has_extra,
    long long metadata_ptr, long long partial_ptr, long long partial_lse_ptr,
    long long out_ptr, long long lse_ptr, long long sink_ptr, float scale_log2, int batch, int part) {
    q_ptr = uniform(q_ptr);
    cache_ptr = uniform(cache_ptr);
    page_stride = uniform(page_stride);
    page_shift = uniform(page_shift);
    extra_cache_ptr = uniform(extra_cache_ptr);
    extra_page_stride = uniform(extra_page_stride);
    extra_page_shift = uniform(extra_page_shift);
    indices_ptr = uniform(indices_ptr);
    topk = uniform(topk);
    extra_indices_ptr = uniform(extra_indices_ptr);
    extra_topk = uniform(extra_topk);
    lengths_ptr = uniform(lengths_ptr);
    extra_lengths_ptr = uniform(extra_lengths_ptr);
    has_extra = uniform(has_extra);
    metadata_ptr = uniform(metadata_ptr);
    partial_ptr = uniform(partial_ptr);
    partial_lse_ptr = uniform(partial_lse_ptr);
    out_ptr = uniform(out_ptr);
    lse_ptr = uniform(lse_ptr);
    sink_ptr = uniform(sink_ptr);
    scale_log2 = uniform(scale_log2);
    batch = uniform(batch);
    part = uniform(part);

    __shared__ unsigned short k_tiles[3][BLOCK * DIM];
    __shared__ float4_ s_exchange[2][512];

    const int t = threadIdx.x;
    const int lane = t & 63, wave = t >> 6;
    const int row = lane & 15, group = lane >> 4;
    const int head = 16 * (wave & 3) + row;
    const int column0 = 256 * (wave >> 2);
    const int n = t >> 5, sub = t & 31;

    const int *metadata = (const int *)metadata_ptr + part * 8;
    const int first = metadata[0];
    if (first >= batch)
        return 0.f;
    const int first_tile = metadata[1], last = metadata[2], last_tile = metadata[3];
    const int first_split = metadata[4], last_split = metadata[7];
    if (last < first)
        return 0.f;
    const int *lengths = (const int *)lengths_ptr;
    const int *extra_lengths = (const int *)extra_lengths_ptr;
    const int *main_ids = (const int *)indices_ptr;
    const int *extra_ids = (const int *)extra_indices_ptr;
    const float *sink = (const float *)sink_ptr;
    const CachesM1 caches = {(const unsigned char *)cache_ptr, page_stride, page_shift,
                             (const unsigned char *)extra_cache_ptr, extra_page_stride, extra_page_shift};

    int request, tile, end, main_tiles, length, extra_length, whole;
    int next_length = 0, next_extra_length = 0;
    auto enter = [&](int b, int from) {
        request = b;
        tile = from;
        main_tiles = (max(length, 1) + BLOCK - 1) / BLOCK;
        const int tiles = main_tiles + (has_extra ? (max(extra_length, 0) + BLOCK - 1) / BLOCK : 0);
        end = b == last ? last_tile : tiles;
        whole = from == 0 && end == tiles;
        if (b < last) {
            next_length = lengths[b + 1];
            next_extra_length = has_extra ? extra_lengths[b + 1] : 0;
        }
    };
    auto step = [&](int &token, bool &in_range, int4_ &lane_ids, unsigned &lane_in) {
        request = uniform(request);
        tile = uniform(tile);
        end = uniform(end);
        main_tiles = uniform(main_tiles);
        length = uniform(length);
        extra_length = uniform(extra_length);
        whole = uniform(whole);
        if (request < 0) {
            token = -1;
            in_range = false;
            lane_ids = (int4_){-1, -1, -1, -1};
            lane_in = 0u;
            return -1;
        }
        const bool is_main = tile < main_tiles;
        int tile_base, limit;
        const int *ids;
        if (is_main) {
            asm volatile("");
            tile_base = tile * BLOCK;
            limit = min(length, topk) - tile_base;
            ids = main_ids + (long long)request * topk + tile_base;
        } else {
            asm volatile("");
            tile_base = (tile - main_tiles) * BLOCK;
            limit = min(extra_length, extra_topk) - tile_base;
            ids = extra_ids + (long long)request * extra_topk + tile_base;
        }
        in_range = n < limit;
        lane_in = (unsigned)(limit - 4 * group);
        token = *global<int>(ids + (in_range ? n : 0));
        lane_ids = *global<int4_>(ids + (4 * group < limit ? 4 * group : 0));
        const int info = request << 3 | (is_main ? INFO_MAIN : 0) | (whole ? INFO_WHOLE : 0) |
                         (tile == end - 1 ? INFO_LAST : 0);
        if (++tile == end) {
            if (request == last) {
                request = -1;
            } else {
                length = next_length;
                extra_length = next_extra_length;
                enter(request + 1, 0);
            }
        }
        return info;
    };
    auto valid_bits = [](int4_ ids, unsigned in) {
        const int count = (int)in;
        return (unsigned)((ids.x >= 0) & (count > 0)) | (unsigned)((ids.y >= 0) & (count > 1)) << 1 |
               (unsigned)((ids.z >= 0) & (count > 2)) << 2 | (unsigned)((ids.w >= 0) & (count > 3)) << 3;
    };

    unsigned qx[Q_STEPS], qy[Q_STEPS];
    auto load_q = [&](int b) {
        const GLOBAL uint4_ *q_row =
            global<uint4_>((const unsigned short *)q_ptr + ((long long)b * HEADS + head) * DIM + column0 + group * 8);
#pragma unroll
        for (int j = 0; j < Q_STEPS / 2; ++j) {
            const uint4_ v = q_row[j * 4];
            qx[2 * j] = v.x;
            qy[2 * j] = v.y;
            qx[2 * j + 1] = v.z;
            qy[2 * j + 1] = v.w;
        }
    };
    load_q(first);
    length = metadata[5];
    extra_length = has_extra ? metadata[6] : 0;
    enter(first, first_tile);
    const float sink_value = sink_ptr ? sink[head] : -INFINITY;

    float m = -INFINITY, l = 0.f;
    float4_ acc[ACC_TILES];
#pragma unroll
    for (int j = 0; j < ACC_TILES; ++j)
        acc[j] = (float4_){0.f, 0.f, 0.f, 0.f};

    const int store_base = n * DIM + ((2 * sub) ^ ((n & 7) << 3));
    const int swizzle = (row & 7) << 3;
    const int qk_col[2] = {(group * 8) ^ swizzle, (group * 8 + 32) ^ swizzle};
    int v_base[4];
    init_v_base(v_base, row, group, column0);

    auto store_words = [&](const WordsM1 &w, int buffer) {
#pragma unroll
        for (int k = 0; k <= GROUPS_M1; ++k)
            *(unsigned *)(k_tiles[buffer] + store_base + 64 * k) = w.w[k];
    };
    auto dequant_all = [&](LoadedM1 v) {
        masked_m1(v);
        WordsM1 w;
#pragma unroll
        for (int k = 0; k < GROUPS_M1; ++k)
            w.w[k] = dequant_group_m1(v, k);
        w.w[GROUPS_M1] = v.rope;
        return w;
    };
    auto qk = [&](int buffer, auto between) {
        const unsigned short *k_row = k_tiles[buffer] + row * DIM + column0;
        float4_ s0 = {0.f, 0.f, 0.f, 0.f}, s1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < Q_STEPS; ks += 2) {
            const uint4_ kf = *(const uint4_ *)(k_row + qk_col[(ks >> 1) & 1] + 64 * (ks >> 2));
            s0 = mma((uint2_){qx[ks], qy[ks]}, (uint2_){kf.x, kf.y}, s0);
            s1 = mma((uint2_){qx[ks + 1], qy[ks + 1]}, (uint2_){kf.z, kf.w}, s1);
            between(ks);
        }
        return s0 + s1;
    };

    int token0, token1, token2, token3;
    bool in0, in1, in2, in3;
    int4_ ids0, ids1, ids2, ids3;
    unsigned lane_in0, lane_in1, lane_in2, lane_in3;
    int info = step(token0, in0, ids0, lane_in0);
    int info1 = step(token1, in1, ids1, lane_in1);
    int info2 = step(token2, in2, ids2, lane_in2);
    int info3 = step(token3, in3, ids3, lane_in3);

    int buffer = 0, slot = 0;
    const LoadedM1 first_data = load_token_m1(caches, in0 ? token0 : -1, info, sub);
    LoadedM1 next_data = load_token_m1(caches, in1 ? token1 : -1, info1, sub);
    WordsM1 words = dequant_all(first_data);
    unsigned valid0 = valid_bits(ids0, lane_in0), valid1 = valid_bits(ids1, lane_in1);
    store_words(words, 0);
    block_sync();
    float4_ s = qk(0, [](int) {});
    s_exchange[0][t] = s;
    words = dequant_all(next_data);
    if ((info & INFO_LAST) && info1 >= 0)
        load_q(info1 >> 3);
    next_data = load_token_m1(caches, in2 ? token2 : -1, info2, sub);
    unsigned valid2 = valid_bits(ids2, lane_in2);

    while (info >= 0) {
        const int next_buffer = buffer == 2 ? 0 : buffer + 1;
        store_words(words, next_buffer);
        block_sync();

        s += s_exchange[slot][t ^ 256];
        masked_m1(next_data);
        WordsM1 next_words;
        next_words.w[GROUPS_M1] = next_data.rope;
        float scores[4];
        float lane_max = -INFINITY;
        const float4_ s_next = qk(next_buffer, [&](int ks) {
            if (ks >= DEQUANT_FROM && ks < DEQUANT_FROM + 2 * DEQUANT_QK)
                next_words.w[(ks - DEQUANT_FROM) / 2] = dequant_group_m1(next_data, (ks - DEQUANT_FROM) / 2);
            if (ks == SCORES_AT) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    scores[i] = (valid0 >> i) & 1 ? s[i] * scale_log2 : -INFINITY;
                    lane_max = fmaxf(lane_max, scores[i]);
                }
            }
        });
        if ((info1 & INFO_LAST) && info2 >= 0)
            load_q(info2 >> 3);
        const LoadedM1 tail = next_data;
        next_data = load_token_m1(caches, in3 ? token3 : -1, info3, sub);
        const unsigned valid3 = valid_bits(ids3, lane_in3);
        int token4;
        bool in4;
        int4_ ids4;
        unsigned lane_in4;
        const int info4 = step(token4, in4, ids4, lane_in4);

        float p[4];
        update_softmax(scores, lane_max, m, l, acc, p);
        accumulate_pv(k_tiles[buffer], v_base, p, acc, [&](int q) {
            if (DEQUANT_QK + q < GROUPS_M1)
                next_words.w[DEQUANT_QK + q] = dequant_group_m1(tail, DEQUANT_QK + q);
        });

        if (info & INFO_LAST) {
            const int b = info >> 3;
            flush_request_output(
                b, (info & INFO_WHOLE) != 0, (long long)(b == first ? first_split : last_split),
                head, group, wave, column0, out_ptr, lse_ptr, partial_ptr, partial_lse_ptr,
                sink_ptr, sink_value, m, l, acc);
        }

        s_exchange[slot ^ 1][t] = s_next;
        s = s_next;
        words = next_words;
        info = info1;
        info1 = info2;
        info2 = info3;
        info3 = info4;
        token3 = token4;
        in3 = in4;
        ids3 = ids4;
        lane_in3 = lane_in4;
        valid0 = valid1;
        valid1 = valid2;
        valid2 = valid3;
        slot ^= 1;
        buffer = next_buffer;
    }
    return 0.f;
}

// Uniform-length V32 sparse FP8 decode using exact Bresenham partitioning and
// disjoint partial slot (b + part), eliminating the schedule kernel launch.
template <bool Contiguous, bool Trunc>
__device__ __forceinline__ float mla_partition_v32_impl(
    long long q_ptr, long long cache_ptr, long long page_stride, int page_shift,
    long long indices_ptr, int topk, long long partial_ptr, long long partial_lse_ptr,
    long long out_ptr, long long lse_ptr, long long sink_ptr, float scale_log2,
    int batch, int parts, int cap_u32, int part) {
    q_ptr = uniform(q_ptr);
    cache_ptr = uniform(cache_ptr);
    page_stride = uniform(page_stride);
    page_shift = uniform(page_shift);
    indices_ptr = uniform(indices_ptr);
    topk = uniform(topk);
    partial_ptr = uniform(partial_ptr);
    partial_lse_ptr = uniform(partial_lse_ptr);
    out_ptr = uniform(out_ptr);
    lse_ptr = uniform(lse_ptr);
    sink_ptr = uniform(sink_ptr);
    scale_log2 = uniform(scale_log2);
    batch = uniform(batch);
    parts = uniform(parts);
    const unsigned cap_u = (unsigned)uniform(cap_u32);
    part = uniform(part);

    const int tiles = topk / BLOCK;
    const int total_tiles = batch * tiles;
    const int base_t = total_tiles / parts;
    const int rem_t = total_tiles - base_t * parts;
    const int begin_g = part * base_t + (part < rem_t ? part : rem_t);
    const int end_g = begin_g + base_t + (part < rem_t ? 1 : 0);
    if (begin_g >= end_g)
        return 0.f;

    const int first = begin_g / tiles;
    const int first_tile = begin_g - first * tiles;
    const int last = (end_g - 1) / tiles;
    const int last_tile = end_g - last * tiles;

    // 48 KB 3-buffer NoPE + 16 KB 2-buffer score exchange = 64 KB LDS (1 sync/tile).
    // RoPE (16x64 BF16 = 2 KB/tile) is prefetched directly via L1-cached uint4_ loads.
    __shared__ unsigned short k_tiles[3][BLOCK * DIM];
    __shared__ float4_ s_exchange[2][512];

    const int t = threadIdx.x;
    const int lane = t & 63, wave = t >> 6;
    const int row = lane & 15, group = lane >> 4;
    const int head = 16 * (wave & 3) + row;
    const int column0 = 256 * (wave >> 2);
    const int rope_col0 = 32 * (wave >> 2);
    const int rope_off_bytes = ROPE_OFF_V32 + 2 * (rope_col0 + group * 8);
    const int n = t >> 5, sub = t & 31;

    const unsigned char *cache = (const unsigned char *)cache_ptr;
    const int *main_ids = (const int *)indices_ptr;
    const float *sink = (const float *)sink_ptr;

    int request = first, tile = first_tile;
    int end_t = (first == last) ? last_tile : tiles;
    int whole = (first_tile == 0 && end_t == tiles) ? 1 : 0;

    auto step = [&](int &token, int &rtok, int4_ &lane_ids) {
        request = uniform(request);
        tile = uniform(tile);
        end_t = uniform(end_t);
        whole = uniform(whole);
        if (request < 0) {
            token = -1;
            rtok = -1;
            lane_ids = (int4_){-1, -1, -1, -1};
            return -1;
        }
        const int *ids = main_ids + (long long)request * topk + tile * BLOCK;
        token = *global<int>(ids + n);
        rtok = *global<int>(ids + row);
        lane_ids = *global<int4_>(ids + 4 * group);
        const int info = request << 3 | (whole ? INFO_WHOLE : 0) | (tile == end_t - 1 ? INFO_LAST : 0);
        if (++tile == end_t) {
            if (request == last) {
                request = -1;
            } else {
                ++request;
                tile = 0;
                end_t = (request == last) ? last_tile : tiles;
                whole = (end_t == tiles) ? 1 : 0;
            }
        }
        return info;
    };
    auto valid_bits = [&](int4_ ids) {
        return (unsigned)((unsigned)ids.x < cap_u) | ((unsigned)((unsigned)ids.y < cap_u) << 1) |
               ((unsigned)((unsigned)ids.z < cap_u) << 2) | ((unsigned)((unsigned)ids.w < cap_u) << 3);
    };

    unsigned qx[Q_STEPS], qy[Q_STEPS];
    unsigned qrx0, qry0, qrx1, qry1;
    auto load_q = [&](int b) {
        const unsigned short *q_head = (const unsigned short *)q_ptr + ((long long)b * HEADS + head) * 576;
        const GLOBAL uint4_ *q_row = global<uint4_>(q_head + column0 + group * 8);
#pragma unroll
        for (int j = 0; j < Q_STEPS / 2; ++j) {
            const uint4_ v = q_row[j * 4];
            qx[2 * j] = v.x;
            qy[2 * j] = v.y;
            qx[2 * j + 1] = v.z;
            qy[2 * j + 1] = v.w;
        }
        const uint4_ vr = *global<uint4_>(q_head + DIM + rope_col0 + group * 8);
        qrx0 = vr.x;
        qry0 = vr.y;
        qrx1 = vr.z;
        qry1 = vr.w;
    };
    load_q(first);
    const float sink_value = sink_ptr ? sink[head] : -INFINITY;

    float m = -INFINITY, l = 0.f;
    float4_ acc[ACC_TILES];
#pragma unroll
    for (int j = 0; j < ACC_TILES; ++j)
        acc[j] = (float4_){0.f, 0.f, 0.f, 0.f};

    const int swizzle_n = (n & 7) << 3;
    const int store_base0 = n * DIM + ((16 * sub) ^ swizzle_n);
    const int store_base1 = n * DIM + ((16 * sub + 8) ^ swizzle_n);
    const int swizzle = (row & 7) << 3;
    const int qk_col[2] = {(group * 8) ^ swizzle, (group * 8 + 32) ^ swizzle};
    int v_base[4];
    init_v_base(v_base, row, group, column0);

    auto scale_prep = [](LoadedV32 &v) {
        v.scale = v.valid ? v.scale : 0.f;
    };
    auto dequant_all = [&](LoadedV32 v) {
        scale_prep(v);
        uint4_ w0 = {dequant_group_v32<Trunc>(v, 0), dequant_group_v32<Trunc>(v, 1),
                     dequant_group_v32<Trunc>(v, 2), dequant_group_v32<Trunc>(v, 3)};
        uint4_ w1 = {dequant_group_v32<Trunc>(v, 4), dequant_group_v32<Trunc>(v, 5),
                     dequant_group_v32<Trunc>(v, 6), dequant_group_v32<Trunc>(v, 7)};
        return PairU4{w0, w1};
    };
    auto qk = [&](int buffer, uint4_ rf, auto between) {
        const unsigned short *k_row = k_tiles[buffer] + row * DIM + column0;
        float4_ s0 = mma((uint2_){qrx0, qry0}, (uint2_){rf.x, rf.y}, (float4_){0.f, 0.f, 0.f, 0.f});
        float4_ s1 = mma((uint2_){qrx1, qry1}, (uint2_){rf.z, rf.w}, (float4_){0.f, 0.f, 0.f, 0.f});
#pragma unroll
        for (int ks = 0; ks < Q_STEPS; ks += 2) {
            const uint4_ kf = *(const uint4_ *)(k_row + qk_col[(ks >> 1) & 1] + 64 * (ks >> 2));
            s0 = mma((uint2_){qx[ks], qy[ks]}, (uint2_){kf.x, kf.y}, s0);
            s1 = mma((uint2_){qx[ks + 1], qy[ks + 1]}, (uint2_){kf.z, kf.w}, s1);
            between(ks);
        }
        return s0 + s1;
    };

    int token0, token1, token2, token3;
    int rtok0, rtok1, rtok2, rtok3;
    int4_ ids0, ids1, ids2, ids3;
    int info = step(token0, rtok0, ids0);
    int info1 = step(token1, rtok1, ids1);
    int info2 = step(token2, rtok2, ids2);
    int info3 = step(token3, rtok3, ids3);

    int buffer = 0, slot = 0;
    const LoadedV32 first_data = load_nope_v32<Contiguous>(cache, page_stride, page_shift, cap_u, token0, sub);
    const uint4_ rf0 = load_rope_v32<Contiguous>(cache, page_stride, page_shift, cap_u, rtok0, rope_off_bytes);
    LoadedV32 next_data = load_nope_v32<Contiguous>(cache, page_stride, page_shift, cap_u, token1, sub);
    uint4_ rf_next = load_rope_v32<Contiguous>(cache, page_stride, page_shift, cap_u, rtok1, rope_off_bytes);
    PairU4 words = dequant_all(first_data);
    unsigned valid0 = valid_bits(ids0), valid1 = valid_bits(ids1);
    *(uint4_ *)(k_tiles[0] + store_base0) = words.a;
    *(uint4_ *)(k_tiles[0] + store_base1) = words.b;
    block_sync();
    float4_ s = qk(0, rf0, [](int) {});
    s_exchange[0][t] = s;
    words = dequant_all(next_data);
    if ((info & INFO_LAST) && info1 >= 0)
        load_q(info1 >> 3);
    next_data = load_nope_v32<Contiguous>(cache, page_stride, page_shift, cap_u, token2, sub);
    unsigned valid2 = valid_bits(ids2);

    while (info >= 0) {
        const int next_buffer = buffer == 2 ? 0 : buffer + 1;
        *(uint4_ *)(k_tiles[next_buffer] + store_base0) = words.a;
        *(uint4_ *)(k_tiles[next_buffer] + store_base1) = words.b;
        block_sync();

        s += s_exchange[slot][t ^ 256];
        scale_prep(next_data);
        unsigned nw[GROUPS_V32];
        float scores[4];
        float lane_max = -INFINITY;
        // Split the 8 FP8-pair dequants evenly: 4 during QK (ks=0..6), 4 during PV (q=0..3).
        const float4_ s_next = qk(next_buffer, rf_next, [&](int ks) {
            if (ks < 8)
                nw[ks >> 1] = dequant_group_v32<Trunc>(next_data, ks >> 1);
            if (ks == SCORES_AT) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    scores[i] = (valid0 >> i) & 1 ? s[i] * scale_log2 : -INFINITY;
                    lane_max = fmaxf(lane_max, scores[i]);
                }
            }
        });
        rf_next = load_rope_v32<Contiguous>(cache, page_stride, page_shift, cap_u, rtok2, rope_off_bytes);
        if ((info1 & INFO_LAST) && info2 >= 0)
            load_q(info2 >> 3);
        const LoadedV32 tail = next_data;
        next_data = load_nope_v32<Contiguous>(cache, page_stride, page_shift, cap_u, token3, sub);
        const unsigned valid3 = valid_bits(ids3);
        int token4, rtok4;
        int4_ ids4;
        const int info4 = step(token4, rtok4, ids4);

        float p[4];
        update_softmax(scores, lane_max, m, l, acc, p);
        accumulate_pv(k_tiles[buffer], v_base, p, acc, [&](int q) {
            nw[4 + q] = dequant_group_v32<Trunc>(tail, 4 + q);
        });

        if (info & INFO_LAST) {
            const int b = info >> 3;
            flush_request_output(
                b, (info & INFO_WHOLE) != 0, (long long)b + (long long)part,
                head, group, wave, column0, out_ptr, lse_ptr, partial_ptr, partial_lse_ptr,
                sink_ptr, sink_value, m, l, acc);
        }

        s_exchange[slot ^ 1][t] = s_next;
        s = s_next;
        words.a = (uint4_){nw[0], nw[1], nw[2], nw[3]};
        words.b = (uint4_){nw[4], nw[5], nw[6], nw[7]};
        info = info1;
        info1 = info2;
        info2 = info3;
        info3 = info4;
        token3 = token4;
        rtok2 = rtok3;
        rtok3 = rtok4;
        ids3 = ids4;
        valid0 = valid1;
        valid1 = valid2;
        valid2 = valid3;
        slot ^= 1;
        buffer = next_buffer;
    }
    return 0.f;
}

#define DEFINE_V32_ENTRY(name, contig, trunc)                                                       \
    extern "C" __device__ __attribute__((used, always_inline)) float name(                          \
        long long q_ptr, long long cache_ptr, long long page_stride, int page_shift,                \
        long long indices_ptr, int topk, long long partial_ptr, long long partial_lse_ptr,          \
        long long out_ptr, long long lse_ptr, long long sink_ptr, float scale_log2,                 \
        int batch, int parts, int cap_u32, int part) {                                              \
        return mla_partition_v32_impl<contig, trunc>(                                               \
            q_ptr, cache_ptr, page_stride, page_shift, indices_ptr, topk,                           \
            partial_ptr, partial_lse_ptr, out_ptr, lse_ptr, sink_ptr, scale_log2,                   \
            batch, parts, cap_u32, part);                                                           \
    }

DEFINE_V32_ENTRY(mla_partition_v32, false, false)
DEFINE_V32_ENTRY(mla_partition_v32_contig, true, false)
DEFINE_V32_ENTRY(mla_partition_v32_contig_ue8m0, true, true)
#undef DEFINE_V32_ENTRY
