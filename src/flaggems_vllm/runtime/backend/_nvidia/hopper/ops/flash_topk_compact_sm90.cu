// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

namespace {
constexpr int top_k = 2048;
using Key = unsigned int;

__device__ __forceinline__ Key ordered_key(float x) {
    const Key raw = __float_as_uint(x);
    const Key magnitude = raw & 0x7fffffffu;
    if (magnitude == 0) return 0x80000000u;
    if (magnitude > 0x7f800000u) return 0xffffffffu;
    return raw ^ ((raw & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

// Monotone FP32 projection. Retain more mantissa bits than the long-row
// path, covering exponents around [-16, 15]. Final comparisons use the key.
template <int Bits>
__device__ __forceinline__ int coarse(Key key) {
    constexpr int half_bins = 1 << (Bits - 1);
    constexpr int mantissa_bits = Bits - 6;
    constexpr int mantissa_shift = 23 - mantissa_bits;
    const bool pos = key >= 0x80000000u;
    const Key magnitude = (pos ? key : ~key) & 0x7fffffffu;
    const int lower = (111 << mantissa_bits) - 1;
    const int digit = min(half_bins - 2,
                          max(0, static_cast<int>(magnitude >> mantissa_shift) - lower));
    return key == 0xffffffffu ? (2 * half_bins - 1)
                              : (pos ? half_bins + digit : half_bins - 1 - digit);
}

// Invert the monotone projection at a bin boundary. Key zero denotes a
// masked position, so the first possible bin starts at key one.
template <int Bits>
__device__ __forceinline__ Key coarse_floor(int bin) {
    constexpr int half_bins = 1 << (Bits - 1);
    constexpr int mantissa_bits = Bits - 6;
    constexpr int shift = 23 - mantissa_bits;
    constexpr int lower = (111 << mantissa_bits) - 1;
    constexpr Key middle = 0x80000000u;
    if (bin <= 1) return 1;
    if (bin == 2 * half_bins - 1) return 0xffffffffu;
    if (bin == half_bins) return middle;
    if (bin > half_bins) return middle + (Key(lower + bin - half_bins) << shift);
    return middle - (Key(lower + half_bins - bin) << shift);
}

struct Bounds {
    Key low;
    Key high;
};

struct MergeBounds {
    __device__ Bounds operator()(Bounds a, Bounds b) const {
        return {min(a.low, b.low), max(a.high, b.high)};
    }
};

// A small cutoff band needs only one participating warp. Each lane
// retains up to four exact FP32 keys. No block-wide vote is taken per bit.
__device__ __forceinline__ Key select_small_band(const Key* band, int size, int rank) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    Key keys[4];
    Key low = full, high = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int offset = lane + 32 * i;
        const Key key = offset < size ? band[offset] : 0;
        keys[i] = key;
        low = min(low, key ? key : full);
        high = max(high, key);
    }
    low = __reduce_min_sync(full, low);
    high = __reduce_max_sync(full, high);
    while (low < high) {
        const Key pivot = low + ((high - low) >> 1) + 1;
        int count = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) count += keys[i] >= pivot;
        const unsigned votes = __reduce_add_sync(full, static_cast<unsigned>(count));
        if (votes >= static_cast<unsigned>(rank)) low = pivot;
        else high = pivot - 1;
    }
    return low;
}

template <int Threads, int Cap, int Bits>
__global__ __launch_bounds__(Threads) void flash_topk_compact_row(
    const float* __restrict__ scores, const int* __restrict__ lengths,
    int* __restrict__ out, int width, int64_t score_pitch, int64_t out_pitch) {
    constexpr int items = Cap / Threads;
    constexpr int bins = 1 << Bits;
    constexpr int digits_per_thread = bins / Threads;
    static_assert(items >= 4 && items <= 64 && items % 4 == 0);
    using Scan = cub::BlockScan<int, Threads>;
    using BoundsReduce = cub::BlockReduce<Bounds, Threads>;
    using CountReduce = cub::BlockReduce<int, Threads>;
    __shared__ struct {
        union {
            typename Scan::TempStorage scan;
            typename BoundsReduce::TempStorage bounds;
            typename CountReduce::TempStorage counts;
        } reduce;
        int hist[bins];
        Key band[2 * Threads];
        int bucket;
        int size;
        int remaining;
        int greater_total;
        int pop;
        Key threshold;
        Bounds limits;
    } shared;

    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int length = min(max(lengths[row], 0), width);
    const float* row_scores = scores + row * score_pitch;
    int* row_out = out + row * out_pitch;
    if (length <= top_k) {
        for (int i = tid; i < top_k; i += Threads)
            row_out[i] = i < length ? i : -1;
        return;
    }

    #pragma unroll
    for (int i = tid; i < bins; i += Threads) shared.hist[i] = 0;

    // Blocked items give an ordered block scan at the final emission. Read
    // aligned groups of four when they are entirely within a causal row.
    const int first = tid * items;
    Key keys[items];
    #pragma unroll
    for (int chunk = 0; chunk < items; chunk += 4) {
        const int base = first + chunk;
        if (base + 3 < length && (reinterpret_cast<uintptr_t>(row_scores) & 15) == 0) {
            const float4 v = reinterpret_cast<const float4*>(row_scores)[base / 4];
            keys[chunk] = ordered_key(v.x);
            keys[chunk + 1] = ordered_key(v.y);
            keys[chunk + 2] = ordered_key(v.z);
            keys[chunk + 3] = ordered_key(v.w);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = base + j;
                keys[chunk + j] = i < length ? ordered_key(row_scores[i]) : 0;
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int j = 0; j < items; ++j)
        if (keys[j] != 0) atomicAdd(shared.hist + coarse<Bits>(keys[j]), 1);
    __syncthreads();

    int count[digits_per_thread], greater[digits_per_thread];
    #pragma unroll
    for (int j = 0; j < digits_per_thread; ++j)
        count[j] = shared.hist[bins - 1 - tid * digits_per_thread - j];
    Scan(shared.reduce.scan).ExclusiveSum(count, greater);
    #pragma unroll
    for (int j = 0; j < digits_per_thread; ++j) {
        if (greater[j] < top_k && greater[j] + count[j] >= top_k) {
            shared.bucket = bins - 1 - tid * digits_per_thread - j;
            shared.size = count[j];
            shared.remaining = top_k - greater[j];
        }
    }
    __syncthreads();

    const int cutoff_bin = shared.bucket;
    const int band_size = shared.size;
    const int rank = shared.remaining;
    const bool use_entire_bin = band_size == rank;
    const Key bin_first = coarse_floor<Bits>(cutoff_bin);
    const Key bin_last = cutoff_bin == bins - 1
                           ? 0xffffffffu
                           : coarse_floor<Bits>(cutoff_bin + 1) - 1;
    Key threshold = 0;
    if (!use_entire_bin) {
        const bool warp_refine = band_size <= 128;
        int matches = 0;
        uint64_t mask = 0;
        Bounds limits{0xffffffffu, 0};
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            const Key key = keys[j];
            if (key - bin_first <= bin_last - bin_first) {
                ++matches;
                mask |= uint64_t{1} << j;
                if (!warp_refine) {
                    limits.low = min(limits.low, key);
                    limits.high = max(limits.high, key);
                }
            }
        }
        if (warp_refine) {
            int start;
            Scan(shared.reduce.scan).ExclusiveSum(matches, start);
            #pragma unroll
            for (int j = 0; j < items; ++j) {
                if (mask & (uint64_t{1} << j)) shared.band[start++] = keys[j];
            }
            __syncthreads();
            if (tid < 32) {
                const Key selected = select_small_band(shared.band, band_size, rank);
                if (!tid) shared.threshold = selected;
            }
            __syncthreads();
            threshold = shared.threshold;
        } else {
            const Bounds merged = BoundsReduce(shared.reduce.bounds).Reduce(limits, MergeBounds{});
            if (!tid) shared.limits = merged;
            __syncthreads();

            Key low = shared.limits.low;
            Key high = shared.limits.high;
            if (low != high && band_size <= 2 * Threads) {
                int start;
                Scan(shared.reduce.scan).ExclusiveSum(matches, start);
                #pragma unroll
                for (int j = 0; j < items; ++j) {
                    if (mask & (uint64_t{1} << j)) shared.band[start++] = keys[j];
                }
                __syncthreads();
                const Key first_band = tid < band_size ? shared.band[tid] : 0;
                const Key second_band = tid + Threads < band_size ? shared.band[tid + Threads] : 0;
                // One block vote per bit for the common one-key-per-lane band.
                while (low < high) {
                    const Key pivot = low + ((high - low) >> 1) + 1;
                    int votes = __syncthreads_count(first_band >= pivot);
                    if (band_size > Threads) votes += __syncthreads_count(second_band >= pivot);
                    if (votes >= rank) low = pivot;
                    else high = pivot - 1;
                }
            } else {
                // This path covers very dense or saturated coarse bins. It
                // retains every original key and has a bounded 32-bit search.
                while (low < high) {
                    const Key pivot = low + ((high - low) >> 1) + 1;
                    int n = 0;
                    #pragma unroll
                    for (int j = 0; j < items; ++j)
                        n += (mask & (uint64_t{1} << j)) && keys[j] >= pivot;
                    const int votes = CountReduce(shared.reduce.counts).Sum(n);
                    if (!tid) shared.pop = votes;
                    __syncthreads();
                    const bool enough = shared.pop >= rank;
                    __syncthreads();
                    if (enough) low = pivot;
                    else high = pivot - 1;
                }
            }
            threshold = low;
            __syncthreads();
        }
    }

    uint64_t high_mask = 0, eq_mask = 0;
    #pragma unroll
    for (int j = 0; j < items; ++j) {
        const Key key = keys[j];
        const bool above = key > (use_entire_bin ? bin_first - 1 : threshold);
        const bool tie = !use_entire_bin && key == threshold;
        if (above) high_mask |= uint64_t{1} << j;
        if (tie) eq_mask |= uint64_t{1} << j;
    }

    // Pack the greater-than and cutoff-tie counts in one block scan.
    // Rows have at most 20K keys, so the low half cannot carry into the high one.
    const int higher = __popcll(high_mask);
    const int equal = __popcll(eq_mask);
    const int encoded = (higher << 16) | equal;
    int scan_offset;
    Scan(shared.reduce.scan).ExclusiveSum(encoded, scan_offset);
    const unsigned prefix = static_cast<unsigned>(scan_offset);
    if (tid == Threads - 1) shared.greater_total = int((prefix + unsigned(encoded)) >> 16);
    __syncthreads();
    const int ties = top_k - shared.greater_total;
    const int tie_before = prefix & 0xffffu;
    int dest = int(prefix >> 16) + min(tie_before, ties);
    const int take = min(equal, max(0, ties - tie_before));
    if (take == equal) {
        high_mask |= eq_mask;
    } else {
        for (int i = 0; i < take; ++i) {
            const uint64_t rest = eq_mask & (eq_mask - 1);
            high_mask |= eq_mask ^ rest;
            eq_mask = rest;
        }
    }
    while (high_mask) {
        row_out[dest++] = first + __ffsll(high_mask) - 1;
        high_mask &= high_mask - 1;
    }
}

template <int Threads, int Bits>
void launch(const at::Tensor& scores, const at::Tensor& lengths, const at::Tensor& out,
            cudaStream_t stream) {
    const int rows = scores.size(0);
    const int width = scores.size(1);
    const auto* src = scores.const_data_ptr<float>();
    const auto* len = lengths.const_data_ptr<int>();
    auto* dst = out.mutable_data_ptr<int>();
    const int64_t score_pitch = scores.stride(0);
    const int64_t out_pitch = out.stride(0);
    if (width <= 4096) {
        flash_topk_compact_row<Threads, 4096, Bits><<<rows, Threads, 0, stream>>>(
            src, len, dst, width, score_pitch, out_pitch);
    } else if (width <= 8192) {
        flash_topk_compact_row<Threads, 8192, Bits><<<rows, Threads, 0, stream>>>(
            src, len, dst, width, score_pitch, out_pitch);
    } else if (width <= 16384) {
        flash_topk_compact_row<Threads, 16384, Bits><<<rows, Threads, 0, stream>>>(
            src, len, dst, width, score_pitch, out_pitch);
    } else {
        flash_topk_compact_row<512, 20480, Bits><<<rows, 512, 0, stream>>>(
            src, len, dst, width, score_pitch, out_pitch);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

void flash_topk_compact_sm90(
    const at::Tensor& scores, const at::Tensor& lengths, const at::Tensor& out) {
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat && scores.dim() == 2);
    TORCH_CHECK(scores.stride(1) == 1 && scores.stride(0) >= scores.size(1));
    const int64_t rows = scores.size(0);
    const int64_t width = scores.size(1);
    TORCH_CHECK(width <= 20480);
    TORCH_CHECK(lengths.device() == scores.device() && lengths.scalar_type() == at::kInt
                && lengths.is_contiguous() && lengths.numel() == rows);
    TORCH_CHECK(out.device() == scores.device() && out.scalar_type() == at::kInt
                && out.dim() == 2 && out.size(0) == rows && out.size(1) == top_k
                && out.stride(1) == 1 && out.stride(0) >= top_k);
    if (!rows) return;
    const c10::cuda::CUDAGuard guard(scores.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    // Smaller rows and underfilled grids benefit from more lanes per CTA.
    // Wider, populated grids use finer bins with fewer threads per CTA.
    if (width <= 8192 || rows < 16) {
        launch<1024, 11>(scores, lengths, out, stream);
    } else {
        launch<512, 12>(scores, lengths, out, stream);
    }
}
