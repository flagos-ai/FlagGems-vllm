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

#pragma once

// Projection-only diagnostic that removes the expensive per-K32 A-ready
// software barrier from the generated-A kernel.  Each CTA first materializes
// its complete, disjoint M64 x splitK1024 BF16 Post region in residual_out,
// synchronizes once, and then invokes the unmodified Mate TME-A/TME-B
// projection core for the same (m_block, split-K) task.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <mate/gemm/deep_gemm/mp31_tf32_hc_prenorm_gemm.hpp>
#include <musa_runtime.h>
#include <mute/tensor.hpp>
#include <mutlass/device_kernel.h>
#include <mutlass/mutlass.h>

#include "mp31_megamhc_projection_scalar_sqsum.hpp"
#include "mp31_megamhc_t128_scaffold.hpp"

#ifndef MEGAMHC_POST_VECTOR_ELEMENTS
#define MEGAMHC_POST_VECTOR_ELEMENTS 0
#endif

namespace zhiyuan::megamhc::mthreads {

template <int Splits>
inline constexpr bool kUnevenSplitK = Splits == 7 || Splits == 11 || Splits == 12 || Splits == 13;

template <
    class StrideA,
    class StrideB,
    class StrideD,
    class StrideSqrSum,
    int SplitK = T128Profile::kSplitK,
    int ProjectionK = T128Profile::kBlockK,
    bool ScalarSqsum = false,
    int ProjectionM = T128Profile::kBlockM,
    bool MaskRows = false,
    int PostVectorElements = MEGAMHC_POST_VECTOR_ELEMENTS>
struct Mp31MegaMhcT128PrecomputeTme {
  using Profile = T128Profile;
  using BaselineCore = BaselineProjectionCore<
      StrideA, StrideB, StrideD, StrideSqrSum, ProjectionK, ProjectionM>;
  using Core = std::conditional_t<
      ScalarSqsum, Mp31ProjectionScalarSqsum<BaselineCore>, BaselineCore>;
  using ElementA = mutlass::bfloat16_t;
  using ElementB = float;
  using ElementD = float;

  static constexpr int BlockM = ProjectionM;
  static constexpr int BlockK = ProjectionK;
  static constexpr int kSplitK = SplitK;
  static constexpr bool kUnevenKSize = kSplitK == 3 || kUnevenSplitK<kSplitK>;
  static_assert(kSplitK == 1 || kSplitK == 2 || kSplitK == 4 || kUnevenKSize ||
                kSplitK == 8 || kSplitK == 16 || kSplitK == 32 || kSplitK == 64);
  static_assert(kUnevenKSize || Profile::kFlatK % kSplitK == 0);

  static constexpr int kKElementsPerSplit = kUnevenKSize
      ? (Profile::kFlatK / BlockK + kSplitK - 1) / kSplitK * BlockK
      : Profile::kFlatK / kSplitK;
  static constexpr int kSplitsPerTarget =
      kSplitK < Profile::kResidualStreams ? 1 : kSplitK / Profile::kResidualStreams;
  static constexpr int kCoefficientCount = 1 + Profile::kResidualStreams;
  static constexpr bool kPackedPost = PostVectorElements != 0;
  static constexpr int kVectorElements = kPackedPost ? PostVectorElements : 4;
  static_assert(kVectorElements == 4 || kVectorElements == 8 || kVectorElements == 16);
  static constexpr int kVectorsPerToken =
      kKElementsPerSplit / kVectorElements;
  static constexpr int kVectorShift = __builtin_ctz(kVectorsPerToken);
  static constexpr int kSplitTargetShift = __builtin_ctz(kSplitsPerTarget);

  static constexpr uint32_t MaxThreadsPerBlock = Core::MaxThreadsPerBlock;
  static constexpr uint32_t MinBlocksPerMultiprocessor =
      Core::MinBlocksPerMultiprocessor;
  static constexpr int SmemAlignmentBytes = Core::SmemAlignmentBytes;
  using SharedStorage = typename Core::SharedStorage;
  static constexpr int SharedStorageSize = Core::SharedStorageSize;

  static_assert(kKElementsPerSplit % BlockK == 0);
  static_assert(kKElementsPerSplit % kVectorElements == 0);
  static_assert(kUnevenKSize || (1 << kVectorShift) == kVectorsPerToken);
  static_assert(kUnevenSplitK<kSplitK> || (1 << kSplitTargetShift) == kSplitsPerTarget);
  static_assert(MaxThreadsPerBlock == 384);

  struct Arguments {
    ElementA const* x;
    ElementA const* residual;
    float const* post_layer_mix;
    float const* comb_res_mix;
    ElementB const* fn;

    ElementA* residual_out;
    ElementD* projection_partials;
    float* sqsum_partials;

    StrideA stride_a;
    StrideB stride_b;
    StrideD stride_d;
    StrideSqrSum stride_sqr_sum;
  };

  struct Params {
    typename Core::Params core;
    ElementA const* x;
    ElementA const* residual;
    float const* post_layer_mix;
    float const* comb_res_mix;
    ElementA* residual_out;
  };

  static Params to_underlying_arguments(Arguments const& args) {
    typename Core::Arguments core_args{
        .ptr_a = args.residual_out,
        .ptr_b = args.fn,
        .ptr_d = args.projection_partials,
        .ptr_sqr_sum = args.sqsum_partials,
        .stride_a = args.stride_a,
        .stride_b = args.stride_b,
        .stride_d = args.stride_d,
        .stride_sqr_sum = args.stride_sqr_sum,
        .m = Profile::kTokens,
        .n = Profile::kProjectionHeads,
        .k = Profile::kFlatK,
        .num_splits = kSplitK,
    };
    return Params{
        Core::to_underlying_arguments(core_args),
        args.x,
        args.residual,
        args.post_layer_mix,
        args.comb_res_mix,
        args.residual_out,
    };
  }

  static dim3 get_grid_shape(Params const& params) {
    return Core::get_grid_shape(params.core);
  }

  using Bf16Vector = mutlass::Array<ElementA, kVectorElements>;
  using PackedWord = std::conditional_t<kVectorElements == 4, uint2, uint4>;
  struct PackedVector {
    PackedWord lanes[sizeof(Bf16Vector) / sizeof(PackedWord)];
  };
  static_assert(sizeof(PackedVector) == sizeof(Bf16Vector));
  static_assert(alignof(PackedVector) == sizeof(PackedWord));

  MUTLASS_DEVICE static Bf16Vector load_post_vector(ElementA const* ptr) {
    if constexpr (kPackedPost) {
      const auto packed = *reinterpret_cast<PackedVector const*>(ptr);
      Bf16Vector result;
      __builtin_memcpy(&result, &packed, sizeof(result));
      return result;
    } else {
      return *reinterpret_cast<Bf16Vector const*>(ptr);
    }
  }

  MUTLASS_DEVICE static void store_post_vector(ElementA* ptr, Bf16Vector const& value) {
    if constexpr (kPackedPost) {
      PackedVector packed;
      __builtin_memcpy(&packed, &value, sizeof(packed));
      *reinterpret_cast<PackedVector*>(ptr) = packed;
    } else {
      *reinterpret_cast<Bf16Vector*>(ptr) = value;
    }
  }

  MUTLASS_DEVICE void materialize_post(
      Params const& params, char* smem, int m_block_idx) {
    materialize_post(params, smem, m_block_idx, int(blockIdx.x));
  }

  MUTLASS_DEVICE void materialize_post(
      Params const& params, char* smem, int m_block_idx, int split_idx) {
    static_assert(kSplitK >= Profile::kResidualStreams && !kUnevenSplitK<kSplitK>,
                  "use multi-target Post when a CTA owns multiple targets");
    const int token_base = m_block_idx * BlockM;
    const int rows = MaskRows ? min(BlockM, params.core.m - token_base) : BlockM;
    const int target = split_idx >> kSplitTargetShift;
    const int hidden_base =
        (split_idx & (kSplitsPerTarget - 1)) * kKElementsPerSplit;
    const int flat_k_base = (target << 12) + hidden_base;

    // The baseline mainloop has not started, so its dynamic shared storage is
    // temporarily available for 64 rows of [post, comb0..comb3].  Caching the
    // five FP32 coefficients removes five global loads from every A element.
    float* coefficients = reinterpret_cast<float*>(smem);
    const int coefficient_elements = rows * kCoefficientCount;
    for (int linear = int(threadIdx.x); linear < coefficient_elements;
         linear += int(MaxThreadsPerBlock)) {
      const int token_local = linear / kCoefficientCount;
      const int field = linear - token_local * kCoefficientCount;
      const int token = token_base + token_local;
      coefficients[linear] =
          field == 0
              ? params.post_layer_mix[
                    token * Profile::kResidualStreams + target]
              : params.comb_res_mix[
                    (std::size_t(token) * Profile::kResidualStreams
                     + (field - 1))
                        * Profile::kResidualStreams
                    + target];
    }
    __syncthreads();

    // The projection CTAs own disjoint [token, flat-K] rectangles.  All 384
    // threads cooperate on one 64-row split as aligned BF16 vectors. Split
    // boundaries are target-aligned, so target/div/mod work is CTA-invariant.
    using FloatVector = mutlass::Array<float, kVectorElements>;
    mutlass::NumericArrayConverter<
        float,
        ElementA,
        kVectorElements,
        mutlass::FloatRoundStyle::round_to_nearest>
        to_float;
    mutlass::NumericArrayConverter<
        ElementA,
        float,
        kVectorElements,
        mutlass::FloatRoundStyle::round_to_nearest>
        to_bf16;

    const int vector_count = rows * kVectorsPerToken;
    for (int vector_index = int(threadIdx.x); vector_index < vector_count;
         vector_index += int(MaxThreadsPerBlock)) {
      const int token_local = vector_index >> kVectorShift;
      const int vector_local = vector_index & (kVectorsPerToken - 1);
      const int k_local = vector_local * kVectorElements;
      const int token = token_base + token_local;
      const int hidden = hidden_base + k_local;
      const float* token_coefficients =
          coefficients + token_local * kCoefficientCount;

      const auto x_vector = load_post_vector(
          params.x + std::size_t(token) * Profile::kHidden + hidden);
      FloatVector value = to_float(x_vector);
#pragma unroll
      for (int element = 0; element < kVectorElements; ++element) {
        value[element] *= token_coefficients[0];
      }
#pragma unroll
      for (int source = 0; source < Profile::kResidualStreams; ++source) {
        const std::size_t residual_index =
            (std::size_t(token) * Profile::kResidualStreams + source)
                * Profile::kHidden
            + hidden;
        const auto residual_vector = load_post_vector(
            params.residual + residual_index);
        const FloatVector residual_fp32 = to_float(residual_vector);
        const float coefficient = token_coefficients[source + 1];
#pragma unroll
        for (int element = 0; element < kVectorElements; ++element) {
          value[element] += coefficient * residual_fp32[element];
        }
      }
      const Bf16Vector rounded = to_bf16(value);
      store_post_vector(
          params.residual_out
          + std::size_t(token) * Profile::kFlatK
          + flat_k_base + k_local,
          rounded);
    }
  }

  // Uneven splits cut at TME K-block boundaries even when a partition spans
  // two output streams. Each vector remains within one stream.
  MUTLASS_DEVICE static void materialize_post_uneven(
      Params const& params, char* smem, int m_block, int split) {
    static_assert(kUnevenSplitK<kSplitK> && ScalarSqsum);
    constexpr int kStreams = Profile::kResidualStreams;
    constexpr int kHidden = Profile::kHidden;
    constexpr int kMixPerRow = kCoefficientCount * kStreams;
    constexpr int kVectorColumns = (kVectorsPerToken + 31) / 32 * 32;
    static_assert(kHidden % kVectorElements == 0 && BlockK % kVectorElements == 0);
    static_assert(BlockM * kMixPerRow * sizeof(float) <= SharedStorageSize);

    const int token_base = m_block * BlockM;
    const int rows = min(BlockM, params.core.m - token_base);
    const auto [k_begin, k_count] = Core::k_partition(params.core, split);
    const int first_flat = k_begin * BlockK;
    const int vectors = k_count * (BlockK / kVectorElements);
    auto* coefficients = reinterpret_cast<float*>(smem);
    for (int i = int(threadIdx.x); i < rows * kMixPerRow; i += int(MaxThreadsPerBlock)) {
      const int token = token_base + i / kMixPerRow;
      const int field = i % kMixPerRow / kStreams;
      const int target = i % kStreams;
      coefficients[i] = field == 0
          ? params.post_layer_mix[std::size_t(token) * kStreams + target]
          : params.comb_res_mix[
                (std::size_t(token) * kStreams + field - 1) * kStreams + target];
    }
    __syncthreads();

    mutlass::NumericArrayConverter<
        float, ElementA, kVectorElements, mutlass::FloatRoundStyle::round_to_nearest> to_float;
    mutlass::NumericArrayConverter<
        ElementA, float, kVectorElements, mutlass::FloatRoundStyle::round_to_nearest> to_bf16;
    for (int i = int(threadIdx.x); i < rows * kVectorColumns; i += int(MaxThreadsPerBlock)) {
      const int vector = i % kVectorColumns;
      if (vector >= vectors) continue;
      const int row = i / kVectorColumns;
      const int token = token_base + row;
      const int flat = first_flat + vector * kVectorElements;
      const int target = flat / kHidden;
      const int hidden = flat % kHidden;
      const auto residual_base = std::size_t(token) * Profile::kFlatK;
      const float* mix = coefficients + row * kMixPerRow + target;
      auto value = to_float(load_post_vector(
          params.x + std::size_t(token) * kHidden + hidden));
#pragma unroll
      for (int e = 0; e < kVectorElements; ++e) value[e] *= mix[0];
#pragma unroll
      for (int source = 0; source < kStreams; ++source) {
        const auto input = to_float(load_post_vector(
            params.residual + residual_base + source * kHidden + hidden));
        const float weight = mix[(source + 1) * kStreams];
#pragma unroll
        for (int e = 0; e < kVectorElements; ++e) value[e] += weight * input[e];
      }
      store_post_vector(params.residual_out + residual_base + flat, to_bf16(value));
    }
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    materialize_post(params, smem, int(blockIdx.z));

    // A CTA only consumes the rectangle it wrote.  This synchronization
    // orders the global stores before that CTA's TME-A reads without requiring
    // communication with any other CTA.
    __syncthreads();

    Core core;
    core(params.core, smem);
  }

  static constexpr bool kProductionReady = false;
};

}  // namespace zhiyuan::megamhc::mthreads
