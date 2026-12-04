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

#include <cstddef>
#include <type_traits>

#include <musa_runtime.h>
#include <mutlass/array.h>
#include <mutlass/mutlass.h>
#include <mutlass/numeric_conversion.h>

#include "mp31_megamhc_t128_scaffold.hpp"

namespace zhiyuan::megamhc::mthreads {

// Prefetch the next X packet while computing the current packet.
// This loop has the exact ordering measured for M32/S2/K64.
template <int TileRows, int Threads, int VectorElements = 8,
          int TargetsPerCTA = 4, class Params>
MUTLASS_DEVICE void materialize_upper_prefetch_x_post(
    Params const& params, char* smem, int m_block, int split) {
  using Profile = T128Profile;
  using Element = mutlass::bfloat16_t;
  using Bf16Vector = mutlass::Array<Element, VectorElements>;
  using FloatVector = mutlass::Array<float, VectorElements>;
  using Packed = std::conditional_t<VectorElements == 4, uint2, uint4>;
  constexpr int kStreams = Profile::kResidualStreams;
  constexpr int kVectorsPerToken = Profile::kHidden / VectorElements;
  constexpr int kCoefficientsPerToken = (kStreams + 1) * TargetsPerCTA;
  static_assert(TileRows > 0 && Threads > 0);
  static_assert(VectorElements == 4 || VectorElements == 8);
  static_assert(kStreams == 4 && (TargetsPerCTA == 2 || TargetsPerCTA == 4));
  static_assert(sizeof(Packed) == sizeof(Bf16Vector));
  static_assert(Profile::kHidden % (32 * VectorElements) == 0);
  static_assert(Threads % 32 == 0);

  const int token_base = m_block * TileRows;
  const int target_base = TargetsPerCTA == kStreams ? 0 : split * TargetsPerCTA;
  const int remaining = params.core.m - token_base;
  const int rows = remaining < TileRows ? remaining : TileRows;
  const int thread = int(threadIdx.x);
  float* coefficients = reinterpret_cast<float*>(smem);
  for (int i = thread; i < rows * kCoefficientsPerToken; i += Threads) {
    const int token = token_base + i / kCoefficientsPerToken;
    const int field = (i % kCoefficientsPerToken) / TargetsPerCTA;
    const int target = target_base + i % TargetsPerCTA;
    coefficients[i] = field == 0
        ? params.post_layer_mix[std::size_t(token) * kStreams + target]
        : params.comb_res_mix[
              (std::size_t(token) * kStreams + field - 1) * kStreams + target];
  }
  __syncthreads();

  mutlass::NumericArrayConverter<
      float, Element, VectorElements, mutlass::FloatRoundStyle::round_to_nearest> to_float;
  mutlass::NumericArrayConverter<
      Element, float, VectorElements, mutlass::FloatRoundStyle::round_to_nearest> to_bf16;
  const int packet_count = rows * kVectorsPerToken;
  const auto* packets_x = reinterpret_cast<Packed const*>(params.x)
      + std::size_t(token_base) * kVectorsPerToken;
  Packed current_x{};
  if (thread < packet_count) {
    current_x = packets_x[thread];
  }
#pragma unroll 1
  for (int i = thread; i < rows * kVectorsPerToken; i += Threads) {
    const int row = i / kVectorsPerToken;
    const int token = token_base + row;
    const int hidden = (i % kVectorsPerToken) * VectorElements;
    const auto residual_base = std::size_t(token) * Profile::kFlatK + hidden;
    const float* mix = coefficients + row * kCoefficientsPerToken;

    const Packed packed_x = current_x;
    if (i + Threads < packet_count) {
      current_x = packets_x[i + Threads];
    }
    Bf16Vector input;
    __builtin_memcpy(&input, &packed_x, sizeof(input));
    const FloatVector x = to_float(input);
    FloatVector result[TargetsPerCTA];
#pragma unroll
    for (int target = 0; target < TargetsPerCTA; ++target) {
#pragma unroll
      for (int element = 0; element < VectorElements; ++element) {
        result[target][element] = mix[target] * x[element];
      }
    }
#pragma unroll
    for (int source = 0; source < kStreams; ++source) {
      const Packed packed_residual = *reinterpret_cast<Packed const*>(
          params.residual + residual_base + source * Profile::kHidden);
      __builtin_memcpy(&input, &packed_residual, sizeof(input));
      const FloatVector residual = to_float(input);
#pragma unroll
      for (int target = 0; target < TargetsPerCTA; ++target) {
        const float weight = mix[(source + 1) * TargetsPerCTA + target];
#pragma unroll
        for (int element = 0; element < VectorElements; ++element) {
          result[target][element] += weight * residual[element];
        }
      }
    }
#pragma unroll
    for (int target = 0; target < TargetsPerCTA; ++target) {
      const Bf16Vector rounded = to_bf16(result[target]);
      Packed packed;
      __builtin_memcpy(&packed, &rounded, sizeof(packed));
      const int output_target = target_base + target;
      *reinterpret_cast<Packed*>(
          params.residual_out + residual_base + output_target * Profile::kHidden) = packed;
    }
  }
}

}  // namespace zhiyuan::megamhc::mthreads
