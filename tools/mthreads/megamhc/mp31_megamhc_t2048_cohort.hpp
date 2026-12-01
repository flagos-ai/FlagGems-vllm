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

#include <musa_bf16.h>

#include "mp31_megamhc_post_full_tile.hpp"
#include "mp31_megamhc_t128_tail.hpp"

namespace zhiyuan::megamhc::mthreads {

// T2048 has a full tile and no invalid packets in any of its three K stripes.
template <int VectorsPerToken, class Params>
MUTLASS_DEVICE void materialize_t2048_post(
    Params const& params, char* smem, int m_block, int vector_begin) {
  constexpr int TileRows = 32;
  constexpr int Threads = 384;
  constexpr int VectorElements = 8;
  constexpr int TargetsPerCTA = 4;
  static_assert(VectorsPerToken == 176 || VectorsPerToken == 160);
  using Profile = T128Profile;
  using Element = mutlass::bfloat16_t;
  using Bf16Vector = mutlass::Array<Element, VectorElements>;
  using FloatVector = mutlass::Array<float, VectorElements>;
  using Packed = uint4;
  constexpr int kStreams = Profile::kResidualStreams;
  constexpr int kVectorsPerToken = VectorsPerToken;
  constexpr int kCoefficientsPerToken = (kStreams + 1) * TargetsPerCTA;
  static_assert(TileRows > 0 && Threads > 0);
  static_assert(VectorElements == 4 || VectorElements == 8);
  static_assert(kStreams == 4 && (TargetsPerCTA == 2 || TargetsPerCTA == 4));
  static_assert(sizeof(Packed) == sizeof(Bf16Vector));
  static_assert(Profile::kHidden % (32 * VectorElements) == 0);
  static_assert(Threads % 32 == 0);

  const int token_base = m_block * TileRows;
  constexpr int target_base = 0;
  const int rows = TileRows;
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
  const auto load_x = [&](int packet) {
    const int row = packet / kVectorsPerToken;
    const int hidden = (vector_begin + packet % kVectorsPerToken) * VectorElements;
    return *reinterpret_cast<Packed const*>(
        params.x + std::size_t(token_base + row) * Profile::kHidden + hidden);
  };
  static_assert(TileRows * kVectorsPerToken >= Threads);
  Packed prefetched_x = load_x(thread);
  for (int i = thread; i < rows * kVectorsPerToken; i += Threads) {
    const int vector = i % kVectorsPerToken;
    const int row = i / kVectorsPerToken;
    const int token = token_base + row;
    const int hidden = (vector_begin + vector) * VectorElements;
    const auto residual_base = std::size_t(token) * Profile::kFlatK + hidden;
    const float* mix = coefficients + row * kCoefficientsPerToken;

    const Packed packed_x = prefetched_x;
    if (i + Threads < rows * kVectorsPerToken) {
      prefetched_x = load_x(i + Threads);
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

namespace t128_tail {

__device__ __forceinline__ void unpack_native_bf16(uint4 values, float (&output)[8]) {
  const uint2 lo_bits{values.x, values.y};
  const uint2 hi_bits{values.z, values.w};
  __mt_bfloat164 lo, hi;
  static_assert(sizeof(lo) == sizeof(lo_bits));
  __builtin_memcpy(&lo, &lo_bits, sizeof(lo));
  __builtin_memcpy(&hi, &hi_bits, sizeof(hi));
  const float4 lo_float = __bfloat1642float4(lo);
  const float4 hi_float = __bfloat1642float4(hi);
  output[0] = lo_float.x;
  output[1] = lo_float.y;
  output[2] = lo_float.z;
  output[3] = lo_float.w;
  output[4] = hi_float.x;
  output[5] = hi_float.y;
  output[6] = hi_float.z;
  output[7] = hi_float.w;
}

__device__ __forceinline__ uint4 pack_native_bf16(float const (&values)[8]) {
  const auto lo = __float42bfloat164_rn(float4{values[0], values[1], values[2], values[3]});
  const auto hi = __float42bfloat164_rn(float4{values[4], values[5], values[6], values[7]});
  uint2 lo_bits, hi_bits;
  static_assert(sizeof(lo) == sizeof(lo_bits));
  __builtin_memcpy(&lo_bits, &lo, sizeof(lo_bits));
  __builtin_memcpy(&hi_bits, &hi, sizeof(hi_bits));
  return uint4{lo_bits.x, lo_bits.y, hi_bits.x, hi_bits.y};
}

template <int CachedPackets>
__device__ __forceinline__ void vector_cached_t2048_tail(
    Arguments const& args, int token, int lane, TokenStorage<1>& shared,
    char* packet_scratch) {
  constexpr int ThreadsPerToken = kWarpSize;
  const int thread = lane;
  constexpr int kVectorElements = MEGAMHC_TAIL_VECTOR_ELEMENTS;
  static_assert(kVectorElements == 4 || kVectorElements == 8);
  using Vector = std::conditional_t<kVectorElements == 4, uint2, uint4>;
  static_assert(kHidden % kVectorElements == 0);
  static_assert(sizeof(Vector) == kVectorElements * sizeof(std::uint16_t));
  static_assert(alignof(Vector) == sizeof(Vector));
  constexpr int kVectors = kHidden / kVectorElements;
  constexpr int kVectorsPerThread = (kVectors + ThreadsPerToken - 1) / ThreadsPerToken;
  constexpr int kRmsAccumulators = 2;
  static_assert(kRmsAccumulators > 0 && kRmsAccumulators <= kVectorElements);
  static_assert((kRmsAccumulators & (kRmsAccumulators - 1)) == 0);
  const auto* residual = reinterpret_cast<Vector const*>(args.residual);
  const auto* weight = reinterpret_cast<Vector const*>(args.norm_weight);
  auto* y = reinterpret_cast<Vector*>(args.y);
  const std::size_t token_base = std::size_t(token) * kVectors;
  // Independent chains reduce the latency of the per-thread RMS accumulation.
  float local_squares[kRmsAccumulators]{};
  static_assert(CachedPackets >= 0 && CachedPackets < kVectorsPerThread);
  static_assert(kVectorElements == 8 && CachedPackets == 10);
  auto* cached = reinterpret_cast<Vector*>(packet_scratch);
  Vector rounded[kVectorsPerThread - CachedPackets];
#pragma unroll
  for (int slot = 0; slot < kVectorsPerThread; ++slot) {
    const int index = thread + slot * ThreadsPerToken;
    float layers[kVectorElements]{};
#pragma unroll
    for (int source = 0; source < kResidualStreams; ++source) {
      const std::size_t residual_index =
          token_base * kResidualStreams + source * kVectors + index;
      const Vector values = residual[residual_index];
      float unpacked[kVectorElements];
      unpack_native_bf16(values, unpacked);
#pragma unroll
      for (int element = 0; element < kVectorElements; ++element) {
        layers[element] += shared.pre[source] * unpacked[element];
      }
    }
    const Vector value = pack_native_bf16(layers);
    float rounded_values[kVectorElements];
    unpack_native_bf16(value, rounded_values);
#pragma unroll
    for (int element = 0; element < kVectorElements; ++element) {
      const float rounded_value = rounded_values[element];
      local_squares[element % kRmsAccumulators] += rounded_value * rounded_value;
    }
    if (slot < CachedPackets) {
      cached[index] = value;
    } else {
      rounded[slot - CachedPackets] = value;
    }
  }

#pragma unroll
  for (int offset = kRmsAccumulators / 2; offset > 0; offset >>= 1) {
#pragma unroll
    for (int i = 0; i < offset; ++i) {
      local_squares[i] += local_squares[i + offset];
    }
  }
  const float sqsum = warp_sum(local_squares[0]);
  const float inv = lane == 0 ? rsqrtf(sqsum / float(kHidden) + kEps) : 0.0f;
  const float output_inv_rms = __shfl_sync(kFullWarp, inv, 0);

#pragma unroll
  for (int slot = 0; slot < kVectorsPerThread; ++slot) {
    const int index = thread + slot * ThreadsPerToken;
    const Vector weights = weight[index];
    const Vector value_packet = slot < CachedPackets ? cached[index] : rounded[slot - CachedPackets];
    float value_elements[kVectorElements];
    float weight_elements[kVectorElements];
    unpack_native_bf16(value_packet, value_elements);
    unpack_native_bf16(weights, weight_elements);
#pragma unroll
    for (int element = 0; element < kVectorElements; ++element) {
      value_elements[element] = value_elements[element] * output_inv_rms * weight_elements[element];
    }
    y[token_base + index] = pack_native_bf16(value_elements);
  }
}

template <int Threads, int CachedPackets>
__device__ __forceinline__ void run_cached_t2048_warp(
    Arguments const& args, int first_token, int owned_tokens, int tokens,
    WarpLocalStorage<Threads>& storage, char* packet_scratch) {
  static_assert(Threads == 384 && CachedPackets == 10);
  const int warp = int(threadIdx.x) / kWarpSize;
  const int lane = int(threadIdx.x) % kWarpSize;
  auto& shared = storage.tokens[warp];
  const int end_token = min(first_token + owned_tokens, tokens);
  const int token = first_token + warp;
  if (token < end_token) {
    prepare_routing<0, 3>(args, token, lane, shared, tokens);
    __syncwarp();
    char* warp_scratch = packet_scratch + warp * CachedPackets * kWarpSize * sizeof(uint4);
    vector_cached_t2048_tail<CachedPackets>(args, token, lane, shared, warp_scratch);
  }
}
}  // namespace t128_tail
}  // namespace zhiyuan::megamhc::mthreads
