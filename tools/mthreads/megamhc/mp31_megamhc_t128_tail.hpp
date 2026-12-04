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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <musa_runtime.h>

#include "mp31_megamhc_native_bf16.hpp"

#ifndef MEGAMHC_TAIL_VECTOR_ELEMENTS
#define MEGAMHC_TAIL_VECTOR_ELEMENTS 4
#endif

#ifndef MEGAMHC_TRIPLET_RMS_ACCUMULATORS
#define MEGAMHC_TRIPLET_RMS_ACCUMULATORS 1
#endif

namespace zhiyuan::megamhc::mthreads::t128_tail {

constexpr int kTokens = 128;
constexpr int kHidden = 4096;
constexpr int kResidualStreams = 4;
constexpr int kProjectionHeads = 24;
constexpr int kSplits = 32;
constexpr int kWarpSize = 32;
constexpr int kCombSize = kResidualStreams * kResidualStreams;
constexpr int kSinkhornRounds = 20;
constexpr float kEps = 1.0e-6f;
constexpr unsigned kFullWarp = 0xffffffffu;

static_assert(kSplits == kWarpSize);
static_assert(kResidualStreams == 4 && 2 * kCombSize == kWarpSize);

union FloatBits {
  float value;
  std::uint32_t bits;
};

__device__ __forceinline__ float bf16_to_float(std::uint16_t value) {
  FloatBits converted;
  converted.bits = std::uint32_t(value) << 16;
  return converted.value;
}

__device__ __forceinline__ std::uint16_t round_to_bf16(float value) {
  FloatBits converted;
  converted.value = value;
  const std::uint32_t lsb = (converted.bits >> 16) & 1u;
  return std::uint16_t((converted.bits + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

__device__ __forceinline__ float sigmoid(float value) {
  return 1.0f / (1.0f + expf(-value));
}

template <int FirstMask, int SecondMask>
__device__ __forceinline__ float routing_sum(float value) {
  const float pair_sum = value + __shfl_xor_sync(kFullWarp, value, FirstMask);
  return pair_sum + __shfl_xor_sync(kFullWarp, pair_sum, SecondMask);
}

struct Arguments {
  std::uint16_t const* residual;
  float const* projection_partials;
  float const* sqsum_partials;
  float const* scale;
  float const* base;
  std::uint16_t const* norm_weight;
  float* post;
  float* comb;
  std::uint16_t* y;
};

__device__ __forceinline__ void write_routing(
    Arguments const& args, int token, int lane, float logit, bool valid = true) {
  // Each half-warp holds the same row-major routing matrix. XOR masks 1/2
  // stay within a row and masks 4/8 stay in a column.
  const float pair_max = fmaxf(logit, __shfl_xor_sync(kFullWarp, logit, 1));
  const float row_max = fmaxf(pair_max, __shfl_xor_sync(kFullWarp, pair_max, 2));
  float routing = expf(logit - row_max);
  routing = routing / routing_sum<1, 2>(routing) + kEps;
  routing /= routing_sum<4, 8>(routing) + kEps;
  for (int round = 1; round < kSinkhornRounds; ++round) {
    routing /= routing_sum<1, 2>(routing) + kEps;
    routing /= routing_sum<4, 8>(routing) + kEps;
  }
  if (valid && lane < kCombSize) {
    args.comb[token * kCombSize + lane] = routing;
  }
}

template <int Tokens, int Splits>
__device__ __forceinline__ float reduce_residual_sqsum(
    Arguments const& args, int token, int lane, int tokens = Tokens) {
  float lane_sqsum = 0.0f;
  if constexpr (Splits >= kWarpSize) {
    lane_sqsum = args.sqsum_partials[lane * tokens + token];
  } else if (lane < Splits) {
    lane_sqsum = args.sqsum_partials[lane * tokens + token];
  }
#pragma unroll
  for (int base = kWarpSize; base < Splits; base += kWarpSize) {
    if (base + lane < Splits) {
      lane_sqsum += args.sqsum_partials[(base + lane) * tokens + token];
    }
  }
  return warp_sum(lane_sqsum);
}

template <int WarpsPerToken>
struct TokenStorage {
  float residual_inv_rms;
  float pre[kResidualStreams];
  float warp_squares[WarpsPerToken];
  float output_inv_rms;
};

template <int Threads, int TokensPerCTA>
struct SharedStorage {
  static_assert(Threads % (TokensPerCTA * kWarpSize) == 0);
  TokenStorage<Threads / (TokensPerCTA * kWarpSize)> tokens[TokensPerCTA];
};

template <int Threads>
using WarpLocalStorage = SharedStorage<Threads, Threads / kWarpSize>;

template <int Threads>
struct TripletSharedStorage {
  static_assert(Threads > 0 && Threads % (3 * kWarpSize) == 0);
  static constexpr int kTokensPerCTA = 2 * (Threads / (3 * kWarpSize));
  TokenStorage<2> tokens[kTokensPerCTA];
};

template <int Threads>
struct TripletRoutingStorage : TripletSharedStorage<Threads> {
  float logits[TripletSharedStorage<Threads>::kTokensPerCTA][kCombSize];
};

template <int Tokens, int Splits, int WarpsPerToken, bool DeferSinkhorn = false>
__device__ __forceinline__ void prepare_routing(
    Arguments const& args, int token, int lane, TokenStorage<WarpsPerToken>& shared,
    int tokens = Tokens, float* logits = nullptr) {
  const float sqsum = reduce_residual_sqsum<Tokens, Splits>(args, token, lane, tokens);
  if (lane == 0) {
    shared.residual_inv_rms = rsqrtf(sqsum / float(kResidualStreams * kHidden) + kEps);
  }
  __syncwarp();

  float score = 0.0f;
  if (lane < kProjectionHeads) {
    float projected = 0.0f;
    for (int split = 0; split < Splits; ++split) {
      projected += args.projection_partials[
          (split * tokens + token) * kProjectionHeads + lane];
    }
    const int group = lane < 4 ? 0 : (lane < 8 ? 1 : 2);
    score = projected * shared.residual_inv_rms * args.scale[group] + args.base[lane];
    if (group == 0) {
      shared.pre[lane] = sigmoid(score) + kEps;
    } else if (group == 1) {
      args.post[token * kResidualStreams + lane - kResidualStreams] =
          2.0f * sigmoid(score);
    }
  }
  const float logit = __shfl_sync(
      kFullWarp, score, 2 * kResidualStreams + lane % kCombSize);
  if constexpr (DeferSinkhorn) {
    if (lane < kCombSize) logits[lane] = logit;
  } else {
    write_routing(args, token, lane, logit);
  }
}

template <bool HalfWarpWorkers = false, bool LocalRms = false, int WarpsPerToken>
__device__ __forceinline__ float compute_output_inv_rms(
    float local_sqsum, int warp, int lane, TokenStorage<WarpsPerToken>& shared) {
  const bool half_warp = HalfWarpWorkers && warp == 1;
  if (half_warp) {
    // None of these masks cross the two 16-lane token groups.
#pragma unroll
    for (int offset = kWarpSize / 4; offset > 0; offset >>= 1) {
      local_sqsum += __shfl_xor_sync(kFullWarp, local_sqsum, offset);
    }
  } else {
    local_sqsum = warp_sum(local_sqsum);
  }
  if (lane == 0 || (half_warp && lane == kWarpSize / 2)) {
    shared.warp_squares[warp] = local_sqsum;
  }
  __syncthreads();
  if constexpr (LocalRms) {
    static_assert(HalfWarpWorkers && WarpsPerToken == 2);
    const float squares = shared.warp_squares[0] + shared.warp_squares[1];
    return rsqrtf(squares / float(kHidden) + kEps);
  }
  if (warp == 0) {
    float sqsum;
    if constexpr (HalfWarpWorkers) {
      static_assert(WarpsPerToken == 2);
      sqsum = shared.warp_squares[0] + shared.warp_squares[1];
    } else {
      sqsum = warp_sum(lane < WarpsPerToken ? shared.warp_squares[lane] : 0.0f);
    }
    if (lane == 0) {
      shared.output_inv_rms = rsqrtf(sqsum / float(kHidden) + kEps);
    }
  }
  __syncthreads();
  return shared.output_inv_rms;
}

__device__ __forceinline__ std::uint16_t vector_element(uint2 values, int element) {
  const std::uint32_t pair = element < 2 ? values.x : values.y;
  return std::uint16_t(pair >> (16 * (element % 2)));
}

__device__ __forceinline__ std::uint16_t vector_element(uint4 values, int element) {
  const uint2 half = element < 4 ? uint2{values.x, values.y} : uint2{values.z, values.w};
  return vector_element(half, element % 4);
}

__device__ __forceinline__ std::uint32_t pack_pair(
    std::uint16_t lo, std::uint16_t hi) {
  return std::uint32_t(lo) | (std::uint32_t(hi) << 16);
}

__device__ __forceinline__ uint2 pack_vector(std::uint16_t const (&values)[4]) {
  return uint2{
      pack_pair(values[0], values[1]),
      pack_pair(values[2], values[3]),
  };
}

__device__ __forceinline__ uint4 pack_vector(std::uint16_t const (&values)[8]) {
  return uint4{
      pack_pair(values[0], values[1]),
      pack_pair(values[2], values[3]),
      pack_pair(values[4], values[5]),
      pack_pair(values[6], values[7]),
  };
}

template <int ThreadsPerToken, bool HalfWarpWorkers = false, bool WarpOnly = false,
          int RmsAccumulators = 1, bool LocalTripletRms = false, bool NativeBf16Pack = false,
          int WarpsPerToken>
__device__ __forceinline__ void vector_hidden_tail(
    Arguments const& args,
    int token,
    int thread,
    int warp,
    int lane,
    TokenStorage<WarpsPerToken>& shared,
    bool valid = true) {
  constexpr int kVectorElements = MEGAMHC_TAIL_VECTOR_ELEMENTS;
  static_assert(kVectorElements == 4 || kVectorElements == 8);
  using Vector = std::conditional_t<kVectorElements == 4, uint2, uint4>;
  static_assert(kHidden % kVectorElements == 0);
  static_assert(!NativeBf16Pack || kVectorElements == 8);
  static_assert(sizeof(Vector) == kVectorElements * sizeof(std::uint16_t));
  static_assert(alignof(Vector) == sizeof(Vector));
  constexpr int kVectors = kHidden / kVectorElements;
  constexpr int kVectorsPerThread = (kVectors + ThreadsPerToken - 1) / ThreadsPerToken;
  constexpr int kRmsAccumulators =
      HalfWarpWorkers ? MEGAMHC_TRIPLET_RMS_ACCUMULATORS : RmsAccumulators;
  static_assert(kRmsAccumulators > 0 && kRmsAccumulators <= kVectorElements);
  static_assert((kRmsAccumulators & (kRmsAccumulators - 1)) == 0);
  const auto* residual = reinterpret_cast<Vector const*>(args.residual);
  const auto* weight = reinterpret_cast<Vector const*>(args.norm_weight);
  auto* y = reinterpret_cast<Vector*>(args.y);
  const std::size_t token_base = std::size_t(token) * kVectors;
  // Independent chains reduce the latency of the per-thread RMS accumulation.
  float local_squares[kRmsAccumulators]{};
  Vector rounded[kVectorsPerThread];
#pragma unroll
  for (int slot = 0; slot < kVectorsPerThread; ++slot) {
    const int index = thread + slot * ThreadsPerToken;
    if (!valid || (kVectors % ThreadsPerToken != 0 && index >= kVectors)) {
      continue;
    }
    float layers[kVectorElements]{};
#pragma unroll
    for (int source = 0; source < kResidualStreams; ++source) {
      const std::size_t residual_index =
          token_base * kResidualStreams + source * kVectors + index;
      const Vector values = residual[residual_index];
#pragma unroll
      for (int element = 0; element < kVectorElements; ++element) {
        layers[element] += shared.pre[source] * bf16_to_float(vector_element(values, element));
      }
    }
    if constexpr (NativeBf16Pack) {
      uint2 packets[2];
#pragma unroll
      for (int group = 0; group < 2; ++group) {
        const int first = group * 4;
        const float group_values[4]{
            layers[first], layers[first + 1], layers[first + 2], layers[first + 3],
        };
        const uint2 packet = native_bf16::pack4(group_values);
#pragma unroll
        for (int element = 0; element < 4; ++element) {
          const float value = bf16_to_float(vector_element(packet, element));
          local_squares[(first + element) % kRmsAccumulators] += value * value;
        }
        packets[group] = packet;
      }
      rounded[slot] = uint4{packets[0].x, packets[0].y, packets[1].x, packets[1].y};
    } else {
      std::uint16_t packed[kVectorElements];
#pragma unroll
      for (int element = 0; element < kVectorElements; ++element) {
        packed[element] = round_to_bf16(layers[element]);
        const float value = bf16_to_float(packed[element]);
        local_squares[element % kRmsAccumulators] += value * value;
      }
      rounded[slot] = pack_vector(packed);
    }
  }

#pragma unroll
  for (int offset = kRmsAccumulators / 2; offset > 0; offset >>= 1) {
#pragma unroll
    for (int i = 0; i < offset; ++i) {
      local_squares[i] += local_squares[i + offset];
    }
  }
  float output_inv_rms;
  if constexpr (WarpOnly) {
    static_assert(ThreadsPerToken == kWarpSize && WarpsPerToken == 1 && !HalfWarpWorkers);
    const float sqsum = warp_sum(local_squares[0]);
    const float inv = lane == 0 ? rsqrtf(sqsum / float(kHidden) + kEps) : 0.0f;
    output_inv_rms = __shfl_sync(kFullWarp, inv, 0);
  } else {
    output_inv_rms = compute_output_inv_rms<HalfWarpWorkers, LocalTripletRms>(
        local_squares[0], warp, lane, shared);
  }
  if (!valid) {
    return;
  }

#pragma unroll
  for (int slot = 0; slot < kVectorsPerThread; ++slot) {
    const int index = thread + slot * ThreadsPerToken;
    if (kVectors % ThreadsPerToken != 0 && index >= kVectors) {
      continue;
    }
    const Vector weights = weight[index];
    if constexpr (NativeBf16Pack) {
      uint2 packets[2];
#pragma unroll
      for (int group = 0; group < 2; ++group) {
        float group_values[4];
#pragma unroll
        for (int element = 0; element < 4; ++element) {
          const int local = group * 4 + element;
          const float value = bf16_to_float(vector_element(rounded[slot], local));
          const float scale = bf16_to_float(vector_element(weights, local));
          group_values[element] = value * output_inv_rms * scale;
        }
        packets[group] = native_bf16::pack4(group_values);
      }
      y[token_base + index] = uint4{packets[0].x, packets[0].y, packets[1].x, packets[1].y};
    } else {
      std::uint16_t packed[kVectorElements];
#pragma unroll
      for (int element = 0; element < kVectorElements; ++element) {
        const float value = bf16_to_float(vector_element(rounded[slot], element));
        const float scale = bf16_to_float(vector_element(weights, element));
        packed[element] = round_to_bf16(value * output_inv_rms * scale);
      }
      y[token_base + index] = pack_vector(packed);
    }
  }
}

// All CTA threads participate. Each consecutive group of complete warps owns
// one token and shares only its own routing and RMS reduction storage.
template <int Threads, int TokensPerCTA, int Tokens = kTokens, int Splits = kSplits,
          bool VectorHidden = false, int RmsAccumulators = 1>
__device__ __forceinline__ void run(
    Arguments const& args,
    int first_token,
    SharedStorage<Threads, TokensPerCTA>& storage,
    int tokens = Tokens,
    int token_limit = 0) {
  static_assert(Tokens >= 0 && Splits > 0);
  static_assert(Tokens > 0 || VectorHidden);
  constexpr int kThreadsPerToken = Threads / TokensPerCTA;
  constexpr int kHiddenPerThread = (kHidden + kThreadsPerToken - 1) / kThreadsPerToken;
  const int token_local = int(threadIdx.x) / kThreadsPerToken;
  const int token = first_token + token_local;
  const int thread = int(threadIdx.x) % kThreadsPerToken;
  const int warp = thread / kWarpSize;
  const int lane = thread % kWarpSize;
  auto& shared = storage.tokens[token_local];

  const bool valid = (Tokens > 0 || token < tokens) && (token_limit == 0 || token < token_limit);
  if (valid && warp == 0) {
    prepare_routing<Tokens, Splits>(args, token, lane, shared, tokens);
  }
  __syncthreads();

  if constexpr (VectorHidden) {
    vector_hidden_tail<kThreadsPerToken, false, false, RmsAccumulators>(
        args, token, thread, warp, lane, shared, valid);
    return;
  }

  // Retain the rounded collapse values until the CTA-wide RMS reduction
  // completes. The published y buffer receives only the final result.
  float local_sqsum = 0.0f;
  std::uint16_t rounded[kHiddenPerThread];
#pragma unroll
  for (int slot = 0; slot < kHiddenPerThread; ++slot) {
    const int hidden = thread + slot * kThreadsPerToken;
    if constexpr (kHidden % kThreadsPerToken != 0) {
      if (hidden >= kHidden) {
        continue;
      }
    }
    float layer = 0.0f;
#pragma unroll
    for (int source = 0; source < kResidualStreams; ++source) {
      const std::size_t index =
          (std::size_t(token) * kResidualStreams + source) * kHidden + hidden;
      layer += shared.pre[source] * bf16_to_float(args.residual[index]);
    }
    rounded[slot] = round_to_bf16(layer);
    const float value = bf16_to_float(rounded[slot]);
    local_sqsum += value * value;
  }

  compute_output_inv_rms(local_sqsum, warp, lane, shared);

#pragma unroll
  for (int slot = 0; slot < kHiddenPerThread; ++slot) {
    const int hidden = thread + slot * kThreadsPerToken;
    if constexpr (kHidden % kThreadsPerToken != 0) {
      if (hidden >= kHidden) {
        continue;
      }
    }
    const float normalized = bf16_to_float(rounded[slot]) * shared.output_inv_rms
                             * bf16_to_float(args.norm_weight[hidden]);
    args.y[token * kHidden + hidden] = round_to_bf16(normalized);
  }
}

// Each physical warp reuses its own storage and walks its share of the tokens.
template <int Threads, int Splits>
__device__ __forceinline__ void run_warp_local(
    Arguments const& args, int first_token, int owned_tokens, int tokens,
    WarpLocalStorage<Threads>& storage) {
  static_assert(Threads > 0 && Threads % kWarpSize == 0 && Splits > 0);
  constexpr int kWarps = Threads / kWarpSize;
  const int warp = int(threadIdx.x) / kWarpSize;
  const int lane = int(threadIdx.x) % kWarpSize;
  auto& shared = storage.tokens[warp];

  const int end_token = min(first_token + owned_tokens, tokens);
  for (int token = first_token + warp; token < end_token; token += kWarps) {
    prepare_routing<0, Splits>(args, token, lane, shared, tokens);
    __syncwarp();
    vector_hidden_tail<kWarpSize, false, true>(args, token, lane, 0, lane, shared);
    __syncwarp();
  }
}

// A physical warp triplet processes two tokens. Its middle warp contributes
// sixteen collapse workers to each token. The outer warps handle routing.
template <int Threads, int Tokens, int Splits, bool OverlapRouting = false,
          bool NativeBf16Pack = false>
__device__ __forceinline__ void run_triplet(
    Arguments const& args, int first_token,
    std::conditional_t<OverlapRouting, TripletRoutingStorage<Threads>,
                       TripletSharedStorage<Threads>>& storage,
    int tokens = Tokens) {
  static_assert(Tokens >= 0 && Splits > 0);
  constexpr int kHalfWarp = kWarpSize / 2;
  constexpr int kThreadsPerToken = kWarpSize + kHalfWarp;
  const int warp = int(threadIdx.x) / kWarpSize;
  const int lane = int(threadIdx.x) % kWarpSize;
  const int part = warp % 3;
  const bool half_warp = part == 1;
  const int token_local = 2 * (warp / 3) + (part == 2 || (half_warp && lane >= kHalfWarp));
  const int token = first_token + token_local;
  const int thread = half_warp ? kWarpSize + lane % kHalfWarp : lane;
  auto& shared = storage.tokens[token_local];

  const bool valid = Tokens > 0 || token < tokens;
  if constexpr (OverlapRouting) {
    static_assert(Splits == 2 && MEGAMHC_TAIL_VECTOR_ELEMENTS == 8);
    if (valid && !half_warp) {
      prepare_routing<Tokens, Splits, 2, true>(
          args, token, lane, shared, tokens, storage.logits[token_local]);
    }
    __syncthreads();
    if (half_warp) {
      // Both half-warps participate even when one of the two tokens is out of bounds.
      const int half_lane = lane % kCombSize;
      const float logit = valid ? storage.logits[token_local][half_lane] : 0.0f;
      write_routing(args, token, half_lane, logit, valid);
    }
    vector_hidden_tail<kThreadsPerToken, true, false, 1, true, NativeBf16Pack>(
        args, token, thread, int(half_warp), lane, shared, valid);
  } else {
    if (valid && !half_warp) {
      prepare_routing<Tokens, Splits>(args, token, lane, shared, tokens);
    }
    __syncthreads();
    vector_hidden_tail<kThreadsPerToken, true, false, 1, false, NativeBf16Pack>(
        args, token, thread, int(half_warp), lane, shared, valid);
  }
}

}  // namespace zhiyuan::megamhc::mthreads::t128_tail
