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

// Compileable starting point for the MP31 Mutlass MegaMHC fork.
//
// This file is deliberately not part of production dispatch.  It freezes the
// T=128 operator contract, reuses the exact baseline projection-core type, and
// implements the key semantic change needed by the fused kernel: materialize
// the BF16 Post boundary from x/residual/mix inputs directly into an SQMMA A
// stage instead of loading a precomputed A matrix with TME.

#include <cstddef>
#include <cstdint>

#include <mate/gemm/deep_gemm/mp31_tf32_hc_prenorm_gemm.hpp>
#include <mute/tensor.hpp>
#include <mutlass/mutlass.h>

namespace zhiyuan::megamhc::mthreads {

struct T128Profile {
  static constexpr int kTokens = 128;
  static constexpr int kHidden = 4096;
  static constexpr int kResidualStreams = 4;
  static constexpr int kProjectionHeads = 24;
  static constexpr int kFlatK = kResidualStreams * kHidden;

  static constexpr int kBlockM = 64;
  static constexpr int kBlockN = 32;
  static constexpr int kBlockK = 32;
  static constexpr int kStages = 2;
  static constexpr int kMmaWarpSquads = 2;
  static constexpr int kSplitK = 16;
  static constexpr int kMBlocks = kTokens / kBlockM;
  static constexpr int kProjectionCtas = kSplitK * kMBlocks;

  static_assert(kFlatK % (kSplitK * kBlockK) == 0);
  static_assert(kProjectionCtas == 32);
};

// The baseline projection kernel receives A=[T, R*H] after the Post kernel.
// MegaMHC must instead build that tile in the producer squad so Post and the
// projection remain one physical launch.  Every (token, flat-k) element is
// owned by exactly one split-K task, so residual_out has no write races.
template <int BlockM, int BlockK>
struct PostTileBuilder {
  using Element = mutlass::bfloat16_t;

  MUTLASS_DEVICE static void run(
      int token_base,
      int flat_k_base,
      int token_count,
      Element const* x,
      Element const* residual,
      float const* post_layer_mix,
      float const* comb_res_mix,
      Element* residual_out,
      Element* smem_a) {
    constexpr int kHidden = T128Profile::kHidden;
    constexpr int kR = T128Profile::kResidualStreams;

    for (int linear = int(threadIdx.x); linear < BlockM * BlockK;
         linear += int(blockDim.x)) {
      const int token_local = linear / BlockK;
      const int k_local = linear - token_local * BlockK;
      const int token = token_base + token_local;
      const int flat_k = flat_k_base + k_local;

      Element rounded = Element(0.0f);
      if (token < token_count && flat_k < T128Profile::kFlatK) {
        const int target = flat_k / kHidden;
        const int hidden = flat_k - target * kHidden;

        float value = post_layer_mix[token * kR + target]
                    * float(x[token * kHidden + hidden]);
#pragma unroll
        for (int source = 0; source < kR; ++source) {
          const std::size_t residual_index =
              (std::size_t(token) * kR + source) * kHidden + hidden;
          const std::size_t mix_index =
              (std::size_t(token) * kR + source) * kR + target;
          value += comb_res_mix[mix_index] * float(residual[residual_index]);
        }

        rounded = Element(value);
        const std::size_t output_index =
            (std::size_t(token) * kR + target) * kHidden + hidden;
        residual_out[output_index] = rounded;
      }
      smem_a[linear] = rounded;
    }
  }
};

// The MP31 baseline uses M64xN32xK32 with two stages and one squad each
// for TME, BF16 sqsum/cast, and TF32 GEMM.
template <
    class StrideA,
    class StrideB,
    class StrideD,
    class StrideSqrSum,
    int BlockK = T128Profile::kBlockK,
    int BlockM = T128Profile::kBlockM>
using BaselineProjectionCore = mate::deep_gemm::Mp31Tf32HcPrenormGemm<
    mutlass::bfloat16_t,
    float,
    float,
    StrideA,
    StrideB,
    StrideD,
    StrideSqrSum,
    mute::Shape<
        mute::Int<BlockM>,
        mute::Int<T128Profile::kBlockN>,
        mute::Int<BlockK>>,
    T128Profile::kStages,
    T128Profile::kMmaWarpSquads>;

struct T128Arguments {
  mutlass::bfloat16_t const* x;
  mutlass::bfloat16_t const* residual;
  float const* post_layer_mix;
  float const* comb_res_mix;
  float const* fn;
  float const* hc_scale;
  float const* hc_base;
  mutlass::bfloat16_t const* norm_weight;

  mutlass::bfloat16_t* residual_out;
  float* post_mix_out;
  float* comb_mix_out;
  mutlass::bfloat16_t* y_out;

  // Caller-owned, stable-address context.  The projection/sqsum portions
  // match the existing split-K baseline layout so the tail can reduce in the
  // same monotonically increasing split order.
  float* projection_partials;  // [16, 128, 24]
  float* sqsum_partials;       // [16, 128]

  float rms_eps;
  float hc_pre_eps;
  float hc_sinkhorn_eps;
  float hc_post_mult_value;
  float norm_eps;
  int sinkhorn_repeat;
};

struct T128WorkspaceLayout {
  static constexpr std::size_t kProjectionElements =
      std::size_t(T128Profile::kSplitK) * T128Profile::kTokens
      * T128Profile::kProjectionHeads;
  static constexpr std::size_t kSqsumElements =
      std::size_t(T128Profile::kSplitK) * T128Profile::kTokens;
  static constexpr std::size_t kProjectionBytes =
      kProjectionElements * sizeof(float);
  static constexpr std::size_t kSqsumBytes = kSqsumElements * sizeof(float);
  static constexpr std::size_t kTotalBytes = kProjectionBytes + kSqsumBytes;

  static_assert(kProjectionBytes == 196608);
  static_assert(kSqsumBytes == 8192);
  static_assert(kTotalBytes == 204800);
};

// A compile-time guard prevents this scaffold from being mistaken for the
// finished operator.  The full fork will replace the baseline core's TME-A
// producer with PostTileBuilder, retain B-TME and its SQMMA pipeline, then add
// one cooperative grid barrier and an in-kernel four-token-per-CTA tail.
struct Mp31MegaMhcT128Scaffold {
  static constexpr bool kProductionReady = false;
  static constexpr int kThreads = 384;
  static constexpr int kGridCtas = T128Profile::kProjectionCtas;
  static constexpr int kGridBarriers = 1;

  static_assert(kThreads == 3 * mutlass::NumThreadsPerWarpSquad);
  static_assert(kGridCtas == 32);
};

}  // namespace zhiyuan::megamhc::mthreads
