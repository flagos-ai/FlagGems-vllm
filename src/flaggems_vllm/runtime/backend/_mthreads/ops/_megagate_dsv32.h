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
#include <musa_runtime.h>

#include <cstdint>

namespace megagate_dsv32 {
constexpr unsigned full_warp = 0xffffffffu;
constexpr int warp_size = 32;
constexpr int group_count = 8;
constexpr int selected_groups = 4;
constexpr int selected_experts = 8;

template <typename T>
__device__ T warp_max(T value) {
#pragma unroll
    for (int stride = warp_size / 2; stride != 0; stride /= 2) {
        T other = __shfl_xor_sync(full_warp, value, stride);
        value = other > value ? other : value;
    }
    return value;
}

template <bool ballot>
__device__ uint64_t warp_max_key(uint64_t key) {
    if constexpr (ballot) {
        uint32_t score = key >> 8;
        uint32_t best_score = warp_max(score);
        unsigned winners = __ballot_sync(full_warp, score == best_score);
        if ((winners & (winners - 1)) == 0) {
            return __shfl_sync(full_warp, key, __ffs(winners) - 1);
        }
    }
    return warp_max(key);
}

__device__ uint64_t stable_key(float value, int index) {
    uint32_t raw = __float_as_uint(value == 0.0f ? 0.0f : value);
    uint32_t order = raw ^ ((raw >> 31) != 0 ? 0xffffffffu : 0x80000000u);
    return (static_cast<uint64_t>(order) << 8) | (255 - index);
}

template <int warps, int score_mode, bool ballot = false>
__global__ void route_large(const void* logits, const float* bias,
                            float* weights, int32_t* indices, int tokens) {
    const int lane = threadIdx.x % warp_size;
    const int row = blockIdx.x * warps + threadIdx.x / warp_size;
    if (row >= tokens) {
        return;
    }

    float scores[group_count];
    uint64_t keys[group_count];
    uint64_t group_key = 0;
#pragma unroll
    for (int g = 0; g < group_count; ++g) {
        int expert = g * warp_size + lane;
        if constexpr (score_mode == 2) {
            scores[g] = static_cast<const float*>(logits)[row * 256 + expert];
        } else {
            float logit = __bfloat162float(
                static_cast<const __mt_bfloat16*>(logits)[row * 256 + expert]);
            scores[g] = score_mode == 1 ? 1.0f / (1.0f + expf(-logit))
                                        : __fdividef(1.0f, 1.0f + __expf(-logit));
        }
        float ranking = scores[g] + bias[expert];
        keys[g] = stable_key(ranking, expert);

        uint64_t max_key = warp_max_key<ballot>(keys[g]);
        int best_lane = (255 - (max_key & 0xff)) % warp_size;
        float first = __shfl_sync(full_warp, ranking, best_lane);
        float second = warp_max(lane == best_lane ? -INFINITY : ranking);
        if (lane == g) {
            group_key = stable_key(first + second, g);
        }
    }

    unsigned group_mask = 0;
#pragma unroll
    for (int selected = 0; selected < selected_groups; ++selected) {
        uint64_t winner = warp_max_key<ballot>(group_key);
        int group = 255 - (winner & 0xff);
        group_mask |= 1u << group;
        if (lane == group) {
            group_key = 0;
        }
    }
#pragma unroll
    for (int g = 0; g < group_count; ++g) {
        if (!(group_mask & (1u << g))) {
            keys[g] = 0;
        }
    }

    float score_total = 0;
    float own_score = 0;
    int own_expert = 0;
#pragma unroll
    for (int slot = 0; slot < selected_experts; ++slot) {
        uint64_t lane_best = 0;
#pragma unroll
        for (int g = 0; g < group_count; ++g) {
            lane_best = keys[g] > lane_best ? keys[g] : lane_best;
        }
        uint64_t winner = warp_max_key<ballot>(lane_best);
        int expert = 255 - (winner & 0xff);
        int group = expert / warp_size;
        int owner = expert % warp_size;
        float score = 0;
#pragma unroll
        for (int g = 0; g < group_count; ++g) {
            if (g == group) {
                score = scores[g];
                if (lane == owner) {
                    keys[g] = 0;
                }
            }
        }
        score = __shfl_sync(full_warp, score, owner);
        if (lane == slot) {
            own_score = score;
            own_expert = expert;
        }
        score_total += score;
    }
    if (lane < selected_experts) {
        indices[row * selected_experts + lane] = own_expert;
        weights[row * selected_experts + lane] = 2.5f * own_score / score_total;
    }
}
}  // namespace megagate_dsv32
