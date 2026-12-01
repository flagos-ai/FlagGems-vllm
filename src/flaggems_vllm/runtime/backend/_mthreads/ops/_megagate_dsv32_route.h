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
#include <stdint.h>

namespace {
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

__device__ uint64_t stable_key(float value, int index) {
    uint32_t raw = __float_as_uint(value == 0.0f ? 0.0f : value);
    uint32_t order = raw ^ ((raw >> 31) != 0 ? 0xffffffffu : 0x80000000u);
    // The maximum key prefers the lower index on equal scores.
    return (static_cast<uint64_t>(order) << 8) | (255 - index);
}

__device__ void route_one_row(const __mt_bfloat16* logits, const float* bias,
                             float* weights, int32_t* indices, int output_row) {
    const int lane = threadIdx.x % warp_size;
    float scores[group_count];
    uint64_t keys[group_count];
    uint64_t group_key = 0;
#pragma unroll
    for (int g = 0; g < group_count; ++g) {
        const int expert = g * warp_size + lane;
        const float logit = __bfloat162float(logits[expert]);
        scores[g] = __fdividef(1.0f, 1.0f + __expf(-logit));
        const float ranking = scores[g] + bias[expert];
        keys[g] = stable_key(ranking, expert);

        const float first = warp_max(ranking);
        const int best_lane = __ffs(__ballot_sync(full_warp, ranking == first)) - 1;
        const float second = warp_max(lane == best_lane ? -INFINITY : ranking);
        if (lane == g) {
            group_key = stable_key(first + second, g);
        }
    }

    unsigned group_mask = 0;
#pragma unroll
    for (int selected = 0; selected < selected_groups; ++selected) {
        const uint64_t winner = warp_max(group_key);
        const int group = 255 - (winner & 0xff);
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

    // Retain the leading score window without losing any bits used for ranking.
    // Use full keys if fewer than top-k experts fit in the 24-bit score field.
    uint32_t lane_max = 0;
#pragma unroll
    for (int g = 0; g < group_count; ++g) {
        lane_max = max(lane_max, static_cast<uint32_t>(keys[g] >> 8));
    }
    const uint32_t largest = warp_max(lane_max);
    const uint32_t floor = largest - min(largest, 0xfffffeu);
    uint32_t packed[group_count];
    int available = 0;
#pragma unroll
    for (int g = 0; g < group_count; ++g) {
        const uint32_t ranking_bits = keys[g] >> 8;
        const bool fits = keys[g] != 0 && ranking_bits >= floor;
        packed[g] = fits ? ((ranking_bits - floor + 1) << 8) | (keys[g] & 0xff) : 0;
        available += static_cast<int>(fits);
    }
#pragma unroll
    for (int stride = warp_size / 2; stride != 0; stride /= 2) {
        available += __shfl_xor_sync(full_warp, available, stride);
    }
    const bool use_packed = available >= selected_experts;

    float score_total = 0;
    float own_score = 0;
    int own_expert = 0;
#pragma unroll
    for (int slot = 0; slot < selected_experts; ++slot) {
        uint64_t winner;
        if (use_packed) {
            uint32_t lane_best = 0;
#pragma unroll
            for (int g = 0; g < group_count; ++g) {
                lane_best = max(lane_best, packed[g]);
            }
            winner = warp_max(lane_best);
        } else {
            uint64_t lane_best = 0;
#pragma unroll
            for (int g = 0; g < group_count; ++g) {
                lane_best = keys[g] > lane_best ? keys[g] : lane_best;
            }
            winner = warp_max(lane_best);
        }
        const int expert = 255 - (winner & 0xff);
        const int group = expert / warp_size;
        const int owner = expert % warp_size;
        float score = 0;
#pragma unroll
        for (int g = 0; g < group_count; ++g) {
            if (g == group) {
                score = scores[g];
                if (lane == owner) {
                    keys[g] = 0;
                    packed[g] = 0;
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
        indices[output_row * selected_experts + lane] = own_expert;
        weights[output_row * selected_experts + lane] = 2.5f * own_score / score_total;
    }
}
}  // namespace
