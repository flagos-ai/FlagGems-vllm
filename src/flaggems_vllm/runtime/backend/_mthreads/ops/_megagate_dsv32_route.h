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
constexpr int group_width = 4;
constexpr int experts_per_group = 32;
constexpr int groups = 8;
constexpr int top_groups = 4;
constexpr int experts_per_lane = experts_per_group / group_width;
constexpr int topk = 8;

// Interleave four experts per group so each warp reads consecutive logits.
__device__ int shared_column(int expert) {
    const int group = expert / experts_per_group;
    const int local = expert % experts_per_group;
    return (local / group_width) * warp_size + group * group_width + local % group_width;
}

__device__ uint32_t warp_max(uint32_t value) {
#pragma unroll
    for (int stride = warp_size / 2; stride != 0; stride /= 2) {
        value = max(value, __shfl_xor_sync(full_warp, value, stride));
    }
    return value;
}

__device__ int warp_sum(int value) {
#pragma unroll
    for (int stride = warp_size / 2; stride != 0; stride /= 2) {
        value += __shfl_xor_sync(full_warp, value, stride);
    }
    return value;
}

__device__ uint32_t ordered_float(float value) {
    const uint32_t raw = __float_as_uint(value == 0.0f ? 0.0f : value);
    return raw ^ ((raw >> 31) ? 0xffffffffu : 0x80000000u);
}

template <bool packed>
__device__ int select_experts(uint32_t (&keys)[experts_per_lane], int first_expert, int lane) {
    int own = 0;
#pragma unroll
    for (int slot = 0; slot < topk; ++slot) {
        uint32_t lane_max = 0;
#pragma unroll
        for (int i = 0; i < experts_per_lane; ++i) {
            lane_max = max(lane_max, keys[i]);
        }
        uint32_t winner = warp_max(lane_max);
        if constexpr (!packed) {
            uint32_t lane_id = 0;
#pragma unroll
            for (int i = 0; i < experts_per_lane; ++i) {
                if (keys[i] == winner) {
                    lane_id = max(lane_id, static_cast<uint32_t>(255 - first_expert - i * group_width));
                }
            }
            winner = warp_max(lane_id);
        }
        const int expert = 255 - (winner & 0xff);
#pragma unroll
        for (int i = 0; i < experts_per_lane; ++i) {
            keys[i] = expert == first_expert + i * group_width ? 0 : keys[i];
        }
        if (lane == slot) {
            own = expert;
        }
    }
    return own;
}

template <bool UseBallot>
__device__ void route_one_row(const __mt_bfloat16* logits, const float* bias,
                              float* weights, int32_t* indices, int row) {
    const int lane = threadIdx.x % warp_size;
    const int group = lane / group_width;
    const int first_expert = group * experts_per_group + lane % group_width;
    uint32_t ranking[experts_per_lane];
    float largest = -INFINITY;
    float second = -INFINITY;
#pragma unroll
    for (int i = 0; i < experts_per_lane; ++i) {
        const int expert = first_expert + i * group_width;
        const float logit = __bfloat162float(logits[shared_column(expert)]);
        const float score = __fdividef(1.0f, 1.0f + __expf(-logit));
        const float rank = score + bias[expert];
        ranking[i] = ordered_float(rank);
        second = fmaxf(second, fminf(largest, rank));
        largest = fmaxf(largest, rank);
    }
#pragma unroll
    for (int offset = 1; offset < group_width; offset *= 2) {
        const float other_largest = __shfl_xor_sync(full_warp, largest, offset);
        const float other_second = __shfl_xor_sync(full_warp, second, offset);
        second = fmaxf(fminf(largest, other_largest), fmaxf(second, other_second));
        largest = fmaxf(largest, other_largest);
    }

    // Count the groups ahead of this one, resolving equal sums by group index.
    const float group_score = largest + second;
    int ahead = 0;
#pragma unroll
    for (int other = 1; other < groups; ++other) {
        const float other_score = __shfl_xor_sync(full_warp, group_score, other * group_width);
        ahead += other_score > group_score ||
                 (other_score == group_score && (group ^ other) < group);
    }
    const bool admitted = ahead < top_groups;

    uint32_t lane_max = 0;
#pragma unroll
    for (int i = 0; i < experts_per_lane; ++i) {
        ranking[i] = admitted ? ranking[i] : 0;
        lane_max = max(lane_max, ranking[i]);
    }
    // Preserve exact order by retaining a 24-bit window of FP32 ordering bits.
    const uint32_t peak = warp_max(lane_max);
    const uint32_t floor = peak - min(peak, 0xfffffeu);
    uint32_t packed[experts_per_lane];
    int available = 0;
#pragma unroll
    for (int i = 0; i < experts_per_lane; ++i) {
        const bool fits = ranking[i] != 0 && ranking[i] >= floor;
        const int reverse_id = 255 - (first_expert + i * group_width);
        packed[i] = fits ? ((ranking[i] - floor + 1) << 8) | reverse_id : 0;
        available += static_cast<int>(fits);
    }
    // Each set bit accounts for at least one eligible expert.
    const bool use_packed = UseBallot
        ? __popc(__ballot_sync(full_warp, available > 0)) >= topk
        : warp_sum(available) >= topk;
    // Select IDs before computing final weights to keep scores out of the top-k loop.
    const int own = use_packed
        ? select_experts<true>(packed, first_expert, lane)
        : select_experts<false>(ranking, first_expert, lane);
    const float logit = __bfloat162float(logits[shared_column(own)]);
    const float own_score = __fdividef(1.0f, 1.0f + __expf(-logit));
    float score_total = own_score;
#pragma unroll
    for (int offset = 1; offset < topk; offset *= 2) {
        score_total += __shfl_xor_sync(full_warp, score_total, offset);
    }
    if (lane < topk) {
        indices[row * topk + lane] = own;
        weights[row * topk + lane] = 2.5f * own_score / score_total;
    }
}
}  // namespace
