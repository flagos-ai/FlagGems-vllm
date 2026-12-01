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

namespace megagate_qwen4096 {
constexpr int warp_width = 32;
constexpr unsigned all_lanes = 0xffffffffu;

template <int warps>
__global__ void route(const uint16_t* logits, float* weights, int32_t* ids, int tokens) {
    constexpr int experts = 512;
    constexpr int topk = 10;
    const int lane = threadIdx.x % warp_width;
    const int row = blockIdx.x * warps + threadIdx.x / warp_width;
    if (row >= tokens) {
        return;
    }

    uint32_t keys[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int expert = i * warp_width + lane;
        uint32_t bits = logits[row * experts + expert];
        if ((bits & 0x7fff) == 0) {
            bits = 0;
        }
        const uint32_t order = bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
        keys[i] = (order << 9) | (experts - 1 - expert);
    }

    // A per-lane reduction tree keeps the other 15 candidates available.
    uint32_t maxima[4];
#pragma unroll
    for (int group = 0; group < 4; ++group) {
        const int i = group * 4;
        maxima[group] = max(max(keys[i], keys[i + 1]), max(keys[i + 2], keys[i + 3]));
    }
    float max_logit = 0.0f;
    float my_score = 0.0f;
    int my_expert = 0;
    float total = 0.0f;
#pragma unroll
    for (int slot = 0; slot < topk; ++slot) {
        uint32_t winner = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
#pragma unroll
        for (int shift = 16; shift != 0; shift /= 2) {
            winner = max(winner, __shfl_xor_sync(all_lanes, winner, shift));
        }

        const int expert = experts - 1 - (winner & (experts - 1));
        const uint32_t order = winner >> 9;
        const uint32_t bits = order ^ ((order & 0x8000) ? 0x8000 : 0xffff);
        const float logit = __uint_as_float(bits << 16);
        if (slot == 0) {
            max_logit = logit;
        }
        const float score = __expf(logit - max_logit);
        total += score;
        if (lane == slot) {
            my_score = score;
            my_expert = expert;
        }

        if (slot + 1 < topk && lane == (expert & (warp_width - 1))) {
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                if (group == expert / (4 * warp_width)) {
                    const int start = group * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (start + i == expert / warp_width) {
                            keys[start + i] = 0;
                        }
                    }
                    maxima[group] = max(max(keys[start], keys[start + 1]),
                                        max(keys[start + 2], keys[start + 3]));
                }
            }
        }
    }
    if (lane < topk) {
        weights[row * topk + lane] = my_score / total;
        ids[row * topk + lane] = my_expert;
    }
}
}  // namespace megagate_qwen4096
