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

namespace megagate_qwen2048 {
constexpr unsigned full_warp = 0xffffffffu;
constexpr unsigned warp_size = 32;
constexpr int experts = 256;
constexpr int topk = 8;

template <int offset = 16>
__device__ unsigned warp_max(unsigned value) {
#pragma unroll
    for (int delta = offset; delta > 0; delta >>= 1) {
        const unsigned other = __shfl_xor_sync(full_warp, value, delta);
        value = value > other ? value : other;
    }
    return value;
}

__device__ unsigned pack(uint16_t raw, unsigned expert) {
    if ((raw & 0x7fffu) == 0) {
        raw = 0;
    }
    const unsigned order = raw ^ ((raw >> 15) ? 0xffffu : 0x8000u);
    return (order << 8) | (255u - expert);
}

__device__ float unpack(unsigned key) {
    const unsigned order = key >> 8;
    const unsigned raw = order ^ ((order >> 15) ? 0x8000u : 0xffffu);
    return __uint_as_float(raw << 16);
}

template <int warps, bool local_sort>
__global__ void route(const uint16_t* logits, float* weights, int32_t* ids, int tokens) {
    const auto lane = threadIdx.x % warp_size;
    const auto row = blockIdx.x * warps + threadIdx.x / warp_size;
    if (row >= tokens) {
        return;
    }

    unsigned keys[experts / warp_size];
#pragma unroll
    for (int slot = 0; slot < experts / warp_size; ++slot) {
        unsigned expert = lane + slot * warp_size;
        keys[slot] = pack(logits[row * experts + expert], expert);
    }

    if constexpr (local_sort) {
#pragma unroll
        for (int width = 2; width <= experts / warp_size; width *= 2) {
#pragma unroll
            for (int delta = width / 2; delta > 0; delta /= 2) {
#pragma unroll
                for (int slot = 0; slot < experts / warp_size; ++slot) {
                    int peer = slot ^ delta;
                    if (peer > slot) {
                        unsigned a = keys[slot];
                        unsigned b = keys[peer];
                        const bool descending = (slot & width) == 0;
                        const bool swap = descending ? b > a : b < a;
                        keys[slot] = swap ? b : a;
                        keys[peer] = swap ? a : b;
                    }
                }
            }
        }
    }

    unsigned own_key = 0;
    float first = 0.0f;
#pragma unroll
    for (unsigned step = 0; step < topk; ++step) {
        unsigned lane_best = keys[0];
        if constexpr (!local_sort) {
#pragma unroll
            for (int slot = 1; slot < experts / warp_size; ++slot) {
                lane_best = lane_best > keys[slot] ? lane_best : keys[slot];
            }
        }
        const unsigned selected = warp_max(lane_best);
        if (step == 0) {
            first = unpack(selected);
        }
        if (lane == step) {
            own_key = selected;
        }
        if constexpr (local_sort) {
            if (lane_best == selected) {
#pragma unroll
                for (int slot = 0; slot < experts / warp_size - 1; ++slot) {
                    keys[slot] = keys[slot + 1];
                }
                keys[experts / warp_size - 1] = 0;
            }
        } else {
#pragma unroll
            for (int slot = 0; slot < experts / warp_size; ++slot) {
                keys[slot] = keys[slot] == selected ? 0 : keys[slot];
            }
        }
    }

    const float own_weight = lane < topk ? __expf(unpack(own_key) - first) : 0.0f;
    float sum = own_weight;
#pragma unroll
    for (int delta = topk / 2; delta > 0; delta >>= 1) {
        sum += __shfl_xor_sync(full_warp, sum, delta);
    }
    if (lane < topk) {
        ids[row * topk + lane] = 255u - (own_key & 0xffu);
        weights[row * topk + lane] = own_weight / sum;
    }
}
}  // namespace megagate_qwen2048
