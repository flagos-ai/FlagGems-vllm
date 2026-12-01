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

namespace megagate_dsv4 {
constexpr unsigned full_warp = 0xffffffffu;
constexpr int warp_size = 32;
constexpr int experts = 256;
constexpr int topk = 6;
constexpr int experts_per_lane = experts / warp_size;

template <bool provider_math>
__device__ __forceinline__ float sqrt_softplus(float x) {
    if constexpr (provider_math) {
        const float exp_x = __expf(x);
        // The direct log rounds to zero in the negative tail. Use the
        // first three terms of log1p where the omitted terms are sub-ULP.
        const float softplus = x < -7.0f
            ? exp_x * fmaf(exp_x, fmaf(exp_x, 1.0f / 3.0f, -0.5f), 1.0f)
            : __logf(1.0f + exp_x);
        return sqrtf(x > 20.0f ? x : softplus);
    }
    return sqrtf(x > 20.0f ? x : log1pf(expf(x)));
}

template <int warps, bool provider_math>
__global__ void route(const float* __restrict__ logits, const float* __restrict__ bias,
                      float* __restrict__ weights, int64_t* __restrict__ ids, int tokens) {
    const int lane = threadIdx.x % warp_size;
    const int row = blockIdx.x * warps + threadIdx.x / warp_size;
    if (row >= tokens) {
        return;
    }

    // Consecutive IDs within each lane allow a warp ballot to resolve ties
    // after a score-only shuffle reduction. Both inputs are 16-byte aligned.
    const float4* row_vectors = reinterpret_cast<const float4*>(logits + row * experts);
    const float4* bias_vectors = reinterpret_cast<const float4*>(bias);
    const float4 x_lo = row_vectors[2 * lane];
    const float4 x_hi = row_vectors[2 * lane + 1];
    const float4 b_lo = bias_vectors[2 * lane];
    const float4 b_hi = bias_vectors[2 * lane + 1];
    const float x[experts_per_lane] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w,
                                       x_hi.x, x_hi.y, x_hi.z, x_hi.w};
    const float b[experts_per_lane] = {b_lo.x, b_lo.y, b_lo.z, b_lo.w,
                                       b_hi.x, b_hi.y, b_hi.z, b_hi.w};
    float score[experts_per_lane];
    float ranking[experts_per_lane];
#pragma unroll
    for (int e = 0; e < experts_per_lane; ++e) {
        score[e] = sqrt_softplus<provider_math>(x[e]);
        ranking[e] = score[e] + b[e];
    }

    float output_weight = 0.0f;
    int output_id = 0;
    float weight_sum = 0.0f;
#pragma unroll
    for (int slot = 0; slot < topk; ++slot) {
        int local = 0;
        float local_max = ranking[0];
#pragma unroll
        for (int e = 1; e < experts_per_lane; ++e) {
            if (ranking[e] > local_max) {
                local = e;
                local_max = ranking[e];
            }
        }
        float warp_best = local_max;
#pragma unroll
        for (int stride = warp_size / 2; stride > 0; stride /= 2) {
            warp_best = fmaxf(warp_best, __shfl_xor_sync(full_warp, warp_best, stride));
        }
        const int owner = __ffs(__ballot_sync(full_warp, warp_best == local_max)) - 1;
        float local_weight = 0.0f;
#pragma unroll
        for (int e = 0; e < experts_per_lane; ++e) {
            if (e == local) {
                local_weight = score[e];
                if (lane == owner) {
                    ranking[e] = -INFINITY;
                }
            }
        }
        const float weight = __shfl_sync(full_warp, local_weight, owner);
        const int chosen = __shfl_sync(full_warp, local, owner) + owner * experts_per_lane;
        weight_sum += weight;
        if (lane == slot) {
            output_weight = weight;
            output_id = chosen;
        }
    }
    if (lane < topk) {
        const float denominator = weight_sum > 0.0f ? weight_sum : 1.0f;
        weights[row * topk + lane] = output_weight * (1.5f / denominator);
        ids[row * topk + lane] = output_id;
    }
}
}  // namespace megagate_dsv4
