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


// MP31 non-warp-specialized TME+SQMMA with native DSV4 epilogue.
#include <musa_runtime.h>
#include <mute/tensor.hpp>
#include <mutlass/device_kernel.h>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/gemm/kernel/gemm_universal.hpp>
#include <cstdint>

namespace {
using namespace mute;
using BF16 = mutlass::bfloat16_t;
using Problem = Shape<int, int, int>;
using InStride = Stride<int64_t, _1, _0>;
using OutStride = Stride<int64_t, _1, _0>;
#ifndef TILE_M
#define TILE_M 32
#endif
#ifndef TILE_K
#define TILE_K 64
#endif
#ifndef STAGES
#define STAGES 3
#endif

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

__device__ __forceinline__ void route(const float* __restrict__ logits,
                                      const float* __restrict__ bias,
                                      float* __restrict__ weights,
                                      int64_t* __restrict__ ids, int lane) {

    // Consecutive IDs within each lane allow a warp ballot to resolve ties
    // after a score-only shuffle reduction. Both inputs are 16-byte aligned.
    const float4* row_vectors = reinterpret_cast<const float4*>(logits);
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
        score[e] = sqrt_softplus<true>(x[e]);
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
#ifdef WARP_REDUCE_MAX
        const uint32_t bits = __float_as_uint(local_max == 0.0f ? 0.0f : local_max);
        const uint32_t order = bits ^ (bits >> 31 ? 0xffffffffu : 0x80000000u);
        const uint32_t warp_best = __reduce_max_sync(full_warp, order);
        const int owner = __ffs(__ballot_sync(full_warp, warp_best == order)) - 1;
#else
        float warp_best = local_max;
#pragma unroll
        for (int stride = warp_size / 2; stride > 0; stride /= 2) {
            warp_best = fmaxf(warp_best, __shfl_xor_sync(full_warp, warp_best, stride));
        }
        const int owner = __ffs(__ballot_sync(full_warp, warp_best == local_max)) - 1;
#endif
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
        weights[lane] = output_weight * (1.5f / denominator);
        ids[lane] = output_id;
    }
}


struct Epilogue {
    using ElementC = float;
    using ElementD = float;
    using StrideC = OutStride;
    using StrideD = OutStride;
    static constexpr int NumBarriers = 0;

    struct SharedStorage {
        alignas(256) float logits[TILE_M * experts];
    };

    struct Arguments {
        const float* bias;
        float* weights;
        int64_t* ids;
    };
    using Params = Arguments;
    Params params;

    template<class ShapeType>
    static Params to_underlying_arguments(const ShapeType&, const Arguments& args, void*) {
        return args;
    }

    template<class ShapeType>
    static bool can_implement(const ShapeType&, const Arguments&) {
        return true;
    }

    template<class ProblemShape, class BlockShape, class Coord, class Acc, class MMA, class Residue>
    MUTLASS_DEVICE void operator()(const ProblemShape& shape, const BlockShape& block,
                                   const Coord& coord, const Acc& acc, MMA tiled_mma,
                                   const Residue&, int tid, char* shared) {
        const int first_row = get<0>(coord) * TILE_M;
        const int tokens = get<0>(shape);
        const auto identity = make_identity_tensor(take<0, 2>(block));
        const auto coords = tiled_mma.get_thread_slice(tid).partition_C(identity);
        auto& tile = *reinterpret_cast<SharedStorage*>(shared);

        __syncthreads();
        MUTE_UNROLL
        for (int index = 0; index < size(acc); ++index) {
            auto mn = coords(index);
            tile.logits[get<0>(mn) * experts + get<1>(mn)] = acc(index);
        }
        __syncthreads();

        const int warp = tid / warp_size;
        const int lane = tid % warp_size;
        const int warps = blockDim.x / warp_size;
        for (int row = warp; row < TILE_M && first_row + row < tokens; row += warps) {
            route(tile.logits + row * experts, params.bias,
                  params.weights + (first_row + row) * topk,
                  params.ids + (first_row + row) * topk, lane);
        }
    }
};

constexpr int hidden = 4096;
using Tile = Shape<Int<TILE_M>, Int<experts>, Int<TILE_K>>;
using Mainloop = typename mutlass::gemm::collective::CollectiveBuilder<
    mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
    BF16, InStride, 8, BF16, InStride, 8,
    float, Tile, Shape<_1, _1, _1>, Int<STAGES>, mutlass::gemm::KernelTme>::CollectiveOp;
using Kernel = mutlass::gemm::kernel::GemmUniversal<Problem, Mainloop, Epilogue>;

struct Plan {
    Kernel::Params input;
};
}

extern "C" void* dsv4_prepare(const void* x, const void* w, int tokens) {
    constexpr int shared_bytes = Kernel::SharedStorageSize;
    if (musaFuncSetAttribute(
            reinterpret_cast<const void*>(mutlass::device_kernel<Kernel>),
            musaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes)
        != musaSuccess) {
        return nullptr;
    }

    auto params = Kernel::to_underlying_arguments({
        mutlass::gemm::GemmUniversalMode::kGemm,
        make_shape(tokens, experts, hidden),
        {static_cast<const BF16*>(x), InStride{hidden, _1{}, _0{}},
         static_cast<const BF16*>(w), InStride{hidden, _1{}, _0{}}},
        {nullptr, nullptr, nullptr}
    }, nullptr);
    return new Plan{params};
}

extern "C" void dsv4_close(void* state) {
    delete static_cast<Plan*>(state);
}

extern "C" int dsv4_launch(const void* state, void* stream, const float* bias,
                           float* weights, int64_t* ids) {
    auto params = static_cast<const Plan*>(state)->input;
    params.epilogue.bias = bias;
    params.epilogue.weights = weights;
    params.epilogue.ids = ids;
    mutlass::device_kernel<Kernel><<<Kernel::get_grid_shape(params),
        Kernel::get_block_shape(), Kernel::SharedStorageSize,
        static_cast<musaStream_t>(stream)>>>(params);
    return musaPeekAtLastError();
}
