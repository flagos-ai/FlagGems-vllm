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

#include <musa_bf16.h>
#include <musa_runtime.h>
#include <mute/tensor.hpp>
#include <mutlass/device_kernel.h>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/gemm/kernel/gemm_universal.hpp>

#include <cstdint>
#include <stdexcept>

namespace {
using namespace mute;
using Data = mutlass::bfloat16_t;
using Problem = Shape<int, int, int>;
using RowStride = Stride<int64_t, _1, _0>;
constexpr int block_m = 32;
constexpr int hidden = 2048;
constexpr int experts = 256;
constexpr int topk = 8;
constexpr int warp_size = 32;
constexpr int lane_width = experts / warp_size;
constexpr unsigned full_warp = 0xffffffffu;

__device__ unsigned ordered_key(uint16_t raw, unsigned expert) {
    if ((raw & 0x7fffu) == 0) {
        raw = 0;
    }
    const unsigned order = raw ^ ((raw >> 15) ? 0xffffu : 0x8000u);
    return (order << 8) | (255u - expert);
}

__device__ float logit_of(unsigned key) {
    const unsigned order = key >> 8;
    const unsigned raw = order ^ ((order >> 15) ? 0x8000u : 0xffffu);
    return __uint_as_float(raw << 16);
}

__device__ void pick_experts(const uint16_t* logits, float* weights, int32_t* ids,
                             int lane) {
    unsigned keys[lane_width];
#pragma unroll
    for (int i = 0; i < lane_width; ++i) {
        const unsigned expert = lane + i * warp_size;
        keys[i] = ordered_key(logits[expert], expert);
    }

#pragma unroll
    for (int width = 2; width <= lane_width; width *= 2) {
#pragma unroll
        for (int delta = width / 2; delta > 0; delta /= 2) {
#pragma unroll
            for (int i = 0; i < lane_width; ++i) {
                const int peer = i ^ delta;
                if (peer > i) {
                    const unsigned a = keys[i];
                    const unsigned b = keys[peer];
                    const bool swap = (i & width) == 0 ? b > a : b < a;
                    keys[i] = swap ? b : a;
                    keys[peer] = swap ? a : b;
                }
            }
        }
    }

    unsigned own_key = 0;
    float first = 0;
#pragma unroll
    for (unsigned step = 0; step < topk; ++step) {
        unsigned best = keys[0];
#pragma unroll
        for (int delta = warp_size / 2; delta > 0; delta /= 2) {
            best = max(best, __shfl_xor_sync(full_warp, best, delta));
        }
        if (step == 0) {
            first = logit_of(best);
        }
        if (lane == step) {
            own_key = best;
        }
        if (keys[0] == best && step + 1 < topk) {
#pragma unroll
            for (int i = 0; i < lane_width - 1; ++i) {
                keys[i] = keys[i + 1];
            }
            keys[lane_width - 1] = 0;
        }
    }
    const float own_weight = lane < topk ? __expf(logit_of(own_key) - first) : 0;
    float sum = own_weight;
#pragma unroll
    for (int delta = topk / 2; delta > 0; delta /= 2) {
        sum += __shfl_xor_sync(full_warp, sum, delta);
    }
    if (lane < topk) {
        weights[lane] = own_weight / sum;
        ids[lane] = 255u - (own_key & 0xffu);
    }
}

struct RouteEpilogue {
    using ElementC = Data;
    using ElementD = Data;
    using StrideC = RowStride;
    using StrideD = RowStride;
    static constexpr int NumBarriers = 0;

    struct SharedStorage {
        alignas(256) uint16_t logits[block_m * experts];
    };

    struct Arguments {
        float* weights;
        int32_t* ids;
    };

    using Params = Arguments;
    Params params;

    template<class Shape>
    static Params to_underlying_arguments(const Shape&, const Arguments& args, void*) {
        return args;
    }

    template<class Shape>
    static bool can_implement(const Shape&, const Arguments&) {
        return true;
    }

    template<class ProblemShape, class BlockShape, class Coord,
             class Accumulators, class MMA, class Residue>
    MUTLASS_DEVICE void operator()(const ProblemShape& shape, const BlockShape& block,
                                  const Coord& coord, const Accumulators& acc,
                                  MMA mma, const Residue&, int tid, char* shared) {
        const int first = get<0>(coord) * block_m;
        const int tokens = get<0>(shape);
        const auto identity = make_identity_tensor(take<0, 2>(block));
        const auto coords = mma.get_thread_slice(tid).partition_C(identity);
        auto& tile = *reinterpret_cast<SharedStorage*>(shared);

        __syncthreads();
        MUTE_UNROLL
        for (int index = 0; index < size(acc); ++index) {
            auto mn = coords(index);
            tile.logits[get<0>(mn) * experts + get<1>(mn)] =
                __bfloat16_as_ushort(__float2bfloat16_rn(acc(index)));
        }
        __syncthreads();

        for (int i = tid / warp_size; i < block_m && first + i < tokens;
             i += blockDim.x / warp_size) {
            auto offset = (first + i) * topk;
            pick_experts(tile.logits + i * experts, params.weights + offset,
                         params.ids + offset, tid % warp_size);
        }
    }
};

struct Gate {
    using Tile = Shape<Int<block_m>, Int<experts>, _64>;
    using Mainloop = typename mutlass::gemm::collective::CollectiveBuilder<
        mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
        Data, RowStride, 8, Data, RowStride, 8,
        float, Tile, Shape<_1, _1, _1>, _3,
        mutlass::gemm::KernelTme>::CollectiveOp;
    using Kernel = mutlass::gemm::kernel::GemmUniversal<
        Problem, Mainloop, RouteEpilogue>;
    typename Kernel::Params params;

    Gate(const void* x, const void* w, int tokens)
        : params(Kernel::to_underlying_arguments({
            mutlass::gemm::GemmUniversalMode::kGemm,
            make_shape(tokens, experts, hidden),
            {static_cast<const Data*>(x), RowStride{hidden, _1{}, _0{}},
             static_cast<const Data*>(w), RowStride{hidden, _1{}, _0{}}},
            {nullptr, nullptr},
        }, nullptr)) {
        constexpr int smem = Kernel::SharedStorageSize;
        if constexpr (smem >= 48 * 1024) {
            if (musaFuncSetAttribute(
                    reinterpret_cast<const void*>(mutlass::device_kernel<Kernel>),
                    musaFuncAttributeMaxDynamicSharedMemorySize, smem) != musaSuccess) {
                throw std::runtime_error("could not configure Qwen shared memory");
            }
        }
    }

    int launch(musaStream_t stream, float* weights, int32_t* ids) {
        auto args = params;
        args.epilogue.weights = weights;
        args.epilogue.ids = ids;
        mutlass::device_kernel<Kernel><<<Kernel::get_grid_shape(args), Kernel::get_block_shape(),
                                        Kernel::SharedStorageSize, stream>>>(args);
        return musaPeekAtLastError();
    }
};
}

extern "C" void* qwen2048_create(const void* x, const void* weight,
                                 int tokens) noexcept {
    try {
        return new Gate(x, weight, tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" int qwen2048_launch(void* owner, void* stream, float* weights,
                               int32_t* ids) noexcept {
    return static_cast<Gate*>(owner)->launch(reinterpret_cast<musaStream_t>(stream),
                                             weights, ids);
}

extern "C" void qwen2048_destroy(void* owner) noexcept {
    delete static_cast<Gate*>(owner);
}
