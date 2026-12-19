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

#include "_megagate_projection.h"

#include <musa_bf16.h>
#include <mutlass/gemm/kernel/gemm_universal.hpp>

#include <cstdint>
#include <stdexcept>

namespace {
struct Plan {
    virtual ~Plan() = default;
    virtual int launch(musaStream_t, float*, int32_t*) = 0;
};

namespace short_gate {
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

struct Gate final : Plan {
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

    int launch(musaStream_t stream, float* weights, int32_t* ids) override {
        auto args = params;
        args.epilogue.weights = weights;
        args.epilogue.ids = ids;
        mutlass::device_kernel<Kernel><<<Kernel::get_grid_shape(args), Kernel::get_block_shape(),
                                        Kernel::SharedStorageSize, stream>>>(args);
        return musaPeekAtLastError();
    }
};
}  // namespace short_gate

namespace transposed {
using namespace mute;

constexpr int warp_size = 32;
constexpr int route_lanes = 16;

__device__ __forceinline__ unsigned route_mask() {
    return 0xffffu << (threadIdx.x & 16);
}
constexpr int experts = 256;
constexpr int topk = 8;
constexpr int hidden = 2048;

__device__ __forceinline__ unsigned ordered_key(unsigned bits, unsigned expert) {
    if ((bits & 0x7fffu) == 0) {
        bits = 0;
    }
    const unsigned order = bits ^ ((bits & 0x8000u) != 0 ? 0xffffu : 0x8000u);
    return (order << 8) | (experts - 1u - expert);
}

__device__ __forceinline__ float decode_score(unsigned key) {
    const unsigned order = key >> 8;
    const unsigned bf16 = order ^ (order & 0x8000u ? 0x8000u : 0xffffu);
    return __uint_as_float(bf16 << 16);
}

struct RoutingOutput {
    float* weights;
    int32_t* ids;
};

__device__ __forceinline__ int shared_col(int row, int col) {
    return col ^ ((row & 7) * 8);
}

__device__ __forceinline__ unsigned maximum_key(unsigned key) {
#pragma unroll
    for (int offset = route_lanes / 2; offset > 0; offset /= 2) {
        key = max(key, __shfl_xor_sync(route_mask(), key, offset, route_lanes));
    }
    return key;
}

__device__ __forceinline__ void route_row(const __mt_bfloat16* logits, const RoutingOutput& out,
                                           int local_row, int row, int lane) {
    unsigned head = 0;
    unsigned next = 0;
    unsigned reserve = 0;
    const auto* words = reinterpret_cast<const uint32_t*>(logits);
#pragma unroll
    for (int v = 0; v < experts / (2 * route_lanes); ++v) {
        const int col = 2 * (lane + v * route_lanes);
        const unsigned pair = words[shared_col(local_row, col) / 2];
        const unsigned first = ordered_key(pair & 0xffffu, col);
        const unsigned second = ordered_key(pair >> 16, col + 1);
        const unsigned lo = min(first, second);
        const unsigned hi = max(first, second);
        const unsigned lower = min(head, hi);
        head = max(head, hi);
        const unsigned third = min(next, lower);
        next = max(next, lower);
        reserve = max(reserve, third);
        const unsigned second_lower = min(next, lo);
        next = max(next, lo);
        reserve = max(reserve, second_lower);
    }
    unsigned own = 0;
#pragma unroll 1
    for (int slot = 0; slot < topk; ++slot) {
        const unsigned winner = maximum_key(head);
        if (head == winner) {
            if (next != 0) {
                head = next;
                next = reserve;
                reserve = 0;
            } else if (slot + 1 < topk) {
                // Only the winning lane advances. If its cache is empty, find
                // the next smaller stable key from the same logits.
                head = 0;
#pragma unroll
                for (int v = 0; v < experts / (2 * route_lanes); ++v) {
                    const int col = 2 * (lane + v * route_lanes);
                    const unsigned pair = words[shared_col(local_row, col) / 2];
                    const unsigned first = ordered_key(pair & 0xffffu, col);
                    const unsigned second = ordered_key(pair >> 16, col + 1);
                    head = max(head, first < winner ? first : 0u);
                    head = max(head, second < winner ? second : 0u);
                }
            }
        }
        if (lane == slot) {
            own = winner;
        }
    }
    const float peak = decode_score(__shfl_sync(route_mask(), own, 0, route_lanes));
    const float score = lane < topk ? __expf(decode_score(own) - peak) : 0.0f;
    float sum = score;
#pragma unroll
    for (int offset = route_lanes / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(route_mask(), sum, offset, route_lanes);
    }
    if (lane < topk) {
        out.weights[row * topk + lane] = score / sum;
        out.ids[row * topk + lane] = experts - 1 - (own & (experts - 1));
    }
}

template <int TokenTile>
struct Schedule {
    using Projection = megagate::Projection<experts, hidden, TokenTile, 32, 3, 2>;
    static constexpr int block_threads = Projection::projection_warps * warp_size;
    static constexpr int mainloop_bytes = Projection::mainloop_bytes;
    static constexpr int route_bytes = TokenTile * experts * sizeof(__mt_bfloat16);
    static constexpr int shared_bytes = mainloop_bytes > route_bytes ? mainloop_bytes : route_bytes;

    struct Args {
        typename Projection::Params input;
        RoutingOutput output;
        int tokens;
    };
};

template <int TokenTile>
__global__ __launch_bounds__(Schedule<TokenTile>::block_threads, 1)
void kernel(MUTLASS_GRID_CONSTANT typename Schedule<TokenTile>::Args const args) {
    using Config = Schedule<TokenTile>;
    using Projection = typename Config::Projection;
    extern __shared__ char shared[] __attribute__((aligned(256)));
    const int tid = threadIdx.x;
    const int first_token = blockIdx.x * TokenTile;
    const auto accumulator = Projection::project(args.input, args.tokens, shared);
    auto* logits = reinterpret_cast<__mt_bfloat16*>(shared);
    if (Projection::is_consumer()) {
        const auto coords = Projection::coordinates();
        MUTE_STATIC_ASSERT_V(size(coords) == size(accumulator));
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(accumulator); ++i) {
            const auto position = coords(i);
            const int row = get<1>(position);
            const int expert = get<0>(position);
            logits[row * experts + shared_col(row, expert)] = __float2bfloat16_rn(accumulator(i));
        }
    }
    __syncthreads();

    const int lane = tid % route_lanes;
    for (int row = tid / route_lanes; row < TokenTile && first_token + row < args.tokens;
         row += Config::block_threads / route_lanes) {
        route_row(logits + row * experts, args.output, row, first_token + row, lane);
    }
}

template <int TokenTile>
struct Prepared final : Plan {
    using Config = Schedule<TokenTile>;
    using Projection = typename Config::Projection;
    typename Projection::Params input;
    int tokens;

    Prepared(const void* x, const void* weight, int count)
        : input(Projection::descriptors(x, weight, count)), tokens(count) {
        if (musaFuncSetAttribute(
                kernel<TokenTile>, musaFuncAttributeMaxDynamicSharedMemorySize,
                Config::shared_bytes) != musaSuccess) {
            throw std::runtime_error("could not configure Qwen H2048 shared memory");
        }
    }

    int launch(musaStream_t stream, float* weights, int32_t* ids) override {
        const int blocks = (tokens + TokenTile - 1) / TokenTile;
        kernel<TokenTile><<<blocks, Config::block_threads, Config::shared_bytes, stream>>>(
            typename Config::Args{input, {weights, ids}, tokens});
        return musaPeekAtLastError();
    }
};
}  // namespace transposed
}  // namespace

extern "C" void* qwen2048_create(const void* x, const void* weight, int tokens) noexcept {
    try {
        if (tokens < 2048) {
            return new short_gate::Gate(x, weight, tokens);
        }
        if (tokens <= 3104) {
            return new transposed::Prepared<32>(x, weight, tokens);
        }
        return new transposed::Prepared<96>(x, weight, tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" int qwen2048_launch(void* plan, void* stream, float* weights, int32_t* ids) noexcept {
    return static_cast<Plan*>(plan)->launch(static_cast<musaStream_t>(stream), weights, ids);
}

extern "C" void qwen2048_destroy(void* plan) noexcept {
    delete static_cast<Plan*>(plan);
}
