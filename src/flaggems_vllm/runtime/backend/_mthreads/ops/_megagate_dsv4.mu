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


// Fuse DSV4's BF16 projection and sqrt-softplus routing on MP31.
#include <cstdint>
#include <stdexcept>

#include <musa_runtime.h>
#include <mute/tensor.hpp>
#include <mutlass/arch/barrier.hpp>
#include <mutlass/device_kernel.h>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/util/packed_stride.hpp>

namespace {
using namespace mute;

using Data = mutlass::bfloat16_t;
using InputA = mutlass::layout::RowMajor;
using InputB = mutlass::layout::ColumnMajor;
using Problem = Shape<int, int, int>;

constexpr unsigned full_warp = 0xffffffffu;
constexpr int warp_size = 32;
constexpr int experts = 256;
constexpr int topk = 6;
constexpr int hidden = 4096;
constexpr int expert_squads = 2;

struct RoutingOutput {
    const float* bias;
    float* weights;
    int64_t* ids;
};

__device__ __forceinline__ float sqrt_softplus(float x) {
    const float exp_x = __expf(x);
    // Preserve small positive softplus values when 1 + exp(x) rounds to one.
    const float softplus = x < -7.0f
        ? exp_x * fmaf(exp_x, fmaf(exp_x, 1.0f / 3.0f, -0.5f), 1.0f)
        : __logf(1.0f + exp_x);
    return sqrtf(x > 20.0f ? x : softplus);
}

template <int Lanes>
__device__ __forceinline__ void route_row(const float* __restrict__ logits,
                                           const RoutingOutput& out, int row,
                                          int lane, unsigned mask) {
    constexpr int experts_per_lane = experts / Lanes;
    float ranking[experts_per_lane];
#pragma unroll
    for (int e = 0; e < experts_per_lane; e += 4) {
        const int expert = lane * experts_per_lane + e;
        const float4 x = *reinterpret_cast<const float4*>(logits + expert);
        const float4 b = *reinterpret_cast<const float4*>(out.bias + expert);
        ranking[e + 0] = sqrt_softplus(x.x) + b.x;
        ranking[e + 1] = sqrt_softplus(x.y) + b.y;
        ranking[e + 2] = sqrt_softplus(x.z) + b.z;
        ranking[e + 3] = sqrt_softplus(x.w) + b.w;
    }

    int output_id = 0;
#pragma unroll
    for (int slot = 0; slot < topk; ++slot) {
        int local = 0;
        float best = ranking[0];
#pragma unroll
        for (int e = 1; e < experts_per_lane; ++e) {
            const bool take = ranking[e] > best;
            local = take ? e : local;
            best = take ? ranking[e] : best;
        }
        int chosen = lane * experts_per_lane + local;
#pragma unroll
        for (int stride = Lanes / 2; stride > 0; stride /= 2) {
            const float peer = __shfl_xor_sync(mask, best, stride, Lanes);
            const int peer_id = __shfl_xor_sync(mask, chosen, stride, Lanes);
            const bool take = peer > best || (peer == best && peer_id < chosen);
            best = take ? peer : best;
            chosen = take ? peer_id : chosen;
        }
        const int owner = chosen / experts_per_lane;
#pragma unroll
        for (int e = 0; e < experts_per_lane; ++e) {
            if (lane == owner && e == local) {
                ranking[e] = -INFINITY;
            }
        }
        if (lane == slot) {
            output_id = chosen;
        }
    }

    // Compute the unbiased weights only for the selected experts.
    const float weight = lane < topk ? sqrt_softplus(logits[output_id]) : 0.0f;
    float total = weight;
#pragma unroll
    for (int stride = 4; stride > 0; stride /= 2) {
        total += __shfl_xor_sync(mask, total, stride, Lanes);
    }
    if (lane < topk) {
        const float denominator = total > 0.0f ? total : 1.0f;
        out.weights[row * topk + lane] = weight * (1.5f / denominator);
        out.ids[row * topk + lane] = output_id;
    }
}

template <int TokenTile, int KTile, int Stages, int RouteLanes>
struct Schedule {
    // W·Xᵀ places experts on M, letting SQMMA squads partition them.
    static constexpr int token_tile = TokenTile;
    static constexpr int k_tile = KTile;
    static constexpr int route_lanes = RouteLanes;
    using Tile = Shape<Int<experts>, Int<TokenTile>, Int<KTile>>;
    using Builder = mutlass::gemm::collective::CollectiveBuilder<
        mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
        Data, InputA, 8, Data, InputB, 8, float, Tile, Shape<_1, _1, _1>,
        mutlass::gemm::collective::StageCount<Stages>,
        mutlass::gemm::KernelTmeWarpSpecialized>;
    using TiledMma = decltype(make_tiled_mma(
        typename Builder::SqmmaOp{}, Layout<Shape<Int<expert_squads>, _1, _1>>{}));
    using Mainloop = mutlass::gemm::collective::CollectiveMma<
        typename Builder::DispatchPolicy, Tile,
        Data, mutlass::gemm::TagToStrideA_t<InputA>,
        Data, mutlass::gemm::TagToStrideB_t<InputB>, TiledMma,
        typename Builder::GmemTiledCopyA, typename Builder::SmemLayoutAtomA, void, mute::identity,
        typename Builder::GmemTiledCopyB, typename Builder::SmemLayoutAtomB, void, mute::identity>;

    static constexpr int consumer_warps = Mainloop::NumTCEWarps;
    static constexpr int block_warps = consumer_warps + mutlass::NumWarpsPerWarpSquad;
    static constexpr int block_threads = block_warps * warp_size;
    static constexpr int mainloop_bytes = sizeof(typename Mainloop::SharedStorage);
    static constexpr int route_bytes = TokenTile * experts * sizeof(float);
    static constexpr int shared_bytes = mainloop_bytes > route_bytes ? mainloop_bytes : route_bytes;

    struct Args {
        typename Mainloop::Params input;
        RoutingOutput output;
        int tokens;
    };
};

template <typename State>
__device__ auto producer_start_state(int)
    -> decltype(State{0, 0, State::InitialProducerPhase}) {
    return {0, 0, State::InitialProducerPhase};
}

template <typename State>
__device__ State producer_start_state(long) {
    // Older MP31 pipeline states store stage, phase, and iteration count.
    return {0, 1, 0};
}

template <typename Config>
__global__ __launch_bounds__(Config::block_threads, 1)
void kernel(MUTLASS_GRID_CONSTANT typename Config::Args const args) {
    constexpr int token_rows = Config::token_tile;
    using Mainloop = typename Config::Mainloop;
    using Tile = typename Config::Tile;
    extern __shared__ char shared[] __attribute__((aligned(256)));
    const int tid = threadIdx.x;
    const int squad = mutlass::canonical_warp_squad_idx();
    const bool producer = squad == 0;
    const int token_block = blockIdx.x;
    const int first_token = token_block * token_rows;

    mutlass::arch::allocate_async_barriers(Mainloop::NumBarriers);
    Mainloop mainloop;
    const auto shape = make_shape(experts, args.tokens, hidden, Int<1>{});
    const auto inputs = mainloop.load_init(shape, args.input);
    const auto m_coord = idx2crd(0, mute::shape<2>(get<0>(inputs)));
    const auto n_coord = idx2crd(token_block, mute::shape<2>(get<1>(inputs)));
    const auto l_coord = idx2crd(0, mute::shape<4>(get<1>(inputs)));
    const auto coord = make_coord(m_coord, n_coord, _, l_coord);

    typename Mainloop::PipelineDataParams data_config;
    data_config.transaction_bytes = Mainloop::TmeTransactionBytesMK + Mainloop::TmeTransactionBytesNK;
    data_config.num_consumers = Config::consumer_warps;
    data_config.num_producers = 1;
    typename Mainloop::MainloopPipelineData pipeline(data_config);
    typename Mainloop::PipelineSequenceParams sequence_config;
    sequence_config.group_size = mutlass::NumWarpsPerWarpSquad;
    sequence_config.group_id = squad - 1;
    typename Mainloop::MainloopPipelineSequence sequence(
        sequence_config, Mainloop::MainloopPipelineData::NumBarriers);
    typename Mainloop::PipelineState read_state;
    auto write_state = producer_start_state<typename Mainloop::PipelineState>(0);
    __syncthreads();

    typename Mainloop::TiledMma tiled_mma;
    auto accumulator = partition_fragment_C(tiled_mma, take<0, 2>(Tile{}));
    constexpr int k_tiles = hidden / Config::k_tile;
    if (producer) {
        const auto g_b = get<1>(inputs)(_, _, n_coord, _, l_coord);
        const auto k_iter = make_coord_iterator(mute::shape<2>(g_b));
        mainloop.load(inputs, coord, k_iter, k_tiles, shared, args.input, pipeline, write_state);
    } else {
        mainloop.mma(inputs, coord, accumulator, k_tiles, tid, shared,
                     pipeline, sequence, read_state);
    }
    __syncthreads();

    // Reuse the drained TME staging buffer for row-major FP32 logits.
    auto* logits = reinterpret_cast<float*>(shared);
    if (!producer) {
        const auto identity = make_identity_tensor(Shape<Int<experts>, Int<token_rows>>{});
        const auto coords = tiled_mma.get_thread_slice(tid).partition_C(identity);
        MUTE_STATIC_ASSERT_V(size(coords) == size(accumulator));
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(accumulator); ++i) {
            const auto position = coords(i);
            const int row = get<1>(position);
            const int expert = get<0>(position);
            logits[row * experts + expert] = accumulator(i);
        }
    }
    __syncthreads();

    constexpr int lanes = Config::route_lanes;
    constexpr int groups_per_warp = warp_size / lanes;
    constexpr unsigned group_mask = full_warp >> (warp_size - lanes);
    const int group = tid / lanes;
    const int lane = tid % lanes;
    const unsigned mask = group_mask << ((group % groups_per_warp) * lanes);
    for (int row = group; row < token_rows && first_token + row < args.tokens;
         row += Config::block_threads / lanes) {
        route_row<lanes>(logits + row * experts, args.output, first_token + row, lane, mask);
    }
}

struct Plan {
    virtual ~Plan() = default;
    virtual int launch(musaStream_t, const float*, float*, int64_t*) const = 0;
};

template <typename Config>
struct Prepared final : Plan {
    using Mainloop = typename Config::Mainloop;
    typename Mainloop::Params input;
    int tokens;

    Prepared(const void* x, const void* weight, int count)
        : input(descriptors(x, weight, count)), tokens(count) {
        if (musaFuncSetAttribute(
                kernel<Config>, musaFuncAttributeMaxDynamicSharedMemorySize,
                Config::shared_bytes) != musaSuccess) {
            throw std::runtime_error("could not configure DeepSeek V4 shared memory");
        }
    }

    static typename Mainloop::Params descriptors(const void* x, const void* weight, int tokens) {
        const auto weight_stride = mutlass::make_mute_packed_stride(
            typename Mainloop::StrideA{}, {experts, hidden, 1});
        const auto x_stride = mutlass::make_mute_packed_stride(
            typename Mainloop::StrideB{}, {tokens, hidden, 1});
        return Mainloop::to_underlying_arguments(
            Problem{experts, tokens, hidden},
            {static_cast<const Data*>(weight), weight_stride,
             static_cast<const Data*>(x), x_stride}, nullptr);
    }

    int launch(musaStream_t stream, const float* bias, float* weights, int64_t* ids) const override {
        const int blocks = (tokens + Config::token_tile - 1) / Config::token_tile;
        kernel<Config><<<blocks, Config::block_threads, Config::shared_bytes, stream>>>(
            typename Config::Args{input, {bias, weights, ids}, tokens});
        return musaPeekAtLastError();
    }
};
}  // namespace

extern "C" void* dsv4_prepare(const void* x, const void* weight, int tokens) noexcept {
    try {
        switch (tokens) {
            case 1028:
                return new Prepared<Schedule<32, 64, 2, 8>>(x, weight, tokens);
            case 2048:
            case 3076:
            case 3805:
                return new Prepared<Schedule<64, 64, 3, 16>>(x, weight, tokens);
            case 4100:
            case 4835:
                return new Prepared<Schedule<96, 64, 3, 8>>(x, weight, tokens);
            case 7884:
            case 8221:
            case 13021:
            case 16384:
                return new Prepared<Schedule<96, 32, 3, 16>>(x, weight, tokens);
        }
    } catch (...) {
    }
    return nullptr;
}

extern "C" int dsv4_launch(const void* plan, void* stream, const float* bias,
                           float* weights, int64_t* ids) noexcept {
    return static_cast<const Plan*>(plan)->launch(static_cast<musaStream_t>(stream), bias, weights, ids);
}

extern "C" void dsv4_close(void* plan) noexcept {
    delete static_cast<Plan*>(plan);
}
