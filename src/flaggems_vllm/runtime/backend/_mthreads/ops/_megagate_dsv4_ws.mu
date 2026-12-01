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


// MP31 SQMMA/TME and shared-memory DSV4 routing in one GPU launch.
#include <cstdint>
#include <musa_runtime.h>
#include "mute/tensor.hpp"
#include "mutlass/arch/barrier.hpp"
#include "mutlass/device_kernel.h"
#include "mutlass/gemm/collective/collective_builder.hpp"
#include "mutlass/util/packed_stride.hpp"

namespace {
using namespace mute;
using BF16 = mutlass::bfloat16_t;
using Arch = mutlass::arch::Mp31;
using TensorOp = mutlass::arch::OpClassTensorOp;
using RowMajor = mutlass::layout::RowMajor;
using ColumnMajor = mutlass::layout::ColumnMajor;
#ifdef B_MN_MAJOR
using WeightLayout = RowMajor;
#else
using WeightLayout = ColumnMajor;
#endif
#ifndef TILE_M
#define TILE_M 64
#endif
#ifndef TILE_K
#define TILE_K 64
#endif
#ifndef STAGES
#define STAGES 3
#endif
#ifndef MIN_BLOCKS
#define MIN_BLOCKS 1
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

constexpr int hidden = 4096;
using Problem = Shape<int, int, int>;
using Tile = Shape<Int<TILE_M>, Int<experts>, Int<TILE_K>>;
using Cluster = Shape<_1, _1, _1>;
using Builder = mutlass::gemm::collective::CollectiveBuilder<
    Arch, TensorOp, BF16, RowMajor, 8, BF16, WeightLayout, 8, float, Tile, Cluster,
    mutlass::gemm::collective::StageCount<STAGES>,
    mutlass::gemm::KernelTmeWarpSpecialized>;
#ifdef ONE_ATOM
using Mainloop = mutlass::gemm::collective::CollectiveMma<
    typename Builder::DispatchPolicy, Tile,
    BF16, mutlass::gemm::TagToStrideA_t<RowMajor>,
    BF16, mutlass::gemm::TagToStrideB_t<WeightLayout>,
    decltype(mute::make_tiled_mma(typename Builder::SqmmaOp{})),
    typename Builder::GmemTiledCopyA, typename Builder::SmemLayoutAtomA, void, mute::identity,
    typename Builder::GmemTiledCopyB, typename Builder::SmemLayoutAtomB, void, mute::identity>;
#else
using Mainloop = typename Builder::CollectiveOp;
#endif
constexpr int consumer_warps = Mainloop::NumTCEWarps;
#ifdef ONE_PRODUCER
constexpr int block_warps = consumer_warps + 1;
#else
constexpr int block_warps = consumer_warps + mutlass::NumWarpsPerWarpSquad;
#endif
constexpr int block_threads = block_warps * warp_size;
constexpr int mainloop_bytes = sizeof(Mainloop::SharedStorage);
constexpr int route_bytes = TILE_M * experts * sizeof(float);
constexpr int shared_bytes = mainloop_bytes > route_bytes ? mainloop_bytes : route_bytes;

struct Plan {
    Mainloop::Params input;
    int tokens;
};

struct Args {
    Mainloop::Params input;
    const float* bias;
    float* weights;
    int64_t* ids;
    int tokens;
    uint64_t* times;
};

template <typename State>
__device__ auto producer_start_state(int)
    -> decltype(State{0, 0, State::InitialProducerPhase}) {
    // New MP31 pipeline states keep the barrier index separate from the stage.
    return {0, 0, State::InitialProducerPhase};
}

template <typename State>
__device__ State producer_start_state(long) {
    // Legacy pipeline state arguments are stage, phase, and iteration count.
    return {0, 1, 0};
}

__global__ __launch_bounds__(block_threads, MIN_BLOCKS)
void kernel(MUTLASS_GRID_CONSTANT Args const args) {
    extern __shared__ char shared[] __attribute__((aligned(256)));
    const int thread_idx = threadIdx.x;
    const int warp_idx = mutlass::canonical_warp_idx();
    const int squad_idx = mutlass::canonical_warp_squad_idx();
#ifdef ONE_PRODUCER
    const bool produce = warp_idx >= consumer_warps;
    const int squad = squad_idx;
#else
    const bool produce = squad_idx == 0;
    const int squad = squad_idx - 1;
#endif
    const int row_start = blockIdx.x * TILE_M;
    const uint64_t begin = args.times && thread_idx == 0 ? clock64() : 0;

    mutlass::arch::allocate_async_barriers(Mainloop::NumBarriers);
    Mainloop mainloop;
    const auto shape = make_shape(args.tokens, experts, hidden, Int<1>{});
    const auto inputs = mainloop.load_init(shape, args.input);
    const auto m_coord = idx2crd(int(blockIdx.x), mute::shape<2>(get<0>(inputs)));
    const auto n_coord = idx2crd(0, mute::shape<2>(get<1>(inputs)));
    const auto l_coord = idx2crd(0, mute::shape<4>(get<1>(inputs)));
    const auto coord = make_coord(m_coord, n_coord, _, l_coord);
    constexpr int k_tiles = hidden / TILE_K;

    typename Mainloop::PipelineDataParams data_config;
    data_config.transaction_bytes = Mainloop::TmeTransactionBytesMK
                                  + Mainloop::TmeTransactionBytesNK;
    data_config.num_consumers = consumer_warps;
    data_config.num_producers = 1;
    typename Mainloop::MainloopPipelineData pipeline(data_config);
    typename Mainloop::PipelineSequenceParams seq_config;
    seq_config.group_size = mutlass::NumWarpsPerWarpSquad;
    seq_config.group_id = squad;
    typename Mainloop::MainloopPipelineSequence sequence(
        seq_config, Mainloop::MainloopPipelineData::NumBarriers);
    typename Mainloop::PipelineState read_state;
    auto write_state = producer_start_state<typename Mainloop::PipelineState>(0);
    __syncthreads();

    typename Mainloop::TiledMma tiled_mma;
    auto accum = partition_fragment_C(tiled_mma, take<0, 2>(Tile{}));
    if (produce) {
        const auto g_b = get<1>(inputs)(_, _, n_coord, _, l_coord);
        const auto k_iter = make_coord_iterator(mute::shape<2>(g_b));
        mainloop.load(inputs, coord, k_iter, k_tiles, shared, args.input, pipeline, write_state);
    } else {
        mainloop.mma(inputs, coord, accum, k_tiles, thread_idx, shared,
                     pipeline, sequence, read_state);
    }
    __syncthreads();

    if (args.times && thread_idx == 0) {
        args.times[blockIdx.x * 4] = begin;
        args.times[blockIdx.x * 4 + 1] = clock64();
    }
    // Reuse the drained TME buffers for rowwise score layout.
    auto* logits = reinterpret_cast<float*>(shared);
    if (!produce) {
        const auto identity = make_identity_tensor(Shape<Int<TILE_M>, Int<experts>>{});
        const auto coords = tiled_mma.get_thread_slice(thread_idx).partition_C(identity);
        MUTE_STATIC_ASSERT_V(size(coords) == size(accum));
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(accum); ++i) {
            const auto x = coords(i);
            logits[int(get<0>(x)) * experts + int(get<1>(x))] = accum(i);
        }
    }
    __syncthreads();

    if (args.times && thread_idx == 0) {
        args.times[blockIdx.x * 4 + 2] = clock64();
    }
    const int lane = thread_idx % warp_size;
    for (int row = warp_idx; row < TILE_M && row_start + row < args.tokens; row += block_warps) {
        route(logits + row * experts, args.bias,
              args.weights + (row_start + row) * topk,
              args.ids + (row_start + row) * topk, lane);
    }
    if (args.times) {
        __syncthreads();
        if (thread_idx == 0) {
            args.times[blockIdx.x * 4 + 3] = clock64();
        }
    }
}
}

extern "C" void* dsv4_prepare(const void* x, const void* w, int tokens) {
    if (musaFuncSetAttribute(kernel, musaFuncAttributeMaxDynamicSharedMemorySize,
                             shared_bytes) != musaSuccess) {
        return nullptr;
    }
#ifdef CARVEOUT
    musaFuncSetAttribute(kernel, musaFuncAttributePreferredSharedMemoryCarveout, CARVEOUT);
#endif
    const auto stride_x = mutlass::make_mute_packed_stride(
        typename Mainloop::StrideA{}, {tokens, hidden, 1});
    const auto stride_w = mutlass::make_mute_packed_stride(
        typename Mainloop::StrideB{}, {experts, hidden, 1});
    const auto params = Mainloop::to_underlying_arguments(
        Problem{tokens, experts, hidden},
        {static_cast<const BF16*>(x), stride_x, static_cast<const BF16*>(w), stride_w},
        nullptr);
    return new Plan{params, tokens};
}

extern "C" void dsv4_close(void* state) {
    delete static_cast<Plan*>(state);
}

extern "C" int dsv4_launch(const void* state, void* stream, const float* bias,
                           float* weights, int64_t* ids) {
    const auto& plan = *static_cast<const Plan*>(state);
    const int blocks = (plan.tokens + TILE_M - 1) / TILE_M;
    kernel<<<blocks, block_threads, shared_bytes, static_cast<musaStream_t>(stream)>>>(
        Args{plan.input, bias, weights, ids, plan.tokens, nullptr});
    return musaPeekAtLastError();
}

extern "C" int dsv4_launch_timed(const void* state, void* stream, const float* bias,
                                 float* weights, int64_t* ids, uint64_t* times) {
    const auto& plan = *static_cast<const Plan*>(state);
    const int blocks = (plan.tokens + TILE_M - 1) / TILE_M;
    kernel<<<blocks, block_threads, shared_bytes, static_cast<musaStream_t>(stream)>>>(
        Args{plan.input, bias, weights, ids, plan.tokens, times});
    return musaPeekAtLastError();
}

extern "C" int dsv4_occupancy() {
    int active = 0;
    auto status = musaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, kernel, block_threads, shared_bytes);
    return status == musaSuccess ? active : -static_cast<int>(status);
}
