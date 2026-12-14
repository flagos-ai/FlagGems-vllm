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

#include <musa_runtime.h>
#include <mute/tensor.hpp>
#include <mutlass/arch/barrier.hpp>
#include <mutlass/device_kernel.h>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/util/packed_stride.hpp>

namespace megagate {
using namespace mute;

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

// W·Xᵀ places experts on M and token rows on N. Each SQMMA squad owns
// disjoint experts and accumulates its own FP32 fragment in K order.
template <int Experts, int Hidden, int TokenTile, int KTile, int Stages, int ExpertSquads,
          int MaxAtomN = 128>
struct Projection {
    static_assert(Hidden % KTile == 0);
    using Data = mutlass::bfloat16_t;
    using InputA = mutlass::layout::RowMajor;
    using InputB = mutlass::layout::ColumnMajor;
    using Tile = Shape<Int<Experts>, Int<TokenTile>, Int<KTile>>;
    using Builder = mutlass::gemm::collective::CollectiveBuilder<
        mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
        Data, InputA, 8, Data, InputB, 8, float, Tile, Shape<_1, _1, _1>,
        mutlass::gemm::collective::StageCount<Stages>,
        mutlass::gemm::KernelTmeWarpSpecialized>;
    using Atom = decltype(MP31::SQMMA::ss_op_selector<
        Data, Data, float, Tile, Builder::SqmmaMajorA, Builder::SqmmaMajorB,
        Int<Experts / ExpertSquads>, Int<MaxAtomN>>());
    using SmemA = decltype(mutlass::gemm::collective::detail::ss_smem_selector_A<
        Builder::SqmmaMajorA, Data, Atom, Tile>());
    using SmemB = decltype(mutlass::gemm::collective::detail::ss_smem_selector_B<
        Builder::SqmmaMajorB, Data, Atom, Tile>());
    using TiledMma = decltype(make_tiled_mma(
        Atom{}, Layout<Shape<Int<ExpertSquads>, _1, _1>>{}));
    using Mainloop = mutlass::gemm::collective::CollectiveMma<
        typename Builder::DispatchPolicy, Tile,
        Data, mutlass::gemm::TagToStrideA_t<InputA>,
        Data, mutlass::gemm::TagToStrideB_t<InputB>, TiledMma,
        typename Builder::GmemTiledCopyA, SmemA, void, mute::identity,
        typename Builder::GmemTiledCopyB, SmemB, void, mute::identity>;
    using Params = typename Mainloop::Params;

    static constexpr int token_tile = TokenTile;
    static constexpr int mainloop_bytes = sizeof(typename Mainloop::SharedStorage);
    static constexpr int consumer_warps = Mainloop::NumTCEWarps;
    static constexpr int projection_warps = consumer_warps + mutlass::NumWarpsPerWarpSquad;

    static Params descriptors(const void* x, const void* weight, int tokens) {
        const auto weight_stride = mutlass::make_mute_packed_stride(
            typename Mainloop::StrideA{}, {Experts, Hidden, 1});
        const auto x_stride = mutlass::make_mute_packed_stride(
            typename Mainloop::StrideB{}, {tokens, Hidden, 1});
        return Mainloop::to_underlying_arguments(
            Shape<int, int, int>{Experts, tokens, Hidden},
            {static_cast<const Data*>(weight), weight_stride,
             static_cast<const Data*>(x), x_stride}, nullptr);
    }

    __device__ static bool is_consumer() {
        const int squad = mutlass::canonical_warp_squad_idx();
        return squad > 0 && squad <= ExpertSquads;
    }

    __device__ static auto coordinates() {
        const int tid = int(threadIdx.x) - mutlass::NumThreadsPerWarpSquad;
        const auto identity = make_identity_tensor(Shape<Int<Experts>, Int<TokenTile>>{});
        return TiledMma{}.get_thread_slice(tid).partition_C(identity);
    }

    __device__ static __forceinline__ auto project(const Params& input, int tokens, char* shared) {
        using Pipeline = typename Mainloop::MainloopPipelineData;
        mutlass::arch::allocate_async_barriers(Pipeline::NumBarriers);
        typename Mainloop::PipelineDataParams config;
        config.transaction_bytes = Mainloop::TmeTransactionBytesMK + Mainloop::TmeTransactionBytesNK;
        config.num_consumers = consumer_warps;
        config.num_producers = 1;
        Pipeline pipeline(config);
        __syncthreads();

        constexpr int k_tiles = Hidden / KTile;
        TiledMma tiled_mma;
        auto accumulator = partition_fragment_C(tiled_mma, take<0, 2>(Tile{}));
        if (mutlass::canonical_warp_squad_idx() == 0) {
            Mainloop mainloop;
            const auto shape = make_shape(Experts, tokens, Hidden, Int<1>{});
            const auto inputs = mainloop.load_init(shape, input);
            const auto m = idx2crd(0, mute::shape<2>(get<0>(inputs)));
            const auto n = idx2crd(int(blockIdx.x), mute::shape<2>(get<1>(inputs)));
            const auto l = idx2crd(0, mute::shape<4>(get<1>(inputs)));
            const auto coord = make_coord(m, n, _, l);
            const auto g_b = get<1>(inputs)(_, _, n, _, l);
            const auto k_iter = make_coord_iterator(mute::shape<2>(g_b));
            auto write = producer_start_state<typename Mainloop::PipelineState>(0);
            mainloop.load(inputs, coord, k_iter, k_tiles, shared, input, pipeline, write);
        } else if (is_consumer()) {
            auto& storage = *reinterpret_cast<typename Mainloop::SharedStorage*>(shared);
            auto w = make_tensor(make_smem_ptr(storage.smem_A.data()), typename Mainloop::SmemLayoutA{});
            auto x = make_tensor(make_smem_ptr(storage.smem_B.data()), typename Mainloop::SmemLayoutB{});
            const int tid = int(threadIdx.x) - mutlass::NumThreadsPerWarpSquad;
            auto mma = tiled_mma.get_thread_slice(tid);
            auto a = mma.make_fragment_A(mma.partition_A(w));
            auto b = mma.make_fragment_B(mma.partition_B(x));
            typename Mainloop::PipelineState read;
            mute::clear(accumulator);
            // Squads read the same TME stage independently. The producer can
            // reuse it only after all consumer warps finish their SQMMAs.
#pragma unroll 1
            for (int tile = 0; tile < k_tiles; ++tile) {
                pipeline.consumer_wait(read);
                const int stage = read.index();
#pragma unroll
                for (int k = 0; k < size<2>(a); ++k) {
                    mute::gemm(tiled_mma, a(_, _, k, stage), b(_, _, k, stage), accumulator);
                }
#if defined(MUTE_ARCH_SQMMA_ENABLED)
                // Newer MUTE waits on committed TCE groups. Older MP31
                // headers use the implicit, ungrouped SQMMA wait.
                warpsquad_commit_batch();
#endif
                warpsquad_wait();
                pipeline.consumer_release(read);
                ++read;
            }
        }
        __syncthreads();  // Routing reuses the projection's staging buffer.
        return accumulator;
    }
};
}  // namespace megagate
