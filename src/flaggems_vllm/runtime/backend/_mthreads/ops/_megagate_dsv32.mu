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

#include <musa_runtime.h>
#include <mute/tensor.hpp>
#include <mutlass/device_kernel.h>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/gemm/kernel/gemm_universal.hpp>
#include <stdexcept>

#include "_megagate_dsv32_route.h"

namespace {
using namespace mute;

using Data = mutlass::bfloat16_t;
using Problem = Shape<int, int, int>;
using InStride = Stride<int64_t, _1, _0>;
using OutStride = Stride<int64_t, _1, _0>;

template <int BM>
struct RouteEpilogue {
    using ElementC = Data;
    using ElementD = Data;
    using StrideC = OutStride;
    using StrideD = OutStride;
    static constexpr int NumBarriers = 0;

    struct SharedStorage {
        alignas(256) __mt_bfloat16 logits[BM * 256];
    };

    struct Arguments {
        const float* bias;
        float* weights;
        int32_t* indices;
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
                                    MMA tiled_mma, const Residue&, int tid, char* shared) {
        const int first_row = get<0>(coord) * BM;
        const int tokens = get<0>(shape);
        const auto identity = make_identity_tensor(take<0, 2>(block));
        const auto coords = tiled_mma.get_thread_slice(tid).partition_C(identity);
        auto& tile = *reinterpret_cast<SharedStorage*>(shared);

        __syncthreads();
        MUTE_UNROLL
        for (int index = 0; index < size(acc); ++index) {
            auto mn = coords(index);
            tile.logits[get<0>(mn) * 256 + shared_column(get<1>(mn))] = __float2bfloat16_rn(acc(index));
        }
        __syncthreads();

        const int warp = tid / warp_size;
        const int warp_count = blockDim.x / warp_size;
        for (int i = warp; i < BM && first_row + i < tokens; i += warp_count) {
            route_one_row(tile.logits + i * 256, params.bias, params.weights,
                          params.indices, first_row + i);
        }
    }
};

struct GateBase {
    virtual ~GateBase() = default;
    virtual int launch(musaStream_t, float*, int32_t*) = 0;
};

template<int BM, int BK, int Stages>
struct Gate : GateBase {
    using Tile = Shape<Int<BM>, Int<256>, Int<BK>>;
    using Mainloop = typename mutlass::gemm::collective::CollectiveBuilder<
        mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
        Data, InStride, 8, Data, InStride, 8,
        float, Tile, Shape<_1, _1, _1>, Int<Stages>,
        mutlass::gemm::KernelTme>::CollectiveOp;
    using Kernel = mutlass::gemm::kernel::GemmUniversal<
        Problem, Mainloop, RouteEpilogue<BM>>;
    typename Kernel::Params params;

    Gate(const void* x, const void* w, const float* b, int tokens)
      : params(Kernel::to_underlying_arguments({
            mutlass::gemm::GemmUniversalMode::kGemm,
            make_shape(tokens, 256, 7168),
            {static_cast<const Data*>(x), InStride{7168, _1{}, _0{}},
             static_cast<const Data*>(w), InStride{7168, _1{}, _0{}}},
            {b, nullptr, nullptr},
        }, nullptr)) {
        constexpr int smem = Kernel::SharedStorageSize;
        if constexpr (smem >= 48 * 1024) {
            if (musaFuncSetAttribute(
                    reinterpret_cast<const void*>(mutlass::device_kernel<Kernel>),
                    musaFuncAttributeMaxDynamicSharedMemorySize, smem) != musaSuccess) {
                throw std::runtime_error("could not configure DSV3.2 shared memory");
            }
        }
    }

    int launch(musaStream_t stream, float* weights, int32_t* ids) override {
        auto args = params;
        args.epilogue.weights = weights;
        args.epilogue.indices = ids;
        mutlass::device_kernel<Kernel><<<Kernel::get_grid_shape(args), Kernel::get_block_shape(),
                                        Kernel::SharedStorageSize, stream>>>(args);
        return musaPeekAtLastError();
    }
};
}  // namespace

extern "C" void* dsv32_create(int config, const void* x, const void* weight,
                              const float* bias, int tokens) noexcept {
    try {
        switch (config) {
            case 0: return new Gate<32, 64, 3>(x, weight, bias, tokens);
            case 1: return new Gate<64, 64, 3>(x, weight, bias, tokens);
            case 5: return new Gate<32, 32, 2>(x, weight, bias, tokens);
        }
    } catch (...) {
    }
    return nullptr;
}

extern "C" int dsv32_launch(void* op, void* stream, float* weights, int32_t* ids) noexcept {
    return static_cast<GateBase*>(op)->launch(reinterpret_cast<musaStream_t>(stream),
                                               weights, ids);
}

extern "C" void dsv32_destroy(void* op) noexcept {
    delete static_cast<GateBase*>(op);
}
