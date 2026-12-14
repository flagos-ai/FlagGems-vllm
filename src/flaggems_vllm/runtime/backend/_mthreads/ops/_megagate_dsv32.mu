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

#include <stdexcept>

#include "_megagate_projection.h"
#include "_megagate_dsv32_route.h"

namespace {
constexpr int hidden = 7168;
constexpr int experts = groups * experts_per_group;

struct RoutingOutput {
    const float* bias;
    float* weights;
    int32_t* ids;
};

template <int TokenTile, int Stages, int ExpertSquads, bool ExtraRoutingSquad>
struct Schedule {
    static constexpr int max_atom_n = ExpertSquads == 4 ? 32 : 128;
    using Projection = megagate::Projection<
        experts, hidden, TokenTile, 32, Stages, ExpertSquads, max_atom_n>;
    static constexpr int token_tile = TokenTile;
    static constexpr bool use_ballot = ExtraRoutingSquad;
    static constexpr int block_warps = Projection::projection_warps
        + (ExtraRoutingSquad ? mutlass::NumWarpsPerWarpSquad : 0);
    static constexpr int block_threads = block_warps * warp_size;
    static constexpr int route_bytes = TokenTile * experts * sizeof(__mt_bfloat16);
    static constexpr int mainloop_bytes = Projection::mainloop_bytes;
    static constexpr int shared_bytes = mainloop_bytes > route_bytes ? mainloop_bytes : route_bytes;

    struct Args {
        typename Projection::Params input;
        RoutingOutput output;
        int tokens;
    };
};

template <typename Config>
__global__ __launch_bounds__(Config::block_threads, 1)
void kernel(MUTLASS_GRID_CONSTANT typename Config::Args const args) {
    using Projection = typename Config::Projection;
    extern __shared__ char shared[] __attribute__((aligned(256)));
    const int first = blockIdx.x * Config::token_tile;
    const auto accumulator = Projection::project(args.input, args.tokens, shared);
    auto* logits = reinterpret_cast<__mt_bfloat16*>(shared);
    if (Projection::is_consumer()) {
        const auto coords = Projection::coordinates();
        MUTE_STATIC_ASSERT_V(size(coords) == size(accumulator));
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(accumulator); ++i) {
            const auto position = coords(i);
            const int expert = mute::get<0>(position);
            const int row = mute::get<1>(position);
            logits[row * experts + shared_column(expert)] = __float2bfloat16_rn(accumulator(i));
        }
    }
    __syncthreads();

    const int warp = mutlass::canonical_warp_idx();
    for (int row = warp; row < Config::token_tile && first + row < args.tokens;
         row += Config::block_warps) {
        route_one_row<Config::use_ballot>(logits + row * experts, args.output.bias,
                                        args.output.weights, args.output.ids, first + row);
    }
}

struct Plan {
    virtual ~Plan() = default;
    virtual int launch(musaStream_t, float*, int32_t*) const = 0;
};

template <typename Config>
struct Prepared final : Plan {
    using Projection = typename Config::Projection;
    typename Projection::Params input;
    const float* bias;
    int tokens;

    Prepared(const void* x, const void* weight, const float* b, int count)
        : input(Projection::descriptors(x, weight, count)), bias(b), tokens(count) {
        if (musaFuncSetAttribute(
                kernel<Config>, musaFuncAttributeMaxDynamicSharedMemorySize,
                Config::shared_bytes) != musaSuccess) {
            throw std::runtime_error("could not configure DeepSeek V3.2 shared memory");
        }
    }

    int launch(musaStream_t stream, float* weights, int32_t* ids) const override {
        const int blocks = (tokens + Config::token_tile - 1) / Config::token_tile;
        kernel<Config><<<blocks, Config::block_threads, Config::shared_bytes, stream>>>(
            typename Config::Args{input, {bias, weights, ids}, tokens});
        return musaPeekAtLastError();
    }
};
}  // namespace

extern "C" void* dsv32_create(const void* x, const void* weight,
                              const float* bias, int tokens) noexcept {
    try {
        switch (tokens) {
            case 1028:
            case 1756:
                return new Prepared<Schedule<32, 4, 2, true>>(x, weight, bias, tokens);
            case 2048:
            case 3076:
            case 3805:
                return new Prepared<Schedule<64, 3, 2, true>>(x, weight, bias, tokens);
            case 8276:
                return new Prepared<Schedule<96, 3, 2, false>>(x, weight, bias, tokens);
            case 12292:
            case 12372:
            case 14305:
                return new Prepared<Schedule<128, 2, 4, false>>(x, weight, bias, tokens);
            case 16384:
                return new Prepared<Schedule<160, 2, 4, false>>(x, weight, bias, tokens);
        }
    } catch (...) {
    }
    return nullptr;
}

extern "C" int dsv32_launch(const void* plan, void* stream, float* weights, int32_t* ids) noexcept {
    return static_cast<const Plan*>(plan)->launch(static_cast<musaStream_t>(stream), weights, ids);
}

extern "C" void dsv32_destroy(void* plan) noexcept {
    delete static_cast<Plan*>(plan);
}
