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


// Fuse the BF16 projection and stable top-10 Qwen routing on MP31.
#include <cstdint>
#include <stdexcept>

#include "_megagate_projection.h"

namespace {
using namespace mute;

constexpr unsigned full_warp = 0xffffffffu;
constexpr int warp_size = 32;
constexpr int experts = 512;
constexpr int topk = 10;
constexpr int hidden = 4096;

__device__ __forceinline__ unsigned ordered_key(__mt_bfloat16 score, unsigned expert) {
    unsigned bits = __bfloat16_as_ushort(score);
    if ((bits & 0x7fffu) == 0) {
        bits = 0;
    }
    const unsigned order = bits ^ ((bits & 0x8000u) != 0 ? 0xffffu : 0x8000u);
    return (order << 9) | (experts - 1u - expert);
}

__device__ __forceinline__ float decode_score(unsigned key) {
    const unsigned order = key >> 9;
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
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        key = max(key, __shfl_xor_sync(full_warp, key, offset));
    }
    return key;
}

__device__ __forceinline__ void route_row(const __mt_bfloat16* logits, const RoutingOutput& out,
                                           int local_row, int row, int lane) {
    unsigned head = 0;
    unsigned next = 0;
    unsigned reserve = 0;
#pragma unroll
    for (int v = 0; v < experts / warp_size; ++v) {
        const int col = lane + v * warp_size;
        const unsigned key = ordered_key(logits[shared_col(local_row, col)], col);
        const unsigned lower = min(head, key);
        head = max(head, key);
        const unsigned third = min(next, lower);
        next = max(next, lower);
        reserve = max(reserve, third);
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
                for (int v = 0; v < experts / warp_size; ++v) {
                    const int col = lane + v * warp_size;
                    const unsigned key = ordered_key(logits[shared_col(local_row, col)], col);
                    head = max(head, key < winner ? key : 0u);
                }
            }
        }
        if (lane == slot) {
            own = winner;
        }
    }
    const float peak = decode_score(__shfl_sync(full_warp, own, 0));
    const float score = lane < topk ? __expf(decode_score(own) - peak) : 0.0f;
    float sum = score;
#pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(full_warp, sum, offset);
    }
    if (lane < topk) {
        out.weights[row * topk + lane] = score / sum;
        out.ids[row * topk + lane] = experts - 1 - (own & (experts - 1));
    }
}

template <int TokenTile>
struct Schedule {
    using Projection = megagate::Projection<experts, hidden, TokenTile, 32, 4, 4>;
    // Additional warps help route the 512 experts once the projection drains.
    // The larger accumulator at 128 rows limits the number of resident warps.
    static constexpr int block_warps = TokenTile == 128 ? 24 : 32;
    static_assert(block_warps >= Projection::projection_warps);
    static constexpr int block_threads = block_warps * warp_size;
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
    const int warp = mutlass::canonical_warp_idx();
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

    const int lane = tid % warp_size;
    for (int row = warp; row < TokenTile && first_token + row < args.tokens; row += Config::block_warps) {
        route_row(logits + row * experts, args.output, row, first_token + row, lane);
    }
}

struct Plan {
    virtual ~Plan() = default;
    virtual int launch(musaStream_t, float*, int32_t*) = 0;
};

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
            throw std::runtime_error("could not configure Qwen H4096 shared memory");
        }
    }

    int launch(musaStream_t stream, float* weights, int32_t* ids) override {
        const int blocks = (tokens + TokenTile - 1) / TokenTile;
        kernel<TokenTile><<<blocks, Config::block_threads, Config::shared_bytes, stream>>>(
            typename Config::Args{input, {weights, ids}, tokens});
        return musaPeekAtLastError();
    }
};
}  // namespace

extern "C" void* qwen4096_create(const void* x, const void* weight, int tokens) noexcept {
    try {
        switch (tokens) {
            case 1035:
            case 1036:
                return new Prepared<32>(x, weight, tokens);
            case 2048:
                return new Prepared<64>(x, weight, tokens);
            case 4107:
            case 4108:
            case 4434:
            case 4435:
            case 5240:
            case 8214:
            case 16384:
                return new Prepared<96>(x, weight, tokens);
            case 13421:
            case 13422:
                return new Prepared<128>(x, weight, tokens);
        }
    } catch (...) {
    }
    return nullptr;
}

extern "C" int qwen4096_launch(void* plan, void* stream, float* weights, int32_t* ids) noexcept {
    return static_cast<Plan*>(plan)->launch(static_cast<musaStream_t>(stream), weights, ids);
}

extern "C" void qwen4096_destroy(void* plan) noexcept {
    delete static_cast<Plan*>(plan);
}
