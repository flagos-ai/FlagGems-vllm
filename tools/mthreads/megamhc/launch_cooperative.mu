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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cooperative_groups.h>
#include <musa_runtime.h>

#include "mp31_megamhc_t128_precompute_tme.hpp"
#include "mp31_megamhc_t128_tail.hpp"

#ifdef MEGAMHC_RANGE_EAGER_2048
#include "mp31_megamhc_t2048_cohort.hpp"
#endif

#ifdef MEGAMHC_RANGE_SPLIT_K
#include "mp31_megamhc_post_full_tile.hpp"
#ifdef MEGAMHC_RANGE_EAGER_UPPER_PREFETCH_X
#include "mp31_megamhc_post_upper_prefetch_x.hpp"
#endif
#endif

#ifndef MEGAMHC_COOPERATIVE_VECTOR_TAIL
#define MEGAMHC_COOPERATIVE_VECTOR_TAIL 0
#endif

#ifndef MEGAMHC_COOPERATIVE_COMPACT_GRID
#define MEGAMHC_COOPERATIVE_COMPACT_GRID 0
#endif

#ifndef MEGAMHC_COOPERATIVE_TRIPLET_TAIL
#define MEGAMHC_COOPERATIVE_TRIPLET_TAIL 0
#endif

#ifndef MEGAMHC_T512_PROJECTION_K
#define MEGAMHC_T512_PROJECTION_K 32
#endif

#ifndef MEGAMHC_T512_SCALAR_SQSUM
#define MEGAMHC_T512_SCALAR_SQSUM 0
#endif

namespace zm = zhiyuan::megamhc::mthreads;
namespace tail = zhiyuan::megamhc::mthreads::t128_tail;

namespace {

using MatrixStride = decltype(mute::make_stride(int64_t{}, int64_t{}));
using ProjectionStride =
    decltype(mute::make_stride(int64_t{}, int64_t{}, int64_t{}));

constexpr bool kCompactGrid = MEGAMHC_COOPERATIVE_COMPACT_GRID != 0;
constexpr bool kTripletTail = MEGAMHC_COOPERATIVE_TRIPLET_TAIL != 0;
constexpr int kSplitK256 = kCompactGrid ? 16 : 32;
constexpr int kSplitK512 = kCompactGrid ? 8 : 16;

struct RawArguments {
  mutlass::bfloat16_t const* x;
  mutlass::bfloat16_t const* residual;
  float const* post_layer_mix;
  float const* comb_res_mix;
  float const* fn;
  float const* scale;
  float const* base;
  std::uint16_t const* norm_weight;
  mutlass::bfloat16_t* residual_out;
  float* post;
  float* comb;
  std::uint16_t* y;
  float* projection_partials;
  float* sqsum_partials;
  unsigned* phase_counters;
  musaStream_t stream;
};

template <int SplitK>
MUTLASS_DEVICE void sync_tile(unsigned* phase) {
  static_assert(SplitK > 0 && ((SplitK & (SplitK - 1)) == 0 ||
                            SplitK == 3 || zm::kUnevenSplitK<SplitK>));
  constexpr unsigned kPhaseStep = SplitK == 3 ? 4 :
      (zm::kUnevenSplitK<SplitK> ? (SplitK == 7 ? 8 : 16) : SplitK);
  constexpr unsigned kPhaseMask = kPhaseStep - 1;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned ticket = atomicAdd(phase, 1u);
    const unsigned end = (ticket & ~kPhaseMask) + kPhaseStep;
    if constexpr (SplitK != kPhaseStep) {
      // Padding to a power-of-two generation keeps unsigned wrap well-defined.
      if ((ticket & kPhaseMask) == SplitK - 1) atomicAdd(phase, kPhaseStep - SplitK);
    }
    volatile unsigned const* observed = phase;
    // Stream order prevents another launch from advancing this phase.
    while (*observed != end) {
    }
    __threadfence();
  }
  __syncthreads();
}

template <class Projection>
struct KernelParams {
  typename Projection::Params projection;
  tail::Arguments tail;
  unsigned* phase_counters;
};

template <class Projection, int SplitK>
KernelParams<Projection> prepare_parameters(RawArguments const& args, int tokens) {
  using Core = typename Projection::Core;
  using Profile = typename Projection::Profile;
  typename Core::Arguments core_args{
      .ptr_a = args.residual_out,
      .ptr_b = args.fn,
      .ptr_d = args.projection_partials,
      .ptr_sqr_sum = args.sqsum_partials,
      .stride_a = mute::make_stride(int64_t(Profile::kFlatK), int64_t(1)),
      .stride_b = mute::make_stride(int64_t(Profile::kFlatK), int64_t(1)),
      .stride_d = mute::make_stride(
          int64_t(tokens) * Profile::kProjectionHeads,
          int64_t(Profile::kProjectionHeads), int64_t(1)),
      .stride_sqr_sum = mute::make_stride(int64_t(tokens), int64_t(1)),
      .m = tokens,
      .n = Profile::kProjectionHeads,
      .k = Profile::kFlatK,
      .num_splits = SplitK,
  };
  return {
      {
          Core::to_underlying_arguments(core_args),
          args.x, args.residual, args.post_layer_mix, args.comb_res_mix,
          args.residual_out,
      },
      {
          reinterpret_cast<std::uint16_t const*>(args.residual_out),
          args.projection_partials, args.sqsum_partials, args.scale,
          args.base, args.norm_weight, args.post, args.comb, args.y,
      },
      args.phase_counters,
  };
}

template <int Tokens, int SplitK, bool TileBarrier>
struct CooperativeKernel {
  static constexpr bool kCompactT512 = Tokens == 512 && SplitK == 8;
  using Projection = zm::Mp31MegaMhcT128PrecomputeTme<
      MatrixStride, MatrixStride, ProjectionStride, MatrixStride, SplitK,
      kCompactT512 ? MEGAMHC_T512_PROJECTION_K : zm::T128Profile::kBlockK,
      kCompactT512 && TileBarrier && MEGAMHC_T512_SCALAR_SQSUM>;
  static constexpr auto MaxThreadsPerBlock = Projection::MaxThreadsPerBlock;
  static constexpr auto MinBlocksPerMultiprocessor =
      Projection::MinBlocksPerMultiprocessor;
  static constexpr auto SmemAlignmentBytes = Projection::SmemAlignmentBytes;
  static constexpr auto SharedStorageSize = Projection::SharedStorageSize;
  static constexpr int kTiles = Tokens / Projection::BlockM;
  static constexpr int kGridCTAs = kTiles * SplitK;
  static constexpr int kTokensPerCTA = Tokens / kGridCTAs;
  // With split-K8 each CTA owns eight tokens. Process four at a time to
  // keep each token's threads in complete warps.
  static constexpr int kTokensPerTailPass = kTokensPerCTA > 4 ? 4 : kTokensPerCTA;
  static constexpr int kTailPasses = kTokensPerCTA / kTokensPerTailPass;
  using TailStorage = tail::SharedStorage<MaxThreadsPerBlock, kTokensPerTailPass>;

  static_assert(Tokens % Projection::BlockM == 0);
  static_assert(Tokens % kGridCTAs == 0);
  static_assert(kTokensPerCTA % kTokensPerTailPass == 0);
  static_assert(MaxThreadsPerBlock % (kTokensPerTailPass * tail::kWarpSize) == 0);

  using Params = KernelParams<Projection>;

  static Params prepare(RawArguments const& args) {
    return prepare_parameters<Projection, SplitK>(args, Tokens);
  }

  static bool valid_grid(dim3 grid) {
    return grid.x == SplitK && grid.y == 1 && grid.z == kTiles;
  }

  MUTLASS_DEVICE void finish_tail(Params const& params, char* smem, int block) {
    TailStorage* storage;
    if constexpr (kCompactGrid && Tokens > 128) {
      // Both barrier paths synchronize the CTA before the tail starts.
      // Give each pass a separate part of the now idle projection storage.
      static_assert(sizeof(TailStorage) * kTailPasses <= SharedStorageSize);
      static_assert(SmemAlignmentBytes % alignof(TailStorage) == 0);
      storage = reinterpret_cast<TailStorage*>(smem);
    } else {
      __shared__ TailStorage static_storage[kTailPasses];
      storage = static_storage;
    }
#pragma unroll
    for (int pass = 0; pass < kTailPasses; ++pass) {
      const int first_token = block * kTokensPerCTA + pass * kTokensPerTailPass;
      tail::run<
          MaxThreadsPerBlock, kTokensPerTailPass, Tokens, SplitK,
          MEGAMHC_COOPERATIVE_VECTOR_TAIL != 0>(
          params.tail, first_token, storage[pass]);
    }
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    Projection project;
    project(params.projection, smem);

    if constexpr (TileBarrier) {
      sync_tile<SplitK>(params.phase_counters + blockIdx.z);
    } else {
      cooperative_groups::this_grid().sync();
    }

    const int block = int(blockIdx.z) * SplitK + int(blockIdx.x);
    if constexpr (kTripletTail && kTokensPerCTA == 8) {
      using TripletStorage = tail::TripletSharedStorage<MaxThreadsPerBlock>;
      static_assert(TripletStorage::kTokensPerCTA == kTokensPerCTA);
      static_assert(sizeof(TripletStorage) <= SharedStorageSize);
      static_assert(SmemAlignmentBytes % alignof(TripletStorage) == 0);
      auto& storage = *reinterpret_cast<TripletStorage*>(smem);
      tail::run_triplet<MaxThreadsPerBlock, Tokens, SplitK>(
          params.tail, block * kTokensPerCTA, storage);
    } else {
      finish_tail(params, smem, block);
    }
  }
};

template <class Kernel, bool Cooperative = true>
musaError_t query_capacity(int* active, int* mp_count) {
  int device = 0;
  auto status = musaGetDevice(&device);
  if (status != musaSuccess) {
    return status;
  }

  if constexpr (Cooperative) {
    int cooperative = 0;
    status = musaDeviceGetAttribute(
        &cooperative, musaDevAttrCooperativeLaunch, device);
    if (status != musaSuccess) {
      return status;
    }
    if (!cooperative) {
      return musaErrorNotSupported;
    }
  }

  status = musaDeviceGetAttribute(
      mp_count, musaDevAttrMultiProcessorCount, device);
  if (status != musaSuccess) {
    return status;
  }

  return musaOccupancyMaxActiveBlocksPerMultiprocessor(
      active,
      mutlass::device_kernel<Kernel>,
      Kernel::MaxThreadsPerBlock,
      std::size_t(Kernel::SharedStorageSize));
}

template <class Kernel>
musaError_t admission(int* active, int* mp_count, int* grid_ctas) {
  *grid_ctas = Kernel::kGridCTAs;
  const auto status = query_capacity<Kernel>(active, mp_count);
  if (status != musaSuccess) return status;
  if (Kernel::kGridCTAs > int64_t(*active) * *mp_count) {
    return musaErrorCooperativeLaunchTooLarge;
  }
  return musaSuccess;
}

template <class Kernel>
musaError_t launch_grid(
    typename Kernel::Params& params, dim3 grid, musaStream_t stream) {
  void* kernel_args[] = {&params};
  // The prepared caller queries capacity once. The runtime cooperative
  // launch also checks grid capacity for the current device and function.
  return musaLaunchCooperativeKernel(
      reinterpret_cast<void*>(mutlass::device_kernel<Kernel>),
      grid,
      dim3(Kernel::MaxThreadsPerBlock),
      kernel_args,
      std::size_t(Kernel::SharedStorageSize),
      stream);
}

template <class Kernel>
musaError_t launch(RawArguments const& args) {
  auto params = Kernel::prepare(args);
  const dim3 grid = Kernel::Projection::get_grid_shape(params.projection);
  if (!Kernel::valid_grid(grid)) {
    return musaErrorInvalidConfiguration;
  }
  return launch_grid<Kernel>(params, grid, args.stream);
}

template <bool TileBarrier>
musaError_t admission_for(
    int tokens, int* active, int* mp_count, int* grid_ctas) {
  if (!active || !mp_count || !grid_ctas) {
    return musaErrorInvalidValue;
  }
  *active = 0;
  *mp_count = 0;
  *grid_ctas = 0;

  switch (tokens) {
    case 128:
      return admission<CooperativeKernel<128, 32, TileBarrier>>(
          active, mp_count, grid_ctas);
    case 256:
      return admission<CooperativeKernel<256, kSplitK256, TileBarrier>>(
          active, mp_count, grid_ctas);
    case 512:
      return admission<CooperativeKernel<512, kSplitK512, TileBarrier>>(
          active, mp_count, grid_ctas);
    default:
      return musaErrorInvalidValue;
  }
}

template <bool TileBarrier>
musaError_t launch_for(int tokens, RawArguments const& args) {
  switch (tokens) {
    case 128:
      return launch<CooperativeKernel<128, 32, TileBarrier>>(args);
    case 256:
      return launch<CooperativeKernel<256, kSplitK256, TileBarrier>>(args);
    case 512:
      return launch<CooperativeKernel<512, kSplitK512, TileBarrier>>(args);
    default:
      return musaErrorInvalidValue;
  }
}

#ifdef MEGAMHC_RANGE_SPLIT_K
#ifndef MEGAMHC_RANGE_TILE_M
#define MEGAMHC_RANGE_TILE_M 64
#endif
#ifndef MEGAMHC_RANGE_PROJECTION_K
#define MEGAMHC_RANGE_PROJECTION_K 64
#endif
#ifndef MEGAMHC_RANGE_MIN_BLOCKS
#define MEGAMHC_RANGE_MIN_BLOCKS 1
#endif

template <int SplitK, int TileRows, int ProjectionK, bool SingleWave = false>
struct CooperativeRangeKernel {
  static constexpr int kSplitK = SplitK;
  static constexpr int kTileRows = TileRows;
  static constexpr bool kSingleWave = SingleWave;
  static constexpr bool kSplitMajor = false;
  static constexpr bool kStrictResidentCap = false;
#if defined(MEGAMHC_RANGE_EAGER_1028) || defined(MEGAMHC_RANGE_EAGER_4100)
  static constexpr bool kStripedK128 =
      kSingleWave && kSplitK == 3 && kTileRows == 32 && ProjectionK == 128;
#else
  static constexpr bool kStripedK128 = false;
#endif
#ifdef MEGAMHC_RANGE_EAGER_3076
  static constexpr bool kEager3076 =
      kSingleWave && kSplitK == 2 && kTileRows == 64 && ProjectionK == 64;
#else
  static constexpr bool kEager3076 = false;
#endif
  using Projection = zm::Mp31MegaMhcT128PrecomputeTme<
      MatrixStride, MatrixStride, ProjectionStride, MatrixStride, kSplitK,
      ProjectionK, true, kTileRows, true,
      kStripedK128 ? 8 : (zm::kUnevenSplitK<kSplitK> ? 16 : MEGAMHC_POST_VECTOR_ELEMENTS)>;
  using Core = typename Projection::Core;
  using Params = KernelParams<Projection>;
  static constexpr int MaxThreadsPerBlock = Projection::MaxThreadsPerBlock;
  static constexpr int MinBlocksPerMultiprocessor =
      kEager3076 ? 3 : (kStripedK128 ? 2 : MEGAMHC_RANGE_MIN_BLOCKS);
  static constexpr int SmemAlignmentBytes = Projection::SmemAlignmentBytes;
  static constexpr int SharedStorageSize = Projection::SharedStorageSize;
  static constexpr int kTokensPerCTA = kTileRows / kSplitK;
  static constexpr int kTokensPerPass = kTokensPerCTA > 8 ? 8 : kTokensPerCTA;
  static constexpr int kPasses = kTokensPerCTA / kTokensPerPass;

  static_assert(kStripedK128 || (zm::kUnevenSplitK<kSplitK>
                               ? (kTileRows == 32 && kSingleWave) : kTileRows % kSplitK == 0));
  static_assert(kStripedK128 || kTokensPerCTA % kTokensPerPass == 0);

  __host__ __device__ static constexpr int tile_count(int tokens) {
    return (tokens - 1) / kTileRows + 1;
  }

  template <class Storage>
  MUTLASS_DEVICE static Storage* tail_storage(char* smem) {
    static_assert(sizeof(Storage) * kPasses <= SharedStorageSize);
    static_assert(SmemAlignmentBytes % alignof(Storage) == 0);
    return reinterpret_cast<Storage*>(smem);
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    const int split = int(blockIdx.x);
    if constexpr (kSingleWave) {
      run_tile(params, smem, int(blockIdx.z), split);
    } else {
      const int tiles = tile_count(params.projection.core.m);
      const int stride = int(gridDim.z);
      for (int tile = int(blockIdx.z); tile < tiles; tile += stride) {
        run_tile(params, smem, tile, split);
        if (tile + stride < tiles) __syncthreads();
      }
    }
  }

  template <bool NativeBf16Pack = false>
  MUTLASS_DEVICE void run_tile(Params const& params, char* smem, int tile, int split) {
    if constexpr (kStripedK128) {
      constexpr int kVectorWidth = 8;
      constexpr int kTargets = Projection::Profile::kResidualStreams;
      constexpr int kHiddenBlocks = Projection::Profile::kHidden / ProjectionK;
      constexpr int kVectorsPerBlock = ProjectionK / kVectorWidth;
      constexpr int kMaxVectors =
          ((kHiddenBlocks + kSplitK - 1) / kSplitK) * kVectorsPerBlock;
      constexpr int kPaddedVectors = (kMaxVectors + 31) / 32 * 32;
      const auto [hidden_begin, stage_count] =
          Core::template k_partition<kSplitK>(params.projection.core, split);
      zm::materialize_full_post<kTileRows, MaxThreadsPerBlock, kVectorWidth,
                                kTargets, kPaddedVectors>(
          params.projection, smem, tile, split, hidden_begin * kVectorsPerBlock,
          (stage_count / kTargets) * kVectorsPerBlock);
    } else if constexpr (zm::kUnevenSplitK<kSplitK>) {
      Projection::materialize_post_uneven(params.projection, smem, tile, split);
    } else if constexpr (kSplitK < Projection::Profile::kResidualStreams) {
      constexpr int targets = Projection::Profile::kResidualStreams / kSplitK;
      zm::materialize_full_post<kTileRows, MaxThreadsPerBlock, 8, targets>(
          params.projection, smem, tile, split);
    } else {
      Projection project;
      project.materialize_post(params.projection, smem, tile, split);
    }
    __syncthreads();
    Core{}.template run_split<kStripedK128 ? kSplitK : 0>(
        params.projection.core, smem, tile, split);
    if constexpr (kSplitK > 1) {
      sync_tile<kSplitK>(params.phase_counters + tile);
    } else {
      __syncthreads();
    }

    const int tokens = params.projection.core.m;
    const int first = tile * kTileRows + split * kTokensPerCTA;
    if constexpr (kStripedK128) {
      finish_striped_k128_tail(params.tail, smem, first, tokens, split);
    } else if constexpr (zm::kUnevenSplitK<kSplitK>) {
      // Give each token a complete group of warps and mask unused slots.
      constexpr int kExtraTokens = kTileRows % kSplitK;
      constexpr int kTailSlots = kSplitK == 7 ? 6 : kTokensPerCTA + int(kExtraTokens != 0);
      const int owned_first = first + min(split, kExtraTokens);
      const int owned_end = owned_first + kTokensPerCTA + int(split < kExtraTokens);
      using Storage = tail::SharedStorage<MaxThreadsPerBlock, kTailSlots>;
      tail::run<MaxThreadsPerBlock, kTailSlots, 0, kSplitK, true, 2>(
          params.tail, owned_first, *tail_storage<Storage>(smem), tokens, owned_end);
    } else if constexpr (kEager3076) {
      finish_eager_3076_tail(params.tail, smem, first, tokens);
    } else {
      finish_tail<NativeBf16Pack>(params.tail, smem, first, tokens);
    }
  }

  MUTLASS_DEVICE void finish_striped_k128_tail(
      tail::Arguments const& args, char* smem, int first, int tokens, int split) {
    constexpr int kRowsPerPass = 6;
    constexpr int kExtraTokens = kTileRows % kSplitK;
    constexpr int kMaxRows = kTokensPerCTA + int(kExtraTokens != 0);
    constexpr int kTailPasses = (kMaxRows + kRowsPerPass - 1) / kRowsPerPass;
    using Storage = tail::SharedStorage<MaxThreadsPerBlock, kRowsPerPass>;
    static_assert(sizeof(Storage) * kTailPasses <= SharedStorageSize);
    static_assert(SmemAlignmentBytes % alignof(Storage) == 0);
    const int owned_first = first + min(split, kExtraTokens);
    const int owned_rows = kTokensPerCTA + int(split < kExtraTokens);
    const int owned_end = min(owned_first + owned_rows, tokens);
    auto* storage = reinterpret_cast<Storage*>(smem);
#pragma unroll 1
    for (int pass = 0; pass < kTailPasses; ++pass) {
      const int pass_first = owned_first + pass * kRowsPerPass;
      if (pass_first >= owned_end) break;
      tail::run<MaxThreadsPerBlock, kRowsPerPass, 0, kSplitK, true, 2>(
          args, pass_first, storage[pass], tokens, owned_end);
    }
  }

  MUTLASS_DEVICE void finish_eager_3076_tail(
      tail::Arguments const& args, char* smem, int first, int tokens) {
    static_assert(kTokensPerPass == 8);
    using Storage = tail::TripletSharedStorage<MaxThreadsPerBlock>;
    auto* storage = tail_storage<Storage>(smem);
#pragma unroll 1
    for (int pass = 0; pass < kPasses; ++pass) {
      const int pass_first = first + pass * kTokensPerPass;
      if (pass_first >= tokens) break;
      tail::run_triplet<MaxThreadsPerBlock, 0, kSplitK>(
          args, pass_first, storage[pass], tokens);
    }
  }

  template <bool NativeBf16Pack = false>
  MUTLASS_DEVICE void finish_tail(tail::Arguments const& args, char* smem, int first, int tokens) {
#ifdef MEGAMHC_RANGE_WARP_TAIL
    using Storage = tail::WarpLocalStorage<MaxThreadsPerBlock>;
    tail::run_warp_local<MaxThreadsPerBlock, kSplitK>(
        args, first, kTokensPerCTA, tokens, *tail_storage<Storage>(smem));
#else
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
      const int pass_first = first + pass * kTokensPerPass;
      if (pass_first >= tokens) break;
      if constexpr (kTokensPerPass == 8) {
        using Storage = tail::TripletSharedStorage<MaxThreadsPerBlock>;
        tail::run_triplet<MaxThreadsPerBlock, 0, kSplitK, false, NativeBf16Pack>(
            args, pass_first, tail_storage<Storage>(smem)[pass], tokens);
      } else {
        using Storage = tail::SharedStorage<MaxThreadsPerBlock, kTokensPerPass>;
        constexpr int rms_accumulators = kSingleWave ? 2 : 1;
        tail::run<MaxThreadsPerBlock, kTokensPerPass, 0, kSplitK, true, rms_accumulators>(
            args, pass_first, tail_storage<Storage>(smem)[pass], tokens);
      }
    }
#endif
  }
};

#ifdef MEGAMHC_RANGE_GRAPH_BRIDGES
template <class Base>
struct SplitMajorRangeKernel : Base {
  using Params = typename Base::Params;
  static_assert(Base::kSingleWave);
  static constexpr bool kSplitMajor = true;

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    this->run_tile(params, smem, int(blockIdx.x), int(blockIdx.z));
  }
};

using Graph320RangeKernel = SplitMajorRangeKernel<CooperativeRangeKernel<11, 32, 64, true>>;
#ifdef MEGAMHC_RANGE_GRAPH464_SPLIT_MAJOR
using Graph464SplitMajorRangeKernel =
    SplitMajorRangeKernel<CooperativeRangeKernel<8, 32, 64, true>>;
#endif
#ifdef MEGAMHC_RANGE_GRAPH_272_288_SPLIT_MAJOR
using Graph272288SplitMajorRangeKernel =
    SplitMajorRangeKernel<CooperativeRangeKernel<13, 32, 64, true>>;
#endif
#ifdef MEGAMHC_RANGE_GRAPH304_S12
using Graph304S12RangeKernel = CooperativeRangeKernel<12, 32, 64, true>;
#endif
#endif

#ifdef MEGAMHC_RANGE_GRAPH_104_120_K128
using Graph104120K128RangeKernel = CooperativeRangeKernel<16, 32, 128, true>;
#endif

using RangeKernel = CooperativeRangeKernel<
    MEGAMHC_RANGE_SPLIT_K, MEGAMHC_RANGE_TILE_M, MEGAMHC_RANGE_PROJECTION_K,
    zm::kUnevenSplitK<MEGAMHC_RANGE_SPLIT_K>>;
#ifdef MEGAMHC_RANGE_UPPER_SPLIT_K
static_assert(MEGAMHC_RANGE_SPLIT_K > 1 && MEGAMHC_RANGE_UPPER_SPLIT_K > 1);
using UpperRangeKernel = CooperativeRangeKernel<
    MEGAMHC_RANGE_UPPER_SPLIT_K, MEGAMHC_RANGE_TILE_M, MEGAMHC_RANGE_PROJECTION_K,
    true>;
#endif

#ifdef MEGAMHC_RANGE_EAGER_1028
using Eager1028RangeKernel = CooperativeRangeKernel<3, 32, 128, true>;
#endif
#ifdef MEGAMHC_RANGE_EAGER_3076
using Eager3076RangeKernel = CooperativeRangeKernel<2, 64, 64, true>;
#endif

#ifdef MEGAMHC_RANGE_EAGER_UPPER_PREFETCH_X
struct EagerUpperPrefetchXRangeKernel : CooperativeRangeKernel<2, 32, 64> {
  using CompactCore = zm::Mp31ProjectionScalarSqsum<Projection::BaselineCore, true>;
  using TailStorage = tail::TripletRoutingStorage<MaxThreadsPerBlock>;
  static constexpr int MinBlocksPerMultiprocessor = 2;
  static constexpr int SharedStorageSize = CompactCore::SharedStorageSize;
  static constexpr bool kStrictResidentCap = true;
  static_assert(sizeof(TailStorage) * kPasses <= SharedStorageSize);
  static_assert(SmemAlignmentBytes % alignof(TailStorage) == 0);

  template <bool NativeBf16>
  MUTLASS_DEVICE void run(Params const& params, char* smem) {
    const int split = int(blockIdx.x);
    const int tokens = params.projection.core.m;
    const int tiles = tile_count(tokens);
    const int stride = int(gridDim.z);
    for (int tile = int(blockIdx.z); tile < tiles; tile += stride) {
      zm::materialize_upper_prefetch_x_post<kTileRows, MaxThreadsPerBlock, 8, 2>(
          params.projection, smem, tile, split);
      __syncthreads();
      CompactCore{}.run_split(params.projection.core, smem, tile, split);
      sync_tile<kSplitK>(params.phase_counters + tile);

      const int first = tile * kTileRows + split * kTokensPerCTA;
      auto* storage = reinterpret_cast<TailStorage*>(smem);
#pragma unroll 1
      for (int pass = 0; pass < kPasses; ++pass) {
        const int pass_first = first + pass * kTokensPerPass;
        if (pass_first >= tokens) break;
        tail::run_triplet<MaxThreadsPerBlock, 0, kSplitK, true, NativeBf16>(
            params.tail, pass_first, storage[pass], tokens);
      }
      if (tile + stride < tiles) __syncthreads();
    }
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    run<false>(params, smem);
  }
};

#ifdef MEGAMHC_RANGE_EAGER_13021_NATIVE_BF16_PACK
struct Eager13021NativeBf16PackRangeKernel : EagerUpperPrefetchXRangeKernel {
  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    run<true>(params, smem);
  }
};
#endif
#endif

template <class Dispatch>
musaError_t select_range_kernel(int tokens, Dispatch&& dispatch) {
#ifdef MEGAMHC_RANGE_GRAPH_104_120_K128
  if (tokens == 104 || tokens == 120) {
    return dispatch(static_cast<Graph104120K128RangeKernel*>(nullptr));
  }
#endif
#if defined(MEGAMHC_RANGE_EAGER_UPPER_PREFETCH_X) && defined(MEGAMHC_RANGE_EAGER_13021_NATIVE_BF16_PACK)
  if (tokens == 13021) {
    return dispatch(static_cast<Eager13021NativeBf16PackRangeKernel*>(nullptr));
  }
#endif
#ifdef MEGAMHC_RANGE_EAGER_UPPER_PREFETCH_X
  switch (tokens) {
    case 12991:
    case 13005:
    case 16384:
      return dispatch(static_cast<EagerUpperPrefetchXRangeKernel*>(nullptr));
  }
#endif
#ifdef MEGAMHC_RANGE_EAGER_1028
  if (tokens == 1028) {
    return dispatch(static_cast<Eager1028RangeKernel*>(nullptr));
  }
#endif
#ifdef MEGAMHC_RANGE_EAGER_3076
  if (tokens == 3076) {
    return dispatch(static_cast<Eager3076RangeKernel*>(nullptr));
  }
#endif
#ifdef MEGAMHC_RANGE_GRAPH_BRIDGES
  switch (tokens) {
    case 232:
    case 240:
    case 248:
      return dispatch(static_cast<CooperativeRangeKernel<16, 64, 64>*>(nullptr));
    case 272:
    case 288:
#ifdef MEGAMHC_RANGE_GRAPH_272_288_SPLIT_MAJOR
      return dispatch(static_cast<Graph272288SplitMajorRangeKernel*>(nullptr));
#else
      return dispatch(static_cast<CooperativeRangeKernel<13, 32, 64, true>*>(nullptr));
#endif
    case 304:
#ifdef MEGAMHC_RANGE_GRAPH304_S12
      return dispatch(static_cast<Graph304S12RangeKernel*>(nullptr));
#else
      return dispatch(static_cast<CooperativeRangeKernel<11, 32, 64, true>*>(nullptr));
#endif
    case 320:
      return dispatch(static_cast<Graph320RangeKernel*>(nullptr));
#ifdef MEGAMHC_RANGE_GRAPH464_SPLIT_MAJOR
    case 464:
      return dispatch(static_cast<Graph464SplitMajorRangeKernel*>(nullptr));
#endif
    case 496:
    case 512:
      return dispatch(static_cast<CooperativeRangeKernel<7, 32, 64, true>*>(nullptr));
  }
#endif
#ifdef MEGAMHC_RANGE_UPPER_SPLIT_K
  if (tokens > 256) return dispatch(static_cast<UpperRangeKernel*>(nullptr));
#endif
  return dispatch(static_cast<RangeKernel*>(nullptr));
}

template <class Kernel>
musaError_t admit_range(
    int tokens, int* active, int* mp_count, int* slots, int* rows, int* splits) {
  *slots = 0;
  *rows = Kernel::kTileRows;
  *splits = Kernel::kSplitK;
  const auto status = query_capacity<Kernel, Kernel::kSplitK != 1>(active, mp_count);
  if (status != musaSuccess) return status;
  const int tiles = Kernel::tile_count(tokens);
  const int64_t capacity = int64_t(*active) * *mp_count;
  *slots = Kernel::kSplitK == 1 ? tiles : int(std::min(
      int64_t(tiles), (capacity - int(Kernel::kStrictResidentCap)) / *splits));
  if constexpr (Kernel::kSingleWave) {
    if (int64_t(tiles) * *splits >= int64_t(*active) * *mp_count) {
      return musaErrorCooperativeLaunchTooLarge;
    }
  }
  return *slots > 0 ? musaSuccess : musaErrorCooperativeLaunchTooLarge;
}

template <class Kernel>
musaError_t launch_range(int tokens, int slots, RawArguments const& args) {
  const int tiles = Kernel::tile_count(tokens);
  if (slots <= 0 || slots > tiles ||
      (Kernel::kSplitK > 1 && !args.phase_counters) ||
      ((Kernel::kSplitK == 1 || Kernel::kSingleWave) && slots != tiles)) {
    return musaErrorInvalidValue;
  }
  auto params = prepare_parameters<typename Kernel::Projection, Kernel::kSplitK>(
      args, tokens);
  const auto grid = Kernel::kSplitMajor ? dim3(slots, 1, Kernel::kSplitK)
                                        : dim3(Kernel::kSplitK, 1, slots);
  if constexpr (Kernel::kSplitK == 1) {
    void* kernel_args[] = {&params};
    return musaLaunchKernel(
        reinterpret_cast<void*>(mutlass::device_kernel<Kernel>), grid,
        dim3(Kernel::MaxThreadsPerBlock), kernel_args,
        std::size_t(Kernel::SharedStorageSize), args.stream);
  }
  return launch_grid<Kernel>(params, grid, args.stream);
}

#ifdef MEGAMHC_RANGE_EAGER_2048
struct Eager2048Cohort16NativeBf16RangeKernel {
  static constexpr int kTokens = 2048;
  static constexpr int kTileRows = 32;
  static constexpr int kSplitK = 3;
  static constexpr int kProjectionK = 128;
  static constexpr int kCohortGroups = 16;
  static constexpr int kSlots = 32;
  static constexpr int kTiles = kTokens / kTileRows;
  static constexpr int kGridCTAs = kSplitK * kSlots;

  using Projection = zm::Mp31MegaMhcT128PrecomputeTme<
      MatrixStride, MatrixStride, ProjectionStride, MatrixStride, kSplitK,
      kProjectionK, true, kTileRows, true, 8>;
  using Core = Projection::Core;
  using Params = KernelParams<Projection>;
  static constexpr int MaxThreadsPerBlock = Projection::MaxThreadsPerBlock;
  static constexpr int MinBlocksPerMultiprocessor = 2;
  static constexpr int SmemAlignmentBytes = Projection::SmemAlignmentBytes;
  static constexpr int SharedStorageSize = Projection::SharedStorageSize;

  static_assert(kTiles == 2 * kSlots && kSlots == 2 * kCohortGroups);

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    const int split = int(blockIdx.x) / kCohortGroups;
    const int first = int(blockIdx.z) * kCohortGroups + int(blockIdx.x) % kCohortGroups;
#pragma unroll 1
    for (int tile = first; tile < kTiles; tile += kSlots) {
      run_tile(params, smem, tile, split);
      if (tile < kSlots) __syncthreads();
    }
  }

  MUTLASS_DEVICE void run_tile(Params const& params, char* smem, int tile, int split) {
    constexpr int vector_width = 8;
    constexpr int hidden_blocks = Projection::Profile::kHidden / kProjectionK;
    constexpr int vectors_per_block = kProjectionK / vector_width;
    constexpr int max_vectors =
        (hidden_blocks + kSplitK - 1) / kSplitK * vectors_per_block;
    constexpr int short_vectors = hidden_blocks / kSplitK * vectors_per_block;
    const auto [hidden_begin, k_count] =
        Core::template k_partition<kSplitK>(params.projection.core, split);
    const int vector_begin = hidden_begin * vectors_per_block;
    if (split < hidden_blocks % kSplitK) {
      zm::materialize_t2048_post<max_vectors>(params.projection, smem, tile, vector_begin);
    } else {
      zm::materialize_t2048_post<short_vectors>(params.projection, smem, tile, vector_begin);
    }
    __syncthreads();
    Core{}.template run_split<kSplitK>(params.projection.core, smem, tile, split);
    sync_tile<kSplitK>(params.phase_counters + tile);

    constexpr int kTokensPerCTA = kTileRows / kSplitK;
    constexpr int extra_rows = kTileRows % kSplitK;
    const int first = tile * kTileRows + split * kTokensPerCTA;
    const int owned_first = first + min(split, extra_rows);
    const int owned_rows = kTokensPerCTA + int(split < extra_rows);
    constexpr int kCachedPackets = 10;
    constexpr int kOwnedWarps = kTokensPerCTA + int(extra_rows != 0);
    using Storage = tail::WarpLocalStorage<MaxThreadsPerBlock>;
    constexpr int kPacketAlign = alignof(uint4);
    constexpr int kPacketBase = (sizeof(Storage) + kPacketAlign - 1) / kPacketAlign * kPacketAlign;
    constexpr int kScratchBytes = kOwnedWarps * kCachedPackets * tail::kWarpSize * sizeof(uint4);
    static_assert(kOwnedWarps <= MaxThreadsPerBlock / tail::kWarpSize);
    static_assert(SmemAlignmentBytes % kPacketAlign == 0);
    static_assert(kPacketBase + kScratchBytes <= SharedStorageSize);
    auto& storage = *reinterpret_cast<Storage*>(smem);
    tail::run_cached_t2048_warp<MaxThreadsPerBlock, kCachedPackets>(
        params.tail, owned_first, owned_rows, kTokens, storage, smem + kPacketBase);
  }
};

musaError_t admit_eager_2048(int* active, int* mp_count, int* slots, int* rows, int* splits) {
  using Kernel = Eager2048Cohort16NativeBf16RangeKernel;
  *slots = 0;
  *rows = Kernel::kTileRows;
  *splits = Kernel::kSplitK;
  const auto status = query_capacity<Kernel>(active, mp_count);
  if (status != musaSuccess) return status;
  if (Kernel::kGridCTAs >= int64_t(*active) * *mp_count) {
    return musaErrorCooperativeLaunchTooLarge;
  }
  *slots = Kernel::kSlots;
  return musaSuccess;
}

musaError_t launch_eager_2048(int slots, RawArguments const& args) {
  using Kernel = Eager2048Cohort16NativeBf16RangeKernel;
  if (slots != Kernel::kSlots || !args.phase_counters) {
    return musaErrorInvalidValue;
  }
  auto params = prepare_parameters<Kernel::Projection, Kernel::kSplitK>(args, Kernel::kTokens);
  const auto grid = dim3(Kernel::kCohortGroups * Kernel::kSplitK, 1,
                        Kernel::kSlots / Kernel::kCohortGroups);
  return launch_grid<Kernel>(params, grid, args.stream);
}
#endif

#ifdef MEGAMHC_RANGE_EAGER_4100
struct Eager4100Cohort11RangeKernel {
  using Tile = CooperativeRangeKernel<3, 32, 128, true>;
  using Params = Tile::Params;
  static constexpr int kTokens = 4100;
  static constexpr int kSlots = 33;
  static constexpr int kCohortGroups = 11;
  static constexpr int kGridCTAs = kSlots * Tile::kSplitK;
  static constexpr int MaxThreadsPerBlock = Tile::MaxThreadsPerBlock;
  static constexpr int MinBlocksPerMultiprocessor = Tile::MinBlocksPerMultiprocessor;
  static constexpr int SmemAlignmentBytes = Tile::SmemAlignmentBytes;
  static constexpr int SharedStorageSize = Tile::SharedStorageSize;
  static_assert(kSlots % kCohortGroups == 0);

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    // Keep all three split stripes for eleven nearby tile groups in each z slice.
    const int split = int(blockIdx.x) / kCohortGroups;
    const int resident_tile = int(blockIdx.z) * kCohortGroups + int(blockIdx.x) % kCohortGroups;
    const int tiles = Tile::tile_count(params.projection.core.m);
    const int stride = int(gridDim.z) * kCohortGroups;
    for (int tile = resident_tile; tile < tiles; tile += stride) {
      Tile{}.run_tile(params, smem, tile, split);
      if (tile + stride < tiles) __syncthreads();
    }
  }
};

musaError_t admit_eager_4100(int* active, int* mp_count, int* slots, int* rows, int* splits) {
  using Kernel = Eager4100Cohort11RangeKernel;
  *slots = 0;
  *rows = Kernel::Tile::kTileRows;
  *splits = Kernel::Tile::kSplitK;
  const auto status = query_capacity<Kernel>(active, mp_count);
  if (status != musaSuccess) return status;
  if (Kernel::kGridCTAs >= int64_t(*active) * *mp_count) {
    return musaErrorCooperativeLaunchTooLarge;
  }
  *slots = Kernel::kSlots;
  return musaSuccess;
}

musaError_t launch_eager_4100(int slots, RawArguments const& args) {
  using Kernel = Eager4100Cohort11RangeKernel;
  if (slots != Kernel::kSlots || !args.phase_counters) {
    return musaErrorInvalidValue;
  }
  auto params = prepare_parameters<Kernel::Tile::Projection, Kernel::Tile::kSplitK>(
      args, Kernel::kTokens);
  const auto grid = dim3(Kernel::kCohortGroups * Kernel::Tile::kSplitK,
                        1, slots / Kernel::kCohortGroups);
  return launch_grid<Kernel>(params, grid, args.stream);
}
#endif

#ifdef MEGAMHC_RANGE_EAGER_3805
struct Hetero3805RangeKernel {
  using Full = CooperativeRangeKernel<2, 64, 32, true>;
  using Ragged = CooperativeRangeKernel<1, 32, 64, true>;
  static constexpr int kTokens = 3805;
  static constexpr int kFullTiles = kTokens / Full::kTileRows;
  static constexpr int kLastTile = kFullTiles * Full::kTileRows / Ragged::kTileRows;
  static constexpr int kGridCTAs = kFullTiles * Full::kSplitK + 1;
#ifdef MEGAMHC_RANGE_EAGER_3805_NATIVE_BF16_PACK
  static constexpr bool kNativeBf16Pack = true;
#else
  static constexpr bool kNativeBf16Pack = false;
#endif
  static constexpr int MaxThreadsPerBlock = Full::MaxThreadsPerBlock;
  static constexpr int MinBlocksPerMultiprocessor = Full::MinBlocksPerMultiprocessor;
  static constexpr int SmemAlignmentBytes = Full::SmemAlignmentBytes;
  static constexpr int SharedStorageSize =
      std::max(Full::SharedStorageSize, Ragged::SharedStorageSize);
  static_assert(MaxThreadsPerBlock == Ragged::MaxThreadsPerBlock);
  static_assert(SmemAlignmentBytes == Ragged::SmemAlignmentBytes);
  static_assert(Full::kTileRows % Ragged::kTileRows == 0);
  static_assert(kTokens - kFullTiles * Full::kTileRows <= Ragged::kTileRows);

  struct Params {
    Full::Params full;
    Ragged::Params ragged;
  };

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    const int task = int(blockIdx.z);
    // Give the complete-K tile for the final 29 rows the first grid position.
    if (task == 0) {
      Ragged{}.run_tile<kNativeBf16Pack>(params.ragged, smem, kLastTile, 0);
    } else {
      const int tile = (task - 1) / Full::kSplitK;
      const int split = (task - 1) % Full::kSplitK;
      Full{}.run_tile<kNativeBf16Pack>(params.full, smem, tile, split);
    }
  }
};

musaError_t admit_hetero_3805(int* active, int* mp_count, int* slots, int* rows, int* splits) {
  using Kernel = Hetero3805RangeKernel;
  *slots = 0;
  *rows = Kernel::Full::kTileRows;
  *splits = Kernel::Full::kSplitK;
  const auto status = query_capacity<Kernel>(active, mp_count);
  if (status != musaSuccess) return status;
  if (int64_t(*active) * *mp_count <= Kernel::kGridCTAs) {
    return musaErrorCooperativeLaunchTooLarge;
  }
  *slots = Kernel::kFullTiles + 1;
  return musaSuccess;
}

musaError_t launch_hetero_3805(int slots, RawArguments const& args) {
  using Kernel = Hetero3805RangeKernel;
  if (slots != Kernel::kFullTiles + 1 || !args.phase_counters) {
    return musaErrorInvalidValue;
  }
  Kernel::Params params{
      prepare_parameters<Kernel::Full::Projection, Kernel::Full::kSplitK>(args, Kernel::kTokens),
      prepare_parameters<Kernel::Ragged::Projection, Kernel::Ragged::kSplitK>(args, Kernel::kTokens),
  };
  return launch_grid<Kernel>(params, dim3(1, 1, Kernel::kGridCTAs), args.stream);
}
#endif
#endif

}  // namespace

extern "C" musaError_t zhiyuan_megamhc_cooperative_admission(
    int tokens, int* active, int* mp_count, int* grid_ctas) {
  return admission_for<false>(tokens, active, mp_count, grid_ctas);
}

extern "C" musaError_t zhiyuan_megamhc_tile_cooperative_admission(
    int tokens, int* active, int* mp_count, int* grid_ctas) {
  return admission_for<true>(tokens, active, mp_count, grid_ctas);
}

extern "C" int zhiyuan_megamhc_tile_cooperative_t256_optimized() {
  return kCompactGrid && MEGAMHC_COOPERATIVE_VECTOR_TAIL
      && MEGAMHC_POST_VECTOR_ELEMENTS == 8 && MEGAMHC_TAIL_VECTOR_ELEMENTS == 8;
}

extern "C" musaError_t zhiyuan_megamhc_cooperative_launch(
    int tokens,
    mutlass::bfloat16_t const* x,
    mutlass::bfloat16_t const* residual,
    float const* post_layer_mix,
    float const* comb_res_mix,
    float const* fn,
    float const* scale,
    float const* base,
    std::uint16_t const* norm_weight,
    mutlass::bfloat16_t* residual_out,
    float* post,
    float* comb,
    std::uint16_t* y,
    float* projection_partials,
    float* sqsum_partials,
    musaStream_t stream) {
  RawArguments args{
      x, residual, post_layer_mix, comb_res_mix, fn, scale, base, norm_weight,
      residual_out, post, comb, y, projection_partials, sqsum_partials,
      nullptr, stream,
  };
  return launch_for<false>(tokens, args);
}

extern "C" musaError_t zhiyuan_megamhc_tile_cooperative_launch(
    int tokens,
    mutlass::bfloat16_t const* x,
    mutlass::bfloat16_t const* residual,
    float const* post_layer_mix,
    float const* comb_res_mix,
    float const* fn,
    float const* scale,
    float const* base,
    std::uint16_t const* norm_weight,
    mutlass::bfloat16_t* residual_out,
    float* post,
    float* comb,
    std::uint16_t* y,
    float* projection_partials,
    float* sqsum_partials,
    unsigned* phase_counters,
    musaStream_t stream) {
  if (!phase_counters) {
    return musaErrorInvalidValue;
  }
  RawArguments args{
      x, residual, post_layer_mix, comb_res_mix, fn, scale, base, norm_weight,
      residual_out, post, comb, y, projection_partials, sqsum_partials,
      phase_counters, stream,
  };
  return launch_for<true>(tokens, args);
}

#ifdef MEGAMHC_RANGE_SPLIT_K
#ifdef MEGAMHC_RANGE_EAGER_1028
extern "C" int zhiyuan_megamhc_range_eager1028_ctas() {
  return Eager1028RangeKernel::tile_count(1028) * Eager1028RangeKernel::kSplitK;
}
#endif
#ifdef MEGAMHC_RANGE_EAGER_3076
extern "C" int zhiyuan_megamhc_range_eager3076_ctas() {
  return Eager3076RangeKernel::tile_count(3076) * Eager3076RangeKernel::kSplitK;
}
#endif
#ifdef MEGAMHC_RANGE_EAGER_3805
extern "C" int zhiyuan_megamhc_range_hetero3805_ctas() {
  return Hetero3805RangeKernel::kGridCTAs;
}
#endif
#ifdef MEGAMHC_RANGE_EAGER_4100
extern "C" int zhiyuan_megamhc_range_cohort11_4100_ctas() {
  return Eager4100Cohort11RangeKernel::kGridCTAs;
}
#endif

#ifdef MEGAMHC_RANGE_EAGER_UPPER_PREFETCH_X
extern "C" int zhiyuan_megamhc_range_upper_prefetch_x_version() {
  return 1;
}
#endif

#if defined(MEGAMHC_RANGE_EAGER_UPPER_PREFETCH_X) && defined(MEGAMHC_RANGE_EAGER_13021_NATIVE_BF16_PACK)
extern "C" int zhiyuan_megamhc_range_eager13021_native_bf16_pack_version() {
  return 1;
}
#endif

#ifdef MEGAMHC_RANGE_EAGER_2048
extern "C" int zhiyuan_megamhc_range_cohort16_2048_native_bf16_version() {
  return 1;
}
#endif

#ifdef MEGAMHC_RANGE_GRAPH_104_120_K128
extern "C" int zhiyuan_megamhc_range_graph104_120_k128_ctas() {
  using Kernel = Graph104120K128RangeKernel;
  static_assert(Kernel::tile_count(104) == Kernel::tile_count(120));
  return Kernel::tile_count(104) * Kernel::kSplitK;
}
#endif

#if defined(MEGAMHC_RANGE_GRAPH_BRIDGES) && defined(MEGAMHC_RANGE_GRAPH304_S12)
extern "C" int zhiyuan_megamhc_range_graph304_s12_ctas() {
  return Graph304S12RangeKernel::tile_count(304) * Graph304S12RangeKernel::kSplitK;
}
#endif

#if defined(MEGAMHC_RANGE_GRAPH_BRIDGES) && defined(MEGAMHC_RANGE_GRAPH_272_288_SPLIT_MAJOR)
extern "C" int zhiyuan_megamhc_range_graph272_288_split_major_ctas() {
  using Kernel = Graph272288SplitMajorRangeKernel;
  static_assert(Kernel::tile_count(272) == Kernel::tile_count(288));
  return Kernel::tile_count(272) * Kernel::kSplitK;
}
#endif

#if defined(MEGAMHC_RANGE_GRAPH_BRIDGES) && defined(MEGAMHC_RANGE_GRAPH464_SPLIT_MAJOR)
extern "C" int zhiyuan_megamhc_range_graph464_split_major_ctas() {
  using Kernel = Graph464SplitMajorRangeKernel;
  return Kernel::tile_count(464) * Kernel::kSplitK;
}
#endif

extern "C" musaError_t zhiyuan_megamhc_range_admission(
    int tokens, int* active, int* mp_count, int* slots, int* rows, int* splits) {
  if (tokens <= 0 || !active || !mp_count || !slots || !rows || !splits) {
    return musaErrorInvalidValue;
  }
#ifdef MEGAMHC_RANGE_EAGER_4100
  if (tokens == Eager4100Cohort11RangeKernel::kTokens) {
    return admit_eager_4100(active, mp_count, slots, rows, splits);
  }
#endif
#ifdef MEGAMHC_RANGE_EAGER_3805
  if (tokens == Hetero3805RangeKernel::kTokens) {
    return admit_hetero_3805(active, mp_count, slots, rows, splits);
  }
#endif
#ifdef MEGAMHC_RANGE_EAGER_2048
  if (tokens == Eager2048Cohort16NativeBf16RangeKernel::kTokens) {
    return admit_eager_2048(active, mp_count, slots, rows, splits);
  }
#endif
  return select_range_kernel(tokens, [&](auto* kernel) {
    using Kernel = std::remove_pointer_t<decltype(kernel)>;
    return admit_range<Kernel>(tokens, active, mp_count, slots, rows, splits);
  });
}

extern "C" musaError_t zhiyuan_megamhc_range_launch(
    int tokens,
    int slots,
    mutlass::bfloat16_t const* x,
    mutlass::bfloat16_t const* residual,
    float const* post_layer_mix,
    float const* comb_res_mix,
    float const* fn,
    float const* scale,
    float const* base,
    std::uint16_t const* norm_weight,
    mutlass::bfloat16_t* residual_out,
    float* post,
    float* comb,
    std::uint16_t* y,
    float* projection_partials,
    float* sqsum_partials,
    unsigned* phase_counters,
    musaStream_t stream) {
  if (tokens <= 0) {
    return musaErrorInvalidValue;
  }
  const RawArguments args{
      x, residual, post_layer_mix, comb_res_mix, fn, scale, base, norm_weight,
      residual_out, post, comb, y, projection_partials, sqsum_partials,
      phase_counters, stream,
  };
#ifdef MEGAMHC_RANGE_EAGER_4100
  if (tokens == Eager4100Cohort11RangeKernel::kTokens) {
    return launch_eager_4100(slots, args);
  }
#endif
#ifdef MEGAMHC_RANGE_EAGER_3805
  if (tokens == Hetero3805RangeKernel::kTokens) {
    return launch_hetero_3805(slots, args);
  }
#endif
#ifdef MEGAMHC_RANGE_EAGER_2048
  if (tokens == Eager2048Cohort16NativeBf16RangeKernel::kTokens) {
    return launch_eager_2048(slots, args);
  }
#endif
  return select_range_kernel(tokens, [&](auto* kernel) {
    using Kernel = std::remove_pointer_t<decltype(kernel)>;
    return launch_range<Kernel>(tokens, slots, args);
  });
}
#endif
