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

#include <type_traits>

#include <mate/gemm/deep_gemm/mp31_tf32_hc_prenorm_gemm.hpp>
#include <musa_runtime.h>

namespace zhiyuan::megamhc::mthreads {

// Use Mate's TME/TF32 projection and accumulate the BF16 row squares from
// the cast squad's existing register fragments.
template <class Core, bool SingleCastStage = false>
struct Mp31ProjectionScalarSqsum : Core {
  using Params = typename Core::Params;
  using PipelineMain = typename Core::PipelineMain;
  using PipelineCast = std::conditional_t<
      SingleCastStage, mutlass::Mp31PipelineAsyncWarpSpecialized<1, Core::BarRatio>,
      typename Core::PipelineCast>;
  using PipelineCastState = typename PipelineCast::PipelineState;

 private:
  static constexpr auto cast_layout() {
    if constexpr (SingleCastStage) {
      using Atom = typename Core::CollectiveMmaAB::SmemLayoutAtomA;
      return mute::tile_to_shape(
          Atom{}, mute::make_shape(
              mute::Int<Core::BlockM>{}, mute::Int<Core::BlockK>{}, mute::_1{}));
    } else {
      return typename Core::SmemLayoutAB_A{};
    }
  }

  using CastLayout = decltype(cast_layout());

  struct CompactSharedStorage {
    mute::array_aligned<typename Core::ElementA,
                        mute::cosize_v<typename Core::SmemLayoutAA_A>,
                        Core::SmemAlignmentBytes> smem_a_bf16;
    mute::array_aligned<float, mute::cosize_v<CastLayout>,
                        Core::SmemAlignmentBytes> smem_a_fp32;
    mute::array_aligned<typename Core::ElementB,
                        mute::cosize_v<typename Core::SmemLayoutB>,
                        Core::SmemAlignmentBytes> smem_b;
  };

  struct CompactBarrierStorage {
    uint8_t PipelineMain[PipelineMain::NumBarriers];
    uint8_t PipelineCast[PipelineCast::NumBarriers];
  };

  using BarrierStorage = std::conditional_t<
      SingleCastStage, CompactBarrierStorage, typename Core::BarrierStorage>;

 public:
  using SharedStorage = std::conditional_t<
      SingleCastStage, CompactSharedStorage, typename Core::SharedStorage>;
  static constexpr int SharedStorageSize =
      SingleCastStage ? sizeof(CompactSharedStorage) : Core::SharedStorageSize;
  static_assert(!SingleCastStage || (Core::BlockM == 32 && Core::BlockN == 32 &&
                                    Core::kStages == 2));

  static_assert(Core::NumLoadWarpSquads == 1 && Core::NumSqrsumSquads == 1 &&
                Core::NumGemmSquads == 1);
  static_assert(Core::NumThreadsPerWarp == 32);
  static_assert((Core::kCastThreadsPerRow & (Core::kCastThreadsPerRow - 1)) == 0);
  static_assert(Core::NumThreadsPerWarp % Core::kCastThreadsPerRow == 0);

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    run(params, smem, int(blockIdx.z));
  }

  MUTLASS_DEVICE void run(Params const& params, char* smem, int m_block) {
    run_split(params, smem, m_block, int(blockIdx.x));
  }

  struct KPartition {
    int begin;
    int count;
  };

  template <int HiddenSplits = 0>
  MUTLASS_DEVICE static KPartition k_partition(Params const& params, int split) {
    using namespace mute;
    static_assert(HiddenSplits == 0 || HiddenSplits == 3);
    if constexpr (HiddenSplits == 3) {
      // Each split owns one hidden stripe in all four residual targets.
      constexpr int kHiddenBlocks = 4096 / Core::BlockK;
      constexpr int kBlocksPerSplit = kHiddenBlocks / HiddenSplits;
      constexpr int kExtraBlocks = kHiddenBlocks % HiddenSplits;
      return {split * kBlocksPerSplit + min(split, kExtraBlocks),
              4 * (kBlocksPerSplit + int(split < kExtraBlocks))};
    }
    return {
        split * params.num_k_blocks_per_split + min(split, params.remain_k_blocks),
        params.num_k_blocks_per_split + int(split < params.remain_k_blocks),
    };
  }

  template <int HiddenSplits = 0>
  MUTLASS_DEVICE void run_split(Params const& params, char* smem, int m_block, int split) {
    using namespace mute;
    auto& shared = *reinterpret_cast<SharedStorage*>(smem);
    mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage));
    auto* barriers = reinterpret_cast<BarrierStorage*>(0);

    typename PipelineMain::Params main_params;
    main_params.transaction_bytes = Core::TmeTransactionBytesB + Core::TmeTransactionBytesA;
    main_params.num_consumers = Core::NumConsumerWarpsMain;
    main_params.num_producers = 1;
    PipelineMain main(main_params, reinterpret_cast<uint64_t>(&barriers->PipelineMain));
    typename PipelineCast::Params cast_params;
    cast_params.producer_arv_count = Core::NumCastWarps;
    cast_params.consumer_arv_count = Core::NumConsumerWarpsB;
    PipelineCast cast(cast_params, reinterpret_cast<uint64_t>(&barriers->PipelineCast));

    const auto [k_begin, k_count] = k_partition<HiddenSplits>(params, split);
    const int squad = mutlass::canonical_warp_squad_idx();

    auto a_bf16 = make_tensor(
        make_smem_ptr(shared.smem_a_bf16.data()), typename Core::SmemLayoutAA_A{});
    auto a_fp32 = make_tensor(
        make_smem_ptr(reinterpret_cast<mutlass::tfloat32_t*>(shared.smem_a_fp32.data())),
        CastLayout{});
    auto b = make_tensor(
        make_smem_ptr(reinterpret_cast<mutlass::tfloat32_t*>(shared.smem_b.data())),
        typename Core::SmemLayoutB{});

    __syncthreads();
    if (squad == 0) {
      const int warp = mutlass::canonical_warp_idx_sync();
      if (warp == 0) {
        load_tiles<HiddenSplits>(params, a_bf16, b, main, m_block, k_begin, k_count);
      }
    } else if (squad == int(Core::NumLoadWarpSquads)) {
      cast_and_sum(params, a_bf16, a_fp32, main, cast, m_block, split, k_count);
    } else {
      project(params, a_fp32, b, main, cast, m_block, split, k_count);
    }
  }

 private:
  template <int HiddenSplits, class TensorA, class TensorB>
  MUTLASS_DEVICE static void load_tiles(
      Params const& params, TensorA& a, TensorB& b, PipelineMain& main,
      int m_block, int k_begin, int k_count) {
    using namespace mute;
    const auto loader_a = params.tme_a.get_slice(0);
    const auto loader_b = params.tme_b.get_slice(0);
    auto global_a = local_tile(
        params.tme_a.get_tme_tensor(make_shape(params.m, params.k)),
        make_shape(Int<Core::BlockM>{}, Int<Core::BlockK>{}), make_coord(_, _));
    auto global_b = local_tile(
        params.tme_b.get_tme_tensor(make_shape(params.n, params.k)),
        make_shape(Int<Core::BlockN>{}, Int<Core::BlockK>{}), make_coord(_, _));
    auto write = mutlass::make_producer_start_state_warpspecialized<PipelineMain>();
    for (int kb = 0; kb < k_count; ++kb) {
      main.producer_acquire(write);
      const int stage = int(write.index());
      const uint32_t barrier = main.producer_get_barrier_id(write);
      constexpr int kHiddenBlocks = 4096 / Core::BlockK;
      const int global_k = HiddenSplits == 3
          ? (kb % 4) * kHiddenBlocks + k_begin + kb / 4 : k_begin + kb;
      copy(
          params.tme_a.with(barrier),
          loader_a.partition_S(global_a(_, _, m_block, global_k)),
          loader_a.partition_D(a(_, _, stage)));
      copy(
          params.tme_b.with(barrier),
          loader_b.partition_S(global_b(_, _, int(blockIdx.y), global_k)),
          loader_b.partition_D(b(_, _, stage)));
      ++write;
    }
  }

  template <class TensorBf16, class TensorFp32>
  MUTLASS_DEVICE static void cast_and_sum(
      Params const& params, TensorBf16& a_bf16, TensorFp32& a_fp32,
      PipelineMain& main, PipelineCast& cast, int m_block, int split, int k_count) {
    using namespace mute;
    constexpr int kFragment = Core::kCastFragmentSize;
    constexpr int kRowLanes = Core::kCastThreadsPerRow;
    const int tid = int(threadIdx.x) - int(Core::NumLoadWarpSquads * Core::NumThreadsPerWarpSquad);
    typename Core::S2RTiledCopy s2r;
    typename Core::R2STiledCopy r2s;
    auto load = s2r.get_thread_slice(tid);
    auto store = r2s.get_thread_slice(tid);
    auto bf16 = make_fragment_like(load.partition_S(a_bf16(_, _, _0{})));
    auto bf16_view = load.retile_D(bf16);
    auto fp32 = make_fragment_like<float>(bf16);
    auto fp32_view = store.retile_S(fp32);
    auto rows = make_identity_tensor(make_shape(Int<Core::BlockM>{}, Int<Core::BlockK>{}));
    auto coordinates = load.partition_S(rows);

    static_assert(MUTE_STATIC_V(size(fp32)) % kFragment == 0);
    // Each cast fragment covers kFragment adjacent elements in one row.
    constexpr int kChunks = MUTE_STATIC_V(size(fp32)) / kFragment;
    float squared[kChunks]{};
    typename Core::PipelineState read;
    auto write = mutlass::make_producer_start_state_warpspecialized<PipelineCast>();
    for (int kb = 0; kb < k_count; ++kb) {
      main.consumer_wait(read);
      if constexpr (!SingleCastStage) cast.producer_acquire(write);
      copy(s2r, load.partition_S(a_bf16(_, _, int(read.index()))), bf16_view);
      mate::deep_gemm::detail::convert_op<kFragment>(bf16, fp32);

      MUTE_UNROLL
      for (int chunk = 0; chunk < kChunks; ++chunk) {
        MUTE_UNROLL
        for (int part = 0; part < kFragment; ++part) {
          const float value = fp32(chunk * kFragment + part);
          squared[chunk] += value * value;
        }
      }
      if constexpr (SingleCastStage) cast.producer_acquire(write);
      copy(r2s, fp32_view, store.partition_D(a_fp32(_, _, int(write.index()))));
      __syncwarp();
      cast.producer_commit(write);
      main.consumer_release(read);
      ++read;
      ++write;
    }

    if (int(blockIdx.y) == 0) {
      auto global_squares = make_tensor(
          make_gmem_ptr(params.ptr_sqr_sum),
          make_shape(params.num_splits, params.m), params.stride_sqr_sum)(split, _);
      const int row_begin = m_block * Core::BlockM;
      const int valid_rows = min(Core::BlockM, params.m - row_begin);
      MUTE_UNROLL
      for (int chunk = 0; chunk < kChunks; ++chunk) {
        float sum = squared[chunk];
        MUTE_UNROLL
        for (int delta = kRowLanes / 2; delta > 0; delta /= 2) {
          sum += __shfl_down_sync(0xffffffffu, sum, delta);
        }
        if (tid % kRowLanes == 0) {
          const int row = int(get<0>(coordinates(chunk * kFragment)));
          if (row < valid_rows) {
            global_squares(row_begin + row) = sum;
          }
        }
      }
    }
  }

  template <class TensorA, class TensorB>
  MUTLASS_DEVICE static void project(
      Params const& params, TensorA& a, TensorB& b, PipelineMain& main,
      PipelineCast& cast, int m_block, int split, int k_count) {
    using namespace mute;
    constexpr int kFirstThread =
        (Core::NumLoadWarpSquads + Core::NumSqrsumSquads) * Core::NumThreadsPerWarpSquad;
    typename Core::TiledMmaAB tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(int(threadIdx.x) - kFirstThread);
    const auto output_tile = take<0, 2>(typename Core::TileShape{});
    auto accumulator = partition_fragment_C(tiled_mma, output_tile);
    clear(accumulator);
    auto fragment_a = thread_mma.make_fragment_A(thread_mma.partition_A(a));
    auto fragment_b = thread_mma.make_fragment_B(thread_mma.partition_B(b));
    typename Core::PipelineState read_main;
    PipelineCastState read_cast;

    for (int kb = 0; kb < k_count; ++kb) {
      main.consumer_wait(read_main);
      cast.consumer_wait(read_cast);
      const int stage_a = int(read_cast.index());
      const int stage_b = int(read_main.index());
      MUTE_UNROLL
      for (int mma_k = 0; mma_k < size<2>(fragment_a); ++mma_k) {
        mute::gemm(
            tiled_mma, fragment_a(_, _, mma_k, stage_a),
            fragment_b(_, _, mma_k, stage_b), accumulator);
      }
      mate::warpsquad_commit_batch();
      mate::warpsquad_wait();
      cast.consumer_release(read_cast);
      main.consumer_release(read_main);
      ++read_cast;
      ++read_main;
    }

    const int n_block = int(blockIdx.y);
    auto global_output = make_tensor(
        make_gmem_ptr(params.ptr_d), make_shape(params.num_splits, params.m, params.n),
        params.stride_d)(split, _, _);
    auto output = local_tile(global_output, output_tile, make_coord(m_block, n_block));
    auto destination = thread_mma.partition_C(output);
    auto identity = make_identity_tensor(output_tile);
    auto coordinates = thread_mma.partition_C(identity);
    auto residue = make_coord(
        min(Core::BlockM, params.m - m_block * Core::BlockM),
        min(Core::BlockN, params.n - n_block * Core::BlockN));
    MUTE_UNROLL
    for (int i = 0; i < size(accumulator); ++i) {
      if (elem_less(coordinates(i), residue)) {
        destination(i) = typename Core::ElementD(accumulator(i));
      }
    }
  }
};

}  // namespace zhiyuan::megamhc::mthreads
