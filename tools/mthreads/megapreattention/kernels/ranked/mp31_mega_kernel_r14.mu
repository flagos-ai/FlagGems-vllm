#include <cstdint>
#include <musa_runtime.h>

#include "mute/tensor.hpp"
#include "mutlass/arch/barrier.hpp"
#include "mutlass/device_kernel.h"
#include "mutlass/gemm/collective/collective_builder.hpp"
#include "mutlass/epilogue/collective/collective_builder.hpp"
#include "mutlass/gemm/kernel/gemm_universal.hpp"
#include "mutlass/util/packed_stride.hpp"

#include "mp31_mega_transport.hpp"
#ifdef MP31_MEGA_WITH_ATTENTION
#if defined(MP31_MEGA_REGISTER_EPILOGUE)
#include "mp31_mega_epilogue_register.hpp"
#elif defined(MP31_MEGA_STATIC_EPILOGUE)
#include "mp31_mega_epilogue_static.hpp"
#else
#include "mp31_mega_epilogue.hpp"
#endif
#endif

namespace mp31_mega {
using namespace mute;

#ifndef MP31_MEGA_TILE_M
#define MP31_MEGA_TILE_M 256
#endif
#ifndef MP31_MEGA_TILE_N
#define MP31_MEGA_TILE_N 256
#endif
#ifndef MP31_MEGA_TILE_K
#define MP31_MEGA_TILE_K 64
#endif
#ifndef MP31_MEGA_STAGES
#define MP31_MEGA_STAGES 2
#endif
#ifndef MP31_MEGA_TP
#define MP31_MEGA_TP 2
#endif
using BF16 = mutlass::bfloat16_t;
using Arch = mutlass::arch::Mp31;
using TensorOp = mutlass::arch::OpClassTensorOp;
using RowMajor = mutlass::layout::RowMajor;
using ColumnMajor = mutlass::layout::ColumnMajor;
using Problem = Shape<int, int, int>;
using Tile = Shape<Int<MP31_MEGA_TILE_M>, Int<MP31_MEGA_TILE_N>, Int<MP31_MEGA_TILE_K>>;
using Cluster = Shape<_1, _1, _1>;
using Mainloop = typename mutlass::gemm::collective::CollectiveBuilder<
    Arch, TensorOp, BF16, RowMajor, 8, BF16, ColumnMajor, 8, float,
    Tile, Cluster, mutlass::gemm::collective::StageCount<MP31_MEGA_STAGES>,
    mutlass::gemm::KernelTmeWarpSpecialized>::CollectiveOp;
using RawEpilogue = typename mutlass::epilogue::collective::CollectiveBuilder<
    Arch, TensorOp, Tile, Cluster, mutlass::epilogue::collective::EpilogueTileAuto,
    float, float, BF16, RowMajor, 8, BF16, RowMajor, 8,
    mutlass::epilogue::NoSmem,
    mutlass::epilogue::fusion::LinearCombination<BF16, float, BF16, float>,
    Mainloop>::CollectiveOp;
using Gemm = mutlass::gemm::kernel::GemmUniversal<
    Problem, Mainloop, RawEpilogue, mutlass::gemm::PersistentScheduler>;

constexpr int TileM = MP31_MEGA_TILE_M;
constexpr int TileN = MP31_MEGA_TILE_N;
constexpr int TileK = MP31_MEGA_TILE_K;
constexpr int HeadDim = 256;
constexpr int HeadsPerTile = TileN / HeadDim;
constexpr int Threads = Gemm::MaxThreadsPerBlock;
constexpr int MmaWarps = Mainloop::NumTCEWarps;
constexpr int MainloopBytes = sizeof(Mainloop::SharedStorage);
#ifdef MP31_MEGA_WITH_ATTENTION
constexpr int AttentionBytes = kEpilogueStorageBytes;
#else
constexpr int AttentionBytes = 0;
#endif
constexpr int EpilogueBarrier = Mainloop::NumBarriers;
constexpr int Tp = MP31_MEGA_TP;
static_assert(Tp == 2 || Tp == 4);
constexpr int RowsPerChunk = 128;
static_assert(TileM == 32 || TileM == 64 || TileM == 128 || TileM == 256);
static_assert(TileM % RowsPerChunk == 0 || RowsPerChunk % TileM == 0);
constexpr int ChunksPerTile = TileM >= RowsPerChunk ? TileM / RowsPerChunk : 1;
static_assert(TileN == 256 || TileN == 512);
static_assert(MainloopBytes + AttentionBytes <= 192 * 1024);

struct LaunchParams {
  TransportParams transport;
  unsigned long long* ticket;
  int packed_heads;
  int programs;
  Mainloop::Params input;
  Mainloop::Params inbox;
  RawEpilogue::Params raw;
#ifdef MP31_MEGA_WITH_ATTENTION
  EpilogueParams attention;
#endif
};

struct Job {
  int owner;
  int shard_tile;
  int head;
};

#ifndef MP31_MEGA_GROUP_ROWS
#define MP31_MEGA_GROUP_ROWS 0
#endif
#ifndef MP31_MEGA_SERPENTINE
#define MP31_MEGA_SERPENTINE 0
#endif
#ifndef MP31_MEGA_GROUP_REMOTE_ONLY
#define MP31_MEGA_GROUP_REMOTE_ONLY 0
#endif

#ifndef MP31_MEGA_R14_PEER_ROWS
#define MP31_MEGA_R14_PEER_ROWS 0
#endif
#ifndef MP31_MEGA_R14_LOCAL_LEAD
#define MP31_MEGA_R14_LOCAL_LEAD 0
#endif

__device__ Job locate_job(int index, int local_tiles, int rank, int heads) {
  const int owner_span = local_tiles * heads;
#if MP31_MEGA_R14_PEER_ROWS > 0
  constexpr int kRows = MP31_MEGA_R14_PEER_ROWS;
  constexpr int kLead = MP31_MEGA_R14_LOCAL_LEAD;
  constexpr int kPeers = Tp - 1;
  const int groups = local_tiles / kRows;
  if (local_tiles % kRows == 0) {
    const int jobs_per_group = kRows * heads;
    int peer_index = index - owner_span;
    if (kLead > 0 && groups > kLead) {
      const int local_prefix = kLead * jobs_per_group;
      if (index < local_prefix) {
        const int group = index / jobs_per_group;
        const int item = index % jobs_per_group;
        return {rank, group * kRows + item % kRows, item / kRows};
      }
      const int remaining = index - local_prefix;
      const int mixed_jobs = (groups - kLead) * Tp * jobs_per_group;
      if (remaining < mixed_jobs) {
        const int wave = remaining / (Tp * jobs_per_group);
        const int item = remaining % (Tp * jobs_per_group);
        if (item >= kPeers * jobs_per_group) {
          const int local_item = item - kPeers * jobs_per_group;
          return {rank, (kLead + wave) * kRows + local_item % kRows,
                  local_item / kRows};
        }
        peer_index = wave * kPeers * jobs_per_group + item;
      } else {
        peer_index = (groups - kLead) * kPeers * jobs_per_group +
                     remaining - mixed_jobs;
      }
    }
    if (peer_index >= 0) {
      const int peer = 1 + peer_index % kPeers;
      const int peer_job = peer_index / kPeers;
      const int group = peer_job / jobs_per_group;
      const int item = peer_job % jobs_per_group;
      return {(rank + peer) % Tp, group * kRows + item % kRows, item / kRows};
    }
  }
#endif
  const int owner_relative = index / owner_span;
  const int owner = (rank + owner_relative) % Tp;
  const int item = index % owner_span;
  int row = item % local_tiles;
  int head = item / local_tiles;
  if constexpr (MP31_MEGA_BALANCE_PAIRS) {
    if (heads % 2 == 0 && local_tiles <= 32) {
      const int pair = item / (local_tiles * 2);
      row = (item / 2) % local_tiles;
      head = pair * 2 + item % 2;
    }
  }
  if constexpr (MP31_MEGA_GROUP_ROWS > 0) {
    constexpr int kGroup = MP31_MEGA_GROUP_ROWS;
    if (local_tiles % kGroup == 0 &&
        (!MP31_MEGA_GROUP_REMOTE_ONLY || owner_relative != 0)) {
      const int group = item / (kGroup * heads);
      int offset = item % kGroup;
      head = (item / kGroup) % heads;
      if constexpr (MP31_MEGA_SERPENTINE) {
        if ((head & 1) != 0) offset = kGroup - 1 - offset;
        if ((group & 1) != 0) head = heads - 1 - head;
      }
      row = group * kGroup + offset;
    }
  } else if constexpr (MP31_MEGA_SERPENTINE) {
    if (owner_relative == 0 && (head & 1) != 0) {
      row = local_tiles - 1 - row;
    }
  }
  return {owner, row, head};
}

template <bool Attention>
__global__ __launch_bounds__(Threads, MP31_MEGA_BLOCKS_PER_MP)
void mega_kernel(MUTLASS_GRID_CONSTANT LaunchParams const params) {
  extern __shared__ char shared_data[] __attribute__((aligned(256)));
  auto* scratch_ticket = reinterpret_cast<unsigned long long*>(shared_data);
  if (threadIdx.x == 0) {
    *scratch_ticket = atomicAdd(params.ticket, 1ULL);
  }
  __syncthreads();
  unsigned long long claim = *scratch_ticket;
  const int lane = int(claim % params.programs);
  const int epoch = int(claim / params.programs + 1);
  __syncthreads();

  const auto& transport = params.transport;
  const int rank = transport.rank;
  if (lane < transport.comm_ctas) {
    send_shard<Tp, Threads>(transport, lane, epoch);
#ifdef MP31_MEGA_RESERVE_COMM
    return;
#endif
  }
#ifdef MP31_MEGA_RESERVE_COMM
  const int compute_lane = lane - transport.comm_ctas;
  const int compute_programs = params.programs - transport.comm_ctas;
#else
  const int compute_lane = lane;
  const int compute_programs = params.programs;
#endif

  int thread_idx = int(threadIdx.x);
  int warp_idx = mutlass::canonical_warp_idx();
  int squad_idx = mutlass::canonical_warp_squad_idx();
  mutlass::arch::allocate_async_barriers(Mainloop::NumBarriers + int(Attention));
  if constexpr (Attention) {
    if (warp_idx == 0) {
      mutlass::arch::AsyncBarrier(EpilogueBarrier).init(MmaWarps);
    }
  }

  Mainloop mainloop;
  const int local_rows = transport.local_rows;
  const int tokens = local_rows * Tp;
  const int width = params.packed_heads * HeadDim;
  const int n_tiles = params.packed_heads / HeadsPerTile;
  const int hidden_size = transport.hidden_size;
  const auto input_problem = make_shape(local_rows, width, hidden_size, Int<1>{});
  const auto global_problem = make_shape(tokens, width, hidden_size, Int<1>{});
  const auto local_inputs = mainloop.load_init(input_problem, params.input);
  const auto inbox_inputs = mainloop.load_init(global_problem, params.inbox);

  typename Mainloop::PipelineDataParams pipeline_config;
  pipeline_config.transaction_bytes =
      Mainloop::TmeTransactionBytesMK + Mainloop::TmeTransactionBytesNK;
  pipeline_config.num_consumers = MmaWarps;
  pipeline_config.num_producers = 1;
  typename Mainloop::MainloopPipelineData pipeline(pipeline_config);
  typename Mainloop::PipelineSequenceParams sequence_config;
  sequence_config.group_size = mutlass::NumWarpsPerWarpSquad;
  sequence_config.group_id = squad_idx - 1;
  typename Mainloop::MainloopPipelineSequence sequence(
      sequence_config, Mainloop::DispatchPolicy::Stages * 2);
  typename Mainloop::PipelineState read_state;
  auto write_state = mutlass::make_producer_start_state<Mainloop::MainloopPipelineData>();
  __syncthreads();

  const int local_tiles = local_rows / TileM;
  const int jobs = local_tiles * n_tiles * Tp;
  const int k_tiles = hidden_size / TileK;
  if (squad_idx == 0) {
    MUTLASS_PRAGMA_NO_UNROLL
    for (int job_id = compute_lane; job_id < jobs; job_id += compute_programs) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
      __musa_loop_transparent_outermost();
#endif
      auto job = locate_job(job_id, local_tiles, rank, n_tiles);
      const bool local = job.owner == rank;
      if (!local && warp_idx == 0) {
        // All lanes issuing the native TME loads acquire the published data.
#ifdef MP31_MEGA_LEADER_READY
        if (thread_idx == 0) {
#endif
          for (int part = 0; part < ChunksPerTile; ++part) {
            int chunk = job.shard_tile * TileM / RowsPerChunk + part;
            observe_epoch(chunk_flag(transport, job.owner, chunk), epoch);
          }
#ifdef MP31_MEGA_LEADER_READY
        }
        __syncwarp();
#endif
        __musa_fence_acq();
#ifdef MP31_MEGA_LEADER_READY
        __syncwarp();
#endif
      }
      int global_tile = job.owner * local_tiles + job.shard_tile;
#ifdef MP31_MEGA_STATIC_DESCRIPTORS
      auto load_tile = [&](auto const& inputs, auto const& tme_params, int m_tile) {
        auto m_coord = idx2crd(m_tile, shape<2>(get<0>(inputs)));
        auto n_coord = idx2crd(job.head, shape<2>(get<1>(inputs)));
        auto l_coord = idx2crd(0, shape<4>(get<1>(inputs)));
        auto output_coord = make_coord(m_coord, n_coord, _, l_coord);
        auto g_b = get<1>(inputs)(_, _, n_coord, _, l_coord);
        auto k_iter = make_coord_iterator(shape<2>(g_b));
        mainloop.load(
            inputs, output_coord, k_iter, k_tiles, shared_data,
            tme_params, pipeline, write_state);
      };
      if (local) {
        load_tile(local_inputs, params.input, job.shard_tile);
      } else {
        load_tile(inbox_inputs, params.inbox, global_tile);
      }
#else
      int m_tile = local ? job.shard_tile : global_tile;
      const auto& inputs = local ? local_inputs : inbox_inputs;
      const auto& tme_params = local ? params.input : params.inbox;
      auto m_coord = idx2crd(m_tile, shape<2>(get<0>(inputs)));
      auto n_coord = idx2crd(job.head, shape<2>(get<1>(inputs)));
      auto l_coord = idx2crd(0, shape<4>(get<1>(inputs)));
      auto output_coord = make_coord(m_coord, n_coord, _, l_coord);
      auto g_b = get<1>(inputs)(_, _, n_coord, _, l_coord);
      auto k_iter = make_coord_iterator(shape<2>(g_b));
      mainloop.load(
          inputs, output_coord, k_iter, k_tiles, shared_data,
          tme_params, pipeline, write_state);
#endif
    }
  } else {
    MUTLASS_PRAGMA_NO_UNROLL
    for (int job_id = compute_lane; job_id < jobs; job_id += compute_programs) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
      __musa_loop_transparent_outermost();
#endif
      auto job = locate_job(job_id, local_tiles, rank, n_tiles);
      int global_tile = job.owner * local_tiles + job.shard_tile;
      auto m_coord = idx2crd(global_tile, shape<2>(get<0>(inbox_inputs)));
      auto n_coord = idx2crd(job.head, shape<2>(get<1>(inbox_inputs)));
      auto l_coord = idx2crd(0, shape<4>(get<1>(inbox_inputs)));
      auto output_coord = make_coord(m_coord, n_coord, _, l_coord);

      Mainloop::TiledMma tiled_mma;
      auto accum = partition_fragment_C(tiled_mma, take<0, 2>(Tile{}));
      mainloop.mma(
          inbox_inputs, output_coord, accum, k_tiles, thread_idx,
          shared_data, pipeline, sequence, read_state);

#ifdef MP31_MEGA_WITH_ATTENTION
      if constexpr (Attention) {
        store_attention_tile<TileM, TileN>(
            params.attention, accum, tiled_mma, thread_idx,
            global_tile * TileM, job.head * HeadsPerTile, shared_data + MainloopBytes, EpilogueBarrier);
      } else
#endif
      {
        auto residue = make_tuple(tokens - global_tile * TileM, width - job.head * TileN, Int<0>{});
        RawEpilogue{params.raw}(
            global_problem, Tile{}, output_coord, accum,
            tiled_mma, residue, thread_idx, shared_data);
      }
    }
  }
}

LaunchParams make_launch_params(
    TransportParams const& transport, BF16 const* inbox,
    BF16 const* weight, unsigned long long* ticket, int heads, int programs) {
  LaunchParams params{};
  params.transport = transport;
  params.ticket = ticket;
  params.packed_heads = heads;
  params.programs = programs;
  const int local_rows = transport.local_rows;
  const int global_rows = Tp * local_rows;
  const int k = transport.hidden_size;
  const int n = heads * HeadDim;

  auto stride_input = mutlass::make_mute_packed_stride(Gemm::StrideA{}, {local_rows, k, 1});
  auto stride_inbox = mutlass::make_mute_packed_stride(Gemm::StrideA{}, {global_rows, k, 1});
  auto stride_weight = mutlass::make_mute_packed_stride(Gemm::StrideB{}, {n, k, 1});
  params.input = Mainloop::to_underlying_arguments(
      Problem{local_rows, n, k},
      {static_cast<BF16 const*>(transport.hidden), stride_input, weight, stride_weight}, nullptr);
  params.inbox = Mainloop::to_underlying_arguments(
      Problem{global_rows, n, k}, {inbox, stride_inbox, weight, stride_weight}, nullptr);
  return params;
}

}  // namespace mp31_mega

extern "C" {
int mp31_mega_configure(int attention) {
  using namespace mp31_mega;
#ifdef MP31_MEGA_WITH_ATTENTION
  if (attention) {
    return musaFuncSetAttribute(
        mega_kernel<true>, musaFuncAttributeMaxDynamicSharedMemorySize,
        MainloopBytes + AttentionBytes);
  }
#else
  if (attention) {
    return musaErrorNotSupported;
  }
#endif
  return musaFuncSetAttribute(
      mega_kernel<false>, musaFuncAttributeMaxDynamicSharedMemorySize, MainloopBytes);
}

int mp31_mega_launch_raw(
    mp31_mega::TransportParams const* transport,
    void const* inbox, void const* weight, void* raw, void* ticket,
    int packed_heads, int programs, void* stream) {
  using namespace mp31_mega;
  if (!transport || transport->local_rows % TileM || transport->hidden_size % TileK ||
      packed_heads % HeadsPerTile) {
    return musaErrorInvalidValue;
  }
  auto params = make_launch_params(
      *transport, static_cast<BF16 const*>(inbox), static_cast<BF16 const*>(weight),
      static_cast<unsigned long long*>(ticket), packed_heads, programs);
  const int m = Tp * transport->local_rows;
  const int n = packed_heads * HeadDim;
  auto stride_c = mutlass::make_mute_packed_stride(Gemm::StrideC{}, {m,n,1});
  auto stride_d = mutlass::make_mute_packed_stride(Gemm::StrideD{}, {m,n,1});
  auto* output = static_cast<BF16*>(raw);
  params.raw = RawEpilogue::to_underlying_arguments(
      Problem{m,n,transport->hidden_size}, {{1.0f,0.0f},output,stride_c,output,stride_d}, nullptr);
  mega_kernel<false><<<programs, Threads, MainloopBytes,
                       static_cast<musaStream_t>(stream)>>>(params);
  return musaGetLastError();
}

#ifdef MP31_MEGA_WITH_ATTENTION
int mp31_mega_launch_attention(
    mp31_mega::TransportParams const* transport,
    mp31_mega::EpilogueParams const* attention,
    void const* inbox, void const* weight, void* ticket, int packed_heads,
    int programs, void* stream) {
  using namespace mp31_mega;
  if (!transport || !attention || transport->local_rows % TileM ||
      transport->hidden_size % TileK || packed_heads % HeadsPerTile) {
    return musaErrorInvalidValue;
  }
  auto params = make_launch_params(
      *transport, static_cast<BF16 const*>(inbox), static_cast<BF16 const*>(weight),
      static_cast<unsigned long long*>(ticket), packed_heads, programs);
  if (attention->tokens != Tp * transport->local_rows) return -1;
  params.attention = *attention;
  mega_kernel<true><<<programs, Threads, MainloopBytes + AttentionBytes,
                      static_cast<musaStream_t>(stream)>>>(params);
  return musaGetLastError();
}
#endif

int mp31_mega_kernel_attributes(int attention, int* registers, size_t* local_bytes,
                                size_t* static_shared_bytes, int* max_threads) {
  using namespace mp31_mega;
  musaFuncAttributes attr{};
  musaError_t result;
#ifdef MP31_MEGA_WITH_ATTENTION
  if (attention) {
    result = musaFuncGetAttributes(&attr, mega_kernel<true>);
  } else
#endif
  {
    result = musaFuncGetAttributes(&attr, mega_kernel<false>);
  }
  if (result != musaSuccess) {
    return result;
  }
  *registers = attr.numRegs;
  *local_bytes = attr.localSizeBytes;
  *static_shared_bytes = attr.sharedSizeBytes;
  *max_threads = attr.maxThreadsPerBlock;
  return musaSuccess;
}

int mp31_mega_tile_rows() { return mp31_mega::TileM; }
int mp31_mega_tile_columns() { return mp31_mega::TileN; }
int mp31_mega_world_size() { return mp31_mega::Tp; }
}
