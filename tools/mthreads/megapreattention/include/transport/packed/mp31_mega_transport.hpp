#pragma once

#include <cstddef>
#include <cstdint>
#include <musa_runtime.h>

namespace mp31_mega {

inline constexpr int kChunkRows = 128;
inline constexpr int kBf16PerVector = 8;

// All ranks agree on the geometry. The pointer tables hold device-visible
// bases in process-group rank order. Each inbox has TP contiguous shards;
// each signals buffer has comm_ctas arrival flags then TP * chunks ready flags.
struct TransportParams {
  const void* hidden;
  const std::uint64_t* inbox_ptrs;
  const std::uint64_t* signal_ptrs;
  int* signals;
  int rank;
  int local_rows;
  int hidden_size;
  int comm_ctas;
};

__host__ __device__ __forceinline__ int chunk_count(const TransportParams& p) {
  return p.local_rows / kChunkRows;
}

__host__ __device__ __forceinline__ int* chunk_flag(
    const TransportParams& p, int owner, int chunk) {
  return p.signals + p.comm_ctas + owner * chunk_count(p) + chunk;
}

__device__ __forceinline__ void observe_epoch(int* flag, int epoch) {
  // Use a system-scope CAS as the coherent read, including for a peer flag.
  while (atomicCAS_system(flag, epoch, epoch) < epoch) {
  }
}

__device__ __forceinline__ void acquire_system() {
  __musa_fence_acq();
}

__device__ __forceinline__ void release_system() {
  __musa_fence_rel();
}

// Use before a CTA branches into different MMA or load warp groups. The first
// barrier orders each thread's acquire after the leader observes publication.
// The second keeps a TME issuer from starting until every reader has acquired.
__device__ __forceinline__ void wait_chunk(
    const TransportParams& p, int owner, int chunk, int epoch) {
  if (threadIdx.x == 0) {
    observe_epoch(chunk_flag(p, owner, chunk), epoch);
  }
  __syncthreads();
  acquire_system();
  __syncthreads();
}

template <int TP>
__device__ __forceinline__ void enter_transport_epoch(
    const TransportParams& p, int lane, int epoch) {
  static_assert(TP == 2 || TP == 4 || TP == 8);
  release_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    // Reaching this launch proves that all readers on this rank finished
    // the preceding epoch on their ordered stream.
    atomicCAS_system(p.signals + lane, epoch - 1, epoch);
    #pragma unroll
    for (int step = 1; step < TP; ++step) {
      const int peer = (p.rank + step) % TP;
      int* peer_signals = reinterpret_cast<int*>(p.signal_ptrs[peer]);
      observe_epoch(peer_signals + lane, epoch);
    }
  }
  __syncthreads();
  acquire_system();
}

template <int TP>
__device__ __forceinline__ void publish_chunk(
    const TransportParams& p, int chunk, int epoch) {
  release_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int ready_offset = p.comm_ctas + p.rank * chunk_count(p) + chunk;
    #pragma unroll
    for (int step = 1; step < TP; ++step) {
      const int peer = (p.rank + step) % TP;
      int* peer_signals = reinterpret_cast<int*>(p.signal_ptrs[peer]);
      atomicCAS_system(peer_signals + ready_offset, epoch - 1, epoch);
    }
  }
}

template <bool AllowPacking>
__device__ __forceinline__ uint4 read_payload(
    const uint4* source, std::size_t vector_index, bool pack_hidden) {
  if constexpr (AllowPacking) {
    if (pack_hidden) {
      const auto* p = reinterpret_cast<const std::uint16_t*>(source) + vector_index * 8;
      return make_uint4(
          std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 16),
          std::uint32_t(p[2]) | (std::uint32_t(p[3]) << 16),
          std::uint32_t(p[4]) | (std::uint32_t(p[5]) << 16),
          std::uint32_t(p[6]) | (std::uint32_t(p[7]) << 16));
    }
  }
  return source[vector_index];
}

// Full CTA call. Requires 16-byte-aligned destination buffers, local_rows divisible by
// 128, hidden_size divisible by eight, and one lane in [0, comm_ctas) per send
// CTA. When Threads is specified it must be the x-dimension of the block.
template <int TP, int Threads = 0, bool AllowPacking = false>
__device__ __forceinline__ void send_shard(
    const TransportParams& p, int lane, int epoch, uint4* own_inbox = nullptr) {
  static_assert(TP == 2 || TP == 4 || TP == 8);
  static_assert(Threads >= 0 && Threads <= 1024 && Threads % 32 == 0);
  static_assert(sizeof(uint4) == kBf16PerVector * sizeof(std::uint16_t));

  enter_transport_epoch<TP>(p, lane, epoch);
  constexpr int kUnroll = MP31_MEGA_SEND_UNROLL;
  constexpr int kPackets = MP31_MEGA_SEND_PACKETS;
  constexpr int kWorkers = MP31_MEGA_SEND_WORKERS;
  static_assert(kUnroll > 0 && kPackets > 0);
  static_assert(kWorkers >= 0 && kWorkers <= Threads && kWorkers % 32 == 0);
  const int thread = threadIdx.x;
  const int thread_count = kWorkers ? kWorkers : (Threads == 0 ? blockDim.x : Threads);
  const int chunks = chunk_count(p);
  const int chunk_vectors = int(kChunkRows) * p.hidden_size / kBf16PerVector;
  const std::size_t owner_offset = std::size_t(p.rank) * chunks * chunk_vectors;
  const auto* source = static_cast<const uint4*>(p.hidden);
  uint4* destinations[TP - 1];
  #pragma unroll
  for (int step = 1; step < TP; ++step) {
    const int peer = (p.rank + step) % TP;
    destinations[step - 1] = reinterpret_cast<uint4*>(p.inbox_ptrs[peer]) + owner_offset;
  }
  for (int begin = lane; begin < chunks; begin += kPackets * p.comm_ctas) {
    if (thread < thread_count) {
      #pragma unroll
      for (int part = 0; part < kPackets; ++part) {
        const int chunk = begin + part * p.comm_ctas;
        if (chunk >= chunks) continue;
        const std::size_t chunk_start = std::size_t(chunk) * chunk_vectors;
        int index = thread;
        for (; index + (kUnroll - 1) * thread_count < chunk_vectors;
             index += kUnroll * thread_count) {
          uint4 payload[kUnroll];
          #pragma unroll
          for (int j = 0; j < kUnroll; ++j) {
            const auto offset = chunk_start + index + j * thread_count;
            payload[j] = read_payload<AllowPacking>(source, offset, own_inbox != nullptr);
            if constexpr (AllowPacking) {
              if (own_inbox) own_inbox[offset] = payload[j];
            }
          }
          #pragma unroll
          for (int destination = 0; destination < TP - 1; ++destination) {
            #pragma unroll
            for (int j = 0; j < kUnroll; ++j) {
              destinations[destination][chunk_start + index + j * thread_count] = payload[j];
            }
          }
        }
        for (; index < chunk_vectors; index += thread_count) {
          const std::size_t offset = chunk_start + index;
          const uint4 payload = read_payload<AllowPacking>(source, offset, own_inbox != nullptr);
          if constexpr (AllowPacking) {
            if (own_inbox) own_inbox[offset] = payload;
          }
          #pragma unroll
          for (int destination = 0; destination < TP - 1; ++destination) {
            destinations[destination][offset] = payload;
          }
        }
      }
    }
    release_system();
    __syncthreads();
    if (thread == 0) {
      #pragma unroll
      for (int part = 0; part < kPackets; ++part) {
        const int chunk = begin + part * p.comm_ctas;
        if (chunk >= chunks) continue;
        const int ready_offset = p.comm_ctas + p.rank * chunks + chunk;
        if constexpr (AllowPacking) {
          // Aligned launches skip local staging, so the own epoch can jump.
          if (own_inbox) atomicExch_system(p.signals + ready_offset, epoch);
        }
        #pragma unroll
        for (int step = 1; step < TP; ++step) {
          const int peer = (p.rank + step) % TP;
          int* peer_signals = reinterpret_cast<int*>(p.signal_ptrs[peer]);
          atomicCAS_system(peer_signals + ready_offset, epoch - 1, epoch);
        }
      }
    }
  }
  __syncthreads();
}

}  // namespace mp31_mega
