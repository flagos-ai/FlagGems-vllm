#pragma once

#include <cstdint>

#include "mute/tensor.hpp"
#include "mutlass/arch/barrier.hpp"
#include "mutlass/bfloat16.h"

namespace mp31_mega {

using BFloat16 = mutlass::bfloat16_t;
inline constexpr int kHeadDim = 256;
inline constexpr int kRotaryPairs = 32;
inline constexpr int kRowStrip = 128;
inline constexpr int kEpilogueStorageBytes =
    kRowStrip * kHeadDim * sizeof(BFloat16);

struct EpilogueParams {
  int64_t const* positions;
  int64_t const* slots;
  BFloat16 const* q_norm;
  BFloat16 const* k_norm;
  BFloat16 const* rope;
  BFloat16* cache;
  BFloat16* query;
  BFloat16* key;
  BFloat16* value;
  BFloat16* gate;
  int64_t pos_axis_stride;
  int64_t pos_token_stride;
  int64_t rope_row_stride;
  int64_t slot_stride;
  int64_t cache_block_stride;
  int64_t cache_head_stride;
  int64_t cache_token_stride;
  int64_t cache_dim_stride;
  int tokens;
  int q_heads;
  int kv_heads;
  int cache_block_size;
  int section_y;
  int section_z;
  float eps;
};

namespace detail {

MUTLASS_DEVICE
BFloat16* cache_row(EpilogueParams const& p, int64_t row, int head,
                    bool is_value) {
  int64_t slot = p.slots[row * p.slot_stride];
  if (slot < 0) {
    return nullptr;
  }
  auto offset = (slot / p.cache_block_size) * p.cache_block_stride +
                head * p.cache_head_stride +
                (slot % p.cache_block_size) * p.cache_token_stride;
  if (is_value) {
    offset += kHeadDim * p.cache_dim_stride;
  }
  return p.cache + offset;
}

MUTLASS_DEVICE
void norm_and_rope_row(EpilogueParams const& p, BFloat16 const* strip_row,
                       int64_t row, int head, bool is_key, int lane) {
  constexpr int kWarpSize = mutlass::NumThreadsPerWarp;
  constexpr int kValuesPerLane = kHeadDim / kWarpSize;

  float values[kValuesPerLane];
  float sum = 0.0f;
  MUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kValuesPerLane; ++i) {
    float x = float(strip_row[lane + i * kWarpSize]);
    values[i] = x;
    sum = fmaf(x, x, sum);
  }
  MUTLASS_PRAGMA_UNROLL
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    sum += __shfl_xor_sync(0xffffffff, sum, offset, kWarpSize);
  }
  float scale = rsqrtf(sum / kHeadDim + p.eps);

  BFloat16 const* weight = is_key ? p.k_norm : p.q_norm;
  BFloat16 normalized[kValuesPerLane];
  MUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kValuesPerLane; ++i) {
    int dim = lane + i * kWarpSize;
    normalized[i] = BFloat16((values[i] * scale) * (float(weight[dim]) + 1.0f));
  }

  static_assert(kWarpSize == kRotaryPairs);
  int axis = 0;
  if (lane % 3 == 1 && lane < 3 * p.section_y) {
    axis = 1;
  } else if (lane % 3 == 2 && lane < 3 * p.section_z) {
    axis = 2;
  }
  int64_t position =
      p.positions[axis * p.pos_axis_stride + row * p.pos_token_stride];
  BFloat16 const* rope = p.rope + position * p.rope_row_stride;
  float cos = float(rope[lane]);
  float sin = float(rope[lane + kRotaryPairs]);
  float first = float(normalized[0]);
  float second = float(normalized[1]);
  normalized[0] = BFloat16(first * cos - second * sin);
  normalized[1] = BFloat16(second * cos + first * sin);

  BFloat16* target = (is_key ? p.key : p.query) +
                     (row * (is_key ? p.kv_heads : p.q_heads) + head) * kHeadDim;
  BFloat16* kv = is_key ? cache_row(p, row, head, false) : nullptr;
  MUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kValuesPerLane; ++i) {
    int dim = lane + i * kWarpSize;
    target[dim] = normalized[i];
    if (kv != nullptr) {
      kv[dim * p.cache_dim_stride] = normalized[i];
    }
  }
}

template <int TileM, int TileN, int ConsumerWarps, class Accumulator,
          class Coordinates>
MUTLASS_DEVICE
void store_attention_head(EpilogueParams const& p, Accumulator const& accum,
                          Coordinates const& coords, int mma_thread_idx,
                          int global_row0, int packed_head, int column_base,
                          char* epilogue_smem, unsigned epilogue_barrier,
                          int valid_rows) {
  using namespace mute;
  constexpr int kProducerThreads = mutlass::NumThreadsPerWarpSquad;
  constexpr int kWarpSize = mutlass::NumThreadsPerWarp;

  int q_columns = 2 * p.q_heads;
  bool is_gate = packed_head < q_columns && (packed_head & 1);
  bool is_value = packed_head >= q_columns + p.kv_heads;
  int head = packed_head < q_columns
                 ? packed_head / 2
                 : packed_head - q_columns - (is_value ? p.kv_heads : 0);

  if (is_gate || is_value) {
    BFloat16* target = is_gate ? p.gate : p.value;
    int heads = is_gate ? p.q_heads : p.kv_heads;
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(accum); ++i) {
      int local_row = get<0>(coords(i));
      int dim = get<1>(coords(i)) - column_base;
      if constexpr (TileN > kHeadDim) {
        if (unsigned(dim) >= kHeadDim) {
          continue;
        }
      }
      int64_t row = int64_t(global_row0) + local_row;
      if (local_row < valid_rows && row < p.tokens) {
        BFloat16 result{float(accum(i))};
        target[(row * heads + head) * kHeadDim + dim] = result;
        if (is_value) {
          if (BFloat16* kv = cache_row(p, row, head, true)) {
            kv[dim * p.cache_dim_stride] = result;
          }
        }
      }
    }
    return;
  }

  bool is_key = packed_head >= q_columns;
  int worker = mma_thread_idx - kProducerThreads;
  int warp = worker / kWarpSize;
  int lane = worker % kWarpSize;
  auto* strip = reinterpret_cast<BFloat16*>(epilogue_smem);
  mutlass::arch::AsyncBarrier ready(epilogue_barrier);

  MUTLASS_PRAGMA_UNROLL
  for (int row_base = 0; row_base < TileM; row_base += kRowStrip) {
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(accum); ++i) {
      int dim = get<1>(coords(i)) - column_base;
      if constexpr (TileN > kHeadDim) {
        if (unsigned(dim) >= kHeadDim) {
          continue;
        }
      }
      int strip_row = get<0>(coords(i)) - row_base;
      if (unsigned(strip_row) < kRowStrip) {
        strip[strip_row * kHeadDim + dim] = BFloat16(float(accum(i)));
      }
    }
    ready.sync();

    for (int strip_row = warp; strip_row < kRowStrip; strip_row += ConsumerWarps) {
      int local_row = row_base + strip_row;
      int64_t row = int64_t(global_row0) + local_row;
      if (local_row < valid_rows && row < p.tokens) {
        norm_and_rope_row(p, strip + strip_row * kHeadDim, row, head,
                        is_key, lane);
      }
    }
    ready.sync();
  }
}

} // namespace detail

// Uses the same thread index as CollectiveMma::mma, including the producer
// squad prefix. All consumer warps enter one tile together. epilogue_barrier
// is the logical (zero-based) ID passed to AsyncBarrier's constructor. The
// launcher initializes it once with size(tiled_mma) / 32 arrivals.
// packed_head is the first valid packed head in the accumulator tile.
template <int TileM, int TileN = kHeadDim, class Accumulator, class TiledMma>
MUTLASS_DEVICE
void store_attention_tile(EpilogueParams const& p, Accumulator const& accum,
                          TiledMma tiled_mma, int mma_thread_idx,
                          int global_row0, int packed_head, char* epilogue_smem,
                          unsigned epilogue_barrier, int valid_rows = TileM) {
  using namespace mute;
  static_assert(TileM == 128 || TileM == 256);
  static_assert(TileN == kHeadDim || TileN == 2 * kHeadDim);
  constexpr int kConsumerWarps = size(TiledMma{}) / mutlass::NumThreadsPerWarp;
  static_assert(kConsumerWarps > 0);

  auto identity = make_identity_tensor(Shape<Int<TileM>, Int<TileN>>{});
  auto coords = tiled_mma.get_thread_slice(mma_thread_idx).partition_C(identity);
  MUTE_STATIC_ASSERT_V(size(coords) == size(accum));

  MUTLASS_PRAGMA_UNROLL
  for (int head = 0; head < TileN / kHeadDim; ++head) {
    detail::store_attention_head<TileM, TileN, kConsumerWarps>(
        p, accum, coords, mma_thread_idx, global_row0, packed_head + head,
        head * kHeadDim, epilogue_smem, epilogue_barrier, valid_rows);
  }
}

} // namespace mp31_mega
