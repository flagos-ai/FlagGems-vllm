#pragma once

#include <musa_bf16.h>

#define store_attention_tile store_attention_strip_tile
#define kEpilogueStorageBytes kStripEpilogueStorageBytes
#include "mp31_mega_epilogue.hpp"
#undef kEpilogueStorageBytes
#undef store_attention_tile

namespace mp31_mega {

inline constexpr int kPartialBytes = 2 * 256 * sizeof(float);
inline constexpr int kStripRows = MP31_MEGA_STRIP_ROWS;
inline constexpr int kEpilogueStorageBytes =
    kPartialBytes + kStripRows * 2 * kHeadDim * sizeof(BFloat16);

namespace direct_epilogue {

MUTLASS_DEVICE
BFloat16* fast_output_cache_row(EpilogueParams const& params, int64_t row,
                               int head, bool is_value) {
#if MP31_MEGA_FAST_CACHE
  if (params.cache_block_size == 128) {
    const int64_t slot = params.slots[row * params.slot_stride];
    if (slot < 0) return nullptr;
    return params.cache + (slot >> 7) * params.cache_block_stride +
        head * params.cache_head_stride + (slot & 127) * params.cache_token_stride +
        (is_value ? kHeadDim * params.cache_dim_stride : 0);
  }
#endif
  return detail::cache_row(params, row, head, is_value);
}


MUTLASS_DEVICE
bool needs_rms(EpilogueParams const& params, int packed_head) {
  const int q_columns = 2 * params.q_heads;
  return packed_head < q_columns ? (packed_head & 1) == 0
                                 : packed_head < q_columns + params.kv_heads;
}

template <int Column>
MUTLASS_DEVICE
int dim(int lane_in_row, int head_half) {
  return head_half * 128 + lane_in_row + 8 * Column;
}

template <class Accumulator>
MUTLASS_DEVICE
auto pack_projection(Accumulator const& accum) {
  auto projection = mute::make_tensor<std::uint32_t>(mute::make_shape(mute::Int<64>{}));
  mute::for_each(mute::make_seq<64>{}, [&](auto pair) {
    constexpr int i = decltype(pair)::value;
    const __mt_bfloat162_raw values = __float22bfloat162_rn(
        make_float2(float(accum(mute::Int<2 * i>{})), float(accum(mute::Int<2 * i + 1>{}))));
    projection(pair) = std::uint32_t(values.x) | (std::uint32_t(values.y) << 16);
  });
  return projection;
}

template <int Row, int Column, class Projection>
MUTLASS_DEVICE
BFloat16 projected_value(Projection const& projection) {
#ifdef MP31_MEGA_PACK_INPUT
  constexpr int bit = 16 * (Column % 2);
  auto pair = projection(mute::Int<8 * Row + Column / 2>{});
  return BFloat16::bitcast(static_cast<std::uint16_t>(pair >> bit));
#else
  return BFloat16(float(projection(mute::Int<16 * Row + Column>{})));
#endif
}

template <int Row, int Column, class Projection, class NormWeight>
MUTLASS_DEVICE
BFloat16 normalized_value(Projection const& projection, NormWeight const& norm, float scale) {
  return BFloat16((float(projected_value<Row, Column>(projection)) * scale) *
                  norm(mute::Int<Column>{}));
}

template <int Row, class Projection>
MUTLASS_DEVICE
float partial_rms(Projection const& projection) {
  float sum = 0.0f;
  mute::for_each(mute::make_seq<16>{}, [&](auto column) {
    const float value = float(projected_value<Row, decltype(column)::value>(projection));
    sum = fmaf(value, value, sum);
  });
  sum += __shfl_xor_sync(0xffffffff, sum, 4, 32);
  sum += __shfl_xor_sync(0xffffffff, sum, 2, 32);
  sum += __shfl_xor_sync(0xffffffff, sum, 1, 32);
  return sum;
}

struct RowOutput {
  BFloat16* row;
  int lane_in_row;
  int half;
  int swizzle;

  template <int Column>
  MUTLASS_DEVICE void store_pair(BFloat16 first, BFloat16 second) const {
    const int d = dim<Column>(lane_in_row, half);
    row[d ^ swizzle] = first;
    row[(d + 8) ^ swizzle] = second;
  }
};

#if MP31_MEGA_STATIC_VECTOR_FLUSH
MUTLASS_DEVICE
void flush_strip(EpilogueParams const& params, BFloat16 const* staged,
                 int mma_thread_idx, int global_row0, int packed_head, int) {
  constexpr int kConsumerThreads = 512;
  constexpr int kVectorElements = 8;
  constexpr int kRowLanes = kHeadDim / kVectorElements;
  constexpr int kRowsPerPass = kConsumerThreads / kRowLanes;
  constexpr int kPassesPerBand = kStripRows / kRowsPerPass;
  const int lane = mma_thread_idx % kConsumerThreads;
  const int row_lane = lane / kRowLanes;
  const int col = (lane % kRowLanes) * kVectorElements;
  const int q_columns = 2 * params.q_heads;
  const bool is_kv = packed_head >= q_columns;
  const bool is_value = packed_head >= q_columns + params.kv_heads;
  const int head = is_kv ? packed_head - q_columns - (is_value ? params.kv_heads : 0)
                         : packed_head / 2;
  const int heads = is_kv ? params.kv_heads : params.q_heads;
  auto* output = is_kv ? (is_value ? params.value : params.key)
                       : ((packed_head & 1) ? params.gate : params.query);
  const int64_t row_base = int64_t(global_row0) + row_lane;
  const int64_t stride = int64_t(heads) * kHeadDim;
  output += row_base * stride + head * kHeadDim + col;
  const auto* source = staged + row_lane * kHeadDim + (col ^ ((row_lane % 8) * 8));
  auto emit = [&](auto store_cache) {
    mute::for_each(mute::make_seq<2 * kPassesPerBand>{}, [&](auto step_index) {
      constexpr int step = decltype(step_index)::value;
      constexpr int band = step / kPassesPerBand;
      constexpr int row_in_band = (step % kPassesPerBand) * kRowsPerPass;
      constexpr int source_row = band * kStripRows + row_in_band;
      constexpr int output_row = band * 128 + row_in_band;
      auto* input = source + source_row * kHeadDim;
      const uint4 data = *reinterpret_cast<uint4 const*>(input);
      *reinterpret_cast<uint4*>(output + output_row * stride) = data;
      if constexpr (decltype(store_cache)::value) {
        auto* cache = fast_output_cache_row(params, row_base + output_row, head, is_value);
        if (cache && params.cache_dim_stride == 1 &&
            (reinterpret_cast<std::uintptr_t>(cache) & 15) == 0) {
          *reinterpret_cast<uint4*>(cache + col) = data;
        } else if (cache) {
          MUTLASS_PRAGMA_UNROLL
          for (int e = 0; e < kVectorElements; ++e) {
            cache[(col + e) * params.cache_dim_stride] = input[e];
          }
        }
      }
    });
  };
  if (is_kv) {
    emit(mute::true_type{});
  } else {
    emit(mute::false_type{});
  }
}
#else
MUTLASS_DEVICE
void flush_strip(EpilogueParams const& params, BFloat16 const* staged,
                 int mma_thread_idx, int global_row0, int packed_head0, int valid_rows) {
  constexpr int kThreads = 512;
  constexpr int kVectorWidth = 8;
  constexpr int kVectorsPerRow = kHeadDim / kVectorWidth;
  constexpr int kVectorsPerBand = kStripRows * kVectorsPerRow;
  const int lane = mma_thread_idx % kThreads;
  MUTLASS_PRAGMA_UNROLL
  for (int i = lane; i < 2 * kVectorsPerBand; i += kThreads) {
    const int band = i / kVectorsPerBand;
    const int row_in_strip = (i % kVectorsPerBand) / kVectorsPerRow;
    const int d = (i % kVectorsPerRow) * kVectorWidth;
    const int tile_row = band * 128 + row_in_strip;
    const int64_t row = global_row0 + tile_row;
    if (tile_row >= valid_rows || row >= params.tokens) {
      continue;
    }
    const int packed_head = packed_head0;
    const int q_columns = 2 * params.q_heads;
    const bool is_value = packed_head >= q_columns + params.kv_heads;
    const bool is_key = packed_head >= q_columns && !is_value;
    const int head = packed_head < q_columns ? packed_head / 2 :
        packed_head - q_columns - (is_value ? params.kv_heads : 0);
    BFloat16* out = packed_head < q_columns ? ((packed_head & 1) ? params.gate : params.query)
                                           : (is_value ? params.value : params.key);
    const int heads = (is_key || is_value) ? params.kv_heads : params.q_heads;
    out += (row * heads + head) * kHeadDim + d;
    const int swizzle = (row_in_strip % 8) * kVectorWidth;
    const auto* from = staged + (band * kStripRows + row_in_strip) * kHeadDim + (d ^ swizzle);
    const uint4 data = *reinterpret_cast<uint4 const*>(from);
    *reinterpret_cast<uint4*>(out) = data;
    if (is_key || is_value) {
      auto* cache = fast_output_cache_row(params, row, head, is_value);
      if (cache && params.cache_dim_stride == 1 &&
          (reinterpret_cast<std::uintptr_t>(cache) & 15) == 0) {
        *reinterpret_cast<uint4*>(cache + d) = data;
      } else if (cache) {
        MUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < kVectorWidth; ++e) {
          cache[(d + e) * params.cache_dim_stride] = from[e];
        }
      }
    }
  }
}

#endif

template <int Row, int Column, class Projection, class NormWeight>
MUTLASS_DEVICE
mute::tuple<BFloat16, BFloat16> rotary_values(
    EpilogueParams const& params, Projection const& projection, NormWeight const& norm,
    float scale, int frequency, int64_t token_row) {
  int axis = 0;
  if (frequency % 3 == 1 && frequency < 3 * params.section_y) {
    axis = 1;
  } else if (frequency % 3 == 2 && frequency < 3 * params.section_z) {
    axis = 2;
  }
  const int64_t position =
      params.positions[axis * params.pos_axis_stride + token_row * params.pos_token_stride];
  const auto* rope = params.rope + position * params.rope_row_stride;
  const float cosine = float(rope[frequency]);
  const float sine = float(rope[frequency + kRotaryPairs]);
  const float first = float(normalized_value<Row, Column>(projection, norm, scale));
  const float second = float(normalized_value<Row, Column + 4>(projection, norm, scale));
  return {BFloat16(first * cosine - second * sine), BFloat16(second * cosine + first * sine)};
}

template <int Row, class Projection, class NormWeight>
MUTLASS_DEVICE
void store_normalized_row(EpilogueParams const& params, Projection const& projection,
                          NormWeight const& norm, int64_t row, RowOutput const& target,
                          float scale) {
  const int lane_in_row = target.lane_in_row;
  const int half = target.half;
  if (half == 0) {
    mute::for_each(mute::make_seq<2>{}, [&](auto pair) {
      constexpr int c = 2 * decltype(pair)::value;
      const int frequency = dim<c>(lane_in_row, 0);
      auto [x0, y0] = rotary_values<Row, c>(params, projection, norm, scale, frequency, row);
      auto [x1, y1] = rotary_values<Row, c + 1>(
          params, projection, norm, scale, frequency + 8, row);
      target.store_pair<c>(x0, x1);
      target.store_pair<c + 4>(y0, y1);
    });
    mute::for_each(mute::make_seq<4>{}, [&](auto pair) {
      constexpr int c = 8 + 2 * decltype(pair)::value;
      target.store_pair<c>(normalized_value<Row, c>(projection, norm, scale),
                           normalized_value<Row, c + 1>(projection, norm, scale));
    });
  } else {
    mute::for_each(mute::make_seq<8>{}, [&](auto pair) {
      constexpr int c = 2 * decltype(pair)::value;
      target.store_pair<c>(normalized_value<Row, c>(projection, norm, scale),
                           normalized_value<Row, c + 1>(projection, norm, scale));
    });
  }
}

template <int Row, class Projection>
MUTLASS_DEVICE
void store_raw_row(Projection const& projection, RowOutput const& target) {
  mute::for_each(mute::make_seq<8>{}, [&](auto pair) {
    constexpr int c = 2 * decltype(pair)::value;
    target.store_pair<c>(projected_value<Row, c>(projection), projected_value<Row, c + 1>(projection));
  });
}

#if MP31_MEGA_RAW_WARP_STORE
// Each SQMMA consumer warp owns four adjacent rows and one 128-column half.
// The shared layout is private to that warp so it can leave the epilogue
// as soon as its own vector stores have issued.
template <class Projection>
MUTLASS_DEVICE
void store_raw_warp(EpilogueParams const& params, Projection const& projection,
                    int thread, int global_row0, int packed_head, bool is_value,
                    char* scratch) {
  constexpr int kGroups = MP31_MEGA_RAW_WARP_GROUPS;
  constexpr int kHalf = kHeadDim / 2;
  constexpr int kWarpRows = 4;
  constexpr int kVector = 8;
  constexpr int kStoreRows = 32 / (kHalf / kVector);
  constexpr int kWarpElements = kGroups * kWarpRows * kHalf;
  static_assert(16 * kWarpElements * sizeof(BFloat16) <= kEpilogueStorageBytes - kPartialBytes);
  static_assert(8 % kGroups == 0 && kWarpRows % kStoreRows == 0);
  const int physical_warp = (thread - 128) / 32;
  const int squad = (thread / 128) % 4;
  const int band = squad / 2;
  const int half = squad % 2;
  const int warp_lane = thread % 32;
  const int row_lane = warp_lane / 8;
  const int column_lane = warp_lane % 8;
  const int row_base = global_row0 + band * 128 + (thread % 128) / 32 * kWarpRows;
  auto* staged = reinterpret_cast<BFloat16*>(scratch + kPartialBytes)
               + physical_warp * kWarpElements;
  const auto head = is_value ? packed_head - 2 * params.q_heads - params.kv_heads
                             : packed_head / 2;
  const auto heads = is_value ? params.kv_heads : params.q_heads;
  auto* target = is_value ? params.value : params.gate;
  const int64_t out_stride = int64_t(heads) * kHeadDim;
  const int c = (warp_lane % (kHalf / kVector)) * kVector;
  const int d = half * kHalf + c;
  target += head * kHeadDim + d;
  auto emit = [&](auto cache_enabled) {
    mute::for_each(mute::make_seq<8 / kGroups>{}, [&](auto batch) {
      constexpr int start = decltype(batch)::value * kGroups;
      mute::for_each(mute::make_seq<kGroups>{}, [&](auto group) {
        constexpr int g = decltype(group)::value;
        RowOutput raw{staged + (g * kWarpRows + row_lane) * kHalf,
                      column_lane, 0, row_lane * 8};
        store_raw_row<start + g>(projection, raw);
      });
      __syncwarp();
      mute::for_each(mute::make_seq<kGroups * (kWarpRows / kStoreRows)>{}, [&](auto step) {
        constexpr int g = decltype(step)::value / (kWarpRows / kStoreRows);
        const int r = warp_lane / (kHalf / kVector)
                    + (decltype(step)::value % (kWarpRows / kStoreRows)) * kStoreRows;
        const int64_t out_row = int64_t(row_base) + (start + g) * 16 + r;
        auto* input = staged + (g * kWarpRows + r) * kHalf + (c ^ (r * 8));
        const uint4 data = *reinterpret_cast<uint4 const*>(input);
        *reinterpret_cast<uint4*>(target + out_row * out_stride) = data;
        if constexpr (decltype(cache_enabled)::value) {
          auto* cache = fast_output_cache_row(params, out_row, head, true);
          if (cache && params.cache_dim_stride == 1 &&
              (reinterpret_cast<std::uintptr_t>(cache) & 15) == 0) {
            *reinterpret_cast<uint4*>(cache + d) = data;
          } else if (cache) {
            MUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < kVector; ++e) {
              cache[(d + e) * params.cache_dim_stride] = input[e];
            }
          }
        }
      });
      // The next tile may reuse this warp's storage immediately.
      __syncwarp();
    });
  };
  if (is_value) {
    emit(mute::true_type{});
  } else {
    emit(mute::false_type{});
  }
}
#endif

template <class Projection>
MUTLASS_DEVICE
void store_m256n256(EpilogueParams const& params, Projection const& projection,
                    int mma_thread_idx, int global_row0, int packed_head0,
                    char* scratch, unsigned epilogue_barrier, int valid_rows) {
  const int squad = (mma_thread_idx / 128) % 4;
  const int band = squad / 2;
  const int half = squad % 2;
  const int lane_in_row = mma_thread_idx % 8;
  const int row_in_strip = band * 128 + (mma_thread_idx % 128) / 8;
  const int packed_head = packed_head0;
  const int q_columns = 2 * params.q_heads;
  const bool is_value = packed_head >= q_columns + params.kv_heads;
  const bool is_key = packed_head >= q_columns && !is_value;
  const bool normalize = needs_rms(params, packed_head);
#if MP31_MEGA_RAW_WARP_STORE
  if (!normalize) {
    store_raw_warp(params, projection, mma_thread_idx, global_row0, packed_head, is_value, scratch);
    return;
  }
#endif
#ifdef MP31_MEGA_STAGE_NORM_ONLY
  if (!normalize) {
    const int head = is_value ? packed_head - q_columns - params.kv_heads : packed_head / 2;
    auto* out = is_value ? params.value : params.gate;
    const int heads = is_value ? params.kv_heads : params.q_heads;
    mute::for_each(mute::make_seq<8>{}, [&](auto row_group) {
      constexpr int g = decltype(row_group)::value;
      const int local_row = row_in_strip + 16 * g;
      const int64_t row = int64_t(global_row0) + local_row;
      if (local_row < valid_rows && row < params.tokens) {
        auto* target = out + (row * heads + head) * kHeadDim;
        auto* cache = is_value ? fast_output_cache_row(params, row, head, true) : nullptr;
        mute::for_each(mute::make_seq<16>{}, [&](auto column) {
          constexpr int c = decltype(column)::value;
          const int d = dim<c>(lane_in_row, half);
          const auto value = projected_value<g, c>(projection);
          target[d] = value;
          if (cache) {
            cache[d * params.cache_dim_stride] = value;
          }
        });
      }
    });
    return;
  }
#endif
  float* partial = reinterpret_cast<float*>(scratch);
  mutlass::arch::AsyncBarrier ready(epilogue_barrier);

  if (normalize) {
    mute::for_each(mute::make_seq<8>{}, [&](auto row_group) {
      constexpr int g = decltype(row_group)::value;
      const float sum = partial_rms<g>(projection);
      if (lane_in_row == 0) {
        partial[half * 256 + row_in_strip + 16 * g] = sum;
      }
    });
  }
  if (normalize) {
    ready.sync();
  }
  const BFloat16* weights = is_key ? params.k_norm : params.q_norm;
  auto norm = [&](auto column) {
    return float(weights[dim<decltype(column)::value>(lane_in_row, half)]) + 1.0f;
  };
  auto* staged = reinterpret_cast<BFloat16*>(scratch + kPartialBytes);
  mute::for_each(mute::make_seq<128 / kStripRows>{}, [&](auto strip_index) {
    constexpr int strip = decltype(strip_index)::value;
    mute::for_each(mute::make_seq<kStripRows / 16>{}, [&](auto group_in_strip) {
      constexpr int g = decltype(group_in_strip)::value + strip * (kStripRows / 16);
      const int local_row = row_in_strip + 16 * g;
      const int64_t row = int64_t(global_row0) + local_row;
      if (MP31_MEGA_STATIC_VECTOR_FLUSH || (local_row < valid_rows && row < params.tokens)) {
        const int staged_row = local_row % kStripRows;
        RowOutput target{
            staged + (band * kStripRows + staged_row) * kHeadDim,
            lane_in_row, half, (staged_row % 8) * 8};
        if (normalize) {
          const float sum = partial[local_row] + partial[256 + local_row];
          const float mean = sum / kHeadDim + params.eps;
          const float initial_scale = rsqrtf(mean);
          // Refine before converting the normalized projection back to BF16.
          const float residual = fmaf(-(mean * initial_scale), initial_scale, 1.0f);
          const float refined_scale = fmaf(0.5f * initial_scale, residual, initial_scale);
          // Preserve the device rsqrt behavior for zero, subnormal, and non-finite means.
          constexpr float min_normal = 0x1.0p-126f;
          const float scale = mean >= min_normal && isfinite(mean) ? refined_scale : initial_scale;
          store_normalized_row<g>(params, projection, norm, row, target, scale);
        } else {
          store_raw_row<g>(projection, target);
        }
      }
    });
    // All the BF16 values are ready before vector stores read this strip.
    ready.sync();
    flush_strip(params, staged, mma_thread_idx, global_row0 + strip * kStripRows,
                packed_head0, valid_rows - strip * kStripRows);
    ready.sync();
  });
}

}  // namespace direct_epilogue

template <int TileM, int TileN = kHeadDim, class Accumulator, class TiledMma>
MUTLASS_DEVICE
void store_attention_tile(EpilogueParams const& params, Accumulator const& accum,
                          TiledMma, int mma_thread_idx, int global_row0, int packed_head,
                          char* scratch, unsigned epilogue_barrier, int valid_rows = TileM) {
  static_assert(TileM == 256 && TileN == 256);
  static_assert(mute::size(TiledMma{}) == 512);
  MUTE_STATIC_ASSERT_V(mute::size(accum) == mute::Int<128>{});
#ifdef MP31_MEGA_PACK_INPUT
  const auto projection = direct_epilogue::pack_projection(accum);
#else
  auto const& projection = accum;
#endif
  direct_epilogue::store_m256n256(params, projection, mma_thread_idx, global_row0, packed_head,
                                scratch, epilogue_barrier, valid_rows);
}

}  // namespace mp31_mega
