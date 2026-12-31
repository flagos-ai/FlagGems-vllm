// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// Ranked MLIR memref descriptor. T carries the CCE address space.
template <typename T, int Rank> struct memref_t {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[Rank];
  int64_t strides[Rank];
};

namespace {

template <typename T>
[aicore] __attribute__((always_inline)) void invalidate(__gm__ T *ptr) {
  // DCCI maintains one cache line. Volatile scalar polls read it anew;
  // pipeline drains and MTE events order the payload before publication.
  // Same A2 instruction used by AscendC DataCacheCleanAndInvalid, without
  // kernel_operator.h's g_tilingKey global (plain/mix bitcode collision).
  dcci(reinterpret_cast<__gm__ uint64_t *>(ptr),
       cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
}

[aicore] __attribute__((always_inline)) int64_t await_epoch(
    __gm__ int64_t *flag, int64_t expected) {
  // A fixed spin count is not a distributed deadline: another rank may still
  // be loading its first kernel. External execution guards own wall timeouts.
  while (true) {
    invalidate(flag);
    const int64_t observed = *reinterpret_cast<volatile __gm__ int64_t *>(flag);
    if (observed == expected) return observed;
  }
}

// Both cores consume the same published queue entry and status layout.
[aicore] __attribute__((always_inline)) void acquire_task(
    memref_t<__gm__ int64_t, 1> *states, int64_t epoch, int32_t job,
    memref_t<__gm__ int64_t, 1> *control) {
  pipe_barrier(PIPE_ALL);
  auto flag = states->aligned + states->offset + job * 16;
  await_epoch(flag, epoch);
  auto out = control->aligned + control->offset;
  out[0] = flag[5] ? -1 : flag[2];
  out[1] = flag[1];
  out[2] = flag[3];
  out[3] = flag[4];
  invalidate(out);
  pipe_barrier(PIPE_ALL);
}

}  // namespace
