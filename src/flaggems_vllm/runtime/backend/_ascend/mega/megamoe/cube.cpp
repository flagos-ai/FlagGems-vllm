// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include "memref.h"

extern "C" [aicore] __attribute__((always_inline)) void
_mlir_ciface_moe_cube_read_epoch(memref_t<__gm__ int64_t, 1> *epoch,
                                memref_t<__gm__ int64_t, 1> *control) {
  // DCCI handles cache visibility; pipeline barriers order the scalar handoff.
  pipe_barrier(PIPE_ALL);
  auto src = epoch->aligned + epoch->offset;
  auto dst = control->aligned + control->offset;
  invalidate(src);
  *reinterpret_cast<volatile __gm__ int64_t *>(dst) =
      *reinterpret_cast<volatile __gm__ int64_t *>(src);
  invalidate(dst);
  pipe_barrier(PIPE_ALL);
}

extern "C" [aicore] __attribute__((always_inline)) void _mlir_ciface_ready_wait_cube(
    memref_t<__gm__ int64_t, 1> *flag, int64_t epoch) {
  pipe_barrier(PIPE_ALL);
  await_epoch(flag->aligned + flag->offset, epoch);
  pipe_barrier(PIPE_ALL);
}

extern "C" [aicore] __attribute__((always_inline)) void _mlir_ciface_queue_acquire_cube(
    memref_t<__gm__ int64_t, 1> *states, int64_t epoch, int32_t job,
    memref_t<__gm__ int64_t, 1> *control) {
  acquire_task(states, epoch, job, control);
}
