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
