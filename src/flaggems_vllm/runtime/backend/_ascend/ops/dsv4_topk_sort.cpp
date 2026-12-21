# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
// Ascend c220 diagnostic: independently vary index reuse and proposal extraction.
#define sort_base_impl dsv4_unused_sort_base_impl
#include "sort_base.h"
#undef sort_base_impl
#include "sort_common.h"

extern "C" __aiv__ __attribute__((always_inline)) void
_mlir_ciface_dsv4_prefix_ids(memref_t<__ubuf__ float, 1>* scores,
                         memref_t<__ubuf__ float, 1>* scratch,
                         memref_t<__ubuf__ int32_t, 1>* block_ids,
                         int64_t reuse, int64_t direct,
                         memref_t<__ubuf__ int32_t, 1>* output) {
    constexpr int64_t k = 6;
    const int64_t n = scores->sizes[0];
    auto* base = scratch->aligned;
    const int64_t off = scratch->offset;
    memref_t<__ubuf__ float, 1> a{base, scratch->allocated, off, {2 * n}, {1}};
    memref_t<__ubuf__ float, 1> b{base, scratch->allocated, off + 2 * n, {2 * n}, {1}};
    memref_t<__ubuf__ int32_t, 1> indexStorage{
        reinterpret_cast<__ubuf__ int32_t*>(base),
        reinterpret_cast<__ubuf__ int32_t*>(scratch->allocated),
        off + 2 * n, {n}, {1}};
    if (!reuse) {
        prepare_src_index(&indexStorage, n, n, 0);
    }
    INTRINSIC(pipe_barrier, PIPE_V);
    block_sort(scores, reuse ? block_ids : &indexStorage, &a, n, n);
    INTRINSIC(pipe_barrier, PIPE_V);
    int64_t rounds = 0;
    // Each sorted list can contribute at most six entries to global Top-6.
    // Keep regions aligned even though each list contributes six proposals.
    auto* source = a.aligned + a.offset;
    auto* stage = b.aligned + b.offset;
    const int64_t groups = n / 128;
    constexpr uint64_t lengths = 6 | (6ULL << 16) | (6ULL << 32) | (6ULL << 48);
    for (int64_t chunk = 0; chunk < groups; ++chunk) {
        auto* start = source + chunk * 256;
        __ubuf__ float* lists[4] = {start, start + 64, start + 128, start + 192};
        INTRINSIC(vmrgsort4, stage + chunk * 64, lists, lengths,
                  WAY4_CONFIG_MODE | 1);
    }
    INTRINSIC(pipe_barrier, PIPE_V);
    if (groups == 2) {
        __ubuf__ float* lists[2] = {stage, stage + 64};
        INTRINSIC(vmrgsort4, source, lists, lengths & 0xffffffffULL,
                  WAY2_CONFIG_MODE | 1);
    } else {
        __ubuf__ float* lists[3] = {stage, stage + 64, stage + 128};
        INTRINSIC(vmrgsort4, source, lists, lengths & 0xffffffffffffULL,
                  WAY3_CONFIG_MODE | 1);
    }
    INTRINSIC(pipe_barrier, PIPE_V);
    auto top = (rounds % 2) ? b : a;
    top.sizes[0] = 2 * k;
    auto dst = *output;
    dst.sizes[0] = k;
    if (direct) {
        memref_t<__ubuf__ int32_t, 1> packed;
        view_as<float, int32_t, 1>(&top, &packed);
        INTRINSIC_NO_ARGS(set_mask_count);
        INTRINSIC(set_vector_mask, 0, k);
        vreducev2_1d_with_pattern_mode<int32_t, PatternMode::INDEX_1_FROM_2_ELEMENTS>(&packed, &dst);
        INTRINSIC_NO_ARGS(set_mask_norm);
    } else {
        auto copied = (rounds % 2) ? a : b;
        copied.sizes[0] = 2 * k;
        copy_ubuf_to_ubuf_1d_core(&top, &copied);
        INTRINSIC(pipe_barrier, PIPE_V);
        auto discarded = copied;
        discarded.offset += 16;
        discarded.sizes[0] = k;
        unpack_proposals(&copied, &discarded, &dst, k);
    }
}
