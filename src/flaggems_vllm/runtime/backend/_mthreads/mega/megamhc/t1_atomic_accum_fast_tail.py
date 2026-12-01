# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Small-batch atomic-accumulator MegaMHC with a warp-parallel fast tail.

Formal profile: ``H=4096, R=4, P=24`` with Normal BF16 MHC semantics.
The default T=1 producer topology matches the vLLM kernel: 96 CTAs arranged
as eight hidden splits by twelve two-head tiles.  Each CTA atomically adds its
FP32 projection partials into 24 caller-owned accumulators per token; tile zero
also adds its squared-norm partial.  A per-token ticket selects the last CTA,
which completes routing, collapse, and weighted RMSNorm in the same launch.

Unlike the workspace candidates, this path does not execute a system fence.
The CTA barrier before the ticket guarantees that every contributing atomic
has completed before the last ticket can be observed.  The owner resets the
accumulators and arrival ticket before return, so one context may be replayed
serially without a counter-overflow horizon.  Separate in-flight streams must
use separate contexts.

FP32 atomic addition orders the eight split partials by runtime arrival rather
than split id.  Results can therefore differ from the fixed-order baseline by
ordinary FP32 reassociation error; correctness must be checked with the
operator's declared tolerance, including repeated replays.

The final owner uses warp-parallel routing/Sinkhorn and the production-style
128-thread weighted-RMSNorm reduction.  The public T=1 entry uses the fixed
eight-split, two-head specialization.  Other token and geometry settings
are available to the benchmark.
"""

from functools import lru_cache

import tilelang
import tilelang.language as T
from vllm_musa.deepseek_v4_jit.kernel_common import (
    _patch_tilelang_musa_wrapper,
    _tilelang_musa_pass_configs,
)

HIDDEN_SIZE = 4096
HC_MULT = 4
HC_MULT3 = 24
THREADS = 256
WARPS = THREADS // 32
SPLITS = 8
SPLIT_HIDDEN = HIDDEN_SIZE // SPLITS
HEADS_PER_CTA = 2
HEAD_TILES = HC_MULT3 // HEADS_PER_CTA
CTAS_PER_CALL = SPLITS * HEAD_TILES


_patch_tilelang_musa_wrapper()


@lru_cache(maxsize=None)
def atomic_accum_fast_tail_t1_kernel(sinkhorn_repeat: int = 20):
    """Return the fixed T=1 atomic-accumulator MegaMHC kernel."""
    return atomic_accum_fast_tail_kernel(
        1, sinkhorn_repeat, splits=SPLITS, heads_per_cta=HEADS_PER_CTA
    )


@lru_cache(maxsize=None)
def atomic_accum_fast_tail_kernel(
    tokens: int,
    sinkhorn_repeat: int = 20,
    *,
    splits: int,
    heads_per_cta: int,
):
    """Return a single-launch kernel with independent per-token scratch."""
    if tokens <= 0:
        raise ValueError("tokens must be positive")
    if sinkhorn_repeat <= 0:
        raise ValueError("sinkhorn_repeat must be positive")
    if splits <= 0 or HIDDEN_SIZE % (splits * THREADS):
        raise ValueError("each split must contain a whole block of hidden values")
    if heads_per_cta <= 0 or HC_MULT3 % heads_per_cta:
        raise ValueError("heads_per_cta must evenly divide the projection heads")
    split_hidden = HIDDEN_SIZE // splits
    head_tiles = HC_MULT3 // heads_per_cta
    ctas_per_token = splits * head_tiles

    @tilelang.jit(
        target="musa",
        pass_configs=_tilelang_musa_pass_configs(tilelang),
    )
    def _atomic_accum_fast_tail_kernel():
        @T.prim_func
        def _kernel(
            x: T.Tensor((tokens, HIDDEN_SIZE), T.bfloat16),
            residual: T.Tensor((tokens, HC_MULT, HIDDEN_SIZE), T.bfloat16),
            post_layer_mix: T.Tensor((tokens, HC_MULT, 1), T.float32),
            comb_res_mix: T.Tensor((tokens, HC_MULT, HC_MULT), T.float32),
            fn: T.Tensor((HC_MULT3, HC_MULT, HIDDEN_SIZE), T.float32),
            hc_scale: T.Tensor((3,), T.float32),
            hc_base: T.Tensor((HC_MULT3,), T.float32),
            norm_weight: T.Tensor((HIDDEN_SIZE,), T.bfloat16),
            projection_accum_global: T.Tensor((tokens * HC_MULT3,), T.float32),
            sqrsum_accum_global: T.Tensor((tokens,), T.float32),
            arrival_counter: T.Tensor((tokens,), T.int32),
            residual_out: T.Tensor((tokens, HC_MULT, HIDDEN_SIZE), T.bfloat16),
            post_mix_out: T.Tensor((tokens, HC_MULT, 1), T.float32),
            comb_mix_out: T.Tensor((tokens, HC_MULT, HC_MULT), T.float32),
            y_out: T.Tensor((tokens, HIDDEN_SIZE), T.bfloat16),
            rms_eps: T.float32,
            hc_pre_eps: T.float32,
            hc_sinkhorn_eps: T.float32,
            hc_post_mult_value: T.float32,
            norm_eps: T.float32,
        ):
            with T.Kernel(
                splits,
                tokens * head_tiles,
                threads=THREADS,
            ) as (split_id, token_tile):
                # Adjacent token groups consume the same projection weights.
                token_id = token_tile % tokens
                out_tile = token_tile // tokens
                projection_base = token_id * HC_MULT3
                tx = T.get_thread_binding()
                warp_id = tx // 32
                lane_id = tx % 32

                post_shared = T.alloc_shared((HC_MULT,), T.float32)
                comb_shared = T.alloc_shared((HC_MULT, HC_MULT), T.float32)
                warp_partial = T.alloc_shared((WARPS, heads_per_cta + 1), T.float32)
                norm_reduce_shared = T.alloc_shared((THREADS,), T.float32)
                mixes_shared = T.alloc_shared((HC_MULT3,), T.float32)
                pre_shared = T.alloc_shared((HC_MULT,), T.float32)
                scalar_shared = T.alloc_shared((2,), T.float32)
                owner_shared = T.alloc_shared((1,), T.int32)

                new_residual = T.alloc_local((HC_MULT,), T.float32)
                new_residual_bf16 = T.alloc_local((HC_MULT,), T.bfloat16)
                projection_partial = T.alloc_local((heads_per_cta,), T.float32)
                sqrsum = T.alloc_local((1,), T.float32)
                reduced = T.alloc_local((1,), T.float32)
                final_projection = T.alloc_local((1,), T.float32)
                final_sqrsum = T.alloc_local((1,), T.float32)
                layer = T.alloc_local((1,), T.float32)
                layer_sqrsum = T.alloc_local((1,), T.float32)
                rsqrt_estimate = T.alloc_local((1,), T.float32)
                ticket = T.alloc_local((1,), T.int32)

                if tx < HC_MULT:
                    post_shared[tx] = post_layer_mix[token_id, tx, 0]
                if tx < HC_MULT * HC_MULT:
                    source = tx // HC_MULT
                    target = tx % HC_MULT
                    comb_shared[source, target] = comb_res_mix[token_id, source, target]
                T.sync_threads()

                for out_idx in T.unroll(heads_per_cta):
                    projection_partial[out_idx] = 0.0
                sqrsum[0] = 0.0

                for hidden_iter in T.serial(split_hidden // THREADS):
                    hidden_idx = split_id * split_hidden + hidden_iter * THREADS + tx
                    x_value = T.cast(x[token_id, hidden_idx], T.float32)
                    for target in T.unroll(HC_MULT):
                        new_residual[target] = post_shared[target] * x_value
                        for source in T.unroll(HC_MULT):
                            new_residual[target] += comb_shared[
                                source, target
                            ] * T.cast(
                                residual[token_id, source, hidden_idx],
                                T.float32,
                            )
                        new_residual_bf16[target] = T.cast(
                            new_residual[target], T.bfloat16
                        )
                        if out_tile == 0:
                            residual_out[token_id, target, hidden_idx] = (
                                new_residual_bf16[target]
                            )
                            rounded = T.cast(new_residual_bf16[target], T.float32)
                            sqrsum[0] += rounded * rounded

                    for out_idx in T.unroll(heads_per_cta):
                        output_index = out_tile * heads_per_cta + out_idx
                        for source in T.unroll(HC_MULT):
                            projection_partial[out_idx] += fn[
                                output_index, source, hidden_idx
                            ] * T.cast(new_residual_bf16[source], T.float32)

                for out_idx in T.unroll(heads_per_cta):
                    projection_partial[out_idx] = T.warp_reduce_sum(
                        projection_partial[out_idx]
                    )
                if out_tile == 0:
                    sqrsum[0] = T.warp_reduce_sum(sqrsum[0])

                if lane_id == 0:
                    for out_idx in T.unroll(heads_per_cta):
                        warp_partial[warp_id, out_idx] = projection_partial[out_idx]
                    if out_tile == 0:
                        warp_partial[warp_id, heads_per_cta] = sqrsum[0]
                T.sync_threads()

                if warp_id == 0 and lane_id < heads_per_cta:
                    reduced[0] = 0.0
                    for source_warp in T.unroll(WARPS):
                        reduced[0] += warp_partial[source_warp, lane_id]
                    T.atomic_add(
                        projection_accum_global[
                            projection_base + out_tile * heads_per_cta + lane_id
                        ],
                        reduced[0],
                    )
                if out_tile == 0 and tx == 0:
                    reduced[0] = 0.0
                    for source_warp in T.unroll(WARPS):
                        reduced[0] += warp_partial[source_warp, heads_per_cta]
                    T.atomic_add(sqrsum_accum_global[token_id], reduced[0])

                # Ensure every lane's accumulator atomic has completed before
                # thread zero publishes this CTA's arrival ticket.
                T.sync_threads()
                if tx == 0:
                    ticket[0] = T.atomic_add(
                        arrival_counter[token_id],
                        T.cast(1, T.int32),
                        return_prev=True,
                    )
                    owner_shared[0] = T.cast(
                        ticket[0] % ctas_per_token == ctas_per_token - 1,
                        T.int32,
                    )
                T.sync_threads()

                if owner_shared[0] != 0:
                    if warp_id == 0 and lane_id < HC_MULT3:
                        final_projection[0] = projection_accum_global[
                            projection_base + lane_id
                        ]
                        mixes_shared[lane_id] = final_projection[0]
                    if tx == HC_MULT3:
                        final_sqrsum[0] = sqrsum_accum_global[token_id]
                        scalar_shared[0] = final_sqrsum[0]
                    T.sync_threads()

                    # Match the production big-fuse tail: the first warp
                    # distributes the four pre/post heads and 4x4 Sinkhorn
                    # matrix across lanes instead of serializing all work on
                    # thread zero.
                    if tx < 32:
                        rms = T.alloc_fragment((1,), T.float32)
                        cm = T.alloc_fragment((HC_MULT, HC_MULT), T.float32)
                        row_sum = T.alloc_fragment((HC_MULT,), T.float32)
                        col_sum = T.alloc_fragment((HC_MULT,), T.float32)
                        row_max = T.alloc_fragment((HC_MULT,), T.float32)
                        rms[0] = T.rsqrt(
                            scalar_shared[0] / float(HC_MULT * HIDDEN_SIZE) + rms_eps
                        )

                        for index in T.Parallel(HC_MULT):
                            pre_shared[index] = (
                                T.sigmoid(
                                    mixes_shared[index] * rms[0] * hc_scale[0]
                                    + hc_base[index]
                                )
                                + hc_pre_eps
                            )
                            post_mix_out[token_id, index, 0] = (
                                T.sigmoid(
                                    mixes_shared[index + HC_MULT] * rms[0] * hc_scale[1]
                                    + hc_base[index + HC_MULT]
                                )
                                * hc_post_mult_value
                            )

                        for row, col in T.Parallel(HC_MULT, HC_MULT):
                            offset = HC_MULT * 2 + row * HC_MULT + col
                            cm[row, col] = (
                                mixes_shared[offset] * rms[0] * hc_scale[2]
                                + hc_base[offset]
                            )

                        T.reduce_max(cm, row_max, dim=1)
                        for row, col in T.Parallel(HC_MULT, HC_MULT):
                            cm[row, col] = T.exp(cm[row, col] - row_max[row])
                        T.reduce_sum(cm, row_sum, dim=1)
                        for row, col in T.Parallel(HC_MULT, HC_MULT):
                            cm[row, col] = cm[row, col] / row_sum[row] + hc_sinkhorn_eps

                        T.reduce_sum(cm, col_sum, dim=0)
                        for row, col in T.Parallel(HC_MULT, HC_MULT):
                            cm[row, col] = cm[row, col] / (
                                col_sum[col] + hc_sinkhorn_eps
                            )

                        for _ in T.serial(sinkhorn_repeat - 1):
                            T.reduce_sum(cm, row_sum, dim=1)
                            for row, col in T.Parallel(HC_MULT, HC_MULT):
                                cm[row, col] = cm[row, col] / (
                                    row_sum[row] + hc_sinkhorn_eps
                                )
                            T.reduce_sum(cm, col_sum, dim=0)
                            for row, col in T.Parallel(HC_MULT, HC_MULT):
                                cm[row, col] = cm[row, col] / (
                                    col_sum[col] + hc_sinkhorn_eps
                                )

                        for row, col in T.Parallel(HC_MULT, HC_MULT):
                            comb_mix_out[token_id, row, col] = cm[row, col]
                    T.sync_threads()

                    # Collapse preserves the explicit BF16 boundary used by
                    # the decomposed path.
                    for hidden_iter in T.serial(HIDDEN_SIZE // THREADS):
                        hidden_idx = hidden_iter * THREADS + tx
                        layer[0] = 0.0
                        for source in T.unroll(HC_MULT):
                            layer[0] += pre_shared[source] * T.cast(
                                residual_out[token_id, source, hidden_idx],
                                T.float32,
                            )
                        layer_bf16 = T.cast(layer[0], T.bfloat16)
                        y_out[token_id, hidden_idx] = layer_bf16
                    T.sync_threads()

                    # Reuse the production weighted-RMSNorm access pattern:
                    # 128 threads, eight contiguous BF16 values per chunk,
                    # followed by a shared/warp tree reduction.
                    layer_sqrsum[0] = 0.0
                    if tx < 128:
                        for chunk in T.serial(4):
                            base = chunk * 1024 + tx * 8
                            for elem in T.serial(8):
                                value = T.cast(y_out[token_id, base + elem], T.float32)
                                layer_sqrsum[0] += value * value
                    if tx >= 64 and tx < 128:
                        norm_reduce_shared[tx] = layer_sqrsum[0]
                    T.sync_threads()
                    if tx < 64:
                        layer_sqrsum[0] += norm_reduce_shared[tx + 64]
                    if tx >= 32 and tx < 64:
                        norm_reduce_shared[tx] = layer_sqrsum[0]
                    T.sync_threads()
                    if tx < 32:
                        layer_sqrsum[0] += norm_reduce_shared[tx + 32]
                        layer_sqrsum[0] += T.shfl_down(layer_sqrsum[0], 16)
                        layer_sqrsum[0] += T.shfl_down(layer_sqrsum[0], 8)
                        layer_sqrsum[0] += T.shfl_down(layer_sqrsum[0], 4)
                        layer_sqrsum[0] += T.shfl_down(layer_sqrsum[0], 2)
                        layer_sqrsum[0] += T.shfl_down(layer_sqrsum[0], 1)
                    if tx == 0:
                        layer_sqrsum[0] = (
                            layer_sqrsum[0] / float(HIDDEN_SIZE) + norm_eps
                        )
                        rsqrt_estimate[0] = T.ieee_frsqrt(layer_sqrsum[0])
                        scalar_shared[1] = rsqrt_estimate[0] * (
                            T.cast(1.5, T.float32)
                            - T.cast(0.5, T.float32)
                            * layer_sqrsum[0]
                            * rsqrt_estimate[0]
                            * rsqrt_estimate[0]
                        )
                    T.sync_threads()

                    if tx < 128:
                        for chunk in T.serial(4):
                            base = chunk * 1024 + tx * 8
                            for elem in T.serial(8):
                                hidden_idx = base + elem
                                y_out[token_id, hidden_idx] = T.cast(
                                    T.cast(y_out[token_id, hidden_idx], T.float32)
                                    * scalar_shared[1]
                                    * T.cast(norm_weight[hidden_idx], T.float32),
                                    T.bfloat16,
                                )

                    # All consumers have copied the global accumulators into
                    # shared/local state.  Reset them for the next serialized
                    # replay before this owner CTA exits.
                    T.sync_threads()
                    if tx < HC_MULT3:
                        projection_accum_global[projection_base + tx] = 0.0
                    if tx == HC_MULT3:
                        sqrsum_accum_global[token_id] = 0.0
                    if tx == HC_MULT3 + 1:
                        T.evaluate(
                            T.atomic_store(
                                arrival_counter[token_id],
                                T.cast(0, T.int32),
                                memory_order="relaxed",
                            )
                        )

        return _kernel

    return _atomic_accum_fast_tail_kernel()


__all__ = [
    "CTAS_PER_CALL",
    "HEAD_TILES",
    "SPLITS",
    "atomic_accum_fast_tail_kernel",
    "atomic_accum_fast_tail_t1_kernel",
]
