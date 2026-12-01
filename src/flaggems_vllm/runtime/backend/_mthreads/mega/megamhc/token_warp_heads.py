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

"""One-CTA-per-token warp-per-head MegaMHC kernel for MUSA.

Formal profile: ``H=4096, R=4, P=24`` with Normal BF16 MHC semantics.
The dynamic launch contains one 768-thread CTA per token.  Each CTA builds the
complete rounded ``new_residual`` tile in 32 KiB of shared memory, assigns one
warp to each projection head, performs warp-parallel routing/Sinkhorn, and
finishes collapse plus weighted RMSNorm without global scratch or cross-CTA
synchronization.

Public dispatch uses this kernel for T=24, 32, 40, 48, 56, and 64.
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
THREADS = 768
WARPS = THREADS // 32
HIDDEN_ITERS = (HIDDEN_SIZE + THREADS - 1) // THREADS
PROJECTION_ITERS = HIDDEN_SIZE // 32
Q_SHARED_BYTES = HC_MULT * HIDDEN_SIZE * 2
SHARED_PAYLOAD_BYTES = (
    HC_MULT * 4  # post_shared
    + HC_MULT * HC_MULT * 4  # comb_shared
    + Q_SHARED_BYTES
    + HC_MULT3 * 4  # mixes_shared
    + HC_MULT * 4  # pre_shared
    + WARPS * 4  # warp_partial
    + 2 * 4  # scalar_shared
)

assert Q_SHARED_BYTES == 32 * 1024
assert SHARED_PAYLOAD_BYTES == 33_064


_patch_tilelang_musa_wrapper()


@lru_cache(maxsize=None)
def token_warp_heads_kernel(
    sinkhorn_repeat: int = 20, *, projection_vector_elements: int = 1
):
    """Return the dynamic one-CTA-per-token MegaMHC kernel."""

    if sinkhorn_repeat <= 0:
        raise ValueError("sinkhorn_repeat must be positive")
    if projection_vector_elements not in (1, 2, 4):
        raise ValueError("projection_vector_elements must be 1, 2 or 4")
    projection_iters = PROJECTION_ITERS // projection_vector_elements

    num_tokens = T.dynamic("num_tokens")

    @tilelang.jit(
        target="musa",
        pass_configs=_tilelang_musa_pass_configs(tilelang),
    )
    def _token_warp_heads_kernel():
        @T.prim_func
        def _kernel(
            x: T.Tensor((num_tokens, HIDDEN_SIZE), T.bfloat16),
            residual: T.Tensor((num_tokens, HC_MULT, HIDDEN_SIZE), T.bfloat16),
            post_layer_mix: T.Tensor((num_tokens, HC_MULT, 1), T.float32),
            comb_res_mix: T.Tensor((num_tokens, HC_MULT, HC_MULT), T.float32),
            fn: T.Tensor((HC_MULT3, HC_MULT, HIDDEN_SIZE), T.float32),
            hc_scale: T.Tensor((3,), T.float32),
            hc_base: T.Tensor((HC_MULT3,), T.float32),
            norm_weight: T.Tensor((HIDDEN_SIZE,), T.bfloat16),
            residual_out: T.Tensor((num_tokens, HC_MULT, HIDDEN_SIZE), T.bfloat16),
            post_mix_out: T.Tensor((num_tokens, HC_MULT, 1), T.float32),
            comb_mix_out: T.Tensor((num_tokens, HC_MULT, HC_MULT), T.float32),
            y_out: T.Tensor((num_tokens, HIDDEN_SIZE), T.bfloat16),
            rms_eps: T.float32,
            hc_pre_eps: T.float32,
            hc_sinkhorn_eps: T.float32,
            hc_post_mult_value: T.float32,
            norm_eps: T.float32,
        ):
            with T.Kernel(num_tokens, threads=THREADS) as token_id:
                tx = T.get_thread_binding()
                warp_id = tx // 32
                lane_id = tx % 32

                post_shared = T.alloc_shared((HC_MULT,), T.float32)
                comb_shared = T.alloc_shared((HC_MULT, HC_MULT), T.float32)
                q_shared = T.alloc_shared((HC_MULT, HIDDEN_SIZE), T.bfloat16)
                mixes_shared = T.alloc_shared((HC_MULT3,), T.float32)
                pre_shared = T.alloc_shared((HC_MULT,), T.float32)
                warp_partial = T.alloc_shared((WARPS,), T.float32)
                scalar_shared = T.alloc_shared((2,), T.float32)

                new_residual = T.alloc_local((HC_MULT,), T.float32)
                sqrsum = T.alloc_local((1,), T.float32)
                reduced = T.alloc_local((1,), T.float32)
                projection_accum = T.alloc_local(
                    (projection_vector_elements,), T.float32
                )
                layer = T.alloc_local((1,), T.float32)
                layer_sqrsum = T.alloc_local((1,), T.float32)
                rsqrt_estimate = T.alloc_local((1,), T.float32)

                if tx < HC_MULT:
                    post_shared[tx] = post_layer_mix[token_id, tx, 0]
                if tx < HC_MULT * HC_MULT:
                    source = tx // HC_MULT
                    target = tx % HC_MULT
                    comb_shared[source, target] = comb_res_mix[token_id, source, target]
                T.sync_threads()

                # Materialize the exact post BF16 boundary once.  The final
                # iteration has 256 valid threads, an integer number of warps,
                # so all warp reductions remain converged.
                sqrsum[0] = 0.0
                for hidden_iter in T.serial(HIDDEN_ITERS):
                    hidden_idx = hidden_iter * THREADS + tx
                    if hidden_idx < HIDDEN_SIZE:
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
                            rounded = T.cast(new_residual[target], T.bfloat16)
                            q_shared[target, hidden_idx] = rounded
                            residual_out[token_id, target, hidden_idx] = rounded
                            rounded_fp32 = T.cast(rounded, T.float32)
                            sqrsum[0] += rounded_fp32 * rounded_fp32
                T.sync_threads()

                sqrsum[0] = T.warp_reduce_sum(sqrsum[0])
                if lane_id == 0:
                    warp_partial[warp_id] = sqrsum[0]
                T.sync_threads()
                if tx == 0:
                    reduced[0] = 0.0
                    for source_warp in T.unroll(WARPS):
                        reduced[0] += warp_partial[source_warp]
                    scalar_shared[0] = reduced[0]
                T.sync_threads()

                # Warp i owns head i. Each lane accumulates a contiguous
                # packet so the wider variants can issue aligned loads.
                for elem in T.unroll(projection_vector_elements):
                    projection_accum[elem] = 0.0
                for hidden_iter in T.serial(projection_iters):
                    for source in T.unroll(HC_MULT):
                        for elem in T.vectorized(projection_vector_elements):
                            hidden_idx = (
                                hidden_iter * 32 + lane_id
                            ) * projection_vector_elements + elem
                            projection_accum[elem] += fn[
                                warp_id, source, hidden_idx
                            ] * T.cast(q_shared[source, hidden_idx], T.float32)
                reduced[0] = projection_accum[0]
                for elem in T.unroll(projection_vector_elements - 1):
                    reduced[0] += projection_accum[elem + 1]
                reduced[0] = T.warp_reduce_sum(reduced[0])
                if lane_id == 0:
                    mixes_shared[warp_id] = reduced[0]
                T.sync_threads()

                # The first warp performs routing and Sinkhorn in parallel,
                # matching the vLLM MUSA big-fuse tail organization.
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
                        cm[row, col] = cm[row, col] / (col_sum[col] + hc_sinkhorn_eps)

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

                # Keep the second BF16 boundary local until the fused RMS
                # reduction completes. All warps own collapse and y stores.
                rounded_cache = T.alloc_local((HIDDEN_ITERS,), T.bfloat16)
                layer_sqrsum[0] = 0.0
                for hidden_iter in T.unroll(HIDDEN_ITERS):
                    hidden_idx = hidden_iter * THREADS + tx
                    if hidden_idx < HIDDEN_SIZE:
                        layer[0] = 0.0
                        for source in T.unroll(HC_MULT):
                            layer[0] += pre_shared[source] * T.cast(
                                q_shared[source, hidden_idx], T.float32
                            )
                        rounded_cache[hidden_iter] = T.cast(layer[0], T.bfloat16)
                        value = T.cast(rounded_cache[hidden_iter], T.float32)
                        layer_sqrsum[0] += value * value

                layer_sqrsum[0] = T.warp_reduce_sum(layer_sqrsum[0])
                if lane_id == 0:
                    warp_partial[warp_id] = layer_sqrsum[0]
                T.sync_threads()

                if tx < 32:
                    reduced[0] = 0.0
                    if tx < WARPS:
                        reduced[0] = warp_partial[tx]
                    reduced[0] = T.warp_reduce_sum(reduced[0])
                    if tx == 0:
                        reduced[0] = reduced[0] / float(HIDDEN_SIZE) + norm_eps
                        rsqrt_estimate[0] = T.ieee_frsqrt(reduced[0])
                        scalar_shared[1] = rsqrt_estimate[0] * (
                            T.cast(1.5, T.float32)
                            - T.cast(0.5, T.float32)
                            * reduced[0]
                            * rsqrt_estimate[0]
                            * rsqrt_estimate[0]
                        )
                T.sync_threads()

                for hidden_iter in T.unroll(HIDDEN_ITERS):
                    hidden_idx = hidden_iter * THREADS + tx
                    if hidden_idx < HIDDEN_SIZE:
                        y_out[token_id, hidden_idx] = T.cast(
                            T.cast(rounded_cache[hidden_iter], T.float32)
                            * scalar_shared[1]
                            * T.cast(norm_weight[hidden_idx], T.float32),
                            T.bfloat16,
                        )

        return _kernel

    return _token_warp_heads_kernel()


__all__ = [
    "HC_MULT",
    "HC_MULT3",
    "HIDDEN_SIZE",
    "Q_SHARED_BYTES",
    "SHARED_PAYLOAD_BYTES",
    "THREADS",
    "token_warp_heads_kernel",
]
