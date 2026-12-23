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

"""
Triton implementation of mHC Pre Broadcast operator (first-layer variant),
hygon backend ONLY.

At model entry all hc_mult residual streams are identical, so residual is
(T, H) instead of (T, hc_mult, H). This lets us:
  - project with a pre-summed fn_broadcast: (hc_mult3, H) instead of
    (hc_mult3, hc_mult*H)  [derive_fn_broadcast does this once after weight
    load]
  - compute the pre-norm sqrsum from a single H-wide pass, scaled by hc_mult
  - collapse the weighted sum into a scalar multiply (all streams equal)
  - broadcast-write residual_out: (T, hc_mult, H)

The output RMSNorm reduces over the BF16-rounded collapsed value, not the
FP32 value, to match the non-fused reference path's rounding boundary.

Hygon-specific optimizations (perf-only; numerics preserved up to GEMM
accumulation order):

  1. NO @triton.autotune. On hygon/flagtree the autotuner costs ~0.14 ms of
     host time per call, and its disk cache path has been observed to raise
     `TypeError: '<' not supported between 'str' and 'float'`.

  2. Launch configs are HARDCODED in `_HARDCODED_CONFIGS` below, measured
     offline (real kernel launches, no @triton.autotune machinery) on the
     production hygon card for exactly the (num_tokens, hidden_size) shapes
     this op is known to be deployed against. A shape NOT present in
     `_HARDCODED_CONFIGS` does NOT raise: it falls back to `_default_config`,
     a conservative, unprofiled-but-correct config (see that function's
     docstring), and logs a one-time warning per shape so the gap gets
     noticed and can be closed with a real profiled entry later. The
     fallback exists so an unexpected shape (e.g. a correctness-test shape,
     or a new deployment shape) degrades to "slower than optimal" instead of
     "crashes".

  3. GEMM fused into the main kernel for T <= _FUSE_GEMM_MAX_TOKENS.
     projection = residual(T,H) @ fn_broadcast^T(H,24) is computed inside the
     kernel with a [32, BLOCK_C] fp32 accumulator (24 valid rows), reduced
     once, rounded to bf16 (same rounding boundary as the bmm_out output),
     then widened back to fp32. This removes the separate bmm_out launch,
     the projection buffer round trip and the contiguous_copy of residual
     (the kernel takes strides directly). Measured on hygon: a net win up
     to T=1024, a net loss by T=2048 (extra weight-read traffic per CTA
     outweighs the saved launch), so the threshold is 1024.

  4. Single-block fast path for tiny batches (unchanged idea): one residual
     read per token. Only for num_tokens <= _SINGLE_BLOCK_MAX_TOKENS because
     a whole row live in registers hurts occupancy at large T. BLOCK_H on
     this path is a correctness requirement (must equal
     next_pow2(hidden_size), not a tunable), so both the hardcoded table and
     the fallback path compute it the same way and it is always consistent.

  5. Weight cache (`_cached_bf16_contiguous`) keyed on id() with the weakref
     stored inside the entry (see [BUGFIX] below), so cleanup callbacks fire
     and stale entries can never be served for a different tensor.

[BUGFIX] note (kept from the mthreads version): the cache-eviction weakref
must be stored in the cache entry, otherwise it is garbage-collected
immediately, its callback never runs, and a later tensor reusing the same
id() could receive a stale cached tensor of wrong shape/content. A hit
additionally requires `cached[2]() is t`.
"""

from __future__ import annotations

import logging
import weakref

import flag_gems
import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.data_movement import contiguous_copy

logger = logging.getLogger(__name__)

# id(weight_tensor) -> (version_counter, cached_bf16_contiguous_tensor,
# weakref_to_weight_tensor). The weakref must live in the entry ([BUGFIX]).
_weight_bf16_cache: dict[int, tuple[int, torch.Tensor, "weakref.ref[torch.Tensor]"]] = (
    {}
)

# Single-block (whole row in registers) path limits.
_SINGLE_BLOCK_MAX_H = 8192
_SINGLE_BLOCK_MAX_TOKENS = 32

# Fuse the (T,H)@(H,24) projection into the main kernel when
# num_tokens <= this value. Measured on hygon: wins through T=1024, loses
# by T=2048.
_FUSE_GEMM_MAX_TOKENS = 1024

_HC_MULT = 4
_HC_MULT3 = _HC_MULT * 2 + _HC_MULT * _HC_MULT  # 24

# Shapes we've already warned about (module-level, so the warning fires once
# per shape per process instead of once per call).
_warned_shapes: set[tuple[int, int]] = set()

# --------------------------------------------------------------------------
# Hardcoded launch configs, measured offline on the production hygon card
# for exactly these (num_tokens, hidden_size) shapes. Each value is
# (BLOCK_H, BLOCK_C, num_warps, num_stages).
#
# BLOCK_H: for the single-block kernel this is ALWAYS next_pow2(hidden_size)
# and the stored value is only used as a sanity check (see _get_config);
# for the loop kernel it is the tunable hidden-dim tile width.
# BLOCK_C: tile width used by the fused-projection inner loop (both kernels).
#
# This table is an allow-list of *profiled, perf-validated* configs, not a
# correctness requirement: a shape missing from this table still runs
# correctly via `_default_config`'s fallback (see `_get_config`), just
# without the offline tuning. Re-profile a hot/new shape and add a real
# entry here when its performance matters.
# --------------------------------------------------------------------------
_HARDCODED_CONFIGS: dict[tuple[int, int], tuple[int, int, int, int]] = {
    # (num_tokens, hidden_size): (BLOCK_H, BLOCK_C, num_warps, num_stages)
    (1, 1280): (2048, 256, 16, 1),
    (8, 1280): (2048, 256, 4, 1),
    (512, 1280): (128, 128, 2, 1),
    (512, 2560): (1024, 256, 2, 1),
    (512, 4096): (2048, 256, 2, 2),
    (1024, 1280): (2048, 256, 2, 1),
    (1024, 2560): (1024, 256, 2, 2),
    (1024, 4096): (2048, 256, 2, 2),
    (2048, 1280): (2048, 256, 2, 1),
    (2048, 2560): (512, 256, 2, 2),
    (2048, 4096): (2048, 256, 2, 1),
    (8192, 1280): (512, 256, 2, 2),
    (8192, 2560): (1024, 256, 2, 2),
    (8192, 4096): (2048, 256, 2, 2),
    # Added for the accuracy test suite's extra shapes.
    (128, 5120): (2048, 256, 8, 1),
    (4096, 7168): (2048, 256, 2, 2),
}

# Conservative fallback knobs for the loop kernel (non single-block) path.
# These are intentionally modest: correctness and safe occupancy/shared-mem
# usage matter far more than squeezing out performance for an unprofiled
# shape.
_FALLBACK_LOOP_BLOCK_H = 1024
_FALLBACK_BLOCK_C = 256
_FALLBACK_NUM_WARPS = 4
_FALLBACK_NUM_STAGES = 1


def _default_config(num_tokens: int, hidden_size: int) -> tuple[int, int, int, int]:
    """Unprofiled-but-correct fallback launch config for a shape that is not
    in `_HARDCODED_CONFIGS`.

    This is NOT a performance-tuned config -- it exists purely so an
    unexpected shape still produces correct output instead of raising.
    Correctness constraints it must respect:

      - On the single-block path (num_tokens <= _SINGLE_BLOCK_MAX_TOKENS and
        hidden_size <= _SINGLE_BLOCK_MAX_H), BLOCK_H is not a tunable: the
        kernel holds one whole row in registers, so BLOCK_H MUST equal
        next_pow2(hidden_size) or the row will be truncated. We compute it
        the same way the hardcoded-table sanity check does.
      - On the loop-kernel path, BLOCK_H/BLOCK_C are just tile widths; any
        power-of-two value is correct because every load/store in the
        kernel is masked against the real extent. We pick modest, widely
        safe sizes (capped so we never request a bigger tile than the
        dimension actually needs).
      - num_warps/num_stages are pure performance knobs here; modest values
        avoid over-subscribing shared memory/registers for a shape we have
        never actually measured.
    """
    if num_tokens <= _SINGLE_BLOCK_MAX_TOKENS and hidden_size <= _SINGLE_BLOCK_MAX_H:
        block_h = triton.next_power_of_2(hidden_size)
        block_c = min(_FALLBACK_BLOCK_C, block_h)
        return block_h, block_c, _FALLBACK_NUM_WARPS, _FALLBACK_NUM_STAGES

    block_h = min(_FALLBACK_LOOP_BLOCK_H, triton.next_power_of_2(hidden_size))
    block_c = min(_FALLBACK_BLOCK_C, triton.next_power_of_2(hidden_size))
    return block_h, block_c, _FALLBACK_NUM_WARPS, _FALLBACK_NUM_STAGES


def _get_config(
    num_tokens: int, hidden_size: int
) -> tuple[tuple[int, int, int, int], bool]:
    """Look up the launch config for this shape.

    Returns ((BLOCK_H, BLOCK_C, num_warps, num_stages), is_fallback).

    Prefers the offline-profiled entry in `_HARDCODED_CONFIGS`. If the exact
    (num_tokens, hidden_size) pair was never profiled, falls back to
    `_default_config` (correct, not perf-tuned) rather than raising, and
    logs a warning the first time this process sees that shape so the gap
    is visible without being disruptive on a hot path.
    """
    key = (num_tokens, hidden_size)
    cfg = _HARDCODED_CONFIGS.get(key)
    if cfg is not None:
        return cfg, False

    if key not in _warned_shapes:
        _warned_shapes.add(key)
        logger.warning(
            "mhc_pre_broadcast (hygon): no profiled launch config for "
            "(num_tokens=%d, hidden_size=%d); using an unprofiled fallback "
            "config. Output is correct but not perf-tuned for this shape -- "
            "profile it and add a real entry to _HARDCODED_CONFIGS.",
            num_tokens,
            hidden_size,
        )
    return _default_config(num_tokens, hidden_size), True


def _make_cache_cleanup(key: int):
    def _cleanup(_ref: "weakref.ref[torch.Tensor]") -> None:
        _weight_bf16_cache.pop(key, None)

    return _cleanup


def _cached_bf16_contiguous(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous bfloat16 copy of `t`, cached across calls.

    Intended for model weights (fn_broadcast, norm_weight). Validated against
    `t._version` (bumped on in-place writes) and `cached_weakref() is t`.
    Bypassed when `t.requires_grad` is True.
    """
    if t.dtype == torch.bfloat16 and t.is_contiguous():
        return t

    if t.requires_grad:
        out = t.contiguous()
        if out.dtype != torch.bfloat16:
            out = out.to(torch.bfloat16)
        return out

    key = id(t)
    cached = _weight_bf16_cache.get(key)
    if cached is not None and cached[0] == t._version and cached[2]() is t:
        return cached[1]

    out = t.contiguous()
    if out.dtype != torch.bfloat16:
        out = out.to(torch.bfloat16)
    weak = weakref.ref(t, _make_cache_cleanup(key))
    _weight_bf16_cache[key] = (t._version, out, weak)
    return out


def derive_fn_broadcast(fn: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """Fold fn: (hc_mult3, hc_mult*H) into fn_broadcast: (hc_mult3, H) by
    summing over the hc_mult input-stream blocks. Call once after weight load.
    """
    hc_mult3, hc_hidden_size = fn.shape
    hidden_size = hc_hidden_size // hc_mult
    return fn.view(hc_mult3, hc_mult, hidden_size).sum(dim=1).contiguous()


# --------------------------------------------------------------------------
# Device helpers
# --------------------------------------------------------------------------
@triton.jit
def _projection_and_sqsum(
    residual_ptr,
    res_base,
    res_stride_h,
    fn_ptr,  # (HC_MULT3, hidden_size) bf16, row-major   (used iff FUSE)
    gemm_out_ptr,  # (num_tokens, HC_MULT3) bf16           (used iff not FUSE)
    pid_n,
    hidden_size,
    FUSE: tl.constexpr,
    HC_MULT3: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Returns (vec, sq_single).

    vec: (32,) fp32, entries [0, HC_MULT3) are the bf16-rounded projection
         row of this token (rest are 0).
    sq_single: sum over H of residual^2 (single copy).
    """
    j = tl.arange(0, 32)
    jmask = j < HC_MULT3
    sq = tl.zeros([BLOCK_C], dtype=tl.float32)

    if FUSE:
        acc = tl.zeros([32, BLOCK_C], dtype=tl.float32)
        for h_start in range(0, hidden_size, BLOCK_C):
            offs = h_start + tl.arange(0, BLOCK_C)
            hm = offs < hidden_size
            r = tl.load(
                residual_ptr + res_base + offs * res_stride_h,
                mask=hm,
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                fn_ptr + j[:, None] * hidden_size + offs[None, :],
                mask=jmask[:, None] & hm[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += w * r[None, :]
            sq += r * r
        # bf16 rounding == the dtype boundary of the original bmm_out output
        vec = tl.sum(acc, axis=1).to(tl.bfloat16).to(tl.float32)
    else:
        for h_start in range(0, hidden_size, BLOCK_C):
            offs = h_start + tl.arange(0, BLOCK_C)
            hm = offs < hidden_size
            r = tl.load(
                residual_ptr + res_base + offs * res_stride_h,
                mask=hm,
                other=0.0,
            ).to(tl.float32)
            sq += r * r
        vec = tl.load(gemm_out_ptr + pid_n * HC_MULT3 + j, mask=jmask, other=0.0).to(
            tl.float32
        )

    return vec, tl.sum(sq)


@triton.jit
def _pick(vec, j, k: tl.constexpr):
    return tl.sum(tl.where(j == k, vec, 0.0), axis=0)


@triton.jit
def _affine(vec, j, k: tl.constexpr, rms_inv, scale, hc_base_ptr):
    return _pick(vec, j, k) * rms_inv * scale + tl.load(hc_base_ptr + k)


@triton.jit
def _compute_mix_and_pre_sum(
    vec,  # (32,) fp32 projection row (bf16-rounded values)
    hc_scale_ptr,  # (3,), float32
    hc_base_ptr,  # (hc_mult3,), float32
    post_mix_ptr,  # (num_tokens, hc_mult), float32
    comb_mix_ptr,  # (num_tokens, hc_mult*hc_mult), float32
    pid_n,
    rms_inv,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
):
    """pre_mix / post_mix / Sinkhorn comb_mix. Returns pre_sum."""
    j = tl.arange(0, 32)
    scale_0 = tl.load(hc_scale_ptr + 0)
    scale_1 = tl.load(hc_scale_ptr + 1)
    scale_2 = tl.load(hc_scale_ptr + 2)

    # ══ pre_mix: indices 0..3 ══
    pre_mix_0 = (
        tl.sigmoid(_affine(vec, j, 0, rms_inv, scale_0, hc_base_ptr)) + hc_pre_eps
    )
    pre_mix_1 = (
        tl.sigmoid(_affine(vec, j, 1, rms_inv, scale_0, hc_base_ptr)) + hc_pre_eps
    )
    pre_mix_2 = (
        tl.sigmoid(_affine(vec, j, 2, rms_inv, scale_0, hc_base_ptr)) + hc_pre_eps
    )
    pre_mix_3 = (
        tl.sigmoid(_affine(vec, j, 3, rms_inv, scale_0, hc_base_ptr)) + hc_pre_eps
    )
    pre_sum = pre_mix_0 + pre_mix_1 + pre_mix_2 + pre_mix_3

    # ══ post_mix: indices 4..7 ══
    post_0 = (
        tl.sigmoid(_affine(vec, j, 4, rms_inv, scale_1, hc_base_ptr))
        * hc_post_mult_value
    )
    tl.store(post_mix_ptr + pid_n * 4 + 0, post_0)
    post_1 = (
        tl.sigmoid(_affine(vec, j, 5, rms_inv, scale_1, hc_base_ptr))
        * hc_post_mult_value
    )
    tl.store(post_mix_ptr + pid_n * 4 + 1, post_1)
    post_2 = (
        tl.sigmoid(_affine(vec, j, 6, rms_inv, scale_1, hc_base_ptr))
        * hc_post_mult_value
    )
    tl.store(post_mix_ptr + pid_n * 4 + 2, post_2)
    post_3 = (
        tl.sigmoid(_affine(vec, j, 7, rms_inv, scale_1, hc_base_ptr))
        * hc_post_mult_value
    )
    tl.store(post_mix_ptr + pid_n * 4 + 3, post_3)

    # ══ comb_mix: indices 8..23 → 4x4 Sinkhorn ══
    cm_00 = _affine(vec, j, 8, rms_inv, scale_2, hc_base_ptr)
    cm_01 = _affine(vec, j, 9, rms_inv, scale_2, hc_base_ptr)
    cm_02 = _affine(vec, j, 10, rms_inv, scale_2, hc_base_ptr)
    cm_03 = _affine(vec, j, 11, rms_inv, scale_2, hc_base_ptr)
    cm_10 = _affine(vec, j, 12, rms_inv, scale_2, hc_base_ptr)
    cm_11 = _affine(vec, j, 13, rms_inv, scale_2, hc_base_ptr)
    cm_12 = _affine(vec, j, 14, rms_inv, scale_2, hc_base_ptr)
    cm_13 = _affine(vec, j, 15, rms_inv, scale_2, hc_base_ptr)
    cm_20 = _affine(vec, j, 16, rms_inv, scale_2, hc_base_ptr)
    cm_21 = _affine(vec, j, 17, rms_inv, scale_2, hc_base_ptr)
    cm_22 = _affine(vec, j, 18, rms_inv, scale_2, hc_base_ptr)
    cm_23 = _affine(vec, j, 19, rms_inv, scale_2, hc_base_ptr)
    cm_30 = _affine(vec, j, 20, rms_inv, scale_2, hc_base_ptr)
    cm_31 = _affine(vec, j, 21, rms_inv, scale_2, hc_base_ptr)
    cm_32 = _affine(vec, j, 22, rms_inv, scale_2, hc_base_ptr)
    cm_33 = _affine(vec, j, 23, rms_inv, scale_2, hc_base_ptr)

    rm = tl.maximum(tl.maximum(cm_00, cm_01), tl.maximum(cm_02, cm_03))
    cm_00 = tl.exp(cm_00 - rm)
    cm_01 = tl.exp(cm_01 - rm)
    cm_02 = tl.exp(cm_02 - rm)
    cm_03 = tl.exp(cm_03 - rm)
    rs = cm_00 + cm_01 + cm_02 + cm_03
    inv_rs = 1.0 / rs
    cm_00 = cm_00 * inv_rs + hc_sinkhorn_eps
    cm_01 = cm_01 * inv_rs + hc_sinkhorn_eps
    cm_02 = cm_02 * inv_rs + hc_sinkhorn_eps
    cm_03 = cm_03 * inv_rs + hc_sinkhorn_eps

    rm = tl.maximum(tl.maximum(cm_10, cm_11), tl.maximum(cm_12, cm_13))
    cm_10 = tl.exp(cm_10 - rm)
    cm_11 = tl.exp(cm_11 - rm)
    cm_12 = tl.exp(cm_12 - rm)
    cm_13 = tl.exp(cm_13 - rm)
    rs = cm_10 + cm_11 + cm_12 + cm_13
    inv_rs = 1.0 / rs
    cm_10 = cm_10 * inv_rs + hc_sinkhorn_eps
    cm_11 = cm_11 * inv_rs + hc_sinkhorn_eps
    cm_12 = cm_12 * inv_rs + hc_sinkhorn_eps
    cm_13 = cm_13 * inv_rs + hc_sinkhorn_eps

    rm = tl.maximum(tl.maximum(cm_20, cm_21), tl.maximum(cm_22, cm_23))
    cm_20 = tl.exp(cm_20 - rm)
    cm_21 = tl.exp(cm_21 - rm)
    cm_22 = tl.exp(cm_22 - rm)
    cm_23 = tl.exp(cm_23 - rm)
    rs = cm_20 + cm_21 + cm_22 + cm_23
    inv_rs = 1.0 / rs
    cm_20 = cm_20 * inv_rs + hc_sinkhorn_eps
    cm_21 = cm_21 * inv_rs + hc_sinkhorn_eps
    cm_22 = cm_22 * inv_rs + hc_sinkhorn_eps
    cm_23 = cm_23 * inv_rs + hc_sinkhorn_eps

    rm = tl.maximum(tl.maximum(cm_30, cm_31), tl.maximum(cm_32, cm_33))
    cm_30 = tl.exp(cm_30 - rm)
    cm_31 = tl.exp(cm_31 - rm)
    cm_32 = tl.exp(cm_32 - rm)
    cm_33 = tl.exp(cm_33 - rm)
    rs = cm_30 + cm_31 + cm_32 + cm_33
    inv_rs = 1.0 / rs
    cm_30 = cm_30 * inv_rs + hc_sinkhorn_eps
    cm_31 = cm_31 * inv_rs + hc_sinkhorn_eps
    cm_32 = cm_32 * inv_rs + hc_sinkhorn_eps
    cm_33 = cm_33 * inv_rs + hc_sinkhorn_eps

    cs0 = cm_00 + cm_10 + cm_20 + cm_30
    cs1 = cm_01 + cm_11 + cm_21 + cm_31
    cs2 = cm_02 + cm_12 + cm_22 + cm_32
    cs3 = cm_03 + cm_13 + cm_23 + cm_33
    inv_cs0 = 1.0 / (cs0 + hc_sinkhorn_eps)
    inv_cs1 = 1.0 / (cs1 + hc_sinkhorn_eps)
    inv_cs2 = 1.0 / (cs2 + hc_sinkhorn_eps)
    inv_cs3 = 1.0 / (cs3 + hc_sinkhorn_eps)
    cm_00 *= inv_cs0
    cm_10 *= inv_cs0
    cm_20 *= inv_cs0
    cm_30 *= inv_cs0
    cm_01 *= inv_cs1
    cm_11 *= inv_cs1
    cm_21 *= inv_cs1
    cm_31 *= inv_cs1
    cm_02 *= inv_cs2
    cm_12 *= inv_cs2
    cm_22 *= inv_cs2
    cm_32 *= inv_cs2
    cm_03 *= inv_cs3
    cm_13 *= inv_cs3
    cm_23 *= inv_cs3
    cm_33 *= inv_cs3

    for _ in tl.static_range(sinkhorn_repeat - 1):
        rs0 = cm_00 + cm_01 + cm_02 + cm_03
        rs1 = cm_10 + cm_11 + cm_12 + cm_13
        rs2 = cm_20 + cm_21 + cm_22 + cm_23
        rs3 = cm_30 + cm_31 + cm_32 + cm_33
        inv_rs0 = 1.0 / (rs0 + hc_sinkhorn_eps)
        inv_rs1 = 1.0 / (rs1 + hc_sinkhorn_eps)
        inv_rs2 = 1.0 / (rs2 + hc_sinkhorn_eps)
        inv_rs3 = 1.0 / (rs3 + hc_sinkhorn_eps)
        cm_00 *= inv_rs0
        cm_01 *= inv_rs0
        cm_02 *= inv_rs0
        cm_03 *= inv_rs0
        cm_10 *= inv_rs1
        cm_11 *= inv_rs1
        cm_12 *= inv_rs1
        cm_13 *= inv_rs1
        cm_20 *= inv_rs2
        cm_21 *= inv_rs2
        cm_22 *= inv_rs2
        cm_23 *= inv_rs2
        cm_30 *= inv_rs3
        cm_31 *= inv_rs3
        cm_32 *= inv_rs3
        cm_33 *= inv_rs3
        cs0 = cm_00 + cm_10 + cm_20 + cm_30
        cs1 = cm_01 + cm_11 + cm_21 + cm_31
        cs2 = cm_02 + cm_12 + cm_22 + cm_32
        cs3 = cm_03 + cm_13 + cm_23 + cm_33
        inv_cs0 = 1.0 / (cs0 + hc_sinkhorn_eps)
        inv_cs1 = 1.0 / (cs1 + hc_sinkhorn_eps)
        inv_cs2 = 1.0 / (cs2 + hc_sinkhorn_eps)
        inv_cs3 = 1.0 / (cs3 + hc_sinkhorn_eps)
        cm_00 *= inv_cs0
        cm_01 *= inv_cs1
        cm_02 *= inv_cs2
        cm_03 *= inv_cs3
        cm_10 *= inv_cs0
        cm_11 *= inv_cs1
        cm_12 *= inv_cs2
        cm_13 *= inv_cs3
        cm_20 *= inv_cs0
        cm_21 *= inv_cs1
        cm_22 *= inv_cs2
        cm_23 *= inv_cs3
        cm_30 *= inv_cs0
        cm_31 *= inv_cs1
        cm_32 *= inv_cs2
        cm_33 *= inv_cs3

    co = pid_n * 16
    tl.store(comb_mix_ptr + co + 0, cm_00)
    tl.store(comb_mix_ptr + co + 1, cm_01)
    tl.store(comb_mix_ptr + co + 2, cm_02)
    tl.store(comb_mix_ptr + co + 3, cm_03)
    tl.store(comb_mix_ptr + co + 4, cm_10)
    tl.store(comb_mix_ptr + co + 5, cm_11)
    tl.store(comb_mix_ptr + co + 6, cm_12)
    tl.store(comb_mix_ptr + co + 7, cm_13)
    tl.store(comb_mix_ptr + co + 8, cm_20)
    tl.store(comb_mix_ptr + co + 9, cm_21)
    tl.store(comb_mix_ptr + co + 10, cm_22)
    tl.store(comb_mix_ptr + co + 11, cm_23)
    tl.store(comb_mix_ptr + co + 12, cm_30)
    tl.store(comb_mix_ptr + co + 13, cm_31)
    tl.store(comb_mix_ptr + co + 14, cm_32)
    tl.store(comb_mix_ptr + co + 15, cm_33)

    return pre_sum


# --------------------------------------------------------------------------
# Kernels (no @triton.autotune: configs come from _HARDCODED_CONFIGS, or from
# _default_config as a correct-but-unprofiled fallback -- see _get_config)
# --------------------------------------------------------------------------
@triton.jit
def mhc_pre_broadcast_single_block_kernel(
    gemm_out_ptr,
    fn_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    residual_ptr,
    norm_weight_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    layer_input_ptr,
    residual_out_ptr,
    num_tokens,
    res_stride_n,
    res_stride_h,
    ro_stride_n,
    ro_stride_i,
    ro_stride_h,
    li_stride_n,
    li_stride_h,
    hidden_size,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    norm_eps: tl.constexpr,
    FUSE: tl.constexpr,
    HC_MULT3: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Tiny-batch path: hidden_size fits in one block; the row is held in
    registers for the broadcast write / collapse / final write."""
    pid_n = tl.program_id(0)
    if pid_n >= num_tokens:
        return

    res_base = pid_n * res_stride_n

    vec, sq_single = _projection_and_sqsum(
        residual_ptr,
        res_base,
        res_stride_h,
        fn_ptr,
        gemm_out_ptr,
        pid_n,
        hidden_size,
        FUSE,
        HC_MULT3,
        BLOCK_C,
    )
    sq = 4.0 * sq_single
    rms_inv = tl.rsqrt(sq / (4.0 * hidden_size) + rms_eps)

    pre_sum = _compute_mix_and_pre_sum(
        vec,
        hc_scale_ptr,
        hc_base_ptr,
        post_mix_ptr,
        comb_mix_ptr,
        pid_n,
        rms_inv,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )

    h_offsets = tl.arange(0, BLOCK_H)
    h_mask = h_offsets < hidden_size
    r = tl.load(
        residual_ptr + res_base + h_offsets * res_stride_h,
        mask=h_mask,
        other=0.0,
    ).to(tl.float32)

    # ══ broadcast residual_out ══
    r_bf16 = r.to(tl.bfloat16)
    ro_base = pid_n * ro_stride_n
    for k in tl.static_range(4):
        tl.store(
            residual_out_ptr + ro_base + k * ro_stride_i + h_offsets * ro_stride_h,
            r_bf16,
            mask=h_mask,
        )

    # ══ BF16-rounded collapse, sumsq, final scaled write ══
    raw_bf16 = (pre_sum * r).to(tl.bfloat16)
    raw_rounded = raw_bf16.to(tl.float32)
    sumsq_acc = tl.sum(tl.where(h_mask, raw_rounded * raw_rounded, 0.0))
    norm_inv = tl.rsqrt(sumsq_acc / hidden_size + norm_eps)

    w = tl.load(norm_weight_ptr + h_offsets, mask=h_mask, other=0.0).to(tl.float32)
    out = raw_rounded * norm_inv * w
    tl.store(
        layer_input_ptr + pid_n * li_stride_n + h_offsets * li_stride_h,
        out.to(tl.bfloat16),
        mask=h_mask,
    )


@triton.jit
def mhc_pre_broadcast_fused_kernel_hc_mult_4(
    gemm_out_ptr,
    fn_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    residual_ptr,
    norm_weight_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    layer_input_ptr,
    residual_out_ptr,
    num_tokens,
    res_stride_n,
    res_stride_h,
    ro_stride_n,
    ro_stride_i,
    ro_stride_h,
    li_stride_n,
    li_stride_h,
    hidden_size,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    norm_eps: tl.constexpr,
    FUSE: tl.constexpr,
    HC_MULT3: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Loop-based kernel for larger batches: small per-iteration register
    footprint so large grids keep good occupancy."""
    pid_n = tl.program_id(0)
    if pid_n >= num_tokens:
        return

    res_base = pid_n * res_stride_n

    # pass 1: sqrsum (+ fused projection if FUSE)
    vec, sq_single = _projection_and_sqsum(
        residual_ptr,
        res_base,
        res_stride_h,
        fn_ptr,
        gemm_out_ptr,
        pid_n,
        hidden_size,
        FUSE,
        HC_MULT3,
        BLOCK_C,
    )
    sq = 4.0 * sq_single
    rms_inv = tl.rsqrt(sq / (4.0 * hidden_size) + rms_eps)

    pre_sum = _compute_mix_and_pre_sum(
        vec,
        hc_scale_ptr,
        hc_base_ptr,
        post_mix_ptr,
        comb_mix_ptr,
        pid_n,
        rms_inv,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )

    # pass 2: broadcast write + sumsq of the bf16-rounded collapse
    ro_base = pid_n * ro_stride_n
    sumsq_acc = 0.0
    for h_start in range(0, hidden_size, BLOCK_H):
        h_offsets = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offsets < hidden_size
        r = tl.load(
            residual_ptr + res_base + h_offsets * res_stride_h,
            mask=h_mask,
            other=0.0,
        ).to(tl.float32)
        r_bf16 = r.to(tl.bfloat16)

        for k in tl.static_range(4):
            tl.store(
                residual_out_ptr + ro_base + k * ro_stride_i + h_offsets * ro_stride_h,
                r_bf16,
                mask=h_mask,
            )

        raw_bf16 = (pre_sum * r).to(tl.bfloat16)
        raw_rounded = raw_bf16.to(tl.float32)
        sumsq_acc += tl.sum(tl.where(h_mask, raw_rounded * raw_rounded, 0.0))

    norm_inv = tl.rsqrt(sumsq_acc / hidden_size + norm_eps)

    # pass 3: normalize + write layer_input
    for h_start in range(0, hidden_size, BLOCK_H):
        h_offsets = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offsets < hidden_size
        r = tl.load(
            residual_ptr + res_base + h_offsets * res_stride_h,
            mask=h_mask,
            other=0.0,
        ).to(tl.float32)
        raw_bf16 = (pre_sum * r).to(tl.bfloat16)
        raw_rounded = raw_bf16.to(tl.float32)
        w = tl.load(norm_weight_ptr + h_offsets, mask=h_mask, other=0.0).to(tl.float32)
        out = raw_rounded * norm_inv * w
        tl.store(
            layer_input_ptr + pid_n * li_stride_n + h_offsets * li_stride_h,
            out.to(tl.bfloat16),
            mask=h_mask,
        )


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def mhc_pre_broadcast(
    residual: torch.Tensor,  # (T, H), bfloat16
    fn_broadcast: torch.Tensor,  # (hc_mult3, H), float32 — see derive_fn_broadcast
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor,  # (H,), required (mirrors vLLM's assert)
    norm_eps: float = 1e-6,
    hc_mult: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """First-layer mHC pre for a residual broadcast from (T, H).

    Only the hc_mult == 4 fast path is implemented. hygon backend: shapes
    listed in `_HARDCODED_CONFIGS` use an offline-profiled launch config;
    any other (num_tokens, hidden_size) shape still runs correctly via a
    conservative fallback config (see `_get_config` / `_default_config`),
    with a one-time warning logged so the gap can be closed with a real
    profiled entry later.
    """
    logger.debug("GEMS_HYGON MHC_PRE_BROADCAST")
    assert residual.dtype == torch.bfloat16 and residual.dim() == 2
    assert fn_broadcast.dtype == torch.float32
    assert norm_weight is not None, "broadcast mHC pre requires fused RMSNorm"
    assert hc_mult == 4, "only hc_mult == 4 fast path implemented"

    num_tokens, hidden_size = residual.shape
    hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
    assert fn_broadcast.shape == (hc_mult3, hidden_size)
    device = residual.device

    if num_tokens == 0:
        return (
            torch.empty(
                num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=device
            ),
            torch.empty(num_tokens, hc_mult, 1, dtype=torch.float32, device=device),
            torch.empty(
                num_tokens, hc_mult, hc_mult, dtype=torch.float32, device=device
            ),
            torch.empty(num_tokens, hidden_size, dtype=torch.bfloat16, device=device),
        )

    # Profiled config when available; otherwise a correct, unprofiled
    # fallback (logs a one-time warning -- see _get_config).
    (block_h_cfg, block_c, num_warps, num_stages), _is_fallback = _get_config(
        num_tokens, hidden_size
    )

    norm_weight = _cached_bf16_contiguous(norm_weight)
    fn_broadcast_bf16 = _cached_bf16_contiguous(fn_broadcast)

    fuse = num_tokens <= _FUSE_GEMM_MAX_TOKENS
    if fuse:
        # Projection computed in-kernel; kernel handles arbitrary residual
        # strides, so no contiguous copy and no bmm launch.
        gemm_out = residual  # dummy pointer, unused when FUSE
    else:
        residual = contiguous_copy(residual)
        bmm_out = getattr(flag_gems, "bmm_out", None)
        if not callable(bmm_out):
            raise NotImplementedError("MHC projection requires public FlagGems bmm_out")
        # If this raises "incompatible matrix dimensions", suspect a stale
        # _cached_bf16_contiguous entry first (see [BUGFIX] in docstring).
        projection = torch.empty(
            (num_tokens, hc_mult3), dtype=torch.bfloat16, device=device
        )
        bmm_out(
            residual.unsqueeze(0),
            fn_broadcast_bf16.t().unsqueeze(0),
            out=projection.unsqueeze(0),
        )
        gemm_out = projection  # bf16, cast to fp32 in-register in the kernel

    residual_out = torch.empty(
        num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=device
    )
    post_mix = torch.empty(num_tokens, hc_mult, dtype=torch.float32, device=device)
    comb_mix = torch.empty(
        num_tokens, hc_mult * hc_mult, dtype=torch.float32, device=device
    )
    layer_input = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )

    common_args = (
        gemm_out,
        fn_broadcast_bf16,
        hc_scale,
        hc_base,
        residual,
        norm_weight,
        post_mix,
        comb_mix,
        layer_input,
        residual_out,
        num_tokens,
        residual.stride(0),
        residual.stride(1),
        residual_out.stride(0),
        residual_out.stride(1),
        residual_out.stride(2),
        layer_input.stride(0),
        layer_input.stride(1),
        hidden_size,
    )
    common_kwargs = dict(
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_eps=norm_eps,
        FUSE=fuse,
        HC_MULT3=hc_mult3,
    )

    if num_tokens <= _SINGLE_BLOCK_MAX_TOKENS and hidden_size <= _SINGLE_BLOCK_MAX_H:
        # BLOCK_H for the single-block kernel must be next_pow2(hidden_size)
        # (the whole row has to fit in one block). Both the hardcoded table
        # and the fallback config compute it this same way, so this assert
        # is a sanity check against a stale/miscopied hardcoded entry -- it
        # is not expected to ever fire for a fallback-sourced config.
        block_h = triton.next_power_of_2(hidden_size)
        assert block_h_cfg == block_h, (
            f"hardcoded BLOCK_H={block_h_cfg} for (num_tokens={num_tokens}, "
            f"hidden_size={hidden_size}) does not match required "
            f"next_pow2(hidden_size)={block_h}; the config table entry is "
            f"stale or was copied for the wrong kernel variant."
        )
        mhc_pre_broadcast_single_block_kernel[(num_tokens,)](
            *common_args,
            **common_kwargs,
            BLOCK_H=block_h,
            BLOCK_C=block_c,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        mhc_pre_broadcast_fused_kernel_hc_mult_4[(num_tokens,)](
            *common_args,
            **common_kwargs,
            BLOCK_H=block_h_cfg,
            BLOCK_C=block_c,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return (
        residual_out,
        post_mix.unsqueeze(-1),
        comb_mix.view(num_tokens, hc_mult, hc_mult),
        layer_input,
    )
