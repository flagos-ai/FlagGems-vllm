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

"""Ascend KDA prefill kernels with chunk-major workspaces.

The raw-gate ``chunk_kda`` entry can fuse preparation with the Gram products
and fuse state propagation with output. This avoids materializing a K x V
state for every chunk. Other inputs use the existing forward paths.

* TLE path (``ascend_chunk_kda_fwd_infer``): three kernels mirroring the
  fla-npu AscendC ``aclnnChunkKdaFwdV2`` chain -- Prepare (gate cumsum +
  intra-chunk Gram matrices + triangular inverse + workspace pack), FwdH (the
  serial 3-dot chunk recurrence) and Finalize (the fully chunk-parallel
  ``o = scale*qg@h + Aqk@v_new``).  All intermediates are chunk-major, so each
  chunk-head is one contiguous 8-48 KiB burst instead of BT strided rows.
* Triton fallback (the generic ``chunk_kda``/``chunk_kda_fwd`` entries):
  portable plain-Triton kernels shared verbatim with
  ``flaggems_vllm.ops.FLA.chunk_kda``.  Used when TLE is unavailable or the
  chunk-major h buffer would exceed its budget.  Only the public generic
  entries are called, never the ``*_infer_*`` wrappers.

``chunk_kda`` validates inputs first, then dispatches: TLE when
available, and Triton otherwise. Set ``FLAGGEMS_CHUNK_KDA_BACKEND`` to
``tle`` or ``triton`` to force a backend; the default is ``auto``.

The 910 and 950 (A5) builds share this file.  The bandwidth/timing numbers
quoted below were measured on Ascend950DT; the structure is arch-independent
(chunk-major workspaces, BT=64, FwdH/Finalize split), and the choices that do
depend on the part -- the AIV core count behind the grid cap, the h-buffer
budget, and the UB-driven ``BV`` -- are all taken from runtime queries or
module constants that match 910B as well.  Slice extraction prefers FlagTree's
``tle.dsa`` and falls back to the stock triton-ascend extension API, so the
same kernels run on both toolchains.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from flaggems_vllm.ops.FLA.chunk_gla import chunk_gla_fwd_o_gk
from flaggems_vllm.ops.FLA.chunk_kda import (
    _kda_gate_chunk_cumsum_kernel,
    _validate_chunk_kda_inputs,
)
from flaggems_vllm.ops.FLA.chunk_kda import chunk_kda as _generic_chunk_kda
from flaggems_vllm.ops.FLA.chunk_kda import chunk_kda_fwd as _generic_chunk_kda_fwd
from flaggems_vllm.ops.FLA.chunk_kda import (
    chunk_kda_fwd_with_cumulative_g as _generic_chunk_kda_fwd_with_cumulative_g,
)
from flaggems_vllm.ops.FLA.chunk_kda import (
    chunk_kda_with_fused_gate_fwd as _generic_chunk_kda_with_fused_gate_fwd,
)
from flaggems_vllm.ops.FLA.chunk_kda import fused_kda_gate as _generic_fused_kda_gate
from flaggems_vllm.ops.FLA.chunk_kda_with_fused_gate import _norm_rows
from flaggems_vllm.ops.FLA.solve_tril import solve_tril
from flaggems_vllm.ops.FLA.utils import tensor_cache
from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda_scaled_dot_kkt_fwd import (
    chunk_kda_scaled_dot_kkt_fwd,
)
from flaggems_vllm.runtime.backend._ascend.FLA.fused_kda_gate_beta import (
    _fused_kda_gate_beta as _fused_gate_beta_impl,
)
from flaggems_vllm.runtime.backend._ascend.FLA.fused_kda_gate_beta import (
    fused_kda_gate_beta,
)
from flaggems_vllm.runtime.backend._ascend.FLA.recompute_w_u_fwd import (
    recompute_w_u_fwd as _staged_recompute_w_u_fwd,
)
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

logger = logging.getLogger(__name__)


# The kernels below need exactly two slice primitives. FlagTree provides them
# as ``tle.dsa.extract_slice`` / ``insert_slice``; stock triton-ascend ships the
# same two ops (same offsets/sizes/strides signature, verified equivalent on a
# sequential cumsum) under ``triton.language.extra.cann.extension``. Prefer TLE
# when present so FlagTree behaviour is unchanged, and fall back to the
# extension API so a stock triton-ascend build runs these kernels too instead of
# dropping to the portable Triton path.
_extract_slice = None
_insert_slice = None
_SLICE_SOURCE = "none"

if has_triton_tle(3, 5, 0):
    try:
        import triton.experimental.tle as tle

        _extract_slice = tle.dsa.extract_slice
        _insert_slice = tle.dsa.insert_slice
        _SLICE_SOURCE = "tle"
    except (ImportError, AttributeError):
        tle = None
else:
    tle = None

if _extract_slice is None:
    try:
        from triton.language.extra.cann.extension import extract_slice as _extract_slice
        from triton.language.extra.cann.extension import insert_slice as _insert_slice

        _SLICE_SOURCE = "cann_extension"
    except ImportError:
        _extract_slice = None
        _insert_slice = None

HAS_TLE_KDA = _extract_slice is not None

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate",
    "fused_kda_gate_beta",
]


@tensor_cache
def _prepare_chunk_indices(cu_seqlens, chunk_size):
    """Build varlen chunk metadata on the host, then copy it to the device."""
    offsets = cu_seqlens.tolist()
    counts = [
        triton.cdiv(end - start, chunk_size) for start, end in zip(offsets, offsets[1:])
    ]
    total = sum(counts)
    indices = torch.empty((total, 2), dtype=cu_seqlens.dtype, device=cu_seqlens.device)
    if total:
        host = np.empty((total, 2), dtype=np.int64)
        position = 0
        for seq, count in enumerate(counts):
            host[position : position + count, 0] = seq
            host[position : position + count, 1] = np.arange(count)
            position += count
        indices.copy_(torch.from_numpy(host))
    return indices


# =============================================================================
# Shared helpers
# =============================================================================

RCP_LN2 = 1.4426950216
MAX_GRID_BLOCKS = 32768

# Internal chunk width for the Ascend kernels. The caller-visible chunk_size
# stays 16 (the cross-backend contract); only the tile the Ascend kernels walk
# is widened, which is safe because both the intra and state kernels recompute
# everything they need per tile from q/k/g rather than from a BT=16 layout.
#
# BT trades the serial chunk recurrence against the factored-decay range:
# the gate span grows ~linearly in BT, and Aqk/Akk operands are cast to bf16
# (8 mantissa bits) for tl.dot. A single chunk-wide midpoint anchor keeps
# that span bit-exact through BT=32 but goes non-finite at BT=64 (3.5M-17.8M
# non-finite outputs, see tools/_kda_bt64_subblock_math_check.py for a CPU
# repro). _ascend_kda_fwd_intra_kernel splits BT=64 into two 32-row
# sub-blocks, each rebased on its own local midpoint (mirrors
# AscendC arch35's 32-row score reference span -- see
# flash-linear-attention-npu/.../chunk_kda_fwd_prepare.h ScoreRefToken), which
# keeps every span within the BT=32 bit-exact envelope while still scanning
# in 64-row steps. Verified on Ascend950DT (tools/_kda_bt_accuracy.py: 0
# non-finite at BT=64 with the split, vs. NaN across all 4 harness shapes
# without it) and faster throughout (tools/_kda_shape_bench.py chunk, us):
#   T=8192  H=24 seq=2   BT=32 2632.7   BT=64 2239.2   (1.18x)
#   T=16384 H=12 seq=4   BT=32 2655.5   BT=64 2241.1   (1.18x)
#   T=24576 H=6  seq=8   BT=32 2010.5   BT=64 1700.7   (1.18x)
#   T=32768 H=24 seq=2   BT=32 10667.6  BT=64 8915.1   (1.20x)
#
# This build defaults to BT=32 rather than 64: 910B exposes 192 KiB of UB per
# AIV core (950 has more), and the Prepare kernel's live tiles at BT=64/K=128
# need ~224 KiB, so bishengir rejects it with "ub overflow, requires 1839104
# bits while 1572864 bits available".  BT=32 halves every tile and compiles,
# and it is also the width the split anchor above was derived from, so it
# stays inside the bit-exact decay envelope without needing the two-band
# rebasing at all.  Set FLAGGEMS_ASCEND_KDA_BT=64 on a part with a larger UB.
_ASCEND_BT = 32
_ASCEND_BT_ENV = "FLAGGEMS_ASCEND_KDA_BT"
# The fused-gate entry is the only caller that opts into the wider 64-row tile
# (accuracy-gated by the fused op's own test matrix). The flag is a context
# switch around its internal forward call; every other caller keeps BT=32.
_FUSED_BT_CTX: list[bool] = [False]


def _ascend_chunk_width(k: int | None = None, v: int | None = None) -> int:
    """Chunk width the Ascend KDA kernels tile with (override for tuning).

    K=V<=64 defaults to BT=64: the Gram kernel's cross-band exponent is now
    folded into one ``exp2(anchor1 - g_c)`` so it no longer underflows at
    BT=64 for saturated gates (the fp16 dense_512 / prod_tp16_4096_k64 drift
    was a fp32 underflow in the old ``exp2(a1-a0)`` factor, not bf16 dot
    rounding).  On the 910B4-1 this takes [1,8192,8,64] fp16 from 5.32 ms to
    3.32 ms for both plain and cumulative-gate forward while the full 910B
    accuracy matrix passes.  K or V > 64 keeps 32 because the prepare kernel's
    live tiles at BT=64/K=128 overflow the 192 KiB UB of the 910B AIV.
    """
    if _FUSED_BT_CTX[0]:
        return 64
    raw = os.environ.get(_ASCEND_BT_ENV)
    if raw:
        try:
            val = int(raw)
        except ValueError:
            val = _ASCEND_BT
        # The intra kernel evaluates the Gram matrices in two BT//2 sub-blocks;
        # sub-blocks below 16 rows cannot feed tl.dot, so 16 is no longer a
        # valid internal width (it maps back to the default).
        return val if val in (32, 64) else _ASCEND_BT
    if k is not None and v is not None and k <= 64 and v <= 64:
        return 64
    return _ASCEND_BT


# Neumann truncation order for (I+L)^-1 in _ascend_kda_fwd_intra_kernel.
# L (our b_Akk) is strictly lower triangular, so L^BT == 0 and the series
# terminates exactly; truncation error is the only error source, bounded by
# ||L||^(stage_order+1) / (1-||L||). The doubling scheme (I-L, +Ai@L2,
# +Ai@L4, +Ai@L8) reaches effective order 1/3/7/15 at stage 0/1/2/3.
#
# tools/_kda_neumann_order_check.py measured max||L||_2 under our actual
# safe-gate distribution (q/k/v/g/beta matching tools/_kda_shape_bench.py):
# ~0.02-0.025 across BT in {16,32,64} and a beta-stress sweep. At that norm
# the *stage-0* remainder bound (||L||^2/(1-||L||), the r=1 case) is already
# ~4-6e-4, an order of magnitude below bf16 eps (~3.9e-3), so stage 0 (I-L,
# 0 extra dots) was tried against the 3-stage default on Ascend950DT:
#   tools/_kda_bt_accuracy.py: identical max_abs/state max_abs at every BT
#   and shape (0 non-finite either way) -- no measurable accuracy loss.
#   tools/test_kda_vs_vllm_ascend.py: 15/15 correct; chunk_kda speedup vs
#   AscendC improved at every shape (T=8192/16384/24576: 1.37-1.41x ->
#   1.50-1.55x; T=32768: 0.41x -> 0.45x).
# The 950 build defaults to 0 extra dots.  This build keeps the *full* 3-stage
# doubling (effective order 15) instead, because the accuracy contract here is
# tighter than that harness distribution allows: on the repo's own chunk_kda
# test inputs (``torch.rand`` q/k/v, ``torch.randn`` g/beta, ``exp(A_log)`` up
# to 16) ||L|| is large enough that the stage-0 remainder is visible.  Measured
# on the dense case of tests/test_FLA/test_chunk_kda.py (o abs err / ht rel
# err): stage 0 -> 4.5e-2 / 3.8e-1 (fails), stage 1 -> 1.9e-2 / 1.3e-1
# (fails), stage 2 -> 9.8e-4 / 4.8e-3 (only just inside the 5e-3 limit),
# stage 3 -> 4.9e-4 / 1.0e-3 (comfortable).  This also matches the accuracy of
# the previous 910 TLE path, which always ran the full doubling.
#
# Extra dots are cheap here relative to the serial state scan, and the stages>0
# path uses _ascend_kda_fwd_gram_kernel (the two-band form that keeps every
# decay span inside the BT=32 bit-exact envelope).  Lower it only for a
# distribution whose ||L|| has been verified small.
_ASCEND_NEUMANN_STAGES = 3
_ASCEND_NEUMANN_STAGES_ENV = "FLAGGEMS_ASCEND_KDA_NEUMANN_STAGES"


def _ascend_neumann_stages() -> int:
    """Doubling stages for the (I+L)^-1 Neumann series (override for tuning)."""
    raw = os.environ.get(_ASCEND_NEUMANN_STAGES_ENV)
    if not raw:
        return _ASCEND_NEUMANN_STAGES
    try:
        val = int(raw)
    except ValueError:
        return _ASCEND_NEUMANN_STAGES
    return val if val in (0, 1, 2, 3) else _ASCEND_NEUMANN_STAGES


# The state scan used to carry an experimental ``tl.range(num_stages=...)``
# switch.  Measured on Ascend950DT with T=32768 H=24 (tools/_kda_shape_bench.py)
# num_stages 0/1/2/3 all gave the same 3.14 ms state-kernel time, i.e. the
# triton-ascend backend does not software-pipeline this loop (matching the
# category note "program 闂傚倸鍊搁崐鑽ゆ崲濠靛牏绠斿鑸靛姈閻撳倻鈧箍鍎遍幊搴ｇ礊瀹€鍕厪闁糕剝娲濈€氭獪m_stages 闂備礁鎼崯鐗堟叏閻㈢鐤?).  It was removed rather
# than kept as a dead knob.
#
# The state kernel is split into two kernels, mirroring fla-npu's AscendC
# ``aclnnChunkKdaFwdV2`` chain (Prepare -> ChunkFwdH -> ChunkKdaFwdFinalize):
# the serial chunk scan (_ascend_kda_fwd_state_kernel) only carries the true
# recurrence (3 dots/chunk), while the o = qg@h + Aqk@v_new half runs in a
# fully chunk-parallel kernel (_ascend_kda_fwd_output_kernel, 2 dots/chunk).
# FLAGGEMS_ASCEND_KDA_FUSED_STATE=1 forces the portable chunk-at-a-time Triton
# path instead (A/B measurement; also the memory fallback below).
_FUSED_STATE_ENV = "FLAGGEMS_ASCEND_KDA_FUSED_STATE"


def _ascend_fused_state() -> bool:
    """Use the fused state+output scan instead of FwdH + Finalize."""
    return os.environ.get(_FUSED_STATE_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "off",
        "no",
    )


# Budget for the chunk-major h buffer Finalize consumes.  h is [chunks, HV, K,
# V] bf16: 402 MiB for the T=32768 H=24 case, the same intermediate the AscendC
# V2 chain materializes.  Above this budget the portable chunk-at-a-time Triton
# path runs instead so an unexpectedly large (shape, head count) combination
# cannot OOM the device.
_H_BUDGET_ENV = "FLAGGEMS_ASCEND_KDA_H_BUDGET_MB"
_H_BUDGET_MB = 4096


def _ascend_h_budget_bytes() -> int:
    raw = os.environ.get(_H_BUDGET_ENV)
    if not raw:
        return _H_BUDGET_MB << 20
    try:
        val = int(raw)
    except ValueError:
        return _H_BUDGET_MB << 20
    return max(val, 0) << 20


_BACKEND_ENV = "FLAGGEMS_CHUNK_KDA_BACKEND"
_BACKEND_ALIASES = {
    "auto": "auto",
    "tle": "tle",
    "generic_tle": "tle",
    "triton": "triton",
    "triton_fuse": "triton",
}


def _chunk_kda_backend() -> str:
    """``tle`` unless the caller asked for the portable Triton pipeline.

    ``FLAGGEMS_CHUNK_KDA_BACKEND`` is the backend-specific switch; the
    cross-platform ``FG_KDA_BACKEND`` vLLM users already know is accepted as
    an alias so an A/B does not have to learn a second name.  The specific
    variable wins when both are set.
    """
    value = ""
    for name in (_BACKEND_ENV, "FG_KDA_BACKEND"):
        value = os.environ.get(name, "").strip().lower()
        if value:
            break
    value = value or "auto"
    try:
        return _BACKEND_ALIASES[value]
    except KeyError as exc:
        choices = ", ".join(sorted(_BACKEND_ALIASES))
        raise ValueError(
            f"invalid {_BACKEND_ENV}={value!r}; expected one of: {choices}"
        ) from exc


# The AscendC/TLE kernels tile the head dimension inside the AIV UB.  At K=128
# the state kernel asks bishengir for 2 MiB of UB (192 KiB available) and the
# whole kernel is rejected ("ub overflow, requires 2097152 bits while 1572864
# bits available"), so K/V=128 shapes take the portable Triton pipeline instead
# of failing to compile.  K=64 stays on the fast path.
# The state kernel itself has a per-shape BV policy that keeps K = V = 128
# inside the 910B4 UB budget (it runs the wide tiles single-buffered and
# measured 4.98 ms at (1, 8192, 8, 128, 128)), and the whole TLE pipeline
# (intra + output kernels) compiles at that width.
_TLE_MAX_HEAD_DIM = 64

# K = V = 128 runs the TLE chain too once the token axis is long enough to
# amortise its larger per-launch working set: the wide tiles are
# single-buffered (``_pick_bv``) and at 512 tokens they lose to the portable
# pipeline (0.83 ms vs 0.73 ms measured), while at 8192 they win by ~2x
# (4.53 ms vs 8.70 ms fp16, 3.93 ms vs 8.70 ms bf16 on 910B4-1).  The
# threshold keeps short rows on the portable path.
_TLE_WIDE_HEAD_DIM = 128
_TLE_WIDE_MIN_TOKENS = 2048


def _tle_head_dims_ok(k: torch.Tensor, v: torch.Tensor, t: int | None = None) -> bool:
    kd, vd = k.shape[-1], v.shape[-1]
    if kd <= _TLE_MAX_HEAD_DIM and vd <= _TLE_MAX_HEAD_DIM:
        return True
    if kd > _TLE_WIDE_HEAD_DIM or vd > _TLE_WIDE_HEAD_DIM:
        return False
    return t is not None and t >= _TLE_WIDE_MIN_TOKENS


@triton.jit
def exp2(x):
    return tl.math.exp2(x.to(tl.float32))


@triton.jit
def _block_mul_lower(a00, a10, a11, b00, b10, b11):
    """Product of two block lower-triangular [2H, 2H] matrices.

    A = [[a00, 0], [a10, a11]], B likewise; returns (c00, c10, c11) with
    c10 = a10@b00 + a11@b10.  fp32 in/out, bf16 operands for the dots.
    """
    c00 = tl.dot(a00.to(tl.bfloat16), b00.to(tl.bfloat16), out_dtype=tl.float32)
    c11 = tl.dot(a11.to(tl.bfloat16), b11.to(tl.bfloat16), out_dtype=tl.float32)
    c10 = tl.dot(a10.to(tl.bfloat16), b00.to(tl.bfloat16), out_dtype=tl.float32)
    c10 += tl.dot(a11.to(tl.bfloat16), b10.to(tl.bfloat16), out_dtype=tl.float32)
    return c00, c10, c11


# =============================================================================
# TLE path -- default when available
# =============================================================================

if HAS_TLE_KDA:
    # Bind the resolved primitives to module-level names so the @triton.jit
    # kernels below capture them as globals regardless of which source
    # (FlagTree TLE or the cann extension) provided them.
    extract_slice = _extract_slice
    insert_slice = _insert_slice

    # =================================================================
    # Workspace layouts -- all chunk-major, mirroring the AscendC V2
    # chain's (`aclnnChunkKdaFwdV2`: Prepare -> ChunkFwdH ->
    # ChunkKdaFwdFinalize) internal tensors.
    #
    # ``gid`` is the canonical chunk id: sequence-major for varlen (the row
    # index into ``chunk_indices``), ``i_n * NT + i_t`` for dense.
    #
    #   ws       [NC, HV, BT, 3K]  bf16   : w | kg | qg
    #   Aqk      [NC, HV, BT, BT]  bf16
    #   Akk      [NC, HV, BT, BT]  bf16   : (I+L)^-1, already applied
    #   g_out    [B, NC*BT, HV, K] fp32   : chunk-local gate cumsum (FwdH reads
    #                                      only each chunk's last row)
    #   v_new    [NC, HV, BT, V]   bf16
    #   h_buf    [NC, HV, K, V]    bf16   : state at the *start* of the chunk
    #
    # Chunk-major matters.  The old token-major form stored one chunk-head as
    # BT x (BT*2 B) rows strided by HV*BT (Aqk/Akk) and BT x (256 B) rows
    # strided by HV*3K (ws); the serial scan's profiler ratios were
    # MTE2 49% / scalar 36% and almost no MAC, i.e. it was paying for exactly
    # those short strided bursts.  Here each chunk-head is one contiguous
    # 8 KiB (Aqk/Akk) / 48 KiB (ws) / 16 KiB (v_new) / 32 KiB (h) object,
    # matching AscendC's chunk-major h/w/A workspaces.
    # =================================================================

    def _pick_bv(K: int, V: int) -> int:
        # The chunk recurrence is serial, so BV decides how many waves of
        # programs each pay the full per-chunk dot chain: the grid is
        # (V/BV, N*HV). Taking BV = V runs that chain once per (sequence, head)
        # instead of 2x at BV=64. Measured on the T=24576 H=12 D=128 Ascend950DT
        # prefill: 5.66 ms (BV=32), 4.38 ms (BV=64), 3.90 ms (BV=128).
        if K <= 128:
            return min(V, 128)
        return 32

    # ------------------------------------------------------------------
    # Kernel 1: gate cumsum + intra-chunk grans + triangular inverse +
    # workspace packing.  Parallel over (chunk, head).
    #
    # Mirrors AscendC arch35 Prepare: both Gram matrices share their right
    # operand, and the gate decay is applied *after* the dot as the
    # [BT, BT] elementwise factor exp2(gc_i - gc_j) instead of being folded
    # into the bf16 operands.  On the causal half gc_i - gc_j <= 0, so the
    # factor is in [0, 1]: no bf16/fp32 overflow, no per-32-row re-basing,
    # and only two dots (q@k^T, k@k^T) per chunk instead of the six the
    # sub-block factored form needed at BT=64.
    # ------------------------------------------------------------------
    @triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
    @triton.jit(do_not_specialize=["T"])
    def _ascend_kda_fwd_prep_kernel(
        q,
        k,
        g,
        beta,
        ws,
        g_out,
        chunk_offsets,
        A_log,
        dt_bias,
        lower_bound,
        g_scale,
        l2norm_eps,
        cu_seqlens,
        chunk_indices,
        T,
        NC,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        CPT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        GATE_MODE: tl.constexpr,
        PRE_SIGMOID_BETA: tl.constexpr,
    ):
        i_tc, i_bh = tl.program_id(0), tl.program_id(1)
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)

        for c in range(CPT):
            i_tg = i_tc * CPT + c
            if i_tg < NC:
                if IS_VARLEN:
                    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
                    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int32)
                    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                    T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
                    if (i_bh == 0) & (i_t == 0):
                        tl.store(chunk_offsets + i_n, i_tg)
                else:
                    i_t = i_tg
                    bos = i_bh // HV * T

                if i_t * BT < T:
                    p_q = q + (bos * H + i_h).to(tl.int64) * K
                    p_k = k + (bos * H + i_h).to(tl.int64) * K
                    p_g = g + (bos * HV + i_hv).to(tl.int64) * K
                    p_g_out = g_out + (bos * HV + i_hv).to(tl.int64) * K
                    p_beta = beta + bos * HV + i_hv
                    p_ws = ws + (i_tg.to(tl.int64) * HV + i_hv) * BT * 3 * K

                    o_i = tl.arange(0, BT)
                    o_c = i_t * BT + o_i
                    m_c = o_c < T
                    o_k = tl.arange(0, K)

                    ptrs_qk = o_c[:, None] * (H * K) + o_k[None, :]
                    ptrs_g = o_c[:, None] * (HV * K) + o_k[None, :]
                    b_q = tl.load(p_q + ptrs_qk, mask=m_c[:, None], other=0.0)
                    b_k = tl.load(p_k + ptrs_qk, mask=m_c[:, None], other=0.0)
                    b_g = tl.load(p_g + ptrs_g, mask=m_c[:, None], other=0.0).to(
                        tl.float32
                    )

                    b_qf = b_q.to(tl.float32)
                    b_kf = b_k.to(tl.float32)
                    b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
                    b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)

                    if GATE_MODE == 0:
                        # Raw vLLM gate: activation happens here, from A_log,
                        # dt_bias and lower_bound supplied by the caller.
                        b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)
                        b_bias = tl.load(dt_bias + i_hv * K + o_k).to(tl.float32)
                        b_g = b_g + b_bias[None, :]
                        b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
                        b_gc = tl.cumsum(b_g, axis=0)
                    elif GATE_MODE == 1:
                        # ``chunk_kda_fwd`` hands over the already-activated
                        # per-token log gate: only the log2 rescale and the
                        # chunk-local cumsum are left to do.
                        b_gc = tl.cumsum(b_g * g_scale, axis=0)
                    else:
                        # ``chunk_kda_fwd_with_cumulative_g`` hands over a
                        # 16-token local cumsum, already in log2 units.  Re-base
                        # it onto BT by adding every earlier 16-row block's
                        # total: BT is a multiple of 16, so this is exactly the
                        # coarser cumsum with no extra rounding of its own.
                        b_gc = b_g
                        b_rebase = tl.zeros((K,), dtype=tl.float32)
                        for _e in tl.static_range(BT // 16):
                            b_lo = _e * 16
                            b_in = (o_i >= b_lo) & (o_i < b_lo + 16)
                            b_gc = tl.where(
                                b_in[:, None], b_gc + b_rebase[None, :], b_gc
                            )
                            b_rebase += tl.sum(
                                tl.where(o_i[:, None] == b_lo + 15, b_g, 0.0), 0
                            )

                    if IS_VARLEN:
                        tl.store(
                            p_g_out + o_c[:, None] * (HV * K) + o_k[None, :],
                            b_gc,
                            mask=m_c[:, None],
                        )
                    else:
                        tl.store(
                            p_g_out + o_c[:, None] * (HV * K) + o_k[None, :],
                            b_gc,
                        )

                    if PRE_SIGMOID_BETA:
                        # vLLM's forward entries hand over ``sigmoid(beta)``.
                        b_beta = tl.load(p_beta + o_c * HV, mask=m_c, other=0.0).to(
                            tl.float32
                        )
                    else:
                        b_beta = tl.sigmoid(
                            tl.load(p_beta + o_c * HV, mask=m_c, other=0.0).to(
                                tl.float32
                            )
                        )
                    ptrs_ws = o_i[:, None] * (3 * K) + o_k[None, :]
                    b_k3 = b_kf * b_k_rstd[:, None]
                    b_q3 = b_qf * b_q_rstd[:, None]
                    last_local = tl.minimum(BT, T - i_t * BT) - 1
                    b_gn = tl.sum(tl.where(o_i[:, None] == last_local, b_gc, 0.0), 0)
                    b_w_val = b_k3 * b_beta[:, None] * exp2(b_gc)
                    b_kg_val = b_k3 * tl.where(
                        m_c[:, None], exp2(b_gn[None, :] - b_gc), 0.0
                    )
                    b_qg_val = b_q3 * exp2(b_gc)
                    tl.store(p_ws + ptrs_ws, b_w_val.to(ws.dtype.element_ty))
                    tl.store(p_ws + ptrs_ws + K, b_kg_val.to(ws.dtype.element_ty))
                    tl.store(
                        p_ws + ptrs_ws + 2 * K,
                        b_qg_val.to(ws.dtype.element_ty),
                    )

    @triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
    @triton.jit(do_not_specialize=["T"])
    def _ascend_kda_fwd_gram_kernel(
        q,
        k,
        g_out,
        beta,
        Aqk,
        Akk,
        chunk_indices,
        scale,
        l2norm_eps,
        cu_seqlens,
        T,
        NC,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        CPT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        NEUMANN_STAGES: tl.constexpr,
        PRE_SIGMOID_BETA: tl.constexpr,
    ):
        i_tc, i_bh = tl.program_id(0), tl.program_id(1)
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)

        for c in range(CPT):
            i_tg = i_tc * CPT + c
            if i_tg < NC:
                if IS_VARLEN:
                    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
                    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int32)
                    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                    T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
                else:
                    i_t = i_tg
                    bos = i_bh // HV * T

                if i_t * BT < T:
                    p_q = q + (bos * H + i_h).to(tl.int64) * K
                    p_k = k + (bos * H + i_h).to(tl.int64) * K
                    p_g_out = g_out + (bos * HV + i_hv).to(tl.int64) * K
                    p_beta = beta + bos * HV + i_hv
                    p_Aqk = Aqk + (i_tg.to(tl.int64) * HV + i_hv) * BT * BT
                    p_Akk = Akk + (i_tg.to(tl.int64) * HV + i_hv) * BT * BT

                    o_i = tl.arange(0, BT)
                    o_c = i_t * BT + o_i
                    m_c = o_c < T
                    o_k = tl.arange(0, K)

                    ptrs_qk = o_c[:, None] * (H * K) + o_k[None, :]
                    ptrs_g = o_c[:, None] * (HV * K) + o_k[None, :]
                    b_qf = tl.load(p_q + ptrs_qk, mask=m_c[:, None], other=0.0).to(
                        tl.float32
                    )
                    b_kf = tl.load(p_k + ptrs_qk, mask=m_c[:, None], other=0.0).to(
                        tl.float32
                    )
                    b_gc = tl.load(p_g_out + ptrs_g, mask=m_c[:, None], other=0.0)
                    b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
                    b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)
                    if PRE_SIGMOID_BETA:
                        b_beta = tl.load(p_beta + o_c * HV, mask=m_c, other=0.0).to(
                            tl.float32
                        )
                    else:
                        b_beta = tl.sigmoid(
                            tl.load(p_beta + o_c * HV, mask=m_c, other=0.0).to(
                                tl.float32
                            )
                        )

                    HALF: tl.constexpr = BT // 2
                    # Midpoint of each band's valid part (AscendC gRef).
                    b_valid = tl.minimum(BT, T - i_t * BT)
                    a0_row = tl.minimum(b_valid, HALF) // 2
                    a1_row = tl.where(
                        b_valid > HALF,
                        (HALF + tl.minimum(b_valid, BT)) // 2,
                        a0_row,
                    )
                    in_sb0 = o_i[:, None] < HALF
                    in_sb1 = ~in_sb0
                    b_anchor0 = tl.sum(tl.where(o_i[:, None] == a0_row, b_gc, 0.0), 0)[
                        None, :
                    ]
                    b_anchor1 = tl.sum(tl.where(o_i[:, None] == a1_row, b_gc, 0.0), 0)[
                        None, :
                    ]

                    b_reb0 = b_gc - b_anchor0
                    b_reb1 = b_gc - b_anchor1
                    b_gq0 = tl.where(m_c[:, None] & in_sb0, exp2(b_reb0), 0.0)
                    b_gk0 = tl.where(m_c[:, None] & in_sb0, exp2(-b_reb0), 0.0)
                    b_gq1 = tl.where(m_c[:, None] & in_sb1, exp2(b_reb1), 0.0)
                    # The band-1 right factor exp2(a1 - g) is also exactly
                    # the band-1 -> band-0 cross factor.  Keeping it
                    # un-gated by ``in_sb1`` lets one dot cover both.
                    b_gk1 = tl.where(m_c[:, None], exp2(b_anchor1 - b_gc), 0.0)
                    b_qg0_t = (b_qf * b_gq0).to(tl.bfloat16)
                    b_qg1_t = (b_qf * b_gq1).to(tl.bfloat16)
                    b_kg0_t = tl.trans((b_kf * b_gk0).to(tl.bfloat16))
                    b_kg1_t = tl.trans((b_kf * b_gk1).to(tl.bfloat16))
                    b_kq0_t = (b_kf * b_gq0).to(tl.bfloat16)
                    b_kq1_t = (b_kf * b_gq1).to(tl.bfloat16)

                    b_Aqk = tl.dot(b_qg0_t, b_kg0_t, out_dtype=tl.float32)
                    b_Aqk += tl.dot(b_qg1_t, b_kg1_t, out_dtype=tl.float32)
                    b_Akk = tl.dot(b_kq0_t, b_kg0_t, out_dtype=tl.float32)
                    b_Akk += tl.dot(b_kq1_t, b_kg1_t, out_dtype=tl.float32)

                    m_Aqk = o_i[:, None] >= o_i[None, :]
                    m_Akk = o_i[:, None] > o_i[None, :]
                    m_I = o_i[:, None] == o_i[None, :]

                    b_Aqk = b_Aqk * b_q_rstd[:, None] * b_k_rstd[None, :]
                    b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
                    tl.store(
                        p_Aqk + o_i[:, None] * BT + o_i[None, :],
                        b_Aqk.to(Aqk.dtype.element_ty),
                    )
                    b_Akk = b_Akk * b_k_rstd[:, None] * b_k_rstd[None, :]
                    b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

                    b_Ai = m_I.to(tl.float32) - b_Akk
                    if NEUMANN_STAGES >= 1:
                        b_L = b_Akk.to(tl.bfloat16)
                        b_L2 = tl.dot(b_L, b_L, out_dtype=tl.float32).to(tl.bfloat16)
                        b_Ai = b_Ai + tl.dot(
                            b_Ai.to(tl.bfloat16), b_L2, out_dtype=tl.float32
                        )
                        if NEUMANN_STAGES >= 2:
                            b_L4 = tl.dot(b_L2, b_L2, out_dtype=tl.float32).to(
                                tl.bfloat16
                            )
                            b_Ai = b_Ai + tl.dot(
                                b_Ai.to(tl.bfloat16), b_L4, out_dtype=tl.float32
                            )
                            if NEUMANN_STAGES >= 3:
                                b_L8 = tl.dot(b_L4, b_L4, out_dtype=tl.float32).to(
                                    tl.bfloat16
                                )
                                b_Ai = b_Ai + tl.dot(
                                    b_Ai.to(tl.bfloat16),
                                    b_L8,
                                    out_dtype=tl.float32,
                                )
                    tl.store(
                        p_Akk + o_i[:, None] * BT + o_i[None, :],
                        b_Ai.to(Akk.dtype.element_ty),
                    )

    # ------------------------------------------------------------------
    # Kernel 1b: Gram via causal prefix bands (AscendC arch35 layout).
    #
    # The AscendC prepare cube does not build full BT x BT Gram matrices from
    # a rank decomposition.  It stages Q+/K+/K- prefixes in L1 with
    # GM(ND)->L1(zN) `Nd2Nz` copies and issues one `[2*16,128] @ [128,N]`
    # MMAD per 16-row band, so each row block only touches its causal prefix.
    # The full-tile kernel above instead issues six 64x64 dots (3 rank terms
    # x 2 matrices), i.e. ~4.8x the MACs of the prefix form, and needs seven
    # [64,128] panels live in UB.
    #
    # This kernel keeps the two 32-row bands, but each band only multiplies
    # its causal prefix, so the six dots become one `[32,128] @ [128,32]`
    # (band 0) and two more for band 1 (prefix 0 and prefix 1).  MACs drop to
    # 1/4 and the panels to 7 x [32,128] bf16 (56 KiB), which fits UB without
    # the UB-side ND->zN staging overflow that blocked the L1-resident
    # variant.  With NEUMANN_STAGES == 0 (the default) the inverse is exactly
    # I - L, so the four output quadrants are stored directly and no 64x64
    # reassembly is needed.  NEUMANN_STAGES > 0 still uses the full kernel.
    # ------------------------------------------------------------------
    @triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
    @triton.jit(do_not_specialize=["T"])
    def _ascend_kda_fwd_gram_prefix_kernel(
        q,
        k,
        g_out,
        beta,
        Aqk,
        Akk,
        chunk_indices,
        scale,
        l2norm_eps,
        cu_seqlens,
        T,
        NC,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        CPT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        PRE_SIGMOID_BETA: tl.constexpr,
    ):
        i_tc, i_bh = tl.program_id(0), tl.program_id(1)
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)
        HALF: tl.constexpr = BT // 2

        for c in range(CPT):
            i_tg = i_tc * CPT + c
            if IS_VARLEN:
                i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
                i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
            else:
                i_t = i_tg
                bos = i_bh // HV * T

            if i_t * BT < T:
                p_q = q + (bos * H + i_h).to(tl.int64) * K
                p_k = k + (bos * H + i_h).to(tl.int64) * K
                p_g_out = g_out + (bos * HV + i_hv).to(tl.int64) * K
                p_beta = beta + bos * HV + i_hv
                p_Aqk = Aqk + (i_tg.to(tl.int64) * HV + i_hv) * BT * BT
                p_Akk = Akk + (i_tg.to(tl.int64) * HV + i_hv) * BT * BT

                o_h = tl.arange(0, HALF)
                o_k = tl.arange(0, K)
                c0 = i_t * BT + o_h
                c1 = i_t * BT + HALF + o_h
                m0 = c0 < T
                m1 = c1 < T

                pq0 = c0[:, None] * (H * K) + o_k[None, :]
                pg0 = c0[:, None] * (HV * K) + o_k[None, :]
                pq1 = c1[:, None] * (H * K) + o_k[None, :]
                pg1 = c1[:, None] * (HV * K) + o_k[None, :]

                b_q0 = tl.load(p_q + pq0, mask=m0[:, None], other=0.0).to(tl.float32)
                b_k0 = tl.load(p_k + pq0, mask=m0[:, None], other=0.0).to(tl.float32)
                b_gc0 = tl.load(p_g_out + pg0, mask=m0[:, None], other=0.0)
                b_q1 = tl.load(p_q + pq1, mask=m1[:, None], other=0.0).to(tl.float32)
                b_k1 = tl.load(p_k + pq1, mask=m1[:, None], other=0.0).to(tl.float32)
                b_gc1 = tl.load(p_g_out + pg1, mask=m1[:, None], other=0.0)

                b_qr0 = 1.0 / tl.sqrt(tl.sum(b_q0 * b_q0, 1) + l2norm_eps)
                b_qr1 = 1.0 / tl.sqrt(tl.sum(b_q1 * b_q1, 1) + l2norm_eps)
                b_kr0 = 1.0 / tl.sqrt(tl.sum(b_k0 * b_k0, 1) + l2norm_eps)
                b_kr1 = 1.0 / tl.sqrt(tl.sum(b_k1 * b_k1, 1) + l2norm_eps)
                if PRE_SIGMOID_BETA:
                    b_beta0 = tl.load(p_beta + c0 * HV, mask=m0, other=0.0).to(
                        tl.float32
                    )
                    b_beta1 = tl.load(p_beta + c1 * HV, mask=m1, other=0.0).to(
                        tl.float32
                    )
                else:
                    b_beta0 = tl.sigmoid(
                        tl.load(p_beta + c0 * HV, mask=m0, other=0.0).to(tl.float32)
                    )
                    b_beta1 = tl.sigmoid(
                        tl.load(p_beta + c1 * HV, mask=m1, other=0.0).to(tl.float32)
                    )

                # Per-band anchors at the midpoint of the *valid* part, like
                # AscendC's gRef (end = min(validRows, bandEnd); ref = (begin
                # + end) / 2).  For a full 64-row chunk this is row 16 / row
                # 48; for a tail chunk it keeps the anchor inside the band.
                # Falling back to a fixed row 48 on a short chunk would put
                # the anchor past T (gate 0) while the band's rows are deeply
                # decayed, so kM0 * exp2(a1 - a0) could overflow to inf.
                b_valid = tl.minimum(BT, T - i_t * BT)
                a0_row = tl.minimum(b_valid, HALF) // 2
                a1_row = tl.where(
                    b_valid > HALF,
                    (HALF + tl.minimum(b_valid, BT)) // 2,
                    a0_row,
                )
                ref0 = i_t * BT + a0_row
                ref1 = i_t * BT + a1_row
                b_a0 = tl.load(
                    p_g_out + ref0 * (HV * K) + o_k, mask=ref0 < T, other=0.0
                ).to(tl.float32)[None, :]
                b_a1 = tl.load(
                    p_g_out + ref1 * (HV * K) + o_k, mask=ref1 < T, other=0.0
                ).to(tl.float32)[None, :]

                # One exp2 per band plus the band-to-band ratio; the opposite
                # direction is a reciprocal.  Mathematically identical to
                # exp2(+/-x) and cheaper than seven independent exp2 panels.
                b_e0 = exp2(b_gc0 - b_a0)
                b_e1 = exp2(b_gc1 - b_a1)
                b_qP0 = (b_q0 * b_e0).to(tl.bfloat16)
                b_qP1 = (b_q1 * b_e1).to(tl.bfloat16)
                b_kP0 = (b_k0 * b_e0).to(tl.bfloat16)
                b_kP1 = (b_k1 * b_e1).to(tl.bfloat16)
                b_kM0 = (b_k0 / b_e0).to(tl.bfloat16)
                b_kM10 = (b_k0 * exp2(b_a1 - b_gc0)).to(tl.bfloat16)
                b_kM11 = (b_k1 / b_e1).to(tl.bfloat16)

                b_r0q = tl.dot(b_qP0, tl.trans(b_kM0), out_dtype=tl.float32)
                b_r10q = tl.dot(b_qP1, tl.trans(b_kM10), out_dtype=tl.float32)
                b_r11q = tl.dot(b_qP1, tl.trans(b_kM11), out_dtype=tl.float32)
                b_r0k = tl.dot(b_kP0, tl.trans(b_kM0), out_dtype=tl.float32)
                b_r10k = tl.dot(b_kP1, tl.trans(b_kM10), out_dtype=tl.float32)
                b_r11k = tl.dot(b_kP1, tl.trans(b_kM11), out_dtype=tl.float32)

                lo = o_h[:, None] >= o_h[None, :]
                strict = o_h[:, None] > o_h[None, :]
                diag = o_h[:, None] == o_h[None, :]

                b_aq0 = tl.where(
                    lo, b_r0q * (scale * b_qr0[:, None] * b_kr0[None, :]), 0.0
                )
                # Band 1 rows are all below every band-0 column.
                b_aq10 = b_r10q * (scale * b_qr1[:, None] * b_kr0[None, :])
                b_aq11 = tl.where(
                    lo, b_r11q * (scale * b_qr1[:, None] * b_kr1[None, :]), 0.0
                )

                b_l0 = tl.where(
                    strict,
                    b_r0k * (b_beta0[:, None] * b_kr0[:, None] * b_kr0[None, :]),
                    0.0,
                )
                b_l10 = b_r10k * (b_beta1[:, None] * b_kr1[:, None] * b_kr0[None, :])
                b_l11 = tl.where(
                    strict,
                    b_r11k * (b_beta1[:, None] * b_kr1[:, None] * b_kr1[None, :]),
                    0.0,
                )
                # Invert the two diagonal 32x32 blocks with the same doubling
                # series, then assemble the Schur complement exactly:
                #   (I-L)^-1 = [[D0, 0], [D1 L10 D0, D1]].
                # The old I-L approximation dropped every higher-order term
                # within a band and the whole D1 L10 D0 cross term.
                b_diag = diag.to(tl.float32)
                b_i0 = b_diag - b_l0
                b_l00_2 = tl.dot(
                    b_l0.to(tl.bfloat16), b_l0.to(tl.bfloat16), out_dtype=tl.float32
                ).to(tl.bfloat16)
                b_i0 += tl.dot(b_i0.to(tl.bfloat16), b_l00_2, out_dtype=tl.float32)
                b_l00_4 = tl.dot(b_l00_2, b_l00_2, out_dtype=tl.float32).to(tl.bfloat16)
                b_i0 += tl.dot(b_i0.to(tl.bfloat16), b_l00_4, out_dtype=tl.float32)
                b_l00_8 = tl.dot(b_l00_4, b_l00_4, out_dtype=tl.float32).to(tl.bfloat16)
                b_i0 += tl.dot(b_i0.to(tl.bfloat16), b_l00_8, out_dtype=tl.float32)

                b_i11 = b_diag - b_l11
                b_l11_2 = tl.dot(
                    b_l11.to(tl.bfloat16), b_l11.to(tl.bfloat16), out_dtype=tl.float32
                ).to(tl.bfloat16)
                b_i11 += tl.dot(b_i11.to(tl.bfloat16), b_l11_2, out_dtype=tl.float32)
                b_l11_4 = tl.dot(b_l11_2, b_l11_2, out_dtype=tl.float32).to(tl.bfloat16)
                b_i11 += tl.dot(b_i11.to(tl.bfloat16), b_l11_4, out_dtype=tl.float32)
                b_l11_8 = tl.dot(b_l11_4, b_l11_4, out_dtype=tl.float32).to(tl.bfloat16)
                b_i11 += tl.dot(b_i11.to(tl.bfloat16), b_l11_8, out_dtype=tl.float32)

                b_i10 = tl.dot(
                    b_i11.to(tl.bfloat16),
                    b_l10.to(tl.bfloat16),
                    out_dtype=tl.float32,
                )
                b_i10 = tl.dot(
                    b_i10.to(tl.bfloat16),
                    b_i0.to(tl.bfloat16),
                    out_dtype=tl.float32,
                )

                st = Aqk.dtype.element_ty
                r0 = o_h[:, None] * BT + o_h[None, :]
                r0h = o_h[:, None] * BT + HALF + o_h[None, :]
                r1 = (HALF + o_h[:, None]) * BT + o_h[None, :]
                r1h = (HALF + o_h[:, None]) * BT + HALF + o_h[None, :]
                b_zero = tl.zeros((HALF, HALF), tl.float32).to(st)
                tl.store(p_Aqk + r0, b_aq0.to(st), mask=m0[:, None])
                tl.store(p_Aqk + r0h, b_zero, mask=m0[:, None])
                tl.store(p_Aqk + r1, b_aq10.to(st), mask=m1[:, None])
                tl.store(p_Aqk + r1h, b_aq11.to(st), mask=m1[:, None])
                tl.store(p_Akk + r0, b_i0.to(st), mask=m0[:, None])
                tl.store(p_Akk + r0h, b_zero, mask=m0[:, None])
                tl.store(p_Akk + r1, b_i10.to(st), mask=m1[:, None])
                tl.store(p_Akk + r1h, b_i11.to(st), mask=m1[:, None])

    def _ascend_kda_fwd_intra(
        q,
        k,
        g,
        beta,
        scale,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=16,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
        gate_mode=0,
        pre_sigmoid_beta=False,
    ):
        B, T_len, H, K = q.shape
        HV = g.shape[2]
        BT = chunk_size

        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = _prepare_chunk_indices(cu_seqlens, BT)
        if cu_seqlens is None:
            N = B
            NT = triton.cdiv(T_len, BT)
            NC = NT
            NC_global = B * NT
        else:
            N = len(cu_seqlens) - 1
            NC = len(chunk_indices)
            NC_global = NC
        BHV = B * HV

        # Cap the linear grid at MAX_GRID_BLOCKS. Each program then handles CPT
        # consecutive chunks; CPT == 1 reproduces the original grid exactly.
        CPT = triton.cdiv(NC * BHV, MAX_GRID_BLOCKS)
        grid0 = triton.cdiv(NC, CPT)
        while grid0 * BHV > MAX_GRID_BLOCKS:
            CPT += 1
            grid0 = triton.cdiv(NC, CPT)
        grid = (grid0, BHV)

        ws = torch.empty(NC_global, HV, BT, 3 * K, device=q.device, dtype=q.dtype)
        Aqk = torch.empty(NC_global, HV, BT, BT, device=q.device, dtype=q.dtype)
        Akk = torch.empty(NC_global, HV, BT, BT, device=q.device, dtype=q.dtype)
        # [token, HV, K] fp32 cumsum, shared layout with the FwdH gk read.
        g_out = torch.empty(
            1, NC_global * BT, HV, K, device=q.device, dtype=torch.float32
        )
        chunk_offsets = torch.empty(max(N, 1), device=q.device, dtype=torch.int32)

        _ascend_kda_fwd_prep_kernel[grid](
            q=q,
            k=k,
            g=g,
            beta=beta,
            ws=ws,
            g_out=g_out,
            chunk_offsets=chunk_offsets,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            g_scale=RCP_LN2,
            l2norm_eps=1e-6,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T_len,
            NC=NC,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            CPT=CPT,
            GATE_MODE=gate_mode,
            PRE_SIGMOID_BETA=pre_sigmoid_beta,
            multibuffer=False,
        )
        neumann_stages = _ascend_neumann_stages()
        if neumann_stages == 0:
            _ascend_kda_fwd_gram_prefix_kernel[grid](
                q=q,
                k=k,
                g_out=g_out,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk,
                chunk_indices=chunk_indices,
                scale=scale,
                l2norm_eps=1e-6,
                cu_seqlens=cu_seqlens,
                T=T_len,
                NC=NC,
                H=H,
                HV=HV,
                K=K,
                BT=BT,
                CPT=CPT,
                PRE_SIGMOID_BETA=pre_sigmoid_beta,
            )
        else:
            _ascend_kda_fwd_gram_kernel[grid](
                q=q,
                k=k,
                g_out=g_out,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk,
                chunk_indices=chunk_indices,
                scale=scale,
                l2norm_eps=1e-6,
                cu_seqlens=cu_seqlens,
                T=T_len,
                NC=NC,
                H=H,
                HV=HV,
                K=K,
                BT=BT,
                CPT=CPT,
                NEUMANN_STAGES=neumann_stages,
                PRE_SIGMOID_BETA=pre_sigmoid_beta,
            )

        return ws, Aqk, Akk, g_out, chunk_offsets, NC, NC_global, N

    # ------------------------------------------------------------------
    # Kernel 2: FwdH -- the only serial chunk scan, 3 dots per chunk
    # (w@h, (I+L)^-1@diff, kg^T@v_new), exactly AscendC's ChunkFwdH.
    # qg/Aqk/o are no longer touched here; they moved to Finalize.
    # ------------------------------------------------------------------
    @triton.heuristics(
        {
            "USE_INITIAL_STATE": lambda args: args["h0"].numel() > 1,
            "STORE_FINAL_STATE": lambda args: args["ht"].numel() > 1,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T"])
    def _ascend_kda_fwd_state_kernel(
        v,
        beta,
        gk,
        Akk,
        ws,
        v_new,
        h_buf,
        h0,
        ht,
        chunk_offsets,
        cu_seqlens,
        T,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        STATE_V_FIRST: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        PRE_SIGMOID_BETA: tl.constexpr,
    ):
        i_v, i_nh = tl.program_id(0), tl.program_id(1)

        if IS_VARLEN:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = tl.load(cu_seqlens + i_n).to(tl.int32)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            T = eos - bos
            NT = tl.cdiv(T, BT)
            hbase = tl.load(chunk_offsets + i_n).to(tl.int32)
        else:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = i_n * T
            NT = tl.cdiv(T, BT)
            hbase = i_n * NT

        o_t = tl.arange(0, BT)
        o_k = tl.arange(0, K)
        o_v = tl.arange(0, BV)
        m_v = i_v * BV + o_v < V

        # Initial state h [K, BV] fp32.
        if USE_INITIAL_STATE:
            h0 += i_nh.to(tl.int64) * K * V
            if STATE_V_FIRST:
                b_h = tl.trans(
                    tl.load(
                        h0 + (i_v * BV + o_v)[:, None] * K + o_k[None, :],
                        mask=m_v[:, None],
                        other=0.0,
                    )
                ).to(tl.float32)
            else:
                b_h = tl.load(
                    h0 + o_k[:, None] * V + (i_v * BV + o_v)[None, :],
                    mask=m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
        else:
            b_h = tl.zeros((K, BV), dtype=tl.float32)

        for i_t in range(NT):
            o_c = i_t * BT + o_t
            m_c = o_c < T
            gid = hbase + i_t

            # w | kg | qg, one contiguous chunk tile.
            p_ws = ws + (gid.to(tl.int64) * HV + i_h) * BT * 3 * K
            ptrs_w = o_t[:, None] * (3 * K) + o_k[None, :]
            b_w = tl.load(p_ws + ptrs_w)
            b_kg = tl.load(p_ws + ptrs_w + K)
            b_Akk = tl.load(
                Akk
                + (gid.to(tl.int64) * HV + i_h) * BT * BT
                + o_t[:, None] * BT
                + o_t[None, :]
            )
            gk_row = tl.minimum(i_t * BT + BT, T) - 1
            b_gk_last = tl.load(gk + ((bos + gk_row) * HV + i_h).to(tl.int64) * K + o_k)

            p_v = v + ((bos + i_t * BT) * HV + i_h).to(tl.int64) * V
            b_v = tl.load(
                p_v + o_t[:, None] * (HV * V) + (i_v * BV + o_v)[None, :],
                mask=m_c[:, None] & m_v[None, :],
                other=0.0,
            )
            if PRE_SIGMOID_BETA:
                b_beta = tl.load(beta + (bos + o_c) * HV + i_h, mask=m_c, other=0.0).to(
                    tl.float32
                )
            else:
                b_beta = tl.sigmoid(
                    tl.load(beta + (bos + o_c) * HV + i_h, mask=m_c, other=0.0).to(
                        tl.float32
                    )
                )
            b_vb = b_v.to(tl.float32) * b_beta[:, None]

            b_h_cast = b_h.to(tl.bfloat16)
            # h at the start of this chunk, consumed by Finalize.
            tl.store(
                h_buf
                + ((gid.to(tl.int64) * HV + i_h) * K + o_k[:, None]) * V
                + (i_v * BV + o_v)[None, :],
                b_h_cast,
                mask=m_v[None, :],
            )

            b_kh = tl.dot(b_w.to(tl.bfloat16), b_h_cast, out_dtype=tl.float32)
            b_diff = b_vb - b_kh
            b_v_new = tl.dot(
                b_Akk.to(tl.bfloat16),
                b_diff.to(tl.bfloat16),
                out_dtype=tl.float32,
            )
            b_v_new_bf = b_v_new.to(tl.bfloat16)
            tl.store(
                v_new
                + ((gid.to(tl.int64) * HV + i_h) * BT) * V
                + o_t[:, None] * V
                + (i_v * BV + o_v)[None, :],
                b_v_new_bf,
                mask=m_c[:, None] & m_v[None, :],
            )

            # h = h * exp2(gk_last) + kg^T @ v_new
            b_h = b_h * exp2(b_gk_last)[:, None] + tl.dot(
                tl.trans(b_kg).to(tl.bfloat16),
                b_v_new_bf,
                out_dtype=tl.float32,
            )

        # Final state.
        if STORE_FINAL_STATE:
            ht += i_nh.to(tl.int64) * K * V
            if STATE_V_FIRST:
                tl.store(
                    ht + (i_v * BV + o_v)[:, None] * K + o_k[None, :],
                    tl.trans(b_h).to(ht.dtype.element_ty),
                    mask=m_v[:, None],
                )
            else:
                tl.store(
                    ht + o_k[:, None] * V + (i_v * BV + o_v)[None, :],
                    b_h.to(ht.dtype.element_ty),
                    mask=m_v[None, :],
                )

    def _ascend_kda_fwd_state(
        v,
        beta,
        gk,
        Akk,
        ws,
        v_new,
        h_buf,
        chunk_offsets,
        initial_state=None,
        output_final_state=False,
        state_v_first=True,
        cu_seqlens=None,
        pre_sigmoid_beta=False,
    ):
        B = v.shape[0]
        HV = ws.shape[1]
        BT = ws.shape[2]
        K = ws.shape[3] // 3
        V = v.shape[-1]

        if K > 256:
            raise ValueError(f"KDA K must be <= 256, got {K}")

        N = B if cu_seqlens is None else len(cu_seqlens) - 1

        final_state = None
        if output_final_state:
            if state_v_first:
                final_state = v.new_zeros(N, HV, V, K, dtype=torch.float32)
            else:
                final_state = v.new_zeros(N, HV, K, V, dtype=torch.float32)

        h0_arg = (
            initial_state
            if initial_state is not None
            else v.new_empty(1, dtype=torch.float32)
        )
        ht_arg = (
            final_state
            if final_state is not None
            else v.new_empty(1, dtype=torch.float32)
        )

        # The serial recurrence keeps the K x BV fp32 ``h`` tile live for the
        # whole chunk loop.  At K = BV = 128 that tile plus the chunk operands
        # ask for 1573888..2097152 bits of UB against the 1572864 available
        # (measured on 910B4-1: the zeroed-tensor path fits because the
        # compiler stages ``h0`` through its own buffer, the
        # zero-initialised one only fits with the auto multi-buffer pass off,
        # and BV=64 costs 5.4% on (1, 8192, 8, 128, 128)).  So the wide
        # tiles run the state kernel single-buffered; everything smaller
        # keeps the pipelining.
        bv = _pick_bv(K, V)
        wide = K * bv >= 128 * 128
        multibuffer = True
        if wide:
            # No ``h0`` means the fp32 accumulator is born inside the kernel
            # instead of being staged from memory, so it stays live across the
            # whole serial chunk loop: up to 2097152 bits against the 1572864
            # the 910B4-1 core has.  Measured for this K = V = 128 tile:
            #   h0 + BV=128, buffered        4.979 ms  (fits)
            #   no h0, V-first, BV=128, single-buffered
            #                                4.934 ms  (fits; BV=64 costs 5.4%)
            #   no h0, K-first, BV=128/64    will not compile (1573888 bits)
            #   no h0, K-first, BV=32, buffered
            #                                0.785 ms at T=32 (fits)
            if pre_sigmoid_beta:
                multibuffer = False
            else:
                bv = min(bv, 32)
        grid = (triton.cdiv(V, bv), N * HV)
        _ascend_kda_fwd_state_kernel[grid](
            v=v,
            beta=beta,
            gk=gk,
            Akk=Akk,
            ws=ws,
            v_new=v_new,
            h_buf=h_buf,
            h0=h0_arg,
            ht=ht_arg,
            chunk_offsets=chunk_offsets,
            cu_seqlens=cu_seqlens,
            T=v.shape[1],
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=bv,
            STATE_V_FIRST=state_v_first,
            PRE_SIGMOID_BETA=pre_sigmoid_beta,
            multibuffer=multibuffer,
        )
        return final_state

    # ------------------------------------------------------------------
    # Kernel 3: Finalize -- o = scale * qg@h + Aqk@v_new.  Fully parallel
    # over (chunk, head), exactly AscendC's ChunkKdaFwdFinalize.
    # ------------------------------------------------------------------
    @triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
    @triton.jit(do_not_specialize=["T"])
    def _ascend_kda_fwd_output_kernel(
        qg_ws,
        v_new,
        Aqk,
        h_buf,
        o,
        chunk_indices,
        cu_seqlens,
        scale,
        T,
        NC,
        NCHUNK,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_v = tl.program_id(0)
        i_nh = tl.program_id(2)
        i_h = i_nh % HV
        o_t = tl.arange(0, BT)
        o_k = tl.arange(0, K)
        o_v = tl.arange(0, BV)
        m_v = i_v * BV + o_v < V
        i_tc = tl.program_id(1)
        while i_tc < NCHUNK:
            if IS_VARLEN:
                i_n = tl.load(chunk_indices + i_tc * 2).to(tl.int32)
                i_t = tl.load(chunk_indices + i_tc * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
                T_i = eos - bos
                gid = i_tc
            else:
                i_n = i_nh // HV
                bos = i_n * T
                i_t = i_tc
                T_i = T
                gid = i_n * NC + i_tc
            m_c = i_t * BT + o_t < T_i

            p_ws = qg_ws + (gid.to(tl.int64) * HV + i_h) * BT * 3 * K
            b_qg = tl.load(p_ws + o_t[:, None] * (3 * K) + o_k[None, :] + 2 * K)
            b_v_new = tl.load(
                v_new
                + ((gid.to(tl.int64) * HV + i_h) * BT) * V
                + o_t[:, None] * V
                + (i_v * BV + o_v)[None, :],
                mask=m_c[:, None] & m_v[None, :],
                other=0.0,
            )
            b_Aqk = tl.load(
                Aqk
                + ((gid.to(tl.int64) * HV + i_h) * BT * BT)
                + o_t[:, None] * BT
                + o_t[None, :]
            )
            b_h = tl.load(
                h_buf
                + ((gid.to(tl.int64) * HV + i_h) * K + o_k[:, None]) * V
                + (i_v * BV + o_v)[None, :],
                mask=m_v[None, :],
                other=0.0,
            )

            b_qh = tl.dot(
                b_qg.to(tl.bfloat16), b_h.to(tl.bfloat16), out_dtype=tl.float32
            )
            b_o = scale * b_qh + tl.dot(
                b_Aqk.to(tl.bfloat16),
                b_v_new.to(tl.bfloat16),
                out_dtype=tl.float32,
            )

            o_ptr = o + ((bos + i_t * BT) * HV + i_h).to(tl.int64) * V
            tl.store(
                o_ptr + o_t[:, None] * (HV * V) + (i_v * BV + o_v)[None, :],
                b_o.to(o.dtype.element_ty),
                mask=m_c[:, None] & m_v[None, :],
            )
            i_tc += tl.num_programs(1)

    def _ascend_kda_fwd_output(
        ws,
        Aqk,
        v_new,
        h_buf,
        NC,
        NC_global,
        v,
        scale,
        cu_seqlens=None,
        chunk_indices=None,
    ):
        V = v.shape[-1]
        HV = ws.shape[1]
        BT = ws.shape[2]
        K = ws.shape[3] // 3
        bv = _pick_bv(K, V)
        o = torch.empty(v.shape[0], v.shape[1], HV, V, device=v.device, dtype=v.dtype)
        n_v = triton.cdiv(V, bv)
        total_chunks = NC if cu_seqlens is None else NC_global
        n_bh = v.shape[0] * HV if cu_seqlens is None else HV
        if cu_seqlens is None:
            # One program loops over all chunks of a batch/head.  Extra time-chunk
            # parallelism only multiplies launch/scheduling overhead on Ascend.
            grid = (n_v, 1, n_bh)
        else:
            grid_tc = min(total_chunks, max(1, 65535 // max(1, n_v * n_bh)))
            grid = (n_v, grid_tc, HV)
        _ascend_kda_fwd_output_kernel[grid](
            qg_ws=ws,
            v_new=v_new,
            Aqk=Aqk,
            h_buf=h_buf,
            o=o,
            chunk_indices=chunk_indices,
            cu_seqlens=cu_seqlens,
            scale=scale,
            T=v.shape[1],
            NC=NC,
            NCHUNK=total_chunks,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=bv,
        )
        return o

    # Raw gates only. The activated and cumulative-gate entries retain
    # their separate preparation and split state/output pipeline.
    @triton.jit
    def _index_chunks(cu_seqlens, indices, BT: tl.constexpr):
        # Reserve [bos // BT + n, eos // BT + n + 1) for sequence n. This
        # includes at most one unused tile, filtered before any tensor load.
        # FwdH can then recover each start directly without a host sync.
        n = tl.program_id(0)
        first = tl.load(cu_seqlens + n).to(tl.int32) // BT
        last = tl.load(cu_seqlens + n + 1).to(tl.int32) // BT
        for start in range(0, last - first + 1, 128):
            t = start + tl.arange(0, 128)
            base = indices + 2 * (first + n + t)
            tl.store(base, n, mask=t <= last - first)
            tl.store(base + 1, t, mask=t <= last - first)

    @triton.heuristics(
        {
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T"])
    def _raw_kda_intra_kernel(
        q,
        k,
        g,
        beta,
        ws,
        Aqk,
        Akk,
        decay,
        beta_out,
        A_log,
        dt_bias,
        lower_bound,
        scale,
        g_scale,
        l2norm_eps,
        cu_seqlens,
        chunk_indices,
        T,
        NC,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_tc, i_bh = tl.program_id(0), tl.program_id(1)
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)

        for tile in range(i_tc, NC, tl.num_programs(0)):
            if IS_VARLEN:
                i_n = tl.load(chunk_indices + tile * 2).to(tl.int32)
                i_t = tl.load(chunk_indices + tile * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                length = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
                gid = bos // BT + i_n + i_t
            else:
                i_t = tile
                bos = i_bh // HV * T
                length = T
                gid = i_bh // HV * NC + i_t

            if i_t * BT < length:
                p_q = q + (bos * H + i_h).to(tl.int64) * K
                p_k = k + (bos * H + i_h).to(tl.int64) * K
                p_g = g + (bos * HV + i_hv).to(tl.int64) * K
                p_beta = beta + bos * HV + i_hv
                block = gid.to(tl.int64) * HV + i_hv
                p_ws = ws + block * 3 * BT * K

                o_i = tl.arange(0, BT)
                o_c = i_t * BT + o_i
                m_c = o_c < length
                o_k = tl.arange(0, K)

                # [BT, K] tiles; q/k/g are the real (unpadded) [B, T, H/HV, K] tensors.
                ptrs_qk = o_c[:, None] * (H * K) + o_k[None, :]
                ptrs_g = o_c[:, None] * (HV * K) + o_k[None, :]
                b_q = tl.load(p_q + ptrs_qk, mask=m_c[:, None], other=0.0)
                b_k = tl.load(p_k + ptrs_qk, mask=m_c[:, None], other=0.0)
                b_g = tl.load(p_g + ptrs_g, mask=m_c[:, None], other=0.0).to(tl.float32)

                b_qf = b_q.to(tl.float32)
                b_kf = b_k.to(tl.float32)

                b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
                b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)

                b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)
                b_bias = tl.load(dt_bias + i_hv * K + o_k).to(tl.float32)
                b_g = b_g + b_bias[None, :]
                # FlashKDA-compatible safe gate; lower_bound is required by the verifier.
                b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)

                if BT == 32:
                    # Zero gate increments on padding repeat the last valid prefix.
                    b_gc = tl.cumsum(tl.where(m_c[:, None], b_g, 0.0), axis=0)
                    b_gq = exp2(b_gc)
                    # Shift both Gram factors by the same prefix. Their product
                    # still uses gc[i]-gc[j], but neither spans over 16 gates.
                    pivot = tl.reshape(
                        extract_slice(b_gc, (15, 0), (1, K), (1, 1)), (K,)
                    )
                    b_rel = b_gc - pivot[None, :]
                    left = exp2(b_rel)
                    b_kg_t = tl.trans((b_kf * exp2(-b_rel)).to(tl.bfloat16))
                    # Both products share the right operand on the Cube.
                    qk = tl.zeros((2 * BT, K), tl.bfloat16)
                    qk = insert_slice(
                        qk, (b_qf * left).to(tl.bfloat16), (0, 0), (BT, K), (1, 1)
                    )
                    qk = insert_slice(
                        qk, (b_kf * left).to(tl.bfloat16), (BT, 0), (BT, K), (1, 1)
                    )
                    gram = tl.dot(qk, b_kg_t, out_dtype=tl.float32)
                    b_Aqk = extract_slice(gram, (0, 0), (BT, BT), (1, 1))
                    b_Akk = extract_slice(gram, (BT, 0), (BT, BT), (1, 1))
                else:
                    b_gc = tl.cumsum(b_g, axis=0)
                    b_gq = tl.where(m_c[:, None], exp2(b_gc), 0.0)
                    b_gk = tl.where(m_c[:, None], exp2(-b_gc), 0.0)
                    b_kg_t = tl.trans((b_kf * b_gk).to(tl.bfloat16))
                    b_Aqk = tl.dot(
                        (b_qf * b_gq).to(tl.bfloat16), b_kg_t, out_dtype=tl.float32
                    )
                    b_Akk = tl.dot(
                        (b_kf * b_gq).to(tl.bfloat16), b_kg_t, out_dtype=tl.float32
                    )

                b_Aqk = b_Aqk * b_q_rstd[:, None] * b_k_rstd[None, :]
                b_Akk = b_Akk * b_k_rstd[:, None] * b_k_rstd[None, :]

                b_beta = tl.sigmoid(
                    tl.load(p_beta + o_c * HV, mask=m_c, other=0.0).to(tl.float32)
                )

                m_Aqk = o_i[:, None] >= o_i[None, :]
                m_Akk = o_i[:, None] > o_i[None, :]
                m_I = o_i[:, None] == o_i[None, :]

                b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
                b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

                # The state scan reads complete, contiguous tiles. Padded
                # input rows are zero and cannot overlap another sequence.
                ptrs_a = block * BT * BT + o_i[:, None] * BT + o_i[None, :]
                tl.store(Aqk + ptrs_a, b_Aqk.to(Aqk.dtype.element_ty))
                tl.store(beta_out + block * BT + o_i, b_beta)

                b_L = b_Akk.to(tl.bfloat16)
                b_Ai = m_I.to(tl.float32) - b_Akk
                b_L2 = tl.dot(b_L, b_L, out_dtype=tl.float32).to(tl.bfloat16)
                b_Ai = b_Ai + tl.dot(b_Ai.to(tl.bfloat16), b_L2, out_dtype=tl.float32)
                b_L4 = tl.dot(b_L2, b_L2, out_dtype=tl.float32).to(tl.bfloat16)
                b_Ai = b_Ai + tl.dot(b_Ai.to(tl.bfloat16), b_L4, out_dtype=tl.float32)
                b_L8 = tl.dot(b_L4, b_L4, out_dtype=tl.float32).to(tl.bfloat16)
                b_Ai = b_Ai + tl.dot(b_Ai.to(tl.bfloat16), b_L8, out_dtype=tl.float32)

                tl.store(Akk + ptrs_a, b_Ai.to(Akk.dtype.element_ty))

                # Pack separate [BT, K] planes for the three consumer loads.
                ptrs_ws = o_i[:, None] * K + o_k[None, :]
                b_k3 = b_kf * b_k_rstd[:, None]
                b_kb = b_k3 * b_beta[:, None] * b_gq
                b_q3 = b_qf * b_q_rstd[:, None]
                b_qg_val = b_q3 * b_gq
                if BT == 32:
                    b_gn = tl.reshape(
                        extract_slice(b_gc, (BT - 1, 0), (1, K), (1, 1)), (K,)
                    )
                    b_kg_val = b_k3 * exp2(b_gn[None, :] - b_gc)
                else:
                    last_local = tl.minimum(BT, length - i_t * BT) - 1
                    b_gn = tl.sum(tl.where(o_i[:, None] == last_local, b_gc, 0.0), 0)
                    b_kg_val = b_k3 * tl.where(
                        m_c[:, None], exp2(b_gn[None, :] - b_gc), 0.0
                    )
                # Only the last *valid* gate is needed after this kernel.
                tl.store(decay + block * K + o_k, exp2(b_gn))
                tl.store(p_ws + ptrs_ws, b_kb.to(ws.dtype.element_ty))
                tl.store(p_ws + BT * K + ptrs_ws, b_qg_val.to(ws.dtype.element_ty))
                tl.store(p_ws + 2 * BT * K + ptrs_ws, b_kg_val.to(ws.dtype.element_ty))

    @triton.heuristics(
        {
            "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
            "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T"])
    def _raw_kda_state_output_kernel(
        v,
        beta,
        decay,
        Aqk,
        Akk,
        o,
        ws,
        h0,
        ht,
        cu_seqlens,
        scale,
        T,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        STATE_V_FIRST: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_v, i_nh = tl.program_id(0), tl.program_id(1)

        i_n = i_nh // HV
        i_h = i_nh % HV
        if IS_VARLEN:
            bos = tl.load(cu_seqlens + i_n).to(tl.int32)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            T = eos - bos
            first_chunk = bos // BT + i_n
        else:
            bos = i_n * T
            first_chunk = i_n * tl.cdiv(T, BT)
        NT = tl.cdiv(T, BT)
        v += (bos * HV + i_h).to(tl.int64) * V
        o += (bos * HV + i_h).to(tl.int64) * V

        o_t = tl.arange(0, BT)
        o_k = tl.arange(0, K)
        o_v = tl.arange(0, BV)
        m_v = i_v * BV + o_v < V

        # Initial state h [K, BV] fp32.
        if USE_INITIAL_STATE:
            h0 += i_nh.to(tl.int64) * K * V
            if STATE_V_FIRST:
                # h0 is [N, HV, V, K]
                b_h = tl.trans(
                    tl.load(
                        h0 + (i_v * BV + o_v)[:, None] * K + o_k[None, :],
                        mask=m_v[:, None],
                        other=0.0,
                    )
                ).to(tl.float32)
            else:
                # h0 is [N, HV, K, V]
                b_h = tl.load(
                    h0 + o_k[:, None] * V + (i_v * BV + o_v)[None, :],
                    mask=m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
        else:
            b_h = tl.zeros((K, BV), dtype=tl.float32)

        # Sequential recurrence across chunks.
        for i_t in range(NT):
            o_c = i_t * BT + o_t
            m_c = o_c < T

            block = (first_chunk + i_t).to(tl.int64) * HV + i_h
            p_ws = ws + block * 3 * BT * K
            ptrs_ws = o_t[:, None] * K + o_k[None, :]
            if BT == 32:
                # W and QG are adjacent planes and use the same incoming state.
                rows = tl.arange(0, 2 * BT)
                b_wq = tl.load(p_ws + rows[:, None] * K + o_k[None, :])
            else:
                b_w = tl.load(p_ws + ptrs_ws)
                b_qg = tl.load(p_ws + BT * K + ptrs_ws)
            b_kg = tl.load(p_ws + 2 * BT * K + ptrs_ws)
            ptrs_a = block * BT * BT + o_t[:, None] * BT + o_t[None, :]
            b_Aqk = tl.load(Aqk + ptrs_a)
            b_Akk = tl.load(Akk + ptrs_a)
            b_decay = tl.load(decay + block * K + o_k)

            b_v = tl.load(
                v + o_c[:, None] * (HV * V) + (i_v * BV + o_v)[None, :],
                mask=m_c[:, None] & m_v[None, :],
                other=0.0,
            )
            b_beta = tl.load(beta + block * BT + o_t)
            b_vb = b_v.to(tl.float32) * b_beta[:, None]

            b_h_cast = b_h.to(tl.bfloat16)
            if BT == 32:
                b_proj = tl.dot(b_wq.to(tl.bfloat16), b_h_cast, out_dtype=tl.float32)
                b_kh = extract_slice(b_proj, (0, 0), (BT, BV), (1, 1))
                b_qh = extract_slice(b_proj, (BT, 0), (BT, BV), (1, 1))
            else:
                b_kh = tl.dot(b_w.to(tl.bfloat16), b_h_cast, out_dtype=tl.float32)
            b_diff = b_vb - b_kh
            b_v_new = tl.dot(
                b_Akk.to(tl.bfloat16), b_diff.to(tl.bfloat16), out_dtype=tl.float32
            )

            # o = scale * qg @ h + Aqk @ v_new
            if BT != 32:
                b_qh = tl.dot(b_qg.to(tl.bfloat16), b_h_cast, out_dtype=tl.float32)
            b_o = scale * b_qh + tl.dot(
                b_Aqk.to(tl.bfloat16), b_v_new.to(tl.bfloat16), out_dtype=tl.float32
            )
            tl.store(
                o + o_c[:, None] * (HV * V) + (i_v * BV + o_v)[None, :],
                b_o.to(o.dtype.element_ty),
                mask=m_c[:, None] & m_v[None, :],
            )

            # h = h * exp2(gk_last) + kg^T @ v_new
            b_h = b_h * b_decay[:, None] + tl.dot(
                tl.trans(b_kg).to(tl.bfloat16),
                b_v_new.to(tl.bfloat16),
                out_dtype=tl.float32,
            )

        # Final state.
        if STORE_FINAL_STATE:
            ht += i_nh.to(tl.int64) * K * V
            if STATE_V_FIRST:
                tl.store(
                    ht + (i_v * BV + o_v)[:, None] * K + o_k[None, :],
                    tl.trans(b_h).to(ht.dtype.element_ty),
                    mask=m_v[:, None],
                )
            else:
                tl.store(
                    ht + o_k[:, None] * V + (i_v * BV + o_v)[None, :],
                    b_h.to(ht.dtype.element_ty),
                    mask=m_v[None, :],
                )

    @triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
    @triton.jit(do_not_specialize=["T", "NC"])
    def _raw_kda_prep_vec_kernel(
        q,
        k,
        g,
        beta,
        A_log,
        dt_bias,
        ws,
        Lmat,
        Rmat,
        decay,
        beta_out,
        lower_bound,
        g_scale,
        l2norm_eps,
        cu_seqlens,
        chunk_indices,
        T,
        NC,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_tc, i_bh = tl.program_id(0), tl.program_id(1)
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)
        o_i = tl.arange(0, BT)
        o_k = tl.arange(0, K)
        for tile in range(i_tc, NC, tl.num_programs(0)):
            if IS_VARLEN:
                i_n = tl.load(chunk_indices + tile * 2).to(tl.int32)
                i_t = tl.load(chunk_indices + tile * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                length = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
                gid = bos // BT + i_n + i_t
            else:
                i_t = tile
                bos = (i_bh // HV) * T
                length = T
                gid = (i_bh // HV) * NC + i_t
            block = gid.to(tl.int64) * HV + i_hv
            if i_t * BT < length:
                p_q = q + (bos * H + i_h).to(tl.int64) * K
                p_k = k + (bos * H + i_h).to(tl.int64) * K
                p_g = g + (bos * HV + i_hv).to(tl.int64) * K
                p_beta = beta + bos * HV + i_hv
                o_c = i_t * BT + o_i
                m_c = o_c < length
                ptrs_qk = o_c[:, None] * (H * K) + o_k[None, :]
                ptrs_g = o_c[:, None] * (HV * K) + o_k[None, :]
                b_q = tl.load(p_q + ptrs_qk, mask=m_c[:, None], other=0.0).to(
                    tl.float32
                )
                b_k = tl.load(p_k + ptrs_qk, mask=m_c[:, None], other=0.0).to(
                    tl.float32
                )
                b_g = tl.load(p_g + ptrs_g, mask=m_c[:, None], other=0.0).to(tl.float32)
                b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_q * b_q, 1) + l2norm_eps)
                b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_k * b_k, 1) + l2norm_eps)
                b_qn = b_q * b_q_rstd[:, None]
                b_kn = b_k * b_k_rstd[:, None]
                b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)
                b_bias = tl.load(dt_bias + i_hv * K + o_k).to(tl.float32)
                b_g = (lower_bound * g_scale) * tl.sigmoid(
                    b_A * (b_g + b_bias[None, :])
                )
                b_gc = tl.cumsum(tl.where(m_c[:, None], b_g, 0.0), axis=0)
                b_gq = exp2(b_gc)
                b_gn = tl.sum(tl.where(o_i[:, None] == BT - 1, b_gc, 0.0), 0)
                b_piv = tl.sum(tl.where(o_i[:, None] == (BT // 2 - 1), b_gc, 0.0), 0)
                left = exp2(b_gc - b_piv[None, :])
                right_inv = exp2(b_piv[None, :] - b_gc)
                tl.store(
                    Lmat + block * 2 * BT * K + o_i[:, None] * K + o_k[None, :],
                    (b_qn * left).to(tl.bfloat16),
                )
                tl.store(
                    Lmat + block * 2 * BT * K + (BT + o_i[:, None]) * K + o_k[None, :],
                    (b_kn * left).to(tl.bfloat16),
                )
                tl.store(
                    Rmat + block * K * BT + o_k[:, None] * BT + o_i[None, :],
                    tl.trans((b_kn * right_inv).to(tl.bfloat16)),
                )
                b_beta = tl.sigmoid(
                    tl.load(p_beta + o_c * HV, mask=m_c, other=0.0).to(tl.float32)
                )
                tl.store(beta_out + block * BT + o_i, b_beta)
                tl.store(decay + block * K + o_k, exp2(b_gn))
                ptrs_ws = o_i[:, None] * K + o_k[None, :]
                p_ws = ws + block * 3 * BT * K
                tl.store(
                    p_ws + ptrs_ws,
                    (b_kn * b_beta[:, None] * b_gq).to(ws.dtype.element_ty),
                )
                tl.store(p_ws + BT * K + ptrs_ws, (b_qn * b_gq).to(ws.dtype.element_ty))
                tl.store(
                    p_ws + 2 * BT * K + ptrs_ws,
                    (b_kn * exp2(b_gn[None, :] - b_gc)).to(ws.dtype.element_ty),
                )
            else:
                zb2 = tl.zeros((2 * BT, K), dtype=tl.bfloat16)
                tl.store(
                    Lmat
                    + block * 2 * BT * K
                    + tl.arange(0, 2 * BT)[:, None] * K
                    + o_k[None, :],
                    zb2,
                )
                zbk = tl.zeros((K, BT), dtype=tl.bfloat16)
                tl.store(Rmat + block * K * BT + o_k[:, None] * BT + o_i[None, :], zbk)

    @triton.jit(do_not_specialize=["NTILES"])
    def _raw_kda_gram_bmm_kernel(
        Lmat,
        Rmat,
        Gram,
        NTILES,
        CPT: tl.constexpr,
        BT: tl.constexpr,
        K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        o_m = tl.arange(0, 2 * BT)
        o_n = tl.arange(0, BT)
        o_k = tl.arange(0, K)
        for c in range(CPT):
            tid = pid * CPT + c
            if tid < NTILES:
                t64 = tid.to(tl.int64)
                a = tl.load(Lmat + t64 * (2 * BT * K) + o_m[:, None] * K + o_k[None, :])
                b = tl.load(Rmat + t64 * (K * BT) + o_k[:, None] * BT + o_n[None, :])
                acc = tl.dot(a, b, out_dtype=tl.float32)
                tl.store(
                    Gram + t64 * (2 * BT * BT) + o_m[:, None] * BT + o_n[None, :], acc
                )

    @triton.jit(do_not_specialize=["NTILES"])
    def _raw_kda_inv_init_kernel(
        Gram,
        beta_out,
        S_buf,
        Aqk,
        scale,
        NTILES,
        CPT: tl.constexpr,
        BT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        o_i = tl.arange(0, BT)
        o_j = tl.arange(0, BT)
        idx = o_i[:, None] * BT + o_j[None, :]
        m_Aqk = o_i[:, None] >= o_j[None, :]
        m_L = o_i[:, None] > o_j[None, :]
        m_I = o_i[:, None] == o_j[None, :]
        for c in range(CPT):
            tid = pid * CPT + c
            if tid < NTILES:
                t64 = tid.to(tl.int64)
                g_base = t64 * 2 * BT * BT
                aqk = tl.load(Gram + g_base + idx)
                akk = tl.load(Gram + g_base + (BT + o_i[:, None]) * BT + o_j[None, :])
                b_beta = tl.load(beta_out + t64 * BT + o_i)
                b_aqk = tl.where(m_Aqk, aqk * scale, 0.0)
                tl.store(Aqk + t64 * BT * BT + idx, b_aqk.to(Aqk.dtype.element_ty))
                b_L = tl.where(m_L, akk * b_beta[:, None], 0.0)
                tl.store(S_buf + t64 * 2 * BT * BT + idx, b_L.to(tl.bfloat16))
                tl.store(
                    S_buf + t64 * 2 * BT * BT + (BT + o_i[:, None]) * BT + o_j[None, :],
                    (m_I.to(tl.float32) - b_L).to(tl.bfloat16),
                )

    @triton.jit(do_not_specialize=["NTILES"])
    def _raw_kda_l2_bmm_kernel(
        S_buf, C_l2, NTILES, CPT: tl.constexpr, BT: tl.constexpr
    ):
        pid = tl.program_id(0)
        o_i = tl.arange(0, BT)
        o_j = tl.arange(0, BT)
        o_k = tl.arange(0, BT)
        idx = o_i[:, None] * BT + o_j[None, :]
        for c in range(CPT):
            tid = pid * CPT + c
            if tid < NTILES:
                t64 = tid.to(tl.int64)
                a = tl.load(S_buf + t64 * (2 * BT * BT) + idx)
                b = tl.load(
                    S_buf + t64 * (2 * BT * BT) + o_k[:, None] * BT + o_j[None, :]
                )
                acc = tl.dot(a, b, out_dtype=tl.float32)
                tl.store(C_l2 + t64 * BT * BT + idx, acc)

    @triton.jit(do_not_specialize=["NTILES"])
    def _raw_kda_l2_pack_kernel(
        C_l2, S_buf, NTILES, CPT: tl.constexpr, BT: tl.constexpr
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BT * BT)
        for c in range(CPT):
            tid = pid * CPT + c
            if tid < NTILES:
                t64 = tid.to(tl.int64)
                r = tl.load(C_l2 + t64 * (BT * BT) + offs)
                tl.store(S_buf + t64 * (2 * BT * BT) + offs, r.to(tl.bfloat16))

    @triton.jit(do_not_specialize=["NTILES"])
    def _raw_kda_neu_bmm_kernel(
        S_buf, C_bmm, NTILES, CPT: tl.constexpr, BT: tl.constexpr
    ):
        pid = tl.program_id(0)
        o_m = tl.arange(0, 2 * BT)
        o_n = tl.arange(0, BT)
        o_k = tl.arange(0, BT)
        for c in range(CPT):
            tid = pid * CPT + c
            if tid < NTILES:
                t64 = tid.to(tl.int64)
                a = tl.load(
                    S_buf + t64 * (2 * BT * BT) + o_m[:, None] * BT + o_k[None, :]
                )
                b = tl.load(
                    S_buf + t64 * (2 * BT * BT) + o_k[:, None] * BT + o_n[None, :]
                )
                acc = tl.dot(a, b, out_dtype=tl.float32)
                tl.store(
                    C_bmm + t64 * (2 * BT * BT) + o_m[:, None] * BT + o_n[None, :], acc
                )

    @triton.jit(do_not_specialize=["NTILES"])
    def _raw_kda_neu_acc_kernel(
        C_bmm,
        S_buf,
        Akk_out,
        NTILES,
        LAST: tl.constexpr,
        CPT: tl.constexpr,
        BT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BT * BT)
        for c in range(CPT):
            tid = pid * CPT + c
            if tid < NTILES:
                t64 = tid.to(tl.int64)
                base = t64 * (2 * BT * BT)
                r_new = tl.load(C_bmm + base + offs)
                prod = tl.load(C_bmm + base + BT * BT + offs)
                s_old = tl.load(S_buf + base + BT * BT + offs).to(tl.float32)
                s_new = s_old + prod
                if LAST:
                    tl.store(
                        Akk_out + t64 * BT * BT + offs,
                        s_new.to(Akk_out.dtype.element_ty),
                    )
                else:
                    tl.store(S_buf + base + offs, r_new.to(tl.bfloat16))
                    tl.store(S_buf + base + BT * BT + offs, s_new.to(tl.bfloat16))

    def _raw_kda_intra_decomposed(
        q,
        k,
        g,
        beta,
        ws,
        aqk,
        akk,
        decay,
        beta_out,
        lower_bound,
        scale,
        A_log,
        dt_bias,
        cu_seqlens,
        chunk_indices,
        T,
        nc,
        slots,
        B,
        H,
        HV,
        K,
        bt,
    ):
        NTILES = slots * HV
        G_BMM = min(160, max(40, (NTILES + 15) // 16))
        CPT_BMM = triton.cdiv(NTILES, G_BMM)
        Lmat = q.new_empty(NTILES, 2 * bt, K, dtype=torch.bfloat16)
        Rmat = q.new_empty(NTILES, K, bt, dtype=torch.bfloat16)
        Gram = q.new_empty(NTILES, 2 * bt, bt, dtype=torch.float32)
        S_buf = q.new_empty(NTILES, 2 * bt, bt, dtype=torch.bfloat16)
        C_l2 = q.new_empty(NTILES, bt, bt, dtype=torch.float32)
        C_bmm = q.new_empty(NTILES, 2 * bt, bt, dtype=torch.float32)

        prep_grid0 = max(1, min(nc, 320 // max(1, B * HV)))
        _raw_kda_prep_vec_kernel[(prep_grid0, B * HV)](
            q.contiguous(),
            k.contiguous(),
            g.contiguous(),
            beta.contiguous(),
            A_log.contiguous(),
            dt_bias.contiguous(),
            ws,
            Lmat,
            Rmat,
            decay,
            beta_out,
            lower_bound,
            RCP_LN2,
            1e-6,
            cu_seqlens,
            chunk_indices,
            T,
            nc if cu_seqlens is None else slots,
            H=H,
            HV=HV,
            K=K,
            BT=bt,
        )
        _raw_kda_gram_bmm_kernel[(G_BMM,)](
            Lmat, Rmat, Gram, NTILES, CPT=CPT_BMM, BT=bt, K=K
        )
        _raw_kda_inv_init_kernel[(G_BMM,)](
            Gram, beta_out, S_buf, aqk, scale, NTILES, CPT=CPT_BMM, BT=bt
        )
        _raw_kda_l2_bmm_kernel[(G_BMM,)](S_buf, C_l2, NTILES, CPT=CPT_BMM, BT=bt)
        _raw_kda_l2_pack_kernel[(G_BMM,)](C_l2, S_buf, NTILES, CPT=CPT_BMM, BT=bt)
        # Order-15 Neumann inverse: three doubling stages after L^2.
        for _ in range(3):
            _raw_kda_neu_bmm_kernel[(G_BMM,)](S_buf, C_bmm, NTILES, CPT=CPT_BMM, BT=bt)
            _raw_kda_neu_acc_kernel[(G_BMM,)](
                C_bmm,
                S_buf,
                akk,
                NTILES,
                LAST=(_ == 2),
                CPT=CPT_BMM,
                BT=bt,
            )

    def _raw_kda_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        state_v_first,
        cu_seqlens,
        chunk_indices,
        lower_bound,
        A_log,
        dt_bias,
    ):
        B, T, H, K = q.shape
        HV, V = v.shape[2:]
        N = B if cu_seqlens is None else len(cu_seqlens) - 1
        # External indices describe the public 16-token chunks. Widen only
        # for long BF16 prefills that fit one complete state tile in UB.
        wide = (
            chunk_indices is None
            and K == V == 128
            and T >= 128 * (max(1, N) if cu_seqlens is not None else 1)
            and all(x.dtype == torch.bfloat16 for x in (q, k, v, g, beta))
            and lower_bound == -5.0
            and initial_state is not None
            and initial_state.dtype == torch.float32
            and state_v_first
        )
        bt = 32 if wide else 16
        if scale is None:
            scale = K**-0.5
        if cu_seqlens is None:
            nc = triton.cdiv(T, bt)
            slots = B * nc
        else:
            cu_seqlens = cu_seqlens.contiguous()
            slots = T // bt + N
            if chunk_indices is None:
                chunk_indices = torch.empty(
                    (slots, 2), device=q.device, dtype=torch.int32
                )
                if N:
                    _index_chunks[(N,)](cu_seqlens, chunk_indices, bt)
            else:
                chunk_indices = chunk_indices.contiguous()
            nc = len(chunk_indices)

        out = v.new_empty(v.shape)
        ht = None
        if output_final_state:
            shape = (N, HV, V, K) if state_v_first else (N, HV, K, V)
            ht = v.new_empty(shape, dtype=torch.float32)
        if not N or not HV:
            return out, ht

        # Each chunk/head owns adjacent W, QG and KG planes. The
        # recurrence only needs the terminal decay of each chunk.
        ws = q.new_empty(slots, HV, 3, bt, K)
        aqk = q.new_empty(slots, HV, bt, bt)
        akk = torch.empty_like(aqk)
        decay = q.new_empty(slots, HV, K, dtype=torch.float32)
        beta_out = q.new_empty(slots, HV, bt, dtype=torch.float32)

        if nc:
            if bt == 32:
                _raw_kda_intra_decomposed(
                    q,
                    k,
                    g,
                    beta,
                    ws,
                    aqk,
                    akk,
                    decay,
                    beta_out,
                    lower_bound,
                    scale,
                    A_log,
                    dt_bias,
                    cu_seqlens,
                    chunk_indices,
                    T,
                    nc,
                    slots,
                    B,
                    H,
                    HV,
                    K,
                    bt,
                )
            else:
                # Reuse programs across chunks to amortize mixed Cube/Vector setup.
                programs = min(nc, max(1, MAX_GRID_BLOCKS // (B * HV)))
                _raw_kda_intra_kernel[(programs, B * HV)](
                    q.contiguous(),
                    k.contiguous(),
                    g.contiguous(),
                    beta.contiguous(),
                    ws,
                    aqk,
                    akk,
                    decay,
                    beta_out,
                    A_log.contiguous(),
                    dt_bias.contiguous(),
                    lower_bound,
                    scale,
                    RCP_LN2,
                    1e-6,
                    cu_seqlens,
                    chunk_indices,
                    T,
                    nc,
                    H=H,
                    HV=HV,
                    K=K,
                    BT=bt,
                )

        bv = 128 if bt == 32 else (64 if K <= 128 else 32)
        _raw_kda_state_output_kernel[(triton.cdiv(V, bv), N * HV)](
            v.contiguous(),
            beta_out,
            decay,
            aqk,
            akk,
            out,
            ws,
            initial_state.contiguous() if initial_state is not None else None,
            ht,
            cu_seqlens,
            scale,
            T,
            HV=HV,
            K=K,
            V=V,
            BT=bt,
            BV=bv,
            STATE_V_FIRST=state_v_first,
        )
        return out, ht

    def ascend_tle_chunk_kda_fwd_infer(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        chunk_size: int = 16,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        gate_mode: int = 0,
        pre_sigmoid_beta: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if scale is None:
            scale = q.shape[-1] ** -0.5

        # Tile at the Ascend-internal width regardless of the caller's
        # chunk_size: the chunked recurrence is mathematically independent of
        # BT (only fp accumulation order changes), so a wider tile shortens the
        # serial scan without altering the contract. Any chunk_indices built
        # for the caller's width no longer describes our tiling, so rebuild it.
        bt = _ascend_chunk_width(q.shape[-1], v.shape[-1])
        if bt != chunk_size:
            chunk_indices = (
                _prepare_chunk_indices(cu_seqlens, bt)
                if cu_seqlens is not None
                else None
            )
        elif chunk_indices is None and cu_seqlens is not None:
            chunk_indices = _prepare_chunk_indices(cu_seqlens, bt)

        # Memory fallback: the chunk-major h buffer is [chunks, HV, K, V]
        # bf16 (402 MiB at T=32768 H=24). Above the budget -- or when the
        # split is disabled for A/B -- use the portable chunk-at-a-time
        # Triton path instead of materializing h for every chunk.
        if cu_seqlens is None:
            nc_global = q.shape[0] * triton.cdiv(q.shape[1], bt)
        else:
            nc_global = len(chunk_indices)
        h_bytes = nc_global * g.shape[2] * q.shape[-1] * v.shape[-1] * 2
        if _ascend_fused_state() or h_bytes > _ascend_h_budget_bytes():
            # The generic pipeline keeps the caller's gate/beta convention: it
            # activates the gate for the raw-gate entry only. The pre-activated
            # entries already hold the activated gate (already scaled to log2
            # and chunk-cumulated for the cumulative entry), but the generic
            # kernels are handed the caller's own pipeline, so pass through the
            # matching public entry instead of re-deriving the activation here.
            # q/k are always L2-normalised on this path: the TLE pipeline
            # normalises them in its prep kernel and ignores the caller flag.
            if gate_mode == 2:
                return _generic_chunk_kda_fwd_with_cumulative_g(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    cu_seqlens=cu_seqlens,
                    state_v_first=state_v_first,
                    use_qk_l2norm_in_kernel=True,
                )
            if gate_mode == 1:
                return _generic_chunk_kda_fwd(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    cu_seqlens=cu_seqlens,
                    use_qk_l2norm_in_kernel=True,
                )
            return _generic_chunk_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_size=bt,
                A_log=A_log,
                dt_bias=dt_bias,
            )

        ws, Aqk, Akk, g_out, chunk_offsets, NC, NC_global, N = _ascend_kda_fwd_intra(
            q=q,
            k=k,
            g=g,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=bt,
            lower_bound=lower_bound,
            A_log=A_log,
            dt_bias=dt_bias,
            gate_mode=gate_mode,
            pre_sigmoid_beta=pre_sigmoid_beta,
        )

        K = q.shape[-1]
        V = v.shape[-1]
        HV = g.shape[2]

        h_buf = torch.empty(NC_global, HV, K, V, device=q.device, dtype=torch.bfloat16)
        v_new = torch.empty(NC_global, HV, bt, V, device=q.device, dtype=torch.bfloat16)

        final_state = _ascend_kda_fwd_state(
            v=v,
            beta=beta,
            gk=g_out,
            Akk=Akk,
            ws=ws,
            v_new=v_new,
            h_buf=h_buf,
            chunk_offsets=chunk_offsets,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            pre_sigmoid_beta=pre_sigmoid_beta,
        )
        o = _ascend_kda_fwd_output(
            ws=ws,
            Aqk=Aqk,
            v_new=v_new,
            h_buf=h_buf,
            NC=NC,
            NC_global=NC_global,
            v=v,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        return o, final_state


# =============================================================================
# Public entry: validate, then dispatch (TLE if available, else Triton)
# =============================================================================


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    safe_gate: bool = True,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Inference-only implementation of chunk Kimi Delta Attention (Ascend).

    Inputs use seq-first layout: q/k ``[B, T, H, K]``, v/g ``[B, T, HV, *]``,
    and beta ``[B, T, HV]``. q/k L2 norm, gate activation, and beta sigmoid are
    computed inside the kernels. Backend selection defaults to automatic and
    can be forced with ``FLAGGEMS_CHUNK_KDA_BACKEND``.
    """
    logger.debug("GEMS_ASCEND CHUNK_KDA")
    A_log = kwargs.get("A_log")
    dt_bias = kwargs.get("dt_bias")

    _validate_chunk_kda_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
    )

    backend = _chunk_kda_backend()
    if backend == "tle" and not HAS_TLE_KDA:
        raise RuntimeError(
            f"{_BACKEND_ENV}=tle requires Triton TLE >= 3.5.0 "
            "(FlagTree triton on Ascend)"
        )

    if backend in {"auto", "tle"} and HAS_TLE_KDA:
        # Preserve the existing split pipeline for explicit tuning overrides.
        if not any(
            os.environ.get(key)
            for key in (
                _ASCEND_BT_ENV,
                _ASCEND_NEUMANN_STAGES_ENV,
                _FUSED_STATE_ENV,
                _H_BUDGET_ENV,
            )
        ):
            return _raw_kda_prefill(
                q,
                k,
                v,
                g,
                beta,
                scale,
                initial_state,
                output_final_state,
                state_v_first,
                cu_seqlens,
                chunk_indices,
                lower_bound,
                A_log,
                dt_bias,
            )
        if _tle_head_dims_ok(k, v, q.shape[1]):
            return ascend_tle_chunk_kda_fwd_infer(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=chunk_size,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                A_log=A_log,
                dt_bias=dt_bias,
            )

    return _generic_chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        A_log=A_log,
        dt_bias=dt_bias,
    )


# =============================================================================
# vLLM-side KDA entries: activated gate, sigmoid-ed beta
# =============================================================================
#
# ``chunk_kda`` above is the FLA raw-gate entry: it takes the gate before
# activation together with ``A_log``/``dt_bias``/``lower_bound`` and runs the
# activation inside the prep kernel. The vLLM KDA surfaces are the other way
# round -- ``chunk_kda_fwd`` is handed an already-activated per-token gate and
# ``chunk_kda_fwd_with_cumulative_g`` a gate that is already a 16-token local
# log2 cumsum -- and both receive beta after the sigmoid. Forwarding either of
# them to ``chunk_kda`` would activate the gate twice, so they route the same
# TLE pipeline with ``GATE_MODE``/``PRE_SIGMOID_BETA`` selecting the gate and
# beta convention instead. ``FLAGGEMS_CHUNK_KDA_BACKEND``/``FG_KDA_BACKEND``
# still fall back to the portable Triton pipeline for A/B and above the h
# budget.


def _dispatch_activated_gate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    *,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    gate_mode: int,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Shared dispatch for the two activated-gate entries."""
    backend = _chunk_kda_backend()
    if backend == "tle" and not HAS_TLE_KDA:
        raise RuntimeError(
            f"{_BACKEND_ENV}=tle requires Triton TLE >= 3.5.0 "
            "(FlagTree triton on Ascend)"
        )

    if (
        backend in {"auto", "tle"}
        and HAS_TLE_KDA
        and _tle_head_dims_ok(k, v, q.shape[1])
    ):
        return ascend_tle_chunk_kda_fwd_infer(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=16,
            gate_mode=gate_mode,
            pre_sigmoid_beta=True,
        )

    if backend != "triton" and _staged_activated_ok(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
    ):
        return _ascend_staged_activated_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            state_v_first=state_v_first,
            gate_mode=gate_mode,
        )

    if gate_mode == 2:
        return _generic_chunk_kda_fwd_with_cumulative_g(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            state_v_first=state_v_first,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    return _generic_chunk_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


# =============================================================================
# Staged BT=64 path for dense wide-head short sequences
# =============================================================================
#
# The monolithic KDA kernel keeps BT=32 for K/V=128 because its prepare tile
# would overflow the 192 KiB UB budget on 910B, while the TLE pipeline only
# takes over at T>=2048.  The K=128/T=512 benchmark therefore falls to the
# generic Triton path.  Reuse the existing FLA staged kernels at BT=64 (KKT ->
# triangular inverse -> w/u -> state recurrence -> output) keeps each tile
# small enough for 910B and avoids the UB overflow of the old BT=64 prepare
# kernel.  Metadata for the dense B=1 case is synthesized once per (device, T)
# so the KKT kernel can take its Ascend packed-910B specialization.

_STAGED_LN2 = 0.6931471805599453
_STAGED_DENSE_META: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


@libentry()
@triton.jit(do_not_specialize=["N", "K"])
def _staged_norm_ascend(X, Y, N, K, BLOCK: tl.constexpr, ROWS: tl.constexpr):
    _norm_rows(X, Y, N, K, BLOCK, ROWS)


def _staged_dense_meta(
    device: torch.device, t: int, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), t, chunk_size)
    cached = _STAGED_DENSE_META.get(key)
    if cached is not None:
        return cached
    nt = t // chunk_size
    cu = torch.tensor([0, t], dtype=torch.int32, device=device)
    chunk_indices = torch.tensor(
        [[0, i] for i in range(nt)], dtype=torch.int32, device=device
    )
    if len(_STAGED_DENSE_META) >= 16:
        _STAGED_DENSE_META.clear()
    _STAGED_DENSE_META[key] = (cu, chunk_indices)
    return cu, chunk_indices


def _staged_activated_ok(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None,
    use_qk_l2norm_in_kernel: bool,
) -> bool:
    if q.ndim != 4:
        return False
    b, t, h, dk = q.shape
    if (
        b != 1
        or t <= 0
        or t > 1024
        or t % 64 != 0
        or dk != 128
        or k.shape != q.shape
        or v.shape != (b, t, h, 128)
        or beta.shape != (b, t, h)
        or g.shape != q.shape
    ):
        return False
    if q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if g.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if beta.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if not use_qk_l2norm_in_kernel or cu_seqlens is not None:
        return False
    if not (
        q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and g.is_contiguous()
        and beta.is_contiguous()
    ):
        return False
    if initial_state is not None and not initial_state.is_contiguous():
        return False
    return True


# Fixed launch configs for the Ascend staged BT=64 path (K=V=128, T<=1024).
# Pinning one config per tuner makes LibTuner/Autotuner take the
# len(configs)==1 branch and skip runtime benchmarking, matching the other
# Ascend operators that ship tuned single configs.
_STAGED_FIXED_TUNER_CACHE = None


def _staged_inner_tuner(obj):
    cur = obj
    for _ in range(6):
        if isinstance(getattr(cur, "configs", None), list):
            return cur
        cur = getattr(cur, "fn", None)
        if cur is None:
            return None
    return None


def _staged_fixed_tuner_objects():
    global _STAGED_FIXED_TUNER_CACHE
    if _STAGED_FIXED_TUNER_CACHE is None:
        from flaggems_vllm.ops.FLA.chunk_delta_h import (
            chunk_gated_delta_rule_fwd_kernel_h_blockdim64 as _dh,
        )
        from flaggems_vllm.ops.FLA.chunk_gla import chunk_gla_fwd_kernel_o as _gla
        from flaggems_vllm.ops.FLA.chunk_gla import (
            chunk_gla_fwd_kernel_o_tle as _gla_tle,
        )
        from flaggems_vllm.ops.FLA.solve_tril import (
            merge_16x16_to_64x64_inverse_kernel as _merge,
        )

        _STAGED_FIXED_TUNER_CACHE = {
            "merge": _staged_inner_tuner(_merge),
            "delta_h": _staged_inner_tuner(_dh),
            "gla_tle": _staged_inner_tuner(_gla_tle),
            "gla": _staged_inner_tuner(_gla),
        }
    return _STAGED_FIXED_TUNER_CACHE


def _pin_staged_fixed_configs(t, dtype, dk, dv):
    if dk != 128 or dv != 128 or t > 1024:
        return
    fp16 = dtype == torch.float16
    cfgs = {
        "merge": triton.Config({}, num_warps=8, num_stages=2 if fp16 else 5),
        "delta_h": triton.Config({"BV": 64}, num_warps=2 if fp16 else 4, num_stages=3),
        "gla_tle": triton.Config(
            {"BK": 64, "BV": 128, "B_VCHUNK": 1}, num_warps=4, num_stages=4
        ),
        "gla": triton.Config({"BK": 64, "BV": 128}, num_warps=4, num_stages=4),
    }
    for name, tuner in _staged_fixed_tuner_objects().items():
        if tuner is not None:
            tuner.configs = [cfgs[name]]


def _ascend_staged_activated_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    *,
    state_v_first: bool,
    gate_mode: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    b, t, h, dk = q.shape
    scale = dk**-0.5 if scale is None else float(scale)
    _pin_staged_fixed_configs(t, q.dtype, dk, v.shape[-1])

    qn = torch.empty_like(q)
    kn = torch.empty_like(k)
    n_rows = b * t * h
    rows = 32
    key_tile = max(64 if t <= 256 else 1, triton.next_power_of_2(dk))
    for x, y in ((q, qn), (k, kn)):
        _staged_norm_ascend[(triton.cdiv(n_rows, rows),)](
            x,
            y,
            n_rows,
            dk,
            key_tile,
            rows,
            num_warps=4,
            num_stages=2,
        )

    if gate_mode == 1:
        gate_log2 = torch.empty((b, t, h, dk), dtype=torch.float32, device=q.device)
        gate_bd = min(triton.next_power_of_2(dk), 64)
        _kda_gate_chunk_cumsum_kernel[(triton.cdiv(t, 64), h, b)](
            g,
            gate_log2,
            t,
            g.stride(0),
            g.stride(1),
            gate_log2.stride(0),
            gate_log2.stride(1),
            h,
            dk,
            64,
            64,
            gate_bd,
            RCP_LN2,
            num_warps=4,
        )
    else:
        gv = g.float().view(b, t // 64, 4, 16, h, dk)
        ends = gv[:, :, :, 15, :, :]
        prefix = ends.cumsum(dim=2) - ends
        gate_log2 = (gv + prefix.unsqueeze(3)).reshape(b, t, h, dk).contiguous()

    beta32 = beta.to(torch.float32)
    cu, chunk_indices = _staged_dense_meta(q.device, t, 64)
    a, aqk = chunk_kda_scaled_dot_kkt_fwd(
        qn,
        kn,
        gk=gate_log2,
        beta=beta32,
        scale=scale,
        cu_seqlens=cu,
        chunk_indices=chunk_indices,
        chunk_size=64,
        output_dtype=torch.float32,
    )
    a_inv = solve_tril(a, cu_seqlens=None, output_dtype=q.dtype)
    w, u, _, kg = _staged_recompute_w_u_fwd(
        k=kn,
        v=v,
        beta=beta32,
        A=a_inv,
        q=None,
        gk=gate_log2,
        cu_seqlens=None,
        chunk_indices=None,
    )

    h0 = initial_state
    if h0 is not None and state_v_first:
        h0 = h0.transpose(-1, -2).contiguous()
    h_buf, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w,
        u=u,
        gk=gate_log2 * _STAGED_LN2,
        initial_state=h0,
        output_final_state=output_final_state,
        chunk_size=64,
        save_new_value=True,
        cu_seqlens=None,
    )
    if state_v_first:
        h_buf = h_buf.transpose(-1, -2).contiguous()
        if final_state is not None:
            final_state = final_state.transpose(-1, -2).contiguous()
    o = chunk_gla_fwd_o_gk(
        q=qn,
        v=v_new,
        g=gate_log2,
        A=aqk,
        h=h_buf,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=None,
        chunk_size=64,
        chunk_indices=None,
    )
    return o, final_state


def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Inference KDA over a per-token activated gate (vLLM ``chunk_kda_fwd``).

    ``g`` holds the *activated* gate in natural-log units -- ``g[b, t, h, k]``
    is the log decay of token ``t``, i.e. the caller already applied
    ``lower_bound * sigmoid(A_log * (x + dt_bias))`` -- and ``beta`` is already
    sigmoid-ed. The chunk-local cumulative sum is formed here at the Ascend
    tiling width, so no ``A_log``/``dt_bias``/``lower_bound`` is taken. q/k L2
    norm stays inside the kernels, and ``initial_state`` plus the returned final
    state use the V-first ``[N, HV, V, K]`` layout of the generic entry.
    """
    _validate_chunk_kda_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        A_log=None,
        dt_bias=None,
        chunk_size=16,
        state_v_first=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        safe_gate=False,
        lower_bound=None,
        pre_activated=True,
    )
    return _dispatch_activated_gate(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
        gate_mode=1,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def chunk_kda_fwd_with_cumulative_g(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    state_v_first: bool = False,
    return_h: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Inference KDA over a cumulative gate (vLLM ``chunk_kda_fwd_with_cumulative_g``).

    ``g`` must already be cumulated inside each 16-token chunk and scaled so
    that ``exp2(g)`` reproduces the decay -- the FlagGems/FLA convention
    ``chunk_local_cumsum(x, 16) * RCP_LN2``. The Ascend kernels tile the
    sequence at a wider internal width, so the prep kernel re-bases the
    16-token blocks into the internal tiles (``GATE_MODE=2``) instead of
    re-cumulating them, which keeps the caller's 16-token grain. Training-mode
    inputs, per-chunk state materialisation and ``checkpoint_*`` are rejected
    exactly like the portable entry; ``chunk_indices`` is accepted for signature
    compatibility and rebuilt at the internal tiling width.
    """
    if any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, initial_state)
    ):
        raise RuntimeError(
            "chunk_kda_fwd_with_cumulative_g only supports inference/no-grad mode"
        )
    if checkpoint_state is not None or checkpoint_offsets is not None:
        raise NotImplementedError(
            "checkpoint_state/checkpoint_offsets are not supported: "
            "chunk_kda_fwd_with_cumulative_g is an inference-only entry"
        )
    if return_h:
        raise NotImplementedError(
            "chunk_kda_fwd_with_cumulative_g does not materialise per-chunk states"
        )
    if chunk_size != 16:
        raise ValueError(
            f"chunk_kda_fwd_with_cumulative_g requires chunk_size=16, "
            f"got {chunk_size}"
        )
    _validate_chunk_kda_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        A_log=None,
        dt_bias=None,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        safe_gate=safe_gate,
        lower_bound=None,
        pre_activated=True,
    )
    o, final_state = _dispatch_activated_gate(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        gate_mode=2,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


# ``chunk_kda_with_fused_gate_fwd`` is the one-shot fused-gate entry: gate
# activation, in-chunk cumsum and forward are folded into one call.  This
# backend has no fused-gate kernel of its own, so the entry reuses the tree
# implementation instead of copying it; the real per-backend gains stay on the
# ``chunk_kda_fwd``/``chunk_kda_fwd_with_cumulative_g`` entries above.
#
# Long dense sequences are split into time slices here: a 32768-token call
# folds the whole sequence into a single launch, and the serial h/o pass over
# 2048 chunks trips the AICore watchdog (``507014``) on 910B even with the
# h/o tuning space narrowed.  Slicing with the state carried across slices is
# algebraically exact for the chunked recurrence (every intermediate h/o pass
# already restarts from ``initial_state``) and keeps each launch short.  The
# slice size is fixed at 8192 tokens.
_FUSED_SLICE_T = 8192


def _fused_gate_then_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None,
    scale: float | None,
    lower_bound: float | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
):
    """Materialise the bounded gate, then run the specialised Ascend forward.

    The portable entry materialises the gate and then calls the *shared* Triton
    ``chunk_kda_fwd``; on Ascend that means the fused row pays the plain-Triton
    forward even though ``chunk_kda_fwd`` has a TLE pipeline.  Only the public
    ``chunk_kda_fwd`` dispatch reaches it, so the forward is called here (the
    module-local name resolves to the Ascend entry).
    """
    gate, beta = _fused_gate_beta_impl(
        raw_g, raw_beta, A_log, g_bias, lower_bound, out_dtype=q.dtype
    )
    beta = beta.to(q.dtype)
    wide = (
        os.environ.get(_ASCEND_BT_ENV) is None
        and q.shape[-1] <= 64
        and v.shape[-1] <= 64
    )
    _FUSED_BT_CTX[0] = wide
    try:
        return chunk_kda_fwd(
            q,
            k,
            v,
            gate,
            beta,
            scale,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    finally:
        _FUSED_BT_CTX[0] = False


def chunk_kda_with_fused_gate_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    chunk_size: int = 16,
    state_v_first: bool = True,
    return_h: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
):
    """Fused gate+beta+forward entry with watchdog-safe time slicing.

    Variable-length batches, return-h and checkpoint requests keep the
    unsliced path; everything else is split on ``chunk_size`` boundaries and
    the final state of one slice seeds the next.
    """
    total_t = q.shape[1] if q.ndim == 4 else None
    slice_t = _FUSED_SLICE_T
    if (
        cu_seqlens is not None
        or return_h
        or checkpoint_state is not None
        or checkpoint_offsets is not None
        or total_t is None
        or slice_t <= 0
        or not state_v_first
        or total_t % chunk_size != 0
    ):
        return _generic_chunk_kda_with_fused_gate_fwd(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            g_bias,
            scale,
            initial_state,
            output_final_state,
            lower_bound,
            cu_seqlens,
            out,
            checkpoint_state,
            checkpoint_offsets,
            chunk_size,
            state_v_first,
            return_h,
            use_qk_l2norm_in_kernel,
        )

    if total_t <= slice_t:
        o, state = _fused_gate_then_forward(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            g_bias,
            scale,
            lower_bound,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
        )
        if out is not None:
            out.copy_(o)
            o = out
        return o, (state if output_final_state else None)

    o = None
    state = initial_state
    for start in range(0, total_t, slice_t):
        end = min(start + slice_t, total_t)
        last = end == total_t
        piece, state = _fused_gate_then_forward(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            raw_g[:, start:end],
            raw_beta[:, start:end],
            A_log,
            g_bias,
            scale,
            lower_bound,
            state,
            output_final_state or not last,
            use_qk_l2norm_in_kernel,
        )
        if o is None:
            o = piece.new_empty((piece.shape[0], total_t, *piece.shape[2:]))
        o[:, start:end] = piece
    if out is not None:
        out.copy_(o)
        o = out
    return o, (state if output_final_state else None)


# ``fused_kda_gate_beta`` is specialised in ``fused_kda_gate_beta.py`` above.
# ``fused_kda_gate`` stays on the portable single-pass row kernel.
fused_kda_gate = _generic_fused_kda_gate
