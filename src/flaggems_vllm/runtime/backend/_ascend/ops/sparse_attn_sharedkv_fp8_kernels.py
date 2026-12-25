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

"""Device Triton kernels for Ascend SharedKV FP8 decode."""

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import ensure_cube_mix_mode
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import tle
from flaggems_vllm.runtime.backend._ascend.ops.sparse_attn_sharedkv_fp8_helpers import (
    _HEAD_DIM,
    _HEADS,
    _SUB_HEADS,
    _alloc_dequant_scratch,
    _cube_nd2nz_bf16,
    _cube_pv_bf16,
    _cube_pv_bf16_bounded,
    _cube_qk_192_bf16,
    _cube_qk_bf16,
    _cube_single_tile_split_half,
    _dequant_192_tile,
    _dequant_kv_tile,
    _dequant_single_tile_split_half,
    _load_sink_params,
    _sync_cv,
    _sync_vc,
    _window_cube_step_db_192,
    al,
)


@triton.jit
def _fold_pv_gm_bf16(
    Partial,
    Acc,
    Out,
    req,
    pv_bank_base,
    acc_base,
    head_base,
    alpha_v,
    beta_v,
    scale_v,
    is_first,
    is_last,
):
    """Fold [32, 512] BF16 Partial into L2-GM FP32 Acc / BF16 Out in [32, 128] chunks."""
    head = head_base + tl.arange(0, _SUB_HEADS)
    col128 = tl.arange(0, 128)
    out_base = req.to(tl.int64) * _HEADS * _HEAD_DIM
    for c_off in range(0, _HEAD_DIM, 128):
        cols = c_off + col128
        pv_slice = tl.load(
            Partial + pv_bank_base + head[:, None] * _HEAD_DIM + cols[None, :]
        ).to(tl.float32)
        pv_term = pv_slice * beta_v[:, None]
        if is_first:
            if is_last:
                out_val = (pv_term * scale_v[:, None]).to(tl.bfloat16)
                tl.store(
                    Out + out_base + head[:, None] * _HEAD_DIM + cols[None, :], out_val
                )
            else:
                tl.store(
                    Acc + acc_base + head[:, None] * _HEAD_DIM + cols[None, :], pv_term
                )
        else:
            acc_old = tl.load(
                Acc + acc_base + head[:, None] * _HEAD_DIM + cols[None, :]
            )
            acc_new = acc_old * alpha_v[:, None] + pv_term
            if is_last:
                out_val = (acc_new * scale_v[:, None]).to(tl.bfloat16)
                tl.store(
                    Out + out_base + head[:, None] * _HEAD_DIM + cols[None, :], out_val
                )
            else:
                tl.store(
                    Acc + acc_base + head[:, None] * _HEAD_DIM + cols[None, :], acc_new
                )


@triton.jit
def _compute_lse_weights(
    run_lse, tile_lse, sink_clamped, sink_floor, sink_keep, is_first
):
    """Branchless online-softmax LSE merge + sink scale (minimal V<->S sync)."""
    eff_run_lse = tl.where(is_first, -float("inf"), run_lse)
    m = tl.maximum(eff_run_lse, tile_lse)
    safe_m = tl.maximum(m, -1e30)
    w_old = tl.exp(eff_run_lse - safe_m)
    w_new = tl.exp(tile_lse - safe_m)
    w_tot = w_old + w_new
    inv_w = 1.0 / (w_tot + 1e-30)
    alpha_v = w_old * inv_w
    beta_v = w_new * inv_w
    new_lse = safe_m + tl.log(w_tot)

    safe_f = tl.maximum(new_lse, sink_floor)
    w_att = tl.exp(new_lse - safe_f)
    w_snk = tl.exp(sink_clamped - safe_f)
    scale_v = (w_att * sink_keep) / (w_att + w_snk + 1e-30)
    return alpha_v, beta_v, scale_v, new_lse


# --- Kernel 1: Single-tile decode (SWA 128 & short CFA/SCFA <=256, direct BF16 Fixpipe) ---


@triton.jit
def _window_softmax_and_store(
    Scores,
    Weights,
    CmpIndices,
    Count,
    WinCount,
    MaxCmp,
    sink_clamped,
    sink_floor,
    sink_keep,
    SOFTMAX_SCALE,
    topk,
    slot,
    req,
    head,
    inner,
    TILE_N: tl.constexpr,
    HAS_INDICES: tl.constexpr,
):
    """Numerically stable single-tile softmax with +-inf sink & zero-denom guards."""
    count = tl.load(Count + req)
    bank_base = slot.to(tl.int64) * 64 * TILE_N
    score = tl.load(Scores + bank_base + head[:, None] * TILE_N + inner[None, :])
    if HAS_INDICES:
        win_count = tl.load(WinCount + req)
        tok_valid = _compute_tile_tok_valid(
            CmpIndices,
            MaxCmp,
            req,
            0,
            count,
            win_count,
            topk,
            inner,
            TILE_N,
            True,
        )
        scaled = tl.where(tok_valid[None, :], score * SOFTMAX_SCALE, -float("inf"))
    else:
        scaled = score * SOFTMAX_SCALE
        if count < TILE_N:
            scaled = tl.where((inner < count)[None, :], scaled, -float("inf"))
    safe_max = tl.maximum(tl.max(scaled, 1), sink_floor)
    weight = tl.exp(scaled - safe_max[:, None])
    sink_w = tl.exp(sink_clamped - safe_max)
    denom = tl.sum(weight, 1) + sink_w
    inv_d = sink_keep / (denom + 1e-30)
    prob = weight * inv_d[:, None]
    tl.store(
        Weights + bank_base + head[:, None] * TILE_N + inner[None, :],
        prob.to(tl.bfloat16),
    )


@triton.jit
def _window_cube_step_db(
    Q,
    Tile,
    Scores,
    Weights,
    Out,
    q_l1,
    kv_l1_0,
    kv_l1_1,
    p_l1,
    cc_l0,
    pid,
    programs,
    step,
    steps,
    TILE_N: tl.constexpr,
):
    """One Cube wave iteration with 2-bank L1 KV double buffering (TILE_N <= 128)."""
    req = pid + step * programs
    bank = step & 1
    nbank = 1 - bank
    if step + 1 < steps:
        nreq = req + programs
        _cube_nd2nz_bf16(Q + nreq.to(tl.int64) * 64 * 512, q_l1, 64, 512)
        _sync_vc(nbank, 0, True)
        ntile_ptr = Tile + (pid * 2 + nbank).to(tl.int64) * TILE_N * 512
        nscore_ptr = Scores + (pid * 2 + nbank).to(tl.int64) * 64 * TILE_N
        kv_n_off = tl.where(nbank == 0, kv_l1_0, kv_l1_1)
        _cube_nd2nz_bf16(ntile_ptr, kv_n_off, TILE_N, 512)
        _cube_qk_bf16(q_l1, kv_n_off, cc_l0, nscore_ptr, TILE_N)
        _sync_cv(nbank, 2, False, False)

    _sync_vc(bank, 4, True)
    _cube_nd2nz_bf16(
        Weights + (pid * 2 + bank).to(tl.int64) * 64 * TILE_N, p_l1, 64, TILE_N
    )
    if step + 2 < steps:
        _sync_cv(bank, 6, False, True)
    out_ptr = Out + req.to(tl.int64) * 64 * 512
    kv_c_off = tl.where(bank == 0, kv_l1_0, kv_l1_1)
    _cube_pv_bf16(p_l1, kv_c_off, cc_l0, out_ptr, TILE_N, True)


@triton.jit
def _window_vec_step_db(
    WinCacheI64,
    CmpCacheI64,
    OriTable,
    CmpTable,
    CmpIndices,
    WinStart,
    Count,
    WinCount,
    MaxCmp,
    Sinks,
    Tile,
    Scores,
    Weights,
    sink_clamped,
    sink_floor,
    sink_keep,
    scratch,
    SOFTMAX_SCALE,
    pid,
    sub,
    programs,
    ori_cols,
    cmp_cols,
    topk,
    step,
    steps,
    head,
    inner,
    TILE_N: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    SINGLE_POOL: tl.constexpr,
):
    """One Vector wave iteration for 2-bank L1 pipeline (32-head wide softmax)."""
    req = pid + step * programs
    bank = step & 1
    _sync_cv(bank, 2, True, False)
    _window_softmax_and_store(
        Scores,
        Weights,
        CmpIndices,
        Count,
        WinCount,
        MaxCmp,
        sink_clamped,
        sink_floor,
        sink_keep,
        SOFTMAX_SCALE,
        topk,
        pid * 2 + bank,
        req,
        head,
        inner,
        TILE_N,
        HAS_INDICES,
    )
    _sync_vc(bank, 4, False)
    if step + 2 < steps:
        _sync_cv(bank, 6, True, True)
        freq = req + 2 * programs
        _dequant_kv_tile(
            freq,
            0,
            pid * 2 + bank,
            sub,
            WinCacheI64,
            CmpCacheI64,
            OriTable,
            CmpTable,
            CmpIndices,
            tl.load(WinStart + freq),
            tl.load(WinCount + freq),
            tl.load(Count + freq),
            tl.load(MaxCmp + freq),
            ori_cols,
            cmp_cols,
            topk,
            Tile,
            scratch,
            DEQUANT_ROWS,
            TILE_N,
            HAS_INDICES,
            SINGLE_POOL,
        )
        _sync_vc(bank, 0, False)


@triton.jit
def _sharedkv_fp8_window_kernel(
    Q,
    WinCacheI64,
    CmpCacheI64,
    OriTable,
    CmpTable,
    CmpIndices,
    WinStart,
    Count,
    WinCount,
    MaxCmp,
    Sinks,
    Tile,
    Scores,
    Weights,
    Out,
    SOFTMAX_SCALE,
    batch,
    programs,
    ori_cols,
    cmp_cols,
    topk,
    TILE_N: tl.constexpr,
    CONST_STEPS: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr,
    SCRATCH_COLS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    SINGLE_POOL: tl.constexpr,
    CFA192_OPT: tl.constexpr = True,
):
    """Single-tile decode (SWA 128 & short CFA/SCFA <=256) with direct BF16 output."""
    pid = tl.program_id(0)

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, Scores)
        q_l1: tl.constexpr = 0
        cc_l0: tl.constexpr = 0
        kv_bytes: tl.constexpr = TILE_N * 1024
        kv_l1_0: tl.constexpr = 65536
        kv_l1_1: tl.constexpr = kv_l1_0 + kv_bytes
        p_l1_single: tl.constexpr = kv_l1_0 + kv_bytes
        p_l1_db: tl.constexpr = kv_l1_1 + kv_bytes
        tl.static_assert(TILE_N == 128 or TILE_N == 256)
        # Single-bank L1 fits within 512 KiB; double-bank fits within 1 MiB (910B L1).
        tl.static_assert(p_l1_single + 64 * TILE_N * 2 <= 512 * 1024)
        tl.static_assert(p_l1_db + 64 * TILE_N * 2 <= 1024 * 1024)

        if CONST_STEPS == 1 and TILE_N == 256:
            count0 = tl.load(Count + pid)
            _cube_single_tile_split_half(
                Q,
                Tile,
                Scores,
                Weights,
                Out,
                q_l1,
                cc_l0,
                pid,
                pid,
                pid,
                count0,
                TILE_N,
                CFA192_OPT,
            )
        elif CONST_STEPS == 1:
            count0 = tl.load(Count + pid)
            _cube_nd2nz_bf16(Q + pid.to(tl.int64) * 64 * 512, q_l1, 64, 512)
            _sync_vc(0, 0, True)
            _cube_nd2nz_bf16(
                Tile + pid.to(tl.int64) * TILE_N * 512, kv_l1_0, TILE_N, 512
            )
            _cube_qk_bf16(
                q_l1, kv_l1_0, cc_l0, Scores + pid.to(tl.int64) * 64 * TILE_N, TILE_N
            )
            _sync_cv(0, 2, False, False)
            _sync_vc(0, 4, True)
            _cube_nd2nz_bf16(
                Weights + pid.to(tl.int64) * 64 * TILE_N, p_l1_single, 64, TILE_N
            )
            _cube_pv_bf16_bounded(
                p_l1_single,
                kv_l1_0,
                cc_l0,
                Out + pid.to(tl.int64) * 64 * 512,
                count0,
                TILE_N,
                True,
            )
        elif TILE_N <= 128:
            _cube_nd2nz_bf16(Q + pid.to(tl.int64) * 64 * 512, q_l1, 64, 512)
            _sync_vc(0, 0, True)
            _cube_nd2nz_bf16(
                Tile + (pid * 2).to(tl.int64) * TILE_N * 512, kv_l1_0, TILE_N, 512
            )
            _cube_qk_bf16(
                q_l1,
                kv_l1_0,
                cc_l0,
                Scores + (pid * 2).to(tl.int64) * 64 * TILE_N,
                TILE_N,
            )
            _sync_cv(0, 2, False, False)
            if CONST_STEPS > 1:
                for step in tl.static_range(0, CONST_STEPS):
                    _window_cube_step_db(
                        Q,
                        Tile,
                        Scores,
                        Weights,
                        Out,
                        q_l1,
                        kv_l1_0,
                        kv_l1_1,
                        p_l1_db,
                        cc_l0,
                        pid,
                        programs,
                        step,
                        CONST_STEPS,
                        TILE_N,
                    )
            else:
                steps = (batch - pid + programs - 1) // programs
                for step in range(steps):
                    _window_cube_step_db(
                        Q,
                        Tile,
                        Scores,
                        Weights,
                        Out,
                        q_l1,
                        kv_l1_0,
                        kv_l1_1,
                        p_l1_db,
                        cc_l0,
                        pid,
                        programs,
                        step,
                        steps,
                        TILE_N,
                    )
        else:
            steps = (
                CONST_STEPS
                if CONST_STEPS > 1
                else (batch - pid + programs - 1) // programs
            )
            ran_192 = tl.full((), False, dtype=tl.int1)
            if CFA192_OPT:
                max_c = tl.zeros((), dtype=tl.int32)
                for s in range(steps):
                    max_c = tl.maximum(max_c, tl.load(Count + pid + s * programs))
                if max_c <= 192:
                    # 192-token 2-bank L1 pipeline: Q 64K + KV0 192K + KV1 192K + P 24K = 472K <= 512K.
                    kv192_l1_0: tl.constexpr = 65536
                    kv192_l1_1: tl.constexpr = 262144
                    p192_l1_0: tl.constexpr = 458752
                    p192_l1_1: tl.constexpr = 475136
                    tl.static_assert(p192_l1_1 + 8192 <= 512 * 1024)
                    count0 = tl.load(Count + pid)
                    _cube_nd2nz_bf16(Q + pid.to(tl.int64) * 64 * 512, q_l1, 64, 512)
                    _sync_vc(0, 0, True)
                    _cube_qk_192_bf16(
                        q_l1, kv192_l1_0, cc_l0, Tile, Scores, pid * 2, count0
                    )
                    _sync_cv(0, 2, False, False)
                    for step in range(steps):
                        _window_cube_step_db_192(
                            Q,
                            Tile,
                            Scores,
                            Weights,
                            Out,
                            Count,
                            q_l1,
                            kv192_l1_0,
                            kv192_l1_1,
                            p192_l1_0,
                            p192_l1_1,
                            cc_l0,
                            pid,
                            programs,
                            step,
                            steps,
                        )
                    ran_192 = tl.full((), True, dtype=tl.int1)
            if not ran_192:
                for step in range(steps):
                    req = pid + step * programs
                    bank = step & 1
                    slot = pid * 2 + bank
                    count = tl.load(Count + req)
                    _cube_single_tile_split_half(
                        Q,
                        Tile,
                        Scores,
                        Weights,
                        Out,
                        q_l1,
                        cc_l0,
                        req,
                        slot,
                        req,
                        count,
                        TILE_N,
                        CFA192_OPT,
                    )
                    if step + 2 < steps:
                        _sync_cv(bank, 6, False, True)

    with al.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id()
        head_base = sub * _SUB_HEADS

        steps = (
            CONST_STEPS if CONST_STEPS > 1 else (batch - pid + programs - 1) // programs
        )
        # Fire dequant(0) and wake Cube FIRST so setup overlaps QK(0).
        slot0 = pid if CONST_STEPS == 1 else pid * 2
        scratch = _alloc_dequant_scratch(DEQUANT_ROWS, SCRATCH_COLS)

        if TILE_N == 256 and CONST_STEPS != 1 and CFA192_OPT:
            max_c = tl.zeros((), dtype=tl.int32)
            for s in range(steps):
                max_c = tl.maximum(max_c, tl.load(Count + pid + s * programs))
            if max_c <= 192:
                _dequant_192_tile(
                    pid,
                    pid * 2,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + pid),
                    tl.load(WinCount + pid),
                    tl.load(Count + pid),
                    tl.load(MaxCmp + pid),
                    ori_cols,
                    cmp_cols,
                    topk,
                    Tile,
                    scratch,
                    HAS_INDICES,
                    SINGLE_POOL,
                )
                _sync_vc(0, 0, False)
                if steps > 1:
                    req1 = pid + programs
                    _dequant_192_tile(
                        req1,
                        pid * 2 + 1,
                        sub,
                        WinCacheI64,
                        CmpCacheI64,
                        OriTable,
                        CmpTable,
                        CmpIndices,
                        tl.load(WinStart + req1),
                        tl.load(WinCount + req1),
                        tl.load(Count + req1),
                        tl.load(MaxCmp + req1),
                        ori_cols,
                        cmp_cols,
                        topk,
                        Tile,
                        scratch,
                        HAS_INDICES,
                        SINGLE_POOL,
                    )
                    _sync_vc(1, 0, False)
                inner = tl.arange(0, TILE_N)
                head0 = head_base + tl.arange(0, 16)
                head1 = head_base + 16 + tl.arange(0, 16)
                sink_clamped_0, sink_floor_0, sink_keep_0 = _load_sink_params(
                    Sinks, head0
                )
                sink_clamped_1, sink_floor_1, sink_keep_1 = _load_sink_params(
                    Sinks, head1
                )
                for step in range(steps):
                    req = pid + step * programs
                    bank = step & 1
                    _sync_cv(bank, 2, True, False)
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_0,
                        sink_floor_0,
                        sink_keep_0,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head0,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_1,
                        sink_floor_1,
                        sink_keep_1,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head1,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _sync_vc(bank, 4, False)
                    if step + 2 < steps:
                        _sync_cv(bank, 6, True, True)
                        freq = req + 2 * programs
                        _dequant_192_tile(
                            freq,
                            pid * 2 + bank,
                            sub,
                            WinCacheI64,
                            CmpCacheI64,
                            OriTable,
                            CmpTable,
                            CmpIndices,
                            tl.load(WinStart + freq),
                            tl.load(WinCount + freq),
                            tl.load(Count + freq),
                            tl.load(MaxCmp + freq),
                            ori_cols,
                            cmp_cols,
                            topk,
                            Tile,
                            scratch,
                            HAS_INDICES,
                            SINGLE_POOL,
                        )
                        _sync_vc(bank, 0, False)
            else:
                _dequant_single_tile_split_half(
                    pid,
                    0,
                    slot0,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + pid),
                    tl.load(WinCount + pid),
                    tl.load(Count + pid),
                    tl.load(MaxCmp + pid),
                    ori_cols,
                    cmp_cols,
                    topk,
                    Tile,
                    SCRATCH_COLS,
                    TILE_N,
                    HAS_INDICES,
                    SINGLE_POOL,
                    scratch,
                    CFA192_OPT,
                )
                inner = tl.arange(0, TILE_N)
                head0 = head_base + tl.arange(0, 16)
                head1 = head_base + 16 + tl.arange(0, 16)
                sink_clamped_0, sink_floor_0, sink_keep_0 = _load_sink_params(
                    Sinks, head0
                )
                sink_clamped_1, sink_floor_1, sink_keep_1 = _load_sink_params(
                    Sinks, head1
                )
                for step in range(steps):
                    req = pid + step * programs
                    bank = step & 1
                    nbank = 1 - bank
                    _sync_cv(0, 2, True, False)
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_0,
                        sink_floor_0,
                        sink_keep_0,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head0,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_1,
                        sink_floor_1,
                        sink_keep_1,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head1,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _sync_vc(0, 4, False)
                    if step >= 1 and step + 1 < steps:
                        _sync_cv(nbank, 6, True, True)
                    if step + 1 < steps:
                        nreq = req + programs
                        _dequant_single_tile_split_half(
                            nreq,
                            0,
                            pid * 2 + nbank,
                            sub,
                            WinCacheI64,
                            CmpCacheI64,
                            OriTable,
                            CmpTable,
                            CmpIndices,
                            tl.load(WinStart + nreq),
                            tl.load(WinCount + nreq),
                            tl.load(Count + nreq),
                            tl.load(MaxCmp + nreq),
                            ori_cols,
                            cmp_cols,
                            topk,
                            Tile,
                            SCRATCH_COLS,
                            TILE_N,
                            HAS_INDICES,
                            SINGLE_POOL,
                            scratch,
                            CFA192_OPT,
                        )
        elif TILE_N == 256:
            _dequant_single_tile_split_half(
                pid,
                0,
                slot0,
                sub,
                WinCacheI64,
                CmpCacheI64,
                OriTable,
                CmpTable,
                CmpIndices,
                tl.load(WinStart + pid),
                tl.load(WinCount + pid),
                tl.load(Count + pid),
                tl.load(MaxCmp + pid),
                ori_cols,
                cmp_cols,
                topk,
                Tile,
                SCRATCH_COLS,
                TILE_N,
                HAS_INDICES,
                SINGLE_POOL,
                scratch,
                CFA192_OPT,
            )
            inner = tl.arange(0, TILE_N)
            head0 = head_base + tl.arange(0, 16)
            head1 = head_base + 16 + tl.arange(0, 16)
            sink_clamped_0, sink_floor_0, sink_keep_0 = _load_sink_params(Sinks, head0)
            sink_clamped_1, sink_floor_1, sink_keep_1 = _load_sink_params(Sinks, head1)
            if CONST_STEPS == 1:
                _sync_cv(0, 2, True, False)
                _window_softmax_and_store(
                    Scores,
                    Weights,
                    CmpIndices,
                    Count,
                    WinCount,
                    MaxCmp,
                    sink_clamped_0,
                    sink_floor_0,
                    sink_keep_0,
                    SOFTMAX_SCALE,
                    topk,
                    slot0,
                    pid,
                    head0,
                    inner,
                    TILE_N,
                    HAS_INDICES,
                )
                _window_softmax_and_store(
                    Scores,
                    Weights,
                    CmpIndices,
                    Count,
                    WinCount,
                    MaxCmp,
                    sink_clamped_1,
                    sink_floor_1,
                    sink_keep_1,
                    SOFTMAX_SCALE,
                    topk,
                    slot0,
                    pid,
                    head1,
                    inner,
                    TILE_N,
                    HAS_INDICES,
                )
                _sync_vc(0, 4, False)
            else:
                for step in range(steps):
                    req = pid + step * programs
                    bank = step & 1
                    nbank = 1 - bank
                    _sync_cv(0, 2, True, False)
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_0,
                        sink_floor_0,
                        sink_keep_0,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head0,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _window_softmax_and_store(
                        Scores,
                        Weights,
                        CmpIndices,
                        Count,
                        WinCount,
                        MaxCmp,
                        sink_clamped_1,
                        sink_floor_1,
                        sink_keep_1,
                        SOFTMAX_SCALE,
                        topk,
                        pid * 2 + bank,
                        req,
                        head1,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    _sync_vc(0, 4, False)
                    if step >= 1 and step + 1 < steps:
                        _sync_cv(nbank, 6, True, True)
                    if step + 1 < steps:
                        nreq = req + programs
                        _dequant_single_tile_split_half(
                            nreq,
                            0,
                            pid * 2 + nbank,
                            sub,
                            WinCacheI64,
                            CmpCacheI64,
                            OriTable,
                            CmpTable,
                            CmpIndices,
                            tl.load(WinStart + nreq),
                            tl.load(WinCount + nreq),
                            tl.load(Count + nreq),
                            tl.load(MaxCmp + nreq),
                            ori_cols,
                            cmp_cols,
                            topk,
                            Tile,
                            SCRATCH_COLS,
                            TILE_N,
                            HAS_INDICES,
                            SINGLE_POOL,
                            scratch,
                            CFA192_OPT,
                        )
        else:
            _dequant_kv_tile(
                pid,
                0,
                slot0,
                sub,
                WinCacheI64,
                CmpCacheI64,
                OriTable,
                CmpTable,
                CmpIndices,
                tl.load(WinStart + pid),
                tl.load(WinCount + pid),
                tl.load(Count + pid),
                tl.load(MaxCmp + pid),
                ori_cols,
                cmp_cols,
                topk,
                Tile,
                scratch,
                DEQUANT_ROWS,
                TILE_N,
                HAS_INDICES,
                SINGLE_POOL,
            )
            _sync_vc(0, 0, False)
            if CONST_STEPS != 1 and (CONST_STEPS > 1 or steps > 1):
                req1 = pid + programs
                _dequant_kv_tile(
                    req1,
                    0,
                    pid * 2 + 1,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + req1),
                    tl.load(WinCount + req1),
                    tl.load(Count + req1),
                    tl.load(MaxCmp + req1),
                    ori_cols,
                    cmp_cols,
                    topk,
                    Tile,
                    scratch,
                    DEQUANT_ROWS,
                    TILE_N,
                    HAS_INDICES,
                    SINGLE_POOL,
                )
                _sync_vc(1, 0, False)

            inner = tl.arange(0, TILE_N)
            head = head_base + tl.arange(0, _SUB_HEADS)
            sink_clamped, sink_floor, sink_keep = _load_sink_params(Sinks, head)

            if CONST_STEPS == 1:
                _sync_cv(0, 2, True, False)
                _window_softmax_and_store(
                    Scores,
                    Weights,
                    CmpIndices,
                    Count,
                    WinCount,
                    MaxCmp,
                    sink_clamped,
                    sink_floor,
                    sink_keep,
                    SOFTMAX_SCALE,
                    topk,
                    slot0,
                    pid,
                    head,
                    inner,
                    TILE_N,
                    HAS_INDICES,
                )
                _sync_vc(0, 4, False)
            elif CONST_STEPS > 1:
                for step in tl.static_range(0, CONST_STEPS):
                    _window_vec_step_db(
                        WinCacheI64,
                        CmpCacheI64,
                        OriTable,
                        CmpTable,
                        CmpIndices,
                        WinStart,
                        Count,
                        WinCount,
                        MaxCmp,
                        Sinks,
                        Tile,
                        Scores,
                        Weights,
                        sink_clamped,
                        sink_floor,
                        sink_keep,
                        scratch,
                        SOFTMAX_SCALE,
                        pid,
                        sub,
                        programs,
                        ori_cols,
                        cmp_cols,
                        topk,
                        step,
                        CONST_STEPS,
                        head,
                        inner,
                        TILE_N,
                        DEQUANT_ROWS,
                        HAS_INDICES,
                        SINGLE_POOL,
                    )
            else:
                for step in range(steps):
                    _window_vec_step_db(
                        WinCacheI64,
                        CmpCacheI64,
                        OriTable,
                        CmpTable,
                        CmpIndices,
                        WinStart,
                        Count,
                        WinCount,
                        MaxCmp,
                        Sinks,
                        Tile,
                        Scores,
                        Weights,
                        sink_clamped,
                        sink_floor,
                        sink_keep,
                        scratch,
                        SOFTMAX_SCALE,
                        pid,
                        sub,
                        programs,
                        ori_cols,
                        cmp_cols,
                        topk,
                        step,
                        steps,
                        head,
                        inner,
                        TILE_N,
                        DEQUANT_ROWS,
                        HAS_INDICES,
                        SINGLE_POOL,
                    )


# --- Kernel 2: Unified multi-tile request / split-K attention kernel ---


@triton.jit
def _compute_tile_tok_valid(
    CmpIndices,
    MaxCmp,
    req,
    tile,
    count,
    win_count,
    topk,
    inner,
    TILE_N: tl.constexpr,
    HAS_INDICES: tl.constexpr,
):
    """Per-token validity mask for one TILE_N tile (contiguous burst for tile > 0)."""
    col = tile * TILE_N + inner
    in_count = col < count
    if HAS_INDICES:
        max_cmp = tl.load(MaxCmp + req)
        if tile > 0:
            idx_off = tile * TILE_N - win_count + inner
            in_topk = in_count & (idx_off < topk)
            picked = tl.load(
                CmpIndices + req.to(tl.int64) * topk + idx_off,
                mask=in_topk,
                other=-1,
            )
            tok_valid = in_topk & (picked >= 0) & (picked < max_cmp)
        elif win_count < TILE_N:
            idx_off = tl.maximum(0, inner - win_count)
            in_cmp = in_count & (inner >= win_count) & (idx_off < topk)
            picked = tl.load(
                CmpIndices + req.to(tl.int64) * topk + idx_off,
                mask=in_cmp,
                other=-1,
            )
            tok_valid = (in_count & (inner < win_count)) | (
                in_cmp & (picked >= 0) & (picked < max_cmp)
            )
        else:
            tok_valid = in_count
    else:
        tok_valid = in_count
    return tok_valid


@triton.jit
def _tile_softmax_and_lse(
    Scores,
    bank_base,
    head,
    inner,
    tok_valid,
    SOFTMAX_SCALE,
    TILE_N: tl.constexpr,
):
    """Numerically stable per-tile softmax returning (prob [32, TILE_N], tile_lse [32])."""
    score = tl.load(Scores + bank_base + head[:, None] * TILE_N + inner[None, :])
    scaled = tl.where(tok_valid[None, :], score * SOFTMAX_SCALE, -float("inf"))
    tile_max = tl.max(scaled, 1)
    safe_tile_max = tl.maximum(tile_max, -1e30)
    weight = tl.exp(scaled - safe_tile_max[:, None])
    tile_sum = tl.sum(weight, 1)
    inv_sum = 1.0 / (tile_sum + 1e-30)
    prob = weight * inv_sum[:, None]
    tile_lse = safe_tile_max + tl.log(tile_sum)
    return prob, tile_lse


@triton.jit
def _split_tile_softmax_store(
    Scores,
    Weights,
    PartLse,
    bank_base,
    part_id,
    head_base,
    inner,
    tok_valid,
    SOFTMAX_SCALE,
    bank,
    wait_weights,
    TILE_N: tl.constexpr,
):
    """Per-tile softmax + PartLse/Weights store (32h at TN<=128, 16hx2 at TN==256)."""
    lse_base = part_id.to(tl.int64) * _HEADS
    if TILE_N <= 128:
        head = head_base + tl.arange(0, _SUB_HEADS)
        prob, tile_lse = _tile_softmax_and_lse(
            Scores, bank_base, head, inner, tok_valid, SOFTMAX_SCALE, TILE_N
        )
        tl.store(PartLse + lse_base + head, tile_lse)
        if wait_weights:
            _sync_cv(bank, 6, True, True)
        tl.store(
            Weights + bank_base + head[:, None] * TILE_N + inner[None, :],
            prob.to(tl.bfloat16),
        )
    else:
        head0 = head_base + tl.arange(0, 16)
        prob0, lse0 = _tile_softmax_and_lse(
            Scores, bank_base, head0, inner, tok_valid, SOFTMAX_SCALE, TILE_N
        )
        tl.store(PartLse + lse_base + head0, lse0)
        if wait_weights:
            _sync_cv(bank, 6, True, True)
        tl.store(
            Weights + bank_base + head0[:, None] * TILE_N + inner[None, :],
            prob0.to(tl.bfloat16),
        )
        head1 = head_base + 16 + tl.arange(0, 16)
        prob1, lse1 = _tile_softmax_and_lse(
            Scores, bank_base, head1, inner, tok_valid, SOFTMAX_SCALE, TILE_N
        )
        tl.store(PartLse + lse_base + head1, lse1)
        tl.store(
            Weights + bank_base + head1[:, None] * TILE_N + inner[None, :],
            prob1.to(tl.bfloat16),
        )


@triton.jit
def _requests_cube_step(
    Q,
    TaskRequests,
    TaskPartitions,
    Staged,
    Scores,
    Weights,
    Partial,
    Out,
    q_l1,
    kv_l1_0,
    kv_l1_1,
    p_l1,
    cc_l0,
    pid,
    task_stride,
    task,
    tasks,
    last_q_req,
    TILE_N: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    """One Cube iteration of 2-bank L1 multi-tile SCFA/CFA decode (TILE_N <= 128)."""
    bank = task & 1
    nbank = 1 - bank
    if task + 1 < tasks:
        nreq = tl.load(TaskRequests + pid * task_stride + task + 1)
        if nreq != last_q_req:
            _cube_nd2nz_bf16(Q + nreq.to(tl.int64) * 64 * 512, q_l1, 64, 512)
            last_q_req = nreq
        _sync_vc(nbank, 0, True)
        ntile_ptr = Staged + (pid * 2 + nbank).to(tl.int64) * TILE_N * 512
        nscore_ptr = Scores + (pid * 2 + nbank).to(tl.int64) * 64 * TILE_N
        kv_n_off = tl.where(nbank == 0, kv_l1_0, kv_l1_1)
        _cube_nd2nz_bf16(ntile_ptr, kv_n_off, TILE_N, 512)
        _cube_qk_bf16(q_l1, kv_n_off, cc_l0, nscore_ptr, TILE_N)
        _sync_cv(nbank, 2, False, False)

    _sync_vc(bank, 4, True)
    _cube_nd2nz_bf16(
        Weights + (pid * 2 + bank).to(tl.int64) * 64 * TILE_N,
        p_l1,
        64,
        TILE_N,
    )
    if IS_SPLIT:
        if task + 2 < tasks:
            _sync_cv(bank, 6, False, True)
        part_id = tl.load(TaskPartitions + pid * task_stride + task)
        pv_dst = Out + part_id.to(tl.int64) * 64 * 512
    else:
        pv_dst = Partial + (pid * 2 + bank).to(tl.int64) * 64 * 512
    kv_c_off = tl.where(bank == 0, kv_l1_0, kv_l1_1)
    _cube_pv_bf16(p_l1, kv_c_off, cc_l0, pv_dst, TILE_N, True)
    if not IS_SPLIT:
        _sync_cv(bank, 6, False, False)
    return last_q_req


@triton.jit
def _requests_vec_deferred_fold(
    Partial,
    Acc,
    Out,
    pid,
    nbank,
    task,
    prev_req,
    prev_tflag,
    run_lse,
    prev_lse,
    sink_clamped,
    sink_floor,
    sink_keep,
    acc_base,
    head_base,
):
    """1-task deferred LSE + BF16 PV fold (unconditional run_lse update)."""
    p_first = (prev_tflag & 2) != 0
    p_last = (prev_tflag & 4) != 0
    alpha_v, beta_v, scale_v, cand_lse = _compute_lse_weights(
        run_lse, prev_lse, sink_clamped, sink_floor, sink_keep, p_first
    )
    run_lse = tl.where(task > 0, cand_lse, run_lse)
    if task > 0:
        _sync_cv(nbank, 6, True, False)
        prev_pv = (pid * 2 + nbank).to(tl.int64) * _HEADS * _HEAD_DIM
        _fold_pv_gm_bf16(
            Partial,
            Acc,
            Out,
            prev_req,
            prev_pv,
            acc_base,
            head_base,
            alpha_v,
            beta_v,
            scale_v,
            p_first,
            p_last,
        )
    return run_lse


@triton.jit
def _sharedkv_fp8_requests_kernel(
    Q,
    WinCacheI64,
    CmpCacheI64,
    OriTable,
    CmpTable,
    CmpIndices,
    WinStart,
    Count,
    WinCount,
    MaxCmp,
    Sinks,
    TaskRequests,
    TaskTiles,
    TaskFlags,
    TaskPartitions,
    TaskCounts,
    Staged,
    Scores,
    Weights,
    Partial,
    Acc,
    Out,
    PartLse,
    SOFTMAX_SCALE,
    ori_cols,
    cmp_cols,
    topk,
    task_stride,
    task_programs,
    TILE_N: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr,
    SCRATCH_COLS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    SINGLE_TASK: tl.constexpr,
    CFA192_OPT: tl.constexpr = True,
):
    """Unified SCFA/CFA decode kernel with direct live tables & pure-TLE softmax."""
    pid = tl.program_id(0)

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, Scores)
        tasks = tl.where(
            pid < task_programs,
            tl.load(TaskCounts + tl.minimum(pid, task_programs - 1)),
            0,
        )
        if tasks > 0:
            q_l1: tl.constexpr = 0
            cc_l0: tl.constexpr = 0
            kv_bytes: tl.constexpr = TILE_N * 1024
            kv_l1_0: tl.constexpr = 65536
            kv_l1_1: tl.constexpr = kv_l1_0 + kv_bytes
            p_l1_single: tl.constexpr = kv_l1_0 + kv_bytes
            p_l1_db: tl.constexpr = kv_l1_1 + kv_bytes
            req0 = tl.load(TaskRequests + pid * task_stride)

            if SINGLE_TASK and TILE_N == 256:
                tile0 = tl.load(TaskTiles + pid * task_stride)
                tile_rem0 = tl.load(Count + req0) - tile0 * TILE_N
                part_id = tl.load(TaskPartitions + pid * task_stride)
                _cube_single_tile_split_half(
                    Q,
                    Staged,
                    Scores,
                    Weights,
                    Out,
                    q_l1,
                    cc_l0,
                    req0,
                    pid,
                    part_id,
                    tile_rem0,
                    TILE_N,
                    CFA192_OPT,
                )
            elif SINGLE_TASK:
                _cube_nd2nz_bf16(Q + req0.to(tl.int64) * 64 * 512, q_l1, 64, 512)
                _sync_vc(0, 0, True)
                _cube_nd2nz_bf16(
                    Staged + pid.to(tl.int64) * TILE_N * 512, kv_l1_0, TILE_N, 512
                )
                _cube_qk_bf16(
                    q_l1,
                    kv_l1_0,
                    cc_l0,
                    Scores + pid.to(tl.int64) * 64 * TILE_N,
                    TILE_N,
                )
                _sync_cv(0, 2, False, False)
                _sync_vc(0, 4, True)
                _cube_nd2nz_bf16(
                    Weights + pid.to(tl.int64) * 64 * TILE_N, p_l1_single, 64, TILE_N
                )
                part_id = tl.load(TaskPartitions + pid * task_stride)
                tile0 = tl.load(TaskTiles + pid * task_stride)
                tile_rem0 = tl.load(Count + req0) - tile0 * TILE_N
                _cube_pv_bf16_bounded(
                    p_l1_single,
                    kv_l1_0,
                    cc_l0,
                    Out + part_id.to(tl.int64) * 64 * 512,
                    tile_rem0,
                    TILE_N,
                    True,
                )
            else:
                slot0 = pid * 2
                _cube_nd2nz_bf16(Q + req0.to(tl.int64) * 64 * 512, q_l1, 64, 512)
                _sync_vc(0, 0, True)
                _cube_nd2nz_bf16(
                    Staged + slot0.to(tl.int64) * TILE_N * 512, kv_l1_0, TILE_N, 512
                )
                _cube_qk_bf16(
                    q_l1,
                    kv_l1_0,
                    cc_l0,
                    Scores + slot0.to(tl.int64) * 64 * TILE_N,
                    TILE_N,
                )
                _sync_cv(0, 2, False, False)
                last_q_req = req0
                for task in range(tasks):
                    last_q_req = _requests_cube_step(
                        Q,
                        TaskRequests,
                        TaskPartitions,
                        Staged,
                        Scores,
                        Weights,
                        Partial,
                        Out,
                        q_l1,
                        kv_l1_0,
                        kv_l1_1,
                        p_l1_db,
                        cc_l0,
                        pid,
                        task_stride,
                        task,
                        tasks,
                        last_q_req,
                        TILE_N,
                        IS_SPLIT,
                    )

    with al.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id()
        tasks = tl.where(
            pid < task_programs,
            tl.load(TaskCounts + tl.minimum(pid, task_programs - 1)),
            0,
        )
        if tasks > 0:
            scratch = _alloc_dequant_scratch(DEQUANT_ROWS, SCRATCH_COLS)
            # Fire dequant(0) and wake Cube FIRST so setup overlaps QK(0).
            slot0 = pid if SINGLE_TASK else pid * 2
            req0 = tl.load(TaskRequests + pid * task_stride)
            tile0 = tl.load(TaskTiles + pid * task_stride)
            win_count0 = tl.load(WinCount + req0)
            count0 = tl.load(Count + req0)
            max_cmp0 = tl.load(MaxCmp + req0)
            if SINGLE_TASK and TILE_N == 256:
                _dequant_single_tile_split_half(
                    req0,
                    tile0,
                    pid,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + req0),
                    win_count0,
                    count0,
                    max_cmp0,
                    ori_cols,
                    cmp_cols,
                    topk,
                    Staged,
                    SCRATCH_COLS,
                    TILE_N,
                    HAS_INDICES,
                    False,
                    scratch,
                    CFA192_OPT,
                )
            else:
                _dequant_kv_tile(
                    req0,
                    tile0,
                    slot0,
                    sub,
                    WinCacheI64,
                    CmpCacheI64,
                    OriTable,
                    CmpTable,
                    CmpIndices,
                    tl.load(WinStart + req0),
                    win_count0,
                    count0,
                    max_cmp0,
                    ori_cols,
                    cmp_cols,
                    topk,
                    Staged,
                    scratch,
                    DEQUANT_ROWS,
                    TILE_N,
                    HAS_INDICES,
                    False,
                )
                _sync_vc(0, 0, False)

            head_base = sub * _SUB_HEADS
            inner = tl.arange(0, TILE_N)

            if SINGLE_TASK:
                _sync_cv(0, 2, True, False)
                bank_base = slot0.to(tl.int64) * 64 * TILE_N
                part_id = tl.load(TaskPartitions + pid * task_stride)
                tok_valid = _compute_tile_tok_valid(
                    CmpIndices,
                    MaxCmp,
                    req0,
                    tile0,
                    count0,
                    win_count0,
                    topk,
                    inner,
                    TILE_N,
                    HAS_INDICES,
                )
                _split_tile_softmax_store(
                    Scores,
                    Weights,
                    PartLse,
                    bank_base,
                    part_id,
                    head_base,
                    inner,
                    tok_valid,
                    SOFTMAX_SCALE,
                    0,
                    False,
                    TILE_N,
                )
                _sync_vc(0, 4, False)
            else:
                if not IS_SPLIT:
                    head = head_base + tl.arange(0, _SUB_HEADS)
                    acc_base = pid.to(tl.int64) * _HEADS * _HEAD_DIM
                    sink_clamped, sink_floor, sink_keep = _load_sink_params(Sinks, head)
                    run_lse = tl.full((_SUB_HEADS,), -float("inf"), tl.float32)
                    prev_lse = tl.full((_SUB_HEADS,), -float("inf"), tl.float32)
                    prev_req = req0
                    prev_tflag = tl.load(TaskFlags + pid * task_stride)

                if tasks > 1:
                    req1 = tl.load(TaskRequests + pid * task_stride + 1)
                    tile1 = tl.load(TaskTiles + pid * task_stride + 1)
                    _dequant_kv_tile(
                        req1,
                        tile1,
                        pid * 2 + 1,
                        sub,
                        WinCacheI64,
                        CmpCacheI64,
                        OriTable,
                        CmpTable,
                        CmpIndices,
                        tl.load(WinStart + req1),
                        tl.load(WinCount + req1),
                        tl.load(Count + req1),
                        tl.load(MaxCmp + req1),
                        ori_cols,
                        cmp_cols,
                        topk,
                        Staged,
                        scratch,
                        DEQUANT_ROWS,
                        TILE_N,
                        HAS_INDICES,
                        False,
                    )
                    _sync_vc(1, 0, False)

                for task in range(tasks):
                    bank = task & 1
                    nbank = 1 - bank
                    req = tl.load(TaskRequests + pid * task_stride + task)
                    tile = tl.load(TaskTiles + pid * task_stride + task)
                    if not IS_SPLIT:
                        tflag = tl.load(TaskFlags + pid * task_stride + task)
                    count = tl.load(Count + req)
                    win_count = tl.load(WinCount + req)

                    _sync_cv(bank, 2, True, False)
                    bank_base = (pid * 2 + bank).to(tl.int64) * 64 * TILE_N
                    tok_valid = _compute_tile_tok_valid(
                        CmpIndices,
                        MaxCmp,
                        req,
                        tile,
                        count,
                        win_count,
                        topk,
                        inner,
                        TILE_N,
                        HAS_INDICES,
                    )
                    if IS_SPLIT:
                        part_id = tl.load(TaskPartitions + pid * task_stride + task)
                        _split_tile_softmax_store(
                            Scores,
                            Weights,
                            PartLse,
                            bank_base,
                            part_id,
                            head_base,
                            inner,
                            tok_valid,
                            SOFTMAX_SCALE,
                            bank,
                            task >= 2,
                            TILE_N,
                        )
                    else:
                        prob, tile_lse = _tile_softmax_and_lse(
                            Scores,
                            bank_base,
                            head,
                            inner,
                            tok_valid,
                            SOFTMAX_SCALE,
                            TILE_N,
                        )
                        tl.store(
                            Weights
                            + bank_base
                            + head[:, None] * TILE_N
                            + inner[None, :],
                            prob.to(tl.bfloat16),
                        )
                    _sync_vc(bank, 4, False)

                    # Staged[bank] was already consumed by Cube before cv(bank, 2).
                    if task + 2 < tasks:
                        freq = tl.load(TaskRequests + pid * task_stride + task + 2)
                        ftile = tl.load(TaskTiles + pid * task_stride + task + 2)
                        _dequant_kv_tile(
                            freq,
                            ftile,
                            pid * 2 + bank,
                            sub,
                            WinCacheI64,
                            CmpCacheI64,
                            OriTable,
                            CmpTable,
                            CmpIndices,
                            tl.load(WinStart + freq),
                            tl.load(WinCount + freq),
                            tl.load(Count + freq),
                            tl.load(MaxCmp + freq),
                            ori_cols,
                            cmp_cols,
                            topk,
                            Staged,
                            scratch,
                            DEQUANT_ROWS,
                            TILE_N,
                            HAS_INDICES,
                            False,
                        )
                        _sync_vc(bank, 0, False)

                    if not IS_SPLIT:
                        run_lse = _requests_vec_deferred_fold(
                            Partial,
                            Acc,
                            Out,
                            pid,
                            nbank,
                            task,
                            prev_req,
                            prev_tflag,
                            run_lse,
                            prev_lse,
                            sink_clamped,
                            sink_floor,
                            sink_keep,
                            acc_base,
                            head_base,
                        )
                        prev_lse = tile_lse
                        prev_req = req
                        prev_tflag = tflag

                if not IS_SPLIT:
                    _requests_vec_deferred_fold(
                        Partial,
                        Acc,
                        Out,
                        pid,
                        (tasks - 1) & 1,
                        1,
                        prev_req,
                        prev_tflag,
                        run_lse,
                        prev_lse,
                        sink_clamped,
                        sink_floor,
                        sink_keep,
                        acc_base,
                        head_base,
                    )
