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

"""Internal Ascend 910B Mix-CV building blocks, MODEL1, merge, and dense kernels
for ``flash_mla_with_kvcache``."""

from pathlib import Path

import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import (
    TILE_PIPE_FIX,
    TILE_PIPE_M,
    TILE_PIPE_MTE1,
    TILE_PIPE_MTE2,
    _i64,
    cube_fixpipe_f32_noquant,
    cube_fixpipe_f32_to_bf16,
    cube_load_l12l0a_bf16,
    cube_load_l12l0b_bf16,
    cube_mmad_bf16,
    cube_mmad_l1_bf16,
    cube_nd2nz_bf16,
    ensure_cube_mix_mode,
)
from flaggems_vllm.runtime.backend._ascend.ops.flash_mla_with_kvcache_w8a8 import (
    PIPE,
    al,
    dialect,
    tle,
    tle_raw,
)

_DEQUANT_CPP = str(Path(__file__).with_name("mla_vec_raw_ops.cpp"))

if dialect is not None and runtime.device.vendor_name == "ascend":
    try:

        @dialect(
            name="cann",
            file=_DEQUANT_CPP,
            extern_func_name="dequant_v32_fp8_rows_bf16",
            pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
        )
        def _raw_dequant_v32_rows(*args, **kwargs): ...

        @dialect(
            name="cann",
            file=_DEQUANT_CPP,
            extern_func_name="dequant_model1_fp8_rows_bf16",
            pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
        )
        def _raw_dequant_model1_rows(*args, **kwargs): ...

    except (AttributeError, ImportError, RuntimeError, ValueError):
        _raw_dequant_v32_rows = None
        _raw_dequant_model1_rows = None
else:
    _raw_dequant_v32_rows = None
    _raw_dequant_model1_rows = None

_HEADS = tl.constexpr(64)
_SUB_HEADS = tl.constexpr(32)
_D_V = tl.constexpr(512)
_D_ROPE = tl.constexpr(64)
_DEQUANT_ROWS_32 = tl.constexpr(32)
_SCRATCH_COLS_32 = tl.constexpr(1280)
_DEQUANT_ROWS_64 = tl.constexpr(64)
_SCRATCH_COLS_64 = tl.constexpr(992)

# ============================================================================
# Shared Mix-CV Cube & Vector building blocks
# ============================================================================


@triton.jit
def _sync_vc(bank, BASE_ID: tl.constexpr, WAIT: tl.constexpr):
    if bank == 0:
        if WAIT:
            al.sync_block_wait(
                "vector", "cube", BASE_ID, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
            )
        else:
            al.sync_block_set("vector", "cube", BASE_ID, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    else:
        if WAIT:
            al.sync_block_wait(
                "vector", "cube", BASE_ID + 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
            )
        else:
            al.sync_block_set(
                "vector", "cube", BASE_ID + 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
            )


@triton.jit
def _sync_cv(bank, BASE_ID: tl.constexpr, WAIT: tl.constexpr):
    if bank == 0:
        if WAIT:
            al.sync_block_wait("cube", "vector", BASE_ID, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        else:
            al.sync_block_set("cube", "vector", BASE_ID, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    else:
        if WAIT:
            al.sync_block_wait(
                "cube", "vector", BASE_ID + 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2
            )
        else:
            al.sync_block_set(
                "cube", "vector", BASE_ID + 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2
            )


@triton.jit
def _sync_cv_mte2(bank, BASE_ID: tl.constexpr, WAIT: tl.constexpr):
    if bank == 0:
        if WAIT:
            al.sync_block_wait(
                "cube", "vector", BASE_ID, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3
            )
        else:
            al.sync_block_set("cube", "vector", BASE_ID, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3)
    else:
        if WAIT:
            al.sync_block_wait(
                "cube", "vector", BASE_ID + 1, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3
            )
        else:
            al.sync_block_set(
                "cube", "vector", BASE_ID + 1, PIPE.PIPE_MTE2, PIPE.PIPE_MTE3
            )


@triton.jit
def _uniform_part_range(pid, total_tiles, programs):
    base = total_tiles // programs
    rem = total_tiles % programs
    g_start = pid * base + tl.minimum(pid, rem)
    g_end = g_start + base + tl.where(pid < rem, 1, 0)
    return g_start, g_end


@triton.jit
def _uniform_tile_part(tile, total_tiles, programs):
    base = total_tiles // programs
    rem = total_tiles % programs
    cutoff = rem * (base + 1)
    return tl.where(
        tile < cutoff,
        tile // (base + 1),
        rem + (tile - cutoff) // tl.maximum(base, 1),
    )


@triton.jit
def _alloc_dequant_scratch(
    DEQUANT_ROWS: tl.constexpr = _DEQUANT_ROWS_32,
    SCRATCH_COLS: tl.constexpr = _SCRATCH_COLS_32,
):
    scratch_ub = tle.dsa.alloc(
        (DEQUANT_ROWS, SCRATCH_COLS),
        dtype=tl.bfloat16,
        mem_addr_space=tle.dsa.ascend.UB,
    )
    head_sub = tle.dsa.subview(scratch_ub, [0, 0], [1, 16], [1, 1])
    tle.dsa.to_buffer(tl.zeros((1, 16), dtype=tl.bfloat16), bind_buffer=head_sub)
    return tle.dsa.to_tensor(scratch_ub)


@triton.jit
def _cube_load_q_v32(Q, q_grp, q_l1: tl.constexpr, qr_l1: tl.constexpr):
    q_base = Q + q_grp.to(tl.int64) * (64 * 576)
    cube_nd2nz_bf16(q_base, q_l1, 64, 512, 576, 64)
    cube_nd2nz_bf16(q_base + 512, qr_l1, 64, 64, 576, 64)


@triton.jit
def _cube_load_q_m1(Q, q_grp, q_l1: tl.constexpr):
    q_base = Q + q_grp.to(tl.int64) * (64 * 512)
    cube_nd2nz_bf16(q_base, q_l1, 64, 512, 512, 64)


@triton.jit
def _cube_qk_v32(
    q_l1: tl.constexpr,
    qr_l1: tl.constexpr,
    kv_l1,
    kr_l1,
    s_l0: tl.constexpr,
    scores_ptr,
    TILE_N: tl.constexpr,
):
    """Fused Q_nope @ K_nope^T + Q_rope @ K_rope^T -> [64, TILE_N] FP32 in L0C."""
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    # K_nope: 512/16 = 32 blocks, max(m_blocks=4, n_blocks=TILE_N/16) = 8 (128) or 4 (64).
    # For TILE_N=128: chunk=8 -> 4 steps (0..3). For TILE_N=64: chunk=16 -> 2 steps (0..1).
    NOPE_STEPS: tl.constexpr = 4 if TILE_N == 128 else 2
    cube_mmad_l1_bf16(s_l0, q_l1, kv_l1, 64, 512, TILE_N, 1, 1, 0, 0)
    cube_mmad_l1_bf16(s_l0, qr_l1, kr_l1, 64, 64, TILE_N, 1, 0, NOPE_STEPS, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
    cube_fixpipe_f32_noquant(scores_ptr, s_l0, TILE_N, 64, 64, TILE_N)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)


@triton.jit
def _cube_qk_m1(
    q_l1: tl.constexpr,
    kv_l1,
    s_l0: tl.constexpr,
    scores_ptr,
    TILE_N: tl.constexpr,
):
    """Q @ K^T [64, 512] x [TILE_N, 512]^T -> [64, TILE_N] FP32."""
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    cube_mmad_l1_bf16(s_l0, q_l1, kv_l1, 64, 512, TILE_N, 1, 1, 0, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
    cube_fixpipe_f32_noquant(scores_ptr, s_l0, TILE_N, 64, 64, TILE_N)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)


@triton.jit
def _cube_pv(
    p_l1: tl.constexpr,
    v_l1,
    o_l0: tl.constexpr,
    pv_dst,
    TILE_N: tl.constexpr,
    DIRECT_BF16: tl.constexpr,
):
    """BF16 PV: [64, TILE_N] x [TILE_N, 512] -> [64, 512] (BF16 or FP32 Fixpipe)."""
    V_ROW_BLOCKS: tl.constexpr = TILE_N // 16
    K_STEPS: tl.constexpr = TILE_N // 32
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    for ks in tl.static_range(0, K_STEPS):
        if ks >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        l0_off = (ks & 1) * 32768
        cube_load_l12l0a_bf16(l0_off, p_l1, ks * 8, 0, 4, 0, 2, 4)
        cube_load_l12l0b_bf16(l0_off, v_l1, ks * 2, 0, V_ROW_BLOCKS, 1, 32, 2)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        cube_mmad_bf16(o_l0, l0_off, l0_off, 64, 512, 32, 1 if ks == 0 else 0)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    if K_STEPS >= 2:
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
    if DIRECT_BF16:
        cube_fixpipe_f32_to_bf16(pv_dst, o_l0, 512, 64, 64, 512)
    else:
        cube_fixpipe_f32_noquant(pv_dst, o_l0, 512, 64, 64, 512)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)


@triton.jit
def _cube_pv_f32(
    p_l1: tl.constexpr,
    v_l1,
    o_l0: tl.constexpr,
    pv_dst,
    TILE_N: tl.constexpr,
):
    _cube_pv(p_l1, v_l1, o_l0, pv_dst, TILE_N, False)


@triton.jit
def _dequant_v32_tile_raw(
    kv_i8,
    Indices,
    req_idx,
    tile_idx,
    slot,
    sub,
    topk,
    page_size,
    page_stride,
    total_tokens,
    StagedNoPE,
    StagedRoPE,
    scratch,
    TILE_N: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr = _DEQUANT_ROWS_32,
):
    pool_ptr = tl.make_block_ptr(kv_i8, (1 << 40, 1), (1, 1), (0, 0), (32, 1), (1, 0))
    idx_ptr = tl.make_block_ptr(
        Indices + req_idx.to(tl.int64) * topk,
        (1 << 30, 1),
        (1, 1),
        (0, 0),
        (16, 1),
        (1, 0),
    )
    STEP_ROWS: tl.constexpr = 2 * DEQUANT_ROWS
    for piece in tl.static_range(0, TILE_N // STEP_ROWS):
        first = tile_idx * TILE_N + piece * STEP_ROWS + sub * DEQUANT_ROWS
        target = slot * TILE_N + piece * STEP_ROWS + sub * DEQUANT_ROWS
        dst_nope = tl.make_block_ptr(
            StagedNoPE + target.to(tl.int64) * 512,
            (DEQUANT_ROWS, 512),
            (512, 1),
            (0, 0),
            (DEQUANT_ROWS, 512),
            (1, 0),
        )
        dst_rope = tl.make_block_ptr(
            StagedRoPE + target.to(tl.int64) * 64,
            (DEQUANT_ROWS, 64),
            (64, 1),
            (0, 0),
            (DEQUANT_ROWS, 64),
            (1, 0),
        )
        tle_raw.call(
            _raw_dequant_v32_rows,
            [
                pool_ptr,
                idx_ptr,
                _i64(first),
                _i64(topk),
                _i64(page_size),
                _i64(page_stride),
                _i64(total_tokens),
                dst_nope,
                dst_rope,
                scratch,
            ],
            output_indices=[],
        )


@triton.jit
def _dequant_model1_one_pool(
    pool_i8,
    idx_base,
    local_tile,
    slot,
    sub,
    tlen,
    ps,
    pstr,
    ttok,
    Staged,
    scratch,
    TILE_N: tl.constexpr,
):
    pool_ptr = tl.make_block_ptr(pool_i8, (1 << 40, 1), (1, 1), (0, 0), (32, 1), (1, 0))
    idx_ptr = tl.make_block_ptr(idx_base, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    for piece in tl.static_range(0, TILE_N // 64):
        first = local_tile * TILE_N + piece * 64 + sub * 32
        target = slot * TILE_N + piece * 64 + sub * 32
        dst = tl.make_block_ptr(
            Staged + target.to(tl.int64) * 512,
            (32, 512),
            (512, 1),
            (0, 0),
            (32, 512),
            (1, 0),
        )
        tle_raw.call(
            _raw_dequant_model1_rows,
            [
                pool_ptr,
                idx_ptr,
                _i64(first),
                _i64(tlen),
                _i64(ps),
                _i64(pstr),
                _i64(ttok),
                dst,
                scratch,
            ],
            output_indices=[],
        )


@triton.jit
def _dequant_model1_tile_raw(
    kv_i8,
    Indices,
    extra_kv_i8,
    ExtraIndices,
    req_idx,
    tile_idx,
    main_tiles,
    slot,
    sub,
    main_len,
    extra_len,
    page_size,
    page_stride,
    total_tokens,
    extra_page_size,
    extra_page_stride,
    extra_total_tokens,
    topk,
    extra_topk,
    Staged,
    scratch,
    TILE_N: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    if HAS_EXTRA:
        if tile_idx >= main_tiles:
            _dequant_model1_one_pool(
                extra_kv_i8,
                ExtraIndices + req_idx.to(tl.int64) * extra_topk,
                tile_idx - main_tiles,
                slot,
                sub,
                extra_len,
                extra_page_size,
                extra_page_stride,
                extra_total_tokens,
                Staged,
                scratch,
                TILE_N,
            )
        else:
            _dequant_model1_one_pool(
                kv_i8,
                Indices + req_idx.to(tl.int64) * topk,
                tile_idx,
                slot,
                sub,
                main_len,
                page_size,
                page_stride,
                total_tokens,
                Staged,
                scratch,
                TILE_N,
            )
    else:
        _dequant_model1_one_pool(
            kv_i8,
            Indices + req_idx.to(tl.int64) * topk,
            tile_idx,
            slot,
            sub,
            main_len,
            page_size,
            page_stride,
            total_tokens,
            Staged,
            scratch,
            TILE_N,
        )


@triton.jit
def _tile_softmax_compute(
    Scores,
    bank_base,
    head_base,
    tok_valid,
    sm_scale,
    TILE_N: tl.constexpr,
):
    """Compute per-tile normalized softmax probs (FP32) and tile_lse (FP32)."""
    inner = tl.arange(0, TILE_N)
    head = head_base + tl.arange(0, _SUB_HEADS)
    s_raw = tl.load(Scores + bank_base + head[:, None] * TILE_N + inner[None, :])
    s = tl.where(tok_valid[None, :], s_raw * sm_scale, -float("inf"))
    row_max = tl.max(s, axis=1)
    has_valid = row_max != -float("inf")
    safe_max = tl.maximum(row_max, -1e30)
    exp_s = tl.exp(s - safe_max[:, None])
    sum_e = tl.sum(exp_s, axis=1)
    prob = exp_s / (sum_e[:, None] + 1e-30)
    tile_lse = tl.where(has_valid, safe_max + tl.log(sum_e), -float("inf"))
    return prob, tile_lse


@triton.jit
def _tile_softmax_store_weights(
    Scores,
    Weights,
    bank_base,
    head_base,
    tok_valid,
    sm_scale,
    TILE_N: tl.constexpr,
):
    """Compute per-tile normalized softmax probs (BF16) and tile_lse (FP32)."""
    inner = tl.arange(0, TILE_N)
    head = head_base + tl.arange(0, _SUB_HEADS)
    prob, tile_lse = _tile_softmax_compute(
        Scores, bank_base, head_base, tok_valid, sm_scale, TILE_N
    )
    tl.store(
        Weights + bank_base + head[:, None] * TILE_N + inner[None, :],
        prob.to(tl.bfloat16),
    )
    return tile_lse


@triton.jit
def _compute_sink_scale(Sinks, hg, head, run_lse, HAS_SINK: tl.constexpr):
    valid = run_lse != -float("inf")
    if not HAS_SINK:
        return tl.where(valid, 1.0, 0.0)
    sink_val = tl.load(Sinks + hg * 64 + head)
    is_posinf = sink_val == float("inf")
    is_neginf = sink_val == -float("inf")
    safe_lse = tl.where(valid, run_lse, 0.0)
    safe_sink = tl.where(is_posinf | is_neginf, 0.0, sink_val)
    diff = tl.minimum(safe_sink - safe_lse, 88.0)
    finite_scale = 1.0 / (1.0 + tl.exp(diff))
    return tl.where(
        valid,
        tl.where(is_posinf, 0.0, tl.where(is_neginf, 1.0, finite_scale)),
        0.0,
    )


@triton.jit
def _fold_tile_and_maybe_flush(
    PartialPV,
    Acc,
    PartOut,
    PartLse,
    Out,
    Lse,
    Sinks,
    pv_bank_base,
    acc_base,
    head_base,
    q_grp,
    pid,
    tiles_per_q,
    total_tiles,
    programs,
    H_GROUPS: tl.constexpr,
    SQ,
    out_s0,
    out_s1,
    out_s2,
    lse_s0,
    lse_s1,
    lse_s2,
    run_lse,
    tile_lse,
    is_seg_first,
    is_seg_last,
    HAS_SINK: tl.constexpr,
):
    """Fold FP32 PartialPV into L2-GM Acc in [32, 128] chunks; flush on seg end."""
    head = head_base + tl.arange(0, _SUB_HEADS)
    col128 = tl.arange(0, 128)

    eff_run_lse = tl.where(is_seg_first, -float("inf"), run_lse)
    m = tl.maximum(eff_run_lse, tile_lse)
    both_empty = m == -float("inf")
    safe_m = tl.where(both_empty, 0.0, m)
    w_old = tl.where(eff_run_lse == -float("inf"), 0.0, tl.exp(eff_run_lse - safe_m))
    w_new = tl.where(tile_lse == -float("inf"), 0.0, tl.exp(tile_lse - safe_m))
    w_tot = w_old + w_new
    safe_tot = tl.where(both_empty, 1.0, w_tot)
    alpha_v = w_old / safe_tot
    beta_v = w_new / safe_tot
    new_lse = tl.where(both_empty, -float("inf"), safe_m + tl.log(safe_tot))

    if is_seg_last:
        first_g = q_grp * tiles_per_q
        p0 = _uniform_tile_part(first_g, total_tiles, programs)
        p1 = _uniform_tile_part(first_g + tiles_per_q - 1, total_tiles, programs)
        is_split = p0 < p1
        if is_split:
            part_slot = (q_grp + pid).to(tl.int64)
            part_base = part_slot * 64 * 512
            tl.store(PartLse + part_slot * 64 + head, new_lse)
            for c_off in range(0, 512, 128):
                cols = c_off + col128
                pv_s = tl.load(
                    PartialPV + pv_bank_base + head[:, None] * 512 + cols[None, :]
                )
                if is_seg_first:
                    val = pv_s * beta_v[:, None]
                else:
                    old_a = tl.load(
                        Acc + acc_base + head[:, None] * 512 + cols[None, :]
                    )
                    val = old_a * alpha_v[:, None] + pv_s * beta_v[:, None]
                tl.store(PartOut + part_base + head[:, None] * 512 + cols[None, :], val)
        else:
            req_idx = q_grp // H_GROUPS
            hg = q_grp % H_GROUPS
            i_b = req_idx // SQ
            i_sq = req_idx % SQ
            scale_v = _compute_sink_scale(Sinks, hg, head, new_lse, HAS_SINK)
            lse_out = tl.where(new_lse == -float("inf"), float("inf"), new_lse)
            lse_ptr = (
                Lse
                + i_b.to(tl.int64) * lse_s0
                + (hg * 64 + head).to(tl.int64) * lse_s1
                + i_sq.to(tl.int64) * lse_s2
            )
            tl.store(lse_ptr, lse_out)
            out_row_base = (
                Out
                + i_b.to(tl.int64) * out_s0
                + i_sq.to(tl.int64) * out_s1
                + (hg * 64 + head[:, None]).to(tl.int64) * out_s2
            )
            for c_off in range(0, 512, 128):
                cols = c_off + col128
                pv_s = tl.load(
                    PartialPV + pv_bank_base + head[:, None] * 512 + cols[None, :]
                )
                if is_seg_first:
                    val = pv_s * beta_v[:, None]
                else:
                    old_a = tl.load(
                        Acc + acc_base + head[:, None] * 512 + cols[None, :]
                    )
                    val = old_a * alpha_v[:, None] + pv_s * beta_v[:, None]
                tl.store(
                    out_row_base + cols[None, :],
                    (val * scale_v[:, None]).to(tl.bfloat16),
                )
    else:
        for c_off in range(0, 512, 128):
            cols = c_off + col128
            pv_s = tl.load(
                PartialPV + pv_bank_base + head[:, None] * 512 + cols[None, :]
            )
            if is_seg_first:
                val = pv_s * beta_v[:, None]
            else:
                old_a = tl.load(Acc + acc_base + head[:, None] * 512 + cols[None, :])
                val = old_a * alpha_v[:, None] + pv_s * beta_v[:, None]
            tl.store(Acc + acc_base + head[:, None] * 512 + cols[None, :], val)

    return new_lse


# ============================================================================
# Kernel 2: MODEL1 Sparse FP8 Decode (d_qk=512, 584 bytes/token, extra cache)
# ============================================================================


@triton.jit
def _ascend_model1_fp8_kernel(
    Q,
    KV_i8,
    Indices,
    TopkLen,
    ExtraKV_i8,
    ExtraIndices,
    ExtraTopkLen,
    Sinks,
    Staged,
    Scores,
    Weights,
    PartialPV,
    Acc,
    PartOut,
    PartLse,
    Out,
    Lse,
    sm_scale,
    out_s0,
    out_s1,
    out_s2,
    lse_s0,
    lse_s1,
    lse_s2,
    SQ,
    topk,
    extra_topk,
    page_size,
    page_stride,
    total_tokens,
    extra_page_size,
    extra_page_stride,
    extra_total_tokens,
    main_tiles,
    tiles_per_q,
    total_tiles,
    programs,
    H_GROUPS: tl.constexpr,
    TILE_N: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_TOPK_LEN: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_EXTRA_TOPK_LEN: tl.constexpr,
):
    pid = tl.program_id(0)
    g_start, g_end = _uniform_part_range(pid, total_tiles, programs)
    steps = g_end - g_start

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, Scores)
        if steps > 0:
            q_l1: tl.constexpr = 0
            kv_bytes: tl.constexpr = TILE_N * 512 * 2
            kv_l1_0: tl.constexpr = 65536
            kv_l1_1: tl.constexpr = kv_l1_0 + kv_bytes
            p_l1: tl.constexpr = kv_l1_1 + kv_bytes
            cc_l0: tl.constexpr = 0
            tl.static_assert(p_l1 + 64 * TILE_N * 2 <= 512 * 1024)

            q_grp0 = g_start // tiles_per_q
            _cube_load_q_m1(Q, q_grp0, q_l1)
            last_q_grp = q_grp0

            slot0 = (pid * 2).to(tl.int64)
            _sync_vc(0, 0, True)
            cube_nd2nz_bf16(
                Staged + slot0 * (TILE_N * 512), kv_l1_0, TILE_N, 512, 512, TILE_N
            )
            _cube_qk_m1(q_l1, kv_l1_0, cc_l0, Scores + slot0 * (64 * TILE_N), TILE_N)
            _sync_cv(0, 2, False)

            for step in range(steps):
                bank = step & 1
                nbank = 1 - bank
                if step + 1 < steps:
                    ng = g_start + step + 1
                    nq_grp = ng // tiles_per_q
                    if nq_grp != last_q_grp:
                        _cube_load_q_m1(Q, nq_grp, q_l1)
                        last_q_grp = nq_grp
                    _sync_vc(nbank, 0, True)
                    nslot = (pid * 2 + nbank).to(tl.int64)
                    nkv_off = tl.where(nbank == 0, kv_l1_0, kv_l1_1)
                    cube_nd2nz_bf16(
                        Staged + nslot * (TILE_N * 512),
                        nkv_off,
                        TILE_N,
                        512,
                        512,
                        TILE_N,
                    )
                    _cube_qk_m1(
                        q_l1, nkv_off, cc_l0, Scores + nslot * (64 * TILE_N), TILE_N
                    )
                    _sync_cv(nbank, 2, False)

                _sync_vc(bank, 4, True)
                cslot = (pid * 2 + bank).to(tl.int64)
                cube_nd2nz_bf16(
                    Weights + cslot * (64 * TILE_N), p_l1, 64, TILE_N, TILE_N, 64
                )
                ckv_off = tl.where(bank == 0, kv_l1_0, kv_l1_1)
                _cube_pv_f32(
                    p_l1, ckv_off, cc_l0, PartialPV + cslot * (64 * 512), TILE_N
                )
                _sync_cv(bank, 6, False)

    with al.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id()
        if steps > 0:
            scratch = _alloc_dequant_scratch()
            head_base = sub * _SUB_HEADS
            acc_base = pid.to(tl.int64) * 64 * 512
            inner = tl.arange(0, TILE_N)

            q_grp0 = g_start // tiles_per_q
            tile0 = g_start % tiles_per_q
            req0 = q_grp0 // H_GROUPS
            b0 = req0 // SQ
            mlen0 = tl.minimum(tl.load(TopkLen + b0), topk) if HAS_TOPK_LEN else topk
            elen0 = (
                tl.minimum(tl.load(ExtraTopkLen + b0), extra_topk)
                if (HAS_EXTRA and HAS_EXTRA_TOPK_LEN)
                else extra_topk
            )
            _dequant_model1_tile_raw(
                KV_i8,
                Indices,
                ExtraKV_i8,
                ExtraIndices,
                req0,
                tile0,
                main_tiles,
                pid * 2,
                sub,
                mlen0,
                elen0,
                page_size,
                page_stride,
                total_tokens,
                extra_page_size,
                extra_page_stride,
                extra_total_tokens,
                topk,
                extra_topk,
                Staged,
                scratch,
                TILE_N,
                HAS_EXTRA,
            )
            _sync_vc(0, 0, False)

            if steps > 1:
                g1 = g_start + 1
                q_grp1 = g1 // tiles_per_q
                tile1 = g1 % tiles_per_q
                req1 = q_grp1 // H_GROUPS
                b1 = req1 // SQ
                mlen1 = (
                    tl.minimum(tl.load(TopkLen + b1), topk) if HAS_TOPK_LEN else topk
                )
                elen1 = (
                    tl.minimum(tl.load(ExtraTopkLen + b1), extra_topk)
                    if (HAS_EXTRA and HAS_EXTRA_TOPK_LEN)
                    else extra_topk
                )
                _dequant_model1_tile_raw(
                    KV_i8,
                    Indices,
                    ExtraKV_i8,
                    ExtraIndices,
                    req1,
                    tile1,
                    main_tiles,
                    pid * 2 + 1,
                    sub,
                    mlen1,
                    elen1,
                    page_size,
                    page_stride,
                    total_tokens,
                    extra_page_size,
                    extra_page_stride,
                    extra_total_tokens,
                    topk,
                    extra_topk,
                    Staged,
                    scratch,
                    TILE_N,
                    HAS_EXTRA,
                )
                _sync_vc(1, 0, False)

            run_lse = tl.full((_SUB_HEADS,), -float("inf"), tl.float32)
            prev_lse = tl.full((_SUB_HEADS,), -float("inf"), tl.float32)
            prev_g = g_start

            for step in range(steps):
                bank = step & 1
                nbank = 1 - bank
                cur_g = g_start + step
                cur_q_grp = cur_g // tiles_per_q
                cur_tile = cur_g % tiles_per_q
                cur_req = cur_q_grp // H_GROUPS
                cur_b = cur_req // SQ

                if HAS_EXTRA and (cur_tile >= main_tiles):
                    local_t = cur_tile - main_tiles
                    t_offs = local_t * TILE_N + inner
                    cur_len = (
                        tl.minimum(tl.load(ExtraTopkLen + cur_b), extra_topk)
                        if HAS_EXTRA_TOPK_LEN
                        else extra_topk
                    )
                    in_b = t_offs < cur_len
                    ids = tl.load(
                        ExtraIndices + cur_req.to(tl.int64) * extra_topk + t_offs,
                        mask=in_b,
                        other=-1,
                    )
                    tok_valid = in_b & (ids >= 0) & (ids < extra_total_tokens)
                else:
                    t_offs = cur_tile * TILE_N + inner
                    cur_len = (
                        tl.minimum(tl.load(TopkLen + cur_b), topk)
                        if HAS_TOPK_LEN
                        else topk
                    )
                    in_b = t_offs < cur_len
                    ids = tl.load(
                        Indices + cur_req.to(tl.int64) * topk + t_offs,
                        mask=in_b,
                        other=-1,
                    )
                    tok_valid = in_b & (ids >= 0) & (ids < total_tokens)

                _sync_cv(bank, 2, True)
                bank_base = (pid * 2 + bank).to(tl.int64) * (64 * TILE_N)
                cur_lse = _tile_softmax_store_weights(
                    Scores, Weights, bank_base, head_base, tok_valid, sm_scale, TILE_N
                )
                _sync_vc(bank, 4, False)

                if step > 0:
                    _sync_cv(nbank, 6, True)
                    prev_q_grp = prev_g // tiles_per_q
                    prev_tile = prev_g % tiles_per_q
                    is_first = (prev_g == g_start) | (prev_tile == 0)
                    is_last = (prev_tile + 1) == tiles_per_q
                    pv_base = (pid * 2 + nbank).to(tl.int64) * (64 * 512)
                    run_lse = _fold_tile_and_maybe_flush(
                        PartialPV,
                        Acc,
                        PartOut,
                        PartLse,
                        Out,
                        Lse,
                        Sinks,
                        pv_base,
                        acc_base,
                        head_base,
                        prev_q_grp,
                        pid,
                        tiles_per_q,
                        total_tiles,
                        programs,
                        H_GROUPS,
                        SQ,
                        out_s0,
                        out_s1,
                        out_s2,
                        lse_s0,
                        lse_s1,
                        lse_s2,
                        run_lse,
                        prev_lse,
                        is_first,
                        is_last,
                        HAS_SINK,
                    )
                    if step + 1 < steps:
                        fg = g_start + step + 1
                        fq_grp = fg // tiles_per_q
                        ftile = fg % tiles_per_q
                        freq = fq_grp // H_GROUPS
                        fb = freq // SQ
                        fmlen = (
                            tl.minimum(tl.load(TopkLen + fb), topk)
                            if HAS_TOPK_LEN
                            else topk
                        )
                        felen = (
                            tl.minimum(tl.load(ExtraTopkLen + fb), extra_topk)
                            if (HAS_EXTRA and HAS_EXTRA_TOPK_LEN)
                            else extra_topk
                        )
                        _dequant_model1_tile_raw(
                            KV_i8,
                            Indices,
                            ExtraKV_i8,
                            ExtraIndices,
                            freq,
                            ftile,
                            main_tiles,
                            pid * 2 + nbank,
                            sub,
                            fmlen,
                            felen,
                            page_size,
                            page_stride,
                            total_tokens,
                            extra_page_size,
                            extra_page_stride,
                            extra_total_tokens,
                            topk,
                            extra_topk,
                            Staged,
                            scratch,
                            TILE_N,
                            HAS_EXTRA,
                        )
                        _sync_vc(nbank, 0, False)

                prev_lse = cur_lse
                prev_g = cur_g

            last_bank = (steps - 1) & 1
            _sync_cv(last_bank, 6, True)
            prev_q_grp = prev_g // tiles_per_q
            prev_tile = prev_g % tiles_per_q
            is_first = (prev_g == g_start) | (prev_tile == 0)
            pv_base = (pid * 2 + last_bank).to(tl.int64) * (64 * 512)
            _fold_tile_and_maybe_flush(
                PartialPV,
                Acc,
                PartOut,
                PartLse,
                Out,
                Lse,
                Sinks,
                pv_base,
                acc_base,
                head_base,
                prev_q_grp,
                pid,
                tiles_per_q,
                total_tiles,
                programs,
                H_GROUPS,
                SQ,
                out_s0,
                out_s1,
                out_s2,
                lse_s0,
                lse_s1,
                lse_s2,
                run_lse,
                prev_lse,
                is_first,
                True,
                HAS_SINK,
            )


# ============================================================================
# Kernel 3: Split-K Partition Merge Kernel (closed-form O(1) slot range)
# ============================================================================


@triton.jit(do_not_specialize=["tiles_per_q", "total_tasks", "grid_size"])
def _ascend_mla_merge_tiles_contig_kernel(
    PartOut,
    PartLse,
    Sinks,
    Out,
    Lse,
    tiles_per_q,
    total_tasks,
    grid_size,
    H_GROUPS: tl.constexpr,
    MERGE_HEADS: tl.constexpr,
    MAX_TILES: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Static-stride persistent 512-wide BF16 merge for contiguous sq==1 decode."""
    H_BLKS: tl.constexpr = 64 // MERGE_HEADS
    pid = tl.program_id(0)
    col = tl.arange(0, 512)
    t_idx = tl.arange(0, MAX_TILES)
    t_mask = t_idx < tiles_per_q

    for task in range(pid, total_tasks, grid_size):
        q_grp = task // H_BLKS
        h_blk = task % H_BLKS
        head = h_blk * MERGE_HEADS + tl.arange(0, MERGE_HEADS)
        first_g = q_grp * tiles_per_q

        all_lse = tl.load(
            PartLse + (first_g + t_idx[:, None]).to(tl.int64) * 64 + head[None, :],
            mask=t_mask[:, None],
            other=-float("inf"),
        )
        max_lse = tl.max(all_lse, axis=0)
        all_empty = max_lse == -float("inf")
        safe_m = tl.where(all_empty, 0.0, max_lse)
        exps = tl.where(
            all_lse == -float("inf"), 0.0, tl.exp(all_lse - safe_m[None, :])
        )
        sum_exp = tl.sum(exps, axis=0)
        safe_sum = tl.where(all_empty, 1.0, sum_exp)
        final_lse = tl.where(all_empty, -float("inf"), safe_m + tl.log(safe_sum))

        hg = q_grp % H_GROUPS
        scale_v = _compute_sink_scale(Sinks, hg, head, final_lse, HAS_SINK)
        inv_sum = scale_v / safe_sum
        lse_out = tl.where(all_empty, float("inf"), final_lse)
        tl.store(Lse + q_grp.to(tl.int64) * 64 + head, lse_out)

        g0 = first_g.to(tl.int64)
        l0 = tl.load(PartLse + g0 * 64 + head)
        w0 = tl.where(l0 == -float("inf"), 0.0, tl.exp(l0 - safe_m)) * inv_sum
        acc = (
            tl.load(PartOut + g0 * (64 * 512) + head[:, None] * 512 + col[None, :]).to(
                tl.float32
            )
            * w0[:, None]
        )
        for t in range(1, tiles_per_q):
            gt = (first_g + t).to(tl.int64)
            lt = tl.load(PartLse + gt * 64 + head)
            wt = tl.where(lt == -float("inf"), 0.0, tl.exp(lt - safe_m)) * inv_sum
            pv = tl.load(
                PartOut + gt * (64 * 512) + head[:, None] * 512 + col[None, :]
            ).to(tl.float32)
            acc += pv * wt[:, None]

        tl.store(
            Out + q_grp.to(tl.int64) * (64 * 512) + head[:, None] * 512 + col[None, :],
            acc.to(tl.bfloat16),
        )


@triton.jit
def _ascend_mla_merge_kernel(
    PartOut,
    PartLse,
    Sinks,
    Out,
    Lse,
    out_s0,
    out_s1,
    out_s2,
    lse_s0,
    lse_s1,
    lse_s2,
    SQ,
    tiles_per_q,
    total_tiles,
    programs,
    H_GROUPS: tl.constexpr,
    MERGE_HEADS: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    q_grp = tl.program_id(0)
    h_blk = tl.program_id(1)
    first_g = q_grp * tiles_per_q
    p0 = _uniform_tile_part(first_g, total_tiles, programs)
    p1 = _uniform_tile_part(first_g + tiles_per_q - 1, total_tiles, programs)
    if p0 == p1:
        return

    head = h_blk * MERGE_HEADS + tl.arange(0, MERGE_HEADS)
    col128 = tl.arange(0, 128)
    slot_start = q_grp + p0
    slot_end = q_grp + p1 + 1

    # Pass 1: find global max LSE across partitions
    max_lse = tl.full((MERGE_HEADS,), -float("inf"), tl.float32)
    for slot in range(slot_start, slot_end):
        v_lse = tl.load(PartLse + slot.to(tl.int64) * 64 + head)
        max_lse = tl.maximum(max_lse, v_lse)

    all_empty = max_lse == -float("inf")
    safe_m = tl.where(all_empty, 0.0, max_lse)

    sum_exp = tl.zeros((MERGE_HEADS,), tl.float32)
    for slot in range(slot_start, slot_end):
        v_lse = tl.load(PartLse + slot.to(tl.int64) * 64 + head)
        w = tl.where(v_lse == -float("inf"), 0.0, tl.exp(v_lse - safe_m))
        sum_exp += w

    safe_sum = tl.where(all_empty, 1.0, sum_exp)
    final_lse = tl.where(all_empty, -float("inf"), safe_m + tl.log(safe_sum))

    req_idx = q_grp // H_GROUPS
    hg = q_grp % H_GROUPS
    i_b = req_idx // SQ
    i_sq = req_idx % SQ

    scale_v = _compute_sink_scale(Sinks, hg, head, final_lse, HAS_SINK)
    inv_sum = scale_v / safe_sum
    lse_out = tl.where(all_empty, float("inf"), final_lse)
    tl.store(
        Lse
        + i_b.to(tl.int64) * lse_s0
        + (hg * 64 + head).to(tl.int64) * lse_s1
        + i_sq.to(tl.int64) * lse_s2,
        lse_out,
    )

    out_row_base = (
        Out
        + i_b.to(tl.int64) * out_s0
        + i_sq.to(tl.int64) * out_s1
        + (hg * 64 + head[:, None]).to(tl.int64) * out_s2
    )
    for c_off in range(0, 512, 128):
        cols = c_off + col128
        acc = tl.zeros((MERGE_HEADS, 128), tl.float32)
        for slot in range(slot_start, slot_end):
            v_lse = tl.load(PartLse + slot.to(tl.int64) * 64 + head)
            w = tl.where(v_lse == -float("inf"), 0.0, tl.exp(v_lse - safe_m))
            pv = tl.load(
                PartOut
                + slot.to(tl.int64) * (64 * 512)
                + head[:, None] * 512
                + cols[None, :]
            )
            acc += pv * w[:, None]
        tl.store(out_row_base + cols[None, :], (acc * inv_sum[:, None]).to(tl.bfloat16))


# ============================================================================
# Kernel 4: Dense BF16 Paged MLA Decode (UB-safe BLOCK_H=16 for Ascend 910B)
# ============================================================================


@triton.jit
def _ascend_dense_decode_kernel(
    Q,
    stride_qb,
    stride_qsq,
    stride_qh,
    KV,
    stride_kv_tok,
    BlockTable,
    stride_bt_b,
    SeqLens,
    Out,
    stride_ob,
    stride_osq,
    stride_oh,
    Lse,
    stride_lseb,
    stride_lseh,
    stride_lsesq,
    sm_scale,
    SQ,
    HQ: tl.constexpr,
    DQK: tl.constexpr,
    DV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_bsq = tl.program_id(1)
    i_b = pid_bsq // SQ
    i_sq = pid_bsq % SQ

    heads = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = heads < HQ
    offs_v = tl.arange(0, DV)
    offs_pe = DV + tl.arange(0, DQK - DV)

    q_base = (
        Q
        + i_b.to(tl.int64) * stride_qb
        + i_sq.to(tl.int64) * stride_qsq
        + heads[:, None].to(tl.int64) * stride_qh
    )
    q_nope = tl.load(q_base + offs_v[None, :], mask=mask_h[:, None], other=0.0)
    q_pe = tl.load(q_base + offs_pe[None, :], mask=mask_h[:, None], other=0.0)

    seqlen = tl.load(SeqLens + i_b)
    bt_base = BlockTable + i_b.to(tl.int64) * stride_bt_b
    e_max = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, DV), dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    n_tiles = (seqlen + BLOCK_N - 1) // BLOCK_N
    for t in range(n_tiles):
        tok0 = t * BLOCK_N
        pos = tok0 + offs_n
        mask_n = pos < seqlen
        pg_idx = tl.where(mask_n, pos // PAGE_SIZE, 0)
        sl_idx = tl.where(mask_n, pos % PAGE_SIZE, 0)
        page_num = tl.load(bt_base + pg_idx)
        kv_row = page_num.to(tl.int64) * PAGE_SIZE + sl_idx.to(tl.int64)
        kv_base = KV + kv_row[:, None] * stride_kv_tok
        v_c = tl.load(kv_base + offs_v[None, :], mask=mask_n[:, None], other=0.0)
        k_pe = tl.load(kv_base + offs_pe[None, :], mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q_nope, tl.trans(v_c), out_dtype=tl.float32)
        qk = tl.dot(q_pe, tl.trans(k_pe), acc=qk, out_dtype=tl.float32)
        qk = tl.where(mask_n[None, :], qk * sm_scale, -float("inf"))

        n_max = tl.maximum(e_max, tl.max(qk, axis=1))
        has_v = n_max != -float("inf")
        safe_m = tl.where(has_v, n_max, 0.0)
        re_scale = tl.where(e_max == -float("inf"), 0.0, tl.exp(e_max - safe_m))
        p = tl.where(mask_n[None, :], tl.exp(qk - safe_m[:, None]), 0.0)
        acc = acc * re_scale[:, None]
        acc = tl.dot(p.to(v_c.dtype), v_c, acc=acc, out_dtype=tl.float32)
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        e_max = n_max

    valid = e_max != -float("inf")
    safe_sum = tl.where(valid, e_sum, 1.0)
    out_val = tl.where(valid[:, None], acc / safe_sum[:, None], 0.0)
    lse_val = tl.where(valid, e_max + tl.log(safe_sum), float("inf"))

    o_base = (
        Out
        + i_b.to(tl.int64) * stride_ob
        + i_sq.to(tl.int64) * stride_osq
        + heads[:, None].to(tl.int64) * stride_oh
    )
    tl.store(
        o_base + offs_v[None, :], out_val.to(Out.dtype.element_ty), mask=mask_h[:, None]
    )
    l_base = (
        Lse
        + i_b.to(tl.int64) * stride_lseb
        + heads.to(tl.int64) * stride_lseh
        + i_sq.to(tl.int64) * stride_lsesq
    )
    tl.store(l_base, lse_val, mask=mask_h)
