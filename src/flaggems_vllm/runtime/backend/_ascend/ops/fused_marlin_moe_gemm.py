# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped quantized GEMM dispatch and matrix-strip kernels for Ascend Marlin MoE."""

import os

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_cube import (
    ensure_cube_mix_mode,
    marlin_cube_available,
    marlin_cube_drain_fix,
    marlin_cube_panel_all_rows,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_gemm_panel import (
    expert_panel_kernel,
    stream_panel_kernel,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_gemm_ring import (
    CORE_WORKSPACE_PADDING,
    gemm_kernel,
    load_a_tile,
    streaming_weight_pointer,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_weights import (
    load_weight_tile,
    no_auto_blockify_kwargs,
    resolve_device_index,
    supports_raw_decode,
    tle,
    weight_cache_offset,
)


@triton.jit
def _decode_strip_nmajor(
    Q,
    S,
    Matrix,
    expert,
    strip_col,
    slot,
    vp,
    n_vecs,
    K: tl.constexpr,
    N: tl.constexpr,
    STRIP_N: tl.constexpr,
    RAW_DECODE: tl.constexpr = False,
):
    N_PANELS: tl.constexpr = STRIP_N // 256
    HALF_COLS: tl.constexpr = STRIP_N // 128
    TOTAL_JOBS: tl.constexpr = HALF_COLS * (K // 128)
    r_idx = tl.arange(0, 128)
    c_idx = tl.arange(0, 128)
    expert64 = tl.full((), 0, tl.int64) + expert
    slot_base = (tl.full((), 0, tl.int64) + slot) * N_PANELS * K * 256
    for job in range(vp, TOTAL_JOBS, n_vecs):
        kb = job // HALF_COLS
        col_half = job % HALF_COLS
        p_idx = col_half // 2
        half = col_half % 2
        col = strip_col + col_half * 128
        weight = load_weight_tile(
            Q,
            S,
            expert64,
            col,
            kb,
            N,
            K,
            128,
            8,
            RAW_DECODE=RAW_DECODE,
        )
        dst_off = (
            slot_base
            + p_idx.to(tl.int64) * K * 256
            + kb.to(tl.int64) * 256 * 128
            + (half * 128 + r_idx[:, None]) * 128
            + c_idx[None, :]
        )
        tl.store(Matrix + dst_off, weight)


@triton.jit
def _fused_w2_dot_tile(
    A,
    panel_ptr,
    Output,
    row,
    col,
    RowEnd,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
):
    # Consume N-major decoded slabs [K // 128, 256, 128] directly via column-major
    # block pointers (order=(0, 1)) without Vector transpose.
    acc = tl.full((BM, 256), 0, tl.float32)
    for pair in range(K // 256):
        k0 = pair * 256
        k1 = k0 + 128
        a0 = load_a_tile(A, row, k0, K, BM, RowEnd, USE_BLOCK_PTR=True)
        b0 = tl.load(
            tl.make_block_ptr(
                panel_ptr + (pair * 2) * (256 * 128),
                (128, 256),
                (1, 128),
                (0, 0),
                (128, 256),
                (0, 1),
            )
        )
        a1 = load_a_tile(A, row, k1, K, BM, RowEnd, USE_BLOCK_PTR=True)
        b1 = tl.load(
            tl.make_block_ptr(
                panel_ptr + (pair * 2 + 1) * (256 * 128),
                (128, 256),
                (1, 128),
                (0, 0),
                (128, 256),
                (0, 1),
            )
        )
        if BM >= 96:
            al.compile_hint(a0, "dot_pad_only_k")
            al.compile_hint(a1, "dot_pad_only_k")
        acc = tl.dot(a0, b0, acc)
        acc = tl.dot(a1, b1, acc)
    dst = tl.make_block_ptr(
        Output + row * N + col,
        (RowEnd - row, 256),
        (N, 1),
        (0, 0),
        (BM, 256),
        (1, 0),
    )
    tl.store(dst, acc.to(Output.dtype.element_ty), boundary_check=(0,))


@triton.jit
def _fused_w2_dot_segment(
    A,
    panel_ptr,
    Output,
    begin,
    row_start,
    seg_cnt,
    seg_end,
    col,
    K: tl.constexpr,
    N: tl.constexpr,
):
    for local_m in range(0, seg_cnt, 128):
        cur_row = begin + row_start + local_m
        rem = seg_cnt - local_m
        if rem <= 32:
            _fused_w2_dot_tile(A, panel_ptr, Output, cur_row, col, seg_end, K, N, 32)
        elif rem <= 64:
            _fused_w2_dot_tile(A, panel_ptr, Output, cur_row, col, seg_end, K, N, 64)
        else:
            _fused_w2_dot_tile(A, panel_ptr, Output, cur_row, col, seg_end, K, N, 128)


@triton.jit(do_not_specialize=["E", "GRID", "WEIGHT_OFFSET"])
def fused_expert_matrix_w2_kernel(
    A,
    Q,
    S,
    Matrix,
    Counts,
    Offsets,
    Output,
    K: tl.constexpr,
    N: tl.constexpr,
    STRIP_N: tl.constexpr,
    E,
    GRID,
    WEIGHT_OFFSET=0,
    RAW_DECODE: tl.constexpr = False,
    RAW_CUBE: tl.constexpr = True,
):
    # Single-launch double-buffered N-major strip GEMM for wide-K low-E W2
    # (e.g. Mixtral M=1024/4096/16384): 40 AIVs decode strip s+1 directly into
    # Matrix[nxt] (no tl.trans) while 20 AICs project strip s via either
    # 4-bank L1 TLE Cube GEMM (RAW_CUBE=True) or pure tl.dot (RAW_CUBE=False).
    tl.static_assert(K % 256 == 0 and N % STRIP_N == 0 and STRIP_N % 256 == 0)
    pid = tl.program_id(0)
    N_PANELS: tl.constexpr = STRIP_N // 256
    NUM_STRIPS_PER_E: tl.constexpr = N // STRIP_N
    TOTAL_STRIPS = E * NUM_STRIPS_PER_E
    Matrix_base = Matrix
    with tle.scope(core_mode="cube"):
        if RAW_CUBE:
            ensure_cube_mix_mode(A, Output)
            IS_BF16: tl.constexpr = A.dtype.element_ty == tl.bfloat16
            cube_ran = 0
            # Wait for Vector prologue to finish decoding strip 0 into Matrix[0].
            tle.dsa.ascend.sync_block_all("all", 10)
            for s in range(TOTAL_STRIPS):
                cur = s & 1
                cur_e = s // NUM_STRIPS_PER_E
                cur_sc = (s % NUM_STRIPS_PER_E) * STRIP_N
                count = tl.load(Counts + cur_e)
                if count > 0:
                    begin = tl.load(Offsets + cur_e)
                    blk = tl.where(count <= 320, 16, tl.where(count <= 1280, 64, 128))
                    m_blocks = (count + blk - 1) // blk
                    total_blocks = N_PANELS * m_blocks
                    lo = (pid * total_blocks) // GRID
                    hi = ((pid + 1) * total_blocks) // GRID
                    for p_idx in range(N_PANELS):
                        p_lo = p_idx * m_blocks
                        p_hi = p_lo + m_blocks
                        seg_lo = tl.maximum(lo, p_lo)
                        seg_hi = tl.minimum(hi, p_hi)
                        if seg_lo < seg_hi:
                            row_start = (seg_lo - p_lo) * blk
                            row_end = tl.minimum((seg_hi - p_lo) * blk, count)
                            seg_cnt = row_end - row_start
                            row64 = (begin + row_start).to(tl.int64)
                            panel_off = (
                                (cur.to(tl.int64) * N_PANELS + p_idx.to(tl.int64))
                                * K
                                * 256
                            )
                            marlin_cube_panel_all_rows(
                                A,
                                Matrix_base,
                                Output,
                                row64 * K,
                                panel_off,
                                row64 * N + cur_sc + p_idx * 256,
                                seg_cnt,
                                K,
                                256,
                                N,
                                1,
                                IS_BF16,
                                tl.where(cube_ran > 0, 1, 0),
                                0,
                            )
                            cube_ran += 1
                tle.dsa.ascend.sync_block_all("all", 10)
            if cube_ran > 0:
                marlin_cube_drain_fix(Output, IS_BF16)
        else:
            tle.dsa.ascend.sync_block_all("all", 10)
            for s in range(TOTAL_STRIPS):
                cur = s & 1
                cur_e = s // NUM_STRIPS_PER_E
                cur_sc = (s % NUM_STRIPS_PER_E) * STRIP_N
                count = tl.load(Counts + cur_e)
                if count > 0:
                    begin = tl.load(Offsets + cur_e)
                    blk = tl.where(count <= 320, 16, tl.where(count <= 1280, 64, 128))
                    m_blocks = (count + blk - 1) // blk
                    total_blocks = N_PANELS * m_blocks
                    lo = (pid * total_blocks) // GRID
                    hi = ((pid + 1) * total_blocks) // GRID
                    for p_idx in range(N_PANELS):
                        p_lo = p_idx * m_blocks
                        p_hi = p_lo + m_blocks
                        seg_lo = tl.maximum(lo, p_lo)
                        seg_hi = tl.minimum(hi, p_hi)
                        if seg_lo < seg_hi:
                            row_start = (seg_lo - p_lo) * blk
                            row_end = tl.minimum((seg_hi - p_lo) * blk, count)
                            seg_cnt = row_end - row_start
                            seg_end = begin + row_end
                            panel_ptr = (
                                Matrix_base
                                + (cur.to(tl.int64) * N_PANELS + p_idx.to(tl.int64))
                                * K
                                * 256
                            )
                            col = cur_sc + p_idx * 256
                            _fused_w2_dot_segment(
                                A,
                                panel_ptr,
                                Output,
                                begin,
                                row_start,
                                seg_cnt,
                                seg_end,
                                col,
                                K,
                                N,
                            )
                tle.dsa.ascend.sync_block_all("all", 10)
    with tle.scope(core_mode="vector"):
        Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
        S = streaming_weight_pointer(S, WEIGHT_OFFSET)
        sub = tle.dsa.ascend.sub_vec_id()
        vp = pid * 2 + sub
        n_vecs = 2 * GRID
        if TOTAL_STRIPS > 0:
            if tl.load(Counts) > 0:
                _decode_strip_nmajor(
                    Q,
                    S,
                    Matrix,
                    0,
                    0,
                    0,
                    vp,
                    n_vecs,
                    K,
                    N,
                    STRIP_N,
                    RAW_DECODE=RAW_DECODE,
                )
        tle.dsa.ascend.sync_block_all("all", 10)
        for s in range(TOTAL_STRIPS):
            nxt = (s & 1) ^ 1
            ns = s + 1
            if ns < TOTAL_STRIPS:
                nxt_e = ns // NUM_STRIPS_PER_E
                nxt_sc = (ns % NUM_STRIPS_PER_E) * STRIP_N
                if tl.load(Counts + nxt_e) > 0:
                    _decode_strip_nmajor(
                        Q,
                        S,
                        Matrix,
                        nxt_e,
                        nxt_sc,
                        nxt,
                        vp,
                        n_vecs,
                        K,
                        N,
                        STRIP_N,
                        RAW_DECODE=RAW_DECODE,
                    )
            tle.dsa.ascend.sync_block_all("all", 10)


@triton.jit(do_not_specialize=["expert", "WEIGHT_OFFSET"])
def decode_expert_matrix(
    Q,
    S,
    B,
    Counts,
    expert,
    K: tl.constexpr,
    N: tl.constexpr,
    WEIGHT_OFFSET=0,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_MATRIX: tl.constexpr = False,
):
    Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
    S = streaming_weight_pointer(S, WEIGHT_OFFSET)
    if tl.load(Counts + expert) > 0:
        index = tl.arange(0, 128)
        for job in range(tl.program_id(0), (K // 128) * (N // 128), tl.num_programs(0)):
            group = job // (N // 128)
            col_tile = job % (N // 128)
            col = col_tile * 128
            weight = load_weight_tile(
                Q,
                S,
                tl.cast(expert, tl.int64),
                col,
                group,
                N,
                K,
                128,
                8,
                RAW_DECODE=RAW_DECODE,
            )
            if CONTIG_MATRIX:
                # Tiled [N // 128, K, 128]: one contiguous 32 KiB store per 128x128 tile.
                tl.store(
                    B
                    + (col_tile.to(tl.int64) * K + group * 128 + index[:, None]) * 128
                    + index[None, :],
                    tl.trans(weight),
                )
            else:
                tl.store(
                    B + (group * 128 + index[:, None]) * N + col + index[None, :],
                    tl.trans(weight),
                )


@triton.jit
def expert_matrix_tile(
    A,
    B,
    Output,
    row,
    col,
    valid,
    K: tl.constexpr,
    N: tl.constexpr,
    FULL: tl.constexpr,
    CONTIG_MATRIX: tl.constexpr = False,
):
    rows = tl.arange(0, 128)
    reduction = tl.arange(0, 256)
    if CONTIG_MATRIX:
        cols128 = tl.arange(0, 128)
        acc0 = tl.full((128, 128), 0, tl.float32)
        acc1 = tl.full((128, 128), 0, tl.float32)
        b0_base = B + (col // 128).to(tl.int64) * K * 128
        b1_base = b0_base + K * 128
        for block in tl.range(K // 256):
            start = block * 256
            ap = A + (row + rows[:, None]) * K + start + reduction[None, :]
            if FULL:
                a = tl.load(ap)
            else:
                tail = tl.make_block_ptr(
                    A + row * K, (valid, K), (K, 1), (0, start), (128, 256), (1, 0)
                )
                a = tl.load(tail, boundary_check=(0,), padding_option="zero")
            b0 = tl.load(
                b0_base + (start + reduction[:, None]) * 128 + cols128[None, :]
            )
            b1 = tl.load(
                b1_base + (start + reduction[:, None]) * 128 + cols128[None, :]
            )
            al.compile_hint(a, "dot_pad_only_k")
            al.compile_hint(b0, "dot_pad_only_k")
            al.compile_hint(b1, "dot_pad_only_k")
            acc0 = tl.dot(a, b0, acc0)
            acc1 = tl.dot(a, b1, acc1)
        if FULL:
            tl.store(
                Output + (row + rows[:, None]) * N + col + cols128[None, :],
                acc0.to(Output.dtype.element_ty),
            )
            tl.store(
                Output + (row + rows[:, None]) * N + col + 128 + cols128[None, :],
                acc1.to(Output.dtype.element_ty),
            )
        else:
            tail0 = tl.make_block_ptr(
                Output + row * N, (valid, N), (N, 1), (0, col), (128, 128), (1, 0)
            )
            tail1 = tl.make_block_ptr(
                Output + row * N,
                (valid, N),
                (N, 1),
                (0, col + 128),
                (128, 128),
                (1, 0),
            )
            tl.store(tail0, acc0.to(Output.dtype.element_ty), boundary_check=(0,))
            tl.store(tail1, acc1.to(Output.dtype.element_ty), boundary_check=(0,))
    else:
        columns = tl.arange(0, 256)
        acc = tl.full((128, 256), 0, tl.float32)
        for block in tl.range(K // 256):
            start = block * 256
            ap = A + (row + rows[:, None]) * K + start + reduction[None, :]
            if FULL:
                a = tl.load(ap)
            else:
                tail = tl.make_block_ptr(
                    A + row * K, (valid, K), (K, 1), (0, start), (128, 256), (1, 0)
                )
                a = tl.load(tail, boundary_check=(0,), padding_option="zero")
            b = tl.load(B + (start + reduction[:, None]) * N + col + columns[None, :])
            al.compile_hint(a, "dot_pad_only_k")
            al.compile_hint(b, "dot_pad_only_k")
            acc = tl.dot(a, b, acc)
        cp = Output + (row + rows[:, None]) * N + col + columns[None, :]
        if FULL:
            tl.store(cp, acc.to(Output.dtype.element_ty))
        else:
            tail = tl.make_block_ptr(
                Output + row * N, (valid, N), (N, 1), (0, col), (128, 256), (1, 0)
            )
            tl.store(tail, acc.to(Output.dtype.element_ty), boundary_check=(0,))


@triton.jit
def project_expert_matrix(
    A,
    B,
    Output,
    Counts,
    Offsets,
    expert,
    K: tl.constexpr,
    N: tl.constexpr,
    CONTIG_MATRIX: tl.constexpr = False,
):
    with tle.scope(core_mode="cube"):
        count = tl.load(Counts + expert)
        start = tl.load(Offsets + expert)
        tiles_m = tl.cdiv(count, 128)
        tiles_n: tl.constexpr = N // 256
        # Adjacent Cube programs reuse the same columns of this decoded expert.
        group_m: tl.constexpr = 16
        for job in range(tl.program_id(0), tiles_m * tiles_n, tl.num_programs(0)):
            first = job // (group_m * tiles_n) * group_m
            height = tl.minimum(group_m, tiles_m - first)
            local = job % (group_m * tiles_n)
            m = first + local % height
            col = local // height * 256
            remaining = count - m * 128
            if remaining >= 128:
                expert_matrix_tile(
                    A,
                    B,
                    Output,
                    start + m * 128,
                    col,
                    128,
                    K,
                    N,
                    True,
                    CONTIG_MATRIX=CONTIG_MATRIX,
                )
            else:
                expert_matrix_tile(
                    A,
                    B,
                    Output,
                    start + m * 128,
                    col,
                    remaining,
                    K,
                    N,
                    False,
                    CONTIG_MATRIX=CONTIG_MATRIX,
                )


@triton.jit
def int8_grouped_projection(
    A,
    Q,
    S,
    Experts,
    Out,
    tiles,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    for job in range(tl.program_id(0), tiles, tl.num_programs(0)):
        tile = job // (N // BN)
        expert = tl.load(Experts + tile)
        if expert >= 0:
            rows = tile * BM + tl.arange(0, BM)
            cols = (job % (N // BN)) * BN + tl.arange(0, BN)
            ks = tl.arange(0, 128)
            acc = tl.full((BM, BN), 0, tl.float32)
            for group in range(K // 128):
                a = tl.load(
                    A + rows[:, None].to(tl.int64) * K + group * 128 + ks[None, :]
                )
                weight_rows = (expert.to(tl.int64) * (K // 128) + group) * N + cols
                codes = tl.load(Q + weight_rows[:, None] * 128 + ks[None, :]).to(
                    tl.int8, bitcast=True
                )
                scale = tl.load(S + weight_rows)
                weight = codes.to(tl.float16) * scale[:, None]
                acc = tl.dot(a, tl.trans(weight), acc=acc)
            tl.store(
                Out + rows[:, None].to(tl.int64) * N + cols[None, :], acc.to(tl.float16)
            )


def _gemm_env_int(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def expert_panel_stages(k, n, bm, e, cores, *, wide_input=False, fuse_swiglu=False):
    """Select buffering for a K x N projection, before any fused SwiGLU."""
    expert_outer = k <= 512 and bm != 32
    # Full panels use distinct ready/release flags for the two stages.
    full_w1 = (
        k == 4096
        and n == 512
        and bm in (32, 128)
        and e >= cores
        and not wide_input
        and not fuse_swiglu
        and _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_FULL_W1", 0) != 0
    )
    full_panel = full_w1 or (
        bm == 128
        and k % 1024 == 0
        and n % 1024 == 0
        and e >= cores
        and not wide_input
        and not fuse_swiglu
    )
    stages = 2 if expert_outer or full_panel else 1
    return stages, expert_outer, full_panel


def grouped_quantized_gemm(
    a,
    w,
    s,
    experts,
    out,
    bm,
    bits=4,
    counts=None,
    offsets=None,
    tail_tiles=False,
    expert_panel=False,
    routes=None,
    topk=1,
    fuse_swiglu=False,
    panel_rows=0,
    portable_int8=False,
    stream_panel=False,
    full_panel_override=False,
):
    n, k = out.shape[1], a.shape[1]
    cores = get_device_core_counts(a.device)[0]
    raw_decode = supports_raw_decode()
    raw_cube_mode = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_RAW_CUBE", 1)
    raw_cube_avail = (
        raw_cube_mode != 0
        and marlin_cube_available()
        and a.dtype in (torch.bfloat16, torch.float16)
    )
    mixtral_opt = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_MIXTRAL_OPT", 1) != 0
    contig_bn512_en = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_CONTIG_BN512", 1) != 0
    cross_prefetch_en = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_CROSS_PREFETCH", 1) != 0
    raw_stream_cube = (
        raw_cube_avail
        and _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_RAW_STREAM_CUBE", 1) != 0
    )
    raw_panel_cube_mode = _gemm_env_int(
        "FLAGGEMS_ASCEND_MARLIN_RAW_PANEL_CUBE", raw_cube_mode
    )
    if portable_int8:
        # CANN allocates scratch per program. Iterate tiles on the physical cores
        # so large prefills cannot request scratch for the whole logical grid.
        tiles = (out.shape[0] // bm) * (n // 64)
        int8_grouped_projection[(min(tiles, cores),)](
            a,
            w,
            s,
            experts,
            out,
            tiles,
            n,
            k,
            bm,
            64,
            num_warps=1,
            **no_auto_blockify_kwargs(),
        )
        return
    # Each group128 weight tile is read once per projected row block.
    weight_offset = (
        weight_cache_offset(resolve_device_index(a.device))
        if bits == 8
        and (a.dtype == torch.float16 or expert_panel)
        and k % 1024 == 0
        and s.stride(1) % 1024 == 0
        else 0
    )
    core_padding = CORE_WORKSPACE_PADDING if weight_offset else 0
    if expert_panel:
        assert counts is not None and offsets is not None
        assert a.shape[0] == out.shape[0] == experts.numel() * bm
        if fuse_swiglu:
            n *= 2
        if (
            stream_panel
            and w.ndim == 5
            and not fuse_swiglu
            and k >= 1024
            and k % 256 == 0
            and n % 256 == 0
        ):
            stream_grid = min(w.shape[0] * (n // 256), cores)
            stream_work = torch.empty(
                stream_grid * (4 * 256 * 128 + core_padding),
                device=a.device,
                dtype=a.dtype,
            )
            stream_raw_opts = (
                {
                    "enable_auto_bind_sub_block": False,
                    "disable_auto_cv_work_space_manage": True,
                    "enable_legacy_insert_load_store_for_mix_cv": True,
                }
                if raw_stream_cube
                else {}
            )
            stream_panel_kernel[(stream_grid,)](
                a,
                w,
                s,
                counts,
                offsets,
                stream_work,
                out,
                k,
                n,
                s.stride(1),
                w.shape[0],
                stream_grid,
                WEIGHT_OFFSET=weight_cache_offset(resolve_device_index(a.device)),
                CORE_PADDING=core_padding,
                RAW_CUBE=raw_stream_cube,
                disable_auto_inject_block_sync=True,
                unit_flag=None if raw_stream_cube else True,
                sync_solver=None if raw_stream_cube else False,
                num_warps=1,
                enable_fp_fusion=False,
                multibuffer=False,
                **stream_raw_opts,
                **no_auto_blockify_kwargs(),
            )
            return
        panel_bn = 224 if panel_rows == 144 else 256
        panel_stages, expert_outer, full_panel = expert_panel_stages(
            k,
            n,
            bm,
            w.shape[0],
            cores,
            wide_input=bool(panel_rows),
            fuse_swiglu=fuse_swiglu,
        )
        if (
            full_panel_override
            and not expert_outer
            and not fuse_swiglu
            and not panel_rows
        ):
            panel_stages, full_panel = 2, True
        if (w.ndim == 5 or bits == 4) and k == 256 and n == 4096:
            # Two short down-projection panels fit the up-projection workspace.
            # Distribute column panels over cores with full-panel double buffering.
            panel_stages, expert_outer, full_panel = 2, False, True
        panel_grid = min(
            w.shape[0] if expert_outer else w.shape[0] * (n // panel_bn), cores
        )
        # Single-launch double-buffered N-major strip kernel for wide-K low-E W2
        # (e.g. Mixtral M=1024/4096/16384). Keeps 112 MiB L2-resident and eliminates
        # 16 sequential launches + Vector transpose.
        if (
            bits == 8
            and w.ndim == 4
            and bm == 32
            and not fuse_swiglu
            and k >= 8192
            and k % 256 == 0
            and n % 256 == 0
            and n == s.stride(1)
            and w.shape[0] < cores
            and a.shape[0] >= 512 * w.shape[0]
            and n <= panel_grid * panel_bn
            and _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_MIXTRAL_FUSED_W2", 1) != 0
        ):
            w2_strip4096 = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_W2_STRIP4096", 0) != 0
            strip_n = (
                4096
                if (w2_strip4096 and n >= 4096 and n % 4096 == 0)
                else (
                    2048
                    if (n >= 2048 and n % 2048 == 0)
                    else (1024 if (n >= 1024 and n % 1024 == 0) else n)
                )
            )
            if w2_strip4096 or 2 * strip_n <= panel_grid * panel_bn:
                matrix = torch.empty(
                    (2, strip_n // 256, k // 128, 256, 128),
                    device=a.device,
                    dtype=a.dtype,
                )
                fused_w2_raw_opts = (
                    {
                        "enable_auto_bind_sub_block": False,
                        "disable_auto_cv_work_space_manage": True,
                        "enable_legacy_insert_load_store_for_mix_cv": True,
                    }
                    if raw_cube_avail
                    else {}
                )
                fused_expert_matrix_w2_kernel[(cores,)](
                    a,
                    w,
                    s,
                    matrix,
                    counts,
                    offsets,
                    out,
                    k,
                    n,
                    strip_n,
                    w.shape[0],
                    cores,
                    WEIGHT_OFFSET=weight_offset,
                    RAW_DECODE=raw_decode,
                    RAW_CUBE=raw_cube_avail,
                    disable_auto_inject_block_sync=True,
                    unit_flag=None if raw_cube_avail else True,
                    sync_solver=None if raw_cube_avail else False,
                    num_warps=1,
                    enable_fp_fusion=False,
                    multibuffer=False,
                    **fused_w2_raw_opts,
                    **no_auto_blockify_kwargs(),
                )
                return
        # For a long reduction with many rows per expert, the existing panel
        # budget can hold one complete decoded matrix. Reuse it across row tiles.
        if (
            bm == 32
            and not fuse_swiglu
            and k >= 8192
            and k % 256 == 0
            and n % 256 == 0
            and n == s.stride(1)
            and w.shape[0] < cores
            and a.shape[0] >= 512 * w.shape[0]
            and n <= panel_grid * panel_bn
            and bits == 8
            and (
                a.dtype == torch.float16 or (mixtral_opt and a.dtype == torch.bfloat16)
            )
        ):
            contig_matrix = mixtral_opt
            matrix = torch.empty(
                (n // 128, k, 128) if contig_matrix else (k, n),
                device=a.device,
                dtype=a.dtype,
            )
            for expert in range(w.shape[0]):
                decode_expert_matrix[(2 * cores,)](
                    w,
                    s,
                    matrix,
                    counts,
                    expert,
                    k,
                    n,
                    num_warps=1,
                    multibuffer=False,
                    WEIGHT_OFFSET=weight_offset,
                    RAW_DECODE=raw_decode,
                    CONTIG_MATRIX=contig_matrix,
                    **no_auto_blockify_kwargs(),
                )
                project_expert_matrix[(cores,)](
                    a,
                    matrix,
                    out,
                    counts,
                    offsets,
                    expert,
                    k,
                    n,
                    CONTIG_MATRIX=contig_matrix,
                    unit_flag=True,
                    sync_solver=False,
                    num_warps=1,
                    multibuffer=True,
                    enable_preload=True,
                    enable_fp_fusion=False,
                    **no_auto_blockify_kwargs(),
                )
            return
        panel_work = torch.empty(
            panel_grid * (panel_stages * panel_bn * k + core_padding),
            device=a.device,
            dtype=a.dtype,
        )
        gate_cache = (
            torch.empty((panel_grid, 2, 128, panel_bn), device=a.device, dtype=a.dtype)
            if fuse_swiglu
            else None
        )
        sections = ((0, n, panel_bn),)
        if panel_rows and n % panel_bn:
            # The final narrower panel reads from the original pitched weight
            # matrix and writes into the matching columns of the output.
            tail = n % panel_bn
            sections = ((0, n - tail, panel_bn), (n - tail, tail, tail))
        for start, width, tile_n in sections:
            if width == n:
                weights, scales, destination = w, s, out
            else:
                weights = w.narrow(2, start, width)
                scales = s.narrow(2, start, width)
                destination = out.narrow(1, start, width)
            use_panel_cube = (
                raw_cube_avail
                and raw_panel_cube_mode != 0
                and not fuse_swiglu
                and tile_n <= 256
                and tile_n % 16 == 0
                and (
                    (k >= 1024 and n >= 1024)
                    if raw_panel_cube_mode == 1
                    else (k >= 512)
                )
            )
            sync_chunk = 4 if k <= 1024 else (8 if k <= 8192 else 16)
            chunk_ring_ok = (k // 128) % sync_chunk == 0 and (
                k // 128
            ) // sync_chunk <= 8
            use_chunk_ring = (
                panel_stages == 1
                and not full_panel
                and not expert_outer
                and (
                    not panel_rows
                    or (panel_rows == 96 and width == n and out.stride(0) == width)
                )
                and gate_cache is None
                and w.ndim == 5
                and tile_n == 256
                and k >= 512
                and chunk_ring_ok
                and _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_PANEL_CHUNKRING", 1) != 0
            )
            panel_raw_opts = (
                {
                    "enable_auto_bind_sub_block": False,
                    "disable_auto_cv_work_space_manage": True,
                    "enable_legacy_insert_load_store_for_mix_cv": True,
                }
                if use_panel_cube
                else {}
            )
            expert_panel_kernel[(panel_grid,)](
                a,
                weights,
                scales,
                counts,
                offsets,
                panel_work,
                destination,
                k,
                width,
                s.stride(1),
                w.shape[0],
                bm,
                tile_n,
                panel_grid,
                bits,
                panel_stages,
                expert_outer,
                GateCache=gate_cache,
                PANEL_ROWS=panel_rows,
                PANEL_STRIDE=out.stride(0),
                FULL_PANEL=full_panel,
                WEIGHT_OFFSET=weight_offset,
                RAW_DECODE=raw_decode,
                RAW_CUBE=use_panel_cube,
                CHUNK_RING=use_chunk_ring,
                disable_auto_inject_block_sync=True,
                unit_flag=None if use_panel_cube else True,
                sync_solver=None if use_panel_cube else False,
                num_warps=1,
                enable_fp_fusion=False,
                multibuffer=False,
                **panel_raw_opts,
                **no_auto_blockify_kwargs(),
            )
        return
    # Limit BN to fit two decoded BF16 weight tiles and both A tiles in L1.
    bn = min(n & -n, 512 if bits == 8 and bm <= 64 else 256, 32768 // bm)
    w1_bn256 = _gemm_env_int("FLAGGEMS_ASCEND_MARLIN_W1_BN256", 0)
    if (
        w1_bn256 > 0
        and w.ndim == 5
        and bits == 8
        and k == 4096
        and n == 512
        and bm <= 64
        and bn == 512
        and (routes is None or w1_bn256 >= 2)
    ):
        # 512 column tiles reduce wave-tail idle cores and use contiguous 32 KiB
        # MTE3 stores in the K-major double-buffered BN=256 decoder.
        bn = 256
    large_fp16 = bits == 8 and a.dtype == torch.float16 and bm == 128
    merge = (
        bm == 128
        and ((k == 256 and n == 4096) or (k == 4096 and n == 512))
        and not large_fp16
    )
    tail_tiles = tail_tiles and not large_fp16
    counts = None if large_fp16 else counts
    assert not tail_tiles or (
        bits == 8 and merge and counts is not None and offsets is not None
    )
    input_bm = bm
    if merge:
        assert offsets is not None and experts.numel() * input_bm == out.shape[0]
        bm, bn = 256, 128
    tasks = out.shape[0] // input_bm * (n // bn)
    grid = min(tasks, cores)
    if merge and k == 4096:
        grid = min(grid, 19)
    k_major = w.ndim == 5 and not merge and not tail_tiles and bn in (256, 512)
    if k_major:
        assert bits == 8 and bn in (256, 512) and not merge and not tail_tiles
        weight_offset = weight_cache_offset(resolve_device_index(a.device))
    stages = 4 if k_major or (a.dtype == torch.float16 and bn == 512) else 2
    work = torch.empty(
        (grid * (stages * (512 if tail_tiles else bn) * 128 + core_padding),),
        device=a.device,
        dtype=a.dtype,
    )
    # Wide FP16 tiles reuse L0C across projections. Use the Cube unit flags
    # for the handoff from matrix accumulation to the FIX writeback pipeline.
    wide_fp16 = (
        bits == 8 and a.dtype == torch.float16 and k % 1024 == 0 and n % 1024 == 0
    )
    use_unit_flag = wide_fp16 or (k_major and bm >= 128)
    use_contig_bn512 = contig_bn512_en and k_major and bn == 512
    use_cross_prefetch = cross_prefetch_en and k_major and not merge and not tail_tiles
    gemm_kernel[(grid,)](
        a,
        w,
        s,
        experts,
        work,
        out,
        bm,
        n,
        k,
        bn,
        tasks,
        grid,
        merge,
        bits,
        counts,
        offsets,
        tail_tiles,
        routes,
        topk,
        WEIGHT_OFFSET=weight_offset,
        K_MAJOR=k_major,
        E=w.shape[0] if offsets is not None else 0,
        RAW_DECODE=raw_decode,
        CONTIG_BN512=use_contig_bn512,
        CROSS_PREFETCH=use_cross_prefetch,
        disable_auto_inject_block_sync=True,
        unit_flag=True if use_unit_flag else None,
        sync_solver=False if use_unit_flag else None,
        CORE_PADDING=core_padding,
        num_warps=1,
        enable_fp_fusion=False,
        multibuffer=False,
        enable_preload=(
            True if bits == 8 and a.dtype == torch.float16 and bn == 512 else None
        ),
        **no_auto_blockify_kwargs(),
    )
