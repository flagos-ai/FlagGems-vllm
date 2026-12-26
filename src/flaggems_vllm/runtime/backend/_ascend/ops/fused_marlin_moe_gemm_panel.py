# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Expert-panel and streaming Cube/Vector kernels for Ascend Marlin MoE."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_cube import (
    ensure_cube_mix_mode,
    marlin_cube_drain_fix,
    marlin_cube_fixpipe,
    marlin_cube_panel_all_rows,
    marlin_cube_stream_chunk,
    marlin_cube_stream_k128,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_gemm_ring import (
    cube_tile_pair,
    dequantize_k_stages,
    drain_weight_ring,
    load_a_tile,
    load_cube_weight_stage,
    silu_mul,
    streaming_weight_pointer,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_weights import (
    decode_64x256,
    decode_64x256_bf16s,
    decode_panel_k_rows,
    load_weight_tile,
    sync_ring_set,
    sync_ring_wait,
    tle,
)


@triton.jit
def compact_panel_tile(
    A,
    panel,
    output,
    row,
    col,
    pid,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    FIRST: tl.constexpr = False,
    RowEnd=None,
    K_MAJOR: tl.constexpr = False,
):
    cube_tile_pair(
        A,
        panel,
        output,
        row,
        col,
        pid,
        pid * 0,
        K,
        N,
        BM,
        BN,
        RowEnd,
        BN,
        FIRST,
        USE_BLOCK_PTR=RowEnd is not None,
        K_MAJOR=K_MAJOR,
    )


@triton.jit
def decode_expert_panel(
    Q,
    S,
    Work,
    vector_expert,
    vector_col,
    pid,
    sub,
    vector_iteration,
    WEIGHT_N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    FULL_PANEL: tl.constexpr,
    BITS: tl.constexpr,
    GATE_STRIDE: tl.constexpr = 0,
    RAW_DECODE: tl.constexpr = False,
):
    K_MAJOR: tl.constexpr = Q.dtype.element_ty == tl.int8
    VBN: tl.constexpr = BN // 2
    if vector_iteration >= STAGES:
        if FULL_PANEL and vector_iteration % 2 != 0:
            sync_ring_wait("cube", "vector", 7)
        else:
            sync_ring_wait("cube", "vector", 3)
    vector_stage = (pid * STAGES + vector_iteration % STAGES) * BN * K
    if K_MAJOR and GATE_STRIDE == 0:
        tl.static_assert(BN == 256 and WEIGHT_N % 512 == 0 and K % 256 == 0)
        lanes = tl.arange(0, 16384)
        cols = tl.arange(0, 256)
        q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
        q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
        s0_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
        s1_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
        first_col = vector_col - sub * 128
        base0 = vector_expert.to(tl.int64) * (K // 128) * WEIGHT_N + first_col
        q_start = (base0 - first_col % 256) * 128 + first_col % 256 + sub * 16384
        sub_q = sub * 16384
        PAIRS: tl.constexpr = K // 256
        tle.dsa.copy(Q + q_start + lanes, q0_ub, [16384])
        tle.dsa.copy(S + base0 + cols, s0_ub, [256])
        for pair in range(PAIRS):
            kb0 = pair * 2
            kb1 = kb0 + 1
            tle.dsa.copy(Q + q_start + kb1 * WEIGHT_N * 128 + lanes, q1_ub, [16384])
            tle.dsa.copy(S + base0 + kb1 * WEIGHT_N + cols, s1_ub, [256])
            if S.dtype.element_ty == tl.bfloat16:
                y0 = decode_64x256_bf16s(
                    tle.dsa.to_tensor(q0_ub, writable=False),
                    tle.dsa.to_tensor(s0_ub, writable=False),
                )
            else:
                sc0 = tle.dsa.to_tensor(s0_ub, writable=False).to(tl.float32)
                y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), sc0)
            if not FULL_PANEL and kb0 >= 2:
                sync_ring_wait("cube", "vector", 4)
            tl.store(Work + vector_stage + kb0 * 32768 + sub_q + lanes, y0)
            if not FULL_PANEL:
                sync_ring_set("vector", "cube", 2)
            if pair + 1 < PAIRS:
                kb2 = kb0 + 2
                tle.dsa.copy(Q + q_start + kb2 * WEIGHT_N * 128 + lanes, q0_ub, [16384])
                tle.dsa.copy(S + base0 + kb2 * WEIGHT_N + cols, s0_ub, [256])
            if S.dtype.element_ty == tl.bfloat16:
                y1 = decode_64x256_bf16s(
                    tle.dsa.to_tensor(q1_ub, writable=False),
                    tle.dsa.to_tensor(s1_ub, writable=False),
                )
            else:
                sc1 = tle.dsa.to_tensor(s1_ub, writable=False).to(tl.float32)
                y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), sc1)
            if not FULL_PANEL and kb1 >= 2:
                sync_ring_wait("cube", "vector", 4)
            tl.store(Work + vector_stage + kb1 * 32768 + sub_q + lanes, y1)
            if not FULL_PANEL:
                sync_ring_set("vector", "cube", 2)
    else:
        for kb in range(K // 128):
            if K_MAJOR:
                tl.static_assert(BN == 256 and WEIGHT_N % 512 == 0)
                decode_panel_k_rows(
                    Q,
                    S,
                    Work + vector_stage + kb * BN * 128,
                    vector_expert,
                    vector_col,
                    sub,
                    kb,
                    WEIGHT_N,
                    K,
                    FULL_PANEL,
                    GATE_STRIDE,
                )
            else:
                ns = tl.arange(0, triton.next_power_of_2(VBN))
                ks = tl.arange(0, 128)
                decoded = load_weight_tile(
                    Q,
                    S,
                    vector_expert,
                    vector_col,
                    kb,
                    WEIGHT_N,
                    K,
                    VBN,
                    BITS,
                    RAW_DECODE=RAW_DECODE,
                )
                if not FULL_PANEL and kb >= 2:
                    sync_ring_wait("cube", "vector", 4)
                if VBN & (VBN - 1):
                    dst = tl.make_block_ptr(
                        Work + vector_stage + (kb * BN + sub * VBN) * 128,
                        (VBN, 128),
                        (128, 1),
                        (0, 0),
                        (VBN, 128),
                        (1, 0),
                    )
                    tl.store(dst, decoded)
                else:
                    tl.store(
                        Work
                        + vector_stage
                        + kb * BN * 128
                        + (sub * VBN + ns[:, None]) * 128
                        + ks[None, :],
                        decoded,
                    )
            if not FULL_PANEL:
                sync_ring_set("vector", "cube", 2)
    if FULL_PANEL:
        if vector_iteration % 2 == 0:
            sync_ring_set("vector", "cube", 2)
        else:
            sync_ring_set("vector", "cube", 4)
    else:
        for _ in range(tl.minimum(K // 128, 2)):
            sync_ring_wait("cube", "vector", 4)


@triton.jit
def raw_project_panel_all_rows(
    A,
    Work,
    Output,
    panel_off,
    row,
    col,
    count,
    K: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    BN: tl.constexpr,
    FIRST_STREAM: tl.constexpr,
    K_MAJOR: tl.constexpr,
    wait_prev_fix=0,
    drain_fix_end=1,
):
    TRANSPOSE_B: tl.constexpr = 0 if K_MAJOR else 1
    IS_BF16: tl.constexpr = A.dtype.element_ty == tl.bfloat16
    row64 = row.to(tl.int64)
    panel_off64 = tl.full((), 0, tl.int64) + panel_off
    if FIRST_STREAM:
        valid0 = tl.minimum(count, 128)
        m_pad0 = ((valid0 + 15) // 16) * 16
        K_SLABS: tl.constexpr = K // 128
        for kb in range(K_SLABS):
            sync_ring_wait("vector", "cube", 2)
            marlin_cube_stream_k128(
                A,
                Work,
                row64 * K + kb * 128,
                panel_off64 + kb * BN * 128,
                valid0,
                m_pad0,
                K,
                BN,
                TRANSPOSE_B,
                kb,
                K_SLABS,
                IS_BF16,
                wait_prev_fix,
            )
            sync_ring_set("cube", "vector", 4)
        if count > 128:
            # Overlap M-tile 0's Fixpipe with M-tile 1's MTE2+MTE1 in panel_all_rows.
            marlin_cube_fixpipe(
                Output,
                row64 * OUT_STRIDE + col,
                valid0,
                m_pad0,
                BN,
                OUT_STRIDE,
                IS_BF16,
                0,
            )
            row_rest = (row + 128).to(tl.int64)
            marlin_cube_panel_all_rows(
                A,
                Work,
                Output,
                row_rest * K,
                panel_off64,
                row_rest * OUT_STRIDE + col,
                count - 128,
                K,
                BN,
                OUT_STRIDE,
                TRANSPOSE_B,
                IS_BF16,
                1,
                drain_fix_end,
            )
        else:
            marlin_cube_fixpipe(
                Output,
                row64 * OUT_STRIDE + col,
                valid0,
                m_pad0,
                BN,
                OUT_STRIDE,
                IS_BF16,
                drain_fix_end,
            )
    else:
        marlin_cube_panel_all_rows(
            A,
            Work,
            Output,
            row64 * K,
            panel_off64,
            row64 * OUT_STRIDE + col,
            count,
            K,
            BN,
            OUT_STRIDE,
            TRANSPOSE_B,
            IS_BF16,
            wait_prev_fix,
            drain_fix_end,
        )


@triton.jit
def resident_down_panel(
    A,
    panel,
    Output,
    begin,
    col,
    count,
    pid,
    N: tl.constexpr,
    FIRST: tl.constexpr = False,
    K_MAJOR: tl.constexpr = True,
):
    # A K256 x N256 BF16/FP16 panel occupies 128 KiB. Pre-load both K128 weight
    # slabs once outside the M-tile loop so they stay resident in L1 across rows.
    b0 = load_cube_weight_stage(panel, pid, pid * 0, 256, 256, FIRST, K_MAJOR=K_MAJOR)
    b1 = load_cube_weight_stage(
        panel, pid, pid * 0 + 1, 256, 256, FIRST, K_MAJOR=K_MAJOR
    )
    end = begin + count
    for start in range(0, count, 128):
        row = begin + start
        a0 = load_a_tile(A, row, 0, 256, 128, end, True)
        a1 = load_a_tile(A, row, 128, 256, 128, end, True)
        al.compile_hint(a0, "dot_pad_only_k")
        al.compile_hint(a1, "dot_pad_only_k")
        acc = tl.dot(a0, b0, tl.full((128, 256), 0, tl.float32))
        acc = tl.dot(a1, b1, acc)
        dst = tl.make_block_ptr(
            Output + row * N + col,
            (count - start, 256),
            (N, 1),
            (0, 0),
            (128, 256),
            (1, 0),
        )
        tl.store(dst, acc.to(Output.dtype.element_ty), boundary_check=(0,))


@triton.jit
def _chunk_ring_dot_tile(
    A,
    panel,
    Output,
    row,
    col,
    RowEnd,
    pid,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SYNC_CHUNK: tl.constexpr,
    N_CHUNKS: tl.constexpr,
    WAIT_V: tl.constexpr,
    RELEASE_V: tl.constexpr,
):
    # Pure tl.dot chunked CV overlap for STAGES=1 K-major expert panels.
    acc = tl.full((BM, BN), 0, tl.float32)
    for c in range(N_CHUNKS):
        if WAIT_V:
            sync_ring_wait("vector", "cube", 2)
        kb0 = c * SYNC_CHUNK
        for p in range(SYNC_CHUNK // 2):
            k_idx0 = kb0 + p * 2
            k_idx1 = k_idx0 + 1
            a0 = load_a_tile(A, row, k_idx0 * 128, K, BM, RowEnd, USE_BLOCK_PTR=True)
            b0 = load_cube_weight_stage(
                panel, pid, k_idx0, BN, PANEL_N=BN, STREAM_FIRST=False, K_MAJOR=True
            )
            a1 = load_a_tile(A, row, k_idx1 * 128, K, BM, RowEnd, USE_BLOCK_PTR=True)
            b1 = load_cube_weight_stage(
                panel, pid, k_idx1, BN, PANEL_N=BN, STREAM_FIRST=False, K_MAJOR=True
            )
            if BM >= 96:
                al.compile_hint(a0, "dot_pad_only_k")
                al.compile_hint(a1, "dot_pad_only_k")
            acc = tl.dot(a0, b0, acc)
            acc = tl.dot(a1, b1, acc)
        if RELEASE_V:
            sync_ring_set("cube", "vector", 4)
    dst = tl.make_block_ptr(
        Output + row * N + col,
        (RowEnd - row, BN),
        (N, 1),
        (0, 0),
        (BM, BN),
        (1, 0),
    )
    tl.store(dst, acc.to(Output.dtype.element_ty), boundary_check=(0,))


@triton.jit
def project_panel_rows(
    A,
    panel,
    output,
    row,
    col,
    pid,
    count,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    FIRST: tl.constexpr,
    TAIL16: tl.constexpr,
    K_MAJOR: tl.constexpr = False,
):
    compact_panel_tile(
        A, panel, output, row, col, pid, K, N, BM, BN, FIRST, K_MAJOR=K_MAJOR
    )
    for start in range(BM, count, BM):
        remaining = count - start
        if TAIL16 and remaining <= 16:
            compact_panel_tile(
                A, panel, output, row + start, col, pid, K, N, 16, BN, K_MAJOR=K_MAJOR
            )
        elif remaining <= 32:
            compact_panel_tile(
                A, panel, output, row + start, col, pid, K, N, 32, BN, K_MAJOR=K_MAJOR
            )
        elif remaining <= 64:
            compact_panel_tile(
                A, panel, output, row + start, col, pid, K, N, 64, BN, K_MAJOR=K_MAJOR
            )
        else:
            compact_panel_tile(
                A, panel, output, row + start, col, pid, K, N, BM, BN, K_MAJOR=K_MAJOR
            )


@triton.jit
def _cube_chunk_ring_expert(
    A,
    Work_base,
    Output,
    panel_off64,
    cube_begin,
    cube_col,
    cube_count,
    tile_step,
    K: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    SYNC_CHUNK: tl.constexpr,
    N_CHUNKS: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    num_tiles = (cube_count + 127) // 128
    row0 = cube_begin.to(tl.int64)
    wait_prev = tl.where(tile_step > 0, 1, 0)
    if num_tiles == 1:
        valid0 = cube_count
        m_pad0 = ((valid0 + 15) // 16) * 16
        for c in range(N_CHUNKS):
            kb0 = c * SYNC_CHUNK
            sync_ring_wait("vector", "cube", 2)
            marlin_cube_stream_chunk(
                A,
                Work_base,
                row0 * K + kb0 * 128,
                panel_off64 + kb0 * BN * 128,
                valid0,
                m_pad0,
                K,
                BN,
                0,
                kb0,
                SYNC_CHUNK,
                IS_BF16,
                wait_prev,
            )
            sync_ring_set("cube", "vector", 4)
        marlin_cube_fixpipe(
            Output, row0 * N + cube_col, valid0, m_pad0, BN, N, IS_BF16, 0
        )
        tile_step += 1
    else:
        # Tile 0: consume chunks as Vector decodes them; hold Work for remaining tiles.
        for c in range(N_CHUNKS):
            kb0 = c * SYNC_CHUNK
            sync_ring_wait("vector", "cube", 2)
            marlin_cube_stream_chunk(
                A,
                Work_base,
                row0 * K + kb0 * 128,
                panel_off64 + kb0 * BN * 128,
                128,
                128,
                K,
                BN,
                0,
                kb0,
                SYNC_CHUNK,
                IS_BF16,
                wait_prev,
            )
        marlin_cube_fixpipe(Output, row0 * N + cube_col, 128, 128, BN, N, IS_BF16, 0)
        tile_step += 1
        # Middle tiles 1 .. num_tiles - 2 (no Vector sync needed).
        if num_tiles >= 3:
            mid_row = (cube_begin + 128).to(tl.int64)
            marlin_cube_panel_all_rows(
                A,
                Work_base,
                Output,
                mid_row * K,
                panel_off64,
                mid_row * N + cube_col,
                (num_tiles - 2) * 128,
                K,
                BN,
                N,
                0,
                IS_BF16,
                1,
                0,
            )
            tile_step += 1
        # Last tile: release each chunk immediately so Vector overlaps next panel.
        last_start = (num_tiles - 1) * 128
        last_valid = cube_count - last_start
        last_mpad = ((last_valid + 15) // 16) * 16
        last_row = (cube_begin + last_start).to(tl.int64)
        for c in range(N_CHUNKS):
            kb0 = c * SYNC_CHUNK
            marlin_cube_stream_chunk(
                A,
                Work_base,
                last_row * K + kb0 * 128,
                panel_off64 + kb0 * BN * 128,
                last_valid,
                last_mpad,
                K,
                BN,
                0,
                kb0,
                SYNC_CHUNK,
                IS_BF16,
                1,
            )
            sync_ring_set("cube", "vector", 4)
        marlin_cube_fixpipe(
            Output, last_row * N + cube_col, last_valid, last_mpad, BN, N, IS_BF16, 0
        )
        tile_step += 1
    return tile_step


@triton.jit
def _prefetch_next_chunk_ring(
    Q,
    S,
    Counts,
    q0_ub,
    s0_ub,
    next_task,
    E,
    sub_q,
    lanes,
    cols,
    COLS: tl.constexpr,
    GROUPS: tl.constexpr,
    WEIGHT_N: tl.constexpr,
    BN: tl.constexpr,
):
    prefetched = 0
    if next_task < E * COLS:
        next_expert = next_task // COLS
        if tl.load(Counts + next_expert) > 0:
            next_col = next_task % COLS * BN
            next_base = next_expert.to(tl.int64) * GROUPS * WEIGHT_N + next_col
            next_q = (next_base - next_col % 256) * 128 + next_col % 256 + sub_q
            tle.dsa.copy(Q + next_q + lanes, q0_ub, [16384])
            tle.dsa.copy(S + next_base + cols, s0_ub, [256])
            prefetched = 1
    return prefetched


@triton.jit
def _vector_chunk_ring_panel(
    Q,
    S,
    Counts,
    Work,
    pid,
    sub,
    E,
    GRID,
    COLS: tl.constexpr,
    K: tl.constexpr,
    WEIGHT_N: tl.constexpr,
    BN: tl.constexpr,
):
    SYNC_CHUNK: tl.constexpr = 4 if K <= 1024 else (8 if K <= 8192 else 16)
    N_CHUNKS: tl.constexpr = (K // 128) // SYNC_CHUNK
    GROUPS: tl.constexpr = K // 128
    lanes = tl.arange(0, 16384)
    cols = tl.arange(0, 256)
    q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    s0_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    s1_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    panel_stage = pid * BN * K
    sub_q = sub * 16384
    vector_iteration = 0
    prefetched_next = 0
    for vector_task in range(pid, E * COLS, GRID):
        vector_expert = vector_task // COLS
        vector_count = tl.load(Counts + vector_expert)
        if vector_count > 0:
            first_col = vector_task % COLS * BN
            base0 = vector_expert.to(tl.int64) * GROUPS * WEIGHT_N + first_col
            q_start = (base0 - first_col % 256) * 128 + first_col % 256 + sub_q
            if prefetched_next == 0:
                tle.dsa.copy(Q + q_start + lanes, q0_ub, [16384])
                tle.dsa.copy(S + base0 + cols, s0_ub, [256])
            prefetched_next = 0
            for c in range(N_CHUNKS):
                kb_base = c * SYNC_CHUNK
                for p in range(SYNC_CHUNK // 2):
                    kb0 = kb_base + p * 2
                    kb1 = kb0 + 1
                    tle.dsa.copy(
                        Q + q_start + kb1 * WEIGHT_N * 128 + lanes,
                        q1_ub,
                        [16384],
                    )
                    tle.dsa.copy(S + base0 + kb1 * WEIGHT_N + cols, s1_ub, [256])
                    if S.dtype.element_ty == tl.bfloat16:
                        y0 = decode_64x256_bf16s(
                            tle.dsa.to_tensor(q0_ub, writable=False),
                            tle.dsa.to_tensor(s0_ub, writable=False),
                        )
                    else:
                        sc0 = tle.dsa.to_tensor(s0_ub, writable=False).to(tl.float32)
                        y0 = decode_64x256(
                            tle.dsa.to_tensor(q0_ub, writable=False), sc0
                        )
                    if p == 0 and vector_iteration >= 1:
                        sync_ring_wait("cube", "vector", 4)
                    tl.store(Work + panel_stage + kb0 * 32768 + sub_q + lanes, y0)
                    kb2 = kb0 + 2
                    if kb2 < GROUPS:
                        tle.dsa.copy(
                            Q + q_start + kb2 * WEIGHT_N * 128 + lanes,
                            q0_ub,
                            [16384],
                        )
                        tle.dsa.copy(S + base0 + kb2 * WEIGHT_N + cols, s0_ub, [256])
                    else:
                        prefetched_next = _prefetch_next_chunk_ring(
                            Q,
                            S,
                            Counts,
                            q0_ub,
                            s0_ub,
                            vector_task + GRID,
                            E,
                            sub_q,
                            lanes,
                            cols,
                            COLS,
                            GROUPS,
                            WEIGHT_N,
                            BN,
                        )
                    if S.dtype.element_ty == tl.bfloat16:
                        y1 = decode_64x256_bf16s(
                            tle.dsa.to_tensor(q1_ub, writable=False),
                            tle.dsa.to_tensor(s1_ub, writable=False),
                        )
                    else:
                        sc1 = tle.dsa.to_tensor(s1_ub, writable=False).to(tl.float32)
                        y1 = decode_64x256(
                            tle.dsa.to_tensor(q1_ub, writable=False), sc1
                        )
                    tl.store(Work + panel_stage + kb1 * 32768 + sub_q + lanes, y1)
                sync_ring_set("vector", "cube", 2)
            vector_iteration += 1
    if vector_iteration >= 1:
        for _ in range(N_CHUNKS):
            sync_ring_wait("cube", "vector", 4)


@triton.jit
def _cube_raw_panel_task(
    A,
    Work_base,
    Output,
    w_base_off,
    pid,
    cube_iteration,
    cube_begin,
    cube_col,
    cube_count,
    K: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    FULL_PANEL: tl.constexpr,
    K_MAJOR: tl.constexpr,
):
    if FULL_PANEL and cube_iteration % 2 == 0:
        sync_ring_wait("vector", "cube", 2)
    elif FULL_PANEL:
        sync_ring_wait("vector", "cube", 4)
    cube_stage = (pid * STAGES + cube_iteration % STAGES) * BN * K
    raw_project_panel_all_rows(
        A,
        Work_base,
        Output,
        w_base_off + cube_stage,
        cube_begin,
        cube_col,
        cube_count,
        K,
        N,
        BN,
        not FULL_PANEL,
        K_MAJOR,
        tl.where(cube_iteration > 0, 1, 0),
        0,
    )
    if FULL_PANEL and cube_iteration % 2 != 0:
        sync_ring_set("cube", "vector", 7)
    else:
        sync_ring_set("cube", "vector", 3)


@triton.jit
def _cube_dot_chunk_ring_expert(
    A,
    panel,
    Output,
    cube_begin,
    cube_col,
    cube_count,
    pid,
    K: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    SYNC_CHUNK: tl.constexpr,
    N_CHUNKS: tl.constexpr,
):
    end = cube_begin + cube_count
    num_tiles = (cube_count + 127) // 128
    if num_tiles == 1:
        if cube_count <= 32:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin,
                cube_col,
                end,
                pid,
                K,
                N,
                32,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                True,
                True,
            )
        elif cube_count <= 64:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin,
                cube_col,
                end,
                pid,
                K,
                N,
                64,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                True,
                True,
            )
        else:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin,
                cube_col,
                end,
                pid,
                K,
                N,
                128,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                True,
                True,
            )
    else:
        # Tile 0: consume chunks as Vector decodes them; hold panel for remaining tiles.
        _chunk_ring_dot_tile(
            A,
            panel,
            Output,
            cube_begin,
            cube_col,
            end,
            pid,
            K,
            N,
            128,
            BN,
            SYNC_CHUNK,
            N_CHUNKS,
            True,
            False,
        )
        # Middle tiles 1 .. num_tiles - 2 (no Vector sync needed).
        for start in range(128, (num_tiles - 1) * 128, 128):
            compact_panel_tile(
                A,
                panel,
                Output,
                cube_begin + start,
                cube_col,
                pid,
                K,
                N,
                128,
                BN,
                False,
                RowEnd=end,
                K_MAJOR=True,
            )
        # Last tile: release each chunk immediately so Vector overlaps next panel.
        last_start = (num_tiles - 1) * 128
        last_rem = cube_count - last_start
        if last_rem <= 32:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin + last_start,
                cube_col,
                end,
                pid,
                K,
                N,
                32,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                False,
                True,
            )
        elif last_rem <= 64:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin + last_start,
                cube_col,
                end,
                pid,
                K,
                N,
                64,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                False,
                True,
            )
        else:
            _chunk_ring_dot_tile(
                A,
                panel,
                Output,
                cube_begin + last_start,
                cube_col,
                end,
                pid,
                K,
                N,
                128,
                BN,
                SYNC_CHUNK,
                N_CHUNKS,
                False,
                True,
            )


@triton.jit
def _sync_full_panel_wait(cube_iteration, FULL_PANEL: tl.constexpr):
    if FULL_PANEL:
        if cube_iteration % 2 == 0:
            sync_ring_wait("vector", "cube", 2)
        else:
            sync_ring_wait("vector", "cube", 4)


@triton.jit
def _sync_full_panel_release(cube_iteration, FULL_PANEL: tl.constexpr):
    if FULL_PANEL and cube_iteration % 2 != 0:
        sync_ring_set("cube", "vector", 7)
    else:
        sync_ring_set("cube", "vector", 3)


@triton.jit(do_not_specialize=["E", "GRID", "WEIGHT_OFFSET", "CORE_PADDING"])
def expert_panel_kernel(
    A,
    Q,
    S,
    Counts,
    Offsets,
    Work,
    Output,
    K: tl.constexpr,
    N: tl.constexpr,
    WEIGHT_N: tl.constexpr,
    E,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GRID,
    BITS: tl.constexpr,
    STAGES: tl.constexpr = 1,
    EXPERT_OUTER: tl.constexpr = False,
    GateCache=None,
    PANEL_ROWS: tl.constexpr = 0,
    PANEL_STRIDE: tl.constexpr = 0,
    WEIGHT_OFFSET=0,
    FULL_PANEL: tl.constexpr = False,
    CORE_PADDING=0,
    RAW_DECODE: tl.constexpr = False,
    RAW_CUBE: tl.constexpr = False,
    CHUNK_RING: tl.constexpr = False,
):
    # Compact experts use 32-row offsets. Each launch covers whole column
    # panels, including the separately launched tail of a wide projection.
    tl.static_assert(BM == 32 or BM == 128)
    tl.static_assert(K % 256 == 0 and N % BN == 0 and BN % 32 == 0)
    K_MAJOR: tl.constexpr = Q.dtype.element_ty == tl.int8
    pid = tl.program_id(0)
    COLS: tl.constexpr = N // BN
    Work_base = Work
    w_base_off = pid.to(tl.int64) * CORE_PADDING
    Work = Work + tl.program_id(0) * CORE_PADDING
    with tle.scope(core_mode="cube"):
        cube_iteration = 0
        if GateCache is not None:
            # A panel contains matching gate/up columns. Vector consumes one
            # projection tile while Cube writes the next into the other slot.
            projection_tile = 0
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                count = tl.load(Counts + expert)
                if count > 0:
                    begin = tl.load(Offsets + expert)
                    panel = Work + pid * BN * K
                    for start in range(0, count, 128):
                        if projection_tile >= 2:
                            tle.dsa.ascend.sync_block_wait(
                                "vector",
                                "cube",
                                6,
                                sender_pipe=al.PIPE.PIPE_MTE2,
                                receiver_pipe=al.PIPE.PIPE_FIX,
                            )
                        cache_tile = (
                            GateCache + (pid * 2 + (projection_tile & 1)) * 128 * BN
                        )
                        inputs = A + (begin + start) * K
                        if start == 0:
                            cube_tile_pair(
                                inputs,
                                panel,
                                cache_tile,
                                pid * 0,
                                0,
                                pid,
                                pid * 0,
                                K,
                                BN,
                                128,
                                BN,
                                count - start,
                                BN,
                                True,
                                K_MAJOR=K_MAJOR,
                            )
                        else:
                            cube_tile_pair(
                                inputs,
                                panel,
                                cache_tile,
                                pid * 0,
                                0,
                                pid,
                                pid * 0,
                                K,
                                BN,
                                128,
                                BN,
                                count - start,
                                BN,
                                False,
                                K_MAJOR=K_MAJOR,
                            )
                        tle.dsa.ascend.sync_block_set(
                            "cube",
                            "vector",
                            5,
                            sender_pipe=al.PIPE.PIPE_FIX,
                            receiver_pipe=al.PIPE.PIPE_MTE2,
                        )
                        projection_tile += 1
                    sync_ring_set("cube", "vector", 3)
            for _ in range(tl.minimum(projection_tile, 2)):
                tle.dsa.ascend.sync_block_wait(
                    "vector",
                    "cube",
                    6,
                    sender_pipe=al.PIPE.PIPE_MTE2,
                    receiver_pipe=al.PIPE.PIPE_FIX,
                )
        elif RAW_CUBE:
            ensure_cube_mix_mode(A, Output)
            if CHUNK_RING:
                IS_BF16: tl.constexpr = A.dtype.element_ty == tl.bfloat16
                SYNC_CHUNK: tl.constexpr = 4 if K <= 1024 else (8 if K <= 8192 else 16)
                N_CHUNKS: tl.constexpr = (K // 128) // SYNC_CHUNK
                tile_step = 0
                panel_off64 = w_base_off + pid.to(tl.int64) * BN * K
                for cube_task in range(pid, E * COLS, GRID):
                    cube_expert = cube_task // COLS
                    cube_col = cube_task % COLS * BN
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        tile_step = _cube_chunk_ring_expert(
                            A,
                            Work_base,
                            Output,
                            panel_off64,
                            cube_begin,
                            cube_col,
                            cube_count,
                            tile_step,
                            K,
                            N,
                            BN,
                            SYNC_CHUNK,
                            N_CHUNKS,
                            IS_BF16,
                        )
                if tile_step > 0:
                    marlin_cube_drain_fix(Output, IS_BF16)
            elif PANEL_ROWS:
                for task in range(pid, E * COLS, GRID):
                    expert = task // COLS
                    count = tl.load(Counts + expert)
                    if count > 0:
                        row = tl.load(Offsets + expert)
                        col = task % COLS * BN
                        raw_project_panel_all_rows(
                            A,
                            Work_base,
                            Output,
                            w_base_off + pid * K * BN,
                            row,
                            col,
                            count,
                            K,
                            PANEL_STRIDE,
                            BN,
                            True,
                            K_MAJOR,
                            tl.where(cube_iteration > 0, 1, 0),
                            0,
                        )
                        sync_ring_set("cube", "vector", 3)
                        cube_iteration += 1
            elif EXPERT_OUTER:
                for cube_expert in range(pid, E, GRID):
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        for col_idx in range(COLS):
                            cube_col = col_idx * BN
                            cube_stage = (
                                (pid * STAGES + cube_iteration % STAGES) * BN * K
                            )
                            raw_project_panel_all_rows(
                                A,
                                Work_base,
                                Output,
                                w_base_off + cube_stage,
                                cube_begin,
                                cube_col,
                                cube_count,
                                K,
                                N,
                                BN,
                                True,
                                K_MAJOR,
                                tl.where(cube_iteration > 0, 1, 0),
                                0,
                            )
                            sync_ring_set("cube", "vector", 3)
                            cube_iteration += 1
            else:
                for cube_task in range(pid, E * COLS, GRID):
                    cube_expert = cube_task // COLS
                    cube_col = cube_task % COLS * BN
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        _cube_raw_panel_task(
                            A,
                            Work_base,
                            Output,
                            w_base_off,
                            pid,
                            cube_iteration,
                            cube_begin,
                            cube_col,
                            cube_count,
                            K,
                            N,
                            BN,
                            STAGES,
                            FULL_PANEL,
                            K_MAJOR,
                        )
                        cube_iteration += 1
            if not CHUNK_RING and cube_iteration > 0:
                marlin_cube_drain_fix(Output, A.dtype.element_ty == tl.bfloat16)
        elif CHUNK_RING:
            SYNC_CHUNK: tl.constexpr = 4 if K <= 1024 else (8 if K <= 8192 else 16)
            N_CHUNKS: tl.constexpr = (K // 128) // SYNC_CHUNK
            panel = Work + pid * BN * K
            for cube_task in range(pid, E * COLS, GRID):
                cube_expert = cube_task // COLS
                cube_col = cube_task % COLS * BN
                cube_count = tl.load(Counts + cube_expert)
                if cube_count > 0:
                    cube_begin = tl.load(Offsets + cube_expert)
                    _cube_dot_chunk_ring_expert(
                        A,
                        panel,
                        Output,
                        cube_begin,
                        cube_col,
                        cube_count,
                        pid,
                        K,
                        N,
                        BN,
                        SYNC_CHUNK,
                        N_CHUNKS,
                    )
        elif PANEL_ROWS:
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                count = tl.load(Counts + expert)
                if count > 0:
                    row = tl.load(Offsets + expert)
                    col = task % COLS * BN
                    panel = Work + pid * K * BN
                    end = row + count
                    compact_panel_tile(
                        A,
                        panel,
                        Output,
                        row,
                        col,
                        pid,
                        K,
                        PANEL_STRIDE,
                        PANEL_ROWS,
                        BN,
                        True,
                        RowEnd=end,
                        K_MAJOR=K_MAJOR,
                    )
                    for start in range(PANEL_ROWS, count, 64):
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row + start,
                            col,
                            pid,
                            K,
                            PANEL_STRIDE,
                            64,
                            BN,
                            RowEnd=end,
                            K_MAJOR=K_MAJOR,
                        )
                    sync_ring_set("cube", "vector", 3)
        elif K == 256 and BN == 256:
            if EXPERT_OUTER:
                for cube_expert in range(pid, E, GRID):
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        for col_idx in range(COLS):
                            cube_col = col_idx * 256
                            cube_stage = (pid * STAGES + cube_iteration % STAGES) * (
                                256 * 256
                            )
                            resident_down_panel(
                                A,
                                Work + cube_stage,
                                Output,
                                cube_begin,
                                cube_col,
                                cube_count,
                                pid,
                                N,
                                FIRST=True,
                                K_MAJOR=K_MAJOR,
                            )
                            sync_ring_set("cube", "vector", 3)
                            cube_iteration += 1
            else:
                for cube_task in range(pid, E * COLS, GRID):
                    cube_expert = cube_task // COLS
                    cube_col = cube_task % COLS * 256
                    cube_count = tl.load(Counts + cube_expert)
                    if cube_count > 0:
                        cube_begin = tl.load(Offsets + cube_expert)
                        _sync_full_panel_wait(cube_iteration, FULL_PANEL)
                        cube_stage = (pid * STAGES + cube_iteration % STAGES) * (
                            256 * 256
                        )
                        resident_down_panel(
                            A,
                            Work + cube_stage,
                            Output,
                            cube_begin,
                            cube_col,
                            cube_count,
                            pid,
                            N,
                            FIRST=not FULL_PANEL,
                            K_MAJOR=K_MAJOR,
                        )
                        _sync_full_panel_release(cube_iteration, FULL_PANEL)
                        cube_iteration += 1
        elif BM == 32:
            # Consume only this expert's 32-row-aligned range.
            FIRST_STREAM: tl.constexpr = not FULL_PANEL
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                col = task % COLS * BN
                count = tl.load(Counts + expert)
                if count > 0:
                    row = tl.load(Offsets + expert)
                    remaining = tl.cdiv(count, 32) * 32
                    _sync_full_panel_wait(cube_iteration, FULL_PANEL)
                    panel = Work + (pid * STAGES + cube_iteration % STAGES) * BN * K
                    if remaining >= 128:
                        first_rows = 128
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            128,
                            BN,
                            FIRST_STREAM,
                            K_MAJOR=K_MAJOR,
                        )
                    elif remaining >= 64:
                        first_rows = 64
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            64,
                            BN,
                            FIRST_STREAM,
                            K_MAJOR=K_MAJOR,
                        )
                    else:
                        first_rows = 32
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            32,
                            BN,
                            FIRST_STREAM,
                            K_MAJOR=K_MAJOR,
                        )
                    row += first_rows
                    remaining -= first_rows
                    while remaining >= 128:
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            128,
                            BN,
                            K_MAJOR=K_MAJOR,
                        )
                        row += 128
                        remaining -= 128
                    if remaining >= 64:
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            64,
                            BN,
                            K_MAJOR=K_MAJOR,
                        )
                        row += 64
                        remaining -= 64
                    if remaining:
                        compact_panel_tile(
                            A,
                            panel,
                            Output,
                            row,
                            col,
                            pid,
                            K,
                            N,
                            32,
                            BN,
                            K_MAJOR=K_MAJOR,
                        )
                    _sync_full_panel_release(cube_iteration, FULL_PANEL)
                    cube_iteration += 1
        elif EXPERT_OUTER:
            for cube_expert in range(pid, E, GRID):
                cube_count = tl.load(Counts + cube_expert)
                if cube_count > 0:
                    cube_begin = tl.load(Offsets + cube_expert)
                    for col_idx in range(COLS):
                        cube_col = col_idx * BN
                        cube_stage = (pid * STAGES + cube_iteration % STAGES) * BN * K
                        project_panel_rows(
                            A,
                            Work + cube_stage,
                            Output,
                            cube_begin,
                            cube_col,
                            pid,
                            cube_count,
                            K,
                            N,
                            BM,
                            BN,
                            True,
                            False,
                            K_MAJOR=K_MAJOR,
                        )
                        sync_ring_set("cube", "vector", 3)
                        cube_iteration += 1
        else:
            for cube_task in range(pid, E * COLS, GRID):
                cube_expert = cube_task // COLS
                cube_col = cube_task % COLS * BN
                cube_count = tl.load(Counts + cube_expert)
                if cube_count > 0:
                    cube_begin = tl.load(Offsets + cube_expert)
                    if FULL_PANEL and cube_iteration % 2 == 0:
                        sync_ring_wait("vector", "cube", 2)
                    elif FULL_PANEL:
                        sync_ring_wait("vector", "cube", 4)
                    cube_stage = (pid * STAGES + cube_iteration % STAGES) * BN * K
                    project_panel_rows(
                        A,
                        Work + cube_stage,
                        Output,
                        cube_begin,
                        cube_col,
                        pid,
                        cube_count,
                        K,
                        N,
                        BM,
                        BN,
                        not FULL_PANEL,
                        True,
                        K_MAJOR=K_MAJOR,
                    )
                    if FULL_PANEL and cube_iteration % 2 != 0:
                        sync_ring_set("cube", "vector", 7)
                    else:
                        sync_ring_set("cube", "vector", 3)
                    cube_iteration += 1
    with tle.scope(core_mode="vector"):
        Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
        S = streaming_weight_pointer(S, WEIGHT_OFFSET)
        sub = tle.dsa.ascend.sub_vec_id()
        VBN: tl.constexpr = BN // 2
        vector_iteration = 0
        if CHUNK_RING:
            _vector_chunk_ring_panel(
                Q, S, Counts, Work, pid, sub, E, GRID, COLS, K, WEIGHT_N, BN
            )
        elif EXPERT_OUTER:
            for vector_expert in range(pid, E, GRID):
                vector_count = tl.load(Counts + vector_expert)
                if vector_count > 0:
                    for col_idx in range(COLS):
                        vector_col = col_idx * BN + sub * VBN
                        decode_expert_panel(
                            Q,
                            S,
                            Work,
                            vector_expert,
                            vector_col,
                            pid,
                            sub,
                            vector_iteration,
                            WEIGHT_N,
                            K,
                            BN,
                            STAGES,
                            False,
                            BITS,
                            RAW_DECODE=RAW_DECODE,
                        )
                        vector_iteration += 1
        else:
            projection_tile = 0
            for vector_task in range(pid, E * COLS, GRID):
                vector_expert = vector_task // COLS
                if GateCache is not None:
                    vector_col = vector_task % COLS * VBN + sub * (N // 2)
                else:
                    vector_col = vector_task % COLS * BN + sub * VBN
                vector_count = tl.load(Counts + vector_expert)
                if vector_count > 0:
                    decode_expert_panel(
                        Q,
                        S,
                        Work,
                        vector_expert,
                        vector_col,
                        pid,
                        sub,
                        vector_iteration,
                        WEIGHT_N,
                        K,
                        BN,
                        STAGES,
                        FULL_PANEL,
                        BITS,
                        GATE_STRIDE=N // 2 if GateCache is not None else 0,
                        RAW_DECODE=RAW_DECODE,
                    )
                    vector_iteration += 1
                    if GateCache is not None:
                        ns = tl.arange(0, triton.next_power_of_2(VBN))
                        begin = tl.load(Offsets + vector_expert)
                        col = vector_task % COLS * VBN
                        rows = sub * 64 + tl.arange(0, 64)
                        tile_offsets = rows[:, None] * BN + ns[None, :]
                        for start in range(0, vector_count, 128):
                            tle.dsa.ascend.sync_block_wait(
                                "cube",
                                "vector",
                                5,
                                sender_pipe=al.PIPE.PIPE_FIX,
                                receiver_pipe=al.PIPE.PIPE_MTE2,
                            )
                            cache_tile = (
                                GateCache + (pid * 2 + (projection_tile & 1)) * 128 * BN
                            )
                            gate = tl.load(cache_tile + tile_offsets).to(tl.float32)
                            up = tl.load(cache_tile + tile_offsets + VBN).to(tl.float32)
                            activated = silu_mul(gate, up)
                            tle.dsa.ascend.sync_block_set(
                                "vector",
                                "cube",
                                6,
                                sender_pipe=al.PIPE.PIPE_MTE2,
                                receiver_pipe=al.PIPE.PIPE_FIX,
                            )
                            tl.store(
                                Output
                                + (begin + start + rows[:, None]) * (N // 2)
                                + col
                                + ns[None, :],
                                activated.to(Output.dtype.element_ty),
                                start + rows[:, None] < vector_count,
                            )
                            projection_tile += 1
        if not CHUNK_RING:
            if FULL_PANEL:
                for turn in range(
                    tl.maximum(vector_iteration - STAGES, 0), vector_iteration
                ):
                    if turn % 2 == 0:
                        sync_ring_wait("cube", "vector", 3)
                    else:
                        sync_ring_wait("cube", "vector", 7)
            else:
                drain_weight_ring(vector_iteration, STAGES)


@triton.jit(do_not_specialize=["E", "GRID", "WEIGHT_OFFSET", "CORE_PADDING"])
def stream_panel_kernel(
    A,
    Q,
    S,
    Counts,
    Offsets,
    Work,
    Output,
    K: tl.constexpr,
    N: tl.constexpr,
    WEIGHT_N: tl.constexpr,
    E,
    GRID,
    WEIGHT_OFFSET=0,
    CORE_PADDING=0,
    RAW_CUBE: tl.constexpr = False,
):
    # Compact-row streaming K128 4-stage ring (5 MiB total across 20 cores).
    # Avoids 40-140 MiB full-panel L2 thrashing when experts hold ~1 M128 tile.
    tl.static_assert(K % 256 == 0 and N % 256 == 0)
    pid = tl.program_id(0)
    COLS: tl.constexpr = N // 256
    Work_base = Work
    w_base_off = pid.to(tl.int64) * CORE_PADDING
    Work = Work + pid * CORE_PADDING
    with tle.scope(core_mode="cube"):
        iteration = 0
        if RAW_CUBE:
            ensure_cube_mix_mode(A, Output)
            IS_BF16: tl.constexpr = A.dtype.element_ty == tl.bfloat16
            K_SLABS: tl.constexpr = K // 128
            tile_step = 0
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                count = tl.load(Counts + expert)
                if count > 0:
                    begin = tl.load(Offsets + expert)
                    col = task % COLS * 256
                    for start in range(0, count, 128):
                        valid_m = tl.minimum(count - start, 128)
                        m_pad = ((valid_m + 15) // 16) * 16
                        row64 = (begin + start).to(tl.int64)
                        wait_prev = tl.where(tile_step > 0, 1, 0)
                        for kb in range(K_SLABS):
                            sync_ring_wait("vector", "cube", 2)
                            stage_off = w_base_off + (
                                pid.to(tl.int64) * 4 + (iteration & 3)
                            ) * (256 * 128)
                            marlin_cube_stream_k128(
                                A,
                                Work_base,
                                row64 * K + kb * 128,
                                stage_off,
                                valid_m,
                                m_pad,
                                K,
                                256,
                                0,
                                kb,
                                K_SLABS,
                                IS_BF16,
                                wait_prev,
                            )
                            sync_ring_set("cube", "vector", 3)
                            iteration += 1
                        marlin_cube_fixpipe(
                            Output,
                            row64 * N + col,
                            valid_m,
                            m_pad,
                            256,
                            N,
                            IS_BF16,
                            0,
                        )
                        tile_step += 1
            if tile_step > 0:
                marlin_cube_drain_fix(Output, IS_BF16)
        else:
            for task in range(pid, E * COLS, GRID):
                expert = task // COLS
                count = tl.load(Counts + expert)
                if count > 0:
                    begin = tl.load(Offsets + expert)
                    col = task % COLS * 256
                    end = begin + count
                    for start in range(0, count, 128):
                        remaining = count - start
                        if remaining <= 32:
                            iteration = cube_tile_pair(
                                A,
                                Work,
                                Output,
                                begin + start,
                                col,
                                pid,
                                iteration,
                                K,
                                N,
                                32,
                                256,
                                RowEnd=end,
                                USE_BLOCK_PTR=True,
                                K_MAJOR=True,
                            )
                        elif remaining <= 64:
                            iteration = cube_tile_pair(
                                A,
                                Work,
                                Output,
                                begin + start,
                                col,
                                pid,
                                iteration,
                                K,
                                N,
                                64,
                                256,
                                RowEnd=end,
                                USE_BLOCK_PTR=True,
                                K_MAJOR=True,
                            )
                        else:
                            iteration = cube_tile_pair(
                                A,
                                Work,
                                Output,
                                begin + start,
                                col,
                                pid,
                                iteration,
                                K,
                                N,
                                128,
                                256,
                                RowEnd=end,
                                USE_BLOCK_PTR=True,
                                K_MAJOR=True,
                            )
    with tle.scope(core_mode="vector"):
        Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
        S = streaming_weight_pointer(S, WEIGHT_OFFSET)
        sub = tle.dsa.ascend.sub_vec_id()
        iteration = 0
        for task in range(pid, E * COLS, GRID):
            expert = task // COLS
            count = tl.load(Counts + expert)
            if count > 0:
                col = task % COLS * 256
                for _ in range(0, count, 128):
                    iteration = dequantize_k_stages(
                        Q,
                        S,
                        Work,
                        expert,
                        col,
                        pid,
                        sub,
                        iteration,
                        WEIGHT_N,
                        K,
                        256,
                        8,
                        K_MAJOR=True,
                    )
        drain_weight_ring(iteration, 4)
