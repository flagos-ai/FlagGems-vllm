# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ring-buffered Cube/Vector GEMM helpers for Ascend Marlin MoE."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_weights import (
    cvt_bf16_to_f32_256,
    decode_64x256,
    decode_64x256_bf16s,
    load_weight_tile,
    prefetch_weight_groups,
    sync_ring_set,
    sync_ring_wait,
    tle,
)

# Stagger wide FP16 workspaces by one 4 KiB page per Cube/Vector pair.
CORE_WORKSPACE_PADDING = 2048  # FP16 elements


@triton.jit
def silu_mul(gate, up):
    return tl.sigmoid(gate) * gate * up


@triton.jit
def streaming_weight_pointer(Q, OFFSET):
    # The alias reads the same packed bytes without displacing the decoded tiles in L2.
    return (Q.to(tl.uint64) + (tl.full((), 0, tl.uint64) + OFFSET)).to(Q.dtype)


@triton.jit
def load_a_tile(
    A,
    row,
    k_offset,
    K: tl.constexpr,
    BM: tl.constexpr,
    RowEnd=None,
    USE_BLOCK_PTR: tl.constexpr = False,
    RESIDENT: tl.constexpr = False,
):
    if RESIDENT:
        a = tle.dsa.extract_slice(A, [row, k_offset], [BM, 128], [1, 1])
    elif USE_BLOCK_PTR and RowEnd is not None:
        ptr = tl.make_block_ptr(
            A + row * K, (RowEnd - row, K), (K, 1), (0, k_offset), (BM, 128), (1, 0)
        )
        a = tl.load(ptr, boundary_check=(0,), padding_option="zero")
    elif USE_BLOCK_PTR:
        a = tl.load(
            tl.make_block_ptr(
                A + row * K, (BM, K), (K, 1), (0, k_offset), (BM, 128), (1, 0)
            )
        )
    else:
        mi = tl.arange(0, BM)
        ki = tl.arange(0, 128)
        ptr = A + (row + mi[:, None]) * K + k_offset + ki[None, :]
        if RowEnd is None:
            a = tl.load(ptr)
        else:
            a = tl.load(ptr, (row + mi[:, None]) < RowEnd, other=0)
    return a


@triton.jit
def load_cube_weight_stage(
    Work,
    pid,
    iteration,
    BN: tl.constexpr,
    PANEL_N: tl.constexpr = 0,
    STREAM_FIRST: tl.constexpr = False,
    STAGE_N: tl.constexpr = 0,
    K_MAJOR: tl.constexpr = False,
):
    ni = tl.arange(0, triton.next_power_of_2(BN))
    ki = tl.arange(0, 128)
    if K_MAJOR and not PANEL_N:
        tl.static_assert((BN == 512 or BN == 256) and PANEL_N == 0 and STAGE_N == 0)
        sync_ring_wait("vector", "cube", 2)
        stage = Work + (pid * 4 + (iteration & 3)) * 128 * BN
        b = tl.load(stage + ki[:, None] * BN + ni[None, :])
        sync_ring_set("cube", "vector", 3)
    elif PANEL_N:
        if STREAM_FIRST:
            sync_ring_wait("vector", "cube", 2)
        if K_MAJOR:
            tl.static_assert(BN == PANEL_N and BN == 256)
            b = tl.load(
                Work + iteration * PANEL_N * 128 + ki[:, None] * PANEL_N + ni[None, :]
            )
        elif BN & (BN - 1):
            ptr = tl.make_block_ptr(
                Work + iteration * PANEL_N * 128,
                (BN, 128),
                (128, 1),
                (0, 0),
                (BN, 128),
                (1, 0),
            )
            b = tl.trans(tl.load(ptr))
        else:
            b = tl.load(
                Work + iteration * PANEL_N * 128 + ni[None, :] * 128 + ki[:, None]
            )
        if STREAM_FIRST:
            sync_ring_set("cube", "vector", 4)
    else:
        EFF_STAGE_N: tl.constexpr = STAGE_N if STAGE_N > 0 else BN
        STAGES: tl.constexpr = (
            2
            if STAGE_N > 0
            else (4 if Work.dtype.element_ty == tl.float16 and BN == 512 else 2)
        )
        tl.static_assert((STAGES & (STAGES - 1)) == 0)
        sync_ring_wait("vector", "cube", 2)
        b = tl.load(
            Work
            + (pid * STAGES + (iteration & (STAGES - 1))) * EFF_STAGE_N * 128
            + ni[None, :] * 128
            + ki[:, None]
        )
        sync_ring_set("cube", "vector", 3)
    return b


@triton.jit
def dot_weight_pairs(
    a_all,
    Work,
    pid,
    iteration,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PANEL_N: tl.constexpr = 0,
    STREAM_FIRST: tl.constexpr = False,
    acc=None,
    row=None,
    RowEnd=None,
    USE_BLOCK_PTR: tl.constexpr = False,
    STAGE_N: tl.constexpr = 0,
    K_MAJOR: tl.constexpr = False,
):
    RESIDENT: tl.constexpr = row is None
    if RESIDENT:
        row = pid * 0
    if acc is None:
        acc = tl.full((BM, BN), 0, tl.float32)
    for pair in range(K // 256):
        # Fetch both K128 operands before the dependent pair of matrix multiplies.
        left = ()
        right = ()
        for half in tl.static_range(2):
            left += (
                load_a_tile(
                    a_all,
                    row,
                    pair * 256 + half * 128,
                    K,
                    BM,
                    RowEnd,
                    USE_BLOCK_PTR,
                    RESIDENT,
                ),
            )
            right += (
                load_cube_weight_stage(
                    Work,
                    pid,
                    iteration + half,
                    BN,
                    PANEL_N,
                    STREAM_FIRST,
                    STAGE_N,
                    K_MAJOR,
                ),
            )
        for half in tl.static_range(2):
            if (PANEL_N or K_MAJOR) and BM >= 96:
                # Only mark A: annotating the transposed B result keeps a dead
                # vtranspose alive on CANN 9.2+, causing CVPipelining to split
                # the Cube K-loop and drop explicit sync_block barriers.
                al.compile_hint(left[half], "dot_pad_only_k")
            acc = tl.dot(left[half], right[half], acc)
        iteration += 2
    if K % 256:
        a0 = load_a_tile(a_all, row, K - 128, K, BM, RowEnd, USE_BLOCK_PTR, RESIDENT)
        b0 = load_cube_weight_stage(
            Work, pid, iteration, BN, PANEL_N, STREAM_FIRST, STAGE_N, K_MAJOR
        )
        if (PANEL_N or K_MAJOR) and BM >= 96:
            al.compile_hint(a0, "dot_pad_only_k")
        acc = tl.dot(a0, b0, acc)
        iteration += 1
    return acc, iteration


@triton.jit
def dot_weight_pairs_contig512(
    a_all,
    Work,
    pid,
    iteration,
    K: tl.constexpr,
    BM: tl.constexpr,
    row=None,
    RowEnd=None,
    USE_BLOCK_PTR: tl.constexpr = False,
    acc_l=None,
    acc_r=None,
):
    RESIDENT: tl.constexpr = row is None
    if RESIDENT:
        row = pid * 0
    ki = tl.arange(0, 128)
    ni256 = tl.arange(0, 256)
    if acc_l is None:
        acc_l = tl.full((BM, 256), 0, tl.float32)
    if acc_r is None:
        acc_r = tl.full((BM, 256), 0, tl.float32)
    for pair in range(K // 256):
        a0 = load_a_tile(
            a_all, row, pair * 256, K, BM, RowEnd, USE_BLOCK_PTR, RESIDENT
        )
        sync_ring_wait("vector", "cube", 2)
        s0 = Work + (pid * 4 + (iteration & 3)) * 128 * 512
        b0_l = tl.load(s0 + ki[:, None] * 256 + ni256[None, :])
        b0_r = tl.load(s0 + 32768 + ki[:, None] * 256 + ni256[None, :])
        sync_ring_set("cube", "vector", 3)

        a1 = load_a_tile(
            a_all, row, pair * 256 + 128, K, BM, RowEnd, USE_BLOCK_PTR, RESIDENT
        )
        sync_ring_wait("vector", "cube", 2)
        s1 = Work + (pid * 4 + ((iteration + 1) & 3)) * 128 * 512
        b1_l = tl.load(s1 + ki[:, None] * 256 + ni256[None, :])
        b1_r = tl.load(s1 + 32768 + ki[:, None] * 256 + ni256[None, :])
        sync_ring_set("cube", "vector", 3)

        acc_l = tl.dot(a0, b0_l, acc_l)
        acc_r = tl.dot(a0, b0_r, acc_r)
        acc_l = tl.dot(a1, b1_l, acc_l)
        acc_r = tl.dot(a1, b1_r, acc_r)
        iteration += 2
    if K % 256:
        a0 = load_a_tile(a_all, row, K - 128, K, BM, RowEnd, USE_BLOCK_PTR, RESIDENT)
        sync_ring_wait("vector", "cube", 2)
        s0 = Work + (pid * 4 + (iteration & 3)) * 128 * 512
        b0_l = tl.load(s0 + ki[:, None] * 256 + ni256[None, :])
        b0_r = tl.load(s0 + 32768 + ki[:, None] * 256 + ni256[None, :])
        sync_ring_set("cube", "vector", 3)
        acc_l = tl.dot(a0, b0_l, acc_l)
        acc_r = tl.dot(a0, b0_r, acc_r)
        iteration += 1
    return acc_l, acc_r, iteration


@triton.jit
def cube_tile(
    A,
    Work,
    Output,
    row,
    col,
    pid,
    iteration,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    RowEnd=None,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    mi = tl.arange(0, BM)
    if K_MAJOR and BN == 512 and CONTIG_BN512:
        ki = tl.arange(0, 128)
        ni256 = tl.arange(0, 256)
        acc_l = tl.full((BM, 256), 0, tl.float32)
        acc_r = tl.full((BM, 256), 0, tl.float32)
        for kb in range(K // 128):
            a = load_a_tile(A, row, kb * 128, K, BM, RowEnd)
            sync_ring_wait("vector", "cube", 2)
            stage = Work + (pid * 4 + (iteration & 3)) * 128 * 512
            b_l = tl.load(stage + ki[:, None] * 256 + ni256[None, :])
            b_r = tl.load(stage + 32768 + ki[:, None] * 256 + ni256[None, :])
            sync_ring_set("cube", "vector", 3)
            acc_l = tl.dot(a, b_l, acc_l)
            acc_r = tl.dot(a, b_r, acc_r)
            iteration += 1
        tl.store(
            Output + (row + mi[:, None]) * N + col + ni256[None, :],
            acc_l.to(Output.dtype.element_ty),
        )
        tl.store(
            Output + (row + mi[:, None]) * N + col + 256 + ni256[None, :],
            acc_r.to(Output.dtype.element_ty),
        )
        return iteration
    ni = tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for kb in range(K // 128):
        a = load_a_tile(A, row, kb * 128, K, BM, RowEnd)
        b = load_cube_weight_stage(Work, pid, iteration, BN, K_MAJOR=K_MAJOR)
        acc = tl.dot(a, b, acc)
        iteration += 1
    tl.store(
        Output + (row + mi[:, None]) * N + col + ni[None, :],
        acc.to(Output.dtype.element_ty),
    )
    return iteration


@triton.jit
def cube_tile_pair(
    A,
    Work,
    Output,
    row,
    col,
    pid,
    iteration,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    RowEnd=None,
    PANEL_N: tl.constexpr = 0,
    STREAM_FIRST: tl.constexpr = False,
    STAGE_N: tl.constexpr = 0,
    USE_BLOCK_PTR: tl.constexpr = False,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    mi = tl.arange(0, triton.next_power_of_2(BM))
    if K_MAJOR and BN == 512 and CONTIG_BN512 and not PANEL_N and not STAGE_N:
        acc_l, acc_r, iteration = dot_weight_pairs_contig512(
            A,
            Work,
            pid,
            iteration,
            K,
            BM,
            row=row,
            RowEnd=RowEnd,
            USE_BLOCK_PTR=USE_BLOCK_PTR,
        )
        ni256 = tl.arange(0, 256)
        if USE_BLOCK_PTR and RowEnd is not None:
            cp_l = tl.make_block_ptr(
                Output + row * N + col,
                (RowEnd - row, 256),
                (N, 1),
                (0, 0),
                (BM, 256),
                (1, 0),
            )
            cp_r = tl.make_block_ptr(
                Output + row * N + col + 256,
                (RowEnd - row, 256),
                (N, 1),
                (0, 0),
                (BM, 256),
                (1, 0),
            )
            tl.store(cp_l, acc_l.to(Output.dtype.element_ty), boundary_check=(0,))
            tl.store(cp_r, acc_r.to(Output.dtype.element_ty), boundary_check=(0,))
        elif USE_BLOCK_PTR:
            cp_l = tl.make_block_ptr(
                Output + row * N + col, (BM, 256), (N, 1), (0, 0), (BM, 256), (1, 0)
            )
            cp_r = tl.make_block_ptr(
                Output + row * N + col + 256,
                (BM, 256),
                (N, 1),
                (0, 0),
                (BM, 256),
                (1, 0),
            )
            tl.store(cp_l, acc_l.to(Output.dtype.element_ty))
            tl.store(cp_r, acc_r.to(Output.dtype.element_ty))
        else:
            tl.store(
                Output + (row + mi[:, None]) * N + col + ni256[None, :],
                acc_l.to(Output.dtype.element_ty),
            )
            tl.store(
                Output + (row + mi[:, None]) * N + col + 256 + ni256[None, :],
                acc_r.to(Output.dtype.element_ty),
            )
        return iteration
    ni = tl.arange(0, triton.next_power_of_2(BN))
    RESIDENT: tl.constexpr = (
        not USE_BLOCK_PTR
        and K == 4096
        and (
            (BN == 512 and (BM == 32 or (BM == 16 and RowEnd is not None)))
            or (PANEL_N > 0 and BN == 256 and (BM == 16 or BM == 32))
        )
        and (A.dtype.element_ty == tl.float16)
    )
    if RESIDENT:
        all_k = tl.arange(0, K)
        if RowEnd is None:
            a_all = tl.load(A + (row + mi[:, None]) * K + all_k[None, :])
        else:
            a_all = tl.load(
                A + (row + mi[:, None]) * K + all_k[None, :],
                row + mi[:, None] < RowEnd,
                other=0,
            )
        acc, iteration = dot_weight_pairs(
            a_all, Work, pid, iteration, K, BM, BN, PANEL_N, STREAM_FIRST
        )
    elif (
        A.dtype.element_ty == tl.float16
        and BM == 64
        and BN == 512
        and not PANEL_N
        and not STAGE_N
        and K % 1024 == 0
        and N % 1024 == 0
    ):
        acc = tl.full((BM, BN), 0, tl.float32)
        for slab in range(K // 1024):
            kk = slab * 1024 + tl.arange(0, 1024)
            ptr = A + (row + mi[:, None]) * K + kk[None, :]
            if RowEnd is None:
                a_slab = tl.load(ptr)
            else:
                a_slab = tl.load(ptr, row + mi[:, None] < RowEnd, other=0)
            acc, iteration = dot_weight_pairs(
                a_slab, Work, pid, iteration, 1024, BM, BN, acc=acc
            )
    else:
        acc, iteration = dot_weight_pairs(
            A,
            Work,
            pid,
            iteration,
            K,
            BM,
            BN,
            PANEL_N,
            STREAM_FIRST,
            row=row,
            RowEnd=RowEnd,
            USE_BLOCK_PTR=USE_BLOCK_PTR,
            STAGE_N=STAGE_N,
            K_MAJOR=K_MAJOR,
        )
    if USE_BLOCK_PTR and RowEnd is not None:
        cp = tl.make_block_ptr(
            Output + row * N + col, (RowEnd - row, BN), (N, 1), (0, 0), (BM, BN), (1, 0)
        )
        tl.store(cp, acc.to(Output.dtype.element_ty), boundary_check=(0,))
    elif USE_BLOCK_PTR:
        cp = tl.make_block_ptr(
            Output + row * N + col, (BM, BN), (N, 1), (0, 0), (BM, BN), (1, 0)
        )
        tl.store(cp, acc.to(Output.dtype.element_ty))
    else:
        tl.store(
            Output + (row + mi[:, None]) * N + col + ni[None, :],
            acc.to(Output.dtype.element_ty),
        )
    return iteration


@triton.jit
def direct_cube_tile_pair(
    A,
    Routes,
    Counts,
    Offsets,
    Work,
    Output,
    expert,
    row,
    col,
    pid,
    iteration,
    K: tl.constexpr,
    N: tl.constexpr,
    TopK,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    mi = tl.arange(0, BM)
    begin = tl.load(Offsets + expert)
    count = tl.load(Counts + expert)
    SLAB_K: tl.constexpr = (
        2048
        if (BM >= 32 and K == 4096)
        else (K & -K if (K & (K - 1)) != 0 else K)
    )
    if K_MAJOR and BN == 512 and CONTIG_BN512:
        acc_l = tl.full((BM, 256), 0, tl.float32)
        acc_r = tl.full((BM, 256), 0, tl.float32)
        a_buffer = tle.dsa.alloc((BM, SLAB_K), A.dtype.element_ty, tle.dsa.ascend.L1)
        for slab in range(K // SLAB_K):
            for local_row in tl.static_range(BM):
                route_row = row + local_row - begin
                if route_row < count:
                    token = tl.load(Routes + row + local_row) // TopK
                    source = tl.make_block_ptr(
                        A + token * K + slab * SLAB_K,
                        (1, SLAB_K),
                        (SLAB_K, 1),
                        (0, 0),
                        (1, SLAB_K),
                        (1, 0),
                    )
                    destination = tle.dsa.subview(
                        a_buffer, [local_row, 0], [1, SLAB_K], [1, 1]
                    )
                    tle.dsa.copy(source, destination, [1, SLAB_K])
            a_slab = tle.dsa.to_tensor(a_buffer, writable=False)
            acc_l, acc_r, iteration = dot_weight_pairs_contig512(
                a_slab, Work, pid, iteration, SLAB_K, BM, acc_l=acc_l, acc_r=acc_r
            )
        ni256 = tl.arange(0, 256)
        tl.store(
            Output + (row + mi[:, None]) * N + col + ni256[None, :],
            acc_l.to(Output.dtype.element_ty),
        )
        tl.store(
            Output + (row + mi[:, None]) * N + col + 256 + ni256[None, :],
            acc_r.to(Output.dtype.element_ty),
        )
        return iteration
    ni = tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for slab in tl.static_range(K // SLAB_K):
        a_buffer = tle.dsa.alloc((BM, SLAB_K), A.dtype.element_ty, tle.dsa.ascend.L1)
        for local_row in tl.static_range(BM):
            route_row = row + local_row - begin
            if route_row < count:
                token = tl.load(Routes + row + local_row) // TopK
                source = tl.make_block_ptr(
                    A + token * K + slab * SLAB_K,
                    (1, SLAB_K),
                    (SLAB_K, 1),
                    (0, 0),
                    (1, SLAB_K),
                    (1, 0),
                )
                destination = tle.dsa.subview(
                    a_buffer, [local_row, 0], [1, SLAB_K], [1, 1]
                )
                tle.dsa.copy(source, destination, [1, SLAB_K])
        a_slab = tle.dsa.to_tensor(a_buffer, writable=False)
        acc, iteration = dot_weight_pairs(
            a_slab, Work, pid, iteration, SLAB_K, BM, BN, acc=acc, K_MAJOR=K_MAJOR
        )
    tl.store(
        Output + (row + mi[:, None]) * N + col + ni[None, :],
        acc.to(Output.dtype.element_ty),
    )
    return iteration


@triton.jit
def direct_cube_gemm(
    A,
    Routes,
    Counts,
    Offsets,
    Work,
    Experts,
    Output,
    PID,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TASKS,
    GRID,
    TopK,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    iteration = 0
    for task in range(PID, TASKS, GRID):
        tile_id = task // (N // BN)
        col = task % (N // BN) * BN
        expert = tl.load(Experts + tile_id)
        if expert >= 0:
            iteration = direct_cube_tile_pair(
                A,
                Routes,
                Counts,
                Offsets,
                Work,
                Output,
                expert,
                tile_id * BM,
                col,
                PID,
                iteration,
                K,
                N,
                TopK,
                BM,
                BN,
                K_MAJOR,
                CONTIG_BN512,
            )


@triton.jit
def tail_task_info(Experts, Counts, Offsets, task, N: tl.constexpr):
    tile = task // (N // 128)
    panel = task % (N // 128)
    expert = tl.load(Experts + tile)
    active = expert >= 0
    paired = False
    remaining = 0
    if active:
        begin = tl.load(Offsets + expert)
        local_tile = tile - begin // 128
        active = local_tile % 2 == 0
        if active:
            remaining = tl.load(Counts + expert) - local_tile * 128
            paired = remaining > 128
    return active, paired, expert, tile, panel, remaining


@triton.jit
def cube_adaptive_gemm(
    A,
    Work,
    Experts,
    Output,
    Counts,
    Offsets,
    PID,
    N: tl.constexpr,
    K: tl.constexpr,
    TASKS,
    GRID,
):
    iteration = 0
    for task in range(PID, TASKS, GRID):
        active, paired, expert, tile, panel, remaining = tail_task_info(
            Experts, Counts, Offsets, task, N
        )
        if active:
            if paired:
                iteration = cube_tile_pair(
                    A,
                    Work,
                    Output,
                    tile * 128,
                    panel * 128,
                    PID,
                    iteration,
                    K,
                    N,
                    256,
                    128,
                    STAGE_N=512,
                    USE_BLOCK_PTR=True,
                )
            elif remaining <= 64:
                if panel < N // 512:
                    iteration = cube_tile_pair(
                        A,
                        Work,
                        Output,
                        tile * 128,
                        panel * 512,
                        PID,
                        iteration,
                        K,
                        N,
                        64,
                        512,
                        STAGE_N=512,
                        USE_BLOCK_PTR=True,
                    )
            else:
                if panel < N // 256:
                    iteration = cube_tile_pair(
                        A,
                        Work,
                        Output,
                        tile * 128,
                        panel * 256,
                        PID,
                        iteration,
                        K,
                        N,
                        128,
                        256,
                        STAGE_N=512,
                        USE_BLOCK_PTR=True,
                    )


@triton.jit
def dequantize_k_stages(
    Q,
    S,
    Work,
    expert,
    col,
    PID,
    SUB,
    iteration,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BITS: tl.constexpr,
    STAGE_N: tl.constexpr = 0,
    groups=None,
    K_MAJOR: tl.constexpr = False,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    if K_MAJOR:
        tl.static_assert(BITS == 8 and (BN == 512 or BN == 256) and STAGE_N == 0)
        columns = tl.arange(0, 256)
        lanes = tl.arange(0, 16384)
        if groups is None:
            groups = K // 128
        if BN == 512:
            q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
            q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
            s_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
            first = expert.to(tl.int64) * (K // 128) * N + col + SUB * 256
            if not CONTIG_BN512:
                rows = tl.arange(0, 64)
                scratch = rows[:, None] * BN + columns[None, :]
            if groups > 0:
                tle.dsa.copy(Q + first * 128 + lanes, q0_ub, [16384])
                tle.dsa.copy(S + first + columns, s_ub, [256])
            for kb in range(groups):
                group = first + kb * N
                block = Q + group * 128
                # Prefetch the second K64 half while scaling and decoding the first.
                tle.dsa.copy(block + 16384 + lanes, q1_ub, [16384])
                if S.dtype.element_ty == tl.bfloat16:
                    scale = cvt_bf16_to_f32_256(
                        tle.dsa.to_tensor(s_ub, writable=False)
                    )
                else:
                    scale = tle.dsa.to_tensor(s_ub, writable=False).to(tl.float32)
                y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), scale)
                if iteration >= 4:
                    sync_ring_wait("cube", "vector", 3)
                if CONTIG_BN512:
                    stage = (
                        Work + (PID * 4 + (iteration & 3)) * 128 * BN + SUB * 32768
                    )
                    tl.store(stage + lanes, y0)
                else:
                    stage = Work + (PID * 4 + (iteration & 3)) * 128 * BN + SUB * 256
                    tl.store(stage + scratch, tl.reshape(y0, (64, 256)))
                # Overlap next group's 16 KiB Q and 512 B scale loads with MTE3(y0) and PIPE_V(y1).
                if kb + 1 < groups:
                    next_group = group + N
                    tle.dsa.copy(Q + next_group * 128 + lanes, q0_ub, [16384])
                    tle.dsa.copy(S + next_group + columns, s_ub, [256])
                y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), scale)
                if CONTIG_BN512:
                    tl.store(stage + 16384 + lanes, y1)
                else:
                    tl.store(stage + 64 * BN + scratch, tl.reshape(y1, (64, 256)))
                sync_ring_set("vector", "cube", 2)
                iteration += 1
            return iteration
        tl.static_assert(K % 256 == 0)
        # BN == 256: sub=0 decodes K rows 0..63, sub=1 decodes K rows 64..127.
        # Double-buffer even/odd K128 groups so MTE2, PIPE_V and MTE3 overlap.
        q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
        q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
        s0_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
        s1_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
        first = expert.to(tl.int64) * (K // 128) * N + col
        sub_q = SUB * 16384
        if groups > 0:
            tle.dsa.copy(Q + first * 128 + sub_q + lanes, q0_ub, [16384])
            tle.dsa.copy(S + first + columns, s0_ub, [256])
        for pair in range(groups // 2):
            g0 = first + pair * 2 * N
            g1 = g0 + N
            tle.dsa.copy(Q + g1 * 128 + sub_q + lanes, q1_ub, [16384])
            tle.dsa.copy(S + g1 + columns, s1_ub, [256])
            if S.dtype.element_ty == tl.bfloat16:
                y0 = decode_64x256_bf16s(
                    tle.dsa.to_tensor(q0_ub, writable=False),
                    tle.dsa.to_tensor(s0_ub, writable=False),
                )
            else:
                scale0 = tle.dsa.to_tensor(s0_ub, writable=False).to(tl.float32)
                y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), scale0)
            if iteration >= 4:
                sync_ring_wait("cube", "vector", 3)
            stage0 = Work + (PID * 4 + (iteration & 3)) * 128 * 256 + sub_q
            tl.store(stage0 + lanes, y0)
            sync_ring_set("vector", "cube", 2)
            iteration += 1
            if pair + 1 < groups // 2:
                g2 = g1 + N
                tle.dsa.copy(Q + g2 * 128 + sub_q + lanes, q0_ub, [16384])
                tle.dsa.copy(S + g2 + columns, s0_ub, [256])
            if S.dtype.element_ty == tl.bfloat16:
                y1 = decode_64x256_bf16s(
                    tle.dsa.to_tensor(q1_ub, writable=False),
                    tle.dsa.to_tensor(s1_ub, writable=False),
                )
            else:
                scale1 = tle.dsa.to_tensor(s1_ub, writable=False).to(tl.float32)
                y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), scale1)
            if iteration >= 4:
                sync_ring_wait("cube", "vector", 3)
            stage1 = Work + (PID * 4 + (iteration & 3)) * 128 * 256 + sub_q
            tl.store(stage1 + lanes, y1)
            sync_ring_set("vector", "cube", 2)
            iteration += 1
        return iteration
    if (
        BITS == 8
        and Work.dtype.element_ty == tl.float16
        and BN == 512
        and STAGE_N == 0
        and (K % 1024 or N % 1024)
    ):
        return prefetch_weight_groups(
            Q, S, Work, expert, col, PID, SUB, iteration, N, K, groups
        )
    EFF_STAGE_N: tl.constexpr = STAGE_N if STAGE_N > 0 else BN
    STAGES: tl.constexpr = (
        2
        if STAGE_N > 0
        else (4 if Work.dtype.element_ty == tl.float16 and BN == 512 else 2)
    )
    tl.static_assert((STAGES & (STAGES - 1)) == 0)
    VBN: tl.constexpr = BN // 2
    # BF16 decode widens to FP32 before scaling, so it needs more UB per row.
    # The AscendC N-major INT4 decoder streams 32-row FP32 strips in 32 KiB UB,
    # letting 128 INT4 rows decode in a single pass.
    MAX_ROWS: tl.constexpr = (
        (256 if Work.dtype.element_ty == tl.float16 else 128)
        if BITS == 8
        else (128 if RAW_DECODE else 64)
    )
    CB: tl.constexpr = VBN if VBN <= MAX_ROWS else MAX_ROWS
    ns = tl.arange(0, CB)
    ks = tl.arange(0, 128)
    if groups is None:
        groups = K // 128
    for kb in range(groups):
        for chunk in range(VBN // CB):
            result = load_weight_tile(
                Q,
                S,
                expert,
                col + SUB * VBN + chunk * CB,
                kb,
                N,
                K,
                CB,
                BITS,
                RAW_DECODE=RAW_DECODE,
            )
            # Wait once before overwriting either half of the GM stage.
            if iteration >= STAGES and chunk == 0:
                sync_ring_wait("cube", "vector", 3)
            offset = (
                (PID * STAGES + (iteration & (STAGES - 1))) * EFF_STAGE_N * 128
                + SUB * VBN * 128
                + chunk * CB * 128
            )
            tl.store(Work + offset + ns[:, None] * 128 + ks[None, :], result)
        # Notify Cube only after all subtiles have been stored.
        sync_ring_set("vector", "cube", 2)
        iteration += 1
    return iteration


@triton.jit
def drain_weight_ring(iteration, STAGES: tl.constexpr):
    for _ in range(tl.minimum(iteration, STAGES)):
        sync_ring_wait("cube", "vector", 3)


@triton.jit
def dequantize_adaptive_weights(
    Q,
    S,
    Experts,
    Counts,
    Offsets,
    Work,
    PID,
    SUB,
    N: tl.constexpr,
    K: tl.constexpr,
    TASKS,
    GRID,
    RAW_DECODE: tl.constexpr = False,
):
    iteration = 0
    for task in range(PID, TASKS, GRID):
        active, paired, expert, tile, panel, remaining = tail_task_info(
            Experts, Counts, Offsets, task, N
        )
        if active:
            if paired:
                iteration = dequantize_k_stages(
                    Q,
                    S,
                    Work,
                    expert,
                    panel * 128,
                    PID,
                    SUB,
                    iteration,
                    N,
                    K,
                    128,
                    8,
                    512,
                    RAW_DECODE=RAW_DECODE,
                )
            elif remaining <= 64:
                if panel < N // 512:
                    iteration = dequantize_k_stages(
                        Q,
                        S,
                        Work,
                        expert,
                        panel * 512,
                        PID,
                        SUB,
                        iteration,
                        N,
                        K,
                        512,
                        8,
                        512,
                        RAW_DECODE=RAW_DECODE,
                    )
            else:
                if panel < N // 256:
                    iteration = dequantize_k_stages(
                        Q,
                        S,
                        Work,
                        expert,
                        panel * 256,
                        PID,
                        SUB,
                        iteration,
                        N,
                        K,
                        256,
                        8,
                        512,
                        RAW_DECODE=RAW_DECODE,
                    )
    drain_weight_ring(iteration, 2)


@triton.jit
def cube_gemm(
    A,
    Work,
    Experts,
    Output,
    PID,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TASKS,
    GRID,
    MERGE: tl.constexpr,
    TILE: tl.constexpr = cube_tile,
    Counts=None,
    Offsets=None,
    K_MAJOR: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    iteration = 0
    for task in range(PID, TASKS, GRID):
        tile_id = task // (N // BN)
        col = task % (N // BN) * BN
        expert = tl.load(Experts + tile_id)
        active = expert >= 0
        if MERGE:
            begin = tl.load(Offsets + tl.maximum(expert, 0))
            active = active & ((tile_id - begin // 128) % 2 == 0)
        if active:
            if Counts is None:
                row_end = None
            else:
                row_end = tl.load(Offsets + expert) + tl.load(Counts + expert)
            if MERGE:
                next_expert = -2
                if tile_id + 1 < TASKS // (N // BN):
                    next_expert = tl.load(Experts + tile_id + 1)
                if next_expert == expert:
                    iteration = TILE(
                        A,
                        Work,
                        Output,
                        tile_id * 128,
                        col,
                        PID,
                        iteration,
                        K,
                        N,
                        256,
                        BN,
                        row_end,
                    )
                else:
                    iteration = TILE(
                        A,
                        Work,
                        Output,
                        tile_id * 128,
                        col,
                        PID,
                        iteration,
                        K,
                        N,
                        128,
                        BN,
                        row_end,
                    )
            else:
                iteration = TILE(
                    A,
                    Work,
                    Output,
                    tile_id * BM,
                    col,
                    PID,
                    iteration,
                    K,
                    N,
                    BM,
                    BN,
                    row_end,
                    K_MAJOR=K_MAJOR,
                    CONTIG_BN512=CONTIG_BN512,
                )


@triton.jit
def _dequantize_k_major_bn512(
    Q,
    S,
    Experts,
    Work,
    PID,
    SUB,
    N: tl.constexpr,
    K: tl.constexpr,
    TASKS,
    GRID,
    CONTIG_BN512: tl.constexpr,
):
    COLS: tl.constexpr = N // 512
    GROUPS: tl.constexpr = K // 128
    active_tasks = TASKS
    my_tasks = tl.where(PID < active_tasks, (active_tasks - 1 - PID) // GRID + 1, 0)
    columns = tl.arange(0, 256)
    lanes = tl.arange(0, 16384)
    q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    s_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    iteration = 0
    task = PID
    kb = 0
    group = tl.full((), 0, tl.int64)
    if not CONTIG_BN512:
        rows = tl.arange(0, 64)
        scratch = rows[:, None] * 512 + columns[None, :]
    if my_tasks > 0:
        expert0 = tl.load(Experts + task // COLS)
        group = (
            expert0.to(tl.int64) * GROUPS * N + (task % COLS) * 512 + SUB * 256
        )
        tle.dsa.copy(Q + group * 128 + lanes, q0_ub, [16384])
        tle.dsa.copy(S + group + columns, s_ub, [256])
    for _ in range(my_tasks * GROUPS):
        g0 = group
        tle.dsa.copy(Q + g0 * 128 + 16384 + lanes, q1_ub, [16384])
        if S.dtype.element_ty == tl.bfloat16:
            scale = cvt_bf16_to_f32_256(tle.dsa.to_tensor(s_ub, writable=False))
        else:
            scale = tle.dsa.to_tensor(s_ub, writable=False).to(tl.float32)
        y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), scale)
        if iteration >= 4:
            sync_ring_wait("cube", "vector", 3)
        if CONTIG_BN512:
            stage0 = Work + (PID * 4 + (iteration & 3)) * 128 * 512 + SUB * 32768
            tl.store(stage0 + lanes, y0)
        else:
            stage0 = Work + (PID * 4 + (iteration & 3)) * 128 * 512 + SUB * 256
            tl.store(stage0 + scratch, tl.reshape(y0, (64, 256)))
        kb += 1
        if kb < GROUPS:
            group = g0 + N
            tle.dsa.copy(Q + group * 128 + lanes, q0_ub, [16384])
            tle.dsa.copy(S + group + columns, s_ub, [256])
        else:
            kb = 0
            task += GRID
            if task < active_tasks:
                next_expert = tl.load(Experts + task // COLS)
                group = (
                    next_expert.to(tl.int64) * GROUPS * N
                    + (task % COLS) * 512
                    + SUB * 256
                )
                tle.dsa.copy(Q + group * 128 + lanes, q0_ub, [16384])
                tle.dsa.copy(S + group + columns, s_ub, [256])
        y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), scale)
        if CONTIG_BN512:
            tl.store(stage0 + 16384 + lanes, y1)
        else:
            tl.store(stage0 + 64 * 512 + scratch, tl.reshape(y1, (64, 256)))
        sync_ring_set("vector", "cube", 2)
        iteration += 1
    drain_weight_ring(iteration, 4)


@triton.jit
def _dequantize_k_major_bn256(
    Q,
    S,
    Experts,
    Work,
    PID,
    SUB,
    N: tl.constexpr,
    K: tl.constexpr,
    TASKS,
    GRID,
):
    COLS: tl.constexpr = N // 256
    GROUPS: tl.constexpr = K // 128
    PAIRS: tl.constexpr = GROUPS // 2
    active_tasks = TASKS
    my_tasks = tl.where(PID < active_tasks, (active_tasks - 1 - PID) // GRID + 1, 0)
    total_pairs = my_tasks * PAIRS
    columns = tl.arange(0, 256)
    lanes = tl.arange(0, 16384)
    q0_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    q1_ub = tle.dsa.alloc([16384], tl.int8, tle.dsa.ascend.UB)
    s0_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    s1_ub = tle.dsa.alloc([256], S.dtype.element_ty, tle.dsa.ascend.UB)
    sub_q = SUB * 16384
    iteration = 0
    task = PID
    kb = 0
    group = tl.full((), 0, tl.int64)
    if my_tasks > 0:
        expert0 = tl.load(Experts + task // COLS)
        group = expert0.to(tl.int64) * GROUPS * N + (task % COLS) * 256
        tle.dsa.copy(Q + group * 128 + sub_q + lanes, q0_ub, [16384])
        tle.dsa.copy(S + group + columns, s0_ub, [256])
    for _ in range(total_pairs):
        g0 = group
        g1 = group + N
        tle.dsa.copy(Q + g1 * 128 + sub_q + lanes, q1_ub, [16384])
        tle.dsa.copy(S + g1 + columns, s1_ub, [256])
        if S.dtype.element_ty == tl.bfloat16:
            y0 = decode_64x256_bf16s(
                tle.dsa.to_tensor(q0_ub, writable=False),
                tle.dsa.to_tensor(s0_ub, writable=False),
            )
        else:
            scale0 = tle.dsa.to_tensor(s0_ub, writable=False).to(tl.float32)
            y0 = decode_64x256(tle.dsa.to_tensor(q0_ub, writable=False), scale0)
        if iteration >= 4:
            sync_ring_wait("cube", "vector", 3)
        stage0 = Work + (PID * 4 + (iteration & 3)) * 128 * 256 + sub_q
        tl.store(stage0 + lanes, y0)
        sync_ring_set("vector", "cube", 2)
        iteration += 1
        kb += 2
        if kb < GROUPS:
            group = g1 + N
            tle.dsa.copy(Q + group * 128 + sub_q + lanes, q0_ub, [16384])
            tle.dsa.copy(S + group + columns, s0_ub, [256])
        else:
            kb = 0
            task += GRID
            if task < active_tasks:
                next_expert = tl.load(Experts + task // COLS)
                group = next_expert.to(tl.int64) * GROUPS * N + (task % COLS) * 256
                tle.dsa.copy(Q + group * 128 + sub_q + lanes, q0_ub, [16384])
                tle.dsa.copy(S + group + columns, s0_ub, [256])
        if S.dtype.element_ty == tl.bfloat16:
            y1 = decode_64x256_bf16s(
                tle.dsa.to_tensor(q1_ub, writable=False),
                tle.dsa.to_tensor(s1_ub, writable=False),
            )
        else:
            scale1 = tle.dsa.to_tensor(s1_ub, writable=False).to(tl.float32)
            y1 = decode_64x256(tle.dsa.to_tensor(q1_ub, writable=False), scale1)
        if iteration >= 4:
            sync_ring_wait("cube", "vector", 3)
        stage1 = Work + (PID * 4 + (iteration & 3)) * 128 * 256 + sub_q
        tl.store(stage1 + lanes, y1)
        sync_ring_set("vector", "cube", 2)
        iteration += 1
    drain_weight_ring(iteration, 4)


@triton.jit
def dequantize_weights(
    Q,
    S,
    Experts,
    Work,
    PID,
    SUB,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    TASKS,
    GRID,
    MERGE: tl.constexpr,
    BITS: tl.constexpr,
    Offsets=None,
    K_MAJOR: tl.constexpr = False,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
    CROSS_PREFETCH: tl.constexpr = False,
    ALL_ACTIVE: tl.constexpr = False,
):
    if K_MAJOR and not MERGE and CROSS_PREFETCH and (Offsets is not None or ALL_ACTIVE):
        tl.static_assert(BITS == 8 and (BN == 512 or BN == 256) and K % 256 == 0)
        if BN == 512:
            _dequantize_k_major_bn512(
                Q, S, Experts, Work, PID, SUB, N, K, TASKS, GRID, CONTIG_BN512
            )
            return
        _dequantize_k_major_bn256(Q, S, Experts, Work, PID, SUB, N, K, TASKS, GRID)
        return
    STAGES: tl.constexpr = (
        4 if K_MAJOR or (Work.dtype.element_ty == tl.float16 and BN == 512) else 2
    )
    iteration = 0
    for task in range(PID, TASKS, GRID):
        tile = task // (N // BN)
        col = task % (N // BN) * BN
        expert = tl.load(Experts + tile)
        active = expert >= 0
        if MERGE:
            begin = tl.load(Offsets + tl.maximum(expert, 0))
            active = active & ((tile - begin // 128) % 2 == 0)
        if active:
            iteration = dequantize_k_stages(
                Q,
                S,
                Work,
                expert,
                col,
                PID,
                SUB,
                iteration,
                N,
                K,
                BN,
                BITS,
                K_MAJOR=K_MAJOR,
                RAW_DECODE=RAW_DECODE,
                CONTIG_BN512=CONTIG_BN512,
            )
    drain_weight_ring(iteration, STAGES)


@triton.jit(
    do_not_specialize=["TASKS", "GRID", "TopK", "WEIGHT_OFFSET", "CORE_PADDING", "E"]
)
def gemm_kernel(
    A,
    Q,
    S,
    Experts,
    Work,
    Output,
    BM: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    TASKS,
    GRID,
    MERGE: tl.constexpr,
    BITS: tl.constexpr,
    Counts=None,
    Offsets=None,
    TAIL_TILES: tl.constexpr = False,
    Routes=None,
    TopK=1,
    WEIGHT_OFFSET=0,
    CORE_PADDING=0,
    K_MAJOR: tl.constexpr = False,
    E=0,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
    CROSS_PREFETCH: tl.constexpr = False,
):
    INPUT_BM: tl.constexpr = 128 if (MERGE or TAIL_TILES) else BM
    COLS_PER_TILE: tl.constexpr = (N // 128) if TAIL_TILES else (N // BN)
    Work = Work + tl.program_id(0) * CORE_PADDING
    with tle.scope(core_mode="cube"):
        cube_tasks = TASKS
        if Offsets is not None:
            if E > 0:
                cube_tasks = (tl.load(Offsets + E) // INPUT_BM) * COLS_PER_TILE
        if TAIL_TILES:
            cube_adaptive_gemm(
                A,
                Work,
                Experts,
                Output,
                Counts,
                Offsets,
                tl.program_id(0),
                N,
                K,
                cube_tasks,
                GRID,
            )
        elif Routes is not None:
            direct_cube_gemm(
                A,
                Routes,
                Counts,
                Offsets,
                Work,
                Experts,
                Output,
                tl.program_id(0),
                N,
                K,
                BM,
                BN,
                cube_tasks,
                GRID,
                TopK,
                K_MAJOR,
                CONTIG_BN512,
            )
        elif BITS == 8:
            cube_gemm(
                A,
                Work,
                Experts,
                Output,
                tl.program_id(0),
                N,
                K,
                BM,
                BN,
                cube_tasks,
                GRID,
                MERGE,
                cube_tile_pair,
                Counts,
                Offsets,
                K_MAJOR,
                CONTIG_BN512,
            )
        else:
            cube_gemm(
                A,
                Work,
                Experts,
                Output,
                tl.program_id(0),
                N,
                K,
                BM,
                BN,
                cube_tasks,
                GRID,
                MERGE,
                Offsets=Offsets,
            )
    with tle.scope(core_mode="vector"):
        Q = streaming_weight_pointer(Q, WEIGHT_OFFSET)
        S = streaming_weight_pointer(S, WEIGHT_OFFSET)
        vec_tasks = TASKS
        if Offsets is not None:
            if E > 0:
                vec_tasks = (tl.load(Offsets + E) // INPUT_BM) * COLS_PER_TILE
        if TAIL_TILES:
            dequantize_adaptive_weights(
                Q,
                S,
                Experts,
                Counts,
                Offsets,
                Work,
                tl.program_id(0),
                tle.dsa.ascend.sub_vec_id(),
                N,
                K,
                vec_tasks,
                GRID,
                RAW_DECODE=RAW_DECODE,
            )
        else:
            dequantize_weights(
                Q,
                S,
                Experts,
                Work,
                tl.program_id(0),
                tle.dsa.ascend.sub_vec_id(),
                N,
                K,
                BN,
                vec_tasks,
                GRID,
                MERGE,
                BITS,
                Offsets,
                K_MAJOR,
                RAW_DECODE=RAW_DECODE,
                CONTIG_BN512=CONTIG_BN512,
                CROSS_PREFETCH=CROSS_PREFETCH,
            )


