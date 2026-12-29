# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Ascend Vector and Cube projections for routed MoE LoRA."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.fused_moe_lora import _GEMV_LAUNCH, _gemv, _tp_exchange
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.utils.libentry import major_version, minor_version

try:
    import triton.experimental.tle as tle
    from triton.experimental.tle.language.dsa.ascend import (
        PIPE,
        sub_vec_id,
        sync_block_set,
        sync_block_wait,
    )
except ImportError:
    tle = None


@triton.jit
def _sorted_routes(
    Routes,
    Ids,
    Enabled,
    Perm,
    Experts,
    Post,
    Count,
    base_program,
    P: tl.constexpr,
    L: tl.constexpr,
    E: tl.constexpr,
    RAW: tl.constexpr,
    BLOCKS: tl.constexpr,
    BM: tl.constexpr,
    DEVICE_COUNT: tl.constexpr,
):
    program = base_program + tl.program_id(0).to(tl.int64)
    block = program % tl.cdiv(RAW, BM)
    slot = program // tl.cdiv(RAW, BM)
    if DEVICE_COUNT:
        if slot >= tl.load(Count):
            return
    adapter = tl.load(Ids + slot).to(tl.int64)
    if adapter < 0 or adapter >= L:
        return
    if tl.load(Enabled + adapter) == 0:
        return
    count = tl.load(Post + adapter)
    start = block * BM
    if start >= count:
        return
    expert = tl.load(Experts + adapter * BLOCKS + block).to(tl.int64)
    if expert < 0 or expert >= E:
        return
    offsets = start + tl.arange(0, BM)
    pair = tl.load(Perm + adapter * RAW + offsets, offsets < RAW, other=-1)
    live = (offsets < count) & (pair >= 0) & (pair < P)
    # Each scattered code has a private 32-byte hardware transfer block.
    tl.store(
        Routes + tl.where(live, pair, 0).to(tl.int64) * 4,
        1 + adapter * E + expert,
        live,
    )


@triton.jit
def _project_rows(
    X,
    W,
    Y,
    Codes,
    Mapping,
    Experts,
    Enabled,
    Weights,
    base_program,
    TOPK: tl.constexpr,
    L: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    SORTED: tl.constexpr,
    FACTOR: tl.constexpr,
    WEIGHTED: tl.constexpr,
    ADD: tl.constexpr,
    ROUND_DELTA: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    program = base_program + tl.program_id(0).to(tl.int64)
    pair = program // tl.cdiv(N, BN)
    if SORTED:
        code = tl.load(Codes + pair * 4)
        if code == 0:
            return
        weight_index = (code - 1).to(tl.int64)
    else:
        adapter = tl.load(Mapping + pair // TOPK).to(tl.int64)
        if adapter < 0 or adapter >= L:
            return
        expert = tl.load(Experts + pair).to(tl.int64)
        if expert < 0 or expert >= E:
            return
        if tl.load(Enabled + adapter) == 0:
            return
        weight_index = adapter * E + expert
    W += weight_index * N * K
    X += pair // FACTOR * XS
    cols = (program % tl.cdiv(N, BN)) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    value = tl.full((BN,), 0, tl.float32)
    for start in range(0, K, BK):
        ks = start + k
        x = tl.load(X + ks, ks < K, other=0).to(tl.float32)
        w = tl.load(
            W + cols[:, None].to(tl.int64) * K + ks[None, :],
            (cols[:, None] < N) & (ks[None, :] < K),
            other=0,
        ).to(tl.float32)
        value += tl.sum(w * x[None, :], axis=1)
    if WEIGHTED:
        value *= tl.load(Weights + pair).to(tl.float32)
    if ROUND_DELTA:
        value = value.to(Y.dtype.element_ty).to(tl.float32)
    y = Y + pair * YS + cols
    if ADD:
        value += tl.load(y, cols < N, other=0).to(tl.float32)
    tl.store(y, value, cols < N)


def _launch_tiles(kernel, count, pointers, constants):
    # CANN 9.0 rtKernelLaunch on 910B1 accepts at most 65,535 programs
    # per launch, including all dimensions of a multidimensional grid.
    for base in range(0, count, 65535):
        kernel[(min(count - base, 65535),)](
            *pointers,
            base,
            *constants,
            num_warps=4,
            num_stages=1,
            **DISABLE_AUTO_BLOCKIFY,
        )


def _needs_staged(output, x, a_list, b_list, offset, pairs):
    # The fused decode kernel writes directly into the public output. Dense,
    # aligned rows keep stores by different programs in disjoint DMA blocks.
    rank, width = a_list[0].shape[-2:]
    if rank > 64 or rank & (rank - 1) or width % 64 or offset % 16:
        return True
    if output.shape[-1] % 16 or not output.is_contiguous() or not x.is_contiguous():
        return True
    if (output.storage_offset() | x.storage_offset()) % 16:
        return True
    max_width = (65535 // pairs) * 128
    for a, b in zip(a_list, b_list):
        n = b.shape[2]
        if n % 64 or n > max_width or not a.is_contiguous() or not b.is_contiguous():
            return True
        if (a.storage_offset() | b.storage_offset()) % 16:
            return True
    return False


_COMPILED_LAUNCH_HAS_CONSTEXPRS = (
    major_version == 3
    and 3 <= minor_version <= 6
    and hasattr(_gemv, "kernel_cache")
    and hasattr(_gemv, "_launch_options_key")
)
_DECODE_KEY = (
    _gemv._launch_options_key(
        {"num_warps": 4, "num_stages": 1, **DISABLE_AUTO_BLOCKIFY}
    )
    if _COMPILED_LAUNCH_HAS_CONSTEXPRS
    else ()
)


# Single-pair launches reuse the same dense GEMV layout across allocations.
# Keep compiled code and scalar strides only. The routing tensors remain live.
_single_launchers = {}


def _decode_single(output, x, a, b, weights, experts, mapping, enabled, weighted, add):
    loras, n_experts, rank, width = a.shape
    n = b.shape[2]
    pointers = (x, a, b, output, None, None, weights, mapping, experts, enabled)
    enable_stride = enabled.stride(0)
    device = output.device.index
    tensors = (x, a, b, output, weights, mapping, experts, enabled)
    key = (
        device,
        a.shape,
        n,
        enable_stride,
        weighted,
        add,
        x.dtype,
        weights.dtype,
        mapping.dtype,
        experts.dtype,
        enabled.dtype,
        tuple(t.data_ptr() % _gemv.divisibility for t in tensors),
    )
    plan = _single_launchers.get(key)
    if plan is not None:
        run, constants = plan
        run(*pointers, *constants)
        return

    # Pair, token and top-k indices are zero. Only the adapter/expert axes
    # of the contiguous weights and the enabled flag can have nonzero indices.
    constants = (
        1,
        1,
        width,
        rank,
        n,
        loras,
        n_experts,
        1,
        1,
        (width, 1),
        (n_experts * rank * width, rank * width, width, 1),
        (n_experts * n * rank, n * rank, rank, 1),
        (n, n, 1),
        (1, 1),
        1,
        1,
        enable_stride,
        add,
        weighted,
        True,
        128,
        rank,
        64,
        64,
    )
    grid = (1, triton.cdiv(n, 128), 1)
    _gemv[grid](
        *pointers, *constants, num_warps=4, num_stages=1, **DISABLE_AUTO_BLOCKIFY
    )
    entry_key = _gemv.key(pointers, (), list(constants)) + _DECODE_KEY
    compiled = _gemv.kernel_cache[device].get(entry_key)
    if compiled is not None and len(_single_launchers) < 128:
        _single_launchers[key] = compiled[0][grid], constants


def _decode(
    output, x, a_list, b_list, weights, experts, mapping, enabled, offset, weighted, add
):
    pairs, slices = weights.numel(), len(a_list)
    loras, n_experts, rank, width = a_list[0].shape
    topk = weights.shape[1]
    chunk = 128 if pairs * slices < 16 else 256
    for a, b in zip(a_list, b_list):
        n = b.shape[2]
        if not n:
            continue
        y = (
            output
            if offset == 0 and output.shape[2] == n
            else output[:, :, offset : offset + n]
        )
        constants = (
            pairs,
            topk,
            width,
            rank,
            n,
            loras,
            n_experts,
            slices,
            1,
            x.stride(),
            a.stride(),
            b.stride(),
            y.stride(),
            weights.stride(),
            mapping.stride(0),
            experts.stride(0),
            enabled.stride(0),
            add,
            weighted,
            pairs * rank <= 1024,
            chunk,
            rank,
        )
        grid = (pairs, triton.cdiv(n, chunk), 1)
        pointers = (x, a, b, y, None, None, weights, mapping, experts, enabled)
        # Match LibEntry's normal key, including real pointer alignment, strides
        # and fixed compile options. Every launch still binds the current tensors.
        if _COMPILED_LAUNCH_HAS_CONSTEXPRS:
            key = _gemv.key(pointers, (), [*constants, 64, 64]) + _DECODE_KEY
            entry = _gemv.kernel_cache[output.device.index].get(key)
            if entry is not None:
                entry[0][grid](*pointers, *constants, 64, 64)
                offset += n
                continue
        _gemv[grid](*pointers, *constants, **_GEMV_LAUNCH, **DISABLE_AUTO_BLOCKIFY)
        offset += n


@triton.jit
def _pack_routes(
    X,
    Perm,
    Experts,
    Post,
    Ids,
    Enabled,
    Count,
    Codes,
    Pairs,
    Packed,
    P: tl.constexpr,
    RAW: tl.constexpr,
    EXPERT_STRIDE: tl.constexpr,
    L: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    FACTOR: tl.constexpr,
    DEVICE_COUNT: tl.constexpr,
    GROUPS: tl.constexpr,
):
    tile = tl.program_id(0)
    group = tile // (BM // ROWS)
    blocks = tl.cdiv(RAW, BM)
    slot = group // blocks
    block = group % blocks
    adapter = tl.load(Ids + slot).to(tl.int64)
    valid = (adapter >= 0) & (adapter < L)
    if DEVICE_COUNT:
        valid &= slot < tl.load(Count)
    adapter = tl.where(valid, adapter, 0)
    valid &= tl.load(Enabled + adapter) != 0
    count = tl.minimum(tl.maximum(tl.load(Post + adapter), 0), RAW)
    # The trailing entries give the projection the actual block count per slot.
    # Each independently written scalar owns a 32-byte DMA block.
    if tile % (blocks * (BM // ROWS)) == 0:
        tl.store(Codes + (GROUPS + slot) * 4, tl.where(valid, tl.cdiv(count, BM), 0))
    expert = tl.load(Experts + adapter * EXPERT_STRIDE + block).to(tl.int64)
    valid &= (block * BM < count) & (expert >= 0) & (expert < E)
    if tile % (BM // ROWS) == 0:
        tl.store(Codes + group * 4, tl.where(valid, adapter * E + expert, -1))
    if not valid:
        return

    start = block * BM + tile % (BM // ROWS) * ROWS
    lanes = start + tl.arange(0, ROWS)
    pairs = tl.load(Perm + adapter * RAW + lanes, lanes < count, other=-1)
    live = (pairs >= 0) & (pairs < P)
    tl.store(Pairs + tile * ROWS + tl.arange(0, ROWS), tl.where(live, pairs, -1))
    k = tl.arange(0, K)
    for i in range(ROWS):
        pair = tl.load(
            Perm + adapter * RAW + start + i, start + i < count, other=-1
        ).to(tl.int64)
        live_row = (pair >= 0) & (pair < P)
        x = tl.load(X + tl.where(live_row, pair // FACTOR, 0) * K + k)
        tl.store(Packed + (tile * ROWS + i) * K + k, tl.where(live_row, x, 0))


@triton.jit
def _project_tile(
    X,
    A,
    B,
    Delta,
    rows,
    code,
    slice_id,
    K: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SLICES: tl.constexpr,
):
    r = tl.arange(0, R)
    k = tl.arange(0, BK)
    low = tl.full((BM, R), 0, tl.float32)
    for i in range(0, K, BK):
        x = tl.load(X + rows[:, None] * K + i + k[None, :])
        a = tl.load(A + code * R * K + r[:, None] * K + i + k[None, :])
        low = tl.dot(x, tl.trans(a), acc=low)
    # Match the public shrink rounding before expanding the rank tile.
    z = low.to(X.dtype.element_ty)
    for j in range(0, N, BN):
        n = j + tl.arange(0, BN)
        b = tl.load(
            B + code * N * R + n[:, None] * R + r[None, :],
            n[:, None] < N,
            other=0,
        )
        delta = tl.dot(z, tl.trans(b))
        tl.store(
            Delta + rows[:, None] * (SLICES * N) + slice_id * N + n[None, :],
            delta,
            n[None, :] < N,
        )


@triton.jit
def _project(
    X,
    A,
    B,
    A1,
    B1,
    Delta,
    Codes,
    K: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SLICES: tl.constexpr,
    WORKERS: tl.constexpr,
    BLOCKS: tl.constexpr,
    GROUPS: tl.constexpr,
):
    pid = tl.program_id(0)
    slot = pid // WORKERS
    bound = tl.load(Codes + (GROUPS + slot) * 4).to(tl.int32)
    slice_id = tl.program_id(1)
    if SLICES == 2:
        A = tl.where(slice_id == 0, A, A1)
        B = tl.where(slice_id == 0, B, B1)
    for block in range(pid % WORKERS, bound, WORKERS):
        group = slot * BLOCKS + block
        code = tl.load(Codes + group * 4)
        if code >= 0:
            rows = group * BM + tl.arange(0, BM)
            _project_tile(
                X, A, B, Delta, rows, code, slice_id, K, R, N, BM, BN, BK, SLICES
            )


@triton.jit
def _scatter(
    Delta,
    Y,
    Pairs,
    Codes,
    Weights,
    N: tl.constexpr,
    YS: tl.constexpr,
    BN: tl.constexpr,
    SCALE: tl.constexpr,
    ADD: tl.constexpr,
    BM: tl.constexpr,
    ROWS: tl.constexpr,
):
    tile = tl.program_id(0)
    if tl.load(Codes + tile // (BM // ROWS) * 4) < 0:
        return
    n = tl.arange(0, BN)
    for i in range(ROWS):
        row = tile * ROWS + i
        p = tl.load(Pairs + row)
        if p >= 0:
            v = tl.load(Delta + row * N + n, n < N, other=0).to(tl.float32)
            if SCALE:
                v *= tl.load(Weights + p).to(tl.float32)
            v = v.to(Y.dtype.element_ty).to(tl.float32)
            y = Y + p * YS + n
            if ADD:
                v += tl.load(y, n < N, other=0).to(tl.float32)
            tl.store(y, v, n < N)


def _dense(tensor):
    if tensor.is_contiguous() and tensor.storage_offset() * tensor.element_size() % 32:
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.contiguous()


def _use_cube(output, aa, bb, weights, perm, bm, active):
    pairs = weights.numel()
    l, e, rank, k = aa[0].shape
    if (
        output.dtype not in (torch.float16, torch.bfloat16)
        or weights.dtype != torch.float32
        or not 256 <= pairs <= 4096
        or not 1 <= len(aa) <= 2
        or l <= 0
        or e <= 0
        or (bm, rank, k) != (64, 16, 2048)
        or any(not 128 <= b.shape[2] <= 1408 or b.shape[2] % 128 for b in bb)
    ):
        return False
    # Bound the packed activations to 72 MiB and weighted FP32 deltas to 99 MiB.
    rows = active * triton.cdiv(perm.shape[1], bm) * bm
    return 0 < rows <= min(18432, 8 * pairs)


@triton.jit
def _slot_bounds(
    Ids,
    Enabled,
    Post,
    Count,
    slot,
    first,
    worker,
    L: tl.constexpr,
    RAW: tl.constexpr,
    BM: tl.constexpr,
    WORKERS: tl.constexpr,
    DEVICE_COUNT: tl.constexpr,
):
    adapter = tl.load(Ids + slot).to(tl.int64)
    valid = (adapter >= 0) & (adapter < L)
    if DEVICE_COUNT:
        valid &= slot < tl.load(Count)
    adapter = tl.where(valid, adapter, 0)
    valid &= tl.load(Enabled + adapter) != 0
    count = tl.where(
        valid, tl.minimum(tl.maximum(tl.load(Post + adapter), 0), RAW), 0
    ).to(tl.int32)
    # Distribute consecutive live blocks across workers, including across slots.
    blocks = tl.cdiv(count, BM)
    start = (worker + WORKERS - first) % WORKERS
    return adapter, count, blocks, start, (first + blocks) % WORKERS


@triton.jit
def _mixed_prefill(
    Y,
    X,
    A,
    B,
    A1,
    B1,
    Perm,
    Experts,
    Post,
    Ids,
    Enabled,
    Count,
    Packed,
    P: tl.constexpr,
    TOPK: tl.constexpr,
    L: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    RAW: tl.constexpr,
    EXPERT_STRIDE: tl.constexpr,
    BLOCKS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    WORKERS: tl.constexpr,
    ADD: tl.constexpr,
    ACTIVE: tl.constexpr,
    DEVICE_COUNT: tl.constexpr,
):
    Delta = Packed + ACTIVE * BLOCKS * BM * K
    worker = tl.program_id(0)
    # Each Vector subcore packs half the rows. Both slices reuse this input.
    with tle.scope(core_mode="vector"):
        first_worker = 0
        for slot in range(ACTIVE):
            adapter, count, block_count, start_block, first_worker = _slot_bounds(
                Ids,
                Enabled,
                Post,
                Count,
                slot,
                first_worker,
                worker,
                L,
                RAW,
                BM,
                WORKERS,
                DEVICE_COUNT,
            )
            for block in range(start_block, block_count, WORKERS):
                expert = tl.load(Experts + adapter * EXPERT_STRIDE + block).to(tl.int64)
                if expert >= 0 and expert < E:
                    group = slot * BLOCKS + block
                    half_start = BM // 2 * sub_vec_id()
                    cols = tl.arange(0, K)
                    for i in range(BM // 2):
                        lane = half_start + i
                        pos = block * BM + lane
                        pair = tl.load(
                            Perm + adapter * RAW + pos, pos < count, other=-1
                        ).to(tl.int64)
                        live = (pair >= 0) & (pair < P)
                        values = tl.load(X + tl.where(live, pair // TOPK, 0) * K + cols)
                        tl.store(
                            Packed + (group * BM + lane) * K + cols,
                            tl.where(live, values, 0),
                        )
    # The same worker owns this block in every phase. Only its paired
    # Vector and Cube cores need to synchronize before consuming scratch.
    sync_block_set("vector", "cube", 11, PIPE.PIPE_MTE3, PIPE.PIPE_S)
    sync_block_wait("vector", "cube", 11, PIPE.PIPE_MTE3, PIPE.PIPE_S)
    with tle.scope(core_mode="cube"):
        first_worker = 0
        for slot in range(ACTIVE):
            adapter, count, block_count, start_block, first_worker = _slot_bounds(
                Ids,
                Enabled,
                Post,
                Count,
                slot,
                first_worker,
                worker,
                L,
                RAW,
                BM,
                WORKERS,
                DEVICE_COUNT,
            )
            for block in range(start_block, block_count, WORKERS):
                expert = tl.load(Experts + adapter * EXPERT_STRIDE + block).to(tl.int64)
                if expert >= 0 and expert < E:
                    group = slot * BLOCKS + block
                    for slice_id in tl.static_range(2):
                        a_weight = A if slice_id == 0 else A1
                        b_weight = B if slice_id == 0 else B1
                        rows = group * BM + tl.arange(0, BM)
                        _project_tile(
                            Packed,
                            a_weight,
                            b_weight,
                            Delta,
                            rows,
                            adapter * E + expert,
                            slice_id,
                            K,
                            R,
                            N,
                            BM,
                            BN,
                            BK,
                            2,
                        )
    sync_block_set("cube", "vector", 12, PIPE.PIPE_FIX, PIPE.PIPE_S)
    sync_block_wait("cube", "vector", 12, PIPE.PIPE_FIX, PIPE.PIPE_S)
    with tle.scope(core_mode="vector"):
        first_worker = 0
        for slot in range(ACTIVE):
            adapter, count, block_count, start_block, first_worker = _slot_bounds(
                Ids,
                Enabled,
                Post,
                Count,
                slot,
                first_worker,
                worker,
                L,
                RAW,
                BM,
                WORKERS,
                DEVICE_COUNT,
            )
            for block in range(start_block, block_count, WORKERS):
                expert = tl.load(Experts + adapter * EXPERT_STRIDE + block).to(tl.int64)
                if expert >= 0 and expert < E:
                    group = slot * BLOCKS + block
                    half_start = BM // 2 * sub_vec_id()
                    cols = tl.arange(0, triton.next_power_of_2(2 * N))
                    for i in range(BM // 2):
                        lane = half_start + i
                        pos = block * BM + lane
                        pair = tl.load(
                            Perm + adapter * RAW + pos, pos < count, other=-1
                        ).to(tl.int64)
                        if (pair >= 0) & (pair < P):
                            data = tl.load(
                                Delta + (group * BM + lane) * 2 * N + cols,
                                cols < 2 * N,
                                other=0,
                            ).to(tl.float32)
                            dst = Y + pair * (2 * N) + cols
                            if ADD:
                                data += tl.load(dst, cols < 2 * N, other=0).to(
                                    tl.float32
                                )
                            tl.store(dst, data, cols < 2 * N)


@lru_cache(maxsize=16)
def _mixed_workers(device):
    if tle is None or not torch.npu.get_device_name(device).startswith("Ascend910B"):
        return 0
    properties = triton.runtime.driver.active.utils.get_device_properties(device)
    return 2 * properties["num_aicore"]


def _launch_mixed(
    output,
    x,
    aa,
    bb,
    perm,
    experts,
    post,
    ids,
    count,
    enabled,
    bm,
    active,
    workers,
    add,
):
    from flaggems_vllm.runtime.backend._ascend.ops.flash_attention.common import (
        submit_mixed,
    )

    t, topk, _ = output.shape
    l, e, rank, k = aa[0].shape
    n = bb[0].shape[2]
    raw = perm.shape[1]
    blocks = triton.cdiv(raw, bm)
    workers = min(workers, active * blocks)
    rows = active * blocks * bm
    scratch = torch.empty(rows * (k + 2 * n), dtype=x.dtype, device=x.device)
    device_count = count.device.type != "cpu"
    submit_mixed(
        _mixed_prefill,
        (workers,),
        output.device.index,
        True,
        True,
        output,
        _dense(x),
        _dense(aa[0]),
        _dense(bb[0]),
        _dense(aa[1]),
        _dense(bb[1]),
        perm.contiguous(),
        experts.contiguous(),
        post.contiguous(),
        ids.contiguous(),
        enabled.contiguous(),
        count if device_count else None,
        scratch,
        t * topk,
        topk,
        l,
        e,
        k,
        rank,
        n,
        raw,
        experts.shape[1],
        blocks,
        bm,
        min(512, triton.next_power_of_2(n)),
        512,
        workers,
        add,
        active,
        device_count,
        num_warps=4,
        num_stages=1,
        enable_auto_bind_sub_block=False,
        **DISABLE_AUTO_BLOCKIFY,
    )


def _launch_cube(
    output,
    x,
    aa,
    bb,
    weights,
    perm,
    experts,
    post,
    ids,
    count,
    enabled,
    bm,
    active,
    weighted,
    offset,
    add,
):
    t, topk = weights.shape
    p = t * topk
    l, e, rank, k = aa[0].shape
    n = bb[0].shape[2]
    if (
        len(aa) == 2
        and not weighted
        and bb[1].shape[2] == n
        and offset == 0
        and output.shape[2] == 2 * n
        and output.is_contiguous()
        and output.data_ptr() % 32 == 0
    ):
        workers = _mixed_workers(output.device.index)
        if workers:
            return _launch_mixed(
                output,
                x,
                aa,
                bb,
                perm,
                experts,
                post,
                ids,
                count,
                enabled,
                bm,
                active,
                workers,
                add,
            )
    blocks = triton.cdiv(perm.shape[1], bm)
    groups = active * blocks
    rows = groups * bm
    dev = output.device
    opts = dict(num_warps=4, num_stages=1, **DISABLE_AUTO_BLOCKIFY)
    codes = torch.empty((groups + active, 4), dtype=torch.int64, device=dev)
    pairs = torch.empty(rows, dtype=torch.int64, device=dev)
    packed = torch.empty((rows, k), dtype=x.dtype, device=dev)
    rows_per_tile = bm // 2
    row_grid = (rows // rows_per_tile,)
    device_count = count.device.type != "cpu"
    _pack_routes[row_grid](
        _dense(x),
        perm.contiguous(),
        experts.contiguous(),
        post.contiguous(),
        ids.contiguous(),
        enabled.contiguous(),
        count if device_count else None,
        codes,
        pairs,
        packed,
        p,
        perm.shape[1],
        experts.shape[1],
        l,
        e,
        bm,
        rows_per_tile,
        k,
        1 if weighted else topk,
        device_count,
        groups,
        **opts,
    )

    # Write equal-width slices together. Weighted expansion needs FP32 until
    # scatter applies the route weight, so retain a single-slice workspace there.
    batch = (
        2 if len(bb) == 2 and bb[0].shape[2] == bb[1].shape[2] and not weighted else 1
    )
    delta = torch.empty(
        rows * batch * max(b.shape[2] for b in bb),
        dtype=torch.float32 if weighted else x.dtype,
        device=dev,
    )
    weights = weights.contiguous()
    workers = min(8, blocks)
    for first in range(0, len(aa), batch):
        a, b = _dense(aa[first]), _dense(bb[first])
        a1, b1 = (
            (_dense(aa[first + 1]), _dense(bb[first + 1])) if batch == 2 else (a, b)
        )
        n = b.shape[2]
        _project[(active * workers, batch)](
            packed,
            a,
            b,
            a1,
            b1,
            delta,
            codes,
            k,
            rank,
            n,
            bm,
            min(512, triton.next_power_of_2(n)),
            512,
            batch,
            workers,
            blocks,
            groups,
            **opts,
        )
        n *= batch
        y = output[:, :, offset : offset + n]
        direct = (
            y.stride(2) == 1
            and y.stride(0) == topk * y.stride(1)
            and y.stride(1) % 16 == 0
            and y.storage_offset() % 16 == 0
        )
        # Misaligned output rows can share a DMA block with neighboring rows.
        target = (
            y.view(p, n)
            if direct
            else y.clone(memory_format=torch.contiguous_format).view(p, n)
        )
        _scatter[row_grid](
            delta,
            target,
            pairs,
            codes,
            weights,
            n,
            target.stride(0),
            triton.next_power_of_2(n),
            weighted,
            add,
            bm,
            rows_per_tile,
            **opts,
        )
        if not direct:
            y.copy_(target.view(t, topk, n))
        offset += n


def _ascend_launch(output, *projection_args):
    with runtime.torch_device_fn.device(output.device):
        return _launch_impl(output, *projection_args)


def _launch_impl(
    output,
    x,
    a_list,
    b_list,
    weights,
    sorted_ids,
    experts,
    padded_count,
    mapping,
    ids,
    active_count,
    enabled,
    block_m,
    active_groups,
    weighted,
    sharded,
    offset,
    add_inputs,
):
    # 910B requires dense tiles for arbitrary user views. Preserve row padding
    # in disjoint accumulator rows, then copy back only the public slice.
    sorted_mode = sorted_ids is not None
    pairs = weights.numel()
    if not (sorted_mode or sharded) and not _needs_staged(
        output, x, a_list, b_list, offset, pairs
    ):
        if (
            pairs == 1
            and len(a_list) == 1
            and offset == 0
            and _COMPILED_LAUNCH_HAS_CONSTEXPRS
        ):
            return _decode_single(
                output,
                x,
                a_list[0],
                b_list[0],
                weights,
                experts,
                mapping,
                enabled,
                weighted,
                add_inputs,
            )
        return _decode(
            output,
            x,
            a_list,
            b_list,
            weights,
            experts,
            mapping,
            enabled,
            offset,
            weighted,
            add_inputs,
        )

    if (
        sorted_mode
        and not sharded
        and _use_cube(
            output, a_list, b_list, weights, sorted_ids, block_m, active_groups
        )
    ):
        return _launch_cube(
            output,
            x,
            a_list,
            b_list,
            weights,
            sorted_ids,
            experts,
            padded_count,
            ids,
            active_count,
            enabled,
            block_m,
            active_groups,
            weighted,
            offset,
            add_inputs,
        )
    device, dtype = output.device, output.dtype
    tokens, topk = weights.shape
    slices = len(a_list)
    loras, n_experts, rank, _ = a_list[0].shape
    small = not (sorted_mode or sharded) and rank <= 64 and pairs * rank <= 1024
    experts, mapping, enabled = (t.contiguous() for t in (experts, mapping, enabled))
    if sorted_mode:
        codes = torch.zeros((pairs, 4), dtype=torch.int64, device=device)
        if sorted_ids.shape[1] and active_groups:
            device_count = active_count.device.type != "cpu"
            _launch_tiles(
                _sorted_routes,
                triton.cdiv(sorted_ids.shape[1], block_m) * active_groups,
                (
                    codes,
                    ids.contiguous(),
                    enabled,
                    sorted_ids.contiguous(),
                    experts,
                    padded_count.contiguous(),
                    active_count if device_count else None,
                ),
                (
                    pairs,
                    loras,
                    n_experts,
                    sorted_ids.shape[1],
                    experts.shape[1],
                    block_m,
                    device_count,
                ),
            )
    else:
        codes = None
    x = x.contiguous()
    weights = weights.contiguous()
    rank_pitch = triton.cdiv(rank, 32) * 32
    # Collectives read inactive rows as well. Local expansion only reads live
    # rows after their shrink projection has written the entire logical rank.
    allocate_cache = torch.zeros if sharded else torch.empty
    cache = allocate_cache(
        (slices, pairs, rank_pitch),
        dtype=torch.float32 if small else dtype,
        device=device,
    )

    def project(source, weight, dest, factor, scale, add, rounded):
        n, k = weight.shape[2:]
        bn, bk = 32, 64
        _launch_tiles(
            _project_rows,
            pairs * triton.cdiv(n, bn),
            (
                source,
                weight.contiguous(),
                dest,
                codes,
                mapping,
                experts,
                enabled,
                weights,
            ),
            (
                topk,
                loras,
                n_experts,
                k,
                n,
                source.stride(0),
                dest.stride(0),
                sorted_mode,
                factor,
                scale,
                add,
                rounded,
                bn,
                bk,
            ),
        )

    for s, a in enumerate(a_list):
        project(x, a, cache[s], 1 if weighted else topk, False, False, False)
    if sharded:
        full_rank = b_list[0].shape[-1]
        send = cache[..., :rank].contiguous().view(slices, tokens, topk, rank)
        cache = _tp_exchange(send, full_rank).view(slices, pairs, full_rank)
    for s, b in enumerate(b_list):
        n = b.shape[2]
        if not n:
            continue
        y = output[:, :, offset : offset + n]
        if (
            y.stride(2) == 1
            and y.stride(0) == topk * y.stride(1)
            and y.stride(1) % 16 == 0
            and y.storage_offset() % 16 == 0
            and n % 16 == 0
        ):
            project(cache[s], b, y.view(pairs, n), 1, weighted, add_inputs, not small)
            offset += n
            continue
        pitch = triton.cdiv(n, 32) * 32
        # A slice can begin on any channel and the public row stride may be odd.
        # Keep stores from different programs on disjoint physical blocks.
        target = torch.empty((pairs, pitch), dtype=dtype, device=device)
        view = target[:, :n].view(tokens, topk, n)
        view.copy_(y)
        project(cache[s], b, target, 1, weighted, add_inputs, not small)
        y.copy_(view)
        offset += n
