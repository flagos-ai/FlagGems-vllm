# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Stable expert routing and activation permutation for Ascend NPUs."""

import os
import struct
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl
from triton.language.extra.cann import extension as al

from flaggems_vllm.ops.moe_permute import (
    _dense,
    _fused,
    _maps,
    _reserve_native_fields,
    _route,
    _scan,
)
from flaggems_vllm.ops.moe_permute import moe_permute as _general_permute

_fused_kernel = _fused.jit_function
_maps_kernel = _maps.jit_function
_scan_kernel = _scan.jit_function


@triton.jit(do_not_specialize=["rows", "width", "topk", "experts", "local"])
def _small(
    X,
    SCALE,
    IDS,
    MAP,
    Y,
    SCALE_OUT,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    rows,
    width,
    topk,
    experts,
    local,
    S: tl.constexpr,
    BR: tl.constexpr,
    BH: tl.constexpr,
    BS: tl.constexpr,
):
    _fused_kernel(
        X,
        SCALE,
        IDS,
        MAP,
        Y,
        SCALE_OUT,
        INV,
        PERM,
        OFF,
        KEYS,
        ORDER,
        MAPPED,
        rows,
        width,
        topk,
        experts,
        local,
        MAP is not None,
        S,
        BR,
        BH,
        BS,
    )


@triton.jit(do_not_specialize=["rows", "experts", "blocks", "bins"])
def _count_tiles(IDS, MAP, COUNTS, rows, experts, blocks, bins):
    for tile in range(tl.program_id(0), blocks * bins, tl.num_programs(0)):
        expert = tile // blocks
        row = (tile % blocks) * 1024 + tl.arange(0, 1024)
        key = _route(IDS, MAP, row, rows, experts, MAP is not None)
        tl.store(COUNTS + tile, tl.sum(((row < rows) & (key == expert)).to(tl.int32)))


@triton.jit(do_not_specialize=["rows", "experts"])
def _rank_tiles(IDS, MAP, RANK, rows, experts):
    # Each program owns eight consecutive ranks. Splitting the writes by
    # expert instead races on CANN's masked contiguous read/modify/write.
    for tile in range(tl.program_id(0), tl.cdiv(rows, 8), tl.num_programs(0)):
        row = tile * 8 + tl.arange(0, 8)
        other = (tile // 128) * 1024 + tl.arange(0, 1024)
        key = _route(IDS, MAP, row, rows, experts, MAP is not None)
        keys = _route(IDS, MAP, other, rows, experts, MAP is not None)
        before = (other[None, :] < row[:, None]) & (keys[None, :] == key[:, None])
        tl.store(RANK + row, tl.sum(before.to(tl.int32), 1), row < rows)


@triton.jit(do_not_specialize=["rows", "local", "blocks"])
def _map_tiles(
    IDS,
    MAP,
    RANK,
    PREFIX,
    CHUNK_PREFIX,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    rows,
    E: tl.constexpr,
    local,
    blocks,
    SCAN: tl.constexpr,
    HIER: tl.constexpr,
):
    _maps_kernel(
        IDS,
        MAP,
        RANK,
        PREFIX,
        CHUNK_PREFIX,
        INV,
        PERM,
        OFF,
        KEYS,
        ORDER,
        MAPPED,
        rows,
        E,
        local,
        blocks,
        MAP is not None,
        SCAN,
        HIER,
        256,
    )


@triton.jit(do_not_specialize=["rows", "width", "topk", "tiles_per_row"])
def _gather_rows(
    X, Y, PERM, rows, width, topk, tiles_per_row, SCALE: tl.constexpr, B: tl.constexpr
):
    # A physical program can own multiple row tiles. CANN limits the product
    # of the grid dimensions to 65535, even for masked-off EP rows.
    for tile in range(tl.program_id(0), rows * tiles_per_row, tl.num_programs(0)):
        row = tile // tiles_per_row
        src = tl.load(PERM + row)
        col = (tile % tiles_per_row) * B + tl.arange(0, B)
        if SCALE or src < rows:
            token = tl.minimum(src, rows - 1) // topk
            value = tl.load(X + token.to(tl.int64) * width + col, col < width, other=0)
            tl.store(Y + row.to(tl.int64) * width + col, value, col < width)


def _copy_rows(x, y, perm, rows, width, topk, scale):
    if width:
        block = min(2048, triton.next_power_of_2(width))
        tiles = triton.cdiv(width, block)
        _gather_rows[(min(4096, rows * tiles),)](
            x, y, perm, rows, width, topk, tiles, scale, block
        )


def launch(
    x,
    out,
    ids,
    mapping,
    ws,
    scratch,
    scale,
    scale_out,
    *,
    rows,
    row_bytes,
    scale_bytes,
    topk,
    experts,
    local,
):
    bins = 2 * experts + 1 if mapping is not None else experts + 1
    inv, perm, offsets = (
        ws.inv_permuted_idx,
        ws.permuted_idx,
        ws.expert_first_token_offset,
    )
    keys = scratch.permuted_experts_id if scratch is not None else None
    order = scratch.sorted_row_idx if scratch is not None else None
    mapped = scratch.topk_ids_for_sort if scratch is not None else None
    x, y = triton.reinterpret(x, tl.uint8), triton.reinterpret(out, tl.uint8)
    if rows <= 1024 and local < 65535 and row_bytes <= 32768 and scale_bytes <= 8192:
        _small[(max(rows, local + 1),)](
            x,
            scale,
            ids,
            mapping,
            y,
            scale_out,
            inv,
            perm,
            offsets,
            keys,
            order,
            mapped,
            rows,
            row_bytes,
            topk,
            experts,
            local,
            scale_bytes,
            triton.next_power_of_2(rows),
            triton.next_power_of_2(max(1, row_bytes)),
            triton.next_power_of_2(max(1, scale_bytes)),
        )
        return
    blocks = triton.cdiv(rows, 1024)
    n = bins * blocks
    _count_tiles[(min(n, 4096),)](ids, mapping, ws.counts, rows, experts, blocks, bins)
    _rank_tiles[(min(triton.cdiv(rows, 8), 4096),)](
        ids, mapping, ws.rank, rows, experts
    )
    # The 32768-element scan used on CUDA exceeds the 910B unified buffer.
    scan = min(4096, triton.next_power_of_2(n))
    chunks = triton.cdiv(n, scan)
    _scan_kernel[(chunks,)](ws.counts, ws.prefix, ws.sums, n, scan)
    if chunks > 1:
        _scan_kernel[(1,)](
            ws.sums,
            ws.chunk_prefix,
            ws.scan_total,
            chunks,
            triton.next_power_of_2(chunks),
        )
    _map_tiles[(triton.cdiv(max(rows, local + 1), 256),)](
        ids,
        mapping,
        ws.rank,
        ws.prefix,
        ws.chunk_prefix,
        inv,
        perm,
        offsets,
        keys,
        order,
        mapped,
        rows,
        experts,
        local,
        blocks,
        scan,
        chunks > 1,
    )
    _copy_rows(x, y, perm, rows, row_bytes, topk, False)
    _copy_rows(scale, scale_out, perm, rows, scale_bytes, topk, True)


@triton.jit
def _cast_fp8(IDS, OUT, N, K, SI0, SI1, SO0, SO1, M: tl.constexpr, BIAS: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    row, col = i // K, i % K
    bits = tl.load(IDS + row * SI0 + col * SI1, i < N, other=0).to(tl.int32)
    exponent = (bits & 127) >> M
    significand = (1 << M) | (bits & ((1 << M) - 1))
    shift = exponent - BIAS - M
    mag = (significand << tl.maximum(shift, 0)) >> tl.maximum(-shift, 0)
    value = tl.where(bits >= 128, -mag, mag)
    # Match the NPU host's PyTorch int32 conversion for NaN and signed infinities.
    if M == 3:
        value = tl.where((bits & 127) == 127, 0, value)
    else:
        limit = tl.where(bits >= 128, -2147483648, 2147483647)
        value = tl.where(exponent == 31, tl.where((bits & 3) == 0, limit, 0), value)
    tl.store(OUT + row * SO0 + col * SO1, value, i < N)


def cast_fp8_ids(ids, scratch):
    # 910B stores both FP8 formats but cannot cast their routes with aclnnCast.
    if scratch is not None:
        out = scratch.topk_ids_int32[: ids.numel()].view_as(ids)
    elif _dense(ids):
        out = torch.empty_strided(
            ids.shape, ids.stride(), device=ids.device, dtype=torch.int32
        )
    else:
        out = torch.empty(ids.shape, device=ids.device, dtype=torch.int32)
    if ids.numel():
        mantissa, bias = (3, 7) if ids.dtype == torch.float8_e4m3fn else (2, 15)
        _cast_fp8[(triton.cdiv(ids.numel(), 256),)](
            triton.reinterpret(ids, tl.uint8),
            out,
            ids.numel(),
            ids.shape[1],
            *ids.stride(),
            *out.stride(),
            mantissa,
            bias,
        )
    return out


# A compiled launch accepts new tensor pointers on the caller's current stream.
# Only code and launch geometry are cached. Route, activation and output storage
# always belong to this invocation or its explicitly supplied vLLM scratch.
_raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)
if _raw_stream is None:
    _raw_stream = torch_npu._C._npu_getCurrentRawStream


def _native_call(compiled, args, parameters, grid, positions):
    # The FlagTree 3.5 Ascend SIMD launcher uses an FFTS control address, two
    # optional workspaces, signature arguments and three logical grid sizes.
    # Other compiler ABIs and instrumented kernels use their own launcher.
    if triton.__version__ != "3.5.1":
        return None
    try:
        from triton.backends.ascend import utils
    except ImportError:
        return None

    m = compiled.metadata
    if (
        not getattr(m, "arch", "").startswith("Ascend910B")
        or getattr(m, "mix_mode", None) != "aiv"
        or getattr(m, "force_simt_only", False)
        or getattr(m, "debug", False)
        or getattr(m, "debug_enabled", False)
        or getattr(m, "instrumentation_mode", "")
        or getattr(m, "lock_num", 0) > 0
        or getattr(m, "workspace_size", 0) > 0
        or getattr(compiled.run, "compile_only", False)
        or getattr(compiled.run, "enable_msprof_register_tensor", False)
        or any(
            os.getenv(k, "").lower() in ("1", "true")
            for k in ("TRITON_DEVICE_PRINT", "TRITON_ENABLE_SANITIZER")
        )
        or os.getenv("TRITON_ENABLE_TASKQUEUE", "true").lower() not in ("true", "1")
    ):
        return None
    mod = _host_module()
    if mod is None or not hasattr(mod, "call_plan"):
        return None
    ffts = utils.triton_support_ffts()
    packed = bytearray(24 if ffts else 16)
    fields = []
    for name, ty in compiled.src.signature.items():
        i = compiled.src.fn.arg_names.index(name)
        if (
            ty == "constexpr"
            or i in compiled.src.constants
            or name in compiled.src.constants
        ):
            continue
        if ty.startswith("*") and i < len(args):
            packed.extend(bytes(-len(packed) % 8))
            fields.append((len(packed), positions[i]))
            packed.extend(bytes(8))
        elif ty in ("i32", "u32") and i >= len(args):
            packed.extend(struct.pack("=I", parameters[i - len(args)]))
        else:
            return None
    packed.extend(struct.pack("=III", *grid))
    packed.extend(bytes(-len(packed) % 8))
    if getattr(m, "enable_auto_blockify", None) is not False:
        return None
    return mod.call_plan(compiled.function, grid[0], ffts, bytes(packed), fields)


class _Launch:
    def __init__(self, kernel, grid, parameters, word_args=()):
        self.kernel = kernel
        self.grid = (grid, 1, 1)
        self.parameters = parameters
        self.word_args = word_args
        self.runner = None
        self.direct = None
        self.native = None

    def __call__(self, stream, *args):
        if self.runner is not None:
            self.runner(*args, *self.parameters, stream=stream)
        else:
            typed = list(args)
            for i in self.word_args:
                typed[i] = triton.reinterpret(typed[i], tl.uint32)
            options = {}
            if triton.__version__ == "3.5.1":
                # The kernels distribute tiles explicitly over vector cores.
                # vLLM can enable a second mapping pass globally on import.
                options["enable_auto_blockify"] = False
            compiled = self.kernel[self.grid](*typed, *self.parameters, **options)
            self.runner = compiled[self.grid]
            # Preserve the installed launcher's queue, workspace and profiler
            # handling. Its standard ABI accepts aligned, validated NPU addresses.
            callback = getattr(compiled, "run", None)
            if (
                triton.__version__ == "3.5.1"
                and callback is not None
                and getattr(callback, "launch", None) is not None
                and not getattr(callback, "compile_only", False)
                and not getattr(callback, "enable_msprof_register_tensor", False)
                and not getattr(compiled.metadata, "debug_enabled", False)
            ):
                header = (
                    *self.grid,
                    None,
                    compiled.function,
                    compiled.packed_metadata,
                    None,
                    None,
                    None,
                )
                self.direct = (
                    callback.launch,
                    header + (None,) * len(args) + self.parameters,
                )
                positions = (
                    (2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14)
                    if self.kernel is _sort_plan
                    else (
                        (0, 1, 4, 5, 13, 14, 6, 7, 8, 9, 10, 2, 3)
                        if self.kernel in (_expert_merge, _merge_input_blocks)
                        else tuple(range(len(args)))
                    )
                )
                self.native = _native_call(
                    compiled, args, self.parameters, self.grid, positions
                )


@triton.jit
def _mapped_keys(IDS, MAP, lane, rows, experts, BM: tl.constexpr):
    ids = tl.load(IDS + lane, lane < rows, other=0).to(tl.int32)
    if MAP is not None:
        ex = tl.arange(0, BM)
        table = tl.load(MAP + ex, ex < experts, other=-1)
        valid = (ids >= 0) & (ids < experts)
        mapped = tl.gather(
            table.to(tl.float32, bitcast=True),
            tl.minimum(tl.maximum(ids, 0), BM - 1),
            0,
        ).to(tl.int32, bitcast=True)
        keys = tl.where(valid, tl.where(mapped == -1, experts + ids, mapped), experts)
    else:
        keys = ids
    return ids, keys


@triton.jit
def _lower_bounds(sorted_codes, targets, B: tl.constexpr):
    # Parallel lower_bound in UB, including the one-past-the-end position.
    pos = tl.full(targets.shape, 0, tl.int32)
    for i in tl.static_range(B.bit_length()):
        step = B >> i
        j = pos + step
        code = tl.gather(sorted_codes.to(tl.float32), tl.minimum(j - 1, B - 1), 0)
        pos += tl.where((j <= B) & (code < targets), step, 0)
    return pos


@triton.jit(do_not_specialize=["rows", "experts", "local"])
def _sort_plan(
    IDS,
    MAP,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    CAST,
    PACKED,
    COUNTS,
    rows,
    experts,
    local,
    B: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BY_BLOCK: tl.constexpr = False,
):
    for block in range(tl.program_id(0), tl.cdiv(rows, B), tl.num_programs(0)):
        i = tl.arange(0, B)
        lane = block * B + i
        ids, keys = _mapped_keys(IDS, MAP, lane, rows, experts, BM)
        if CAST is not None:
            tl.store(CAST + lane, ids, lane < rows)
        if MAPPED is not None and MAP is not None:
            tl.store(MAPPED + lane, keys, lane < rows)
        # The secondary key is the original lane. Packed integers in these tiles
        # are exactly representable in FP32, including the padding sentinel.
        limit = 2 * experts if MAP is not None else experts
        unusual = tl.sum(((lane < rows) & ((keys < 0) | (keys >= limit))).to(tl.int32))
        safe_key = tl.maximum(0, tl.minimum(limit - 1, keys))
        codes = (tl.where(lane < rows, safe_key, 2 * experts + 1) * B + i).to(
            tl.float32
        )
        ordered = al.sort(codes, descending=False).to(tl.int32)
        bins = tl.arange(0, BN)
        lower = _lower_bounds(ordered, bins * B, B)
        # Each row of the directory holds local lower bounds, including empty bins.
        tl.store(COUNTS + block * BN + bins, lower)
        blocks = tl.cdiv(rows, B)
        flag_offset = blocks * BN if BY_BLOCK else 2 * blocks * BN
        tl.store(COUNTS + flag_offset + block, unusual)
        if not BY_BLOCK:
            # Gathers by expert use a second, eight-column tiled directory.
            group: tl.constexpr = 8 if BN >= 8 else BN
            tiled = ((bins // group) * blocks + block) * group + bins % group
            tl.store(COUNTS + blocks * BN + tiled, lower)
        tl.store(PACKED + lane, ordered, lane < rows)
        if BY_BLOCK:
            # The (expert, source lane) key is unique, including tied experts.
            # Its position in this already sorted UB tile is the local inverse.
            inv_local = _lower_bounds(ordered, codes, B)
        else:
            src = ordered % B
            inv_local = al.sort((src * B + i).to(tl.float32)).to(tl.int32) % B
        tl.store(
            PACKED + tl.cdiv(rows, 8) * 8 + lane, safe_key * B + inv_local, lane < rows
        )


@triton.jit
def _copy_matrix(X, Y, token, start, length, W: tl.constexpr):
    c = tl.arange(0, triton.next_power_of_2(W))
    for j in range(length):
        src_row = al.get_element(token, (j,))
        value = tl.load(X + src_row * W + c, c < W, other=0)
        tl.store(Y + (start + j) * W + c, value, c < W)


@triton.jit
def _signed_route(IDS, MAP, lane, rows, experts):
    key = tl.load(IDS + lane, lane < rows, other=0).to(tl.int32)
    if MAP is not None:
        valid = (key >= 0) & (key < experts)
        lookup = tl.minimum(tl.maximum(key, 0), experts - 1)
        value = tl.load(MAP + lookup)
        key = tl.where(valid, tl.where(value == -1, experts + key, value), experts)
    return key


@triton.jit
def _rank_unbounded(
    X,
    S,
    IDS,
    MAP,
    Y,
    DS,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    CAST,
    rows,
    experts,
    local,
    W: tl.constexpr,
    K: tl.constexpr,
    SW: tl.constexpr,
    SERIAL: tl.constexpr = False,
):
    # Noncanonical signed IDs still have ordinary stable-sort semantics. Rank
    # them by signed comparisons, without using a route value as an address.
    pid = tl.program_id(0)
    workers = tl.num_programs(0)
    first_row = pid
    first_expert = pid
    if SERIAL:
        first_row = tl.where(pid == 0, 0, rows)
        first_expert = tl.where(pid == 0, 0, local + 1)
        workers = 1
    step: tl.constexpr = 256
    cols = tl.arange(0, triton.next_power_of_2(W))
    for origin in range(first_row, rows, workers):
        label = _signed_route(IDS, MAP, origin, rows, experts)
        dest = 0
        for tile in range(tl.cdiv(rows, step)):
            j = tile * step + tl.arange(0, step)
            other = _signed_route(IDS, MAP, j, rows, experts)
            first = (other < label) | ((other == label) & (j < origin))
            dest += tl.sum((first & (j < rows)).to(tl.int32))
        tl.store(INV + origin, dest)
        if MAPPED is not None:
            tl.store(MAPPED + origin, label)
        if CAST is not None:
            tl.store(CAST + origin, tl.load(IDS + origin).to(tl.int32))
        active = (MAP is None) | (label < local)
        tl.store(PERM + dest, tl.where(active, origin, rows))
        if KEYS is not None:
            tl.store(KEYS + dest, label)
            tl.store(ORDER + dest, origin)
        if active:
            val = tl.load(X + (origin // K) * W + cols, cols < W, other=0)
            tl.store(Y + dest * W + cols, val, cols < W)
        if SW:
            sc = tl.arange(0, triton.next_power_of_2(SW))
            token = tl.where(active, origin, rows - 1) // K
            val_s = tl.load(S + token * SW + sc, sc < SW, other=0)
            tl.store(DS + dest * SW + sc, val_s, sc < SW)
    for e in range(first_expert, local + 1, workers):
        offset = 0
        for tile in range(tl.cdiv(rows, step)):
            j = tile * step + tl.arange(0, step)
            key_j = _signed_route(IDS, MAP, j, rows, experts)
            offset += tl.sum(((j < rows) & (key_j < e)).to(tl.int32))
        tl.store(OFF + e, offset.to(tl.int64))


@triton.jit(do_not_specialize=["rows", "local", "blocks"])
def _expert_merge(
    X,
    S,
    Y,
    DS,
    PACKED,
    LO,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    IDS,
    MAP,
    rows,
    local,
    blocks,
    W: tl.constexpr,
    K: tl.constexpr,
    EP: tl.constexpr,
    SW: tl.constexpr,
    B: tl.constexpr,
    BN: tl.constexpr,
    G: tl.constexpr,
    BG: tl.constexpr,
    P: tl.constexpr,
    Q: tl.constexpr,
    E: tl.constexpr,
    USE_CACHE: tl.constexpr,
    SOURCE_COPY: tl.constexpr,
):
    flag_block = tl.arange(0, G)
    flags = tl.load(LO + 2 * blocks * BN + flag_block, flag_block < blocks, other=0)
    if tl.max(flags) > 0:
        _rank_unbounded(
            X,
            S,
            IDS,
            MAP,
            Y,
            DS,
            INV,
            PERM,
            OFF,
            KEYS,
            ORDER,
            None,
            None,
            rows,
            E,
            local,
            W,
            K,
            SW,
        )
    else:
        domains = 2 * E if EP else E
        bulk_tail: tl.constexpr = EP and KEYS is None and E >= 64
        jobs = blocks + local * P + (40 if bulk_tail else domains - local)
        for pid in range(tl.program_id(0), jobs, tl.num_programs(0)):
            scatter: tl.constexpr = (
                SOURCE_COPY
                and not EP
                and W >= 256
                and (K == 2 or K == 4 or K == 8 or (K == 6 and (W >= 2048 or E <= 16)))
            )
            if pid < blocks:
                # sum(lower[b,e]) is the global starting position of expert e.
                bins = tl.arange(0, BN)
                total = tl.full((BN,), 0, tl.int32)
                before = tl.full((BN,), 0, tl.int32)
                for chunk in range(tl.cdiv(blocks, BG)):
                    b = chunk * BG + tl.arange(0, BG)
                    entry = tl.load(
                        LO + b[:, None] * BN + bins[None, :],
                        b[:, None] < blocks,
                        other=0,
                    )
                    total += tl.sum(entry, 0)
                    before += tl.sum(tl.where(b[:, None] < pid, entry, 0), 0)
                end = tl.gather(before.to(tl.float32), (bins + 1) % BN, 0).to(tl.int32)
                end = tl.where(bins + 1 == BN, pid * B, end)
                shift = total + end - before - tl.load(LO + pid * BN + bins)
                i = tl.arange(0, B)
                lane = pid * B + i
                desc = tl.load(
                    PACKED + tl.cdiv(rows, 8) * 8 + lane, lane < rows, other=0
                )
                inverse = desc % B + tl.gather(shift.to(tl.float32), desc // B, 0).to(
                    tl.int32
                )
                tl.store(INV + lane, inverse, lane < rows)
                if scatter:
                    col = tl.arange(0, triton.next_power_of_2(W))
                    origin = pid * B
                    end = tl.minimum(rows, origin + B)
                    first = tl.cdiv(origin, K)
                    last = end // K
                    for token in range(first, last):
                        value = tl.load(X + token * W + col, col < W, other=0)
                        for route_i in tl.static_range(K):
                            dest = al.get_element(
                                inverse, (token * K + route_i - origin,)
                            )
                            tl.store(Y + dest * W + col, value, col < W)
                    if B % K:
                        for within in range(tl.minimum(first * K, end) - origin):
                            dest = al.get_element(inverse, (within,))
                            tl.store(
                                Y + dest * W + col,
                                tl.load(X + (origin // K) * W + col, col < W, other=0),
                                col < W,
                            )
                        for within in range(
                            tl.maximum(first, last) * K - origin, end - origin
                        ):
                            dest = al.get_element(inverse, (within,))
                            tl.store(
                                Y + dest * W + col,
                                tl.load(X + last * W + col, col < W, other=0),
                                col < W,
                            )
                if pid == 0:
                    tl.store(OFF + bins, total.to(tl.int64), bins <= local)
                    if (not EP) and local == BN:
                        tl.store(OFF + local, rows.to(tl.int64))
            elif bulk_tail and pid >= blocks + local * P:
                # All non-local forward indices have the same vLLM sentinel.
                # Partition this contiguous tail across cores; inverse ranks
                # above still include the stable order of every non-local row.
                b_tail = tl.arange(0, G)
                begin = tl.sum(
                    tl.load(LO + b_tail * BN + local, b_tail < blocks, other=0)
                )
                worker = pid - blocks - local * P
                for tile in range(worker, tl.cdiv(rows - begin, 128), 40):
                    tail = begin + tile * 128 + tl.arange(0, 128)
                    tl.store(
                        PERM + tail, tl.full((128,), 0, tl.int32) + rows, tail < rows
                    )
                    if SW:
                        sc_tail = tl.arange(0, triton.next_power_of_2(SW))
                        last = tl.load(
                            S + ((rows - 1) // K) * SW + sc_tail, sc_tail < SW, other=0
                        )
                        tl.store(
                            DS + tail[:, None] * SW + sc_tail[None, :],
                            last[None, :],
                            (tail[:, None] < rows) & (sc_tail[None, :] < SW),
                        )
            else:
                task = pid - blocks
                e = tl.where(task < local * P, task // P, local + task - local * P)
                stripe = tl.where(task < local * P, task % P, 0)
                stripes = tl.where(task < local * P, P, 1)
                b = tl.arange(0, G)
                group: tl.constexpr = 8 if BN >= 8 else BN
                v = tl.arange(0, G * group)
                table = LO + blocks * BN
                data_lo = tl.load(
                    table + (e // group) * blocks * group + v,
                    v < blocks * group,
                    other=0,
                )
                data_hi = tl.load(
                    table + (((e + 1) % BN) // group) * blocks * group + v,
                    v < blocks * group,
                    other=0,
                )
                lo = tl.gather(data_lo.to(tl.float32), b * group + e % group, 0).to(
                    tl.int32
                )
                hi = tl.gather(
                    data_hi.to(tl.float32), b * group + (e + 1) % group, 0
                ).to(tl.int32)
                if e + 1 == BN:
                    hi = tl.maximum(0, tl.minimum(rows - b * B, B))
                count = hi - lo
                ends = tl.cumsum(count)
                n = tl.sum(count)
                base = tl.sum(lo)
                starts = ends - count
                bias = b * B + lo - starts
                # Experts normally contribute a short consecutive run from each input
                # block. Stage those runs in UB once, then gather within UB for every
                # output row. Highly skewed experts retain the unbounded path.
                D: tl.constexpr = 16 if B <= 4 * E else 32
                CACHE: tl.constexpr = USE_CACHE and G * D <= 4096 and E >= 64
                if CACHE:
                    use_cache = (
                        (n > 0)
                        & (tl.max(count) <= D)
                        & ((not EP) | (KEYS is not None) | (e < local))
                    )
                    entries = tl.full((G * D,), 0, tl.float32)
                    if use_cache:
                        z = tl.arange(0, D)
                        indices = b[:, None] * B + lo[:, None] + z[None, :]
                        code_tile = tl.load(
                            PACKED + indices, z[None, :] < count[:, None], other=0
                        )
                        entries = tl.reshape(
                            (b[:, None] * B + code_tile % B).to(tl.float32), (G * D,)
                        )
                for chunk in range(stripe, tl.cdiv(n, Q), stripes):
                    j = chunk * Q + tl.arange(0, Q)
                    # Find the local sorted run containing each output, preserving the
                    # original input-block order at ties.
                    which = _lower_bounds(ends, tl.minimum(j, n - 1) + 1, G)
                    addr = j + tl.gather(bias.to(tl.float32), which, 0).to(tl.int32)
                    src = tl.full((Q,), 0, tl.int32)
                    if (not EP) or KEYS is not None or e < local:
                        if CACHE:
                            if use_cache:
                                head = tl.gather(starts.to(tl.float32), which, 0).to(
                                    tl.int32
                                )
                                pos = which * D + tl.minimum(j, n - 1) - head
                                src = tl.gather(entries, pos, 0).to(tl.int32)
                            else:
                                src = (addr // B) * B + tl.load(
                                    PACKED + addr, j < n, other=0
                                ) % B
                        else:
                            src = (addr // B) * B + tl.load(
                                PACKED + addr, j < n, other=0
                            ) % B
                    dst = base + j
                    tl.store(
                        PERM + dst, tl.where((not EP) | (e < local), src, rows), j < n
                    )
                    if KEYS is not None:
                        tl.store(KEYS + dst, tl.full((Q,), 0, tl.int32) + e, j < n)
                        tl.store(ORDER + dst, src, j < n)
                    if (not EP) or e < local:
                        if (not scatter) or SW:
                            # A single UB index lookup feeds both contiguous DMA
                            # copies, especially important for short scaled rows.
                            col = tl.arange(0, triton.next_power_of_2(W))
                            for idx in range(tl.minimum(Q, n - chunk * Q)):
                                token = al.get_element(src, (idx,)) // K
                                out_row = base + chunk * Q + idx
                                if not scatter:
                                    value = tl.load(
                                        X + token * W + col, col < W, other=0
                                    )
                                if SW:
                                    sc = tl.arange(0, triton.next_power_of_2(SW))
                                    scale = tl.load(
                                        S + token * SW + sc, sc < SW, other=0
                                    )
                                if not scatter:
                                    tl.store(Y + out_row * W + col, value, col < W)
                                if SW:
                                    tl.store(DS + out_row * SW + sc, scale, sc < SW)
                    elif SW:
                        sc = tl.arange(0, triton.next_power_of_2(SW))
                        last_scale = tl.load(
                            S + ((rows - 1) // K) * SW + sc, sc < SW, other=0
                        )
                        tl.store(
                            DS + dst[:, None] * SW + sc[None, :],
                            last_scale[None, :],
                            (j[:, None] < n) & (sc[None, :] < SW),
                        )


@triton.jit(do_not_specialize=["rows", "experts", "local"])
def _compact(
    X,
    S,
    IDS,
    MAP,
    Y,
    DS,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    CAST,
    rows,
    experts,
    local,
    K: tl.constexpr,
    W: tl.constexpr,
    B: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SW: tl.constexpr,
    Q: tl.constexpr,
):
    idx = tl.arange(0, B)
    ids, keys = _mapped_keys(IDS, MAP, idx, rows, experts, BM)
    limit = 2 * experts if MAP is not None else experts
    if tl.sum(((idx < rows) & ((keys < 0) | (keys >= limit))).to(tl.int32)) > 0:
        _rank_unbounded(
            X,
            S,
            IDS,
            MAP,
            Y,
            DS,
            INV,
            PERM,
            OFF,
            KEYS,
            ORDER,
            MAPPED,
            CAST,
            rows,
            experts,
            local,
            W,
            K,
            SW,
            B <= 64,
        )
        return
    code = tl.where(idx < rows, keys, 2 * experts + 1) * B + idx
    ordered = al.sort(code.to(tl.float32))
    if tl.program_id(0) == 0:
        bins = tl.arange(0, BN)
        offsets = _lower_bounds(ordered, bins * B, B)
        tl.store(OFF + bins, offsets.to(tl.int64), bins <= local)
    row = tl.program_id(0) * Q + tl.arange(0, Q)
    j = row % B
    src_code = tl.gather(code.to(tl.float32), j, 0)
    inv = _lower_bounds(ordered, src_code, B)
    sorted_code = tl.gather(ordered, j, 0).to(tl.int32)
    src = sorted_code % B
    key = sorted_code // B
    valid = row < rows
    active = valid & ((MAP is None) | (key < local))
    tl.store(INV + row, inv, valid)
    tl.store(PERM + row, tl.where(active, src, rows), valid)
    if KEYS is not None:
        tl.store(KEYS + row, key, valid)
        tl.store(ORDER + row, src, valid)
    if MAPPED is not None:
        tl.store(MAPPED + row, tl.gather(keys.to(tl.float32), j, 0).to(tl.int32), valid)
    if CAST is not None:
        tl.store(CAST + row, tl.load(IDS + row, valid, other=0).to(tl.int32), valid)
    if SW:
        sc = tl.arange(0, triton.next_power_of_2(SW))
        st = tl.where(active, src, rows - 1) // K
        value = tl.load(
            S + st[:, None] * SW + sc[None, :],
            valid[:, None] & (sc[None, :] < SW),
            other=0,
        )
        tl.store(
            DS + row[:, None] * SW + sc[None, :],
            value,
            valid[:, None] & (sc[None, :] < SW),
        )
    start = tl.program_id(0) * Q
    length = (
        tl.sum(active.to(tl.int32)) if MAP is not None else tl.minimum(Q, rows - start)
    )
    _copy_matrix(X, Y, src // K, start, length, W)


@triton.jit
def _merge_input_blocks(
    X,
    S,
    Y,
    DS,
    PACKED,
    COUNTS,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    IDS,
    MAP,
    rows,
    local,
    blocks,
    W: tl.constexpr,
    K: tl.constexpr,
    EP: tl.constexpr,
    SW: tl.constexpr,
    B: tl.constexpr,
    BN: tl.constexpr,
    G: tl.constexpr,
    BG: tl.constexpr,
    E: tl.constexpr,
    STEP: tl.constexpr,
):
    b = tl.arange(0, G)
    flags = tl.load(COUNTS + blocks * BN + b, b < blocks, other=0)
    if tl.max(flags) > 0:
        _rank_unbounded(
            X,
            S,
            IDS,
            MAP,
            Y,
            DS,
            INV,
            PERM,
            OFF,
            KEYS,
            ORDER,
            None,
            None,
            rows,
            E,
            local,
            W,
            K,
            SW,
        )
    else:
        bins = tl.arange(0, BN)
        lane = tl.arange(0, B)
        col = tl.arange(0, triton.next_power_of_2(W))
        for block in range(tl.program_id(0), blocks, tl.num_programs(0)):
            # An expert's global run starts after all smaller keys. Earlier
            # input blocks contribute the stable prefix within that expert.
            total = tl.full((BN,), 0, tl.int32)
            before = tl.full((BN,), 0, tl.int32)
            for chunk in range(tl.cdiv(blocks, BG)):
                other = chunk * BG + tl.arange(0, BG)
                entry = tl.load(
                    COUNTS + other[:, None] * BN + bins[None, :],
                    other[:, None] < blocks,
                    other=0,
                )
                total += tl.sum(entry, 0)
                before += tl.sum(tl.where(other[:, None] < block, entry, 0), 0)
            after = tl.gather(before.to(tl.float32), (bins + 1) % BN, 0).to(tl.int32)
            after = tl.where(bins + 1 == BN, block * B, after)
            bounds = tl.load(COUNTS + block * BN + bins)
            shift = total + after - before - bounds
            origin = block * B
            size = tl.minimum(B, rows - origin)
            valid = lane < size
            desc = tl.load(
                PACKED + tl.cdiv(rows, 8) * 8 + origin + lane, valid, other=0
            )
            inverse = desc % B + tl.gather(shift.to(tl.float32), desc // B, 0).to(
                tl.int32
            )
            tl.store(INV + origin + lane, inverse, valid)
            ordered = tl.load(PACKED + origin + lane, valid, other=0)
            source = origin + ordered % B
            # Each run is contiguous in both the sorted input tile and the
            # final index buffers, including the non-local public scratch.
            for expert in range(2 * E if EP else E):
                lo = al.get_element(bounds, (expert,))
                hi = al.get_element(bounds, ((expert + 1) % BN,))
                hi = tl.where(expert + 1 == BN, size, hi)
                count = hi - lo
                start = al.get_element(shift, (expert,)) + lo
                for tile in range(tl.cdiv(count, STEP)):
                    j = tile * STEP + tl.arange(0, STEP)
                    src = tl.gather(
                        source.to(tl.float32), tl.minimum(lo + j, B - 1), 0
                    ).to(tl.int32)
                    tl.store(
                        PERM + start + j,
                        tl.where((not EP) | (expert < local), src, rows),
                        j < count,
                    )
                    if KEYS is not None:
                        tl.store(ORDER + start + j, src, j < count)
                        tl.store(
                            KEYS + start + j,
                            expert + tl.full((STEP,), 0, tl.int32),
                            j < count,
                        )
            if EP:
                dest = lane + tl.gather(shift.to(tl.float32), ordered // B, 0).to(
                    tl.int32
                )
                live = al.get_element(bounds, (local,))
                for active_row in range(live):
                    token = al.get_element(source, (active_row,)) // K
                    target = al.get_element(dest, (active_row,))
                    value = tl.load(X + token * W + col, col < W, other=0)
                    tl.store(Y + target * W + col, value, col < W)
                    if SW:
                        sc = tl.arange(0, triton.next_power_of_2(SW))
                        scale = tl.load(S + token * SW + sc, sc < SW, other=0)
                        tl.store(DS + target * SW + sc, scale, sc < SW)
                if SW:
                    begin = al.get_element(total, (local,))
                    sc = tl.arange(0, triton.next_power_of_2(SW))
                    last_scale = tl.load(
                        S + ((rows - 1) // K) * SW + sc, sc < SW, other=0
                    )
                    for tile in range(block, tl.cdiv(rows - begin, 128), blocks):
                        tail_lane = begin + tile * 128 + tl.arange(0, 128)
                        tl.store(
                            DS + tail_lane[:, None] * SW + sc[None, :],
                            last_scale[None, :],
                            (tail_lane[:, None] < rows) & (sc[None, :] < SW),
                        )
            else:
                # Broadcast once per token. Top-K may straddle two source tiles.
                first = tl.cdiv(origin, K)
                last = (origin + size) // K
                for token in range(first, last):
                    value = tl.load(X + token * W + col, col < W, other=0)
                    for k in tl.static_range(K):
                        target = al.get_element(inverse, (token * K + k - origin,))
                        tl.store(Y + target * W + col, value, col < W)
                if B % K:
                    for j in range(tl.minimum(first * K - origin, size)):
                        target = al.get_element(inverse, (j,))
                        tl.store(
                            Y + target * W + col,
                            tl.load(X + (origin // K) * W + col, col < W, other=0),
                            col < W,
                        )
                    for j in range(tl.maximum(first, last) * K - origin, size):
                        target = al.get_element(inverse, (j,))
                        tl.store(
                            Y + target * W + col,
                            tl.load(X + last * W + col, col < W, other=0),
                            col < W,
                        )
            if block == 0:
                tl.store(OFF + bins, total.to(tl.int64), bins <= local)
                if not EP and local == BN:
                    tl.store(OFF + local, rows.to(tl.int64))


@lru_cache(2048)
def _schedule(device, rows, width, topk, experts, local, ep, sw, reuse, ids_dtype):
    power = triton.next_power_of_2
    if rows <= 2048:
        # A CTA owns whole contiguous groups of index words. In particular
        # only one CTA writes the offsets, even for a one-token decode.
        tile = max(8, power(rows))
        q = min(tile, max(8, power(triton.cdiv(rows, 40))))
        plan = _Launch(
            _compact,
            triton.cdiv(rows, q),
            (
                rows,
                experts,
                local,
                topk,
                width,
                tile,
                power(experts),
                power(local + 1),
                sw,
                q,
            ),
            (0, 4),
        )
        return plan, None, 0
    block = min(1024, max(128, power(triton.cdiv(rows, 40))))
    cache_runs = ep and reuse and width <= 128 and rows >= 65536
    if ep and width <= 128 and rows >= 65536:
        block = 2048
    blocks = triton.cdiv(rows, block)
    bins = power(2 * experts if ep else experts)
    by_block = (
        (
            rows >= 24576
            or (
                rows >= 4096
                and ep
                and reuse
                and experts >= 128
                and local * 16 <= experts
                and width >= 2048
            )
        )
        and topk in (6, 8)
        and (
            (not ep and not sw and 256 <= width <= 1024)
            or (
                ep
                and reuse
                and (width >= 1024 or (sw and width <= 128 and rows >= 65536))
            )
        )
    )
    plan = _Launch(
        _sort_plan,
        min(40, blocks),
        (rows, experts, local, block, power(experts), bins, by_block),
    )
    if by_block:
        merge = _Launch(
            _merge_input_blocks,
            min(40, blocks),
            (
                rows,
                local,
                blocks,
                width,
                topk,
                ep,
                sw,
                block,
                bins,
                power(blocks),
                min(8, power(blocks)),
                experts,
                64,
            ),
            (0, 2),
        )
        return plan, merge, blocks * bins + blocks
    stripes = max(1, min(8, triton.cdiv(40, local)))
    used_bins = 2 * experts if ep else experts
    q = 64
    merge = _Launch(
        _expert_merge,
        min(40, blocks + local * stripes + used_bins - local),
        (
            rows,
            local,
            blocks,
            width,
            topk,
            ep,
            sw,
            block,
            bins,
            power(blocks),
            min(8, power(blocks)),
            stripes,
            q,
            experts,
            cache_runs,
            True,
        ),
        (0, 2),
    )
    return plan, merge, 2 * blocks * bins + blocks


def _python_permute(
    hidden_states,
    a1q_scale,
    topk_ids,
    n_expert,
    n_local_expert=-1,
    expert_map=None,
    permuted_hidden_states=None,
    scratch=None,
):
    x, ids, scale, mapping = hidden_states, topk_ids, a1q_scale, expert_map
    t, h = x.shape
    k = ids.size(1)
    r = t * k
    local = n_expert if n_local_expert == -1 else n_local_expert
    device = x.device
    size = x.element_size()
    w = h * size // 4
    if (
        device.type != "npu"
        or device.index != torch.npu.current_device()
        or not (0 < r <= 131072 and 0 < local <= n_expert <= 512 and 0 < w <= 8192)
        or h * size % 16
        or x.is_conj()
        or x.is_neg()
        or x.storage_offset()
        or not x.is_contiguous()
        or x.dtype
        not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.uint8,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        )
        or not ids.is_contiguous()
        or ids.is_neg()
        or ids.storage_offset()
        or ids.device != device
        or ids.dtype not in (torch.int32, torch.int64)
        or ids.shape != (t, k)
        or permuted_hidden_states is not None
        or (
            mapping is not None
            and (
                mapping.dtype != torch.int32
                or not mapping.is_contiguous()
                or mapping.numel() < n_expert
                or mapping.is_neg()
                or mapping.storage_offset()
                or mapping.device != device
            )
        )
        or (
            scale is not None
            and (
                scale.ndim != 2
                or scale.shape[0] != t
                or not scale.is_contiguous()
                or scale.is_neg()
                or scale.storage_offset()
                or scale.device != device
                or scale.dtype != torch.float32
                or not 0 < scale.shape[1] <= 128
            )
        )
    ):
        return _general_permute(
            x,
            scale,
            ids,
            n_expert,
            n_local_expert,
            mapping,
            permuted_hidden_states,
            scratch,
        )
    sw = 0 if scale is None else scale.shape[1]
    sched = _schedule(
        device.index,
        r,
        w,
        k,
        n_expert,
        local,
        mapping is not None,
        sw,
        scratch is not None,
        ids.dtype == torch.int32,
    )
    out = x.new_empty((r, h))
    scale_out = scale.new_empty((r, sw)) if sw else None
    keys = order = mapped = cast = None
    if scratch is None:
        inv = ids.new_empty((r,), dtype=torch.int32)
        perm = torch.empty_like(inv)
        off = ids.new_empty((local + 1,), dtype=torch.int64)
    else:
        assert scratch.device == device
        assert scratch.num_experts == n_expert and scratch.num_local_experts == local
        if scratch.max_expanded_rows < r:
            _reserve_native_fields(scratch, r)
        inv, perm = scratch.inv_permuted_idx, scratch.permuted_idx
        if inv.numel() != r:
            inv, perm = inv[:r], perm[:r]
        off = scratch.expert_first_token_offset
        keys, order = scratch.permuted_experts_id, scratch.sorted_row_idx
        if mapping is not None:
            mapped = scratch.topk_ids_for_sort
        if ids.dtype != torch.int32:
            cast = scratch.topk_ids_int32
    packed = counts = None
    if sched[1] is not None:
        packed = inv.new_empty((triton.cdiv(r, 8) * 8 + r,))
        counts = inv.new_empty((sched[2],))
    _execute(
        sched,
        device.index,
        (
            x,
            scale,
            ids,
            mapping,
            out,
            scale_out,
            inv,
            perm,
            off,
            keys,
            order,
            mapped,
            cast,
            packed,
            counts,
        ),
    )
    return out, scale_out, off, inv, perm


# As for the other vendor MoE entries, this optional C++ bridge only handles
# tensor metadata, allocating buffers and submitting Triton's stream-aware
# runners. It never reads routes on the host or computes tensor values.
_HOST_SOURCE = r"""
#include <ATen/ops/empty.h>
#include <torch/csrc/autograd/python_variable.h>
#include <pybind11/pybind11.h>
#include <array>
#include <cstdint>
#include <memory>
#include <c10/core/DeviceGuard.h>
#include <cstring>
#ifdef MOE_NPU_QUEUE
#include <runtime/runtime/rt.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#endif

namespace py = pybind11;
using at::Tensor;

static Tensor allocate(at::IntArrayRef shape, const at::TensorOptions& options) {
#ifdef MOE_NPU_QUEUE
    return at_npu::native::OpPreparation::apply_tensor_without_format(shape, options);
#else
    return at::empty(shape, options);
#endif
}

static bool plain(py::handle o) { return THPVariable_CheckExact(o.ptr()); }
static const Tensor& unwrap(py::handle o) { return THPVariable_Unpack(o.ptr()); }
static bool dense(const Tensor& t, c10::Device d) {
    return t.device() == d && t.layout() == c10::kStrided && t.is_contiguous()
        && !t.is_conj() && !t.is_neg() && t.storage_offset() == 0
        && t.storage().nbytes() >= static_cast<size_t>(t.nbytes())
        && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

#ifdef MOE_NPU_QUEUE
struct CallPlan {
    uintptr_t function;
    uint32_t grid, size, nfields;
    bool ffts;
    alignas(8) std::array<uint8_t,256> args{};
    std::array<std::pair<uint8_t,uint8_t>,15> fields{};
};

static CallPlan call_plan(uintptr_t fn, uint32_t grid, bool ffts, py::bytes data, py::list fields) {
    std::string raw = data;
    TORCH_CHECK(raw.size() <= 256 && raw.size() >= 16 && fields.size() <= 15);
    CallPlan out{fn, grid, static_cast<uint32_t>(raw.size()), static_cast<uint32_t>(fields.size()), ffts};
    memcpy(out.args.data(), raw.data(), raw.size());
    for (size_t i = 0; i < fields.size(); ++i) {
        auto f = fields[i].cast<py::tuple>();
        auto pos = f[0].cast<size_t>(), index = f[1].cast<size_t>();
        TORCH_CHECK(pos+sizeof(void*) <= raw.size() && index < 15);
        out.fields[i] = {static_cast<uint8_t>(pos), static_cast<uint8_t>(index)};
    }
    return out;
}

static void bind(CallPlan& plan, const std::array<Tensor,15>& tensors) {
    for (uint32_t i = 0; i < plan.nfields; ++i) {
        const auto [pos, index] = plan.fields[i];
        void* ptr = tensors[index].data_ptr();
        memcpy(plan.args.data()+pos, &ptr, sizeof(ptr));
    }
}

static void enqueue(const CallPlan& first, const CallPlan* second,
                    const std::array<Tensor,15>& tensors, rtStream_t stream) {
    std::array<CallPlan,2> calls;
    const int count = second ? 2 : 1;
    calls[0] = first;
    if (second) calls[1] = *second;
    for (int i = 0; i < count; ++i) bind(calls[i], tensors);
    at_npu::native::OpCommand::RunOpApiV2("flaggems_moe_permute", [calls, count, stream]() mutable -> int {
        uint64_t control = 0;
        if (calls[0].ffts) {
            uint32_t size = 0;
            auto status = rtGetC2cCtrlAddr(&control, &size);
            if (status != RT_ERROR_NONE) return status;
        }
        for (int i = 0; i < count; ++i) {
            auto& c = calls[i];
            if (c.ffts) memcpy(c.args.data(), &control, sizeof(control));
            auto status = rtKernelLaunch(reinterpret_cast<const void*>(c.function),
                c.grid, c.args.data(), c.size, nullptr, stream);
            if (status != RT_ERROR_NONE) return status;
        }
        return RT_ERROR_NONE;
    });
}
#endif

struct ScheduleState {
    py::object schedule;
    int64_t counts = 0;
#ifdef MOE_NPU_QUEUE
    bool fused_ready = false, has_second = false;
    CallPlan first{}, second{};
#endif
};

struct ScheduleCache {
    std::array<int64_t,10> shape{};
    std::shared_ptr<ScheduleState> state;
};

static bool submit(py::handle launcher, const std::array<Tensor,15>& a,
                   py::handle stream, std::initializer_list<int> indices) {
    auto direct = launcher.attr("direct");
    if (direct.is_none()) return false;
    const auto d = direct.cast<py::tuple>();
    PyObject* source = PyTuple_GET_ITEM(d.ptr(), 1);
    const auto size = PyTuple_GET_SIZE(source);
    py::tuple args(size);
    auto put = [&](size_t i, PyObject* value) {
        Py_INCREF(value);
        PyTuple_SET_ITEM(args.ptr(),i,value);
    };
    size_t pos = 0;
    for (; pos < 9; ++pos) put(pos, pos == 3 ? stream.ptr() : PyTuple_GET_ITEM(source,pos));
    for (int i : indices) {
        if (a[i].defined()) {
            PyObject* addr = PyLong_FromVoidPtr(a[i].data_ptr());
            if (!addr) throw py::error_already_set();
            PyTuple_SET_ITEM(args.ptr(),pos,addr);
        } else put(pos, Py_None);
        ++pos;
    }
    for (; pos < static_cast<size_t>(size); ++pos) put(pos, PyTuple_GET_ITEM(source,pos));
    if (PyObject* result = PyObject_CallObject(PyTuple_GET_ITEM(d.ptr(),0), args.ptr())) Py_DECREF(result);
    else throw py::error_already_set();
    return true;
}

static py::object forward(py::object xobj, py::object sobj, py::object iobj,
                          int64_t e, int64_t local, py::object mapobj,
                          py::object scratch, py::object schedule,
                          py::object execute, py::object reserve, py::object get_stream, py::capsule cache_obj) {
    if (!plain(xobj) || !plain(iobj)) return py::none();
    const Tensor &x = unwrap(xobj), &ids = unwrap(iobj);
    auto device = x.device();
    const bool ep = !mapobj.is_none(), reuse = !scratch.is_none();
    if (device.type() != c10::DeviceType::PrivateUse1 || !dense(x, device)
        || !dense(ids, device) || x.dim() != 2 || ids.dim() != 2
        || x.size(0) != ids.size(0) || (ids.scalar_type() != at::kInt
        && ids.scalar_type() != at::kLong)) return py::none();
    switch (x.scalar_type()) {
        case at::kHalf: case at::kBFloat16: case at::kFloat: case at::kByte:
        case at::ScalarType::Float8_e4m3fn: case at::ScalarType::Float8_e5m2: break;
        default: return py::none();
    }
    const int64_t t = x.size(0), h = x.size(1), r = ids.numel(), k = ids.size(1);
    const auto bytes = h * x.element_size();
    if (local == -1) local = e;
    if (r <= 0 || r > 131072 || local < 1 || local > e || e > 512
        || bytes <= 0 || bytes > 32768 || bytes % 16) return py::none();
    if (ep && (!plain(mapobj) || !dense(unwrap(mapobj), device)
        || unwrap(mapobj).scalar_type() != at::kInt || unwrap(mapobj).numel() < e))
        return py::none();
    int64_t sw = 0;
    if (!sobj.is_none()) {
        if (!plain(sobj)) return py::none();
        const auto& s = unwrap(sobj);
        if (!dense(s, device) || s.dim() != 2 || s.size(0) != t ||
            s.scalar_type() != at::kFloat || s.size(1) < 1 || s.size(1) > 128)
            return py::none();
        sw = s.size(1);
    }
    c10::OptionalDeviceGuard guard(device);
    std::array<Tensor, 15> a;
    a[0] = x; a[2] = ids;
    if (ep) a[3] = unwrap(mapobj);
    if (sw) a[1] = unwrap(sobj);
    auto ints = ids.options().dtype(at::kInt);
    if (reuse) {
        if (scratch.attr("num_experts").cast<int64_t>() != e ||
            scratch.attr("num_local_experts").cast<int64_t>() != local ||
            !scratch.attr("device").equal(xobj.attr("device"))) return py::none();
        if (scratch.attr("max_expanded_rows").cast<int64_t>() < r) reserve(scratch, r);
        const char* names[] = {"inv_permuted_idx", "permuted_idx", "expert_first_token_offset",
                               "permuted_experts_id", "sorted_row_idx", "topk_ids_for_sort", "topk_ids_int32"};
        for (int i = 0; i < 7; ++i) {
            if ((i == 5 && !ep) || (i == 6 && ids.scalar_type() == at::kInt)) continue;
            auto obj = scratch.attr(names[i]);
            if (!plain(obj)) return py::none();
            const auto& buf = unwrap(obj);
            if (!dense(buf, device) || buf.dim() != 1 ||
                buf.scalar_type() != (i == 2 ? at::kLong : at::kInt) ||
                (i == 2 ? buf.numel() != local+1 : buf.numel() < r)) return py::none();
            a[6+i] = i < 2 && buf.numel() != r ? buf.narrow(0, 0, r) : buf;
        }
    } else {
        a[6] = allocate({r}, ints);
        a[7] = allocate({r}, ints);
        a[8] = allocate({local+1}, ints.dtype(at::kLong));
    }
    a[4] = allocate({r,h}, x.options());
    if (sw) a[5] = allocate({r,sw}, a[1].options());
    auto& cache = *static_cast<ScheduleCache*>(cache_obj.get_pointer());
    std::array<int64_t,10> key{device.index(), r, static_cast<int64_t>(bytes/4), k, e, local,
                                ep, sw, reuse, ids.scalar_type()==at::kInt};
    auto state = cache.state;
    if (!state || cache.shape != key) {
        auto s = schedule(device.index(), r, bytes/4, k, e, local, ep, sw,
                          reuse, ids.scalar_type()==at::kInt).cast<py::tuple>();
        state = std::make_shared<ScheduleState>();
        state->counts = s[2].cast<int64_t>();
        state->schedule = s;
        cache.state = state;
        cache.shape = key;
    }
    auto sched = py::reinterpret_borrow<py::tuple>(state->schedule);
    if (state->counts) {
        a[13] = allocate({2*((r+7)/8)*8}, ints);
        a[14] = allocate({state->counts}, ints);
    }
    // Wrapping a tensor is only necessary on first specialization or for a
    // returned output. The allocator keeps temporaries live through submission.
    auto stream = get_stream(device.index());
#ifdef MOE_NPU_QUEUE
    if (!state->fused_ready) {
        auto first = sched[0].attr("native");
        state->has_second = !sched[1].is_none();
        auto second = !state->has_second ? py::none() : py::object(sched[1].attr("native"));
        if (!first.is_none() && (!state->has_second || !second.is_none())) {
            state->first = first.cast<const CallPlan&>();
            if (state->has_second) state->second = second.cast<const CallPlan&>();
            state->fused_ready = true;
        }
    }
    if (state->fused_ready && !stream.is_none()) {
        enqueue(state->first, state->has_second ? &state->second : nullptr,
                a, reinterpret_cast<rtStream_t>(stream.cast<uintptr_t>()));
    } else {
#endif
    bool ready = !stream.is_none() && !sched[0].attr("direct").is_none()
        && (sched[1].is_none() || !sched[1].attr("direct").is_none());
    if (ready && sched[1].is_none()) {
        submit(sched[0], a, stream, {0,1,2,3,4,5,6,7,8,9,10,11,12});
    } else if (ready) {
        submit(sched[0], a, stream, {2,3,6,7,8,9,10,11,12,13,14});
        submit(sched[1], a, stream, {0,1,4,5,13,14,6,7,8,9,10,2,3});
    } else {
        py::tuple tensors(a.size());
        for (size_t i = 0; i < a.size(); ++i)
            tensors[i] = a[i].defined() ? py::reinterpret_steal<py::object>(
                THPVariable_Wrap(a[i])) : py::none();
        execute(sched, device.index(), tensors);
    }
#ifdef MOE_NPU_QUEUE
    }
#endif
    auto wrap = [&](int i) -> py::object { return a[i].defined()
        ? py::reinterpret_steal<py::object>(THPVariable_Wrap(a[i])) : py::none(); };
    return py::make_tuple(wrap(4), wrap(5), wrap(8), wrap(6), wrap(7));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward);
    m.attr("schedule_cache") = py::capsule(new ScheduleCache(), [](void* p) { delete static_cast<ScheduleCache*>(p); });
#ifdef MOE_NPU_QUEUE
    py::class_<CallPlan>(m,"CallPlan");
    m.def("call_plan",&call_plan);
#endif
}
"""


@lru_cache(1)
def _host_module():
    import logging

    try:
        from torch.utils.cpp_extension import load_inline

        cann = Path(
            os.environ.get(
                "ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"
            )
        )
        npu = Path(torch_npu.__file__).parent
        use_queue = (cann / "pkg_inc/runtime/runtime/rt.h").exists() and (
            npu / "include/torch_npu/csrc/framework/OpCommand.h"
        ).exists()
        return load_inline(
            name="_fg_ascend_moe_permute_host",
            cpp_sources=_HOST_SOURCE,
            extra_cflags=["-O2"] + (["-DMOE_NPU_QUEUE"] if use_queue else []),
            extra_include_paths=(
                [
                    str(cann / "include"),
                    str(cann / "pkg_inc"),
                    str(cann / "pkg_inc/profiling"),
                    str(npu / "include"),
                ]
                if use_queue
                else []
            ),
            extra_ldflags=(
                [
                    f"-L{npu}/lib",
                    f"-L{cann}/lib64",
                    "-ltorch_npu",
                    "-lruntime",
                ]
                if use_queue
                else []
            ),
            with_cuda=False,
            no_implicit_headers=True,
        )
    except (ImportError, OSError, RuntimeError, TypeError) as exc:
        logging.getLogger(__name__).warning("Using Python MoE host dispatch: %s", exc)
        return None


def _current_stream(device):
    try:
        from triton import knobs
    except ImportError:
        return None

    enter = knobs.runtime.launch_enter_hook
    leave = knobs.runtime.launch_exit_hook
    if (
        getattr(enter, "calls", enter)
        or getattr(leave, "calls", leave)
        or torch_npu._C._npu_getDevice() != device
        or torch.autograd._profiler_enabled()  # allow-torch-compute: profiler state query
    ):
        return None
    return _raw_stream(device)


def _execute(sched, device, tensors):
    if torch_npu._C._npu_getDevice() != device:
        with torch.npu.device(device):
            return _execute(sched, device, tensors)
    stream = _raw_stream(device)
    plan, merge, _ = sched
    (
        x,
        s,
        ids,
        mapping,
        y,
        ds,
        inv,
        perm,
        off,
        keys,
        order,
        mapped,
        cast,
        packed,
        counts,
    ) = tensors
    if merge is None:
        plan(
            stream, x, s, ids, mapping, y, ds, inv, perm, off, keys, order, mapped, cast
        )
    else:
        plan(
            stream,
            ids,
            mapping,
            inv,
            perm,
            off,
            keys,
            order,
            mapped,
            cast,
            packed,
            counts,
        )
        merge(
            stream,
            x,
            s,
            y,
            ds,
            packed,
            counts,
            inv,
            perm,
            off,
            keys,
            order,
            ids,
            mapping,
        )


def moe_permute(
    hidden_states,
    a1q_scale,
    topk_ids,
    n_expert,
    n_local_expert=-1,
    expert_map=None,
    permuted_hidden_states=None,
    scratch=None,
):
    if permuted_hidden_states is None:
        host = _host_module()
        if host is None:
            return _python_permute(
                hidden_states,
                a1q_scale,
                topk_ids,
                n_expert,
                n_local_expert,
                expert_map,
                permuted_hidden_states,
                scratch,
            )
        result = host.forward(
            hidden_states,
            a1q_scale,
            topk_ids,
            n_expert,
            n_local_expert,
            expert_map,
            scratch,
            _schedule,
            _execute,
            _reserve_native_fields,
            _current_stream,
            host.schedule_cache,
        )
        if result is not None:
            return result
    return _general_permute(
        hidden_states,
        a1q_scale,
        topk_ids,
        n_expert,
        n_local_expert,
        expert_map,
        permuted_hidden_states,
        scratch,
    )
