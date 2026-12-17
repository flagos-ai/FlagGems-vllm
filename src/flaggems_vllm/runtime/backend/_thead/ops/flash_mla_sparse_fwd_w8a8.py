# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import math
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language import core
from triton.runtime.cache import get_cache_manager

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

from flaggems_vllm.runtime.backend._thead.ops._flash_mla_w8a8_common import (
    HEAD_DIM_NOPE,
    HEAD_DIM_ROPE,
    LN_2,
    LOG2_E,
    MIN_PROBABILITY_SCALE,
    PAGE_BLOCK_SIZE,
    has_ppu_sparse_fast_path_hw,
    sum_and_max,
)


@triton.jit
def _store_partition(
    Out,
    Stats,
    row,
    heads,
    dims,
    acc,
    maximum,
    denom,
    ROWS: tl.constexpr,
    H: tl.constexpr,
):
    split = tl.program_id(2)
    dst = ((split * ROWS + row).to(tl.int64) * H + heads) * 512
    tl.store(Out + dst[:, None] + dims[None, :], acc, heads[:, None] < H)
    stat = (split * 2 * H + heads) * ROWS + row
    tl.store(Stats + stat, maximum, heads < H)
    tl.store(Stats + stat + H * ROWS, denom, heads < H)


@triton.jit(do_not_specialize=["tokens"])
def _merge_sparse_partitions(
    Part,
    Stats,
    Out,
    LSE,
    Q,
    KV,
    QS,
    KS,
    Ids,
    tokens,
    ROWS: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
    SCALE: tl.constexpr,
    S: tl.constexpr,
    REPAIR_FIXED: tl.constexpr = False,
):
    row, head = tl.program_id(0), tl.program_id(1)
    splits = tl.arange(0, triton.next_power_of_2(S))
    dims = tl.arange(0, 512)
    ls = tl.load(
        Stats + splits * 2 * H * ROWS + head * ROWS + row,
        splits < S,
        -float("inf"),
    )
    sums = tl.load(
        Stats + (splits * 2 + 1) * H * ROWS + head * ROWS + row,
        splits < S,
        0.0,
    )
    maximum = tl.max(ls, 0)
    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    weight = tl.exp2(ls - maximum)
    denom = tl.sum(weight * sums, 0)
    if (not REPAIR_FIXED) or (denom == denom):
        values = tl.load(
            Part
            + ((splits * ROWS + row).to(tl.int64) * H + head)[:, None] * 512
            + dims[None, :],
            splits[:, None] < S,
            0.0,
        )
        result = tl.sum(values * weight[:, None], 0) / tl.where(denom > 0, denom, 1.0)
        tl.store(Out + (row.to(tl.int64) * H + head) * 512 + dims, result)
        tl.store(
            LSE + row * H + head,
            tl.where(denom > 0, maximum * LN_2 + tl.log(denom), float("inf")),
        )
    else:
        # Rare 1-head exact FP32 recomputation when _fixed_decode flags an unsafe head.
        qrow = row.to(tl.int64) * H + head
        q = tl.load(Q + qrow * 512 + dims).to(tl.float32) * tl.load(QS + qrow)
        m_val = -float("inf")
        d_val = 0.0
        acc = tl.zeros((512,), dtype=tl.float32)
        for i in range(0, K):
            idx = tl.load(Ids + row.to(tl.int64) * K + i)
            if idx >= 0 and idx < tokens:
                idx64 = idx.to(tl.int64) if LARGE_CACHE else idx
                ks = tl.load(KS + idx64)
                kv = tl.load(KV + idx64 * 512 + dims).to(tl.float32) * ks
                score = tl.sum(q * kv, 0) * (SCALE * LOG2_E)
                nmax = tl.maximum(m_val, score)
                safe_max = tl.where(nmax == -float("inf"), 0.0, nmax)
                corr = tl.exp2(m_val - safe_max)
                p = tl.exp2(score - safe_max)
                d_val = d_val * corr + p
                acc = acc * corr + p * kv
                m_val = nmax
        inv = 1.0 / tl.where(d_val > 0, d_val, 1.0)
        tl.store(Out + qrow * 512 + dims, acc * inv)
        tl.store(
            LSE + row * H + head,
            tl.where(d_val > 0, m_val * LN_2 + tl.log(d_val), float("inf")),
        )


@triton.jit(do_not_specialize=["tokens"])
def _sparse_decode(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Indices,
    Lengths,
    Sink,
    Out,
    LSE,
    tokens,
    H: tl.constexpr,
    SQ: tl.constexpr,
    K: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_LENGTH: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    ROWS: tl.constexpr = 1,
    SPLITS: tl.constexpr = 1,
    REFINE: tl.constexpr = False,
    row=None,
    head_block=None,
):
    if row is None:
        row = tl.program_id(1)
    if head_block is None:
        head_block = tl.program_id(0)
    heads = head_block * BH + tl.arange(0, BH)
    qrow = row.to(tl.int64) * H + heads
    dims = tl.arange(0, 512)
    q = tl.load(Q + qrow[:, None] * 512 + dims[None, :], heads[:, None] < H, 0)
    qs = tl.load(QS + qrow, heads < H, 0)
    if R:
        rd = tl.arange(0, R)
        qr = tl.load(QR + qrow[:, None] * R + rd[None, :], heads[:, None] < H, 0)
    length = tl.minimum(K, tl.load(Lengths + row // SQ)) if HAS_LENGTH else K
    maximum = tl.full((BH,), -float("inf"), tl.float32)
    denom = tl.full((BH,), 0.0, tl.float32)
    acc = tl.full((BH, 512), 0.0, tl.float32)
    if SPLITS == 1:
        first, end = 0, length
    else:
        tiles = tl.cdiv(length, BN)
        split = tl.program_id(2)
        first = (tiles * split // SPLITS) * BN
        end = (tiles * (split + 1) // SPLITS) * BN
    for start in range(first, end, BN):
        col = start + tl.arange(0, BN)
        ids = tl.load(Indices + row.to(tl.int64) * K + col, col < length, -1)
        valid = (ids >= 0) & (ids < tokens)
        ids = tl.where(valid, ids, 0)
        if LARGE_CACHE:
            ids = ids.to(tl.int64)
        kv = tl.load(
            KV + ids[:, None] * 512 + dims[None, :],
            valid[:, None],
            0,
            cache_modifier=".cg",
        )

        logits = tl.dot(q, tl.trans(kv)).to(tl.float32)
        if R:
            kr = tl.load(KR + ids[:, None] * R + rd[None, :], valid[:, None], 0)
            logits += tl.dot(qr, tl.trans(kr))
        ks = tl.load(KS + ids, valid, 0)
        logits = tl.trans(logits) * qs[None, :] * ks[:, None] * (SCALE * LOG2_E)
        logits = tl.where(valid[:, None], logits, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(logits, 0))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.exp2(maximum - safe_max)
        p = tl.exp2(logits - safe_max[None, :])
        weights = p * ks[:, None]
        psum, pmax = tl.reduce((p, weights), 0, sum_and_max)
        denom = denom * correction + psum
        unit = tl.maximum(pmax * (1.0 / 127.0), MIN_PROBABILITY_SCALE)
        norm = weights * (1.0 / unit)[None, :]
        # Encode round(256 * norm) as 256 * hi + signed lo in pure Triton.
        encoded = tl.floor(norm * 256.0 + 0.5).to(tl.int32)
        lo = encoded.to(tl.int8)
        hi = ((encoded + 128) >> 8).to(tl.int8)
        hi_sum = tl.dot(tl.trans(hi), kv)
        pv = tl.dot(tl.trans(lo), kv, hi_sum * 256).to(tl.float32)
        if REFINE:
            # Large token scales can amplify a half-step P15 residual.
            residual = (
                norm - (hi.to(tl.float32) + lo.to(tl.float32) / 256.0)
            ) * 65536.0
            fine = tl.minimum(127.0, tl.maximum(-128.0, tl.floor(residual + 0.5))).to(
                tl.int8
            )
            pv += tl.dot(tl.trans(fine), kv).to(tl.float32) / 256.0
        unit *= 1.0 / 256.0
        acc = acc * correction[:, None] + pv * unit[:, None]
        maximum = next_max
    if SPLITS > 1:
        _store_partition(Out, LSE, row, heads, dims, acc, maximum, denom, ROWS, H)
        return
    logsum = tl.where(denom > 0, maximum * LN_2 + tl.log(denom), float("inf"))
    inverse = 1.0 / tl.where(denom > 0, denom, 1.0)
    if HAS_SINK:
        sink = tl.load(Sink + heads, heads < H, 0.0)
        inverse *= tl.where(denom > 0, 1.0 / (1.0 + tl.exp(sink - logsum)), 0.0)
    tl.store(
        Out + qrow[:, None] * 512 + dims[None, :],
        acc * inverse[:, None],
        heads[:, None] < H,
    )
    tl.store(LSE + (row // SQ * H + heads) * SQ + row % SQ, logsum, heads < H)


@triton.jit(do_not_specialize=["tokens"])
def _fixed_decode(
    Q,
    KV,
    QS,
    KS,
    Ids,
    Out,
    Lse,
    Error,
    tokens,
    H: tl.constexpr,
    K: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
    SCALE: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(1)
    heads = tl.program_id(0) * BH + tl.arange(0, BH)
    dims = tl.arange(0, 512)
    cols = tl.arange(0, BN)
    qrow = row.to(tl.int64) * H + heads
    q = tl.load(Q + qrow[:, None] * 512 + dims[None, :])
    qs = tl.load(QS + qrow)
    split = tl.program_id(2)
    tiles = tl.cdiv(K, BN)
    first, end = tiles * split // SPLITS, tiles * (split + 1) // SPLITS
    ids_base = Ids + row.to(tl.int64) * K
    initial = tl.load(ids_base + first * BN + cols, first * BN + cols < K, -1)
    mask = (initial >= 0) & (initial < tokens)
    initial_scale = tl.load(KS + tl.where(mask, initial, 0), mask, 0.0)
    anchor = tl.maximum(tl.max(initial_scale, 0), MIN_PROBABILITY_SCALE)
    factor = 32.0 / anchor
    high_sum = tl.full((BH, 512), 0, tl.int32)
    low_sum = tl.full((BH, 512), 0, tl.int32)
    denominator = tl.full((BN, BH), 0.0, tl.float32)
    for tile in range(first, end):
        col = tile * BN + cols
        ids = tl.load(ids_base + col, col < K, -1)
        valid = (ids >= 0) & (ids < tokens)
        idx = tl.where(valid, ids, 0)
        if LARGE_CACHE:
            idx = idx.to(tl.int64)
        values = tl.load(
            KV + idx[:, None] * 512 + dims[None, :],
            valid[:, None],
            0,
            cache_modifier=".cg",
        )
        dot = tl.dot(q, tl.trans(values)).to(tl.float32)
        ks = tl.load(KS + idx, valid, 0.0)
        logit = tl.trans(dot) * qs[None, :] * ks[:, None] * (SCALE * LOG2_E)
        prob = tl.where(valid[:, None], tl.exp2(logit), 0.0)
        normalized = prob * (ks * factor)[:, None]
        unsafe = valid[:, None] & ~(
            (normalized <= 127.0)
            & (normalized >= 1.0)
            & (prob < 1.0e16)
            & (prob > 1.0e-16)
        )
        # Fold unsafe flags into NaN to avoid a second 2D inter-warp reduction.
        denominator += tl.where(unsafe, float("nan"), prob)
        encoded = tl.floor(normalized * 256.0 + 0.5).to(tl.int32)
        lo = encoded.to(tl.int8)
        hi = ((encoded + 128) >> 8).to(tl.int8)
        high_sum = tl.dot(tl.trans(hi), values, high_sum)
        low_sum = tl.dot(tl.trans(lo), values, low_sum)
    total = tl.sum(denominator, 0)
    # Half an encoding step times the largest INT8 magnitude bounds each output component.
    bound = (anchor / 32.0) * (0.25 * BN) * (end - first)
    bad_head = ~((total >= 0.0) & ((total == 0.0) | (bound <= 0.0005 * total)))
    acc = high_sum.to(tl.float32) * 256.0 + low_sum.to(tl.float32)
    if SPLITS > 1:
        _store_partition(
            Out,
            Lse,
            row,
            heads,
            dims,
            acc * (anchor / (32.0 * 256.0)),
            tl.where(total > 0, 0.0, -float("inf")),
            tl.where(bad_head, float("nan"), total),
            ROWS,
            H,
        )
    else:
        inv = (anchor / (32.0 * 256.0)) / tl.where(total > 0, total, 1.0)
        tl.store(Out + qrow[:, None] * 512 + dims[None, :], acc * inv[:, None])
        tl.store(Lse + qrow, tl.where(total > 0, tl.log(total), float("inf")))
        tl.store(Error + qrow, tl.where(bad_head, float("inf"), 0.0))


@lru_cache(maxsize=1)
def _sdk_clang():
    path = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")) / "bin" / "clang++"
    if not path.is_file():
        return None
    return path, subprocess.check_output([str(path), "--version"])


@lru_cache(maxsize=None)
def _native_library(rope, splits, refine_last=False, short_local=False):
    compiler, version = _sdk_clang()
    flags = (
        "-target",
        "nvptx64-nvidia-cuda",
        "-x",
        "c++",
        "-std=c++17",
        "-Os",
        "-ffreestanding",
        "-nostdinc",
        "-S",
        "-emit-llvm",
        f"-DROPE={rope}",
        f"-DPARTS={splits}",
        f"-DREFINE_LAST={int(refine_last)}",
        f"-DSHORT_LOCAL={int(short_local)}",
    )
    digest = hashlib.sha256(
        NATIVE_SPARSE_SOURCE + version + str(compiler).encode() + repr(flags).encode()
    ).hexdigest()
    cache = get_cache_manager(digest)
    name = "ppu_sparse_mla.ll"
    path = cache.get_file(name)
    if path is None:
        with tempfile.TemporaryDirectory(prefix="ppu-sparse-mla-") as temp:
            source = Path(temp) / "flash_mla_sparse_fwd_w8a8.cpp"
            source.write_bytes(NATIVE_SPARSE_SOURCE)
            output = Path(temp) / name
            subprocess.run(
                [str(compiler), *flags, str(source), "-o", str(output)], check=True
            )
            path = cache.put(output.read_bytes(), name)
    return {"sparse_mla": path}


@core.extern
def _native_sparse_device(*args, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        list(args),
        {
            (tl.uint64,) * 11
            + (tl.uint32,)
            + (tl.int32,) * 4
            + (tl.float32,): ("ppu_sparse_mla", tl.uint32)
        },
        is_pure=False,
        _semantic=_semantic,
    )


@triton.jit(do_not_specialize=["tokens"])
def _native_sparse_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Ids,
    Out,
    LSE,
    Error,
    Anchor,
    tokens,
    K: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
):
    # Two KV/RoPE buffers, packed probabilities, scales and warp reduction storage.
    shared_bytes: tl.constexpr = (
        2 * 128 * (512 + 2 * R)
        + 64 * 128
        + 2 * 128 * 4
        + 2 * 4 * 64 * 4
        + (64 * 128 if K == 640 and R == 0 else 0)
    )
    shared = tle.gpu.alloc(
        (triton.next_power_of_2(shared_bytes // 4),),
        tl.int32,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    ptr = (
        tle.gpu.local_ptr(shared, (tl.full((), 0, tl.int32),))
        .to(tl.uint64)
        .to(tl.uint32)
    )
    _native_sparse_device(
        Q.to(tl.uint64),
        QR.to(tl.uint64),
        KV.to(tl.uint64),
        KR.to(tl.uint64),
        QS.to(tl.uint64),
        KS.to(tl.uint64),
        Ids.to(tl.uint64),
        Out.to(tl.uint64),
        LSE.to(tl.uint64),
        Error.to(tl.uint64),
        Anchor.to(tl.uint64),
        ptr,
        tl.program_id(1),
        tl.program_id(0),
        tl.full((), K, tl.int32),
        tokens.to(tl.int32),
        tl.full((), SCALE * LOG2_E, tl.float32),
    )


@triton.jit(do_not_specialize=["tokens"])
def _selected_scale_max(
    Q,
    QS,
    KV,
    KS,
    Ids,
    Anchor,
    tokens,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
):
    row = tl.program_id(0)
    row_base = Ids + row.to(tl.int64) * K
    n = tl.arange(0, BLOCK)
    ids = tl.load(row_base + n, n < K, -1)
    valid = (ids >= 0) & (ids < tokens)
    idx = tl.where(valid, ids, 0)
    ks = tl.load(KS + idx, valid, 0.0)
    peak = tl.maximum(tl.max(ks, 0), MIN_PROBABILITY_SCALE)
    count = tl.maximum(tl.sum(valid.to(tl.int32), 0), 1)
    mean = tl.maximum(tl.sum(ks, 0) / count, MIN_PROBABILITY_SCALE)
    if K == 640:
        # Cap rare single-token scale outliers so rounding stays bounded while
        # the exact per-head error guard still catches any true clipping outlier.
        eff_peak = tl.minimum(peak, mean * 1.9)
        anchor = 224.0 * tl.maximum(eff_peak / 168.0, mean / 140.0)
    else:
        eff_peak = tl.minimum(peak, mean * 1.6)
        anchor = 224.0 * tl.maximum(eff_peak / 200.0, mean / 140.0)

    # Estimate the common DC logit offset (8 keys x 256 ch and 64 query heads x 64 ch)
    # and fold exp2(log2_shift) into the U8 encoding anchor without touching the hot loop.
    s = tl.arange(0, 8)
    step: tl.constexpr = K // 8
    s_ids = tl.load(row_base + s * step)
    s_valid = (s_ids >= 0) & (s_ids < tokens)
    s_idx = tl.where(s_valid, s_ids, 0)
    s_ks = tl.load(KS + s_idx, s_valid, 0.0)
    if LARGE_CACHE:
        s_idx = s_idx.to(tl.int64)
    c = tl.arange(0, 256)
    base_c = (s % 2) * 256
    kv_samp = tl.load(
        KV + s_idx[:, None] * 512 + base_c[:, None] + c[None, :],
        s_valid[:, None],
        0,
    ).to(tl.float32)
    k_tok = (tl.sum(kv_samp, 1) * (1.0 / 256.0)) * s_ks
    s_cnt = tl.maximum(tl.sum(s_valid.to(tl.int32), 0), 1)
    k_mean = tl.sum(k_tok, 0) / s_cnt

    qh = tl.arange(0, 64)
    qc = tl.arange(0, 64)
    q_row = row.to(tl.int64) * 64 + qh
    q_base_c = (qh % 8) * 64
    q_samp = tl.load(Q + q_row[:, None] * 512 + q_base_c[:, None] + qc[None, :]).to(
        tl.float32
    )
    q_sc = tl.load(QS + q_row)
    q_sum = tl.sum(tl.sum(q_samp, 1) * q_sc, 0) * 0.125
    log2_shift = q_sum * k_mean * (SCALE * LOG2_E)
    center = tl.where(
        (log2_shift > -20.0) & (log2_shift < 20.0), tl.exp2(log2_shift), 1.0
    )
    tl.store(Anchor + row, anchor * center)


@triton.jit
def _merge_native_partitions(
    Part, Den, PartError, Out, LSE, Error, B: tl.constexpr, S: tl.constexpr
):
    head, row = tl.program_id(0), tl.program_id(1)
    splits = tl.arange(0, triton.next_power_of_2(S))
    d = tl.arange(0, 512)
    pos = (splits * B + row) * 64 + head
    total = tl.sum(tl.load(Den + pos, splits < S, 0.0), 0)
    bound = tl.sum(tl.load(PartError + pos, splits < S, 0.0), 0)
    acc = tl.sum(
        tl.load(
            Part + pos[:, None].to(tl.int64) * 512 + d[None, :],
            splits[:, None] < S,
            0.0,
        ),
        0,
    )
    inv = 1.0 / tl.where(total > 0, total, 1.0)
    tl.store(Out + (row * 64 + head) * 512 + d, acc * inv)
    tl.store(LSE + row * 64 + head, tl.where(total > 0, tl.log(total), float("inf")))
    tl.store(Error + row * 64 + head, bound * inv)


@triton.jit(do_not_specialize=["tokens"])
def _repair_probability_error(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Ids,
    Out,
    LSE,
    Error,
    tokens,
    K: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
    WHOLE_ROW: tl.constexpr = False,
):
    row = tl.program_id(1)
    groups: tl.constexpr = 4 if WHOLE_ROW else 1
    start = tl.program_id(0) * groups
    heads = start * 16 + tl.arange(0, groups * 16)
    bound = tl.load(Error + row * 64 + heads)
    # NaNs from overflow must also take the stable path.
    if tl.sum((~(bound <= 0.0015)).to(tl.int32), 0) > 0:
        for i in range(groups):
            group = start + i
            if WHOLE_ROW:
                selected = tl.load(Error + row * 64 + group * 16 + tl.arange(0, 16))
                repair = tl.sum((~(selected <= 0.0015)).to(tl.int32), 0) > 0
            else:
                repair = True
            if repair:
                _sparse_decode(
                    Q,
                    QR,
                    KV,
                    KR,
                    QS,
                    KS,
                    Ids,
                    None,
                    None,
                    Out,
                    LSE,
                    tokens,
                    64,
                    1,
                    K,
                    LARGE_CACHE,
                    R,
                    SCALE,
                    False,
                    False,
                    16,
                    128,
                    REFINE=True,
                    row=row,
                    head_block=group,
                )


def _launch_native(q, qr, kv, kr, qs, ks, ids, scale, out, tokens):
    batch = q.shape[0]
    topk, rope = ids.shape[-1], qr.shape[-1]
    large_cache = tokens > (1 << 31) // 512
    splits = 1
    if batch <= 16 and topk == 8320:
        splits = 2 if 9 <= batch <= 10 else 5
    lse = torch.empty((batch, 64, 1), device=q.device, dtype=torch.float32)
    error = torch.empty_like(lse)
    short_local = splits == 1 and batch <= 16 and topk == 640
    anchor = lse
    if not short_local:
        anchor = torch.empty((batch,), device=q.device, dtype=torch.float32)
        _selected_scale_max[(batch,)](
            q,
            qs,
            kv,
            ks,
            ids,
            anchor,
            tokens,
            topk,
            scale,
            triton.next_power_of_2(topk),
            large_cache,
            num_warps=4,
        )
    if splits == 1:
        partial, den, partial_error = out, lse, error
    else:
        partial = torch.empty(
            (splits, batch, 64, 512), device=q.device, dtype=torch.float32
        )
        den = torch.empty((splits, batch, 64), device=q.device, dtype=torch.float32)
        partial_error = torch.empty_like(den)
    _native_sparse_kernel[(1, batch * splits)](
        q,
        qr,
        kv,
        kr,
        qs,
        ks,
        ids,
        partial,
        den,
        partial_error,
        anchor,
        tokens,
        topk,
        rope,
        scale,
        num_warps=16,
        num_stages=1,
        extern_libs=_native_library(
            rope, splits, topk == 640 and rope == 0, short_local
        ),
    )
    if splits > 1:
        _merge_native_partitions[(64, batch)](
            partial, den, partial_error, out, lse, error, batch, splits, num_warps=4
        )
    whole_row = batch >= 64
    _repair_probability_error[(1 if whole_row else 4, batch)](
        q,
        qr,
        kv,
        kr,
        qs,
        ks,
        ids,
        out,
        lse,
        error,
        tokens,
        topk,
        large_cache,
        rope,
        scale,
        WHOLE_ROW=whole_row,
        num_warps=8,
        num_stages=1,
    )
    return out, lse


def flash_mla_sparse_fwd_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: Optional[float] = None,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    *,
    cache_tokens: Optional[int] = None,
):
    """Sparse INT8 decode with scaled NoPE/RoPE and absolute page64 token IDs.

    Invalid IDs are ignored. The optional per-request length bounds each query's
    index list, and cache_tokens optionally excludes padding in the last page.
    Both content and RoPE are stored divided by their positive finite FP32 scale.
    Sink logits affect output only. Empty rows return zero and +inf. Output uses
    the RoPE dtype and LSE is contiguous FP32 [batch, heads, queries].
    """
    if q_nope.ndim != 4 or k_cache_lora.ndim not in (3, 4) or q_rope.ndim != 4:
        raise ValueError("Expected rank-4 queries and a paged single-head cache")
    batch, queries, heads, width = q_nope.shape
    if queries not in (1, 2) or heads < 1 or width != HEAD_DIM_NOPE:
        raise NotImplementedError(
            "PPU sparse MLA requires 1 or 2 queries and NoPE width 512"
        )
    rope = q_rope.shape[-1]
    if rope not in (0, HEAD_DIM_ROPE) or q_rope.shape[:-1] != q_nope.shape[:-1]:
        raise ValueError("Expected matching query rows and RoPE width 0 or 64")
    prefix = k_cache_lora.shape[:-1]
    pages = prefix[0]
    if (
        prefix not in ((pages, PAGE_BLOCK_SIZE), (pages, PAGE_BLOCK_SIZE, 1))
        or k_cache_lora.shape[-1] != HEAD_DIM_NOPE
    ):
        raise ValueError("Expected a page64, single-head, 512-wide cache")
    if k_cache_rope.shape != (*prefix, rope) or k_scale.shape != (*prefix, 1):
        raise ValueError("Cache RoPE and scales must match the content rows")
    if q_scale.shape != (*q_nope.shape[:-1], 1):
        raise ValueError("Expected one scale per query head")
    if q_nope.dtype != torch.int8 or k_cache_lora.dtype != torch.int8:
        raise TypeError("PPU sparse MLA requires INT8 NoPE")
    if (
        q_rope.dtype not in (torch.bfloat16, torch.float16)
        or k_cache_rope.dtype != q_rope.dtype
    ):
        raise TypeError("Expected matching BF16 or FP16 RoPE")
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        raise TypeError("Query and cache scales must be FP32")
    if (
        indices.dtype != torch.int32
        or indices.ndim != 3
        or indices.shape[:2] != (batch, queries)
    ):
        raise ValueError("Expected int32 indices [batch, queries, topk]")
    if topk_length is not None and (
        topk_length.dtype != torch.int32 or topk_length.shape != (batch,)
    ):
        raise ValueError("Expected int32 topk_length [batch]")
    if attn_sink is not None and (
        attn_sink.dtype != torch.float32 or attn_sink.shape != (heads,)
    ):
        raise ValueError("Expected FP32 attn_sink [heads]")
    tensors = (
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        indices,
        topk_length,
        attn_sink,
    )
    if q_nope.device.type != "cuda" or any(
        t.device != q_nope.device or not t.is_contiguous()
        for t in tensors
        if t is not None
    ):
        raise ValueError("Expected contiguous tensors on one PPU")
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float))
    ):
        raise TypeError("softmax_scale must be a Python number")
    scale = (512 + rope) ** -0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("softmax_scale must be finite and positive")
    max_tokens = pages * PAGE_BLOCK_SIZE
    if cache_tokens is None:
        tokens = max_tokens
    else:
        if (
            isinstance(cache_tokens, bool)
            or not isinstance(cache_tokens, int)
            or cache_tokens < 0
            or cache_tokens > max_tokens
        ):
            raise ValueError(
                f"cache_tokens must be an integer in [0, {max_tokens}], got {cache_tokens!r}"
            )
        tokens = cache_tokens
    out = torch.empty_like(q_nope, dtype=q_rope.dtype)
    topk = indices.shape[-1]
    rows = batch * queries
    if not batch or not tokens or not topk:
        out.zero_()
        lse = torch.full(
            (batch, heads, queries),
            float("inf"),
            device=q_nope.device,
            dtype=torch.float32,
        )
        return out, lse
    large_cache = tokens > (1 << 31) // 512
    bh = 64 if heads >= 128 else min(32, max(16, triton.next_power_of_2(heads)))
    # The no-RoPE 32x256 lowering can exceed the shared-memory limit.
    bn = 256 if bh == 32 and rope and topk > 128 else 128
    short_no_rope = bh == 32 and rope == 0 and topk <= 128 and rows >= 16
    warps = 8 if bh == 16 or short_no_rope else 16
    splits = 1
    full_heads = (
        heads == 64 and queries == 1 and attn_sink is None and topk_length is None
    )
    device_index = (
        q_nope.device.index
        if q_nope.device.index is not None
        else torch.cuda.current_device()
    )
    if (
        full_heads
        and 0 < tokens < 2**31
        and q_rope.dtype == torch.bfloat16
        and (
            (0 < batch <= 16 and topk == 8320)
            or (7 <= batch <= 16 and topk == 640 and (rope == 0 or batch >= 9))
            or (
                64 <= batch <= 16384
                and (topk in (2048, 8320) or (rope == 0 and topk == 640))
            )
        )
        and all(
            t.data_ptr() % 16 == 0 for t in (q_nope, q_rope, k_cache_lora, k_cache_rope)
        )
        and all(t.data_ptr() % 4 == 0 for t in (q_scale, k_scale, indices))
        and has_ppu_sparse_fast_path_hw(device_index)
        and _sdk_clang() is not None
    ):
        with torch.cuda.device(q_nope.device):
            return _launch_native(
                q_nope,
                q_rope,
                k_cache_lora,
                k_cache_rope,
                q_scale,
                k_scale,
                indices,
                scale,
                out,
                tokens,
            )
    if full_heads and rope and topk == 128 and 12 <= batch <= 16:
        bh = 64
    fixed = full_heads and rope == 0 and 512 <= topk <= 32768
    if full_heads and topk >= 512:
        bh, bn, warps = 64, 128, 16
        if batch <= 16 and topk >= 4096:
            splits = 4 if batch <= 12 else 6
        elif rope and topk == 640 and batch <= 12:
            # Five one-tile partitions fill the PPU for small decode batches.
            splits = 2 if batch == 9 else 5
        elif fixed and batch <= 8:
            splits = min(triton.cdiv(topk, bn), 5)
    lse = torch.empty(
        (batch, heads, queries), device=q_nope.device, dtype=torch.float32
    )
    if splits > 1:
        partial = torch.empty(
            (splits, rows, heads, 512), device=q_nope.device, dtype=torch.float32
        )
        stats = torch.empty(
            (splits, 2, heads, rows), device=q_nope.device, dtype=torch.float32
        )
    else:
        partial, stats = out, lse
    grid = (triton.cdiv(heads, bh), rows, splits)
    with torch.cuda.device(q_nope.device):
        if fixed:
            error = (
                lse
                if splits > 1
                else torch.empty(
                    (batch, heads, 1), device=q_nope.device, dtype=torch.float32
                )
            )
            # Both INT32 PV sums are bounded for at most 32768 signed INT8 products.
            _fixed_decode[grid](
                q_nope,
                k_cache_lora,
                q_scale,
                k_scale,
                indices,
                partial,
                stats,
                error,
                tokens,
                heads,
                topk,
                large_cache,
                scale,
                bh,
                bn,
                rows,
                splits,
                num_warps=warps,
                num_stages=1,
            )
            if splits > 1:
                _merge_sparse_partitions[(rows, heads)](
                    partial,
                    stats,
                    out,
                    lse,
                    q_nope,
                    k_cache_lora,
                    q_scale,
                    k_scale,
                    indices,
                    tokens,
                    rows,
                    heads,
                    topk,
                    large_cache,
                    scale,
                    splits,
                    REPAIR_FIXED=True,
                    num_warps=4,
                )
            else:
                whole_row = batch >= 64
                _repair_probability_error[(1 if whole_row else 4, batch)](
                    q_nope,
                    q_rope,
                    k_cache_lora,
                    k_cache_rope,
                    q_scale,
                    k_scale,
                    indices,
                    out,
                    lse,
                    error,
                    tokens,
                    topk,
                    large_cache,
                    0,
                    scale,
                    WHOLE_ROW=whole_row,
                    num_warps=8,
                    num_stages=1,
                )
        else:
            _sparse_decode[grid](
                q_nope,
                q_rope,
                k_cache_lora,
                k_cache_rope,
                q_scale,
                k_scale,
                indices,
                topk_length,
                attn_sink,
                partial,
                stats,
                tokens,
                heads,
                queries,
                topk,
                large_cache,
                rope,
                scale,
                topk_length is not None,
                attn_sink is not None,
                bh,
                bn,
                rows,
                splits,
                num_warps=warps,
                num_stages=1,
            )
            if splits > 1:
                _merge_sparse_partitions[(rows, heads)](
                    partial,
                    stats,
                    out,
                    lse,
                    q_nope,
                    k_cache_lora,
                    q_scale,
                    k_scale,
                    indices,
                    tokens,
                    rows,
                    heads,
                    topk,
                    large_cache,
                    scale,
                    splits,
                    num_warps=4,
                )
    return out, lse


NATIVE_SPARSE_SOURCE = rb"""// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Each warp computes 16x16 score fragments. Queries stay in registers while
// asynchronous copies alternate between two KV tiles in shared memory.
constexpr int BH = 64, BN = 128, W = 16, CUBE = 256;
constexpr int GROUP = (ROPE || PARTS > 1) ? 32 : 16;
constexpr bool LOCAL = SHORT_LOCAL && PARTS == 1;
constexpr float FACTOR = 224.0f;
// Used for one 640-token selection. Even 640 * 255 * 128 * 16 fits in INT32.
constexpr int residual_radix = 16;
static_assert(!REFINE_LAST || ROPE == 0, "last-tile refinement");
using u32 = unsigned;
using u16 = unsigned short;
using u64 = unsigned long long;
using i8 = signed char;
template <class T> using G = T __attribute__((address_space(1)));
template <class T> using S = T __attribute__((address_space(3)));
extern "C" u32 tid_x() asm("llvm.nvvm.read.ptx.sreg.tid.x");
extern "C" u32 cta_count() asm("llvm.nvvm.read.ptx.sreg.nctaid.y");
extern "C" void sync() asm("llvm.nvvm.barrier0");
extern "C" float ex2(float) asm("llvm.nvvm.ex2.approx.ftz.f");
extern "C" float lg2(float) asm("llvm.nvvm.lg2.approx.ftz.f");
extern "C" __attribute__((const)) u32 trans8(u32)
    asm("__flagtree_ppu_intrinsic__mat.trans.b8");
extern "C" void commit() asm("llvm.nvvm.cp.async.commit.group");
extern "C" void wait0(int) asm("llvm.nvvm.cp.async.wait.group");
extern "C" int shfl(int, int, int, int) asm("llvm.nvvm.shfl.sync.idx.i32");
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("clang loop unroll(full)")
struct F {
  u32 f[4];
};
struct C {
  int c[8];
};
struct FC {
  float c[8];
};
INLINE void mma(C &c, F a, F b) {
  asm("ppu.mma.sync.aligned.m16n16k32.row.col.satfinite.s32.s8.s8.s32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+r"(c.c[0]), "+r"(c.c[1]), "+r"(c.c[2]), "+r"(c.c[3]), "+r"(c.c[4]),
        "+r"(c.c[5]), "+r"(c.c[6]), "+r"(c.c[7])
      : "r"(a.f[0]), "r"(a.f[1]), "r"(a.f[2]), "r"(a.f[3]), "r"(b.f[0]),
        "r"(b.f[1]), "r"(b.f[2]), "r"(b.f[3]));
}
INLINE void umma(C &c, F a, F b) {
  asm("ppu.tc01.mma.sync.aligned.m16n16k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+r"(c.c[0]), "+r"(c.c[1]), "+r"(c.c[2]), "+r"(c.c[3]), "+r"(c.c[4]),
        "+r"(c.c[5]), "+r"(c.c[6]), "+r"(c.c[7])
      : "r"(a.f[0]), "r"(a.f[1]), "r"(a.f[2]), "r"(a.f[3]), "r"(b.f[0]),
        "r"(b.f[1]), "r"(b.f[2]), "r"(b.f[3]));
}

INLINE void fmma(FC &c, F a, F b) {
  asm("ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c.c[0]), "+f"(c.c[1]), "+f"(c.c[2]), "+f"(c.c[3]), "+f"(c.c[4]),
        "+f"(c.c[5]), "+f"(c.c[6]), "+f"(c.c[7])
      : "r"(a.f[0]), "r"(a.f[1]), "r"(a.f[2]), "r"(a.f[3]), "r"(b.f[0]),
        "r"(b.f[1]), "r"(b.f[2]), "r"(b.f[3]));
}
INLINE u32 perm(u32 x, u32 y, u32 code) {
  u32 z;
  asm("ppu.prmt.b32 %0,%1,%2,%3;" : "=r"(z) : "r"(x), "r"(y), "r"(code));
  return z;
}
INLINE int sum_bytes(u32 bytes) {
  int sum;
  asm("ppu.dp4a.s32.s32 %0, %1, %2, %3;"
      : "=r"(sum)
      : "r"(bytes), "r"(0x01010101), "r"(0));
  return sum;
}
INLINE int round_nearest(float x) {
  int v;
  asm("ppu.cvt.rni.s32.f32 %0,%1;" : "=r"(v) : "f"(x));
  return v;
}
INLINE u32 pack_probabilities(const u32 (&z)[4]) {
  u32 ab = perm(z[0], z[1], 0x5410), cd = perm(z[2], z[3], 0x5410);
  return perm(ab, cd, 0x6420);
}
INLINE u16 bf(float x) {
  u32 a = __builtin_bit_cast(u32, x);
  return (a + 0x7fff + ((a >> 16) & 1)) >> 16;
}
INLINE u32 sw(int t, int col) {
  return ((col / CUBE) * BN + t) * CUBE +
         ((col % (CUBE)) ^ ((t & ((CUBE / 16) - 1)) * 16));
}
INLINE u32 word(S<i8> *s, int t, int col) {
  return *(S<u32> *)(s + sw(t, col));
}
extern "C" u32 ppu_sparse_mla(u64 qp, u64 qrp, u64 vp, u64 krp, u64 qsp,
                              u64 ksp, u64 idp, u64 outp, u64 lsep, u64 errp,
                              u64 anchors, u32 shared, int row, int headblock,
                              int K, int tokens, float scale) {
  constexpr int WM = BH / 16, WN = W / WM, NT = BN / 16 / WN,
                NF = 512 / 16 / WN;
  static_assert(BN >= 16 * WN && NF > 0, "tile");
  unsigned tid = tid_x(), lane = tid & 31, warp = tid >> 5;
  unsigned score_warp =
      ROPE ? (warp % WM) * WN + warp / WM : warp ^ (warp / WN);
  unsigned hm = score_warp / WN, wn = score_warp % WN;
  unsigned lr = lane >> 2, quad = lane & 3;
  int head = hm * 16 + lr;
  int requests = cta_count() / PARTS, split = row % PARTS;
  row /= PARTS;
  int tiles_total = (K + BN - 1) / BN;
  int first = (tiles_total * split / PARTS) * BN,
      last = (tiles_total * (split + 1) / PARTS) * BN;
  G<int> *ids = (G<int> *)idp + (u64)row * K + first;
  K = (last < K ? last : K) - first;
  int dstrow = split * requests + row;
  G<float> *ks = (G<float> *)ksp;
  G<u32> *q = (G<u32> *)qp + ((row * 64 + headblock * BH + head) * 128);
  G<i8> *v = (G<i8> *)vp;
  float qs[2] = {((G<float> *)qsp)[row * 64 + headblock * BH + head],
                 ((G<float> *)qsp)[row * 64 + headblock * BH + head + 8]};
  S<i8> *tiles = (S<i8> *)(u64)shared;
  S<i8> *ropes = tiles + 2 * BN * 512;
  S<u32> *packed = (S<u32> *)(ropes + 2 * BN * ROPE * 2);
  S<float> *allscales = (S<float> *)(packed + BH * BN / 4);
  S<float> *sums = allscales + 2 * BN;
  S<u32> *low_packed = (S<u32> *)(sums + 2 * WN * BH);
  float anchor;
  // Short single-split selections scan their scales and DC logit offset in-CTA.
  if constexpr (LOCAL) {
    float z = 1.e-30f, scale_sum = 0.f;
    int count = 0;
    float key_sum = 0.f, query_sum = 0.f;
    {
      // Sample 32 channels per query head and four channels per selected key.
      int h = tid / 8, col = (tid % 8) * 16 + h % 16;
      u32 word = ((G<u32> *)qp)[(row * BH + h) * 128 + col];
      query_sum = sum_bytes(word) * ((G<float> *)qsp)[row * BH + h];
    }
    for (int i = tid; i < K; i += W * 32) {
      int idx = ids[i];
      if ((unsigned)idx < (unsigned)tokens) {
        float x = ks[idx];
        z = z > x ? z : x;
        scale_sum += x;
        key_sum += sum_bytes(((G<u32> *)vp)[(u64)idx * 128 + i % 128]) * x;
        ++count;
      }
    }
    UNROLL for (int a = 1; a < 32; a *= 2) {
      float x = __builtin_bit_cast(
          float, shfl(-1, __builtin_bit_cast(int, z), lane ^ a, 31));
      z = z > x ? z : x;
      scale_sum += __builtin_bit_cast(
          float, shfl(-1, __builtin_bit_cast(int, scale_sum), lane ^ a, 31));
      count += shfl(-1, count, lane ^ a, 31);
      key_sum += __builtin_bit_cast(
          float, shfl(-1, __builtin_bit_cast(int, key_sum), lane ^ a, 31));
      query_sum += __builtin_bit_cast(
          float, shfl(-1, __builtin_bit_cast(int, query_sum), lane ^ a, 31));
    }
    if (lane == 0) {
      sums[warp] = z;
      sums[W + warp] = scale_sum;
      sums[2 * W + warp] = (float)count;
      sums[3 * W + warp] = key_sum;
      sums[4 * W + warp] = query_sum;
    }
    sync();
    anchor = 1.e-30f;
    scale_sum = 0.f;
    float valid = 0.f;
    key_sum = query_sum = 0.f;
    UNROLL for (int j = 0; j < W; ++j) {
      float x = sums[j];
      anchor = anchor > x ? anchor : x;
      scale_sum += sums[W + j];
      valid += sums[2 * W + j];
      key_sum += sums[3 * W + j];
      query_sum += sums[4 * W + j];
    }
    float n = valid > 0 ? valid : 1.f;
    float mean = scale_sum / n;
    mean = mean > 1.e-30f ? mean : 1.e-30f;
    float log2_center = (key_sum / (4.f * n)) *
                        (query_sum / (W * 32.f * 4.f)) * 512.f * scale;
    float center =
        log2_center > -20.f && log2_center < 20.f ? ex2(log2_center) : 1.f;
    if constexpr (REFINE_LAST) {
      float eff_peak = anchor < mean * 1.9f ? anchor : mean * 1.9f;
      float p_unit = eff_peak / 168.f;
      float m_unit = mean / 140.f;
      anchor = FACTOR * (p_unit > m_unit ? p_unit : m_unit) * center;
    } else {
      float eff_peak = anchor < mean * 1.6f ? anchor : mean * 1.6f;
      float p_unit = eff_peak / 200.f;
      float m_unit = mean / 140.f;
      anchor = FACTOR * (p_unit > m_unit ? p_unit : m_unit) * center;
    }
  } else
    anchor = ((G<float> *)anchors)[row];
  float factor = FACTOR / anchor;
  F qrfrag[4];
  if constexpr (ROPE) {
    G<u32> *qr = (G<u32> *)qrp + ((row * 64 + headblock * BH + head) * 32);
    UNROLL for (int k = 0; k < 4; ++k) {
      int off = k * 8 + quad;
      qrfrag[k] = {
          {qr[off], qr[off + 4], qr[off + 8 * 32], qr[off + 8 * 32 + 4]}};
    }
  }
  F qfrag[16];
  UNROLL for (int k = 0; k < 16; ++k) {
    int off = k * 8 + quad;
    qfrag[k] = {{q[off], q[off + 4], q[off + 8 * 128], q[off + 8 * 128 + 4]}};
  }
  // Reuse each value fragment across head tiles owned by the same warp.
  constexpr int pv_head_warps = ROPE ? (PARTS > 1 ? WM : 2) : 1;
  constexpr int pv_feature_warps = W / pv_head_warps;
  constexpr int head_tiles = WM / pv_head_warps;
  constexpr int feature_tiles = 512 / (16 * pv_feature_warps);
  unsigned value_warp = (warp * 5) % W;
  const int pv_head = value_warp / pv_feature_warps,
            pv_feature = value_warp % pv_feature_warps;
  C value_acc[head_tiles][feature_tiles] = {};
  constexpr int lanes_per_sum = ROPE ? 1 : 2;
  float den[2][lanes_per_sum] = {}, err[2][lanes_per_sum] = {};
  constexpr int PER = BN / W;
  auto index_for = [&](int start) {
    int pos = start + warp * PER + lane;
    return lane < PER && pos < K ? ids[pos] : -1;
  };
  auto copy = [&](int src, int slot, int ix) {
    UNROLL for (int j = 0; j < PER / (32 / GROUP); ++j) {
      int ii = j * (32 / GROUP) + lane / GROUP;
      int id = shfl(-1, ix, ii, 31), t = warp * PER + ii;
      bool good = (unsigned)id < (unsigned)tokens;
      u64 gp = (u64)(v + (u64)(good ? id : 0) * 512) + (lane % GROUP) * 16;
      UNROLL for (int f = 0; f < 32 / GROUP; ++f) {
        int cc = (lane % GROUP + f * GROUP) * 16;
        u32 dst = shared + slot * BN * 512 + sw(t, cc);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst),
                     "l"(gp + f * GROUP * 16), "r"(good ? 16 : 0)
                     : "memory");
      }
    }
    if constexpr (ROPE) {
      UNROLL for (int j = 0; j < PER / 4; ++j) {
        int ii = j * 4 + lane / 8, id = shfl(-1, ix, ii, 31),
            tt = warp * PER + ii;
        bool good = (unsigned)id < (unsigned)tokens;
        u32 dst = shared + 2 * BN * 512 + slot * BN * 128 + tt * 128 +
                  (((lane & 7) * 16) ^ ((tt & 7) * 16));
        u64 gp = krp + (u64)(good ? id : 0) * 128 + (lane & 7) * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst),
                     "l"(gp), "r"(good ? 16 : 0)
                     : "memory");
      }
    }
    if (lane < PER) {
      bool good = (unsigned)ix < (unsigned)tokens;
      u32 dst = (u32)(u64)(allscales + slot * BN + warp * PER + lane);
      u64 src_scale = (u64)(ks + (good ? ix : 0));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst),
                   "l"(src_scale), "r"(good ? 4 : 0)
                   : "memory");
    }
    commit();
  };
  copy(0, 0, index_for(0));
  int ahead = index_for(BN);
  if constexpr (REFINE_LAST) {
    // Peel the final tile out of the main loop so earlier tiles carry no
    // refinement branches or residual registers.
    int last_src = K > 0 ? ((K - 1) / BN) * BN : 0;
    for (int src = 0; src < last_src; src += BN) {
      int slot = (src / BN) % 2;
      wait0(0);
      sync();
      S<i8> *sv = tiles + slot * BN * 512;
      u32 smbase = shared + slot * BN * 512;
      S<float> *scales = allscales + slot * BN;
      copy(src + BN, 1 - slot, ahead);
      ahead = index_for(src + 2 * BN);
      UNROLL for (int base_tile = 0; base_tile < NT; base_tile += 1) {
        C scores[1] = {};
        UNROLL for (int k = 0; k < 16; ++k) {
          int t = (wn + base_tile * WN) * 16 + (lane & 7) + (lane & 16) / 2;
          int col = k * 32 + (lane & 8) * 2;
          u32 addr = smbase + sw(t, col);
          F b;
          asm("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, "
              "[%4];"
              : "=r"(b.f[0]), "=r"(b.f[1]), "=r"(b.f[2]), "=r"(b.f[3])
              : "r"(addr)
              : "memory");
          mma(scores[0], qfrag[k], b);
        }
        int nt = wn + base_tile * WN;
        UNROLL for (int rr = 0; rr < 2; ++rr) {
          u32 z[4];
          UNROLL for (int i = 0; i < 4; ++i) {
            int t = nt * 16 + quad + i * 4;
            float ksc = scales[t];
            float p = ksc > 0.f
                          ? ex2((float)scores[0].c[rr * 4 + i] * qs[rr] * ksc *
                                scale)
                          : 0.f;
            den[rr][i % lanes_per_sum] += p;
            float norm = p * (ksc * factor);
            z[i] = round_nearest(norm < 255.f ? norm : 255.f);
            float residual = __builtin_fabsf(norm - (float)z[i]);
            bool unsafe = ksc > 0.f && !(p > 1.e-16f && p < 1.e16f);
            err[rr][i % lanes_per_sum] += unsafe ? __builtin_inff() : residual;
          }
          u32 high_word = pack_probabilities(z);
          int peer = (lane & 16) | (quad << 2) | (lr & 3);
          int offset =
              (hm * (BN / 32) + nt / 2) * 128 + (rr * 2 + (nt & 1)) * 32 + peer;
          packed[offset] = trans8(shfl(-1, high_word, peer, 31));
        }
      }
      sync();
      UNROLL for (int k = 0; k < BN / 32; ++k) {
        F ah[head_tiles];
        UNROLL for (int m = 0; m < head_tiles; ++m)
            UNROLL for (int i = 0; i < 4; ++i) {
          int off = ((pv_head + m * pv_head_warps) * (BN / 32) + k) * 128 +
                    i * 32 + lane;
          ah[m].f[i] = packed[off];
        }
        UNROLL for (int j = 0; j < feature_tiles; ++j) {
          int t = k * 32 + quad * 4 + (lr & 3);
          int col = 16 * (pv_feature + j * pv_feature_warps) + (lane >> 4) * 4;
          F b = {{trans8(word(sv, t, col)), trans8(word(sv, t + 16, col)),
                  trans8(word(sv, t, col + 8)),
                  trans8(word(sv, t + 16, col + 8))}};
          UNROLL for (int m = 0; m < head_tiles; ++m)
            umma(value_acc[m][j], ah[m], b);
        }
      }
    }
    if (K > 0) {
      int slot = (last_src / BN) % 2;
      wait0(0);
      sync();
      S<i8> *sv = tiles + slot * BN * 512;
      u32 smbase = shared + slot * BN * 512;
      S<float> *scales = allscales + slot * BN;
      UNROLL for (int base_tile = 0; base_tile < NT; base_tile += 1) {
        C scores[1] = {};
        UNROLL for (int k = 0; k < 16; ++k) {
          int t = (wn + base_tile * WN) * 16 + (lane & 7) + (lane & 16) / 2;
          int col = k * 32 + (lane & 8) * 2;
          u32 addr = smbase + sw(t, col);
          F b;
          asm("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, "
              "[%4];"
              : "=r"(b.f[0]), "=r"(b.f[1]), "=r"(b.f[2]), "=r"(b.f[3])
              : "r"(addr)
              : "memory");
          mma(scores[0], qfrag[k], b);
        }
        int nt = wn + base_tile * WN;
        UNROLL for (int rr = 0; rr < 2; ++rr) {
          u32 z[4], low[4];
          UNROLL for (int i = 0; i < 4; ++i) {
            int t = nt * 16 + quad + i * 4;
            float ksc = scales[t];
            float p = ksc > 0.f
                          ? ex2((float)scores[0].c[rr * 4 + i] * qs[rr] * ksc *
                                scale)
                          : 0.f;
            den[rr][i % lanes_per_sum] += p;
            float norm = p * (ksc * factor);
            z[i] = round_nearest(norm < 255.f ? norm : 255.f);
            float delta = norm - (float)z[i];
            // Reuse the resident V tile for a second, signed INT8 product.
            float extra = delta * residual_radix;
            float clipped =
                extra < 127.f ? (extra > -128.f ? extra : -128.f) : 127.f;
            int code = round_nearest(clipped);
            low[i] = (u32)code;
            delta -= (float)code / residual_radix;
            float residual = __builtin_fabsf(delta);
            bool unsafe = ksc > 0.f && !(p > 1.e-16f && p < 1.e16f);
            err[rr][i % lanes_per_sum] += unsafe ? __builtin_inff() : residual;
          }
          u32 high_word = pack_probabilities(z);
          int peer = (lane & 16) | (quad << 2) | (lr & 3);
          int offset =
              (hm * (BN / 32) + nt / 2) * 128 + (rr * 2 + (nt & 1)) * 32 + peer;
          packed[offset] = trans8(shfl(-1, high_word, peer, 31));
          low_packed[offset] =
              trans8(shfl(-1, pack_probabilities(low), peer, 31));
        }
      }
      sync();
      UNROLL for (int k = 0; k < BN / 32; ++k) {
        F ah[head_tiles];
        UNROLL for (int m = 0; m < head_tiles; ++m)
            UNROLL for (int i = 0; i < 4; ++i) {
          int off = ((pv_head + m * pv_head_warps) * (BN / 32) + k) * 128 +
                    i * 32 + lane;
          ah[m].f[i] = packed[off];
        }
        UNROLL for (int j = 0; j < feature_tiles; ++j) {
          int t = k * 32 + quad * 4 + (lr & 3);
          int col = 16 * (pv_feature + j * pv_feature_warps) + (lane >> 4) * 4;
          F b = {{trans8(word(sv, t, col)), trans8(word(sv, t + 16, col)),
                  trans8(word(sv, t, col + 8)),
                  trans8(word(sv, t + 16, col + 8))}};
          UNROLL for (int m = 0; m < head_tiles; ++m)
            umma(value_acc[m][j], ah[m], b);
        }
      }
      UNROLL for (int m = 0; m < head_tiles; ++m)
          UNROLL for (int j = 0; j < feature_tiles; ++j)
              UNROLL for (int e = 0; e < 8; ++e) value_acc[m][j].c[e] *=
                  residual_radix;
      UNROLL for (int k = 0; k < BN / 32; ++k) {
        F ah[head_tiles];
        UNROLL for (int m = 0; m < head_tiles; ++m)
            UNROLL for (int i = 0; i < 4; ++i) {
          int off = ((pv_head + m * pv_head_warps) * (BN / 32) + k) * 128 +
                    i * 32 + lane;
          ah[m].f[i] = low_packed[off];
        }
        UNROLL for (int j = 0; j < feature_tiles; ++j) {
          int t = k * 32 + quad * 4 + (lr & 3);
          int col = 16 * (pv_feature + j * pv_feature_warps) + (lane >> 4) * 4;
          F b = {{trans8(word(sv, t, col)), trans8(word(sv, t + 16, col)),
                  trans8(word(sv, t, col + 8)),
                  trans8(word(sv, t + 16, col + 8))}};
          UNROLL for (int m = 0; m < head_tiles; ++m)
            mma(value_acc[m][j], ah[m], b);
        }
      }
    }
  } else {
    for (int src = 0; src < K; src += BN) {
      int slot = (src / BN) % 2;
      wait0(0);
      sync();
      S<i8> *sv = tiles + slot * BN * 512;
      u32 smbase = shared + slot * BN * 512;
      S<float> *scales = allscales + slot * BN;
      if (src + BN < K)
        copy(src + BN, 1 - slot, ahead);
      ahead = index_for(src + 2 * BN);
      constexpr int score_tiles = ROPE ? NT : 1;
      UNROLL for (int base_tile = 0; base_tile < NT;
                  base_tile += score_tiles) {
        C scores[score_tiles] = {};
        UNROLL for (int k = 0; k < 16; ++k) {
          UNROLL for (int j = 0; j < score_tiles; ++j) {
            int t = (wn + (base_tile + j) * WN) * 16 + (lane & 7) +
                    (lane & 16) / 2;
            int col = k * 32 + (lane & 8) * 2;
            u32 addr = smbase + sw(t, col);
            F b;
            asm("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, "
                "[%4];"
                : "=r"(b.f[0]), "=r"(b.f[1]), "=r"(b.f[2]), "=r"(b.f[3])
                : "r"(addr)
                : "memory");
            mma(scores[j], qfrag[k], b);
          }
        }
        UNROLL for (int j = 0; j < score_tiles; ++j) {
          int nt = wn + (base_tile + j) * WN;
          FC rrscore = {};
          if constexpr (ROPE) {
            UNROLL for (int k = 0; k < 4; ++k) {
              int tt = nt * 16 + (lane & 7) + (lane & 16) / 2;
              int col = k * 32 + (lane & 8) * 2;
              u32 addr = shared + 2 * BN * 512 + slot * BN * 128 + tt * 128 +
                         (col ^ ((tt & 7) * 16));
              F f;
              asm("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, "
                  "[%4];"
                  : "=r"(f.f[0]), "=r"(f.f[1]), "=r"(f.f[2]), "=r"(f.f[3])
                  : "r"(addr)
                  : "memory");
              fmma(rrscore, qrfrag[k], f);
            }
          }
          UNROLL for (int rr = 0; rr < 2; ++rr) {
            u32 z[4];
            UNROLL for (int i = 0; i < 4; ++i) {
              int t = nt * 16 + quad + i * 4;
              float ksc = scales[t];
              float score =
                  (float)scores[j].c[rr * 4 + i] + rrscore.c[rr * 4 + i];
              float log2_weight = score * qs[rr] * ksc * scale;
              float p = ksc > 0.f ? ex2(log2_weight) : 0.f;
              den[rr][i % lanes_per_sum] += p;
              float norm = p * (ksc * factor);
              z[i] = round_nearest(norm < 255.f ? norm : 255.f);
              float residual = __builtin_fabsf(norm - (float)z[i]);
              bool unsafe = ksc > 0.f && !(p > 1.e-16f && p < 1.e16f);
              err[rr][i % lanes_per_sum] +=
                  unsafe ? __builtin_inff() : residual;
            }
            u32 high_word = pack_probabilities(z);
            int peer = (lane & 16) | (quad << 2) | (lr & 3);
            int offset = (hm * (BN / 32) + nt / 2) * 128 +
                         (rr * 2 + (nt & 1)) * 32 + peer;
            packed[offset] = trans8(shfl(-1, high_word, peer, 31));
          }
        }
      }
      sync();
      UNROLL for (int k = 0; k < BN / 32; ++k) {
        F ah[head_tiles];
        UNROLL for (int m = 0; m < head_tiles; ++m)
            UNROLL for (int i = 0; i < 4; ++i) {
          int off = ((pv_head + m * pv_head_warps) * (BN / 32) + k) * 128 +
                    i * 32 + lane;
          ah[m].f[i] = packed[off];
        }
        UNROLL for (int j = 0; j < feature_tiles; ++j) {
          int t = k * 32 + quad * 4 + (lr & 3);
          int col = 16 * (pv_feature + j * pv_feature_warps) + (lane >> 4) * 4;
          F b = {{trans8(word(sv, t, col)), trans8(word(sv, t + 16, col)),
                  trans8(word(sv, t, col + 8)),
                  trans8(word(sv, t + 16, col + 8))}};
          UNROLL for (int m = 0; m < head_tiles; ++m)
            umma(value_acc[m][j], ah[m], b);
        }
      }
    }
  }
  UNROLL for (int r = 0; r < 2; ++r) {
    float z = den[r][0];
    if constexpr (lanes_per_sum == 2)
      z += den[r][1];
    z += __builtin_bit_cast(float,
                            shfl(-1, __builtin_bit_cast(int, z), lane ^ 1, 31));
    z += __builtin_bit_cast(float,
                            shfl(-1, __builtin_bit_cast(int, z), lane ^ 2, 31));
    float a = err[r][0];
    if constexpr (lanes_per_sum == 2)
      a += err[r][1];
    a += __builtin_bit_cast(float,
                            shfl(-1, __builtin_bit_cast(int, a), lane ^ 1, 31));
    a += __builtin_bit_cast(float,
                            shfl(-1, __builtin_bit_cast(int, a), lane ^ 2, 31));
    if (quad == 0) {
      sums[wn * BH + head + 8 * r] = z;
      sums[WN * BH + wn * BH + head + 8 * r] = a;
    }
  }
  sync();
  UNROLL for (int m = 0; m < head_tiles; ++m)
      UNROLL for (int r = 0; r < 2; ++r) {
    int hr = (pv_head + m * pv_head_warps) * 16 + lr + 8 * r;
    float total = 0;
    UNROLL for (int n = 0; n < WN; ++n) total += sums[n * BH + hr];
    float unit = anchor / FACTOR;
    float delta = 0;
    UNROLL for (int nn = 0; nn < WN; ++nn) delta += sums[(nn + WN) * BH + hr];
    int ix = dstrow * 64 + headblock * BH + hr;
    if constexpr (PARTS == 1)
      unit /= total > 0 ? total : 1.f;
    if (quad == 0 && pv_feature == 0) {
      // Multiplication by 128 bounds the error for every signed value byte.
      float bound = delta * unit * 128.f;
      if (!(anchor <= 1.e16f && total < 1.e30f))
        bound = __builtin_inff();
      ((G<float> *)errp)[ix] = bound;
      if constexpr (PARTS == 1)
        ((G<float> *)lsep)[ix] =
            total > 0 ? lg2(total) * .6931471805599453f : __builtin_inff();
      else
        ((G<float> *)lsep)[ix] = total;
    }
    UNROLL for (int j = 0; j < feature_tiles; ++j)
        UNROLL for (int a = 0; a < 4; ++a) {
      int e = r * 4 + a;
      float out = ((float)value_acc[m][j].c[e]) *
                  (REFINE_LAST ? unit / residual_radix : unit);
      auto dest = (u64)ix * 512 + (pv_feature + j * pv_feature_warps) * 16 +
                  quad + a * 4;
      if constexpr (PARTS == 1)
        ((G<u16> *)outp)[dest] = bf(out);
      else
        ((G<float> *)outp)[dest] = out;
    }
  }
  return tid;
}
"""
