# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native Ascend INT8xINT8 Cube-Vector pipeline for group128 W8A16 BF16 MoE.

INT8 weights move from GM through L1 to L0B. BF16 activations are quantized
per token and K128 group. Two L0 operand banks overlap LoadData with MMAD.
Fixpipe writes the rescaled INT32 partial products as FP16.
"""

import weakref
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from torch.utils.weak import WeakTensorKeyDictionary

try:
    import triton.experimental.tle as tle
except (AttributeError, ImportError, RuntimeError):
    tle = None

try:
    import triton.experimental.tle.language.raw as tle_raw
except (AttributeError, ImportError, RuntimeError):
    tle_raw = None

from flaggems_vllm.runtime.backend._ascend._marlin_gemm import weight_cache_offset
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import silu_mul
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

GROUP_SIZE = 128

# CommonIR tile.Pipe IDs for MMAD, L1 reads and GM-to-L1 transfers.
TILE_PIPE_M = tl.constexpr(0)
TILE_PIPE_MTE1 = tl.constexpr(2)
TILE_PIPE_MTE2 = tl.constexpr(3)

# IEEE FP32 encoding of 2^-7 = 1/128 (masked to top 19 bits for Ascend DEQSCALE).
# For K=128 signed INT8 dot products, |dot| <= 128 * 127 * 128 = 2,080,768, so
# |dot * 2^-7| <= 16,256 < 65,504 (FP16 max) and can never overflow FP16.
_DEQ_SCALE_INV128 = tl.constexpr(0x3C000000)
_QUANT_MODE_DEQF16 = tl.constexpr(11)
_L0C_DB_MAX_ELEMS = 16384
_SPLIT_MAX_PARTIAL_BYTES = 256 << 20
_REQUIRED_TLE_FEATURES = (
    "dsa.alloc",
    "dsa.subview",
    "dsa.to_buffer",
    "dsa.to_tensor",
    "dsa.tile_set_flag",
    "dsa.tile_wait_flag",
    "raw.call",
)
_REQUIRED_TLE_ATTRS = (
    *_REQUIRED_TLE_FEATURES,
    "dsa.ascend.L1",
    "dsa.ascend.L0C",
)

_CUBE_WEIGHT_CACHE: WeakTensorKeyDictionary = WeakTensorKeyDictionary()


@lru_cache(maxsize=1)
def native_int8_cube_available() -> bool:
    if tle is None or tle_raw is None:
        return False
    try:
        if not tle.is_tle_supported(_REQUIRED_TLE_FEATURES):
            return False
    except AttributeError:
        pass
    if not has_triton_tle_attrs(_REQUIRED_TLE_ATTRS):
        return False
    try:
        from triton.experimental.tle.language.dsa.ascend import (
            custom_ops as ascend_ops,
        )

        required = (
            ascend_ops.QUANT_MODE_DEQF16,
            ascend_ops.data_copy_gm2l1_nd2nz,
            ascend_ops.fixpipe_l0c2gm,
            ascend_ops.load_data_l12l0a,
            ascend_ops.load_data_l12l0b,
            ascend_ops.mmad_s8,
        )
    except (ImportError, AttributeError, RuntimeError):
        return False
    return all(op is not None for op in required)


@triton.jit(do_not_specialize=["TOTAL_BYTES"])
def _prepare_int8_weights_kernel(
    W,
    Q,
    TOTAL_BYTES,
    BLOCK: tl.constexpr,
):
    """Convert contiguous uint8b128 codes to signed int8 via XOR 0x80."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    num_blocks = tl.cdiv(TOTAL_BYTES, BLOCK)
    for blk in range(pid, num_blocks, stride):
        idx = blk * BLOCK + offs
        mask = idx < TOTAL_BYTES
        v = tl.load(W + idx, mask, other=0)
        tl.store(Q + idx, (v ^ 0x80).to(tl.int8, bitcast=True), mask)


@triton.jit(do_not_specialize=["E", "N", "G"])
def _transpose_scales_kernel(
    S,
    T,
    E,
    N,
    G,
    BN: tl.constexpr,
    GP: tl.constexpr,
):
    """Transpose scales from (E, N, G) to (E, G, N) so N is contiguous per group."""
    ntiles_n = tl.cdiv(N, BN)
    tasks = E * ntiles_n
    n64 = tl.full((), 0, tl.int64) + N
    g64 = tl.full((), 0, tl.int64) + G
    ns = tl.arange(0, BN)
    gs = tl.arange(0, GP)
    for pid in range(tl.program_id(0), tasks, tl.num_programs(0)):
        e = (pid // ntiles_n).to(tl.int64)
        n0 = (pid % ntiles_n) * BN
        n_idx = n0 + ns
        mask = (n_idx[:, None] < N) & (gs[None, :] < G)
        vals = tl.load(
            S + (e * n64 + n_idx[:, None].to(tl.int64)) * g64 + gs[None, :],
            mask,
            other=0,
        )
        t_mask = (gs[:, None] < G) & (n_idx[None, :] < N)
        tl.store(
            T + (e * g64 + gs[:, None].to(tl.int64)) * n64 + n_idx[None, :],
            tl.trans(vals),
            t_mask,
        )


def prepare_int8_cube_weights(weight: torch.Tensor, scale: torch.Tensor):
    """Prepare contiguous signed (E, N, K) int8 weights and (E, K//128, N) scales."""
    # Inference tensors do not track _version and may be mutated in place, so
    # skip cross-call caching when version counters are unavailable.
    try:
        w_version = weight._version
        s_version = scale._version
    except RuntimeError:
        w_version = None
        s_version = None
    stream_id = torch.npu.current_stream(weight.device).npu_stream
    meta = (
        w_version,
        s_version,
        weight.data_ptr(),
        scale.data_ptr(),
        tuple(weight.shape),
        tuple(scale.shape),
        weight.dtype,
        scale.dtype,
        stream_id,
    )
    if w_version is not None:
        entry = _CUBE_WEIGHT_CACHE.get(weight)
        if entry is not None and entry[0]() is scale and entry[1] == meta:
            return entry[2], entry[3]

    e, n, k = weight.shape
    g = k // GROUP_SIZE
    q = torch.empty((e, n, k), device=weight.device, dtype=torch.int8)
    s_kn = torch.empty((e, g, n), device=scale.device, dtype=scale.dtype)
    vec_cores = get_device_core_counts(weight.device)[1]
    total_bytes = weight.numel()
    block = 8192
    _prepare_int8_weights_kernel[(min(triton.cdiv(total_bytes, block), vec_cores),)](
        weight, q, total_bytes, BLOCK=block, num_warps=1, multibuffer=True
    )
    bn = 64 if g <= 64 else 32
    gp = max(8, triton.next_power_of_2(g))
    tasks = e * triton.cdiv(n, bn)
    _transpose_scales_kernel[(min(tasks, vec_cores),)](
        scale, s_kn, e, n, g, bn, gp, num_warps=1, multibuffer=False
    )
    if w_version is not None:
        _CUBE_WEIGHT_CACHE[weight] = (weakref.ref(scale), meta, q, s_kn)
    return q, s_kn


@triton.jit(do_not_specialize=["NUM_GROUPS"])
def _quantize_g128_kernel(
    X,
    XQ,
    XS,
    NUM_GROUPS,
    GB: tl.constexpr,
):
    """Dynamically quantize BF16 rows per K=128 group to INT8 + FP32 scale*128."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    num_blocks = tl.cdiv(NUM_GROUPS, GB)
    g_offs = tl.arange(0, GB)
    k_offs = tl.arange(0, 128)
    for blk in range(pid, num_blocks, stride):
        g = blk.to(tl.int64) * GB + g_offs.to(tl.int64)
        g_mask = g < NUM_GROUPS
        vals = tl.load(
            X + g[:, None] * 128 + k_offs[None, :],
            g_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(vals), axis=1)
        scale = amax * (128.0 / 127.0)
        inv = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        q = tl.clamp(tl.floor(vals * inv[:, None] + 0.5), -127.0, 127.0).to(tl.int8)
        tl.store(XQ + g[:, None] * 128 + k_offs[None, :], q, g_mask[:, None])
        tl.store(XS + g, scale, g_mask)


def quantize_activations_g128(x: torch.Tensor):
    """Quantize (rows, K) BF16 tensor per K=128 group to INT8 + FP32 scale*128."""
    rows, k = x.shape
    g = k // GROUP_SIZE
    xq = torch.empty((rows, k), device=x.device, dtype=torch.int8)
    xs = torch.empty((rows, g), device=x.device, dtype=torch.float32)
    num_groups = rows * g
    gb = 16 if num_groups >= 640 else 8
    vec_cores = get_device_core_counts(x.device)[1]
    grid = min(triton.cdiv(num_groups, gb), vec_cores)
    _quantize_g128_kernel[(grid,)](
        x, xq, xs, num_groups, GB=gb, num_warps=1, multibuffer=True
    )
    return xq, xs


@triton.jit(do_not_specialize=["M", "T", "K", "G"])
def _quantize_and_scatter_g128_kernel(
    X,
    Inv,
    PackedXQ,
    PackedXS,
    M,
    T,
    K,
    G,
    GK: tl.constexpr,
):
    """Fused per-K128 BF16->INT8 quantization and compact expert-order scatter."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    n_chunks_g = G // GK
    k64 = tl.full((), 0, tl.int64) + K
    g64 = tl.full((), 0, tl.int64) + G
    total_tasks = M * n_chunks_g
    gk = tl.arange(0, GK).to(tl.int64)
    k_offs = tl.arange(0, 128).to(tl.int64)
    for task in range(pid, total_tasks, stride):
        tok = (task // n_chunks_g).to(tl.int64)
        g0 = (task % n_chunks_g) * GK
        g_idx = g0 + gk
        vals = tl.load(X + tok * k64 + g_idx[:, None] * 128 + k_offs[None, :]).to(
            tl.float32
        )
        amax = tl.max(tl.abs(vals), axis=1)
        scale = amax * (128.0 / 127.0)
        inv = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        q = tl.clamp(tl.floor(vals * inv[:, None] + 0.5), -127.0, 127.0).to(tl.int8)
        for rank in range(T):
            row = tl.load(Inv + tok * T + rank).to(tl.int64)
            with tle.dsa.hint(inter_no_alias=True):
                tl.store(
                    PackedXQ + row * k64 + g_idx[:, None] * 128 + k_offs[None, :],
                    q,
                )
                tl.store(PackedXS + row * g64 + g_idx, scale)


@triton.jit(do_not_specialize=["R", "N", "G"])
def _swiglu_quant_g128_kernel(
    H,
    AQ,
    AS,
    R,
    N,
    G,
    GB: tl.constexpr,
):
    """Fused SwiGLU(gate, up) + per-K128 INT8 activation quantization (row-major AS)."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    n64 = tl.full((), 0, tl.int64) + N
    g64 = tl.full((), 0, tl.int64) + G
    total_groups = R * G
    num_blocks = tl.cdiv(total_groups, GB)
    g_offs = tl.arange(0, GB)
    k_offs = tl.arange(0, 128)
    for blk in range(pid, num_blocks, stride):
        gid = blk.to(tl.int64) * GB + g_offs.to(tl.int64)
        g_mask = gid < total_groups
        row = gid // g64
        col_g = (gid % g64) * 128
        base = row[:, None] * (2 * n64) + col_g[:, None] + k_offs[None, :]
        gate = tl.load(H + base, g_mask[:, None], other=0.0).to(tl.float32)
        up = tl.load(H + base + n64, g_mask[:, None], other=0.0).to(tl.float32)
        act = silu_mul(gate, up)
        amax = tl.max(tl.abs(act), axis=1)
        scale = amax * (128.0 / 127.0)
        inv = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        q = tl.clamp(tl.floor(act * inv[:, None] + 0.5), -127.0, 127.0).to(tl.int8)
        tl.store(AQ + gid[:, None] * 128 + k_offs[None, :], q, g_mask[:, None])
        tl.store(AS + gid, scale, g_mask)


@triton.jit(do_not_specialize=["R", "R_STRIDE", "N"])
def _swiglu_quant_shortk_kernel(
    H,
    AQ,
    AS_g,
    R,
    R_STRIDE,
    N,
    G: tl.constexpr,
    RB: tl.constexpr,
):
    """Fused SwiGLU + per-K128 quantization writing group-major contiguous AS (G, R_pad)."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    n64 = tl.full((), 0, tl.int64) + N
    num_blocks = tl.cdiv(R_STRIDE, RB)
    r_offs = tl.arange(0, RB).to(tl.int64)
    k_offs = tl.arange(0, 128).to(tl.int64)
    for blk in range(pid, num_blocks, stride):
        row = blk.to(tl.int64) * RB + r_offs
        r_mask = row < R
        pad_mask = row < R_STRIDE
        base0 = row[:, None] * (2 * n64) + k_offs[None, :]
        gate0 = tl.load(H + base0, r_mask[:, None], other=0.0).to(tl.float32)
        up0 = tl.load(H + base0 + n64, r_mask[:, None], other=0.0).to(tl.float32)
        act0 = silu_mul(gate0, up0)
        amax0 = tl.max(tl.abs(act0), axis=1)
        scale0 = amax0 * (128.0 / 127.0)
        inv0 = tl.where(amax0 > 0.0, 127.0 / amax0, 0.0)
        q0 = tl.clamp(tl.floor(act0 * inv0[:, None] + 0.5), -127.0, 127.0).to(tl.int8)
        tl.store(AQ + row[:, None] * n64 + k_offs[None, :], q0, r_mask[:, None])
        tl.store(AS_g + row, tl.where(r_mask, scale0, 0.0), pad_mask)
        if G == 2:
            base1 = base0 + 128
            gate1 = tl.load(H + base1, r_mask[:, None], other=0.0).to(tl.float32)
            up1 = tl.load(H + base1 + n64, r_mask[:, None], other=0.0).to(tl.float32)
            act1 = silu_mul(gate1, up1)
            amax1 = tl.max(tl.abs(act1), axis=1)
            scale1 = amax1 * (128.0 / 127.0)
            inv1 = tl.where(amax1 > 0.0, 127.0 / amax1, 0.0)
            q1 = tl.clamp(tl.floor(act1 * inv1[:, None] + 0.5), -127.0, 127.0).to(
                tl.int8
            )
            tl.store(
                AQ + row[:, None] * n64 + 128 + k_offs[None, :], q1, r_mask[:, None]
            )
            tl.store(AS_g + R_STRIDE + row, tl.where(r_mask, scale1, 0.0), pad_mask)


def swiglu_and_quantize_g128(h: torch.Tensor, group_major_pad: int = 0):
    """Apply SwiGLU to (R, 2N) BF16 and quantize to (R, N) int8 + FP32 scales."""
    r, two_n = h.shape
    n = two_n // 2
    g = n // GROUP_SIZE
    aq = torch.empty((r, n), device=h.device, dtype=torch.int8)
    vec_cores = get_device_core_counts(h.device)[1]
    if group_major_pad > 0 and g in (1, 2):
        r_stride = r + group_major_pad
        a_s = torch.empty((g, r_stride), device=h.device, dtype=torch.float32)
        rb = 16 if r_stride >= 640 else 8
        grid = min(triton.cdiv(r_stride, rb), vec_cores)
        _swiglu_quant_shortk_kernel[(grid,)](
            h, aq, a_s, r, r_stride, N=n, G=g, RB=rb, num_warps=1, multibuffer=True
        )
        return aq, a_s
    a_s = torch.empty((r, g), device=h.device, dtype=torch.float32)
    total_groups = r * g
    gb = 16 if total_groups >= 640 else 8
    grid = min(triton.cdiv(total_groups, gb), vec_cores)
    _swiglu_quant_g128_kernel[(grid,)](
        h, aq, a_s, r, N=n, G=g, GB=gb, num_warps=1, multibuffer=True
    )
    return aq, a_s


@triton.jit(do_not_specialize=["E"])
def _compact_offsets_and_tiles_kernel(
    Counts,
    Offsets,
    TileStarts,
    NumMTiles,
    E,
    EP: tl.constexpr,
    BM: tl.constexpr,
):
    """Compute compact expert row offsets and flat M-tile prefix offsets (no scatter)."""
    ei = tl.arange(0, EP)
    count = tl.load(Counts + ei, ei < E, other=0)
    # Row/tile counts fit IEEE FP32 exactly (<= 2^24), avoiding slow INT32 cumsum.
    end = tl.cumsum(count.to(tl.float32), 0).to(tl.int32)
    tl.store(Offsets + ei, end - count, ei < E)
    tl.store(Offsets + E, tl.sum(count, 0))
    nt = tl.cdiv(count, BM)
    tend = tl.cumsum(nt.to(tl.float32), 0).to(tl.int32)
    tl.store(TileStarts + ei, tend - nt, ei < E)
    tl.store(NumMTiles, tl.sum(nt, 0))


@triton.jit(do_not_specialize=["R", "CHUNKS", "E"])
def _compact_scatter_routes_and_tiles(
    IDs,
    ChunkStarts,
    Counts,
    Offsets,
    TileStarts,
    Inv,
    TileExpert,
    TileRowStart,
    TileRowCount,
    R,
    CHUNKS,
    E,
    EP: tl.constexpr,
    BM: tl.constexpr,
    B: tl.constexpr,
    HAS_CHUNKS: tl.constexpr,
):
    """Scatter compact route indices and build flat M-tile descriptors in one launch."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    if pid < CHUNKS:
        route = pid * B + tl.arange(0, B)
        expert = tl.load(IDs + route, route < R, other=0).to(tl.int32)
        bins = tl.arange(0, EP)
        starts = tl.load(Offsets + bins, bins < E, other=0)
        if HAS_CHUNKS:
            starts += tl.load(ChunkStarts + pid * E + bins, bins < E, other=0)
        begin = tl.gather(starts.to(tl.float32, bitcast=True), expert, 0).to(
            tl.int32, bitcast=True
        )
        row = begin + tl.load(Inv + route, route < R, other=0)
        tl.store(Inv + route, row, route < R)
    for e_idx in range(pid, E, stride):
        c = tl.load(Counts + e_idx)
        if c > 0:
            base_row = tl.load(Offsets + e_idx)
            t0 = tl.load(TileStarts + e_idx)
            num_t = tl.cdiv(c, BM)
            for ti in range(num_t):
                r_off = ti * BM
                rc = tl.minimum(c - r_off, BM)
                tl.store(TileExpert + t0 + ti, e_idx)
                tl.store(TileRowStart + t0 + ti, base_row + r_off)
                tl.store(TileRowCount + t0 + ti, rc)


def route_quantize_and_pack(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    e: int,
    bm: int,
):
    """Route tokens, build flat M-tile table, and fuse BF16->INT8 quantize + scatter."""
    from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe import (
        count_routes,
        prefix_route_chunks,
    )

    m, k = x.shape
    t = topk_ids.shape[1]
    r = m * t
    g = k // GROUP_SIZE
    vec_cores = get_device_core_counts(x.device)[1]
    ep = max(32, triton.next_power_of_2(e))
    opts = {"device": x.device, "dtype": torch.int32}
    counts = torch.empty(e, **opts)
    offsets = torch.empty(e + 1, **opts)
    tile_starts = torch.empty(e, **opts)
    num_m_tiles = torch.empty(1, **opts)
    inv = torch.empty(r, **opts)
    max_m_tiles = triton.cdiv(r, bm) + min(e, r)
    tile_expert = torch.empty(max_m_tiles, **opts)
    tile_row_start = torch.empty(max_m_tiles, **opts)
    tile_row_count = torch.empty(max_m_tiles, **opts)

    route_block = min(1024, max(32, triton.next_power_of_2(triton.cdiv(r, vec_cores))))
    chunks = triton.cdiv(r, route_block)
    chunk_counts = torch.empty((chunks, e), **opts) if chunks > 1 else counts
    count_routes[(chunks,)](
        topk_ids,
        chunk_counts,
        inv,
        r,
        e,
        ep,
        route_block,
        num_warps=1,
        multibuffer=False,
    )
    if chunks > 1:
        prefix_route_chunks[(triton.cdiv(e, 16),)](
            chunk_counts, counts, e, chunks, min(32, triton.next_power_of_2(chunks))
        )
    _compact_offsets_and_tiles_kernel[(1,)](
        counts,
        offsets,
        tile_starts,
        num_m_tiles,
        e,
        ep,
        bm,
        num_warps=1,
        multibuffer=False,
    )
    _compact_scatter_routes_and_tiles[(max(chunks, min(e, vec_cores)),)](
        topk_ids,
        chunk_counts,
        counts,
        offsets,
        tile_starts,
        inv,
        tile_expert,
        tile_row_start,
        tile_row_count,
        r,
        chunks,
        e,
        ep,
        bm,
        route_block,
        chunks > 1,
        num_warps=1,
        multibuffer=False,
    )

    packed_xq = torch.empty((r, k), device=x.device, dtype=torch.int8)
    packed_xs = torch.empty((r, g), device=x.device, dtype=torch.float32)
    if m >= 40 and g % 32 == 0:
        gk = 32
    elif m * (g // 16) >= 40 and g % 16 == 0:
        gk = 16
    elif g % 8 == 0:
        gk = 8
    elif g % 4 == 0:
        gk = 4
    elif g % 2 == 0:
        gk = 2
    else:
        gk = 1
    total_q_tasks = m * (g // gk)
    _quantize_and_scatter_g128_kernel[(min(total_q_tasks, vec_cores),)](
        x,
        inv,
        packed_xq,
        packed_xs,
        m,
        t,
        K=k,
        G=g,
        GK=gk,
        num_warps=1,
        multibuffer=True,
    )
    return (
        packed_xq,
        packed_xs,
        tile_expert,
        tile_row_start,
        tile_row_count,
        num_m_tiles,
        max_m_tiles,
        inv,
    )


@triton.jit
def _copy_moe_chunk_to_l1(
    AQ,
    WQ,
    a_l1,
    b_l1,
    row_start,
    expert64,
    col,
    actual_rows,
    k_off,
    weight_offset,
    k_dim,
    n_dim,
    L1_CHUNK_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    k64 = tl.full((), 0, tl.int64) + k_dim
    n64 = tl.full((), 0, tl.int64) + n_dim
    k_u16 = (tl.full((), 0, tl.int32) + k_dim).to(tl.uint16)
    xa = AQ + row_start.to(tl.int64) * k64 + k_off
    wa = WQ + ((expert64 * n64 + col) * k64 + k_off + weight_offset)
    a_tensor = tle_raw.call(
        "ascend_data_copy_gm2l1_nd2nz",
        xa,
        1,
        actual_rows.to(tl.uint16),
        L1_CHUNK_K,
        0,
        k_u16,
        BM,
        1,
        0,
        out=tle.dsa.to_tensor(a_l1, writable=True),
    )
    tle.dsa.to_buffer(a_tensor, bind_buffer=a_l1)
    b_tensor = tle_raw.call(
        "ascend_data_copy_gm2l1_nd2nz",
        wa,
        1,
        BN,
        L1_CHUNK_K,
        0,
        k_u16,
        BN,
        1,
        0,
        out=tle.dsa.to_tensor(b_l1, writable=True),
    )
    tle.dsa.to_buffer(b_tensor, bind_buffer=b_l1)


@triton.jit
def _cube_mmad_chunk_deqf16(
    a_l1,
    b_l1,
    c_l0_0,
    c_l0_1,
    p_ptr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUPS_PER_CHUNK: tl.constexpr,
    DB_L0C: tl.constexpr,
):
    tile_elems: tl.constexpr = BM * BN
    tl.static_assert(BM * 128 <= 32768 and BN * 128 <= 32768)
    # Two 32 KiB operand banks let MTE1 stage the next group while Cube
    # consumes the current one. Each K128 group spans four NZ blocks.
    a = tle.dsa.to_tensor(a_l1, writable=False)
    b = tle.dsa.to_tensor(b_l1, writable=False)
    for ks in tl.static_range(0, GROUPS_PER_CHUNK):
        bank = ks & 1
        offset = bank * (32 * 1024)
        if ks >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        for row in tl.static_range(0, BM // 16):
            tle_raw.call(
                "ascend_load_data_l12l0a",
                offset + row * 16 * 128,
                a,
                ks * 4 * (BM // 16) + row,
                0,
                BM // 16,
                False,
                4,
                0,
                0,
            )
        tle_raw.call(
            "ascend_load_data_l12l0b",
            offset,
            b,
            ks * 4 * (BN // 16),
            0,
            1,
            False,
            4 * (BN // 16),
            0,
            0,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, ks & 1)
        if DB_L0C and ks % 2 == 1:
            acc = c_l0_1
        else:
            acc = c_l0_0
        res = tle_raw.call(
            "ascend_mmad_s8",
            offset,
            offset,
            BM,
            BN,
            128,
            False,
            0,
            False,
            False,
            False,
            0,
            False,
            False,
            True,
            out=tle.dsa.to_tensor(acc, writable=True),
        )
        tle.dsa.to_buffer(res, bind_buffer=acc)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, ks & 1)
        c_fix = tle.dsa.to_tensor(acc, writable=False)
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            p_ptr + ks * tile_elems,
            c_fix,
            BN,
            BM,
            BM,
            BN,
            _QUANT_MODE_DEQF16,
            _DEQ_SCALE_INV128,
            1,
            0,
            0,
            False,
            0,
            False,
        )
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    if GROUPS_PER_CHUNK > 1:
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)


@triton.jit(do_not_specialize=["weight_offset_u64", "n_dim"])
def _split_cube_taskdb_kernel(
    AQ,
    WQ,
    TileExpert,
    TileRowStart,
    TileRowCount,
    NumMTiles,
    P_all,
    weight_offset_u64,
    n_dim,
    K_DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DIRECT_ROUTES: tl.constexpr,
):
    """Pure-AIC task-double-buffered kernel for short K (128 or 256): zero drains."""
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    ntiles_n = n_dim // BN
    gpc: tl.constexpr = K_DIM // 128
    k_blocks: tl.constexpr = K_DIM // 32
    tile_elems: tl.constexpr = BM * BN
    wo = tl.full((), 0, tl.int64) + weight_offset_u64
    k_rt = tl.full((), K_DIM, tl.int32)
    n_mt = NumMTiles if DIRECT_ROUTES else tl.load(NumMTiles)
    total_tasks = n_mt * ntiles_n
    my_tasks = (total_tasks - pid + cores - 1) // cores
    one_row = tl.full((), 1, tl.int32)
    with al.scope(core_mode="cube"):
        a0 = tle.dsa.alloc([k_blocks, BM // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
        a1 = tle.dsa.alloc([k_blocks, BM // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
        b0 = tle.dsa.alloc([k_blocks, BN // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
        b1 = tle.dsa.alloc([k_blocks, BN // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
        c0 = tle.dsa.alloc([BN // 16, BM // 16, 16, 16], tl.int32, tle.dsa.ascend.L0C)
        c1 = tle.dsa.alloc([BN // 16, BM // 16, 16, 16], tl.int32, tle.dsa.ascend.L0C)
        if my_tasks > 0:
            t0 = pid
            mt0 = t0 // ntiles_n
            r0 = mt0 if DIRECT_ROUTES else tl.load(TileRowStart + mt0)
            rc0 = one_row if DIRECT_ROUTES else tl.load(TileRowCount + mt0)
            _copy_moe_chunk_to_l1(
                AQ,
                WQ,
                a0,
                b0,
                r0,
                tl.load(TileExpert + mt0).to(tl.int64),
                (t0 % ntiles_n) * BN,
                rc0,
                0,
                wo,
                k_rt,
                n_dim,
                K_DIM,
                BM,
                BN,
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
            for pair in range(my_tasks // 2):
                for bank in tl.static_range(2):
                    idx = pair * 2 + bank
                    t_cur = pid + idx * cores
                    if idx + 1 < my_tasks:
                        if idx >= 1:
                            tle.dsa.tile_wait_flag(
                                TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1 - bank
                            )
                        t_nxt = pid + (idx + 1) * cores
                        mt_nxt = t_nxt // ntiles_n
                        r_nxt = (
                            mt_nxt if DIRECT_ROUTES else tl.load(TileRowStart + mt_nxt)
                        )
                        e_nxt = tl.load(TileExpert + mt_nxt).to(tl.int64)
                        c_nxt = (t_nxt % ntiles_n) * BN
                        rc_nxt = (
                            one_row if DIRECT_ROUTES else tl.load(TileRowCount + mt_nxt)
                        )
                        if 1 - bank == 0:
                            _copy_moe_chunk_to_l1(
                                AQ,
                                WQ,
                                a0,
                                b0,
                                r_nxt,
                                e_nxt,
                                c_nxt,
                                rc_nxt,
                                0,
                                wo,
                                k_rt,
                                n_dim,
                                K_DIM,
                                BM,
                                BN,
                            )
                        else:
                            _copy_moe_chunk_to_l1(
                                AQ,
                                WQ,
                                a1,
                                b1,
                                r_nxt,
                                e_nxt,
                                c_nxt,
                                rc_nxt,
                                0,
                                wo,
                                k_rt,
                                n_dim,
                                K_DIM,
                                BM,
                                BN,
                            )
                        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1 - bank)
                    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank)
                    p_tile = P_all + t_cur.to(tl.int64) * gpc * tile_elems
                    if bank == 0:
                        _cube_mmad_chunk_deqf16(
                            a0, b0, c0, c1, p_tile, BM, BN, gpc, True
                        )
                    else:
                        _cube_mmad_chunk_deqf16(
                            a1, b1, c0, c1, p_tile, BM, BN, gpc, True
                        )
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank)
            if my_tasks % 2 == 1:
                t_last = pid + (my_tasks - 1) * cores
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
                p_tile = P_all + t_last.to(tl.int64) * gpc * tile_elems
                _cube_mmad_chunk_deqf16(a0, b0, c0, c1, p_tile, BM, BN, gpc, True)
                tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
            if my_tasks >= 2:
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)


@triton.jit(do_not_specialize=["R_STRIDE", "n_dim"])
def _split_vec_shortk_kernel(
    AS_g,
    WS,
    TileExpert,
    TileRowStart,
    TileRowCount,
    NumMTiles,
    P_all,
    Output,
    R_STRIDE,
    n_dim,
    K_DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    N_CHUNKS: tl.constexpr,
    DIRECT_ROUTES: tl.constexpr,
):
    """Pure-AIV mt-outer rescale using contiguous group-major AS and L2-hot P_all."""
    pid = tl.program_id(0)
    aiv_cores = tl.num_programs(0)
    ntiles_n = n_dim // BN
    n64 = tl.full((), 0, tl.int64) + n_dim
    cols_per_chunk = ntiles_n // N_CHUNKS
    gpc: tl.constexpr = K_DIM // 128
    tile_elems: tl.constexpr = BM * BN
    n_mt = NumMTiles if DIRECT_ROUTES else tl.load(NumMTiles)
    total_work = n_mt * N_CHUNKS
    vm = tl.arange(0, BM)
    vn = tl.arange(0, BN)
    for work in range(pid, total_work, aiv_cores):
        mt = work // N_CHUNKS
        nc = work % N_CHUNKS
        e = tl.load(TileExpert + mt).to(tl.int64)
        row_start = (
            mt.to(tl.int64)
            if DIRECT_ROUTES
            else tl.load(TileRowStart + mt).to(tl.int64)
        )
        rc = 1 if DIRECT_ROUTES else tl.load(TileRowCount + mt)
        xs0 = tl.load(AS_g + row_start + vm)
        if gpc == 2:
            xs1 = tl.load(AS_g + R_STRIDE + row_start + vm)
        p_base = (
            P_all
            + (mt.to(tl.int64) * ntiles_n + nc * cols_per_chunk) * gpc * tile_elems
        )
        ws0_base = WS + (e * gpc) * n64
        if gpc == 2:
            ws1_base = WS + (e * gpc + 1) * n64
        rmask = vm[:, None] < rc
        out_base = Output + (row_start + vm[:, None]) * n64
        for local_ci in range(cols_per_chunk):
            col = (nc * cols_per_chunk + local_ci) * BN
            p_tile = p_base + local_ci * gpc * tile_elems
            ws0 = tl.load(ws0_base + col + vn).to(tl.float32)
            p0 = tl.load(p_tile + vm[:, None] * BN + vn[None, :]).to(tl.float32)
            acc = (p0 * xs0[:, None]) * ws0[None, :]
            if gpc == 2:
                ws1 = tl.load(ws1_base + col + vn).to(tl.float32)
                p1 = tl.load(p_tile + tile_elems + vm[:, None] * BN + vn[None, :]).to(
                    tl.float32
                )
                acc = tl.fma(p1 * xs1[:, None], ws1[None, :], acc)
            tl.store(out_base + col + vn[None, :], acc.to(tl.bfloat16), rmask)


@triton.jit
def _moe_cube_stage_even(
    AQ,
    WQ,
    TileExpert,
    TileRowStart,
    TileRowCount,
    a_l1_0,
    a_l1_1,
    b_l1_0,
    b_l1_1,
    c_l0_0,
    c_l0_1,
    p_core,
    pid,
    cores,
    ntiles_n,
    l1_chunks,
    my_tasks,
    wo,
    topk,
    k_dim,
    n_dim,
    one_row,
    L1_CHUNK_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DB_L0C: tl.constexpr,
    DIRECT_ROUTES: tl.constexpr,
):
    groups_per_chunk: tl.constexpr = L1_CHUNK_K // 128
    bank_elems: tl.constexpr = groups_per_chunk * BM * BN
    total_steps = my_tasks * l1_chunks
    if total_steps > 0:
        t0 = pid
        mt0 = t0 // ntiles_n
        r0 = mt0 // topk if DIRECT_ROUTES else tl.load(TileRowStart + mt0)
        rc0 = one_row if DIRECT_ROUTES else tl.load(TileRowCount + mt0)
        _copy_moe_chunk_to_l1(
            AQ,
            WQ,
            a_l1_0,
            b_l1_0,
            r0,
            tl.load(TileExpert + mt0).to(tl.int64),
            (t0 % ntiles_n) * BN,
            rc0,
            0,
            wo,
            k_dim,
            n_dim,
            L1_CHUNK_K,
            BM,
            BN,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        for pair in range(total_steps // 2):
            for bank in tl.static_range(2):
                s = pair * 2 + bank
                if s + 1 < total_steps:
                    if s >= 1:
                        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1 - bank)
                    s_nxt = s + 1
                    idx_nxt = s_nxt // l1_chunks
                    ch_nxt = s_nxt % l1_chunks
                    t_nxt = pid + idx_nxt * cores
                    mt_nxt = t_nxt // ntiles_n
                    r_nxt = (
                        mt_nxt // topk
                        if DIRECT_ROUTES
                        else tl.load(TileRowStart + mt_nxt)
                    )
                    e_nxt = tl.load(TileExpert + mt_nxt).to(tl.int64)
                    c_nxt = (t_nxt % ntiles_n) * BN
                    rc_nxt = (
                        one_row if DIRECT_ROUTES else tl.load(TileRowCount + mt_nxt)
                    )
                    if 1 - bank == 0:
                        _copy_moe_chunk_to_l1(
                            AQ,
                            WQ,
                            a_l1_0,
                            b_l1_0,
                            r_nxt,
                            e_nxt,
                            c_nxt,
                            rc_nxt,
                            ch_nxt * L1_CHUNK_K,
                            wo,
                            k_dim,
                            n_dim,
                            L1_CHUNK_K,
                            BM,
                            BN,
                        )
                    else:
                        _copy_moe_chunk_to_l1(
                            AQ,
                            WQ,
                            a_l1_1,
                            b_l1_1,
                            r_nxt,
                            e_nxt,
                            c_nxt,
                            rc_nxt,
                            ch_nxt * L1_CHUNK_K,
                            wo,
                            k_dim,
                            n_dim,
                            L1_CHUNK_K,
                            BM,
                            BN,
                        )
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1 - bank)
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank)
                al.sync_block_wait(
                    "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
                )
                p_bank = p_core + bank * bank_elems
                if bank == 0:
                    _cube_mmad_chunk_deqf16(
                        a_l1_0,
                        b_l1_0,
                        c_l0_0,
                        c_l0_1,
                        p_bank,
                        BM,
                        BN,
                        groups_per_chunk,
                        DB_L0C,
                    )
                else:
                    _cube_mmad_chunk_deqf16(
                        a_l1_1,
                        b_l1_1,
                        c_l0_0,
                        c_l0_1,
                        p_bank,
                        BM,
                        BN,
                        groups_per_chunk,
                        DB_L0C,
                    )
                tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank)
                al.sync_block_set(
                    "cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                )
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)


@triton.jit
def _moe_cube_stage_odd(
    AQ,
    WQ,
    TileExpert,
    TileRowStart,
    TileRowCount,
    a_l1_0,
    a_l1_1,
    b_l1_0,
    b_l1_1,
    c_l0_0,
    c_l0_1,
    p_core,
    pid,
    cores,
    ntiles_n,
    l1_chunks,
    total_tasks,
    wo,
    topk,
    k_dim,
    n_dim,
    one_row,
    L1_CHUNK_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DB_L0C: tl.constexpr,
    DIRECT_ROUTES: tl.constexpr,
):
    groups_per_chunk: tl.constexpr = L1_CHUNK_K // 128
    bank_elems: tl.constexpr = groups_per_chunk * BM * BN
    for task in range(pid, total_tasks, cores):
        mt = task // ntiles_n
        col = (task % ntiles_n) * BN
        expert64 = tl.load(TileExpert + mt).to(tl.int64)
        row_start = mt // topk if DIRECT_ROUTES else tl.load(TileRowStart + mt)
        actual_rows = one_row if DIRECT_ROUTES else tl.load(TileRowCount + mt)
        _copy_moe_chunk_to_l1(
            AQ,
            WQ,
            a_l1_0,
            b_l1_0,
            row_start,
            expert64,
            col,
            actual_rows,
            0,
            wo,
            k_dim,
            n_dim,
            L1_CHUNK_K,
            BM,
            BN,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        for pair in range(l1_chunks // 2):
            for bank in tl.static_range(2):
                ch = pair * 2 + bank
                if ch + 1 < l1_chunks:
                    if ch >= 1:
                        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1 - bank)
                    if 1 - bank == 0:
                        _copy_moe_chunk_to_l1(
                            AQ,
                            WQ,
                            a_l1_0,
                            b_l1_0,
                            row_start,
                            expert64,
                            col,
                            actual_rows,
                            (ch + 1) * L1_CHUNK_K,
                            wo,
                            k_dim,
                            n_dim,
                            L1_CHUNK_K,
                            BM,
                            BN,
                        )
                    else:
                        _copy_moe_chunk_to_l1(
                            AQ,
                            WQ,
                            a_l1_1,
                            b_l1_1,
                            row_start,
                            expert64,
                            col,
                            actual_rows,
                            (ch + 1) * L1_CHUNK_K,
                            wo,
                            k_dim,
                            n_dim,
                            L1_CHUNK_K,
                            BM,
                            BN,
                        )
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1 - bank)
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, bank)
                al.sync_block_wait(
                    "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
                )
                p_bank = p_core + bank * bank_elems
                if bank == 0:
                    _cube_mmad_chunk_deqf16(
                        a_l1_0,
                        b_l1_0,
                        c_l0_0,
                        c_l0_1,
                        p_bank,
                        BM,
                        BN,
                        groups_per_chunk,
                        DB_L0C,
                    )
                else:
                    _cube_mmad_chunk_deqf16(
                        a_l1_1,
                        b_l1_1,
                        c_l0_0,
                        c_l0_1,
                        p_bank,
                        BM,
                        BN,
                        groups_per_chunk,
                        DB_L0C,
                    )
                tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, bank)
                al.sync_block_set(
                    "cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                )
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        al.sync_block_wait("vector", "cube", 2, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
        _cube_mmad_chunk_deqf16(
            a_l1_0,
            b_l1_0,
            c_l0_0,
            c_l0_1,
            p_core,
            BM,
            BN,
            groups_per_chunk,
            DB_L0C,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
        al.sync_block_set("cube", "vector", 0, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
        if l1_chunks >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 1)


@triton.jit
def _moe_cube_stage(
    AQ,
    WQ,
    TileExpert,
    TileRowStart,
    TileRowCount,
    NumMTiles,
    P,
    weight_offset_u64,
    topk,
    k_dim,
    n_dim,
    L1_CHUNK_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DB_L0C: tl.constexpr,
    EVEN_CHUNKS: tl.constexpr,
    DIRECT_ROUTES: tl.constexpr,
):
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    ntiles_n = n_dim // BN
    groups_per_chunk: tl.constexpr = L1_CHUNK_K // 128
    k_blocks: tl.constexpr = L1_CHUNK_K // 32
    l1_chunks = k_dim // L1_CHUNK_K
    tile_elems: tl.constexpr = BM * BN
    bank_elems: tl.constexpr = groups_per_chunk * tile_elems
    wo = tl.full((), 0, tl.int64) + weight_offset_u64
    one_row = tl.full((), 1, tl.int32)

    a_l1_0 = tle.dsa.alloc([k_blocks, BM // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    a_l1_1 = tle.dsa.alloc([k_blocks, BM // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1_0 = tle.dsa.alloc([k_blocks, BN // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1_1 = tle.dsa.alloc([k_blocks, BN // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0_0 = tle.dsa.alloc([BN // 16, BM // 16, 16, 16], tl.int32, tle.dsa.ascend.L0C)
    if DB_L0C:
        c_l0_1 = tle.dsa.alloc(
            [BN // 16, BM // 16, 16, 16], tl.int32, tle.dsa.ascend.L0C
        )
    else:
        c_l0_1 = c_l0_0

    p_core = P + pid.to(tl.int64) * 2 * bank_elems
    n_mt = NumMTiles if DIRECT_ROUTES else tl.load(NumMTiles)
    total_tasks = n_mt * ntiles_n
    my_tasks = (total_tasks - pid + cores - 1) // cores

    if EVEN_CHUNKS:
        _moe_cube_stage_even(
            AQ,
            WQ,
            TileExpert,
            TileRowStart,
            TileRowCount,
            a_l1_0,
            a_l1_1,
            b_l1_0,
            b_l1_1,
            c_l0_0,
            c_l0_1,
            p_core,
            pid,
            cores,
            ntiles_n,
            l1_chunks,
            my_tasks,
            wo,
            topk,
            k_dim,
            n_dim,
            one_row,
            L1_CHUNK_K,
            BM,
            BN,
            DB_L0C,
            DIRECT_ROUTES,
        )
    else:
        _moe_cube_stage_odd(
            AQ,
            WQ,
            TileExpert,
            TileRowStart,
            TileRowCount,
            a_l1_0,
            a_l1_1,
            b_l1_0,
            b_l1_1,
            c_l0_0,
            c_l0_1,
            p_core,
            pid,
            cores,
            ntiles_n,
            l1_chunks,
            total_tasks,
            wo,
            topk,
            k_dim,
            n_dim,
            one_row,
            L1_CHUNK_K,
            BM,
            BN,
            DB_L0C,
            DIRECT_ROUTES,
        )

    for bank in tl.static_range(2):
        al.sync_block_wait(
            "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
        )


@triton.jit
def _moe_vec_stage(
    AS,
    WS,
    TileExpert,
    TileRowStart,
    TileRowCount,
    NumMTiles,
    P,
    Output,
    topk,
    k_dim,
    n_dim,
    L1_CHUNK_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EVEN_CHUNKS: tl.constexpr,
    DIRECT_ROUTES: tl.constexpr,
):
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    sub = al.sub_vec_id().to(tl.int32)
    ntiles_n = n_dim // BN
    n64 = tl.full((), 0, tl.int64) + n_dim
    groups_per_chunk: tl.constexpr = L1_CHUNK_K // 128
    k_groups = tl.full((), 0, tl.int64) + (k_dim // 128)
    l1_chunks = k_dim // L1_CHUNK_K
    tile_elems: tl.constexpr = BM * BN
    bank_elems: tl.constexpr = groups_per_chunk * tile_elems
    vr_size: tl.constexpr = BM // 2

    for bank in tl.static_range(2):
        al.sync_block_set(
            "vector", "cube", 2 + bank, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX
        )

    vm = tl.arange(0, vr_size)
    vn = tl.arange(0, BN)
    p_core = P + pid.to(tl.int64) * 2 * bank_elems
    n_mt = NumMTiles if DIRECT_ROUTES else tl.load(NumMTiles)
    total_tasks = n_mt * ntiles_n

    for task in range(pid, total_tasks, cores):
        mt = task // ntiles_n
        col = (task % ntiles_n) * BN
        expert64 = tl.load(TileExpert + mt).to(tl.int64)
        if DIRECT_ROUTES:
            begin = mt // topk
            out_begin = mt
            rc = 1
        else:
            begin = tl.load(TileRowStart + mt)
            out_begin = begin
            rc = tl.load(TileRowCount + mt)
        row_end = (begin + rc).to(tl.int64)
        out_end = (out_begin + rc).to(tl.int64)
        ws_expert = WS + expert64 * k_groups * n64 + col

        in_row = (begin + sub * vr_size).to(tl.int64)
        out_row = (out_begin + sub * vr_size).to(tl.int64)
        m_in = in_row + vm.to(tl.int64)
        m_out = out_row + vm.to(tl.int64)
        in_mask = m_in < row_end

        acc = tl.zeros((vr_size, BN), tl.float32)
        for pair in range(l1_chunks // 2):
            for bank in tl.static_range(2):
                g_base = (pair * 2 + bank) * groups_per_chunk
                if groups_per_chunk == 1:
                    xs_one = tl.load(AS + m_in * k_groups + g_base, in_mask, other=0.0)
                else:
                    vg = tl.arange(0, groups_per_chunk).to(tl.int64)
                    xs_c = tl.load(
                        AS + m_in[:, None] * k_groups + (g_base + vg[None, :]),
                        in_mask[:, None],
                        other=0.0,
                    ).T
                al.sync_block_wait(
                    "cube", "vector", bank, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2
                )
                p_bank = p_core + bank * bank_elems + sub * vr_size * BN
                p_cur = tl.load(p_bank + vm[:, None] * BN + vn[None, :])
                for ks in tl.static_range(groups_per_chunk):
                    g = g_base + ks
                    if ks + 1 < groups_per_chunk:
                        p_nxt = tl.load(
                            p_bank
                            + (ks + 1) * tile_elems
                            + vm[:, None] * BN
                            + vn[None, :]
                        )
                    if groups_per_chunk == 1:
                        xs = xs_one
                    else:
                        xs = al.extract_slice(
                            xs_c, [ks, 0], [1, vr_size], [1, 1]
                        ).reshape((vr_size,))
                    ws = tl.load(ws_expert + g * n64 + vn).to(tl.float32)
                    acc = tl.fma(p_cur.to(tl.float32) * xs[:, None], ws[None, :], acc)
                    if ks + 1 < groups_per_chunk:
                        p_cur = p_nxt
                al.sync_block_set(
                    "vector",
                    "cube",
                    2 + bank,
                    al.PIPE.PIPE_MTE2,
                    al.PIPE.PIPE_FIX,
                )
        if not EVEN_CHUNKS:
            g_base = (l1_chunks - 1) * groups_per_chunk
            if groups_per_chunk == 1:
                xs_one = tl.load(AS + m_in * k_groups + g_base, in_mask, other=0.0)
            else:
                vg = tl.arange(0, groups_per_chunk).to(tl.int64)
                xs_c = tl.load(
                    AS + m_in[:, None] * k_groups + (g_base + vg[None, :]),
                    in_mask[:, None],
                    other=0.0,
                ).T
            al.sync_block_wait("cube", "vector", 0, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
            p_bank = p_core + sub * vr_size * BN
            p_cur = tl.load(p_bank + vm[:, None] * BN + vn[None, :])
            for ks in tl.static_range(groups_per_chunk):
                g = g_base + ks
                if ks + 1 < groups_per_chunk:
                    p_nxt = tl.load(
                        p_bank + (ks + 1) * tile_elems + vm[:, None] * BN + vn[None, :]
                    )
                if groups_per_chunk == 1:
                    xs = xs_one
                else:
                    xs = al.extract_slice(xs_c, [ks, 0], [1, vr_size], [1, 1]).reshape(
                        (vr_size,)
                    )
                ws = tl.load(ws_expert + g * n64 + vn).to(tl.float32)
                acc = tl.fma(p_cur.to(tl.float32) * xs[:, None], ws[None, :], acc)
                if ks + 1 < groups_per_chunk:
                    p_cur = p_nxt
            al.sync_block_set("vector", "cube", 2, al.PIPE.PIPE_MTE2, al.PIPE.PIPE_FIX)
        tl.store(
            Output + m_out[:, None] * n64 + col + vn[None, :],
            acc.to(tl.bfloat16),
            m_out[:, None] < out_end,
        )


@triton.jit(do_not_specialize=["weight_offset_u64", "topk", "k_dim", "n_dim"])
def _moe_int8_cube_gemm_kernel(
    AQ,
    AS,
    WQ,
    WS,
    TileExpert,
    TileRowStart,
    TileRowCount,
    NumMTiles,
    P,
    Output,
    weight_offset_u64,
    topk,
    k_dim,
    n_dim,
    L1_CHUNK_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DB_L0C: tl.constexpr,
    EVEN_CHUNKS: tl.constexpr,
    DIRECT_ROUTES: tl.constexpr,
):
    with al.scope(core_mode="cube"):
        _moe_cube_stage(
            AQ,
            WQ,
            TileExpert,
            TileRowStart,
            TileRowCount,
            NumMTiles,
            P,
            weight_offset_u64,
            topk,
            k_dim,
            n_dim,
            L1_CHUNK_K,
            BM,
            BN,
            DB_L0C,
            EVEN_CHUNKS,
            DIRECT_ROUTES,
        )
    with al.scope(core_mode="vector"):
        _moe_vec_stage(
            AS,
            WS,
            TileExpert,
            TileRowStart,
            TileRowCount,
            NumMTiles,
            P,
            Output,
            topk,
            k_dim,
            n_dim,
            L1_CHUNK_K,
            BM,
            BN,
            EVEN_CHUNKS,
            DIRECT_ROUTES,
        )


def _select_bm(r: int, e: int) -> int:
    return 16 if (r / max(e, 1)) <= 13 else 32


def _select_bn_chunk(bm: int, k: int, n: int):
    bn = 256 if n % 256 == 0 else 128
    max_l1 = 448 * 1024
    if k >= 1024 and k % 512 == 0 and 2 * (bm + bn) * 512 <= max_l1:
        l1_chunk_k = 512
    elif k >= 512 and k % 256 == 0 and 2 * (bm + bn) * 256 <= max_l1:
        l1_chunk_k = 256
    else:
        l1_chunk_k = 128
    return bn, l1_chunk_k


def launch_moe_int8_cube_gemm(
    aq: torch.Tensor,
    a_s: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_row_start: torch.Tensor,
    tile_row_count: torch.Tensor,
    num_m_tiles,
    max_m_tiles: int,
    output: torch.Tensor,
    bm: int,
    direct_routes: bool = False,
    topk: int = 1,
    shortk_group_major: bool = False,
):
    r, k = aq.shape
    e, n, _ = wq.shape
    cores, vec_cores = get_device_core_counts(aq.device)
    bn, l1_chunk_k = _select_bn_chunk(bm, k, n)
    ntiles_n = n // bn
    k_groups = k // GROUP_SIZE

    # Short K (128 or 256) with group-major AS: Pure-AIC task-DB + Pure-AIV mt-outer.
    if shortk_group_major and k in (128, 256):
        p_bytes = max_m_tiles * n * k_groups * bm * 2
        if p_bytes <= _SPLIT_MAX_PARTIAL_BYTES and bm * bn <= _L0C_DB_MAX_ELEMS:
            p_all = torch.empty(
                (max_m_tiles * ntiles_n * k_groups * bm * bn,),
                dtype=torch.float16,
                device=aq.device,
            )
            w_offset = (
                weight_cache_offset(aq.device.index)
                if (direct_routes or r <= e * bm)
                else 0
            )
            cube_grid = min(cores, max_m_tiles * ntiles_n)
            _split_cube_taskdb_kernel[(cube_grid,)](
                aq,
                wq,
                tile_expert,
                tile_row_start,
                tile_row_count,
                num_m_tiles,
                p_all,
                w_offset,
                n,
                K_DIM=k,
                BM=bm,
                BN=bn,
                DIRECT_ROUTES=direct_routes,
                enable_auto_bind_sub_block=False,
                disable_auto_inject_block_sync=True,
                enable_legacy_insert_load_store_for_mix_cv=True,
                multibuffer=False,
            )
            n_chunks = 4 if (r < 192 and ntiles_n % 4 == 0) else 1
            vec_grid = min(vec_cores, max_m_tiles * n_chunks)
            _split_vec_shortk_kernel[(vec_grid,)](
                a_s,
                ws,
                tile_expert,
                tile_row_start,
                tile_row_count,
                num_m_tiles,
                p_all,
                output,
                a_s.shape[1],
                n,
                K_DIM=k,
                BM=bm,
                BN=bn,
                N_CHUNKS=n_chunks,
                DIRECT_ROUTES=direct_routes,
                num_warps=1,
                multibuffer=True,
            )
            return

    grid = min(cores, max_m_tiles * ntiles_n)
    groups_per_chunk = l1_chunk_k // GROUP_SIZE
    even_chunks = (k // l1_chunk_k) % 2 == 0
    db_l0c = bm * bn <= _L0C_DB_MAX_ELEMS
    partial = torch.empty(
        (grid * 2 * groups_per_chunk * bm * bn,),
        dtype=torch.float16,
        device=aq.device,
    )
    use_bypass = direct_routes or (r <= e * bm)
    w_offset = weight_cache_offset(aq.device.index) if use_bypass else 0
    _moe_int8_cube_gemm_kernel[(grid,)](
        aq,
        a_s,
        wq,
        ws,
        tile_expert,
        tile_row_start,
        tile_row_count,
        num_m_tiles,
        partial,
        output,
        w_offset,
        topk,
        k,
        n,
        L1_CHUNK_K=l1_chunk_k,
        BM=bm,
        BN=bn,
        DB_L0C=db_l0c,
        EVEN_CHUNKS=even_chunks,
        DIRECT_ROUTES=direct_routes,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
        enable_legacy_insert_load_store_for_mix_cv=True,
        multibuffer=False,
    )


def run_int8_cube_moe_bf16(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
):
    """Run group128 INT8 MoE for BF16 activations via native INT8xINT8 Cube."""
    from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe import (
        combine_expert_outputs,
    )

    m, k = x.shape
    e, n2, _ = w1.shape
    n = n2 // 2
    t = topk_ids.shape[1]

    wq1, ws1 = prepare_int8_cube_weights(w1, s1)
    wq2, ws2 = prepare_int8_cube_weights(w2, s2)

    # Small batches (M <= 8, R <= 48): read xq directly without routing/scatter.
    if m <= 8 and m * t <= 48:
        r = m * t
        bm = 16
        xq, xs = quantize_activations_g128(x)
        flat_ids = topk_ids.reshape(-1)
        h = torch.empty((r, 2 * n), device=x.device, dtype=torch.bfloat16)
        launch_moe_int8_cube_gemm(
            xq,
            xs,
            wq1,
            ws1,
            flat_ids,
            flat_ids,
            flat_ids,
            r,
            r,
            h,
            bm=bm,
            direct_routes=True,
            topk=t,
        )
        use_shortk = n in (128, 256)
        aq, a_s = swiglu_and_quantize_g128(h, group_major_pad=bm if use_shortk else 0)
        del h
        z = torch.empty((r, k), device=x.device, dtype=torch.bfloat16)
        launch_moe_int8_cube_gemm(
            aq,
            a_s,
            wq2,
            ws2,
            flat_ids,
            flat_ids,
            flat_ids,
            r,
            r,
            z,
            bm=bm,
            direct_routes=True,
            topk=1,
            shortk_group_major=use_shortk,
        )
        del aq, a_s
        combine_expert_outputs(z, topk_weights, out, None)
        return out

    # Chunk large batches so temporary buffers stay within 1 GiB.
    max_r_bytes = k + n + 2 * k + 4 * n + 64
    max_batch = max(1, ((1 << 30) - (64 << 20)) // (t * max_r_bytes))
    start = 0
    while start < m:
        end = min(m, start + max_batch)
        xb = x[start:end]
        ids_b = topk_ids[start:end]
        tw_b = topk_weights[start:end]
        out_b = out[start:end]
        r = (end - start) * t
        bm = _select_bm(r, e)

        (
            packed_xq,
            packed_xs,
            tile_expert,
            tile_row_start,
            tile_row_count,
            num_m_tiles,
            max_m_tiles,
            inv,
        ) = route_quantize_and_pack(xb, ids_b, e, bm)

        h = torch.empty((r, 2 * n), device=x.device, dtype=torch.bfloat16)
        launch_moe_int8_cube_gemm(
            packed_xq,
            packed_xs,
            wq1,
            ws1,
            tile_expert,
            tile_row_start,
            tile_row_count,
            num_m_tiles,
            max_m_tiles,
            h,
            bm=bm,
        )
        del packed_xq, packed_xs
        use_shortk = n in (128, 256) and (
            max_m_tiles * k * (n // GROUP_SIZE) * bm * 2 <= _SPLIT_MAX_PARTIAL_BYTES
        )
        aq, a_s = swiglu_and_quantize_g128(h, group_major_pad=bm if use_shortk else 0)
        del h

        z = torch.empty((r, k), device=x.device, dtype=torch.bfloat16)
        launch_moe_int8_cube_gemm(
            aq,
            a_s,
            wq2,
            ws2,
            tile_expert,
            tile_row_start,
            tile_row_count,
            num_m_tiles,
            max_m_tiles,
            z,
            bm=bm,
            shortk_group_major=use_shortk,
        )
        del aq, a_s
        combine_expert_outputs(z, tw_b, out_b, inv)
        del z
        start = end
    return out
