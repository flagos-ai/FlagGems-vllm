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

"""Hopper W4A16 B=16 weight/scale packing, workspace, and direct launcher utilities."""

from __future__ import annotations

import weakref
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

INT4_GROUP_SIZE = 128
MXFP4_GROUP_SIZE = 32
BLOCK_K = 128
MAX_SCRATCH_BYTES = 64 << 20
_FP4_BIAS_EXP = {torch.bfloat16: 126, torch.float16: 14}
_COMPUTE_DTYPE_MAX_EXP = {torch.bfloat16: 127, torch.float16: 15}

# Compiled kernel cache storing (run_fn, function, packed_metadata, compiled).
_KERNEL_CACHE: Dict[Tuple[object, ...], Tuple[object, object, object, object]] = {}
_MAX_KERNEL_CACHE = 768

# Reusable per-(device, stream) scratch workspace (capped at 64 MB, max 16 streams)
# so concurrent CUDA streams never alias the same intermediate/alignment/barrier buffers.
_MAX_CACHED_STREAMS = 16
_SCRATCH_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_SCRATCH_VIEW_CACHE: Dict[Tuple[object, ...], torch.Tensor] = {}

# Dedicated zero-initialized per-(device, stream) barrier buffers for split-K1
# last-CTA reduction. Each tile resets its own counter back to 0 before completion.
_BARRIER_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}

# Backing weak caches so freed weight banks are reclaimed promptly across shapes.
_PACK_CACHE_INT4: WeakTensorKeyDictionary = WeakTensorKeyDictionary()
_PACK_CACHE_MXFP4: WeakTensorKeyDictionary = WeakTensorKeyDictionary()
_LAST_PACK_INT4: Optional[Tuple[object, ...]] = None
_LAST_PACK_MXFP4: Optional[Tuple[object, ...]] = None


def _clear_last_pack_int4(_ref=None):
    global _LAST_PACK_INT4
    _LAST_PACK_INT4 = None


def _clear_last_pack_mxfp4(_ref=None):
    global _LAST_PACK_MXFP4
    _LAST_PACK_MXFP4 = None


def align256(n: int) -> int:
    return (n + 255) & ~255


def get_current_stream_ptr(dev_idx: int) -> int:
    return torch._C._cuda_getCurrentRawStream(dev_idx)


def _evict_scratch_views(dev_idx: int, stream_ptr: int):
    stale = [
        k for k in _SCRATCH_VIEW_CACHE if k[0] == dev_idx and k[1] == stream_ptr
    ]
    for k in stale:
        del _SCRATCH_VIEW_CACHE[k]


def get_scratch(
    device: torch.device, stream_ptr: int, nbytes: int, capturing: bool
) -> torch.Tensor:
    """Return a reusable >=nbytes uint8 scratch tensor scoped to (device, stream)."""
    dev_idx = device.index
    skey = (dev_idx, stream_ptr)
    buf = _SCRATCH_CACHE.get(skey)
    if buf is not None and buf.numel() >= nbytes:
        return buf
    if nbytes > MAX_SCRATCH_BYTES or capturing:
        return torch.empty((nbytes,), dtype=torch.uint8, device=device)
    if skey not in _SCRATCH_CACHE and len(_SCRATCH_CACHE) >= _MAX_CACHED_STREAMS:
        old_key = next(iter(_SCRATCH_CACHE))
        del _SCRATCH_CACHE[old_key]
        _evict_scratch_views(old_key[0], old_key[1])
    alloc = max(nbytes, 8 << 20)
    buf = torch.empty((alloc,), dtype=torch.uint8, device=device)
    _SCRATCH_CACHE[skey] = buf
    _evict_scratch_views(dev_idx, stream_ptr)
    return buf


def get_scratch_view(
    dev_idx: int,
    stream_ptr: int,
    scratch: torch.Tensor,
    byte_offset: int,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    nbytes: int,
) -> torch.Tensor:
    """Return a cached tensor view over the per-(device, stream) scratch buffer."""
    if scratch is _SCRATCH_CACHE.get((dev_idx, stream_ptr)):
        key = (dev_idx, stream_ptr, byte_offset, shape, dtype)
        view = _SCRATCH_VIEW_CACHE.get(key)
        if view is not None:
            return view
        if len(_SCRATCH_VIEW_CACHE) >= 256:
            _SCRATCH_VIEW_CACHE.clear()
        view = scratch[byte_offset : byte_offset + nbytes].view(dtype).view(shape)
        _SCRATCH_VIEW_CACHE[key] = view
        return view
    return scratch[byte_offset : byte_offset + nbytes].view(dtype).view(shape)


def get_barrier(
    device: torch.device, stream_ptr: int, num_tiles: int, capturing: bool
) -> torch.Tensor:
    """Return a zeroed int32 barrier buffer of >=num_tiles elements for (device, stream)."""
    dev_idx = device.index
    skey = (dev_idx, stream_ptr)
    buf = _BARRIER_CACHE.get(skey)
    if buf is not None and buf.numel() >= num_tiles:
        return buf
    if capturing:
        return torch.zeros((num_tiles,), dtype=torch.int32, device=device)
    if skey not in _BARRIER_CACHE and len(_BARRIER_CACHE) >= _MAX_CACHED_STREAMS:
        old_key = next(iter(_BARRIER_CACHE))
        del _BARRIER_CACHE[old_key]
    alloc = max(num_tiles, 4096)
    buf = torch.zeros((alloc,), dtype=torch.int32, device=device)
    _BARRIER_CACHE[skey] = buf
    return buf


def launch_kernel(
    kernel_fn,
    cache_key: Tuple[object, ...],
    grid: Tuple[int, ...],
    args: Tuple[object, ...],
    *,
    stream_ptr: int,
    num_warps: int,
    num_stages: int,
    maxnreg: Optional[int] = None,
    launch_pdl: bool = False,
):
    """Compile once per specialization key and invoke CompiledKernel.run directly."""
    gx = grid[0]
    gy = grid[1] if len(grid) > 1 else 1
    gz = grid[2] if len(grid) > 2 else 1
    entry = _KERNEL_CACHE.get(cache_key)
    if entry is None:
        if len(_KERNEL_CACHE) >= _MAX_KERNEL_CACHE:
            _KERNEL_CACHE.clear()
        kw = {"num_warps": num_warps, "num_stages": num_stages}
        if maxnreg is not None:
            kw["maxnreg"] = maxnreg
        if launch_pdl:
            kw["launch_pdl"] = True
        compiled = kernel_fn[(gx, gy, gz)](*args, **kw)
        compiled._init_handles()
        _KERNEL_CACHE[cache_key] = (
            compiled.run,
            compiled.function,
            compiled.packed_metadata,
            compiled,
        )
        return compiled
    run_fn, fn_handle, packed_meta, compiled = entry
    run_fn(gx, gy, gz, stream_ptr, fn_handle, packed_meta, None, None, None, *args)
    return compiled


# ============================================================================
# Fast Triton B=16 (BLOCK_K=128) weight & scale packing kernels
# ============================================================================
@triton.jit(do_not_specialize=["E", "N", "K8", "stride_ie", "stride_in"])
def _pack_w_interleave_b16_kernel(
    w_in_ptr,
    w_out_ptr,
    E,
    N,
    K8,
    stride_ie,
    stride_in,
    BLOCK_N: tl.constexpr,
):
    """Pack (E, N, K//2) uint8 -> (E, K//8, N) int32 with B=16 nibble interleave."""
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_e = tl.program_id(2).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_b = tl.arange(0, 8)
    offs_kp = tl.arange(0, 16)

    base = (
        w_in_ptr
        + pid_e * stride_ie
        + offs_n[:, None].to(tl.int64) * stride_in
        + pid_g * 64
    )

    b0 = tl.load(base + 0 + offs_b[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
    b1 = tl.load(base + 8 + offs_b[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
    b2 = tl.load(base + 16 + offs_b[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
    b3 = tl.load(base + 24 + offs_b[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
    b4 = tl.load(base + 32 + offs_b[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
    b5 = tl.load(base + 40 + offs_b[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
    b6 = tl.load(base + 48 + offs_b[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
    b7 = tl.load(base + 56 + offs_b[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)

    v0 = tl.reshape(tl.join(b0 & 0xF, (b0 >> 4) & 0xF), (BLOCK_N, 16))
    v1 = tl.reshape(tl.join(b1 & 0xF, (b1 >> 4) & 0xF), (BLOCK_N, 16))
    v2 = tl.reshape(tl.join(b2 & 0xF, (b2 >> 4) & 0xF), (BLOCK_N, 16))
    v3 = tl.reshape(tl.join(b3 & 0xF, (b3 >> 4) & 0xF), (BLOCK_N, 16))
    v4 = tl.reshape(tl.join(b4 & 0xF, (b4 >> 4) & 0xF), (BLOCK_N, 16))
    v5 = tl.reshape(tl.join(b5 & 0xF, (b5 >> 4) & 0xF), (BLOCK_N, 16))
    v6 = tl.reshape(tl.join(b6 & 0xF, (b6 >> 4) & 0xF), (BLOCK_N, 16))
    v7 = tl.reshape(tl.join(b7 & 0xF, (b7 >> 4) & 0xF), (BLOCK_N, 16))

    # Bit positions follow _NIBBLE_PERM = (0, 4, 1, 5, 2, 6, 3, 7).
    packed = (
        v0
        | (v1 << 16)
        | (v2 << 4)
        | (v3 << 20)
        | (v4 << 8)
        | (v5 << 24)
        | (v6 << 12)
        | (v7 << 28)
    )

    out_k = (pid_g * 16 + offs_kp).to(tl.int64)
    out_ptrs = (
        w_out_ptr
        + pid_e * K8 * N
        + out_k[:, None] * N
        + offs_n[None, :].to(tl.int64)
    )
    tl.store(
        out_ptrs,
        tl.trans(packed).to(tl.int32, bitcast=True),
        mask=n_mask[None, :],
    )


@triton.jit(do_not_specialize=["E", "N", "G", "stride_ie", "stride_in", "stride_ig"])
def _pack_scale_transpose_kernel(
    s_in_ptr,
    s_out_ptr,
    E,
    N,
    G,
    stride_ie,
    stride_in,
    stride_ig,
    BLOCK_N: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Transpose (E, N, G) bf16/fp16 -> (E, G, N) contiguous."""
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_e = tl.program_id(2).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
    mask = (offs_n[:, None] < N) & (offs_g[None, :] < G)

    s = tl.load(
        s_in_ptr
        + pid_e * stride_ie
        + offs_n[:, None].to(tl.int64) * stride_in
        + offs_g[None, :].to(tl.int64) * stride_ig,
        mask=mask,
        other=0,
    )
    out_ptrs = (
        s_out_ptr
        + pid_e * G * N
        + offs_g[:, None].to(tl.int64) * N
        + offs_n[None, :].to(tl.int64)
    )
    out_mask = (offs_g[:, None] < G) & (offs_n[None, :] < N)
    tl.store(out_ptrs, tl.trans(s), mask=out_mask)


@triton.jit(do_not_specialize=["E", "N", "G4", "stride_ie", "stride_in", "stride_ig"])
def _pack_scale_e8m0_u32_kernel(
    s_in_ptr,
    s_out_ptr,
    E,
    N,
    G4,
    stride_ie,
    stride_in,
    stride_ig,
    BLOCK_N: tl.constexpr,
    BLOCK_G4: tl.constexpr,
):
    """Pack 4 folded E8M0 uint8 exponents (u8+126) per K=128 tile into (E, G//4, N) int32.

    Valid when compute_dtype is bf16 and max(u8) <= 128 so u8+126 <= 254 fits in uint8
    and (u8+126)<<7 is the exact bf16 representation of 2^(u8 - 127 + 126) including u8==0.
    """
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_e = tl.program_id(2).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_g4 = pid_g * BLOCK_G4 + tl.arange(0, BLOCK_G4)
    mask = (offs_n[:, None] < N) & (offs_g4[None, :] < G4)

    g_base = offs_g4[None, :].to(tl.int64) * 4
    base = s_in_ptr + pid_e * stride_ie + offs_n[:, None].to(tl.int64) * stride_in
    f0 = tl.load(base + (g_base + 0) * stride_ig, mask=mask, other=0).to(tl.uint32) + 126
    f1 = tl.load(base + (g_base + 1) * stride_ig, mask=mask, other=0).to(tl.uint32) + 126
    f2 = tl.load(base + (g_base + 2) * stride_ig, mask=mask, other=0).to(tl.uint32) + 126
    f3 = tl.load(base + (g_base + 3) * stride_ig, mask=mask, other=0).to(tl.uint32) + 126
    packed = f0 | (f1 << 8) | (f2 << 16) | (f3 << 24)

    out_ptrs = (
        s_out_ptr
        + pid_e * G4 * N
        + offs_g4[:, None].to(tl.int64) * N
        + offs_n[None, :].to(tl.int64)
    )
    out_mask = (offs_g4[:, None] < G4) & (offs_n[None, :] < N)
    tl.store(out_ptrs, tl.trans(packed).to(tl.int32, bitcast=True), mask=out_mask)


@triton.jit(do_not_specialize=["E", "N", "G", "stride_ie", "stride_in", "stride_ig"])
def _pack_scale_e8m0_fallback_kernel(
    s_in_ptr,
    s_out_ptr,
    E,
    N,
    G,
    stride_ie,
    stride_in,
    stride_ig,
    BIAS_EXP: tl.constexpr,
    IS_BF16: tl.constexpr,
    FOLD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Fallback E8M0 unpack for fp16 or extreme E8M0 bytes (>128): -> (E, G, N)."""
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_e = tl.program_id(2).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
    mask = (offs_n[:, None] < N) & (offs_g[None, :] < G)

    u8 = tl.load(
        s_in_ptr
        + pid_e * stride_ie
        + offs_n[:, None].to(tl.int64) * stride_in
        + offs_g[None, :].to(tl.int64) * stride_ig,
        mask=mask,
        other=127,
    ).to(tl.int32)
    exp = u8 + (BIAS_EXP if FOLD else 0)
    fp32_bits = tl.where(
        exp <= 0,
        tl.where(exp == 0, 0x00400000, 0),
        tl.where(exp >= 255, 0x7FC00000, exp << 23),
    )
    val_f32 = fp32_bits.to(tl.float32, bitcast=True)
    val_16 = val_f32.to(tl.bfloat16) if IS_BF16 else val_f32.to(tl.float16)
    out_ptrs = (
        s_out_ptr
        + pid_e * G * N
        + offs_g[:, None].to(tl.int64) * N
        + offs_n[None, :].to(tl.int64)
    )
    out_mask = (offs_g[:, None] < G) & (offs_n[None, :] < N)
    if FOLD:
        bits = val_16.to(tl.uint16, bitcast=True).to(tl.uint32)
        packed = (bits << 16) | bits
        tl.store(out_ptrs, tl.trans(packed).to(tl.int32, bitcast=True), mask=out_mask)
    else:
        tl.store(out_ptrs, tl.trans(val_16), mask=out_mask)


def _pack_w_b16(w: torch.Tensor, stream_ptr: int) -> torch.Tensor:
    w_c = w.contiguous()
    E, N, K_half = w_c.shape
    K8 = K_half // 4
    num_g = K_half // 64
    out = torch.empty((E, K8, N), dtype=torch.int32, device=w_c.device)
    if out.numel() == 0:
        return out
    BN = 32
    grid = (triton.cdiv(N, BN), num_g, E)
    launch_kernel(
        _pack_w_interleave_b16_kernel,
        ("pack_w_b16", w_c.device.index, w_c.data_ptr() % 16 == 0, out.data_ptr() % 16 == 0),
        grid,
        (w_c, out, E, N, K8, w_c.stride(0), w_c.stride(1), BN),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=2,
    )
    return out


def _pack_scale_int4(s: torch.Tensor, stream_ptr: int) -> torch.Tensor:
    E, N, G = s.shape
    out = torch.empty((E, G, N), dtype=s.dtype, device=s.device)
    if out.numel() == 0:
        return out
    BN, BG = 64, 16
    grid = (triton.cdiv(N, BN), triton.cdiv(G, BG), E)
    launch_kernel(
        _pack_scale_transpose_kernel,
        ("pack_s_i4", s.device.index, s.dtype, s.data_ptr() % 16 == 0, out.data_ptr() % 16 == 0),
        grid,
        (s, out, E, N, G, s.stride(0), s.stride(1), s.stride(2), BN, BG),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=2,
    )
    return out


def _pack_scale_e8m0_u32(s: torch.Tensor, stream_ptr: int) -> torch.Tensor:
    s_u8 = s.view(torch.uint8) if s.dtype != torch.uint8 else s
    E, N, G = s_u8.shape
    G4 = G // 4
    out = torch.empty((E, G4, N), dtype=torch.int32, device=s.device)
    if out.numel() == 0:
        return out
    BN, BG4 = 64, 16
    grid = (triton.cdiv(N, BN), triton.cdiv(G4, BG4), E)
    launch_kernel(
        _pack_scale_e8m0_u32_kernel,
        ("pack_s_u32", s.device.index, s_u8.data_ptr() % 16 == 0, out.data_ptr() % 16 == 0),
        grid,
        (s_u8, out, E, N, G4, s_u8.stride(0), s_u8.stride(1), s_u8.stride(2), BN, BG4),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=2,
    )
    return out


def _pack_scale_e8m0_fallback(
    s: torch.Tensor, compute_dtype: torch.dtype, fold: bool, stream_ptr: int
) -> torch.Tensor:
    s_u8 = s.view(torch.uint8) if s.dtype != torch.uint8 else s
    E, N, G = s_u8.shape
    out_dtype = torch.int32 if fold else compute_dtype
    out = torch.empty((E, G, N), dtype=out_dtype, device=s.device)
    if out.numel() == 0:
        return out
    BN, BG = 64, 32
    grid = (triton.cdiv(N, BN), triton.cdiv(G, BG), E)
    bias_exp = _FP4_BIAS_EXP[compute_dtype]
    is_bf16 = compute_dtype == torch.bfloat16
    launch_kernel(
        _pack_scale_e8m0_fallback_kernel,
        ("pack_s_fb", s.device.index, is_bf16, fold, s_u8.data_ptr() % 16 == 0, out.data_ptr() % 16 == 0),
        grid,
        (
            s_u8,
            out,
            E,
            N,
            G,
            s_u8.stride(0),
            s_u8.stride(1),
            s_u8.stride(2),
            bias_exp,
            is_bf16,
            fold,
            BN,
            BG,
        ),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=2,
    )
    return out


def _build_pack_meta(
    w1_p: torch.Tensor,
    w2_p: torch.Tensor,
    s1_p: torch.Tensor,
    s2_p: torch.Tensor,
    fold_scale: bool,
    use_u32: bool,
):
    """Precompute packed tensor strides and alignment flags once per weight bank."""
    return (
        w1_p,
        w2_p,
        s1_p,
        s2_p,
        fold_scale,
        use_u32,
        w1_p.stride(0),
        w1_p.stride(1),
        w1_p.stride(2),
        w2_p.stride(0),
        w2_p.stride(1),
        w2_p.stride(2),
        s1_p.stride(0),
        s1_p.stride(1),
        s1_p.stride(2),
        s2_p.stride(0),
        s2_p.stride(1),
        s2_p.stride(2),
        w1_p.data_ptr() % 16 == 0,
        w2_p.data_ptr() % 16 == 0,
        s1_p.data_ptr() % 16 == 0,
        s2_p.data_ptr() % 16 == 0,
    )


def get_packed_int4(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    stream_ptr: int,
    capturing: bool,
):
    """Return packed B=16 weights/scales; always re-pack live during CUDA Graph capture."""
    if capturing:
        return _build_pack_meta(
            _pack_w_b16(w1, stream_ptr),
            _pack_w_b16(w2, stream_ptr),
            _pack_scale_int4(w1_scale, stream_ptr),
            _pack_scale_int4(w2_scale, stream_ptr),
            False,
            False,
        )

    global _LAST_PACK_INT4
    v1 = w1._version
    v2 = w2._version
    vs1 = w1_scale._version
    vs2 = w2_scale._version
    last = _LAST_PACK_INT4
    if last is not None:
        r1, r2, rs1, rs2, lv1, lv2, lvs1, lvs2, packed = last
        if (
            r1() is w1
            and r2() is w2
            and rs1() is w1_scale
            and rs2() is w2_scale
            and lv1 == v1
            and lv2 == v2
            and lvs1 == vs1
            and lvs2 == vs2
        ):
            return packed

    v = (v1, v2, vs1, vs2)
    entry = _PACK_CACHE_INT4.get(w1)
    if entry is not None:
        r2, rs1, rs2, lv, packed = entry
        if r2() is w2 and rs1() is w1_scale and rs2() is w2_scale and lv == v:
            _LAST_PACK_INT4 = (
                weakref.ref(w1, _clear_last_pack_int4),
                r2,
                rs1,
                rs2,
                v1,
                v2,
                vs1,
                vs2,
                packed,
            )
            return packed

    packed = _build_pack_meta(
        _pack_w_b16(w1, stream_ptr),
        _pack_w_b16(w2, stream_ptr),
        _pack_scale_int4(w1_scale, stream_ptr),
        _pack_scale_int4(w2_scale, stream_ptr),
        False,
        False,
    )
    if len(_PACK_CACHE_INT4) >= 4:
        _PACK_CACHE_INT4.clear()
    if (w1.nbytes + w2.nbytes) >= (512 << 20):
        _PACK_CACHE_MXFP4.clear()
        _clear_last_pack_mxfp4()
    r1 = weakref.ref(w1, _clear_last_pack_int4)
    r2 = weakref.ref(w2)
    rs1 = weakref.ref(w1_scale)
    rs2 = weakref.ref(w2_scale)
    _PACK_CACHE_INT4[w1] = (r2, rs1, rs2, v, packed)
    _LAST_PACK_INT4 = (r1, r2, rs1, rs2, v1, v2, vs1, vs2, packed)
    return packed


def get_packed_mxfp4(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    compute_dtype: torch.dtype,
    stream_ptr: int,
    capturing: bool,
):
    """Return packed B=16 weights & E8M0 scales; live & host-sync-free during capture."""
    if capturing:
        # Graph capture cannot synchronize to inspect max E8M0 byte, and re-packs
        # live so in-place scale/weight mutations remain visible across graph replays.
        return _build_pack_meta(
            _pack_w_b16(w1, stream_ptr),
            _pack_w_b16(w2, stream_ptr),
            _pack_scale_e8m0_fallback(w1_scale, compute_dtype, False, stream_ptr),
            _pack_scale_e8m0_fallback(w2_scale, compute_dtype, False, stream_ptr),
            False,
            False,
        )

    global _LAST_PACK_MXFP4
    v1 = w1._version
    v2 = w2._version
    vs1 = w1_scale._version
    vs2 = w2_scale._version
    last = _LAST_PACK_MXFP4
    if last is not None:
        r1, r2, rs1, rs2, lv1, lv2, lvs1, lvs2, ldt, packed = last
        if (
            r1() is w1
            and r2() is w2
            and rs1() is w1_scale
            and rs2() is w2_scale
            and lv1 == v1
            and lv2 == v2
            and lvs1 == vs1
            and lvs2 == vs2
            and ldt == compute_dtype
        ):
            return packed

    v = (v1, v2, vs1, vs2, compute_dtype)
    entry = _PACK_CACHE_MXFP4.get(w1)
    if entry is not None:
        r2, rs1, rs2, lv, packed = entry
        if r2() is w2 and rs1() is w1_scale and rs2() is w2_scale and lv == v:
            _LAST_PACK_MXFP4 = (
                weakref.ref(w1, _clear_last_pack_mxfp4),
                r2,
                rs1,
                rs2,
                v1,
                v2,
                vs1,
                vs2,
                compute_dtype,
                packed,
            )
            return packed

    max_byte_limit = (
        _COMPUTE_DTYPE_MAX_EXP[compute_dtype] + 127 - _FP4_BIAS_EXP[compute_dtype]
    )
    s1_u8 = w1_scale.view(torch.uint8) if w1_scale.dtype != torch.uint8 else w1_scale
    s2_u8 = w2_scale.view(torch.uint8) if w2_scale.dtype != torch.uint8 else w2_scale
    # Cold-miss-only range check so normal E8M0 weights use 4x-compressed u32 scales.
    fold_scale = (
        int(s1_u8.max().item()) <= max_byte_limit  # ops-lint: ignore[NO_HOTPATH_SYNC]
        and int(s2_u8.max().item()) <= max_byte_limit  # ops-lint: ignore[NO_HOTPATH_SYNC]
    )
    use_u32 = fold_scale and (compute_dtype == torch.bfloat16)
    if use_u32:
        s1_p = _pack_scale_e8m0_u32(w1_scale, stream_ptr)
        s2_p = _pack_scale_e8m0_u32(w2_scale, stream_ptr)
    else:
        s1_p = _pack_scale_e8m0_fallback(w1_scale, compute_dtype, fold_scale, stream_ptr)
        s2_p = _pack_scale_e8m0_fallback(w2_scale, compute_dtype, fold_scale, stream_ptr)

    packed = _build_pack_meta(
        _pack_w_b16(w1, stream_ptr),
        _pack_w_b16(w2, stream_ptr),
        s1_p,
        s2_p,
        fold_scale,
        use_u32,
    )
    if len(_PACK_CACHE_MXFP4) >= 4:
        _PACK_CACHE_MXFP4.clear()
    if (w1.nbytes + w2.nbytes) >= (512 << 20):
        _PACK_CACHE_INT4.clear()
        _clear_last_pack_int4()
    r1 = weakref.ref(w1, _clear_last_pack_mxfp4)
    r2 = weakref.ref(w2)
    rs1 = weakref.ref(w1_scale)
    rs2 = weakref.ref(w2_scale)
    _PACK_CACHE_MXFP4[w1] = (r2, rs1, rs2, v, packed)
    _LAST_PACK_MXFP4 = (r1, r2, rs1, rs2, v1, v2, vs1, vs2, compute_dtype, packed)
    return packed
