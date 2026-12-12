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

"""Hopper B=16 weight/scale packing, unified PackCache, workspace, and launcher utils."""

from __future__ import annotations

import weakref
from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

INT4_GROUP_SIZE = 128
MXFP4_GROUP_SIZE = 32
BLOCK_K = 128
MAX_SCRATCH_BYTES = 64 << 20
MAX_WORK_BYTES = 1 << 30
_LARGE_BANK_EVICT_BYTES = 512 << 20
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


class _PackEntry:
    """Cached packed weight bank with a one-time CUDA event for cross-stream safety."""

    __slots__ = ("r2", "rs1", "rs2", "key", "packed", "stream_ptr", "ready_event")

    def __init__(
        self,
        r2,
        rs1,
        rs2,
        key: Tuple[object, ...],
        packed: Tuple[object, ...],
        stream_ptr: int,
        ready_event: Optional[torch.cuda.Event],
    ):
        self.r2 = r2
        self.rs1 = rs1
        self.rs2 = rs2
        self.key = key
        self.packed = packed
        self.stream_ptr = stream_ptr
        self.ready_event = ready_event


class PackCache:
    """Version-checked weak weight-bank cache with cross-stream event synchronization."""

    def __init__(self, max_entries: int = 4):
        self._max_entries = max_entries
        self._cache: WeakTensorKeyDictionary = WeakTensorKeyDictionary()
        self._last: Optional[Tuple[object, _PackEntry]] = None

    def _clear_last(self, _ref=None) -> None:
        self._last = None

    def clear(self) -> None:
        self._cache.clear()
        self._last = None

    @staticmethod
    def _ensure_stream_ready(entry: _PackEntry, dev_idx: int, stream_ptr: int) -> None:
        # Fast path: same stream that launched the pack kernel needs no event or record_stream.
        if stream_ptr == entry.stream_ptr:
            return
        cur_stream = torch.cuda.current_stream(dev_idx)
        ev = entry.ready_event
        if ev is not None:
            if ev.query():
                entry.ready_event = None
            else:
                cur_stream.wait_event(ev)
        # Keep CUDACachingAllocator from recycling evicted packed tensors while cur_stream reads them.
        for t in entry.packed[:4]:
            t.record_stream(cur_stream)

    def get(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        extra_key: object,
        dev_idx: int,
        stream_ptr: int,
    ) -> Optional[Tuple[object, ...]]:
        key = (
            w1._version,
            w2._version,
            w1_scale._version,
            w2_scale._version,
            extra_key,
        )
        last = self._last
        if last is not None:
            r1, entry = last
            if (
                r1() is w1
                and entry.r2() is w2
                and entry.rs1() is w1_scale
                and entry.rs2() is w2_scale
                and entry.key == key
            ):
                self._ensure_stream_ready(entry, dev_idx, stream_ptr)
                return entry.packed

        entry = self._cache.get(w1)
        if (
            entry is not None
            and entry.r2() is w2
            and entry.rs1() is w1_scale
            and entry.rs2() is w2_scale
            and entry.key == key
        ):
            self._ensure_stream_ready(entry, dev_idx, stream_ptr)
            self._last = (weakref.ref(w1, self._clear_last), entry)
            return entry.packed
        return None

    def put(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        extra_key: object,
        packed: Tuple[object, ...],
        dev_idx: int,
        stream_ptr: int,
    ) -> Tuple[object, ...]:
        if len(self._cache) >= self._max_entries:
            self._cache.clear()
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(dev_idx))
        key = (
            w1._version,
            w2._version,
            w1_scale._version,
            w2_scale._version,
            extra_key,
        )
        entry = _PackEntry(
            weakref.ref(w2),
            weakref.ref(w1_scale),
            weakref.ref(w2_scale),
            key,
            packed,
            stream_ptr,
            ev,
        )
        self._cache[w1] = entry
        self._last = (weakref.ref(w1, self._clear_last), entry)
        return packed


_ALL_PACK_CACHES: List[PackCache] = []


def register_pack_cache(cache: PackCache) -> PackCache:
    _ALL_PACK_CACHES.append(cache)
    return cache


def evict_peer_pack_banks(w1: torch.Tensor, w2: torch.Tensor) -> None:
    """Release stale multi-GB packed banks symmetrically across all quant formats."""
    if (w1.nbytes + w2.nbytes) >= _LARGE_BANK_EVICT_BYTES:
        for cache in _ALL_PACK_CACHES:
            cache.clear()


_PACK_CACHE_INT4 = register_pack_cache(PackCache())
_PACK_CACHE_MXFP4 = register_pack_cache(PackCache())


_TRITON_GET_STREAM = None


def align256(n: int) -> int:
    return (n + 255) & ~255


def get_current_stream_ptr(dev_idx: int) -> int:
    """Return the raw CUDA stream handle via Triton's public driver API (~0.15 us)."""
    global _TRITON_GET_STREAM
    fn = _TRITON_GET_STREAM
    if fn is None:
        fn = triton.runtime.driver.active.get_current_stream
        _TRITON_GET_STREAM = fn
    return fn(dev_idx)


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
# Fast Triton B=16 (BLOCK_K=128) weight & unified scale packing kernels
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
    """Pack (E, N, K//2) uint8 nibbles -> (E, K//8, N) int32 with B=16 interleave."""
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_e = tl.program_id(2).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_kp = tl.arange(0, 16)
    byte_idx = offs_kp >> 1
    is_odd = offs_kp & 1

    base = (
        w_in_ptr
        + pid_e * stride_ie
        + offs_n[:, None].to(tl.int64) * stride_in
        + pid_g * 64
    )
    shift = (is_odd[None, :] * 4).to(tl.uint32)

    q0 = (tl.load(base + 0 + byte_idx[None, :], mask=n_mask[:, None], other=0).to(tl.uint32) >> shift) & 0xF
    q1 = (tl.load(base + 8 + byte_idx[None, :], mask=n_mask[:, None], other=0).to(tl.uint32) >> shift) & 0xF
    q2 = (tl.load(base + 16 + byte_idx[None, :], mask=n_mask[:, None], other=0).to(tl.uint32) >> shift) & 0xF
    q3 = (tl.load(base + 24 + byte_idx[None, :], mask=n_mask[:, None], other=0).to(tl.uint32) >> shift) & 0xF
    q4 = (tl.load(base + 32 + byte_idx[None, :], mask=n_mask[:, None], other=0).to(tl.uint32) >> shift) & 0xF
    q5 = (tl.load(base + 40 + byte_idx[None, :], mask=n_mask[:, None], other=0).to(tl.uint32) >> shift) & 0xF
    q6 = (tl.load(base + 48 + byte_idx[None, :], mask=n_mask[:, None], other=0).to(tl.uint32) >> shift) & 0xF
    q7 = (tl.load(base + 56 + byte_idx[None, :], mask=n_mask[:, None], other=0).to(tl.uint32) >> shift) & 0xF

    # Bit layout matches SM90 inline PTX SIMD bf16x2/f16x2 nibble extraction order.
    packed = (
        q0
        | (q2 << 4)
        | (q4 << 8)
        | (q6 << 12)
        | (q1 << 16)
        | (q3 << 20)
        | (q5 << 24)
        | (q7 << 28)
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
    CAST_OUT: tl.constexpr,
    FOLD_BF16_BIAS: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    """Transpose (E, N, G) -> (E, G, N), optionally casting and folding 2^120 for FP8 BF16."""
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_e = tl.program_id(2).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
    mask = (offs_n[:, None] < N) & (offs_g[None, :] < G)

    in_ptrs = (
        s_in_ptr
        + pid_e * stride_ie
        + offs_n[:, None].to(tl.int64) * stride_in
        + offs_g[None, :].to(tl.int64) * stride_ig
    )
    s = tl.load(in_ptrs, mask=mask, other=0)
    if CAST_OUT:
        vals = s.to(tl.float32)
        if FOLD_BF16_BIAS:
            # 2^120 = 2^(127 - 7) maps shifted E4M3 exponents directly to exact BF16.
            vals = vals * 1329227995784915872903807060280344576.0
        out_dtype: tl.constexpr = tl.float16 if OUT_FP16 else tl.bfloat16
        out_val = tl.trans(vals).to(out_dtype)
    else:
        out_val = tl.trans(s)

    out_ptrs = (
        s_out_ptr
        + pid_e * G * N
        + offs_g[:, None].to(tl.int64) * N
        + offs_n[None, :].to(tl.int64)
    )
    tl.store(out_ptrs, out_val, mask=tl.trans(mask))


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
    tl.store(out_ptrs, tl.trans(packed).to(tl.int32, bitcast=True), mask=tl.trans(mask))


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
    FOLD_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Fallback E8M0 scale packer for fp16, extreme exponents (>128), or graph capture."""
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
        other=0,
    ).to(tl.int32)
    out_ptrs = (
        s_out_ptr
        + pid_e * G * N
        + offs_g[:, None].to(tl.int64) * N
        + offs_n[None, :].to(tl.int64)
    )
    out_mask = tl.trans(mask)
    if FOLD_SCALE and (not IS_BF16):
        # Pack two identical fp16 folded scales (2^(u8 - 127 + 14)) per int32 for f16x2.
        h16 = ((u8 - 127 + 15 + BIAS_EXP) << 10).to(tl.uint32) & 0xFFFF
        h16 = tl.where(u8 == 0, 0, h16)
        packed = (h16 | (h16 << 16)).to(tl.int32, bitcast=True)
        tl.store(out_ptrs, tl.trans(packed), mask=out_mask)
    elif IS_BF16:
        # Unfolded bf16 scale 2^(u8 - 127) via exact bit construction.
        f32 = tl.where(u8 == 0, 0.0, (u8 << 23).to(tl.float32, bitcast=True))
        tl.store(out_ptrs, tl.trans(f32.to(tl.bfloat16)), mask=out_mask)
    else:
        f32 = tl.where(u8 == 0, 0.0, (u8 << 23).to(tl.float32, bitcast=True))
        tl.store(out_ptrs, tl.trans(f32.to(tl.float16)), mask=out_mask)


def pack_scale_transpose(
    s: torch.Tensor,
    out_dtype: torch.dtype,
    stream_ptr: int,
    *,
    cast_out: bool = False,
    fold_bf16_bias: bool = False,
) -> torch.Tensor:
    """Transpose (E, N, G) scales -> (E, G, N) with optional cast & BF16 bias fold."""
    E, N, G = s.shape
    out = torch.empty((E, G, N), dtype=out_dtype, device=s.device)
    bn, bg = 64, 32
    out_fp16 = out_dtype == torch.float16
    fold_bf16 = cast_out and fold_bf16_bias and (not out_fp16)
    launch_kernel(
        _pack_scale_transpose_kernel,
        (
            "pack_scale",
            s.device.index,
            s.dtype,
            out_dtype,
            s.data_ptr() % 16 == 0,
            out.data_ptr() % 16 == 0,
            cast_out,
            fold_bf16,
            out_fp16,
            bn,
            bg,
        ),
        (triton.cdiv(N, bn), triton.cdiv(G, bg), E),
        (
            s,
            out,
            E,
            N,
            G,
            s.stride(0),
            s.stride(1),
            s.stride(2),
            bn,
            bg,
            cast_out,
            fold_bf16,
            out_fp16,
        ),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=2 if not cast_out else 1,
    )
    return out


def _pack_w_b16(w_u8: torch.Tensor, stream_ptr: int) -> torch.Tensor:
    E, N, K2 = w_u8.shape
    K8 = K2 // 4
    w_out = torch.empty((E, K8, N), dtype=torch.int32, device=w_u8.device)
    bn = 64
    launch_kernel(
        _pack_w_interleave_b16_kernel,
        ("pack_w_b16", w_u8.device.index, w_u8.data_ptr() % 16 == 0, w_out.data_ptr() % 16 == 0, bn),
        (triton.cdiv(N, bn), K2 // 64, E),
        (w_u8, w_out, E, N, K8, w_u8.stride(0), w_u8.stride(1), bn),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=2,
    )
    return w_out


def _pack_scale_e8m0_u32(s: torch.Tensor, stream_ptr: int) -> torch.Tensor:
    s_u8 = s.view(torch.uint8) if s.dtype != torch.uint8 else s
    E, N, G = s_u8.shape
    G4 = G // 4
    out = torch.empty((E, G4, N), dtype=torch.int32, device=s.device)
    bn, bg4 = 64, 16
    launch_kernel(
        _pack_scale_e8m0_u32_kernel,
        ("pack_s_u32", s.device.index, s_u8.data_ptr() % 16 == 0, out.data_ptr() % 16 == 0, bn, bg4),
        (triton.cdiv(N, bn), triton.cdiv(G4, bg4), E),
        (s_u8, out, E, N, G4, s_u8.stride(0), s_u8.stride(1), s_u8.stride(2), bn, bg4),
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
    is_bf16 = compute_dtype == torch.bfloat16
    out_dtype = torch.int32 if (fold and not is_bf16) else compute_dtype
    out = torch.empty((E, G, N), dtype=out_dtype, device=s.device)
    bn, bg = 64, 32
    bias_exp = _FP4_BIAS_EXP[compute_dtype]
    launch_kernel(
        _pack_scale_e8m0_fallback_kernel,
        ("pack_s_fb", s.device.index, is_bf16, fold, s_u8.data_ptr() % 16 == 0, out.data_ptr() % 16 == 0, bn, bg),
        (triton.cdiv(N, bn), triton.cdiv(G, bg), E),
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
            bn,
            bg,
        ),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=2,
    )
    return out


def build_pack_meta(
    w1_p: torch.Tensor,
    w2_p: torch.Tensor,
    s1_p: torch.Tensor,
    s2_p: torch.Tensor,
    *flags: bool,
) -> Tuple[object, ...]:
    """Precompute packed tensor strides and 16B alignment flags once per weight bank."""
    return (
        w1_p,
        w2_p,
        s1_p,
        s2_p,
        *flags,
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
        return build_pack_meta(
            _pack_w_b16(w1, stream_ptr),
            _pack_w_b16(w2, stream_ptr),
            pack_scale_transpose(w1_scale, w1_scale.dtype, stream_ptr),
            pack_scale_transpose(w2_scale, w2_scale.dtype, stream_ptr),
            False,
            False,
        )

    dev_idx = w1.device.index
    cached = _PACK_CACHE_INT4.get(w1, w2, w1_scale, w2_scale, None, dev_idx, stream_ptr)
    if cached is not None:
        return cached

    evict_peer_pack_banks(w1, w2)
    packed = build_pack_meta(
        _pack_w_b16(w1, stream_ptr),
        _pack_w_b16(w2, stream_ptr),
        pack_scale_transpose(w1_scale, w1_scale.dtype, stream_ptr),
        pack_scale_transpose(w2_scale, w2_scale.dtype, stream_ptr),
        False,
        False,
    )
    return _PACK_CACHE_INT4.put(
        w1, w2, w1_scale, w2_scale, None, packed, dev_idx, stream_ptr
    )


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
        return build_pack_meta(
            _pack_w_b16(w1, stream_ptr),
            _pack_w_b16(w2, stream_ptr),
            _pack_scale_e8m0_fallback(w1_scale, compute_dtype, False, stream_ptr),
            _pack_scale_e8m0_fallback(w2_scale, compute_dtype, False, stream_ptr),
            False,
            False,
        )

    dev_idx = w1.device.index
    cached = _PACK_CACHE_MXFP4.get(
        w1, w2, w1_scale, w2_scale, compute_dtype, dev_idx, stream_ptr
    )
    if cached is not None:
        return cached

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
    evict_peer_pack_banks(w1, w2)
    use_u32 = fold_scale and (compute_dtype == torch.bfloat16)
    if use_u32:
        s1_p = _pack_scale_e8m0_u32(w1_scale, stream_ptr)
        s2_p = _pack_scale_e8m0_u32(w2_scale, stream_ptr)
    else:
        s1_p = _pack_scale_e8m0_fallback(w1_scale, compute_dtype, fold_scale, stream_ptr)
        s2_p = _pack_scale_e8m0_fallback(w2_scale, compute_dtype, fold_scale, stream_ptr)

    packed = build_pack_meta(
        _pack_w_b16(w1, stream_ptr),
        _pack_w_b16(w2, stream_ptr),
        s1_p,
        s2_p,
        fold_scale,
        use_u32,
    )
    return _PACK_CACHE_MXFP4.put(
        w1, w2, w1_scale, w2_scale, compute_dtype, packed, dev_idx, stream_ptr
    )
