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
from collections import OrderedDict, defaultdict
from threading import RLock
from typing import Dict, NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

INT4_GROUP_SIZE = 128
MXFP4_GROUP_SIZE = 32
BLOCK_K = 128
MAX_SCRATCH_BYTES = 64 << 20
MAX_WORK_BYTES = 1 << 30
# Keep two 768 MiB expert banks resident without multiplying multi-GB model weights.
PACK_CACHE_BYTES = 2 << 30
PACK_CACHE_ENTRIES = 4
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


class PackedBank(NamedTuple):
    sources: tuple
    signature: tuple
    packed: tuple
    stream_ptr: int
    ready: torch.cuda.Event
    nbytes: int


class PackCache:
    """Per-device LRU shared by all quantization formats. A larger bank lives alone."""

    def __init__(self):
        self.banks = defaultdict(OrderedDict)
        self.lock = RLock()

    def get_or_pack(self, tensors, layout, stream_ptr, live, pack):
        # Inference tensors have no version counter. Capture must replay the reads.
        if live or any(t.is_inference() for t in tensors):
            return pack(True)

        device = tensors[0].device.index
        key = (layout, tuple(id(t) for t in tensors))
        # Rebinding .data can change storage or layout without incrementing _version.
        signature = tuple(
            (t._version, t.data_ptr(), t.shape, t.stride(), t.dtype) for t in tensors
        )
        with self.lock:
            banks = self.banks[device]
            entry = banks.get(key)
            if (
                entry is not None
                and entry.signature == signature
                and all(ref() is t for ref, t in zip(entry.sources, tensors))
            ):
                banks.move_to_end(key)
            else:
                banks.pop(key, None)
                entry = None
                # Reserve space before packing, including expanded scale words.
                required = sum(t.nbytes for t in tensors[:2]) + sum(
                    4 * t.numel() for t in tensors[2:]
                )
                self.trim(banks, required)

        if entry is not None:
            if entry.stream_ptr != stream_ptr:
                stream = torch.cuda.current_stream(device)
                stream.wait_event(entry.ready)
                # Eviction on the producer must not recycle a consumer's buffers.
                for buf in entry.packed[:4]:
                    if isinstance(buf, torch.Tensor):
                        buf.record_stream(stream)
            return entry.packed

        packed = pack(False)
        if packed is None:
            return None
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(device))
        size = sum(t.nbytes for t in packed[:4] if isinstance(t, torch.Tensor))

        def release(ref):
            with self.lock:
                current = banks.get(key)
                if current is not None and any(r is ref for r in current.sources):
                    del banks[key]

        refs = tuple(weakref.ref(t, release) for t in tensors)
        with self.lock:
            # Other threads may have completed another pack while the kernels compiled.
            banks.pop(key, None)
            self.trim(banks, size)
            banks[key] = PackedBank(refs, signature, packed, stream_ptr, ready, size)
        return packed

    @staticmethod
    def trim(banks, required):
        used = sum(entry.nbytes for entry in banks.values())
        while banks and (
            len(banks) >= PACK_CACHE_ENTRIES or used + required > PACK_CACHE_BYTES
        ):
            used -= banks.popitem(last=False)[1].nbytes


PACK_CACHE = PackCache()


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
    stale = [k for k in _SCRATCH_VIEW_CACHE if k[0] == dev_idx and k[1] == stream_ptr]
    for k in stale:
        del _SCRATCH_VIEW_CACHE[k]


def get_scratch(
    device: torch.device, stream_ptr: int, nbytes: int, capturing: bool
) -> torch.Tensor:
    """Return a reusable >=nbytes uint8 scratch tensor scoped to (device, stream)."""
    dev_idx = device.index
    skey = (dev_idx, stream_ptr)
    buf = _SCRATCH_CACHE.get(skey)
    if not capturing and buf is not None and buf.numel() >= nbytes:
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
    if not capturing and buf is not None and buf.numel() >= num_tiles:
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
@triton.jit
def pack_w4_kernel(
    src, dst, columns, words, stride_e, stride_n, stride_k, LANES: tl.constexpr
):
    # Each word interleaves eight K positions with the even nibbles in the low half.
    expert = tl.program_id(2).to(tl.int64)
    n = tl.program_id(0) * 64 + tl.arange(0, 64)
    word = tl.program_id(1) * 16 + tl.arange(0, 16)
    valid = (n[:, None] < columns) & (word[None, :] < words)
    base = src + expert * stride_e + n[:, None].to(tl.int64) * stride_n
    start = word // LANES * (8 * LANES) + word % LANES
    packed = tl.full((64, 16), 0, tl.uint32)
    for i in tl.static_range(8):
        k = start + i * LANES
        byte = tl.load(base + (k[None, :] // 2) * stride_k, mask=valid, other=0)
        nibble = (byte.to(tl.uint32) >> ((k[None, :] % 2) * 4)) & 15
        packed = packed | (nibble << ((i % 2) * 16 + (i // 2) * 4))
    offsets = (expert * words + word[:, None]) * columns + n[None, :]
    tl.store(
        dst + offsets, tl.trans(packed).to(tl.int32, bitcast=True), mask=tl.trans(valid)
    )


@triton.jit
def check_scale_range_kernel(scales, invalid, count, limit: tl.constexpr):
    index = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    scale = tl.load(scales + index, mask=index < count, other=0).to(tl.float32)
    if tl.max(tl.where(tl.abs(scale) <= limit, 0, 1), axis=0) != 0:
        tl.atomic_or(invalid, 1)


def can_fold_scales(s1, s2, limit):
    # One scalar decides the packed layout only on a cold miss, never during capture.
    invalid = torch.zeros((), dtype=torch.int32, device=s1.device)
    for scale in (s1, s2):
        check_scale_range_kernel[(triton.cdiv(scale.numel(), 1024),)](
            scale.contiguous(), invalid, scale.numel(), limit
        )
    return not invalid.item()  # ops-lint: ignore[NO_HOTPATH_SYNC]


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
    DUPLICATE: tl.constexpr,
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
        if DUPLICATE:
            bits = out_val.to(tl.uint16, bitcast=True).to(tl.uint32)
            out_val = bits | (bits << 16)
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
    f0 = (
        tl.load(base + (g_base + 0) * stride_ig, mask=mask, other=0).to(tl.uint32) + 126
    )
    f1 = (
        tl.load(base + (g_base + 1) * stride_ig, mask=mask, other=0).to(tl.uint32) + 126
    )
    f2 = (
        tl.load(base + (g_base + 2) * stride_ig, mask=mask, other=0).to(tl.uint32) + 126
    )
    f3 = (
        tl.load(base + (g_base + 3) * stride_ig, mask=mask, other=0).to(tl.uint32) + 126
    )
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
    exponent = u8 + BIAS_EXP if FOLD_SCALE else u8
    value = (exponent << 23).to(tl.float32, bitcast=True)
    if not FOLD_SCALE:
        # Byte zero represents 2^-127. E8M0 reserves 255 for NaN.
        value = tl.where(u8 == 0, 1 << 22, u8 << 23).to(tl.float32, bitcast=True)
        value = tl.where(u8 == 255, float("nan"), value)
    dtype: tl.constexpr = tl.bfloat16 if IS_BF16 else tl.float16
    scale = value.to(dtype)
    if FOLD_SCALE:
        bits = scale.to(tl.uint16, bitcast=True).to(tl.uint32)
        scale = (bits | (bits << 16)).to(tl.int32, bitcast=True)
    tl.store(out_ptrs, tl.trans(scale), mask=out_mask)


def pack_scale_transpose(
    s: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    cast_out: bool = False,
    fold_bf16_bias: bool = False,
    duplicate: bool = False,
) -> torch.Tensor:
    """Transpose (E, N, G) scales -> (E, G, N) with optional cast & BF16 bias fold."""
    E, N, G = s.shape
    out = torch.empty(
        (E, G, N), dtype=torch.uint32 if duplicate else out_dtype, device=s.device
    )
    bn, bg = 64, 32
    out_fp16 = out_dtype == torch.float16
    fold_bf16 = cast_out and fold_bf16_bias and (not out_fp16)
    _pack_scale_transpose_kernel[(triton.cdiv(N, bn), triton.cdiv(G, bg), E)](
        s,
        out,
        E,
        N,
        G,
        *s.stride(),
        bn,
        bg,
        cast_out,
        fold_bf16,
        out_fp16,
        duplicate,
        num_warps=4,
        num_stages=2 if not cast_out else 1,
    )
    return out


def pack_w4(w, block_size_k):
    experts, columns, half_k = w.shape
    assert (
        w.dtype == torch.uint8
        and block_size_k % 8 == 0
        and (half_k * 2) % block_size_k == 0
    )
    words = half_k // 4
    out = torch.empty((experts, words, columns), dtype=torch.int32, device=w.device)
    if out.numel():
        pack_w4_kernel[(triton.cdiv(columns, 64), triton.cdiv(words, 16), experts)](
            w, out, columns, words, *w.stride(), block_size_k // 8, num_warps=4
        )
    return out


def pack_e8m0(s, dtype, fold, compact):
    experts, columns, groups = s.shape
    if compact:
        groups //= 4
    out = torch.empty(
        (experts, groups, columns),
        dtype=torch.int32 if fold else dtype,
        device=s.device,
    )
    if out.numel():
        args = (s, out, experts, columns, groups, *s.stride())
        grid = (triton.cdiv(columns, 64), triton.cdiv(groups, 16), experts)
        if compact:
            _pack_scale_e8m0_u32_kernel[grid](*args, 64, 16, num_warps=4, num_stages=2)
        else:
            _pack_scale_e8m0_fallback_kernel[grid](
                *args,
                _FP4_BIAS_EXP[dtype],
                dtype == torch.bfloat16,
                fold,
                64,
                16,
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
    w1,
    w2,
    w1_scale,
    w2_scale,
    stream_ptr,
    capturing,
    block_size_k=BLOCK_K,
):
    def pack(live):
        w1_p = pack_w4(w1, block_size_k)
        w2_p = pack_w4(w2, block_size_k)
        s1 = (
            pack_scale_transpose(w1_scale, w1_scale.dtype)
            if w1_scale is not None
            else None
        )
        s2 = (
            pack_scale_transpose(w2_scale, w2_scale.dtype)
            if w2_scale is not None
            else None
        )
        if s1 is None or s2 is None:
            return w1_p, w2_p, s1, s2
        return build_pack_meta(w1_p, w2_p, s1, s2, False, False)

    sources = tuple(t for t in (w1, w2, w1_scale, w2_scale) if t is not None)
    layout = ("int4", block_size_k, w1_scale is not None, w2_scale is not None)
    return PACK_CACHE.get_or_pack(sources, layout, stream_ptr, capturing, pack)


def get_packed_mxfp4(
    w1,
    w2,
    w1_scale,
    w2_scale,
    compute_dtype,
    stream_ptr,
    capturing,
    *,
    block_size_k=BLOCK_K,
    compact=True,
    fold_scale=None,
):
    def pack(live):
        s1 = w1_scale.view(torch.uint8)
        s2 = w2_scale.view(torch.uint8)
        fold = fold_scale
        if fold is None:
            limit = (
                _COMPUTE_DTYPE_MAX_EXP[compute_dtype]
                + 127
                - _FP4_BIAS_EXP[compute_dtype]
            )
            fold = (
                (compact or compute_dtype == torch.bfloat16)
                and not live
                and can_fold_scales(s1, s2, limit)
            )
        use_u32 = compact and fold and compute_dtype == torch.bfloat16
        return build_pack_meta(
            pack_w4(w1, block_size_k),
            pack_w4(w2, block_size_k),
            pack_e8m0(s1, compute_dtype, fold, use_u32),
            pack_e8m0(s2, compute_dtype, fold, use_u32),
            fold,
            use_u32,
        )

    layout = ("mxfp4", compute_dtype, block_size_k, compact, fold_scale)
    return PACK_CACHE.get_or_pack(
        (w1, w2, w1_scale, w2_scale), layout, stream_ptr, capturing, pack
    )
