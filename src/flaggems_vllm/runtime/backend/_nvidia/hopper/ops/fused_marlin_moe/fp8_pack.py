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

"""Hopper W8A16 FP8 (E4M3FN) B=16 weight/scale packing and version-checked cache."""

from __future__ import annotations

import weakref
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.pack import (
    _PACK_CACHE_INT4,
    _PACK_CACHE_MXFP4,
    _clear_last_pack_int4,
    _clear_last_pack_mxfp4,
    launch_kernel,
)

FP8_GROUP_SIZE = 128
FP8_BLOCK_K = 64
# Pure-ALU BF16 dequant folds 2^120 into the scale tensor whenever |scale| <= 128
# (max BF16 exponent is 127; 120 + 7 = 127). Larger scales or graph capture use the
# unfolded path which multiplies by 2^120 in-kernel.
_FP8_FOLD_MAX_SCALE = 128.0

_PACK_CACHE_FP8: WeakTensorKeyDictionary = WeakTensorKeyDictionary()
_LAST_PACK_FP8: Optional[Tuple[object, ...]] = None


def _clear_last_pack_fp8(_ref=None):
    global _LAST_PACK_FP8
    _LAST_PACK_FP8 = None


@triton.jit(do_not_specialize=["E", "N", "K4", "stride_ie", "stride_in"])
def _pack_fp8_b16_kernel(
    w_in_ptr,
    w_out_ptr,
    E,
    N,
    K4,
    stride_ie,
    stride_in,
    BLOCK_N: tl.constexpr,
    FOR_BF16_ALU: tl.constexpr,
):
    """Pack (E, N, K) FP8 uint8 -> (E, K//4, N) int32 with B=16 (BK=64) byte interleave."""
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_e = tl.program_id(2).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_kp = tl.arange(0, 16)

    base = (
        w_in_ptr
        + pid_e * stride_ie
        + offs_n[:, None].to(tl.int64) * stride_in
        + pid_g * 64
    )

    b0 = tl.load(base + 0 + offs_kp[None, :], mask=n_mask[:, None], other=0).to(
        tl.uint32
    )
    b1 = tl.load(base + 16 + offs_kp[None, :], mask=n_mask[:, None], other=0).to(
        tl.uint32
    )
    b2 = tl.load(base + 32 + offs_kp[None, :], mask=n_mask[:, None], other=0).to(
        tl.uint32
    )
    b3 = tl.load(base + 48 + offs_kp[None, :], mask=n_mask[:, None], other=0).to(
        tl.uint32
    )

    if FOR_BF16_ALU:
        # Place (b0, b1) in high bytes [15:8, 31:24] so their sign bits already sit at
        # BF16 sign positions [15, 31]; (b2, b3) sit in low bytes [7:0, 23:16].
        packed = (b0 << 8) | (b1 << 24) | b2 | (b3 << 16)
    else:
        # Sequential byte layout for SM90 cvt.rn.f16x2.e4m3x2 FP16 dequant.
        packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    out_k = (pid_g * 16 + offs_kp).to(tl.int64)
    out_ptrs = (
        w_out_ptr
        + pid_e * K4 * N
        + out_k[:, None] * N
        + offs_n[None, :].to(tl.int64)
    )
    tl.store(out_ptrs, tl.trans(packed).to(tl.int32), mask=n_mask[None, :])


@triton.jit(do_not_specialize=["E", "N", "G", "stride_ie", "stride_in", "stride_ig"])
def _pack_fp8_scale_kernel(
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
    FOLD_BF16_BIAS: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    """Transpose (E, N, G) scales -> (E, G, N), optionally folding 2^120 for BF16."""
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
    vals = tl.load(in_ptrs, mask=mask, other=0.0).to(tl.float32)
    if FOLD_BF16_BIAS:
        # 2^120 = 2^(127 - 7) maps shifted E4M3 exponents directly to exact BF16.
        vals = vals * 1329227995784915872903807060280344576.0
    out_dtype: tl.constexpr = tl.float16 if OUT_FP16 else tl.bfloat16
    out_ptrs = (
        s_out_ptr
        + pid_e * G * N
        + offs_g[:, None].to(tl.int64) * N
        + offs_n[None, :].to(tl.int64)
    )
    tl.store(out_ptrs, tl.trans(vals).to(out_dtype), mask=tl.trans(mask))


def _pack_fp8_w_b16(
    w_fp8: torch.Tensor, for_bf16_alu: bool, stream_ptr: int
) -> torch.Tensor:
    E, N, K = w_fp8.shape
    w_u8 = w_fp8.view(torch.uint8)
    K4 = K // 4
    w_out = torch.empty((E, K4, N), dtype=torch.int32, device=w_fp8.device)
    bn = 64
    dev_idx = w_fp8.device.index
    launch_kernel(
        _pack_fp8_b16_kernel,
        (
            "pack_fp8_b16",
            dev_idx,
            w_u8.data_ptr() % 16 == 0,
            w_out.data_ptr() % 16 == 0,
            bn,
            for_bf16_alu,
        ),
        (triton.cdiv(N, bn), K // FP8_BLOCK_K, E),
        (w_u8, w_out, E, N, K4, w_u8.stride(0), w_u8.stride(1), bn, for_bf16_alu),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=2,
    )
    return w_out


def _pack_fp8_scale(
    s: torch.Tensor,
    compute_dtype: torch.dtype,
    fold_scale: bool,
    stream_ptr: int,
) -> torch.Tensor:
    E, N, G = s.shape
    out = torch.empty((E, G, N), dtype=compute_dtype, device=s.device)
    bn, bg = 64, 32
    dev_idx = s.device.index
    out_fp16 = compute_dtype == torch.float16
    fold_bf16 = fold_scale and not out_fp16
    launch_kernel(
        _pack_fp8_scale_kernel,
        (
            "pack_fp8_scale",
            dev_idx,
            s.dtype,
            s.data_ptr() % 16 == 0,
            out.data_ptr() % 16 == 0,
            out_fp16,
            fold_bf16,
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
            fold_bf16,
            out_fp16,
        ),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=1,
    )
    return out


def _build_fp8_pack_meta(
    w1_p: torch.Tensor,
    w2_p: torch.Tensor,
    s1_p: torch.Tensor,
    s2_p: torch.Tensor,
    fold_scale: bool,
):
    return (
        w1_p,
        w2_p,
        s1_p,
        s2_p,
        fold_scale,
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


def get_packed_fp8(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    compute_dtype: torch.dtype,
    stream_ptr: int,
    capturing: bool,
):
    """Return packed B=16 FP8 weights & scales; live & host-sync-free during capture."""
    for_bf16_alu = compute_dtype == torch.bfloat16
    if capturing:
        # Graph capture cannot synchronize to inspect scale magnitude, and re-packs
        # live so in-place weight/scale mutations remain visible across replays.
        return _build_fp8_pack_meta(
            _pack_fp8_w_b16(w1, for_bf16_alu, stream_ptr),
            _pack_fp8_w_b16(w2, for_bf16_alu, stream_ptr),
            _pack_fp8_scale(w1_scale, compute_dtype, False, stream_ptr),
            _pack_fp8_scale(w2_scale, compute_dtype, False, stream_ptr),
            False,
        )

    global _LAST_PACK_FP8
    v1 = w1._version
    v2 = w2._version
    vs1 = w1_scale._version
    vs2 = w2_scale._version
    last = _LAST_PACK_FP8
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
    entry = _PACK_CACHE_FP8.get(w1)
    if entry is not None:
        r2, rs1, rs2, lv, packed = entry
        if r2() is w2 and rs1() is w1_scale and rs2() is w2_scale and lv == v:
            _LAST_PACK_FP8 = (
                weakref.ref(w1, _clear_last_pack_fp8),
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

    # Cold-miss-only range check so normal BF16 scales fold 2^120 into the scale tensor.
    if for_bf16_alu:
        s1_hi = float(w1_scale.max().item())  # ops-lint: ignore[NO_HOTPATH_SYNC]
        s1_lo = float(w1_scale.min().item())  # ops-lint: ignore[NO_HOTPATH_SYNC]
        s2_hi = float(w2_scale.max().item())  # ops-lint: ignore[NO_HOTPATH_SYNC]
        s2_lo = float(w2_scale.min().item())  # ops-lint: ignore[NO_HOTPATH_SYNC]
        fold_scale = (
            abs(s1_hi) <= _FP8_FOLD_MAX_SCALE
            and abs(s1_lo) <= _FP8_FOLD_MAX_SCALE
            and abs(s2_hi) <= _FP8_FOLD_MAX_SCALE
            and abs(s2_lo) <= _FP8_FOLD_MAX_SCALE
        )
    else:
        fold_scale = False

    if (w1.nbytes + w2.nbytes) >= (512 << 20):
        # Release stale peer pack banks before allocating multi-GB FP8 packed weights.
        _PACK_CACHE_INT4.clear()
        _PACK_CACHE_MXFP4.clear()
        _clear_last_pack_int4()
        _clear_last_pack_mxfp4()
        _PACK_CACHE_FP8.clear()
        _clear_last_pack_fp8()

    packed = _build_fp8_pack_meta(
        _pack_fp8_w_b16(w1, for_bf16_alu, stream_ptr),
        _pack_fp8_w_b16(w2, for_bf16_alu, stream_ptr),
        _pack_fp8_scale(w1_scale, compute_dtype, fold_scale, stream_ptr),
        _pack_fp8_scale(w2_scale, compute_dtype, fold_scale, stream_ptr),
        fold_scale,
    )
    if len(_PACK_CACHE_FP8) >= 4:
        _PACK_CACHE_FP8.clear()
    r1 = weakref.ref(w1, _clear_last_pack_fp8)
    r2 = weakref.ref(w2)
    rs1 = weakref.ref(w1_scale)
    rs2 = weakref.ref(w2_scale)
    _PACK_CACHE_FP8[w1] = (r2, rs1, rs2, v, packed)
    _LAST_PACK_FP8 = (r1, r2, rs1, rs2, v1, v2, vs1, vs2, compute_dtype, packed)
    return packed
