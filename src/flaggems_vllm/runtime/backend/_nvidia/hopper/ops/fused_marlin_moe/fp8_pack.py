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

"""Hopper W8A16 FP8 (E4M3FN) B=16 weight packing using shared PackCache and scale kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.pack import (
    PackCache,
    build_pack_meta,
    evict_peer_pack_banks,
    launch_kernel,
    pack_scale_transpose,
    register_pack_cache,
)

FP8_GROUP_SIZE = 128
FP8_BLOCK_K = 64
# Pure-ALU BF16 dequant folds 2^120 into the scale tensor whenever |scale| <= 128
# (max BF16 exponent is 127; 120 + 7 = 127). Larger scales or graph capture use the
# unfolded path which multiplies by 2^120 in-kernel.
_FP8_FOLD_MAX_SCALE = 128.0

_PACK_CACHE_FP8 = register_pack_cache(PackCache())
_PACK_CACHE_FP8_GLUON = register_pack_cache(PackCache())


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


def _pack_fp8_w_b16(
    w_fp8: torch.Tensor, for_bf16_alu: bool, stream_ptr: int
) -> torch.Tensor:
    E, N, K = w_fp8.shape
    w_u8 = w_fp8.view(torch.uint8)
    K4 = K // 4
    w_out = torch.empty((E, K4, N), dtype=torch.int32, device=w_fp8.device)
    bn = 64
    launch_kernel(
        _pack_fp8_b16_kernel,
        (
            "pack_fp8_b16",
            w_fp8.device.index,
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
        return build_pack_meta(
            _pack_fp8_w_b16(w1, for_bf16_alu, stream_ptr),
            _pack_fp8_w_b16(w2, for_bf16_alu, stream_ptr),
            pack_scale_transpose(w1_scale, compute_dtype, stream_ptr, cast_out=True),
            pack_scale_transpose(w2_scale, compute_dtype, stream_ptr, cast_out=True),
            False,
        )

    dev_idx = w1.device.index
    cached = _PACK_CACHE_FP8.get(
        w1, w2, w1_scale, w2_scale, compute_dtype, dev_idx, stream_ptr
    )
    if cached is not None:
        return cached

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

    evict_peer_pack_banks(w1, w2)
    packed = build_pack_meta(
        _pack_fp8_w_b16(w1, for_bf16_alu, stream_ptr),
        _pack_fp8_w_b16(w2, for_bf16_alu, stream_ptr),
        pack_scale_transpose(
            w1_scale,
            compute_dtype,
            stream_ptr,
            cast_out=True,
            fold_bf16_bias=fold_scale,
        ),
        pack_scale_transpose(
            w2_scale,
            compute_dtype,
            stream_ptr,
            cast_out=True,
            fold_bf16_bias=fold_scale,
        ),
        fold_scale,
    )
    return _PACK_CACHE_FP8.put(
        w1, w2, w1_scale, w2_scale, compute_dtype, packed, dev_idx, stream_ptr
    )


def get_packed_fp8_gluon(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    stream_ptr: int,
):
    """Return cached [g8,u8]-interleaved w1 and folded u32 scales for Gluon SS, or None."""
    dev_idx = w1.device.index
    cached = _PACK_CACHE_FP8_GLUON.get(
        w1, w2, w1_scale, w2_scale, torch.bfloat16, dev_idx, stream_ptr
    )
    if cached is not None:
        return cached

    s1_hi = float(w1_scale.max().item())  # ops-lint: ignore[NO_HOTPATH_SYNC]
    s1_lo = float(w1_scale.min().item())  # ops-lint: ignore[NO_HOTPATH_SYNC]
    s2_hi = float(w2_scale.max().item())  # ops-lint: ignore[NO_HOTPATH_SYNC]
    s2_lo = float(w2_scale.min().item())  # ops-lint: ignore[NO_HOTPATH_SYNC]
    if not (
        abs(s1_hi) <= _FP8_FOLD_MAX_SCALE
        and abs(s1_lo) <= _FP8_FOLD_MAX_SCALE
        and abs(s2_hi) <= _FP8_FOLD_MAX_SCALE
        and abs(s2_lo) <= _FP8_FOLD_MAX_SCALE
    ):
        return None

    evict_peer_pack_banks(w1, w2)
    E, I2, K = w1.shape
    I = I2 // 2

    # Interleave 8-row gate/up blocks so WGMMA register tiles pair gate and up per thread.
    w1_g8u8_u32 = (
        w1.view(E, 2, I // 8, 8, K)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .view(E * I2, K)
        .view(torch.uint8)
        .view(torch.uint32)
    )

    num_groups = K // FP8_GROUP_SIZE
    s1_f = (w1_scale.float() * (2.0**120)).to(torch.bfloat16)
    s1_t = (
        s1_f.view(E, 2, I // 8, 8, num_groups)
        .permute(0, 4, 2, 1, 3)
        .contiguous()
        .view(E, num_groups, I2)
    )
    u1 = s1_t.view(torch.uint16).to(torch.int32)
    sc1_32 = (u1 | (u1 << 16)).to(torch.uint32).contiguous()

    s2_t = (w2_scale.float() * (2.0**120)).to(torch.bfloat16).transpose(1, 2).contiguous()
    u2 = s2_t.view(torch.uint16).to(torch.int32)
    sc2_32 = (u2 | (u2 << 16)).to(torch.uint32).contiguous()

    packed = (w1_g8u8_u32, sc1_32, sc2_32)
    return _PACK_CACHE_FP8_GLUON.put(
        w1, w2, w1_scale, w2_scale, torch.bfloat16, packed, dev_idx, stream_ptr
    )
