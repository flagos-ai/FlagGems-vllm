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
    PACK_CACHE,
    build_pack_meta,
    can_fold_scales,
    launch_kernel,
    pack_scale_transpose,
)

FP8_GROUP_SIZE = 128
FP8_BLOCK_K = 64
# Pure-ALU BF16 dequant folds 2^120 into the scale tensor whenever |scale| <= 128
# (max BF16 exponent is 127; 120 + 7 = 127). Larger scales or graph capture use the
# unfolded path which multiplies by 2^120 in-kernel.
_FP8_FOLD_MAX_SCALE = 128.0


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
        w_out_ptr + pid_e * K4 * N + out_k[:, None] * N + offs_n[None, :].to(tl.int64)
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

    def pack(live):
        bf16 = compute_dtype == torch.bfloat16
        fold = (
            bf16
            and not live
            and can_fold_scales(w1_scale, w2_scale, _FP8_FOLD_MAX_SCALE)
        )
        return build_pack_meta(
            _pack_fp8_w_b16(w1, bf16, stream_ptr),
            _pack_fp8_w_b16(w2, bf16, stream_ptr),
            pack_scale_transpose(
                w1_scale, compute_dtype, cast_out=True, fold_bf16_bias=fold
            ),
            pack_scale_transpose(
                w2_scale, compute_dtype, cast_out=True, fold_bf16_bias=fold
            ),
            fold,
        )

    return PACK_CACHE.get_or_pack(
        (w1, w2, w1_scale, w2_scale),
        ("fp8", compute_dtype),
        stream_ptr,
        capturing,
        pack,
    )


def get_packed_fp8_gluon(w1, w2, w1_scale, w2_scale, stream_ptr):
    """Gluon requires folded scales. Unversioned inputs use the live Triton path."""

    def pack(live):
        if live or not can_fold_scales(w1_scale, w2_scale, _FP8_FOLD_MAX_SCALE):
            return None
        experts, paired, hidden = w1.shape

        # Pair gate/up rows in the same order as the WGMMA register tiles.
        def interleave(t):
            return (
                t.view(experts, 2, paired // 16, 8, -1)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                .view(experts, paired, -1)
            )

        w = (
            interleave(w1)
            .view(experts * paired, hidden)
            .view(torch.uint8)
            .view(torch.uint32)
        )
        scales = tuple(
            pack_scale_transpose(
                s, torch.bfloat16, cast_out=True, fold_bf16_bias=True, duplicate=True
            )
            for s in (interleave(w1_scale), w2_scale)
        )
        return w, *scales

    return PACK_CACHE.get_or_pack(
        (w1, w2, w1_scale, w2_scale), "gluon", stream_ptr, False, pack
    )
