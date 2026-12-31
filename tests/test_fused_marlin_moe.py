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

"""
Precision tests for fused_marlin_moe (FlagGems Phase 2).

Phase 2 routes through the wna16 Triton kernel (fused_moe_kernel_gptq_awq)
for true fused-dequant W4A16 GEMM. Inputs are therefore real GPTQ-quantized
weights produced by vLLM's quantize_weights, not unit-scale FP16 stand-ins.

Oracle: dequantized weights run through a naive PyTorch SwiGLU MoE reference.
The wrapper sees packed uint8 weights; the reference sees the matching
fp16/bf16 w_ref returned by quantize_weights so quantization round-off is
shared by both sides.
"""

import importlib
import math
import os
import types
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

import flaggems_vllm
from flaggems_vllm.ops.fused_marlin_moe import (
    QUANT_TYPE_FP4_E2M1,
    QUANT_TYPE_FP8_E4M3,
    QUANT_TYPE_UINT4B8,
    QUANT_TYPE_UINT8B128,
    _dequant_w8a16_int8_packed,
    _prepare_w8a16_routing,
    fused_marlin_moe,
)
from flaggems_vllm.runtime import torch_device_fn

from . import conftest as cfg
from .accuracy_utils import gems_assert_close, gems_assert_equal, to_reference


def _is_hopper():
    # The W4A16 fast-path kernel's bf16 dequant uses sm_90-only PTX
    # (sub.bf16x2 / mul.bf16); the fast path is gated to Hopper. Other vendors
    # report a 9.x capability through their CUDA compatibility layer, so the
    # vendor has to be checked too.
    if flaggems_vllm.vendor_name != "nvidia" or flaggems_vllm.device != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability()
    sm = major * 10 + minor
    return 90 <= sm < 100


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.parametrize("name", ["fused_marlin_moe_w4a16", "fused_marlin_moe_w8a16"])
def test_fused_marlin_moe_exports(name):
    for module in (flaggems_vllm, flaggems_vllm.ops):
        assert name in module.__all__
        assert getattr(module, name) is flaggems_vllm.fused_marlin_moe


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name
    not in ("ascend", "hygon", "metax", "mthreads", "nvidia", "thead"),
    reason="requires a registered Marlin MoE implementation",
)
def test_fused_marlin_moe_backend_registration():
    assert flaggems_vllm.fused_marlin_moe.__module__ == (
        f"flaggems_vllm.runtime.backend._{flaggems_vllm.vendor_name}.ops.fused_marlin_moe"
    )


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "nvidia", reason="NVIDIA dispatch")
@pytest.mark.parametrize("major, sms", [(8, 108), (9, 78), (9, 100), (10, 132)])
def test_fused_marlin_moe_nvidia_dispatch(monkeypatch, major, sms):
    backend = importlib.import_module(flaggems_vllm.fused_marlin_moe.__module__)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(major=major, multi_processor_count=sms),
    )
    monkeypatch.setattr(
        backend, "_get_device_info", backend._get_device_info.__wrapped__
    )
    device = torch.device("cuda:0")
    assert backend.select_marlin_kernel(device, QUANT_TYPE_UINT8B128) is None
    for quant in (QUANT_TYPE_UINT4B8, QUANT_TYPE_FP4_E2M1, QUANT_TYPE_FP8_E4M3):
        kernel = backend.select_marlin_kernel(device, quant)
        if major == 9 and sms >= 100:
            expected = (
                "run_fp8_hopper" if quant == QUANT_TYPE_FP8_E4M3 else "run_w4a16_hopper"
            )
            assert kernel.__name__ == expected
        else:
            assert kernel is None


def _runs_quantized_moe():
    if flaggems_vllm.fused_marlin_moe is fused_marlin_moe:
        return False
    return flaggems_vllm.vendor_name != "nvidia" or _is_hopper()


_GATE_REASON = "requires Hopper or a vendor backend that overrides the operator"

_GENERIC_GATE_REASON = "exercises the generic NVIDIA implementation"

PRE_SM90 = (
    flaggems_vllm.vendor_name == "nvidia"
    and flaggems_vllm.device == "cuda"
    and torch.cuda.get_device_capability()[0] < 9
)
NEEDS_NATIVE_FP8 = pytest.mark.skipif(
    PRE_SM90, reason="NVIDIA FP8 W8A16 requires SM90+"
)
W8_PRECISIONS = ["int8", pytest.param("fp8", marks=NEEDS_NATIVE_FP8)]

NO_INT8 = pytest.mark.skipif(
    flaggems_vllm.vendor_name in ("metax", "mthreads"),
    reason="MetaX and MThreads backends do not implement INT8 W8A16",
)


def _runs_generic_impl():
    # The NVIDIA entry reuses the generic WNA16 implementation for fallbacks.
    return (
        flaggems_vllm.vendor_name == "nvidia"
        or flaggems_vllm.fused_marlin_moe is fused_marlin_moe
    )


# -----------------------------------------------------------------------------
# Local GPTQ uint4b8 quantization helper (self-contained, no vllm dependency).
# Matches the layout produced by vllm.quantize_weights(..., uint4b8): values
# in [-7, 7] shifted to unsigned [1, 15] and packed two-per-byte into uint8.
# -----------------------------------------------------------------------------
QUANT_TYPE_UINT4B8_TAG = "uint4b8"


def _gptq_quantize_uint4b8(w_2d, group_size):
    """
    Symmetric per-group INT4 quantization with +8 offset (GPTQ uint4b8 convention).

    Self-contained replacement for vllm.quantize_weights(w, scalar_types.uint4b8,
    group_size, False, False). Produces unpacked integer codes (each cell a
    nibble in [0, 15]) plus the exact dequantized FP reference, both compatible
    with the layout fused_moe_kernel_gptq_awq consumes.

    Args:
        w_2d: (out_dim, in_dim), fp16 or bf16.
        group_size: int, must divide in_dim.

    Returns:
        w_ref:  (out_dim, in_dim), same dtype.  Dequantized reference values.
        w_q_unsigned: (out_dim, in_dim), uint8.  Each cell a nibble in [0, 15].
        scales: (out_dim, in_dim // group_size), same dtype as w_2d.
    """
    out_dim, in_dim = w_2d.shape
    assert in_dim % group_size == 0
    ng = in_dim // group_size

    w_grouped = w_2d.reshape(out_dim, ng, group_size).to(torch.float32)
    max_abs = w_grouped.abs().amax(dim=-1, keepdim=True)
    # scale = max_abs / 7  (symmetric INT4 range [-7, 7] after +8 offset -> [1, 15])
    scales_fp = (max_abs / 7.0).clamp(min=1e-8)

    w_q_signed = torch.round(w_grouped / scales_fp).clamp(-7, 7)
    w_ref_grouped = (w_q_signed * scales_fp).to(w_2d.dtype)
    w_q_unsigned = (w_q_signed + 8).clamp(0, 15).to(torch.uint8)

    w_ref = w_ref_grouped.reshape(out_dim, in_dim)
    w_q_unsigned = w_q_unsigned.reshape(out_dim, in_dim)
    scales = scales_fp.squeeze(-1).to(w_2d.dtype)
    return w_ref, w_q_unsigned, scales


QUANT_TYPE_UINT8B128_TAG = "uint8b128"


def _gptq_quantize_uint8b128(w_2d, group_size):
    """
    Symmetric per-group INT8 quantization with +128 offset (GPTQ uint8b128).

    Sister function to _gptq_quantize_uint4b8. Self-contained replacement for
    vllm.quantize_weights(w, scalar_types.uint8b128, group_size, False, False).
    Produces unpacked integer codes (each cell a byte in [0, 255], i.e.
    signed [-128, 127] shifted by +128) plus the exact dequantized FP
    reference, in the layout fused_moe_kernel_gptq_awq's W8A16 branch consumes
    (no nibble packing — one byte per element).

    Args:
        w_2d: (out_dim, in_dim), fp16 or bf16.
        group_size: int, must divide in_dim.

    Returns:
        w_ref:  (out_dim, in_dim), same dtype.  Dequantized reference values.
        w_q_unsigned: (out_dim, in_dim), uint8.  Each cell in [0, 255].
        scales: (out_dim, in_dim // group_size), same dtype as w_2d.
    """
    out_dim, in_dim = w_2d.shape
    assert in_dim % group_size == 0
    ng = in_dim // group_size

    w_grouped = w_2d.reshape(out_dim, ng, group_size)
    max_val = w_grouped.amax(dim=-1, keepdim=True)
    min_val = w_grouped.amin(dim=-1, keepdim=True)
    scales_fp = torch.maximum((max_val / 127.0).abs(), (min_val / -128.0).abs())
    scales_fp = scales_fp.clamp(min=1e-8)

    w_q_signed = torch.round(w_grouped / scales_fp).clamp(-128, 127)
    w_ref_grouped = (w_q_signed * scales_fp).to(w_2d.dtype)
    w_q_unsigned = (w_q_signed + 128).clamp(0, 255).to(torch.uint8)

    w_ref = w_ref_grouped.reshape(out_dim, in_dim)
    w_q_unsigned = w_q_unsigned.reshape(out_dim, in_dim)
    scales = scales_fp.squeeze(-1).to(w_2d.dtype)
    return w_ref, w_q_unsigned, scales


# -----------------------------------------------------------------------------
# Shape configs.
# Tuple format: (num_tokens, num_experts, hidden_size, intermediate_size, topk)
# Hard requirement: hidden_size and intermediate_size are multiples of 128
# (the wna16 group_size). Smallest legal hidden = 128.

# -----------------------------------------------------------------------------
QUICK_CONFIGS = [
    (1, 8, 128, 256, 2),
    (4, 8, 128, 256, 2),
    (16, 8, 256, 512, 2),
    (32, 8, 128, 256, 4),
]

W8A16_CONFIGS = (
    QUICK_CONFIGS[:2] + [(4, 16, 128, 1024, 2)]
    if cfg.QUICK_MODE
    else QUICK_CONFIGS
    + [
        (tokens, experts, hidden, intermediate, topk)
        for experts, hidden, intermediate, topk in (
            (8, 4096, 14336, 2),  # Mixtral-8x7B
            (256, 7168, 2048, 8),  # DeepSeek-V3 (TP=8)
            (512, 4096, 1024, 10),  # Qwen3.5-397B-A17B
            (256, 4096, 2048, 6),  # DeepSeek-V4-Flash
        )
        for tokens in (1, 16, 64, 256)
    ]
)

if cfg.QUICK_MODE:
    FULL_CONFIGS = QUICK_CONFIGS[:2]
else:
    FULL_CONFIGS = QUICK_CONFIGS + [
        (64, 8, 256, 512, 2),
        (128, 16, 128, 256, 4),
        # Mixtral-8x7B-like
        (1, 8, 4096, 14336, 2),
        (16, 8, 4096, 14336, 2),
        (64, 8, 4096, 14336, 2),
        # DeepSeek-V3-like (TP=8 shard)
        (1, 256, 7168, 2048, 8),
        (16, 256, 7168, 2048, 8),
        (64, 256, 7168, 2048, 8),
        # Qwen3-5-397B-A17B
        (1, 512, 4096, 1024, 10),
        (16, 512, 4096, 1024, 10),
        (64, 512, 4096, 1024, 10),
        # DeepSeek-V4-Flash
        (1, 256, 4096, 2048, 6),
        (16, 256, 4096, 2048, 6),
        (64, 256, 4096, 2048, 6),
    ]

GROUP_SIZE = 128


def _quantize_moe_weight(w_fp, group_size):
    """
    Apply vLLM's per-expert GPTQ quantization, returning the packed uint8
    weight and bf16/fp16 dequantized reference, in the layout fused MoE
    kernels consume.

    Args:
        w_fp: (E, out_dim, in_dim), fp16 or bf16.
    Returns:
        w_q:    (E, out_dim, in_dim // 2), uint8   (INT4 packed two-per-byte)
        w_ref:  (E, out_dim, in_dim), same dtype as w_fp  (dequantized values)
        scales: (E, out_dim, in_dim // group_size), same dtype as w_fp
    """
    E, out_dim, in_dim = w_fp.shape
    assert (
        in_dim % group_size == 0
    ), f"in_dim={in_dim} not divisible by group_size={group_size}"

    w_q = torch.empty(E, out_dim, in_dim // 2, device=w_fp.device, dtype=torch.uint8)
    w_ref = w_fp if flaggems_vllm.vendor_name == "nvidia" else torch.empty_like(w_fp)
    scales = torch.empty(
        E,
        out_dim,
        in_dim // group_size,
        device=w_fp.device,
        dtype=w_fp.dtype,
    )
    for e in range(E):
        # Self-contained GPTQ uint4b8 quantization (no vllm dependency).
        ref_e, q_e_unpacked, sc_e = _gptq_quantize_uint4b8(w_fp[e], group_size)
        # Pack two nibbles per byte; low nibble = even, high nibble = odd.
        q_e_packed = q_e_unpacked[:, 1::2] * 16 + q_e_unpacked[:, ::2]
        w_q[e] = q_e_packed
        w_ref[e] = ref_e
        scales[e] = sc_e
    return w_q, w_ref, scales


def _quantize_moe_weight_int8(w_fp, group_size):
    """
    Per-expert GPTQ uint8b128 quantization. Sister of _quantize_moe_weight
    (which is INT4 packed). INT8 weights are one byte per element — no
    nibble packing — so the output K-dim is in_dim, not in_dim // 2.

    Args:
        w_fp: (E, out_dim, in_dim), fp16 or bf16.

    Returns:
        w_q:    (E, out_dim, in_dim), uint8   (each cell in [1, 255])
        w_ref:  (E, out_dim, in_dim), same dtype as w_fp
        scales: (E, out_dim, in_dim // group_size), same dtype as w_fp
    """
    E, out_dim, in_dim = w_fp.shape
    assert (
        in_dim % group_size == 0
    ), f"in_dim={in_dim} not divisible by group_size={group_size}"
    w_q = torch.empty(E, out_dim, in_dim, device=w_fp.device, dtype=torch.uint8)
    w_ref = w_fp if flaggems_vllm.vendor_name == "nvidia" else torch.empty_like(w_fp)
    scales = torch.empty(
        E,
        out_dim,
        in_dim // group_size,
        device=w_fp.device,
        dtype=w_fp.dtype,
    )
    for e in range(E):
        ref_e, q_e, sc_e = _gptq_quantize_uint8b128(w_fp[e], group_size)
        w_q[e] = q_e
        w_ref[e] = ref_e
        scales[e] = sc_e
    return w_q, w_ref, scales


def _make_inputs_w4a16_int4(
    num_tokens, num_experts, hidden_size, intermediate_size, topk, dtype, device
):
    """
    Build all tensors for one test case.

    Returns:
        hidden_states          (M, K)        fp16/bf16
        w1_q, w2_q             packed uint8     -> wrapper input
        w1_ref, w2_ref         fp16/bf16        -> reference GEMM input
        topk_weights, topk_ids
        w1_scale, w2_scale     3D scales matching w1_q/w2_q
    """
    torch.manual_seed(0)
    # Match vLLM's test_fused_marlin_moe magnitude (test_moe.py): A, w1, w2 are
    # all scaled by 1/10 so output magnitudes stay small enough for the fixed
    # atol=4e-2 check (and the INT4 quant grid stays well-conditioned).
    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device, dtype=dtype) / 10.0
    )

    w1_fp = (
        torch.randn(
            num_experts,
            intermediate_size * 2,
            hidden_size,
            device=device,
            dtype=dtype,
        )
        / 10.0
    )
    w2_fp = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=dtype,
        )
        / 10.0
    )

    w1_q, w1_ref, w1_scale = _quantize_moe_weight(w1_fp, GROUP_SIZE)
    w2_q, w2_ref, w2_scale = _quantize_moe_weight(w2_fp, GROUP_SIZE)

    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.to(dtype)

    return (
        hidden_states,
        w1_q,
        w2_q,
        w1_ref,
        w2_ref,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    )


def _make_inputs_w8a16_int8(
    num_tokens, num_experts, hidden_size, intermediate_size, topk, dtype, device
):
    """
    Build all tensors for one W8A16 test case. Sister of _make_inputs_w4a16_int4.

    Returns:
        hidden_states          (M, K)        fp16/bf16
        w1_q, w2_q             unpacked uint8     -> wrapper input
        w1_ref, w2_ref         fp16/bf16          -> reference GEMM input
        topk_weights, topk_ids
        w1_scale, w2_scale     3D scales matching w1_q/w2_q
    """
    torch.manual_seed(0)
    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)

    w1_fp = (
        torch.randn(
            num_experts,
            intermediate_size * 2,
            hidden_size,
            device=device,
            dtype=dtype,
        )
        / 10.0
    )
    w2_fp = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=dtype,
        )
        / 10.0
    )

    w1_q, w1_ref, w1_scale = _quantize_moe_weight_int8(w1_fp, GROUP_SIZE)
    w2_q, w2_ref, w2_scale = _quantize_moe_weight_int8(w2_fp, GROUP_SIZE)

    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.to(dtype)

    return (
        hidden_states,
        w1_q,
        w2_q,
        w1_ref,
        w2_ref,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    )


# -----------------------------------------------------------------------------
# MXFP4 (E2M1 weight + per-32 E8M0 scale) round-to-nearest quantization.
# -----------------------------------------------------------------------------
MXFP4_GROUP_SIZE = 32
# Older/device-limited torch builds (e.g. Hygon torch 2.4.1) lack
# float8_e8m0fnu; uint8 carries the same E8M0 byte pattern.
_MXFP4_SCALE_DTYPE = getattr(torch, "float8_e8m0fnu", torch.uint8)
_E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M1_MID = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
_E2M1_MAX = 6.0


def _quantize_mxfp4(w_2d, group_size):
    """Round-to-nearest MXFP4. Returns w_ref (dequant), nibbles (uint8 [0,15]),
    scale_e8m0 (out, in // group_size)."""
    out_dim, in_dim = w_2d.shape
    ng = in_dim // group_size
    device = w_2d.device
    wg = w_2d.reshape(out_dim, ng, group_size).to(torch.float32)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    # E8M0 scale = 2^ceil(log2(amax / 6)) so amax / scale <= 6 (FP4 max).
    exp = torch.ceil(torch.log2((amax / _E2M1_MAX).clamp(min=1e-30))).clamp(-127, 127)
    scale = torch.exp2(exp)
    e8m0_byte = (exp + 127.0).to(torch.uint8)
    wn = wg / scale
    sign = wn < 0
    a = wn.abs().clamp(max=_E2M1_MAX)
    boundaries = torch.tensor(_E2M1_MID, device=device)
    if flaggems_vllm.vendor_name == "enflame":
        # torch_gcu topsaten bucketize rejects the default int64 output with a
        # hard process abort (P21); counting the strictly-lower boundaries in
        # int32 is bit-identical for this sorted boundary list.
        mag = (a.unsqueeze(-1) > boundaries).sum(dim=-1, dtype=torch.int32)
    else:
        mag = torch.bucketize(a, boundaries)  # 0..7
    q = torch.tensor(_E2M1_POS, device=device)[mag]
    ref = torch.where(sign, -q, q) * scale
    nibbles = (sign.to(torch.uint8) * 8 + mag.to(torch.uint8)).reshape(out_dim, in_dim)
    w_ref = ref.reshape(out_dim, in_dim).to(w_2d.dtype)
    scale_e8m0 = e8m0_byte.squeeze(-1).view(_MXFP4_SCALE_DTYPE)
    return w_ref, nibbles, scale_e8m0


def _quantize_moe_weight_mxfp4(w_fp, group_size):
    """Per-expert MXFP4 in FlagGems layout (packed two nibbles/byte + E8M0 scale)."""
    E, out_dim, in_dim = w_fp.shape
    w_q = torch.empty(E, out_dim, in_dim // 2, device=w_fp.device, dtype=torch.uint8)
    w_ref = w_fp if flaggems_vllm.vendor_name == "nvidia" else torch.empty_like(w_fp)
    scales = torch.empty(
        E,
        out_dim,
        in_dim // group_size,
        device=w_fp.device,
        dtype=_MXFP4_SCALE_DTYPE,
    )
    for e in range(E):
        ref_e, nib_e, sc_e = _quantize_mxfp4(w_fp[e], group_size)
        w_q[e] = nib_e[:, 1::2] * 16 + nib_e[:, ::2]
        w_ref[e] = ref_e
        scales[e] = sc_e
    return w_q, w_ref, scales


def _make_inputs_w4a16_mxfp4(
    num_tokens, num_experts, hidden_size, intermediate_size, topk, dtype, device
):
    torch.manual_seed(0)
    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device, dtype=dtype) / 10.0
    )
    w1_fp = (
        torch.randn(
            num_experts, intermediate_size * 2, hidden_size, device=device, dtype=dtype
        )
        / 10.0
    )
    w2_fp = (
        torch.randn(
            num_experts, hidden_size, intermediate_size, device=device, dtype=dtype
        )
        / 10.0
    )
    w1_q, w1_ref, w1_scale = _quantize_moe_weight_mxfp4(w1_fp, MXFP4_GROUP_SIZE)
    w2_q, w2_ref, w2_scale = _quantize_moe_weight_mxfp4(w2_fp, MXFP4_GROUP_SIZE)

    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(dtype)
    return (
        hidden_states,
        w1_q,
        w2_q,
        w1_ref,
        w2_ref,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    )


def _quantize_moe_weight_fp8(w_fp, group_size):
    """Quantize each expert's weights to FP8 E4M3 with per-group scales."""
    num_experts, out_dim, in_dim = w_fp.shape
    group_size = in_dim if group_size == -1 else group_size
    assert in_dim % group_size == 0

    fp8_dtype = torch.float8_e4m3fn
    fp8_info = torch.finfo(fp8_dtype)
    num_groups = in_dim // group_size
    w_q = torch.empty(num_experts, out_dim, in_dim, device=w_fp.device, dtype=fp8_dtype)
    w_ref = w_fp if flaggems_vllm.vendor_name == "nvidia" else torch.empty_like(w_fp)
    scales = torch.empty(
        num_experts,
        out_dim,
        num_groups,
        device=w_fp.device,
        dtype=w_fp.dtype,
    )
    for expert in range(num_experts):
        w_grouped = w_fp[expert].reshape(out_dim, num_groups, group_size).float()
        scales_fp = (w_grouped.abs().amax(dim=-1, keepdim=True) / fp8_info.max).clamp(
            min=1e-8
        )
        q_expert = (
            (w_grouped / scales_fp).clamp(fp8_info.min, fp8_info.max).to(fp8_dtype)
        )
        w_q[expert] = q_expert.reshape(out_dim, in_dim)
        w_ref[expert] = (
            (q_expert.float() * scales_fp).to(w_fp.dtype).reshape(out_dim, in_dim)
        )
        scales[expert] = scales_fp.squeeze(-1).to(w_fp.dtype)
    return w_q, w_ref, scales.contiguous()


def _make_inputs_fp8_weight(
    num_tokens,
    num_experts,
    hidden_size,
    intermediate_size,
    topk,
    dtype,
    device,
    group_size=GROUP_SIZE,
):
    """Build a W(FP8)A16 case with FP16/BF16 activations."""
    torch.manual_seed(0)
    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    w1_fp = (
        torch.randn(
            num_experts,
            intermediate_size * 2,
            hidden_size,
            device=device,
            dtype=dtype,
        )
        / 10.0
    )
    w2_fp = (
        torch.randn(
            num_experts, hidden_size, intermediate_size, device=device, dtype=dtype
        )
        / 10.0
    )
    w1_q, w1_ref, w1_scale = _quantize_moe_weight_fp8(w1_fp, group_size)
    w2_q, w2_ref, w2_scale = _quantize_moe_weight_fp8(w2_fp, group_size)

    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(dtype)
    return (
        hidden_states,
        w1_q,
        w2_q,
        w1_ref,
        w2_ref,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    )


def compute_max_diff(output, output_ref):
    """vLLM's Marlin accuracy metric (mean relative error), from
    vllm/tests/kernels/utils.py; test_marlin_gemm.py asserts it < 0.04."""
    return torch.mean(torch.abs(output - output_ref)) / torch.mean(
        torch.abs(output_ref)
    )


def _reference_swiglu_moe(
    hidden_states,
    w1_ref,
    w2_ref,
    topk_weights,
    topk_ids,
    apply_router_weight_on_input=False,
):
    """fp32 dequant-SwiGLU MoE ground truth (weights cast per-expert to avoid a
    full fp32 copy of the (E, *, *) tensors)."""
    M, K = hidden_states.shape
    _, two_N, _ = w1_ref.shape
    N = two_N // 2
    topk = topk_ids.shape[1]
    hs = hidden_states.float()
    tw = topk_weights.float()
    out = torch.zeros(M, K, device=hidden_states.device, dtype=torch.float32)
    for m in range(M):
        x = hs[m]
        for k in range(topk):
            e = topk_ids[m, k].item()
            route_weight = tw[m, k]
            route_input = route_weight * x if apply_router_weight_on_input else x
            gate_up = w1_ref[e].float() @ route_input
            gate, up = gate_up[:N], gate_up[N:]
            act = torch.nn.functional.silu(gate) * up
            y = w2_ref[e].float() @ act
            out[m] += y if apply_router_weight_on_input else route_weight * y
    return out


def _expert_routes(ids, num_experts):
    if flaggems_vllm.vendor_name == "nvidia":
        # One host read of the histogram serves all experts. torch.where per
        # expert otherwise synchronizes hundreds of times per test case.
        flat = ids.reshape(-1).long()
        counts = torch.bincount(flat, minlength=num_experts).tolist()
        order = flat.argsort(stable=True)
        for expert, routes in enumerate(order.split(counts)):
            if routes.numel():
                yield expert, routes // ids.shape[1], routes % ids.shape[1]
    else:
        for expert in range(num_experts):
            tokens, slots = torch.where(ids == expert)
            if tokens.numel():
                yield expert, tokens, slots


def _reference_w8a16_grouped(
    hs, w1_ref, w2_ref, tw, ti, apply_router_weight_on_input=False, group128=None
):
    """FP32 MoE reference with one weight conversion per active expert."""

    def decode_weight(bank, expert, layer):
        codes = bank[expert]
        if group128 is None:
            return codes.float()
        # Dequantize integer codes directly in FP32 without BF16/FP16 rounding.
        bits, scales = group128
        if bits == 4:
            codes = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
        signed = codes.float().unflatten(-1, (-1, 128)) - (1 << (bits - 1))
        return (signed * scales[layer][expert].float().unsqueeze(-1)).flatten(-2)

    ref = torch.zeros_like(hs, dtype=torch.float32)
    for expert, tokens, slots in _expert_routes(ti, w1_ref.shape[0]):
        if flaggems_vllm.vendor_name == "mthreads":
            tokens = tokens.contiguous()
        route_input = hs[tokens].float()
        route_weight = tw[tokens, slots, None].float()
        route_input = (
            route_input * route_weight if apply_router_weight_on_input else route_input
        )
        gate, up = (route_input @ decode_weight(w1_ref, expert, 0).T).chunk(2, dim=-1)
        values = (torch.nn.functional.silu(gate) * up) @ decode_weight(
            w2_ref, expert, 1
        ).T
        if apply_router_weight_on_input:
            ref.index_add_(0, tokens, values)
        else:
            ref.index_add_(0, tokens, values * route_weight)
    return ref


def _check_w4a16_int4(inputs, apply_router_weight_on_input):
    """Compare fused_marlin_moe (packed INT4) against PyTorch reference (dequant)."""
    hs, w1_q, w2_q, w1_ref, w2_ref, tw, ti, w1s, w2s = inputs
    result = flaggems_vllm.fused_marlin_moe_w4a16(
        hidden_states=hs,
        w1=w1_q,
        w2=w2_q,
        bias1=None,
        bias2=None,
        w1_scale=w1s,
        w2_scale=w2s,
        topk_weights=tw,
        topk_ids=ti,
        quant_type_id=QUANT_TYPE_UINT4B8,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    if flaggems_vllm.vendor_name == "ascend":
        ref = _reference_w8a16_grouped(
            hs,
            w1_q,
            w2_q,
            tw,
            ti,
            apply_router_weight_on_input=apply_router_weight_on_input,
            group128=(4, (w1s, w2s)),
        )
    else:
        reference = (
            _reference_w8a16_grouped
            if flaggems_vllm.vendor_name == "nvidia"
            else _reference_swiglu_moe
        )
        ref = reference(
            hs,
            w1_ref,
            w2_ref,
            tw,
            ti,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )
    torch_device_fn.synchronize()

    max_diff = compute_max_diff(result.float(), ref)
    assert max_diff < 0.04, f"max_diff={max_diff:.4f}"


@pytest.mark.parametrize(
    "precision",
    [
        pytest.param(
            "int8",
            marks=pytest.mark.skipif(
                flaggems_vllm.vendor_name in ("metax", "mthreads"),
                reason="MetaX and MThreads backends do not implement INT8 W8A16",
            ),
        ),
        pytest.param("fp8", marks=NEEDS_NATIVE_FP8),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("output_mode", ["out", "inplace", "alias"])
@pytest.mark.parametrize(
    "shape",
    [
        (4, 256, 512),
        (1, 1024, 1024),
        (65, 256, 512),
        pytest.param(
            (1, 1024, 128),
            marks=[
                pytest.mark.fused_marlin_moe_w8a16,
                pytest.mark.skipif(
                    flaggems_vllm.vendor_name != "thead", reason="T-Head split GEMV"
                ),
            ],
            id="ppu-split-gemv",
        ),
        pytest.param(
            (4096, 128, 256),
            marks=[
                pytest.mark.fused_marlin_moe_w8a16,
                pytest.mark.skipif(
                    flaggems_vllm.vendor_name != "thead",
                    reason="T-Head bounded dense path",
                ),
            ],
            id="ppu-dense",
        ),
    ],
)
def test_fused_marlin_moe_w8a16_output(precision, dtype, output_mode, shape):
    if flaggems_vllm.vendor_name == "ascend":
        pytest.skip("Ascend requires an internally allocated output")
    make_inputs = (
        _make_inputs_fp8_weight if precision == "fp8" else _make_inputs_w8a16_int8
    )
    hs, w1, w2, w1_ref, w2_ref, tw, ti, s1, s2 = make_inputs(
        shape[0], 4, shape[1], shape[2], 2, dtype, flaggems_vllm.device
    )
    ref = _reference_swiglu_moe(hs, w1_ref, w2_ref, tw, ti)
    destination = torch.empty_like(hs) if output_mode == "out" else hs
    options = {"inplace": True} if output_mode == "inplace" else {"output": destination}
    result = flaggems_vllm.fused_marlin_moe_w8a16(
        hs,
        w1,
        w2,
        None,
        None,
        s1,
        s2,
        tw,
        ti,
        QUANT_TYPE_FP8_E4M3 if precision == "fp8" else QUANT_TYPE_UINT8B128,
        **options,
    )
    assert result is destination
    assert compute_max_diff(result.float(), ref) < 0.04


@pytest.mark.skipif(not _runs_generic_impl(), reason=_GENERIC_GATE_REASON)
@pytest.mark.parametrize("precision", W8_PRECISIONS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 16])
def test_fused_marlin_moe_w8a16_precision_entry(precision, dtype, num_tokens):
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    make_inputs = (
        _make_inputs_fp8_weight if precision == "fp8" else _make_inputs_w8a16_int8
    )
    hs, w1, w2, r1, r2, tw, ti, s1, s2 = make_inputs(
        num_tokens, 4, 1024, 1024, 2, dtype, flaggems_vllm.device
    )
    fn = getattr(module, f"fused_marlin_moe_w8a16_{precision}")
    result = fn(hs, w1, w2, tw, ti, w1_scale=s1, w2_scale=s2)
    ref = _reference_swiglu_moe(hs, r1, r2, tw, ti)
    assert compute_max_diff(result.float(), ref) < 0.04
    with pytest.raises(ValueError, match="weight dtype"):
        fn(hs, w1, w2.float(), tw, ti, w1_scale=s1, w2_scale=s2)
    with pytest.raises(ValueError, match="both inplace"):
        fn(hs, w1, w2, tw, ti, w1_scale=s1, w2_scale=s2, inplace=True, output=hs)


@triton.jit
def _check_w8a16_int8_dequant(Q, S, OUT, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(Q + offsets)
    scale = tl.load(S + offsets)
    result = _dequant_w8a16_int8_packed(q, scale, OUT.dtype.element_ty)
    tl.store(OUT + offsets, result)


@pytest.mark.skipif(not _is_hopper(), reason="Packed BF16 PTX requires Hopper")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_marlin_moe_w8a16_int8_packed_dequant(dtype):
    # Check byte ordering, signed centering, and rounding for every UINT8 code.
    q = torch.arange(256, device=flaggems_vllm.device).to(torch.uint8).repeat(257)
    torch.manual_seed(750)
    scales = (torch.randn(q.numel(), device=q.device) * 0.1).to(dtype)
    result = torch.empty_like(scales)
    _check_w8a16_int8_dequant[(q.numel() // 256,)](q, scales, result, BLOCK=256)
    expected = ((q.float() - 128.0) * scales.float()).to(dtype)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.skipif(not _runs_generic_impl(), reason=_GENERIC_GATE_REASON)
@pytest.mark.parametrize("precision", W8_PRECISIONS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_marlin_moe_w8a16_shared_silu(monkeypatch, precision, dtype):
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    make_inputs = (
        _make_inputs_fp8_weight if precision == "fp8" else _make_inputs_w8a16_int8
    )
    hs, w1, w2, r1, r2, tw, ti, s1, s2 = make_inputs(
        16, 8, 256, 512, 2, dtype, flaggems_vllm.device
    )
    ti[:, 0] = 0
    ti[:, 1] = 1
    shared_silu = module.silu_and_mul_out
    calls = []

    def checked_silu(gate, up, out):
        assert torch.isfinite(gate).all() and torch.isfinite(up).all()
        assert gate.stride(0) == 2 * gate.shape[1]
        assert up.stride() == gate.stride()
        calls.append(out.shape)
        return shared_silu(gate, up, out)

    monkeypatch.setattr(module, "silu_and_mul_out", checked_silu)
    ref = _reference_swiglu_moe(hs, r1, r2, tw, ti)
    for _ in range(2):
        result = fused_marlin_moe(
            hs,
            w1,
            w2,
            None,
            None,
            s1,
            s2,
            tw,
            ti,
            QUANT_TYPE_FP8_E4M3 if precision == "fp8" else QUANT_TYPE_UINT8B128,
        )
        assert compute_max_diff(result.float(), ref) < 0.04
    assert len(calls) == 2


@pytest.mark.skipif(not _runs_generic_impl(), reason=_GENERIC_GATE_REASON)
@pytest.mark.parametrize(
    "precision,fast", [("int8", True), ("fp8", True), ("int8", False)]
)
@pytest.mark.parametrize("sm", [80, 89, 90, 100])
@pytest.mark.parametrize("with_output", [False, True])
def test_fused_marlin_moe_w8a16_dispatch(monkeypatch, precision, fast, sm, with_output):
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    device = flaggems_vllm.device
    hs = torch.randn((1, 128), dtype=torch.bfloat16, device=device)
    output = torch.empty_like(hs) if with_output else None
    dtype = torch.float8_e4m3fn if precision == "fp8" else torch.uint8
    w1 = torch.empty((2, 256, 128), dtype=dtype, device=device)
    w2 = torch.empty((2, 128, 128), dtype=dtype, device=device)
    s1 = torch.empty((2, 256, 1), dtype=hs.dtype, device=device)
    s2 = torch.empty((2, 128, 1), dtype=hs.dtype, device=device)
    tw = torch.empty((1, 1), device=device)
    ti = torch.empty((1, 1), dtype=torch.int64, device=device)
    bias = None if fast else torch.empty((2, 256), dtype=hs.dtype, device=device)
    calls = []

    def native(*args, **kwargs):
        calls.append("native")
        assert kwargs["output"] is output
        assert kwargs["use_fp8"] == (precision == "fp8")
        assert kwargs["device_info"].is_hopper == (sm >= 90)
        return output if with_output else hs

    def generic(**kwargs):
        assert kwargs["use_int8_w8a16"] and not kwargs["use_int4_w4a16"]
        assert kwargs["w1_bias"] is bias
        calls.append("generic")
        return hs

    def wrong_precision():
        pytest.fail("W8A16 dispatch must not evaluate the W4 architecture branch")

    monkeypatch.setattr(module, "_is_hopper", wrong_precision)
    monkeypatch.setattr(
        module, "_get_device_info", lambda device: module._DeviceInfo(sm >= 90, False)
    )
    monkeypatch.setattr(module, "_fused_marlin_moe_w8a16", native)
    monkeypatch.setattr(module, "_fused_marlin_moe_impl", generic)
    if precision == "fp8" and sm < 90:
        with pytest.raises(NotImplementedError, match="FP8 W8A16.*SM90"):
            fused_marlin_moe(
                hs, w1, w2, bias, None, s1, s2, tw, ti, QUANT_TYPE_FP8_E4M3
            )
        assert not calls
        return
    result = fused_marlin_moe(
        hs,
        w1,
        w2,
        bias,
        None,
        s1,
        s2,
        tw,
        ti,
        QUANT_TYPE_FP8_E4M3 if precision == "fp8" else QUANT_TYPE_UINT8B128,
        output=output,
    )
    assert result is (output if with_output else hs)
    assert calls == ["native" if fast else "generic"]
    if not fast:
        torch.testing.assert_close(result, hs, rtol=0, atol=0)
        invalid_outputs = (
            torch.empty((128,), dtype=hs.dtype, device=device),
            torch.empty(hs.shape, dtype=torch.float32, device=device),
            torch.empty(hs.shape, dtype=hs.dtype, device="cpu"),
            torch.empty((1, 256), dtype=hs.dtype, device=device)[:, ::2],
        )
        for invalid in invalid_outputs:
            with pytest.raises(ValueError, match="output must match"):
                fused_marlin_moe(
                    hs,
                    w1,
                    w2,
                    bias,
                    None,
                    s1,
                    s2,
                    tw,
                    ti,
                    QUANT_TYPE_UINT8B128,
                    output=invalid,
                )


@pytest.mark.parametrize(
    "vendor,device_type", [("mthreads", "musa"), ("amd", "cuda"), ("nvidia", "cpu")]
)
@pytest.mark.parametrize("use_fp8", [False, True])
def test_fused_marlin_moe_w8a16_backend_guard(
    monkeypatch, vendor, device_type, use_fp8
):
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    monkeypatch.setattr(module.runtime.device, "vendor_name", vendor)
    hs = SimpleNamespace(device=SimpleNamespace(type=device_type))
    w = SimpleNamespace(ndim=3, dtype=torch.float8_e4m3fn if use_fp8 else torch.uint8)
    with pytest.raises(NotImplementedError, match="NVIDIA CUDA"):
        fused_marlin_moe(
            hs,
            w,
            w,
            None,
            None,
            None,
            None,
            None,
            None,
            QUANT_TYPE_FP8_E4M3 if use_fp8 else QUANT_TYPE_UINT8B128,
        )


def test_fused_marlin_moe_w8a16_target_device(monkeypatch):
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    monkeypatch.setattr(module.runtime.device, "vendor_name", "nvidia")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(
            major=8 if index == 0 else 9, multi_processor_count=100
        ),
    )
    # Bypass the cache to avoid leaking simulated properties into other tests.
    monkeypatch.setattr(module, "_get_device_info", module._get_device_info.__wrapped__)
    monkeypatch.setattr(
        module, "_fused_marlin_moe_w8a16", lambda *a, **kw: kw["device_info"]
    )
    w = SimpleNamespace(ndim=3, dtype=torch.float8_e4m3fn, shape=(2, 256, 128))
    hs = SimpleNamespace(device=torch.device("cuda:1"))
    assert fused_marlin_moe(
        hs, w, w, None, None, None, None, None, None, QUANT_TYPE_FP8_E4M3
    ).is_hopper
    hs.device = torch.device("cuda:0")
    with pytest.raises(NotImplementedError, match="SM90"):
        fused_marlin_moe(
            hs, w, w, None, None, None, None, None, None, QUANT_TYPE_FP8_E4M3
        )
    w.dtype = torch.uint8
    assert not fused_marlin_moe(
        hs, w, w, None, None, None, None, None, None, QUANT_TYPE_UINT8B128
    ).is_hopper


@pytest.mark.skipif(not _runs_generic_impl(), reason=_GENERIC_GATE_REASON)
@pytest.mark.parametrize("precision", ["int8", "fp8"])
@pytest.mark.parametrize("sm", [80, 89, 90])
@pytest.mark.parametrize("num_tokens", [1, 16, 1024, 4096])
def test_fused_marlin_moe_w8a16_native_arch_dispatch(
    monkeypatch, precision, sm, num_tokens
):
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    device = flaggems_vllm.device
    hs = torch.empty((num_tokens, 1024), dtype=torch.bfloat16, device=device)
    dtype = torch.float8_e4m3fn if precision == "fp8" else torch.uint8
    w1 = torch.empty((2, 2048, 1024), dtype=dtype, device=device)
    w2 = torch.empty((2, 1024, 1024), dtype=dtype, device=device)
    s1 = torch.empty((2, 2048, 8), dtype=hs.dtype, device=device)
    s2 = torch.empty((2, 1024, 8), dtype=hs.dtype, device=device)
    tw = torch.empty((num_tokens, 1), device=device)
    ti = torch.empty((num_tokens, 1), dtype=torch.int64, device=device)
    calls = []
    queried_devices = []

    def device_info(device):
        queried_devices.append(device)
        return module._DeviceInfo(sm >= 90, False)

    monkeypatch.setattr(module, "_get_device_info", device_info)
    monkeypatch.setattr(module, "zero", lambda output: None)
    monkeypatch.setattr(module, "_prepare_w8a16_routing", lambda *a, **kw: ())
    monkeypatch.setattr(
        module, "_launch_w8a16_int8_gemv", lambda *a: calls.append("gemv")
    )
    monkeypatch.setattr(
        module, "invoke_fused_moe_full_swiglu", lambda *a: calls.append(a[-1])
    )
    fn = getattr(module, f"fused_marlin_moe_w8a16_{precision}")
    if precision == "fp8" and sm < 90:
        with pytest.raises(NotImplementedError, match="FP8 W8A16.*SM90"):
            fn(hs, w1, w2, tw, ti, w1_scale=s1, w2_scale=s2)
        assert not calls
        assert queried_devices == [hs.device]
        return
    result = fn(hs, w1, w2, tw, ti, w1_scale=s1, w2_scale=s2)
    assert queried_devices == [hs.device]
    assert result.shape == hs.shape and result.dtype == hs.dtype
    if precision == "int8" and sm >= 90 and num_tokens == 1:
        assert calls == ["gemv"]
    else:
        assert len(calls) == 1
        assert calls[0].use_fp8 == (precision == "fp8")
        assert calls[0].use_packed_int8 == (
            precision == "int8" and sm >= 90 and 1 < num_tokens <= 1024
        )


def test_fused_marlin_moe_w8a16_library_tuning():
    from flaggems_vllm.utils.libentry import LibEntry, LibTuner

    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    kernels = [
        value
        for name, value in vars(module).items()
        if name.startswith("_fused_moe_kernel_w8a16_")
    ]
    kernels.append(module._w8a16_int8_route_gemv)
    assert len(kernels) == 10
    for kernel in kernels:
        assert isinstance(kernel, LibEntry)
        assert isinstance(kernel.fn, LibTuner)
        assert kernel.fn.configs
        assert all(config.maxnreg is None for config in kernel.fn.configs)


def test_fused_marlin_moe_w8a16_fp8_down_prune():
    """Few tokens and a short K loop drop the deeper pipelines; others keep all."""
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    prune = module._prune_w8a16_fp8_down_configs
    # Exercise every stage independently of the backend production table.
    configs = [
        triton.Config(
            {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": block_k},
            num_warps=4,
            num_stages=stages,
        )
        for block_k in (64, 128)
        for stages in (1, 2, 3)
    ]
    assert {config.num_stages for config in configs} == {1, 2, 3}

    def kept(num_tokens, intermediate):
        return prune(configs, {"T": num_tokens, "I": intermediate})

    # I=256 gives at most four K iterations: only one-stage candidates stay.
    assert kept(16, 256)
    assert {config.num_stages for config in kept(16, 256)} == {1}
    assert kept(16, 256) == [config for config in configs if config.num_stages == 1]
    # More tokens, or a longer K loop, keep every candidate.
    assert kept(17, 256) == configs
    assert kept(16, 768) == configs


@pytest.mark.parametrize("is_hopper", [False, True])
def test_fused_marlin_moe_w8a16_compatible_configs(is_hopper):
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    configs = [
        triton.Config({"BLOCK_SIZE_N": 64}, num_stages=stage) for stage in (1, 2, 3)
    ]
    name = "fused_marlin_moe_w8a16_fp8_down"
    result = module._w8a16_compatible_configs(configs, is_hopper, name)
    if is_hopper:
        assert result == configs[:1]
        with pytest.raises(NotImplementedError, match="single-stage"):
            module._w8a16_compatible_configs(configs[1:], True, name)
    else:
        assert result is configs
    assert (
        module._w8a16_compatible_configs(
            configs, is_hopper, "fused_marlin_moe_w8a16_fp8_gateup"
        )
        is configs
    )
    assert [config.num_stages for config in configs] == [1, 2, 3]


def test_fused_marlin_moe_w8a16_fp8_down_stage_table():
    from flaggems_vllm.runtime.backend import BackendArchEvent

    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    is_hopper = (
        flaggems_vllm.vendor_name == "nvidia" and BackendArchEvent().arch == "hopper"
    )
    kernels = {
        name: value.fn
        for name, value in vars(module).items()
        if name.startswith("_fused_moe_kernel_w8a16_")
    }
    assert len(kernels) == 9
    affected = {
        "_fused_moe_kernel_w8a16_gateup_silu_int8",
        "_fused_moe_kernel_w8a16_unified_moe_int8",
        "_fused_moe_kernel_w8a16_gateup_silu_fp8",
        "_fused_moe_kernel_w8a16_down_fp8",
        "_fused_moe_kernel_w8a16_unified_moe_fp8",
    }
    for name, kernel in kernels.items():
        assert kernel.configs
        if is_hopper and name in affected:
            assert {config.num_stages for config in kernel.configs} == {1}
    gateup = module._fused_moe_kernel_w8a16_gateup_fp8.fn
    assert any(config.num_stages > 1 for config in gateup.configs)
    if not is_hopper:
        down = module._fused_moe_kernel_w8a16_down_fp8.fn
        assert any(config.num_stages > 1 for config in down.configs)


def test_fused_marlin_moe_w8a16_fp8_down_cache_version():
    """The down kernel's pruning rule only runs on a cache miss.

    A table written before the rule existed keeps serving its three-stage
    results unless the kernel names a new table. The mechanism itself is
    covered in test_libentry.py; this pins the kernel that depends on it.
    """
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    down = module._fused_moe_kernel_w8a16_down_fp8.fn

    assert down.early_config_prune is module._prune_w8a16_fp8_down_configs
    assert down.cache_version is not None


@pytest.mark.parametrize("blocks", [(64, 128), (128, 64)])
def test_fused_marlin_moe_w8a16_tuning_cache(tmp_path, blocks):
    from flaggems_vllm.utils.models.sql import SQLPersistantModel

    url = f"sqlite:///{tmp_path / 'tuning.sqlite'}"
    name = f"w8a16_{tmp_path.name}"
    model = SQLPersistantModel(url)
    configs = [triton.Config({"BLOCK_SIZE_N": block}) for block in blocks]
    for index, config in enumerate(configs):
        key = (index, "torch.bfloat16")
        model.put_config(name, key, config)
        model.put_benchmark(name, key, config, (1.0, 0.9, 1.1))
    # Exercise persistent reload as well as replacement of one winning config.
    reloaded = SQLPersistantModel(url)
    for index, config in enumerate(configs):
        key = (index, "torch.bfloat16")
        assert reloaded.get_config(name, key).all_kwargs() == config.all_kwargs()
        assert reloaded.get_benchmark(name, key, config) == (1.0, 0.9, 1.1)
    key = (0, "torch.bfloat16")
    reloaded.put_config(name, key, configs[1].all_kwargs())
    assert reloaded.get_config(name, key).all_kwargs() == configs[1].all_kwargs()
    reloaded.put_benchmark(name, key, configs[1].all_kwargs(), (2.0, 1.9, 2.1))
    assert reloaded.get_benchmark(name, key, configs[1]) == (2.0, 1.9, 2.1)


@pytest.mark.skipif(not _runs_generic_impl(), reason=_GENERIC_GATE_REASON)
@NEEDS_NATIVE_FP8
@pytest.mark.parametrize("num_tokens", [512, 513, 1024])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_marlin_moe_w8a16_fp8_gateup_pipeline(num_tokens, dtype):
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    configs = module._fused_moe_kernel_w8a16_gateup_fp8.fn.configs
    assert any(config.num_stages > 1 for config in configs)
    hs, w1, w2, r1, r2, tw, ti, s1, s2 = _make_inputs_fp8_weight(
        num_tokens, 8, 1024, 1024, 2, dtype, flaggems_vllm.device
    )
    ref = _reference_w8a16_grouped(hs, r1, r2, tw, ti)
    for _ in range(2):
        result = fused_marlin_moe(
            hs, w1, w2, None, None, s1, s2, tw, ti, QUANT_TYPE_FP8_E4M3
        )
        assert torch.isfinite(result).all()
        assert compute_max_diff(result.float(), ref) < 0.04


@pytest.mark.skipif(not _runs_generic_impl(), reason=_GENERIC_GATE_REASON)
@pytest.mark.parametrize("precision", W8_PRECISIONS)
def test_fused_marlin_moe_w8a16_empty_and_invalid(precision):
    make_inputs = (
        _make_inputs_fp8_weight if precision == "fp8" else _make_inputs_w8a16_int8
    )
    hs, w1, w2, _, _, tw, ti, s1, s2 = make_inputs(
        1, 4, 256, 512, 2, torch.bfloat16, flaggems_vllm.device
    )
    args = dict(
        hidden_states=hs,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=s1,
        w2_scale=s2,
        topk_weights=tw,
        topk_ids=ti,
        quant_type_id=(
            QUANT_TYPE_FP8_E4M3 if precision == "fp8" else QUANT_TYPE_UINT8B128
        ),
    )
    with pytest.raises(ValueError, match="weight dtype"):
        fused_marlin_moe(**dict(args, w2=w2.float()))
    with pytest.raises(ValueError, match="rank-3"):
        fused_marlin_moe(**dict(args, w2=w2.flatten()))
    with pytest.raises(ValueError, match="positive integer"):
        fused_marlin_moe(**dict(args, group_size=0))
    if precision == "fp8" and PRE_SM90:
        with pytest.raises(NotImplementedError, match="FP8 W8A16 requires NVIDIA SM90"):
            fused_marlin_moe(**args)
        return
    with pytest.raises(ValueError, match="Scales must have shape"):
        fused_marlin_moe(**dict(args, w1_scale=s1[..., :1]))
    with pytest.raises(ValueError, match="output must match"):
        fused_marlin_moe(**dict(args, output=torch.empty_like(hs[:, :1])))
    with pytest.raises(ValueError, match="contiguous"):
        fused_marlin_moe(
            **dict(
                args,
                hidden_states=hs.expand(2, -1),
                topk_ids=ti.expand(2, -1),
                topk_weights=tw.expand(2, -1),
            )
        )
    with pytest.raises(ValueError, match="both inplace"):
        fused_marlin_moe(**dict(args, inplace=True, output=hs))
    with pytest.raises(NotImplementedError, match="callbacks"):
        fused_marlin_moe(**dict(args, activation_func=lambda x: x))
    if precision == "fp8":
        for options in (
            {"group_size": 64},
            {"bias1": torch.empty((4, 1024), dtype=hs.dtype, device=hs.device)},
            {"w1_zeros": torch.empty_like(s1, dtype=torch.uint8)},
            {"apply_router_weight_on_input": True},
        ):
            with pytest.raises(NotImplementedError, match="FP8 W8A16 requires"):
                fused_marlin_moe(**dict(args, **options))
    empty = dict(args, hidden_states=hs[:0], topk_ids=ti[:0], topk_weights=tw[:0])
    result = fused_marlin_moe(**empty)
    assert result.shape == (0, 256) and result.dtype == hs.dtype
    assert fused_marlin_moe(**empty, inplace=True) is empty["hidden_states"]


@pytest.mark.skipif(not _runs_generic_impl(), reason=_GENERIC_GATE_REASON)
@pytest.mark.parametrize("concentrated", [False, True])
@pytest.mark.parametrize("zero_output", [False, True])
@pytest.mark.parametrize(
    "t,e,k,block_m",
    [
        (1, 16, 2, 2),
        (4, 16, 2, 4),
        (16, 16, 2, 1),
        (16, 16, 2, 4),
        (65, 16, 2, 16),
        (16, 8, 2, 8),
        (64, 8, 2, 32),
        (16, 512, 10, 4),
        (256, 512, 10, 8),
    ],
)
def test_fused_marlin_moe_w8a16_shared_routing(
    monkeypatch, concentrated, zero_output, t, e, k, block_m
):
    module = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    align = module.moe_align_block_size
    calls = []

    def shared_align(*args, **kwargs):
        calls.append(True)
        return align(*args, **kwargs)

    monkeypatch.setattr(module, "moe_align_block_size", shared_align)
    dispatch = torch.arange(t * k, device=flaggems_vllm.device).reshape(t, k)
    ids = dispatch % (2 if concentrated else e)
    weights = (dispatch + 1).float() / (t * k)
    output = (
        torch.full((t, 128), 3.0, device=flaggems_vllm.device) if zero_output else None
    )
    tids, experts, sorted_weights, capacity = _prepare_w8a16_routing(
        ids, weights, e, block_m, output=output
    )
    assert capacity <= t * k * block_m
    assert tids.numel() == sorted_weights.numel() == capacity
    assert experts.numel() == capacity // block_m
    assert bool(calls) == (t > 4 and not (t <= 16 and t * k <= 32))
    if output is not None:
        assert torch.count_nonzero(output) == 0
    tids, experts, sorted_weights = tids.cpu(), experts.cpu(), sorted_weights.cpu()
    ids, weights = ids.cpu(), weights.cpu()
    actual = []
    for row in range(capacity):
        token = int(tids[row])
        expert = int(experts[row // block_m])
        if token < t:
            assert 0 <= expert < e
            actual.append((token, expert, float(sorted_weights[row])))
        else:
            assert token == t and sorted_weights[row] == 0
    expected = [
        (token, int(ids[token, slot]), float(weights[token, slot]))
        for token in range(t)
        for slot in range(k)
    ]
    assert sorted(actual) == sorted(expected)
    assert torch.all(tids.view(-1, block_m)[experts < 0] == t)
    assert torch.all((tids.view(-1, block_m)[experts >= 0] < t).any(dim=1))


@pytest.mark.skipif(not _runs_generic_impl(), reason=_GENERIC_GATE_REASON)
@pytest.mark.parametrize("fp32_scales", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "precision,t,group_size,zero_points",
    [
        pytest.param(
            precision,
            t,
            group_size,
            "none",
            marks=NEEDS_NATIVE_FP8 if precision == "fp8" else (),
        )
        for precision in ("int8", "fp8")
        for t, group_size in ((1, 256), (16, 384), (64, 256), (1025, 128), (1025, 384))
    ]
    + [
        ("int8", 16, 64, "none"),
        ("int8", 1, 256, "both"),
        ("int8", 16, 384, "w1"),
        ("int8", 64, 256, "w2"),
        ("int8", 1025, 384, "both"),
    ],
)
def test_fused_marlin_moe_w8a16_group_alignment(
    dtype, precision, t, group_size, zero_points, fp32_scales
):
    """Exercise aligned K tiles, non-power-of-two groups, and optional zero points."""
    torch.manual_seed(91)
    device = flaggems_vllm.device
    e, h, i, topk = 2, 2 * group_size, 2 * group_size, 1
    hs = torch.randn((t, h), device=device, dtype=dtype) * 0.1
    ti = (torch.arange(t, device=device) % e).reshape(t, topk)
    tw = torch.full((t, topk), 0.7, device=device, dtype=torch.float32)

    def make_weight(n, k, with_zero):
        scale = (torch.rand((e, n, k // group_size), device=device) + 0.5) * 0.005
        scale = scale.to(torch.float32 if fp32_scales else dtype)
        zeros = None
        if precision == "fp8":
            q = (torch.randn((e, n, k), device=device) * 4).to(torch.float8_e4m3fn)
            dequant = q.float()
        else:
            q = torch.randint(116, 140, (e, n, k), device=device, dtype=torch.uint8)
            if with_zero:
                zeros = torch.randint(
                    124, 132, scale.shape, device=device, dtype=torch.uint8
                )
                dequant = q.float() - zeros.float().repeat_interleave(
                    group_size, dim=-1
                )
            else:
                dequant = q.float() - 128
        ref = (dequant * scale.repeat_interleave(group_size, dim=-1)).to(dtype)
        return q, scale, zeros, ref

    w1, s1, z1, w1_ref = make_weight(2 * i, h, zero_points in ("both", "w1"))
    w2, s2, z2, w2_ref = make_weight(h, i, zero_points in ("both", "w2"))
    result = fused_marlin_moe(
        hs,
        w1,
        w2,
        None,
        None,
        s1,
        s2,
        tw,
        ti,
        QUANT_TYPE_FP8_E4M3 if precision == "fp8" else QUANT_TYPE_UINT8B128,
        group_size=group_size,
        w1_zeros=z1,
        w2_zeros=z2,
    )
    ref = _reference_swiglu_moe(hs, w1_ref, w2_ref, tw, ti)
    assert compute_max_diff(result.float(), ref) < 0.04


@pytest.mark.skipif(not _runs_generic_impl(), reason=_GENERIC_GATE_REASON)
@pytest.mark.parametrize("precision", W8_PRECISIONS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1025, 4096, 32768])
def test_fused_marlin_moe_w8a16_large_batch(precision, dtype, num_tokens):
    """Cover the fused large-M path and accumulation from multiple expert routes."""
    make_inputs = (
        _make_inputs_fp8_weight if precision == "fp8" else _make_inputs_w8a16_int8
    )
    hs, w1, w2, w1_ref, w2_ref, tw, ti, s1, s2 = make_inputs(
        num_tokens, 8, 1024, 1024, 2, dtype, flaggems_vllm.device
    )
    result = fused_marlin_moe(
        hs,
        w1,
        w2,
        None,
        None,
        s1,
        s2,
        tw,
        ti,
        QUANT_TYPE_FP8_E4M3 if precision == "fp8" else QUANT_TYPE_UINT8B128,
    )
    ref = _reference_w8a16_grouped(hs, w1_ref, w2_ref, tw, ti)
    assert compute_max_diff(result.float(), ref) < 0.04


def _check_w8a16_int8(config, dtype):
    """Compare fused_marlin_moe (unpacked INT8) against PyTorch reference (dequant)."""
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device

    hs, w1_q, w2_q, w1_ref, w2_ref, tw, ti, w1s, w2s = _make_inputs_w8a16_int8(
        num_tokens,
        num_experts,
        hidden_size,
        intermediate_size,
        topk,
        dtype,
        device,
    )
    result = flaggems_vllm.fused_marlin_moe(
        bias1=None,
        bias2=None,
        quant_type_id=QUANT_TYPE_UINT8B128,
        hidden_states=hs,
        w1=w1_q,
        w2=w2_q,
        w1_scale=w1s,
        w2_scale=w2s,
        topk_weights=tw,
        topk_ids=ti,
    )
    if flaggems_vllm.vendor_name == "ascend":
        ref = _reference_w8a16_grouped(hs, w1_q, w2_q, tw, ti, group128=(8, (w1s, w2s)))
    else:
        ref = _reference_w8a16_grouped(hs, w1_ref, w2_ref, tw, ti)
    torch_device_fn.synchronize()
    # INT8 should be tighter than INT4; same vLLM Marlin metric.
    max_diff = compute_max_diff(result.float(), ref)
    assert max_diff < 0.04, f"max_diff={max_diff:.4f}"


def _check_w4a16_mxfp4(inputs):
    """Compare fused_marlin_moe (MXFP4) against PyTorch reference (dequant)."""
    hs, w1_q, w2_q, w1_ref, w2_ref, tw, ti, w1s, w2s = inputs
    result = flaggems_vllm.fused_marlin_moe(
        hidden_states=hs,
        w1=w1_q,
        w2=w2_q,
        bias1=None,
        bias2=None,
        w1_scale=w1s,
        w2_scale=w2s,
        topk_weights=tw,
        topk_ids=ti,
        quant_type_id=QUANT_TYPE_FP4_E2M1,
        group_size=MXFP4_GROUP_SIZE,
    )
    reference = (
        _reference_w8a16_grouped
        if flaggems_vllm.vendor_name == "nvidia"
        else _reference_swiglu_moe
    )
    ref = reference(hs, w1_ref, w2_ref, tw, ti)
    torch.cuda.synchronize()

    max_diff = compute_max_diff(result.float(), ref)
    assert max_diff < 0.04, f"max_diff={max_diff:.4f}"


# -----------------------------------------------------------------------------
# MVP guardrails: features the wrapper rejects must raise NotImplementedError.
# -----------------------------------------------------------------------------


def _minimal_args(device=flaggems_vllm.device, dtype=torch.bfloat16):
    """Smallest valid arg bundle, used to probe rejection paths."""
    M, K, N, E, topk = 4, 128, 256, 4, 2
    return _make_inputs_w4a16_int4(M, E, K, N, topk, dtype, device)


def test_rejects_unsupported_quant_type():
    hs, w1_q, w2_q, _, _, tw, ti, w1s, w2s = _minimal_args()
    with pytest.raises(NotImplementedError, match="quant_type_id"):
        flaggems_vllm.fused_marlin_moe(
            hidden_states=hs,
            w1=w1_q,
            w2=w2_q,
            bias1=None,
            bias2=None,
            w1_scale=w1s,
            w2_scale=w2s,
            topk_weights=tw,
            topk_ids=ti,
            quant_type_id=999,
        )


def test_rejects_act_order():
    hs, w1_q, w2_q, _, _, tw, ti, w1s, w2s = _minimal_args()
    g_idx = torch.zeros(8, dtype=torch.long, device=hs.device)
    with pytest.raises(NotImplementedError, match="act_order"):
        flaggems_vllm.fused_marlin_moe(
            hidden_states=hs,
            w1=w1_q,
            w2=w2_q,
            bias1=None,
            bias2=None,
            w1_scale=w1s,
            w2_scale=w2s,
            topk_weights=tw,
            topk_ids=ti,
            quant_type_id=QUANT_TYPE_UINT4B8,
            g_idx1=g_idx,
        )


def test_rejects_fp8_input_dtype():
    hs, w1_q, w2_q, _, _, tw, ti, w1s, w2s = _minimal_args()
    with pytest.raises(NotImplementedError, match="FP8"):
        flaggems_vllm.fused_marlin_moe(
            hidden_states=hs,
            w1=w1_q,
            w2=w2_q,
            bias1=None,
            bias2=None,
            w1_scale=w1s,
            w2_scale=w2s,
            topk_weights=tw,
            topk_ids=ti,
            quant_type_id=QUANT_TYPE_UINT4B8,
            input_dtype=torch.float8_e4m3fn,
        )


def _check_w8a16_fp8(
    config, dtype, group_size=GROUP_SIZE, apply_router_weight_on_input=False
):
    """Compare W(FP8)A16 against a dequantized PyTorch MoE reference."""
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device
    if flaggems_vllm.vendor_name == "ascend":
        pytest.skip("Ascend does not support FP8 weights")
    hs, w1_q, w2_q, w1_ref, w2_ref, tw, ti, w1s, w2s = _make_inputs_fp8_weight(
        num_tokens,
        num_experts,
        hidden_size,
        intermediate_size,
        topk,
        dtype,
        device,
        group_size,
    )
    result = flaggems_vllm.fused_marlin_moe(
        bias1=None,
        bias2=None,
        quant_type_id=QUANT_TYPE_FP8_E4M3,
        hidden_states=hs,
        w1=w1_q,
        w2=w2_q,
        w1_scale=w1s,
        w2_scale=w2s,
        topk_weights=tw,
        topk_ids=ti,
        group_size=group_size,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    ref = _reference_w8a16_grouped(
        hs, w1_ref, w2_ref, tw, ti, apply_router_weight_on_input
    )
    torch_device_fn.synchronize()
    max_diff = compute_max_diff(result.float(), ref)
    assert max_diff < 0.04, f"max_diff={max_diff:.4f}"


# -----------------------------------------------------------------------------
# T-Head PPU regression tests
# -----------------------------------------------------------------------------


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "thead",
    reason="W8A16 FP8 specialization is only available on T-Head PPU",
)
@pytest.mark.parametrize("num_tokens", [1, 33])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "hidden_size, intermediate_size, group_size",
    [(128, 256, group) for group in (-1, 32, 64, 128)]
    + [(96, 160, group) for group in (-1, 32)],
)
@pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
def test_fused_marlin_moe_w8a16_fp8_ppu(
    num_tokens,
    dtype,
    hidden_size,
    intermediate_size,
    group_size,
    apply_router_weight_on_input,
):
    _check_w8a16_fp8(
        (num_tokens, 4, hidden_size, intermediate_size, 2),
        dtype,
        group_size,
        apply_router_weight_on_input,
    )


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.skipif(not _is_hopper(), reason="Hopper Marlin packed weights")
def test_fused_marlin_moe_packed_bank_reuse(monkeypatch):
    from flaggems_vllm.ops.fused_marlin_moe import w4a16_int4_pack
    from flaggems_vllm.runtime.backend._nvidia.ops.marlin_moe import pack

    # Use two small banks to exercise the same byte eviction boundary as real layers.
    banks = [
        tuple(
            torch.randint(256, (2, 128, 64), dtype=torch.uint8, device="cuda")
            for _ in range(2)
        )
        for _ in range(3)
    ]
    monkeypatch.setattr(pack, "PACK_CACHE", pack.PackCache())
    monkeypatch.setattr(pack, "PACK_CACHE_BYTES", 4 * banks[0][0].nbytes)

    def packed(index):
        return w4a16_int4_pack(*banks[index], block_size_k=128)[0]

    first = packed(0)
    second = packed(1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reused = packed(0)
        copied = reused.clone()
    assert reused is first
    packed(2)
    assert packed(0) is first
    assert packed(1) is not second
    torch.cuda.current_stream().wait_stream(stream)
    gems_assert_equal(copied, to_reference(first))


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(not _is_hopper(), reason="Hopper Marlin FP8")
@pytest.mark.parametrize("tokens", [1, 2])
def test_fused_marlin_moe_fp8_live_scale(tokens):
    hs, w1, w2, r1, r2, tw, ti, s1, s2 = _make_inputs_fp8_weight(
        tokens, 64, 512, 256, 2, torch.bfloat16, flaggems_vllm.device
    )
    # A single inference tensor must prevent caching even if the weights have versions.
    with torch.inference_mode():
        scale = s2.clone()
        args = (hs, w1, w2, None, None, s1, scale, tw, ti, QUANT_TYPE_FP8_E4M3)
        ref = _reference_w8a16_grouped(hs, r1, r2, tw, ti)
        assert (
            compute_max_diff(flaggems_vllm.fused_marlin_moe(*args).float(), ref) < 0.04
        )
        scale.zero_()
        gems_assert_equal(
            flaggems_vllm.fused_marlin_moe(*args), to_reference(torch.zeros_like(hs))
        )


@pytest.mark.skipif(not _is_hopper(), reason="Hopper Marlin packed weights")
@pytest.mark.parametrize(
    "quant, tokens",
    [
        pytest.param(QUANT_TYPE_UINT4B8, 2, marks=pytest.mark.fused_marlin_moe_w4a16),
        pytest.param(QUANT_TYPE_FP4_E2M1, 2, marks=pytest.mark.fused_marlin_moe_w4a16),
        pytest.param(QUANT_TYPE_FP8_E4M3, 2, marks=pytest.mark.fused_marlin_moe_w8a16),
        pytest.param(
            QUANT_TYPE_FP8_E4M3, 512, marks=pytest.mark.fused_marlin_moe_w8a16
        ),
    ],
)
@pytest.mark.parametrize("inference", [False, True])
def test_fused_marlin_moe_hopper_pack_updates(quant, tokens, inference):
    make_inputs = {
        QUANT_TYPE_UINT4B8: _make_inputs_w4a16_int4,
        QUANT_TYPE_FP4_E2M1: _make_inputs_w4a16_mxfp4,
        QUANT_TYPE_FP8_E4M3: _make_inputs_fp8_weight,
    }[quant]
    group = MXFP4_GROUP_SIZE if quant == QUANT_TYPE_FP4_E2M1 else GROUP_SIZE
    with torch.inference_mode(inference):
        hs, w1, w2, r1, r2, tw, ti, s1, s2 = make_inputs(
            tokens, 4, 512, 256, 1, torch.bfloat16, flaggems_vllm.device
        )

        def run():
            return flaggems_vllm.fused_marlin_moe(
                hs, w1, w2, None, None, s1, s2, tw, ti, quant, group_size=group
            )

        reference = _reference_w8a16_grouped(hs, r1, r2, tw, ti)
        assert compute_max_diff(run().float(), reference) < 0.04
        # Changing storage via .data does not advance the original tensor's version.
        zero_code = 0x88 if quant == QUANT_TYPE_UINT4B8 else 0
        replacement = torch.full_like(w2.view(torch.uint8), zero_code).view(w2.dtype)
        original = w2.detach()
        w2.data = replacement
        gems_assert_equal(run(), to_reference(torch.zeros_like(hs)))
        w2.data = original
        assert compute_max_diff(run().float(), reference) < 0.04
        w1.view(torch.uint8).fill_(zero_code)
        gems_assert_equal(run(), to_reference(torch.zeros_like(hs)))


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(not _runs_quantized_moe(), reason=_GATE_REASON)
@pytest.mark.parametrize("precision", [pytest.param("int8", marks=NO_INT8), "fp8"])
@pytest.mark.parametrize(
    "num_tokens",
    [
        1,
        33,
        pytest.param(
            4096,
            marks=pytest.mark.skipif(
                flaggems_vllm.vendor_name != "thead", reason="T-Head bounded dense path"
            ),
        ),
        pytest.param(
            512,
            marks=pytest.mark.skipif(
                flaggems_vllm.vendor_name != "metax", reason="MetaX dense FP8 path"
            ),
        ),
    ],
)
@pytest.mark.parametrize("updated_tensor", ["w1", "w2", "w1_scale", "w2_scale"])
def test_fused_marlin_moe_w8a16_inference_updates(
    precision, num_tokens, updated_tensor
):
    if precision == "fp8" and flaggems_vllm.vendor_name == "ascend":
        pytest.skip("Ascend does not support FP8 weights")
    with torch.inference_mode():
        if precision == "int8":
            args = _make_inputs_w8a16_int8(
                num_tokens, 4, 128, 1024, 2, torch.bfloat16, flaggems_vllm.device
            )
        else:
            args = _make_inputs_fp8_weight(
                num_tokens, 4, 128, 1024, 2, torch.bfloat16, flaggems_vllm.device
            )
        hs, w1, w2, _, _, tw, ti, s1, s2 = args
        kwargs = dict(
            hidden_states=hs,
            w1=w1,
            w2=w2,
            w1_scale=s1,
            w2_scale=s2,
            bias1=None,
            bias2=None,
            topk_weights=tw,
            topk_ids=ti,
            quant_type_id=(
                QUANT_TYPE_UINT8B128 if precision == "int8" else QUANT_TYPE_FP8_E4M3
            ),
        )
        flaggems_vllm.fused_marlin_moe(**kwargs)
        if updated_tensor in ("w1", "w2"):
            kwargs[updated_tensor].view(torch.uint8).fill_(
                128 if precision == "int8" else 0
            )
        else:
            kwargs[updated_tensor].zero_()
        actual = flaggems_vllm.fused_marlin_moe(**kwargs)
        gems_assert_equal(actual, to_reference(torch.zeros_like(hs)))


@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("hygon", "metax", "mthreads"),
    reason="requires a backend that supports shifted output across token batches",
)
@pytest.mark.parametrize("shift", [-1, 0, 1])
@pytest.mark.parametrize(
    "quant",
    [
        pytest.param(QUANT_TYPE_UINT4B8, marks=pytest.mark.fused_marlin_moe_w4a16),
        pytest.param(QUANT_TYPE_FP8_E4M3, marks=pytest.mark.fused_marlin_moe_w8a16),
    ],
)
def test_fused_marlin_moe_chunked_output_overlap(monkeypatch, shift, quant):
    # A three-token batch leaves a one-token tail that a forward write can destroy.
    backend = importlib.import_module(flaggems_vllm.fused_marlin_moe.__module__)
    monkeypatch.setattr(backend, "plan_marlin_token_batch", lambda *args, **kwargs: 3)
    make_inputs = (
        _make_inputs_w4a16_int4
        if quant == QUANT_TYPE_UINT4B8
        else _make_inputs_fp8_weight
    )
    hs, w1, w2, ref1, ref2, tw, ti, s1, s2 = make_inputs(
        7, 4, 256, 256, 2, torch.bfloat16, flaggems_vllm.device
    )
    expected = _reference_swiglu_moe(hs, ref1, ref2, tw, ti)
    storage = hs.new_empty((9, 256))
    inputs = storage[1:8]
    inputs.copy_(hs)
    output = storage[1 + shift : 8 + shift]
    actual = flaggems_vllm.fused_marlin_moe(
        inputs, w1, w2, None, None, s1, s2, tw, ti, quant, output=output
    )
    assert actual is output
    assert compute_max_diff(actual.float(), expected) < 0.04


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="T-Head dense path")
@pytest.mark.parametrize("precision", ["int8", "fp8"])
@pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_fused_marlin_moe_w8a16_workspace_chunks_ppu(
    monkeypatch, precision, apply_router_weight_on_input, inplace
):
    backend = importlib.import_module(flaggems_vllm.fused_marlin_moe.__module__)
    make_inputs = (
        _make_inputs_fp8_weight if precision == "fp8" else _make_inputs_w8a16_int8
    )
    hs, w1, w2, _, _, tw, ti, s1, s2 = make_inputs(
        9001, 4, 128, 256, 2, torch.bfloat16, flaggems_vllm.device
    )
    kwargs = dict(
        hidden_states=hs,
        w1=w1,
        w2=w2,
        w1_scale=s1,
        w2_scale=s2,
        bias1=None,
        bias2=None,
        topk_weights=tw,
        topk_ids=ti,
        quant_type_id=(
            QUANT_TYPE_FP8_E4M3 if precision == "fp8" else QUANT_TYPE_UINT8B128
        ),
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    reference = flaggems_vllm.fused_marlin_moe(**kwargs)
    monkeypatch.setattr(backend, "_PPU_DENSE_MAX_WORKSPACE_BYTES", 13 << 20)
    # Exclude one-time kernel tuning from the steady-state workspace bound.
    flaggems_vllm.fused_marlin_moe(**kwargs)
    torch_device_fn.synchronize()
    initial_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual = flaggems_vllm.fused_marlin_moe(**kwargs, inplace=inplace)
    torch_device_fn.synchronize()
    output_bytes = 0 if inplace else hs.numel() * hs.element_size()
    assert (
        torch.cuda.max_memory_allocated() - initial_bytes <= (13 << 20) + output_bytes
    )
    gems_assert_equal(actual, to_reference(reference))


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="T-Head dense path")
def test_fused_marlin_moe_w8a16_dense_stage_blocks_ppu(monkeypatch):
    kernels = importlib.import_module(
        "flaggems_vllm.runtime.backend._thead.ops.fused_moe"
    )
    hs, w1, w2, _, _, tw, ti, s1, s2 = _make_inputs_w8a16_int8(
        4096, 4, 128, 256, 2, torch.bfloat16, flaggems_vllm.device
    )
    args = (hs, w1, w2, None, None, s1, s2, tw, ti, QUANT_TYPE_UINT8B128)
    reference = flaggems_vllm.fused_marlin_moe(*args)
    get_config = kernels.get_default_config

    def tuned_config(*args, gemm_stage):
        config = get_config(*args, gemm_stage=gemm_stage)
        return dict(config, BLOCK_SIZE_M=32) if gemm_stage == "gemm2" else config

    monkeypatch.setattr(kernels, "get_default_config", tuned_config)
    gems_assert_equal(flaggems_vllm.fused_marlin_moe(*args), to_reference(reference))


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="T-Head dense path")
def test_fused_marlin_moe_w8a16_shifted_chunk_output_ppu(monkeypatch):
    backend = importlib.import_module(flaggems_vllm.fused_marlin_moe.__module__)
    hs, w1, w2, _, _, tw, ti, s1, s2 = _make_inputs_w8a16_int8(
        4096, 4, 128, 256, 2, torch.bfloat16, flaggems_vllm.device
    )
    storage = hs.new_full((hs.size(0) + 1, hs.size(1)), 7)
    monkeypatch.setattr(backend, "_PPU_DENSE_MAX_WORKSPACE_BYTES", 4 << 20)
    with pytest.raises(ValueError, match="partially overlap"):
        flaggems_vllm.fused_marlin_moe(
            storage[:-1],
            w1,
            w2,
            None,
            None,
            s1,
            s2,
            tw,
            ti,
            QUANT_TYPE_UINT8B128,
            output=storage[1:],
        )
    gems_assert_equal(storage, to_reference(torch.full_like(storage, 7)))


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="T-Head scale layouts")
def test_fused_marlin_moe_w8a16_output_in_scale_padding_ppu():
    hs, w1, w2, _, _, tw, ti, s1, s2 = _make_inputs_w8a16_int8(
        1, 4, 256, 128, 2, torch.bfloat16, flaggems_vllm.device
    )
    storage = s1.new_empty((*s1.shape[:2], s1.size(2) + hs.numel()))
    scales = storage[..., : s1.size(2)]
    scales.copy_(s1)
    args = (hs, w1, w2, None, None, scales, s2, tw, ti, QUANT_TYPE_UINT8B128)
    reference = flaggems_vllm.fused_marlin_moe(*args)
    output = storage[0, 0, s1.size(2) :].view_as(hs)
    flaggems_vllm.fused_marlin_moe(*args, output=output)
    gems_assert_equal(output, to_reference(reference))
    # Shift by one element so the output now includes a live scale.
    with pytest.raises(ValueError, match="overlap"):
        flaggems_vllm.fused_marlin_moe(
            *args, output=storage[0, 0, 1 : 1 + hs.numel()].view_as(hs)
        )


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="T-Head FP8 dense")
def test_fused_marlin_moe_fp8_dense_chunks_ppu(monkeypatch):
    backend = importlib.import_module(flaggems_vllm.fused_marlin_moe.__module__)
    from flaggems_vllm.runtime.backend._thead.ops.marlin_moe import dense as dense_mod

    hs, w1, w2, ref1, ref2, tw, ti, s1, s2 = _make_inputs_fp8_weight(
        24000, 128, 4096, 256, 6, torch.bfloat16, flaggems_vllm.device
    )
    args = (hs, w1, w2, None, None, s1, s2, tw, ti, QUANT_TYPE_FP8_E4M3)
    budget = 320 << 20
    # Expert-windowed single bank (128 MiB) + token chunking stay within budget on one stream.
    monkeypatch.setattr(backend, "_PPU_DENSE_MAX_WORKSPACE_BYTES", budget)
    orig_run_dense = dense_mod.run_dense_wna16
    chunk_tokens = []
    expert_chunks = []

    def trace_dense(*dense_args, **dense_kwargs):
        chunk_tokens.append(dense_args[0].size(0))
        expert_chunks.append(
            (dense_kwargs["gate_experts"], dense_kwargs["down_experts"])
        )
        return orig_run_dense(*dense_args, **dense_kwargs)

    monkeypatch.setattr(dense_mod, "run_dense_wna16", trace_dense)
    # Exclude one-time kernel tuning from the steady-state workspace bound.
    flaggems_vllm.fused_marlin_moe(*args)
    torch_device_fn.synchronize()
    chunk_tokens.clear()
    expert_chunks.clear()
    initial_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual = flaggems_vllm.fused_marlin_moe(*args)
    torch_device_fn.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated() - initial_bytes
    assert len(chunk_tokens) >= 2 and sum(chunk_tokens) == 24000
    assert all(ge < 128 for ge, _ in expert_chunks)
    assert peak_bytes <= budget + hs.numel() * hs.element_size()
    reference = _reference_w8a16_grouped(hs, ref1, ref2, tw, ti)
    gems_assert_close(
        actual,
        to_reference(reference.to(hs.dtype)),
        hs.dtype,
        atol=0.02 * reference.abs().max().item(),
        rtol=0,
    )


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="T-Head dense path")
@pytest.mark.parametrize("precision", ["int8", "fp8"])
@pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_fused_marlin_moe_w8a16_projection_tiles_ppu(
    monkeypatch, precision, apply_router_weight_on_input, inplace
):
    make_inputs = (
        _make_inputs_fp8_weight if precision == "fp8" else _make_inputs_w8a16_int8
    )
    hs, w1, w2, _, _, tw, ti, s1, s2 = make_inputs(
        4097, 4, 2176, 384, 2, torch.bfloat16, flaggems_vllm.device
    )
    kwargs = dict(
        hidden_states=hs,
        w1=w1,
        w2=w2,
        w1_scale=s1,
        w2_scale=s2,
        bias1=None,
        bias2=None,
        topk_weights=tw,
        topk_ids=ti,
        quant_type_id=(
            QUANT_TYPE_FP8_E4M3 if precision == "fp8" else QUANT_TYPE_UINT8B128
        ),
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    backend = importlib.import_module(flaggems_vllm.fused_marlin_moe.__module__)
    with monkeypatch.context() as full_projection:
        full_projection.setattr(backend, "_PPU_DENSE_GATE_TILE", w1.shape[1])
        full_projection.setattr(backend, "_PPU_DENSE_DOWN_TILE", w2.shape[1])
        reference = flaggems_vllm.fused_marlin_moe(**kwargs)
    actual = flaggems_vllm.fused_marlin_moe(**kwargs, inplace=inplace)
    gems_assert_equal(actual, to_reference(reference))


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="T-Head dense path")
@pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
def test_fused_marlin_moe_w8a16_dense_large_scale_ppu(
    monkeypatch, apply_router_weight_on_input
):
    original = _make_inputs_fp8_weight

    def scaled_inputs(*args, **kwargs):
        values = list(original(*args, **kwargs))
        values[3].mul_(2.0**20)
        values[7].mul_(2.0**20)
        return tuple(values)

    monkeypatch.setattr(__name__ + "._make_inputs_fp8_weight", scaled_inputs)
    _check_w8a16_fp8(
        (4096, 4, 128, 256, 2),
        torch.bfloat16,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "thead", reason="T-Head FP8 down projection"
)
def test_fused_marlin_moe_fp8_mixed_expert_tiles_ppu():
    hs, w1, w2, ref1, ref2, weights, ids, s1, s2 = _make_inputs_fp8_weight(
        24, 8, 4096, 256, 4, torch.bfloat16, flaggems_vllm.device
    )
    # Experts 0..3 each have a full 16-row tile and a one-row tail; 4..7 have seven rows.
    ids[:] = torch.arange(4, device=hs.device)
    ids[17:] += 4
    actual = flaggems_vllm.fused_marlin_moe(
        hs, w1, w2, None, None, s1, s2, weights, ids, QUANT_TYPE_FP8_E4M3
    )
    reference = _reference_w8a16_grouped(hs, ref1, ref2, weights, ids)
    gems_assert_close(
        actual,
        to_reference(reference.to(hs.dtype)),
        hs.dtype,
        atol=0.02 * reference.abs().max().item(),
        rtol=0,
    )


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("thead", "metax"),
    reason="T-Head and MetaX FP8 graph replay",
)
@pytest.mark.parametrize(
    "config",
    [
        (1, 16, 1024, 128, 6),
        (88, 64, 1024, 128, 4),
        pytest.param(
            (512, 4, 128, 256, 2),
            marks=pytest.mark.skipif(
                flaggems_vllm.vendor_name != "metax", reason="MetaX dense FP8 path"
            ),
            id="metax-dense",
        ),
    ],
)
@pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
@pytest.mark.parametrize(
    "use_inference_mode", [True, False], ids=["inference", "normal"]
)
def test_fused_marlin_moe_w8a16_fp8_graph_scale_updates_ppu(
    config, apply_router_weight_on_input, use_inference_mode
):
    with torch.inference_mode(use_inference_mode):
        args = _make_inputs_fp8_weight(*config, torch.bfloat16, flaggems_vllm.device)
        hs, w1, w2, ref1, ref2, tw, ti, s1, s2 = args

        def call():
            return flaggems_vllm.fused_marlin_moe(
                hs,
                w1,
                w2,
                None,
                None,
                s1,
                s2,
                tw,
                ti,
                QUANT_TYPE_FP8_E4M3,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )

        call()
        torch.cuda.synchronize()
        # The graph runtime keeps mutable RNG state across captures.
        with torch.inference_mode(False):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.inference_mode(use_inference_mode):
                actual = call()
        # Switch from safe scales to scales whose folded exponent overflows.
        s1.mul_(2.0**20)
        ref1.mul_(2.0**20)
        graph.replay()
        reference = _reference_w8a16_grouped(
            hs, ref1, ref2, tw, ti, apply_router_weight_on_input
        )
        torch.cuda.synchronize()
        assert compute_max_diff(actual.float(), reference) < 0.04
        s1.zero_()
        graph.replay()
        torch.cuda.synchronize()
        gems_assert_equal(actual, to_reference(torch.zeros_like(hs)))


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.skipif(
    not _is_hopper() and flaggems_vllm.vendor_name not in ("thead", "hygon"),
    reason="Hopper, T-Head or Hygon W4A16 scale updates",
)
@pytest.mark.parametrize(
    "precision",
    [
        "mxfp4",
        pytest.param(
            "int4",
            marks=pytest.mark.skipif(
                not _is_hopper() and flaggems_vllm.vendor_name != "hygon",
                reason="Hopper or Hygon INT4 scale updates",
            ),
        ),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 33])
@pytest.mark.parametrize("updated_tensor", ["w1_scale", "w2_scale"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("capture", [False, True], ids=["inference", "graph"])
def test_fused_marlin_moe_w4a16_scale_updates(
    precision, num_tokens, updated_tensor, dtype, capture
):
    if precision == "mxfp4":
        make_inputs = _make_inputs_w4a16_mxfp4
        quant_type, group_size = QUANT_TYPE_FP4_E2M1, MXFP4_GROUP_SIZE
    else:
        make_inputs = _make_inputs_w4a16_int4
        quant_type, group_size = QUANT_TYPE_UINT4B8, GROUP_SIZE
    with torch.inference_mode(not capture):
        hs, w1, w2, ref1, ref2, tw, ti, s1, s2 = make_inputs(
            num_tokens, 4, 128, 256, 2, dtype, flaggems_vllm.device
        )
        kwargs = dict(
            hidden_states=hs,
            w1=w1,
            w2=w2,
            bias1=None,
            bias2=None,
            w1_scale=s1,
            w2_scale=s2,
            topk_weights=tw,
            topk_ids=ti,
            quant_type_id=quant_type,
            group_size=group_size,
        )
        scale = kwargs[updated_tensor]
        version = None
        if capture:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            # Warm the same stream so a stream-keyed cache can be hit in capture.
            with torch.cuda.stream(stream):
                flaggems_vllm.fused_marlin_moe(**kwargs)
            stream.synchronize()
            if flaggems_vllm.vendor_name == "thead":
                backend = importlib.import_module(
                    "flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe"
                )
                version = scale._version
                cached = backend._SCALE_CACHE.get(scale)
                assert cached is not None and cached[0] == version
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = flaggems_vllm.fused_marlin_moe(**kwargs)
        else:
            flaggems_vllm.fused_marlin_moe(**kwargs)
        if precision == "mxfp4":
            scale.view(torch.uint8).add_(1)
        else:
            scale.mul_(2)
        if updated_tensor == "w1_scale":
            ref1 = ref1 * 2
        else:
            ref2 = ref2 * 2
        if capture:
            if version is not None:
                assert scale._version > version
            graph.replay()
        else:
            actual = flaggems_vllm.fused_marlin_moe(**kwargs)
        reference = _reference_swiglu_moe(hs, ref1, ref2, tw, ti)
        gems_assert_close(
            actual, to_reference(reference.to(dtype)), dtype, reduce_dim=128
        )


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="T-Head MXFP4")
@pytest.mark.parametrize("hidden_size, intermediate_size", [(96, 128), (128, 160)])
def test_fused_marlin_moe_mxfp4_alignment_ppu(hidden_size, intermediate_size):
    hs, w1, w2, _, _, tw, ti, s1, s2 = _make_inputs_w4a16_mxfp4(
        1, 2, hidden_size, intermediate_size, 1, torch.bfloat16, flaggems_vllm.device
    )
    with pytest.raises(ValueError, match="multiples of 128"):
        flaggems_vllm.fused_marlin_moe(
            hs,
            w1,
            w2,
            None,
            None,
            s1,
            s2,
            tw,
            ti,
            QUANT_TYPE_FP4_E2M1,
            group_size=MXFP4_GROUP_SIZE,
        )


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("thead", "metax", "hygon"),
    reason="T-Head, MetaX, or Hygon E4M3 byte decoding",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 33])
@pytest.mark.parametrize("num_experts", [1, 16])
def test_fused_marlin_moe_w8a16_fp8_finite_codes_ppu(dtype, num_tokens, num_experts):
    hs, w1, w2, _, _, tw, ti, s1, s2 = _make_inputs_fp8_weight(
        num_tokens, num_experts, 128, 128, 1, dtype, flaggems_vllm.device
    )
    codes = torch.arange(256, device=hs.device, dtype=torch.int32).to(torch.uint8)
    codes = torch.where((codes & 127) == 127, codes - 1, codes)
    w1.view(torch.uint8).copy_(codes.view(1, 256, 1).expand_as(w1))
    # Identity down weights keep each finite code's result separate.
    w2.view(torch.uint8).copy_(
        (torch.eye(128, device=hs.device, dtype=torch.uint8) * 0x38).unsqueeze(0)
    )
    hs.fill_(0.1)
    s1.fill_(0.01)
    s2.fill_(1.0)
    w1_ref = (w1.float() * s1.expand_as(w1)).to(dtype)
    w2_ref = (w2.float() * s2.expand_as(w2)).to(dtype)
    actual = flaggems_vllm.fused_marlin_moe(
        hs, w1, w2, None, None, s1, s2, tw, ti, QUANT_TYPE_FP8_E4M3
    )
    reference = _reference_swiglu_moe(hs, w1_ref, w2_ref, tw, ti)
    gems_assert_close(actual, to_reference(reference.to(dtype)), dtype, reduce_dim=128)


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("thead", "metax", "hygon"),
    reason="T-Head, MetaX, or Hygon E4M3 byte decoding",
)
@pytest.mark.parametrize(
    "num_tokens,num_experts",
    [
        (1, 2),
        (33, 2),
        (1, 16),
        (4, 16),
        pytest.param(
            512,
            2,
            marks=pytest.mark.skipif(
                flaggems_vllm.vendor_name != "metax", reason="MetaX dense FP8 path"
            ),
            id="metax-dense",
        ),
    ],
)
@pytest.mark.parametrize(
    "hidden_size,intermediate_size,group_size",
    [
        pytest.param(
            96,
            160,
            -1,
            marks=pytest.mark.skipif(
                flaggems_vllm.vendor_name not in ("thead", "hygon"),
                reason="T-Head or Hygon per-channel shape",
            ),
            id="per-channel",
        ),
        pytest.param(
            128,
            128,
            128,
            marks=pytest.mark.skipif(
                flaggems_vllm.vendor_name != "metax", reason="MetaX group-128 shape"
            ),
            id="metax-group128",
        ),
    ],
)
@pytest.mark.parametrize(
    "scale_dtype",
    [
        torch.float32,
        torch.bfloat16,
        pytest.param(
            torch.float16,
            marks=pytest.mark.skipif(
                flaggems_vllm.vendor_name == "metax",
                reason="MetaX FP8 scales must match activation dtype or FP32",
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "special",
    [
        "weight_nan",
        "weight_neg_nan",
        "scale_inf",
        "scale_nan",
        "scale_nan_payload",
        "scale_large",
    ],
)
def test_fused_marlin_moe_w8a16_fp8_special_values_ppu(
    num_tokens,
    num_experts,
    hidden_size,
    intermediate_size,
    group_size,
    scale_dtype,
    special,
):
    hs, w1, w2, _, _, tw, ti, s1, s2 = _make_inputs_fp8_weight(
        num_tokens,
        num_experts,
        hidden_size,
        intermediate_size,
        2,
        torch.bfloat16,
        flaggems_vllm.device,
        group_size,
    )
    # Positive subnormal codes isolate scale overflow from cancellation error.
    w1.view(torch.uint8).fill_(1)
    w2.view(torch.uint8).fill_(1)
    hs.fill_(1e-15)
    s1 = s1.to(scale_dtype)
    s2 = s2.to(scale_dtype)
    if special in ("weight_nan", "weight_neg_nan"):
        w1.view(torch.uint8)[0, 0, 0] = 127 if special == "weight_nan" else 255
    elif special == "scale_nan_payload":
        if scale_dtype == torch.float32:
            s1.view(torch.int32).fill_(0x7FFFFFFF)
        else:
            s1.view(torch.int16).fill_(0x7FFF)
    else:
        s1.fill_(
            {
                "scale_inf": float("inf"),
                "scale_nan": float("nan"),
                "scale_large": min(1e20, torch.finfo(scale_dtype).max),
            }[special]
        )
    w1_ref = (w1.float() * s1.expand(w1.shape)).to(hs.dtype)
    w2_ref = (w2.float() * s2.expand(w2.shape)).to(hs.dtype)
    actual = flaggems_vllm.fused_marlin_moe(
        hidden_states=hs,
        w1=w1,
        w2=w2,
        w1_scale=s1,
        w2_scale=s2,
        bias1=None,
        bias2=None,
        topk_weights=tw,
        topk_ids=ti,
        quant_type_id=QUANT_TYPE_FP8_E4M3,
        group_size=group_size,
    )
    reference = _reference_swiglu_moe(hs, w1_ref, w2_ref, tw, ti)
    gems_assert_close(
        actual,
        to_reference(reference.to(hs.dtype)),
        hs.dtype,
        equal_nan=True,
        reduce_dim=128,
    )


# -----------------------------------------------------------------------------
# MetaX C550 regression tests
# -----------------------------------------------------------------------------


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax", reason="MetaX FP16 E4M3 NaN decoding"
)
@pytest.mark.parametrize("num_tokens", [1, 16, 512])
@pytest.mark.parametrize("nan_code", [0x7F, 0xFF])
def test_fused_marlin_moe_w8a16_fp8_fp16_nan_metax(num_tokens, nan_code):
    hs, w1, w2, _, _, tw, ti, s1, s2 = _make_inputs_fp8_weight(
        num_tokens, 2, 128, 128, 2, torch.float16, flaggems_vllm.device, 128
    )
    w1.view(torch.uint8).fill_(0x30)
    w2.view(torch.uint8).fill_(0x30)
    w1.view(torch.uint8)[0, 0, 0] = nan_code
    hs.fill_(0.5)
    s1.fill_(0.01)
    s2.fill_(0.01)
    w1_ref = (w1.float() * s1.expand(w1.shape)).to(hs.dtype)
    w2_ref = (w2.float() * s2.expand(w2.shape)).to(hs.dtype)
    actual = flaggems_vllm.fused_marlin_moe(
        hs, w1, w2, None, None, s1, s2, tw, ti, QUANT_TYPE_FP8_E4M3
    )
    reference = _reference_w8a16_grouped(hs, w1_ref, w2_ref, tw, ti)
    gems_assert_close(
        actual,
        to_reference(reference.to(hs.dtype)),
        hs.dtype,
        equal_nan=True,
        reduce_dim=128,
    )


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax",
    reason="MetaX N_TILES>1 Stage 2 FP8 NaN fixup coverage",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("intermediate_size", [256, 384])
@pytest.mark.parametrize("nan_code", [0x7F, 0xFF])
def test_fused_marlin_moe_w8a16_fp8_w2_ntiles_nan_metax(
    dtype, intermediate_size, nan_code
):
    # M=32, E=8, topk=2 -> 8 routes/expert (SPARSE_TIER); H=512 -> N_TILES=8.
    hs, w1, w2, _, _, tw, ti, s1, s2 = _make_inputs_fp8_weight(
        32, 8, 512, intermediate_size, 2, dtype, flaggems_vllm.device, 128
    )
    w1.view(torch.uint8).fill_(0x30)
    w2.view(torch.uint8).fill_(0x30)
    hs.fill_(0.5)
    s1.fill_(0.01)
    s2.fill_(0.01)
    w2_nan = w2.clone()
    w2_nan.view(torch.uint8)[0, 5, 3] = nan_code
    w1_ref = (w1.float() * s1.repeat_interleave(128, dim=-1)).to(dtype)
    w2_ref = (w2_nan.float() * s2.repeat_interleave(128, dim=-1)).to(dtype)
    actual = flaggems_vllm.fused_marlin_moe(
        hs, w1, w2_nan, None, None, s1, s2, tw, ti, QUANT_TYPE_FP8_E4M3
    )
    reference = _reference_w8a16_grouped(hs, w1_ref, w2_ref, tw, ti)
    assert torch.isnan(actual).any()
    gems_assert_close(
        actual,
        to_reference(reference.to(dtype)),
        dtype,
        equal_nan=True,
        reduce_dim=intermediate_size,
    )
    # Clean call after NaN fixup must not leak NaN via a stale flag.
    clean = flaggems_vllm.fused_marlin_moe(
        hs, w1, w2, None, None, s1, s2, tw, ti, QUANT_TYPE_FP8_E4M3
    )
    assert not torch.isnan(clean).any()


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax", reason="MetaX bounded dense workspace"
)
@pytest.mark.parametrize("inplace", [False, True])
def test_fused_marlin_moe_w8a16_dense_workspace_metax(monkeypatch, inplace):
    backend = importlib.import_module(flaggems_vllm.fused_marlin_moe.__module__)
    hs, w1, w2, _, _, tw, ti, s1, s2 = _make_inputs_fp8_weight(
        512, 4, 256, 256, 2, torch.bfloat16, flaggems_vllm.device
    )
    kwargs = dict(
        hidden_states=hs,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=s1,
        w2_scale=s2,
        topk_weights=tw,
        topk_ids=ti,
        quant_type_id=QUANT_TYPE_FP8_E4M3,
    )
    reference = flaggems_vllm.fused_marlin_moe(**kwargs)
    # Force multi-chunk expert w1 dequant (2 expert chunks) and multi-tile down routing.
    monkeypatch.setattr(backend, "FP8_DENSE_MAX_WORKSPACE_BYTES", 2 << 20)
    monkeypatch.setattr(backend, "DOWN_ROUTE_MAX_BYTES", 256 << 10)
    flaggems_vllm.fused_marlin_moe(**kwargs)
    hs_in = hs.clone() if inplace else hs
    torch_device_fn.synchronize()
    initial_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual = flaggems_vllm.fused_marlin_moe(
        **dict(kwargs, hidden_states=hs_in), inplace=inplace
    )
    torch_device_fn.synchronize()
    output_bytes = 0 if inplace else hs.numel() * hs.element_size()
    assert torch.cuda.max_memory_allocated() - initial_bytes <= (2 << 20) + output_bytes
    gems_assert_equal(actual, to_reference(reference))
    del actual
    if inplace:
        del hs_in
    torch_device_fn.synchronize()
    expected_after = initial_bytes - (hs.numel() * hs.element_size() if inplace else 0)
    assert torch.cuda.memory_allocated() == expected_after


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax", reason="MetaX 4-byte weight alignment check"
)
@pytest.mark.parametrize("quant", [QUANT_TYPE_FP8_E4M3, QUANT_TYPE_UINT4B8])
@pytest.mark.parametrize("num_tokens", [1, 16])
def test_fused_marlin_moe_alignment_metax(quant, num_tokens):
    make_inputs = (
        _make_inputs_fp8_weight
        if quant == QUANT_TYPE_FP8_E4M3
        else _make_inputs_w4a16_int4
    )
    hs, w1, w2, _, _, tw, ti, s1, s2 = make_inputs(
        num_tokens, 4, 128, 256, 2, torch.bfloat16, flaggems_vllm.device
    )
    raw = torch.empty(w1.numel() + 1, device=w1.device, dtype=torch.uint8)
    raw[1:].copy_(w1.view(torch.uint8).reshape(-1))
    w1_unaligned = raw[1:].view(w1.dtype).reshape(w1.shape)
    with pytest.raises(ValueError, match="4-byte aligned"):
        flaggems_vllm.fused_marlin_moe(
            hs, w1_unaligned, w2, None, None, s1, s2, tw, ti, quant
        )


# -----------------------------------------------------------------------------
# Hygon BW regression tests
# -----------------------------------------------------------------------------


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="Hygon output alias checks"
)
@pytest.mark.parametrize(
    "input_name",
    [
        "w1",
        "w2",
        "w1_scale",
        "w2_scale",
        "topk_weights",
        "topk_ids",
        "w1_strided",
        "w2_strided",
    ],
)
@pytest.mark.parametrize(
    "placement", ["before", "after", "overlap_begin", "overlap_end"]
)
def test_fused_marlin_moe_hygon_output_overlap(input_name, placement):
    hs, w1, w2, ref1, ref2, tw, ti, s1, s2 = _minimal_args()
    kwargs = dict(
        hidden_states=hs,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=s1,
        w2_scale=s2,
        topk_weights=tw,
        topk_ids=ti,
        quant_type_id=QUANT_TYPE_UINT4B8,
    )
    strided = input_name.endswith("_strided")
    name = input_name[:-8] if strided else input_name
    original = kwargs[name]
    strides = tuple(stride * (2 if strided else 1) for stride in original.stride())
    span = (
        1 + sum((size - 1) * stride for size, stride in zip(original.shape, strides))
    ) * original.element_size()
    output_bytes = hs.numel() * hs.element_size()
    shared = torch.empty(
        span + output_bytes + hs.element_size(), device=hs.device, dtype=torch.uint8
    )
    input_start = output_bytes if placement == "before" else 0
    output_start = {
        "before": 0,
        "after": span + hs.element_size() - 1,
        "overlap_begin": 0,
        "overlap_end": span - hs.element_size(),
    }[placement]
    # Keep the output aligned when a uint8 weight view has an odd byte span.
    output_start -= output_start % hs.element_size()
    view = (
        shared[input_start : input_start + span]
        .view(original.dtype)
        .as_strided(original.shape, strides)
    )
    view.copy_(original)
    kwargs[name] = view
    kwargs["output"] = (
        shared[output_start : output_start + output_bytes].view(hs.dtype).view_as(hs)
    )
    if placement.startswith("overlap"):
        with pytest.raises(ValueError, match="Output must not alias"):
            flaggems_vllm.fused_marlin_moe(**kwargs)
    else:
        result = flaggems_vllm.fused_marlin_moe(**kwargs)
        assert result is kwargs["output"]
        reference = _reference_swiglu_moe(hs, ref1, ref2, tw, ti)
        assert compute_max_diff(result.float(), reference.float()) < 0.04


# -----------------------------------------------------------------------------
# Kanban operator entries. QA selects tests by operator mark, so every weight
# precision of one kanban operator is a parametrize entry under that mark. Each
# precision keeps the platform skips it had as a standalone test.
# -----------------------------------------------------------------------------
_DTYPES = [torch.bfloat16, torch.float16]

NO_MXFP4 = pytest.mark.skipif(
    flaggems_vllm.vendor_name in ("metax", "mthreads"),
    reason="MetaX and MThreads backends do not implement MXFP4 W4A16",
)


def _cases(
    precision, configs, with_router_weight_on_input=False, marks=(), id_prefix=""
):
    cases = []
    flags = [False, True] if with_router_weight_on_input else [None]
    for flag in flags:
        for di, dtype in enumerate(_DTYPES):
            for ci, config in enumerate(configs):
                parts = [precision]
                if flag is not None:
                    parts.append(str(flag))
                parts += [f"dtype{di}", f"config{ci}"]
                cases.append(
                    pytest.param(
                        precision,
                        config,
                        dtype,
                        flag,
                        marks=marks,
                        id=id_prefix + "-".join(parts),
                    )
                )
    return cases


_W4A16_CASES = _cases("int4", FULL_CONFIGS, with_router_weight_on_input=True) + _cases(
    "mxfp4", FULL_CONFIGS, marks=NO_MXFP4
)
if flaggems_vllm.vendor_name == "nvidia":
    # Keep both router-weight modes next to the cases using the same bank.
    _W4A16_CASES.sort(
        key=lambda case: (case.values[0], str(case.values[2]), case.values[1][1:4])
    )

_W4A16_CASES += _cases(
    "int4",
    [(32, 8, 128, 256, 2), (2, 8, 128, 256, 2)],
    with_router_weight_on_input=True,
    marks=pytest.mark.skipif(
        flaggems_vllm.vendor_name != "thead",
        reason="T-Head grouped/reduce-direct coverage",
    ),
    id_prefix="ppu-",
)
_W4A16_CASES += _cases(
    "mxfp4",
    [(1, 4, 96, 160, 2), (33, 4, 96, 160, 2)],
    marks=pytest.mark.skipif(
        flaggems_vllm.vendor_name != "hygon", reason="Hygon MXFP4 group-32 tails"
    ),
    id_prefix="hygon-tail-",
)

_W8A16_CASES = _cases("fp8", W8A16_CONFIGS) + _cases(
    "int8",
    W8A16_CONFIGS,
    marks=NO_INT8,
)

_W8A16_CASES += [
    pytest.param(
        precision,
        (4096, 4, 128, 256, 2),
        torch.bfloat16,
        None,
        marks=pytest.mark.skipif(
            flaggems_vllm.vendor_name != "thead", reason="T-Head bounded dense path"
        ),
        id="ppu-dense-" + precision,
    )
    for precision in ("int8", "fp8")
]


_W8A16_CASES += [
    pytest.param(
        "fp8",
        (tokens, 16, 1024, 128, 6),
        torch.bfloat16,
        None,
        marks=pytest.mark.skipif(
            flaggems_vllm.vendor_name != "thead", reason="T-Head split GEMV"
        ),
        id=f"ppu-split-gemv-{tokens}",
    )
    for tokens in (1, 2, 4, 16, 24)
]


_W8A16_CASES += _cases(
    "int8",
    [
        (1, 8, 1024, 1024, 2),  # wide column tiles on both small-route projections
        (1, 8, 4096, 256, 2),  # split the first projection across K
        (67, 129, 4096, 256, 2),  # stable routing with empty experts
        (513, 8, 256, 512, 2),  # dense experts with a partial final tile
        (33, 8, 384, 256, 2),  # odd number of K128 groups
    ],
    marks=pytest.mark.skipif(
        flaggems_vllm.vendor_name != "ascend",
        reason="Ascend group128 projection coverage",
    ),
    id_prefix="ascend-",
)


def _nvidia_w4_projection(experts, out_dim, in_dim, precision, dtype, device):
    """Sample the stored W4 representation and independently decode its BF16/FP16 oracle."""
    packed = torch.randint(
        256, (experts, out_dim, in_dim // 2), device=device, dtype=torch.uint8
    )
    mxfp4 = precision == "mxfp4"
    group_size = MXFP4_GROUP_SIZE if mxfp4 else GROUP_SIZE
    exponents = torch.randint(
        121,
        124,
        (experts, out_dim, in_dim // group_size),
        device=device,
        dtype=torch.uint8,
    )
    scale_values = torch.exp2(exponents.float() - 127).to(dtype)
    scales = exponents.view(_MXFP4_SCALE_DTYPE) if mxfp4 else scale_values
    levels = (_E2M1_POS + [-v for v in _E2M1_POS]) if mxfp4 else range(-8, 8)
    levels = torch.tensor(list(levels), device=device, dtype=dtype)
    byte = torch.arange(256, device=device)
    pairs = torch.stack((levels[byte & 15], levels[byte >> 4]), dim=1)
    ref = torch.empty((experts, out_dim, in_dim), device=device, dtype=dtype)
    # An int64 lookup index for an entire production-sized bank exceeds H800 memory.
    for e in range(experts):
        decoded = pairs[packed[e].long()].view(out_dim, -1, group_size)
        ref[e].copy_((decoded * scale_values[e, :, :, None]).view(out_dim, in_dim))
    return packed, ref, scales


@pytest.fixture(scope="module")
def w4_test_weights():
    """Reuse immutable weight banks across token counts for the H800 shape sweep."""
    return {}


@pytest.fixture(scope="module")
def w4_mxfp4_test_config():
    """Pin NVIDIA MXFP4 accuracy tests to one existing candidate without tuning-DB writes."""
    if flaggems_vllm.vendor_name != "nvidia":
        yield
        return
    from flaggems_vllm import runtime

    moe_mod = importlib.import_module("flaggems_vllm.ops.fused_marlin_moe")
    saved = []
    for kernel in (
        moe_mod._w4a16_mxfp4_moe_gemm_kernel,
        moe_mod._w4a16_mxfp4_moe_gemm_silu_kernel,
    ):
        tuner = kernel
        while not hasattr(tuner, "configs"):
            tuner = tuner.fn
        if hasattr(tuner, "apply_flagtune"):
            tuner.apply_flagtune()
        if getattr(tuner, "_flagtune_mode", runtime.TuningMode.DEFAULT) is not (
            runtime.TuningMode.DEFAULT
        ):
            continue
        preferred = next(
            (
                cand
                for cand in tuner.configs
                if cand.kwargs.get("BLOCK_SIZE_N") == 64 and cand.num_warps == 4
            ),
            tuner.configs[0],
        )
        saved.append((kernel, tuner, tuner.configs))
        # Length-1 configs skip SQLite cache reads/writes inside LibTuner.run.
        tuner.configs = [preferred]
        for cache in kernel.kernel_cache:
            cache.clear()
    try:
        yield
    finally:
        for kernel, tuner, orig_configs in saved:
            tuner.configs = orig_configs
            for cache in kernel.kernel_cache:
                cache.clear()


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.skipif(not _runs_quantized_moe(), reason=_GATE_REASON)
@pytest.mark.parametrize(
    "precision, config, dtype, apply_router_weight_on_input", _W4A16_CASES
)
def test_fused_marlin_moe_w4a16(
    precision,
    config,
    dtype,
    apply_router_weight_on_input,
    w4_test_weights,
    w4_mxfp4_test_config,
):
    if flaggems_vllm.vendor_name == "ascend":
        if precision == "mxfp4":
            pytest.skip("Ascend does not support MXFP4 weights")
        if dtype != torch.bfloat16 or apply_router_weight_on_input:
            pytest.skip("Ascend W4A16 accuracy is BF16 with output-side router weights")
    make_inputs = (
        _make_inputs_w4a16_int4 if precision == "int4" else _make_inputs_w4a16_mxfp4
    )
    device = flaggems_vllm.device
    if flaggems_vllm.vendor_name == "nvidia" and config[2] >= 4096:
        tokens, experts, hidden, intermediate, topk = config
        key = (
            precision,
            experts,
            hidden,
            intermediate,
            dtype,
            torch.cuda.current_device(),
        )
        if key not in w4_test_weights:
            w4_test_weights.clear()
            torch.manual_seed(0)
            w1, r1, s1 = _nvidia_w4_projection(
                experts, intermediate * 2, hidden, precision, dtype, device
            )
            w2, r2, s2 = _nvidia_w4_projection(
                experts, hidden, intermediate, precision, dtype, device
            )
            w4_test_weights[key] = w1, w2, r1, r2, s1, s2
        w1, w2, r1, r2, s1, s2 = w4_test_weights[key]
        torch.manual_seed(tokens)
        hs = torch.randn(tokens, hidden, device=device, dtype=dtype).div_(10)
        logits = torch.randn(tokens, experts, device=device, dtype=torch.float32)
        tw, ti = torch.softmax(logits, dim=-1).topk(topk)
        tw = (tw / tw.sum(-1, keepdim=True)).to(dtype)
        inputs = hs, w1, w2, r1, r2, tw, ti, s1, s2
    else:
        inputs = make_inputs(*config, dtype, device)
    if precision == "int4":
        _check_w4a16_int4(inputs, apply_router_weight_on_input)
    else:
        _check_w4a16_mxfp4(inputs)


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(not _runs_quantized_moe(), reason=_GATE_REASON)
@pytest.mark.parametrize("precision, config, dtype, _unused", _W8A16_CASES)
def test_fused_marlin_moe_w8a16(precision, config, dtype, _unused):
    """fused_marlin_moe W8A16: FP8 and INT8 weights."""
    if precision == "fp8":
        _check_w8a16_fp8(config, dtype)
    else:
        _check_w8a16_int8(config, dtype)


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend split-K projection"
)
@pytest.mark.parametrize(
    ("tokens", "experts", "k", "n", "topk", "expected"),
    [
        (1, 1, 4096, 256, 1, 4096),
        (1, 1, 4096, 1024, 1, 4096),
        (4608, 32, 1024, 1024, 2, 131072),
    ],
    ids=["split_k", "wide_interval", "dense_experts"],
)
def test_fused_marlin_moe_bf16_split_range(tokens, experts, k, n, topk, expected):
    device = flaggems_vllm.device
    x = torch.ones((tokens, k), dtype=torch.bfloat16, device=device)
    w1 = torch.full((experts, 2 * n, k), 129, dtype=torch.uint8, device=device)
    w2 = torch.full((experts, k, n), 129, dtype=torch.uint8, device=device)
    s1 = torch.full(
        (experts, 2 * n, k // 128), 1 / (32 * k), dtype=x.dtype, device=device
    )
    s1[:, :n] = 131072 / k
    s2 = torch.full(
        (experts, k, n // 128), expected / (4096 * n), dtype=x.dtype, device=device
    )
    rows = torch.arange(tokens, dtype=torch.int32, device=device)
    ids = torch.stack([(rows + slot) % min(experts, 7) for slot in range(topk)], dim=1)
    probs = torch.full((tokens, topk), 1 / topk, dtype=torch.float32, device=device)
    actual = flaggems_vllm.fused_marlin_moe(
        x, w1, w2, None, None, s1, s2, probs, ids, QUANT_TYPE_UINT8B128
    )
    # The gate is 131072 and the up projection is 1/32. The dense case also
    # exceeds the FP16 range in the down projection and leaves most experts empty.
    gems_assert_equal(actual, to_reference(torch.full_like(x, expected)))


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend FP16 INT8 projections"
)
@pytest.mark.parametrize(("tokens", "n"), [(1, 1024), (513, 1024), (1025, 8192)])
def test_fused_marlin_moe_w8a16_projection_cancellation(tokens, n):
    device = flaggems_vllm.device
    k = 1024
    experts = 4
    x = torch.full((tokens, k), 2, device=device, dtype=torch.float16)
    # Opposite K halves exceed FP16 range separately. Their sums are 10 and
    # 4, so SwiGLU rounds to 40 at the FP16 activation boundary.
    w1 = torch.full((experts, 2 * n, k), 28, device=device, dtype=torch.uint8)
    w1[:, :, : k // 2] = 228
    w1[:, :n, -1] = 33
    w1[:, n:, -1] = 30
    w2 = torch.full((experts, k, n), 64, device=device, dtype=torch.uint8)
    w2[:, :, : n // 2] = 192
    for expert in range(experts):
        w2[expert, :, -1] = 65 + expert
    s1 = torch.ones((experts, 2 * n, k // 128), device=device, dtype=x.dtype)
    s2 = torch.ones((experts, k, n // 128), device=device, dtype=x.dtype)
    ids = torch.tensor([[1, 0, 1]], device=device, dtype=torch.int64).repeat(tokens, 1)
    weights = torch.tensor(
        [[0.25, 0.5, 0.25]], device=device, dtype=torch.float32
    ).repeat(tokens, 1)
    if tokens > 1:
        # A seven-row tail, repeated routes, and an empty fourth expert.
        ids[:7, 2] = 2
    actual = flaggems_vllm.fused_marlin_moe(
        x, w1, w2, None, None, s1, s2, weights, ids, QUANT_TYPE_UINT8B128
    )
    expected = (
        (40 * ((ids + 1) * weights).sum(dim=1, keepdim=True))
        .to(x.dtype)
        .expand_as(actual)
    )
    gems_assert_equal(actual, to_reference(expected))


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend streaming weight reads"
)
@pytest.mark.parametrize("tokens", [1, 33])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_marlin_moe_w8a16_streaming_weight_updates(tokens, dtype):
    hs, w1, w2, _, _, probs, ids, s1, s2 = _make_inputs_w8a16_int8(
        tokens, 4, 1024, 1024, 2, dtype, flaggems_vllm.device
    )
    args = hs, w1, w2, None, None, s1, s2, probs, ids, QUANT_TYPE_UINT8B128
    flaggems_vllm.fused_marlin_moe(*args)
    # An in-place update must be visible through the read alias after repacking.
    w2[..., 512:].fill_(128)
    actual = flaggems_vllm.fused_marlin_moe(*args)
    expected = _reference_w8a16_grouped(hs, w1, w2, probs, ids, group128=(8, (s1, s2)))
    error = compute_max_diff(actual.float(), expected)
    gems_assert_close(
        error, to_reference(torch.zeros_like(error)), torch.float32, atol=0.04
    )


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend rectangular expert panels"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_marlin_moe_w8a16_rectangular_panels(dtype):
    hs, w1, w2, _, _, probs, ids, s1, s2 = _make_inputs_w8a16_int8(
        256, 8, 3072, 1024, 4, dtype, flaggems_vllm.device
    )
    # Exercise short and multi-panel experts plus the final 32 columns of the
    # 2048-column gate/up matrix. One expert has no routes.
    ids = (
        torch.arange(ids.numel(), device=ids.device, dtype=torch.int64).reshape_as(ids)
        % 8
    )
    ids[ids == 7] = 0
    ids[:160] = torch.where(ids[:160] == 1, 0, ids[:160])
    actual = flaggems_vllm.fused_marlin_moe(
        hs, w1, w2, None, None, s1, s2, probs, ids, QUANT_TYPE_UINT8B128
    )
    expected = _reference_w8a16_grouped(hs, w1, w2, probs, ids, group128=(8, (s1, s2)))
    error = compute_max_diff(actual.float(), expected)
    gems_assert_close(
        error, to_reference(torch.zeros_like(error)), torch.float32, atol=0.04
    )


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend workspace bound"
)
@pytest.mark.parametrize(("hidden_size", "workspace_mib"), [(1024, 24), (2048, 40)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_marlin_moe_w8a16_segmented_experts(
    monkeypatch, hidden_size, workspace_mib, dtype
):
    # The hot expert spans several workspace segments. Other experts can be empty.
    backend = importlib.import_module(flaggems_vllm.fused_marlin_moe.__module__)
    # With the wider output, the down projection needs several column strips.
    monkeypatch.setattr(backend, "GROUPED_WORKSPACE_BYTES", workspace_mib << 20)
    hs, w1, w2, _, _, probs, ids, s1, s2 = _make_inputs_w8a16_int8(
        1057, 32, hidden_size, 1024, 4, dtype, flaggems_vllm.device
    )
    ids = ids.to(torch.int64) % 16
    ids[:, 0] = 0
    actual = flaggems_vllm.fused_marlin_moe(
        hs, w1, w2, None, None, s1, s2, probs, ids, QUANT_TYPE_UINT8B128
    )
    expected = _reference_w8a16_grouped(hs, w1, w2, probs, ids, group128=(8, (s1, s2)))
    error = compute_max_diff(actual.float(), expected)
    gems_assert_close(
        error, to_reference(torch.zeros_like(error)), torch.float32, atol=0.04
    )


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend true W8A16")
@pytest.mark.parametrize("outlier", ["input", "swiglu"])
def test_fused_marlin_moe_bf16_activation_range_ascend(outlier):
    # A 512:1 channel ratio is exact in BF16. Dynamic INT8 activation quantization
    # within a 128-channel group would round the selected unit lane to zero.
    device = flaggems_vllm.device
    k = n = 1024
    x = torch.zeros((1, k), dtype=torch.bfloat16, device=device)
    x[:, 1] = 1
    w1 = torch.full((1, 2 * n, k), 128, dtype=torch.uint8, device=device)
    w1[:, :n, 1] = 160
    w1[:, n:, 1] = 129
    w2 = torch.full((1, k, n), 128, dtype=torch.uint8, device=device)
    w2[:, :, 1] = 129
    s1 = torch.ones((1, 2 * n, k // 128), dtype=x.dtype, device=device)
    s2 = torch.ones((1, k, n // 128), dtype=x.dtype, device=device)
    if outlier == "input":
        x[:, 0] = 512
    else:
        s1[:, n, 0] = 512
    probs = torch.ones((1, 1), dtype=torch.float32, device=device)
    ids = torch.zeros((1, 1), dtype=torch.int32, device=device)
    actual = flaggems_vllm.fused_marlin_moe(
        x, w1, w2, None, None, s1, s2, probs, ids, QUANT_TYPE_UINT8B128
    )
    gems_assert_equal(actual, to_reference(torch.full_like(x, 32)))


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend true W8A16")
def test_fused_marlin_moe_bf16_batch_transitions_ascend():
    # Reuse one integer weight bank across decode, grouped routing, and prefill.
    e, k, n = 32, 4096, 256
    device = flaggems_vllm.device
    w1 = torch.full((e, 2 * n, k), 128, device=device, dtype=torch.uint8)
    w2 = torch.full((e, k, n), 128, device=device, dtype=torch.uint8)
    s1 = torch.ones((e, 2 * n, k // 128), device=device, dtype=torch.bfloat16)
    s2 = torch.ones((e, k, n // 128), device=device, dtype=torch.bfloat16)
    w1[:, :n, 1] = 160
    w1[:, n:, 1] = 129
    s1[:, n, 0] = 512
    w2[:, :, 1] = 129
    w2[:, :, 129] = 127
    s2[:, :, 1] = 0.5
    for m in (1, 64, 1536, 1):
        x = torch.zeros((m, k), device=device, dtype=torch.bfloat16)
        x[:, 0] = 512
        x[:, 1] = 1
        ids = torch.arange(2 * m, device=device, dtype=torch.int32).view(m, 2) % e
        p = torch.full((m, 2), 0.5, device=device, dtype=torch.float32)
        args = x, w1, w2, None, None, s1, s2, p, ids, QUANT_TYPE_UINT8B128
        actual = flaggems_vllm.fused_marlin_moe(*args)
        gems_assert_equal(actual, to_reference(torch.full_like(x, 16)))
        if m == 64:
            # Negative expert outputs scaled by zero routing weights must
            # preserve +0.0 from the FP32 accumulator.
            s2[:, :, 1] = 2
            p.zero_()
            muted = flaggems_vllm.fused_marlin_moe(*args)
            bits = muted.view(torch.int16)
            gems_assert_equal(bits, to_reference(torch.zeros_like(bits)))
            s2[:, :, 1] = 0.5
    s2[:, :, 1] = 0.25
    updated = flaggems_vllm.fused_marlin_moe(*args)
    gems_assert_equal(updated, to_reference(torch.full_like(x, 24)))


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend empty batch")
@pytest.mark.parametrize(
    ("quant_type_id", "dtype", "pack"),
    [
        (QUANT_TYPE_UINT4B8, torch.bfloat16, 2),
        (QUANT_TYPE_UINT8B128, torch.bfloat16, 1),
        (QUANT_TYPE_UINT8B128, torch.float16, 1),
    ],
)
def test_fused_marlin_moe_empty_batch_ascend(quant_type_id, dtype, pack):
    device = flaggems_vllm.device
    e, k, n, topk = 4, 256, 256, 2
    x = torch.empty((0, k), device=device, dtype=dtype)
    w1 = torch.full((e, 2 * n, k // pack), 128, device=device, dtype=torch.uint8)
    w2 = torch.full((e, k, n // pack), 128, device=device, dtype=torch.uint8)
    s1 = torch.ones((e, 2 * n, k // 128), device=device, dtype=dtype)
    s2 = torch.ones((e, k, n // 128), device=device, dtype=dtype)
    probs = torch.empty((0, topk), device=device, dtype=torch.float32)
    ids = torch.empty((0, topk), device=device, dtype=torch.int32)
    out = flaggems_vllm.fused_marlin_moe(
        x, w1, w2, None, None, s1, s2, probs, ids, quant_type_id
    )
    assert out.shape == (0, k) and out.dtype == dtype


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend nonfinite")
def test_fused_marlin_moe_nonfinite_ascend():
    device = flaggems_vllm.device
    e, k, n = 4, 512, 256
    w1 = torch.full((e, 2 * n, k), 129, device=device, dtype=torch.uint8)
    w2 = torch.full((e, k, n), 129, device=device, dtype=torch.uint8)
    s1 = torch.full((e, 2 * n, k // 128), 1.0 / k, device=device, dtype=torch.bfloat16)
    s2 = torch.full((e, k, n // 128), 1.0 / n, device=device, dtype=torch.bfloat16)
    # Poison an unselected expert with NaN and Inf scales; active output must stay finite.
    s1[3].fill_(float("nan"))
    s2[3].fill_(float("inf"))
    x = torch.ones((4, k), device=device, dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), device=device, dtype=torch.int32)
    ids[:, 1] = 1
    probs = torch.full((4, 2), 0.5, device=device, dtype=torch.float32)
    out = flaggems_vllm.fused_marlin_moe(
        x, w1, w2, None, None, s1, s2, probs, ids, QUANT_TYPE_UINT8B128
    )
    assert torch.isfinite(out).all().item()
    # Nonfinite activation propagates cleanly to the corresponding row without hanging.
    x_nan = x.clone()
    x_nan[0, 0] = float("nan")
    x_nan[1, 0] = float("inf")
    out_nf = flaggems_vllm.fused_marlin_moe(
        x_nan, w1, w2, None, None, s1, s2, probs, ids, QUANT_TYPE_UINT8B128
    )
    assert torch.isnan(out_nf[0]).any().item()
    assert not torch.isfinite(out_nf[1]).all().item()
    assert torch.isfinite(out_nf[2:]).all().item()


@pytest.mark.fused_marlin_moe_w8a16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend weight cache")
def test_fused_marlin_moe_weight_cache_eviction_ascend(monkeypatch):
    backend = importlib.import_module(flaggems_vllm.fused_marlin_moe.__module__)
    weights_mod = importlib.import_module(backend.prepare_weights.__module__)
    weights_mod._WEIGHT_CACHE.clear()
    device = flaggems_vllm.device
    hs, w1, w2, _, _, probs, ids, s1, s2 = _make_inputs_w8a16_int8(
        4, 4, 512, 256, 2, torch.bfloat16, device
    )
    # Cap cache below w1 + w2 so inserting w2 evicts w1 while keeping accuracy intact.
    cap = w1.nbytes + s1.nbytes + 1024
    monkeypatch.setattr(weights_mod._WEIGHT_CACHE, "max_bytes", cap)
    actual = flaggems_vllm.fused_marlin_moe(
        hs, w1, w2, None, None, s1, s2, probs, ids, QUANT_TYPE_UINT8B128
    )
    dev_idx = backend.resolve_device_index(hs.device)
    cached_bytes = sum(
        e.nbytes for e in weights_mod._WEIGHT_CACHE.banks[dev_idx].values()
    )
    assert cached_bytes <= cap
    expected = _reference_w8a16_grouped(hs, w1, w2, probs, ids, group128=(8, (s1, s2)))
    error = compute_max_diff(actual.float(), expected)
    gems_assert_close(
        error, to_reference(torch.zeros_like(error)), torch.float32, atol=0.02
    )
    weights_mod._WEIGHT_CACHE.clear()


class _WorkspaceStubTensor:
    """Shape and dtype only. No tensor storage is allocated."""

    device = types.SimpleNamespace(type="npu", index=0)
    requires_grad = False

    def __init__(self, shape, dtype="bf16"):
        self.shape = (shape,) if isinstance(shape, int) else shape
        self.ndim = len(self.shape)
        self.dtype = dtype

    def is_contiguous(self):
        return True

    def numel(self):
        return math.prod(self.shape)

    def stride(self, dim):
        return math.prod(self.shape[dim + 1 :])

    def __getitem__(self, rows):
        return _WorkspaceStubTensor(
            (rows.stop - rows.start, *self.shape[1:]), self.dtype
        )


class _WorkspaceStubKernel:
    def __getitem__(self, grid):
        return lambda *args, **kwargs: None


def _load_ascend_marlin_host_functions():
    # Load the production planners and launchers without importing CANN or Triton.
    import ast
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "src/flaggems_vllm/runtime/backend/_ascend/ops/fused_marlin_moe.py"
    )
    host = {
        "os": os,
        "torch": types.SimpleNamespace(device=object),
        "tl": types.SimpleNamespace(constexpr=lambda value: value),
    }
    tree = ast.parse(path.read_text())
    nodes = []
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id.isupper()
            and not node.targets[0].id.startswith("_")
        ):
            nodes.append(node)
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                host[node.name] = _WorkspaceStubKernel()
            elif node.name not in ("prepare_weights", "fused_marlin_moe"):
                nodes.append(node)
    tree.body = nodes
    exec(compile(tree, str(path), "exec"), host)
    return host


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.fused_marlin_moe_w8a16
def test_fused_marlin_moe_workspace():
    from weakref import WeakKeyDictionary

    host = _load_ascend_marlin_host_functions()
    assert host["GROUPED_WORKSPACE_BYTES"] == 1 << 30
    # Entries disappear when the launcher releases its last reference. Reusing
    # packed_x as the down-projection output does not allocate another tensor.
    live = WeakKeyDictionary()
    plans = []
    peaks = []

    class Budget(int):
        def __ge__(self, estimate):
            # Observe the planner's accepted batches at the workspace comparison.
            if estimate > int(self):
                return False
            assert not live
            plans.append(estimate)
            peaks.append(0)
            return True

    def empty(shape, *, device, dtype):
        tensor = _WorkspaceStubTensor(shape, dtype)
        live[tensor] = tensor.numel() * {"bf16": 2, "i32": 4}[dtype]
        peaks[-1] = max(peaks[-1], sum(live.values()))
        assert peaks[-1] <= plans[-1] <= 1 << 30
        return tensor

    def prepare_weights(weight, scale, bits, k_major=False):
        # Prepared weights and the final output are outside the batch workspace.
        e, width, groups = scale.shape
        packed_group = 128 // (8 // bits)
        if k_major:
            return _WorkspaceStubTensor(
                (e, groups, width // 256, 128, 256), "i8"
            ), _WorkspaceStubTensor((e, groups, width))
        return _WorkspaceStubTensor(
            (e, groups, width, packed_group), "u8"
        ), _WorkspaceStubTensor((e, groups, width))

    host.update(
        torch=types.SimpleNamespace(
            empty=empty,
            empty_like=lambda x: (
                _WorkspaceStubTensor(x.shape)
                if x is inputs
                else empty(x.shape, device=x.device, dtype=x.dtype)
            ),
            bfloat16="bf16",
            float16="fp16",
            float32="f32",
            int32="i32",
            int64="i64",
            uint8="u8",
        ),
        triton=types.SimpleNamespace(
            cdiv=lambda x, y: (x + y - 1) // y,
            next_power_of_2=lambda x: 1 << (x - 1).bit_length(),
        ),
        get_device_core_counts=lambda device: (20, 40),
        supports_cann91_pipeline=lambda: True,
        supports_raw_decode=lambda: True,
        marlin_cube_available=lambda: True,
        no_auto_blockify_kwargs=lambda: {},
        resolve_device_index=lambda device: 0 if device.index is None else device.index,
        weight_cache_offset=lambda index: 1,  # Include the per-core padding.
        prepare_weights=prepare_weights,
        GROUPED_WORKSPACE_BYTES=Budget(1 << 30),
    )
    # BM128 needs two 70 MiB panels even though I=512. BM32 needs just one.
    decode = host["panel_decode_bytes"]
    assert decode(7168, 512, 128, 256, 20) == 140 << 20
    assert decode(7168, 512, 32, 256, 20) == 70 << 20
    # The down projection can dominate, or be the only double-buffered GEMM.
    assert decode(1024, 4096, 128, 256, 20) == 80 << 20
    assert decode(4096, 1024, 128, 256, 20, wide_input=True) == 40 << 20
    assert host["expert_panel_stages"](512, 7168, 128, 256, 20) == (2, True, False)
    for bits, m, e, topk, k, n in (
        (8, 16384, 256, 6, 4096, 256),  # Single batch via lifecycle-aware accounting.
        (8, 13021, 256, 6, 4096, 256),
        (8, 4096, 256, 6, 7168, 512),
        (8, 2048, 128, 6, 7168, 512),  # Both two-stage GEMMs fit at BM128.
        (4, 13021, 256, 6, 4096, 256),
        (4, 16384, 256, 6, 4096, 256),
        (8, 4096, 512, 10, 4096, 1024),
        (8, 4096, 256, 6, 4096, 2048),
        (8, 4096, 512, 6, 4096, 1024),  # 48 routes/expert stays weight-only.
    ):
        plans.clear()
        peaks.clear()
        pack = 8 // bits
        inputs = _WorkspaceStubTensor((m, k))
        host["run_quantized_moe"](
            inputs,
            _WorkspaceStubTensor((e, 2 * n, k // pack), "u8"),
            _WorkspaceStubTensor((e, k, n // pack), "u8"),
            _WorkspaceStubTensor((e, 2 * n, k // 128)),
            _WorkspaceStubTensor((e, k, n // 128)),
            _WorkspaceStubTensor((m, topk), "f32"),
            _WorkspaceStubTensor((m, topk), "i32"),
            bits,
        )
        assert len(plans) == 1 and plans[0] <= 1 << 30, (bits, m, e, plans)
        assert all(peaks) and not live
