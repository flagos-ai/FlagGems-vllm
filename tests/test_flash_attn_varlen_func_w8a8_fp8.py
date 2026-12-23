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

import importlib
import inspect
import math

import pytest
import torch
import triton

import flaggems_vllm
from flaggems_vllm import flash_attn_varlen_func_w8a8_fp8 as w8a8_varlen
from flaggems_vllm.ops.attention import flash_attn_varlen_func as fa2_varlen
from flaggems_vllm.runtime import torch_device_fn

from . import accuracy_utils as utils
from . import conftest as cfg

device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name
W8A8_HEAD_SIZES = tuple(range(8, 257, 8))
W8A8_FP8_DTYPES = [
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dtype is not None
]

if cfg.QUICK_MODE:
    W8A8_CONFIGS = [(1, 16, 512, 512)]
else:
    W8A8_CONFIGS = [
        (1, 16, 17, 1030),
        (1, 16, 512, 512),
        (2, 16, 1024, 1024),
        (4, 16, 2048, 2048),
        (8, 32, 512, 512),
    ]


def _supports_fp8_backend() -> bool:
    if not torch_device_fn.is_available():
        return False
    if vendor_name == "enflame":
        return True
    if vendor_name == "mthreads":
        return torch_device_fn.get_device_capability()[0] >= 3
    return vendor_name == "nvidia" and torch_device_fn.get_device_capability()[0] >= 9


def _get_fp8_dtype():
    dtype = getattr(torch, "float8_e4m3fn", None)
    if dtype is None:
        pytest.skip("torch.float8_e4m3fn is not available")
    return dtype


def _hadamard_matrix(dim, tensor_device):
    assert dim > 0, "head_size must be positive"
    # Use orthogonal blocks so non-power-of-two dimensions need no padding.
    blocks = []
    remaining = dim
    while remaining:
        block_dim = 1 << (remaining.bit_length() - 1)
        matrix = torch.tensor([[1.0]], device=tensor_device)
        while matrix.shape[0] < block_dim:
            matrix = torch.cat(
                (
                    torch.cat((matrix, matrix), dim=1),
                    torch.cat((matrix, -matrix), dim=1),
                ),
                dim=0,
            )
        blocks.append(matrix / math.sqrt(block_dim))
        remaining -= block_dim
    return torch.block_diag(*blocks)


def _apply_incoherent_qk(x):
    matrix = _hadamard_matrix(x.shape[-1], x.device).to(torch.float32)
    return torch.matmul(x.float(), matrix).to(x.dtype)


def _cu_seqlens_from_lengths(lengths, tensor_device):
    lengths_tensor = torch.tensor(lengths, dtype=torch.int32, device=tensor_device)
    return torch.cat(
        (
            torch.zeros(1, dtype=torch.int32, device=tensor_device),
            lengths_tensor.cumsum(0, dtype=torch.int32),
        )
    )


def _quantize_varlen_per_block_fp8(x, lengths, fp8_dtype, block_size=128):
    num_heads = x.shape[1]
    fp8_max = float(torch.finfo(fp8_dtype).max)
    num_blocks = triton.cdiv(max(lengths), block_size)
    quantized = torch.empty_like(x, dtype=fp8_dtype)
    descale = torch.ones(
        (len(lengths), num_heads, num_blocks),
        device=x.device,
        dtype=torch.float32,
    )

    token_offset = 0
    for batch_idx, seq_len in enumerate(lengths):
        for block_idx in range(triton.cdiv(seq_len, block_size)):
            lo = token_offset + block_idx * block_size
            hi = min(token_offset + seq_len, lo + block_size)
            tile = x[lo:hi].float()
            scale = (tile.abs().amax(dim=(0, 2)) / fp8_max).clamp_min(
                torch.finfo(torch.float32).tiny
            )
            quantized[lo:hi] = torch.clamp(
                tile / scale[None, :, None], -fp8_max, fp8_max
            ).to(fp8_dtype)
            descale[batch_idx, :, block_idx] = scale
        token_offset += seq_len

    return quantized.contiguous(), descale.contiguous()


def _dequantize_varlen_per_block_fp8(x, lengths, descale, dtype, block_size=128):
    dequantized = torch.empty_like(x, dtype=dtype)
    token_offset = 0
    for batch_idx, seq_len in enumerate(lengths):
        for block_idx in range(triton.cdiv(seq_len, block_size)):
            lo = token_offset + block_idx * block_size
            hi = min(token_offset + seq_len, lo + block_size)
            dequantized[lo:hi] = (
                x[lo:hi].float() * descale[batch_idx, :, block_idx][None, :, None]
            ).to(dtype)
        token_offset += seq_len
    return dequantized.contiguous()


def _quantize_qkv_w8a8(q, k, v, q_lengths, kv_lengths, fp8_dtype=None):
    fp8_dtype = _get_fp8_dtype() if fp8_dtype is None else fp8_dtype
    q_fp8, q_descale = _quantize_varlen_per_block_fp8(
        _apply_incoherent_qk(q), q_lengths, fp8_dtype
    )
    k_fp8, k_descale = _quantize_varlen_per_block_fp8(
        _apply_incoherent_qk(k), kv_lengths, fp8_dtype
    )
    v_fp8, v_descale = _quantize_varlen_per_block_fp8(v, kv_lengths, fp8_dtype)
    return q_fp8, k_fp8, v_fp8, q_descale, k_descale, v_descale


def _make_packed_inputs(q_lengths, kv_lengths, num_heads, head_size, dtype):
    q = torch.empty(
        (sum(q_lengths), num_heads, head_size), device=device, dtype=dtype
    ).uniform_(-0.05, 0.05)
    k = torch.empty(
        (sum(kv_lengths), num_heads, head_size), device=device, dtype=dtype
    ).uniform_(-0.05, 0.05)
    v = torch.empty_like(k).uniform_(-0.05, 0.05)
    return q, k, v


def _with_padded_strides(x, copy_data=True):
    storage = torch.empty(
        (x.shape[0] * 2, x.shape[1] * 2, x.shape[2]),
        dtype=x.dtype,
        device=x.device,
    )
    result = storage[::2, ::2, :]
    if copy_data:
        result.copy_(x)
    return result


def _run_w8a8_varlen(
    q,
    k,
    v,
    q_lengths,
    kv_lengths,
    scale,
    causal,
    return_softmax_lse=False,
    fp8_dtype=None,
    strided=False,
    window_size=(-1, -1),
):
    (
        q_fp8,
        k_fp8,
        v_fp8,
        q_descale,
        k_descale,
        v_descale,
    ) = _quantize_qkv_w8a8(q, k, v, q_lengths, kv_lengths, fp8_dtype=fp8_dtype)
    cu_seqlens_q = _cu_seqlens_from_lengths(q_lengths, q.device)
    cu_seqlens_k = _cu_seqlens_from_lengths(kv_lengths, q.device)
    out = torch.empty_like(q)
    if strided:
        q_fp8, k_fp8, v_fp8 = map(_with_padded_strides, (q_fp8, k_fp8, v_fp8))
        out = _with_padded_strides(out, copy_data=False)
    result = w8a8_varlen(
        q_fp8,
        k_fp8,
        v_fp8,
        max(q_lengths),
        cu_seqlens_q,
        max(kv_lengths),
        cu_seqlens_k,
        softmax_scale=scale,
        causal=causal,
        out=out,
        return_softmax_lse=return_softmax_lse,
        window_size=window_size,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert (result[0] if return_softmax_lse else result) is out
    reference_inputs = (
        _dequantize_varlen_per_block_fp8(q_fp8, q_lengths, q_descale, torch.bfloat16),
        _dequantize_varlen_per_block_fp8(k_fp8, kv_lengths, k_descale, torch.bfloat16),
        _dequantize_varlen_per_block_fp8(v_fp8, kv_lengths, v_descale, torch.bfloat16),
    )
    return result, reference_inputs, cu_seqlens_q, cu_seqlens_k


def _fa2_varlen_reference(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    scale,
    causal,
    return_softmax_lse=False,
    seqused_k=None,
    block_table=None,
    window_size=(-1, -1),
):
    max_seqlen_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())
    max_seqlen_k = int(
        (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item()
        if cu_seqlens_k is not None
        else seqused_k.max().item()
    )
    fa_version = 2
    if vendor_name in ("mthreads", "enflame"):
        flash_attn_varlen_func = flaggems_vllm.flash_attn_varlen_func
    else:
        from vllm.vllm_flash_attn.flash_attn_interface import (
            flash_attn_varlen_func,
            is_fa_version_supported,
        )

        # vLLM's FA2 library ships sm_80 PTX without sm_90 SASS, triggering
        # costly cold driver JIT per head-dim bucket on Hopper; FA3 ships sm_90a cubins.
        if vendor_name == "nvidia" and is_fa_version_supported(3):
            fa_version = 3

    kwargs = dict(
        q=q,
        k=k,
        v=v,
        max_seqlen_q=max_seqlen_q,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_seqlen_k,
        cu_seqlens_k=cu_seqlens_k,
        seqused_k=seqused_k,
        softmax_scale=scale,
        causal=causal,
        block_table=block_table,
        out=torch.empty_like(q),
        return_softmax_lse=return_softmax_lse,
        window_size=window_size,
        fa_version=fa_version,
    )
    if vendor_name == "mthreads":
        # Avoid tuning the BF16 reference for every head size in the FP8 suite.
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("MTHREADS_FA_AUTOTUNE", "0")
            return flash_attn_varlen_func(**kwargs)
    return flash_attn_varlen_func(**kwargs)


def _windowed_fp32_reference(q, k, v, cu_q, cu_k, scale, window_size):
    # Keep this oracle independent of the BF16 kernel's one-sided window path.
    outputs, lses = [], []
    q_offsets, k_offsets = cu_q.tolist(), cu_k.tolist()
    left, right = window_size
    group_size = q.shape[1] // k.shape[1]
    for batch_idx in range(len(q_offsets) - 1):
        query = q[q_offsets[batch_idx] : q_offsets[batch_idx + 1]].float()
        key = k[k_offsets[batch_idx] : k_offsets[batch_idx + 1]].float()
        value = v[k_offsets[batch_idx] : k_offsets[batch_idx + 1]].float()
        key = key.repeat_interleave(group_size, dim=1)
        value = value.repeat_interleave(group_size, dim=1)
        q_len, kv_len = query.shape[0], key.shape[0]
        center = torch.arange(q_len, device=q.device)[:, None] + kv_len - q_len
        key_index = torch.arange(kv_len, device=q.device)[None, :]
        allowed = torch.ones((q_len, kv_len), device=q.device, dtype=torch.bool)
        if left >= 0:
            allowed &= key_index >= center - left
        if right >= 0:
            allowed &= key_index <= center + right
        scores = torch.einsum("qhd,khd->hqk", query, key) * scale
        scores.masked_fill_(~allowed, float("-inf"))
        lses.append(torch.logsumexp(scores, dim=-1))
        probabilities = torch.where(
            allowed.any(dim=-1)[None, :, None], scores.softmax(dim=-1), 0.0
        )
        outputs.append(torch.einsum("hqk,khd->qhd", probabilities, value))
    return torch.cat(outputs), torch.cat(lses, dim=1)


def _assert_w8a8_attention_close(actual, expected):
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=1.0e-2, atol=2.0e-2
    )


def _assert_w8a8_lse_close(result, lse, expected_lse, q_lengths, kv_lengths, causal):
    # Fully masked causal rows use implementation-specific LSE sentinels.
    valid_rows = torch.cat(
        [
            (
                torch.arange(q_len, device=device) >= max(0, q_len - kv_len)
                if causal
                else torch.ones(q_len, device=device, dtype=torch.bool)
            )
            for q_len, kv_len in zip(q_lengths, kv_lengths)
        ]
    )
    assert torch.isfinite(lse[:, valid_rows]).all()
    torch.testing.assert_close(
        lse[:, valid_rows], expected_lse[:, valid_rows], rtol=1.0e-2, atol=5.0e-2
    )
    torch.testing.assert_close(
        result[~valid_rows], torch.zeros_like(result[~valid_rows]), rtol=0, atol=0
    )


def _check_w8a8_head_dim(
    head_size,
    dtype,
    fp8_dtype,
    q_lengths,
    kv_lengths,
    causal,
    return_lse,
    strided=False,
):
    utils.init_seed(1234567890)
    q, k, v = _make_packed_inputs(q_lengths, kv_lengths, 4, head_size, dtype)
    # Unit-scale inputs exercise quantization and attention beyond near-uniform logits.
    for tensor in (q, k, v):
        tensor.normal_()
    scale = 1.0 / math.sqrt(head_size)
    actual, (ref_q, ref_k, ref_v), cu_q, cu_k = _run_w8a8_varlen(
        q,
        k,
        v,
        q_lengths,
        kv_lengths,
        scale,
        causal,
        return_softmax_lse=return_lse,
        fp8_dtype=fp8_dtype,
        strided=strided,
    )
    expected = _fa2_varlen_reference(
        ref_q,
        ref_k,
        ref_v,
        cu_q,
        cu_k,
        scale,
        causal,
        return_softmax_lse=return_lse,
    )
    if return_lse:
        actual, lse = actual
        expected, expected_lse = expected
        _assert_w8a8_lse_close(actual, lse, expected_lse, q_lengths, kv_lengths, causal)
    _assert_w8a8_attention_close(actual, expected)


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(
    cfg.TO_CPU or vendor_name != "mthreads" or not _supports_fp8_backend(),
    reason="Requires Moore Threads FP8",
)
@pytest.mark.parametrize(
    "head_size,max_q,causal,tile",
    [
        (64, 513, False, (32, 32)),
        (64, 1025, False, (32, 64)),
        (96, 511, False, (16, 64)),
        (128, 1024, True, (32, 64)),
        (128, 1025, True, (32, 128)),
        (192, 511, True, (32, 64)),
        (256, 1025, False, (32, 64)),
    ],
)
def test_flash_attn_varlen_func_w8a8_fp8_mp31_half_pv(
    head_size, max_q, causal, tile, monkeypatch
):
    backend = importlib.import_module(w8a8_varlen.__module__)
    if (
        torch_device_fn.get_device_capability() != (3, 1)
        or not backend.COMMON_IR_ENABLED
    ):
        pytest.skip("Requires MP31 CommonIR")

    get_config = backend._get_varlen_fwd_config
    launches = []

    def record_config(*args, **kwargs):
        config = get_config(*args, **kwargs)
        launches.append(config.copy())
        return config

    monkeypatch.setattr(backend, "_get_varlen_fwd_config", record_config)
    _check_w8a8_head_dim(
        head_size,
        torch.bfloat16,
        _get_fp8_dtype(),
        [129, 17, max_q],
        [33, 133, max_q + 13],
        causal=causal,
        return_lse=True,
    )
    assert launches
    for config in launches:
        assert (config["BLOCK_M"], config["BLOCK_N"]) == tile
        assert config["BLOCK_D"] == triton.next_power_of_2(head_size)
        assert not config["SPLIT_D"]


@pytest.mark.flash_attn_varlen_func_w8a8
def test_flash_attn_varlen_func_w8a8_fp8_signature():
    assert inspect.signature(w8a8_varlen) == inspect.signature(fa2_varlen)
    assert flaggems_vllm.flash_attn_varlen_func_w8a8_fp8 is w8a8_varlen


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.skipif(
    getattr(torch, "float8_e4m3fn", None) is None,
    reason="FP8 is not available",
)
@pytest.mark.parametrize("batch,num_heads,q_seq_len,kv_seq_len", W8A8_CONFIGS)
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attn_varlen_func_w8a8_fp8(
    batch, num_heads, q_seq_len, kv_seq_len, head_size, causal, dtype
):
    utils.init_seed(1234567890)
    q_lengths = [q_seq_len] * batch
    kv_lengths = [kv_seq_len] * batch
    q, k, v = _make_packed_inputs(q_lengths, kv_lengths, num_heads, head_size, dtype)
    scale = 1.0 / math.sqrt(head_size)
    result, (ref_q, ref_k, ref_v), cu_q, cu_k = _run_w8a8_varlen(
        q, k, v, q_lengths, kv_lengths, scale, causal
    )
    expected = _fa2_varlen_reference(ref_q, ref_k, ref_v, cu_q, cu_k, scale, causal)
    _assert_w8a8_attention_close(result, expected)


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.parametrize("head_size", W8A8_HEAD_SIZES)
# Retain pairwise coverage of FP8 format, output dtype, and layout at every
# head size without repeating their full Cartesian product.
@pytest.mark.parametrize(
    "fp8_dtype,dtype,layout",
    [
        (getattr(torch, fp8_name), dtype, layout)
        for fp8_name, dtype, layout in [
            ("float8_e4m3fn", torch.float16, "uniform"),
            ("float8_e4m3fn", torch.bfloat16, "ragged"),
            ("float8_e5m2", torch.float16, "ragged"),
            ("float8_e5m2", torch.bfloat16, "uniform"),
        ]
        if getattr(torch, fp8_name, None) is not None
    ],
)
def test_flash_attn_varlen_func_w8a8_fp8_all_head_dims(
    head_size, fp8_dtype, dtype, layout
):
    if layout == "uniform":
        q_lengths, kv_lengths = [128, 128], [256, 256]
    else:
        q_lengths, kv_lengths = [129, 17], [65, 257]
    _check_w8a8_head_dim(
        head_size,
        dtype,
        fp8_dtype,
        q_lengths,
        kv_lengths,
        causal=layout == "ragged",
        return_lse=layout == "ragged",
    )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.parametrize("head_size", [8, 24, 96, 192, 248, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["uniform", "ragged"])
def test_flash_attn_varlen_func_w8a8_fp8_head_dim_strides(head_size, dtype, layout):
    if layout == "uniform":
        q_lengths, kv_lengths = [128, 128], [256, 256]
    else:
        q_lengths, kv_lengths = [129, 17], [65, 257]
    _check_w8a8_head_dim(
        head_size,
        dtype,
        _get_fp8_dtype(),
        q_lengths,
        kv_lengths,
        causal=layout == "uniform",
        return_lse=True,
        strided=True,
    )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.parametrize("head_size", [8, 24, 96, 136, 192, 248, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attn_varlen_func_w8a8_fp8_head_dim_long_sequences(head_size, causal):
    _check_w8a8_head_dim(
        head_size,
        torch.bfloat16,
        _get_fp8_dtype(),
        [2049, 1023],
        [4097, 3073],
        causal=causal,
        return_lse=True,
    )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.parametrize("head_size", [8, 96, 256])
@pytest.mark.parametrize("kv_len", [1, 128])
def test_flash_attn_varlen_func_w8a8_fp8_head_dim_short_kv(head_size, kv_len):
    _check_w8a8_head_dim(
        head_size,
        torch.bfloat16,
        _get_fp8_dtype(),
        [17],
        [kv_len],
        causal=True,
        return_lse=True,
    )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.skipif(
    getattr(torch, "float8_e4m3fn", None) is None,
    reason="FP8 is not available",
)
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("q_len,kv_len", [(129, 257), (17, 8192), (1024, 8192)])
@pytest.mark.parametrize("fp8_dtype", W8A8_FP8_DTYPES)
def test_flash_attn_varlen_func_w8a8_fp8_uniform_lse(
    head_size, causal, q_len, kv_len, fp8_dtype
):
    utils.init_seed(1234567890)
    dtype = torch.bfloat16
    batch, num_heads = 2, 4
    q_lengths = [q_len] * batch
    kv_lengths = [kv_len] * batch
    q, k, v = _make_packed_inputs(q_lengths, kv_lengths, num_heads, head_size, dtype)
    scale = 1.0 / math.sqrt(head_size)
    (result, lse), (ref_q, ref_k, ref_v), cu_q, cu_k = _run_w8a8_varlen(
        q,
        k,
        v,
        q_lengths,
        kv_lengths,
        scale,
        causal,
        return_softmax_lse=True,
        fp8_dtype=fp8_dtype,
    )
    expected, expected_lse = _fa2_varlen_reference(
        ref_q,
        ref_k,
        ref_v,
        cu_q,
        cu_k,
        scale,
        causal,
        return_softmax_lse=True,
    )
    _assert_w8a8_attention_close(result, expected)
    torch.testing.assert_close(lse, expected_lse, rtol=1.0e-2, atol=5.0e-2)


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.skipif(
    getattr(torch, "float8_e4m3fn", None) is None,
    reason="FP8 is not available",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attn_varlen_func_w8a8_fp8_uniform_splitkv(monkeypatch, dtype):
    """NVIDIA uniform batches reuse dense mha_fwd and its split-KV combine.
    MThreads explicitly disables that shortcut and uses its varlen kernel.
    Check the selected backend path and numerical output in either case.
    Only the SM count is overridden to make NVIDIA's split deterministic.
    """
    utils.init_seed(1234567890)
    batch, num_heads, seq_len, head_size = 1, 4, 1024, 64
    module = importlib.import_module(
        "flaggems_vllm.ops.flash_attn_varlen_func_w8a8_fp8"
    )
    tasks = (
        batch
        * num_heads
        * triton.cdiv(seq_len, module.block_m_splitkv_heuristic(head_size))
    )
    get_properties = module.torch_device_fn.get_device_properties

    class DeviceProperties:
        # Force at least two KV splits without depending on the device SM count.
        multi_processor_count = tasks * 2

        def __init__(self, properties):
            self.properties = properties

        def __getattr__(self, name):
            return getattr(self.properties, name)

    monkeypatch.setattr(
        module.torch_device_fn,
        "get_device_properties",
        lambda *args, **kwargs: DeviceProperties(get_properties(*args, **kwargs)),
    )

    observed_splits = []
    original = module.flash_fwd_splitkv_combine_kernel

    class ObserveCombine:
        def __getitem__(self, grid):
            def run(**kwargs):
                observed_splits.append(kwargs["n_splits"])
                return original[grid](**kwargs)

            return run

    monkeypatch.setattr(module, "flash_fwd_splitkv_combine_kernel", ObserveCombine())

    lengths = [seq_len] * batch
    q, k, v = _make_packed_inputs(lengths, lengths, num_heads, head_size, dtype)
    scale = 1.0 / math.sqrt(head_size)
    result, (ref_q, ref_k, ref_v), cu_q, cu_k = _run_w8a8_varlen(
        q, k, v, lengths, lengths, scale, False
    )
    if vendor_name == "nvidia":
        assert observed_splits and all(n > 1 for n in observed_splits)
    else:
        assert not observed_splits

    expected = _fa2_varlen_reference(ref_q, ref_k, ref_v, cu_q, cu_k, scale, False)
    _assert_w8a8_attention_close(result, expected)


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.skipif(
    getattr(torch, "float8_e4m3fn", None) is None,
    reason="FP8 is not available",
)
@pytest.mark.parametrize(
    "head_size,dtype,causal,q_lengths,kv_lengths",
    [
        (64, torch.float16, False, [17, 129], [33, 257]),
        (128, torch.bfloat16, True, [33, 257], [17, 129]),
        (64, torch.float16, False, [128, 257], [257, 129]),
        (64, torch.float16, True, [129, 512], [65, 777]),
        (64, torch.bfloat16, True, [129, 513], [65, 777]),
        (64, torch.float16, True, [32, 128, 512, 4096], [1, 17, 129, 8192]),
        (64, torch.bfloat16, True, [32, 128, 512, 4096], [1, 17, 129, 8192]),
        (128, torch.float16, False, [129, 1024], [257, 1537]),
        (128, torch.bfloat16, False, [129, 1025], [257, 1537]),
        (128, torch.float16, False, [129, 4096], [257, 8192]),
        (128, torch.bfloat16, False, [129, 4096], [257, 8192]),
    ],
)
def test_flash_attn_varlen_func_w8a8_fp8_ragged(
    head_size, dtype, causal, q_lengths, kv_lengths
):
    utils.init_seed(1234567890)
    num_heads = 8
    q, k, v = _make_packed_inputs(q_lengths, kv_lengths, num_heads, head_size, dtype)
    scale = 1.0 / math.sqrt(head_size)
    (result, lse), (ref_q, ref_k, ref_v), cu_q, cu_k = _run_w8a8_varlen(
        q,
        k,
        v,
        q_lengths,
        kv_lengths,
        scale,
        causal,
        return_softmax_lse=True,
    )
    expected, expected_lse = _fa2_varlen_reference(
        ref_q,
        ref_k,
        ref_v,
        cu_q,
        cu_k,
        scale,
        causal,
        return_softmax_lse=True,
    )
    _assert_w8a8_attention_close(result, expected)

    # Fully masked causal rows use implementation-specific LSE sentinels.
    valid_rows = torch.cat(
        [
            (
                torch.arange(q_len, device=device) >= max(0, q_len - kv_len)
                if causal
                else torch.ones(q_len, device=device, dtype=torch.bool)
            )
            for q_len, kv_len in zip(q_lengths, kv_lengths)
        ]
    )
    torch.testing.assert_close(
        lse[:, valid_rows],
        expected_lse[:, valid_rows],
        rtol=1.0e-2,
        atol=5.0e-2,
    )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.skipif(
    getattr(torch, "float8_e4m3fn", None) is None,
    reason="FP8 is not available",
)
# Packed tests cover all head sizes. Keep paging coverage at representative
# sizes and around the 64-, 128-, 192-, and 256-element tile boundaries.
@pytest.mark.parametrize(
    "head_size", [8, 16, 24, 32, 56, 64, 72, 96, 120, 128, 136, 184, 192, 200, 248, 256]
)
@pytest.mark.parametrize("fp8_dtype", W8A8_FP8_DTYPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attn_varlen_func_w8a8_fp8_paged_cache(head_size, fp8_dtype, dtype):
    utils.init_seed(1234567890)
    causal = dtype == torch.float16
    num_heads = 8
    q_lengths = [33, 17]
    kv_lengths = [129, 65]
    block_size = 64
    q, k, v = _make_packed_inputs(q_lengths, kv_lengths, num_heads, head_size, dtype)
    for tensor in (q, k, v):
        tensor.normal_()
    (
        q_fp8,
        k_fp8,
        v_fp8,
        q_descale,
        k_descale,
        v_descale,
    ) = _quantize_qkv_w8a8(q, k, v, q_lengths, kv_lengths, fp8_dtype=fp8_dtype)
    page_table = torch.tensor([[5, 1, 7], [3, 6, 0]], dtype=torch.int32, device=device)
    num_pages = 8

    def to_paged_cache(packed):
        cache = torch.zeros(
            (num_pages, block_size, num_heads, head_size),
            dtype=packed.dtype,
            device=device,
        )
        token_offset = 0
        for batch_idx, seq_len in enumerate(kv_lengths):
            for logical_page in range(triton.cdiv(seq_len, block_size)):
                lo = token_offset + logical_page * block_size
                page_tokens = min(block_size, seq_len - logical_page * block_size)
                physical_page = page_table[batch_idx, logical_page].item()
                cache[physical_page, :page_tokens] = packed[lo : lo + page_tokens]
            token_offset += seq_len
        return cache

    cu_q = _cu_seqlens_from_lengths(q_lengths, device)
    seqused_k = torch.tensor(kv_lengths, dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(head_size)
    result, lse = w8a8_varlen(
        q_fp8,
        to_paged_cache(k_fp8),
        to_paged_cache(v_fp8),
        max(q_lengths),
        cu_q,
        max(kv_lengths),
        seqused_k=seqused_k,
        softmax_scale=scale,
        causal=causal,
        block_table=page_table,
        out=torch.empty_like(q),
        return_softmax_lse=True,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    ref_q = _dequantize_varlen_per_block_fp8(
        q_fp8, q_lengths, q_descale, torch.bfloat16
    )
    ref_k = _dequantize_varlen_per_block_fp8(
        k_fp8, kv_lengths, k_descale, torch.bfloat16
    )
    ref_v = _dequantize_varlen_per_block_fp8(
        v_fp8, kv_lengths, v_descale, torch.bfloat16
    )
    expected, expected_lse = _fa2_varlen_reference(
        ref_q,
        to_paged_cache(ref_k),
        to_paged_cache(ref_v),
        cu_q,
        None,
        scale,
        causal,
        return_softmax_lse=True,
        seqused_k=seqused_k,
        block_table=page_table,
    )
    _assert_w8a8_attention_close(result, expected)
    _assert_w8a8_lse_close(result, lse, expected_lse, q_lengths, kv_lengths, causal)


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.skipif(
    getattr(torch, "float8_e4m3fn", None) is None,
    reason="FP8 is not available",
)
def test_flash_attn_varlen_func_w8a8_fp8_rejects_unsupported_inputs():
    fp8_dtype = _get_fp8_dtype()
    q = torch.empty((128, 4, 64), dtype=fp8_dtype, device=device)
    k = torch.empty((128, 2, 64), dtype=fp8_dtype, device=device)
    v = torch.empty_like(k)
    q_descale = torch.ones((1, 4, 1), dtype=torch.float32, device=device)
    kv_descale = torch.ones((1, 2, 1), dtype=torch.float32, device=device)
    cu_seqlens = torch.tensor([0, 128], dtype=torch.int32, device=device)

    if vendor_name == "nvidia":
        with pytest.raises(NotImplementedError, match="GQA is not supported"):
            w8a8_varlen(
                q,
                k,
                v,
                128,
                cu_seqlens,
                128,
                cu_seqlens,
                q_descale=q_descale,
                k_descale=kv_descale,
                v_descale=kv_descale,
            )

    k = torch.empty_like(q)
    v = torch.empty_like(q)
    with pytest.raises(NotImplementedError, match="dropout is not supported"):
        w8a8_varlen(
            q,
            k,
            v,
            128,
            cu_seqlens,
            128,
            cu_seqlens,
            dropout_p=0.1,
        )
    with pytest.raises(ValueError, match="q_descale is required"):
        w8a8_varlen(q, k, v, 128, cu_seqlens, 128, cu_seqlens)
    with pytest.raises(NotImplementedError, match="without a paged KV cache"):
        w8a8_varlen(
            q,
            k,
            v,
            128,
            cu_seqlens,
            128,
            seqused_k=torch.tensor([128], dtype=torch.int32, device=device),
        )

    paged_k = torch.empty((2, 64, 4, 64), dtype=fp8_dtype, device=device)
    with pytest.raises(ValueError, match="block_table"):
        w8a8_varlen(
            q,
            paged_k,
            torch.empty_like(paged_k),
            128,
            cu_seqlens,
            128,
            seqused_k=torch.tensor([128], dtype=torch.int32, device=device),
            block_table=torch.zeros((1, 1, 1), dtype=torch.int32, device=device),
        )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.parametrize("head_size", [0, 7, 65, 264])
def test_flash_attn_varlen_func_w8a8_fp8_rejects_invalid_head_dim(head_size):
    q = torch.empty((1, 4, head_size), dtype=_get_fp8_dtype(), device=device)
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device=device)
    with pytest.raises(NotImplementedError, match="head_dim"):
        w8a8_varlen(
            q, torch.empty_like(q), torch.empty_like(q), 1, cu_seqlens, 1, cu_seqlens
        )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
def test_flash_attn_varlen_func_w8a8_fp8_rejects_mismatched_head_dims():
    fp8_dtype = _get_fp8_dtype()
    q = torch.empty((1, 4, 64), dtype=fp8_dtype, device=device)
    k = torch.empty((1, 4, 96), dtype=fp8_dtype, device=device)
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="head_dim"):
        w8a8_varlen(q, k, torch.empty_like(k), 1, cu_seqlens, 1, cu_seqlens)
    with pytest.raises(ValueError, match="identical shapes"):
        w8a8_varlen(q, torch.empty_like(q), k, 1, cu_seqlens, 1, cu_seqlens)


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.skipif(
    vendor_name not in ("nvidia", "mthreads", "enflame"),
    reason="Requires NVIDIA or Moore Threads",
)
@pytest.mark.skipif(
    not _supports_fp8_backend(),
    reason="Requires NVIDIA Hopper or newer, or Moore Threads",
)
@pytest.mark.skipif(
    getattr(torch, "float8_e4m3fn", None) is None,
    reason="FP8 is not available",
)
def test_flash_attn_varlen_func_w8a8_fp8_out_identity():
    fp8_dtype = _get_fp8_dtype()
    q = torch.zeros((128, 4, 64), dtype=fp8_dtype, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    descale = torch.ones((1, 4, 1), dtype=torch.float32, device=device)
    cu_seqlens = torch.tensor([0, 128], dtype=torch.int32, device=device)
    out = torch.empty((128, 4, 64), dtype=torch.bfloat16, device=device)

    result = w8a8_varlen(
        q,
        k,
        v,
        128,
        cu_seqlens,
        128,
        cu_seqlens,
        out=out,
        q_descale=descale,
        k_descale=descale,
        v_descale=descale,
    )
    assert result is out


def _paged_fp32_reference(
    q, k_cache, v_cache, q_lengths, kv_lengths, block_table, scale, alibi, softcap
):
    outputs = []
    query_offset = 0
    page_size = k_cache.shape[1]
    for batch_idx, (q_len, kv_len) in enumerate(zip(q_lengths, kv_lengths)):
        page_ids = block_table[batch_idx, : triton.cdiv(kv_len, page_size)].tolist()
        k = torch.cat([k_cache[page].float() for page in page_ids])[:kv_len]
        v = torch.cat([v_cache[page].float() for page in page_ids])[:kv_len]
        query = q[query_offset : query_offset + q_len].float()
        group_size = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)
        scores = torch.einsum("qhd,khd->hqk", query, k) * scale
        if softcap:
            scores = softcap * torch.tanh(scores / softcap)
        if alibi:
            scores += (
                0.3
                * torch.arange(-kv_len + 1, 1, dtype=torch.float32, device=q.device)[
                    None, None, :
                ]
            )
        q_index = torch.arange(q_len, device=q.device)[:, None]
        k_index = torch.arange(kv_len, device=q.device)[None, :]
        scores.masked_fill_(k_index > q_index + kv_len - q_len, float("-inf"))
        outputs.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v))
        query_offset += q_len
    return torch.cat(outputs)


def _check_ordinary_paged_shapes(
    seq_lens, num_heads, head_size, block_size, dtype, alibi, softcap, num_blocks
):
    utils.init_seed(1234567890)
    q_lengths, kv_lengths = [list(lengths) for lengths in zip(*seq_lens)]
    q_heads, kv_heads = num_heads
    fp8_dtype = _get_fp8_dtype()
    q = torch.randn(
        (sum(q_lengths), q_heads, head_size), device=device, dtype=dtype
    ).to(fp8_dtype)
    cache_shape = (num_blocks, block_size, kv_heads, head_size)
    k_cache = torch.empty(cache_shape, device=device, dtype=fp8_dtype)
    v_cache = torch.empty_like(k_cache)
    block_table = torch.randint(
        num_blocks,
        (len(q_lengths), triton.cdiv(max(kv_lengths), block_size)),
        device=device,
        dtype=torch.int32,
    )
    # Preserve full cache capacities while initializing only addressable pages.
    # Shared physical pages use unit descales in every logical 128-token block.
    page_ids = torch.unique(block_table).tolist()
    for cache in (k_cache, v_cache):
        values = torch.randn(
            (len(page_ids), block_size, kv_heads, head_size),
            device=device,
            dtype=dtype,
        ).to(fp8_dtype)
        for index, page in enumerate(page_ids):
            cache[page] = values[index]
    q_descale = torch.ones(
        (len(q_lengths), q_heads, triton.cdiv(max(q_lengths), 128)),
        device=device,
        dtype=torch.float32,
    )
    kv_descale = torch.ones(
        (len(kv_lengths), kv_heads, triton.cdiv(max(kv_lengths), 128)),
        device=device,
        dtype=torch.float32,
    )
    alibi_slopes = (
        torch.full((len(q_lengths), q_heads), 0.3, device=device, dtype=torch.float32)
        if alibi
        else None
    )
    out = torch.empty(q.shape, device=device, dtype=dtype)
    result = w8a8_varlen(
        q,
        k_cache,
        v_cache,
        max(q_lengths),
        _cu_seqlens_from_lengths(q_lengths, device),
        max(kv_lengths),
        seqused_k=torch.tensor(kv_lengths, device=device, dtype=torch.int32),
        softmax_scale=head_size**-0.5,
        causal=True,
        block_table=block_table,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        out=out,
        q_descale=q_descale,
        k_descale=kv_descale,
        v_descale=kv_descale,
    )
    assert result is out
    expected = _paged_fp32_reference(
        q,
        k_cache,
        v_cache,
        q_lengths,
        kv_lengths,
        block_table,
        head_size**-0.5,
        alibi,
        softcap,
    )
    _assert_w8a8_attention_close(result, expected)


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA GQA coverage")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.parametrize("seq_lens", [[(1, 1328), (5, 18), (129, 463)]])
@pytest.mark.parametrize("block_size", [32])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
# Retain every pair of head layout, head size, attention feature, and cache
# capacity without repeating their full Cartesian product for both dtypes.
@pytest.mark.parametrize(
    "num_heads,head_size,alibi,softcap,num_blocks",
    [
        ((4, 4), 128, False, 0.0, 2048),
        ((4, 4), 192, False, 10.0, 32768),
        ((4, 4), 256, False, 50.0, 2048),
        ((4, 4), 128, True, 0.0, 32768),
        ((8, 2), 192, False, 0.0, 32768),
        ((8, 2), 256, False, 10.0, 2048),
        ((8, 2), 128, False, 50.0, 32768),
        ((8, 2), 192, True, 0.0, 2048),
        ((16, 2), 256, False, 0.0, 2048),
        ((16, 2), 128, False, 10.0, 32768),
        ((16, 2), 192, False, 50.0, 2048),
        ((16, 2), 256, True, 0.0, 32768),
    ],
)
def test_flash_attn_varlen_func_w8a8_fp8_ordinary_paged_shapes(
    seq_lens, num_heads, head_size, block_size, dtype, alibi, softcap, num_blocks
):
    # optimize_init selects another BF16 API, so each FP8 shape is tested once.
    # The ordinary suite does not execute combined ALiBi and softcap cases.
    _check_ordinary_paged_shapes(
        seq_lens, num_heads, head_size, block_size, dtype, alibi, softcap, num_blocks
    )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA GQA coverage")
@pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator is not available"
)
@pytest.mark.parametrize("seq_lens", [[(1, 1328), (1, 18), (1, 463)]])
@pytest.mark.parametrize("num_heads", [(8, 2)])
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("block_size", [32])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("softcap", [0.0, 10.0])
@pytest.mark.parametrize("num_blocks", [2048])
def test_flash_attn_varlen_func_w8a8_fp8_ordinary_single_query_shapes(
    seq_lens, num_heads, head_size, block_size, dtype, softcap, num_blocks
):
    _check_ordinary_paged_shapes(
        seq_lens, num_heads, head_size, block_size, dtype, False, softcap, num_blocks
    )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA window coverage")
@pytest.mark.skipif(
    not _supports_fp8_backend(), reason="Requires an available FP8 accelerator"
)
@pytest.mark.parametrize("window_size", [(-1, 0), (-1, 16), (16, -1), (16, 16)])
@pytest.mark.parametrize("long_query", [False, True])
def test_flash_attn_varlen_func_w8a8_fp8_one_sided_windows(window_size, long_query):
    utils.init_seed(1234567890)
    q_lengths, kv_lengths = (
        ([65, 129], [5, 9]) if long_query else ([17, 129], [65, 257])
    )
    q, k, v = _make_packed_inputs(q_lengths, kv_lengths, 4, 64, torch.bfloat16)
    for value in (q, k, v):
        value.normal_()
    (actual, lse), reference, cu_q, cu_k = _run_w8a8_varlen(
        q,
        k,
        v,
        q_lengths,
        kv_lengths,
        0.125,
        False,
        return_softmax_lse=True,
        window_size=window_size,
    )
    expected, expected_lse = _windowed_fp32_reference(
        *reference, cu_q, cu_k, 0.125, window_size
    )
    _assert_w8a8_attention_close(actual, expected)
    # Derive validity from the window, independently of either implementation.
    valid_rows = []
    left, right = window_size
    for q_len, kv_len in zip(q_lengths, kv_lengths):
        for row in range(q_len):
            center = row + kv_len - q_len
            lo = 0 if left < 0 else max(0, center - left)
            hi = kv_len - 1 if right < 0 else min(kv_len - 1, center + right)
            valid_rows.append(lo <= hi)
    valid_rows = torch.tensor(valid_rows, device=device, dtype=torch.bool)
    assert torch.isfinite(lse[:, valid_rows]).all()
    assert torch.isfinite(expected_lse[:, valid_rows]).all()
    torch.testing.assert_close(
        lse[:, valid_rows], expected_lse[:, valid_rows], rtol=1.0e-2, atol=5.0e-2
    )
    torch.testing.assert_close(
        actual[~valid_rows], torch.zeros_like(actual[~valid_rows]), rtol=0, atol=0
    )


@pytest.mark.flash_attn_varlen_func_w8a8
@pytest.mark.skipif(cfg.TO_CPU, reason="Unsupported in CPU mode")
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA GQA scale coverage")
@pytest.mark.skipif(
    not _supports_fp8_backend(), reason="Requires an available FP8 accelerator"
)
@pytest.mark.parametrize(
    "scale_layout", ["scalar", "head", "batch_head", "strided_block"]
)
def test_flash_attn_varlen_func_w8a8_fp8_scale_layout_and_mutation(scale_layout):
    utils.init_seed(1234567890)
    q_lengths, kv_lengths = [17, 129], [65, 257]
    fp8_dtype = _get_fp8_dtype()
    q = torch.randn((sum(q_lengths), 4, 64), device=device).to(fp8_dtype)
    k = torch.randn((sum(kv_lengths), 2, 64), device=device).to(fp8_dtype)
    v = torch.randn(k.shape, device=device).to(fp8_dtype)

    def make_descale(heads, blocks):
        if scale_layout == "scalar":
            return torch.tensor(0.8, device=device, dtype=torch.float32)
        if scale_layout == "head":
            return torch.linspace(0.6, 1.2, heads, device=device)
        if scale_layout == "batch_head":
            return torch.linspace(0.6, 1.2, 2 * heads, device=device).reshape(2, heads)
        storage = torch.empty((4, heads * 2, blocks * 2), device=device)
        result = storage[::2, ::2, ::2]
        result.copy_(
            torch.linspace(0.6, 1.2, 2 * heads * blocks, device=device).reshape(
                2, heads, blocks
            )
        )
        assert not result.is_contiguous()
        return result

    q_descale = make_descale(4, 2)
    k_descale, v_descale = make_descale(2, 3), make_descale(2, 3)
    cu_q = _cu_seqlens_from_lengths(q_lengths, device)
    cu_k = _cu_seqlens_from_lengths(kv_lengths, device)
    out = torch.empty(q.shape, device=device, dtype=torch.bfloat16)
    tensors = (q, k, v, q_descale, k_descale, v_descale)
    pointers = [value.data_ptr() for value in tensors]

    def expand_descale(descale, heads, blocks):
        if descale.ndim == 0:
            descale = descale.reshape(1, 1, 1)
        elif descale.ndim == 1:
            descale = descale.reshape(1, heads, 1)
        elif descale.ndim == 2:
            descale = descale[:, :, None]
        return descale.expand(2, heads, blocks)

    for mutation in (None, q, k, v, q_descale):
        if mutation is q_descale:
            for descale in (q_descale, k_descale, v_descale):
                descale.mul_(1.25)
        elif mutation is not None:
            mutation.copy_(torch.randn(mutation.shape, device=device).to(fp8_dtype))
        actual = w8a8_varlen(
            q,
            k,
            v,
            max(q_lengths),
            cu_q,
            max(kv_lengths),
            cu_k,
            causal=True,
            out=out,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        references = [
            _dequantize_varlen_per_block_fp8(value, lengths, descale, torch.bfloat16)
            for value, lengths, descale in (
                (q, q_lengths, expand_descale(q_descale, 4, 2)),
                (k, kv_lengths, expand_descale(k_descale, 2, 3)),
                (v, kv_lengths, expand_descale(v_descale, 2, 3)),
            )
        ]
        expected = _fa2_varlen_reference(*references, cu_q, cu_k, 0.125, True)
        assert actual is out
        assert [value.data_ptr() for value in tensors] == pointers
        _assert_w8a8_attention_close(actual, expected)
