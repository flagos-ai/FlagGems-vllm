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

import inspect
import random
import sys
from itertools import product

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.marlin_gemm import UINT4B8_ID

from . import accuracy_utils as utils
from . import conftest as cfg

marlin_gemm = flaggems_vllm.marlin_gemm
_marlin_gemm = sys.modules[marlin_gemm.__module__]._marlin_gemm

GROUP_SIZE = 128


def _pack_marlin_int4(codes, out_dim, in_dim):
    """Scatter uint4b8 codes into the Marlin 16x64-unit int32 layout.

    Inverts the kernel addressing: unit (kb, pid_n) holds 128 words; word
    waddr = 4*((n%8)*4 + (k%8)//2) + n//16, nibble J = 4*(k%2)+2*(k//8)+(n//8)%2.
    Output shape (K//16, N*2), linear layout equals (K//16)*(N//64) units.
    """
    words = torch.zeros(
        (in_dim // 16) * (out_dim // 64) * 128, dtype=torch.int32, device=codes.device
    )
    kk = torch.arange(16, device=codes.device)
    n_loc = torch.arange(64, device=codes.device)
    waddr = 4 * (((n_loc % 8) * 4).unsqueeze(0) + ((kk % 8) // 2).unsqueeze(1)) + (
        n_loc // 16
    ).unsqueeze(0)
    J = (4 * (kk % 2) + 2 * (kk // 8)).unsqueeze(1) + ((n_loc // 8) % 2).unsqueeze(0)
    for kb in range(in_dim // 16):
        for pid_n in range(out_dim // 64):
            base = (kb * (out_dim // 64) + pid_n) * 128
            tile = codes[pid_n * 64 : (pid_n + 1) * 64, kb * 16 : (kb + 1) * 16].T
            words.index_put_(
                (base + waddr.reshape(-1).long(),),
                (tile << (4 * J)).reshape(-1).to(torch.int32),
                accumulate=True,
            )
    return words.view(in_dim // 16, out_dim * 2)


def _marlin_permute_scales(s_kn, out_dim):
    """Apply vLLM get_scale_perm to (K//gs, N) scales: 64-column chunks."""
    perm = torch.tensor(
        [i + 8 * j for i in range(8) for j in range(8)], device=s_kn.device
    )
    return s_kn.reshape(-1, 64)[:, perm].reshape(-1, out_dim).contiguous()


def _quantize_uint4b8(w, group_size=GROUP_SIZE):
    """Symmetric per-group uint4b8 quantization (torch, test-only).

    Returns (w_ref, q_marlin, scales): dequantized reference, Marlin-repacked
    int32 (K//16, N*2) weights and marlin-permuted (K//gs, N) scales.
    """
    out_dim, in_dim = w.shape
    grouped = w.reshape(out_dim, in_dim // group_size, group_size).float()
    scales = (grouped.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0).squeeze(-1)
    q = torch.round(grouped / scales.unsqueeze(-1)).clamp(-7, 7) + 8
    w_ref = ((q - 8) * scales.unsqueeze(-1)).to(w.dtype).reshape(out_dim, in_dim)
    q_marlin = _pack_marlin_int4(
        q.to(torch.int32).reshape(out_dim, in_dim), out_dim, in_dim
    )
    scales_kn = scales.t().to(w.dtype).contiguous()
    scales_perm = _marlin_permute_scales(scales_kn, out_dim)
    return w_ref.contiguous(), q_marlin.contiguous(), scales_perm


def _make_inputs(size_m, size_n, size_k, dtype, device, with_bias=False):
    w = torch.randn((size_n, size_k), dtype=dtype, device=device) * 0.1
    w_ref, b_q_weight, b_scales = _quantize_uint4b8(w)
    a = torch.randn((size_m, size_k), dtype=dtype, device=device)
    b_bias = torch.randn((size_n,), dtype=dtype, device=device) if with_bias else None
    ref = a.float() @ w_ref.float().T
    if with_bias:
        ref += b_bias.float()
    ref = ref.to(dtype)
    return a, b_q_weight, b_scales, b_bias, ref


def _run_marlin_gemm(
    a,
    b_q_weight,
    b_scales,
    size_m,
    size_n,
    size_k,
    b_bias=None,
    c=None,
    g_idx=None,
    b_q_type=UINT4B8_ID,
):
    workspace = torch.empty(0, dtype=a.dtype, device=a.device)
    return _marlin_gemm(
        a=a,
        c=c,
        b_q_weight=b_q_weight,
        b_bias=b_bias,
        b_scales=b_scales,
        a_scales=None,
        global_scale=None,
        b_zeros=None,
        g_idx=g_idx,
        perm=None,
        workspace=workspace,
        b_q_type=b_q_type,
        size_m=size_m,
        size_n=size_n,
        size_k=size_k,
    )


# Batch size
_marlin_gemm_ms = [1, 16, 48, 128]
_marlin_gemm_ns = [256, 512]
_marlin_gemm_ks = [256, 512]
_marlin_gemm_shapes = list(product(_marlin_gemm_ms, _marlin_gemm_ns, _marlin_gemm_ks))
if cfg.QUICK_MODE:
    _marlin_gemm_shapes = random.sample(_marlin_gemm_shapes, 8)


@pytest.mark.marlin_gemm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", _marlin_gemm_shapes)
@pytest.mark.parametrize("dtype,atol", [(torch.float16, 5e-3), (torch.bfloat16, 5e-2)])
def test_marlin_gemm(shape, dtype, atol):
    size_m, size_n, size_k = shape
    device = flaggems_vllm.device
    a, b_q_weight, b_scales, _, ref = _make_inputs(
        size_m, size_n, size_k, dtype, device
    )
    ref = utils.to_reference(ref)

    out = _run_marlin_gemm(a, b_q_weight, b_scales, size_m, size_n, size_k)

    assert out.shape == (size_m, size_n)
    utils.gems_assert_close(out, ref, dtype, atol=atol)


@pytest.mark.marlin_gemm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_marlin_gemm_with_bias():
    device = flaggems_vllm.device
    a, b_q_weight, b_scales, b_bias, ref = _make_inputs(
        32, 256, 256, torch.float16, device, with_bias=True
    )
    ref = utils.to_reference(ref)

    out = _run_marlin_gemm(a, b_q_weight, b_scales, 32, 256, 256, b_bias=b_bias)

    utils.gems_assert_close(out, ref, torch.float16, atol=5e-3)


@pytest.mark.marlin_gemm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_marlin_gemm_out_buffer():
    device = flaggems_vllm.device
    a, b_q_weight, b_scales, _, ref = _make_inputs(16, 256, 256, torch.float16, device)
    ref = utils.to_reference(ref)
    c = torch.empty((16, 256), dtype=torch.float16, device=device)

    out = _run_marlin_gemm(a, b_q_weight, b_scales, 16, 256, 256, c=c)

    assert out is c
    utils.gems_assert_close(out, ref, torch.float16, atol=5e-3)


@pytest.mark.marlin_gemm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_marlin_gemm_unsupported_quant_type():
    device = flaggems_vllm.device
    a, b_q_weight, b_scales, _, _ = _make_inputs(16, 256, 256, torch.float16, device)
    with pytest.raises(NotImplementedError):
        _run_marlin_gemm(a, b_q_weight, b_scales, 16, 256, 256, b_q_type=UINT4B8_ID + 1)


@pytest.mark.marlin_gemm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_marlin_gemm_unsupported_act_order():
    device = flaggems_vllm.device
    a, b_q_weight, b_scales, _, _ = _make_inputs(16, 256, 256, torch.float16, device)
    g_idx = torch.zeros(256, dtype=torch.int32, device=device)
    with pytest.raises(NotImplementedError):
        _run_marlin_gemm(a, b_q_weight, b_scales, 16, 256, 256, g_idx=g_idx)


@pytest.mark.marlin_gemm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(1, 320, 896), (3, 192, 640), (33, 192, 384)])
@pytest.mark.parametrize("dtype,atol", [(torch.float16, 5e-3), (torch.bfloat16, 5e-2)])
def test_marlin_gemm_odd_group_count_with_bias_and_out(shape, dtype, atol):
    size_m, size_n, size_k = shape
    device = flaggems_vllm.device
    a, b_q_weight, b_scales, b_bias, ref = _make_inputs(
        size_m, size_n, size_k, dtype, device, with_bias=True
    )
    ref = utils.to_reference(ref)
    c = torch.empty((size_m, size_n), dtype=dtype, device=device)

    out = _run_marlin_gemm(
        a, b_q_weight, b_scales, size_m, size_n, size_k, b_bias=b_bias, c=c
    )

    assert out is c
    utils.gems_assert_close(out, ref, dtype, atol=atol)


def _marlin_quantize_compat(helpers, w, quant_type, group_size):
    params = inspect.signature(helpers.marlin_quantize).parameters
    if "act_order" in params:
        return helpers.marlin_quantize(w, quant_type, group_size, False)
    return helpers.marlin_quantize(w, quant_type, group_size)


@pytest.fixture
def vllm_marlin_helpers():
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.quantization.utils import (
        marlin_utils,
        marlin_utils_test,
    )

    from baseline.marlin_gemm import native

    native_op = native()
    if native_op is None or not hasattr(torch.ops._C, "marlin_gemm"):
        native_op = None
    return native_op, marlin_utils, marlin_utils_test


def _make_gptq_inputs(
    w, quant_type, group_size, helpers, marlin_utils, permutation=None
):
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        quantize_weights,
    )

    full_k, n = w.shape
    ref, codes, scales, _ = quantize_weights(w, quant_type, group_size)
    g_idx = perm = None
    if permutation is not None:
        # Assign group IDs before shuffling K. Sorting a local shard can leave
        # uneven group sizes while the scales still cover the full K dimension.
        g_idx = permutation // group_size
        order = torch.argsort(g_idx)
        ref = ref[permutation].contiguous()
        codes = codes[permutation[order]].contiguous()
        g_idx = g_idx[order].to(torch.int32).contiguous()
        perm = order.to(torch.int32).contiguous()
    weights = helpers.marlin_weights(
        codes, codes.shape[0], n, 4, helpers.get_weight_perm(4)
    )
    scales = marlin_utils.marlin_permute_scales(scales, full_k, n, group_size)
    return ref, weights, scales, g_idx, perm


@pytest.mark.marlin_gemm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "scheme,group_size,shape,act_order,is_k_full",
    [
        ("gptq", -1, (1, 64, 128), False, True),
        ("awq", -1, (3, 128, 256), False, True),
        ("gptq", 32, (3, 256, 256), True, False),
        ("awq", 32, (3, 256, 256), False, True),
        ("gptq", 64, (17, 256, 256), False, True),
        ("awq", 64, (17, 256, 256), False, True),
        ("gptq", 128, (1, 256, 384), False, True),
        ("awq", 128, (1, 256, 384), False, True),
        ("gptq", 128, (17, 512, 1024), True, True),
        ("awq", 128, (17, 512, 1024), False, True),
    ],
)
def test_marlin_gemm_vllm_int4(
    vllm_marlin_helpers, dtype, scheme, group_size, shape, act_order, is_k_full
):
    from vllm.scalar_type import scalar_types

    native, marlin_utils, fixtures = vllm_marlin_helpers
    m, n, k = shape
    a = torch.randn((m, k + 16), device="cuda", dtype=dtype)[:, 8 : k + 8]
    w = torch.randn((k, n), device=a.device, dtype=dtype)
    bias = torch.randn(n, device=a.device, dtype=dtype)
    if scheme == "gptq":
        quant_type = scalar_types.uint4b8
        permutation = torch.randperm(k, device=w.device) if act_order else None
        w_ref, weights, scales, g_idx, perm = _make_gptq_inputs(
            w, quant_type, group_size, fixtures, marlin_utils, permutation
        )
        zeros = None
    else:
        quant_type = scalar_types.uint4
        w_ref, weights, scales, zeros = fixtures.awq_marlin_quantize(
            w, quant_type, group_size
        )
        g_idx = perm = None

    out = torch.empty((m, n), dtype=dtype, device=a.device)
    kwargs = dict(
        a=a,
        b_q_weight=weights,
        b_bias=marlin_utils.marlin_permute_bias(bias),
        b_scales=scales,
        a_scales=None,
        global_scale=None,
        b_zeros=zeros,
        workspace=marlin_utils.marlin_make_workspace_new(a.device),
        b_q_type=quant_type,
        size_m=m,
        size_n=n,
        size_k=k,
        use_fp32_reduce=True,
    )
    # vLLM 0.32 presents activations in weight order to the GEMM.
    native_a = a[:, perm.long()].contiguous() if act_order else a
    native_kwargs = dict(kwargs, a=native_a)
    # A native caller passes the same kwargs, with no layout switch.
    actual = flaggems_vllm.marlin_gemm(c=out, **native_kwargs)
    assert actual is out
    dense_ref = a @ w_ref + bias
    comparisons = [(actual, dense_ref)]
    if native is not None:
        expected = native(c=None, **native_kwargs)
        comparisons.append((actual, expected))
    if act_order:
        internal = _marlin_gemm(
            c=None,
            g_idx=g_idx,
            perm=perm,
            is_k_full=is_k_full,
            weight_layout="vllm",
            **kwargs,
        )
        comparisons.append((internal, dense_ref))
    for result, ref in comparisons:
        error = (result.float() - ref.float()).abs().mean() / ref.float().abs().mean()
        assert error.item() < 0.04  # Match the vLLM Marlin test tolerance.


@pytest.mark.marlin_gemm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_marlin_gemm_vllm_gptq_partial_groups(vllm_marlin_helpers, dtype):
    from vllm.scalar_type import scalar_types

    _, marlin_utils, fixtures = vllm_marlin_helpers
    m, n, k = 3, 256, 256
    full_k, group_size = 384, 128
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn((m, k), device="cuda", dtype=dtype, generator=generator)
    w = torch.randn((full_k, n), device=a.device, dtype=dtype, generator=generator)
    quant_type = scalar_types.uint4b8
    permutation = torch.randperm(full_k, generator=torch.Generator().manual_seed(1))
    ref_w, weights, scales, local_groups, perm = _make_gptq_inputs(
        w, quant_type, group_size, fixtures, marlin_utils, permutation[:k].to(w.device)
    )
    kwargs = dict(
        a=a,
        c=None,
        b_q_weight=weights,
        b_bias=None,
        b_scales=scales,
        a_scales=None,
        global_scale=None,
        b_zeros=None,
        g_idx=local_groups,
        perm=perm,
        workspace=marlin_utils.marlin_make_workspace_new(a.device),
        b_q_type=quant_type,
        size_m=m,
        size_n=n,
        size_k=k,
        is_k_full=False,
        use_fp32_reduce=True,
    )
    # A shard may have fewer local K rows than the original scale groups cover.
    # The dense reference handles each row independently on this irregular shard.
    actual = _marlin_gemm(**kwargs, weight_layout="vllm")
    rtol = 0.002 if dtype == torch.float16 else 0.016
    torch.testing.assert_close(actual, a @ ref_w, atol=0.002, rtol=rtol)


@pytest.mark.marlin_gemm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_marlin_gemm_vllm_positional_api(vllm_marlin_helpers):
    from vllm.scalar_type import scalar_types

    native, marlin_utils, fixtures = vllm_marlin_helpers
    if native is not None:
        actual_params = inspect.signature(marlin_gemm).parameters.values()
        native_params = inspect.signature(native).parameters.values()
        assert [(p.name, p.kind, p.default) for p in actual_params] == [
            (p.name, p.kind, p.default) for p in native_params
        ]

    k = n = 128
    a = torch.randn((1, k), dtype=torch.float16, device="cuda")
    w = torch.randn((k, n), dtype=a.dtype, device=a.device)
    quant_type = scalar_types.uint4b8
    w_ref, weights, scales, *_ = _marlin_quantize_compat(fixtures, w, quant_type, -1)
    make_empty = getattr(marlin_utils, "marlin_make_empty", None) or getattr(
        marlin_utils, "marlin_make_empty_g_idx"
    )
    zeros = make_empty(a.device)
    workspace = marlin_utils.marlin_make_workspace_new(a.device)
    args = (weights, None, scales, None, None, zeros, workspace, quant_type)
    options = (False, True, False)
    actual = flaggems_vllm.marlin_gemm(a, None, *args, 1, n, k, *options)
    expected = (
        native(a, None, *args, 1, n, k, *options) if native is not None else a @ w_ref
    )
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.005)

    empty = a[:0]
    output = flaggems_vllm.marlin_gemm(empty, None, *args, 0, n, k, *options)
    assert output.shape == (0, n) and output.dtype == a.dtype

    with pytest.raises(ValueError, match="output must not share storage"):
        flaggems_vllm.marlin_gemm(a, a, *args, 1, n, k, *options)
