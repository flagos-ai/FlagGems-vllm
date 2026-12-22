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
"""Functional accuracy & guard tests for ``flaggems_vllm.chunk_gla_fwd_o_gk``."""

import itertools
import sys
from typing import Optional, Sequence, Tuple

import pytest
import torch

import flaggems_vllm
from baseline import chunk_gla_fwd_o_gk as workload

# Upstream vLLM's Triton KDA kernel is only used as a reference on NVIDIA
# (matching test_recompute_w_u_fwd.py / test_chunk_kda.py): on Ascend it
# targets CUDA rather than NPU, and on non-NVIDIA backends its autotuned dense
# path can miscompile.
_NATIVE_OP = (
    workload.native(vendor=flaggems_vllm.vendor_name)
    if flaggems_vllm.vendor_name == "nvidia"
    else None
)


def build_inputs(
    lengths: Sequence[int],
    H: int,
    K: int,
    V: int,
    BT: int,
    dtype: torch.dtype,
    *,
    a_dtype: Optional[torch.dtype] = None,
    varlen: bool,
    pass_chunk_indices: bool,
    h_5d: bool = False,
    device: Optional[str] = None,
    seed: int = 20261201,
) -> Tuple[tuple, dict]:
    dev = device or flaggems_vllm.device
    torch.manual_seed(seed)
    T = sum(lengths)
    q = torch.randn(1, T, H, K, device=dev, dtype=dtype) * 0.2
    v = torch.randn(1, T, H, V, device=dev, dtype=dtype) * 0.2
    g = -torch.rand(1, T, H, K, device=dev, dtype=torch.float32) * 0.5
    A = torch.randn(1, T, H, BT, device=dev, dtype=a_dtype or dtype) * 0.05
    o = torch.empty_like(v)

    cu_seqlens = None
    chunk_indices = None
    if varlen:
        cu_seqlens = torch.tensor(
            [0, *itertools.accumulate(lengths)], device=dev, dtype=torch.int32
        )
        pairs = [
            (seq_id, local_idx)
            for seq_id, length in enumerate(lengths)
            for local_idx in range((length + BT - 1) // BT)
        ]
        NT = len(pairs)
        if pass_chunk_indices:
            chunk_indices = torch.tensor(pairs, device=dev, dtype=torch.int64).reshape(
                -1, 2
            )
        else:
            # When chunk_indices is omitted, h must cover max padded NT.
            NT = max(NT, (T + BT - 1) // BT + len(lengths) - 1) if T else 0
    else:
        NT = (T + BT - 1) // BT if T else 0

    h_shape = (1, NT, H, V, K) if h_5d else (NT, H, V, K)
    h = torch.randn(*h_shape, device=dev, dtype=dtype) * 0.1
    scale = K**-0.5
    return (q, v, g, A, h, o, scale), dict(
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=BT
    )


def reference_chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    scale: float,
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact CPU FP32 reference matching vLLM KDA rounding points."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    q_c, v_c = q.cpu(), v.cpu()
    g_c, a_c = g.cpu().float(), A.cpu().float()
    h_c = h.cpu().reshape(-1, H, V, K).float()
    o = torch.empty_like(v_c)
    if not T:
        return o

    chunk_idx = 0
    for batch in range(B):
        seqs = (
            [(0, T)]
            if cu_seqlens is None
            else [
                (int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item()))
                for i in range(cu_seqlens.numel() - 1)
            ]
        )
        for bos, eos in seqs:
            for s in range(bos, eos, BT):
                e = min(s + BT, eos)
                L = e - s
                qt = q_c[batch, s:e].transpose(0, 1).float()
                gt = g_c[batch, s:e].transpose(0, 1)
                vt = v_c[batch, s:e].transpose(0, 1).float()
                at = torch.tril(a_c[batch, s:e, :, :L].transpose(0, 1)).to(v_c.dtype)
                qg = ((qt * scale).to(q_c.dtype).float() * torch.exp2(gt)).to(q_c.dtype)
                ht = h_c[chunk_idx]
                out = torch.bmm(qg.float(), ht.transpose(-1, -2)) + torch.bmm(
                    at.float(), vt
                )
                o[batch, s:e] = out.transpose(0, 1).to(v_c.dtype)
                chunk_idx += 1
    return o


def _check_close(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype):
    act = actual.detach().cpu().float()
    exp = expected.detach().cpu().float()
    assert torch.isfinite(act).all(), "output contains non-finite values"
    rel = (act - exp).norm() / exp.norm().clamp_min(1e-6)
    tol = 5e-3 if dtype == torch.bfloat16 else 2e-3
    assert rel.item() < tol, f"relative L2 error {rel.item():.6f} >= {tol}"


_QUICK_SHAPES = {
    ((128,), 32, 128, 128, 64, False, False, False),
    ((4, 19), 64, 128, 128, 64, True, True, True),
    ((1024,), 32, 128, 128, 64, False, False, True),
    ((130,), 6, 64, 64, 64, False, False, False),
}


@pytest.mark.chunk_gla_fwd_o_gk
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "lengths,H,K,V,BT,varlen,pass_idx,a_fp32",
    [
        ((128,), 32, 128, 128, 64, False, False, False),
        ((191,), 64, 128, 128, 64, True, True, True),
        ((4, 19), 64, 128, 128, 64, True, True, True),
        ((4, 19), 64, 128, 128, 64, True, False, False),
        ((0, 63, 128, 0, 29), 32, 128, 128, 64, True, True, True),
        ((64, 127, 257), 32, 128, 128, 64, True, True, True),
        ((1024,), 32, 128, 128, 64, False, False, True),
        ((130,), 6, 64, 64, 64, False, False, False),
    ],
)
def test_chunk_gla_fwd_o_gk_accuracy(
    request, lengths, H, K, V, BT, varlen, pass_idx, a_fp32, dtype
):
    if request.config.getoption("--quick", default=False):
        key = (lengths, H, K, V, BT, varlen, pass_idx, a_fp32)
        if dtype != torch.bfloat16 or key not in _QUICK_SHAPES:
            pytest.skip("quick mode")
    args, kwargs = build_inputs(
        lengths,
        H,
        K,
        V,
        BT,
        dtype,
        a_dtype=torch.float32 if a_fp32 else dtype,
        varlen=varlen,
        pass_chunk_indices=pass_idx,
    )
    q, v, g, A, h, o, scale = args
    use_cpu_ref = request.config.getoption("--ref", default=None) == "cpu"
    # Upstream vLLM produces non-finite outputs on zero-length varlen segments.
    use_native_ref = (
        _NATIVE_OP is not None
        and not use_cpu_ref
        and all(length > 0 for length in lengths)
    )
    if use_native_ref:
        ref_o = torch.empty_like(v)
        ref = _NATIVE_OP(q, v, g, A, h, ref_o, scale, **kwargs)
        if ref is None:
            ref = ref_o
    else:
        ref = reference_chunk_gla_fwd_o_gk(
            q, v, g, A, h, scale, cu_seqlens=kwargs["cu_seqlens"], chunk_size=BT
        )
    out = flaggems_vllm.chunk_gla_fwd_o_gk(*args, **kwargs)
    assert out is o
    _check_close(out, ref, dtype)


@pytest.mark.chunk_gla_fwd_o_gk
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_chunk_gla_fwd_o_gk_ascend_l2_bypass_toggle(monkeypatch, dtype):
    if flaggems_vllm.vendor_name != "ascend":
        pytest.skip("Ascend-only L2-bypass toggle check")
    args, kwargs = build_inputs(
        (1024,),
        32,
        128,
        128,
        64,
        dtype,
        a_dtype=torch.float32,
        varlen=False,
        pass_chunk_indices=False,
    )
    q, v, g, A, h, o_off, scale = args
    monkeypatch.setenv("FLAGGEMS_GLA_O_L2_BYPASS", "0")
    flaggems_vllm.chunk_gla_fwd_o_gk(q, v, g, A, h, o_off, scale, **kwargs)
    for mode in ("1", "runtime", "native"):
        o_on = torch.empty_like(o_off)
        monkeypatch.setenv("FLAGGEMS_GLA_O_L2_BYPASS", mode)
        out = flaggems_vllm.chunk_gla_fwd_o_gk(q, v, g, A, h, o_on, scale, **kwargs)
        assert out is o_on
        assert torch.equal(o_on, o_off)


@pytest.mark.chunk_gla_fwd_o_gk
def test_chunk_gla_fwd_o_gk_ascend_native_l2_fallback(monkeypatch):
    if flaggems_vllm.vendor_name != "ascend":
        pytest.skip("Ascend-only native L2-bypass fallback check")
    impl_mod = sys.modules.get(flaggems_vllm.chunk_gla_fwd_o_gk.__module__)
    if impl_mod is None or not getattr(impl_mod, "_HAS_ASCEND_TLE_CV", False):
        pytest.skip("Ascend TLE CV fast path unavailable in this Triton build")

    args, kwargs = build_inputs(
        (1024,),
        32,
        128,
        128,
        64,
        torch.bfloat16,
        a_dtype=torch.float32,
        varlen=False,
        pass_chunk_indices=False,
    )
    q, v, g, A, h, o_off, scale = args
    monkeypatch.setenv("FLAGGEMS_GLA_O_L2_BYPASS", "0")
    flaggems_vllm.chunk_gla_fwd_o_gk(q, v, g, A, h, o_off, scale, **kwargs)

    already_native = impl_mod._triton_supports_l2_disable()
    monkeypatch.setattr(impl_mod, "_NATIVE_L2_DISABLE_FAILED", set())
    monkeypatch.setattr(impl_mod, "_triton_supports_l2_disable", lambda: True)
    if already_native:
        orig_launch = impl_mod._launch_ascend_4h

        def _failing_native(*largs, **lkwargs):
            if lkwargs.get("use_native_l2_disable"):
                raise RuntimeError("simulated .l2_disable compile failure")
            return orig_launch(*largs, **lkwargs)

        monkeypatch.setattr(impl_mod, "_launch_ascend_4h", _failing_native)

    o_fb = torch.empty_like(o_off)
    monkeypatch.setenv("FLAGGEMS_GLA_O_L2_BYPASS", "auto")
    out = flaggems_vllm.chunk_gla_fwd_o_gk(q, v, g, A, h, o_fb, scale, **kwargs)
    assert out is o_fb
    assert len(impl_mod._NATIVE_L2_DISABLE_FAILED) == 1
    assert torch.equal(o_fb, o_off)


@pytest.mark.chunk_gla_fwd_o_gk
def test_chunk_gla_fwd_o_gk_empty_5d_and_guards():
    dev = flaggems_vllm.device
    # 5D state h support
    args, kwargs = build_inputs(
        (128,),
        32,
        128,
        128,
        64,
        torch.bfloat16,
        varlen=False,
        pass_chunk_indices=False,
        h_5d=True,
    )
    q, v, g, A, h, o, scale = args
    ref = reference_chunk_gla_fwd_o_gk(q, v, g, A, h, scale, chunk_size=64)
    out = flaggems_vllm.chunk_gla_fwd_o_gk(*args, **kwargs)
    assert out is o
    _check_close(out, ref, torch.bfloat16)

    # Empty T=0
    q0 = torch.empty(1, 0, 32, 128, device=dev, dtype=torch.bfloat16)
    v0 = torch.empty_like(q0)
    g0 = torch.empty(1, 0, 32, 128, device=dev, dtype=torch.float32)
    A0 = torch.empty(1, 0, 32, 64, device=dev, dtype=torch.float32)
    h0 = torch.empty(0, 32, 128, 128, device=dev, dtype=torch.bfloat16)
    o0 = torch.empty_like(v0)
    assert flaggems_vllm.chunk_gla_fwd_o_gk(q0, v0, g0, A0, h0, o0, 128**-0.5) is o0

    # Alias overlap guard
    with pytest.raises(ValueError):
        flaggems_vllm.chunk_gla_fwd_o_gk(q, v, g, A, h, v, scale, **kwargs)
