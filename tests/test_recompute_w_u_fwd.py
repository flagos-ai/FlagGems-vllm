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
"""Functional accuracy & guard tests for ``flaggems_vllm.recompute_w_u_fwd``."""

import itertools
import sys
from typing import Optional, Sequence, Tuple

import pytest
import torch

import flaggems_vllm
from baseline import recompute_w_u_fwd as workload

# Upstream vLLM's Triton KDA kernel is only used as a reference on NVIDIA
# (matching test_chunk_kda.py / test_mamba_mixer2.py): on Ascend it targets
# CUDA rather than NPU, and on non-NVIDIA backends its autotuned dense path
# can miscompile.
_NATIVE_OP = workload.native() if flaggems_vllm.vendor_name == "nvidia" else None


def build_inputs(
    lengths: Sequence[int],
    H: int,
    K: int,
    V: int,
    BT: int,
    dtype: torch.dtype,
    *,
    varlen: bool,
    pass_chunk_indices: bool,
    device: Optional[str] = None,
    seed: int = 20261125,
) -> Tuple[tuple, dict]:
    dev = device or flaggems_vllm.device
    torch.manual_seed(seed)
    T = sum(lengths)
    k = torch.randn(1, T, H, K, device=dev, dtype=dtype) * 0.2
    v = torch.randn(1, T, H, V, device=dev, dtype=dtype) * 0.2
    beta = torch.rand(1, T, H, device=dev, dtype=dtype) * 0.5
    A = torch.randn(1, T, H, BT, device=dev, dtype=dtype) * 0.05
    gk = -torch.rand(1, T, H, K, device=dev, dtype=torch.float32) * 0.5

    cu_seqlens = None
    chunk_indices = None
    if varlen:
        cu_seqlens = torch.tensor(
            [0, *itertools.accumulate(lengths)], device=dev, dtype=torch.int32
        )
        if pass_chunk_indices:
            pairs = []
            for seq_id, length in enumerate(lengths):
                for local_idx in range((length + BT - 1) // BT):
                    pairs.append((seq_id, local_idx))
            chunk_indices = torch.tensor(pairs, device=dev, dtype=torch.int64).reshape(
                -1, 2
            )
    return (k, v, beta, A), dict(
        gk=gk, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )


def reference_recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    *,
    gk: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
    """Exact CPU FP32 reference matching vLLM KDA rounding points."""
    _ = chunk_indices
    B, T, _H, _K = k.shape
    BT = A.shape[-1]
    k_c, v_c = k.cpu(), v.cpu()
    b_c, a_c, g_c = beta.cpu(), A.cpu(), gk.cpu().float()

    w = torch.empty_like(k_c)
    u = torch.empty_like(v_c)
    kg = torch.empty_like(k_c)
    if not T:
        return w, u, None, kg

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
                kt = k_c[batch, s:e].float()
                vt = v_c[batch, s:e].float()
                gt = g_c[batch, s:e]
                bt = b_c[batch, s:e].float().unsqueeze(-1)
                at = a_c[batch, s:e, :, :L].float().permute(1, 0, 2)
                vb = (vt * bt).to(v_c.dtype).float().permute(1, 0, 2)
                kb = (kt * bt * torch.exp2(gt)).to(k_c.dtype).float().permute(1, 0, 2)
                u[batch, s:e] = torch.bmm(at, vb).permute(1, 0, 2).to(v_c.dtype)
                w[batch, s:e] = torch.bmm(at, kb).permute(1, 0, 2).to(k_c.dtype)
                kg[batch, s:e] = (kt * torch.exp2(gt[-1:] - gt)).to(k_c.dtype)
    return w, u, None, kg


def _check_close(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype):
    act = actual.detach().cpu().float()
    exp = expected.detach().cpu().float()
    assert torch.isfinite(act).all(), "output contains non-finite values"
    rel = (act - exp).norm() / exp.norm().clamp_min(1e-6)
    tol = 5e-3 if dtype == torch.bfloat16 else 2e-3
    assert rel.item() < tol, f"relative L2 error {rel.item():.6f} >= {tol}"


_QUICK_SHAPES = {
    ((128,), 32, 128, 128, 64, False, False),
    ((4, 19), 64, 128, 128, 64, True, False),
    ((1024,), 32, 128, 128, 64, False, False),
    ((130,), 6, 64, 64, 64, False, False),
}


@pytest.mark.recompute_w_u_fwd
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "lengths,H,K,V,BT,varlen,pass_idx",
    [
        ((128,), 32, 128, 128, 64, False, False),
        ((191,), 64, 128, 128, 64, True, True),
        ((4, 19), 64, 128, 128, 64, True, False),
        ((0, 63, 128, 0, 29), 32, 128, 128, 64, True, False),
        ((64, 127, 257), 32, 128, 128, 64, True, True),
        ((1024,), 32, 128, 128, 64, False, False),
        ((130,), 6, 64, 64, 64, False, False),
    ],
)
def test_recompute_w_u_fwd_accuracy(
    request, lengths, H, K, V, BT, varlen, pass_idx, dtype
):
    if request.config.getoption("--quick", default=False):
        key = (lengths, H, K, V, BT, varlen, pass_idx)
        if dtype != torch.bfloat16 or key not in _QUICK_SHAPES:
            pytest.skip("quick mode")
    args, kwargs = build_inputs(
        lengths, H, K, V, BT, dtype, varlen=varlen, pass_chunk_indices=pass_idx
    )
    use_cpu_ref = request.config.getoption("--ref", default=None) == "cpu"
    # Upstream vLLM produces non-finite outputs on zero-length varlen segments.
    use_native_ref = (
        _NATIVE_OP is not None
        and not use_cpu_ref
        and all(length > 0 for length in lengths)
    )
    if use_native_ref:
        ref_w, ref_u, ref_qg, ref_kg = _NATIVE_OP(*args, **kwargs)
        assert ref_qg is None
    else:
        ref_w, ref_u, _, ref_kg = reference_recompute_w_u_fwd(*args, **kwargs)
    out_w, out_u, out_qg, out_kg = flaggems_vllm.recompute_w_u_fwd(*args, **kwargs)
    assert out_qg is None
    _check_close(out_w, ref_w, dtype)
    _check_close(out_u, ref_u, dtype)
    _check_close(out_kg, ref_kg, dtype)


@pytest.mark.recompute_w_u_fwd
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_recompute_w_u_fwd_ascend_l2_bypass_toggle(monkeypatch, dtype):
    if flaggems_vllm.vendor_name != "ascend":
        pytest.skip("Ascend-only L2-bypass toggle check")
    args, kwargs = build_inputs(
        (1024,), 32, 128, 128, 64, dtype, varlen=False, pass_chunk_indices=False
    )
    monkeypatch.setenv("FLAGGEMS_RECOMPUTE_L2_BYPASS", "0")
    w_off, u_off, qg_off, kg_off = flaggems_vllm.recompute_w_u_fwd(*args, **kwargs)
    for mode in ("1", "runtime", "native"):
        monkeypatch.setenv("FLAGGEMS_RECOMPUTE_L2_BYPASS", mode)
        w_on, u_on, qg_on, kg_on = flaggems_vllm.recompute_w_u_fwd(*args, **kwargs)
        assert qg_off is None and qg_on is None
        assert torch.equal(w_on, w_off)
        assert torch.equal(u_on, u_off)
        assert torch.equal(kg_on, kg_off)


@pytest.mark.recompute_w_u_fwd
def test_recompute_w_u_fwd_ascend_native_l2_fallback(monkeypatch):
    if flaggems_vllm.vendor_name != "ascend":
        pytest.skip("Ascend-only native L2-bypass fallback check")
    impl_mod = sys.modules.get(flaggems_vllm.recompute_w_u_fwd.__module__)
    if impl_mod is None or not getattr(impl_mod, "_HAS_ASCEND_TLE_CV", False):
        pytest.skip("Ascend TLE CV fast path unavailable in this Triton build")

    args, kwargs = build_inputs(
        (1024,),
        32,
        128,
        128,
        64,
        torch.bfloat16,
        varlen=False,
        pass_chunk_indices=False,
    )
    monkeypatch.setenv("FLAGGEMS_RECOMPUTE_L2_BYPASS", "0")
    w_off, u_off, _, kg_off = flaggems_vllm.recompute_w_u_fwd(*args, **kwargs)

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

    monkeypatch.setenv("FLAGGEMS_RECOMPUTE_L2_BYPASS", "auto")
    w_fb, u_fb, qg_fb, kg_fb = flaggems_vllm.recompute_w_u_fwd(*args, **kwargs)
    assert qg_fb is None
    assert len(impl_mod._NATIVE_L2_DISABLE_FAILED) == 1
    assert torch.equal(w_fb, w_off)
    assert torch.equal(u_fb, u_off)
    assert torch.equal(kg_fb, kg_off)


@pytest.mark.recompute_w_u_fwd
def test_recompute_w_u_fwd_empty_and_guards():
    dev = flaggems_vllm.device
    k = torch.empty(1, 0, 32, 128, device=dev, dtype=torch.bfloat16)
    v = torch.empty_like(k)
    beta = torch.empty(1, 0, 32, device=dev, dtype=torch.bfloat16)
    A = torch.empty(1, 0, 32, 64, device=dev, dtype=torch.bfloat16)
    gk = torch.empty(1, 0, 32, 128, device=dev, dtype=torch.float32)
    w, u, qg, kg = flaggems_vllm.recompute_w_u_fwd(k, v, beta, A, gk=gk)
    assert qg is None
    assert w.shape == k.shape and u.shape == v.shape and kg.shape == k.shape

    with pytest.raises(NotImplementedError):
        flaggems_vllm.recompute_w_u_fwd(k, v, beta, A, gk=None)
