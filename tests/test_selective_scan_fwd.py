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

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils

try:
    import vllm._custom_ops  # noqa: F401

    _HAS_NATIVE_SELECTIVE_SCAN = torch._C._dispatch_has_kernel_for_dispatch_key(
        "_C::selective_scan_fwd", "CUDA"
    )
except (ImportError, RuntimeError):
    _HAS_NATIVE_SELECTIVE_SCAN = False


def _scan_seq(state, uf, df, Af, Bf, Cf, Df, bf, softplus, st, en):
    """Run the recurrence over tokens st..en of a (dim, T) layout.

    Returns (out, state): out has shape (dim, en - st) in float32.
    """
    dim, dstate = state.shape
    out = torch.zeros(dim, en - st, device=state.device, dtype=torch.float32)
    for i, t in enumerate(range(st, en)):
        dt = df[:, t] + (bf if bf is not None else 0.0)
        if softplus:
            dt = torch.where(dt <= 20.0, torch.log1p(torch.exp(dt)), dt)
        u_t = uf[:, t]
        b_t = Bf[0, :, t]
        c_t = Cf[0, :, t]
        state = (
            state * torch.exp(dt[:, None] * Af)
            + (dt[:, None] * b_t[None, :]) * u_t[:, None]
        )
        y = (state * c_t[None, :]).sum(-1)
        if Df is not None:
            y = y + Df * u_t
        out[:, i] = y
    return out, state


def _reference_scan(u, delta, A, B, C, D, z, delta_bias, delta_softplus, qsl):
    """Reference for the uncached varlen (qsl given) / batched paths."""
    is_varlen = qsl is not None
    uf, df = u.float(), delta.float()
    Bf, Cf = B.float(), C.float()
    Af = A.float()
    Df = D.float() if D is not None else None
    bf = delta_bias.float() if delta_bias is not None else None
    zf = z.float() if z is not None else None
    out = torch.zeros_like(df)
    dstate = A.shape[1]

    if is_varlen:
        dim = u.shape[0]
        for s in range(qsl.numel() - 1):
            st, en = int(qsl[s]), int(qsl[s + 1])
            state = torch.zeros(dim, dstate, device=u.device, dtype=torch.float32)
            o, _ = _scan_seq(state, uf, df, Af, Bf, Cf, Df, bf, delta_softplus, st, en)
            if zf is not None:
                o = o * torch.nn.functional.silu(zf[:, st:en])
            out[:, st:en] = o
    else:
        batch, dim, seqlen = u.shape
        for b in range(batch):
            state = torch.zeros(dim, dstate, device=u.device, dtype=torch.float32)
            o, _ = _scan_seq(
                state,
                uf[b],
                df[b],
                Af,
                Bf[b],
                Cf[b],
                Df,
                bf,
                delta_softplus,
                0,
                seqlen,
            )
            if zf is not None:
                o = o * torch.nn.functional.silu(zf[b])
            out[b] = o
    return out


def _tol(dtype):
    return (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)


def _make_inputs(device, dtype, batch, dim, dstate, seqlen, has_z):
    torch.manual_seed(0)
    u = torch.randn(batch, dim, seqlen, device=device, dtype=dtype)
    delta = torch.randn(batch, dim, seqlen, device=device, dtype=dtype) * 0.05
    A = -torch.rand(dim, dstate, device=device, dtype=torch.float32) * 0.5 - 0.05
    B = torch.randn(batch, 1, dstate, seqlen, device=device, dtype=dtype)
    C = torch.randn(batch, 1, dstate, seqlen, device=device, dtype=dtype)
    D = torch.randn(dim, device=device, dtype=dtype)
    z = torch.randn(batch, dim, seqlen, device=device, dtype=dtype) if has_z else None
    bias = torch.randn(dim, device=device, dtype=dtype) * 0.05
    return u, delta, A, B, C, D, z, bias


@pytest.mark.selective_scan_fwd
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("has_z", [False, True])
@pytest.mark.parametrize("softplus", [False, True])
def test_selective_scan_fwd_varlen(dtype, has_z, softplus):
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    dim, dstate, total = 256, 16, 64
    qsl = torch.tensor([0, 16, 40, 64], dtype=torch.int32, device=device)
    u = torch.randn(dim, total, device=device, dtype=dtype)
    delta = torch.randn(dim, total, device=device, dtype=dtype) * 0.05
    A = -torch.rand(dim, dstate, device=device, dtype=torch.float32) * 0.5 - 0.05
    B = torch.randn(1, dstate, total, device=device, dtype=dtype)
    C = torch.randn(1, dstate, total, device=device, dtype=dtype)
    D = torch.randn(dim, device=device, dtype=dtype)
    z = torch.randn(dim, total, device=device, dtype=dtype) if has_z else None
    bias = torch.randn(dim, device=device, dtype=dtype) * 0.05
    ref = _reference_scan(u, delta, A, B, C, D, z, bias, softplus, qsl)

    delta_w = delta.clone()
    z_w = z.clone() if z is not None else None
    flaggems_vllm.selective_scan_fwd(u, delta_w, A, B, C, D, z_w, bias, softplus, qsl)
    got = z_w if has_z else delta_w
    atol, rtol = _tol(dtype)
    utils.gems_assert_close(got.float(), ref, torch.float32, atol=atol, rtol=rtol)


@pytest.mark.selective_scan_fwd
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("has_z", [False, True])
def test_selective_scan_fwd_batched(dtype, has_z):
    device = torch.device("cuda:0")
    batch, dim, dstate, seqlen = 2, 128, 16, 32
    u, delta, A, B, C, D, z, bias = _make_inputs(
        device, dtype, batch, dim, dstate, seqlen, has_z
    )
    ref = _reference_scan(u, delta, A, B, C, D, z, bias, True, None)
    delta_w = delta.clone()
    z_w = z.clone() if z is not None else None
    flaggems_vllm.selective_scan_fwd(u, delta_w, A, B, C, D, z_w, bias, True, None)
    got = z_w if has_z else delta_w
    atol, rtol = _tol(dtype)
    utils.gems_assert_close(got.float(), ref, torch.float32, atol=atol, rtol=rtol)


@pytest.mark.selective_scan_fwd
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_selective_scan_fwd_paged_state(dtype):
    """cache_indices + ssm_states: initial state read, final state written back."""
    device = torch.device("cuda:0")
    batch, dim, dstate, seqlen = 2, 64, 8, 16
    null_block = 0
    u, delta, A, B, C, D, z, bias = _make_inputs(
        device, dtype, batch, dim, dstate, seqlen, False
    )
    cache_indices = torch.tensor([1, 2], dtype=torch.int32, device=device)
    ssm_states = torch.zeros(batch + 1, dim, dstate, device=device, dtype=torch.float32)
    ssm_states[1] = torch.randn(dim, dstate, device=device) * 0.1
    ssm_before = ssm_states.clone()
    init = torch.tensor([True, False], device=device)

    uf, df = u.float(), delta.float()
    Af, Bf, Cf = A.float(), B.float(), C.float()
    Df, bf = D.float(), bias.float()
    ref_out = torch.zeros_like(df)
    ref_state = ssm_before.clone()
    for b in range(batch):
        slot = int(cache_indices[b])
        state = (
            ssm_before[slot].clone()
            if bool(init[b])
            else torch.zeros(dim, dstate, device=device, dtype=torch.float32)
        )
        o, state = _scan_seq(
            state, uf[b], df[b], Af, Bf[b], Cf[b], Df, bf, True, 0, seqlen
        )
        ref_out[b] = o
        ref_state[slot] = state

    delta_w = delta.clone()
    flaggems_vllm.selective_scan_fwd(
        u,
        delta_w,
        A,
        B,
        C,
        D,
        None,
        bias,
        True,
        None,
        cache_indices=cache_indices,
        has_initial_state=init,
        ssm_states=ssm_states,
        null_block_id=null_block,
    )
    atol, rtol = _tol(dtype)
    utils.gems_assert_close(
        delta_w.float(), ref_out, torch.float32, atol=atol, rtol=rtol
    )
    utils.gems_assert_close(
        ssm_states[1:].float(), ref_state[1:], torch.float32, atol=2e-2, rtol=2e-2
    )
    utils.gems_assert_equal(ssm_states[null_block], ssm_before[null_block])


@pytest.mark.selective_scan_fwd
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_selective_scan_fwd_apc_chunked(dtype):
    """APC mode: chunked sequence writes one state per block boundary."""
    device = torch.device("cuda:0")
    dim, dstate = 32, 8
    block_size = 4
    total = 7
    cu_chunk_seqlen = torch.tensor([0, 4, 7], dtype=torch.int32, device=device)
    last_chunk_indices = torch.tensor([1], dtype=torch.int32, device=device)
    block_idx_first = torch.tensor([1], dtype=torch.int32, device=device)
    block_idx_last = torch.tensor([2], dtype=torch.int32, device=device)
    initial_state_idx = torch.tensor([0], dtype=torch.int32, device=device)
    cache_indices = torch.tensor([[1, 2, 3]], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, total], dtype=torch.int32, device=device)

    u = torch.randn(dim, total, device=device, dtype=dtype)
    delta = torch.randn(dim, total, device=device, dtype=dtype) * 0.05
    A = -torch.rand(dim, dstate, device=device, dtype=torch.float32) * 0.5 - 0.05
    B = torch.randn(1, dstate, total, device=device, dtype=dtype)
    C = torch.randn(1, dstate, total, device=device, dtype=dtype)
    bias = torch.randn(dim, device=device, dtype=dtype) * 0.05
    ssm_states = torch.zeros(4, dim, dstate, device=device, dtype=torch.float32)
    ssm_states[1] = torch.randn(dim, dstate, device=device) * 0.1
    init = torch.tensor([True], device=device)

    uf, df = u.float(), delta.float()
    Af, Bf, Cf, bf = A.float(), B.float(), C.float(), bias.float()
    state = ssm_states[1].clone()
    ref_out = torch.zeros(dim, total, device=device)
    ref_state = ssm_states.clone()
    pos = 0
    for chunk_tokens, slot in ((4, 2), (3, 3)):
        o, state = _scan_seq(
            state, uf, df, Af, Bf, Cf, None, bf, True, pos, pos + chunk_tokens
        )
        ref_out[:, pos : pos + chunk_tokens] = o
        pos += chunk_tokens
        ref_state[slot] = state.clone()

    delta_w = delta.clone()
    flaggems_vllm.selective_scan_fwd(
        u,
        delta_w,
        A,
        B,
        C,
        None,
        None,
        bias,
        True,
        qsl,
        cache_indices=cache_indices,
        has_initial_state=init,
        ssm_states=ssm_states,
        null_block_id=0,
        block_size=block_size,
        block_idx_first_scheduled_token=block_idx_first,
        block_idx_last_scheduled_token=block_idx_last,
        initial_state_idx=initial_state_idx,
        cu_chunk_seqlen=cu_chunk_seqlen,
        last_chunk_indices=last_chunk_indices,
    )
    atol, rtol = _tol(dtype)
    utils.gems_assert_close(
        delta_w.float(), ref_out, torch.float32, atol=atol, rtol=rtol
    )
    utils.gems_assert_close(
        ssm_states[2].float(), ref_state[2], torch.float32, atol=2e-2, rtol=2e-2
    )
    utils.gems_assert_close(
        ssm_states[3].float(), ref_state[3], torch.float32, atol=2e-2, rtol=2e-2
    )


_LARGE_SHAPES = [
    (1, 4096, 16, 1024),
    (4, 2048, 16, 1024),
    (8, 2048, 16, 2048),
]


@pytest.mark.selective_scan_fwd
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("batch,dim,dstate,seqlen", _LARGE_SHAPES)
def test_selective_scan_fwd_large(batch, dim, dstate, seqlen, dtype):
    """Large shapes matching the benchmark grid."""
    device = torch.device("cuda:0")
    u, delta, A, B, C, D, z, bias = _make_inputs(
        device, dtype, batch, dim, dstate, seqlen, True
    )
    ref = _reference_scan(u, delta, A, B, C, D, z, bias, True, None)
    delta_w = delta.clone()
    z_w = z.clone()
    flaggems_vllm.selective_scan_fwd(u, delta_w, A, B, C, D, z_w, bias, True, None)
    atol, rtol = _tol(dtype)
    utils.gems_assert_close(z_w.float(), ref, torch.float32, atol=atol, rtol=rtol)


def _native_inputs(case, dtype, device):
    """Build identical inputs for the native op and the Triton op."""
    torch.manual_seed(0)
    if case == "varlen":
        dim, dstate, total = 256, 16, 96
        qsl = torch.tensor([0, 32, 96], dtype=torch.int32, device=device)
        u = torch.randn(dim, total, device=device, dtype=dtype)
        delta = torch.randn(dim, total, device=device, dtype=dtype) * 0.05
        A = -torch.rand(dim, dstate, device=device, dtype=torch.float32) * 0.5
        B = torch.randn(1, dstate, total, device=device, dtype=dtype)
        C = torch.randn(1, dstate, total, device=device, dtype=dtype)
        D = torch.randn(dim, device=device, dtype=torch.float32)
        z = torch.randn(dim, total, device=device, dtype=dtype)
        bias = torch.randn(dim, device=device, dtype=torch.float32) * 0.05
        ssm = torch.zeros(2, dim, dstate, device=device, dtype=torch.float32)
        extra = {}
    else:
        batch, dim, dstate, seqlen = 2, 256, 16, 64
        u = torch.randn(batch, dim, seqlen, device=device, dtype=dtype)
        delta = torch.randn(batch, dim, seqlen, device=device, dtype=dtype) * 0.05
        A = -torch.rand(dim, dstate, device=device, dtype=torch.float32) * 0.5
        B = torch.randn(batch, 1, dstate, seqlen, device=device, dtype=dtype)
        C = torch.randn(batch, 1, dstate, seqlen, device=device, dtype=dtype)
        D = torch.randn(dim, device=device, dtype=torch.float32)
        z = torch.randn(batch, dim, seqlen, device=device, dtype=dtype)
        bias = torch.randn(dim, device=device, dtype=torch.float32) * 0.05
        qsl = None
        if case == "paged":
            cache_indices = torch.tensor([1, 2], dtype=torch.int32, device=device)
            init = torch.tensor([True, False], device=device)
            ssm = torch.randn(3, dim, dstate, device=device) * 0.1
            ssm[0].zero_()
            extra = {"cache_indices": cache_indices, "has_initial_state": init}
        else:
            ssm = torch.zeros(batch, dim, dstate, device=device, dtype=torch.float32)
            extra = {}
    return u, delta, A, B, C, D, z, bias, qsl, ssm, extra


@pytest.mark.selective_scan_fwd
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(
    not _HAS_NATIVE_SELECTIVE_SCAN,
    reason="torch.ops._C.selective_scan_fwd is not available",
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("case", ["batched", "varlen", "paged"])
def test_selective_scan_fwd_native(dtype, case):
    """Compare against the native torch.ops._C.selective_scan_fwd kernel."""
    device = torch.device("cuda:0")
    u, delta, A, B, C, D, z, bias, qsl, ssm, extra = _native_inputs(case, dtype, device)
    cache_indices = extra.get("cache_indices")
    init = extra.get("has_initial_state")
    null_block = 0

    delta_n, z_n, ssm_n = delta.clone(), z.clone(), ssm.clone()
    torch.ops._C.selective_scan_fwd(
        u,
        delta_n,
        A,
        B,
        C,
        D,
        z_n,
        bias,
        True,
        qsl,
        cache_indices,
        init,
        ssm_n,
        null_block,
        1024,
        None,
        None,
        None,
        None,
        None,
    )

    delta_g, z_g, ssm_g = delta.clone(), z.clone(), ssm.clone()
    flaggems_vllm.selective_scan_fwd(
        u,
        delta_g,
        A,
        B,
        C,
        D,
        z_g,
        bias,
        True,
        qsl,
        cache_indices=cache_indices,
        has_initial_state=init,
        ssm_states=ssm_g,
        null_block_id=null_block,
    )

    atol, rtol = _tol(dtype)
    utils.gems_assert_close(
        delta_n.float(), delta_g.float(), torch.float32, atol=atol, rtol=rtol
    )
    utils.gems_assert_close(
        z_n.float(), z_g.float(), torch.float32, atol=atol, rtol=rtol
    )
    utils.gems_assert_close(
        ssm_n.float(), ssm_g.float(), torch.float32, atol=2e-2, rtol=2e-2
    )
