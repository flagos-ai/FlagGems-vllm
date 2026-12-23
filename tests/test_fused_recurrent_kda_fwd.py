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

from __future__ import annotations

import inspect
import logging

import pytest
import torch

import flaggems_vllm
from baseline import fused_recurrent_kda_fwd as baseline
from flaggems_vllm.runtime import torch_device_fn

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flaggems_vllm.device
TOLS = {
    torch.float16: (3e-3, 3e-3),
    torch.bfloat16: (2e-2, 2e-2),
    torch.float32: (3e-5, 3e-5),
}

_NATIVE_BYPASSED = object()


def _can_invoke_native(native_op, kwargs: dict) -> bool:
    if native_op is None:
        return False
    try:
        params = inspect.signature(native_op).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return set(kwargs).issubset(params)


def _run_native_or_bypass(native_op, **kwargs):
    assert native_op is not flaggems_vllm.fused_recurrent_kda_fwd
    try:
        with torch_device_fn.device(kwargs["q"].device):
            native_out = native_op(**kwargs)
            torch_device_fn.synchronize()
    except Exception as exc:
        logging.getLogger(__name__).info(
            "Bypassing secondary native_op check in fused_recurrent_kda_fwd: %s: %s",
            type(exc).__name__,
            exc,
        )
        return _NATIVE_BYPASSED
    return native_out


def cpu_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert (
        initial_state is not None
        and cu_seqlens is not None
        and ssm_state_indices is not None
    )
    assert inplace_final_state

    q_f = q.detach().cpu().to(torch.float64)[0]
    k_f = k.detach().cpu().to(torch.float64)[0]
    v_f = v.detach().cpu().to(torch.float64)[0]
    g_f = g.detach().cpu().to(torch.float64)[0]
    b_f = beta.detach().cpu().to(torch.float64)[0]

    T, H, K = q_f.shape
    V = v_f.shape[-1]
    pool = initial_state.shape[0]
    if scale is None:
        scale = K**-0.5

    out_dtype = out.dtype if out is not None else v.dtype
    state_cpu = initial_state.detach().cpu().clone()
    out_cpu = torch.zeros((1, T, H, V), dtype=torch.float64)
    if T == 0:
        return out_cpu.to(out_dtype), state_cpu

    if use_qk_l2norm_in_kernel:
        q_f = q_f / torch.sqrt((q_f * q_f).sum(dim=-1, keepdim=True) + 1e-6)
        k_f = k_f / torch.sqrt((k_f * k_f).sum(dim=-1, keepdim=True) + 1e-6)
    q_f = q_f * float(scale)

    if use_gate_in_kernel:
        assert A_log is not None
        a_exp = torch.exp(A_log.detach().cpu().to(torch.float64)).view(1, H, 1)
        x = g_f
        if dt_bias is not None:
            bias_hk = dt_bias.detach().cpu().to(torch.float64).reshape(1, H, K)
            x = x + bias_hk
        if lower_bound is not None:
            gate = float(lower_bound) * torch.sigmoid(a_exp * x)
        else:
            sp = torch.where(
                x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0)))
            )
            gate = -a_exp * sp
    else:
        gate = g_f

    decay = torch.exp(gate)
    beta_act = torch.sigmoid(b_f) if use_beta_sigmoid_in_kernel else b_f

    cu_list = cu_seqlens.detach().cpu().tolist()
    idx_cpu = ssm_state_indices.detach().cpu()
    acc_cpu = (
        num_accepted_tokens.detach().cpu() if num_accepted_tokens is not None else None
    )

    for i_n, (bos, eos) in enumerate(zip(cu_list[:-1], cu_list[1:])):
        if eos <= bos:
            continue
        if acc_cpu is not None:
            init_col = int(acc_cpu[i_n].item()) - 1
            if init_col < 0 or init_col >= idx_cpu.shape[1]:
                continue
            slot = int(idx_cpu[i_n, init_col].item())
        else:
            slot = int((idx_cpu[i_n, 0] if idx_cpu.ndim == 2 else idx_cpu[i_n]).item())

        if slot <= 0 or slot >= pool:
            continue

        h_state = state_cpu[slot].to(torch.float64)
        for i_t, tok in enumerate(range(bos, eos)):
            h_state = h_state * decay[tok, :, None, :]
            proj_k = (h_state * k_f[tok, :, None, :]).sum(dim=-1)
            delta = (v_f[tok] - proj_k) * beta_act[tok, :, None]
            h_state = h_state + delta[:, :, None] * k_f[tok, :, None, :]
            out_cpu[0, tok] = (h_state * q_f[tok, :, None, :]).sum(dim=-1)

            if idx_cpu.ndim == 2:
                if i_t < idx_cpu.shape[1]:
                    dest = int(idx_cpu[i_n, i_t].item())
                    if 0 < dest < pool:
                        state_cpu[dest] = h_state.to(state_cpu.dtype)
            elif tok == eos - 1:
                state_cpu[slot] = h_state.to(state_cpu.dtype)

    return out_cpu.to(out_dtype), state_cpu


def _clone_outputs(
    outputs: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    return outputs[0].detach().clone(), outputs[1].detach().clone()


def snapshot_readonly(kwargs: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    saved = {}
    for key, val in kwargs.items():
        if key in ("initial_state", "out") or not isinstance(val, torch.Tensor):
            continue
        saved[key] = (val, val.detach().clone())
    return saved


def assert_readonly_unchanged(
    saved: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    for key, (live, snap) in saved.items():
        assert torch.equal(live, snap), f"Read-only input `{key}` was mutated!"


def assert_outputs_close(
    got: tuple[torch.Tensor, torch.Tensor],
    ref: tuple[torch.Tensor, torch.Tensor],
) -> None:
    out_got, state_got = got
    out_ref, state_ref = ref
    rtol_o, atol_o = TOLS[out_got.dtype]
    rtol_s, atol_s = TOLS[state_got.dtype]
    torch.testing.assert_close(
        out_got.detach().cpu(), out_ref.detach().cpu(), rtol=rtol_o, atol=atol_o
    )
    torch.testing.assert_close(
        state_got.detach().cpu(), state_ref.detach().cpu(), rtol=rtol_s, atol=atol_s
    )


_CORE_PERF_CASES = (
    "kimik3_tp8_mtp1_bs1_fp32state",
    "kimik3_tp8_mtp1_bs8_fp32state",
    "kimik3_tp8_mtp3_bs16_fp32state",
    "kimik3_tp4_mtp1_bs1_fp32state",
    "kimik3_tp4_mtp2_bs16_fp32state",
    "kimik3_tp4_mtp1_bs32_fp32state",
    "kimik3_tp2_mtp1_bs16_fp32state",
    "kimik3_tp1_mtp3_bs8_fp32state",
    "kimilinear_48b_tp1_mtp2_bs16_fp32state",
    "kimik3_tp4_preact_decode32_fp32state",
    "kimik3_tp8_preact_mtp3_bs16_fp32state",
    "kimik3_tp4_mtp2_bs16_actstate",
)


def _build_perf_case_params() -> list[tuple[str, torch.dtype]]:
    if cfg.QUICK_MODE:
        return [(name, torch.bfloat16) for name in _CORE_PERF_CASES]
    core_set = set(_CORE_PERF_CASES)
    params = [(name, dt) for name in _CORE_PERF_CASES for dt in baseline.DTYPES]
    fp32_dtypes = (torch.float32, torch.float16, torch.bfloat16)
    act_dtypes = (torch.float16, torch.bfloat16)
    fp32_idx = 0
    act_idx = 0
    for name, spec in baseline.PERF_CASES.items():
        if name in core_set:
            continue
        if spec["fp32_state"]:
            dt = fp32_dtypes[fp32_idx % len(fp32_dtypes)]
            fp32_idx += 1
        else:
            dt = act_dtypes[act_idx % len(act_dtypes)]
            act_idx += 1
        params.append((name, dt))
    return params


_PERF_CASE_PARAMS = _build_perf_case_params()


@pytest.mark.op_timeout(2400)
@pytest.mark.fused_recurrent_kda_fwd
@pytest.mark.parametrize(
    "case_name,dtype",
    _PERF_CASE_PARAMS,
    ids=[f"{name}-{str(dt).split('.')[-1]}" for name, dt in _PERF_CASE_PARAMS],
)
def test_baseline_perf_cases(case_name: str, dtype: torch.dtype, caplog) -> None:
    entry = flaggems_vllm.fused_recurrent_kda_fwd
    assert entry is flaggems_vllm.ops.fused_recurrent_kda_fwd
    assert flaggems_vllm.ops.FLA.fused_recurrent_kda_fwd is entry
    if flaggems_vllm.vendor_name in ("hygon", "metax", "thead", "ascend"):
        expected_pkg = f"flaggems_vllm.runtime.backend._{flaggems_vllm.vendor_name}."
        assert entry.__module__.startswith(expected_pkg)

    _, kwargs = baseline.build_inputs({"case": case_name}, dtype, DEVICE)
    state0 = kwargs["initial_state"].clone()
    if kwargs["out"] is not None:
        kwargs["out"].fill_(float("nan"))
    expected = cpu_reference(**kwargs)

    saved = snapshot_readonly(kwargs)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(entry)):
        actual = entry(**kwargs)
    assert f"{utils.gems_log_prefix(entry)} FUSED_RECURRENT_KDA_FWD" in caplog.text
    assert_readonly_unchanged(saved)
    if kwargs["out"] is not None:
        assert actual[0] is kwargs["out"]
    assert actual[1] is kwargs["initial_state"]
    assert_outputs_close(actual, expected)
    actual_saved = _clone_outputs(actual)

    native_op = baseline.native()
    # Upstream vLLM 0.32 fused_recurrent_kda_fwd_kernel autotune starts with
    # (BV=4, num_warps=1), which triggers a PPU SDK 2.0 ppu-llc segfault (rc=139)
    # on 4-byte float32 output stores.
    upstream_ppu_fp32_bug = (
        flaggems_vllm.vendor_name == "thead" and dtype == torch.float32
    )
    # enflame: upstream native kernel corrupts loop-carried FP16/BF16 state tiles.
    upstream_enflame_actstate_bug = (
        flaggems_vllm.vendor_name == "enflame"
        and kwargs["initial_state"].dtype != torch.float32
    )
    if (
        not upstream_ppu_fp32_bug
        and not upstream_enflame_actstate_bug
        and _can_invoke_native(native_op, kwargs)
    ):
        kwargs["initial_state"].copy_(state0)
        if kwargs["out"] is not None:
            kwargs["out"].fill_(float("nan"))
        native_out = _run_native_or_bypass(native_op, **kwargs)
        if native_out is not _NATIVE_BYPASSED:
            assert_outputs_close(actual_saved, native_out)


FWD_EDGE_CASES = [
    ("tiny_1x1", (1, 1), 1, 1, 1, True, True, -5.0, True),
    ("non_pow2_kv", (2, 1, 3), 3, 17, 23, True, True, None, True),
    ("distinct_kv_dims", (3, 2), 4, 64, 32, True, False, -4.0, True),
    ("zero_len_seq_mixed", (2, 0, 3, 1), 6, 64, 64, True, True, -5.0, True),
    ("preactivated_no_norm", (2, 3), 4, 32, 48, False, False, None, False),
]


FWD_EDGE_CASE_PARAMS = [
    (FWD_EDGE_CASES[0], torch.float16, True),
    (FWD_EDGE_CASES[1], torch.bfloat16, False),
    (FWD_EDGE_CASES[2], torch.float32, True),
    (FWD_EDGE_CASES[3], torch.float16, False),
    (FWD_EDGE_CASES[4], torch.bfloat16, True),
]
_ACTIVE_FWD_EDGE_PARAMS = (
    FWD_EDGE_CASE_PARAMS[:3] if cfg.QUICK_MODE else FWD_EDGE_CASE_PARAMS
)


@pytest.mark.fused_recurrent_kda_fwd
@pytest.mark.parametrize(
    "spec,dtype,fp32_state",
    _ACTIVE_FWD_EDGE_PARAMS,
    ids=[
        f"{s[0]}-{str(dt).split('.')[-1]}-{fp32}"
        for s, dt, fp32 in _ACTIVE_FWD_EDGE_PARAMS
    ],
)
def test_edge_shapes_and_modes(
    spec: tuple, dtype: torch.dtype, fp32_state: bool
) -> None:
    (
        case_id,
        seq_lens,
        H,
        K,
        V,
        fuse_gate,
        has_bias,
        lower_bound,
        l2norm,
    ) = spec
    gen = torch.Generator(device="cpu").manual_seed(
        20261123 + sum(ord(c) for c in case_id)
    )
    N = len(seq_lens)
    T = sum(seq_lens)
    max_len = max(seq_lens)
    state_dtype = torch.float32 if fp32_state else dtype

    q = baseline._to_device_preserve_strides(
        torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.25,
        dtype,
        DEVICE,
    )
    k = baseline._to_device_preserve_strides(
        torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.25,
        dtype,
        DEVICE,
    )
    v = baseline._to_device_preserve_strides(
        torch.randn((1, T, H, V), generator=gen, dtype=torch.float32) * 0.25,
        dtype,
        DEVICE,
    )
    g_raw = torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.3
    if not fuse_gate:
        g_raw = -torch.abs(g_raw)
    g = baseline._to_device_preserve_strides(g_raw, dtype, DEVICE)

    b_raw = torch.randn((1, T, H), generator=gen, dtype=torch.float32) * 0.5
    if not fuse_gate:
        b_raw = torch.sigmoid(b_raw)
    beta = baseline._to_device_preserve_strides(b_raw, dtype, DEVICE)

    pool = N * max_len + 8
    pad = 5
    state_flat = baseline._to_device_preserve_strides(
        torch.randn((pool, H * V * K + pad), generator=gen, dtype=torch.float32) * 0.05,
        state_dtype,
        DEVICE,
    )
    initial_state = state_flat[:, : H * V * K].view(pool, H, V, K)

    starts = [0]
    for length in seq_lens:
        starts.append(starts[-1] + length)
    cu_seqlens = torch.tensor(starts, dtype=torch.int32, device=DEVICE)

    perm = torch.randperm(N * max_len, generator=gen, dtype=torch.int32) + 1
    table = perm.view(N, max_len).clone()
    acc_list = []
    for i_n, length in enumerate(seq_lens):
        if length < max_len:
            table[i_n, length:] = 0
        acc_list.append(max(1, min(length, 2)))
    ssm_state_indices = table.to(device=DEVICE)
    num_accepted_tokens = torch.tensor(acc_list, dtype=torch.int32, device=DEVICE)

    A_log = (
        baseline._to_device_preserve_strides(
            torch.randn((H,), generator=gen, dtype=torch.float32) - 2.0,
            dtype,
            DEVICE,
        )
        if fuse_gate
        else None
    )
    dt_bias = (
        baseline._to_device_preserve_strides(
            torch.randn((H, K), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            DEVICE,
        )
        if (fuse_gate and has_bias)
        else None
    )

    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=K**-0.5,
        initial_state=initial_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=l2norm,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        use_gate_in_kernel=fuse_gate,
        use_beta_sigmoid_in_kernel=fuse_gate,
        out=None,
    )
    state0 = initial_state.clone()
    expected = cpu_reference(**kwargs)
    saved = snapshot_readonly(kwargs)
    actual = flaggems_vllm.fused_recurrent_kda_fwd(**kwargs)
    assert_readonly_unchanged(saved)
    assert actual[1] is initial_state
    assert_outputs_close(actual, expected)
    assert torch.equal(initial_state[0], state0[0])

    # Cross-check against native when K == V (upstream asserts q/v token strides match;
    # on Hygon HCU, upstream's hardcoded num_stages=4 fails make_ttgir for 1-elem FP32;
    # on T-Head PPU, upstream's num_warps=1 autotune entries crash ppu-llc on FP32 and
    # K=64=V=64).
    native_op = baseline.native()
    upstream_hcu_1x1_bug = (
        flaggems_vllm.vendor_name == "hygon" and K == 1 and dtype == torch.float32
    )
    upstream_ppu_bug = flaggems_vllm.vendor_name == "thead" and (
        dtype == torch.float32 or K == 64
    )
    # enflame: upstream native kernel corrupts loop-carried FP16/BF16 state tiles.
    upstream_enflame_actstate_bug = (
        flaggems_vllm.vendor_name == "enflame" and state_dtype != torch.float32
    )
    if (
        K == V
        and not upstream_hcu_1x1_bug
        and not upstream_ppu_bug
        and not upstream_enflame_actstate_bug
        and _can_invoke_native(native_op, kwargs)
    ):
        actual_saved = _clone_outputs(actual)
        initial_state.copy_(state0)
        native_out = _run_native_or_bypass(native_op, **kwargs)
        if native_out is not _NATIVE_BYPASSED:
            assert_outputs_close(actual_saved, native_out)


@pytest.mark.fused_recurrent_kda_fwd
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_invalid_slots_zero_all_sequence_tokens(dtype: torch.dtype) -> None:
    # Verifies that invalid initial state slots (<= 0) zero out EVERY token in
    # a multi-token sequence without mutating initial_state (upstream native only
    # zeros token 0 of the sequence, leaving tokens 1..L-1 uninitialized).
    gen = torch.Generator(device="cpu").manual_seed(20261124)
    N, L, H, K, V = 3, 3, 4, 32, 32
    T = N * L
    q = baseline._to_device_preserve_strides(
        torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    k = baseline._to_device_preserve_strides(
        torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    v = baseline._to_device_preserve_strides(
        torch.randn((1, T, H, V), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    g = baseline._to_device_preserve_strides(
        torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    beta = baseline._to_device_preserve_strides(
        torch.randn((1, T, H), generator=gen, dtype=torch.float32) * 0.3,
        dtype,
        DEVICE,
    )
    A_log = torch.full((H,), -2.0, dtype=torch.float32, device=DEVICE)
    dt_bias = torch.zeros((H * K,), dtype=torch.float32, device=DEVICE)
    state = baseline._to_device_preserve_strides(
        torch.randn((T + 4, H, V, K), generator=gen, dtype=torch.float32) * 0.1,
        torch.float32,
        DEVICE,
    )
    state0 = state.clone()
    cu = torch.arange(0, T + 1, L, dtype=torch.int32, device=DEVICE)
    table = torch.tensor(
        [[1, 2, 3], [0, 0, 0], [-1, 4, 5]], dtype=torch.int32, device=DEVICE
    )
    acc = torch.ones((N,), dtype=torch.int32, device=DEVICE)
    out = torch.full((1, T, H, V), float("nan"), dtype=dtype, device=DEVICE)

    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=K**-0.5,
        initial_state=state,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=table,
        num_accepted_tokens=acc,
        use_qk_l2norm_in_kernel=True,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        out=out,
    )
    expected = cpu_reference(**kwargs)
    actual = flaggems_vllm.fused_recurrent_kda_fwd(**kwargs)
    assert torch.isfinite(actual[0]).all()
    assert torch.all(actual[0][0, L:] == 0)
    assert torch.equal(state[4:], state0[4:])
    assert_outputs_close(actual, expected)


@pytest.mark.fused_recurrent_kda_fwd
def test_empty_tokens_and_validation_errors() -> None:
    fn = flaggems_vllm.fused_recurrent_kda_fwd
    H, K, V = 4, 16, 16
    state = torch.ones((4, H, V, K), dtype=torch.float32, device=DEVICE)
    state0 = state.clone()
    empty_out = torch.empty((1, 0, H, V), dtype=torch.bfloat16, device=DEVICE)
    res = fn(
        q=torch.empty((1, 0, H, K), dtype=torch.bfloat16, device=DEVICE),
        k=torch.empty((1, 0, H, K), dtype=torch.bfloat16, device=DEVICE),
        v=torch.empty((1, 0, H, V), dtype=torch.bfloat16, device=DEVICE),
        g=torch.empty((1, 0, H, K), dtype=torch.bfloat16, device=DEVICE),
        beta=torch.empty((1, 0, H), dtype=torch.bfloat16, device=DEVICE),
        initial_state=state,
        cu_seqlens=torch.zeros((1,), dtype=torch.int32, device=DEVICE),
        ssm_state_indices=torch.empty((0,), dtype=torch.int32, device=DEVICE),
        out=empty_out,
    )
    assert res[0] is empty_out and res[1] is state
    assert torch.equal(state, state0)

    _, valid = baseline.build_inputs(
        {"case": "kimik3_tp8_mtp1_bs8_fp32state"}, torch.bfloat16, DEVICE
    )
    fn(**valid)

    bad_cases = [
        ("q", valid["q"].squeeze(0)),
        ("k", valid["k"][:, :-1]),
        ("v", valid["v"].to(torch.float32)),
        ("g", valid["g"].transpose(2, 3)),
        ("beta", valid["beta"].squeeze(0)),
        ("initial_state", None),
        ("initial_state", valid["initial_state"].transpose(2, 3)),
        ("inplace_final_state", False),
        ("cu_seqlens", None),
        ("ssm_state_indices", None),
        ("ssm_state_indices", valid["ssm_state_indices"][:, 0]),
        ("A_log", None),
        ("dt_bias", valid["dt_bias"][:-1]),
        ("scale", 0.0),
        ("lower_bound", float("nan")),
        ("out", valid["out"].squeeze(0)),
    ]
    for key, bad_val in bad_cases:
        bad = dict(valid)
        bad[key] = bad_val
        with pytest.raises((ValueError, NotImplementedError)):
            fn(**bad)

    valid["out"].squeeze_(0)
    with pytest.raises(ValueError):
        fn(**valid)
    valid["out"].unsqueeze_(0)
    fn(**valid)


@pytest.mark.fused_recurrent_kda_fwd
@pytest.mark.parametrize("dtype", [torch.float16])
def test_nn_parameter_weights_in_inference_mode_and_grad_guard(
    dtype: torch.dtype,
) -> None:
    # vLLM Kimi-K3 / KimiLinear passes A_log and dt_bias directly as nn.Parameter
    # (which retain requires_grad=True even inside torch.inference_mode() / no_grad()).
    _, kwargs = baseline.build_inputs(
        {"case": "kimik3_tp8_mtp1_bs8_fp32state"}, dtype, DEVICE
    )
    kwargs["A_log"] = torch.nn.Parameter(kwargs["A_log"].detach().clone())
    kwargs["dt_bias"] = torch.nn.Parameter(kwargs["dt_bias"].detach().clone())
    assert kwargs["A_log"].requires_grad and kwargs["dt_bias"].requires_grad

    state0 = kwargs["initial_state"].detach().clone()
    expected = cpu_reference(**kwargs)

    for ctx in (torch.inference_mode, torch.no_grad):
        kwargs["initial_state"].copy_(state0)
        if kwargs["out"] is not None:
            kwargs["out"].fill_(float("nan"))
        with ctx():
            assert kwargs["A_log"].requires_grad and kwargs["dt_bias"].requires_grad
            actual = flaggems_vllm.fused_recurrent_kda_fwd(**kwargs)
        assert actual[1] is kwargs["initial_state"]
        assert_outputs_close(actual, expected)

    native_op = baseline.native()
    upstream_ppu_fp32_bug = (
        flaggems_vllm.vendor_name == "thead" and dtype == torch.float32
    )
    if not upstream_ppu_fp32_bug and _can_invoke_native(native_op, kwargs):
        actual_saved = _clone_outputs(actual)
        kwargs["initial_state"].copy_(state0)
        if kwargs["out"] is not None:
            kwargs["out"].fill_(float("nan"))
        with torch.inference_mode():
            native_out = _run_native_or_bypass(native_op, **kwargs)
        if native_out is not _NATIVE_BYPASSED:
            assert_outputs_close(actual_saved, native_out)

    # When autograd recording IS enabled, requires_grad=True inputs must be rejected.
    with torch.enable_grad():
        with pytest.raises(NotImplementedError, match="inference-only"):
            flaggems_vllm.fused_recurrent_kda_fwd(**kwargs)


@pytest.mark.fused_recurrent_kda_fwd
def test_perf_case_beta_projection_layout_and_unaligned_stride() -> None:
    # Verify model-faithful projection stride & storage_offset (in elements):
    # - Kimi-K3 TP4 (H=24, K=V=128): beta_start=12416, aligned proj_width=12448
    # - KimiLinear-48B TP1 (H=32, K=V=128): [QKV, beta, f_a], start=12288, width=12448
    _, kw_k3 = baseline.build_inputs(
        {"case": "kimik3_tp4_mtp2_bs16_fp32state"}, torch.bfloat16, DEVICE
    )
    assert (kw_k3["beta"].stride(1), kw_k3["beta"].storage_offset()) == (
        12448,
        12416,
    )

    _, kw_kl = baseline.build_inputs(
        {"case": "kimilinear_48b_tp1_mtp2_bs16_fp32state"}, torch.bfloat16, DEVICE
    )
    assert (kw_kl["beta"].stride(1), kw_kl["beta"].storage_offset()) == (
        12448,
        12288,
    )

    # Keep non-16-multiple row stride (12456) as an explicit operator regression case.
    gen = torch.Generator(device="cpu").manual_seed(20261125)
    T = kw_k3["q"].shape[1]
    H = kw_k3["q"].shape[2]
    unaligned_proj = baseline._to_device_preserve_strides(
        torch.randn((T, 12456), generator=gen, dtype=torch.float32) * 0.5,
        torch.bfloat16,
        DEVICE,
    )
    kw_k3["beta"] = unaligned_proj[:, 12416 : 12416 + H].unsqueeze(0)
    assert (kw_k3["beta"].stride(1), kw_k3["beta"].storage_offset()) == (
        12456,
        12416,
    )
    state0 = kw_k3["initial_state"].detach().clone()
    expected = cpu_reference(**kw_k3)
    kw_k3["initial_state"].copy_(state0)
    kw_k3["out"].fill_(float("nan"))
    actual = flaggems_vllm.fused_recurrent_kda_fwd(**kw_k3)
    assert_outputs_close(actual, expected)

    native_op = baseline.native()
    if _can_invoke_native(native_op, kw_k3):
        actual_saved = _clone_outputs(actual)
        kw_k3["initial_state"].copy_(state0)
        kw_k3["out"].fill_(float("nan"))
        native_out = _run_native_or_bypass(native_op, **kw_k3)
        if native_out is not _NATIVE_BYPASSED:
            assert_outputs_close(actual_saved, native_out)


@pytest.mark.fused_recurrent_kda_fwd
@pytest.mark.parametrize(
    "seq_len,dtype",
    (
        [(1, torch.bfloat16)]
        if cfg.QUICK_MODE
        else [(1, torch.bfloat16), (3, torch.float32)]
    ),
)
def test_unbounded_softplus_fixed_inputs_both_branches(
    seq_len: int, dtype: torch.dtype
) -> None:
    # Covers both seq_len == 1 and seq_len > 1 in-kernel softplus branches when
    # lower_bound=None and use_gate_in_kernel=True.
    B, H, K, V = 2, 4, 16, 16
    T = B * seq_len
    gen = torch.Generator(device="cpu").manual_seed(20261126 + seq_len)

    q_host = torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2
    k_host = torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2
    v_host = torch.randn((1, T, H, V), generator=gen, dtype=torch.float32) * 0.2
    # Sequence 0 has k=0, v=0 so state decay exp(-exp(A_log)*softplus(x)) is isolated:
    # at head 1 (A_log=0) and k_idx=0 (x=0), decay per step is exactly 0.5.
    k_host[:, :seq_len] = 0.0
    v_host[:, :seq_len] = 0.0

    x_anchors = torch.tensor(
        [
            0.0,
            -25.0,
            -20.0,
            -17.0,
            -11.0,
            -5.0,
            -1.0,
            1.0,
            5.0,
            15.0,
            19.5,
            20.0,
            20.5,
            25.0,
            -0.5,
            0.5,
        ],
        dtype=torch.float32,
    )
    dt_bias_hk = torch.linspace(-0.25, 0.25, steps=H * K, dtype=torch.float32)
    # Set g so x = g + dt_bias equals x_anchors exactly in FP32 before cast.
    g_host = x_anchors.view(1, 1, 1, K).expand(1, T, H, K) - dt_bias_hk.view(1, 1, H, K)
    # Zero bias on (head=1, k=0) so x=0.0 is exact even in BF16/FP16.
    dt_bias_hk.view(H, K)[1, 0] = 0.0
    g_host[:, :, 1, 0] = 0.0

    beta_host = torch.randn((1, T, H), generator=gen, dtype=torch.float32) * 0.4
    A_log = torch.tensor([-2.0, 0.0, 2.0, 4.0], dtype=torch.float32, device=DEVICE)
    dt_bias = dt_bias_hk.to(device=DEVICE)

    state0_host = torch.randn((8, H, V, K), generator=gen, dtype=torch.float32) * 0.2
    state0_host[1] = 1.0
    state0 = baseline._to_device_preserve_strides(state0_host, torch.float32, DEVICE)
    initial_state = state0.clone()

    cu_seqlens = torch.tensor(
        [0, seq_len, 2 * seq_len], dtype=torch.int32, device=DEVICE
    )
    if seq_len == 1:
        ssm_state_indices = torch.tensor([1, 4], dtype=torch.int32, device=DEVICE)
        num_accepted_tokens = None
    else:
        ssm_state_indices = torch.tensor(
            [[1, 2, 3], [4, 5, 6]], dtype=torch.int32, device=DEVICE
        )
        num_accepted_tokens = torch.tensor([1, 1], dtype=torch.int32, device=DEVICE)

    kwargs = dict(
        q=baseline._to_device_preserve_strides(q_host, dtype, DEVICE),
        k=baseline._to_device_preserve_strides(k_host, dtype, DEVICE),
        v=baseline._to_device_preserve_strides(v_host, dtype, DEVICE),
        g=baseline._to_device_preserve_strides(g_host, dtype, DEVICE),
        beta=baseline._to_device_preserve_strides(beta_host, dtype, DEVICE),
        scale=K**-0.5,
        initial_state=initial_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=None,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        out=None,
    )

    expected = cpu_reference(**kwargs)
    actual = flaggems_vllm.fused_recurrent_kda_fwd(**kwargs)
    assert actual[1] is initial_state
    # Verify exact 0.5**(step+1) anchor on slots 1..seq_len, head 1, key 0.
    for step in range(seq_len):
        slot = 1 + step
        expected_anchor = 0.5 ** (step + 1)
        torch.testing.assert_close(
            initial_state[slot, 1, :, 0],
            torch.full_like(initial_state[slot, 1, :, 0], expected_anchor),
            atol=1e-6,
            rtol=1e-6,
        )
    assert_outputs_close(actual, expected)

    native_op = baseline.native()
    # Upstream vLLM 0.32 fused_recurrent_kda_fwd_kernel autotune tries
    # (num_warps=1, num_stages=4), which crashes PPU SDK 2.0 ppu-llc (rc=139)
    # on K=V=16.
    upstream_ppu_bug = flaggems_vllm.vendor_name == "thead"
    if not upstream_ppu_bug and _can_invoke_native(native_op, kwargs):
        actual_saved = _clone_outputs(actual)
        kwargs["initial_state"].copy_(state0)
        native_out = _run_native_or_bypass(native_op, **kwargs)
        if native_out is not _NATIVE_BYPASSED:
            assert_outputs_close(actual_saved, native_out)
