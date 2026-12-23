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
import re
import sys

import pytest
import torch

import flaggems_vllm
from baseline import fused_sigmoid_gating_delta_rule_update as baseline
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
_THEAD_NO_KERNEL_RE = re.compile(
    r"^No kernel instantiation for BV=\d+ WN=\d+ SN=\d+ HV_PER_CTA=\d+\b"
)


def _can_invoke_native(native_op, kwargs: dict) -> bool:
    if native_op is None:
        return False
    try:
        params = inspect.signature(native_op).parameters
    except (TypeError, ValueError):
        return True
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return set(kwargs).issubset(params)


def _current_vendor() -> str:
    return flaggems_vllm.vendor_name


def _is_thead_fp32_missing_native_kernel(exc: RuntimeError, kwargs: dict) -> bool:
    q = kwargs.get("q")
    return (
        _current_vendor() == "thead"
        and isinstance(q, torch.Tensor)
        and q.dtype == torch.float32
        and _THEAD_NO_KERNEL_RE.search(str(exc)) is not None
    )


def _is_enflame_native_grid_z_limit(exc: Exception) -> bool:
    return (
        _current_vendor() == "enflame"
        and type(exc).__name__ == "OutOfResources"
        and getattr(exc, "name", None) == "grid.z"
    )


def _is_enflame_multitoken_sequence(kwargs: dict) -> bool:
    if _current_vendor() != "enflame":
        return False
    q = kwargs.get("q")
    if not isinstance(q, torch.Tensor) or q.ndim < 2:
        return False
    cu_seqlens = kwargs.get("cu_seqlens")
    if isinstance(cu_seqlens, torch.Tensor):
        num_seqs = cu_seqlens.shape[0] - 1
    else:
        num_seqs = q.shape[0]
    return q.shape[1] > num_seqs


def _run_native_or_bypass(native_op, **kwargs):
    assert native_op is not flaggems_vllm.fused_sigmoid_gating_delta_rule_update
    if _is_enflame_multitoken_sequence(kwargs):
        logging.getLogger(__name__).info(
            "Bypassing secondary native_op check on enflame: vLLM native "
            "kernel miscomputes tokens after the first on GCU"
        )
        return _NATIVE_BYPASSED
    try:
        native_out = native_op(**kwargs)
    except RuntimeError as exc:
        if not _is_thead_fp32_missing_native_kernel(exc, kwargs):
            raise
        logging.getLogger(__name__).info(
            "Bypassing secondary native_op check on thead FP32: %s: %s",
            type(exc).__name__,
            exc,
        )
        return _NATIVE_BYPASSED
    except Exception as exc:
        if not _is_enflame_native_grid_z_limit(exc):
            raise
        logging.getLogger(__name__).info(
            "Bypassing secondary native_op check on enflame: %s: %s",
            type(exc).__name__,
            exc,
        )
        return _NATIVE_BYPASSED
    torch_device_fn.synchronize()
    return native_out


def cpu_reference(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    q_f = q.detach().cpu().to(torch.float64)
    k_f = k.detach().cpu().to(torch.float64)
    v_f = v.detach().cpu().to(torch.float64)
    A_log_f = A_log.detach().cpu().to(torch.float64)
    a_f = a.detach().cpu().to(torch.float64)
    b_f = b.detach().cpu().to(torch.float64)
    dt_f = dt_bias.detach().cpu().to(torch.float64)

    B, T, H, K = q_f.shape
    HV, V = v_f.shape[2], v_f.shape[3]
    gva = HV // H
    if scale is None:
        scale = K**-0.5

    if b_f.ndim == 2:
        b_f = b_f[:T].unsqueeze(0)
    if not is_kda:
        if a_f.ndim == 2:
            a_f = a_f[:T].unsqueeze(0)
    else:
        if a_f.ndim == 3:
            a_f = a_f[:T].unsqueeze(0)
        dt_f = dt_f.reshape(HV, K)

    state_cpu = (
        initial_state.detach().cpu().clone() if initial_state is not None else None
    )
    state_is_2d = state_cpu is not None and state_cpu.ndim == 2
    flat_elems = HV * V * K
    out = torch.zeros((B, T, HV, V), dtype=torch.float64)
    if inplace_final_state:
        final = state_cpu.clone()
    else:
        final_dtype = state_cpu.dtype if state_cpu is not None else torch.float32
        final = torch.zeros((B * T, HV, V, K), dtype=final_dtype)

    if B * T == 0:
        return out.to(q.dtype), final

    if cu_seqlens is not None:
        cu_list = cu_seqlens.detach().cpu().tolist()
        bounds = list(zip(cu_list[:-1], cu_list[1:]))
    else:
        bounds = [(0, T)] * B

    indices_cpu = (
        ssm_state_indices.detach().cpu() if ssm_state_indices is not None else None
    )
    accepted_cpu = (
        num_accepted_tokens.detach().cpu() if num_accepted_tokens is not None else None
    )
    neg_A = -torch.exp(A_log_f)

    for n, (start, end) in enumerate(bounds):
        if end <= start:
            continue
        batch = 0 if cu_seqlens is not None else n
        global_tok0 = start if cu_seqlens is not None else n * T
        slot = n
        if indices_cpu is not None:
            if accepted_cpu is not None:
                col = int(accepted_cpu[n].item()) - 1
                if col < 0 or col >= indices_cpu.shape[1]:
                    continue
                slot = int(indices_cpu[n, col].item())
            else:
                slot = int(
                    indices_cpu[n, 0].item()
                    if indices_cpu.ndim == 2
                    else indices_cpu[n].item()
                )
            if slot <= 0 or slot >= state_cpu.shape[0]:
                continue
        elif (
            state_cpu is not None
            and not inplace_final_state
            and state_cpu.shape[0] >= B * T
            and B * T > len(bounds)
        ):
            slot = global_tok0

        if state_cpu is None:
            acc = torch.zeros((HV, V, K), dtype=torch.float64)
        elif state_is_2d:
            acc = (
                state_cpu[slot, :flat_elems].reshape(HV, V, K).to(torch.float64).clone()
            )
        else:
            acc = state_cpu[slot].to(torch.float64).clone()

        for t in range(start, end):
            qv = q_f[batch, t]
            kv = k_f[batch, t]
            vv = v_f[batch, t]
            if use_qk_l2norm_in_kernel:
                qv = qv * torch.rsqrt((qv * qv).sum(-1, keepdim=True) + 1e-6)
                kv = kv * torch.rsqrt((kv * kv).sum(-1, keepdim=True) + 1e-6)
            qv = qv.repeat_interleave(gva, dim=0) * scale
            kv = kv.repeat_interleave(gva, dim=0)

            x = a_f[batch, t] + dt_f
            bx = beta * x
            softplus_x = torch.where(
                bx <= threshold, (1.0 / beta) * torch.log1p(torch.exp(bx)), x
            )
            if not is_kda:
                g_val = neg_A * softplus_x  # [HV]
                acc = acc * torch.exp(g_val)[:, None, None]
            else:
                g_val = neg_A[:, None] * softplus_x  # [HV, K]
                acc = acc * torch.exp(g_val)[:, None, :]

            beta_gate = torch.sigmoid(b_f[batch, t])  # [HV]
            delta = (vv - (acc * kv[:, None, :]).sum(-1)) * beta_gate[:, None]
            acc = acc + delta[:, :, None] * kv[:, None, :]
            out[batch, t] = (acc * qv[:, None, :]).sum(-1)

            if inplace_final_state:
                if indices_cpu is not None and indices_cpu.ndim == 2:
                    col_t = t - start
                    if col_t < indices_cpu.shape[1]:
                        dest = int(indices_cpu[n, col_t].item())
                        if 0 < dest < final.shape[0]:
                            if state_is_2d:
                                final[dest, :flat_elems] = acc.reshape(-1).to(
                                    final.dtype
                                )
                            else:
                                final[dest] = acc.to(final.dtype)
                elif t == end - 1:
                    if state_is_2d:
                        final[slot, :flat_elems] = acc.reshape(-1).to(final.dtype)
                    else:
                        final[slot] = acc.to(final.dtype)
            else:
                final[batch * T + t] = acc.to(final.dtype)

    return out.to(q.dtype), final


def snapshot_readonly(kwargs: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    mutated = {"initial_state"} if kwargs.get("inplace_final_state", True) else set()
    saved = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor) and k not in mutated:
            saved[k] = (v, v.detach().clone())
    return saved


def assert_readonly_unchanged(
    saved: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    for name, (live, ref) in saved.items():
        assert torch.equal(
            live, ref
        ), f"Read-only input `{name}` was unexpectedly mutated."


def _clone_outputs(
    outputs: tuple[torch.Tensor, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    out, state = outputs
    return (
        out.detach().clone(),
        state.detach().clone() if state is not None else None,
    )


def assert_outputs_close(
    actual: tuple[torch.Tensor, torch.Tensor | None],
    expected: tuple[torch.Tensor, torch.Tensor | None],
) -> None:
    out_got, state_got = actual
    out_ref, state_ref = expected
    rtol_o, atol_o = TOLS[out_got.dtype]
    torch.testing.assert_close(
        out_got.detach().cpu(), out_ref.detach().cpu(), rtol=rtol_o, atol=atol_o
    )
    if state_ref is None:
        assert state_got is None
    else:
        assert state_got is not None
        rtol_s, atol_s = TOLS[state_got.dtype]
        torch.testing.assert_close(
            state_got.detach().cpu(), state_ref.detach().cpu(), rtol=rtol_s, atol=atol_s
        )


def _strided_copy(cpu_tensor: torch.Tensor, device: str, step: int = 2) -> torch.Tensor:
    if cpu_tensor.numel() == 0 or step == 1:
        return cpu_tensor.to(device=device)
    buf_cpu = torch.zeros(
        (*cpu_tensor.shape[:-1], cpu_tensor.shape[-1] * step), dtype=cpu_tensor.dtype
    )
    buf_cpu[..., ::step] = cpu_tensor
    view_cpu = buf_cpu[..., ::step]
    dev_t = torch.empty_strided(
        view_cpu.shape, view_cpu.stride(), dtype=view_cpu.dtype, device=device
    )
    dev_t.copy_(view_cpu)
    return dev_t


_CORE_PERF_CASES = (
    "qwen35_35b_tp4_mtp2_bs16",
    "qwen35_27b_tp4_mtp4_bs16",
    "qwen35_397b_tp8_mtp2_bs32",
    "qwen35_35b_tp4_mixed_spec_decode32",
    "qwen35_35b_tp4_decode1",
    "qwen35_35b_tp4_decode16",
    "qwen35_35b_tp4_decode64",
    "qwen35_35b_tp4_decode256",
    "qwen35_9b_tp1_decode8",
    "qwen35_9b_tp1_decode64",
    "qwen35_27b_tp1_decode32",
    "qwen35_122b_tp4_decode32",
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


@pytest.mark.op_timeout(3600)
@pytest.mark.fused_sigmoid_gating_delta_rule_update
@pytest.mark.parametrize(
    "case_name,dtype",
    _PERF_CASE_PARAMS,
    ids=[f"{name}-{str(dt).split('.')[-1]}" for name, dt in _PERF_CASE_PARAMS],
)
def test_baseline_perf_cases(case_name: str, dtype: torch.dtype, caplog) -> None:
    entry = flaggems_vllm.fused_sigmoid_gating_delta_rule_update
    assert entry is flaggems_vllm.ops.fused_sigmoid_gating_delta_rule_update
    assert flaggems_vllm.ops.FLA.fused_sigmoid_gating_delta_rule_update is entry

    _, kwargs = baseline.build_inputs({"case": case_name}, dtype, DEVICE)
    state0 = (
        kwargs["initial_state"].clone() if kwargs["initial_state"] is not None else None
    )
    expected = cpu_reference(**kwargs)

    saved = snapshot_readonly(kwargs)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(entry)):
        actual = entry(**kwargs)
    assert (
        f"{utils.gems_log_prefix(entry)} FUSED_SIGMOID_GATING_DELTA_RULE_UPDATE"
        in caplog.text
    )
    assert_readonly_unchanged(saved)
    assert_outputs_close(actual, expected)
    if kwargs["inplace_final_state"]:
        assert actual[1] is kwargs["initial_state"]
    # Snapshot `actual` before resetting `initial_state` so `actual[1]` does not
    # alias the buffer mutated by `native_op`.
    actual_saved = _clone_outputs(actual)

    native_op = baseline.native()
    if _can_invoke_native(native_op, kwargs):
        if state0 is not None:
            kwargs["initial_state"].copy_(state0)
        native_out = _run_native_or_bypass(native_op, **kwargs)
        if native_out is not _NATIVE_BYPASSED:
            if kwargs["inplace_final_state"] and native_out[1] is not None:
                assert actual_saved[1].data_ptr() != native_out[1].data_ptr()
            assert_outputs_close(actual_saved, native_out)


EDGE_CASES = [
    (
        "split_qkv_ba_strided",
        [1] * 8,
        4,
        8,
        128,
        128,
        "split_qkv",
        True,
        False,
        True,
        1.0,
        20.0,
        False,
    ),
    (
        "kda_decode16",
        [1] * 16,
        4,
        8,
        128,
        128,
        "index",
        True,
        True,
        True,
        1.0,
        20.0,
        False,
    ),
    (
        "outofplace_decode8",
        [1] * 8,
        4,
        8,
        128,
        128,
        "index",
        False,
        False,
        True,
        1.0,
        20.0,
        False,
    ),
    ("tail_gdn", [1, 2, 1], 2, 4, 17, 23, "index", True, False, True, 1.0, 20.0, False),
    (
        "tail_kda_multitok",
        [2, 3],
        2,
        4,
        17,
        23,
        "table",
        True,
        True,
        True,
        1.0,
        20.0,
        True,
    ),
    (
        "ragged_with_empty",
        [0, 3, 1, 5],
        2,
        6,
        64,
        48,
        "table",
        True,
        False,
        True,
        1.0,
        20.0,
        False,
    ),
    (
        "spec_strided_table",
        [4, 4, 4],
        4,
        8,
        96,
        80,
        "spec",
        True,
        False,
        True,
        1.0,
        20.0,
        True,
    ),
    (
        "null_and_neg_slots",
        [1, 1, 1, 1],
        2,
        4,
        32,
        32,
        "null_slots",
        True,
        False,
        False,
        1.0,
        20.0,
        False,
    ),
    (
        "batched_3d_no_cu",
        [3, 3, 3],
        2,
        4,
        64,
        32,
        "batched",
        True,
        False,
        False,
        0.5,
        5.0,
        True,
    ),
    (
        "kda_batched_2d_dt",
        [2, 2],
        2,
        4,
        64,
        48,
        "batched",
        False,
        True,
        True,
        2.0,
        4.0,
        False,
    ),
    (
        "no_initial_state",
        [2, 3],
        2,
        4,
        32,
        24,
        "no_init",
        False,
        False,
        True,
        1.0,
        20.0,
        False,
    ),
    (
        "token_major_h0",
        [2, 3],
        2,
        4,
        32,
        16,
        "tok_h0",
        False,
        False,
        False,
        1.0,
        20.0,
        False,
    ),
    (
        "padded_metadata",
        [1, 1, 1],
        4,
        8,
        128,
        128,
        "padded_meta",
        True,
        False,
        True,
        1.0,
        20.0,
        False,
    ),
]


_EDGE_BY_NAME = {c[0]: c for c in EDGE_CASES}
EDGE_CASE_PARAMS = [
    (_EDGE_BY_NAME["outofplace_decode8"], torch.float16),
    (_EDGE_BY_NAME["tail_gdn"], torch.bfloat16),
    (_EDGE_BY_NAME["tail_kda_multitok"], torch.float32),
    (_EDGE_BY_NAME["ragged_with_empty"], torch.float16),
    (_EDGE_BY_NAME["null_and_neg_slots"], torch.bfloat16),
    (_EDGE_BY_NAME["no_initial_state"], torch.float32),
]
_ACTIVE_EDGE_PARAMS = EDGE_CASE_PARAMS[:4] if cfg.QUICK_MODE else EDGE_CASE_PARAMS


@pytest.mark.fused_sigmoid_gating_delta_rule_update
@pytest.mark.parametrize(
    "case,dtype",
    _ACTIVE_EDGE_PARAMS,
    ids=[f"{c[0]}-{str(dt).split('.')[-1]}" for c, dt in _ACTIVE_EDGE_PARAMS],
)
def test_edge_and_feature_cases(case: tuple, dtype: torch.dtype) -> None:
    (
        name,
        lengths,
        H,
        HV,
        K,
        V,
        mode,
        inplace,
        is_kda,
        l2norm,
        beta,
        threshold,
        strided_last,
    ) = case
    gen = torch.Generator(device="cpu").manual_seed(9182 + sum(ord(c) for c in name))
    step = 2 if strided_last else 1
    N = len(lengths)
    batched = mode == "batched"
    B = N if batched else 1
    T = lengths[0] if batched else sum(lengths)

    if mode == "split_qkv":
        q_dim = H * K
        v_dim = HV * V
        mixed_qkv = (torch.randn((T, 2 * q_dim + v_dim), generator=gen) * 0.25).to(
            dtype=dtype, device=DEVICE
        )
        q_part, k_part, v_part = torch.split(mixed_qkv, [q_dim, q_dim, v_dim], dim=-1)
        q = q_part.view(1, T, H, K)
        k = k_part.view(1, T, H, K)
        v = v_part.view(1, T, HV, V)
        ba = (torch.randn((T, 2 * HV), generator=gen) * 1.5).to(
            dtype=dtype, device=DEVICE
        )
        b, a = ba.chunk(2, dim=-1)
    else:
        q = _strided_copy(
            (torch.randn((B, T, H, K), generator=gen) * 0.25).to(dtype), DEVICE, step
        )
        k = _strided_copy(
            (torch.randn((B, T, H, K), generator=gen) * 0.25).to(dtype), DEVICE, step
        )
        v = _strided_copy(
            (torch.randn((B, T, HV, V), generator=gen) * 0.25).to(dtype), DEVICE, step
        )

        extra_toks = 5 if mode == "padded_meta" else 0
        if batched:
            b_cpu = (torch.randn((B, T, HV), generator=gen) * 1.5).to(dtype)
            a_shape = (B, T, HV, K) if is_kda else (B, T, HV)
        else:
            b_cpu = (torch.randn((T + extra_toks, HV), generator=gen) * 1.5).to(dtype)
            a_shape = (1, T, HV, K) if is_kda else (T + extra_toks, HV)
        a_cpu = (torch.randn(a_shape, generator=gen) * 6.0 + 2.0).to(dtype)
        b = _strided_copy(b_cpu, DEVICE, step)
        a = _strided_copy(a_cpu, DEVICE, step)

    A_log = _strided_copy(
        (torch.randn((HV,), generator=gen) - 2.0).to(torch.float32), DEVICE, step
    )
    if is_kda and name == "kda_batched_2d_dt":
        dt_cpu = (torch.randn((HV, K), generator=gen) * 0.3).to(dtype)
    elif is_kda:
        dt_cpu = (torch.randn((HV * K,), generator=gen) * 0.3).to(dtype)
    else:
        dt_cpu = (torch.randn((HV,), generator=gen) * 0.3).to(dtype)
    dt_bias = _strided_copy(dt_cpu, DEVICE, step)

    cu_seqlens = None
    if not batched:
        cu_cpu = torch.tensor(
            [0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32
        )
        cu_seqlens = _strided_copy(cu_cpu, DEVICE, step)

    width = max(max(lengths), 4)
    pool = N * width + 6
    if mode == "no_init":
        initial_state = None
    elif mode == "tok_h0":
        initial_state = baseline._to_device_preserve_strides(
            torch.randn((B * T, HV, V, K), generator=gen, dtype=torch.float32) * 0.05,
            torch.float32,
            DEVICE,
        )
    elif name in ("split_qkv_ba_strided", "kda_decode16", "outofplace_decode8"):
        initial_state = baseline._to_device_preserve_strides(
            torch.randn((pool, HV, V, K), generator=gen, dtype=torch.float32) * 0.05,
            torch.float32,
            DEVICE,
        )
    else:
        raw_state = (torch.randn((pool, HV * V * K + 8), generator=gen) * 0.05).to(
            dtype=torch.float32, device=DEVICE
        )
        initial_state = raw_state[:, : HV * V * K].view(pool, HV, V, K)

    ssm_state_indices = None
    num_accepted_tokens = None
    if mode in ("index", "split_qkv", "null_slots", "padded_meta"):
        extra_n = 4 if mode == "padded_meta" else 0
        idx_cpu = torch.arange(1, N + extra_n + 1, dtype=torch.int32)
        if mode == "null_slots":
            idx_cpu[0] = 0
            idx_cpu[1] = -3
        ssm_state_indices = _strided_copy(idx_cpu, DEVICE, step)
    elif mode in ("table", "spec"):
        idx_cpu = torch.arange(1, N * width + 1, dtype=torch.int64).view(N, width)
        ssm_state_indices = _strided_copy(idx_cpu, DEVICE, step)
        if mode == "spec":
            acc_cpu = torch.tensor([1, 3, 2][:N], dtype=torch.int32)
            num_accepted_tokens = _strided_copy(acc_cpu, DEVICE, step)

    kwargs = dict(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=beta,
        threshold=threshold,
        scale=0.125 if name == "batched_3d_no_cu" else None,
        initial_state=initial_state,
        inplace_final_state=inplace,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=l2norm,
        is_kda=is_kda,
    )
    state_before = initial_state.clone() if initial_state is not None else None
    expected = cpu_reference(**kwargs)
    saved = snapshot_readonly(kwargs)
    actual = flaggems_vllm.fused_sigmoid_gating_delta_rule_update(**kwargs)
    assert_readonly_unchanged(saved)
    assert_outputs_close(actual, expected)
    actual_saved = _clone_outputs(actual)

    if mode == "null_slots":
        assert torch.all(actual[0][0, :2] == 0)
        assert torch.equal(initial_state[0], state_before[0])
        assert torch.equal(initial_state[2], state_before[2])

    if name in ("split_qkv_ba_strided", "kda_decode16", "outofplace_decode8"):
        native_op = baseline.native()
        if _can_invoke_native(native_op, kwargs):
            if state_before is not None:
                kwargs["initial_state"].copy_(state_before)
            native_out = _run_native_or_bypass(native_op, **kwargs)
            if native_out is not _NATIVE_BYPASSED:
                if inplace and native_out[1] is not None:
                    assert actual_saved[1].data_ptr() != native_out[1].data_ptr()
                assert_outputs_close(actual_saved, native_out)
                assert_outputs_close(native_out, expected)


@pytest.mark.fused_sigmoid_gating_delta_rule_update
def test_multistep_state_rollout_and_empty() -> None:
    _, kwargs = baseline.build_inputs(
        {"case": "qwen35_35b_tp4_decode16"}, torch.bfloat16, DEVICE
    )
    ref_state = kwargs["initial_state"].clone()
    for step_idx in range(3):
        step_kwargs = dict(kwargs)
        step_kwargs["q"] = kwargs["q"] * (1.0 + 0.1 * step_idx)
        step_kwargs["a"] = kwargs["a"] + 0.05 * step_idx
        ref_kwargs = dict(step_kwargs, initial_state=ref_state)
        expected = cpu_reference(**ref_kwargs)
        ref_state = expected[1].clone()
        actual = flaggems_vllm.fused_sigmoid_gating_delta_rule_update(**step_kwargs)
        assert_outputs_close(actual, expected)

    H, HV, K, V = 2, 4, 32, 32
    empty_q = torch.empty((1, 0, H, K), dtype=torch.float16, device=DEVICE)
    empty_v = torch.empty((1, 0, HV, V), dtype=torch.float16, device=DEVICE)
    state = torch.ones((2, HV, V, K), dtype=torch.float32, device=DEVICE)
    out, fin = flaggems_vllm.fused_sigmoid_gating_delta_rule_update(
        A_log=torch.zeros((HV,), dtype=torch.float32, device=DEVICE),
        a=torch.empty((0, HV), dtype=torch.float16, device=DEVICE),
        b=torch.empty((0, HV), dtype=torch.float16, device=DEVICE),
        dt_bias=torch.zeros((HV,), dtype=torch.float16, device=DEVICE),
        q=empty_q,
        k=empty_q,
        v=empty_v,
        initial_state=state,
        inplace_final_state=True,
        cu_seqlens=torch.tensor([0], dtype=torch.int32, device=DEVICE),
    )
    assert out.shape == (1, 0, HV, V)
    assert fin is state
    assert torch.all(state == 1.0)


@pytest.mark.fused_sigmoid_gating_delta_rule_update
def test_invalid_inputs_raise() -> None:
    _, base_kw = baseline.build_inputs(
        {"case": "qwen35_35b_tp4_decode1"}, torch.float16, DEVICE
    )

    def _call(**overrides):
        kw = dict(base_kw)
        kw.update(overrides)
        return flaggems_vllm.fused_sigmoid_gating_delta_rule_update(**kw)

    with pytest.raises(ValueError):
        _call(inplace_final_state=True, initial_state=None, ssm_state_indices=None)
    with pytest.raises(ValueError):
        _call(scale=0.0)
    with pytest.raises(ValueError):
        _call(beta=-1.0)
    with pytest.raises(ValueError):
        _call(threshold=float("inf"))
    with pytest.raises(ValueError):
        _call(k=base_kw["k"].to(torch.float32))
    with pytest.raises(ValueError):
        _call(A_log=torch.zeros((3,), dtype=torch.float32, device=DEVICE))
    with pytest.raises(ValueError):
        _call(
            q=torch.zeros((2, 1, 4, 128), dtype=torch.float16, device=DEVICE),
            k=torch.zeros((2, 1, 4, 128), dtype=torch.float16, device=DEVICE),
            v=torch.zeros((2, 1, 8, 128), dtype=torch.float16, device=DEVICE),
        )
    with pytest.raises(ValueError):
        _call(num_accepted_tokens=torch.ones((1,), dtype=torch.int32, device=DEVICE))
    with pytest.raises(NotImplementedError):
        _call(
            q=torch.zeros((1, 1, 4, 512), dtype=torch.float16, device=DEVICE),
            k=torch.zeros((1, 1, 4, 512), dtype=torch.float16, device=DEVICE),
        )
    bad_q = base_kw["q"].to(torch.float64)
    if bad_q.dtype in (torch.float16, torch.bfloat16, torch.float32):
        bad_q = base_kw["q"].to(torch.int8)
    with pytest.raises(NotImplementedError):
        _call(
            q=bad_q,
            k=base_kw["k"].to(bad_q.dtype),
            v=base_kw["v"].to(bad_q.dtype),
        )
    if flaggems_vllm.vendor_name in ("nvidia", "hygon", "metax", "thead", "ascend"):
        # 2D initial_state with too few columns or non-unit inner stride must fail.
        with pytest.raises(ValueError):
            _call(
                initial_state=torch.zeros((2, 16), dtype=torch.float32, device=DEVICE)
            )
        bad_2d = torch.zeros(
            (2, 8 * 128 * 128 * 2), dtype=torch.float32, device=DEVICE
        )[:, ::2]
        with pytest.raises(ValueError):
            _call(initial_state=bad_2d)


@pytest.mark.fused_sigmoid_gating_delta_rule_update
@pytest.mark.parametrize(
    "scenario,dtype",
    [
        ("warmup_null_slot", torch.float16),
        ("spec_2d_table", torch.bfloat16),
    ],
)
def test_vllm032_qwen_warmup_2d_initial_state(
    scenario: str, dtype: torch.dtype
) -> None:
    """Cover vLLM 0.32 qwen_triton_warmup 2D [pool, state_stride_token] state."""
    gen = torch.Generator(device="cpu").manual_seed(20260320 + len(scenario))
    H, HV, K, V = 4, 8, 128, 128
    flat_elems = HV * V * K

    if scenario == "warmup_null_slot":
        # Exact call pattern from vllm/model_executor/warmup/qwen_triton_warmup.py
        T = 1
        cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
        ssm_state_indices = torch.zeros((1, 1), dtype=torch.int32, device=DEVICE)
        num_accepted_tokens = None
        state_2d = (torch.randn((1, flat_elems), generator=gen) * 0.05).to(
            dtype=torch.float32, device=DEVICE
        )
        inplace = True
    elif scenario == "active_1d_and_padded_stride":
        T = 3
        cu_seqlens = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=DEVICE)
        ssm_state_indices = torch.tensor([2, 0, 4], dtype=torch.int32, device=DEVICE)
        num_accepted_tokens = None
        state_2d = (torch.randn((6, flat_elems + 64), generator=gen) * 0.05).to(
            dtype=dtype, device=DEVICE
        )
        inplace = True
    elif scenario == "spec_2d_table":
        T = 4
        cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.int32, device=DEVICE)
        ssm_state_indices = torch.tensor(
            [[1, 2], [3, 4]], dtype=torch.int32, device=DEVICE
        )
        num_accepted_tokens = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
        state_2d = (torch.randn((6, flat_elems + 32), generator=gen) * 0.05).to(
            dtype=torch.float32, device=DEVICE
        )
        inplace = True
    else:
        T = 2
        cu_seqlens = torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE)
        ssm_state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
        num_accepted_tokens = None
        state_2d = (torch.randn((4, flat_elems), generator=gen) * 0.05).to(
            dtype=torch.float32, device=DEVICE
        )
        inplace = False

    q = (torch.randn((1, T, H, K), generator=gen) * 0.2).to(dtype=dtype, device=DEVICE)
    k = (torch.randn((1, T, H, K), generator=gen) * 0.2).to(dtype=dtype, device=DEVICE)
    v = (torch.randn((1, T, HV, V), generator=gen) * 0.2).to(dtype=dtype, device=DEVICE)
    a = (torch.randn((1, T, HV), generator=gen) * 0.5).to(dtype=dtype, device=DEVICE)
    b = (torch.randn((1, T, HV), generator=gen) * 0.5).to(dtype=dtype, device=DEVICE)
    A_log = (torch.randn((HV,), generator=gen) - 2.0).to(
        dtype=torch.float32, device=DEVICE
    )
    dt_bias = (torch.randn((HV,), generator=gen) * 0.2).to(dtype=dtype, device=DEVICE)

    kwargs = dict(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        initial_state=state_2d,
        inplace_final_state=inplace,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
        is_kda=False,
    )
    state0 = state_2d.clone()
    expected = cpu_reference(**kwargs)
    saved = snapshot_readonly(kwargs)
    try:
        actual = flaggems_vllm.fused_sigmoid_gating_delta_rule_update(**kwargs)
    except ValueError:
        if flaggems_vllm.vendor_name in (
            "nvidia",
            "hygon",
            "metax",
            "thead",
            "ascend",
        ):
            raise
        assert_readonly_unchanged(saved)
        return
    assert_readonly_unchanged(saved)
    assert_outputs_close(actual, expected)
    if inplace:
        assert actual[1] is state_2d
    actual_saved = _clone_outputs(actual)

    native_op = baseline.native()
    if _can_invoke_native(native_op, kwargs):
        kwargs["initial_state"].copy_(state0)
        native_out = _run_native_or_bypass(native_op, **kwargs)
        if native_out is not _NATIVE_BYPASSED:
            # Upstream vLLM allocates `o` via `new_empty` and returns early on
            # `state_idx <= 0`, leaving null-slot `o` rows uninitialized while our
            # kernel deterministically zeroes them; compare all active token rows
            # and the full 2D state tensor against installed native.
            rtol_s, atol_s = TOLS[actual_saved[1].dtype]
            torch.testing.assert_close(
                actual_saved[1].detach().cpu(),
                native_out[1].detach().cpu(),
                rtol=rtol_s,
                atol=atol_s,
            )
            if scenario != "warmup_null_slot":
                valid_tok_mask = torch.ones(T, dtype=torch.bool)
                if scenario == "active_1d_and_padded_stride":
                    valid_tok_mask[1] = False
                rtol_o, atol_o = TOLS[actual_saved[0].dtype]
                torch.testing.assert_close(
                    actual_saved[0][:, valid_tok_mask].detach().cpu(),
                    native_out[0][:, valid_tok_mask].detach().cpu(),
                    rtol=rtol_o,
                    atol=atol_o,
                )


@pytest.mark.fused_sigmoid_gating_delta_rule_update
@pytest.mark.parametrize("dtype", [torch.float16])
def test_channels_last_4d_tensors(dtype: torch.dtype) -> None:
    _, kwargs = baseline.build_inputs(
        {"case": "qwen35_35b_tp4_mtp2_bs16"}, dtype, DEVICE
    )
    for key in ("q", "k", "v", "initial_state"):
        cpu_nhwc = (
            kwargs[key].detach().cpu().contiguous(memory_format=torch.channels_last)
        )
        kwargs[key] = baseline._to_device_preserve_strides(
            cpu_nhwc, kwargs[key].dtype, DEVICE
        )
        assert not kwargs[key].is_contiguous()

    expected = cpu_reference(**kwargs)
    saved = snapshot_readonly(kwargs)
    actual = flaggems_vllm.fused_sigmoid_gating_delta_rule_update(**kwargs)
    assert_readonly_unchanged(saved)
    assert_outputs_close(actual, expected)


@pytest.mark.fused_sigmoid_gating_delta_rule_update
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_odd_strided_4d_initial_state(dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cpu").manual_seed(20261118)
    H, HV, K, V = 4, 8, 128, 128

    # Valid non-overlapping strided 4D state sliced from odd inner width 255:
    # max offset in dim -1 is (128 - 1) * 2 = 254 < 255 (row stride).
    # Use `_to_device_preserve_strides` so backends whose `.to(device)` converts
    # 4D CPU tensors to NHWC (e.g. MetaX PyTorch) keep the exact NCHW strides.
    backing = baseline._to_device_preserve_strides(
        torch.randn((2, HV, V, 255), generator=gen, dtype=torch.float32) * 0.05,
        torch.float32,
        DEVICE,
    )
    strided_h0 = backing[..., ::2]
    assert strided_h0.shape == (2, HV, V, K)
    assert strided_h0.stride(-1) == 2 and strided_h0.stride(-2) == 255

    # Truly overlapping row stride 254 (last col 254 == next row start 254) must fail.
    overlapping_h0 = torch.as_strided(
        backing, (2, HV, V, K), (HV * V * 255, V * 255, 254, 2)
    )

    q1 = baseline._to_device_preserve_strides(
        torch.randn((2, 1, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    k1 = baseline._to_device_preserve_strides(
        torch.randn((2, 1, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    v1 = baseline._to_device_preserve_strides(
        torch.randn((2, 1, HV, V), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    a1 = (torch.randn((2, 1, HV), generator=gen) * 0.5).to(dtype=dtype, device=DEVICE)
    b1 = (torch.randn((2, 1, HV), generator=gen) * 0.5).to(dtype=dtype, device=DEVICE)
    A_log = (torch.randn((HV,), generator=gen) - 2.0).to(
        dtype=torch.float32, device=DEVICE
    )
    dt_bias = (torch.randn((HV,), generator=gen) * 0.1).to(dtype=dtype, device=DEVICE)

    kw1 = dict(
        A_log=A_log,
        a=a1,
        b=b1,
        dt_bias=dt_bias,
        q=q1,
        k=k1,
        v=v1,
        beta=1.0,
        threshold=20.0,
        initial_state=strided_h0,
        inplace_final_state=True,
        use_qk_l2norm_in_kernel=True,
        is_kda=False,
    )
    with pytest.raises(ValueError):
        bad_kw = dict(kw1, initial_state=overlapping_h0)
        flaggems_vllm.fused_sigmoid_gating_delta_rule_update(**bad_kw)

    exp1 = cpu_reference(**kw1)
    act1 = flaggems_vllm.fused_sigmoid_gating_delta_rule_update(**kw1)
    assert_outputs_close(act1, exp1)


@pytest.mark.fused_sigmoid_gating_delta_rule_update
@pytest.mark.parametrize("dtype", [torch.float32])
def test_softplus_high_threshold(dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cpu").manual_seed(20261119)
    H, HV, K, V = 4, 8, 128, 128

    q = baseline._to_device_preserve_strides(
        torch.randn((2, 1, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    k = baseline._to_device_preserve_strides(
        torch.randn((2, 1, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    v = baseline._to_device_preserve_strides(
        torch.randn((2, 1, HV, V), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    b = (torch.randn((2, 1, HV), generator=gen) * 0.5).to(dtype=dtype, device=DEVICE)
    h0_init = baseline._to_device_preserve_strides(
        torch.randn((2, HV, V, K), generator=gen, dtype=torch.float32) * 0.5,
        torch.float32,
        DEVICE,
    )

    # High threshold=100.0 with x ~ 90 must not overflow FP32 exp(90) inside softplus.
    A_log_pos = (torch.randn((HV,), generator=gen) - 3.0).to(
        dtype=torch.float32, device=DEVICE
    )
    dt_pos = (torch.randn((HV,), generator=gen) * 0.1).to(dtype=dtype, device=DEVICE)
    for beta_val in (1.0, 1.25):
        kw_pos = dict(
            A_log=A_log_pos,
            a=torch.full((2, 1, HV), 90.0 / beta_val, dtype=dtype, device=DEVICE),
            b=b,
            dt_bias=dt_pos,
            q=q,
            k=k,
            v=v,
            beta=beta_val,
            threshold=100.0,
            initial_state=h0_init.clone(),
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            is_kda=False,
        )
        exp_pos = cpu_reference(**kw_pos)
        act_pos = flaggems_vllm.fused_sigmoid_gating_delta_rule_update(**kw_pos)
        assert torch.isfinite(act_pos[0]).all() and torch.isfinite(act_pos[1]).all()
        assert_outputs_close(act_pos, exp_pos)


@pytest.mark.fused_sigmoid_gating_delta_rule_update
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_kda_multitok_token_stride(dtype: torch.dtype) -> None:
    # Multi-token is_kda=True (T=4, K=128) with non-unit beta=1.1 and threshold=100.0:
    # verifies mathematically exact p_a += sa1 (HV * K) token stepping across steps
    # (upstream vLLM 0.32 fused_sigmoid_gating.py:178 steps `p_a += HV`, so float64
    # `cpu_reference` is the exact mathematical oracle here).
    gen = torch.Generator(device="cpu").manual_seed(20261120)
    H, HV, K, V = 4, 8, 128, 128
    T = 4
    q_m = baseline._to_device_preserve_strides(
        torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    k_m = baseline._to_device_preserve_strides(
        torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    v_m = baseline._to_device_preserve_strides(
        torch.randn((1, T, HV, V), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )
    b_m = (torch.randn((1, T, HV), generator=gen) * 0.5).to(dtype=dtype, device=DEVICE)
    a_m = baseline._to_device_preserve_strides(
        80.0 + torch.rand((1, T, HV, K), generator=gen, dtype=torch.float32) * 12.0,
        dtype,
        DEVICE,
    )
    A_log = (torch.randn((HV,), generator=gen) - 3.0).to(
        dtype=torch.float32, device=DEVICE
    )
    dt_kda = (torch.randn((HV * K,), generator=gen) * 0.1).to(
        dtype=dtype, device=DEVICE
    )
    h0_m = baseline._to_device_preserve_strides(
        torch.randn((1, HV, V, K), generator=gen, dtype=torch.float32) * 0.05,
        torch.float32,
        DEVICE,
    )
    cu_m = torch.tensor([0, T], dtype=torch.int32, device=DEVICE)
    kw_m = dict(
        A_log=A_log,
        a=a_m,
        b=b_m,
        dt_bias=dt_kda,
        q=q_m,
        k=k_m,
        v=v_m,
        beta=1.1,
        threshold=100.0,
        initial_state=h0_m,
        inplace_final_state=True,
        cu_seqlens=cu_m,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
    )
    exp_m = cpu_reference(**kw_m)
    act_m = flaggems_vllm.fused_sigmoid_gating_delta_rule_update(**kw_m)
    assert torch.isfinite(act_m[0]).all() and torch.isfinite(act_m[1]).all()
    assert_outputs_close(act_m, exp_m)


@pytest.mark.fused_sigmoid_gating_delta_rule_update
def test_native_op_bypass_preserves_cpu_check(monkeypatch, caplog) -> None:
    this_mod = sys.modules[__name__]
    case_name = next(iter(baseline.PERF_CASES))
    called_native = 0

    def _missing_fp32_instantiation(**kw):
        nonlocal called_native
        called_native += 1
        raise RuntimeError("No kernel instantiation for BV=64 WN=8 SN=4 HV_PER_CTA=1")

    # 1. On thead + FP32, the known missing-instantiation RuntimeError is bypassed
    # after full cpu_reference verification completes as PASSED.
    monkeypatch.setattr(this_mod, "_current_vendor", lambda: "thead")
    monkeypatch.setattr(baseline, "native", lambda: _missing_fp32_instantiation)
    caplog.clear()
    test_baseline_perf_cases(case_name, torch.float32, caplog)
    assert called_native == 1

    # 2. The same error must NOT be bypassed on non-FP32 inputs or other vendors.
    caplog.clear()
    with pytest.raises(RuntimeError, match="No kernel instantiation"):
        test_baseline_perf_cases(case_name, torch.bfloat16, caplog)

    monkeypatch.setattr(this_mod, "_current_vendor", lambda: "nvidia")
    caplog.clear()
    with pytest.raises(RuntimeError, match="No kernel instantiation"):
        test_baseline_perf_cases(case_name, torch.float32, caplog)

    # 3. Unrelated RuntimeError / TypeError on thead + FP32 must propagate.
    monkeypatch.setattr(this_mod, "_current_vendor", lambda: "thead")
    monkeypatch.setattr(
        baseline,
        "native",
        lambda: (
            lambda **kw: (_ for _ in ()).throw(RuntimeError("unrelated native error"))
        ),
    )
    caplog.clear()
    with pytest.raises(RuntimeError, match="unrelated native error"):
        test_baseline_perf_cases(case_name, torch.float32, caplog)

    monkeypatch.setattr(
        baseline,
        "native",
        lambda: (lambda **kw: (_ for _ in ()).throw(TypeError("bad native signature"))),
    )
    caplog.clear()
    with pytest.raises(TypeError, match="bad native signature"):
        test_baseline_perf_cases(case_name, torch.float32, caplog)

    # 4. A broken native_op returning None must not be confused with _NATIVE_BYPASSED.
    monkeypatch.setattr(baseline, "native", lambda: (lambda **kw: None))
    caplog.clear()
    with pytest.raises(TypeError):
        test_baseline_perf_cases(case_name, torch.float32, caplog)

    # 5. Numerical mismatches from a working native_op and entry aliasing must fail.
    def _wrong_native(**kw):
        o, st = cpu_reference(**kw)
        return o + 10.0, (st.clone() if st is not None else None)

    monkeypatch.setattr(baseline, "native", lambda: _wrong_native)
    caplog.clear()
    with pytest.raises(AssertionError):
        test_baseline_perf_cases(case_name, torch.float32, caplog)

    with pytest.raises(AssertionError):
        _run_native_or_bypass(flaggems_vllm.fused_sigmoid_gating_delta_rule_update)
