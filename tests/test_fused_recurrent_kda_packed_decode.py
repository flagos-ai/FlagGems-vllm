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

import pytest
import torch

import flaggems_vllm
from baseline import fused_recurrent_kda_packed_decode as baseline

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flaggems_vllm.device
TOLS = {
    torch.float16: (3e-3, 3e-3),
    torch.bfloat16: (2e-2, 2e-2),
    torch.float32: (3e-5, 3e-5),
}


def cpu_reference(
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    mixed_f = mixed_qkv.detach().cpu().to(torch.float64)
    g_f = raw_g.detach().cpu().to(torch.float64)
    beta_f = raw_beta.detach().cpu().to(torch.float64)
    A_f = A_log.detach().cpu().to(torch.float64)
    bias_f = dt_bias.detach().cpu().to(torch.float64)

    pool, H, V, K = initial_state.shape
    B = mixed_f.shape[0]
    if scale is None:
        scale = K**-0.5

    out_dtype = out.dtype if out is not None else mixed_qkv.dtype
    state_cpu = initial_state.detach().cpu().clone()
    out_cpu = torch.zeros((1, B, H, V), dtype=torch.float64)
    if B == 0:
        return out_cpu.to(out_dtype), state_cpu

    q = mixed_f[:, : H * K].reshape(B, H, K)
    k = mixed_f[:, H * K : 2 * H * K].reshape(B, H, K)
    v = mixed_f[:, 2 * H * K :].reshape(B, H, V)

    q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * float(scale)

    bias_hk = bias_f.reshape(H, K)
    a_exp = torch.exp(A_f)
    x = g_f[0] + bias_hk.unsqueeze(0)
    if lower_bound is not None:
        gate = float(lower_bound) * torch.sigmoid(a_exp.view(1, H, 1) * x)
    else:
        softplus_x = torch.where(
            x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0)))
        )
        gate = -a_exp.view(1, H, 1) * softplus_x
    decay = torch.exp(gate)
    beta = torch.sigmoid(beta_f[0])

    indices_list = state_indices.detach().cpu().tolist()
    for i_n, slot in enumerate(indices_list):
        if slot <= 0 or slot >= pool:
            continue
        h_state = state_cpu[slot].to(torch.float64) * decay[i_n, :, None, :]
        proj_k = (h_state * k[i_n, :, None, :]).sum(dim=-1)
        delta = (v[i_n] - proj_k) * beta[i_n, :, None]
        h_state = h_state + delta[:, :, None] * k[i_n, :, None, :]
        out_cpu[0, i_n] = (h_state * q[i_n, :, None, :]).sum(dim=-1)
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
    "kimik3_tp8_decode1_fp32state",
    "kimik3_tp8_decode8_fp32state",
    "kimik3_tp8_decode32_fp32state",
    "kimik3_tp8_decode128_fp32state",
    "kimik3_tp4_decode1_fp32state",
    "kimik3_tp4_decode16_fp32state",
    "kimik3_tp4_decode64_fp32state",
    "kimik3_tp2_decode32_fp32state",
    "kimik3_tp1_decode16_fp32state",
    "kimilinear_48b_tp4_decode32_fp32state",
    "kimilinear_48b_tp1_decode32_fp32state",
    "kimik3_tp4_postconv_strided_beta_decode32_fp32state",
    "kimik3_tp4_decode64_actstate",
)


def _build_perf_case_params() -> list[tuple[str, torch.dtype]]:
    if cfg.QUICK_MODE:
        return [(name, torch.bfloat16) for name in _CORE_PERF_CASES]
    core_set = set(_CORE_PERF_CASES)
    params = [(name, dt) for name in _CORE_PERF_CASES for dt in baseline.DTYPES]
    fp32_dtypes = (torch.float32, torch.bfloat16, torch.float16)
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
@pytest.mark.fused_recurrent_kda_packed_decode
@pytest.mark.parametrize(
    "case_name,dtype",
    _PERF_CASE_PARAMS,
    ids=[f"{name}-{str(dt).split('.')[-1]}" for name, dt in _PERF_CASE_PARAMS],
)
def test_baseline_perf_cases(case_name: str, dtype: torch.dtype, caplog) -> None:
    entry = flaggems_vllm.fused_recurrent_kda_packed_decode
    assert entry is flaggems_vllm.ops.fused_recurrent_kda_packed_decode
    assert flaggems_vllm.ops.FLA.fused_recurrent_kda_packed_decode is entry
    if flaggems_vllm.vendor_name in (
        "hygon",
        "metax",
        "mthreads",
        "thead",
        "ascend",
    ):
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
    assert (
        f"{utils.gems_log_prefix(entry)} FUSED_RECURRENT_KDA_PACKED_DECODE"
        in caplog.text
    )
    assert_readonly_unchanged(saved)
    if kwargs["out"] is not None:
        assert actual[0] is kwargs["out"]
    assert actual[1] is kwargs["initial_state"]
    assert_outputs_close(actual, expected)
    actual_saved = _clone_outputs(actual)

    native_op = baseline.native()
    # enflame GCU caps grid.y at 255 while vLLM native launches grid.y = B * H.
    native_grid_overflow = (
        flaggems_vllm.vendor_name == "enflame"
        and kwargs["mixed_qkv"].shape[0] * kwargs["initial_state"].shape[1] > 255
    )
    if (
        native_op is not None
        and not native_grid_overflow
        and set(kwargs).issubset(inspect.signature(native_op).parameters)
    ):
        kwargs["initial_state"].copy_(state0)
        if kwargs["out"] is not None:
            kwargs["out"].fill_(float("nan"))
        native_out = native_op(**kwargs)
        assert_outputs_close(actual_saved, native_out)


PACKED_SHAPES = [
    (1, 1, 1, 1),
    (5, 3, 17, 23),
    (7, 4, 64, 32),
    (6, 8, 96, 128),
    (9, 12, 128, 128),
]


PACKED_SHAPE_PARAMS = [
    (PACKED_SHAPES[0], torch.float16, True, -5.0),
    (PACKED_SHAPES[1], torch.bfloat16, False, None),
    (PACKED_SHAPES[2], torch.float32, True, -5.0),
    (PACKED_SHAPES[3], torch.float16, False, None),
    (PACKED_SHAPES[4], torch.bfloat16, True, None),
]


@pytest.mark.fused_recurrent_kda_packed_decode
@pytest.mark.parametrize(
    "shape,dtype,fp32_state,lower_bound",
    PACKED_SHAPE_PARAMS[:3] if cfg.QUICK_MODE else PACKED_SHAPE_PARAMS,
)
def test_shapes_strided_and_invalid_slots(
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    fp32_state: bool,
    lower_bound: float | None,
) -> None:
    B, H, K, V = shape
    gen = torch.Generator(device="cpu").manual_seed(
        20261121 + B * 13 + H * 7 + K * 3 + V
    )
    state_dtype = torch.float32 if fp32_state else dtype
    qkv_width = 2 * H * K + H * V
    pad = 11

    mixed_host = (
        torch.randn((B, qkv_width + pad), generator=gen, dtype=torch.float32) * 0.25
    )
    mixed_qkv = baseline._to_device_preserve_strides(mixed_host, dtype, DEVICE)[
        :, :qkv_width
    ]

    g_host = torch.randn((1, B + 3, H, K), generator=gen, dtype=torch.float32) * 0.3
    raw_g = baseline._to_device_preserve_strides(g_host, dtype, DEVICE)[:, :B]

    beta_host = torch.randn((B, H + pad), generator=gen, dtype=torch.float32) * 0.4
    raw_beta = baseline._to_device_preserve_strides(beta_host, dtype, DEVICE)[
        :, :H
    ].unsqueeze(0)

    A_log = baseline._to_device_preserve_strides(
        torch.randn((H,), generator=gen, dtype=torch.float32) - 2.0,
        dtype,
        DEVICE,
    )
    dt_bias = baseline._to_device_preserve_strides(
        torch.randn((H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        DEVICE,
    )

    pool = B + 4
    state_flat = baseline._to_device_preserve_strides(
        torch.randn((pool, H * V * K + pad), generator=gen, dtype=torch.float32) * 0.05,
        state_dtype,
        DEVICE,
    )
    initial_state = state_flat[:, : H * V * K].view(pool, H, V, K)

    idx_host = torch.arange(1, B + 1, dtype=torch.int64).flip(0)
    if B >= 3:
        idx_host[-2:] = torch.tensor([0, -1], dtype=torch.int64)
    idx_buf = torch.zeros((B * 2,), dtype=torch.int64, device=DEVICE)
    idx_buf[::2] = idx_host.to(device=DEVICE)
    state_indices = idx_buf[::2]

    out_buf = torch.full((1, B + 2, H, V), float("nan"), dtype=dtype, device=DEVICE)
    out = out_buf[:, :B]

    kwargs = dict(
        mixed_qkv=mixed_qkv,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=initial_state,
        state_indices=state_indices,
        scale=K**-0.5,
        out=out,
    )
    state0 = initial_state.clone()
    expected = cpu_reference(**kwargs)
    saved = snapshot_readonly(kwargs)
    actual = flaggems_vllm.fused_recurrent_kda_packed_decode(**kwargs)
    assert_readonly_unchanged(saved)
    assert actual[0] is out and actual[1] is initial_state
    assert_outputs_close(actual, expected)
    # Slot 0 must never be modified.
    assert torch.equal(initial_state[0], state0[0])

    native_op = baseline.native()
    # Upstream vLLM 0.32 fused_recurrent_kda_packed_decode hardcodes num_warps=4,
    # which triggers a PPU SDK 2.0 ppu-llc crash (rc=139) on unaligned state slot
    # strides (pad=11) with K > 64 and float32 outputs.
    upstream_ppu_unaligned_fp32_bug = (
        flaggems_vllm.vendor_name == "thead" and dtype == torch.float32 and K > 64
    )
    if (
        native_op is not None
        and not upstream_ppu_unaligned_fp32_bug
        and set(kwargs).issubset(inspect.signature(native_op).parameters)
    ):
        actual_saved = _clone_outputs(actual)
        initial_state.copy_(state0)
        out.fill_(float("nan"))
        native_out = native_op(**kwargs)
        assert_outputs_close(actual_saved, native_out)


@pytest.mark.fused_recurrent_kda_packed_decode
@pytest.mark.parametrize("dtype", [torch.float16])
def test_multistep_and_softplus_extremes(dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cpu").manual_seed(20261122)
    B, H, K, V = 4, 4, 32, 48
    qkv_width = 2 * H * K + H * V
    state = baseline._to_device_preserve_strides(
        torch.randn((B + 2, H, V, K), generator=gen, dtype=torch.float32) * 0.05,
        torch.float32,
        DEVICE,
    )
    ref_state = state.detach().cpu().clone()
    indices = torch.arange(1, B + 1, dtype=torch.int32, device=DEVICE)
    A_log = baseline._to_device_preserve_strides(
        torch.randn((H,), generator=gen, dtype=torch.float32) - 2.5,
        torch.float32,
        DEVICE,
    )
    dt_bias = baseline._to_device_preserve_strides(
        torch.randn((H * K,), generator=gen, dtype=torch.float32) * 0.1,
        torch.float32,
        DEVICE,
    )

    for step in range(4):
        mixed_qkv = baseline._to_device_preserve_strides(
            torch.randn((B, qkv_width), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            DEVICE,
        )
        # Include large positive and negative gate inputs around threshold=20.0.
        g_vals = torch.randn((1, B, H, K), generator=gen, dtype=torch.float32) * 25.0
        raw_g = baseline._to_device_preserve_strides(g_vals, dtype, DEVICE)
        raw_beta = baseline._to_device_preserve_strides(
            torch.randn((1, B, H), generator=gen, dtype=torch.float32) * 0.5,
            dtype,
            DEVICE,
        )
        lb = -5.0 if step % 2 == 0 else None
        exp_out, ref_state = cpu_reference(
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lb,
            initial_state=ref_state,
            state_indices=indices.cpu(),
            out=None,
        )
        act_out, act_state = flaggems_vllm.fused_recurrent_kda_packed_decode(
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lb,
            initial_state=state,
            state_indices=indices,
            out=None,
        )
        assert act_state is state
        assert torch.isfinite(act_out).all() and torch.isfinite(act_state).all()
        assert_outputs_close((act_out, act_state), (exp_out, ref_state))


@pytest.mark.fused_recurrent_kda_packed_decode
def test_empty_batch_and_validation_errors() -> None:
    fn = flaggems_vllm.fused_recurrent_kda_packed_decode
    H, K, V = 4, 16, 16
    qkv_width = 2 * H * K + H * V
    empty_state = torch.ones((3, H, V, K), dtype=torch.float32, device=DEVICE)
    empty_state0 = empty_state.clone()
    empty_out = torch.empty((1, 0, H, V), dtype=torch.bfloat16, device=DEVICE)
    res = fn(
        mixed_qkv=torch.empty((0, qkv_width), dtype=torch.bfloat16, device=DEVICE),
        raw_g=torch.empty((1, 0, H, K), dtype=torch.bfloat16, device=DEVICE),
        raw_beta=torch.empty((1, 0, H), dtype=torch.bfloat16, device=DEVICE),
        A_log=torch.zeros((H,), dtype=torch.float32, device=DEVICE),
        dt_bias=torch.zeros((H * K,), dtype=torch.float32, device=DEVICE),
        lower_bound=-5.0,
        initial_state=empty_state,
        state_indices=torch.empty((0,), dtype=torch.int32, device=DEVICE),
        out=empty_out,
    )
    assert res[0] is empty_out and res[1] is empty_state
    assert torch.equal(empty_state, empty_state0)

    _, valid = baseline.build_inputs(
        {"case": "kimik3_tp8_decode8_fp32state"}, torch.bfloat16, DEVICE
    )
    fn(**valid)

    bad_qkv_dtype = valid["mixed_qkv"].to(torch.float64)
    if bad_qkv_dtype.dtype in (torch.float16, torch.bfloat16, torch.float32):
        bad_qkv_dtype = valid["mixed_qkv"].to(torch.int8)
    bad_cases = [
        ("mixed_qkv", valid["mixed_qkv"][:, :-1]),
        ("mixed_qkv", valid["mixed_qkv"].unsqueeze(0)),
        ("mixed_qkv", bad_qkv_dtype),
        ("raw_g", valid["raw_g"].squeeze(0)),
        ("raw_g", valid["raw_g"].transpose(2, 3)),
        ("raw_beta", valid["raw_beta"].squeeze(0)),
        ("A_log", valid["A_log"][:-1]),
        ("dt_bias", valid["dt_bias"][:-1]),
        ("initial_state", valid["initial_state"].transpose(2, 3)),
        ("state_indices", valid["state_indices"].to(torch.float32)),
        ("state_indices", valid["state_indices"][:-1]),
        ("scale", -0.5),
        ("scale", float("nan")),
        ("lower_bound", float("inf")),
        ("out", valid["out"].squeeze(0)),
    ]
    for key, bad_val in bad_cases:
        bad = dict(valid)
        bad[key] = bad_val
        with pytest.raises((ValueError, NotImplementedError)):
            fn(**bad)

    # Re-validate live output shape mutation on the same tensor object.
    valid["out"].squeeze_(0)
    with pytest.raises(ValueError):
        fn(**valid)
    valid["out"].unsqueeze_(0)
    fn(**valid)


@pytest.mark.fused_recurrent_kda_packed_decode
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_nn_parameter_weights_in_inference_mode_and_grad_guard(
    dtype: torch.dtype,
) -> None:
    # vLLM Kimi-K3 / KimiLinear passes self.A_log and self.dt_bias directly as
    # nn.Parameter (requires_grad=True persists inside torch.inference_mode()).
    _, kwargs = baseline.build_inputs(
        {"case": "kimik3_tp4_postconv_strided_beta_decode32_fp32state"},
        dtype,
        DEVICE,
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
            actual = flaggems_vllm.fused_recurrent_kda_packed_decode(**kwargs)
        assert actual[0] is kwargs["out"] and actual[1] is kwargs["initial_state"]
        assert_outputs_close(actual, expected)

    native_op = baseline.native()
    # enflame GCU caps grid.y at 255 while vLLM native launches grid.y = B * H.
    native_grid_overflow = (
        flaggems_vllm.vendor_name == "enflame"
        and kwargs["mixed_qkv"].shape[0] * kwargs["initial_state"].shape[1] > 255
    )
    if (
        native_op is not None
        and not native_grid_overflow
        and set(kwargs).issubset(inspect.signature(native_op).parameters)
    ):
        actual_saved = _clone_outputs(actual)
        kwargs["initial_state"].copy_(state0)
        if kwargs["out"] is not None:
            kwargs["out"].fill_(float("nan"))
        with torch.inference_mode():
            native_out = native_op(**kwargs)
        assert_outputs_close(actual_saved, native_out)

    # When autograd recording IS enabled, requires_grad=True inputs must be rejected.
    with torch.enable_grad():
        with pytest.raises(NotImplementedError, match="inference-only"):
            flaggems_vllm.fused_recurrent_kda_packed_decode(**kwargs)


@pytest.mark.fused_recurrent_kda_packed_decode
@pytest.mark.parametrize("dtype", [torch.float32])
def test_unbounded_softplus_fixed_inputs(dtype: torch.dtype) -> None:
    B, H, K, V = 2, 4, 16, 16
    qkv_width = 2 * H * K + H * V
    gen = torch.Generator(device="cpu").manual_seed(20261127)

    mixed_host = torch.randn((B, qkv_width), generator=gen, dtype=torch.float32) * 0.2
    # Zero k and v on batch item 0 so slot 1 isolates pure exp(gate) state decay:
    # at head 1 (A_log=0) and k_idx=0 (x=0), decay is exactly 0.5.
    mixed_host[0, H * K :] = 0.0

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
    g_host = x_anchors.view(1, 1, 1, K).expand(1, B, H, K) - dt_bias_hk.view(1, 1, H, K)
    dt_bias_hk.view(H, K)[1, 0] = 0.0
    g_host[:, :, 1, 0] = 0.0

    beta_host = torch.randn((1, B, H), generator=gen, dtype=torch.float32) * 0.4
    A_log = torch.tensor([-2.0, 0.0, 2.0, 4.0], dtype=torch.float32, device=DEVICE)
    dt_bias = dt_bias_hk.to(device=DEVICE)

    state0_host = torch.randn((4, H, V, K), generator=gen, dtype=torch.float32) * 0.2
    state0_host[1] = 1.0
    state0 = baseline._to_device_preserve_strides(state0_host, torch.float32, DEVICE)
    initial_state = state0.clone()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)

    kwargs = dict(
        mixed_qkv=baseline._to_device_preserve_strides(mixed_host, dtype, DEVICE),
        raw_g=baseline._to_device_preserve_strides(g_host, dtype, DEVICE),
        raw_beta=baseline._to_device_preserve_strides(beta_host, dtype, DEVICE),
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=None,
        initial_state=initial_state,
        state_indices=state_indices,
        scale=K**-0.5,
        out=None,
    )

    expected = cpu_reference(**kwargs)
    actual = flaggems_vllm.fused_recurrent_kda_packed_decode(**kwargs)
    assert actual[1] is initial_state
    torch.testing.assert_close(
        initial_state[1, 1, :, 0],
        torch.full_like(initial_state[1, 1, :, 0], 0.5),
        atol=1e-6,
        rtol=1e-6,
    )
    assert_outputs_close(actual, expected)

    native_op = baseline.native()
    if native_op is not None and set(kwargs).issubset(
        inspect.signature(native_op).parameters
    ):
        actual_saved = _clone_outputs(actual)
        kwargs["initial_state"].copy_(state0)
        native_out = native_op(**kwargs)
        assert_outputs_close(actual_saved, native_out)
