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

import math
from importlib import import_module
from inspect import signature
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_musa  # noqa: F401  # registers torch.musa before vendor detection
except ImportError:
    pass

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

triton_mamba_mixer = flaggems_vllm.mamba_mixer
_IS_ASCEND = flaggems_vllm.vendor_name == "ascend"
_USE_TORCH_REFERENCE = flaggems_vllm.vendor_name != "nvidia"
_HAS_VLLM_SELECTIVE_SCAN = False

if _USE_TORCH_REFERENCE:
    NULL_BLOCK_ID = 0
else:
    pytest.importorskip("vllm")
    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_fn,
            causal_conv1d_update,
        )
        from vllm.model_executor.layers.mamba.ops.mamba_ssm import (
            selective_scan_fn,
            selective_state_update,
        )
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
    except ImportError as exc:
        pytest.skip(
            f"Installed vLLM does not expose the Mamba-1 reference ops: {exc}",
            allow_module_level=True,
        )
    try:
        from vllm import _custom_ops

        # A compatible schema can exist without a CUDA/HIP kernel on vendor builds.
        _HAS_VLLM_SELECTIVE_SCAN = torch._C._dispatch_has_kernel_for_dispatch_key(
            "_C::selective_scan_fwd", "CUDA"
        ) and len(torch.ops._C.selective_scan_fwd.default._schema.arguments) == len(
            signature(_custom_ops.selective_scan_fwd).parameters
        )
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        _HAS_VLLM_SELECTIVE_SCAN = False


pytestmark = pytest.mark.skipif(
    flaggems_vllm.device == "cpu" or not torch_device_fn.is_available(),
    reason="MambaMixer Triton correctness tests require an accelerator",
)


@pytest.fixture(autouse=True)
def _disable_reference_tf32():
    """Compare FP32 Triton GEMMs against IEEE FP32 torch F.linear.

    Restore the previous setting so this module does not affect other tests.
    """
    if _IS_ASCEND:
        yield
        return
    touched = []
    for name in ("cuda", "musa"):
        backend = getattr(torch.backends, name, None)
        matmul = getattr(backend, "matmul", None)
        if matmul is not None and hasattr(matmul, "allow_tf32"):
            touched.append((matmul, matmul.allow_tf32))
            matmul.allow_tf32 = False
    try:
        yield
    finally:
        for matmul, previous in touched:
            matmul.allow_tf32 = previous


def _randn(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    scale: float = 1.0,
) -> torch.Tensor:
    return (torch.randn(shape, device=device, dtype=torch.float32) * scale).to(dtype)


def _make_weights(
    *,
    hidden_size: int,
    intermediate_size: int,
    state_size: int,
    time_step_rank: int,
    kernel_size: int,
    dtype: torch.dtype,
    device: torch.device,
    use_rms_norm: bool,
) -> dict[str, torch.Tensor | None]:
    """Create one shared set of Mamba-1 weights for both implementations."""
    weights: dict[str, torch.Tensor | None] = {
        "in_proj_weight": _randn(
            (2 * intermediate_size, hidden_size),
            device=device,
            dtype=dtype,
            scale=1.0 / math.sqrt(hidden_size),
        ),
        "in_proj_bias": _randn(
            (2 * intermediate_size,), device=device, dtype=dtype, scale=0.02
        ),
        "conv1d_weight": _randn(
            (intermediate_size, kernel_size),
            device=device,
            dtype=dtype,
            scale=0.15,
        ),
        "conv1d_bias": _randn(
            (intermediate_size,), device=device, dtype=dtype, scale=0.02
        ),
        "x_proj_weight": _randn(
            (time_step_rank + 2 * state_size, intermediate_size),
            device=device,
            dtype=dtype,
            scale=1.0 / math.sqrt(intermediate_size),
        ),
        "dt_proj_weight": _randn(
            (intermediate_size, time_step_rank),
            device=device,
            dtype=dtype,
            scale=1.0 / math.sqrt(time_step_rank),
        ),
        # vLLM's MambaMixer adds this bias inside selective_scan in FP32.
        "dt_proj_bias": _randn(
            (intermediate_size,),
            device=device,
            dtype=torch.float32,
            scale=0.05,
        ),
        # vLLM stores A and D in FP32 for the Mamba-1 SSM path.
        "A": -torch.exp(
            _randn(
                (intermediate_size, state_size),
                device=device,
                dtype=torch.float32,
                scale=0.1,
            )
        ),
        "D": _randn(
            (intermediate_size,),
            device=device,
            dtype=torch.float32,
            scale=0.1,
        ),
        "out_proj_weight": _randn(
            (hidden_size, intermediate_size),
            device=device,
            dtype=dtype,
            scale=1.0 / math.sqrt(intermediate_size),
        ),
        "out_proj_bias": _randn((hidden_size,), device=device, dtype=dtype, scale=0.02),
        "dt_norm_weight": None,
        "b_norm_weight": None,
        "c_norm_weight": None,
    }
    if use_rms_norm:
        weights["dt_norm_weight"] = 1.0 + _randn(
            (time_step_rank,), device=device, dtype=dtype, scale=0.02
        )
        weights["b_norm_weight"] = 1.0 + _randn(
            (state_size,), device=device, dtype=dtype, scale=0.02
        )
        weights["c_norm_weight"] = 1.0 + _randn(
            (state_size,), device=device, dtype=dtype, scale=0.02
        )

    return weights


def _clone_preserve_strides(tensor: torch.Tensor) -> torch.Tensor:
    """Clone a cache tensor without converting a transposed view to contiguous."""
    result = torch.empty_strided(
        tensor.shape,
        tensor.stride(),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    result.copy_(tensor)
    return result


def _make_cache_pair(
    *,
    cache_slots: int,
    intermediate_size: int,
    kernel_size: int,
    state_size: int,
    activation_dtype: torch.dtype,
    device: torch.device,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]:
    """
    Build vLLM's default SD Conv State layout.
    The stored tensor is [slots, K-1, I]. The view passed to MambaMixer is
    [slots, I, K-1], which is intentionally non-contiguous.
    """
    conv_storage = _randn(
        (cache_slots, kernel_size - 1, intermediate_size),
        device=device,
        dtype=activation_dtype,
        scale=0.05,
    )
    conv_initial = conv_storage.transpose(1, 2)
    ssm_initial = _randn(
        (cache_slots, intermediate_size, state_size),
        device=device,
        dtype=torch.float32,
        scale=0.02,
    )
    reference_cache = (
        _clone_preserve_strides(conv_initial),
        _clone_preserve_strides(ssm_initial),
    )
    triton_cache = (
        _clone_preserve_strides(conv_initial),
        _clone_preserve_strides(ssm_initial),
    )
    assert not reference_cache[0].is_contiguous()
    assert not triton_cache[0].is_contiguous()
    return reference_cache, triton_cache


def _rms_norm_reference(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """FP32 accumulation, matching the vLLM RMSNorm contract."""
    x_fp32 = x.float()
    y = x_fp32 * torch.rsqrt(torch.mean(x_fp32 * x_fp32, dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _ssm_transform_reference(
    conv_out: torch.Tensor,
    weights: dict[str, torch.Tensor | None],
    *,
    time_step_rank: int,
    state_size: int,
    use_rms_norm: bool,
    rms_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The projection / optional three RMSNorms / dt projection in MambaMixer."""
    x_proj = F.linear(conv_out, weights["x_proj_weight"], bias=None)
    dt, b, c = torch.split(
        x_proj,
        [time_step_rank, state_size, state_size],
        dim=-1,
    )
    if use_rms_norm:
        dt = _rms_norm_reference(dt, weights["dt_norm_weight"], rms_norm_eps)
        b = _rms_norm_reference(b, weights["b_norm_weight"], rms_norm_eps)
        c = _rms_norm_reference(c, weights["c_norm_weight"], rms_norm_eps)

    dt = F.linear(dt, weights["dt_proj_weight"], bias=None)
    return dt, b, c


def _torch_selective_scan_reference(
    u: torch.Tensor,
    ssm_state: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    z: torch.Tensor | None,
    delta_bias: torch.Tensor | None,
    *,
    query_start_loc: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    null_block_id: int,
) -> torch.Tensor:
    """FP32 sequential SSM reference when the native vLLM scan is unavailable."""
    intermediate_size, total_tokens = u.shape
    state_size = A.shape[1]
    out = torch.empty_like(u)
    if query_start_loc is None:
        starts = [0]
        ends = [total_tokens]
    else:
        qsl = query_start_loc.tolist()
        starts = qsl[:-1]
        ends = qsl[1:]
    num_seqs = len(starts)
    c_idx = (
        cache_indices.tolist() if cache_indices is not None else list(range(num_seqs))
    )
    h_init = (
        has_initial_state.tolist()
        if has_initial_state is not None
        else [False] * num_seqs
    )
    A_f = A.float()
    D_f = D.float()
    db_f = delta_bias.float() if delta_bias is not None else None
    for s in range(num_seqs):
        s_start, s_end = starts[s], ends[s]
        slot = c_idx[s]
        slot_valid = slot != null_block_id and slot >= 0
        if slot_valid and h_init[s]:
            state = ssm_state[slot].float().clone()
        else:
            state = torch.zeros(
                (intermediate_size, state_size), device=u.device, dtype=torch.float32
            )
        for t in range(s_start, s_end):
            u_t = u[:, t].float()
            dt_t = delta[:, t].float()
            if db_f is not None:
                dt_t = dt_t + db_f
            dt_t = F.softplus(dt_t)
            b_t = B[:, t].float()
            c_t = C[:, t].float()
            d_a = torch.exp(dt_t[:, None] * A_f)
            d_b = dt_t[:, None] * b_t[None, :]
            state = state * d_a + d_b * u_t[:, None]
            y_t = (state * c_t[None, :]).sum(dim=-1) + D_f * u_t
            if z is not None:
                y_t = y_t * F.silu(z[:, t].float())
            out[:, t] = y_t.to(out.dtype)
        if slot_valid and s_end > s_start:
            ssm_state[slot].copy_(state.to(ssm_state.dtype))
    return out


def _torch_causal_conv_reference(
    x,
    weight,
    bias,
    conv_state,
    query_start_loc,
    cache_indices,
    has_initial_state,
    activation,
):
    channels, _ = x.shape
    history_width = weight.shape[-1] - 1
    result = torch.empty_like(x)
    offsets = query_start_loc.tolist()
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        slot = cache_indices[i]
        valid = slot >= 0 and slot != NULL_BLOCK_ID
        history = x.new_zeros((channels, history_width), dtype=torch.float32)
        if valid and has_initial_state[i]:
            history = conv_state[slot].float()
        samples = torch.cat((history, x[:, start:end].float()), dim=-1)
        window = samples.unfold(-1, history_width + 1, 1)
        y = (window * weight.float()[:, None, :]).sum(-1)
        if bias is not None:
            y = y + bias.float()[:, None]
        result[:, start:end] = F.silu(y) if activation else y
        if valid:
            conv_state[slot].copy_(samples[:, -history_width:])
    return result


def _vllm_prefill_reference(
    hidden_states: torch.Tensor,
    weights: dict[str, torch.Tensor | None],
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    use_rms_norm: bool,
    rms_norm_eps: float,
    activation: str,
) -> torch.Tensor:
    """Reference for the pure-prefill branch of MambaMixer.forward_impl."""
    if hidden_states.device.type == "npu":
        cpu_conv_state, cpu_ssm_state = conv_state.cpu(), ssm_state.cpu()
        result = _vllm_prefill_reference(
            hidden_states.cpu(),
            {name: w.cpu() if w is not None else None for name, w in weights.items()},
            cpu_conv_state,
            cpu_ssm_state,
            query_start_loc.cpu(),
            cache_indices.cpu(),
            has_initial_state.cpu(),
            use_rms_norm=use_rms_norm,
            rms_norm_eps=rms_norm_eps,
            activation=activation,
        )
        conv_state.copy_(cpu_conv_state)
        ssm_state.copy_(cpu_ssm_state)
        return result.to(hidden_states.device)
    intermediate_size = weights["conv1d_weight"].shape[0]
    state_size = (
        weights["x_proj_weight"].shape[0] - weights["dt_proj_weight"].shape[1]
    ) // 2
    time_step_rank = weights["dt_proj_weight"].shape[1]
    projected = F.linear(
        hidden_states,
        weights["in_proj_weight"],
        weights["in_proj_bias"],
    )
    x, gate = projected.split(intermediate_size, dim=-1)
    if _USE_TORCH_REFERENCE:
        conv_out = _torch_causal_conv_reference(
            x.transpose(0, 1),
            weights["conv1d_weight"],
            weights["conv1d_bias"],
            conv_state,
            query_start_loc,
            cache_indices.tolist(),
            has_initial_state.tolist(),
            activation,
        )
    else:
        # vLLM causal_conv1d_fn expects [I, T] and mutates Conv State in-place.
        conv_out = causal_conv1d_fn(
            x.transpose(0, 1),
            weights["conv1d_weight"],
            weights["conv1d_bias"],
            conv_state,
            query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            null_block_id=NULL_BLOCK_ID,
        )
    dt, b, c = _ssm_transform_reference(
        conv_out.transpose(0, 1).contiguous(),
        weights,
        time_step_rank=time_step_rank,
        state_size=state_size,
        use_rms_norm=use_rms_norm,
        rms_norm_eps=rms_norm_eps,
    )
    # vLLM selective_scan_fn writes the gated result into its z argument.
    scan_gate = gate.transpose(0, 1).contiguous()
    if _HAS_VLLM_SELECTIVE_SCAN and not _USE_TORCH_REFERENCE:
        scan_out = selective_scan_fn(
            conv_out,
            ssm_state,
            dt.transpose(0, 1).contiguous(),
            weights["A"],
            b.transpose(0, 1).contiguous(),
            c.transpose(0, 1).contiguous(),
            weights["D"],
            scan_gate,
            weights["dt_proj_bias"],
            delta_softplus=True,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            null_block_id=NULL_BLOCK_ID,
        )
    else:
        scan_out = _torch_selective_scan_reference(
            conv_out,
            ssm_state,
            dt.transpose(0, 1).contiguous(),
            weights["A"],
            b.transpose(0, 1).contiguous(),
            c.transpose(0, 1).contiguous(),
            weights["D"],
            scan_gate,
            weights["dt_proj_bias"],
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            null_block_id=NULL_BLOCK_ID,
        )
    return F.linear(
        scan_out.transpose(0, 1).contiguous(),
        weights["out_proj_weight"],
        weights["out_proj_bias"],
    )


def _vllm_decode_reference(
    hidden_states: torch.Tensor,
    weights: dict[str, torch.Tensor | None],
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    use_rms_norm: bool,
    rms_norm_eps: float,
    activation: str,
) -> torch.Tensor:
    """Reference for the one-token-per-sequence decode branch of MambaMixer."""
    if _USE_TORCH_REFERENCE:
        return _vllm_prefill_reference(
            hidden_states,
            weights,
            conv_state,
            ssm_state,
            torch.arange(
                hidden_states.shape[0] + 1,
                device=hidden_states.device,
                dtype=torch.int32,
            ),
            cache_indices,
            torch.ones_like(cache_indices, dtype=torch.bool),
            use_rms_norm=use_rms_norm,
            rms_norm_eps=rms_norm_eps,
            activation=activation,
        )
    intermediate_size = weights["conv1d_weight"].shape[0]
    state_size = (
        weights["x_proj_weight"].shape[0] - weights["dt_proj_weight"].shape[1]
    ) // 2
    time_step_rank = weights["dt_proj_weight"].shape[1]
    projected = F.linear(
        hidden_states,
        weights["in_proj_weight"],
        weights["in_proj_bias"],
    )
    x, gate = projected.split(intermediate_size, dim=-1)
    # causal_conv1d_update expects [batch, I] for one-token decode.
    conv_out = causal_conv1d_update(
        x.contiguous(),
        conv_state,
        weights["conv1d_weight"],
        weights["conv1d_bias"],
        activation=activation,
        conv_state_indices=cache_indices,
        null_block_id=NULL_BLOCK_ID,
    )
    dt, b, c = _ssm_transform_reference(
        conv_out,
        weights,
        time_step_rank=time_step_rank,
        state_size=state_size,
        use_rms_norm=use_rms_norm,
        rms_norm_eps=rms_norm_eps,
    )
    scan_out = torch.empty_like(conv_out)
    selective_state_update(
        ssm_state,
        conv_out,
        dt,
        weights["A"],
        b,
        c,
        weights["D"],
        weights["dt_proj_bias"],
        z=gate,
        dt_softplus=True,
        state_batch_indices=cache_indices,
        dst_state_batch_indices=cache_indices,
        null_block_id=NULL_BLOCK_ID,
        out=scan_out,
    )
    return F.linear(
        scan_out,
        weights["out_proj_weight"],
        weights["out_proj_bias"],
    )


def _assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    dtype: torch.dtype,
    *,
    name: str,
) -> None:
    # Keep thresholds consistent with benchmark/test_mamba_mixer_perf.py.
    # The SSM state itself is FP32 even for FP16/BF16 activations; using the
    # same end-to-end threshold is intentional for this integration test.
    if dtype == torch.bfloat16:
        atol, rtol = 3e-2, 3e-2
    elif dtype == torch.float16:
        atol, rtol = 1e-2, 1e-2
    elif dtype == torch.float32:
        atol, rtol = 1e-3, 1e-3
    else:
        raise AssertionError(f"unexpected dtype in correctness test: {dtype}")
    torch.testing.assert_close(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
        msg=lambda msg: f"{name} mismatch: {msg}",
    )


@pytest.mark.mamba_mixer
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
@pytest.mark.parametrize("use_rms_norm", [False, True], ids=["no-rmsnorm", "rmsnorm"])
def test_mamba_mixer_prefill_matches_vllm(dtype, use_rms_norm):
    """Packed variable-length Prefill, including short sequences and cache reuse."""
    device = torch.device(flaggems_vllm.device, torch_device_fn.current_device())
    torch.manual_seed(2026)
    hidden_size = 64
    intermediate_size = 128
    state_size = 16
    time_step_rank = 8
    kernel_size = 4
    batch_size = 2
    seq_lens = (2, 5)  # first sequence is shorter than K-1
    num_actual_tokens = sum(seq_lens)
    padded_tokens = num_actual_tokens + 2
    cache_slots = batch_size + 1
    rms_norm_eps = 1e-5
    activation = "silu"
    weights = _make_weights(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        state_size=state_size,
        time_step_rank=time_step_rank,
        kernel_size=kernel_size,
        dtype=dtype,
        device=device,
        use_rms_norm=use_rms_norm,
    )
    reference_cache, triton_cache = _make_cache_pair(
        cache_slots=cache_slots,
        intermediate_size=intermediate_size,
        kernel_size=kernel_size,
        state_size=state_size,
        activation_dtype=dtype,
        device=device,
    )
    conv_state_ref, ssm_state_ref = reference_cache
    conv_state_tri, ssm_state_tri = triton_cache
    hidden_states = _randn(
        (padded_tokens, hidden_size),
        device=device,
        dtype=dtype,
        scale=0.2,
    )
    query_start_loc = torch.tensor(
        [0, seq_lens[0], num_actual_tokens],
        dtype=torch.int32,
        device=device,
    )
    # Cache slot zero is vLLM's NULL_BLOCK_ID.
    cache_indices = torch.tensor([1, 2], dtype=torch.int32, device=device)
    # Exercise both a fresh request and a request continuing from cache.
    has_initial_state = torch.tensor([False, True], dtype=torch.bool, device=device)
    with torch.inference_mode():
        expected = _vllm_prefill_reference(
            hidden_states[:num_actual_tokens],
            weights,
            conv_state_ref,
            ssm_state_ref,
            query_start_loc,
            cache_indices,
            has_initial_state,
            use_rms_norm=use_rms_norm,
            rms_norm_eps=rms_norm_eps,
            activation=activation,
        )
        sentinel = 123.0
        output_storage = torch.full(
            (padded_tokens, 2 * hidden_size),
            sentinel,
            dtype=dtype,
            device=device,
        )
        output = output_storage[:, ::2]
        actual = triton_mamba_mixer(
            hidden_states,
            weights["in_proj_weight"],
            weights["conv1d_weight"],
            weights["x_proj_weight"],
            weights["dt_proj_weight"],
            weights["A"],
            weights["D"],
            weights["out_proj_weight"],
            in_proj_bias=weights["in_proj_bias"],
            conv1d_bias=weights["conv1d_bias"],
            dt_proj_bias=weights["dt_proj_bias"],
            out_proj_bias=weights["out_proj_bias"],
            conv_state=conv_state_tri,
            ssm_state=ssm_state_tri,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            dt_norm_weight=weights["dt_norm_weight"],
            b_norm_weight=weights["b_norm_weight"],
            c_norm_weight=weights["c_norm_weight"],
            use_rms_norm=use_rms_norm,
            rms_norm_eps=rms_norm_eps,
            activation=activation,
            output=output,
            num_actual_tokens=num_actual_tokens,
            null_block_id=NULL_BLOCK_ID,
        )
        torch_device_fn.synchronize()
    _assert_close(
        actual[:num_actual_tokens],
        expected,
        dtype,
        name="Prefill output",
    )

    assert actual is output
    assert torch.all(output_storage[:, 1::2] == sentinel).item()
    # Padding rows must not be touched by the candidate.
    assert torch.equal(
        actual[num_actual_tokens:],
        torch.full_like(actual[num_actual_tokens:], sentinel),
    )
    _assert_close(
        conv_state_tri,
        conv_state_ref,
        dtype,
        name="Prefill Conv State",
    )
    _assert_close(
        ssm_state_tri,
        ssm_state_ref,
        dtype,
        name="Prefill SSM State",
    )


@pytest.mark.mamba_mixer
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
@pytest.mark.parametrize("use_rms_norm", [False, True], ids=["no-rmsnorm", "rmsnorm"])
def test_mamba_mixer_decode_matches_vllm(dtype, use_rms_norm):
    """One-token-per-sequence Decode with non-contiguous vLLM Conv State."""
    device = torch.device(flaggems_vllm.device, torch_device_fn.current_device())
    torch.manual_seed(2027)
    hidden_size = 64
    intermediate_size = 128
    state_size = 16
    time_step_rank = 8
    kernel_size = 4
    batch_size = 8
    cache_slots = batch_size + 1
    rms_norm_eps = 1e-5
    activation = "silu"

    weights = _make_weights(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        state_size=state_size,
        time_step_rank=time_step_rank,
        kernel_size=kernel_size,
        dtype=dtype,
        device=device,
        use_rms_norm=use_rms_norm,
    )
    reference_cache, triton_cache = _make_cache_pair(
        cache_slots=cache_slots,
        intermediate_size=intermediate_size,
        kernel_size=kernel_size,
        state_size=state_size,
        activation_dtype=dtype,
        device=device,
    )
    conv_state_ref, ssm_state_ref = reference_cache
    conv_state_tri, ssm_state_tri = triton_cache
    hidden_states = _randn(
        (batch_size, hidden_size),
        device=device,
        dtype=dtype,
        scale=0.2,
    )
    cache_indices = torch.arange(1, batch_size + 1, dtype=torch.int32, device=device)
    with torch.inference_mode():
        expected = _vllm_decode_reference(
            hidden_states,
            weights,
            conv_state_ref,
            ssm_state_ref,
            cache_indices,
            use_rms_norm=use_rms_norm,
            rms_norm_eps=rms_norm_eps,
            activation=activation,
        )
        actual = triton_mamba_mixer(
            hidden_states,
            weights["in_proj_weight"],
            weights["conv1d_weight"],
            weights["x_proj_weight"],
            weights["dt_proj_weight"],
            weights["A"],
            weights["D"],
            weights["out_proj_weight"],
            in_proj_bias=weights["in_proj_bias"],
            conv1d_bias=weights["conv1d_bias"],
            dt_proj_bias=weights["dt_proj_bias"],
            out_proj_bias=weights["out_proj_bias"],
            conv_state=conv_state_tri,
            ssm_state=ssm_state_tri,
            cache_indices=cache_indices,
            # is_decode=True and has_initial_state=None means read the
            # existing Conv/SSM state for each sequence.
            is_decode=True,
            dt_norm_weight=weights["dt_norm_weight"],
            b_norm_weight=weights["b_norm_weight"],
            c_norm_weight=weights["c_norm_weight"],
            use_rms_norm=use_rms_norm,
            rms_norm_eps=rms_norm_eps,
            activation=activation,
            null_block_id=NULL_BLOCK_ID,
        )
        torch_device_fn.synchronize()
    _assert_close(actual, expected, dtype, name="Decode output")
    _assert_close(
        conv_state_tri,
        conv_state_ref,
        dtype,
        name="Decode Conv State",
    )
    _assert_close(
        ssm_state_tri,
        ssm_state_ref,
        dtype,
        name="Decode SSM State",
    )


@pytest.mark.mamba_mixer
def test_mamba_mixer_export_and_vendor_dispatch():
    assert "mamba_mixer" in flaggems_vllm.ops.__all__
    assert callable(flaggems_vllm.ops.mamba_mixer)
    assert callable(flaggems_vllm.mamba_mixer)
    if _IS_ASCEND:
        from flaggems_vllm.runtime.backend._ascend.ops.mamba_mixer import (
            mamba_mixer as ascend_mamba_mixer,
        )

        assert flaggems_vllm.mamba_mixer is ascend_mamba_mixer
    elif flaggems_vllm.vendor_name == "hygon":
        from flaggems_vllm.runtime.backend._hygon.ops.mamba_mixer import (
            mamba_mixer as hygon_mamba_mixer,
        )

        assert flaggems_vllm.mamba_mixer is hygon_mamba_mixer
    elif flaggems_vllm.vendor_name == "metax":
        from flaggems_vllm.runtime.backend._metax.ops.mamba_mixer import (
            mamba_mixer as metax_mamba_mixer,
        )

        assert flaggems_vllm.mamba_mixer is metax_mamba_mixer
    elif flaggems_vllm.vendor_name == "mthreads":
        from flaggems_vllm.runtime.backend._mthreads.ops.mamba_mixer import (
            mamba_mixer as mthreads_mamba_mixer,
        )

        assert flaggems_vllm.mamba_mixer is mthreads_mamba_mixer
    elif flaggems_vllm.vendor_name == "thead":
        from flaggems_vllm.runtime.backend._thead.ops.mamba_mixer import (
            mamba_mixer as thead_mamba_mixer,
        )

        assert flaggems_vllm.mamba_mixer is thead_mamba_mixer
    elif flaggems_vllm.vendor_name == "nvidia":
        assert flaggems_vllm.mamba_mixer is flaggems_vllm.ops.mamba_mixer


@pytest.mark.mamba_mixer
@pytest.mark.parametrize(
    "dtype,state_size",
    [
        (torch.float16, 16),
        (torch.bfloat16, 16),
        (torch.float32, 16),
        (torch.float32, 64),
    ],
    ids=["fp16", "bf16", "fp32", "fp32-wide-state"],
)
@pytest.mark.parametrize("use_rms_norm", [False, True], ids=["no-rmsnorm", "rmsnorm"])
def test_mamba_mixer_prefill_multi_chunk_matches_reference(
    dtype, state_size, use_rms_norm
):
    """Multi-chunk variable-length prefill across scan tile boundaries."""
    device = torch.device(flaggems_vllm.device, torch_device_fn.current_device())
    torch.manual_seed(2028)
    hidden_size = 64
    intermediate_size = 128
    time_step_rank = 8
    kernel_size = 4
    seq_lens = (3, 131, 64)
    batch_size = len(seq_lens)
    num_actual_tokens = sum(seq_lens)
    cache_slots = batch_size + 1
    rms_norm_eps = 1e-5
    activation = "silu"
    weights = _make_weights(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        state_size=state_size,
        time_step_rank=time_step_rank,
        kernel_size=kernel_size,
        dtype=dtype,
        device=device,
        use_rms_norm=use_rms_norm,
    )
    reference_cache, triton_cache = _make_cache_pair(
        cache_slots=cache_slots,
        intermediate_size=intermediate_size,
        kernel_size=kernel_size,
        state_size=state_size,
        activation_dtype=dtype,
        device=device,
    )
    conv_state_ref, ssm_state_ref = reference_cache
    conv_state_tri, ssm_state_tri = triton_cache
    hidden_states = _randn(
        (num_actual_tokens, hidden_size),
        device=device,
        dtype=dtype,
        scale=0.15,
    )
    query_start_loc = torch.tensor(
        [0, seq_lens[0], seq_lens[0] + seq_lens[1], num_actual_tokens],
        dtype=torch.int32,
        device=device,
    )
    # Slot 0 is NULL_BLOCK_ID and must remain untouched.
    cache_indices = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    has_initial_state = torch.tensor(
        [True, False, True], dtype=torch.bool, device=device
    )
    with torch.inference_mode():
        expected = _vllm_prefill_reference(
            hidden_states,
            weights,
            conv_state_ref,
            ssm_state_ref,
            query_start_loc,
            cache_indices,
            has_initial_state,
            use_rms_norm=use_rms_norm,
            rms_norm_eps=rms_norm_eps,
            activation=activation,
        )
        actual = triton_mamba_mixer(
            hidden_states,
            weights["in_proj_weight"],
            weights["conv1d_weight"],
            weights["x_proj_weight"],
            weights["dt_proj_weight"],
            weights["A"],
            weights["D"],
            weights["out_proj_weight"],
            in_proj_bias=weights["in_proj_bias"],
            conv1d_bias=weights["conv1d_bias"],
            dt_proj_bias=weights["dt_proj_bias"],
            out_proj_bias=weights["out_proj_bias"],
            conv_state=conv_state_tri,
            ssm_state=ssm_state_tri,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            dt_norm_weight=weights["dt_norm_weight"],
            b_norm_weight=weights["b_norm_weight"],
            c_norm_weight=weights["c_norm_weight"],
            use_rms_norm=use_rms_norm,
            rms_norm_eps=rms_norm_eps,
            activation=activation,
            null_block_id=NULL_BLOCK_ID,
        )
        torch_device_fn.synchronize()
    _assert_close(actual, expected, dtype, name="Multi-chunk prefill output")
    _assert_close(
        conv_state_tri,
        conv_state_ref,
        dtype,
        name="Multi-chunk prefill Conv State",
    )
    _assert_close(
        ssm_state_tri,
        ssm_state_ref,
        dtype,
        name="Multi-chunk prefill SSM State",
    )


@pytest.mark.mamba_mixer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "nvidia", reason="NVIDIA Hopper prefill"
)
@pytest.mark.parametrize(
    "lengths,state_size,dtype,expected_paths",
    [
        pytest.param((24, 38), 16, torch.float16, (False, False), id="average-31"),
        pytest.param((24, 40), 9, torch.bfloat16, (True, True), id="average-32"),
        pytest.param((32,) * 16, 16, torch.float32, (True, True), id="16-sequences"),
        pytest.param((32,) * 17, 16, torch.bfloat16, (False, True), id="17-sequences"),
        pytest.param((41,), 17, torch.float16, (True, False), id="state-size-17"),
        pytest.param(
            (1, 0, 108, 21), 16, torch.bfloat16, (True, True), id="mixed-cache"
        ),
        pytest.param((71,), 16, torch.float32, (True, True), id="no-cache"),
        pytest.param((0,), 16, torch.float32, (False, False), id="zero-tokens"),
    ],
)
def test_mamba_mixer_hopper_prefill_boundaries(
    monkeypatch, lengths, state_size, dtype, expected_paths
):
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (9, 0):
        pytest.skip("Hopper compute capability required")

    mixer = import_module("flaggems_vllm.ops.mamba_mixer")
    torch.manual_seed(2030)
    hidden_size, intermediate_size, kernel_size = 64, 70, 7
    total_tokens = sum(lengths)
    weights = _make_weights(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        state_size=state_size,
        time_step_rank=8,
        kernel_size=kernel_size,
        dtype=dtype,
        device=device,
        use_rms_norm=True,
    )
    hidden = _randn(
        (total_tokens + 3, hidden_size), device=device, dtype=dtype, scale=0.1
    )
    options = dict(
        activation=None,
        use_rms_norm=True,
        num_actual_tokens=total_tokens,
    )
    conv_initial = ssm_initial = None
    if len(lengths) > 1 or state_size > 16:
        cache_slots = len(lengths) + 1
        conv_initial = _randn(
            (cache_slots, kernel_size - 1, intermediate_size),
            device=device,
            dtype=torch.float32,
            scale=0.02,
        ).transpose(1, 2)
        ssm_initial = _randn(
            (cache_slots, state_size, intermediate_size),
            device=device,
            dtype=dtype,
            scale=0.02,
        ).transpose(1, 2)
        slots = list(range(1, cache_slots))
        if 0 in lengths:
            slots[-2:] = [NULL_BLOCK_ID, -1]
        options.update(
            query_start_loc=torch.tensor(
                [0, *accumulate(lengths)], dtype=torch.int32, device=device
            ),
            cache_indices=torch.tensor(slots, dtype=torch.int32, device=device),
            has_initial_state=torch.ones(len(lengths), dtype=torch.bool, device=device),
        )

    def run():
        output = torch.full_like(hidden, 123)
        conv = (
            _clone_preserve_strides(conv_initial) if conv_initial is not None else None
        )
        ssm = _clone_preserve_strides(ssm_initial) if ssm_initial is not None else None
        with torch.inference_mode():
            result = triton_mamba_mixer(
                hidden,
                **weights,
                **options,
                output=output,
                conv_state=conv,
                ssm_state=ssm,
            )
        assert result is output
        assert torch.equal(
            output[total_tokens:], torch.full_like(output[total_tokens:], 123)
        )
        return output, conv, ssm

    # The same input through the original kernels isolates the effect of tiling.
    with monkeypatch.context() as reference:
        reference.setattr(mixer, "device", SimpleNamespace(vendor_name="generic"))
        expected = run()

    conv_launch = MagicMock()
    conv_launch.__getitem__.side_effect = (
        mixer._mamba_conv1d_tiled_prefill_kernel.__getitem__
    )
    scan_launch = MagicMock()
    scan_launch.__getitem__.side_effect = (
        mixer._mamba_chunked_prefill_scan_kernel.__getitem__
    )
    monkeypatch.setattr(mixer, "_mamba_conv1d_tiled_prefill_kernel", conv_launch)
    monkeypatch.setattr(mixer, "_mamba_chunked_prefill_scan_kernel", scan_launch)
    actual = run()
    assert (
        conv_launch.__getitem__.called,
        scan_launch.__getitem__.called,
    ) == expected_paths

    for name, result, baseline in zip(
        ("output", "conv cache", "SSM cache"), actual, expected
    ):
        if baseline is not None:
            _assert_close(result, baseline, result.dtype, name=name)


@pytest.mark.mamba_mixer
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX prefill tiles")
@pytest.mark.parametrize(
    "with_cache,state_size,total_tokens",
    [(False, 9, 197), (True, 9, 197), (True, 16, 2567)],
    ids=["no-cache", "packed-cache", "long-prefill-tle-eligible"],
)
def test_mamba_mixer_metax_prefill_tiles(with_cache, state_size, total_tokens):
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16
    torch.manual_seed(2029)
    weights = _make_weights(
        hidden_size=32,
        intermediate_size=70,
        time_step_rank=16,
        state_size=state_size,
        kernel_size=7,
        dtype=dtype,
        device=device,
        use_rms_norm=False,
    )
    hidden_states = _randn((total_tokens, 32), device=device, dtype=dtype, scale=0.15)
    reference_cache_args = {}
    metax_cache_args = {}
    if with_cache:
        reference, metax = _make_cache_pair(
            cache_slots=5,
            intermediate_size=70,
            kernel_size=7,
            state_size=state_size,
            activation_dtype=dtype,
            device=device,
        )
        metadata = {
            "query_start_loc": torch.tensor(
                [0, 0, 1, 97, 104, total_tokens], dtype=torch.int32, device=device
            ),
            "cache_indices": torch.tensor(
                [4, 1, -1, 0, 2], dtype=torch.int32, device=device
            ),
            "has_initial_state": torch.ones(5, dtype=torch.bool, device=device),
        }
        reference_cache_args = dict(
            conv_state=reference[0], ssm_state=reference[1], **metadata
        )
        metax_cache_args = dict(conv_state=metax[0], ssm_state=metax[1], **metadata)

    with torch.inference_mode():
        expected = flaggems_vllm.ops.mamba_mixer(
            hidden_states, **weights, activation=None, **reference_cache_args
        )
        actual = triton_mamba_mixer(
            hidden_states, **weights, activation=None, **metax_cache_args
        )
    _assert_close(actual, expected, dtype, name="MetaX prefill output")
    if with_cache:
        _assert_close(metax[0], reference[0], dtype, name="MetaX prefill Conv State")
        _assert_close(metax[1], reference[1], dtype, name="MetaX prefill SSM State")


@pytest.mark.mamba_mixer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "mthreads",
    reason="MThreads dispatch log test",
)
def test_mamba_mixer_mthreads_dispatch_log(caplog):
    from . import accuracy_utils as utils

    device = torch.device(flaggems_vllm.device, torch_device_fn.current_device())
    torch.manual_seed(2031)
    weights = _make_weights(
        hidden_size=64,
        intermediate_size=128,
        state_size=16,
        time_step_rank=8,
        kernel_size=4,
        dtype=torch.float16,
        device=device,
        use_rms_norm=False,
    )
    hidden_states = _randn((2, 64), device=device, dtype=torch.float16, scale=0.2)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(triton_mamba_mixer)):
        with torch.inference_mode():
            triton_mamba_mixer(
                hidden_states,
                **weights,
                is_decode=True,
                activation="silu",
            )
    assert f"{utils.gems_log_prefix(triton_mamba_mixer)} MAMBA_MIXER" in caplog.text


@pytest.mark.mamba_mixer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "mthreads",
    reason="MThreads kernel coverage tests",
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
@pytest.mark.parametrize("state_size", [9, 16, 32], ids=["s9", "s16", "s32"])
def test_mamba_mixer_mthreads_extended_shapes(dtype, state_size):
    """Cover MThreads Split-K GEMM, fused decode scan, and single-kernel chunked scan."""
    from . import conftest as cfg

    if cfg.QUICK_MODE and (dtype == torch.float32 or state_size == 32):
        pytest.skip("Skipped in --quick mode")

    device = torch.device(flaggems_vllm.device, torch_device_fn.current_device())
    torch.manual_seed(2032 + state_size)

    # 1. Batch-8 decode at production hidden=768, intermediate=1536 (exercises Split-K + fused dt scan).
    if state_size == 16:
        hidden_size, intermediate_size, rank, kernel_size = 768, 1536, 48, 4
        batch = 8
        weights = _make_weights(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            state_size=state_size,
            time_step_rank=rank,
            kernel_size=kernel_size,
            dtype=dtype,
            device=device,
            use_rms_norm=True,
        )
        ref_cache, tri_cache = _make_cache_pair(
            cache_slots=batch + 1,
            intermediate_size=intermediate_size,
            kernel_size=kernel_size,
            state_size=state_size,
            activation_dtype=dtype,
            device=device,
        )
        hidden_states = _randn(
            (batch, hidden_size), device=device, dtype=dtype, scale=0.2
        )
        cache_indices = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
        with torch.inference_mode():
            expected = _vllm_decode_reference(
                hidden_states,
                weights,
                ref_cache[0],
                ref_cache[1],
                cache_indices,
                use_rms_norm=True,
                rms_norm_eps=1e-5,
                activation="silu",
            )
            actual = triton_mamba_mixer(
                hidden_states,
                **weights,
                conv_state=tri_cache[0],
                ssm_state=tri_cache[1],
                cache_indices=cache_indices,
                is_decode=True,
                use_rms_norm=True,
                rms_norm_eps=1e-5,
                activation="silu",
                null_block_id=NULL_BLOCK_ID,
            )
            torch_device_fn.synchronize()
        _assert_close(actual, expected, dtype, name="MThreads B=8 decode output")
        _assert_close(
            tri_cache[0], ref_cache[0], dtype, name="MThreads B=8 decode conv"
        )
        _assert_close(tri_cache[1], ref_cache[1], dtype, name="MThreads B=8 decode ssm")

    # 2. Packed varlen multi-chunk prefill with non-pow2 state_size and NULL_BLOCK_ID slot.
    hidden_size, intermediate_size, rank, kernel_size = 128, 256, 16, 4
    seq_lens = (3, 131, 64, 257)
    total_tokens = sum(seq_lens)
    weights_p = _make_weights(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        state_size=state_size,
        time_step_rank=rank,
        kernel_size=kernel_size,
        dtype=dtype,
        device=device,
        use_rms_norm=False,
    )
    ref_p, tri_p = _make_cache_pair(
        cache_slots=len(seq_lens) + 1,
        intermediate_size=intermediate_size,
        kernel_size=kernel_size,
        state_size=state_size,
        activation_dtype=dtype,
        device=device,
    )
    hidden_p = _randn(
        (total_tokens, hidden_size), device=device, dtype=dtype, scale=0.15
    )
    qsl = torch.tensor([0, *accumulate(seq_lens)], dtype=torch.int32, device=device)
    cidx = torch.tensor([1, 2, NULL_BLOCK_ID, 3], dtype=torch.int32, device=device)
    init_p = torch.tensor([True, False, True, False], dtype=torch.bool, device=device)
    with torch.inference_mode():
        expected_p = _vllm_prefill_reference(
            hidden_p,
            weights_p,
            ref_p[0],
            ref_p[1],
            qsl,
            cidx,
            init_p,
            use_rms_norm=False,
            rms_norm_eps=1e-5,
            activation="silu",
        )
        actual_p = triton_mamba_mixer(
            hidden_p,
            **weights_p,
            conv_state=tri_p[0],
            ssm_state=tri_p[1],
            query_start_loc=qsl,
            cache_indices=cidx,
            has_initial_state=init_p,
            use_rms_norm=False,
            rms_norm_eps=1e-5,
            activation="silu",
            null_block_id=NULL_BLOCK_ID,
        )
        torch_device_fn.synchronize()
    _assert_close(actual_p, expected_p, dtype, name="MThreads varlen prefill output")
    _assert_close(tri_p[0], ref_p[0], dtype, name="MThreads varlen prefill conv")
    _assert_close(tri_p[1], ref_p[1], dtype, name="MThreads varlen prefill ssm")


@pytest.mark.mamba_mixer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "thead", reason="T-Head FP32 Split-K and dispatch"
)
@pytest.mark.parametrize(
    "case_name,is_decode,lengths",
    [
        pytest.param("fp32-decode-b8", True, (1,) * 8, id="fp32-decode-b8"),
        pytest.param("fp32-prefill-128", False, (128,), id="fp32-prefill-128"),
        pytest.param(
            "fp32-prefill-512-packed",
            False,
            (130, 382),
            id="fp32-prefill-512-packed",
        ),
    ],
)
def test_mamba_mixer_thead_fp32_splitk_and_dispatch_liveness(
    caplog, case_name, is_decode, lengths
):
    """Exercise T-Head FP32 Split-K GEMV/GEMM paths and caplog dispatch liveness."""
    from tests import accuracy_utils as utils

    device = torch.device(flaggems_vllm.device, torch_device_fn.current_device())
    dtype = torch.float32
    torch.manual_seed(2031)
    hidden_size = 512
    intermediate_size = 512
    state_size = 16
    time_step_rank = 32
    kernel_size = 4
    total_tokens = sum(lengths)
    num_seqs = len(lengths)
    weights = _make_weights(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        state_size=state_size,
        time_step_rank=time_step_rank,
        kernel_size=kernel_size,
        dtype=dtype,
        device=device,
        use_rms_norm=True,
    )
    hidden_states = _randn(
        (total_tokens, hidden_size), device=device, dtype=dtype, scale=0.15
    )
    cache_slots = num_seqs + 2
    reference_cache, thead_cache = _make_cache_pair(
        cache_slots=cache_slots,
        intermediate_size=intermediate_size,
        kernel_size=kernel_size,
        state_size=state_size,
        activation_dtype=dtype,
        device=device,
    )
    slots = list(range(1, num_seqs + 1))
    cache_indices = torch.tensor(slots, dtype=torch.int32, device=device)

    with torch.inference_mode():
        if is_decode:
            expected = _vllm_decode_reference(
                hidden_states,
                weights,
                reference_cache[0],
                reference_cache[1],
                cache_indices,
                use_rms_norm=True,
                rms_norm_eps=1e-5,
                activation="silu",
            )
            extra_args = dict(is_decode=True)
        else:
            qsl = torch.tensor(
                [0, *accumulate(lengths)], dtype=torch.int32, device=device
            )
            has_initial_state = torch.tensor(
                [i % 2 == 0 for i in range(num_seqs)],
                dtype=torch.bool,
                device=device,
            )
            expected = _vllm_prefill_reference(
                hidden_states,
                weights,
                reference_cache[0],
                reference_cache[1],
                qsl,
                cache_indices,
                has_initial_state,
                use_rms_norm=True,
                rms_norm_eps=1e-5,
                activation="silu",
            )
            extra_args = dict(
                is_decode=False,
                query_start_loc=qsl,
                has_initial_state=has_initial_state,
            )

        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(triton_mamba_mixer)):
            actual = triton_mamba_mixer(
                hidden_states,
                **weights,
                conv_state=thead_cache[0],
                ssm_state=thead_cache[1],
                cache_indices=cache_indices,
                use_rms_norm=True,
                rms_norm_eps=1e-5,
                activation="silu",
                null_block_id=NULL_BLOCK_ID,
                **extra_args,
            )
        torch_device_fn.synchronize()

    assert f"{utils.gems_log_prefix(triton_mamba_mixer)} MAMBA_MIXER" in caplog.text
    _assert_close(actual, expected, dtype, name=f"T-Head {case_name} output")
    _assert_close(
        thead_cache[0], reference_cache[0], dtype, name=f"T-Head {case_name} Conv State"
    )
    _assert_close(
        thead_cache[1], reference_cache[1], dtype, name=f"T-Head {case_name} SSM State"
    )


@pytest.mark.mamba_mixer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend",
    reason="Ascend kernel coverage tests",
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
def test_mamba_mixer_ascend_extended_shapes(caplog, dtype):
    """Cover >40-block decode grids and 3-pass prefill + Conv1D UB budget on Ascend."""
    from . import accuracy_utils as utils
    from . import conftest as cfg

    if cfg.QUICK_MODE and dtype == torch.float32:
        pytest.skip("Skipped in --quick mode")

    device = torch.device(flaggems_vllm.device, torch_device_fn.current_device())
    torch.manual_seed(2033)

    # 1. Batch-8 decode at hidden=768, intermediate=1536 (96 blocks > 40 Vector cores).
    hidden_size, intermediate_size, state_size, rank, kernel_size = (
        768,
        1536,
        16,
        48,
        4,
    )
    batch = 8
    weights = _make_weights(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        state_size=state_size,
        time_step_rank=rank,
        kernel_size=kernel_size,
        dtype=dtype,
        device=device,
        use_rms_norm=True,
    )
    ref_cache, tri_cache = _make_cache_pair(
        cache_slots=batch + 1,
        intermediate_size=intermediate_size,
        kernel_size=kernel_size,
        state_size=state_size,
        activation_dtype=dtype,
        device=device,
    )
    hidden_states = _randn((batch, hidden_size), device=device, dtype=dtype, scale=0.2)
    cache_indices = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
    with torch.inference_mode():
        expected = _vllm_decode_reference(
            hidden_states,
            weights,
            ref_cache[0],
            ref_cache[1],
            cache_indices,
            use_rms_norm=True,
            rms_norm_eps=1e-5,
            activation="silu",
        )
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(triton_mamba_mixer)):
            actual = triton_mamba_mixer(
                hidden_states,
                **weights,
                conv_state=tri_cache[0],
                ssm_state=tri_cache[1],
                cache_indices=cache_indices,
                is_decode=True,
                use_rms_norm=True,
                rms_norm_eps=1e-5,
                activation="silu",
                null_block_id=NULL_BLOCK_ID,
            )
        torch_device_fn.synchronize()
    assert f"{utils.gems_log_prefix(triton_mamba_mixer)} MAMBA_MIXER" in caplog.text
    _assert_close(actual, expected, dtype, name="Ascend B=8 decode output")
    _assert_close(tri_cache[0], ref_cache[0], dtype, name="Ascend B=8 decode conv")
    _assert_close(tri_cache[1], ref_cache[1], dtype, name="Ascend B=8 decode ssm")

    # 2. Packed multi-sequence prefill >= 256 tokens (exercises varlen Conv1D + 3-pass scan).
    hidden_p_sz, inter_p_sz, rank_p, state_p = 128, 256, 16, 16
    seq_lens = (3, 131, 64, 257)
    total_tokens = sum(seq_lens)
    weights_p = _make_weights(
        hidden_size=hidden_p_sz,
        intermediate_size=inter_p_sz,
        state_size=state_p,
        time_step_rank=rank_p,
        kernel_size=kernel_size,
        dtype=dtype,
        device=device,
        use_rms_norm=False,
    )
    ref_p, tri_p = _make_cache_pair(
        cache_slots=len(seq_lens) + 1,
        intermediate_size=inter_p_sz,
        kernel_size=kernel_size,
        state_size=state_p,
        activation_dtype=dtype,
        device=device,
    )
    hidden_p = _randn(
        (total_tokens, hidden_p_sz), device=device, dtype=dtype, scale=0.15
    )
    qsl = torch.tensor([0, *accumulate(seq_lens)], dtype=torch.int32, device=device)
    cidx = torch.tensor([1, 2, NULL_BLOCK_ID, 3], dtype=torch.int32, device=device)
    init_p = torch.tensor([True, False, True, False], dtype=torch.bool, device=device)
    with torch.inference_mode():
        expected_p = _vllm_prefill_reference(
            hidden_p,
            weights_p,
            ref_p[0],
            ref_p[1],
            qsl,
            cidx,
            init_p,
            use_rms_norm=False,
            rms_norm_eps=1e-5,
            activation="silu",
        )
        actual_p = triton_mamba_mixer(
            hidden_p,
            **weights_p,
            conv_state=tri_p[0],
            ssm_state=tri_p[1],
            query_start_loc=qsl,
            cache_indices=cidx,
            has_initial_state=init_p,
            use_rms_norm=False,
            rms_norm_eps=1e-5,
            activation="silu",
            null_block_id=NULL_BLOCK_ID,
        )
        torch_device_fn.synchronize()
    _assert_close(actual_p, expected_p, dtype, name="Ascend varlen prefill output")
    _assert_close(tri_p[0], ref_p[0], dtype, name="Ascend varlen prefill conv")
    _assert_close(tri_p[1], ref_p[1], dtype, name="Ascend varlen prefill ssm")
