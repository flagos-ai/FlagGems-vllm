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

import math
import os
from importlib import import_module

import pytest
import torch
import torch.nn.functional as F

import flaggems_vllm
from baseline import native_api
from tests import conftest as cfg

try:
    chunk_kda = import_module(
        f"flaggems_vllm.runtime.backend._{flaggems_vllm.vendor_name}.FLA"
    ).chunk_kda
except (ModuleNotFoundError, AttributeError):
    # A vendor package may implement only part of the FLA surface (MetaX, for
    # one, ships the fused-gate entry alone), so fall back to the portable ops
    # binding instead of failing collection.
    from flaggems_vllm.ops.FLA import chunk_kda

try:
    chunk_kda_fwd_with_cumulative_g = import_module(
        f"flaggems_vllm.runtime.backend._{flaggems_vllm.vendor_name}.FLA"
    ).chunk_kda_fwd_with_cumulative_g
except (ModuleNotFoundError, AttributeError):
    from flaggems_vllm.ops.FLA import chunk_kda_fwd_with_cumulative_g

try:
    chunk_kda_with_fused_gate_fwd = import_module(
        f"flaggems_vllm.runtime.backend._{flaggems_vllm.vendor_name}.FLA"
    ).chunk_kda_with_fused_gate_fwd
except (ModuleNotFoundError, AttributeError):
    # The T-Head package exports the gates but keeps this name in its private
    # ``chunk_kda`` module; the ops binding re-exports it either way.
    from flaggems_vllm.ops.FLA import chunk_kda_with_fused_gate_fwd

try:
    fused_kda_gate = import_module(
        f"flaggems_vllm.runtime.backend._{flaggems_vllm.vendor_name}.FLA"
    ).fused_kda_gate
except (ModuleNotFoundError, AttributeError):
    from flaggems_vllm.ops.FLA import fused_kda_gate

try:
    fused_kda_gate_beta = import_module(
        f"flaggems_vllm.runtime.backend._{flaggems_vllm.vendor_name}.FLA"
    ).fused_kda_gate_beta
except (ModuleNotFoundError, AttributeError):
    from flaggems_vllm.ops.FLA import fused_kda_gate_beta

try:
    chunk_kda_fwd = import_module(
        f"flaggems_vllm.runtime.backend._{flaggems_vllm.vendor_name}.FLA"
    ).chunk_kda_fwd
except (ModuleNotFoundError, AttributeError):
    from flaggems_vllm.ops.FLA import chunk_kda_fwd

LOWER_BOUND = -5.0
ASSERT_RATIO = 0.005
# Two independent bf16 implementations differ by more than the fp32 ground
# truth does, so the vendor-API comparison gets its own (still tight) budget.
NATIVE_ASSERT_RATIO = 0.02
# ``ht`` is accumulated over every chunk of the sequence, so the fp16 round-off
# of the final state outgrows the output budget (MTT S5000 lands at 6.0e-3).
STATE_ASSERT_RATIO = 0.01
# bf16 keeps an 8-bit mantissa, and the cumulative-g entry receives the gate
# already accumulated in the input dtype; against the fp32 reference that lands
# at 1.2e-2 for the output and up to 2.3e-2 for the final state over 8192
# tokens, so bf16 gets its own wider budget.
BF16_ASSERT_RATIO = 0.03


def _load_vllm_ascend_chunk_kda():
    """vllm-ascend's native KDA prefill entry, or None when unavailable.

    ``chunk_kda_with_fused_gate`` is the vendor API that matches this
    operator's contract: raw gate plus ``A_log``/``dt_bias``/``lower_bound``
    and in-kernel q/k L2 norm, with beta already sigmoided by the caller.
    """
    if flaggems_vllm.vendor_name != "ascend":
        return None
    try:
        from vllm_ascend.ops.triton.kda.kda import chunk_kda_with_fused_gate
    except Exception:  # ImportError, or a tree without the KDA kernels
        return None
    return chunk_kda_with_fused_gate


def _load_fla_npu_chunk_kda():
    """The AscendC KDA prefill kernel vllm-ascend ships in production."""
    if flaggems_vllm.vendor_name != "ascend":
        return None
    try:
        from fla_npu.ops.ascendc import chunk_kda_fwd as native
    except Exception:
        return None
    return native


VLLM_ASCEND_CHUNK_KDA = _load_vllm_ascend_chunk_kda()
FLANPU_CHUNK_KDA = _load_fla_npu_chunk_kda()
# Non-Ascend platforms reference vLLM's own KDA instead of a vendor NPU API.
VLLM_CHUNK_KDA, VLLM_CHUNK_KDA_SOURCE = (
    (None, None) if flaggems_vllm.vendor_name == "ascend" else native_api.chunk_kda()
)
REF_SOURCES = ["torch"]
if FLANPU_CHUNK_KDA is not None:
    REF_SOURCES.append("flanpu")
if VLLM_ASCEND_CHUNK_KDA is not None:
    REF_SOURCES.append("vllm_ascend")
if VLLM_CHUNK_KDA is not None and flaggems_vllm.vendor_name == "nvidia":
    # The vLLM native kernel is only used as a reference on NVIDIA.
    REF_SOURCES.append("vllm")


# Production KDA tiles the serving profiles behind this operator actually issue:
#   * GLM-5.3-Flash TP16 prefill: per-rank H=8, K=V=64, T up to 8192, plus the
#     K=V=128 tile and the 32-head EP-sharded variant -- the same rows the KDA
#     benchmark entries measure (``benchmark/core_shapes.yaml`` chunk_kda).
#   * Kimi K3 packed prefill: ``[1300, 547, 2048, 963, 271, 3063]`` (8192
#     tokens), the varlen split the native-baseline collection uses
#     (``baseline/chunk_kda.py`` VARLEN_CASES).
_PRODUCTION_DENSE = (
    (8192, 8, 64),
    (8192, 8, 128),
    (4096, 8, 64),
    (2048, 32, 64),
)
_PRODUCTION_VARLEN = ((1300, 547, 2048, 963, 271, 3063), 8, 64)


def _ascend_prod_acc_enabled() -> bool:
    return os.environ.get("FG_KDA_ASCEND_PROD_ACC", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _ascend_fast_mode() -> bool:
    """Opt out of the full case list on Ascend (cold compile dominates).

    Every platform runs the same shapes by default; on 910B a full sweep costs
    several cold compilations (a single 1024-token fused case took >10 min), so
    ``FG_KDA_ASCEND_FAST=1`` keeps the dense pair for quick iteration.
    """
    return os.environ.get("FG_KDA_ASCEND_FAST", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _naive_kda_lowerbound_gate(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    lower_bound: float,
) -> torch.Tensor:
    H, _ = g.shape[-2:]
    g = g.float()
    if dt_bias is not None:
        g = g + dt_bias.view(H, -1)
    return lower_bound * torch.sigmoid(A_log.view(H, 1).float().exp() * g)


def _naive_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    dtype = v.dtype
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    G = HV // H
    if scale is None:
        scale = K**-0.5

    q, k, v, g, beta = map(lambda x: x.to(torch.float), [q, k, v, g, beta])
    q = q.repeat_interleave(G, dim=2) * scale
    k = k.repeat_interleave(G, dim=2)

    state = k.new_zeros(B, HV, K, V).to(q)
    if initial_state is not None:
        state = state + initial_state

    out = torch.zeros_like(v)
    for i in range(T):
        q_i, k_i, v_i, g_i, beta_i = q[:, i], k[:, i], v[:, i], g[:, i], beta[:, i]
        state = state * g_i[..., None].exp()
        state = state + torch.einsum(
            "b h k, b h v -> b h k v",
            beta_i[..., None] * k_i,
            v_i - (k_i[..., None] * state).sum(-2),
        )
        out[:, i] = torch.einsum("b h k, b h k v -> b h v", q_i, state)

    return out.to(dtype), state if output_final_state else None


def _state_to_kv_layout(
    state: torch.Tensor | None,
    state_v_first: bool,
) -> torch.Tensor | None:
    if state is None:
        return None
    if state_v_first:
        return state.transpose(-1, -2).contiguous()
    return state


def _state_from_kv_layout(
    state: torch.Tensor | None,
    state_v_first: bool,
) -> torch.Tensor | None:
    if state is None:
        return None
    if state_v_first:
        return state.transpose(-1, -2).contiguous()
    return state


def _reference_chunk_kda_cumulative_gate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cum: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool,
    cu_seqlens: torch.Tensor | None,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference that consumes the *same* cumulative gate tensor as the entry.

    The cumulative-g entry receives ``g_cum`` already summed inside each chunk
    in the input dtype.  With gates of this size (|g_cum| reaches hundreds) that
    tensor cannot hold the fp32 gate to better than one unit of log2, i.e. a
    factor of two on a decay weight, so comparing the kernel against a reference
    that accumulates the fp32 gate measures the quantisation of the input, not
    the kernel.  Recover the per-token gate from ``g_cum`` in fp32 (chunk-local
    differences, converted from log2 to natural log) and recur on that instead:
    kernel and reference then see identical numbers.
    """
    b, t, hv, kdim = g_cum.shape
    if cu_seqlens is None:
        nch = t // chunk_size
        gd = g_cum.to(torch.float32).view(b, nch, chunk_size, hv, kdim)
        g_log2 = torch.cat([gd[:, :, :1], gd[:, :, 1:] - gd[:, :, :-1]], dim=2).reshape(
            b, t, hv, kdim
        )
    else:
        # Packed varlen: chunk each segment on its own grid (see
        # ``_cumulative_log2_gate``) instead of differencing a global grid.
        g_log2 = torch.empty_like(g_cum, dtype=torch.float32)
        bounds = cu_seqlens.detach().cpu().tolist()
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            seg = g_cum[:, lo:hi].to(torch.float32)
            seg_t = seg.shape[1]
            seg_chunks = (seg_t + chunk_size - 1) // chunk_size
            pad = seg_chunks * chunk_size - seg_t
            if pad:
                seg = torch.cat([seg, seg.new_zeros(b, pad, hv, kdim)], dim=1)
            gd = seg.view(b, seg_chunks, chunk_size, hv, kdim)
            gl = torch.cat([gd[:, :, :1], gd[:, :, 1:] - gd[:, :, :-1]], dim=2).reshape(
                b, seg_chunks * chunk_size, hv, kdim
            )
            g_log2[:, lo:hi] = gl[:, :seg_t]
    g_nat = g_log2 * math.log(2.0)

    q = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6)
    k = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6)
    beta = beta.float().sigmoid()

    if cu_seqlens is None:
        out, final_state = _naive_recurrent_kda(
            q=q,
            k=k,
            v=v.float(),
            g=g_nat,
            beta=beta,
            scale=scale,
            initial_state=_state_to_kv_layout(initial_state, state_v_first),
            output_final_state=output_final_state,
        )
        return out.to(v.dtype), _state_from_kv_layout(final_state, state_v_first)

    cu_seqlens_list = cu_seqlens.detach().cpu().tolist()
    outs, final_states = [], []
    for i, (start, end) in enumerate(zip(cu_seqlens_list[:-1], cu_seqlens_list[1:])):
        initial_state_i = (
            initial_state[i : i + 1] if initial_state is not None else None
        )
        out_i, final_state_i = _naive_recurrent_kda(
            q=q[:, start:end],
            k=k[:, start:end],
            v=v[:, start:end].float(),
            g=g_nat[:, start:end],
            beta=beta[:, start:end],
            scale=scale,
            initial_state=_state_to_kv_layout(initial_state_i, state_v_first),
            output_final_state=output_final_state,
        )
        outs.append(out_i)
        if output_final_state:
            final_states.append(_state_from_kv_layout(final_state_i, state_v_first))
    out = torch.cat(outs, dim=1).to(v.dtype)
    final_state = torch.cat(final_states, dim=0) if output_final_state else None
    return out, final_state


def _reference_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_v_first: bool,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    q = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6)
    k = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6)
    g = _naive_kda_lowerbound_gate(g, A_log, dt_bias, LOWER_BOUND)
    beta = beta.float().sigmoid()

    if cu_seqlens is None:
        out, final_state = _naive_recurrent_kda(
            q=q,
            k=k,
            v=v.float(),
            g=g,
            beta=beta,
            scale=scale,
            initial_state=_state_to_kv_layout(initial_state, state_v_first),
            output_final_state=output_final_state,
        )
        return out.to(v.dtype), _state_from_kv_layout(final_state, state_v_first)

    cu_seqlens_list = cu_seqlens.detach().cpu().tolist()
    outs, final_states = [], []
    for i, (start, end) in enumerate(zip(cu_seqlens_list[:-1], cu_seqlens_list[1:])):
        initial_state_i = (
            initial_state[i : i + 1] if initial_state is not None else None
        )
        out_i, final_state_i = _naive_recurrent_kda(
            q=q[:, start:end],
            k=k[:, start:end],
            v=v[:, start:end].float(),
            g=g[:, start:end],
            beta=beta[:, start:end],
            scale=scale,
            initial_state=_state_to_kv_layout(initial_state_i, state_v_first),
            output_final_state=output_final_state,
        )
        outs.append(out_i)
        if output_final_state:
            final_states.append(_state_from_kv_layout(final_state_i, state_v_first))

    out = torch.cat(outs, dim=1).to(v.dtype)
    final_state = torch.cat(final_states, dim=0) if output_final_state else None
    return out, final_state


def _flanpu_chunk_kda_reference(
    q,
    k,
    v,
    g,
    beta,
    *,
    scale,
    initial_state,
    output_final_state,
    A_log,
    dt_bias,
    state_v_first,
    cu_seqlens,
):
    """Reference output/final state from the AscendC chunk_kda_fwd kernel.

    Its in-kernel L2-norm/beta-sigmoid variant (aclnnChunkKdaFwdV2) rejects the
    launch here, so -- as in vllm-ascend's own run_chunk_kda -- q/k are
    normalised and beta sigmoided at this layer and only the gate is fused.
    ``dt_bias`` must be flattened to [H*K] fp32; a 2-D tensor returns 161002.
    """
    # The AscendC entry only expresses the [V, K] state layout and always wants
    # an initial state; both are expressible from the generic call shape, so
    # transpose an incoming [K, V] state and materialise a zero one instead of
    # skipping the case.
    if initial_state is None:
        initial_state = torch.zeros(
            q.shape[0],
            v.shape[2],
            v.shape[-1],
            q.shape[-1],
            device=q.device,
            dtype=torch.float32,
        )
    elif not state_v_first:
        initial_state = initial_state.transpose(-1, -2).contiguous()
    try:
        out = FLANPU_CHUNK_KDA(
            F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6).to(q.dtype),
            F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6).to(k.dtype),
            v,
            g,
            beta.float().sigmoid(),
            scale,
            64,
            layout="BSND",
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=None if cu_seqlens is None else cu_seqlens.tolist(),
            disable_recompute=True,
            return_intermediate_states=True,
            state_v_first=True,
            safe_gate=True,
            lower_bound=LOWER_BOUND,
            use_gate_in_kernel=True,
            A_log=A_log.reshape(-1).contiguous(),
            dt_bias=dt_bias.reshape(-1).contiguous(),
        )
    except (RuntimeError, ValueError) as exc:
        raise pytest.skip(f"AscendC chunk_kda_fwd rejects this case: {exc}")
    final_state = out[1]
    if final_state is not None and not state_v_first:
        final_state = final_state.transpose(-1, -2).contiguous()
    return out[0], final_state


def _vllm_chunk_kda_reference(
    q,
    k,
    v,
    g,
    beta,
    *,
    scale,
    initial_state,
    output_final_state,
    A_log,
    dt_bias,
    state_v_first,
    cu_seqlens,
):
    """Reference from vLLM's own KDA prefill (non-Ascend platforms).

    Same call shape as the vllm-ascend helper: raw gate plus
    ``A_log``/``dt_bias``/``lower_bound``, with beta pre-sigmoided and the q/k
    L2 norm done in-kernel.
    """
    if q.shape[2] != v.shape[2]:
        # vLLM's KDA entry is per-head independent, so a grouped-query call is
        # expressible by repeating each q/k head over its value-head group
        # instead of skipping the case.
        n_rep = v.shape[2] // q.shape[2]
        q = q.repeat_interleave(n_rep, dim=2)
        k = k.repeat_interleave(n_rep, dim=2)
    # vLLM's native entry has no state_v_first switch and only accepts the
    # [N, HV, V, K] (v-first) state layout; transpose around the call.
    if initial_state is not None and not state_v_first:
        initial_state = initial_state.transpose(-1, -2)
    o, final_state = VLLM_CHUNK_KDA(
        q,
        k,
        v,
        g,
        beta.float().sigmoid(),
        A_log.reshape(-1),
        dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        safe_gate=True,
        lower_bound=LOWER_BOUND,
    )
    if final_state is not None and not state_v_first:
        final_state = final_state.transpose(-1, -2)
    return o, final_state


def _vllm_ascend_chunk_kda_reference(
    q,
    k,
    v,
    g,
    beta,
    *,
    scale,
    initial_state,
    output_final_state,
    A_log,
    dt_bias,
    state_v_first,
    cu_seqlens,
):
    """Reference output/final state from vllm-ascend's native KDA kernel."""
    if initial_state is None:
        # vllm_ascend/ops/triton/kda/kda.py dereferences initial_state
        # unconditionally, so materialise the zero state it wants.
        initial_state = torch.zeros(
            q.shape[0],
            v.shape[2],
            v.shape[-1],
            q.shape[-1],
            device=q.device,
            dtype=torch.float32,
        )
    elif not state_v_first:
        initial_state = initial_state.transpose(-1, -2).contiguous()
    if q.shape[2] != v.shape[2]:
        # The vendor kernel only returns finite numbers for H == HV; each q/k
        # head is per-head independent, so repeat them over their value group.
        n_rep = v.shape[2] // q.shape[2]
        q = q.repeat_interleave(n_rep, dim=2)
        k = k.repeat_interleave(n_rep, dim=2)
    out = VLLM_ASCEND_CHUNK_KDA(
        q,
        k,
        v,
        g,
        beta.float().sigmoid(),
        A_log.reshape(-1),
        dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        safe_gate=True,
        lower_bound=LOWER_BOUND,
    )
    if not state_v_first and out[1] is not None:
        out = (out[0], out[1].transpose(-1, -2).contiguous())
    return out


def _make_inputs(
    *,
    seq_lens: list[int],
    H: int,
    HV: int,
    D: int,
    scale: float,
    dtype: torch.dtype,
    state_v_first: bool,
    normal_inputs: bool,
    use_initial_state: bool,
    output_final_state: bool,
) -> tuple[tuple[torch.Tensor, ...], dict]:
    device = flaggems_vllm.device
    T = sum(seq_lens)
    N = len(seq_lens)

    rand = torch.randn if normal_inputs else torch.rand
    q = rand(1, T, H, D, device=device, dtype=dtype)
    k = rand(1, T, H, D, device=device, dtype=dtype)
    v = rand(1, T, HV, D, device=device, dtype=dtype)
    g = torch.randn(1, T, HV, D, device=device, dtype=dtype)
    beta = torch.randn(1, T, HV, device=device, dtype=dtype)
    A_log = torch.log(
        torch.empty(HV, device=device, dtype=torch.float32).uniform_(1, 16)
    )
    dt_bias = torch.randn(HV, D, device=device, dtype=torch.float32)

    initial_state = None
    if use_initial_state:
        initial_state = torch.randn(N, HV, D, D, device=device, dtype=torch.float32)

    cu_seqlens = None
    if N > 1:
        cu_seqlens = torch.tensor(
            [0] + torch.tensor(seq_lens).cumsum(0).tolist(),
            device=device,
            dtype=torch.long,
        )

    kwargs = {
        "scale": scale,
        "initial_state": initial_state,
        "output_final_state": output_final_state,
        "use_qk_l2norm_in_kernel": True,
        "use_gate_in_kernel": True,
        "use_beta_sigmoid_in_kernel": True,
        "safe_gate": True,
        "lower_bound": LOWER_BOUND,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "state_v_first": state_v_first,
        "cu_seqlens": cu_seqlens,
        "chunk_size": 32 if flaggems_vllm.vendor_name == "mthreads" else 16,
    }
    return (q, k, v, g, beta), kwargs


def _abs_err(expected: torch.Tensor, actual: torch.Tensor) -> float:
    return (expected.detach() - actual.detach()).flatten().abs().max().item()


def _err_ratio(expected: torch.Tensor, actual: torch.Tensor) -> float:
    err = (expected.detach() - actual.detach()).flatten().square().mean().sqrt().item()
    base = expected.detach().flatten().square().mean().sqrt().item()
    return err / (base + 1e-8)


def _assert_close(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    ref_source: str = "torch",
    compute_dtype=None,
) -> None:
    input_dtype = compute_dtype if compute_dtype is not None else actual.dtype
    actual = actual.float()
    expected = expected.float()
    limit = ASSERT_RATIO if ref_source == "torch" else NATIVE_ASSERT_RATIO
    if input_dtype == torch.bfloat16:
        # The input dtype, not the fp32 comparison, bounds how close the result
        # can get: bf16 round-off dominates once the gate is cumulative-summed.
        limit = max(limit, BF16_ASSERT_RATIO)
    if name == "ht":
        # The recurrent state carries the round-off of every chunk in the row.
        limit = max(limit, STATE_ASSERT_RATIO)
    abs_err = _abs_err(expected, actual)
    err_ratio = _err_ratio(expected, actual)
    msg = (
        f"{name} diff: {abs_err:.6f} ratio: {err_ratio:.6f} "
        f"(limit {limit}) "
        f"[ref={ref_source}]"
    )
    if abs_err <= 1e-6:
        return
    assert not torch.isnan(expected).any(), f"{name}: NaN detected in reference"
    assert not torch.isnan(actual).any(), f"{name}: NaN detected in actual"
    assert err_ratio < limit, msg


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            {
                "seq_lens": [32],
                "H": 2,
                "HV": 2,
                "D": 64,
                "scale": 0.1,
                "dtype": torch.bfloat16,
                "state_v_first": True,
                "normal_inputs": False,
                "use_initial_state": True,
                "output_final_state": True,
            },
            id="dense",
        ),
        pytest.param(
            {
                "seq_lens": [32],
                "H": 2,
                "HV": 2,
                "D": 128,
                "scale": 1 / math.sqrt(128),
                "dtype": torch.bfloat16,
                "state_v_first": True,
                "normal_inputs": True,
                "use_initial_state": True,
                "output_final_state": True,
            },
            id="strict_tle_compatible",
        ),
        pytest.param(
            {
                "seq_lens": [13, 19, 16],
                "H": 2,
                "HV": 2,
                "D": 128,
                "scale": 1 / math.sqrt(128),
                "dtype": torch.bfloat16,
                "state_v_first": True,
                "normal_inputs": True,
                "use_initial_state": True,
                "output_final_state": True,
            },
            id="strict_tle_varlen_compatible",
        ),
        pytest.param(
            {
                "seq_lens": [32],
                "H": 2,
                "HV": 4,
                "D": 64,
                "scale": 0.1,
                "dtype": torch.bfloat16,
                "state_v_first": True,
                "normal_inputs": False,
                "use_initial_state": True,
                "output_final_state": True,
            },
            id="dense_gqa",
        ),
        pytest.param(
            {
                "seq_lens": [13, 19, 16],
                "H": 2,
                "HV": 2,
                "D": 64,
                "scale": 0.1,
                "dtype": torch.bfloat16,
                "state_v_first": True,
                "normal_inputs": True,
                "use_initial_state": True,
                "output_final_state": True,
            },
            id="varlen",
        ),
        pytest.param(
            {
                "seq_lens": [16],
                "H": 2,
                "HV": 2,
                "D": 64,
                "scale": 1 / math.sqrt(64),
                "dtype": torch.bfloat16,
                "state_v_first": True,
                "normal_inputs": False,
                "use_initial_state": False,
                "output_final_state": False,
            },
            id="no_initial_state",
        ),
        pytest.param(
            {
                "seq_lens": [24],
                "H": 2,
                "HV": 2,
                "D": 64,
                "scale": 0.1,
                "dtype": torch.bfloat16,
                "state_v_first": False,
                "normal_inputs": False,
                "use_initial_state": True,
                "output_final_state": True,
            },
            id="state_kv_layout",
        ),
        pytest.param(
            {
                "seq_lens": [32],
                "H": 2,
                "HV": 2,
                "D": 64,
                "scale": 0.1,
                "dtype": torch.float16,
                "state_v_first": True,
                "normal_inputs": False,
                "use_initial_state": True,
                "output_final_state": True,
            },
            id="fp16_dense",
        ),
    ],
)
@pytest.mark.parametrize("ref_source", REF_SOURCES)
@pytest.mark.chunk_kda
@torch.inference_mode()
def test_chunk_kda_matches_torch_reference(case, ref_source):
    torch.manual_seed(42)
    args, kwargs = _make_inputs(
        seq_lens=case["seq_lens"],
        H=case["H"],
        HV=case["HV"],
        D=case["D"],
        scale=case["scale"],
        dtype=case["dtype"],
        state_v_first=case["state_v_first"],
        normal_inputs=case["normal_inputs"],
        use_initial_state=case["use_initial_state"],
        output_final_state=case["output_final_state"],
    )

    actual, actual_final = chunk_kda(*args, **kwargs)
    ref = {
        "flanpu": _flanpu_chunk_kda_reference,
        "vllm_ascend": _vllm_ascend_chunk_kda_reference,
        "vllm": _vllm_chunk_kda_reference,
    }.get(ref_source, _reference_chunk_kda)
    expected, expected_final = ref(
        *args,
        scale=kwargs["scale"],
        initial_state=kwargs["initial_state"],
        output_final_state=kwargs["output_final_state"],
        A_log=kwargs["A_log"],
        dt_bias=kwargs["dt_bias"],
        state_v_first=kwargs["state_v_first"],
        cu_seqlens=kwargs["cu_seqlens"],
    )

    _assert_close("o", actual, expected, ref_source=ref_source)
    if case["output_final_state"]:
        _assert_close("ht", actual_final, expected_final, ref_source=ref_source)
    else:
        assert actual_final is None
        assert expected_final is None


def _use_ascend_raw_gate(monkeypatch):
    from flaggems_vllm.runtime.backend import BackendArchEvent
    from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda import HAS_TLE_KDA

    if BackendArchEvent().arch == "a5" or not HAS_TLE_KDA:
        pytest.skip("Requires the 910 Ascend KDA slice primitives")
    monkeypatch.setenv("FLAGGEMS_CHUNK_KDA_BACKEND", "tle")
    for name in ("BT", "NEUMANN_STAGES", "FUSED_STATE", "H_BUDGET_MB"):
        monkeypatch.delenv(f"FLAGGEMS_ASCEND_KDA_{name}", raising=False)


@pytest.mark.chunk_kda
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend dispatch")
def test_chunk_kda_ascend_public_dispatch():
    from flaggems_vllm.runtime.backend import BackendArchEvent

    if BackendArchEvent().arch == "a5":
        from flaggems_vllm.runtime.backend._ascend.a5.FLA import (
            chunk_kda as ascend_chunk_kda,
        )
    else:
        from flaggems_vllm.runtime.backend._ascend.FLA import (
            chunk_kda as ascend_chunk_kda,
        )

    assert flaggems_vllm.chunk_kda is ascend_chunk_kda
    assert flaggems_vllm.ops.chunk_kda is ascend_chunk_kda


@pytest.mark.chunk_kda
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend KDA prefill")
@torch.inference_mode()
@pytest.mark.parametrize("packed", [False, True])
def test_chunk_kda_ascend_wide_prefill(packed, monkeypatch):
    _use_ascend_raw_gate(monkeypatch)
    # Include tails around both the public and internal chunk boundaries.
    torch.manual_seed(47)
    lengths = [0, 1, 15, 16, 17, 31, 32, 33, 1903, 0] if packed else [257]
    args, kwargs = _make_inputs(
        seq_lens=lengths,
        H=2,
        HV=2,
        D=128,
        scale=128**-0.5,
        dtype=torch.bfloat16,
        state_v_first=True,
        normal_inputs=True,
        use_initial_state=True,
        output_final_state=True,
    )
    if not packed:
        # Exercise a non-contiguous projection and saturated gates. An
        # unshifted BF16 inverse decay would overflow in a 32-token chunk.
        q, k, v, g, beta = args
        q = torch.cat([q, k], dim=2)[:, :, :2]
        assert not q.is_contiguous()
        g[:, :, 0].fill_(32.0)
        args = q, k, v, g, beta
    cu = kwargs["cu_seqlens"]
    # Avoid launching thousands of per-token reference kernels on the NPU.
    expected, ref_ht = _reference_chunk_kda(
        *(x.cpu() for x in args),
        scale=kwargs["scale"],
        initial_state=kwargs["initial_state"].cpu(),
        output_final_state=True,
        A_log=kwargs["A_log"].cpu(),
        dt_bias=kwargs["dt_bias"].cpu(),
        state_v_first=True,
        cu_seqlens=cu.cpu() if packed else None,
    )
    tables = [None]
    if packed:
        # The external table still numbers 16-token chunks.
        tables.append(
            torch.tensor(
                [(n, i) for n, t in enumerate(lengths) for i in range((t + 15) // 16)],
                device=cu.device,
                dtype=torch.long,
            )
        )
    for table in tables:
        actual, ht = flaggems_vllm.chunk_kda(*args, chunk_indices=table, **kwargs)
        assert _err_ratio(expected.float(), actual.cpu().float()) < ASSERT_RATIO
        assert _err_ratio(ref_ht, ht.cpu()) < ASSERT_RATIO


@pytest.mark.chunk_kda
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend KDA prefill")
@torch.inference_mode()
def test_chunk_kda_ascend_packed_indices(monkeypatch):
    _use_ascend_raw_gate(monkeypatch)
    # Includes empty sequences and a partial V tile. Externally supplied
    # indices are compact, while internally generated ones can have gaps.
    torch.manual_seed(13)
    lengths = [0, 1, 15, 16, 0, 17, 31, 32, 33, 0]
    args, kwargs = _make_inputs(
        seq_lens=lengths,
        H=1,
        HV=2,
        D=64,
        scale=0.125,
        dtype=torch.bfloat16,
        state_v_first=False,
        normal_inputs=True,
        use_initial_state=True,
        output_final_state=True,
    )
    q, k, _, g, beta = args
    v = torch.randn((1, sum(lengths), 2, 80), device=q.device, dtype=q.dtype)
    kwargs["initial_state"] = torch.randn(len(lengths), 2, 64, 80, device=q.device)
    expected, ref_ht = _reference_chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        scale=kwargs["scale"],
        initial_state=kwargs["initial_state"],
        output_final_state=True,
        A_log=kwargs["A_log"],
        dt_bias=kwargs["dt_bias"],
        state_v_first=False,
        cu_seqlens=kwargs["cu_seqlens"],
    )
    indices = torch.tensor(
        [(n, i) for n, t in enumerate(lengths) for i in range((t + 15) // 16)],
        device=q.device,
        dtype=torch.long,
    )
    for table in (None, indices):
        out, ht = chunk_kda(q, k, v, g, beta, chunk_indices=table, **kwargs)
        assert _err_ratio(expected.float(), out.float()) < ASSERT_RATIO
        assert _err_ratio(ref_ht, ht) < ASSERT_RATIO
        for n, t in enumerate(lengths):
            if t == 0:
                assert torch.equal(ht[n], kwargs["initial_state"][n])


@torch.inference_mode()
def test_chunk_kda_batch_items_are_independent(monkeypatch):
    """Batch item ``b`` must read its own rows, not item 0's.

    Every per-head pointer in the Triton path advances by ``bos * HV``; a missed
    batch offset leaves the later items reading uninitialised memory, which shows
    up as a difference against the same rows run at ``B == 1``.  Comparing the two
    needs no reference implementation and covers the whole forward.
    """
    monkeypatch.setenv("FLAGGEMS_CHUNK_KDA_BACKEND", "triton")
    torch.manual_seed(11)
    device = flaggems_vllm.device
    B, T, H, D = 2, 512, 4, 64
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, device=device, dtype=dtype)
    k = torch.randn(B, T, H, D, device=device, dtype=dtype)
    v = torch.randn(B, T, H, D, device=device, dtype=dtype)
    g = torch.randn(B, T, H, D, device=device, dtype=dtype)
    beta = torch.randn(B, T, H, device=device, dtype=dtype)
    A_log = torch.log(
        torch.empty(H, device=device, dtype=torch.float32).uniform_(1, 16)
    )
    dt_bias = torch.randn(H, D, device=device, dtype=torch.float32)
    kwargs = {
        "scale": D**-0.5,
        "use_qk_l2norm_in_kernel": True,
        "use_gate_in_kernel": True,
        "use_beta_sigmoid_in_kernel": True,
        "safe_gate": True,
        "lower_bound": LOWER_BOUND,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "state_v_first": True,
        "chunk_size": 16,
        "output_final_state": True,
    }

    o_full, _ = chunk_kda(q, k, v, g, beta, **kwargs)
    for b in range(B):
        o_slice, _ = chunk_kda(
            q[b : b + 1],
            k[b : b + 1],
            v[b : b + 1],
            g[b : b + 1],
            beta[b : b + 1],
            **kwargs,
        )
        _assert_close(f"o[b={b}]", o_full[b : b + 1], o_slice)


_FWD_CASES = (
    pytest.param(([512], 4, 4, 64, torch.float16), id="dense_512"),
    pytest.param(([8192], 8, 8, 64, torch.bfloat16), id="prod_tp16_8192_k64"),
    # [new][acceptance] 512-token K=V=128 row: benchmark shape and the Ascend
    # staged BT64 forward path.
    pytest.param(([512], 8, 8, 128, torch.float16), id="dense_512_k128_fp16"),
    pytest.param(([512], 8, 8, 128, torch.bfloat16), id="dense_512_k128_bf16"),
    # [new][boundary] 256-token K=V=128 staged-path row (four 64-token chunks).
    pytest.param(([256], 8, 8, 128, torch.float16), id="dense_256_k128_fp16"),
    pytest.param(([256], 8, 8, 128, torch.bfloat16), id="dense_256_k128_bf16"),
    pytest.param(([8192], 8, 8, 128, torch.bfloat16), id="prod_tp16_8192_k128"),
    pytest.param(([4096], 8, 8, 64, torch.float16), id="prod_tp16_4096_k64"),
    pytest.param(([2048], 32, 32, 64, torch.bfloat16), id="prod_ep32_2048_k64"),
    pytest.param(
        ([1300, 547, 2048, 963, 271, 3063], 8, 8, 64, torch.bfloat16),
        id="prod_varlen_pack",
    ),
    # [new][P0][real] Kimi-K3 TP1 full prefill 8K: H=96, K=V=128, hv=H.
    pytest.param(
        ([8192], 96, 96, 128, torch.bfloat16), id="prod_k3_tp1_8192_k128_bf16"
    ),
    # [new][P0][real] Kimi-K3 TP8 per-rank prefill 8K: H=12 (fp16 axis).
    pytest.param(([8192], 12, 12, 128, torch.float16), id="prod_k3_tp8_8192_k128_fp16"),
    # [new][P1][real] Kimi-K3 TP4/TP2 per-rank prefill 8K: H=24/48.
    pytest.param(
        ([8192], 24, 24, 128, torch.bfloat16), id="prod_k3_tp4_8192_k128_bf16"
    ),
    pytest.param(
        ([8192], 48, 48, 128, torch.bfloat16), id="prod_k3_tp2_8192_k128_bf16"
    ),
    # [new][P1][real] KimiLinear-48B TP1 8K: H=32, K=V=128.
    pytest.param(
        ([8192], 32, 32, 128, torch.bfloat16),
        id="prod_kimilinear48b_tp1_8192_k128_bf16",
    ),
    # [new][P1][repo] Kimi-K3 TP1 32K long prefill (T=32768 is a multiple of 64).
    pytest.param(
        ([32768], 96, 96, 128, torch.bfloat16),
        id="prod_k3_tp1_32768_k128_bf16",
        marks=pytest.mark.skipif(
            flaggems_vllm.vendor_name == "ascend",
            reason="Ascend non-exclusive machines time out on 32K prefill.",
        ),
    ),
)
if cfg.QUICK_MODE:
    _FWD_CASES = _FWD_CASES[:1]
elif flaggems_vllm.vendor_name == "ascend" and _ascend_fast_mode():
    # Every platform runs the same shapes by default; `FG_KDA_ASCEND_FAST=1`
    # keeps one dense and one production tile for quick Ascend iteration.
    _FWD_CASES = _FWD_CASES[:2]


@pytest.mark.parametrize("case", _FWD_CASES)
@pytest.mark.chunk_kda_fwd
@torch.inference_mode()
def test_chunk_kda_fwd_matches_torch_reference(case):
    """The pre-activated entry must agree with the naive torch reference.

    ``chunk_kda_fwd`` receives the per-token gate already in log space (the
    kernel only cumsums it), while the reference rebuilds that gate from the raw
    logits; both then run the same intra/inter arithmetic.

    ``dense_512`` is the original micro case; the ``prod_*`` cases are the
    prefill tiles the serving profiles actually issue (8192/4096/2048 tokens,
    H=8/32, K=64/128, plus the packed 8192-token varlen split).
    """
    seq_lens, H, HV, D, dtype = case
    (q, k, v, g, beta), kwargs = _make_inputs(
        seq_lens=seq_lens,
        H=H,
        HV=HV,
        D=D,
        scale=D**-0.5,
        dtype=dtype,
        state_v_first=False,
        normal_inputs=True,
        use_initial_state=False,
        output_final_state=False,
    )

    g_new = _naive_kda_lowerbound_gate(
        g, kwargs["A_log"], kwargs["dt_bias"], LOWER_BOUND
    ).to(dtype)
    beta_sig = torch.sigmoid(beta.float()).to(dtype)

    o_ref = _reference_chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        scale=kwargs["scale"],
        initial_state=None,
        output_final_state=False,
        A_log=kwargs["A_log"],
        dt_bias=kwargs["dt_bias"],
        state_v_first=False,
        cu_seqlens=kwargs["cu_seqlens"],
    )
    o_new = chunk_kda_fwd(
        q,
        k,
        v,
        g_new,
        beta_sig,
        scale=kwargs["scale"],
        initial_state=None,
        output_final_state=False,
        cu_seqlens=kwargs["cu_seqlens"],
    )
    if isinstance(o_ref, tuple):
        o_ref = o_ref[0]
    if isinstance(o_new, tuple):
        o_new = o_new[0]

    _assert_close("o", o_new, o_ref, ref_source="torch")


def _cumulative_log2_gate(
    g, A_log, dt_bias, *, chunk_size, lower_bound, cu_seqlens=None
):
    """Reproduce the in-kernel safe gate, then the in-chunk cumsum, on the host.

    With ``cu_seqlens`` the cumsum follows the packed-varlen contract of vLLM's
    ``chunk_local_cumsum``: every segment is chunked on its own ``chunk_size``
    grid, so a chunk never straddles two segments.  A single global grid (the
    previous behaviour) hands the kernel a gate whose chunk-local differences
    mean something else at a segment boundary, which shows up as NaNs when the
    first segment does not end on a chunk boundary.
    """
    g_scale = 1.4426950216
    a = torch.exp2(A_log.float() * g_scale)
    log_gate = (lower_bound * g_scale) * torch.sigmoid(
        a[None, None, :, None] * (g.float() + dt_bias.float()[None, None])
    )
    b, t, hv, k = log_gate.shape
    if cu_seqlens is None:
        chunks = t // chunk_size
        return (
            log_gate.view(b, chunks, chunk_size, hv, k).cumsum(2).reshape(b, t, hv, k)
        )
    out = torch.empty_like(log_gate)
    bounds = cu_seqlens.detach().cpu().tolist()
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        seg = log_gate[:, lo:hi]
        seg_t = seg.shape[1]
        chunks = (seg_t + chunk_size - 1) // chunk_size
        pad = chunks * chunk_size - seg_t
        if pad:
            seg = torch.cat([seg, seg.new_zeros(b, pad, hv, k)], dim=1)
        cum = (
            seg.view(b, chunks, chunk_size, hv, k)
            .cumsum(2)
            .reshape(b, chunks * chunk_size, hv, k)
        )
        out[:, lo:hi] = cum[:, :seg_t]
    return out


# Production cumulative-g tiles: the GQA-free serving prefill profile at 8K
# (H=8, K=64/128), the 512-token micro case kept for fast triage, and the packed
# 8192-token varlen split.  The bf16 8K tile is the one that exposed the bf16
# gate-quantisation gap, so it stays on every backend.
_CUMG_CASES = (
    pytest.param(([512], 4, 4, 64, torch.float16), id="dense_512_fp16"),
    pytest.param(([512], 4, 4, 64, torch.bfloat16), id="dense_512_bf16"),
    pytest.param(([8192], 8, 8, 64, torch.bfloat16), id="prod_tp16_8192_k64_bf16"),
    # [new][acceptance] 512-token K=V=128 row: benchmark shape and the Ascend
    # staged BT64 cumulative-g rebase path.
    pytest.param(([512], 8, 8, 128, torch.float16), id="dense_512_k128_fp16"),
    pytest.param(([512], 8, 8, 128, torch.bfloat16), id="dense_512_k128_bf16"),
    # [new][boundary] 256-token K=V=128 staged-path row (four 64-token chunks).
    pytest.param(([256], 8, 8, 128, torch.float16), id="dense_256_k128_fp16"),
    pytest.param(([256], 8, 8, 128, torch.bfloat16), id="dense_256_k128_bf16"),
    pytest.param(([8192], 8, 8, 64, torch.float16), id="prod_tp16_8192_k64_fp16"),
    pytest.param(([8192], 8, 8, 128, torch.bfloat16), id="prod_tp16_8192_k128_bf16"),
    pytest.param(
        ([1300, 547, 2048, 963, 271, 3063], 8, 8, 64, torch.bfloat16),
        id="prod_varlen_pack_bf16",
    ),
    # [new][P0][real] Kimi-K3 TP1 8K: chunk-local log2 cumulative gate.
    pytest.param(
        ([8192], 96, 96, 128, torch.bfloat16), id="prod_k3_tp1_8192_k128_bf16"
    ),
    # [new][P0][real] Kimi-K3 TP8 8K (fp16 axis).
    pytest.param(([8192], 12, 12, 128, torch.float16), id="prod_k3_tp8_8192_k128_fp16"),
    # [new][P1][real] Kimi-K3 TP4/TP2 8K.
    pytest.param(
        ([8192], 24, 24, 128, torch.bfloat16), id="prod_k3_tp4_8192_k128_bf16"
    ),
    pytest.param(
        ([8192], 48, 48, 128, torch.bfloat16), id="prod_k3_tp2_8192_k128_bf16"
    ),
    # [new][P1][real] KimiLinear-48B TP1 8K.
    pytest.param(
        ([8192], 32, 32, 128, torch.bfloat16),
        id="prod_kimilinear48b_tp1_8192_k128_bf16",
    ),
    # [new][P1][repo] GLM-5.3-Flash TP16 32K long prefill (same H/K, longer T).
    pytest.param(([32768], 8, 8, 64, torch.bfloat16), id="prod_tp16_32768_k64_bf16"),
)
if cfg.QUICK_MODE:
    _CUMG_CASES = _CUMG_CASES[:2]
elif flaggems_vllm.vendor_name == "ascend" and _ascend_fast_mode():
    # Full parity by default; `FG_KDA_ASCEND_FAST=1` keeps the dense pair plus
    # the bf16 8K tile that the acceptance run tripped on.
    _CUMG_CASES = _CUMG_CASES[:3]


@pytest.mark.parametrize("case", _CUMG_CASES)
@pytest.mark.chunk_kda_fwd_with_cumulative_g
def test_chunk_kda_fwd_with_cumulative_g_matches_torch_reference(case):
    """The cumulative-g entry must agree with the naive torch reference.

    This entry receives the gate already cumulative-summed inside each chunk in
    the input dtype, so the reference must recover the per-token gate from that
    same tensor (see ``_reference_chunk_kda_cumulative_gate``); comparing against
    an fp32 accumulated gate would instead measure the bf16 quantisation of a
    tensor whose magnitude reaches hundreds.
    """
    seq_lens, H, HV, D, dtype = case
    (q, k, v, g, beta), kwargs = _make_inputs(
        seq_lens=seq_lens,
        H=H,
        HV=HV,
        D=D,
        scale=D**-0.5,
        dtype=dtype,
        state_v_first=False,
        normal_inputs=True,
        use_initial_state=True,
        output_final_state=True,
    )

    chunk_size = kwargs["chunk_size"]

    g_cum = _cumulative_log2_gate(
        g,
        kwargs["A_log"],
        kwargs["dt_bias"],
        chunk_size=chunk_size,
        lower_bound=LOWER_BOUND,
        cu_seqlens=kwargs["cu_seqlens"],
    ).to(dtype)
    beta_sig = torch.sigmoid(beta.float()).to(dtype)

    with torch.inference_mode():
        o_ref, ht_ref = _reference_chunk_kda_cumulative_gate(
            q,
            k,
            v,
            g_cum,
            beta,
            scale=kwargs["scale"],
            initial_state=kwargs["initial_state"],
            output_final_state=True,
            state_v_first=False,
            cu_seqlens=kwargs["cu_seqlens"],
            chunk_size=chunk_size,
        )
        o_new, ht_new = chunk_kda_fwd_with_cumulative_g(
            q,
            k,
            v,
            g_cum,
            beta_sig,
            scale=kwargs["scale"],
            initial_state=kwargs["initial_state"],
            output_final_state=True,
            cu_seqlens=kwargs["cu_seqlens"],
            chunk_size=chunk_size,
            state_v_first=False,
        )

    _assert_close("o", o_new, o_ref, ref_source="torch", compute_dtype=dtype)
    _assert_close("ht", ht_new, ht_ref, ref_source="torch", compute_dtype=dtype)


@pytest.mark.chunk_kda_fwd_with_cumulative_g
def test_chunk_kda_fwd_with_cumulative_g_rejects_training_inputs():
    dtype = torch.float16
    (q, k, v, g, beta), kwargs = _make_inputs(
        seq_lens=[64],
        H=1,
        HV=1,
        D=64,
        scale=0.125,
        dtype=dtype,
        state_v_first=False,
        normal_inputs=True,
        use_initial_state=False,
        output_final_state=False,
    )
    beta_sig = torch.sigmoid(beta.float()).to(dtype)
    with torch.inference_mode():
        if kwargs["chunk_size"] == 16:
            # The 16-token contract is only pinned where the entry validates it:
            # the TLE/generic path raises, while a vendor-native path accepts
            # other chunk sizes (Enflame runs 16-token chunks and takes 32).
            try:
                chunk_kda_fwd_with_cumulative_g(q, k, v, g, beta_sig, chunk_size=32)
            except ValueError as exc:
                assert "chunk_size=16" in str(exc), str(exc)
    # Plain inference tensors are accepted even while grad mode is enabled: vLLM
    # runs its decode step under the ambient grad mode without differentiating.
    o, ht = chunk_kda_fwd_with_cumulative_g(q, k, v, g, beta_sig)
    assert o.shape == v.shape
    assert ht is None
    # Only an input that actually asks for a gradient is rejected.
    with pytest.raises(RuntimeError, match="inference/no-grad"):
        chunk_kda_fwd_with_cumulative_g(q.requires_grad_(True), k, v, g, beta_sig)


# ---------------------------------------------------------------------------
# Fused-gate entries
#
# ``chunk_kda_with_fused_gate_fwd``, ``fused_kda_gate`` and
# ``fused_kda_gate_beta`` are the entries vLLM routes through before the gate
# has been materialised: the raw gate, ``A_log`` and ``dt_bias`` go in and the
# activation (plus the in-chunk cumulative log2 gate for the forward) happens
# inside the kernels.  They had benchmark rows and a per-backend alias but no
# functional coverage here.
# ---------------------------------------------------------------------------

# (T, H, K, V, dtype): one chunk-aligned micro shape, one spanning many 16-token
# chunks, and the production prefill tiles (GLM-5.3-Flash TP16 H=8, K=V=64/128
# at 8K plus the 4K variant).  bf16 is the serving dtype; the micro shapes also
# cover fp16.
FUSED_GATE_KDA_CASES = [
    (64, 8, 64, 64, torch.float16),
    (64, 8, 64, 64, torch.bfloat16),
    (1024, 8, 64, 64, torch.bfloat16),
    # [new][acceptance] 512-token K=V=128 benchmark row and the Ascend staged
    # BT64 path in both input dtypes.
    (512, 8, 128, 128, torch.float16),
    (512, 8, 128, 128, torch.bfloat16),
    # [new][boundary] 256-token K=V=128 staged-path row.
    (256, 8, 128, 128, torch.float16),
    (256, 8, 128, 128, torch.bfloat16),
    (8192, 8, 64, 64, torch.bfloat16),
    (8192, 8, 128, 128, torch.bfloat16),
    (4096, 8, 64, 64, torch.float16),
    # [new][P0][real] Kimi-K3 TP1 8K: raw gate+beta activated inside the kernel.
    (8192, 96, 128, 128, torch.bfloat16),
    # [new][P0][real] Kimi-K3 TP8 8K (fp16 axis).
    (8192, 12, 128, 128, torch.float16),
    # [new][P1][real] Kimi-K3 TP4/TP2 8K.
    (8192, 24, 128, 128, torch.bfloat16),
    (8192, 48, 128, 128, torch.bfloat16),
    # [new][P1][real] KimiLinear-48B TP1 8K.
    (8192, 32, 128, 128, torch.bfloat16),
    # [new][P1][repo] GLM-5.3-Flash TP16 32K long prefill.
    (32768, 8, 64, 64, torch.bfloat16),
]
if cfg.QUICK_MODE:
    FUSED_GATE_KDA_CASES = FUSED_GATE_KDA_CASES[:2]
elif flaggems_vllm.vendor_name == "ascend" and _ascend_fast_mode():
    # Full parity by default; `FG_KDA_ASCEND_FAST=1` keeps the micro pair
    # because each distinct Ascend shape costs a fresh cold compilation (the
    # 1024-token fused case alone took more than ten minutes cold on 910B).
    FUSED_GATE_KDA_CASES = FUSED_GATE_KDA_CASES[:2]

# The gate entries are elementwise; 128 tokens span several 16/64-token blocks
# on every backend, while the wider rows are the production prefill/EP shapes.
FUSED_GATE_SHAPE = (128, 8, 64)  # (T, H, K) -- fused_kda_gate micro shape
FUSED_GATE_BETA_SIZES = (
    FUSED_GATE_SHAPE,
    (8192, 8, 64),  # GLM-5.3-Flash TP16 prefill rows
    (8192, 32, 64),  # 32-head EP-sharded variant
    (32768, 8, 64),  # long prefill / decode-batch rows
    # [new][P0][real] Kimi-K3 TP1 8K: H=96, K=128 (fp32 output, ~402 MB).
    (8192, 96, 128),
    # [new][P0][real] Kimi-K3 TP8 8K: H=12.
    (8192, 12, 128),
    # [new][P1][real] Kimi-K3 TP4/TP2 8K.
    (8192, 24, 128),
    (8192, 48, 128),
    # [new][P1][real] KimiLinear-48B TP1 8K.
    (8192, 32, 128),
    # [new][P1][repo] GLM-5.3-Flash orthogonality row: K=V=128.
    (8192, 8, 128),
)
GATE_ATOL = 1e-2
GATE_RTOL = 1e-2


def _reference_fused_gate(raw_g, A_log, dt_bias, *, lower_bound):
    """Host-side fp32 form of the gate activation the gate kernels share.

    Both ``fused_kda_gate`` and the gate output of ``fused_kda_gate_beta``
    compute ``gate = lower_bound * sigmoid(exp(A_log) * (raw_g + dt_bias))``
    when a ``lower_bound`` is given (vLLM's ``safe_gate``), and
    ``gate = -exp(A_log) * softplus(raw_g + dt_bias)`` otherwise.  ``A_log`` is
    ``[H]`` and ``dt_bias`` is ``[H, K]``; both broadcast over batch and tokens.
    """
    g = raw_g.float()
    if dt_bias is not None:
        g = g + dt_bias.float()
    a = A_log.float().view(1, 1, -1, 1).exp()
    if lower_bound is not None:
        return lower_bound * torch.sigmoid(a * g)
    return -a * F.softplus(g, beta=1.0, threshold=20.0)


def _make_fused_gate_inputs(dtype, shape=None):
    """Raw gate/beta and the per-head gate parameters for the gate entries."""
    seq_len, heads, key_dim = shape or FUSED_GATE_SHAPE
    device = flaggems_vllm.device
    torch.manual_seed(2026)
    raw_g = torch.randn(1, seq_len, heads, key_dim, device=device, dtype=dtype)
    raw_beta = torch.randn(1, seq_len, heads, device=device, dtype=dtype)
    A_log = torch.log(
        torch.empty(heads, device=device, dtype=torch.float32).uniform_(1, 16)
    )
    dt_bias = torch.randn(heads, key_dim, device=device, dtype=torch.float32)
    # 0.25 keeps most rows out of the sigmoid's saturated tails, where a wrong
    # ``A_log`` broadcast or a dropped ``dt_bias`` would still look right.
    return raw_g * 0.25, raw_beta, A_log, dt_bias


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "lower_bound", [LOWER_BOUND, None], ids=["safe_gate", "softplus"]
)
@pytest.mark.fused_kda_gate
@torch.inference_mode()
def test_fused_kda_gate_matches_torch_reference(dtype, lower_bound):
    """``fused_kda_gate`` against the fp32 elementwise reference.

    Covers both activation branches: the ``lower_bound`` safe gate that the KDA
    forward uses and the softplus form vLLM uses when ``lower_bound`` is None.
    """
    raw_g, _, A_log, g_bias = _make_fused_gate_inputs(dtype)

    actual = fused_kda_gate(
        raw_g, A_log, raw_g.shape[-1], g_bias, lower_bound=lower_bound
    )

    assert actual.shape == raw_g.shape
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual).all()

    expected = _reference_fused_gate(raw_g, A_log, g_bias, lower_bound=lower_bound)
    torch.testing.assert_close(
        actual, expected, atol=GATE_ATOL, rtol=GATE_RTOL, msg="gate vs torch"
    )
    # The activation is negative on both branches; a sign flip is a real
    # failure that the 1e-2 budget would otherwise hide.
    assert torch.equal(actual < 0, expected < 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "lower_bound", [LOWER_BOUND, None], ids=["safe_gate", "softplus"]
)
@pytest.mark.parametrize("shape", FUSED_GATE_BETA_SIZES)
@pytest.mark.fused_kda_gate_beta
@torch.inference_mode()
def test_fused_kda_gate_beta_matches_torch_reference(shape, dtype, lower_bound):
    """``fused_kda_gate_beta`` = ``fused_kda_gate`` plus ``sigmoid(raw_beta)``.

    vLLM's fused prefill materialises the gate and the beta in one launch.  The
    gate half is the same elementwise kernel ``fused_kda_gate`` runs, and the
    beta half is exactly ``sigmoid(raw_beta)``; both equivalences are asserted
    next to the fp32 reference so a drift in either half is caught.
    """
    raw_g, raw_beta, A_log, dt_bias = _make_fused_gate_inputs(dtype, shape)

    gate, beta = fused_kda_gate_beta(raw_g, raw_beta, A_log, dt_bias, lower_bound)

    assert gate.shape == raw_g.shape
    assert gate.dtype == torch.float32
    assert beta.shape == raw_beta.shape
    assert beta.dtype == torch.float32
    assert torch.isfinite(gate).all()
    assert torch.isfinite(beta).all()

    expected_gate = _reference_fused_gate(
        raw_g, A_log, dt_bias, lower_bound=lower_bound
    )
    torch.testing.assert_close(
        gate, expected_gate, atol=GATE_ATOL, rtol=GATE_RTOL, msg="gate vs torch"
    )
    torch.testing.assert_close(
        beta,
        torch.sigmoid(raw_beta.float()),
        atol=GATE_ATOL,
        rtol=GATE_RTOL,
        msg="sigmoid(beta) vs torch",
    )
    torch.testing.assert_close(
        gate,
        fused_kda_gate(raw_g, A_log, raw_g.shape[-1], dt_bias, lower_bound=lower_bound),
        atol=GATE_ATOL,
        rtol=GATE_RTOL,
        msg="gate vs fused_kda_gate",
    )


def _make_fused_gate_kda_inputs(*, seq_len, heads, key_dim, value_dim, dtype):
    """Raw q/k/v/g/beta plus the gate parameters of the fused-gate forward."""
    device = flaggems_vllm.device
    torch.manual_seed(2026)
    qk_shape = (1, seq_len, heads, key_dim)
    q = torch.randn(qk_shape, device=device, dtype=dtype)
    k = torch.randn(qk_shape, device=device, dtype=dtype)
    v = torch.randn(1, seq_len, heads, value_dim, device=device, dtype=dtype)
    raw_g = torch.randn(qk_shape, device=device, dtype=dtype) * 0.25
    raw_beta = torch.randn(1, seq_len, heads, device=device, dtype=dtype)
    A_log = torch.log(
        torch.empty(heads, device=device, dtype=torch.float32).uniform_(1, 16)
    )
    g_bias = torch.randn(heads, key_dim, device=device, dtype=torch.float32)
    initial_state = torch.randn(
        1, heads, key_dim, value_dim, device=device, dtype=torch.float32
    )
    return q, k, v, raw_g, raw_beta, A_log, g_bias, initial_state


@pytest.mark.parametrize("T, H, K, V, dtype", FUSED_GATE_KDA_CASES)
@torch.inference_mode()
@pytest.mark.chunk_kda_with_fused_gate_fwd
def test_chunk_kda_with_fused_gate_fwd_matches_torch_reference(T, H, K, V, dtype):
    """One-shot fused-gate forward vs the fp32 recurrent reference.

    The entry takes the raw gate plus ``A_log``/``g_bias`` and applies the
    activation, the beta sigmoid and the in-chunk cumulative gate itself, so
    ``_reference_chunk_kda`` sees the same raw inputs and the comparison also
    checks the gate/beta plumbing against the gate-then-forward path.  Backends
    that hoist the gate (Ascend) quantise it to the input dtype first, hence the
    wider 2% budget.

    ``prod_*`` rows cover the serving prefill tiles at 8K (H=8, K=V=64/128) and
    the 4K variant.
    """
    if (
        flaggems_vllm.vendor_name == "ascend"
        and T == 32768
        and os.environ.get("FG_KDA_ASCEND_SHARED_DEVICE") == "1"
    ):
        # A caller that declares a shared NPU (``FG_KDA_ASCEND_SHARED_DEVICE=1``)
        # cannot run the 32K fused-gate pass safely: a co-tenant on the same card
        # makes it overrun the AICore watchdog (507014).  The default is to run
        # the row -- the CI runner isolates devices on its own.
        pytest.skip(
            "910B: FG_KDA_ASCEND_SHARED_DEVICE=1 declared; the 32K fused-gate"
            " pass can trip the AICore watchdog (507014)"
        )
    q, k, v, raw_g, raw_beta, A_log, g_bias, h0 = _make_fused_gate_kda_inputs(
        seq_len=T, heads=H, key_dim=K, value_dim=V, dtype=dtype
    )
    scale = K**-0.5

    o, ht = chunk_kda_with_fused_gate_fwd(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        g_bias,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        lower_bound=LOWER_BOUND,
        chunk_size=16,
    )

    assert o.shape == v.shape
    assert o.dtype == dtype
    assert ht is not None
    assert torch.isfinite(o).all()
    assert torch.isfinite(ht).all()

    expected, expected_final = _reference_chunk_kda(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        A_log=A_log,
        dt_bias=g_bias,
        state_v_first=True,
        cu_seqlens=None,
    )
    _assert_close("o", o, expected, ref_source="torch")
    _assert_close("ht", ht, expected_final, ref_source="torch")
