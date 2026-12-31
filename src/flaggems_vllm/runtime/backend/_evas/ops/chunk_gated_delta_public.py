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

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.ops.index_select import (
    index_select as _evas_index_select,
)
from flag_gems.runtime.backend._evas.utils.double_die import (
    is_double_die_enabled,
    is_stream_capturing,
)
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.ops.FLA import chunk_gated_delta_rule_fwd as _generic_chunk_fwd
from flaggems_vllm.ops.FLA.chunk_gated_delta_direct import (
    can_use_chunk_gated_delta_rule_direct,
    chunk_gated_delta_rule_direct_fwd,
)
from flaggems_vllm.runtime import torch_device_fn

from .chunk_gated_delta_rule import chunk_gated_delta_rule_fwd as _evas_chunk_fwd

logger = logging.getLogger(__name__)


def _align_evas_qk_heads(q, k, v, dual):
    heads = v.shape[2]
    key_heads = q.shape[2]
    group = heads // key_heads
    if not dual or heads < 2 or ((heads + 1) // 2) % group == 0:
        return q, k
    # Broadcast each key head to its existing value-head group. This preserves
    # every original q/k value while making each die's head ownership integral.
    indices = torch.tensor(
        [head // group for head in range(heads)], dtype=torch.int32, device=q.device
    )
    return _evas_index_select(q, 2, indices), _evas_index_select(k, 2, indices)


def chunk_gated_delta_rule_fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_offsets=None,
):
    logger.debug("GEMS_EVAS CHUNK_GATED_DELTA_RULE_FWD")
    dual = bool(torch_device_fn.is_double_die_enabled())
    if dual and v.shape[2] < 2:
        # The generic single-head path cannot accept precomputed metadata.
        if cu_seqlens is not None and is_stream_capturing(q.device):
            raise NotImplementedError(
                "EVAS dual-die single-head varlen GDN cannot capture chunk metadata"
            )
        # Retain the original public fallback for the private pipeline's
        # pre-existing single-head restriction, without changing die mode.
        return _generic_chunk_fwd(
            q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens
        )
    q, k = _align_evas_qk_heads(q, k, v, dual)
    return _evas_chunk_fwd(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )


@libentry()
@triton.jit
def _l2_normalize_last_dim_kernel(
    x,
    out,
    K,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_x_k,
    stride_o_b,
    stride_o_t,
    stride_o_h,
    BLOCK_K: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1)
    b = tl.program_id(2)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K

    x_base = x + b * stride_x_b + t * stride_x_t + h * stride_x_h
    values = tl.load(x_base + offs * stride_x_k, mask=mask, other=0.0).to(tl.float32)
    inv_norm = 1.0 / tl.maximum(tl.sqrt(tl.sum(values * values, axis=0)), 1e-6)
    o_base = out + b * stride_o_b + t * stride_o_t + h * stride_o_h
    tl.store(o_base + offs, (values * inv_norm).to(out.dtype.element_ty), mask=mask)


def _as_seq_first(
    x: torch.Tensor,
    *,
    name: str,
    head_first: bool,
    expected_ndim: int,
) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.ndim != expected_ndim:
        raise ValueError(f"{name} must be {expected_ndim}D, got shape {tuple(x.shape)}")
    if head_first:
        return x.transpose(1, 2)
    return x


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
) -> None:
    B, T, Hg, K = q.shape
    Bk, Tk, Hk, Kk = k.shape
    Bv, Tv, H, V = v.shape

    float_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    tensors = {"k": k, "v": v, "beta": beta, "g": g}
    for name, tensor in tensors.items():
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
    if k.dtype != q.dtype:
        raise ValueError("k must have the same dtype as q")
    if v.dtype != q.dtype:
        raise ValueError("v must have the same dtype as q")
    if beta.dtype not in float_dtypes:
        raise ValueError("beta must have a floating-point dtype")
    if g.dtype not in float_dtypes:
        raise ValueError("g must have a floating-point dtype")

    if (Bk, Tk, Hk, Kk) != (B, T, Hg, K):
        raise ValueError(
            "q and k must have matching [B, T, Hq, K] shapes after layout conversion"
        )
    if (Bv, Tv) != (B, T):
        raise ValueError("v must have matching B and T dimensions with q/k")
    if H % Hg != 0:
        raise ValueError("the q/k head count must divide the v head count")
    if beta.shape != (B, T, H):
        raise ValueError(
            f"beta must have shape {(B, T, H)} after layout conversion, got {tuple(beta.shape)}"
        )
    if g.shape != (B, T, H):
        raise ValueError(
            f"g must have shape {(B, T, H)} after layout conversion, got {tuple(g.shape)}"
        )
    if cu_seqlens is not None:
        if not isinstance(cu_seqlens, torch.Tensor):
            raise TypeError("cu_seqlens must be a torch.Tensor")
        if cu_seqlens.ndim != 1:
            raise ValueError("cu_seqlens must be a 1D tensor")
        if cu_seqlens.dtype not in (torch.int32, torch.long):
            raise ValueError("cu_seqlens must have dtype torch.int32 or torch.long")
        if cu_seqlens.device != q.device:
            raise ValueError("cu_seqlens must be on the same device as q")
        if B != 1:
            raise ValueError("cu_seqlens packed varlen inputs must use B=1")

    if initial_state is not None:
        if initial_state.device != q.device:
            raise ValueError("initial_state must be on the same device as q")
        if initial_state.dtype not in (q.dtype, torch.float32):
            raise ValueError(
                "initial_state must have the same dtype as q or torch.float32"
            )
        expected_n = B if cu_seqlens is None else cu_seqlens.numel() - 1
        expected_shape = (expected_n, H, K, V)
        if initial_state.shape != expected_shape:
            raise ValueError(
                f"initial_state must have shape {expected_shape}, got {tuple(initial_state.shape)}"
            )


def _write_core_attn_out(o: torch.Tensor, core_attn_out: torch.Tensor) -> torch.Tensor:
    if core_attn_out.numel() < o.numel():
        raise ValueError(
            f"core_attn_out has {core_attn_out.numel()} elements, need at least {o.numel()}"
        )
    if core_attn_out.shape == o.shape:
        core_attn_out.copy_(o)
        return core_attn_out
    if (
        core_attn_out.ndim == 3
        and o.ndim == 4
        and o.shape[0] == 1
        and core_attn_out.shape[1:] == o.shape[2:]
    ):
        dest = core_attn_out[: o.shape[1]]
        dest.copy_(o[0])
        return dest.unsqueeze(0)
    destination = core_attn_out.reshape(-1)[: o.numel()].view_as(o)
    destination.copy_(o)
    return destination


def _direct_contiguous(x: torch.Tensor) -> torch.Tensor:
    return x if x.is_contiguous() else x.contiguous()


def _l2_normalize_last_dim(x: torch.Tensor) -> torch.Tensor:
    B, T, H, K = x.shape
    if x.device.type == "lpu" and is_double_die_enabled():
        split_dim = 0 if B > 1 else (1 if T > 1 else None)
        out = torch.ops.lpu.empty_with_format(
            [B, T, H, K],
            dtype=x.dtype,
            device=x.device,
            split_dim=split_dim,
            die_affinity=None if split_dim is not None else 0,
        )
    else:
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.numel() == 0:
        return out
    block_k = triton.next_power_of_2(K)
    with torch_device_fn.device(x.device):
        _l2_normalize_last_dim_kernel[(H, T, B)](
            x,
            out,
            K,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            BLOCK_K=block_k,
            num_warps=1,
            num_stages=1,
        )
    return out


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    BT: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    head_first: bool = True,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    core_attn_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Public wrapper for the chunk gated delta rule forward operator.

    Inputs follow common FLA layouts:
    - ``head_first=True``: q/k/v are ``[B, H, T, D]`` and beta/g are ``[B, H, T]``.
    - ``head_first=False``: q/k/v are ``[B, T, H, D]`` and beta/g are ``[B, T, H]``.

    q/k may use fewer heads than v when the q/k head count divides the v head count.
    For varlen graph capture, supply both chunk_indices and chunk_offsets.
    Refresh their contents when cu_seqlens changes before replay. The dual-die
    single-head fallback supports varlen only outside graph capture.
    """
    logger.debug("GEMS_EVAS CHUNK_GATED_DELTA_RULE")
    if BT != 64:
        raise ValueError("chunk_gated_delta_rule currently supports only BT=64")

    q_seq = _as_seq_first(q, name="q", head_first=head_first, expected_ndim=4)
    k_seq = _as_seq_first(k, name="k", head_first=head_first, expected_ndim=4)
    v_seq = _as_seq_first(v, name="v", head_first=head_first, expected_ndim=4)
    beta_seq = _as_seq_first(beta, name="beta", head_first=head_first, expected_ndim=3)
    g_seq = _as_seq_first(g, name="g", head_first=head_first, expected_ndim=3)

    _validate_inputs(q_seq, k_seq, v_seq, beta_seq, g_seq, initial_state, cu_seqlens)

    if scale is None:
        scale = k_seq.shape[-1] ** -0.5

    B, T, Hg, K = q_seq.shape
    H, V = v_seq.shape[2], v_seq.shape[3]
    if (
        initial_state is None
        and cu_seqlens is None
        and g_seq.dtype == q_seq.dtype
        and beta_seq.dtype == q_seq.dtype
        and T <= 128
        and K <= 128
        and V <= 128
        and H % Hg == 0
    ):
        q_direct = _direct_contiguous(q_seq)
        k_direct = _direct_contiguous(k_seq)
        v_direct = _direct_contiguous(v_seq)
        g_direct = _direct_contiguous(g_seq)
        beta_direct = _direct_contiguous(beta_seq)
        if can_use_chunk_gated_delta_rule_direct(
            q=q_direct,
            k=k_direct,
            v=v_direct,
            g=g_direct,
            beta=beta_direct,
            initial_state=None,
            cu_seqlens=None,
        ):
            o, final_state = chunk_gated_delta_rule_direct_fwd(
                q=q_direct,
                k=k_direct,
                v=v_direct,
                g=g_direct,
                beta=beta_direct,
                scale=float(scale),
                initial_state=None,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            if head_first:
                o = o.transpose(1, 2)
            if core_attn_out is not None:
                o = _write_core_attn_out(o, core_attn_out)
            return o, final_state

    if use_qk_l2norm_in_kernel:
        q_seq = _l2_normalize_last_dim(q_seq)
        k_seq = _l2_normalize_last_dim(k_seq)

    _, o, _, final_state, _, _, _ = chunk_gated_delta_rule_fwd(
        q=q_seq,
        k=k_seq,
        v=v_seq,
        g=g_seq,
        beta=beta_seq,
        scale=float(scale),
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )

    if head_first:
        o = o.transpose(1, 2)
    if core_attn_out is not None:
        o = _write_core_attn_out(o, core_attn_out)
    return o, final_state
