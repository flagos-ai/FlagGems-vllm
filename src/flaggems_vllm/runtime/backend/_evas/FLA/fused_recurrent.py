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

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Retains the recurrent formulation from flash-linear-attention (MIT):
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang.
"""EVAS stride-aware recurrent GDN with vLLM's value-major state cache.

Uses pure int32 index arithmetic and vector exp lowering required by EPU.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor
from ._offsets import check_offsets
from .recurrent_state import commit_recurrent_snapshots
from .triton_ops_helper import exp

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["T"])
def _recurrent_gdn_kernel(
    Q,
    Kp,
    Vp,
    G,
    Beta,
    State,
    Out,
    Final,
    Cu,
    Indices,
    Accepted,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    POOL: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
    SS: tl.constexpr,
    IX: tl.constexpr,
    WIDTH: tl.constexpr,
    VARLEN: tl.constexpr,
    INDEXED: tl.constexpr,
    TABLE: tl.constexpr,
    SPEC: tl.constexpr,
    INITIAL: tl.constexpr,
    INPLACE: tl.constexpr,
    VECTOR_BETA: tl.constexpr,
    NORMALIZE: tl.constexpr,
    HAS_G: tl.constexpr,
    HAS_BETA: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0)
    nv = tl.cdiv(V, BV)
    iv = pid % nv
    nh = pid // nv
    n = nh // HV
    hv = nh % HV
    h = hv // (HV // H)
    if VARLEN:
        start = tl.load(Cu + n)
        end = tl.load(Cu + n + 1)
        batch = 0
    else:
        start = 0
        end = T
        batch = n
    rk = tl.arange(0, BK)
    rv = iv * BV + tl.arange(0, BV)
    mask = (rv[:, None] < V) & (rk[None, :] < K)
    slot = n
    valid_i = (n >= 0).to(tl.int32)
    if INDEXED:
        col = 0
        if SPEC:
            col = tl.load(Accepted + n) - 1
        in_col = (col >= 0).to(tl.int32) * (col < WIDTH).to(tl.int32)
        safe_col = in_col * col
        slot = tl.load(Indices + n * IX[0] + safe_col * IX[1])
        valid_i = in_col * (slot > 0).to(tl.int32) * (slot < POOL).to(tl.int32)
    if valid_i != 0:
        state_offsets = hv * SS[1] + rv[:, None] * SS[2] + rk[None, :] * SS[3]
        acc = tl.full((BV, BK), 0.0, tl.float32)
        if INITIAL:
            acc = tl.load(
                State + slot * SS[0] + state_offsets,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        for t in range(start, end):
            q = tl.load(
                Q + batch * QS[0] + t * QS[1] + h * QS[2] + rk * QS[3],
                mask=rk < K,
                other=0.0,
            ).to(tl.float32)
            k = tl.load(
                Kp + batch * KS[0] + t * KS[1] + h * KS[2] + rk * KS[3],
                mask=rk < K,
                other=0.0,
            ).to(tl.float32)
            v = tl.load(
                Vp + batch * VS[0] + t * VS[1] + hv * VS[2] + rv * VS[3],
                mask=rv < V,
                other=0.0,
            ).to(tl.float32)
            if NORMALIZE:
                q = q / tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
                k = k / tl.sqrt(tl.sum(k * k, 0) + 1.0e-6)
            q *= scale
            if HAS_G:
                # Vector load required so exp lowers cleanly on EVAS.
                g = tl.load(
                    G + batch * GS[0] + t * GS[1] + hv * GS[2] + tl.arange(0, 1)
                ).to(tl.float32)
                acc *= exp(g)[None, :]
            delta = v - tl.sum(acc * k[None, :], 1)
            if HAS_BETA:
                bp = Beta + batch * BS[0] + t * BS[1] + hv * BS[2]
                if VECTOR_BETA:
                    beta = tl.load(bp + rv * BS[3], mask=rv < V, other=0.0).to(
                        tl.float32
                    )
                else:
                    beta = tl.load(bp).to(tl.float32)
                delta *= beta
            acc += delta[:, None] * k[None, :]
            out = tl.sum(acc * q[None, :], 1)
            token = batch * T + t
            tl.store(
                Out + (token * HV + hv) * V + rv,
                out.to(Out.dtype.element_ty),
                mask=rv < V,
            )
            if INPLACE:
                if TABLE:
                    final_col = t - start
                    if final_col < WIDTH:
                        dest = tl.load(Indices + n * IX[0] + final_col * IX[1])
                        if dest > 0:
                            if dest < POOL:
                                tl.store(
                                    Final + dest * SS[0] + state_offsets,
                                    acc.to(Final.dtype.element_ty),
                                    mask=mask,
                                )
            else:
                offsets = ((token * HV + hv) * V + rv[:, None]) * K + rk[None, :]
                tl.store(
                    Final + offsets,
                    acc.to(Final.dtype.element_ty),
                    mask=mask,
                )
        if INPLACE and (not TABLE):
            if end > start:
                tl.store(
                    Final + slot * SS[0] + state_offsets,
                    acc.to(Final.dtype.element_ty),
                    mask=mask,
                )
    else:
        zero_out = tl.zeros((BV,), dtype=Out.dtype.element_ty)
        for t in range(start, end):
            token = batch * T + t
            tl.store(
                Out + (token * HV + hv) * V + rv,
                zero_out,
                mask=rv < V,
            )


def _as_index_int32(tensor):
    """EPU has no int64: index tensors must reach the kernel as int32."""
    if tensor is None or tensor.dtype == torch.int32:
        return tensor
    return cast_tensor(tensor, torch.int32)


def fused_recurrent_gated_delta_rule_fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    inplace_final_state=True,
    cu_seqlens=None,
    ssm_state_indices=None,
    num_accepted_tokens=None,
    use_qk_l2norm_in_kernel=False,
    assume_unique_slots=False,
):
    logger.debug("GEMS_EVAS FUSED_RECURRENT_GATED_DELTA_RULE_FWD")
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        raise ValueError("q/k must have identical [B,T,H,K] shapes; v must be rank 4")
    B, T, H, K = q.shape
    HV, V = v.shape[-2:]
    if v.shape[:2] != (B, T) or min(H, HV, K, V) <= 0 or HV % H:
        raise ValueError("Invalid GVA dimensions")
    if K > 256:
        raise NotImplementedError("Recurrent GDN supports K <= 256")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError("Recurrent GDN supports FP16, BF16 and FP32")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q/k/v must have the same dtype")
    if scale is None:
        scale = K**-0.5
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if cu_seqlens is not None:
        if B != 1 or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 1:
            raise ValueError("Packed varlen requires B=1 and cu_seqlens[N+1]")
        if not cu_seqlens.is_contiguous() or cu_seqlens.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("cu_seqlens must be contiguous int32/int64")
        N = cu_seqlens.numel() - 1
    else:
        N = B
    if inplace_final_state and initial_state is None:
        raise ValueError("In-place mode requires initial_state")
    if initial_state is not None:
        if initial_state.ndim != 4 or initial_state.shape[1:] != (HV, V, K):
            raise ValueError("initial_state must use [pool, HV, V, K] layout")
        if initial_state.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Unsupported state dtype")
        if any(s <= 0 for s in initial_state.stride()):
            raise ValueError("State must have positive non-overlapping strides")
        ordered = sorted(zip(initial_state.stride(), initial_state.shape))
        extent = 1
        for stride, size in ordered:
            if size > 1 and stride < extent:
                raise ValueError("Overlapping state is unsupported")
            extent = max(extent, stride * size)
        pool, ss = initial_state.shape[0], initial_state.stride()
        if ssm_state_indices is None and pool < N:
            raise ValueError("State pool is smaller than the sequence count")
    else:
        pool, ss = N, (HV * V * K, V * K, K, 1)
    ix, width = (0, 0), 1
    if ssm_state_indices is not None:
        if initial_state is None:
            raise ValueError("Indexed mode requires an initial state pool")
        if ssm_state_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("State indices must be int32/int64")
        if ssm_state_indices.ndim not in (1, 2) or ssm_state_indices.shape[0] != N:
            raise ValueError("State indices must have shape [N] or [N,width]")
        if ssm_state_indices.ndim == 2:
            width = ssm_state_indices.shape[1]
            if width == 0:
                raise ValueError("State table cannot have zero width")
            ix = ssm_state_indices.stride()
        else:
            ix = (ssm_state_indices.stride(0), 0)
    if num_accepted_tokens is not None:
        if ssm_state_indices is None or ssm_state_indices.ndim != 2:
            raise ValueError("Accepted-token counts require a 2D state table")
        if (
            num_accepted_tokens.shape != (N,)
            or not num_accepted_tokens.is_contiguous()
            or num_accepted_tokens.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Accepted-token counts must be contiguous int32/int64 [N]")
    if g is not None and g.shape != (B, T, HV):
        raise ValueError("g must have shape [B,T,HV]")
    if beta is not None and beta.shape not in ((B, T, HV), (B, T, HV, V)):
        raise ValueError("beta must have shape [B,T,HV] or [B,T,HV,V]")
    for tensor in (
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
    ):
        if tensor is not None and tensor.device != q.device:
            raise ValueError("All inputs must be on the same device")
    for tensor in (g, beta):
        if tensor is not None and tensor.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("g/beta must be floating point")
    check_offsets(q, k, v, g, beta, initial_state, ssm_state_indices, cu_seqlens)
    if not inplace_final_state:
        check_offsets(sizes=(B * T * HV * V * K,))
    o = (
        torch.empty(v.shape, dtype=v.dtype, device=v.device)
        if cu_seqlens is None
        else torch.zeros(v.shape, dtype=v.dtype, device=v.device)
    )
    final = (
        initial_state
        if inplace_final_state
        else torch.zeros(
            (B * T, HV, V, K),
            dtype=initial_state.dtype if initial_state is not None else torch.float32,
            device=q.device,
        )
    )
    if B * T == 0:
        return o, final
    if N == 0:
        raise ValueError("Nonempty input requires at least one sequence")

    def _contig(tensor):
        if tensor is None:
            return None
        if not tensor.is_contiguous() or tensor.storage_offset() != 0:
            if tensor.numel() == 0:
                return torch.empty(
                    tensor.shape, dtype=tensor.dtype, device=tensor.device
                )
            return tensor.clone(memory_format=torch.contiguous_format)
        return tensor

    def _can_use_direct_strided_state(tensor):
        if tensor is None or tensor.device.type != "lpu":
            return False
        if not inplace_final_state or ssm_state_indices is None:
            return False
        if N > 1 and not assume_unique_slots:
            return False
        if tensor.stride(1) != V * K or tensor.stride(2) != K or tensor.stride(3) != 1:
            return False
        stride0 = tensor.stride(0)
        if stride0 < HV * V * K:
            return False
        if (pool - 1) * stride0 + HV * V * K >= (1 << 31):
            return False
        try:
            if tensor.split_dim() != -1:
                return False
        except AttributeError:
            return False
        return True

    q_w = _contig(q)
    k_w = _contig(k)
    v_w = _contig(v)
    g_w = _contig(g)
    beta_w = _contig(beta)
    direct_strided_state = _can_use_direct_strided_state(initial_state)
    if direct_strided_state:
        stride0 = initial_state.stride(0)
        region = (pool - 1) * stride0 + HV * V * K
        state_w = initial_state.as_strided(
            (region,), (1,), storage_offset=initial_state.storage_offset()
        )
        ss = (stride0, V * K, K, 1)
    else:
        state_w = _contig(initial_state)
    cu_i32 = _contig(_as_index_int32(cu_seqlens))
    idx_i32 = _contig(_as_index_int32(ssm_state_indices))
    acc_i32 = _contig(_as_index_int32(num_accepted_tokens))
    # When multiple sequences update an indexed state pool in-place, isolate
    # snapshots from the initial state and commit deterministic last writers
    # unless the caller guarantees unique per-sequence slots (e.g. vLLM decode).
    use_snapshot_commit = (
        inplace_final_state
        and state_w is not None
        and idx_i32 is not None
        and N > 1
        and not assume_unique_slots
    )
    if use_snapshot_commit:
        check_offsets(sizes=(B * T * HV * V * K,))
    snapshots = (
        torch.zeros((B * T, HV, V, K), dtype=state_w.dtype, device=q.device)
        if use_snapshot_commit
        else None
    )
    final_w = (
        snapshots
        if use_snapshot_commit
        else (state_w if inplace_final_state else final)
    )
    if state_w is not None and not direct_strided_state:
        ss = state_w.stride()
    if idx_i32 is not None:
        if idx_i32.ndim == 2:
            ix = idx_i32.stride()
        else:
            ix = (idx_i32.stride(0), 0)

    bv = 32 if V >= 32 else 16
    bs = beta_w.stride() if beta_w is not None else (0, 0, 0)
    if len(bs) == 3:
        bs = (*bs, 0)
    total = N * HV * triton.cdiv(V, bv)
    with torch_device_fn.device(q.device):
        _recurrent_gdn_kernel[(total,)](
            q_w,
            k_w,
            v_w,
            g_w,
            beta_w,
            state_w,
            o,
            final_w,
            cu_i32,
            idx_i32,
            acc_i32,
            scale,
            T,
            H,
            HV,
            K,
            V,
            pool,
            q_w.stride(),
            k_w.stride(),
            v_w.stride(),
            g_w.stride() if g_w is not None else (0, 0, 0),
            bs,
            ss,
            ix,
            width,
            cu_i32 is not None,
            idx_i32 is not None,
            idx_i32 is not None and idx_i32.ndim == 2,
            acc_i32 is not None,
            state_w is not None,
            inplace_final_state and not use_snapshot_commit,
            beta_w is not None and beta_w.ndim == 4,
            use_qk_l2norm_in_kernel,
            g_w is not None,
            beta_w is not None,
            triton.next_power_of_2(K),
            bv,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
        if use_snapshot_commit:
            commit_recurrent_snapshots(
                state_w,
                snapshots,
                cu_i32,
                idx_i32,
                acc_i32,
                B,
                T,
                table=(idx_i32.ndim == 2),
                width=width,
            )
    if (
        inplace_final_state
        and not direct_strided_state
        and state_w is not initial_state
    ):
        initial_state.copy_(state_w)
    return o, final


def _install_fused_recurrent_override():
    import importlib

    for mod_name in (
        "flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule",
        "flaggems_vllm.ops",
    ):
        try:
            _mod = importlib.import_module(mod_name)
        except Exception:
            continue
        if (
            getattr(_mod, "fused_recurrent_gated_delta_rule_fwd", None)
            is not fused_recurrent_gated_delta_rule_fwd
        ):
            setattr(
                _mod,
                "fused_recurrent_gated_delta_rule_fwd",
                fused_recurrent_gated_delta_rule_fwd,
            )


_install_fused_recurrent_override()
