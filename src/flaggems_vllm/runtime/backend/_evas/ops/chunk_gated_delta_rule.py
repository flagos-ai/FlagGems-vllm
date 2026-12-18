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

"""EVAS backend implementation of ``chunk_gated_delta_rule_fwd``.

The generic FlagGems implementation fuses cumsum + KKT + triangular inverse
into one kernel (``fused_cumsum_kkt_solve_tril``).  On EVAS that fused kernel
produces garbage output, while the un-fused pipeline matches the reference.
The exact root cause is still under investigation; using the split pipeline is
a characterized workaround, not a proven explanation.

This backend version keeps the exact same math but splits the pipeline into
separate kernels, so every read is of data produced by an earlier kernel
launch:

    chunk_local_cumsum -> chunk_scaled_dot_kkt_fwd -> solve_tril
    -> recompute_w_u_fwd -> chunk_gated_delta_rule_fwd_h -> chunk_fwd_o

The kernels are copied under ``_evas/FLA`` so EVAS-specific changes
(int32 index math for EPU, dual-die scheduling) stay in the backend instead of
the shared upstream FLA package.

Dual-die: no stage reduces over heads, so the head axis is split across dies
(``split_dim=2``; ``final_state``/``initial_state`` are ``[N, H, K, V]``, dim 1).
q/k split on Hg heads, everything else on H heads, so GQA requires
``ceil(H/2) % (H // Hg) == 0``.  Metadata tensors are replicated per die.
"""

import logging

import torch
from flag_gems.runtime.backend._evas.utils.double_die import is_double_die_enabled

from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor
from ..FLA.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from ..FLA.chunk_o import chunk_fwd_o
from ..FLA.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from ..FLA.cumsum import chunk_local_cumsum
from ..FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from ..FLA.nonfinite_recurrence import recover_nonfinite_outputs
from ..FLA.solve_tril import solve_tril
from ..FLA.wy_fast import recompute_w_u_fwd

logger = logging.getLogger(__name__)

QK_HEAD_SPLIT_DIM = 2
HEAD_SPLIT_DIM = 2


def _validate_fwd_state(k, v, initial_state, cu_seqlens):
    sequences = k.shape[0]
    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError("cu_seqlens must be a 1D tensor with at least two entries")
        if cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must have dtype torch.int32 or torch.int64")
        if cu_seqlens.device != k.device:
            raise ValueError("cu_seqlens must be on the same device as k")
        sequences = cu_seqlens.numel() - 1
    if initial_state is not None:
        expected = (sequences, v.shape[2], k.shape[3], v.shape[3])
        if tuple(initial_state.shape) != expected:
            raise ValueError(
                f"initial_state must have shape {expected}, got {tuple(initial_state.shape)}"
            )
        if initial_state.device != k.device:
            raise ValueError("initial_state must be on the same device as k")


def _check_dual_die_heads(Hg: int, H: int) -> None:
    # die0 owns heads [0, ceil(H/2)); its local k shard holds ceil(Hg/2) key
    # heads.  They line up iff ceil(H/2) is a multiple of the GQA group size.
    if H % Hg != 0:
        raise RuntimeError(
            f"chunk_gated_delta_rule_fwd: H ({H}) must be a multiple of Hg ({Hg})"
        )
    G = H // Hg
    if H < 2 or ((H + 1) // 2) % G != 0:
        raise RuntimeError(
            "chunk_gated_delta_rule_fwd: cannot split heads across dies for "
            f"H={H}, Hg={Hg}: ceil(H/2) must be a multiple of H//Hg, and H>=2. "
            "Run in single-die mode (e.g., torch.lpu.SingleDieMode(die_affinity=0)) "
            "for this shape."
        )


def _chunk_size_for_sequence(T: int, is_varlen: bool) -> int:
    if is_varlen:
        return 64
    return min(64, max(16, 1 << (T - 1).bit_length()))


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
):
    """Forward of the gated delta rule, chunked parallel form.

    Matches the generic ``flag_gems.chunk_gated_delta_rule_fwd`` contract and
    returns ``(g_cumsum, o, A_inv, final_state, None, None, None)``.
    """
    logger.debug("GEMS_EVAS CHUNK_GATED_DELTA_RULE_FWD")

    _validate_fwd_state(k, v, initial_state, cu_seqlens)

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()
    if not g.is_contiguous():
        g = g.contiguous()
    if not beta.is_contiguous():
        beta = beta.contiguous()
    if initial_state is not None and not initial_state.is_contiguous():
        initial_state = initial_state.contiguous()
    if cu_seqlens is not None:
        if not cu_seqlens.is_contiguous():
            cu_seqlens = cu_seqlens.contiguous()
        # EPU does not support int64: an int64 cu_seqlens is addressed as 32-bit
        # elements inside the kernels, so bos/eos come out shifted.  The public
        # API keeps int64, but the kernels only ever load it as int32.
        cu_seqlens = cast_tensor(cu_seqlens, torch.int32)

    chunk_size = _chunk_size_for_sequence(q.shape[1], cu_seqlens is not None)

    # No stage reduces over heads, so a head split needs no cross-die communication.
    # Each stage normalizes its own input layout, so only the GQA check is needed here.
    if is_double_die_enabled():
        _check_dual_die_heads(k.shape[QK_HEAD_SPLIT_DIM], v.shape[HEAD_SPLIT_DIM])

    output_dtype = v.dtype
    matrix_dtype = k.dtype
    with torch_device_fn.device(q.device):
        if cu_seqlens is not None:
            if chunk_indices is not None:
                if not chunk_indices.is_contiguous():
                    chunk_indices = chunk_indices.contiguous()
                chunk_indices = cast_tensor(chunk_indices, torch.int32)
            else:
                chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
            if chunk_offsets is not None:
                if not chunk_offsets.is_contiguous():
                    chunk_offsets = chunk_offsets.contiguous()
                chunk_offsets = cast_tensor(chunk_offsets, torch.int32)
            else:
                chunk_offsets = prepare_chunk_offsets(cu_seqlens, chunk_size)
        else:
            chunk_indices = None
            chunk_offsets = None
        # Preserve low-precision input values while keeping the triangular
        # inverse, transformed values and recurrent state products in FP32.
        # Rounding these intermediates can amplify error along the recurrence.
        if k.dtype in (torch.float16, torch.bfloat16):
            q, k, v = (cast_tensor(t, torch.float32) for t in (q, k, v))
            g, beta = (cast_tensor(t, torch.float32) for t in (g, beta))
        # The un-fused kernels keep the cumulative gate in fp32 (the fused
        # upstream kernel does the same internally); ``chunk_scaled_dot_kkt_fwd``
        # applies exp() directly to it and requires an fp32/fp64 operand on EVAS.
        g_cumsum = chunk_local_cumsum(
            g,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            output_dtype=torch.float32,
            chunk_indices=chunk_indices,
        )
        A = chunk_scaled_dot_kkt_fwd(
            k=k,
            beta=beta,
            g=g_cumsum,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            output_dtype=torch.float32,
            chunk_indices=chunk_indices,
        )
        # Matrix products consume the compute dtype, so promoted inputs keep
        # the FP32 inverse until the public return.
        A = solve_tril(
            A=A,
            cu_seqlens=cu_seqlens,
            output_dtype=torch.float32,
            chunk_indices=chunk_indices,
        )
        A = cast_tensor(A, k.dtype)
        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            g_cumsum=g_cumsum,
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g_cumsum,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        o = chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g_cumsum,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )

        o, final_state = recover_nonfinite_outputs(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            transformed=v_new,
            output=o,
            initial_state=initial_state,
            final_state=final_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
        )

    return (
        g_cumsum,
        cast_tensor(o, output_dtype),
        cast_tensor(A, matrix_dtype),
        final_state,
        None,
        None,
        None,
    )
