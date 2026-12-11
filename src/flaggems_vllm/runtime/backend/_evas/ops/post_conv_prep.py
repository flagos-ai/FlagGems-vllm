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

"""Dual-die Triton implementation of GDN post-conv preparation.

The EVAS fused package imports and exports ``fused_post_conv_prep_triton``.
When the EVAS backend is active, callers use
``flag_gems.fused_post_conv_prep_triton(...)``.  Model integration must route
calls to this entry point; ``gdn.py`` has a separate PyTorch implementation.

The public wrapper keeps the vLLM ``fused_post_conv_prep`` contract:

* ``conv_output`` is ``[L, 2 * H * K + HV * V]``;
* ``a`` and ``b`` are ``[L, HV]``;
* ``A_log`` and ``dt_bias`` are ``[HV]``;
* outputs are ``q:[L, H, K]``, ``k:[L, H, K]``, ``v:[L, HV, V]``,
  ``g:[L, HV]`` and ``beta:[L, HV]``.

Execution requires LPU double-die mode.  One kernel extracts and optionally
normalizes q/k; the other copies v and computes g/beta from the gate inputs.

For L >= 2, the wrapper prepares contiguous token shards along ``dim=0``:
die0 handles ``(L + 1) // 2`` rows and die1 handles ``L // 2`` rows.  Each die
uses complete local copies of ``A_log`` and ``dt_bias``, and outputs retain
the token-sharded layout.  L=1 uses the same dual-die kernels with valid work
only on die0; L=0 returns empty outputs without launching either kernel.
"""


from __future__ import annotations

import logging
from typing import Tuple

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import is_double_die_enabled
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_L2_NORM_EPS = tl.constexpr(1e-6)
_SOFTPLUS_SMALL_X_THRESHOLD = tl.constexpr(-4.0)


def _num_warps(block_size: int) -> int:
    """Choose a conservative warp count for the one-dimensional kernels."""
    if block_size >= 1024:
        return 8
    if block_size >= 256:
        return 4
    return 2


def _block_size(size: int, name: str) -> int:
    """Return a power-of-two block size and reject impractical first-version inputs."""
    block = triton.next_power_of_2(size)
    # EVAS TE operations have a 64 KiB operand limit in several lowering
    # paths.  GDN head dimensions are normally far below this limit, but a
    # clear Python error is preferable to an opaque frontend/compiler error.
    if block > 8192:
        raise ValueError(f"{name}={size} is too large for this standalone kernel")
    return block


@libentry()
@triton.jit
def _qk_norm_kernel(
    conv_output_ptr,
    q_ptr,
    k_ptr,
    num_tokens,
    num_k_heads,
    head_k_dim,
    hk,
    conv_stride_l,
    q_stride_l,
    k_stride_l,
    APPLY_L2NORM: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Run q/k preparation."""
    pid = tl.program_id(0)
    if pid < num_tokens * num_k_heads:
        row = pid // num_k_heads
        head = pid % num_k_heads
        offsets = tl.arange(0, BLOCK_K)
        mask = offsets < head_k_dim
        conv_row = conv_output_ptr + row * conv_stride_l
        head_offset = head * head_k_dim
        q = tl.load(conv_row + head_offset + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        k = tl.load(
            conv_row + hk + head_offset + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        if APPLY_L2NORM:
            q_norm = tl.sqrt(tl.sum(q * q, axis=0)).to(conv_output_ptr.dtype.element_ty)
            k_norm = tl.sqrt(tl.sum(k * k, axis=0)).to(conv_output_ptr.dtype.element_ty)
            q = q / (q_norm.to(tl.float32) + _L2_NORM_EPS)
            k = k / (k_norm.to(tl.float32) + _L2_NORM_EPS)

        out_offset_q = row * q_stride_l + head_offset + offsets
        out_offset_k = row * k_stride_l + head_offset + offsets
        tl.store(q_ptr + out_offset_q, q, mask=mask)
        tl.store(k_ptr + out_offset_k, k, mask=mask)


@libentry()
@triton.jit
def _v_gate_kernel(
    conv_output_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    num_tokens,
    num_v_heads,
    head_v_dim,
    hk,
    conv_stride_l,
    a_stride_l,
    b_stride_l,
    output_v_stride_l,
    g_stride_l,
    beta_stride_l,
    OUTPUT_G_EXP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Run v/gate preparation."""
    pid = tl.program_id(0)
    # A single head makes A_log invariant across tokens. Keep its exponential
    # vector-valued: EVAS cannot lower the resulting scalar math.exp. Only
    # lane zero reads a parameter or writes a gate; padding lanes stay local.
    gate_lanes = tl.arange(0, 2)
    gate_mask = gate_lanes == 0

    if pid < num_tokens * num_v_heads:
        row = pid // num_v_heads
        v_head = pid % num_v_heads
        offsets = tl.arange(0, BLOCK_V)
        v_mask = offsets < head_v_dim
        conv_row = conv_output_ptr + row * conv_stride_l
        v_offset = v_head * head_v_dim + offsets

        v = tl.load(
            conv_row + 2 * hk + v_offset,
            mask=v_mask,
            other=0.0,
        )
        tl.store(v_ptr + row * output_v_stride_l + v_offset, v, mask=v_mask)

        gate_offset = row * a_stride_l + v_head
        x = tl.load(a_ptr + gate_offset).to(tl.float32)
        x += tl.load(dt_bias_ptr + v_head).to(tl.float32)
        a_log = tl.load(a_log_ptr + v_head + gate_lanes, mask=gate_mask, other=0.0).to(
            tl.float32
        )
        exp_neg_abs_x = tl.exp(-tl.abs(x))
        regular_softplus = tl.maximum(x, 0.0) + tl.log(1.0 + exp_neg_abs_x)
        exp_x = tl.exp(tl.minimum(x, 0.0))
        exp_x2 = exp_x * exp_x
        exp_x3 = exp_x2 * exp_x
        exp_x4 = exp_x3 * exp_x
        exp_x5 = exp_x4 * exp_x
        negative_tail_softplus = (
            exp_x - 0.5 * exp_x2 + (1.0 / 3.0) * exp_x3 - 0.25 * exp_x4 + 0.2 * exp_x5
        )
        softplus = tl.where(
            x < _SOFTPLUS_SMALL_X_THRESHOLD,
            negative_tail_softplus,
            regular_softplus,
        )
        g = -tl.exp(a_log) * softplus
        if OUTPUT_G_EXP:
            g = tl.exp(g)

        b = tl.load(b_ptr + row * b_stride_l + v_head).to(tl.float32)
        beta = 1.0 / (1.0 + tl.exp(-b))
        gate_out_offset_g = row * g_stride_l + v_head
        gate_out_offset_beta = row * beta_stride_l + v_head
        tl.store(g_ptr + gate_out_offset_g + gate_lanes, g, mask=gate_mask)
        tl.store(beta_ptr + gate_out_offset_beta, beta)


def _validate_inputs(
    conv_output: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> Tuple[int, int]:
    if conv_output.ndim != 2:
        raise ValueError(
            f"conv_output must be 2-D, got shape {tuple(conv_output.shape)}"
        )
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a and b must be 2-D tensors with shape [L, HV]")
    if a_log.ndim != 1 or dt_bias.ndim != 1:
        raise ValueError("A_log and dt_bias must be 1-D tensors with shape [HV]")

    tensors = (a, b, a_log, dt_bias)
    if any(t.device != conv_output.device for t in tensors):
        raise ValueError("all inputs must be on the same device")
    if conv_output.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(
            "the standalone kernel currently supports conv_output dtypes "
            "float16, bfloat16 and float32"
        )

    length = conv_output.shape[0]
    h = int(num_k_heads)
    k = int(head_k_dim)
    v = int(head_v_dim)
    hv = a_log.shape[0]
    if h <= 0 or k <= 0 or v <= 0 or hv <= 0:
        raise ValueError("num_k_heads, head_k_dim, head_v_dim and HV must be positive")

    expected_qkv_dim = 2 * h * k + hv * v
    if conv_output.shape[1] != expected_qkv_dim:
        raise ValueError(
            f"conv_output.shape[1]={conv_output.shape[1]} does not match "
            f"2*H*K+HV*V={expected_qkv_dim}"
        )
    expected_gate_shape = (length, hv)
    if tuple(a.shape) != expected_gate_shape or tuple(b.shape) != expected_gate_shape:
        raise ValueError(
            f"a and b must have shape {expected_gate_shape}, "
            f"got {tuple(a.shape)} and {tuple(b.shape)}"
        )
    if dt_bias.shape[0] != hv:
        raise ValueError("dt_bias must have the same length as A_log")

    return h, hv


def _empty_output(shape, like: torch.Tensor, *, dtype: torch.dtype | None = None):
    out_dtype = like.dtype if dtype is None else dtype
    if is_double_die_enabled():
        return torch.ops.lpu.empty_with_format(
            list(shape),
            dtype=out_dtype,
            device=like.device,
            split_dim=0 if shape[0] > 1 else None,
            die_affinity=None if shape[0] > 1 else 0,
        )
    return torch.empty(list(shape), dtype=out_dtype, device=like.device)


def fused_post_conv_prep_triton(
    conv_output: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    apply_l2norm: bool = True,
    output_g_exp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare q/k/v/g/beta with the EVAS Triton kernels."""
    logger.debug("GEMS_EVAS FUSED_POST_CONV_PREP_TRITON")
    h, hv = _validate_inputs(
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads,
        head_k_dim,
        head_v_dim,
    )
    length = conv_output.shape[0]
    k = int(head_k_dim)
    v = int(head_v_dim)

    if conv_output.device.type != "lpu":
        raise RuntimeError("fused_post_conv_prep_triton requires an LPU tensor.")

    q = _empty_output((length, h, k), conv_output)
    key = _empty_output((length, h, k), conv_output)
    value = _empty_output((length, hv, v), conv_output)
    g = _empty_output((length, hv), conv_output, dtype=torch.float32)
    beta = _empty_output((length, hv), conv_output, dtype=torch.float32)
    if length == 0:
        return q, key, value, g, beta

    conv_c = conv_output.contiguous()
    a_c = a.contiguous()
    b_c = b.contiguous()
    a_log_c = A_log.contiguous()
    dt_bias_c = dt_bias.contiguous()
    block_k = _block_size(k, "head_k_dim")
    block_v = _block_size(v, "head_v_dim")
    hk = h * k
    with torch_device_fn.device(conv_c.device):
        _qk_norm_kernel[(length * h,)](
            conv_c,
            q,
            key,
            length,
            h,
            k,
            hk,
            conv_c.stride(0),
            q.stride(0),
            key.stride(0),
            APPLY_L2NORM=bool(apply_l2norm),
            BLOCK_K=block_k,
            num_warps=1,
            num_stages=1,
        )
        _v_gate_kernel[(length * hv,)](
            conv_c,
            a_c,
            b_c,
            a_log_c,
            dt_bias_c,
            value,
            g,
            beta,
            length,
            hv,
            v,
            hk,
            conv_c.stride(0),
            a_c.stride(0),
            b_c.stride(0),
            value.stride(0),
            g.stride(0),
            beta.stride(0),
            OUTPUT_G_EXP=bool(output_g_exp),
            BLOCK_V=block_v,
            num_warps=1,
            num_stages=1,
        )
    return q, key, value, g, beta


__all__ = ["fused_post_conv_prep_triton"]
