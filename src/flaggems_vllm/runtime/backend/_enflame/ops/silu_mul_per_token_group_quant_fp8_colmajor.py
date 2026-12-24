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

"""Enflame GCU fused SiLU/multiply and per-token group FP8 quantization."""

import logging
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.silu_mul_per_token_group_quant_fp8_colmajor import (
    _input_beta,
    _prune_silu_rows,
    _validate_and_allocate,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

__all__ = ["silu_mul_per_token_group_quant_fp8_colmajor"]


@triton.jit
def _enflame_gated_product(
    gate,
    up,
    clamp,
    alpha,
    beta,
    HAS_CLAMP: tl.constexpr,
    HAS_BETA: tl.constexpr,
):
    dtype: tl.constexpr = gate.dtype
    if HAS_CLAMP:
        gate = tl.minimum(gate.to(tl.float32), clamp).to(dtype)
        up = tl.clamp(up.to(tl.float32), -clamp, clamp).to(dtype)
    gate = gate.to(tl.float32)
    silu = (gate / (1.0 + tl.exp(-gate * alpha))).to(dtype)
    if HAS_BETA:
        up = (up.to(tl.float32) + beta).to(dtype)
    return (silu * up).to(tl.float32)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("silu_mul_per_token_group_quant_fp8_colmajor"),
    key=[
        "M",
        "K",
        "DTYPE",
        "USE_UE8M0",
        "HAS_CLAMP",
        "FP8_MAX",
        "GROUP_SIZE",
    ],
    prune_configs_by={"early_config_prune": _prune_silu_rows},
    use_cuda_graph=False,
    warmup=5,
    rep=20,
)
@triton.jit(do_not_specialize=["eps", "clamp_limit", "alpha", "beta"])
def _silu_mul_quant_kernel(
    X,
    Q,
    S,
    M: tl.constexpr,
    K: tl.constexpr,
    eps,
    clamp_limit,
    DTYPE: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FP8_MAX: tl.constexpr = 448.0,
    GROUP_SIZE: tl.constexpr = 128,
    alpha=1.0,
    beta=0.0,
    HAS_BETA: tl.constexpr = True,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    cols = group * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    offsets = rows[:, None] * (2 * K) + cols[None, :]
    gate = tl.load(X + offsets)
    up = tl.load(X + offsets + K)
    values = _enflame_gated_product(
        gate, up, clamp_limit, alpha, beta, HAS_CLAMP, HAS_BETA
    )
    absmax = tl.maximum(tl.max(tl.abs(values), axis=1), eps)
    scales = absmax * (1.0 / FP8_MAX)
    if USE_UE8M0:
        scales = tl.exp2(tl.ceil(tl.log2(scales)))
    quantized = tl.clamp(values / scales[:, None], -FP8_MAX, FP8_MAX)
    tl.store(Q + rows[:, None] * K + cols[None, :], quantized.to(Q.dtype.element_ty))
    tl.store(S + group * M + rows, scales)


def silu_mul_per_token_group_quant_fp8_colmajor(
    input: torch.Tensor,
    output: torch.Tensor | None = None,
    use_ue8m0: bool | None = None,
    eps: float = 1e-10,
    clamp_limit: float | None = None,
    group_size: int = 128,
    alpha: float = 1.0,
    beta: float = 0.0,
):
    """Return quantized activations and column-major FP32 scales."""
    logger.debug("GEMS_ENFLAME SILU_MUL_PER_TOKEN_GROUP_QUANT_FP8_COLMAJOR")
    if runtime.device.vendor_name != "enflame":
        raise NotImplementedError("this implementation requires an enflame GCU device")
    output, scales, use_ue8m0 = _validate_and_allocate(
        input, output, use_ue8m0, group_size
    )
    m, n = input.shape
    if not input.numel():
        return output, scales

    beta = _input_beta(beta)
    guard = (
        nullcontext()
        if torch_device_fn.current_device() == input.device.index
        else torch_device_fn.device(input.device)
    )
    with guard:
        _silu_mul_quant_kernel[
            lambda meta: (m // meta["BLOCK_M"], n // (2 * group_size))
        ](
            input,
            output,
            scales,
            m,
            n // 2,
            eps,
            clamp_limit if clamp_limit is not None else 0.0,
            str(input.dtype),
            use_ue8m0,
            clamp_limit is not None,
            FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
            GROUP_SIZE=group_size,
            alpha=alpha,
            beta=beta if beta is not None else 0.0,
            HAS_BETA=beta is not None,
        )
    return output, scales
