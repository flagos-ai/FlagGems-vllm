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

"""hygon SiLU/mul FP8 quantization with default/expand CUDA Graph tuning.

Default schedules are searched for each input key; explicit FlagTune enables
the larger expand space. LibEntry caches the tuned launches and handles HCU
buffer-pointer specialization.
"""

from contextlib import nullcontext
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.silu_mul_per_token_group_quant_fp8_colmajor import (
    _input_beta,
    _launch_platform_fp8,
    _needs_general_quantization,
    _prune_silu_tiles,
    _silu_mul_quant_tile,
    _validate_and_allocate,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner


@libentry()
@libtuner(
    configs=runtime.get_tuned_config(
        "silu_mul_per_token_group_quant_fp8_tile_hygon_default"
    ),
    flagtune_op_name="silu_mul_per_token_group_quant_fp8_colmajor",
    flagtune_expand_op_name="silu_mul_per_token_group_quant_fp8_tile_hygon",
    key=[
        "M",
        "N",
        "DTYPE",
        "UE",
        "HAS_CLAMP",
        "DEVICE_NAME",
        "INDEX64",
        "GROUP_SIZE",
    ],
    prune_configs_by={"early_config_prune": _prune_silu_tiles},
    use_cuda_graph=True,
    rep=30,
)
@triton.jit(do_not_specialize=["CLAMP"])
def _silu_mul_quant_autotuned(
    X,
    Q,
    S,
    M: tl.constexpr,
    N: tl.constexpr,
    EPS: tl.constexpr,
    CLAMP,
    HAS_CLAMP: tl.constexpr,
    UE: tl.constexpr,
    DTYPE: tl.constexpr,
    DEVICE_NAME: tl.constexpr,
    INDEX64: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BR: tl.constexpr,
    BG: tl.constexpr,
):
    _silu_mul_quant_tile(
        X,
        Q,
        S,
        M,
        N,
        EPS,
        CLAMP,
        HAS_CLAMP,
        UE,
        BR,
        BG,
        "hygon",
        GROUP_SIZE,
        ALPHA,
        BETA,
        INDEX64,
    )


def _silu_grid(meta):
    return (meta["M"] // meta["BR"], meta["N"] // (2 * meta["GROUP_SIZE"] * meta["BG"]))


_launch_tuned_silu = _silu_mul_quant_autotuned.bind(
    _silu_grid, tensor_arg_count=3, enable_fp_fusion=False
)
_device_name = lru_cache(maxsize=None)(torch_device_fn.get_device_name)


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
    output, scales, use_ue8m0 = _validate_and_allocate(
        input, output, use_ue8m0, group_size
    )
    m, n = input.shape
    if m == 0 or n == 0:
        return output, scales

    beta = _input_beta(beta)
    guard = (
        nullcontext()
        if torch_device_fn.current_device() == input.device.index
        else torch_device_fn.device(input.device)
    )
    with guard:
        if _needs_general_quantization(output, use_ue8m0, eps, clamp_limit):
            _launch_platform_fp8(
                input,
                output,
                scales,
                use_ue8m0,
                eps,
                clamp_limit,
                group_size,
                alpha,
                beta,
            )
            return output, scales
        _launch_tuned_silu(
            input,
            output,
            scales,
            m,
            n,
            eps,
            clamp_limit if clamp_limit is not None else 0.0,
            clamp_limit is not None,
            use_ue8m0,
            str(input.dtype),
            _device_name(input.device),
            input.numel() >= 2**31,
            group_size,
            alpha,
            beta,
        )
    return output, scales
