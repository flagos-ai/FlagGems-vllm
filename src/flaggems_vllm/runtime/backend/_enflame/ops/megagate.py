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

"""Enflame MegaGate entry points backed by the enflame Triton routing kernels."""

from __future__ import annotations

import logging
import math
import threading

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._enflame.ops.grouped_topk import grouped_topk
from flaggems_vllm.runtime.backend._enflame.ops.router_gemm import router_gemm
from flaggems_vllm.runtime.backend._enflame.ops.topk_softmax import topk_softmax
from flaggems_vllm.runtime.backend._enflame.ops.topk_softplus_sqrt import (
    topk_softplus_sqrt,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate.errors import (
    MegaGateContextError,
    UnpreparedShapeError,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate.registry import (
    DSV4,
    PROFILES,
    MegaGateProfile,
    RoutingMode,
    get_profile,
)

logger = logging.getLogger(__name__)

PROFILE = DSV4.name
SUPPORTED_TOKENS = DSV4.supported_tokens
HIDDEN = DSV4.hidden
EXPERTS = DSV4.experts
TOPK = DSV4.topk
ROUTED_SCALING_FACTOR = DSV4.routed_scaling_factor

_GRID_X_MAX = 65535
_CAST_BLOCK = 1024


@triton.jit
def _cast_logits_kernel(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for tile in range(pid, tl.cdiv(n_elements, BLOCK), num_progs):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        values = tl.load(src_ptr + offsets, mask=mask, other=0.0)
        tl.store(dst_ptr + offsets, values.to(dst_ptr.dtype.element_ty), mask=mask)


def _round_logits(logits: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    out = torch.empty(logits.shape, dtype=dtype, device=logits.device)
    numel = logits.numel()
    if numel:
        grid = (min(triton.cdiv(numel, _CAST_BLOCK), _GRID_X_MAX),)
        _cast_logits_kernel[grid](logits, out, numel, BLOCK=_CAST_BLOCK, num_warps=1)
    return out


def _require_supported_tokens(profile: MegaGateProfile, tokens: int) -> None:
    if tokens not in profile.supported_tokens:
        raise ValueError(
            f"MegaGate profile {profile.name!r} rejects T={tokens}; "
            f"supported={profile.supported_tokens}"
        )


def _is_device(device: torch.device) -> bool:
    return device.type in ("gcu", "cuda")


def _validate_inputs(
    profile: MegaGateProfile,
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
    routed_scaling_factor: float,
) -> tuple[int, torch.device]:
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not isinstance(gate_weight, torch.Tensor):
        raise TypeError("gate_weight must be a torch.Tensor")
    if x.ndim != 2 or gate_weight.ndim != 2:
        raise ValueError("x and gate_weight must both be rank-2 tensors")
    tokens = int(x.shape[0])
    _require_supported_tokens(profile, tokens)
    device = x.device
    invalid = (
        tuple(x.shape) != (tokens, profile.hidden)
        or tuple(gate_weight.shape) != (profile.experts, profile.hidden)
        or x.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or not _is_device(device)
        or gate_weight.device != device
        or not x.is_contiguous()
        or not gate_weight.is_contiguous()
    )
    if profile.uses_correction_bias:
        if not isinstance(correction_bias, torch.Tensor):
            raise TypeError("correction_bias must be a torch.Tensor")
        invalid = invalid or (
            tuple(correction_bias.shape) != (profile.experts,)
            or correction_bias.dtype != torch.float32
            or correction_bias.device != device
            or not correction_bias.is_contiguous()
        )
    elif correction_bias is not None:
        raise ValueError(f"{profile.name} does not accept correction_bias")
    if invalid:
        raise ValueError(f"inputs violate the {profile.name} ABI")
    scale = float(routed_scaling_factor)
    if not math.isfinite(scale) or scale != profile.routed_scaling_factor:
        raise ValueError(
            "routed_scaling_factor must be exactly " f"{profile.routed_scaling_factor}"
        )
    return tokens, device


class MegaGateContext:
    """Prepared MegaGate shape bindings for one profile on enflame."""

    def __init__(self, *, profile: str = PROFILE) -> None:
        self._profile_spec = get_profile(profile)
        self._lock = threading.RLock()
        self._shape_bindings: dict[tuple[torch.device, int], float] = {}

    @property
    def profile(self) -> str:
        return self._profile_spec.name

    @property
    def profile_spec(self) -> MegaGateProfile:
        return self._profile_spec

    @property
    def supported_tokens(self) -> tuple[int, ...]:
        return self._profile_spec.supported_tokens

    @property
    def source_leaf_by_tokens(self) -> dict[int, str]:
        return dict(self._profile_spec.source_leaf_by_tokens)

    @property
    def prepared_tokens(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(sorted({tokens for _, tokens in self._shape_bindings}))

    def prepare(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        correction_bias: torch.Tensor | None = None,
        *,
        routed_scaling_factor: float | None = None,
    ) -> float:
        scaling = (
            self._profile_spec.routed_scaling_factor
            if routed_scaling_factor is None
            else routed_scaling_factor
        )
        with self._lock:
            tokens, device = _validate_inputs(
                self._profile_spec, x, gate_weight, correction_bias, scaling
            )
            self._shape_bindings[(device, tokens)] = float(scaling)
            return float(scaling)

    def clear_cached_descriptors(self) -> None:
        pass

    def close(self) -> None:
        with self._lock:
            self._shape_bindings.clear()


def create_megagate_context(*, profile: str = PROFILE) -> MegaGateContext:
    return MegaGateContext(profile=profile)


def _run_profile(
    profile: MegaGateProfile,
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = int(x.shape[0])
    device = x.device
    logits = router_gemm(x, gate_weight)
    routing = profile.routing_mode
    if routing is RoutingMode.SQRT_SOFTPLUS_BIAS:
        weights = torch.empty(
            (tokens, profile.topk), device=device, dtype=torch.float32
        )
        indices = torch.empty((tokens, profile.topk), device=device, dtype=torch.int64)
        token_expert_indices = torch.empty(
            (tokens, profile.topk), device=device, dtype=torch.int32
        )
        topk_softplus_sqrt(
            weights,
            indices,
            token_expert_indices,
            logits,
            True,
            scaling,
            correction_bias=correction_bias,
        )
        return weights, indices
    rounded = _round_logits(logits, torch.bfloat16)
    if routing is RoutingMode.GROUPED_SIGMOID_BIAS:
        return grouped_topk(
            rounded,
            profile.expert_group_count,
            profile.topk_group,
            profile.topk,
            True,
            scaling,
            correction_bias,
            1,
        )
    if routing is RoutingMode.SOFTMAX:
        if scaling != profile.routed_scaling_factor:
            raise NotImplementedError(
                "enflame softmax routing requires the profile scaling factor"
            )
        weights = torch.empty(
            (tokens, profile.topk), device=device, dtype=torch.float32
        )
        indices = torch.empty((tokens, profile.topk), device=device, dtype=torch.int32)
        token_expert_indices = torch.empty(
            (tokens, profile.topk), device=device, dtype=torch.int32
        )
        topk_softmax(weights, indices, token_expert_indices, rounded, True)
        return weights, indices
    raise NotImplementedError(f"unsupported MegaGate routing: {routing}")


def megagate(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor | None = None,
    *,
    context: MegaGateContext,
    routed_scaling_factor: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_ENFLAME MEGAGATE")
    if not isinstance(context, MegaGateContext):
        raise TypeError("context must be MegaGateContext")
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 2:
        raise ValueError("x must be rank two")
    tokens = int(x.shape[0])
    device = x.device
    scaling = (
        context.profile_spec.routed_scaling_factor
        if routed_scaling_factor is None
        else routed_scaling_factor
    )
    with context._lock:
        binding = context._shape_bindings.get((device, tokens))
        if binding is None:
            _require_supported_tokens(context.profile_spec, tokens)
            if not _is_device(device):
                raise ValueError("MegaGate requires GCU inputs")
            raise UnpreparedShapeError(
                f"T={tokens} was not prepared on {device}; call context.prepare first"
            )
        _validate_inputs(context.profile_spec, x, gate_weight, correction_bias, scaling)
        return _run_profile(
            context.profile_spec, x, gate_weight, correction_bias, float(scaling)
        )


__all__ = [
    "EXPERTS",
    "HIDDEN",
    "MegaGateContext",
    "MegaGateContextError",
    "MegaGateProfile",
    "PROFILE",
    "PROFILES",
    "ROUTED_SCALING_FACTOR",
    "SUPPORTED_TOKENS",
    "TOPK",
    "UnpreparedShapeError",
    "create_megagate_context",
    "megagate",
]
