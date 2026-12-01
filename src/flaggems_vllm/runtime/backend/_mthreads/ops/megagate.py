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


"""MTT S5000 MegaGate for the four reference routing contracts."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import torch

from flaggems_vllm.runtime import torch_device_fn

from . import _megagate_native, _megagate_qwen


class UnpreparedShapeError(RuntimeError):
    """The context has no prepared runner for the requested device and shape."""


@dataclass(frozen=True)
class MegaGateProfile:
    name: str
    hidden: int
    experts: int
    topk: int
    routed_scaling_factor: float
    routing: str
    uses_correction_bias: bool
    supported_tokens: tuple[int, ...]

    @property
    def source_leaf_by_tokens(self) -> dict[int, str]:
        return {tokens: self.routing for tokens in self.supported_tokens}


_DSV4 = MegaGateProfile(
    name="dsv4_flash",
    hidden=4096,
    experts=256,
    topk=6,
    routed_scaling_factor=1.5,
    routing="sqrt_softplus_bias",
    uses_correction_bias=True,
    supported_tokens=(1028, 2048, 3076, 3805, 4100, 4835, 7884, 8221, 13021, 16384),
)
_DSV32 = MegaGateProfile(
    name="dsv32",
    hidden=7168,
    experts=256,
    topk=8,
    routed_scaling_factor=2.5,
    routing="grouped_sigmoid_bias",
    uses_correction_bias=True,
    supported_tokens=(1028, 1756, 2048, 3076, 3805, 8276, 12292, 12372, 14305, 16384),
)
_QWEN_H2048 = MegaGateProfile(
    name="qwen_h2048_e256_k8",
    hidden=2048,
    experts=256,
    topk=8,
    routed_scaling_factor=1.0,
    routing="softmax",
    uses_correction_bias=False,
    supported_tokens=(
        1034,
        1035,
        1036,
        1352,
        2048,
        3104,
        4107,
        4108,
        4138,
        4434,
        4435,
        4436,
        9309,
        9330,
        11469,
        13421,
        13422,
        16384,
    ),
)
_QWEN_H4096 = MegaGateProfile(
    name="qwen_h4096_e512_k10",
    hidden=4096,
    experts=512,
    topk=10,
    routed_scaling_factor=1.0,
    routing="softmax",
    uses_correction_bias=False,
    supported_tokens=(
        1035,
        1036,
        2048,
        4107,
        4108,
        4434,
        4435,
        5240,
        8214,
        13421,
        13422,
        16384,
    ),
)

PROFILES = {
    profile.name: profile for profile in (_DSV4, _DSV32, _QWEN_H2048, _QWEN_H4096)
}


def _validate(profile, x, gate_weight, correction_bias, routed_scaling_factor):
    if not isinstance(x, torch.Tensor) or not isinstance(gate_weight, torch.Tensor):
        raise TypeError("x and gate_weight must be tensors")
    if x.ndim != 2 or x.shape[1] != profile.hidden:
        raise ValueError(f"x must have shape [tokens, {profile.hidden}]")
    tokens = x.shape[0]
    if tokens not in profile.supported_tokens:
        raise ValueError(
            f"MUSA MegaGate rejects T={tokens}; supported={profile.supported_tokens}"
        )
    if gate_weight.shape != (profile.experts, profile.hidden):
        raise ValueError(
            f"gate_weight must have shape [{profile.experts}, {profile.hidden}]"
        )
    tensors = (x, gate_weight)
    if profile.uses_correction_bias:
        if not isinstance(correction_bias, torch.Tensor):
            raise TypeError("correction_bias must be a tensor")
        if correction_bias.shape != (profile.experts,):
            raise ValueError(f"correction_bias must have shape [{profile.experts}]")
        if correction_bias.dtype != torch.float32:
            raise TypeError("correction_bias must be FP32")
        tensors += (correction_bias,)
    elif correction_bias is not None:
        raise ValueError("this MUSA MegaGate profile does not accept correction_bias")
    device = x.device
    if (
        device.type != "musa"
        or gate_weight.device != device
        or correction_bias is not None
        and correction_bias.device != device
    ):
        raise ValueError("all MegaGate inputs must be on the same MUSA device")
    if x.dtype != torch.bfloat16 or gate_weight.dtype != torch.bfloat16:
        raise TypeError("x and gate_weight must be BF16")
    for tensor in tensors:
        if not tensor.is_contiguous() or tensor.is_neg() or tensor.data_ptr() % 16:
            raise ValueError("MegaGate inputs must be contiguous and 16-byte aligned")
    if (
        routed_scaling_factor is not None
        and routed_scaling_factor != profile.routed_scaling_factor
    ):
        raise ValueError(
            f"MUSA MegaGate requires routed_scaling_factor={profile.routed_scaling_factor}"
        )
    return tokens, device


class MegaGateContext:
    """Track prepared MUSA devices and exact token counts for one profile."""

    def __init__(self, *, profile: str = _DSV32.name) -> None:
        if profile not in PROFILES:
            raise NotImplementedError(f"MUSA MegaGate supports {tuple(PROFILES)}")
        self._profile_spec = PROFILES[profile]
        self._lock = Lock()
        self._prepared = {}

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
    def kernel_count_per_call(self) -> int:
        return 1

    @property
    def source_leaf_by_tokens(self) -> dict[int, str]:
        return self._profile_spec.source_leaf_by_tokens

    @property
    def prepared_tokens(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(sorted({tokens for _, tokens, _ in self._prepared}))

    def _key(self, device, tokens):
        # H4096 uses last-arrival routing with scratch and counters. Reuse is
        # safe in stream order; another stream must prepare its own buffers.
        stream = (
            torch_device_fn.current_stream(device).musa_stream
            if self._profile_spec is _QWEN_H4096
            else None
        )
        return device, tokens, stream

    def prepare(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        correction_bias: torch.Tensor | None = None,
        *,
        routed_scaling_factor: float | None = None,
    ) -> None:
        tokens, device = _validate(
            self._profile_spec, x, gate_weight, correction_bias, routed_scaling_factor
        )
        key = self._key(device, tokens)
        with self._lock:
            if key in self._prepared:
                return
            if torch_device_fn.get_device_capability(device) != (3, 1):
                raise NotImplementedError("MUSA MegaGate requires MP31")
            with torch_device_fn.device(device):
                if self._profile_spec.uses_correction_bias:
                    runner = _megagate_native.Prepared(
                        x, gate_weight, correction_bias, self._profile_spec.topk
                    )
                else:
                    runner = _megagate_qwen.Prepared(
                        x, gate_weight, self._profile_spec.topk
                    )
            self._prepared[key] = runner

    def clear_cached_descriptors(self) -> None:
        """Release address-bound descriptors held by prepared runners."""
        with self._lock:
            for runner in self._prepared.values():
                runner.clear_cached_descriptors()

    def close(self) -> None:
        with self._lock:
            self._prepared.clear()


def create_megagate_context(*, profile: str = _DSV32.name) -> MegaGateContext:
    """Create a caller-owned context for one admitted MUSA MegaGate profile."""
    return MegaGateContext(profile=profile)


def megagate(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor | None = None,
    *,
    context: MegaGateContext,
    routed_scaling_factor: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project and route one prepared MUSA shape."""
    if not isinstance(context, MegaGateContext):
        raise TypeError("context must be a MUSA MegaGateContext")
    tokens, device = _validate(
        context.profile_spec, x, gate_weight, correction_bias, routed_scaling_factor
    )
    runner = context._prepared.get(context._key(device, tokens))
    if runner is None:
        raise UnpreparedShapeError(
            f"T={tokens} was not prepared on {device} for this stream"
        )
    if device.index == torch_device_fn.current_device():
        return runner(x, gate_weight, correction_bias)
    with torch_device_fn.device(device):
        return runner(x, gate_weight, correction_bias)
