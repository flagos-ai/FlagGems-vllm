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

"""Ascend BSND FlashAttention package (pure_tle, cann_fp32, cann_fp16_bm256).

Exports:
  - ``flash_attention_bsnd``: unified BSND FlashAttention entrypoint supporting
    ``impl`` in ``("auto", "pure_tle", "cann_fp32", "cann_fp16_bm256")``,
    environment override ``FLAGGEMS_ASCEND_FA_BSND_IMPL``, optional
    ``learnable_sink``, bottom-right ``causal`` masking, and ``return_lse``.
  - ``flash_attention_forward``: Ascend-specialized drop-in override matching
    ``flaggems_vllm.ops.attention.flash_attention_forward`` for D=128 BSND
    inputs (delegating unsupported shapes/features to the generic Triton
    ``flaggems_vllm.ops.attention.flash_attention_forward``).
"""

from __future__ import annotations

import os
from typing import Optional, Union

import torch

from flaggems_vllm.runtime.backend._ascend.ops.flash_attention_bsnd._utils import (
    SUPPORTED_HEAD_DIM,
    supports_cann_raw,
)
from flaggems_vllm.runtime.backend._ascend.ops.flash_attention_bsnd.pure_tle import (
    flash_attention_bsnd_pure_tle,
)

IMPL_ENV_VAR = "FLAGGEMS_ASCEND_FA_BSND_IMPL"
VALID_IMPLS = ("auto", "pure_tle", "cann_fp32", "cann_fp16_bm256")


def _select_impl(impl: str, q: torch.Tensor) -> str:
    chosen = impl
    if chosen == "auto":
        env_impl = os.getenv(IMPL_ENV_VAR)
        if env_impl:
            chosen = env_impl.strip()

    if chosen not in VALID_IMPLS:
        raise ValueError(
            f"Unsupported flash_attention_bsnd impl={chosen!r}; "
            f"expected one of {VALID_IMPLS}"
        )

    if chosen == "auto":
        if q.dtype == torch.bfloat16 and supports_cann_raw()[0]:
            return "cann_fp16_bm256"
        return "pure_tle"
    return chosen


def available_impls() -> tuple[str, ...]:
    """Return the BSND FlashAttention implementations available in this env."""
    if supports_cann_raw()[0]:
        return ("pure_tle", "cann_fp32", "cann_fp16_bm256")
    return ("pure_tle",)


def flash_attention_bsnd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    learnable_sink: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    causal: bool = False,
    impl: str = "auto",
    return_lse: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """BSND FlashAttention on Ascend NPU.

    Args:
        q: Query tensor of shape ``(B, Sq, Hq, 128)`` (bf16 or fp16).
        k: Key tensor of shape ``(B, Skv, Hkv, 128)``, ``Hq % Hkv == 0``.
        v: Value tensor of shape ``(B, Skv, Hkv, 128)``.
        learnable_sink: Optional per-head sink logit of shape ``(Hq,)``.
        scale: Softmax scale; defaults to ``1 / sqrt(D)``.
        causal: Apply bottom-right causal masking when True.
        impl: Implementation selector:
            - ``"auto"``: reads ``FLAGGEMS_ASCEND_FA_BSND_IMPL`` if set;
              otherwise picks ``"cann_fp16_bm256"`` for bf16 when CANN raw
              primitives are available, and ``"pure_tle"`` otherwise.
            - ``"pure_tle"``: pure Triton/TLE (bf16 & fp16, zero C++).
            - ``"cann_fp32"``: custom CANN primitives with FP32 Softmax (bf16).
            - ``"cann_fp16_bm256"``: custom CANN BM=256 FP16 Softmax (bf16).
        return_lse: When True, returns ``(out, lse)`` where ``lse`` has shape
            ``(B, Hq, Sq)`` in FP32.
    """
    selected = _select_impl(impl, q)
    if selected == "pure_tle":
        return flash_attention_bsnd_pure_tle(
            q,
            k,
            v,
            learnable_sink=learnable_sink,
            scale=scale,
            causal=causal,
            return_lse=return_lse,
        )
    if selected == "cann_fp32":
        from flaggems_vllm.runtime.backend._ascend.ops.flash_attention_bsnd.cann_fp32 import (  # noqa: E501
            flash_attention_bsnd_cann_fp32,
        )

        return flash_attention_bsnd_cann_fp32(
            q,
            k,
            v,
            learnable_sink=learnable_sink,
            scale=scale,
            causal=causal,
            return_lse=return_lse,
        )
    if selected == "cann_fp16_bm256":
        from flaggems_vllm.runtime.backend._ascend.ops.flash_attention_bsnd.cann_fp16_bm256 import (  # noqa: E501
            flash_attention_bsnd_cann_fp16_bm256,
        )

        return flash_attention_bsnd_cann_fp16_bm256(
            q,
            k,
            v,
            learnable_sink=learnable_sink,
            scale=scale,
            causal=causal,
            return_lse=return_lse,
        )
    raise ValueError(f"Unsupported impl={selected!r}")


def _can_use_bsnd_fast_path(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cumulative_sequence_length_q,
    cumulative_sequence_length_k,
    dropout_p: float,
    return_debug_mask: bool,
    softcap: float,
    window_size_left,
    window_size_right,
    seqused_k,
    alibi_slopes,
) -> bool:
    if (
        cumulative_sequence_length_q is not None
        or cumulative_sequence_length_k is not None
        or seqused_k is not None
        or alibi_slopes is not None
    ):
        return False
    if dropout_p != 0.0 or return_debug_mask or softcap != 0.0:
        return False
    if (window_size_left is not None and window_size_left >= 0) or (
        window_size_right is not None and window_size_right >= 0
    ):
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    if (
        query.shape[-1] != SUPPORTED_HEAD_DIM
        or key.shape[-1] != SUPPORTED_HEAD_DIM
        or value.shape[-1] != SUPPORTED_HEAD_DIM
    ):
        return False
    if query.dtype not in (torch.bfloat16, torch.float16):
        return False
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if query.stride(-1) != 1 or key.stride(-1) != 1 or value.stride(-1) != 1:
        return False
    if query.shape[0] <= 0 or query.shape[1] <= 0 or key.shape[1] <= 0:
        return False
    if key.shape[2] <= 0 or (query.shape[2] % key.shape[2]) != 0:
        return False
    return True


def flash_attention_forward(
    query,
    key,
    value,
    cumulative_sequence_length_q,
    cumulative_sequence_length_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    return_debug_mask,
    *,
    scale=None,
    softcap=0.0,
    window_size_left=None,
    window_size_right=None,
    seqused_k=None,
    alibi_slopes=None,
    disable_splitkv=False,
    learnable_sink=None,
    impl="auto",
):
    """Ascend-specialized flash_attention_forward returning a 5-tuple."""
    if _can_use_bsnd_fast_path(
        query,
        key,
        value,
        cumulative_sequence_length_q,
        cumulative_sequence_length_k,
        dropout_p,
        return_debug_mask,
        softcap,
        window_size_left,
        window_size_right,
        seqused_k,
        alibi_slopes,
    ):
        out, lse = flash_attention_bsnd(
            query,
            key,
            value,
            learnable_sink=learnable_sink,
            scale=scale,
            causal=bool(is_causal),
            impl=impl,
            return_lse=True,
        )
        return (out, lse, None, None, None)

    if learnable_sink is not None:
        raise NotImplementedError(
            "learnable_sink is only supported on the Ascend BSND D=128 fast path"
        )

    from flaggems_vllm.ops.attention import (
        flash_attention_forward as _generic_flash_attention_forward,
    )

    return _generic_flash_attention_forward(
        query,
        key,
        value,
        cumulative_sequence_length_q,
        cumulative_sequence_length_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale=scale,
        softcap=softcap,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        seqused_k=seqused_k,
        alibi_slopes=alibi_slopes,
        disable_splitkv=disable_splitkv,
    )


__all__ = [
    "IMPL_ENV_VAR",
    "VALID_IMPLS",
    "available_impls",
    "flash_attention_bsnd",
    "flash_attention_forward",
]
