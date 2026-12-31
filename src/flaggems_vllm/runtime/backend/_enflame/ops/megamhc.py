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

"""Enflame MegaMHC entry points backed by the enflame mHC Triton kernels."""

from __future__ import annotations

import torch

from flaggems_vllm.runtime.backend._enflame.ops.mhc_with_norm import (
    mhc_fused_post_pre_with_norm,
)

__all__ = ["MegaMHCContext", "create_mega_mhc_context", "mega_mhc"]


class MegaMHCContext:
    """Layer-static binding for one MegaMHC layer on the Enflame backend."""

    def __init__(
        self,
        device: torch.device,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor | None,
    ) -> None:
        self.device = device
        self.fn = fn
        self.hc_scale = hc_scale
        self.hc_base = hc_base
        self.norm_weight = norm_weight


def _check_tensor(name: str, tensor, device: torch.device) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("MegaMHC context inputs must all be torch.Tensor objects")
    if tensor.device != device:
        raise ValueError(f"{name} must be on the same device as x")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.storage_offset() != 0:
        raise ValueError(f"{name}.storage_offset must be 0")
    return tensor


def _validate_contract(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None,
) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError("MegaMHC context inputs must all be torch.Tensor objects")
    device = x.device
    for name, tensor in (
        ("x", x),
        ("residual", residual),
        ("post_layer_mix", post_layer_mix),
        ("comb_res_mix", comb_res_mix),
        ("fn", fn),
        ("hc_scale", hc_scale),
        ("hc_base", hc_base),
    ):
        _check_tensor(name, tensor, device)
    if norm_weight is not None:
        _check_tensor("norm_weight", norm_weight, device)

    if residual.dim() != 3:
        raise ValueError("residual must have shape (T, hc, hidden)")
    tokens, hc_mult, hidden = residual.shape
    hc_hidden = hc_mult * hidden
    hc_mult3 = 2 * hc_mult + hc_mult * hc_mult
    if residual.dtype != torch.bfloat16:
        raise NotImplementedError("MegaMHC residual must use bfloat16")
    if x.shape != (tokens, hidden) or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be bfloat16 with shape ({tokens}, {hidden})")
    if post_layer_mix.dtype != torch.float32 or post_layer_mix.shape not in (
        (tokens, hc_mult, 1),
        (tokens, hc_mult),
    ):
        raise ValueError(
            f"post_layer_mix must be float32 with shape ({tokens}, {hc_mult}, 1)"
        )
    if comb_res_mix.dtype != torch.float32 or comb_res_mix.shape != (
        tokens,
        hc_mult,
        hc_mult,
    ):
        raise ValueError(
            f"comb_res_mix must be float32 with shape "
            f"({tokens}, {hc_mult}, {hc_mult})"
        )
    if fn.dtype != torch.float32 or fn.shape != (hc_mult3, hc_hidden):
        raise ValueError(f"fn must be float32 with shape ({hc_mult3}, {hc_hidden})")
    if hc_scale.dtype != torch.float32 or hc_scale.shape != (3,):
        raise ValueError("hc_scale must be float32 with shape (3,)")
    if hc_base.dtype != torch.float32 or hc_base.shape != (hc_mult3,):
        raise ValueError(f"hc_base must be float32 with shape ({hc_mult3},)")
    if norm_weight is not None and norm_weight.shape != (hidden,):
        raise ValueError(f"norm_weight must have shape ({hidden},)")


def create_mega_mhc_context(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    *,
    profile=None,
) -> MegaMHCContext:
    """Validate the layer-static MegaMHC contract and return a binding."""
    del profile
    _validate_contract(
        x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight
    )
    return MegaMHCContext(
        x.device,
        fn,
        hc_scale,
        hc_base,
        norm_weight,
    )


def mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    tile_n: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    *,
    context: MegaMHCContext,
    out=None,
):
    """Run the enflame mHC post/pre/Sinkhorn/RMSNorm Triton kernels."""
    if not isinstance(context, MegaMHCContext):
        raise ValueError(
            "mega_mhc requires a context created by create_mega_mhc_context"
        )
    if n_splits != 1 or tile_n != 1:
        raise NotImplementedError("MegaMHC supports only n_splits=1 and tile_n=1")
    _validate_contract(
        x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight
    )
    outputs = mhc_fused_post_pre_with_norm(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits,
        tile_n,
        norm_weight,
        norm_eps,
    )
    if out is None:
        return outputs
    if not isinstance(out, tuple) or len(out) != 4:
        raise TypeError("out must be a four-tensor tuple")
    for dst, src in zip(out, outputs):
        if dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError(
                "out tensor must match shape "
                f"{tuple(src.shape)} and dtype {src.dtype}"
            )
        dst.copy_(src)
    return out
