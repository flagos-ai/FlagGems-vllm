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
from typing import Tuple

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.runtime.backend._evas.utils.readonly_data import _is_logically_contiguous

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["num_tokens", "eps"])
def _fused_q_kv_rmsnorm_kernel(
    q_ptr,
    q_out_ptr,
    kv_ptr,
    kv_out_ptr,
    q_weight_ptr,
    kv_weight_ptr,
    num_tokens,
    q_in_stride,
    q_out_stride,
    kv_in_stride,
    kv_out_stride,
    eps,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
):
    task = tl.program_id(0)
    token_idx = tl.program_id(1)

    if task == 0:
        q_offsets = tl.arange(0, Q_BLOCK_SIZE)
        q_row = q_ptr + token_idx * q_in_stride
        q_out_row = q_out_ptr + token_idx * q_out_stride
        q_mask = q_offsets < Q_SIZE
        q = tl.load(q_row + q_offsets, mask=q_mask, other=0.0).to(tl.float32)
        q_var = tl.sum(q * q, axis=0) / Q_SIZE
        q_rrms = tl.rsqrt(q_var + eps)
        q_weight = tl.load(q_weight_ptr + q_offsets, mask=q_mask, other=0.0).to(
            tl.float32
        )
        q_result = q * q_rrms * q_weight
        tl.store(
            q_out_row + q_offsets,
            q_result.to(q_out_row.dtype.element_ty),
            mask=q_mask,
        )
    if task == 1:
        kv_offsets = tl.arange(0, KV_BLOCK_SIZE)
        kv_row = kv_ptr + token_idx * kv_in_stride
        kv_out_row = kv_out_ptr + token_idx * kv_out_stride
        kv_mask = kv_offsets < KV_SIZE
        kv_value = tl.load(kv_row + kv_offsets, mask=kv_mask, other=0.0).to(tl.float32)
        kv_var = tl.sum(kv_value * kv_value, axis=0) / KV_SIZE
        kv_rrms = tl.rsqrt(kv_var + eps)
        kv_weight = tl.load(kv_weight_ptr + kv_offsets, mask=kv_mask, other=0.0).to(
            tl.float32
        )
        kv_result = kv_value * kv_rrms * kv_weight
        tl.store(
            kv_out_row + kv_offsets,
            kv_result.to(kv_out_row.dtype.element_ty),
            mask=kv_mask,
        )


def _materialize_if_detached_split_view(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize detached dual-die views (e.g. under torch.inference_mode).

    Under ``torch.inference_mode()``, PyTorch omits ``_base`` on views such as
    ``qr_kv.split([q_lora_rank, head_dim], dim=-1)``. FlagTree's EVAS buffer
    bridge requires a dense, zero-offset owning base when staging a sharded
    (``split_dim != -1``) tensor, so detached views must be materialized into
    a fresh contiguous buffer before kernel launch.
    """
    if tensor.device.type != "lpu" or tensor.numel() == 0 or tensor._base is not None:
        return tensor
    split_dim = tensor.split_dim()
    if split_dim == -1:
        return tensor
    if not _is_logically_contiguous(tensor) or tensor.storage_offset() != 0:
        return tensor.clone(memory_format=torch.contiguous_format)
    itemsize = tensor.element_size()
    exact_bytes = tensor.numel() * itemsize
    storage_bytes = tensor.untyped_storage().nbytes()
    if storage_bytes == exact_bytes:
        return tensor
    if 0 <= split_dim < tensor.ndim:
        axis = tensor.shape[split_dim]
        padded_bytes = 2 * ((axis + 1) // 2) * (tensor.numel() // axis) * itemsize
        if storage_bytes == padded_bytes:
            return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def fused_q_kv_rmsnorm(
    qr: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_EVAS FUSED_Q_KV_RMSNORM")
    assert qr.ndim == 2 and kv.ndim == 2
    assert qr.shape[0] == kv.shape[0]
    assert qr.stride(-1) == 1 and kv.stride(-1) == 1
    assert q_weight.shape == (qr.shape[1],)
    assert kv_weight.shape == (kv.shape[1],)
    assert _is_logically_contiguous(q_weight) and _is_logically_contiguous(kv_weight)
    assert qr.device == kv.device == q_weight.device == kv_weight.device

    qr = _materialize_if_detached_split_view(qr)
    kv = _materialize_if_detached_split_view(kv)
    q_weight = _materialize_if_detached_split_view(q_weight)
    kv_weight = _materialize_if_detached_split_view(kv_weight)

    qr_out = torch.empty_like(qr)
    kv_out = torch.empty_like(kv)
    num_tokens = qr.shape[0]
    if num_tokens == 0:
        return qr_out, kv_out

    q_block_size = triton.next_power_of_2(qr.shape[1])
    kv_block_size = triton.next_power_of_2(kv.shape[1])

    with torch_device_fn.device(qr.device):
        _fused_q_kv_rmsnorm_kernel[(2, num_tokens)](
            qr,
            qr_out,
            kv,
            kv_out,
            q_weight,
            kv_weight,
            num_tokens,
            qr.stride(0),
            qr_out.stride(0),
            kv.stride(0),
            kv_out.stride(0),
            eps,
            Q_SIZE=qr.shape[1],
            KV_SIZE=kv.shape[1],
            Q_BLOCK_SIZE=q_block_size,
            KV_BLOCK_SIZE=kv_block_size,
            num_warps=1,
            num_stages=1,
        )
    return qr_out, kv_out


__all__ = ["fused_q_kv_rmsnorm"]
