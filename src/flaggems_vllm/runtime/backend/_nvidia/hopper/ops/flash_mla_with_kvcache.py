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

"""NVIDIA Hopper (SM90) flash_mla_with_kvcache dispatch entry."""

from typing import Optional, Tuple

import torch
import triton

from flaggems_vllm.ops.flash_mla_with_kvcache import (
    FlashMLASchedMeta,
    _dense_decode_dispatch,
    _sparse_decode_dispatch,
)
from flaggems_vllm.ops.flash_mla_with_kvcache import (
    flash_mla_with_kvcache as flash_mla_with_kvcache_generic,
)
from flaggems_vllm.ops.flash_mla_with_kvcache import prepare_call, validate_sparse_args
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_mla_with_kvcache_dense import (
    can_use_dense_hopper,
    dense_decode_hopper,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_mla_with_kvcache_model1 import (
    can_use_model1_hopper,
    sparse_decode_model1_hopper,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_mla_with_kvcache_v32 import (
    can_use_v32_hopper,
    sparse_decode_v32_hopper,
)

_IS_CUDA_TARGET: Optional[bool] = None


def _is_cuda_target() -> bool:
    global _IS_CUDA_TARGET
    if _IS_CUDA_TARGET is None:
        _IS_CUDA_TARGET = (
            triton.runtime.driver.active.get_current_target().backend == "cuda"
        )
    return _IS_CUDA_TARGET


_FP8_CACHE_DTYPES = (torch.uint8, torch.float8_e4m3fn, torch.int8)


def _try_hopper_fast_path(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    sched_meta: FlashMLASchedMeta,
    num_splits: None,
    softmax_scale: Optional[float],
    causal: bool,
    is_fp8_kvcache: bool,
    indices: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    extra_k_cache: Optional[torch.Tensor],
    extra_indices_in_kvcache: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    # Single-pass fast path when sched_meta is already initialized and inputs
    # match the Hopper sparse FP8 layout; any mismatch falls through to the
    # full prepare_call + validate_sparse_args contract checks.
    if (
        not sched_meta.have_initialized
        or causal
        or not is_fp8_kvcache
        or num_splits is not None
        or head_dim_v != 512
        or q.ndim != 4
        or k_cache.ndim != 4
        or indices.ndim != 3
        or not _is_cuda_target()
    ):
        return None
    cfg = sched_meta.config
    batch_size, seq_q, num_heads_q, head_dim_k = q.shape
    _, page_size, num_heads_k, token_bytes = k_cache.shape
    idx_b, idx_sq, topk = indices.shape
    ex_ps = extra_k_cache.shape[1] if extra_k_cache is not None else None
    ex_topk = (
        extra_indices_in_kvcache.shape[-1]
        if extra_indices_in_kvcache is not None
        else None
    )
    if (
        cfg is None
        or cfg.b != batch_size
        or cfg.s_q != seq_q
        or cfg.h_q != num_heads_q
        or cfg.head_dim_k != head_dim_k
        or cfg.page_block_size != page_size
        or cfg.h_k != num_heads_k
        or cfg.causal
        or not cfg.is_fp8_kvcache
        or cfg.topk != topk
        or cfg.extra_page_block_size != ex_ps
        or cfg.extra_topk != ex_topk
        or num_heads_k != 1
        or num_heads_q not in (64, 128)
        or batch_size <= 0
        or topk <= 0
        or (topk & 63) != 0
        or idx_b != batch_size
        or idx_sq != seq_q
        or q.dtype != torch.bfloat16
        or k_cache.dtype not in _FP8_CACHE_DTYPES
        or indices.dtype != torch.int32
        or indices.stride(-1) != 1
    ):
        return None
    if attn_sink is not None and (
        attn_sink.shape != (num_heads_q,)
        or attn_sink.dtype != torch.float32
        or not attn_sink.is_contiguous()
    ):
        return None
    if out is not None and (
        out.shape != (batch_size, seq_q, num_heads_q, 512)
        or out.dtype != torch.bfloat16
        or out.device != q.device
        or not out.is_contiguous()
    ):
        return None

    k_s0, k_s1, _, k_s3 = k_cache.stride()
    if (
        k_s3 != 1
        or (k_s0 & 15) != 0
        or k_s0 >= (1 << 31)
        or (k_cache.data_ptr() & 15) != 0
    ):
        return None
    sm_scale = head_dim_k ** (-0.5) if softmax_scale is None else softmax_scale

    if (
        head_dim_k == 576
        and token_bytes == 656
        and k_s1 == 656
        and topk_length is None
        and extra_k_cache is None
        and extra_indices_in_kvcache is None
        and extra_topk_length is None
    ):
        out_t = (
            torch.empty(
                (batch_size, seq_q, num_heads_q, 512),
                dtype=torch.bfloat16,
                device=q.device,
            )
            if out is None
            else out
        )
        lse_t = torch.empty(
            (batch_size, num_heads_q, seq_q), dtype=torch.float32, device=q.device
        )
        return sparse_decode_v32_hopper(
            q,
            k_cache,
            indices,
            out=out_t,
            lse=lse_t,
            attn_sink=attn_sink,
            sm_scale=sm_scale,
        )

    if head_dim_k != 512 or token_bytes != 584 or k_s1 != 584:
        return None
    if topk_length is not None and (
        topk_length.shape != (batch_size,)
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
    ):
        return None
    if extra_k_cache is None:
        if extra_indices_in_kvcache is not None or extra_topk_length is not None:
            return None
    else:
        if (
            extra_indices_in_kvcache is None
            or extra_k_cache.ndim != 4
            or extra_k_cache.shape[2] != 1
            or extra_k_cache.shape[3] != 584
            or extra_k_cache.dtype not in _FP8_CACHE_DTYPES
            or extra_indices_in_kvcache.ndim != 3
            or extra_indices_in_kvcache.shape[:2] != (batch_size, seq_q)
            or extra_indices_in_kvcache.dtype != torch.int32
            or extra_indices_in_kvcache.stride(-1) != 1
            or (ex_topk & 63) != 0
        ):
            return None
        ek_s0, ek_s1, _, ek_s3 = extra_k_cache.stride()
        if (
            ek_s1 != 584
            or ek_s3 != 1
            or (ek_s0 & 15) != 0
            or ek_s0 >= (1 << 31)
            or (extra_k_cache.data_ptr() & 15) != 0
        ):
            return None
        if extra_topk_length is not None and (
            extra_topk_length.shape != (batch_size,)
            or extra_topk_length.dtype != torch.int32
            or not extra_topk_length.is_contiguous()
        ):
            return None

    out_t = (
        torch.empty(
            (batch_size, seq_q, num_heads_q, 512), dtype=torch.bfloat16, device=q.device
        )
        if out is None
        else out
    )
    lse_t = torch.empty(
        (batch_size, num_heads_q, seq_q), dtype=torch.float32, device=q.device
    )
    return sparse_decode_model1_hopper(
        q,
        k_cache,
        indices,
        attn_sink=attn_sink,
        topk_length=topk_length,
        extra_kv=extra_k_cache,
        extra_indices=extra_indices_in_kvcache,
        extra_topk_length=extra_topk_length,
        out=out_t,
        lse=lse_t,
        sm_scale=sm_scale,
        sched_meta=sched_meta,
    )


def _try_hopper_dense_fast_path(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    head_dim_v: int,
    sched_meta: FlashMLASchedMeta,
    num_splits: None,
    softmax_scale: Optional[float],
    causal: bool,
    is_fp8_kvcache: bool,
    attn_sink: Optional[torch.Tensor],
    extra_k_cache: Optional[torch.Tensor],
    extra_indices_in_kvcache: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if (
        not sched_meta.have_initialized
        or is_fp8_kvcache
        or num_splits is not None
        or head_dim_v != 512
        or block_table is None
        or cache_seqlens is None
        or attn_sink is not None
        or extra_k_cache is not None
        or extra_indices_in_kvcache is not None
        or topk_length is not None
        or extra_topk_length is not None
        or q.ndim != 4
        or k_cache.ndim != 4
        or block_table.ndim != 2
        or cache_seqlens.ndim != 1
        or not _is_cuda_target()
    ):
        return None
    cfg = sched_meta.config
    batch_size, seq_q, num_heads_q, head_dim_k = q.shape
    _, page_size, num_heads_k, kv_dim = k_cache.shape
    if (
        cfg is None
        or cfg.b != batch_size
        or cfg.s_q != seq_q
        or cfg.h_q != num_heads_q
        or cfg.head_dim_k != head_dim_k
        or cfg.page_block_size != page_size
        or cfg.h_k != num_heads_k
        or cfg.causal != causal
        or cfg.is_fp8_kvcache
        or cfg.topk is not None
        or cfg.extra_page_block_size is not None
        or cfg.extra_topk is not None
        or seq_q != 1
        or num_heads_k != 1
        or head_dim_k != 576
        or kv_dim != 576
        or page_size != 64
        or num_heads_q % 64 != 0
        or batch_size <= 0
        or q.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or block_table.dtype != torch.int32
        or cache_seqlens.dtype != torch.int32
        or block_table.shape[0] != batch_size
        or cache_seqlens.shape[0] != batch_size
        or block_table.stride(-1) != 1
        or not cache_seqlens.is_contiguous()
    ):
        return None
    if out is not None and (
        out.shape != (batch_size, 1, num_heads_q, 512)
        or out.dtype != torch.bfloat16
        or out.device != q.device
        or not out.is_contiguous()
    ):
        return None
    k_s0, k_s1, _, k_s3 = k_cache.stride()
    if (
        k_s3 != 1
        or (k_s1 * 2) % 16 != 0
        or (k_s1 * 2) >= (1 << 26)
        or (k_s0 * 2) % 16 != 0
        or (k_cache.data_ptr() & 15) != 0
    ):
        return None
    out_t = (
        torch.empty(
            (batch_size, 1, num_heads_q, 512), dtype=torch.bfloat16, device=q.device
        )
        if out is None
        else out
    )
    lse_t = torch.empty(
        (batch_size, num_heads_q, 1), dtype=torch.float32, device=q.device
    )
    sm_scale = head_dim_k ** (-0.5) if softmax_scale is None else softmax_scale
    return dense_decode_hopper(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        out=out_t,
        lse=lse_t,
        sm_scale=sm_scale,
        sched_meta=sched_meta,
    )


def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    head_dim_v: int,
    tile_scheduler_metadata: FlashMLASchedMeta,
    num_splits: None = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    scale_fmt: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hopper (SM90) flash_mla_with_kvcache entry point."""
    if not q.is_cuda:
        return flash_mla_with_kvcache_generic(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            head_dim_v,
            tile_scheduler_metadata,
            num_splits,
            softmax_scale,
            causal,
            is_fp8_kvcache,
            indices,
            attn_sink,
            extra_k_cache,
            extra_indices_in_kvcache,
            topk_length,
            extra_topk_length,
            out,
            scale_fmt,
        )

    sched_meta = tile_scheduler_metadata
    if indices is None:
        dense_fast = _try_hopper_dense_fast_path(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            head_dim_v,
            sched_meta,
            num_splits,
            softmax_scale,
            causal,
            is_fp8_kvcache,
            attn_sink,
            extra_k_cache,
            extra_indices_in_kvcache,
            topk_length,
            extra_topk_length,
            out,
        )
        if dense_fast is not None:
            return dense_fast
        out, lse, softmax_scale, _ = prepare_call(
            q,
            k_cache,
            head_dim_v,
            sched_meta,
            num_splits,
            softmax_scale,
            causal,
            is_fp8_kvcache,
            indices,
            extra_k_cache,
            extra_indices_in_kvcache,
            out,
        )
        assert (
            attn_sink is None
            and extra_k_cache is None
            and extra_indices_in_kvcache is None
            and topk_length is None
            and extra_topk_length is None
        ), (
            "indices, attn_sink, extra_k_cache, extra_indices_in_kvcache, "
            "topk_length and extra_topk_length must be None when dense "
            "attention is used."
        )
        assert block_table is not None and cache_seqlens is not None, (
            "block_table and cache_seqlens must be provided when dense attention "
            "is used."
        )
        batch_size, seq_q, num_heads_q, head_dim_k = q.shape
        num_heads_k = k_cache.shape[2]
        assert num_heads_k == 1, "Only num_heads_k == 1 is supported for dense MLA"
        if seq_q > 1 and causal:
            raise NotImplementedError(
                "causal dense attention with seq_q > 1 is not implemented"
            )
        if (
            not is_fp8_kvcache
            and head_dim_v == 512
            and _is_cuda_target()
            and can_use_dense_hopper(q, k_cache, block_table, cache_seqlens, out, lse)
        ):
            return dense_decode_hopper(
                q,
                k_cache,
                block_table,
                cache_seqlens,
                out=out,
                lse=lse,
                sm_scale=softmax_scale,
                sched_meta=sched_meta,
            )
        _dense_decode_dispatch(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            out,
            lse,
            batch_size,
            seq_q,
            num_heads_q,
            head_dim_k,
            head_dim_v,
            k_cache.shape[1],
            softmax_scale,
            causal,
        )
        return out, lse
    fast = _try_hopper_fast_path(
        q,
        k_cache,
        head_dim_v,
        sched_meta,
        num_splits,
        softmax_scale,
        causal,
        is_fp8_kvcache,
        indices,
        attn_sink,
        extra_k_cache,
        extra_indices_in_kvcache,
        topk_length,
        extra_topk_length,
        out,
    )
    if fast is not None:
        return fast

    out, lse, softmax_scale, topk = prepare_call(
        q,
        k_cache,
        head_dim_v,
        sched_meta,
        num_splits,
        softmax_scale,
        causal,
        is_fp8_kvcache,
        indices,
        extra_k_cache,
        extra_indices_in_kvcache,
        out,
    )
    validate_sparse_args(
        q,
        k_cache,
        indices,
        attn_sink,
        topk_length,
        extra_k_cache,
        extra_indices_in_kvcache,
        extra_topk_length,
        head_dim_v,
        topk,
        causal,
        is_fp8_kvcache,
    )

    batch_size, seq_q, num_heads_q, head_dim_k = q.shape
    if (
        head_dim_k == 512
        and _is_cuda_target()
        and can_use_model1_hopper(
            q,
            k_cache,
            indices,
            out,
            lse,
            extra_k_cache,
            extra_indices_in_kvcache,
            attn_sink,
        )
    ):
        return sparse_decode_model1_hopper(
            q,
            k_cache,
            indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_kv=extra_k_cache,
            extra_indices=extra_indices_in_kvcache,
            extra_topk_length=extra_topk_length,
            out=out,
            lse=lse,
            sm_scale=softmax_scale,
            sched_meta=sched_meta,
        )

    if (
        head_dim_k == 576
        and is_fp8_kvcache
        and _is_cuda_target()
        and can_use_v32_hopper(q, k_cache, indices, out, lse, attn_sink)
    ):
        return sparse_decode_v32_hopper(
            q,
            k_cache,
            indices,
            out=out,
            lse=lse,
            attn_sink=attn_sink,
            sm_scale=softmax_scale,
        )

    _sparse_decode_dispatch(
        q,
        k_cache,
        indices,
        out,
        lse,
        attn_sink,
        topk_length,
        extra_k_cache,
        extra_indices_in_kvcache,
        extra_topk_length,
        batch_size,
        seq_q,
        num_heads_q,
        head_dim_k,
        head_dim_v,
        topk,
        k_cache.shape[1],
        softmax_scale,
        is_fp8_kvcache,
        sched_meta,
    )
    return out, lse
