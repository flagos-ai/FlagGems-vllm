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

import math

import torch
import triton

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.common import (
    fill_tensor,
    tn_compile_scenario,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.direct import (
    flash_varlen_int8_fwd_kernel,
    launch_direct,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.ragged import (
    launch_compact_worklist,
    launch_d256_tn_compact_worklist,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.scheduling import (
    D256_TN_BLOCK_M,
    D256_TN_BLOCK_N,
    MetaXAttentionPlan,
    MetaXAttentionScheduler,
    MetaXKernelFamily,
    MetaXTaskMapper,
    validate_metax_attention_plan,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.splitkv import (
    launch_d256_tn_splitkv,
    launch_page16_decode,
    launch_page32_gqa8_decode,
    launch_splitkv,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.tn_direct import (
    launch_d256_tn_direct,
    launch_d256_tn_direct_fast,
)

D256_TN_SPLITKV_MIN_K = 32768


D256_TN_SPLITKV_MAX_Q = 132


D256_TN_SPLITKV_MAX_TOTAL_Q = 139


def launch_metax_attention(
    plan: MetaXAttentionPlan,
    params,
    *,
    max_seqlen_q,
    max_seqlen_k,
    batch_size,
    num_heads,
    num_heads_k,
    total_q,
    head_size,
    is_paged,
    _skip_selection_desc=None,
    packed_short_decode=False,
):
    """Validate a plan and dispatch through the selected family adapter."""
    validate_metax_attention_plan(plan)
    if total_q == 0:
        return None
    if plan.family is MetaXKernelFamily.PAGE16_DECODE:
        return launch_page16_decode(params, batch_size=batch_size)
    if plan.family is MetaXKernelFamily.SPLIT_KV:
        packed_decode = (
            params.seqlenq_ngroups_swapped
            and max_seqlen_q in (4, 8)
            and params.h_hk_ratio == 1
            and num_heads == num_heads_k == 1
        )
        page16_short_q = (
            params.block_size == 16
            and num_heads == 4
            and num_heads_k == 1
            and params.h_hk_ratio == 4
            and params.is_cu_seqlens_q
            and params.is_seqused_k
            and 4 < max_seqlen_q <= 132
            and batch_size <= 64
            and total_q <= max_seqlen_q + batch_size - 1
        )
        use_d256_tn_splitkv = (
            is_paged
            and params.q_ptr.dtype in (torch.bfloat16, torch.float16)
            and (head_size == 256)
            and (
                params.block_size == 32
                or (params.block_size == 16 and packed_decode and max_seqlen_q == 4)
                or page16_short_q
            )
            and (params.h_hk_ratio == 8 or packed_decode or page16_short_q)
            and (1 < max_seqlen_q <= D256_TN_SPLITKV_MAX_Q)
            and (
                page16_short_q
                or total_q <= D256_TN_SPLITKV_MAX_TOTAL_Q
                or (
                    packed_decode
                    and batch_size <= (512 if params.block_size == 16 else 64)
                    and total_q == batch_size * max_seqlen_q
                )
                or (
                    not packed_decode
                    and num_heads == 8
                    and num_heads_k == 1
                    and batch_size <= 64
                    and total_q <= max_seqlen_q + batch_size - 1
                    # Extend sparse short mixed batches without widening the
                    # unqualified >4 GiB specialization. Existing routes keep
                    # their original address handling.
                    and "noaddropt"
                    not in tn_compile_scenario(
                        params.q_ptr,
                        params.k_ptr,
                        params.v_ptr,
                        params.o_ptr,
                        params.softmax_lse_ptr,
                        params.page_table_ptr,
                        params.cu_seqlens_q_ptr,
                        params.cu_seqlens_k_ptr,
                        params.seqused_k_ptr,
                    )
                )
            )
            and (max_seqlen_k >= D256_TN_SPLITKV_MIN_K)
            and (params.is_causal or packed_decode)
            and (not params.is_local)
            and (not params.is_dropout)
            and (not params.is_alibi)
            and (not params.is_softcap)
        )
        if use_d256_tn_splitkv:
            return launch_d256_tn_splitkv(
                params,
                max_seqlen_q=max_seqlen_q,
                batch_size=batch_size,
                num_heads=num_heads,
                total_q=total_q,
                num_splits=plan.max_splits,
                block_m=plan.split_kv_block_m if packed_decode else 32,
                block_n=plan.split_kv_block_n if packed_decode else 128,
                _skip_selection_desc=_skip_selection_desc,
            )
        return launch_splitkv(
            params,
            max_seqlen_q=max_seqlen_q,
            batch_size=batch_size,
            num_heads=num_heads,
            total_q=total_q,
            head_size=head_size,
            num_splits=plan.max_splits,
            block_m=plan.split_kv_block_m,
            block_n=plan.split_kv_block_n,
            q_tiles=plan.split_kv_q_tiles,
            packed_short_decode=packed_short_decode,
        )
    if plan.family is MetaXKernelFamily.LEGACY:
        return launch_direct(
            params,
            max_seqlen_q=max_seqlen_q,
            batch_size=batch_size,
            num_heads=num_heads,
            total_q=total_q,
            head_size=head_size,
            is_paged=is_paged,
            grid_order=plan.grid_order,
        )
    if plan.family is MetaXKernelFamily.D256_TN_DIRECT:
        from flaggems_vllm.runtime.backend._metax.ops.flash_attention.ragged import (
            maybe_repack,
        )

        bf16 = params.q_ptr.dtype == torch.bfloat16
        min_page32_q = 1024 if bf16 else 2048
        max_page16_k = 8192 if bf16 else 2048
        dense_page32 = (
            params.block_size == 32
            and (num_heads, num_heads_k) == (16, 2)
            and min_page32_q <= max_seqlen_q <= max_seqlen_k <= 8192
        )
        short_page16 = (
            params.block_size == 16
            and (num_heads, num_heads_k) == (4, 1)
            and 1024 <= max_seqlen_q <= max_seqlen_k <= max_page16_k
        )
        short_single = (
            batch_size == 1
            and total_q == max_seqlen_q
            and 1024 <= max_seqlen_q <= max_seqlen_k <= 2048
            and (
                (params.block_size, num_heads, num_heads_k) in ((32, 16, 2), (16, 4, 1))
            )
        )
        if (
            plan.allow_split_kv
            and params.is_seqused_k
            and math.isfinite(params.scale_softmax)
            and params.scale_softmax > 0
            and (
                short_single
                or (
                    batch_size > 1
                    and (
                        total_q >= 8192
                        or (
                            bf16
                            and dense_page32
                            and max_seqlen_k <= 2048
                            and total_q >= 4096
                        )
                    )
                    and (dense_page32 or short_page16)
                )
            )
        ):
            from flaggems_vllm.runtime.backend._metax.ops.flash_attention.single_prefill import (
                launch_staged_worklist,
            )

            staged = launch_staged_worklist(
                params,
                block_m=32 if short_single and short_page16 else 64,
                pack_group=4 if short_single else None,
            )
            if staged is not None:
                return staged
        if max_seqlen_k < 32768 or batch_size == 1:
            params = maybe_repack(
                params,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                batch_size=batch_size,
                total_q=total_q,
            )
        if plan.task_mapper is MetaXTaskMapper.COMPACT_WORKLIST:
            return launch_d256_tn_compact_worklist(
                params,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                batch_size=batch_size,
                num_heads=num_heads,
                total_q=total_q,
                grid_order=plan.grid_order,
                task_upper=plan.worklist_task_upper,
                block_m=plan.worklist_block_m,
                block_n=D256_TN_BLOCK_N,
                allow_split_kv=plan.allow_split_kv,
            )
        fast_causal_aligned = (
            batch_size == 1
            and total_q == max_seqlen_q
            and (max_seqlen_k >= max_seqlen_q)
            and ((max_seqlen_k - max_seqlen_q) % D256_TN_BLOCK_M == 0)
        )
        if fast_causal_aligned:
            return launch_d256_tn_direct_fast(
                params,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                batch_size=batch_size,
                num_heads=num_heads,
                total_q=total_q,
                block_m=D256_TN_BLOCK_M,
                block_n=D256_TN_BLOCK_N,
                grid_order=plan.grid_order,
            )
        return launch_d256_tn_direct(
            params,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            batch_size=batch_size,
            num_heads=num_heads,
            total_q=total_q,
            block_m=D256_TN_BLOCK_M,
            block_n=D256_TN_BLOCK_N,
            grid_order=plan.grid_order,
            allow_split_kv=plan.allow_split_kv,
        )
    if plan.family is MetaXKernelFamily.COMPACT_WORKLIST:
        return launch_compact_worklist(
            params,
            max_seqlen_q=max_seqlen_q,
            batch_size=batch_size,
            num_heads=num_heads,
            total_q=total_q,
            head_size=head_size,
            is_paged=is_paged,
            grid_order=plan.grid_order,
            task_upper=plan.worklist_task_upper,
            block_m=plan.worklist_block_m,
        )
    raise RuntimeError(f"unsupported MetaX attention family: {plan.family.value}")


def launch_attention(
    params, *, num_splits=0, _skip_single_prefill=False, _skip_selection_desc=None
):
    """Plan and launch C550 attention after common API input preparation."""
    from flaggems_vllm.runtime.backend._metax.ops.flash_attention.contiguous_splitkv import (
        can_use_contiguous_splitkv,
        launch_contiguous_splitkv,
    )
    from flaggems_vllm.runtime.backend._metax.ops.flash_attention.single_prefill import (
        can_use_tp2_single_prefill,
        launch_tp2_single_prefill,
    )

    if not _skip_single_prefill and can_use_contiguous_splitkv(params, num_splits):
        return launch_contiguous_splitkv(params, fallback=launch_attention)
    if not _skip_single_prefill and can_use_tp2_single_prefill(params, num_splits):
        return launch_tp2_single_prefill(
            params, num_splits=num_splits, fallback=launch_attention
        )
    packed_short_decode = (
        num_splits == 0
        and params.is_paged
        and params.seqlenq_ngroups_swapped
        and params.is_seqused_k
        and params.d == 256
        and params.block_size == 32
        and params.h == params.hk == 2
        and not params.is_cu_seqlens_q
        and params.seqlen_q == 8
        and params.total_q == params.b * 8
        and (params.b >= 48 or (params.b >= 32 and params.seqlen_k >= 32768))
        and params.q_ptr.dtype == torch.bfloat16
        and not (
            params.is_causal
            or params.is_local
            or params.is_dropout
            or params.is_alibi
            or params.is_softcap
        )
        and params.k_ptr.stride(0) == params.v_ptr.stride(0)
        and params.k_ptr.stride(1) == params.v_ptr.stride(1)
        and params.k_ptr.stride(2) == params.v_ptr.stride(2)
    )
    plan = MetaXAttentionScheduler.build(
        is_bfloat16=params.q_ptr.dtype is torch.bfloat16,
        is_float16=params.q_ptr.dtype is torch.float16,
        is_paged=params.is_paged,
        block_size=params.block_size,
        is_cu_seqlens_q=params.is_cu_seqlens_q,
        is_seqused_k=params.is_seqused_k,
        max_seqlen_q=params.seqlen_q,
        max_seqlen_k=params.seqlen_k,
        total_q=params.total_q,
        batch_size=params.b,
        num_heads=params.h,
        num_heads_k=params.hk,
        head_size=params.d,
        is_causal=params.is_causal,
        is_local=params.is_local,
        is_dropout=params.is_dropout,
        is_alibi=params.is_alibi,
        is_softcap=params.is_softcap,
        seqlenq_ngroups_swapped=params.seqlenq_ngroups_swapped,
        num_splits=num_splits,
    )
    if (
        num_splits == 0
        and not _skip_single_prefill
        and plan.family is MetaXKernelFamily.SPLIT_KV
        and params.q_ptr.dtype == torch.bfloat16
        and (params.block_size, params.h, params.hk) in ((32, 16, 2), (16, 4, 1))
        and 4 < params.seqlen_q <= 132
        and params.seqlen_k >= D256_TN_SPLITKV_MIN_K
        and 2 <= params.b <= 8
        and params.seqlen_q < params.total_q <= params.seqlen_q + params.b - 1
        and params.is_cu_seqlens_q
        and params.is_seqused_k
        and params.is_causal
        and not (
            params.is_local or params.is_dropout or params.is_alibi or params.is_softcap
        )
    ):
        from flaggems_vllm.runtime.backend._metax.ops.flash_attention.splitkv import (
            launch_d256_tn_compact_splitkv,
        )

        return launch_d256_tn_compact_splitkv(
            params,
            max_seqlen_q=params.seqlen_q,
            batch_size=params.b,
            num_heads=params.h,
            total_q=params.total_q,
            num_splits=8,
        )
    if packed_short_decode and plan.family is not MetaXKernelFamily.SPLIT_KV:
        return launch_page32_gqa8_decode(params)
    return launch_metax_attention(
        plan,
        params,
        max_seqlen_q=params.seqlen_q,
        max_seqlen_k=params.seqlen_k,
        batch_size=params.b,
        num_heads=params.h,
        num_heads_k=params.hk,
        total_q=params.total_q,
        head_size=params.d,
        is_paged=params.is_paged,
        _skip_selection_desc=_skip_selection_desc,
        packed_short_decode=packed_short_decode,
    )


def normalize_int8_descale(descale, batch_size, num_heads, nblocks, device, name):
    if descale is None:
        raise ValueError(f"{name} is required for W8A8-INT8 attention")
    if descale.device != device:
        raise ValueError(f"{name} must be on the same device as q")
    if descale.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if descale.ndim == 0:
        descale = descale.reshape(1, 1, 1).expand(batch_size, num_heads, nblocks)
    elif descale.ndim == 1:
        if descale.numel() == 1:
            descale = descale.reshape(1, 1, 1).expand(batch_size, num_heads, nblocks)
        else:
            if descale.numel() != num_heads:
                raise ValueError(f"{name} 1D scale must have H elements")
            descale = descale.reshape(1, num_heads, 1).expand(
                batch_size, num_heads, nblocks
            )
    elif descale.ndim == 2:
        if descale.shape != (batch_size, num_heads):
            raise ValueError(f"{name} 2D scale must be [B, H]")
        descale = descale[:, :, None].expand(batch_size, num_heads, nblocks)
    else:
        if descale.ndim != 3 or descale.shape != (
            batch_size,
            num_heads,
            nblocks,
        ):
            raise ValueError(f"{name} must be [B, H, nblocks]")
    return descale


def flash_attn_varlen_func_w8a8_int8(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    cu_seqlens_k=None,  # only used for non-paged prefill
    seqused_k=None,
    q_v=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=None,
    softcap=0.0,  # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    return_softmax_lse=False,
    out=None,
    # Compatibility arguments from the shared FlashAttention API.
    scheduler_metadata=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    s_aux=None,
    num_splits: int = 0,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    cp_tot_seqused_k=None,
    fa_version: int = 2,
):
    """MetaX INT8 attention with FP32 softmax, for inference only.

    Paged KV and GQA use FP16 PV and support head dimensions 64, 128 and 256.
    num_splits is an upper bound (0 selects the existing automatic policy, 1
    disables splitting). Split workspaces are bounded to 256 MiB. Optional
    scheduler_metadata is a foreign scheduling hint: MetaX rebuilds its schedule
    from the sequence metadata and does not consume or mutate this tensor.
    Descales index logical 128-token blocks, independently of physical cache pages. The
    output defaults to BF16 or uses a supplied FP16/BF16 buffer. Forward
    inference only; unsupported training and scheduling modes raise errors.
    """
    if dropout_p != 0.0:
        raise NotImplementedError("dropout is not supported by this inference path")
    if return_attn_probs:
        raise NotImplementedError("return_attn_probs is not supported")
    if q_v is not None:
        raise NotImplementedError("q_v is not supported")
    if s_aux is not None:
        raise NotImplementedError("s_aux is not supported")
    if scheduler_metadata is not None and (
        scheduler_metadata.device != q.device
        or scheduler_metadata.dtype != torch.int32
        or scheduler_metadata.ndim != 1
        or not scheduler_metadata.is_contiguous()
    ):
        raise ValueError(
            "scheduler_metadata must be a contiguous int32 vector on q.device"
        )
    if cp_world_size != 1 or cp_rank != 0 or cp_tot_seqused_k is not None:
        raise NotImplementedError("context parallel attention is not supported")
    if runtime.device.vendor_name != "metax":
        raise NotImplementedError(
            "This W8A8 INT8 attention implementation only supports MetaX"
        )
    if fa_version != 2:
        raise NotImplementedError("Only FA2 is implemented.")
    if isinstance(num_splits, bool) or not isinstance(num_splits, int):
        raise TypeError("num_splits must be an integer in [0, 32]")
    if not 0 <= num_splits <= 32:
        raise ValueError("num_splits must be in [0, 32]")
    assert (
        cu_seqlens_k is not None or seqused_k is not None
    ), "cu_seqlens_k or seqused_k must be provided"
    assert (
        cu_seqlens_k is None or seqused_k is None
    ), "cu_seqlens_k and seqused_k cannot be provided at the same time"
    assert (
        block_table is None or seqused_k is not None
    ), "seqused_k must be provided if block_table is provided"
    if seqused_k is not None and block_table is None:
        raise NotImplementedError("seqused_k without a paged KV cache is not supported")

    if not isinstance(max_seqlen_q, int) or not isinstance(max_seqlen_k, int):
        raise TypeError("max_seqlen_q and max_seqlen_k must be Python integers")
    if max_seqlen_q < 0 or max_seqlen_k < 0:
        raise ValueError("max_seqlen_q and max_seqlen_k must be nonnegative")
    if q.ndim != 3:
        raise ValueError("q must have shape [total_q, heads, head_dim]")
    if max_seqlen_q == 0 and q.shape[0] != 0:
        raise ValueError("max_seqlen_q must be positive when q is nonempty")
    expected_kv_ndim = 4 if block_table is not None else 3
    if k.ndim != expected_kv_ndim or v.ndim != expected_kv_ndim:
        raise ValueError("k and v rank does not match the selected cache layout")
    if q.dtype != torch.int8 or k.dtype != torch.int8 or v.dtype != torch.int8:
        raise TypeError("q, k, and v must have dtype torch.int8 for W8A8-INT8")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise NotImplementedError("q, k, and v must be contiguous in head_dim")
    if k.shape != v.shape:
        raise ValueError("k and v must have identical shapes")
    head_size = q.shape[-1]
    if not 8 <= head_size <= 256 or head_size % 8 != 0:
        raise NotImplementedError("head_dim must be a multiple of 8 between 8 and 256")
    if k.shape[-1] != head_size:
        raise ValueError("q, k, and v must have the same head_dim")
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_q.device != q.device:
        raise ValueError("cu_seqlens_q must be an int32 tensor on q.device")
    if cu_seqlens_k is not None and (
        cu_seqlens_k.dtype != torch.int32 or cu_seqlens_k.device != q.device
    ):
        raise ValueError("cu_seqlens_k must be an int32 tensor on q.device")
    if seqused_k is not None and (
        seqused_k.dtype != torch.int32 or seqused_k.device != q.device
    ):
        raise ValueError("seqused_k must be an int32 tensor on q.device")
    if block_table is not None and (
        block_table.dtype != torch.int32 or block_table.device != q.device
    ):
        raise ValueError("block_table must be an int32 tensor on q.device")
    if out is not None:
        if out.shape != q.shape or out.device != q.device:
            raise ValueError("out must match q shape and device")
        if out.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError("out must have dtype torch.float16 or torch.bfloat16")
        if out.stride(-1) != 1:
            raise NotImplementedError("out must be contiguous in head_dim")
        if out.numel() and out.data_ptr() in (
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
        ):
            raise ValueError("out must not alias q, k, or v")

    num_heads_k = k.shape[2] if block_table is not None else k.shape[1]
    if num_heads_k <= 0 or q.shape[1] <= 0 or q.shape[1] % num_heads_k != 0:
        raise ValueError("The number of KV heads must divide the number of query heads")
    if q.shape[1] != num_heads_k and head_size not in (64, 128, 256):
        raise NotImplementedError("GQA supports head dimensions 64, 128 and 256")

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])
    if window_size is None:
        real_window_size = (-1, -1)
    else:
        assert len(window_size) == 2
        real_window_size = (window_size[0], window_size[1])

    batch_size = cu_seqlens_q.numel() - 1
    assert batch_size > 0, "batch_size must be positive"
    if cu_seqlens_q.ndim != 1 or not cu_seqlens_q.is_contiguous():
        raise ValueError("cu_seqlens_q must be a contiguous 1D tensor")
    if cu_seqlens_k is not None and (
        cu_seqlens_k.ndim != 1
        or cu_seqlens_k.numel() != batch_size + 1
        or not cu_seqlens_k.is_contiguous()
    ):
        raise ValueError("cu_seqlens_k must be contiguous with shape [batch + 1]")
    if seqused_k is not None and (
        seqused_k.ndim != 1
        or seqused_k.numel() != batch_size
        or not seqused_k.is_contiguous()
    ):
        raise ValueError("seqused_k must be contiguous with shape [batch]")
    if block_table is not None and (
        block_table.ndim != 2
        or block_table.shape[0] != batch_size
        or block_table.stride(-1) != 1
    ):
        raise ValueError(
            "block_table must be contiguous in its last dimension with shape [batch, pages]"
        )
    if alibi_slopes is not None and (
        alibi_slopes.device != q.device
        or alibi_slopes.dtype != torch.float32
        or alibi_slopes.stride(-1) != 1
        or alibi_slopes.shape not in ((q.shape[1],), (batch_size, q.shape[1]))
    ):
        raise ValueError(
            "alibi_slopes must be FP32 [heads] or [batch, heads] on q.device"
        )
    if q.shape[0] == 0 or max_seqlen_k == 0:
        if out is None:
            out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
        lse = (
            torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
            if return_softmax_lse
            else None
        )
        if q.shape[0] != 0:
            fill_tensor(out, 0.0)
            if return_softmax_lse:
                fill_tensor(lse, float("inf"))
        return (out, lse) if return_softmax_lse else out
    from flaggems_vllm.runtime.backend._thead.ops.attention import (
        PACK_TILE,
        _flash_int8_merge_splits,
        _flash_int8_pack_kv,
    )

    normalized_descales = []
    for descale, heads, max_length, name in (
        (q_descale, q.shape[1], max_seqlen_q, "q_descale"),
        (k_descale, num_heads_k, max_seqlen_k, "k_descale"),
        (v_descale, num_heads_k, max_seqlen_k, "v_descale"),
    ):
        # Padded maximum lengths need not allocate unused logical scale blocks.
        blocks = (
            descale.shape[2]
            if descale is not None and descale.ndim == 3
            else triton.cdiv(max_length, 128)
        )
        normalized_descales.append(
            normalize_int8_descale(descale, batch_size, heads, blocks, q.device, name)
        )
    q_descale, k_descale, v_descale = normalized_descales
    batch = cu_seqlens_q.numel() - 1
    total, heads, dim = q.shape
    kv_heads = k.shape[-2]
    group = heads // kv_heads
    paged = block_table is not None
    page_size = k.shape[1] if paged else 0
    # Amortize D256 packing over long queries and bound the INT8 K + FP16 V
    # scratch allocation, even when max_seqlen_k is a padded upper bound.
    pack_d256 = (
        dim == 256
        and batch <= 64
        and (batch <= 16 or batch * max_seqlen_q <= 32 * total)
        and max_seqlen_q >= 1024
        and max_seqlen_k >= 2048
        and batch * max_seqlen_k * kv_heads * dim * 3 <= 512 * 1024 * 1024
    )
    # Bound packing by the physical cache size, including shared-page layouts.
    logical_kv = (
        paged
        and (dim in (64, 128) or pack_d256)
        and max_seqlen_q >= 128
        and max_seqlen_k > 0
        and k.shape[0] > 0
        and batch * max_seqlen_k <= k.shape[0] * page_size
    )
    left, right = real_window_size
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    lse = (
        torch.empty((heads, total), dtype=torch.float32, device=q.device)
        if return_softmax_lse
        else None
    )
    # Folding short queries reuses each KV tile across its grouped query heads.
    fold = max_seqlen_q <= 16 and 1 < group <= 16 and group & (group - 1) == 0
    block_m = 32 if fold and max_seqlen_q > 4 else 16
    if max_seqlen_q >= 128:
        block_m = 64
    block_n = 128 if max_seqlen_k >= 512 else 64
    num_warps = 4
    if dim > 128:
        block_m, block_n = 16, 64
        if dim == 256 and paged and max_seqlen_q >= 128 and max_seqlen_k >= 2048:
            # C550 long-query D256 benefits from reusing KV across 32 rows.
            # Keep four warps: the D128 two-warp schedule spills excessively.
            # Short KV contexts retain BM16 to avoid small-workload regressions.
            block_m = 32
    if dim == 128 and logical_kv:
        block_m, block_n, num_warps = 32, 64, 2
    if dim == 256 and logical_kv:
        # Packing makes a wider query tile profitable on C550. Two stages
        # overlap loads while reusing each KV tile across 64 query rows.
        block_m = 64
    query_tile = block_m // group if fold else block_m
    grid_heads = kv_heads if fold else heads
    parallel_heads = batch * grid_heads
    if left < 0 and right < 0 and max_seqlen_q <= 4 and max_seqlen_k >= 512:
        splits = 4 if parallel_heads <= 128 else 2
    elif left < 0 and right < 0 and 4 < max_seqlen_q <= 16 and max_seqlen_k >= 2048:
        splits = 2
    else:
        splits = 1
    if dim not in (64, 128):
        splits = 1
    # Keep the existing schedule for explicit splits, local attention and
    # per-block KV scales. The D128 schedule below assumes four Q heads per KV.
    d128_gqa = (
        dim == 128
        and paged
        and page_size == 16
        and group == 4
        and causal
        and left < 0
        and right < 0
        and softcap <= 0
        and alibi_slopes is None
        and not num_splits
        and not return_softmax_lse
        and k_descale.stride(2) == v_descale.stride(2) == 0
    )
    async_decode = False
    if d128_gqa and fold and max_seqlen_k >= 1024 and 64 <= parallel_heads <= 512:
        # A single C550 wave covers four positions x four grouped heads.
        # Increase KV parallelism for small decode batches.
        if max_seqlen_q <= 4:
            async_decode = True
            block_n, num_warps = 32, 1
            if max_seqlen_q == 1:
                splits = min(16, max(4, 2048 // parallel_heads))
            else:
                splits = 8 if max_seqlen_k >= 2048 else 4
        elif max_seqlen_q <= 8 and max_seqlen_k >= 4096 and parallel_heads <= 128:
            async_decode = True
            block_n, num_warps, splits = 64, 2, 4
    if num_splits:
        if num_splits > 1 and dim not in (64, 128, 256):
            raise NotImplementedError(
                "Split-KV supports head dimensions 64, 128 and 256"
            )
        bytes_per_split = total * heads * (dim + 2) * 4
        workspace_cap = max(1, (256 * 1024 * 1024) // max(bytes_per_split, 1))
        splits = min(
            num_splits, max(1, triton.cdiv(max_seqlen_k, block_n)), workspace_cap
        )
    split_kv = splits > 1
    # The compact mapper reads CUQ on device, including empty and padded requests.
    # The compact mapper's live state makes the wide packed D256 kernel spill
    # heavily. Use a rectangular grid; pack_d256 bounds both batch size
    # and padding overhead for larger batches.
    compact = (
        max_seqlen_q > 16
        and total * 2 < batch * max_seqlen_q
        and not (dim == 256 and logical_kv)
    )
    tiles = (
        triton.cdiv(total, query_tile) + batch - 1
        if compact
        else triton.cdiv(max_seqlen_q, query_tile)
    )
    grid = (tiles * splits, 1 if compact else batch, grid_heads)
    # Schedule long causal tiles first, distributing heads of the same
    # tile across SMs. Keep grid.z within the hardware limit.
    reverse_q = d128_gqa and logical_kv and max_seqlen_q >= 512 and tiles <= 65535
    if reverse_q:
        grid = (grid_heads, 1 if compact else batch, tiles)
    with torch_device_fn.device(q.device):
        # The swizzled V layout uses complete 64-token tiles. Keep the
        # generic path for very large offsets or unaligned capacities.
        if (
            reverse_q
            and max_seqlen_k % 64 == 0
            and batch * kv_heads * max_seqlen_k * dim < 2**31
            and total * heads * dim < 2**31
            and batch * heads <= 8192
            and "noaddropt"
            not in tn_compile_scenario(
                q, out, cu_seqlens_q, seqused_k, q_descale, k_descale, v_descale
            )
        ):
            from flaggems_vllm.runtime.backend._metax.ops.flash_attention.int8_prefill import (
                launch_d128_prefill,
            )

            return launch_d128_prefill(
                q,
                k,
                v,
                out,
                cu_seqlens_q,
                seqused_k,
                block_table,
                q_descale,
                k_descale,
                v_descale,
                max_seqlen_q,
                max_seqlen_k,
                softmax_scale,
                compact,
            )
        if logical_kv:
            packed_shape = (batch, max_seqlen_k, kv_heads, dim)
            packed_stride = (
                kv_heads * max_seqlen_k * dim,
                dim,
                max_seqlen_k * dim,
                1,
            )
            packed_key = torch.empty_strided(
                packed_shape, packed_stride, dtype=torch.int8, device=k.device
            )
            packed_value = torch.empty_strided(
                packed_shape, packed_stride, dtype=torch.float16, device=v.device
            )
            _flash_int8_pack_kv[
                (triton.cdiv(max_seqlen_k, PACK_TILE.value), batch, kv_heads)
            ](
                k,
                v,
                packed_key,
                packed_value,
                block_table,
                seqused_k,
                cu_seqlens_q,
                max_seqlen_k,
                dim,
                kv_heads,
                page_size,
                block_table.stride(0),
                *k.stride()[:3],
                *v.stride()[:3],
                LOGICAL=True,
                SKIP_SHORT=False,
            )
            k, v = packed_key, packed_value
        if split_kv:
            kernel_out = torch.empty(
                (splits, total, heads, dim), dtype=torch.float32, device=q.device
            )
            kernel_stats = torch.empty(
                (splits, 2, heads, total), dtype=torch.float32, device=q.device
            )
        else:
            kernel_out, kernel_stats = out, lse
        scenario = "attention-query-warps" if dim == 128 and logical_kv else ""
        use_async = async_decode or reverse_q
        if use_async:
            # Disable the 4 GiB address optimization for large cache pools.
            scenario = tn_compile_scenario(
                q,
                k,
                v,
                kernel_out,
                kernel_stats,
                block_table,
                cu_seqlens_q,
                seqused_k,
                q_descale,
                k_descale,
                v_descale,
            )
        flash_varlen_int8_fwd_kernel[grid](
            q,
            k,
            v,
            kernel_out,
            kernel_stats,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_k,
            block_table,
            q_descale,
            k_descale,
            v_descale,
            alibi_slopes,
            q.stride(0),
            q.stride(1),
            k.stride(-3),
            k.stride(-2),
            k.stride(0) if paged else 0,
            v.stride(-3),
            v.stride(-2),
            v.stride(0) if paged else 0,
            kernel_out.stride(-3),
            kernel_out.stride(-2),
            *q_descale.stride(),
            *k_descale.stride(),
            *v_descale.stride(),
            block_table.stride(0) if paged else 0,
            (
                alibi_slopes.stride(0)
                if alibi_slopes is not None and alibi_slopes.ndim == 2
                else 0
            ),
            total,
            group,
            dim,
            triton.next_power_of_2(max(dim, 64)),
            page_size,
            paged,
            causal,
            left,
            right,
            softcap,
            softmax_scale,
            alibi_slopes is not None,
            return_softmax_lse or split_kv,
            KV_SPLITS=splits,
            OUT_SPLIT_STRIDE=kernel_out.stride(0) if split_kv else 0,
            LSE_SPLIT_STRIDE=kernel_stats.stride(0) if split_kv else 0,
            LOGICAL_KV=logical_kv,
            BATCH=batch,
            COMPACT=compact,
            FOLD=fold,
            # Keep the original schedule for short dense KV and multi-query
            # tiles; the extra runtime branches can increase register pressure.
            DECODE_FASTPATH=(
                dim == 256
                and max_seqlen_q == 1
                and (max_seqlen_k == 1 or max_seqlen_k > block_n)
            ),
            BM=block_m,
            BN=block_n,
            num_warps=num_warps,
            REVERSE_Q=reverse_q,
            num_stages=2 if use_async or (dim == 256 and logical_kv) else 1,
            pipeline="cpasync" if use_async else "basic",
            scenario=scenario,
            **({"pipeline_load_num": -1} if use_async else {}),
        )
        if split_kv:
            _flash_int8_merge_splits[(total, heads)](
                kernel_out,
                kernel_stats,
                out,
                lse,
                cu_seqlens_q,
                total,
                heads,
                dim,
                batch,
                splits,
                out.stride(0),
                out.stride(1),
                return_softmax_lse,
                num_warps=1,
            )
    return (out, lse) if return_softmax_lse else out
