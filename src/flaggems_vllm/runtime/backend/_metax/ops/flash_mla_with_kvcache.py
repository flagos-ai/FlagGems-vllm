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

"""MODEL1 and V32 sparse FP8 decode for MetaX C550 using FlagTree#1834 CommonIR TLE."""

import logging

import torch
import triton

from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    LOG2E,
    dispatch_vendor_sparse,
    model1_inputs_supported,
    v32_inputs_supported,
)
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_fp8_common import (
    combine_m1_uni_kernel,
    combine_sp_kernel,
    combine_sp_many_kernel,
    combine_uni_kernel,
    get_metax_fp8_tle_layouts,
    has_metax_tle,
    is_metax_c550,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_mla_fp8_model1 import (
    m1_prefix_kernel,
    model1_qt2sm_tle_kernel,
    model1_uni_tle_kernel,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_mla_fp8_v32 import (
    v32_single_tle_kernel,
    v32_split_tle_kernel,
    v32_uni_tle_kernel,
)

logger = logging.getLogger(__name__)

BLOCK_N = 32
USE_ASM_DQ = True


def _usable() -> bool:
    return has_metax_tle() and is_metax_c550()


def _split_count(batch: int, tiles: int, allow_64_sp2: bool = True) -> int:
    if batch == 1:
        sp = 64
    elif batch == 2:
        sp = 32
    elif batch <= 4:
        sp = 22 if batch == 4 else (26 if batch == 3 else 32)
    elif batch <= 8:
        sp = 13
    elif batch <= 12:
        sp = 8
    elif batch <= 16:
        sp = 7
    elif batch <= 24:
        sp = 4
    elif batch <= 32:
        sp = 3
    elif batch <= 48 or (batch <= 76 and allow_64_sp2):
        sp = 2
    else:
        sp = 1
    return min(sp, max(1, tiles))


def _model1_splits(
    batch: int, max_tiles: int, has_extra: bool, extra_max_tiles: int
) -> int:
    tile_cap = max(max_tiles, extra_max_tiles if has_extra else 0)
    return _split_count(batch, tile_cap, allow_64_sp2=(tile_cap >= 8))


def _lse_strides(lse: torch.Tensor) -> tuple[int, int]:
    stride_h = lse.stride(1) if lse.shape[1] == 64 else lse.stride(-1)
    return lse.stride(0), stride_h


def _launch_combine_sp(
    partial: torch.Tensor,
    partial_lse: torch.Tensor,
    sink: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    batch: int,
    sp: int,
    has_sink: bool,
) -> None:
    lse_sb, lse_sh = _lse_strides(lse)
    sp_pad = triton.next_power_of_2(sp)
    if batch <= 8 and sp >= 8:
        combine_sp_many_kernel[(batch * 64 * 4,)](
            partial,
            partial_lse,
            sink,
            out,
            lse,
            out.stride(0),
            out.stride(2),
            lse_sb,
            lse_sh,
            batch,
            HAS_SINK=has_sink,
            SP=sp,
            SP_PAD=sp_pad,
            GROUP_DIM=128,
            num_warps=1,
        )
    else:
        group = 1
        combine_sp_kernel[(batch * 64,)](
            partial,
            partial_lse,
            sink,
            out,
            lse,
            out.stride(0),
            out.stride(2),
            lse_sb,
            lse_sh,
            batch,
            HAS_SINK=has_sink,
            SP=sp,
            SP_PAD=sp_pad,
            GROUP=group,
            num_warps=1,
        )


def can_use_model1(
    q,
    kv,
    indices,
    out,
    lse,
    extra_kv=None,
    extra_indices=None,
    topk_length=None,
    extra_topk_length=None,
):
    return model1_inputs_supported(
        q,
        kv,
        indices,
        out,
        lse,
        extra_kv,
        extra_indices,
        topk_length,
        extra_topk_length,
        alignment=8,
        vector_indices=True,
    )


def can_use_v32(q, kv, indices, out, lse, topk_length=None):
    return v32_inputs_supported(
        q, kv, indices, out, lse, topk_length, alignment=16, vector_indices=True
    )


def sparse_decode_model1(
    q,
    kv,
    indices,
    *,
    attn_sink,
    topk_length,
    extra_kv,
    extra_indices,
    extra_topk_length,
    out,
    lse,
    sm_scale,
    sched_meta=None,
):
    _ = sched_meta
    batch = q.shape[0]
    has_extra = extra_kv is not None
    extra_cache = extra_kv if has_extra else kv
    extra_ids = extra_indices if has_extra else indices
    extra_lengths = extra_topk_length if has_extra else topk_length
    topk = indices.shape[-1]
    extra_topk = extra_ids.shape[-1]
    page_size = kv.shape[1]
    extra_page_size = extra_cache.shape[1]
    layouts = get_metax_fp8_tle_layouts()
    lse_sb, lse_sh = _lse_strides(lse)
    sink = attn_sink if attn_sink is not None else lse
    kv_u8 = kv.view(torch.uint8)
    extra_u8 = extra_cache.view(torch.uint8)
    main_cap = min(kv.shape[0] * page_size, 0x7FFFFFFF)
    extra_cap = min(extra_cache.shape[0] * extra_page_size, 0x7FFFFFFF)

    if has_extra and batch >= 8 and extra_topk >= 2048:
        parts = 104
        prefix_tiles = torch.empty((batch + 1,), dtype=torch.int32, device=q.device)
        block_b = min(512, max(64, triton.next_power_of_2(batch)))
        m1_prefix_kernel[(1,)](
            topk_length,
            extra_lengths,
            prefix_tiles,
            batch,
            topk,
            extra_topk,
            HAS_EXTRA=True,
            BLOCK_N=BLOCK_N,
            BLOCK_B=block_b,
            num_warps=1,
        )
        partial = torch.empty(
            (batch + parts, 64, 512), dtype=torch.bfloat16, device=q.device
        )
        partial_lse = torch.empty(
            (batch + parts, 64), dtype=torch.float32, device=q.device
        )
        model1_uni_tle_kernel[(parts,)](
            q,
            kv_u8,
            indices,
            topk_length,
            extra_u8,
            extra_ids,
            extra_lengths,
            prefix_tiles,
            partial,
            partial_lse,
            q.stride(0),
            q.stride(2),
            indices.stride(0),
            extra_ids.stride(0),
            kv_u8.stride(0),
            extra_u8.stride(0),
            page_size.bit_length() - 1,
            extra_page_size.bit_length() - 1,
            page_size,
            extra_page_size,
            batch,
            topk,
            extra_topk,
            sm_scale * LOG2E,
            main_cap,
            extra_cap,
            PARTS=parts,
            HAS_EXTRA=True,
            BLOCK_N=BLOCK_N,
            QK_MMA=layouts["qk_mma"],
            PV_MMA=layouts["pv_mma"],
            K_SH=layouts["r_sh"],
            P_SH=layouts["p_col"],
            M_RED=layouts["m_red"],
            QT_COPY_128=layouts["qt_copy_128"],
            USE_ASM_DQ=USE_ASM_DQ,
            num_warps=8,
            num_stages=2,
            pipeline="basic",
            scenario="mla",
        )
        group = 1 if batch <= 16 else (2 if batch <= 40 else 4)
        combine_m1_uni_kernel[(batch * (64 // group),)](
            partial,
            partial_lse,
            prefix_tiles,
            sink,
            out,
            lse,
            out.stride(0),
            out.stride(2),
            lse_sb,
            lse_sh,
            batch,
            HAS_SINK=attn_sink is not None,
            PARTS=parts,
            GROUP=group,
            num_warps=1,
        )
        return

    max_tiles = max(1, (topk + BLOCK_N - 1) // BLOCK_N)
    extra_max_tiles = max(1, (extra_topk + BLOCK_N - 1) // BLOCK_N)
    sp = _model1_splits(batch, max_tiles, has_extra, extra_max_tiles)
    direct_out = sp == 1
    if direct_out:
        partial = out
        partial_lse = lse
    else:
        partial = torch.empty(
            (batch * sp, 64, 512), dtype=torch.bfloat16, device=q.device
        )
        partial_lse = torch.empty(
            (batch * sp, 64), dtype=torch.float32, device=q.device
        )
    model1_qt2sm_tle_kernel[(batch, sp)](
        q,
        kv_u8,
        indices,
        topk_length,
        extra_u8,
        extra_ids,
        extra_lengths,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        q.stride(0),
        q.stride(2),
        indices.stride(0),
        extra_ids.stride(0),
        out.stride(0),
        out.stride(2),
        lse_sb,
        lse_sh,
        kv_u8.stride(0),
        extra_u8.stride(0),
        page_size.bit_length() - 1,
        extra_page_size.bit_length() - 1,
        page_size,
        extra_page_size,
        topk,
        extra_topk if has_extra else 0,
        sm_scale * LOG2E,
        min(kv.shape[0] * page_size, 0x7FFFFFFF),
        min(extra_cache.shape[0] * extra_page_size, 0x7FFFFFFF),
        SP=sp,
        DIRECT_OUT=direct_out,
        HAS_EXTRA=True,
        HAS_SINK=attn_sink is not None,
        BLOCK_N=BLOCK_N,
        QK_MMA=layouts["qk_mma"],
        PV_MMA=layouts["pv_mma"],
        K_SH=layouts["r_sh"],
        P_SH=layouts["p_col"],
        M_RED=layouts["m_red"],
        QT_COPY_128=layouts["qt_copy_128"],
        USE_ASM_DQ=USE_ASM_DQ,
        num_warps=8,
        num_stages=1,
        scenario="mla",
    )
    if not direct_out:
        _launch_combine_sp(
            partial,
            partial_lse,
            sink,
            out,
            lse,
            batch,
            sp,
            attn_sink is not None,
        )


def sparse_decode_v32(
    q,
    kv,
    indices,
    *,
    attn_sink,
    out,
    lse,
    sm_scale,
    scale_fmt=None,
):
    _ = scale_fmt
    batch = q.shape[0]
    topk = indices.shape[-1]
    page_size = kv.shape[1]
    kv_u8 = kv.view(torch.uint8)
    page_stride = kv_u8.stride(0)
    is_contig = page_stride == page_size * 656
    cap_i32 = min(kv.shape[0] * page_size, 0x7FFFFFFF)
    lse_sb, lse_sh = _lse_strides(lse)
    sink = attn_sink if attn_sink is not None else lse
    layouts = get_metax_fp8_tle_layouts()

    use_uni = (
        is_contig
        and topk >= 1024
        and (topk % BLOCK_N == 0)
        and 40 <= batch <= 208
        and batch not in (48, 96, 104)
    )
    if use_uni:
        parts = 104
        tiles = topk // BLOCK_N
        partial = torch.empty(
            (batch + parts, 64, 512), dtype=torch.bfloat16, device=q.device
        )
        partial_lse = torch.empty(
            (batch + parts, 64), dtype=torch.float32, device=q.device
        )
        has_mid = batch > parts and batch <= 2 * parts
        multi_req = batch > 2 * parts
        uni_kw = (
            {"num_stages": 2, "pipeline": "basic", "scenario": "mla"}
            if (has_mid or multi_req)
            else {"num_stages": 1, "scenario": "mla"}
        )
        v32_uni_tle_kernel[(parts,)](
            q,
            kv_u8,
            indices,
            partial,
            partial_lse,
            q.stride(0),
            q.stride(2),
            indices.stride(0),
            batch,
            topk,
            sm_scale * LOG2E,
            cap_i32,
            PARTS=parts,
            BLOCK_N=BLOCK_N,
            QK_MMA=layouts["qk_mma"],
            PV_MMA=layouts["pv_mma"],
            K_SH=layouts["r_sh"],
            P_SH=layouts["p_col"],
            M_RED=layouts["m_red"],
            QT_COPY_128=layouts["qt_copy_128"],
            QT_COPY_64=layouts["qt_copy_64"],
            USE_ASM_DQ=USE_ASM_DQ,
            MULTI_REQ=(batch > 2 * parts),
            HAS_MID=has_mid,
            num_warps=8,
            **uni_kw,
        )
        group = 4 if batch >= 96 else 2
        combine_uni_kernel[(batch * (64 // group),)](
            partial,
            partial_lse,
            sink,
            out,
            lse,
            out.stride(0),
            out.stride(2),
            lse_sb,
            lse_sh,
            batch,
            HAS_SINK=attn_sink is not None,
            TILES=tiles,
            PARTS=parts,
            GROUP=group,
            num_warps=1,
        )
        return

    tiles = max(1, (topk + BLOCK_N - 1) // BLOCK_N)
    sp = _split_count(batch, tiles)
    direct_out = sp == 1
    if direct_out:
        partial = out
        partial_lse = lse
    else:
        partial = torch.empty(
            (batch * sp, 64, 512), dtype=torch.bfloat16, device=q.device
        )
        partial_lse = torch.empty(
            (batch * sp, 64), dtype=torch.float32, device=q.device
        )
    if not direct_out and sp == tiles:
        v32_single_tle_kernel[(batch, sp)](
            q,
            kv_u8,
            indices,
            partial,
            partial_lse,
            q.stride(0),
            q.stride(2),
            indices.stride(0),
            page_stride,
            page_size.bit_length() - 1,
            topk,
            sm_scale * LOG2E,
            cap_i32,
            SP=sp,
            IS_CONTIG=is_contig,
            FULL_TILES=(topk % BLOCK_N == 0),
            BLOCK_N=BLOCK_N,
            QK_MMA=layouts["qk_mma"],
            PV_MMA=layouts["pv_mma"],
            K_SH=layouts["r_sh"],
            P_SH=layouts["p_col"],
            M_RED=layouts["m_red"],
            QT_COPY_128=layouts["qt_copy_128"],
            QT_COPY_64=layouts["qt_copy_64"],
            USE_ASM_DQ=USE_ASM_DQ,
            num_warps=8,
            num_stages=1,
            scenario="mla",
        )
    else:
        v32_split_tle_kernel[(batch, sp)](
            q,
            kv_u8,
            indices,
            lse,
            partial,
            partial_lse,
            out,
            lse,
            sink,
            q.stride(0),
            q.stride(2),
            indices.stride(0),
            out.stride(0),
            out.stride(2),
            lse_sb,
            lse_sh,
            page_stride,
            page_size.bit_length() - 1,
            topk,
            sm_scale * LOG2E,
            cap_i32,
            SP=sp,
            DIRECT_OUT=direct_out,
            IS_CONTIG=is_contig,
            HAS_TOPK_LEN=False,
            FULL_TILES=(topk % BLOCK_N == 0),
            HAS_SINK=attn_sink is not None,
            BLOCK_N=BLOCK_N,
            QK_MMA=layouts["qk_mma"],
            PV_MMA=layouts["pv_mma"],
            K_SH=layouts["r_sh"],
            P_SH=layouts["p_col"],
            M_RED=layouts["m_red"],
            QT_COPY_128=layouts["qt_copy_128"],
            QT_COPY_64=layouts["qt_copy_64"],
            USE_ASM_DQ=USE_ASM_DQ,
            num_warps=8,
            num_stages=1,
            scenario="mla",
        )
    if not direct_out:
        _launch_combine_sp(
            partial,
            partial_lse,
            sink,
            out,
            lse,
            batch,
            sp,
            attn_sink is not None,
        )


def flash_mla_with_kvcache(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits=None,
    softmax_scale=None,
    causal=False,
    is_fp8_kvcache=False,
    indices=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    topk_length=None,
    extra_topk_length=None,
    out=None,
    scale_fmt=None,
    *,
    dense_decode_backend=None,
):
    """Sparse FP8 MLA decode on MetaX C550; falls back to generic otherwise."""
    logger.debug("GEMS_METAX FLASH_MLA_WITH_KVCACHE")
    return dispatch_vendor_sparse(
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
        dense_decode_backend=dense_decode_backend,
        usable=_usable(),
        can_use_model1=can_use_model1,
        run_model1=sparse_decode_model1,
        can_use_v32=can_use_v32,
        run_v32=sparse_decode_v32,
    )
