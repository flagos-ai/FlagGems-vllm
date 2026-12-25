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

import contextlib
import logging
import math
from types import ModuleType
from typing import Optional

import torch

from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import D_CKV, D_ROPE, PAGE_SIZE
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import (
    MAX_AIC_CORES,
    ascend_mla_available,
    current_npu_stream,
    has_sparse_mla_ops,
)

logger = logging.getLogger(__name__)

SUPPORTED_HEADS = (16, 32, 64, 128)
SUPPORTED_ROPE_DIMS = (0, D_ROPE)

_FUSED_MOD: Optional[ModuleType] = None


def _get_fused_module() -> ModuleType:
    global _FUSED_MOD
    if _FUSED_MOD is None:
        from flaggems_vllm.runtime.backend._ascend.ops import mla_sparse_w8a8

        _FUSED_MOD = mla_sparse_w8a8
    return _FUSED_MOD


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _select_schedule(
    rows: int,
    heads: int,
    topk: int,
    has_rope: bool,
) -> tuple[int, int, int, int, int]:
    """Choose (m, nchunks, splits, cores, max_steps_per_core)."""
    m = heads
    base_tasks = rows * (heads // m)
    total_chunks = _cdiv(topk, 128)

    splits = 1
    # Split-KV pays a cross-core sync_block_all and partial merge (~22 us), so only
    # enable it when topk is long enough (>= 1536 tokens) that the saved work pays back.
    if base_tasks < MAX_AIC_CORES and total_chunks >= 12:
        best_score = base_tasks / MAX_AIC_CORES
        for cand in (2, 4, 5, 8):
            if cand > total_chunks:
                break
            if cand == 8 and (base_tasks > 4 or total_chunks < 16):
                continue
            tasks = base_tasks * cand
            waves = _cdiv(tasks, MAX_AIC_CORES)
            util = tasks / (waves * MAX_AIC_CORES)
            if util > best_score + 0.05:
                best_score = util
                splits = cand
    elif base_tasks <= 128 and total_chunks >= 24:
        base_waves = _cdiv(base_tasks, MAX_AIC_CORES)
        base_util = base_tasks / (base_waves * MAX_AIC_CORES)
        if base_util < 0.85:
            best_score = base_util
            for cand in (2, 3, 4):
                if total_chunks // cand < 5 or base_tasks * cand > 256:
                    continue
                tasks = base_tasks * cand
                waves = _cdiv(tasks, MAX_AIC_CORES)
                util = tasks / (waves * MAX_AIC_CORES)
                if util > best_score + 0.08:
                    best_score = util
                    splits = cand

    chunks_per_split = _cdiv(total_chunks, splits)
    if (not has_rope) and m == 64 and chunks_per_split >= 12:
        max_nchunks = 3
    else:
        max_nchunks = 2 if (m == 64 and not has_rope) or (m == 128 and has_rope) else 3
    nchunks = 1 if chunks_per_split <= 1 else max_nchunks
    total_tasks = base_tasks * splits
    cores = min(MAX_AIC_CORES, total_tasks)
    max_windows = _cdiv(chunks_per_split, nchunks)
    max_steps_per_core = _cdiv(total_tasks, cores) * max_windows
    return m, nchunks, splits, cores, max_steps_per_core


def _window_config(
    m: int,
    nchunks: int,
    has_rope: bool,
) -> tuple[int, bool]:
    """Choose the softmax row tile and whether to overlap it with the next gather."""
    if m != 64:
        return (16 if 32 <= m < 128 and nchunks < 3 else 8), False
    if nchunks == 3:
        return (16 if not has_rope else 8), True
    # On stock FlagTree, 16 rows with RoPE can exceed 192 KiB of UB.
    row_tile = 16 if nchunks == 2 and not has_rope else 8
    return row_tile, row_tile == 16 or nchunks == 3


def flash_mla_sparse_fwd_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: Optional[float] = None,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse INT8 MLA forward using pure Triton 2D AIV gather and native Cube MMA.

    Accepts q_nope [B, Q, H, 512] int8, q_rope [B, Q, H, R] bfloat16 (R in {0, 64}),
    paged k_cache_lora [P, 64, (1,) 512] int8, k_cache_rope [P, 64, (1,) R] bfloat16,
    per-token float32 scales q_scale [B, Q, H, 1] and k_scale [P, 64, (1,) 1], and
    int32 physical token indices [B, Q, topk]. Returns bfloat16 output [B, Q, H, 512]
    and natural-log float32 LSE [B, H, Q].
    """
    logger.debug("GEMS_ASCEND FLASH_MLA_SPARSE_FWD_W8A8")
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float))
    ):
        raise TypeError("softmax_scale must be a Python number or None")
    if q_nope.dtype is not torch.int8 or k_cache_lora.dtype is not torch.int8:
        raise TypeError("Ascend sparse MLA requires int8 NoPE tensors")
    if q_rope.dtype is not torch.bfloat16 or k_cache_rope.dtype is not torch.bfloat16:
        raise TypeError("Ascend sparse MLA requires bfloat16 RoPE tensors")
    if q_scale.dtype is not torch.float32 or k_scale.dtype is not torch.float32:
        raise TypeError("q_scale and k_scale must have dtype float32")
    if indices.dtype is not torch.int32:
        raise TypeError("indices must have dtype int32")

    q_shape = q_nope.shape
    k_shape = k_cache_lora.shape
    i_shape = indices.shape
    if len(q_shape) != 4 or len(k_shape) not in (3, 4) or len(i_shape) != 3:
        raise ValueError("Expected rank-4 q_nope, rank-3/4 cache and rank-3 indices")
    batch, query_length, heads, dim = q_shape
    if heads not in SUPPORTED_HEADS or dim != D_CKV:
        raise ValueError("Expected H in (16, 32, 64, 128) and head dim 512")

    qr_shape = q_rope.shape
    if (
        len(qr_shape) != 4
        or qr_shape[0] != batch
        or qr_shape[1] != query_length
        or qr_shape[2] != heads
        or qr_shape[3] not in SUPPORTED_ROPE_DIMS
    ):
        raise ValueError("q_rope must have shape [B, Q, H, 0 or 64]")
    rope_dim = qr_shape[3]
    has_rope = rope_dim != 0

    scale = (
        (D_CKV + rope_dim) ** -0.5 if softmax_scale is None else float(softmax_scale)
    )
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("softmax_scale must be finite and positive")

    pages = k_shape[0]
    cache_prefix = k_shape[:-1]
    if k_shape[-1] != D_CKV or cache_prefix[1:] not in ((PAGE_SIZE,), (PAGE_SIZE, 1)):
        raise ValueError("Expected paged KV cache with page=64, Dv=512 and one KV head")
    if k_cache_rope.shape != (*cache_prefix, rope_dim):
        raise ValueError("k_cache_rope must match k_cache_lora prefix and RoPE dim")
    if q_scale.shape != (batch, query_length, heads, 1) or k_scale.shape != (
        *cache_prefix,
        1,
    ):
        raise ValueError("Scale shapes must match query and KV cache prefixes")

    topk = i_shape[2]
    if i_shape[0] != batch or i_shape[1] != query_length:
        raise ValueError("indices must have shape [B, Q, topk]")

    device = q_nope.device
    if device.type != "npu":
        raise ValueError("Ascend sparse MLA requires NPU tensors")
    if not ascend_mla_available():
        raise NotImplementedError("Ascend sparse W8A8 MLA requires FlagTree on Ascend")

    if (
        q_rope.device != device
        or k_cache_lora.device != device
        or k_cache_rope.device != device
        or q_scale.device != device
        or k_scale.device != device
        or indices.device != device
    ):
        raise ValueError(f"All tensors must be on {device}")
    if not (
        q_nope.is_contiguous()
        and q_rope.is_contiguous()
        and k_cache_lora.is_contiguous()
        and k_cache_rope.is_contiguous()
        and q_scale.is_contiguous()
        and k_scale.is_contiguous()
        and indices.is_contiguous()
    ):
        raise ValueError("Ascend sparse MLA requires contiguous input tensors")

    has_sink = attn_sink is not None
    if has_sink:
        if attn_sink.dtype is not torch.float32:
            raise TypeError("attn_sink must have dtype float32")
        if (
            attn_sink.device != device
            or attn_sink.shape != (heads,)
            or not attn_sink.is_contiguous()
        ):
            raise ValueError("attn_sink must be contiguous float32 [H] on NPU")

    has_topk_len = topk_length is not None
    if has_topk_len:
        if topk_length.dtype is not torch.int32:
            raise TypeError("topk_length must have dtype int32")
        valid_tl_shapes = (
            ((batch,), (batch, 1)) if query_length == 1 else ((batch, query_length),)
        )
        if (
            topk_length.device != device
            or topk_length.shape not in valid_tl_shapes
            or not topk_length.is_contiguous()
        ):
            raise ValueError(
                "topk_length must be contiguous int32 [B] (when Q=1) or [B, Q] on NPU"
            )

    out = torch.empty(
        (batch, query_length, heads, D_CKV), device=device, dtype=torch.bfloat16
    )
    lse = torch.empty((batch, heads, query_length), device=device, dtype=torch.float32)
    rows = batch * query_length
    if rows == 0:
        return out, lse

    if not has_sparse_mla_ops():
        raise NotImplementedError(
            "Ascend sparse W8A8 MLA requires FlagTree TLE @dialect(name='cann') "
            "raw Cube ops"
        )
    fused = _get_fused_module()

    dev_idx = device.index if device.index is not None else 0
    if pages == 0 or topk == 0:
        with torch.npu.device(dev_idx):
            total_out_rows = rows * heads
            grid = min(MAX_AIC_CORES * 2, total_out_rows)
            fused.empty_sparse_kernel[(grid,)](out, lse, total_out_rows, grid)
        return out, lse

    # Invalid/OOB gathered tokens are encoded as -inf in KS_ws so arbitrary
    # finite signed k_scale values work without a host-syncing pre-scan.

    total_tokens = pages * PAGE_SIZE
    m, nchunks, splits, cores, max_steps_per_core = _select_schedule(
        rows,
        heads,
        topk,
        has_rope,
    )
    window_config = _window_config(m, nchunks, has_rope) if nchunks > 1 else ()
    stream = current_npu_stream(dev_idx)
    scratch = fused.get_sparse_scratch(
        device,
        dev_idx,
        stream,
        cores,
        m,
        nchunks,
        has_rope,
        splits,
        rows,
        heads,
        max_steps_per_core,
    )

    qr_arg = q_rope if has_rope else out
    kr_arg = k_cache_rope if has_rope else out
    topk_len_arg = topk_length if has_topk_len else indices
    lse_buf = (
        lse
        if query_length == 1
        else torch.empty((rows, heads), device=device, dtype=torch.float32)
    )

    # Scratch views and fresh out/lse allocations are 128B-aligned; check user pointers.
    align_mask = (
        ((q_nope.data_ptr() & 15) == 0)
        | (((qr_arg.data_ptr() & 15) == 0) << 1)
        | (((k_cache_lora.data_ptr() & 15) == 0) << 2)
        | (((kr_arg.data_ptr() & 15) == 0) << 3)
        | (((q_scale.data_ptr() & 15) == 0) << 4)
        | (((k_scale.data_ptr() & 15) == 0) << 5)
        | (((indices.data_ptr() & 15) == 0) << 6)
        | (((topk_len_arg.data_ptr() & 15) == 0) << 7)
    )
    kernel = (
        fused.sparse_single_chunk_pipeline
        if nchunks == 1
        else fused.sparse_window_pipeline
    )
    small_cache = total_tokens * D_CKV < (1 << 31)
    is_split = splits > 1
    # Double-buffered PV accum fits comfortably on D=512; keep D=576 lean to avoid UB spill.
    pv_db_cfg = (not has_rope,) if nchunks > 1 else ()
    nchunk_arg = (nchunks,) if nchunks > 1 else ()
    constexpr_key = (
        heads,
        m,
        *nchunk_arg,
        is_split,
        has_rope,
        small_cache,
        *window_config,
        *pv_db_cfg,
    )
    tensors = (
        q_nope,
        qr_arg,
        k_cache_lora,
        kr_arg,
        q_scale,
        k_scale,
        indices,
        topk_len_arg,
        *scratch,
        out,
        lse_buf,
    )
    scalars = (
        rows,
        total_tokens,
        topk,
        max_steps_per_core,
        cores,
        scale,
        heads,
        m,
        *nchunk_arg,
        splits,
        is_split,
        has_rope,
        int(has_topk_len),
        small_cache,
        *window_config,
        *pv_db_cfg,
    )
    ctx = (
        torch.npu.device(dev_idx)
        if torch.npu.current_device() != dev_idx
        else contextlib.nullcontext()
    )
    with ctx:
        fused.launch_sparse(
            kernel,
            cores,
            dev_idx,
            stream,
            align_mask,
            tensors,
            scalars,
            constexpr_key,
        )
        if has_sink:
            total_out_rows = rows * heads
            sink_grid = min(MAX_AIC_CORES * 2, total_out_rows)
            fused.apply_attn_sink_kernel[(sink_grid,)](
                out, lse_buf, attn_sink, total_out_rows, heads, sink_grid
            )
    if query_length > 1:
        lse.copy_(lse_buf.view(batch, query_length, heads).transpose(1, 2))
    return out, lse


flash_mla_sparse_fwd_w8a8.is_available = has_sparse_mla_ops
flash_mla_sparse_fwd_w8a8.select_schedule = _select_schedule
flash_mla_sparse_fwd_w8a8.window_config = _window_config
