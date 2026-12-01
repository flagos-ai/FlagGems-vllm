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
from functools import lru_cache
from typing import Dict, Optional, Tuple

import torch
import triton

from flaggems_vllm import runtime
from flaggems_vllm.ops.build_flashinfer_mixed_sparse_indices import (
    _mixed_sparse_1d_kernel,
    _mixed_sparse_2d_kernel,
    _pow2_shift,
    _validate_inputs,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _hygon_tuned_policies() -> Tuple[
    Dict[str, Tuple[int, int, int]],
    Dict[str, Tuple[int, int, int]],
]:
    opt_policies: Dict[str, Tuple[int, int, int]] = {
        "opt_decode_swa": (256, 2, 1),
        "opt_decode_global": (512, 4, 1),
        "opt_decode_local_small_b16": (256, 2, 1),
        "opt_decode_local_small": (256, 2, 1),
        "opt_decode_noncausal": (256, 2, 1),
        "opt_decode_local_wide": (256, 4, 1),
        "opt_prefill_swa": (256, 2, 1),
        "opt_mixed_swa": (256, 2, 1),
        "opt_prefill_1m": (512, 4, 1),
        "opt_prefill_wide": (256, 2, 1),
        "opt_prefill_local": (256, 2, 1),
        "opt_default": (256, 2, 1),
    }
    tiled_policies: Dict[str, Tuple[int, int, int]] = {
        "tiled_decode_wide": (1024, 4, 1),
        "tiled_prefill_wide": (512, 4, 1),
    }

    for profile in tuple(tiled_policies):
        cfgs = (
            runtime.get_tuned_config(f"build_flashinfer_mixed_sparse_indices_{profile}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            tiled_policies[profile] = (
                int(cfg.kwargs.get("BLOCK_K", 1024)),
                int(cfg.num_warps),
                int(cfg.num_stages),
            )
    for profile in tuple(opt_policies):
        cfgs = (
            runtime.get_tuned_config(f"build_flashinfer_mixed_sparse_indices_{profile}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            tbs = int(cfg.kwargs.get("TOPK_BLOCK_SIZE", opt_policies[profile][0]))
            opt_policies[profile] = (tbs, int(cfg.num_warps), int(cfg.num_stages))

    return opt_policies, tiled_policies


def _select_hygon_launch(
    mode: int,
    num_tokens: int,
    swa_total_width: int,
    padded_topk: int,
    decode_local: bool,
    noncausal: bool,
) -> Tuple[bool, int, int, int]:
    opt_policies, tiled_policies = _hygon_tuned_policies()
    if (
        padded_topk >= 2048
        and (not decode_local or mode == 0)
        and not noncausal
        and swa_total_width <= 1024
    ):
        bk, nw, ns = (
            tiled_policies["tiled_decode_wide"]
            if mode == 1
            else tiled_policies["tiled_prefill_wide"]
        )
        return True, bk, nw, ns

    if mode == 1:
        if padded_topk == 0:
            tbs, nw, ns = opt_policies["opt_decode_swa"]
        elif not decode_local:
            tbs, nw, ns = opt_policies["opt_decode_global"]
        elif noncausal:
            tbs, nw, ns = opt_policies["opt_decode_noncausal"]
        elif padded_topk <= 512:
            tbs, nw, ns = (
                opt_policies["opt_decode_local_small_b16"]
                if num_tokens <= 16
                else opt_policies["opt_decode_local_small"]
            )
        else:
            tbs, nw, ns = opt_policies["opt_decode_local_wide"]
    elif padded_topk == 0:
        tbs, nw, ns = (
            opt_policies["opt_prefill_swa"]
            if mode == 0
            else opt_policies["opt_mixed_swa"]
        )
    elif padded_topk >= 2048:
        tbs, nw, ns = opt_policies["opt_prefill_1m"]
    elif padded_topk >= 1024:
        tbs, nw, ns = opt_policies["opt_prefill_wide"]
    elif mode == 0 and decode_local:
        tbs, nw, ns = opt_policies["opt_prefill_local"]
    else:
        tbs, nw, ns = opt_policies["opt_default"]

    full_tbs = max(triton.next_power_of_2(max(padded_topk, 1)), 32)
    topk_blk = min(full_tbs, tbs) if padded_topk > 0 else 32
    win_blk = triton.next_power_of_2(max(swa_total_width, 1))
    if max(win_blk, topk_blk) >= 1024 and nw < 4:
        nw = 4
    return False, topk_blk, nw, ns


def build_flashinfer_mixed_sparse_indices(
    decode_swa_indices: torch.Tensor,
    decode_compressed_indices: Optional[torch.Tensor],
    decode_compressed_topk_lens: Optional[torch.Tensor],
    prefill_topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    swa_block_table: torch.Tensor,
    swa_block_size: int,
    compressed_block_table: Optional[torch.Tensor],
    compressed_block_size: int,
    window_size: int,
    compress_ratio: int,
    topk: int,
    decode_compressed_indices_are_local: bool = False,
    decode_is_valid_token: Optional[torch.Tensor] = None,
    swa_block_span: Optional[int] = None,
    compressed_block_span: Optional[int] = None,
    prefill_left_visible: Optional[torch.Tensor] = None,
    prefill_right_visible: Optional[torch.Tensor] = None,
    max_image_tokens: int = 0,
    num_rows: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_HYGON BUILD_FLASHINFER_MIXED_SPARSE_INDICES")
    _validate_inputs(
        decode_swa_indices,
        decode_compressed_indices,
        decode_compressed_topk_lens,
        prefill_topk_indices,
        query_start_loc,
        seq_lens,
        token_to_req_indices,
        swa_block_table,
        swa_block_size,
        compressed_block_table,
        compressed_block_size,
        window_size,
        compress_ratio,
        topk,
        decode_compressed_indices_are_local,
        decode_is_valid_token,
        swa_block_span,
        compressed_block_span,
        prefill_left_visible,
        prefill_right_visible,
        max_image_tokens,
        num_rows,
    )

    dev = decode_swa_indices.device
    num_decode_tokens = decode_swa_indices.shape[0]
    num_prefill_tokens = prefill_topk_indices.shape[0]
    num_tokens = num_decode_tokens + num_prefill_tokens
    out_rows = num_tokens if num_rows is None else num_rows

    swa_index_width = decode_swa_indices.shape[1]
    has_image = prefill_left_visible is not None
    image_width = max_image_tokens if has_image else 0
    swa_total_width = swa_index_width + image_width

    decode_compressed_topk = 0
    if decode_compressed_indices is None:
        decode_compressed_indices = prefill_topk_indices
    else:
        decode_compressed_topk = decode_compressed_indices.shape[1]

    valid_is_bool = bool(
        decode_compressed_topk > 0 and decode_compressed_indices_are_local
    )
    if not valid_is_bool:
        decode_is_valid_token = token_to_req_indices

    if compressed_block_table is None:
        compressed_block_table = swa_block_table
    has_decode_compressed_lens = decode_compressed_topk_lens is not None
    if decode_compressed_topk_lens is None:
        decode_compressed_topk_lens = token_to_req_indices

    left_vis = prefill_left_visible if has_image else token_to_req_indices
    right_vis = prefill_right_visible if has_image else token_to_req_indices

    padded_topk = max(topk, decode_compressed_topk)
    padded_topk = (padded_topk + 3) // 4 * 4
    sparse_indices = torch.empty(
        (out_rows, swa_total_width + padded_topk),
        dtype=torch.int32,
        device=dev,
    )
    sparse_topk_lens = torch.empty(
        out_rows,
        dtype=torch.int32,
        device=dev,
    )
    if num_tokens == 0:
        return sparse_indices, sparse_topk_lens

    swa_span = swa_block_size if swa_block_span is None else swa_block_span
    comp_span = (
        compressed_block_size
        if compressed_block_span is None
        else compressed_block_span
    )

    mode = 0 if num_decode_tokens == 0 else (1 if num_prefill_tokens == 0 else 2)
    noncausal = swa_index_width > window_size
    use_2d, block_sz, num_warps, num_stages = _select_hygon_launch(
        mode,
        num_tokens,
        swa_total_width,
        padded_topk,
        valid_is_bool,
        noncausal,
    )
    window_block_size = triton.next_power_of_2(
        max(min(swa_total_width, 256) if use_2d else swa_total_width, 1)
    )
    topk_block_size = 256 if use_2d else block_sz
    meta = (
        sparse_indices.stride(0),
        decode_swa_indices.stride(0),
        decode_compressed_indices.stride(0),
        prefill_topk_indices.stride(0),
        swa_block_table.stride(0),
        swa_block_size,
        swa_span,
        compressed_block_table.stride(0),
        compressed_block_size,
        comp_span,
        window_size,
        swa_index_width,
        image_width,
        compress_ratio,
        topk,
        padded_topk,
        prefill_topk_indices.shape[1],
        decode_compressed_topk,
        decode_compressed_indices_are_local,
        has_decode_compressed_lens,
        window_block_size,
        topk_block_size,
        mode,
        _pow2_shift(swa_block_size),
        _pow2_shift(compressed_block_size),
        _pow2_shift(compress_ratio),
        num_warps,
        num_stages,
    )

    tensors = (
        sparse_indices,
        sparse_topk_lens,
        decode_swa_indices,
        decode_compressed_indices,
        decode_compressed_topk_lens,
        decode_is_valid_token,
        prefill_topk_indices,
        left_vis,
        right_vis,
        query_start_loc,
        seq_lens,
        token_to_req_indices,
        swa_block_table,
        compressed_block_table,
    )
    grid = (
        (num_tokens, (padded_topk + block_sz - 1) // block_sz)
        if use_2d
        else (num_tokens,)
    )
    swa_cols = swa_block_table.shape[1]
    comp_cols = compressed_block_table.shape[1]
    with torch_device_fn.device(dev):
        if use_2d:
            _mixed_sparse_2d_kernel[grid](
                *tensors,
                num_decode_tokens,
                num_tokens,
                swa_cols,
                comp_cols,
                meta,
                block_sz,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            _mixed_sparse_1d_kernel[grid](
                *tensors,
                num_decode_tokens,
                num_tokens,
                swa_cols,
                comp_cols,
                meta,
                num_warps=num_warps,
                num_stages=num_stages,
            )
    return sparse_indices, sparse_topk_lens


__all__ = ["build_flashinfer_mixed_sparse_indices"]
