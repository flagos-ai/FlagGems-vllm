# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from __future__ import annotations

import logging
import sys
from functools import partial
from types import BuiltinFunctionType

import torch

from flaggems_vllm.ops.split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    _C128DeviceRunner,
    _compress_c128_kernel,
    _DevicePlan,
    _store_c128_kernel,
)

logger = logging.getLogger(__name__)


def _ppu_stage(stage, device, fallback):
    # Only bind the plain FlagTree PPU launcher. Keep the compiled wrapper
    # for unknown ABIs, descriptor adapters and launches needing scratch.
    compiled, grid, _ = stage
    driver = sys.modules.get("triton.backends.ppu.driver")
    get_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    launcher = getattr(compiled, "run", None)
    launch = getattr(launcher, "launch", None)
    meta = getattr(compiled, "metadata", None)
    if (
        get_stream is None
        or getattr(driver, "_BASE_ARGS_FORMAT", None) != "iiiKKppOOOOOO"
        or type(launcher) is not getattr(driver, "HggcLauncher", None)
        or type(launch) is not BuiltinFunctionType
        or launch.__module__ != "__triton_launcher"
        or getattr(meta, "backend_name", None) != "ppu"
        or getattr(meta, "debug", True)
        or getattr(meta, "instrumentation_mode", None) != ""
        or getattr(launcher, "num_ctas", None) != 1
        or getattr(launcher, "global_scratch_size", None) != 0
        or getattr(launcher, "profile_scratch_size", None) != 0
        or getattr(launcher, "launch_cooperative_grid", True)
        or getattr(launcher, "launch_pdl", True)
    ):
        return fallback

    # HggcLauncher passes cooperative/PDL flags, two scratch buffers, packed
    # metadata, launch metadata and the enter/exit hooks after the function.
    submit = partial(launch, *grid)
    prefix = (
        compiled.function,
        False,
        False,
        None,
        None,
        compiled.packed_metadata,
        None,
        None,
        None,
    )

    def invoke(*args):
        submit(get_stream(device), *prefix, *args)

    return invoke


def _ppu_plan(tensors, options, compress, store, guards, enabled):
    # The shared plan retains both kernels and rechecks hooks, geometry,
    # device and fresh pointer alignment before either stage is submitted.
    plan = _DevicePlan(
        tensors, options, compress, store, guards, enabled, distinct_pointers=False
    )
    plan.launch_compress = _ppu_stage(compress, plan.device, plan.launch_compress)
    plan.launch_store = _ppu_stage(store, plan.device, plan.launch_store)
    return plan


_runner = _C128DeviceRunner(
    _compress_c128_kernel,
    _store_c128_kernel,
    page_gather=True,
    num_warps=4,
    plan_factory=_ppu_plan,
)


def split_kv_compress_norm_rope_insert_sparse_attn_cutedsl(
    state_cache: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    compressed_kv: torch.Tensor,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    kv_cache_block_size: int,
    kv_block_stride: int,
    head_size: int = 512,
    state_width: int = 512,
    rope_head_dim: int = 64,
    fp8_max: float = 448.0,
    quant_block: int = 64,
    token_stride: int = 576,
    scale_dim: int = 8,
    compress_ratio: int = 128,
    overlap: bool = False,
    store_full_kv: bool = False,
    store_full_fp8: bool = False,
    fp8_scale: torch.Tensor | None = None,
) -> None:
    logger.debug("GEMS_THEAD SPLIT_KV_COMPRESS_NORM_ROPE_INSERT_SPARSE_ATTN_CUTEDSL")
    _runner.run(
        state_cache,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        compressed_kv,
        rms_norm_weight,
        rms_norm_eps,
        cos_sin_cache,
        k_cache,
        kv_slot_mapping,
        kv_cache_block_size,
        kv_block_stride,
        head_size,
        state_width,
        rope_head_dim,
        fp8_max,
        quant_block,
        token_stride,
        scale_dim,
        compress_ratio,
        overlap,
        store_full_kv,
        store_full_fp8,
        fp8_scale,
    )


__all__ = ["split_kv_compress_norm_rope_insert_sparse_attn_cutedsl"]
