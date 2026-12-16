# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from __future__ import annotations

import copy
import logging
import os
from functools import lru_cache, partial

import torch
import triton

logger = logging.getLogger(__name__)
_HCU_36 = triton.__version__ == "3.6.0"


def address_independent(kernel, pointer_count):
    # HCU normally specializes both alignment and the backing allocation's
    # signed 32-bit range. Reused launches accept fresh backing allocations.
    try:
        names = kernel.arg_names[:pointer_count]
        return triton.jit(
            kernel.fn,
            do_not_specialize=names,
            do_not_specialize_on_alignment=names,
        )
    except (AttributeError, TypeError):
        return kernel


def plain_hcu_launch():
    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    return (
        _HCU_36
        and not getattr(runtime, "interpret", True)
        and not os.environ.get("FLAGTREE_LITE_DIST")
    )


def _bind_stage(compiled, grid):
    run = compiled.run
    if (
        type(run).__module__ != "triton.backends.hcu.driver"
        or type(run).__name__ != "HIPLauncher"
        or not getattr(compiled.src.fn, "do_not_specialize", None)
        or compiled.src.fn.launch_metadata is not None
        or getattr(compiled.metadata, "debug_enabled", False)
        or getattr(run, "global_scratch_size", None) != 0
        or getattr(run, "profile_scratch_size", None) != 0
        or getattr(run, "launch_cooperative_grid", True)
        or any(compiled.src.attrs.values())
    ):
        raise TypeError("unsupported HCU launcher")

    # Ask the installed HIPLauncher how it packs a simple call. Its copy
    # records arguments without enqueuing work or changing the original.
    recorder = copy.copy(run)
    recorder.launch = lambda *args: args
    stream, arguments = object(), object()
    layout = recorder(
        *grid,
        stream,
        compiled.function,
        compiled.packed_metadata,
        None,
        None,
        None,
        arguments,
    )
    if (
        not isinstance(layout, tuple)
        or layout[-1] is not arguments
        or stream not in layout
    ):
        raise TypeError("unrecognized HCU launch ABI")
    index = layout.index(stream)
    return partial(run.launch, *layout[:index]), layout[index + 1 : -1]


class HcuPlan:
    def __init__(self, tensors, options, compress, store, guards, enabled):
        self.check = guards(
            *tensors,
            dynamic_dims_sizes=[list(t.shape) for t in tensors],
            dynamic_dims_strides=[list(t.stride()) for t in tensors],
        ).check
        self.options = options
        self.device = tensors[0].get_device()
        self.enabled = enabled
        self.get_device = torch._C._cuda_getDevice
        self.get_stream = triton.runtime.driver.active.get_current_stream
        # Keep the compiled code alive even when the JIT caches are cleared.
        self.owners = (compress[0], store[0])
        self.compress, self.c_meta = _bind_stage(*compress[:2])
        self.store, self.s_meta = _bind_stage(*store[:2])
        self.c_args = compress[2]
        self.s_args = store[2]

    def try_launch(self, tensors, options):
        if (
            options != self.options
            or self.get_device() != self.device
            or not self.enabled()
            or not self.check(*tensors)
        ):
            return False
        pointers = tuple(map(torch.Tensor.data_ptr, tensors))
        state, req, pos, slot, table, work, weight, rotary, cache, dst = pointers[:10]
        scale = pointers[10] if len(pointers) == 11 else work
        stream = self.get_stream(self.device)
        self.compress(
            stream, *self.c_meta, state, req, pos, slot, table, work, *self.c_args
        )
        self.store(
            stream,
            *self.s_meta,
            work,
            pos,
            slot,
            weight,
            rotary,
            cache,
            dst,
            scale,
            *self.s_args,
        )
        return True


@lru_cache(maxsize=1)
def _hcu_runner():
    # Backend exports can be loaded before the portable kernels are initialized.
    from flaggems_vllm.ops.split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
        _C128DeviceRunner,
        _compress_c128_kernel,
        _store_c128_kernel,
    )

    compress, store = _compress_c128_kernel, _store_c128_kernel
    if _HCU_36:
        compress = address_independent(compress, 6)
        store = address_independent(store, 8)
    return _C128DeviceRunner(
        compress,
        store,
        page_gather=_HCU_36,
        num_warps=1 if _HCU_36 else 4,
        plan_factory=HcuPlan if _HCU_36 else None,
        plain_launch=plain_hcu_launch,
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
    """Compress C128 boundaries into the FP32 workspace and paged K cache."""
    logger.debug("GEMS_HYGON SPLIT_KV_COMPRESS_NORM_ROPE_INSERT_SPARSE_ATTN_CUTEDSL")
    return _hcu_runner().run(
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
