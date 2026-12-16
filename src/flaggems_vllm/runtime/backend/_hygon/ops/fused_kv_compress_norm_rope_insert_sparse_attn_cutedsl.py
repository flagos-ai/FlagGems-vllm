# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from __future__ import annotations

import logging
import os

import torch
import triton

from flaggems_vllm.ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    _C4LaunchCache,
    _dispatch_c4,
    _fused_c4_kernel,
)

logger = logging.getLogger(__name__)
_current_device = getattr(torch._C, "_cuda_getDevice", None)
_current_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_kernel = None
if triton.__version__.split(".")[:2] == ["3", "6"]:
    try:
        # Without HCU pointer-range specialization a compiled binary can also
        # consume small views into large or unaligned allocations.
        _pointers = _fused_c4_kernel.arg_names[:10]
        _kernel = triton.jit(
            _fused_c4_kernel.fn,
            do_not_specialize=_pointers,
            do_not_specialize_on_alignment=_pointers,
        )
    except (AttributeError, TypeError):
        pass


class _HcuLaunchCache(_C4LaunchCache):
    def enabled(self):
        return (
            _kernel is not None
            and _current_device is not None
            and _current_stream is not None
            and not getattr(_kernel, "debug", True)
            and not getattr(_kernel, "pre_run_hooks", True)
            and not os.environ.get("FLAGTREE_LITE_DIST")
            and super().enabled()
        )

    def remember(self, tensors, options, compiled, grid, args):
        src = getattr(compiled, "src", None)
        attrs = getattr(src, "attrs", None)
        signature = getattr(src, "signature", {})
        launcher = getattr(compiled, "run", None)
        if (
            type(launcher).__module__ != "triton.backends.hcu.driver"
            or type(launcher).__name__ != "HIPLauncher"
            or getattr(launcher, "global_scratch_size", None) != 0
            or getattr(launcher, "profile_scratch_size", None) != 0
            or getattr(launcher, "num_ctas", None) != 1
            or getattr(launcher, "launch_cooperative_grid", None) is not False
            or getattr(compiled.metadata, "debug_enabled", False)
            or getattr(compiled.metadata, "debug_launch_hidden_arg", False)
            or getattr(compiled.metadata, "tensordesc_meta", None)
            or not callable(getattr(launcher, "launch", None))
            or tuple(signature) != tuple(_fused_c4_kernel.arg_names)
            or signature["FP8_MAX"] != "constexpr"
            or not isinstance(attrs, dict)
            or any(
                not isinstance(index, tuple)
                or len(index) != 1
                or not isinstance(index[0], int)
                or (index[0] < 10 and values)
                for index, values in attrs.items()
            )
        ):
            return
        try:
            check = self.guards(
                *tensors,
                dynamic_dims_sizes=[list(t.shape) for t in tensors],
                dynamic_dims_strides=[list(t.stride()) for t in tensors],
            ).check
            if check(*tensors):
                self.plan = (
                    tuple(map(type, options)),
                    options,
                    tuple(map(type, tensors)),
                    check,
                    tensors[0].get_device(),
                    compiled,
                    grid,
                    launcher.launch,
                    args,
                )
        except (TypeError, AttributeError, RuntimeError):
            # The checked call already executed. Keep ordinary JIT dispatch.
            return

    def try_launch(self, tensors, options):
        plan = self.plan
        if plan is None:
            return False
        types, saved, tensor_types, check, device, compiled, grid, launch, args = plan
        if (
            tuple(map(type, options)) != types
            or options != saved
            or tuple(map(type, tensors)) != tensor_types
            or not check(*tensors)
            or _current_device() != device
        ):
            return False
        pointers = tuple(map(torch.Tensor.data_ptr, tensors))
        if len(pointers) == 9:
            pointers += (pointers[0],)
        hooks = triton.knobs.runtime
        # HCU's non-cooperative HIPLauncher supplies two null scratch buffers
        # for this binary. The actual device, stream and input addresses vary.
        launch(
            False,
            grid,
            1,
            1,
            _current_stream(device),
            compiled.function,
            None,
            None,
            compiled.packed_metadata,
            None,
            hooks.launch_enter_hook,
            hooks.launch_exit_hook,
            *pointers,
            *args,
        )
        return True


_launch_cache = _HcuLaunchCache()


def fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl(
    state_cache: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    kv_cache_block_size: int,
    kv_block_stride: int,
    head_size: int = 512,
    state_width: int = 1024,
    rope_head_dim: int = 64,
    fp8_max: float = 448.0,
    quant_block: int = 64,
    token_stride: int = 576,
    scale_dim: int = 8,
    compress_ratio: int = 4,
    overlap: bool = True,
    store_full_kv: bool = False,
    store_full_fp8: bool = False,
    fp8_scale: torch.Tensor | None = None,
) -> None:
    """Compress overlapping C4 windows and insert the boundary rows into k_cache.

    State rows hold two 512-element value banks followed by their logit banks.
    Packed pages have a separate scale plane. Full pages use the supplied
    tensor's byte strides. The upstream ABI retains kv_block_stride in both modes.
    """
    logger.debug("GEMS_HYGON FUSED_KV_COMPRESS_NORM_ROPE_INSERT_SPARSE_ATTN_CUTEDSL")
    cache = _launch_cache
    enabled = cache.enabled()
    if enabled:
        has_scale = store_full_fp8 and fp8_scale is not None
        tensors = (
            state_cache,
            token_to_req_indices,
            positions,
            slot_mapping,
            block_table,
            rms_norm_weight,
            cos_sin_cache,
            k_cache,
            kv_slot_mapping,
        )
        if has_scale:
            tensors += (fp8_scale,)
        options = (
            block_size,
            rms_norm_eps,
            kv_cache_block_size,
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
            has_scale,
        )
        if cache.try_launch(tensors, options):
            return

    kernel = _kernel
    if kernel is not None and (
        getattr(_fused_c4_kernel, "pre_run_hooks", True)
        or getattr(_fused_c4_kernel, "debug", True)
    ):
        kernel = None
    result = _dispatch_c4(
        state_cache,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        rms_norm_weight,
        rms_norm_eps,
        cos_sin_cache,
        k_cache,
        kv_slot_mapping,
        kv_cache_block_size,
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
        tuned_kernel=kernel,
    )
    if (
        enabled
        and result is not None
        and all(type(value) in (bool, int, float) for value in options)
        and all(type(tensor) is torch.Tensor for tensor in tensors)
    ):
        cache.remember(tensors, options, *result)
