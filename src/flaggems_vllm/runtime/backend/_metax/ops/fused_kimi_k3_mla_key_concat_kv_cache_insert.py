# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
import operator
from functools import partial, reduce
from threading import local
from typing import Callable, NamedTuple, Optional

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import _fixed_kernel
from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    fused_kimi_k3_mla_key_concat_kv_cache_insert as _checked_prefill,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _can_reuse,
    _get_device,
    _get_stream,
    _tensor_guard,
)

logger = logging.getLogger(__name__)
_state = local()


class _Launch(NamedTuple):
    page: int
    rope: bool
    matches: Callable
    device: int
    compiled: object
    launch: Callable
    prefix: tuple
    constants: tuple


def _prepare(tensors, page, rope):
    q, kn, pe, _, _, cache, slot = tensors[:7]
    tokens, heads = q.shape[:2]
    if not tokens or not heads or not cache.size(0):
        return None
    if any(type(t) is not torch.Tensor or t.data_ptr() % 16 for t in tensors):
        return None
    guard = _tensor_guard(
        *tensors,
        dynamic_dims_sizes=[list(t.shape) for t in tensors],
        dynamic_dims_strides=[list(t.stride()) for t in tensors],
    )

    pointers = tensors if rope else (*tensors, slot, pe)
    # Larger grids benefit from amortizing each token's shared PE/slot loads.
    tile = 16 if tokens * heads >= 4096 else 4
    limit = 2**31 - 1
    grid = (min(tokens * triton.cdiv(heads, tile), limit), 1, 1)
    constants = (
        tokens,
        heads,
        *q.stride()[:2],
        *kn.stride()[:2],
        pe.stride(0),
        *cache.stride()[:2],
        slot.stride(0),
        tensors[7].stride(0) if rope else 1,
        page,
        rope,
        True,
        limit,
        tile,
    )
    # The checked public call has already executed once. Warmup only obtains
    # the compiled kernel, since replaying RoPE would mutate Q a second time.
    with torch.cuda.device(q.device), _fixed_kernel.lock:
        compiled = _fixed_kernel.jit_function.warmup(*pointers, *constants, grid=grid)
        attrs = getattr(compiled.src, "attrs", None)
        if not isinstance(attrs, dict) or any(
            not isinstance(index, tuple)
            or len(index) != 1
            or (
                index[0] < 9
                and any(tuple(attr) != ("tt.divisibility", 16) for attr in attributes)
            )
            for index, attributes in attrs.items()
        ):
            return None
        # The plain MACA launcher takes two null scratch slots and no hidden
        # debug argument. Keep the compiled module alive for the launch handle.
        launcher = compiled.run
        if (
            type(launcher).__module__ == "triton.backends.metax.driver"
            and type(launcher).__name__ == "MacaLauncher"
            and triton.__version__ == "3.6.0"
            and getattr(launcher, "_debug_enabled", None) is False
            and getattr(launcher, "num_ctas", None) == 1
            and getattr(launcher, "global_scratch_size", None) == 0
            and getattr(launcher, "profile_scratch_size", None) == 0
            and callable(getattr(launcher, "launch", None))
        ):
            launch = partial(launcher.launch, *grid)
            prefix = (
                compiled.function,
                None,
                None,
                compiled.packed_metadata,
                None,
                None,
                None,
            )
        else:
            launch, prefix = compiled[grid], ()
        return _Launch(
            page, rope, guard.check, q.get_device(), compiled, launch, prefix, constants
        )


def fused_kimi_k3_mla_key_concat_kv_cache_insert(
    q: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_out: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_block_size: int,
    position_ids: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
) -> None:
    """Rotate Q in place and write the full keys and mapped cache rows."""
    logger.debug("GEMS_METAX FUSED_KIMI_K3_MLA_KEY_CONCAT_KV_CACHE_INSERT")
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError("position_ids and cos_sin_cache must be provided together")
    rope = position_ids is not None
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    if rope:
        tensors += (position_ids, cos_sin_cache)
    plan = getattr(_state, "plan", None)
    if (
        plan is not None
        and type(cache_block_size) is int
        and cache_block_size == plan.page
        and rope == plan.rope
        and _get_device() == plan.device
        and _can_reuse(_fixed_kernel)
        and plan.matches(*tensors)
    ):
        # Rebind all operands, even for matching views on a new allocation.
        addresses = tuple(map(torch.Tensor.data_ptr, tensors))
        if reduce(operator.or_, addresses) % 16 == 0:
            if not rope:
                addresses += (addresses[6], addresses[2])
            stream = _get_stream(plan.device)
            if plan.prefix:
                plan.launch(stream, *plan.prefix, *addresses, *plan.constants)
            else:
                plan.launch(*addresses, *plan.constants, stream=stream)
            return
    _checked_prefill(*tensors[:7], cache_block_size, position_ids, cos_sin_cache)
    if type(cache_block_size) is int and _can_reuse(_fixed_kernel):
        try:
            _state.plan = _prepare(tensors, cache_block_size, rope)
        except Exception:
            # The checked call has already completed its in-place mutation.
            _state.plan = None
            logger.debug("MetaX prefill launch plan unavailable", exc_info=True)
