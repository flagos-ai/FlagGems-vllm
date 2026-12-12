# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Hopper sparse attention for the packed logical-index ABI."""
from functools import lru_cache

import torch
import triton


@lru_cache(maxsize=1)
def _kernel():
    try:
        from ._qsa_wgmma import run
    except ImportError:
        # Older Triton distributions do not expose Hopper Gluon primitives.
        return None
    return run


@lru_cache(maxsize=1)
def _fp8_kernel():
    try:
        from ._qsa_fp8 import run
    except ImportError as error:
        if not (error.name or "").startswith("triton.experimental"):
            raise
        return None
    return run


def _compatible(q, k, v, indices, table, request, gate, out):
    if q.ndim != 3 or k.ndim != 4 or v.shape != k.shape or not all(k.shape):
        return False
    n, heads, dim = q.shape
    fp8 = k.dtype == torch.float8_e4m3fn
    gate_dtypes = (torch.bfloat16, torch.float32) if fp8 else (torch.bfloat16,)
    inputs = (q, k, v, indices, table, request, gate)
    if (
        not n
        or dim != 256
        or k.shape[-1] != dim
        or heads == 0
        or heads % k.shape[2]
        or heads // k.shape[2] > 16
        or q.device.type != "cuda"
        or torch.cuda.get_device_capability(q.device) != (9, 0)
        or any(t.device != q.device for t in inputs)
        or q.dtype != torch.bfloat16
        or k.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or v.dtype != k.dtype
        or gate.dtype not in gate_dtypes
        or (fp8 and heads != 8 * k.shape[2])
        or indices.ndim != 2
        or indices.shape[0] != n
        or indices.shape[1] < 2
        or table.ndim != 2
        or not all(table.shape)
        or request.shape != (n,)
        or any(t.dtype != torch.int32 for t in (indices, table, request))
        or any(t.stride(-1) != 1 for t in (q, k, v, indices, table, request))
        or gate.numel() != q.numel()
        or not gate.is_contiguous()
    ):
        return False
    alignment = 16 if fp8 else 8
    if any(
        t.data_ptr() % 16 or any(s % alignment for s in t.stride()[:3]) for t in (k, v)
    ):
        return False
    return out is None or (
        out.shape == q.shape
        and out.device == q.device
        and out.dtype == q.dtype
        and out.stride(-1) == 1
        and all(
            out.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
            for t in inputs
        )
    )


def qsa_sparse_paged_attention(
    q,
    k_cache,
    v_cache,
    logical_indices,
    block_table,
    token_to_req,
    use_prefill_config,
    out=None,
    k_scale=None,
    v_scale=None,
    *,
    output_gate,
):
    """Fuse sparse QK, online softmax, PV and the BF16-boundary output gate."""
    from flaggems_vllm.ops import qsa_sparse_paged_attention as generic
    from flaggems_vllm.runtime import get_heuristic_config

    if _compatible(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        output_gate,
        out,
    ):
        fp8 = k_cache.dtype == torch.float8_e4m3fn
        kernel = _fp8_kernel() if fp8 else _kernel()
        if kernel is not None:
            rows, heads, dim = q.shape
            kv_heads = k_cache.size(2)
            policy = get_heuristic_config("qsa_sparse_paged_attention") or {}
            settings = dict(
                num_rows=rows,
                num_kv_heads=kv_heads,
                use_prefill_config=use_prefill_config,
                is_fp8=fp8,
            )
            splits = policy["NUM_SPLITS"](settings) if "NUM_SPLITS" in policy else 1
            splits = min(splits, triton.cdiv(logical_indices.size(1) - 1, 64))
            if fp8:
                if isinstance(k_scale, (float, int)) and isinstance(
                    v_scale, (float, int)
                ):
                    result = torch.empty_like(q) if out is None else out
                    return kernel(
                        q,
                        k_cache,
                        v_cache,
                        logical_indices,
                        block_table,
                        token_to_req,
                        output_gate.view_as(q),
                        result,
                        splits,
                        use_prefill_config,
                        float(k_scale) * dim**-0.5,
                        float(v_scale),
                    )
            else:
                settings.update(num_splits=splits, group_size=heads // kv_heads)
                tile = (
                    policy["LAUNCH_CONFIG"](settings)[0]
                    if "LAUNCH_CONFIG" in policy
                    else 64
                )
                if splits == 1 or tile in (32, 64, 128):
                    result = torch.empty_like(q) if out is None else out
                    return kernel(
                        q,
                        k_cache,
                        v_cache,
                        logical_indices,
                        block_table,
                        token_to_req,
                        output_gate.view_as(q),
                        result,
                        splits,
                        tile,
                    )
    return generic(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        k_scale,
        v_scale,
        output_gate=output_gate,
    )


__all__ = ["qsa_sparse_paged_attention"]
