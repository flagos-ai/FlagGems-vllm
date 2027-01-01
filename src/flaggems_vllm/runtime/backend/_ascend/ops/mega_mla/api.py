# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import threading
import weakref

import torch

from .ws import MegaMlaWorkspace

HEAD_DIM = 512
HIDDEN_DIM = 5120
Q_LORA_RANK = 1280
SUPPORTED_HEADS = (8, 16, 64)
K_ALIGNMENT = 128


_STATE = threading.local()


def _weight_identity(weights):
    import torch_npu

    identity = []
    for weight in weights:
        try:
            version = weight._version
        except RuntimeError:
            version = None
        identity.append(
            (
                int(weight.data_ptr()),
                tuple(weight.shape),
                weight.dtype,
                int(torch_npu.get_npu_format(weight)),
                version,
            )
        )
    return tuple(identity)


def _cached_workspace(weights, scales, heads, device):
    key = (device.index, heads, _weight_identity((*weights, *scales)))
    cache = getattr(_STATE, "workspaces", None)
    if cache is None:
        cache = _STATE.workspaces = {}

    for stale in [
        k for k, (_, refs) in cache.items() if any(ref() is None for ref in refs)
    ]:
        del cache[stale]
    entry = cache.get(key)
    return (entry[0] if entry is not None else None), key


def clear_caches():
    _STATE.workspaces = {}


def mega_mla(
    hidden_states,
    query_norm_weight,
    kv_norm_weight,
    query_down_proj_weight,
    kv_proj_weight,
    query_up_proj_weight,
    query_down_proj_scale,
    kv_proj_scale,
    query_up_proj_scale,
    k_cache,
    extra_k_cache,
    indices_in_kvcache,
    extra_indices_in_kvcache,
    attn_sink,
    rope_cos,
    rope_sin,
    window_cache_slots,
    *,
    out=None,
    topk_length=None,
    extra_topk_length=None,
    block_table=None,
    extra_block_table=None,
    cu_seqlens_qo=None,
    seqused_q=None,
    cache_seqlens=None,
    extra_cache_seqlens=None,
    sequence_metadata=None,
    return_sequence_metadata=False,
    workspace=None,
):
    weights = (query_down_proj_weight, kv_proj_weight, query_up_proj_weight)
    scales = (query_down_proj_scale, kv_proj_scale, query_up_proj_scale)
    device = hidden_states.device
    t, heads = int(hidden_states.shape[0]), int(attn_sink.shape[-1])
    kw, kc = int(indices_in_kvcache.shape[1]), int(extra_indices_in_kvcache.shape[1])
    if device.type != "npu" or t <= 0 or heads not in SUPPORTED_HEADS:
        raise ValueError("mega_mla needs NPU tensors, tokens > 0 and heads of 8/16/64")
    reuse = sequence_metadata.query_info if sequence_metadata is not None else None
    for name, value, rows, tail, dtype in (
        ("hidden_states", hidden_states, t, (HIDDEN_DIM,), torch.bfloat16),
        ("query_norm_weight", query_norm_weight, 1, (Q_LORA_RANK,), torch.float32),
        ("kv_norm_weight", kv_norm_weight, 1, (HEAD_DIM,), torch.float32),
        ("attn_sink", attn_sink, 1, (heads,), torch.float32),
        ("rope_cos", rope_cos, t, (32,), torch.float32),
        ("rope_sin", rope_sin, t, (32,), torch.float32),
        ("indices_in_kvcache", indices_in_kvcache, t, (kw,), torch.int32),
        ("extra_indices_in_kvcache", extra_indices_in_kvcache, t, (kc,), torch.int32),
        ("window_cache_slots", window_cache_slots, t, (), torch.int32),
        ("out", out, t, (heads, HEAD_DIM), torch.bfloat16),
        ("query_info", reuse, t, (8,), torch.int32),
    ):
        if value is not None and (
            value.shape[0] < rows
            or value.shape[1:] != tail
            or value.dtype != dtype
            or not value.is_contiguous()
            or value.device != device
        ):
            raise ValueError(
                f"{name} must be [{rows}+, {tail}], {dtype}, contiguous, on {device}"
            )
    options = dict(
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        block_table=block_table,
        extra_block_table=extra_block_table,
        cu_seqlens_qo=cu_seqlens_qo,
        seqused_q=seqused_q,
        cache_seqlens=cache_seqlens,
        extra_cache_seqlens=extra_cache_seqlens,
    )
    for name, value in options.items():
        if value is not None and (
            value.dtype != torch.int32
            or not value.is_contiguous()
            or value.device != device
            or min(value.shape) < 1
        ):
            raise ValueError(f"{name} must be a contiguous int32 tensor on {device}")
    if (block_table is None) != (extra_block_table is None):
        raise ValueError("block_table and extra_block_table must be given together")
    for cache in (k_cache, extra_k_cache):
        if (
            cache.shape[2:] != (1, HEAD_DIM)
            or cache.dtype != torch.bfloat16
            or cache.device != device
            or cache.stride()[1:] != (HEAD_DIM, HEAD_DIM, 1)
            or cache.stride()[0] < cache.shape[1] * HEAD_DIM
        ):
            raise ValueError("caches must be [pages, S, 1, 512] bf16, records tight")
    if kw % 64 or kw % k_cache.shape[1] or kc <= 0 or (kw + kc) % K_ALIGNMENT:
        raise ValueError("Kw must be a multiple of 64 and the page size, K % 128 == 0")
    if sequence_metadata is None:
        if cu_seqlens_qo is not None and seqused_q is None:
            options["seqused_q"] = cu_seqlens_qo[1:] - cu_seqlens_qo[:-1]
        elif cu_seqlens_qo is None and seqused_q is not None:
            requests = int(seqused_q.shape[0])
            options["cu_seqlens_qo"] = (
                torch.arange(requests + 1, dtype=torch.int32, device=device)
                * t
                // requests
            )
    if workspace is None:
        workspace, key = _cached_workspace(weights, scales, heads, device)
        if workspace is None:
            workspace = MegaMlaWorkspace(*weights, *scales, heads=heads)
            _STATE.workspaces[key] = (
                workspace,
                [weakref.ref(t) for t in (*weights, *scales)],
            )
    elif workspace.heads != heads or workspace.device != device:
        raise ValueError("workspace heads/device do not match this call")
    return workspace.run(
        hidden_states,
        query_norm_weight,
        kv_norm_weight,
        k_cache,
        extra_k_cache,
        indices_in_kvcache,
        extra_indices_in_kvcache,
        attn_sink,
        rope_cos,
        rope_sin,
        window_cache_slots,
        out=out,
        sequence_metadata=sequence_metadata,
        return_sequence_metadata=return_sequence_metadata,
        **options,
    )
