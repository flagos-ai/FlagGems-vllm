# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the MiniMax M3 cache benchmarks and tests."""

import inspect

NAME = "fused_minimax_m3_qknorm_rope_kv_insert"
HEAD_DIM = 128
ROTARY = 64
EPS = 1e-6


def _adapt_native_cache_abi(fn, kv_cache_dtype):
    """Keep a common 20-argument caller ABI for both vLLM wrappers."""
    parameters = inspect.signature(fn).parameters
    cache_dtype = parameters.get("kv_cache_dtype")
    if cache_dtype is not None:
        if cache_dtype.kind is inspect.Parameter.POSITIONAL_ONLY:
            return fn

        def run(*args):
            return fn(*args[:-1], kv_cache_dtype=args[-1])

        return run

    positional = [
        param
        for param in parameters.values()
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) != 19 or positional[-1].name != "index_q_out":
        raise NotImplementedError("Installed vLLM has an unknown MiniMax cache ABI")
    if kv_cache_dtype not in ("auto", "bfloat16"):
        raise NotImplementedError("Legacy vLLM MiniMax supports only a BF16 cache")

    def run_bf16(*args):
        if args[-1] not in ("auto", "bfloat16"):
            raise NotImplementedError("Legacy vLLM MiniMax supports only a BF16 cache")
        return fn(*args[:-1])

    # The 19-argument BF16 ABI expects [blocks, 2, block, kv_heads, dim].
    # Prepare that view before timing rather than adapting it at each call.
    run_bf16.requires_logical_kv_cache = True
    return run_bf16


def native(device_type="cuda", *, kv_cache_dtype="auto"):
    import torch
    import vllm._custom_ops as ops

    fn = getattr(ops, NAME, None)
    packet = getattr(torch.ops._C, NAME, None)
    if fn is None or packet is None:
        raise NotImplementedError("Installed vLLM has no fused MiniMax op")
    dispatch = "PrivateUse1" if device_type == "musa" else "CUDA"
    if not torch._C._dispatch_has_kernel_for_dispatch_key(f"_C::{NAME}", dispatch):
        raise NotImplementedError(
            f"Installed vLLM has no {dispatch} dispatch for MiniMax"
        )
    return _adapt_native_cache_abi(fn, kv_cache_dtype)


def reference(torch, x, weights, table, pos, heads):
    nq, nkv, niq = heads
    k_end = nq + nkv
    v_end = k_end + nkv
    iq_end = v_end + niq
    cos, sin = table[pos].float().unsqueeze(1).chunk(2, dim=-1)
    out = x.clone()
    for (lo, hi), weight in zip(
        ((0, nq), (nq, k_end), (v_end, iq_end), (iq_end, iq_end + 1)), weights
    ):
        y = x[:, lo:hi].float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS)
        y = y * (1 + weight.float())
        a, b = y[..., :ROTARY].chunk(2, dim=-1)
        out[:, lo:hi] = torch.cat(
            (a * cos - b * sin, b * cos + a * sin, y[..., ROTARY:]), -1
        )
    return out


def make_case(torch, t, block, heads, device, layout, *, native_op=None):
    """Build matching cache storage and select the native ABI's tensor view."""
    native_logical = getattr(native_op, "requires_logical_kv_cache", False)
    nq, nkv, niq = heads
    k_end = nq + nkv
    v_end = k_end + nkv
    iq_end = v_end + niq
    from baseline.minimax_qknorm_rope_cache import separate_inputs

    if nkv != 1 or niq != 1:
        raise ValueError("The paired workload uses KV1 and index-Q1")
    dtype = torch.bfloat16
    data = separate_inputs(
        {"tokens": t, "heads": nq, "block_size": block}, dtype, "cpu"
    )
    weights = [
        data[name]
        for name in ("q_weight", "k_weight", "index_q_weight", "index_k_weight")
    ]
    table, pos = data["cos_sin_cache"], data["positions"]
    src = data["packed"].view(t, iq_end + 1, HEAD_DIM)
    blocks = data["key_cache"].shape[0]
    slots, index_slots = data["slot_mapping"], data["index_slot_mapping"]

    ref = reference(torch, src, weights, table, pos, heads)
    kv_shape = (blocks, 2, block, nkv, HEAD_DIM)
    idx_shape = (blocks, block, HEAD_DIM)
    kv_ref = torch.full(kv_shape, 11, dtype=dtype)
    idx_ref = torch.full(idx_shape, 11, dtype=dtype)
    kv_ref[slots // block, 0, slots % block] = ref[:, nq:k_end]
    kv_ref[slots // block, 1, slots % block] = ref[:, k_end:v_end]
    idx_ref.flatten(0, 1)[index_slots] = ref[:, iq_end]
    q_ref = ref[:, :nq].flatten(1).clone()
    iq_ref = ref[:, v_end:iq_end].flatten(1).clone()
    ref[:, :nq] = src[:, :nq]
    ref[:, v_end:iq_end] = src[:, v_end:iq_end]

    src_gpu = src.flatten(1).to(device)
    wq, wk, wiq, wik = (w.to(device) for w in weights)
    table, pos, slots, index_slots = (
        x.to(device) for x in (table, pos, slots, index_slots)
    )

    def allocate(for_native):
        qkv = src_gpu.clone()
        if layout == "head-major":
            packed = torch.full(
                (blocks, nkv, block, 2 * HEAD_DIM), 11, dtype=dtype, device=device
            )
            logical = packed.view(blocks, nkv, block, 2, HEAD_DIM).permute(
                0, 3, 2, 1, 4
            )
            kv_arg = packed if for_native and not native_logical else logical
        else:
            logical = torch.full(kv_shape, 11, dtype=dtype, device=device)
            kv_arg = logical
        index = torch.full(idx_shape, 11, dtype=dtype, device=device)
        q = torch.empty((t, nq * HEAD_DIM), dtype=dtype, device=device)
        iq = torch.empty((t, niq * HEAD_DIM), dtype=dtype, device=device)
        args = (
            qkv,
            wq,
            wk,
            table,
            pos,
            nq,
            nkv,
            ROTARY,
            EPS,
            wiq,
            wik,
            niq,
            slots,
            index_slots,
            kv_arg,
            index,
            block,
            q,
            iq,
            "auto",
        )
        outputs = (qkv, q, iq, logical, index)
        return args, outputs

    return (
        src_gpu,
        allocate(True),
        allocate(False),
        (ref.flatten(1), q_ref, iq_ref, kv_ref, idx_ref),
    )


def validate(label, outputs, expected):
    import torch

    errors = {}
    for name, actual, ref in zip(
        ("qkv", "q", "index_q", "kv", "index_cache"), outputs, expected
    ):
        actual = actual.cpu()
        torch.testing.assert_close(
            actual,
            ref,
            atol=0.016,
            rtol=0.008,
            msg=lambda msg: f"{label} {name}: {msg}",
        )
        errors[name] = (actual.float() - ref.float()).abs().max().item()
    return errors


def ascend_native():
    """The installed vLLM-Ascend separate-cache API, if available."""
    try:
        from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import (
            minimax_qknorm_rope_cache,
        )
    except (ImportError, OSError, AttributeError):
        return None
    return minimax_qknorm_rope_cache


def metax_native():
    try:
        return native()
    except (ImportError, OSError, AttributeError, NotImplementedError, RuntimeError):
        return None


def mthreads_components(args):
    """Prepare a native-component baseline for the positive-slot M3 workload.

    vLLM-MUSA 0.32 has no MUSA dispatch for the fused M3 op. Its installed
    RMSNorm, RoPE and reshape-and-cache kernels support a composed reference.
    FP32 scratch preserves the norm/RoPE contract. Prepare model constants and
    scratch buffers outside timing, then use the same packed input reset as
    the fused candidate. The caller supplies the logical five-dimensional KV
    layout and distinct nonnegative cache slots from make_case.
    """
    import torch
    import vllm._C  # noqa: F401
    import vllm._custom_ops as ops
    import vllm_musa._C  # noqa: F401

    for name in (
        "_C::rms_norm",
        "_C::rotary_embedding",
        "_C_cache_ops::reshape_and_cache_flash",
    ):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(name, "PrivateUse1"):
            raise NotImplementedError(f"Installed vLLM-MUSA has no {name} dispatch")

    (
        x,
        qw,
        kw,
        cs,
        pos,
        nq,
        nkv,
        _,
        eps,
        iqw,
        ikw,
        niq,
        slots,
        isl,
        kv,
        index,
        _,
        q,
        iq,
        cache_dtype,
    ) = args
    tokens = x.shape[0]
    packed = x.view(tokens, nq + 2 * nkv + niq + 1, HEAD_DIM)
    slices = (
        packed[:, :nq],
        packed[:, nq : nq + nkv],
        packed[:, nq + 2 * nkv : nq + 2 * nkv + niq],
        packed[:, -1:],
    )
    weights = [1.0 + w.float() for w in (qw, kw, iqw, ikw)]
    table = cs.float()
    inputs = [
        torch.empty(s.shape, dtype=torch.float32, device=x.device) for s in slices
    ]
    outputs = [torch.empty_like(tensor) for tensor in inputs]
    scale = torch.ones((), dtype=torch.float32, device=x.device)

    def run():
        for input_, output, src, weight in zip(inputs, outputs, slices, weights):
            input_.copy_(src)
            ops.rms_norm(
                output.view(-1, HEAD_DIM), input_.view(-1, HEAD_DIM), weight, eps
            )
        q_norm, k_norm, iq_norm, ik_norm = outputs
        ops.rotary_embedding(
            pos, q_norm.flatten(1), k_norm.flatten(1), HEAD_DIM, table, True
        )
        ops.rotary_embedding(
            pos, iq_norm.flatten(1), ik_norm.flatten(1), HEAD_DIM, table, True
        )
        q.copy_(q_norm.flatten(1))
        iq.copy_(iq_norm.flatten(1))
        slices[1].copy_(k_norm)
        slices[-1].copy_(ik_norm)
        ops.reshape_and_cache_flash(
            slices[1],
            packed[:, nq + nkv : nq + 2 * nkv],
            kv[:, 0],
            kv[:, 1],
            slots,
            cache_dtype,
            scale,
            scale,
        )
        index.view(-1, HEAD_DIM).index_copy_(0, isl, slices[-1].view(tokens, HEAD_DIM))

    return run
