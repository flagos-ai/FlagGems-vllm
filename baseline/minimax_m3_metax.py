# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared MiniMax MetaX BF16 workload; native cache uses a packed head-major ABI."""

NAME = "fused_minimax_m3_qknorm_rope_kv_insert"
HEAD_DIM = 128
ROTARY = 64
EPS = 1e-6


def native():
    import torch
    import vllm._custom_ops as ops

    fn = getattr(ops, NAME, None)
    packet = getattr(torch.ops._C, NAME, None)
    if fn is None or packet is None:
        raise NotImplementedError("Installed vLLM has no fused MiniMax op")
    if not torch._C._dispatch_has_kernel_for_dispatch_key(f"_C::{NAME}", "CUDA"):
        raise NotImplementedError("Installed vLLM has no CUDA dispatch for MiniMax")
    return fn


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


def make_case(torch, t, block, heads, device, layout):
    nq, nkv, niq = heads
    k_end = nq + nkv
    v_end = k_end + nkv
    iq_end = v_end + niq
    gen = torch.Generator().manual_seed(1)
    dtype = torch.bfloat16
    weights = [
        torch.randn(HEAD_DIM, generator=gen, dtype=dtype) * 0.1 for _ in range(4)
    ]
    freq = (5_000_000.0 ** (torch.arange(0, ROTARY, 2).float() / ROTARY)).reciprocal()
    phase = torch.outer(torch.arange(4096).float(), freq)
    table = torch.cat((phase.cos(), phase.sin()), -1).to(dtype)
    pos = torch.randint(4096, (t,), generator=gen)
    src = torch.randn(t, iq_end + 1, HEAD_DIM, generator=gen, dtype=dtype)
    blocks = (t + block - 1) // block + 1
    slots = torch.randperm(blocks * block, generator=gen)[:t]
    index_slots = slots.roll(1)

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
            kv_arg = packed if for_native else logical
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
