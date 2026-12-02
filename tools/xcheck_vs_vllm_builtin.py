"""Bit-compare our fused ops against the vLLM install that is on PYTHONPATH.

Our ops are hand-written Triton kernels, so "aligned with vLLM" cannot mean
identical source.  What we can prove is bit-identical *results*: run vLLM's
own kernel and ours on the same inputs and require ``torch.equal``.

Compares (skips whatever the installed vLLM does not expose):

  fused_qk_norm_rope             <-> vllm._custom_ops.fused_qk_norm_rope
  fused_mla_kv_concat            <-> vllm._custom_ops.concat_and_cache_mla_rope_fused
  fused_qk_rmsnorm_rope_gate     <-> vllm.model_executor.layers.fused_qk_norm_rope
                                     .fused_qk_rmsnorm_rope_gate  (0.32+ Triton)


Usage:
    PYTHONPATH=src python tools/xcheck_vs_vllm_builtin.py [--json out.json]
Exit code 0 when every executed case is bit-identical.
"""

import argparse
import json
import sys

import torch

import flaggems_vllm as fg

DEV = "cuda"
_rows = []


def mk(*shape, dt=torch.bfloat16, gain=1.0, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    return (torch.randn(*shape, device=DEV, dtype=torch.float32) * gain).to(dt)


def _ulp(a, b):
    """Max integer distance between the bit patterns (same dtype, same sign)."""
    if a.dtype not in (torch.bfloat16, torch.float16):
        return 0
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)
    return int((ia - ib).abs().max().item())


def check(name, a, b):
    same = torch.equal(a, b)
    delta = (a.float() - b.float()).abs().max().item()
    n_diff = int((a != b).sum().item())
    ulp = _ulp(a, b)
    _rows.append(
        {
            "case": name,
            "bit_exact": bool(same),
            "max_abs": delta,
            "n_diff": n_diff,
            "numel": a.numel(),
            "max_ulp": ulp,
        }
    )
    print(
        f"[{name}] bit_exact={same} max_abs={delta:.3e} n_diff={n_diff}/{a.numel()} max_ulp={ulp}"
    )
    return same


def op2_cases(vops):
    ok = True
    for hd, rd, nq, nk, nv, tokens, neox in [
        (128, 64, 16, 4, 4, 7, True),
        (128, 64, 16, 4, 4, 7, False),
        (128, 128, 16, 4, 4, 5, False),
        (256, 64, 8, 2, 2, 4, False),
    ]:
        torch.manual_seed(hd + rd + tokens)
        qkv = mk(tokens, (nq + nk + nv) * hd, seed=1)
        qw = mk(hd, gain=0.1, seed=2)
        kw = mk(hd, gain=0.1, seed=3)
        cache = mk(256, rd, seed=4)
        pos = torch.randint(0, 256, (tokens,), device=DEV, dtype=torch.int64)
        ref, ours = qkv.clone(), qkv.clone()
        vops.fused_qk_norm_rope(ref, nq, nk, nv, hd, 1e-6, qw, kw, cache, neox, pos)
        fg.fused_qk_norm_rope(ours, nq, nk, nv, hd, 1e-6, qw, kw, cache, neox, pos)
        ok &= check(
            f"op2 hd={hd} rd={rd} nq={nq} nk={nk} nv={nv} T={tokens} neox={neox}",
            ref,
            ours,
        )
    return ok


def op3_cases(vops):
    ok = True
    for tokens, nheads, block, nblocks, neox, kvdt in [
        (9, 16, 16, 8, True, "auto"),
        (9, 16, 16, 8, False, "auto"),
        (1, 128, 16, 4, True, "auto"),
    ]:
        kv_lora, rd = 512, 64
        q_pe = mk(tokens, nheads, rd, seed=11)
        k_pe = mk(tokens, rd, seed=12)
        kv_c = mk(tokens, kv_lora, seed=13)
        cache_cs = mk(256, rd, seed=14)
        pos = torch.randint(0, 256, (tokens,), device=DEV, dtype=torch.int64)
        # unique slots: duplicate slots make the two kernels race on the same entry
        slots = torch.randperm(nblocks * block, device=DEV)[:tokens].to(torch.int64)
        scale = torch.ones(1, device=DEV, dtype=torch.float32)
        args_ref = [
            q_pe.clone(),
            k_pe.clone(),
            kv_c.clone(),
            cache_cs,
            neox,
            slots,
            torch.zeros(nblocks, block, kv_lora + rd, device=DEV, dtype=torch.bfloat16),
            kvdt,
            scale,
        ]
        args_ours = [
            q_pe.clone(),
            k_pe.clone(),
            kv_c.clone(),
            cache_cs,
            neox,
            slots,
            torch.zeros(nblocks, block, kv_lora + rd, device=DEV, dtype=torch.bfloat16),
            kvdt,
            scale,
        ]
        vops.concat_and_cache_mla_rope_fused(pos, *args_ref)
        fg.fused_mla_kv_concat(pos, *args_ours)
        name = f"op3 T={tokens} nq={nheads} block={block} neox={neox} dt={kvdt}"
        same = True
        for i, label in enumerate(["q_pe", "k_pe", "kv_c", "cache"]):
            a = args_ref[0 if i == 0 else (1 if i == 1 else (2 if i == 2 else 6))]
            b = args_ours[0 if i == 0 else (1 if i == 1 else (2 if i == 2 else 6))]
            same &= check(f"{name} [{label}]", a, b)
        ok &= same
    return ok


def op1_cases():
    try:
        from vllm.model_executor.layers.fused_qk_norm_rope import (
            fused_qk_rmsnorm_rope_gate as ref,
        )
    except Exception as exc:  # noqa: BLE001 - older vLLM has no Triton gate
        print(f"[op1] skipped: {type(exc).__name__}: {exc}")
        return True
    ok = True
    for tokens, nq, nkv, hd, rd, mrope, beta in [
        (7, 16, 2, 256, 64, False, 0.0),
        (7, 16, 2, 256, 64, False, 1.0),
        (7, 16, 2, 256, 64, True, 1.0),
        (4, 24, 4, 256, 64, False, 0.0),
    ]:
        qg = mk(tokens, nq * 2 * hd, seed=21)
        k = mk(tokens, nkv * hd, seed=22)
        qw = mk(hd, gain=0.1, seed=23)
        kw = mk(hd, gain=0.1, seed=24)
        cache = mk(256, rd, seed=25)
        base = torch.randint(0, 200, (tokens,), device=DEV, dtype=torch.int64)
        pos = torch.stack((base, base // 2, base // 3)).contiguous() if mrope else base
        section = (11, 11, 10) if mrope else None
        try:
            a = ref(
                qg,
                k,
                qw,
                kw,
                cache,
                pos,
                1e-6,
                nq,
                nkv,
                hd,
                rd,
                mrope_section=section,
                norm_beta=beta,
            )
        except TypeError as exc:
            print(f"[op1] skipped: installed vLLM has an older gate signature ({exc})")
            return True
        b = fg.fused_qk_rmsnorm_rope_gate(
            qg, k, qw, kw, cache, pos, 1e-6, nq, nkv, hd, rd, section, beta
        )
        for i in range(3):
            ok &= check(
                f"op1 T={tokens} nq={nq} nkv={nkv} hd={hd} mrope={mrope} beta={beta} [out{i}]",
                a[i],
                b[i],
            )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()

    import vllm
    from vllm import _custom_ops as vops

    print(
        f"vllm {vllm.__version__}  torch {torch.__version__}  device {torch.cuda.get_device_name(0)}"
    )
    ok = True
    for name, fn in (("op2", op2_cases), ("op3", op3_cases)):
        try:
            ok &= fn(vops)
        except Exception as exc:  # noqa: BLE001
            print(f"[{name}] FAILED to run: {type(exc).__name__}: {exc}")
            ok = False
    ok &= op1_cases()

    bad = [r for r in _rows if not r["bit_exact"]]
    print(f"\n{len(_rows) - len(bad)}/{len(_rows)} comparisons bit-identical")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"rows": _rows, "all_bit_exact": not bad}, fh, indent=2)
    return 0 if ok and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
