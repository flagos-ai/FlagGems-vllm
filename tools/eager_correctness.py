#!/usr/bin/env python3
"""Correctness of the four operators against a pure-torch, eager reference.

The benchmark numbers say how fast we are; this says whether we are right, with
no kernel, no graph and no vLLM in the loop: the reference is written with plain
``torch`` ops executed eagerly, and each case reports ``max_abs`` / ``rel``.

    python3 tools/eager_correctness.py            # all four operators
    python3 tools/eager_correctness.py --op op3   # one of them
    python3 tools/eager_correctness.py --json out.json

It runs on any backend that torch itself runs on, so the same command produces a
comparable row on every vendor card.
"""
from __future__ import annotations

import argparse
import json
import sys

import torch

import flaggems_vllm


def _rot(x, cos, sin, rotary_dim, interleaved):
    """Torch eager RoPE; ``interleaved`` selects GPT-NeoX-style pair layout."""
    head = x[..., :rotary_dim]
    if interleaved:
        x1, x2 = head[..., 0::2], head[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        out = torch.stack((o1, o2), dim=-1).flatten(-2)
    else:
        half = rotary_dim // 2
        x1, x2 = head[..., :half], head[..., half:]
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return torch.cat((out, x[..., rotary_dim:]), dim=-1)


def _rms(x, w, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def _cos_sin(cache, positions, rotary_dim):
    rows = cache[positions.long()]
    return rows[..., : rotary_dim // 2], rows[..., rotary_dim // 2 :]


def _torch_refs():
    """The literal torch references the pytest suite already uses.

    Importing them keeps this tool and ``tests/`` on one definition of "right":
    the references are plain eager torch, no Triton, no vLLM.
    """
    import importlib.util
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mods = {}
    for name, filename in (
        ("op1", "test_fused_qk_rmsnorm_rope_gate.py"),
        ("op2", "test_fused_qk_norm_rope.py"),
        ("op3", "test_fused_mla_kv_concat.py"),
    ):
        path = os.path.join(here, "tests", filename)
        spec = importlib.util.spec_from_file_location(f"_eager_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"_eager_{name}"] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods


def _cmp(out, name, got, want):
    out[name] = (got.float() - want.float()).abs().max().item()


def case_op1(mod):
    args = mod._make_inputs(8, 16, 2, 256, 64, torch.bfloat16)
    got = flaggems_vllm.fused_qk_rmsnorm_rope_gate(*args, 1e-6, 16, 2, 256, 64)
    want = mod.literal_fused_qk_rmsnorm_rope_gate(*args, 1e-6, 16, 2, 256, 64)
    out = {}
    _cmp(out, "q", got[0], want[0])
    _cmp(out, "k", got[1], want[1])
    return out


def case_op2(mod):
    inputs = mod._make_inputs(8, 16, 4, 4, 128, 64, torch.bfloat16, is_neox=True)
    want = mod.literal_fused_qk_norm_rope(*inputs[:5], 1e-6, *inputs[5:])
    got = inputs[0].clone()
    flaggems_vllm.fused_qk_norm_rope(got, *inputs[1:5], 1e-6, *inputs[5:], -1)
    out = {}
    _cmp(out, "qkv", got, want)
    return out


def case_op3(mod):
    inputs = mod._make_inputs(8, dtype=torch.bfloat16, is_neox=False, padded=0)
    want_q, want_k, want_cache = mod.literal_fused_mla_kv_concat(*inputs)
    flaggems_vllm.fused_mla_kv_concat(*inputs)
    out = {}
    _cmp(out, "q_pe", inputs[1], want_q)
    _cmp(out, "k_pe", inputs[2][:, 0, :], want_k)
    _cmp(out, "kv_cache", inputs[7], want_cache)
    return out


def case_op4(mod):
    inputs = mod._make_inputs(8, dtype=torch.bfloat16, quantize_mqa=False)
    want_mqa, want_idx_fp8, want_weights = mod._literal(inputs)
    mod._run(inputs)
    out = {}
    _cmp(out, "mqa_output", inputs[5], want_mqa)
    if want_weights is not None:
        _cmp(out, "idx_weights", inputs[12], want_weights)
    return out


CASES = {"op1": case_op1, "op2": case_op2, "op3": case_op3, "op4": case_op4}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=sorted(CASES), action="append")
    ap.add_argument("--json")
    args = ap.parse_args()
    ops = args.op or sorted(CASES)
    if not torch.cuda.is_available():
        print("no accelerator visible; eager check needs one")
        return 2
    results, bad = {}, 0
    mods = _torch_refs()
    for name in ops:
        try:
            errs = CASES[name](mods[name])
        except Exception as exc:
            import traceback

            results[name] = {
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc().strip().splitlines()[-3:],
            }
            bad += 1
            print(f"{name:4s} ERROR {type(exc).__name__}: {str(exc)[:120]}")
            continue
        results[name] = errs
        worst = max(errs.values())
        verdict = "ok" if worst <= 2e-2 else "MISMATCH"
        if verdict != "ok":
            bad += 1
        print(
            f"{name:4s} {verdict:9s} "
            + "  ".join(f"{k}={v:.4g}" for k, v in errs.items())
        )
    payload = {
        "device": str(flaggems_vllm.device),
        "vendor": str(flaggems_vllm.vendor_name),
        "torch": torch.__version__,
        "results": results,
    }
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"wrote {args.json}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
