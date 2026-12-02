#!/usr/bin/env python3
"""Check that our four fused ops match the upstream vLLM interface.

Runs without importing torch/triton/vllm: both sides are parsed with ``ast`` so
the check works on a CPU-only box and on a vendor node whose import path is
broken.  Point ``--vllm-root`` at the directory that contains the ``vllm``
package (e.g. ``$(python -c 'import vllm,os;print(os.path.dirname(vllm.__file__))')``)
or at a snapshot tree that has the same layout.

    python tools/check_vllm_alignment.py --vllm-root /path/to/site-packages
    python tools/check_vllm_alignment.py --vllm-root ... --json out.json
    python tools/check_vllm_alignment.py --vllm-root ... --strict   # exit 1 on drift

Exit codes: 0 = all pairs aligned (or only optional extras), 1 = drift or a
missing upstream definition, 2 = the snapshot/files could not be read.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# ours (src/flaggems_vllm/ops/<file>.py :: <def>) <-> upstream (vllm/<relpath> :: <def>)
PAIRS = [
    {
        "op": "fused_qk_norm_rope",
        "ours_file": "src/flaggems_vllm/ops/fused_qk_norm_rope.py",
        "ours_def": "fused_qk_norm_rope",
        "vllm_file": "_custom_ops.py",
        "vllm_def": "fused_qk_norm_rope",
    },
    {
        "op": "fused_qk_rmsnorm_rope_gate",
        "ours_file": "src/flaggems_vllm/ops/fused_qk_rmsnorm_rope_gate.py",
        "ours_def": "fused_qk_rmsnorm_rope_gate",
        "vllm_file": "model_executor/layers/fused_qk_norm_rope.py",
        "vllm_def": "fused_qk_rmsnorm_rope_gate",
    },
    {
        "op": "fused_mla_kv_concat",
        "ours_file": "src/flaggems_vllm/ops/fused_mla_kv_concat.py",
        "ours_def": "fused_mla_kv_concat",
        # upstream keeps the historical name for the same signature
        "vllm_file": "_custom_ops.py",
        "vllm_def": "concat_and_cache_mla_rope_fused",
    },
]


def _params(node: ast.FunctionDef) -> dict:
    a = node.args
    positional = [x.arg for x in list(a.posonlyargs) + list(a.args)]
    kwonly = [x.arg for x in a.kwonlyargs]
    n_pos_defaults = len(a.defaults)
    n_kw_defaults = len([d for d in a.kw_defaults if d is not None])
    required_positional = positional[: len(positional) - n_pos_defaults]
    return {
        "positional": positional,
        "kwonly": kwonly,
        "required": required_positional,
        "has_varargs": a.vararg is not None,
        "has_kwargs": a.kwarg is not None,
        "n_defaults": n_pos_defaults,
        "n_kw_defaults": n_kw_defaults,
    }


def _find_def(path: Path, name: str):
    tree = ast.parse(
        path.read_text(encoding="utf-8", errors="replace"), filename=str(path)
    )
    found = None
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            found = node  # keep the last one (module-level redefinition wins at import time)
    return found


def check_pair(pair: dict, vllm_root: Path | None) -> dict:
    res = {"op": pair["op"], "status": "unknown", "errors": []}
    ours_path = REPO / pair["ours_file"]
    if not ours_path.exists():
        res["errors"].append(f"ours missing: {ours_path}")
        res["status"] = "ours-missing"
        return res
    if vllm_root is None:
        res["errors"].append("no --vllm-root given")
        res["status"] = "no-vllm-root"
        return res
    vllm_path = vllm_root / "vllm" / pair["vllm_file"]
    if not vllm_path.exists():
        # tolerate a root that already is the vllm package dir
        alt = vllm_root / pair["vllm_file"]
        if alt.exists():
            vllm_path = alt
        else:
            res["errors"].append(f"upstream file missing: {vllm_path}")
            res["status"] = "upstream-missing"
            return res

    try:
        ours_node = _find_def(ours_path, pair["ours_def"])
        up_node = _find_def(vllm_path, pair["vllm_def"])
    except SyntaxError as exc:  # pragma: no cover - defensive
        res["errors"].append(f"parse error: {exc}")
        res["status"] = "parse-error"
        return res

    if ours_node is None or up_node is None:
        res["errors"].append(
            f"def not found (ours={ours_node is not None}, upstream={up_node is not None})"
        )
        res["status"] = "def-missing"
        return res

    ours, up = _params(ours_node), _params(up_node)
    res.update(
        {
            "ours_file": str(ours_path.relative_to(REPO)),
            "vllm_file": str(vllm_path),
            "vllm_def": pair["vllm_def"],
            "ours": ours,
            "upstream": up,
        }
    )

    up_names = up["positional"]
    our_names = ours["positional"]
    missing = [p for p in up_names if p not in our_names]
    extra = [p for p in our_names if p not in up_names]
    res["missing"] = missing
    res["extra"] = extra
    res["same_order"] = up_names == our_names
    res["same_required"] = up["required"] == ours["required"]

    # Missing *trailing optional* params are real drift too (callers pass them by
    # keyword), so any missing name is reported; only an empty diff is "aligned".
    if not missing and not extra:
        res["status"] = "aligned" if res["same_order"] else "aligned-reordered"
    else:
        res["status"] = "drift"
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--vllm-root",
        type=Path,
        default=None,
        help="directory containing the vllm package (site-packages or a snapshot tree)",
    )
    ap.add_argument(
        "--vllm-version", default="unknown", help="label printed in the report"
    )
    ap.add_argument(
        "--json", type=Path, default=None, help="write machine-readable results here"
    )
    ap.add_argument(
        "--strict", action="store_true", help="exit 1 unless every pair is aligned"
    )
    args = ap.parse_args(argv)

    root = args.vllm_root
    results = []
    bad = 0
    for pair in PAIRS:
        r = check_pair(pair, root)
        results.append(r)
        if r["status"] not in ("aligned", "aligned-reordered"):
            bad += 1

    print(f"vLLM: {args.vllm_version}   root: {root}")
    print(
        f"{'our op':30s} {'status':18s} {'missing upstream params':40s} {'extra (ours only)'}"
    )
    print("-" * 120)
    for r in results:
        print(
            f"{r['op']:30s} {r['status']:18s} "
            f"{','.join(r.get('missing') or []) or '-':40s} "
            f"{','.join(r.get('extra') or []) or '-'}"
        )
        for e in r["errors"]:
            print(f"  ! {e}")

    payload = {
        "vllm_version": args.vllm_version,
        "vllm_root": str(root),
        "results": results,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        print(f"json -> {args.json}")

    aligned = sum(1 for r in results if r["status"].startswith("aligned"))
    print(f"\n{aligned}/{len(results)} aligned, {bad} drifted/missing")
    if args.strict and bad:
        return 1
    return (
        2
        if root is not None
        and aligned == 0
        and all(r["status"].endswith("missing") for r in results)
        else 0
    )


if __name__ == "__main__":
    sys.exit(main())
