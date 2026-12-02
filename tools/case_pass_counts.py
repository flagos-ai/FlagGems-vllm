#!/usr/bin/env python3
"""Per-case pass counts for repeated benchmark runs.

The gate is per case: ``speedup >= 0.95`` when the baseline is the H100 record
(``source=nv-baseline``, already divided by the chip factor) and ``>= 1.0`` when
the baseline is the vendor's own kernel on that card (``source=vendor-native``).
A case is judged on the median of its runs, exactly like the gate.

A run streams each case's ``[vs Base]`` row *before* the section header that
names its dtype (``Operator: <op> Performance Test (dtype=...)``), so the rows
are buffered and attributed to the header that closes them; rows still pending
at EOF belong to the last header seen.  A case is keyed by
``(op, printed shape, dtype, block_size)``: the paged-cache shape carries the
``block_size`` axis (falling back to the ``baseline/<op>.py`` SHAPES column for
that row), which keeps two cases whose printed shape string is identical but
whose ``block_size`` differs -- and folds a repeat of the very same case.

Usage:
  python3 tools/case_pass_counts.py LOG [LOG ...] [--label NAME] [--json OUT]
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
import sys
from functools import lru_cache
from pathlib import Path

PAT = re.compile(
    r"\[vs Base\] (?P<op>\w+) shape=(?P<shape>.+?) base=(?P<base>[0-9.]+)ms "
    r"gems=(?P<gems>[0-9.]+)ms factor=(?P<f>[0-9.]+|None) vs_base=(?P<v>-?[0-9.]+)"
    r"(?:\s+source=(?P<src>[\w-]+))?"
)


DT = re.compile(r"Performance Test \(dtype=(?P<dt>[^,\s]+)")
HDR = re.compile(r"Operator: (?P<op>\w+)\s+Performance Test")
SIZE = re.compile(r"torch\.Size\(\[([0-9,\s]+)\]\)")


def row_block_size(shape):
    """``block_size`` as printed in the paged-cache shape, when it is there."""
    for hit in reversed(SIZE.findall(shape)):  # paged cache: [blocks, bs, dim]
        dims = [int(x) for x in hit.split(",") if x.strip()]
        if len(dims) == 3:
            return dims[1]
    return None


@lru_cache(maxsize=None)
def baseline_block_sizes(op):
    """Ordered ``block_size`` column of ``baseline/<op>.py``'s SHAPES."""
    path = Path(__file__).resolve().parent.parent / "baseline" / f"{op}.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except Exception:
        return ()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(getattr(t, "id", None) == "SHAPES" for t in node.targets):
            continue
        out = []
        for elt in node.value.elts:
            try:
                val = ast.literal_eval(elt)
            except Exception:
                out.append(None)
                continue
            last = val[-1] if isinstance(val, tuple) and val else None
            out.append(last if isinstance(last, int) else None)
        return tuple(out)
    return ()


def segments(lines):
    """Yield ``(op, dtype, rows)``; rows belong to the header that follows them."""
    rows = []
    last = (None, "?")
    for line in lines:
        m = PAT.search(line)
        if m:
            rows.append(m)
            continue
        dm = DT.search(line)
        if not dm:
            continue
        hm = HDR.search(line)
        seg = (hm["op"] if hm else last[0], dm["dt"].replace("torch.", ""))
        if rows:  # the streamed rows of *this* block
            yield seg[0] or rows[0]["op"], seg[1], rows
        rows, last = [], seg
    if rows:  # trailing rows -> last header
        yield last[0] or rows[0]["op"], last[1], rows


def collect(paths):
    runs: dict[tuple[str, str, str, int | None], list[tuple[float, str]]] = {}
    for path in paths:
        seen: set[tuple[str, str, str, int | None]] = set()
        src_by_op: dict[str, str] = {}
        with open(path, errors="ignore") as fh:
            for op, dtype, rows in segments(fh):
                base_bs = baseline_block_sizes(op)
                for i, m in enumerate(rows):
                    shape = m["shape"]
                    bs = row_block_size(shape)
                    if bs is None or (
                        base_bs and bs not in base_bs and i < len(base_bs)
                    ):
                        bs = base_bs[i] if i < len(base_bs) else bs
                    key = (m["op"], shape, dtype, -1 if bs is None else bs)
                    if key in seen:  # a run reports each case once
                        continue
                    seen.add(key)
                    src = m["src"] or src_by_op.setdefault(m["op"], "nv-baseline")
                    src_by_op.setdefault(m["op"], src)
                    runs.setdefault(key, []).append((float(m["v"]), src))
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default=None)
    ap.add_argument("--min-speedup", type=float, default=0.95)
    ap.add_argument("--min-speedup-vendor", type=float, default=1.0)
    args = ap.parse_args(argv)

    runs = collect(args.logs)
    per_op: dict[str, dict] = {}
    for (op, shape, dtype, _bs), obs in sorted(runs.items()):
        med = statistics.median(v for v, _ in obs)
        src = obs[0][1]
        line = args.min_speedup_vendor if src == "vendor-native" else args.min_speedup
        e = per_op.setdefault(op, {"passed": 0, "total": 0, "fails": [], "source": src})
        e["total"] += 1
        if med >= line:
            e["passed"] += 1
        else:
            e["fails"].append(
                {"shape": shape, "dtype": dtype, "median": round(med, 4), "line": line}
            )

    for op, e in sorted(per_op.items()):
        print(
            f"{op:32s} {e['passed']:3d}/{e['total']:3d} passed  (baseline={e['source']})"
        )
        for f in e["fails"]:
            print(
                f"    FAIL {f['dtype']:9s} {f['median']:.3f} < {f['line']}: {f['shape'][:100]}"
            )
    total = sum(e["total"] for e in per_op.values())
    passed = sum(e["passed"] for e in per_op.values())
    print(f"{'TOTAL':32s} {passed:3d}/{total:3d}")
    if args.json:
        json.dump(
            {
                "label": args.label,
                "passed": passed,
                "total": total,
                "operators": per_op,
            },
            open(args.json, "w"),
            indent=1,
        )
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
