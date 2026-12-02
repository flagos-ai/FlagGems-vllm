#!/usr/bin/env python3
"""Aggregate repeated benchmark runs into a per-point median report.

Motivation: on shared development boxes (PPU-ZW810Q in particular) a single
benchmark run can contain one-off slow samples for a handful of shapes -- a
JIT/cache or scheduler hiccup adds ~3-10x to that shape only. Reporting the
minimum across points is therefore fragile: the same binary can pass or fail
depending on which shape got hit. The acceptance protocol is

    run the same benchmark command N>=3 times, take the per-point median,
    then apply the usual `vs_base >= 0.9` judgement on the medians.

This tool implements the aggregation half. It reuses ``report_coverage.parse_log``
so the row parsing (dtype section headers, result-table rows) stays in one place.

Usage:
    python3 tools/bench_repeat_median.py thead/logs/rep1.log thead/logs/rep2.log \
        thead/logs/rep3.log --out-md thead/reports/ppu-bench-median.md

Exit code is 0 when every median point is >= ``--min-speedup`` and every point
is present in all runs; otherwise 1. Use it as a gate for chip acceptance.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_coverage import parse_log  # noqa: E402


def collect(paths):
    """Return {(op, dtype, shape): [(vs_base, source), ...]} and run names."""
    points = {}
    for path in paths:
        rows, _diag, _unmatched, _errors = parse_log(Path(path))
        for row in rows:
            key = (row["op"], row["dtype"], row["shape"])
            points.setdefault(key, []).append(
                (row["vs_base"], row.get("source", "nv-baseline"))
            )
    return points


VENDOR_SOURCE = "vendor-native"


def summarize(points, min_speedup, vendor_min_speedup=1.0):
    per_op = {}
    unstable = []
    missing = []
    for (op, dtype, shape), samples in sorted(points.items()):
        values = [v for v, _s in samples]
        source = samples[0][1]
        line = vendor_min_speedup if source == VENDOR_SOURCE else min_speedup
        median = statistics.median(values)
        spread = max(values) / min(values) if min(values) > 0 else float("inf")
        entry = per_op.setdefault(
            op,
            {"n": 0, "min": float("inf"), "max": 0.0, "below": 0, "points": []},
        )
        entry["n"] += 1
        entry["min"] = min(entry["min"], median)
        entry["max"] = max(entry["max"], median)
        if median < line:
            entry["below"] += 1
        entry["points"].append(
            {
                "dtype": dtype,
                "shape": shape,
                "median": median,
                "source": source,
                "line": line,
            }
        )
        if spread > 1.5:
            unstable.append(
                {
                    "op": op,
                    "dtype": dtype,
                    "shape": shape,
                    "spread": spread,
                    "values": values,
                }
            )
        if len(values) < len(_RUNS):
            missing.append(
                {"op": op, "dtype": dtype, "shape": shape, "runs": len(values)}
            )
    return per_op, unstable, missing


_RUNS = []


def to_markdown(
    per_op, unstable, missing, runs, min_speedup, skipped=None, vendor_min_speedup=1.0
):
    lines = [
        "# Repeated benchmark runs: per-point median",
        "",
        f"- runs: {len(runs)} ({', '.join(Path(r).name for r in runs)})",
        f"- judgement: per-point median of `vs_base`; line = {min_speedup} "
        f"(nv-baseline) / {vendor_min_speedup} (vendor-native, i.e. not slower than the vendor)",
        "",
        "| operator | points | min | max | below line |",
        "| --- | --- | --- | --- | --- |",
    ]
    for op, e in sorted(per_op.items()):
        lines.append(
            f"| `{op}` | {e['n']} | {e['min']:.3f} | {e['max']:.3f} | {e['below']} |"
        )
    if skipped:
        lines += [
            "",
            "## operators excluded from the gate (`--skip-op`)",
            "",
            "| operator | points | min | max |",
            "| --- | --- | --- | --- |",
        ]
        for op, e in sorted(skipped.items()):
            lines.append(f"| `{op}` | {e['n']} | {e['min']:.3f} | {e['max']:.3f} |")
        lines.append("")
    lines += ["", "## points whose run-to-run spread exceeds 1.5x", ""]
    if unstable:
        lines += [
            "| operator | dtype | shape | spread | values |",
            "| --- | --- | --- | --- | --- |",
        ]
        for u in unstable:
            vals = ", ".join(f"{v:.3f}" for v in u["values"])
            shape = u["shape"].replace("|", "\\|")
            lines.append(
                f"| `{u['op']}` | {u['dtype']} | `{shape}` | {u['spread']:.2f}x | {vals} |"
            )
    else:
        lines.append("(none)")
    if missing:
        lines += ["", "## points missing from some runs", ""]
        for m in missing:
            lines.append(f"- `{m['op']}` {m['dtype']} `{m['shape']}`: {m['runs']} runs")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+", help="benchmark logs, one per repeat run")
    parser.add_argument(
        "--skip-op",
        action="append",
        default=[],
        metavar="OP",
        help="operator excluded from the gate (reported but not judged); e.g. "
        "--skip-op <op> while it has no native baseline",
    )
    parser.add_argument("--min-speedup", type=float, default=0.95)
    parser.add_argument(
        "--min-speedup-vendor",
        type=float,
        default=1.0,
        help="line for points measured against the vendor's own kernel "
        "(source=vendor-native): ours must not be slower",
    )
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    global _RUNS
    _RUNS = args.logs
    points = collect(args.logs)
    per_op, unstable, missing = summarize(
        points, args.min_speedup, args.min_speedup_vendor
    )
    skipped = {op: e for op, e in per_op.items() if op in set(args.skip_op)}
    for op in skipped:
        del per_op[op]
    unstable = [u for u in unstable if u["op"] not in skipped]
    missing = [m for m in missing if m["op"] not in skipped]
    md = to_markdown(
        per_op,
        unstable,
        missing,
        args.logs,
        args.min_speedup,
        skipped,
        args.min_speedup_vendor,
    )
    print(md)
    if args.out_md:
        Path(args.out_md).write_text(md + "\n")
    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(
                {
                    "runs": args.logs,
                    "min_speedup": args.min_speedup,
                    "min_speedup_vendor": args.min_speedup_vendor,
                    "operators": per_op,
                    "unstable": unstable,
                    "missing": missing,
                },
                indent=2,
            )
            + "\n"
        )
    failed = any(e["below"] for e in per_op.values()) or bool(missing)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
