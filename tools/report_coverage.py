#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Coverage report for the PDF acceptance metrics of a benchmark run.

The PDF (关键算子测试能力建设-测试文档) defines the acceptance metric as

    speedup = (base_ms / latency_gems) / factor,   speedup >= 0.95

where ``base_ms`` comes from a collected NV baseline JSON (``--base-data``) and
``factor = gems_chip / cuda`` is picked per baseline record bottleneck unit.
This script turns one backend's benchmark logs + that baseline JSON into a
coverage table, so every new chip is judged with the same checklist:

    shapes   -- every baseline (op, shape) appears in this run
    dtypes   -- every baseline dtype (bf16/fp16) appears in this run
    matched  -- no ``[vs Base][未匹配]`` line (baseline lookup succeeded)
    factor   -- every compared record resolved a scaling factor (unit known)
    line     -- min(speedup) over all records >= --min-speedup

It also checks the baseline JSON itself for the fields the PDF requires
(``native_api`` per operator, ``config`` + ``latency_ms`` per record).

Usage::

    python3 tools/report_coverage.py \
        --base-data nvidia/reports/20261107/op_vllm_perf_baseline_h100_all4_fp16.json \
        --logs 'thead/logs/20261107-final-bench-*.log' \
        --out-md coverage.md --out-json coverage.json

Exit code is 0 when every operator passes every check, 1 otherwise (so it can
gate a chip bring-up in CI).
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

# ``[vs Base] <op> shape=... base=0.006704ms gems=0.003760ms factor=0.818645 vs_base=2.178``
# (diagnostic line, printed once per shape signature, before the per-dtype tables)
_COMPARED = re.compile(
    r"\[vs Base\] (?P<op>[A-Za-z0-9_]+) shape=(?P<shape>.+?) "
    r"base=(?P<base>[0-9.]+)ms gems=(?P<gems>[0-9.]+)ms "
    r"factor=(?P<factor>[0-9.]+|None) vs_base=(?P<vs>-?[0-9.]+)"
    r"(?:\s+source=(?P<source>[\w-]+))?"
)

# Row-level acceptance line per baseline source: a vendor-native baseline is the
# chip vendor's own kernel on this very card, so the bar is "not slower than the
# vendor" (>= 1.0). The NV baseline is a cross-chip extrapolation, so 0.95.
VENDOR_SOURCE = "vendor-native"
_UNMATCHED = re.compile(r"\[vs Base\]\[未匹配\] (?P<reason>.+)$")
# ``-op dtype=torch.bfloat16 err=<<<...>>>`` (input build failure)
_BUILD_ERROR = re.compile(r"dtype=(?P<dtype>torch\.[a-z0-9_]+) err=<<<(?P<err>.*)>>>")
_DTYPE = re.compile(r"dtype=(?P<dtype>torch\.[a-z0-9_]+)")
# ``Operator: <op>  Performance Test (dtype=torch.bfloat16, mode=kernel,level=core)``
_SECTION = re.compile(
    r"Operator: (?P<op>[A-Za-z0-9_]+)\s+Performance Test \(dtype=(?P<dtype>torch\.[a-z0-9_]+)"
)
# result row: ``SUCCESS  N/A  0.002760  N/A  6.586  [torch.Size([...]), ...]``
_ROW_MIN_PARTS = 5


def _norm_dtype(name: str) -> str:
    return name.replace("torch.", "")


def parse_log(path: Path):
    """Parse one benchmark log.

    Returns ``(rows, diagnostics, unmatched, build_errors)`` where ``rows`` are
    the per-dtype result-table rows (dtype comes from the section header) and
    ``diagnostics`` are the ``[vs Base]`` lines (used for factor/unmatched
    accounting, since they carry ``factor`` but not dtype).
    """
    rows = []
    diagnostics = []
    unmatched = []
    build_errors = []
    op = None
    dtype = None
    source_by_point = {}
    for line in path.read_text(errors="ignore").splitlines():
        sec = _SECTION.search(line)
        if sec:
            op = sec.group("op")
            dtype = _norm_dtype(sec.group("dtype"))
            continue

        m = _COMPARED.search(line)
        if m:
            _shape = m.group("shape").strip()
            _source = m.group("source") or "nv-baseline"
            source_by_point[(m.group("op"), _shape)] = _source
            diagnostics.append(
                {
                    "op": m.group("op"),
                    "shape": _shape,
                    "source": _source,
                    "factor": (
                        None
                        if m.group("factor") == "None"
                        else float(m.group("factor"))
                    ),
                    "vs_base": float(m.group("vs")),
                }
            )
            continue

        m = _UNMATCHED.search(line)
        if m:
            unmatched.append(m.group("reason").strip())
            continue

        m = _BUILD_ERROR.search(line)
        if m:
            build_errors.append(
                {
                    "dtype": _norm_dtype(m.group("dtype")),
                    "err": m.group("err").strip(),
                }
            )
            continue

        if op is None or "[" not in line or "torch.Size" not in line:
            continue
        parts = [p.strip() for p in line.split("  ") if p.strip()]
        if len(parts) < _ROW_MIN_PARTS:
            continue
        status = parts[0]
        if not status.isupper():
            continue
        detail = parts[-1]
        if not detail.startswith(("[", "(")):
            continue
        gems = parts[2]
        vs = parts[-2]
        try:
            gems_ms = float(gems)
            vs_base = float(vs)
        except ValueError:
            continue
        rows.append(
            {
                "op": op,
                "dtype": dtype,
                "shape": detail,
                "source": source_by_point.get((op, detail), "nv-baseline"),
                "gems_ms": gems_ms,
                "vs_base": vs_base,
                "status": status,
            }
        )
    return rows, diagnostics, unmatched, build_errors


UNSUPPORTED_PREFIX = "baseline row is marked unsupported:"


def _is_unsupported_record(rec: dict) -> bool:
    status = rec.get("status")
    if isinstance(status, str) and status.lower() == "unsupported":
        return True
    return bool(rec.get("reason")) and rec.get("latency_ms") is None


#: The benchmark harness resolves an unset ``--base-data`` to this directory,
#: one file per operator (``<op>_h100.json``).  Coverage follows the same rule
#: so a lane needs no extra configuration beyond ``coverage_gate``.
BASE_DATA_DIR = Path(__file__).resolve().parent.parent / "benchmark" / "base_data"


def _baseline_files(directory: Path):
    files = sorted(directory.glob("*_h100.json"))
    if not files:
        raise FileNotFoundError(f"no *_h100.json baseline under {directory}")
    return files


def load_baseline_dir(directory: Path):
    """Merge the per-operator baselines the harness would pick up itself."""
    data = {}
    for path in _baseline_files(directory):
        payload = json.loads(path.read_text())
        for key, value in payload.items():
            if key.startswith("_"):
                data.setdefault(key, value)
            elif key not in data:
                data[key] = value
    return data, _summarise(data)


def load_baseline(path: Path):
    if path.is_dir():
        return load_baseline_dir(path)
    data = json.loads(path.read_text())
    return data, _summarise(data)


def _summarise(data):
    ops = {}
    for op, block in data.items():
        if op.startswith("_") or not isinstance(block, dict):
            continue
        shapes = block.get("shapes") or {}
        dtypes = Counter()
        records = 0
        scorable = 0
        unsupported = 0
        missing_config = 0
        missing_latency = 0
        for _sig, per_dtype in shapes.items():
            for dtype, rec in per_dtype.items():
                if not isinstance(rec, dict):
                    continue
                records += 1
                dtypes[_norm_dtype(dtype)] += 1
                if not rec.get("config"):
                    missing_config += 1
                # A row the reference chip marked unsupported has no latency
                # on purpose: it is out of scope for like-for-like comparison,
                # so it must not count as a missing measurement.
                if rec.get("latency_ms") is None:
                    if _is_unsupported_record(rec):
                        unsupported += 1
                    else:
                        missing_latency += 1
                else:
                    scorable += 1
        ops[op] = {
            "native_api": block.get("native_api"),
            "shapes": len(shapes),
            "scorable_shapes": len(
                {
                    sig
                    for sig, per_dtype in shapes.items()
                    if any(
                        isinstance(rec, dict) and rec.get("latency_ms") is not None
                        for rec in per_dtype.values()
                    )
                }
            ),
            "records": records,
            "scorable": scorable,
            "unsupported": unsupported,
            "dtypes": dict(dtypes),
            "missing_config": missing_config,
            "missing_latency": missing_latency,
        }
    return ops


def scan_logs(patterns):
    paths = []
    for pattern in patterns:
        paths.extend(sorted(glob.glob(pattern)))
    seen = {}
    for path in paths:
        p = Path(path)
        if p.name in seen:
            continue
        seen[p.name] = p
    return list(seen.values())


def coverage(
    base_path,
    log_patterns,
    min_speedup: float,
    reference_run: bool = False,
    skip_ops=(),
    vendor_min_speedup: float = 1.0,
    only_ops=(),
):
    base_path = Path(base_path) if base_path else BASE_DATA_DIR
    base_data, ops = load_baseline(base_path)
    not_in_baseline = []
    if only_ops:
        # The shipped per-op baselines cover far more operators than any one
        # lane runs, and a lane may also benchmark upstream operators that have
        # no NV baseline yet. Judge the intersection; report the rest instead of
        # silently counting them as covered.
        wanted = list(dict.fromkeys(only_ops))
        not_in_baseline = [name for name in wanted if name not in ops]
        ops = {name: block for name, block in ops.items() if name in set(wanted)}
    logs = scan_logs(log_patterns)
    parsed = [parse_log(log) for log in logs]
    all_diag = [d for _r, diag, _u, _e in parsed for d in diag]
    all_unmatched_raw = [u for _r, _d, unmatched, _e in parsed for u in unmatched]
    # Rows the reference baseline itself marks unsupported are expected skips,
    # not coverage gaps (benchmark/base.py reports them as SKIPPED).
    all_unmatched = [
        u for u in all_unmatched_raw if not u.startswith(UNSUPPORTED_PREFIX)
    ]
    expected_skips = len(all_unmatched_raw) - len(all_unmatched)
    all_build_errors = [e for _r, _d, _u, errs in parsed for e in errs]

    skip_set = set(skip_ops)
    runs = len(parsed)
    # The acceptance protocol is "per-point median across runs" (see
    # docs/execution-spec-4ops.md 3.1), so the gate must aggregate the same way:
    # a single slow outlier in one of three runs must not decide the verdict.
    samples: dict = {}
    for rows, _d, _u, _e in parsed:
        for r in rows:
            samples.setdefault((r["op"], r["shape"], r["dtype"]), []).append(
                (r["vs_base"], r.get("source", "nv-baseline"))
            )
    point_median = {
        key: {"median": median([v for v, _s in vals]), "source": vals[0][1]}
        for key, vals in samples.items()
    }

    rows_out = []
    ok_all = True
    for op, meta in ops.items():
        skipped = op in skip_set
        points = {k: v for k, v in point_median.items() if k[0] == op}
        diag = [d for d in all_diag if d["op"] == op]
        dtypes = sorted({k[2] for k in points if k[2]})
        expected_dtypes = sorted(meta["dtypes"])
        speedups = [p["median"] for p in points.values()]
        below = [
            (k, p["median"], p["source"])
            for k, p in points.items()
            if p["median"]
            < (vendor_min_speedup if p["source"] == VENDOR_SOURCE else min_speedup)
        ]
        missing_factor = [d for d in diag if d["factor"] is None]
        scorable = meta.get("scorable", meta["records"])
        checks = {
            "baseline_native_api": bool(meta["native_api"]),
            "baseline_config_complete": meta["missing_config"] == 0,
            "baseline_latency_complete": meta["missing_latency"] == 0,
            "has_records": bool(points),
            "records_complete": len(points) >= scorable,
            "dtypes_complete": set(expected_dtypes) <= set(dtypes),
            # Every scorable baseline point must be matched on this chip; rows
            # the reference marked unsupported are counted separately.
            "baseline_matched": len(points) >= scorable,
            # On the reference chip the factor is identity (1.0) and the log
            # prints ``factor=None``; that is not a coverage gap.
            "factor_resolved": bool(diag) and (not missing_factor or reference_run),
            "meets_line": bool(speedups) and not below,
        }
        if skipped:
            checks["gate_skipped"] = True
        passed = skipped or all(checks.values())
        ok_all = ok_all and passed
        ordered = sorted(speedups)
        rows_out.append(
            {
                "op": op,
                "below_line": [
                    {"shape": k[1], "dtype": k[2], "median": round(v, 4), "source": src}
                    for k, v, src in below
                ],
                "native_api": meta["native_api"],
                "shapes_expected": meta.get("scorable_shapes", meta["shapes"]),
                "shapes_covered": len({k[1] for k in points}),
                "records_expected": scorable,
                "records": len(points),
                "samples_per_point": runs,
                "dtypes_expected": expected_dtypes,
                "dtypes": dtypes,
                "unmatched": len(all_unmatched),
                "skipped_shapes": expected_skips,
                "baseline_records": meta["records"],
                "baseline_scorable": scorable,
                "baseline_unsupported": meta.get("unsupported", 0),
                "missing_factor": len(missing_factor),
                "build_errors": len(all_build_errors),
                "min_speedup": ordered[0] if ordered else None,
                "med_speedup": median(ordered) if ordered else None,
                "max_speedup": ordered[-1] if ordered else None,
                "checks": checks,
                "passed": passed,
                "skipped": skipped,
            }
        )
    return {
        "base_data": str(base_path),
        "min_speedup": min_speedup,
        "min_speedup_vendor": vendor_min_speedup,
        "reference_run": reference_run,
        "runs": runs,
        "not_in_baseline": not_in_baseline,
        "ops": rows_out,
        "passed": ok_all,
    }


def _fmt(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def to_markdown(report) -> str:
    lines = [
        "# Coverage report",
        "",
        f"- baseline: `{report['base_data']}`",
        f"- acceptance line: speedup >= {report['min_speedup']} (nv-baseline),"
        f" >= {report.get('min_speedup_vendor', report['min_speedup'])} (vendor-native)",
        f"- runs aggregated (per-point median): {report.get('runs', 1)}",
        f"- reference run (factor=1 implied): {report['reference_run']}",
        f"- overall: **{'PASS' if report['passed'] else 'FAIL'}**",
        "",
        "| operator | shapes | records | dtypes | unmatched | factor missing "
        "| build errors | min | med | max | verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["ops"]:
        lines.append(
            "| `{op}` | {sc}/{se} | {rc}/{re} | {dt} | {un} | {mf} | {be} "
            "| {mn} | {md} | {mx} | {vd} |".format(
                op=row["op"],
                sc=row["shapes_covered"],
                se=row["shapes_expected"],
                rc=row["records"],
                re=row["records_expected"],
                dt=",".join(row["dtypes"]) or "-",
                un=row["unmatched"],
                mf=row["missing_factor"],
                be=row["build_errors"],
                mn=_fmt(row["min_speedup"]),
                md=_fmt(row["med_speedup"]),
                mx=_fmt(row["max_speedup"]),
                vd=(
                    "SKIP"
                    if row.get("skipped")
                    else ("PASS" if row["passed"] else "FAIL")
                ),
            )
        )
    failures = [
        (row["op"], name)
        for row in report["ops"]
        for name, value in row["checks"].items()
        if not value
    ]
    missing = report.get("not_in_baseline") or []
    if missing:
        lines += [
            "",
            "Operators in this lane that the baseline directory does not cover "
            "(not judged): " + ", ".join(f"`{name}`" for name in missing),
        ]
    if failures:
        lines += ["", "## Failed checks", ""]
        lines += [f"- `{op}`: {name}" for op, name in failures]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-data",
        default=None,
        help="NV baseline JSON (or a directory of per-op files). Defaults to "
        "benchmark/base_data, the same rule the benchmark harness uses.",
    )
    parser.add_argument(
        "--logs",
        nargs="+",
        required=True,
        help="benchmark log glob(s), e.g. 'thead/logs/*bench*.log'",
    )
    parser.add_argument("--min-speedup", type=float, default=0.95)
    parser.add_argument(
        "--min-speedup-vendor",
        type=float,
        default=1.0,
        help="line for points whose baseline is the chip vendor's own kernel "
        "(source=vendor-native): must not be slower than the vendor",
    )
    parser.add_argument(
        "--skip-op",
        action="append",
        default=[],
        metavar="OP",
        help="operator reported but excluded from the gate (e.g. an operator "
        "with no native baseline on this chip); verdict shows SKIP",
    )
    parser.add_argument(
        "--op",
        action="append",
        default=[],
        metavar="OP",
        help="only judge these operators (repeatable); needed when the baseline "
        "directory covers operators this lane does not run",
    )
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--out-json", default=None)
    parser.add_argument(
        "--reference-run",
        action="store_true",
        help="the run is on the baseline reference chip, so factor=1 is implied",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    report = coverage(
        args.base_data,
        args.logs,
        args.min_speedup,
        args.reference_run,
        vendor_min_speedup=args.min_speedup_vendor,
        skip_ops=args.skip_op,
        only_ops=args.op,
    )
    md = to_markdown(report)
    if args.out_md:
        Path(args.out_md).write_text(md)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    if not args.quiet:
        print(md)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
