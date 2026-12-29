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

"""Run fault-isolated A100 screening per target file and summarize failures."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
_RUN_CI_TARGETS_SPEC = importlib.util.spec_from_file_location(
    "run_ci_targets", TOOLS_DIR / "run_ci_targets.py"
)
assert _RUN_CI_TARGETS_SPEC is not None and _RUN_CI_TARGETS_SPEC.loader is not None
_run_ci_targets = importlib.util.module_from_spec(_RUN_CI_TARGETS_SPEC)
_RUN_CI_TARGETS_SPEC.loader.exec_module(_run_ci_targets)

apply_policy = _run_ci_targets.apply_policy
load_policy = _run_ci_targets.load_policy
load_targets = _run_ci_targets.load_targets
validate_target = _run_ci_targets.validate_target

FAILURE_STATUSES = frozenset({"failed", "collection_error", "timeout", "crashed"})
MAX_SAMPLE_FAILURES = 5
MAX_MESSAGE_CHARS = 240


def _compact_text(text: str, limit: int = MAX_MESSAGE_CHARS) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    joined = " | ".join(lines) if lines else ""
    if len(joined) > limit:
        return joined[: limit - 3] + "..."
    return joined


def _tail_line(stdout: str, stderr: str) -> str:
    for stream in (stderr, stdout):
        lines = [line.strip() for line in stream.splitlines() if line.strip()]
        if lines:
            return _compact_text(" | ".join(lines[-3:]))
    return ""


def build_pytest_args(target: str, kind: str, test_mode: str) -> list[str]:
    """Build pytest arguments for a single functional test or benchmark file."""
    if kind == "benchmarks":
        return [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--level",
            "core",
            "--warmup",
            "1",
            "--iter",
            "1",
            target,
        ]
    args = [sys.executable, "-m", "pytest", "-q"]
    if test_mode in ("quick", "first_param"):
        args.append("--quick")
    if test_mode == "first_param":
        args.append("--first-parameter-only")
    args.append(target)
    return args


def parse_junit_report(xml_path: Path) -> dict[str, Any] | None:
    """Extract counts and sample failures from a pytest JUnit XML file."""
    if not xml_path.is_file():
        return None
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return None

    suites = (
        list(root.findall("testsuite"))
        if root.tag == "testsuites"
        else ([root] if root.tag == "testsuite" else [])
    )
    if not suites:
        return None

    total = 0
    errors = 0
    failures = 0
    skipped = 0
    sample_failures: list[dict[str, str]] = []

    for suite in suites:
        total += int(suite.attrib.get("tests", 0))
        errors += int(suite.attrib.get("errors", 0))
        failures += int(suite.attrib.get("failures", 0))
        skipped += int(suite.attrib.get("skipped", 0))
        for case in suite.findall("testcase"):
            for tag in ("failure", "error"):
                elem = case.find(tag)
                if elem is None or len(sample_failures) >= MAX_SAMPLE_FAILURES:
                    continue
                node_name = case.attrib.get("name", "<unknown>")
                classname = case.attrib.get("classname", "")
                test_id = f"{classname}::{node_name}" if classname else node_name
                msg = _compact_text(elem.attrib.get("message") or (elem.text or ""))
                sample_failures.append({"test": test_id, "kind": tag, "message": msg})

    passed = max(0, total - errors - failures - skipped)
    return {
        "counts": {
            "total": total,
            "passed": passed,
            "failed": failures,
            "errors": errors,
            "skipped": skipped,
        },
        "failures": sample_failures,
    }


def classify_result(
    returncode: int | None,
    timed_out: bool,
    parsed: dict[str, Any] | None,
    stdout: str,
    stderr: str,
) -> tuple[str, dict[str, int], list[dict[str, str]]]:
    """Classify the outcome of a single pytest file invocation."""
    empty_counts = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    if timed_out:
        return (
            "timeout",
            empty_counts,
            [{"test": "<timeout>", "kind": "timeout", "message": "Timed out"}],
        )

    counts = parsed["counts"] if parsed else empty_counts
    failures = list(parsed["failures"]) if parsed else []

    if returncode == 0:
        if counts["total"] > 0 and counts["passed"] == 0 and counts["skipped"] > 0:
            return "skipped", counts, failures
        return "passed", counts, failures

    if returncode == 5:
        return "skipped", counts, failures

    if parsed is None:
        msg = _tail_line(stdout, stderr) or f"pytest exited with code {returncode}"
        return (
            "crashed",
            counts,
            [{"test": "<process>", "kind": "crash", "message": msg}],
        )

    if counts["errors"] > 0 and counts["passed"] == 0 and counts["failed"] == 0:
        if not failures:
            msg = _tail_line(stdout, stderr) or f"collection exited {returncode}"
            failures.append({"test": "<collection>", "kind": "error", "message": msg})
        return "collection_error", counts, failures

    if not failures:
        msg = _tail_line(stdout, stderr) or f"pytest exited with code {returncode}"
        failures.append({"test": "<pytest>", "kind": "failure", "message": msg})
    return "failed", counts, failures


def run_single_target(
    repo_root: Path,
    target: str,
    kind: str,
    test_mode: str,
    file_timeout: int,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one test or benchmark file in an isolated pytest subprocess."""
    cmd = build_pytest_args(target, kind, test_mode)
    if dry_run:
        return {
            "kind": kind,
            "file": target,
            "status": "passed",
            "returncode": 0,
            "duration_s": 0.0,
            "counts": {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "errors": 0,
                "skipped": 0,
            },
            "failures": [],
            "command": cmd,
        }

    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp_dir:
        xml_path = Path(tmp_dir) / "junit.xml"
        full_cmd = [*cmd[:-1], f"--junitxml={xml_path}", cmd[-1]]
        timed_out = False
        stdout = ""
        stderr = ""
        returncode: int | None = None
        try:
            proc = subprocess.run(
                full_cmd,
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=file_timeout,
            )
            returncode = proc.returncode
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = (
                exc.stdout.decode(errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode(errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )

        parsed = parse_junit_report(xml_path)

    duration_s = round(time.monotonic() - start, 2)
    status, counts, failures = classify_result(
        returncode, timed_out, parsed, stdout, stderr
    )
    return {
        "kind": kind,
        "file": target,
        "status": status,
        "returncode": returncode,
        "duration_s": duration_s,
        "counts": counts,
        "failures": failures,
    }


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    file_counts = {
        "total": len(records),
        "passed": 0,
        "skipped": 0,
        "failed": 0,
        "collection_error": 0,
        "timeout": 0,
        "crashed": 0,
    }
    case_counts = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    failed_files = []

    for rec in records:
        status = rec["status"]
        file_counts[status] = file_counts.get(status, 0) + 1
        for key in case_counts:
            case_counts[key] += rec.get("counts", {}).get(key, 0)
        if status in FAILURE_STATUSES:
            failed_files.append(rec)

    failed_files.sort(key=lambda r: (r.get("kind", ""), r.get("file", "")))
    return {
        "file_counts": file_counts,
        "case_counts": case_counts,
        "failed_files": failed_files,
        "has_failures": bool(failed_files),
    }


def render_markdown_report(title: str, records: list[dict[str, Any]]) -> str:
    """Render a concise Markdown screening summary with failed files and errors."""
    summary = _aggregate_records(records)
    fc = summary["file_counts"]
    cc = summary["case_counts"]

    lines = [
        f"## {title}",
        "",
        "| Metric | Passed | Failed | Collection Error | Timeout | Crashed | Skipped | Total |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Files | {fc['passed']} | {fc['failed']} | {fc['collection_error']} | "
            f"{fc['timeout']} | {fc['crashed']} | {fc['skipped']} | {fc['total']} |"
        ),
        (
            f"| Test cases | {cc['passed']} | {cc['failed']} | {cc['errors']} | "
            f"- | - | {cc['skipped']} | {cc['total']} |"
        ),
        "",
    ]

    failed_files = summary["failed_files"]
    if not failed_files:
        lines.append("All screened files passed or skipped without errors.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            f"### Failed / Errored Files ({len(failed_files)})",
            "",
            "| Kind | File | Status | Passed | Failed | Errors | Skipped | Time (s) | First Error |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for rec in failed_files:
        counts = rec.get("counts", {})
        first_msg = (
            rec["failures"][0]["message"] if rec.get("failures") else "-"
        ).replace("|", "\\|")
        lines.append(
            f"| `{rec.get('kind', '')}` | `{rec['file']}` | `{rec['status']}` | "
            f"{counts.get('passed', 0)} | {counts.get('failed', 0)} | "
            f"{counts.get('errors', 0)} | {counts.get('skipped', 0)} | "
            f"{rec.get('duration_s', 0)} | {first_msg} |"
        )

    lines.extend(["", "### Sample Failure Details", ""])
    for rec in failed_files:
        failures = rec.get("failures") or []
        if not failures:
            continue
        lines.append(
            f"<details><summary><code>{rec['file']}</code> ({rec['status']})</summary>\n"
        )
        for item in failures:
            lines.append(f"- `{item['test']}` (`{item['kind']}`): {item['message']}")
        lines.append("\n</details>\n")

    return "\n".join(lines) + "\n"


def summarize_directory(input_dir: Path, output_dir: Path, fail_on_errors: bool) -> int:
    """Combine shard JSON files under input_dir into Markdown and JSON reports."""
    shard_paths = sorted(input_dir.rglob("*.json"))
    all_records: list[dict[str, Any]] = []
    for path in shard_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        all_records.extend(payload.get("records", []))

    summary = _aggregate_records(all_records)
    markdown = render_markdown_report("A100 Operator Screening Report", all_records)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_json = output_dir / "a100-screen-report.json"
    report_md = output_dir / "a100-screen-report.md"
    report_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "shard_files": [p.name for p in shard_paths],
                **summary,
                "records": all_records,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    report_md.write_text(markdown, encoding="utf-8")
    print(markdown, end="", flush=True)
    return 1 if (fail_on_errors and summary["has_failures"]) else 0


def run_shard(args: argparse.Namespace) -> int:
    raw_targets = args.targets_json or os.environ.get(args.targets_env)
    if raw_targets is None:
        raise ValueError(f"environment variable {args.targets_env!r} is not set")

    requested = load_targets(raw_targets)
    for kind, values in requested.items():
        requested[kind] = [
            validate_target(args.repo_root, target, kind) for target in values
        ]

    policy = load_policy(args.capabilities, args.backend)
    targets = apply_policy(requested, policy)

    records: list[dict[str, Any]] = []
    work_items = [("tests", target) for target in targets["tests"]] + [
        ("benchmarks", target) for target in targets["benchmarks"]
    ]

    total = len(work_items)
    for idx, (kind, target) in enumerate(work_items, start=1):
        rec = run_single_target(
            repo_root=args.repo_root,
            target=target,
            kind=kind,
            test_mode=args.test_mode,
            file_timeout=args.file_timeout,
            dry_run=args.dry_run,
        )
        records.append(rec)
        counts = rec["counts"]
        detail = (
            f" — {rec['failures'][0]['message']}"
            if rec["status"] in FAILURE_STATUSES and rec.get("failures")
            else ""
        )
        print(
            f"[{idx}/{total}] {rec['status'].upper()} {target} "
            f"(passed={counts['passed']}, failed={counts['failed']}, "
            f"errors={counts['errors']}, skipped={counts['skipped']}, "
            f"{rec['duration_s']}s){detail}",
            flush=True,
        )

    summary = _aggregate_records(records)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "shard_label": args.shard_label,
                "backend": args.backend,
                "test_mode": args.test_mode,
                **summary,
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    markdown = render_markdown_report(f"A100 Screening ({args.shard_label})", records)
    if args.summary_out:
        summary_path = Path(args.summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(markdown, encoding="utf-8")

    return 1 if (not args.allow_failures and summary["has_failures"]) else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--backend", default="nvidia-cuda133")
    parser.add_argument(
        "--capabilities",
        type=Path,
        default=Path(".github/backend-capabilities.json"),
    )
    parser.add_argument("--targets-env", default="CI_TARGETS_JSON")
    parser.add_argument("--targets-json", default="")
    parser.add_argument(
        "--test-mode",
        choices=("quick", "first_param", "full"),
        default="quick",
    )
    parser.add_argument("--file-timeout", type=int, default=600)
    parser.add_argument("--shard-label", default="shard-0")
    parser.add_argument("--output", default="a100-results/shard-0.json")
    parser.add_argument("--summary-out", default="")
    parser.add_argument("--allow-failures", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("a100-summary"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.summarize is not None:
        return summarize_directory(
            args.summarize,
            args.output_dir,
            fail_on_errors=not args.allow_failures,
        )
    return run_shard(args)


if __name__ == "__main__":
    raise SystemExit(main())
