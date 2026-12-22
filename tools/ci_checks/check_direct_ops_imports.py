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

"""Check that tests and benchmarks do not import ops submodules directly.

Ported from FlagGems ``tools/ci_checks/check_direct_ops_imports.py`` and
adapted to incremental diff checking (matching ``check_api_logs.py`` and
``check_no_vllm_import.py``): no legacy allowlist is used, so direct imports
are disallowed by default.

With ``--base`` (and optional ``--head``), only import statements whose line
span overlaps an added line relative to ``--base`` are flagged, so existing
unmodified imports do not block unrelated PRs. Without ``--base``, every file
under the scanned directories is checked strictly.

A deliberate wiring test can opt out with ``# noqa: flaggems_vllm_dispatch``
on any line of the import.

Exit codes:
  0 - all checks pass
  1 - violations found
  2 - script internal error
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

TESTS_DIR = Path("tests")
PACKAGES = ("ops",)
MODULE_RE = re.compile(r"flaggems_vllm\.(%s)(\.|$)" % "|".join(PACKAGES))
NOQA_RE = re.compile(r"#\s*noqa:.*flaggems_vllm_dispatch", re.IGNORECASE)


def added_lines(path: Path, base: str, head: str | None) -> set[int]:
    """Line numbers added relative to base; head=None compares with working tree."""
    rev = f"{base}...{head}" if head else base
    out = subprocess.run(
        ["git", "diff", "-U0", "--no-color", rev, "--", path.as_posix()],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lines: set[int] = set()
    for match in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", out, re.M):
        start, count = int(match.group(1)), int(match.group(2) or 1)
        lines.update(range(start, start + count))
    return lines


def changed_files(scan_dirs: list[Path], base: str, head: str | None) -> list[Path]:
    """Python files added or modified under scan_dirs relative to base."""
    rev = f"{base}...{head}" if head else base
    cmd = [
        "git",
        "diff",
        "--name-only",
        "--diff-filter=ACMR",
        rev,
        "--",
        *[d.as_posix() for d in scan_dirs],
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [
        Path(line.strip()) for line in out.splitlines() if line.strip().endswith(".py")
    ]


def _scan_file(
    path: Path, only_lines: set[int] | None = None
) -> list[tuple[int, str, str]]:
    if not path.exists():
        return []
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"::warning::Cannot read {path}: {exc}", file=sys.stderr)
        return []
    if "flaggems_vllm" not in source:
        return []
    try:
        tree = ast.parse(source, str(path))
    except SyntaxError as exc:
        print(f"::warning::Cannot parse {path}: {exc}", file=sys.stderr)
        return []

    lines = source.splitlines()
    violations: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and MODULE_RE.match(module):
                names = [alias.name for alias in node.names]
            elif node.level == 0 and module == "flaggems_vllm":
                names = [a.name for a in node.names if a.name in PACKAGES]
            else:
                continue
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names if MODULE_RE.match(a.name)]
        else:
            continue
        end_lineno = node.end_lineno or node.lineno
        if only_lines is not None and only_lines.isdisjoint(
            range(node.lineno, end_lineno + 1)
        ):
            continue
        span = lines[node.lineno - 1 : end_lineno]
        if any(NOQA_RE.search(line) for line in span):
            continue
        for name in names:
            violations.append((node.lineno, name, lines[node.lineno - 1]))
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check tests/benchmarks for direct imports from flaggems_vllm.ops."
    )
    parser.add_argument(
        "--tests-dir",
        default=str(TESTS_DIR),
        help="Root directory of test files (default: tests/)",
    )
    parser.add_argument(
        "--benchmark-dir",
        default=None,
        help="Optional benchmark directory to also scan.",
    )
    parser.add_argument(
        "--base",
        help="Only check import lines added between this git ref and --head.",
    )
    parser.add_argument(
        "--head",
        help="Head ref for --base (default: the working tree).",
    )
    args = parser.parse_args()

    scan_dirs = [Path(args.tests_dir)]
    if args.benchmark_dir is not None:
        scan_dirs.append(Path(args.benchmark_dir))

    violations: list[tuple[Path, int, str, str]] = []
    try:
        if args.base:
            targets = changed_files(scan_dirs, args.base, args.head)
            for path in targets:
                only = added_lines(path, args.base, args.head)
                if not only:
                    continue
                for lineno, name, src_line in _scan_file(path, only):
                    violations.append((path, lineno, name, src_line))
        else:
            for scan_dir in scan_dirs:
                if not scan_dir.exists():
                    continue
                for path in sorted(scan_dir.rglob("*.py")):
                    for lineno, name, src_line in _scan_file(path):
                        violations.append((path, lineno, name, src_line))
    except subprocess.CalledProcessError as exc:
        print(
            f"::error::check_direct_ops_imports git command failed: {exc.stderr}",
            file=sys.stderr,
        )
        return 2

    for path, lineno, name, src_line in violations:
        print(
            f"::error file={path.as_posix()},line={lineno}::'{name}' is imported from "
            "flaggems_vllm.ops, use flaggems_vllm.<name> instead",
            file=sys.stderr,
        )
        print(f"    {src_line.strip()}", file=sys.stderr)

    if violations:
        print(
            f"\n{len(violations)} violation(s).\n"
            "Tests must reference operators via flaggems_vllm.<name>; importing\n"
            "flaggems_vllm.ops directly bypasses backend overrides.",
            file=sys.stderr,
        )
        return 1

    mode = "incremental" if args.base else "full"
    print(f"check_direct_ops_imports: OK ({mode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
