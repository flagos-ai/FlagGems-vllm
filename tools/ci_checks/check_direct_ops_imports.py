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

Ported from FlagGems ``tools/ci_checks/check_direct_ops_imports.py``.
Importing from ``flaggems_vllm.ops`` bypasses backend override dispatch bound
on ``flaggems_vllm.<op>``.

Pre-existing violations live in ``tools/ci_checks/direct_imports_allowlist.txt``
(generated with ``--write-allowlist``). New direct imports fail the check, and
stale allowlist entries must be removed. A deliberate wiring test can opt out
with ``# noqa: flaggems_vllm_dispatch`` on any line of the import.

Exit codes:
  0 - all checks pass
  1 - violations or stale allowlist entries found
  2 - script internal error
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

TESTS_DIR = Path("tests")
ALLOWLIST = Path(__file__).with_name("direct_imports_allowlist.txt")
PACKAGES = ("ops",)
MODULE_RE = re.compile(r"flaggems_vllm\.(%s)(\.|$)" % "|".join(PACKAGES))
NOQA_RE = re.compile(r"#\s*noqa:.*flaggems_vllm_dispatch", re.IGNORECASE)


def _scan_file(path: Path) -> list[tuple[int, str, str]]:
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
        span = lines[node.lineno - 1 : node.end_lineno]
        if any(NOQA_RE.search(line) for line in span):
            continue
        for name in names:
            violations.append((node.lineno, name, lines[node.lineno - 1]))
    return violations


def _read_allowlist() -> set[str]:
    if not ALLOWLIST.exists():
        return set()
    return {
        line.strip()
        for line in ALLOWLIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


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
        "--write-allowlist",
        action="store_true",
        help="rewrite the allowlist with the current violations",
    )
    args = parser.parse_args()

    scan_dirs = [Path(args.tests_dir)]
    if args.benchmark_dir is not None:
        scan_dirs.append(Path(args.benchmark_dir))
    found: dict[str, tuple[Path, int, str, str]] = {}

    for scan_dir in scan_dirs:
        if not scan_dir.exists():
            continue
        for path in sorted(scan_dir.rglob("*.py")):
            for lineno, name, src_line in _scan_file(path):
                found.setdefault(
                    f"{path.as_posix()}::{name}", (path, lineno, name, src_line)
                )

    if args.write_allowlist:
        header = (
            "# Imports from flaggems_vllm.ops submodules that tests and benchmarks\n"
            "# still need. Format: <file>::<name>.\n"
            "# Export the name through flaggems_vllm and delete the line; do not add new ones.\n"
        )
        ALLOWLIST.write_text(
            header + "".join(f"{k}\n" for k in sorted(found)), encoding="utf-8"
        )
        print(f"Wrote {len(found)} entries to {ALLOWLIST}")
        return 0

    allowed = _read_allowlist()
    new = [found[k] for k in sorted(found) if k not in allowed]
    stale = sorted(k for k in allowed if k not in found)

    for path, lineno, name, src_line in new:
        print(
            f"::error file={path.as_posix()},line={lineno}::'{name}' is imported from "
            "flaggems_vllm.ops, use flaggems_vllm.<name> instead",
            file=sys.stderr,
        )
        print(f"    {src_line.strip()}", file=sys.stderr)
    for key in stale:
        print(
            f"::error::stale entry, delete it from {ALLOWLIST.name}: {key}",
            file=sys.stderr,
        )
    if new or stale:
        print(
            f"\n{len(new)} violation(s), {len(stale)} stale allowlist entry(ies).\n"
            "Tests must reference operators via flaggems_vllm.<name>; this bypasses\n"
            "backend overrides otherwise.",
            file=sys.stderr,
        )
        return 1
    print(f"check_direct_ops_imports: OK ({len(allowed)} allowlisted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
