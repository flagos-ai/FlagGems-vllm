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

"""Check that tests and benchmarks do not bypass flaggems_vllm dispatch.

Ported from FlagGems ``tools/ci_checks/check_direct_ops_imports.py`` and
adapted to incremental diff checking (matching ``check_api_logs.py`` and
``check_no_vllm_import.py``): no legacy allowlist is used, so direct imports
are disallowed by default.

Forbidden patterns under the scanned directories:
- Static imports of ``flaggems_vllm.ops`` (or submodules) and
  ``flaggems_vllm.runtime.backend._<vendor>`` (or submodules).
- Model implementation packages below ``flaggems_vllm.models.<model_or_common>``.
- Dynamic imports (``import_module``, ``importlib.import_module``,
  ``__import__``, ``find_spec``, ``importlib.util.find_spec``, ``find_loader``,
  ``pkgutil.find_loader``, including simple import aliases) targeting those
  same module paths via string literals, tracked string variables, f-strings,
  string concatenation, or ``package=`` arguments.

With ``--base`` (and optional ``--head``), only import statements whose line
span overlaps an added line relative to ``--base`` are flagged, so existing
unmodified imports do not block unrelated PRs. Without ``--base``, every file
under the scanned directories is checked strictly.

A deliberate wiring test can opt out with ``# noqa: flaggems_vllm_dispatch``
on any line of the import statement.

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
PACKAGES = ("ops", "deprecated")
BACKEND_ROOT = "flaggems_vllm.runtime.backend"
MODULE_RE = re.compile(
    r"^flaggems_vllm\.(?:ops|runtime\.backend\._[^.]*|"
    r"models\.[^.]+\.(?:[^.]+\.)?ops)(?:\.|$)"
)
PREFIX_RE = re.compile(r"^flaggems_vllm\.(?:ops\.|runtime\.backend\._)")
NOQA_RE = re.compile(r"#\s*noqa:.*flaggems_vllm_dispatch", re.IGNORECASE)

DYNAMIC_IMPORT_FUNCS = frozenset(
    {
        "__import__",
        "importlib.import_module",
        "importlib.util.find_spec",
        "pkgutil.find_loader",
    }
)
DYNAMIC_IMPORT_FROM = {
    "importlib": frozenset({"import_module"}),
    "importlib.util": frozenset({"find_spec"}),
    "pkgutil": frozenset({"find_loader"}),
}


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


def _dotted_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _is_forbidden_module(name: str | None) -> bool:
    return bool(name) and bool(MODULE_RE.match(name))


def _is_forbidden_prefix(prefix: str) -> bool:
    return bool(MODULE_RE.match(prefix.rstrip("."))) or bool(PREFIX_RE.match(prefix))


def _collect_dynamic_import_aliases(tree: ast.AST) -> tuple[set[str], dict[str, str]]:
    """Return (direct_func_aliases, module_aliases) for dynamic import helpers."""
    func_aliases: set[str] = {"__import__", *DYNAMIC_IMPORT_FUNCS}
    module_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("importlib", "importlib.util", "pkgutil"):
                    local = alias.asname or alias.name
                    module_aliases[local] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mod = node.module or ""
            allowed = DYNAMIC_IMPORT_FROM.get(mod)
            if allowed:
                for alias in node.names:
                    if alias.name in allowed:
                        func_aliases.add(alias.asname or alias.name)
    return func_aliases, module_aliases


def _resolve_dynamic_func(
    call_func: ast.AST, func_aliases: set[str], module_aliases: dict[str, str]
) -> str | None:
    dotted = _dotted_name(call_func)
    if dotted is None:
        return None
    if dotted in func_aliases:
        return dotted
    for local, canonical in module_aliases.items():
        prefix = f"{local}."
        if dotted.startswith(prefix):
            resolved = f"{canonical}.{dotted[len(prefix):]}"
            if resolved in DYNAMIC_IMPORT_FUNCS:
                return resolved
    return None


def _collect_forbidden_string_vars(tree: ast.AST) -> dict[str, str]:
    """Track simple variable bindings to forbidden module strings."""
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        value: ast.AST | None = None
        targets: list[str] = []
        if isinstance(node, ast.Assign):
            value = node.value
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            value = node.value
            targets = [node.target.id]
        if value is None or not targets:
            continue
        hit = _extract_forbidden_target(value, found)
        if hit is not None:
            for name in targets:
                found[name] = hit
    return found


def _extract_forbidden_target(node: ast.AST, string_vars: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if _is_forbidden_module(node.value):
            return node.value
    elif isinstance(node, ast.Name) and node.id in string_vars:
        return string_vars[node.id]
    elif isinstance(node, ast.JoinedStr):
        prefix_parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                prefix_parts.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                if isinstance(value.value, ast.Name) and value.value.id in string_vars:
                    return string_vars[value.value.id]
                break
            else:
                break
        prefix = "".join(prefix_parts)
        if _is_forbidden_prefix(prefix):
            return prefix
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_forbidden_target(node.left, string_vars)
        if left is not None:
            return left
        prefix = _literal_prefix(node)
        if prefix and _is_forbidden_prefix(prefix):
            return prefix
    return None


def _literal_prefix(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _literal_prefix(node.left)
        if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
            return left + _literal_prefix(node.right)
        return left
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                break
        return "".join(parts)
    return ""


def _dynamic_import_target(node: ast.Call, string_vars: dict[str, str]) -> str | None:
    """Return forbidden module target referenced by a dynamic import call."""
    candidates: list[ast.AST] = []
    if node.args:
        candidates.append(node.args[0])
    if len(node.args) >= 2:
        candidates.append(node.args[1])
    for kw in node.keywords:
        if kw.arg in ("name", "package"):
            candidates.append(kw.value)
    for arg in candidates:
        hit = _extract_forbidden_target(arg, string_vars)
        if hit is not None:
            return hit
    return None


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
    func_aliases, module_aliases = _collect_dynamic_import_aliases(tree)
    string_vars = _collect_forbidden_string_vars(tree)
    violations: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        names: list[str] = []
        via: str | None = None
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and _is_forbidden_module(module):
                names = [alias.name for alias in node.names]
            elif node.level == 0 and module == "flaggems_vllm":
                names = [a.name for a in node.names if a.name in PACKAGES]
            elif node.level == 0 and module.startswith("flaggems_vllm.models."):
                names = [
                    a.name
                    for a in node.names
                    if _is_forbidden_module(f"{module}.{a.name}")
                ]
            elif node.level == 0 and module == BACKEND_ROOT:
                names = [a.name for a in node.names if a.name.startswith("_")]
            else:
                continue
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names if _is_forbidden_module(a.name)]
            if not names:
                continue
        elif isinstance(node, ast.Call):
            via = _resolve_dynamic_func(node.func, func_aliases, module_aliases)
            if via is None:
                continue
            target = _dynamic_import_target(node, string_vars)
            if target is None:
                continue
            names = [target]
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
            if via is not None:
                violations.append(
                    (node.lineno, f"{via}({name!r})", lines[node.lineno - 1])
                )
            else:
                violations.append((node.lineno, name, lines[node.lineno - 1]))
    violations.sort(key=lambda item: (item[0], item[1]))
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Check tests/benchmarks for direct or dynamic imports from "
            "generic, backend or model implementation packages."
        )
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
            f"::error file={path.as_posix()},line={lineno}::'{name}' bypasses "
            "backend dispatch, use flaggems_vllm.<op> or "
            "flaggems_vllm.models.<model_or_common>.<op> instead",
            file=sys.stderr,
        )
        print(f"    {src_line.strip()}", file=sys.stderr)

    if violations:
        print(
            f"\n{len(violations)} violation(s).\n"
            "Import operators from flaggems_vllm or flaggems_vllm.models.<model_or_common> "
            "to use backend overrides.",
            file=sys.stderr,
        )
        return 1

    mode = "incremental" if args.base else "full"
    print(f"check_direct_ops_imports: OK ({mode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
