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

"""Static check forbidding vllm imports or calls under src/.

Operator and runtime code under ``src/`` must remain independent of ``vllm``
so FlagGems-vllm never introduces reverse dependencies on vLLM internals.
When ``--base`` is passed, only lines added or modified in the diff are
checked, preventing regressions without failing on legacy backlog.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

DYNAMIC_IMPORT_FUNCS = frozenset(
    {
        "__import__",
        "import_module",
        "importlib.import_module",
        "find_spec",
        "importlib.util.find_spec",
        "find_loader",
        "pkgutil.find_loader",
    }
)


def _is_vllm_module(name: str | None) -> bool:
    return bool(name) and (name == "vllm" or name.startswith("vllm."))


def _dotted_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _collect_vllm_string_vars(tree: ast.AST) -> dict[str, str]:
    """Track simple variable bindings to 'vllm' / 'vllm.*' module strings."""
    found: dict[str, str] = {}

    def first_vllm_str(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _is_vllm_module(node.value):
                return node.value
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                hit = first_vllm_str(elt)
                if hit is not None:
                    return hit
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.value is not None:
            hit = first_vllm_str(node.value)
            if hit is not None:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        found[target.id] = hit
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            hit = first_vllm_str(node.value)
            if hit is not None and isinstance(node.target, ast.Name):
                found[node.target.id] = hit
    return found


def _arg_looks_like_vllm(node: ast.AST, string_vars: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if _is_vllm_module(node.value):
            return node.value
    elif isinstance(node, ast.Name) and node.id in string_vars:
        return string_vars[node.id]
    elif isinstance(node, ast.JoinedStr):
        literal_prefix = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                literal_prefix.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                if isinstance(value.value, ast.Name) and value.value.id in string_vars:
                    return string_vars[value.value.id]
                break
            else:
                break
        prefix = "".join(literal_prefix)
        if _is_vllm_module(prefix.rstrip(".")):
            return prefix
    return None


def _collect_vllm_aliases(tree: ast.AST) -> set[str]:
    aliases: set[str] = {"vllm"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if _is_vllm_module(item.name):
                    aliases.add(item.asname or item.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if _is_vllm_module(node.module):
                for item in node.names:
                    if item.name != "*":
                        aliases.add(item.asname or item.name)
    return aliases


def _node_touches_lines(node: ast.AST, only_lines: set[int] | None) -> bool:
    if only_lines is None:
        return True
    start = getattr(node, "lineno", None)
    if start is None:
        return False
    end = getattr(node, "end_lineno", None) or start
    return any(line in only_lines for line in range(start, end + 1))


def added_lines(path: Path, base: str, head: str | None, repo_root: Path) -> set[int]:
    """Line numbers added relative to base; head=None diffs against working tree."""
    rev = f"{base}..{head}" if head else base
    proc = subprocess.run(
        ["git", "diff", "-U0", "--no-color", rev, "--", path.as_posix()],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    lines: set[int] = set()
    for match in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", proc.stdout, re.M):
        start = int(match.group(1))
        count = int(match.group(2) if match.group(2) is not None else 1)
        lines.update(range(start, start + count))
    return lines


def check_file(path: Path, only_lines: set[int] | None = None) -> list[str]:
    """Return violation messages for vllm imports/calls in a Python file."""
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"{path.as_posix()}:{exc.lineno}: cannot parse ({exc.msg})"]

    aliases = _collect_vllm_aliases(tree)
    string_vars = _collect_vllm_string_vars(tree)
    call_func_nodes = {
        node.func for node in ast.walk(tree) if isinstance(node, ast.Call)
    }
    violations: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()

    def record(lineno: int, message: str) -> None:
        key = (lineno, message)
        if key not in seen:
            seen.add(key)
            violations.append(key)

    for node in ast.walk(tree):
        if not _node_touches_lines(node, only_lines):
            continue

        if isinstance(node, ast.Import):
            for item in node.names:
                if _is_vllm_module(item.name):
                    record(
                        node.lineno,
                        f"{path.as_posix()}:{node.lineno}: "
                        f"forbidden vllm import 'import {item.name}' under src/",
                    )
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if _is_vllm_module(node.module):
                record(
                    node.lineno,
                    f"{path.as_posix()}:{node.lineno}: "
                    f"forbidden vllm import 'from {node.module} import ...' under src/",
                )
        elif isinstance(node, ast.Call):
            func_name = _dotted_name(node.func)
            if func_name in DYNAMIC_IMPORT_FUNCS:
                target_arg = node.args[0] if node.args else None
                if target_arg is None:
                    for kw in node.keywords:
                        if kw.arg == "name":
                            target_arg = kw.value
                            break
                if target_arg is not None:
                    mod_name = _arg_looks_like_vllm(target_arg, string_vars)
                    if mod_name is not None:
                        record(
                            node.lineno,
                            f"{path.as_posix()}:{node.lineno}: "
                            f"forbidden dynamic vllm import {func_name}({mod_name!r}) under src/",
                        )
            elif func_name is not None:
                root_name = func_name.split(".")[0]
                if root_name in aliases:
                    record(
                        node.lineno,
                        f"{path.as_posix()}:{node.lineno}: "
                        f"forbidden vllm call {func_name}() under src/",
                    )
        elif isinstance(node, ast.Attribute) and node not in call_func_nodes:
            attr_name = _dotted_name(node)
            if attr_name is not None and attr_name.split(".")[0] in aliases:
                if only_lines is None or node.lineno in only_lines:
                    record(
                        node.lineno,
                        f"{path.as_posix()}:{node.lineno}: "
                        f"forbidden vllm reference '{attr_name}' under src/",
                    )

    violations.sort(key=lambda item: (item[0], item[1]))
    return [msg for _, msg in violations]


def in_scope(path: Path, repo_root: Path | None = None) -> bool:
    """Return True if path is a Python file under src/."""
    if path.suffix != ".py":
        return False
    posix = path.as_posix()
    if repo_root is not None:
        try:
            posix = path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            pass
    return posix.startswith("src/") or "/src/" in posix


def default_files(root: Path) -> list[Path]:
    src_dir = root / "src"
    if not src_dir.is_dir():
        return []
    return sorted(p.relative_to(root) for p in src_dir.rglob("*.py") if p.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="files to check (default: all Python files under src/)",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--base",
        help="only report violations on lines added between this git ref and --head",
    )
    parser.add_argument(
        "--head",
        help="head ref for --base (default: the working tree)",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="report violations but exit 0",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if args.paths:
        files = []
        for path in args.paths:
            candidate = path if path.is_absolute() else root / path
            if candidate.is_file() and in_scope(candidate, root):
                files.append(candidate.relative_to(root))
    else:
        files = default_files(root)

    problems: list[str] = []
    for rel_path in files:
        full_path = root / rel_path
        only = added_lines(rel_path, args.base, args.head, root) if args.base else None
        if only is not None and not only:
            continue
        problems.extend(check_file(full_path, only))

    for line in problems:
        print(f"::error::{line}")
    print(f"checked {len(files)} file(s), {len(problems)} violation(s)")
    if problems and not args.warn_only:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
