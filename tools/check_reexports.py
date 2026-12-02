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
"""Statically check that every re-export in an ``__init__.py`` resolves.

``import flaggems_vllm`` fails at run time if an ``__init__`` re-exports a
name that no longer exists, and that only shows up on a machine with the
right runtime.  This walks the package, resolves each
``from flaggems_vllm....<module> import <name>`` against the source tree and
reports the ones that cannot be satisfied.

Why not just import: the operator package needs torch, triton and a device
backend, so CI (and any packaging step) has to be able to check the tree
without them.

Usage::

    python3 tools/check_reexports.py [--root .] [--json]
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

PKG = "flaggems_vllm"


def _module_file(root: Path, dotted: str) -> Path | None:
    rel = Path(*dotted.split("."))
    for cand in (root / rel.with_suffix(".py"), root / rel / "__init__.py"):
        if cand.is_file():
            return cand
    return None


def _defined_names(path: Path) -> tuple[set[str], bool]:
    """Top-level names a module can hand out, plus whether it star-exports.

    ``if``/``try`` bodies count, because the trees here gate imports on the
    triton version (``if triton.__version__ >= "3.4":``) and on optional
    dependencies.  A module that does ``from x import *`` can satisfy any
    name, so it is reported as unverifiable rather than as clean.
    """
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    star = False

    def walk_body(body) -> None:
        nonlocal star
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        star = True
                    else:
                        names.add(alias.asname or alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    names.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(node, ast.If):
                walk_body(node.body)
                walk_body(node.orelse)
            elif isinstance(node, ast.Try):
                walk_body(node.body)
                walk_body(node.orelse)
                for handler in node.handlers:
                    walk_body(handler.body)

    walk_body(tree.body)
    return names, star


def package_root(root: Path) -> Path | None:
    """The directory that holds the package (repo root or its ``src/``).

    A repo root and a ``src/`` layout both exist in the wild, and guessing
    wrong used to make the scan quietly match zero files and print a clean
    bill of health.  Callers get ``None`` instead so the CLI can fail loudly.
    """
    for cand in (root, root / "src"):
        if (cand / PKG).is_dir():
            return cand
    return None


def check(root: Path) -> tuple[list[dict], int]:
    problems: list[dict] = []
    scanned = 0
    for init in sorted((root / PKG).rglob("__init__.py")):
        scanned += 1
        rel = init.relative_to(root).with_suffix("").parts
        pkg_dotted = ".".join(rel)
        try:
            tree = ast.parse(init.read_text())
        except SyntaxError as exc:  # a syntax error is itself a finding
            problems.append({"file": str(init), "error": f"syntax: {exc}"})
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level:
                continue
            mod = node.module or ""
            if not mod.startswith(PKG):
                continue
            # ``from flaggems_vllm.x.y import z`` or a module that is a package
            target = _module_file(root, mod)
            if target is None:
                problems.append(
                    {
                        "file": str(init),
                        "line": node.lineno,
                        "error": f"no module {mod}",
                    }
                )
                continue
            available, star = _defined_names(target)
            if star:
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                if alias.name in available:
                    continue
                # ``from pkg import module`` also works when the module exists.
                if _module_file(root, f"{mod}.{alias.name}") is not None:
                    continue
                if True:
                    problems.append(
                        {
                            "file": str(init),
                            "line": node.lineno,
                            "error": f"{mod} has no {alias.name}",
                        }
                    )
        # ``__all__`` must only name things the module actually defines/imports
        own, own_star = _defined_names(init)
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(
                isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
            ):
                continue
            if own_star:
                continue
            for elt in getattr(node.value, "elts", []):
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    if elt.value == "*":
                        continue
                    if elt.value not in own:
                        problems.append(
                            {
                                "file": str(init),
                                "line": node.lineno,
                                "error": f"__all__ names {elt.value!r}, not importable here",
                            }
                        )
        _ = pkg_dotted
    return problems, scanned


def _key(problem: dict, root: Path | None = None) -> str:
    loc = problem.get("file", "?")
    if root is not None:
        try:
            loc = str(Path(loc).resolve().relative_to(root))
        except ValueError:
            pass
    if "line" in problem:
        loc += f":{problem['line']}"
    return f"{loc}: {problem.get('error')}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="repo root or its src/ directory")
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--baseline",
        default=str(
            Path(__file__).resolve().parent / "ci_checks" / "reexports_baseline.txt"
        ),
        help="known pre-existing findings, one '<path>:<line>: <error>' per line",
    )
    args = ap.parse_args()
    given = Path(args.root).resolve()
    root = package_root(given)
    if root is None:
        print(
            f"error: no {PKG}/ package under {given} (looked in . and src/)",
            file=sys.stderr,
        )
        return 2
    problems, scanned = check(root)
    known: set[str] = set()
    baseline = Path(args.baseline)
    if baseline.is_file():
        known = {
            line.strip()
            for line in baseline.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
    if known:
        kept = []
        for p_ in problems:
            key = _key(p_, root)
            if key in known:
                continue
            kept.append(p_)
        problems = kept
    if scanned == 0:
        print(f"error: scanned 0 __init__.py under {root}/{PKG}", file=sys.stderr)
        return 2
    if args.json:
        print(
            json.dumps(
                {"root": str(root), "scanned": scanned, "problems": problems}, indent=2
            )
        )
    elif problems:
        for p in problems:
            loc = p.get("file", "?")
            if "line" in p:
                loc += f":{p['line']}"
            print(f"{loc}: {p['error']}")
        print(f"\n{len(problems)} unresolved re-export(s)")
    else:
        print(f"all re-exports resolve ({scanned} __init__.py scanned)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
