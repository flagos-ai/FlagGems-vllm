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
"""Statically check the arity of calls between module-private functions.

``pyflakes`` finds undefined names but it cannot see a call that passes too few
arguments to a sibling function in the same module -- exactly the failure that
shipped once as ``TypeError: _make_launcher() missing 1 required positional
argument: 'style'`` and cost a full six-platform rerun.  This checker parses
each file with :mod:`ast`, collects the module-level ``def`` signatures, and
compares them with the calls that name those functions.

Usage::

    python3 tools/check_internal_arity.py [--json] [paths...]

Exit code is 1 when at least one call cannot satisfy the callee signature.
Calls containing ``*args``/``**kwargs`` unpacking are skipped (the arity is only
known at runtime), as are keyword-only calls that pass every required name.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

DEFAULT_PATHS = [
    "src/flaggems_vllm/ops/fused_qk_rmsnorm_rope_gate.py",
    "src/flaggems_vllm/ops/fused_qk_norm_rope.py",
    "src/flaggems_vllm/ops/fused_mla_kv_concat.py",
    "src/flaggems_vllm/runtime/backend/_ascend/ops",
    "src/flaggems_vllm/runtime/backend/_thead/ops",
]


def _signature(node: ast.FunctionDef) -> tuple[list[str], int, set[str]]:
    """Return (positional names, number of required positional, keyword-only names)."""
    args = node.args
    positional = [a.arg for a in args.posonlyargs + args.args]
    required = len(positional) - len(args.defaults)
    kwonly = {a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is None}
    return positional, required, kwonly


def _tuple_arity(node: ast.FunctionDef) -> int | None:
    """Length of the tuple a trivial ``return (a, b, c)`` helper yields."""
    returns = [n for n in ast.walk(node) if isinstance(n, ast.Return)]
    if len(returns) != 1 or returns[0].value is None:
        return None
    value = returns[0].value
    if isinstance(value, (ast.Tuple, ast.List)) and not any(
        isinstance(e, ast.Starred) for e in value.elts
    ):
        return len(value.elts)
    return None


def check_file(path: Path) -> list[dict]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    defs: dict[str, tuple[list[str], int, set[str]]] = {}
    arity: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs[node.name] = _signature(node)
            size = _tuple_arity(node)
            if size is not None:
                arity[node.name] = size

    problems: list[dict] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        sig = defs.get(node.func.id)
        if sig is None:
            continue
        positional, required, kwonly = sig
        star_sizes: list[int] = []
        resolvable = True
        for arg in node.args:
            if not isinstance(arg, ast.Starred):
                continue
            target = arg.value.func if isinstance(arg.value, ast.Call) else arg.value
            if isinstance(target, ast.Name) and target.id in arity:
                star_sizes.append(arity[target.id])
            else:
                resolvable = False
                break
        if not resolvable:
            continue
        if any(k.arg is None for k in node.keywords):
            continue
        supplied_positional = len(node.args) - len(star_sizes) + sum(star_sizes)
        supplied_names = {k.arg for k in node.keywords}
        filled = min(supplied_positional, len(positional))
        missing_positional = required - filled
        if missing_positional <= 0:
            continue
        # A required positional argument can still be passed by name.
        names_missing = positional[filled:required]
        provided = [
            n
            for n in names_missing
            if n in supplied_names or n in kwonly & supplied_names
        ]
        if len(provided) == len(names_missing):
            continue
        problems.append(
            {
                "file": str(path),
                "line": node.lineno,
                "callee": node.func.id,
                "signature": positional,
                "required": required,
                "passed_positional": supplied_positional,
                "passed_keywords": sorted(supplied_names),
                "missing": [n for n in names_missing if n not in supplied_names],
            }
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", default=None)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    paths: list[Path] = []
    for raw in args.paths or DEFAULT_PATHS:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.py")))
        elif p.exists():
            paths.append(p)
        else:
            print(f"skip (missing): {raw}", file=sys.stderr)

    problems: list[dict] = []
    for path in paths:
        problems.extend(check_file(path))

    if args.json:
        print(json.dumps({"files": len(paths), "problems": problems}, indent=2))
    else:
        print(f"checked {len(paths)} file(s)")
        for prob in problems:
            print(
                f"{prob['file']}:{prob['line']}: {prob['callee']}() "
                f"needs {prob['required']} positional, got {prob['passed_positional']} "
                f"(passing {prob['passed_keywords']}); missing {prob['missing']}"
            )
        print("OK" if not problems else f"FAIL ({len(problems)} problem(s))")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
