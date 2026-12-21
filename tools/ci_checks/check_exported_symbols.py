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

"""Check that exported symbols are declared in conf/operators.yaml.

Ported from FlagGems ``tools/ci_checks/check_exported_symbols.py``.
Unlike ``check_exported_ops_registered.py`` (which only inspects the literal
``__all__ = [...]`` in ``src/flaggems_vllm/ops/__init__.py``), this check
covers:
  - ``src/flaggems_vllm/__init__.py``
  - ``src/flaggems_vllm/ops/__init__.py``
  - every ``src/flaggems_vllm/runtime/backend/**/ops/__init__.py``

and handles ``__all__ = [...]``, ``__all__ += [...]``, ``__all__.extend(...)``
and ``__all__.append("x")``.

Pre-existing unregistered exports are carried in:
  - ``tools/ci_checks/unregistered_exports_baseline.txt`` (shared with
    ``check_exported_ops_registered.py``)
  - ``tools/ci_checks/exported_symbols_baseline.txt`` (additional backend
    exports not yet registered in ``conf/operators.yaml``, format
    ``<path>::<name>``)

Exit codes:
  0 - all checks pass
  1 - rule violations or stale baseline entries found
  2 - script internal error
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import yaml

SRC = Path("src/flaggems_vllm")
OPERATORS_YAML = Path("conf/operators.yaml")
SHARED_BASELINE = Path("tools/ci_checks/unregistered_exports_baseline.txt")
BACKEND_BASELINE = Path("tools/ci_checks/exported_symbols_baseline.txt")

MAIN_INIT = SRC / "__init__.py"
GENERIC_INITS = [
    MAIN_INIT,
    SRC / "ops" / "__init__.py",
]
BACKEND_ROOT = SRC / "runtime" / "backend"

# ``__all__ = ["*"]`` in a backend package means "everything in the module".
WILDCARD = "*"

# Public, non-operator API that flaggems_vllm itself is allowed to export.
PUBLIC_API = {
    "disable_symm_mem",
    "enable_symm_mem",
    "use_symm_mem",
}


def load_yaml_ids() -> set[str]:
    if not OPERATORS_YAML.exists():
        raise FileNotFoundError(f"Cannot find {OPERATORS_YAML}")
    data = yaml.safe_load(OPERATORS_YAML.read_text(encoding="utf-8")) or {}
    return {op["id"] for op in data.get("ops", []) if "id" in op}


def load_lines(path: Path) -> set[str]:
    if not path.exists():
        return set()
    entries = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            entries.add(line)
    return entries


def collect_inits() -> list[Path]:
    """Generic operator packages plus every backend ops/ package."""
    inits = [p for p in GENERIC_INITS if p.exists()]
    if BACKEND_ROOT.exists():
        inits += sorted(BACKEND_ROOT.glob("**/ops/__init__.py"))
    return inits


def _str_elements(node: ast.AST) -> list[str]:
    if isinstance(node, (ast.List, ast.Tuple)):
        return [
            e.value
            for e in node.elts
            if isinstance(e, ast.Constant) and isinstance(e.value, str)
        ]
    return []


def read_all(path: Path) -> list[tuple[str, int]]:
    """Return (name, line) for every literal name added to ``__all__``.

    Handles ``__all__ = [...]``, ``__all__ += [...]``, ``__all__.extend([...])``
    and ``__all__.append("x")``, including inside ``if``/``try`` blocks.
    """
    names: list[tuple[str, int]] = []
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        values: list[str] = []
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            values = _str_elements(node.value)
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
        ):
            values = _str_elements(node.value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "__all__"
            and node.args
        ):
            arg = node.args[0]
            if node.func.attr == "extend":
                values = _str_elements(arg)
            elif node.func.attr == "append" and isinstance(arg, ast.Constant):
                values = [arg.value] if isinstance(arg.value, str) else []
        names += [(v, node.lineno) for v in values]
    return names


def find_unregistered(
    ids: set[str], shared_baseline: set[str]
) -> dict[str, tuple[Path, str, int]]:
    found: dict[str, tuple[Path, str, int]] = {}
    for init in collect_inits():
        allowed = ids | shared_baseline | {WILDCARD}
        if init == MAIN_INIT:
            allowed |= PUBLIC_API
        for name, line in read_all(init):
            if name not in allowed:
                key = f"{init.as_posix()}::{name}"
                found.setdefault(key, (init, name, line))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="rewrite exported_symbols_baseline.txt with current unregistered exports",
    )
    args = parser.parse_args()

    try:
        ids = load_yaml_ids()
        shared = load_lines(SHARED_BASELINE)
        found = find_unregistered(ids, shared)
    except (OSError, yaml.YAMLError, SyntaxError, KeyError) as exc:
        print(f"::error::check_exported_symbols failed: {exc}", file=sys.stderr)
        return 2

    if args.update_baseline:
        header = (
            "# Exported symbols in __all__ (including backend ops/__init__.py) that\n"
            "# are not yet registered in conf/operators.yaml and not listed in\n"
            "# unregistered_exports_baseline.txt. Format: <path>::<name>.\n"
            "# Do not add new entries; register new operators in conf/operators.yaml.\n"
        )
        content = header + "".join(f"{k}\n" for k in sorted(found))
        BACKEND_BASELINE.write_text(content, encoding="utf-8")
        print(f"Wrote {len(found)} entries to {BACKEND_BASELINE}")
        return 0

    baseline = load_lines(BACKEND_BASELINE)
    violations = [found[k] for k in sorted(found) if k not in baseline]
    stale = sorted(k for k in baseline if k not in found)

    for init, name, line in violations:
        print(
            f"::error file={init.as_posix()},line={line}::'{name}' is exported in "
            "__all__ but is not an id in conf/operators.yaml"
        )
    for key in stale:
        print(f"::error::stale entry, delete it from {BACKEND_BASELINE.name}: {key}")
    if violations or stale:
        print(
            f"\n{len(violations)} violation(s), {len(stale)} stale baseline entry(ies). "
            "Register the operator in conf/operators.yaml, or stop exporting the symbol."
        )
        return 1
    print(
        f"check_exported_symbols: OK "
        f"({len(collect_inits())} __init__.py files, {len(baseline)} baseline entries)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
