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

"""Check that operator implementations follow the API logging convention.

Ported from FlagGems ``tools/ci_checks/check_api_logs.py``.
Scope: only the function named after an operator ID listed in
``conf/operators.yaml`` is checked. Helpers, kernels and other public functions
are not.

Convention:
  1. Each operator source file must import logging and create a logger:
       import logging
       logger = logging.getLogger(__name__)

  2. The operator function must contain a ``logger.debug("<PREFIX> <OP_ID>")``
     call, where ``<OP_ID>`` is the operator ID in uppercase and ``<PREFIX>`` is:
       GEMS                    for generic ops (src/flaggems_vllm/ops)
       GEMS_<VENDOR>           for src/flaggems_vllm/runtime/backend/_<vendor>/ops
       GEMS_<VENDOR>_<MODEL>   for _<vendor>/<model>/ops

     Model defaults use GEMS and model overrides use GEMS_<VENDOR>.
     The message may be a string literal, an f-string, a module-level string
     constant, or built with ``+``, ``%`` or ``.format()``, as long as its
     statically known beginning is ``<PREFIX> <OP_ID>``.

With ``--base``/``--head``, the checker scans changed operator source files,
including grouped modules such as ``FLA``. Only registered functions whose line
span overlaps an added line are checked. Without ``--base``, use ``--operators``
to check specific operator IDs across all implementations.

Exit codes:
  0 - all checks pass (or --warn-only)
  1 - violations found
  2 - script internal error
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

if __package__:
    from .model_paths import MODELS_ROOT, model_backend
else:
    from model_paths import MODELS_ROOT, model_backend

OPERATORS_YAML = Path("conf/operators.yaml")
OPS_DIR = Path("src/flaggems_vllm/ops")
BACKEND_DIR = Path("src/flaggems_vllm/runtime/backend")


def load_operators_yaml() -> dict[str, dict]:
    """Load operator metadata from active and deprecated yaml files, keyed by ID."""
    if not OPERATORS_YAML.exists():
        print(f"::error::Cannot find {OPERATORS_YAML}", file=sys.stderr)
        sys.exit(2)
    operators: dict[str, dict] = {}
    for path in (OPERATORS_YAML, Path("conf/deprecated_operators.yaml")):
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        for op in data.get("ops", []):
            if "id" in op:
                if op["id"] in operators:
                    print(
                        f"::error::Duplicate operator ID: {op['id']}", file=sys.stderr
                    )
                    sys.exit(2)
                operators[op["id"]] = op
    return operators


def is_op_source(path: Path) -> bool:
    if path.suffix != ".py" or path.name == "__init__.py":
        return False
    if OPS_DIR in path.parents:
        return True
    if BACKEND_DIR not in path.parents:
        return model_backend(path) is not None
    parts = path.relative_to(BACKEND_DIR).parts
    subdirs = parts[1:-1]
    return parts[0].startswith("_") and any(
        directory in {"ops", "FLA"} for directory in subdirs[:2]
    )


def op_sources(base: str | None, head: str | None) -> list[Path]:
    roots = (OPS_DIR, BACKEND_DIR, MODELS_ROOT)
    if base:
        rev = f"{base}...{head}" if head else base
        out = subprocess.check_output(
            [
                "git",
                "diff",
                "--name-only",
                "-z",
                "--diff-filter=ACMR",
                rev,
                "--",
                *roots,
            ]
        )
        paths = [Path(name) for name in os.fsdecode(out).split("\0") if name]
    else:
        paths = [path for root in roots for path in root.rglob("*.py")]
    return sorted(path for path in paths if is_op_source(path))


def check_logging_setup(tree: ast.Module) -> bool:
    """Check if the file imports logging and assigns ``logger``."""
    has_import = False
    has_logger = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "logging":
                    has_import = True
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "logger":
                    has_logger = True

    return has_import and has_logger


def _has_skip_decorator(node: ast.FunctionDef, skip_names: set[str]) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr in skip_names:
            return True
        if isinstance(dec, ast.Name) and dec.id in skip_names:
            return True
        if isinstance(dec, ast.Call):
            func = dec.func
            if isinstance(func, ast.Attribute) and func.attr in skip_names:
                return True
            if isinstance(func, ast.Name) and func.id in skip_names:
                return True
    return False


def added_lines(path: Path, base: str, head: str | None) -> set[int]:
    """Line numbers added relative to base; head=None compares with working tree."""
    rev = f"{base}...{head}" if head else base
    out = subprocess.run(
        [
            "git",
            "--literal-pathspecs",
            "diff",
            "-U0",
            "--no-color",
            rev,
            "--",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lines: set[int] = set()
    for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", out, re.M):
        start, count = int(m.group(1)), int(m.group(2) or 1)
        lines.update(range(start, start + count))
    return lines


def op_functions(
    tree: ast.Module, op_ids: set[str], only_lines: set[int] | None = None
) -> list[ast.FunctionDef]:
    """Top-level functions implementing the selected operator IDs."""
    skip_decorators = {"triton.jit", "pointwise_dynamic", "jit", "autotune"}
    nodes = []
    for node in ast.iter_child_nodes(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name not in op_ids:
            continue
        if _has_skip_decorator(node, skip_decorators):
            continue
        if only_lines is not None and only_lines.isdisjoint(
            range(node.lineno, (node.end_lineno or node.lineno) + 1)
        ):
            continue
        nodes.append(node)
    return nodes


def expected_log_prefix(path: Path) -> str:
    """Log prefix required for an operator source file."""
    vendor = model_backend(path)
    if vendor is not None:
        return "GEMS" if vendor == "common" else f"GEMS_{vendor.upper()}"
    parts = path.parts
    for i, part in enumerate(parts[:-1]):
        if (
            part == "backend"
            and i > 0
            and parts[i - 1] == "runtime"
            and i + 1 < len(parts) - 1
            and parts[i + 1].startswith("_")
        ):
            prefix = f"GEMS_{parts[i + 1].lstrip('_').upper()}"
            model_start = i + 2
            rest = parts[model_start:-1]
            if len(rest) >= 2 and rest[1] == "ops":
                prefix += f"_{rest[0].upper()}"
            return prefix
    return "GEMS"


def module_str_constants(tree: ast.Module) -> dict[str, str]:
    consts: dict[str, str] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            consts[node.targets[0].id] = node.value.value
    return consts


def static_head(node: ast.expr, consts: dict[str, str]) -> tuple[str, bool] | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, True
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id], True
    if isinstance(node, ast.JoinedStr):
        text = ""
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                text += part.value
            else:
                return text, False
        return text, True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = static_head(node.left, consts)
        if left is None or not left[1]:
            return left
        right = static_head(node.right, consts)
        if right is None:
            return left[0], False
        return left[0] + right[0], right[1]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        left = static_head(node.left, consts)
        if left is None:
            return None
        return left[0].split("%", 1)[0], False
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        base = static_head(node.func.value, consts)
        if base is None:
            return None
        return base[0].split("{", 1)[0], False
    return None


def message_matches(head: tuple[str, bool], prefix: str, op_name: str) -> bool:
    text, complete = head
    m = re.match(rf"{re.escape(prefix)}\s+{re.escape(op_name)}(?![A-Za-z0-9_])", text)
    return bool(m) and (complete or m.end() < len(text))


def _has_expected_log(
    node: ast.FunctionDef, expected: str, consts: dict[str, str]
) -> bool:
    prefix, op_name = expected.split(" ", 1)
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr == "debug"
            and isinstance(func.value, ast.Name)
            and func.value.id == "logger"
            and child.args
        ):
            continue
        head = static_head(child.args[0], consts)
        if head is not None and message_matches(head, prefix, op_name):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check operator API logging convention"
    )
    parser.add_argument(
        "--operators",
        help="JSON list of operator IDs to check (defaults to all IDs with --base)",
        default="",
    )
    parser.add_argument(
        "--base",
        help="only check functions touched between this git ref and --head",
    )
    parser.add_argument(
        "--head", help="head ref for --base (default: the working tree)"
    )
    parser.add_argument(
        "--warn-only", action="store_true", help="report violations but exit 0"
    )
    args = parser.parse_args()

    if not args.base and not args.operators:
        print("Use --base or specify operator IDs with --operators.")
        return 0

    op_ids = set(load_operators_yaml())
    if args.operators:
        try:
            requested_ids = json.loads(args.operators)
        except json.JSONDecodeError:
            requested_ids = [
                op.strip() for op in args.operators.split(",") if op.strip()
            ]
        op_ids.intersection_update(requested_ids)
        if not op_ids:
            print("None of the specified operators found in registry.")
            return 0

    source_files = op_sources(args.base, args.head)
    print(f"Checking API logging in {len(source_files)} source file(s)...")
    all_violations = []
    for source_file in source_files:
        only = added_lines(source_file, args.base, args.head) if args.base else None
        if only is not None and not only:
            continue

        try:
            if args.base and args.head:
                # The diff's line numbers refer to the PR head, not the merge checkout.
                source = subprocess.check_output(
                    ["git", "show", f"{args.head}:{source_file.as_posix()}"]
                ).decode("utf-8")
            else:
                source = source_file.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (SyntaxError, UnicodeDecodeError):
            continue

        nodes = op_functions(tree, op_ids, only)
        if not nodes:
            continue

        if not check_logging_setup(tree):
            names = ", ".join(node.name for node in nodes)
            all_violations.append(
                f"{source_file}: missing logging setup "
                f"(import logging + logger = logging.getLogger(__name__)) for {names}"
            )
            continue

        prefix = expected_log_prefix(source_file)
        consts = module_str_constants(tree)
        for node in nodes:
            expected = f"{prefix} {node.name.upper()}"
            if not _has_expected_log(node, expected, consts):
                all_violations.append(
                    f"{source_file}:{node.lineno}: Function '{node.name}' "
                    f'missing logger.debug("{expected}") call'
                )

    if all_violations:
        level = "warning" if args.warn_only else "error"
        print(f"\nFound {len(all_violations)} violation(s):\n")
        for violation in all_violations:
            print(f"::{level}::{violation}")
            print(f"  - {violation}")
        return 0 if args.warn_only else 1

    print("check_api_logs: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
