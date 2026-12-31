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

"""Check paths of registered operator implementations changed by a PR.

Generic operators belong under ``ops/``. Backend operators belong under a
vendor's ``ops/`` or ``deprecated/`` package. FLA backend overrides also use
the vendor's ``ops/FLA/`` package. Model operators use the shared or per-model
ops/ package, optionally under a vendor.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

import yaml

if __package__:
    from .model_paths import MODELS_ROOT, model_backend
else:
    from model_paths import MODELS_ROOT, model_backend

OPS_ROOT = Path("src/flaggems_vllm/ops")
BACKEND_ROOT = Path("src/flaggems_vllm/runtime/backend")
REGISTRY_FILES = (Path("conf/operators.yaml"), Path("conf/deprecated_operators.yaml"))


def load_operator_ids() -> set[str]:
    operator_ids: set[str] = set()
    for path in REGISTRY_FILES:
        if path.exists():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            operator_ids.update(op["id"] for op in data.get("ops", []) if "id" in op)
    return operator_ids


def changed_python_files(base: str, head: str) -> list[Path]:
    output = subprocess.check_output(
        [
            "git",
            "diff",
            "--name-only",
            "-z",
            "--diff-filter=ACMR",
            f"{base}...{head}",
            "--",
            OPS_ROOT.as_posix(),
            BACKEND_ROOT.as_posix(),
            MODELS_ROOT.as_posix(),
        ]
    )
    return [
        Path(path)
        for path in output.decode().split("\0")
        if path.endswith(".py") and path
    ]


def declared_functions(source: str, operator_ids: set[str]) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {
        node.name
        for node in ast.iter_child_nodes(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in operator_ids
    }


def valid_operator_path(path: Path) -> bool:
    if MODELS_ROOT in path.parents:
        return model_backend(path) is not None
    if OPS_ROOT in path.parents:
        return True
    try:
        parts = path.relative_to(BACKEND_ROOT).parts
    except ValueError:
        return False
    if len(parts) < 3 or not parts[0].startswith("_"):
        return False
    subdirs = parts[1:-1]
    return any(part in {"ops", "deprecated"} for part in subdirs) or any(
        parent == "ops" and child == "FLA"
        for parent, child in zip(subdirs, subdirs[1:])
    )


def check_paths(base: str, head: str, repo_root: Path) -> list[str]:
    operator_ids = load_operator_ids()
    violations = []
    for path in changed_python_files(base, head):
        if not valid_operator_path(path):
            source = subprocess.check_output(
                ["git", "show", f"{head}:{path.as_posix()}"], cwd=repo_root
            ).decode("utf-8")
            functions = declared_functions(source, operator_ids)
            if functions:
                names = ", ".join(sorted(functions))
                expected = (
                    "models/<model_or_common>/ops/ or "
                    "models/<model_or_common>/<backend>/ops/"
                    if MODELS_ROOT in path.parents
                    else "ops/, deprecated/, or ops/FLA/"
                )
                violations.append(
                    f"{path}: registered operator(s) {names} must live under {expected}"
                )
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check registered operator source paths"
    )
    parser.add_argument("--base", required=True, help="target branch commit")
    parser.add_argument("--head", required=True, help="PR head commit")
    args = parser.parse_args()

    violations = check_paths(args.base, args.head, Path.cwd())
    if violations:
        for violation in violations:
            print(f"::error::{violation}")
        return 1
    print("check_operator_paths: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
