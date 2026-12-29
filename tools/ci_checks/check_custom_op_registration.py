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

"""Check that shared torch.library.custom_op names are registered only once.

Shared operator modules under ``src/flaggems_vllm/ops`` own the process-global
``torch.library.custom_op`` registration, ``mutates_args``, and fake
implementation. Backend implementations under ``src/flaggems_vllm/runtime/backend``
must not re-register any shared ``namespace::operator`` name.

Exit codes:
  0 - all checks pass
  1 - duplicate or backend-re-registered custom_op found
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections import defaultdict
from pathlib import Path

SHARED_OPS_DIR = Path("src/flaggems_vllm/ops")
BACKEND_DIR = Path("src/flaggems_vllm/runtime/backend")


def custom_op_names(path: Path) -> list[str]:
    """Return all literal ``torch.library.custom_op`` names in *path*."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if not (
            isinstance(function, ast.Attribute)
            and function.attr == "custom_op"
            and isinstance(function.value, ast.Attribute)
            and function.value.attr == "library"
            and isinstance(function.value.value, ast.Name)
            and function.value.value.id == "torch"
        ):
            continue
        if (
            node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            names.append(node.args[0].value)
    return names


def check_custom_op_registrations(
    shared_dir: Path = SHARED_OPS_DIR,
    backend_dir: Path = BACKEND_DIR,
) -> list[str]:
    """Return a list of violation messages for custom_op registrations."""
    violations: list[str] = []
    shared_locations: dict[str, list[Path]] = defaultdict(list)

    for path in sorted(shared_dir.rglob("*.py")):
        for name in custom_op_names(path):
            shared_locations[name].append(path)

    for name, paths in sorted(shared_locations.items()):
        if len(paths) > 1:
            locs = ", ".join(p.as_posix() for p in paths)
            violations.append(
                f"custom_op {name!r} registered {len(paths)} times in shared ops: {locs}"
            )

    for path in sorted(backend_dir.rglob("*.py")):
        for name in custom_op_names(path):
            if name in shared_locations:
                shared_locs = ", ".join(p.as_posix() for p in shared_locations[name])
                violations.append(
                    f"custom_op {name!r} re-registered in backend {path.as_posix()} "
                    f"(already registered in {shared_locs})"
                )

    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shared-dir",
        type=Path,
        default=SHARED_OPS_DIR,
        help="Path to shared operator modules",
    )
    parser.add_argument(
        "--backend-dir",
        type=Path,
        default=BACKEND_DIR,
        help="Path to backend operator modules",
    )
    args = parser.parse_args()

    violations = check_custom_op_registrations(
        shared_dir=args.shared_dir,
        backend_dir=args.backend_dir,
    )
    if violations:
        for msg in violations:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 1

    print("check_custom_op_registration: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
