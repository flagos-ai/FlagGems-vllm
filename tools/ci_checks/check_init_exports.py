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

"""Check __init__.py for export list ordering issues.

Rules:
  1. __all__ entries must be sorted by casefold
  2. __all__ must not contain duplicates

Note: Unlike FlagGems, FlagGems-vllm has no _FULL_CONFIG; ops are exported
directly from ops.__all__.

Exit codes:
  0 - all checks pass
  1 - rule violations found
  2 - script internal error
"""

import ast
import sys
from pathlib import Path


def discover_init_files() -> list[Path]:
    """Discover all __init__.py files that should be checked.

    Returns __init__.py files from:
      - Generic ops: src/flaggems_vllm/ops/__init__.py
      - Model packages: src/flaggems_vllm/models/**/__init__.py
      - Backend ops: src/flaggems_vllm/runtime/backend/_<vendor>/ops/__init__.py
    """
    root = Path("src/flaggems_vllm")
    if not root.exists():
        return []

    files = []

    # 1. Generic ops and deprecated inits
    for pkg in ("ops", "deprecated"):
        init_file = root / pkg / "__init__.py"
        if init_file.exists():
            files.append(init_file)

    # 2. All backend ops/ and deprecated/ __init__.py files
    backend_root = root / "runtime" / "backend"
    if backend_root.exists():
        for vendor_dir in sorted(backend_root.iterdir()):
            if not vendor_dir.is_dir() or not vendor_dir.name.startswith("_"):
                continue

            for pkg in ("ops", "deprecated"):
                vendor_pkg_init = vendor_dir / pkg / "__init__.py"
                if vendor_pkg_init.exists():
                    files.append(vendor_pkg_init)

            # Check architecture-level ops/ and deprecated/ (e.g., _nvidia/hopper/ops/)
            for arch_dir in sorted(vendor_dir.iterdir()):
                if not arch_dir.is_dir():
                    continue
                for pkg in ("ops", "deprecated"):
                    arch_pkg_init = arch_dir / pkg / "__init__.py"
                    if arch_pkg_init.exists():
                        files.append(arch_pkg_init)

    files.extend((root / "models").rglob("__init__.py"))
    return sorted(files)


def extract_all_list(tree: ast.Module) -> list[str] | None:
    """Extract __all__ list from AST.

    Only extracts the static ``__all__ = [...]`` assignment, not dynamic
    ``__all__ += [...]`` or ``.append()`` calls which are conditional and
    vendor-specific.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(node.value, ast.List):
                        elements = []
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(
                                elt.value, str
                            ):
                                elements.append(elt.value)
                        return elements
    return None


def check_all_sorted(all_list: list[str]) -> list[str]:
    """Check __all__ is sorted by casefold and has no duplicates."""
    errors = []

    # Check duplicates
    seen = set()
    for item in all_list:
        if item in seen:
            errors.append(f"__all__ contains duplicate entry: '{item}'")
        seen.add(item)

    # Check sort order
    sorted_list = sorted(all_list, key=lambda x: x.casefold())
    if all_list != sorted_list:
        # Find first mismatch
        for i, (actual, expected) in enumerate(zip(all_list, sorted_list)):
            if actual != expected:
                errors.append(
                    f"__all__ is not sorted by casefold. "
                    f"Position {i}: got '{actual}', expected '{expected}'"
                )
                break

    return errors


def main():
    init_files = discover_init_files()

    if not init_files:
        print("::error::No __init__.py files found to check", file=sys.stderr)
        sys.exit(2)

    print(f"Discovered {len(init_files)} __init__.py file(s) to check:\n")
    for f in init_files:
        print(f"  • {f}")
    print()

    all_errors_by_file = {}
    total_errors = 0

    for init_file in init_files:
        print(f"Checking {init_file}...")

        if not init_file.exists():
            print("  ⚠️  File not found, skipping")
            continue

        try:
            source = init_file.read_text()
            tree = ast.parse(source)
        except SyntaxError as e:
            error_msg = f"Failed to parse: {e}"
            print(f"  ❌ {error_msg}")
            all_errors_by_file[init_file] = [error_msg]
            total_errors += 1
            continue

        file_errors = []

        # Check __all__
        all_list = extract_all_list(tree)
        if all_list is not None:
            print(f"  __all__ has {len(all_list)} entries")
            all_errors = check_all_sorted(all_list)
            file_errors.extend(all_errors)
        else:
            print("  __all__ not found (skipping __all__ checks)")

        if file_errors:
            all_errors_by_file[init_file] = file_errors
            total_errors += len(file_errors)
            print(f"  ❌ Found {len(file_errors)} issue(s)")
        else:
            print("  ✅ All checks passed")

        print()

    if total_errors > 0:
        print(f"{'=' * 70}")
        print(
            f"❌ Found {total_errors} issue(s) across {len(all_errors_by_file)} file(s):\n"
        )

        for file_path, errors in all_errors_by_file.items():
            print(f"📁 {file_path}:")
            for err in errors:
                print(f"::error file={file_path}::{err}")
                print(f"  • {err}")
            print()

        print("💡 To fix sorting issues, run:")
        print("   python tools/ci_checks/sort_exports.py --fix")
        print("   git add <affected files>")
        print("   git commit -m 'fix: sort __all__ exports'")
        sys.exit(1)
    else:
        print(f"{'=' * 70}")
        print(f"✅ All {len(init_files)} file(s) passed all checks.")
        sys.exit(0)


if __name__ == "__main__":
    main()
