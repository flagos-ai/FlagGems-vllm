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

"""Check conf/operators.yaml for schema, duplicates, and ordering issues.

Rules:
  1. Every entry must have required fields: id, description, for, labels, kind, stages
  2. No duplicate id values
  3. Entries must be sorted by id.casefold()
  4. id must be a non-empty string
  5. labels must be a non-empty list
  6. stages must be a non-empty list
  7. (with --base) newly added ids must have every stage version >= MIN_NEW_STAGE_VERSION

Exit codes:
  0 - all checks pass
  1 - rule violations found
  2 - script internal error
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

OPERATORS_YAML = Path("conf/operators.yaml")
DEPRECATED_OPERATORS_YAML = Path("conf/deprecated_operators.yaml")

# Minimum stage version required for operators newly added in a PR (next release tag: 0.4.0).
MIN_NEW_STAGE_VERSION = (0, 4, 0)

REQUIRED_FIELDS = {"id", "description", "for", "labels", "kind", "stages"}


def check_required_fields(ops: list[dict]) -> list[str]:
    """Check that all entries have required fields."""
    errors = []
    for i, op in enumerate(ops):
        op_id = op.get("id", f"<entry #{i + 1}>")
        missing = REQUIRED_FIELDS - set(op.keys())
        if missing:
            errors.append(
                f"Operator '{op_id}': missing required fields: {sorted(missing)}"
            )
        # Validate field types
        if "id" in op:
            if not isinstance(op["id"], str) or not op["id"].strip():
                errors.append(f"Entry #{i + 1}: 'id' must be a non-empty string")
        if "labels" in op:
            if not isinstance(op["labels"], list) or len(op["labels"]) == 0:
                errors.append(f"Operator '{op_id}': 'labels' must be a non-empty list")
        if "stages" in op:
            if not isinstance(op["stages"], list) or len(op["stages"]) == 0:
                errors.append(f"Operator '{op_id}': 'stages' must be a non-empty list")
    return errors


def _parse_version(value) -> tuple[int, ...] | None:
    """Parse '0.4' or '0.4.0' into a 3+ part tuple; return None if malformed."""
    text = str(value).strip()
    if not text:
        return None
    parts = text.split(".")
    if not all(re.fullmatch(r"\d+", part) for part in parts):
        return None
    parsed = tuple(int(part) for part in parts)
    if len(parsed) < len(MIN_NEW_STAGE_VERSION):
        parsed = parsed + (0,) * (len(MIN_NEW_STAGE_VERSION) - len(parsed))
    return parsed


def check_new_op_stages(new_ops: list[dict]) -> list[str]:
    """Check that every stage version of newly added operators is >= the minimum."""
    errors = []
    min_str = ".".join(map(str, MIN_NEW_STAGE_VERSION))
    for op in new_ops:
        op_id = op.get("id", "<unknown>")
        stages = op.get("stages")
        if not isinstance(stages, list):
            continue  # reported by check_required_fields
        for stage in stages:
            if not isinstance(stage, dict) or not stage:
                errors.append(
                    f"Operator '{op_id}': stage entry {stage!r} must be a mapping "
                    f"like {{beta: '{min_str}'}}"
                )
                continue
            for name, version in stage.items():
                parsed = _parse_version(version)
                if parsed is None:
                    errors.append(
                        f"Operator '{op_id}': stage '{name}' has invalid version {version!r}"
                    )
                elif parsed < MIN_NEW_STAGE_VERSION:
                    errors.append(
                        f"Operator '{op_id}': stage '{name}' version {version} is below "
                        f"the minimum {min_str} required for newly added operators"
                    )
    return errors


def load_base_ids(base: str) -> set[str]:
    """Return all operator ids present in the base commit's yaml files."""
    verify = subprocess.run(
        ["git", "rev-parse", "--verify", f"{base}^{{commit}}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if verify.returncode != 0:
        raise ValueError(f"Invalid --base commit {base!r}: {verify.stderr.strip()}")

    ids = set()
    for path in (OPERATORS_YAML, DEPRECATED_OPERATORS_YAML):
        result = subprocess.run(
            ["git", "show", f"{base}:{path.as_posix()}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if result.returncode != 0:
            # File absent in base (e.g. deprecated yaml not yet created).
            continue
        data = yaml.safe_load(result.stdout)
        if isinstance(data, dict) and isinstance(data.get("ops"), list):
            ids.update(op.get("id") for op in data["ops"] if isinstance(op, dict))
    return ids


def check_duplicate_ids(ops: list[dict]) -> list[str]:
    """Check for duplicate operator IDs."""
    errors = []
    seen = {}
    for i, op in enumerate(ops):
        op_id = op.get("id")
        if op_id is None:
            continue
        if op_id in seen:
            errors.append(
                f"Duplicate id '{op_id}': appears at entry #{seen[op_id] + 1} and #{i + 1}"
            )
        else:
            seen[op_id] = i
    return errors


def check_sort_order(ops: list[dict]) -> list[str]:
    """Check that entries are sorted by id.casefold()."""
    errors = []
    ids = [op.get("id", "") for op in ops]
    sorted_ids = sorted(ids, key=lambda x: x.casefold())

    first_mismatch = None
    for i, (actual, expected) in enumerate(zip(ids, sorted_ids)):
        if actual != expected:
            first_mismatch = i
            break

    if first_mismatch is not None:
        # Find the first few out-of-order entries for a helpful message
        mismatches = []
        for i in range(first_mismatch, min(first_mismatch + 5, len(ids))):
            if ids[i] != sorted_ids[i]:
                mismatches.append(
                    f"  position {i + 1}: got '{ids[i]}', expected '{sorted_ids[i]}'"
                )
        errors.append(
            "operators.yaml is not sorted by id.casefold(). First mismatches:\n"
            + "\n".join(mismatches)
        )
    return errors


def main():
    parser = argparse.ArgumentParser(description="Check operators.yaml validity")
    parser.add_argument(
        "--operators",
        help="JSON list of operator IDs to check (incremental mode). "
        "If not provided, only duplicate-id check runs globally.",
        default="",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Check all operators (for pre-commit use)",
    )
    parser.add_argument(
        "--base",
        help="Base commit SHA. Operators whose id is absent from the base yaml are "
        "treated as newly added and must use stage versions >= "
        f"{'.'.join(map(str, MIN_NEW_STAGE_VERSION))}.",
        default="",
    )
    args = parser.parse_args()

    if not OPERATORS_YAML.exists():
        print(f"::error::Cannot find {OPERATORS_YAML}", file=sys.stderr)
        sys.exit(2)

    try:
        with open(OPERATORS_YAML, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        print(f"::error::Failed to parse {OPERATORS_YAML}: {e}", file=sys.stderr)
        sys.exit(2)

    ops = data.get("ops", [])
    if not ops:
        print(f"::error::No 'ops' key found in {OPERATORS_YAML}", file=sys.stderr)
        sys.exit(2)

    deprecated_ops: list[dict] = []
    if DEPRECATED_OPERATORS_YAML.exists():
        try:
            with open(DEPRECATED_OPERATORS_YAML, encoding="utf-8") as f:
                dep_data = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            print(
                f"::error::Failed to parse {DEPRECATED_OPERATORS_YAML}: {e}",
                file=sys.stderr,
            )
            sys.exit(2)
        deprecated_ops = dep_data.get("ops", []) or []
        print(f"Total operators in {DEPRECATED_OPERATORS_YAML}: {len(deprecated_ops)}")

    print(f"Total operators in {OPERATORS_YAML}: {len(ops)}")

    all_errors = []

    # Duplicate ID check always runs globally (cheap, catches merge conflicts)
    all_errors.extend(check_duplicate_ids(ops + deprecated_ops))

    # Required fields check: incremental if --operators given, else global
    combined_ops = ops + deprecated_ops
    if args.operators:
        try:
            changed_ids = json.loads(args.operators)
        except json.JSONDecodeError:
            changed_ids = [op.strip() for op in args.operators.split(",") if op.strip()]
        changed_ops = [op for op in combined_ops if op.get("id") in set(changed_ids)]
        print(f"Checking required fields for {len(changed_ops)} changed operator(s)...")
        all_errors.extend(check_required_fields(changed_ops))
    else:
        print("Checking required fields for all operators...")
        all_errors.extend(check_required_fields(combined_ops))

    if args.base:
        try:
            base_ids = load_base_ids(args.base)
        except ValueError as e:
            print(f"::error::{e}", file=sys.stderr)
            sys.exit(2)
        new_ops = [op for op in combined_ops if op.get("id") not in base_ids]
        print(f"Checking stage versions for {len(new_ops)} newly added operator(s)...")
        all_errors.extend(check_new_op_stages(new_ops))

    # Enable sort order check
    sort_errors = check_sort_order(ops)
    if deprecated_ops:
        dep_sort_errors = check_sort_order(deprecated_ops)
        sort_errors.extend(
            e.replace("operators.yaml", "deprecated_operators.yaml")
            for e in dep_sort_errors
        )
    all_errors.extend(sort_errors)

    if all_errors:
        print(f"\n❌ Found {len(all_errors)} issue(s):\n")
        for err in all_errors:
            print(f"::error::{err}")
            print(f"  • {err}")

        # If there are sort errors, show fix command
        if sort_errors:
            print("\n💡 To fix sorting issues, run:")
            print("   python tools/ci_checks/sort_exports.py --fix")
            print("   git add conf/operators.yaml")
            print("   git commit -m 'fix: sort operators.yaml'")

        sys.exit(1)
    else:
        print("✅ All checks passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
