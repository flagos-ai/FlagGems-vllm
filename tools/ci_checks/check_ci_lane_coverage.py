#!/usr/bin/env python3
"""Guard against lanes that look configured but cannot test the delivered ops.

Two failure modes this catches, both silent before:

* a lane lists a test/benchmark path that does not exist in the tree (a typo or
  a file that was renamed), so the selector can never pick it;
* a platform has a lane but approves none of the three delivered tests, so a
  patch for that platform would run a green CI job with zero tests.

Usage: python3 tools/ci_checks/check_ci_lane_coverage.py [--root .]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DELIVERED_TESTS = [
    "tests/test_fused_qk_rmsnorm_rope_gate.py",
    "tests/test_fused_qk_norm_rope.py",
    "tests/test_fused_mla_kv_concat.py",
]
DELIVERED_BENCHMARKS = [
    "benchmark/test_fused_qk_rmsnorm_rope_gate.py",
    "benchmark/test_fused_qk_norm_rope.py",
    "benchmark/test_fused_mla_kv_concat.py",
]
# Lanes that carry our three operators; every one of them must approve the tests.
REQUIRED_LANES = [
    "thead",
    "ascend-cann900",
    "hygon",
    "metax-maca3810",
    "mthreads-musa520",
]


def load_baseline(root: Path) -> set[str]:
    path = root / "tools/ci_checks/ci_lane_baseline.txt"
    if not path.is_file():
        return set()
    entries = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            entries.add(line)
    return entries


def main() -> int:
    root = Path(".")
    if "--root" in sys.argv:
        root = Path(sys.argv[sys.argv.index("--root") + 1]).resolve()

    caps_path = root / ".github/backend-capabilities.json"
    config = json.loads(caps_path.read_text(encoding="utf-8"))
    backends = config["backends"]
    errors: list[str] = []
    baseline = load_baseline(root)

    for lane, policy in backends.items():
        for entry in policy.get("tests_allow", []):
            if not (root / entry).is_file():
                if f"{lane}: {entry}" not in baseline:
                    errors.append(f"{lane}: tests_allow lists a missing file: {entry}")
        for entry in policy.get("benchmarks_allow", []):
            if not (root / entry).is_file():
                if f"{lane}: {entry}" not in baseline:
                    errors.append(
                        f"{lane}: benchmarks_allow lists a missing file: {entry}"
                    )

    for lane in REQUIRED_LANES:
        policy = backends.get(lane)
        if policy is None:
            errors.append(f"{lane}: lane is missing from backend-capabilities.json")
            continue
        if policy.get("allow_all_tests"):
            continue
        allowed = set(policy.get("tests_allow", []))
        for test in DELIVERED_TESTS:
            if test not in allowed:
                errors.append(
                    f"{lane}: does not approve {test}, so a change to "
                    "that operator would pass this lane without running"
                )
        if policy.get("benchmarks_enabled"):
            allowed_b = set(policy.get("benchmarks_allow", []))
            for bench in DELIVERED_BENCHMARKS:
                if bench in allowed_b:
                    continue
                errors.append(
                    f"{lane}: benchmarks_enabled but does not approve {bench}"
                )

    for line in errors:
        print(f"ERROR {line}")
    if errors:
        print(f"\n{len(errors)} problem(s) across {len(backends)} lane(s)")
        return 1
    print(
        f"ok: {len(backends)} lane(s) resolve, the five operator lanes cover all three ops"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
