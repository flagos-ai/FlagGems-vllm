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

"""Resolve PR-level container CI backends into a GitHub Actions matrix.

Reads `.github/configs/ci-backends.yaml`, whose schema mirrors FlagOps'
`flagos-user-tests/resource_map.yaml`, and emits one matrix entry per enabled
platform. Keeping the runner/image data in YAML (rather than inline in the
workflow) is what allows this file to move to FlagOps later by changing only
the read path.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from select_backends import backend_changed, read_changed_files

REQUIRED_FIELDS = (
    "backend",
    "runner_labels",
    "container_image",
    "gpu_check_script",
)
_VENDOR_DIR_RE = re.compile(r"^src/flaggems_vllm/runtime/backend/(_[^_][^/]*)/")


def _is_backend_only_change(changed_files: set[str]) -> bool:
    """Return True when every changed file lives under a vendor backend dir."""
    return bool(changed_files) and all(
        _VENDOR_DIR_RE.match(path) for path in changed_files
    )


def _backend_only_vendors(changed_files: set[str]) -> list[str]:
    """Return sorted vendor directory names for a backend-only change set."""
    return sorted(
        {
            match.group(1)
            for path in changed_files
            if (match := _VENDOR_DIR_RE.match(path))
        }
    )


def load_platforms(path: Path) -> dict[str, dict[str, Any]]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("ci-backends config must be a mapping")

    platforms = config.get("platforms")
    if not isinstance(platforms, dict) or not platforms:
        raise ValueError("ci-backends config requires a non-empty platforms mapping")

    for name, entry in platforms.items():
        if not isinstance(entry, dict):
            raise ValueError(f"platform {name!r} must be a mapping")
        missing = [field for field in REQUIRED_FIELDS if not entry.get(field)]
        if missing:
            raise ValueError(f"platform {name!r} is missing: {', '.join(missing)}")
        for field in REQUIRED_FIELDS:
            if not isinstance(entry[field], str):
                raise ValueError(f"platform {name!r}.{field} must be a string")
        enabled = entry.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"platform {name!r}.enabled must be a boolean")
        volumes = entry.get("container_volumes") or []
        if not isinstance(volumes, list) or not all(
            isinstance(volume, str) for volume in volumes
        ):
            raise ValueError(
                f"platform {name!r}.container_volumes must be a list of strings"
            )
        if not isinstance(entry.get("run_by_default", False), bool):
            raise ValueError(f"platform {name!r}.run_by_default must be a boolean")
        if not isinstance(entry.get("label", ""), str):
            raise ValueError(f"platform {name!r}.label must be a string")
        if not isinstance(entry.get("install_with_setup_sh", False), bool):
            raise ValueError(
                f"platform {name!r}.install_with_setup_sh must be a boolean"
            )
        test_env = entry.get("test_env") or {}
        if not isinstance(test_env, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in test_env.items()
        ):
            raise ValueError(f"platform {name!r}.test_env must be a mapping of strings")
    return platforms


def select_platforms(
    platforms: dict[str, dict[str, Any]],
    only: set[str],
    labels: set[str] | None = None,
    all_enabled: bool = False,
    changed_files: set[str] | None = None,
    include_defaults: bool = False,
) -> list[dict[str, Any]]:
    """Return the platforms to run.

    `only` names platforms explicitly and overrides `enabled`. Otherwise an
    enabled platform is selected when
      - a changed file is under its backend directory
        (`runtime/backend/_<vendor>/` or `models/<model>/<vendor>/`), the
        same rule the bare-runner lane uses;
      - its `label` is in `labels` (a manual request);
      - `all_enabled` is set; or
      - `include_defaults` is set and the platform has `run_by_default: true`
        (the caller sets it only when tests were selected). Default platforms
        are skipped when an explicit `vendor/*` label matches an enabled
        platform or when every changed file lives under a vendor backend
        directory (`runtime/backend/_<vendor>/`), keeping single-backend and
        manually labeled PRs targeted unless `all_enabled` (`ci/all-vendors`)
        is also requested.
    NVIDIA platforms are never selected by path or by "all"; they run by label
    or by default. With no request, nothing is selected.
    """
    labels = labels or set()
    changed_files = changed_files or set()
    unknown = only - set(platforms)
    if unknown:
        raise ValueError(f"unknown platforms requested: {', '.join(sorted(unknown))}")

    explicit_label_match = any(
        entry.get("enabled", True)
        and bool(entry.get("label"))
        and entry["label"] in labels
        for entry in platforms.values()
    )
    allow_defaults = include_defaults and (
        all_enabled
        or (not explicit_label_match and not _is_backend_only_change(changed_files))
    )

    selected = []
    for name, entry in platforms.items():
        # An explicit request overrides `enabled`, so a maintainer can run a
        # platform that is still being brought up without editing the config.
        if only:
            if name not in only:
                continue
        else:
            if not entry.get("enabled", True):
                continue
            by_label = bool(entry.get("label")) and entry["label"] in labels
            non_nvidia = not entry["backend"].startswith("nvidia")
            by_all = all_enabled and non_nvidia
            by_path = non_nvidia and backend_changed(entry["backend"], changed_files)
            by_default = allow_defaults and entry.get("run_by_default", False)
            if not (by_label or by_all or by_path or by_default):
                continue

        container_image = " ".join(entry["container_image"].split())
        container_options = " ".join((entry.get("container_options") or "").split())
        container_volumes = entry.get("container_volumes") or []
        runner_labels = entry["runner_labels"]
        selected.append(
            {
                "platform": name,
                "backend": entry["backend"],
                "runner_labels": runner_labels,
                "runner_labels_json": json.dumps(
                    (
                        runner_labels
                        if isinstance(runner_labels, list)
                        else [runner_labels]
                    ),
                    separators=(",", ":"),
                ),
                "container_image": container_image,
                "container_options": container_options,
                # Kept as a real list so `container.volumes` can consume it
                # directly, matching how ops-test.yaml passes volumes.
                "container_volumes": container_volumes,
                # JSON-encoded object consumed by backend-test.yaml's `container:`.
                "container_json": json.dumps(
                    {
                        "image": container_image,
                        "options": container_options,
                        "volumes": container_volumes,
                    },
                    separators=(",", ":"),
                ),
                # JSON-encoded so the workflow can fromJSON it into `env:`,
                # matching how ops-test.yaml passes test_env.
                "test_env": json.dumps(
                    entry.get("test_env") or {}, separators=(",", ":")
                ),
                "gpu_check_script": entry["gpu_check_script"],
                "install_with_setup_sh": entry.get("install_with_setup_sh", False),
            }
        )
    return selected


def parse_labels(value: str) -> set[str]:
    labels = json.loads(value)
    if labels is None:
        return set()
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError("pull request labels must be a JSON array of strings")
    return set(labels)


def parse_only(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(".github/configs/ci-backends.yaml"),
    )
    parser.add_argument(
        "--only",
        default="",
        help="comma-separated platforms to select, overriding `enabled`",
    )
    parser.add_argument("--changed-files", type=Path)
    parser.add_argument("--labels-json", default="[]")
    parser.add_argument("--all-enabled", action="store_true")
    parser.add_argument(
        "--include-defaults",
        action="store_true",
        help="also select platforms marked run_by_default",
    )
    parser.add_argument("--format", choices=("github", "json", "list"), default="list")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    platforms = load_platforms(args.config)
    only = parse_only(args.only)
    labels = parse_labels(args.labels_json)
    changed_files = read_changed_files(args.changed_files)
    selected = select_platforms(
        platforms,
        only,
        labels,
        args.all_enabled,
        changed_files,
        args.include_defaults,
    )
    if (
        not selected
        and not only
        and not args.all_enabled
        and _is_backend_only_change(changed_files)
    ):
        vendors = ", ".join(_backend_only_vendors(changed_files))
        print(
            "::notice::Backend-only change under "
            f"{vendors} matches no enabled container platform in "
            f"{args.config.as_posix()}; no container jobs scheduled.",
            file=sys.stderr,
        )
    matrix = {"include": selected}

    if args.format == "github":
        print(f"matrix={json.dumps(matrix, separators=(',', ':'))}")
        print(f"has_backends={'true' if selected else 'false'}")
    elif args.format == "json":
        print(json.dumps(matrix, indent=2))
    else:
        print("\n".join(entry["platform"] for entry in selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
