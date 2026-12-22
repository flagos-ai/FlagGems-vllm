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

"""Resolve runner and inputs for the manual random-test workflow."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

CONTAINER_ALIASES = {
    "a100": "nvidia",
    "nvidia": "nvidia",
    "nvidia-a100-1": "nvidia",
    "ascend": "ascend",
    "cann9": "ascend",
    "910c": "ascend",
    "ascend-cann900": "ascend",
    "flagcicd-910c": "ascend",
    "hygon": "hygon",
    "bw1000": "hygon",
    "hygon-dtk2604": "hygon",
    "hygon-bw1000-1": "hygon",
    "metax": "metax",
    "c550": "metax",
    "mxc550": "metax",
    "metax-maca3810": "metax",
    "metax-mxc550-1": "metax",
    "mthreads": "mthreads",
    "s5000": "mthreads",
    "mthreads-musa520": "mthreads",
    "mthreads-s5000-1": "mthreads",
    "thead": "thead",
    "ppu": "thead",
    "810e": "thead",
    "thead-ppu210": "thead",
    "flagcicd-810e": "thead",
    "iluvatar": "iluvatar",
    "bi-v150": "iluvatar",
    "iluvatar-corex450": "iluvatar",
    "iluvatar-bi-v150-1": "iluvatar",
}

BARE_NVIDIA_ALIASES = {
    "h20": ("h20", "nvidia-cuda133"),
    "h100": ("h100", "nvidia-cuda133"),
    "nvidia-cuda133": ("h20", "nvidia-cuda133"),
    "h20-cu128": ("h20-cu128", "nvidia-cuda128"),
    "nvidia-cuda128": ("h20-cu128", "nvidia-cuda128"),
}

SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.,:-]+$")


def normalize_csv(value: str, name: str) -> str:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError(f"{name} must not be empty")
    joined = ",".join(items)
    if not SAFE_TOKEN_RE.match(joined):
        raise ValueError(f"invalid {name}: {value!r}")
    return joined


def _compiler_for_platform(platform: str) -> str:
    if platform == "nvidia":
        return "triton"
    if platform == "iluvatar":
        return "keep"
    return "flagtree"


def resolve_target(
    runner: str,
    *,
    ci_backends_path: Path,
    bare_registry_path: Path,
) -> dict[str, Any]:
    raw = runner.strip()
    if not raw or any(ch.isspace() for ch in raw):
        raise ValueError(f"invalid runner label: {runner!r}")
    key = raw.lower()

    platforms = yaml.safe_load(ci_backends_path.read_text(encoding="utf-8")).get(
        "platforms", {}
    )
    platform_name = CONTAINER_ALIASES.get(key)
    if platform_name and platform_name in platforms:
        entry = platforms[platform_name]
        backend = entry["backend"]
        return {
            "mode": "container",
            "runner_label": entry["runner_labels"],
            "backend": backend,
            "vendor": backend.split("-", maxsplit=1)[0],
            "gpu_check_script": entry.get("gpu_check_script", ""),
            "container_image": " ".join(entry["container_image"].split()),
            "container_options": " ".join(
                (entry.get("container_options") or "").split()
            ),
            "container_volumes": entry.get("container_volumes") or [],
            "install_with_setup_sh": bool(entry.get("install_with_setup_sh", False)),
            "compiler": _compiler_for_platform(platform_name),
            "test_env": entry.get("test_env") or {},
        }

    if key in BARE_NVIDIA_ALIASES:
        runner_label, backend = BARE_NVIDIA_ALIASES[key]
        return {
            "mode": "bare",
            "runner_label": runner_label,
            "backend": backend,
            "vendor": "nvidia",
            "gpu_check_script": "tools/gpu_check_nvidia.sh",
            "container_image": "",
            "container_options": "",
            "container_volumes": [],
            "install_with_setup_sh": False,
            "compiler": "flagtree",
            "test_env": {},
        }

    registry = json.loads(bare_registry_path.read_text(encoding="utf-8"))
    for entry in registry:
        backend = entry["backend"]
        vendor = backend.split("-", maxsplit=1)[0]
        if key in (backend.lower(), entry["runner_label"].lower(), vendor.lower()):
            return {
                "mode": "bare",
                "runner_label": entry["runner_label"],
                "backend": backend,
                "vendor": vendor,
                "gpu_check_script": entry.get("gpu_check", ""),
                "container_image": "",
                "container_options": "",
                "container_volumes": [],
                "install_with_setup_sh": False,
                "compiler": "flagtree",
                "test_env": {},
            }

    return {
        "mode": "bare",
        "runner_label": raw,
        "backend": raw,
        "vendor": raw.split("-", maxsplit=1)[0],
        "gpu_check_script": "",
        "container_image": "",
        "container_options": "",
        "container_volumes": [],
        "install_with_setup_sh": False,
        "compiler": "flagtree",
        "test_env": {},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--operators", required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--base-ref", default="")
    parser.add_argument(
        "--ci-backends",
        type=Path,
        default=Path(".github/configs/ci-backends.yaml"),
    )
    parser.add_argument(
        "--bare-registry",
        type=Path,
        default=Path(".github/backends.json"),
    )
    parser.add_argument("--format", choices=("github", "json"), default="github")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ops = normalize_csv(args.operators, "operators")
    gpus = normalize_csv(args.gpus, "gpus")
    base_ref = args.base_ref.strip()
    if base_ref and any(ch.isspace() for ch in base_ref):
        raise ValueError(f"invalid base_ref: {args.base_ref!r}")

    resolved = resolve_target(
        args.runner,
        ci_backends_path=args.ci_backends,
        bare_registry_path=args.bare_registry,
    )
    resolved["ops"] = ops
    resolved["gpus"] = gpus
    resolved["base_ref"] = base_ref
    resolved["fetch_depth"] = "0" if base_ref else "1"

    if args.format == "json":
        print(json.dumps(resolved, ensure_ascii=True, separators=(",", ":")))
        return 0

    for key, value in resolved.items():
        if isinstance(value, (list, dict)):
            encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
        elif isinstance(value, bool):
            encoded = "true" if value else "false"
        else:
            encoded = str(value)
        print(f"{key}={encoded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
