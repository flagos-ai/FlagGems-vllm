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

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import select_ci_backends

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / ".github/configs/ci-backends.yaml"
CAPABILITIES_PATH = REPO_ROOT / ".github/backend-capabilities.json"


class SelectCiBackendsTest(unittest.TestCase):
    def write_config(self, body: str) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "ci-backends.yaml"
        path.write_text(textwrap.dedent(body), encoding="utf-8")
        return path

    def test_disabled_platform_is_skipped(self):
        path = self.write_config(
            """
            platforms:
              ready:
                backend: ready-backend
                runner_labels: ready-1
                container_image: example.invalid/ready:1
                gpu_check_script: tools/gpu_check_nvidia.sh
              pending:
                enabled: false
                backend: pending-backend
                runner_labels: pending-1
                container_image: example.invalid/pending:1
                gpu_check_script: tools/gpu_check_nvidia.sh
            """
        )

        selected = select_ci_backends.select_platforms(
            select_ci_backends.load_platforms(path), set(), all_enabled=True
        )

        self.assertEqual([entry["platform"] for entry in selected], ["ready"])

    def test_explicit_request_overrides_disabled(self):
        path = self.write_config(
            """
            platforms:
              pending:
                enabled: false
                backend: pending-backend
                runner_labels: pending-1
                container_image: example.invalid/pending:1
                gpu_check_script: tools/gpu_check_nvidia.sh
            """
        )

        selected = select_ci_backends.select_platforms(
            select_ci_backends.load_platforms(path), {"pending"}
        )

        self.assertEqual([entry["platform"] for entry in selected], ["pending"])

    def test_unknown_requested_platform_is_rejected(self):
        path = self.write_config(
            """
            platforms:
              ready:
                backend: ready-backend
                runner_labels: ready-1
                container_image: example.invalid/ready:1
                gpu_check_script: tools/gpu_check_nvidia.sh
            """
        )

        with self.assertRaises(ValueError):
            select_ci_backends.select_platforms(
                select_ci_backends.load_platforms(path), {"typo"}
            )

    def test_non_string_test_env_is_rejected(self):
        path = self.write_config(
            """
            platforms:
              broken:
                backend: broken-backend
                runner_labels: broken-1
                container_image: example.invalid/broken:1
                gpu_check_script: tools/gpu_check_nvidia.sh
                test_env:
                  SOME_FLAG: 1
            """
        )

        with self.assertRaises(ValueError):
            select_ci_backends.load_platforms(path)

    def labelled_config(self) -> Path:
        return self.write_config(
            """
            platforms:
              hygon:
                label: vendor/Hygon
                backend: hygon
                runner_labels: hygon-1
                container_image: example.invalid/hygon:1
                gpu_check_script: tools/gpu_check_nvidia.sh
              metax:
                label: vendor/MetaX
                backend: metax-maca3810
                runner_labels: metax-1
                container_image: example.invalid/metax:1
                gpu_check_script: tools/gpu_check_nvidia.sh
              nvidia:
                label: vendor/NVIDIA
                backend: nvidia-cuda133
                runner_labels: a100-1
                container_image: example.invalid/nvidia:1
                gpu_check_script: tools/gpu_check_nvidia.sh
              pending:
                enabled: false
                label: vendor/Pending
                backend: pending-backend
                runner_labels: pending-1
                container_image: example.invalid/pending:1
                gpu_check_script: tools/gpu_check_nvidia.sh
            """
        )

    def platforms_for(self, labels=(), all_enabled=False):
        platforms = select_ci_backends.load_platforms(self.labelled_config())
        selected = select_ci_backends.select_platforms(
            platforms, set(), set(labels), all_enabled
        )
        return [entry["platform"] for entry in selected]

    def test_nothing_is_selected_without_a_request(self):
        self.assertEqual(self.platforms_for(), [])
        self.assertEqual(self.platforms_for(["documentation", "size/Small"]), [])

    def test_a_pr_label_selects_only_its_platform(self):
        self.assertEqual(self.platforms_for(["vendor/Hygon"]), ["hygon"])
        self.assertEqual(
            self.platforms_for(["vendor/MetaX", "vendor/Hygon"]), ["hygon", "metax"]
        )
        self.assertEqual(self.platforms_for(["vendor/NVIDIA"]), ["nvidia"])

    def test_all_enabled_excludes_nvidia_and_disabled_platforms(self):
        self.assertEqual(self.platforms_for(all_enabled=True), ["hygon", "metax"])

    def test_a_change_under_the_backend_directory_selects_the_platform(self):
        platforms = select_ci_backends.load_platforms(self.labelled_config())
        base = "src/flaggems_vllm/runtime/backend"

        def run(*paths):
            selected = select_ci_backends.select_platforms(
                platforms, set(), set(), False, set(paths)
            )
            return [entry["platform"] for entry in selected]

        self.assertEqual(run(f"{base}/_hygon/ops/x.py"), ["hygon"])
        self.assertEqual(
            run(f"{base}/_metax/ops/x.py", f"{base}/_hygon/y"), ["hygon", "metax"]
        )
        self.assertEqual(run("src/flaggems_vllm/ops/add.py", "README.md"), [])
        model = "src/flaggems_vllm/models/minimax_m3"
        self.assertEqual(run(f"{model}/metax/ops/x.py"), ["metax"])
        self.assertEqual(run(f"{model}/common/ops/x.py"), [])
        self.assertEqual(run(f"{model}/common/ops/hygon/x.py"), [])
        # NVIDIA is label-only, and a disabled platform never runs.
        self.assertEqual(run(f"{base}/_nvidia/ops/x.py"), [])
        self.assertEqual(run(f"{base}/_pending/ops/x.py"), [])

    def test_path_and_label_requests_are_combined(self):
        platforms = select_ci_backends.load_platforms(self.labelled_config())
        selected = select_ci_backends.select_platforms(
            platforms,
            set(),
            {"vendor/NVIDIA"},
            False,
            {"src/flaggems_vllm/runtime/backend/_hygon/ops/x.py"},
        )
        self.assertEqual([e["platform"] for e in selected], ["hygon", "nvidia"])

    def test_default_platforms_run_only_when_defaults_are_included(self):
        path = self.write_config(
            """
            platforms:
              a100:
                backend: nvidia-cuda133
                runner_labels: a100-1
                container_image: example.invalid/a100:1
                run_by_default: true
                gpu_check_script: tools/gpu_check_nvidia.sh
              hygon:
                backend: hygon
                runner_labels: hygon-1
                container_image: example.invalid/hygon:1
                gpu_check_script: tools/gpu_check_nvidia.sh
            """
        )
        platforms = select_ci_backends.load_platforms(path)

        def run(include_defaults, **kwargs):
            selected = select_ci_backends.select_platforms(
                platforms, set(), include_defaults=include_defaults, **kwargs
            )
            return [entry["platform"] for entry in selected]

        self.assertEqual(run(False), [])
        self.assertEqual(run(True), ["a100"])
        # "all" still never picks NVIDIA; defaults add it back.
        self.assertEqual(run(False, all_enabled=True), ["hygon"])
        self.assertEqual(run(True, all_enabled=True), ["a100", "hygon"])

    def test_targeted_selection_skips_defaults_for_backend_only_or_labeled_prs(self):
        platforms = select_ci_backends.load_platforms(self.labelled_config())
        platforms["nvidia"]["run_by_default"] = True
        platforms["hygon"]["run_by_default"] = True
        platforms["metax"]["run_by_default"] = True

        def run(paths=(), labels=(), all_enabled=False, include_defaults=True):
            selected = select_ci_backends.select_platforms(
                platforms,
                set(),
                set(labels),
                all_enabled,
                set(paths),
                include_defaults=include_defaults,
            )
            return [entry["platform"] for entry in selected]

        # PR #2121 style: changing only one vendor backend runs only that backend.
        self.assertEqual(
            run(["src/flaggems_vllm/runtime/backend/_hygon/ops/persistent_topk.py"]),
            ["hygon"],
        )
        # Multiple vendor-only files run only those vendors.
        self.assertEqual(
            run(
                [
                    "src/flaggems_vllm/runtime/backend/_hygon/ops/a.py",
                    "src/flaggems_vllm/runtime/backend/_metax/ops/b.py",
                ]
            ),
            ["hygon", "metax"],
        )
        # Unknown/unconfigured vendor-only file does not fall back to all defaults.
        self.assertEqual(
            run(["src/flaggems_vllm/runtime/backend/_enflame/ops/a.py"]),
            [],
        )
        # Touching tests or shared code runs all default platforms.
        self.assertEqual(
            run(
                [
                    "src/flaggems_vllm/runtime/backend/_hygon/ops/persistent_topk.py",
                    "tests/test_persistent_topk.py",
                ]
            ),
            ["hygon", "metax", "nvidia"],
        )
        self.assertEqual(
            run(["src/flaggems_vllm/ops/grouped_topk.py"]),
            ["hygon", "metax", "nvidia"],
        )
        self.assertEqual(
            run(["src/flaggems_vllm/runtime/backend/__init__.py"]),
            ["hygon", "metax", "nvidia"],
        )
        # Explicit vendor/* label narrows selection to the labeled platform(s).
        self.assertEqual(
            run(["src/flaggems_vllm/ops/grouped_topk.py"], labels=["vendor/Hygon"]),
            ["hygon"],
        )
        self.assertEqual(
            run(
                ["src/flaggems_vllm/runtime/backend/_hygon/ops/a.py"],
                labels=["vendor/NVIDIA"],
            ),
            ["hygon", "nvidia"],
        )
        # Unrelated non-vendor label does not suppress defaults.
        self.assertEqual(
            run(
                ["src/flaggems_vllm/ops/grouped_topk.py"], labels=["ops", "size/Small"]
            ),
            ["hygon", "metax", "nvidia"],
        )
        # ci/all-vendors still selects all enabled defaults plus non-NVIDIA platforms.
        self.assertEqual(
            run(
                ["src/flaggems_vllm/runtime/backend/_hygon/ops/a.py"],
                all_enabled=True,
            ),
            ["hygon", "metax", "nvidia"],
        )

    def test_cli_emits_diagnostic_when_backend_only_matches_no_platform(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            changed_file = Path(tmpdir) / "changed.txt"
            changed_file.write_text(
                "src/flaggems_vllm/runtime/backend/_enflame/ops/a.py\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "select_ci_backends.py"),
                    "--config",
                    str(self.labelled_config()),
                    "--changed-files",
                    str(changed_file),
                    "--include-defaults",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
        self.assertEqual(json.loads(proc.stdout), {"include": []})
        self.assertIn("_enflame", proc.stderr)
        self.assertIn("no container jobs scheduled", proc.stderr)

    def test_non_boolean_run_by_default_is_rejected(self):
        path = self.write_config(
            """
            platforms:
              broken:
                backend: broken-backend
                runner_labels: broken-1
                container_image: example.invalid/broken:1
                gpu_check_script: tools/gpu_check_nvidia.sh
                run_by_default: "yes"
            """
        )

        with self.assertRaises(ValueError):
            select_ci_backends.load_platforms(path)

    def test_a_label_cannot_enable_a_disabled_platform(self):
        self.assertEqual(self.platforms_for(["vendor/Pending"]), [])

    def test_non_string_label_is_rejected(self):
        path = self.write_config(
            """
            platforms:
              broken:
                label: 1
                backend: broken-backend
                runner_labels: broken-1
                container_image: example.invalid/broken:1
                gpu_check_script: tools/gpu_check_nvidia.sh
            """
        )

        with self.assertRaises(ValueError):
            select_ci_backends.load_platforms(path)

    def test_label_json_requires_string_array(self):
        self.assertEqual(select_ci_backends.parse_labels("null"), set())
        with self.assertRaises(ValueError):
            select_ci_backends.parse_labels('{"a": 1}')

    def test_missing_required_field_is_rejected(self):
        path = self.write_config(
            """
            platforms:
              broken:
                backend: broken-backend
                runner_labels: broken-1
            """
        )

        with self.assertRaises(ValueError):
            select_ci_backends.load_platforms(path)

    def test_folded_image_is_collapsed_to_one_line(self):
        # A YAML folded scalar (`>-`) keeps the value on one logical line but
        # inserts a space at each fold, which would corrupt an image ref.
        path = self.write_config(
            """
            platforms:
              folded:
                backend: folded-backend
                runner_labels: folded-1
                container_image: >-
                  example.invalid/some/rather/long/path/vllm:1.2.3-tag
                container_options: >-
                  --ipc=host
                  --privileged
                gpu_check_script: tools/gpu_check_nvidia.sh
            """
        )

        entry = select_ci_backends.select_platforms(
            select_ci_backends.load_platforms(path), set(), all_enabled=True
        )[0]

        self.assertEqual(
            entry["container_image"],
            "example.invalid/some/rather/long/path/vllm:1.2.3-tag",
        )
        self.assertEqual(entry["container_options"], "--ipc=host --privileged")

    def test_non_boolean_install_with_setup_sh_is_rejected(self):
        path = self.write_config(
            """
            platforms:
              broken:
                backend: broken-backend
                runner_labels: broken-1
                container_image: example.invalid/broken:1
                gpu_check_script: tools/gpu_check_nvidia.sh
                install_with_setup_sh: "yes"
            """
        )

        with self.assertRaises(ValueError):
            select_ci_backends.load_platforms(path)


class RepositoryCiBackendsConfigTest(unittest.TestCase):
    """Guard the checked-in config, not just the loader."""

    def setUp(self):
        self.platforms = select_ci_backends.load_platforms(CONFIG_PATH)
        # Name every platform so the checks below cover the whole config.
        self.selected = select_ci_backends.select_platforms(
            self.platforms, set(self.platforms)
        )

    def test_config_loads_and_selects_the_enabled_platforms(self):
        self.assertEqual(
            [entry["platform"] for entry in self.selected],
            ["hygon", "thead", "ascend", "iluvatar", "metax", "mthreads", "nvidia"],
        )

    def test_test_env_round_trips_as_json(self):
        # The workflow consumes this with fromJSON(matrix.test_env), which
        # fails the whole job if the value is not valid JSON.
        by_platform = {entry["platform"]: entry for entry in self.selected}
        for entry in self.selected:
            with self.subTest(platform=entry["platform"]):
                self.assertIsInstance(json.loads(entry["test_env"]), dict)
        self.assertEqual(
            json.loads(by_platform["mthreads"]["test_env"]),
            {"FLAGTREE_BACKEND": "mthreads"},
        )
        self.assertEqual(
            json.loads(by_platform["hygon"]["test_env"]),
            {"AMDGCN_USE_BUFFER_OPS": "0"},
        )

    def test_every_platform_has_a_vendor_label(self):
        # Every enabled vendor platform needs a vendor/* label so it can be
        # scheduled by hand without `ci/all-vendors`. The disabled `nvidia`
        # A100 entry is reserved for `triton-test` and must not carry
        # `vendor/NVIDIA` (which belongs to H20 in `.github/backends.json`).
        for name, entry in self.platforms.items():
            with self.subTest(platform=name):
                if name == "nvidia":
                    self.assertFalse(entry.get("enabled", True))
                    self.assertFalse(entry.get("run_by_default", False))
                    self.assertEqual(entry.get("label", ""), "")
                else:
                    self.assertTrue(entry.get("label", "").startswith("vendor/"))

    def test_each_platform_maps_to_an_existing_backend_directory(self):
        # Path routing keys on the vendor prefix of `backend`; a typo would
        # make the platform unreachable by path.
        for name, entry in self.platforms.items():
            if entry["backend"].startswith("nvidia"):
                continue
            vendor = entry["backend"].split("-", maxsplit=1)[0]
            directory = REPO_ROOT / "src/flaggems_vllm/runtime/backend" / f"_{vendor}"
            with self.subTest(platform=name):
                self.assertTrue(directory.is_dir(), directory)

    def test_all_primary_platforms_run_by_default(self):
        defaults = [
            name
            for name, entry in self.platforms.items()
            if entry.get("run_by_default")
        ]
        self.assertEqual(
            defaults,
            ["hygon", "thead", "ascend", "iluvatar", "metax", "mthreads"],
        )

    def test_nvidia_a100_is_excluded_from_vendor_backend_tests(self):
        selected_default = select_ci_backends.select_platforms(
            self.platforms,
            set(),
            labels={"vendor/NVIDIA"},
            all_enabled=True,
            changed_files={"src/flaggems_vllm/runtime/backend/_nvidia/ops/x.py"},
            include_defaults=True,
        )
        self.assertNotIn("nvidia", [entry["platform"] for entry in selected_default])
        # Explicit `--only nvidia` still resolves the A100 container for
        # `triton-test` and `random-test.yaml`.
        selected_only = select_ci_backends.select_platforms(self.platforms, {"nvidia"})
        self.assertEqual([entry["platform"] for entry in selected_only], ["nvidia"])

    def test_capability_smoke_test_paths_exist(self):
        capabilities = json.loads(CAPABILITIES_PATH.read_text(encoding="utf-8"))
        for backend, entry in capabilities["backends"].items():
            for path in (*entry.get("smoke_tests", []), *entry.get("tests_allow", [])):
                with self.subTest(backend=backend, path=path):
                    self.assertTrue((REPO_ROOT / path).is_file(), path)

    def test_container_images_have_no_embedded_whitespace(self):
        for entry in self.selected:
            with self.subTest(platform=entry["platform"]):
                self.assertNotIn(" ", entry["container_image"])

    def test_arc_platforms_do_not_declare_container_volumes(self):
        # The ARC `k8s-novolume` hook cannot bind-mount host paths. Ascend's
        # flagcicd-910c runner uses Docker and needs host driver/tool mounts
        # (run 49428839513), so the ARC restriction does not apply to it.
        for name, entry in self.platforms.items():
            if name == "ascend":
                continue
            with self.subTest(platform=name):
                self.assertEqual(entry.get("container_volumes") or [], [])

    def test_gpu_check_scripts_exist(self):
        for name, entry in self.platforms.items():
            with self.subTest(platform=name):
                self.assertTrue((REPO_ROOT / entry["gpu_check_script"]).is_file())

    def test_backends_are_known_to_the_capability_policy(self):
        # run_ci_targets.py falls back to the fail-closed defaults for an
        # unknown backend, which would silently drop every test. Keep the two
        # files in sync instead.
        capabilities = json.loads(CAPABILITIES_PATH.read_text(encoding="utf-8"))
        for name, entry in self.platforms.items():
            with self.subTest(platform=name):
                self.assertIn(entry["backend"], capabilities["backends"])

    def test_nvidia_platform_installs_through_setup_sh(self):
        by_platform = {entry["platform"]: entry for entry in self.selected}
        nvidia = by_platform["nvidia"]
        self.assertEqual(nvidia["runner_labels"], "nvidia-a100-1")
        self.assertEqual(nvidia["container_image"], "nvcr.io/nvidia/vllm:26.10-py3")
        # Platforms that install through setup.sh --no-venv (FlagTree or Triton);
        # iluvatar keeps the image's compiler and only gets an editable install.
        expected_setup_sh = {"nvidia", "hygon", "thead", "ascend", "metax", "mthreads"}
        for name, entry in by_platform.items():
            with self.subTest(platform=name):
                if name in expected_setup_sh:
                    self.assertTrue(entry["install_with_setup_sh"])
                else:
                    self.assertFalse(entry["install_with_setup_sh"])


if __name__ == "__main__":
    unittest.main()
