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

"""Run tools/run_tests.py with optional baseline comparison for random-test."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def resolve_git_ref(repo_root: Path, base_ref: str) -> str:
    for candidate in (base_ref, f"origin/{base_ref}"):
        proc = subprocess.run(
            ["git", "rev-parse", "--verify", f"{candidate}^{{commit}}"],
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    raise RuntimeError(f"cannot resolve git ref {base_ref!r} in {repo_root}")


def run_suite(
    repo_dir: Path,
    *,
    ops: str,
    gpus: str,
    output_dir: Path,
) -> int:
    env = os.environ.copy()
    src_dir = str(repo_dir / "src")
    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{pythonpath}" if pythonpath else src_dir
    cmd = [
        sys.executable,
        str(repo_dir / "tools/run_tests.py"),
        "--ops",
        ops,
        "--gpus",
        gpus,
        "--dump-output",
        "--color",
        "never",
        "--output-dir",
        str(output_dir),
    ]
    proc = subprocess.run(cmd, cwd=repo_dir, env=env, check=False)
    return proc.returncode


def generate_summary(
    repo_root: Path,
    *,
    results_dir: Path,
    ops: str,
    compare: bool,
) -> str:
    op_list = [op.strip() for op in ops.split(",") if op.strip()]
    psum = str(repo_root / "tools/psum_text")
    sections: list[str] = []

    if compare and len(op_list) == 1:
        report = results_dir / "report.md"
        proc = subprocess.run(
            [
                sys.executable,
                psum,
                "--format",
                "markdown",
                "--single",
                "--compare",
                "--output",
                str(report),
                str(results_dir),
            ],
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and report.is_file():
            sections.append(report.read_text(encoding="utf-8"))
        elif proc.stdout or proc.stderr:
            sections.append(proc.stdout + proc.stderr)
    elif compare:
        for label, sub in (("Before", "before"), ("After", "after")):
            report = results_dir / f"report_{sub}.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    psum,
                    "--format",
                    "markdown",
                    "--output",
                    str(report),
                    str(results_dir / sub),
                ],
                cwd=repo_root,
                text=True,
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and report.is_file():
                sections.append(f"### {label}\n\n" + report.read_text(encoding="utf-8"))
    else:
        cmd = [sys.executable, psum, "--format", "markdown"]
        if len(op_list) == 1:
            cmd.append("--single")
        report = results_dir / "report.md"
        cmd.extend(["--output", str(report), str(results_dir)])
        proc = subprocess.run(
            cmd, cwd=repo_root, text=True, capture_output=True, check=False
        )
        if proc.returncode == 0 and report.is_file():
            sections.append(report.read_text(encoding="utf-8"))
        elif proc.stdout or proc.stderr:
            sections.append(proc.stdout + proc.stderr)

    return "\n".join(sections).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops", required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--base-ref", default="")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    results_dir = args.results_dir.resolve()
    if results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    base_ref = args.base_ref.strip()
    exit_code = 0

    if not base_ref:
        exit_code = run_suite(
            repo_root, ops=args.ops, gpus=args.gpus, output_dir=results_dir
        )
        summary = generate_summary(
            repo_root, results_dir=results_dir, ops=args.ops, compare=False
        )
    else:
        after_dir = results_dir / "after"
        before_dir = results_dir / "before"
        rc_after = run_suite(
            repo_root, ops=args.ops, gpus=args.gpus, output_dir=after_dir
        )

        base_sha = resolve_git_ref(repo_root, base_ref)
        with tempfile.TemporaryDirectory(prefix="random_test_base_") as tmpdir:
            base_dir = Path(tmpdir) / "repo"
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(base_dir), base_sha],
                cwd=repo_root,
                check=True,
            )
            try:
                rc_before = run_suite(
                    base_dir, ops=args.ops, gpus=args.gpus, output_dir=before_dir
                )
            finally:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(base_dir)],
                    cwd=repo_root,
                    check=False,
                )

        exit_code = rc_after if rc_after != 0 else rc_before
        summary = generate_summary(
            repo_root, results_dir=results_dir, ops=args.ops, compare=True
        )

    if summary:
        print(summary)
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as handle:
                handle.write(summary + "\n")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
