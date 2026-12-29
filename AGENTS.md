<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# AGENTS.md

Guidance for AI coding agents (Claude Code, Gemini, Copilot, Codex, Cursor, etc.)
working in this repository. Human contributors may also find it useful.

## Project overview

**FlagGems-vllm** is a high-performance operator library for vLLM, part of
[FlagOS](https://flagos.io/). Operators are written in the
[Triton](https://github.com/openai/triton) programming language (FlagTree in
production) and target multiple hardware backends (NVIDIA by default).

The Python package is `flaggems_vllm` and lives under `src/`. It exposes
vLLM-scenario fused kernels — e.g. `flaggems_vllm.grouped_topk`,
`flaggems_vllm.fused_experts_impl`, `flaggems_vllm.ops.moe_align_block_size`.

### Relationship with sibling repos

- **FlagGems** — general-purpose operator backend; registers ops into PyTorch
  dispatch via `flag_gems.enable()` / `flag_gems.use_gems()`.
- **FlagGems-vllm** (this repo) — vLLM-specific fused kernels plus aligned
  tests/benchmarks. Exposes ops through the `flaggems_vllm` package.
- **vllm-plugin-fl** — the vLLM plugin layer; calls `flag_gems.enable()` for
  general ops and imports `flaggems_vllm.<operator>()` for vLLM fused kernels.

Call flow: `vLLM -> vllm-plugin-fl -> flag_gems.enable() + flaggems_vllm.<op>()`.

## Repository layout

```
src/flaggems_vllm/
  __init__.py              # top-level public operator exports
  config.py                # C-extension detection
  ops/                     # operator implementations (one file per op, mostly)
    __init__.py            # re-exports every public op + __all__
    <op>.py                # host dispatch + Triton kernels for <op>
    DSA/  FLA/  mhc/        # grouped op families (subpackages)
  runtime/
    __init__.py            # device detection, get_tuned_config(), torch_device_fn
    configloader.py        # loads tune_configs.yaml / heuristics configs
    backend/_<vendor>/     # per-vendor config: tune_configs.yaml, heuristics, arch dirs
  utils/                   # libentry, libtuner, triton helpers, codegen, dtype utils
  testing/
tests/                     # functional tests: tests/test_<op>.py (+ test_FLA/, test_DSA/)
  conftest.py              # pytest hooks, --quick / --ref / --record options
  accuracy_utils.py        # to_reference(), gems_assert_* comparison helpers
benchmark/                 # perf tests: benchmark/test_<op>.py (+ conftest, base, consts)
  core_shapes.yaml         # recommended shapes per op
tools/                     # setup.sh (env bootstrap), select_tests.py (CI selection), etc.
workflow.md                # MANDATORY operator-development protocol (read before coding ops)
```

Supported backend vendor dirs live under `src/flaggems_vllm/runtime/backend/`:
`_nvidia` (default), `_amd`, `_metax`, `_iluvatar`, `_cambricon`, `_ascend`,
`_hygon`, `_mthreads`, `_kunlunxin`, and others. NVIDIA additionally has
`ampere/` and `hopper/` arch subdirs.

## Environment & installation

Requires Python ≥ 3.8 (CI uses 3.11/3.12), `torch>=2.6.0`, Triton/FlagTree, and
(for most tests/benchmarks) a CUDA-capable GPU plus vLLM.

```shell
# Build deps
pip install -U "setuptools>=64,<82" wheel packaging

# Editable install (dev)
pip install --no-build-isolation -e .
# With base test extras (pytest, scipy, einops, distro)
pip install --no-build-isolation -e '.[test]'
# NVIDIA also needs the CUDA-only extra
pip install --no-build-isolation -e '.[test,test-nvidia]'
```

Multi-backend environment bootstrap (creates a `uv` venv, installs the vendor
torch stack + vLLM, installs this repo, optionally swaps Triton for FlagTree,
runs smoke tests). Profiles live in `src/flaggems_vllm/backends.yaml`:

```shell
bash tools/setup.sh --list            # profiles and aliases
bash tools/setup.sh nvidia            # or ascend, metax, hygon, ...
source tools/setup.sh nvidia          # create and activate in one step
bash tools/setup.sh --no-venv ascend  # inside a vendor image
```

Backend profiles are selected positionally (or through `DNN_VENDOR` /
`FLAGGEMS_VENDOR`); `VLLM_PACKAGE`, `VLLM_VERSION`, `COMPILER`, `CUDA_HOME`
and the other variables in `src/flaggems_vllm/backends.yaml` override the
defaults. `VLLM_PLUGINS=fl` selects the FlagOS plugin when multiple vLLM
plugins are installed. See the
[Installation Guide](docs/content/en/getting-started/install.md) for the
manual no-venv path.

## Running tests

`pytest.ini` sets `pythonpath = src` and `testpaths = tests`, so a plain
`pytest` works from the repo root. CI and the README also pass `PYTHONPATH=src`
explicitly — do the same if invoking from elsewhere.

```shell
# Discover / import smoke check (do this first)
pytest -q tests --collect-only

# Fast functional validation
pytest -q tests --quick

# A single operator
pytest -v -s tests/test_grouped_topk.py
pytest -q tests/test_fused_inv_rope_fp8_quant.py --quick
```

Test options (from `tests/conftest.py`): `--quick` (small shape/dtype set),
`--ref {device|cpu}` (reference device), `--record {none|log|json}` +
`--output` (result capture; JSON default `accuracy_result.json`).

Most tests `skipif(not torch.cuda.is_available())` and compare against a
reference (often vLLM's own op) via `tests/accuracy_utils.py`
(`to_reference`, `gems_assert_equal`, `gems_assert_close`).

## Running benchmarks

```shell
pytest -q benchmark --collect-only
# Fast smoke: core shapes, 1 iter, 1 warmup
pytest -q benchmark/test_grouped_topk.py --level core --iter 1 --warmup 1
```

Benchmark options (from `benchmark/conftest.py`): `--level
{comprehensive|core}`, `--mode {kernel|operator|wrapper}`, `--warmup`, `--iter`,
`--dtypes`, `--metrics`, `--shape_file`, `--parallel N` (multi-GPU),
`--record`/`--output` (JSON default `benchmark_result.json`). Shapes come from
`benchmark/core_shapes.yaml`.

SpeedUp convention: `SpeedUp = latency_vllm_baseline / latency_flaggems`.
Acceptance target for key shapes is `SpeedUp >= 0.9`.

## Code style & linting

`pre-commit` runs on all commits and in CI (`rule-check-required` job in
`rule-check.yaml`; PRs lint only the changed files, pushes to `main` lint all).

```shell
pip install pre-commit
pre-commit run --all-files
```

Configured hooks (`.pre-commit-config.yaml`):
- **black** — line length 88 (`pyproject.toml`).
- **isort** — `--profile black`.
- **flake8** — max line length **120**, ignores `F405,E731,W503,E203,E704`
  (`.flake8`).
- trailing-whitespace, end-of-file-fixer, check-yaml, check-added-large-files.

Note the two line-length numbers: black formats to 88, flake8 only errors above
120. Match the style of surrounding code.

## Operator development protocol — READ `workflow.md` FIRST

`workflow.md` is the **mandatory execution protocol** for adding or modifying an
operator. This repository hosts specialized and fused operators for the vLLM
repository and **does not accept general PyTorch operators**; therefore, operators
do not need to align with PyTorch (general PyTorch ops belong in FlagGems).
Operators align directly with vLLM operators, native CUDA/C++ kernels, or model
reference implementations.

It defines hard gates (G0–G7) and the
acceptance/delivery format. Key rules an agent MUST honor:

1. **No torch compute fallback** (`NO_TORCH_COMPUTE_FALLBACK = true`).
   Production paths (impl, host dispatch, helpers, fallback, unsupported) allow
   calling memory operators in PyTorch (`torch.empty*`, `torch.zeros*`), creation
   and copy operators (`contiguous`, `clone`, `copy_`), metadata reads
   (shape/stride/dtype/device), and true no-copy views. Calling FlagGems
   (`flag_gems`) operators is allowed. Otherwise, calling `torch` compute/cast
   ops (`torch.<op>`, `torch.nn.functional.*`, `torch.ops.aten.*`, or `Tensor`
   methods that emit kernels like `matmul`, `sum`, `to`) to implement computation
   is strictly forbidden. Unsupported paths must raise `NotImplementedError`,
   never silently fall back to torch.
   `torch` reference implementations are allowed **only** in tests/benchmarks,
   and must never be imported by production code.

2. **Standard code drop points** when adding an op `<op>`:

   | Purpose | Path |
   | --- | --- |
   | Operator metadata | `conf/operators.yaml` |
   | Operator implementation | `src/flaggems_vllm/ops/<op>.py` |
   | NVIDIA autotune config | `src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml` |
   | Functional test | `tests/test_<op>.py` |
   | Performance benchmark | `benchmark/test_<op>.py` |
   | Op export | `src/flaggems_vllm/ops/__init__.py` (import + `__all__`) |
   | Top-level export | `src/flaggems_vllm/__init__.py` |

   An op is not "done" until it is exported and documented in `conf/operators.yaml`.

3. **Autotune is not optional.** Any kernel exposing perf params (`BLOCK_*`,
   `TILE_*`, `num_warps`, `num_stages`, `num_ctas`, ...) should, on the NVIDIA
   backend, go through `runtime.get_tuned_config("<name>")` + `@libtuner(...)`,
   with the config present in `tune_configs.yaml`. Exemptions must be stated
   explicitly.

4. Design **host dispatch before kernels**: normalize args, route by
   dtype/layout/shape, handle empty/identity early returns, define the autotune
   key, and handle unsupported paths — all without torch compute.

Reading order for op work: `workflow.md` → `optimization.md` → `deep_opt.md`
(the latter two are referenced by the protocol; consult them when present).

### Existing patterns to follow

- Ops use `@libentry()` + `@libtuner(configs=..., key=[...], strategy=[...])` +
  `@triton.jit` (see `src/flaggems_vllm/ops/moe_align_block_size.py`).
- Optional TLE (Triton experimental language extensions) paths gate on
  `has_triton_tle(...)` and fall back gracefully.
- Tests mark each case with a per-op marker (e.g. `@pytest.mark.grouped_topk`),
  parametrize dtype/shape, honor `cfg.QUICK_MODE`, and compare against a
  reference through `accuracy_utils`.

## CI

`.github/workflows/rule-check.yaml` and `.github/workflows/unittest.yaml`:
1. **rule-check-required** (`.github/workflows/rule-check.yaml`) — one job for
   style and rule checks, named to match FlagGems. pre-commit uses a cached hook
   environment; PRs lint only the changed files (`--from-ref/--to-ref`) and
   pushes to `main` run `--all-files`. It also runs the CI helper tests, the
   no-torch-fallback check, and on PRs the operator rule checks in
   `tools/ci_checks/`.
2. **select targets** — `tools/select_tests.py` maps changed files to the
   relevant `tests/`/`benchmark/` targets (edits to `pyproject.toml`,
   `pytest.ini`, `tools/setup.sh`, or the CI file trigger an env smoke set).
   Runs independently of `rule-check-required`.
3. **triton-test & backend-tests** — A100 runs upstream Triton (`COMPILER=triton`)
   in the NGC vLLM container under `triton-test`, separate from vendor
   `backend-tests`. NVIDIA H20 (`nvidia-cuda133`) runs inside `backend-tests`
   through `.github/workflows/backend-test-matrix.yaml` -> `backend-test.yaml`
   (setup via `tools/setup.sh`, GPU check, preflight), after select targets:
   `pytest -q <selected> --quick` and `pytest -q <benchmarks> --level core`.
   Fork PRs (excluding `dependabot[bot]`) run both `triton-test` and
   `backend-tests` (including H20) by default when tests are selected.
4. **unittest-required** — gate job (named as in FlagGems) that fails when an
   expected accelerator job failed or was skipped. Require this one in branch
   protection, not the individual jobs. `tools/ci_checks/check_workflow_policy.py`
   checks that it covers every job and that each `ubuntu-latest` job has a
   `timeout-minutes`.

### Keeping `ubuntu-latest` usage low

GitHub-hosted `ubuntu-latest` runners are shared, so every PR-triggered job
that lands on one competes with other PRs for a slot and pays its own checkout,
Python setup and dependency install.

- Before adding a new PR-triggered `ubuntu-latest` job or workflow, check
  whether its steps can be appended to an existing one (for example the
  `rule-check-required` job in `rule-check.yaml`). Merge them when they share a checkout
  and toolchain and neither needs to gate the other.
- Keep jobs separate when they need different permissions, a different
  trigger (`pull_request_target`, `workflow_call`), or must start before or
  after another job through `needs`.
- A merged job keeps one check name. Before renaming or removing a job, check
  the branch ruleset for required status checks that reference the old name.
- In a merged job, use `continue-on-error: true` with a final step that reads
  `steps.<id>.outcome`, so one failing check does not skip the rest.
- Give every `ubuntu-latest` job `timeout-minutes`, cache tool environments
  (pip, pre-commit), and restrict PR checks to changed files where the check
  allows it.

When you add an op, keep source↔test↔benchmark names aligned so
`select_tests.py` picks them up (it infers `test_<stem>.py` from the source
stem; non-standard names need an explicit entry in that script).

## Quick reference

| Task | Command |
| --- | --- |
| Install (dev) | `pip install --no-build-isolation -e '.[test]'` |
| Lint / format | `pre-commit run --all-files` |
| Collect tests | `pytest -q tests --collect-only` |
| Fast tests | `pytest -q tests --quick` |
| One test | `pytest -v -s tests/test_<op>.py` |
| Benchmark smoke | `pytest -q benchmark/test_<op>.py --level core --iter 1 --warmup 1` |
| Full GPU setup | `bash tools/setup.sh <backend>` (or `source` to activate) |

License: Apache 2.0 (`LICENSE`).
