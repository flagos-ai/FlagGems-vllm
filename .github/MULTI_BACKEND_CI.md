# Multi-backend CI operations

The multi-backend workflow intentionally separates environment validation from
operator capability testing. A backend is not assumed to support every test or
benchmark merely because FlagGems can create its vendor environment.

## Scheduling and trust boundary

- `unittest.yaml` starts with a `preprocess` job that decides everything else.
  On a pull request it first waits for `triage.yaml` to finish on the same
  commit (`wait-for-triage`), then reads the PR labels from the GitHub API.
  Triage applies the path labels in a separate `pull_request_target` run, so
  the labels in the event payload can be stale. If the wait or the lookup
  fails, the job falls back to the payload labels.
- The `python-op`, `backend-tests` and `vendor-container-tests` jobs decide in
  their own `if:` whether to run, from the `preprocess` outputs (`should_run`,
  the backend matrices and the fresh `labels`). The trust rules are written
  there and checked by `CiWorkflowPolicyTest` in `tools/test_ci_helpers.py`.
- Pull requests select a non-NVIDIA backend either through the exact `label`
  values in `.github/backends.json` or by changing a path
  under `src/flaggems_vllm/runtime/backend/_<vendor>/`. Automatic path
  inference is limited to profiles with `auto_select: true` in the local
  capability policy, so a runner/profile must pass explicit bring-up before
  becoming an automatic required check. An exact vendor label still schedules
  an unvalidated profile for an explicit bring-up or revalidation run.
- `ci/all-vendors` selects every enabled non-NVIDIA backend. Use it only for a
  deliberate maintainer-approved validation run.
- Pull requests run correctness tests only. Selected core benchmarks run on
  `main` pushes or when `run_benchmarks` is selected in `workflow_dispatch`.
- `ci/nvidia` opts a fork pull request into the persistent H20 nvidia lane.
  Only repository collaborators with write access can add the label; treat it
  as an explicit maintainer trust decision before running fork-controlled
  code on H20. Same-repository pull requests do not need this label.
- `workflow_dispatch` can select all non-NVIDIA backends with
  `run_non_nvidia`; it also runs the H20 preflight/baseline so the result has
  a known reference lane.
- During backend bring-up, a `main` push does not automatically select every
  non-NVIDIA backend. Enable that fan-out only after every production runner
  has passed its individual validation.
- Fork pull requests may enter selected non-NVIDIA self-hosted jobs without a
  per-run maintainer gate. H20 remains restricted to same-repository pull
  requests by default, or to fork pull requests labeled `ci/nvidia`.
  Dependabot pull requests remain excluded.
- Treat every file in a fork checkout as arbitrary code, including workflow
  files, local actions, package build hooks, setup scripts, and tests. Every
  non-NVIDIA runner exposed to this public repository must therefore be a
  one-job disposable environment with no secrets, persistent workspace,
  internal-network access, cloud metadata, host Docker socket, or production
  credentials. Deregistering an ephemeral runner is not enough: destroy or
  reimage the worker after the job.
- The currently pinned FlagGems reusable workflow accepts its runner label
  from the caller. Runner-group workflow restrictions and caller-side guards
  do not make a persistent machine safe from a malicious fork. Do not merge
  this mode while any matching vendor runner retains sensitive state.
- Do not use `pull_request_target` to check out and execute fork code.

The repository must provide these labels (spelling and case are significant):

```text
vendor/Ascend
vendor/Cambricon
vendor/Enflame
vendor/Hygon
vendor/Iluvatar
vendor/Kunlunxin
vendor/MetaX
vendor/MooreThreads
vendor/SpacemiT
vendor/Sunrise
vendor/THead
vendor/TsingMicro
ci/all-vendors
ci/nvidia
```

`vendor/THead` follows the backend registry exactly; do not use
`vendor/Thead`.

## Capability rollout

`.github/backend-capabilities.json` is fail closed. Unknown backends are not
automatically selected by backend source-path changes, receive an empty
operator allowlist, and cannot run benchmarks. Exact vendor labels,
`ci/all-vendors`, and the explicit all-backend workflow dispatch bypass only
the automatic-selection gate; the setup and portable preflight remain
mandatory. The setup action runs `tools/check_backend_env.py`, which verifies
imports, the configured vendor, device discovery, and a small float32
allocation/addition.

After a backend passes the preflight on a trusted same-repository branch, set
`auto_select: true` and add only tests confirmed on that hardware to its
`tests_allow` list. Enable and allowlist benchmarks separately after
correctness is stable. Automatic selection also requires the self-hosted
runner to satisfy the disposable/no-secrets trust boundary described below.
The NVIDIA H20 profile is the only initial `allow_all_tests` profile.

Optional `tests_exclude` and `benchmarks_exclude` arrays contain exact repository
paths and default to empty. Exclusions take precedence over both explicit
allowlists and `allow_all_*`, without enabling tests or benchmarks otherwise
denied by the policy. The NVIDIA profile excludes the Ascend-only slot-mapping
test and benchmark. When filtering leaves no approved targets, the runner logs
that result and does not launch pytest; nonzero exits from approved pytest
commands still fail the job.

`iluvatar` currently allows only `tests/test_mul.py` so PR #50 can provide its
first hardware validation; a failure must be fixed or the candidate removed,
not hidden by widening or bypassing the policy.

The generic preflight is not a substitute for a vendor health query. In
particular, the current SpacemiT descriptor exposes a CPU-compatible device
name. Enflame, SpacemiT, and Sunrise should gain dedicated `gpu_check` scripts
in FlagGems before their hardware availability is considered fully verified.

## Reuse contract

This repository is self-contained; CI does not check out or call anything from
the FlagGems repository (`tools/test_ci_helpers.py` enforces this for
`.github/workflows` and `.github/actions`). `flag-gems` is still installed as a
runtime package by `tools/setup.sh`.

1. `.github/backends.json` supplies `backend`, `runner_label`, `label`,
   `gpu_check`, and `enabled` for the `backend-tests` lane. The H20
   `python-op` job passes the same inputs by hand and is not in this file.
2. `.github/workflows/backend-test.yaml` is the reusable job for one backend
   (including H20) on a bare self-hosted runner. It checks out this repository and runs the
   local `setup-flaggems` action.
3. `.github/actions/setup-flaggems/action.yml` runs `tools/setup.sh <backend>`
   to build the vendor environment in `$GITHUB_WORKSPACE/.venv` (torch stack,
   vLLM, this repository editable, test dependencies), then exports it for the
   following steps.
4. `.github/backend-capabilities.json` records automatic-routing readiness and
   the FlagGems-vllm tests proven on each backend. It is not a second backend
   registry.

To add a backend, add a profile to `src/flaggems_vllm/backends.yaml`, an entry
to `.github/backends.json`, and a `tools/gpu_check_<vendor>.sh` health script.

## Container CI lane and FlagOps consolidation

Container platforms are chosen from the change itself, as on the bare-runner
lane. A pull request that touches `src/flaggems_vllm/runtime/backend/_<vendor>/`
runs that vendor's platform (`_hygon`, `_thead`, `_ascend`, `_iluvatar`,
`_metax`, `_mthreads`). To run a platform without touching its directory, add its
`vendor/*` label by hand (the `label` field in `ci-backends.yaml`:
`vendor/Hygon`, `vendor/THead`, `vendor/Ascend`, `vendor/Iluvatar`, `vendor/MetaX`,
`vendor/MooreThreads`, `vendor/NVIDIA`). `ci/all-vendors` and the
`run_non_nvidia` dispatch input select every platform except NVIDIA. A
platform with `run_by_default: true` (the A100 `nvidia` platform) also runs
whenever the change selects any test, without a label. NVIDIA is never chosen by
path, so `_nvidia/` changes alone do not trigger it. A label also runs the
platform on a docs-only change. No tests are selected then, so the job only
installs the package and checks the accelerator, which validates the runner and
image. Only users with triage access can add labels.

`vendor-container-tests` in `unittest.yaml` runs per-PR smoke tests inside
vendor-published vLLM images. Its runner/image data lives in
`.github/configs/ci-backends.yaml` and is resolved by
`tools/select_ci_backends.py`.

The Ascend `flagcicd-910c` runner uses Docker. Its container mounts the host's
driver, DCMI libraries and `npu-smi`, and exposes `/dev/davinci0` through
`/dev/davinci15` plus the management devices. Keep these mounts in the Ascend
platform entry; the empty-volume restriction for ARC runners using the
`k8s-novolume` hook does not apply to this runner.

Three config sets now coexist, and they are deliberately not merged:

| File | Drives | Runners / images |
| --- | --- | --- |
| `.github/backends.json` | `backend-tests` | bare runners, env built by `tools/setup.sh`; only backends without a container platform |
| `.github/configs/ci-backends.yaml` | `vendor-container-tests` | specific runners, vendor and NGC vLLM images |
| `.github/configs/backends/*.yaml` | `ops-test.yaml` (periodic full suite) | `*-flaggems-weekly` runners, internal harbor images |

A backend that has a platform in `ci-backends.yaml` (hygon, thead, ascend-cann900,
iluvatar, metax-maca3810, mthreads-musa520) is deprecated on the bare-runner
lane and has been removed from `backends.json`; `tools/test_ci_helpers.py`
fails if one reappears in both. Those backends are no longer path-routed
(`auto_select`); the container lane routes them by path or label, see below.

Keeping the three apart is intentional: a per-PR smoke test and a multi-hour weekly
sweep differ in runner, image, timeout and blast radius, so one shared file
would couple two lanes that need to fail independently.

The duplication worth removing is between *repositories*, not between these
lanes. `flagos-ai/FlagOps` is the designated home for org-wide CI assets; its
`actions/setup-project/action.yml` is already described as "Generalized from
FlagGems setup-flaggems for org-wide reuse", and `.github/workflows/ci-shared.yml`
is a reserved placeholder. Consolidate in this order, highest certainty first:

1. **GPU health checks.** `tools/gpu_check_*.sh` are near-identical copies of
   FlagGems' versions. Move them to FlagOps and reference them from both
   repositories. This is pure duplication with no caller-specific behavior.
2. **Runner/image data.** `ci-backends.yaml` intentionally mirrors the
   `platforms.<name>` schema of FlagOps'
   `flagos-user-tests/resource_map.yaml`, so promoting it to FlagOps means
   changing the read path in `select_ci_backends.py`, not rewriting the
   workflow.
3. **Job skeleton.** Fill `FlagOps/.github/workflows/ci-shared.yml` with the
   "resolve targets -> start container -> install -> test -> summarize"
   skeleton, leaving each caller to supply its backend config and test command.

Two cautions learned from the current layout:

- Do **not** replace `.github/actions/checkout-retry` with FlagOps'
  same-named action. The local copy pins the immutable `github.sha`, sets
  `persist-credentials: false`, and skips a completed checkout; the FlagOps
  version uses `github.ref` and keeps credentials. Swapping it is a security
  regression for fork pull requests. Reconcile by hardening the FlagOps action
  first.
- Do not pull NVIDIA into the container lane. `python-op` runs on the H20
  host through `tools/setup.sh` and benefits from the uv cache and FlagTree
  swap that script performs; containerizing it would buy nothing and lose that.

GitHub documents that a called workflow can use only self-hosted runners made
available in the caller repository's context. Sharing an organization alone
does not grant runner access:
https://docs.github.com/en/actions/reference/workflows-and-actions/reusing-workflow-configurations

## Runner installation and access

### 1. Create organization runner groups

As a `flagos-ai` organization owner, open `Settings -> Actions -> Runner
groups -> New runner group`. Prefer one group per vendor or security domain,
for example `flaggems-ascend`, `flaggems-kunlunxin`, and `flaggems-metax`.

For each non-NVIDIA group:

1. Set repository access to `Selected repositories`.
2. Allow `flagos-ai/FlagGems-vllm`; runner eligibility is evaluated in the
   caller repository's context. Also allow `flagos-ai/FlagGems` only if its
   own CI must use the same runner group.
3. Explicitly allow public repositories; GitHub disables public-repository
   access to runner groups by default.
4. Where workflow restrictions are available, choose `Selected workflows`
   and allow this repository's reusable workflow:

   ```text
   flagos-ai/FlagGems-vllm/.github/workflows/backend-test.yaml@<ref>
   ```

Only jobs directly defined in that selected reusable workflow can then enter
the group. The H20 job (`python-op`) calls the same `backend-test.yaml`, so
its runner group can use this restriction too. Prefer an ephemeral H20 runner
regardless: the restriction does not stop a same-repository branch from editing
the caller workflow.

For non-NVIDIA runners, `Selected workflows` reduces accidental access but is
not the fork security boundary in the currently pinned design: a fork can edit
the caller workflow and invoke the allowed reusable workflow with a vendor
runner label. Consequently, every runner matching `ascend`, `iluvatar`, or any
other enabled non-NVIDIA label and visible to FlagGems-vllm must be disposable
and isolated. Do not leave a persistent trusted runner with the same accessible
label.

### 2. Prepare each accelerator host

Use a dedicated non-root runner account. Install the vendor driver, runtime,
SDK, and device query utility, plus `bash`, `git`, `curl`, and `tar`. Ensure:

- Actions Runner is v2.327.1 or newer for the pinned Node 24 actions;
- outbound HTTPS/DNS can reach GitHub, FlagOS resources, vendor package
  indexes, Astral/uv, and the configured Python mirror;
- the runner work directory, home directory, and uv cache are writable, and
  any location holding uv-managed Python is executable;
- no long-lived SSH key, cloud credential, or production secret remains on
  the machine; and
- the runner is isolated from unrelated production networks and state.

Prefer an ephemeral/JIT VM, container, or host image. If the runner is
persistent, retain the workflow cleanup and verify the machine after cancelled
jobs.

The caller adapter preserves a writable inherited
`HOME` and its existing uv cache and managed Python. If `HOME` is unusable
(for example, an unprivileged runner inherited `HOME=/root`), it tries the
account database home and only then uses a job-local fallback under
`$RUNNER_TEMP`. The setup log prints the selected home and effective uv paths
for diagnosis. Do not configure a root-owned home or uv cache for an
unprivileged runner account.

Because fork code can write to this reused home and cache, treat all cached
content as untrusted. Public fork jobs require ephemeral runners or a reliable
machine reset between jobs; changing `HOME` alone is not a security boundary.

### 3. Register the organization runner

Open `flagos-ai -> Settings -> Actions -> Runners -> New runner -> New
self-hosted runner`, select the operating system and architecture, and execute
the exact download and registration commands generated by GitHub. The
registration token is short lived; never copy an example token into a script
or repository.

The final registration command should have this shape:

```shell
./config.sh \
  --url https://github.com/flagos-ai \
  --token '<REGISTRATION_TOKEN_FROM_GITHUB>' \
  --name ascend-runner-01 \
  --runnergroup flaggems-ascend \
  --labels ascend \
  --work _work \
  --unattended
```

Use the exact custom label from the pinned registry:

```text
h20
ascend
enflame
hygon
iluvatar
kunlunxin
metax
mthreads
spacemit
sunrise
thead
tsingmicro
```

The runner label is not the PR label. For example, `mthreads` is selected by
`vendor/MooreThreads`, and `thead` is selected by `vendor/Thead`.

For a persistent Linux runner with systemd, install and verify the service
after registration:

```shell
sudo ./svc.sh install
sudo ./svc.sh start
sudo ./svc.sh status
```

Confirm that GitHub shows the runner as `Online` and `Idle`.

For an ephemeral/JIT deployment, use an external launcher to create a fresh
execution environment and forward runner logs before teardown. Automatic
runner deregistration after one job does not clean a reused physical host, so
the launcher must destroy or reset that environment explicitly; do not install
that one-job runner as the persistent service above.

### 4. Validate the host before CI rollout

Run the vendor device query, then verify the vendor PyTorch and Triton imports.
The trusted CI run must subsequently prove this complete path:

```text
FlagGems-vllm checkout
  -> pinned FlagGems setup
  -> vendor torch/triton/flag_gems imports
  -> vendor and device-count checks
  -> small float32 allocation/add
  -> allowlisted FlagGems-vllm operator tests
```

Enflame, SpacemiT, and Sunrise currently have no dedicated `gpu_check` entry.
Add those checks in FlagGems before treating their generic tensor preflight as
a complete hardware health check.

## FlagGems-vllm repository settings

### Actions policy

Open `Settings -> Actions -> General` and configure:

1. Enable GitHub Actions. Organization or enterprise policy may impose a more
   restrictive setting than the repository page.
2. Require actions to use a full-length commit SHA.
3. Keep the default `GITHUB_TOKEN` read only.
4. Under `Approval for running fork pull request workflows from contributors`,
   choose the least restrictive policy permitted by the organization if fork
   CI should start without a per-run maintainer action.
5. Review changes to workflows, composite actions, checkout refs, `runs-on`,
   setup scripts, and test runners as security-sensitive code before merge.

For least privilege, use the specified-action patterns rather than enabling
all actions created by GitHub, and allow the exact revisions used by the
caller and called workflows, currently including:

```text
actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
actions/github-script@3a2844b7e9c422d3c10d287c895573f7108da1b3
actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1
ArcticLampyrid/action-wait-for-workflow@ff297b23789206858260877c4b83026d90c6db8c
flagos-ai/FlagGems-vllm/.github/workflows/backend-test.yaml@<ref>
```

If administrators instead enable all GitHub-authored actions for convenience,
the repository files must still pin their action SHAs. GitHub's "require full
SHA" setting applies to actions, not reusable workflows; the FlagGems workflow
is protected separately by `uses: ...@<full-sha>`, the pin check, and the
runner-group selected-workflow policy.

For public repositories GitHub does not expose a completely disabled fork
approval policy: even its least restrictive option can still require approval
for a first-time contributor using a new GitHub account. YAML cannot bypass
that platform gate. Established contributors such as the author of PR #50 can
run automatically once the repository/organization policy permits it.

Approval is a review control, not a runtime isolation boundary. Automatic fork
CI makes disposable accelerator workers mandatory.

### Labels and branch rules

Create the labels listed in the scheduling section under `Issues -> Labels`.
Their spelling and case must match the pinned registry exactly. The path
labels in `.github/labeler.yml` are applied by `triage.yaml`; `preprocess`
waits for that run, so do not rename `triage.yaml` without updating the
`wait-for-triage` step.

Under `Settings -> Rules -> Rulesets`, protect `main` with:

- pull requests and approvals required;
- code-owner review required;
- the `unittest-required` and `rule-check-required` status checks required;
- branches required to be up to date if that matches the repository's merge
  policy; and
- bypass permissions limited to the smallest maintainer set.

Confirm that every account named in `.github/CODEOWNERS` has repository write
access; otherwise GitHub cannot request an effective code-owner review.
CODEOWNERS is read from the pull request's base branch, so the new CODEOWNERS
file in the initial CI pull request cannot protect that same pull request.

GitHub only offers a status check for selection as required after it has
completed successfully in the repository recently. Run `unittest-required`
successfully first, then add it to the ruleset.

`unittest-required` runs with `if: always()`. Unlike FlagGems, which accepts
any `success` or `skipped` result, it works out from `preprocess` (the
`should_run` and backend flags, the fresh labels, the event, the PR author and
head repository) which lanes were expected to run. `python-op` and
`backend-tests` must be `success` when expected and `skipped` otherwise, so a
broken `if:` that skips a lane by mistake fails the gate instead of passing it.
For a fork pull request that selects a non-NVIDIA backend, `backend-tests` must
succeed while `python-op` is expected to skip unless a maintainer added
`ci/nvidia`. `vendor-container-tests` is not part of the gate while it is in
its observation period (`continue-on-error: true`).

If the repository enables merge queue, add and validate a `merge_group`
trigger before requiring this check for the queue. The current workflow does
not claim merge-queue support.

## Adding a local action

The existing `.github/actions/setup-flaggems/action.yml` already owns shared
cleanup, FlagGems setup, FlagGems-vllm installation, GPU checks, and the
portable preflight. Extend that action for behavior shared by all backends;
do not create one setup action per vendor.

`tools/prepare-flaggems-ci-env.sh` owns the job-local HOME/uv paths used by the
action. Keep the FlagGems directory, physical venv, caller installation target,
and GPU-check path explicit; a shell step must not depend on the working
directory left behind by a previous composite step.

If another repeated caller-side step needs a composite action, place
`action.yml` under `.github/actions/<name>/`, pass untrusted values through
`env`, and quote them in the shell:

```yaml
name: backend helper
description: Run a backend-neutral helper

inputs:
  backend:
    required: true
    description: FlagGems backend profile

runs:
  using: composite
  steps:
    - shell: bash
      env:
        BACKEND: ${{ inputs.backend }}
      run: |
        set -euo pipefail
        python tools/check_backend_env.py \
          --expected-vendor "${BACKEND%%-*}" \
          --require-flaggems
```

The caller must successfully check out its repository before using a local
action. A local action therefore cannot recover the first failed checkout.
Add every new CI action or helper to `.github/CODEOWNERS`.

## Adding a backend

If the backend already exists in the pinned FlagGems registry:

1. Register a runner with the registry's exact `runner_label`.
2. Grant its runner group to the caller repository `FlagGems-vllm`, and select
   the pinned `FlagGems/backend-test.yaml@SHA` under workflow access. Grant
   repository access to `FlagGems` too only if its own CI uses that group.
3. Create the registry's exact `vendor/*` label in FlagGems-vllm.
4. Run that label from a trusted branch in `flagos-ai/FlagGems-vllm`.
5. After preflight succeeds, add only hardware-proven tests to that backend's
   `tests_allow`; enable benchmarks separately after correctness is stable.

If the backend is not in `.github/backends.json`, add its `backend`,
`runner_label`, `label`, `gpu_check`, and `enabled` fields, make
`bash tools/setup.sh <backend>` work, and provide a `tools/gpu_check_<vendor>.sh`
device health script.

## Bring-up sequence

1. Before merging automatic fork CI, remove secrets and sensitive state from
   every non-NVIDIA worker visible to this public repository and make each job
   run in a fresh worker that is destroyed or reimaged afterwards.
2. Confirm the runner groups allow `flagos-ai/FlagGems-vllm`, public-repository
   jobs, and the pinned FlagGems reusable workflow.
3. Configure the least restrictive fork-workflow approval policy permitted by
   the organization. This removes per-run approval for established external
   contributors, subject to GitHub's new-account exception described above.
4. Merge this change into `main`, then synchronize PR #50. Its changed
   `_iluvatar` path automatically selects the `iluvatar` backend; the existing
   `vendor/Iluvatar` label is also a valid route but is no longer required.
5. Confirm that H20 remains skipped while `iluvatar tests and benchmarks`
   starts on the runner carrying the `iluvatar` label.
6. Confirm the preflight succeeds and the target log runs
   `tests/test_mul.py`. The Iluvatar policy deliberately drops all other tests
   and keeps benchmarks disabled.
7. Repeat with one backend at a time. Add tests to each backend allowlist only
   after they pass on that hardware.
8. Use `ci/all-vendors` or `workflow_dispatch(run_non_nvidia=true)` only for an
   intentional full-matrix run, and enable benchmarks only after correctness
   is stable.
9. Add immutable fork routing to `backend-test.yaml` and tighten runner-group
   policy before considering any persistent trusted
   vendor pool.

A `main` push intentionally runs the normal NVIDIA selection but does not
reserve every non-NVIDIA runner.

## GitHub references

- Adding organization runners:
  https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners
- Runner group repository and workflow access:
  https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/manage-access
- Installing the Linux runner service:
  https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/configure-the-application
- Repository Actions policy and fork approvals:
  https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-github-actions-settings-for-a-repository

## NVIDIA A100 / NGC vLLM image

The `nvidia` platform in `.github/configs/ci-backends.yaml` runs through the
normal `vendor-container-tests` job on the `nvidia-a100-1` runner, inside
`nvcr.io/nvidia/vllm`. It checks the code against the torch, Triton and vLLM
builds that ship with that image.

The NGC image does not ship flag-gems, so the platform sets
`install_with_setup_sh: true`: the job runs `tools/setup.sh --no-venv
nvidia-cuda133`, which keeps the image's torch, Triton and vLLM and adds only
flag-gems, this repository and the test dependencies. Other vendor images
can leave the flag unset and install the project directly. Both paths use the
same installer for the pinned flag-gems wheel from the FlagOS daily index,
even when the image ships a preinstalled version.

The runner is an ARC pod on a K8s node (`k8s-novolume` hook), so the platform
declares no container volumes and GPU access comes from the pod. It follows the
rest of the container lane: it runs by default whenever tests are selected
(`run_by_default: true`; `vendor/NVIDIA` is only needed to force a run), observation
period, not part of `unittest-required`, and no `ci/nvidia` fork gate. This config stays
separate from `.github/configs/backends/*.yaml`, which drives `ops-test.yaml`.
