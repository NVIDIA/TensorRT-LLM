<!--
Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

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

# Jenkins instructions

Scope: this directory and its descendants. Supplements the repository-root
`AGENTS.md`.

## CPU-only pytest thread budget

Keep `TESTER_CPU_ONLY_CORES` as the single CPU-only worker budget: it controls
both the test container's CPU limit and the pytest process's
`OMP_NUM_THREADS` / `MKL_NUM_THREADS`, inherited by unittest subprocesses.
`TESTER_CPU_ONLY_CORES_REQUEST` is the CPU the scheduler reserves for the pod;
keep it at or below the budget. Tests size their threads for the budget, which
the pod reaches when its node has idle CPU.
A unittest entry that runs with N pytest-xdist workers gives each worker an
equal share of that budget, `max(1, budget // N)` threads; its serial phases
keep the whole budget (`tests/integration/defs/test_unittests.py`).
Keep this setting a positive whole-number CPU count, not a millicore value such
as `1500m`: it is also passed directly to the native thread-count variables.
Apply these startup limits only to `CPU-` test stages. GPU-stage thread policy
is outside this setting's scope; a shared pod CPU limit is not a per-rank budget.

## Coverage reports

- Keep `cbts_pystart_report.tar.gz` and its `cbts_touchmap.sqlite` and
  `cbts_report/index.html` members: the selector, web publisher, and history reader consume them.
- Generate only the summary by default; use `pystart-report --out-dir=<dir> --full-html`
  when per-file pages are needed. Keep AI analysis parallel with artifact tasks by running
  its HTTP request on the agent through `sh`, with bounded connection and request times.

## Test reuse

- `TRTLLM_TEST_REUSE_MODE` defaults to `legacy`. Set it on the parent L0 job.
  `shadow` logs the proposed splits and checks rendered lists without changing execution.
  `residual` applies the plan after stage selection, CBTS and cadence filters.
- Publish `reuse_plan/plan.json` once per build after merging the waivers. Do not replace it.
  All planned shards and retries filter before collection, even when the shard count stays the same.
  Only a single shard can use the full list if it cannot read the plan.
  Explicit stage selection keeps the original splits for the entire run. Cadence stages also keep their splits.
- In `residual` mode, do not skip test shards by name if planning fails.
  Do not reuse historical passes for a family with removed waivers. Same-build retries can still reuse passes.
  When returning to `legacy`, use `--disable-reuse-test` for commits that ran in `residual` mode.
- Check `[REUSE-PLAN]` for the legacy and proposed shard counts. Investigate
  `[REUSE-PLAN-DRIFT]` before enabling `residual`.

## Stage maintenance

- Edit `jenkins/config/maintenance_stages.txt`. Keep the plain `Reason:` header
  as the first non-comment line. Older PRs read the latest target file with
  their own parser. They require this header and use it for all unscoped stages.
  They treat scope prefixes as part of the stage name, so scoped rules do not
  match those stages. Update the PR branch to use scoped rules.
- Stages use the shared reason by default. To give a group a different reason,
  add a non-empty `# Reason:` line above it. The reason applies until the next group.
  Blank lines and ordinary comments do not change the reason. Each stage entry
  contains one exact runtime name or `*` wildcard pattern. Matching is
  case-sensitive and covers the whole name. For example:

  ```text
  Reason: Limited GPU capacity.
  DGX_B200-PyTorch-*

  # Reason: The H100 resource is temporarily unavailable.
  [pre_merge] DGX_H100-PyTorch-1
  [pre_merge,post_merge] DGX_H100-PyTorch-2

  # Reason: The B200 resource is temporarily unavailable.
  [dryrun] DGX_B200-Image-Sanity
  ```

- Supported scopes are `pre_merge`, `post_merge`, `nightly_release`, and `dryrun`.
  Omit the scope to apply the rule to all four pipelines.
  InfraDryRun always uses `dryrun`. Nightly release uses `nightly_release`.
  Post-merge uses `post_merge`. Other runs use `pre_merge`.
- Every stage requires a preceding reason, but one reason can cover multiple stages.
  Empty reasons, invalid scopes, empty patterns, and duplicate rules are errors.
  Scope order does not affect duplicate detection. Overlapping patterns are allowed.
  A matching stage displays all applicable reasons, without duplicates.
- Validate the file locally without Jenkins or GPUs:

  ```bash
  python3 jenkins/scripts/mergeWaiveList.py --check-maintenance jenkins/config/maintenance_stages.txt
  ```

- The following DGX B200 names and patterns are illustrative examples, not
  entries to add by default. `DGX_B200-*` matches all DGX B200 stages, including
  single-GPU, multi-GPU, and post-merge variants. `DGX_B200-*_GPUs-*` matches only
  multi-GPU variants,
  such as `DGX_B200-2_GPUs-PyTorch-1` and `DGX_B200-4_GPUs-PyTorch-Post-Merge-1`.
  `DGX_B200-PyTorch-2` matches exactly that stage; append `*` only if runtime
  suffixes such as `-cbts` should also match. Only `*` is a wildcard, not `?`,
  character ranges, regular expressions, or exclusion rules.
- During severe resource scarcity, temporarily list selected stages to reduce
  demand while retaining representative coverage. For example, exact entries for
  `DGX_B200-PyTorch-2` through `DGX_B200-PyTorch-9` leave
  `DGX_B200-PyTorch-1` eligible to run. List each name on its own line; do not
  write a range. Ensure no other pattern matches stages you intend to retain;
  `DGX_B200-*` would disable them too. Explain the capacity constraint in the
  shared or group reason and remove these entries when capacity recovers.
- Matching stages show `Skip - Maintenance` and their reasons, without launching
  a test agent. The nested stage is red to show missing coverage, but the skip
  alone does not fail the overall build. Previously successful stages may show
  `Skip - Reused` instead. Explicit stage selection does not override maintenance.
- Preparation applies the PR's rule changes to the latest target branch snapshot.
  The pipeline scope and stage pattern identify a rule. Changing only the reason
  cannot restore a rule that the target branch removed. Changing the scope or
  pattern removes the old rule and adds a new one.
  Builds that already took their snapshot are unaffected.
- To restore execution, remove the relevant entries in a recovery PR; dates in
  the reason do not expire them. Keep the file and header when no entries remain.
  Before merging, run `/bot run --stage-list "<affected-stage-names-or-patterns>"`
  on the recovery PR and verify every affected stage actually executes. The PR's
  deletions take effect for its own validation before merge. Regressions may have
  entered while coverage was disabled: fix failures or add tracked test
  waivers through the normal waiver process, then rerun and confirm the remaining
  tests pass on the latest PR head before merging the maintenance removal.

## Path-valued pytest options

- Shard collection runs through `scripts/collect_pytest.py`: each attempt has a
  30-minute deadline and only timed-out attempts get up to two retries. Ordinary
  pytest failures and user cancellation must not retry. The enclosing Pipeline
  deadline still applies. Keep attempt stdout/stderr under the stage result
  directory so the normal result upload preserves them on failure. Only the
  successful attempt's `output.txt` is parsed into the shard list.
  The collection child disables mpi4py auto-initialization and TensorRT-LLM
  library initialization. Keep these environment overrides local to that child;
  normal test execution must retain its original runtime configuration.
- Phase-2 execution in `scripts/run_tests.py` and `scripts/ci_test_runner/`
  narrows positional targets to the unique test files referenced by the
  rendered shard list (mapping `unittest/*` entries to `test_unittests.py` and
  falling back to full discovery when any entry cannot be resolved). Each
  Phase-2 pytest invocation also bounds collection with the same 1800-second
  deadline: on timeout it sends `SIGTERM` (allowing `periodic_junit` to dump
  stacks), escalates to `SIGKILL`, and raises `SetupError` (exit code `2`) so
  Jenkins retries the stage as an infra setup failure. `run_pytest` exports
  `TRTLLM_CI_RUN_TAG` and `SPT_NOENV=1` per session so `setproctitle` preserves
  `/proc/<pid>/environ`. It bounds post-exit stdout draining to 2 seconds and
  sweeps surviving tagged descendants after pytest exits. Under
  `--timeout-method=thread`, `periodic_junit` uses `SIGUSR2` when free with a
  kernel POSIX timer as a GIL-independent watchdog. Tests must not rely on
  descendants outliving their pytest session or expect `SIGUSR2` to remain
  unused.

- For new or modified long pytest options that take a single file or directory
  path, use `--option=value` when supported. Keep the option and value in one
  argument, for example:

  ```text
  --periodic-junit-xmlpath=${outputPath}/results.xml
  --durations-path=${durationsPath}
  ```

- Some options are registered only after pytest has started discovering its
  configuration and initial `conftest.py` files. An existing path passed as a
  separate token can influence that discovery. `--rootdir` alone does not force
  the intended configuration or conftest to load.
- Keep actual test-selection paths as positional arguments. The equals form does
  not replace shell quoting: preserve the existing escaping when a value crosses
  Groovy and shell boundaries.
- Check all affected command producers: collection, ordinary tests, sbatch,
  agents, isolation and reruns. Also check consumers that parse or rewrite the
  command, including the PerfSanity scripts.
- Validate the emitted arguments with paths both absent and already present,
  including a file outside the test tree. Check that the intended configuration
  loads and the option value is unchanged.
- Distinguish a reproduced failure from preventive consistency work. Do not claim
  that another option has the same bug without a failing case. Avoid unrelated
  command rewrites while applying this convention.

## Slurm/Pyxis environment variables

- With normal Slurm export settings, exported job variables inherit into the
  container by default. `--container-env` is not a transmission allowlist: it
  gives the named job variables priority over values defined by the image.
  Do not add an override solely to pass an exported variable into the container.
- Export values separately; `--container-env` takes variable names, not
  `NAME=value` assignments. Put all required overrides in one comma-separated
  option, for example `--container-env=BASH_ENV,OTHER_IMAGE_OVERRIDE`. Repeating
  `--container-env` causes only the last option value to reach the compute nodes.
- The Jenkins sbatch path needs `--container-env=BASH_ENV` to override the CI
  image's Bash startup hook. Preserve that override when changing the caller or
  a downstream command generator; do not append another `--container-env`.
  Image initialization can still reset variables after inheritance, so the
  profiler wrapper applies its policy after normal initialization on each Bash
  startup.
- Check the final generated `srun` arguments across ordinary and PerfSanity
  roles, including optional prechecks. For environment changes, distinguish
  default inheritance from image-value overrides and verify the required values
  inside the container, including reuse and role changes where applicable.
- `scripts/perf/local/submit.py` still contains legacy repeated
  `--container-env` declarations. Do not copy that pattern into new code or
  assume the CI fix also covers the local launcher. Validate local behavior
  separately when changing it.
