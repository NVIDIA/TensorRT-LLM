<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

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

# Continuous Integration Overview

This page explains how TensorRT‑LLM's CI is organized and how individual tests map to Jenkins stages. Most stages execute integration tests defined in YAML files, while unit tests run as part of a merge‑request pipeline. The sections below describe how to locate a test and trigger the stage that runs it.

## Table of Contents
1. [CI pipelines](#ci-pipelines)
2. [Test definitions](#test-definitions)
3. [Unit tests](#unit-tests)
4. [Jenkins stage names](#jenkins-stage-names)
5. [Finding the stage for a test](#finding-the-stage-for-a-test)
6. [Waiving tests](#waiving-tests)
7. [Multi-GPU Tests](#multi-gpu-tests)
8. [Triggering CI Best Practices](#triggering-ci-best-practices)
9. [Experimental disaggregated QA timeout budgets](#experimental-disaggregated-qa-timeout-budgets)

## CI pipelines

Pull requests do not start testing by themselves. Developers trigger the CI by commenting `/bot run` (optionally with arguments) on the pull request (see [Pull Request Template](source:.github/pull_request_template.md) for more details). That kicks off the **merge-request pipeline** (defined in `jenkins/L0_MergeRequest.groovy`), which runs unit tests and integration tests whose YAML entries specify `stage: pre_merge`. Once a pull request is merged, the **post-merge pipeline** runs the same `jenkins/L0_MergeRequest.groovy` as a separate Jenkins job. It runs the pre-merge stages plus the multi-GPU stages and every stage with `Post-Merge` in its name, except that a stage whose name ends in `-k_of_N` runs only on the post-merge builds whose `BUILD_NUMBER % N == k % N`. In both pipelines, the test stages run in child jobs defined by `jenkins/L0_Test.groovy`, which maps each stage name to a test list: a top-level key of a test-db YAML file (usually the file's own name; a file may hold several lists).

`stage` tags live in the YAML files under `tests/integration/test_lists/test-db/`. Searching those files for `stage: pre_merge` shows exactly which tests the merge-request pipeline covers.

### C++ license checks

The **Release Checks** GitHub Actions workflow checks C++ license headers through
the `check-cpp-licenses` pre-commit hook, within the **Pre-commit Check** job. The
hook checks changed source files under `cpp/include` and `cpp/tensorrt_llm`,
including Python helpers, subject to pre-commit's global exclusions. It checks
full Apache license headers using the filters and exceptions in
`jenkins/license_cpp.json`. Jenkins Release-Check retains its Go license checker;
the hook shares its policy configuration. All currently tracked LFS sources in
these directories are excluded by pre-commit, so the workflow does not fetch LFS
objects. Manual workflow runs and PRs with at least 2500 reported changed files
retain the existing pre-commit fallback to all files.

Run the checker locally without installing dependencies after materializing any
LFS source files. With no arguments, it scans both source trees in full, including
files excluded by pre-commit. Use `--files` to check specific files instead:

```bash
python3 scripts/check_cpp_licenses.py
python3 scripts/check_cpp_licenses.py --files cpp/include/tensorrt_llm/executor/types.h
```

The workflow runs on pull requests and supports manual runs against a specified
ref. A license failure fails the same job as a pre-commit failure. Before replacing
the Jenkins skip checks with GHA alone, make **Pre-commit Check** and **Check Test
List** required checks in the repository ruleset, and ensure the Check Test List
workflow has landed. The bot implementation in `trtllm-github-ci` must be updated
separately to stop triggering Jenkins ReleaseCheck_PR; changing the Release Checks
workflow does not change the bot's skip behavior.

## Test definitions

Integration tests are listed under `tests/integration/test_lists/test-db/`. Most YAML files are named after the GPU or configuration they run on (for example `l0_a100.yml`). Some files, like `l0_sanity_check.yml`, use wildcards and can run on multiple hardware types. Entries contain conditions and a list of tests. Two important terms in each entry are:

- `stage`: either `pre_merge` or `post_merge`.
- `backend`: for example `pytorch`, `cpp`, or `fmha`. Grep the YAML files for `backend:` to see the values currently in use.

Example from `l0_a100.yml`:

```yaml
      terms:
        stage: pre_merge
        backend: pytorch
  tests:
  - unittest/_torch/modeling/test_modeling_speculative.py
```

## Unit tests

Unit tests live under `tests/unittest/`. They are listed in the same test-db YAML files as integration tests, as entries starting with `unittest/` (see the `l0_a100.yml` example above), and run in the `jenkins/L0_Test.groovy` stages mapped to those files, like any other test.

## Jenkins stage names

`jenkins/L0_Test.groovy` maps stage names to these YAML files.  For A100 the mapping includes:

```groovy
    "DGX_A100-PyTorch-1": ["auto:dgx-a100-x1", "l0_a100", 1, 6, 1, 1, true],
    "DGX_A100-PyTorch-Post-Merge-1": ["auto:dgx-a100-x1", "l0_a100", 1, 2, 1, 1, true],
```

The array elements are: GPU type, test list (here the YAML file name without extension), shard index, and total number of shards (with optional GPU count, node count, and `runWithSbatch` flag for SLURM stages). Only tests with `stage: post_merge` from that YAML file are selected when a `Post-Merge` stage runs.

Stage names are unbracketed, with `Post-Merge` embedded directly in the name. Copy the name exactly as it appears in the Groovy map. Jenkins `stage_list` matches names without a `*` wildcard exactly, so a stale spelling such as `DGX_A100-Triton-[Post-Merge]-1` silently selects nothing. The mapping script's `--stages` option is stricter: it reports unknown names and near-match suggestions on stderr.

## Finding the stage for a test

1. Locate the test in the appropriate YAML file under `tests/integration/test_lists/test-db/` and note its `stage` and `backend` values.
2. Search `jenkins/L0_Test.groovy` for a stage whose YAML file matches (for example `l0_a100`) and whose name contains `Post-Merge` if the YAML entry uses `stage: post_merge`.
3. The resulting stage name(s) are what you pass to Jenkins via the `stage_list` parameter when triggering a job.

### Using `test_to_stage_mapping.py`

Manually searching YAML and Groovy files can be tedious.  The helper script
`scripts/test_to_stage_mapping.py` automates the lookup:

```bash
python scripts/test_to_stage_mapping.py --tests "unittest/_torch/sampler/test_beam_search.py"
python scripts/test_to_stage_mapping.py --tests test_beam_search
python scripts/test_to_stage_mapping.py --stages DGX_A100-PyTorch-Post-Merge-1
python scripts/test_to_stage_mapping.py --test-list my_tests.txt
python scripts/test_to_stage_mapping.py --test-list my_tests.yml
```

The first two commands print the Jenkins stages that run the specified tests or
patterns. Patterns are matched by substring, so partial test names are
supported out of the box. The third lists every test executed in the given stage. When
providing tests on the command line, quote each test string so the shell does
not interpret the `[` and `]` characters as globs. Alternatively, store the
tests in a newline‑separated text file or a YAML list and supply it with
`--test-list`.


To run the same tests on your pull request, comment:

```bash
/bot run --stage-list "DGX_A100-PyTorch-Post-Merge-1"
```

This executes the same tests that run post-merge for this hardware/backend.

### Running individual test cases

To run only some test cases instead of whole stages, name them with `--test-case`.
Separate test cases with `;`, not commas: parametrized test ids contain commas.

```bash
# Run the test cases on every stage that runs them (one shard of each stage).
/bot run --test-case "accuracy/test_llm_api_pytorch.py::TestQwen3_8B::test_dspark[VANILLA]; unittest/_torch/sampler/test_beam_search.py::test_beam_search_e2e"

# Restrict the stages to some GPU types.
/bot run --test-case "unittest/_torch/sampler/test_beam_search.py" --gpu-type "DGX_H100"

# Run them on the stages you name.
/bot run --test-case "unittest/_torch/sampler/test_beam_search.py" --stage-list "DGX_H100-PyTorch-1"
```

The test cases can also be listed in the pull request description, one per line between these
two lines, for example while the `/bot` command parser does not yet accept `--test-case`. A
plain `/bot run`, with or without `--stage-list` or `--gpu-type`, then runs only these test
cases; remove the block to run the whole pipeline again. A `--test-case` flag takes precedence
over the description.

```text
=== TEST CASES ===
- accuracy/test_llm_api_pytorch.py::TestQwen3_8B::test_dspark[VANILLA]
- unittest/_torch/sampler/test_beam_search.py::test_beam_search_e2e
=== END TEST CASES ===
```

A test case is a pytest node id as the test-db YAML files write it: a test, class, file or
directory. A `waives.txt` line, a path starting with `tests/integration/defs/` or
`tests/unittest/`, and the `test_unittests_v2[...]` id that test results report for unit tests
are accepted too. The test case does not have to appear in the YAML files itself; an entry that
covers it is enough. A directory entry covers the tests under it, unless the entry's `-k`,
`--ignore`, `--ignore-glob` or `--deselect` options exclude them; for a requested directory,
pytest applies the entry's `-k` when the stage runs.

- Without `--stage-list`, the pipeline finds every stage whose test list covers each test case
  and fails before the build if one is not covered. When several variants of a platform run
  the same entry, only the plainest runs: the pre-merge stage before its `Post-Merge` variant,
  the default stage before its DeepSeek, GptOss and Ray variants. OnDemand stages run only when
  named with `--stage-list`. A unit test runs only on stages whose marker expression selects
  it: `cpu_only` tests (including `cpu_only` parametrizations) on `CPU-` stages, other tests on
  GPU stages.
- With `--stage-list`, each listed stage runs the test cases it covers and fails if it covers
  none of them. Listed stages without a test list (sanity, docs and agent-flow stages) do not
  run; the pipeline log names them.

Each selected stage runs in a single shard, named with a `-fcp` suffix (for example
`DGX_H100-PyTorch-1-fcp`), and runs its test cases even if they passed in an earlier pipeline.
Such a run does not update the GitHub check status, and a later `/bot run` never reuses it as
a pass of the whole stage. Perf stages are not supported. `--test-case` cannot be combined with
`--extra-stage`, `--skip-test`, `--test-backend` or the multi-GPU flags; multi-GPU stages still
require the `ci: full pre-merge approved` label.


## Waiving tests

For failing tests that should be retained and fixed, add `<test> SKIP (reason)`
to `tests/integration/test_lists/waives.txt` and keep their YAML registrations.
Include a tracking bug or brief explanation and remove the waive after verifying
the fix. Choose a scope appropriate to the failure; widespread issues can justify
a temporary whole-entry or multi-platform waive. Tests deliberately retired for
low value or redundant coverage should be removed with their registrations and
obsolete waives, rather than waived indefinitely.

For matching rules, platform/SM prefixes, and troubleshooting, see
[`tests/integration/test_lists/README.md`](source:tests/integration/test_lists/README.md)
(routine edit rules live in
[`tests/integration/test_lists/AGENTS.md`](source:tests/integration/test_lists/AGENTS.md)).

## Multi-GPU Tests

Running multi-GPU tests (`--add-multi-gpu-test`, `--only-multi-gpu-test`) requires the
`ci: full pre-merge approved` label on the PR. Without this label the
`[Test-x86_64-Multi-GPU] Remote Run` and `[Test-SBSA-Multi-GPU] Remote Run` stages will
fail with an explanatory error.

To obtain the label, ask a member of `NVIDIA/trt-llm-ci-approvers` to apply it. Only
members of that team can add the label; unauthorized additions are automatically removed
by the `Guard Full Pre-Merge Approval Label` GitHub Actions workflow.

Once the label is present, re-trigger CI with the same command you used
originally. For example:

```bash
# Run the normal pipeline plus multi-GPU stages
/bot run --add-multi-gpu-test

# Run only multi-GPU stages
/bot run --only-multi-gpu-test
```

Post-merge pipelines and GitLab MR builds are exempt from this label check.

## Triggering CI Best Practices

### Triggering Post-merge tests

Full `/bot run --post-merge` runs require the `ci: post-merge approved` PR
label because they can consume substantial shared GPU resources. The label is
intended to be applied by an active member of the
`NVIDIA/trt-llm-ci-approvers` GitHub team. A GitHub workflow validates the label
actor and normally removes invalid approvals. This is a best-effort resource
governance guard, not a strict authorization boundary. The label remains in
place when new commits are pushed and can be removed manually when the approval
no longer applies.

Post-merge perf-sanity stages (stage names containing both `PerfSanity` and
`Post-Merge`) run automatically only in the official post-merge pipeline. In
any other pipeline, including a `/bot run --post-merge` run, such a stage runs
only when `--stage-list` or `--extra-stage` names it.

When you only need to verify a handful of post-merge tests, specify exactly
which stages to run:

```bash
/bot run --stage-list "stage-A,stage-B"
```

This runs **only** the stages listed. You can also add stages on top of the
default pre-merge set:

```bash
/bot run --extra-stage "stage-A,stage-B"
```

Stages matched by `--extra-stage` use their original test lists and shard
assignments. CBTS still applies to the other eligible stages.

Both options accept stage names and wildcard patterns defined in
`jenkins/L0_Test.groovy`. Explicit Post-merge stage test doesn't need
`ci: post-merge approved` PR label to run. However, the `"*"`,
`"*Post-Merge*"`, and `"*PerfSanity*"` selectors require the same approval
label, including when they appear in a comma-separated list. Equivalent escaped
or repeated-star forms are treated the same. Other stage selectors, including
explicit stage names and other limited wildcard patterns, retain their existing
behavior.

Being selective keeps CI turnaround fast and conserves hardware resources.

### Avoiding unnecessary `--disable-fail-fast` usage

Avoid habitually using `--disable-fail-fast` as it wastes scarce hardware resources. The CI system automatically reuses successful test stages when commits remain unchanged, and subsequent `/bot run` commands only retry failed stages. Overusing `--disable-fail-fast` keeps failed pipelines consuming resources (like DGX-H100s), increasing queue backlogs and reducing team efficiency.

## Experimental disaggregated QA timeout budgets

The normal CI timeout includes weight loading. For a targeted run, set
`TRTLLM_TEST_DISAGG_SPLIT_TIMEOUT=1` in the pytest environment and use
`--timeout-method=thread` with a whole-test timeout. This enables separate
budgets for the four cases marked with `@pytest.mark.disagg_weight_loading(seconds)`
in `tests/integration/test_lists/qa/functional/llm_function_core.txt`.

1. From pytest setup until every context and generation rank has returned from
   loading its main model, including checkpoint preparation and weight finalization.
2. From the last rank's loading completion until the test finishes, including
   remaining communication initialization, compilation, warmup, registration,
   inference or accuracy evaluation, and teardown. This budget is the existing
   `pytest.mark.timeout` value (or `--timeout` for cases without that marker).

The markers on individual tests define the loading budgets for opted-in runs. Set
`TRTLLM_TEST_WEIGHT_LOADING_TIMEOUT` to a positive number of seconds to override
the loading budget for every marked test.

While any rank's loading event is missing, the launchers reserve up to 60
seconds or one quarter of the loading budget, whichever is smaller, to report
the failure and clean up workers. The coordinator's address wait and each
initial worker's startup probe also observe this deadline. The watchdog still
enforces the hard loading budget if a blocked launcher or a short override
leaves too little time for cleanup. After all ranks have loaded, the test's
service readiness limit applies within the execution budget.

This version supports one cluster launch per test attempt and single-host
PyTorch workers with the main/one-model checkpoint. It does not separate the
loading of an additional external draft model or later worker reloads. Each
attempt has its own shared state directory. The runtime's startup timer publishes
an atomic `model_weight_loading` completion event for each rank that finishes
loading successfully. The phase boundary uses the last event on the shared
host clock. Some initialization precedes or overlaps loading and is included in
the first budget. A separate Python process checks for startup event support
before launching each supervised worker with `trtllm-serve`. Build the wheel
from the same checkout as the tests and use a PATH that selects Python 3 and
`trtllm-serve` from the same environment.

The supervisor emits `[disagg-timeout] phase=weight_loading` and
`phase=post_loading` messages and preserves exact-nodeid timeout evidence and
hang tracebacks. Local signal timeouts and `func_only=True` use pytest-timeout's
single timer. Slurm, Jenkins process, and group wall-clock limits include both
phases, cleanup, and any configured retries.

CPU regression checks are in `tests/unittest/tools/test_disagg_timeout.py`,
already covered by the `unittest/tools` parent entry in the CPU test list.
