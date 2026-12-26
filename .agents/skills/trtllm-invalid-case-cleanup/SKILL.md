---
name: trtllm-invalid-case-cleanup
description: Audit TensorRT-LLM L0 and QA test lists for invalid entries caused
  by skips or undocumented fallbacks. Report evidence and owners, and apply or
  publish cleanup when requested.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TensorRT-LLM L0 and QA Invalid-Case Audit and Cleanup

Scan L0 and QA test-list entries for invalid tests and report evidence, ownership, and proposed fixes.

An L0 or QA entry is **invalid** when either condition applies.

1. **Entirely Skipped or Dead Entry (Condition 1):** All the subtests referred by the entry cannot execute on the platform the list specifies.
2. **Claim Mismatch, Escape Path, Silent Fallback, or 100% Duplicate (Condition 2):** Test does not check what its node id, parameters, docstrings, and comments claim, or hitting any undocumented escape branch or silent fallback path. The entry is also invalid when it is a 100% duplicate: a fallback that reaches the same leaf path as a sibling test, or a narrower list entry already selected by a file or directory entry on the same stage and markexpr with compatible execution boundaries and scheduling options (`ISOLATION`, `TIMEOUT`).

## When to Use

Use this skill when asked to:

- Audit all TensorRT-LLM L0 `test-db` lists (`test-db/l0_*.yml`) and QA test lists under `tests/integration/test_lists/qa/`, or a specific list/subsystem, for invalid, skipped, vacuous, or fallback-masked test cases.
- Identify recent authors and owning team for invalid L0 or QA entries and prepare cleanup edits plus a PR.

Do **not** use this skill to write brand-new feature tests from scratch or perform flaky-test diagnosis.

## Prerequisites

- Repository checkout of `TensorRT-LLM` (read `tests/AGENTS.md`, `tests/unittest/AGENTS.md`, `tests/integration/test_lists/AGENTS.md`, and `tests/integration/test_lists/qa/README.md` before modifying files).
- Python 3 with PyYAML for list validation using `scripts/check_test_list.py`.
- Git history and the repository's CODEOWNERS file for ownership. Use the configured fork and authenticated GitHub CLI for a requested PR.
- Git access to NVIDIA TensorRT-LLM main and a writable directory outside the current checkout for the linked worktree and audit artifacts. The bundled synthetic eval fixtures use their own scratch copies.

## Workflow

**Set up one worktree per run.** For a new audit or cleanup, let `<nvidia>` be a configured remote whose fetch URL names `NVIDIA/TensorRT-LLM` on GitHub (HTTPS or SSH, ignoring case), or `https://github.com/NVIDIA/TensorRT-LLM.git` if none is configured. Read main's commit with `sha=$(git ls-remote --heads <nvidia> refs/heads/main | cut -f1)`, require one full commit SHA, and fetch exactly it with `git fetch --no-tags <nvidia> "$sha"`. Stop if lookup or fetch fails. Record that SHA and create a detached worktree with `git worktree add --detach <worktree-path> "$sha"`. Keep the quotes and use the recorded SHA directly: concurrent fetches can overwrite `FETCH_HEAD`. Use a unique path in a writable temporary directory outside the current checkout. Report any worktrees left by earlier runs in the audit directory so they can be inspected separately.

Run discovery, edits, and validation in that worktree and keep the current checkout and its local changes intact. When carrying findings from an earlier run's report forward to this run's newly fetched NVIDIA main, verify them again there before editing, and edit only those that still hold. Audit stays detached. Before Apply edits or Publish commits, create a unique branch in the same worktree with `git -C <worktree-path> switch -c <branch>`, for example `invalid-case-cleanup-<UTC timestamp>-<unique suffix>`. Use that branch throughout the run. Follow step 8 when updating an existing cleanup PR.

If the lookup, fetch or worktree setup is unavailable, report the blocker. A cached main ref from the verified NVIDIA remote can support a provisional, read-only audit in a detached worktree; fetching an exact SHA does not refresh that ref. Record the cached SHA and verify the findings on freshly fetched NVIDIA main in a new worktree before a later Apply or new Publish. For bundled synthetic evals without a Git remote, use a scratch copy of the fixture.

**Clean up at the end of the run, including on failure.** Save the report, any proposed patch, and the draft PR body outside the worktree. Cite evidence using repository-relative `file:line` at the audited SHA. Remove scratch copies created for the proposed patch and QA validation after saving their outputs. Remove the run's worktree with `git worktree remove <worktree-path>` when it is clean and any commits are already on the fork. A clean Audit or an Apply with no retained edits also qualifies. After removing the worktree, delete only a branch created by this run. Verify its tip is still the audited base or is reachable from the published fork branch before deleting it. If Git refuses a removal or the worktree holds edits or commits still needed for review, preserve it and report its path and branch if it has one.

- **Audit** is the default for audit or review requests. Keep the audit worktree read-only apart from Git's worktree setup. Report findings and prepare any proposed patch in a scratch copy. Do not run test cases in Audit. On an untrusted revision, inspect files as data only. Do not run its scripts, import its helpers, or execute its callables. Mark **Unresolved** when dynamic evidence cannot be resolved statically.
- **Apply** edits the confirmed findings the user asked to fix. Preserve existing user changes and run the validation in step 7.
- **Publish** uses step 8 when the user asks to commit, push, or open a PR. Perform the Git and GitHub actions requested by the user.

## Instructions

Do not run the full test suite to discover invalid entries. Inspect code, list conditions, waives, and stage mappings statically, citing exact `file:line` evidence for every finding. Leave valid entries out of the invalid table. Mark an entry **Unresolved** when the available evidence cannot settle its validity. Preserve the registration and record it under **Manual Review** in step 6.

### 1. Enumerate All L0 and QA Entries and Their Schedules

1. From the repository root, enumerate `tests/integration/test_lists/test-db/l0_*.yml` and every checked-in `.yml` and `.txt` list under `tests/integration/test_lists/qa/` at any depth. Identify each QA consumer from the QA README and file header. For the bundled evals only, use the fixture's `test_lists/` alias as described in its README.
2. For L0, parse every context block (every top-level key other than `version`) and every entry under `tests:`, recording file path, line number, `condition` (`terms`, `ranges`, `wildcards`, `match_any`, `match_none`), scheduling directives (`ISOLATION`, `TIMEOUT (N)`), and selector text. Strip scheduling directives and YAML comments (`# ...`) when resolving node ids; scheduling options are not test claims, but must be retained when checking duplicate execution compatibility.
3. QA database YAML at the root of `qa/` uses the pinned trt-test-db reader. QA text lists go through `--test-list`. `qa/functional/llm_function_multinode.yml` supplies `tests[].case` and launch overrides on top of `defaults.launch`. `qa/perf/llm_perf_multinode.yml` uses the separate trtllm-ci parser with clusters, tiers, and conditional waives. Verify each list's format against the QA README and file header.
4. Find every uncommented stage in `jenkins/L0_Test.groovy` that consumes the L0 context. Check Kubernetes, Slurm and multi-node maps, `buildStageConfigs`, and direct render calls (including the `sanityCheckJobs` / `toStageName` builders and `runLLMTestlistOnPlatform` calls for `l0_sanity_check`). Include post-merge, `-k_of_N` and `-OnDemand-` stages. Judge an on-demand-only block against its on-demand stage. On a trusted checkout, start with `parse_stages_from_groovy(path, include_post_merge=True)` from `jenkins/scripts/cbts/cbts/blocks.py` and require `stage.yaml_stem == block.yaml_stem` before calling `block_matches_stage`. If this pass finds no stage for a block, mark **Unresolved** until you check the maps, builders and direct render calls by hand. Confirm candidates against the runner's stage phase, backend, orchestrator, auto-trigger and GPU count. Values discovered only when rendering a stage (such as GPU model, CPU, distro, or compute capability) are not grounds for ruling it out without evidence of the actual render values.
5. For QA, a QA entry is platform-agnostic unless its own list states a platform restriction: a `condition` GPU or `clusters` value, or a launch field such as `nodes`, `world_size`, or `gpus_per_node`. A platform-agnostic entry can run on any QA platform that satisfies the test, so only entries that cannot run on any platform belong to C1.
6. Record L0 stage runner flags from `jenkins/L0_Test.groovy`: `CPU-*` passes `--unittest-markexpr='cpu_only'`, `PackageSanityCheck` and `*-Sanity-Test` pass `""`, all other GPU stages pass `'not cpu_only'`, and only `*-Ray-*` passes `--run-ray`.

### 2. Resolve Each Entry to Its Referred Subtests

Resolve every L0 or QA entry according to its runner:

- **`unittest/...`:** Invoked through `tests/integration/defs/test_unittests.py::test_unittests_v2` under `tests/unittest/`. Apply entry `-k`/`-m`/`--ignore` options with the selector procedure below, the stage `--unittest-markexpr` and `--run-ray`, `tests/unittest/conftest.py::pytest_ignore_collect` (which skips any `test_*.py`/`*_test.py` file lacking literal `pytest.mark.cpu_only` when `cpu_only` is active), and hierarchical inner waives in `tests/unittest/conftest.py::apply_waives_ut` (exact -> strip `[params]` -> strip `::func` -> strip `::Class`).
- **Direct integration entries (`accuracy/`, `disaggregated/`, `examples/`, `llmapi/`, etc.):** Relative to `tests/integration/defs/`, filtered by `modify_by_test_list` and outer waives (`full:<platform>/` and `full:sm<N>/` in `tests/integration/defs/test_list_parser.py`).
- **C++ test wrappers (`cpp/test_unit_tests.py::...`):** Trace both the Python wrapper and the underlying CTest/GTest binary under `cpp/tests/`.
- **Perf sanity entries (`perf/test_perf_sanity.py::...`):** Resolve generated IDs against the config directories in use. The defaults are `tests/scripts/perf-sanity/aggregated` and `tests/scripts/perf-sanity/disaggregated`. Honor `AGG_CONFIG_FOLDER` and `DISAGG_CONFIG_FOLDER` when supplied. For `qa/perf/llm_perf_multinode.yml`, use `tests/scripts/perf/disaggregated/` for both lookups because the list reuses those configs for aggregate and disaggregated cases. If a QA runner's actual config override is unavailable and the ID is missing from the applicable lookup directories, mark **Unresolved**.
- **Generated perf entries:** `perf/test_perf.py::test_perf[...]` is generated under `--perf`. Validate the label against `PerfTestConfig.load_from_str` / `validate` and the scheduled GPU count. For `perf/test_visual_gen_perf_sanity.py::test_visual_gen_e2e[...]`, resolve the `vg` / `vg_upload` prefix, YAML stem and optional server-config suffix using the module's generator. An absent literal `def` is not missing coverage.
- **QA entries:** Use the list consumer identified in step 1. Check generated temporary lists and inherited launch defaults when available.
- **Parametrize IDs:** On a trusted checkout, reuse `scripts/check_test_list.py --validate --report-unverifiable` and the checked-in ID builders. Resolve literals and trace the ID expression before checking its marks, waives, or claim. To reconstruct an ID without importing the builder, reproduce only the inspected formatting logic in a standalone snippet and pass it literal values from the checkout. For example, apply the documented separator to formatted parameter names and values. Do not execute test bodies or GPU-dependent generators. When static resolution cannot settle an ID or runtime skip, mark **Unresolved**. See the selector reference.
- **Inherited tests:** Follow the class MRO to the actual method and its decorators. Use the validator's inherited-method lookup when available. Mark **Unresolved** for an unresolved base or method.
- **`-k` and `-m` selectors:** Parse the list entry the way the runner does. A quoted `-k` or `-m` expression is one option; keep the quotes until the expression is extracted. `strip()` of the whole entry followed by a whitespace split drops the closing quote and splits the expression. Apply `--ignore` before selection, then follow **Resolving the selector** in `references/invalid-patterns.md`:
  1. Resolve bracket IDs before applying `-k`. When the builder imports a GPU library or reads the device, enumerate the CI ID format from the literal tables and do not call the generator.
  2. Apply pytest's case-insensitive -k substring matching to collected keywords, including the parameterized name, collection parents, markers, and extra keywords. Mark **Unresolved** when unknown hooks or runtime-added keywords could change an empty static result.
  3. Resolve -m against the actual marker set, including module and class pytestmark, inherited markers, function decorators, and pytest.param marks for the selected parameter ID. Mark **Unresolved** when dynamic markers affect the result.
  4. Criteria 1 and 2 then apply to the tests the expression keeps. An expression that keeps zero tests is C1 (zero items selected). Do not run `should_skip_*`. A skip predicate that reads the device can still drop every kept ID, and for that drop mark **Unresolved**.

> **Scope note:** The criteria use different action scopes. A C1 action applies only to the entire list entry, because C1 asks whether any subtest selected by that entry can execute. A C2 action may apply to an individual subtest contained by an entry when the action changes the test itself; it does not require removing the whole containing entry.

### 3. Check Invalid Criterion 1: Entirely Skipped or Dead Entry

Evaluate every entry for C1, including entries marked **Unresolved** in steps 1–2. Revisit the unresolved reason using any additional evidence gathered. Classify an entry as C1 only when the evidence establishes that no selected subtest can run on any applicable stage or platform, or that no live stage matches. If the evidence remains insufficient, retain **Unresolved**. An entry that passes C1 continues to C2; passing C1 alone does not settle an unresolved C2 question.

An L0 entry belongs to C1 when, after resolving its selector and applying the filters and skip conditions of every live CI stage matched by its platform/configuration condition, zero selected subtests remain runnable on all matching stages. If its condition matches no live CI stage, the entry also fails C1 as unscheduled. A QA entry with no platform, cluster, GPU, or launch restriction is platform-agnostic: it passes the platform check, and a skip fails C1 only when it fires on every platform. An entry passes C1 when at least one selected subtest can run on at least one applicable platform or stage.

> **Waives:** Apply skip waives only to matching nodes and lanes (`full:<platform>/` or `full:sm<N>/`). Report fully covered entries as **Waived** and audit uncovered selections separately. Preserve covered registrations unless retiring them for a verified independent reason. See step 7 for waives orphaned by a confirmed retirement.

Flag **C1 (Entirely Skipped)** for an unwaived entry when:

- **No matching live stage:** Step 1 rules out every live consumer with known render values. Mark **Unresolved** for unknown runtime values or stage discovery gaps.
- **Missing or renamed id:** The consumer and its literal, inherited or generated IDs prove the selector absent. Use the generated perf rules in step 2 before classifying an ID.
- **Keyword or marker selects nothing:** A parsed `-k` or `-m` expression matches zero resolved node ids, or `--ignore` removes every selected file.
- **Hardware / SM marker exclusion:** On every scheduled GPU/arch, all subtests trigger `skip_pre_blackwell`, `skip_pre_hopper`, `skip_no_hopper`, `skip_post_*`, `skip_rubin`, `force_ampere`, `skip_arm`, or `skip_x86`. A skip that does not trigger on any stage listed for that block is not C1.
- **Device-count or topology mismatch:** Compare GPU count related guards against the mako condition related to the test entry. For QA, use the case's effective launch settings. Mark **Unresolved** for unknown runtime settings.
- **CPU / GPU markexpr mismatch:** A CPU stage (`--unittest-markexpr='cpu_only'`) lists a file or test without `pytest.mark.cpu_only` (`pytest_ignore_collect`), or a GPU stage (`'not cpu_only'`) lists an entry containing only `cpu_only` items.
- **Missing CI CLI flag:** The test skips unless `--run-ray` or another `--run-*` flag that the matching stage does not pass. `pytest.mark.ray` without `--run-ray` is this case.
- **Environment gap skip:** `pytest.skip`, `pytest.importorskip`, or `unittest.skipIf` fires for a missing checkpoint, dataset, or optional package on every matching stage.
- **Other runtime skips that kill every subtest:** On every scheduled GPU/arch/node-count/flag, every selected subtest hits `skip_less_device_memory`, `skip_device_not_contain`, `skip_device_contain_gb200`, `skip_fp8_*`, `skip_fp4_*`, `skip_blackwell*`, `skip_single_gpu`, `pytest.mark.skipif`, or an unconditional `pytest.skip(...)`.
- **Vacuous pass:** `GTEST_SKIP()`, empty `ctest`, or `test_unittests_v2` hitting `_junit_all_tests_skipped` while reporting green or skipped without failure.

Do not flag C1 for a partial skip: if at least one subtest in a directory or file entry runs on a matching stage, the entry passes C1.

Before confirming a C1 finding, check history for the entry's own stage or QA lane. If a credible PASSED result comes from a run after the suspected issue took effect, keep the entry registered and mark **Unresolved**. Include the static evidence and the run link. For unit-test list entries use the outer `test_unittests_v2[<entry>]` result only after the runner started distinguishing all-skipped runs. For direct entries use the node ID. Exclude aggregate and wrapper results that can pass without executing any inner test. If history is unavailable, record that and make the decision on the remaining evidence.

1. **Test history link:** Look up the node id and its scheduled stage or QA list on [TensorRT-LLM test history](https://trtllm-infra-dashboard.nvidia.com/test-history). Record the link, or `unavailable` when the dashboard cannot be opened.
2. **Skipped since:** Record the date the skip started. Use the earlier of the commit that introduced the current skip (`git log -L` or `git log -S`, not a later sort-only change) and the NVBug filing date, or the earliest NVBug comment that mentions this skip. Record any cited NVBug beside that date. When neither exists, record `no tracked start`.

### 4. Check Invalid Criterion 2: Claim Mismatch, Escape Path, Silent Fallback, or 100% Duplicate

An entry belongs to C2 when runnable subtests fail to verify what they claim, hit an undocumented escape/fallback path, or are a 100% duplicate. A 100% duplicate is a fallback that reaches the same leaf path as a sibling test, or a narrower list entry already selected by a file or directory entry on the same stage and markexpr with compatible execution boundaries and scheduling options (`ISOLATION`, `TIMEOUT`).

For every runnable subtest, extract its **claim** from node id (`file::Class::func[params]`), `parametrize_with_ids` / `parametrize` tokens, docstring, inline comments, list comments, and `condition`. Trace the test body, fixtures, and product source (`tensorrt_llm/`, `cpp/`, kernels) to leaf execution. Flag **C2 (Claim Mismatch / Escape or Fallback / 100% Duplicate)** when:

- **Parameter not on function:** A `name=value` token in the list id is absent from the function signature or parametrization.
- **Parameter ignored or overwritten:** An accepted parameter never reaches `LLM(...)` or the config object, or is overwritten by defaults in the body.
- **Flag dropped by selector/validator:** A selector or config validator (`CommunicationFactory.create_strategy`, attention/GEMM/quant dispatch, `llm_args.py`) coerces or resets the claimed flag or backend for the tested `(gpu_sm, dtype, tp/ep/cp/pp)` tuple.
- **Threshold outside test cap:** A schedule or trigger sits above a cap in the same test (for example `draft_len_schedule` > `max_batch_size`, or `max_tokens=1` skipping decode, overlap, or CUDA graph capture).
- **Harness decides claim:** A fixture or helper picks the mode or worker claimed to be controlled by the tested config.
- **Undocumented escape branch:** An early `return` happens before assertions, `try/except: pass` swallows the failure, a silent `pytest.skip` or unannounced mock/stub replaces the real path, or a synthetic/local fallback oracle is used (`fail_if_path_is_invalid=False` or a fallback processor loader) when real inputs fail.
- **Unverified claim or duplicate leaf:** Assertions check only generic finiteness or accuracy without proving the claimed path ran (flag, dispatch choice, call count, sharding state, nonzero delta), or a fallback sends the test to a leaf path already covered by a sibling test.
- **100% duplicate list entry:** A narrower entry (`file.py::test_x`) is already selected by a file or directory entry on the same stage and markexpr, and the parent preserves the child's execution boundaries and scheduling options (`ISOLATION`, `TIMEOUT`). Check execution compatibility before classifying the child as removable; do not mark it as a duplicate if removing it would change its outer session or time budget.

A fallback path is valid **only** when the test name, docstring, and assertions explicitly document and verify that the intended fallback triggered. Distinct entries that differ in backend, boundary, or lifecycle and execute distinct leaf paths are not duplicates.

Quick check for any C2 claim: find the line asserting that the claimed feature actually executed. If the feature can be turned off or bypassed without failing any assertion, the case fails C2.

If the available evidence cannot settle a C2 finding, mark it **Unresolved**. If the finding is confirmed and step 7 prevents cleanup, mark it **Cleanup Deferred**. See [references/invalid-patterns.md](references/invalid-patterns.md) for concrete pattern examples and evidence checklists.

### 5. Attribute Owners

Resolve owners for each invalid entry. Do not attribute valid waive-covered entries as invalid findings:

1. **Line author, chosen by the action:** Resolve this first. Name one person with `git blame -L <start>,<end> -- <file>`, or a GitLens blame of that same range. Cite the short SHA, author display name, and PR number when the commit message or `gh` has one. Never include a raw email address.
   - **Deleting or editing the list entry:** Name the author of that list line. When the blame is only a later sort, rewrap, or comment-only change, walk `git log -L <line>,<line> -- <list file>` and take the earliest commit that added the selector.
   - **Changing the test:** Name the author of the test `def` and the decorators directly above it.
   - **Both:** A finding that removes the list line and also edits the test names both authors.
   - **Neither:** A finding left unchanged has no action line author, so name the CODEOWNERS team only.
   - When `.git` is absent, the line author is missing. Record `author unavailable` and use the CODEOWNERS team.

2. **Team owner:** If the line author is missing or inactive, match both the test path and the affected source path against `.github/CODEOWNERS` using **last-matching-pattern-wins** precedence (subsystem rules override generic `/tests/integration/test_lists/test-db` and `*` fallback rules). In trimmed sandboxes without `.github/CODEOWNERS`, check `CODEOWNERS.txt` if present, otherwise report `unknown (no CODEOWNERS in workspace)`.

The Owner cell is the action-specific line author. Use the CODEOWNERS team only when that author is missing or inactive, or when the finding changes no file.

### 6. Report Findings

Output scan totals (L0 and QA files/entries, valid, C1, C2, Waived and Unresolved), followed by **Invalid Entries**, **Coverage Summary**, and **Manual Review**. For each confirmed invalid entry record list, line, selector, schedule, criterion, type, evidence, history, skipped-since date, owner, suggested action, and coverage afterwards. In Coverage Summary, name the surviving test and stage or QA lane, or record lost coverage. Include Cleanup Deferred entries in their confirmed C1/C2 totals and show the deferred count as a subset of those totals.

#### Manual Review

- **Unresolved** applies when missing or conflicting evidence prevents a validity decision. Examples include unknown stage render values, dynamic selection or runtime behavior, and passing history that contradicts a suspected C1 finding. Record the evidence needed to settle the suspected criterion.
- **Cleanup Deferred** applies when C1 or C2 is confirmed and a safeguard in step 6 or 7 prevents the cleanup. Keep the confirmed criterion and type in **Invalid Entries**. Record the safeguard and the next step for review.

Use the two statuses as subsection headings under **Manual Review**. Use one row per distinct entry, name every block that repeats it, and write `none` under an empty heading. Preserve registrations for both statuses.

| Entry and list locations | Stages or QA lanes | Criterion and evidence | Reason for review | Owner | Next step |
|---|---|---|---|---|---|
| Selector, list `file:line`, and repeating blocks | Affected live stages or QA lanes and relevant render or launch settings | Suspected or confirmed C1/C2, exact `file:line` evidence, and relevant run links | Missing or conflicting evidence, or the specific cleanup safeguard | CODEOWNERS team for unchanged entries | Evidence needed to decide validity, or action needed to proceed with cleanup |

Assign every invalid row a **Type** aside from **Criterion**, which describes a more detailed reason for the invalidness, using the first match:

| Type | When it applies |
|---|---|
| Untracked skip | C1. A skip marker, condition or call makes the whole entry unrunnable and has no tracking bug or covering waive. |
| Tracked skip without waive | The skip that makes the entry invalid cites an NVBug in its reason or an adjacent comment. Preserve the registration and mark **Cleanup Deferred** with the bug unless independent evidence confirms retirement or duplicate coverage. |
| Dead block | C1. No live consumer remains and repository evidence shows that the platform or backend was retired. If all live consumers are ruled out but the block is temporarily disabled or retirement is unclear, preserve it and mark **Cleanup Deferred**. If whether a live consumer exists is still unknown, mark **Unresolved**. |
| Duplicate entry | C2. A parent entry selects the same test on the same stage and markexpr with compatible execution boundaries, ISOLATION and TIMEOUT, even across blocks. |
| Other | The reason matches none of the types above. |

### 7. Apply Suggested Changes and Validate

Apply only the requested, confirmed cleanup. Update the step 6 Manual Review report whenever a safeguard blocks an edit or validation changes the outcome.

- Preserve registrations whose invalidity comes from a tracked skip and mark **Cleanup Deferred**. A verified independent retirement or duplicate can still be removed. Apply the step 6 distinction for temporarily disabled blocks and blocks whose retirement is unclear.
- Make no list, marker, block-condition or QA-launch edit that makes a test start to run on a stage or QA lane where it did not run, including moves and corrected selectors. Mark the entry **Cleanup Deferred** and record the proposed edit and a destination with the right coverage and cadence. The owner can make the edit once a run explicitly naming that stage (`/bot run --stage-list "<stage>"`), or an on-demand run of the QA lane, shows the test PASSED with the proposed settings. Collection and a default `/bot run` do not establish this: the default run excludes Post-Merge, `-OnDemand-` and post-merge `-k_of_N` stages and runs no QA lane.
- Before removing entries, check the number of active entries rendered across all matching blocks for each affected live stage, using the complete set of proposed edits. Use the stage's split count from `buildStageConfigs` (`splitCount`), the fourth element of its stage tuple, or 1 for direct sanity calls. Require at least as many rendered entries as splits. For multi-node PerfSanity (`Disagg-PerfSanity`, or `PerfSanity` with `nodeCount > 1`), preserve the entry count, which must equal the split count. If an edit would violate either rule, the current count already violates it, or the counts cannot be confirmed, keep the affected entries and mark **Cleanup Deferred**. Record the stage, split count, and current and proposed rendered counts where known. Keep at least one test in every live QA group. If a proposed edit would empty a group, preserve the affected entries and mark **Cleanup Deferred** with the group name.
- When a confirmed cleanup removes every entry from a block, delete the block. Delete the context if it has no blocks left.
- For findings affecting generated config-database lists (for example, `tests/integration/test_lists/qa/llm_config_database.yml`) and their companion benchmark configs, mark **Cleanup Deferred** without editing those files. Examples of the companion configs are `tests/scripts/perf-sanity/aggregated/config_database_b200_nvl.yaml` and `tests/scripts/perf-sanity/aggregated/config_database_h200_sxm.yaml`. In the finding, cite the relevant recipe from `examples/configs/database/lookup.yaml` or the selection logic in `scripts/generate_config_database_tests.py` when you can trace the cause.
- Preserve active waives. When a confirmed removal or parameter change leaves an orphaned waive, remove only the matching obsolete waive. If committing the cleanup, include the waive deletion in the same commit as the removal or parameter change that caused it. List every removed registration and each obsolete waive deleted in the Decisions table. Verify against the full checkout with `check_test_list.py --validate`. For perf waives, check both L0 and QA registrations manually. Keep the last L0 registration if a perf waive is still needed by QA. Preserve `perf/test_perf.py` waives. Mark the associated finding **Cleanup Deferred** if either safeguard blocks its proposed cleanup.
- Keep unlisted Python functions unless an exact duplicate can be retired. Put the reason for unlisting and restoration criteria in the PR description.
- For environment-dependent skips, mark **Unresolved** if the available evidence cannot establish C1. If C1 is confirmed, mark **Cleanup Deferred** and record the missing prerequisite. A wiring or assertion change must be sound on every collecting L0 stage and QA platform. Never turn an existing skip into a failure while any collecting lane can still hit it. Leave shared runners, conftest files and test helpers out of automated cleanup. Mark **Cleanup Deferred** when a confirmed finding requires editing those files or when a proposed wiring or assertion fix cannot be shown sound across all collecting lanes and no permitted scoped fix is available.
- Drop a parametrized value only if its case is unreachable on every collecting stage/build, no surviving registration or waive names it, retained entries still collect, and dependent parameter tables and positional IDs stay stable. Otherwise repair only the affected list entry if permitted, or mark **Cleanup Deferred**.

Run targeted validation and record the exact tested tree and any unavailable checks. For non-CPU edits, collect with the environment and markers of the affected stages:

```bash
python3 scripts/check_test_list.py --validate --check-duplicate-waives
pytest --collect-only -q <each touched test file>
pre-commit run --files <changed files>
```

Check edited QA files using their own consumer and confirm that live groups still contain tests. If the external trtllm-ci runner for `qa/perf/llm_perf_multinode.yml` is unavailable, record its consumer check as not run. When using the list checker's `--qa` collection path, use a disposable copy because it removes generated perf list files. With a matching build, run the affected `cpu_only` list-contract tests (config database sync, Modeling V2 CI selection and DeepSeek-V4.1 launch, or ModelExpress loader as applicable). For removals, request explicit CPU L0 coverage in the PR validation plan: removal-only CBTS can select no test stage. On a validation failure caused by a proposed cleanup, roll back its complete edit, including any paired test or waive edit. Record the failed check and mark **Cleanup Deferred** if the finding still holds. If validation calls the finding itself into question, reassess it and mark **Unresolved** if validity remains uncertain.

### 8. Commit, Push, or Open a PR When Requested

Keep the audit scope, proposed patch, and validation results available for review. For a new publication, use the unique branch created in the audit worktree from fetched NVIDIA main. Run step 7 against the exact assembled changes before carrying forward any passing results. Mark checks unavailable there as not run. Use the actual local author identity and sign each commit with `git commit -s`.

Resolve `GH_CONFIG_DIR` from the user's setting or default to `$HOME/.config/gh`. Prefix each `gh` command with that setting. Resolve the publishing login with `GH_CONFIG_DIR="${GH_CONFIG_DIR:-$HOME/.config/gh}" gh api user --jq .login`. Verify that the configured fork remote's push URL points to `<login>/TensorRT-LLM` on GitHub (HTTPS or SSH, ignoring case).

Before pushing for a new cleanup PR, check for the user's existing open cleanup PRs by title:

```bash
GH_CONFIG_DIR="${GH_CONFIG_DIR:-$HOME/.config/gh}" gh pr list --repo NVIDIA/TensorRT-LLM --state open \
  --search 'author:@me in:title "Invalid L0 and QA test clean up"' --json url,headRefName
```

If the search fails, report the blocker and stop before pushing. If it finds an open cleanup PR, report its URL and do not open another. If a different PR blocked the run, start a new audit on fresh NVIDIA main after that PR closes before attempting publication.

When the user requests a follow-up to an existing open cleanup PR, read its head repository and `headRefName` from GitHub and verify they match the user's fork. Fetch that head from the fork and use the matching branch in an isolated worktree. Reuse its dedicated worktree if it already exists, preserving any local changes. Revalidate the assembled tree under step 7, then push to that same fork branch. For a new or existing cleanup branch, use `git push -u <fork-remote> <branch>` from its worktree. Use a normal push, and stop to inspect a rejected update.

Open one cleanup PR per audit so step 7 checks the removals, split counts and related waive edits together. Put removals of confirmed untracked skips, retired dead blocks and duplicate entries in the first commit. Put other edits in the second commit. Exclude edits for entries marked **Unresolved** or **Cleanup Deferred** from both commits. Skip empty commits and stage only the matching hunks when both groups touch the same file.

For a requested new PR, fill the [PR description template](references/pr-description-template.md) and use `gh pr create --draft --body-file` after the preflight check and push. Report the PR URL after creation. If tools or authentication are unavailable, preserve the audit, patch, and draft body and report the publication blocker. Include the fork and login check, open PR lookup, push, and PR creation commands for manual publication.

## Examples

The following examples use the bundled eval fixtures.

### Example 1: Stage architecture skip (`C1`) and valid waive preservation

- **Scan finding:** `l0_h100.yml` lists `unittest/_torch/moe/test_gptoss_cutlass.py::test_gptoss_w4_cutlass`, decorated with `@skip_pre_blackwell` while the fixture's `DGX_H100-PyTorch-1` stage runs `l0_h100` on H100 (SM90) with one split. Sibling `test_gptoss_w4_triton` in `l0_h100.yml` is covered by a `SKIP (https://nvbugs/0000000)` registration in `waives.txt`.
- **Owner:** The action deletes the list entry and leaves the test function unchanged, so the Owner cell is the author of the `l0_h100.yml` line. Use `@NVIDIA/trt-llm-moe-devs` only if that author is missing or inactive. `test_gptoss_w4_triton` is excluded because `waives.txt` covers it.
- **Action:** Remove `test_gptoss_w4_cutlass` from `l0_h100.yml` (keep it in `l0_b200.yml` where SM100 runs it with no coverage lost). Exclude `test_gptoss_w4_triton` from invalid findings because its `waives.txt` line covers the entry. Preserve its H100 registration and waiver line. The H100 list still has one entry for its single split.

### Example 2: Silent selector fallback (`C2`)

- **Scan finding:** `l0_dgx_b200.yml` lists `unittest/_torch/moe/test_moe_comm.py::test_nvfp4_low_precision_combine[parallelism=tp4-low_precision_combine=True]`. Tracing `moe_comm_selector.py` shows `moe_tp_size != 1` selects `AllGatherReduceScatter(..., low_precision_combine=False)`, silently dropping the claimed flag and duplicating `tp4-low_precision_combine=False`.
- **Owner:** The action both removes the `tp4-True` list line and edits the test, so the Owner cell names the author of that `l0_dgx_b200.yml` line and the author of `test_nvfp4_low_precision_combine`. Use `@NVIDIA/trt-llm-moe-devs` only if either author is missing or inactive.
- **Action:** Remove only the `tp4-True` entry from `l0_dgx_b200.yml` (keep `tp4-False`, `ep4-False`, and `ep4-True`). Remove `("tp4", True)` from the test's `@parametrize_with_ids` values with an explanatory comment, while keeping the other three parameter values and the test function. Validate, and open a PR stating `tp4-False` covers AllGather and `ep4-True` covers `low_precision_combine`.

## Validate the bundled eval cases

After applying an eval case to a copy of the bundled `tests-mini` fixture, check the edited copy with Python 3.10+ and PyYAML. Pass the case ID from `evals/evals.json`.

```bash
python3 .agents/skills/trtllm-invalid-case-cleanup/scripts/validate_cleanup.py \
  /path/to/edited/tests-mini --case ticc-fallback-drops-claimed-flag
```

The script checks the expected list removals, retained entries, waives, and required AST changes. The eval assertions cover the diagnosis, test remediation, and PR write-up.

## Limitations

- **Static limits:** Mark **Unresolved** when validity depends on device or runtime state that static inspection cannot settle: a device-dependent skip, a nonliteral `pytest_generate_tests` hook, a dynamically added `-m` marker, a missing method in the class MRO, a runtime config download, or hardware-specific autotuning.
- **Sandbox limits:** Without `.git`, `.github/CODEOWNERS`, or `gh`, report unavailable ownership history and provide the PR title, body, and step 8 commands for manual publication when requested.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `test_to_stage_mapping.py` returns stages that fail at runtime | The mapper can miss stage-less blocks and closure-built stages and does not model all render conditions | Cross-check direct consumers and render inputs as in step 1 |
| `CPU-*` stage skips an entire file unexpectedly | `tests/unittest/conftest.py::pytest_ignore_collect` skips files without literal `pytest.mark.cpu_only` | Verify `cpu_only` markers match `CPU-*` vs GPU `not cpu_only` stage rules |
| `gh pr create` fails in offline/sandbox mode | No network, remote fork, or GitHub auth | Provide the PR title, rendered PR body, and step 8 commands for checking the fork and open PRs, pushing, and opening the draft |
| Test history cannot be opened | The infra dashboard requires internal access or is unavailable | Record the test-history link as `unavailable` and decide on the static evidence (step 3) |

## References

| File | Purpose |
|---|---|
| [references/invalid-patterns.md](references/invalid-patterns.md) | Selector resolution, L0 and QA C1/C2 patterns, evidence checklists, and exclusions |
| [references/pr-description-template.md](references/pr-description-template.md) | PR body skeleton with Owner and Coverage columns |
| [evals/evals.json](evals/evals.json) | Case prompts, expected outcomes, and grading assertions |
| [evals/files/tests-mini/](evals/files/tests-mini/) | Baseline fixtures shared by both eval cases and the validator |
| [scripts/validate_cleanup.py](scripts/validate_cleanup.py) | Checks the edited fixture for the selected eval case |
