---
name: trtllm-invalid-case-cleanup
description: Audit TensorRT-LLM L0 and QA test lists for invalid entries caused
  by skips or undocumented fallbacks. Report evidence and owners, and apply or
  publish cleanup when requested.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
---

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
- For a trimmed or offline checkout, use the available static evidence. Record unavailable history, runner data, and validation in the report.

## Workflow

- **Audit** is the default for audit or review requests. Keep the checkout
  read-only. Report findings and propose a patch for confirmed fixes. Use a
  scratch copy to prepare the patch.
- **Apply** edits the confirmed findings the user asked to fix. Preserve
  existing user changes and run the validation in step 7.
- **Publish** uses step 8 when the user asks to commit, push, or open a PR.
  Perform the Git and GitHub actions requested by the user.

## Instructions

Do not run the full test suite to discover invalid entries. Inspect code, list conditions, waives, and stage mappings statically, citing exact `file:line` evidence for every finding. Leave valid entries out of the invalid table, and move anything you cannot verify statically into **Unresolved** without editing it.

### 1. Enumerate All L0 and QA Entries and Their Schedules

1. Glob every `tests/integration/test_lists/test-db/l0_*.yml` file across the repository. Also glob every `tests/integration/test_lists/qa/**/*.yml` and `*.txt`; include `qa/functional/`, and classify each list by its consumer. Do not treat `infra_dry_run.yml` as an L0 list.
2. For L0, parse every context block (every top-level key other than `version`) and every entry under `tests:`, recording file path, line number, `condition` (`terms`, `ranges`, `wildcards`, `match_any`, `match_none`), scheduling directives (`ISOLATION`, `TIMEOUT (N)`), and selector text. Strip scheduling directives and YAML comments (`# ...`) when resolving node ids; scheduling options are not test claims, but must be retained when checking duplicate execution compatibility.
3. QA database YAML uses the pinned trt-test-db reader. QA text lists go through --test-list. The functional multinode YAML supplies tests[].case and launch overrides on top of defaults.launch. The multinode perf YAML uses the separate trtllm-ci parser with clusters, tiers, and conditional waives. See the QA README and file header.
4. Map L0 blocks to live stages in `jenkins/L0_Test.groovy` (`x86TestConfigs`, `SBSATestConfigs`, `buildStageConfigs`, `getMakoArgsFromStageName`, `parseTaskConfigFromStageName`). You can run `python3 scripts/test_to_stage_mapping.py --tests "<id>"` for quick lookup, then verify `ranges` (`system_gpu_count`), `wildcards` (`gpu`), `orchestrator` (`mpi`/`ray`), `auto_trigger`, `backend`, and `stage` (`pre_merge`/`post_merge`) directly against `jenkins/L0_Test.groovy`.
5. For QA, a QA entry is platform-agnostic unless its own list states a platform restriction: a `condition` GPU or `clusters` value, or a launch field such as `nodes`, `world_size`, or `gpus_per_node`. A platform-agnostic entry can run on any QA platform that satisfies the test, so only entries cannot run on any platform belong to C1.
6. Record L0 stage runner flags from `jenkins/L0_Test.groovy`: `CPU-*` passes `--unittest-markexpr='cpu_only'`, `PackageSanityCheck` and `*-Sanity-Test` pass `""`, all other GPU stages pass `'not cpu_only'`, and only `*-Ray-*` passes `--run-ray`.

### 2. Resolve Each Entry to Its Referred Subtests

Resolve every L0 or QA entry according to its runner:

- **`unittest/...`:** Invoked through `tests/integration/defs/test_unittests.py::test_unittests_v2` under `tests/unittest/`. Apply entry `-k`/`-m`/`--ignore` options with the selector procedure below, the stage `--unittest-markexpr` and `--run-ray`, `tests/unittest/conftest.py::pytest_ignore_collect` (which skips any `test_*.py`/`*_test.py` file lacking literal `pytest.mark.cpu_only` when `cpu_only` is active), and hierarchical inner waives in `tests/unittest/conftest.py::apply_waives_ut` (exact -> strip `[params]` -> strip `::func` -> strip `::Class`).
- **Direct integration entries (`accuracy/`, `disaggregated/`, `examples/`, `llmapi/`, etc.):** Relative to `tests/integration/defs/`, filtered by `modify_by_test_list` and outer waives (`full:<platform>/` and `full:sm<N>/` in `tests/integration/defs/test_list_parser.py`).
- **C++ test wrappers (`cpp/test_unit_tests.py::...`):** Trace both the Python wrapper and the underlying CTest/GTest binary under `cpp/tests/`.
- **Perf sanity entries (`perf/test_perf_sanity.py::...`):** Resolve generated IDs against the config directories in use. The defaults are `tests/scripts/perf-sanity/aggregated` and `tests/scripts/perf-sanity/disaggregated`. Honor AGG_CONFIG_FOLDER and DISAGG_CONFIG_FOLDER when supplied. If a QA runner's override is unknown, leave IDs missing from the defaults unresolved.
- **QA entries:** Use the list consumer identified in step 1. Check generated temporary lists and inherited launch defaults when available.
- **Parametrize IDs:** When `check_test_list.py --validate` reports an unverifiable parametrize ID, resolve the bracket ID with a script, then apply Criteria 1 and 2 to that node id. Evaluate only the ID expression: `parametrize` / `parametrize_with_ids` argvalues that are names (`MULTI_GPU_TEST_PARAMS`, `TEST_PARAMS`, `_MARATHON_CONFIGS`), calls, comprehensions, `pytest.param`, or other small expressions; an `ids=` callable; and `pytest_generate_tests` when the hook only reads a literal table in the test module, such as `DEPLOYMENTS`. The script may import the helper that builds the ID. It must not execute the test body, download a checkpoint, or query the GPU. When the expression imports a GPU library or reads the device, enumerate the ID format from its literal tables as in `references/invalid-patterns.md` and do not call the generator. A resolved ID is checked like a literal ID: it must be one of the generated or enumerated IDs, and its skip markers, waives, and claim trace follow Criteria 1 and 2. Resolving the ID does not by itself prove Condition 2. A skip predicate that reads the device can still drop a kept ID; that drop stays **Unresolved**.
- **Inherited tests:** When the listed file has no `def test_*` for the named function, follow the class bases and use the method defined on the base. `TestQwen3VL::test_all`, `TestQwen3VLMoe::test_all`, `TestQwen3_5VL::test_all`, `TestQwen3_5MoeVL::test_all`, `TestCosmos3::test_all`, and `TestCosmos3Edge::test_all` are `TestModelingMultimodal.test_all` in `tests/unittest/_torch/modeling/test_modeling_multimodal.py`. Apply Criteria 1 and 2 to that body and its decorators. If the method is absent from the class MRO, leave the entry **Unresolved**.
- **`-k` and `-m` selectors:** Parse the list entry the way the runner does. A quoted `-k` or `-m` expression is one option; keep the quotes until the expression is extracted. `strip()` of the whole entry followed by a whitespace split drops the closing quote and splits the expression. Apply `--ignore` before selection, then follow **Resolving the selector** in `references/invalid-patterns.md`:
  1. Resolve bracket IDs before applying `-k`. When the builder imports a GPU library or reads the device, enumerate the CI ID format from the literal tables and do not call the generator.
  2. Apply pytest's case-insensitive -k substring matching to collected keywords, including the parameterized name, collection parents, markers, and extra keywords. Unknown hooks or runtime-added keywords can make an empty static result unresolved.
  3. Resolve -m against the actual marker set, including module and class pytestmark, inherited markers, function decorators, and pytest.param marks for the selected parameter ID. Leave dynamic markers unresolved when they affect the result.
  4. Criteria 1 and 2 then apply to the tests the expression keeps. An expression that keeps zero tests is C1 (zero items selected). Do not run `should_skip_*`. A skip predicate that reads the device can still drop every kept ID, and that drop stays **Unresolved**.

> **Scope note:** The criteria use different action scopes. A C1 action applies only to the entire list entry, because C1 asks whether any subtest selected by that entry can execute. A C2 action may apply to an individual subtest contained by an entry when the action changes the test itself; it does not require removing the whole containing entry.

### 3. Check Invalid Criterion 1: Entirely Skipped or Dead Entry

An L0 entry belongs to C1 when, after resolving its selector and applying the filters and skip conditions of every live CI stage matched by its platform/configuration condition, zero selected subtests remain runnable on all matching stages. If its condition matches no live CI stage, the entry also fails C1 as unscheduled. A QA entry with no platform, cluster, GPU, or launch restriction is platform-agnostic: it passes the platform check, and a skip fails C1 only when it fires on every platform. An entry passes C1 when at least one selected subtest can run on at least one applicable platform or stage.

> **Waives (`tests/integration/test_lists/waives.txt`):** Preserve waiver lines and the registrations they cover. Apply skip waives to the selected node and lane, including full:<platform>/ and full:sm<N>/ scope. Record a fully waived entry as **Waived**. A partial waive leaves the uncovered lanes and subtests in the audit.

Flag **C1 (Entirely Skipped)** for an unwaived entry when:

- **No matching live stage:** The block's `condition` (`stage`, `gpu`, `system_gpu_count`, `backend`, `orchestrator`, `cpu`) matches zero live stages in `jenkins/L0_Test.groovy`.
- **Missing or renamed id:** The entry path, class, function, or parametrize id no longer exists, including an ID resolved from the parametrize expression, a pure `pytest_generate_tests` hook, or a `test_*` inherited from a base class.
- **Keyword or marker selects nothing:** A parsed `-k` or `-m` expression matches zero resolved node ids, or `--ignore` removes every selected file.
- **Hardware / SM marker exclusion:** On every scheduled GPU/arch, all subtests trigger `skip_pre_blackwell`, `skip_pre_hopper`, `skip_no_hopper`, `skip_post_*`, `skip_rubin`, `force_ampere`, `skip_arm`, or `skip_x86`. A skip that does not trigger on any stage listed for that block is not C1.
- **Device-count or topology mismatch:** Compare GPU count related guards against the mako condition related to the test entry. For QA, use the case's effective launch settings. Leave unknown runtime setting cases as valid.
- **CPU / GPU markexpr mismatch:** A CPU stage (`--unittest-markexpr='cpu_only'`) lists a file or test without `pytest.mark.cpu_only` (`pytest_ignore_collect`), or a GPU stage (`'not cpu_only'`) lists an entry containing only `cpu_only` items.
- **Missing CI CLI flag:** The test skips unless `--run-ray` or another `--run-*` flag that the matching stage does not pass. `pytest.mark.ray` without `--run-ray` is this case.
- **Environment gap skip:** `pytest.skip`, `pytest.importorskip`, or `unittest.skipIf` fires for a missing checkpoint, dataset, or optional package on every matching stage.
- **Other runtime skips that kill every subtest:** On every scheduled GPU/arch/node-count/flag, every selected subtest hits `skip_less_device_memory`, `skip_device_not_contain`, `skip_device_contain_gb200`, `skip_fp8_*`, `skip_fp4_*`, `skip_blackwell*`, `skip_single_gpu`, `pytest.mark.skipif`, or an unconditional `pytest.skip(...)`.
- **Vacuous pass:** `GTEST_SKIP()`, empty `ctest`, or `test_unittests_v2` hitting `_junit_all_tests_skipped` while reporting green or skipped without failure.

Do not flag C1 for a partial skip: if at least one subtest in a directory or file entry runs on a matching stage, the entry passes C1.

After the static C1 list is complete, remove any candidate covered by `waives.txt`. For every remaining unwaived candidate, append context for review. Do not drop an unwaived candidate because history shows a run, because the dashboard is unreachable, or because an NVBug comment tracks the skip.

1. **Test history link:** Look up the node id and its scheduled stage or QA list on [TensorRT-LLM test history](https://trtllm-infra-dashboard.nvidia.com/test-history). Record the link, or `unavailable` when the dashboard cannot be opened.
2. **Skipped since:** Record the date the skip started. Use the earlier of the commit that introduced the current skip (`git log -L` or `git log -S`, not a later sort-only change) and the NVBug filing date, or the earliest NVBug comment that mentions this skip. Record any cited NVBug beside that date. When neither exists, record `no tracked start`.

### 4. Check Invalid Criterion 2: Claim Mismatch, Escape Path, Silent Fallback, or 100% Duplicate

An entry belongs to C2 when runnable subtests fail to verify what they claim, hit an undocumented escape/fallback path, or are a 100% duplicate. A 100% duplicate is a fallback that reaches the same leaf path as a sibling test, or a narrower list entry already selected by a file or directory entry on the same stage and markexpr with compatible execution boundaries and scheduling options (`ISOLATION`, `TIMEOUT`).

For every runnable subtest, extract its **claim** from node id (`file::Class::func[params]`), `parametrize_with_ids` / `parametrize` tokens, docstring, inline comments, list comments, and `condition`. Trace the test body, fixtures, and product source (`tensorrt_llm/`, `cpp/`, kernels) to leaf execution. Flag **C2 (Claim Mismatch / Escape or Fallback / 100% Duplicate)** when:

- **Parameter not on function:** A `name=value` token in the list id is absent from the function signature or parametrization.
- **Parameter ignored or overwritten:** An accepted parameter never reaches `LLM(...)` or the config object, or is overwritten by defaults in the body.
- **Flag dropped by selector/validator:** A selector or config validator (`select_comm_strategy`, MoE/attention/GEMM/quant dispatch, `llm_args.py`) coerces or resets the claimed flag or backend for the tested `(gpu_sm, dtype, tp/ep/cp/pp)` tuple.
- **Threshold outside test cap:** A schedule or trigger sits above a cap in the same test (for example `draft_len_schedule` > `max_batch_size`, or `max_tokens=1` skipping decode, overlap, or CUDA graph capture).
- **Harness decides claim:** A fixture or helper picks the mode or worker claimed to be controlled by the tested config.
- **Undocumented escape branch:** An early `return` happens before assertions, `try/except: pass` swallows the failure, a silent `pytest.skip` or unannounced mock/stub replaces the real path, or a synthetic/local fallback oracle is used (`fail_if_path_is_invalid=False` or a fallback processor loader) when real inputs fail.
- **Unverified claim or duplicate leaf:** Assertions check only generic finiteness or accuracy without proving the claimed path ran (flag, dispatch choice, call count, sharding state, nonzero delta), or a fallback sends the test to a leaf path already covered by a sibling test.
- **100% duplicate list entry:** A narrower entry (`file.py::test_x`) is already selected by a file or directory entry on the same stage and markexpr, and the parent preserves the child's execution boundaries and scheduling options (`ISOLATION`, `TIMEOUT`). Check execution compatibility before classifying the child as removable; do not mark it as a duplicate if removing it would change its outer session or time budget.

A fallback path is valid **only** when the test name, docstring, and assertions explicitly document and verify that the intended fallback triggered. Distinct entries that differ in backend, boundary, or lifecycle and execute distinct leaf paths are not duplicates.

Quick check for any C2 claim: find the line asserting that the claimed feature actually executed. If the feature can be turned off or bypassed without failing any assertion, the case fails C2.

See [references/invalid-patterns.md](references/invalid-patterns.md) for concrete pattern examples and evidence checklists.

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

Output a summary (L0 files scanned, QA files scanned, L0 entries scanned, QA entries scanned, valid, C1 invalid, C2 invalid, unresolved), followed by an **Invalid Entries** table (`List`, `Line`, `Entry`, `Schedule`, `Criterion`, `Type`, `Reason & Evidence (file:line)`, `Test history link`, `Skipped Since (If Applicable)`, `Owner`, `Suggested Action`, `Coverage Afterwards`), **Coverage Summary**, and **Unresolved**. Write one Unresolved row per distinct list entry, and name every condition block that repeats it. Every unwaived static C1 candidate stays in that table for manual review.

Assign every invalid row a **Type** aside from **Criterion**, which describes a more detailed reason for the invalidness, using the first match:

| Type | When it applies |
|---|---|
| Untracked skip | C1. The case is skipped by `pytest.mark.skip` or `pytest.skip` without nvbugs citation, and no `waives.txt` line covers the whole entry. |
| Tracked skip without waive | C1. `pytest.mark.skip` or `pytest.skip` cites `https://nvbugs/<id>`, and no `waives.txt` line covers the whole entry. |
| Dead block | C1. The block matches no live stage because every `jenkins/L0_Test.groovy` stage for that context is commented out. |
| Duplicate entry | C2. A parent file or directory entry in the same block already selects this entry with compatible execution boundaries and scheduling options (`ISOLATION`, `TIMEOUT`), and the suggested action is to remove the narrower entry. |
| Other | The reason matches none of the types above. |

### 7. Apply Suggested Changes and Validate

Apply only the cleanup the user requested. Keep unresolved findings in the report.

- **Remove dead/unscheduled/duplicate list entries** from the failing L0 or QA list (move an L0 entry to a matching live L0 stage only when cost/cadence fits `tests/AGENTS.md`; move a QA entry only when its documented QA schedule and consumer support the destination). Leave all `waives.txt` lines and their covered list entries unchanged; do not remove a covered list entry solely because it is skipped.
- **Keep unlisted Python functions in-tree** (do not delete unless exact duplicate of a named test) so node IDs remain collectable. Add a `# NOTE:` block directly above decorators explaining what the body/source actually does (`file:line`), why it was unlisted, what fix is needed before restoring, and where coverage remains (if any).
- **Fix unambiguous claim/wiring issues** by wiring parameters, moving thresholds inside bounds, asserting the claimed path executed, and replacing silent environment-gap skips or impossible flag combinations with `pytest.fail(...)`. When dropping invalid `@pytest.mark.parametrize` values, add an explanatory comment above the decorator.

Run validation checks (recording any check skipped for missing local deps in the PR body):

```bash
python3 scripts/check_test_list.py --validate --check-duplicate-waives
pytest --collect-only -q <each touched test file>
pre-commit run --files <changed files>
```

### 8. Commit, Push, or Open a PR When Requested

Keep the audit scope, proposed patch, and validation results available for review.
If the user requests publication, put the selected changes on a branch based on
upstream main, using an isolated worktree if the current checkout contains other
changes. Use the user's fork and run only the requested Git and GitHub actions.
Use the actual local author identity and sign each commit with git commit -s.

Keep the categorized cleanup in the first commit (Untracked skip, Tracked skip
without waive, Dead block, and Duplicate entry). Put Other findings in the
second commit. Skip empty commits and stage only the matching hunks when both
groups touch the same file.

For a requested PR, fill the [PR description template](references/pr-description-template.md)
and use gh pr create with --draft and --body-file. Use the resolved GH_CONFIG_DIR,
or ~/.config/gh when unset. Report the PR URL after creation. If tools or
authentication are unavailable, preserve the audit, patch, and draft body and
report the publication blocker.

## Examples

The following examples use the bundled eval fixtures.

### Example 1: Stage architecture skip (`C1`) and valid waive preservation

- **Scan finding:** `l0_h100.yml` lists `unittest/_torch/moe/test_gptoss_cutlass.py::test_gptoss_w4_cutlass`, decorated with `@skip_pre_blackwell` while `jenkins/L0_Test.groovy` runs `l0_h100` on H100 (SM90). Sibling `test_gptoss_w4_triton` in `l0_h100.yml` is covered by a `SKIP (https://nvbugs/0000000)` registration in `waives.txt`.
- **Owner:** The action deletes the list entry and leaves the test function unchanged, so the Owner cell is the author of the `l0_h100.yml` line. Use `@NVIDIA/trt-llm-moe-devs` only if that author is missing or inactive. `test_gptoss_w4_triton` is excluded because `waives.txt` covers it.
- **Action:** Remove `test_gptoss_w4_cutlass` from `l0_h100.yml` (keep it in `l0_b200.yml` where SM100 runs it with no coverage lost). Exclude `test_gptoss_w4_triton` from invalid findings because its `waives.txt` line covers the entry, and preserve its H100 registration and waiver line.

### Example 2: Silent selector fallback (`C2`)

- **Scan finding:** `l0_dgx_b200.yml` lists `unittest/_torch/moe/test_moe_comm.py::test_nvfp4_low_precision_combine[parallelism=tp4-low_precision_combine=True]`. Tracing `moe_comm_selector.py` shows `moe_tp_size != 1` selects `AllGatherReduceScatter(..., low_precision_combine=False)`, silently dropping the claimed flag and duplicating `tp4-low_precision_combine=False`.
- **Owner:** The action both removes the `tp4-True` list line and edits the test, so the Owner cell names the author of that `l0_dgx_b200.yml` line and the author of `test_nvfp4_low_precision_combine`. Use `@NVIDIA/trt-llm-moe-devs` only if either author is missing or inactive.
- **Action:** Remove only the `tp4-True` entry from `l0_dgx_b200.yml` (keep `tp4-False`, `ep4-False`, and `ep4-True`). Remove `("tp4", True)` from the test's `@parametrize_with_ids` values with an explanatory comment, while keeping the other three parameter values and the test function. Validate, and open a PR stating `tp4-False` covers AllGather and `ep4-True` covers `low_precision_combine`.

## Validate the bundled eval cases

After running a case against a copy of the bundled `tests-mini` fixture, check
the edited copy with Python 3.10+ and PyYAML. Pass the case ID from
`evals/evals.json`.

```bash
python3 .agents/skills/trtllm-invalid-case-cleanup/scripts/validate_cleanup.py \
  /path/to/edited/tests-mini --case ticc-fallback-drops-claimed-flag
```

The script checks the expected list removals, retained entries, waives, and
test functions. The eval assertions cover the diagnosis, test remediation, and
PR write-up.

## Limitations

- **Static limits:** A test entry will be **Unresolved** when it depends on device or runtime state: a device-dependent skip, a nonliteral `pytest_generate_tests` hook, a dynamically added `-m` marker, a missing method in the class MRO, a runtime config download, or hardware-specific autotuning.
- **Sandbox limits:** Without `.git`, `.github/CODEOWNERS`, or `gh`, report unavailable ownership history and emit the PR title, body, and command for manual creation.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `test_to_stage_mapping.py` returns stages that fail at runtime | Script ignores CBTS `ranges`, `wildcards`, `orchestrator`, and `auto_trigger` | Cross-check the block `condition` directly against `jenkins/L0_Test.groovy` |
| `CPU-*` stage skips an entire file unexpectedly | `tests/unittest/conftest.py::pytest_ignore_collect` skips files without literal `pytest.mark.cpu_only` | Verify `cpu_only` markers match `CPU-*` vs GPU `not cpu_only` stage rules |
| `gh pr create` fails in offline/sandbox mode | No network, remote fork, or GitHub auth | Print the PR title, rendered PR template body, and `gh pr create` command |
| Test history cannot be opened | The infra dashboard requires internal access or is unavailable | Record the test-history link as `unavailable` and keep the static C1 candidate for manual review |

## References

| File | Purpose |
|---|---|
| `references/invalid-patterns.md` | Selector resolution, L0 and QA C1/C2 patterns, evidence checklists, and exclusions |
| `references/pr-description-template.md` | PR body skeleton with Owner and Coverage columns |
| [evals/evals.json](evals/evals.json) | Case prompts, expected outcomes, and grading assertions |
| [evals/files/tests-mini/](evals/files/tests-mini/) | Baseline fixtures shared by both eval cases and the validator |
| [scripts/validate_cleanup.py](scripts/validate_cleanup.py) | Checks the edited fixture for the selected eval case |
