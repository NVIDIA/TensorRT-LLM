---
name: trtllm-invalid-case-cleanup
description: Audit TensorRT-LLM L0 and QA test lists for invalid entries
  caused by skips or undocumented fallbacks. Report owners and open cleanup
  PRs for CI-list validity issues.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
---

# TensorRT-LLM L0 and QA Invalid-Case Audit and Cleanup

Scan every L0 test-db entry and QA test-list entry in the repository, check whether the tests they refer to are valid, report invalid entries with reasons and owners, and open a cleanup PR with suggested fixes.

An L0 or QA entry is **valid** only when BOTH conditions hold:

1. **Not entirely skipped (Condition 1):** At least one subtest referred by the entry can execute on the platform the list specifies (if any).
2. **Exact claim, no undocumented escape or fallback, and no 100% duplicate (Condition 2):** Every runnable subtest checks what its node id, parameters, docstrings, and comments claim, without hitting an undocumented escape branch or silent fallback path. The entry is also invalid when it is a 100% duplicate: a fallback that reaches the same leaf path as a sibling test, or a narrower list entry already selected by a file or directory entry on the same stage and markexpr.

## When to Use

Use this skill when asked to:

- Audit all TensorRT-LLM L0 `test-db` lists (`test-db/l0_*.yml`) and QA test lists under `tests/integration/test_lists/qa/`, or a specific list/subsystem, for invalid, skipped, vacuous, or fallback-masked test cases.
- Identify owning teams and recent authors for invalid L0 or QA entries and prepare cleanup edits plus a PR.

Do **not** use this skill to write brand-new feature tests from scratch or perform flaky-test diagnosis.

## Prerequisites

- Repository checkout of `TensorRT-LLM` (read `tests/AGENTS.md`, `tests/unittest/AGENTS.md`, `tests/integration/test_lists/AGENTS.md`, and `tests/integration/test_lists/qa/README.md` before modifying files).
- Python 3 environment with `pyyaml` for list validation (`python3 scripts/check_test_list.py`).
- Git history and `.github/CODEOWNERS` for owner attribution. Use `git blame -L` (or a GitLens blame of the same line range) on the line the action changes; authenticated `gh` (`repo` scope) and a fork remote for opening the PR.
- In trimmed or offline sandboxes without GPU, wheel, git, or network, inspect source/lists statically and output the rendered PR title, body, and command in the final answer instead of running `pytest` or `gh`.

## Instructions

Do not infer validity from test names alone, and do not run the full test suite to discover invalid entries. Inspect code, list conditions, waives, and stage mappings statically, citing exact `file:line` evidence for every finding. Leave valid entries out of the invalid table, and move anything you cannot verify statically into **Unresolved** without editing it.

### 1. Enumerate All L0 and QA Entries and Their Schedules

1. Glob every `tests/integration/test_lists/test-db/l0_*.yml` file across the repository. Also glob every `tests/integration/test_lists/qa/**/*.yml` and `*.txt`; include `qa/functional/`, and classify each list by its consumer. Do not treat `infra_dry_run.yml` as an L0 list.
2. For L0, parse every context block (every top-level key other than `version`) and every entry under `tests:`, recording file path, line number, `condition` (`terms`, `ranges`, `wildcards`, `match_any`, `match_none`), and selector text. Strip scheduling directives (`ISOLATION`, `TIMEOUT (N)`) and YAML comments (`# ...`) when resolving node ids; scheduling options are not test claims.
3. For QA, read `tests/integration/test_lists/qa/README.md` and resolve each list with its actual consumer: `qa/*.yml` uses the pinned `trt-test-db` database schema; `qa/functional/*.txt` is a direct test-list; `qa/functional/llm_function_multinode.yml` uses exact `tests[].case` node ids plus inherited `defaults.launch`; other functional YAML must be checked against its documented schema. Do not pass the multinode launch YAML directly to `trt-test-db`.
4. Map L0 blocks to live stages in `jenkins/L0_Test.groovy` (`x86TestConfigs`, `SBSATestConfigs`, `buildStageConfigs`, `getMakoArgsFromStageName`, `parseTaskConfigFromStageName`). You can run `python3 scripts/test_to_stage_mapping.py --tests "<id>"` for quick lookup, then verify `ranges` (`system_gpu_count`), `wildcards` (`gpu`), `orchestrator` (`mpi`/`ray`), `auto_trigger`, `backend`, and `stage` (`pre_merge`/`post_merge`) directly against `jenkins/L0_Test.groovy`.
5. For QA, record the documented weekly, release, and on-demand schedule, launch parameters, generated temporary lists, and internal consumer when available. When the runner's platform is outside this checkout, use a platform or node-count token in the list filename as a predefined scheduling expectation for history lookup and comparison, not as a hard restriction: examples include `b200`, `h100`, `spark`, `rtx6k`, `gb300`, and `multinode`. A filename with no platform or node-count token provides no predefined platform or GPU-count expectation. Explicit `nodes`, `world_size`, or GPU-count fields inside the list still apply. Do not mark an entry invalid only because observed infrastructure differs from a filename expectation, and do not invent an L0 stage mapping.
6. Record L0 stage runner flags from `jenkins/L0_Test.groovy`: `CPU-*` passes `--unittest-markexpr='cpu_only'`, `PackageSanityCheck` and `*-Sanity-Test` pass `""`, all other GPU stages pass `'not cpu_only'`, and only `*-Ray-*` passes `--run-ray`.

### 2. Resolve Each Entry to Its Referred Subtests

Resolve every L0 or QA entry according to its runner:

- **`unittest/...`:** Invoked through `tests/integration/defs/test_unittests.py::test_unittests_v2` under `tests/unittest/`. Apply entry `-k`/`-m`/`--ignore` options with the selector procedure below, the stage `--unittest-markexpr` and `--run-ray`, `tests/unittest/conftest.py::pytest_ignore_collect` (which skips any `test_*.py`/`*_test.py` file lacking literal `pytest.mark.cpu_only` when `cpu_only` is active), and hierarchical inner waives in `tests/unittest/conftest.py::apply_waives_ut` (exact -> strip `[params]` -> strip `::func` -> strip `::Class`).
- **Direct integration entries (`accuracy/`, `disaggregated/`, `examples/`, `llmapi/`, etc.):** Relative to `tests/integration/defs/`, filtered by `modify_by_test_list` and outer waives (`full:<platform>/` and `full:sm<N>/` in `tests/integration/defs/test_list_parser.py`).
- **C++ test wrappers (`cpp/test_unit_tests.py::...`):** Trace both the Python wrapper and the underlying CTest/GTest binary under `cpp/tests/`.
- **Perf sanity entries (`perf/test_perf_sanity.py::...`):** Resolve generated IDs (`PERF_SANITY_TEST_CASES`, `WARMUP_TEST_CASES`), config YAMLs under `tests/integration/defs/perf/`, and `tests/test_common/perf_sanity_matching.py`.
- **QA entries:** Resolve `qa/*.yml` through the `trt-test-db` reader, direct `qa/**/*.txt` lists through the `--test-list` consumer, and functional YAML through its documented `case` and `launch` fields. Check generated temporary lists and inherited launch defaults rather than treating YAML metadata as a pytest node id.
- **Parametrize IDs:** When `check_test_list.py --validate` reports an unverifiable parametrize ID, resolve the bracket ID with a script, then apply Criteria 1 and 2 to that node id. Evaluate only the ID expression: `parametrize` / `parametrize_with_ids` argvalues that are names (`MULTI_GPU_TEST_PARAMS`, `TEST_PARAMS`, `_MARATHON_CONFIGS`), calls, comprehensions, `pytest.param`, or other small expressions; an `ids=` callable; and `pytest_generate_tests` when the hook only reads a literal table in the test module, such as `DEPLOYMENTS`. The script may import the helper that builds the ID. It must not execute the test body, download a checkpoint, or query the GPU. When the expression imports a GPU library or reads the device, enumerate the ID format from its literal tables as in `references/invalid-patterns.md` and do not call the generator. A resolved ID is checked like a literal ID: it must be one of the generated or enumerated IDs, and its skip markers, waives, and claim trace follow Criteria 1 and 2. Resolving the ID does not by itself prove Condition 2. A skip predicate that reads the device can still drop a kept ID; that drop stays **Unresolved**.
- **Inherited tests:** When the listed file has no `def test_*` for the named function, follow the class bases and use the method defined on the base. `TestQwen3VL::test_all`, `TestQwen3VLMoe::test_all`, `TestQwen3_5VL::test_all`, `TestQwen3_5MoeVL::test_all`, `TestCosmos3::test_all`, and `TestCosmos3Edge::test_all` are `TestModelingMultimodal.test_all` in `tests/unittest/_torch/modeling/test_modeling_multimodal.py`. Apply Criteria 1 and 2 to that body and its decorators. If the method is absent from the class MRO, leave the entry **Unresolved**.
- **`-k` and `-m` selectors:** Parse the list entry the way the runner does. A quoted `-k` or `-m` expression is one option; keep the quotes until the expression is extracted. `strip()` of the whole entry followed by a whitespace split drops the closing quote and splits the expression. Apply `--ignore` before selection, then follow **Resolving the selector** in `references/invalid-patterns.md`:
  1. Match `-k` against `def test_*` names in the listed file before building a parametrize ID. `test_moe_backend.py -k "kimi_k3_shape"` keeps `test_trtllm_bf16_dsv3_routing_kimi_k3_shape`.
  2. Match `-m` against literal `pytest.mark.<name>` decorators on the function, its class, and the inherited method. `gpu1`, `gpu2`, `gpu4`, `part0` through `part5`, `not gpu2 and not gpu4`, `gpu2 or gpu4`, `not post_merge`, and `needs_l40s` are this form. A marker added only by a fixture or `pytest_configure` stays **Unresolved**.
  3. Resolve the remaining bracket IDs. When the builder imports a GPU library or reads the device, enumerate the CI ID format and then apply `-k` to `function[id]`. `CUTLASS and W4A8_MXFP4_FP8`, `MEGAMOE_DEEPGEMM`, and `1.702` on `test_moe_backend`, `test_configurable_moe_single_gpu`, `test_configurable_moe_multi_gpu`, and `test_configurable_moe_multi_gpu_eplb` are this case. Each name is a case-insensitive substring, so `NVFP4` also matches `W4A8_NVFP4_FP8`.
  4. Criteria 1 and 2 then apply to the tests the expression keeps. An expression that keeps zero tests is C1 (zero items selected). Do not run `should_skip_*`. A skip predicate that reads the device can still drop every kept ID, and that drop stays **Unresolved**.

### 3. Check Validity Criterion 1: Not Entirely Skipped

An entry passes Criterion 1 only if **at least 1 subtest** can actually run on at least 1 live matching stage. Flag **C1 (Entirely Skipped)** when:

- **No matching live stage:** The block's `condition` matches zero live stages in `jenkins/L0_Test.groovy`.
- **Zero items selected:** Target path/class/func/param no longer exists, `-k`/`-m`/`--ignore` excludes all subtests, or `cpu_only` vs `not cpu_only` leaves zero runnable items.
- **Markers, fixtures, or runtime skips kill all subtests:** On every scheduled GPU/arch/node-count/flag, all subtests trigger integration skip markers (`tests/integration/defs/conftest.py`: `skip_less_device*`, `skip_less_mpi_world_size`, `skip_less_device_memory`, `skip_device_not_contain`, `skip_device_contain_gb200`, `skip_pre_*`, `skip_post_*`, `skip_no_*`, `skip_arm`, `skip_x86`, `skip_fp8_*`, `skip_fp4_*`, `pytest.mark.ray` without `--run-ray`), unittest helpers (`tests/unittest/utils/util.py`: `skip_pre_*`, `skip_no_hopper`, `skip_blackwell*`, `skip_rubin`, `force_ampere`, `skip_num_gpus_less_than`, `skip_single_gpu`), `pytest.mark.skipif`, `unittest.skipIf`, `pytest.importorskip`, unconditional `pytest.skip(...)`, missing checkpoint/model, or `test_warmup` GPU-count skip.
- **Vacuous pass:** `GTEST_SKIP()`, empty `ctest`, or `test_unittests_v2` hitting `_junit_all_tests_skipped` while reporting green or skipped without failure.
- **Waives (`tests/integration/test_lists/waives.txt`):** Follow `tests/integration/test_lists/AGENTS.md`. Flag untracked/indefinite waives (no bug or remediation reason), stale waives (target missing/unlisted), duplicate selectors, and tracked `SKIP (https://nvbugs/...)` lines that cover an entire entry. Keep every static C1 candidate, including a tracked waive, for manual review. Do not edit that registration in the automated cleanup.

After the static C1 list is complete, keep every candidate and append context for manual review. Do not drop a candidate because history shows a run, because the dashboard is unreachable, or because a waive or NVBug already tracks the skip.

1. **Test history link:** Look up the node id and its scheduled stage or QA list on [TensorRT-LLM test history](https://trtllm-infra-dashboard.nvidia.com/test-history). Record the link, or `unavailable` when the dashboard cannot be opened.
2. **Skipped since:** Record the date the skip started. Use the earlier of the commit that introduced the current waive selector and reason (`git log -L` or `git log -S`, not a later sort-only change) and the NVBug filing date, or the earliest NVBug comment that mentions this skip. Record the waive line and NVBug link beside that date. When neither exists, record `no tracked start`.

### 4. Check Validity Criterion 2: Exact Claim, No Undocumented Escape or Fallback, and No 100% Duplicate

For every runnable subtest, extract its **claim** from node id (`file::Class::func[params]`), `parametrize_with_ids` / `parametrize` tokens, docstring, inline comments, list comments, and `condition`. Trace the test body, fixtures, and product source (`tensorrt_llm/`, `cpp/`, kernels) to leaf execution. Flag **C2 (Claim Mismatch / Escape or Fallback / 100% Duplicate)** when:

- **Unwired or overwritten parameter:** Param id token is missing from function signature, never passed to `LLM(...)` or config objects, or overwritten by defaults.
- **Unreachable branch or threshold:** Another parameter prevents the feature from engaging (for example `max_tokens=1` preventing decode/overlap/CUDA graph capture, or schedule thresholds exceeding `max_batch_size`).
- **Harness overrides claim:** Test fixture or helper makes the decision claimed to be tested by product code.
- **Undocumented escape path:** Early `return` before assertions, `try/except: pass`, silent `pytest.skip`, unannounced mock/stub substitution, or fallback to a dummy/local oracle (`fail_if_path_is_invalid=False` or fallback processor loader) when real inputs fail.
- **Silent source fallback:** Backend/strategy/SM selectors (`select_comm_strategy`, MoE/attention/GEMM/quant dispatch, `llm_args.py` validators) silently drop, coerce, or fall back to another implementation for the tested `(gpu_sm, dtype, tp/ep/cp/pp)` tuple.
- **Unverified claim or redundant leaf:** Assertions check only generic finiteness or accuracy without verifying the claimed path ran (flag, dispatch choice, call count, sharding state, nonzero delta), or fallback sends the test to a leaf path already covered by a sibling test.
- **100% duplicate list entry:** A narrower entry (`file.py::test_x`) is already selected by a file or directory entry on the same stage and markexpr.

A fallback path is valid **only** when the test explicitly documents that fallback in its name or docstring and directly asserts that the fallback triggered.

See [references/invalid-patterns.md](references/invalid-patterns.md) for concrete pattern examples and evidence checklists.

> **Scope note:** A C1 action applies only to the entire list entry, because C1 asks whether any subtest selected by that entry can execute. A C2 action may apply to an individual subtest contained by an entry when the action changes the test itself; it does not require removing the whole containing entry.

### 5. Attribute Owners and Report Findings

Resolve owners for each invalid entry and tracked full-entry waive:

1. **Team owner:** Match both the test path and the affected source path against `.github/CODEOWNERS` using **last-matching-pattern-wins** precedence (subsystem rules override generic `/tests/integration/test_lists/test-db` and `*` fallback rules). In trimmed sandboxes without `.github/CODEOWNERS`, check `CODEOWNERS.txt` if present, otherwise report `unknown (no CODEOWNERS in workspace)`.
2. **Line author, chosen by the action.** Name one person with `git blame -L <start>,<end> -- <file>`, or a GitLens blame of that same range. Cite the short SHA, author display name, and PR number when the commit message or `gh` has one. Never include a raw email address.
   - **Deleting or editing the list entry:** CODEOWNERS team plus the author of that list line. When the blame is only a later sort, rewrap, or comment-only change, walk `git log -L <line>,<line> -- <list file>` and take the earliest commit that added the selector.
   - **Changing the test:** CODEOWNERS team plus the author of the test `def` and the decorators directly above it.
   - **Both:** a finding that removes the list line and also edits the test names both authors.
   - **Neither:** a finding left unchanged for manual review names the CODEOWNERS team only.
   - When `.git` is absent, keep the CODEOWNERS team and record `author unavailable`.

The Owner cell is the CODEOWNERS team plus the author selected above.

Output a summary (L0 files scanned, QA files scanned, L0 entries scanned, QA entries scanned, valid, C1 invalid, C2 invalid, unresolved), followed by an **Invalid Entries** table (`List`, `Line`, `Entry`, `Schedule`, `Criterion`, `Type`, `Reason & Evidence (file:line)`, `Test history link`, `Skipped Since (If Applicable)`, `Owner`, `Suggested Action`, `Coverage Afterwards`), **Coverage Summary**, and **Unresolved**. Write one Unresolved row per distinct list entry, and name every condition block that repeats it. Every static C1 candidate stays in that table for manual review.

Assign every invalid row a **Type** aside from **Criterion**, which describes a more detailed reason for the invalidness, using the first match:

| Type | When it applies |
|---|---|
| Untracked device-count skip | C1. A device-count marker (`skip_less_device`, `skip_num_gpus_less_than`, `skip_less_mpi_world_size`) needs more GPUs than every live stage of the block. The entry is absent from `waives.txt`, and the marker cites no NVBug. |
| Tracked waive or skip | C1. `pytest.mark.skip` or `pytest.skip` cites `https://nvbugs/<id>`; or a `waives.txt` line covers the whole entry. |
| Commented-out stage | C1. The block matches no live stage because every `jenkins/L0_Test.groovy` stage for that context is commented out. |
| Redundant entry | C2. A parent file or directory entry in the same block already selects this entry, and the suggested action is to remove the narrower entry. |
| Other | The reason matches none of the types above. |

### 6. Apply Suggested Changes and Validate

Unless the user asked for a report-only audit or the workspace is read-only:

- **Remove dead/unscheduled/duplicate list entries** from the failing L0 or QA list (move an L0 entry to a matching live L0 stage only when cost/cadence fits `tests/AGENTS.md`; move a QA entry only when its documented QA schedule and consumer support the destination). Remove orphaned or untracked lines from `waives.txt` and keep `waives.txt` sorted. Leave an active tracked temporary waive and its list registration unchanged, and carry its test-history link and skip-start date in the report and PR for manual review.
- **Keep unlisted Python functions in-tree** (do not delete unless exact duplicate of a named test) so node IDs remain collectable. Add a `# NOTE:` block directly above decorators explaining what the body/source actually does (`file:line`), why it was unlisted, what fix is needed before restoring, and where coverage remains (if any).
- **Fix unambiguous claim/wiring issues** by wiring parameters, moving thresholds inside bounds, asserting the claimed path executed, and replacing silent environment-gap skips or impossible flag combinations with `pytest.fail(...)`. When dropping invalid `@pytest.mark.parametrize` values, add an explanatory comment above the decorator.

Run validation checks (recording any check skipped for missing local deps in the PR body):

```bash
python3 scripts/check_test_list.py --validate --check-duplicate-waives
python3 scripts/check_test_list.py --l0 --qa --waive
pytest --collect-only -q <each touched test file>
pre-commit run --files <changed files>
```

### 7. Commit, Push, and Create the PR

After the edits are validated, commit with `git commit -s`, push the branch to the fork, and open the PR with the commands below. Skip this step for a report-only audit. If `gh`, git, or the network is unavailable, print the title, the rendered body, and the exact commands below instead of running them.

#### 7a. GitHub username, fork remote, and `gh` auth

```bash
GITHUB_USERNAME=$(gh api user --jq .login)
git remote -v | grep -E "github\\.com/${GITHUB_USERNAME}/TensorRT-LLM"
gh auth status
```

`gh auth status` must show `Logged in to github.com` with `repo` scope. If `gh api user` fails, take `GITHUB_USERNAME` from the fork remote. If no fork remote exists, stop and tell the user to fork https://github.com/NVIDIA/TensorRT-LLM/fork and add `git remote add fork https://github.com/<GITHUB_USERNAME>/TensorRT-LLM.git`. If `gh` is not logged in, tell the user to run `gh auth login` (GitHub.com, HTTPS, `repo` scope) and stop. When `GH_CONFIG_DIR` is set, prefix every `gh` command with it.

#### 7b. Branch from upstream main

```bash
git stash push -u -m "invalid-case-cleanup-wip" -- <changed files>
git checkout main
git pull --rebase https://github.com/NVIDIA/TensorRT-LLM.git main
git checkout -b "${GITHUB_USERNAME}/invalid-case-cleanup"
git stash pop
```

#### 7c. Commit with DCO sign-off

Never commit with an NVIDIA internal email.

```bash
git add <changed files>
git commit -s -m "[None][test] <summary>

<why the invalid entries were removed or fixed>"
```

Use `[<JIRA/NVBug>][test] <summary>` when a tracking id exists.

#### 7d. Push the branch to the fork

```bash
FORK_REMOTE=fork
BRANCH="${GITHUB_USERNAME}/invalid-case-cleanup"
git push -u "${FORK_REMOTE}" "${BRANCH}"
```

If the push is rejected, confirm `gh auth status` shows `repo` scope.

#### 7e. Open the PR on `NVIDIA/TensorRT-LLM`

Pass the filled [references/pr-description-template.md](references/pr-description-template.md) as `--body` through a heredoc:

```bash
gh pr create \
  --draft \
  --repo NVIDIA/TensorRT-LLM \
  --base main \
  --head "${GITHUB_USERNAME}:${BRANCH}" \
  --title "[None][test] <summary>" \
  --body "$(cat <<EOF
<filled pr-description-template.md>
EOF
)"
```

`gh pr create` prints the PR URL. Report that URL back to the user.

## Examples

### Example 1: Stage architecture skip (`C1`) and tracked waive preservation

- **Scan finding:** `l0_h100.yml` lists `unittest/_torch/moe/test_gptoss_cutlass.py::test_gptoss_w4_cutlass`, decorated with `@skip_pre_blackwell` while `jenkins/L0_Test.groovy` runs `l0_h100` on H100 (SM90). Sibling `test_gptoss_w4_triton` in `l0_h100.yml` carries `SKIP (https://nvbugs/0000000)` in `waives.txt`.
- **Owner:** The action deletes the list entry and leaves the test function unchanged, so `@NVIDIA/trt-llm-moe-devs` via `.github/CODEOWNERS` plus the author of the `l0_h100.yml` line. The tracked `test_gptoss_w4_triton` waive is left unchanged, so its row names the CODEOWNERS team only.
- **Action:** Remove `test_gptoss_w4_cutlass` from `l0_h100.yml` (keep it in `l0_b200.yml` where SM100 runs it with no coverage lost). Keep `test_gptoss_w4_triton` in the invalid-entries table for manual review, with its test-history link and the date its waive started, and leave both `l0_h100.yml` and `waives.txt` unchanged.

### Example 2: Silent selector fallback (`C2`)

- **Scan finding:** `l0_dgx_b200.yml` lists `unittest/_torch/moe/test_moe_comm.py::test_nvfp4_low_precision_combine[parallelism=tp4-low_precision_combine=True]`. Tracing `moe_comm_selector.py` shows `moe_tp_size != 1` selects `AllGatherReduceScatter(..., low_precision_combine=False)`, silently dropping the claimed flag and duplicating `tp4-low_precision_combine=False`.
- **Owner:** The action both removes the `tp4-True` list line and edits the test, so `@NVIDIA/trt-llm-moe-devs` via `.github/CODEOWNERS`, plus the author of that `l0_dgx_b200.yml` line and the author of `test_nvfp4_low_precision_combine`.
- **Action:** Remove only the `tp4-True` entry from `l0_dgx_b200.yml` (keep `tp4-False`, `ep4-False`, and `ep4-True`), fail fast with `pytest.fail` in the test when `low_precision_combine=True` and `parallelism != "ep4"` (or comment dropped parametrize values), validate, and open a PR stating `tp4-False` covers AllGather and `ep4-True` covers `low_precision_combine`.

## Limitations

- **Static bounds:** A skip predicate that reads the device after the ID format has been enumerated, a `pytest_generate_tests` hook that is not a pure function of a literal table, a `-m` marker that is not a literal decorator, a named test absent from the class MRO, runtime config downloads, and hardware-specific kernel autotuner choices may remain unresolved without target GPUs; mark those **Unresolved** rather than guessing. Enumerate `MULTI_GPU_TEST_PARAMS`, `EPLB_TEST_PARAMS`, `BASE_TEST_PARAMS`, and `TEST_PARAMS` from their literal tables and apply `-k` to that set instead of leaving the selector unresolved.
- **Sandbox restrictions:** Without `.git`, `.github/CODEOWNERS`, or `gh`, owner history falls back to trimmed files and the PR title, body, and `gh pr create` command are emitted as text for manual creation.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `test_to_stage_mapping.py` returns stages that fail at runtime | Script ignores CBTS `ranges`, `wildcards`, `orchestrator`, and `auto_trigger` | Cross-check the block `condition` directly against `jenkins/L0_Test.groovy` |
| `CPU-*` stage skips an entire file unexpectedly | `tests/unittest/conftest.py::pytest_ignore_collect` skips files without literal `pytest.mark.cpu_only` | Verify `cpu_only` markers match `CPU-*` vs GPU `not cpu_only` stage rules |
| `pytest --collect-only` fails locally due to missing compiled wheel | Missing bindings in dev environment | Use `python3 scripts/check_test_list.py --l0 --qa --waive`, which uses `stubify_bindings` |
| `gh pr create` fails in offline/sandbox mode | No network, remote fork, or GitHub auth | Print the PR title, rendered PR template body, and `gh pr create` command |
| Test history cannot be opened | The infra dashboard requires internal access or is unavailable | Record the test-history link as `unavailable` and keep the static C1 candidate for manual review |

## References

| File | Purpose |
|---|---|
| `references/invalid-patterns.md` | Selector resolution, L0 and QA C1/C2 patterns, evidence checklists, and exclusions |
| `references/pr-description-template.md` | PR body skeleton with Owner and Coverage columns |
| `evals/` | Sandbox eval suite and trimmed fixtures (`tests-mini/`) |
