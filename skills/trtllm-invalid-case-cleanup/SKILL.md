---
name: trtllm-invalid-case-cleanup
description: Audit all TensorRT-LLM L0 test-db entries for skips or undocumented fallbacks, report owners, and draft cleanup PRs. Use for L0 validity audits.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation
  tags:
    - tensorrt-llm
    - testing
    - ci
    - l0-test-db
    - audit
---

# TensorRT-LLM L0 Invalid-Case Audit and Cleanup

Scan every L0 test-db entry in the repository (`tests/integration/test_lists/test-db/l0_*.yml`), check whether the tests it refers to are valid, report invalid entries with reasons and owners, and open a draft cleanup PR with suggested fixes.

An L0 entry is **valid** only when BOTH conditions hold:

1. **Not entirely skipped (Condition 1):** At least one subtest referred by the entry can actually execute on at least one live scheduled CI stage.
2. **Exact claim, no undocumented escape or fallback (Condition 2):** Every runnable subtest checks what its node id, parameters, docstrings, and comments claim, without hitting an undocumented escape branch or silent fallback path.

## When to Use

Use this skill when asked to:

- Audit all TensorRT-LLM L0 `test-db` lists (`l0_*.yml`) or a specific L0 file/subsystem for invalid, skipped, vacuous, or fallback-masked test cases.
- Identify owning teams and recent authors for invalid L0 tests and prepare cleanup edits plus a draft PR (`--draft`).

Do **not** use this skill to write brand-new feature tests from scratch, triage a single flaky CI log without checking list validity, or edit `qa/` lists unless the user explicitly expands scope beyond L0.

## Prerequisites

- Repository checkout of `TensorRT-LLM` (read `tests/AGENTS.md`, `tests/unittest/AGENTS.md`, and `tests/integration/test_lists/AGENTS.md` before modifying files).
- Python 3 environment with `pyyaml` for list validation (`python3 scripts/check_test_list.py`).
- Git history and `.github/CODEOWNERS` for owner attribution (`git log`, `git blame`); `gh` CLI and fork remote for creating a draft PR.
- In trimmed or offline sandboxes without GPU, wheel, git, or network, inspect source/lists statically and output the rendered draft PR title, body, and command in the final answer instead of running `pytest` or `gh`.

## Instructions

Do not infer validity from test names alone, and do not run the full test suite to discover invalid entries. Inspect code, list conditions, waives, and stage mappings statically, citing exact `file:line` evidence for every finding. Leave valid entries out of the invalid table, and move anything you cannot verify statically into **Unresolved** without editing it.

### 1. Enumerate All L0 Test-DB Entries and Live Stages

1. Glob every `tests/integration/test_lists/test-db/l0_*.yml` file across the repository (exclude `infra_dry_run.yml` and `qa/` unless requested).
2. Parse every context block (every top-level key other than `version`) and every entry under `tests:`, recording file path, line number, `condition` (`terms`, `ranges`, `wildcards`, `match_any`, `match_none`), and selector text. Strip scheduling directives (`ISOLATION`, `TIMEOUT (N)`) and YAML comments (`# ...`) when resolving node ids; scheduling options are not test claims.
3. Map each block to live stages in `jenkins/L0_Test.groovy` (`x86TestConfigs`, `SBSATestConfigs`, `buildStageConfigs`, `getMakoArgsFromStageName`, `parseTaskConfigFromStageName`). You can run `python3 scripts/test_to_stage_mapping.py --tests "<id>"` for quick lookup, then verify `ranges` (`system_gpu_count`), `wildcards` (`gpu`), `orchestrator` (`mpi`/`ray`), `auto_trigger`, `backend`, and `stage` (`pre_merge`/`post_merge`) directly against `jenkins/L0_Test.groovy`.
4. Record the stage runner flags from `jenkins/L0_Test.groovy`: `CPU-*` passes `--unittest-markexpr='cpu_only'`, `PackageSanityCheck` and `*-Sanity-Test` pass `""`, all other GPU stages pass `'not cpu_only'`, and only `*-Ray-*` passes `--run-ray`.

### 2. Resolve Each Entry to Its Referred Subtests

Resolve every L0 entry according to its runner:

- **`unittest/...`:** Invoked through `tests/integration/defs/test_unittests.py::test_unittests_v2` under `tests/unittest/`. Apply entry `-k`/`-m`/`--ignore` options, the stage `--unittest-markexpr` and `--run-ray`, `tests/unittest/conftest.py::pytest_ignore_collect` (which skips any `test_*.py`/`*_test.py` file lacking literal `pytest.mark.cpu_only` when `cpu_only` is active), and hierarchical inner waives in `tests/unittest/conftest.py::apply_waives_ut` (exact -> strip `[params]` -> strip `::func` -> strip `::Class`).
- **Direct integration entries (`accuracy/`, `disaggregated/`, `examples/`, `llmapi/`, etc.):** Relative to `tests/integration/defs/`, filtered by `modify_by_test_list` and outer waives (`full:<platform>/` and `full:sm<N>/` in `tests/integration/defs/test_list_parser.py`).
- **C++ test wrappers (`cpp/test_unit_tests.py::...`):** Trace both the Python wrapper and the underlying CTest/GTest binary under `cpp/tests/`.
- **Perf sanity entries (`perf/test_perf_sanity.py::...`):** Resolve generated IDs (`PERF_SANITY_TEST_CASES`, `WARMUP_TEST_CASES`), config YAMLs under `tests/integration/defs/perf/`, and `tests/test_common/perf_sanity_matching.py`.

### 3. Check Validity Criterion 1: Not Entirely Skipped

An entry passes Criterion 1 only if **at least 1 subtest** can actually run on at least 1 live matching stage. Flag **C1 (Entirely Skipped)** when:

- **No matching live stage:** The block's `condition` matches zero live stages in `jenkins/L0_Test.groovy`.
- **Zero items selected:** Target path/class/func/param no longer exists, `-k`/`-m`/`--ignore` excludes all subtests, or `cpu_only` vs `not cpu_only` leaves zero runnable items.
- **Markers, fixtures, or runtime skips kill all subtests:** On every scheduled GPU/arch/node-count/flag, all subtests trigger integration skip markers (`tests/integration/defs/conftest.py`: `skip_less_device*`, `skip_less_mpi_world_size`, `skip_less_device_memory`, `skip_device_not_contain`, `skip_device_contain_gb200`, `skip_pre_*`, `skip_post_*`, `skip_no_*`, `skip_arm`, `skip_x86`, `skip_fp8_*`, `skip_fp4_*`, `pytest.mark.ray` without `--run-ray`), unittest helpers (`tests/unittest/utils/util.py`: `skip_pre_*`, `skip_no_hopper`, `skip_blackwell*`, `skip_rubin`, `force_ampere`, `skip_num_gpus_less_than`, `skip_single_gpu`), `pytest.mark.skipif`, `unittest.skipIf`, `pytest.importorskip`, unconditional `pytest.skip(...)`, missing checkpoint/model, or `test_warmup` GPU-count skip.
- **Vacuous pass:** `GTEST_SKIP()`, empty `ctest`, or `test_unittests_v2` hitting `_junit_all_tests_skipped` while reporting green or skipped without failure.
- **Waives (`tests/integration/test_lists/waives.txt`):** Follow `tests/integration/test_lists/AGENTS.md`. Flag untracked/indefinite waives (no bug or remediation reason), stale waives (target missing/unlisted), and duplicate selectors as invalid for cleanup. Report **active tracked temporary waives** (`SKIP (https://nvbugs/...)`) covering an entire L0 entry in a separate tracked-waives table with owner and bug link, and leave both the `l0_*.yml` registration and `waives.txt` line intact until fixed.

### 4. Check Validity Criterion 2: Exact Claim Without Undocumented Escape or Fallback

For every runnable subtest, extract its **claim** from node id (`file::Class::func[params]`), `parametrize_with_ids` / `parametrize` tokens, docstring, inline comments, list comments, and `condition`. Trace the test body, fixtures, and product source (`tensorrt_llm/`, `cpp/`, kernels) to leaf execution. Flag **C2 (Claim Mismatch / Escape or Fallback)** when:

- **Unwired or overwritten parameter:** Param id token is missing from function signature, never passed to `LLM(...)` or config objects, or overwritten by defaults.
- **Unreachable branch or threshold:** Another parameter prevents the feature from engaging (for example `max_tokens=1` preventing decode/overlap/CUDA graph capture, or schedule thresholds exceeding `max_batch_size`).
- **Harness overrides claim:** Test fixture or helper makes the decision claimed to be tested by product code.
- **Undocumented escape path:** Early `return` before assertions, `try/except: pass`, silent `pytest.skip`, unannounced mock/stub substitution, or fallback to a dummy/local oracle (`fail_if_path_is_invalid=False` or fallback processor loader) when real inputs fail.
- **Silent source fallback:** Backend/strategy/SM selectors (`select_comm_strategy`, MoE/attention/GEMM/quant dispatch, `llm_args.py` validators) silently drop, coerce, or fall back to another implementation for the tested `(gpu_sm, dtype, tp/ep/cp/pp)` tuple.
- **Unverified claim or redundant leaf:** Assertions check only generic finiteness or accuracy without verifying the claimed path ran (flag, dispatch choice, call count, sharding state, nonzero delta), or fallback sends the test to a leaf path already covered by a sibling test.

A fallback path is valid **only** when the test explicitly documents that fallback in its name or docstring and directly asserts that the fallback triggered. Also note exact or parent-contained duplicate list entries (`file.py::test_x` beside `file.py` or dir entry on the same stage and markexpr).

See [references/invalid-patterns.md](references/invalid-patterns.md) for concrete pattern examples and evidence checklists.

### 5. Attribute Owners and Report Findings

Resolve owners for each invalid entry and tracked full-entry waive:

1. **Team owner:** Match both the test path and the affected source path against `.github/CODEOWNERS` using **last-matching-pattern-wins** precedence (subsystem rules override generic `/tests/integration/test_lists/test-db` and `*` fallback rules). In trimmed sandboxes without `.github/CODEOWNERS`, check `CODEOWNERS.txt` if present, otherwise report `unknown (no CODEOWNERS in workspace)`.
2. **Author / recent modifier:** Inspect list and code history via `git log -S "<entry>" -n 1 --format="%h %an %s"` and `git blame -L <start>,<end> <file>`. Cite commit SHA, author display name, and PR number; never include raw email addresses.

Output a summary (L0 files scanned, entries scanned, valid, C1 invalid, C2 invalid, tracked waives, unresolved), followed by an **Invalid Entries** table (`Entry`, `Criterion`, `Reason & Evidence (file:line)`, `Owner`, `Suggested Action`, `Coverage Afterwards`), **Tracked Full-Entry Waives**, **Coverage Summary**, and **Unresolved**.

### 6. Apply Suggested Changes and Validate

Unless the user asked for a report-only audit or the workspace is read-only:

- **Remove dead/unscheduled/duplicate list entries** from the failing `l0_*.yml` block (move to a matching live L0 stage only when cost/cadence fits `tests/AGENTS.md`). Remove orphaned or untracked lines from `waives.txt` and keep `waives.txt` sorted. Never remove active tracked temporary waives or their `l0_*.yml` lines.
- **Keep unlisted Python functions in-tree** (do not delete unless exact duplicate of a named test) so node IDs remain collectable. Add a `# NOTE:` block directly above decorators explaining what the body/source actually does (`file:line`), why it was unlisted, what fix is needed before restoring, and where coverage remains (if any).
- **Fix unambiguous claim/wiring issues** by wiring parameters, moving thresholds inside bounds, asserting the claimed path executed, and replacing silent environment-gap skips or impossible flag combinations with `pytest.fail(...)`. When dropping invalid `@pytest.mark.parametrize` values, add an explanatory comment above the decorator.

Run validation checks (recording any check skipped for missing local deps in the PR body):

```bash
python3 scripts/check_test_list.py --validate --check-duplicate-waives
python3 scripts/check_test_list.py --l0 --waive
pytest --collect-only -q <each touched test file>
pre-commit run --files <changed files>
```

### 7. Open a Draft PR

Group changes into DCO-signed commits (`git commit -s`, never using an NVIDIA internal email, titled `[None][test] <summary>` or `[<JIRA/NVBug>][test] <summary>`). Push to your fork and create a **draft** PR against `NVIDIA/TensorRT-LLM` `main` using [references/pr-description-template.md](references/pr-description-template.md):

```bash
git push fork HEAD:<branch>
gh pr create --draft --repo NVIDIA/TensorRT-LLM --base main --head <owner>:<branch> \
  --title "[None][test] <summary>" --body-file <description.md>
```

If `gh` or remote push is unavailable (such as an offline sandbox), include the full draft PR title, rendered body, and exact `gh pr create --draft` command in your final response.

## Examples

### Example 1: Silent selector fallback (`C2`)

- **Scan finding:** `l0_dgx_b200.yml` lists `unittest/_torch/moe/test_moe_comm.py::test_nvfp4_low_precision_combine[parallelism=tp4-low_precision_combine=True]`. Tracing `moe_comm_selector.py` shows `moe_tp_size != 1` selects `AllGatherReduceScatter(..., low_precision_combine=False)`, silently dropping the claimed flag and duplicating `tp4-low_precision_combine=False`.
- **Owner:** `.github/CODEOWNERS` last-match maps both test and source to `@NVIDIA/trt-llm-moe-devs` (`git blame` adds commit and author name).
- **Action:** Remove only the `tp4-True` entry from `l0_dgx_b200.yml` (keep `tp4-False`, `ep4-False`, and `ep4-True`), fail fast with `pytest.fail` in the test when `low_precision_combine=True` and `parallelism != "ep4"` (or comment dropped parametrize values), validate, and open a draft PR stating `tp4-False` covers AllGather and `ep4-True` covers `low_precision_combine`.

### Example 2: Stage architecture skip (`C1`) and tracked waive preservation

- **Scan finding:** `l0_h100.yml` lists `unittest/_torch/moe/test_gptoss_cutlass.py::test_gptoss_w4_cutlass`, decorated with `@skip_pre_blackwell` while `jenkins/L0_Test.groovy` runs `l0_h100` on H100 (SM90). Sibling `test_gptoss_w4_triton` in `l0_h100.yml` carries `SKIP (https://nvbugs/0000000)` in `waives.txt`.
- **Owner:** `@NVIDIA/trt-llm-moe-devs` via `.github/CODEOWNERS`.
- **Action:** Remove `test_gptoss_w4_cutlass` from `l0_h100.yml` (keep it in `l0_b200.yml` where SM100 runs it with no coverage lost). Report `test_gptoss_w4_triton` under **Tracked Full-Entry Waives** and leave both `l0_h100.yml` and `waives.txt` untouched.

## Limitations

- **Static bounds:** Dynamic `pytest_generate_tests` IDs, runtime config downloads, and hardware-specific kernel autotuner choices may remain unresolved without target GPUs; mark those **Unresolved** rather than guessing.
- **L0 scope:** Scans `tests/integration/test_lists/test-db/l0_*.yml` by default; QA lists (`tests/integration/test_lists/qa/`) require explicit opt-in.
- **Sandbox restrictions:** Without `.git`, `.github/CODEOWNERS`, or `gh`, owner history falls back to trimmed files and the draft PR is emitted as text for manual creation.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `test_to_stage_mapping.py` returns stages that fail at runtime | Script ignores CBTS `ranges`, `wildcards`, `orchestrator`, and `auto_trigger` | Cross-check the block `condition` directly against `jenkins/L0_Test.groovy` |
| `CPU-*` stage skips an entire file unexpectedly | `tests/unittest/conftest.py::pytest_ignore_collect` skips files without literal `pytest.mark.cpu_only` | Verify `cpu_only` markers match `CPU-*` vs GPU `not cpu_only` stage rules |
| `pytest --collect-only` fails locally due to missing compiled wheel | Missing bindings in dev environment | Use `python3 scripts/check_test_list.py --l0 --waive`, which uses `stubify_bindings` |
| `gh pr create --draft` fails in offline/sandbox mode | No network, remote fork, or GitHub auth | Print the draft PR title, rendered PR template body, and `gh pr create --draft` command |

## References

| File | Purpose |
|---|---|
| `references/invalid-patterns.md` | C1/C2 patterns, evidence checklists, and exclusions |
| `references/pr-description-template.md` | Draft PR body skeleton with Owner and Coverage columns |
| `evals/` | Sandbox eval suite and trimmed fixtures (`tests-mini/`) |
