<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Invalid-Case Patterns for L0 and QA Validity Audits

Patterns observed in TensorRT-LLM L0 `l0_*.yml` and QA `tests/integration/test_lists/qa/` audits. Use these as a search guide while verifying each case against the checked-in source, list `condition` or QA launch fields, waives, and stage definitions.

## Resolving the selector

Resolve the node ID before judging the entry. Apply --ignore, enumerate parameter IDs, and then apply pytest's keyword and marker semantics. Mark **Unresolved** for runtime dependencies that prevent a validity decision.

1. **Analyze `--ignore` first, then parse quoted `-k` / `-m`.** Exclude ignored files before applying any keyword or marker filter. Keep each quoted expression as one option; splitting the raw entry on whitespace breaks it.
2. **Resolve inherited tests through the class MRO.** Use the method and decorators on the owning class. Mark **Unresolved** for an unresolved MRO.
3. **Resolve bracket IDs before `-k`.** Use the workflow's trust boundary and generated perf guidance. For MoE, read the generator for the named table: single-GPU `BASE_TEST_PARAMS` / `TEST_PARAMS` use `base_test_id` in `moe_test_utils.py`; multi-GPU and EPLB IDs are assembled in `test_moe_module.py`; backend-specific locality and activation prefixes are assembled in `test_moe_backend.py`. Use the literal CI inputs and the generator's own formatting. Mark **Unresolved** for unresolved callable or device-dependent selection. Do not call `get_quick_skip_reason` or `should_skip_*`.
4. **Apply -k to collected keywords.** Parse `and`, `or`, `not`, and parentheses using pytest's boolean rules. Each name is a case-insensitive substring of the test's collected keywords (including its parameterized name, collection parents, markers, and extra keywords), including values such as `None` and `1.702`. `test_moe_backend.py -k "kimi_k3_shape"` keeps `test_trtllm_bf16_dsv3_routing_kimi_k3_shape[1]` and `[8]`; `seq_len` is the literal list `[1, 8]`. The same expression applies to every `test_*` under a directory entry.

   A name matches as a substring, so the kept set is wider than the token. `NVFP4` also matches `W4A8_NVFP4_FP8` and `NVFP4_PLUS`. `CUTEDSL` also matches `CUTEDSL_FC12` and `MEGAMOE_CUTEDSL` unless the expression says `not MEGAMOE_CUTEDSL`. `FP8` also matches `MXFP8`. `not None` drops `quant=None`.

   A listed bracket that appears in the resolved set is a real ID of that format. A non-empty `-k` result keeps those IDs. Zero IDs kept is C1. Neither result says the combo survives collection: a skip predicate that reads the device can still drop every kept ID, and for that drop mark **Unresolved**.
5. **Apply -m to effective marks.** Include module and class pytestmark, inherited and function marks, and marks attached to the selected pytest.param. Mark **Unresolved** when dynamic marks can change the result.

Criteria 1 and 2 then apply to the tests the selector keeps. Use the [Manual Review report in step 6](../SKILL.md#manual-review) for entries marked **Unresolved** or **Cleanup Deferred**.

> **Scope note:** A C1 action applies only to the entire list entry, because C1 asks whether any subtest selected by that entry can execute. A C2 action may apply to an individual subtest contained by an entry when the action changes the test itself; it does not require removing the whole containing entry.

## Criterion 1: Entirely Skipped or Dead Entry (C1)

An L0 entry fails C1 when, after resolving its selector and applying the filters and skip conditions of every live CI stage matched by the entry's platform/configuration condition, zero selected subtests remain runnable on all matching stages. If the condition matches no live CI stage, the L0 entry also fails C1 as unscheduled. A QA entry fails C1 only if no selected subtest can run on any applicable QA lane. For suspected launch mismatches, use the checks below.

> **Waives (`tests/integration/test_lists/waives.txt`):** Preserve active waives and their covered registrations. Follow step 7 of the skill for waives orphaned by a verified retirement. Apply each skip waive to matching nodes and lanes, respecting the platform or SM prefix. Mark fully covered selections as **Waived**. Evaluate uncovered selections separately and mark **Unresolved** for unknown waiver scope.

Apply the [step 7 safeguards](../SKILL.md#7-apply-suggested-changes-and-validate) to every C1 action below, including changes that affect stage splits or live QA groups. Moves and fixes that make a test start running on a stage or QA lane are **Cleanup Deferred** under that step; record the proposed edit and destination for owner validation.

| Pattern | What to look for | Evidence to cite | Typical action |
|---|---|---|---|
| Unscheduled block | All live consumers are ruled out by known render inputs | `l0_*.yml` block `condition` and `L0_Test.groovy` stage list | Keep temporarily disabled blocks and mark **Cleanup Deferred**. For a confirmed retirement, remove when step 7 permits; defer a proposed move under step 7 |
| Missing or renamed id | Entry path, class, function, or parametrize id no longer exists, after checking its generator (including QA perf), parametrization, or inherited method | `check_test_list.py --validate`, the ID script, the test file, and the base class | Remove a dead entry when permitted; defer selector fixes that enable execution under step 7 |
| Keyword or marker selects nothing | A parsed `-k` or `-m` expression matches zero resolved node ids, or `--ignore` removes every selected file | The quoted expression, the resolved node ids, and the marker decorators | Remove the entry when permitted; defer filter corrections that enable execution under step 7 |
| Hardware / SM marker exclusion | `skip_pre_blackwell`, `skip_pre_hopper`, `skip_no_hopper`, `skip_post_*`, `skip_rubin`, `force_ampere`, `skip_arm`/`skip_x86` exclude every GPU/arch where the block runs | Decorator/marker line and `L0_Test.groovy` stage GPU | Remove from incompatible `l0_*.yml` when permitted; retain existing compatible coverage. Defer a proposed move under step 7 |
| [Device-count or topology mismatch](#device-count-or-topology-mismatch) | Every applicable allocation fails the test guard or is rejected by the launcher | Guard or rejection and effective launch per stage or lane | Mark insufficient evidence **Unresolved**. Defer fixes that enable execution under step 7 |
| CPU / GPU markexpr mismatch | CPU stage (`--unittest-markexpr='cpu_only'`) lists a file/test without `pytest.mark.cpu_only` (`pytest_ignore_collect`), or GPU stage (`'not cpu_only'`) lists an entry containing only `cpu_only` items | Marker line and `L0_Test.groovy` `markexpr` | Defer marker fixes or moves to a matching stage under step 7 |
| Missing CI CLI flag | Test skips unless `--run-ray` or another `--run-*` flag not passed on that stage | `pytest.skip` / fixture guard and stage command | Remove when permitted; defer a proposed move to a stage passing the flag (for example `-Ray-`) under step 7 |
| Environment gap skip | `pytest.skip` or `importorskip` fires for missing checkpoint, dataset, or optional package on CI | Skip call in test/fixture | Record the missing prerequisite. Mark **Unresolved** if the skip cannot be established on every applicable platform. Mark **Cleanup Deferred** if C1 is confirmed |
| Silent zero-work pass | `GTEST_SKIP()` or empty `ctest`/`pytest` filter exits 0 and marks PASSED, or `test_unittests_v2` skips all inner cases (`_junit_all_tests_skipped`) | Wrapper XML/exit check or `GTEST_SKIP` line | Remove a confirmed dead registration when step 7 permits. If a safeguard blocks removal, mark **Cleanup Deferred**. Leave shared wrappers unchanged |
| Unwaived full-entry skip | No `waives.txt` line covers the entry, and all selected subtests skip on every matching stage | Skip evidence and the absence of a covering waiver | Preserve the registration and mark **Cleanup Deferred** when the skip causing the finding has a tracking bug. A confirmed independent retirement or duplicate can still be removed. Check pass history as in the skill |

### Device-count or topology mismatch

Trace the guard in the process that evaluates it. Record the required and effective value for each applicable stage or lane. In [integration fixtures](../../../../tests/integration/defs/conftest.py), `skip_less_device` counts devices reported by `nvidia-smi -L` where pytest runs. `skip_less_mpi_world_size` uses the MPI world size, with the local device count as its fallback for a one-rank launch. For a topology guard, verify the required property of the assigned devices, such as a shared NVLink domain.

**L0 stage.** Resolve the list block and selector on every matching live stage. Trace the stage configuration and runner through to the allocation seen by the guard. Use the render, job command, or allocation record when that value depends on runtime placement or binding. For example, a direct case with `skip_less_device(8)` fails C1 if its only matching stage gives pytest four reported GPUs. An eight-GPU stage matters to this decision only if it also renders this registration.

**QA lane.** Resolve inherited defaults and per-case overrides using the [QA launch contract](../../../../tests/integration/test_lists/qa/README.md#multi-node-launch-parameters). Verify the effective launch for the exact case using the deployed consumer and its inputs or the job's rendered command and allocation records. For MPI, verify host count, rank distribution, and GPU binding. For `per_node`, verify host count, tasks per host, and GPUs available to each local test. For example, YAML can request two hosts and 16 ranks while the job launches four hosts with four ranks each. A pass on that applicable lane rules out an entirely skipped entry. If the deployed launcher instead enforces two four-GPU hosts and one rank per GPU, it can place only eight ranks. A trace-file count measures collected artifacts. Use the actual MPI world size and placement to verify a rank shortage.

Confirm C1 only when the guard or a reproducible launcher rejection prevents every selected subtest from running on every applicable stage or lane. Mark **Unresolved** when the effective launch or topology is unknown and could change the result.

## Criterion 2: Claim Mismatch, Escape Path, Silent Fallback, or 100% Duplicate (C2)

An entry fails C2 when runnable subtests fail to verify what they claim, hit an undocumented escape/fallback path, or are a 100% duplicate. A 100% duplicate is a fallback that reaches the same leaf path as a sibling test, or a narrower list entry already selected by a file or directory entry on the same stage and markexpr with compatible execution boundaries and scheduling options (`ISOLATION`, `TIMEOUT`).

| Pattern | What to look for | Evidence to cite | Typical action |
|---|---|---|---|
| Parameter not on function | `name=value` token in list id is absent from function signature/parametrization | Function signature, decorators, and list id | Follow step 7 before dropping a parameter or selector |
| Parameter ignored or overwritten | Accepted param never reaches `LLM(...)`/config object or is overwritten by defaults in body | Config/builder call or overwriting assignment | Apply only when the fix works on all collecting lanes. If no permitted fix is available, mark **Cleanup Deferred** |
| Flag dropped by selector/validator | Selector or config validator (`CommunicationFactory.create_strategy`, MoE/attention/GEMM dispatch, `llm_args.py`) coerces or resets the claimed flag/backend for tested `(gpu_sm, dtype, tp/ep/cp)` | Branch line in `tensorrt_llm/` or `cpp/` | Remove a parameter only when it is unreachable on every collecting stage/build and step 7 checks pass. Otherwise scope the list edit to the affected lane if permitted, or mark **Cleanup Deferred** |
| Threshold outside test cap | Schedule or trigger sits above a cap in the same test (for example `draft_len_schedule` > `max_batch_size`, or `max_tokens=1` skipping decode/CUDA graph) | Both cap and threshold lines in test | Move thresholds inside cap and assert triggered behavior when the change works on every collecting lane |
| Harness decides claim | Fixture/helper picks the mode or worker claimed to be controlled by tested config | Fixture/helper and test config setup | Unlist confirmed redundant coverage when step 7 permits. If a safeguard blocks unlisting, mark **Cleanup Deferred**. Name the surviving test |
| Undocumented escape branch | Early `return` before assertions, `try/except: pass` or fallback check, unannounced mock/stub on real-path test, or synthetic/local fallback oracle (`fail_if_path_is_invalid=False`) | Escape branch line in test/helper | Change assertions only when sound on every collecting lane. If no permitted fix is available, mark **Cleanup Deferred** |
| Unverified claim or duplicate leaf | Assertions check only output finiteness/accuracy without proving the claimed path ran (path flag, dispatch choice, call count, sharding state, nonzero delta), or fallback duplicates sibling test | Missing assertion and shared leaf branch | Add a feature-execution assertion when it works on every collecting lane, or remove a redundant case under step 7 and name the covering test |
| Duplicate parent entry | Individual case listed alongside a file or directory entry selecting the same test on the same stage/markexpr whose parent preserves the child's execution boundaries and scheduling options (`ISOLATION`, `TIMEOUT`) | Parent entry, selector, scheduling options (`ISOLATION`, `TIMEOUT`), and waivers | Remove redundant narrower entry only when execution compatibility is preserved |

Quick check for any C2 claim: find the line asserting that the claimed feature actually executed. If the feature can be turned off or bypassed without failing any assertion, the case fails C2.

## What Does Not Count as Invalid

- **Partial skips inside a multi-test directory/file entry:** If at least one subtest runs on a live stage, the entry passes C1 (report full-entry skips separately only if a single-case entry skips 100%).
- **Skips only on unscheduled stages:** A hardware/SM skip guard that does not trigger on any stage listed for that block.
- **Documented fallback contract tests:** Tests whose name, docstring, and assertions explicitly target and verify that an intended fallback branch occurred.
- **Distinct coverage with similar names:** Two entries differing in backend, boundary, or lifecycle check that execute distinct leaf paths.
- **Narrower entries with stricter execution boundaries:** A child entry selected by a parent file or directory entry when the parent does not preserve the child's `ISOLATION`, `TIMEOUT`, or other scheduling/execution options.
- **Tests on neither an L0 nor a QA list:** Valid unlisted tests are outside this audit. A test that runs only on a QA list is not invalid for being absent from L0.
