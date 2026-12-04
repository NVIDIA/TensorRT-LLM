# Invalid-Case Patterns for L0 and QA Validity Audits

Patterns observed in TensorRT-LLM L0 `l0_*.yml` and QA `tests/integration/test_lists/qa/` audits. Use these as a search guide while verifying each case against the checked-in source, list `condition` or QA launch fields, waives, and stage definitions.

## Resolving the selector

Resolve the node id before judging the entry. Match `-k` and `-m` against the listed file first, then resolve bracket IDs for the tests that remain. Leave the entry Unresolved when a step below cannot be done statically.

1. **Quoted `-k` / `-m`.** Keep a quoted expression as one option. A whitespace split of the raw entry breaks it. Apply `--ignore` first.
2. **`-k` against the file.** Evaluate `and` / `or` / `not` / parentheses as pytest does: each name, including `None` and a number such as `1.702`, is a case-insensitive substring of the node id (the `def test_*` name plus the bracket ID). A keyword that appears in a function name in the listed file is resolved from that file, before any parametrize ID is built. `test_moe_backend.py -k "kimi_k3_shape"` keeps `test_trtllm_bf16_dsv3_routing_kimi_k3_shape[1]` and `[8]`; `seq_len` is the literal list `[1, 8]`. The same expression applies to every `test_*` under a directory entry.
3. **`-m` against the file.** Evaluate the same boolean language against literal `pytest.mark.<name>` decorators on the function, its class, and the inherited method (`gpu2`, `part0`, `not gpu2 and not gpu4`, `not post_merge`, `needs_l40s`). A marker added only by a fixture or `pytest_configure` stays Unresolved.
4. **Bracket ID.** For a kept test whose bracket `check_test_list.py --validate` cannot read, evaluate only the ID expression: names (`MULTI_GPU_TEST_PARAMS`, `TEST_PARAMS`, `_MARATHON_CONFIGS`), calls, comprehensions, `pytest.param`, an `ids=` callable, and a `pytest_generate_tests` hook that reads a literal table such as `DEPLOYMENTS`. The helper that builds the ID may be imported. Do not execute the test body, download a checkpoint, or query the GPU.
5. **Emulated ID space, then `-k`.** When that expression imports a GPU library or reads the device, do not call it. `MULTI_GPU_TEST_PARAMS` / `generate_multi_gpu_test_params`, `EPLB_TEST_PARAMS`, `BASE_TEST_PARAMS` / `generate_base_test_params`, and `TEST_PARAMS` / `generate_test_params` are this case. Enumerate every ID the format string can emit from the literal tables and from the focused calls appended to those tables. Use the CI tables (`IS_CI_MODE`): both SwiGLU combos, so the GPT-OSS combo is prefixed `alpha=1.702_beta=1.0_limit=7.0-`; `locality_domain=enabled-` on the backend cases that add it; Marlin on `ALLGATHER`; MegaMoE on `IGNORE`; EPLB `slots=` and `eplb=dynamic`. The ID shape is `parallel={mode}-comm={method}-{shape}-seq={n}-dtype=torch.{dtype}-backend={backend}-quant={quant}-routing={routing}`. Apply the `-k` expression to `function[id]`. Do not run `get_quick_skip_reason` or `should_skip_*`.

   A name matches as a substring, so the kept set is wider than the token. `NVFP4` also matches `W4A8_NVFP4_FP8` and `NVFP4_PLUS`. `CUTEDSL` also matches `CUTEDSL_FC12` and `MEGAMOE_CUTEDSL` unless the expression says `not MEGAMOE_CUTEDSL`. `FP8` also matches `MXFP8`. `not None` drops `quant=None`.

   A listed bracket that appears in this set is a real ID of that format. A non-empty `-k` result resolves the selector to those IDs. Zero IDs kept is C1. Neither result says the combo survives collection: a skip predicate that reads the device can still drop every kept ID, and that drop stays Unresolved.
6. **Inherited `test_*`.** When the listed file has no `def test_*` for the named function, use the method on the base class. `TestQwen3VL::test_all`, `TestQwen3VLMoe::test_all`, `TestQwen3_5VL::test_all`, `TestQwen3_5MoeVL::test_all`, `TestCosmos3::test_all`, and `TestCosmos3Edge::test_all` are `TestModelingMultimodal.test_all` in `tests/unittest/_torch/modeling/test_modeling_multimodal.py`.

Criteria 1 and 2 then apply to the tests the selector keeps. Report one Unresolved row per distinct list entry and name the condition blocks that repeat it.

> **Scope note:** A C1 action applies only to the entire list entry, because C1 asks whether any subtest selected by that entry can execute. A C2 action may apply to an individual subtest contained by an entry when the action changes the test itself; it does not require removing the whole containing entry.

## Criterion 1: Entirely Skipped or Dead Entry (C1)

An entry fails C1 when zero subtests referred by the selector can run on any live matching CI stage.

| Pattern | What to look for | Evidence to cite | Typical action |
|---|---|---|---|
| Unscheduled block | Block `condition` (`stage`, `gpu`, `system_gpu_count`, `backend`, `orchestrator`, `cpu`) matches zero stages in `jenkins/L0_Test.groovy` | `l0_*.yml` block `condition` and `L0_Test.groovy` stage list | Move entry to a live matching L0 stage if valid, else remove block |
| Missing or renamed id | Entry path, class, function, or parametrize id no longer exists, including an ID resolved from the parametrize expression, a pure `pytest_generate_tests` hook, or a `test_*` inherited from a base class | `check_test_list.py --validate`, the ID script, the test file, and the base class | Update selector or remove dead entry |
| Keyword or marker selects nothing | A parsed `-k` or `-m` expression matches zero resolved node ids, or `--ignore` removes every selected file | The quoted expression, the resolved node ids, and the marker decorators | Remove the entry or correct the filter |
| Hardware / SM marker exclusion | `skip_pre_blackwell`, `skip_pre_hopper`, `skip_no_hopper`, `skip_post_*`, `skip_rubin`, `force_ampere`, `skip_arm`/`skip_x86` exclude every GPU/arch where the block runs | Decorator/marker line and `L0_Test.groovy` stage GPU | Remove from incompatible `l0_*.yml`; keep/move where GPU matches |
| Device-count or topology mismatch | `skip_less_device(N)`, `skip_num_gpus_less_than(N)`, `skip_less_mpi_world_size(N)`, or `test_warmup` GPU check exceeds stage `system_gpu_count` | Marker/check line and stage GPU count | Move to matching multi-GPU stage or remove |
| CPU / GPU markexpr mismatch | CPU stage (`--unittest-markexpr='cpu_only'`) lists a file/test without `pytest.mark.cpu_only` (`pytest_ignore_collect`), or GPU stage (`'not cpu_only'`) lists an entry containing only `cpu_only` items | Marker line and `L0_Test.groovy` `markexpr` | Fix marker or move to matching stage |
| Missing CI CLI flag | Test skips unless `--run-ray` or another `--run-*` flag not passed on that stage | `pytest.skip` / fixture guard and stage command | Move to stage passing flag (for example `-Ray-`) or remove |
| Environment gap skip | `pytest.skip` or `importorskip` fires for missing checkpoint, dataset, or optional package on CI | Skip call in test/fixture | Replace with `pytest.fail` naming the missing prerequisite |
| Silent zero-work pass | `GTEST_SKIP()` or empty `ctest`/`pytest` filter exits 0 and marks PASSED, or `test_unittests_v2` skips all inner cases (`_junit_all_tests_skipped`) | Wrapper XML/exit check or `GTEST_SKIP` line | Make zero executed tests or skips fail loudly, or remove dead target |
| Untracked, stale, or duplicate waive | `waives.txt` `SKIP` covers 100% of entry with no tracking bug/reason, points to a non-existent entry, or duplicates another selector | `waives.txt` line, list entry, test history, and any cited NVBug | Prune stale/untracked waive and dead registration; keep `waives.txt` sorted |
| Tracked full-entry skip | A waive line or NVBug comment covers the skip | Test-history link, plus the date the waive or NVBug first tracked the skip | Keep the static finding for manual review; do not drop it or edit the registration automatically |

## Criterion 2: Claim Mismatch, Escape Path, Silent Fallback, or 100% Duplicate (C2)

An entry fails C2 when runnable subtests fail to verify what they claim, hit an undocumented escape/fallback path, or are a 100% duplicate. A 100% duplicate is a fallback that reaches the same leaf path as a sibling test, or a narrower list entry already selected by a file or directory entry on the same stage and markexpr.

| Pattern | What to look for | Evidence to cite | Typical action |
|---|---|---|---|
| Parameter not on function | `name=value` token in list id is absent from function signature/parametrization | Function signature, decorators, and list id | Drop dead entry or fix parametrization |
| Parameter ignored or overwritten | Accepted param never reaches `LLM(...)`/config object or is overwritten by defaults in body | Config/builder call or overwriting assignment | Wire param through, or unlist with `NOTE` |
| Flag dropped by selector/validator | Selector or config validator (`select_comm_strategy`, MoE/attention/GEMM dispatch, `llm_args.py`) coerces or resets the claimed flag/backend for tested `(gpu_sm, dtype, tp/ep/cp)` | Branch line in `tensorrt_llm/` or `cpp/` | Remove unreachable case, fail fast via `pytest.fail` on invalid combo, keep valid combinations |
| Threshold outside test cap | Schedule or trigger sits above a cap in the same test (for example `draft_len_schedule` > `max_batch_size`, or `max_tokens=1` skipping decode/CUDA graph) | Both cap and threshold lines in test | Move thresholds inside cap and assert triggered behavior |
| Harness decides claim | Fixture/helper picks the mode or worker claimed to be controlled by tested config | Fixture/helper and test config setup | Unlist with `NOTE`, point to covering test |
| Undocumented escape branch | Early `return` before assertions, `try/except: pass` or fallback check, unannounced mock/stub on real-path test, or synthetic/local fallback oracle (`fail_if_path_is_invalid=False`) | Escape branch line in test/helper | Remove silent escape and raise/assert loudly, or unlist with `NOTE` |
| Unverified claim or duplicate leaf | Assertions check only output finiteness/accuracy without proving the claimed path ran (path flag, dispatch choice, call count, sharding state, nonzero delta), or fallback duplicates sibling test | Missing assertion and shared leaf branch | Add feature-execution assertion, or remove redundant case and name covering test |
| Duplicate parent entry | Individual case listed alongside a file or directory entry selecting the same test on the same stage/markexpr | Parent entry, selector, and waivers | Remove redundant narrower entry |

Quick check for any C2 claim: find the line asserting that the claimed feature actually executed. If the feature can be turned off or bypassed without failing any assertion, the case fails C2.

## What Does Not Count as Invalid

- **Partial skips inside a multi-test directory/file entry:** If at least one subtest runs on a live stage, the entry passes C1 (report full-entry skips separately only if a single-case entry skips 100%).
- **Skips only on unscheduled stages:** A hardware/SM skip guard that does not trigger on any stage listed for that block.
- **Nothing in test history or an existing waive automatically clears a static C1 finding.** Append the test-history link and the date the skip started, and leave the candidate for manual review. Do not delete a tracked `waives.txt` registration automatically.
- **Documented fallback contract tests:** Tests whose name, docstring, and assertions explicitly target and verify that an intended fallback branch occurred.
- **Distinct coverage with similar names:** Two entries differing in backend, boundary, or lifecycle check that execute distinct leaf paths.
- **Tests on neither an L0 nor a QA list:** Valid unlisted tests are outside this audit. A test that runs only on a QA list is not invalid for being absent from L0.
