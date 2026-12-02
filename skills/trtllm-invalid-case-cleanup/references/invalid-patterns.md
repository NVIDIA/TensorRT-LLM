# Invalid-Case Patterns for L0 Validity Audits

Patterns observed in TensorRT-LLM `l0_*.yml` audits. Use these as a search guide while verifying each case against the checked-in source, list `condition`, waives, and stage definitions.

## Criterion 1: Entirely Skipped / Dead Entry (C1)

An entry fails C1 when zero subtests referred by the selector can run on any live matching CI stage.

| Pattern | What to look for | Evidence to cite | Typical action |
|---|---|---|---|
| Unscheduled block | Block `condition` (`stage`, `gpu`, `system_gpu_count`, `backend`, `orchestrator`, `cpu`) matches zero stages in `jenkins/L0_Test.groovy` | `l0_*.yml` block `condition` and `L0_Test.groovy` stage list | Move entry to a live matching L0 stage if valid, else remove block |
| Missing or renamed id | Entry path, class, function, or parametrize id no longer exists | `check_test_list.py --validate` and test file | Update selector or remove dead entry |
| Hardware / SM marker exclusion | `skip_pre_blackwell`, `skip_pre_hopper`, `skip_no_hopper`, `skip_post_*`, `skip_rubin`, `force_ampere`, `skip_arm`/`skip_x86` exclude every GPU/arch where the block runs | Decorator/marker line and `L0_Test.groovy` stage GPU | Remove from incompatible `l0_*.yml`; keep/move where GPU matches |
| Device-count or topology mismatch | `skip_less_device(N)`, `skip_num_gpus_less_than(N)`, `skip_less_mpi_world_size(N)`, or `test_warmup` GPU check exceeds stage `system_gpu_count` | Marker/check line and stage GPU count | Move to matching multi-GPU stage or remove |
| CPU / GPU markexpr mismatch | CPU stage (`--unittest-markexpr='cpu_only'`) lists a file/test without `pytest.mark.cpu_only` (`pytest_ignore_collect`), or GPU stage (`'not cpu_only'`) lists an entry containing only `cpu_only` items | Marker line and `L0_Test.groovy` `markexpr` | Fix marker or move to matching stage |
| Missing CI CLI flag | Test skips unless `--run-ray` or another `--run-*` flag not passed on that stage | `pytest.skip` / fixture guard and stage command | Move to stage passing flag (for example `-Ray-`) or remove |
| Environment gap skip | `pytest.skip` or `importorskip` fires for missing checkpoint, dataset, or optional package on CI | Skip call in test/fixture | Replace with `pytest.fail` naming the missing prerequisite |
| Silent zero-work pass | `GTEST_SKIP()` or empty `ctest`/`pytest` filter exits 0 and marks PASSED, or `test_unittests_v2` skips all inner cases (`_junit_all_tests_skipped`) | Wrapper XML/exit check or `GTEST_SKIP` line | Make zero executed tests or skips fail loudly, or remove dead target |
| Untracked, stale, or duplicate waive | `waives.txt` `SKIP` covers 100% of entry with no tracking bug/reason, points to a non-existent entry, or duplicates another selector | `waives.txt` line and `l0_*.yml` entry | Prune stale/untracked waive and dead registration; keep `waives.txt` sorted |

## Criterion 2: Claim Mismatch, Escape Path, or Silent Fallback (C2)

An entry fails C2 when runnable subtests fail to verify what they claim or hit an undocumented escape/fallback path.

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
- **Active tracked temporary waives:** A `waives.txt` `SKIP (https://nvbugs/...)` entry for a bug intended to be fixed; report it with its tracking bug and owner, and do **not** delete it or its `l0_*.yml` registration.
- **Documented fallback contract tests:** Tests whose name, docstring, and assertions explicitly target and verify that an intended fallback branch occurred.
- **Distinct coverage with similar names:** Two entries differing in backend, boundary, or lifecycle check that execute distinct leaf paths.
- **QA-only or local-only tests:** Valid unlisted tests outside L0 scope.
