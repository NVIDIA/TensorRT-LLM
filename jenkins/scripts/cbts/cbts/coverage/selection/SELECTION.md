<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CBTS Coverage Selection


How the touch DB is turned into a decision about which cases to run. Collection side:
`../collection/COLLECTION.md`.

---

## 1. Where this sits

```
Tier 1  rules      every changed file claimed by a rule → narrow per the rule
   │               some file left unclaimed (residual)
   ▼
Tier 2  coverage   Residual passes analysis and DB compatibility → scope=coverage
   │               any condition unmet → decline
   ▼
        full fallback                                                     scope=null
```

Tier 2 only ever looks at the **residual**: the files no Tier 1 rule claimed. The Git
compatibility gate uses that same residual. Conflicts in files already claimed by Tier 1, such as
`waives.txt`, do not disable Tier 2.

## 2. The qualname concepts

Precision comes down to which qualname a changed line lands on. The shared
`python_change_analysis` module's attribution:

| Changed line sits in | Attributed to | Note |
|---|---|---|
| A function or method body | `Class.method` / `func` | precise |
| A closure body | `outer.<locals>.inner` | also precise: recorded under its own qualname, same as any function |
| A module-level statement | `<module>` | module body, executed once at import |
| A class body outside a function | `ClassName` or `Outer.Inner` | runs at import |
| A class body inside a function | the enclosing function | runs when the function builds the class. Methods keep their own qualnames. |
| **A signature or decorator line** | **the enclosing scope** | a method's `def` line lands on `ClassName`, not on the method |
| A lambda or genexpr body | **the nearest enclosing named def** | `_collect_scopes` only discovers named `def`/`class` statements; changing a lambda in `def outer(): f = lambda: ...` lands on `outer` |

The last two are where both the precision and the correctness problems come from: **the
attributed qualname's DB rows do not represent the changed code's executions.**

DB qualnames come from `co_qualname`, so they match what the AST derives (`Class.method`,
`outer.<locals>.inner`), but collection drops lambda and genexpr frames since selection has no way
to resolve a line to them (`COLLECTION.md` §5.1), so those names do not exist in the DB at all.

## 3. The decline gates

`CoverageSelector.decide()` returns `ok=False` — Tier 2 stands down and the run is full — on any
of:

| Gate | Condition |
|---|---|
| Non-Python file | `path` is not a `.py`; the selector requires Python source to map changed lines to qualnames |
| Outside collection | a residual file has no test-attributed rows and does not match the collector's include patterns |
| Pytest dependency analysis failed | a dependency could not be read or parsed, or a standalone caller cannot schedule sanity for shared state |
| **Import-executed change without validated sanity** | a changed line lands on a class body, signature / decorator, or unsupported module statement; the conservative exceptions are below |
| No usable patch | the forge API omitted the diff (binary / rename / oversized), so the changed scope is unknown |
| Unparsable source | the AST walk failed, so lines cannot be mapped to qualnames |
| Closure change with no wider row set | see the next section |

For mapped [vendor updates](../../rules/README.md#vendorrule), Tier 2 checks metadata paths for
compatibility but does not pass them to Python analysis. It selects whole files from the
DB across the old and new include sets. The selection includes files absent from the checkout.
Tier 2 also keeps registered tests that directly import a changed managed module.
This includes imports before a test context exists. It does not trace arbitrary runtime imports or transitive dependencies.
Other Python changes still use symbol analysis. A vendor without any test-attributed row
across both sets causes a full run.

Python paths in `examples/`, `scripts/`, and other repository directories use the same
coverage and impact checks as `tensorrt_llm/`, including `conftest.py` and test helpers.

With a usable DB, a file with no test-attributed rows contributes no local runtime cases
only if its repository-relative path matches the collection scope in
[`coveragerc.template`](../collection/coveragerc.template). The decision lists these files
in `zero_touch_files`. A missing row outside that scope cannot distinguish a used helper
from an unused one, so the selector declines with `outside_collection`. The template
describes the current collection policy and may differ from that of an older DB.
The DB can also record a renamed file under its old path. Collection-time execution can lack a named test context.
Zero local cases describe the available records, not the absence of consumers.
Independent import targets, package sanity and tests selected by other files or rules are
retained. A missing function in a file with attributed rows still uses the configured
no-data policy.

Tier 2 keeps the full package sanity list for changes reaching shared fixtures, session or
collection hooks, cached helpers, or persistent state. Unknown fixture scopes and unresolved
decorators receive the same treatment. The decision records each affected path and the
detected dependency in `shared_state_sanity`. Direct coverage and explicit test rules still apply.
For example, if only the first consumer executed a session fixture, its row keeps that test.
Reusing the fixture alone does not select later consumers. Each worker or parameter may have
its own execution, and teardown can have a separate row (COLLECTION.md §5.4). The selector
keeps all recorded hits regardless of YAML order. Sanity cannot verify every consumer.

The analysis follows local dependencies, fixture parameters and repository-visible imports.
Class method references include qualified dependencies; aliases, inherited methods, and
unresolved attribute dispatch conservatively include same-named local methods.
Module/class initialization assignments are shared bindings: a helper body change reaching
one requests sanity even if the imports occur inside individual tests. Function-local assignments
remain per-call. Both source images are checked, including removed shared dependencies.
Unrelated shared fixtures in the same file do not block ordinary helper edits.
Coverage explicitly requests diffs for all Python files, as DocsRule already does.
Repository-relative DB keys retain their full path, so
`examples/tensorrt_llm/x.py` cannot borrow coverage from `tensorrt_llm/x.py`.
Existing Tier-1 forced fallbacks, missing/tainted test capture, and the residual patch
compatibility check still apply. File-level records do not waive the import-time or
changed-scope checks below.

## 4. Import and definition-time sanity policy

`ImportSanityRule` classifies both source images with the AST scope map, including removed
code and one-line signatures. Import/definition classification does not itself discard the
existing precise analysis. Supported literal bindings, static imports and safe declarations
first use `analyze_python_changes`, target validation, repository reference checks, local
consumer/caller bounds and the configured coverage no-data policy. Successful bounds retain
their impacted tests without requesting package sanity solely for those imports.
An impacted test or incomplete capture in a package sanity family keeps the Jenkins
gate open. This includes dynamically generated `PackageSanityCheck` jobs outside
the static stage map.

Changing the default of an existing parameter keeps the function's runtime tests and
package sanity. This includes adding or removing a default on an existing parameter.
New parameters still follow the signature-addition analysis.

Statically unsupported pure import edits keep PackageSanityCheck and all eligible `l0_cpu` tests without a touch DB.
Supported edits remain residual until coverage validates their bound. If import impact cannot
be bounded, the selector keeps the tests identified so far, retries that file's runtime
qualnames independently and requests package sanity for the import portion.
Mixed runtime edits retain direct symbol coverage,
whole-file fallback for partially covered files and any shared-state sanity requirement.
All explicit rule contributions and added/modified tests remain additive. Without a usable
coverage DB, supported residual edits retain the normal full-run fallback.

Unresolved imports and shared pytest state set `sanity_required=True`. Groovy retains baseline-eligible
PackageSanityCheck stages and their complete existing `l0_sanity_check.yml`. Other rules and
coverage cannot narrow this shared suite while either condition requires it. No separate
inventory or registration matching is maintained. Pure import sanity does not require performance sanity.

Sanity fallback is a deliberate basic-functionality policy, not proof of complete functional
coverage for unresolved import effects. A changed module constant can alter inference while
sanity passes. Reliably bounded changes keep their known affected tests instead. Standalone
coverage callers without the import-sanity rule retain the original conservative import gates.

## 5. Full impact resolution

The selector first tries the bound below. With import sanity enabled, an unresolved
import bound retries only the file's runtime qualnames under the same runtime gates;
package sanity covers the unresolved import obligation. Without that opt-in, the
original decline behavior remains.

```
for each residual file:
  ├ no attributed rows and outside collection → decline
  ├ no usable diff / unparsable → decline
  ├ diff has no lines           → contributes nothing (comment / blank only)
  └ for each changed qualname:
       ├ supported module binding/declaration
       │    ├ external reference / import-time consumer → decline
       │    └ local consumers → rows / local caller bound / no-data fallback
       ├ other import-executed change          → decline
       ├ no attributed rows in file → no local runtime cases
       ├ has DB rows     → tests_touching_func(cf, q)       precise (includes closures, §2)
       └ no DB rows      → no_data_policy fallback (file by default)
```

When a changed function has no coverage rows or caller bound, the default `file`
policy keeps every test that touched its file. This includes tests with only
`<module>` or class-body rows, even if other tests called functions in the file.
A compiler can inline a helper without starting its Python frame.
The selector protects these fallback entries from deduplication.
The explicit `importers` policy uses only `<module>`. The `ignore` policy
adds no fallback entries.

Comments and blank lines are stripped upstream by `strip_noop_diff_lines` (`^\s*#` and empty
lines), so a change that edits a function body and adds a module-level comment is not mistaken
for a module-level change. A file whose whole diff survives that stripping as empty changed no
executable line — neither added nor removed, since `-` lines anchor at the following post-image
line — so it contributes no impacted tests at all. Tier 1's rules already read diffs through the
same stripping, so this introduces no assumption the pipeline does not already make.

Verified literal docstring edits have a separate `DocsRule` contribution. For a
mixed file, coverage uses its executable selection diff to compute changed lines
and deletions, while reconstructing the pre-image from the original patch.
Import phase analysis compares the original source images. A mixed docstring edit can therefore affect phase attribution.
The resulting stage set unions with every rule contribution, including
`CPU-Build_Docs`, which is not represented by a test-db block.

## 6. Tests that are never skipped

`untrusted_tests()` unions four signals; anything it flags runs regardless:

| Signal | Meaning |
|---|---|
| `test_case_meta` reports incomplete | `outcome` is missing or not `passed`, or `tainted != 0` — the compact DB's logical completeness view |
| Drove inference but has no `py_executor` rows | the coordinator ran but the worker's coverage never arrived |
| Footprint < 30 functions | the record is near-empty |
| On a `-Ray-` stage | the GPU worker is uninstrumented, only driver-side rows exist |

Test paths do not imply that inference ran: neither `disaggregated/` integration tests nor
`unittest/disaggregated/` unit tests require `py_executor` rows solely because of their name.
The missing-worker check requires a recorded call matching a generate launch marker; collection
taints and outcomes apply regardless of the test path.

For each test and stage, a recorded pass is sufficient when every other nonempty outcome is
`passed` or `skipped`. A retry's skipped observation therefore does not invalidate the original
pass. Skipped-only captures, failures, errors, and taints still force a run. Selection applies
this reduction to raw outcomes even for existing schema-5 artifacts whose stored view predates it.

`tainted` is the collection side's own admission that the context channel could not vouch for a
record (`../collection/README.md`, "Taint"). It comes in two kinds — `attribution`, where rows
recorded under a test may belong to another one, and `incomplete`, where the rows are right but some
are missing. Selection treats them alike: either way the test's row set cannot bound what the test
covers, so it runs. `taint_rows` carries the kind, the reason and the process for anyone reading the
map by hand.

The coverage tier excludes CPU families (`ALWAYS_RUN_STAGE_PREFIX`) from `instrumented`.
This preserves all eligible CPU stages and their test blocks. Tier 1 import sanity also
keeps the full `l0_cpu` list and its original splits when other rules select individual tests.

## 7. From test sets to a narrowed test-db

`_build_narrowing` classifies entries in eligible blocks. Tier 2 removes safe
entries. It then [deduplicates eligible GPU hits](#gpu-deduplication-of-tier-2-hits)
before writing the narrowed test DB.

| Verdict | Meaning |
|---|---|
| `rule_kept` | a Tier 1 rule already asked to keep it |
| `coarse` | the entry carries `-k` and expands to many nodeids, so there is no 1:1 DB key |
| `dependency_bound` | a dependency bound or declaration-only hit protects the entry |
| `no_data` | the entry has no rows in the DB |
| `impacted` | it entered changed code |
| `untrusted` | see the previous section |
| **`safe`** | none of the above → **removed** |

Entries are keyed by **stage family**: `A10-PyTorch-2` → `A10-PyTorch`. pytest-split assigns each
entry to exactly one shard and rebalances by duration, so only the family-level union answers "was
this entry ever captured on this stage".

Trailing `ISOLATION` directives are removed from the lookup identity, like `TIMEOUT` and `SKIP`
annotations. Kept entries retain their original directives so Jenkins still runs them in isolation.
Matching the normalized identity does not bypass impact or capture-completeness checks.

A block is left untouched unless every stage family it serves has coverage. Single-node
single-GPU and multi-GPU stages can both be narrowed, including Post-Merge-only stages when
scheduled. Blocks shared with multi-node stages are never pruned.

Single-node stages left with nothing go into `coverage_dropped_stages`. Remaining multi-GPU
stages are included in `affected_stages` and can have their splits resized. Groovy intersects
the selection with the baseline-eligible stages, preserving the multi-GPU scheduling gates.
Missing or untrusted coverage keeps cases running; empty stages are not re-added at baseline.

### GPU deduplication of Tier-2 hits

Tier 2 first protects all Tier-1 selections. These include whole stages and
blocks where a rule filter matches no entry. Tier 2 also protects CPU,
PackageSanityCheck and multi-node stages, untrusted captures, unknown models
and entries without a projection in every family that the block serves.
Caller bounds, file bounds, imported targets, external references and
non-production dependencies protect an entry even when it also runs a
changed production function.

Only GPU entries selected exclusively by Tier 2 can enter a group.
Tier 1 entries cannot fill a group's quota, even when coverage also selects them.

For each remaining entry, the selector combines shard observations within
the stage family. It builds the projection from changed functions and
runtime consumers of changed bindings. Each member uses its file and
qualified name. An entry with only declaration evidence stays protected.
When an entry has both runtime and declaration evidence, the projection
includes the declaration. An unrelated runtime hit cannot replace the only
entry that loads a class.

The coverage DB identifies model implementations through calls to
`__init__`, `forward` and `load_weights`. The selector keeps the full set of
model and drafter classes. It excludes the shared
`SpecDecOneEngineForCausalLM` base but counts concrete Eagle3 classes.
Some modes can still share a model identity, including NGram and SA without
a drafter class, MTP variants that run the same classes, and an external
drafter with the target architecture. The identity does not encode
checkpoint, size or quantization.

The selector groups only entries with the same stage family, full model
class set, projection and block conditions. The condition check prevents
a representative for one runtime environment from replacing an entry for
another. The quota is `ceil(group_size * 0.5)`. A group of seven has four slots.

Within a group, each pytest function gets one entry per round until the selector fills the quota.
The function identity includes the file path, class names and function name.
It excludes parameter IDs, pytest options and test-list directives.
For entries that select a class, file or directory, the selector uses the full target.
For example, `a.py::TestA::test_run[x]` and `a.py::TestA::test_run[y]` share an identity.
The same method in `TestB` has a different identity.
If the group has more functions than slots, some functions can have no representative.

The selector sorts entries by raw test string, YAML context and block index.
It visits functions in order of their first entry.
Function number `i` starts at parameter index `i % variant_count`, counting from zero.
It protects all representatives across families before it removes any duplicate from a shared block.

Tier 2 applies GPU deduplication automatically. The console, decision JSON
and dry-run summary show the `coverage_dedup` record, including
representatives and removed entries. The quota applies to the
family before Jenkins intersects the selection with any requested shards.
A run limited to specific shards can omit a group's representatives.
`coverage selection explain` shows impact before deduplication.

The quota counts selected YAML entries. Deduplication does not read waive lists or evaluate skip directives.
The runner can skip a selected representative, including the only representative of a group.

Matching projections do not guarantee equal branch, input, assertion or
fault coverage. The policy uses the changed functions and their consumers.
It does not require all other functions in the file to match.

## 8. Where the DB comes from

The `LLM/main/L0_PostMerge` job can contain builds from main and release branches.
Selection accepts only builds whose `build_info.txt` records `branch=main`.
Missing branch metadata or another branch makes a build ineligible.
Selection uses only the final
`cbts_pystart_report.tar.gz`, which includes single-node single-GPU and multi-GPU coverage.
A build with only early architecture archives is skipped. The compact DB in the final report
is validated and used directly. Each accepted candidate describes one revision of `main`
(`artifact.COVERAGE_BRANCH`).

### 8.1 Resolution

```
run Tier 1                                      → Tier-2 residual paths
GitHub compare main...<PR head>                 → PR base commit
read helper, pin at <PR number>/<PR head>:
   read                                          → reuse its coverage build
   absent                                        → resolve the newest build below
   refused / failed in transfer / malformed      → decline Tier 2
when no pin:
   Jenkins REST lastBuild                        → newest build number N
   for b in N .. N-49:                            (_MAX_PROBE)
      read helper --exists, final report          → skip b when absent,
                                                    or when a read fails in transfer
      GET build_info.txt, check `branch=main`     → skip other or unknown branches
      parse `commit=`                            → sha; skip when absent
      first accepted final report with a sha     → latest coverage DB
   Python writes the build/commit pin locally
   Jenkins uploads that file                      → stable for this PR head
compare <sha>...<PR base>                        → record topology and absolute distance
fetch PR head locally; fetch base and selected DB from the normal CI Git mirror
create a squashed PR commit with `commit-tree`, parented at the PR base
cherry-pick it onto the DB revision
   no unmerged residual path                       → continue
   residual conflict / unavailable revision       → decline Tier 2
```

The pin lives under
`LLM/main/cbts/coverage-db-pins/v1/<PR number>/<PR head>/cbts_db_pin.json`. A new PR head has no
pin and therefore receives the freshest eligible main report at its first CBTS run. Repeated
`/bot run` commands for the same head reuse that build even after newer post-merge DBs appear.
`artifact.py --resolve-pin` owns pin lookup, schema validation, build selection, local pin
creation, and fail-closed reasons. It reads the pin with the read helper
(`jenkins/scripts/fetch_build_artifact.sh`), as it reads the tarballs. Groovy only supplies PR
identity and uses Jenkins' authenticated artifact uploader when Python reports
`pin_upload_required`. Lookup, validation,
and first-write upload fail closed; CBTS never silently substitutes a newer build when a pin
cannot be read or written. Preparation also verifies that the pinned build's `build_info.txt`
still records `branch=main` and the pinned commit. This prevents silent changes to repeated runs.
A pinned build without a final report declines Tier 2; it does not
switch to early archives or another build.

The final report covers both CPU architectures. Early architecture archives are not selection inputs.
For an unpinned head, builds are probed newest first. The first final report with main branch and commit
metadata is the only DB considered. The selector does not substitute an older DB merely because
it is closer to the PR base or because the selected DB conflicts with the PR diff.

### 8.2 Measuring the lag (reporting)

After selection, lag is `ahead_by` from GitHub's compare API on `<sha>...main`. It reports overall
freshness against the tip of `main`; it no longer ranks candidates. `ahead_by` covers the full
range; only the response's `commits` array is truncated at 250.

Since every candidate revision is a commit that already merged to `main`, it can only ever be
*behind* the tip: `behind_by` stays 0 and the lag is non-negative. A non-zero `behind_by` would
mean the revision is no longer on `main` at all (history rewritten).

There is no local-git path for measuring lag. The CI checkout is `depth: 1, noTags: true` with a
single-SHA refspec (`trtllm_utils.checkoutSpec`), so the coverage revision is not available there.
The conflict check creates a temporary repository and fetches the checked-out PR head locally.
The base and DB revisions come from the authoritative public
`https://github.com/NVIDIA/TensorRT-LLM.git` repository. This avoids depending on the replication
delay or commit availability of the internal checkout mirror. The temporary repository never
changes the CI checkout or its index.

The compare API answers unless the revision has not reached the public mirror yet (404) or the
token is missing (403 — the 60/h anonymous quota is shared across NVIDIA's egress IP and is
routinely already spent). An unmeasurable candidate-to-base relation is rejected; only the selected
candidate's main-tip lag may remain `null`.

The token comes from the `github-cred-trtllm-ci` credential — the one `getGithubMRChangedFile`
already uses — bound around the artifact selection call in `_cbtsCoverageAudit` and read from
`GITHUB_API_TOKEN`.

This number reports overall freshness. It does not select the DB.

### 8.2b Measuring the drift (reporting)

The PR base is `merge_base_commit.sha` from `main...<PR head>`. The selected DB is compared as
`<db sha>...<PR base>`, and drift is `ahead_by + behind_by`: an absolute distance retained for
telemetry. `ahead`, `behind`, and `identical` describe valid positions on main; diverged and
unknown relations decline Tier 2 because the selector cannot establish a shared main history.

`commit-tree` represents the complete base-to-head PR change as one commit, and `cherry-pick`
tests that commit against the selected DB without serializing through patch format. When the
cherry-pick reports conflicts, only unmerged paths in the Tier-2 residual count; conflicts in
Tier-1-owned files are ignored. This check is independent of whether the DB is older than, equal
to, or newer than the PR base. A residual conflict or an unmeasurable check declines before the
large DB artifacts are downloaded. If it passes, Tier 2 uses the original forge PR payload.


### 8.3 What happens with the result

After Tier 1 computes the residual, `--resolve-pin FILE` returns a reuse/create/decline plan.
Groovy uploads `FILE` only for a create plan, before any large download. `--prepare DIR --build
BUILD --paths-json PATH` then resolves the PR base, validates the pinned report's residual
compatibility, downloads both tarballs with the read helper, unpacks their identically named
SQLite files separately, and unions them with `compact_db.merge_databases`.
It writes the selection JSON
beside the merged SQLite as `cbts_coverage_db.json` and prints `{path, meta}`. Groovy binds the
credentials, logs the successful compatibility check, and runs `coverage_audit.py` over the result.
On a residual conflict it returns `{path: null, meta}` so the decline remains observable without
downloading the DB. Any failure is non-fatal: Tier 2 never runs and the PR gets a full run.

The metadata path always reaches `main.py`; the DB path is added only when compatibility is clean.
`main.py` records the drift but does not gate on its size. The residual compatibility check is the
authority for whether a DB collected before or after the PR base can safely be used.

All of it lands in the decision and in OpenSearch:

| Decision field | OpenSearch | Note |
|---|---|---|
| `coverage_db_build` | `l_coverage_db_build` | 0 when no DB was consulted |
| `coverage_db_commit` | `s_coverage_db_commit` | |
| `coverage_db_lag` | `l_coverage_db_lag` | overall freshness only; `null` / `-1` when unmeasurable |
| `coverage_db_base_commit` | `s_coverage_db_base_commit` | the PR's merge base |
| `coverage_db_drift` | `l_coverage_db_drift` | distance from the PR base; `null` / `-1` when unmeasurable |
| `coverage_db_drift_status` | `s_coverage_db_drift_status` | `ahead` / `behind` / `identical` for every selected DB |
| `coverage_freshness` | `s_coverage_freshness` | drift measurement status: `ok` / `unknown`, empty when no DB |
| `coverage_compatibility` | `s_coverage_compatibility` | `clean` / `conflict` / `unknown` / `not_attempted` |
| `coverage_decline_reason` | `s_coverage_decline_reason` | human-readable Tier-2 decline detail |
| `coverage_decline_category` | `s_coverage_decline_category` | aggregation-safe decline category |
| count of `coverage_residual_files` | `l_coverage_residual_files` | Tier-2 opportunity size |

so the decline rate is queryable per verdict rather than only readable in `s_reason`.

## 9. Decision output

```json
{
  "scope": "coverage",
  "affected_stages": [...],
  "affected_stage_test_counts": {...},
  "affected_stage_split_counts": {...},
  "test_db_dir_override": "cbts_test_db",
  "enable_multi_gpu": false,
  "coverage_dedup": {"applied": true, "keep_ratio": 0.5, "removed_cases": 4, "groups": [...]},
  "coverage_dropped_stages": [...],
  "coverage_db_build": 2887,
  "coverage_db_commit": "50edd738...",
  "coverage_db_lag": 11,
  "coverage_db_base_commit": "9f0da65d...",
  "coverage_db_drift": 7,
  "coverage_db_drift_status": "ahead",
  "coverage_residual_files": ["tensorrt_llm/example.py"],
  "coverage_compatibility": "clean",
  "coverage_decline_reason": "",
  "coverage_decline_category": "",
  "coverage_no_diff_files": 0,
  "reasons": [{"source": "coverage", "impacted": 118, "untrusted": 104, ...}]
}
```

Jenkins sends only the scalar dedup summary in `reasons` to downstream jobs.
It keeps the full group list out of `testFilter`.

Groovy filters stages by `affected_stages` and renders each stage's test list from
`test_db_dir_override`; when that YAML is absent the stage falls back to the source test-db, i.e.
runs in full.
